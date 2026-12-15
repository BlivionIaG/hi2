#include "hix2_abi.h"
#include "hix2_fwht.h"
#include "hix2_hi2_v4.h"
#include "hix2_mega_sync.h"
#include "hix2_mega_sample.h"
#include "hix2_p2p_common.h"

static constexpr int kWave = 32;
static constexpr int kMegaThreads = 256;
static constexpr int kMegaWaves = 8;
static constexpr uint32_t kSeedCol = HIX2_SEED_COL;
static constexpr uint32_t kHashMul = HIX2_HASH_MUL;

static constexpr uint32_t kHeadDim = 128u;
static constexpr uint32_t kDRel = 16u;
static constexpr uint32_t kRecBytesI8 = HIX2_KV_INT8_HEAD_BYTES;
static constexpr float kAttnScale128 = 0.08838834764831845f;

static_assert(HIX2_KV_BLOCK_SIZE == 16u, "power-of-2 KV block size assumption");
static_assert(kRecBytesI8 == kHeadDim + 4u * (kHeadDim >> 5), "INT8 per-32 head record bytes");

#define as_v2h hix2_as_v2h
#define f2h_bits hix2_f2h_bits
#define h_bits2f hix2_h_bits2f
#define round_f16_f hix2_round_f16_f
#define pack_h2_bits hix2_pack_h2_bits
#define unpack_h2_word hix2_unpack_h2_word
#define f2bf16_rtne_bits hix2_f2bf16_rtne_bits
#define shfl_xor_f32 hix2_shfl_xor_f32
#define shfl_xor_i32 hix2_shfl_xor_i32
#define shfl_xor_u32 hix2_shfl_xor_u32
#define wave_sum hix2_wave_sum_f32
#define wave_max hix2_wave_max_f32
#define cta64_sum hix2_block_sum_256_f32
#define v_perm_u32 hix2_v_perm_u32
#define decode_i3_pair hix2_decode_i3_pair
#define fwht128_wave32_regs hix2_fwht128_wave32_regs
#define store_slc_f32 hix2_store_nt_f32

__device__ __forceinline__ float rademacher_sign(uint32_t col_idx) {
    return hix2_rademacher_sign(kSeedCol, col_idx);
}

__device__ __forceinline__ void store_slc_u16(G_PTR(uint16_t) p, uint16_t v) {
    __builtin_nontemporal_store(v, p);
}

template <typename T>
__device__ __forceinline__ G_CPTR(T) as_gptr(const void* p) {
    return reinterpret_cast<G_CPTR(T)>(reinterpret_cast<uint64_t>(p));
}
template <typename T>
__device__ __forceinline__ G_PTR(T) as_gwptr(void* p) {
    return reinterpret_cast<G_PTR(T)>(reinterpret_cast<uint64_t>(p));
}

__device__ __forceinline__ float4 load_nt_f4(G_CPTR(float4) p) {
    return *p;
}

template <bool V>
struct BoolTag {
    static constexpr bool value = V;
};

template <bool UseSlc>
__device__ __forceinline__ v4u32 load_v4u32(G_CPTR(uint4) __restrict__ p) {
    if constexpr (UseSlc) {
        return __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(p));
    } else {
        return *reinterpret_cast<G_CPTR(v4u32)>(p);
    }
}

template <bool UseSlc>
__device__ __forceinline__ uint4 load_uint4(G_CPTR(uint4) __restrict__ p) {
    if constexpr (UseSlc) {
        const v4u32 v = __builtin_nontemporal_load(reinterpret_cast<G_CPTR(v4u32)>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *p;
    }
}

__device__ __forceinline__ void wave_sum4(float& a0, float& a1, float& a2, float& a3) {
    float t0, t1, t2, t3;
    t0 = shfl_xor_f32<16>(a0); t1 = shfl_xor_f32<16>(a1); t2 = shfl_xor_f32<16>(a2); t3 = shfl_xor_f32<16>(a3);
    a0 += t0; a1 += t1; a2 += t2; a3 += t3;
    t0 = shfl_xor_f32<8>(a0);  t1 = shfl_xor_f32<8>(a1);  t2 = shfl_xor_f32<8>(a2);  t3 = shfl_xor_f32<8>(a3);
    a0 += t0; a1 += t1; a2 += t2; a3 += t3;
    t0 = shfl_xor_f32<4>(a0);  t1 = shfl_xor_f32<4>(a1);  t2 = shfl_xor_f32<4>(a2);  t3 = shfl_xor_f32<4>(a3);
    a0 += t0; a1 += t1; a2 += t2; a3 += t3;
    t0 = shfl_xor_f32<2>(a0);  t1 = shfl_xor_f32<2>(a1);  t2 = shfl_xor_f32<2>(a2);  t3 = shfl_xor_f32<2>(a3);
    a0 += t0; a1 += t1; a2 += t2; a3 += t3;
    t0 = shfl_xor_f32<1>(a0);  t1 = shfl_xor_f32<1>(a1);  t2 = shfl_xor_f32<1>(a2);  t3 = shfl_xor_f32<1>(a3);
    a0 += t0; a1 += t1; a2 += t2; a3 += t3;
}

__device__ __forceinline__ void wave_sum2(float& a0, float& a1) {
    float t0, t1;
    t0 = shfl_xor_f32<16>(a0); t1 = shfl_xor_f32<16>(a1); a0 += t0; a1 += t1;
    t0 = shfl_xor_f32<8>(a0);  t1 = shfl_xor_f32<8>(a1);  a0 += t0; a1 += t1;
    t0 = shfl_xor_f32<4>(a0);  t1 = shfl_xor_f32<4>(a1);  a0 += t0; a1 += t1;
    t0 = shfl_xor_f32<2>(a0);  t1 = shfl_xor_f32<2>(a1);  a0 += t0; a1 += t1;
    t0 = shfl_xor_f32<1>(a0);  t1 = shfl_xor_f32<1>(a1);  a0 += t0; a1 += t1;
}

__device__ __forceinline__ void stage_x_v4(
    G_CPTR(uint4) __restrict__ x_v4,
    uint32_t n_v4,
    uint4* __restrict__ xs4,
    uint32_t tid) {
    __syncthreads();
    for (uint32_t p = tid; p < n_v4; p += kMegaThreads) {
        xs4[p] = x_v4[p];
    }
    __syncthreads();
}

template <bool UseSlc>
__device__ __forceinline__ void dot2_f16_lds_r2(
    const uint4* __restrict__ xs4,
    G_CPTR(uint4) __restrict__ w0_v4,
    G_CPTR(uint4) __restrict__ w1_v4,
    uint32_t n_v4,
    uint32_t lane,
    bool has_r1,
    float& out0,
    float& out1) {
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint32_t p0 = lane; p0 < n_v4; p0 += kWave * 2u) {
        const uint32_t p1 = p0 + kWave;
        const v4u32 w0a = load_v4u32<UseSlc>(w0_v4 + p0);
        const v4u32 w0b = (p1 < n_v4) ? load_v4u32<UseSlc>(w0_v4 + p1) : v4u32{0u, 0u, 0u, 0u};
        const v4u32 w1a = has_r1 ? load_v4u32<UseSlc>(w1_v4 + p0) : v4u32{0u, 0u, 0u, 0u};
        const v4u32 w1b = (has_r1 && p1 < n_v4) ? load_v4u32<UseSlc>(w1_v4 + p1) : v4u32{0u, 0u, 0u, 0u};
        const uint4 xa = xs4[p0];
        acc0 = __builtin_amdgcn_fdot2(as_v2h(xa.x), as_v2h(w0a[0]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(xa.y), as_v2h(w0a[1]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(xa.z), as_v2h(w0a[2]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(xa.w), as_v2h(w0a[3]), acc0, false);
        if (has_r1) {
            acc1 = __builtin_amdgcn_fdot2(as_v2h(xa.x), as_v2h(w1a[0]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(xa.y), as_v2h(w1a[1]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(xa.z), as_v2h(w1a[2]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(xa.w), as_v2h(w1a[3]), acc1, false);
        }
        if (p1 < n_v4) {
            const uint4 xb = xs4[p1];
            acc0 = __builtin_amdgcn_fdot2(as_v2h(xb.x), as_v2h(w0b[0]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(xb.y), as_v2h(w0b[1]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(xb.z), as_v2h(w0b[2]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(xb.w), as_v2h(w0b[3]), acc0, false);
            if (has_r1) {
                acc1 = __builtin_amdgcn_fdot2(as_v2h(xb.x), as_v2h(w1b[0]), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(xb.y), as_v2h(w1b[1]), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(xb.z), as_v2h(w1b[2]), acc1, false);
                acc1 = __builtin_amdgcn_fdot2(as_v2h(xb.w), as_v2h(w1b[3]), acc1, false);
            }
        }
    }
    out0 = wave_sum(acc0);
    out1 = has_r1 ? wave_sum(acc1) : 0.0f;
}

__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_buf_rsrc(uint64_t va, uint32_t bytes) {
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    uint32_t ub = __builtin_amdgcn_readfirstlane(bytes);
    asm volatile("" : "+s"(lo), "+s"(hi), "+s"(ub));
    const uint64_t u_va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    return __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void*>(u_va),
        static_cast<short>(0),
        static_cast<int>(ub),
        0x31014000);
}

template <int Aux>
__device__ __forceinline__ void dot2_f16_lds_r4_rsrc(
    const uint4* __restrict__ xs4,
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t row0_off,
    uint32_t row_bytes,
    uint32_t n_v4,
    uint32_t lane,
    float& out0,
    float& out1,
    float& out2,
    float& out3) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t s0 = __builtin_amdgcn_readfirstlane(row0_off);
    uint32_t rb = __builtin_amdgcn_readfirstlane(row_bytes);
    uint32_t u_nv4 = __builtin_amdgcn_readfirstlane(n_v4);
    asm volatile("" : "+s"(s0), "+s"(rb), "+s"(u_nv4));
    uint32_t s1 = s0 + rb;
    uint32_t s2 = s1 + rb;
    uint32_t s3 = s2 + rb;
    asm volatile("" : "+s"(s1), "+s"(s2), "+s"(s3));
    if (lane < u_nv4) {
        uint32_t voff = lane * 16u;
        const uint32_t vstep = kWave * 16u;
        v4u32 w0 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, s0, Aux);
        v4u32 w1 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, s1, Aux);
        v4u32 w2 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, s2, Aux);
        v4u32 w3 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, s3, Aux);
        uint32_t p = lane;
        #pragma nounroll
        for (; p + kWave < u_nv4; p += kWave) {
            const uint4 x = xs4[p];
            const uint32_t next_voff = voff + vstep;
            acc0 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w0[0]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w0[1]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w0[2]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w0[3]), acc0, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w1[0]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w1[1]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w1[2]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w1[3]), acc1, false);
            w0 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, next_voff, s0, Aux);
            w1 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, next_voff, s1, Aux);
            acc2 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w2[0]), acc2, false);
            acc2 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w2[1]), acc2, false);
            acc2 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w2[2]), acc2, false);
            acc2 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w2[3]), acc2, false);
            acc3 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w3[0]), acc3, false);
            acc3 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w3[1]), acc3, false);
            acc3 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w3[2]), acc3, false);
            acc3 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w3[3]), acc3, false);
            w2 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, next_voff, s2, Aux);
            w3 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, next_voff, s3, Aux);
            voff = next_voff;
        }
        {
            const uint4 x = xs4[p];
            acc0 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w0[0]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w0[1]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w0[2]), acc0, false);
            acc0 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w0[3]), acc0, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w1[0]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w1[1]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w1[2]), acc1, false);
            acc1 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w1[3]), acc1, false);
            acc2 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w2[0]), acc2, false);
            acc2 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w2[1]), acc2, false);
            acc2 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w2[2]), acc2, false);
            acc2 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w2[3]), acc2, false);
            acc3 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w3[0]), acc3, false);
            acc3 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w3[1]), acc3, false);
            acc3 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w3[2]), acc3, false);
            acc3 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w3[3]), acc3, false);
        }
    }
    wave_sum4(acc0, acc1, acc2, acc3);
    out0 = acc0;
    out1 = acc1;
    out2 = acc2;
    out3 = acc3;
}

__device__ __forceinline__ float dot4_u8_f16_pair(
    uint32_t w_u8_4, uint32_t x_h2_lo, uint32_t x_h2_hi, float acc) {
    const __half2 neg1152 = __builtin_bit_cast(__half2, 0xE480E480u);
    const __half2 w01 = __hadd2(__builtin_bit_cast(__half2, v_perm_u32(0x64646464u, w_u8_4, 0x04010400u)), neg1152);
    const __half2 w23 = __hadd2(__builtin_bit_cast(__half2, v_perm_u32(0x64646464u, w_u8_4, 0x04030402u)), neg1152);
    acc = __builtin_amdgcn_fdot2(as_v2h(x_h2_lo), __builtin_bit_cast(v2h, w01), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(x_h2_hi), __builtin_bit_cast(v2h, w23), acc, false);
    return acc;
}

template <int Aux>
__device__ __forceinline__ void dot2_w8a16_lds_r4_rsrc(
    const uint4* __restrict__ xs4_f16,
    const __amdgpu_buffer_rsrc_t& rsrc,
    uint32_t row0_off,
    uint32_t row_bytes_u8,
    uint32_t n_u8_v4,
    uint32_t lane,
    float& out0,
    float& out1,
    float& out2,
    float& out3) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint32_t s0 = __builtin_amdgcn_readfirstlane(row0_off);
    uint32_t rb = __builtin_amdgcn_readfirstlane(row_bytes_u8);
    uint32_t u_nv4 = __builtin_amdgcn_readfirstlane(n_u8_v4);
    asm volatile("" : "+s"(s0), "+s"(rb), "+s"(u_nv4));
    uint32_t s1 = s0 + rb;
    uint32_t s2 = s1 + rb;
    uint32_t s3 = s2 + rb;
    asm volatile("" : "+s"(s1), "+s"(s2), "+s"(s3));
    if (lane < u_nv4) {
        uint32_t voff = lane * 16u;
        const uint32_t vstep = kWave * 16u;
        v4u32 w0 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, s0, Aux);
        v4u32 w1 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, s1, Aux);
        v4u32 w2 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, s2, Aux);
        v4u32 w3 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, s3, Aux);
        uint32_t p = lane;
        #pragma nounroll
        for (; p + kWave < u_nv4; p += kWave) {
            const uint4 xa = xs4_f16[p * 2u + 0u];
            const uint4 xb = xs4_f16[p * 2u + 1u];
            const uint32_t next_voff = voff + vstep;
            acc0 = dot4_u8_f16_pair(w0[0], xa.x, xa.y, acc0);
            acc0 = dot4_u8_f16_pair(w0[1], xa.z, xa.w, acc0);
            acc0 = dot4_u8_f16_pair(w0[2], xb.x, xb.y, acc0);
            acc0 = dot4_u8_f16_pair(w0[3], xb.z, xb.w, acc0);
            acc1 = dot4_u8_f16_pair(w1[0], xa.x, xa.y, acc1);
            acc1 = dot4_u8_f16_pair(w1[1], xa.z, xa.w, acc1);
            acc1 = dot4_u8_f16_pair(w1[2], xb.x, xb.y, acc1);
            acc1 = dot4_u8_f16_pair(w1[3], xb.z, xb.w, acc1);
            w0 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, next_voff, s0, Aux);
            w1 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, next_voff, s1, Aux);
            acc2 = dot4_u8_f16_pair(w2[0], xa.x, xa.y, acc2);
            acc2 = dot4_u8_f16_pair(w2[1], xa.z, xa.w, acc2);
            acc2 = dot4_u8_f16_pair(w2[2], xb.x, xb.y, acc2);
            acc2 = dot4_u8_f16_pair(w2[3], xb.z, xb.w, acc2);
            acc3 = dot4_u8_f16_pair(w3[0], xa.x, xa.y, acc3);
            acc3 = dot4_u8_f16_pair(w3[1], xa.z, xa.w, acc3);
            acc3 = dot4_u8_f16_pair(w3[2], xb.x, xb.y, acc3);
            acc3 = dot4_u8_f16_pair(w3[3], xb.z, xb.w, acc3);
            w2 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, next_voff, s2, Aux);
            w3 = __builtin_amdgcn_raw_buffer_load_b128(rsrc, next_voff, s3, Aux);
            voff = next_voff;
        }
        {
            const uint4 xa = xs4_f16[p * 2u + 0u];
            const uint4 xb = xs4_f16[p * 2u + 1u];
            acc0 = dot4_u8_f16_pair(w0[0], xa.x, xa.y, acc0);
            acc0 = dot4_u8_f16_pair(w0[1], xa.z, xa.w, acc0);
            acc0 = dot4_u8_f16_pair(w0[2], xb.x, xb.y, acc0);
            acc0 = dot4_u8_f16_pair(w0[3], xb.z, xb.w, acc0);
            acc1 = dot4_u8_f16_pair(w1[0], xa.x, xa.y, acc1);
            acc1 = dot4_u8_f16_pair(w1[1], xa.z, xa.w, acc1);
            acc1 = dot4_u8_f16_pair(w1[2], xb.x, xb.y, acc1);
            acc1 = dot4_u8_f16_pair(w1[3], xb.z, xb.w, acc1);
            acc2 = dot4_u8_f16_pair(w2[0], xa.x, xa.y, acc2);
            acc2 = dot4_u8_f16_pair(w2[1], xa.z, xa.w, acc2);
            acc2 = dot4_u8_f16_pair(w2[2], xb.x, xb.y, acc2);
            acc2 = dot4_u8_f16_pair(w2[3], xb.z, xb.w, acc2);
            acc3 = dot4_u8_f16_pair(w3[0], xa.x, xa.y, acc3);
            acc3 = dot4_u8_f16_pair(w3[1], xa.z, xa.w, acc3);
            acc3 = dot4_u8_f16_pair(w3[2], xb.x, xb.y, acc3);
            acc3 = dot4_u8_f16_pair(w3[3], xb.z, xb.w, acc3);
        }
    }
    wave_sum4(acc0, acc1, acc2, acc3);
    out0 = acc0;
    out1 = acc1;
    out2 = acc2;
    out3 = acc3;
}

template <int Aux>
__device__ __forceinline__ void dot2_w8a16_lds_r4_va(
    const uint4* __restrict__ xs4_f16,
    uint64_t w0_va,
    uint32_t row_bytes_u8,
    uint32_t n_u8_v4,
    uint32_t lane,
    float& out0,
    float& out1,
    float& out2,
    float& out3) {
    dot2_w8a16_lds_r4_rsrc<Aux>(xs4_f16, make_buf_rsrc(w0_va, row_bytes_u8 * 4u), 0u, row_bytes_u8, n_u8_v4, lane, out0, out1, out2, out3);
}

template <int Aux>
__device__ __forceinline__ void dot2_f16_lds_r4_va(
    const uint4* __restrict__ xs4,
    uint64_t w0_va,
    uint32_t row_bytes,
    uint32_t n_v4,
    uint32_t lane,
    float& out0,
    float& out1,
    float& out2,
    float& out3) {
    dot2_f16_lds_r4_rsrc<Aux>(xs4, make_buf_rsrc(w0_va, row_bytes * 4u), 0u, row_bytes, n_v4, lane, out0, out1, out2, out3);
}

template <bool UseSlc>
__device__ __forceinline__ void dot2_f16_lds_r4(
    const uint4* __restrict__ xs4,
    G_CPTR(uint4) __restrict__ w0_v4,
    G_CPTR(uint4) __restrict__ w1_v4,
    G_CPTR(uint4) __restrict__ w2_v4,
    G_CPTR(uint4) __restrict__ w3_v4,
    uint32_t n_v4,
    uint32_t lane,
    float& out0,
    float& out1,
    float& out2,
    float& out3) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint32_t p = lane; p < n_v4; p += kWave) {
        const v4u32 w0 = load_v4u32<UseSlc>(w0_v4 + p);
        const v4u32 w1 = load_v4u32<UseSlc>(w1_v4 + p);
        const v4u32 w2 = load_v4u32<UseSlc>(w2_v4 + p);
        const v4u32 w3 = load_v4u32<UseSlc>(w3_v4 + p);
        const uint4 x = xs4[p];
        acc0 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w0[0]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w0[1]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w0[2]), acc0, false);
        acc0 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w0[3]), acc0, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w1[0]), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w1[1]), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w1[2]), acc1, false);
        acc1 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w1[3]), acc1, false);
        acc2 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w2[0]), acc2, false);
        acc2 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w2[1]), acc2, false);
        acc2 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w2[2]), acc2, false);
        acc2 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w2[3]), acc2, false);
        acc3 = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w3[0]), acc3, false);
        acc3 = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w3[1]), acc3, false);
        acc3 = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w3[2]), acc3, false);
        acc3 = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w3[3]), acc3, false);
    }
    wave_sum4(acc0, acc1, acc2, acc3);
    out0 = acc0;
    out1 = acc1;
    out2 = acc2;
    out3 = acc3;
}

template <int Aux>
__device__ __forceinline__ float dot2_f16_lds_r1_splitk(
    const uint4* __restrict__ xs4,
    uint64_t row_va,
    uint32_t k0_v4,
    uint32_t k1_v4,
    uint32_t lane) {
    float acc = 0.0f;
    const uint32_t u_k0 = __builtin_amdgcn_readfirstlane(k0_v4);
    const uint32_t u_k1 = __builtin_amdgcn_readfirstlane(k1_v4);
    uint32_t n_v4 = u_k1 - u_k0;
    asm volatile("" : "+s"(n_v4));
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(row_va + static_cast<uint64_t>(u_k0) * 16u));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>((row_va + static_cast<uint64_t>(u_k0) * 16u) >> 32));
    asm volatile("" : "+s"(lo), "+s"(hi));
    const __amdgpu_buffer_rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void*>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32)),
        static_cast<short>(0),
        static_cast<int>(n_v4 * 16u),
        0x31014000);
    if (lane < n_v4) {
        uint32_t voff = lane * 16u;
        const uint32_t vstep = kWave * 16u;
        v4u32 w = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0u, Aux);
        #pragma nounroll
        for (uint32_t p = lane; p < n_v4; p += kWave) {
            const uint4 x = xs4[u_k0 + p];
            const bool has_next = (p + kWave < n_v4);
            v4u32 nw;
            if (has_next) {
                voff += vstep;
                nw = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0u, Aux);
            }
            acc = __builtin_amdgcn_fdot2(as_v2h(x.x), as_v2h(w[0]), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(x.y), as_v2h(w[1]), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(x.z), as_v2h(w[2]), acc, false);
            acc = __builtin_amdgcn_fdot2(as_v2h(x.w), as_v2h(w[3]), acc, false);
            if (has_next) w = nw;
        }
    }
    return wave_sum(acc);
}

template <int Aux>
__device__ __forceinline__ float dot2_w8a16_lds_r1_splitk(
    const uint4* __restrict__ xs4_f16,
    uint64_t row_va,
    uint32_t k0_u8_v4,
    uint32_t k1_u8_v4,
    uint32_t lane) {
    float acc = 0.0f;
    const uint32_t u_k0 = __builtin_amdgcn_readfirstlane(k0_u8_v4);
    const uint32_t u_k1 = __builtin_amdgcn_readfirstlane(k1_u8_v4);
    uint32_t n_v4 = u_k1 - u_k0;
    asm volatile("" : "+s"(n_v4));
    uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(row_va + static_cast<uint64_t>(u_k0) * 16u));
    uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>((row_va + static_cast<uint64_t>(u_k0) * 16u) >> 32));
    asm volatile("" : "+s"(lo), "+s"(hi));
    const __amdgpu_buffer_rsrc_t rsrc = __builtin_amdgcn_make_buffer_rsrc(
        reinterpret_cast<void*>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32)),
        static_cast<short>(0),
        static_cast<int>(n_v4 * 16u),
        0x31014000);
    if (lane < n_v4) {
        uint32_t voff = lane * 16u;
        const uint32_t vstep = kWave * 16u;
        v4u32 w = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0u, Aux);
        #pragma nounroll
        for (uint32_t p = lane; p < n_v4; p += kWave) {
            const uint4 xa = xs4_f16[(u_k0 + p) * 2u + 0u];
            const uint4 xb = xs4_f16[(u_k0 + p) * 2u + 1u];
            const bool has_next = (p + kWave < n_v4);
            v4u32 nw;
            if (has_next) {
                voff += vstep;
                nw = __builtin_amdgcn_raw_buffer_load_b128(rsrc, voff, 0u, Aux);
            }
            acc = dot4_u8_f16_pair(w[0], xa.x, xa.y, acc);
            acc = dot4_u8_f16_pair(w[1], xa.z, xa.w, acc);
            acc = dot4_u8_f16_pair(w[2], xb.x, xb.y, acc);
            acc = dot4_u8_f16_pair(w[3], xb.z, xb.w, acc);
            if (has_next) w = nw;
        }
    }
    return wave_sum(acc);
}

__device__ __forceinline__ void fwht128_butterfly_store(
    float (&a)[4],
    uint16_t* __restrict__ y,
    uint32_t base_c,
    uint32_t lane) {
    fwht128_wave32_regs(a, lane);
    *reinterpret_cast<uint2*>(&y[base_c]) = make_uint2(
        pack_h2_bits(a[0], a[1]),
        pack_h2_bits(a[2], a[3]));
}

__device__ __forceinline__ void fwht128_wave(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ inv_col_scale,
    uint16_t* __restrict__ y,
    uint32_t k_local,
    uint32_t act_offset,
    uint32_t col_off,
    uint32_t strip,
    uint32_t lane) {
    const uint32_t base_c = strip * 128u + lane * 4u;
    float a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = base_c + static_cast<uint32_t>(i);
        float v = 0.0f;
        if (c >= act_offset && c < act_offset + k_local) {
            v = h_bits2f(x[c - act_offset]);
            if (inv_col_scale != nullptr) {
                v *= h_bits2f(inv_col_scale[c]);
            }
            v *= rademacher_sign(col_off + c);
        }
        a[i] = v;
    }
    fwht128_butterfly_store(a, y, base_c, lane);
}

#define phase_u32 hix2_phase_u32
#define uniform_u32 hix2_uniform_u32<true>
#define lds_uniform_u64 hix2_uniform_u64<true>
#define partition_ctas hix2_partition_ctas

__device__ __forceinline__ G_CPTR(Hix2MegaState) uniform_st(uint64_t state_va) {
    return reinterpret_cast<G_CPTR(Hix2MegaState)>(lds_uniform_u64(state_va));
}

__device__ __forceinline__ G_CPTR(Hix2LayerDesc) uniform_lay(
    G_CPTR(Hix2MegaState) __restrict__ st,
    G_CPTR(Hix2VisitDesc) __restrict__ vis) {
    const uint64_t lay_va = st->layers_va + static_cast<uint64_t>(vis->layer_idx) * sizeof(Hix2LayerDesc);
    return reinterpret_cast<G_CPTR(Hix2LayerDesc)>(lds_uniform_u64(lay_va));
}

template <bool InvVec = true, bool InvSmem = true, bool IsIdleSync = false>
__device__ __forceinline__ void mega_grid_sync(uint64_t state_va, uint32_t* lds_step_gen) {
    hix2_mega_grid_sync<Hix2MegaState, InvVec, InvSmem, HIX2_MEGA_CTAS, true, IsIdleSync>(state_va, lds_step_gen);
}

__device__ __forceinline__ void mega_p2p_begin_seq(
    G_CPTR(Hix2P2pState) ps,
    uint32_t& out_seq,
    uint32_t& out_slot,
    bool& out_aborted,
    uint64_t& out_max_elems) {
    G_CPTR(uint32_t) seq_p = reinterpret_cast<G_CPTR(uint32_t)>(ps->seq_va);
    G_CPTR(uint32_t) timeout_p = reinterpret_cast<G_CPTR(uint32_t)>(ps->timeout_va);
    out_seq = __builtin_amdgcn_readfirstlane(__atomic_load_n(seq_p, __ATOMIC_ACQUIRE) + 1u);
    out_slot = out_seq & 1u;
    out_aborted = (__builtin_amdgcn_readfirstlane(__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u ? 1u : 0u) != 0u);
    out_max_elems = ps->max_bytes >> 2;
}

__device__ __forceinline__ void mega_p2p_sync_and_wait(
    uint64_t state_va,
    G_CPTR(Hix2P2pState) ps,
    uint32_t seq,
    bool aborted,
    uint32_t* lds_step_gen) {
    mega_grid_sync<false>(state_va, lds_step_gen);

    if (hix2_uniform_u32<false>(phase_u32(static_cast<uint32_t>(blockIdx.x))) == 0u &&
        phase_u32(static_cast<uint32_t>(threadIdx.x)) == 0u) {
        const uint32_t rank = ps->rank;
        const uint32_t world = ps->world;
        G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
        G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
        G_PTR(uint64_t) report_p = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);
        __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        hix2_p2p_announce(ps, rank, world, seq);
        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
        if (!aborted) {
            (void)hix2_p2p_wait_peers(ps, rank, world, seq, false, timeout_p, report_p);
        }
    }

    mega_grid_sync(state_va, lds_step_gen);
}

__device__ __forceinline__ float4 mega_p2p_load_sum_f4(
    G_CPTR(Hix2P2pState) ps,
    uint32_t slot,
    uint32_t rank,
    uint32_t world,
    uint64_t max_elems4,
    float4 self_val,
    uint32_t idx4) {
    return hix2_p2p_load_sum_f4(ps, slot, rank, world, max_elems4, self_val, idx4);
}

__device__ __forceinline__ float mega_p2p_load_sum_f1(
    G_CPTR(Hix2P2pState) ps,
    uint32_t slot,
    uint32_t rank,
    uint32_t world,
    uint64_t max_elems,
    float self_val,
    uint32_t idx) {
    return hix2_p2p_load_sum_f1(ps, slot, rank, world, max_elems, self_val, idx);
}

__device__ __forceinline__ void mega_p2p_argmax_cta0(
    uint64_t p2p_state_va,
    float g_val_in,
    uint32_t g_idx_in,
    uint32_t* __restrict__ out_idx) {
    G_CPTR(Hix2P2pState) ps = reinterpret_cast<G_CPTR(Hix2P2pState)>(p2p_state_va);
    const uint32_t rank = ps->rank;
    const uint32_t world = ps->world;
    const uint64_t max_pairs = ps->max_bytes >> 3;
    G_PTR(uint32_t) seq_p = reinterpret_cast<G_PTR(uint32_t)>(ps->seq_va);
    G_PTR(uint32_t) timeout_p = reinterpret_cast<G_PTR(uint32_t)>(ps->timeout_va);
    G_PTR(uint64_t) report_p = reinterpret_cast<G_PTR(uint64_t)>(ps->report_va);

    const uint32_t seq = __atomic_load_n(seq_p, __ATOMIC_ACQUIRE) + 1u;
    const uint32_t p = seq & 1u;
    const bool aborted = (__atomic_load_n(timeout_p, __ATOMIC_RELAXED) != 0u);

    if (!aborted) {
        const uint64_t slot = (static_cast<uint64_t>(p) * world + rank) * max_pairs;
        #pragma nounroll
        for (uint32_t k = 1u; k < world; ++k) {
            const uint32_t j = (rank + k) % world;
            G_PTR(Hix2P2pValIdxPair) dst = reinterpret_cast<G_PTR(Hix2P2pValIdxPair)>(ps->peer_stage_va[j]) + slot;
            dst->v = g_val_in;
            dst->idx = g_idx_in;
        }
        asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
    }
    __atomic_store_n(seq_p, seq, __ATOMIC_RELEASE);
    hix2_p2p_announce(ps, rank, world, seq);
    uint32_t final_idx = g_idx_in;
    if (!aborted) {
        const bool timed_out = hix2_p2p_wait_peers(ps, rank, world, seq, false, timeout_p, report_p);
        if (!timed_out) {
            G_CPTR(Hix2P2pValIdxPair) m = reinterpret_cast<G_CPTR(Hix2P2pValIdxPair)>(ps->peer_stage_va[rank]) +
                                             (static_cast<uint64_t>(p) * world) * max_pairs;
            float best_v = g_val_in;
            uint32_t best_i = g_idx_in;
            #pragma nounroll
            for (uint32_t j = 0u; j < world; ++j) {
                if (j == rank) continue;
                const uint64_t off = static_cast<uint64_t>(j) * max_pairs;
                const float cv = m[off].v;
                const uint32_t ci = m[off].idx;
                if (cv > best_v || (cv == best_v && ci < best_i)) {
                    best_v = cv;
                    best_i = ci;
                }
            }
            final_idx = best_i;
        }
    }
    *out_idx = final_idx;
}

__device__ __forceinline__ void compute_attn_res_cta0(
    G_CPTR(float) __restrict__ block_states,
    uint32_t n_blocks,
    G_CPTR(float) __restrict__ partial,
    G_CPTR(float) __restrict__ query,
    G_CPTR(float) __restrict__ norm_w,
    G_PTR(float) __restrict__ out_f32,
    G_PTR(uint16_t) __restrict__ out_f16,
    uint32_t num_queries,
    uint32_t hidden_size,
    float eps,
    float* lds2,
    float* lds_inv,
    float* lds_w) {
    hix2_compute_attn_res_256<16u>(
        block_states,
        static_cast<uint64_t>(hidden_size),
        n_blocks,
        partial,
        query,
        norm_w,
        out_f32,
        static_cast<uint64_t>(hidden_size),
        out_f16,
        num_queries,
        hidden_size,
        eps,
        lds2,
        lds_inv,
        lds_w);
}

__device__ __forceinline__ float dot4_i3_lds(
    uint32_t w16,
    uint32_t s8,
    uint4 x,
    const uint32_t* __restrict__ cb3,
    float acc) {
    acc = __builtin_amdgcn_fdot2(as_v2h(cb3[(w16 & 0x0Fu) | ((s8 & 0x03u) << 4)]), as_v2h(x.x), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(cb3[((w16 >> 4) & 0x0Fu) | ((s8 & 0x0Cu) << 2)]), as_v2h(x.y), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(cb3[((w16 >> 8) & 0x0Fu) | (s8 & 0x30u)]), as_v2h(x.z), acc, false);
    acc = __builtin_amdgcn_fdot2(as_v2h(cb3[((w16 >> 12) & 0x0Fu) | ((s8 & 0xC0u) >> 2)]), as_v2h(x.w), acc, false);
    return acc;
}

__device__ __forceinline__ float rel16_wave_sum(float v) {
    v += shfl_xor_f32<4>(v);
    v += shfl_xor_f32<2>(v);
    v += shfl_xor_f32<1>(v);
    return __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, v)));
}

__device__ __forceinline__ void compute_attn_split(
    uint32_t seq_pos,
    uint32_t win,
    uint32_t& lo_tok,
    uint32_t& base_lo,
    uint32_t& sk_shift,
    uint32_t& num_splits) {
    lo_tok = (win > 0u && seq_pos >= win) ? (seq_pos - win + 1u) : 0u;
    const uint32_t span = (seq_pos >= lo_tok) ? (seq_pos - lo_tok + 1u) : 1u;
    uint32_t sh = 4u;
    while (sh < 14u && span > (64u << sh)) {
        ++sh;
    }
    sk_shift = sh;
    const uint32_t sk_mask = (1u << sk_shift) - 1u;
    base_lo = lo_tok & ~sk_mask;
    num_splits = (seq_pos >= base_lo) ? (((seq_pos - base_lo) >> sk_shift) + 1u) : 1u;
}

// GQA=3 Shared-KV Vectorized Decode Attention (32 lanes/key -> 4 dims/lane, coalesced 256B/wave, 3x KV reuse)
template <bool IsFp16, uint32_t Groups, typename SmemAttn>
__device__ __forceinline__ void stage_c2_gqa_loop(
    uint64_t state_va,
    SmemAttn& attn_smem,
    uint32_t wave,
    uint32_t lane,
    uint32_t global_wave,
    uint32_t total_waves) {
    const uint32_t num_splits = uniform_u32(attn_smem.num_splits);
    const uint32_t total_tasks = uniform_u32(attn_smem.total_kv_splits);
    const uint32_t split_kv = uniform_u32(1u << attn_smem.sk_shift);

    #pragma nounroll
    for (uint32_t task = uniform_u32(global_wave); task < total_tasks; task = uniform_u32(task + total_waves)) {
        const uint32_t win = uniform_u32(attn_smem.win);
        const uint32_t lo_tok = uniform_u32(attn_smem.lo_tok);
        const uint32_t base_lo = uniform_u32(attn_smem.base_lo);
        const uint32_t seq_pos = uniform_u32(attn_smem.seq_pos);
        uint32_t kv_h = 0u, s_idx = task;
        while (s_idx >= num_splits) { s_idx -= num_splits; ++kv_h; }
        kv_h = uniform_u32(kv_h);
        s_idx = uniform_u32(s_idx);
        const uint32_t chunk_lo = uniform_u32(base_lo + s_idx * split_kv);
        const uint32_t chunk_hi = uniform_u32(chunk_lo + split_kv);
        const uint32_t p_lo = uniform_u32((lo_tok > chunk_lo) ? lo_tok : chunk_lo);
        const uint32_t p_hi = uniform_u32(((seq_pos + 1u) < chunk_hi) ? (seq_pos + 1u) : chunk_hi);
        const uint32_t hq0 = uniform_u32(kv_h * Groups);

        if (p_lo >= p_hi) {
            G_CPTR(Hix2MegaState) __restrict__ st0 = uniform_st(state_va);
            #pragma unroll
            for (uint32_t g = 0u; g < Groups; ++g) {
                const uint64_t split_slot = static_cast<uint64_t>(hq0 + g) * num_splits + s_idx;
                if (lane == 0u) {
                    reinterpret_cast<G_PTR(float)>(st0->split_m_va)[split_slot] = -1.0e30f;
                    reinterpret_cast<G_PTR(float)>(st0->split_l_va)[split_slot] = 0.0f;
                }
                *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(st0->split_o_va) + split_slot * kHeadDim + lane * 4u) =
                    make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            continue;
        }

        (void)wave;
        uint32_t q_p[Groups][2];
        uint32_t rel_p[Groups];
        int32_t q_i8[Groups];
        float q_sc_g[Groups];
        float q_fsum_g[Groups];
        uint32_t rel_extent = 0u;
        uint32_t nkv = 0u;
        {
            G_CPTR(Hix2MegaState) __restrict__ st_q = uniform_st(state_va);
            G_CPTR(Hix2LayerDesc) lay = reinterpret_cast<G_CPTR(Hix2LayerDesc)>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.lay)));
            const float tau = attn_smem.tau;
            const float qk_clip = st_q->qk_clip;
            const float rel_clip = st_q->rel_clip;
            rel_extent = uniform_u32(st_q->rel_extent);
            nkv = uniform_u32(st_q->num_kv_heads);

            #pragma unroll
            for (uint32_t g = 0u; g < Groups; ++g) {
                rel_p[g] = 0u;
                const uint32_t q_h = uniform_u32(hq0 + g);
                const uint64_t q_off = static_cast<uint64_t>(q_h) * kHeadDim + lane * 4u;
                const uint2 qv = *reinterpret_cast<G_CPTR(uint2)>(reinterpret_cast<G_CPTR(uint16_t)>(st_q->q_raw_va) + q_off);
                const float4 qs = *reinterpret_cast<G_CPTR(float4)>(reinterpret_cast<G_CPTR(float)>(lay->q_scale_va) + q_off);
                float qf0, qf1, qf2, qf3;
                unpack_h2_word(qv.x, qf0, qf1); qf0 *= qs.x; qf1 *= qs.y;
                unpack_h2_word(qv.y, qf2, qf3); qf2 *= qs.z; qf3 *= qs.w;
                const float qm = fminf(1.0f, qk_clip / (sqrtf(wave_sum(qf0 * qf0 + qf1 * qf1 + qf2 * qf2 + qf3 * qf3)) + 1.0e-6f));
                qf0 = round_f16_f(qf0 * qm); if (win == 0u) qf0 = round_f16_f(qf0 * tau);
                qf1 = round_f16_f(qf1 * qm); if (win == 0u) qf1 = round_f16_f(qf1 * tau);
                qf2 = round_f16_f(qf2 * qm); if (win == 0u) qf2 = round_f16_f(qf2 * tau);
                qf3 = round_f16_f(qf3 * qm); if (win == 0u) qf3 = round_f16_f(qf3 * tau);

                if constexpr (IsFp16) {
                    q_p[g][0] = pack_h2_bits(qf0, qf1);
                    q_p[g][1] = pack_h2_bits(qf2, qf3);
                } else {
                    float amax = fmaxf(fmaxf(fabsf(qf0), fabsf(qf1)), fmaxf(fabsf(qf2), fabsf(qf3)));
                    float fsum = qf0 + qf1 + qf2 + qf3;
                    amax = fmaxf(amax, shfl_xor_f32<4>(amax)); fsum += shfl_xor_f32<4>(fsum);
                    amax = fmaxf(amax, shfl_xor_f32<2>(amax)); fsum += shfl_xor_f32<2>(fsum);
                    amax = fmaxf(amax, shfl_xor_f32<1>(amax)); fsum += shfl_xor_f32<1>(fsum);
                    q_sc_g[g] = amax * (1.0f / 127.0f);
                    q_fsum_g[g] = fsum;
                    const float q_inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    auto q1 = [q_inv](float x) -> uint32_t {
                        int q = static_cast<int>(rintf(x * q_inv));
                        q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
                        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
                    };
                    q_i8[g] = static_cast<int32_t>(q1(qf0) | (q1(qf1) << 8) | (q1(qf2) << 16) | (q1(qf3) << 24));
                }

                if (lane < (kDRel >> 1)) {
                    const uint64_t r_off = static_cast<uint64_t>(q_h) * kDRel + lane * 2u;
                    const uint32_t rr = *reinterpret_cast<G_CPTR(uint32_t)>(reinterpret_cast<G_CPTR(uint16_t)>(st_q->rel_raw_va) + r_off);
                    const float2 rs = *reinterpret_cast<G_CPTR(float2)>(reinterpret_cast<G_CPTR(float)>(lay->rel_scale_va) + r_off);
                    float r0, r1;
                    unpack_h2_word(rr, r0, r1);
                    r0 *= rs.x; r1 *= rs.y;
                    float rss = r0 * r0 + r1 * r1;
                    rss += shfl_xor_f32<1>(rss);
                    rss += shfl_xor_f32<2>(rss);
                    rss += shfl_xor_f32<4>(rss);
                    const float rm = fminf(1.0f, rel_clip / (sqrtf(rss) + 1.0e-6f));
                    r0 = round_f16_f(r0 * rm);
                    r1 = round_f16_f(r1 * rm);
                    if (win == 0u) { r0 = round_f16_f(r0 * tau); r1 = round_f16_f(r1 * tau); }
                    rel_p[g] = pack_h2_bits(r0, r1);
                }
            }
        }

        using g_u32_ptr = const uint32_t __attribute__((address_space(1))) *;
        g_u32_ptr blk_tbl = reinterpret_cast<g_u32_ptr>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.blk_tbl)));
        const uint64_t kv_pool_va = lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.kv_pool));
        g_u32_ptr rel_proj_u32 = reinterpret_cast<g_u32_ptr>(lds_uniform_u64(reinterpret_cast<uint64_t>(attn_smem.rel_proj_u32)));

        static constexpr float kLog2E = 1.4426950408889634f;
        static constexpr float kLn2 = 0.6931471805599453f;
        float m_max[Groups];
        float l_sum[Groups];
        float o0[Groups], o1[Groups], o2[Groups], o3[Groups];
        #pragma unroll
        for (uint32_t g = 0u; g < Groups; ++g) {
            m_max[g] = -1.0e30f;
            l_sum[g] = 0.0f;
            o0[g] = 0.0f; o1[g] = 0.0f; o2[g] = 0.0f; o3[g] = 0.0f;
        }
        const uint32_t g_idx = lane >> 3;
        const uint32_t sub_lane = lane & 7u;

        uint32_t cur_blk_idx = 0xFFFFFFFFu;
        uint32_t cur_phys_blk = 0u;
        auto get_k_slot = [&](uint32_t tok_p) -> uint64_t {
            const uint32_t eff_p = uniform_u32((win > 0u) ? (tok_p & (win - 1u)) : tok_p);
            const uint32_t b_idx = uniform_u32(eff_p >> 4u);
            if (b_idx != cur_blk_idx) {
                cur_blk_idx = b_idx;
                cur_phys_blk = uniform_u32(blk_tbl[b_idx]);
            }
            const uint32_t slot = uniform_u32(eff_p & 15u);
            return lds_uniform_u64(((static_cast<uint64_t>(cur_phys_blk) * HIX2_KV_BLOCK_SIZE + slot) * nkv + kv_h) * 2u);
        };
        const uint32_t rec_bytes = IsFp16 ? (kHeadDim * sizeof(uint16_t)) : kRecBytesI8;
        const uint64_t slot_stride_b = static_cast<uint64_t>(nkv) * 2u * rec_bytes;
        uint64_t k_addr = kv_pool_va + get_k_slot(p_lo) * rec_bytes;

        if constexpr (IsFp16) {
            const uint64_t lane_b = static_cast<uint64_t>(lane) * 8u;
            uint2 kv_cur = *reinterpret_cast<G_CPTR(uint2)>(k_addr + lane_b);
            uint2 vv_cur = *reinterpret_cast<G_CPTR(uint2)>(k_addr + rec_bytes + lane_b);

            auto step_fp16 = [&](uint2 kv_c, uint2 vv_c, uint32_t pw_c, bool has_rel_c) {
                float vf0, vf1, vf2, vf3;
                unpack_h2_word(vv_c.x, vf0, vf1);
                unpack_h2_word(vv_c.y, vf2, vf3);

                static_assert(Groups == 3u, "batched GQA loop expects Groups == 3");
                float dp0 = __builtin_amdgcn_fdot2(as_v2h(q_p[0][0]), as_v2h(kv_c.x), 0.0f, false);
                dp0 = __builtin_amdgcn_fdot2(as_v2h(q_p[0][1]), as_v2h(kv_c.y), dp0, false);
                float dp1 = __builtin_amdgcn_fdot2(as_v2h(q_p[1][0]), as_v2h(kv_c.x), 0.0f, false);
                dp1 = __builtin_amdgcn_fdot2(as_v2h(q_p[1][1]), as_v2h(kv_c.y), dp1, false);
                float dp2 = __builtin_amdgcn_fdot2(as_v2h(q_p[2][0]), as_v2h(kv_c.x), 0.0f, false);
                dp2 = __builtin_amdgcn_fdot2(as_v2h(q_p[2][1]), as_v2h(kv_c.y), dp2, false);

                float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f;
                if (has_rel_c && lane < (kDRel >> 1)) {
                    rb0 = __builtin_amdgcn_fdot2(as_v2h(rel_p[0]), as_v2h(pw_c), 0.0f, false);
                    rb1 = __builtin_amdgcn_fdot2(as_v2h(rel_p[1]), as_v2h(pw_c), 0.0f, false);
                    rb2 = __builtin_amdgcn_fdot2(as_v2h(rel_p[2]), as_v2h(pw_c), 0.0f, false);
                }

                float t0, t1, t2;
                t0 = shfl_xor_f32<16>(dp0); t1 = shfl_xor_f32<16>(dp1); t2 = shfl_xor_f32<16>(dp2);
                dp0 += t0; dp1 += t1; dp2 += t2;
                t0 = shfl_xor_f32<8>(dp0);  t1 = shfl_xor_f32<8>(dp1);  t2 = shfl_xor_f32<8>(dp2);
                dp0 += t0; dp1 += t1; dp2 += t2;

                float rel_b[3] = {0.0f, 0.0f, 0.0f};
                if (has_rel_c) {
                    float r0, r1, r2;
                    t0 = shfl_xor_f32<4>(dp0); t1 = shfl_xor_f32<4>(dp1); t2 = shfl_xor_f32<4>(dp2);
                    r0 = shfl_xor_f32<4>(rb0); r1 = shfl_xor_f32<4>(rb1); r2 = shfl_xor_f32<4>(rb2);
                    dp0 += t0; dp1 += t1; dp2 += t2; rb0 += r0; rb1 += r1; rb2 += r2;
                    t0 = shfl_xor_f32<2>(dp0); t1 = shfl_xor_f32<2>(dp1); t2 = shfl_xor_f32<2>(dp2);
                    r0 = shfl_xor_f32<2>(rb0); r1 = shfl_xor_f32<2>(rb1); r2 = shfl_xor_f32<2>(rb2);
                    dp0 += t0; dp1 += t1; dp2 += t2; rb0 += r0; rb1 += r1; rb2 += r2;
                    t0 = shfl_xor_f32<1>(dp0); t1 = shfl_xor_f32<1>(dp1); t2 = shfl_xor_f32<1>(dp2);
                    r0 = shfl_xor_f32<1>(rb0); r1 = shfl_xor_f32<1>(rb1); r2 = shfl_xor_f32<1>(rb2);
                    dp0 += t0; dp1 += t1; dp2 += t2; rb0 += r0; rb1 += r1; rb2 += r2;
                    rel_b[0] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, rb0)));
                    rel_b[1] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, rb1)));
                    rel_b[2] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, rb2)));
                } else {
                    t0 = shfl_xor_f32<4>(dp0); t1 = shfl_xor_f32<4>(dp1); t2 = shfl_xor_f32<4>(dp2);
                    dp0 += t0; dp1 += t1; dp2 += t2;
                    t0 = shfl_xor_f32<2>(dp0); t1 = shfl_xor_f32<2>(dp1); t2 = shfl_xor_f32<2>(dp2);
                    dp0 += t0; dp1 += t1; dp2 += t2;
                    t0 = shfl_xor_f32<1>(dp0); t1 = shfl_xor_f32<1>(dp1); t2 = shfl_xor_f32<1>(dp2);
                    dp0 += t0; dp1 += t1; dp2 += t2;
                }

                const float dp_arr[3] = {dp0, dp1, dp2};
                #pragma unroll
                for (uint32_t g = 0u; g < Groups; ++g) {
                    const float score_l2 = (dp_arr[g] * kAttnScale128 + rel_b[g]) * kLog2E;
                    const float new_m = fmaxf(m_max[g], score_l2);
                    const float alpha = hw_exp2_f32(m_max[g] - new_m);
                    const float pv = hw_exp2_f32(score_l2 - new_m);
                    l_sum[g] = l_sum[g] * alpha + pv;
                    o0[g] = o0[g] * alpha + pv * vf0;
                    o1[g] = o1[g] * alpha + pv * vf1;
                    o2[g] = o2[g] * alpha + pv * vf2;
                    o3[g] = o3[g] * alpha + pv * vf3;
                    m_max[g] = new_m;
                }
            };

            #pragma nounroll
            for (uint32_t p = p_lo; p + 1u < p_hi; ++p) {
                const uint32_t dist = uniform_u32(seq_pos - p);
                const bool has_rel = (dist < rel_extent);
                uint32_t pw = 0u;
                if (has_rel && lane < (kDRel >> 1)) {
                    pw = rel_proj_u32[static_cast<uint64_t>(dist) * (kDRel >> 1) + lane];
                }
                const uint32_t next_p = p + 1u;
                const uint32_t next_eff = uniform_u32((win > 0u) ? (next_p & (win - 1u)) : next_p);
                k_addr = ((next_eff & 15u) == 0u)
                    ? (kv_pool_va + get_k_slot(next_p) * rec_bytes)
                    : (k_addr + slot_stride_b);
                const uint2 kv_next = *reinterpret_cast<G_CPTR(uint2)>(k_addr + lane_b);
                const uint2 vv_next = *reinterpret_cast<G_CPTR(uint2)>(k_addr + rec_bytes + lane_b);
                step_fp16(kv_cur, vv_cur, pw, has_rel);
                kv_cur = kv_next;
                vv_cur = vv_next;
            }
            {
                const uint32_t dist = uniform_u32(seq_pos - (p_hi - 1u));
                const bool has_rel = (dist < rel_extent);
                uint32_t pw = 0u;
                if (has_rel && lane < (kDRel >> 1)) {
                    pw = rel_proj_u32[static_cast<uint64_t>(dist) * (kDRel >> 1) + lane];
                }
                step_fp16(kv_cur, vv_cur, pw, has_rel);
            }
        } else {
            const uint64_t lane_b = static_cast<uint64_t>(lane) * 4u;
            const uint64_t meta_b = kHeadDim + static_cast<uint64_t>(g_idx) * 4u;
            int32_t k_i8_cur = *reinterpret_cast<G_CPTR(int32_t)>(k_addr + lane_b);
            uint32_t v_i8_cur = *reinterpret_cast<G_CPTR(uint32_t)>(k_addr + kRecBytesI8 + lane_b);
            uint32_t k_m_cur = *reinterpret_cast<G_CPTR(uint32_t)>(k_addr + meta_b);
            uint32_t v_m_cur = *reinterpret_cast<G_CPTR(uint32_t)>(k_addr + kRecBytesI8 + meta_b);

            auto step_i8 = [&](int32_t k_i8_c, uint32_t v_i8_c, uint32_t k_m_c, uint32_t v_m_c, uint32_t pw_c, bool has_rel_c) {
                float k_sc, k_zp, v_sc, v_zp;
                unpack_h2_word(k_m_c, k_sc, k_zp);
                unpack_h2_word(v_m_c, v_sc, v_zp);
                const float vf0 = static_cast<float>(static_cast<int8_t>(v_i8_c & 0xFFu)) * v_sc + v_zp;
                const float vf1 = static_cast<float>(static_cast<int8_t>((v_i8_c >> 8) & 0xFFu)) * v_sc + v_zp;
                const float vf2 = static_cast<float>(static_cast<int8_t>((v_i8_c >> 16) & 0xFFu)) * v_sc + v_zp;
                const float vf3 = static_cast<float>(static_cast<int8_t>((v_i8_c >> 24) & 0xFFu)) * v_sc + v_zp;

                static_assert(Groups == 3u, "batched GQA loop expects Groups == 3");
                int gd0 = sdot4_i8(q_i8[0], k_i8_c, 0);
                int gd1 = sdot4_i8(q_i8[1], k_i8_c, 0);
                int gd2 = sdot4_i8(q_i8[2], k_i8_c, 0);
                float rb0 = 0.0f, rb1 = 0.0f, rb2 = 0.0f;
                if (has_rel_c && lane < (kDRel >> 1)) {
                    rb0 = __builtin_amdgcn_fdot2(as_v2h(rel_p[0]), as_v2h(pw_c), 0.0f, false);
                    rb1 = __builtin_amdgcn_fdot2(as_v2h(rel_p[1]), as_v2h(pw_c), 0.0f, false);
                    rb2 = __builtin_amdgcn_fdot2(as_v2h(rel_p[2]), as_v2h(pw_c), 0.0f, false);
                }

                float rel_b[3] = {0.0f, 0.0f, 0.0f};
                if (has_rel_c) {
                    int ti0, ti1, ti2;
                    float tr0, tr1, tr2;
                    ti0 = shfl_xor_i32<4>(gd0); ti1 = shfl_xor_i32<4>(gd1); ti2 = shfl_xor_i32<4>(gd2);
                    tr0 = shfl_xor_f32<4>(rb0); tr1 = shfl_xor_f32<4>(rb1); tr2 = shfl_xor_f32<4>(rb2);
                    gd0 += ti0; gd1 += ti1; gd2 += ti2; rb0 += tr0; rb1 += tr1; rb2 += tr2;
                    ti0 = shfl_xor_i32<2>(gd0); ti1 = shfl_xor_i32<2>(gd1); ti2 = shfl_xor_i32<2>(gd2);
                    tr0 = shfl_xor_f32<2>(rb0); tr1 = shfl_xor_f32<2>(rb1); tr2 = shfl_xor_f32<2>(rb2);
                    gd0 += ti0; gd1 += ti1; gd2 += ti2; rb0 += tr0; rb1 += tr1; rb2 += tr2;
                    ti0 = shfl_xor_i32<1>(gd0); ti1 = shfl_xor_i32<1>(gd1); ti2 = shfl_xor_i32<1>(gd2);
                    tr0 = shfl_xor_f32<1>(rb0); tr1 = shfl_xor_f32<1>(rb1); tr2 = shfl_xor_f32<1>(rb2);
                    gd0 += ti0; gd1 += ti1; gd2 += ti2; rb0 += tr0; rb1 += tr1; rb2 += tr2;
                    rel_b[0] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, rb0)));
                    rel_b[1] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, rb1)));
                    rel_b[2] = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, rb2)));
                } else {
                    int ti0, ti1, ti2;
                    ti0 = shfl_xor_i32<4>(gd0); ti1 = shfl_xor_i32<4>(gd1); ti2 = shfl_xor_i32<4>(gd2);
                    gd0 += ti0; gd1 += ti1; gd2 += ti2;
                    ti0 = shfl_xor_i32<2>(gd0); ti1 = shfl_xor_i32<2>(gd1); ti2 = shfl_xor_i32<2>(gd2);
                    gd0 += ti0; gd1 += ti1; gd2 += ti2;
                    ti0 = shfl_xor_i32<1>(gd0); ti1 = shfl_xor_i32<1>(gd1); ti2 = shfl_xor_i32<1>(gd2);
                    gd0 += ti0; gd1 += ti1; gd2 += ti2;
                }

                float gs0 = (sub_lane == 0u) ? ((q_sc_g[0] * k_sc) * static_cast<float>(gd0) + k_zp * q_fsum_g[0]) : 0.0f;
                float gs1 = (sub_lane == 0u) ? ((q_sc_g[1] * k_sc) * static_cast<float>(gd1) + k_zp * q_fsum_g[1]) : 0.0f;
                float gs2 = (sub_lane == 0u) ? ((q_sc_g[2] * k_sc) * static_cast<float>(gd2) + k_zp * q_fsum_g[2]) : 0.0f;
                float tf0, tf1, tf2;
                tf0 = shfl_xor_f32<16>(gs0); tf1 = shfl_xor_f32<16>(gs1); tf2 = shfl_xor_f32<16>(gs2);
                gs0 += tf0; gs1 += tf1; gs2 += tf2;
                tf0 = shfl_xor_f32<8>(gs0);  tf1 = shfl_xor_f32<8>(gs1);  tf2 = shfl_xor_f32<8>(gs2);
                gs0 += tf0; gs1 += tf1; gs2 += tf2;
                gs0 = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, gs0)));
                gs1 = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, gs1)));
                gs2 = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, gs2)));
                const float gs_arr[3] = {gs0, gs1, gs2};
                #pragma unroll
                for (uint32_t g = 0u; g < Groups; ++g) {
                    const float score_l2 = (gs_arr[g] * kAttnScale128 + rel_b[g]) * kLog2E;
                    const float new_m = fmaxf(m_max[g], score_l2);
                    const float alpha = hw_exp2_f32(m_max[g] - new_m);
                    const float pv = hw_exp2_f32(score_l2 - new_m);
                    l_sum[g] = l_sum[g] * alpha + pv;
                    o0[g] = o0[g] * alpha + pv * vf0;
                    o1[g] = o1[g] * alpha + pv * vf1;
                    o2[g] = o2[g] * alpha + pv * vf2;
                    o3[g] = o3[g] * alpha + pv * vf3;
                    m_max[g] = new_m;
                }
            };

            #pragma nounroll
            for (uint32_t p = p_lo; p + 1u < p_hi; ++p) {
                const uint32_t dist = uniform_u32(seq_pos - p);
                const bool has_rel = (dist < rel_extent);
                uint32_t pw = 0u;
                if (has_rel && lane < (kDRel >> 1)) {
                    pw = rel_proj_u32[static_cast<uint64_t>(dist) * (kDRel >> 1) + lane];
                }
                const uint32_t next_p = p + 1u;
                const uint32_t next_eff = uniform_u32((win > 0u) ? (next_p & (win - 1u)) : next_p);
                k_addr = ((next_eff & 15u) == 0u)
                    ? (kv_pool_va + get_k_slot(next_p) * rec_bytes)
                    : (k_addr + slot_stride_b);
                const int32_t k_i8_nxt = *reinterpret_cast<G_CPTR(int32_t)>(k_addr + lane_b);
                const uint32_t v_i8_nxt = *reinterpret_cast<G_CPTR(uint32_t)>(k_addr + kRecBytesI8 + lane_b);
                const uint32_t k_m_nxt = *reinterpret_cast<G_CPTR(uint32_t)>(k_addr + meta_b);
                const uint32_t v_m_nxt = *reinterpret_cast<G_CPTR(uint32_t)>(k_addr + kRecBytesI8 + meta_b);
                step_i8(k_i8_cur, v_i8_cur, k_m_cur, v_m_cur, pw, has_rel);
                k_i8_cur = k_i8_nxt;
                v_i8_cur = v_i8_nxt;
                k_m_cur = k_m_nxt;
                v_m_cur = v_m_nxt;
            }
            {
                const uint32_t dist = uniform_u32(seq_pos - (p_hi - 1u));
                const bool has_rel = (dist < rel_extent);
                uint32_t pw = 0u;
                if (has_rel && lane < (kDRel >> 1)) {
                    pw = rel_proj_u32[static_cast<uint64_t>(dist) * (kDRel >> 1) + lane];
                }
                step_i8(k_i8_cur, v_i8_cur, k_m_cur, v_m_cur, pw, has_rel);
            }
        }

        G_CPTR(Hix2MegaState) __restrict__ st_out = uniform_st(state_va);
        #pragma unroll
        for (uint32_t g = 0u; g < Groups; ++g) {
            const uint64_t split_slot = static_cast<uint64_t>(hq0 + g) * num_splits + s_idx;
            if (lane == 0u) {
                reinterpret_cast<G_PTR(float)>(st_out->split_m_va)[split_slot] = (l_sum[g] > 0.0f) ? (m_max[g] * kLn2) : -1.0e30f;
                reinterpret_cast<G_PTR(float)>(st_out->split_l_va)[split_slot] = l_sum[g];
            }
            *reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float)>(st_out->split_o_va) + split_slot * kHeadDim + lane * 4u) =
                make_float4(o0[g], o1[g], o2[g], o3[g]);
        }
    }
}

extern "C" __global__ __launch_bounds__(kMegaThreads)
__attribute__((amdgpu_waves_per_eu(8, 16)))
void hix2_decode_megakernel(uint64_t state_va) {
    __shared__ union {
        struct {
            float lds2[5 * kMegaWaves];
            float lds_inv[16];
            float lds_w[64];
            float lds_sq[4];
        } ar;
        struct {
            uint4 xs4[864];
        } gemv;
        struct {
            float lds_sq[4];
            float val[128];
        } kv;
        struct {
            G_CPTR(Hix2VisitDesc) vis;
            G_CPTR(Hix2LayerDesc) lay;
            G_CPTR(uint32_t) blk_tbl;
            G_CPTR(uint8_t) kv_pool;
            G_CPTR(uint32_t) rel_proj_u32;
            uint32_t seq_pos;
            uint32_t kv_mode;
            uint32_t win;
            uint32_t lo_tok;
            uint32_t base_lo;
            uint32_t sk_shift;
            uint32_t num_splits;
            uint32_t total_kv_splits;
            float tau;
        } attn;
        struct {
            uint4 x_lds[288];
            float kred[8][4][32];
            uint32_t cb4[256];
            uint32_t cb3[64];
            uint32_t cb2[16];
        } hi2_sk;
        struct {
            float w[256];
            float o_hi[128];
            float m_w[kMegaWaves];
            float l_w[kMegaWaves];
        } c3;
        struct {
            float glow[576];
            uint4 glow_f16[72];
            float lds2[kMegaWaves];
        } msg;
        struct {
            float val[kMegaWaves];
            uint32_t idx[kMegaWaves];
        } lm;
        Hix2SampleSmem sample;
    } smem;

    __shared__ struct {
        uint64_t seen_seq;
        uint64_t t0_clk;
        uint64_t out_logits_va;
        uint64_t taps_bf16_va;
        uint32_t step_gen;
        uint32_t n_blocks;
        uint32_t n_pre;
        uint32_t n_prev;
        uint32_t num_visits;
        uint32_t cmd;
        uint32_t seq_pos;
        uint32_t token_id;
        uint32_t kv_mode;
        uint32_t dense_mode;
        uint32_t vocab_size;
        uint32_t capture_taps;
        uint32_t cta;
        uint32_t mega_ctas;
        float softcap;
        float temperature;
        float top_p;
        float rand_u01;
        uint32_t top_k;
        uint32_t router_ids[8];
    } s_loop;

#define MEGA_PHASE_CTA_TID \
    const uint32_t cta = uniform_u32(s_loop.cta); \
    const uint32_t tid = phase_u32(static_cast<uint32_t>(threadIdx.x))

#define MEGA_PHASE_WAVES \
    MEGA_PHASE_CTA_TID; \
    const uint32_t wave = uniform_u32(tid >> 5); \
    const uint32_t lane = tid & 31u; \
    const uint32_t global_wave = uniform_u32(cta * kMegaWaves + wave); \
    const uint32_t total_waves = uniform_u32(s_loop.mega_ctas * kMegaWaves)

    if (static_cast<uint32_t>(threadIdx.x) == 0u) {
        const uint32_t mc = uniform_st(state_va)->mega_ctas;
        s_loop.seen_seq = 0ull;
        s_loop.t0_clk = 0ull;
        s_loop.out_logits_va = 0ull;
        s_loop.taps_bf16_va = 0ull;
        s_loop.step_gen = 0u;
        s_loop.n_blocks = 0u;
        s_loop.n_pre = 0u;
        s_loop.n_prev = 0u;
        s_loop.num_visits = HIX2_NUM_VISITS;
        s_loop.cmd = 0u;
        s_loop.seq_pos = 0u;
        s_loop.token_id = 0u;
        s_loop.kv_mode = 0u;
        s_loop.dense_mode = 0u;
        s_loop.vocab_size = 0u;
        s_loop.capture_taps = 0u;
        s_loop.cta = static_cast<uint32_t>(blockIdx.x);
        s_loop.mega_ctas = (mc != 0u) ? mc : HIX2_MEGA_CTAS;
        s_loop.softcap = 0.0f;
        s_loop.temperature = 0.0f;
        s_loop.top_p = 1.0f;
        s_loop.rand_u01 = 0.0f;
        s_loop.top_k = 0u;
    }
    __syncthreads();

    #pragma nounroll
    while (true) {
        if (uniform_u32(phase_u32(s_loop.cta)) == 0u && phase_u32(static_cast<uint32_t>(threadIdx.x)) == 0u) {
            G_PTR(volatile Hix2StepPacket) pkt = reinterpret_cast<G_PTR(volatile Hix2StepPacket)>(uniform_st(state_va)->step_pkt_va);
            const uint64_t cur_seen = s_loop.seen_seq;
            do {
                const uint64_t next_seq = __atomic_load_n(const_cast<G_PTR(uint64_t)>(&pkt->doorbell_seq), __ATOMIC_ACQUIRE);
                if (next_seq > cur_seen) break;
                __builtin_amdgcn_s_sleep(1);
            } while (true);
            s_loop.t0_clk = gpu_wall_clock64();
        }
        mega_grid_sync<true, true, true>(state_va, &s_loop.step_gen);
        if (__builtin_expect(hix2_mega_sync_aborted(s_loop.step_gen), 0)) {
            if (uniform_u32(phase_u32(s_loop.cta)) == 0u && phase_u32(static_cast<uint32_t>(threadIdx.x)) == 0u) {
                G_PTR(volatile Hix2StepPacket) pkt = reinterpret_cast<G_PTR(volatile Hix2StepPacket)>(uniform_st(state_va)->step_pkt_va);
                const uint64_t abort_seq = __atomic_load_n(const_cast<G_PTR(uint64_t)>(&pkt->doorbell_seq), __ATOMIC_ACQUIRE);
                pkt->status = HIX2_STEP_STATUS_ABORT;
                pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                __atomic_store_n(const_cast<G_PTR(uint64_t)>(&pkt->complete_seq), abort_seq, __ATOMIC_RELEASE);
            }
            break;
        }

        {
            MEGA_PHASE_CTA_TID;
            G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
            G_PTR(volatile Hix2StepPacket) pkt = reinterpret_cast<G_PTR(volatile Hix2StepPacket)>(st->step_pkt_va);
            if (tid == 0u) {
                const uint32_t cmd = __atomic_load_n(const_cast<G_PTR(uint32_t)>(&pkt->cmd), __ATOMIC_ACQUIRE);
                s_loop.cmd = cmd;
                if (cmd != HIX2_STEP_CMD_SHUTDOWN) {
                    s_loop.seen_seq = __atomic_load_n(const_cast<G_PTR(uint64_t)>(&pkt->doorbell_seq), __ATOMIC_ACQUIRE);
                    const uint32_t pv = pkt->num_visits;
                    s_loop.num_visits = (pv != 0u) ? pv : HIX2_NUM_VISITS;
                    s_loop.seq_pos = pkt->seq_pos;
                    s_loop.token_id = pkt->token_id;
                    s_loop.kv_mode = pkt->kv_mode;
                    s_loop.dense_mode = pkt->dense_mode;
                    s_loop.vocab_size = pkt->vocab_size;
                    s_loop.capture_taps = pkt->capture_taps;
                    s_loop.softcap = pkt->softcap;
                    s_loop.temperature = pkt->temperature;
                    s_loop.top_p = pkt->top_p;
                    s_loop.rand_u01 = pkt->rand_u01;
                    s_loop.top_k = pkt->top_k;
                    s_loop.out_logits_va = pkt->out_logits_va;
                    s_loop.taps_bf16_va = pkt->taps_bf16_va;
                    s_loop.n_blocks = 0u;
                    s_loop.n_pre = 0u;
                    s_loop.n_prev = 0u;
                }
            }
            __syncthreads();
            const uint32_t u_cmd = __builtin_amdgcn_readfirstlane(s_loop.cmd);
            if (u_cmd == HIX2_STEP_CMD_SHUTDOWN) {
                break;
            }

            // 0. Embedding + embed_norm -> hidden_va
            if (cta == 0u) {
                const uint32_t H = st->hidden_size;
                G_CPTR(uint16_t) emb_row = reinterpret_cast<G_CPTR(uint16_t)>(st->embed_table_va) + static_cast<uint64_t>(s_loop.token_id) * H;
                G_CPTR(float) ew = reinterpret_cast<G_CPTR(float)>(st->embed_norm_w_va);
                G_PTR(float) hid = reinterpret_cast<G_PTR(float)>(st->hidden_va);
                float sq = 0.0f;
                for (uint32_t h = tid; h < H; h += kMegaThreads) {
                    const float x = h_bits2f(emb_row[h]);
                    sq += x * x;
                }
                const float inv = rsqrtf(cta64_sum(sq, smem.ar.lds2) / static_cast<float>(H) + st->rms_eps);
                for (uint32_t h = tid; h < H; h += kMegaThreads) {
                    hid[h] = h_bits2f(emb_row[h]) * inv * ew[h];
                }
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
        }

        #pragma nounroll
        for (uint32_t v = 0u; v < uniform_u32(s_loop.num_visits); v = uniform_u32(v + 1u)) {
            {
                MEGA_PHASE_CTA_TID;
                G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                const uint32_t H = st->hidden_size;

                const uint32_t g_stride = uniform_u32(s_loop.mega_ctas * kMegaThreads);
                if (v == st->loop_start) {
                    if (tid == 0u) s_loop.n_pre = s_loop.n_blocks;
                    for (uint32_t gidx = cta * kMegaThreads + tid; gidx < H; gidx += g_stride) {
                        reinterpret_cast<G_PTR(float)>(st->pre_hidden_va)[gidx] = reinterpret_cast<G_CPTR(float)>(st->hidden_va)[gidx];
                    }
                    __syncthreads();
                }

                if (vis->has_msgs != 0u && vis->layer_idx == st->loop_start) {
                    const uint32_t n_pre_cur = s_loop.n_pre;
                    const uint32_t n_blocks_cur = s_loop.n_blocks;
                    const uint32_t n_prev_cur = (n_blocks_cur > (n_pre_cur + 1u)) ? (n_blocks_cur - n_pre_cur - 1u) : 0u;
                    for (uint32_t gidx = cta * kMegaThreads + tid; gidx < H; gidx += g_stride) {
                        G_CPTR(float) hid_in = reinterpret_cast<G_CPTR(float)>(st->hidden_va);
                        G_PTR(float) prev_h = reinterpret_cast<G_PTR(float)>(st->prev_hidden_va);
                        G_CPTR(float) pre_h = reinterpret_cast<G_CPTR(float)>(st->pre_hidden_va);
                        prev_h[gidx] = hid_in[gidx];
                        for (uint32_t b = 0u; b < n_prev_cur; ++b) {
                            G_CPTR(float) src_blk = reinterpret_cast<G_CPTR(float)>(st->block_states_va) + static_cast<uint64_t>(n_pre_cur + 1u + b) * H;
                            G_PTR(float) dst_blk = reinterpret_cast<G_PTR(float)>(st->prev_blocks_va) + static_cast<uint64_t>(b) * H;
                            dst_blk[gidx] = src_blk[gidx];
                        }
                        reinterpret_cast<G_PTR(float)>(st->hidden_va)[gidx] = pre_h[gidx];
                    }
                    __syncthreads();
                    if (tid == 0u) {
                        s_loop.n_prev = n_prev_cur;
                        s_loop.n_blocks = n_pre_cur;
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }

                if (s_loop.capture_taps != 0u && vis->tap_slot != HIX2_TAP_NONE && s_loop.taps_bf16_va != 0ull) {
                    for (uint32_t gidx = cta * kMegaThreads + tid; gidx < H; gidx += g_stride) {
                        const float hv = reinterpret_cast<G_CPTR(float)>(st->hidden_va)[gidx];
                        store_slc_u16(&reinterpret_cast<G_PTR(uint16_t)>(s_loop.taps_bf16_va)[static_cast<uint64_t>(vis->tap_slot) * H + gidx], f2bf16_rtne_bits(hv));
                    }
                }

                if (vis->has_msgs != 0u) {
                    const uint32_t msg_cta = (s_loop.mega_ctas > 1u) ? 1u : 0u;
                    if (cta == msg_cta) {
                        compute_attn_res_cta0(
                            reinterpret_cast<G_CPTR(float)>(st->prev_blocks_va),
                            s_loop.n_prev,
                            reinterpret_cast<G_CPTR(float)>(st->prev_hidden_va),
                            reinterpret_cast<G_CPTR(float)>(vis->msg_query_va),
                            nullptr,
                            reinterpret_cast<G_PTR(float)>(st->messages_va),
                            nullptr,
                            4u,
                            H,
                            st->rms_eps,
                            smem.ar.lds2,
                            smem.ar.lds_inv,
                            smem.ar.lds_w);
                        if (msg_cta == 0u) __syncthreads();
                    }
                }
            }

            // Stage A: Attention Input -> hq, hk, hv
            {
                MEGA_PHASE_WAVES;
                G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                G_CPTR(Hix2LayerDesc) lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;
                const uint32_t g_ar = (lay->is_sliding != 0u) ? 1u : 3u;

                if (vis->layer_idx == 0u) {
                    if (cta == 0u) {
                        G_CPTR(float4) hid4 = reinterpret_cast<G_CPTR(float4)>(st->hidden_va);
                        G_CPTR(float4) nw4 = reinterpret_cast<G_CPTR(float4)>(lay->attn_norm_w_va);
                        G_PTR(uint2) hq2 = reinterpret_cast<G_PTR(uint2)>(st->hq_va);
                        G_PTR(uint2) hk2 = reinterpret_cast<G_PTR(uint2)>(st->hk_va);
                        G_PTR(uint2) hv2 = reinterpret_cast<G_PTR(uint2)>(st->hv_va);
                        const uint32_t h4_cnt = H >> 2;
                        float sq = 0.0f;
                        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                            const float4 x = hid4[h4];
                            sq += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
                        }
                        const float inv = rsqrtf(cta64_sum(sq, smem.ar.lds2) / static_cast<float>(H) + st->rms_eps);
                        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                            const float4 x = hid4[h4];
                            const float4 w = nw4[h4];
                            const uint2 yh = make_uint2(
                                pack_h2_bits(x.x * inv * w.x, x.y * inv * w.y),
                                pack_h2_bits(x.z * inv * w.z, x.w * inv * w.w));
                            hq2[h4] = yh; hk2[h4] = yh; hv2[h4] = yh;
                        }
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                } else {
                    if (cta == 0u) {
                        compute_attn_res_cta0(
                            reinterpret_cast<G_CPTR(float)>(st->block_states_va),
                            s_loop.n_blocks,
                            reinterpret_cast<G_CPTR(float)>(st->hidden_va),
                            reinterpret_cast<G_CPTR(float)>(lay->attn_ar_q_va),
                            (vis->has_msgs == 0u) ? reinterpret_cast<G_CPTR(float)>(lay->attn_norm_w_va) : nullptr,
                            reinterpret_cast<G_PTR(float)>(st->ar_qkv_va),
                            (vis->has_msgs == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(st->hq_va) : nullptr,
                            g_ar,
                            H,
                            st->rms_eps,
                            smem.ar.lds2,
                            smem.ar.lds_inv,
                            smem.ar.lds_w);
                        if (vis->has_msgs == 0u) {
                            G_CPTR(uint4) src_k = reinterpret_cast<G_CPTR(uint4)>(st->hq_va + static_cast<uint64_t>(g_ar == 3u ? H : 0u) * sizeof(uint16_t));
                            G_CPTR(uint4) src_v = reinterpret_cast<G_CPTR(uint4)>(st->hq_va + static_cast<uint64_t>(g_ar == 3u ? 2u * H : 0u) * sizeof(uint16_t));
                            G_PTR(uint4) dst_k = reinterpret_cast<G_PTR(uint4)>(st->hk_va);
                            G_PTR(uint4) dst_v = reinterpret_cast<G_PTR(uint4)>(st->hv_va);
                            for (uint32_t h = tid; h < (H >> 3); h += kMegaThreads) {
                                dst_k[h] = src_k[h];
                                dst_v[h] = src_v[h];
                            }
                        }
                    }
                    if (vis->has_msgs != 0u) {
                        mega_grid_sync(state_va, &s_loop.step_gen);
                        G_CPTR(Hix2MegaState) __restrict__ st2 = uniform_st(state_va);
                        G_CPTR(Hix2VisitDesc) vis2 = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st2->visits_va)[v];
                        G_CPTR(Hix2LayerDesc) lay2 = uniform_lay(st2, vis2);

                        // Fuse cat_norm directly into smem.gemv.xs4 + Split-K=3 qkv_msg_wd across all mega_ctas (-24 barriers)
                        const bool w8a16 = (uniform_u32(s_loop.dense_mode) == HIX2_DENSE_MODE_W8A16);
                        {
                            const uint32_t mc = uniform_u32(s_loop.mega_ctas);
                            const bool multi_s = (mc < 3u);
                            uint32_t s_start = 0u, local_cta = 0u, s_ctas = 0u;
                            if (!multi_s) {
                                partition_ctas(cta, mc, 3u, s_start, local_cta, s_ctas);
                            } else {
                                s_start = cta;
                                local_cta = 0u;
                                s_ctas = 1u;
                            }
                            const uint32_t s_step = uniform_u32(multi_s ? mc : 3u);
                            const uint32_t gate_rank = uniform_u32(st2->gate_rank);
                            const uint32_t n_v4 = uniform_u32((2u * H) >> 3);
                            const uint32_t h4_cnt = H >> 2;
                            const uint32_t u_wd_nv4 = uniform_u32(w8a16 ? ((2u * H) >> 4) : n_v4);
                            const uint32_t tot_wd_tasks = uniform_u32(gate_rank * 3u);
                            const uint32_t stride_w = uniform_u32(s_ctas * kMegaWaves);
                            for (uint32_t s_wd = s_start; s_wd < 3u; s_wd = uniform_u32(s_wd + s_step)) {
                                const uint32_t x_slot_wd = uniform_u32((lay2->is_sliding != 0u) ? 0u : s_wd);
                                G_CPTR(float4) x_s4 = reinterpret_cast<G_CPTR(float4)>(st2->ar_qkv_va + static_cast<uint64_t>(x_slot_wd) * H * sizeof(float));
                                G_CPTR(float4) m_s4 = reinterpret_cast<G_CPTR(float4)>(st2->messages_va + static_cast<uint64_t>(s_wd) * H * sizeof(float));
                                float sq_h = 0.0f, sq_m = 0.0f;
                                for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                                    const float4 xv = x_s4[h4];
                                    const float4 mv = m_s4[h4];
                                    sq_h += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                                    sq_m += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
                                }
                                wave_sum2(sq_h, sq_m);
                                __syncthreads();
                                if (lane == 0u) {
                                    smem.ar.lds2[wave] = sq_h;
                                    smem.ar.lds2[kMegaWaves + wave] = sq_m;
                                }
                                __syncthreads();
                                float tot_h = 0.0f, tot_m = 0.0f;
                                #pragma unroll
                                for (int w = 0; w < kMegaWaves; ++w) {
                                    tot_h += smem.ar.lds2[w];
                                    tot_m += smem.ar.lds2[kMegaWaves + w];
                                }
                                const float inv_h = rsqrtf(tot_h / static_cast<float>(H) + st2->rms_eps);
                                const float inv_m = rsqrtf(tot_m / static_cast<float>(H) + st2->rms_eps);
                                __syncthreads();
                                uint2* xs2_x = reinterpret_cast<uint2*>(smem.gemv.xs4);
                                uint2* xs2_m = reinterpret_cast<uint2*>(smem.gemv.xs4 + (H >> 3));
                                for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                                    const float4 xv = x_s4[h4];
                                    const float4 mv = m_s4[h4];
                                    xs2_x[h4] = make_uint2(pack_h2_bits(xv.x * inv_h, xv.y * inv_h), pack_h2_bits(xv.z * inv_h, xv.w * inv_h));
                                    xs2_m[h4] = make_uint2(pack_h2_bits(mv.x * inv_m, mv.y * inv_m), pack_h2_bits(mv.z * inv_m, mv.w * inv_m));
                                }
                                __syncthreads();
                                for (uint32_t local_wave = uniform_u32(local_cta * kMegaWaves + wave);
                                     local_wave < tot_wd_tasks;
                                     local_wave = uniform_u32(local_wave + stride_w)) {
                                    const uint32_t gr = uniform_u32(local_wave / 3u);
                                    const uint32_t ks = uniform_u32(local_wave - gr * 3u);
                                    const uint32_t k0_v4 = uniform_u32((u_wd_nv4 * ks) / 3u);
                                    const uint32_t k1_v4 = uniform_u32((u_wd_nv4 * (ks + 1u)) / 3u);
                                    float part;
                                    if (w8a16) {
                                        const uint64_t wd_row = lds_uniform_u64(
                                            lay2->qkv_msg_wd_i8_va + (static_cast<uint64_t>(s_wd) * gate_rank + gr) * (2u * H));
                                        part = dot2_w8a16_lds_r1_splitk<2>(smem.gemv.xs4, wd_row, k0_v4, k1_v4, lane);
                                    } else {
                                        const uint64_t wd_row = lds_uniform_u64(
                                            lay2->qkv_msg_wd_va + (static_cast<uint64_t>(s_wd) * gate_rank + gr) * (2u * H) * sizeof(uint16_t));
                                        part = dot2_f16_lds_r1_splitk<2>(smem.gemv.xs4, wd_row, k0_v4, k1_v4, lane);
                                    }
                                    if (lane == 0u) {
                                        reinterpret_cast<G_PTR(float)>(st2->logits_va)[(static_cast<uint64_t>(s_wd) * gate_rank + gr) * 3u + ks] = part;
                                    }
                                }
                                if (multi_s) __syncthreads();
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);

                        // Vectorized full-GPU wf/wg mix across all 576 waves (reduces Split-K=3 partials into smem.msg.glow/glow_f16)
                        {
                            const uint32_t gate_rank = uniform_u32(st2->gate_rank);
                            const uint32_t g4_cnt = uniform_u32(gate_rank >> 2);
                            {
                                __syncthreads();
                                G_CPTR(float) gl_p = reinterpret_cast<G_CPTR(float)>(st2->logits_va);
                                G_CPTR(float) wd_sc = reinterpret_cast<G_CPTR(float)>(lay2->qkv_msg_wd_scale_va);
                                uint16_t* gl16 = reinterpret_cast<uint16_t*>(smem.msg.glow_f16);
                                for (uint32_t i = tid; i < 3u * gate_rank; i += kMegaThreads) {
                                    const float gv = gl_p[i * 3u + 0u] + gl_p[i * 3u + 1u] + gl_p[i * 3u + 2u];
                                    if (w8a16) {
                                        gl16[i] = f2h_bits(gv * wd_sc[i]);
                                    } else {
                                        smem.msg.glow[i] = gv;
                                    }
                                }
                                __syncthreads();
                            }
                            const uint32_t tot_rows = uniform_u32(3u * H);
                            if (w8a16) {
                                const uint32_t hi = lane >> 4;
                                const uint32_t sl = lane & 15u;
                                const uint32_t u_gr = uniform_u32(gate_rank);
                                const uint32_t u_g_nv4 = uniform_u32(u_gr >> 4);
                                const __amdgpu_buffer_rsrc_t rsrc_f = make_buf_rsrc(lds_uniform_u64(lay2->qkv_msg_wf_i8_va), uniform_u32(tot_rows * u_gr));
                                const __amdgpu_buffer_rsrc_t rsrc_g = make_buf_rsrc(lds_uniform_u64(lay2->qkv_msg_wg_i8_va), uniform_u32(tot_rows * u_gr));
                                G_CPTR(float) wf_sc = reinterpret_cast<G_CPTR(float)>(lay2->qkv_msg_wf_scale_va);
                                G_CPTR(float) wg_sc = reinterpret_cast<G_CPTR(float)>(lay2->qkv_msg_wg_scale_va);
                                const uint32_t tot_pairs = uniform_u32(tot_rows >> 1);
                                #pragma nounroll
                                for (uint32_t pair = global_wave; pair < tot_pairs; pair = uniform_u32(pair + total_waves)) {
                                    const uint32_t r0 = uniform_u32(pair * 2u);
                                    const uint32_t s = uniform_u32((r0 < H) ? 0u : ((r0 < 2u * H) ? 1u : 2u));
                                    const uint32_t x_slot = uniform_u32((lay2->is_sliding != 0u) ? 0u : s);
                                    const uint4* gl_f16_s = smem.msg.glow_f16 + s * (gate_rank >> 3);
                                    const uint32_t s_off = uniform_u32(r0 * u_gr);
                                    const uint32_t voff = hi * u_gr + sl * 16u;
                                    float df = 0.0f, dm = 0.0f;
                                    if (sl < u_g_nv4) {
                                        const v4u32 wf = __builtin_amdgcn_raw_buffer_load_b128(rsrc_f, voff, s_off, 2);
                                        const v4u32 wg = __builtin_amdgcn_raw_buffer_load_b128(rsrc_g, voff, s_off, 2);
                                        const uint4 xa = gl_f16_s[sl * 2u + 0u];
                                        const uint4 xb = gl_f16_s[sl * 2u + 1u];
                                        df = dot4_u8_f16_pair(wf[0], xa.x, xa.y, df);
                                        df = dot4_u8_f16_pair(wf[1], xa.z, xa.w, df);
                                        df = dot4_u8_f16_pair(wf[2], xb.x, xb.y, df);
                                        df = dot4_u8_f16_pair(wf[3], xb.z, xb.w, df);
                                        dm = dot4_u8_f16_pair(wg[0], xa.x, xa.y, dm);
                                        dm = dot4_u8_f16_pair(wg[1], xa.z, xa.w, dm);
                                        dm = dot4_u8_f16_pair(wg[2], xb.x, xb.y, dm);
                                        dm = dot4_u8_f16_pair(wg[3], xb.z, xb.w, dm);
                                    }
                                    float tf, tm;
                                    tf = shfl_xor_f32<8>(df); tm = shfl_xor_f32<8>(dm); df += tf; dm += tm;
                                    tf = shfl_xor_f32<4>(df); tm = shfl_xor_f32<4>(dm); df += tf; dm += tm;
                                    tf = shfl_xor_f32<2>(df); tm = shfl_xor_f32<2>(dm); df += tf; dm += tm;
                                    tf = shfl_xor_f32<1>(df); tm = shfl_xor_f32<1>(dm); df += tf; dm += tm;
                                    if (sl == 0u) {
                                        const uint32_t row = r0 + hi;
                                        const uint32_t h = row - s * H;
                                        df *= wf_sc[row];
                                        dm *= wg_sc[row];
                                        const float x_v = reinterpret_cast<G_CPTR(float)>(st2->ar_qkv_va)[static_cast<uint64_t>(x_slot) * H + h];
                                        const float m_v = reinterpret_cast<G_CPTR(float)>(st2->messages_va)[static_cast<uint64_t>(s) * H + h];
                                        reinterpret_cast<G_PTR(float)>(st2->gated_va)[static_cast<uint64_t>(s) * H + h] =
                                            (1.0f - tanhf(df)) * x_v + tanhf(dm) * m_v;
                                    }
                                }
                            } else
                            {
                                #pragma nounroll
                                for (uint32_t row = global_wave; row < tot_rows; row += total_waves) {
                                    const uint32_t s = (row < H) ? 0u : ((row < 2u * H) ? 1u : 2u);
                                    const uint32_t h = row - s * H;
                                    const uint32_t x_slot = (lay2->is_sliding != 0u) ? 0u : s;
                                    G_CPTR(float4) wf4_row = reinterpret_cast<G_CPTR(float4)>(lay2->qkv_msg_wf_va + static_cast<uint64_t>(s) * H * gate_rank * sizeof(float)) + static_cast<uint64_t>(h) * g4_cnt;
                                    G_CPTR(float4) wg4_row = reinterpret_cast<G_CPTR(float4)>(lay2->qkv_msg_wg_va + static_cast<uint64_t>(s) * H * gate_rank * sizeof(float)) + static_cast<uint64_t>(h) * g4_cnt;
                                    const float4* gl4 = reinterpret_cast<const float4*>(smem.msg.glow + s * gate_rank);
                                    float df = 0.0f, dm = 0.0f;
                                    for (uint32_t r = lane; r < g4_cnt; r += kWave) {
                                        const float4 g = gl4[r];
                                        const float4 wf4 = load_nt_f4(wf4_row + r);
                                        const float4 wg4 = load_nt_f4(wg4_row + r);
                                        df += wf4.x * g.x + wf4.y * g.y + wf4.z * g.z + wf4.w * g.w;
                                        dm += wg4.x * g.x + wg4.y * g.y + wg4.z * g.z + wg4.w * g.w;
                                    }
                                    wave_sum2(df, dm);
                                    if (lane == 0u) {
                                        const float x_v = reinterpret_cast<G_CPTR(float)>(st2->ar_qkv_va)[static_cast<uint64_t>(x_slot) * H + h];
                                        const float m_v = reinterpret_cast<G_CPTR(float)>(st2->messages_va)[static_cast<uint64_t>(s) * H + h];
                                        reinterpret_cast<G_PTR(float)>(st2->gated_va)[static_cast<uint64_t>(s) * H + h] =
                                            (1.0f - tanhf(df)) * x_v + tanhf(dm) * m_v;
                                    }
                                }
                            }
                        }
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    } else {
                        mega_grid_sync(state_va, &s_loop.step_gen);
                    }
                }
            }

            // Stage B: Unified QKV + Gate + Rel + Sink + DynKV Projections (LDS-staged, SRD buffer_load_dwordx4 slc)
            {
                MEGA_PHASE_WAVES;
                G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                G_CPTR(Hix2LayerDesc) lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;
                const uint32_t q_ch = st->num_heads * st->head_dim;
                const uint32_t kv_ch = st->num_kv_heads * st->head_dim;
                const uint32_t rel_ch = st->num_heads * st->d_rel;
                const uint32_t n_sink = (st->num_heads + 3u) & ~3u;
                const uint32_t dyn_ch = (lay->is_sliding == 0u) ? (st->num_kv_heads * 4u) : 0u;
                const uint32_t dense_mode = uniform_u32(s_loop.dense_mode);
                const bool w8a16 = (dense_mode == HIX2_DENSE_MODE_W8A16);
                const uint32_t n_v4 = H >> 3;
                const bool one_stream = (lay->is_sliding != 0u) && (vis->has_msgs == 0u);
                const uint32_t tot_rows = q_ch + q_ch + rel_ch + n_sink + kv_ch + dyn_ch + kv_ch + dyn_ch;
                const uint32_t tot_quads = uniform_u32(tot_rows >> 2);

                if (vis->has_msgs != 0u) {
                    const uint32_t h4_cnt = H >> 2;
                    G_CPTR(float4) g0_4 = reinterpret_cast<G_CPTR(float4)>(st->gated_va + static_cast<uint64_t>(0u) * H * sizeof(float));
                    G_CPTR(float4) g1_4 = reinterpret_cast<G_CPTR(float4)>(st->gated_va + static_cast<uint64_t>(1u) * H * sizeof(float));
                    G_CPTR(float4) g2_4 = reinterpret_cast<G_CPTR(float4)>(st->gated_va + static_cast<uint64_t>(2u) * H * sizeof(float));
                    float sq0 = 0.0f, sq1 = 0.0f, sq2 = 0.0f;
                    for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                        const float4 v0 = g0_4[h4];
                        const float4 v1 = g1_4[h4];
                        const float4 v2 = g2_4[h4];
                        sq0 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
                        sq1 += v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
                        sq2 += v2.x * v2.x + v2.y * v2.y + v2.z * v2.z + v2.w * v2.w;
                    }
                    float dummy = 0.0f;
                    wave_sum4(sq0, sq1, sq2, dummy);
                    __syncthreads();
                    if (lane == 0u) {
                        smem.ar.lds2[0u * kMegaWaves + wave] = sq0;
                        smem.ar.lds2[1u * kMegaWaves + wave] = sq1;
                        smem.ar.lds2[2u * kMegaWaves + wave] = sq2;
                    }
                    __syncthreads();
                    float inv_g[3];
                    {
                        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < kMegaWaves; ++w) {
                            t0 += smem.ar.lds2[0u * kMegaWaves + w];
                            t1 += smem.ar.lds2[1u * kMegaWaves + w];
                            t2 += smem.ar.lds2[2u * kMegaWaves + w];
                        }
                        inv_g[0] = rsqrtf(t0 / static_cast<float>(H) + st->rms_eps);
                        inv_g[1] = rsqrtf(t1 / static_cast<float>(H) + st->rms_eps);
                        inv_g[2] = rsqrtf(t2 / static_cast<float>(H) + st->rms_eps);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (uint32_t s = 0u; s < 3u; ++s) {
                        const uint32_t x_slot = (lay->is_sliding != 0u) ? 0u : s;
                        G_CPTR(float4) nw4 = reinterpret_cast<G_CPTR(float4)>(lay->attn_norm_w_va + static_cast<uint64_t>(x_slot) * H * sizeof(float));
                        G_CPTR(float4) gated4 = reinterpret_cast<G_CPTR(float4)>(st->gated_va + static_cast<uint64_t>(s) * H * sizeof(float));
                        uint2* dst2 = reinterpret_cast<uint2*>(smem.gemv.xs4 + s * 288u);
                        const float ig = inv_g[s];
                        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                            const float4 gv = gated4[h4];
                            const float4 wv = nw4[h4];
                            dst2[h4] = make_uint2(
                                pack_h2_bits(gv.x * ig * wv.x, gv.y * ig * wv.y),
                                pack_h2_bits(gv.z * ig * wv.z, gv.w * ig * wv.w));
                        }
                    }
                    __syncthreads();
                } else {
                    __syncthreads();
                    G_CPTR(uint4) hq_v4 = reinterpret_cast<G_CPTR(uint4)>(st->hq_va);
                    G_CPTR(uint4) hk_v4 = reinterpret_cast<G_CPTR(uint4)>(st->hk_va);
                    G_CPTR(uint4) hv_v4 = reinterpret_cast<G_CPTR(uint4)>(st->hv_va);
                    for (uint32_t p = tid; p < n_v4; p += kMegaThreads) {
                        smem.gemv.xs4[p] = hq_v4[p];
                        if (!one_stream) {
                            smem.gemv.xs4[288u + p] = hk_v4[p];
                            smem.gemv.xs4[576u + p] = hv_v4[p];
                        }
                    }
                    __syncthreads();
                }

                const uint32_t u_nv4 = uniform_u32(w8a16 ? (H >> 4) : n_v4);
                const uint32_t u_row_bytes = uniform_u32(u_nv4 * 16u);

                #pragma nounroll
                for (uint32_t quad = global_wave; quad < tot_quads; quad = uniform_u32(quad + total_waves)) {
                    const uint32_t u_quad = uniform_u32(quad);
                    uint32_t local_r = u_quad * 4u;
                    uint64_t w_va = w8a16 ? lay->w_q_i8_va : lay->w_q_va;
                    uint64_t w_sc_va = lay->w_q_scale_va;
                    uint64_t out_va = st->q_raw_va;
                    const uint4* xs = smem.gemv.xs4;
                    bool out_f32 = false;
                    if (local_r < q_ch) {
                    } else if ((local_r -= q_ch) < q_ch) {
                        w_va = w8a16 ? lay->w_gate_i8_va : lay->w_gate_va; w_sc_va = lay->w_gate_scale_va; out_va = st->gate_raw_va;
                    } else if ((local_r -= q_ch) < rel_ch) {
                        w_va = w8a16 ? lay->w_rel_i8_va : lay->w_rel_va; w_sc_va = lay->w_rel_scale_va; out_va = st->rel_raw_va;
                    } else if ((local_r -= rel_ch) < n_sink) {
                        w_va = w8a16 ? lay->w_sink_i8_va : lay->w_sink_va; w_sc_va = lay->w_sink_scale_va; out_va = st->sinks_va; out_f32 = true;
                    } else if ((local_r -= n_sink) < kv_ch) {
                        w_va = w8a16 ? lay->w_k_i8_va : lay->w_k_va; w_sc_va = lay->w_k_scale_va; out_va = st->k_raw_va;
                        if (!one_stream) xs = smem.gemv.xs4 + 288u;
                    } else if ((local_r -= kv_ch) < dyn_ch) {
                        w_va = w8a16 ? lay->w_dyn_k_i8_va : lay->w_dyn_k_va; w_sc_va = lay->w_dyn_k_scale_va; out_va = st->dyn_k_va; out_f32 = true;
                        if (!one_stream) xs = smem.gemv.xs4 + 288u;
                    } else if ((local_r -= dyn_ch) < kv_ch) {
                        w_va = w8a16 ? lay->w_v_i8_va : lay->w_v_va; w_sc_va = lay->w_v_scale_va; out_va = st->v_raw_va;
                        if (!one_stream) xs = smem.gemv.xs4 + 576u;
                    } else {
                        local_r -= kv_ch;
                        w_va = w8a16 ? lay->w_dyn_v_i8_va : lay->w_dyn_v_va; w_sc_va = lay->w_dyn_v_scale_va; out_va = st->dyn_v_va; out_f32 = true;
                        if (!one_stream) xs = smem.gemv.xs4 + 576u;
                    }
                    const uint64_t w0_va = lds_uniform_u64(w_va + static_cast<uint64_t>(local_r) * u_row_bytes);
                    float a0, a1, a2, a3;
                    if (w8a16) {
                        dot2_w8a16_lds_r4_va<2>(xs, w0_va, u_row_bytes, u_nv4, lane, a0, a1, a2, a3);
                    } else {
                        dot2_f16_lds_r4_va<2>(xs, w0_va, u_row_bytes, u_nv4, lane, a0, a1, a2, a3);
                    }
                    if (lane == 0u) {
                        if (w8a16) {
                            const float4 sc4 = *reinterpret_cast<G_CPTR(float4)>(w_sc_va + static_cast<uint64_t>(local_r) * sizeof(float));
                            a0 *= sc4.x;
                            a1 *= sc4.y;
                            a2 *= sc4.z;
                            a3 *= sc4.w;
                        }
                        if (out_f32) {
                            *reinterpret_cast<G_PTR(float4)>(out_va + static_cast<uint64_t>(local_r) * sizeof(float)) = make_float4(a0, a1, a2, a3);
                        } else {
                            *reinterpret_cast<G_PTR(uint2)>(out_va + static_cast<uint64_t>(local_r) * sizeof(uint16_t)) = make_uint2(pack_h2_bits(a0, a1), pack_h2_bits(a2, a3));
                        }
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage C1: Paged KV Prep (16 CTAs parallel K+V, seq_pos & kv_mode cached in s_loop)
            {
                const uint32_t nkv = uniform_st(state_va)->num_kv_heads;
                const uint32_t D = uniform_st(state_va)->head_dim;
                const uint32_t mc = uniform_u32(s_loop.mega_ctas);
                for (uint32_t u_cta = uniform_u32(s_loop.cta); u_cta < 2u * nkv; u_cta = uniform_u32(u_cta + mc)) {
                    const uint32_t kv_h = uniform_u32((u_cta < nkv) ? u_cta : (u_cta - nkv));
                    const uint32_t side = uniform_u32((u_cta < nkv) ? 0u : 1u);
                    float mul = 1.0f;
                    {
                        MEGA_PHASE_WAVES;
                        G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                        const uint32_t seq_pos = s_loop.seq_pos;
                        G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                        G_CPTR(Hix2LayerDesc) lay = uniform_lay(st, vis);
                        const uint32_t channels = nkv * D;
                        const uint32_t is_dyn = (lay->is_sliding == 0u) ? 1u : 0u;
                        G_CPTR(uint16_t) raw_ptr = reinterpret_cast<G_CPTR(uint16_t)>((side == 0u) ? st->k_raw_va : st->v_raw_va);
                        G_PTR(float) st_ptr = reinterpret_cast<G_PTR(float)>((side == 0u) ? vis->k_state_va : vis->v_state_va);
                        G_CPTR(float) w_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? lay->k_conv_w_va : lay->v_conv_w_va);
                        G_CPTR(float) dyn_ptr = reinterpret_cast<G_CPTR(float)>((side == 0u) ? st->dyn_k_va : st->dyn_v_va);

                        if (tid < D) {
                            const uint32_t d = tid;
                            const uint32_t ch = kv_h * D + d;
                            const float h1 = (seq_pos >= 1u) ? st_ptr[0u * channels + ch] : 0.0f;
                            const float h2 = (seq_pos >= 2u) ? st_ptr[1u * channels + ch] : 0.0f;
                            const float h3 = (seq_pos >= 3u) ? st_ptr[2u * channels + ch] : 0.0f;
                            const float x0 = h_bits2f(raw_ptr[ch]);

                            float val;
                            if (is_dyn == 0u) {
                                val = (x0 * w_ptr[ch * 4u + 3u] + h1 * w_ptr[ch * 4u + 2u] +
                                       h2 * w_ptr[ch * 4u + 1u] + h3 * w_ptr[ch * 4u + 0u] + x0) * rsqrtf(5.0f);
                            } else {
                                const uint32_t d_off = kv_h * 4u;
                                val = (x0 * (w_ptr[0u * channels + ch] + dyn_ptr[d_off + 0u]) +
                                       h1 * (w_ptr[1u * channels + ch] + dyn_ptr[d_off + 1u]) +
                                       h2 * (w_ptr[2u * channels + ch] + dyn_ptr[d_off + 2u]) +
                                       h3 * (w_ptr[3u * channels + ch] + dyn_ptr[d_off + 3u]) + x0) * (1.0f / 3.0f);
                            }
                            smem.kv.val[d] = val;
                            st_ptr[0u * channels + ch] = x0;
                            st_ptr[1u * channels + ch] = h1;
                            st_ptr[2u * channels + ch] = h2;
                            const float ws = wave_sum(val * val);
                            if (lane == 0u) smem.kv.lds_sq[wave] = ws;
                        }
                        __syncthreads();
                        const float tot_sq = smem.kv.lds_sq[0] + smem.kv.lds_sq[1] + smem.kv.lds_sq[2] + smem.kv.lds_sq[3];
                        mul = (side == 0u)
                            ? fminf(1.0f, st->qk_clip / (sqrtf(tot_sq) + 1.0e-6f))
                            : rsqrtf(tot_sq / static_cast<float>(D) + st->rms_eps);
                    }
                    {
                        MEGA_PHASE_WAVES;
                        G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                        G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                        const uint32_t seq_pos = s_loop.seq_pos;
                        const uint32_t kv_mode = s_loop.kv_mode;
                        const uint32_t eff_pos = (vis->window > 0u) ? (seq_pos & (vis->window - 1u)) : seq_pos;
                        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(vis->block_table_va);
                        const uint32_t phys_blk = blk_tbl[eff_pos >> 4u];
                        const uint32_t slot = eff_pos & 15u;
                        const uint64_t head_slot = ((static_cast<uint64_t>(phys_blk) * HIX2_KV_BLOCK_SIZE + slot) * nkv + kv_h) * 2u + side;
                        G_PTR(uint8_t) kv_pool = reinterpret_cast<G_PTR(uint8_t)>(vis->kv_pool_va);
                        const uint32_t rec_bytes_i8 = D + 4u * (D >> 5);

                        if (tid < D) {
                            const uint32_t d = tid;
                            const float norm_val = smem.kv.val[d] * mul;
                            if (kv_mode == HIX2_KV_MODE_FP16) {
                                reinterpret_cast<G_PTR(uint16_t)>(kv_pool)[head_slot * D + d] = f2h_bits(norm_val);
                            } else {
                                G_PTR(uint8_t) rec = kv_pool + head_slot * rec_bytes_i8;
                                hix2_kv_quant_group32_write(norm_val, wave, lane, D, rec);
                            }
                        }
                    }
                    __syncthreads();
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage C2: GQA=3 Shared-KV Vectorized 128-bit Split-KV Attention
            {
                MEGA_PHASE_WAVES;
                G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                if (tid == 0u) {
                    G_CPTR(Hix2VisitDesc) vis0 = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                    G_CPTR(Hix2LayerDesc) lay0 = &reinterpret_cast<G_CPTR(Hix2LayerDesc)>(st->layers_va)[vis0->layer_idx];
                    const uint32_t seq_pos0 = s_loop.seq_pos;
                    const uint32_t nkv0 = st->num_kv_heads;
                    const uint32_t win0 = vis0->window;
                    uint32_t lo0, blo0, sh0, ns0;
                    compute_attn_split(seq_pos0, win0, lo0, blo0, sh0, ns0);
                    smem.attn.vis = vis0;
                    smem.attn.lay = lay0;
                    smem.attn.blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(vis0->block_table_va);
                    smem.attn.kv_pool = reinterpret_cast<G_CPTR(uint8_t)>(vis0->kv_pool_va);
                    smem.attn.rel_proj_u32 = reinterpret_cast<G_CPTR(uint32_t)>(lay0->rel_proj_t_va);
                    smem.attn.seq_pos = seq_pos0;
                    smem.attn.kv_mode = s_loop.kv_mode;
                    smem.attn.win = win0;
                    smem.attn.lo_tok = lo0;
                    smem.attn.base_lo = blo0;
                    smem.attn.sk_shift = sh0;
                    smem.attn.num_splits = ns0;
                    smem.attn.total_kv_splits = nkv0 * ns0;
                    smem.attn.tau = (win0 == 0u)
                        ? (1.0f + st->log_alpha * logf(fmaxf(static_cast<float>(seq_pos0 + 1u) / st->log_n_floor, 1.0f)))
                        : 1.0f;
                }
                __syncthreads();

                if (smem.attn.kv_mode == HIX2_KV_MODE_FP16) {
                    stage_c2_gqa_loop<true, 3u>(state_va, smem.attn, wave, lane, global_wave, total_waves);
                } else {
                    stage_c2_gqa_loop<false, 3u>(state_va, smem.attn, wave, lane, global_wave, total_waves);
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage C3: Cooperative LDS Softmax + 256-Thread Split Reduce + Sink + Gate
            {
                MEGA_PHASE_CTA_TID;
                G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                const uint32_t nh = st->num_heads;
                const uint32_t mc = uniform_u32(s_loop.mega_ctas);
                for (uint32_t q_h = cta; q_h < nh; q_h += mc) {
                    G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                    uint32_t lo_tok, base_lo, sk_shift, num_splits;
                    compute_attn_split(s_loop.seq_pos, vis->window, lo_tok, base_lo, sk_shift, num_splits);
                    const uint32_t D = st->head_dim;
                    G_CPTR(float) sm_ptr = reinterpret_cast<G_CPTR(float)>(st->split_m_va);
                    G_CPTR(float) sl_ptr = reinterpret_cast<G_CPTR(float)>(st->split_l_va);
                    G_CPTR(float) so_ptr = reinterpret_cast<G_CPTR(float)>(st->split_o_va);
                    const float sink_val = reinterpret_cast<G_CPTR(float)>(st->sinks_va)[q_h];
                    G_CPTR(uint16_t) gate_ptr = reinterpret_cast<G_CPTR(uint16_t)>(st->gate_raw_va) + static_cast<uint64_t>(q_h) * D;
                    G_PTR(uint16_t) out_ptr = reinterpret_cast<G_PTR(uint16_t)>(st->attn_out_va) + static_cast<uint64_t>(q_h) * D;
                    const uint64_t s_base = static_cast<uint64_t>(q_h) * num_splits;

                    float my_m = -1.0e30f;
                    for (uint32_t s = tid; s < num_splits; s += kMegaThreads) {
                        if (sl_ptr[s_base + s] > 0.0f) my_m = fmaxf(my_m, sm_ptr[s_base + s]);
                    }
                    my_m = wave_max(my_m);
                    if ((tid & 31u) == 0u) smem.c3.m_w[tid >> 5] = my_m;
                    __syncthreads();
                    float m_tot = sink_val;
                    #pragma unroll
                    for (int i = 0; i < kMegaWaves; ++i) m_tot = fmaxf(m_tot, smem.c3.m_w[i]);

                    float my_l = 0.0f;
                    for (uint32_t s = tid; s < num_splits; s += kMegaThreads) {
                        const float ls = sl_ptr[s_base + s];
                        if (ls > 0.0f) {
                            const float a_s = hw_exp2_f32((sm_ptr[s_base + s] - m_tot) * 1.4426950408889634f);
                            smem.c3.w[s] = a_s;
                            my_l += ls * a_s;
                        } else {
                            smem.c3.w[s] = 0.0f;
                        }
                    }
                    my_l = wave_sum(my_l);
                    if ((tid & 31u) == 0u) smem.c3.l_w[tid >> 5] = my_l;
                    __syncthreads();
                    float l_tot = hw_exp2_f32((sink_val - m_tot) * 1.4426950408889634f);
                    #pragma unroll
                    for (int i = 0; i < kMegaWaves; ++i) l_tot += smem.c3.l_w[i];
                    const float inv_l = 1.0f / l_tot;

                    const uint32_t half = tid >> 7;
                    const uint32_t d = tid & 127u;
                    const uint32_t mid = num_splits >> 1;
                    const uint32_t s_lo = (half == 0u) ? 0u : mid;
                    const uint32_t s_hi = (half == 0u) ? mid : num_splits;
                    float o_part = 0.0f;
                    for (uint32_t s = s_lo; s < s_hi; ++s) {
                        const float ws = smem.c3.w[s];
                        if (ws != 0.0f) o_part += ws * so_ptr[(s_base + s) * D + d];
                    }
                    if (half == 1u) smem.c3.o_hi[d] = o_part;
                    __syncthreads();
                    if (half == 0u) {
                        const float o_tot = (o_part + smem.c3.o_hi[d]) * inv_l;
                        const float g = 1.0f / (1.0f + hw_exp2_f32(-h_bits2f(gate_ptr[d]) * 1.4426950408889634f));
                        out_ptr[d] = f2h_bits(o_tot * g);
                    }
                    __syncthreads();
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage D1 + D2 Fused: O_proj + post_attn_sconv + boundary + residual (saves 48 barriers)
            {
                MEGA_PHASE_WAVES;
                G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                G_CPTR(Hix2LayerDesc) lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;
                const uint32_t q_ch = st->num_heads * st->head_dim;
                const uint32_t seq_pos = s_loop.seq_pos;
                const uint32_t n_blocks_cur = s_loop.n_blocks;
                const uint32_t is_bnd = lay->is_boundary;
                const uint32_t dense_mode = uniform_u32(s_loop.dense_mode);
                const uint32_t n_f16_v4 = uniform_u32(q_ch >> 3);
                G_PTR(float) ast = reinterpret_cast<G_PTR(float)>(vis->attn_state_va);
                G_CPTR(float4) cw4_p = reinterpret_cast<G_CPTR(float4)>(lay->post_attn_conv_w_va);
                G_CPTR(float) hid = reinterpret_cast<G_CPTR(float)>(st->hidden_va);
                G_PTR(float) res = reinterpret_cast<G_PTR(float)>(st->residual_va);
                G_PTR(float) blk_st = reinterpret_cast<G_PTR(float)>(st->block_states_va);
                const uint32_t n_quads = uniform_u32(H >> 2);
                const uint32_t tp_world = uniform_u32(st->tp_world);
                const bool do_p2p = (tp_world > 1u && st->p2p_state_va != 0ull);
                const bool w8a16 = (dense_mode == HIX2_DENSE_MODE_W8A16);
                G_CPTR(Hix2P2pState) ps_d1 = nullptr;
                uint32_t p2p_seq = 0u;
                uint32_t p2p_slot = 0u;
                bool p2p_aborted = false;
                uint64_t p2p_max_elems = 0ull;
                if (do_p2p) {
                    ps_d1 = reinterpret_cast<G_CPTR(Hix2P2pState)>(lds_uniform_u64(st->p2p_state_va));
                    mega_p2p_begin_seq(ps_d1, p2p_seq, p2p_slot, p2p_aborted, p2p_max_elems);
                }
                stage_x_v4(reinterpret_cast<G_CPTR(uint4)>(st->attn_out_va), n_f16_v4, smem.gemv.xs4, tid);
                const uint32_t u_nv4 = uniform_u32(w8a16 ? (q_ch >> 4) : n_f16_v4);
                const uint32_t u_row_bytes = uniform_u32(u_nv4 * 16u);
                const uint64_t w_base = lds_uniform_u64(w8a16 ? lay->w_o_i8_va : lay->w_o_va);
                const __amdgpu_buffer_rsrc_t w_rsrc = make_buf_rsrc(w_base, H * u_row_bytes);
                G_CPTR(float4) w_sc4_p = reinterpret_cast<G_CPTR(float4)>(lay->w_o_scale_va);
                G_PTR(float4) o_part4 = reinterpret_cast<G_PTR(float4)>(st->o_out_va);
                #pragma nounroll
                for (uint32_t quad = global_wave; quad < n_quads; quad = uniform_u32(quad + total_waves)) {
                    const uint32_t r0 = uniform_u32(quad * 4u);
                    float a0, a1, a2, a3;
                    if (w8a16) {
                        dot2_w8a16_lds_r4_rsrc<2>(smem.gemv.xs4, w_rsrc, uniform_u32(r0 * u_row_bytes), u_row_bytes, u_nv4, lane, a0, a1, a2, a3);
                    } else {
                        dot2_f16_lds_r4_rsrc<2>(smem.gemv.xs4, w_rsrc, uniform_u32(r0 * u_row_bytes), u_row_bytes, u_nv4, lane, a0, a1, a2, a3);
                    }
                    if (lane == 0u) {
                        if (w8a16) {
                            const float4 wsc4 = w_sc4_p[quad];
                            a0 *= wsc4.x;
                            a1 *= wsc4.y;
                            a2 *= wsc4.z;
                            a3 *= wsc4.w;
                        }
                        if (do_p2p) {
                            const float4 v4 = make_float4(a0, a1, a2, a3);
                            o_part4[quad] = v4;
                            if (!p2p_aborted) {
                                const uint32_t rank = ps_d1->rank;
                                const uint64_t max_elems4 = p2p_max_elems >> 2;
                                const uint64_t slot_elems4 = (static_cast<uint64_t>(p2p_slot) * tp_world + rank) * max_elems4;
                                for (uint32_t k = 1u; k < tp_world; ++k) {
                                    const uint32_t j = (rank + k) % tp_world;
                                    reinterpret_cast<G_PTR(float4)>(reinterpret_cast<G_PTR(float4)>(ps_d1->peer_stage_va[j]) + slot_elems4)[quad] = v4;
                                }
                            }
                        } else {
                            const float inv_s5 = rsqrtf(5.0f);
                            const float4 x0_4 = make_float4(
                                h_bits2f(f2h_bits(a0)),
                                h_bits2f(f2h_bits(a1)),
                                h_bits2f(f2h_bits(a2)),
                                h_bits2f(f2h_bits(a3)));
                            const uint32_t h4_stride = H >> 2;
                            G_PTR(float4) ast4 = reinterpret_cast<G_PTR(float4)>(ast);
                            const float4 h1_4 = (seq_pos >= 1u) ? ast4[0u * h4_stride + quad] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            const float4 h2_4 = (seq_pos >= 2u) ? ast4[1u * h4_stride + quad] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            const float4 h3_4 = (seq_pos >= 3u) ? ast4[2u * h4_stride + quad] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                            const float4 cw0 = cw4_p[r0 + 0u];
                            const float4 cw1 = cw4_p[r0 + 1u];
                            const float4 cw2 = cw4_p[r0 + 2u];
                            const float4 cw3 = cw4_p[r0 + 3u];
                            const float4 pa4 = make_float4(
                                (x0_4.x * cw0.w + h1_4.x * cw0.z + h2_4.x * cw0.y + h3_4.x * cw0.x + x0_4.x) * inv_s5,
                                (x0_4.y * cw1.w + h1_4.y * cw1.z + h2_4.y * cw1.y + h3_4.y * cw1.x + x0_4.y) * inv_s5,
                                (x0_4.z * cw2.w + h1_4.z * cw2.z + h2_4.z * cw2.y + h3_4.z * cw2.x + x0_4.z) * inv_s5,
                                (x0_4.w * cw3.w + h1_4.w * cw3.z + h2_4.w * cw3.y + h3_4.w * cw3.x + x0_4.w) * inv_s5);
                            ast4[0u * h4_stride + quad] = x0_4;
                            ast4[1u * h4_stride + quad] = h1_4;
                            ast4[2u * h4_stride + quad] = h2_4;
                            const float4 hv4 = reinterpret_cast<G_CPTR(float4)>(hid)[quad];
                            G_PTR(float4) res4 = reinterpret_cast<G_PTR(float4)>(res);
                            if (is_bnd != 0u) {
                                reinterpret_cast<G_PTR(float4)>(blk_st + static_cast<uint64_t>(n_blocks_cur) * H)[quad] = hv4;
                                res4[quad] = pa4;
                            } else {
                                res4[quad] = make_float4(hv4.x + pa4.x, hv4.y + pa4.y, hv4.z + pa4.z, hv4.w + pa4.w);
                            }
                        }
                    }
                }
                if (do_p2p) {
                    mega_p2p_sync_and_wait(state_va, ps_d1, p2p_seq, p2p_aborted, &s_loop.step_gen);
                    G_CPTR(Hix2MegaState) __restrict__ st_d2 = uniform_st(state_va);
                    G_CPTR(Hix2VisitDesc) vis_d2 = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st_d2->visits_va)[v];
                    G_CPTR(Hix2LayerDesc) lay_d2 = uniform_lay(st_d2, vis_d2);
                    G_PTR(float) ast_d2 = reinterpret_cast<G_PTR(float)>(vis_d2->attn_state_va);
                    G_CPTR(float4) cw4_d2 = reinterpret_cast<G_CPTR(float4)>(lay_d2->post_attn_conv_w_va);
                    G_CPTR(float4) op4_d2 = reinterpret_cast<G_CPTR(float4)>(st_d2->o_out_va);
                    G_CPTR(float4) hid4_d2 = reinterpret_cast<G_CPTR(float4)>(st_d2->hidden_va);
                    G_PTR(float4) res4_d2 = reinterpret_cast<G_PTR(float4)>(st_d2->residual_va);
                    G_PTR(float4) bks4_d2 = reinterpret_cast<G_PTR(float4)>(st_d2->block_states_va);
                    const uint32_t q_stride = uniform_u32(s_loop.mega_ctas * kMegaThreads);
                    for (uint32_t quad_idx = cta * kMegaThreads + tid; quad_idx < n_quads; quad_idx += q_stride) {
                        const uint32_t r0 = quad_idx * 4u;
                        const float inv_s5 = rsqrtf(5.0f);
                        const float4 self_v = op4_d2[quad_idx];
                        const float4 opv = (!p2p_aborted && (*reinterpret_cast<G_CPTR(uint32_t)>(ps_d1->timeout_va) == 0u))
                            ? mega_p2p_load_sum_f4(ps_d1, p2p_slot, ps_d1->rank, tp_world, p2p_max_elems >> 2, self_v, quad_idx)
                            : self_v;
                        const float4 x0_4 = make_float4(
                            h_bits2f(f2h_bits(opv.x)),
                            h_bits2f(f2h_bits(opv.y)),
                            h_bits2f(f2h_bits(opv.z)),
                            h_bits2f(f2h_bits(opv.w)));
                        const uint32_t h4_stride = H >> 2;
                        G_PTR(float4) ast4 = reinterpret_cast<G_PTR(float4)>(ast_d2);
                        const float4 h1_4 = (seq_pos >= 1u) ? ast4[0u * h4_stride + quad_idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        const float4 h2_4 = (seq_pos >= 2u) ? ast4[1u * h4_stride + quad_idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        const float4 h3_4 = (seq_pos >= 3u) ? ast4[2u * h4_stride + quad_idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        const float4 cw0 = cw4_d2[r0 + 0u];
                        const float4 cw1 = cw4_d2[r0 + 1u];
                        const float4 cw2 = cw4_d2[r0 + 2u];
                        const float4 cw3 = cw4_d2[r0 + 3u];
                        const float4 pa4 = make_float4(
                            (x0_4.x * cw0.w + h1_4.x * cw0.z + h2_4.x * cw0.y + h3_4.x * cw0.x + x0_4.x) * inv_s5,
                            (x0_4.y * cw1.w + h1_4.y * cw1.z + h2_4.y * cw1.y + h3_4.y * cw1.x + x0_4.y) * inv_s5,
                            (x0_4.z * cw2.w + h1_4.z * cw2.z + h2_4.z * cw2.y + h3_4.z * cw2.x + x0_4.z) * inv_s5,
                            (x0_4.w * cw3.w + h1_4.w * cw3.z + h2_4.w * cw3.y + h3_4.w * cw3.x + x0_4.w) * inv_s5);
                        ast4[0u * h4_stride + quad_idx] = x0_4;
                        ast4[1u * h4_stride + quad_idx] = h1_4;
                        ast4[2u * h4_stride + quad_idx] = h2_4;
                        const float4 hv4 = hid4_d2[quad_idx];
                        if (lay_d2->is_boundary != 0u) {
                            reinterpret_cast<G_PTR(float4)>(bks4_d2 + static_cast<uint64_t>(n_blocks_cur) * (H >> 2))[quad_idx] = hv4;
                            res4_d2[quad_idx] = pa4;
                        } else {
                            res4_d2[quad_idx] = make_float4(hv4.x + pa4.x, hv4.y + pa4.y, hv4.z + pa4.z, hv4.w + pa4.w);
                        }
                    }
                }
                __syncthreads();
                if (tid == 0u && is_bnd != 0u) {
                    s_loop.n_blocks = n_blocks_cur + 1u;
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage D3: MLP AttnRes + optional MsgGate + post_attn_norm -> ln2
            {
                MEGA_PHASE_WAVES;
                G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                G_CPTR(Hix2LayerDesc) lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;

                if (cta == 0u) {
                    compute_attn_res_cta0(
                        reinterpret_cast<G_CPTR(float)>(st->block_states_va),
                        s_loop.n_blocks,
                        reinterpret_cast<G_CPTR(float)>(st->residual_va),
                        reinterpret_cast<G_CPTR(float)>(lay->mlp_ar_q_va),
                        (vis->has_msgs == 0u) ? reinterpret_cast<G_CPTR(float)>(lay->post_attn_norm_w_va) : nullptr,
                        reinterpret_cast<G_PTR(float)>(st->ar_qkv_va),
                        (vis->has_msgs == 0u) ? reinterpret_cast<G_PTR(uint16_t)>(st->ln2_va) : nullptr,
                        1u,
                        H,
                        st->rms_eps,
                        smem.ar.lds2,
                        smem.ar.lds_inv,
                        smem.ar.lds_w);
                }
                if (vis->has_msgs != 0u) {
                    mega_grid_sync(state_va, &s_loop.step_gen);
                    G_CPTR(Hix2MegaState) __restrict__ st2 = uniform_st(state_va);
                    const uint32_t n_v4 = uniform_u32((2u * H) >> 3);
                    const bool w8a16 = (uniform_u32(s_loop.dense_mode) == HIX2_DENSE_MODE_W8A16);
                    G_CPTR(float) x_m = reinterpret_cast<G_CPTR(float)>(st2->ar_qkv_va);
                    G_CPTR(float) m_m = reinterpret_cast<G_CPTR(float)>(st2->messages_va) + static_cast<uint64_t>(3u) * H;
                    {
                        G_CPTR(float4) x_m4 = reinterpret_cast<G_CPTR(float4)>(x_m);
                        G_CPTR(float4) m_m4 = reinterpret_cast<G_CPTR(float4)>(m_m);
                        const uint32_t h4_cnt = H >> 2;
                        float sq_h = 0.0f, sq_m = 0.0f;
                        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                            const float4 xv = x_m4[h4];
                            const float4 mv = m_m4[h4];
                            sq_h += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
                            sq_m += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
                        }
                        wave_sum2(sq_h, sq_m);
                        __syncthreads();
                        if (lane == 0u) {
                            smem.ar.lds2[wave] = sq_h;
                            smem.ar.lds2[kMegaWaves + wave] = sq_m;
                        }
                        __syncthreads();
                        float tot_h = 0.0f, tot_m = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < kMegaWaves; ++w) {
                            tot_h += smem.ar.lds2[w];
                            tot_m += smem.ar.lds2[kMegaWaves + w];
                        }
                        const float inv_h = rsqrtf(tot_h / static_cast<float>(H) + st2->rms_eps);
                        const float inv_m = rsqrtf(tot_m / static_cast<float>(H) + st2->rms_eps);
                        __syncthreads();
                        uint2* xs2_x = reinterpret_cast<uint2*>(smem.gemv.xs4);
                        uint2* xs2_m = reinterpret_cast<uint2*>(smem.gemv.xs4 + (H >> 3));
                        for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                            const float4 xv = x_m4[h4];
                            const float4 mv = m_m4[h4];
                            xs2_x[h4] = make_uint2(pack_h2_bits(xv.x * inv_h, xv.y * inv_h), pack_h2_bits(xv.z * inv_h, xv.w * inv_h));
                            xs2_m[h4] = make_uint2(pack_h2_bits(mv.x * inv_m, mv.y * inv_m), pack_h2_bits(mv.z * inv_m, mv.w * inv_m));
                        }
                        __syncthreads();
                    }
                    G_CPTR(Hix2VisitDesc) vis2 = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st2->visits_va)[v];
                    G_CPTR(Hix2LayerDesc) lay2 = uniform_lay(st2, vis2);
                    const uint32_t tot_mwd = uniform_u32(st2->gate_rank << 3);
                    const uint32_t u_wd_nv4 = uniform_u32(w8a16 ? ((2u * H) >> 4) : n_v4);
                    #pragma nounroll
                    for (uint32_t gw = global_wave; gw < tot_mwd; gw = uniform_u32(gw + total_waves)) {
                        const uint32_t gr = uniform_u32(gw >> 3);
                        const uint32_t ks = uniform_u32(gw & 7u);
                        const uint32_t k0_v4 = uniform_u32((u_wd_nv4 * ks) >> 3);
                        const uint32_t k1_v4 = uniform_u32((u_wd_nv4 * (ks + 1u)) >> 3);
                        float part;
                        if (w8a16) {
                            const uint64_t wd_row = lds_uniform_u64(lay2->mlp_msg_wd_i8_va + static_cast<uint64_t>(gr) * (2u * H));
                            part = dot2_w8a16_lds_r1_splitk<2>(smem.gemv.xs4, wd_row, k0_v4, k1_v4, lane);
                        } else {
                            const uint64_t wd_row = lds_uniform_u64(lay2->mlp_msg_wd_va + static_cast<uint64_t>(gr) * (2u * H) * sizeof(uint16_t));
                            part = dot2_f16_lds_r1_splitk<2>(smem.gemv.xs4, wd_row, k0_v4, k1_v4, lane);
                        }
                        if (lane == 0u) reinterpret_cast<G_PTR(float)>(st2->logits_va)[gw] = part;
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);

                    // Vectorized full-GPU mlp_msg_wf/wg mix across all 576 waves (reduces Split-K=8 partials)
                    {
                        G_CPTR(Hix2VisitDesc) vis3 = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st2->visits_va)[v];
                        G_CPTR(Hix2LayerDesc) lay3 = uniform_lay(st2, vis3);
                        const uint32_t gate_rank = uniform_u32(st2->gate_rank);
                        const uint32_t g4_cnt = uniform_u32(gate_rank >> 2);
                        {
                            __syncthreads();
                            G_CPTR(float4) gl_p4 = reinterpret_cast<G_CPTR(float4)>(st2->logits_va);
                            G_CPTR(float) wd_sc = reinterpret_cast<G_CPTR(float)>(lay3->mlp_msg_wd_scale_va);
                            uint16_t* gl16 = reinterpret_cast<uint16_t*>(smem.msg.glow_f16);
                            for (uint32_t i = tid; i < gate_rank; i += kMegaThreads) {
                                const float4 p0 = gl_p4[i * 2u + 0u];
                                const float4 p1 = gl_p4[i * 2u + 1u];
                                const float gv = (p0.x + p0.y + p0.z + p0.w) + (p1.x + p1.y + p1.z + p1.w);
                                if (w8a16) {
                                    gl16[i] = f2h_bits(gv * wd_sc[i]);
                                } else {
                                    smem.msg.glow[i] = gv;
                                }
                            }
                            __syncthreads();
                        }
                        if (w8a16) {
                            const uint32_t hi = lane >> 4;
                            const uint32_t sl = lane & 15u;
                            const uint32_t u_gr = uniform_u32(gate_rank);
                            const uint32_t u_g_nv4 = uniform_u32(u_gr >> 4);
                            const __amdgpu_buffer_rsrc_t rsrc_f = make_buf_rsrc(lds_uniform_u64(lay3->mlp_msg_wf_i8_va), uniform_u32(H * u_gr));
                            const __amdgpu_buffer_rsrc_t rsrc_g = make_buf_rsrc(lds_uniform_u64(lay3->mlp_msg_wg_i8_va), uniform_u32(H * u_gr));
                            G_CPTR(float) wf_sc = reinterpret_cast<G_CPTR(float)>(lay3->mlp_msg_wf_scale_va);
                            G_CPTR(float) wg_sc = reinterpret_cast<G_CPTR(float)>(lay3->mlp_msg_wg_scale_va);
                            const uint32_t tot_pairs = uniform_u32(H >> 1);
                            #pragma nounroll
                            for (uint32_t pair = global_wave; pair < tot_pairs; pair = uniform_u32(pair + total_waves)) {
                                const uint32_t r0 = uniform_u32(pair * 2u);
                                const uint32_t s_off = uniform_u32(r0 * u_gr);
                                const uint32_t voff = hi * u_gr + sl * 16u;
                                float df = 0.0f, dm = 0.0f;
                                if (sl < u_g_nv4) {
                                    const v4u32 wf = __builtin_amdgcn_raw_buffer_load_b128(rsrc_f, voff, s_off, 2);
                                    const v4u32 wg = __builtin_amdgcn_raw_buffer_load_b128(rsrc_g, voff, s_off, 2);
                                    const uint4 xa = smem.msg.glow_f16[sl * 2u + 0u];
                                    const uint4 xb = smem.msg.glow_f16[sl * 2u + 1u];
                                    df = dot4_u8_f16_pair(wf[0], xa.x, xa.y, df);
                                    df = dot4_u8_f16_pair(wf[1], xa.z, xa.w, df);
                                    df = dot4_u8_f16_pair(wf[2], xb.x, xb.y, df);
                                    df = dot4_u8_f16_pair(wf[3], xb.z, xb.w, df);
                                    dm = dot4_u8_f16_pair(wg[0], xa.x, xa.y, dm);
                                    dm = dot4_u8_f16_pair(wg[1], xa.z, xa.w, dm);
                                    dm = dot4_u8_f16_pair(wg[2], xb.x, xb.y, dm);
                                    dm = dot4_u8_f16_pair(wg[3], xb.z, xb.w, dm);
                                }
                                float tf, tm;
                                tf = shfl_xor_f32<8>(df); tm = shfl_xor_f32<8>(dm); df += tf; dm += tm;
                                tf = shfl_xor_f32<4>(df); tm = shfl_xor_f32<4>(dm); df += tf; dm += tm;
                                tf = shfl_xor_f32<2>(df); tm = shfl_xor_f32<2>(dm); df += tf; dm += tm;
                                tf = shfl_xor_f32<1>(df); tm = shfl_xor_f32<1>(dm); df += tf; dm += tm;
                                if (sl == 0u) {
                                    const uint32_t h = r0 + hi;
                                    df *= wf_sc[h];
                                    dm *= wg_sc[h];
                                    reinterpret_cast<G_PTR(float)>(st2->gated_va)[h] =
                                        (1.0f - tanhf(df)) * as_gptr<float>(x_m)[h] +
                                        tanhf(dm) * as_gptr<float>(m_m)[h];
                                }
                            }
                        } else
                        {
                            #pragma nounroll
                            for (uint32_t h = global_wave; h < H; h += total_waves) {
                                G_CPTR(float4) wf4_row = reinterpret_cast<G_CPTR(float4)>(lay3->mlp_msg_wf_va) + static_cast<uint64_t>(h) * g4_cnt;
                                G_CPTR(float4) wg4_row = reinterpret_cast<G_CPTR(float4)>(lay3->mlp_msg_wg_va) + static_cast<uint64_t>(h) * g4_cnt;
                                const float4* gl4 = reinterpret_cast<const float4*>(smem.msg.glow);
                                float df = 0.0f, dm = 0.0f;
                                for (uint32_t r = lane; r < g4_cnt; r += kWave) {
                                    const float4 g = gl4[r];
                                    const float4 wf4 = load_nt_f4(wf4_row + r);
                                    const float4 wg4 = load_nt_f4(wg4_row + r);
                                    df += wf4.x * g.x + wf4.y * g.y + wf4.z * g.z + wf4.w * g.w;
                                    dm += wg4.x * g.x + wg4.y * g.y + wg4.z * g.z + wg4.w * g.w;
                                }
                                wave_sum2(df, dm);
                                if (lane == 0u) {
                                    reinterpret_cast<G_PTR(float)>(st2->gated_va)[h] =
                                        (1.0f - tanhf(df)) * as_gptr<float>(x_m)[h] +
                                        tanhf(dm) * as_gptr<float>(m_m)[h];
                                }
                            }
                        }
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }

            // Stage D4: MoE Router (Fused post_attn_norm -> xs4 & ln2_va + Split-K=4 dot + Parallel TopK-8)
            {
                MEGA_PHASE_WAVES;
                G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                G_CPTR(Hix2LayerDesc) lay = uniform_lay(st, vis);
                const uint32_t H = st->hidden_size;
                const uint32_t ne = st->num_experts;
                const uint32_t n_v4 = H >> 3;
                const uint32_t dense_mode = uniform_u32(s_loop.dense_mode);
                if (vis->has_msgs != 0u) {
                    const uint32_t h4_cnt = H >> 2;
                    G_CPTR(float4) nw4 = reinterpret_cast<G_CPTR(float4)>(lay->post_attn_norm_w_va);
                    G_CPTR(float4) gated4 = reinterpret_cast<G_CPTR(float4)>(st->gated_va);
                    float sq_g = 0.0f;
                    for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                        const float4 gv = gated4[h4];
                        sq_g += gv.x * gv.x + gv.y * gv.y + gv.z * gv.z + gv.w * gv.w;
                    }
                    const float inv_g = rsqrtf(cta64_sum(sq_g, smem.ar.lds2) / static_cast<float>(H) + st->rms_eps);
                    __syncthreads();
                    uint2* xs2 = reinterpret_cast<uint2*>(smem.gemv.xs4);
                    G_PTR(uint2) ln2_2 = reinterpret_cast<G_PTR(uint2)>(st->ln2_va);
                    for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                        const float4 gv = gated4[h4];
                        const float4 wv = nw4[h4];
                        const uint2 p2 = make_uint2(
                            pack_h2_bits(gv.x * inv_g * wv.x, gv.y * inv_g * wv.y),
                            pack_h2_bits(gv.z * inv_g * wv.z, gv.w * inv_g * wv.w));
                        xs2[h4] = p2;
                        if (cta == 0u) ln2_2[h4] = p2;
                    }
                    __syncthreads();
                } else {
                    stage_x_v4(reinterpret_cast<G_CPTR(uint4)>(st->ln2_va), n_v4, smem.gemv.xs4, tid);
                }
                const uint16_t* ln2_lds = reinterpret_cast<const uint16_t*>(smem.gemv.xs4);
                G_PTR(float) r_part = reinterpret_cast<G_PTR(float)>(st->logits_va);

                const uint32_t tot_rt = uniform_u32(ne << 2);
                #pragma nounroll
                for (uint32_t gw = global_wave; gw < tot_rt; gw = uniform_u32(gw + total_waves)) {
                    const uint32_t e = uniform_u32(gw >> 2);
                    const uint32_t ks = uniform_u32(gw & 3u);
                    float dot;
                    if (dense_mode == HIX2_DENSE_MODE_W8A16) {
                        const uint32_t k0_v4 = uniform_u32((n_v4 * ks) >> 2);
                        const uint32_t k1_v4 = uniform_u32((n_v4 * (ks + 1u)) >> 2);
                        const uint64_t row_va = lds_uniform_u64(
                            lay->w_router_f16_va + static_cast<uint64_t>(e) * H * sizeof(uint16_t));
                        dot = dot2_f16_lds_r1_splitk<2>(smem.gemv.xs4, row_va, k0_v4, k1_v4, lane);
                    } else {
                        const uint32_t h4_tot = uniform_u32(H >> 2);
                        const uint32_t h4_lo = uniform_u32((h4_tot * ks) >> 2);
                        const uint32_t h4_hi = uniform_u32((h4_tot * (ks + 1u)) >> 2);
                        G_CPTR(float4) w_row = reinterpret_cast<G_CPTR(float4)>(
                            lay->w_router_va + static_cast<uint64_t>(e) * H * sizeof(float));
                        dot = 0.0f;
                        for (uint32_t h4 = h4_lo + lane; h4 < h4_hi; h4 += kWave) {
                            const float4 w4 = load_nt_f4(w_row + h4);
                            const uint32_t h = h4 * 4u;
                            dot += h_bits2f(ln2_lds[h + 0u]) * w4.x;
                            dot += h_bits2f(ln2_lds[h + 1u]) * w4.y;
                            dot += h_bits2f(ln2_lds[h + 2u]) * w4.z;
                            dot += h_bits2f(ln2_lds[h + 3u]) * w4.w;
                        }
                        dot = wave_sum(dot);
                    }
                    if (lane == 0u) r_part[gw] = dot;
                }
                mega_grid_sync(state_va, &s_loop.step_gen);

                if (wave == 0u) {
                    G_CPTR(float4) r_p4 = reinterpret_cast<G_CPTR(float4)>(st->logits_va);
                    G_CPTR(float) bias = reinterpret_cast<G_CPTR(float)>(lay->router_bias_va);
                    G_PTR(uint32_t) out_ids = reinterpret_cast<G_PTR(uint32_t)>(st->router_ids_va);
                    G_PTR(float) out_wts = reinterpret_cast<G_PTR(float)>(st->router_wts_va);
                    float sc[4], sb[4];
                    bool used[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t e = static_cast<uint32_t>(j) * 32u + lane;
                        if (e < ne) {
                            const float4 p4 = r_p4[e];
                            const float dot = (p4.x + p4.y) + (p4.z + p4.w);
                            sc[j] = 1.0f / (1.0f + hw_exp2_f32(-dot * 1.4426950408889634f));
                            sb[j] = sc[j] + bias[e];
                            used[j] = false;
                        } else {
                            sc[j] = 0.0f;
                            sb[j] = -1.0e30f;
                            used[j] = true;
                        }
                    }
                    float sum_w = 0.0f;
                    const uint32_t tk = st->top_k;
                    for (uint32_t k = 0u; k < tk; ++k) {
                        float bv = -1.0e30f;
                        uint32_t be = 0xFFFFFFFFu;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t e = static_cast<uint32_t>(j) * 32u + lane;
                            if (!used[j] && (sb[j] > bv || (sb[j] == bv && e < be))) {
                                bv = sb[j];
                                be = e;
                            }
                        }
                        #pragma unroll
                        for (int mask = 16; mask >= 1; mask >>= 1) {
                            const float ob = (mask == 16) ? shfl_xor_f32<16>(bv) : ((mask == 8) ? shfl_xor_f32<8>(bv) : ((mask == 4) ? shfl_xor_f32<4>(bv) : ((mask == 2) ? shfl_xor_f32<2>(bv) : shfl_xor_f32<1>(bv))));
                            const uint32_t oe = (mask == 16) ? shfl_xor_u32<16>(be) : ((mask == 8) ? shfl_xor_u32<8>(be) : ((mask == 4) ? shfl_xor_u32<4>(be) : ((mask == 2) ? shfl_xor_u32<2>(be) : shfl_xor_u32<1>(be))));
                            if (ob > bv || (ob == bv && oe < be)) {
                                bv = ob;
                                be = oe;
                            }
                        }
                        if (lane == 0u) {
                            s_loop.router_ids[k] = be;
                            if (cta == 0u) out_ids[k] = be;
                        }
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (static_cast<uint32_t>(j) * 32u + lane == be) {
                                used[j] = true;
                            }
                        }
                        if (cta == 0u) {
                            float chosen_sc = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (static_cast<uint32_t>(j) * 32u + lane == be) {
                                    chosen_sc = sc[j];
                                }
                            }
                            chosen_sc = wave_sum(chosen_sc);
                            if (lane == 0u) {
                                out_wts[k] = chosen_sc;
                                sum_w += chosen_sc;
                            }
                        }
                    }
                    if (cta == 0u && lane == 0u) {
                        const float inv_s = st->route_scale / (sum_w + 1.0e-20f);
                        for (uint32_t k = 0u; k < tk; ++k) out_wts[k] *= inv_s;
                    }
                }
                __syncthreads();
            }

            // Stage E: HI2 v4.1 Decode MoE (9 CTAs/expert, Cooperative Inline FWHT-128 -> x_lds, Unified Single-Round Split-K=4/2 HI2 GEMV)
            #pragma nounroll
            for (uint32_t moe_part = 0u; moe_part < 2u; ++moe_part) {
                {
                    MEGA_PHASE_WAVES;
                    G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                    G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                    G_CPTR(Hix2LayerDesc) lay = uniform_lay(st, vis);
                    const uint32_t H = st->hidden_size;
                    const uint32_t inter = st->intermediate_size;
                    const uint32_t emod = lay->expert_mod;
                    const uint32_t top_k = st->top_k;
                    const uint32_t x_stride = (moe_part == 0u) ? H : inter;
                    const uint32_t n_strips = x_stride >> 7;
                    const uint32_t mc = uniform_u32(s_loop.mega_ctas);
                    const bool multi_ek = (mc < top_k);
                    uint32_t ek_start = 0u, local_cta = 0u, exp_ctas = 0u;
                    if (!multi_ek) {
                        partition_ctas(cta, mc, top_k, ek_start, local_cta, exp_ctas);
                    } else {
                        ek_start = cta;
                        local_cta = 0u;
                        exp_ctas = 1u;
                    }
                    const uint32_t ek_step = uniform_u32(multi_ek ? mc : top_k);

                    for (uint32_t ek = ek_start; ek < top_k; ek = uniform_u32(ek + ek_step)) {
                        uint32_t eid = uniform_u32(s_loop.router_ids[ek]);
                        eid = uniform_u32((emod != 0u) ? (eid % emod) : 0u);
                        const uint32_t has_w3 = (moe_part == 0u && lay->experts_w3_va != 0ull) ? 2u : 1u;
                        G_CPTR(Hix2Hi2ExpertDesc) desc = reinterpret_cast<G_CPTR(Hix2Hi2ExpertDesc)>(lds_uniform_u64(
                            ((moe_part == 0u) ? lay->experts_w13_va : lay->experts_w2_va) +
                            static_cast<uint64_t>(eid) * sizeof(Hix2Hi2ExpertDesc)));

                        uint16_t* x_lds16 = reinterpret_cast<uint16_t*>(smem.hi2_sk.x_lds);
                        if (moe_part == 0u) {
                            G_CPTR(uint16_t) ln2_p = reinterpret_cast<G_CPTR(uint16_t)>(st->ln2_va);
                            G_CPTR(uint16_t) ics = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
                            G_CPTR(uint2) ln2_2 = reinterpret_cast<G_CPTR(uint2)>(st->ln2_va);
                            G_CPTR(uint2) ics_2 = reinterpret_cast<G_CPTR(uint2)>(desc->inv_col_scale_va);
                            const uint32_t k_loc = desc->k_pad;
                            for (uint32_t strip = wave; strip < n_strips; strip += kMegaWaves) {
                                const uint32_t base_c = strip * 128u + lane * 4u;
                                float a[4];
                                if (base_c + 3u < k_loc) {
                                    const uint2 lv = ln2_2[base_c >> 2];
                                    unpack_h2_word(lv.x, a[0], a[1]);
                                    unpack_h2_word(lv.y, a[2], a[3]);
                                    if (ics_2 != nullptr) {
                                        const uint2 iv = ics_2[base_c >> 2];
                                        float i0, i1, i2, i3;
                                        unpack_h2_word(iv.x, i0, i1);
                                        unpack_h2_word(iv.y, i2, i3);
                                        a[0] *= i0;
                                        a[1] *= i1;
                                        a[2] *= i2;
                                        a[3] *= i3;
                                    }
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        a[i] *= rademacher_sign(base_c + static_cast<uint32_t>(i));
                                    }
                                } else {
                                    #pragma unroll
                                    for (int i = 0; i < 4; ++i) {
                                        const uint32_t c = base_c + static_cast<uint32_t>(i);
                                        float fv = 0.0f;
                                        if (c < k_loc) {
                                            fv = h_bits2f(ln2_p[c]);
                                            if (ics != nullptr) fv *= h_bits2f(ics[c]);
                                            fv *= rademacher_sign(c);
                                        }
                                        a[i] = fv;
                                    }
                                }
                                fwht128_butterfly_store(a, x_lds16, base_c, lane);
                            }
                        } else {
                            G_CPTR(uint16_t) gu_p = reinterpret_cast<G_CPTR(uint16_t)>(st->gu_va) + static_cast<uint64_t>(ek) * (2u * inter);
                            G_CPTR(uint16_t) ics_p = reinterpret_cast<G_CPTR(uint16_t)>(desc->inv_col_scale_va);
                            const float gate_cap = st->gate_cap;
                            const float up_cap = st->up_cap;
                            const float inv_gc = 1.0f / gate_cap;
                            const float inv_uc = 1.0f / up_cap;
                            const uint32_t k_pad_d = desc->k_pad;
                            const uint32_t n_strips_d = k_pad_d >> 7;
                            const uint32_t tp_act = st->tp_act_off;
                            const uint32_t tp_col = st->tp_col_off;
                            for (uint32_t strip = wave; strip < n_strips_d; strip += kMegaWaves) {
                                const uint32_t base_c = strip * 128u + lane * 4u;
                                float a[4];
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    const uint32_t c_pad = base_c + static_cast<uint32_t>(i);
                                    if (c_pad >= tp_act && c_pad < tp_act + inter) {
                                        const uint32_t c_loc = c_pad - tp_act;
                                        const float gv = h_bits2f(gu_p[c_loc]);
                                        const float uv = h_bits2f(gu_p[inter + c_loc]);
                                        const float y = round_f16_f(
                                            (tanhf(gv * inv_gc) * gate_cap) *
                                            (1.0f / (1.0f + expf(-gv))) *
                                            (tanhf(uv * inv_uc) * up_cap));
                                        const float ic = (ics_p != nullptr) ? h_bits2f(ics_p[c_pad]) : 1.0f;
                                        a[i] = y * ic * rademacher_sign(tp_col + c_pad);
                                    } else {
                                        a[i] = 0.0f;
                                    }
                                }
                                fwht128_butterfly_store(a, x_lds16, base_c, lane);
                            }
                        }

                        G_CPTR(Hix2Hi2ExpertDesc) desc_w3 = (has_w3 == 2u)
                            ? reinterpret_cast<G_CPTR(Hix2Hi2ExpertDesc)>(lds_uniform_u64(
                                  lay->experts_w3_va + static_cast<uint64_t>(eid) * sizeof(Hix2Hi2ExpertDesc)))
                            : nullptr;
                        bool par_w1_w3 = false;
                        uint32_t eff_cta = local_cta;
                        uint32_t eff_ctas = exp_ctas;
                        if (has_w3 == 2u && exp_ctas >= 2u) {
                            const uint32_t w1_ctas = uniform_u32((exp_ctas + 1u) >> 1);
                            const uint32_t w3_ctas = uniform_u32(exp_ctas - w1_ctas);
                            const uint32_t tot_w1 = uniform_u32(((desc->c3 + 127u) >> 7) + ((desc->c4 + 127u) >> 7) + ((desc->c2 + 127u) >> 7));
                            const uint32_t tot_w3 = uniform_u32(((desc_w3->c3 + 127u) >> 7) + ((desc_w3->c4 + 127u) >> 7) + ((desc_w3->c2 + 127u) >> 7));
                            if (tot_w1 <= w1_ctas * 2u && tot_w3 <= w3_ctas * 2u) {
                                par_w1_w3 = true;
                                if (local_cta < w1_ctas) {
                                    eff_cta = local_cta;
                                    eff_ctas = w1_ctas;
                                } else {
                                    desc = desc_w3;
                                    eff_cta = uniform_u32(local_cta - w1_ctas);
                                    eff_ctas = w3_ctas;
                                }
                            }
                        }
                        const uint32_t w_sub_iters = par_w1_w3 ? 1u : has_w3;

                        #pragma nounroll
                        for (uint32_t w_sub = 0u; w_sub < w_sub_iters; w_sub = uniform_u32(w_sub + 1u)) {
                            if (w_sub != 0u) {
                                __syncthreads();
                                desc = desc_w3;
                            }
                            G_CPTR(uint16_t) cb4_g = reinterpret_cast<G_CPTR(uint16_t)>(desc->cb4_va);
                            smem.hi2_sk.cb4[tid] = static_cast<uint32_t>(cb4_g[tid & 15u]) |
                                                   (static_cast<uint32_t>(cb4_g[(tid >> 4) & 15u]) << 16);
                            if (tid < 64u) {
                                smem.hi2_sk.cb3[tid] = decode_i3_pair(
                                    tid & 15u, tid >> 4,
                                    desc->cb3_pack[0], desc->cb3_pack[1], desc->cb3_pack[2], desc->cb3_pack[3]);
                            }
                            if (tid < 16u) {
                                G_CPTR(uint16_t) cb2_g = reinterpret_cast<G_CPTR(uint16_t)>(desc->cb2_va);
                                smem.hi2_sk.cb2[tid] = static_cast<uint32_t>(cb2_g[tid & 3u]) |
                                                       (static_cast<uint32_t>(cb2_g[(tid >> 2) & 3u]) << 16);
                            }
                            __syncthreads();

                        const uint32_t col = lane;
                        const uint32_t t3 = uniform_u32((desc->c3 + 127u) >> 7);
                        const uint32_t t4 = uniform_u32((desc->c4 + 127u) >> 7);
                        const uint32_t t2 = uniform_u32((desc->c2 + 127u) >> 7);
                        const uint32_t t34 = uniform_u32(t3 + t4);
                        const uint32_t tot_tiles = uniform_u32(t34 + t2);
                        const uint32_t max_sk4 = uniform_u32(eff_ctas * 2u);
                        const uint32_t max_rnd_tiles = uniform_u32(eff_ctas * 4u);
                        const bool single_round = (tot_tiles <= max_rnd_tiles);
                        const uint32_t n_sk2_ctas = uniform_u32(single_round ? ((tot_tiles > max_sk4) ? ((tot_tiles - max_sk4 + 1u) >> 1) : 0u) : eff_ctas);
                        const uint32_t n_sk4_ctas = uniform_u32(eff_ctas - n_sk2_ctas);
                        const bool use_sk4 = (eff_cta < n_sk4_ctas);
                        const uint32_t sk_shift = uniform_u32(use_sk4 ? 2u : 1u);
                        const uint32_t grp = uniform_u32(use_sk4 ? (wave >> 2) : (wave >> 1));
                        const uint32_t ks = uniform_u32(use_sk4 ? (wave & 3u) : (wave & 1u));
                        const uint32_t base_tile = uniform_u32(use_sk4
                            ? (eff_cta * 2u + grp)
                            : (n_sk4_ctas * 2u + (eff_cta - n_sk4_ctas) * 4u + grp));
                        const uint32_t max_rounds = uniform_u32(single_round ? 1u : ((tot_tiles + max_rnd_tiles - 1u) / max_rnd_tiles));

                        G_PTR(uint16_t) dst_out = (moe_part == 0u)
                            ? (reinterpret_cast<G_PTR(uint16_t)>(st->gu_va) + static_cast<uint64_t>(ek) * (2u * inter))
                            : (reinterpret_cast<G_PTR(uint16_t)>(st->expert_outs_va) + static_cast<uint64_t>(ek) * H);
                        G_CPTR(uint16_t) rsc = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_scale_va);
                        G_CPTR(uint16_t) rid = reinterpret_cast<G_CPTR(uint16_t)>(desc->row_id_va);

                        #pragma nounroll
                        for (uint32_t rnd = 0u; rnd < max_rounds; rnd = uniform_u32(rnd + 1u)) {
                            const uint32_t tile = uniform_u32(rnd * max_rnd_tiles + base_tile);
                            uint32_t b_start = 0u, b_count = 0u, n = 0u;
                            bool valid = false;
                            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                            if (tile < tot_tiles) {
                                if (tile < t3) {
                                    b_start = 0u;
                                    b_count = uniform_u32(desc->c3);
                                    n = tile * 128u + col * 4u;
                                    valid = (n < b_count);
                                    if (valid) {
                                        const uint32_t c3_p = uniform_u32((b_count + 3u) & ~3u);
                                        const uint32_t ng = uniform_u32(desc->k_pad >> 5);
                                        const uint32_t g0 = uniform_u32((ng * ks) >> sk_shift);
                                        const uint32_t g1 = uniform_u32((ng * (ks + 1u)) >> sk_shift);
                                        if (g0 < g1) {
                                            G_CPTR(uint32_t) bp = reinterpret_cast<G_CPTR(uint32_t)>(desc->w_i3_va) +
                                                n + static_cast<uint64_t>(g0) * 3u * c3_p;
                                            uint4 w0 = *reinterpret_cast<G_CPTR(uint4)>(bp);
                                            uint4 ws = *reinterpret_cast<G_CPTR(uint4)>(bp + 2u * c3_p);
                                            #pragma nounroll
                                            for (uint32_t g = g0; g + 1u < g1; ++g) {
                                                const uint4 w1 = *reinterpret_cast<G_CPTR(uint4)>(bp + c3_p);
                                                bp += 3u * c3_p;
                                                const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                                                const uint32_t wsa[4] = {ws.x, ws.y, ws.z, ws.w};
                                                #pragma nounroll
                                                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                                    const uint4 x4 = smem.hi2_sk.x_lds[g * 4u + sub];
                                                    const uint32_t sh_w = sub * 16u;
                                                    const uint32_t sh_s = sub * 8u;
                                                    #pragma unroll
                                                    for (uint32_t j = 0u; j < 4u; ++j) {
                                                        acc[j] = dot4_i3_lds(w0a[j] >> sh_w, wsa[j] >> sh_s, x4, smem.hi2_sk.cb3, acc[j]);
                                                    }
                                                }
                                                const uint4 nw0 = *reinterpret_cast<G_CPTR(uint4)>(bp);
                                                const uint4 nws = *reinterpret_cast<G_CPTR(uint4)>(bp + 2u * c3_p);
                                                const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
                                                #pragma nounroll
                                                for (uint32_t sub = 2u; sub < 4u; ++sub) {
                                                    const uint4 x4 = smem.hi2_sk.x_lds[g * 4u + sub];
                                                    const uint32_t sh_w = (sub & 1u) * 16u;
                                                    const uint32_t sh_s = sub * 8u;
                                                    #pragma unroll
                                                    for (uint32_t j = 0u; j < 4u; ++j) {
                                                        acc[j] = dot4_i3_lds(w1a[j] >> sh_w, wsa[j] >> sh_s, x4, smem.hi2_sk.cb3, acc[j]);
                                                    }
                                                }
                                                w0 = nw0;
                                                ws = nws;
                                            }
                                            {
                                                const uint32_t g = g1 - 1u;
                                                const uint4 w1 = *reinterpret_cast<G_CPTR(uint4)>(bp + c3_p);
                                                const uint32_t w0a[4] = {w0.x, w0.y, w0.z, w0.w};
                                                const uint32_t wsa[4] = {ws.x, ws.y, ws.z, ws.w};
                                                #pragma nounroll
                                                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                                    const uint4 x4 = smem.hi2_sk.x_lds[g * 4u + sub];
                                                    const uint32_t sh_w = sub * 16u;
                                                    const uint32_t sh_s = sub * 8u;
                                                    #pragma unroll
                                                    for (uint32_t j = 0u; j < 4u; ++j) {
                                                        acc[j] = dot4_i3_lds(w0a[j] >> sh_w, wsa[j] >> sh_s, x4, smem.hi2_sk.cb3, acc[j]);
                                                    }
                                                }
                                                const uint32_t w1a[4] = {w1.x, w1.y, w1.z, w1.w};
                                                #pragma nounroll
                                                for (uint32_t sub = 2u; sub < 4u; ++sub) {
                                                    const uint4 x4 = smem.hi2_sk.x_lds[g * 4u + sub];
                                                    const uint32_t sh_w = (sub & 1u) * 16u;
                                                    const uint32_t sh_s = sub * 8u;
                                                    #pragma unroll
                                                    for (uint32_t j = 0u; j < 4u; ++j) {
                                                        acc[j] = dot4_i3_lds(w1a[j] >> sh_w, wsa[j] >> sh_s, x4, smem.hi2_sk.cb3, acc[j]);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else if (tile < t34) {
                                    b_start = uniform_u32(desc->c3);
                                    b_count = uniform_u32(desc->c4);
                                    n = (tile - t3) * 128u + col * 4u;
                                    valid = (n < b_count);
                                    if (valid) {
                                        const uint32_t c4_p = uniform_u32((b_count + 3u) & ~3u);
                                        const uint32_t nw = uniform_u32(desc->k_pad >> 3);
                                        const uint32_t w0_k = uniform_u32((nw * ks) >> sk_shift);
                                        const uint32_t w1_k = uniform_u32((nw * (ks + 1u)) >> sk_shift);
                                        if (w0_k < w1_k) {
                                            G_CPTR(uint32_t) bp = reinterpret_cast<G_CPTR(uint32_t)>(desc->w_i4_va) +
                                                n + static_cast<uint64_t>(w0_k) * c4_p;
                                            uint4 w = *reinterpret_cast<G_CPTR(uint4)>(bp);
                                            bp += c4_p;
                                            auto step_i4 = [&](uint4 w_cur, uint32_t wi_idx) {
                                                const uint32_t wa[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                                                const uint4 x4 = smem.hi2_sk.x_lds[wi_idx];
                                                #pragma unroll
                                                for (uint32_t j = 0u; j < 4u; ++j) {
                                                    const uint32_t wv = wa[j];
                                                    float c = acc[j];
                                                    c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb4[wv & 0xFFu]), as_v2h(x4.x), c, false);
                                                    c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb4[(wv >> 8) & 0xFFu]), as_v2h(x4.y), c, false);
                                                    c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb4[(wv >> 16) & 0xFFu]), as_v2h(x4.z), c, false);
                                                    c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb4[wv >> 24]), as_v2h(x4.w), c, false);
                                                    acc[j] = c;
                                                }
                                            };
                                            #pragma nounroll
                                            for (uint32_t wi = w0_k; wi + 1u < w1_k; ++wi) {
                                                const uint4 wn = *reinterpret_cast<G_CPTR(uint4)>(bp);
                                                bp += c4_p;
                                                step_i4(w, wi);
                                                w = wn;
                                            }
                                            step_i4(w, w1_k - 1u);
                                        }
                                    }
                                } else {
                                    b_start = uniform_u32(desc->c3 + desc->c4);
                                    b_count = uniform_u32(desc->c2);
                                    n = (tile - t34) * 128u + col * 4u;
                                    valid = (n < b_count);
                                    if (valid) {
                                        const uint32_t c2_p = uniform_u32((b_count + 3u) & ~3u);
                                        const uint32_t nw = uniform_u32(desc->k_pad >> 4);
                                        const uint32_t w0_k = uniform_u32((nw * ks) >> sk_shift);
                                        const uint32_t w1_k = uniform_u32((nw * (ks + 1u)) >> sk_shift);
                                        if (w0_k < w1_k) {
                                            G_CPTR(uint32_t) bp = reinterpret_cast<G_CPTR(uint32_t)>(desc->w_i2_va) +
                                                n + static_cast<uint64_t>(w0_k) * c2_p;
                                            uint4 w = *reinterpret_cast<G_CPTR(uint4)>(bp);
                                            bp += c2_p;
                                            auto step_i2 = [&](uint4 w_cur, uint32_t wi_idx) {
                                                const uint32_t wa[4] = {w_cur.x, w_cur.y, w_cur.z, w_cur.w};
                                                #pragma unroll
                                                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                                    const uint4 x4 = smem.hi2_sk.x_lds[wi_idx * 2u + sub];
                                                    const uint32_t sh_w = sub * 16u;
                                                    #pragma unroll
                                                    for (uint32_t j = 0u; j < 4u; ++j) {
                                                        const uint32_t w16 = wa[j] >> sh_w;
                                                        float c = acc[j];
                                                        c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb2[w16 & 0xFu]), as_v2h(x4.x), c, false);
                                                        c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb2[(w16 >> 4) & 0xFu]), as_v2h(x4.y), c, false);
                                                        c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb2[(w16 >> 8) & 0xFu]), as_v2h(x4.z), c, false);
                                                        c = __builtin_amdgcn_fdot2(as_v2h(smem.hi2_sk.cb2[(w16 >> 12) & 0xFu]), as_v2h(x4.w), c, false);
                                                        acc[j] = c;
                                                    }
                                                }
                                            };
                                            #pragma nounroll
                                            for (uint32_t wi = w0_k; wi + 1u < w1_k; ++wi) {
                                                const uint4 wn = *reinterpret_cast<G_CPTR(uint4)>(bp);
                                                bp += c2_p;
                                                step_i2(w, wi);
                                                w = wn;
                                            }
                                            step_i2(w, w1_k - 1u);
                                        }
                                    }
                                }
                                #pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    smem.hi2_sk.kred[wave][j][col] = acc[j];
                                }
                            }
                            __syncthreads();

                            if (tile < tot_tiles && ks == 0u && valid) {
                                const uint32_t w_base = use_sk4 ? (grp * 4u) : (grp * 2u);
                                #pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    if (n + j < b_count) {
                                        const uint32_t row = b_start + n + j;
                                        float tot = smem.hi2_sk.kred[w_base + 0u][j][col] +
                                                    smem.hi2_sk.kred[w_base + 1u][j][col];
                                        if (use_sk4) {
                                            tot += smem.hi2_sk.kred[w_base + 2u][j][col] +
                                                   smem.hi2_sk.kred[w_base + 3u][j][col];
                                        }
                                        const float sc = h_bits2f(rsc[row]);
                                        const uint32_t phys_r = static_cast<uint32_t>(rid[row]);
                                        dst_out[phys_r] = f2h_bits(tot * sc);
                                    }
                                }
                            }
                            if (max_rounds > 1u) __syncthreads();
                        }
                        } // end w_sub
                        if (multi_ek) __syncthreads();
                    }
                    mega_grid_sync(state_va, &s_loop.step_gen);
                }
            }

            // Stage E5: Weighted MoE sum + (optional TP P2P AR) + post_mlp_sconv + Residual Update
            {
                MEGA_PHASE_CTA_TID;
                G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
                G_CPTR(Hix2VisitDesc) vis = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st->visits_va)[v];
                G_CPTR(Hix2LayerDesc) lay = uniform_lay(st, vis);
                const uint32_t seq_pos = s_loop.seq_pos;
                const uint32_t H = st->hidden_size;
                const uint32_t tp_world = uniform_u32(st->tp_world);
                const bool do_p2p = (tp_world > 1u && st->p2p_state_va != 0ull);
                G_CPTR(Hix2P2pState) ps_e5 = nullptr;
                uint32_t p2p_seq = 0u;
                uint32_t p2p_slot = 0u;
                bool p2p_aborted = false;
                uint64_t p2p_max_elems = 0ull;
                if (do_p2p) {
                    ps_e5 = reinterpret_cast<G_CPTR(Hix2P2pState)>(lds_uniform_u64(st->p2p_state_va));
                    mega_p2p_begin_seq(ps_e5, p2p_seq, p2p_slot, p2p_aborted, p2p_max_elems);
                }
                const uint32_t e_stride = uniform_u32(s_loop.mega_ctas * kMegaThreads);
                for (uint32_t c = cta * kMegaThreads + tid; c < H; c += e_stride) {
                    G_CPTR(uint16_t) eo = reinterpret_cast<G_CPTR(uint16_t)>(st->expert_outs_va);
                    G_CPTR(float) wts = reinterpret_cast<G_CPTR(float)>(st->router_wts_va);
                    float x0 = 0.0f;
                    for (uint32_t k = 0u; k < st->top_k; ++k) {
                        x0 += wts[k] * h_bits2f(eo[static_cast<uint64_t>(k) * H + c]);
                    }
                    if (do_p2p) {
                        reinterpret_cast<G_PTR(float)>(st->moe_acc_va)[c] = x0;
                        if (!p2p_aborted) {
                            const uint32_t rank = ps_e5->rank;
                            const uint64_t slot_elems = (static_cast<uint64_t>(p2p_slot) * tp_world + rank) * p2p_max_elems;
                            for (uint32_t k = 1u; k < tp_world; ++k) {
                                const uint32_t j = (rank + k) % tp_world;
                                reinterpret_cast<G_PTR(float)>(reinterpret_cast<G_PTR(float)>(ps_e5->peer_stage_va[j]) + slot_elems)[c] = x0;
                            }
                        }
                    } else {
                        G_PTR(float) mst = reinterpret_cast<G_PTR(float)>(vis->mlp_state_va);
                        const float4 cw4 = reinterpret_cast<G_CPTR(float4)>(lay->post_mlp_conv_w_va)[c];
                        const float h1 = (seq_pos >= 1u) ? mst[0u * H + c] : 0.0f;
                        const float h2 = (seq_pos >= 2u) ? mst[1u * H + c] : 0.0f;
                        const float h3 = (seq_pos >= 3u) ? mst[2u * H + c] : 0.0f;
                        const float pm = (x0 * cw4.w + h1 * cw4.z + h2 * cw4.y + h3 * cw4.x + x0) * rsqrtf(5.0f);
                        mst[0u * H + c] = x0;
                        mst[1u * H + c] = h1;
                        mst[2u * H + c] = h2;
                        reinterpret_cast<G_PTR(float)>(st->hidden_va)[c] = reinterpret_cast<G_CPTR(float)>(st->residual_va)[c] + pm;
                    }
                }
                if (do_p2p) {
                    mega_p2p_sync_and_wait(state_va, ps_e5, p2p_seq, p2p_aborted, &s_loop.step_gen);
                    G_CPTR(Hix2MegaState) __restrict__ st_e5 = uniform_st(state_va);
                    G_CPTR(Hix2VisitDesc) vis_e5 = &reinterpret_cast<G_CPTR(Hix2VisitDesc)>(st_e5->visits_va)[v];
                    G_CPTR(Hix2LayerDesc) lay_e5 = uniform_lay(st_e5, vis_e5);
                    for (uint32_t c = cta * kMegaThreads + tid; c < H; c += e_stride) {
                        const float self_x0 = reinterpret_cast<G_CPTR(float)>(st_e5->moe_acc_va)[c];
                        const float x0 = (!p2p_aborted && (*reinterpret_cast<G_CPTR(uint32_t)>(ps_e5->timeout_va) == 0u))
                            ? mega_p2p_load_sum_f1(ps_e5, p2p_slot, ps_e5->rank, tp_world, p2p_max_elems, self_x0, c)
                            : self_x0;
                        G_PTR(float) mst = reinterpret_cast<G_PTR(float)>(vis_e5->mlp_state_va);
                        const float4 cw4 = reinterpret_cast<G_CPTR(float4)>(lay_e5->post_mlp_conv_w_va)[c];
                        const float h1 = (seq_pos >= 1u) ? mst[0u * H + c] : 0.0f;
                        const float h2 = (seq_pos >= 2u) ? mst[1u * H + c] : 0.0f;
                        const float h3 = (seq_pos >= 3u) ? mst[2u * H + c] : 0.0f;
                        const float pm = (x0 * cw4.w + h1 * cw4.z + h2 * cw4.y + h3 * cw4.x + x0) * rsqrtf(5.0f);
                        mst[0u * H + c] = x0;
                        mst[1u * H + c] = h1;
                        mst[2u * H + c] = h2;
                        reinterpret_cast<G_PTR(float)>(st_e5->hidden_va)[c] = reinterpret_cast<G_CPTR(float)>(st_e5->residual_va)[c] + pm;
                    }
                }
                mega_grid_sync(state_va, &s_loop.step_gen);
            }
        } // end visits loop

        // 2. Final AttnRes + RMSNorm -> hq (FP16) and BF16 tap3
        {
            MEGA_PHASE_CTA_TID;
            G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
            const uint32_t H = st->hidden_size;
            if (cta == 0u) {
                compute_attn_res_cta0(
                    reinterpret_cast<G_CPTR(float)>(st->block_states_va),
                    s_loop.n_blocks,
                    reinterpret_cast<G_CPTR(float)>(st->hidden_va),
                    reinterpret_cast<G_CPTR(float)>(st->final_ar_q_va),
                    nullptr,
                    reinterpret_cast<G_PTR(float)>(st->ar_qkv_va),
                    nullptr,
                    1u,
                    H,
                    st->rms_eps,
                    smem.ar.lds2,
                    smem.ar.lds_inv,
                    smem.ar.lds_w);

                G_CPTR(float4) src4 = reinterpret_cast<G_CPTR(float4)>(st->ar_qkv_va);
                G_CPTR(float4) nw4 = reinterpret_cast<G_CPTR(float4)>(st->final_norm_w_va);
                G_PTR(uint2) dst2 = reinterpret_cast<G_PTR(uint2)>(st->hq_va);
                const uint32_t h4_cnt = H >> 2;
                float sq = 0.0f;
                for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                    const float4 x = src4[h4];
                    sq += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
                }
                const float inv = rsqrtf(cta64_sum(sq, smem.ar.lds2) / static_cast<float>(H) + st->rms_eps);
                const bool cap = (s_loop.capture_taps != 0u && s_loop.taps_bf16_va != 0ull);
                G_PTR(uint2) tap2 = reinterpret_cast<G_PTR(uint2)>(s_loop.taps_bf16_va + static_cast<uint64_t>(3u) * H * sizeof(uint16_t));
                for (uint32_t h4 = tid; h4 < h4_cnt; h4 += kMegaThreads) {
                    const float4 x = src4[h4];
                    const float4 w = nw4[h4];
                    const float y0 = x.x * inv * w.x;
                    const float y1 = x.y * inv * w.y;
                    const float y2 = x.z * inv * w.z;
                    const float y3 = x.w * inv * w.w;
                    if (cap) {
                        tap2[h4] = make_uint2(
                            static_cast<uint32_t>(f2bf16_rtne_bits(y0)) | (static_cast<uint32_t>(f2bf16_rtne_bits(y1)) << 16),
                            static_cast<uint32_t>(f2bf16_rtne_bits(y2)) | (static_cast<uint32_t>(f2bf16_rtne_bits(y3)) << 16));
                    }
                    dst2[h4] = make_uint2(pack_h2_bits(y0, y1), pack_h2_bits(y2, y3));
                }
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
        }

        // 3. LM Head GEMV (Vocab-Parallel across TP ranks) + Softcap(30) + Deterministic Argmax / GPU Sample
        {
            MEGA_PHASE_WAVES;
            G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
            const uint32_t H = st->hidden_size;
            const uint32_t vocab_local = (st->vocab_local != 0u) ? st->vocab_local : s_loop.vocab_size;
            const uint32_t vocab_start = st->vocab_start;
            const float softcap = s_loop.softcap;
            const bool do_sample = (s_loop.temperature > 0.0f && s_loop.top_k != 1u && st->tp_world <= 1u);
            const bool write_host = (s_loop.out_logits_va != 0ull);
            const bool write_logits = write_host || do_sample;
            const bool need_softcap = (softcap > 0.0f) && write_logits;
            const uint32_t u_nv4 = uniform_u32(H >> 3);
            const uint32_t u_row_bytes = uniform_u32(u_nv4 * 16u);
            stage_x_v4(reinterpret_cast<G_CPTR(uint4)>(st->hq_va), u_nv4, smem.gemv.xs4, tid);
            const uint64_t w_base_va = lds_uniform_u64(st->lm_head_w_va);
            const __amdgpu_buffer_rsrc_t lm_rsrc = make_buf_rsrc(w_base_va, vocab_local * u_row_bytes);
            G_PTR(float) logits_dst = reinterpret_cast<G_PTR(float)>(write_host ? s_loop.out_logits_va : st->logits_va);
            const uint32_t n_quads = uniform_u32((vocab_local + 3u) >> 2);

            float best_val = -1.0e30f;
            uint32_t best_idx = 0xFFFFFFFFu;
            #pragma nounroll
            for (uint32_t quad = global_wave; quad < n_quads; quad = uniform_u32(quad + total_waves)) {
                const uint32_t r0 = uniform_u32(quad * 4u);
                float a[4];
                dot2_f16_lds_r4_rsrc<2>(smem.gemv.xs4, lm_rsrc, uniform_u32(r0 * u_row_bytes), u_row_bytes, u_nv4, lane, a[0], a[1], a[2], a[3]);
                if (lane == 0u) {
                    float lg[4];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        float v = need_softcap ? (tanhf(a[j] / softcap) * softcap) : a[j];
                        if (write_logits && isnan(v)) v = -1.0e30f;
                        lg[j] = v;
                    }
                    if (write_logits && r0 + 3u < vocab_local) {
                        if (write_host) {
                            hix2_store_nt_f4(&logits_dst[r0], lg[0], lg[1], lg[2], lg[3]);
                        } else {
                            *reinterpret_cast<G_PTR(float4)>(&logits_dst[r0]) = make_float4(lg[0], lg[1], lg[2], lg[3]);
                        }
                    }
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t ri = r0 + j;
                        if (ri < vocab_local) {
                            if (write_logits && r0 + 3u >= vocab_local) {
                                if (write_host) {
                                    store_slc_f32(&logits_dst[ri], lg[j]);
                                } else {
                                    logits_dst[ri] = lg[j];
                                }
                            }
                            if (!do_sample) {
                                const uint32_t ri_global = vocab_start + ri;
                                const float bv = lg[j];
                                if (bv > best_val || (bv == best_val && ri_global < best_idx)) {
                                    best_val = bv;
                                    best_idx = ri_global;
                                }
                            }
                        }
                    }
                }
            }
            if (!do_sample) {
                __syncthreads();
                if (lane == 0u) {
                    smem.lm.val[wave] = best_val;
                    smem.lm.idx[wave] = best_idx;
                }
                __syncthreads();
                if (tid == 0u) {
                    float c_val = smem.lm.val[0];
                    uint32_t c_idx = smem.lm.idx[0];
                    for (uint32_t w = 1u; w < kMegaWaves; ++w) {
                        if (smem.lm.val[w] > c_val || (smem.lm.val[w] == c_val && smem.lm.idx[w] < c_idx)) {
                            c_val = smem.lm.val[w];
                            c_idx = smem.lm.idx[w];
                        }
                    }
                    reinterpret_cast<G_PTR(float)>(st->argmax_val_va)[cta] = c_val;
                    reinterpret_cast<G_PTR(uint32_t)>(st->argmax_idx_va)[cta] = c_idx;
                }
            }
            mega_grid_sync(state_va, &s_loop.step_gen);
        }

        if (__builtin_expect(hix2_mega_sync_aborted(s_loop.step_gen), 0)) {
            if (uniform_u32(phase_u32(s_loop.cta)) == 0u && phase_u32(static_cast<uint32_t>(threadIdx.x)) == 0u) {
                G_PTR(volatile Hix2StepPacket) pkt = reinterpret_cast<G_PTR(volatile Hix2StepPacket)>(uniform_st(state_va)->step_pkt_va);
                pkt->status = HIX2_STEP_STATUS_ABORT;
                pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                __atomic_store_n(const_cast<G_PTR(uint64_t)>(&pkt->complete_seq), s_loop.seen_seq, __ATOMIC_RELEASE);
            }
            break;
        }

        if (uniform_u32(phase_u32(s_loop.cta)) == 0u) {
            G_CPTR(Hix2MegaState) __restrict__ st = uniform_st(state_va);
            const bool do_sample = (s_loop.temperature > 0.0f && s_loop.top_k != 1u && st->tp_world <= 1u);
            if (do_sample) {
                const uint32_t vocab_local = (st->vocab_local != 0u) ? st->vocab_local : s_loop.vocab_size;
                const uint32_t sampled = hix2_mega_sample_logits_ni(
                    reinterpret_cast<G_PTR(float)>(st->logits_va),
                    vocab_local, s_loop.temperature, s_loop.top_p, s_loop.top_k, s_loop.rand_u01,
                    &smem.sample);
                if (static_cast<uint32_t>(threadIdx.x) == 0u) {
                    G_PTR(volatile Hix2StepPacket) pkt = reinterpret_cast<G_PTR(volatile Hix2StepPacket)>(st->step_pkt_va);
                    pkt->out_token_id = sampled;
                    pkt->status = HIX2_STEP_STATUS_OK;
                    pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                    asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                    __atomic_store_n(const_cast<G_PTR(uint64_t)>(&pkt->complete_seq), s_loop.seen_seq, __ATOMIC_RELEASE);
                }
            } else if (static_cast<uint32_t>(threadIdx.x) == 0u) {
                G_PTR(volatile Hix2StepPacket) pkt = reinterpret_cast<G_PTR(volatile Hix2StepPacket)>(st->step_pkt_va);
                G_CPTR(float) av = reinterpret_cast<G_CPTR(float)>(st->argmax_val_va);
                G_CPTR(uint32_t) ai = reinterpret_cast<G_CPTR(uint32_t)>(st->argmax_idx_va);
                float g_val = hix2_load_f32_glc(&av[0]);
                uint32_t g_idx = hix2_load_u32_glc(&ai[0]);
                const uint32_t mc = s_loop.mega_ctas;
                for (uint32_t c = 1u; c < mc; ++c) {
                    const float cv = hix2_load_f32_glc(&av[c]);
                    const uint32_t ci = hix2_load_u32_glc(&ai[c]);
                    if (cv > g_val || (cv == g_val && ci < g_idx)) {
                        g_val = cv;
                        g_idx = ci;
                    }
                }
                if (st->tp_world > 1u && st->p2p_state_va != 0ull) {
                    mega_p2p_argmax_cta0(st->p2p_state_va, g_val, g_idx, &g_idx);
                }
                pkt->out_token_id = g_idx;
                pkt->status = HIX2_STEP_STATUS_OK;
                pkt->step_cycles = gpu_wall_clock64() - s_loop.t0_clk;
                asm volatile("s_waitcnt_vscnt null, 0" ::: "memory");
                __atomic_store_n(const_cast<G_PTR(uint64_t)>(&pkt->complete_seq), s_loop.seen_seq, __ATOMIC_RELEASE);
            }
        }
        __syncthreads();
    }
#undef MEGA_PHASE_WAVES
#undef MEGA_PHASE_CTA_TID
}
