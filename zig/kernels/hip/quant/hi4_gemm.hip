// HIX2-KIR HI4 v0 kernels (gfx1030: v_dot8_i32_i4).
//
// ABI symbols:
//   hix2_hi4_gemm            W4A4 GEMM, 32 tokens x (4*8) rows per block
//   hix2_hi4_prep_sums       sumq[r,g] = sum of the group int4 codes (g=16/32)
//   hix2_hi4_act_quant       signed-Hadamard-128 + per-token/group asym int4
//                            pack, optional 9-pair QAD and escaped-column f16
//   hix2_hi4_esc_rows_gemm   A8 escaped rows via v_dot4_i32_i8 (sdot4)
//   hix2_hi4_prep_esc_sums   per-group int8 code sums for escaped rows
//
// Reference: v62-study/docs/specs/hi4-v0.md §3-§7.

#include "hix2_hi4_codec.h"
#include "hix2_kir_quant.h"
#include "hix2_kir_hi4.h"
#include "hix2_rdna.h"

namespace {

__device__ __forceinline__ float hi4_rint(float v) {
    return rintf(v);
}

__device__ __forceinline__ int hi4_clamp_i4(int q) {
    return q < -8 ? -8 : (q > 7 ? 7 : q);
}

// pack four int4 codes (nibbles 0..3, little-endian)
__device__ __forceinline__ unsigned int hi4_pack4(int q0, int q1, int q2, int q3) {
    return (static_cast<unsigned int>(q0) & 0xFu) |
           ((static_cast<unsigned int>(q1) & 0xFu) << 4) |
           ((static_cast<unsigned int>(q2) & 0xFu) << 8) |
           ((static_cast<unsigned int>(q3) & 0xFu) << 12);
}

} // namespace

#include "hi4_gemm_emit.hip"

// One thread per (row, group): sum the group sign-extended int4 codes.
extern "C" __global__ __launch_bounds__(256)
void hix2_hi4_prep_sums(const hix2_kir::Hix2Hi4PrepSumsArgs p) {
    const uint32_t group = p.group;
    const uint32_t gw = group >> 3;             // 2 (g16) or 4 (g32)
    const uint32_t groups = p.k_cols / group;
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= p.n_rows * groups) return;
    const uint32_t r = idx / groups;
    const uint32_t g = idx - r * groups;
    G_CPTR(unsigned int) wq = reinterpret_cast<G_CPTR(unsigned int)>(p.wq_va);
    G_PTR(int) sumq = reinterpret_cast<G_PTR(int)>(p.sumq_va);
    const uint64_t base =
        static_cast<uint64_t>(r) * (p.k_cols >> 3) + static_cast<uint64_t>(g) * gw;
    int s = 0;
    for (uint32_t j = 0; j < gw; ++j) s += hix2_kir::hi4_word_sum(wq[base + j]);
    sumq[static_cast<uint64_t>(r) * groups + g] = s;
}

// One thread per (escaped row, group): sum the group int8 codes.
extern "C" __global__ __launch_bounds__(256)
void hix2_hi4_prep_esc_sums(const hix2_kir::Hix2Hi4PrepEscSumsArgs p) {
    const uint32_t group = p.group;
    const uint32_t groups = p.k_cols / group;
    const uint32_t idx = static_cast<uint32_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= p.n_esc_rows * groups) return;
    const uint32_t r = idx / groups;
    const uint32_t g = idx - r * groups;
    G_CPTR(signed char) ew = reinterpret_cast<G_CPTR(signed char)>(p.esc_w8_va);
    G_PTR(int) sumq = reinterpret_cast<G_PTR(int)>(p.esc_sumq_va);
    const uint64_t base =
        static_cast<uint64_t>(r) * p.k_cols + static_cast<uint64_t>(g) * group;
    int s = 0;
    for (uint32_t j = 0; j < group; ++j) s += static_cast<int>(ew[base + j]);
    sumq[static_cast<uint64_t>(r) * groups + g] = s;
}

// One warp per (token, 128-column block):
//   signed Hadamard-128 (natural order, 1/sqrt(128)) -> 128/group asym int4
//   groups of `group` values (4 groups for g32, 8 groups for g16).
extern "C" __global__ __launch_bounds__(32)
void hix2_hi4_act_quant(const hix2_kir::Hix2Hi4ActQuantArgs p) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    const uint32_t m = static_cast<uint32_t>(blockIdx.y);
    const uint32_t blk = static_cast<uint32_t>(blockIdx.x);
    if (m >= p.m_tokens || blk >= p.n_blocks) return;

    G_CPTR(uint16_t) x = reinterpret_cast<G_CPTR(uint16_t)>(p.x_va);
    G_CPTR(signed char) signs = reinterpret_cast<G_CPTR(signed char)>(p.signs_va);
    G_PTR(unsigned int) aq = reinterpret_cast<G_PTR(unsigned int)>(p.aq_va);
    G_PTR(float) sa = reinterpret_cast<G_PTR(float)>(p.sa_va);
    G_PTR(float) zp = reinterpret_cast<G_PTR(float)>(p.zp_va);

    // Four consecutive elements per lane: block*128 + lane*4 + j.
    const uint64_t x_base = static_cast<uint64_t>(m) * p.k_cols + blk * 128u + lane * 4u;
    const uint64_t s_base = static_cast<uint64_t>(blk) * 128u + lane * 4u;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float value = hix2_h_bits2f(x[x_base + static_cast<uint64_t>(j)]);
        if (p.signs_va != 0ull) {
            value *= (signs[s_base + static_cast<uint64_t>(j)] < 0) ? -1.0f : 1.0f;
        }
        v[j] = value;
    }

    // Intra-lane stages: stride 1 then 2.
    {
        const float a = v[0] + v[1], b = v[0] - v[1];
        const float c = v[2] + v[3], d = v[2] - v[3];
        v[0] = a; v[1] = b; v[2] = c; v[3] = d;
    }
    {
        const float a = v[0] + v[2], b = v[1] + v[3];
        const float c = v[0] - v[2], d = v[1] - v[3];
        v[0] = a; v[1] = b; v[2] = c; v[3] = d;
    }
    // Cross-lane stages: element stride 4*2^s <=> lane xor (1<<s).
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        const uint32_t mask = 1u << s;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float pv = __shfl_xor(v[j], mask);
            v[j] = (lane & mask) ? (pv - v[j]) : (v[j] + pv);
        }
    }
    const float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= inv_sqrt128;

    // Capture unquantized fp16 rotated values at escaped column indices.
    if (p.n_esc_cols != 0u && p.esc_cols_va != 0ull && p.esc_x_va != 0ull) {
        G_CPTR(int) ecols = reinterpret_cast<G_CPTR(int)>(p.esc_cols_va);
        G_PTR(uint16_t) ex = reinterpret_cast<G_PTR(uint16_t)>(p.esc_x_va);
        const int base_col = static_cast<int>(blk * 128u + lane * 4u);
        const uint64_t xb = static_cast<uint64_t>(m) * static_cast<uint64_t>(p.n_esc_cols);
        for (uint32_t e = 0; e < p.n_esc_cols; ++e) {
            const int ec = ecols[e];
            if (ec >= base_col && ec < base_col + 4) {
                ex[xb + e] = hix2_f2h_bits(v[ec - base_col]);
            }
        }
    }

    // Group layout: each group owns lanes_per_group lanes x 4 values.
    const uint32_t group = p.group;
    const uint32_t lanes_per_group = group >> 2;   // 4 (g16) or 8 (g32)
    const uint32_t gl = lane & (lanes_per_group - 1u);
    const uint32_t g = lane / lanes_per_group;     // group within the 128-block
    const uint32_t groups_per_block = 128u / group;
    float lo = v[0], hi = v[0];
    #pragma unroll
    for (int j = 1; j < 4; ++j) {
        lo = v[j] < lo ? v[j] : lo;
        hi = v[j] > hi ? v[j] : hi;
    }
    for (uint32_t mask = 1; mask < lanes_per_group; mask <<= 1) {
        lo = fminf(lo, __shfl_xor(lo, mask));
        hi = fmaxf(hi, __shfl_xor(hi, mask));
    }
    const float sa0 = ((hi - lo) / 15.0f) > 0.0f ? ((hi - lo) / 15.0f) : 1e-6f;
    const float mid = 0.5f * (hi + lo);
    const float z0 = mid + 0.5f * sa0;
    float s_scale = sa0;
    float z = z0;

    if (p.qad != 0u) {
        const float mults[3] = {0.9375f, 1.0f, 1.0625f};
        const float shifts[3] = {-0.25f, 0.0f, 0.25f};
        float best_cost = 3.4e38f;
        float best_sa = sa0;
        float best_z = z0;
        for (int mi = 0; mi < 3; ++mi) {
            const float sc = sa0 * mults[mi];
            for (int si = 0; si < 3; ++si) {
                const float zc = mid + (0.5f + shifts[si]) * sc;
                float c = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int qc = hi4_clamp_i4(
                        static_cast<int>(hi4_rint((v[j] - zc) / sc)));
                    const float r = sc * static_cast<float>(qc) + zc;
                    const float e = v[j] - r;
                    c += e * e;
                }
                for (uint32_t mask = 1; mask < lanes_per_group; mask <<= 1) {
                    c += __shfl_xor(c, mask);
                }
                if (gl == 0u && c < best_cost) {
                    best_cost = c;
                    best_sa = sc;
                    best_z = zc;
                }
            }
        }
        const int src = static_cast<int>(g * lanes_per_group);
        s_scale = __shfl(best_sa, src);
        z = __shfl(best_z, src);
    }

    const int q0 = hi4_clamp_i4(static_cast<int>(hi4_rint((v[0] - z) / s_scale)));
    const int q1 = hi4_clamp_i4(static_cast<int>(hi4_rint((v[1] - z) / s_scale)));
    const int q2 = hi4_clamp_i4(static_cast<int>(hi4_rint((v[2] - z) / s_scale)));
    const int q3 = hi4_clamp_i4(static_cast<int>(hi4_rint((v[3] - z) / s_scale)));

    // Pair adjacent lanes: each word carries 8 codes (spec §5), so the even
    // lane of the pair writes its own four plus its partner's four.
    const int q0p = __shfl_xor(q0, 1);
    const int q1p = __shfl_xor(q1, 1);
    const int q2p = __shfl_xor(q2, 1);
    const int q3p = __shfl_xor(q3, 1);
    const uint32_t gw_a = group >> 3;
    if ((gl & 1u) == 0u) {
        const uint64_t word_index = static_cast<uint64_t>(m) * (p.k_cols >> 3) +
                                    static_cast<uint64_t>(blk) * 16u +
                                    static_cast<uint64_t>(g) * gw_a + (gl >> 1);
        aq[word_index] = hi4_pack4(q0, q1, q2, q3) |
                         (hi4_pack4(q0p, q1p, q2p, q3p) << 16);
    }
    if (gl == 0u) {
        const uint32_t groups = p.k_cols / group;
        const uint64_t gi = static_cast<uint64_t>(m) * groups +
                            static_cast<uint64_t>(blk) * groups_per_block + g;
        sa[gi] = s_scale;
        zp[gi] = z;
    }
}
