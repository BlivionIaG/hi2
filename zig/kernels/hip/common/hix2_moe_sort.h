#pragma once

#include "hix2_abi.h"
#include "hix2_fwht.h"

template <int Mask>
__device__ __forceinline__ uint32_t hix2_moe_bitonic_step(uint32_t key, uint32_t lane, bool dir) {
    const uint32_t peer = hix2_shfl_xor_u32<Mask>(key);
    const bool hi_lane = (lane & static_cast<uint32_t>(Mask)) != 0u;
    const bool take_max = (hi_lane != dir);
    return take_max ? ((key > peer) ? key : peer) : ((key < peer) ? key : peer);
}

__device__ __forceinline__ uint32_t hix2_moe_bitonic_sort32(uint32_t key, uint32_t lane) {
    key = hix2_moe_bitonic_step<1>(key, lane, (lane & 2u) != 0u);
    {
        const bool d = (lane & 4u) != 0u;
        key = hix2_moe_bitonic_step<2>(key, lane, d);
        key = hix2_moe_bitonic_step<1>(key, lane, d);
    }
    {
        const bool d = (lane & 8u) != 0u;
        key = hix2_moe_bitonic_step<4>(key, lane, d);
        key = hix2_moe_bitonic_step<2>(key, lane, d);
        key = hix2_moe_bitonic_step<1>(key, lane, d);
    }
    {
        const bool d = (lane & 16u) != 0u;
        key = hix2_moe_bitonic_step<8>(key, lane, d);
        key = hix2_moe_bitonic_step<4>(key, lane, d);
        key = hix2_moe_bitonic_step<2>(key, lane, d);
        key = hix2_moe_bitonic_step<1>(key, lane, d);
    }
    key = hix2_moe_bitonic_step<16>(key, lane, false);
    key = hix2_moe_bitonic_step<8>(key, lane, false);
    key = hix2_moe_bitonic_step<4>(key, lane, false);
    key = hix2_moe_bitonic_step<2>(key, lane, false);
    key = hix2_moe_bitonic_step<1>(key, lane, false);
    return key;
}

__device__ __forceinline__ void hix2_moe_run_info(
    uint32_t key,
    uint32_t lane,
    uint32_t& my_eid,
    uint32_t& run_start,
    uint32_t& rank_in_run,
    uint32_t& run_len,
    bool& is_head,
    bool& is_tail) {
    my_eid = key >> 5;
    const uint32_t prev_lane = (lane - 1u) & 31u;
    const uint32_t prev_eid = static_cast<uint32_t>(
        __builtin_amdgcn_ds_bpermute(static_cast<int>(prev_lane << 2), static_cast<int>(my_eid)));
    is_head = (lane == 0u) || (my_eid != prev_eid);
    const uint32_t head_mask = static_cast<uint32_t>(__ballot(is_head));
    const uint32_t incl = 0xFFFFFFFFu >> (31u - lane);
    const uint32_t heads_le = head_mask & incl;
    run_start = 31u - static_cast<uint32_t>(__clz(heads_le));
    const uint32_t heads_gt = head_mask & ~incl;
    const uint32_t next_start = (heads_gt != 0u) ? static_cast<uint32_t>(__ffs(static_cast<int>(heads_gt)) - 1) : 32u;
    rank_in_run = lane - run_start;
    run_len = next_start - run_start;
    is_tail = (lane + 1u == next_start);
}

__device__ __forceinline__ uint32_t hix2_moe_num_tiles(uint32_t cnt, uint32_t bm) {
    if (bm == 64u) return (cnt + 63u) >> 6;
    if (bm == 32u) return (cnt + 31u) >> 5;
    if (bm == 16u) return (cnt + 15u) >> 4;
    return (cnt + bm - 1u) / bm;
}

__device__ __forceinline__ void hix2_moe_wave_scan2(
    uint32_t lane,
    uint32_t& ve,
    uint32_t& vt) {
    #pragma unroll
    for (uint32_t d = 1u; d <= 16u; d <<= 1) {
        const uint32_t src_addr = ((lane - d) & 31u) << 2;
        const uint32_t p_ve = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(static_cast<int>(src_addr), static_cast<int>(ve)));
        const uint32_t p_vt = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(static_cast<int>(src_addr), static_cast<int>(vt)));
        if (lane >= d) {
            ve += p_ve;
            vt += p_vt;
        }
    }
}

__device__ __forceinline__ void hix2_moe_1cta_scan(
    uint32_t tid,
    uint32_t wave,
    uint32_t lane,
    uint32_t emod,
    uint32_t bm,
    uint32_t* w_buf,
    uint32_t* s_wave_e,
    uint32_t* s_wave_t,
    G_PTR(Hix2MoeCtaInfo) cta_info,
    G_PTR(uint32_t) num_ctas_ptr) {
    uint32_t run_e = 0u;
    uint32_t run_t = 0u;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const uint32_t base_e = static_cast<uint32_t>(pass) * 256u;
        if (base_e < emod) {
            const uint32_t e = base_e + tid;
            uint32_t ve0 = 0u;
            if (e < emod) {
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    ve0 += w_buf[w * emod + e];
                }
            }
            const uint32_t vt0 = (e < emod) ? hix2_moe_num_tiles(ve0, bm) : 0u;
            uint32_t ve = ve0;
            uint32_t vt = vt0;
            hix2_moe_wave_scan2(lane, ve, vt);
            if (lane == 31u) {
                s_wave_e[wave] = ve;
                s_wave_t[wave] = vt;
            }
            __syncthreads();
            uint32_t w_off_e = 0u;
            uint32_t w_off_t = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < wave) {
                    w_off_e += s_wave_e[w];
                    w_off_t += s_wave_t[w];
                }
            }
            const uint32_t excl_e = run_e + w_off_e + ve - ve0;
            const uint32_t excl_t = run_t + w_off_t + vt - vt0;
            if (e < emod) {
                uint32_t cur = excl_e;
                #pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const uint32_t wc = w_buf[w * emod + e];
                    w_buf[w * emod + e] = cur;
                    cur += wc;
                }
                for (uint32_t t = 0u; t < vt0; ++t) {
                    const uint32_t rem = ve0 - t * bm;
                    cta_info[excl_t + t].eid = static_cast<int32_t>(e);
                    cta_info[excl_t + t].start = static_cast<int32_t>(excl_e + t * bm);
                    cta_info[excl_t + t].count = static_cast<int32_t>((rem < bm) ? rem : bm);
                    cta_info[excl_t + t].pad = 0;
                }
            }
            uint32_t pass_e = 0u;
            uint32_t pass_t = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                pass_e += s_wave_e[w];
                pass_t += s_wave_t[w];
            }
            run_e += pass_e;
            run_t += pass_t;
            __syncthreads();
        }
    }
    if (tid == 0u) {
        *num_ctas_ptr = run_t;
    }
}

__device__ __forceinline__ void hix2_moe_sort_tiles_1cta_impl(Hix2MoeSortTilesArgs args) {
    const uint32_t pairs = args.m_tokens * args.top_k;
    const uint32_t emod = args.expert_mod;
    if (emod == 0u || emod > 512u) return;
    const uint32_t bm = (args.tile_bm != 0u) ? args.tile_bm : 32u;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5;
    const uint32_t lane = tid & 31u;

    G_CPTR(uint32_t) rids = reinterpret_cast<G_CPTR(uint32_t)>(args.router_ids_va);
    G_PTR(int32_t) sorted_ids = reinterpret_cast<G_PTR(int32_t)>(args.sorted_ids_va);
    G_PTR(Hix2MoeCtaInfo) cta_info = reinterpret_cast<G_PTR(Hix2MoeCtaInfo)>(args.cta_info_va);
    G_PTR(uint32_t) num_ctas_ptr = reinterpret_cast<G_PTR(uint32_t)>(args.num_ctas_va);

    __shared__ uint32_t w_buf[8 * 512];
    __shared__ uint32_t s_wave_e[8];
    __shared__ uint32_t s_wave_t[8];

    const uint32_t total_wb = 8u * emod;
    for (uint32_t i = tid; i < total_wb; i += 256u) {
        w_buf[i] = 0u;
    }
    __syncthreads();

    if (pairs <= 256u) {
        const uint32_t p_chunk = wave * 32u;
        const uint32_t p = p_chunk + lane;
        const uint32_t eid = (p < pairs) ? (rids[p] % emod) : emod;
        const uint32_t key = hix2_moe_bitonic_sort32((eid << 5) | lane, lane);
        uint32_t my_eid, run_start, rank_in_run, run_len;
        bool is_head, is_tail;
        hix2_moe_run_info(key, lane, my_eid, run_start, rank_in_run, run_len, is_head, is_tail);
        if (is_tail && my_eid < emod) {
            w_buf[wave * emod + my_eid] = run_len;
        }
        __syncthreads();

        hix2_moe_1cta_scan(tid, wave, lane, emod, bm, w_buf, s_wave_e, s_wave_t, cta_info, num_ctas_ptr);

        if (my_eid < emod) {
            const uint32_t base_w = w_buf[wave * emod + my_eid];
            sorted_ids[base_w + rank_in_run] = static_cast<int32_t>(p_chunk + (key & 31u));
        }
        return;
    }

    const uint32_t per_wave = (((pairs + 7u) >> 3) + 31u) & ~31u;
    const uint32_t p_lo = wave * per_wave;
    const uint32_t p_hi = ((p_lo + per_wave) < pairs) ? (p_lo + per_wave) : pairs;

    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 32u) {
        const uint32_t p = p_base + lane;
        const uint32_t eid = (p < p_hi) ? (rids[p] % emod) : emod;
        const uint32_t key = hix2_moe_bitonic_sort32((eid << 5) | lane, lane);
        uint32_t my_eid, run_start, rank_in_run, run_len;
        bool is_head, is_tail;
        hix2_moe_run_info(key, lane, my_eid, run_start, rank_in_run, run_len, is_head, is_tail);
        if (is_tail && my_eid < emod) {
            w_buf[wave * emod + my_eid] += run_len;
        }
    }
    __syncthreads();

    hix2_moe_1cta_scan(tid, wave, lane, emod, bm, w_buf, s_wave_e, s_wave_t, cta_info, num_ctas_ptr);

    for (uint32_t p_base = p_lo; p_base < p_hi; p_base += 32u) {
        const uint32_t p = p_base + lane;
        const uint32_t eid = (p < p_hi) ? (rids[p] % emod) : emod;
        const uint32_t key = hix2_moe_bitonic_sort32((eid << 5) | lane, lane);
        uint32_t my_eid, run_start, rank_in_run, run_len;
        bool is_head, is_tail;
        hix2_moe_run_info(key, lane, my_eid, run_start, rank_in_run, run_len, is_head, is_tail);
        uint32_t head_base = 0u;
        if (is_head && my_eid < emod) {
            head_base = w_buf[wave * emod + my_eid];
        }
        const uint32_t base_w = static_cast<uint32_t>(
            __builtin_amdgcn_ds_bpermute(static_cast<int>(run_start << 2), static_cast<int>(head_base)));
        if (is_tail && my_eid < emod) {
            w_buf[wave * emod + my_eid] = base_w + run_len;
        }
        if (my_eid < emod) {
            sorted_ids[base_w + rank_in_run] = static_cast<int32_t>(p_base + (key & 31u));
        }
    }
}
