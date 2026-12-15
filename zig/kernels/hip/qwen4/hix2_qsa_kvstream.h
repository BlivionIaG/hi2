#pragma once

#include "hix2_abi.h"
#include "hix2_common.h"

namespace {

typedef unsigned int hix2_kv_v16 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ int hix2_kv_heat_up(int h) {
    return (h < 0) ? 1 : ((h < 3) ? (h + 1) : 3);
}

__device__ __forceinline__ int hix2_kv_heat_down(int h) {
    return (h > 0) ? (h >> 1) : 0;
}

template <int kThreads, int kClaimCap>
struct alignas(16) Hix2QsaKvResolveSmem {
    static_assert((kThreads % 32) == 0 && kThreads <= 1024, "kThreads must be Wave32 multiple <= 1024");
    int s_epoch;
    int s_lookups;
    int s_distinct;
    int s_placed;
    int s_overflow;
    int s_claims;
    int s_hits;
    int s_hand;
    int s_free;
    int s_wc;
    int s_rem_k;
    int s_found_in_win;
    int s_warp[kThreads / 32];
    int s_gather[kThreads];
    int s_list[kClaimCap];
};

// Exclusive prefix sum across kThreads (Wave32).
template <int kThreads>
__device__ __forceinline__ int hix2_kv_prefix_sum_exc(
    int v,
    int* s_warp,
    int tid) {
    constexpr int kWaves = kThreads / 32;
    int lane = tid & 31;
    asm volatile("" : "+v"(lane));
    const int wave = tid >> 5;
    int x = v;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up(x, off, 32);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[wave] = x;
    __syncthreads();
    if (wave == 0) {
        const int lane_val = (lane < kWaves) ? s_warp[lane] : 0;
        int wt = lane_val;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up(wt, off, 32);
            if (lane >= off) wt += y;
        }
        if (lane < kWaves) s_warp[lane] = wt - lane_val;
    }
    __syncthreads();
    return s_warp[wave] + x - v;
}

template <int kThreads, typename PtrT>
__device__ __forceinline__ void hix2_kv_sort_claims(PtrT list, int n, int tid) {
    if (n <= 1) return;
    int n2 = 1;
    while (n2 < n) n2 <<= 1;
    for (int i = n + tid; i < n2; i += kThreads) list[i] = 0x7FFFFFFF;
    __syncthreads();
    for (int k = 2; k <= n2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n2; i += kThreads) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const int a = list[i];
                    const int b = list[ixj];
                    const bool up = ((i & k) == 0);
                    if (up ? (a > b) : (a < b)) {
                        list[i] = b;
                        list[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void hix2_kv_probe_and_claim(
    int32_t b,
    int blocks,
    int slots,
    int epoch,
    int cap,
    G_PTR(int32_t) res,
    G_PTR(int32_t) slot_state,
    int* s_claims,
    int* s_list,
    int& lookups,
    int& hits) {
    if (b < 0 || b >= blocks) return;
    ++lookups;
    const int s = __hip_atomic_load(&res[b], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    if (s >= 0 && s < slots) {
        const int prev = __hip_atomic_exchange(
            &slot_state[static_cast<size_t>(s) * 2u],
            epoch,
            __ATOMIC_RELAXED,
            __HIP_MEMORY_SCOPE_AGENT);
        if (prev != epoch) {
            G_PTR(int32_t) h_ptr = &slot_state[static_cast<size_t>(s) * 2u + 1u];
            const int old_h = __hip_atomic_load(h_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(h_ptr, hix2_kv_heat_up(old_h), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            ++hits;
        }
    } else if (s == -1) {
        int32_t expected = -1;
        if (__hip_atomic_compare_exchange_strong(
                &res[b],
                &expected,
                -2,
                __ATOMIC_RELAXED,
                __ATOMIC_RELAXED,
                __HIP_MEMORY_SCOPE_AGENT)) {
            const int k = atomicAdd(s_claims, 1);
            if (k < cap) s_list[k] = b;
        }
    }
}

// Deterministic Radiance / vllm-rdna 7-step CLOCK resolve.
// Contract matches serial CLOCK reference bit-for-bit across Pass A (identity),
// Pass B (parallel free scan), Pass C (parallel CLOCK sweep halving heat).
template <int kThreads, int kClaimCap, bool SingleItem = false, bool SingleToken = false>
__device__ __forceinline__ void hix2_qsa_kv_resolve_items_core(
    G_CPTR(Hix2Qwen4QsaKvResolveItem) items,
    uint32_t n_items,
    Hix2Qwen4QsaKvResolveItem single_item,
    G_PTR(int32_t) res,
    G_PTR(int32_t) slot_block,
    G_PTR(int32_t) slot_state,
    G_PTR(int32_t) ctl,
    G_PTR(int32_t) miss_block,
    G_PTR(int32_t) miss_slot,
    uint32_t n_blocks,
    uint32_t n_slots,
    uint32_t compress_ratio,
    uint32_t block_size,
    uint32_t max_sel_blocks,
    Hix2QsaKvResolveSmem<kThreads, kClaimCap>& sm) {
    const int tid = static_cast<int>(threadIdx.x);
    const int blocks = static_cast<int>(n_blocks);
    const int slots = static_cast<int>(n_slots);
    const uint32_t R = (compress_ratio > 0u) ? compress_ratio : 1u;
    const uint32_t bs = (block_size > 0u) ? block_size : 16u;
    const bool r_pow2 = ((R & (R - 1u)) == 0u);
    const uint32_t r_shift = r_pow2 ? static_cast<uint32_t>(__builtin_ctz(R)) : 0u;
    const bool bs_pow2 = ((bs & (bs - 1u)) == 0u);
    const uint32_t bs_shift = bs_pow2 ? static_cast<uint32_t>(__builtin_ctz(bs)) : 0u;

    if (blocks <= 0 || slots <= 0 || n_items == 0u) {
        if (tid == 0) ctl[2] = 0;
        return;
    }

    if (tid == 0) {
        const int ep = ctl[0] + 1;
        const int h = ctl[1];
        sm.s_epoch = ep;
        sm.s_hand = (h >= 0 && h < slots) ? h : 0;
        sm.s_lookups = 0;
        sm.s_claims = 0;
        sm.s_hits = 0;
        sm.s_distinct = 0;
        sm.s_placed = 0;
        sm.s_overflow = 0;
        sm.s_free = 0;
        ctl[2] = 0;
    }
    __syncthreads();
    const int epoch = sm.s_epoch;

    int lookups = 0;
    int hits = 0;
    const uint32_t item_count = SingleItem ? 1u : n_items;
    for (uint32_t bi = 0u; bi < item_count; ++bi) {
        Hix2Qwen4QsaKvResolveItem it;
        if constexpr (SingleItem) {
            it = single_item;
        } else {
            it = items[bi];
        }
        if (it.m_tokens == 0u || it.block_table_va == 0ull) continue;
        G_CPTR(uint32_t) blk_tbl = reinterpret_cast<G_CPTR(uint32_t)>(it.block_table_va);
        if (it.use_sparse != 0u && it.sel_blocks_va != 0ull && it.sel_counts_va != 0ull) {
            G_CPTR(uint32_t) sb_base = reinterpret_cast<G_CPTR(uint32_t)>(it.sel_blocks_va);
            G_CPTR(uint32_t) sc_ptr = reinterpret_cast<G_CPTR(uint32_t)>(it.sel_counts_va);
            if constexpr (SingleToken) {
                constexpr uint32_t t = 0u;
                uint32_t n_sel = sc_ptr[t];
                if (n_sel > max_sel_blocks) n_sel = max_sel_blocks;
                G_CPTR(uint32_t) sb = sb_base;
                for (uint32_t idx = static_cast<uint32_t>(tid); idx < n_sel; idx += static_cast<uint32_t>(kThreads)) {
                    const uint32_t cb = sb[idx];
                    const uint32_t lb = bs_pow2 ? ((cb * R) >> bs_shift) : ((cb * R) / bs);
                    if (idx > 0u) {
                        const uint32_t prev_cb = sb[idx - 1u];
                        const uint32_t prev_lb = bs_pow2 ? ((prev_cb * R) >> bs_shift) : ((prev_cb * R) / bs);
                        if (lb == prev_lb) continue;
                    }
                    const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                    hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                }
                const uint32_t p = it.pos_start;
                const uint32_t seq_t = p + 1u;
                const uint32_t tail_start = (r_pow2 ? (seq_t >> r_shift) : (seq_t / R)) * R;
                if (tail_start < seq_t) {
                    const uint32_t tlb0 = bs_pow2 ? (tail_start >> bs_shift) : (tail_start / bs);
                    const uint32_t tlb1 = bs_pow2 ? ((seq_t - 1u) >> bs_shift) : ((seq_t - 1u) / bs);
                    for (uint32_t lb = tlb0 + static_cast<uint32_t>(tid); lb <= tlb1; lb += static_cast<uint32_t>(kThreads)) {
                        const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                        hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                    }
                }
            } else {
                for (uint32_t t = 0u; t < it.m_tokens; ++t) {
                    uint32_t n_sel = sc_ptr[t];
                    if (n_sel > max_sel_blocks) n_sel = max_sel_blocks;
                    G_CPTR(uint32_t) sb = sb_base + static_cast<uint64_t>(t) * max_sel_blocks;
                    for (uint32_t idx = static_cast<uint32_t>(tid); idx < n_sel; idx += static_cast<uint32_t>(kThreads)) {
                        const uint32_t cb = sb[idx];
                        const uint32_t lb = bs_pow2 ? ((cb * R) >> bs_shift) : ((cb * R) / bs);
                        if (idx > 0u) {
                            const uint32_t prev_cb = sb[idx - 1u];
                            const uint32_t prev_lb = bs_pow2 ? ((prev_cb * R) >> bs_shift) : ((prev_cb * R) / bs);
                            if (lb == prev_lb) continue;
                        }
                        const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                        hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                    }
                    const uint32_t p = it.pos_start + t;
                    const uint32_t seq_t = p + 1u;
                    const uint32_t tail_start = (r_pow2 ? (seq_t >> r_shift) : (seq_t / R)) * R;
                    if (tail_start < seq_t) {
                        const uint32_t tlb0 = bs_pow2 ? (tail_start >> bs_shift) : (tail_start / bs);
                        const uint32_t tlb1 = bs_pow2 ? ((seq_t - 1u) >> bs_shift) : ((seq_t - 1u) / bs);
                        for (uint32_t lb = tlb0 + static_cast<uint32_t>(tid); lb <= tlb1; lb += static_cast<uint32_t>(kThreads)) {
                            const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                            hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
                        }
                    }
                }
            }
        } else {
            const uint32_t max_pos = it.pos_start + it.m_tokens;
            const uint32_t n_lb = bs_pow2 ? ((max_pos + bs - 1u) >> bs_shift) : ((max_pos + bs - 1u) / bs);
            for (uint32_t lb = static_cast<uint32_t>(tid); lb < n_lb; lb += static_cast<uint32_t>(kThreads)) {
                const int32_t b = static_cast<int32_t>(blk_tbl[lb]);
                hix2_kv_probe_and_claim(b, blocks, slots, epoch, kClaimCap, res, slot_state, &sm.s_claims, sm.s_list, lookups, hits);
            }
        }
    }

    const int tot_hits_exc = hix2_kv_prefix_sum_exc<kThreads>(hits, sm.s_warp, tid);
    const int tot_lookups_exc = hix2_kv_prefix_sum_exc<kThreads>(lookups, sm.s_warp, tid);
    if (tid == kThreads - 1) {
        sm.s_hits = tot_hits_exc + hits;
        sm.s_lookups = tot_lookups_exc + lookups;
        sm.s_distinct = sm.s_claims;
    }
    __syncthreads();

    const int claims = sm.s_distinct;
    const int want = (claims < slots) ? claims : slots;
    if (tid == 0) {
        ctl[0] = epoch;
        ctl[4] = ctl[4] + sm.s_lookups;
        ctl[5] = ctl[5] + sm.s_hits;
        ctl[6] = ctl[6] + claims;
        const int u_sz = sm.s_hits + claims;
        if (u_sz > ctl[7]) ctl[7] = u_sz;
    }

    if (claims == 0) {
        return;
    }

    // ---- Step 3: Sort distinct claims ascending ----
    if (claims <= kClaimCap) {
        hix2_kv_sort_claims<kThreads>(sm.s_list, claims, tid);
        for (int i = tid; i < want; i += kThreads) {
            miss_block[i] = sm.s_list[i];
        }
        if (claims > want) {
            for (int i = want + tid; i < claims; i += kThreads) {
                const int b = sm.s_list[i];
                if (b >= 0 && b < blocks && res[b] == -2) res[b] = -1;
            }
            if (tid == 0) sm.s_overflow = 1;
            __syncthreads();
        }
    } else if (!SingleToken && claims <= slots) {
        // Claims fit in miss_block[next_pow2(slots)], gather claimed -2 -> miss_block
        if (tid == 0) sm.s_wc = 0;
        __syncthreads();
        for (int b = tid; b < blocks; b += kThreads) {
            if (res[b] == -2) {
                const int k = atomicAdd(&sm.s_wc, 1);
                if (k < want) miss_block[k] = b;
            }
        }
        __syncthreads();
        hix2_kv_sort_claims<kThreads>(miss_block, want, tid);
    } else {
        // Guaranteed overflow: take smallest `want = slots` claims in ascending block order.
        if (tid == 0) {
            int k = 0;
            for (int b = 0; b < blocks; ++b) {
                if (res[b] == -2) {
                    if (k < slots) {
                        miss_block[k++] = b;
                    } else {
                        res[b] = -1;
                    }
                }
            }
            sm.s_overflow = 1;
        }
        __syncthreads();
    }
    __syncthreads();

    // ---- Step 4 & 5: Free-slot count, Pass A (identity), Pass B (free), Pass C (CLOCK) ----
    int nf = 0;
    for (int s = tid; s < slots; s += kThreads) {
        if (slot_block[s] < 0 && slot_state[static_cast<size_t>(s) * 2u] != epoch) ++nf;
    }
    const int nf_pref = hix2_kv_prefix_sum_exc<kThreads>(nf, sm.s_warp, tid);
    if (tid == kThreads - 1) sm.s_free = nf_pref + nf;
    for (int k = tid; k < want; k += kThreads) miss_slot[k] = -1;
    __syncthreads();

    int start_k = 0;
    if (sm.s_free > 0 && miss_block[0] < slots) {
        if (tid == 0) {
            int hand = sm.s_hand;
            int free_left = sm.s_free;
            int placed = 0;
            int k = 0;
            for (; k < want && miss_block[k] < slots; ++k) {
                const int b = miss_block[k];
                int victim = -1;
                if (slot_state[static_cast<size_t>(b) * 2u] != epoch &&
                    (slot_block[b] < 0 || slot_block[b] == b)) {
                    victim = b;
                }
                if (victim < 0 && free_left > 0) {
                    int h = hand;
                    for (int sc = 0; sc < slots; ++sc) {
                        const int s = h;
                        h = (h + 1 == slots) ? 0 : h + 1;
                        if (slot_state[static_cast<size_t>(s) * 2u] == epoch) continue;
                        if (slot_block[s] >= 0) continue;
                        victim = s;
                        hand = h;
                        break;
                    }
                    if (victim < 0) free_left = 0;
                }
                if (victim < 0) {
                    for (long long sc = 0; sc < 3LL * slots; ++sc) {
                        const int s = hand;
                        hand = (hand + 1 == slots) ? 0 : hand + 1;
                        if (slot_state[static_cast<size_t>(s) * 2u] == epoch) continue;
                        const int old = slot_block[s];
                        if (old >= 0 && old < blocks && slot_state[static_cast<size_t>(s) * 2u + 1u] > 0) {
                            slot_state[static_cast<size_t>(s) * 2u + 1u] =
                                hix2_kv_heat_down(slot_state[static_cast<size_t>(s) * 2u + 1u]);
                            continue;
                        }
                        victim = s;
                        break;
                    }
                }
                if (victim < 0) {
                    sm.s_overflow = 1;
                    break;
                }
                const int s = victim;
                const int old = slot_block[s];
                if (old < 0 && free_left > 0) --free_left;
                if (old >= 0 && old < blocks) res[old] = -1;
                slot_block[s] = b;
                slot_state[static_cast<size_t>(s) * 2u] = epoch;
                slot_state[static_cast<size_t>(s) * 2u + 1u] =
                    hix2_kv_heat_up(slot_state[static_cast<size_t>(s) * 2u + 1u]);
                res[b] = s;
                miss_slot[k] = s;
                ++placed;
            }
            sm.s_hand = hand;
            sm.s_free = free_left;
            sm.s_placed = placed;
            sm.s_rem_k = k;
        }
        __syncthreads();
        start_k = sm.s_rem_k;
    }

    if (start_k < want && !(sm.s_overflow && sm.s_placed < start_k)) {
        int k_cursor = start_k;
        int hand = sm.s_hand;
        int free_left = sm.s_free;
        bool stop_overflow = false;

        while (k_cursor < want && !stop_overflow) {
            const int batch_end = (k_cursor + kThreads < want) ? (k_cursor + kThreads) : want;
            const int my_k = k_cursor + tid;
            const int need_flag = (my_k < batch_end && miss_slot[my_k] < 0) ? 1 : 0;
            const int pos = hix2_kv_prefix_sum_exc<kThreads>(need_flag, sm.s_warp, tid);
            if (need_flag) sm.s_gather[pos] = my_k;
            if (tid == kThreads - 1) sm.s_rem_k = pos + need_flag;
            __syncthreads();
            const int need = sm.s_rem_k;
            k_cursor = batch_end;
            if (need == 0) continue;

            int assigned = 0;
            int free_scanned = 0;
            while (assigned < need && free_left > 0 && free_scanned < slots) {
                int win = slots - free_scanned;
                if (win > kThreads) win = kThreads;
                const int s = (hand + tid) % slots;
                const int ok = (tid < win && slot_state[static_cast<size_t>(s) * 2u] != epoch && slot_block[s] < 0) ? 1 : 0;
                const int vpos = hix2_kv_prefix_sum_exc<kThreads>(ok, sm.s_warp, tid);
                const int take = need - assigned;
                if (ok && vpos < take) {
                    const int k_idx = sm.s_gather[assigned + vpos];
                    const int b = miss_block[k_idx];
                    slot_block[s] = b;
                    slot_state[static_cast<size_t>(s) * 2u] = epoch;
                    slot_state[static_cast<size_t>(s) * 2u + 1u] =
                        hix2_kv_heat_up(slot_state[static_cast<size_t>(s) * 2u + 1u]);
                    res[b] = s;
                    miss_slot[k_idx] = s;
                }
                if (tid == kThreads - 1) {
                    const int total_ok = vpos + ok;
                    sm.s_wc = (total_ok < take) ? total_ok : take;
                    if (sm.s_wc == 0) sm.s_found_in_win = win;
                }
                __syncthreads();
                const int got = sm.s_wc;
                if (got > 0 && ok && vpos == got - 1) sm.s_found_in_win = tid + 1;
                __syncthreads();
                const int adv = sm.s_found_in_win;
                hand = (hand + adv) % slots;
                free_scanned += (got < take ? win : adv);
                assigned += got;
                free_left -= got;
                if (free_left < 0) free_left = 0;
            }
            if (free_scanned >= slots) free_left = 0;

            long long no_prog = 0;
            const long long max_clock = 3LL * slots;
            while (assigned < need && no_prog < max_clock) {
                const long long rem_scan = max_clock - no_prog;
                int win = (rem_scan < static_cast<long long>(kThreads)) ? static_cast<int>(rem_scan) : kThreads;
                if (win > slots) win = slots;
                const int s = (hand + tid) % slots;
                const bool active = (tid < win);
                const bool stamped = active ? (slot_state[static_cast<size_t>(s) * 2u] == epoch) : true;
                const int old = active ? slot_block[s] : -1;
                const int heat = active ? slot_state[static_cast<size_t>(s) * 2u + 1u] : 0;
                const bool is_victim = active && !stamped && !(old >= 0 && old < blocks && heat > 0);
                const int vpos = hix2_kv_prefix_sum_exc<kThreads>(is_victim ? 1 : 0, sm.s_warp, tid);
                const int take = need - assigned;

                if (tid == kThreads - 1) {
                    const int total_v = vpos + (is_victim ? 1 : 0);
                    sm.s_wc = (total_v < take) ? total_v : take;
                    if (sm.s_wc == 0) sm.s_found_in_win = win;
                }
                __syncthreads();
                const int got = sm.s_wc;
                if (got > 0 && is_victim && vpos == got - 1) sm.s_found_in_win = tid + 1;
                __syncthreads();
                const int adv = sm.s_found_in_win;

                if (tid < adv) {
                    if (is_victim && vpos < take) {
                        const int k_idx = sm.s_gather[assigned + vpos];
                        const int b = miss_block[k_idx];
                        if (old >= 0 && old < blocks) res[old] = -1;
                        slot_block[s] = b;
                        slot_state[static_cast<size_t>(s) * 2u] = epoch;
                        slot_state[static_cast<size_t>(s) * 2u + 1u] = hix2_kv_heat_up(heat);
                        res[b] = s;
                        miss_slot[k_idx] = s;
                    } else if (!stamped && old >= 0 && old < blocks && heat > 0) {
                        slot_state[static_cast<size_t>(s) * 2u + 1u] = hix2_kv_heat_down(heat);
                    }
                }
                __syncthreads();
                hand = (hand + adv) % slots;
                if (got > 0) {
                    no_prog = 0;
                } else {
                    no_prog += adv;
                }
                assigned += got;
            }
            if (assigned < need) stop_overflow = true;
            if (tid == 0) sm.s_placed += assigned;
            __syncthreads();
        }
        if (tid == 0) {
            sm.s_hand = hand;
            if (stop_overflow) sm.s_overflow = 1;
        }
        __syncthreads();
    }

    if (sm.s_overflow || sm.s_placed < claims) {
        for (int k = sm.s_placed + tid; k < want; k += kThreads) {
            const int b = miss_block[k];
            if (b >= 0 && b < blocks && res[b] == -2) res[b] = -1;
        }
        if (claims > kClaimCap && claims <= slots) {
            for (int b = tid; b < blocks; b += kThreads) {
                if (res[b] == -2) res[b] = -1;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        ctl[1] = sm.s_hand;
        ctl[2] = sm.s_placed;
        if (sm.s_overflow || sm.s_placed < claims) ctl[3] = 1;
        ctl[8] = ctl[8] + sm.s_placed;
    }
    __syncthreads();
}

// 4x-pipelined 16B copy from pinned host mirror block to VRAM slot across CTAs.
template <int kThreads, int kUnroll = 4>
__device__ __forceinline__ void hix2_qsa_kv_copy_misses_grid(
    uint32_t cta_id,
    uint32_t num_ctas,
    uint32_t tid,
    uint64_t ctl_va,
    uint64_t miss_block_va,
    uint64_t miss_slot_va,
    uint64_t host_mirror_va,
    uint64_t vram_ring_va,
    uint32_t block_bytes,
    uint32_t n_blocks,
    uint32_t n_slots) {
    G_CPTR(int32_t) ctl = reinterpret_cast<G_CPTR(int32_t)>(ctl_va);
    const int placed = ctl[2];
    if (placed <= 0) return;

    G_CPTR(int32_t) miss_block = reinterpret_cast<G_CPTR(int32_t)>(miss_block_va);
    G_CPTR(int32_t) miss_slot = reinterpret_cast<G_CPTR(int32_t)>(miss_slot_va);
    G_CPTR(hix2_kv_v16) host16 = reinterpret_cast<G_CPTR(hix2_kv_v16)>(host_mirror_va);
    G_PTR(hix2_kv_v16) ring16 = reinterpret_cast<G_PTR(hix2_kv_v16)>(vram_ring_va);
    const uint32_t v16_per_blk = block_bytes >> 4;
    const uint32_t stride4 = static_cast<uint32_t>(kThreads) * 4u;
    const uint32_t stride2 = static_cast<uint32_t>(kThreads) * 2u;

    for (uint32_t k = cta_id; k < static_cast<uint32_t>(placed); k += num_ctas) {
        const int32_t src_b = miss_block[k];
        const int32_t dst_s = miss_slot[k];
        if (src_b < 0 || static_cast<uint32_t>(src_b) >= n_blocks ||
            dst_s < 0 || static_cast<uint32_t>(dst_s) >= n_slots) continue;

        G_CPTR(hix2_kv_v16) src = host16 + static_cast<uint64_t>(src_b) * v16_per_blk;
        G_PTR(hix2_kv_v16) dst = ring16 + static_cast<uint64_t>(dst_s) * v16_per_blk;

        uint32_t i = tid;
        if constexpr (kUnroll >= 4) {
            for (; i + static_cast<uint32_t>(kThreads) * 3u < v16_per_blk; i += stride4) {
                const hix2_kv_v16 a0 = src[i];
                const hix2_kv_v16 a1 = src[i + kThreads];
                const hix2_kv_v16 a2 = src[i + kThreads * 2u];
                const hix2_kv_v16 a3 = src[i + kThreads * 3u];
                dst[i] = a0;
                dst[i + kThreads] = a1;
                dst[i + kThreads * 2u] = a2;
                dst[i + kThreads * 3u] = a3;
            }
        } else {
            for (; i + static_cast<uint32_t>(kThreads) < v16_per_blk; i += stride2) {
                const hix2_kv_v16 a0 = src[i];
                const hix2_kv_v16 a1 = src[i + kThreads];
                dst[i] = a0;
                dst[i + kThreads] = a1;
            }
        }
        for (; i < v16_per_blk; i += kThreads) {
            dst[i] = src[i];
        }
    }
}

} // namespace
