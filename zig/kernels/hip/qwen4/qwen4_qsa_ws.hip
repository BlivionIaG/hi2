#include "hix2_abi.h"
#include "hix2_common.h"

namespace {

__device__ __forceinline__ uint32_t f32_bits_to_nonneg_u32(uint32_t bits) {
    // Map negative values (including -0.0f) and NaNs to 0u; finite non-negative
    // IEEE-754 float bit patterns preserve exact numeric ordering as u32.
    if ((bits & 0x80000000u) != 0u || (bits & 0x7FFFFFFFu) > 0x7F800000u) return 0u;
    return bits;
}

} // namespace

// Training-free Prefill Tail Top-k Union Warm-Up:
// Computes per-logical-block max across the last <= 512 prefill tokens'
// compressed indexer scores, then selects top-`budget_blocks` unique logical
// block IDs deterministically via 4-pass MSB-first 8-bit radix selection.
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_tail_union_warmup(Hix2Qwen4QsaTailWarmupArgs args) {
    if (blockIdx.x != 0u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    G_PTR(uint32_t) out_warm = reinterpret_cast<G_PTR(uint32_t)>(args.out_warm_blocks_va);
    G_PTR(uint32_t) out_cnt = reinterpret_cast<G_PTR(uint32_t)>(args.out_warm_count_va);

    if (args.num_tail_tokens == 0u || args.num_comp_blocks == 0u || args.budget_blocks == 0u ||
        out_warm == nullptr || out_cnt == nullptr) {
        if (tid == 0u && out_cnt != nullptr) *out_cnt = 0u;
        return;
    }

    const uint32_t cpl = (args.comp_per_logical == 0u) ? 1u : args.comp_per_logical;
    const uint32_t n_logical = (args.num_comp_blocks + cpl - 1u) / cpl;
    const uint32_t budget = args.budget_blocks;

    if (n_logical <= budget) {
        for (uint32_t b = tid; b < n_logical; b += 256u) {
            out_warm[b] = b;
        }
        if (tid == 0u) *out_cnt = n_logical;
        return;
    }

    if (args.scores_va == 0ull || args.max_scores_scratch_va == 0ull) {
        if (tid == 0u) *out_cnt = 0u;
        return;
    }

    const uint32_t t_end = args.num_tail_tokens;
    const uint32_t t_start = (t_end > 512u) ? (t_end - 512u) : 0u;
    const uint32_t stride = (args.score_stride >= args.num_comp_blocks) ? args.score_stride : args.num_comp_blocks;

    G_CPTR(uint32_t) scores = reinterpret_cast<G_CPTR(uint32_t)>(args.scores_va);
    G_PTR(uint32_t) max_scores = reinterpret_cast<G_PTR(uint32_t)>(args.max_scores_scratch_va);

    for (uint32_t lb = tid; lb < n_logical; lb += 256u) {
        const uint32_t cb_begin = lb * cpl;
        const uint32_t cb_end_raw = cb_begin + cpl;
        const uint32_t cb_end = (cb_end_raw < args.num_comp_blocks) ? cb_end_raw : args.num_comp_blocks;
        uint32_t mx = 0u;
        for (uint32_t t = t_start; t < t_end; ++t) {
            G_CPTR(uint32_t) row = scores + static_cast<uint64_t>(t) * stride;
            for (uint32_t cb = cb_begin; cb < cb_end; ++cb) {
                const uint32_t s = f32_bits_to_nonneg_u32(row[cb]);
                if (s > mx) mx = s;
            }
        }
        max_scores[lb] = mx;
    }
    __syncthreads();

    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_prefix_ok;
    __shared__ uint32_t s_thresh;
    __shared__ uint32_t s_gt_count;

    hix2_radix_topk_compact_u32_256(
        max_scores, n_logical, budget, tid, out_warm, out_cnt,
        s_hist, &s_prefix_ok, &s_thresh, &s_gt_count);
}

// GPU Miss Planner:
// Scans `sel_blocks[0..*sel_count_va]` against the device residency table,
// assigns pre-allocated target VRAM slots `free_vram_slots[miss_idx]` via
// `atomicAdd(miss_count_va, 1)`, updates residency + `out_planned_vram_slots`,
// and emits compact 32-byte `Hix2BlitDesc` entries for `hix2_blit_batch`.
extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_miss_plan(Hix2Qwen4QsaMissPlanArgs args) {
    if (blockIdx.x != 0u) return;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);

    if (args.miss_count_va == 0ull || args.ram_to_vram_slot_va == 0ull || args.sel_blocks_va == 0ull) {
        return;
    }

    __shared__ uint32_t s_base_miss;
    __shared__ uint32_t s_chunk_miss;

    G_PTR(uint32_t) miss_count_ptr = reinterpret_cast<G_PTR(uint32_t)>(args.miss_count_va);
    if (tid == 0u) {
        const uint32_t cur = (args.reset_miss_count != 0u) ? 0u : *miss_count_ptr;
        if (args.reset_miss_count != 0u) *miss_count_ptr = 0u;
        s_base_miss = cur;
    }
    __syncthreads();

    uint32_t sel_cnt = args.max_sel_blocks;
    if (args.sel_count_va != 0ull) {
        const uint32_t raw_cnt = *reinterpret_cast<G_CPTR(uint32_t)>(args.sel_count_va);
        if (raw_cnt < sel_cnt) sel_cnt = raw_cnt;
    }
    if (sel_cnt == 0u) return;

    const uint32_t cpl = (args.comp_per_logical == 0u) ? 1u : args.comp_per_logical;
    G_CPTR(uint32_t) sel_blocks = reinterpret_cast<G_CPTR(uint32_t)>(args.sel_blocks_va);
    G_PTR(int32_t) ram_to_vram = reinterpret_cast<G_PTR(int32_t)>(args.ram_to_vram_slot_va);
    G_CPTR(uint32_t) free_slots = reinterpret_cast<G_CPTR(uint32_t)>(args.free_vram_slots_va);
    G_PTR(uint32_t) out_planned = reinterpret_cast<G_PTR(uint32_t)>(args.out_planned_vram_slots_va);
    G_PTR(Hix2BlitDesc) out_descs = reinterpret_cast<G_PTR(Hix2BlitDesc)>(args.out_blit_descs_va);

    constexpr uint32_t CHUNK = 1024u;
    constexpr uint32_t HT_SIZE = 2048u;
    constexpr uint32_t SLOT_NONE = 0xFFFFFFFFu;
    __shared__ uint32_t s_lb[CHUNK];
    __shared__ int32_t s_res[CHUNK];
    __shared__ uint32_t s_first_idx[CHUNK];
    __shared__ uint32_t s_alloc_slot[CHUNK];
    __shared__ uint32_t s_ht_key[HT_SIZE];
    __shared__ uint32_t s_ht_val[HT_SIZE];

    for (uint32_t base = 0u; base < sel_cnt; base += CHUNK) {
        const uint32_t rem = sel_cnt - base;
        const uint32_t n = (rem < CHUNK) ? rem : CHUNK;

        for (uint32_t k = tid; k < HT_SIZE; k += 256u) {
            s_ht_key[k] = SLOT_NONE;
            s_ht_val[k] = SLOT_NONE;
        }
        if (tid == 0u) s_chunk_miss = 0u;

        for (uint32_t i = tid; i < n; i += 256u) {
            const uint32_t raw_b = sel_blocks[base + i];
            const uint32_t lb = (cpl > 1u) ? (raw_b / cpl) : raw_b;
            s_lb[i] = lb;
            if (lb < args.max_blocks_per_seq) {
                s_res[i] = ram_to_vram[static_cast<uint64_t>(args.ram_base_slot) + lb];
            } else {
                s_res[i] = -2;
            }
            s_alloc_slot[i] = SLOT_NONE;
            s_first_idx[i] = i;
        }
        __syncthreads();

        for (uint32_t i = tid; i < n; i += 256u) {
            if (s_res[i] == -1) {
                const uint32_t lb = s_lb[i];
                uint32_t slot = (lb * 2654435761u) & (HT_SIZE - 1u);
                while (true) {
                    const uint32_t old = atomicCAS(&s_ht_key[slot], SLOT_NONE, lb);
                    if (old == SLOT_NONE || old == lb) {
                        atomicMin(&s_ht_val[slot], i);
                        break;
                    }
                    slot = (slot + 1u) & (HT_SIZE - 1u);
                }
            }
        }
        __syncthreads();

        for (uint32_t i = tid; i < n; i += 256u) {
            if (s_res[i] == -1) {
                const uint32_t lb = s_lb[i];
                uint32_t slot = (lb * 2654435761u) & (HT_SIZE - 1u);
                while (s_ht_key[slot] != lb) {
                    slot = (slot + 1u) & (HT_SIZE - 1u);
                }
                s_first_idx[i] = s_ht_val[slot];
            }
        }
        __syncthreads();

        for (uint32_t i = tid; i < n; i += 256u) {
            if (s_res[i] == -1 && s_first_idx[i] == i) {
                const uint32_t local_miss = atomicAdd(&s_chunk_miss, 1u);
                const uint32_t miss_idx = s_base_miss + local_miss;
                if (miss_idx < args.max_free_slots && free_slots != nullptr) {
                    const uint32_t dst_slot = free_slots[miss_idx];
                    const uint32_t lb = s_lb[i];
                    const uint64_t ram_slot = static_cast<uint64_t>(args.ram_base_slot) + lb;
                    ram_to_vram[ram_slot] = static_cast<int32_t>(dst_slot);
                    s_alloc_slot[i] = dst_slot;
                    if (out_descs != nullptr) {
                        out_descs[miss_idx].dst_va = args.vram_pool_va + static_cast<uint64_t>(dst_slot) * args.block_bytes;
                        out_descs[miss_idx].src_va = args.ram_pool_va + ram_slot * args.block_bytes;
                        out_descs[miss_idx].nbytes = args.block_bytes;
                        out_descs[miss_idx].flags = 0ull;
                    }
                }
            }
        }
        __syncthreads();

        if (out_planned != nullptr) {
            for (uint32_t i = tid; i < n; i += 256u) {
                const int32_t r = s_res[i];
                if (r >= 0) {
                    out_planned[base + i] = static_cast<uint32_t>(r);
                } else if (r == -1) {
                    out_planned[base + i] = s_alloc_slot[s_first_idx[i]];
                } else {
                    out_planned[base + i] = SLOT_NONE;
                }
            }
        }
        if (tid == 0u) {
            s_base_miss += s_chunk_miss;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        *miss_count_ptr = (s_base_miss > args.max_free_slots) ? args.max_free_slots : s_base_miss;
    }
}
