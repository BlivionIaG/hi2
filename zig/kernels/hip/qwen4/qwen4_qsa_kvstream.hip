#include "hix2_abi.h"
#include "hix2_common.h"
#include "hix2_qsa_kvstream.h"

extern "C" __global__ __launch_bounds__(1024)
void hix2_qwen4_qsa_kv_resolve_meta(Hix2Qwen4QsaKvResolveArgs args) {
    if (blockIdx.x != 0u) return;
    if (args.items_va == 0ull || args.res_va == 0ull || args.slot_block_va == 0ull ||
        args.slot_state_va == 0ull || args.ctl_va == 0ull ||
        args.miss_block_va == 0ull || args.miss_slot_va == 0ull) return;

    __shared__ Hix2QsaKvResolveSmem<1024, 4096> sm;
    const Hix2Qwen4QsaKvResolveItem dummy_item = {};
    hix2_qsa_kv_resolve_items_core<1024, 4096, false>(
        reinterpret_cast<G_CPTR(Hix2Qwen4QsaKvResolveItem)>(args.items_va),
        args.n_items,
        dummy_item,
        reinterpret_cast<G_PTR(int32_t)>(args.res_va),
        reinterpret_cast<G_PTR(int32_t)>(args.slot_block_va),
        reinterpret_cast<G_PTR(int32_t)>(args.slot_state_va),
        reinterpret_cast<G_PTR(int32_t)>(args.ctl_va),
        reinterpret_cast<G_PTR(int32_t)>(args.miss_block_va),
        reinterpret_cast<G_PTR(int32_t)>(args.miss_slot_va),
        args.n_blocks,
        args.n_slots,
        args.compress_ratio,
        args.block_size,
        args.max_sel_blocks,
        sm);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_kv_copy_misses(Hix2Qwen4QsaKvCopyMissesArgs args) {
    if (args.ctl_va == 0ull || args.miss_block_va == 0ull || args.miss_slot_va == 0ull ||
        args.host_mirror_va == 0ull || args.vram_ring_va == 0ull || (args.block_bytes & 15u) != 0u) return;

    hix2_qsa_kv_copy_misses_grid<256>(
        static_cast<uint32_t>(blockIdx.x),
        static_cast<uint32_t>(gridDim.x),
        static_cast<uint32_t>(threadIdx.x),
        args.ctl_va,
        args.miss_block_va,
        args.miss_slot_va,
        args.host_mirror_va,
        args.vram_ring_va,
        args.block_bytes,
        args.n_blocks,
        args.n_slots);
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_kv_stage_copy(Hix2Qwen4QsaKvStageCopyArgs args) {
    if (args.num_active == 0u || args.host_mirror_va == 0ull ||
        args.vram_stage_va == 0ull || args.active_blocks_va == 0ull ||
        (args.block_bytes & 15u) != 0u) return;

    G_CPTR(hix2_kv_v16) host16 = reinterpret_cast<G_CPTR(hix2_kv_v16)>(args.host_mirror_va);
    G_PTR(hix2_kv_v16) stage16 = reinterpret_cast<G_PTR(hix2_kv_v16)>(args.vram_stage_va);
    G_CPTR(uint32_t) active = reinterpret_cast<G_CPTR(uint32_t)>(args.active_blocks_va);

    const uint32_t v16_per_blk = args.block_bytes >> 4;
    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    constexpr uint32_t stride4 = 256u * 4u;

    for (uint32_t idx = static_cast<uint32_t>(blockIdx.x); idx < args.num_active; idx += static_cast<uint32_t>(gridDim.x)) {
        const uint32_t src_b = active[idx];
        G_CPTR(hix2_kv_v16) src = host16 + static_cast<uint64_t>(src_b) * v16_per_blk;
        G_PTR(hix2_kv_v16) dst = stage16 + static_cast<uint64_t>(idx) * v16_per_blk;

        uint32_t i = tid;
        for (; i + 768u < v16_per_blk; i += stride4) {
            const hix2_kv_v16 a0 = src[i];
            const hix2_kv_v16 a1 = src[i + 256u];
            const hix2_kv_v16 a2 = src[i + 512u];
            const hix2_kv_v16 a3 = src[i + 768u];
            dst[i] = a0;
            dst[i + 256u] = a1;
            dst[i + 512u] = a2;
            dst[i + 768u] = a3;
        }
        for (; i < v16_per_blk; i += 256u) {
            dst[i] = src[i];
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void hix2_qwen4_qsa_kv_reset_ring(Hix2Qwen4QsaKvResetRingArgs args) {
    const uint32_t gid = static_cast<uint32_t>(blockIdx.x) * 256u + static_cast<uint32_t>(threadIdx.x);
    const uint32_t g_stride = static_cast<uint32_t>(gridDim.x) * 256u;

    if (args.res_va != 0ull) {
        G_PTR(int32_t) res = reinterpret_cast<G_PTR(int32_t)>(args.res_va);
        for (uint32_t i = gid; i < args.n_blocks; i += g_stride) {
            res[i] = -1;
        }
    }
    if (args.slot_block_va != 0ull) {
        G_PTR(int32_t) sb = reinterpret_cast<G_PTR(int32_t)>(args.slot_block_va);
        for (uint32_t i = gid; i < args.n_slots; i += g_stride) {
            sb[i] = -1;
        }
    }
    if (args.slot_state_va != 0ull) {
        G_PTR(int32_t) ss = reinterpret_cast<G_PTR(int32_t)>(args.slot_state_va);
        const uint32_t n2 = args.n_slots * 2u;
        for (uint32_t i = gid; i < n2; i += g_stride) {
            ss[i] = 0;
        }
    }
    if (gid == 0u && args.ctl_va != 0ull) {
        G_PTR(int32_t) ctl = reinterpret_cast<G_PTR(int32_t)>(args.ctl_va);
        ctl[1] = 0;
        ctl[2] = 0;
        ctl[3] = 0;
    }
}
