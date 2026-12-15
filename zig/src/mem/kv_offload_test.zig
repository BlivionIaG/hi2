const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("../hal/hal.zig");
const ArenaMod = @import("arena.zig");
const KvPagerMod = @import("kv_pager.zig");
const RadixMod = @import("radix_tree.zig");
const kv_offload = @import("kv_offload.zig");
const prefill = @import("../model/inkling2/prefill.zig");
const batched_decode = @import("../model/inkling2/batched_decode.zig");
const cb = @import("../model/inkling2/engine.zig");
const decode = @import("../model/inkling2/decode.zig");

const BlitCopyArgs = extern struct {
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
};

fn fillKvPattern(bytes: []u8, layer_idx: usize, blk_idx: usize, tag: u32) void {
    const words: [*]u32 = @ptrCast(@alignCast(bytes.ptr));
    for (0..bytes.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + blk_idx * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        words[i] = x ^ (x >> 13);
    }
}

fn checkKvPattern(bytes: []const u8, layer_idx: usize, blk_idx: usize, tag: u32) bool {
    const words: [*]const u32 = @ptrCast(@alignCast(bytes.ptr));
    for (0..bytes.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + blk_idx * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        if (words[i] != (x ^ (x >> 13))) return false;
    }
    return true;
}

fn runPromptAndCollect(
    allocator: std.mem.Allocator,
    eng: *cb.ContinuousBatchEngine,
    prompt: []const u32,
    max_tokens: u32,
) ![]u32 {
    var out_toks = std.ArrayList(u32).empty;
    errdefer out_toks.deinit(allocator);
    const rid = try eng.enqueue(prompt, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == rid) try out_toks.append(allocator, d.token_id);
        }
    }
    return out_toks.toOwnedSlice(allocator);
}

fn runTwoStaggeredAndCollect(
    allocator: std.mem.Allocator,
    eng: *cb.ContinuousBatchEngine,
    prompt0: []const u32,
    prompt1: []const u32,
    max_tokens: u32,
    pre_steps: usize,
) !struct { tok0: []u32, tok1: []u32 } {
    var out0 = std.ArrayList(u32).empty;
    errdefer out0.deinit(allocator);
    var out1 = std.ArrayList(u32).empty;
    errdefer out1.deinit(allocator);

    const r0 = try eng.enqueue(prompt0, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    for (0..pre_steps) |_| {
        _ = try eng.step();
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == r0) try out0.append(allocator, d.token_id);
        }
    }
    const r1 = try eng.enqueue(prompt1, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == r0) try out0.append(allocator, d.token_id);
            if (d.req_id == r1) try out1.append(allocator, d.token_id);
        }
    }
    return .{
        .tok0 = try out0.toOwnedSlice(allocator),
        .tok1 = try out1.toOwnedSlice(allocator),
    };
}

pub fn runTestKvOffload(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q_compute: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const q_copy = try device.createQueue(0, .normal);
    defer device.destroyQueue(q_copy);

    const blit_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "blit_copy.hsaco");
    const blit_k = try device.getKernel(blit_mod, "hix2_blit_copy");

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_kv_offload_test");
    defer {
        const dir_z = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dir_z) |dz| {
            @memcpy(dz, tmp_dir);
            _ = linux.rmdir(dz.ptr);
            allocator.free(dz);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/kv_spill.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    // -----------------------------------------------------------------------
    // 1. Live GPU 3-tier RadixTree KV offload roundtrip (Qwen4 10-layer geo)
    // -----------------------------------------------------------------------
    {
        const specs: [10]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
        const tracked = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        const n_phys: usize = 8;
        const req_bytes = KvPagerMod.KvPager.requiredArenaBytes(.int8_per32, &specs, 2, n_phys, 256, 2, 256);
        var arena = try ArenaMod.VramArena.init(device, 0, req_bytes + 4096, mem_kind);
        defer arena.deinit(device);

        var pager = try KvPagerMod.KvPager.init(allocator, device, &arena, .int8_per32, &specs, 2, n_phys, 256, 2, 256);
        defer pager.deinit();

        const blk_bytes = pager.block_bytes; // 18432 B
        var store = try kv_offload.KvOffloadStore.init(allocator, device, q_copy, .{
            .dev_idx = 0,
            .block_bytes = blk_bytes,
            .num_tracked_layers = tracked.len,
            .num_ram_slots = 4,
            .disk_path = disk_path,
        });
        defer store.deinit();

        var tree = RadixMod.RadixTree.initWithLayers(allocator, &tracked);
        defer tree.deinit();
        defer _ = tree.clearAllWithOffload(&pager, &store);

        const host_blk = try allocator.alloc(u8, blk_bytes);
        defer allocator.free(host_blk);
        const host_chk = try allocator.alloc(u8, blk_bytes);
        defer allocator.free(host_chk);
        const scratch_vram = try device.allocMem(0, blk_bytes, mem_kind);
        defer device.freeMem(scratch_vram);

        var prompt: [96]u32 = undefined; // 6 blocks
        for (&prompt, 0..) |*t, i| t.* = @intCast(1000 + i);
        try pager.ensureRangeAllLayers(0, 0, 96);

        for (0..6) |lb| {
            for (tracked) |l| {
                const pb = pager.host_tables[l][lb];
                fillKvPattern(host_blk, l, lb, 0xCAFE_0001);
                try device.copyH2D(arena.buf, pager.kv_pool_slices[l].offset + @as(usize, pb) * blk_bytes, host_blk);
            }
        }

        _ = try tree.insertFromSeq(&pager, 0, &prompt, 7);
        pager.freeSequence(0);

        const dem = try tree.demoteLruToOffload(&pager, &store, 6);
        if (dem != 6 or tree.offloaded_ram_blocks != 4 or tree.offloaded_disk_blocks != 2 or store.stats.spills_to_disk != 2) {
            return error.VerificationFailed;
        }
        for (tracked) |l| {
            if (pager.freeBlocksRemaining(l) != n_phys) return error.VerificationFailed;
        }

        // Poison every VRAM block across all 10 layers
        @memset(host_blk, 0xA5);
        for (tracked) |l| {
            for (0..n_phys) |pb| {
                try device.copyH2D(arena.buf, pager.kv_pool_slices[l].offset + pb * blk_bytes, host_blk);
            }
        }

        // Async promote Disk/RAM -> VRAM overlapping via cross-queue hardware barrier on q_compute
        const mr = try tree.bindPrefixWithOffload(&pager, &store, q_compute, 1, &prompt, null);
        if (mr.matched_blocks != 6 or mr.snapshot_slot != 7 or tree.offloaded_ram_blocks != 0 or tree.offloaded_disk_blocks != 0) {
            return error.VerificationFailed;
        }

        const max_l = pager.maxLogicalBlocksForLayer(0);
        for (0..6) |lb| {
            for (tracked) |l| {
                const pb = pager.host_tables[l][1 * max_l + lb];
                const args = BlitCopyArgs{
                    .dst_va = scratch_vram.va,
                    .src_va = pager.kv_pool_slices[l].va + @as(u64, pb) * blk_bytes,
                    .nbytes = blk_bytes,
                };
                try device.submitKernel(q_compute, blit_k, .{ 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
                try device.waitSignal(q_compute, sig, 5_000_000_000);
                try device.copyD2H(host_chk, scratch_vram, 0);
                if (!checkKvPattern(host_chk, l, lb, 0xCAFE_0001)) return error.VerificationFailed;
            }
        }

        try store.drainAll();
        if (store.freeRamSlots() != 4) return error.VerificationFailed;

        pager.freeSequence(1);
        _ = tree.clearAllWithOffload(&pager, &store);
        for (tracked) |l| {
            if (pager.freeBlocksRemaining(l) != n_phys) return error.VerificationFailed;
        }
        try out.print("[PASS] kv_offload_radix_3tier (layers=10 blks=6 d2h={d} disk_w={d} disk_r={d} h2d={d}): exact=true\n", .{
            store.stats.demotions_d2h,
            store.stats.spills_to_disk,
            store.stats.loads_from_disk,
            store.stats.promotions_h2d,
        });
    }

    // -----------------------------------------------------------------------
    // 2. Active sequence swap-out / swap-in on GPU
    // -----------------------------------------------------------------------
    {
        const specs: [10]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
        const tracked = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        const n_phys: usize = 6;
        const req_bytes = KvPagerMod.KvPager.requiredArenaBytes(.int8_per32, &specs, 2, n_phys, 256, 2, 256);
        var arena = try ArenaMod.VramArena.init(device, 0, req_bytes + 4096, mem_kind);
        defer arena.deinit(device);

        var pager = try KvPagerMod.KvPager.init(allocator, device, &arena, .int8_per32, &specs, 2, n_phys, 256, 2, 256);
        defer pager.deinit();

        const blk_bytes = pager.block_bytes;
        var store = try kv_offload.KvOffloadStore.init(allocator, device, q_copy, .{
            .dev_idx = 0,
            .block_bytes = blk_bytes,
            .num_tracked_layers = tracked.len,
            .num_ram_slots = 4,
        });
        defer store.deinit();

        const host_blk = try allocator.alloc(u8, blk_bytes);
        defer allocator.free(host_blk);
        const host_chk = try allocator.alloc(u8, blk_bytes);
        defer allocator.free(host_chk);
        const scratch_vram = try device.allocMem(0, blk_bytes, mem_kind);
        defer device.freeMem(scratch_vram);

        try pager.ensureRangeAllLayers(0, 0, 64); // 4 blocks
        for (0..4) |lb| {
            for (tracked) |l| {
                const pb = pager.host_tables[l][lb];
                fillKvPattern(host_blk, l, lb, 0xBEEF_0042);
                try device.copyH2D(arena.buf, pager.kv_pool_slices[l].offset + @as(usize, pb) * blk_bytes, host_blk);
            }
        }

        var swapped = try store.offloadSeqToRam(allocator, &pager, &tracked, 0, 4);
        if (pager.freeBlocksRemaining(0) != n_phys or store.freeRamSlots() != 0) return error.VerificationFailed;

        @memset(host_blk, 0x5A);
        for (tracked) |l| {
            for (0..n_phys) |pb| {
                try device.copyH2D(arena.buf, pager.kv_pool_slices[l].offset + pb * blk_bytes, host_blk);
            }
        }

        try store.restoreSeqFromRam(allocator, &pager, &tracked, q_compute, 0, &swapped);
        const max_l = pager.maxLogicalBlocksForLayer(0);
        for (0..4) |lb| {
            for (tracked) |l| {
                const pb = pager.host_tables[l][lb % max_l];
                const args = BlitCopyArgs{
                    .dst_va = scratch_vram.va,
                    .src_va = pager.kv_pool_slices[l].va + @as(u64, pb) * blk_bytes,
                    .nbytes = blk_bytes,
                };
                try device.submitKernel(q_compute, blit_k, .{ 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
                try device.waitSignal(q_compute, sig, 5_000_000_000);
                try device.copyD2H(host_chk, scratch_vram, 0);
                if (!checkKvPattern(host_chk, l, lb, 0xBEEF_0042)) return error.VerificationFailed;
            }
        }
        try store.drainAll();
        if (store.freeRamSlots() != 4) return error.VerificationFailed;
        pager.freeSequence(0);
        if (pager.freeBlocksRemaining(9) != n_phys) return error.VerificationFailed;
        try out.print("[PASS] kv_offload_seq_preempt (layers=10 blks=4 swap_out={d} swap_in={d}): exact=true\n", .{
            store.stats.seq_swaps_out,
            store.stats.seq_swaps_in,
        });
    }

    // -----------------------------------------------------------------------
    // 3. End-to-End ContinuousBatchEngine prefix demote -> pressure -> promote parity
    // -----------------------------------------------------------------------
    {
        var eng = try cb.ContinuousBatchEngine.initWithConfig(allocator, device, q_compute, mem_kind, .{
            .kv_mode = .int8_per32,
            .speculator_mode = .none,
            .prefill_chunk = 32,
            .blocks_per_visit = 18,
            .max_seq_len = 512,
            .max_active_seqs = 2,
            .kv_offload_ram_mb = 16,
        }, p3_k, bk, null);
        defer eng.deinit();

        var prompt_a: [128]u32 = undefined;
        var prompt_b: [128]u32 = undefined;
        var prompt_c: [128]u32 = undefined;
        for (0..128) |i| {
            prompt_a[i] = @intCast((i * 17 + 13) % (decode.VOCAB_SIZE - 32) + 8);
            prompt_b[i] = @intCast((i * 29 + 101) % (decode.VOCAB_SIZE - 32) + 8);
            prompt_c[i] = @intCast((i * 43 + 317) % (decode.VOCAB_SIZE - 32) + 8);
        }

        const toks_a_cold = try runPromptAndCollect(allocator, &eng, &prompt_a, 4);
        defer allocator.free(toks_a_cold);

        // Disjoint prompts B & C force VRAM pressure on blocks_per_visit=18 -> demote Prompt A to Host RAM
        const toks_b = try runPromptAndCollect(allocator, &eng, &prompt_b, 4);
        defer allocator.free(toks_b);
        const toks_c = try runPromptAndCollect(allocator, &eng, &prompt_c, 4);
        defer allocator.free(toks_c);

        if (eng.total_kv_offload_demotions == 0) return error.VerificationFailed;

        // Re-run Prompt A -> must restore demoted KV blocks from RAM -> VRAM and hit exact tokens
        const hits_before = eng.total_radix_hits;
        const prom_before = eng.total_kv_offload_promotions;
        const toks_a_hot = try runPromptAndCollect(allocator, &eng, &prompt_a, 4);
        defer allocator.free(toks_a_hot);

        if (eng.total_kv_offload_promotions <= prom_before) return error.VerificationFailed;
        if (eng.total_radix_hits <= hits_before) return error.VerificationFailed;
        if (!std.mem.eql(u32, toks_a_cold, toks_a_hot)) {
            try out.print("FAIL kv_offload_engine_e2e parity: cold={any} hot={any}\n", .{ toks_a_cold, toks_a_hot });
            return error.VerificationFailed;
        }

        try out.print("[PASS] kv_offload_engine_e2e (demotions={d} promotions={d} radix_hits={d} evictions={d}): exact=true\n", .{
            eng.total_kv_offload_demotions,
            eng.total_kv_offload_promotions,
            eng.total_radix_hits,
            eng.total_radix_evictions,
        });
    }

    // -----------------------------------------------------------------------
    // 4. Live Preemption Swap-Out / Swap-In E2E Parity (VRAM Pressure on .decoding slot)
    // -----------------------------------------------------------------------
    {
        var p0: [112]u32 = undefined;
        var p1: [112]u32 = undefined;
        for (0..112) |i| {
            p0[i] = @intCast((i * 19 + 23) % (decode.VOCAB_SIZE - 32) + 8);
            p1[i] = @intCast((i * 37 + 151) % (decode.VOCAB_SIZE - 32) + 8);
        }

        const base = blk: {
            var eng_base = try cb.ContinuousBatchEngine.initWithConfig(allocator, device, q_compute, mem_kind, .{
                .kv_mode = .int8_per32,
                .speculator_mode = .none,
                .prefill_chunk = 32,
                .blocks_per_visit = 64,
                .max_seq_len = 512,
                .max_active_seqs = 2,
            }, p3_k, bk, null);
            defer eng_base.deinit();

            const res = try runTwoStaggeredAndCollect(allocator, &eng_base, &p0, &p1, 20, 5);
            if (eng_base.total_preemptions != 0) {
                allocator.free(res.tok0);
                allocator.free(res.tok1);
                return error.VerificationFailed;
            }
            break :blk res;
        };
        defer allocator.free(base.tok0);
        defer allocator.free(base.tok1);

        var eng_swap = try cb.ContinuousBatchEngine.initWithConfig(allocator, device, q_compute, mem_kind, .{
            .kv_mode = .int8_per32,
            .speculator_mode = .none,
            .prefill_chunk = 32,
            .blocks_per_visit = 16,
            .max_seq_len = 512,
            .max_active_seqs = 2,
            .kv_offload_ram_mb = 16,
        }, p3_k, bk, null);
        defer eng_swap.deinit();

        const swapped = try runTwoStaggeredAndCollect(allocator, &eng_swap, &p0, &p1, 20, 5);
        defer allocator.free(swapped.tok0);
        defer allocator.free(swapped.tok1);

        if (eng_swap.total_preemptions == 0 or eng_swap.total_seq_swaps_out == 0 or eng_swap.total_seq_swaps_in == 0) {
            try out.print(
                "[FAIL] kv_offload_live_preempt_swap: preempts={d} swap_out={d} swap_in={d}\n",
                .{ eng_swap.total_preemptions, eng_swap.total_seq_swaps_out, eng_swap.total_seq_swaps_in },
            );
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, base.tok0, swapped.tok0) or !std.mem.eql(u32, base.tok1, swapped.tok1)) {
            try out.print("[FAIL] kv_offload_live_preempt_swap: token mismatch vs unpreempted baseline\n", .{});
            return error.VerificationFailed;
        }
        eng_swap.clearRadixCache();
        if (eng_swap.m.pager.freeBlocksRemaining(5) != 16) {
            try out.print("[FAIL] kv_offload_live_preempt_swap: VRAM block leak ({d}/16)\n", .{eng_swap.m.pager.freeBlocksRemaining(5)});
            return error.VerificationFailed;
        }

        try out.print(
            "[PASS] kv_offload_live_preempt_swap (preempts={d} swaps_out={d} swaps_in={d} ram_free={d}/{d}): exact=true\n",
            .{
                eng_swap.total_preemptions,
                eng_swap.total_seq_swaps_out,
                eng_swap.total_seq_swaps_in,
                eng_swap.kv_offload.?.store.freeRamSlots(),
                eng_swap.kv_offload.?.store.num_ram_slots,
            },
        );
    }
}
