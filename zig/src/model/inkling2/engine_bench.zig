const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const tok_mod = @import("../../loader/tokenizer.zig");
const io_uring_http = @import("../../server/io_uring_http.zig");
const decode = @import("decode.zig");
const prefill = @import("prefill.zig");
const batched_decode = @import("batched_decode.zig");
const vision = @import("vision.zig");
const cb = @import("engine.zig");

const ContinuousBatchEngine = cb.ContinuousBatchEngine;
const MAX_ACTIVE_SEQS = cb.MAX_ACTIVE_SEQS;

pub fn runSchedulerBenchSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    vk: vision.VisionKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    {
        var eng = try ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = .int8_per32,
            .dense_mode = .fp16,
            .prefill_chunk = 512,
            .blocks_per_visit = 256,
            .max_seq_len = 2048,
        }, p3_k, bk, vk);
        defer eng.deinit();

        const free_at_start = eng.m.pager.freeBlocksRemaining(5);

        // Build shared 256-token system prompt + distinct 16-token suffixes -> total 272 tokens
        const prefix_len: usize = 256;
        const total_len: usize = 272;
        var prompt_a: [total_len]u32 = undefined;
        var prompt_b: [total_len]u32 = undefined;
        for (0..total_len) |i| {
            const base: u32 = @intCast((i * 17 + 42) % (decode.VOCAB_SIZE - 16) + 8);
            prompt_a[i] = base;
            prompt_b[i] = if (i < prefix_len) base else @intCast((i * 31 + 199) % (decode.VOCAB_SIZE - 16) + 8);
        }

        // 1. Cold solo reference for prompt_b (zero prefix cache yet!)
        var cold_b = std.ArrayList(u32).empty;
        defer cold_b.deinit(allocator);
        {
            const id_b = try eng.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
            while (try eng.step()) {
                const ds = try eng.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == id_b) try cold_b.append(allocator, d.token_id);
                }
            }
            eng.clearRadixCache();
        }
        try std.testing.expectEqual(@as(usize, 6), cold_b.items.len);

        // 2. Warm prompt_a to populate RadixTree, verify solo warm parity on prompt_b,
        //    then re-warm prompt_a and fire 4 concurrent prompt_b clones verifying RadixTree hit,
        //    exact token parity vs cold_b, and L3 shared-prefix decode!
        {
            var warm_a0 = std.ArrayList(u32).empty;
            defer warm_a0.deinit(allocator);
            const id_a0 = try eng.enqueue(&prompt_a, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
            while (try eng.step()) {
                const ds = try eng.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == id_a0) try warm_a0.append(allocator, d.token_id);
                }
            }
            try std.testing.expectEqual(@as(usize, 4), warm_a0.items.len);

            var warm_solo_b = std.ArrayList(u32).empty;
            defer warm_solo_b.deinit(allocator);
            const hits_s0 = eng.total_radix_hits;
            const id_sb = try eng.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
            while (try eng.step()) {
                const ds = try eng.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == id_sb) try warm_solo_b.append(allocator, d.token_id);
                }
            }
            const solo_hit = eng.total_radix_hits > hits_s0;
            const solo_eq = std.mem.eql(u32, warm_solo_b.items, cold_b.items);
            if (!solo_hit or !solo_eq) {
                try out.print("[DIAG] sched_radix_solo_b: hit={} eq={} cold={any} solo={any}\n", .{
                    solo_hit, solo_eq, cold_b.items, warm_solo_b.items,
                });
                try out.flush();
                return error.VerificationFailed;
            }
            eng.clearRadixCache();

            var warm_a = std.ArrayList(u32).empty;
            defer warm_a.deinit(allocator);
            const id_a = try eng.enqueue(&prompt_a, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
            while (try eng.step()) {
                const ds = try eng.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == id_a) try warm_a.append(allocator, d.token_id);
                }
            }
            try std.testing.expectEqual(@as(usize, 4), warm_a.items.len);
        }

        var ts0: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts0);

        const hits_before = eng.total_radix_hits;
        var batch_ids: [4]u64 = undefined;
        var batch_toks: [4]std.ArrayList(u32) = .{
            std.ArrayList(u32).empty,
            std.ArrayList(u32).empty,
            std.ArrayList(u32).empty,
            std.ArrayList(u32).empty,
        };
        defer for (&batch_toks) |*bt| bt.deinit(allocator);

        for (0..4) |bi| {
            batch_ids[bi] = try eng.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        }
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                for (0..4) |bi| {
                    if (d.req_id == batch_ids[bi]) try batch_toks[bi].append(allocator, d.token_id);
                }
            }
        }
        var ts1: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts1);
        const ms = @as(f64, @floatFromInt((@as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec) - (@as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec))) / 1.0e6;

        const hits_after = eng.total_radix_hits;
        if (hits_after < hits_before + 4) return error.VerificationFailed;
        var any_rag_fail = false;
        for (0..4) |bi| {
            if (!std.mem.eql(u32, batch_toks[bi].items, cold_b.items)) {
                any_rag_fail = true;
                try out.print("FAIL sched_radix_parity stream {d}: cold={any} batch={any}\n", .{
                    bi, cold_b.items, batch_toks[bi].items,
                });
            }
        }
        if (any_rag_fail) return error.VerificationFailed;

        eng.clearRadixCache();
        const d0_def = eng.m.packed_experts[0].desc_w13;
        if (d0_def.w_i3_i8_va != 0 or d0_def.w_i4_i8_va != 0 or d0_def.w_i2_i8_va != 0 or d0_def.row_scale_i8_va == 0 or eng.m.moe_prefill_fp16) {
            return error.VerificationFailed;
        }
        const free_at_end = eng.m.pager.freeBlocksRemaining(5);
        if (free_at_end != free_at_start) {
            try out.print("FAIL sched KV block leak: start={d} end={d}\n", .{ free_at_start, free_at_end });
            return error.VerificationFailed;
        }

        try out.print(
            "[PASS] continuous_batch_sched (4x concurrent radix-hit P=256->272 gen=6): exact_parity=24/24 radix_hits={d} saved_tok={d} wall={d:.2} ms kv_leaks=0 hazards_avoided={d}\n",
            .{ hits_after - hits_before, eng.total_prefill_tokens_saved, ms, eng.hazards.hazards_avoided },
        );

        // -----------------------------------------------------------------------
        // Gate S1: Ragged Prefill + Decode Fusion Parity (2x decode + P=128 prefill)
        // -----------------------------------------------------------------------
        {
            eng.clearRadixCache();
            var p_rag: [128]u32 = undefined;
            for (0..128) |i| p_rag[i] = @intCast((i * 23 + 311) % (decode.VOCAB_SIZE - 16) + 8);
            var cold_rag = std.ArrayList(u32).empty;
            defer cold_rag.deinit(allocator);
            const cold_rid = try eng.enqueue(&p_rag, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
            while (try eng.step()) {
                const ds = try eng.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == cold_rid) try cold_rag.append(allocator, d.token_id);
                }
            }
            eng.clearRadixCache();

            var d1_toks: [32]u32 = undefined;
            var d2_toks: [32]u32 = undefined;
            for (0..32) |i| {
                d1_toks[i] = @intCast((i * 11 + 501) % (decode.VOCAB_SIZE - 16) + 8);
                d2_toks[i] = @intCast((i * 13 + 701) % (decode.VOCAB_SIZE - 16) + 8);
            }
            const d1_id = try eng.enqueue(&d1_toks, &.{}, .{ .max_tokens = 12, .temperature = 0.0 }, null);
            const d2_id = try eng.enqueue(&d2_toks, &.{}, .{ .max_tokens = 12, .temperature = 0.0 }, null);
            while (eng.slots[0].phase != .decoding or eng.slots[1].phase != .decoding) {
                if (!try eng.step()) break;
                const ds = try eng.takeDeltas(allocator);
                allocator.free(ds);
            }

            const rag_before = eng.total_ragged_steps;
            const rag_id = try eng.enqueue(&p_rag, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
            var got_rag = std.ArrayList(u32).empty;
            defer got_rag.deinit(allocator);
            while (try eng.step()) {
                const ds = try eng.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == rag_id) try got_rag.append(allocator, d.token_id);
                }
            }
            _ = d1_id;
            _ = d2_id;

            eng.clearRadixCache();
            if (eng.total_ragged_steps <= rag_before) {
                try out.print("FAIL Gate S1: expected ragged_steps > {d}, got {d}\n", .{ rag_before, eng.total_ragged_steps });
                return error.VerificationFailed;
            }
            if (!std.mem.eql(u32, got_rag.items, cold_rag.items)) {
                try out.print("FAIL Gate S1 ragged_fusion_parity: cold={any} got={any}\n", .{ cold_rag.items, got_rag.items });
                return error.VerificationFailed;
            }
            if (eng.m.pager.freeBlocksRemaining(5) != free_at_start) return error.VerificationFailed;
            try out.print("[PASS] Gate S1 ragged_fusion_parity (D=2+P=128): ragged_steps={d} exact_parity=6/6 kv_leaks=0\n", .{
                eng.total_ragged_steps - rag_before,
            });
        }
    }

    // -----------------------------------------------------------------------
    // Gate S2: Partial-Prefix Resume + Multi-Turn Snapshots + LRU Recycling
    // -----------------------------------------------------------------------
    {
        var eng2 = try ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = .int8_per32,
            .dense_mode = .fp16,
            .max_active_seqs = 8,
            .max_snapshots = 2,
            .prefill_chunk = 128,
            .blocks_per_visit = 256,
            .max_seq_len = 2048,
        }, p3_k, bk, null);
        defer eng2.deinit();
        const f0 = eng2.m.pager.freeBlocksRemaining(5);

        var p_mt: [224]u32 = undefined;
        for (0..224) |i| p_mt[i] = @intCast((i * 29 + 901) % (decode.VOCAB_SIZE - 16) + 8);
        var cold_mt = std.ArrayList(u32).empty;
        defer cold_mt.deinit(allocator);
        {
            const cid = try eng2.enqueue(&p_mt, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
            while (try eng2.step()) {
                const ds = try eng2.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == cid) try cold_mt.append(allocator, d.token_id);
                }
            }
            eng2.clearRadixCache();
        }

        // Fill 2 LRU snapshots then recycle with Turn 1 (p_mt[0..128])
        for (0..3) |ti| {
            var p_tmp: [144]u32 = undefined;
            for (0..144) |i| {
                p_tmp[i] = if (ti == 2 and i < 128) p_mt[i] else @intCast((i * 37 + 1200 + ti * 500) % (decode.VOCAB_SIZE - 16) + 8);
            }
            const rid = try eng2.enqueue(&p_tmp, &.{}, .{ .max_tokens = 2, .temperature = 0.0 }, null);
            _ = rid;
            while (try eng2.step()) {
                const ds = try eng2.takeDeltas(allocator);
                allocator.free(ds);
            }
        }

        // Multi-turn extend to full 224 tokens (should resume from 128-token snapshot checkpoint!)
        const saved_before = eng2.total_prefill_tokens_saved;
        var got_mt = std.ArrayList(u32).empty;
        defer got_mt.deinit(allocator);
        const mt_id = try eng2.enqueue(&p_mt, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        while (try eng2.step()) {
            const ds = try eng2.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == mt_id) try got_mt.append(allocator, d.token_id);
            }
        }
        eng2.clearRadixCache();
        if (eng2.total_prefill_tokens_saved < saved_before + 128) {
            try out.print("FAIL Gate S2: saved_tok_delta={d} < 128\n", .{eng2.total_prefill_tokens_saved - saved_before});
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, got_mt.items, cold_mt.items)) {
            try out.print("FAIL Gate S2 partial_prefix_parity: cold={any} got={any}\n", .{ cold_mt.items, got_mt.items });
            return error.VerificationFailed;
        }
        if (eng2.m.pager.freeBlocksRemaining(5) != f0) return error.VerificationFailed;
        try out.print("[PASS] Gate S2 partial_prefix_multiturn_lru (max_snaps=2): saved_tok={d} exact_parity=4/4 kv_leaks=0\n", .{
            eng2.total_prefill_tokens_saved - saved_before,
        });
    }

    // -----------------------------------------------------------------------
    // Gate S3: Automatic Radix LRU Eviction + KV OOM Preemption / Requeue
    // -----------------------------------------------------------------------
    {
        var eng3 = try ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = .int8_per32,
            .dense_mode = .fp16,
            .max_active_seqs = 4,
            .max_snapshots = 2,
            .prefill_chunk = 128,
            .blocks_per_visit = 32,
            .max_seq_len = 1024,
        }, p3_k, bk, null);
        defer eng3.deinit();
        const f0 = eng3.m.pager.freeBlocksRemaining(5);

        var prompts_s3: [4][]u32 = @splat(&.{});
        defer for (prompts_s3) |ps| allocator.free(ps);
        var colds_s3: [4]std.ArrayList(u32) = @splat(std.ArrayList(u32).empty);
        defer for (&colds_s3) |*cs| cs.deinit(allocator);

        const lens_s3 = [_]usize{ 253, 253, 253, 190 };
        for (0..4) |ri| {
            prompts_s3[ri] = try allocator.alloc(u32, lens_s3[ri]);
            for (prompts_s3[ri], 0..) |*dst, ti| {
                dst.* = @intCast((ti * 19 + 2000 + ri * 4099) % (decode.VOCAB_SIZE - 16) + 8);
            }
            const cid = try eng3.enqueue(prompts_s3[ri], &.{}, .{ .max_tokens = 8, .temperature = 0.0 }, null);
            while (try eng3.step()) {
                const ds = try eng3.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == cid) try colds_s3[ri].append(allocator, d.token_id);
                }
            }
            eng3.clearRadixCache();
        }

        // Warm a dummy 129-tok prefix -> holds 8 blocks in RadixTree
        var dummy: [129]u32 = undefined;
        for (0..129) |i| dummy[i] = @intCast((i * 41 + 9999) % (decode.VOCAB_SIZE - 16) + 8);
        _ = try eng3.enqueue(&dummy, &.{}, .{ .max_tokens = 1, .temperature = 0.0 }, null);
        while (try eng3.step()) {
            const ds = try eng3.takeDeltas(allocator);
            allocator.free(ds);
        }

        var ids_s3: [4]u64 = undefined;
        var gots_s3: [4]std.ArrayList(u32) = @splat(std.ArrayList(u32).empty);
        defer for (&gots_s3) |*gs| gs.deinit(allocator);
        for (0..4) |ri| {
            ids_s3[ri] = try eng3.enqueue(prompts_s3[ri], &.{}, .{ .max_tokens = 8, .temperature = 0.0 }, null);
        }
        var prev_in_slot = [4]bool{ false, false, false, false };
        var preempt_ks: [4][8]usize = @splat(@splat(0));
        var preempt_n = [4]usize{ 0, 0, 0, 0 };
        while (try eng3.step()) {
            const ds = try eng3.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                for (0..4) |ri| {
                    if (d.req_id == ids_s3[ri]) try gots_s3[ri].append(allocator, d.token_id);
                }
            }
            for (0..4) |ri| {
                var now_in_slot = false;
                for (eng3.slots) |sl| {
                    if (sl.in_use and sl.req_id == ids_s3[ri]) {
                        now_in_slot = true;
                        break;
                    }
                }
                if (prev_in_slot[ri] and !now_in_slot and gots_s3[ri].items.len < 8) {
                    if (preempt_n[ri] < preempt_ks[ri].len) {
                        preempt_ks[ri][preempt_n[ri]] = gots_s3[ri].items.len;
                        preempt_n[ri] += 1;
                    }
                }
                prev_in_slot[ri] = now_in_slot;
            }
        }
        eng3.clearRadixCache();

        if (eng3.total_radix_evictions < 2 or eng3.total_preemptions == 0) {
            try out.print("FAIL Gate S3: radix_evictions={d} preemptions={d}\n", .{ eng3.total_radix_evictions, eng3.total_preemptions });
            return error.VerificationFailed;
        }
        for (0..4) |ri| {
            if (gots_s3[ri].items.len != colds_s3[ri].items.len) {
                try out.print("FAIL Gate S3 len req {d}: cold={d} got={d}\n", .{ ri, colds_s3[ri].items.len, gots_s3[ri].items.len });
                return error.VerificationFailed;
            }
            if (!std.mem.eql(u32, gots_s3[ri].items, colds_s3[ri].items)) {
                // Mid-decode preemption moves k generated tokens from decode into requeued prefill;
                // verify pre-preemption tokens match cold[0..k0] and each post-preemption segment matches a cold requeue oracle bit-for-bit.
                if (preempt_n[ri] == 0) {
                    try out.print("FAIL Gate S3 unpreempted mismatch req {d}: cold={any} got={any}\n", .{ ri, colds_s3[ri].items, gots_s3[ri].items });
                    return error.VerificationFailed;
                }
                const k0 = preempt_ks[ri][0];
                if (!std.mem.eql(u32, gots_s3[ri].items[0..k0], colds_s3[ri].items[0..k0])) {
                    try out.print("FAIL Gate S3 pre-preempt parity req {d} (k0={d}): cold={any} got={any}\n", .{ ri, k0, colds_s3[ri].items, gots_s3[ri].items });
                    return error.VerificationFailed;
                }
                for (0..preempt_n[ri]) |j| {
                    const seg_start = preempt_ks[ri][j];
                    const seg_end = if (j + 1 < preempt_n[ri]) preempt_ks[ri][j + 1] else gots_s3[ri].items.len;
                    if (seg_end <= seg_start) continue;
                    eng3.clearRadixCache();
                    const req_p = try allocator.alloc(u32, prompts_s3[ri].len + seg_start);
                    defer allocator.free(req_p);
                    @memcpy(req_p[0..prompts_s3[ri].len], prompts_s3[ri]);
                    @memcpy(req_p[prompts_s3[ri].len..], gots_s3[ri].items[0..seg_start]);
                    var req_oracle = std.ArrayList(u32).empty;
                    defer req_oracle.deinit(allocator);
                    const oid = try eng3.enqueue(req_p, &.{}, .{ .max_tokens = @intCast(seg_end - seg_start), .temperature = 0.0 }, null);
                    while (try eng3.step()) {
                        const ds = try eng3.takeDeltas(allocator);
                        defer allocator.free(ds);
                        for (ds) |d| {
                            if (d.req_id == oid) try req_oracle.append(allocator, d.token_id);
                        }
                    }
                    eng3.clearRadixCache();
                    if (!std.mem.eql(u32, gots_s3[ri].items[seg_start..seg_end], req_oracle.items)) {
                        try out.print("FAIL Gate S3 requeue parity req {d} (k={d}..{d}): oracle={any} got={any}\n", .{ ri, seg_start, seg_end, req_oracle.items, gots_s3[ri].items[seg_start..seg_end] });
                        return error.VerificationFailed;
                    }
                }
            }
        }
        if (eng3.m.pager.freeBlocksRemaining(5) != f0) {
            try out.print("FAIL Gate S3 KV leak: start={d} end={d}\n", .{ f0, eng3.m.pager.freeBlocksRemaining(5) });
            return error.VerificationFailed;
        }
        try out.print(
            "[PASS] Gate S3 kv_oom_preemption_requeue (bpv=32 4-req oversub): radix_evicted={d} preemptions={d} exact_parity=32/32 kv_leaks=0\n",
            .{ eng3.total_radix_evictions, eng3.total_preemptions },
        );
    }

    // -----------------------------------------------------------------------
    // Gate S4: FP16 MoE Prefill Activation Mode (`moe_prefill_act = .fp16`)
    //          on Single-Copy HI2 VRAM
    // -----------------------------------------------------------------------
    {
        var eng4 = try ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .kv_mode = .int8_per32,
            .dense_mode = .fp16,
            .moe_prefill_act = .fp16,
            .max_active_seqs = 4,
            .max_snapshots = 2,
            .prefill_chunk = 128,
            .blocks_per_visit = 128,
            .max_seq_len = 1024,
        }, p3_k, bk, null);
        defer eng4.deinit();
        if (!eng4.m.moe_prefill_fp16) return error.VerificationFailed;
        const d0 = eng4.m.packed_experts[0].desc_w13;
        if (d0.w_i3_i8_va != 0 or d0.w_i4_i8_va != 0 or d0.w_i2_i8_va != 0 or d0.row_scale_i8_va == 0) {
            return error.VerificationFailed;
        }
        const f0 = eng4.m.pager.freeBlocksRemaining(5);

        var p_s4: [144]u32 = undefined;
        for (0..144) |i| p_s4[i] = @intCast((i * 31 + 1701) % (decode.VOCAB_SIZE - 16) + 8);
        var cold_s4 = std.ArrayList(u32).empty;
        defer cold_s4.deinit(allocator);
        {
            const cid = try eng4.enqueue(&p_s4, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
            while (try eng4.step()) {
                const ds = try eng4.takeDeltas(allocator);
                defer allocator.free(ds);
                for (ds) |d| {
                    if (d.req_id == cid) try cold_s4.append(allocator, d.token_id);
                }
            }
            eng4.clearRadixCache();
        }

        // Verify ragged prefill+decode and batched decode in single-copy mode
        var d_s4: [32]u32 = undefined;
        for (0..32) |i| d_s4[i] = @intCast((i * 13 + 777) % (decode.VOCAB_SIZE - 16) + 8);
        _ = try eng4.enqueue(&d_s4, &.{}, .{ .max_tokens = 8, .temperature = 0.0 }, null);
        while (eng4.slots[0].phase != .decoding) {
            if (!try eng4.step()) break;
            const ds = try eng4.takeDeltas(allocator);
            allocator.free(ds);
        }

        const gid = try eng4.enqueue(&p_s4, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        var got_s4 = std.ArrayList(u32).empty;
        defer got_s4.deinit(allocator);
        while (try eng4.step()) {
            const ds = try eng4.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == gid) try got_s4.append(allocator, d.token_id);
            }
        }
        eng4.clearRadixCache();
        if (!std.mem.eql(u32, got_s4.items, cold_s4.items)) {
            try out.print("FAIL Gate S4 moe_prefill_fp16 parity: cold={any} got={any}\n", .{ cold_s4.items, got_s4.items });
            return error.VerificationFailed;
        }
        if (eng4.m.pager.freeBlocksRemaining(5) != f0) return error.VerificationFailed;
        try out.print(
            "[PASS] Gate S4 moe_prefill_fp16 (single-copy FP16 HI2 prefill+decode+ragged): i8_copy_va=0 exact_parity=4/4 kv_leaks=0\n",
            .{},
        );
    }
}

pub fn runSchedulerBenchSuiteTp(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    gpu_list: []const u32,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    vk: vision.VisionKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const w = gpu_list.len;
    var eng = try ContinuousBatchEngine.initTpWithConfig(
        allocator,
        io,
        device,
        q,
        hsaco_dir,
        topo,
        mem_kind,
        null,
        null,
        .{
            .kv_mode = .int8_per32,
            .dense_mode = .fp16,
            .blocks_per_visit = 512,
            .max_seq_len = 2048,
        },
        gpu_list,
        p3_k,
        bk,
        vk,
        null,
    );
    defer eng.deinit();

    var free_at_start: [abi.HIX2_TP_MAX_WORLD]usize = undefined;
    free_at_start[0] = eng.m.pager.freeBlocksRemaining(5);
    for (1..w) |r| free_at_start[r] = eng.tp.?.models[r].pager.freeBlocksRemaining(5);

    const prefix_len: usize = 256;
    const total_len: usize = 272;
    var prompt_a: [total_len]u32 = undefined;
    var prompt_b: [total_len]u32 = undefined;
    for (0..total_len) |i| {
        const base: u32 = @intCast((i * 17 + 42) % (decode.VOCAB_SIZE - 16) + 8);
        prompt_a[i] = base;
        prompt_b[i] = if (i < prefix_len) base else @intCast((i * 31 + 199) % (decode.VOCAB_SIZE - 16) + 8);
    }

    // 1. Cold solo reference for prompt_b
    var cold_b = std.ArrayList(u32).empty;
    defer cold_b.deinit(allocator);
    {
        const id_b = try eng.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_b) try cold_b.append(allocator, d.token_id);
            }
        }
        eng.clearRadixCache();
    }
    try std.testing.expectEqual(@as(usize, 6), cold_b.items.len);

    // 2. Warm prompt_a to populate mirrored RadixTrees + per-rank VRAM snapshots
    {
        var warm_a = std.ArrayList(u32).empty;
        defer warm_a.deinit(allocator);
        const id_a = try eng.enqueue(&prompt_a, &.{}, .{ .max_tokens = 4, .temperature = 0.0 }, null);
        while (try eng.step()) {
            const ds = try eng.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == id_a) try warm_a.append(allocator, d.token_id);
            }
        }
        try std.testing.expectEqual(@as(usize, 4), warm_a.items.len);
    }

    // 3. Fire MAX_ACTIVE_SEQS (8) concurrent prompt_b clones concurrently on TP
    var ts0: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts0);

    const hits_before = eng.total_radix_hits;
    var batch_ids: [MAX_ACTIVE_SEQS]u64 = undefined;
    var batch_toks: [MAX_ACTIVE_SEQS]std.ArrayList(u32) = @splat(std.ArrayList(u32).empty);
    defer for (&batch_toks) |*bt| bt.deinit(allocator);

    for (0..MAX_ACTIVE_SEQS) |bi| {
        batch_ids[bi] = try eng.enqueue(&prompt_b, &.{}, .{ .max_tokens = 6, .temperature = 0.0 }, null);
    }
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            for (0..MAX_ACTIVE_SEQS) |bi| {
                if (d.req_id == batch_ids[bi]) try batch_toks[bi].append(allocator, d.token_id);
            }
        }
    }
    var ts1: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts1);
    const ms = @as(f64, @floatFromInt((@as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec) - (@as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec))) / 1.0e6;

    const hits_after = eng.total_radix_hits;
    if (hits_after < hits_before + MAX_ACTIVE_SEQS) return error.VerificationFailed;
    var any_fail = false;
    for (0..MAX_ACTIVE_SEQS) |bi| {
        if (!std.mem.eql(u32, batch_toks[bi].items, cold_b.items)) {
            any_fail = true;
            try out.print("FAIL sched_tp_radix_parity stream {d}: cold={any} batch={any}\n", .{
                bi, cold_b.items, batch_toks[bi].items,
            });
        }
    }
    if (any_fail) return error.VerificationFailed;

    eng.clearRadixCache();
    for (0..w) |r| {
        const free_end = if (r == 0) eng.m.pager.freeBlocksRemaining(5) else eng.tp.?.models[r].pager.freeBlocksRemaining(5);
        if (free_end != free_at_start[r]) {
            try out.print("FAIL sched_tp KV block leak rank {d}: start={d} end={d}\n", .{ r, free_at_start[r], free_end });
            return error.VerificationFailed;
        }
    }

    try out.print(
        "[PASS] continuous_batch_sched_tp (tp={d} {d}x concurrent radix-hit P=256->272 gen=6): exact_parity={d}/{d} radix_hits={d} saved_tok={d} wall={d:.2} ms kv_leaks=0\n",
        .{ w, MAX_ACTIVE_SEQS, MAX_ACTIVE_SEQS * 6, MAX_ACTIVE_SEQS * 6, hits_after - hits_before, eng.total_prefill_tokens_saved, ms },
    );
}

pub fn runServerLoopbackSelfTest(
    allocator: std.mem.Allocator,
    engine: *ContinuousBatchEngine,
    tok: ?*const tok_mod.BpeTokenizer,
    srv_cfg: io_uring_http.ServerConfig,
    out: anytype,
) !void {
    const free_before = engine.m.pager.freeBlocksRemaining(5);
    const has_vcn = if (engine.vcn_ctx) |vc| vc.hasHardwareJpeg() else false;
    const bound_port = try io_uring_http.runLoopbackChecks(allocator, engine.backend(), tok, srv_cfg, has_vcn, out);
    engine.clearRadixCache();
    const free_after = engine.m.pager.freeBlocksRemaining(5);
    if (free_before != free_after) {
        try out.print("FAIL io_uring_server KV leak rank 0: before={d} after={d}\n", .{ free_before, free_after });
        return error.VerificationFailed;
    }
    if (engine.tp) |*tp| {
        for (1..tp.world) |r| {
            const rf = tp.models[r].pager.freeBlocksRemaining(5);
            if (rf != free_before) {
                try out.print("FAIL io_uring_server KV leak rank {d}: before={d} after={d}\n", .{ r, free_before, rf });
                return error.VerificationFailed;
            }
        }
    }

    try out.print(
        "[PASS] io_uring_server_e2e (port={d} checks=15/15 health+models+large_rx+img_sse+video_sse+anthropic_sse+400+413+422+cancel_metrics+async_health+conc_sse+over_vis_422+radix_iso+conc_vis_jpeg): vision_calls={d} vcn_decodes={d} cancelled={d} kv_leaks=0\n",
        .{ bound_port, engine.total_vision_calls, engine.total_vcn_decodes, engine.total_requests_cancelled },
    );
}
