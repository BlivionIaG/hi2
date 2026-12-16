const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("../hal/hal.zig");
const expert_pager = @import("expert_pager.zig");
const inkling2_prefill = @import("../model/inkling2/prefill.zig");
const inkling2_batched = @import("../model/inkling2/batched_decode.zig");
const inkling2_engine = @import("../model/inkling2/engine.zig");
const pack_qwen4 = @import("../model/qwen4/pack.zig");
const pack_qwen4_test = @import("../model/qwen4/pack_test.zig");
const runner = @import("../model/qwen4/runner.zig");

const Qwen4Engine = runner.Qwen4Engine;
const Qwen4EngineConfig = runner.Qwen4EngineConfig;

const MoeScenarioResult = struct {
    prefill_logits: []f32,
    decode_logits: []f32,
    tokens: [5]u32,
    stats: ?expert_pager.MoeOffloadStats,
    lookahead_prefetches: u64,

    fn deinit(self: *MoeScenarioResult, allocator: std.mem.Allocator) void {
        allocator.free(self.prefill_logits);
        allocator.free(self.decode_logits);
    }
};

fn runMoeScenario(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    prompt: []const u32,
    cfg: Qwen4EngineConfig,
    expect_pager: bool,
) !MoeScenarioResult {
    var eng = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, cfg);
    defer eng.deinit();

    if ((eng.w.expert_pager != null) != expect_pager) {
        return error.VerificationFailed;
    }

    const vocab: usize = eng.w.mc.vocab_size;
    const prefill_logits = try allocator.alloc(f32, vocab);
    errdefer allocator.free(prefill_logits);
    const decode_logits = try allocator.alloc(f32, vocab);
    errdefer allocator.free(decode_logits);

    const sl = &eng.slots[0];
    try eng.zeroSlotState(sl);
    sl.history.clearRetainingCapacity();
    try sl.history.appendSlice(allocator, prompt);

    var tokens: [5]u32 = undefined;
    tokens[0] = try eng.forwardChunk(sl, prompt, 0, true, .{ .max_tokens = 5, .temperature = 0.0 });
    try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(prefill_logits), eng.scratch.logits);
    try sl.history.append(allocator, tokens[0]);

    for (1..5) |step_i| {
        const pos: u32 = @intCast(prompt.len + step_i - 1);
        const cur_tok = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
        const next_tok = try eng.forwardChunk(sl, cur_tok, pos, true, .{ .max_tokens = 5, .temperature = 0.0 });
        tokens[step_i] = next_tok;
        try sl.history.append(allocator, next_tok);
        if (step_i == 4) {
            try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(decode_logits), eng.scratch.logits);
        }
    }
    sl.history.clearRetainingCapacity();

    var stats: ?expert_pager.MoeOffloadStats = null;
    var lookahead_prefetches: u64 = 0;
    if (eng.w.expert_pager) |*ep| {
        stats = ep.snapshotStats();
        lookahead_prefetches = stats.?.lookahead_prefetches;
    }

    return .{
        .prefill_logits = prefill_logits,
        .decode_logits = decode_logits,
        .tokens = tokens,
        .stats = stats,
        .lookahead_prefetches = lookahead_prefetches,
    };
}

fn verifyParity(
    label: []const u8,
    base: *const MoeScenarioResult,
    cand: *const MoeScenarioResult,
    out: anytype,
) !struct { rel_l2: f64, dec_max_abs: f64 } {
    for (0..base.tokens.len) |i| {
        if (cand.tokens[i] != base.tokens[i]) {
            try out.print(
                "[FAIL] {s}_token[{d}]: got={d} expected={d}\n",
                .{ label, i, cand.tokens[i], base.tokens[i] },
            );
            return error.VerificationFailed;
        }
    }

    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (base.prefill_logits, cand.prefill_logits) |a, b| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            try out.print("[FAIL] {s}_prefill: non-finite logit observed\n", .{label});
            return error.VerificationFailed;
        }
        const da = @as(f64, a) - @as(f64, b);
        num += da * da;
        den += @as(f64, a) * @as(f64, a);
    }
    const rel_l2: f64 = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
    if (!std.math.isFinite(rel_l2) or !(den > 0.0) or !(rel_l2 < 1e-4)) {
        try out.print("[FAIL] {s}_prefill_rel_l2: rel_l2={e:.3} den={e:.3}\n", .{ label, rel_l2, den });
        return error.VerificationFailed;
    }

    var dec_max_abs: f64 = 0.0;
    for (base.decode_logits, cand.decode_logits) |a, b| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            try out.print("[FAIL] {s}_decode: non-finite logit observed\n", .{label});
            return error.VerificationFailed;
        }
        const ad = @abs(@as(f64, a) - @as(f64, b));
        if (ad > dec_max_abs) dec_max_abs = ad;
    }
    if (dec_max_abs != 0.0) {
        try out.print("[FAIL] {s}_decode_max_abs: max_abs={e:.3} (expected 0.0)\n", .{ label, dec_max_abs });
        return error.VerificationFailed;
    }

    return .{ .rel_l2 = rel_l2, .dec_max_abs = dec_max_abs };
}

pub fn runTestMoeOffload(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_moe_offload_test");
    defer {
        inline for (.{ "config.json", "model.safetensors", "model.hix2pack", "experts.bin", "inkling2_experts.bin" }) |fname| {
            if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ tmp_dir, fname }, 0)) |p| {
                defer allocator.free(p);
                _ = linux.unlink(p.ptr);
            } else |_| {}
        }
        if (allocator.allocSentinel(u8, tmp_dir.len, 0)) |dz| {
            defer allocator.free(dz);
            @memcpy(dz, tmp_dir);
            _ = linux.rmdir(dz.ptr);
        } else |_| {}
        allocator.free(tmp_dir);
    }

    const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{tmp_dir});
    defer allocator.free(pack_path);
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/experts.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    // 4-layer synthetic Qwen4 HI2 v5.0 checkpoint with E=24 routed experts (top_k=8).
    try pack_qwen4_test.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 24, 4);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

    const prompt = [_]u32{ 5, 19, 42, 7, 99, 13 };

    // 1. Baseline Pure VRAM
    var base = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, &prompt, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-moe-base",
        .ple_storage = .ram,
        .enable_megakernel = false,
    }, false);
    defer base.deinit(allocator);

    // 2. 2-Tier Offload (10 VRAM slots/layer) + k_dma=1 Direct-Router Lookahead
    var two_tier = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, &prompt, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-moe-2tier",
        .ple_storage = .ram,
        .moe_offload_vram_slots_per_layer = 10,
        .moe_lookahead = true,
    }, true);
    defer two_tier.deinit(allocator);

    const m2 = try verifyParity("moe_offload_2tier", &base, &two_tier, out);
    const s2 = two_tier.stats.?;
    if (s2.evictions_dirty_d2h != 0 or s2.misses_h2d == 0 or s2.evictions_clean == 0 or s2.bytes_h2d == 0 or two_tier.lookahead_prefetches == 0) {
        try out.print(
            "[FAIL] moe_offload_2tier_stats: dirty_d2h={d} misses_h2d={d} evict_clean={d} bytes_h2d={d} lookahead_prefetches={d}\n",
            .{ s2.evictions_dirty_d2h, s2.misses_h2d, s2.evictions_clean, s2.bytes_h2d, two_tier.lookahead_prefetches },
        );
        return error.VerificationFailed;
    }
    try out.print(
        "[PASS] moe_offload_2tier (prefill_rel_l2={e:.2}, dec_max_abs={d:.1}, hits={d}, misses_h2d={d}, lookahead_pref={d}, lookahead_hits={d}, evict_clean={d}, bytes_h2d={d})\n",
        .{ m2.rel_l2, m2.dec_max_abs, s2.hits_vram, s2.misses_h2d, two_tier.lookahead_prefetches, s2.lookahead_hits, s2.evictions_clean, s2.bytes_h2d },
    );

    // 3. 3-Tier Disk Offload (10 VRAM / 12 RAM slots/layer + disk spill)
    var three_tier = try runMoeScenario(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, &prompt, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-moe-3tier",
        .ple_storage = .ram,
        .moe_offload_vram_slots_per_layer = 10,
        .moe_offload_ram_slots_per_layer = 12,
        .moe_offload_disk_path = disk_path,
        .moe_lookahead = true,
    }, true);
    defer three_tier.deinit(allocator);

    const m3 = try verifyParity("moe_offload_3tier", &base, &three_tier, out);
    const s3 = three_tier.stats.?;
    if (s3.evictions_dirty_d2h != 0 or s3.misses_h2d == 0 or s3.evictions_clean == 0 or s3.bytes_disk_read == 0 or three_tier.lookahead_prefetches == 0) {
        try out.print(
            "[FAIL] moe_offload_3tier_stats: dirty_d2h={d} misses_h2d={d} evict_clean={d} bytes_disk_read={d} lookahead_prefetches={d}\n",
            .{ s3.evictions_dirty_d2h, s3.misses_h2d, s3.evictions_clean, s3.bytes_disk_read, three_tier.lookahead_prefetches },
        );
        return error.VerificationFailed;
    }
    try out.print(
        "[PASS] moe_offload_3tier (prefill_rel_l2={e:.2}, dec_max_abs={d:.1}, hits={d}, misses_h2d={d}, lookahead_pref={d}, lookahead_hits={d}, evict_clean={d}, bytes_disk_read={d})\n",
        .{ m3.rel_l2, m3.dec_max_abs, s3.hits_vram, s3.misses_h2d, three_tier.lookahead_prefetches, s3.lookahead_hits, s3.evictions_clean, s3.bytes_disk_read },
    );

    try runTestInkling2MoeOffload(allocator, io, device, q, hsaco_dir, mem_kind, tmp_dir, out);
}

fn collectInkling2Tokens(
    allocator: std.mem.Allocator,
    eng: *inkling2_engine.ContinuousBatchEngine,
    prompt: []const u32,
    max_tokens: u32,
) ![]u32 {
    var toks = std.ArrayList(u32).empty;
    errdefer toks.deinit(allocator);
    const rid = try eng.enqueue(prompt, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == rid) try toks.append(allocator, d.token_id);
        }
    }
    return toks.toOwnedSlice(allocator);
}

fn runTestInkling2MoeOffload(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    tmp_dir: []const u8,
    out: anytype,
) !void {
    const p3_k = try inkling2_prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, 0, false);
    const bk = try inkling2_batched.loadBatchedDecodeKernelsForDev(allocator, io, device, hsaco_dir, 0, p3_k);
    const ink_disk_path = try std.fmt.allocPrint(allocator, "{s}/inkling2_experts.bin", .{tmp_dir});
    defer allocator.free(ink_disk_path);

    const prompt = [_]u32{ 5, 19, 42, 7, 99, 13, 21, 8, 64, 31, 17, 11 };
    const gen_len: u32 = 6;

    // 1. Baseline non-megakernel Inkling2 engine
    var base_cold_toks: []u32 = &.{};
    const base_toks: []u32 = blk: {
        var base_eng = try inkling2_engine.ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
            .enable_megakernel = false,
            .prefill_chunk = 64,
            .blocks_per_visit = 32,
            .max_seq_len = 256,
            .max_active_seqs = 2,
            .max_snapshots = 0,
        }, p3_k, bk, null);
        defer base_eng.deinit();
        base_cold_toks = try collectInkling2Tokens(allocator, &base_eng, prompt[0..1], 2);
        break :blk try collectInkling2Tokens(allocator, &base_eng, &prompt, gen_len);
    };
    defer allocator.free(base_cold_toks);
    defer allocator.free(base_toks);

    // 2. 3-tier MoE offload (256 MiB VRAM -> ~8 slots/layer, 700 MiB RAM -> partial layer cache, Disk backing) + lookahead
    var off_eng = try inkling2_engine.ContinuousBatchEngine.initWithConfig(allocator, device, q, mem_kind, .{
        .enable_megakernel = true,
        .prefill_chunk = 64,
        .blocks_per_visit = 32,
        .max_seq_len = 256,
        .max_active_seqs = 2,
        .max_snapshots = 0,
        .moe_offload_vram_mb = 256,
        .moe_offload_ram_mb = 700,
        .moe_offload_disk_path = ink_disk_path,
        .moe_lookahead = true,
    }, p3_k, bk, null);
    defer off_eng.deinit();

    if (off_eng.enable_megakernel or off_eng.m.expert_pager == null) {
        try out.print("[FAIL] inkling2_moe_offload_setup: megakernel={} pager={}\n", .{
            off_eng.enable_megakernel,
            off_eng.m.expert_pager != null,
        });
        return error.VerificationFailed;
    }

    const kv_free_start = off_eng.m.pager.freeBlocksRemaining(5);
    // Exercise cold M=1 lookahead H2D prefetching on empty VRAM pools first, then the 12-token prompt.
    const off_cold_toks = try collectInkling2Tokens(allocator, &off_eng, prompt[0..1], 2);
    defer allocator.free(off_cold_toks);
    const off_toks = try collectInkling2Tokens(allocator, &off_eng, &prompt, gen_len);
    defer allocator.free(off_toks);

    off_eng.clearRadixCache();
    const kv_free_end = off_eng.m.pager.freeBlocksRemaining(5);
    if (kv_free_end != kv_free_start) {
        try out.print("[FAIL] inkling2_moe_offload_kv_leak: start={d} end={d}\n", .{ kv_free_start, kv_free_end });
        return error.VerificationFailed;
    }

    if (!std.mem.eql(u32, off_cold_toks, base_cold_toks) or !std.mem.eql(u32, off_toks, base_toks)) {
        try out.print("[FAIL] inkling2_moe_offload_parity: cold={any}/{any} got={any} expected={any}\n", .{
            off_cold_toks, base_cold_toks, off_toks, base_toks,
        });
        return error.VerificationFailed;
    }

    const ep = &off_eng.m.expert_pager.?;
    // Force SLRU eviction + disk reload across remaining layer-0 experts, then re-verify clean unpinning.
    const half_other = [_]u32{ 8, 9, 10, 11, 12, 13, 14, 15 };
    const half_first = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    try ep.prepareLayerExperts(0, &half_other, q);
    try ep.prepareLayerExperts(0, &half_first, q);
    ep.unpinAllLayers();

    const st = ep.snapshotStats();
    if (st.evictions_dirty_d2h != 0 or st.misses_h2d == 0 or st.bytes_disk_read == 0 or st.evictions_clean == 0 or st.lookahead_prefetches == 0) {
        try out.print(
            "[FAIL] inkling2_moe_offload_stats: dirty_d2h={d} misses_h2d={d} disk_read={d} evict_clean={d} lookahead_pref={d}\n",
            .{ st.evictions_dirty_d2h, st.misses_h2d, st.bytes_disk_read, st.evictions_clean, st.lookahead_prefetches },
        );
        return error.VerificationFailed;
    }

    try out.print(
        "[PASS] inkling2_moe_offload_3tier (tokens={d}/{d} parity=exact, hits={d}, misses_h2d={d}, lookahead_pref={d}, lookahead_hits={d}, evict_clean={d}, bytes_disk_read={d}, kv_leaks=0)\n",
        .{ off_toks.len, base_toks.len, st.hits_vram, st.misses_h2d, st.lookahead_prefetches, st.lookahead_hits, st.evictions_clean, st.bytes_disk_read },
    );
}
