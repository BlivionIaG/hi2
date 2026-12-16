//! LFM3 text-backbone prefill/decode timing (`hix2 bench lfm3 --model P [--prefill-len N] [--iters I] [--profile]`).
//! Reports best-of-N backbone prefill time and a single-token decode step at context = prefill length.
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

fn ms(io: std.Io, t0: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1.0e6;
}

pub fn runBench(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    tokens: u32,
    iters: u32,
    profile: bool,
    out: *std.Io.Writer,
) !void {
    const k = try runner.loadKernels(allocator, io, device, hsaco_dir);
    const arena_bytes: usize = 3584 * 1024 * 1024 +
        runner.Runner.bytes(tokens, 1) +
        runner.SeqState.bytes(tokens + 64) +
        @as(usize, tokens) * C.hidden * 2 +
        64 * 1024 * 1024;
    var arena = try arena_mod.VramArena.init(device, 0, arena_bytes, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    const w = try runner.loadWeights(allocator, device, &arena, &pack);
    var rn = try runner.Runner.init(allocator, device, q, sig, k, w, &arena, tokens, 1);
    defer rn.deinit();
    const st = try runner.SeqState.init(allocator, device, &arena, tokens + 64);
    const h = try arena.alloc(@as(usize, tokens) * C.hidden * 2, 256);
    const ids = try allocator.alloc(u32, tokens);
    defer allocator.free(ids);
    for (ids, 0..) |*id, t| id.* = @intCast((t * 7919 + 13) % C.vocab_size);
    try rn.embed(&arena, ids, h.va);
    try out.print("[lfm3-bench] weights+state {d:.2} GiB, {d} tokens\n", .{ @as(f64, @floatFromInt(arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0), tokens });

    try rn.forward(&st, h.va, tokens, 0, null); // warm-up
    var best: f64 = std.math.inf(f64);
    for (0..iters) |_| {
        try rn.embed(&arena, ids, h.va);
        const t0 = std.Io.Timestamp.now(io, .awake);
        try rn.forward(&st, h.va, tokens, 0, null);
        best = @min(best, ms(io, t0));
    }
    try out.print("  prefill {d} tok: {d:.1} ms  ({d:.0} tok/s)\n", .{ tokens, best, @as(f64, @floatFromInt(tokens)) * 1000.0 / best });
    var dbest: f64 = std.math.inf(f64);
    for (0..iters) |i| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        try rn.forward(&st, h.va, 1, tokens + @as(u32, @intCast(i % 32)), null);
        dbest = @min(dbest, ms(io, t0));
    }
    const w_gb: f64 = @as(f64, @floatFromInt(runner.Runner.layerWeightBytes())) / 1.0e9;
    try out.print("  decode step (ctx {d}): {d:.2} ms ({d:.1} tok/s, {d:.1} GB/s layer-w, backbone only)\n", .{ tokens, dbest, 1000.0 / dbest, w_gb / (dbest / 1000.0) });
    var e2e_best: f64 = std.math.inf(f64);
    const embed_gb: f64 = @as(f64, C.vocab_size) * C.hidden * 2.0 / 1.0e9;
    var sp_out: [1]u32 = undefined;
    for (0..iters) |i| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        const ref = [_]runner.SeqRef{.{ .st = &st, .start_pos = tokens + @as(u32, @intCast(i % 32)), .rows = 1 }};
        if (rn.mega_enabled) {
            try rn.decodeMegaStep(&ref, h.va, &.{0}, 0, &.{.{}}, &.{0.0}, &sp_out);
        } else {
            try rn.forwardBatchAsync(&ref, h.va, null);
            try rn.sampleRows(h.va, &.{.{}}, &.{0.0}, &sp_out);
        }
        e2e_best = @min(e2e_best, ms(io, t0));
    }
    try out.print("  decode e2e  (ctx {d}): {d:.2} ms ({d:.1} tok/s, {d:.1} GB/s w+lm_head)\n", .{ tokens, e2e_best, 1000.0 / e2e_best, (w_gb + embed_gb) / (e2e_best / 1000.0) });
    if (profile) {
        try rn.profileDecode(&st, h.va, tokens, out);
    }
    try out.flush();
}
