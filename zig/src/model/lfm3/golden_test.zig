//! Per-layer parity of the hix2 LFM3 text backbone against the HF reference activations dumped by
//! `tools/lfm3/golden_text.py` (fp32, CPU). Run: `hix2 --gpu N --pack-file <lfm3.hix2pack> --golden-dir <dir> --test-lfm3`.
const std = @import("std");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

/// Minimal .npy (v1/v2, C-order, little endian) reader for `<f4` / `<i8` arrays.
pub fn readNpy(comptime T: type, allocator: std.mem.Allocator, io: std.Io, path: []const u8) ![]T {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1 << 31));
    defer allocator.free(raw);
    if (raw.len < 12 or !std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.BadNpy;
    const major = raw[6];
    const hlen: usize = if (major == 1) std.mem.readInt(u16, raw[8..10], .little) else std.mem.readInt(u32, raw[8..12], .little);
    const off: usize = (if (major == 1) @as(usize, 10) else 12) + hlen;
    const header = raw[(if (major == 1) @as(usize, 10) else 12)..off];
    const want = if (T == f32) "'<f4'" else if (T == u8) "'|u1'" else if (T == i32) "'<i4'" else "'<i8'";
    if (std.mem.indexOf(u8, header, want) == null) return error.BadNpyDType;
    if (std.mem.indexOf(u8, header, "'fortran_order': False") == null) return error.BadNpyOrder;
    const body = raw[off..];
    const n = body.len / @sizeOf(T);
    const out = try allocator.alloc(T, n);
    @memcpy(std.mem.sliceAsBytes(out), body[0 .. n * @sizeOf(T)]);
    return out;
}

const Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    base: hal.GpuBuf,
    golden: []const []f32, // h00..h24
    ref64: []f64,
    got: []u16,
    worst: f64 = 0,
    out: *std.Io.Writer,
    rn: *runner.Runner,
};

fn stat(c: *Ctx, h_va: u64, m: u32, ref: []const f32) !util.common.ErrorStats {
    const n: usize = @as(usize, m) * C.hidden;
    try c.device.copyD2H(std.mem.sliceAsBytes(c.got[0..n]), c.base, @intCast(h_va - c.base.va));
    for (0..n) |i| c.ref64[i] = ref[i];
    return util.common.compareF16VsF64(c.got[0..n], c.ref64[0..n]);
}

fn onLayer(ctx: *anyopaque, layer: u32, h_va: u64, m: u32) anyerror!void {
    const c: *Ctx = @ptrCast(@alignCast(ctx));
    const ref = c.golden[layer + 1];
    // HF's last hidden state is after the final norm (`embedding_norm`).
    const last = layer == C.layers - 1;
    var eval_va = h_va;
    if (last) {
        try c.rn.finalNorm(h_va, c.rn.t1, m);
        eval_va = c.rn.t1;
    }
    const st = try stat(c, eval_va, m, ref);
    try c.out.print("  layer {d:>2} {s:<12} rel_l2={e:.3} max_abs={e:.3} ref_max={e:.2}{s}\n", .{ layer, @tagName(C.kinds[layer]), st.rel_l2, st.max_abs, st.ref_max_abs, if (last) " (after final norm)" else "" });
    if (st.rel_l2 > c.worst) c.worst = st.rel_l2;
}

pub fn runGolden(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    golden_dir: []const u8,
    out: *std.Io.Writer,
) !void {
    var pbuf: [512]u8 = undefined;
    const ids = try readNpy(i64, allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/ids.npy", .{golden_dir}));
    defer allocator.free(ids);
    const T: u32 = @intCast(ids.len);
    const golden = try allocator.alloc([]f32, C.layers + 1);
    defer allocator.free(golden);
    var loaded: usize = 0;
    defer for (golden[0..loaded]) |g| allocator.free(g);
    for (0..C.layers + 1) |i| {
        golden[i] = try readNpy(f32, allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/h{d:0>2}.npy", .{ golden_dir, i }));
        loaded += 1;
        if (golden[i].len != @as(usize, T) * C.hidden) return error.BadGoldenShape;
    }
    const logits_ref = try readNpy(f32, allocator, io, try std.fmt.bufPrint(&pbuf, "{s}/logits_last.npy", .{golden_dir}));
    defer allocator.free(logits_ref);

    const k = try runner.loadKernels(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 5 * 1024 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    const w = try runner.loadWeights(allocator, device, &arena, &pack);
    var rn = try runner.Runner.init(allocator, device, q, sig, k, w, &arena, T, 4);
    defer rn.deinit();
    const st = try runner.SeqState.init(allocator, device, &arena, 2048);
    try out.print("[lfm3-golden] {d} tokens, weights+state {d:.2} GiB\n", .{ T, @as(f64, @floatFromInt(arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0) });

    // Device embedding gather -> h
    const h_slice = try arena.alloc(@as(usize, T) * C.hidden * 2, 256);
    const ids32 = try allocator.alloc(u32, T);
    defer allocator.free(ids32);
    for (ids, ids32) |id, *o| o.* = @intCast(id);
    try rn.embed(&arena, ids32, h_slice.va);
    try rn.sync();

    var ctx = Ctx{
        .allocator = allocator,
        .device = device,
        .base = arena.buf,
        .golden = golden,
        .ref64 = try allocator.alloc(f64, @as(usize, T) * C.hidden),
        .got = try allocator.alloc(u16, @as(usize, T) * C.hidden),
        .out = out,
        .rn = &rn,
    };
    defer allocator.free(ctx.ref64);
    defer allocator.free(ctx.got);

    const emb = try stat(&ctx, h_slice.va, T, golden[0]);
    try out.print("  embeddings rel_l2={e:.3} max_abs={e:.3}\n", .{ emb.rel_l2, emb.max_abs });

    try rn.forward(&st, h_slice.va, T, 0, .{ .ctx = &ctx, .on_layer = onLayer });

    const logits_va = (try arena.alloc(@as(usize, C.vocab_size) * 4, 256)).va;
    try rn.logitsLast(h_slice.va, T, logits_va);
    const logits = try allocator.alloc(f32, C.vocab_size);
    defer allocator.free(logits);
    try device.copyD2H(std.mem.sliceAsBytes(logits), arena.buf, @intCast(logits_va - arena.buf.va));
    const lr = try allocator.alloc(f64, C.vocab_size);
    defer allocator.free(lr);
    for (lr, 0..) |*v, i| v.* = logits_ref[i];
    const ls = util.common.compareF32VsF64(logits, lr);
    var am_got: usize = 0;
    var am_ref: usize = 0;
    for (0..C.vocab_size) |i| {
        if (logits[i] > logits[am_got]) am_got = i;
        if (logits_ref[i] > logits_ref[am_ref]) am_ref = i;
    }
    try out.print("  logits(last) rel_l2={e:.3} max_abs={e:.3} argmax got={d} ref={d}\n", .{ ls.rel_l2, ls.max_abs, am_got, am_ref });
    try out.flush();
    if (am_got != am_ref) {
        try out.print("[FAIL] lfm3_golden: argmax mismatch\n", .{});
        return error.VerificationFailed;
    }
    if (ctx.worst > 0.1) {
        try out.print("[FAIL] lfm3_golden: worst layer rel_l2={e:.3} > 0.1\n", .{ctx.worst});
        return error.VerificationFailed;
    }

    if (rn.mega_enabled and T > 1) {
        const pre_len: u32 = T - 1;
        const last_tok: u32 = ids32[T - 1];
        const st_b1 = try runner.SeqState.init(allocator, device, &arena, 2048);
        const h_pre = try arena.alloc(@as(usize, pre_len) * C.hidden * 2, 256);
        try rn.embed(&arena, ids32[0..pre_len], h_pre.va);
        try rn.forward(&st_b1, h_pre.va, pre_len, 0, null);

        const h_one = try arena.alloc(@as(usize, C.hidden) * 2, 256);
        var b1_out: [1]u32 = .{0};
        try rn.decodeMegaStep(
            &.{.{ .st = &st_b1, .start_pos = pre_len, .rows = 1 }},
            h_one.va,
            &.{last_tok},
            1,
            &.{.{}},
            &.{0.0},
            &b1_out,
        );
        try out.print("  mega B=1 argmax got={d} ref={d}\n", .{ b1_out[0], am_ref });
        if (b1_out[0] != am_ref) {
            try out.print("[FAIL] lfm3_golden: mega B=1 argmax mismatch\n", .{});
            return error.VerificationFailed;
        }

        // B=4 batched megakernel parity: mixed embed_mask (slots 0,2 embedded by kernel; 1,3 pre-embedded) + logits check
        var sts: [4]runner.SeqState = undefined;
        var refs4: [4]runner.SeqRef = undefined;
        for (0..4) |bi| {
            sts[bi] = try runner.SeqState.init(allocator, device, &arena, 2048);
            try rn.embed(&arena, ids32[0..pre_len], h_pre.va);
            try rn.forward(&sts[bi], h_pre.va, pre_len, 0, null);
            refs4[bi] = .{ .st = &sts[bi], .start_pos = pre_len, .rows = 1 };
        }
        const h4 = try arena.alloc(@as(usize, 4) * C.hidden * 2, 256);
        try rn.embed(&arena, &.{last_tok}, h4.va + @as(u64, C.hidden) * 2);
        try rn.embed(&arena, &.{last_tok}, h4.va + @as(u64, 3) * C.hidden * 2);
        try rn.sync();
        const toks4 = [_]u32{ last_tok, 0, last_tok, 0 };
        const sps4 = [_]util.sampling.SamplingParams{
            .{ .temperature = 1.0, .top_k = 1 },
            .{ .temperature = 1.0, .top_k = 1 },
            .{ .temperature = 1.0, .top_k = 1 },
            .{ .temperature = 1.0, .top_k = 1 },
        };
        const rand4 = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
        var b4_out: [4]u32 = .{ 0, 0, 0, 0 };
        try rn.decodeMegaStep(&refs4, h4.va, &toks4, 0b0101, &sps4, &rand4, &b4_out);
        for (0..4) |bi| {
            try device.copyD2H(
                std.mem.sliceAsBytes(logits),
                arena.buf,
                @intCast((rn.logits + @as(u64, bi) * C.vocab_size * 4) - arena.buf.va),
            );
            const b4_ls = util.common.compareF32VsF64(logits, lr);
            try out.print("  mega B=4[{d}] argmax={d} logits rel_l2={e:.3}\n", .{ bi, b4_out[bi], b4_ls.rel_l2 });
            if (b4_out[bi] != am_ref or b4_ls.rel_l2 > 0.05) {
                try out.print("[FAIL] lfm3_golden: mega B=4[{d}] mismatch\n", .{bi});
                return error.VerificationFailed;
            }
        }
    }
    try out.print("[PASS] lfm3_golden: 24 layers, worst rel_l2={e:.3}, argmax matches HF ({d})\n", .{ ctx.worst, am_got });
}
