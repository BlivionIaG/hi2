//! Parity of the hix2 LFM3 speech-out pieces against `tools/lfm3/golden_speech.py` (fp32 HF, CPU).
const std = @import("std");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const golden = @import("golden_test.zig");
const codec = @import("codec.zig");
const depth = @import("depth.zig");

const Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    base: hal.GpuBuf,
    dir: []const u8,
    io: std.Io,
    out: *std.Io.Writer,
    worst: f64 = 0,
};

fn compareDev(c: *Ctx, name: []const u8, va: u64, ref: []const f32) !f64 {
    const got = try c.allocator.alloc(u16, ref.len);
    defer c.allocator.free(got);
    const ref64 = try c.allocator.alloc(f64, ref.len);
    defer c.allocator.free(ref64);
    try c.device.copyD2H(std.mem.sliceAsBytes(got), c.base, @intCast(va - c.base.va));
    for (ref, ref64) |r, *o| o.* = r;
    const s = util.common.compareF16VsF64(got, ref64);
    try c.out.print("  {s}: rel_l2={e:.3} max_abs={e:.3}\n", .{ name, s.rel_l2, s.max_abs });
    return s.rel_l2;
}

fn onStage(ctx: *anyopaque, stage: u32, va: u64, tokens: u32) anyerror!void {
    const c: *Ctx = @ptrCast(@alignCast(ctx));
    _ = tokens;
    var pb: [512]u8 = undefined;
    const path = if (stage == 0)
        try std.fmt.bufPrint(&pb, "{s}/upsampled.npy", .{c.dir})
    else if (stage <= codec.layers)
        try std.fmt.bufPrint(&pb, "{s}/codec_layer{d:0>2}.npy", .{ c.dir, stage - 1 })
    else if (stage == codec.layers + 1)
        try std.fmt.bufPrint(&pb, "{s}/codec_final_norm.npy", .{c.dir})
    else
        try std.fmt.bufPrint(&pb, "{s}/codec_lin.npy", .{c.dir});
    const ref = try golden.readNpy(f32, c.allocator, c.io, path);
    defer c.allocator.free(ref);
    var nb: [32]u8 = undefined;
    const r = try compareDev(c, try std.fmt.bufPrint(&nb, "codec stage {d:0>2}", .{stage}), va, ref);
    c.worst = @max(c.worst, r);
}

fn depthGolden(c: *Ctx, allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal, hsaco_dir: []const u8, mem_kind: hal.MemKind, pack_path: []const u8, dir: []const u8, out: *std.Io.Writer) !void {
    var pb: [512]u8 = undefined;
    var arena = try arena_mod.VramArena.init(device, 0, depth.Depth.weights_bytes + depth.Depth.bytes() + 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    var d = try depth.Depth.init(allocator, io, device, q, sig, hsaco_dir, &arena, &pack);
    var dc = c.*;
    dc.base = arena.buf;
    const h0 = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/h0.npy", .{dir}));
    defer allocator.free(h0);
    const hb = try allocator.alloc(u16, h0.len);
    defer allocator.free(hb);
    for (h0, hb) |v, *o| o.* = codec.f32ToF16Bits(v);
    try device.copyH2D(arena.buf, @intCast(d.h_in - arena.buf.va), std.mem.sliceAsBytes(hb));
    const s_va = try d.prepare(d.h_in);
    try d.ops.sync();
    const s_ref = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/depth_s.npy", .{dir}));
    defer allocator.free(s_ref);
    var worst = try compareDev(&dc, "depth s", s_va, s_ref);
    for (0..depth.passes) |p| {
        const ci = try golden.readNpy(i32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/depth_codes_in_pass{d}.npy", .{ dir, p }));
        defer allocator.free(ci);
        const mk = try golden.readNpy(u8, allocator, io, try std.fmt.bufPrint(&pb, "{s}/depth_masked_pass{d}.npy", .{ dir, p }));
        defer allocator.free(mk);
        var codes: [depth.num_codebooks]i32 = undefined;
        for (0..depth.num_codebooks) |k| codes[k] = if (mk[k] != 0) -1 else ci[k];
        const lg = try d.pass(&codes);
        const ref = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/depth_logits_pass{d}.npy", .{ dir, p }));
        defer allocator.free(ref);
        var nb: [40]u8 = undefined;
        worst = @max(worst, try compareDev(&dc, try std.fmt.bufPrint(&nb, "depth logits pass {d}", .{p}), lg, ref));
    }
    // full frame at temperature 0 with the golden permutation
    const perm_i = try golden.readNpy(i32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/depth_perm.npy", .{dir}));
    defer allocator.free(perm_i);
    var perm: [depth.num_codebooks]u8 = undefined;
    for (perm_i, &perm) |v, *o| o.* = @intCast(v);
    const am = try golden.readNpy(i32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/depth_codes_argmax.npy", .{dir}));
    defer allocator.free(am);
    var got: [depth.num_codebooks]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(1);
    const hist = depth.History{};
    try d.frame(d.h_in, &perm, .{ .temperature = 0, .repetition_penalty = 1.0 }, &hist, prng.random(), &got);
    var same: usize = 0;
    for (got, am) |g, r| same += @intFromBool(@as(i32, g) == r);
    try out.print("  depth frame (argmax, golden perm): {d}/12 codes match\n", .{same});
    if (worst < 0.05 and same >= 11) {
        try out.print("[PASS] lfm3_speech depth: worst rel_l2={e:.3}, codes {d}/12\n", .{ worst, same });
    } else {
        try out.print("[FAIL] lfm3_speech depth: worst rel_l2={e:.3}, codes {d}/12\n", .{ worst, same });
        return error.SpeechParityFailed;
    }
}

pub fn runSpeechGolden(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    dir: []const u8,
    out: *std.Io.Writer,
) !void {
    var pb: [512]u8 = undefined;
    var arena = try arena_mod.VramArena.init(device, 0, codec.Codec.weights_bytes + codec.Codec.bytes() + 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    var cd = try codec.Codec.init(allocator, io, device, q, sig, hsaco_dir, &arena, &pack);
    const codes = try golden.readNpy(i32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/codes.npy", .{dir}));
    defer allocator.free(codes);
    const frames: u32 = @intCast(codes.len / codec.num_codebooks);
    var ctx = Ctx{ .allocator = allocator, .device = device, .base = arena.buf, .dir = dir, .io = io, .out = out };
    const spec_va = try cd.decodeSpectrum(allocator, codes, frames, .{ .ctx = &ctx, .on_stage = onStage });
    // iSTFT vs the reference waveform
    const T = frames * codec.tokens_per_frame;
    const spec = try allocator.alloc(u16, @as(usize, T) * codec.spec_dim);
    defer allocator.free(spec);
    try device.copyD2H(std.mem.sliceAsBytes(spec), arena.buf, @intCast(spec_va - arena.buf.va));
    const wav = try cd.istft(allocator, spec, T);
    defer allocator.free(wav);
    const ref = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/wav.npy", .{dir}));
    defer allocator.free(ref);
    if (ref.len != wav.len) {
        try out.print("[FAIL] lfm3_speech: wav length {d} vs reference {d}\n", .{ wav.len, ref.len });
        return error.SpeechParityFailed;
    }
    var num: f64 = 0;
    var den: f64 = 0;
    var maxd: f64 = 0;
    for (wav, ref) |a, b| {
        const d = @as(f64, a) - b;
        num += d * d;
        den += @as(f64, b) * b;
        maxd = @max(maxd, @abs(d));
    }
    const rel = @sqrt(num / den);
    try out.print("  waveform: rel_l2={e:.3} max_abs={e:.3} ({d} samples)\n", .{ rel, maxd, wav.len });
    if (ctx.worst < 0.05 and rel < 0.05) {
        try depthGolden(&ctx, allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, dir, out);
        try out.print("[PASS] lfm3_speech codec: worst stage rel_l2={e:.3}, waveform rel_l2={e:.3}\n", .{ ctx.worst, rel });
    } else {
        try out.print("[FAIL] lfm3_speech codec: worst stage rel_l2={e:.3}, waveform rel_l2={e:.3}\n", .{ ctx.worst, rel });
        return error.SpeechParityFailed;
    }
}
