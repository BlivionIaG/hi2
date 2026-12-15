//! Stage-by-stage parity of the hix2 LFM3 audio encoder against `tools/lfm3/golden_audio.py` (fp32 HF, CPU).
//! Run: `hix2 --gpu N --pack-file P --audio-golden-dir D --test-lfm3`.
const std = @import("std");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const golden = @import("golden_test.zig");
const audio = @import("audio.zig");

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

fn onStage(ctx: *anyopaque, stage: u32, h_va: u64, n: u32) anyerror!void {
    const c: *Ctx = @ptrCast(@alignCast(ctx));
    var pb: [512]u8 = undefined;
    const path = if (stage == 0)
        try std.fmt.bufPrint(&pb, "{s}/a_down.npy", .{c.dir})
    else if (stage == audio.layers + 1)
        try std.fmt.bufPrint(&pb, "{s}/a_enc_out.npy", .{c.dir})
    else
        try std.fmt.bufPrint(&pb, "{s}/a_layer{d:0>2}.npy", .{ c.dir, stage - 1 });
    const ref = try golden.readNpy(f32, c.allocator, c.io, path);
    defer c.allocator.free(ref);
    if (ref.len != @as(usize, n) * audio.hidden) return error.BadGoldenShape;
    var nb: [32]u8 = undefined;
    const r = try compareDev(c, try std.fmt.bufPrint(&nb, "stage {d:0>2}", .{stage}), h_va, ref);
    c.worst = @max(c.worst, r);
}

fn onMel(ctx: *anyopaque, mel_va: u64, frames: u32) anyerror!void {
    const c: *Ctx = @ptrCast(@alignCast(ctx));
    var pb: [512]u8 = undefined;
    const ref = try golden.readNpy(f32, c.allocator, c.io, try std.fmt.bufPrint(&pb, "{s}/mel.npy", .{c.dir})); // [128, F]
    defer c.allocator.free(ref);
    if (ref.len != @as(usize, frames) * audio.n_mels) return error.BadGoldenShape;
    const tr = try c.allocator.alloc(f32, ref.len); // -> [F][128]
    defer c.allocator.free(tr);
    for (0..audio.n_mels) |m| for (0..frames) |t| {
        tr[t * audio.n_mels + m] = ref[m * frames + t];
    };
    _ = try compareDev(c, "mel", mel_va, tr);
}

pub fn runAudioGolden(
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
    // host tables vs the HF filterbank / window
    {
        const fb_ref = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/mel_fb.npy", .{dir})); // [201, 128]
        defer allocator.free(fb_ref);
        const fb = try allocator.alloc(f32, @as(usize, audio.n_mels) * audio.n_bins);
        defer allocator.free(fb);
        audio.buildMelFb(fb);
        var maxd: f32 = 0;
        for (0..audio.n_mels) |m| for (0..audio.n_bins) |b| {
            maxd = @max(maxd, @abs(fb[m * audio.n_bins + b] - fb_ref[b * audio.n_mels + m]));
        };
        try out.print("[lfm3-audio] mel filterbank max |diff| vs HF = {e:.3}\n", .{maxd});
        if (maxd > 1e-6) return error.AudioParityFailed;
    }
    const pcm = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/clip_f32.npy", .{dir}));
    defer allocator.free(pcm);

    var arena = try arena_mod.VramArena.init(device, 0, audio.Audio.weights_bytes + audio.Audio.bytes() + 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    var a = try audio.Audio.init(allocator, io, device, q, sig, hsaco_dir, &arena, &pack);
    defer a.deinit();
    try out.print("[lfm3-audio] {d} samples -> {d} frames -> {d} tokens, arena {d:.2} GiB\n", .{ pcm.len, audio.frameCount(pcm.len), audio.tokenCount(pcm.len), @as(f64, @floatFromInt(arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0) });
    var ctx = Ctx{ .allocator = allocator, .device = device, .base = arena.buf, .dir = dir, .io = io, .out = out };
    const out_va = try a.encode(allocator, pcm, .{ .ctx = &ctx, .on_stage = onStage, .on_mel = onMel });
    const ref = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/a_proj.npy", .{dir}));
    defer allocator.free(ref);
    const r = try compareDev(&ctx, "projector", out_va, ref);
    // bf16-vs-fp32 floor of the reference: layers 5.5e-3..1.1e-2, projector 1.1e-2.
    if (ctx.worst < 0.05 and r < 0.05) {
        try out.print("[PASS] lfm3_audio: worst stage rel_l2={e:.3}, projector rel_l2={e:.3}\n", .{ ctx.worst, r });
    } else {
        try out.print("[FAIL] lfm3_audio: worst stage rel_l2={e:.3}, projector rel_l2={e:.3}\n", .{ ctx.worst, r });
        return error.AudioParityFailed;
    }
}
