//! Per-layer parity of the hix2 LFM3 vision tower + projector against `tools/lfm3/golden_vision.py` (fp32 HF, CPU).
//! Run: `hix2 --gpu N --pack-file P --vision-golden-dir D --test-lfm3`.
const std = @import("std");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const golden = @import("golden_test.zig");
const vision = @import("vision.zig");
const prep = @import("image_prep.zig");
const mm = @import("../../server/multimodal_decode.zig");

const Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    base: hal.GpuBuf,
    dir: []const u8,
    io: std.Io,
    out: *std.Io.Writer,
    worst: f64 = 0,
};

fn compare(c: *Ctx, name: []const u8, va: u64, ref: []const f32) !f64 {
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

fn onLayer(ctx: *anyopaque, layer: u32, h_va: u64, n: u32) anyerror!void {
    const c: *Ctx = @ptrCast(@alignCast(ctx));
    var pb: [512]u8 = undefined;
    const path = if (layer == 0)
        try std.fmt.bufPrint(&pb, "{s}/v_embed.npy", .{c.dir})
    else
        try std.fmt.bufPrint(&pb, "{s}/v_layer{d:0>2}.npy", .{ c.dir, layer - 1 });
    const ref = try golden.readNpy(f32, c.allocator, c.io, path);
    defer c.allocator.free(ref);
    if (ref.len != @as(usize, n) * vision.hidden) return error.BadGoldenShape;
    var nb: [32]u8 = undefined;
    const r = try compare(c, try std.fmt.bufPrint(&nb, "layer {d:0>2}", .{layer}), h_va, ref);
    c.worst = @max(c.worst, r);
}

pub fn runVisionGolden(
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
    const pix = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/pixel_values.npy", .{dir}));
    defer allocator.free(pix);
    const grid = try golden.readNpy(i64, allocator, io, try std.fmt.bufPrint(&pb, "{s}/grid_thw.npy", .{dir}));
    defer allocator.free(grid);
    const gh: u32 = @intCast(grid[1]);
    const gw: u32 = @intCast(grid[2]);
    const N = gh * gw;
    if (pix.len != @as(usize, N) * vision.patch_dim) return error.BadGoldenShape;
    const px16 = try allocator.alloc(u16, pix.len);
    defer allocator.free(px16);
    for (pix, px16) |f, *o| o.* = @bitCast(@as(f16, @floatCast(f)));

    // CPU preprocessing parity (resize within 1 level, patch layout) against the HF processor output.
    {
        const ppm = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&pb, "{s}/image.ppm", .{dir}), allocator, .limited(1 << 28));
        defer allocator.free(ppm);
        var img = try mm.decodeImageBytes(allocator, ppm);
        defer img.deinit();
        const want = try golden.readNpy(u8, allocator, io, try std.fmt.bufPrint(&pb, "{s}/resized_rgb_u8.npy", .{dir}));
        defer allocator.free(want);
        const sz = try prep.smartResize(img.height, img.width);
        const rs = try prep.resizeBicubic(allocator, img.rgb, img.width, img.height, sz.w, sz.h);
        defer allocator.free(rs);
        if (rs.len != want.len) return error.BadGoldenShape;
        var maxd: u32 = 0;
        var sumd: u64 = 0;
        for (rs, want) |a, b| {
            const d: u32 = if (a > b) a - b else b - a;
            maxd = @max(maxd, d);
            sumd += d;
        }
        const pat = try prep.patchify(allocator, want, sz.w, sz.h);
        defer allocator.free(pat.pixels);
        var bad: usize = 0;
        for (pat.pixels, px16) |a, b| bad += @intFromBool(a != b);
        try out.print("[lfm3-prep] resize {d}x{d} -> {d}x{d}: max diff {d}, mean {d:.4}; patchify of golden resize: {d} of {d} values differ\n", .{ img.width, img.height, sz.w, sz.h, maxd, @as(f64, @floatFromInt(sumd)) / @as(f64, @floatFromInt(rs.len)), bad, px16.len });
        if (maxd > 2 or bad != 0) return error.PrepParityFailed;
    }

    var arena = try arena_mod.VramArena.init(device, 0, vision.Vision.weights_bytes + vision.Vision.bytes(N) + 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    var v = try vision.Vision.init(allocator, io, device, q, sig, hsaco_dir, &arena, &pack, N);
    try out.print("[lfm3-vision] grid {d}x{d} ({d} patches), arena {d:.2} GiB\n", .{ gh, gw, N, @as(f64, @floatFromInt(arena.usedBytes())) / (1024.0 * 1024.0 * 1024.0) });
    var ctx = Ctx{ .allocator = allocator, .device = device, .base = arena.buf, .dir = dir, .io = io, .out = out };
    const out_va = try v.encode(px16, gh, gw, 1, .{ .ctx = &ctx, .on_layer = onLayer });
    const ref = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/v_proj.npy", .{dir}));
    defer allocator.free(ref);
    const r = try compare(&ctx, "projector", out_va, ref);
    // bf16 reference floor is ~4e-2 at the last layer / projector; fp16 should be well inside it.
    // GPU preprocessing (resize + patchify kernels) from the raw RGB image must land inside the same floor.
    {
        const ppm = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.bufPrint(&pb, "{s}/image.ppm", .{dir}), allocator, .limited(1 << 28));
        defer allocator.free(ppm);
        var img = try mm.decodeImageBytes(allocator, ppm);
        defer img.deinit();
        const sz = try prep.smartResize(img.height, img.width);
        const gva = try v.encodeImage(.{ .rgb = img.rgb }, img.width, img.height, sz);
        const got = try allocator.alloc(u16, px16.len);
        defer allocator.free(got);
        try device.copyD2H(std.mem.sliceAsBytes(got), arena.buf, @intCast(v.px - arena.buf.va));
        var nbad: usize = 0;
        var maxd: f32 = 0;
        for (got, px16) |a, b| {
            const d = @abs(@as(f32, @floatCast(@as(f16, @bitCast(a)))) - @as(f32, @floatCast(@as(f16, @bitCast(b)))));
            if (d > 0) nbad += 1;
            maxd = @max(maxd, d);
        }
        try out.print("  GPU patches vs golden pixel_values: {d} of {d} differ, max |diff| {d:.4} (1 u8 level = 0.0078)\n", .{ nbad, px16.len, maxd });
        const rg = try compare(&ctx, "projector (GPU preprocess)", gva, ref);
        if (rg >= 0.04) return error.VisionParityFailed;
    }
    if (ctx.worst < 0.04 and r < 0.04) {
        try out.print("[PASS] lfm3_vision: worst layer rel_l2={e:.3}, projector rel_l2={e:.3}\n", .{ ctx.worst, r });
    } else {
        try out.print("[FAIL] lfm3_vision: worst layer rel_l2={e:.3}, projector rel_l2={e:.3}\n", .{ ctx.worst, r });
        return error.VisionParityFailed;
    }
}

/// Video parity against `hf_video.py` output (HF fp32 processor + `get_video_features`): the tower on HF's own patches
/// (temporal slot layout) and the GPU pair path (two source frames per group) must both land inside the bf16 floor.
pub fn runVideoGolden(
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
    const pix = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/pixel_values_videos.npy", .{dir}));
    defer allocator.free(pix);
    const grid = try golden.readNpy(i64, allocator, io, try std.fmt.bufPrint(&pb, "{s}/video_grid_thw.npy", .{dir}));
    defer allocator.free(grid);
    const ref = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/video_embed.npy", .{dir}));
    defer allocator.free(ref);
    const src = try golden.readNpy(u8, allocator, io, try std.fmt.bufPrint(&pb, "{s}/src_frames_u8.npy", .{dir}));
    defer allocator.free(src);
    const hw = try golden.readNpy(i64, allocator, io, try std.fmt.bufPrint(&pb, "{s}/src_hw.npy", .{dir}));
    defer allocator.free(hw);
    const sh: u32 = @intCast(hw[0]);
    const sw: u32 = @intCast(hw[1]);
    const gt: u32 = @intCast(grid[0]);
    const gh: u32 = @intCast(grid[1]);
    const gw: u32 = @intCast(grid[2]);
    const N = gh * gw;
    const M = N / 4;
    if (pix.len != @as(usize, gt) * N * vision.patch_dim or ref.len != @as(usize, gt) * M * vision.out_dim) return error.BadGoldenShape;
    const frame_bytes = src.len / (2 * gt);
    if (frame_bytes != @as(usize, sh) * sw * 3) return error.BadGoldenShape;
    const px16 = try allocator.alloc(u16, pix.len);
    defer allocator.free(px16);
    for (pix, px16) |f, *o| o.* = @bitCast(@as(f16, @floatCast(f)));

    var arena = try arena_mod.VramArena.init(device, 0, vision.Vision.weights_bytes + vision.Vision.bytes(N) + 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer pack.deinit();
    var v = try vision.Vision.init(allocator, io, device, q, sig, hsaco_dir, &arena, &pack, N);
    var ctx = Ctx{ .allocator = allocator, .device = device, .base = arena.buf, .dir = dir, .io = io, .out = out };
    var worst_a: f64 = 0;
    var worst_b: f64 = 0;
    for (0..gt) |g| {
        const rows = ref[g * M * vision.out_dim .. (g + 1) * M * vision.out_dim];
        var nb: [48]u8 = undefined;
        const va = try v.encode(px16[g * N * vision.patch_dim .. (g + 1) * N * vision.patch_dim], gh, gw, 1, null);
        worst_a = @max(worst_a, try compare(&ctx, try std.fmt.bufPrint(&nb, "group {d} tower (HF patches)", .{g}), va, rows));

        // pair path: sampled source frames 2g and 2g+1 through the GPU resize into temporal slots 0 and 1
        const fa = src[(2 * g) * frame_bytes .. (2 * g + 1) * frame_bytes];
        const fb = src[(2 * g + 1) * frame_bytes .. (2 * g + 2) * frame_bytes];
        const B = struct {
            frame: vision.Vision.Frame,
            fn next(p: *anyopaque) anyerror!vision.Vision.Frame {
                const s: *@This() = @ptrCast(@alignCast(p));
                return s.frame;
            }
        };
        var bctx = B{ .frame = .{ .src = .{ .rgb = fb }, .width = sw, .height = sh } };
        const sz = try prep.smartResize(sh, sw);
        if (sz.h / 16 != gh or sz.w / 16 != gw) return error.BadGoldenShape;
        const pv = try v.encodePair(.{ .src = .{ .rgb = fa }, .width = sw, .height = sh }, sz, &bctx, B.next);
        {
            const got = try allocator.alloc(u16, N * vision.patch_dim);
            defer allocator.free(got);
            try device.copyD2H(std.mem.sliceAsBytes(got), arena.buf, @intCast(v.px - arena.buf.va));
            const want = px16[g * N * vision.patch_dim .. (g + 1) * N * vision.patch_dim];
            var slot_bad = [_]usize{ 0, 0 };
            var maxd: f32 = 0;
            for (got, want, 0..) |a, b, i| {
                const d = @abs(@as(f32, @floatCast(@as(f16, @bitCast(a)))) - @as(f32, @floatCast(@as(f16, @bitCast(b)))));
                if (d > 0.02) slot_bad[(i / 256) & 1] += 1;
                maxd = @max(maxd, d);
            }
            try out.print("  group {d} patches vs HF: slot0 {d}, slot1 {d} values differ >0.02 (of {d}), max {d:.3}\n", .{ g, slot_bad[0], slot_bad[1], got.len / 2, maxd });
        }
        worst_b = @max(worst_b, try compare(&ctx, try std.fmt.bufPrint(&nb, "group {d} pair (GPU preprocess)", .{g}), pv, rows));
    }
    if (worst_a < 0.04 and worst_b < 0.04) {
        try out.print("[PASS] lfm3_video: tower rel_l2={e:.3}, GPU pair path rel_l2={e:.3}\n", .{ worst_a, worst_b });
    } else {
        try out.print("[FAIL] lfm3_video: tower rel_l2={e:.3}, GPU pair path rel_l2={e:.3}\n", .{ worst_a, worst_b });
        return error.VideoParityFailed;
    }
}
