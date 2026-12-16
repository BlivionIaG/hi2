//! No-Python conformance: Metal batch words must decode to the batch q output.
const std = @import("std");
const v6 = @import("hi2_v6");

extern fn kir_metal_encode_batch(
    msl_path: [*:0]const u8,
    src: [*]const f32,
    n_tiles: u32,
    ks: u32,
    nw: u32,
    q: [*]i8,
    words: [*]u32,
    err: [*]u8,
    err_cap: usize,
) c_int;

test "metal u24 k=10 and k=12 words decode to q" {
    const alloc = std.testing.allocator;
    const path_z = std.c.getenv("HI2_METAL_MSL") orelse return error.MissingMslPath;
    const f1_z = std.c.getenv("HI2_METAL_F1_MSL") orelse path_z;
    const base_path = std.mem.span(path_z);
    const f1_path = std.mem.span(f1_z);
    var targets: [256]f32 = undefined;
    for (&targets, 0..) |*x, i| {
        const fi: f64 = @floatFromInt(i);
        x.* = @floatCast(@sin(fi * 0.13) * 4.0 + @cos(fi * 0.031) * 2.0);
    }
    for ([_]struct { ks: u32, nw: u32, cid: u8 }{
        .{ .ks = 10, .nw = 20, .cid = 2 },
        .{ .ks = 12, .nw = 24, .cid = 8 },
        .{ .ks = 7, .nw = 22, .cid = 5 },
    }) |cfg| {
        var q: [256]i8 = undefined;
        var words: [24]u32 = undefined;
        var err_buf: [512]u8 = undefined;
        err_buf[0] = 0;
        const use_path = if (cfg.cid == 5) f1_path else base_path;
        const rc = kir_metal_encode_batch(
            use_path.ptr,
            &targets,
            1,
            cfg.ks,
            cfg.nw,
            &q,
            &words,
            err_buf[0..].ptr,
            err_buf.len,
        );
        try std.testing.expectEqual(@as(c_int, 0), rc);
        const tile_off = [_]u32{ 0, cfg.nw };
        const tile_id = [_]u8{cfg.cid};
        const decoded = try v6.decodeTilesV6(
            alloc,
            words[0..cfg.nw],
            &tile_off,
            &tile_id,
            16,
            16,
            null,
            null,
            true,
        );
        defer alloc.free(decoded);
        try std.testing.expectEqualSlices(i8, &q, decoded);
    }
}
