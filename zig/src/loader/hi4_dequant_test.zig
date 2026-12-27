const std = @import("std");
const hi4 = @import("hi4_dequant.zig");

fn f16At(bytes: []const u8, idx: usize) f32 {
    const bits = std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little);
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

test "hi4 dequant matches the python reference fixture" {
    const parts = hi4.Parts{
        .weight = @embedFile("hi4_fixture/hi4_weight.bin"),
        .row_scale = @embedFile("hi4_fixture/hi4_row_scale.bin"),
        .group_scale = @embedFile("hi4_fixture/hi4_group_scale.bin"),
        .rot_signs = @embedFile("hi4_fixture/hi4_rot_signs.bin"),
        .esc_rows = @embedFile("hi4_fixture/hi4_esc_rows.bin"),
        .esc_weight8 = @embedFile("hi4_fixture/hi4_esc_weight8.bin"),
        .esc_cols = @embedFile("hi4_fixture/hi4_esc_cols.bin"),
        .esc_col_weight8 = @embedFile("hi4_fixture/hi4_esc_col_weight8.bin"),
        .esc_col_scale = @embedFile("hi4_fixture/hi4_esc_col_scale.bin"),
    };
    const out = try hi4.dequantize(std.testing.allocator, .{
        .rows = 8,
        .cols = 128,
        .group = 32,
        .rotation = true,
    }, parts);
    defer std.testing.allocator.free(out);
    const expected = @embedFile("hi4_fixture/expected_f16.bin");
    try std.testing.expectEqual(expected.len, out.len);
    var max_abs: f32 = 0;
    for (0..8 * 128) |i| {
        const d = @abs(f16At(out, i) - f16At(expected, i));
        if (d > max_abs) max_abs = d;
    }
    std.debug.print("hi4 fixture max |diff| = {d}\n", .{max_abs});
    try std.testing.expect(max_abs <= 2e-3);
}

test "e4m3 decode covers subnormal, max finite and nan" {
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), hi4.e4m3ToF32(0), 0.0);
    try std.testing.expectApproxEqAbs(@as(f32, 0.001953125), hi4.e4m3ToF32(0x01), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f32, 448.0), hi4.e4m3ToF32(0x7E), 1e-4);
    try std.testing.expect(std.math.isNan(hi4.e4m3ToF32(0x7F)));
}

test "hi4-v2 midrise16, had_block in {32,64,128}, and pre-FWHT esc_cols overwrite" {
    const alloc = std.testing.allocator;
    const rows: usize = 2;
    const cols: usize = 128;
    const group: usize = 32;
    const wpr = cols / 8;

    // Pack all q = 0 nibbles -> midrise16 value = 0.5, twos16 value = 0.0.
    const w_bytes = try alloc.alloc(u8, rows * wpr * 4);
    defer alloc.free(w_bytes);
    @memset(w_bytes, 0);

    var s1_bytes: [rows * 2]u8 = undefined;
    for (0..rows) |r| {
        const h: f16 = 1.0;
        std.mem.writeInt(u16, s1_bytes[r * 2 ..][0..2], @bitCast(h), .little);
    }
    var s2_bytes: [rows * (cols / group)]u8 = undefined;
    @memset(&s2_bytes, 0x38); // E4M3 1.0 (exp=7, mant=0)

    var signs: [cols]i8 = undefined;
    @memset(&signs, 1);

    // Pre-FWHT outlier column at index 5 with exact overwrite value = 100 * 0.5 = 50.0.
    var esc_cols: [4]u8 = undefined;
    std.mem.writeInt(i32, &esc_cols, 5, .little);
    var esc_cw8: [rows]u8 = .{ 100, @bitCast(@as(i8, -80)) };
    var esc_cs: [2]u8 = undefined;
    std.mem.writeInt(u16, &esc_cs, @bitCast(@as(f16, 0.5)), .little);

    const parts: hi4.Parts = .{
        .weight = w_bytes,
        .row_scale = &s1_bytes,
        .group_scale = &s2_bytes,
        .rot_signs = std.mem.sliceAsBytes(&signs),
        .esc_cols = &esc_cols,
        .esc_col_weight8 = &esc_cw8,
        .esc_col_scale = &esc_cs,
    };

    for ([_]usize{ 32, 64, 128 }) |hb| {
        const out_v2 = try hi4.dequantize(alloc, .{
            .rows = rows,
            .cols = cols,
            .group = group,
            .rotation = true,
            .version = .v2,
            .had_block = hb,
            .midrise16 = true,
        }, parts);
        defer alloc.free(out_v2);

        // Pre-FWHT overwrite must be exact at col 5 without FWHT leakage.
        try std.testing.expectApproxEqAbs(@as(f32, 50.0), f16At(out_v2, 0 * cols + 5), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, -40.0), f16At(out_v2, 1 * cols + 5), 1e-3);

        // FWHT of constant 0.5 vector places 0.5 * sqrt(hb) at DC index 0 of each block
        // and 0 at non-DC indices.
        const expected_dc = 0.5 * @sqrt(@as(f32, @floatFromInt(hb)));
        try std.testing.expectApproxEqAbs(expected_dc, f16At(out_v2, 0), 1e-2);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), f16At(out_v2, 1), 1e-3);
    }

    // Unsupported had_block rejected cleanly.
    try std.testing.expectError(error.InvalidHi4HadBlock, hi4.dequantize(alloc, .{
        .rows = rows,
        .cols = cols,
        .group = group,
        .rotation = true,
        .version = .v2,
        .had_block = 48,
    }, parts));

    // Omitted midrise16 defaults to true on v2, while explicit midrise16 = false
    // honors twos16 decoding (q = 0 -> 0.0, preserving pre-FWHT esc_cols overwrite).
    const out_v2_default = try hi4.dequantize(alloc, .{
        .rows = rows,
        .cols = cols,
        .group = group,
        .rotation = true,
        .version = .v2,
        .had_block = 64,
    }, parts);
    defer alloc.free(out_v2_default);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5 * @sqrt(@as(f32, 64.0))), f16At(out_v2_default, 0), 1e-2);

    const out_v2_twos = try hi4.dequantize(alloc, .{
        .rows = rows,
        .cols = cols,
        .group = group,
        .rotation = true,
        .version = .v2,
        .had_block = 64,
        .midrise16 = false,
    }, parts);
    defer alloc.free(out_v2_twos);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), f16At(out_v2_twos, 0), 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), f16At(out_v2_twos, 0 * cols + 5), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, -40.0), f16At(out_v2_twos, 1 * cols + 5), 1e-3);
}
