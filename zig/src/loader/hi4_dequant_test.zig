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
