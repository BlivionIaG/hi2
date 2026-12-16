//! A8 activation simulation for LFM3 quality gating (`HIX2_A8_SIM=1`).
//!
//! Simulates the activation side of an A8 path without changing the matmul kernels: every
//! linear projection input `[tokens, k_cols]` is quantized per token to symmetric int8
//! (`scale = amax / 127`, round-to-nearest-even, clamped to `[-127, 127]`) and dequantized
//! back in place before the existing matmul consumes it.

const std = @import("std");

pub const qmax: f32 = 127.0;

/// True when the environment enables the A8 activation simulation for this process.
pub fn enabled() bool {
    const raw = std.c.getenv("HIX2_A8_SIM") orelse return false;
    return std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1");
}

/// Round to the nearest integer, with halfway cases resolved to the even neighbor.
fn roundEven(x: f32) f32 {
    const lo = @floor(x);
    const frac = x - lo;
    if (frac < 0.5) return lo;
    if (frac > 0.5) return lo + 1.0;
    return if (@mod(lo, 2.0) == 0.0) lo else lo + 1.0;
}

/// Quantize/dequantize one token row in place. A zero row stays exact zero.
pub fn quantizeDequantizeRow(comptime T: type, row: []T) void {
    comptime {
        if (T != f16 and T != f32) @compileError("a8_sim supports f16/f32 activations");
    }
    var amax: f32 = 0.0;
    for (row) |v| {
        const a = @abs(@as(f32, @floatCast(v)));
        if (a > amax) amax = a;
    }
    const scale = amax / qmax;
    if (!(scale > 0.0)) {
        for (row) |*v| v.* = 0;
        return;
    }
    for (row) |*v| {
        const xf: f32 = @floatCast(v.*);
        const scaled = std.math.clamp(xf / scale, -qmax, qmax);
        const q = roundEven(scaled);
        const dequant = q * scale;
        v.* = @floatCast(dequant);
    }
}

/// Quantize/dequantize an activation matrix `[rows, cols]` in place, one token per row.
pub fn quantizeDequantizeInPlace(comptime T: type, x: []T, rows: usize, cols: usize) void {
    comptime {
        if (T != f16 and T != f32) @compileError("a8_sim supports f16/f32 activations");
    }
    std.debug.assert(x.len >= rows * cols);
    for (0..rows) |r| {
        quantizeDequantizeRow(T, x[r * cols ..][0..cols]);
    }
}

test "per-token int8 round-trip max error and zero rows" {
    const rows = 4;
    const cols = 37;
    var orig: [rows][cols]f32 = undefined;
    for (&orig, 0..) |*row, r| {
        for (row, 0..) |*v, c| {
            const ci: i32 = @intCast(c);
            v.* = switch (r) {
                0 => @as(f32, @floatFromInt(@mod(ci * 29 + 7, 53) - 26)) * 0.125,
                1 => if (c % 2 == 0) 0.0 else -0.0,
                2 => if (c == 0) 5.0 else if (c == 1) -5.0 else @as(f32, @floatFromInt(@mod(ci * 11, 23) - 11)) * 0.5,
                else => @as(f32, @floatFromInt(ci - 18)) * 1.0e-3,
            };
        }
    }

    // f32 path: error is bounded by half a quantization step (scale / 2 = amax / 254).
    for (orig, 0..) |src, r| {
        var amax: f32 = 0.0;
        for (src) |v| amax = @max(amax, @abs(v));
        var row = src;
        quantizeDequantizeInPlace(f32, row[0..], 1, cols);
        var max_err: f32 = 0.0;
        for (row, src) |v, o| {
            try std.testing.expect(std.math.isFinite(v));
            max_err = @max(max_err, @abs(v - o));
        }
        if (r == 1) {
            for (row) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
        }
        try std.testing.expect(max_err <= amax / 254.0 + amax * 1.0e-5 + 1.0e-6);
    }

    // f16 storage path: same bound plus the final f16 round-trip rounding.
    for (orig, 0..) |src, r| {
        var row: [cols]f16 = undefined;
        for (src, 0..) |v, c| row[c] = @floatCast(v);
        const src16: [cols]f16 = row;
        var amax: f32 = 0.0;
        for (src16) |v| amax = @max(amax, @abs(@as(f32, @floatCast(v))));
        quantizeDequantizeInPlace(f16, row[0..], 1, cols);
        var max_err: f32 = 0.0;
        for (row, src16) |v, o| {
            const vf: f32 = @floatCast(v);
            const of: f32 = @floatCast(o);
            try std.testing.expect(std.math.isFinite(vf));
            max_err = @max(max_err, @abs(vf - of));
        }
        if (r == 1) {
            for (row) |v| try std.testing.expectEqual(@as(f16, 0.0), v);
        }
        try std.testing.expect(max_err <= amax / 254.0 + amax * 5.0e-4 + 1.0e-5);
    }

    // Ties in the scaled domain resolve to the even integer (scale is exactly 1 here).
    var ties = [_]f32{ 127.0, 2.5, 3.5, -2.5, -3.5 };
    quantizeDequantizeInPlace(f32, ties[0..], 1, ties.len);
    try std.testing.expectEqualSlices(f32, &.{ 127.0, 2.0, 4.0, -2.0, -4.0 }, ties[0..]);
}
