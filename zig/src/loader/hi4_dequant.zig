//! HI4 v0 -> FP16 dequantization for the pack-time fallback path.
//!
//! The native HI4 W4A4 kernels live in `kernels/hip/quant/hi4_gemm.hip`.
//! This module reconstructs the dense weights so the existing LFM3 FP16
//! dispatch can serve a HI4 checkpoint until native HI4 is wired per model.
//! It implements the reference semantics in `hi2.hi4.dequantize_hi4` plus
//! `hi2.transform.unrot_1d` (in-row normalized FWHT-128 and Rademacher signs).

const std = @import("std");

pub const Params = struct {
    rows: usize,
    cols: usize,
    group: usize,
    rotation: bool,
};

pub const Parts = struct {
    weight: []const u8,
    row_scale: []const u8,
    group_scale: []const u8,
    rot_signs: ?[]const u8 = null,
    esc_rows: ?[]const u8 = null,
    esc_weight8: ?[]const u8 = null,
    esc_cols: ?[]const u8 = null,
    esc_col_weight8: ?[]const u8 = null,
    esc_col_scale: ?[]const u8 = null,
};

const fwht_scale: f32 = 0.08838834764831845; // 1 / sqrt(128)

fn checkLen(what: []const u8, actual: usize, expected: usize) !void {
    if (actual != expected) {
        std.debug.print("hi4: {s} bytes {d}, expected {d}\n", .{ what, actual, expected });
        return error.InvalidHi4Tensor;
    }
}

fn int4At(bytes: []const u8, words_per_row: usize, row: usize, col: usize) i8 {
    const wi = row * words_per_row + col / 8;
    const word = std.mem.readInt(u32, bytes[wi * 4 ..][0..4], .little);
    const shift: u5 = @intCast((col % 8) * 4);
    const nib: u8 = @intCast((word >> shift) & 0xF);
    return if (nib >= 8) @as(i8, @intCast(nib)) - 16 else @as(i8, @intCast(nib));
}

fn f16At(bytes: []const u8, idx: usize) f32 {
    const bits = std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little);
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn i8At(bytes: []const u8, idx: usize) i8 {
    return @bitCast(bytes[idx]);
}

fn i32At(bytes: []const u8, idx: usize) i32 {
    return std.mem.readInt(i32, bytes[idx * 4 ..][0..4], .little);
}

/// E4M3FN: 1 sign, 4 exponent, 3 mantissa; bias 7, the only NaN is 0x7F/0xFF.
pub fn e4m3ToF32(b: u8) f32 {
    const neg = (b & 0x80) != 0;
    const e: u32 = (b >> 3) & 0xF;
    const m: u32 = b & 0x7;
    if (e == 0xF and m == 0x7) return std.math.nan(f32);
    var v: f32 = undefined;
    if (e == 0) {
        v = @as(f32, @floatFromInt(m)) * (1.0 / 512.0);
    } else {
        const exp: i32 = @as(i32, @intCast(e)) - 7;
        v = (1.0 + @as(f32, @floatFromInt(m)) * 0.125) * std.math.pow(f32, 2.0, @floatFromInt(exp));
    }
    return if (neg) -v else v;
}

fn fwht128(v: *[128]f32) void {
    var len: usize = 1;
    while (len < 128) : (len *= 2) {
        var i: usize = 0;
        while (i < 128) : (i += 2 * len) {
            var j: usize = 0;
            while (j < len) : (j += 1) {
                const a = v[i + j];
                const b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (v) |*x| x.* *= fwht_scale;
}

fn applyRotation(row: []f32, rot_signs: []const u8) void {
    std.debug.assert(row.len % 128 == 0);
    var block: usize = 0;
    while (block < row.len) : (block += 128) {
        var v: [128]f32 = undefined;
        @memcpy(&v, row[block..][0..128]);
        fwht128(&v);
        for (0..128) |j| {
            const sign = i8At(rot_signs, block + j);
            row[block + j] = v[j] * @as(f32, @floatFromInt(sign));
        }
    }
}

/// Returns FP16 little-endian bytes, shape `[rows, cols]` row-major.
pub fn dequantize(allocator: std.mem.Allocator, p: Params, parts: Parts) ![]u8 {
    if (p.rows == 0 or p.cols == 0) return error.InvalidHi4Tensor;
    if (p.cols % 128 != 0) return error.InvalidHi4Tensor;
    if (p.group == 0 or p.cols % p.group != 0) return error.InvalidHi4Tensor;
    const words_per_row = p.cols / 8;
    const groups_per_row = p.cols / p.group;
    try checkLen("hi4_weight", parts.weight.len, p.rows * words_per_row * 4);
    try checkLen("hi4_row_scale", parts.row_scale.len, p.rows * 2);
    try checkLen("hi4_group_scale", parts.group_scale.len, p.rows * groups_per_row);
    if (p.rotation) {
        const signs = parts.rot_signs orelse return error.MissingHi4RotSigns;
        try checkLen("hi4_rot_signs", signs.len, (p.cols / 128) * 128);
    }

    var row_esc = try allocator.alloc(i32, p.rows);
    defer allocator.free(row_esc);
    @memset(row_esc, -1);
    var col_esc = try allocator.alloc(i32, p.cols);
    defer allocator.free(col_esc);
    @memset(col_esc, -1);

    const n_er: usize = if (parts.esc_rows) |b| b.len / 4 else 0;
    if (parts.esc_rows) |b| {
        if (b.len % 4 != 0) return error.InvalidHi4Tensor;
        const ew = parts.esc_weight8 orelse return error.InvalidHi4Tensor;
        try checkLen("hi4_esc_weight8", ew.len, n_er * p.cols);
        for (0..n_er) |i| {
            const r = i32At(b, i);
            if (r < 0 or @as(usize, @intCast(r)) >= p.rows) return error.InvalidHi4Tensor;
            row_esc[@intCast(r)] = @intCast(i);
        }
    }
    const n_ec: usize = if (parts.esc_cols) |b| b.len / 4 else 0;
    if (parts.esc_cols) |b| {
        if (b.len % 4 != 0) return error.InvalidHi4Tensor;
        const cw = parts.esc_col_weight8 orelse return error.InvalidHi4Tensor;
        const cs = parts.esc_col_scale orelse return error.InvalidHi4Tensor;
        try checkLen("hi4_esc_col_weight8", cw.len, p.rows * n_ec);
        try checkLen("hi4_esc_col_scale", cs.len, n_ec * 2);
        for (0..n_ec) |i| {
            const c = i32At(b, i);
            if (c < 0 or @as(usize, @intCast(c)) >= p.cols) return error.InvalidHi4Tensor;
            col_esc[@intCast(c)] = @intCast(i);
        }
    }

    const out = try allocator.alloc(u8, p.rows * p.cols * 2);
    errdefer allocator.free(out);
    const row_buf = try allocator.alloc(f32, p.cols);
    defer allocator.free(row_buf);

    var r: usize = 0;
    while (r < p.rows) : (r += 1) {
        const s1 = f16At(parts.row_scale, r);
        const row_escape_idx = row_esc[r];
        const is_row_escaped = row_escape_idx >= 0;
        for (0..p.cols) |c| {
            var val: f32 = undefined;
            if (is_row_escaped) {
                const idx = @as(usize, @intCast(row_escape_idx)) * p.cols + c;
                val = @floatFromInt(i8At(parts.esc_weight8.?, idx));
            } else {
                val = @floatFromInt(int4At(parts.weight, words_per_row, r, c));
            }
            const g = e4m3ToF32(parts.group_scale[r * groups_per_row + c / p.group]);
            val *= s1 * g;
            if (!is_row_escaped) {
                const ce = col_esc[c];
                if (ce >= 0) {
                    const e: usize = @intCast(ce);
                    const cw = parts.esc_col_weight8.?;
                    const cs = parts.esc_col_scale.?;
                    val = @as(f32, @floatFromInt(i8At(cw, r * n_ec + e))) * f16At(cs, e);
                }
            }
            row_buf[c] = val;
        }
        if (p.rotation) applyRotation(row_buf, parts.rot_signs.?);
        for (0..p.cols) |c| {
            const h: f16 = @floatCast(row_buf[c]);
            std.mem.writeInt(u16, out[(r * p.cols + c) * 2 ..][0..2], @as(u16, @bitCast(h)), .little);
        }
    }
    return out;
}
