//! Canonical unified HI4 -> FP16 dequantization for the pack-time fallback path.
//!
//! Canonical HI4 contract (single version):
//! - `midrise16` (`q + 0.5`, stored nibble `q` in `[-8, 7]`).
//! - `group_size` in `{32, 128}`.
//! - `had_block` in `{32, 64, 128}` block-aligned Sylvester FWHT.
//! - Pre-FWHT `esc_cols` overwrite (`<= max_esc_cols`, strictly ascending in `[0, cols)`).
//! - No `esc_rows`.

const std = @import("std");

pub const max_esc_cols: usize = 16;

pub const Params = struct {
    rows: usize,
    cols: usize,
    group: usize,
    rotation: bool,
    had_block: usize = 128,
};

pub const Parts = struct {
    weight: []const u8,
    row_scale: []const u8,
    group_scale: []const u8,
    rot_signs: ?[]const u8 = null,
    esc_cols: ?[]const u8 = null,
    esc_col_weight8: ?[]const u8 = null,
    esc_col_scale: ?[]const u8 = null,
};

pub fn isSupportedGroup(group: usize) bool {
    return group == 32 or group == 128;
}

pub fn isSupportedHadBlock(had_block: usize) bool {
    return had_block == 32 or had_block == 64 or had_block == 128;
}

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

pub fn validateEscColsBytes(raw: []const u8, cols: usize, max_cols: ?usize) !void {
    if (raw.len % 4 != 0) return error.InvalidHi4EscCols;
    const n = raw.len / 4;
    if (max_cols) |limit| {
        if (n > limit) return error.TooManyHi4EscCols;
    }
    var prev: i32 = -1;
    for (0..n) |i| {
        const c = i32At(raw, i);
        if (c < 0 or @as(usize, @intCast(c)) >= cols) return error.InvalidHi4EscCols;
        if (i > 0 and c <= prev) return error.UnsortedHi4EscCols;
        prev = c;
    }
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

fn fwhtBlock(v: []f32) void {
    const n = v.len;
    var len: usize = 1;
    while (len < n) : (len *= 2) {
        var i: usize = 0;
        while (i < n) : (i += 2 * len) {
            var j: usize = 0;
            while (j < len) : (j += 1) {
                const a = v[i + j];
                const b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n)));
    for (v) |*x| x.* *= scale;
}

fn applyRotationBlock(row: []f32, rot_signs: []const u8, had_block: usize) void {
    std.debug.assert(row.len % had_block == 0);
    std.debug.assert(had_block <= 128);
    var v: [128]f32 = undefined;
    var block: usize = 0;
    while (block < row.len) : (block += had_block) {
        @memcpy(v[0..had_block], row[block..][0..had_block]);
        fwhtBlock(v[0..had_block]);
        for (0..had_block) |j| {
            const sign = i8At(rot_signs, block + j);
            row[block + j] = v[j] * @as(f32, @floatFromInt(sign));
        }
    }
}

/// Returns FP16 little-endian bytes, shape `[rows, cols]` row-major.
pub fn dequantize(allocator: std.mem.Allocator, p: Params, parts: Parts) ![]u8 {
    if (p.rows == 0 or p.cols == 0) return error.InvalidHi4Tensor;
    if (!isSupportedHadBlock(p.had_block)) return error.InvalidHi4HadBlock;
    if (p.cols % p.had_block != 0) return error.InvalidHi4Tensor;
    if (!isSupportedGroup(p.group) or p.cols % p.group != 0) return error.UnsupportedHi4Group;
    const words_per_row = p.cols / 8;
    const groups_per_row = p.cols / p.group;
    try checkLen("hi4_weight", parts.weight.len, p.rows * words_per_row * 4);
    try checkLen("hi4_row_scale", parts.row_scale.len, p.rows * 2);
    try checkLen("hi4_group_scale", parts.group_scale.len, p.rows * groups_per_row);
    if (p.rotation) {
        const signs = parts.rot_signs orelse return error.MissingHi4RotSigns;
        try checkLen("hi4_rot_signs", signs.len, p.cols);
    }

    const n_ec: usize = if (parts.esc_cols) |b| b.len / 4 else 0;
    if (parts.esc_cols) |b| {
        try validateEscColsBytes(b, p.cols, max_esc_cols);
        const cw = parts.esc_col_weight8 orelse return error.InvalidHi4Tensor;
        const cs = parts.esc_col_scale orelse return error.InvalidHi4Tensor;
        try checkLen("hi4_esc_col_weight8", cw.len, p.rows * n_ec);
        try checkLen("hi4_esc_col_scale", cs.len, n_ec * 2);
    }

    const out = try allocator.alloc(u8, p.rows * p.cols * 2);
    errdefer allocator.free(out);
    const row_buf = try allocator.alloc(f32, p.cols);
    defer allocator.free(row_buf);

    var r: usize = 0;
    while (r < p.rows) : (r += 1) {
        const s1 = f16At(parts.row_scale, r);
        for (0..p.cols) |c| {
            const qf: f32 = @floatFromInt(int4At(parts.weight, words_per_row, r, c));
            // Canonical HI4 midrise16: stored nibble q in [-8, 7] represents q + 0.5.
            const g = e4m3ToF32(parts.group_scale[r * groups_per_row + c / p.group]);
            row_buf[c] = (qf + 0.5) * s1 * g;
        }
        if (p.rotation) applyRotationBlock(row_buf, parts.rot_signs.?, p.had_block);
        if (n_ec > 0) {
            const cw = parts.esc_col_weight8.?;
            const cs = parts.esc_col_scale.?;
            for (0..n_ec) |e| {
                const c: usize = @intCast(i32At(parts.esc_cols.?, e));
                // Pre-FWHT overwrite (not +=) so FWHT quantization leakage never
                // multiplies onto massive outlier activations.
                row_buf[c] = @as(f32, @floatFromInt(i8At(cw, r * n_ec + e))) * f16At(cs, e);
            }
        }
        for (0..p.cols) |c| {
            const h: f16 = @floatCast(row_buf[c]);
            std.mem.writeInt(u16, out[(r * p.cols + c) * 2 ..][0..2], @as(u16, @bitCast(h)), .little);
        }
    }
    return out;
}
