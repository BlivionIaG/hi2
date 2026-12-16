// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Exact OCP MX source decoding for MXFP4, MXFP8, and NVFP4-compatible
//! checkpoints.
//!
//! Formats (one output element, all arithmetic in f32):
//! - E2M1: sign bit 3, exponent bits 2-1, mantissa bit 0; magnitudes
//!   `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with `-0.0` at code 8.
//! - E4M3: float8_e4m3fn, bias 7, no infinity, NaN is `0x7F` / `0xFF`.
//! - UE8M0: `2^(u - 127)` with `u = 0` equal to the f32 subnormal `2^-127`;
//!   `u = 0xFF` is NaN in the OCP MX spec and rejected.
//! - MXFP4: `e2m1(code) * 2^(u - 127)`, one scale per 32 values along K.
//!   Two codes per byte, low nibble first.
//! - MXFP8: `e4m3(code) * 2^(u - 127)`, one scale per 32 values along K
//!   (per row), or one shared scale per 32 x 32 tile for block-quantized dense
//!   tensors.
//! - NVFP4: `e2m1(code) * (e4m3(scale) * f32(f64(amax[e]) / 2688))`,
//!   one scale per 16 values along K. The arithmetic order matches
//!   `hi2.inkling_source.dequant_nvfp4` bit for bit.
//!
//! Layouts: weight tensors are row-major 2-D `[rows, ...]` or fused expert
//! 3-D `[experts, rows, ...]`. Packed MXFP4/NVFP4 bytes and E4M3/UE8M0 scale
//! bytes may be supplied as `[]const u8` or `[]const i8`; signed storage is
//! reinterpreted as raw bytes, never converted numerically. Scale tensors for
//! fused experts may be 3-D `[experts, rows, blocks]` or the equivalent
//! flattened 2-D `[experts * rows, blocks]`. Invalid shapes and NaN scales are
//! rejected before the output is written.

const std = @import("std");

pub const MX_BLOCK: usize = 32;
pub const NVFP4_BLOCK: usize = 16;
pub const NVFP4_DENOMINATOR: f64 = 2688.0;

pub const DecodeError = error{
    InvalidShape,
    InvalidScale,
    NaNScale,
};

/// Exact f32 bit patterns of the 16 E2M1 codes (Python `FP4_VALUES`).
pub const E2M1_BITS: [16]u32 = .{
    0x00000000, 0x3F000000, 0x3F800000, 0x3FC00000,
    0x40000000, 0x40400000, 0x40800000, 0x40C00000,
    0x80000000, 0xBF000000, 0xBF800000, 0xBFC00000,
    0xC0000000, 0xC0400000, 0xC0800000, 0xC0C00000,
};

/// E2M1 code -> f32. Only the low four bits are significant.
pub fn e2m1ToF32(code: u8) f32 {
    return @bitCast(E2M1_BITS[code & 0x0F]);
}

/// True for the two float8_e4m3fn NaN encodings (0x7F and 0xFF).
pub fn e4m3IsNaN(code: u8) bool {
    return (code & 0x7F) == 0x7F;
}

/// OCP float8_e4m3fn -> f32. Finite values and signed zero are exact; NaN
/// encodings return a canonical quiet NaN preserving the sign bit.
pub fn e4m3ToF32(code: u8) f32 {
    const sign: u32 = @as(u32, code >> 7) << 31;
    const exp: u32 = (code >> 3) & 0xF;
    const mant: u32 = code & 0x7;
    if (exp == 0xF and mant == 0x7) return @bitCast(sign | 0x7FC00000);
    if (exp == 0) {
        if (mant == 0) return @bitCast(sign);
        const mag: f32 = @as(f32, @floatFromInt(mant)) * (1.0 / 512.0);
        return @bitCast(sign | @as(u32, @bitCast(mag)));
    }
    const bits: u32 = sign | ((exp + 120) << 23) | (mant << 20);
    return @bitCast(bits);
}

inline fn ue8m0Value(code: u8) f32 {
    const bits: u32 = if (code == 0) 0x00400000 else @as(u32, code) << 23;
    return @bitCast(bits);
}

/// UE8M0 exponent byte -> f32 `2^(code - 127)`. `code = 0` is the f32
/// subnormal `2^-127`; `code = 0xFF` is rejected as `error.NaNScale`.
pub fn ue8m0ToF32(code: u8) DecodeError!f32 {
    if (code == 0xFF) return error.NaNScale;
    return ue8m0Value(code);
}

const Layout = struct {
    experts: usize,
    rows: usize,
    cols: usize,
    bytes_per_row: usize,
    fused: bool,
    total_rows: usize,
    blocks: usize,
};

fn mulChecked(a: usize, b: usize) DecodeError!usize {
    return std.math.mul(usize, a, b) catch error.InvalidShape;
}

fn parseLayout(
    shape: []const usize,
    comptime block: usize,
    comptime elements_per_byte: usize,
) DecodeError!Layout {
    const fused = switch (shape.len) {
        2 => false,
        3 => true,
        else => return error.InvalidShape,
    };
    const experts = if (fused) shape[0] else 1;
    const rows = shape[shape.len - 2];
    const bytes_per_row = shape[shape.len - 1];
    if (experts == 0 or rows == 0 or bytes_per_row == 0) return error.InvalidShape;
    const cols = try mulChecked(bytes_per_row, elements_per_byte);
    if (cols % block != 0) return error.InvalidShape;
    const total_rows = try mulChecked(experts, rows);
    return .{
        .experts = experts,
        .rows = rows,
        .cols = cols,
        .bytes_per_row = bytes_per_row,
        .fused = fused,
        .total_rows = total_rows,
        .blocks = cols / block,
    };
}

fn weightBytes(layout: Layout) DecodeError!usize {
    return mulChecked(layout.total_rows, layout.bytes_per_row);
}

fn outputElems(layout: Layout) DecodeError!usize {
    return mulChecked(layout.total_rows, layout.cols);
}

/// Matches 2-D `[rows, blocks]`, fused 3-D `[experts, rows, blocks]`, or
/// flattened `[experts * rows, blocks]`.
fn rowScaleShapeMatches(shape: []const usize, layout: Layout) bool {
    if (layout.fused) {
        if (shape.len == 3) {
            return shape[0] == layout.experts and
                shape[1] == layout.rows and
                shape[2] == layout.blocks;
        }
        if (shape.len == 2) {
            return shape[0] == layout.total_rows and shape[1] == layout.blocks;
        }
        return false;
    }
    return shape.len == 2 and shape[0] == layout.rows and shape[1] == layout.blocks;
}

/// Matches the 32 x 32 block scale layout: `[rows, blocks]` in scale rows,
/// i.e. `[rows / 32, blocks]`, `[experts, rows / 32, blocks]`, or flattened
/// `[experts * rows / 32, blocks]`.
fn blockScaleShapeMatches(shape: []const usize, layout: Layout) bool {
    if (layout.rows % 32 != 0) return false;
    const row_blocks = layout.rows / 32;
    if (layout.fused) {
        if (shape.len == 3) {
            return shape[0] == layout.experts and
                shape[1] == row_blocks and
                shape[2] == layout.blocks;
        }
        if (shape.len == 2) {
            return shape[0] == layout.experts * row_blocks and shape[1] == layout.blocks;
        }
        return false;
    }
    return shape.len == 2 and shape[0] == row_blocks and shape[1] == layout.blocks;
}

const Mxfp8ScaleLayout = enum { row, block_32x32 };

fn byteSlice(data: anytype) []const u8 {
    const Elem = std.meta.Elem(@TypeOf(data));
    if (@sizeOf(Elem) != 1) {
        @compileError("mx_source_decode: expected bytes or a slice/array of 1-byte elements");
    }
    return std.mem.sliceAsBytes(data);
}

fn rejectUe8m0NaN(scales: []const u8) DecodeError!void {
    for (scales) |code| {
        if (code == 0xFF) return error.NaNScale;
    }
}

fn rejectE4m3NaN(scales: []const u8) DecodeError!void {
    for (scales) |code| {
        if (e4m3IsNaN(code)) return error.NaNScale;
    }
}

/// Decode MXFP4 packed bytes `[experts, rows, K/2]` (or `[rows, K/2]`) with
/// UE8M0 scales `[experts, rows, K/32]` (or flattened
/// `[experts * rows, K/32]`) into f32 `[experts, rows, K]`.
pub fn decodeMxfp4(
    out: []f32,
    packed_data: anytype,
    scales: anytype,
    weight_shape: []const usize,
    scale_shape: []const usize,
) DecodeError!void {
    const layout = try parseLayout(weight_shape, MX_BLOCK, 2);
    if (!rowScaleShapeMatches(scale_shape, layout)) return error.InvalidShape;

    const packed_bytes = byteSlice(packed_data);
    const scale_bytes = byteSlice(scales);
    if (packed_bytes.len != try weightBytes(layout)) return error.InvalidShape;
    if (scale_bytes.len != try mulChecked(layout.total_rows, layout.blocks))
        return error.InvalidShape;
    if (out.len != try outputElems(layout)) return error.InvalidShape;
    try rejectUe8m0NaN(scale_bytes);

    const packed_cols = layout.bytes_per_row;
    const cols = layout.cols;
    const blocks = layout.blocks;
    for (0..layout.total_rows) |row| {
        const row_packed = packed_bytes[row * packed_cols ..][0..packed_cols];
        const row_scales = scale_bytes[row * blocks ..][0..blocks];
        const row_out = out[row * cols ..][0..cols];
        for (0..blocks) |b| {
            const scale = ue8m0Value(row_scales[b]);
            const block_packed = row_packed[b * (MX_BLOCK / 2) ..][0 .. MX_BLOCK / 2];
            const block_out = row_out[b * MX_BLOCK ..][0..MX_BLOCK];
            for (block_packed, 0..) |byte, i| {
                block_out[2 * i] = e2m1ToF32(byte & 0x0F) * scale;
                block_out[2 * i + 1] = e2m1ToF32(byte >> 4) * scale;
            }
        }
    }
}

/// Decode MXFP8 E4M3 bytes `[experts, rows, K]` (or `[rows, K]`) with UE8M0
/// scales into f32. Accepted scale layouts:
/// - per row: `[experts, rows, K/32]`, flattened `[experts * rows, K/32]`,
///   or `[rows, K/32]` for a 2-D tensor;
/// - 32 x 32 tiles (dense block-quantized checkpoints):
///   `[rows/32, K/32]`, `[experts, rows/32, K/32]`, or flattened
///   `[experts * rows/32, K/32]`.
pub fn decodeMxfp8(
    out: []f32,
    codes: anytype,
    scales: anytype,
    weight_shape: []const usize,
    scale_shape: []const usize,
) DecodeError!void {
    const layout = try parseLayout(weight_shape, MX_BLOCK, 1);
    const scale_kind: Mxfp8ScaleLayout = if (rowScaleShapeMatches(scale_shape, layout))
        .row
    else if (blockScaleShapeMatches(scale_shape, layout))
        .block_32x32
    else
        return error.InvalidShape;

    const code_bytes = byteSlice(codes);
    const scale_bytes = byteSlice(scales);
    if (code_bytes.len != try weightBytes(layout)) return error.InvalidShape;
    const scale_rows = switch (scale_kind) {
        .row => layout.total_rows,
        .block_32x32 => layout.total_rows / 32,
    };
    if (scale_bytes.len != try mulChecked(scale_rows, layout.blocks))
        return error.InvalidShape;
    if (out.len != try outputElems(layout)) return error.InvalidShape;
    try rejectUe8m0NaN(scale_bytes);

    const cols = layout.cols;
    const blocks = layout.blocks;
    for (0..layout.total_rows) |row| {
        const row_codes = code_bytes[row * cols ..][0..cols];
        const scale_row = switch (scale_kind) {
            .row => row,
            .block_32x32 => row / 32,
        };
        const row_scales = scale_bytes[scale_row * blocks ..][0..blocks];
        const row_out = out[row * cols ..][0..cols];
        for (0..blocks) |b| {
            const scale = ue8m0Value(row_scales[b]);
            const block_codes = row_codes[b * MX_BLOCK ..][0..MX_BLOCK];
            const block_out = row_out[b * MX_BLOCK ..][0..MX_BLOCK];
            for (block_codes, 0..) |code, i| {
                block_out[i] = e4m3ToF32(code) * scale;
            }
        }
    }
}

/// Decode NVFP4 packed bytes `[experts, rows, K/2]` (or `[rows, K/2]`) with
/// E4M3 scales (`[experts, rows, K/16]`, flattened `[experts * rows, K/16]`,
/// or `[rows, K/16]`) and per-expert `amax` using the fixed denominator 2688.
/// For a 2-D weight, `amax` has one element.
pub fn decodeNvfp4(
    out: []f32,
    packed_data: anytype,
    scales: anytype,
    amax: []const f32,
    weight_shape: []const usize,
    scale_shape: []const usize,
) DecodeError!void {
    return decodeNvfp4WithDenominator(
        out,
        packed_data,
        scales,
        amax,
        NVFP4_DENOMINATOR,
        weight_shape,
        scale_shape,
    );
}

pub fn decodeNvfp4WithDenominator(
    out: []f32,
    packed_data: anytype,
    scales: anytype,
    amax: []const f32,
    denominator: f64,
    weight_shape: []const usize,
    scale_shape: []const usize,
) DecodeError!void {
    const layout = try parseLayout(weight_shape, NVFP4_BLOCK, 2);
    if (!rowScaleShapeMatches(scale_shape, layout)) return error.InvalidShape;
    if (!std.math.isFinite(denominator) or denominator <= 0.0) return error.InvalidScale;
    if (amax.len != layout.experts) return error.InvalidShape;

    const packed_bytes = byteSlice(packed_data);
    const scale_bytes = byteSlice(scales);
    if (packed_bytes.len != try weightBytes(layout)) return error.InvalidShape;
    if (scale_bytes.len != try mulChecked(layout.total_rows, layout.blocks))
        return error.InvalidShape;
    if (out.len != try outputElems(layout)) return error.InvalidShape;
    try rejectE4m3NaN(scale_bytes);
    for (amax) |value| {
        if (std.math.isNan(value)) return error.NaNScale;
    }

    const packed_cols = layout.bytes_per_row;
    const cols = layout.cols;
    const blocks = layout.blocks;
    for (0..layout.experts) |e| {
        const glob: f32 = @floatCast(@as(f64, amax[e]) / denominator);
        for (0..layout.rows) |r| {
            const row = e * layout.rows + r;
            const row_packed = packed_bytes[row * packed_cols ..][0..packed_cols];
            const row_scales = scale_bytes[row * blocks ..][0..blocks];
            const row_out = out[row * cols ..][0..cols];
            for (0..blocks) |b| {
                const block_scale: f32 = e4m3ToF32(row_scales[b]) * glob;
                const block_packed = row_packed[b * (NVFP4_BLOCK / 2) ..][0 .. NVFP4_BLOCK / 2];
                const block_out = row_out[b * NVFP4_BLOCK ..][0..NVFP4_BLOCK];
                for (block_packed, 0..) |byte, i| {
                    block_out[2 * i] = e2m1ToF32(byte & 0x0F) * block_scale;
                    block_out[2 * i + 1] = e2m1ToF32(byte >> 4) * block_scale;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn f32Bits(x: f32) u32 {
    return @bitCast(x);
}

fn expectF32BitsEqual(expected: []const f32, actual: []const f32) !void {
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, a| {
        try std.testing.expectEqual(f32Bits(e), f32Bits(a));
    }
}

fn refPow2(exp: i32) f32 {
    const biased: u32 = @intCast(exp + 127);
    return @bitCast(biased << 23);
}

fn refE2M1(code: u8) f32 {
    const sign = (code >> 3) & 1;
    const exp = (code >> 1) & 3;
    const mant = code & 1;
    const mag: f32 = if (exp == 0)
        @as(f32, @floatFromInt(mant)) * 0.5
    else
        (1.0 + @as(f32, @floatFromInt(mant)) * 0.5) * refPow2(@as(i32, @intCast(exp)) - 1);
    return if (sign != 0) -mag else mag;
}

fn refE4M3(code: u8) f32 {
    const sign = code >> 7;
    const exp: u32 = (code >> 3) & 0xF;
    const mant: u32 = code & 0x7;
    const mag: f32 = if (exp == 0)
        @as(f32, @floatFromInt(mant)) * (1.0 / 512.0)
    else
        (1.0 + @as(f32, @floatFromInt(mant)) * 0.125) *
            refPow2(@as(i32, @intCast(exp)) - 7);
    return if (sign != 0) -mag else mag;
}

fn refUe8m0(code: u8) f32 {
    if (code == 0) return @bitCast(@as(u32, 0x00400000));
    return @bitCast(@as(u32, code) << 23);
}

fn finiteE4M3Byte(code: u8) u8 {
    return if (e4m3IsNaN(code)) 0x30 else code;
}

fn nonNaNScaleByte(code: u8) u8 {
    return if (code == 0xFF) 0xFE else code;
}

fn refDecodeMxfp4(
    out: []f32,
    packed_data: []const u8,
    scales: []const u8,
    experts: usize,
    rows: usize,
    cols: usize,
) void {
    const blocks = cols / 32;
    const packed_cols = cols / 2;
    for (0..experts) |e| {
        for (0..rows) |r| {
            const row = e * rows + r;
            for (0..blocks) |b| {
                const scale = refUe8m0(scales[row * blocks + b]);
                for (0..16) |j| {
                    const byte = packed_data[row * packed_cols + b * 16 + j];
                    const idx = row * cols + b * 32 + 2 * j;
                    out[idx] = refE2M1(byte & 0x0F) * scale;
                    out[idx + 1] = refE2M1(byte >> 4) * scale;
                }
            }
        }
    }
}

fn refDecodeMxfp8(
    out: []f32,
    codes: []const u8,
    scales: []const u8,
    experts: usize,
    rows: usize,
    cols: usize,
) void {
    const blocks = cols / 32;
    for (0..experts) |e| {
        for (0..rows) |r| {
            const row = e * rows + r;
            for (0..blocks) |b| {
                const scale = refUe8m0(scales[row * blocks + b]);
                for (0..32) |j| {
                    const idx = row * cols + b * 32 + j;
                    out[idx] = refE4M3(codes[idx]) * scale;
                }
            }
        }
    }
}

fn refDecodeNvfp4(
    out: []f32,
    packed_data: []const u8,
    scales: []const u8,
    amax: []const f32,
    denominator: f64,
    experts: usize,
    rows: usize,
    cols: usize,
) void {
    const blocks = cols / 16;
    const packed_cols = cols / 2;
    for (0..experts) |e| {
        const glob: f32 = @floatCast(@as(f64, amax[e]) / denominator);
        for (0..rows) |r| {
            const row = e * rows + r;
            for (0..blocks) |b| {
                const block_scale = refE4M3(scales[row * blocks + b]) * glob;
                for (0..8) |j| {
                    const byte = packed_data[row * packed_cols + b * 8 + j];
                    const idx = row * cols + b * 16 + 2 * j;
                    out[idx] = refE2M1(byte & 0x0F) * block_scale;
                    out[idx + 1] = refE2M1(byte >> 4) * block_scale;
                }
            }
        }
    }
}

const E2M1_VECTOR_BITS = [_]u32{
    0x00000000, 0x3F000000, 0x3F800000, 0x3FC00000,
    0x40000000, 0x40400000, 0x40800000, 0x40C00000,
    0x80000000, 0xBF000000, 0xBF800000, 0xBFC00000,
    0xC0000000, 0xC0400000, 0xC0800000, 0xC0C00000,
};

// float8_e4m3fn -> f32 bits for codes 0x00..0xFF, matching the Python
// reference `_np_e4m3` / `e4m3_to_float32` for all finite codes (0x7F and
// 0xFF are the two NaN encodings, kept as sign-preserving canonical NaNs).
const E4M3_VECTOR_BITS = [_]u32{
    0x00000000, 0x3B000000, 0x3B800000, 0x3BC00000, 0x3C000000, 0x3C200000, 0x3C400000, 0x3C600000,
    0x3C800000, 0x3C900000, 0x3CA00000, 0x3CB00000, 0x3CC00000, 0x3CD00000, 0x3CE00000, 0x3CF00000,
    0x3D000000, 0x3D100000, 0x3D200000, 0x3D300000, 0x3D400000, 0x3D500000, 0x3D600000, 0x3D700000,
    0x3D800000, 0x3D900000, 0x3DA00000, 0x3DB00000, 0x3DC00000, 0x3DD00000, 0x3DE00000, 0x3DF00000,
    0x3E000000, 0x3E100000, 0x3E200000, 0x3E300000, 0x3E400000, 0x3E500000, 0x3E600000, 0x3E700000,
    0x3E800000, 0x3E900000, 0x3EA00000, 0x3EB00000, 0x3EC00000, 0x3ED00000, 0x3EE00000, 0x3EF00000,
    0x3F000000, 0x3F100000, 0x3F200000, 0x3F300000, 0x3F400000, 0x3F500000, 0x3F600000, 0x3F700000,
    0x3F800000, 0x3F900000, 0x3FA00000, 0x3FB00000, 0x3FC00000, 0x3FD00000, 0x3FE00000, 0x3FF00000,
    0x40000000, 0x40100000, 0x40200000, 0x40300000, 0x40400000, 0x40500000, 0x40600000, 0x40700000,
    0x40800000, 0x40900000, 0x40A00000, 0x40B00000, 0x40C00000, 0x40D00000, 0x40E00000, 0x40F00000,
    0x41000000, 0x41100000, 0x41200000, 0x41300000, 0x41400000, 0x41500000, 0x41600000, 0x41700000,
    0x41800000, 0x41900000, 0x41A00000, 0x41B00000, 0x41C00000, 0x41D00000, 0x41E00000, 0x41F00000,
    0x42000000, 0x42100000, 0x42200000, 0x42300000, 0x42400000, 0x42500000, 0x42600000, 0x42700000,
    0x42800000, 0x42900000, 0x42A00000, 0x42B00000, 0x42C00000, 0x42D00000, 0x42E00000, 0x42F00000,
    0x43000000, 0x43100000, 0x43200000, 0x43300000, 0x43400000, 0x43500000, 0x43600000, 0x43700000,
    0x43800000, 0x43900000, 0x43A00000, 0x43B00000, 0x43C00000, 0x43D00000, 0x43E00000, 0x7FC00000,
    0x80000000, 0xBB000000, 0xBB800000, 0xBBC00000, 0xBC000000, 0xBC200000, 0xBC400000, 0xBC600000,
    0xBC800000, 0xBC900000, 0xBCA00000, 0xBCB00000, 0xBCC00000, 0xBCD00000, 0xBCE00000, 0xBCF00000,
    0xBD000000, 0xBD100000, 0xBD200000, 0xBD300000, 0xBD400000, 0xBD500000, 0xBD600000, 0xBD700000,
    0xBD800000, 0xBD900000, 0xBDA00000, 0xBDB00000, 0xBDC00000, 0xBDD00000, 0xBDE00000, 0xBDF00000,
    0xBE000000, 0xBE100000, 0xBE200000, 0xBE300000, 0xBE400000, 0xBE500000, 0xBE600000, 0xBE700000,
    0xBE800000, 0xBE900000, 0xBEA00000, 0xBEB00000, 0xBEC00000, 0xBED00000, 0xBEE00000, 0xBEF00000,
    0xBF000000, 0xBF100000, 0xBF200000, 0xBF300000, 0xBF400000, 0xBF500000, 0xBF600000, 0xBF700000,
    0xBF800000, 0xBF900000, 0xBFA00000, 0xBFB00000, 0xBFC00000, 0xBFD00000, 0xBFE00000, 0xBFF00000,
    0xC0000000, 0xC0100000, 0xC0200000, 0xC0300000, 0xC0400000, 0xC0500000, 0xC0600000, 0xC0700000,
    0xC0800000, 0xC0900000, 0xC0A00000, 0xC0B00000, 0xC0C00000, 0xC0D00000, 0xC0E00000, 0xC0F00000,
    0xC1000000, 0xC1100000, 0xC1200000, 0xC1300000, 0xC1400000, 0xC1500000, 0xC1600000, 0xC1700000,
    0xC1800000, 0xC1900000, 0xC1A00000, 0xC1B00000, 0xC1C00000, 0xC1D00000, 0xC1E00000, 0xC1F00000,
    0xC2000000, 0xC2100000, 0xC2200000, 0xC2300000, 0xC2400000, 0xC2500000, 0xC2600000, 0xC2700000,
    0xC2800000, 0xC2900000, 0xC2A00000, 0xC2B00000, 0xC2C00000, 0xC2D00000, 0xC2E00000, 0xC2F00000,
    0xC3000000, 0xC3100000, 0xC3200000, 0xC3300000, 0xC3400000, 0xC3500000, 0xC3600000, 0xC3700000,
    0xC3800000, 0xC3900000, 0xC3A00000, 0xC3B00000, 0xC3C00000, 0xC3D00000, 0xC3E00000, 0xFFC00000,
};

test "E2M1 matches reference bits for all 16 codes" {
    try std.testing.expectEqual(@as(usize, 16), E2M1_VECTOR_BITS.len);
    for (E2M1_VECTOR_BITS, 0..) |want, code| {
        try std.testing.expectEqual(want, f32Bits(e2m1ToF32(@intCast(code))));
    }
    const magnitudes = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
    for (magnitudes, 0..) |mag, code| {
        try std.testing.expectEqual(f32Bits(mag), f32Bits(e2m1ToF32(@intCast(code))));
        try std.testing.expectEqual(f32Bits(-mag), f32Bits(e2m1ToF32(@intCast(code + 8))));
    }
}

test "E4M3 matches reference bits for all 256 codes" {
    try std.testing.expectEqual(@as(usize, 256), E4M3_VECTOR_BITS.len);
    var nan_count: usize = 0;
    for (E4M3_VECTOR_BITS, 0..) |want, code_usize| {
        const code: u8 = @intCast(code_usize);
        const got = e4m3ToF32(code);
        if (e4m3IsNaN(code)) {
            nan_count += 1;
            try std.testing.expect(std.math.isNan(got));
        }
        try std.testing.expectEqual(want, f32Bits(got));
    }
    try std.testing.expectEqual(@as(usize, 2), nan_count);
    try std.testing.expect(e4m3IsNaN(0x7F));
    try std.testing.expect(e4m3IsNaN(0xFF));
    try std.testing.expect(!e4m3IsNaN(0x7E));
    try std.testing.expectEqual(@as(f32, 448.0), e4m3ToF32(0x7E));
    try std.testing.expectEqual(@as(f32, -448.0), e4m3ToF32(0xFE));
    try std.testing.expectEqual(@as(f32, 0.5), e4m3ToF32(0x30));
    try std.testing.expectEqual(@as(f32, 1.0 / 512.0), e4m3ToF32(0x01));
    try std.testing.expectEqual(@as(u32, 0x80000000), f32Bits(e4m3ToF32(0x80)));
}

test "UE8M0 edge cases match reference bits and reject 0xFF" {
    const vectors = [_]struct { code: u8, bits: u32 }{
        .{ .code = 0x00, .bits = 0x00400000 }, // 2^-127 subnormal
        .{ .code = 0x01, .bits = 0x00800000 }, // 2^-126 min normal
        .{ .code = 0x02, .bits = 0x01000000 },
        .{ .code = 0x7D, .bits = 0x3E800000 }, // 0.25
        .{ .code = 0x7E, .bits = 0x3F000000 }, // 0.5
        .{ .code = 0x7F, .bits = 0x3F800000 }, // 1.0
        .{ .code = 0x80, .bits = 0x40000000 }, // 2.0
        .{ .code = 0xFE, .bits = 0x7F000000 }, // 2^127
    };
    for (vectors) |v| {
        const got = try ue8m0ToF32(v.code);
        try std.testing.expectEqual(v.bits, f32Bits(got));
    }
    try std.testing.expectError(error.NaNScale, ue8m0ToF32(0xFF));
    for (1..255) |code_usize| {
        const code: u8 = @intCast(code_usize);
        try std.testing.expectEqual(@as(u32, code) << 23, f32Bits(try ue8m0ToF32(code)));
    }
}

test "MXFP4 nibble order, signed zero, subnormal scale and I8 storage" {
    var packed_buf: [16]u8 = @splat(0);
    packed_buf[0] = 0xF8; // low 0x8 (-0.0), high 0xF (-6.0)
    var packed_i8: [16]i8 = undefined;
    for (packed_buf, 0..) |b, i| packed_i8[i] = @bitCast(b);
    const scale_one = [_]u8{0x7F};
    const scale_one_i8 = [_]i8{@bitCast(@as(u8, 0x7F))};
    var out_one: [32]f32 = @splat(0);
    var out_one_i8: [32]f32 = @splat(0);

    try decodeMxfp4(
        &out_one,
        packed_buf[0..],
        scale_one[0..],
        &[_]usize{ 1, 16 },
        &[_]usize{ 1, 1 },
    );
    try decodeMxfp4(
        &out_one_i8,
        packed_i8[0..],
        scale_one_i8[0..],
        &[_]usize{ 1, 16 },
        &[_]usize{ 1, 1 },
    );
    try expectF32BitsEqual(&out_one, &out_one_i8);
    try std.testing.expectEqual(@as(u32, 0x80000000), f32Bits(out_one[0]));
    try std.testing.expectEqual(@as(u32, 0xC0C00000), f32Bits(out_one[1]));
    for (out_one[2..]) |v| try std.testing.expectEqual(@as(u32, 0), f32Bits(v));

    // UE8M0 code 0 (2^-127 subnormal) with a 0.5 / 1.0 pair.
    packed_buf = @as([16]u8, @splat(0));
    packed_buf[0] = 0x21; // low 1 (0.5), high 2 (1.0)
    const scale_tiny = [_]u8{0x00};
    var out_tiny: [32]f32 = @splat(0);
    try decodeMxfp4(
        &out_tiny,
        packed_buf[0..],
        scale_tiny[0..],
        &[_]usize{ 1, 16 },
        &[_]usize{ 1, 1 },
    );
    try std.testing.expectEqual(@as(u32, 0x00200000), f32Bits(out_tiny[0])); // 2^-128
    try std.testing.expectEqual(@as(u32, 0x00400000), f32Bits(out_tiny[1])); // 2^-127
}

test "MXFP4/MXFP8 block-32 randomized parity against small reference" {
    const E = 2;
    const N = 3;
    const K = 64;
    const BLOCKS = K / 32;

    var packed_buf: [E * N * (K / 2)]u8 = undefined;
    var scales: [E * N * BLOCKS]u8 = undefined;
    var codes: [E * N * K]u8 = undefined;
    var got: [E * N * K]f32 = undefined;
    var want: [E * N * K]f32 = undefined;
    var packed_i8: [E * N * (K / 2)]i8 = undefined;
    var scales_i8: [E * N * BLOCKS]i8 = undefined;
    var codes_i8: [E * N * K]i8 = undefined;

    var prng = std.Random.DefaultPrng.init(0x4D58_4650_3431_3234);
    const rng = prng.random();

    for (0..8) |seed| {
        for (&packed_buf) |*b| b.* = rng.int(u8);
        for (&scales) |*s| s.* = nonNaNScaleByte(rng.int(u8));
        for (&codes) |*c| c.* = finiteE4M3Byte(rng.int(u8));
        for (packed_buf, 0..) |b, i| packed_i8[i] = @bitCast(b);
        for (scales, 0..) |s, i| scales_i8[i] = @bitCast(s);
        for (codes, 0..) |c, i| codes_i8[i] = @bitCast(c);

        // MXFP4 3-D fused experts, 3-D scale tensor.
        try decodeMxfp4(
            &got,
            packed_buf[0..],
            scales[0..],
            &[_]usize{ E, N, K / 2 },
            &[_]usize{ E, N, BLOCKS },
        );
        refDecodeMxfp4(&want, packed_buf[0..], scales[0..], E, N, K);
        try expectF32BitsEqual(&want, &got);

        // Flattened scale tensor and I8 storage must give the same bits.
        try decodeMxfp4(
            &got,
            packed_i8[0..],
            scales_i8[0..],
            &[_]usize{ E, N, K / 2 },
            &[_]usize{ E * N, BLOCKS },
        );
        try expectF32BitsEqual(&want, &got);

        // MXFP8 3-D fused experts, 3-D row scale tensor.
        try decodeMxfp8(
            &got,
            codes[0..],
            scales[0..],
            &[_]usize{ E, N, K },
            &[_]usize{ E, N, BLOCKS },
        );
        refDecodeMxfp8(&want, codes[0..], scales[0..], E, N, K);
        try expectF32BitsEqual(&want, &got);

        // Signed byte storage and flattened row scales / 2-D matrix shapes.
        try decodeMxfp8(
            &got,
            codes_i8[0..],
            scales_i8[0..],
            &[_]usize{ E, N, K },
            &[_]usize{ E * N, BLOCKS },
        );
        try expectF32BitsEqual(&want, &got);

        try decodeMxfp8(
            &got,
            codes[0..],
            scales[0..],
            &[_]usize{ E * N, K },
            &[_]usize{ E * N, BLOCKS },
        );
        try expectF32BitsEqual(&want, &got);
        _ = seed;
    }
}

test "MXFP8 32x32 block scale layout parity" {
    const ROWS = 64;
    const COLS = 64;
    const ROW_BLOCKS = ROWS / 32;
    const BLOCKS = COLS / 32;
    var codes: [ROWS * COLS]u8 = undefined;
    var scales: [ROW_BLOCKS * BLOCKS]u8 = undefined;
    var got: [ROWS * COLS]f32 = undefined;
    var want: [ROWS * COLS]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(32);
    const rng = prng.random();
    for (&codes) |*c| c.* = finiteE4M3Byte(rng.int(u8));
    for (&scales) |*s| s.* = nonNaNScaleByte(rng.int(u8));

    try decodeMxfp8(
        &got,
        codes[0..],
        scales[0..],
        &[_]usize{ ROWS, COLS },
        &[_]usize{ ROW_BLOCKS, BLOCKS },
    );
    for (0..ROWS) |r| {
        for (0..COLS) |c| {
            const scale = refUe8m0(scales[(r / 32) * BLOCKS + c / 32]);
            want[r * COLS + c] = refE4M3(codes[r * COLS + c]) * scale;
        }
    }
    try expectF32BitsEqual(&want, &got);
}

test "NVFP4 matches the reference arithmetic order and layouts" {
    const E = 2;
    const N = 3;
    const K = 64;
    const BLOCKS = K / 16;

    var packed_buf: [E * N * (K / 2)]u8 = undefined;
    var scales: [E * N * BLOCKS]u8 = undefined;
    var got: [E * N * K]f32 = undefined;
    var want: [E * N * K]f32 = undefined;
    const amax = [_]f32{ 0.1, 0.85 };
    var prng = std.Random.DefaultPrng.init(0x4E56_4650_34);
    const rng = prng.random();
    for (&packed_buf) |*b| b.* = rng.int(u8);
    for (&scales) |*s| s.* = finiteE4M3Byte(rng.int(u8));

    try decodeNvfp4(
        &got,
        packed_buf[0..],
        scales[0..],
        amax[0..],
        &[_]usize{ E, N, K / 2 },
        &[_]usize{ E, N, BLOCKS },
    );
    refDecodeNvfp4(&want, packed_buf[0..], scales[0..], amax[0..], NVFP4_DENOMINATOR, E, N, K);
    try expectF32BitsEqual(&want, &got);

    // Flattened scales and 2-D weight with one amax.
    try decodeNvfp4(
        got[0 .. N * K],
        packed_buf[0 .. N * (K / 2)],
        scales[0 .. N * BLOCKS],
        amax[0..1],
        &[_]usize{ N, K / 2 },
        &[_]usize{ N, BLOCKS },
    );
    try expectF32BitsEqual(want[0 .. N * K], got[0 .. N * K]);

    // The explicit-denominator entry point agrees with the default 2688 path.
    try decodeNvfp4WithDenominator(
        &got,
        packed_buf[0..],
        scales[0..],
        amax[0..],
        2688.0,
        &[_]usize{ E, N, K / 2 },
        &[_]usize{ E * N, BLOCKS },
    );
    try expectF32BitsEqual(&want, &got);
}

test "decoders reject invalid shapes and NaN scales before writing" {
    const sentinel: f32 = 123.456;
    var out: [64]f32 = @splat(sentinel);
    var zeros: [64]u8 = @splat(0);
    var scales: [8]u8 = @splat(0);

    // MXFP8: Python reference invalid scale shape (1, 2, 2) for K=32.
    try std.testing.expectError(
        error.InvalidShape,
        decodeMxfp8(
            &out,
            zeros[0..],
            scales[0..],
            &[_]usize{ 1, 2, 32 },
            &[_]usize{ 1, 2, 2 },
        ),
    );
    // MXFP8: 0xFF scale rejected before output is touched.
    scales[0] = 0xFF;
    try std.testing.expectError(
        error.NaNScale,
        decodeMxfp8(
            &out,
            zeros[0..],
            scales[0..2],
            &[_]usize{ 1, 2, 32 },
            &[_]usize{ 1, 2, 1 },
        ),
    );
    try std.testing.expectEqual(sentinel, out[0]);
    scales[0] = 0;
    // K not multiple of 32, wrong output length, wrong rank, zero dim.
    try std.testing.expectError(
        error.InvalidShape,
        decodeMxfp8(
            &out,
            zeros[0..],
            scales[0..],
            &[_]usize{ 1, 2, 30 },
            &[_]usize{ 1, 2, 1 },
        ),
    );
    try std.testing.expectError(
        error.InvalidShape,
        decodeMxfp8(
            out[0..63],
            zeros[0..],
            scales[0..],
            &[_]usize{ 1, 2, 32 },
            &[_]usize{ 1, 2, 1 },
        ),
    );
    try std.testing.expectError(
        error.InvalidShape,
        decodeMxfp8(
            &out,
            zeros[0..],
            scales[0..],
            &[_]usize{ 1, 1, 2, 32 },
            &[_]usize{ 1, 2, 1 },
        ),
    );
    try std.testing.expectError(
        error.InvalidShape,
        decodeMxfp8(
            &out,
            zeros[0..],
            scales[0..],
            &[_]usize{ 0, 2, 32 },
            &[_]usize{ 1, 2, 1 },
        ),
    );
    // Block scale layout requires rows divisible by 32 and matching blocks.
    try std.testing.expectError(
        error.InvalidShape,
        decodeMxfp8(
            &out,
            zeros[0..],
            scales[0..],
            &[_]usize{ 64, 64 },
            &[_]usize{ 2, 1 },
        ),
    );

    // MXFP4: invalid K, scale shape, and NaN scale byte.
    try std.testing.expectError(
        error.InvalidShape,
        decodeMxfp4(
            &out,
            zeros[0..],
            scales[0..],
            &[_]usize{ 1, 2, 15 },
            &[_]usize{ 1, 2, 1 },
        ),
    );
    try std.testing.expectError(
        error.InvalidShape,
        decodeMxfp4(
            &out,
            zeros[0..],
            scales[0..],
            &[_]usize{ 1, 2, 16 },
            &[_]usize{ 1, 2, 2 },
        ),
    );
    scales[1] = 0xFF;
    try std.testing.expectError(
        error.NaNScale,
        decodeMxfp4(
            &out,
            zeros[0..32],
            scales[0..2],
            &[_]usize{ 1, 2, 16 },
            &[_]usize{ 1, 2, 1 },
        ),
    );
    try std.testing.expectEqual(sentinel, out[0]);
    scales[1] = 0;

    // NVFP4: invalid scale shape, K, amax length, NaN scale, bad denominator.
    var nv_scales: [8]u8 = @splat(0x38);
    const amax2 = [_]f32{ 0.1, 0.2 };
    try std.testing.expectError(
        error.InvalidShape,
        decodeNvfp4(
            &out,
            zeros[0..],
            scales[0..],
            amax2[0..1],
            &[_]usize{ 1, 2, 16 },
            &[_]usize{ 1, 2, 3 },
        ),
    );
    try std.testing.expectError(
        error.InvalidShape,
        decodeNvfp4(
            &out,
            zeros[0..],
            scales[0..],
            amax2[0..1],
            &[_]usize{ 1, 2, 7 },
            &[_]usize{ 1, 2, 1 },
        ),
    );
    try std.testing.expectError(
        error.InvalidShape,
        decodeNvfp4(
            &out,
            zeros[0..],
            scales[0..],
            amax2[0..],
            &[_]usize{ 1, 2, 16 },
            &[_]usize{ 1, 2, 2 },
        ),
    );
    nv_scales[0] = 0x7F;
    try std.testing.expectError(
        error.NaNScale,
        decodeNvfp4(
            &out,
            zeros[0..32],
            nv_scales[0..4],
            amax2[0..1],
            &[_]usize{ 1, 2, 16 },
            &[_]usize{ 1, 2, 2 },
        ),
    );
    try std.testing.expectEqual(sentinel, out[0]);
    nv_scales[0] = 0x38;
    try std.testing.expectError(
        error.NaNScale,
        decodeNvfp4(
            &out,
            zeros[0..32],
            nv_scales[0..4],
            &[_]f32{std.math.nan(f32)},
            &[_]usize{ 1, 2, 16 },
            &[_]usize{ 1, 2, 2 },
        ),
    );
    try std.testing.expectError(
        error.InvalidScale,
        decodeNvfp4WithDenominator(
            &out,
            zeros[0..32],
            nv_scales[0..4],
            amax2[0..1],
            0.0,
            &[_]usize{ 1, 2, 16 },
            &[_]usize{ 1, 2, 2 },
        ),
    );
}
