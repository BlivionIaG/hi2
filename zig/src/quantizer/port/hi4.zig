// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Pure-Zig port of the HI4 v0 quantizer (`hi2/hi4.py`), 16-level TCQ
//! (`hi2/hi4_tcq.py`) and HI4 exporter (`hi2/hi4_export.py`) for gfx1030
//! W4A4 `v_dot8_i32_i4`.
//!
//! Architecture:
//! - HIX2-KIR input rotation/signs use the shared `kir_compute` primitives.
//! - HI4 tensor eligibility preserves the shared v6 eligibility rules and
//!   hard-exclude matcher locally; pattern parsing stays injected.
//! - This module owns only HI4-specific codec math: E4M3 stage-2 scales, int4
//!   nibble packing/W4A4 lane semantics, 16-level TCQ tables/Viterbi, A8 escape
//!   encode/decode, asymmetric int4 activation QAD, the HI4 wire tensor set,
//!   and the config/report manifest schema. Codec/format tables are described
//!   by `HI4_CODEC`/`HI4_TENSOR_NAMES` rather than duplicated at call sites.
//! - Precision convention: HI4 tensors, scales and activation grids are f32;
//!   row std, scale-search costs, GPTQ error feedback and Hessian algebra use
//!   f64; rotation/FWHT uses the shared HIX2-KIR f64-intermediate convention
//!   from `kir_compute`.
//!
//! Module gate (module-root rules prevent plain `zig test <file>` from
//! importing shared modules):
//!   zig test --dep kir_compute --dep safetensors_write \
//!     --dep safetensors_shards --dep hi2_hessian --dep hi2_v7_quant \
//!     -Mroot=src/quantizer/port/hi4.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Msafetensors_write=src/loader/safetensors_write.zig \
//!     --dep safetensors_write \
//!     -Msafetensors_shards=src/loader/safetensors_shards.zig

const std = @import("std");
const kir = @import("kir_compute");
const hi2_hess = @import("hi2_hessian");
const v7q = @import("hi2_v7_quant");
const sw = @import("safetensors_write");
const shards = @import("safetensors_shards");
const hi4_act_qad = @import("hi4_act_qad.zig");

pub const HI4_VERSION: []const u8 = "hi4-v0";
pub const HI4_V1_VERSION: []const u8 = "hi4-v1";
pub const HI4_V2_VERSION: []const u8 = "hi4-v2";
pub const HI4_QUANT_METHOD: []const u8 = "hi4";
pub const HI4_GROUP: usize = 32;
pub const HI4_GROUPS = [_]usize{ 16, 32 };
/// HI4 v2 (`APEX4`, arXiv:2606.08761) mixed group sizes.
pub const HI4_V2_GROUPS = [_]usize{ 32, 128 };
/// HI4 v2 block-aligned FWHT widths (ICML 2026, arXiv:2511.04214).
pub const HI4_HAD_BLOCKS = [_]usize{ 32, 64, 128 };
pub const HI4_ROT: usize = 128;
pub const HI4_CLIPS = [_]f64{ 7.0, 7.5, 8.0 };
pub const HI4_CLIPS8 = [_]f64{ 127.0, 120.0, 112.0 };
pub const HI4_ACT_QAD_SA_MULTS = [_]f32{ 0.9375, 1.0, 1.0625 };
pub const HI4_ACT_QAD_SHIFTS = [_]f32{ -0.25, 0.0, 0.25 };
pub const HI4_ACTIVATION_QUANT: []const u8 = "per_token_asym_int4";
pub const HI4_ROTATION: []const u8 = "had";
pub const HI4_SEED_COL: u32 = kir.SEED_COL;
pub const HI4_WORD_NIBBLES: usize = 8;
pub const HI4_NIBBLE_BITS: usize = 4;
pub const HI4_MAX_GROUP: usize = 32;
pub const HI4_MAX_GROUP_V2: usize = 128;
pub const HI4_REPORT_FILENAME: []const u8 = "hi4_report.json";
const MAX_SCALE_GROUP: usize = 128;
const MIN_ROW_SCALE: f32 = 1e-6;
const MIN_SCALE_F32: f32 = 1e-30;
const MIN_SCALE_CLAMP_F64: f64 = 1e-12;
const MIN_CSCALE_CLAMP_F32: f32 = 1e-12;
const HESSIAN_DAMP_MULTS = [_]f64{ 1.0, 2.0, 5.0, 10.0, 50.0, 200.0 };

pub const Hi4TensorNames = struct {
    weight: []const u8 = "hi4_weight",
    row_scale: []const u8 = "hi4_row_scale",
    group_scale: []const u8 = "hi4_group_scale",
    rot_signs: []const u8 = "hi4_rot_signs",
    esc_rows: []const u8 = "hi4_esc_rows",
    esc_weight8: []const u8 = "hi4_esc_weight8",
    esc_cols: []const u8 = "hi4_esc_cols",
    esc_col_weight8: []const u8 = "hi4_esc_col_weight8",
    esc_col_scale: []const u8 = "hi4_esc_col_scale",
};

pub const Hi4CodecDescriptor = struct {
    quant_method: []const u8 = HI4_QUANT_METHOD,
    version: []const u8 = HI4_VERSION,
    default_group: usize = HI4_GROUP,
    groups: []const usize = &HI4_GROUPS,
    rotation_width: usize = HI4_ROT,
    code_bits: usize = 4,
    nibbles_per_word: usize = HI4_WORD_NIBBLES,
    nibble_bits: usize = HI4_NIBBLE_BITS,
    e4m3_bias: u8 = 7,
    activation_quant: []const u8 = HI4_ACTIVATION_QUANT,
    rotation: []const u8 = HI4_ROTATION,
    tensor_names: Hi4TensorNames = .{},
};

pub const HI4_CODEC: Hi4CodecDescriptor = .{};
pub const HI4_TENSOR_NAMES: Hi4TensorNames = .{};

pub const CheckpointMetadata = struct {
    format: []const u8 = "pt",
    hi4_version: []const u8 = HI4_VERSION,
};

// ---------------------------------------------------------------------------
// Explicit matrix views (slice + dimensions, row-major)
// ---------------------------------------------------------------------------

pub fn MatrixView(comptime T: type) type {
    return struct {
        const Self = @This();
        data: []const T,
        rows: usize,
        cols: usize,
        stride: usize,

        pub fn init(data: []const T, rows: usize, cols: usize) !Self {
            return initStrided(data, rows, cols, cols);
        }

        pub fn initStrided(
            data: []const T,
            rows: usize,
            cols: usize,
            stride: usize,
        ) !Self {
            const required = try requiredLen(rows, cols, stride);
            if (data.len < required) return error.InvalidMatrixShape;
            return .{ .data = data, .rows = rows, .cols = cols, .stride = stride };
        }

        pub fn row(self: Self, r: usize) []const T {
            std.debug.assert(r < self.rows);
            const start = r * self.stride;
            return self.data[start .. start + self.cols];
        }

        pub fn at(self: Self, r: usize, c: usize) T {
            std.debug.assert(r < self.rows and c < self.cols);
            return self.data[r * self.stride + c];
        }
    };
}

pub fn MatrixMut(comptime T: type) type {
    return struct {
        const Self = @This();
        data: []T,
        rows: usize,
        cols: usize,
        stride: usize,

        pub fn init(data: []T, rows: usize, cols: usize) !Self {
            return initStrided(data, rows, cols, cols);
        }

        pub fn initStrided(
            data: []T,
            rows: usize,
            cols: usize,
            stride: usize,
        ) !Self {
            const required = try requiredLen(rows, cols, stride);
            if (data.len < required) return error.InvalidMatrixShape;
            return .{ .data = data, .rows = rows, .cols = cols, .stride = stride };
        }

        pub fn row(self: Self, r: usize) []T {
            std.debug.assert(r < self.rows);
            const start = r * self.stride;
            return self.data[start .. start + self.cols];
        }

        pub fn at(self: Self, r: usize, c: usize) T {
            std.debug.assert(r < self.rows and c < self.cols);
            return self.data[r * self.stride + c];
        }

        pub fn atPtr(self: *Self, r: usize, c: usize) *T {
            std.debug.assert(r < self.rows and c < self.cols);
            return &self.data[r * self.stride + c];
        }
    };
}

pub const F32View = MatrixView(f32);
pub const F32Mut = MatrixMut(f32);
pub const F64View = MatrixView(f64);
pub const F64Mut = MatrixMut(f64);
pub const I8View = MatrixView(i8);
pub const I8Mut = MatrixMut(i8);
pub const U8View = MatrixView(u8);
pub const U8Mut = MatrixMut(u8);
pub const U32View = MatrixView(u32);
pub const U32Mut = MatrixMut(u32);
pub const I32View = MatrixView(i32);
pub const I32Mut = MatrixMut(i32);

pub const DenseMatrix = union(enum) {
    f32: F32View,
    f64: F64View,

    pub fn dimensions(self: DenseMatrix) struct { rows: usize, cols: usize } {
        return switch (self) {
            .f32 => |v| .{ .rows = v.rows, .cols = v.cols },
            .f64 => |v| .{ .rows = v.rows, .cols = v.cols },
        };
    }
};

fn requiredLen(rows: usize, cols: usize, stride: usize) !usize {
    if (stride < cols) return error.InvalidMatrixShape;
    if (rows == 0 or cols == 0) return 0;
    const tail = std.math.mul(usize, rows - 1, stride) catch return error.InvalidMatrixShape;
    return std.math.add(usize, tail, cols) catch return error.InvalidMatrixShape;
}

fn mulSize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.InvalidHi4Shape;
}

fn addU64(a: u64, b: u64) !u64 {
    return std.math.add(u64, a, b) catch error.InvalidHi4Shape;
}

// ---------------------------------------------------------------------------
// Rounding and float8_e4m3fn conversion
// ---------------------------------------------------------------------------

pub fn roundHalfEvenF32(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const f = @floor(x);
    if (x - f == 0.5) {
        const fi: i64 = @intFromFloat(f);
        return if ((fi & 1) == 0) f else f + 1.0;
    }
    return @round(x);
}

pub fn roundHalfEvenF64(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    const f = @floor(x);
    if (x - f == 0.5) {
        const fi: i64 = @intFromFloat(f);
        return if ((fi & 1) == 0) f else f + 1.0;
    }
    return @round(x);
}

fn roundHalfEvenToI64(x: f64) !i64 {
    if (!std.math.isFinite(x)) return error.NonFiniteNumber;
    const r = roundHalfEvenF64(x);
    if (r < -9223372036854775808.0 or r >= 9223372036854775808.0) {
        return error.NumberOutOfRange;
    }
    return @intFromFloat(r);
}

fn roundToPlaces(value: f64, places: u8) f64 {
    var scale: f64 = 1.0;
    var i: u8 = 0;
    while (i < places) : (i += 1) scale *= 10.0;
    return roundHalfEvenF64(value * scale) / scale;
}

/// Encodes f32 to float8_e4m3fn with round-to-nearest-even and saturation to
/// max finite +/-448 (PyTorch `to(torch.float8_e4m3fn)` semantics).
pub fn e4m3FromF32(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 31) & 1);
    const sign_bit: u8 = sign << 7;
    const exp_bits: u32 = (bits >> 23) & 0xFF;
    const mant_bits: u32 = bits & 0x7FFFFF;

    if (exp_bits == 0xFF) {
        if (mant_bits != 0) return sign_bit | 0x7F; // NaN
        return sign_bit | 0x7E; // +/-inf saturate to max finite
    }
    if (exp_bits == 0) return sign_bit; // zero and f32 subnormals underflow

    const ax_bits: u32 = bits & 0x7FFFFFFF;
    const ax: f32 = @bitCast(ax_bits);
    if (ax >= 448.0) return sign_bit | 0x7E;

    // Subnormal E4M3 region: |x| < 2^-6, representable grid step 2^-9.
    if (ax < 0.015625) {
        const scaled: f32 = ax * 512.0;
        const fl = @floor(scaled);
        var m: i32 = @intFromFloat(fl);
        const frac = scaled - fl;
        if (frac > 0.5 or (frac == 0.5 and (m & 1) != 0)) m += 1;
        if (m >= 8) return sign_bit | 0x08; // round up to min normal
        return sign_bit | @as(u8, @intCast(m));
    }

    // Normal region [2^-6, 448].
    const exp_unbiased: i32 = @as(i32, @intCast(exp_bits)) - 127;
    const q: u32 = mant_bits >> 20;
    const rem: u32 = mant_bits & 0xFFFFF;
    var sig: i32 = 8 + @as(i32, @intCast(q));
    if (rem > 0x80000 or (rem == 0x80000 and (sig & 1) != 0)) sig += 1;

    var e_biased: i32 = exp_unbiased + 7;
    if (sig == 16) {
        sig = 8;
        e_biased += 1;
    }
    if (e_biased > 15 or (e_biased == 15 and sig > 14)) return sign_bit | 0x7E;
    if (e_biased < 1) return sign_bit; // unreachable for normal region
    const code: u8 = @intCast((e_biased << 3) | (sig - 8));
    return sign_bit | code;
}

/// Decodes float8_e4m3fn to f32 matching PyTorch `.float()`: NaN encodings
/// stay NaN, signed zero is preserved, and finite values are exact.
pub fn e4m3ToF32(b: u8) f32 {
    const sign_bit: u32 = @as(u32, b >> 7) << 31;
    const exp: u32 = (b >> 3) & 0xF;
    const man: u32 = b & 0x7;
    if (exp == 0xF and man == 0x7) {
        return @bitCast(sign_bit | 0x7FC00000);
    }
    if (exp == 0) {
        const mag: f32 = @as(f32, @floatFromInt(man)) * (1.0 / 512.0);
        return if (sign_bit != 0) -mag else mag;
    }
    const fbits: u32 = sign_bit | ((exp + 120) << 23) | (man << 20);
    return @bitCast(fbits);
}

pub fn e4m3RoundF32(x: f32) f32 {
    return e4m3ToF32(e4m3FromF32(x));
}

// ---------------------------------------------------------------------------
// Int4 packing and W4A4 sdot8 / sdot4 lane semantics
// ---------------------------------------------------------------------------

pub fn int4Nibble(word: u32, lane: usize) i32 {
    std.debug.assert(lane < 8);
    const shift: u5 = @intCast(lane * 4);
    const nib: u32 = (word >> shift) & 0xF;
    return if (nib >= 8) @as(i32, @intCast(nib)) - 16 else @as(i32, @intCast(nib));
}

pub fn int4NibbleI8(word: u32, lane: usize) i8 {
    return @intCast(int4Nibble(word, lane));
}

pub fn packInt4Word8(codes: [8]i8) u32 {
    var word: u32 = 0;
    for (codes, 0..) |q, j| {
        const nib: u32 = @as(u32, @as(u8, @bitCast(q))) & 0xF;
        word |= nib << @as(u5, @intCast(j * 4));
    }
    return word;
}

/// Packs `[-8, 7]` codes `[R, K]` into little-endian nibble words `[R, K/8]`.
pub fn packInt4(q: I8View, out_words: U32Mut) !void {
    if (q.cols % 8 != 0) return error.InvalidHi4Shape;
    const expected_words = q.cols / 8;
    if (out_words.rows != q.rows or out_words.cols != expected_words) {
        return error.InvalidOutputShape;
    }
    for (0..q.rows) |r| {
        const qrow = q.row(r);
        const out_row = out_words.row(r);
        for (0..expected_words) |wi| {
            var codes: [8]i8 = undefined;
            for (0..8) |j| codes[j] = qrow[wi * 8 + j];
            out_row[wi] = packInt4Word8(codes);
        }
    }
}

/// Inverse of `packInt4`: packed words `[R, K/8]` to int8 codes `[R, K]`.
pub fn unpackInt4(words: U32View, out_q: I8Mut) !void {
    if (out_q.cols % 8 != 0) return error.InvalidHi4Shape;
    if (words.rows != out_q.rows or words.cols != out_q.cols / 8) {
        return error.InvalidOutputShape;
    }
    for (0..words.rows) |r| {
        const wrow = words.row(r);
        const qrow = out_q.row(r);
        for (0..words.cols) |wi| {
            const w = wrow[wi];
            for (0..8) |j| qrow[wi * 8 + j] = int4NibbleI8(w, j);
        }
    }
}

/// Sum of the 8 sign-extended int4 lanes (zero-point term input).
pub fn wordSum(word: u32) i32 {
    var acc: i32 = 0;
    for (0..8) |j| acc += int4Nibble(word, j);
    return acc;
}

/// Exact integer reference for gfx1030 `v_dot8_i32_i4` (`sdot8`).
pub fn dot8I4(a: u32, b: u32, c: i32) i32 {
    var acc = c;
    for (0..8) |j| acc += int4Nibble(a, j) * int4Nibble(b, j);
    return acc;
}

pub fn packI8x4(q0: i32, q1: i32, q2: i32, q3: i32) u32 {
    const a0: u32 = @as(u8, @bitCast(@as(i8, @intCast(q0))));
    const a1: u32 = @as(u8, @bitCast(@as(i8, @intCast(q1))));
    const a2: u32 = @as(u8, @bitCast(@as(i8, @intCast(q2))));
    const a3: u32 = @as(u8, @bitCast(@as(i8, @intCast(q3))));
    return a0 | (a1 << 8) | (a2 << 16) | (a3 << 24);
}

pub fn widenI4Lo(word: u32) u32 {
    return packI8x4(
        int4Nibble(word, 0),
        int4Nibble(word, 1),
        int4Nibble(word, 2),
        int4Nibble(word, 3),
    );
}

pub fn widenI4Hi(word: u32) u32 {
    return packI8x4(
        int4Nibble(word, 4),
        int4Nibble(word, 5),
        int4Nibble(word, 6),
        int4Nibble(word, 7),
    );
}

/// Exact integer reference for gfx1030 `v_dot4_i32_i8` (`sdot4`, A8 rows).
pub fn dot4I8(a: u32, b: u32, c: i32) i32 {
    var acc = c;
    for (0..4) |j| {
        const shift: u5 = @intCast(j * 8);
        const av: i8 = @bitCast(@as(u8, @truncate(a >> shift)));
        const bv: i8 = @bitCast(@as(u8, @truncate(b >> shift)));
        acc += @as(i32, av) * @as(i32, bv);
    }
    return acc;
}

pub fn dequantValue(s1: f32, s2_e4m3: u8, q: i32) f32 {
    return dequantValueV2(s1, s2_e4m3, q, false);
}

/// HI4 v2 weight element decode: when `midrise16` is true, stored nibble
/// `q in [-8, 7]` represents `q + 0.5 in {-7.5, ..., +7.5}` (`hi4.md` §2.1).
pub fn dequantValueV2(s1: f32, s2_e4m3: u8, q: i32, midrise16: bool) f32 {
    const qf: f32 = @as(f32, @floatFromInt(q)) + if (midrise16) @as(f32, 0.5) else @as(f32, 0.0);
    return (qf * s1) * e4m3ToF32(s2_e4m3);
}

/// W4A4 group epilogue: `s1*s2*(sa*acc + zp*sumq)` in f32.
pub fn groupOut(s1: f32, s2_e4m3: u8, sa: f32, zp: f32, sumq: i32, acc: i32) f32 {
    const inner = sa * @as(f32, @floatFromInt(acc)) + zp * @as(f32, @floatFromInt(sumq));
    return s1 * e4m3ToF32(s2_e4m3) * inner;
}

/// Unified HI4 v2 group epilogue (`docs/specs/hi4.md` §2.1 & §2.2, `SAW-INT4`
/// `arXiv:2604.19157`): supports `midrise16` (`sa_sum = 0.5 * sum_a * sa`) and
/// optional asymmetric `zp` (`zp * sum_k(q + m)`).
pub fn groupOutV2(
    s1: f32,
    s2_e4m3: u8,
    sa: f32,
    sa_sum: f32,
    zp: f32,
    sumq: i32,
    group_len: usize,
    acc: i32,
    midrise16: bool,
) f32 {
    const sum_w_eff: f32 = @as(f32, @floatFromInt(sumq)) +
        if (midrise16) @as(f32, 0.5) * @as(f32, @floatFromInt(group_len)) else @as(f32, 0.0);
    const mid_term: f32 = if (midrise16) sa_sum else 0.0;
    const inner = sa * @as(f32, @floatFromInt(acc)) + mid_term + zp * sum_w_eff;
    return s1 * e4m3ToF32(s2_e4m3) * inner;
}

/// Per-row-group sums of int4 weight codes (`hix2_hi4_prep_sums`).
pub fn prepGroupSums(weight: U32View, group: usize, out_sums: I32Mut) !void {
    if (group == 0 or group % 8 != 0 or (weight.cols * 8) % group != 0) {
        return error.InvalidHi4Shape;
    }
    const ng = (weight.cols * 8) / group;
    if (out_sums.rows != weight.rows or out_sums.cols != ng) return error.InvalidOutputShape;
    const words_per_group = group / 8;
    for (0..weight.rows) |r| {
        const wrow = weight.row(r);
        const srow = out_sums.row(r);
        for (0..ng) |g| {
            var acc: i32 = 0;
            const base = g * words_per_group;
            for (0..words_per_group) |wi| acc += wordSum(wrow[base + wi]);
            srow[g] = acc;
        }
    }
}

/// Per-row-group sums of int8 escaped-row codes.
pub fn prepEscGroupSums(esc_weight8: I8View, group: usize, out_sums: I32Mut) !void {
    if (group == 0 or esc_weight8.cols % group != 0) return error.InvalidHi4Shape;
    const ng = esc_weight8.cols / group;
    if (out_sums.rows != esc_weight8.rows or out_sums.cols != ng) return error.InvalidOutputShape;
    for (0..esc_weight8.rows) |r| {
        const wrow = esc_weight8.row(r);
        const srow = out_sums.row(r);
        for (0..ng) |g| {
            var acc: i32 = 0;
            for (0..group) |j| acc += wrow[g * group + j];
            srow[g] = acc;
        }
    }
}

// ---------------------------------------------------------------------------
// HI4 wire tensor
// ---------------------------------------------------------------------------

pub const Hi4Tensor = struct {
    rows: usize,
    cols: usize,
    group: usize,
    weight: []const u32, // [R, K/8]
    row_scale: []const f16, // [R]
    group_scale: []const u8, // [R, K/group] float8_e4m3fn bytes
    rot_signs: []const i8, // [K/128, 128] flattened
    esc_rows: []const i32 = &.{},
    esc_weight8: []const i8 = &.{},
    esc_cols: []const i32 = &.{},
    esc_col_weight8: []const i8 = &.{},
    esc_col_scale: []const f16 = &.{},

    pub fn wordsPerRow(self: *const Hi4Tensor) usize {
        return self.cols / 8;
    }

    pub fn groupsPerRow(self: *const Hi4Tensor) usize {
        return self.cols / self.group;
    }

    pub fn shape(self: *const Hi4Tensor) [2]usize {
        return .{ self.rows, self.cols };
    }

    pub fn validate(self: *const Hi4Tensor) !void {
        if (self.cols == 0 or self.cols % 8 != 0) return error.InvalidHi4Shape;
        if (self.cols % HI4_ROT != 0) return error.InvalidHi4Shape;
        if (self.group == 0 or self.cols % self.group != 0) return error.InvalidHi4Group;
        const wpr = self.cols / 8;
        const ng = self.cols / self.group;
        const nwords = try mulSize(self.rows, wpr);
        const nrowscale = self.rows;
        const ngroup = try mulSize(self.rows, ng);
        if (self.weight.len != nwords) return error.InvalidHi4TensorBytes;
        if (self.row_scale.len != nrowscale) return error.InvalidHi4TensorBytes;
        if (self.group_scale.len != ngroup) return error.InvalidHi4TensorBytes;
        if (self.rot_signs.len != self.cols) return error.InvalidHi4TensorBytes;
        if (self.esc_rows.len == 0) {
            if (self.esc_weight8.len != 0) return error.InvalidHi4TensorBytes;
        } else {
            if (self.esc_weight8.len != try mulSize(self.esc_rows.len, self.cols)) {
                return error.InvalidHi4TensorBytes;
            }
        }
        if (self.esc_cols.len == 0) {
            if (self.esc_col_weight8.len != 0 or self.esc_col_scale.len != 0) {
                return error.InvalidHi4TensorBytes;
            }
        } else {
            if (self.esc_col_weight8.len != try mulSize(self.rows, self.esc_cols.len)) {
                return error.InvalidHi4TensorBytes;
            }
            if (self.esc_col_scale.len != self.esc_cols.len) {
                return error.InvalidHi4TensorBytes;
            }
        }
    }

    pub fn deinit(self: *Hi4Tensor, allocator: std.mem.Allocator) void {
        if (self.weight.len != 0) allocator.free(self.weight);
        if (self.row_scale.len != 0) allocator.free(self.row_scale);
        if (self.group_scale.len != 0) allocator.free(self.group_scale);
        if (self.rot_signs.len != 0) allocator.free(self.rot_signs);
        if (self.esc_rows.len != 0) allocator.free(self.esc_rows);
        if (self.esc_weight8.len != 0) allocator.free(self.esc_weight8);
        if (self.esc_cols.len != 0) allocator.free(self.esc_cols);
        if (self.esc_col_weight8.len != 0) allocator.free(self.esc_col_weight8);
        if (self.esc_col_scale.len != 0) allocator.free(self.esc_col_scale);
        self.* = .{
            .rows = 0,
            .cols = 0,
            .group = 0,
            .weight = &.{},
            .row_scale = &.{},
            .group_scale = &.{},
            .rot_signs = &.{},
            .esc_rows = &.{},
            .esc_weight8 = &.{},
            .esc_cols = &.{},
            .esc_col_weight8 = &.{},
            .esc_col_scale = &.{},
        };
    }
};

pub const Hi4ByteParts = struct {
    weight: []const u8,
    row_scale: []const u8,
    group_scale: []const u8,
    esc_rows: []const u8 = &.{},
    esc_weight8: []const u8 = &.{},
    esc_cols: []const u8 = &.{},
    esc_col_weight8: []const u8 = &.{},
    esc_col_scale: []const u8 = &.{},
};

fn readU32Le(bytes: []const u8, index: usize) u32 {
    return std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);
}

fn readI32Le(bytes: []const u8, index: usize) i32 {
    return std.mem.readInt(i32, bytes[index * 4 ..][0..4], .little);
}

fn readF16Le(bytes: []const u8, index: usize) f32 {
    const bits = std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little);
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn readI8(bytes: []const u8, index: usize) i8 {
    return @bitCast(bytes[index]);
}

fn dequantizeHi4BytesInto(
    parts: Hi4ByteParts,
    rows: usize,
    cols: usize,
    group: usize,
    include_col_escapes: bool,
    out: F32Mut,
) !void {
    return dequantizeHi4BytesIntoMode(parts, rows, cols, group, include_col_escapes, false, out);
}

fn dequantizeHi4BytesIntoMode(
    parts: Hi4ByteParts,
    rows: usize,
    cols: usize,
    group: usize,
    include_col_escapes: bool,
    midrise16: bool,
    out: F32Mut,
) !void {
    if (out.rows != rows or out.cols != cols) return error.InvalidOutputShape;
    var out_v = out;
    if (cols == 0 or cols % 8 != 0) return error.InvalidHi4Shape;
    if (group == 0 or cols % group != 0) return error.InvalidHi4Group;
    const wpr = cols / 8;
    const ng = cols / group;
    const nwords = try mulSize(rows, wpr);
    const nrowscale = rows;
    const ngroup = try mulSize(rows, ng);
    if (parts.weight.len != (try mulSize(nwords, 4))) return error.InvalidHi4TensorBytes;
    if (parts.row_scale.len != (try mulSize(nrowscale, 2))) return error.InvalidHi4TensorBytes;
    if (parts.group_scale.len != ngroup) return error.InvalidHi4TensorBytes;

    const n_er: usize = blk: {
        if (parts.esc_rows.len == 0) break :blk 0;
        if (parts.esc_rows.len % 4 != 0) return error.InvalidHi4TensorBytes;
        const count = parts.esc_rows.len / 4;
        if (parts.esc_weight8.len != (try mulSize(count, cols))) {
            return error.InvalidHi4TensorBytes;
        }
        break :blk count;
    };
    const n_ec: usize = blk: {
        if (parts.esc_cols.len == 0) break :blk 0;
        if (parts.esc_cols.len % 4 != 0) return error.InvalidHi4TensorBytes;
        const count = parts.esc_cols.len / 4;
        if (parts.esc_col_weight8.len != (try mulSize(rows, count))) {
            return error.InvalidHi4TensorBytes;
        }
        if (parts.esc_col_scale.len != (try mulSize(count, 2))) {
            return error.InvalidHi4TensorBytes;
        }
        break :blk count;
    };

    // Base int4 decode: ((q * s1) * s2) per element, matching the reference
    // left-associative f32 broadcast order.
    for (0..rows) |r| {
        const s1 = readF16Le(parts.row_scale, r);
        for (0..wpr) |wi| {
            const word = readU32Le(parts.weight, r * wpr + wi);
            for (0..8) |lane| {
                const c = wi * 8 + lane;
                const g = c / group;
                const s2 = e4m3ToF32(parts.group_scale[r * ng + g]);
                const qf: f32 = @as(f32, @floatFromInt(int4Nibble(word, lane))) +
                    if (midrise16) @as(f32, 0.5) else @as(f32, 0.0);
                out_v.atPtr(r, c).* = (qf * s1) * s2;
            }
        }
    }

    // Column escapes apply to non-escaped rows. We write all rows here and
    // overwrite escaped rows below, which is equivalent to the reference
    // `where(row_mask, col_values, row_values)` without needing a row mask.
    if (include_col_escapes and n_ec > 0) {
        for (0..n_ec) |e| {
            const c_raw = readI32Le(parts.esc_cols, e);
            if (c_raw < 0 or @as(usize, @intCast(c_raw)) >= cols) {
                return error.InvalidHi4EscapeIndex;
            }
            const c: usize = @intCast(c_raw);
            const cscale = readF16Le(parts.esc_col_scale, e);
            for (0..rows) |r| {
                const q8f: f32 = @floatFromInt(readI8(parts.esc_col_weight8, r * n_ec + e));
                out_v.atPtr(r, c).* = q8f * cscale;
            }
        }
    }

    // Escaped rows (A8) overwrite the full rotated row.
    if (n_er > 0) {
        for (0..n_er) |e| {
            const r_raw = readI32Le(parts.esc_rows, e);
            if (r_raw < 0 or @as(usize, @intCast(r_raw)) >= rows) {
                return error.InvalidHi4EscapeIndex;
            }
            const r: usize = @intCast(r_raw);
            const s1 = readF16Le(parts.row_scale, r);
            for (0..cols) |c| {
                const g = c / group;
                const s2 = e4m3ToF32(parts.group_scale[r * ng + g]);
                const q8f: f32 = @floatFromInt(readI8(parts.esc_weight8, e * cols + c));
                out_v.atPtr(r, c).* = (q8f * s1) * s2;
            }
        }
    }
}

/// Dequantizes an HI4 tensor in the rotated domain into `out` (f32).
pub fn dequantizeHi4Into(
    t: *const Hi4Tensor,
    include_col_escapes: bool,
    out: F32Mut,
) !void {
    if (out.rows != t.rows or out.cols != t.cols) return error.InvalidOutputShape;
    const parts: Hi4ByteParts = .{
        .weight = std.mem.sliceAsBytes(t.weight),
        .row_scale = std.mem.sliceAsBytes(t.row_scale),
        .group_scale = t.group_scale,
        .esc_rows = if (t.esc_rows.len > 0) std.mem.sliceAsBytes(t.esc_rows) else &.{},
        .esc_weight8 = if (t.esc_rows.len > 0) std.mem.sliceAsBytes(t.esc_weight8) else &.{},
        .esc_cols = if (t.esc_cols.len > 0) std.mem.sliceAsBytes(t.esc_cols) else &.{},
        .esc_col_weight8 = if (t.esc_cols.len > 0) std.mem.sliceAsBytes(t.esc_col_weight8) else &.{},
        .esc_col_scale = if (t.esc_cols.len > 0) std.mem.sliceAsBytes(t.esc_col_scale) else &.{},
    };
    try dequantizeHi4BytesInto(parts, t.rows, t.cols, t.group, include_col_escapes, out);
}

/// Reference dequantization in f32 (rotated domain), matching
/// `dequantize_hi4`. Caller owns the returned slice.
pub fn dequantizeHi4(
    allocator: std.mem.Allocator,
    t: *const Hi4Tensor,
    include_col_escapes: bool,
) ![]f32 {
    const n = try mulSize(t.rows, t.cols);
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    const view = try F32Mut.init(out, t.rows, t.cols);
    try dequantizeHi4Into(t, include_col_escapes, view);
    return out;
}

/// Dequantizes an HI4 tensor and unrotates its rows back to the input basis.
pub fn dequantizeHi4Unrotated(
    allocator: std.mem.Allocator,
    t: *const Hi4Tensor,
    include_col_escapes: bool,
) ![]f32 {
    const out = try dequantizeHi4(allocator, t, include_col_escapes);
    errdefer allocator.free(out);
    for (0..t.rows) |r| {
        try kir.unrot1dSeed(out[r * t.cols ..][0..t.cols], 0, HI4_SEED_COL);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Per-group scale search (LWC clips + E4M3 QAD neighbours)
// ---------------------------------------------------------------------------

/// Chooses one row's group scale and codes. `blk` holds one row-group in
/// level units (f64); `hgg` is an optional group x group Hessian block
/// (row-major f64). Returns the selected E4M3-rounded scale in f32.
pub fn searchScaleRow(
    blk: []const f64,
    hgg: ?[]const f64,
    qmin: i32,
    qmax: i32,
    clips: []const f64,
    qad: bool,
    out_q: []i8,
) !f32 {
    return searchScaleRowMode(blk, hgg, qmin, qmax, clips, qad, false, out_q);
}

/// Mode-aware row-group scale search supporting both `twos16` (`midrise16 = false`)
/// and `midrise16` (`q + 0.5 in {-7.5, ..., +7.5}`, `hi4.md` §2.1).
pub fn searchScaleRowMode(
    blk: []const f64,
    hgg: ?[]const f64,
    qmin: i32,
    qmax: i32,
    clips: []const f64,
    qad: bool,
    midrise16: bool,
    out_q: []i8,
) !f32 {
    const n = blk.len;
    if (n == 0) return error.InvalidHi4Group;
    if (out_q.len != n) return error.InvalidOutputShape;
    if (n > MAX_SCALE_GROUP) return error.UnsupportedHi4Group;
    if (clips.len == 0) return error.InvalidHi4Clips;
    if (hgg) |h| {
        if (h.len != try mulSize(n, n)) return error.InvalidHessianShape;
    }

    var amax: f64 = 0.0;
    for (blk) |v| {
        const a = @abs(v);
        if (a > amax) amax = a;
    }
    if (!(amax > MIN_SCALE_CLAMP_F64)) amax = MIN_SCALE_CLAMP_F64;

    const qmin_f: f64 = @floatFromInt(qmin);
    const qmax_f: f64 = @floatFromInt(qmax);
    const q_off: f64 = if (midrise16) 0.5 else 0.0;
    var best_cost: f64 = std.math.inf(f64);
    var best_s: f32 = 0.0;
    var best_q: [MAX_SCALE_GROUP]i8 = undefined;
    var cur_q: [MAX_SCALE_GROUP]i8 = undefined;
    var err_buf: [MAX_SCALE_GROUP]f64 = undefined;
    var he_buf: [MAX_SCALE_GROUP]f64 = undefined;

    for (clips) |c| {
        const s0: f64 = amax / c;
        const s8: f32 = e4m3RoundF32(@floatCast(s0));
        var scales: [3]f32 = .{ s8, 0.0, 0.0 };
        var nscales: usize = 1;
        if (qad) {
            scales[1] = e4m3RoundF32(s8 * @as(f32, 1.125));
            scales[2] = e4m3RoundF32(s8 * @as(f32, 0.875));
            nscales = 3;
        }
        for (0..nscales) |si| {
            const s: f32 = scales[si];
            const s_clamped: f32 = if (s < MIN_SCALE_F32) MIN_SCALE_F32 else s;
            const s_div: f64 = @floatCast(s_clamped);
            const s_raw: f64 = @floatCast(s);
            for (0..n) |i| {
                const ratio = blk[i] / s_div - q_off;
                var qf = roundHalfEvenF64(ratio);
                if (qf < qmin_f) qf = qmin_f;
                if (qf > qmax_f) qf = qmax_f;
                const qi: i8 = @intFromFloat(qf);
                cur_q[i] = qi;
                err_buf[i] = blk[i] - (qf + q_off) * s_raw;
            }
            var cost: f64 = 0.0;
            if (hgg) |h| {
                for (0..n) |g| {
                    var inner: f64 = 0.0;
                    for (0..n) |j| inner += h[g * n + j] * err_buf[j];
                    he_buf[g] = inner;
                }
                for (0..n) |g| cost += err_buf[g] * he_buf[g];
            } else {
                for (0..n) |i| cost += err_buf[i] * err_buf[i];
            }
            if (cost < best_cost) {
                best_cost = cost;
                best_s = s;
                for (0..n) |i| best_q[i] = cur_q[i];
            }
        }
    }
    for (0..n) |i| out_q[i] = best_q[i];
    return best_s;
}

pub fn encodeGroupScaleRow(
    blk: []const f64,
    hgg: ?[]const f64,
    qmin: i32,
    qmax: i32,
    clips: []const f64,
    qad: bool,
    out_q: []i8,
) !f32 {
    return searchScaleRow(blk, hgg, qmin, qmax, clips, qad, out_q);
}

// ---------------------------------------------------------------------------
// prepare_hessian_inv_v6
// ---------------------------------------------------------------------------

fn choleskyLowerInPlace(a: []f64, k: usize) bool {
    for (0..k) |i| {
        for (0..i + 1) |j| {
            var s = a[i * k + j];
            for (0..j) |p| s -= a[i * k + p] * a[j * k + p];
            if (i == j) {
                if (!(s > 0.0) or !std.math.isFinite(s)) return false;
                a[i * k + i] = @sqrt(s);
            } else {
                const diag = a[j * k + j];
                if (diag == 0.0) return false;
                a[i * k + j] = s / diag;
            }
        }
    }
    for (0..k) |i| {
        for (i + 1..k) |j| a[i * k + j] = 0.0;
    }
    return true;
}

fn choleskyUpperInPlace(a: []f64, k: usize) bool {
    for (0..k) |i| {
        for (i..k) |j| {
            var s = a[i * k + j];
            for (0..i) |p| s -= a[p * k + i] * a[p * k + j];
            if (i == j) {
                if (!(s > 0.0) or !std.math.isFinite(s)) return false;
                a[i * k + i] = @sqrt(s);
            } else {
                const diag = a[i * k + i];
                if (diag == 0.0) return false;
                a[i * k + j] = s / diag;
            }
        }
    }
    for (0..k) |i| {
        for (0..i) |j| a[i * k + j] = 0.0;
    }
    return true;
}

/// Port of `encode_v6.prepare_hessian_inv_v6`: symmetrize, try the damping
/// ladder `(1,2,5,10,50,200)*damp_frac*mean_diag`, and return the upper
/// Cholesky factor `U` of the damped inverse (`U^T U = H_damped^-1`).
pub fn prepareHessianInvV6(
    allocator: std.mem.Allocator,
    hess: F64View,
    damp_frac: f64,
) ![]f64 {
    if (hess.rows != hess.cols or hess.rows == 0) return error.InvalidHessianShape;
    const k = hess.rows;
    const kk = try mulSize(k, k);
    const h64 = try allocator.alloc(f64, kk);
    defer allocator.free(h64);
    for (0..k) |i| {
        for (0..k) |j| {
            h64[i * k + j] = 0.5 * (hess.at(i, j) + hess.at(j, i));
        }
    }
    var diag_sum: f64 = 0.0;
    for (0..k) |i| diag_sum += h64[i * k + i];
    var diag_mean: f64 = diag_sum / @as(f64, @floatFromInt(k));
    if (diag_mean < 1e-6) diag_mean = 1e-6;

    const reg = try allocator.alloc(f64, kk);
    defer allocator.free(reg);
    const inv = try allocator.alloc(f64, kk);
    errdefer allocator.free(inv);

    for (HESSIAN_DAMP_MULTS) |mult| {
        @memcpy(reg, h64);
        const shift = damp_frac * mult * diag_mean;
        for (0..k) |i| reg[i * k + i] += shift;
        if (!choleskyLowerInPlace(reg, k)) continue;

        // Invert h_reg = L L^T through forward/back substitution into columns.
        for (0..k) |c| {
            for (0..k) |i| {
                var s: f64 = if (i == c) 1.0 else 0.0;
                for (0..i) |j| s -= reg[i * k + j] * inv[j * k + c];
                inv[i * k + c] = s / reg[i * k + i];
            }
            for (0..k) |ii| {
                const i = k - 1 - ii;
                var s = inv[i * k + c];
                for (i + 1..k) |j| s -= reg[j * k + i] * inv[j * k + c];
                inv[i * k + c] = s / reg[i * k + i];
            }
        }
        for (0..k) |i| {
            for (i + 1..k) |j| {
                const avg = 0.5 * (inv[i * k + j] + inv[j * k + i]);
                inv[i * k + j] = avg;
                inv[j * k + i] = avg;
            }
        }
        if (choleskyUpperInPlace(inv, k)) return inv;
    }
    return error.CholeskyFailed;
}

// ---------------------------------------------------------------------------
// quantize_matrix_hi4
// ---------------------------------------------------------------------------

pub const QuantizeMatrixOptions = struct {
    group: usize = HI4_GROUP,
    gptq: bool = true,
    lwc: bool = true,
    qad: bool = true,
    damp: f64 = 0.01,
    col_seed: u32 = kir.SEED_COL,
    col_off: u32 = 0,
    act_order: bool = false,
    escape_rows: i64 = 0,
    escape_cols: i64 = 0,
};

fn groupSupported(group: usize) bool {
    for (HI4_GROUPS) |g| {
        if (g == group) return true;
    }
    return false;
}

pub fn groupSupportedV2(group: usize) bool {
    for (HI4_V2_GROUPS) |g| {
        if (g == group) return true;
    }
    return false;
}

pub fn hadBlockSupported(had_block: usize) bool {
    for (HI4_HAD_BLOCKS) |b| {
        if (b == had_block) return true;
    }
    return false;
}

fn clampEscapeCount(value: i64, dim: usize) usize {
    if (value <= 0) return 0;
    const v: u64 = @intCast(value);
    const d: u64 = @intCast(dim);
    return @intCast(@min(v, d));
}

fn sampleStdF64(row: []const f32) f32 {
    const n = row.len;
    if (n == 0) return 0.0;
    var sum: f64 = 0.0;
    for (row) |v| sum += @floatCast(v);
    const nf: f64 = @floatFromInt(n);
    const mean = sum / nf;
    var ss: f64 = 0.0;
    for (row) |v| {
        const d: f64 = @as(f64, @floatCast(v)) - mean;
        ss += d * d;
    }
    const denom: f64 = @floatFromInt(if (n > 1) n - 1 else 1);
    return @floatCast(@sqrt(ss / denom));
}

const ScoredIndex = struct {
    score: f64,
    index: usize,
};

fn lessScoredDesc(_: void, a: ScoredIndex, b: ScoredIndex) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.index < b.index;
}

/// Returns the indices of the `k` largest scores, sorted ascending (matching
/// `torch.topk(scores, k).indices.sort().values` for distinct scores).
fn topkIndicesAsc(allocator: std.mem.Allocator, scores: []const f64, k: usize) ![]usize {
    if (k > scores.len) return error.InvalidTopK;
    if (k == 0) return allocator.alloc(usize, 0);
    const ranked = try allocator.alloc(ScoredIndex, scores.len);
    defer allocator.free(ranked);
    for (scores, 0..) |score, i| ranked[i] = .{ .score = score, .index = i };
    std.mem.sort(ScoredIndex, ranked, {}, lessScoredDesc);
    const out = try allocator.alloc(usize, k);
    for (0..k) |i| out[i] = ranked[i].index;
    std.mem.sort(usize, out, {}, std.sort.asc(usize));
    return out;
}

fn fillHessianBlock(
    h64p: []const f64,
    k: usize,
    g0: usize,
    group: usize,
    dst: *[HI4_MAX_GROUP * HI4_MAX_GROUP]f64,
) []const f64 {
    for (0..group) |i| {
        for (0..group) |j| {
            dst[i * group + j] = h64p[(g0 + i) * k + (g0 + j)];
        }
    }
    return dst[0 .. group * group];
}

fn denseToF64(
    allocator: std.mem.Allocator,
    h: DenseMatrix,
    k: usize,
) ![]f64 {
    const dims = h.dimensions();
    if (dims.rows != k or dims.cols != k) return error.InvalidHessianShape;
    const out = try allocator.alloc(f64, try mulSize(k, k));
    errdefer allocator.free(out);
    switch (h) {
        .f32 => |v| {
            for (0..k) |i| {
                for (0..k) |j| out[i * k + j] = @floatCast(v.at(i, j));
            }
        },
        .f64 => |v| {
            for (0..k) |i| {
                for (0..k) |j| out[i * k + j] = v.at(i, j);
            }
        },
    }
    return out;
}

fn applyDenseGptqUpdate(
    u_hinv: []const f64,
    k: usize,
    group: usize,
    g0: usize,
    g1: usize,
    r: usize,
    e_mat: []const f64,
    p_cols: []f64,
    work: []f64,
) !void {
    const width = k - g1;
    var x: [HI4_MAX_GROUP]f64 = undefined;
    for (0..width) |ci| {
        const col = g1 + ci;
        var ii: usize = group;
        while (ii > 0) {
            ii -= 1;
            var sum = u_hinv[(g0 + ii) * k + col];
            var jj = ii + 1;
            while (jj < group) : (jj += 1) {
                sum -= u_hinv[(g0 + ii) * k + (g0 + jj)] * x[jj];
            }
            const diag = u_hinv[(g0 + ii) * k + (g0 + ii)];
            if (diag == 0.0) return error.CholeskyFailed;
            x[ii] = sum / diag;
        }
        for (0..group) |i| p_cols[ci * group + i] = x[i];
    }
    for (0..r) |ri| {
        const eptr = e_mat[ri * group ..][0..group];
        const wrow = work[ri * k ..][0..k];
        for (0..width) |ci| {
            const pptr = p_cols[ci * group ..][0..group];
            var delta: f64 = 0.0;
            for (0..group) |i| delta += eptr[i] * pptr[i];
            wrow[g1 + ci] -= delta;
        }
    }
}

/// Quantizes a `[R, K]` f32 matrix with HI4 RTN/GPTQ + LWC + E4M3 QAD and
/// optional A8 row/column escapes. `h_rot` is the rotated input Hessian
/// `[K, K]` (f32 or f64), or null for RTN-only.
pub fn quantizeMatrixHi4(
    allocator: std.mem.Allocator,
    w: F32View,
    h_rot: ?DenseMatrix,
    options: QuantizeMatrixOptions,
) !Hi4Tensor {
    if (!groupSupported(options.group)) return error.InvalidHi4Group;
    const group = options.group;
    const r = w.rows;
    const k = w.cols;
    if (k == 0 or k % HI4_ROT != 0 or k % group != 0) return error.InvalidHi4Shape;
    const ng = k / group;
    const n_er = clampEscapeCount(options.escape_rows, r);
    const n_ec = clampEscapeCount(options.escape_cols, k);

    var h64: []f64 = &.{};
    defer if (h64.len != 0) allocator.free(h64);
    if (h_rot) |hv| h64 = try denseToF64(allocator, hv, k);
    const has_h = h64.len != 0;

    const s1 = try allocator.alloc(f32, r);
    defer allocator.free(s1);
    const u_rot = try allocator.alloc(f32, try mulSize(r, k));
    defer allocator.free(u_rot);

    for (0..r) |ri| {
        const src_row = w.row(ri);
        var scale = sampleStdF64(src_row);
        if (scale < MIN_ROW_SCALE) scale = MIN_ROW_SCALE;
        s1[ri] = scale;
        const dst_row = u_rot[ri * k ..][0..k];
        for (src_row, 0..) |v, c| dst_row[c] = v / scale;
        try kir.rot1dSeed(dst_row, options.col_off, options.col_seed);
    }

    const rot_signs = try allocator.alloc(i8, k);
    errdefer allocator.free(rot_signs);
    for (0..k) |c| {
        const idx = options.col_off +% @as(u32, @intCast(c));
        rot_signs[c] = if (kir.colSign(options.col_seed, idx) < 0.0) -1 else 1;
    }

    const esc_rows_out: []i32 = if (n_er > 0) try allocator.alloc(i32, n_er) else &.{};
    errdefer if (esc_rows_out.len != 0) allocator.free(esc_rows_out);
    const esc_weight8_out: []i8 = if (n_er > 0) try allocator.alloc(i8, try mulSize(n_er, k)) else &.{};
    errdefer if (esc_weight8_out.len != 0) allocator.free(esc_weight8_out);
    const esc_cols_out: []i32 = if (n_ec > 0) try allocator.alloc(i32, n_ec) else &.{};
    errdefer if (esc_cols_out.len != 0) allocator.free(esc_cols_out);
    const esc_col_weight8_out: []i8 = if (n_ec > 0) try allocator.alloc(i8, try mulSize(r, n_ec)) else &.{};
    errdefer if (esc_col_weight8_out.len != 0) allocator.free(esc_col_weight8_out);
    const esc_col_scale_out: []f16 = if (n_ec > 0) try allocator.alloc(f16, n_ec) else &.{};
    errdefer if (esc_col_scale_out.len != 0) allocator.free(esc_col_scale_out);

    const sel_cols: []usize = if (n_ec > 0) blk: {
        const score = try allocator.alloc(f64, k);
        defer allocator.free(score);
        @memset(score, 0.0);
        for (0..r) |ri| {
            for (0..ng) |g| {
                const base = ri * k + g * group;
                var top1: f32 = -1.0;
                var top2: f32 = -1.0;
                var max_idx: usize = 0;
                for (0..group) |j| {
                    const v = @abs(u_rot[base + j]);
                    if (v > top1) {
                        top2 = top1;
                        top1 = v;
                        max_idx = j;
                    } else if (v > top2) {
                        top2 = v;
                    }
                }
                const second: f32 = if (group > 1) top2 else 0.0;
                const excess: f32 = top1 - second;
                score[g * group + max_idx] += @as(f64, @floatCast(excess));
            }
        }
        break :blk try topkIndicesAsc(allocator, score, n_ec);
    } else &.{};
    defer if (sel_cols.len != 0) allocator.free(sel_cols);

    const esc_col_mask: []bool = if (n_ec > 0) try allocator.alloc(bool, k) else &.{};
    defer if (esc_col_mask.len != 0) allocator.free(esc_col_mask);
    if (n_ec > 0) {
        @memset(esc_col_mask, false);
        for (sel_cols) |c| esc_col_mask[c] = true;
    }

    const bperm = try allocator.alloc(usize, ng);
    defer allocator.free(bperm);
    for (0..ng) |g| bperm[g] = g;
    if (options.act_order and has_h) {
        const block_sens = try allocator.alloc(f64, ng);
        defer allocator.free(block_sens);
        for (0..ng) |g| {
            var sum: f64 = 0.0;
            for (0..group) |j| {
                const idx = g * group + j;
                sum += h64[idx * k + idx];
            }
            block_sens[g] = sum / @as(f64, @floatFromInt(group));
        }
        const Ctx = struct {
            sens: []const f64,
            fn lessThan(ctx: @This(), a: usize, b: usize) bool {
                const sa = ctx.sens[a];
                const sb = ctx.sens[b];
                if (sa != sb) return sa > sb;
                return a < b;
            }
        };
        std.mem.sort(usize, bperm, Ctx{ .sens = block_sens }, Ctx.lessThan);
    }

    const col_perm = try allocator.alloc(usize, k);
    defer allocator.free(col_perm);
    for (0..ng) |g| {
        for (0..group) |j| col_perm[g * group + j] = bperm[g] * group + j;
    }

    const h64p: []f64 = if (has_h) try allocator.alloc(f64, try mulSize(k, k)) else &.{};
    defer if (h64p.len != 0) allocator.free(h64p);
    if (has_h) {
        for (0..k) |i| {
            for (0..k) |j| {
                h64p[i * k + j] = h64[col_perm[i] * k + col_perm[j]];
            }
        }
    }

    var u_hinv: []f64 = &.{};
    defer if (u_hinv.len != 0) allocator.free(u_hinv);
    if (options.gptq and h64p.len != 0) {
        const hv = try F64View.init(h64p, k, k);
        u_hinv = try prepareHessianInvV6(allocator, hv, options.damp);
    }

    const work = try allocator.alloc(f64, try mulSize(r, k));
    defer allocator.free(work);
    for (0..r) |ri| {
        for (0..k) |p| {
            work[ri * k + p] = @floatCast(u_rot[ri * k + col_perm[p]]);
        }
    }

    const perm_esc: []bool = if (n_ec > 0) try allocator.alloc(bool, k) else &.{};
    defer if (perm_esc.len != 0) allocator.free(perm_esc);
    if (n_ec > 0) {
        for (0..k) |p| perm_esc[p] = esc_col_mask[col_perm[p]];
        for (0..r) |ri| {
            for (0..k) |p| {
                if (perm_esc[p]) work[ri * k + p] = 0.0;
            }
        }
    }

    const q = try allocator.alloc(i8, try mulSize(r, k));
    defer allocator.free(q);
    @memset(q, 0);
    const gs = try allocator.alloc(f32, try mulSize(r, ng));
    defer allocator.free(gs);
    @memset(gs, 0.0);

    const one_clip = [_]f64{8.0};
    const clips: []const f64 = if (options.lwc) HI4_CLIPS[0..] else one_clip[0..];

    var hgg_buf: [HI4_MAX_GROUP * HI4_MAX_GROUP]f64 = undefined;
    var blk_row: [HI4_MAX_GROUP]f64 = undefined;
    var qrow: [HI4_MAX_GROUP]i8 = undefined;

    const e_mat: []f64 = if (u_hinv.len != 0 and k > group)
        try allocator.alloc(f64, try mulSize(r, group))
    else
        &.{};
    defer if (e_mat.len != 0) allocator.free(e_mat);
    const p_cols: []f64 = if (u_hinv.len != 0 and k > group)
        try allocator.alloc(f64, try mulSize(group, k))
    else
        &.{};
    defer if (p_cols.len != 0) allocator.free(p_cols);

    for (0..ng) |g| {
        const og = bperm[g];
        const g0 = g * group;
        const g1 = g0 + group;
        const hgg: ?[]const f64 = if (has_h)
            fillHessianBlock(h64p, k, g0, group, &hgg_buf)
        else
            null;

        for (0..r) |ri| {
            for (0..group) |j| {
                const p = g0 + j;
                var v = work[ri * k + p];
                if (n_ec > 0 and perm_esc[p]) v = 0.0;
                blk_row[j] = v;
            }
            const s_candidate = try searchScaleRow(
                blk_row[0..group],
                hgg,
                -8,
                7,
                clips,
                options.qad,
                qrow[0..group],
            );
            for (0..group) |j| {
                const p = g0 + j;
                if (n_ec > 0 and perm_esc[p]) qrow[j] = 0;
                q[ri * k + col_perm[p]] = qrow[j];
            }
            gs[ri * ng + og] = s_candidate;
            if (u_hinv.len != 0 and g1 < k) {
                const s64: f64 = @floatCast(s_candidate);
                for (0..group) |j| {
                    e_mat[ri * group + j] = blk_row[j] - @as(f64, @floatFromInt(qrow[j])) * s64;
                }
            }
        }

        if (u_hinv.len != 0 and g1 < k) {
            try applyDenseGptqUpdate(u_hinv, k, group, g0, g1, r, e_mat, p_cols, work);
        }
    }

    var row_mask: []bool = &.{};
    defer if (row_mask.len != 0) allocator.free(row_mask);

    if (n_er > 0) {
        const row_score = try allocator.alloc(f64, r);
        defer allocator.free(row_score);
        const e_row = try allocator.alloc(f64, k);
        defer allocator.free(e_row);
        const he_row = try allocator.alloc(f64, k);
        defer allocator.free(he_row);

        for (0..r) |ri| {
            for (0..k) |c| {
                const qv: f64 = @floatFromInt(q[ri * k + c]);
                const gs_val: f64 = @floatCast(gs[ri * ng + c / group]);
                var e = @as(f64, @floatCast(u_rot[ri * k + c])) - qv * gs_val;
                if (n_ec > 0 and esc_col_mask[c]) e = 0.0;
                e_row[c] = e;
            }
            var score: f64 = 0.0;
            if (has_h) {
                for (0..k) |c| {
                    var s: f64 = 0.0;
                    for (0..k) |j| s += e_row[j] * h64[j * k + c];
                    he_row[c] = s;
                }
                for (0..k) |c| score += he_row[c] * e_row[c];
            } else {
                for (0..k) |c| score += e_row[c] * e_row[c];
            }
            row_score[ri] = score;
        }

        const er_idx = try topkIndicesAsc(allocator, row_score, n_er);
        defer allocator.free(er_idx);

        row_mask = try allocator.alloc(bool, r);
        @memset(row_mask, true);
        for (er_idx) |ri| row_mask[ri] = false;

        const gs8 = try allocator.alloc(f32, try mulSize(n_er, ng));
        defer allocator.free(gs8);
        @memset(gs8, 0.0);
        const clips8: []const f64 = if (options.lwc) HI4_CLIPS8[0..] else one_clip[0..];

        for (0..ng) |g| {
            const g0 = g * group;
            const hgg: ?[]const f64 = if (has_h)
                fillHessianBlock(h64, k, g0, group, &hgg_buf)
            else
                null;
            for (0..n_er) |ei| {
                const ri = er_idx[ei];
                for (0..group) |j| {
                    blk_row[j] = @floatCast(u_rot[ri * k + g0 + j]);
                }
                const s8 = try searchScaleRow(
                    blk_row[0..group],
                    hgg,
                    -127,
                    127,
                    clips8,
                    options.qad,
                    qrow[0..group],
                );
                for (0..group) |j| esc_weight8_out[ei * k + g0 + j] = qrow[j];
                gs8[ei * ng + g] = s8;
            }
        }

        for (er_idx, 0..) |ri, ei| {
            @memset(q[ri * k ..][0..k], 0);
            @memcpy(gs[ri * ng ..][0..ng], gs8[ei * ng ..][0..ng]);
            esc_rows_out[ei] = @intCast(ri);
        }
    }

    if (n_ec > 0) {
        for (0..n_ec) |ei| {
            const c = sel_cols[ei];
            esc_cols_out[ei] = @intCast(c);
            var amax: f32 = 0.0;
            for (0..r) |ri| {
                if (n_er > 0 and !row_mask[ri]) continue;
                const wr = u_rot[ri * k + c] * s1[ri];
                const a = @abs(wr);
                if (a > amax) amax = a;
            }
            if (amax < MIN_CSCALE_CLAMP_F32) amax = MIN_CSCALE_CLAMP_F32;
            const cscale_f32: f32 = amax / 127.0;
            const cscale_h: f16 = @floatCast(cscale_f32);
            esc_col_scale_out[ei] = cscale_h;
            const cscale: f32 = @floatCast(cscale_h);
            const cscale_eff: f32 = if (cscale < MIN_SCALE_F32) MIN_SCALE_F32 else cscale;
            for (0..r) |ri| {
                if (n_er > 0 and !row_mask[ri]) {
                    esc_col_weight8_out[ri * n_ec + ei] = 0;
                    continue;
                }
                const wc = u_rot[ri * k + c] * s1[ri];
                var qf: f32 = roundHalfEvenF32(wc / cscale_eff);
                if (qf < -127.0) qf = -127.0;
                if (qf > 127.0) qf = 127.0;
                if (!std.math.isFinite(qf)) return error.InvalidHi4Quantization;
                esc_col_weight8_out[ri * n_ec + ei] = @intFromFloat(qf);
            }
        }
    }

    const weight_out = try allocator.alloc(u32, try mulSize(r, k / 8));
    errdefer allocator.free(weight_out);
    const q_view = try I8View.init(q, r, k);
    const w_view = try U32Mut.init(weight_out, r, k / 8);
    try packInt4(q_view, w_view);

    const row_scale_out = try allocator.alloc(f16, r);
    errdefer allocator.free(row_scale_out);
    for (0..r) |ri| row_scale_out[ri] = @floatCast(s1[ri]);

    const group_scale_out = try allocator.alloc(u8, try mulSize(r, ng));
    errdefer allocator.free(group_scale_out);
    for (gs, 0..) |v, i| group_scale_out[i] = e4m3FromF32(v);

    return .{
        .rows = r,
        .cols = k,
        .group = group,
        .weight = weight_out,
        .row_scale = row_scale_out,
        .group_scale = group_scale_out,
        .rot_signs = rot_signs,
        .esc_rows = esc_rows_out,
        .esc_weight8 = esc_weight8_out,
        .esc_cols = esc_cols_out,
        .esc_col_weight8 = esc_col_weight8_out,
        .esc_col_scale = esc_col_scale_out,
    };
}

// ---------------------------------------------------------------------------
// 16-level TCQ (hi2/hi4_tcq.py)
// ---------------------------------------------------------------------------

pub const TCQ_DEFAULT_STATES: usize = 16;
pub const TCQ_MIN_STATES: usize = 4;
pub const TCQ_MAX_STATES: usize = 64;
pub const TCQ_BITS_PER_WEIGHT: f64 = 3.0;

pub const TcqCodeDescriptor = struct {
    n_states: usize,
    state_bits: usize,
    g0: u32,
    g1: u32,
};

pub const TCQ_CODES = [_]TcqCodeDescriptor{
    .{ .n_states = 4, .state_bits = 2, .g0 = 0o5, .g1 = 0o7 },
    .{ .n_states = 8, .state_bits = 3, .g0 = 0o13, .g1 = 0o15 },
    .{ .n_states = 16, .state_bits = 4, .g0 = 0o23, .g1 = 0o35 },
    .{ .n_states = 32, .state_bits = 5, .g0 = 0o53, .g1 = 0o75 },
    .{ .n_states = 64, .state_bits = 6, .g0 = 0o133, .g1 = 0o171 },
};

pub fn tcqCode(n_states: usize) !TcqCodeDescriptor {
    for (TCQ_CODES) |code| {
        if (code.n_states == n_states) return code;
    }
    return error.InvalidTcqStates;
}

pub const TcqTables = struct {
    n_states: usize,
    m: usize,
    sub: [TCQ_MAX_STATES][2]u8,
    sub_levels: [4][4]f32,
    sub_levels_i8: [4][4]i8,
};

pub fn convOut(q: u32, b: u32, g: u32, m: usize) u32 {
    var o: u32 = if ((g & 1) != 0) (b & 1) else 0;
    var j: usize = 1;
    while (j <= m) : (j += 1) {
        if (((g >> @as(u5, @intCast(j))) & 1) != 0) {
            o ^= (q >> @as(u5, @intCast(j - 1))) & 1;
        }
    }
    return o & 1;
}

pub fn tcqTables(n_states: usize, swap: bool) !TcqTables {
    const code = try tcqCode(n_states);
    var tables: TcqTables = undefined;
    tables.n_states = n_states;
    tables.m = code.state_bits;
    for (0..TCQ_MAX_STATES) |s| {
        tables.sub[s] = .{ 0, 0 };
    }
    for (0..n_states) |s| {
        for (0..2) |b| {
            const q: u32 = @intCast(s);
            const bv: u32 = @intCast(b);
            const o0 = convOut(q, bv, code.g0, code.state_bits);
            const o1 = convOut(q, bv, code.g1, code.state_bits);
            tables.sub[s][b] = if (!swap)
                @intCast((o1 << 1) | o0)
            else
                @intCast((o0 << 1) | o1);
        }
    }
    for (0..4) |s| {
        for (0..4) |k| {
            const lv: i32 = @as(i32, @intCast(s)) + 4 * @as(i32, @intCast(k)) - 8;
            tables.sub_levels[s][k] = @floatFromInt(lv);
            tables.sub_levels_i8[s][k] = @intCast(lv);
        }
    }
    return tables;
}

pub const TcqEncodeOptions = struct {
    n_states: usize = TCQ_DEFAULT_STATES,
    chunk: usize = 512,
    return_stream: bool = false,
    swap: bool = false,
};

pub const TcqEncoded = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    q: []i8,
    branch: ?[]u8 = null,
    level2: ?[]u8 = null,

    pub fn deinit(self: *TcqEncoded) void {
        if (self.q.len != 0) self.allocator.free(self.q);
        if (self.branch) |b| if (b.len != 0) self.allocator.free(b);
        if (self.level2) |k| if (k.len != 0) self.allocator.free(k);
        self.* = undefined;
    }
};

/// Viterbi-encodes `[R, K]` level targets to int4 codes with 16-level TCQ.
/// `out_q` is `[R, K]` i8. When `options.return_stream` is true, `out_branch`
/// and `out_level2` are both required and receive the 3-bit stream.
pub fn tcqEncode(
    allocator: std.mem.Allocator,
    x: F32View,
    options: TcqEncodeOptions,
    out_q: I8Mut,
    out_branch: ?U8Mut,
    out_level2: ?U8Mut,
) !void {
    const r = x.rows;
    const k = x.cols;
    if (out_q.rows != r or out_q.cols != k) return error.InvalidOutputShape;
    var out_q_v = out_q;
    var out_branch_v: ?U8Mut = out_branch;
    var out_level2_v: ?U8Mut = out_level2;
    if (options.chunk == 0) return error.InvalidChunkSize;
    if (options.return_stream) {
        const b = out_branch orelse return error.InvalidOutputShape;
        const lv = out_level2 orelse return error.InvalidOutputShape;
        if (b.rows != r or b.cols != k or lv.rows != r or lv.cols != k) {
            return error.InvalidOutputShape;
        }
    }
    const tables = try tcqTables(options.n_states, options.swap);
    const s_states = options.n_states;
    const m = tables.m;
    if (r == 0 or k == 0) return;

    const nb_max = @min(r, options.chunk);
    const choices_len = try mulSize(try mulSize(k, nb_max), s_states);
    const cost_len = try mulSize(nb_max, s_states);
    const choices = try allocator.alloc(u8, choices_len);
    defer allocator.free(choices);
    const cost_a = try allocator.alloc(f32, cost_len);
    defer allocator.free(cost_a);
    const cost_b = try allocator.alloc(f32, cost_len);
    defer allocator.free(cost_b);
    const qstate = try allocator.alloc(u32, nb_max);
    defer allocator.free(qstate);
    var e_table: [TCQ_MAX_STATES][2]f32 = undefined;

    var start: usize = 0;
    while (start < r) : (start += options.chunk) {
        const nb = @min(options.chunk, r - start);
        var cur: []f32 = cost_a;
        var nxt: []f32 = cost_b;
        for (0..nb) |b| {
            for (0..s_states) |s| cur[b * s_states + s] = std.math.inf(f32);
            cur[b * s_states] = 0.0;
        }
        for (0..k) |t| {
            for (0..nb) |b| {
                const xt = x.at(start + b, t);
                for (0..s_states) |s| {
                    for (0..2) |br| {
                        const levels = tables.sub_levels[tables.sub[s][br]];
                        var best: f32 = std.math.inf(f32);
                        for (0..4) |lv| {
                            const d = xt - levels[lv];
                            const sq = d * d;
                            if (sq < best) best = sq;
                        }
                        e_table[s][br] = best;
                    }
                }
                const choice_base = (t * nb + b) * s_states;
                for (0..s_states) |dest| {
                    const q0 = dest >> 1;
                    const q1 = q0 | (s_states >> 1);
                    const br = dest & 1;
                    const c0 = cur[b * s_states + q0] + e_table[q0][br];
                    const c1 = cur[b * s_states + q1] + e_table[q1][br];
                    const take1 = c1 < c0;
                    nxt[b * s_states + dest] = if (take1) c1 else c0;
                    choices[choice_base + dest] = if (take1) 1 else 0;
                }
            }
            const tmp = cur;
            cur = nxt;
            nxt = tmp;
        }

        for (0..nb) |b| {
            var best_s: usize = 0;
            var best_cost = cur[b * s_states];
            for (1..s_states) |s| {
                const c = cur[b * s_states + s];
                if (c < best_cost) {
                    best_cost = c;
                    best_s = s;
                }
            }
            qstate[b] = @intCast(best_s);
        }

        var rev: usize = 0;
        while (rev < k) : (rev += 1) {
            const t = k - 1 - rev;
            for (0..nb) |b| {
                const q = qstate[b];
                const pred = choices[(t * nb + b) * s_states + q];
                const b_t = q & 1;
                const q_prev: u32 = (q >> 1) | (@as(u32, pred) << @as(u5, @intCast(m - 1)));
                const s = tables.sub[q_prev][b_t];
                const levels = tables.sub_levels[s];
                const xt = x.at(start + b, t);
                var best_lv: usize = 0;
                var best_d: f32 = std.math.inf(f32);
                for (0..4) |lv| {
                    const d = xt - levels[lv];
                    const sq = d * d;
                    if (sq < best_d) {
                        best_d = sq;
                        best_lv = lv;
                    }
                }
                out_q_v.atPtr(start + b, t).* = tables.sub_levels_i8[s][best_lv];
                if (options.return_stream) {
                    out_branch_v.?.atPtr(start + b, t).* = @intCast(b_t);
                    out_level2_v.?.atPtr(start + b, t).* = @intCast(best_lv);
                }
                qstate[b] = q_prev;
            }
        }
    }
}

pub fn tcqEncodeAlloc(
    allocator: std.mem.Allocator,
    x: F32View,
    options: TcqEncodeOptions,
) !TcqEncoded {
    const n = try mulSize(x.rows, x.cols);
    const q = try allocator.alloc(i8, n);
    errdefer allocator.free(q);
    var branch: ?[]u8 = null;
    var level2: ?[]u8 = null;
    if (options.return_stream) {
        branch = try allocator.alloc(u8, n);
        errdefer allocator.free(branch.?);
        level2 = try allocator.alloc(u8, n);
        errdefer allocator.free(level2.?);
    }
    const out_q = try I8Mut.init(q, x.rows, x.cols);
    const out_b: ?U8Mut = if (branch) |b| try U8Mut.init(b, x.rows, x.cols) else null;
    const out_k: ?U8Mut = if (level2) |lv| try U8Mut.init(lv, x.rows, x.cols) else null;
    try tcqEncode(allocator, x, options, out_q, out_b, out_k);
    return .{
        .allocator = allocator,
        .rows = x.rows,
        .cols = x.cols,
        .q = q,
        .branch = branch,
        .level2 = level2,
    };
}

/// Decodes a 3-bit TCQ stream `(branch, level2)` `[R, K]` to int4 codes.
pub fn tcqDecode(
    branch: U8View,
    level2: U8View,
    n_states: usize,
    swap: bool,
    out_q: I8Mut,
) !void {
    if (branch.rows != level2.rows or branch.cols != level2.cols) {
        return error.InvalidTcqStreamShape;
    }
    if (out_q.rows != branch.rows or out_q.cols != branch.cols) {
        return error.InvalidOutputShape;
    }
    var out_v = out_q;
    const tables = try tcqTables(n_states, swap);
    const mask: u32 = @intCast(n_states - 1);
    for (0..branch.rows) |r| {
        var state: u32 = 0;
        for (0..branch.cols) |t| {
            const b_t = branch.at(r, t);
            if (b_t > 1) return error.InvalidTcqBranch;
            const l2 = level2.at(r, t);
            if (l2 > 3) return error.InvalidTcqLevel;
            const s = tables.sub[state][b_t];
            out_v.atPtr(r, t).* = tables.sub_levels_i8[s][l2];
            state = ((state << 1) | b_t) & mask;
        }
    }
}

pub fn tcqDecodeAlloc(
    allocator: std.mem.Allocator,
    branch: U8View,
    level2: U8View,
    n_states: usize,
    swap: bool,
) ![]i8 {
    if (branch.rows != level2.rows or branch.cols != level2.cols) {
        return error.InvalidTcqStreamShape;
    }
    const n = try mulSize(branch.rows, branch.cols);
    const out = try allocator.alloc(i8, n);
    errdefer allocator.free(out);
    const view = try I8Mut.init(out, branch.rows, branch.cols);
    try tcqDecode(branch, level2, n_states, swap, view);
    return out;
}

/// Stored stream bits per weight (3 for every supported state count).
pub fn tcqBitsPerWeight(n_states: usize) f64 {
    _ = n_states;
    return TCQ_BITS_PER_WEIGHT;
}

// ---------------------------------------------------------------------------
// Activation quantization (per-token / per-group asymmetric int4 + QAD)
// ---------------------------------------------------------------------------

pub const ActivationQuantized = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    group: usize,
    q: []i8,
    sa: []f32,
    zp: []f32,

    pub fn deinit(self: *ActivationQuantized) void {
        if (self.q.len != 0) self.allocator.free(self.q);
        if (self.sa.len != 0) self.allocator.free(self.sa);
        if (self.zp.len != 0) self.allocator.free(self.zp);
        self.* = undefined;
    }
};

fn quantizeActElement(x: f32, sa: f32, zp: f32) f32 {
    const q0 = roundHalfEvenF32((x - zp) / sa);
    return std.math.clamp(q0, -8.0, 7.0);
}

/// Core allocation-free activation quantization. `a` is flattened `[M, K]`;
/// `q` is `[M, K]`; `sa`/`zp` are `[M, K/group]`.
pub fn quantizeActivationsHi4Into(
    a: F32View,
    group: usize,
    qad: bool,
    q_out: I8Mut,
    sa_out: F32Mut,
    zp_out: F32Mut,
) !void {
    if (group == 0 or a.cols % group != 0) return error.InvalidHi4Group;
    const m = a.rows;
    const k = a.cols;
    const ng = k / group;
    if (q_out.rows != m or q_out.cols != k) return error.InvalidOutputShape;
    if (sa_out.rows != m or sa_out.cols != ng) return error.InvalidOutputShape;
    if (zp_out.rows != m or zp_out.cols != ng) return error.InvalidOutputShape;

    for (0..m) |ri| {
        const row = a.row(ri);
        const qrow = q_out.row(ri);
        const sarow = sa_out.row(ri);
        const zprow = zp_out.row(ri);
        for (0..ng) |g| {
            const base = g * group;
            const x = row[base .. base + group];
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            for (x) |v| {
                if (v < lo) lo = v;
                if (v > hi) hi = v;
            }
            var sa0: f32 = (hi - lo) / 15.0;
            if (sa0 < 1e-6) sa0 = 1e-6;
            const mid: f32 = 0.5 * (hi + lo);
            const zp0: f32 = mid + 0.5 * sa0;

            if (!qad) {
                for (x, 0..) |v, j| {
                    const qf = quantizeActElement(v, sa0, zp0);
                    qrow[base + j] = @intFromFloat(qf);
                }
                sarow[g] = sa0;
                zprow[g] = zp0;
                continue;
            }

            var best_cost: f32 = std.math.inf(f32);
            var best_sa: f32 = sa0;
            var best_zp: f32 = zp0;
            @memset(qrow[base .. base + group], 0);
            for (HI4_ACT_QAD_SA_MULTS) |mult| {
                const sa_c: f32 = sa0 * mult;
                for (HI4_ACT_QAD_SHIFTS) |dz| {
                    const zp_c: f32 = mid + (0.5 + dz) * sa_c;
                    var cost: f32 = 0.0;
                    for (x) |v| {
                        const qf = quantizeActElement(v, sa_c, zp_c);
                        const recon = qf * sa_c + zp_c;
                        const d = v - recon;
                        cost += d * d;
                    }
                    if (cost < best_cost) {
                        best_cost = cost;
                        best_sa = sa_c;
                        best_zp = zp_c;
                        for (x, 0..) |v, j| {
                            const qf = quantizeActElement(v, sa_c, zp_c);
                            qrow[base + j] = @intFromFloat(qf);
                        }
                    }
                }
            }
            sarow[g] = best_sa;
            zprow[g] = best_zp;
        }
    }
}

/// Allocates and returns `(q [M,K], sa [M,K/group], zp [M,K/group])`.
pub fn quantizeActivationsHi4(
    allocator: std.mem.Allocator,
    a: F32View,
    group: usize,
    qad: bool,
) !ActivationQuantized {
    if (group == 0 or a.cols % group != 0) return error.InvalidHi4Group;
    const ng = a.cols / group;
    const q = try allocator.alloc(i8, try mulSize(a.rows, a.cols));
    errdefer allocator.free(q);
    const sa = try allocator.alloc(f32, try mulSize(a.rows, ng));
    errdefer allocator.free(sa);
    const zp = try allocator.alloc(f32, try mulSize(a.rows, ng));
    errdefer allocator.free(zp);
    const qv = try I8Mut.init(q, a.rows, a.cols);
    const sav = try F32Mut.init(sa, a.rows, ng);
    const zpv = try F32Mut.init(zp, a.rows, ng);
    try quantizeActivationsHi4Into(a, group, qad, qv, sav, zpv);
    return .{
        .allocator = allocator,
        .rows = a.rows,
        .cols = a.cols,
        .group = group,
        .q = q,
        .sa = sa,
        .zp = zp,
    };
}

/// Reference activation dequantization `sa * q + zp` into `out [M, K]`.
pub fn dequantizeActivationsHi4Into(
    q: I8View,
    sa: F32View,
    zp: F32View,
    group: usize,
    out: F32Mut,
) !void {
    if (group == 0 or q.cols % group != 0) return error.InvalidHi4Group;
    const m = q.rows;
    const k = q.cols;
    const ng = k / group;
    if (sa.rows != m or sa.cols != ng or zp.rows != m or zp.cols != ng) {
        return error.InvalidOutputShape;
    }
    if (out.rows != m or out.cols != k) return error.InvalidOutputShape;
    for (0..m) |ri| {
        const qrow = q.row(ri);
        const sarow = sa.row(ri);
        const zprow = zp.row(ri);
        const orow = out.row(ri);
        for (0..ng) |g| {
            const sa_v = sarow[g];
            const zp_v = zprow[g];
            for (0..group) |j| {
                const idx = g * group + j;
                const qf: f32 = @floatFromInt(qrow[idx]);
                orow[idx] = qf * sa_v + zp_v;
            }
        }
    }
}

pub fn dequantizeActivationsHi4(
    allocator: std.mem.Allocator,
    q: I8View,
    sa: F32View,
    zp: F32View,
    group: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, try mulSize(q.rows, q.cols));
    errdefer allocator.free(out);
    const view = try F32Mut.init(out, q.rows, q.cols);
    try dequantizeActivationsHi4Into(q, sa, zp, group, view);
    return out;
}

// ---------------------------------------------------------------------------
// Export tensor set (to_tensors_hi4) and manifest types
// ---------------------------------------------------------------------------

pub const FieldDType = enum {
    f64,
    f32,
    f16,
    bf16,
    f8_e4m3,
    f8_e5m2,
    i64,
    i32,
    i16,
    i8,
    u64,
    u32,
    u16,
    u8,
    bool_t,

    pub fn safetensorsName(self: FieldDType) []const u8 {
        return switch (self) {
            .f64 => "F64",
            .f32 => "F32",
            .f16 => "F16",
            .bf16 => "BF16",
            .f8_e4m3 => "F8_E4M3",
            .f8_e5m2 => "F8_E5M2",
            .i64 => "I64",
            .i32 => "I32",
            .i16 => "I16",
            .i8 => "I8",
            .u64 => "U64",
            .u32 => "U32",
            .u16 => "U16",
            .u8 => "U8",
            .bool_t => "BOOL",
        };
    }

    pub fn byteSize(self: FieldDType) usize {
        return switch (self) {
            .f64, .i64, .u64 => 8,
            .f32, .i32, .u32 => 4,
            .f16, .bf16, .i16, .u16 => 2,
            .f8_e4m3, .f8_e5m2, .i8, .u8, .bool_t => 1,
        };
    }

    pub fn fromSafetensorsName(name: []const u8) !FieldDType {
        inline for (@typeInfo(FieldDType).@"enum".field_names) |field_name| {
            const dt: FieldDType = @field(FieldDType, field_name);
            if (std.mem.eql(u8, name, dt.safetensorsName())) return dt;
        }
        return error.UnsupportedFieldDType;
    }
};

pub const TensorField = struct {
    name: []const u8,
    dtype: FieldDType,
    shape: []const usize,
    data: []const u8,

    pub fn numel(self: *const TensorField) !usize {
        var n: usize = 1;
        for (self.shape) |dim| n = try mulSize(n, dim);
        return n;
    }

    pub fn validateBytes(self: *const TensorField) !void {
        const n = try self.numel();
        const expected = std.math.mul(usize, n, self.dtype.byteSize()) catch {
            return error.InvalidTensorBytes;
        };
        if (expected != self.data.len) return error.InvalidTensorBytes;
    }
};

pub const TensorFieldSet = struct {
    allocator: std.mem.Allocator,
    fields: []TensorField,

    pub fn deinit(self: *TensorFieldSet) void {
        for (self.fields) |f| {
            self.allocator.free(f.name);
            self.allocator.free(f.shape);
        }
        self.allocator.free(self.fields);
        self.* = undefined;
    }

    pub fn get(self: *const TensorFieldSet, name: []const u8) ?*const TensorField {
        for (self.fields) |*f| {
            if (std.mem.eql(u8, f.name, name)) return f;
        }
        return null;
    }
};

pub const SafetensorsMetadataEntry = struct {
    key: []const u8,
    value: []const u8,
};

fn toWriterFields(allocator: std.mem.Allocator, fields: []const TensorField) ![]hi4_act_qad.TensorField {
    const out = try allocator.alloc(hi4_act_qad.TensorField, fields.len);
    errdefer allocator.free(out);
    for (fields, 0..) |*field, i| {
        try field.validateBytes();
        const dtype = try hi4_act_qad.FieldDType.fromSafetensorsName(
            field.dtype.safetensorsName(),
        );
        out[i] = .{
            .name = field.name,
            .dtype = dtype,
            .shape = field.shape,
            .data = field.data,
        };
    }
    return out;
}

fn toWriterMetadata(
    allocator: std.mem.Allocator,
    metadata: []const SafetensorsMetadataEntry,
) ![]hi4_act_qad.SafetensorsMetadataEntry {
    const out = try allocator.alloc(hi4_act_qad.SafetensorsMetadataEntry, metadata.len);
    errdefer allocator.free(out);
    for (metadata, 0..) |entry, i| {
        out[i] = .{ .key = entry.key, .value = entry.value };
    }
    return out;
}

/// Writes a set of tensor fields as a safetensors container through the
/// canonical `hi4_act_qad` writer, preserving the HI4 field dtypes (including
/// F8_E4M3 group scales) and optional metadata.
pub fn writeTensorFieldsSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    fields: []const TensorField,
    metadata: []const SafetensorsMetadataEntry,
) !void {
    const writer_fields = try toWriterFields(allocator, fields);
    defer allocator.free(writer_fields);
    const writer_metadata = try toWriterMetadata(allocator, metadata);
    defer allocator.free(writer_metadata);
    try hi4_act_qad.writeTensorFieldsSafetensors(
        allocator,
        io,
        path,
        writer_fields,
        writer_metadata,
    );
}

/// Writes a set of tensor fields as sharded safetensors files plus
/// `model.safetensors.index.json` through the canonical `hi4_act_qad` writer.
/// Returns the owned shard plan; call `deinit` on it.
pub fn writeTensorFieldsSafetensorsSharded(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir: []const u8,
    fields: []const TensorField,
    metadata: []const SafetensorsMetadataEntry,
    budget_bytes: usize,
) !shards.Plan {
    const writer_fields = try toWriterFields(allocator, fields);
    defer allocator.free(writer_fields);
    const writer_metadata = try toWriterMetadata(allocator, metadata);
    defer allocator.free(writer_metadata);
    var act_plan = try hi4_act_qad.writeTensorFieldsSafetensorsSharded(
        allocator,
        io,
        out_dir,
        writer_fields,
        writer_metadata,
        budget_bytes,
    );
    defer act_plan.deinit();
    const ranges = try allocator.alloc(shards.ShardRange, act_plan.shards.len);
    errdefer allocator.free(ranges);
    for (act_plan.shards, 0..) |range, i| {
        ranges[i] = .{
            .field_start = range.field_start,
            .field_end = range.field_end,
            .payload_bytes = range.payload_bytes,
        };
    }
    return .{
        .allocator = allocator,
        .shards = ranges,
        .total_bytes = act_plan.total_bytes,
    };
}

fn appendTensorField(
    allocator: std.mem.Allocator,
    fields: []TensorField,
    index: *usize,
    base: []const u8,
    suffix: []const u8,
    dtype: FieldDType,
    shape: []const usize,
    data: []const u8,
) !void {
    const name = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ base, suffix });
    errdefer allocator.free(name);
    const shape_copy = try allocator.dupe(usize, shape);
    errdefer allocator.free(shape_copy);
    fields[index.*] = .{
        .name = name,
        .dtype = dtype,
        .shape = shape_copy,
        .data = data,
    };
    index.* += 1;
}

/// Port of `to_tensors_hi4`: returns the named HI4 tensor fields for one
/// Linear prefix (`base` without `.weight`). Field data borrows from `t`.
pub fn toTensorsHi4(
    allocator: std.mem.Allocator,
    t: *const Hi4Tensor,
    base: []const u8,
) !TensorFieldSet {
    try t.validate();
    const n_er = t.esc_rows.len;
    const n_ec = t.esc_cols.len;
    const count = 4 + (if (n_er > 0) @as(usize, 2) else 0) + (if (n_ec > 0) @as(usize, 3) else 0);
    const fields = try allocator.alloc(TensorField, count);
    var built: usize = 0;
    errdefer {
        for (fields[0..built]) |f| {
            allocator.free(f.name);
            allocator.free(f.shape);
        }
        allocator.free(fields);
    }

    try appendTensorField(
        allocator,
        fields,
        &built,
        base,
        HI4_TENSOR_NAMES.weight,
        .i32,
        &.{ t.rows, t.cols / 8 },
        std.mem.sliceAsBytes(t.weight),
    );
    try appendTensorField(
        allocator,
        fields,
        &built,
        base,
        HI4_TENSOR_NAMES.row_scale,
        .f16,
        &.{t.rows},
        std.mem.sliceAsBytes(t.row_scale),
    );
    try appendTensorField(
        allocator,
        fields,
        &built,
        base,
        HI4_TENSOR_NAMES.group_scale,
        .f8_e4m3,
        &.{ t.rows, t.cols / t.group },
        t.group_scale,
    );
    try appendTensorField(
        allocator,
        fields,
        &built,
        base,
        HI4_TENSOR_NAMES.rot_signs,
        .i8,
        &.{ t.cols / HI4_ROT, HI4_ROT },
        std.mem.sliceAsBytes(t.rot_signs),
    );
    if (n_er > 0) {
        try appendTensorField(
            allocator,
            fields,
            &built,
            base,
            HI4_TENSOR_NAMES.esc_rows,
            .i32,
            &.{n_er},
            std.mem.sliceAsBytes(t.esc_rows),
        );
        try appendTensorField(
            allocator,
            fields,
            &built,
            base,
            HI4_TENSOR_NAMES.esc_weight8,
            .i8,
            &.{ n_er, t.cols },
            std.mem.sliceAsBytes(t.esc_weight8),
        );
    }
    if (n_ec > 0) {
        try appendTensorField(
            allocator,
            fields,
            &built,
            base,
            HI4_TENSOR_NAMES.esc_cols,
            .i32,
            &.{n_ec},
            std.mem.sliceAsBytes(t.esc_cols),
        );
        try appendTensorField(
            allocator,
            fields,
            &built,
            base,
            HI4_TENSOR_NAMES.esc_col_weight8,
            .i8,
            &.{ t.rows, n_ec },
            std.mem.sliceAsBytes(t.esc_col_weight8),
        );
        try appendTensorField(
            allocator,
            fields,
            &built,
            base,
            HI4_TENSOR_NAMES.esc_col_scale,
            .f16,
            &.{n_ec},
            std.mem.sliceAsBytes(t.esc_col_scale),
        );
    }
    return .{ .allocator = allocator, .fields = fields };
}

// ---------------------------------------------------------------------------
// Export manifest: quantization_config, report, export plan helpers
// ---------------------------------------------------------------------------

pub const ExportOptions = struct {
    group: usize = HI4_GROUP,
    gptq: bool = true,
    qad: bool = true,
    act_order: bool = true,
    escape_rows_frac: f64 = 0.0,
    escape_cols_frac: f64 = 0.0,
    activation_qad: bool = true,
    calibrated: bool = false,
    corpus_hash: []const u8 = "",
    damp: f64 = 0.01,
    verify: bool = true,
};

fn escapeFracValid(frac: f64) bool {
    return std.math.isFinite(frac) and frac >= 0.0 and frac < 1.0;
}

pub fn validateExportOptions(options: ExportOptions) !void {
    if (!groupSupported(options.group)) return error.InvalidHi4Group;
    if (!escapeFracValid(options.escape_rows_frac)) return error.InvalidEscapeRowsFraction;
    if (!escapeFracValid(options.escape_cols_frac)) return error.InvalidEscapeColsFraction;
}

/// Python `int(round(frac * dim))` (round-half-to-even).
pub fn escapeCount(frac: f64, dim: usize) !usize {
    const raw = try escapeCountRaw(frac, dim);
    if (raw <= 0) return 0;
    return @intCast(raw);
}

fn escapeCountRaw(frac: f64, dim: usize) !i64 {
    if (!escapeFracValid(frac)) return error.InvalidEscapeFraction;
    const scaled = frac * @as(f64, @floatFromInt(dim));
    return roundHalfEvenToI64(scaled);
}

pub fn quantizeOptionsForExport(
    options: ExportOptions,
    has_hessian: bool,
    rows: usize,
    cols: usize,
) !QuantizeMatrixOptions {
    try validateExportOptions(options);
    return .{
        .group = options.group,
        .gptq = options.gptq and has_hessian,
        .lwc = true,
        .qad = options.qad,
        .damp = options.damp,
        .act_order = options.act_order and options.gptq and has_hessian,
        .escape_rows = try escapeCountRaw(options.escape_rows_frac, rows),
        .escape_cols = try escapeCountRaw(options.escape_cols_frac, cols),
    };
}

pub fn actualBpw(qbytes: u64, weights: u64) f64 {
    const denom: f64 = @floatFromInt(@max(weights, @as(u64, 1)));
    return 8.0 * @as(f64, @floatFromInt(qbytes)) / denom;
}

pub fn tensorSetPayloadBytes(t: *const Hi4Tensor) !u64 {
    try t.validate();
    const rows: u64 = @intCast(t.rows);
    const cols: u64 = @intCast(t.cols);
    const wpr: u64 = @intCast(t.cols / 8);
    const ng: u64 = @intCast(t.cols / t.group);
    var bytes: u64 = 0;
    bytes = try addU64(bytes, try mulU64(rows, try mulU64(wpr, 4)));
    bytes = try addU64(bytes, try mulU64(rows, 2));
    bytes = try addU64(bytes, try mulU64(rows, ng));
    bytes = try addU64(bytes, cols);
    if (t.esc_rows.len > 0) {
        const er: u64 = @intCast(t.esc_rows.len);
        bytes = try addU64(bytes, try mulU64(er, 4));
        bytes = try addU64(bytes, try mulU64(er, cols));
    }
    if (t.esc_cols.len > 0) {
        const ec: u64 = @intCast(t.esc_cols.len);
        bytes = try addU64(bytes, try mulU64(ec, 4));
        bytes = try addU64(bytes, try mulU64(rows, ec));
        bytes = try addU64(bytes, try mulU64(ec, 2));
    }
    return bytes;
}

fn mulU64(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch error.InvalidHi4Shape;
}

pub const QuantizationConfig = struct {
    quant_method: []const u8 = HI4_QUANT_METHOD,
    version: []const u8 = HI4_VERSION,
    group_size: usize = HI4_GROUP,
    activation_group_size: usize = HI4_GROUP,
    activation_quant: []const u8 = HI4_ACTIVATION_QUANT,
    activation_qad: bool = true,
    rotation: []const u8 = HI4_ROTATION,
    gptq: bool = false,
    qad: bool = true,
    act_order_gptq: bool = false,
    escapes_row_frac: f64 = 0.0,
    escapes_col_frac: f64 = 0.0,
    bpw: f64 = 0.0,
    calibrated: bool = false,
    corpus_hash: []const u8 = "",
    owned_hash: ?[]u8 = null,

    pub fn deinit(self: *QuantizationConfig, allocator: std.mem.Allocator) void {
        if (self.owned_hash) |h| {
            allocator.free(h);
            self.owned_hash = null;
        }
        self.corpus_hash = "";
    }
};

const EscapesJson = struct {
    row_frac: f64,
    col_frac: f64,
};

const QuantConfigJson = struct {
    quant_method: []const u8,
    version: []const u8,
    group_size: usize,
    activation_group_size: usize,
    activation_quant: []const u8,
    activation_qad: bool,
    rotation: []const u8,
    gptq: bool,
    qad: bool,
    act_order_gptq: bool,
    escapes: EscapesJson,
    bpw: f64,
    calibrated: bool,
    corpus_hash: []const u8,
};

fn toQuantConfigJson(cfg: QuantizationConfig) QuantConfigJson {
    return .{
        .quant_method = cfg.quant_method,
        .version = cfg.version,
        .group_size = cfg.group_size,
        .activation_group_size = cfg.activation_group_size,
        .activation_quant = cfg.activation_quant,
        .activation_qad = cfg.activation_qad,
        .rotation = cfg.rotation,
        .gptq = cfg.gptq,
        .qad = cfg.qad,
        .act_order_gptq = cfg.act_order_gptq,
        .escapes = .{ .row_frac = cfg.escapes_row_frac, .col_frac = cfg.escapes_col_frac },
        .bpw = cfg.bpw,
        .calibrated = cfg.calibrated,
        .corpus_hash = cfg.corpus_hash,
    };
}

pub fn quantizationConfigToJson(
    allocator: std.mem.Allocator,
    cfg: QuantizationConfig,
) ![]u8 {
    return std.json.Stringify.valueAlloc(
        allocator,
        toQuantConfigJson(cfg),
        .{ .whitespace = .indent_2 },
    );
}

pub fn buildQuantizationConfig(
    options: ExportOptions,
    actual_bpw: f64,
) !QuantizationConfig {
    try validateExportOptions(options);
    return .{
        .quant_method = HI4_QUANT_METHOD,
        .version = HI4_VERSION,
        .group_size = options.group,
        .activation_group_size = options.group,
        .activation_quant = HI4_ACTIVATION_QUANT,
        .activation_qad = options.activation_qad,
        .rotation = HI4_ROTATION,
        .gptq = options.gptq and options.calibrated,
        .qad = options.qad,
        .act_order_gptq = options.act_order and options.gptq and options.calibrated,
        .escapes_row_frac = options.escape_rows_frac,
        .escapes_col_frac = options.escape_cols_frac,
        .bpw = roundToPlaces(actual_bpw, 4),
        .calibrated = options.calibrated,
        .corpus_hash = options.corpus_hash,
        .owned_hash = null,
    };
}

fn jsonObject(v: std.json.Value) !std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
        else => error.InvalidJsonType,
    };
}

fn jsonField(obj: std.json.ObjectMap, key: []const u8) !std.json.Value {
    return obj.get(key) orelse error.MissingJsonField;
}

fn jsonString(v: std.json.Value) ![]const u8 {
    return switch (v) {
        .string => |s| s,
        else => error.InvalidJsonType,
    };
}

fn jsonBool(v: std.json.Value) !bool {
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidJsonType,
    };
}

fn jsonF64(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch error.InvalidJsonNumber,
        else => error.InvalidJsonType,
    };
}

fn jsonUsize(v: std.json.Value) !usize {
    return switch (v) {
        .integer => |i| if (i < 0) error.InvalidJsonNumber else @intCast(i),
        else => error.InvalidJsonType,
    };
}

fn jsonU64(v: std.json.Value) !u64 {
    return switch (v) {
        .integer => |i| if (i < 0) error.InvalidJsonNumber else @intCast(i),
        else => error.InvalidJsonType,
    };
}

pub fn quantizationConfigFromJson(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) !QuantizationConfig {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch
        return error.InvalidConfigJson;
    defer parsed.deinit();
    const obj = try jsonObject(parsed.value);

    const quant_method = try jsonString(try jsonField(obj, "quant_method"));
    if (!std.mem.eql(u8, quant_method, HI4_QUANT_METHOD)) return error.UnsupportedHi4Config;
    const version = try jsonString(try jsonField(obj, "version"));
    if (!std.mem.eql(u8, version, HI4_VERSION)) return error.UnsupportedHi4Config;
    const group_size = try jsonUsize(try jsonField(obj, "group_size"));
    if (!groupSupported(group_size)) return error.InvalidHi4Group;
    const activation_group_size = try jsonUsize(try jsonField(obj, "activation_group_size"));
    if (activation_group_size != group_size) return error.InvalidHi4Group;
    const activation_quant = try jsonString(try jsonField(obj, "activation_quant"));
    if (!std.mem.eql(u8, activation_quant, HI4_ACTIVATION_QUANT)) return error.UnsupportedHi4Config;
    const activation_qad = try jsonBool(try jsonField(obj, "activation_qad"));
    const rotation_raw = try jsonString(try jsonField(obj, "rotation"));
    const rotation = if (std.mem.eql(u8, rotation_raw, "none"))
        "none"
    else if (std.mem.eql(u8, rotation_raw, HI4_ROTATION))
        HI4_ROTATION
    else
        return error.UnsupportedHi4Rotation;
    const gptq = try jsonBool(try jsonField(obj, "gptq"));
    const qad = try jsonBool(try jsonField(obj, "qad"));
    const act_order_gptq = try jsonBool(try jsonField(obj, "act_order_gptq"));
    const escapes_obj = try jsonObject(try jsonField(obj, "escapes"));
    const row_frac = try jsonF64(try jsonField(escapes_obj, "row_frac"));
    const col_frac = try jsonF64(try jsonField(escapes_obj, "col_frac"));
    const bpw = try jsonF64(try jsonField(obj, "bpw"));
    const calibrated = if (obj.get("calibrated")) |v| try jsonBool(v) else false;
    const corpus_hash_raw = if (obj.get("corpus_hash")) |v| try jsonString(v) else "";
    var owned_hash: ?[]u8 = null;
    errdefer if (owned_hash) |h| allocator.free(h);
    if (corpus_hash_raw.len > 0) {
        owned_hash = try allocator.dupe(u8, corpus_hash_raw);
    }

    return .{
        .quant_method = HI4_QUANT_METHOD,
        .version = HI4_VERSION,
        .group_size = group_size,
        .activation_group_size = activation_group_size,
        .activation_quant = HI4_ACTIVATION_QUANT,
        .activation_qad = activation_qad,
        .rotation = rotation,
        .gptq = gptq,
        .qad = qad,
        .act_order_gptq = act_order_gptq,
        .escapes_row_frac = row_frac,
        .escapes_col_frac = col_frac,
        .bpw = bpw,
        .calibrated = calibrated,
        .corpus_hash = if (owned_hash) |h| h else "",
        .owned_hash = owned_hash,
    };
}

/// Replaces/inserts `config["quantization_config"]` in an existing model
/// `config.json` payload, preserving all other keys, and pretty-prints with
/// two-space indentation plus a trailing newline (`json.dumps(cfg, indent=2)`).
pub fn applyQuantizationConfigToConfigJson(
    allocator: std.mem.Allocator,
    src_config_json: []const u8,
    cfg: QuantizationConfig,
) ![]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, src_config_json, .{}) catch
        return error.InvalidConfigJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;

    const qbytes = try quantizationConfigToJson(allocator, cfg);
    defer allocator.free(qbytes);
    var qparsed = std.json.parseFromSlice(std.json.Value, allocator, qbytes, .{}) catch
        return error.OutOfMemory;
    defer qparsed.deinit();
    parsed.value.object.put(allocator, "quantization_config", qparsed.value) catch return error.OutOfMemory;

    const body = std.json.Stringify.valueAlloc(
        allocator,
        parsed.value,
        .{ .whitespace = .indent_2 },
    ) catch return error.OutOfMemory;
    errdefer allocator.free(body);
    const out = try allocator.alloc(u8, body.len + 1);
    @memcpy(out[0..body.len], body);
    out[body.len] = '\n';
    allocator.free(body);
    return out;
}

pub const SqnrSample = struct {
    name: []const u8,
    db: f64,
};

pub const SqnrEntry = struct {
    name: []u8,
    sqnr_db: f64,
};

pub const ExportReport = struct {
    quant_method: []const u8 = HI4_QUANT_METHOD,
    version: []const u8 = HI4_VERSION,
    quantized_layers: usize = 0,
    non_quant_tensors: usize = 0,
    weights: u64 = 0,
    bpw: f64 = 0.0,
    elapsed_s: f64 = 0.0,
    sqnr_db: []SqnrEntry = &.{},
    sqnr_min_db: ?f64 = null,
    calibrated: bool = false,
    gptq: bool = false,
    act_order: bool = false,
    qad: bool = false,
    activation_qad: bool = false,
    group_size: usize = HI4_GROUP,
    activation_group_size: usize = HI4_GROUP,
    corpus_hash: []const u8 = "",
    owned_hash: ?[]u8 = null,

    pub fn deinit(self: *ExportReport, allocator: std.mem.Allocator) void {
        for (self.sqnr_db) |entry| allocator.free(entry.name);
        if (self.sqnr_db.len != 0) allocator.free(self.sqnr_db);
        if (self.owned_hash) |h| allocator.free(h);
        self.* = .{};
    }
};

/// Port of `_sqnr`: 10*log10(sum(x^2) / max(sum((x-y)^2), 1e-30)) in f64.
pub fn sqnrDb(x: []const f32, y: []const f32) !f64 {
    if (x.len != y.len) return error.InvalidInputShape;
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (x, y) |xv, yv| {
        const xd: f64 = @floatCast(xv);
        const yd: f64 = @floatCast(yv);
        num += xd * xd;
        const d = xd - yd;
        den += d * d;
    }
    const floor_den = @max(den, 1e-30);
    return 10.0 * std.math.log10(num / floor_den);
}

pub fn buildExportReportWithOptions(
    allocator: std.mem.Allocator,
    options: ExportOptions,
    quantized_layers: usize,
    non_quant_tensors: usize,
    weights: u64,
    qbytes: u64,
    elapsed_s: f64,
    sqnr_samples: ?[]const SqnrSample,
) !ExportReport {
    try validateExportOptions(options);
    var report = try buildExportReport(
        allocator,
        quantized_layers,
        non_quant_tensors,
        weights,
        qbytes,
        elapsed_s,
        sqnr_samples,
    );
    errdefer report.deinit(allocator);
    report.calibrated = options.calibrated;
    report.gptq = options.gptq and options.calibrated;
    report.act_order = options.act_order and options.gptq and options.calibrated;
    report.qad = options.qad;
    report.activation_qad = options.activation_qad;
    report.group_size = options.group;
    report.activation_group_size = options.group;
    if (options.corpus_hash.len > 0) {
        const hash = try allocator.dupe(u8, options.corpus_hash);
        report.corpus_hash = hash;
        report.owned_hash = hash;
    }
    return report;
}

pub fn buildExportReport(
    allocator: std.mem.Allocator,
    quantized_layers: usize,
    non_quant_tensors: usize,
    weights: u64,
    qbytes: u64,
    elapsed_s: f64,
    sqnr_samples: ?[]const SqnrSample,
) !ExportReport {
    var entries: []SqnrEntry = &.{};
    var min_db: ?f64 = null;
    if (sqnr_samples) |samples| {
        if (samples.len > 0) {
            entries = try allocator.alloc(SqnrEntry, samples.len);
            var built: usize = 0;
            errdefer {
                for (entries[0..built]) |entry| allocator.free(entry.name);
                allocator.free(entries);
            }
            for (samples) |sample| {
                const name = try allocator.dupe(u8, sample.name);
                entries[built] = .{
                    .name = name,
                    .sqnr_db = roundToPlaces(sample.db, 3),
                };
                built += 1;
            }
            var m = entries[0].sqnr_db;
            for (entries[1..]) |entry| {
                if (entry.sqnr_db < m) m = entry.sqnr_db;
            }
            min_db = m;
        }
    }
    return .{
        .quant_method = HI4_QUANT_METHOD,
        .version = HI4_VERSION,
        .quantized_layers = quantized_layers,
        .non_quant_tensors = non_quant_tensors,
        .weights = weights,
        .bpw = roundToPlaces(actualBpw(qbytes, weights), 4),
        .elapsed_s = roundToPlaces(elapsed_s, 1),
        .sqnr_db = entries,
        .sqnr_min_db = min_db,
    };
}

pub fn exportReportToJson(
    allocator: std.mem.Allocator,
    report: ExportReport,
) ![]u8 {
    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var w: std.json.Stringify = .{
        .writer = &out.writer,
        .options = .{ .whitespace = .indent_2 },
    };
    try w.beginObject();
    try w.objectField("quant_method");
    try w.write(report.quant_method);
    try w.objectField("version");
    try w.write(report.version);
    try w.objectField("quantized_layers");
    try w.write(report.quantized_layers);
    try w.objectField("non_quant_tensors");
    try w.write(report.non_quant_tensors);
    try w.objectField("weights");
    try w.write(report.weights);
    try w.objectField("bpw");
    try w.write(report.bpw);
    try w.objectField("elapsed_s");
    try w.write(report.elapsed_s);
    try w.objectField("calibrated");
    try w.write(report.calibrated);
    try w.objectField("gptq");
    try w.write(report.gptq);
    try w.objectField("act_order");
    try w.write(report.act_order);
    try w.objectField("qad");
    try w.write(report.qad);
    try w.objectField("activation_qad");
    try w.write(report.activation_qad);
    try w.objectField("group_size");
    try w.write(report.group_size);
    try w.objectField("activation_group_size");
    try w.write(report.activation_group_size);
    try w.objectField("corpus_hash");
    try w.write(report.corpus_hash);
    if (report.sqnr_db.len > 0) {
        try w.objectField("sqnr_db");
        try w.beginObject();
        for (report.sqnr_db) |entry| {
            try w.objectField(entry.name);
            try w.write(entry.sqnr_db);
        }
        try w.endObject();
        try w.objectField("sqnr_min_db");
        const min_db = report.sqnr_min_db orelse return error.InvalidExportReport;
        try w.write(min_db);
    }
    try w.endObject();
    try out.writer.writeByte('\n');
    return out.toOwnedSlice();
}

pub fn exportReportFromJson(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) !ExportReport {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch
        return error.InvalidExportReport;
    defer parsed.deinit();
    const obj = try jsonObject(parsed.value);
    const quant_method = try jsonString(try jsonField(obj, "quant_method"));
    if (!std.mem.eql(u8, quant_method, HI4_QUANT_METHOD)) return error.InvalidExportReport;
    const version = try jsonString(try jsonField(obj, "version"));
    if (!std.mem.eql(u8, version, HI4_VERSION)) return error.InvalidExportReport;
    const quantized_layers = try jsonUsize(try jsonField(obj, "quantized_layers"));
    const non_quant_tensors = try jsonUsize(try jsonField(obj, "non_quant_tensors"));
    const weights = try jsonU64(try jsonField(obj, "weights"));
    const bpw = try jsonF64(try jsonField(obj, "bpw"));
    const elapsed_s = try jsonF64(try jsonField(obj, "elapsed_s"));

    var list: std.ArrayList(SqnrEntry) = .empty;
    errdefer {
        for (list.items) |entry| allocator.free(entry.name);
        list.deinit(allocator);
    }
    var min_db: ?f64 = null;
    if (obj.get("sqnr_db")) |sv| {
        const sobj = try jsonObject(sv);
        var it = sobj.iterator();
        while (it.next()) |entry| {
            const name = try allocator.dupe(u8, entry.key_ptr.*);
            errdefer allocator.free(name);
            const val = try jsonF64(entry.value_ptr.*);
            try list.append(allocator, .{ .name = name, .sqnr_db = val });
        }
        if (obj.get("sqnr_min_db")) |mv| {
            min_db = try jsonF64(mv);
        } else if (list.items.len > 0) {
            var m = list.items[0].sqnr_db;
            for (list.items[1..]) |entry| {
                if (entry.sqnr_db < m) m = entry.sqnr_db;
            }
            min_db = m;
        }
    }
    const entries = try list.toOwnedSlice(allocator);
    errdefer {
        for (entries) |entry| allocator.free(entry.name);
        allocator.free(entries);
    }
    const calibrated = if (obj.get("calibrated")) |v| try jsonBool(v) else false;
    const gptq = if (obj.get("gptq")) |v| try jsonBool(v) else false;
    const act_order = if (obj.get("act_order")) |v| try jsonBool(v) else false;
    const qad = if (obj.get("qad")) |v| try jsonBool(v) else false;
    const activation_qad = if (obj.get("activation_qad")) |v| try jsonBool(v) else false;
    const group_size = if (obj.get("group_size")) |v| try jsonUsize(v) else HI4_GROUP;
    const activation_group_size = if (obj.get("activation_group_size")) |v|
        try jsonUsize(v)
    else
        group_size;
    const corpus_hash_raw = if (obj.get("corpus_hash")) |v| try jsonString(v) else "";
    var owned_hash: ?[]u8 = null;
    errdefer if (owned_hash) |h| allocator.free(h);
    if (corpus_hash_raw.len > 0) {
        owned_hash = try allocator.dupe(u8, corpus_hash_raw);
    }
    return .{
        .quant_method = HI4_QUANT_METHOD,
        .version = HI4_VERSION,
        .quantized_layers = quantized_layers,
        .non_quant_tensors = non_quant_tensors,
        .weights = weights,
        .bpw = bpw,
        .elapsed_s = elapsed_s,
        .sqnr_db = entries,
        .sqnr_min_db = min_db,
        .calibrated = calibrated,
        .gptq = gptq,
        .act_order = act_order,
        .qad = qad,
        .activation_qad = activation_qad,
        .group_size = group_size,
        .activation_group_size = activation_group_size,
        .corpus_hash = if (owned_hash) |h| h else "",
        .owned_hash = owned_hash,
    };
}

// ---------------------------------------------------------------------------
// HI4 tensor eligibility (shared v6 eligibility primitives)
// ---------------------------------------------------------------------------

pub const TILE_H_V6: usize = 16;
pub const DEFAULT_ROT_IN: usize = 128;

pub const NamePredicate = struct {
    ctx: ?*anyopaque = null,
    func: *const fn (ctx: ?*anyopaque, name: []const u8) bool,

    pub fn matches(self: NamePredicate, name: []const u8) bool {
        return self.func(self.ctx, name);
    }
};

pub const TensorMeta = struct {
    name: []const u8,
    rank: usize = 2,
    rows: usize = 0,
    cols: usize = 0,
    is_floating: bool = true,
};

pub const V6EligibilityOptions = struct {
    include: ?NamePredicate = null,
    exclude: ?NamePredicate = null,
    hard_exclude: ?NamePredicate = null,
    plain6_include: ?NamePredicate = null,
    tier6_include: ?NamePredicate = null,
    plain8_include: ?NamePredicate = null,
    row_table_include: ?NamePredicate = null,
    rot_in: usize = DEFAULT_ROT_IN,
};

/// HI2 v6.2 linear eligibility from `export_v6.is_eligible_v6`:
/// rows % 16 == 0 (nonempty), cols % rot_in == 0, with hard-exclude and tier
/// override predicates. Pattern matching stays an injected predicate.
pub fn isEligibleV6Tensor(
    meta: TensorMeta,
    options: V6EligibilityOptions,
) bool {
    if (meta.rank != 2) return false;
    if (!std.mem.endsWith(u8, meta.name, ".weight")) return false;
    if (!meta.is_floating) return false;
    if (meta.cols == 0 or options.rot_in == 0) return false;
    if ((meta.cols % options.rot_in) != 0) return false;
    if (meta.rows < TILE_H_V6 or (meta.rows % TILE_H_V6) != 0) return false;
    if (options.row_table_include) |pred| {
        if (pred.matches(meta.name)) return false;
    }
    if (options.hard_exclude) |pred| {
        if (pred.matches(meta.name)) return false;
    }
    if (options.include) |pred| {
        if (!pred.matches(meta.name)) return false;
    }
    if (options.plain8_include) |pred| {
        if (pred.matches(meta.name)) return true;
    }
    if (options.tier6_include) |pred| {
        if (pred.matches(meta.name)) return true;
    }
    if (options.plain6_include) |pred| {
        if (pred.matches(meta.name)) return true;
    }
    if (options.exclude) |pred| {
        return !pred.matches(meta.name);
    }
    return true;
}

fn endsWithWordDot(name: []const u8, word: []const u8) bool {
    if (std.mem.startsWith(u8, name, word) and name.len > word.len and name[word.len] == '.') return true;
    var start: usize = 0;
    while (start < name.len) {
        const pos = std.mem.indexOfPos(u8, name, start, word) orelse return false;
        const prev_ok = pos > 0 and name[pos - 1] == '.';
        const end = pos + word.len;
        const next_ok = end < name.len and name[end] == '.';
        if (prev_ok and next_ok) return true;
        start = pos + 1;
    }
    return false;
}

fn hasNgramShard(name: []const u8) bool {
    const needle = "ngram_embedding.shard_";
    const pos = std.mem.indexOf(u8, name, needle) orelse return false;
    const after = pos + needle.len;
    if (after >= name.len or !std.ascii.isDigit(name[after])) return false;
    return true;
}

/// Shared v6 hard-exclude matcher from `streaming_v6.hardExcludeV6Matcher`.
fn matchHardExcludeV6Core(name: []const u8) bool {
    const constants = [_][]const u8{
        "norm",
        "router",
        "indexer",
        "conv1d",
        "hyper_connection",
        "shared_expert_gate",
        "engram_layer.multi_head_embedding",
        "hc_head",
        "hc_attn_layer",
        "hc_mlp_layer",
        "attn_hc",
        "ffn_hc",
    };
    for (constants) |needle| {
        if (std.mem.indexOf(u8, name, needle) != null) return true;
    }
    if (std.mem.endsWith(u8, name, ".mlp.gate") or std.mem.endsWith(u8, name, ".mlp.gate.weight")) return true;
    if (std.mem.endsWith(u8, name, ".in_proj_a") or std.mem.endsWith(u8, name, ".in_proj_a.weight") or
        std.mem.endsWith(u8, name, ".in_proj_b") or std.mem.endsWith(u8, name, ".in_proj_b.weight"))
    {
        return true;
    }
    if (std.mem.indexOf(u8, name, ".ple.key_proj") != null or
        std.mem.indexOf(u8, name, ".ple.value_proj") != null or
        std.mem.indexOf(u8, name, ".ple.conv1d") != null)
    {
        return true;
    }
    const boundary_words = [_][]const u8{ "visual", "mtp", "vit", "vision_tower", "dfly_layers" };
    for (boundary_words) |w| {
        if (endsWithWordDot(name, w)) return true;
    }
    if (hasNgramShard(name)) return true;
    if (std.mem.endsWith(u8, name, ".bias")) return true;
    return false;
}

fn matchHardExcludeV6(_: ?*anyopaque, name: []const u8) bool {
    return matchHardExcludeV6Core(name);
}

pub fn defaultHardExcludeV6Predicate() NamePredicate {
    return .{ .func = &matchHardExcludeV6 };
}

/// HI4 linear eligibility: applies the shared v6 eligibility rules with
/// `rot_in = 128`, injected include/exclude predicates, and the shared v6
/// hard-exclude matcher (mirrors `hi4_export._eligible_modules`).
pub fn isEligibleHi4Tensor(
    meta: TensorMeta,
    include: ?NamePredicate,
    exclude: ?NamePredicate,
) bool {
    return isEligibleV6Tensor(meta, .{
        .include = include,
        .exclude = exclude,
        .hard_exclude = defaultHardExcludeV6Predicate(),
        .rot_in = HI4_ROT,
    });
}

// ---------------------------------------------------------------------------
// Checkpoint loading (load_dequantized_hi4 over in-memory tensor fields)
// ---------------------------------------------------------------------------

pub const RotationMode = enum {
    had,
    none,
};

pub fn parseRotationFromConfig(
    allocator: std.mem.Allocator,
    config_json: []const u8,
) !RotationMode {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, config_json, .{}) catch
        return error.InvalidConfigJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;
    const qc_val = parsed.value.object.get("quantization_config") orelse return .had;
    switch (qc_val) {
        .null => return .had,
        .object => |qc| {
            const rv = qc.get("rotation") orelse return .had;
            return switch (rv) {
                .string => |s| if (std.mem.eql(u8, s, "none")) .none else .had,
                .null => .had,
                else => .had,
            };
        },
        else => return error.InvalidConfigJson,
    }
}

pub const LoadedTensor = struct {
    name: []u8,
    dtype: FieldDType,
    shape: []usize,
    data: []const u8,
    owned_f32: ?[]f32 = null,
};

pub const LoadedCheckpoint = struct {
    allocator: std.mem.Allocator,
    tensors: []LoadedTensor,

    pub fn deinit(self: *LoadedCheckpoint) void {
        for (self.tensors) |*t| freeLoadedTensor(self.allocator, t);
        if (self.tensors.len != 0) self.allocator.free(self.tensors);
        self.* = undefined;
    }

    pub fn get(self: *const LoadedCheckpoint, name: []const u8) ?*const LoadedTensor {
        for (self.tensors) |*t| {
            if (std.mem.eql(u8, t.name, name)) return t;
        }
        return null;
    }

    pub fn getF32(self: *const LoadedCheckpoint, name: []const u8) !?[]const f32 {
        const t = self.get(name) orelse return null;
        if (t.dtype != .f32) return error.InvalidTensorDType;
        if (t.data.len % 4 != 0) return error.InvalidTensorBytes;
        if ((@intFromPtr(t.data.ptr) & (@alignOf(f32) - 1)) != 0) {
            return error.MisalignedTensorData;
        }
        const ptr: [*]const f32 = @ptrCast(@alignCast(t.data.ptr));
        return ptr[0 .. t.data.len / 4];
    }
};

fn freeLoadedTensor(allocator: std.mem.Allocator, t: *LoadedTensor) void {
    allocator.free(t.name);
    allocator.free(t.shape);
    if (t.owned_f32) |s| {
        if (s.len != 0) allocator.free(s);
    }
    t.* = .{
        .name = &.{},
        .dtype = .f32,
        .shape = &.{},
        .data = &.{},
    };
}

const Hi4LayerParts = struct {
    weight: ?*const TensorField = null,
    row_scale: ?*const TensorField = null,
    group_scale: ?*const TensorField = null,
    rot_signs: ?*const TensorField = null,
    esc_rows: ?*const TensorField = null,
    esc_weight8: ?*const TensorField = null,
    esc_cols: ?*const TensorField = null,
    esc_col_weight8: ?*const TensorField = null,
    esc_col_scale: ?*const TensorField = null,
};

fn requireFieldDType(field: *const TensorField, allowed: []const FieldDType) !void {
    for (allowed) |dt| {
        if (field.dtype == dt) return;
    }
    return error.InvalidHi4FieldDType;
}

fn requireShapeLen(field: *const TensorField, len: usize) !void {
    if (field.shape.len != len) return error.InvalidHi4FieldShape;
}

fn appendLoadedTensor(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(LoadedTensor),
    name: []u8,
    dtype: FieldDType,
    shape: []usize,
    data: []const u8,
    owned_f32: ?[]f32,
) !void {
    list.append(allocator, .{
        .name = name,
        .dtype = dtype,
        .shape = shape,
        .data = data,
        .owned_f32 = owned_f32,
    }) catch |err| {
        allocator.free(name);
        allocator.free(shape);
        if (owned_f32) |s| if (s.len != 0) allocator.free(s);
        return err;
    };
}

pub const Hi4Version = enum {
    v0,
    v1,
    v2,
};

pub const Hi4ConfigParams = struct {
    version: Hi4Version = .v0,
    had_block: usize = HI4_ROT,
    midrise16: bool = false,
    use_asym_zp: bool = false,
};

pub fn parseHi4ConfigParams(allocator: std.mem.Allocator, config_json: []const u8) !Hi4ConfigParams {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, config_json, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidConfigJson,
    };
    const qc_val = root.get("quantization_config") orelse return .{};
    const qc = switch (qc_val) {
        .object => |o| o,
        .null => return .{},
        else => return error.InvalidConfigJson,
    };
    var version: Hi4Version = .v0;
    if (qc.get("version")) |ver_val| {
        const ver = switch (ver_val) {
            .string => |s| s,
            else => return error.InvalidConfigJson,
        };
        if (std.mem.eql(u8, ver, HI4_V2_VERSION)) {
            version = .v2;
        } else if (std.mem.eql(u8, ver, HI4_V1_VERSION)) {
            version = .v1;
        } else if (std.mem.eql(u8, ver, HI4_VERSION)) {
            version = .v0;
        } else {
            return error.UnsupportedHi4Version;
        }
    }
    var had_block: usize = HI4_ROT;
    if (qc.get("had_block")) |hb_val| {
        const hb_i = switch (hb_val) {
            .integer => |v| v,
            else => return error.InvalidConfigJson,
        };
        if (hb_i <= 0) return error.InvalidHi4HadBlock;
        had_block = @intCast(hb_i);
        if (!hadBlockSupported(had_block)) return error.InvalidHi4HadBlock;
    }
    var midrise16: bool = (version == .v2);
    if (qc.get("midrise16")) |mr_val| {
        midrise16 = switch (mr_val) {
            .bool => |b| b,
            else => return error.InvalidConfigJson,
        };
    }
    var use_asym_zp: bool = false;
    if (qc.get("use_asym_zp")) |zp_val| {
        use_asym_zp = switch (zp_val) {
            .bool => |b| b,
            else => return error.InvalidConfigJson,
        };
    }
    return .{
        .version = version,
        .had_block = had_block,
        .midrise16 = midrise16,
        .use_asym_zp = use_asym_zp,
    };
}

fn parseIsHi4V1FromConfig(allocator: std.mem.Allocator, config_json: []const u8) !bool {
    const p = try parseHi4ConfigParams(allocator, config_json);
    return p.version == .v1;
}

fn applyPreFwhtEscColsBytes(
    parts: Hi4ByteParts,
    rows: usize,
    cols: usize,
    out: []f32,
) !void {
    if (parts.esc_cols.len == 0) return;
    const n_ec = parts.esc_cols.len / 4;
    for (0..n_ec) |ei| {
        const c_raw = readI32Le(parts.esc_cols, ei);
        if (c_raw < 0 or @as(usize, @intCast(c_raw)) >= cols) {
            return error.InvalidHi4EscapeIndex;
        }
        const c: usize = @intCast(c_raw);
        const cscale = readF16Le(parts.esc_col_scale, ei);
        for (0..rows) |ri| {
            const q8f: f32 = @floatFromInt(readI8(parts.esc_col_weight8, ri * n_ec + ei));
            // Overwrite (not +=) so FWHT quantization leakage from the main
            // int4 stream cannot multiply onto massive outlier activations.
            out[ri * cols + c] = q8f * cscale;
        }
    }
}

/// Port of `load_dequantized_hi4` over in-memory checkpoint fields: groups
/// `.hi4_*` fields into layer tensors, dequantizes them, optionally unrotates
/// (`rotation != "none"`), and passes non-HI4 tensors through unchanged.
/// When `quantization_config.version == "hi4-v1"`, `esc_cols` are applied
/// pre-FWHT (after unrotating the main int4 matrix); otherwise `hi4-v0`
/// post-FWHT semantics are preserved unchanged.
/// Passed-through `data` borrows from `fields`; dequantized weights own f32
/// storage in `LoadedCheckpoint`.
pub fn loadDequantizedHi4(
    allocator: std.mem.Allocator,
    config_json: []const u8,
    fields: []const TensorField,
) !LoadedCheckpoint {
    const rotation = try parseRotationFromConfig(allocator, config_json);
    const cfg_params = try parseHi4ConfigParams(allocator, config_json);
    const is_v1 = cfg_params.version == .v1;
    const is_v2 = cfg_params.version == .v2;
    if (is_v2 and rotation == .none) {
        return error.UnsupportedHi4V2Rotation;
    }
    const pre_fwht_esc = is_v1 or is_v2;
    const use_midrise = cfg_params.midrise16;
    const had_block = cfg_params.had_block;

    var list: std.ArrayList(LoadedTensor) = .empty;
    errdefer {
        for (list.items) |*t| freeLoadedTensor(allocator, t);
        list.deinit(allocator);
    }
    var parts_map: std.StringArrayHashMapUnmanaged(Hi4LayerParts) = .empty;
    defer parts_map.deinit(allocator);

    for (fields) |*field| {
        try field.validateBytes();
        if (std.mem.lastIndexOf(u8, field.name, ".hi4_")) |pos| {
            const base = field.name[0..pos];
            const suffix = field.name[pos + ".hi4_".len ..];
            const gop = try parts_map.getOrPut(allocator, base);
            if (!gop.found_existing) gop.value_ptr.* = .{};
            if (std.mem.eql(u8, suffix, "weight")) {
                gop.value_ptr.weight = field;
            } else if (std.mem.eql(u8, suffix, "row_scale")) {
                gop.value_ptr.row_scale = field;
            } else if (std.mem.eql(u8, suffix, "group_scale")) {
                gop.value_ptr.group_scale = field;
            } else if (std.mem.eql(u8, suffix, "rot_signs")) {
                gop.value_ptr.rot_signs = field;
            } else if (std.mem.eql(u8, suffix, "esc_rows")) {
                gop.value_ptr.esc_rows = field;
            } else if (std.mem.eql(u8, suffix, "esc_weight8")) {
                gop.value_ptr.esc_weight8 = field;
            } else if (std.mem.eql(u8, suffix, "esc_cols")) {
                gop.value_ptr.esc_cols = field;
            } else if (std.mem.eql(u8, suffix, "esc_col_weight8")) {
                gop.value_ptr.esc_col_weight8 = field;
            } else if (std.mem.eql(u8, suffix, "esc_col_scale")) {
                gop.value_ptr.esc_col_scale = field;
            }
        } else {
            const name = try allocator.dupe(u8, field.name);
            errdefer allocator.free(name);
            const shape = try allocator.dupe(usize, field.shape);
            errdefer allocator.free(shape);
            try list.append(allocator, .{
                .name = name,
                .dtype = field.dtype,
                .shape = shape,
                .data = field.data,
                .owned_f32 = null,
            });
        }
    }

    var it = parts_map.iterator();
    while (it.next()) |entry| {
        const base = entry.key_ptr.*;
        const parts = entry.value_ptr.*;
        const weight = parts.weight orelse return error.InvalidHi4Fields;
        const row_scale = parts.row_scale orelse return error.InvalidHi4Fields;
        const group_scale = parts.group_scale orelse return error.InvalidHi4Fields;
        const rot_signs = parts.rot_signs orelse return error.InvalidHi4Fields;

        try requireFieldDType(weight, &.{ .i32, .u32 });
        try requireShapeLen(weight, 2);
        const rows = weight.shape[0];
        const words_per_row = weight.shape[1];
        const cols = try mulSize(words_per_row, 8);
        if (cols == 0 or cols % HI4_ROT != 0) return error.InvalidHi4Shape;

        try requireFieldDType(row_scale, &.{.f16});
        try requireShapeLen(row_scale, 1);
        if (row_scale.shape[0] != rows) return error.InvalidHi4FieldShape;

        try requireFieldDType(group_scale, &.{.f8_e4m3});
        try requireShapeLen(group_scale, 2);
        if (group_scale.shape[0] != rows or group_scale.shape[1] == 0) {
            return error.InvalidHi4FieldShape;
        }
        const ng = group_scale.shape[1];
        if (cols % ng != 0) return error.InvalidHi4Group;
        const group = cols / ng;
        if (group == 0 or cols % group != 0) return error.InvalidHi4Group;

        try requireFieldDType(rot_signs, &.{.i8});
        try requireShapeLen(rot_signs, 2);
        if (rot_signs.shape[0] * rot_signs.shape[1] != cols or
            (rot_signs.shape[1] != had_block and rot_signs.shape[1] != HI4_ROT))
        {
            return error.InvalidHi4FieldShape;
        }

        var byte_parts: Hi4ByteParts = .{
            .weight = weight.data,
            .row_scale = row_scale.data,
            .group_scale = group_scale.data,
        };

        if (parts.esc_rows) |er_field| {
            try requireFieldDType(er_field, &.{.i32});
            try requireShapeLen(er_field, 1);
            if (er_field.shape[0] > 0) {
                const ew = parts.esc_weight8 orelse return error.InvalidHi4Fields;
                try requireFieldDType(ew, &.{.i8});
                try requireShapeLen(ew, 2);
                if (ew.shape[0] != er_field.shape[0] or ew.shape[1] != cols) {
                    return error.InvalidHi4FieldShape;
                }
                byte_parts.esc_rows = er_field.data;
                byte_parts.esc_weight8 = ew.data;
            }
        }
        if (parts.esc_cols) |ec_field| {
            try requireFieldDType(ec_field, &.{.i32});
            try requireShapeLen(ec_field, 1);
            if (ec_field.shape[0] > 0) {
                const ecw = parts.esc_col_weight8 orelse return error.InvalidHi4Fields;
                const ecs = parts.esc_col_scale orelse return error.InvalidHi4Fields;
                try requireFieldDType(ecw, &.{.i8});
                try requireShapeLen(ecw, 2);
                if (ecw.shape[0] != rows or ecw.shape[1] != ec_field.shape[0]) {
                    return error.InvalidHi4FieldShape;
                }
                try requireFieldDType(ecs, &.{.f16});
                try requireShapeLen(ecs, 1);
                if (ecs.shape[0] != ec_field.shape[0]) return error.InvalidHi4FieldShape;
                byte_parts.esc_cols = ec_field.data;
                byte_parts.esc_col_weight8 = ecw.data;
                byte_parts.esc_col_scale = ecs.data;
            }
        }

        const dense = try allocator.alloc(f32, try mulSize(rows, cols));
        errdefer allocator.free(dense);
        const dense_view = try F32Mut.init(dense, rows, cols);
        try dequantizeHi4BytesIntoMode(byte_parts, rows, cols, group, !pre_fwht_esc, use_midrise, dense_view);
        if (rotation != .none) {
            if (is_v2) {
                const signs_i8: []const i8 = std.mem.bytesAsSlice(i8, rot_signs.data);
                try hi4_act_qad.unrotateActivationHadInPlace(dense, rows, cols, had_block, signs_i8);
            } else {
                for (0..rows) |r| {
                    try kir.unrot1dSeed(dense[r * cols ..][0..cols], 0, kir.SEED_COL);
                }
            }
        }
        if (pre_fwht_esc) {
            try applyPreFwhtEscColsBytes(byte_parts, rows, cols, dense);
        }

        const name = try std.fmt.allocPrint(allocator, "{s}.weight", .{base});
        errdefer allocator.free(name);
        const shape = try allocator.alloc(usize, 2);
        errdefer allocator.free(shape);
        shape[0] = rows;
        shape[1] = cols;
        try list.append(allocator, .{
            .name = name,
            .dtype = .f32,
            .shape = shape,
            .data = std.mem.sliceAsBytes(dense),
            .owned_f32 = dense,
        });
    }

    const tensors = try list.toOwnedSlice(allocator);
    return .{ .allocator = allocator, .tensors = tensors };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn f32Bits(x: f32) u32 {
    return @bitCast(x);
}

fn f16Bits(x: f16) u16 {
    return @bitCast(x);
}

fn f16FromBits(bits: u16) f16 {
    return @bitCast(bits);
}

fn expectBitsEqual(actual: f32, expected_bits: u32) !void {
    try std.testing.expectEqual(expected_bits, f32Bits(actual));
}

fn expectBitsSlice(actual: []const f32, expected_bits: []const u32) !void {
    try std.testing.expectEqual(expected_bits.len, actual.len);
    for (actual, expected_bits) |a, e| {
        try std.testing.expectEqual(e, f32Bits(a));
    }
}

test "hi4 e4m3 encode/decode reference" {
    try std.testing.expectEqual(@as(u8, 0x00), e4m3FromF32(0.0));
    try std.testing.expectEqual(@as(u8, 0x80), e4m3FromF32(-0.0));
    try std.testing.expectEqual(@as(u8, 0x00), e4m3FromF32(0.0009765625));
    try std.testing.expectEqual(@as(u8, 0x01), e4m3FromF32(0.001));
    try std.testing.expectEqual(@as(u8, 0x01), e4m3FromF32(0.001953125));
    try std.testing.expectEqual(@as(u8, 0x02), e4m3FromF32(0.0029296875));
    try std.testing.expectEqual(@as(u8, 0x02), e4m3FromF32(0.0048828125));
    try std.testing.expectEqual(@as(u8, 0x08), e4m3FromF32(0.0146484375));
    try std.testing.expectEqual(@as(u8, 0x08), e4m3FromF32(0.015625));
    try std.testing.expectEqual(@as(u8, 0x7E), e4m3FromF32(448.0));
    try std.testing.expectEqual(@as(u8, 0x7E), e4m3FromF32(448.1));
    try std.testing.expectEqual(@as(u8, 0x7E), e4m3FromF32(449.0));
    try std.testing.expectEqual(@as(u8, 0x7E), e4m3FromF32(std.math.inf(f32)));
    try std.testing.expectEqual(@as(u8, 0xFE), e4m3FromF32(-std.math.inf(f32)));
    try std.testing.expectEqual(@as(u8, 0x7F), e4m3FromF32(std.math.nan(f32)));
    try std.testing.expectEqual(@as(u8, 0xFF), e4m3FromF32(-std.math.nan(f32)));

    try std.testing.expectEqual(@as(f32, 0.0), e4m3ToF32(0x00));
    try std.testing.expectEqual(@as(u32, 0x80000000), f32Bits(e4m3ToF32(0x80)));
    try std.testing.expectEqual(@as(f32, 0.001953125), e4m3ToF32(0x01));
    try std.testing.expectEqual(@as(f32, 0.5), e4m3ToF32(0x30));
    try std.testing.expectEqual(@as(f32, 448.0), e4m3ToF32(0x7E));
    try std.testing.expectEqual(@as(f32, -448.0), e4m3ToF32(0xFE));
    try std.testing.expect(std.math.isNan(e4m3ToF32(0x7F)));
    try std.testing.expect(std.math.isNan(e4m3ToF32(0xFF)));
}

test "hi4 int4 packing and sdot8/sdot4 semantics" {
    var q_buf = [_]i8{ -8, 7, -1, 0, 1, -2, 3, -4 };
    var words_buf = [_]u32{0};
    const qv = try I8View.init(q_buf[0..], 1, 8);
    const wv = try U32Mut.init(words_buf[0..], 1, 1);
    try packInt4(qv, wv);
    try std.testing.expectEqual(@as(u32, 0xC3E10F78), words_buf[0]);

    var unpacked: [8]i8 = @splat(0);
    const uv = try I8Mut.init(unpacked[0..], 1, 8);
    try unpackInt4(try U32View.init(words_buf[0..], 1, 1), uv);
    try std.testing.expectEqualSlices(i8, &q_buf, &unpacked);

    const wa: u32 = 0xCDEF4321;
    const wb: u32 = 0x4D210F78;
    try std.testing.expectEqual(@as(i32, -9), dot8I4(wa, wb, 0));
    try std.testing.expectEqual(@as(i32, 0), wordSum(wa));
    try std.testing.expectEqual(@as(u32, 0x04030201), widenI4Lo(wa));
    try std.testing.expectEqual(@as(u32, 0xFCFDFEFF), widenI4Hi(wa));
    try std.testing.expectEqual(@as(u32, 0xFC03FE01), packI8x4(1, -2, 3, -4));
    try std.testing.expectEqual(@as(u32, 0xFA05807F), packI8x4(127, -128, 5, -6));
    try std.testing.expectEqual(@as(i32, 422), dot4I8(0xFC03FE01, 0xFA05807F, 0));
    try std.testing.expectEqual(@as(f32, 0.5), e4m3ToF32(0x30));
    try expectBitsEqual(groupOut(0.5, 0x30, 0.25, 0.125, 10, 200), 0x414D0000);

    var weight_words = [_]u32{0xCDEF4321};
    var sums_buf = [_]i32{0};
    const sum_view = try I32Mut.init(sums_buf[0..], 1, 1);
    try prepGroupSums(try U32View.init(weight_words[0..], 1, 1), 8, sum_view);
    try std.testing.expectEqual(@as(i32, 0), sums_buf[0]);
}

test "hi4 dequantize known vectors and escapes match Python" {
    const allocator = std.testing.allocator;

    // Fixture 1: R=1, K=128, G=32.
    var weight1: [16]u32 = undefined;
    for (0..16) |i| {
        weight1[i] = if ((i & 1) == 0) 0xc5e7092b else 0x4d6f81a3;
    }
    const row_scale1 = [_]f16{f16FromBits(0x3e00)};
    const group_scale1 = [_]u8{ 0x28, 0x2c, 0x30, 0x34 };
    const rot_signs1: [128]i8 = @splat(1);
    const t1 = Hi4Tensor{
        .rows = 1,
        .cols = 128,
        .group = 32,
        .weight = &weight1,
        .row_scale = &row_scale1,
        .group_scale = &group_scale1,
        .rot_signs = &rot_signs1,
    };
    var dense1: [128]f32 = @splat(0.0);
    try dequantizeHi4Into(&t1, true, try F32Mut.init(dense1[0..], 1, 128));
    const expected_dense1 = [_]u32{
        0xbff00000, 0x3f400000, 0xc0280000, 0x00000000, 0x40280000, 0xbf400000, 0x3ff00000, 0xbfc00000,
        0x3f900000, 0xc0100000, 0x3ec00000, 0xc0400000, 0xbec00000, 0x40100000, 0xbf900000, 0x3fc00000,
        0xbff00000, 0x3f400000, 0xc0280000, 0x00000000, 0x40280000, 0xbf400000, 0x3ff00000, 0xbfc00000,
        0x3f900000, 0xc0100000, 0x3ec00000, 0xc0400000, 0xbec00000, 0x40100000, 0xbf900000, 0x3fc00000,
        0xc0340000, 0x3f900000, 0xc07c0000, 0x00000000, 0x407c0000, 0xbf900000, 0x40340000, 0xc0100000,
        0x3fd80000, 0xc0580000, 0x3f100000, 0xc0900000, 0xbf100000, 0x40580000, 0xbfd80000, 0x40100000,
        0xc0340000, 0x3f900000, 0xc07c0000, 0x00000000, 0x407c0000, 0xbf900000, 0x40340000, 0xc0100000,
        0x3fd80000, 0xc0580000, 0x3f100000, 0xc0900000, 0xbf100000, 0x40580000, 0xbfd80000, 0x40100000,
        0xc0700000, 0x3fc00000, 0xc0a80000, 0x00000000, 0x40a80000, 0xbfc00000, 0x40700000, 0xc0400000,
        0x40100000, 0xc0900000, 0x3f400000, 0xc0c00000, 0xbf400000, 0x40900000, 0xc0100000, 0x40400000,
        0xc0700000, 0x3fc00000, 0xc0a80000, 0x00000000, 0x40a80000, 0xbfc00000, 0x40700000, 0xc0400000,
        0x40100000, 0xc0900000, 0x3f400000, 0xc0c00000, 0xbf400000, 0x40900000, 0xc0100000, 0x40400000,
        0xc0b40000, 0x40100000, 0xc0fc0000, 0x00000000, 0x40fc0000, 0xc0100000, 0x40b40000, 0xc0900000,
        0x40580000, 0xc0d80000, 0x3f900000, 0xc1100000, 0xbf900000, 0x40d80000, 0xc0580000, 0x40900000,
        0xc0b40000, 0x40100000, 0xc0fc0000, 0x00000000, 0x40fc0000, 0xc0100000, 0x40b40000, 0xc0900000,
        0x40580000, 0xc0d80000, 0x3f900000, 0xc1100000, 0xbf900000, 0x40d80000, 0xc0580000, 0x40900000,
    };
    try expectBitsSlice(dense1[0..], expected_dense1[0..]);

    // Fixture 2: R=3, K=32, G=16, one escaped row and two escaped columns.
    const weight2 = [_]u32{
        0xda741eb8, 0x52fc9630, 0xda741eb8, 0x52fc9630, 0x2fc9630d, 0xa741eb85,
        0x2fc9630d, 0xa741eb85, 0x741eb852, 0xfc9630da, 0x741eb852, 0xfc9630da,
    };
    const row_scale2 = [_]f16{ f16FromBits(0x3c00), f16FromBits(0x3000), f16FromBits(0x3800) };
    const group_scale2 = [_]u8{ 0x28, 0x2c, 0x30, 0x34, 0x24, 0x2a };
    const rot_signs2: [32]i8 = @splat(1);
    const esc_rows2 = [_]i32{1};
    const esc_weight82 = [_]i8{
        -122, -111, -100, -89, -78, -67, -56, -45, -34, -23, -12, -1, 10, 21, 32, 43,
        54, 65, 76, 87, 98, 109, 120, -124, -113, -102, -91, -80, -69, -58, -47, -36,
    };
    const esc_cols2 = [_]i32{ 3, 20 };
    const esc_col_weight82 = [_]i8{ -127, -74, -90, -37, -53, 0 };
    const esc_col_scale2 = [_]f16{ f16FromBits(0x2800), f16FromBits(0x2c00) };
    const t2 = Hi4Tensor{
        .rows = 3,
        .cols = 32,
        .group = 16,
        .weight = &weight2,
        .row_scale = &row_scale2,
        .group_scale = &group_scale2,
        .rot_signs = &rot_signs2,
        .esc_rows = &esc_rows2,
        .esc_weight8 = &esc_weight82,
        .esc_cols = &esc_cols2,
        .esc_col_weight8 = &esc_col_weight82,
        .esc_col_scale = &esc_col_scale2,
    };
    var dense2: [96]f32 = @splat(0.0);
    try dequantizeHi4Into(&t2, true, try F32Mut.init(dense2[0..], 3, 32));
    const expected_dense2 = [_]u32{
        0xc0000000, 0xbfa00000, 0xbf000000, 0xc07e0000, 0x3f800000, 0x3fe00000, 0xbfc00000, 0xbf400000,
        0x00000000, 0x3f400000, 0x3fc00000, 0xbfe00000, 0xbf800000, 0xbe800000, 0x3f000000, 0x3fa00000,
        0xc0400000, 0xbff00000, 0xbf400000, 0x3ec00000, 0xc0940000, 0x40280000, 0xc0100000, 0xbf900000,
        0x00000000, 0x3f900000, 0x40100000, 0xc0280000, 0xbfc00000, 0xbec00000, 0x3f400000, 0x3ff00000,
        0xc0f40000, 0xc0de0000, 0xc0c80000, 0xc0b20000, 0xc09c0000, 0xc0860000, 0xc0600000, 0xc0340000,
        0xc0080000, 0xbfb80000, 0xbf400000, 0xbd800000, 0x3f200000, 0x3fa80000, 0x40000000, 0x402c0000,
        0x40a20000, 0x40c30000, 0x40e40000, 0x41028000, 0x41130000, 0x41238000, 0x41340000, 0xc13a0000,
        0xc1298000, 0xc1190000, 0xc1088000, 0xc0f00000, 0xc0cf0000, 0xc0ae0000, 0xc08d0000, 0xc0580000,
        0x3e400000, 0x3ef00000, 0xbf400000, 0xbfd40000, 0xbe400000, 0x3dc00000, 0x3ec00000, 0x3f280000,
        0xbf100000, 0xbe900000, 0x00000000, 0x3e900000, 0x3f100000, 0xbf280000, 0xbec00000, 0xbdc00000,
        0x3ea00000, 0x3f480000, 0xbfa00000, 0xbf480000, 0x00000000, 0x3e200000, 0x3f200000, 0x3f8c0000,
        0xbf700000, 0xbef00000, 0x00000000, 0x3ef00000, 0x3f700000, 0xbf8c0000, 0xbf200000, 0xbe200000,
    };
    try expectBitsSlice(dense2[0..], expected_dense2[0..]);

    var dense2no: [96]f32 = @splat(0.0);
    try dequantizeHi4Into(&t2, false, try F32Mut.init(dense2no[0..], 3, 32));
    const expected_dense2no = [_]u32{
        0xc0000000, 0xbfa00000, 0xbf000000, 0x3e800000, 0x3f800000, 0x3fe00000, 0xbfc00000, 0xbf400000,
        0x00000000, 0x3f400000, 0x3fc00000, 0xbfe00000, 0xbf800000, 0xbe800000, 0x3f000000, 0x3fa00000,
        0xc0400000, 0xbff00000, 0xbf400000, 0x3ec00000, 0x3fc00000, 0x40280000, 0xc0100000, 0xbf900000,
        0x00000000, 0x3f900000, 0x40100000, 0xc0280000, 0xbfc00000, 0xbec00000, 0x3f400000, 0x3ff00000,
        0xc0f40000, 0xc0de0000, 0xc0c80000, 0xc0b20000, 0xc09c0000, 0xc0860000, 0xc0600000, 0xc0340000,
        0xc0080000, 0xbfb80000, 0xbf400000, 0xbd800000, 0x3f200000, 0x3fa80000, 0x40000000, 0x402c0000,
        0x40a20000, 0x40c30000, 0x40e40000, 0x41028000, 0x41130000, 0x41238000, 0x41340000, 0xc13a0000,
        0xc1298000, 0xc1190000, 0xc1088000, 0xc0f00000, 0xc0cf0000, 0xc0ae0000, 0xc08d0000, 0xc0580000,
        0x3e400000, 0x3ef00000, 0xbf400000, 0xbef00000, 0xbe400000, 0x3dc00000, 0x3ec00000, 0x3f280000,
        0xbf100000, 0xbe900000, 0x00000000, 0x3e900000, 0x3f100000, 0xbf280000, 0xbec00000, 0xbdc00000,
        0x3ea00000, 0x3f480000, 0xbfa00000, 0xbf480000, 0xbea00000, 0x3e200000, 0x3f200000, 0x3f8c0000,
        0xbf700000, 0xbef00000, 0x00000000, 0x3ef00000, 0x3f700000, 0xbf8c0000, 0xbf200000, 0xbe200000,
    };
    try expectBitsSlice(dense2no[0..], expected_dense2no[0..]);
    _ = allocator;
}

test "hi4 activation quantize known vectors" {
    const allocator = std.testing.allocator;
    var a_buf: [64]f32 = undefined;
    for (0..2) |r| {
        for (0..32) |c| {
            const raw: i32 = @as(i32, @intCast((c * 7 + r * 11) % 23)) - 11;
            a_buf[r * 32 + c] = @as(f32, @floatFromInt(raw)) / 4.0;
        }
    }
    const a_view = try F32View.init(a_buf[0..], 2, 32);

    const expected_q0 = [_]i8{ -8, -3, 2, 6, -5, 0, 5, -6, -1, 4, -7, -3, 2, 7, -4, 1, 6, -5, 0, 5, -7, -2, 3, -8, -3, 2, 7, -4, 1, 6, -6, -1, 0, 5, -7, -2, 3, -8, -3, 2, 7, -4, 1, 6, -6, -1, 4, -7, -3, 2, 7, -4, 1, 6, -5, 0, 4, -7, -2, 3, -8, -3, 2, 6 };
    const expected_q1 = [_]i8{ -8, -3, 2, 6, -5, 0, 5, -6, -1, 4, -7, -3, 2, 7, -4, 1, 6, -5, 0, 5, -7, -2, 3, -8, -3, 2, 7, -5, 0, 5, -6, -1, 0, 5, -6, -1, 4, -8, -3, 2, 7, -4, 1, 6, -6, -1, 4, -7, -3, 2, 7, -4, 1, 5, -6, -1, 4, -7, -2, 3, -8, -3, 1, 6 };
    const sa0_bits = [_]u32{ 0x3ebbbbbc, 0x3eb33333, 0x3eb33333, 0x3ebbbbbc };
    const zp0_bits = [_]u32{ 0x3e3bbbbc, 0x3d4ccccc, 0x3d4ccccc, 0x3e3bbbbc };
    const sa1_bits = [_]u32{ 0x3ebbbbbc, 0x3eb33333, 0x3eb33333, 0x3ebbbbbc };
    const zp1_bits = [_]u32{ 0x3e3bbbbc, 0x3e0ccccc, 0xbd19999a, 0x3e8ccccd };
    const recon0_bits = [_]u32{
        0xc0300000, 0xbf6aaaab, 0x3f6aaaab, 0x40188889, 0xbfd33334, 0x3e3bbbbc, 0x40011111, 0xc0011111,
        0xbe3bbbbc, 0x3fd33334, 0xc0188888, 0xbf6aaaab, 0x3f6aaaab, 0x40300000, 0xbfa44444, 0x3f0ccccd,
        0x40099999, 0xbfd9999a, 0x3d4ccccc, 0x3fe66666, 0xc019999a, 0xbf266666, 0x3f8ccccc, 0xc0300000,
        0xbf7fffff, 0x3f400000, 0x40200000, 0xbfaccccd, 0x3ecccccc, 0x40099999, 0xc0033333, 0xbe99999a,
        0x3d4ccccc, 0x3fe66666, 0xc019999a, 0xbf266666, 0x3f8ccccc, 0xc0300000, 0xbf7fffff, 0x3f400000,
        0x40200000, 0xbfaccccd, 0x3ecccccc, 0x40099999, 0xc0033333, 0xbe99999a, 0x3fb99999, 0xc019999a,
        0xbf6aaaab, 0x3f6aaaab, 0x40300000, 0xbfa44444, 0x3f0ccccd, 0x40188889, 0xbfd33334, 0x3e3bbbbc,
        0x3fd33334, 0xc0188888, 0xbf0ccccd, 0x3fa44444, 0xc0300000, 0xbf6aaaab, 0x3f6aaaab, 0x40188889,
    };
    const recon1_bits = [_]u32{
        0xc0300000, 0xbf6aaaab, 0x3f6aaaab, 0x40188889, 0xbfd33334, 0x3e3bbbbc, 0x40011111, 0xc0011111,
        0xbe3bbbbc, 0x3fd33334, 0xc0188888, 0xbf6aaaab, 0x3f6aaaab, 0x40300000, 0xbfa44444, 0x3f0ccccd,
        0x400f3333, 0xbfce6666, 0x3e0ccccc, 0x3ff1999a, 0xc0140000, 0xbf100000, 0x3f980000, 0xc02a6666,
        0xbf699999, 0x3f566666, 0x4025999a, 0xbfce6666, 0x3e0ccccc, 0x3ff1999a, 0xbffb3332, 0xbe59999a,
        0xbd19999a, 0x3fdb3333, 0xc008cccc, 0xbec66666, 0x3fae6666, 0xc0359999, 0xbf8b3333, 0x3f299999,
        0x401a6667, 0xbfb80000, 0x3ea00000, 0x40040000, 0xc008cccc, 0xbec66666, 0x3fae6666, 0xc01f3333,
        0xbf533334, 0x3f811111, 0x4035ddde, 0xbf988889, 0x3f244444, 0x4006eeef, 0xbff66667, 0xbdbbbbbc,
        0x3fdeeeef, 0xc012aaaa, 0xbeeaaaab, 0x3fb00000, 0xc02a2222, 0xbf533334, 0x3f244444, 0x401e6667,
    };

    const cases = [_]struct {
        qad: bool,
        expected_q: []const i8,
        sa_bits: []const u32,
        zp_bits: []const u32,
        recon_bits: []const u32,
    }{
        .{ .qad = false, .expected_q = &expected_q0, .sa_bits = &sa0_bits, .zp_bits = &zp0_bits, .recon_bits = &recon0_bits },
        .{ .qad = true, .expected_q = &expected_q1, .sa_bits = &sa1_bits, .zp_bits = &zp1_bits, .recon_bits = &recon1_bits },
    };
    for (cases) |tc| {
        var act = try quantizeActivationsHi4(allocator, a_view, 16, tc.qad);
        defer act.deinit();
        try std.testing.expectEqualSlices(i8, tc.expected_q, act.q);
        for (act.sa, tc.sa_bits) |v, b| try expectBitsEqual(v, b);
        for (act.zp, tc.zp_bits) |v, b| try expectBitsEqual(v, b);
        const recon = try dequantizeActivationsHi4(
            allocator,
            try I8View.init(act.q, act.rows, act.cols),
            try F32View.init(act.sa, act.rows, act.sa.len / act.rows),
            try F32View.init(act.zp, act.rows, act.zp.len / act.rows),
            16,
        );
        defer allocator.free(recon);
        try expectBitsSlice(recon[0..64], tc.recon_bits);
    }
}

test "tcq round trip all 16 levels and state bits" {
    const allocator = std.testing.allocator;
    const rows = 16;
    const cols = 48;
    var x_buf: [rows * cols]f32 = @splat(0.0);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const base: i32 = -8 + @as(i32, @intCast((r * 7 + c * 5 + 3) % 16));
            const noise: i32 = @as(i32, @intCast((c * 3 + r) % 3)) - 1;
            x_buf[r * cols + c] = @as(f32, @floatFromInt(base)) + @as(f32, @floatFromInt(noise)) * 0.25;
        }
    }
    const xv = try F32View.init(x_buf[0..], rows, cols);
    const states = [_]usize{ 4, 8, 16, 32, 64 };
    for (states) |ns| {
        var enc = try tcqEncodeAlloc(allocator, xv, .{
            .n_states = ns,
            .return_stream = true,
        });
        defer enc.deinit();
        try std.testing.expect(enc.branch != null and enc.level2 != null);
        const branch_view = try U8View.init(enc.branch.?, rows, cols);
        const level2_view = try U8View.init(enc.level2.?, rows, cols);
        for (enc.branch.?) |b| try std.testing.expect(b <= 1);
        for (enc.level2.?) |lv| try std.testing.expect(lv <= 3);
        const dec = try tcqDecodeAlloc(allocator, branch_view, level2_view, ns, false);
        defer allocator.free(dec);
        try std.testing.expectEqualSlices(i8, enc.q, dec);
        var seen: [16]bool = @splat(false);
        for (enc.q) |q| {
            try std.testing.expect(q >= -8 and q <= 7);
            seen[@as(usize, @intCast(q + 8))] = true;
        }
        for (seen) |s| try std.testing.expect(s);
    }

    // Also cover swap=true encoding/decoding.
    var enc_swap = try tcqEncodeAlloc(allocator, xv, .{
        .n_states = 16,
        .return_stream = true,
        .swap = true,
    });
    defer enc_swap.deinit();
    const dec_swap = try tcqDecodeAlloc(
        allocator,
        try U8View.init(enc_swap.branch.?, rows, cols),
        try U8View.init(enc_swap.level2.?, rows, cols),
        16,
        true,
    );
    defer allocator.free(dec_swap);
    try std.testing.expectEqualSlices(i8, enc_swap.q, dec_swap);
}

test "tcq known vector encode/decode matches Python" {
    const allocator = std.testing.allocator;
    const x_vals = [_]f32{
        -8.25, -3.0, 2.25, 6.75, -4.0, 1.25, 5.75, -5.0, 0.25, 4.75, -6.0, -0.75, 3.75, -7.0, -1.75, 2.75,
        -5.0, 0.25, 4.75, -6.0, -0.75, 3.75, -7.0, -1.75, 2.75, -8.0, -2.75, 1.75, 7.0, -3.75, 0.75, 6.0,
    };
    var x_buf: [32]f32 = undefined;
    @memcpy(x_buf[0..], x_vals[0..]);
    const xv = try F32View.init(x_buf[0..], 2, 16);

    const Case = struct {
        ns: usize,
        swap: bool = false,
        q: [32]i8,
        b: [32]u8,
        l2: [32]u8,
    };
    const cases = [_]Case{
        .{
            .ns = 8,
            .q = .{ -8, -4, 3, 6, -5, 2, 6, -6, 0, 5, -6, -1, 3, -7, -2, 3, -5, 1, 5, -7, 0, 4, -7, -1, 3, -7, -3, 2, 6, -4, 1, 6 },
            .b = .{ 0, 0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 0 },
            .l2 = .{ 0, 1, 2, 3, 0, 2, 3, 0, 2, 3, 0, 1, 2, 0, 1, 2, 0, 2, 3, 0, 2, 3, 0, 1, 2, 0, 1, 2, 3, 1, 2, 3 },
        },
        .{
            .ns = 16,
            .q = .{ -8, -4, 3, 6, -4, 2, 6, -5, 1, 4, -6, -1, 4, -7, -1, 3, -5, 1, 6, -6, -1, 3, -7, -2, 2, -8, -3, 1, 7, -3, 1, 6 },
            .b = .{ 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0 },
            .l2 = .{ 0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2, 0, 2, 3, 0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 1, 2, 3 },
        },
        .{
            .ns = 64,
            .q = .{ -8, -4, 3, 6, -3, 0, 6, -5, 0, 5, -5, -2, 4, -7, -1, 3, -5, 1, 4, -5, -1, 5, -7, -2, 2, -8, -2, 1, 7, -3, 1, 6 },
            .b = .{ 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1 },
            .l2 = .{ 0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 1, 2, 0, 1, 2, 3, 1, 2, 3 },
        },
        .{
            .ns = 16,
            .swap = true,
            .q = .{ -8, -4, 3, 6, -3, 2, 6, -5, 0, 5, -6, -1, 4, -7, -2, 3, -5, 1, 4, -6, 0, 4, -6, -2, 2, -8, -3, 1, 7, -3, 1, 6 },
            .b = .{ 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1 },
            .l2 = .{ 0, 1, 2, 3, 1, 2, 3, 0, 2, 3, 0, 1, 3, 0, 1, 2, 0, 2, 3, 0, 2, 3, 0, 1, 2, 0, 1, 2, 3, 1, 2, 3 },
        },
    };
    for (cases) |tc| {
        var enc = try tcqEncodeAlloc(allocator, xv, .{
            .n_states = tc.ns,
            .return_stream = true,
            .swap = tc.swap,
        });
        defer enc.deinit();
        try std.testing.expectEqualSlices(i8, &tc.q, enc.q);
        try std.testing.expectEqualSlices(u8, &tc.b, enc.branch.?);
        try std.testing.expectEqualSlices(u8, &tc.l2, enc.level2.?);
        const dec = try tcqDecodeAlloc(
            allocator,
            try U8View.init(enc.branch.?, 2, 16),
            try U8View.init(enc.level2.?, 2, 16),
            tc.ns,
            tc.swap,
        );
        defer allocator.free(dec);
        try std.testing.expectEqualSlices(i8, &tc.q, dec);
    }
    try std.testing.expectEqual(@as(f64, 3.0), tcqBitsPerWeight(16));
}

test "hi4 quantize known vectors g32 and g16 match Python" {
    const allocator = std.testing.allocator;
    const rows = 4;
    const cols = 128;
    var w_buf: [rows * cols]f32 = undefined;
    for (0..rows) |r| {
        for (0..cols) |c| {
            const num: i32 = @as(i32, @intCast((c * 17 + r * 29) % 61)) - 30;
            w_buf[r * cols + c] = @as(f32, @floatFromInt(num)) / 8.0;
        }
    }
    const wv = try F32View.init(w_buf[0..], rows, cols);

    const expected_weight_g32 = [_]u32{
        0x30004dff, 0x721ff722, 0xd831efc4, 0xf227127f, 0x1430ff01, 0x274eedf0, 0x411400ef, 0xe472ffde,
        0xff3322ff, 0xd3fd03e1, 0xd3c60304, 0x07001e30, 0x620eeefe, 0xdd011d03, 0x8070d10c, 0xd30940e1,
        0x12000d11, 0x142bb404, 0xf6fc2f6e, 0x50f8ded1, 0x4de0433e, 0xf1f83ddd, 0xd3cb00b1, 0x6da7f4f0,
        0x1fdf4022, 0x0135e111, 0x6d3cff0e, 0xd8f1dfd3, 0xce1d34f2, 0x14ff3303, 0x70e22f00, 0x4022eeea,
        0x1d13dbe0, 0x4510e5f1, 0xebe1d09f, 0xe447e130, 0x00ff0d4d, 0xf27ada14, 0x5a02f1fd, 0xd55d5dca,
        0xef312fbd, 0xc2f0de0e, 0xc5b71f02, 0x570d1e1b, 0x11e1dc01, 0xcae0e0f4, 0x815ce4cd, 0xa2ba31f0,
        0xfffdd020, 0x0540df16, 0x272d3e30, 0x0ee9bd20, 0xdd220c5c, 0x5cc862e2, 0xaea32e26, 0x6dd6a3ae,
        0x20e10153, 0xe0161e02, 0x7859eb02, 0xd805b1f1, 0xc11e5412, 0x1002e0f4, 0x7fd51d0e, 0x1f61e01f,
    };
    const expected_weight_g16 = [_]u32{
        0x30004dff, 0x721ff722, 0xd831efc4, 0xf227127f, 0x1430ff01, 0x274eedf0, 0x411400ef, 0xe472ffde,
        0xee5543ee, 0xb6eb04c2, 0xd3c60304, 0x07001e30, 0x72fedefe, 0xcc011d04, 0x9070d10c, 0xd30a30e1,
        0x130f0b21, 0x26289606, 0xf5fd2f5e, 0x40f9eee1, 0x4ce0443e, 0xf1f83dcd, 0xd3db00b1, 0x6da7f4f0,
        0x2fce5022, 0x0146e111, 0x6d3cff0e, 0xd8f1d0d3, 0x9d1c56e3, 0x16ee4505, 0x70e22f00, 0x4022eeea,
        0x2c13cadf, 0x571fe7f1, 0xebe1d09f, 0xe447e130, 0x00ff0d4d, 0xf27ada14, 0x6902f1fd, 0xd66c6db9,
        0xde623e8b, 0x93ffbd0d, 0xc5c61f02, 0x470d1f1c, 0x21d1ca01, 0xb8d0d0f5, 0x914de3de, 0xb2cb21f0,
        0xfffcd020, 0x0550df17, 0x272d3e30, 0x0ee9bd20, 0xdd220c6c, 0x5cc862d2, 0x9e932d27, 0x7dd7949e,
        0x20d10164, 0xd0171e03, 0x7859eb02, 0xd805b1f1, 0xb11e6523, 0x2002e0f4, 0x6fe41d0e, 0x1f51e01f,
    };
    const expected_rs_bits = [_]u16{ 0x406e, 0x4069, 0x406f, 0x4069 };
    const expected_gs_g32 = [_]u8{
        0x2a, 0x29, 0x2d, 0x2a, 0x2a, 0x27, 0x2d, 0x2b, 0x29, 0x28, 0x2a, 0x2b, 0x2b, 0x24, 0x2a, 0x2c,
    };
    const expected_gs_g16 = [_]u8{
        0x2a, 0x2a, 0x29, 0x29, 0x27, 0x2d, 0x28, 0x2b, 0x25, 0x2c, 0x26, 0x28, 0x2a, 0x2e, 0x26, 0x2b,
        0x26, 0x29, 0x28, 0x26, 0x24, 0x2b, 0x28, 0x2d, 0x2a, 0x2b, 0x23, 0x22, 0x28, 0x2a, 0x2a, 0x2e,
    };
    const expected_signs = "--+-++-++-+-++-++-+--+-++-+--+-++-++-+--+-++-+--+--+-++-+--+-++-++-+--+-++-+--+--+-+--+--+-++-+--+-++-+--+--+-++-+--+-++-++-+--+";
    const expected_dequant_first32 = [_]u32{
        0xbf313000, 0xbf313000, 0xc004e400, 0x40313000, 0x00000000, 0x00000000, 0x00000000, 0x4004e400,
        0x3fb13000, 0x3fb13000, 0x409b0a00, 0xbf313000, 0xbf313000, 0x3f313000, 0x3fb13000, 0x409b0a00,
        0x40313000, 0xc0313000, 0xbf313000, 0xbfb13000, 0x3f313000, 0x4004e400, 0xc0b13000, 0xc004e400,
        0xbf313000, 0x409b0a00, 0x3fb13000, 0x3f313000, 0x409b0a00, 0x3fb13000, 0x3fb13000, 0xbf313000,
    };

    for ([_]usize{ 32, 16 }) |group| {
        var t = try quantizeMatrixHi4(allocator, wv, null, .{
            .group = group,
            .lwc = true,
            .qad = true,
        });
        defer t.deinit(allocator);
        try t.validate();

        const expected_weight = if (group == 32) &expected_weight_g32 else &expected_weight_g16;
        try std.testing.expectEqualSlices(u32, expected_weight, t.weight);
        for (t.row_scale, expected_rs_bits) |rs, bits| {
            try std.testing.expectEqual(bits, f16Bits(rs));
        }
        const expected_gs = if (group == 32) &expected_gs_g32 else &expected_gs_g16;
        try std.testing.expectEqualSlices(u8, expected_gs, t.group_scale);
        for (t.rot_signs, expected_signs) |s, ch| {
            const expected_sign: i8 = if (ch == '+') 1 else -1;
            try std.testing.expectEqual(expected_sign, s);
        }
        var dense: [rows * cols]f32 = undefined;
        try dequantizeHi4Into(&t, true, try F32Mut.init(dense[0..], rows, cols));
        try expectBitsSlice(dense[0..32], expected_dequant_first32[0..]);
    }
}

test "prepareHessianInvV6 yields upper factor of the damped inverse" {
    const allocator = std.testing.allocator;
    const k = 4;
    const h = [_]f64{
        4.0, 1.0, 0.0, 0.5,
        1.0, 3.0, 0.25, 0.0,
        0.0, 0.25, 2.0, 0.5,
        0.5, 0.0, 0.5, 2.5,
    };
    const u = try prepareHessianInvV6(
        allocator,
        try F64View.init(&h, k, k),
        0.0,
    );
    defer allocator.free(u);

    // Upper factor: U^T U = H^-1, and lower triangle is zero.
    for (0..k) |i| {
        for (0..i) |j| try std.testing.expectEqual(@as(f64, 0.0), u[i * k + j]);
    }
    var product: [k * k]f64 = @splat(0.0);
    var uTu: [k * k]f64 = @splat(0.0);
    for (0..k) |i| {
        for (0..k) |j| {
            var acc: f64 = 0.0;
            for (0..k) |p| acc += u[p * k + i] * u[p * k + j];
            uTu[i * k + j] = acc;
        }
    }
    for (0..k) |i| {
        for (0..k) |j| {
            var acc: f64 = 0.0;
            for (0..k) |p| acc += uTu[i * k + p] * h[p * k + j];
            product[i * k + j] = acc;
        }
    }
    for (0..k) |i| {
        for (0..k) |j| {
            const expected: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, product[i * k + j], 1e-10);
        }
    }
}

test "hi4 GPTQ act-order escapes match Python" {
    const allocator = std.testing.allocator;
    const rows = 4;
    const cols = 128;
    var w_buf: [rows * cols]f32 = undefined;
    for (0..rows) |r| {
        for (0..cols) |c| {
            const num: i32 = @as(i32, @intCast((c * 17 + r * 29) % 61)) - 30;
            w_buf[r * cols + c] = @as(f32, @floatFromInt(num)) / 8.0;
        }
    }
    const h_buf = try allocator.alloc(f32, cols * cols);
    defer allocator.free(h_buf);
    @memset(h_buf, 0.0);
    for (0..cols) |i| {
        h_buf[i * cols + i] = 2.0 + @as(f32, @floatFromInt(i % 4)) * 0.25;
    }
    for (0..cols - 1) |i| {
        const v = @as(f32, 0.125) + @as(f32, @floatFromInt(i % 3)) * 0.0625;
        h_buf[i * cols + (i + 1)] = v;
        h_buf[(i + 1) * cols + i] = v;
    }
    for (0..cols - 4) |i| {
        h_buf[i * cols + (i + 4)] = 0.03125;
        h_buf[(i + 4) * cols + i] = 0.03125;
    }
    const h_view = try F32View.init(h_buf, cols, cols);
    var t = try quantizeMatrixHi4(
        allocator,
        try F32View.init(w_buf[0..], rows, cols),
        DenseMatrix{ .f32 = h_view },
        .{
            .group = 32,
            .gptq = true,
            .lwc = true,
            .qad = true,
            .act_order = true,
            .escape_rows = 1,
            .escape_cols = 2,
        },
    );
    defer t.deinit(allocator);
    try t.validate();

    const expected_weight = [_]u32{
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x12000d11, 0x142bb404, 0xf6fc2f6e, 0x50f8ded1, 0x4de0433e, 0xf1f93ddd, 0xd3db00b1, 0x6da7f4f0,
        0x2fde4022, 0x0146e111, 0x7c4bfe1d, 0xc0f1cfc4, 0xbe1d45f2, 0x15ef3404, 0x00e23f10, 0x5023eee9,
        0x2d13dbe0, 0x5610e6f1, 0xeae1cf8e, 0xe447e130, 0x01ff0d4d, 0xe27ad914, 0x6a02f1fd, 0xd65d6db9,
        0xef412fbd, 0xb2f0de0e, 0xc6b72f02, 0x500d1e1b, 0x21d1cb01, 0xcae0e0f4, 0x016ce4cd, 0xa3ba31f0,
        0xfffdd020, 0x0540df16, 0x272d3e30, 0x0ee9bd20, 0xdd220c5c, 0x5cc862e2, 0xaea32e26, 0x6dd6a3ae,
        0x20e10153, 0xe0161e02, 0x7859eb02, 0xd005b1f1, 0xb11d7523, 0x2002e0f5, 0x0fc72cfd, 0x2f72df1e,
    };
    try std.testing.expectEqualSlices(u32, &expected_weight, t.weight);

    const expected_group_scale = [_]u8{
        0x0a, 0x0a, 0x0d, 0x0a, 0x2a, 0x28, 0x2b, 0x29,
        0x28, 0x27, 0x29, 0x2a, 0x2b, 0x24, 0x2a, 0x29,
    };
    try std.testing.expectEqualSlices(u8, &expected_group_scale, t.group_scale);

    try std.testing.expectEqualSlices(i32, &[_]i32{0}, t.esc_rows);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 94, 119 }, t.esc_cols);

    const expected_esc_weight8 = [_]i8{
        -21, -14, -52, 65, -6, -6, 6, 45, 26, 33, 120, -12, -21, 22, 32, 114, 60, -57, -19, -26, 9, 52, -124, -42, -17, 115, 28, 21, 119, 38, 27, -16, 10, 3, -21, -14, 6, 45, 56, 17, -5, -12, -36, -29, -30, 52, 103, 22, -19, -26, -2, 5, 63, 20, 9, 52, -34, -41, -17, -10, 27, 109, 57, -25, -20, -22, 26, 35, 49, 49, -21, -17, 16, -37, 40, -2, -43, -20, 56, -47, 61, 8, 48, 6, 95, -66, 42, -53, 2, 44, -33, 20, -7, 8, 108, -3, -29, -17, -26, -39, -27, -8, 29, 92, 52, -3, -41, 14, 10, 1, -56, -47, -62, 7, 17, -52, -7, 118, -1, -126, 19, -36, 2, 57, -109, -4, 53, -52,
    };
    try std.testing.expectEqualSlices(i8, &expected_esc_weight8, t.esc_weight8);

    const expected_esc_col_weight8 = [_]i8{ 0, 0, -127, 106, 86, -127, -97, 117 };
    try std.testing.expectEqualSlices(i8, &expected_esc_col_weight8, t.esc_col_weight8);
    try std.testing.expectEqual(@as(u16, 0x2b9b), f16Bits(t.esc_col_scale[0]));
    try std.testing.expectEqual(@as(u16, 0x2a53), f16Bits(t.esc_col_scale[1]));

    // Escaped rows hold zero int4 nibbles, escaped columns hold int4 code 0.
    var q_unpacked: [rows * cols]i8 = undefined;
    try unpackInt4(
        try U32View.init(t.weight, rows, cols / 8),
        try I8Mut.init(q_unpacked[0..], rows, cols),
    );
    for (0..cols) |c| try std.testing.expectEqual(@as(i8, 0), q_unpacked[c]);
    for (0..rows) |r| {
        for (t.esc_cols) |ec| {
            try std.testing.expectEqual(@as(i8, 0), q_unpacked[r * cols + @as(usize, @intCast(ec))]);
        }
    }

    var dense: [rows * cols]f32 = undefined;
    try dequantizeHi4Into(&t, true, try F32Mut.init(dense[0..], rows, cols));
    const expected_first16 = [_]u32{
        0xbf688f00, 0xbf1b0a00, 0xc00ff700, 0x4033f4c0, 0xbe84e400, 0xbe84e400, 0x3e84e400, 0x3ff92b80,
        0x3f8ff700, 0x3fb6b980, 0x40a61d00, 0xbf04e400, 0xbf688f00, 0x3f73a200, 0x3fb13000, 0x409dcec0,
    };
    try expectBitsSlice(dense[0..16], &expected_first16);
}

test "hi4 unrot fixture matches Python unrot_1d" {
    var weight1: [16]u32 = undefined;
    for (0..16) |i| {
        weight1[i] = if ((i & 1) == 0) 0xc5e7092b else 0x4d6f81a3;
    }
    const row_scale1 = [_]f16{f16FromBits(0x3e00)};
    const group_scale1 = [_]u8{ 0x28, 0x2c, 0x30, 0x34 };
    const rot_signs1: [128]i8 = @splat(1);
    const t1 = Hi4Tensor{
        .rows = 1,
        .cols = 128,
        .group = 32,
        .weight = &weight1,
        .row_scale = &row_scale1,
        .group_scale = &group_scale1,
        .rot_signs = &rot_signs1,
    };
    var dense1: [128]f32 = @splat(0.0);
    try dequantizeHi4Into(&t1, true, try F32Mut.init(dense1[0..], 1, 128));
    try kir.unrot1dSeed(dense1[0..], 0, kir.SEED_COL);
    const expected_unrot = [_]u32{
        0x407e8ef7, 0xc07e8ef5, 0x40fe8ef6, 0x80000000, 0xc17e8ef4, 0x00000000, 0x80000000, 0xb5000000,
        0xb2900000, 0xb2200000, 0x31800000, 0x32800000, 0x00000000, 0xc1fe8ef6, 0xb5800000, 0xb6000000,
        0xb2900000, 0xb3940000, 0xb3700000, 0xb3e00000, 0xb3840000, 0x33180000, 0x32a00000, 0x00000000,
        0x32900000, 0x32200000, 0xb1800000, 0xb2800000, 0x31000000, 0x32d00000, 0x33300000, 0xb3800000,
        0x3f4ba591, 0x3f4ba591, 0xbfcba592, 0xb4000000, 0xc04ba592, 0xb4000000, 0x80000000, 0x80000000,
        0xb2600000, 0xb2b00000, 0x32e00000, 0xb2800000, 0x80000000, 0x40cba591, 0x35000000, 0x80000000,
        0xb46e0000, 0xb4360000, 0xb3700000, 0xb3e00000, 0x33840000, 0xb3180000, 0x32a00000, 0x80000000,
        0x32600000, 0x32b00000, 0x32e00000, 0x32800000, 0x33fc0000, 0x33cc0000, 0xb3a80000, 0xb4400000,
        0x3fa9b4a4, 0xbfa9b4a6, 0x4029b4a4, 0x34000000, 0xc0a9b4a4, 0x80000000, 0xb4000000, 0xb4000000,
        0x32900000, 0xb2200000, 0x31800000, 0x32800000, 0x80000000, 0xc129b4a4, 0x00000000, 0x35800000,
        0xb3a40000, 0xb40a0000, 0x34040000, 0x33a00000, 0x33840000, 0x33180000, 0x32a00000, 0x80000000,
        0x32900000, 0x32200000, 0xb1800000, 0xb2800000, 0x31000000, 0x32d00000, 0x33300000, 0xb3800000,
        0x3e87c3b4, 0x3e87c3ba, 0xbf07c3b7, 0x00000000, 0xbf87c3b6, 0xb3800000, 0xb4800000, 0xb4800000,
        0xb2600000, 0xb2b00000, 0x32e00000, 0xb2800000, 0xb5400000, 0x4007c3b7, 0x34400000, 0xb4e00000,
        0xb3380000, 0x32200000, 0xb1800000, 0xb3400000, 0x33840000, 0xb3180000, 0xb2a00000, 0x00000000,
        0x32600000, 0x32b00000, 0x32e00000, 0x32800000, 0xb1000000, 0xb2d00000, 0x33300000, 0xb3800000,
    };
    for (dense1, expected_unrot) |actual, expected_bits| {
        const expected: f32 = @bitCast(expected_bits);
        const tol = @max(@as(f32, 1e-5), @abs(expected) * 1e-6);
        try std.testing.expect(@abs(actual - expected) <= tol);
    }
}

test "hi4 export manifest and loader round-trip" {
    const allocator = std.testing.allocator;
    const rows = 16;
    const cols = 128;
    const weights: u64 = rows * cols;

    const options = ExportOptions{
        .group = 32,
        .gptq = true,
        .qad = true,
        .act_order = true,
        .escape_rows_frac = 0.0625,
        .escape_cols_frac = 0.0625,
        .activation_qad = true,
        .calibrated = true,
        .verify = true,
    };
    try validateExportOptions(options);
    try std.testing.expectError(
        error.InvalidHi4Group,
        validateExportOptions(.{ .group = 64 }),
    );
    try std.testing.expectError(
        error.InvalidEscapeRowsFraction,
        validateExportOptions(.{ .escape_rows_frac = 1.0 }),
    );

    const qopts = try quantizeOptionsForExport(options, true, rows, cols);
    try std.testing.expectEqual(@as(usize, 32), qopts.group);
    try std.testing.expect(qopts.gptq and qopts.lwc and qopts.qad and qopts.act_order);
    try std.testing.expectEqual(@as(i64, 1), qopts.escape_rows);
    try std.testing.expectEqual(@as(i64, 8), qopts.escape_cols);

    const w_buf = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w_buf);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const num: i32 = @as(i32, @intCast((c * 17 + r * 29) % 61)) - 30;
            w_buf[r * cols + c] = @as(f32, @floatFromInt(num)) / 8.0;
        }
    }
    const h_buf = try allocator.alloc(f32, cols * cols);
    defer allocator.free(h_buf);
    @memset(h_buf, 0.0);
    for (0..cols) |i| {
        h_buf[i * cols + i] = 2.0 + @as(f32, @floatFromInt(i % 4)) * 0.25;
    }
    for (0..cols - 1) |i| {
        const v = @as(f32, 0.125) + @as(f32, @floatFromInt(i % 3)) * 0.0625;
        h_buf[i * cols + (i + 1)] = v;
        h_buf[(i + 1) * cols + i] = v;
    }
    for (0..cols - 4) |i| {
        h_buf[i * cols + (i + 4)] = 0.03125;
        h_buf[(i + 4) * cols + i] = 0.03125;
    }

    var tensor = try quantizeMatrixHi4(
        allocator,
        try F32View.init(w_buf, rows, cols),
        DenseMatrix{ .f32 = try F32View.init(h_buf, cols, cols) },
        qopts,
    );
    defer tensor.deinit(allocator);
    try tensor.validate();
    try std.testing.expectEqual(@as(usize, 1), tensor.esc_rows.len);
    try std.testing.expectEqual(@as(usize, 8), tensor.esc_cols.len);

    const qbytes = try tensorSetPayloadBytes(&tensor);
    const cfg = try buildQuantizationConfig(options, actualBpw(qbytes, weights));
    try std.testing.expectEqualStrings(HI4_QUANT_METHOD, cfg.quant_method);
    try std.testing.expectEqualStrings(HI4_VERSION, cfg.version);
    try std.testing.expectEqual(@as(usize, 32), cfg.group_size);
    try std.testing.expectEqual(@as(usize, 32), cfg.activation_group_size);
    try std.testing.expectEqualStrings(HI4_ACTIVATION_QUANT, cfg.activation_quant);
    try std.testing.expect(cfg.activation_qad);
    try std.testing.expectEqualStrings("had", cfg.rotation);
    try std.testing.expect(cfg.gptq);
    try std.testing.expect(cfg.qad);
    try std.testing.expect(cfg.act_order_gptq);
    try std.testing.expectEqual(@as(f64, 0.0625), cfg.escapes_row_frac);
    try std.testing.expectEqual(@as(f64, 0.0625), cfg.escapes_col_frac);
    try std.testing.expectEqual(roundToPlaces(actualBpw(qbytes, weights), 4), cfg.bpw);

    const cfg_json = try quantizationConfigToJson(allocator, cfg);
    defer allocator.free(cfg_json);
    const cfg_round = try quantizationConfigFromJson(allocator, cfg_json);
    try std.testing.expectEqualStrings(cfg.quant_method, cfg_round.quant_method);
    try std.testing.expectEqualStrings(cfg.version, cfg_round.version);
    try std.testing.expectEqual(cfg.group_size, cfg_round.group_size);
    try std.testing.expectEqual(cfg.activation_group_size, cfg_round.activation_group_size);
    try std.testing.expectEqualStrings(cfg.activation_quant, cfg_round.activation_quant);
    try std.testing.expectEqual(cfg.activation_qad, cfg_round.activation_qad);
    try std.testing.expectEqualStrings(cfg.rotation, cfg_round.rotation);
    try std.testing.expectEqual(cfg.gptq, cfg_round.gptq);
    try std.testing.expectEqual(cfg.qad, cfg_round.qad);
    try std.testing.expectEqual(cfg.act_order_gptq, cfg_round.act_order_gptq);
    try std.testing.expectEqual(cfg.escapes_row_frac, cfg_round.escapes_row_frac);
    try std.testing.expectEqual(cfg.escapes_col_frac, cfg_round.escapes_col_frac);
    try std.testing.expectEqual(cfg.bpw, cfg_round.bpw);

    const src_config =
        "{\"model_type\":\"lfm3\",\"hidden_size\":128,\"quantization_config\":{\"old\":true},\"tie_word_embeddings\":false}";
    const merged_config = try applyQuantizationConfigToConfigJson(allocator, src_config, cfg);
    defer allocator.free(merged_config);
    var merged_parsed = std.json.parseFromSlice(std.json.Value, allocator, merged_config, .{}) catch
        return error.InvalidConfigJson;
    defer merged_parsed.deinit();
    try std.testing.expectEqualStrings(
        "lfm3",
        merged_parsed.value.object.get("model_type").?.string,
    );
    try std.testing.expectEqual(
        @as(i64, 128),
        merged_parsed.value.object.get("hidden_size").?.integer,
    );
    try std.testing.expectEqual(
        false,
        merged_parsed.value.object.get("tie_word_embeddings").?.bool,
    );
    const merged_qc = merged_parsed.value.object.get("quantization_config").?.object;
    try std.testing.expectEqualStrings(
        HI4_QUANT_METHOD,
        merged_qc.get("quant_method").?.string,
    );
    try std.testing.expectEqualStrings("had", merged_qc.get("rotation").?.string);
    try std.testing.expectEqual(
        @as(f64, 0.0625),
        merged_qc.get("escapes").?.object.get("row_frac").?.float,
    );
    try std.testing.expectEqual(RotationMode.had, try parseRotationFromConfig(allocator, merged_config));
    try std.testing.expectEqual(
        RotationMode.none,
        try parseRotationFromConfig(allocator, "{\"quantization_config\":{\"rotation\":\"none\"}}"),
    );
    try std.testing.expectEqual(
        RotationMode.had,
        try parseRotationFromConfig(allocator, "{\"model_type\":\"lfm3\"}"),
    );

    const samples = [_]SqnrSample{
        .{ .name = "model.layers.0.mlp.down_proj.weight", .db = 24.12345 },
        .{ .name = "model.layers.1.self_attn.q_proj.weight", .db = 21.4321 },
    };
    var report = try buildExportReport(allocator, 1, 2, weights, qbytes, 12.36, &samples);
    defer report.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), report.quantized_layers);
    try std.testing.expectEqual(@as(usize, 2), report.non_quant_tensors);
    try std.testing.expectEqual(weights, report.weights);
    try std.testing.expectEqual(cfg.bpw, report.bpw);
    try std.testing.expectEqual(roundToPlaces(12.36, 1), report.elapsed_s);
    try std.testing.expectEqual(@as(usize, 2), report.sqnr_db.len);
    try std.testing.expectEqual(@as(f64, 24.123), report.sqnr_db[0].sqnr_db);
    try std.testing.expectEqual(@as(f64, 21.432), report.sqnr_db[1].sqnr_db);
    try std.testing.expectEqual(@as(f64, 21.432), report.sqnr_min_db.?);

    const report_json = try exportReportToJson(allocator, report);
    defer allocator.free(report_json);
    try std.testing.expect(std.mem.indexOf(u8, report_json, "\"sqnr_db\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, report_json, "\"sqnr_min_db\"") != null);
    var report_round = try exportReportFromJson(allocator, report_json);
    defer report_round.deinit(allocator);
    try std.testing.expectEqual(report.quantized_layers, report_round.quantized_layers);
    try std.testing.expectEqual(report.non_quant_tensors, report_round.non_quant_tensors);
    try std.testing.expectEqual(report.weights, report_round.weights);
    try std.testing.expectEqual(report.bpw, report_round.bpw);
    try std.testing.expectEqual(report.elapsed_s, report_round.elapsed_s);
    try std.testing.expectEqual(report.sqnr_db.len, report_round.sqnr_db.len);
    for (report.sqnr_db, report_round.sqnr_db) |a, b| {
        try std.testing.expectEqualStrings(a.name, b.name);
        try std.testing.expectEqual(a.sqnr_db, b.sqnr_db);
    }
    try std.testing.expectEqual(report.sqnr_min_db.?, report_round.sqnr_min_db.?);

    var report_no_verify = try buildExportReport(allocator, 1, 2, weights, qbytes, 1.04, null);
    defer report_no_verify.deinit(allocator);
    const report_no_verify_json = try exportReportToJson(allocator, report_no_verify);
    defer allocator.free(report_no_verify_json);
    try std.testing.expect(std.mem.indexOf(u8, report_no_verify_json, "\"sqnr_db\"") == null);

    var field_set = try toTensorsHi4(allocator, &tensor, "model.layers.0.mlp.down_proj");
    defer field_set.deinit();
    try std.testing.expectEqual(@as(usize, 9), field_set.fields.len);
    var total_bytes: u64 = 0;
    for (field_set.fields) |f| total_bytes += @as(u64, @intCast(f.data.len));
    try std.testing.expectEqual(qbytes, total_bytes);

    const wf = field_set.get("model.layers.0.mlp.down_proj.hi4_weight").?;
    try std.testing.expectEqual(FieldDType.i32, wf.dtype);
    try std.testing.expectEqualSlices(usize, &[_]usize{ rows, cols / 8 }, wf.shape);
    const rsf = field_set.get("model.layers.0.mlp.down_proj.hi4_row_scale").?;
    try std.testing.expectEqual(FieldDType.f16, rsf.dtype);
    const gsf = field_set.get("model.layers.0.mlp.down_proj.hi4_group_scale").?;
    try std.testing.expectEqual(FieldDType.f8_e4m3, gsf.dtype);
    const signsf = field_set.get("model.layers.0.mlp.down_proj.hi4_rot_signs").?;
    try std.testing.expectEqual(FieldDType.i8, signsf.dtype);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 128 }, signsf.shape);
    try std.testing.expect(field_set.get("model.layers.0.mlp.down_proj.hi4_esc_rows") != null);
    try std.testing.expect(field_set.get("model.layers.0.mlp.down_proj.hi4_esc_weight8") != null);
    try std.testing.expect(field_set.get("model.layers.0.mlp.down_proj.hi4_esc_cols") != null);
    try std.testing.expect(field_set.get("model.layers.0.mlp.down_proj.hi4_esc_col_weight8") != null);
    try std.testing.expect(field_set.get("model.layers.0.mlp.down_proj.hi4_esc_col_scale") != null);

    var norm_buf: [128]f32 = undefined;
    for (0..128) |i| norm_buf[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) / 16.0;
    const norm_shape = [_]usize{128};
    const norm_field = TensorField{
        .name = "model.norm.weight",
        .dtype = .f32,
        .shape = &norm_shape,
        .data = std.mem.sliceAsBytes(norm_buf[0..]),
    };
    const combined = try allocator.alloc(TensorField, field_set.fields.len + 1);
    defer allocator.free(combined);
    @memcpy(combined[0..field_set.fields.len], field_set.fields);
    combined[field_set.fields.len] = norm_field;

    var loaded = try loadDequantizedHi4(allocator, merged_config, combined);
    defer loaded.deinit();
    try std.testing.expectEqual(@as(usize, 2), loaded.tensors.len);
    const loaded_weight = (try loaded.getF32("model.layers.0.mlp.down_proj.weight")).?;
    try std.testing.expectEqual(@as(usize, rows * cols), loaded_weight.len);

    var dense_rot: [rows * cols]f32 = undefined;
    try dequantizeHi4Into(&tensor, true, try F32Mut.init(dense_rot[0..], rows, cols));
    var expected_unrot = dense_rot;
    for (0..rows) |r| {
        try kir.unrot1dSeed(expected_unrot[r * cols ..][0..cols], 0, kir.SEED_COL);
    }
    for (loaded_weight, expected_unrot[0..]) |a, b| try expectBitsEqual(a, f32Bits(b));

    const loaded_norm = (try loaded.getF32("model.norm.weight")).?;
    try std.testing.expectEqualSlices(f32, norm_buf[0..], loaded_norm);

    const none_cfg = "{\"quantization_config\":{\"rotation\":\"none\"}}";
    var loaded_rot = try loadDequantizedHi4(allocator, none_cfg, combined);
    defer loaded_rot.deinit();
    const loaded_rot_weight = (try loaded_rot.getF32("model.layers.0.mlp.down_proj.weight")).?;
    for (loaded_rot_weight, dense_rot[0..]) |a, b| try expectBitsEqual(a, f32Bits(b));
}

fn predHasQProj(_: ?*anyopaque, name: []const u8) bool {
    return std.mem.indexOf(u8, name, "q_proj") != null;
}

fn predHasDownProj(_: ?*anyopaque, name: []const u8) bool {
    return std.mem.indexOf(u8, name, "down_proj") != null;
}

test "hi4 eligibility uses shared v6 rules and descriptors" {
    const q_meta = TensorMeta{
        .name = "model.layers.0.self_attn.q_proj.weight",
        .rank = 2,
        .rows = 16,
        .cols = 128,
        .is_floating = true,
    };
    try std.testing.expect(isEligibleHi4Tensor(q_meta, null, null));
    try std.testing.expect(isEligibleHi4Tensor(
        q_meta,
        NamePredicate{ .func = &predHasQProj },
        NamePredicate{ .func = &predHasDownProj },
    ));
    try std.testing.expect(!isEligibleHi4Tensor(
        q_meta,
        NamePredicate{ .func = &predHasDownProj },
        null,
    ));
    try std.testing.expect(!isEligibleHi4Tensor(
        q_meta,
        null,
        NamePredicate{ .func = &predHasQProj },
    ));
    try std.testing.expect(!isEligibleHi4Tensor(
        TensorMeta{ .name = "model.norm.weight", .rank = 2, .rows = 16, .cols = 128, .is_floating = true },
        null,
        null,
    ));
    try std.testing.expect(!isEligibleHi4Tensor(
        TensorMeta{ .name = "model.layers.0.self_attn.q_proj.bias", .rank = 1, .rows = 0, .cols = 128, .is_floating = true },
        null,
        null,
    ));
    try std.testing.expect(!isEligibleHi4Tensor(
        TensorMeta{ .name = "model.layers.0.self_attn.q_proj.weight", .rank = 2, .rows = 8, .cols = 128, .is_floating = true },
        null,
        null,
    ));
    try std.testing.expect(!isEligibleHi4Tensor(
        TensorMeta{ .name = "model.layers.0.self_attn.q_proj.weight", .rank = 2, .rows = 16, .cols = 64, .is_floating = true },
        null,
        null,
    ));
    try std.testing.expect(!isEligibleHi4Tensor(
        TensorMeta{ .name = "model.layers.0.self_attn.q_proj.weight", .rank = 2, .rows = 16, .cols = 128, .is_floating = false },
        null,
        null,
    ));

    try std.testing.expectEqualStrings("hi4", HI4_CODEC.quant_method);
    try std.testing.expectEqualStrings("hi4-v0", HI4_CODEC.version);
    try std.testing.expectEqual(@as(usize, 32), HI4_CODEC.default_group);
    try std.testing.expectEqualSlices(usize, &[_]usize{ 16, 32 }, HI4_CODEC.groups);
    try std.testing.expectEqual(@as(usize, 128), HI4_CODEC.rotation_width);
    try std.testing.expectEqualStrings("hi4_weight", HI4_TENSOR_NAMES.weight);
    try std.testing.expectEqualStrings("hi4_esc_col_scale", HI4_TENSOR_NAMES.esc_col_scale);
    const checkpoint_meta = CheckpointMetadata{};
    try std.testing.expectEqualStrings("hi4-v0", checkpoint_meta.hi4_version);
}

test "hi4 public helpers and declarations" {
    const allocator = std.testing.allocator;

    try std.testing.expectEqual(@as(f32, -3.75), dequantValue(1.5, 0x30, -5));
    try std.testing.expectEqual(@as(f32, 0.5), e4m3RoundF32(0.49));

    const esc_row = [_]i8{ 1, 2, 3, 4, -1, -2, -3, -4 };
    var esc_sums: [2]i32 = @splat(0);
    try prepEscGroupSums(
        try I8View.init(&esc_row, 1, 8),
        4,
        try I32Mut.init(&esc_sums, 1, 2),
    );
    try std.testing.expectEqualSlices(i32, &[_]i32{ 10, -10 }, &esc_sums);

    const weight = [_]u32{0};
    const row_scale = [_]f16{f16FromBits(0x3c00)};
    const group_scale = [_]u8{0x30};
    const t = Hi4Tensor{
        .rows = 1,
        .cols = 8,
        .group = 8,
        .weight = &weight,
        .row_scale = &row_scale,
        .group_scale = &group_scale,
        .rot_signs = &.{},
    };
    try std.testing.expectEqual(@as(usize, 1), t.wordsPerRow());
    try std.testing.expectEqual(@as(usize, 1), t.groupsPerRow());
    const t_shape = t.shape();
    try std.testing.expectEqualSlices(usize, &[_]usize{ 1, 8 }, &t_shape);
    const small_dense = try dequantizeHi4(allocator, &t, true);
    defer allocator.free(small_dense);
    for (small_dense) |v| try std.testing.expectEqual(@as(f32, 0.0), v);

    try std.testing.expectEqual(@as(usize, 2), try escapeCount(0.5, 4));
    try std.testing.expectEqual(@as(usize, 0), try escapeCount(0.5, 1));
    try std.testing.expectError(error.InvalidEscapeFraction, escapeCount(-0.1, 4));

    const x = [_]f32{ 3.0, 4.0 };
    const y = [_]f32{ 3.0, 0.0 };
    const expected_sqnr = 10.0 * std.math.log10(@as(f64, 25.0 / 16.0));
    try std.testing.expectApproxEqAbs(expected_sqnr, try sqnrDb(&x, &y), 1e-12);

    try std.testing.expectEqual(FieldDType.f32, try FieldDType.fromSafetensorsName("F32"));
    try std.testing.expectEqual(FieldDType.f8_e4m3, try FieldDType.fromSafetensorsName("F8_E4M3"));
    try std.testing.expectEqual(@as(usize, 4), FieldDType.f32.byteSize());
    try std.testing.expectError(error.UnsupportedFieldDType, FieldDType.fromSafetensorsName("NOPE"));

    std.testing.refAllDecls(@This());
}

const TestSafetensorsFields = struct {
    arena: std.heap.ArenaAllocator,
    fields: []TensorField,

    fn deinit(self: *TestSafetensorsFields) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

fn appendTestSafetensorsFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    list: *std.ArrayList(TensorField),
) !void {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1 << 30));
    if (bytes.len < 8) return error.InvalidSafetensors;
    const header_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
    if (header_len_u64 > 256 * 1024 * 1024) return error.InvalidSafetensors;
    const header_len: usize = @intCast(header_len_u64);
    if (8 + header_len > bytes.len) return error.InvalidSafetensors;
    const payload_start = 8 + header_len;

    const parsed = try std.json.parseFromSlice(
        std.json.Value,
        allocator,
        bytes[8..payload_start],
        .{},
    );
    const root = switch (parsed.value) {
        .object => |obj| obj,
        else => return error.InvalidSafetensors,
    };
    var it = root.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        if (std.mem.eql(u8, name, "__metadata__")) continue;
        const obj = switch (entry.value_ptr.*) {
            .object => |o| o,
            else => return error.InvalidSafetensors,
        };
        const dtype_str = switch (obj.get("dtype") orelse return error.InvalidSafetensors) {
            .string => |s| s,
            else => return error.InvalidSafetensors,
        };
        const shape_arr = switch (obj.get("shape") orelse return error.InvalidSafetensors) {
            .array => |a| a,
            else => return error.InvalidSafetensors,
        };
        const shape = try allocator.alloc(usize, shape_arr.items.len);
        for (shape_arr.items, 0..) |dim_v, i| {
            const dim_i = switch (dim_v) {
                .integer => |v| v,
                else => return error.InvalidSafetensors,
            };
            if (dim_i < 0) return error.InvalidSafetensors;
            shape[i] = @intCast(dim_i);
        }
        const off_arr = switch (obj.get("data_offsets") orelse return error.InvalidSafetensors) {
            .array => |a| a,
            else => return error.InvalidSafetensors,
        };
        if (off_arr.items.len != 2) return error.InvalidSafetensors;
        const off0_i = switch (off_arr.items[0]) {
            .integer => |v| v,
            else => return error.InvalidSafetensors,
        };
        const off1_i = switch (off_arr.items[1]) {
            .integer => |v| v,
            else => return error.InvalidSafetensors,
        };
        if (off0_i < 0 or off1_i < off0_i) return error.InvalidSafetensors;
        const off0: usize = @intCast(off0_i);
        const off1: usize = @intCast(off1_i);
        if (off1 > bytes.len - payload_start) return error.InvalidSafetensors;
        const data = try allocator.alignedAlloc(u8, .fromByteUnits(8), off1 - off0);
        @memcpy(data, bytes[payload_start + off0 .. payload_start + off1]);
        const field = TensorField{
            .name = try allocator.dupe(u8, name),
            .dtype = try FieldDType.fromSafetensorsName(dtype_str),
            .shape = shape,
            .data = data,
        };
        try field.validateBytes();
        try list.append(allocator, field);
    }
}

fn loadTestFieldsFromFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !TestSafetensorsFields {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    var list = std.ArrayList(TensorField).empty;
    try appendTestSafetensorsFile(arena.allocator(), io, path, &list);
    return .{
        .arena = arena,
        .fields = try list.toOwnedSlice(arena.allocator()),
    };
}

fn loadTestFieldsFromShards(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
) !TestSafetensorsFields {
    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const index_path = try std.fs.path.join(aa, &.{ dir_path, shards.INDEX_FILE_NAME });
    const index_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        index_path,
        aa,
        .limited(16 * 1024 * 1024),
    );
    const parsed = try std.json.parseFromSlice(std.json.Value, aa, index_bytes, .{});
    const root = switch (parsed.value) {
        .object => |obj| obj,
        else => return error.InvalidSafetensors,
    };
    const weight_map = switch (root.get("weight_map") orelse return error.InvalidSafetensors) {
        .object => |obj| obj,
        else => return error.InvalidSafetensors,
    };
    var names = std.ArrayList([]const u8).empty;
    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    var it = weight_map.iterator();
    while (it.next()) |entry| {
        const name = switch (entry.value_ptr.*) {
            .string => |s| s,
            else => return error.InvalidSafetensors,
        };
        if (seen.contains(name)) continue;
        try seen.put(name, {});
        try names.append(aa, name);
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.lessThan);
    var list = std.ArrayList(TensorField).empty;
    for (names.items) |shard_name| {
        const shard_path = try std.fs.path.join(aa, &.{ dir_path, shard_name });
        try appendTestSafetensorsFile(aa, io, shard_path, &list);
    }
    return .{
        .arena = arena,
        .fields = try list.toOwnedSlice(aa),
    };
}

test "hi4 shard round-trip dequantizes finite and matches single file" {
    const allocator = std.testing.allocator;
    const rows = 16;
    const cols = 128;
    var w_buf: [rows * cols]f32 = undefined;
    for (&w_buf, 0..) |*x, i| {
        const raw: i32 = @intCast((i * 23 + 7) % 37);
        x.* = @as(f32, @floatFromInt(raw - 18)) / 8.0;
    }
    const qopts = try quantizeOptionsForExport(
        .{ .group = 32, .gptq = false, .qad = true, .act_order = false, .calibrated = false, .verify = false },
        false,
        rows,
        cols,
    );
    var tensor = try quantizeMatrixHi4(
        allocator,
        try F32View.init(w_buf[0..], rows, cols),
        null,
        qopts,
    );
    defer tensor.deinit(allocator);
    var field_set = try toTensorsHi4(allocator, &tensor, "layer");
    defer field_set.deinit();
    const metadata = [_]SafetensorsMetadataEntry{
        .{ .key = "format", .value = "pt" },
        .{ .key = "hi4_version", .value = HI4_VERSION },
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const dir_path = path_buf[0..dir_len];
    const single_path = try std.fs.path.join(allocator, &.{ dir_path, "single.safetensors" });
    defer allocator.free(single_path);
    const shard_dir = try std.fs.path.join(allocator, &.{ dir_path, "shards" });
    defer allocator.free(shard_dir);
    try std.Io.Dir.cwd().createDirPath(std.testing.io, shard_dir);

    try writeTensorFieldsSafetensors(
        allocator,
        std.testing.io,
        single_path,
        field_set.fields,
        &metadata,
    );
    var plan = try writeTensorFieldsSafetensorsSharded(
        allocator,
        std.testing.io,
        shard_dir,
        field_set.fields,
        &metadata,
        1024,
    );
    defer plan.deinit();
    try std.testing.expect(plan.shardCount() >= 2);

    var single = try loadTestFieldsFromFile(allocator, std.testing.io, single_path);
    defer single.deinit();
    var sharded = try loadTestFieldsFromShards(allocator, std.testing.io, shard_dir);
    defer sharded.deinit();
    try std.testing.expectEqual(single.fields.len, sharded.fields.len);
    for (single.fields) |single_field| {
        var found: ?*const TensorField = null;
        for (sharded.fields) |*sharded_field| {
            if (std.mem.eql(u8, single_field.name, sharded_field.name)) {
                found = sharded_field;
                break;
            }
        }
        const sharded_field = found orelse return error.MissingShardedField;
        try std.testing.expectEqual(single_field.dtype, sharded_field.dtype);
        try std.testing.expectEqualSlices(usize, single_field.shape, sharded_field.shape);
        try std.testing.expectEqualSlices(u8, single_field.data, sharded_field.data);
    }
    const group_scale_field = field_set.get("layer.hi4_group_scale") orelse
        return error.MissingGroupScale;
    try std.testing.expectEqual(FieldDType.f8_e4m3, group_scale_field.dtype);
    try std.testing.expectEqual(
        rows * (cols / qopts.group),
        group_scale_field.data.len,
    );

    const cfg = "{\"quantization_config\":{\"rotation\":\"had\"}}";
    var loaded_single = try loadDequantizedHi4(allocator, cfg, single.fields);
    defer loaded_single.deinit();
    var loaded_sharded = try loadDequantizedHi4(allocator, cfg, sharded.fields);
    defer loaded_sharded.deinit();
    const single_weight = (try loaded_single.getF32("layer.weight")) orelse
        return error.MissingLoadedWeight;
    const sharded_weight = (try loaded_sharded.getF32("layer.weight")) orelse
        return error.MissingLoadedWeight;
    try std.testing.expectEqual(rows * cols, single_weight.len);
    try std.testing.expectEqual(single_weight.len, sharded_weight.len);
    for (single_weight, sharded_weight) |a, b| {
        try std.testing.expect(std.math.isFinite(a));
        try std.testing.expect(std.math.isFinite(b));
        try std.testing.expectEqual(a, b);
    }
}

// ---------------------------------------------------------------------------
// HI4 v1 — Full KFC port from HI2 v7.0 (zero duplication)
// ---------------------------------------------------------------------------

pub const TileOrder = enum {
    row_major,
    input_major,
};

pub const HI4_V1_DEFAULT_K_OUT: u16 = 8;
pub const HI4_V1_KURT_GATE: f64 = 100.0;
pub const HI4_V1_DEFAULT_DENSE_DAMP: f64 = 0.01;

pub const Hi4V1Options = struct {
    group: usize = HI4_GROUP,
    /// Tier-1 pre-FWHT outlier-channel strip (`0, 4, 8, 16`; default `8`),
    /// mapped onto `hi4_esc_cols` / `hi4_esc_col_weight8` / `hi4_esc_col_scale`.
    k_out: u16 = HI4_V1_DEFAULT_K_OUT,
    /// Block-`rot_in` `h_in_blocks` damping for heavy-tailed layers
    /// (`x_max_kurt >= kurt_gate`, `hi2_v7.DEFAULT_DAMP = 1.00`).
    damp: f64 = v7q.DEFAULT_DAMP,
    /// Dense rotated `h_rot` damping for well-conditioned layers
    /// (`x_max_kurt < kurt_gate`, default `0.01`).
    dense_damp: f64 = HI4_V1_DEFAULT_DENSE_DAMP,
    /// Calibration activation max channel kurtosis threshold separating
    /// dense `H_rot` LDLQ (`< kurt_gate`) from block-128 `h_in_blocks` (`>= kurt_gate`).
    kurt_gate: f64 = HI4_V1_KURT_GATE,
    /// Optional calibration activation max channel kurtosis (train split only).
    x_max_kurt: ?f64 = null,
    /// Closed-form Hessian-weighted E4M3 `s2` refinement iterations after grid init.
    scale_iters: u8 = 1,
    lwc: bool = true,
    /// Weight-side E4M3 `s2` neighbor search only (matches `searchScaleRow`).
    /// Full real-text joint `(s2, sa, zp)` QAD is a separate mandatory stage-2
    /// pass enforced by the checkpoint exporter (see `docs/specs/hi4.md` §3.12).
    qad: bool = true,
    /// Unsupported in `hi4-v1` (blind `alpha=0.25` SmoothQuant regressed -2.20 dB);
    /// setting `true` fails closed with `error.AutoSmoothUnsupported`.
    auto_smooth: bool = false,
    dead_neuron_rms_thresh: f64 = 1e-4,
    col_seed: u32 = kir.SEED_COL,
    col_off: u32 = 0,
    tile_order: TileOrder = .input_major,
    /// Pad each `16 x 16` tile row up to a multiple of 4 u32 words (16 B) for
    /// coalesced `uint4` loads.
    align_16b: bool = false,
    /// Optional rotated dense input Hessian `[K, K]` used when `x_max_kurt < kurt_gate`.
    h_rot: ?DenseMatrix = null,
    /// Optional pre-factored upper Cholesky factor `U` of `(H_rot + damp*I)^-1`
    /// (from `prepareHessianInvV6`), avoiding redundant `O(K^3)` inversions.
    pre_u_hinv: ?[]const f64 = null,
    /// Optional unrotated block-diagonal input Hessian `[K/128, 128, 128]`.
    h_in_blocks: ?[]const f64 = null,
    /// Optional pre-factored block-`rot_in` input Hessian shared across layers/experts.
    pre_h_in: ?*const v7q.PreFactoredInHessian = null,
    /// Optional unrotated activation RMS `[K]` for dead-neuron nullspace harvesting.
    act_rms: ?[]const f64 = null,
    /// Optional block-diagonal output Fisher `[R / h_out_block_size, B, B]` for distortion reporting.
    h_out_block: ?[]const f64 = null,
    h_out_block_size: usize = 0,
};

pub const Hi4V1Result = struct {
    tensor: Hi4Tensor,
    tile_order: TileOrder,
    packed_input_major: []u32 = &.{},
    tile_row_words: usize = 0,
    n_dead_cols: usize = 0,
    used_dense_h: bool = false,
    /// True when produced by single-matrix PTQ/weight-QAD without the
    /// mandatory stage-2 real-text joint `(s2, sa, zp)` QAD pass.
    requires_joint_qad: bool = true,
    fisher_distortion: ?f64 = null,

    pub fn deinit(self: *Hi4V1Result, allocator: std.mem.Allocator) void {
        self.tensor.deinit(allocator);
        if (self.packed_input_major.len != 0) allocator.free(self.packed_input_major);
        self.* = undefined;
    }
};

fn refineGroupScaleHessianE4M3(
    blk: []const f64,
    diag_w: ?[]const f64,
    init_s: f32,
    qmin: i32,
    qmax: i32,
    iters: u8,
    out_q: []i8,
) f32 {
    return refineGroupScaleHessianE4M3Mode(blk, diag_w, init_s, qmin, qmax, iters, false, out_q);
}

fn refineGroupScaleHessianE4M3Mode(
    blk: []const f64,
    diag_w: ?[]const f64,
    init_s: f32,
    qmin: i32,
    qmax: i32,
    iters: u8,
    midrise16: bool,
    out_q: []i8,
) f32 {
    const n = blk.len;
    const qmin_f: f64 = @floatFromInt(qmin);
    const qmax_f: f64 = @floatFromInt(qmax);
    const q_off: f64 = if (midrise16) 0.5 else 0.0;
    var best_s: f32 = e4m3RoundF32(if (init_s < MIN_SCALE_F32) MIN_SCALE_F32 else init_s);
    var best_q: [MAX_SCALE_GROUP]i8 = undefined;
    var cand_q: [MAX_SCALE_GROUP]i8 = undefined;
    @memcpy(best_q[0..n], out_q[0..n]);

    const evalCost = struct {
        fn run(b: []const f64, dw: ?[]const f64, q: []const i8, s: f32, off: f64) f64 {
            const sf: f64 = @floatCast(s);
            var cost: f64 = 0.0;
            for (0..b.len) |i| {
                const d = b[i] - (@as(f64, @floatFromInt(q[i])) + off) * sf;
                const w_i = if (dw) |dv| @max(0.0, dv[i]) else 1.0;
                cost += w_i * d * d;
            }
            return cost;
        }
    }.run;

    var best_cost = evalCost(blk, diag_w, best_q[0..n], best_s, q_off);
    var it: u8 = 0;
    while (it < iters) : (it += 1) {
        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (0..n) |i| {
            const qf: f64 = @as(f64, @floatFromInt(best_q[i])) + q_off;
            const w_i = if (diag_w) |dv| @max(0.0, dv[i]) else 1.0;
            num += w_i * blk[i] * qf;
            den += w_i * qf * qf;
        }
        if (!(den > 0.0) or !std.math.isFinite(den) or !std.math.isFinite(num)) break;
        const s_opt = @max(num / den, MIN_SCALE_CLAMP_F64);
        const cand_s = e4m3RoundF32(@floatCast(s_opt));
        if (cand_s == best_s or !(cand_s >= MIN_SCALE_F32)) break;
        const s_div: f64 = @floatCast(cand_s);
        for (0..n) |i| {
            var qf = roundHalfEvenF64(blk[i] / s_div - q_off);
            if (qf < qmin_f) qf = qmin_f;
            if (qf > qmax_f) qf = qmax_f;
            cand_q[i] = @intFromFloat(qf);
        }
        const cand_cost = evalCost(blk, diag_w, cand_q[0..n], cand_s, q_off);
        if (!(cand_cost < best_cost)) break;
        best_cost = cand_cost;
        best_s = cand_s;
        @memcpy(best_q[0..n], cand_q[0..n]);
    }
    @memcpy(out_q[0..n], best_q[0..n]);
    return best_s;
}

/// Packs row-major int4 words `[rows, cols/8]` into `input_major` `16x16` tiles
/// `[n_kt, n_rt, 16, tile_row_words]` where `tid = kt * n_rt + rt`.
/// When `align_16b` is true, `tile_row_words` is padded from `2` to `4` u32
/// words (16 B) so each tile row is `uint4`-aligned.
pub fn packInt4InputMajor(
    allocator: std.mem.Allocator,
    weight_rm: []const u32,
    rows: usize,
    cols: usize,
    align_16b: bool,
) !struct { data: []u32, tile_row_words: usize } {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 16 != 0) {
        return error.InvalidHi4Shape;
    }
    const wpr = cols / 8;
    if (weight_rm.len != try mulSize(rows, wpr)) return error.InvalidHi4TensorBytes;
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const tile_row_words: usize = if (align_16b) 4 else 2;
    const total = try mulSize(try mulSize(n_kt, n_rt), try mulSize(16, tile_row_words));
    const out = try allocator.alloc(u32, total);
    @memset(out, 0);
    for (0..n_kt) |kt| {
        for (0..n_rt) |rt| {
            const tid = kt * n_rt + rt;
            const tile_base = tid * 16 * tile_row_words;
            for (0..16) |lr| {
                const src_off = (rt * 16 + lr) * wpr + kt * 2;
                out[tile_base + lr * tile_row_words + 0] = weight_rm[src_off + 0];
                out[tile_base + lr * tile_row_words + 1] = weight_rm[src_off + 1];
            }
        }
    }
    return .{ .data = out, .tile_row_words = tile_row_words };
}

/// Inverse of `packInt4InputMajor`: unpacks `[n_kt, n_rt, 16, tile_row_words]`
/// back to row-major `[rows, cols/8]`.
pub fn unpackInt4InputMajor(
    allocator: std.mem.Allocator,
    packed_im: []const u32,
    rows: usize,
    cols: usize,
    tile_row_words: usize,
) ![]u32 {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 16 != 0 or tile_row_words < 2) {
        return error.InvalidHi4Shape;
    }
    const wpr = cols / 8;
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const expected = try mulSize(try mulSize(n_kt, n_rt), try mulSize(16, tile_row_words));
    if (packed_im.len != expected) return error.InvalidHi4TensorBytes;
    const out = try allocator.alloc(u32, try mulSize(rows, wpr));
    for (0..n_kt) |kt| {
        for (0..n_rt) |rt| {
            const tid = kt * n_rt + rt;
            const tile_base = tid * 16 * tile_row_words;
            for (0..16) |lr| {
                const dst_off = (rt * 16 + lr) * wpr + kt * 2;
                out[dst_off + 0] = packed_im[tile_base + lr * tile_row_words + 0];
                out[dst_off + 1] = packed_im[tile_base + lr * tile_row_words + 1];
            }
        }
    }
    return out;
}

/// HI4 v1 Full KFC encoder reusing `hi2_hessian` and `hi2_v7_quant` directly:
/// - Tier-1 pre-FWHT `k_out` strip into `esc_cols` / `esc_col_weight8` / `esc_col_scale`
/// - Block-`rot_in` `h_in_blocks` `blockLdlFactorPsd` LDLQ (`damp = 1.00`) +
///   dead-neuron nullspace harvesting
/// - Grid init + `scale_iters` closed-form Hessian-weighted E4M3 `s2` refinement
/// - Optional `input_major` tile packing (16 B aligned when `align_16b`)
/// - `auto_smooth = false` default
pub fn quantizeMatrixHi4V1(
    allocator: std.mem.Allocator,
    w: F32View,
    options: Hi4V1Options,
) !Hi4V1Result {
    if (!groupSupported(options.group)) return error.InvalidHi4Group;
    if (options.auto_smooth) return error.AutoSmoothUnsupported;
    if (options.h_in_blocks != null and options.pre_h_in != null) return error.InvalidHi4Options;
    const group = options.group;
    const r = w.rows;
    const k = w.cols;
    if (r == 0 or k == 0 or k % HI4_ROT != 0 or k % group != 0) return error.InvalidHi4Shape;
    const ng = k / group;
    const n_in_blk = k / HI4_ROT;
    if (options.h_in_blocks) |hb| {
        if (hb.len != n_in_blk * HI4_ROT * HI4_ROT) return error.InvalidHessianShape;
    }
    if (options.pre_h_in) |ph| {
        if (ph.cols != k or ph.rot_in != HI4_ROT) return error.InvalidHessianShape;
    }
    if (options.act_rms) |ar| {
        if (ar.len != k) return error.InvalidHi4Shape;
    }

    // Materialize contiguous f32 copy (so strided F32View works seamlessly).
    const w_main = try allocator.alloc(f32, try mulSize(r, k));
    defer allocator.free(w_main);
    for (0..r) |ri| @memcpy(w_main[ri * k ..][0..k], w.row(ri));

    // Tier-1 pre-FWHT outlier-channel strip via hi2_v7.selectOutlierChannels.
    var diag_h: []f64 = &.{};
    defer if (diag_h.len != 0) allocator.free(diag_h);
    if (options.k_out > 0 and options.h_in_blocks != null) {
        const hb = options.h_in_blocks.?;
        diag_h = try allocator.alloc(f64, k);
        for (0..n_in_blk) |bi| {
            const off = bi * HI4_ROT * HI4_ROT;
            for (0..HI4_ROT) |i| {
                diag_h[bi * HI4_ROT + i] = @max(0.0, hb[off + i * HI4_ROT + i]);
            }
        }
    }
    const sel_u16 = try v7q.selectOutlierChannels(
        allocator,
        w_main,
        @intCast(r),
        @intCast(k),
        options.k_out,
        if (diag_h.len != 0) diag_h else null,
    );
    defer allocator.free(sel_u16);
    const n_ec = sel_u16.len;

    const esc_cols_out: []i32 = if (n_ec > 0) try allocator.alloc(i32, n_ec) else &.{};
    errdefer if (esc_cols_out.len != 0) allocator.free(esc_cols_out);
    const esc_col_weight8_out: []i8 = if (n_ec > 0) try allocator.alloc(i8, try mulSize(r, n_ec)) else &.{};
    errdefer if (esc_col_weight8_out.len != 0) allocator.free(esc_col_weight8_out);
    const esc_col_scale_out: []f16 = if (n_ec > 0) try allocator.alloc(f16, n_ec) else &.{};
    errdefer if (esc_col_scale_out.len != 0) allocator.free(esc_col_scale_out);

    for (sel_u16, 0..) |c_u16, ei| {
        const c: usize = c_u16;
        esc_cols_out[ei] = @intCast(c);
        var amax: f32 = 0.0;
        for (0..r) |ri| amax = @max(amax, @abs(w_main[ri * k + c]));
        if (amax < MIN_CSCALE_CLAMP_F32) amax = MIN_CSCALE_CLAMP_F32;
        const cscale_h: f16 = @floatCast(amax / 127.0);
        esc_col_scale_out[ei] = cscale_h;
        const cscale_eff: f32 = @max(@as(f32, @floatCast(cscale_h)), MIN_SCALE_F32);
        for (0..r) |ri| {
            const val = w_main[ri * k + c];
            var qf = roundHalfEvenF32(val / cscale_eff);
            qf = std.math.clamp(qf, -127.0, 127.0);
            esc_col_weight8_out[ri * n_ec + ei] = @intFromFloat(qf);
            // Zero stripped column before s1 normalization & FWHT.
            w_main[ri * k + c] = 0.0;
        }
    }

    if (options.col_off != 0 or options.col_seed != kir.SEED_COL) {
        return error.UnsupportedHi4RotationOffset;
    }
    const use_dense_h = options.h_rot != null and
        options.pre_h_in == null and
        (options.x_max_kurt == null or options.x_max_kurt.? < options.kurt_gate);
    if (!use_dense_h and options.pre_h_in != null and n_ec > 0) {
        return error.PreFactoredHessianIncompatibleWithOutlierStrip;
    }

    // Factor block-diagonal input Hessian using hi2_v7.factorInBlocksWithDeadCols
    // (reuses hi2_hessian.blockLdlFactorPsd + dead-neuron nullspace harvesting).
    var owned_pre: ?v7q.PreFactoredInHessian = null;
    defer if (owned_pre) |*op| op.deinit(allocator);
    if (!use_dense_h) {
        if (options.h_in_blocks) |hb| {
            const use_dead = (options.act_rms != null and options.dead_neuron_rms_thresh > 0.0) or n_ec > 0;
            var hb_work: []f64 = &.{};
            defer if (hb_work.len != 0) allocator.free(hb_work);
            var arms_work: []f64 = &.{};
            defer if (arms_work.len != 0) allocator.free(arms_work);
            var hb_use: []const f64 = hb;
            var arms_use: ?[]const f64 = options.act_rms;
            var thresh_use: f64 = options.dead_neuron_rms_thresh;
            if (n_ec > 0) {
                hb_work = try allocator.dupe(f64, hb);
                arms_work = try allocator.alloc(f64, k);
                if (options.act_rms) |ar| {
                    @memcpy(arms_work, ar);
                } else {
                    @memset(arms_work, 1.0);
                }
                for (sel_u16) |c_u16| {
                    const c: usize = c_u16;
                    const bi = c / HI4_ROT;
                    const lc = c % HI4_ROT;
                    const off = bi * HI4_ROT * HI4_ROT;
                    @memset(hb_work[off + lc * HI4_ROT ..][0..HI4_ROT], 0.0);
                    for (0..HI4_ROT) |row_i| hb_work[off + row_i * HI4_ROT + lc] = 0.0;
                    arms_work[c] = 0.0;
                }
                hb_use = hb_work;
                arms_use = arms_work;
                if (!(thresh_use > 0.0)) thresh_use = 1e-4;
            }
            owned_pre = try v7q.factorInBlocksWithDeadCols(
                allocator,
                hb_use,
                @intCast(k),
                HI4_ROT,
                options.damp,
                if (use_dead) arms_use else null,
                if (use_dead) thresh_use else 0.0,
            );
        }
    }
    const pre_h: ?*const v7q.PreFactoredInHessian = if (owned_pre) |*op| op else options.pre_h_in;

    // Stage 1 normalization + signed FWHT-128 rotation on w_main.
    const s1 = try allocator.alloc(f32, r);
    defer allocator.free(s1);
    const work = try allocator.alloc(f64, try mulSize(r, k));
    defer allocator.free(work);
    const row_f32 = try allocator.alloc(f32, k);
    defer allocator.free(row_f32);

    for (0..r) |ri| {
        const src_row = w_main[ri * k ..][0..k];
        var scale = sampleStdF64(src_row);
        if (scale < MIN_ROW_SCALE) scale = MIN_ROW_SCALE;
        s1[ri] = scale;
        for (src_row, 0..) |v, c| row_f32[c] = v / scale;
        try kir.rot1dSeed(row_f32, options.col_off, options.col_seed);
        for (row_f32, 0..) |v, c| work[ri * k + c] = @floatCast(v);
    }

    const rot_signs = try allocator.alloc(i8, k);
    errdefer allocator.free(rot_signs);
    for (0..k) |c| {
        const idx = options.col_off +% @as(u32, @intCast(c));
        rot_signs[c] = if (kir.colSign(options.col_seed, idx) < 0.0) -1 else 1;
    }

    const q = try allocator.alloc(i8, try mulSize(r, k));
    defer allocator.free(q);
    @memset(q, 0);
    const gs = try allocator.alloc(f32, try mulSize(r, ng));
    defer allocator.free(gs);
    @memset(gs, 0.0);

    const one_clip = [_]f64{8.0};
    const clips: []const f64 = if (options.lwc) HI4_CLIPS[0..] else one_clip[0..];
    var blk_row: [HI4_MAX_GROUP]f64 = undefined;
    var qrow: [HI4_MAX_GROUP]i8 = undefined;

    if (use_dense_h) {
        // Well-conditioned layers (x_max_kurt < kurt_gate): reuse dense H_rot
        // LDLQ (`damp = dense_damp`, default 0.01) to preserve cross-block correlations.
        const h64_dense = try denseToF64(allocator, options.h_rot.?, k);
        defer allocator.free(h64_dense);
        if (n_ec > 0) {
            // Strip escaped raw columns orthogonally in rotated space:
            // H' = (I - P_esc) H_rot (I - P_esc), independent of column signs.
            try projectOutRawColsRotatedHessian(allocator, h64_dense, k, sel_u16);
        }
        const use_pre_u = (n_ec == 0 and options.pre_u_hinv != null);
        const owned_u_hinv: []f64 = if (!use_pre_u)
            try prepareHessianInvV6(allocator, try F64View.init(h64_dense, k, k), options.dense_damp)
        else
            &.{};
        defer if (owned_u_hinv.len != 0) allocator.free(owned_u_hinv);
        const u_hinv: []const f64 = if (use_pre_u) blk: {
            const pu = options.pre_u_hinv.?;
            if (pu.len != try mulSize(k, k)) return error.InvalidHessianShape;
            break :blk pu;
        } else owned_u_hinv;
        const e_mat: []f64 = if (k > group) try allocator.alloc(f64, try mulSize(r, group)) else &.{};
        defer if (e_mat.len != 0) allocator.free(e_mat);
        const p_cols: []f64 = if (k > group) try allocator.alloc(f64, try mulSize(group, k)) else &.{};
        defer if (p_cols.len != 0) allocator.free(p_cols);
        var hgg_buf: [HI4_MAX_GROUP * HI4_MAX_GROUP]f64 = undefined;
        var diag_g: [HI4_MAX_GROUP]f64 = undefined;

        for (0..ng) |g| {
            const g0 = g * group;
            const g1 = g0 + group;
            const hgg = fillHessianBlock(h64_dense, k, g0, group, &hgg_buf);
            for (0..group) |i| diag_g[i] = @max(0.0, hgg[i * group + i]);
            for (0..r) |ri| {
                @memcpy(blk_row[0..group], work[ri * k + g0 ..][0..group]);
                var s_sel = try searchScaleRow(blk_row[0..group], hgg, -8, 7, clips, options.qad, qrow[0..group]);
                if (options.scale_iters > 0) {
                    s_sel = refineGroupScaleHessianE4M3(blk_row[0..group], diag_g[0..group], s_sel, -8, 7, options.scale_iters, qrow[0..group]);
                }
                @memcpy(q[ri * k + g0 ..][0..group], qrow[0..group]);
                gs[ri * ng + g] = s_sel;
                if (g1 < k) {
                    const s64: f64 = @floatCast(s_sel);
                    for (0..group) |j| {
                        e_mat[ri * group + j] = blk_row[j] - @as(f64, @floatFromInt(qrow[j])) * s64;
                    }
                }
            }
            if (g1 < k) {
                try applyDenseGptqUpdate(u_hinv, k, group, g0, g1, r, e_mat, p_cols, work);
            }
        }
    } else {
        const g_per_blk = HI4_ROT / group;
        var err_row: [HI4_MAX_GROUP]f64 = undefined;
        var hgg_diag_buf: [HI4_MAX_GROUP * HI4_MAX_GROUP]f64 = undefined;

        for (0..n_in_blk) |bi| {
            const b0 = bi * HI4_ROT;
            const lf_opt: ?*const hi2_hess.LdlFactor = if (pre_h) |ph| &ph.ldls[bi] else null;
            const diag_blk: ?[]const f64 = if (pre_h) |ph| ph.diag_w[b0..][0..HI4_ROT] else null;

            // Right-to-left Block-LDLQ over groups inside each 128-col FWHT block.
            var g_rev: usize = g_per_blk;
            while (g_rev > 0) {
                g_rev -= 1;
                const g_local = g_rev * group;
                const g_abs = b0 + g_local;
                const og = g_abs / group;
                const dw_g: ?[]const f64 = if (diag_blk) |db| db[g_local..][0..group] else null;
                const hgg: ?[]const f64 = if (dw_g) |dv| hgg_blk: {
                    @memset(hgg_diag_buf[0 .. group * group], 0.0);
                    for (0..group) |i| hgg_diag_buf[i * group + i] = @max(0.0, dv[i]);
                    break :hgg_blk hgg_diag_buf[0 .. group * group];
                } else null;

                for (0..r) |ri| {
                    const wrow = work[ri * k ..][0..k];
                    @memcpy(blk_row[0..group], wrow[g_abs..][0..group]);
                    var s_sel = try searchScaleRow(
                        blk_row[0..group],
                        hgg,
                        -8,
                        7,
                        clips,
                        options.qad,
                        qrow[0..group],
                    );
                    if (options.scale_iters > 0) {
                        s_sel = refineGroupScaleHessianE4M3(
                            blk_row[0..group],
                            dw_g,
                            s_sel,
                            -8,
                            7,
                            options.scale_iters,
                            qrow[0..group],
                        );
                    }
                    @memcpy(q[ri * k + g_abs ..][0..group], qrow[0..group]);
                    gs[ri * ng + og] = s_sel;

                    // Right-to-left Block-LDLQ update: W[:, c] += sum_{j>c} (W[:, j] - W_q[:, j]) * L[j, c].
                    if (lf_opt) |lf| {
                        if (g_local > 0) {
                            const s64: f64 = @floatCast(s_sel);
                            for (0..group) |j| {
                                err_row[j] = blk_row[j] - @as(f64, @floatFromInt(qrow[j])) * s64;
                            }
                            for (0..g_local) |c_loc| {
                                var delta: f64 = 0.0;
                                for (0..group) |j| {
                                    delta += err_row[j] * lf.l[(g_local + j) * HI4_ROT + c_loc];
                                }
                                wrow[b0 + c_loc] += delta;
                            }
                        }
                    }
                }
            }
        }
    }

    const weight_out = try allocator.alloc(u32, try mulSize(r, k / 8));
    errdefer allocator.free(weight_out);
    try packInt4(try I8View.init(q, r, k), try U32Mut.init(weight_out, r, k / 8));

    const row_scale_out = try allocator.alloc(f16, r);
    errdefer allocator.free(row_scale_out);
    for (0..r) |ri| row_scale_out[ri] = @floatCast(s1[ri]);

    const group_scale_out = try allocator.alloc(u8, try mulSize(r, ng));
    errdefer allocator.free(group_scale_out);
    for (gs, 0..) |v, i| group_scale_out[i] = e4m3FromF32(v);

    var packed_im: []u32 = &.{};
    var tile_row_words: usize = 0;
    if (options.tile_order == .input_major and r % 16 == 0 and k % 16 == 0) {
        const res = try packInt4InputMajor(allocator, weight_out, r, k, options.align_16b);
        packed_im = res.data;
        tile_row_words = res.tile_row_words;
    }
    errdefer if (packed_im.len != 0) allocator.free(packed_im);

    // Optional two-sided Kronecker-Fisher distortion report via hi2_hessian.
    // Computed in the unrotated input basis to match `h_in_blocks` and avoid
    // double-applying `row_scale_out` (already included in `dequantizeHi4`).
    var fisher_dist: ?f64 = null;
    if (options.h_out_block != null and options.h_in_blocks != null and options.h_out_block_size > 0) {
        const hb = options.h_in_blocks.?;
        const ho = options.h_out_block.?;
        const w_ref_blk = try allocator.alloc(f32, r * HI4_ROT);
        defer allocator.free(w_ref_blk);
        const w_q_blk = try allocator.alloc(f64, r * HI4_ROT);
        defer allocator.free(w_q_blk);
        const dq_raw = try dequantizeHi4V1(allocator, &.{
            .rows = r,
            .cols = k,
            .group = group,
            .weight = weight_out,
            .row_scale = row_scale_out,
            .group_scale = group_scale_out,
            .rot_signs = rot_signs,
            .esc_cols = esc_cols_out,
            .esc_col_weight8 = esc_col_weight8_out,
            .esc_col_scale = esc_col_scale_out,
        }, options.col_off, options.col_seed);
        defer allocator.free(dq_raw);
        var sum_d: f64 = 0.0;
        for (0..n_in_blk) |bi| {
            const b0 = bi * HI4_ROT;
            for (0..r) |ri| {
                for (0..HI4_ROT) |c| {
                    w_ref_blk[ri * HI4_ROT + c] = w.at(ri, b0 + c);
                    w_q_blk[ri * HI4_ROT + c] = @floatCast(dq_raw[ri * k + b0 + c]);
                }
            }
            sum_d += try hi2_hess.twoSidedFisherDistortionBlocked(
                allocator,
                w_ref_blk,
                w_q_blk,
                hb[bi * HI4_ROT * HI4_ROT ..][0 .. HI4_ROT * HI4_ROT],
                ho,
                options.h_out_block_size,
                r,
                HI4_ROT,
            );
        }
        fisher_dist = sum_d;
    }

    return .{
        .tensor = .{
            .rows = r,
            .cols = k,
            .group = group,
            .weight = weight_out,
            .row_scale = row_scale_out,
            .group_scale = group_scale_out,
            .rot_signs = rot_signs,
            .esc_cols = esc_cols_out,
            .esc_col_weight8 = esc_col_weight8_out,
            .esc_col_scale = esc_col_scale_out,
        },
        .tile_order = if (packed_im.len != 0) .input_major else .row_major,
        .packed_input_major = packed_im,
        .tile_row_words = tile_row_words,
        .n_dead_cols = if (pre_h) |ph| ph.n_dead_cols else 0,
        .used_dense_h = use_dense_h,
        .fisher_distortion = fisher_dist,
    };
}

/// Dequantizes a `hi4-v1` tensor back to the raw input basis: unrotates the
/// main int4 matrix, then adds the pre-FWHT `esc_cols` A8 residual stream.
pub fn dequantizeHi4V1(
    allocator: std.mem.Allocator,
    t: *const Hi4Tensor,
    col_off: u32,
    col_seed: u32,
) ![]f32 {
    try t.validate();
    const out = try dequantizeHi4(allocator, t, false);
    errdefer allocator.free(out);
    for (0..t.rows) |ri| {
        try kir.unrot1dSeed(out[ri * t.cols ..][0..t.cols], col_off, col_seed);
    }
    const n_ec = t.esc_cols.len;
    if (n_ec > 0) {
        const parts: Hi4ByteParts = .{
            .weight = &.{},
            .row_scale = &.{},
            .group_scale = &.{},
            .esc_cols = std.mem.sliceAsBytes(t.esc_cols),
            .esc_col_weight8 = std.mem.sliceAsBytes(t.esc_col_weight8),
            .esc_col_scale = std.mem.sliceAsBytes(t.esc_col_scale),
        };
        try applyPreFwhtEscColsBytes(parts, t.rows, t.cols, out);
    }
    return out;
}

test "hi4-v1 input_major pack/unpack round-trips with and without 16B alignment" {
    const alloc = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 128;
    const wpr = cols / 8;
    const rm = try alloc.alloc(u32, rows * wpr);
    defer alloc.free(rm);
    for (rm, 0..) |*v, i| v.* = @intCast(i * 2654435761 % 0xFFFFFFFF);

    for ([_]bool{ false, true }) |align16| {
        const p = try packInt4InputMajor(alloc, rm, rows, cols, align16);
        defer alloc.free(p.data);
        try std.testing.expectEqual(@as(usize, if (align16) 4 else 2), p.tile_row_words);
        const back = try unpackInt4InputMajor(alloc, p.data, rows, cols, p.tile_row_words);
        defer alloc.free(back);
        try std.testing.expectEqualSlices(u32, rm, back);
    }
}

test "hi4-v1 beats hi4-v0 on heavy-tailed activation outliers and matches split residual" {
    const alloc = std.testing.allocator;
    const m: usize = 32;
    const r: usize = 32;
    const k: usize = 128;

    var prng = std.Random.DefaultPrng.init(0x4140_0001);
    const rng = prng.random();

    const w = try alloc.alloc(f32, r * k);
    defer alloc.free(w);
    const x = try alloc.alloc(f32, m * k);
    defer alloc.free(x);
    const h = try alloc.alloc(f64, k * k);
    defer alloc.free(h);
    const h_rot = try alloc.alloc(f64, k * k);
    defer alloc.free(h_rot);
    @memset(h, 0.0);
    @memset(h_rot, 0.0);

    for (0..r) |ri| {
        for (0..k) |c| {
            w[ri * k + c] = rng.floatNorm(f32) * 0.25;
        }
    }
    // Heavy-tailed outlier channel at column 7 and column 65.
    for (0..m) |mi| {
        for (0..k) |c| {
            x[mi * k + c] = rng.floatNorm(f32) * 0.5;
        }
        x[mi * k + 7] = (if ((mi & 1) == 0) @as(f32, 1.0) else -1.0) * 80.0;
        x[mi * k + 65] = (if ((mi & 2) == 0) @as(f32, 1.0) else -1.0) * 60.0;
    }
    for (0..r) |ri| {
        w[ri * k + 7] += rng.floatNorm(f32) * 1.2;
        w[ri * k + 65] += rng.floatNorm(f32) * 0.9;
    }

    // Build H = X^T X / M and rotated H_rot for hi4-v0.
    for (0..m) |mi| {
        const xr = x[mi * k ..][0..k];
        for (0..k) |i| {
            for (0..k) |j| h[i * k + j] += @as(f64, xr[i]) * @as(f64, xr[j]) / @as(f64, @floatFromInt(m));
        }
    }
    const x_rot = try alloc.dupe(f32, x);
    defer alloc.free(x_rot);
    for (0..m) |mi| try kir.rot1dSeed(x_rot[mi * k ..][0..k], 0, HI4_SEED_COL);
    for (0..m) |mi| {
        const xr = x_rot[mi * k ..][0..k];
        for (0..k) |i| {
            for (0..k) |j| h_rot[i * k + j] += @as(f64, xr[i]) * @as(f64, xr[j]) / @as(f64, @floatFromInt(m));
        }
    }

    const wv = try F32View.init(w, r, k);
    var v0 = try quantizeMatrixHi4(alloc, wv, .{ .f64 = try F64View.init(h_rot, k, k) }, .{
        .group = 32,
        .gptq = true,
        .lwc = true,
        .qad = true,
        .damp = 0.01,
        .escape_cols = 0,
    });
    defer v0.deinit(alloc);

    var v1 = try quantizeMatrixHi4V1(alloc, wv, .{
        .group = 32,
        .k_out = 4,
        .damp = v7q.DEFAULT_DAMP,
        .scale_iters = 1,
        .h_in_blocks = h,
        .tile_order = .input_major,
        .align_16b = true,
    });
    defer v1.deinit(alloc);
    try std.testing.expect(v1.packed_input_major.len > 0);
    try std.testing.expectEqual(@as(usize, 4), v1.tile_row_words);

    // Exact FP32 reference output y_ref = X * W^T.
    const y_ref = try alloc.alloc(f64, m * r);
    defer alloc.free(y_ref);
    for (0..m) |mi| {
        for (0..r) |ri| {
            var acc: f64 = 0.0;
            for (0..k) |c| acc += @as(f64, x[mi * k + c]) * @as(f64, w[ri * k + c]);
            y_ref[mi * r + ri] = acc;
        }
    }

    // HI4 v0 W4A4 output (rotated X quantized to int4 * Wq_rot).
    const dq0_rot = try dequantizeHi4(alloc, &v0, true);
    defer alloc.free(dq0_rot);
    var x0_q = try hi4_act_qad.quantizeActivationsHi4(alloc, x_rot, m, k, 32, true);
    defer x0_q.deinit();
    const x0_dq = try hi4_act_qad.dequantizeActivationsHi4(alloc, x0_q.q, x0_q.sa, x0_q.zp, m, k, 32);
    defer alloc.free(x0_dq);

    // HI4 v1 W4A4 output via split activation path (main FWHT int4 + K_out residual).
    const dq1_main_rot = try dequantizeHi4(alloc, &v1.tensor, false);
    defer alloc.free(dq1_main_rot);
    var x1_split = try hi4_act_qad.quantizeActivationsHi4V1Split(
        alloc,
        x,
        m,
        k,
        32,
        v1.tensor.rot_signs,
        v1.tensor.esc_cols,
        true,
    );
    defer x1_split.deinit();
    const x1_dq = try hi4_act_qad.dequantizeActivationsHi4(
        alloc,
        x1_split.main_q.q,
        x1_split.main_q.sa,
        x1_split.main_q.zp,
        m,
        k,
        32,
    );
    defer alloc.free(x1_dq);

    // Also verify dequantizeHi4V1 matches (main_unrot + esc_col_weight8 * esc_col_scale).
    const dq1_raw = try dequantizeHi4V1(alloc, &v1.tensor, 0, HI4_SEED_COL);
    defer alloc.free(dq1_raw);

    var sig: f64 = 0.0;
    var err0: f64 = 0.0;
    var err1: f64 = 0.0;
    var err1_raw_check: f64 = 0.0;
    for (0..m) |mi| {
        for (0..r) |ri| {
            var y0: f64 = 0.0;
            var y1: f64 = 0.0;
            var y1_raw_q: f64 = 0.0;
            for (0..k) |c| {
                y0 += @as(f64, x0_dq[mi * k + c]) * @as(f64, dq0_rot[ri * k + c]);
                y1 += @as(f64, x1_dq[mi * k + c]) * @as(f64, dq1_main_rot[ri * k + c]);
                y1_raw_q += @as(f64, x[mi * k + c]) * @as(f64, dq1_raw[ri * k + c]);
            }
            const k_out = v1.tensor.esc_cols.len;
            for (0..k_out) |ei| {
                const cscale: f64 = @floatCast(v1.tensor.esc_col_scale[ei]);
                const w8: f64 = @floatFromInt(v1.tensor.esc_col_weight8[ri * k_out + ei]);
                y1 += @as(f64, x1_split.res_x[mi * k_out + ei]) * w8 * cscale;
            }
            // Check exact match between unrotated split-residual dot product and dequantizeHi4V1.
            var y1_unq_split: f64 = 0.0;
            const x_main_unq = try alloc.dupe(f32, x[mi * k ..][0..k]);
            defer alloc.free(x_main_unq);
            for (v1.tensor.esc_cols) |cr| x_main_unq[@intCast(cr)] = 0.0;
            try kir.rot1dSeed(x_main_unq, 0, HI4_SEED_COL);
            for (0..k) |c| y1_unq_split += @as(f64, x_main_unq[c]) * @as(f64, dq1_main_rot[ri * k + c]);
            for (0..k_out) |ei| {
                const cscale: f64 = @floatCast(v1.tensor.esc_col_scale[ei]);
                const w8: f64 = @floatFromInt(v1.tensor.esc_col_weight8[ri * k_out + ei]);
                y1_unq_split += @as(f64, x1_split.res_x[mi * k_out + ei]) * w8 * cscale;
            }
            err1_raw_check = @max(err1_raw_check, @abs(y1_unq_split - y1_raw_q));

            const yr = y_ref[mi * r + ri];
            sig += yr * yr;
            err0 += (yr - y0) * (yr - y0);
            err1 += (yr - y1) * (yr - y1);
        }
    }
    const sqnr0 = 10.0 * @log10(sig / @max(err0, 1e-30));
    const sqnr1 = 10.0 * @log10(sig / @max(err1, 1e-30));
    try std.testing.expect(err1_raw_check < 1e-2);
    try std.testing.expect(sqnr1 > sqnr0 + 1.0);
}

test "hi4-v1 fail-closed checks, Fisher basis parity, and version-aware loadDequantizedHi4" {
    const alloc = std.testing.allocator;
    const r: usize = 16;
    const k: usize = 128;
    const w = try alloc.alloc(f32, r * k);
    defer alloc.free(w);
    const hb = try alloc.alloc(f64, k * k);
    defer alloc.free(hb);
    const ho = try alloc.alloc(f64, r * r);
    defer alloc.free(ho);
    @memset(hb, 0.0);
    @memset(ho, 0.0);
    for (0..k) |i| hb[i * k + i] = 1.0;
    for (0..r) |i| ho[i * r + i] = 1.0;
    for (w, 0..) |*v, i| v.* = 0.05 * @as(f32, @floatFromInt(@as(i32, @intCast((i * 17) % 23)) - 11));
    // Strong outlier column so pre-FWHT vs post-FWHT mismatch would be huge.
    for (0..r) |ri| w[ri * k + 5] = if ((ri & 1) == 0) 6.0 else -6.0;
    const wv = try F32View.init(w, r, k);

    // 1. auto_smooth=true fails closed.
    try std.testing.expectError(error.AutoSmoothUnsupported, quantizeMatrixHi4V1(alloc, wv, .{ .auto_smooth = true }));
    // 2. Non-default col_off / col_seed with h_in_blocks fails closed.
    try std.testing.expectError(error.UnsupportedHi4RotationOffset, quantizeMatrixHi4V1(alloc, wv, .{
        .h_in_blocks = hb,
        .col_off = 128,
    }));

    // 3. Fisher distortion matches raw-basis identity-weighted squared error (no double s1).
    var res = try quantizeMatrixHi4V1(alloc, wv, .{
        .k_out = 4,
        .h_in_blocks = hb,
        .h_out_block = ho,
        .h_out_block_size = r,
    });
    defer res.deinit(alloc);
    try std.testing.expect(res.requires_joint_qad);
    try std.testing.expect(res.fisher_distortion != null);
    const dq_full_raw = try dequantizeHi4V1(alloc, &res.tensor, 0, kir.SEED_COL);
    defer alloc.free(dq_full_raw);
    var ref_sse: f64 = 0.0;
    for (0..r) |ri| {
        for (0..k) |c| {
            const d = @as(f64, w[ri * k + c]) - @as(f64, @floatCast(dq_full_raw[ri * k + c]));
            ref_sse += d * d;
        }
    }
    try std.testing.expectApproxEqRel(ref_sse, res.fisher_distortion.?, 1e-4);

    // 4. loadDequantizedHi4 with version="hi4-v1" matches dequantizeHi4V1 bit-for-bit,
    //    legacy "quantization_config": null / "hi4-v0" map to v0, "hi4-v2" is accepted,
    //    and unknown versions fail closed.
    try std.testing.expect(!(try parseIsHi4V1FromConfig(alloc, "{\"quantization_config\":null}")));
    try std.testing.expect(!(try parseIsHi4V1FromConfig(alloc, "{\"quantization_config\":{\"version\":\"hi4-v0\"}}")));
    try std.testing.expectEqual(Hi4Version.v2, (try parseHi4ConfigParams(alloc, "{\"quantization_config\":{\"version\":\"hi4-v2\"}}")).version);
    try std.testing.expectError(error.UnsupportedHi4Version, parseHi4ConfigParams(alloc, "{\"quantization_config\":{\"version\":\"hi4-v99\"}}"));
    var field_set = try toTensorsHi4(alloc, &res.tensor, "layer");
    defer field_set.deinit();
    const cfg_v1 = "{\"quantization_config\":{\"version\":\"hi4-v1\",\"rotation\":\"had\"}}";
    var loaded = try loadDequantizedHi4(alloc, cfg_v1, field_set.fields);
    defer loaded.deinit();
    const got = (try loaded.getF32("layer.weight")) orelse return error.MissingLoadedWeight;
    const expected = try dequantizeHi4V1(alloc, &res.tensor, 0, kir.SEED_COL);
    defer alloc.free(expected);
    try std.testing.expectEqualSlices(f32, expected, got);

    // 5. pre_h_in rejects non-default col_off / col_seed and stripped escape columns (k_out > 0).
    var pre_h = try v7q.factorInBlocksWithDeadCols(alloc, hb, @intCast(k), HI4_ROT, 1.0, null, 0.0);
    defer pre_h.deinit(alloc);
    try std.testing.expectError(error.UnsupportedHi4RotationOffset, quantizeMatrixHi4V1(alloc, wv, .{
        .pre_h_in = &pre_h,
        .col_off = 128,
    }));
    try std.testing.expectError(error.PreFactoredHessianIncompatibleWithOutlierStrip, quantizeMatrixHi4V1(alloc, wv, .{
        .pre_h_in = &pre_h,
        .k_out = 4,
    }));

    // 6. Dense H_rot masks escaped raw columns (matching raw-masked rotation) and ignores stale pre_u_hinv.
    const h_raw = try alloc.alloc(f64, k * k);
    defer alloc.free(h_raw);
    const h_raw_masked = try alloc.alloc(f64, k * k);
    defer alloc.free(h_raw_masked);
    for (0..k) |i| {
        for (0..k) |j| {
            const fi: f64 = @floatFromInt(i);
            const fj: f64 = @floatFromInt(j);
            const v: f64 = (if (i == j) @as(f64, 2.0) else @as(f64, 0.0)) +
                0.05 * (@cos(fi) * @cos(fj) + @sin(fi) * @sin(fj));
            h_raw[i * k + j] = v;
            h_raw_masked[i * k + j] = v;
        }
    }
    const esc_test = [_]u16{ 5, 19 };
    for (esc_test) |ec| {
        @memset(h_raw_masked[@as(usize, ec) * k ..][0..k], 0.0);
        for (0..k) |i| h_raw_masked[i * k + ec] = 0.0;
    }
    const h_rot_full = try alloc.alloc(f64, k * k);
    defer alloc.free(h_rot_full);
    const h_rot_masked_ref = try alloc.alloc(f64, k * k);
    defer alloc.free(h_rot_masked_ref);
    const tmp_row = try alloc.alloc(f32, k);
    defer alloc.free(tmp_row);
    // Rotate rows then columns: R * H * R^T (R is orthogonal, rows transformed by rot1dSeed).
    for (0..2) |which| {
        const src_h = if (which == 0) h_raw else h_raw_masked;
        const dst_h = if (which == 0) h_rot_full else h_rot_masked_ref;
        for (0..k) |i| {
            for (0..k) |j| tmp_row[j] = @floatCast(src_h[i * k + j]);
            try kir.rot1dSeed(tmp_row, 0, kir.SEED_COL);
            for (0..k) |j| dst_h[i * k + j] = tmp_row[j];
        }
        for (0..k) |j| {
            for (0..k) |i| tmp_row[i] = @floatCast(dst_h[i * k + j]);
            try kir.rot1dSeed(tmp_row, 0, kir.SEED_COL);
            for (0..k) |i| dst_h[i * k + j] = tmp_row[i];
        }
    }
    const h_rot_unmasked = try alloc.dupe(f64, h_rot_full);
    defer alloc.free(h_rot_unmasked);
    try projectOutRawColsRotatedHessian(alloc, h_rot_full, k, &esc_test);
    for (h_rot_full, h_rot_masked_ref) |got_h, exp_h| {
        try std.testing.expectApproxEqAbs(exp_h, got_h, 1e-4);
    }
    const stale_u = try prepareHessianInvV6(alloc, try F64View.init(h_rot_unmasked, k, k), HI4_V1_DEFAULT_DENSE_DAMP);
    defer alloc.free(stale_u);
    var res_dense_masked = try quantizeMatrixHi4V1(alloc, wv, .{
        .k_out = 4,
        .x_max_kurt = 10.0,
        .h_rot = .{ .f64 = try F64View.init(h_rot_unmasked, k, k) },
        .pre_u_hinv = stale_u,
    });
    defer res_dense_masked.deinit(alloc);
    var res_dense_fresh = try quantizeMatrixHi4V1(alloc, wv, .{
        .k_out = 4,
        .x_max_kurt = 10.0,
        .h_rot = .{ .f64 = try F64View.init(h_rot_unmasked, k, k) },
    });
    defer res_dense_fresh.deinit(alloc);
    // 7. Non-multiple-of-16 rows falls back to .row_major when tile packing is skipped.
    var res_rm = try quantizeMatrixHi4V1(alloc, try F32View.init(w[0 .. 10 * k], 10, k), .{
        .tile_order = .input_major,
    });
    defer res_rm.deinit(alloc);
    try std.testing.expectEqual(@TypeOf(res_rm.tile_order).row_major, res_rm.tile_order);
    try std.testing.expectEqual(@as(usize, 0), res_rm.packed_input_major.len);
    try std.testing.expect(res_dense_masked.used_dense_h);
    try std.testing.expectEqualSlices(u32, res_dense_fresh.tensor.weight, res_dense_masked.tensor.weight);
    try std.testing.expectEqualSlices(u8, res_dense_fresh.tensor.group_scale, res_dense_masked.tensor.group_scale);
}

fn projectOutRawColsRotatedHessian(
    allocator: std.mem.Allocator,
    h_rot: []f64,
    k: usize,
    esc_cols: []const u16,
) !void {
    return projectOutRawColsRotatedHessianBlock(allocator, h_rot, k, HI4_ROT, esc_cols);
}

fn projectOutRawColsRotatedHessianBlock(
    allocator: std.mem.Allocator,
    h_rot: []f64,
    k: usize,
    had_block: usize,
    esc_cols: []const u16,
) !void {
    if (esc_cols.len == 0) return;
    if (!hadBlockSupported(had_block)) return error.InvalidHi4HadBlock;
    const inv_sqrt_b: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(had_block)));
    const v = try allocator.alloc(f64, k);
    defer allocator.free(v);
    var u: [HI4_ROT]f64 = undefined;

    for (esc_cols) |c_u16| {
        const c: usize = c_u16;
        const bi = c / had_block;
        const lc = c % had_block;
        const b0 = bi * had_block;
        for (0..had_block) |j| {
            u[j] = if ((@popCount(lc & j) & 1) == 0) inv_sqrt_b else -inv_sqrt_b;
        }
        var u_dot_v: f64 = 0.0;
        for (0..k) |i| {
            var acc: f64 = 0.0;
            const row_off = i * k + b0;
            for (0..had_block) |j| acc += h_rot[row_off + j] * u[j];
            v[i] = acc;
        }
        for (0..had_block) |j| u_dot_v += u[j] * v[b0 + j];
        for (0..had_block) |r_loc| {
            const i = b0 + r_loc;
            const ui = u[r_loc];
            const row = h_rot[i * k ..][0..k];
            for (0..k) |col| row[col] -= ui * v[col];
        }
        for (0..k) |i| {
            const vi = v[i];
            const row = h_rot[i * k + b0 ..][0..had_block];
            for (0..had_block) |j| row[j] -= vi * u[j];
        }
        for (0..had_block) |r_loc| {
            const i = b0 + r_loc;
            const coeff = u_dot_v * u[r_loc];
            const row = h_rot[i * k + b0 ..][0..had_block];
            for (0..had_block) |j| row[j] += coeff * u[j];
        }
    }
}

// ---------------------------------------------------------------------------
// HI4 v2 (Phase 2) — Tier-A encoder stack
//
// References (see docs/specs/hi4.md §8):
// - A1 midrise16 x sym15 + 0.5*sum_a epilogue: docs/specs/hi4.md §2.1
// - A2 zp=0 default + zp*sum_w opt-in: SAW-INT4 (arXiv:2604.19157)
// - A3 Qronos / GPTAQ asymmetric A4-aware LDLQ:
//      Qronos (ICLR 2026, arXiv:2505.11695), GPTAQ (ICML 2025, arXiv:2504.02692)
// - A4 MoE router/lm_head preservation & cold-expert coverage guard:
//      FEED (arXiv:2612.29854), MoEQuant (ICML 2025, arXiv:2505.03804),
//      VSRAQ (arXiv:2606.05688)
// - A6 SignRot + block-aligned FWHT {32, 64, 128}:
//      SignRot (arXiv:2611.16502), Block Rotation (ICML 2026, arXiv:2511.04214)
// - A7/A8 Bounded Hessian coordinate descent + rounding-offset / E4M3 s2 polish:
//      CDQuant (NeurIPS 2024 WS, arXiv:2406.17542), AutoRound (arXiv:2309.05516)
// - A11 APEX4 mixed g in {32, 128} & FC2 protection:
//      APEX4 (arXiv:2606.08761)
// ---------------------------------------------------------------------------

pub const HI4_V2_MAX_CD_PASSES: u8 = 8;

/// MoE router / `lm_head` / embedding / norm preservation predicate for `hi4-v2`.
/// Reuses `matchHardExcludeV6Core` directly and adds `lm_head`, embeddings, and
/// MoE gating names so routers and output heads remain BF16/FP16 (`FEED` /
/// `MoEQuant` / `VSRAQ`).
pub fn shouldPreserveFpHi4V2(tensor_name: []const u8) bool {
    if (matchHardExcludeV6Core(tensor_name)) return true;
    const extra_excludes = [_][]const u8{
        "lm_head",
        "embed_tokens",
        "word_embeddings",
        "block_sparse_moe.gate",
        "moe.gate",
    };
    for (extra_excludes) |needle| {
        if (std.mem.indexOf(u8, tensor_name, needle) != null) return true;
    }
    if (std.mem.eql(u8, tensor_name, "wte") or std.mem.startsWith(u8, tensor_name, "wte.")) return true;
    if (std.mem.endsWith(u8, tensor_name, ".gate") or std.mem.endsWith(u8, tensor_name, ".gate.weight")) {
        if (std.mem.indexOf(u8, tensor_name, "gate_proj") == null and
            std.mem.indexOf(u8, tensor_name, "experts.") == null)
        {
            return true;
        }
    }
    return false;
}

/// Identifies `down_proj` / `FC2` / `w2` layers for targeted `K_out = 16`,
/// `g = 32`, and optional asymmetric `zp` opt-in (`docs/specs/hi4.md` §3.11).
pub fn isDownProjHi4V2(tensor_name: []const u8) bool {
    return std.mem.indexOf(u8, tensor_name, "down_proj") != null or
        std.mem.indexOf(u8, tensor_name, ".fc2") != null or
        std.mem.indexOf(u8, tensor_name, ".w2") != null;
}

pub fn recommendedKOutForLayer(tensor_name: []const u8) u16 {
    return if (isDownProjHi4V2(tensor_name)) 16 else HI4_V1_DEFAULT_K_OUT;
}

pub const ColdExpertCoverageReport = struct {
    n_experts: usize,
    min_tokens_per_expert: u64,
    min_observed_tokens: u64,
    n_cold_experts: usize,
    coverage_ok: bool,
};

/// Inspects per-expert calibration token counts and counts cold experts below
/// `min_tokens_per_expert` (`FEED`, `arXiv:2612.29854`; `MoEQuant`, `arXiv:2505.03804`).
pub fn checkColdExpertCoverage(
    expert_token_counts: []const u64,
    min_tokens_per_expert: u64,
) ColdExpertCoverageReport {
    if (expert_token_counts.len == 0) {
        return .{
            .n_experts = 0,
            .min_tokens_per_expert = min_tokens_per_expert,
            .min_observed_tokens = 0,
            .n_cold_experts = 0,
            .coverage_ok = false,
        };
    }
    var min_obs: u64 = std.math.maxInt(u64);
    var n_cold: usize = 0;
    for (expert_token_counts) |cnt| {
        if (cnt < min_obs) min_obs = cnt;
        if (cnt < min_tokens_per_expert) n_cold += 1;
    }
    return .{
        .n_experts = expert_token_counts.len,
        .min_tokens_per_expert = min_tokens_per_expert,
        .min_observed_tokens = min_obs,
        .n_cold_experts = n_cold,
        .coverage_ok = (n_cold == 0),
    };
}

/// Fail-closed cold-expert coverage guard for MoE `hi4-v2` quantization.
pub fn validateColdExpertCoverage(
    expert_token_counts: []const u64,
    min_tokens_per_expert: u64,
) !ColdExpertCoverageReport {
    if (expert_token_counts.len == 0) return error.MissingExpertCoverageCounts;
    const rep = checkColdExpertCoverage(expert_token_counts, min_tokens_per_expert);
    if (!rep.coverage_ok) return error.ColdExpertUnderCovered;
    return rep;
}

/// Bounded cyclic coordinate descent polish (`CDQuant`, NeurIPS 2024 WS,
/// `arXiv:2406.17542`) interleaved with closed-form `E4M3` `s2` refinement.
/// Deterministic, capped at `HI4_V2_MAX_CD_PASSES`, early-exits when a pass
/// makes zero flips and zero scale improvement.
pub fn cdRefineGroupHessianE4M3(
    allocator: std.mem.Allocator,
    blk: []const f64,
    hgg: ?[]const f64,
    diag_w: ?[]const f64,
    init_s: f32,
    qmin: i32,
    qmax: i32,
    midrise16: bool,
    max_passes: u8,
    out_q: []i8,
) !f32 {
    const n = blk.len;
    if (n == 0 or n > HI4_MAX_GROUP_V2) return error.UnsupportedHi4Group;
    if (out_q.len != n) return error.InvalidOutputShape;
    const passes: u8 = @min(max_passes, HI4_V2_MAX_CD_PASSES);
    var cur_s: f32 = e4m3RoundF32(if (init_s < MIN_SCALE_F32) MIN_SCALE_F32 else init_s);
    if (passes == 0) return cur_s;

    const q_off: f64 = if (midrise16) 0.5 else 0.0;
    const r_vec = try allocator.alloc(f64, n);
    defer allocator.free(r_vec);
    const hr_vec = try allocator.alloc(f64, n);
    defer allocator.free(hr_vec);
    const cand_q = try allocator.alloc(i8, n);
    defer allocator.free(cand_q);

    const evalQuad = struct {
        fn run(h_opt: ?[]const f64, dw_opt: ?[]const f64, r: []const f64) f64 {
            var total: f64 = 0.0;
            if (h_opt) |h| {
                const gn = r.len;
                for (0..gn) |i| {
                    var inner: f64 = 0.0;
                    const row = h[i * gn ..][0..gn];
                    for (0..gn) |j| inner += row[j] * r[j];
                    total += r[i] * inner;
                }
            } else if (dw_opt) |dw| {
                for (0..r.len) |i| total += @max(0.0, dw[i]) * r[i] * r[i];
            } else {
                for (0..r.len) |i| total += r[i] * r[i];
            }
            return total;
        }
    }.run;

    var pass: u8 = 0;
    while (pass < passes) : (pass += 1) {
        const s_f64: f64 = @floatCast(cur_s);
        if (!(s_f64 > 0.0) or !std.math.isFinite(s_f64)) break;
        for (0..n) |i| {
            r_vec[i] = blk[i] - (@as(f64, @floatFromInt(out_q[i])) + q_off) * s_f64;
        }
        var flips: usize = 0;
        if (hgg) |h| {
            for (0..n) |i| {
                var inner: f64 = 0.0;
                const row = h[i * n ..][0..n];
                for (0..n) |j| inner += row[j] * r_vec[j];
                hr_vec[i] = inner;
            }
            for (0..n) |j| {
                const hjj = @max(0.0, h[j * n + j]);
                if (!(hjj > 0.0)) continue;
                var best_dq: i32 = 0;
                var best_dl: f64 = -1e-12;
                const cur_qj: i32 = out_q[j];
                for ([_]i32{ -1, 1 }) |dq| {
                    const next_q = cur_qj + dq;
                    if (next_q < qmin or next_q > qmax) continue;
                    const step = s_f64 * @as(f64, @floatFromInt(dq));
                    const dl = -2.0 * step * hr_vec[j] + step * step * hjj;
                    if (dl < best_dl) {
                        best_dl = dl;
                        best_dq = dq;
                    }
                }
                if (best_dq != 0) {
                    out_q[j] = @intCast(cur_qj + best_dq);
                    const step = s_f64 * @as(f64, @floatFromInt(best_dq));
                    r_vec[j] -= step;
                    for (0..n) |i| hr_vec[i] -= step * h[i * n + j];
                    flips += 1;
                }
            }
        } else {
            for (0..n) |j| {
                const wj = if (diag_w) |dw| @max(0.0, dw[j]) else 1.0;
                if (!(wj > 0.0)) continue;
                const cur_qj: i32 = out_q[j];
                var best_dq: i32 = 0;
                var best_cost = wj * r_vec[j] * r_vec[j];
                for ([_]i32{ -1, 1 }) |dq| {
                    const next_q = cur_qj + dq;
                    if (next_q < qmin or next_q > qmax) continue;
                    const nr = r_vec[j] - s_f64 * @as(f64, @floatFromInt(dq));
                    const nc = wj * nr * nr;
                    if (nc + 1e-12 < best_cost) {
                        best_cost = nc;
                        best_dq = dq;
                    }
                }
                if (best_dq != 0) {
                    out_q[j] = @intCast(cur_qj + best_dq);
                    r_vec[j] -= s_f64 * @as(f64, @floatFromInt(best_dq));
                    flips += 1;
                }
            }
        }

        const prev_cost = evalQuad(hgg, diag_w, r_vec);
        @memcpy(cand_q, out_q);
        const cand_s = refineGroupScaleHessianE4M3Mode(blk, diag_w, cur_s, qmin, qmax, 1, midrise16, cand_q);
        var scale_improved = false;
        if (cand_s != cur_s) {
            const cs_f64: f64 = @floatCast(cand_s);
            for (0..n) |i| r_vec[i] = blk[i] - (@as(f64, @floatFromInt(cand_q[i])) + q_off) * cs_f64;
            const cand_cost = evalQuad(hgg, diag_w, r_vec);
            if (cand_cost + 1e-12 < prev_cost) {
                cur_s = cand_s;
                @memcpy(out_q, cand_q);
                scale_improved = true;
            }
        }
        if (flips == 0 and !scale_improved) break;
    }
    return cur_s;
}

/// Applies `Qronos` / `GPTAQ` asymmetric A4-error-aware compensation
/// (`ICLR 2026`, `arXiv:2505.11695`; `ICML 2025`, `arXiv:2504.02692`) using
/// the upper Cholesky factor `U` of `(H_q + damp*I)^-1`:
/// `work += gamma * (W_orig * G) * (U^T U)` where `G = (X_fp - X_q)^T X_q / M`.
fn applyQronosAsymCompensationDense(
    allocator: std.mem.Allocator,
    work: []f64,
    w_orig: []const f64,
    x_fp: []const f32,
    x_q: []const f32,
    u_hinv: []const f64,
    r: usize,
    k: usize,
    m: usize,
    gamma: f64,
) !void {
    if (gamma == 0.0 or m == 0) return;
    const inv_m: f64 = 1.0 / @as(f64, @floatFromInt(m));
    const g_mat = try allocator.alloc(f64, try mulSize(k, k));
    defer allocator.free(g_mat);
    @memset(g_mat, 0.0);
    for (0..m) |t| {
        const xf = x_fp[t * k ..][0..k];
        const xq = x_q[t * k ..][0..k];
        for (0..k) |i| {
            const dx_i: f64 = @as(f64, xf[i]) - @as(f64, xq[i]);
            if (dx_i == 0.0) continue;
            const grow = g_mat[i * k ..][0..k];
            for (0..k) |j| grow[j] += dx_i * @as(f64, xq[j]);
        }
    }
    for (g_mat) |*v| v.* *= inv_m;

    const c_vec = try allocator.alloc(f64, k);
    defer allocator.free(c_vec);
    const z_vec = try allocator.alloc(f64, k);
    defer allocator.free(z_vec);
    const d_vec = try allocator.alloc(f64, k);
    defer allocator.free(d_vec);

    for (0..r) |ri| {
        const wr = w_orig[ri * k ..][0..k];
        const wdst = work[ri * k ..][0..k];
        for (0..k) |j| {
            var s: f64 = 0.0;
            for (0..k) |i| s += wr[i] * g_mat[i * k + j];
            c_vec[j] = s;
        }
        for (0..k) |p| {
            var s: f64 = 0.0;
            const urow = u_hinv[p * k ..][0..k];
            for (p..k) |j| s += urow[j] * c_vec[j];
            z_vec[p] = s;
        }
        @memset(d_vec, 0.0);
        for (0..k) |p| {
            const zp = z_vec[p];
            const urow = u_hinv[p * k ..][0..k];
            for (p..k) |j| d_vec[j] += urow[j] * zp;
        }
        for (0..k) |j| wdst[j] += gamma * d_vec[j];
    }
}

/// Rotates each `had_block x had_block` input-basis Hessian block into the
/// encoder's rotated basis: `H_rot_b = R_b * H_b * R_b^T` where
/// `R_b(x) = FWHT_{had_block}(rot_signs_b * x)`.
/// Reuses `hi4_act_qad.fwhtBlockF64Inplace` directly for `had_block in {32, 64, 128}`.
pub fn rotateHessianBlocksWithSigns(
    allocator: std.mem.Allocator,
    h_in_blocks: []const f64,
    k: usize,
    had_block: usize,
    rot_signs: []const i8,
) ![]f64 {
    if (!hadBlockSupported(had_block)) return error.InvalidHi4HadBlock;
    if (k == 0 or k % had_block != 0 or rot_signs.len != k) return error.InvalidHi4Shape;
    const n_blk = k / had_block;
    const bb = try mulSize(had_block, had_block);
    if (h_in_blocks.len != try mulSize(n_blk, bb)) return error.InvalidHessianShape;

    const out = try allocator.alloc(f64, h_in_blocks.len);
    errdefer allocator.free(out);
    var col_buf: [HI4_ROT]f64 = undefined;

    for (0..n_blk) |bi| {
        const b0 = bi * had_block;
        const off = bi * bb;
        const dst = out[off..][0..bb];
        @memcpy(dst, h_in_blocks[off..][0..bb]);

        // Step 1: dst = H_b * R_b^T (apply signs + FWHT to each row).
        for (0..had_block) |i| {
            const row = dst[i * had_block ..][0..had_block];
            for (0..had_block) |j| {
                const s: f64 = if (rot_signs[b0 + j] < 0) -1.0 else 1.0;
                row[j] *= s;
            }
            try hi4_act_qad.fwhtBlockF64Inplace(row);
        }

        // Step 2: dst = R_b * (H_b * R_b^T) (apply signs + FWHT to each column).
        for (0..had_block) |j| {
            for (0..had_block) |i| {
                const s: f64 = if (rot_signs[b0 + i] < 0) -1.0 else 1.0;
                col_buf[i] = dst[i * had_block + j] * s;
            }
            try hi4_act_qad.fwhtBlockF64Inplace(col_buf[0..had_block]);
            for (0..had_block) |i| dst[i * had_block + j] = col_buf[i];
        }

        // Enforce exact numerical symmetry.
        for (0..had_block) |i| {
            for (i + 1..had_block) |j| {
                const avg = 0.5 * (dst[i * had_block + j] + dst[j * had_block + i]);
                dst[i * had_block + j] = avg;
                dst[j * had_block + i] = avg;
            }
        }
    }
    return out;
}

/// Factors block-diagonal input Hessians using caller-selected `rot_signs`
/// (e.g. `SignRot`, `arXiv:2611.16502`) and `had_block in {32, 64, 128}`.
/// Mirrors `hi2_v7.factorInBlocksWithDeadCols` damping and dead-neuron
/// nullspace harvesting while reusing `rotateHessianBlocksWithSigns`.
fn factorInBlocksWithSigns(
    allocator: std.mem.Allocator,
    h_in_blocks: []const f64,
    k: usize,
    had_block: usize,
    damp: f64,
    rot_signs: []const i8,
    act_rms: ?[]const f64,
    dead_neuron_rms_thresh: f64,
) !v7q.PreFactoredInHessian {
    if (!hadBlockSupported(had_block)) return error.InvalidHi4HadBlock;
    if (k == 0 or k % had_block != 0 or rot_signs.len != k) return error.InvalidHi4Shape;
    const n_blk = k / had_block;
    const bb = try mulSize(had_block, had_block);
    if (h_in_blocks.len != try mulSize(n_blk, bb)) return error.InvalidHessianShape;

    var dead_cols: ?[]bool = null;
    defer if (dead_cols) |dc| allocator.free(dc);
    var n_dead_cols: usize = 0;
    const use_dead = (dead_neuron_rms_thresh > 0.0 and act_rms != null);
    if (use_dead) {
        const arms = act_rms.?;
        if (arms.len != k) return error.InvalidHi4Shape;
        const dc = try allocator.alloc(bool, k);
        dead_cols = dc;
        n_dead_cols = hi2_hess.detectDeadNeurons(arms, dead_neuron_rms_thresh, dc);
    }

    var global_diag_sum: f64 = 0.0;
    var live_diag_sum: f64 = 0.0;
    var live_count: usize = 0;
    for (0..n_blk) |bi| {
        const b0 = bi * had_block;
        const src_b = h_in_blocks[bi * bb ..][0..bb];
        for (0..had_block) |i| {
            const d_ii = src_b[i * had_block + i];
            global_diag_sum += d_ii;
            if (dead_cols == null or !dead_cols.?[b0 + i]) {
                live_diag_sum += d_ii;
                live_count += 1;
            }
        }
    }
    const global_mean_d = @max(global_diag_sum / @as(f64, @floatFromInt(k)), 1e-12);
    const global_mean_live_d = if (live_count > 0) @max(live_diag_sum / @as(f64, @floatFromInt(live_count)), 1e-12) else 1e-12;

    const ldls = try allocator.alloc(hi2_hess.LdlFactor, n_blk);
    var built: usize = 0;
    errdefer {
        for (ldls[0..built]) |*lf| lf.deinit(allocator);
        allocator.free(ldls);
    }
    const diag_w = try allocator.alloc(f64, k);
    errdefer allocator.free(diag_w);
    const hs_b = try allocator.alloc(f64, bb);
    defer allocator.free(hs_b);
    const hs_damped = try allocator.alloc(f64, bb);
    defer allocator.free(hs_damped);

    while (built < n_blk) : (built += 1) {
        const b0 = built * had_block;
        var blk_dead: usize = 0;
        if (dead_cols) |dc| {
            for (dc[b0..][0..had_block]) |is_dead| {
                if (is_dead) blk_dead += 1;
            }
        }
        ldls[built] = if (blk_dead == had_block) zero_blk: {
            const l = try allocator.alloc(f64, bb);
            errdefer allocator.free(l);
            const d = try allocator.alloc(f64, had_block);
            @memset(l, 0.0);
            @memset(d, 0.0);
            break :zero_blk .{ .k = had_block, .l = l, .d = d };
        } else live_blk: {
            @memcpy(hs_b, h_in_blocks[built * bb ..][0..bb]);
            if (blk_dead > 0) {
                const dead_b = dead_cols.?[b0..][0..had_block];
                _ = hi2_hess.harvestDeadNeuronNullspace(hs_b, had_block, dead_b);
                var attempt: u32 = 0;
                while (attempt < 6) : (attempt += 1) {
                    @memcpy(hs_damped, hs_b);
                    const d_add = damp * global_mean_live_d * std.math.pow(f64, 10, @floatFromInt(attempt));
                    for (0..had_block) |i| {
                        if (!dead_b[i]) hs_damped[i * had_block + i] += d_add;
                    }
                    const hr = try rotateHessianBlocksWithSigns(allocator, hs_damped, had_block, had_block, rot_signs[b0..][0..had_block]);
                    defer allocator.free(hr);
                    if (hi2_hess.blockLdlFactorPsd(allocator, hr, had_block, 1e-11)) |lf| {
                        break :live_blk lf;
                    } else |err| switch (err) {
                        error.HessianNotFactorisable => continue,
                        else => return err,
                    }
                }
                return error.HessianNotFactorisable;
            }
            if (n_dead_cols > 0) {
                const d_add = damp * global_mean_live_d;
                for (0..had_block) |i| hs_b[i * had_block + i] += d_add;
                const hr_d = try rotateHessianBlocksWithSigns(allocator, hs_b, had_block, had_block, rot_signs[b0..][0..had_block]);
                defer allocator.free(hr_d);
                break :live_blk try hi2_hess.blockLdlFactorPsd(allocator, hr_d, had_block, 1e-11);
            }
            const hr_b = try rotateHessianBlocksWithSigns(allocator, hs_b, had_block, had_block, rot_signs[b0..][0..had_block]);
            defer allocator.free(hr_b);
            break :live_blk try hi2_hess.blockLdlFactorAbs(allocator, hr_b, had_block, damp * global_mean_d);
        };
        @memcpy(diag_w[b0..][0..had_block], ldls[built].d);
    }

    return .{
        .cols = @intCast(k),
        .rot_in = @intCast(had_block),
        .ldls = ldls,
        .diag_w = diag_w,
        .n_dead_cols = n_dead_cols,
        .dead_cols_enabled = use_dead,
    };
}

/// Block-diagonal `Qronos` / `GPTAQ` asymmetric A4-error-aware compensation
/// used when `x_max_kurt >= kurt_gate` (`h_in_blocks` path).
/// Expects `h_rot_blocks` already rotated with the encoder's `rot_signs` and
/// `had_block` (via `rotateHessianBlocksWithSigns`).
fn applyQronosAsymCompensationBlock(
    allocator: std.mem.Allocator,
    work: []f64,
    w_orig: []const f64,
    x_fp: []const f32,
    x_q: []const f32,
    h_rot_blocks: []const f64,
    damp: f64,
    r: usize,
    k: usize,
    m: usize,
    had_block: usize,
    gamma: f64,
) !void {
    if (gamma == 0.0 or m == 0) return;
    const n_blk = k / had_block;
    const bb = had_block * had_block;
    const xf_b = try allocator.alloc(f32, try mulSize(m, had_block));
    defer allocator.free(xf_b);
    const xq_b = try allocator.alloc(f32, try mulSize(m, had_block));
    defer allocator.free(xq_b);
    const w_b = try allocator.alloc(f64, try mulSize(r, had_block));
    defer allocator.free(w_b);
    const wk_b = try allocator.alloc(f64, try mulSize(r, had_block));
    defer allocator.free(wk_b);

    for (0..n_blk) |bi| {
        const b0 = bi * had_block;
        for (0..m) |t| {
            @memcpy(xf_b[t * had_block ..][0..had_block], x_fp[t * k + b0 ..][0..had_block]);
            @memcpy(xq_b[t * had_block ..][0..had_block], x_q[t * k + b0 ..][0..had_block]);
        }
        for (0..r) |ri| {
            @memcpy(w_b[ri * had_block ..][0..had_block], w_orig[ri * k + b0 ..][0..had_block]);
            @memcpy(wk_b[ri * had_block ..][0..had_block], work[ri * k + b0 ..][0..had_block]);
        }
        const u_b = try prepareHessianInvV6(
            allocator,
            try F64View.init(h_rot_blocks[bi * bb ..][0..bb], had_block, had_block),
            damp,
        );
        defer allocator.free(u_b);
        try applyQronosAsymCompensationDense(allocator, wk_b, w_b, xf_b, xq_b, u_b, r, had_block, m, gamma);
        for (0..r) |ri| {
            @memcpy(work[ri * k + b0 ..][0..had_block], wk_b[ri * had_block ..][0..had_block]);
        }
    }
}

pub const Hi4V2Options = struct {
    /// Group size in `{32, 128}` (`APEX4`, `arXiv:2606.08761`).
    group: usize = HI4_GROUP,
    /// Block-aligned FWHT width in `{32, 64, 128}` (ICML 2026, `arXiv:2511.04214`).
    had_block: usize = HI4_ROT,
    /// Tier-1 pre-FWHT outlier-channel strip (`0, 4, 8, 16`).
    k_out: u16 = HI4_V1_DEFAULT_K_OUT,
    /// Enable `midrise16` (`q + 0.5`) weight encoding paired with `sym15` activations.
    midrise16: bool = true,
    /// Symmetric `zp = 0` default (`SAW-INT4`, `arXiv:2604.19157`); set `true`
    /// only for explicit `down_proj` / `FC2` asymmetric opt-in.
    use_asym_zp: bool = false,
    damp: f64 = v7q.DEFAULT_DAMP,
    dense_damp: f64 = HI4_V1_DEFAULT_DENSE_DAMP,
    kurt_gate: f64 = HI4_V1_KURT_GATE,
    x_max_kurt: ?f64 = null,
    scale_iters: u8 = 1,
    /// Bounded cyclic coordinate descent polish passes (`CDQuant`, `arXiv:2406.17542`).
    cd_passes: u8 = 2,
    lwc: bool = true,
    qad: bool = true,
    /// Unsupported in `hi4-v2` (blind `alpha=0.25` SmoothQuant regressed -2.20 dB).
    auto_smooth: bool = false,
    dead_neuron_rms_thresh: f64 = 1e-4,
    col_seed: u32 = kir.SEED_COL,
    col_off: u32 = 0,
    tile_order: TileOrder = .input_major,
    align_16b: bool = false,
    h_rot: ?DenseMatrix = null,
    pre_u_hinv: ?[]const f64 = null,
    h_in_blocks: ?[]const f64 = null,
    pre_h_in: ?*const v7q.PreFactoredInHessian = null,
    act_rms: ?[]const f64 = null,
    /// Optional rotated calibration activations for `Qronos` / `GPTAQ` A4-aware LDLQ.
    qronos_x_fp: ?[]const f32 = null,
    qronos_x_q: ?[]const f32 = null,
    qronos_gamma: f64 = 1.0,
    /// Optional raw calibration activations `[M, K]` for `SignRot` (`arXiv:2611.16502`).
    signrot_calib_x: ?[]const f32 = null,
};

pub const Hi4V2Result = struct {
    tensor: Hi4Tensor,
    version: []const u8 = HI4_V2_VERSION,
    had_block: usize = HI4_ROT,
    group: usize = HI4_GROUP,
    midrise16: bool = true,
    use_asym_zp: bool = false,
    tile_order: TileOrder = .input_major,
    packed_input_major: []u32 = &.{},
    tile_row_words: usize = 0,
    n_dead_cols: usize = 0,
    used_dense_h: bool = false,
    used_qronos_a4: bool = false,
    /// Mandatory real-text joint `(s2, sa, zp)` QAD gate flag (`hi4.md` §3.12).
    requires_joint_qad: bool = true,

    pub fn deinit(self: *Hi4V2Result, allocator: std.mem.Allocator) void {
        self.tensor.deinit(allocator);
        if (self.packed_input_major.len != 0) allocator.free(self.packed_input_major);
        self.* = undefined;
    }
};

fn isValidKOutV2(k_out: u16) bool {
    return k_out == 0 or k_out == 4 or k_out == 8 or k_out == 16;
}

/// HI4 v2 Tier-A encoder combining:
/// - `A1` `midrise16` (`q + 0.5`) weight encoding (`+0.704 dB`, `+0.000 bpw`)
/// - `A2` `zp = 0` default (`SAW-INT4`) + explicit asymmetric opt-in
/// - `A3` `Qronos` / `GPTAQ` asymmetric A4-aware LDLQ when `(qronos_x_fp, qronos_x_q)` given
/// - `A6` `SignRot` + block-aligned FWHT (`had_block in {32, 64, 128}`)
/// - `A7/A8` bounded Hessian `CDQuant` coordinate descent + `E4M3` `s2` polish
/// - `A11` `APEX4` mixed `g in {32, 128}`
/// - `A12` `requires_joint_qad = true` until verified real-text joint QAD runs
pub fn quantizeMatrixHi4V2(
    allocator: std.mem.Allocator,
    w: F32View,
    options: Hi4V2Options,
) !Hi4V2Result {
    if (!groupSupportedV2(options.group)) return error.InvalidHi4Group;
    if (!hadBlockSupported(options.had_block)) return error.InvalidHi4HadBlock;
    if (!isValidKOutV2(options.k_out)) return error.InvalidHi4Options;
    if (options.auto_smooth) return error.AutoSmoothUnsupported;
    if (options.h_in_blocks != null and options.pre_h_in != null) return error.InvalidHi4Options;
    if (options.col_off != 0 or options.col_seed != kir.SEED_COL) return error.UnsupportedHi4RotationOffset;
    if ((options.qronos_x_fp == null) != (options.qronos_x_q == null)) return error.InvalidHi4Options;

    const group = options.group;
    const had_block = options.had_block;
    const r = w.rows;
    const k = w.cols;
    if (r == 0 or k == 0 or k % HI4_ROT != 0 or k % had_block != 0 or k % group != 0) {
        return error.InvalidHi4Shape;
    }
    const ng = k / group;
    const n_in_blk = k / had_block;
    if (options.h_in_blocks) |hb| {
        if (hb.len != n_in_blk * had_block * had_block) return error.InvalidHessianShape;
    }
    if (options.pre_h_in) |ph| {
        if (ph.cols != k or ph.rot_in != had_block) return error.InvalidHessianShape;
    }
    if (options.act_rms) |ar| {
        if (ar.len != k) return error.InvalidHi4Shape;
    }
    if (options.qronos_x_fp) |xfp| {
        const xq = options.qronos_x_q.?;
        if (xfp.len == 0 or xfp.len != xq.len or xfp.len % k != 0) return error.InvalidActivationShape;
    }

    const w_main = try allocator.alloc(f32, try mulSize(r, k));
    defer allocator.free(w_main);
    for (0..r) |ri| @memcpy(w_main[ri * k ..][0..k], w.row(ri));

    var diag_h: []f64 = &.{};
    defer if (diag_h.len != 0) allocator.free(diag_h);
    if (options.k_out > 0 and options.h_in_blocks != null) {
        const hb = options.h_in_blocks.?;
        diag_h = try allocator.alloc(f64, k);
        for (0..n_in_blk) |bi| {
            const off = bi * had_block * had_block;
            for (0..had_block) |i| {
                diag_h[bi * had_block + i] = @max(0.0, hb[off + i * had_block + i]);
            }
        }
    }
    const sel_u16 = try v7q.selectOutlierChannels(
        allocator,
        w_main,
        @intCast(r),
        @intCast(k),
        options.k_out,
        if (diag_h.len != 0) diag_h else null,
    );
    defer allocator.free(sel_u16);
    const n_ec = sel_u16.len;

    const esc_cols_out: []i32 = if (n_ec > 0) try allocator.alloc(i32, n_ec) else &.{};
    errdefer if (esc_cols_out.len != 0) allocator.free(esc_cols_out);
    const esc_col_weight8_out: []i8 = if (n_ec > 0) try allocator.alloc(i8, try mulSize(r, n_ec)) else &.{};
    errdefer if (esc_col_weight8_out.len != 0) allocator.free(esc_col_weight8_out);
    const esc_col_scale_out: []f16 = if (n_ec > 0) try allocator.alloc(f16, n_ec) else &.{};
    errdefer if (esc_col_scale_out.len != 0) allocator.free(esc_col_scale_out);

    for (sel_u16, 0..) |c_u16, ei| {
        const c: usize = c_u16;
        esc_cols_out[ei] = @intCast(c);
        var amax: f32 = 0.0;
        for (0..r) |ri| amax = @max(amax, @abs(w_main[ri * k + c]));
        if (amax < MIN_CSCALE_CLAMP_F32) amax = MIN_CSCALE_CLAMP_F32;
        const cscale_h: f16 = @floatCast(amax / 127.0);
        esc_col_scale_out[ei] = cscale_h;
        const cscale_eff: f32 = @max(@as(f32, @floatCast(cscale_h)), MIN_SCALE_F32);
        for (0..r) |ri| {
            var qf = roundHalfEvenF32(w_main[ri * k + c] / cscale_eff);
            qf = std.math.clamp(qf, -127.0, 127.0);
            esc_col_weight8_out[ri * n_ec + ei] = @intFromFloat(qf);
            w_main[ri * k + c] = 0.0;
        }
    }

    const use_dense_h = options.h_rot != null and
        options.pre_h_in == null and
        (options.x_max_kurt == null or options.x_max_kurt.? < options.kurt_gate);
    if (!use_dense_h and options.pre_h_in != null and n_ec > 0) {
        return error.PreFactoredHessianIncompatibleWithOutlierStrip;
    }
    if (!use_dense_h and group > had_block and options.pre_h_in != null) {
        return error.UnsupportedGroupExceedsHadBlock;
    }
    if (!use_dense_h and options.pre_h_in != null and options.signrot_calib_x != null) {
        return error.PreFactoredHessianIncompatibleWithSignRot;
    }
    if (options.h_rot != null and options.signrot_calib_x != null) {
        return error.DenseHessianIncompatibleWithSignRot;
    }
    if (options.qronos_x_fp != null and !use_dense_h and options.h_in_blocks == null) {
        return error.QronosRequiresHessian;
    }

    const rot_signs: []i8 = if (options.signrot_calib_x) |cx| blk: {
        if (cx.len == 0 or cx.len % k != 0) return error.InvalidActivationShape;
        break :blk try hi4_act_qad.computeSignRotSigns(allocator, cx, cx.len / k, k, had_block, options.col_seed);
    } else blk: {
        const s = try allocator.alloc(i8, k);
        for (0..k) |c| {
            const idx = options.col_off +% @as(u32, @intCast(c));
            s[c] = if (kir.colSign(options.col_seed, idx) < 0.0) -1 else 1;
        }
        break :blk s;
    };
    errdefer allocator.free(rot_signs);

    const s1 = try allocator.alloc(f32, r);
    defer allocator.free(s1);
    const w_rot_f32 = try allocator.alloc(f32, try mulSize(r, k));
    defer allocator.free(w_rot_f32);
    for (0..r) |ri| {
        const src_row = w_main[ri * k ..][0..k];
        var scale = sampleStdF64(src_row);
        if (scale < MIN_ROW_SCALE) scale = MIN_ROW_SCALE;
        s1[ri] = scale;
        const dst = w_rot_f32[ri * k ..][0..k];
        for (src_row, 0..) |v, c| dst[c] = v / scale;
    }
    try hi4_act_qad.rotateActivationHadInPlace(w_rot_f32, r, k, had_block, rot_signs);

    const work = try allocator.alloc(f64, try mulSize(r, k));
    defer allocator.free(work);
    const w_orig = try allocator.alloc(f64, try mulSize(r, k));
    defer allocator.free(w_orig);
    for (w_rot_f32, 0..) |v, i| {
        work[i] = @floatCast(v);
        w_orig[i] = @floatCast(v);
    }

    var owned_pre: ?v7q.PreFactoredInHessian = null;
    defer if (owned_pre) |*op| op.deinit(allocator);
    var hb_work_outer: []f64 = &.{};
    defer if (hb_work_outer.len != 0) allocator.free(hb_work_outer);
    var hb_rot_owned: []f64 = &.{};
    defer if (hb_rot_owned.len != 0) allocator.free(hb_rot_owned);
    if (!use_dense_h) {
        if (options.h_in_blocks) |hb| {
            const use_dead = (options.act_rms != null and options.dead_neuron_rms_thresh > 0.0) or n_ec > 0;
            var arms_work: []f64 = &.{};
            defer if (arms_work.len != 0) allocator.free(arms_work);
            var hb_use: []const f64 = hb;
            var arms_use: ?[]const f64 = options.act_rms;
            var thresh_use: f64 = options.dead_neuron_rms_thresh;
            if (n_ec > 0) {
                hb_work_outer = try allocator.dupe(f64, hb);
                arms_work = try allocator.alloc(f64, k);
                if (options.act_rms) |ar| @memcpy(arms_work, ar) else @memset(arms_work, 1.0);
                for (sel_u16) |c_u16| {
                    const c: usize = c_u16;
                    const bi = c / had_block;
                    const lc = c % had_block;
                    const off = bi * had_block * had_block;
                    @memset(hb_work_outer[off + lc * had_block ..][0..had_block], 0.0);
                    for (0..had_block) |row_i| hb_work_outer[off + row_i * had_block + lc] = 0.0;
                    arms_work[c] = 0.0;
                }
                hb_use = hb_work_outer;
                arms_use = arms_work;
                if (!(thresh_use > 0.0)) thresh_use = 1e-4;
            }
            // Rotate masked input-basis blocks with the encoder's exact transform
            // (selected rot_signs + had_block) once, shared by Qronos block path
            // and g=128 block-diagonal scoring.
            hb_rot_owned = try rotateHessianBlocksWithSigns(allocator, hb_use, k, had_block, rot_signs);
            owned_pre = if (options.signrot_calib_x != null)
                try factorInBlocksWithSigns(
                    allocator,
                    hb_use,
                    k,
                    had_block,
                    options.damp,
                    rot_signs,
                    if (use_dead) arms_use else null,
                    if (use_dead) thresh_use else 0.0,
                )
            else
                try v7q.factorInBlocksWithDeadCols(
                    allocator,
                    hb_use,
                    @intCast(k),
                    @intCast(had_block),
                    options.damp,
                    if (use_dead) arms_use else null,
                    if (use_dead) thresh_use else 0.0,
                );
        }
    }
    const pre_h: ?*const v7q.PreFactoredInHessian = if (owned_pre) |*op| op else options.pre_h_in;

    const q = try allocator.alloc(i8, try mulSize(r, k));
    defer allocator.free(q);
    @memset(q, 0);
    const gs = try allocator.alloc(f32, try mulSize(r, ng));
    defer allocator.free(gs);
    @memset(gs, 0.0);

    const one_clip = [_]f64{8.0};
    const clips: []const f64 = if (options.lwc) HI4_CLIPS[0..] else one_clip[0..];
    var blk_row: [HI4_MAX_GROUP_V2]f64 = undefined;
    var qrow: [HI4_MAX_GROUP_V2]i8 = undefined;
    var used_qronos_a4 = false;

    const hgg_heap = try allocator.alloc(f64, try mulSize(group, group));
    defer allocator.free(hgg_heap);
    const diag_g = try allocator.alloc(f64, group);
    defer allocator.free(diag_g);

    if (use_dense_h) {
        const h64_dense = try denseToF64(allocator, options.h_rot.?, k);
        defer allocator.free(h64_dense);
        if (n_ec > 0) {
            try projectOutRawColsRotatedHessianBlock(allocator, h64_dense, k, had_block, sel_u16);
        }
        const use_pre_u = (n_ec == 0 and options.pre_u_hinv != null);
        const owned_u_hinv: []f64 = if (!use_pre_u)
            try prepareHessianInvV6(allocator, try F64View.init(h64_dense, k, k), options.dense_damp)
        else
            &.{};
        defer if (owned_u_hinv.len != 0) allocator.free(owned_u_hinv);
        const u_hinv: []const f64 = if (use_pre_u) blk: {
            const pu = options.pre_u_hinv.?;
            if (pu.len != try mulSize(k, k)) return error.InvalidHessianShape;
            break :blk pu;
        } else owned_u_hinv;

        if (options.qronos_x_fp) |xfp| {
            try applyQronosAsymCompensationDense(
                allocator,
                work,
                w_orig,
                xfp,
                options.qronos_x_q.?,
                u_hinv,
                r,
                k,
                xfp.len / k,
                options.qronos_gamma,
            );
            used_qronos_a4 = true;
        }

        const e_mat: []f64 = if (k > group) try allocator.alloc(f64, try mulSize(r, group)) else &.{};
        defer if (e_mat.len != 0) allocator.free(e_mat);
        const p_cols: []f64 = if (k > group) try allocator.alloc(f64, try mulSize(group, k)) else &.{};
        defer if (p_cols.len != 0) allocator.free(p_cols);
        const x_back: []f64 = if (k > group) try allocator.alloc(f64, group) else &.{};
        defer if (k > group) allocator.free(x_back);

        for (0..ng) |g| {
            const g0 = g * group;
            const g1 = g0 + group;
            for (0..group) |i| {
                for (0..group) |j| hgg_heap[i * group + j] = h64_dense[(g0 + i) * k + (g0 + j)];
                diag_g[i] = @max(0.0, hgg_heap[i * group + i]);
            }
            for (0..r) |ri| {
                @memcpy(blk_row[0..group], work[ri * k + g0 ..][0..group]);
                var s_sel = try searchScaleRowMode(blk_row[0..group], hgg_heap, -8, 7, clips, options.qad, options.midrise16, qrow[0..group]);
                if (options.scale_iters > 0) {
                    s_sel = refineGroupScaleHessianE4M3Mode(blk_row[0..group], diag_g, s_sel, -8, 7, options.scale_iters, options.midrise16, qrow[0..group]);
                }
                if (options.cd_passes > 0) {
                    s_sel = try cdRefineGroupHessianE4M3(allocator, blk_row[0..group], hgg_heap, diag_g, s_sel, -8, 7, options.midrise16, options.cd_passes, qrow[0..group]);
                }
                @memcpy(q[ri * k + g0 ..][0..group], qrow[0..group]);
                gs[ri * ng + g] = s_sel;
                if (g1 < k) {
                    const s64: f64 = @floatCast(s_sel);
                    const q_off: f64 = if (options.midrise16) 0.5 else 0.0;
                    for (0..group) |j| {
                        e_mat[ri * group + j] = blk_row[j] - (@as(f64, @floatFromInt(qrow[j])) + q_off) * s64;
                    }
                }
            }
            if (g1 < k) {
                const width = k - g1;
                for (0..width) |ci| {
                    const col = g1 + ci;
                    var ii: usize = group;
                    while (ii > 0) {
                        ii -= 1;
                        var sum = u_hinv[(g0 + ii) * k + col];
                        var jj = ii + 1;
                        while (jj < group) : (jj += 1) {
                            sum -= u_hinv[(g0 + ii) * k + (g0 + jj)] * x_back[jj];
                        }
                        const diag = u_hinv[(g0 + ii) * k + (g0 + ii)];
                        if (diag == 0.0) return error.CholeskyFailed;
                        x_back[ii] = sum / diag;
                    }
                    for (0..group) |i| p_cols[ci * group + i] = x_back[i];
                }
                for (0..r) |ri| {
                    const eptr = e_mat[ri * group ..][0..group];
                    const wrow = work[ri * k ..][0..k];
                    for (0..width) |ci| {
                        const pptr = p_cols[ci * group ..][0..group];
                        var delta: f64 = 0.0;
                        for (0..group) |i| delta += eptr[i] * pptr[i];
                        wrow[g1 + ci] -= delta;
                    }
                }
            }
        }
    } else {
        if (options.qronos_x_fp != null and hb_rot_owned.len != 0) {
            try applyQronosAsymCompensationBlock(
                allocator,
                work,
                w_orig,
                options.qronos_x_fp.?,
                options.qronos_x_q.?,
                hb_rot_owned,
                options.damp,
                r,
                k,
                options.qronos_x_fp.?.len / k,
                had_block,
                options.qronos_gamma,
            );
            used_qronos_a4 = true;
        }
        const err_row = try allocator.alloc(f64, group);
        defer allocator.free(err_row);
        const q_off: f64 = if (options.midrise16) 0.5 else 0.0;

        if (group < had_block) {
            const g_per_blk = had_block / group;
            for (0..n_in_blk) |bi| {
                const b0 = bi * had_block;
                const lf_opt: ?*const hi2_hess.LdlFactor = if (pre_h) |ph| &ph.ldls[bi] else null;
                const diag_blk: ?[]const f64 = if (pre_h) |ph| ph.diag_w[b0..][0..had_block] else null;

                var g_rev: usize = g_per_blk;
                while (g_rev > 0) {
                    g_rev -= 1;
                    const g_local = g_rev * group;
                    const g_abs = b0 + g_local;
                    const og = g_abs / group;
                    const dw_g: ?[]const f64 = if (diag_blk) |db| db[g_local..][0..group] else null;
                    const hgg: ?[]const f64 = if (dw_g) |dv| hgg_blk: {
                        @memset(hgg_heap, 0.0);
                        for (0..group) |i| hgg_heap[i * group + i] = @max(0.0, dv[i]);
                        break :hgg_blk hgg_heap;
                    } else null;
                    for (0..r) |ri| {
                        const wrow = work[ri * k ..][0..k];
                        @memcpy(blk_row[0..group], wrow[g_abs..][0..group]);
                        var s_sel = try searchScaleRowMode(blk_row[0..group], hgg, -8, 7, clips, options.qad, options.midrise16, qrow[0..group]);
                        if (options.scale_iters > 0) {
                            s_sel = refineGroupScaleHessianE4M3Mode(blk_row[0..group], dw_g, s_sel, -8, 7, options.scale_iters, options.midrise16, qrow[0..group]);
                        }
                        if (options.cd_passes > 0) {
                            s_sel = try cdRefineGroupHessianE4M3(allocator, blk_row[0..group], hgg, dw_g, s_sel, -8, 7, options.midrise16, options.cd_passes, qrow[0..group]);
                        }
                        @memcpy(q[ri * k + g_abs ..][0..group], qrow[0..group]);
                        gs[ri * ng + og] = s_sel;
                        if (lf_opt) |lf| {
                            if (g_local > 0) {
                                const s64: f64 = @floatCast(s_sel);
                                for (0..group) |j| {
                                    err_row[j] = blk_row[j] - (@as(f64, @floatFromInt(qrow[j])) + q_off) * s64;
                                }
                                for (0..g_local) |c_loc| {
                                    var delta: f64 = 0.0;
                                    for (0..group) |j| {
                                        delta += err_row[j] * lf.l[(g_local + j) * had_block + c_loc];
                                    }
                                    wrow[b0 + c_loc] += delta;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // APEX4 g=128 with had_block in {32, 64, 128} (`group >= had_block`):
            // assemble exact rotated block-diagonal Hessian cost (preserving all
            // within-block off-diagonal terms in the encoder's rotated basis).
            const n_sub = group / had_block;
            const bb = had_block * had_block;
            for (0..ng) |g| {
                const g0 = g * group;
                const first_bi = g0 / had_block;
                var hgg: ?[]const f64 = null;
                var dw_g: ?[]const f64 = null;
                if (hb_rot_owned.len != 0) {
                    @memset(hgg_heap, 0.0);
                    for (0..n_sub) |si| {
                        const bi = first_bi + si;
                        const sub_off = si * had_block;
                        const src_blk = hb_rot_owned[bi * bb ..][0..bb];
                        for (0..had_block) |i| {
                            for (0..had_block) |j| {
                                hgg_heap[(sub_off + i) * group + (sub_off + j)] = src_blk[i * had_block + j];
                            }
                            diag_g[sub_off + i] = @max(0.0, src_blk[i * had_block + i]);
                        }
                    }
                    hgg = hgg_heap;
                    dw_g = diag_g;
                } else if (pre_h) |ph| {
                    dw_g = ph.diag_w[g0..][0..group];
                    @memset(hgg_heap, 0.0);
                    for (0..group) |i| hgg_heap[i * group + i] = @max(0.0, dw_g.?[i]);
                    hgg = hgg_heap;
                }
                for (0..r) |ri| {
                    @memcpy(blk_row[0..group], work[ri * k + g0 ..][0..group]);
                    var s_sel = try searchScaleRowMode(blk_row[0..group], hgg, -8, 7, clips, options.qad, options.midrise16, qrow[0..group]);
                    if (options.scale_iters > 0) {
                        s_sel = refineGroupScaleHessianE4M3Mode(blk_row[0..group], dw_g, s_sel, -8, 7, options.scale_iters, options.midrise16, qrow[0..group]);
                    }
                    if (options.cd_passes > 0) {
                        s_sel = try cdRefineGroupHessianE4M3(allocator, blk_row[0..group], hgg, dw_g, s_sel, -8, 7, options.midrise16, options.cd_passes, qrow[0..group]);
                    }
                    @memcpy(q[ri * k + g0 ..][0..group], qrow[0..group]);
                    gs[ri * ng + g] = s_sel;
                }
            }
        }
    }

    const weight_out = try allocator.alloc(u32, try mulSize(r, k / 8));
    errdefer allocator.free(weight_out);
    try packInt4(try I8View.init(q, r, k), try U32Mut.init(weight_out, r, k / 8));

    const row_scale_out = try allocator.alloc(f16, r);
    errdefer allocator.free(row_scale_out);
    for (0..r) |ri| row_scale_out[ri] = @floatCast(s1[ri]);

    const group_scale_out = try allocator.alloc(u8, try mulSize(r, ng));
    errdefer allocator.free(group_scale_out);
    for (gs, 0..) |v, i| group_scale_out[i] = e4m3FromF32(v);

    var packed_im: []u32 = &.{};
    var tile_row_words: usize = 0;
    if (options.tile_order == .input_major and r % 16 == 0 and k % 16 == 0) {
        const res = try packInt4InputMajor(allocator, weight_out, r, k, options.align_16b);
        packed_im = res.data;
        tile_row_words = res.tile_row_words;
    }
    errdefer if (packed_im.len != 0) allocator.free(packed_im);

    return .{
        .tensor = .{
            .rows = r,
            .cols = k,
            .group = group,
            .weight = weight_out,
            .row_scale = row_scale_out,
            .group_scale = group_scale_out,
            .rot_signs = rot_signs,
            .esc_cols = esc_cols_out,
            .esc_col_weight8 = esc_col_weight8_out,
            .esc_col_scale = esc_col_scale_out,
        },
        .version = HI4_V2_VERSION,
        .had_block = had_block,
        .group = group,
        .midrise16 = options.midrise16,
        .use_asym_zp = options.use_asym_zp,
        .tile_order = if (packed_im.len != 0) .input_major else .row_major,
        .packed_input_major = packed_im,
        .tile_row_words = tile_row_words,
        .n_dead_cols = if (pre_h) |ph| ph.n_dead_cols else 0,
        .used_dense_h = use_dense_h,
        .used_qronos_a4 = used_qronos_a4,
        .requires_joint_qad = true,
    };
}

/// Dequantizes a `hi4-v2` tensor back to the raw input basis using its
/// `rot_signs`, `had_block in {32, 64, 128}`, optional `midrise16`, and
/// pre-FWHT `esc_cols` overwrite.
pub fn dequantizeHi4V2(
    allocator: std.mem.Allocator,
    t: *const Hi4Tensor,
    had_block: usize,
    midrise16: bool,
) ![]f32 {
    try t.validate();
    if (!hadBlockSupported(had_block)) return error.InvalidHi4HadBlock;
    if (t.cols % had_block != 0) return error.InvalidHi4Shape;
    const out = try allocator.alloc(f32, try mulSize(t.rows, t.cols));
    errdefer allocator.free(out);
    const parts: Hi4ByteParts = .{
        .weight = std.mem.sliceAsBytes(t.weight),
        .row_scale = std.mem.sliceAsBytes(t.row_scale),
        .group_scale = t.group_scale,
        .esc_cols = if (t.esc_cols.len > 0) std.mem.sliceAsBytes(t.esc_cols) else &.{},
        .esc_col_weight8 = if (t.esc_cols.len > 0) std.mem.sliceAsBytes(t.esc_col_weight8) else &.{},
        .esc_col_scale = if (t.esc_cols.len > 0) std.mem.sliceAsBytes(t.esc_col_scale) else &.{},
    };
    const view = try F32Mut.init(out, t.rows, t.cols);
    try dequantizeHi4BytesIntoMode(parts, t.rows, t.cols, t.group, false, midrise16, view);
    try hi4_act_qad.unrotateActivationHadInPlace(out, t.rows, t.cols, had_block, t.rot_signs);
    if (t.esc_cols.len > 0) {
        try applyPreFwhtEscColsBytes(parts, t.rows, t.cols, out);
    }
    return out;
}

test "hi4-v2 encoder: midrise16, had_block {32,64,128}, APEX4 g in {32,128}, and loadDequantizedHi4 parity" {
    const alloc = std.testing.allocator;
    const r: usize = 16;
    const k: usize = 128;
    const w = try alloc.alloc(f32, r * k);
    defer alloc.free(w);
    var prng = std.Random.DefaultPrng.init(0x41400202);
    const rng = prng.random();
    for (w) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.4);
    for (0..r) |ri| w[ri * k + 7] = if ((ri & 1) == 0) 6.5 else -6.5;

    const wv = try F32View.init(w, r, k);
    for ([_]usize{ 32, 64, 128 }) |hb| {
        for ([_]usize{ 32, 128 }) |g| {
            var res = try quantizeMatrixHi4V2(alloc, wv, .{
                .group = g,
                .had_block = hb,
                .k_out = 8,
                .midrise16 = true,
                .cd_passes = 2,
            });
            defer res.deinit(alloc);
            try std.testing.expectEqualStrings(HI4_V2_VERSION, res.version);
            try std.testing.expect(res.requires_joint_qad);
            try std.testing.expect(!res.use_asym_zp);

            const dq = try dequantizeHi4V2(alloc, &res.tensor, hb, true);
            defer alloc.free(dq);
            var fs = try toTensorsHi4(alloc, &res.tensor, "layer");
            defer fs.deinit();
            const cfg = try std.fmt.allocPrint(alloc, "{{\"quantization_config\":{{\"version\":\"hi4-v2\",\"rotation\":\"had\",\"had_block\":{d},\"midrise16\":true}}}}", .{hb});
            defer alloc.free(cfg);
            var loaded = try loadDequantizedHi4(alloc, cfg, fs.fields);
            defer loaded.deinit();
            const got = (try loaded.getF32("layer.weight")) orelse return error.MissingLoadedWeight;
            try std.testing.expectEqualSlices(f32, dq, got);
        }
    }

    // Verify groupOutV2 matches exact midrise16 + zp*sum_w algebra.
    const wq_test = [_]i8{ -8, -1, 0, 7, 3, -5, 2, 1 };
    const aq_test = [_]i8{ 7, -3, 2, -1, 0, 5, -7, 4 };
    var sumq: i32 = 0;
    var sum_a: i32 = 0;
    var acc: i32 = 0;
    for (wq_test, aq_test) |wv_i, av_i| {
        sumq += wv_i;
        sum_a += av_i;
        acc += @as(i32, wv_i) * @as(i32, av_i);
    }
    const s2_b = e4m3FromF32(0.25);
    const sa_v: f32 = 0.125;
    const zp_v: f32 = -0.375;
    const sa_sum: f32 = 0.5 * @as(f32, @floatFromInt(sum_a)) * sa_v;
    const got_ep = groupOutV2(1.5, s2_b, sa_v, sa_sum, zp_v, sumq, wq_test.len, acc, true);
    var want_ep: f64 = 0.0;
    for (wq_test, aq_test) |wv_i, av_i| {
        want_ep += (@as(f64, @floatFromInt(wv_i)) + 0.5) * 1.5 * 0.25 * (@as(f64, @floatFromInt(av_i)) * sa_v + zp_v);
    }
    try std.testing.expectApproxEqAbs(want_ep, @as(f64, got_ep), 1e-4);

    // Reject unsupported had_block, group, k_out, auto_smooth.
    try std.testing.expectError(error.InvalidHi4HadBlock, quantizeMatrixHi4V2(alloc, wv, .{ .had_block = 48 }));
    try std.testing.expectError(error.InvalidHi4Group, quantizeMatrixHi4V2(alloc, wv, .{ .group = 16 }));
    try std.testing.expectError(error.InvalidHi4Options, quantizeMatrixHi4V2(alloc, wv, .{ .k_out = 5 }));
    try std.testing.expectError(error.AutoSmoothUnsupported, quantizeMatrixHi4V2(alloc, wv, .{ .auto_smooth = true }));

    // Reject rotation="none" on hi4-v2 (quantizeMatrixHi4V2 always rotates weights).
    try std.testing.expectError(
        error.UnsupportedHi4V2Rotation,
        loadDequantizedHi4(alloc, "{\"quantization_config\":{\"version\":\"hi4-v2\",\"rotation\":\"none\"}}", &.{}),
    );
}

test "hi4-v2 CDQuant coordinate descent and Qronos A4-aware LDLQ strictly improve error" {
    const alloc = std.testing.allocator;
    const n: usize = 32;
    var prng = std.Random.DefaultPrng.init(0xC0DE4422);
    const rng = prng.random();

    // 1. CDQuant strictly improves or matches correlated Hessian quadratic objective.
    var blk: [n]f64 = undefined;
    var hgg: [n * n]f64 = undefined;
    var diag_w: [n]f64 = undefined;
    for (0..n) |i| blk[i] = rng.floatNorm(f64) * 1.2;
    for (0..n) |i| {
        for (0..n) |j| {
            const d: f64 = @floatFromInt(if (i > j) i - j else j - i);
            hgg[i * n + j] = std.math.exp(-0.25 * d);
        }
        diag_w[i] = hgg[i * n + i];
    }
    var q0: [n]i8 = undefined;
    const s0 = try searchScaleRowMode(&blk, &hgg, -8, 7, &HI4_CLIPS, true, true, &q0);
    var q_cd = q0;
    const s_cd = try cdRefineGroupHessianE4M3(alloc, &blk, &hgg, &diag_w, s0, -8, 7, true, 4, &q_cd);

    const hCost = struct {
        fn run(b: []const f64, h: []const f64, q: []const i8, s: f32) f64 {
            const sf: f64 = @floatCast(s);
            var e: [n]f64 = undefined;
            for (0..n) |i| e[i] = b[i] - (@as(f64, @floatFromInt(q[i])) + 0.5) * sf;
            var tot: f64 = 0.0;
            for (0..n) |i| {
                var inner: f64 = 0.0;
                for (0..n) |j| inner += h[i * n + j] * e[j];
                tot += e[i] * inner;
            }
            return tot;
        }
    }.run;
    const c_before = hCost(&blk, &hgg, &q0, s0);
    const c_after = hCost(&blk, &hgg, &q_cd, s_cd);
    std.debug.print("hi4-v2 CDQuant Hessian cost: {d:.6} -> {d:.6}\n", .{ c_before, c_after });
    try std.testing.expect(c_after <= c_before + 1e-12);

    // 2. Qronos A4-aware LDLQ reduces ||W X_fp - W_q X_q||_F^2 on systematic activation drift.
    const r: usize = 16;
    const k: usize = 128;
    const m: usize = 32;
    const w = try alloc.alloc(f32, r * k);
    defer alloc.free(w);
    const x_fp = try alloc.alloc(f32, m * k);
    defer alloc.free(x_fp);
    const x_q = try alloc.alloc(f32, m * k);
    defer alloc.free(x_q);
    const h_rot = try alloc.alloc(f64, k * k);
    defer alloc.free(h_rot);
    @memset(h_rot, 0.0);

    for (w) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.35);
    for (0..m * k) |i| {
        const xf: f32 = @floatCast(rng.floatNorm(f64));
        x_fp[i] = xf;
        x_q[i] = xf * 0.85 + @as(f32, @floatCast(rng.floatNorm(f64) * 0.1));
    }
    for (0..m) |t| {
        const xr = x_q[t * k ..][0..k];
        for (0..k) |i| {
            for (0..k) |j| h_rot[i * k + j] += @as(f64, xr[i]) * @as(f64, xr[j]) / @as(f64, @floatFromInt(m));
        }
    }

    const wv = try F32View.init(w, r, k);
    const h_dm: DenseMatrix = .{ .f64 = try F64View.init(h_rot, k, k) };
    var res_plain = try quantizeMatrixHi4V2(alloc, wv, .{
        .k_out = 0,
        .h_rot = h_dm,
        .x_max_kurt = 10.0,
        .cd_passes = 0,
    });
    defer res_plain.deinit(alloc);
    var res_qronos = try quantizeMatrixHi4V2(alloc, wv, .{
        .k_out = 0,
        .h_rot = h_dm,
        .x_max_kurt = 10.0,
        .cd_passes = 0,
        .qronos_x_fp = x_fp,
        .qronos_x_q = x_q,
        .qronos_gamma = 1.0,
    });
    defer res_qronos.deinit(alloc);
    try std.testing.expect(!res_plain.used_qronos_a4);
    try std.testing.expect(res_qronos.used_qronos_a4);

    const w_rot_ref = try alloc.alloc(f32, r * k);
    defer alloc.free(w_rot_ref);
    const s1_ref = try alloc.alloc(f32, r);
    defer alloc.free(s1_ref);
    for (0..r) |ri| {
        const sc = @max(MIN_ROW_SCALE, sampleStdF64(w[ri * k ..][0..k]));
        s1_ref[ri] = sc;
        for (0..k) |c| w_rot_ref[ri * k + c] = w[ri * k + c] / sc;
    }
    try hi4_act_qad.rotateActivationHadInPlace(w_rot_ref, r, k, 128, res_plain.tensor.rot_signs);
    for (0..r) |ri| {
        for (0..k) |c| w_rot_ref[ri * k + c] *= s1_ref[ri];
    }

    const evalOutErr = struct {
        fn run(a: std.mem.Allocator, wr: []const f32, t: *const Hi4Tensor, xf: []const f32, xq: []const f32, nr: usize, nc: usize, nm: usize) !f64 {
            const wq = try a.alloc(f32, nr * nc);
            defer a.free(wq);
            const parts: Hi4ByteParts = .{
                .weight = std.mem.sliceAsBytes(t.weight),
                .row_scale = std.mem.sliceAsBytes(t.row_scale),
                .group_scale = t.group_scale,
            };
            try dequantizeHi4BytesIntoMode(parts, nr, nc, t.group, false, true, try F32Mut.init(wq, nr, nc));
            var err2: f64 = 0.0;
            for (0..nm) |ti| {
                for (0..nr) |ri| {
                    var yf: f64 = 0.0;
                    var yq: f64 = 0.0;
                    for (0..nc) |c| {
                        yf += @as(f64, wr[ri * nc + c]) * @as(f64, xf[ti * nc + c]);
                        yq += @as(f64, wq[ri * nc + c]) * @as(f64, xq[ti * nc + c]);
                    }
                    const d = yf - yq;
                    err2 += d * d;
                }
            }
            return err2;
        }
    }.run;
    const e_plain = try evalOutErr(alloc, w_rot_ref, &res_plain.tensor, x_fp, x_q, r, k, m);
    const e_qronos = try evalOutErr(alloc, w_rot_ref, &res_qronos.tensor, x_fp, x_q, r, k, m);
    std.debug.print("hi4-v2 Qronos A4-aware LDLQ ||W X_fp - W_q X_q||^2: {d:.4} -> {d:.4}\n", .{ e_plain, e_qronos });
    try std.testing.expect(e_qronos < e_plain);
}

test "hi4-v2 MoE router/lm_head preservation predicate, FC2 helper, and cold-expert guard" {
    try std.testing.expect(shouldPreserveFpHi4V2("lm_head.weight"));
    try std.testing.expect(shouldPreserveFpHi4V2("model.embed_tokens.weight"));
    try std.testing.expect(shouldPreserveFpHi4V2("model.layers.0.mlp.gate.weight"));
    try std.testing.expect(shouldPreserveFpHi4V2("model.layers.0.block_sparse_moe.gate.weight"));
    try std.testing.expect(shouldPreserveFpHi4V2("model.layers.0.router.weight"));
    try std.testing.expect(shouldPreserveFpHi4V2("model.layers.0.input_layernorm.weight"));
    try std.testing.expect(!shouldPreserveFpHi4V2("model.layers.0.mlp.gate_proj.weight"));
    try std.testing.expect(!shouldPreserveFpHi4V2("model.layers.0.mlp.down_proj.weight"));
    try std.testing.expect(!shouldPreserveFpHi4V2("model.layers.0.mlp.experts.3.w2.weight"));

    try std.testing.expect(isDownProjHi4V2("model.layers.0.mlp.down_proj.weight"));
    try std.testing.expect(isDownProjHi4V2("model.layers.0.mlp.experts.3.w2.weight"));
    try std.testing.expectEqual(@as(u16, 16), recommendedKOutForLayer("model.layers.0.mlp.down_proj.weight"));
    try std.testing.expectEqual(@as(u16, 8), recommendedKOutForLayer("model.layers.0.mlp.up_proj.weight"));

    const good_counts = [_]u64{ 120, 95, 64, 200 };
    const good_rep = try validateColdExpertCoverage(&good_counts, 64);
    try std.testing.expect(good_rep.coverage_ok);
    try std.testing.expectEqual(@as(usize, 0), good_rep.n_cold_experts);

    const bad_counts = [_]u64{ 120, 3, 64, 15 };
    const bad_rep = checkColdExpertCoverage(&bad_counts, 32);
    try std.testing.expect(!bad_rep.coverage_ok);
    try std.testing.expectEqual(@as(usize, 2), bad_rep.n_cold_experts);
    try std.testing.expectError(error.ColdExpertUnderCovered, validateColdExpertCoverage(&bad_counts, 32));

    const empty_counts = [_]u64{};
    const empty_rep = checkColdExpertCoverage(&empty_counts, 32);
    try std.testing.expect(!empty_rep.coverage_ok);
    try std.testing.expectError(error.MissingExpertCoverageCounts, validateColdExpertCoverage(&empty_counts, 32));
}

test "hi4-v2 group=128 with had_block<128 preserves block-diagonal Hessian or fails closed on pre_h_in" {
    const alloc = std.testing.allocator;
    const r: usize = 8;
    const k: usize = 128;
    const hb: usize = 64;
    const n_blk = k / hb;
    var prng = std.Random.DefaultPrng.init(0xB10C1280);
    const rng = prng.random();

    const w = try alloc.alloc(f32, r * k);
    defer alloc.free(w);
    for (w) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.5);

    const h_blocks = try alloc.alloc(f64, n_blk * hb * hb);
    defer alloc.free(h_blocks);
    const h_diag_only = try alloc.alloc(f64, n_blk * hb * hb);
    defer alloc.free(h_diag_only);
    @memset(h_diag_only, 0.0);
    for (0..n_blk) |bi| {
        const off = bi * hb * hb;
        for (0..hb) |i| {
            for (0..hb) |j| {
                const dist: f64 = @floatFromInt(if (i > j) i - j else j - i);
                h_blocks[off + i * hb + j] = std.math.exp(-0.2 * dist);
            }
            h_diag_only[off + i * hb + i] = h_blocks[off + i * hb + i];
        }
    }

    const wv = try F32View.init(w, r, k);
    var res_full = try quantizeMatrixHi4V2(alloc, wv, .{
        .group = 128,
        .had_block = hb,
        .k_out = 0,
        .h_in_blocks = h_blocks,
        .cd_passes = 3,
    });
    defer res_full.deinit(alloc);
    var res_diag = try quantizeMatrixHi4V2(alloc, wv, .{
        .group = 128,
        .had_block = hb,
        .k_out = 0,
        .h_in_blocks = h_diag_only,
        .cd_passes = 3,
    });
    defer res_diag.deinit(alloc);

    // Off-diagonal block Hessian terms must yield <= correlated Hessian distortion
    // than ignoring off-diagonals (and actively run the full blockdiag path).
    const evalBlkDist = struct {
        fn run(a: std.mem.Allocator, wr: []const f32, t: *const Hi4Tensor, hbs: []const f64, nr: usize, nc: usize, had_b: usize) !f64 {
            const w_rot = try a.dupe(f32, wr);
            defer a.free(w_rot);
            for (0..nr) |ri| {
                const sc = @max(MIN_ROW_SCALE, sampleStdF64(wr[ri * nc ..][0..nc]));
                for (0..nc) |c| w_rot[ri * nc + c] = wr[ri * nc + c] / sc;
            }
            try hi4_act_qad.rotateActivationHadInPlace(w_rot, nr, nc, had_b, t.rot_signs);
            const dq = try a.alloc(f32, nr * nc);
            defer a.free(dq);
            const hbs_rot = try rotateHessianBlocksWithSigns(a, hbs, nc, had_b, t.rot_signs);
            defer a.free(hbs_rot);
            const parts: Hi4ByteParts = .{
                .weight = std.mem.sliceAsBytes(t.weight),
                .row_scale = std.mem.sliceAsBytes(t.row_scale),
                .group_scale = t.group_scale,
            };
            try dequantizeHi4BytesIntoMode(parts, nr, nc, t.group, false, true, try F32Mut.init(dq, nr, nc));
            var tot: f64 = 0.0;
            for (0..nr) |ri| {
                const sc: f64 = @floatCast(@as(f32, @floatCast(t.row_scale[ri])));
                for (0..(nc / had_b)) |bi| {
                    const b0 = bi * had_b;
                    const h = hbs_rot[bi * had_b * had_b ..][0 .. had_b * had_b];
                    for (0..had_b) |i| {
                        const ei = @as(f64, w_rot[ri * nc + b0 + i]) - @as(f64, dq[ri * nc + b0 + i]) / sc;
                        for (0..had_b) |j| {
                            const ej = @as(f64, w_rot[ri * nc + b0 + j]) - @as(f64, dq[ri * nc + b0 + j]) / sc;
                            tot += ei * h[i * had_b + j] * ej;
                        }
                    }
                }
            }
            return tot;
        }
    }.run;
    const d_full = try evalBlkDist(alloc, w, &res_full.tensor, h_blocks, r, k, hb);
    const d_diag = try evalBlkDist(alloc, w, &res_diag.tensor, h_blocks, r, k, hb);
    std.debug.print("hi4-v2 g=128/had=64 rotated blockdiag vs diag-only Hessian cost: {d:.6} vs {d:.6}\n", .{ d_full, d_diag });
    try std.testing.expect(d_full <= d_diag + 1e-9);

    // group == had_block == 128 must also use the full rotated 128x128 block.
    const h128_full = try alloc.alloc(f64, k * k);
    defer alloc.free(h128_full);
    const h128_diag = try alloc.alloc(f64, k * k);
    defer alloc.free(h128_diag);
    @memset(h128_diag, 0.0);
    for (0..k) |i| {
        for (0..k) |j| {
            const dist: f64 = @floatFromInt(if (i > j) i - j else j - i);
            h128_full[i * k + j] = std.math.exp(-0.2 * dist);
        }
        h128_diag[i * k + i] = h128_full[i * k + i];
    }
    var res_eq_full = try quantizeMatrixHi4V2(alloc, wv, .{
        .group = 128,
        .had_block = 128,
        .k_out = 0,
        .h_in_blocks = h128_full,
        .cd_passes = 3,
    });
    defer res_eq_full.deinit(alloc);
    var res_eq_diag = try quantizeMatrixHi4V2(alloc, wv, .{
        .group = 128,
        .had_block = 128,
        .k_out = 0,
        .h_in_blocks = h128_diag,
        .cd_passes = 3,
    });
    defer res_eq_diag.deinit(alloc);
    const d_eq_full = try evalBlkDist(alloc, w, &res_eq_full.tensor, h128_full, r, k, 128);
    const d_eq_diag = try evalBlkDist(alloc, w, &res_eq_diag.tensor, h128_full, r, k, 128);
    std.debug.print("hi4-v2 g=128/had=128 full vs diag-only rotated Hessian cost: {d:.6} vs {d:.6}\n", .{ d_eq_full, d_eq_diag });
    try std.testing.expect(d_eq_full < d_eq_diag);

    // Pre-factored pre_h_in (which lacks raw off-diagonal H_b blocks) fails closed.
    var pre = try v7q.factorInBlocksWithDeadCols(alloc, h_blocks, @intCast(k), @intCast(hb), v7q.DEFAULT_DAMP, null, 0.0);
    defer pre.deinit(alloc);
    try std.testing.expectError(
        error.UnsupportedGroupExceedsHadBlock,
        quantizeMatrixHi4V2(alloc, wv, .{
            .group = 128,
            .had_block = hb,
            .k_out = 0,
            .pre_h_in = &pre,
        }),
    );
}

test "hi4-v2 rotated Hessian basis parity (R H R^T), SignRot LDL factorization, and Qronos block path" {
    const alloc = std.testing.allocator;
    const k: usize = 64;
    const hb: usize = 32;
    const n_blk = k / hb;
    var prng = std.Random.DefaultPrng.init(0x70747123);
    const rng = prng.random();

    // 1. Verify rotateHessianBlocksWithSigns matches explicit R_b * H_b * R_b^T
    //    computed via x_rot^T x_rot / M for arbitrary signs (including flips).
    const m: usize = 48;
    const x_raw = try alloc.alloc(f32, m * k);
    defer alloc.free(x_raw);
    for (x_raw) |*v| v.* = @floatCast(rng.floatNorm(f64));
    // Add strong outlier pair so SignRot flips at least one sign.
    for (0..m) |t| {
        const s: f32 = if ((t & 1) == 0) 1.0 else -1.0;
        x_raw[t * k + 0] = 25.0 * s;
        x_raw[t * k + 1] = 25.0 * s;
        x_raw[t * k + 2] = 20.0 * s;
    }

    const signs = try hi4_act_qad.computeSignRotSigns(alloc, x_raw, m, k, hb, kir.SEED_COL);
    defer alloc.free(signs);
    var any_flipped = false;
    for (0..k) |c| {
        const base_s: i8 = if (kir.colSign(kir.SEED_COL, @intCast(c)) < 0.0) -1 else 1;
        if (signs[c] != base_s) any_flipped = true;
    }
    try std.testing.expect(any_flipped);

    const h_raw_blk = try alloc.alloc(f64, n_blk * hb * hb);
    defer alloc.free(h_raw_blk);
    @memset(h_raw_blk, 0.0);
    for (0..n_blk) |bi| {
        const b0 = bi * hb;
        const off = bi * hb * hb;
        for (0..m) |t| {
            for (0..hb) |i| {
                for (0..hb) |j| {
                    h_raw_blk[off + i * hb + j] +=
                        @as(f64, x_raw[t * k + b0 + i]) * @as(f64, x_raw[t * k + b0 + j]) / @as(f64, @floatFromInt(m));
                }
            }
        }
    }
    const h_rot_blk = try rotateHessianBlocksWithSigns(alloc, h_raw_blk, k, hb, signs);
    defer alloc.free(h_rot_blk);

    const x_rot = try alloc.dupe(f32, x_raw);
    defer alloc.free(x_rot);
    try hi4_act_qad.rotateActivationHadInPlace(x_rot, m, k, hb, signs);

    for (0..n_blk) |bi| {
        const b0 = bi * hb;
        const off = bi * hb * hb;
        for (0..hb) |i| {
            for (0..hb) |j| {
                var want: f64 = 0.0;
                for (0..m) |t| {
                    want += @as(f64, x_rot[t * k + b0 + i]) * @as(f64, x_rot[t * k + b0 + j]) / @as(f64, @floatFromInt(m));
                }
                try std.testing.expectApproxEqAbs(want, h_rot_blk[off + i * hb + j], 1e-4);
            }
        }
    }

    // 2. Verify factorInBlocksWithSigns differs from SEED_COL factorization when
    //    SignRot flips signs and agrees when signs match SEED_COL.
    var pre_sign = try factorInBlocksWithSigns(alloc, h_raw_blk, k, hb, 0.01, signs, null, 0.0);
    defer pre_sign.deinit(alloc);
    var pre_base = try v7q.factorInBlocksWithDeadCols(alloc, h_raw_blk, @intCast(k), @intCast(hb), 0.01, null, 0.0);
    defer pre_base.deinit(alloc);
    var max_diag_diff: f64 = 0.0;
    for (0..k) |c| max_diag_diff = @max(max_diag_diff, @abs(pre_sign.diag_w[c] - pre_base.diag_w[c]));
    try std.testing.expect(max_diag_diff > 1e-3);

    // 3. Verify quantizeMatrixHi4V2 with SignRot + h_in_blocks + Qronos block path
    //    (x_max_kurt >= 100) uses rotated Hessian blocks end-to-end and improves
    //    ||W_rot X_fp_rot - W_q_rot X_q_rot||^2 over plain block LDLQ.
    const r: usize = 8;
    const k128: usize = 128;
    const w = try alloc.alloc(f32, r * k128);
    defer alloc.free(w);
    const x_fp_raw = try alloc.alloc(f32, m * k128);
    defer alloc.free(x_fp_raw);
    for (w) |*v| v.* = @floatCast(rng.floatNorm(f64) * 0.35);
    for (x_fp_raw) |*v| v.* = @floatCast(rng.floatNorm(f64));
    for (0..m) |t| {
        const s: f32 = if ((t & 1) == 0) 1.0 else -1.0;
        x_fp_raw[t * k128 + 0] = 20.0 * s;
        x_fp_raw[t * k128 + 1] = 20.0 * s;
    }
    const x_q_raw = try alloc.alloc(f32, m * k128);
    defer alloc.free(x_q_raw);
    for (0..m * k128) |i| x_q_raw[i] = x_fp_raw[i] * 0.85;

    const signs128 = try hi4_act_qad.computeSignRotSigns(alloc, x_fp_raw, m, k128, 64, kir.SEED_COL);
    defer alloc.free(signs128);
    const x_fp_rot = try alloc.dupe(f32, x_fp_raw);
    defer alloc.free(x_fp_rot);
    const x_q_rot = try alloc.dupe(f32, x_q_raw);
    defer alloc.free(x_q_rot);
    try hi4_act_qad.rotateActivationHadInPlace(x_fp_rot, m, k128, 64, signs128);
    try hi4_act_qad.rotateActivationHadInPlace(x_q_rot, m, k128, 64, signs128);

    const h128_blk = try alloc.alloc(f64, 2 * 64 * 64);
    defer alloc.free(h128_blk);
    @memset(h128_blk, 0.0);
    for (0..2) |bi| {
        const b0 = bi * 64;
        const off = bi * 64 * 64;
        for (0..m) |t| {
            for (0..64) |i| {
                for (0..64) |j| {
                    h128_blk[off + i * 64 + j] +=
                        @as(f64, x_q_raw[t * k128 + b0 + i]) * @as(f64, x_q_raw[t * k128 + b0 + j]) / @as(f64, @floatFromInt(m));
                }
            }
        }
    }

    const wv = try F32View.init(w, r, k128);
    var res_plain = try quantizeMatrixHi4V2(alloc, wv, .{
        .group = 32,
        .had_block = 64,
        .k_out = 0,
        .h_in_blocks = h128_blk,
        .x_max_kurt = 200.0,
        .signrot_calib_x = x_fp_raw,
        .cd_passes = 0,
    });
    defer res_plain.deinit(alloc);
    var res_qronos = try quantizeMatrixHi4V2(alloc, wv, .{
        .group = 32,
        .had_block = 64,
        .k_out = 0,
        .h_in_blocks = h128_blk,
        .x_max_kurt = 200.0,
        .signrot_calib_x = x_fp_raw,
        .qronos_x_fp = x_fp_rot,
        .qronos_x_q = x_q_rot,
        .qronos_gamma = 1.0,
        .cd_passes = 0,
    });
    defer res_qronos.deinit(alloc);
    try std.testing.expect(res_qronos.used_qronos_a4);
    try std.testing.expect(!res_qronos.used_dense_h);

    // Reject mixing pre_h_in or dense h_rot with signrot_calib_x.
    var pre128 = try v7q.factorInBlocksWithDeadCols(alloc, h128_blk, @intCast(k128), 64, 1.0, null, 0.0);
    defer pre128.deinit(alloc);
    try std.testing.expectError(
        error.PreFactoredHessianIncompatibleWithSignRot,
        quantizeMatrixHi4V2(alloc, wv, .{
            .group = 32,
            .had_block = 64,
            .k_out = 0,
            .pre_h_in = &pre128,
            .signrot_calib_x = x_fp_raw,
        }),
    );
    const h_dense_dummy = try alloc.alloc(f64, k128 * k128);
    defer alloc.free(h_dense_dummy);
    @memset(h_dense_dummy, 0.0);
    for (0..k128) |i| h_dense_dummy[i * k128 + i] = 1.0;
    try std.testing.expectError(
        error.DenseHessianIncompatibleWithSignRot,
        quantizeMatrixHi4V2(alloc, wv, .{
            .group = 32,
            .had_block = 64,
            .k_out = 0,
            .h_rot = .{ .f64 = try F64View.init(h_dense_dummy, k128, k128) },
            .x_max_kurt = 10.0,
            .signrot_calib_x = x_fp_raw,
        }),
    );

    // Fail closed when Qronos is requested without a usable Hessian
    // (neither dense h_rot nor raw h_in_blocks).
    try std.testing.expectError(
        error.QronosRequiresHessian,
        quantizeMatrixHi4V2(alloc, wv, .{
            .group = 32,
            .had_block = 64,
            .k_out = 0,
            .qronos_x_fp = x_fp_rot,
            .qronos_x_q = x_q_rot,
        }),
    );
    try std.testing.expectError(
        error.QronosRequiresHessian,
        quantizeMatrixHi4V2(alloc, wv, .{
            .group = 32,
            .had_block = 64,
            .k_out = 0,
            .pre_h_in = &pre128,
            .qronos_x_fp = x_fp_rot,
            .qronos_x_q = x_q_rot,
        }),
    );

    const w_rot_ref = try alloc.alloc(f32, r * k128);
    defer alloc.free(w_rot_ref);
    for (0..r) |ri| {
        const sc = @max(MIN_ROW_SCALE, sampleStdF64(w[ri * k128 ..][0..k128]));
        for (0..k128) |c| w_rot_ref[ri * k128 + c] = w[ri * k128 + c] / sc;
    }
    try hi4_act_qad.rotateActivationHadInPlace(w_rot_ref, r, k128, 64, res_plain.tensor.rot_signs);
    for (0..r) |ri| {
        const sc: f32 = @max(MIN_ROW_SCALE, sampleStdF64(w[ri * k128 ..][0..k128]));
        for (0..k128) |c| w_rot_ref[ri * k128 + c] *= sc;
    }
    const evalErr = struct {
        fn run(a: std.mem.Allocator, wr: []const f32, t: *const Hi4Tensor, xf: []const f32, xq: []const f32, nr: usize, nc: usize, nm: usize) !f64 {
            const wq = try a.alloc(f32, nr * nc);
            defer a.free(wq);
            const parts: Hi4ByteParts = .{
                .weight = std.mem.sliceAsBytes(t.weight),
                .row_scale = std.mem.sliceAsBytes(t.row_scale),
                .group_scale = t.group_scale,
            };
            try dequantizeHi4BytesIntoMode(parts, nr, nc, t.group, false, true, try F32Mut.init(wq, nr, nc));
            var err2: f64 = 0.0;
            for (0..nm) |ti| {
                for (0..nr) |ri| {
                    var yf: f64 = 0.0;
                    var yq: f64 = 0.0;
                    for (0..nc) |c| {
                        yf += @as(f64, wr[ri * nc + c]) * @as(f64, xf[ti * nc + c]);
                        yq += @as(f64, wq[ri * nc + c]) * @as(f64, xq[ti * nc + c]);
                    }
                    const d = yf - yq;
                    err2 += d * d;
                }
            }
            return err2;
        }
    }.run;
    const e_blk_plain = try evalErr(alloc, w_rot_ref, &res_plain.tensor, x_fp_rot, x_q_rot, r, k128, m);
    const e_blk_qronos = try evalErr(alloc, w_rot_ref, &res_qronos.tensor, x_fp_rot, x_q_rot, r, k128, m);
    std.debug.print("hi4-v2 rotated block Qronos + SignRot ||W X_fp - W_q X_q||^2: {d:.4} -> {d:.4}\n", .{ e_blk_plain, e_blk_qronos });
    try std.testing.expect(e_blk_qronos < e_blk_plain);
}
