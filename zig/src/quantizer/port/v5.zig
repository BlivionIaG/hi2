// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! HI2 v5.0 row-table compatibility for HI2 v6.2 checkpoints.
//!
//! Ported from `hi2/format_v5.py` §2.6 plus the row-table compatibility pieces
//! of `hi2/export_v5.py`, `hi2/export_v6.py`, and `hi2/streaming_v5.py`.
//!
//! v6.2 is the default quantizer. This module implements only the v5 surface
//! that still lives inside v6 checkpoints:
//!   - the normative `gauss_lm_i8` row-table codebooks and row width rules
//!   - unrotated `int8row` and `packedrow` encode, decode and gather
//!   - `hi2v5_*` row-table tensor naming and checkpoint field discovery
//!   - checkpoint read/write tensor views and row-table export manifest data
//!
//! There is no v5 linear container, full v5 format/encoder, QAD or streaming
//! pipeline here. Wire packing/unpacking and `int8row` row decoding reuse the
//! shared `hi2_v5` loader primitives; row statistics and int8 rounding reuse
//! the shared HIX2-KIR `kir_compute` primitives.
//!
//! Module gate (`hi2_v5` and `kir_compute` dependencies):
//!   zig test --dep hi2_v5 --dep kir_compute \
//!     -Mroot=src/quantizer/port/v5.zig \
//!     --dep util --dep codebooks -Mhi2_v5=src/loader/hi2_v5.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Mutil=src/util/util.zig \
//!     -Mcodebooks=src/cpu/codebooks.zig

const std = @import("std");
const hi2v5 = @import("hi2_v5");
const kir = @import("kir_compute");

// ---------------------------------------------------------------------------
// v5 format tables (row-table compatibility surface only)
// ---------------------------------------------------------------------------

pub const FORMAT_VERSION_V50: []const u8 = "5.0";
pub const QUANT_METHOD_V5: []const u8 = "hi2";
pub const TENSOR_PREFIX_V5: []const u8 = "hi2v5_";
pub const STACK_MARK_V5: []const u8 = "part_off";
pub const MANIFEST_FILENAME_V5: []const u8 = "tensor_sha256_manifest.json";
pub const ROW_GROUP_V5: usize = 64;

pub const QUANT_NBITS_V5 = [_]u8{ 2, 3, 4 };
pub const SUPPORTED_NBITS_V5 = [_]u8{ 2, 3, 4, 8 };
pub const ROW_TABLE_MODES_V5 = [_][]const u8{ "none", "int8row", "packedrow" };
pub const CODEBOOKS_V5 = [_][]const u8{"gauss_lm_i8"};
pub const CODEBOOK_GAUSS_LM_I8: []const u8 = "gauss_lm_i8";

/// Normative signed `int8` `gauss_lm_i8` levels from `hi2/format_v5.py`,
/// shared with the `hi2_v5` loader and `codebooks` module.
pub const GAUSS_LM_I8_2 = hi2v5.GAUSS_LM_I8_2;
pub const GAUSS_LM_I8_3 = hi2v5.GAUSS_LM_I8_3;
pub const GAUSS_LM_I8_4 = hi2v5.GAUSS_LM_I8_4;

pub const GAUSS_LM_MAX_ABS_2: f32 = 1.510742;
pub const GAUSS_LM_MAX_ABS_3: f32 = 2.152344;
pub const GAUSS_LM_MAX_ABS_4: f32 = 2.732422;

pub const CodebookSpec = struct {
    nbits: u8,
    name: []const u8,
    levels: []const i8,
    max_abs: f32,
};

/// Row-table codec descriptor table keyed by `nbits` in `QUANT_NBITS_V5`.
pub const GAUSS_LM_I8 = [3]CodebookSpec{
    .{
        .nbits = 2,
        .name = CODEBOOK_GAUSS_LM_I8,
        .levels = &GAUSS_LM_I8_2,
        .max_abs = GAUSS_LM_MAX_ABS_2,
    },
    .{
        .nbits = 3,
        .name = CODEBOOK_GAUSS_LM_I8,
        .levels = &GAUSS_LM_I8_3,
        .max_abs = GAUSS_LM_MAX_ABS_3,
    },
    .{
        .nbits = 4,
        .name = CODEBOOK_GAUSS_LM_I8,
        .levels = &GAUSS_LM_I8_4,
        .max_abs = GAUSS_LM_MAX_ABS_4,
    },
};

pub const FP16_MIN_NORMAL: f32 = 0x1p-14;
pub const FP16_MAX: f32 = 65504.0;

pub fn codebookSpec(nbits: u8, kind: []const u8) !CodebookSpec {
    if (!std.mem.eql(u8, kind, CODEBOOK_GAUSS_LM_I8)) {
        return error.UnsupportedCodebook;
    }
    for (GAUSS_LM_I8) |spec| {
        if (spec.nbits == nbits) return spec;
    }
    return error.UnsupportedCodebookNbits;
}

pub fn codebookI8(nbits: u8, kind: []const u8) ![]const i8 {
    return (try codebookSpec(nbits, kind)).levels;
}

pub fn codebookMaxAbs(nbits: u8) !f32 {
    for (GAUSS_LM_I8) |spec| {
        if (spec.nbits == nbits) return spec.max_abs;
    }
    return error.UnsupportedCodebookNbits;
}

pub fn isQuantNbits(nbits: u8) bool {
    return nbits == 2 or nbits == 3 or nbits == 4;
}

fn codebookLen(nbits: u8) !usize {
    return switch (nbits) {
        2 => 4,
        3 => 8,
        4 => 16,
        else => error.UnsupportedRowTableNbits,
    };
}

/// Row width in `int32` words for `k` elements at `nbits` bits.
pub fn rowWordsV5(k: usize, nbits: u8) !usize {
    const ku = std.math.cast(u32, k) orelse return error.InvalidRowTableShape;
    const words = try hi2v5.rowWordsV5(ku, nbits);
    return @intCast(words);
}

/// Shared v5 wire codec entry points (byte-lane packing is codebook-free).
pub const packCodesV5 = hi2v5.packCodesV5;
pub const unpackCodesV5 = hi2v5.unpackCodesV5;
pub const toSm3 = hi2v5.toSm3;
pub const fromSm3 = hi2v5.fromSm3;

// ---------------------------------------------------------------------------
// Row-table tensor names (checkpoint compatibility)
// ---------------------------------------------------------------------------

pub const RowTableField = enum {
    row_i8,
    row_codes,
    row_nbits,
    row_scale,
    cb2_i8,
    cb3_i8,
    cb4_i8,

    pub fn name(self: RowTableField) []const u8 {
        return switch (self) {
            .row_i8 => "row_i8",
            .row_codes => "row_codes",
            .row_nbits => "row_nbits",
            .row_scale => "row_scale",
            .cb2_i8 => "cb2_i8",
            .cb3_i8 => "cb3_i8",
            .cb4_i8 => "cb4_i8",
        };
    }
};

pub const ROW_TABLE_MARK: []const u8 = ".hi2v5_";
pub const ROW_I8_SUFFIX: []const u8 = ".hi2v5_row_i8";
pub const ROW_CODES_SUFFIX: []const u8 = ".hi2v5_row_codes";

pub const RowTableMode = enum {
    none,
    int8row,
    packedrow,

    pub fn name(self: RowTableMode) []const u8 {
        return switch (self) {
            .none => "none",
            .int8row => "int8row",
            .packedrow => "packedrow",
        };
    }

    pub fn parse(text: []const u8) !RowTableMode {
        if (std.mem.eql(u8, text, "none")) return .none;
        if (std.mem.eql(u8, text, "int8row")) return .int8row;
        if (std.mem.eql(u8, text, "packedrow")) return .packedrow;
        return error.UnsupportedRowTableMode;
    }
};

pub fn rowTableFieldFromName(text: []const u8) ?RowTableField {
    const fields = [_]RowTableField{
        .row_i8,
        .row_codes,
        .row_nbits,
        .row_scale,
        .cb2_i8,
        .cb3_i8,
        .cb4_i8,
    };
    inline for (fields) |field| {
        if (std.mem.eql(u8, text, field.name())) return field;
    }
    return null;
}

pub const ParsedRowTableName = struct {
    base: []const u8,
    field: RowTableField,
};

/// Splits `base.hi2v5_<field>` like Python's `rsplit(f".{TENSOR_PREFIX_V5}", 1)`.
pub fn parseRowTableTensorName(name: []const u8) ?ParsedRowTableName {
    const mark_at = std.mem.lastIndexOf(u8, name, ROW_TABLE_MARK) orelse return null;
    if (mark_at == 0) return null;
    const field_text = name[mark_at + ROW_TABLE_MARK.len ..];
    const field = rowTableFieldFromName(field_text) orelse return null;
    return .{ .base = name[0..mark_at], .field = field };
}

pub fn rowTableTensorName(
    allocator: std.mem.Allocator,
    base: []const u8,
    field: RowTableField,
) ![]u8 {
    return std.fmt.allocPrint(allocator, "{s}.{s}{s}", .{
        base,
        TENSOR_PREFIX_V5,
        field.name(),
    });
}

/// Checkpoint row-table discovery suffix parity with `HI2V6Checkpoint`: only
/// `row_i8` and `row_codes` anchor a row table.
pub fn rowTableBaseFromKey(name: []const u8) ?[]const u8 {
    if (std.mem.endsWith(u8, name, ROW_I8_SUFFIX)) {
        const base = name[0 .. name.len - ROW_I8_SUFFIX.len];
        return if (base.len == 0) null else base;
    }
    if (std.mem.endsWith(u8, name, ROW_CODES_SUFFIX)) {
        const base = name[0 .. name.len - ROW_CODES_SUFFIX.len];
        return if (base.len == 0) null else base;
    }
    return null;
}

/// Python `_row_table_kind`: `row_i8` wins over `row_codes`.
pub fn rowTableKind(fields: []const RowTableField) ?RowTableMode {
    var has_codes = false;
    for (fields) |field| {
        if (field == .row_i8) return .int8row;
        if (field == .row_codes) has_codes = true;
    }
    return if (has_codes) .packedrow else null;
}

// ---------------------------------------------------------------------------
// Checkpoint tensor views
// ---------------------------------------------------------------------------

pub const TensorDType = enum {
    i8,
    u8,
    f16,
    f32,
    i32,

    pub fn byteSize(self: TensorDType) usize {
        return switch (self) {
            .i8, .u8 => 1,
            .f16 => 2,
            .f32, .i32 => 4,
        };
    }

    pub fn safetensorsName(self: TensorDType) []const u8 {
        return switch (self) {
            .i8 => "I8",
            .u8 => "U8",
            .f16 => "F16",
            .f32 => "F32",
            .i32 => "I32",
        };
    }
};

/// Row-table fields are 1-D or 2-D; fixed storage keeps view values copyable.
pub const TensorShape = struct {
    dims: [2]usize = .{ 0, 0 },
    ndim: u8 = 0,

    pub fn init1(d0: usize) TensorShape {
        return .{ .dims = .{ d0, 0 }, .ndim = 1 };
    }

    pub fn init2(d0: usize, d1: usize) TensorShape {
        return .{ .dims = .{ d0, d1 }, .ndim = 2 };
    }

    pub fn numel(self: TensorShape) ?usize {
        return switch (self.ndim) {
            1 => self.dims[0],
            2 => std.math.mul(usize, self.dims[0], self.dims[1]) catch null,
            else => null,
        };
    }
};

pub const TensorData = union(enum) {
    i8: []const i8,
    u8: []const u8,
    f16: []const f16,
    f32: []const f32,
    i32: []const i32,

    pub fn dtype(self: TensorData) TensorDType {
        return switch (self) {
            .i8 => .i8,
            .u8 => .u8,
            .f16 => .f16,
            .f32 => .f32,
            .i32 => .i32,
        };
    }

    pub fn len(self: TensorData) usize {
        return switch (self) {
            .i8 => |s| s.len,
            .u8 => |s| s.len,
            .f16 => |s| s.len,
            .f32 => |s| s.len,
            .i32 => |s| s.len,
        };
    }

    /// Native little-endian safetensors payload bytes (all HI2 targets are LE).
    pub fn bytes(self: TensorData) []const u8 {
        return switch (self) {
            .i8 => |s| std.mem.sliceAsBytes(s),
            .u8 => |s| s,
            .f16 => |s| std.mem.sliceAsBytes(s),
            .f32 => |s| std.mem.sliceAsBytes(s),
            .i32 => |s| std.mem.sliceAsBytes(s),
        };
    }
};

pub const NamedTensor = struct {
    name: []const u8,
    shape: TensorShape,
    data: TensorData,

    pub fn validate(self: NamedTensor) !void {
        const n = self.shape.numel() orelse return error.InvalidTensorShape;
        if (n != self.data.len()) return error.InvalidTensorBytes;
    }
};

pub const RowTableTensor = struct {
    field: RowTableField,
    name: []u8,
    shape: TensorShape,
    data: TensorData,

    pub fn dtype(self: RowTableTensor) TensorDType {
        return self.data.dtype();
    }

    pub fn nbytes(self: RowTableTensor) usize {
        return self.data.bytes().len;
    }

    pub fn bytes(self: RowTableTensor) []const u8 {
        return self.data.bytes();
    }

    pub fn asNamedTensor(self: RowTableTensor) NamedTensor {
        return .{ .name = self.name, .shape = self.shape, .data = self.data };
    }
};

pub const CodebookTables = struct {
    cb2: ?[]const i8 = null,
    cb3: ?[]const i8 = null,
    cb4: ?[]const i8 = null,

    pub fn get(self: CodebookTables, nbits: u8) ?[]const i8 {
        return switch (nbits) {
            2 => self.cb2,
            3 => self.cb3,
            4 => self.cb4,
            else => null,
        };
    }

    pub fn hasAny(self: CodebookTables) bool {
        return self.cb2 != null or self.cb3 != null or self.cb4 != null;
    }
};

// ---------------------------------------------------------------------------
// Row-table containers and encode/decode
// ---------------------------------------------------------------------------

pub const HI2V5RowTable = struct {
    mode: RowTableMode,
    rows: usize,
    cols: usize,
    row_scale_f16: ?[]const f16 = null,
    row_i8: ?[]const i8 = null,
    row_scale_f32: ?[]const f32 = null,
    row_codes: ?[]const i32 = null,
    row_nbits: ?[]const u8 = null,
    codebook: []const u8 = CODEBOOK_GAUSS_LM_I8,
    codebook_tables: ?CodebookTables = null,

    pub fn shape(self: HI2V5RowTable) [2]usize {
        return .{ self.rows, self.cols };
    }
};

pub const OwnedRowTable = struct {
    mode: RowTableMode,
    rows: usize,
    cols: usize,
    row_i8: ?[]i8 = null,
    row_scale_f16: ?[]f16 = null,
    row_scale_f32: ?[]f32 = null,
    row_codes: ?[]i32 = null,
    row_nbits: ?[]u8 = null,
    codebook: []const u8 = CODEBOOK_GAUSS_LM_I8,
    codebook_tables: ?CodebookTables = null,

    pub fn deinit(self: *OwnedRowTable, allocator: std.mem.Allocator) void {
        if (self.row_i8) |s| allocator.free(s);
        if (self.row_scale_f16) |s| allocator.free(s);
        if (self.row_scale_f32) |s| allocator.free(s);
        if (self.row_codes) |s| allocator.free(s);
        if (self.row_nbits) |s| allocator.free(s);
        self.row_i8 = null;
        self.row_scale_f16 = null;
        self.row_scale_f32 = null;
        self.row_codes = null;
        self.row_nbits = null;
    }

    pub fn view(self: *const OwnedRowTable) HI2V5RowTable {
        return .{
            .mode = self.mode,
            .rows = self.rows,
            .cols = self.cols,
            .row_scale_f16 = self.row_scale_f16,
            .row_i8 = self.row_i8,
            .row_scale_f32 = self.row_scale_f32,
            .row_codes = self.row_codes,
            .row_nbits = self.row_nbits,
            .codebook = self.codebook,
            .codebook_tables = self.codebook_tables,
        };
    }
};

pub const PackedRowOptions = struct {
    nbits: u8 = 4,
    codebook: []const u8 = CODEBOOK_GAUSS_LM_I8,
    ls_steps: usize = 2,
};

fn wordsAsU32(words: []const i32) []const u32 {
    return @as([*]const u32, @ptrCast(words.ptr))[0..words.len];
}

fn wordsAsU32Mut(words: []i32) []u32 {
    return @as([*]u32, @ptrCast(words.ptr))[0..words.len];
}

fn f16AsBits(values: []const f16) []const u16 {
    return @as([*]const u16, @ptrCast(values.ptr))[0..values.len];
}

fn totalPackedWords(cols: usize, row_nbits: []const u8) !usize {
    var total: usize = 0;
    for (row_nbits) |nb| {
        if (!isQuantNbits(nb)) return error.UnsupportedRowTableNbits;
        const wr = try rowWordsV5(cols, nb);
        total = std.math.add(usize, total, wr) catch return error.InvalidRowCodesLength;
    }
    return total;
}

/// Quantize a row-major `[rows, cols]` table into unrotated `int8row`
/// (`row_i8`, `row_scale_f16`), matching `quantize_row_table_int8_v5`.
pub fn quantizeRowTableInt8(
    allocator: std.mem.Allocator,
    w: []const f32,
    rows: usize,
    cols: usize,
) !OwnedRowTable {
    if (cols == 0) return error.InvalidRowTableShape;
    const n = std.math.mul(usize, rows, cols) catch return error.InvalidRowTableShape;
    if (w.len != n) return error.InvalidRowTableShape;

    const row_i8 = try allocator.alloc(i8, n);
    errdefer allocator.free(row_i8);
    const row_scale = try allocator.alloc(f16, rows);
    errdefer allocator.free(row_scale);

    const min_normal_h: f16 = @floatCast(FP16_MIN_NORMAL);

    for (0..rows) |r| {
        const row = w[r * cols ..][0..cols];
        const dst = row_i8[r * cols ..][0..cols];
        const raw_sc: f32 = kir.rowAmax(row) / 127.0;
        var underflow = !std.math.isFinite(raw_sc) or raw_sc < FP16_MIN_NORMAL;
        var sc_h: f16 = undefined;

        if (!underflow) {
            const clamped: f32 = @min(raw_sc, FP16_MAX);
            sc_h = @floatCast(clamped);
            const sc_f: f32 = @floatCast(sc_h);
            var non_finite = false;
            for (row, dst) |x, *q| {
                if (!std.math.isFinite(x)) {
                    non_finite = true;
                    break;
                }
                q.* = kir.quantizeInt8(x / sc_f, 1.0);
            }
            if (non_finite) underflow = true;
        }
        if (underflow) {
            sc_h = min_normal_h;
            @memset(dst, 0);
        }
        row_scale[r] = sc_h;
    }

    return .{
        .mode = .int8row,
        .rows = rows,
        .cols = cols,
        .row_i8 = row_i8,
        .row_scale_f16 = row_scale,
    };
}

fn bucketize(value: f32, bounds: []const f32) u8 {
    if (std.math.isNan(value)) return @intCast(bounds.len);
    var lo: usize = 0;
    var hi: usize = bounds.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (bounds[mid] < value) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return @intCast(lo);
}

/// Quantize a row-major `[rows, cols]` table (`cols % 32 == 0`) into unrotated
/// `packedrow` (`row_codes`, `row_nbits`, `row_scale_f32`), matching
/// `quantize_row_table_packed_v5`.
pub fn quantizeRowTablePacked(
    allocator: std.mem.Allocator,
    w: []const f32,
    rows: usize,
    cols: usize,
    opts: PackedRowOptions,
) !OwnedRowTable {
    if (!isQuantNbits(opts.nbits)) return error.UnsupportedRowTableNbits;
    const spec = try codebookSpec(opts.nbits, opts.codebook);
    if (cols == 0 or cols % 32 != 0) return error.InvalidRowTableShape;
    const n = std.math.mul(usize, rows, cols) catch return error.InvalidRowTableShape;
    if (w.len != n) return error.InvalidRowTableShape;

    const wr = try rowWordsV5(cols, opts.nbits);
    const total_words = std.math.mul(usize, rows, wr) catch return error.InvalidRowTableShape;

    const codes = try allocator.alloc(u8, n);
    defer allocator.free(codes);
    const row_scale = try allocator.alloc(f32, rows);
    errdefer allocator.free(row_scale);
    const row_codes = try allocator.alloc(i32, total_words);
    errdefer allocator.free(row_codes);
    const row_nbits = try allocator.alloc(u8, rows);
    errdefer allocator.free(row_nbits);
    @memset(row_nbits, opts.nbits);

    const cb = spec.levels;
    if (cb.len < 2 or cb.len > 16) return error.InvalidCodebookTable;
    var bounds: [15]f32 = undefined;
    const n_bounds = cb.len - 1;
    for (0..n_bounds) |i| {
        const lo: f32 = @floatFromInt(cb[i]);
        const hi: f32 = @floatFromInt(cb[i + 1]);
        bounds[i] = 0.5 * (lo + hi);
    }
    const bounds_slice = bounds[0..n_bounds];
    const ratio: f32 = spec.max_abs / 127.0;

    for (0..rows) |r| {
        const row = w[r * cols ..][0..cols];
        const row_code = codes[r * cols ..][0..cols];
        var sc: f32 = kir.rowRms(row) * ratio;
        if (sc < 0.0) sc = 0.0;

        for (row_code, row) |*code, x| {
            code.* = bucketize(x / @max(sc, 1e-30), bounds_slice);
        }
        for (0..opts.ls_steps) |_| {
            var den64: f64 = 0.0;
            var num64: f64 = 0.0;
            for (row_code, row) |code, x| {
                const level: f32 = @floatFromInt(cb[code]);
                den64 += @as(f64, level) * @as(f64, level);
                num64 += @as(f64, x) * @as(f64, level);
            }
            const den: f32 = @floatCast(den64);
            var sc_new: f32 = sc;
            if (den > 1e-30) {
                const num: f32 = @floatCast(num64);
                sc_new = num / @max(den, 1e-30);
            }
            if (sc_new > 0.0) sc = sc_new;
            const sc_safe: f32 = @max(sc, 1e-30);
            for (row_code, row) |*code, x| {
                code.* = bucketize(x / sc_safe, bounds_slice);
            }
        }
        if (sc <= 0.0) {
            @memset(row_code, 0);
            row_scale[r] = 0.0;
        } else {
            row_scale[r] = sc;
        }
    }

    if (rows != 0) {
        try hi2v5.packCodesV5(codes, opts.nbits, wordsAsU32Mut(row_codes));
    }

    return .{
        .mode = .packedrow,
        .rows = rows,
        .cols = cols,
        .row_scale_f32 = row_scale,
        .row_codes = row_codes,
        .row_nbits = row_nbits,
        .codebook = opts.codebook,
    };
}

/// Effective per-row codebook: optional `cb{nb}_i8` override, else canonical.
pub fn effectiveCodebook(t: HI2V5RowTable, nbits: u8) ![]const i8 {
    if (t.codebook_tables) |tables| {
        if (tables.get(nbits)) |cb| {
            if (cb.len != try codebookLen(nbits)) return error.InvalidCodebookTable;
            return cb;
        }
    }
    return codebookI8(nbits, t.codebook);
}

fn decodePackedRowInto(
    t: HI2V5RowTable,
    row_i: usize,
    row_scale: f32,
    words: []const i32,
    scratch_codes: []u8,
    out_row: []f32,
) !void {
    const nb = t.row_nbits.?[row_i];
    if (!isQuantNbits(nb)) return error.UnsupportedRowTableNbits;
    const cb = try effectiveCodebook(t, nb);
    try hi2v5.unpackCodesV5(wordsAsU32(words), nb, scratch_codes);
    for (scratch_codes, out_row) |code, *v| {
        v.* = @as(f32, @floatFromInt(cb[code])) * row_scale;
    }
}

/// Reconstruct the full row table as row-major `[rows, cols]` `float32`.
pub fn dequantizeRowTable(
    allocator: std.mem.Allocator,
    t: HI2V5RowTable,
) ![]f32 {
    const n = std.math.mul(usize, t.rows, t.cols) catch return error.InvalidRowTableShape;
    switch (t.mode) {
        .none => return error.UnsupportedRowTableMode,
        .int8row => {
            const row_i8 = t.row_i8 orelse return error.MissingRowTableField;
            const scales = t.row_scale_f16 orelse return error.MissingRowTableField;
            if (row_i8.len != n or scales.len != t.rows) return error.InvalidRowTableTensor;
            const out = try allocator.alloc(f32, n);
            errdefer allocator.free(out);
            const scale_bits = f16AsBits(scales);
            for (0..t.rows) |r| {
                try hi2v5.dequantInt8RowSlice(
                    row_i8,
                    scale_bits,
                    t.cols,
                    r,
                    out[r * t.cols ..][0..t.cols],
                );
            }
            return out;
        },
        .packedrow => {
            const row_codes = t.row_codes orelse return error.MissingRowTableField;
            const row_nbits = t.row_nbits orelse return error.MissingRowTableField;
            const scales = t.row_scale_f32 orelse return error.MissingRowTableField;
            if (row_nbits.len != t.rows or scales.len != t.rows) return error.InvalidRowTableTensor;
            if (t.cols == 0) return error.InvalidRowTableShape;
            const expected_words = try totalPackedWords(t.cols, row_nbits);
            if (row_codes.len != expected_words) return error.InvalidRowCodesLength;

            const out = try allocator.alloc(f32, n);
            errdefer allocator.free(out);
            const scratch = try allocator.alloc(u8, t.cols);
            defer allocator.free(scratch);
            var off: usize = 0;
            for (0..t.rows) |r| {
                const wr = try rowWordsV5(t.cols, row_nbits[r]);
                try decodePackedRowInto(
                    t,
                    r,
                    scales[r],
                    row_codes[off..][0..wr],
                    scratch,
                    out[r * t.cols ..][0..t.cols],
                );
                off += wr;
            }
            return out;
        },
    }
}

/// Decode only the rows selected by `indices` into row-major `[indices.len, cols]`.
pub fn gatherRowTable(
    allocator: std.mem.Allocator,
    t: HI2V5RowTable,
    indices: []const usize,
) ![]f32 {
    const n = std.math.mul(usize, indices.len, t.cols) catch return error.InvalidRowTableShape;
    switch (t.mode) {
        .none => return error.UnsupportedRowTableMode,
        .int8row => {
            const row_i8 = t.row_i8 orelse return error.MissingRowTableField;
            const scales = t.row_scale_f16 orelse return error.MissingRowTableField;
            const full_n = std.math.mul(usize, t.rows, t.cols) catch return error.InvalidRowTableShape;
            if (row_i8.len != full_n or scales.len != t.rows) return error.InvalidRowTableTensor;
            const out = try allocator.alloc(f32, n);
            errdefer allocator.free(out);
            const scale_bits = f16AsBits(scales);
            for (indices, 0..) |row_i, k| {
                if (row_i >= t.rows) return error.RowIndexOutOfBounds;
                try hi2v5.dequantInt8RowSlice(
                    row_i8,
                    scale_bits,
                    t.cols,
                    row_i,
                    out[k * t.cols ..][0..t.cols],
                );
            }
            return out;
        },
        .packedrow => {
            const row_codes = t.row_codes orelse return error.MissingRowTableField;
            const row_nbits = t.row_nbits orelse return error.MissingRowTableField;
            const scales = t.row_scale_f32 orelse return error.MissingRowTableField;
            if (row_nbits.len != t.rows or scales.len != t.rows) return error.InvalidRowTableTensor;
            if (t.cols == 0) return error.InvalidRowTableShape;
            const expected_words = try totalPackedWords(t.cols, row_nbits);
            if (row_codes.len != expected_words) return error.InvalidRowCodesLength;

            const out = try allocator.alloc(f32, n);
            errdefer allocator.free(out);

            var uniform = true;
            if (t.rows > 0) {
                const first = row_nbits[0];
                for (row_nbits[1..]) |nb| {
                    if (nb != first) {
                        uniform = false;
                        break;
                    }
                }
            }
            if (uniform and t.rows > 0) {
                const nb = row_nbits[0];
                const wr = try rowWordsV5(t.cols, nb);
                const scratch = try allocator.alloc(u8, t.cols);
                defer allocator.free(scratch);
                for (indices, 0..) |row_i, k| {
                    if (row_i >= t.rows) return error.RowIndexOutOfBounds;
                    const start = row_i * wr;
                    try decodePackedRowInto(
                        t,
                        row_i,
                        scales[row_i],
                        row_codes[start..][0..wr],
                        scratch,
                        out[k * t.cols ..][0..t.cols],
                    );
                }
                return out;
            }

            const full = try dequantizeRowTable(allocator, t);
            defer allocator.free(full);
            for (indices, 0..) |row_i, k| {
                if (row_i >= t.rows) return error.RowIndexOutOfBounds;
                @memcpy(
                    out[k * t.cols ..][0..t.cols],
                    full[row_i * t.cols ..][0..t.cols],
                );
            }
            return out;
        },
    }
}

// ---------------------------------------------------------------------------
// Checkpoint write views and export manifest metadata
// ---------------------------------------------------------------------------

fn appendRowTableTensor(
    allocator: std.mem.Allocator,
    list: *std.ArrayList(RowTableTensor),
    base: []const u8,
    field: RowTableField,
    shape: TensorShape,
    data: TensorData,
) !void {
    const name = try rowTableTensorName(allocator, base, field);
    errdefer allocator.free(name);
    const n = shape.numel() orelse return error.InvalidTensorShape;
    if (n != data.len()) return error.InvalidTensorBytes;
    try list.append(allocator, .{
        .field = field,
        .name = name,
        .shape = shape,
        .data = data,
    });
}

/// Build the v5 row-table tensor set with `base.hi2v5_*` names, matching
/// `to_row_table_tensors_v5`. Tensor data slices borrow from `t`.
pub fn toRowTableTensors(
    allocator: std.mem.Allocator,
    t: HI2V5RowTable,
    base: []const u8,
) ![]RowTableTensor {
    var list: std.ArrayList(RowTableTensor) = .empty;
    errdefer {
        for (list.items) |entry| allocator.free(entry.name);
        list.deinit(allocator);
    }

    switch (t.mode) {
        .none => return error.UnsupportedRowTableMode,
        .int8row => {
            const row_i8 = t.row_i8 orelse return error.MissingRowTableField;
            const scales = t.row_scale_f16 orelse return error.MissingRowTableField;
            try appendRowTableTensor(
                allocator,
                &list,
                base,
                .row_i8,
                TensorShape.init2(t.rows, t.cols),
                TensorData{ .i8 = row_i8 },
            );
            try appendRowTableTensor(
                allocator,
                &list,
                base,
                .row_scale,
                TensorShape.init1(t.rows),
                TensorData{ .f16 = scales },
            );
        },
        .packedrow => {
            const row_codes = t.row_codes orelse return error.MissingRowTableField;
            const row_nbits = t.row_nbits orelse return error.MissingRowTableField;
            const scales = t.row_scale_f32 orelse return error.MissingRowTableField;
            if (row_nbits.len != t.rows or scales.len != t.rows) {
                return error.InvalidRowTableTensor;
            }
            const expected_words = try totalPackedWords(t.cols, row_nbits);
            if (row_codes.len != expected_words) return error.InvalidRowCodesLength;

            try appendRowTableTensor(
                allocator,
                &list,
                base,
                .row_codes,
                TensorShape.init1(row_codes.len),
                TensorData{ .i32 = row_codes },
            );
            try appendRowTableTensor(
                allocator,
                &list,
                base,
                .row_nbits,
                TensorShape.init1(t.rows),
                TensorData{ .u8 = row_nbits },
            );
            try appendRowTableTensor(
                allocator,
                &list,
                base,
                .row_scale,
                TensorShape.init1(t.rows),
                TensorData{ .f32 = scales },
            );
            if (t.codebook_tables) |tables| {
                if (tables.cb2) |cb| {
                    try validateCodebookLen(cb, 2);
                    try appendRowTableTensor(
                        allocator,
                        &list,
                        base,
                        .cb2_i8,
                        TensorShape.init1(4),
                        TensorData{ .i8 = cb },
                    );
                }
                if (tables.cb3) |cb| {
                    try validateCodebookLen(cb, 3);
                    try appendRowTableTensor(
                        allocator,
                        &list,
                        base,
                        .cb3_i8,
                        TensorShape.init1(8),
                        TensorData{ .i8 = cb },
                    );
                }
                if (tables.cb4) |cb| {
                    try validateCodebookLen(cb, 4);
                    try appendRowTableTensor(
                        allocator,
                        &list,
                        base,
                        .cb4_i8,
                        TensorShape.init1(16),
                        TensorData{ .i8 = cb },
                    );
                }
            }
        },
    }

    return try list.toOwnedSlice(allocator);
}

fn validateCodebookLen(cb: []const i8, nbits: u8) !void {
    if (cb.len != try codebookLen(nbits)) return error.InvalidCodebookTable;
}

pub fn freeRowTableTensors(
    allocator: std.mem.Allocator,
    tensors: []RowTableTensor,
) void {
    for (tensors) |entry| allocator.free(entry.name);
    allocator.free(tensors);
}

pub const RowTableManifest = struct {
    format_version: []const u8,
    key: []u8,
    base: []u8,
    mode: RowTableMode,
    shape: [2]usize,
    tensors: []RowTableTensor,
    total_bytes: u64,
    bpw: f64,

    pub fn deinit(self: *RowTableManifest, allocator: std.mem.Allocator) void {
        freeRowTableTensors(allocator, self.tensors);
        allocator.free(self.key);
        allocator.free(self.base);
    }

    pub fn tensorByField(
        self: *const RowTableManifest,
        field: RowTableField,
    ) ?*const RowTableTensor {
        for (self.tensors) |*entry| {
            if (entry.field == field) return entry;
        }
        return null;
    }
};

/// Export/checkpoint metadata for one v5 row table embedded in a v6 checkpoint.
/// Tensor payload slices borrow from `t`; names and metadata are owned.
pub fn buildRowTableManifest(
    allocator: std.mem.Allocator,
    t: HI2V5RowTable,
    key: []const u8,
    base: []const u8,
) !RowTableManifest {
    const tensors = try toRowTableTensors(allocator, t, base);
    errdefer freeRowTableTensors(allocator, tensors);
    const key_owned = try allocator.dupe(u8, key);
    errdefer allocator.free(key_owned);
    const base_owned = try allocator.dupe(u8, base);
    errdefer allocator.free(base_owned);

    var total_bytes: u64 = 0;
    for (tensors) |entry| {
        total_bytes = std.math.add(
            u64,
            total_bytes,
            @intCast(entry.nbytes()),
        ) catch return error.InvalidTensorBytes;
    }
    const elems = std.math.mul(usize, t.rows, t.cols) catch return error.InvalidRowTableShape;
    const denom: f64 = @floatFromInt(if (elems == 0) 1 else elems);
    const bpw = 8.0 * @as(f64, @floatFromInt(total_bytes)) / denom;

    return .{
        .format_version = FORMAT_VERSION_V50,
        .key = key_owned,
        .base = base_owned,
        .mode = t.mode,
        .shape = t.shape(),
        .tensors = tensors,
        .total_bytes = total_bytes,
        .bpw = bpw,
    };
}

fn findNamedTensor(
    tensors: []const NamedTensor,
    base: []const u8,
    field: RowTableField,
) !?NamedTensor {
    var found: ?NamedTensor = null;
    for (tensors) |entry| {
        const parsed = parseRowTableTensorName(entry.name) orelse continue;
        if (parsed.field != field) continue;
        if (!std.mem.eql(u8, parsed.base, base)) continue;
        if (found != null) return error.DuplicateRowTableField;
        found = entry;
    }
    if (found) |entry| try entry.validate();
    return found;
}

pub const ParseOptions = struct {
    codebook: []const u8 = CODEBOOK_GAUSS_LM_I8,
};

/// Read a v5 row table from checkpoint tensor views (`base.hi2v5_*`),
/// matching `from_row_table_tensors_v5` incl. int8row/codebook validation.
pub fn fromRowTableTensors(
    tensors: []const NamedTensor,
    base: []const u8,
    opts: ParseOptions,
) !HI2V5RowTable {
    if (base.len == 0) return error.InvalidRowTableBaseName;

    if (try findNamedTensor(tensors, base, .row_i8)) |ri8_t| {
        if (ri8_t.data != .i8) return error.InvalidRowTableTensorDtype;
        if (ri8_t.shape.ndim != 2) return error.InvalidRowTableTensorShape;
        const rows = ri8_t.shape.dims[0];
        const cols = ri8_t.shape.dims[1];
        const scale_t = (try findNamedTensor(tensors, base, .row_scale)) orelse
            return error.MissingRowTableField;
        if (scale_t.data != .f16) return error.InvalidRowTableTensorDtype;
        if (scale_t.shape.ndim != 1 or scale_t.shape.dims[0] != rows) {
            return error.InvalidRowTableTensorShape;
        }
        const row_i8 = ri8_t.data.i8;
        const row_scale = scale_t.data.f16;
        for (row_i8) |q| {
            if (q < -127) return error.ForbiddenInt8RowCode;
        }
        for (row_scale) |s| {
            const sc: f32 = @floatCast(s);
            if (!std.math.isFinite(sc) or sc <= 0.0) return error.InvalidRowScale;
        }
        return .{
            .mode = .int8row,
            .rows = rows,
            .cols = cols,
            .row_scale_f16 = row_scale,
            .row_i8 = row_i8,
            .codebook = opts.codebook,
        };
    }

    if (try findNamedTensor(tensors, base, .row_codes)) |rc_t| {
        if (rc_t.data != .i32) return error.InvalidRowTableTensorDtype;
        const rnb_t = (try findNamedTensor(tensors, base, .row_nbits)) orelse
            return error.MissingRowTableField;
        if (rnb_t.data != .u8) return error.InvalidRowTableTensorDtype;
        if (rnb_t.shape.ndim != 1) return error.InvalidRowTableTensorShape;
        const rows = rnb_t.shape.dims[0];
        if (rows == 0) return error.InvalidPackedRowMetadata;
        const row_nbits = rnb_t.data.u8;
        if (row_nbits.len != rows) return error.InvalidRowTableTensorShape;

        const scale_t = (try findNamedTensor(tensors, base, .row_scale)) orelse
            return error.MissingRowTableField;
        if (scale_t.data != .f32) return error.InvalidRowTableTensorDtype;
        if (scale_t.shape.ndim != 1 or scale_t.shape.dims[0] != rows) {
            return error.InvalidRowTableTensorShape;
        }
        const row_scale = scale_t.data.f32;
        const row_codes = rc_t.data.i32;

        var uniform = true;
        var first_nb: u8 = row_nbits[0];
        for (row_nbits, 0..) |nb, i| {
            if (!isQuantNbits(nb)) return error.UnsupportedRowTableNbits;
            if (i == 0) {
                first_nb = nb;
            } else if (nb != first_nb) {
                uniform = false;
            }
        }

        var cols: usize = undefined;
        if (uniform) {
            if (row_codes.len % rows != 0) return error.InvalidPackedRowMetadata;
            const wr = row_codes.len / rows;
            const scaled = std.math.mul(usize, wr, 32) catch
                return error.InvalidPackedRowMetadata;
            cols = scaled / first_nb;
            const expected_wr = rowWordsV5(cols, first_nb) catch
                return error.InvalidPackedRowMetadata;
            if (expected_wr != wr) return error.InvalidPackedRowMetadata;
        } else {
            var unit_sum: usize = 0;
            for (row_nbits) |nb| {
                const w32 = rowWordsV5(32, nb) catch
                    return error.InvalidPackedRowMetadata;
                unit_sum = std.math.add(usize, unit_sum, w32) catch
                    return error.InvalidPackedRowMetadata;
            }
            if (unit_sum == 0 or row_codes.len % unit_sum != 0) {
                return error.InvalidPackedRowMetadata;
            }
            cols = 32 * (row_codes.len / unit_sum);
            if (cols == 0) return error.InvalidPackedRowMetadata;
        }
        const expected_words = totalPackedWords(cols, row_nbits) catch
            return error.InvalidPackedRowMetadata;
        if (expected_words != row_codes.len) return error.InvalidPackedRowMetadata;

        var tables = CodebookTables{};
        var has_tables = false;
        if (try findNamedTensor(tensors, base, .cb2_i8)) |cb_t| {
            try expectCodebookTensor(cb_t, 2);
            tables.cb2 = cb_t.data.i8;
            has_tables = true;
        }
        if (try findNamedTensor(tensors, base, .cb3_i8)) |cb_t| {
            try expectCodebookTensor(cb_t, 3);
            tables.cb3 = cb_t.data.i8;
            has_tables = true;
        }
        if (try findNamedTensor(tensors, base, .cb4_i8)) |cb_t| {
            try expectCodebookTensor(cb_t, 4);
            tables.cb4 = cb_t.data.i8;
            has_tables = true;
        }

        return .{
            .mode = .packedrow,
            .rows = rows,
            .cols = cols,
            .row_scale_f32 = row_scale,
            .row_codes = row_codes,
            .row_nbits = row_nbits,
            .codebook = opts.codebook,
            .codebook_tables = if (has_tables) tables else null,
        };
    }

    return error.MissingRowTableFields;
}

fn expectCodebookTensor(t: NamedTensor, nbits: u8) !void {
    if (t.data != .i8) return error.InvalidRowTableTensorDtype;
    if (t.shape.ndim != 1) return error.InvalidRowTableTensorShape;
    if (t.shape.dims[0] != try codebookLen(nbits)) {
        return error.InvalidCodebookTable;
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn fillTestMatrix(buf: []f32, rows: usize, cols: usize) void {
    for (0..rows) |r| {
        for (0..cols) |c| {
            const idx = r * cols + c;
            const raw: i32 = @intCast((idx * 37 + r * 11) % 257);
            buf[idx] = (@as(f32, @floatFromInt(raw)) - 128.0) / 64.0;
        }
    }
}

fn expectRowsEqual(
    full: []const f32,
    gathered: []const f32,
    cols: usize,
    indices: []const usize,
) !void {
    for (indices, 0..) |row_i, k| {
        try std.testing.expectEqualSlices(
            f32,
            full[row_i * cols ..][0..cols],
            gathered[k * cols ..][0..cols],
        );
    }
}

test "v5 row-table codec table matches reference values" {
    try std.testing.expectEqualStrings("5.0", FORMAT_VERSION_V50);
    try std.testing.expectEqualStrings("hi2", QUANT_METHOD_V5);
    try std.testing.expectEqualStrings("hi2v5_", TENSOR_PREFIX_V5);
    try std.testing.expectEqual(@as(usize, 64), ROW_GROUP_V5);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 2, 3, 4 }, &QUANT_NBITS_V5);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 2, 3, 4, 8 }, &SUPPORTED_NBITS_V5);
    try std.testing.expectEqualStrings("int8row", ROW_TABLE_MODES_V5[1]);
    try std.testing.expectEqualStrings("packedrow", ROW_TABLE_MODES_V5[2]);
    try std.testing.expectEqualStrings("gauss_lm_i8", CODEBOOKS_V5[0]);

    try std.testing.expectEqualSlices(i8, &[_]i8{ -127, -38, 38, 127 }, &GAUSS_LM_I8_2);
    try std.testing.expectEqualSlices(
        i8,
        &[_]i8{ -127, -79, -45, -14, 14, 45, 79, 127 },
        &GAUSS_LM_I8_3,
    );
    try std.testing.expectEqualSlices(
        i8,
        &[_]i8{
            -127, -96, -75, -58, -44, -31, -18, -6,
            6,    18,  31,  44,  58,  75,  96,  127,
        },
        &GAUSS_LM_I8_4,
    );
    try std.testing.expectEqualSlices(i8, &GAUSS_LM_I8_2, try codebookI8(2, "gauss_lm_i8"));
    try std.testing.expectEqualSlices(i8, &GAUSS_LM_I8_3, try codebookI8(3, "gauss_lm_i8"));
    try std.testing.expectEqualSlices(i8, &GAUSS_LM_I8_4, try codebookI8(4, "gauss_lm_i8"));
    try std.testing.expectApproxEqAbs(@as(f32, 1.510742), try codebookMaxAbs(2), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.152344), try codebookMaxAbs(3), 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.732422), try codebookMaxAbs(4), 1e-6);
    try std.testing.expectError(error.UnsupportedCodebookNbits, codebookI8(8, "gauss_lm_i8"));
    try std.testing.expectError(error.UnsupportedCodebook, codebookI8(2, "other"));

    try std.testing.expectEqual(@as(usize, 1), try rowWordsV5(16, 2));
    try std.testing.expectEqual(@as(usize, 12), try rowWordsV5(128, 3));
    try std.testing.expectEqual(@as(usize, 16), try rowWordsV5(128, 4));
    try std.testing.expectEqual(@as(usize, 32), try rowWordsV5(128, 8));
}

test "v5 row-table encode/decode parity uses shared normative codebooks" {
    const allocator = std.testing.allocator;
    const cols: usize = 32;

    {
        const rows: usize = 2;
        var w: [rows * cols]f32 = @splat(0.0);
        w[0] = -63.5;
        w[1] = 63.5;
        w[cols] = -127.0;
        w[cols + 1] = 127.0;

        var owned = try quantizeRowTableInt8(allocator, &w, rows, cols);
        defer owned.deinit(allocator);
        try std.testing.expectEqual(@as(f32, 0.5), @as(f32, @floatCast(owned.row_scale_f16.?[0])));
        try std.testing.expectEqual(@as(f32, 1.0), @as(f32, @floatCast(owned.row_scale_f16.?[1])));
        const full = try dequantizeRowTable(allocator, owned.view());
        defer allocator.free(full);
        try std.testing.expectEqualSlices(f32, &w, full);
        const indices = [_]usize{ 1, 0 };
        const gathered = try gatherRowTable(allocator, owned.view(), &indices);
        defer allocator.free(gathered);
        try expectRowsEqual(full, gathered, cols, &indices);
    }

    const explicit_cb2 = [_]i8{ -127, -38, 38, 127 };
    const explicit_cb3 = [_]i8{ -127, -79, -45, -14, 14, 45, 79, 127 };
    const explicit_cb4 = [_]i8{
        -127, -96, -75, -58, -44, -31, -18, -6,
        6,    18,  31,  44,  58,  75,  96,  127,
    };

    for ([_]u8{ 2, 3, 4 }) |nb| {
        const explicit_cb: []const i8 = switch (nb) {
            2 => &explicit_cb2,
            3 => &explicit_cb3,
            4 => &explicit_cb4,
            else => unreachable,
        };
        try std.testing.expectEqualSlices(i8, explicit_cb, try codebookI8(nb, CODEBOOK_GAUSS_LM_I8));

        var hand_words: [4]i32 = undefined;
        const wr = try rowWordsV5(cols, nb);
        var hand_codes: [cols]u8 = undefined;
        for (&hand_codes, 0..) |*code, c| code.* = @intCast(c % explicit_cb.len);
        try packCodesV5(&hand_codes, nb, wordsAsU32Mut(hand_words[0..wr]));
        const hand_scale = [_]f32{0.5};
        const hand_nbits = [_]u8{nb};
        const hand_rt = HI2V5RowTable{
            .mode = .packedrow,
            .rows = 1,
            .cols = cols,
            .row_scale_f32 = &hand_scale,
            .row_codes = hand_words[0..wr],
            .row_nbits = &hand_nbits,
        };
        const hand_decoded = try dequantizeRowTable(allocator, hand_rt);
        defer allocator.free(hand_decoded);
        for (hand_decoded, hand_codes) |got, code| {
            const want = @as(f32, @floatFromInt(explicit_cb[code])) * hand_scale[0];
            try std.testing.expectEqual(want, got);
        }

        var w: [cols]f32 = undefined;
        for (&w, 0..) |*v, c| {
            const level: f32 = @floatFromInt(explicit_cb[c % explicit_cb.len]);
            v.* = level * 0.25 + @as(f32, @floatFromInt(@as(i32, @intCast(c)) - 16)) * 0.01;
        }
        var owned = try quantizeRowTablePacked(allocator, &w, 1, cols, .{ .nbits = nb });
        defer owned.deinit(allocator);
        const decoded = try dequantizeRowTable(allocator, owned.view());
        defer allocator.free(decoded);
        var unpacked: [cols]u8 = undefined;
        try unpackCodesV5(wordsAsU32(owned.row_codes.?), nb, &unpacked);
        for (decoded, unpacked) |got, code| {
            const want = @as(f32, @floatFromInt(explicit_cb[code])) * owned.row_scale_f32.?[0];
            try std.testing.expectEqual(want, got);
        }
    }
}

test "v5 int8row encode/decode round-trip and underflow guard" {
    const allocator = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 128;
    var w: [rows * cols]f32 = undefined;
    fillTestMatrix(&w, rows, cols);
    @memset(w[0..cols], 0.0);
    @memset(w[cols .. 2 * cols], 1e-10);

    var owned = try quantizeRowTableInt8(allocator, &w, rows, cols);
    defer owned.deinit(allocator);
    try std.testing.expect(owned.mode == .int8row);
    try std.testing.expectEqual(@as(usize, rows * cols), owned.row_i8.?.len);
    try std.testing.expectEqual(@as(usize, rows), owned.row_scale_f16.?.len);

    const min_normal_bits: u16 = @bitCast(@as(f16, @floatCast(FP16_MIN_NORMAL)));
    for (owned.row_i8.?[0..cols], owned.row_i8.?[cols .. 2 * cols]) |q0, q1| {
        try std.testing.expectEqual(@as(i8, 0), q0);
        try std.testing.expectEqual(@as(i8, 0), q1);
    }
    try std.testing.expectEqual(min_normal_bits, @as(u16, @bitCast(owned.row_scale_f16.?[0])));
    try std.testing.expectEqual(min_normal_bits, @as(u16, @bitCast(owned.row_scale_f16.?[1])));

    const rt = owned.view();
    const full = try dequantizeRowTable(allocator, rt);
    defer allocator.free(full);
    const indices = [_]usize{ 0, 1, 5, 19 };
    const gathered = try gatherRowTable(allocator, rt, &indices);
    defer allocator.free(gathered);
    try expectRowsEqual(full, gathered, cols, &indices);
    for ([_]usize{ 0, 1 }) |row_i| {
        for (full[row_i * cols ..][0..cols]) |v| {
            try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-6);
        }
    }

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (w[2 * cols ..], full[2 * cols ..]) |ref, got| {
        const d = @as(f64, got) - @as(f64, ref);
        err_sq += d * d;
        ref_sq += @as(f64, ref) * @as(f64, ref);
    }
    try std.testing.expect(err_sq / ref_sq < 1e-4);

    var manifest = try buildRowTableManifest(
        allocator,
        rt,
        "ple.shard_0.weight",
        "ple.shard_0",
    );
    defer manifest.deinit(allocator);
    try std.testing.expectEqualStrings(FORMAT_VERSION_V50, manifest.format_version);
    try std.testing.expectEqualStrings("ple.shard_0.weight", manifest.key);
    try std.testing.expectEqualStrings("ple.shard_0", manifest.base);
    try std.testing.expect(manifest.mode == .int8row);
    try std.testing.expectEqual(@as(usize, 2), manifest.tensors.len);
    try std.testing.expectEqualStrings(
        "ple.shard_0.hi2v5_row_i8",
        manifest.tensors[0].name,
    );
    try std.testing.expect(manifest.tensors[0].dtype() == .i8);
    try std.testing.expectEqual(@as(usize, rows * cols), manifest.tensors[0].nbytes());
    try std.testing.expectEqualStrings(
        "ple.shard_0.hi2v5_row_scale",
        manifest.tensors[1].name,
    );
    try std.testing.expect(manifest.tensors[1].dtype() == .f16);
    try std.testing.expectEqual(@as(usize, rows * 2), manifest.tensors[1].nbytes());
    try std.testing.expectEqual(
        @as(u64, rows * cols + rows * 2),
        manifest.total_bytes,
    );
    try std.testing.expectApproxEqAbs(
        @as(f64, 8.0 * @as(f64, @floatFromInt(rows * cols + rows * 2)) /
            @as(f64, @floatFromInt(rows * cols))),
        manifest.bpw,
        1e-9,
    );

    var named: [2]NamedTensor = undefined;
    for (manifest.tensors, 0..) |entry, i| named[i] = entry.asNamedTensor();
    const parsed = try fromRowTableTensors(&named, "ple.shard_0", .{});
    try std.testing.expect(parsed.mode == .int8row);
    try std.testing.expectEqual(@as(usize, rows), parsed.rows);
    try std.testing.expectEqual(@as(usize, cols), parsed.cols);
    const parsed_full = try dequantizeRowTable(allocator, parsed);
    defer allocator.free(parsed_full);
    try std.testing.expectEqualSlices(f32, full, parsed_full);
    const parsed_gathered = try gatherRowTable(allocator, parsed, &indices);
    defer allocator.free(parsed_gathered);
    try std.testing.expectEqualSlices(f32, gathered, parsed_gathered);
}

test "v5 packedrow encode/decode round-trip, naming and codebook overrides" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    var w: [rows * cols]f32 = undefined;
    fillTestMatrix(&w, rows, cols);
    @memset(w[0..cols], 0.0);

    var owned = try quantizeRowTablePacked(allocator, &w, rows, cols, .{ .nbits = 3 });
    defer owned.deinit(allocator);
    try std.testing.expect(owned.mode == .packedrow);
    const wr = try rowWordsV5(cols, 3);
    try std.testing.expectEqual(@as(usize, rows * wr), owned.row_codes.?.len);
    try std.testing.expectEqual(@as(usize, rows), owned.row_nbits.?.len);
    for (owned.row_nbits.?) |nb| try std.testing.expectEqual(@as(u8, 3), nb);
    try std.testing.expectEqual(@as(f32, 0.0), owned.row_scale_f32.?[0]);

    const rt = owned.view();
    const full = try dequantizeRowTable(allocator, rt);
    defer allocator.free(full);
    const indices = [_]usize{ 0, 1, 5, 15 };
    const gathered = try gatherRowTable(allocator, rt, &indices);
    defer allocator.free(gathered);
    try expectRowsEqual(full, gathered, cols, &indices);
    for (full[0..cols]) |v| try std.testing.expectApproxEqAbs(@as(f32, 0.0), v, 1e-6);

    var err_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (w[cols..], full[cols..]) |ref, got| {
        const d = @as(f64, got) - @as(f64, ref);
        err_sq += d * d;
        ref_sq += @as(f64, ref) * @as(f64, ref);
    }
    try std.testing.expect(err_sq / ref_sq < 0.05);

    var manifest = try buildRowTableManifest(
        allocator,
        rt,
        "emb_pr.weight",
        "emb_pr",
    );
    defer manifest.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), manifest.tensors.len);
    try std.testing.expectEqualStrings("emb_pr.hi2v5_row_codes", manifest.tensors[0].name);
    try std.testing.expect(manifest.tensors[0].dtype() == .i32);
    try std.testing.expectEqual(@as(usize, rows * wr), manifest.tensors[0].data.len());
    try std.testing.expectEqualStrings("emb_pr.hi2v5_row_nbits", manifest.tensors[1].name);
    try std.testing.expect(manifest.tensors[1].dtype() == .u8);
    try std.testing.expectEqualStrings("emb_pr.hi2v5_row_scale", manifest.tensors[2].name);
    try std.testing.expect(manifest.tensors[2].dtype() == .f32);
    const expected_bytes: u64 = @intCast(rows * wr * 4 + rows + rows * 4);
    try std.testing.expectEqual(expected_bytes, manifest.total_bytes);
    try std.testing.expectApproxEqAbs(
        @as(f64, 8.0 * @as(f64, @floatFromInt(expected_bytes)) /
            @as(f64, @floatFromInt(rows * cols))),
        manifest.bpw,
        1e-9,
    );

    var named: [3]NamedTensor = undefined;
    for (manifest.tensors, 0..) |entry, i| named[i] = entry.asNamedTensor();
    const parsed = try fromRowTableTensors(&named, "emb_pr", .{});
    try std.testing.expect(parsed.mode == .packedrow);
    try std.testing.expectEqual(@as(usize, rows), parsed.rows);
    try std.testing.expectEqual(@as(usize, cols), parsed.cols);
    const parsed_full = try dequantizeRowTable(allocator, parsed);
    defer allocator.free(parsed_full);
    try std.testing.expectEqualSlices(f32, full, parsed_full);
    const parsed_gathered = try gatherRowTable(allocator, parsed, &indices);
    defer allocator.free(parsed_gathered);
    try std.testing.expectEqualSlices(f32, gathered, parsed_gathered);

    // Optional cb3_i8 override round-trips through the checkpoint view.
    const custom_cb3 = [8]i8{ -126, -78, -44, -13, 13, 44, 78, 126 };
    var override = owned.view();
    override.codebook_tables = .{ .cb3 = &custom_cb3 };
    var override_manifest = try buildRowTableManifest(
        allocator,
        override,
        "emb_pr.weight",
        "emb_pr",
    );
    defer override_manifest.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 4), override_manifest.tensors.len);
    try std.testing.expectEqualStrings(
        "emb_pr.hi2v5_cb3_i8",
        override_manifest.tensors[3].name,
    );
    var override_named: [4]NamedTensor = undefined;
    for (override_manifest.tensors, 0..) |entry, i| {
        override_named[i] = entry.asNamedTensor();
    }
    const parsed_override = try fromRowTableTensors(&override_named, "emb_pr", .{});
    try std.testing.expect(parsed_override.codebook_tables != null);
    try std.testing.expectEqualSlices(
        i8,
        &custom_cb3,
        parsed_override.codebook_tables.?.cb3.?,
    );
    const override_full = try dequantizeRowTable(allocator, parsed_override);
    defer allocator.free(override_full);
    const override_gathered = try gatherRowTable(allocator, parsed_override, &indices);
    defer allocator.free(override_gathered);
    try expectRowsEqual(override_full, override_gathered, cols, &indices);
}

test "v5 packedrow heterogeneous row_nbits reads from checkpoint tensors" {
    const allocator = std.testing.allocator;
    const rows: usize = 4;
    const cols: usize = 32;
    const row_nbits = [rows]u8{ 2, 3, 4, 3 };
    const row_scale = [rows]f32{ 1.0, 0.5, 2.0, 1.5 };

    var total_words: usize = 0;
    for (row_nbits) |nb| total_words += try rowWordsV5(cols, nb);
    const row_codes = try allocator.alloc(i32, total_words);
    defer allocator.free(row_codes);
    var off: usize = 0;
    for (row_nbits, 0..) |nb, r| {
        const wr = try rowWordsV5(cols, nb);
        var codes: [cols]u8 = undefined;
        for (&codes, 0..) |*code, c| {
            code.* = @intCast((c + r * 3) % (@as(usize, 1) << @intCast(nb)));
        }
        try hi2v5.packCodesV5(&codes, nb, wordsAsU32Mut(row_codes[off..][0..wr]));
        off += wr;
    }

    const rt = HI2V5RowTable{
        .mode = .packedrow,
        .rows = rows,
        .cols = cols,
        .row_scale_f32 = &row_scale,
        .row_codes = row_codes,
        .row_nbits = &row_nbits,
    };
    const full = try dequantizeRowTable(allocator, rt);
    defer allocator.free(full);
    const indices = [_]usize{ 3, 0, 2 };
    const gathered = try gatherRowTable(allocator, rt, &indices);
    defer allocator.free(gathered);
    try expectRowsEqual(full, gathered, cols, &indices);

    var manifest = try buildRowTableManifest(allocator, rt, "tbl.weight", "tbl");
    defer manifest.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), manifest.tensors.len);
    var named: [3]NamedTensor = undefined;
    for (manifest.tensors, 0..) |entry, i| named[i] = entry.asNamedTensor();
    const parsed = try fromRowTableTensors(&named, "tbl", .{});
    try std.testing.expect(parsed.mode == .packedrow);
    try std.testing.expectEqual(@as(usize, rows), parsed.rows);
    try std.testing.expectEqual(@as(usize, cols), parsed.cols);
    const parsed_full = try dequantizeRowTable(allocator, parsed);
    defer allocator.free(parsed_full);
    try std.testing.expectEqualSlices(f32, full, parsed_full);
}

test "v5 row-table checkpoint naming and validation compatibility" {
    const allocator = std.testing.allocator;

    const row_i8_name = try rowTableTensorName(
        allocator,
        "model.embed_tokens",
        .row_i8,
    );
    defer allocator.free(row_i8_name);
    try std.testing.expectEqualStrings(
        "model.embed_tokens.hi2v5_row_i8",
        row_i8_name,
    );
    const parsed_i8 = parseRowTableTensorName(row_i8_name).?;
    try std.testing.expectEqualStrings("model.embed_tokens", parsed_i8.base);
    try std.testing.expect(parsed_i8.field == .row_i8);
    try std.testing.expectEqualStrings(
        "model.embed_tokens",
        rowTableBaseFromKey(row_i8_name).?,
    );
    try std.testing.expectEqualStrings(
        "model.embed_tokens",
        rowTableBaseFromKey("model.embed_tokens.hi2v5_row_codes").?,
    );
    try std.testing.expect(rowTableBaseFromKey("model.embed_tokens.hi2v5_row_scale") == null);
    try std.testing.expect(parseRowTableTensorName("model.embed_tokens.weight") == null);
    try std.testing.expect(parseRowTableTensorName(".hi2v5_row_i8") == null);
    try std.testing.expect(rowTableKind(&[_]RowTableField{ .row_i8, .row_scale }) == .int8row);
    try std.testing.expect(rowTableKind(&[_]RowTableField{ .row_codes, .row_nbits }) == .packedrow);
    try std.testing.expect(rowTableKind(&[_]RowTableField{.row_scale}) == null);
    try std.testing.expect(
        rowTableKind(&[_]RowTableField{ .row_codes, .row_i8 }) == .int8row,
    );

    // int8row input validation matches from_row_table_tensors_v5.
    const bad_i8 = [_]i8{ 1, -128, 3, 4 };
    const bad_scale = [_]f16{ @floatCast(1.0), @floatCast(1.0) };
    const bad_tensors = [_]NamedTensor{
        .{
            .name = "t.hi2v5_row_i8",
            .shape = TensorShape.init2(2, 2),
            .data = TensorData{ .i8 = &bad_i8 },
        },
        .{
            .name = "t.hi2v5_row_scale",
            .shape = TensorShape.init1(2),
            .data = TensorData{ .f16 = &bad_scale },
        },
    };
    try std.testing.expectError(
        error.ForbiddenInt8RowCode,
        fromRowTableTensors(&bad_tensors, "t", .{}),
    );

    const bad_scales = [_]f16{ @floatCast(0.0), @floatCast(1.0) };
    const bad_scale_tensors = [_]NamedTensor{
        .{
            .name = "t.hi2v5_row_i8",
            .shape = TensorShape.init2(2, 2),
            .data = TensorData{ .i8 = &[_]i8{ 1, 2, 3, 4 } },
        },
        .{
            .name = "t.hi2v5_row_scale",
            .shape = TensorShape.init1(2),
            .data = TensorData{ .f16 = &bad_scales },
        },
    };
    try std.testing.expectError(
        error.InvalidRowScale,
        fromRowTableTensors(&bad_scale_tensors, "t", .{}),
    );
}
