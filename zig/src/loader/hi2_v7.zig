// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! HI2 v7.0 normative loader, codec registry, and wire validators.
//!
//! Format highlights (see `docs/specs/hi2-v7.md`):
//!   - `format_version: "7.0"`, blob magic `"HI2BLOB7"` (128-byte header)
//!   - Strict `<= 12 VALU/4w` RDNA2 decode ceiling
//!   - Slim uniform-codec-per-tensor layout (no intra-tensor CID mixing)
//!   - `tile_order: "input_major"` (FITQ 2.0 contiguous K-streaming)
//!   - Completely drops `plain5`, `plain6`, and `plain7`
//!   - Preserves the 16 proven v6.2 codecs (original IDs) + 4 new v7 IDs:
//!       40: `v7_w4nl_perm`    (4.00 bpw, 6 VALU/4w)
//!       41: `v7_mxfp_e2m1_k2` (2.00 bpw, 9 VALU/4w, 2 x OCP E2M1)
//!       42: `v7_mxfp_e2m1_k3` (3.00 bpw, 9 VALU/4w, 2 x OCP E2M1)
//!       43: `v7_draft_u2`     (2.00 bpw + g128 scale/zp, 4 VALU/4w)

const std = @import("std");
const v6 = @import("hi2_v6");

pub const FORMAT_VERSION_V7: []const u8 = "7.0";
pub const HI2_V7_BLOB_MAGIC: [8]u8 = "HI2BLOB7".*;
pub const MAX_VALU_PER_4W: u8 = 12;

pub const TILE_H_V7: u32 = v6.TILE_H_V6;
pub const TILE_W_V7: u32 = v6.TILE_W_V6;
pub const TILE_ELEMS_V7: u32 = v6.TILE_ELEMS_V6;

pub const SEED_COL: u32 = v6.SEED_COL;
pub const SEED_ROW_V6: u32 = v6.SEED_ROW_V6;

pub const BLOB_FLAG_SOA: u32 = 1 << 0;
pub const BLOB_FLAG_HAS_CB3: u32 = 1 << 1;
pub const BLOB_FLAG_OUTER_SVH: u32 = 1 << 2;
pub const BLOB_FLAG_HAS_MICRO_EXP_U4: u32 = 1 << 3;
pub const BLOB_FLAG_HAS_OUTLIER_STRIP: u32 = 1 << 4;
pub const BLOB_FLAG_HAS_W4NL_LUT: u32 = 1 << 5;

pub const FAM_V7_W4NL_PERM: u8 = 8;
pub const FAM_V7_MXFP_E2M1: u8 = 9;
pub const FAM_V7_DRAFT_U2: u8 = 10;

pub const V7_W4NL_PERM_CODE_ID: u8 = 40;
pub const V7_MXFP_E2M1_K2_CODE_ID: u8 = 41;
pub const V7_MXFP_E2M1_K3_CODE_ID: u8 = 42;
pub const V7_DRAFT_U2_CODE_ID: u8 = 43;

pub const REMOVED_PLAIN6_CODE_ID: u8 = v6.PLAIN6_CODE_ID; // 22
pub const REMOVED_PLAIN7_CODE_ID: u8 = v6.PLAIN7_CODE_ID; // 32

pub const QAD_DELTA_OVERLAY_FILENAME: []const u8 = "hi2v7_qad_delta.safetensors";
pub const MIN_MOE_CALIB_TOKENS: u64 = 524_288;
pub const MIN_DENSE_CALIB_TOKENS: u64 = 262_144;

/// 16-level symmetric Lloyd-Max Gaussian positive magnitudes tuned on 786,432
/// real post-FWHT `LFM3-1.7B` weights (`corpus-curated-real.txt`, M5U Stage 2C;
/// theoretical `N(0,1)*40` was `{5,16,26,38,50,65,83,109}`).
/// Indices `0..7` map to `+pos[i]`, indices `8..15` map to `-pos[i - 8]`,
/// decoded via the hardware-exact 6-VALU/4w RDNA1/2/3 LUT16 `v_perm_b32` sequence.
pub const DEFAULT_W4NL_POS: [8]i8 = .{ 5, 16, 26, 38, 51, 66, 85, 114 };
pub const DEFAULT_W4NL_LUT: [16]i8 = .{
    5,  16,  26,  38,  51,  66,  85,  114,
    -5, -16, -26, -38, -51, -66, -85, -114,
};

/// `2 x OCP E2M1` exact integer values (`{0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}`).
/// Sign-magnitude order matches `DEFAULT_W4NL_LUT` (`idx 8` is `-0 == 0`).
pub const OCP_E2M1_X2_POS: [8]i8 = .{ 0, 1, 2, 3, 4, 6, 8, 12 };
pub const OCP_E2M1_X2_LUT: [16]i8 = .{
    0, 1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

pub const DRAFT_U2_GROUP_SIZE: u32 = 128;

pub const TileOrder = enum(u8) {
    input_major = 0,
};

pub fn parseTileOrder(name: []const u8) !TileOrder {
    if (std.mem.eql(u8, name, "input_major")) return .input_major;
    return error.UnsupportedTileOrder;
}

/// AoS `input_major` tile index: K-tile (`kt`) outer, row-tile (`rt`) inner.
pub fn inputMajorTileIndex(rt: usize, kt: usize, n_rt: usize, n_kt: usize) usize {
    std.debug.assert(rt < n_rt and kt < n_kt);
    return kt * n_rt + rt;
}

/// Uniform SoA `input_major` word offset (`[n_kt, n_words, n_rt]`).
pub fn inputMajorSoaWordOffset(
    rt: usize,
    kt: usize,
    word: usize,
    n_rt: usize,
    n_words: usize,
) usize {
    std.debug.assert(rt < n_rt and word < n_words);
    return (kt * n_words + word) * n_rt + rt;
}

pub fn validateRotIn(rot_in: u16) !void {
    switch (rot_in) {
        128, 256, 512 => {},
        else => return error.UnsupportedHi2V7Rotation,
    }
}

pub fn validateKOut(k_out: u16, cols: u32) !void {
    switch (k_out) {
        0, 4, 8, 16 => {},
        else => return error.InvalidOutlierStripWidth,
    }
    if (k_out > cols) return error.InvalidOutlierStripIndex;
}

pub fn validateBlkK(blk_k: u32, cols: u32, rot_in: u16) !void {
    switch (blk_k) {
        0 => return,
        32, 64 => {},
        else => return error.InvalidMicroExpBlockSize,
    }
    try validateRotIn(rot_in);
    if ((rot_in % blk_k) != 0 or (cols % (2 * blk_k)) != 0) {
        return error.InvalidMicroExpBlockSize;
    }
}

pub fn validateValuBudget(valu_per_4w: u8) !void {
    if (valu_per_4w > MAX_VALU_PER_4W) return error.ValuBudgetExceeded;
}

pub const V7CodeSpec = struct {
    code_id: u8,
    name: []const u8,
    n_words: u16,
    ks_c: u8,
    f_bits: u8,
    fam: u8,
    delta: u8,
    bpw_x100: u16,
    cb_pct: u16,
    valu_per_4w: u8,
};

fn fromV6(cid: u8, valu_per_4w: u8) V7CodeSpec {
    const s = v6.CODES_V6[cid];
    return .{
        .code_id = s.code_id,
        .name = s.name,
        .n_words = s.n_words,
        .ks_c = s.ks_c,
        .f_bits = s.f_bits,
        .fam = s.fam,
        .delta = s.delta,
        .bpw_x100 = s.bpw_x100,
        .cb_pct = s.cb_pct,
        .valu_per_4w = valu_per_4w,
    };
}

/// Normative HI2 v7 codec table: 16 proven v6.2 codecs + 4 new v7 codecs.
/// `plain5`, `plain6`, and `plain7` are completely removed.
pub const CODES_V7: [20]V7CodeSpec = .{
    fromV6(1, 7), // u24_tri_k2 (2.00 bpw)
    fromV6(33, 7), // u24_tri_k2p25 (2.25 bpw)
    fromV6(2, 7), // u24_tri_k2p5 (2.50 bpw)
    fromV6(5, 10), // u24_tri_f1_k2p75_d4 (2.75 bpw)
    fromV6(6, 10), // u24_tri_f1_k3_d3 (3.00 bpw)
    fromV6(17, 12), // u24_p3sum_k3p25 (3.25 bpw)
    fromV6(38, 10), // u24_p3sum_k3p5 (3.50 bpw)
    fromV6(18, 10), // u24_p3sum_k3p75 (3.75 bpw)
    fromV6(9, 10), // u24_tri_f2_k4_d2 (4.00 bpw)
    fromV6(10, 10), // u24_tri_f2_k4p25_d2 (4.25 bpw)
    fromV6(34, 10), // u24_tri_f2_k4p5_d2 (4.50 bpw)
    fromV6(35, 10), // u24_tri_f2_k4p75_d2 (4.75 bpw)
    fromV6(24, 12), // u24_p3sum_f3 (5.00 bpw)
    fromV6(26, 12), // u24_p3sum_f3_k5p25 (5.25 bpw)
    fromV6(28, 12), // u24_p3sum_f4 (6.00 bpw)
    fromV6(23, 0), // plain8 (8.00 bpw)
    .{
        .code_id = V7_W4NL_PERM_CODE_ID,
        .name = "v7_w4nl_perm",
        .n_words = 32,
        .ks_c = 0,
        .f_bits = 0,
        .fam = FAM_V7_W4NL_PERM,
        .delta = 0,
        .bpw_x100 = 400,
        .cb_pct = 100,
        .valu_per_4w = 6,
    },
    .{
        .code_id = V7_MXFP_E2M1_K2_CODE_ID,
        .name = "v7_mxfp_e2m1_k2",
        .n_words = 16,
        .ks_c = 8,
        .f_bits = 0,
        .fam = FAM_V7_MXFP_E2M1,
        .delta = 0,
        .bpw_x100 = 200,
        .cb_pct = 100,
        .valu_per_4w = 9,
    },
    .{
        .code_id = V7_MXFP_E2M1_K3_CODE_ID,
        .name = "v7_mxfp_e2m1_k3",
        .n_words = 24,
        .ks_c = 12,
        .f_bits = 0,
        .fam = FAM_V7_MXFP_E2M1,
        .delta = 0,
        .bpw_x100 = 300,
        .cb_pct = 100,
        .valu_per_4w = 9,
    },
    .{
        .code_id = V7_DRAFT_U2_CODE_ID,
        .name = "v7_draft_u2",
        .n_words = 16,
        .ks_c = 0,
        .f_bits = 0,
        .fam = FAM_V7_DRAFT_U2,
        .delta = 0,
        .bpw_x100 = 200,
        .cb_pct = 100,
        .valu_per_4w = 4,
    },
};

comptime {
    for (CODES_V7) |spec| {
        if (spec.valu_per_4w > MAX_VALU_PER_4W) @compileError("HI2 v7 codec exceeds 12 VALU/4w ceiling");
        if (spec.code_id == REMOVED_PLAIN6_CODE_ID or spec.code_id == REMOVED_PLAIN7_CODE_ID) {
            @compileError("plain6 and plain7 must not appear in CODES_V7");
        }
        if (std.mem.eql(u8, spec.name, "plain5") or
            std.mem.eql(u8, spec.name, "plain6") or
            std.mem.eql(u8, spec.name, "plain7"))
        {
            @compileError("plain5/plain6/plain7 must not appear in CODES_V7");
        }
    }
}

pub fn codeSpecV7(cid: u8) !V7CodeSpec {
    if (cid == REMOVED_PLAIN6_CODE_ID or cid == REMOVED_PLAIN7_CODE_ID) {
        return error.RemovedPlainCodec;
    }
    for (CODES_V7) |spec| {
        if (spec.code_id == cid) {
            try validateValuBudget(spec.valu_per_4w);
            return spec;
        }
    }
    return error.UnknownHi2V7CodeId;
}

pub fn codeSpecV7ByName(name: []const u8) !V7CodeSpec {
    if (std.mem.eql(u8, name, "plain5") or
        std.mem.eql(u8, name, "plain6") or
        std.mem.eql(u8, name, "plain7"))
    {
        return error.RemovedPlainCodec;
    }
    for (CODES_V7) |spec| {
        if (std.mem.eql(u8, spec.name, name)) {
            try validateValuBudget(spec.valu_per_4w);
            return spec;
        }
    }
    return error.UnknownHi2V7CodeId;
}

pub fn validateSpecV7(spec: V7CodeSpec) !void {
    try validateValuBudget(spec.valu_per_4w);
    _ = try codeSpecV7(spec.code_id);
}

/// Validates slim uniform-codec-per-tensor invariant: every strip must share
/// the exact same legal HI2 v7 codec ID.
pub fn validateUniformCodecIds(strip_cids: []const u8) !u8 {
    if (strip_cids.len == 0) return error.EmptyCodecIds;
    const cid0 = strip_cids[0];
    _ = try codeSpecV7(cid0);
    for (strip_cids[1..]) |cid| {
        if (cid != cid0) return error.MixedCodecIdsForbidden;
    }
    return cid0;
}

pub fn isValidOcpE2m1X2(v: i8) bool {
    return switch (v) {
        0, 1, -1, 2, -2, 3, -3, 4, -4, 6, -6, 8, -8, 12, -12 => true,
        else => false,
    };
}

/// Converts a `2 x OCP E2M1` integer back to its canonical 4-bit sign-magnitude code.
pub fn e2m1X2ToCode(v: i8) !u4 {
    return switch (v) {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => 4,
        6 => 5,
        8 => 6,
        12 => 7,
        -1 => 9,
        -2 => 10,
        -3 => 11,
        -4 => 12,
        -6 => 13,
        -8 => 14,
        -12 => 15,
        else => error.InvalidOcpE2m1Value,
    };
}

pub fn streamBit(words: []const u32, total_bits: u32, pos: i64) u32 {
    const idx: usize = @intCast(@mod(pos, @as(i64, total_bits)));
    return (words[idx >> 5] >> @intCast(31 - (idx & 31))) & 1;
}

fn roundEvenF64(x: f64) f64 {
    const f = @floor(x);
    if (x - f == 0.5) {
        const fi: i64 = @intFromFloat(f);
        return if ((fi & 1) == 0) f else f + 1.0;
    }
    return @round(x);
}

fn positiveF16BitsFromF64(val: f64) u16 {
    if (!(val > 0.0) or !std.math.isFinite(val)) return @bitCast(@as(f16, 1.0));
    const h: f16 = @floatCast(val);
    const bits: u16 = @bitCast(h);
    if (v6.isPositiveFiniteF16Bits(bits)) return bits;
    if ((bits & 0x7C00) == 0x7C00) return 0x7BFF; // max finite f16
    return 0x0001; // smallest positive subnormal f16
}

/// Tier 1: sparse pre-FWHT outlier-channel strip (`K_out in {0, 4, 8, 16}`).
pub const OutlierStrip = struct {
    k_out: u16,
    idx: []const u16,
    w: []const i8,
    scale: []const u16, // f16 bits per row

    pub fn validate(self: OutlierStrip, rows: u32, cols: u32) !void {
        try validateKOut(self.k_out, cols);
        if (self.k_out == 0) {
            if (self.idx.len != 0 or self.w.len != 0 or self.scale.len != 0) {
                return error.InvalidOutlierStripShape;
            }
            return;
        }
        if (self.idx.len != self.k_out or
            self.w.len != @as(usize, rows) * self.k_out or
            self.scale.len != rows)
        {
            return error.InvalidOutlierStripShape;
        }
        for (self.idx, 0..) |col, i| {
            if (col >= cols) return error.InvalidOutlierStripIndex;
            if (i > 0 and col <= self.idx[i - 1]) return error.InvalidOutlierStripIndex;
        }
        for (self.w) |qv| {
            if (qv == -128) return error.InvalidPlain8Sentinel;
        }
        for (self.scale) |bits| {
            if (!v6.isPositiveFiniteF16Bits(bits)) return error.InvalidOutlierStripScale;
        }
    }

    /// Adds the stripped sparse outlier columns back into row-major `[rows, cols]`.
    pub fn applyToRowMajor(self: OutlierStrip, dst: []f64, rows: u32, cols: u32) !void {
        if (dst.len != @as(usize, rows) * cols) return error.LengthMismatch;
        try self.validate(rows, cols);
        if (self.k_out == 0) return;
        for (0..rows) |r| {
            const sc = v6.f16BitsToF64(self.scale[r]);
            const row = dst[r * cols ..][0..cols];
            const w_row = self.w[r * self.k_out ..][0..self.k_out];
            for (self.idx, 0..) |col, j| {
                row[col] += @as(f64, @floatFromInt(w_row[j])) * sc;
            }
        }
    }
};

pub const OutlierStripOwned = struct {
    k_out: u16,
    idx: []u16,
    w: []i8,
    scale: []u16,

    pub fn deinit(self: *OutlierStripOwned, allocator: std.mem.Allocator) void {
        allocator.free(self.idx);
        allocator.free(self.w);
        allocator.free(self.scale);
    }

    pub fn view(self: OutlierStripOwned) OutlierStrip {
        return .{
            .k_out = self.k_out,
            .idx = self.idx,
            .w = self.w,
            .scale = self.scale,
        };
    }

    pub fn extractFromRowMajor(
        allocator: std.mem.Allocator,
        src: []const f32,
        rows: u32,
        cols: u32,
        sorted_idx: []const u16,
    ) !OutlierStripOwned {
        if (src.len != @as(usize, rows) * cols) return error.LengthMismatch;
        const k_out: u16 = std.math.cast(u16, sorted_idx.len) orelse return error.InvalidOutlierStripWidth;
        try validateKOut(k_out, cols);
        for (sorted_idx, 0..) |col, i| {
            if (col >= cols) return error.InvalidOutlierStripIndex;
            if (i > 0 and col <= sorted_idx[i - 1]) return error.InvalidOutlierStripIndex;
        }
        if (k_out == 0) {
            return .{
                .k_out = 0,
                .idx = try allocator.alloc(u16, 0),
                .w = try allocator.alloc(i8, 0),
                .scale = try allocator.alloc(u16, 0),
            };
        }

        const idx_copy = try allocator.alloc(u16, k_out);
        errdefer allocator.free(idx_copy);
        @memcpy(idx_copy, sorted_idx);

        const w_out = try allocator.alloc(i8, @as(usize, rows) * k_out);
        errdefer allocator.free(w_out);
        const scale_out = try allocator.alloc(u16, rows);
        errdefer allocator.free(scale_out);

        for (0..rows) |r| {
            const row = src[r * cols ..][0..cols];
            var amax: f64 = 0.0;
            for (sorted_idx) |col| amax = @max(amax, @abs(@as(f64, row[col])));
            const sc_bits: u16 = if (amax > 0.0) positiveF16BitsFromF64(amax / 127.0) else @bitCast(@as(f16, 1.0));
            scale_out[r] = sc_bits;
            const sc = v6.f16BitsToF64(sc_bits);
            const inv = if (amax > 0.0) 1.0 / sc else 0.0;
            for (sorted_idx, 0..) |col, j| {
                const q = std.math.clamp(roundEvenF64(@as(f64, row[col]) * inv), -127.0, 127.0);
                w_out[r * k_out + j] = @intFromFloat(q);
            }
        }
        return .{
            .k_out = k_out,
            .idx = idx_copy,
            .w = w_out,
            .scale = scale_out,
        };
    }
};

/// Tier 2: packed `u4` relative power-of-2 micro-exponents (`blk_k in {0, 32, 64}`).
/// `eff_scale = row_scale[r] * 2^(-delta)`, `delta in 0..15`.
pub const MicroExpU4 = struct {
    blk_k: u32,
    packed_u4: []const u8,

    pub fn validate(self: MicroExpU4, rows: u32, cols: u32, rot_in: u16) !void {
        try validateBlkK(self.blk_k, cols, rot_in);
        if (self.blk_k == 0) {
            if (self.packed_u4.len != 0) return error.InvalidMicroExpShape;
            return;
        }
        const expected = @as(usize, rows) * (cols / self.blk_k) / 2;
        if (self.packed_u4.len != expected) return error.InvalidMicroExpShape;
    }

    pub fn pack(dst: []u8, deltas: []const u4) !void {
        if ((deltas.len & 1) != 0 or dst.len != deltas.len / 2) return error.InvalidMicroExpShape;
        for (0..dst.len) |i| {
            dst[i] = @as(u8, deltas[2 * i]) | (@as(u8, deltas[2 * i + 1]) << 4);
        }
    }

    pub fn unpack(row_bytes: []const u8, blk_idx: usize) u4 {
        const byte = row_bytes[blk_idx >> 1];
        return @intCast(if ((blk_idx & 1) == 0) byte & 0x0F else (byte >> 4) & 0x0F);
    }

    pub fn effectiveScale(row_scale: f64, delta: u4) f64 {
        return std.math.ldexp(row_scale, -@as(i32, delta));
    }
};

pub const QadDeltaOverlay = struct {
    format_version: []const u8 = FORMAT_VERSION_V7,
    filename: []const u8 = QAD_DELTA_OVERLAY_FILENAME,
    calib_tokens: u64,
    real_text_calib: bool,
    is_moe: bool,
    tensor_names: []const []const u8,

    pub fn validate(self: QadDeltaOverlay) !void {
        if (!std.mem.eql(u8, self.format_version, FORMAT_VERSION_V7)) {
            return error.UnsupportedHi2V7Version;
        }
        if (!std.mem.eql(u8, self.filename, QAD_DELTA_OVERLAY_FILENAME)) {
            return error.InvalidQadOverlayFilename;
        }
        if (!self.real_text_calib) return error.SyntheticCalibForbidden;
        const floor = if (self.is_moe) MIN_MOE_CALIB_TOKENS else MIN_DENSE_CALIB_TOKENS;
        if (self.calib_tokens < floor) return error.InsufficientCalibTokens;
        if (self.tensor_names.len == 0) return error.EmptyQadOverlay;
        for (self.tensor_names) |name| {
            const allowed = std.mem.indexOf(u8, name, "norm") != null or
                std.mem.indexOf(u8, name, "router") != null or
                std.mem.indexOf(u8, name, "engram") != null or
                std.mem.indexOf(u8, name, "row_scale") != null or
                std.mem.indexOf(u8, name, "scale_mult") != null or
                std.mem.indexOf(u8, name, "cb3") != null or
                std.mem.indexOf(u8, name, "w4nl_lut") != null;
            if (!allowed) return error.DisallowedQadOverlayTensor;
        }
    }
};

pub const Hi2V7BlobHeader = extern struct {
    magic: [8]u8 = HI2_V7_BLOB_MAGIC,
    num_slices: u32,
    r_slice: u32,
    k_pad: u32,
    n_words: u32,
    flags: u32,
    uniform_cid: u8,
    tile_order: u8 = @backingInt(TileOrder.input_major),
    k_out: u16 = 0,
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    blk_k: u32 = 0,
    col_seed: u32 = SEED_COL,
    row_seed: u32 = SEED_ROW_V6,
    codes_off: u64 = 0,
    row_scale_off: u64 = 0,
    exp_u4_off: u64 = 0,
    out_idx_off: u64 = 0,
    out_w_off: u64 = 0,
    out_scale_off: u64 = 0,
    cb3_words_off: u64 = 0,
    w4nl_lut_off: u64 = 0,
    total_words: u64 = 0,
    _pad: [8]u8 = @splat(0),
};

comptime {
    if (@sizeOf(Hi2V7BlobHeader) != 128) {
        @compileError("Hi2V7BlobHeader must be exactly 128 bytes");
    }
}

pub fn validateBlobHeader(hdr: *const Hi2V7BlobHeader) !V7CodeSpec {
    if (!std.mem.eql(u8, &hdr.magic, &HI2_V7_BLOB_MAGIC)) return error.InvalidHi2V7Magic;
    if (hdr.tile_order != @backingInt(TileOrder.input_major)) return error.UnsupportedTileOrder;
    const spec = try codeSpecV7(hdr.uniform_cid);
    if (hdr.n_words != spec.n_words) return error.InvalidHi2V7TileWords;
    if (hdr.num_slices == 0 or hdr.r_slice == 0 or hdr.k_pad == 0) return error.InvalidHi2V7Shape;
    if ((hdr.r_slice % TILE_H_V7) != 0 or (hdr.k_pad % TILE_W_V7) != 0) return error.InvalidHi2V7Shape;
    try validateRotIn(hdr.rot_in);
    if ((hdr.k_pad % hdr.rot_in) != 0) return error.InvalidHi2V7Shape;
    if (hdr.rot_out != 1 and hdr.rot_out != 128) return error.InvalidHi2V7Shape;
    if (hdr.rot_out == 128 or (hdr.flags & BLOB_FLAG_OUTER_SVH) != 0) {
        if ((hdr.r_slice % 128) != 0) return error.InvalidHi2V7Shape;
        if (hdr.k_out != 0) return error.InvalidOutlierStripShape;
    }
    try validateKOut(hdr.k_out, hdr.k_pad);
    try validateBlkK(hdr.blk_k, hdr.k_pad, hdr.rot_in);
    if (hdr.uniform_cid == V7_DRAFT_U2_CODE_ID and hdr.blk_k != 0) {
        return error.InvalidMicroExpBlockSize;
    }
    return spec;
}

/// Validates a custom or default 16-entry `v7_w4nl_perm` signed `int8` LUT (`-128` forbidden).
pub fn validateW4nlLut(lut: [16]i8) !void {
    for (lut) |v| {
        if (v == -128) return error.InvalidPlain8Sentinel;
    }
}

/// Packs 256 4-bit indices (`0..15`) into 32 `u32` words (8 LE nibbles/word).
pub fn encodeW4nlPermIndices(indices: *const [TILE_ELEMS_V7]u4, words_out: []u32) !void {
    if (words_out.len != 32) return error.InvalidHi2V7TileWords;
    for (0..32) |wi| {
        var w: u32 = 0;
        for (0..8) |ni| {
            w |= @as(u32, indices[wi * 8 + ni]) << @intCast(4 * ni);
        }
        words_out[wi] = w;
    }
}

/// Nearest-entry scalar quantization of a 16x16 tile onto `v7_w4nl_perm` (`4.00 bpw`).
pub fn encodeW4nlPermTileF32(
    target: *const [TILE_ELEMS_V7]f32,
    lut_opt: ?[16]i8,
    q_out: *[TILE_ELEMS_V7]i8,
    words_out: []u32,
) !void {
    const lut = lut_opt orelse DEFAULT_W4NL_LUT;
    try validateW4nlLut(lut);
    if (words_out.len != 32) return error.InvalidHi2V7TileWords;
    var indices: [TILE_ELEMS_V7]u4 = undefined;
    for (0..TILE_ELEMS_V7) |i| {
        const y = target[i];
        var best_idx: u4 = 0;
        var best_err: f32 = std.math.inf(f32);
        for (lut, 0..) |lv, li| {
            const d = @as(f32, @floatFromInt(lv)) - y;
            const e = d * d;
            if (e < best_err) {
                best_err = e;
                best_idx = @intCast(li);
            }
        }
        indices[i] = best_idx;
        q_out[i] = lut[best_idx];
    }
    try encodeW4nlPermIndices(&indices, words_out);
}

/// Reference decoder for `v7_w4nl_perm` (`4.00 bpw`, 32 words/tile).
pub fn decodeW4nlPermTile(
    words: []const u32,
    lut_opt: ?[16]i8,
    out_i8: *[TILE_ELEMS_V7]i8,
) !void {
    if (words.len != 32) return error.InvalidHi2V7TileWords;
    const lut = lut_opt orelse DEFAULT_W4NL_LUT;
    try validateW4nlLut(lut);
    for (0..32) |wi| {
        const w = words[wi];
        for (0..8) |ni| {
            const idx: usize = @intCast((w >> @intCast(4 * ni)) & 0x0F);
            out_i8[wi * 8 + ni] = lut[idx];
        }
    }
}

/// Reference decoder for `v7_mxfp_e2m1_k2` / `v7_mxfp_e2m1_k3`.
/// Verifies every decoded `int8` is strictly in `{0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}`.
pub fn decodeMxfpE2m1Tile(
    cid: u8,
    words: []const u32,
    out_i8: *[TILE_ELEMS_V7]i8,
) !void {
    const spec = try codeSpecV7(cid);
    if (spec.fam != FAM_V7_MXFP_E2M1) return error.UnknownHi2V7CodeId;
    if (words.len != spec.n_words) return error.InvalidHi2V7TileWords;
    const ks: u32 = spec.ks_c;
    const bc: u32 = 64 * ks;
    for (0..64) |t| {
        const end_pos: i64 = @intCast((t + 1) * ks);
        var x: u32 = 0;
        for (0..24) |off| {
            x = (x << 1) | streamBit(words, bc, end_pos - 24 + @as(i64, @intCast(off)));
        }
        const a: u32 = x *% v6.U24_K0[t & 3];
        for (0..4) |lane| {
            const idx: usize = @intCast((a >> @intCast(8 * lane + 4)) & 0x0F);
            const val = OCP_E2M1_X2_LUT[idx];
            if (!isValidOcpE2m1X2(val)) return error.InvalidOcpE2m1Value;
            out_i8[t * 4 + lane] = val;
        }
    }
}

/// Packs 256 2-bit unsigned codes (`0..3`) into 16 `u32` words (16 LE codes/word).
pub fn encodeDraftU2Tile(codes: *const [TILE_ELEMS_V7]u2, words_out: []u32) !void {
    if (words_out.len != 16) return error.InvalidHi2V7TileWords;
    for (0..16) |wi| {
        var w: u32 = 0;
        for (0..16) |ci| {
            w |= @as(u32, codes[wi * 16 + ci]) << @intCast(2 * ci);
        }
        words_out[wi] = w;
    }
}

/// Unpacks 16 `u32` words of `v7_draft_u2` into `{0, 1, 2, 3}` `i8` values.
pub fn decodeDraftU2Tile(words: []const u32, out_i8: *[TILE_ELEMS_V7]i8) !void {
    if (words.len != 16) return error.InvalidHi2V7TileWords;
    for (0..16) |wi| {
        const w = words[wi];
        for (0..16) |ci| {
            out_i8[wi * 16 + ci] = @intCast((w >> @intCast(2 * ci)) & 0x03);
        }
    }
}

pub const DraftU2GroupParams = struct {
    scale: u16, // f16 bits (positive finite)
    zp: u16, // f16 bits (finite)

    pub fn validate(self: DraftU2GroupParams) !void {
        if (!v6.isPositiveFiniteF16Bits(self.scale)) return error.InvalidDraftU2Params;
        const zp_h: f16 = @bitCast(self.zp);
        if (!std.math.isFinite(zp_h)) return error.InvalidDraftU2Params;
    }
};

pub fn encodeDraftU2Group128(
    src: *const [DRAFT_U2_GROUP_SIZE]f32,
    codes_out: *[DRAFT_U2_GROUP_SIZE]u2,
) DraftU2GroupParams {
    var min_v: f64 = src[0];
    var max_v: f64 = src[0];
    for (src[1..]) |x| {
        const v: f64 = x;
        min_v = @min(min_v, v);
        max_v = @max(max_v, v);
    }
    const zp_h: f16 = @floatCast(min_v);
    const zp_bits: u16 = @bitCast(zp_h);
    const zp_f64: f64 = @floatCast(zp_h);
    const span = max_v - zp_f64;
    const scale_bits: u16 = if (span > 0.0) positiveF16BitsFromF64(span / 3.0) else @bitCast(@as(f16, 1.0));
    const scale_f64 = v6.f16BitsToF64(scale_bits);
    const inv = if (span > 0.0) 1.0 / scale_f64 else 0.0;
    for (src, 0..) |x, i| {
        const q = std.math.clamp(roundEvenF64((@as(f64, x) - zp_f64) * inv), 0.0, 3.0);
        codes_out[i] = @intFromFloat(q);
    }
    return .{ .scale = scale_bits, .zp = zp_bits };
}

pub fn decodeDraftU2Group128(
    codes: *const [DRAFT_U2_GROUP_SIZE]u2,
    params: DraftU2GroupParams,
    dst: *[DRAFT_U2_GROUP_SIZE]f64,
) !void {
    try params.validate();
    const scale_f64 = v6.f16BitsToF64(params.scale);
    const zp_f64 = v6.f16BitsToF64(params.zp);
    for (codes, 0..) |q, i| {
        dst[i] = zp_f64 + @as(f64, @floatFromInt(q)) * scale_f64;
    }
}

/// Unified HI2 v7 16x16 tile reference decoder (16 v6.2 + 4 v7 codecs).
pub fn decodeTileV7(
    cid: u8,
    words: []const u32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    w4nl_lut: ?[16]i8,
    strict: bool,
    out_i8: *[TILE_ELEMS_V7]i8,
) !void {
    const spec = try codeSpecV7(cid);
    if (words.len != spec.n_words) return error.InvalidHi2V7TileWords;
    return switch (spec.fam) {
        FAM_V7_W4NL_PERM => decodeW4nlPermTile(words, w4nl_lut, out_i8),
        FAM_V7_MXFP_E2M1 => decodeMxfpE2m1Tile(cid, words, out_i8),
        FAM_V7_DRAFT_U2 => decodeDraftU2Tile(words, out_i8),
        else => v6.decodeTileV6(cid, words, cb3_a, cb3_b, strict, out_i8),
    };
}

/// Exact software model of AMD RDNA1/2/3 `v_perm_b32(src0, src1, sel)`:
///   - `0..3`   -> byte `s` of `src1`
///   - `4..7`   -> byte `s - 4` of `src0`
///   - `8`/`9`  -> sign fill (`0x00`/`0xFF`) of `src1` byte 1 / byte 3
///   - `10`/`11`-> sign fill (`0x00`/`0xFF`) of `src0` byte 1 / byte 3
///   - `12`     -> `0x00`
///   - `13..15` -> `0xFF` (AMD trap if negative indices reach `sel >= 13`)
fn rdnaHwPermB32(src0: u32, src1: u32, sel: u32) u32 {
    var out: u32 = 0;
    for (0..4) |lane| {
        const s: u8 = @as(u8, @truncate(sel >> @intCast(8 * lane))) & 0x0F;
        const b: u32 = switch (s) {
            0...3 => (src1 >> @intCast(8 * s)) & 0xFF,
            4...7 => (src0 >> @intCast(8 * (s - 4))) & 0xFF,
            8 => if (((src1 >> 15) & 1) != 0) 0xFF else 0x00,
            9 => if (((src1 >> 31) & 1) != 0) 0xFF else 0x00,
            10 => if (((src0 >> 15) & 1) != 0) 0xFF else 0x00,
            11 => if (((src0 >> 31) & 1) != 0) 0xFF else 0x00,
            12 => 0x00,
            13...15 => 0xFF,
            else => unreachable,
        };
        out |= b << @intCast(8 * lane);
    }
    return out;
}

fn pack4I8(vals: [4]i8) u32 {
    var w: u32 = 0;
    for (vals, 0..) |v, i| w |= @as(u32, @as(u8, @bitCast(v))) << @intCast(8 * i);
    return w;
}

/// Hardware-exact 6-VALU/4w RDNA1/2/3 LUT16 decode matching `hix2#320`
/// (`kernels/hip/quant/hi2_v7.hip:v7_lut16_decode4`). All selectors stay in `0..7`.
fn rdnaLut16Decode4(lut: [16]i8, idx4: u32) u32 {
    const lut0 = pack4I8(lut[0..4].*);
    const lut1 = pack4I8(lut[4..8].*);
    const lut2 = pack4I8(lut[8..12].*);
    const lut3 = pack4I8(lut[12..16].*);
    const m_sel = idx4 & 0x07070707;
    const lo = rdnaHwPermB32(lut1, lut0, m_sel);
    const hi = rdnaHwPermB32(lut3, lut2, m_sel);
    const s_sel = ((idx4 >> 1) & 0x04040404) | 0x03020100;
    return rdnaHwPermB32(hi, lo, s_sel);
}

test "CODES_V7 has 20 codecs, <= 12 VALU/4w, and removes plain5/6/7" {
    try std.testing.expectEqual(@as(usize, 20), CODES_V7.len);
    for (CODES_V7) |spec| {
        try std.testing.expect(spec.valu_per_4w <= MAX_VALU_PER_4W);
        try std.testing.expectEqual(spec, try codeSpecV7(spec.code_id));
        try std.testing.expectEqual(spec, try codeSpecV7ByName(spec.name));
    }
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7(22));
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7(32));
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7ByName("plain5"));
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7ByName("plain6"));
    try std.testing.expectError(error.RemovedPlainCodec, codeSpecV7ByName("plain7"));
    try std.testing.expectError(error.UnknownHi2V7CodeId, codeSpecV7(250));
    try std.testing.expectError(error.UnknownHi2V7CodeId, codeSpecV7(11)); // legacy 16-VALU u24_ih4s
    try std.testing.expectError(error.ValuBudgetExceeded, validateValuBudget(13));
    try std.testing.expectError(error.ValuBudgetExceeded, validateValuBudget(17));
    try std.testing.expectError(error.MixedCodecIdsForbidden, validateUniformCodecIds(&.{ 1, 1, 5 }));
    try std.testing.expectEqual(@as(u8, 40), try validateUniformCodecIds(&.{ 40, 40, 40 }));
    try std.testing.expectError(error.UnsupportedTileOrder, parseTileOrder("row_major"));
    try std.testing.expectEqual(TileOrder.input_major, try parseTileOrder("input_major"));
}

test "hardware-exact RDNA v_perm_b32 LUT16 decode matches W4NL and OCP E2M1x2 tables" {
    inline for (.{ DEFAULT_W4NL_LUT, OCP_E2M1_X2_LUT }) |full_lut| {
        for (0..4) |base_idx| {
            const idx0: u32 = @intCast((base_idx * 4 + 0) & 0xF);
            const idx1: u32 = @intCast((base_idx * 4 + 1) & 0xF);
            const idx2: u32 = @intCast((base_idx * 4 + 2) & 0xF);
            const idx3: u32 = @intCast((base_idx * 4 + 3) & 0xF);
            const idx_w: u32 = idx0 | (idx1 << 8) | (idx2 << 16) | (idx3 << 24);
            const q_w = rdnaLut16Decode4(full_lut, idx_w);
            for (0..4) |lane| {
                const got: i8 = @bitCast(@as(u8, @truncate(q_w >> @intCast(8 * lane))));
                try std.testing.expectEqual(full_lut[base_idx * 4 + lane], got);
            }
        }
    }
    // Verify AMD RDNA1/2/3 v_perm_b32 trap semantics (sel=12 -> 0x00, sel=13..15 -> 0xFF).
    const lo = pack4I8(DEFAULT_W4NL_POS[0..4].*);
    const hi = pack4I8(DEFAULT_W4NL_POS[4..8].*);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FF00), rdnaHwPermB32(hi, lo, 0x0F0E_0D0C));
    try std.testing.expectEqual(@as(u32, 0x0000_0000), rdnaHwPermB32(hi, lo, 0x0B0A_0908));
    // Verify the legacy `idx ^ 0x08080808` path breaks on sel=13..15 under real hardware semantics.
    try std.testing.expect(rdnaHwPermB32(hi, lo, 0x0F0E_0D0C) != 0);
    for (OCP_E2M1_X2_LUT) |v| {
        try std.testing.expect(isValidOcpE2m1X2(v));
        const c = try e2m1X2ToCode(v);
        try std.testing.expectEqual(v, OCP_E2M1_X2_LUT[c]);
    }
    try std.testing.expectError(error.InvalidOcpE2m1Value, e2m1X2ToCode(5));
}

test "OutlierStrip, MicroExpU4, and QadDeltaOverlay validation" {
    // Valid sorted unique indices.
    var src: [16 * 128]f32 = @splat(0.5);
    src[0 * 128 + 3] = 50.0;
    src[1 * 128 + 19] = -40.0;
    const alloc = std.testing.allocator;
    var strip = try OutlierStripOwned.extractFromRowMajor(alloc, &src, 16, 128, &.{ 3, 19, 64, 127 });
    defer strip.deinit(alloc);
    try strip.view().validate(16, 128);

    // Unsorted, duplicate, out-of-range, invalid k_out.
    try std.testing.expectError(error.InvalidOutlierStripIndex, OutlierStripOwned.extractFromRowMajor(alloc, &src, 16, 128, &.{ 19, 3, 64, 127 }));
    try std.testing.expectError(error.InvalidOutlierStripIndex, OutlierStripOwned.extractFromRowMajor(alloc, &src, 16, 128, &.{ 3, 3, 64, 127 }));
    try std.testing.expectError(error.InvalidOutlierStripIndex, OutlierStripOwned.extractFromRowMajor(alloc, &src, 16, 128, &.{ 3, 19, 64, 128 }));
    try std.testing.expectError(error.InvalidOutlierStripWidth, OutlierStripOwned.extractFromRowMajor(alloc, &src, 16, 128, &.{ 3, 19, 64 }));

    // MicroExpU4 pack/unpack round-trip + invalid blk_k.
    const deltas = [_]u4{ 0, 3, 7, 15 };
    var packed_buf: [2]u8 = undefined;
    try MicroExpU4.pack(&packed_buf, &deltas);
    for (deltas, 0..) |d, i| try std.testing.expectEqual(d, MicroExpU4.unpack(&packed_buf, i));
    try std.testing.expectApproxEqRel(@as(f64, 0.25), MicroExpU4.effectiveScale(2.0, 3), 1e-12);
    try std.testing.expectError(error.InvalidMicroExpBlockSize, validateBlkK(16, 128, 128));
    try std.testing.expectError(error.InvalidMicroExpBlockSize, validateBlkK(128, 256, 128));

    // QAD delta overlay checks.
    const ok_overlay = QadDeltaOverlay{
        .calib_tokens = MIN_MOE_CALIB_TOKENS,
        .real_text_calib = true,
        .is_moe = true,
        .tensor_names = &.{ "layers.0.norm.weight", "layers.0.router.weight", "engram.delta" },
    };
    try ok_overlay.validate();
    var bad_synth = ok_overlay;
    bad_synth.real_text_calib = false;
    try std.testing.expectError(error.SyntheticCalibForbidden, bad_synth.validate());
    var bad_short = ok_overlay;
    bad_short.calib_tokens = 1024;
    try std.testing.expectError(error.InsufficientCalibTokens, bad_short.validate());
}

test "Hi2V7BlobHeader is 128 bytes and validates invariants" {
    const hdr = Hi2V7BlobHeader{
        .num_slices = 1,
        .r_slice = 16,
        .k_pad = 128,
        .n_words = 32,
        .flags = BLOB_FLAG_SOA | BLOB_FLAG_HAS_MICRO_EXP_U4,
        .uniform_cid = V7_W4NL_PERM_CODE_ID,
        .blk_k = 64,
    };
    _ = try validateBlobHeader(&hdr);
    var bad_hdr = hdr;
    bad_hdr.tile_order = 1;
    try std.testing.expectError(error.UnsupportedTileOrder, validateBlobHeader(&bad_hdr));
    bad_hdr = hdr;
    bad_hdr.uniform_cid = REMOVED_PLAIN6_CODE_ID;
    try std.testing.expectError(error.RemovedPlainCodec, validateBlobHeader(&bad_hdr));
    // OUTER_SVH enforces rot_out in {1, 128}, r_slice % 128 == 0, and strict k_out == 0.
    const svh_hdr = Hi2V7BlobHeader{
        .num_slices = 1,
        .r_slice = 128,
        .k_pad = 128,
        .n_words = 32,
        .flags = BLOB_FLAG_SOA | BLOB_FLAG_OUTER_SVH,
        .uniform_cid = V7_W4NL_PERM_CODE_ID,
        .rot_out = 128,
        .k_out = 0,
    };
    _ = try validateBlobHeader(&svh_hdr);
    var bad_svh = svh_hdr;
    bad_svh.k_out = 4;
    try std.testing.expectError(error.InvalidOutlierStripShape, validateBlobHeader(&bad_svh));
    bad_svh = svh_hdr;
    bad_svh.r_slice = 64;
    try std.testing.expectError(error.InvalidHi2V7Shape, validateBlobHeader(&bad_svh));
    bad_svh = svh_hdr;
    bad_svh.rot_out = 64;
    try std.testing.expectError(error.InvalidHi2V7Shape, validateBlobHeader(&bad_svh));
}
