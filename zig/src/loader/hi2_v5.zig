const std = @import("std");
const abi = @import("abi");
const codebooks = @import("codebooks");
const util = @import("util");

/// HI2 v5.0 (`hi2v5`) loader, byte-lane wire packer/unpacker, `R_GROUP=64` K-first repacker,
/// compact `HI2BLOB2` container + TP sharding, `int8row` gather helper, and FP64 reference oracle.
/// Matches `BlivionIaG/hi2` `hi2/format_v5.py` and `docs/format-spec-v5.md` bit-for-bit.
pub const ROW_GROUP: u32 = abi.HIX2_HI2V5_R_GROUP;

/// Normative signed `int8` Lloyd-Max N(0,1) codebooks (ascending logical code order).
pub const GAUSS_LM_I8_2 = codebooks.GAUSS_LM_I8_2;
pub const GAUSS_LM_I8_3 = codebooks.GAUSS_LM_I8_3;
pub const GAUSS_LM_I8_4 = codebooks.GAUSS_LM_I8_4;

pub const HI2_V5_BLOB_MAGIC: [8]u8 = "HI2BLOB2".*;

pub fn validateRotParams(r: u32, k: u32, rot_in: u16, rot_out: u16) !void {
    if (rot_in != 128 and rot_in != 256 and rot_in != 512) return error.InvalidRotIn;
    if (rot_out != 1 and rot_out != 128) return error.InvalidRotOut;
    if (k == 0 or (k % rot_in) != 0) return error.InvalidKAlignment;
    if (r == 0) return error.InvalidRAlignment;
    if (rot_out > 1 and (r % rot_out) != 0) return error.InvalidRAlignment;
}

pub fn rowWordsV5(k: u32, nbits: u8) !u32 {
    if (k == 0) return error.InvalidKAlignment;
    return switch (nbits) {
        2 => if ((k % 16) != 0) error.InvalidKAlignment else (k * 2) / 32,
        3 => if ((k % 32) != 0) error.InvalidKAlignment else (k * 3) / 32,
        4 => if ((k % 8) != 0) error.InvalidKAlignment else (k * 4) / 32,
        8 => if ((k % 4) != 0) error.InvalidKAlignment else k / 4,
        else => error.UnsupportedNbits,
    };
}

pub fn packCb2I8(cb: [4]i8) u32 {
    var w: u32 = 0;
    for (0..4) |i| {
        const qb: u8 = @bitCast(cb[i]);
        w |= @as(u32, qb) << @intCast(i * 8);
    }
    return w;
}

pub fn packCb3I8(cb: [8]i8) struct { pos: u32, neg: u32 } {
    var pos: u32 = 0;
    var neg: u32 = 0;
    for (0..4) |m| {
        const pb: u8 = @bitCast(cb[4 + m]);
        const nb: u8 = @bitCast(cb[3 - m]);
        pos |= @as(u32, pb) << @intCast(m * 8);
        neg |= @as(u32, nb) << @intCast(m * 8);
    }
    return .{ .pos = pos, .neg = neg };
}

pub fn packCb4I8(cb: [16]i8) [4]u32 {
    var words: [4]u32 = @splat(0);
    for (0..4) |wi| {
        var w: u32 = 0;
        for (0..4) |bi| {
            const qb: u8 = @bitCast(cb[wi * 4 + bi]);
            w |= @as(u32, qb) << @intCast(bi * 8);
        }
        words[wi] = w;
    }
    return words;
}

pub inline fn toSm3(asc: u8) u8 {
    return if (asc < 4) (4 | (3 - asc)) else (asc - 4);
}

pub inline fn fromSm3(sm: u8) u8 {
    const neg = (sm & 4) != 0;
    const mag = sm & 3;
    return if (neg) (3 - mag) else (4 + mag);
}

/// Packs logical `hi2v5` codes (`u8` in `{0..2^nbits-1}` for `2/3/4`-bit, or `@bitCast(i8)` in `[-127, +127]`
/// for `8`-bit `plain8`, rejecting `-128` / `0x80`) into byte-lane-interleaved `u32` words.
pub fn packCodesV5(codes: []const u8, nbits: u8, out_words: []u32) !void {
    const k: u32 = @intCast(codes.len);
    const expected_words = try rowWordsV5(k, nbits);
    if (out_words.len != expected_words) return error.LengthMismatch;

    switch (nbits) {
        2 => {
            for (0..(codes.len / 16)) |g| {
                const base = g * 16;
                var w: u32 = 0;
                for (0..4) |b| {
                    const c0 = codes[base + b];
                    const c1 = codes[base + 4 + b];
                    const c2 = codes[base + 8 + b];
                    const c3 = codes[base + 12 + b];
                    if (c0 >= 4 or c1 >= 4 or c2 >= 4 or c3 >= 4) return error.InvalidCode;
                    const byte_val: u32 = @as(u32, c0) | (@as(u32, c1) << 2) | (@as(u32, c2) << 4) | (@as(u32, c3) << 6);
                    w |= byte_val << @intCast(b * 8);
                }
                out_words[g] = w;
            }
        },
        3 => {
            for (0..(codes.len / 32)) |g| {
                const base = g * 32;
                var w0: u32 = 0;
                var w1: u32 = 0;
                var w2: u32 = 0;
                for (0..4) |b| {
                    var sm: [8]u32 = undefined;
                    for (0..8) |q| {
                        const c = codes[base + q * 4 + b];
                        if (c >= 8) return error.InvalidCode;
                        sm[q] = toSm3(c);
                    }
                    const b0: u32 = sm[0] | (sm[1] << 3) | ((sm[2] & 3) << 6);
                    const b1: u32 = (sm[2] >> 2) | (sm[3] << 1) | (sm[4] << 4) | ((sm[5] & 1) << 7);
                    const b2: u32 = (sm[5] >> 1) | (sm[6] << 2) | (sm[7] << 5);
                    const sh: u5 = @intCast(b * 8);
                    w0 |= b0 << sh;
                    w1 |= b1 << sh;
                    w2 |= b2 << sh;
                }
                out_words[g * 3 + 0] = w0;
                out_words[g * 3 + 1] = w1;
                out_words[g * 3 + 2] = w2;
            }
        },
        4 => {
            for (0..(codes.len / 8)) |g| {
                const base = g * 8;
                var w: u32 = 0;
                for (0..4) |b| {
                    const c0 = codes[base + b];
                    const c1 = codes[base + 4 + b];
                    if (c0 >= 16 or c1 >= 16) return error.InvalidCode;
                    const byte_val: u32 = @as(u32, c0) | (@as(u32, c1) << 4);
                    w |= byte_val << @intCast(b * 8);
                }
                out_words[g] = w;
            }
        },
        8 => {
            for (0..(codes.len / 4)) |g| {
                const base = g * 4;
                var w: u32 = 0;
                for (0..4) |b| {
                    const byte_val = codes[base + b];
                    const s: i8 = @bitCast(byte_val);
                    if (s == -128) return error.ForbiddenPlain8Code;
                    w |= @as(u32, byte_val) << @intCast(b * 8);
                }
                out_words[g] = w;
            }
        },
        else => return error.UnsupportedNbits,
    }
}

/// Inverse of `packCodesV5`, recovering logical codes (`u8` indices for `2/3/4`b, `@bitCast(i8)` for `8`b).
pub fn unpackCodesV5(words: []const u32, nbits: u8, out_codes: []u8) !void {
    const k: u32 = @intCast(out_codes.len);
    const expected_words = try rowWordsV5(k, nbits);
    if (words.len != expected_words) return error.LengthMismatch;

    switch (nbits) {
        2 => {
            for (words, 0..) |w, g| {
                const base = g * 16;
                for (0..4) |b| {
                    const bv: u8 = @intCast((w >> @intCast(b * 8)) & 0xFF);
                    out_codes[base + b] = bv & 3;
                    out_codes[base + 4 + b] = (bv >> 2) & 3;
                    out_codes[base + 8 + b] = (bv >> 4) & 3;
                    out_codes[base + 12 + b] = (bv >> 6) & 3;
                }
            }
        },
        3 => {
            for (0..(out_codes.len / 32)) |g| {
                const w0 = words[g * 3 + 0];
                const w1 = words[g * 3 + 1];
                const w2 = words[g * 3 + 2];
                const base = g * 32;
                for (0..4) |b| {
                    const sh: u5 = @intCast(b * 8);
                    const b0: u8 = @intCast((w0 >> sh) & 0xFF);
                    const b1: u8 = @intCast((w1 >> sh) & 0xFF);
                    const b2: u8 = @intCast((w2 >> sh) & 0xFF);
                    out_codes[base + 0 * 4 + b] = fromSm3(b0 & 7);
                    out_codes[base + 1 * 4 + b] = fromSm3((b0 >> 3) & 7);
                    out_codes[base + 2 * 4 + b] = fromSm3(((b0 >> 6) & 3) | ((b1 & 1) << 2));
                    out_codes[base + 3 * 4 + b] = fromSm3((b1 >> 1) & 7);
                    out_codes[base + 4 * 4 + b] = fromSm3((b1 >> 4) & 7);
                    out_codes[base + 5 * 4 + b] = fromSm3(((b1 >> 7) & 1) | ((b2 & 3) << 1));
                    out_codes[base + 6 * 4 + b] = fromSm3((b2 >> 2) & 7);
                    out_codes[base + 7 * 4 + b] = fromSm3((b2 >> 5) & 7);
                }
            }
        },
        4 => {
            for (words, 0..) |w, g| {
                const base = g * 8;
                for (0..4) |b| {
                    const bv: u8 = @intCast((w >> @intCast(b * 8)) & 0xFF);
                    out_codes[base + b] = bv & 0xF;
                    out_codes[base + 4 + b] = bv >> 4;
                }
            }
        },
        8 => {
            for (words, 0..) |w, g| {
                const base = g * 4;
                for (0..4) |b| {
                    const byte_val: u8 = @intCast((w >> @intCast(b * 8)) & 0xFF);
                    const s: i8 = @bitCast(byte_val);
                    if (s == -128) return error.ForbiddenPlain8Code;
                    out_codes[base + b] = byte_val;
                }
            }
        },
        else => return error.UnsupportedNbits,
    }
}

pub const RawHi2V5Tensor = struct {
    r_total: u32,
    k_cols: u32,
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    codes: []const u32,
    block_off: []const u32,
    block_nbits: []const u8,
    row_scale: []const f32,
    col_scale: ?[]const u16 = null,
    cb2_i8: ?[4]i8 = null,
    cb3_i8: ?[8]i8 = null,
    cb4_i8: ?[16]i8 = null,
    col_off: u32 = 0,
    row_off: u32 = 0,
};

pub const RepackedV5Slice = struct {
    allocator: std.mem.Allocator,
    r_total: u32,
    k_cols: u32,
    rot_in: u16,
    rot_out: u16,
    flags: u32,
    col_off: u32,
    row_off: u32,
    cb2_i8: u32,
    cb3_i8_pos: u32,
    cb3_i8_neg: u32,
    cb4_i8: [4]u32,
    kfirst_codes: []u32,
    kfirst_block_off: []u32,
    block_nbits: []u8,
    row_scale: []f32,
    inv_col_scale: ?[]u16,

    pub fn deinit(self: *RepackedV5Slice) void {
        self.allocator.free(self.kfirst_codes);
        self.allocator.free(self.kfirst_block_off);
        self.allocator.free(self.block_nbits);
        self.allocator.free(self.row_scale);
        if (self.inv_col_scale) |ics| self.allocator.free(ics);
    }

    pub fn toDesc(self: *const RepackedV5Slice, base_pointers: struct {
        codes_va: u64,
        block_off_va: u64,
        block_nbits_va: u64,
        row_scale_va: u64,
        inv_col_scale_va: u64,
    }) abi.Hix2Hi2V5Desc {
        return .{
            .codes_va = base_pointers.codes_va,
            .block_off_va = base_pointers.block_off_va,
            .block_nbits_va = base_pointers.block_nbits_va,
            .row_scale_va = base_pointers.row_scale_va,
            .inv_col_scale_va = base_pointers.inv_col_scale_va,
            .cb2_i8 = self.cb2_i8,
            .cb3_i8_pos = self.cb3_i8_pos,
            .cb3_i8_neg = self.cb3_i8_neg,
            .cb4_i8 = self.cb4_i8,
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .flags = self.flags,
            .col_off = self.col_off,
            .row_off = self.row_off,
            .pad = 0,
        };
    }
};

fn computeV5Flags(block_nbits: []const u8) !u32 {
    if (block_nbits.len == 0) return error.EmptyBlocks;
    const first_nb = block_nbits[0];
    var uniform = true;
    var all_plain8 = (first_nb == 8);
    for (block_nbits) |nb| {
        switch (nb) {
            2, 3, 4, 8 => {},
            else => return error.UnsupportedNbits,
        }
        if (nb != first_nb) uniform = false;
        if (nb != 8) all_plain8 = false;
    }
    var flags: u32 = 0;
    if (all_plain8) flags |= abi.HIX2_HI2V5_FLAG_PLAIN8_ONLY;
    if (uniform) flags |= abi.HIX2_HI2V5_FLAG_UNIFORM_NB | (@as(u32, first_nb) << 8);
    return flags;
}

/// Validates and transposes each `R_GROUP = 64` block of `RawHi2V5Tensor` from row-major
/// `[br, wr]` to K-first `[wr, 64]` (zero-padded for trailing partial blocks).
pub fn repackHi2V5Slice(allocator: std.mem.Allocator, raw: RawHi2V5Tensor) !RepackedV5Slice {
    try validateRotParams(raw.r_total, raw.k_cols, raw.rot_in, raw.rot_out);
    const g_r: usize = (raw.r_total + ROW_GROUP - 1) / ROW_GROUP;
    if (raw.block_nbits.len != g_r or raw.block_off.len != g_r + 1) return error.LengthMismatch;
    if (raw.row_scale.len != raw.r_total) return error.LengthMismatch;
    if (raw.block_off[0] != 0 or raw.block_off[g_r] != raw.codes.len) return error.LengthMismatch;

    const flags = try computeV5Flags(raw.block_nbits);

    const kfirst_block_off = try allocator.alloc(u32, g_r + 1);
    errdefer allocator.free(kfirst_block_off);
    const block_nbits = try allocator.alloc(u8, g_r);
    errdefer allocator.free(block_nbits);
    @memcpy(block_nbits, raw.block_nbits);

    var total_kfirst_words: u64 = 0;
    kfirst_block_off[0] = 0;
    for (0..g_r) |g| {
        const nb = raw.block_nbits[g];
        const br: u32 = @min(ROW_GROUP, raw.r_total - @as(u32, @intCast(g)) * ROW_GROUP);
        const wr = try rowWordsV5(raw.k_cols, nb);
        const got_words = raw.block_off[g + 1] - raw.block_off[g];
        if (got_words != @as(u64, br) * wr) return error.LengthMismatch;
        total_kfirst_words += @as(u64, wr) * ROW_GROUP;
        if (total_kfirst_words > std.math.maxInt(u32)) return error.Overflow;
        kfirst_block_off[g + 1] = @intCast(total_kfirst_words);
    }

    const kfirst_codes = try allocator.alloc(u32, @intCast(total_kfirst_words));
    errdefer allocator.free(kfirst_codes);
    @memset(kfirst_codes, 0);

    for (0..g_r) |g| {
        const nb = raw.block_nbits[g];
        const br: usize = @min(ROW_GROUP, raw.r_total - @as(u32, @intCast(g)) * ROW_GROUP);
        const wr: usize = try rowWordsV5(raw.k_cols, nb);
        const src = raw.codes[raw.block_off[g]..raw.block_off[g + 1]];
        const dst = kfirst_codes[kfirst_block_off[g]..kfirst_block_off[g + 1]];
        for (0..br) |lr| {
            for (0..wr) |wi| {
                dst[wi * ROW_GROUP + lr] = src[lr * wr + wi];
            }
        }
    }

    const row_scale = try allocator.alloc(f32, raw.r_total);
    errdefer allocator.free(row_scale);
    @memcpy(row_scale, raw.row_scale);

    var inv_col_scale: ?[]u16 = null;
    if (raw.col_scale) |cs| {
        if (cs.len != raw.k_cols) return error.LengthMismatch;
        const ics = try allocator.alloc(u16, cs.len);
        for (cs, 0..) |bits, i| {
            const v = util.common.f16BitsToF64(bits);
            const inv: f16 = if (v == 0.0) 0.0 else @floatCast(1.0 / v);
            ics[i] = @bitCast(inv);
        }
        inv_col_scale = ics;
    }

    const cb2 = raw.cb2_i8 orelse GAUSS_LM_I8_2;
    const cb3 = raw.cb3_i8 orelse GAUSS_LM_I8_3;
    const cb4 = raw.cb4_i8 orelse GAUSS_LM_I8_4;
    const p3 = packCb3I8(cb3);

    return .{
        .allocator = allocator,
        .r_total = raw.r_total,
        .k_cols = raw.k_cols,
        .rot_in = raw.rot_in,
        .rot_out = raw.rot_out,
        .flags = flags,
        .col_off = raw.col_off,
        .row_off = raw.row_off,
        .cb2_i8 = packCb2I8(cb2),
        .cb3_i8_pos = p3.pos,
        .cb3_i8_neg = p3.neg,
        .cb4_i8 = packCb4I8(cb4),
        .kfirst_codes = kfirst_codes,
        .kfirst_block_off = kfirst_block_off,
        .block_nbits = block_nbits,
        .row_scale = row_scale,
        .inv_col_scale = inv_col_scale,
    };
}

// ---------------------------------------------------------------------------
// Compact HI2BLOB2 Container + TP Slicing
// ---------------------------------------------------------------------------

pub const Hi2V5BlobHeader = extern struct {
    magic: [8]u8 = HI2_V5_BLOB_MAGIC,
    num_experts: u32,
    pad0: u32 = 0,
};

pub const Hi2V5BlobRecord = extern struct {
    codes_off: u64,
    block_off_off: u64,
    block_nbits_off: u64,
    row_scale_off: u64,
    inv_col_scale_off: u64,
    cb2_i8: u32,
    cb3_i8_pos: u32,
    cb3_i8_neg: u32,
    cb4_i8: [4]u32,
    r_total: u32,
    k_cols: u32,
    rot_in: u16,
    rot_out: u16,
    flags: u32,
    col_off: u32,
    row_off: u32,
    pad: u32 = 0,
};

const alignUpU64 = util.common.alignUpU64;

pub fn measureHi2V5BlobHeaderBytes(num_slices: usize) u64 {
    return alignUpU64(@sizeOf(Hi2V5BlobHeader) + @as(u64, num_slices) * @sizeOf(Hi2V5BlobRecord), 128);
}

pub fn measureHi2V5SliceBytes(
    r_total: u32,
    k_cols: u32,
    block_nbits: []const u8,
    has_col_scale: bool,
) !u64 {
    if (r_total == 0 or k_cols == 0) return error.InvalidRAlignment;
    const g_r: usize = (r_total + ROW_GROUP - 1) / ROW_GROUP;
    if (block_nbits.len != g_r) return error.LengthMismatch;
    var total_kfirst_words: u64 = 0;
    for (block_nbits) |nb| {
        const wr = try rowWordsV5(k_cols, nb);
        total_kfirst_words += @as(u64, wr) * ROW_GROUP;
    }
    var bytes: u64 = 0;
    bytes += alignUpU64(total_kfirst_words * 4, 64);
    bytes += alignUpU64((@as(u64, g_r) + 1) * 4, 64);
    bytes += alignUpU64(@as(u64, g_r), 64);
    bytes += alignUpU64(@as(u64, r_total) * 4, 64);
    if (has_col_scale) bytes += alignUpU64(@as(u64, k_cols) * 2, 64);
    return bytes;
}

fn appendBlobAligned64(dst_blob: []u8, cur: *u64, bytes: []const u8) u64 {
    if (bytes.len == 0) return 0;
    const off = cur.*;
    @memcpy(dst_blob[@intCast(off)..][0..bytes.len], bytes);
    cur.* += alignUpU64(@intCast(bytes.len), 64);
    return off;
}

pub fn packHi2V5BlobFromSlices(allocator: std.mem.Allocator, slices: []const RepackedV5Slice) ![]u8 {
    if (slices.len == 0) return error.EmptyBlob;
    var cursor: u64 = alignUpU64(@sizeOf(Hi2V5BlobHeader) + slices.len * @sizeOf(Hi2V5BlobRecord), 128);
    for (slices) |sl| {
        cursor += alignUpU64(sl.kfirst_codes.len * 4, 64);
        cursor += alignUpU64(sl.kfirst_block_off.len * 4, 64);
        cursor += alignUpU64(sl.block_nbits.len, 64);
        cursor += alignUpU64(sl.row_scale.len * 4, 64);
        if (sl.inv_col_scale) |ics| cursor += alignUpU64(ics.len * 2, 64);
    }

    const blob = try allocator.alloc(u8, @intCast(cursor));
    @memset(blob, 0);
    const hdr: *Hi2V5BlobHeader = @ptrCast(@alignCast(blob.ptr));
    hdr.* = .{ .magic = HI2_V5_BLOB_MAGIC, .num_experts = @intCast(slices.len), .pad0 = 0 };
    const recs: [*]Hi2V5BlobRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(Hi2V5BlobHeader)));
    cursor = alignUpU64(@sizeOf(Hi2V5BlobHeader) + slices.len * @sizeOf(Hi2V5BlobRecord), 128);

    for (slices, 0..) |sl, i| {
        const codes_off = appendBlobAligned64(blob, &cursor, std.mem.sliceAsBytes(sl.kfirst_codes));
        const bo_off = appendBlobAligned64(blob, &cursor, std.mem.sliceAsBytes(sl.kfirst_block_off));
        const bnb_off = appendBlobAligned64(blob, &cursor, sl.block_nbits);
        const rs_off = appendBlobAligned64(blob, &cursor, std.mem.sliceAsBytes(sl.row_scale));
        const ics_off = if (sl.inv_col_scale) |ics| appendBlobAligned64(blob, &cursor, std.mem.sliceAsBytes(ics)) else 0;
        recs[i] = .{
            .codes_off = codes_off,
            .block_off_off = bo_off,
            .block_nbits_off = bnb_off,
            .row_scale_off = rs_off,
            .inv_col_scale_off = ics_off,
            .cb2_i8 = sl.cb2_i8,
            .cb3_i8_pos = sl.cb3_i8_pos,
            .cb3_i8_neg = sl.cb3_i8_neg,
            .cb4_i8 = sl.cb4_i8,
            .r_total = sl.r_total,
            .k_cols = sl.k_cols,
            .rot_in = sl.rot_in,
            .rot_out = sl.rot_out,
            .flags = sl.flags,
            .col_off = sl.col_off,
            .row_off = sl.row_off,
            .pad = 0,
        };
    }
    return blob;
}

pub fn fillV5DescsFromBlob(
    blob_bytes: []const u8,
    base_va: u64,
    out_descs: []abi.Hix2Hi2V5Desc,
) !void {
    if (blob_bytes.len < @sizeOf(Hi2V5BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2V5BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_V5_BLOB_MAGIC)) return error.InvalidBlobMagic;
    if (hdr.num_experts != out_descs.len) return error.LengthMismatch;
    if (blob_bytes.len < @sizeOf(Hi2V5BlobHeader) + out_descs.len * @sizeOf(Hi2V5BlobRecord)) return error.InvalidBlob;
    const recs: [*]const Hi2V5BlobRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2V5BlobHeader)));

    for (0..out_descs.len) |i| {
        const r = recs[i];
        out_descs[i] = .{
            .codes_va = base_va + r.codes_off,
            .block_off_va = base_va + r.block_off_off,
            .block_nbits_va = base_va + r.block_nbits_off,
            .row_scale_va = base_va + r.row_scale_off,
            .inv_col_scale_va = if (r.inv_col_scale_off != 0) base_va + r.inv_col_scale_off else 0,
            .cb2_i8 = r.cb2_i8,
            .cb3_i8_pos = r.cb3_i8_pos,
            .cb3_i8_neg = r.cb3_i8_neg,
            .cb4_i8 = r.cb4_i8,
            .r_total = r.r_total,
            .k_cols = r.k_cols,
            .rot_in = r.rot_in,
            .rot_out = r.rot_out,
            .flags = r.flags,
            .col_off = r.col_off,
            .row_off = r.row_off,
            .pad = 0,
        };
    }
}

pub const RowBlockRange = struct {
    block_lo: u32,
    block_hi: u32,
    r_slice: u32,
};

/// Extracts and concatenates one or more 64-row-block-aligned row ranges from each expert
/// in an `HI2BLOB2` container, preserving K-first layout.
pub fn sliceRowRangesV5Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    ranges: []const RowBlockRange,
) ![]u8 {
    if (blob_bytes.len < @sizeOf(Hi2V5BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2V5BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_V5_BLOB_MAGIC)) return error.InvalidBlobMagic;
    const n_exp: usize = hdr.num_experts;
    const recs: [*]const Hi2V5BlobRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2V5BlobHeader)));

    if (ranges.len == 0) return error.InvalidRowSlice;
    var g_total_u64: u64 = 0;
    var r_total_u64: u64 = 0;
    for (ranges, 0..) |rg, ri| {
        if (rg.block_hi <= rg.block_lo or rg.r_slice == 0) return error.InvalidRowSlice;
        const g_seg: usize = rg.block_hi - rg.block_lo;
        if (g_seg != (rg.r_slice + ROW_GROUP - 1) / ROW_GROUP) return error.InvalidRowSlice;
        if (ri + 1 < ranges.len and (rg.r_slice % ROW_GROUP) != 0) return error.InvalidRowSlice;
        g_total_u64 += g_seg;
        r_total_u64 += rg.r_slice;
    }
    if (r_total_u64 > std.math.maxInt(u32)) return error.Overflow;
    const g_total: usize = @intCast(g_total_u64);
    const r_total: u32 = @intCast(r_total_u64);

    var out_slices = try allocator.alloc(RepackedV5Slice, n_exp);
    var initialized: usize = 0;
    errdefer {
        for (out_slices[0..initialized]) |*sl| sl.deinit();
        allocator.free(out_slices);
    }

    for (0..n_exp) |e| {
        const rec = recs[e];
        const g_r: usize = (rec.r_total + ROW_GROUP - 1) / ROW_GROUP;
        const src_bo: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.block_off_off))));
        const src_bnb = blob_bytes.ptr + @as(usize, @intCast(rec.block_nbits_off));
        const src_codes: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.codes_off))));
        const src_rs: [*]const f32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.row_scale_off))));

        var total_words_u64: u64 = 0;
        for (ranges) |rg| {
            const row_start: u32 = rg.block_lo * ROW_GROUP;
            if (rg.block_hi > g_r or row_start + rg.r_slice > rec.r_total) return error.InvalidRowSlice;
            if (rec.rot_out > 1 and ((rg.r_slice % rec.rot_out) != 0 or (row_start % rec.rot_out) != 0)) {
                return error.InvalidRowSlice;
            }
            total_words_u64 += src_bo[rg.block_hi] - src_bo[rg.block_lo];
        }
        if (total_words_u64 > std.math.maxInt(u32)) return error.Overflow;

        const bnb = try allocator.alloc(u8, g_total);
        errdefer allocator.free(bnb);
        const new_bo = try allocator.alloc(u32, g_total + 1);
        errdefer allocator.free(new_bo);
        const codes = try allocator.alloc(u32, @intCast(total_words_u64));
        errdefer allocator.free(codes);
        const rs = try allocator.alloc(f32, r_total);
        errdefer allocator.free(rs);

        new_bo[0] = 0;
        var g_cur: usize = 0;
        var w_cur: u32 = 0;
        var r_cur: usize = 0;
        for (ranges) |rg| {
            const g_seg: usize = rg.block_hi - rg.block_lo;
            @memcpy(bnb[g_cur..][0..g_seg], src_bnb[rg.block_lo..rg.block_hi]);
            const w_base: u32 = src_bo[rg.block_lo];
            const w_end: u32 = src_bo[rg.block_hi];
            for (0..g_seg) |gi| {
                new_bo[g_cur + gi + 1] = w_cur + (src_bo[rg.block_lo + gi + 1] - w_base);
            }
            const seg_words: usize = w_end - w_base;
            @memcpy(codes[w_cur..][0..seg_words], src_codes[w_base..w_end]);
            const row_start: usize = @as(usize, rg.block_lo) * ROW_GROUP;
            @memcpy(rs[r_cur..][0..rg.r_slice], src_rs[row_start..][0..rg.r_slice]);
            g_cur += g_seg;
            w_cur += @intCast(seg_words);
            r_cur += rg.r_slice;
        }

        const new_flags = try computeV5Flags(bnb);
        const last_rg = ranges[ranges.len - 1];
        const last_g_seg: usize = last_rg.block_hi - last_rg.block_lo;
        const tail_br: usize = @min(ROW_GROUP, last_rg.r_slice - @as(u32, @intCast(last_g_seg - 1)) * ROW_GROUP);
        if (tail_br < ROW_GROUP) {
            const last_nb = bnb[g_total - 1];
            const wr = try rowWordsV5(rec.k_cols, last_nb);
            const last_blk = codes[new_bo[g_total - 1]..new_bo[g_total]];
            for (0..wr) |wi| {
                for (tail_br..ROW_GROUP) |lr| last_blk[wi * ROW_GROUP + lr] = 0;
            }
        }

        var ics: ?[]u16 = null;
        if (rec.inv_col_scale_off != 0) {
            const src_ics: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.inv_col_scale_off))));
            const buf = try allocator.alloc(u16, rec.k_cols);
            @memcpy(buf, src_ics[0..rec.k_cols]);
            ics = buf;
        }

        out_slices[e] = .{
            .allocator = allocator,
            .r_total = r_total,
            .k_cols = rec.k_cols,
            .rot_in = rec.rot_in,
            .rot_out = rec.rot_out,
            .flags = new_flags,
            .col_off = rec.col_off,
            .row_off = rec.row_off + ranges[0].block_lo * ROW_GROUP,
            .cb2_i8 = rec.cb2_i8,
            .cb3_i8_pos = rec.cb3_i8_pos,
            .cb3_i8_neg = rec.cb3_i8_neg,
            .cb4_i8 = rec.cb4_i8,
            .kfirst_codes = codes,
            .kfirst_block_off = new_bo,
            .block_nbits = bnb,
            .row_scale = rs,
            .inv_col_scale = ics,
        };
        initialized += 1;
    }

    const res = try packHi2V5BlobFromSlices(allocator, out_slices);
    for (out_slices[0..initialized]) |*sl| sl.deinit();
    allocator.free(out_slices);
    return res;
}

/// Extracts a block-aligned row TP shard `[block_lo .. block_hi)` containing `r_slice` rows
/// from an `HI2BLOB2` container (`block_hi - block_lo == ceil(r_slice / 64)`), preserving K-first layout.
pub fn sliceRowShardedV5Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    block_lo: u32,
    block_hi: u32,
    r_slice: u32,
) ![]u8 {
    return sliceRowRangesV5Blob(allocator, blob_bytes, &.{.{
        .block_lo = block_lo,
        .block_hi = block_hi,
        .r_slice = r_slice,
    }});
}

/// Extracts a split-half (`[gate | up]` -> `[gate_shard | up_shard]`) row TP shard from each expert
/// in an `HI2BLOB2` container where each half is `half_rows` rows (`half_rows % 64 == 0`).
pub fn sliceSplitHalfRowShardedV5Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    half_rows: u32,
    part_block_lo: u32,
    part_block_hi: u32,
    part_r_slice: u32,
) ![]u8 {
    if (half_rows == 0 or (half_rows % ROW_GROUP) != 0) return error.InvalidRowSlice;
    const half_blocks: u32 = half_rows / ROW_GROUP;
    return sliceRowRangesV5Blob(allocator, blob_bytes, &.{
        .{ .block_lo = part_block_lo, .block_hi = part_block_hi, .r_slice = part_r_slice },
        .{ .block_lo = half_blocks + part_block_lo, .block_hi = half_blocks + part_block_hi, .r_slice = part_r_slice },
    });
}

/// Extracts a `rot_in`-aligned column TP shard `[k_lo .. k_lo + k_slice)` from an `HI2BLOB2` container.
pub fn sliceKShardedV5Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    k_lo: u32,
    k_slice: u32,
) ![]u8 {
    if (blob_bytes.len < @sizeOf(Hi2V5BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2V5BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_V5_BLOB_MAGIC)) return error.InvalidBlobMagic;
    const n_exp: usize = hdr.num_experts;
    const recs: [*]const Hi2V5BlobRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2V5BlobHeader)));

    var out_slices = try allocator.alloc(RepackedV5Slice, n_exp);
    var initialized: usize = 0;
    errdefer {
        for (out_slices[0..initialized]) |*sl| sl.deinit();
        allocator.free(out_slices);
    }

    for (0..n_exp) |e| {
        const rec = recs[e];
        if (k_slice == 0 or (k_lo % rec.rot_in) != 0 or (k_slice % rec.rot_in) != 0 or k_lo + k_slice > rec.k_cols) {
            return error.InvalidKAlignment;
        }
        const g_r: usize = (rec.r_total + ROW_GROUP - 1) / ROW_GROUP;
        const src_bo: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.block_off_off))));
        const src_bnb = blob_bytes.ptr + @as(usize, @intCast(rec.block_nbits_off));
        const src_codes: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.codes_off))));
        const src_rs: [*]const f32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.row_scale_off))));

        const bnb = try allocator.alloc(u8, g_r);
        errdefer allocator.free(bnb);
        @memcpy(bnb, src_bnb[0..g_r]);

        const new_bo = try allocator.alloc(u32, g_r + 1);
        errdefer allocator.free(new_bo);
        new_bo[0] = 0;
        var total_w: u64 = 0;
        for (0..g_r) |g| {
            const wr_slice = try rowWordsV5(k_slice, bnb[g]);
            total_w += @as(u64, wr_slice) * ROW_GROUP;
            if (total_w > std.math.maxInt(u32)) return error.Overflow;
            new_bo[g + 1] = @intCast(total_w);
        }

        const codes = try allocator.alloc(u32, @intCast(total_w));
        errdefer allocator.free(codes);
        for (0..g_r) |g| {
            const nb = bnb[g];
            const w_off_k: u32 = if (k_lo == 0) 0 else try rowWordsV5(k_lo, nb);
            const wr_slice = try rowWordsV5(k_slice, nb);
            const src_blk = src_codes[src_bo[g]..src_bo[g + 1]];
            const dst_blk = codes[new_bo[g]..new_bo[g + 1]];
            @memcpy(dst_blk, src_blk[@as(usize, w_off_k) * ROW_GROUP ..][0 .. @as(usize, wr_slice) * ROW_GROUP]);
        }

        const rs = try allocator.alloc(f32, rec.r_total);
        errdefer allocator.free(rs);
        @memcpy(rs, src_rs[0..rec.r_total]);

        var ics: ?[]u16 = null;
        if (rec.inv_col_scale_off != 0) {
            const src_ics: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.inv_col_scale_off))));
            const buf = try allocator.alloc(u16, k_slice);
            @memcpy(buf, src_ics[k_lo..][0..k_slice]);
            ics = buf;
        }

        out_slices[e] = .{
            .allocator = allocator,
            .r_total = rec.r_total,
            .k_cols = k_slice,
            .rot_in = rec.rot_in,
            .rot_out = rec.rot_out,
            .flags = rec.flags,
            .col_off = rec.col_off + k_lo,
            .row_off = rec.row_off,
            .cb2_i8 = rec.cb2_i8,
            .cb3_i8_pos = rec.cb3_i8_pos,
            .cb3_i8_neg = rec.cb3_i8_neg,
            .cb4_i8 = rec.cb4_i8,
            .kfirst_codes = codes,
            .kfirst_block_off = new_bo,
            .block_nbits = bnb,
            .row_scale = rs,
            .inv_col_scale = ics,
        };
        initialized += 1;
    }

    const res = try packHi2V5BlobFromSlices(allocator, out_slices);
    for (out_slices[0..initialized]) |*sl| sl.deinit();
    allocator.free(out_slices);
    return res;
}

/// Extracts every expert slice `s` where `(s % ep_world) == ep_rank` into an `HI2BLOB2` container.
pub fn sliceExpertShardedV5Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    ep_world: u32,
    ep_rank: u32,
) ![]u8 {
    if (ep_world == 0 or ep_rank >= ep_world) return error.InvalidTpWorld;
    if (blob_bytes.len < @sizeOf(Hi2V5BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2V5BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_V5_BLOB_MAGIC) or hdr.num_experts == 0) {
        return error.InvalidBlobMagic;
    }
    if ((hdr.num_experts % ep_world) != 0) return error.InvalidExpertCount;
    const n_exp: usize = hdr.num_experts;
    const n_local: usize = n_exp / @as(usize, ep_world);
    const recs: [*]const Hi2V5BlobRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2V5BlobHeader)));

    var out_slices = try allocator.alloc(RepackedV5Slice, n_local);
    var initialized: usize = 0;
    errdefer {
        for (out_slices[0..initialized]) |*sl| sl.deinit();
        allocator.free(out_slices);
    }

    for (0..n_local) |d| {
        const e = @as(usize, ep_rank) + d * @as(usize, ep_world);
        const rec = recs[e];
        const g_r: usize = (rec.r_total + ROW_GROUP - 1) / ROW_GROUP;
        if (rec.block_off_off + (g_r + 1) * @sizeOf(u32) > blob_bytes.len or
            rec.block_nbits_off + g_r > blob_bytes.len or
            rec.row_scale_off + @as(usize, rec.r_total) * @sizeOf(f32) > blob_bytes.len)
        {
            return error.InvalidBlobBounds;
        }
        const src_bo: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.block_off_off))));
        const total_words: usize = src_bo[g_r];
        if (rec.codes_off + total_words * @sizeOf(u32) > blob_bytes.len) return error.InvalidBlobBounds;
        const src_codes: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.codes_off))));
        const src_bnb = blob_bytes.ptr + @as(usize, @intCast(rec.block_nbits_off));
        const src_rs: [*]const f32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.row_scale_off))));

        const codes = try allocator.alloc(u32, total_words);
        errdefer allocator.free(codes);
        @memcpy(codes, src_codes[0..total_words]);

        const bo = try allocator.alloc(u32, g_r + 1);
        errdefer allocator.free(bo);
        @memcpy(bo, src_bo[0 .. g_r + 1]);

        const bnb = try allocator.alloc(u8, g_r);
        errdefer allocator.free(bnb);
        @memcpy(bnb, src_bnb[0..g_r]);

        const rs = try allocator.alloc(f32, rec.r_total);
        errdefer allocator.free(rs);
        @memcpy(rs, src_rs[0..rec.r_total]);

        var ics: ?[]u16 = null;
        if (rec.inv_col_scale_off != 0) {
            if (rec.inv_col_scale_off + @as(usize, rec.k_cols) * @sizeOf(u16) > blob_bytes.len) return error.InvalidBlobBounds;
            const src_ics: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(rec.inv_col_scale_off))));
            const buf = try allocator.alloc(u16, rec.k_cols);
            @memcpy(buf, src_ics[0..rec.k_cols]);
            ics = buf;
        }

        out_slices[d] = .{
            .allocator = allocator,
            .r_total = rec.r_total,
            .k_cols = rec.k_cols,
            .rot_in = rec.rot_in,
            .rot_out = rec.rot_out,
            .flags = rec.flags,
            .col_off = rec.col_off,
            .row_off = rec.row_off,
            .cb2_i8 = rec.cb2_i8,
            .cb3_i8_pos = rec.cb3_i8_pos,
            .cb3_i8_neg = rec.cb3_i8_neg,
            .cb4_i8 = rec.cb4_i8,
            .kfirst_codes = codes,
            .kfirst_block_off = bo,
            .block_nbits = bnb,
            .row_scale = rs,
            .inv_col_scale = ics,
        };
        initialized += 1;
    }

    const res = try packHi2V5BlobFromSlices(allocator, out_slices);
    for (out_slices[0..initialized]) |*sl| sl.deinit();
    allocator.free(out_slices);
    return res;
}
/// per `format-spec-v5.md` §2.6, rejecting forbidden `-128` entries and non-positive scales.
pub fn dequantInt8RowSlice(
    row_i8: []const i8,
    row_scale_f16: []const u16,
    d: usize,
    row_idx: usize,
    out_f32: []f32,
) !void {
    if (d == 0 or out_f32.len != d) return error.LengthMismatch;
    if (row_idx >= row_scale_f16.len) return error.OutOfBounds;
    if (row_i8.len < (row_idx + 1) * d) return error.LengthMismatch;
    const sc = util.common.f16BitsToF32(row_scale_f16[row_idx]);
    if (!std.math.isFinite(sc) or sc <= 0.0) return error.InvalidRowScale;
    const src = row_i8[row_idx * d ..][0..d];
    for (src, out_f32) |q, *dst| {
        if (q == -128) return error.ForbiddenInt8RowCode;
        dst.* = @as(f32, @floatFromInt(q)) * sc;
    }
}

// ---------------------------------------------------------------------------
// FP64 CPU Reference Oracle (`a8_pertok` & `a16`, `rot_in={128,256,512}`, `rot_out={1,128}`)
// ---------------------------------------------------------------------------

pub const EvalModeV5 = enum {
    a8_pertok,
    a16,
};

fn pwSignF64(seed: u32, idx: u32) f64 {
    const h = (seed ^ idx) *% abi.HIX2_HASH_MUL;
    return if ((h & 0x8000_0000) != 0) -1.0 else 1.0;
}

fn fwhtOrthoInplaceF64(tile: []f64) void {
    const n = tile.len;
    const inv_sqrt_n: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(n)));
    var step: usize = 1;
    while (step < n) : (step <<= 1) {
        var i: usize = 0;
        while (i < n) : (i += step * 2) {
            for (0..step) |k| {
                const a = tile[i + k];
                const b = tile[i + k + step];
                tile[i + k] = a + b;
                tile[i + k + step] = a - b;
            }
        }
    }
    for (tile) |*v| v.* *= inv_sqrt_n;
}

fn roundHalfToEvenF64(x: f64) f64 {
    const f = @floor(x);
    const d = x - f;
    if (d > 0.5) return f + 1.0;
    if (d < 0.5) return f;
    const fi: i64 = @intFromFloat(f);
    return if ((fi & 1) == 0) f else f + 1.0;
}

pub fn evalHi2V5LinearCpuF64(
    allocator: std.mem.Allocator,
    raw: RawHi2V5Tensor,
    x_f16: []const u16,
    m_tokens: u32,
    mode: EvalModeV5,
    out_f16: []u16,
    out_f32_opt: ?[]f32,
) !void {
    try validateRotParams(raw.r_total, raw.k_cols, raw.rot_in, raw.rot_out);
    const k_len: usize = raw.k_cols;
    const r_tot: usize = raw.r_total;
    if (x_f16.len != @as(usize, m_tokens) * k_len) return error.LengthMismatch;
    if (out_f16.len != @as(usize, m_tokens) * r_tot) return error.LengthMismatch;
    if (out_f32_opt) |o32| {
        if (o32.len != @as(usize, m_tokens) * r_tot) return error.LengthMismatch;
    }

    const g_r: usize = (r_tot + ROW_GROUP - 1) / ROW_GROUP;
    if (raw.block_nbits.len != g_r or raw.block_off.len != g_r + 1) return error.LengthMismatch;
    if (raw.row_scale.len != r_tot) return error.LengthMismatch;

    const inv_cs: ?[]f16 = if (raw.col_scale) |cs| blk: {
        if (cs.len != k_len) return error.LengthMismatch;
        const buf = try allocator.alloc(f16, cs.len);
        for (cs, 0..) |bits, i| {
            const v = util.common.f16BitsToF64(bits);
            buf[i] = if (v == 0.0) 0.0 else @floatCast(1.0 / v);
        }
        break :blk buf;
    } else null;
    defer if (inv_cs) |b| allocator.free(b);

    const cb2 = raw.cb2_i8 orelse GAUSS_LM_I8_2;
    const cb3 = raw.cb3_i8 orelse GAUSS_LM_I8_3;
    const cb4 = raw.cb4_i8 orelse GAUSS_LM_I8_4;

    const x_rot = try allocator.alloc(f64, k_len);
    defer allocator.free(x_rot);
    const x_q = try allocator.alloc(i8, k_len);
    defer allocator.free(x_q);
    const y_buf = try allocator.alloc(f64, r_tot);
    defer allocator.free(y_buf);
    const row_codes = try allocator.alloc(u8, k_len);
    defer allocator.free(row_codes);
    const tile_in = try allocator.alloc(f64, raw.rot_in);
    defer allocator.free(tile_in);
    const tile_out = try allocator.alloc(f64, raw.rot_out);
    defer allocator.free(tile_out);

    const num_in_tiles = k_len / raw.rot_in;

    for (0..m_tokens) |m| {
        const x_off = m * k_len;
        for (0..num_in_tiles) |t| {
            for (0..raw.rot_in) |j| {
                const c: u32 = @intCast(t * raw.rot_in + j);
                var v = util.common.f16BitsToF64(x_f16[x_off + c]);
                if (inv_cs) |ics| v *= @floatCast(ics[c]);
                tile_in[j] = v * pwSignF64(abi.HIX2_SEED_COL, raw.col_off + c);
            }
            fwhtOrthoInplaceF64(tile_in);
            @memcpy(x_rot[t * raw.rot_in ..][0..raw.rot_in], tile_in);
        }

        var delta_x: f64 = 0.0;
        if (mode == .a8_pertok) {
            var amax: f64 = 0.0;
            for (x_rot) |v| {
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            delta_x = amax / 127.0;
            const inv_d = if (amax > 0.0) (127.0 / amax) else 0.0;
            for (x_rot, x_q) |v, *qd| {
                const qf = std.math.clamp(roundHalfToEvenF64(v * inv_d), -127.0, 127.0);
                qd.* = @intFromFloat(qf);
            }
        }

        for (0..g_r) |g| {
            const nb = raw.block_nbits[g];
            const wr = try rowWordsV5(raw.k_cols, nb);
            const r0 = g * ROW_GROUP;
            const br = @min(ROW_GROUP, r_tot - r0);
            const blk_words = raw.codes[raw.block_off[g]..raw.block_off[g + 1]];

            for (0..br) |lr| {
                const r = r0 + lr;
                try unpackCodesV5(blk_words[lr * wr ..][0..wr], nb, row_codes);
                const rs: f64 = @floatCast(raw.row_scale[r]);

                if (mode == .a8_pertok) {
                    var acc_i64: i64 = 0;
                    for (0..k_len) |k| {
                        const w_i8: i8 = switch (nb) {
                            2 => cb2[row_codes[k]],
                            3 => cb3[row_codes[k]],
                            4 => cb4[row_codes[k]],
                            8 => blk: {
                                const qv: i8 = @bitCast(row_codes[k]);
                                if (qv == -128) return error.ForbiddenPlain8Code;
                                break :blk qv;
                            },
                            else => return error.UnsupportedNbits,
                        };
                        acc_i64 += @as(i64, x_q[k]) * @as(i64, w_i8);
                    }
                    y_buf[r] = @as(f64, @floatFromInt(acc_i64)) * (delta_x * rs);
                } else {
                    var acc_f64: f64 = 0.0;
                    for (0..k_len) |k| {
                        const w_i8: i8 = switch (nb) {
                            2 => cb2[row_codes[k]],
                            3 => cb3[row_codes[k]],
                            4 => cb4[row_codes[k]],
                            8 => blk: {
                                const qv: i8 = @bitCast(row_codes[k]);
                                if (qv == -128) return error.ForbiddenPlain8Code;
                                break :blk qv;
                            },
                            else => return error.UnsupportedNbits,
                        };
                        const xh: f64 = @floatCast(@as(f16, @floatCast(x_rot[k])));
                        acc_f64 += xh * @as(f64, @floatFromInt(w_i8));
                    }
                    y_buf[r] = acc_f64 * rs;
                }
            }
        }

        if (raw.rot_out > 1) {
            const num_out_tiles = r_tot / raw.rot_out;
            for (0..num_out_tiles) |t| {
                @memcpy(tile_out, y_buf[t * raw.rot_out ..][0..raw.rot_out]);
                fwhtOrthoInplaceF64(tile_out);
                for (0..raw.rot_out) |j| {
                    const r_idx: u32 = @intCast(t * raw.rot_out + j);
                    y_buf[r_idx] = tile_out[j] * pwSignF64(abi.HIX2_SEED_ROW, raw.row_off + r_idx);
                }
            }
        }

        for (0..r_tot) |r| {
            const out_h: f16 = @floatCast(y_buf[r]);
            out_f16[m * r_tot + r] = @bitCast(out_h);
            if (out_f32_opt) |o32| o32[m * r_tot + r] = @floatCast(y_buf[r]);
        }
    }
}

/// Dequantizes an HI2 v5.0 linear weight tensor into row-major `[r_total, k_cols]` FP16 bits (`u16`).
pub fn dequantHi2V5ToF16(
    allocator: std.mem.Allocator,
    raw: RawHi2V5Tensor,
) ![]u16 {
    try validateRotParams(raw.r_total, raw.k_cols, raw.rot_in, raw.rot_out);
    const k_len: usize = raw.k_cols;
    const r_tot: usize = raw.r_total;
    const g_r: usize = (r_tot + ROW_GROUP - 1) / ROW_GROUP;
    if (raw.block_nbits.len != g_r or raw.block_off.len != g_r + 1) return error.LengthMismatch;
    if (raw.row_scale.len != r_tot) return error.LengthMismatch;

    const inv_cs: ?[]f16 = if (raw.col_scale) |cs| blk: {
        if (cs.len != k_len) return error.LengthMismatch;
        const buf = try allocator.alloc(f16, cs.len);
        for (cs, 0..) |bits, i| {
            const v = util.common.f16BitsToF64(bits);
            buf[i] = if (v == 0.0) 0.0 else @floatCast(1.0 / v);
        }
        break :blk buf;
    } else null;
    defer if (inv_cs) |b| allocator.free(b);

    const cb2 = raw.cb2_i8 orelse GAUSS_LM_I8_2;
    const cb3 = raw.cb3_i8 orelse GAUSS_LM_I8_3;
    const cb4 = raw.cb4_i8 orelse GAUSS_LM_I8_4;

    const w_buf = try allocator.alloc(f64, r_tot * k_len);
    defer allocator.free(w_buf);
    const row_codes = try allocator.alloc(u8, k_len);
    defer allocator.free(row_codes);
    const tile_in = try allocator.alloc(f64, raw.rot_in);
    defer allocator.free(tile_in);

    const num_in_tiles = k_len / raw.rot_in;

    for (0..g_r) |g| {
        const nb = raw.block_nbits[g];
        const wr = try rowWordsV5(raw.k_cols, nb);
        const r0 = g * ROW_GROUP;
        const br = @min(ROW_GROUP, r_tot - r0);
        const blk_words = raw.codes[raw.block_off[g]..raw.block_off[g + 1]];

        for (0..br) |lr| {
            const r = r0 + lr;
            try unpackCodesV5(blk_words[lr * wr ..][0..wr], nb, row_codes);
            const rs: f64 = @floatCast(raw.row_scale[r]);
            const row = w_buf[r * k_len ..][0..k_len];

            for (0..k_len) |k| {
                const w_i8: i8 = switch (nb) {
                    2 => cb2[row_codes[k]],
                    3 => cb3[row_codes[k]],
                    4 => cb4[row_codes[k]],
                    8 => blk: {
                        const qv: i8 = @bitCast(row_codes[k]);
                        if (qv == -128) return error.ForbiddenPlain8Code;
                        break :blk qv;
                    },
                    else => return error.UnsupportedNbits,
                };
                row[k] = @as(f64, @floatFromInt(w_i8)) * rs;
            }

            for (0..num_in_tiles) |t| {
                const off = t * raw.rot_in;
                @memcpy(tile_in, row[off..][0..raw.rot_in]);
                fwhtOrthoInplaceF64(tile_in);
                @memcpy(row[off..][0..raw.rot_in], tile_in);
            }

            for (0..k_len) |c| {
                var s = pwSignF64(abi.HIX2_SEED_COL, raw.col_off + @as(u32, @intCast(c)));
                if (inv_cs) |ics| s *= @as(f64, @floatCast(ics[c]));
                row[c] *= s;
            }
        }
    }

    if (raw.rot_out > 1) {
        const tile_out = try allocator.alloc(f64, raw.rot_out);
        defer allocator.free(tile_out);
        const num_out_tiles = r_tot / raw.rot_out;
        for (0..k_len) |c| {
            for (0..num_out_tiles) |t| {
                for (0..raw.rot_out) |j| {
                    tile_out[j] = w_buf[(t * raw.rot_out + j) * k_len + c];
                }
                fwhtOrthoInplaceF64(tile_out);
                for (0..raw.rot_out) |j| {
                    const r_idx: u32 = @intCast(t * raw.rot_out + j);
                    w_buf[r_idx * k_len + c] = tile_out[j] * pwSignF64(abi.HIX2_SEED_ROW, raw.row_off + r_idx);
                }
            }
        }
    }

    const out_f16 = try allocator.alloc(u16, r_tot * k_len);
    for (w_buf, 0..) |v, i| {
        const h: f16 = @floatCast(v);
        out_f16[i] = @bitCast(h);
    }
    return out_f16;
}

// ---------------------------------------------------------------------------
// Deterministic xorshift32 Conformance & Host Unit Tests
// ---------------------------------------------------------------------------

fn swPermB32(src0: u32, src1: u32, sel: u32) u32 {
    var out: u32 = 0;
    for (0..4) |b| {
        const idx = (sel >> @intCast(b * 8)) & 0xFF;
        const val: u32 = if (idx < 4)
            (src1 >> @intCast(idx * 8)) & 0xFF
        else if (idx < 8)
            (src0 >> @intCast((idx - 4) * 8)) & 0xFF
        else if (idx == 0x0C)
            0
        else
            0xFF;
        out |= val << @intCast(b * 8);
    }
    return out;
}

fn xorshift32Step(state: *u32) u32 {
    var s = state.*;
    if (s == 0) s = 1;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    state.* = s;
    return s;
}

test "packCodesV5 / unpackCodesV5 exact round-trip for 2, 3, 4, plain8 + -128 reject" {
    const allocator = std.testing.allocator;
    const k: usize = 256;
    const codes = try allocator.alloc(u8, k);
    defer allocator.free(codes);
    const decoded = try allocator.alloc(u8, k);
    defer allocator.free(decoded);

    for ([_]u8{ 2, 3, 4 }) |nb| {
        const mod: u8 = @as(u8, 1) << @intCast(nb);
        for (codes, 0..) |*dst, i| dst.* = @intCast((i * 11 + nb * 5 + 1) % mod);
        const nw = try rowWordsV5(k, nb);
        const words = try allocator.alloc(u32, nw);
        defer allocator.free(words);

        try packCodesV5(codes, nb, words);
        try unpackCodesV5(words, nb, decoded);
        try std.testing.expectEqualSlices(u8, codes, decoded);
    }

    // plain8 in [-127, +127]
    for (codes, 0..) |*dst, i| {
        const q: i8 = @intCast(@as(isize, @intCast(i % 255)) - 127);
        dst.* = @bitCast(q);
    }
    const nw8 = try rowWordsV5(k, 8);
    const w8 = try allocator.alloc(u32, nw8);
    defer allocator.free(w8);
    try packCodesV5(codes, 8, w8);
    try unpackCodesV5(w8, 8, decoded);
    try std.testing.expectEqualSlices(u8, codes, decoded);

    // Must reject -128 (0x80) on both pack and unpack
    codes[7] = 0x80;
    try std.testing.expectError(error.ForbiddenPlain8Code, packCodesV5(codes, 8, w8));
    w8[3] = 0x0080_0102;
    try std.testing.expectError(error.ForbiddenPlain8Code, unpackCodesV5(w8, 8, decoded));
}

pub const V5_SPLITK_MAX_ELEMS: usize = 2 * 1024 * 1024; // 8 MiB int32 partial buffer per slot

/// Choose Split-K factor for dense HI2 v5 GEMM when N*M tiles underfill GPU CUs.
pub fn chooseV5SplitKForDevice(
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
) u32 {
    const nchunks = k_cols / 128;
    if (nchunks < 8) return 1;
    const bm: u32 = if (m_tokens <= 16) 16 else 32;
    const gx = (m_tokens + bm - 1) / bm;
    const gy = ((r_total + 63) / 64 + 3) / 4;
    const ctas = gx * gy;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    if (ctas == 0 or ctas >= eff_cu) return 1;
    const target_ctas: u32 = eff_cu * 2;
    var max_sk: u32 = 1;
    while (max_sk * 2 <= 8 and ctas * max_sk * 2 <= target_ctas) {
        max_sk *= 2;
    }
    var sk: u32 = max_sk;
    while (sk > 1) : (sk /= 2) {
        if (nchunks >= sk * 4 and @as(usize, sk) * @as(usize, m_tokens) * @as(usize, r_total) <= max_partial_elems) {
            return sk;
        }
    }
    return 1;
}

pub fn chooseV5SplitK(m_tokens: u32, r_total: u32, k_cols: u32, max_partial_elems: usize) u32 {
    return chooseV5SplitKForDevice(m_tokens, r_total, k_cols, 72, max_partial_elems);
}

test "hi2_v5 splitk dispatch" {
    try std.testing.expectEqual(@as(u32, 4), chooseV5SplitK(64, 2048, 2048, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 8), chooseV5SplitK(64, 2048, 4096, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 4), chooseV5SplitK(32, 2048, 2048, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 4), chooseV5SplitK(64, 4096, 2048, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 4), chooseV5SplitK(128, 2048, 2048, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 2), chooseV5SplitK(256, 2048, 2048, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 1), chooseV5SplitK(512, 2048, 2048, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 1), chooseV5SplitK(64, 512, 512, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 2), chooseV5SplitK(64, 288, 1024, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 1), chooseV5SplitK(64, 2048, 2048, 64 * 2048));
    // RDNA3 96-CU saturation checks
    try std.testing.expectEqual(@as(u32, 2), chooseV5SplitKForDevice(256, 2048, 4096, 96, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 2), chooseV5SplitKForDevice(128, 4096, 2048, 96, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 1), chooseV5SplitKForDevice(256, 4096, 2048, 96, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 2), chooseV5SplitKForDevice(160, 4096, 2048, 96, V5_SPLITK_MAX_ELEMS));
    try std.testing.expectEqual(@as(u32, 1), chooseV5SplitKForDevice(160, 4096, 2048, 72, V5_SPLITK_MAX_ELEMS));
}

test "v5 zero-LDS v_perm_b32 unpack matches normative codebooks for 2, 3 (asym), 4, and plain8" {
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
    try std.testing.expectEqual(@as(u32, 0x7F26DA81), packCb2I8(GAUSS_LM_I8_2));
    const def3 = packCb3I8(GAUSS_LM_I8_3);
    try std.testing.expectEqual(@as(u32, 0x7F4F2D0E), def3.pos);
    try std.testing.expectEqual(@as(u32, 0x81B1D3F2), def3.neg);

    // 2-bit: 16 codes -> 1 u32 -> 4x v_perm_b32
    var c2: [16]u8 = undefined;
    for (&c2, 0..) |*c, i| c.* = @intCast((i * 3 + 1) % 4);
    var w2_arr: [1]u32 = undefined;
    try packCodesV5(&c2, 2, &w2_arr);
    const cb2_word = packCb2I8(GAUSS_LM_I8_2);
    for (0..4) |q| {
        const sel = (w2_arr[0] >> @intCast(2 * q)) & 0x03030303;
        const decoded = swPermB32(cb2_word, cb2_word, sel);
        for (0..4) |b| {
            const got: i8 = @bitCast(@as(u8, @intCast((decoded >> @intCast(b * 8)) & 0xFF)));
            try std.testing.expectEqual(GAUSS_LM_I8_2[c2[q * 4 + b]], got);
        }
    }

    // 3-bit asymmetric QAD codebook: 32 codes -> 3 u32 -> 8x single v_perm_b32
    const asym_cb3 = [8]i8{ -127, -80, -44, -15, 13, 46, 78, 126 };
    const p3 = packCb3I8(asym_cb3);
    var c3: [32]u8 = undefined;
    for (&c3, 0..) |*c, i| c.* = @intCast((i * 5 + 2) % 8);
    var w3_arr: [3]u32 = undefined;
    try packCodesV5(&c3, 3, &w3_arr);
    const sels3 = [8]u32{
        w3_arr[0] & 0x07070707,
        (w3_arr[0] >> 3) & 0x07070707,
        ((w3_arr[0] >> 6) & 0x03030303) | ((w3_arr[1] & 0x01010101) << 2),
        (w3_arr[1] >> 1) & 0x07070707,
        (w3_arr[1] >> 4) & 0x07070707,
        ((w3_arr[1] >> 7) & 0x01010101) | ((w3_arr[2] & 0x03030303) << 1),
        (w3_arr[2] >> 2) & 0x07070707,
        (w3_arr[2] >> 5) & 0x07070707,
    };
    for (0..8) |q| {
        const decoded = swPermB32(p3.neg, p3.pos, sels3[q]);
        for (0..4) |b| {
            const got: i8 = @bitCast(@as(u8, @intCast((decoded >> @intCast(b * 8)) & 0xFF)));
            try std.testing.expectEqual(asym_cb3[c3[q * 4 + b]], got);
        }
    }

    // 4-bit: 8 codes -> 1 u32 -> 2x 3-perm SGPR ladder
    var c4: [8]u8 = undefined;
    for (&c4, 0..) |*c, i| c.* = @intCast((i * 7 + 3) % 16);
    var w4_arr: [1]u32 = undefined;
    try packCodesV5(&c4, 4, &w4_arr);
    const cb4_w = packCb4I8(GAUSS_LM_I8_4);
    for (0..2) |q| {
        const z = if (q == 0) w4_arr[0] else (w4_arr[0] >> 4);
        const idx = z & 0x07070707;
        const lo = swPermB32(cb4_w[1], cb4_w[0], idx);
        const hi = swPermB32(cb4_w[3], cb4_w[2], idx);
        const sel = ((z >> 1) & 0x04040404) | 0x03020100;
        const decoded = swPermB32(hi, lo, sel);
        for (0..4) |b| {
            const got: i8 = @bitCast(@as(u8, @intCast((decoded >> @intCast(b * 8)) & 0xFF)));
            try std.testing.expectEqual(GAUSS_LM_I8_4[c4[q * 4 + b]], got);
        }
    }
}

test "HI2 v5.0 conformance vectors, HI2BLOB2, TP row/K sharding, and int8row gather" {
    const allocator = std.testing.allocator;
    const r_total: u32 = 256;
    const k_cols: u32 = 512;
    const g_r: usize = (r_total + ROW_GROUP - 1) / ROW_GROUP; // 4 blocks: {3, 4, 8, 2}
    const blk_nb = [_]u8{ 3, 4, 8, 2 };

    var rng: u32 = 0x2468ACE1;
    var row_scale: [r_total]f32 = undefined;
    for (&row_scale, 0..) |*rs, r| {
        const v = @as(f32, @floatFromInt((xorshift32Step(&rng) % 90) + 10)) * 0.0005;
        rs.* = if ((r % 3) == 0) -v else v;
    }
    var col_scale: [k_cols]u16 = undefined;
    for (&col_scale) |*cs| {
        const h: f16 = @floatCast(0.8 + 0.01 * @as(f64, @floatFromInt(xorshift32Step(&rng) % 40)));
        cs.* = @bitCast(h);
    }

    var codes = std.ArrayList(u32).empty;
    defer codes.deinit(allocator);
    var block_off: [g_r + 1]u32 = undefined;
    var cur_w: u32 = 0;

    const tmp_row = try allocator.alloc(u8, k_cols);
    defer allocator.free(tmp_row);

    for (0..g_r) |g| {
        block_off[g] = cur_w;
        const nb = blk_nb[g];
        const wr = try rowWordsV5(k_cols, nb);
        const ws = try allocator.alloc(u32, wr);
        defer allocator.free(ws);
        for (0..ROW_GROUP) |_| {
            if (nb == 8) {
                for (tmp_row) |*dst| {
                    const q: i8 = @intCast(@as(i32, @intCast(xorshift32Step(&rng) % 255)) - 127);
                    dst.* = @bitCast(q);
                }
            } else {
                const mod: u32 = @as(u32, 1) << @intCast(nb);
                for (tmp_row) |*dst| dst.* = @intCast(xorshift32Step(&rng) % mod);
            }
            try packCodesV5(tmp_row, nb, ws);
            try codes.appendSlice(allocator, ws);
            cur_w += wr;
        }
    }
    block_off[g_r] = cur_w;

    const raw = RawHi2V5Tensor{
        .r_total = r_total,
        .k_cols = k_cols,
        .rot_in = 256,
        .rot_out = 128,
        .codes = codes.items,
        .block_off = &block_off,
        .block_nbits = &blk_nb,
        .row_scale = &row_scale,
        .col_scale = &col_scale,
    };

    var rep = try repackHi2V5Slice(allocator, raw);
    defer rep.deinit();
    try std.testing.expectEqual(@as(u32, 0), rep.flags);

    const blob = try packHi2V5BlobFromSlices(allocator, &.{rep});
    defer allocator.free(blob);
    var descs: [1]abi.Hix2Hi2V5Desc = undefined;
    try fillV5DescsFromBlob(blob, 0x1000_0000, &descs);
    try std.testing.expectEqual(@as(u32, 256), descs[0].r_total);
    try std.testing.expectEqual(@as(u32, 512), descs[0].k_cols);
    try std.testing.expectEqual(@as(u16, 256), descs[0].rot_in);
    try std.testing.expectEqual(@as(u16, 128), descs[0].rot_out);
    try std.testing.expect(descs[0].inv_col_scale_va != 0);

    // Row-shard upper half [blocks 2..4) -> plain8 + 2bit, 128 rows
    const row_sl = try sliceRowShardedV5Blob(allocator, blob, 2, 4, 128);
    defer allocator.free(row_sl);
    var rdescs: [1]abi.Hix2Hi2V5Desc = undefined;
    try fillV5DescsFromBlob(row_sl, 0x2000_0000, &rdescs);
    try std.testing.expectEqual(@as(u32, 128), rdescs[0].r_total);
    try std.testing.expectEqual(@as(u32, 128), rdescs[0].row_off);

    // K-shard upper half [256..512) -> aligned to rot_in=256
    const k_sl = try sliceKShardedV5Blob(allocator, blob, 256, 256);
    defer allocator.free(k_sl);
    var kdescs: [1]abi.Hix2Hi2V5Desc = undefined;
    try fillV5DescsFromBlob(k_sl, 0x3000_0000, &kdescs);
    try std.testing.expectEqual(@as(u32, 256), kdescs[0].k_cols);
    try std.testing.expectEqual(@as(u32, 256), kdescs[0].col_off);

    // Eval parity between A8 pertok and A16 CPU oracles
    const x_f16 = try allocator.alloc(u16, 2 * k_cols);
    defer allocator.free(x_f16);
    for (x_f16) |*dst| {
        const f: f16 = @floatCast((@as(f64, @floatFromInt(xorshift32Step(&rng) % 2001)) - 1000.0) * 0.001);
        dst.* = @bitCast(f);
    }
    const out_a8 = try allocator.alloc(u16, 2 * r_total);
    defer allocator.free(out_a8);
    const out_a16 = try allocator.alloc(u16, 2 * r_total);
    defer allocator.free(out_a16);
    try evalHi2V5LinearCpuF64(allocator, raw, x_f16, 2, .a8_pertok, out_a8, null);
    try evalHi2V5LinearCpuF64(allocator, raw, x_f16, 2, .a16, out_a16, null);

    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (out_a8, out_a16) |a, b| {
        const fa = util.common.f16BitsToF64(a);
        const fb = util.common.f16BitsToF64(b);
        diff_sq += (fa - fb) * (fa - fb);
        ref_sq += fb * fb;
    }
    const rel_l2 = @sqrt(diff_sq / @max(ref_sq, 1e-12));
    try std.testing.expect(rel_l2 < 0.02);

    // int8row lookup gather + -128 rejection
    const row_i8 = [_]i8{ 10, -20, 30, -127, 0, 127, -1, 1 };
    const row_sc16 = [_]u16{ @bitCast(@as(f16, 0.25)), @bitCast(@as(f16, 0.5)) };
    var gathered: [4]f32 = undefined;
    try dequantInt8RowSlice(&row_i8, &row_sc16, 4, 1, &gathered);
    try std.testing.expectEqualSlices(f32, &.{ 0.0, 63.5, -0.5, 0.5 }, &gathered);
    const bad_row_i8 = [_]i8{ 10, -128, 30, 40 };
    try std.testing.expectError(error.ForbiddenInt8RowCode, dequantInt8RowSlice(&bad_row_i8, &row_sc16, 4, 0, &gathered));
}

test "dequantHi2V5ToF16 matches evalHi2V5LinearCpuF64 for rot_out=1 and rot_out=128" {
    const allocator = std.testing.allocator;
    const r_total: u32 = 128;
    const k_cols: u32 = 256;
    const g_r: usize = r_total / ROW_GROUP;
    const blk_nb = [_]u8{ 4, 4 };
    var blk_off = [_]u32{ 0, 0, 0 };
    var tot_words: usize = 0;
    for (blk_nb, 0..) |nb, g| {
        blk_off[g] = @intCast(tot_words);
        tot_words += ROW_GROUP * try rowWordsV5(k_cols, nb);
    }
    blk_off[g_r] = @intCast(tot_words);

    const codes = try allocator.alloc(u32, tot_words);
    defer allocator.free(codes);
    const row_codes = try allocator.alloc(u8, k_cols);
    defer allocator.free(row_codes);
    var rng: u32 = 0x1357_9BDF;
    for (0..g_r) |g| {
        const nb = blk_nb[g];
        const wr = try rowWordsV5(k_cols, nb);
        const bw = codes[blk_off[g]..blk_off[g + 1]];
        for (0..ROW_GROUP) |lr| {
            for (row_codes) |*c| c.* = @intCast(xorshift32Step(&rng) & 15);
            try packCodesV5(row_codes, nb, bw[lr * wr ..][0..wr]);
        }
    }

    var row_scale: [r_total]f32 = undefined;
    for (&row_scale) |*rs| {
        rs.* = 0.01 + (@as(f32, @floatFromInt(xorshift32Step(&rng) % 400)) * 0.0001);
    }
    var col_scale: [k_cols]u16 = undefined;
    for (&col_scale) |*cs| {
        const f: f16 = @floatCast(0.5 + @as(f64, @floatFromInt(xorshift32Step(&rng) % 500)) * 0.002);
        cs.* = @bitCast(f);
    }
    const cb4_custom = [16]i8{ -96, -72, -55, -40, -28, -18, -10, -3, 3, 10, 18, 28, 40, 55, 72, 96 };

    const x_f16 = try allocator.alloc(u16, 2 * k_cols);
    defer allocator.free(x_f16);
    for (x_f16) |*dst| {
        const f: f16 = @floatCast((@as(f64, @floatFromInt(xorshift32Step(&rng) % 2001)) - 1000.0) * 0.001);
        dst.* = @bitCast(f);
    }

    for ([_]u16{ 1, 128 }) |rot_out| {
        const raw = RawHi2V5Tensor{
            .r_total = r_total,
            .k_cols = k_cols,
            .rot_in = 128,
            .rot_out = rot_out,
            .codes = codes,
            .block_off = &blk_off,
            .block_nbits = &blk_nb,
            .row_scale = &row_scale,
            .col_scale = &col_scale,
            .cb4_i8 = cb4_custom,
        };
        const ref_out = try allocator.alloc(u16, 2 * r_total);
        defer allocator.free(ref_out);
        try evalHi2V5LinearCpuF64(allocator, raw, x_f16, 2, .a16, ref_out, null);

        const w_f16 = try dequantHi2V5ToF16(allocator, raw);
        defer allocator.free(w_f16);

        var diff_sq: f64 = 0.0;
        var ref_sq: f64 = 0.0;
        for (0..2) |m| {
            for (0..r_total) |r| {
                var dot: f64 = 0.0;
                for (0..k_cols) |c| {
                    dot += util.common.f16BitsToF64(x_f16[m * k_cols + c]) * util.common.f16BitsToF64(w_f16[r * k_cols + c]);
                }
                const rv = util.common.f16BitsToF64(ref_out[m * r_total + r]);
                diff_sq += (dot - rv) * (dot - rv);
                ref_sq += rv * rv;
            }
        }
        try std.testing.expect(@sqrt(diff_sq / @max(ref_sq, 1e-12)) < 0.02);
    }
}
