// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! HI2 v6 codec families ported from `hi2-v6/hi2/encode_v6.py` and `format_v6.py`:
//! `u24_tri_f2` (cids 9, 10), `u24_q2z` (cid 13), `u24_p3sum_f3..f5`
//! (cids 24, 26, 28, 30), `u24_p4sum` (cids 19, 20, 21, 25, 27, 29, 31),
//! and `plain6`/`plain7`/`plain8` (cids 22, 32, 23).
//!
//! Local `Codec` and `Words` views keep the port standalone and allocation-free.
//! The u24 encoder is the two-pass tail-biting beam Viterbi from the reference
//! with the exact bit packing, fine-bit transitions, codebook tables, and
//! state transitions used by the Python encoder.

const std = @import("std");

pub const TILE_H: usize = 16;
pub const TILE_W: usize = 16;
pub const TILE_ELEMS: usize = TILE_H * TILE_W;
pub const STEPS: usize = 64;
pub const MAX_WORDS: usize = 64;
pub const MAX_BEAM: usize = 16;
const COARSE_CHUNK: u32 = 256;
const MAX_CHUNKS: usize = 16;
const MAX_CANDIDATES: usize = MAX_CHUNKS * MAX_BEAM;
const INF_COST: f32 = 1e30;

pub const U24_K0: [4]u32 = .{ 0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED };
pub const U24_K1: [4]u32 = .{ 0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3 };

pub const DEFAULT_CB3_A: [8]i8 = .{ -38, -20, -10, -3, 3, 10, 20, 38 };
pub const DEFAULT_CB3_B: [8]i8 = .{ -21, -11, -5, -1, 1, 5, 11, 21 };
pub const DEFAULT_CB4_A: [16]i8 = .{
    -54, -40, -30, -23, -17, -12, -7, -2,
    2,   7,   12,  17,  23,  30,  40, 54,
};
pub const DEFAULT_CB4_B: [16]i8 = .{
    -26, -18, -14, -10, -7, -5, -3, -1,
    1,   3,   5,   7,   10, 14, 18, 26,
};

pub const Family = enum(u8) {
    u24_tri = 0,
    u24_q2z = 2,
    u24_p3sum = 3,
    u24_p4sum = 4,
    plain6 = 5,
    plain8 = 6,
    plain7 = 7,
};

pub const U24Family = enum {
    tri,
    q2z,
    p3sum,
    p4sum,
};

pub const Codec = struct {
    code_id: u8,
    name: []const u8,
    n_words: u16,
    ks_c: u8,
    f_bits: u8,
    fam: Family,
    delta: u8,
    bpw_x100: u16,
    sigma_c: f32,
    default_g: f32,
    hip_mode_id: u8,
    cb_pct: u16,

    pub fn bpw(self: Codec) f32 {
        return @as(f32, @floatFromInt(self.bpw_x100)) / 100.0;
    }

    pub fn isPlain(self: Codec) bool {
        return switch (self.fam) {
            .plain6, .plain7, .plain8 => true,
            else => false,
        };
    }

    pub fn coarseWords(self: Codec) usize {
        return (@as(usize, 64) * @as(usize, self.ks_c) + 31) / 32;
    }

    pub fn coarseBits(self: Codec) u32 {
        return 64 * @as(u32, self.ks_c);
    }

    pub fn fineWords(self: Codec) usize {
        return @as(usize, self.n_words) - self.coarseWords();
    }
};

/// Normative descriptor table for the codec families owned by this module.
pub const CODECS: [17]Codec = .{
    .{ .code_id = 9, .name = "u24_tri_f2_k4_d2", .n_words = 32, .ks_c = 8, .f_bits = 2, .fam = .u24_tri, .delta = 2, .bpw_x100 = 400, .sigma_c = 6.856, .default_g = 1.25, .hip_mode_id = 13, .cb_pct = 100 },
    .{ .code_id = 10, .name = "u24_tri_f2_k4p25_d2", .n_words = 34, .ks_c = 9, .f_bits = 2, .fam = .u24_tri, .delta = 2, .bpw_x100 = 425, .sigma_c = 6.856, .default_g = 1.25, .hip_mode_id = 14, .cb_pct = 100 },
    .{ .code_id = 13, .name = "u24_q2z_k4", .n_words = 32, .ks_c = 8, .f_bits = 2, .fam = .u24_q2z, .delta = 4, .bpw_x100 = 400, .sigma_c = 7.681, .default_g = 1.20, .hip_mode_id = 5, .cb_pct = 100 },
    .{ .code_id = 19, .name = "u24_p4sum_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = .u24_p4sum, .delta = 20, .bpw_x100 = 300, .sigma_c = 37.901, .default_g = 1.15, .hip_mode_id = 19, .cb_pct = 100 },
    .{ .code_id = 20, .name = "u24_p4sum_k3p25", .n_words = 26, .ks_c = 9, .f_bits = 1, .fam = .u24_p4sum, .delta = 16, .bpw_x100 = 325, .sigma_c = 35.951, .default_g = 1.20, .hip_mode_id = 20, .cb_pct = 100 },
    .{ .code_id = 21, .name = "u24_p4sum_k4p25", .n_words = 34, .ks_c = 9, .f_bits = 2, .fam = .u24_p4sum, .delta = 10, .bpw_x100 = 425, .sigma_c = 39.205, .default_g = 1.30, .hip_mode_id = 21, .cb_pct = 100 },
    .{ .code_id = 22, .name = "plain6", .n_words = 48, .ks_c = 0, .f_bits = 0, .fam = .plain6, .delta = 0, .bpw_x100 = 600, .sigma_c = 17.900, .default_g = 1.00, .hip_mode_id = 0, .cb_pct = 100 },
    .{ .code_id = 23, .name = "plain8", .n_words = 64, .ks_c = 0, .f_bits = 0, .fam = .plain8, .delta = 0, .bpw_x100 = 800, .sigma_c = 73.320, .default_g = 1.00, .hip_mode_id = 0, .cb_pct = 100 },
    .{ .code_id = 24, .name = "u24_p3sum_f3", .n_words = 40, .ks_c = 8, .f_bits = 3, .fam = .u24_p3sum, .delta = 6, .bpw_x100 = 500, .sigma_c = 28.866, .default_g = 1.35, .hip_mode_id = 22, .cb_pct = 100 },
    .{ .code_id = 25, .name = "u24_p4sum_f3", .n_words = 40, .ks_c = 8, .f_bits = 3, .fam = .u24_p4sum, .delta = 8, .bpw_x100 = 500, .sigma_c = 36.447, .default_g = 1.25, .hip_mode_id = 23, .cb_pct = 100 },
    .{ .code_id = 26, .name = "u24_p3sum_f3_k5p25", .n_words = 42, .ks_c = 9, .f_bits = 3, .fam = .u24_p3sum, .delta = 6, .bpw_x100 = 525, .sigma_c = 34.605, .default_g = 1.40, .hip_mode_id = 24, .cb_pct = 125 },
    .{ .code_id = 27, .name = "u24_p4sum_f3_k5p25", .n_words = 42, .ks_c = 9, .f_bits = 3, .fam = .u24_p4sum, .delta = 8, .bpw_x100 = 525, .sigma_c = 36.447, .default_g = 1.30, .hip_mode_id = 25, .cb_pct = 100 },
    .{ .code_id = 28, .name = "u24_p3sum_f4", .n_words = 48, .ks_c = 8, .f_bits = 4, .fam = .u24_p3sum, .delta = 3, .bpw_x100 = 600, .sigma_c = 28.788, .default_g = 1.45, .hip_mode_id = 26, .cb_pct = 100 },
    .{ .code_id = 29, .name = "u24_p4sum_f4", .n_words = 48, .ks_c = 8, .f_bits = 4, .fam = .u24_p4sum, .delta = 4, .bpw_x100 = 600, .sigma_c = 36.337, .default_g = 1.35, .hip_mode_id = 27, .cb_pct = 100 },
    .{ .code_id = 30, .name = "u24_p3sum_f5", .n_words = 56, .ks_c = 8, .f_bits = 5, .fam = .u24_p3sum, .delta = 2, .bpw_x100 = 700, .sigma_c = 42.149, .default_g = 1.50, .hip_mode_id = 28, .cb_pct = 150 },
    .{ .code_id = 31, .name = "u24_p4sum_f5", .n_words = 56, .ks_c = 8, .f_bits = 5, .fam = .u24_p4sum, .delta = 2, .bpw_x100 = 700, .sigma_c = 36.309, .default_g = 1.40, .hip_mode_id = 29, .cb_pct = 100 },
    .{ .code_id = 32, .name = "plain7", .n_words = 56, .ks_c = 0, .f_bits = 0, .fam = .plain7, .delta = 0, .bpw_x100 = 700, .sigma_c = 36.660, .default_g = 1.00, .hip_mode_id = 0, .cb_pct = 100 },
};

pub fn codecById(cid: u8) !Codec {
    for (CODECS) |codec| {
        if (codec.code_id == cid) return codec;
    }
    return error.UnknownCodecId;
}

pub fn codecByName(name: []const u8) !Codec {
    for (CODECS) |codec| {
        if (std.mem.eql(u8, codec.name, name)) return codec;
    }
    return error.UnknownCodecName;
}

/// Immutable view over packed 32-bit little-endian tile words.
pub const Words = struct {
    raw: []const u32,

    pub fn init(raw: []const u32) Words {
        return .{ .raw = raw };
    }

    pub fn len(self: Words) usize {
        return self.raw.len;
    }

    pub fn get(self: Words, index: usize) u32 {
        return self.raw[index];
    }

    pub fn slice(self: Words, start: usize, count: usize) Words {
        return .{ .raw = self.raw[start..][0..count] };
    }
};

pub const Cb3Tables = struct {
    a: [8]i8,
    b: [8]i8,
};

pub const DecodeOptions = struct {
    strict: bool = true,
    cb3_a: ?[8]i8 = null,
    cb3_b: ?[8]i8 = null,
};

pub const StepResult = struct {
    err: f32,
    fpack: u32,
};

/// Banker's rounding matching Python `round(v * (cb_pct / 100.0))` and HIP
/// `scale_cb<CB_PCT>` clamping to int8 range.
pub fn scaleCb3Table(vals: [8]i8, cb_pct: u16) [8]i8 {
    if (cb_pct == 100) return vals;
    var out: [8]i8 = undefined;
    for (vals, 0..) |v, i| {
        const neg = v < 0;
        const mag: i32 = if (neg) -@as(i32, v) else @as(i32, v);
        const prod: i32 = mag * @as(i32, @intCast(cb_pct));
        var q: i32 = @divTrunc(prod, 100);
        const rem: i32 = @mod(prod, 100);
        if (rem > 50 or (rem == 50 and (@mod(q, 2) == 1))) {
            q += 1;
        }
        const signed: i32 = if (neg) -q else q;
        out[i] = @intCast(std.math.clamp(signed, -127, 127));
    }
    return out;
}

pub fn resolveCb3Tables(codec: Codec, cb3_a: ?[8]i8, cb3_b: ?[8]i8) Cb3Tables {
    return .{
        .a = cb3_a orelse scaleCb3Table(DEFAULT_CB3_A, codec.cb_pct),
        .b = cb3_b orelse scaleCb3Table(DEFAULT_CB3_B, codec.cb_pct),
    };
}

pub fn u24FamilyOf(codec: Codec) !U24Family {
    return switch (codec.fam) {
        .u24_tri => .tri,
        .u24_q2z => .q2z,
        .u24_p3sum => .p3sum,
        .u24_p4sum => .p4sum,
        .plain6, .plain7, .plain8 => error.NotU24Codec,
    };
}

pub fn stateBits(codec: Codec) u32 {
    return 24 - @as(u32, codec.ks_c);
}

pub fn stateMask(codec: Codec) u32 {
    const bits = stateBits(codec);
    return (@as(u32, 1) << @intCast(bits)) - 1;
}

pub fn closeSteps(codec: Codec) u32 {
    const ks = @as(u32, codec.ks_c);
    const m_bits = stateBits(codec);
    return (m_bits + ks - 1) / ks;
}

pub fn nextWindow(codec: Codec, prev_state: u32, branch: u32) u32 {
    const shift: u5 = @intCast(codec.ks_c);
    return ((prev_state << shift) | branch) & 0xFFFFFF;
}

pub fn validateU24Codec(codec: Codec) !void {
    _ = try u24FamilyOf(codec);
    if (codec.ks_c < 4 or codec.ks_c > 12) return error.InvalidU24Codec;
    if (codec.f_bits > 5) return error.InvalidU24Codec;
    if (codec.coarseWords() + 8 * @as(usize, codec.f_bits) != codec.n_words) {
        return error.InvalidU24Codec;
    }
}

fn roundHalfEvenF32(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const fl = @floor(x);
    const frac = x - fl;
    if (frac < 0.5) return fl;
    if (frac > 0.5) return fl + 1.0;
    if (@abs(fl) < 8388608.0) {
        const fli: i64 = @intFromFloat(fl);
        return if (@mod(fli, 2) == 0) fl else fl + 1.0;
    }
    return fl;
}

fn unpackWordToI8(word: u32, dst: *[4]i8) void {
    dst[0] = @bitCast(@as(u8, @truncate(word)));
    dst[1] = @bitCast(@as(u8, @truncate(word >> 8)));
    dst[2] = @bitCast(@as(u8, @truncate(word >> 16)));
    dst[3] = @bitCast(@as(u8, @truncate(word >> 24)));
}

fn packBytesLe(lanes: [4]u32) u32 {
    return (lanes[0] & 0xFF) |
        ((lanes[1] & 0xFF) << 8) |
        ((lanes[2] & 0xFF) << 16) |
        ((lanes[3] & 0xFF) << 24);
}

fn streamBit(words: []const u32, total_bits: u32, pos: i64) u32 {
    const idx: usize = @intCast(@mod(pos, @as(i64, total_bits)));
    return (words[idx >> 5] >> @intCast(31 - (idx & 31))) & 1;
}

fn fineWordScalar(wf: []const u32, fb: u8, t: usize) u32 {
    if (fb == 0) return 0;
    const bit_pos = t * @as(usize, fb);
    const wi = bit_pos >> 3;
    const sb_val: u8 = @intCast(bit_pos & 7);
    const sb: u5 = @intCast(sb_val);
    const lo_b: u8 = @min(fb, @as(u8, 8) - sb_val);
    const lo_mask_byte: u32 = (@as(u32, 1) << @intCast(lo_b)) - 1;
    const lo_m: u32 = lo_mask_byte *% 0x01010101;
    var val: u32 = (wf[wi] >> sb) & lo_m;
    if (lo_b < fb) {
        const hi_b: u8 = fb - lo_b;
        const hi_mask_byte: u32 = (@as(u32, 1) << @intCast(hi_b)) - 1;
        const hi_m: u32 = (hi_mask_byte << @intCast(lo_b)) *% 0x01010101;
        val |= (wf[wi + 1] << @intCast(lo_b)) & hi_m;
    }
    return val;
}

// ---------------------------------------------------------------------------
// Plain codec word packing / unpacking
// ---------------------------------------------------------------------------

pub fn packPlain6Tile(q: []const i8, out_words: []u32) !void {
    if (q.len != TILE_ELEMS) return error.InvalidTileElements;
    if (out_words.len != 48) return error.InvalidWordsLength;
    for (q) |v| {
        if (v < -31 or v > 31) return error.InvalidPlainValue;
    }
    for (0..16) |g| {
        var b0: [4]u32 = undefined;
        var b1: [4]u32 = undefined;
        var b2: [4]u32 = undefined;
        const base = g * 16;
        for (0..4) |lane| {
            const c0: u32 = @intCast(@as(i32, q[base + 0 * 4 + lane]) + 32);
            const c1: u32 = @intCast(@as(i32, q[base + 1 * 4 + lane]) + 32);
            const c2: u32 = @intCast(@as(i32, q[base + 2 * 4 + lane]) + 32);
            const c3: u32 = @intCast(@as(i32, q[base + 3 * 4 + lane]) + 32);
            b0[lane] = (c0 & 0x3F) | ((c1 & 0x03) << 6);
            b1[lane] = ((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4);
            b2[lane] = ((c2 >> 4) & 0x03) | ((c3 & 0x3F) << 2);
        }
        out_words[3 * g + 0] = packBytesLe(b0);
        out_words[3 * g + 1] = packBytesLe(b1);
        out_words[3 * g + 2] = packBytesLe(b2);
    }
}

pub fn unpackPlain6Tile(words: Words, strict: bool, out: *[TILE_ELEMS]i8) !void {
    if (words.len() != 48) return error.InvalidWordsLength;
    for (0..16) |g| {
        const w0 = words.get(3 * g + 0);
        const w1 = words.get(3 * g + 1);
        const w2 = words.get(3 * g + 2);
        const us = [4]u32{
            w0 & 0x3F3F3F3F,
            ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2),
            ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4),
            (w2 >> 2) & 0x3F3F3F3F,
        };
        for (us, 0..) |u, p| {
            const q_w = ((u | 0x80808080) -% 0x20202020) ^ 0x80808080;
            var lanes: [4]i8 = undefined;
            unpackWordToI8(q_w, &lanes);
            if (strict) {
                for (lanes) |v| {
                    if (v < -31) return error.InvalidPlainSentinel;
                }
            }
            out[(g * 4 + p) * 4 ..][0..4].* = lanes;
        }
    }
}

pub fn packPlain7Tile(q: []const i8, out_words: []u32) !void {
    if (q.len != TILE_ELEMS) return error.InvalidTileElements;
    if (out_words.len != 56) return error.InvalidWordsLength;
    for (q) |v| {
        if (v < -63 or v > 63) return error.InvalidPlainValue;
    }
    for (0..8) |g| {
        var b0: [4]u32 = undefined;
        var b1: [4]u32 = undefined;
        var b2: [4]u32 = undefined;
        var b3: [4]u32 = undefined;
        var b4: [4]u32 = undefined;
        var b5: [4]u32 = undefined;
        var b6: [4]u32 = undefined;
        const base = g * 32;
        for (0..4) |lane| {
            const c0: u32 = @intCast(@as(i32, q[base + 0 * 4 + lane]) + 64);
            const c1: u32 = @intCast(@as(i32, q[base + 1 * 4 + lane]) + 64);
            const c2: u32 = @intCast(@as(i32, q[base + 2 * 4 + lane]) + 64);
            const c3: u32 = @intCast(@as(i32, q[base + 3 * 4 + lane]) + 64);
            const c4: u32 = @intCast(@as(i32, q[base + 4 * 4 + lane]) + 64);
            const c5: u32 = @intCast(@as(i32, q[base + 5 * 4 + lane]) + 64);
            const c6: u32 = @intCast(@as(i32, q[base + 6 * 4 + lane]) + 64);
            const c7: u32 = @intCast(@as(i32, q[base + 7 * 4 + lane]) + 64);
            b0[lane] = (c0 & 0x7F) | ((c1 & 0x01) << 7);
            b1[lane] = ((c1 >> 1) & 0x3F) | ((c2 & 0x03) << 6);
            b2[lane] = ((c2 >> 2) & 0x1F) | ((c3 & 0x07) << 5);
            b3[lane] = ((c3 >> 3) & 0x0F) | ((c4 & 0x0F) << 4);
            b4[lane] = ((c4 >> 4) & 0x07) | ((c5 & 0x1F) << 3);
            b5[lane] = ((c5 >> 5) & 0x03) | ((c6 & 0x3F) << 2);
            b6[lane] = ((c6 >> 6) & 0x01) | ((c7 & 0x7F) << 1);
        }
        out_words[7 * g + 0] = packBytesLe(b0);
        out_words[7 * g + 1] = packBytesLe(b1);
        out_words[7 * g + 2] = packBytesLe(b2);
        out_words[7 * g + 3] = packBytesLe(b3);
        out_words[7 * g + 4] = packBytesLe(b4);
        out_words[7 * g + 5] = packBytesLe(b5);
        out_words[7 * g + 6] = packBytesLe(b6);
    }
}

pub fn unpackPlain7Tile(words: Words, strict: bool, out: *[TILE_ELEMS]i8) !void {
    if (words.len() != 56) return error.InvalidWordsLength;
    for (0..8) |g| {
        const base = 7 * g;
        const ws0 = words.get(base + 0);
        const ws1 = words.get(base + 1);
        const ws2 = words.get(base + 2);
        const ws3 = words.get(base + 3);
        const ws4 = words.get(base + 4);
        const ws5 = words.get(base + 5);
        const ws6 = words.get(base + 6);
        const us = [8]u32{
            ws0 & 0x7F7F7F7F,
            ((ws0 >> 7) & 0x01010101) | ((ws1 << 1) & 0x7E7E7E7E),
            ((ws1 >> 6) & 0x03030303) | ((ws2 << 2) & 0x7C7C7C7C),
            ((ws2 >> 5) & 0x07070707) | ((ws3 << 3) & 0x78787878),
            ((ws3 >> 4) & 0x0F0F0F0F) | ((ws4 << 4) & 0x70707070),
            ((ws4 >> 3) & 0x1F1F1F1F) | ((ws5 << 5) & 0x60606060),
            ((ws5 >> 2) & 0x3F3F3F3F) | ((ws6 << 6) & 0x40404040),
            (ws6 >> 1) & 0x7F7F7F7F,
        };
        for (us, 0..) |u, p| {
            const q_w = ((u | 0x80808080) -% 0x40404040) ^ 0x80808080;
            var lanes: [4]i8 = undefined;
            unpackWordToI8(q_w, &lanes);
            if (strict) {
                for (lanes) |v| {
                    if (v < -63) return error.InvalidPlainSentinel;
                }
            }
            out[(g * 8 + p) * 4 ..][0..4].* = lanes;
        }
    }
}

pub fn packPlain8Tile(q: []const i8, out_words: []u32) !void {
    if (q.len != TILE_ELEMS) return error.InvalidTileElements;
    if (out_words.len != 64) return error.InvalidWordsLength;
    for (q) |v| {
        if (v < -127 or v > 127) return error.InvalidPlainValue;
    }
    for (0..64) |t| {
        var lanes: [4]u32 = undefined;
        inline for (0..4) |lane| {
            lanes[lane] = @intCast(@as(u8, @bitCast(q[t * 4 + lane])));
        }
        out_words[t] = packBytesLe(lanes);
    }
}

pub fn unpackPlain8Tile(words: Words, strict: bool, out: *[TILE_ELEMS]i8) !void {
    if (words.len() != 64) return error.InvalidWordsLength;
    for (0..64) |t| {
        var lanes: [4]i8 = undefined;
        unpackWordToI8(words.get(t), &lanes);
        for (&lanes) |*v| {
            if (v.* == -128) {
                if (strict) return error.InvalidPlainSentinel;
                v.* = -127;
            }
        }
        out[t * 4 ..][0..4].* = lanes;
    }
}

pub fn packPlainTile(codec: Codec, q: []const i8, out_words: []u32) !void {
    if (out_words.len != codec.n_words) return error.InvalidWordsLength;
    switch (codec.fam) {
        .plain6 => try packPlain6Tile(q, out_words),
        .plain7 => try packPlain7Tile(q, out_words),
        .plain8 => try packPlain8Tile(q, out_words),
        else => return error.NotPlainCodec,
    }
}

pub fn unpackPlainTile(codec: Codec, words: Words, strict: bool, out: *[TILE_ELEMS]i8) !void {
    if (words.len() != codec.n_words) return error.InvalidWordsLength;
    switch (codec.fam) {
        .plain6 => try unpackPlain6Tile(words, strict, out),
        .plain7 => try unpackPlain7Tile(words, strict, out),
        .plain8 => try unpackPlain8Tile(words, strict, out),
        else => return error.NotPlainCodec,
    }
}

// ---------------------------------------------------------------------------
// u24 trellis codebook, state transitions, packing, decoding, encoding
// ---------------------------------------------------------------------------

fn coarseLanesFor(
    ufam: U24Family,
    window: u32,
    phase: u8,
    tables: Cb3Tables,
) [4]i32 {
    const a: u32 = window *% U24_K0[phase & 3];
    var lanes: [4]i32 = undefined;
    switch (ufam) {
        .tri => {
            const hi = (a >> 4) & 0x0F0F0F0F;
            const lo = a & 0x0F0F0F0F;
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                lanes[v] = @as(i32, @intCast((hi >> sh) & 0xFF)) -
                    @as(i32, @intCast((lo >> sh) & 0xFF));
            }
        },
        .q2z => {
            const cw = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                lanes[v] = @as(i32, @intCast((cw >> sh) & 0xFF)) - 21;
            }
        },
        .p3sum => {
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                const bk: usize = @intCast((a >> sh) & 0xFF);
                lanes[v] = @as(i32, tables.a[(bk >> 5) & 7]) +
                    @as(i32, tables.b[(bk >> 1) & 7]);
            }
        },
        .p4sum => {
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                const bk: usize = @intCast((a >> sh) & 0xFF);
                lanes[v] = @as(i32, DEFAULT_CB4_A[(bk >> 4) & 15]) +
                    @as(i32, DEFAULT_CB4_B[bk & 15]);
            }
        },
    }
    return lanes;
}

pub fn coarseLanes(
    codec: Codec,
    window: u32,
    phase: u8,
    tables: Cb3Tables,
) ![4]i32 {
    return coarseLanesFor(try u24FamilyOf(codec), window, phase, tables);
}

fn evalStepU24(
    ufam: U24Family,
    codec: Codec,
    window: u32,
    phase: u8,
    y: [4]f32,
    tables: Cb3Tables,
) StepResult {
    const base = coarseLanesFor(ufam, window, phase, tables);
    var err: f32 = 0;
    var fpack: u32 = 0;

    if (ufam == .q2z) {
        for (0..4) |v| {
            const c_f: f32 = @floatFromInt(base[v]);
            const yv = y[v];
            const yb = yv - c_f;
            const r = roundHalfEvenF32(yb * 0.25);
            const fc = std.math.clamp(r, 0.0, 3.0);
            const f: i32 = @intFromFloat(fc);
            const tot_i = std.math.clamp(base[v] + 4 * f, -127, 127);
            const tot_f: f32 = @floatFromInt(tot_i);
            const d = tot_f - yv;
            err += d * d;
            fpack |= @as(u32, @intCast(f)) << @intCast(8 * v);
        }
        return .{ .err = err, .fpack = fpack };
    }

    const fb = codec.f_bits;
    const delta_i: i32 = codec.delta;
    const delta_f: f32 = @floatFromInt(codec.delta);
    for (0..4) |v| {
        const c_i = base[v];
        const c_f: f32 = @floatFromInt(c_i);
        const yv = y[v];
        var f: i32 = 0;
        var tot_f: f32 = undefined;
        if (fb == 0) {
            tot_f = c_f;
        } else if (fb == 1) {
            f = if (yv > c_f) 1 else 0;
            const tot_i = std.math.clamp(c_i + delta_i * (2 * f - 1), -127, 127);
            tot_f = @floatFromInt(tot_i);
        } else if (fb == 2) {
            const arg: f32 = (yv - c_f) / (2.0 * delta_f) + 1.5;
            const r = roundHalfEvenF32(arg);
            const fc = std.math.clamp(r, 0.0, 3.0);
            f = @intFromFloat(fc);
            const tot_i = std.math.clamp(c_i + delta_i * (2 * f - 3), -127, 127);
            tot_f = @floatFromInt(tot_i);
        } else {
            const fmax: i32 = (@as(i32, 1) << @intCast(fb)) - 1;
            const bias: i32 = @as(i32, 1) << @intCast(fb - 1);
            const arg: f32 = (yv - c_f) / delta_f;
            const r = roundHalfEvenF32(arg);
            const shifted = r + @as(f32, @floatFromInt(bias));
            const fc = std.math.clamp(shifted, 0.0, @as(f32, @floatFromInt(fmax)));
            f = @intFromFloat(fc);
            const tot_i = std.math.clamp(c_i + delta_i * (f - bias), -127, 127);
            tot_f = @floatFromInt(tot_i);
        }
        if (fb > 0) {
            fpack |= @as(u32, @intCast(f)) << @intCast(8 * v);
        }
        const d = tot_f - yv;
        err += d * d;
    }
    return .{ .err = err, .fpack = fpack };
}

pub fn evalStep(
    codec: Codec,
    window: u32,
    phase: u8,
    y: [4]f32,
    tables: Cb3Tables,
) !StepResult {
    return evalStepU24(try u24FamilyOf(codec), codec, window, phase, y, tables);
}

pub fn packU24Words(
    codec: Codec,
    branches: *const [STEPS]u32,
    fine_fpack: *const [STEPS]u32,
    out_words: []u32,
) !void {
    try validateU24Codec(codec);
    if (out_words.len != codec.n_words) return error.InvalidWordsLength;
    @memset(out_words, 0);

    const ks: usize = codec.ks_c;
    const wc = codec.coarseWords();
    const bc = 64 * ks;
    for (0..wc) |w_idx| {
        var wval: u32 = 0;
        for (0..32) |bit| {
            const pos = w_idx * 32 + bit;
            if (pos >= bc) break;
            const st_idx = pos / ks;
            const j = pos % ks;
            const b = (branches[st_idx] >> @intCast(ks - 1 - j)) & 1;
            wval |= b << @intCast(31 - bit);
        }
        out_words[w_idx] = wval;
    }

    const wf = out_words[wc..];
    const fb = codec.f_bits;
    switch (fb) {
        0 => {},
        1 => {
            for (0..8) |fw_idx| {
                var wval: u32 = 0;
                for (0..8) |s| {
                    wval |= (fine_fpack[fw_idx * 8 + s] & 0x01010101) << @intCast(s);
                }
                wf[fw_idx] = wval;
            }
        },
        2 => {
            for (0..16) |fw_idx| {
                var wval: u32 = 0;
                for (0..4) |s| {
                    wval |= (fine_fpack[fw_idx * 4 + s] & 0x03030303) << @intCast(2 * s);
                }
                wf[fw_idx] = wval;
            }
        },
        4 => {
            for (0..32) |fw_idx| {
                wf[fw_idx] = (fine_fpack[2 * fw_idx] & 0x0F0F0F0F) |
                    ((fine_fpack[2 * fw_idx + 1] & 0x0F0F0F0F) << 4);
            }
        },
        3, 5 => {
            const n_grp_words: usize = fb;
            const fmask_byte: u32 = (@as(u32, 1) << @intCast(fb)) - 1;
            const fmask: u32 = fmask_byte *% 0x01010101;
            for (0..8) |grp| {
                var w_grp: [5]u32 = .{ 0, 0, 0, 0, 0 };
                for (0..8) |k_step| {
                    const fw = fine_fpack[grp * 8 + k_step];
                    const bit_off = k_step * @as(usize, fb);
                    const ib = bit_off >> 3;
                    const sb: u5 = @intCast(bit_off & 7);
                    const lo_b_usize = @min(@as(usize, fb), 8 - @as(usize, sb));
                    const lo_b: u5 = @intCast(lo_b_usize);
                    const lo_mask: u32 = ((@as(u32, 1) << lo_b) - 1) << sb;
                    w_grp[ib] |= ((fw & fmask) << sb) & (lo_mask *% 0x01010101);
                    if (lo_b_usize < fb) {
                        const hi_b: u5 = @intCast(@as(usize, fb) - lo_b_usize);
                        const hi_m: u32 = (((@as(u32, 1) << hi_b) - 1) *% 0x01010101);
                        w_grp[ib + 1] |= ((fw & fmask) >> lo_b) & hi_m;
                    }
                }
                for (0..n_grp_words) |j| {
                    wf[grp * n_grp_words + j] = w_grp[j];
                }
            }
        },
        else => return error.InvalidU24Codec,
    }
}

pub fn decodeU24Tile(
    codec: Codec,
    words: Words,
    options: DecodeOptions,
    out: *[TILE_ELEMS]i8,
) !void {
    try validateU24Codec(codec);
    if (words.len() != codec.n_words) return error.InvalidWordsLength;
    const ufam = try u24FamilyOf(codec);
    const ks: u32 = codec.ks_c;
    const fb: u8 = codec.f_bits;
    const wc = codec.coarseWords();
    const bc = codec.coarseBits();
    const w_coarse = words.raw[0..wc];
    const w_fine = words.raw[wc..];
    const tables = resolveCb3Tables(codec, options.cb3_a, options.cb3_b);
    const delta: i32 = codec.delta;
    const sym: i32 = if (fb > 0) (@as(i32, 1) << @intCast(fb)) - 1 else 0;
    const bias_asym: i32 = if (fb >= 3) (@as(i32, 1) << @intCast(fb - 1)) else 0;

    for (0..STEPS) |t| {
        const end_pos: i64 = @intCast((t + 1) * @as(usize, ks));
        var x: u32 = 0;
        for (0..24) |off| {
            const bit = streamBit(w_coarse, bc, end_pos - 24 + @as(i64, @intCast(off)));
            x = (x << 1) | bit;
        }
        const p: u8 = @intCast(t & 3);
        const a: u32 = x *% U24_K0[p];
        const fw: u32 = fineWordScalar(w_fine, fb, t);
        var lanes: [4]i8 = undefined;
        switch (ufam) {
            .tri => {
                const hi = (a >> 4) & 0x0F0F0F0F;
                const lo = a & 0x0F0F0F0F;
                const hi_t = hi +% (fw *% @as(u32, codec.delta) * 2) +% 0x80808080;
                const lo_t = lo +% ((@as(u32, codec.delta) *% @as(u32, @intCast(sym))) *% 0x01010101);
                unpackWordToI8((hi_t -% lo_t) ^ 0x80808080, &lanes);
            },
            .q2z => {
                const c = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
                const r_w = c +% (fw << 2);
                unpackWordToI8(((r_w | 0x80808080) -% 0x15151515) ^ 0x80808080, &lanes);
            },
            .p3sum, .p4sum => {
                for (0..4) |lane| {
                    const sh: u5 = @intCast(8 * lane);
                    const bk: usize = @intCast((a >> sh) & 0xFF);
                    var val: i32 = if (ufam == .p3sum)
                        @as(i32, tables.a[(bk >> 5) & 7]) + @as(i32, tables.b[(bk >> 1) & 7])
                    else
                        @as(i32, DEFAULT_CB4_A[(bk >> 4) & 15]) + @as(i32, DEFAULT_CB4_B[bk & 15]);
                    const fw_lane: i32 = @intCast((fw >> sh) & 0xFF);
                    if (fb >= 3) {
                        val += delta * (fw_lane - bias_asym);
                    } else if (fb > 0) {
                        val += delta * (2 * fw_lane - sym);
                    }
                    lanes[lane] = @intCast(std.math.clamp(val, -127, 127));
                }
            },
        }
        out[t * 4 ..][0..4].* = lanes;
    }
}

pub fn decodeTile(
    codec: Codec,
    words: Words,
    options: DecodeOptions,
    out: *[TILE_ELEMS]i8,
) !void {
    if (words.len() != codec.n_words) return error.InvalidWordsLength;
    switch (codec.fam) {
        .plain6 => try unpackPlain6Tile(words, options.strict, out),
        .plain7 => try unpackPlain7Tile(words, options.strict, out),
        .plain8 => try unpackPlain8Tile(words, options.strict, out),
        .u24_tri, .u24_q2z, .u24_p3sum, .u24_p4sum => try decodeU24Tile(codec, words, options, out),
    }
}

const Candidate = struct {
    cost: f32,
    state: u32,
    branch: u16,
    prev: u8,
    fpack: u32,
    seq: u32,
};

fn insertChunkBest(
    best: *[MAX_BEAM]Candidate,
    len: *usize,
    limit: usize,
    cand: Candidate,
) void {
    const n = len.*;
    if (n == limit) {
        if (!(cand.cost < best[limit - 1].cost)) return;
        var pos: usize = 0;
        while (pos < limit - 1 and !(cand.cost < best[pos].cost)) : (pos += 1) {}
        var j: usize = limit - 1;
        while (j > pos) : (j -= 1) best[j] = best[j - 1];
        best[pos] = cand;
    } else {
        var pos: usize = 0;
        while (pos < n and !(cand.cost < best[pos].cost)) : (pos += 1) {}
        var j: usize = n;
        while (j > pos) : (j -= 1) best[j] = best[j - 1];
        best[pos] = cand;
        len.* = n + 1;
    }
}

fn candidateLess(a: Candidate, b: Candidate) bool {
    if (a.cost < b.cost) return true;
    if (a.cost > b.cost) return false;
    return a.seq < b.seq;
}

fn encodeU24TileCore(
    codec: Codec,
    ufam: U24Family,
    target: []const f32,
    out_words: []u32,
    out_q: *[TILE_ELEMS]i8,
    tables: Cb3Tables,
) !void {
    try validateU24Codec(codec);
    if (target.len != TILE_ELEMS) return error.InvalidTileElements;
    if (out_words.len != codec.n_words) return error.InvalidWordsLength;

    const ks: u32 = codec.ks_c;
    const m_bits: u32 = 24 - ks;
    const state_mask: u32 = (@as(u32, 1) << @intCast(m_bits)) - 1;
    const n_close: u32 = (m_bits + ks - 1) / ks;
    const bc: u32 = 64 * ks;
    const n_branches: u32 = @as(u32, 1) << @intCast(ks);
    if (n_branches < MAX_BEAM) return error.InvalidU24Codec;
    const b_chunk_u32 = @min(n_branches, COARSE_CHUNK);
    const b_chunk: usize = @intCast(b_chunk_u32);
    const n_chunks: usize = @intCast(n_branches / b_chunk_u32);
    if (n_chunks > MAX_CHUNKS) return error.InvalidU24Codec;

    var cur_cost: [MAX_BEAM]f32 = undefined;
    var cur_state: [MAX_BEAM]u32 = undefined;
    var hist_prev: [STEPS][MAX_BEAM]u8 = undefined;
    var hist_br: [STEPS][MAX_BEAM]u16 = undefined;
    var hist_fp: [STEPS][MAX_BEAM]u32 = undefined;
    var win_branch: [STEPS]u32 = undefined;
    var win_fpack: [STEPS]u32 = undefined;
    var s0: u32 = 0;

    for (0..2) |pass| {
        const start_state: u32 = if (pass == 0) 0 else s0;
        for (0..MAX_BEAM) |slot| {
            cur_cost[slot] = if (slot == 0) 0.0 else INF_COST;
            cur_state[slot] = start_state;
        }

        for (0..STEPS) |t| {
            var req_mask: u32 = 0;
            var req_val: u32 = 0;
            if (pass == 1 and t >= STEPS - @as(usize, @intCast(n_close))) {
                for (0..@as(usize, @intCast(ks))) |j| {
                    const pos: u32 = @intCast(t * @as(usize, @intCast(ks)) + j);
                    if (pos >= bc - m_bits) {
                        const s0_bit: u5 = @intCast(bc - 1 - pos);
                        const b_bit: u32 = @as(u32, 1) << @intCast(ks - 1 - @as(u32, @intCast(j)));
                        req_mask |= b_bit;
                        req_val |= ((start_state >> s0_bit) & 1) * b_bit;
                    }
                }
            }

            const n_prev: usize = if (t == 0) 1 else MAX_BEAM;
            const phase: u8 = @intCast(t & 3);
            const y: [4]f32 = .{
                target[t * 4 + 0],
                target[t * 4 + 1],
                target[t * 4 + 2],
                target[t * 4 + 3],
            };

            var all_cands: [MAX_CANDIDATES]Candidate = undefined;
            var all_len: usize = 0;

            for (0..n_chunks) |chunk| {
                const b0: u32 = @intCast(chunk * b_chunk);
                const k_keep = @min(MAX_BEAM, n_prev * b_chunk);
                var chunk_best: [MAX_BEAM]Candidate = undefined;
                var chunk_len: usize = 0;

                for (0..n_prev) |prev_idx| {
                    const ps = cur_state[prev_idx];
                    const pc = cur_cost[prev_idx];
                    const shift_ks: u5 = @intCast(ks);
                    for (0..b_chunk) |bi| {
                        const branch: u32 = b0 + @as(u32, @intCast(bi));
                        const win: u32 = ((ps << shift_ks) | branch) & 0xFFFFFF;
                        const res = evalStepU24(ufam, codec, win, phase, y, tables);
                        var cost: f32 = pc + res.err;
                        if (req_mask != 0 and (branch & req_mask) != req_val) {
                            cost = INF_COST;
                        }
                        const cand = Candidate{
                            .cost = cost,
                            .state = win & state_mask,
                            .branch = @intCast(branch),
                            .prev = @intCast(prev_idx),
                            .fpack = res.fpack,
                            .seq = 0,
                        };
                        insertChunkBest(&chunk_best, &chunk_len, k_keep, cand);
                    }
                }
                for (0..chunk_len) |ci| {
                    var cand = chunk_best[ci];
                    cand.seq = @intCast(all_len);
                    all_cands[all_len] = cand;
                    all_len += 1;
                }
            }

            if (all_len < MAX_BEAM) return error.InvalidU24Codec;

            var i: usize = 1;
            while (i < all_len) : (i += 1) {
                const key = all_cands[i];
                var j = i;
                while (j > 0 and candidateLess(key, all_cands[j - 1])) : (j -= 1) {
                    all_cands[j] = all_cands[j - 1];
                }
                all_cands[j] = key;
            }

            var eff: [MAX_CANDIDATES]f32 = undefined;
            for (0..all_len) |k| {
                var dup = false;
                for (0..k) |j| {
                    if (all_cands[j].state == all_cands[k].state) {
                        dup = true;
                        break;
                    }
                }
                eff[k] = if (dup) INF_COST else all_cands[k].cost;
            }

            var order: [MAX_CANDIDATES]usize = undefined;
            for (0..all_len) |k| order[k] = k;
            i = 1;
            while (i < all_len) : (i += 1) {
                const key = order[i];
                var j = i;
                while (j > 0) {
                    const a = order[j - 1];
                    const b = key;
                    if (eff[a] > eff[b] or (eff[a] == eff[b] and a > b)) {
                        order[j] = a;
                        j -= 1;
                    } else {
                        break;
                    }
                }
                order[j] = key;
            }

            for (0..MAX_BEAM) |slot| {
                const ci = order[slot];
                cur_cost[slot] = eff[ci];
                cur_state[slot] = all_cands[ci].state;
                hist_prev[t][slot] = all_cands[ci].prev;
                hist_br[t][slot] = all_cands[ci].branch;
                hist_fp[t][slot] = all_cands[ci].fpack;
            }
        }

        if (pass == 0) {
            s0 = cur_state[0] & state_mask;
        } else {
            var cur_slot: usize = 0;
            var ti: usize = STEPS;
            while (ti > 0) {
                ti -= 1;
                win_branch[ti] = hist_br[ti][cur_slot];
                win_fpack[ti] = hist_fp[ti][cur_slot];
                cur_slot = hist_prev[ti][cur_slot];
            }
        }
    }

    try packU24Words(codec, &win_branch, &win_fpack, out_words);
    const opts = DecodeOptions{
        .strict = false,
        .cb3_a = tables.a,
        .cb3_b = tables.b,
    };
    try decodeTile(codec, Words.init(out_words), opts, out_q);
}

pub fn encodeU24TileWithTables(
    codec: Codec,
    target: *const [TILE_ELEMS]f32,
    out_words: []u32,
    out_q: *[TILE_ELEMS]i8,
    tables: Cb3Tables,
) !void {
    const ufam = try u24FamilyOf(codec);
    try encodeU24TileCore(codec, ufam, target[0..], out_words, out_q, tables);
}

pub fn encodeU24Tile(
    codec: Codec,
    target: *const [TILE_ELEMS]f32,
    out_words: []u32,
    out_q: *[TILE_ELEMS]i8,
) !void {
    const tables = resolveCb3Tables(codec, null, null);
    try encodeU24TileWithTables(codec, target, out_words, out_q, tables);
}

pub fn encodeU24Tiles(
    codec: Codec,
    targets: []const f32,
    q_out: []i8,
    words_out: []u32,
) !void {
    if (targets.len % TILE_ELEMS != 0) return error.InvalidTileElements;
    const n_tiles = targets.len / TILE_ELEMS;
    if (q_out.len != targets.len) return error.InvalidBatchQ;
    if (words_out.len != n_tiles * @as(usize, codec.n_words)) return error.InvalidBatchWords;
    const ufam = try u24FamilyOf(codec);
    const tables = resolveCb3Tables(codec, null, null);
    for (0..n_tiles) |tile| {
        const tgt = targets[tile * TILE_ELEMS ..][0..TILE_ELEMS];
        const dst_words = words_out[tile * @as(usize, codec.n_words) ..][0..@as(usize, codec.n_words)];
        const dst_q: *[TILE_ELEMS]i8 = q_out[tile * TILE_ELEMS ..][0..TILE_ELEMS];
        try encodeU24TileCore(codec, ufam, tgt, dst_words, dst_q, tables);
    }
}

// ---------------------------------------------------------------------------
// Plain slab encoder (GPTQ error propagation inside 16-column slab)
// ---------------------------------------------------------------------------

pub fn encodePlainSlab(
    codec: Codec,
    w_slab: []const f32,
    rows: usize,
    u_gg: ?[]const f64,
    scale_r: []const f32,
    q_out: []i8,
    words_out: []u32,
) !void {
    const qmax: i32 = switch (codec.fam) {
        .plain6 => 31,
        .plain7 => 63,
        .plain8 => 127,
        else => return error.NotPlainCodec,
    };
    if (rows == 0 or rows % TILE_H != 0) return error.InvalidPlainSlabRows;
    if (w_slab.len != rows * TILE_W) return error.InvalidPlainSlabShape;
    if (scale_r.len != rows) return error.InvalidPlainSlabShape;
    if (q_out.len != rows * TILE_W) return error.InvalidPlainSlabShape;
    if (words_out.len != (rows / TILE_H) * @as(usize, codec.n_words)) return error.InvalidWordsLength;
    if (u_gg) |ug| {
        if (ug.len != TILE_W * TILE_W) return error.InvalidPlainSlabShape;
    }

    const qmax_f: f32 = @floatFromInt(qmax);
    const min_scale: f32 = 1e-30;
    for (0..rows) |row| {
        var w_work: [TILE_W]f32 = w_slab[row * TILE_W ..][0..TILE_W].*;
        const scale = scale_r[row];
        const safe_sc = @max(scale, min_scale);
        for (0..TILE_W) |col| {
            const col_val = w_work[col];
            var qi: i32 = 0;
            if (scale > 0.0) {
                const ratio = col_val / safe_sc;
                const rounded = roundHalfEvenF32(ratio);
                const clamped = std.math.clamp(rounded, -qmax_f, qmax_f);
                qi = @intFromFloat(clamped);
            }
            q_out[row * TILE_W + col] = @intCast(qi);
            if (u_gg) |ug| {
                if (col + 1 < TILE_W) {
                    const wq: f32 = @as(f32, @floatFromInt(qi)) * scale;
                    const u_ii: f64 = @max(ug[col * TILE_W + col], @as(f64, 1e-12));
                    const e_col: f64 = (@as(f64, col_val) - @as(f64, wq)) / u_ii;
                    for (col + 1..TILE_W) |j| {
                        const upd: f32 = @floatCast(e_col * ug[col * TILE_W + j]);
                        w_work[j] -= upd;
                    }
                }
            }
        }
    }

    const n_tiles = rows / TILE_H;
    for (0..n_tiles) |tile| {
        const q_tile = q_out[tile * TILE_ELEMS ..][0..TILE_ELEMS];
        const out_words = words_out[tile * @as(usize, codec.n_words) ..][0..@as(usize, codec.n_words)];
        try packPlainTile(codec, q_tile, out_words);
    }
}

// ---------------------------------------------------------------------------
// Flat tile container decoder
// ---------------------------------------------------------------------------

pub fn decodeTiles(
    codes: Words,
    tile_off: []const u32,
    tile_code_id: []const u8,
    rows: u32,
    cols: u32,
    options: DecodeOptions,
    out: []i8,
) !void {
    if (rows == 0 or (rows % @as(u32, TILE_H)) != 0 or cols == 0 or (cols % @as(u32, TILE_W)) != 0) {
        return error.InvalidShape;
    }
    const n_rt: usize = rows / @as(u32, TILE_H);
    const n_kt: usize = cols / @as(u32, TILE_W);
    const n_tiles = n_rt * n_kt;
    if (tile_code_id.len != n_tiles or tile_off.len != n_tiles + 1) return error.InvalidTileIndexShape;
    if (tile_off[0] != 0 or @as(usize, tile_off[n_tiles]) != codes.len()) return error.InvalidTileBounds;
    if (out.len != @as(usize, rows) * @as(usize, cols)) return error.InvalidShape;

    const cols_usize: usize = cols;
    var tile_buf: [TILE_ELEMS]i8 = undefined;
    for (0..n_rt) |rt| {
        for (0..n_kt) |kt| {
            const tid = rt * n_kt + kt;
            const codec = try codecById(tile_code_id[tid]);
            const start: usize = tile_off[tid];
            const end: usize = tile_off[tid + 1];
            if (start > end or end > codes.len()) return error.InvalidTileBounds;
            if (end - start != codec.n_words) return error.InvalidWordsLength;
            try decodeTile(codec, codes.slice(start, end - start), options, &tile_buf);
            for (0..TILE_H) |tr| {
                const dst_row = (rt * TILE_H + tr) * cols_usize + kt * TILE_W;
                @memcpy(out[dst_row..][0..TILE_W], tile_buf[tr * TILE_W ..][0..TILE_W]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Reference-vector tests derived from hi2-v6/hi2/format_v6.py and encode_v6.py
// ---------------------------------------------------------------------------

fn fnvUpdate(h0: u32, b: u8) u32 {
    return (h0 ^ b) *% 16777619;
}

fn fnvI8(vals: []const i8) u32 {
    var h: u32 = 2166136261;
    for (vals) |v| {
        h = fnvUpdate(h, @as(u8, @bitCast(v)));
    }
    return h;
}

fn fnvWords(words: []const u32) u32 {
    var h: u32 = 2166136261;
    for (words) |w| {
        for (0..4) |i| {
            const shift: u5 = @intCast(8 * i);
            h = fnvUpdate(h, @as(u8, @truncate(w >> shift)));
        }
    }
    return h;
}

fn encodeTestTarget(i: usize) f32 {
    const bits: u32 = 0x3F000000 | ((@as(u32, @intCast(i)) *% 22695477) & 0x007FFFFF);
    const x: f32 = @bitCast(bits);
    return (x - 0.75) * 256.0;
}

test "codec table covers all listed cids and layouts" {
    const Expected = struct {
        cid: u8,
        name: []const u8,
        n_words: u16,
        bpw_x100: u16,
    };
    const expected = [_]Expected{
        .{ .cid = 9, .name = "u24_tri_f2_k4_d2", .n_words = 32, .bpw_x100 = 400 },
        .{ .cid = 10, .name = "u24_tri_f2_k4p25_d2", .n_words = 34, .bpw_x100 = 425 },
        .{ .cid = 13, .name = "u24_q2z_k4", .n_words = 32, .bpw_x100 = 400 },
        .{ .cid = 19, .name = "u24_p4sum_k3", .n_words = 24, .bpw_x100 = 300 },
        .{ .cid = 20, .name = "u24_p4sum_k3p25", .n_words = 26, .bpw_x100 = 325 },
        .{ .cid = 21, .name = "u24_p4sum_k4p25", .n_words = 34, .bpw_x100 = 425 },
        .{ .cid = 22, .name = "plain6", .n_words = 48, .bpw_x100 = 600 },
        .{ .cid = 23, .name = "plain8", .n_words = 64, .bpw_x100 = 800 },
        .{ .cid = 24, .name = "u24_p3sum_f3", .n_words = 40, .bpw_x100 = 500 },
        .{ .cid = 25, .name = "u24_p4sum_f3", .n_words = 40, .bpw_x100 = 500 },
        .{ .cid = 26, .name = "u24_p3sum_f3_k5p25", .n_words = 42, .bpw_x100 = 525 },
        .{ .cid = 27, .name = "u24_p4sum_f3_k5p25", .n_words = 42, .bpw_x100 = 525 },
        .{ .cid = 28, .name = "u24_p3sum_f4", .n_words = 48, .bpw_x100 = 600 },
        .{ .cid = 29, .name = "u24_p4sum_f4", .n_words = 48, .bpw_x100 = 600 },
        .{ .cid = 30, .name = "u24_p3sum_f5", .n_words = 56, .bpw_x100 = 700 },
        .{ .cid = 31, .name = "u24_p4sum_f5", .n_words = 56, .bpw_x100 = 700 },
        .{ .cid = 32, .name = "plain7", .n_words = 56, .bpw_x100 = 700 },
    };
    try std.testing.expectEqual(@as(usize, 17), CODECS.len);
    for (expected, 0..) |exp, idx| {
        const by_name = try codecByName(exp.name);
        const by_id = try codecById(exp.cid);
        try std.testing.expectEqual(exp.cid, by_name.code_id);
        try std.testing.expectEqual(exp.cid, by_id.code_id);
        try std.testing.expectEqualStrings(exp.name, by_name.name);
        try std.testing.expectEqual(exp.n_words, by_name.n_words);
        try std.testing.expectEqual(exp.bpw_x100, by_name.bpw_x100);
        try std.testing.expectEqual(exp.cid, CODECS[idx].code_id);
        try std.testing.expectEqualStrings(exp.name, CODECS[idx].name);
        try std.testing.expectEqual(exp.n_words, CODECS[idx].n_words);
        try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(exp.bpw_x100)) / 100.0, by_name.bpw(), 1e-6);
        if (!by_name.isPlain()) {
            try std.testing.expectEqual(@as(usize, @intCast(by_name.n_words)), by_name.coarseWords() + 8 * @as(usize, by_name.f_bits));
        }
    }
    try std.testing.expectError(error.UnknownCodecId, codecById(4));
    try std.testing.expectError(error.UnknownCodecName, codecByName("nope"));
}

test "scaleCb3Table matches Python round-half-even and cb_pct scaling" {
    const p125_a = [8]i8{ -48, -25, -12, -4, 4, 12, 25, 48 };
    const p125_b = [8]i8{ -26, -14, -6, -1, 1, 6, 14, 26 };
    const p150_a = [8]i8{ -57, -30, -15, -4, 4, 15, 30, 57 };
    const p150_b = [8]i8{ -32, -16, -8, -2, 2, 8, 16, 32 };
    try std.testing.expectEqualSlices(i8, &DEFAULT_CB3_A, &scaleCb3Table(DEFAULT_CB3_A, 100));
    try std.testing.expectEqualSlices(i8, &DEFAULT_CB3_B, &scaleCb3Table(DEFAULT_CB3_B, 100));
    const got125_a = scaleCb3Table(DEFAULT_CB3_A, 125);
    const got125_b = scaleCb3Table(DEFAULT_CB3_B, 125);
    const got150_a = scaleCb3Table(DEFAULT_CB3_A, 150);
    const got150_b = scaleCb3Table(DEFAULT_CB3_B, 150);
    try std.testing.expectEqualSlices(i8, &p125_a, &got125_a);
    try std.testing.expectEqualSlices(i8, &p125_b, &got125_b);
    try std.testing.expectEqualSlices(i8, &p150_a, &got150_a);
    try std.testing.expectEqualSlices(i8, &p150_b, &got150_b);
    const c26 = try codecById(26);
    const c30 = try codecById(30);
    const t26 = resolveCb3Tables(c26, null, null);
    const t30 = resolveCb3Tables(c30, null, null);
    try std.testing.expectEqualSlices(i8, &p125_a, &t26.a);
    try std.testing.expectEqualSlices(i8, &p150_a, &t30.a);
}

test "conformance decode vectors for all listed codecs" {
    const Vec = struct {
        cid: u8,
        name: []const u8,
        first8: [8]i8,
        fnv: u32,
    };
    const vectors = [_]Vec{
        .{ .cid = 9, .name = "u24_tri_f2_k4_d2", .first8 = .{ 3, 1, 1, 6, 2, -12, 0, 3 }, .fnv = 0xf6c398d9 },
        .{ .cid = 10, .name = "u24_tri_f2_k4p25_d2", .first8 = .{ 0, -4, -8, 12, -5, 11, -6, -4 }, .fnv = 0x06634ab2 },
        .{ .cid = 13, .name = "u24_q2z_k4", .first8 = .{ 0, 2, 6, -7, -3, -9, 7, 2 }, .fnv = 0xe5bf2c8b },
        .{ .cid = 19, .name = "u24_p4sum_k3", .first8 = .{ -6, 35, 55, -50, 3, -40, 17, 21 }, .fnv = 0x5a537978 },
        .{ .cid = 20, .name = "u24_p4sum_k3p25", .first8 = .{ 19, -72, 49, -17, -3, 19, -60, 84 }, .fnv = 0xa5e04415 },
        .{ .cid = 21, .name = "u24_p4sum_k4p25", .first8 = .{ 33, -86, 23, 9, -49, 45, -14, 38 }, .fnv = 0x2a056ea5 },
        .{ .cid = 22, .name = "plain6", .first8 = .{ -21, 16, -11, 26, 28, -16, 5, 25 }, .fnv = 0x3c4a92f6 },
        .{ .cid = 23, .name = "plain8", .first8 = .{ 11, 48, 85, 122, -97, -60, -23, 14 }, .fnv = 0x37243562 },
        .{ .cid = 24, .name = "u24_p3sum_f3", .first8 = .{ -27, 15, 31, -43, -33, -7, 13, 20 }, .fnv = 0x5b2d2543 },
        .{ .cid = 25, .name = "u24_p4sum_f3", .first8 = .{ -34, 23, 43, -46, -41, -4, 21, 25 }, .fnv = 0x14bb2120 },
        .{ .cid = 26, .name = "u24_p3sum_f3_k5p25", .first8 = .{ 4, -75, 36, -26, -6, 36, -16, 62 }, .fnv = 0xb1a0808b },
        .{ .cid = 27, .name = "u24_p4sum_f3_k5p25", .first8 = .{ -5, -88, 41, -17, -3, 27, -20, 68 }, .fnv = 0x90bf7c6d },
        .{ .cid = 28, .name = "u24_p3sum_f4", .first8 = .{ -12, 15, 16, -25, -27, -22, 28, 11 }, .fnv = 0xd209f031 },
        .{ .cid = 29, .name = "u24_p4sum_f4", .first8 = .{ -14, 23, 23, -22, -33, -24, 41, 13 }, .fnv = 0xce76b3f0 },
        .{ .cid = 30, .name = "u24_p3sum_f5", .first8 = .{ -42, 59, 48, -27, -3, -54, 30, 12 }, .fnv = 0xc2323fc1 },
        .{ .cid = 31, .name = "u24_p4sum_f5", .first8 = .{ -36, 55, 45, -10, 3, -46, 29, 11 }, .fnv = 0x071bf9d2 },
        .{ .cid = 32, .name = "plain7", .first8 = .{ -53, -16, 21, 58, -2, -56, 18, -36 }, .fnv = 0x23a0045f },
    };
    for (vectors) |vec| {
        const codec = try codecByName(vec.name);
        try std.testing.expectEqual(vec.cid, codec.code_id);
        const n_bytes: usize = @as(usize, codec.n_words) * 4;
        var raw: [MAX_WORDS * 4]u8 = undefined;
        for (0..n_bytes) |j| raw[j] = @intCast((37 * j + 11) & 0xFF);
        var words: [MAX_WORDS]u32 = undefined;
        for (0..codec.n_words) |wi| {
            const b = raw[wi * 4 ..][0..4];
            words[wi] = @as(u32, b[0]) |
                (@as(u32, b[1]) << 8) |
                (@as(u32, b[2]) << 16) |
                (@as(u32, b[3]) << 24);
        }
        var out: [TILE_ELEMS]i8 = undefined;
        try decodeTile(codec, Words.init(words[0..codec.n_words]), .{ .strict = false }, &out);
        for (0..8) |k| try std.testing.expectEqual(vec.first8[k], out[k]);
        try std.testing.expectEqual(vec.fnv, fnvI8(out[0..]));
    }
}

test "evalStep codebook and state transitions match Python" {
    const c9 = try codecById(9);
    const c10 = try codecById(10);
    try std.testing.expectEqual(@as(u32, 16), stateBits(c9));
    try std.testing.expectEqual(@as(u32, 0xFFFF), stateMask(c9));
    try std.testing.expectEqual(@as(u32, 2), closeSteps(c9));
    try std.testing.expectEqual(@as(u32, 0x123456), nextWindow(c9, 0x1234, 0x56));
    try std.testing.expectEqual(@as(u32, 15), stateBits(c10));
    try std.testing.expectEqual(@as(u32, 0x7FFF), stateMask(c10));
    try std.testing.expectEqual(@as(u32, 2), closeSteps(c10));
    try std.testing.expectEqual(@as(u32, 0x246856), nextWindow(c10, 0x1234, 0x56));

    const EvalVec = struct {
        cid: u8,
        win: u32,
        phase: u8,
        y: [4]f32,
        err: f32,
        fnv_fp: u32,
    };
    const vecs = [_]EvalVec{
        .{ .cid = 9, .win = 0x123456, .phase = 1, .y = .{ 1.5, -2.25, 3.0, -0.5 }, .err = 8.0625, .fnv_fp = 0x02030002 },
        .{ .cid = 13, .win = 0xABCDEF, .phase = 2, .y = .{ 1.5, -2.25, 3.0, -0.5 }, .err = 12.0625, .fnv_fp = 0x03030101 },
        .{ .cid = 24, .win = 0x13579B, .phase = 3, .y = .{ 10.0, -20.0, 30.0, -40.0 }, .err = 597.0, .fnv_fp = 0x00070203 },
        .{ .cid = 25, .win = 0x2468AC, .phase = 0, .y = .{ 10.0, -20.0, 30.0, -40.0 }, .err = 1323.0, .fnv_fp = 0x06070600 },
        .{ .cid = 30, .win = 0x0F1E2D, .phase = 1, .y = .{ 10.5, -20.5, 30.5, -40.5 }, .err = 7.0, .fnv_fp = 0x000F0C1C },
        .{ .cid = 31, .win = 0x0F1E2D, .phase = 1, .y = .{ 10.5, -20.5, 30.5, -40.5 }, .err = 1.0, .fnv_fp = 0x00100C1D },
        .{ .cid = 19, .win = 0x112233, .phase = 2, .y = .{ 5.0, -5.0, 15.0, -15.0 }, .err = 529.0, .fnv_fp = 0x00000001 },
        .{ .cid = 21, .win = 0x445566, .phase = 3, .y = .{ 5.0, -5.0, 15.0, -15.0 }, .err = 395.0, .fnv_fp = 0x00030001 },
    };
    for (vecs) |vec| {
        const codec = try codecById(vec.cid);
        const tables = resolveCb3Tables(codec, null, null);
        const res = try evalStep(codec, vec.win, vec.phase, vec.y, tables);
        try std.testing.expectEqual(vec.fnv_fp, res.fpack);
        try std.testing.expectApproxEqAbs(vec.err, res.err, 1e-4);
    }
}

test "u24 encode known vectors from Python reference" {
    const Vec = struct {
        cid: u8,
        q_fnv: u32,
        w_fnv: u32,
        w0: [4]u32,
        q8: [8]i8,
    };
    const vecs = [_]Vec{
        .{ .cid = 9, .q_fnv = 0x55390175, .w_fnv = 0xb1944f0c, .w0 = .{ 0x62c1f468, 0x2d2ff0b0, 0x68cd8ba1, 0x20a0a54e }, .q8 = .{ -20, 16, 2, -14, 17, 3, -20, 17 } },
        .{ .cid = 10, .q_fnv = 0xef9c0b6a, .w_fnv = 0x661445c3, .w0 = .{ 0x34fcd251, 0x9d0c7f4c, 0x0e7ac321, 0xc7628949 }, .q8 = .{ -21, 6, -4, -11, 18, 4, -14, 21 } },
        .{ .cid = 13, .q_fnv = 0x6f19da41, .w_fnv = 0x3b70c3cf, .w0 = .{ 0x1cce829e, 0x7720ed6c, 0xc8182075, 0xf92ed779 }, .q8 = .{ -17, 10, -13, -10, 17, -3, -10, 21 } },
        .{ .cid = 19, .q_fnv = 0x821a4d5d, .w_fnv = 0xd93ec25c, .w0 = .{ 0x0aabe304, 0x5b282e81, 0xef4f44ae, 0xf2bf48bc }, .q8 = .{ -53, 23, -10, -34, 39, 10, -32, 46 } },
        .{ .cid = 21, .q_fnv = 0x34fae018, .w_fnv = 0xc2cc5c39, .w0 = .{ 0x05360d22, 0xe5ac5c28, 0xdb3c8fa2, 0xd84d1301 }, .q8 = .{ -63, 30, -15, -47, 41, 7, -37, 53 } },
        .{ .cid = 24, .q_fnv = 0x6573c40d, .w_fnv = 0x84fb67ff, .w0 = .{ 0xaf8f3e1f, 0x5313ace8, 0xe1a38785, 0x6df07783 }, .q8 = .{ -61, 14, -10, -42, 42, 2, -35, 55 } },
        .{ .cid = 25, .q_fnv = 0xcca947ca, .w_fnv = 0x47429f56, .w0 = .{ 0xe7f9ee76, 0xa346afab, 0x64c663e5, 0x12d43866 }, .q8 = .{ -64, 24, -11, -46, 41, 1, -36, 57 } },
        .{ .cid = 26, .q_fnv = 0xf6335eae, .w_fnv = 0x79bffd3b, .w0 = .{ 0xf7782dac, 0x4f509a1d, 0xb0393014, 0xaf2bc697 }, .q8 = .{ -63, 26, -10, -48, 40, 4, -35, 55 } },
        .{ .cid = 29, .q_fnv = 0x48ff33bf, .w_fnv = 0xb393ea7c, .w0 = .{ 0x23b7087d, 0x81545887, 0xa33dc10a, 0x08b7b79f }, .q8 = .{ -63, 26, -11, -49, 40, 3, -33, 57 } },
        .{ .cid = 30, .q_fnv = 0x5a40d903, .w_fnv = 0x8845c1fa, .w0 = .{ 0x65f32faa, 0x0d801e37, 0xb2b674f2, 0xa68f6a7f }, .q8 = .{ -64, 27, -11, -49, 41, 4, -34, 57 } },
        .{ .cid = 31, .q_fnv = 0x3d9deeac, .w_fnv = 0xc37e39b4, .w0 = .{ 0xb6c30517, 0x61346bd8, 0xec6cc200, 0xa59bb705 }, .q8 = .{ -63, 27, -12, -49, 41, 3, -34, 56 } },
    };
    for (vecs) |vec| {
        const codec = try codecById(vec.cid);
        var target: [TILE_ELEMS]f32 = undefined;
        for (&target, 0..) |*t, i| t.* = encodeTestTarget(i);
        var out_words: [MAX_WORDS]u32 = undefined;
        var q: [TILE_ELEMS]i8 = undefined;
        try encodeU24Tile(codec, &target, out_words[0..codec.n_words], &q);
        for (0..4) |k| try std.testing.expectEqual(vec.w0[k], out_words[k]);
        try std.testing.expectEqual(vec.w_fnv, fnvWords(out_words[0..codec.n_words]));
        try std.testing.expectEqual(vec.q_fnv, fnvI8(q[0..]));
        for (0..8) |k| try std.testing.expectEqual(vec.q8[k], q[k]);
    }
}

test "plain6/7/8 packing known vectors, roundtrip, and strict sentinels" {
    const PackVec = struct {
        cid: u8,
        lo: i32,
        hi: i32,
        q_fnv: u32,
        w_fnv: u32,
        w0: [4]u32,
    };
    const vecs = [_]PackVec{
        .{ .cid = 22, .lo = -31, .hi = 31, .q_fnv = 0x16e49cea, .w_fnv = 0xeaf917f8, .w0 = .{ 0x69f37dc8, 0x8022c567, 0xbde6123b, 0x87119b25 } },
        .{ .cid = 32, .lo = -63, .hi = 63, .q_fnv = 0x7921747e, .w_fnv = 0xe56bcdc7, .w0 = .{ 0xa872bd88, 0xfea409ee, 0x3467da2c, 0xe59e47e1 } },
        .{ .cid = 23, .lo = -127, .hi = 127, .q_fnv = 0x9ead591b, .w_fnv = 0x9ead591b, .w0 = .{ 0x27f2bd88, 0xfcc7925c, 0xd19c6631, 0xa6703b06 } },
    };
    for (vecs) |vec| {
        const codec = try codecById(vec.cid);
        var q: [TILE_ELEMS]i8 = undefined;
        for (&q, 0..) |*v, i| {
            const range: i32 = vec.hi - vec.lo + 1;
            const m = @mod(@as(i32, @intCast(i * 53 + 7)), range);
            v.* = @intCast(m + vec.lo);
        }
        try std.testing.expectEqual(vec.q_fnv, fnvI8(q[0..]));
        var words: [MAX_WORDS]u32 = undefined;
        try packPlainTile(codec, q[0..], words[0..codec.n_words]);
        for (0..4) |k| try std.testing.expectEqual(vec.w0[k], words[k]);
        try std.testing.expectEqual(vec.w_fnv, fnvWords(words[0..codec.n_words]));
        var back: [TILE_ELEMS]i8 = undefined;
        try unpackPlainTile(codec, Words.init(words[0..codec.n_words]), true, &back);
        try std.testing.expectEqualSlices(i8, q[0..], back[0..]);

        var bad: [TILE_ELEMS]i8 = @splat(0);
        bad[0] = @intCast(vec.lo - 1);
        try std.testing.expectError(error.InvalidPlainValue, packPlainTile(codec, bad[0..], words[0..codec.n_words]));
        if (vec.hi < 127) {
            bad[0] = @intCast(vec.hi + 1);
            try std.testing.expectError(error.InvalidPlainValue, packPlainTile(codec, bad[0..], words[0..codec.n_words]));
        }
    }

    const c6 = try codecById(22);
    const c7 = try codecById(32);
    const c8 = try codecById(23);
    var zero6: [48]u32 = @splat(0);
    var zero7: [56]u32 = @splat(0);
    var all80: [64]u32 = @splat(0x80808080);
    var out: [TILE_ELEMS]i8 = undefined;
    try std.testing.expectError(error.InvalidPlainSentinel, decodeTile(c6, Words.init(&zero6), .{ .strict = true }, &out));
    try decodeTile(c6, Words.init(&zero6), .{ .strict = false }, &out);
    try std.testing.expectEqual(@as(i8, -32), out[0]);
    try std.testing.expectError(error.InvalidPlainSentinel, decodeTile(c7, Words.init(&zero7), .{ .strict = true }, &out));
    try decodeTile(c7, Words.init(&zero7), .{ .strict = false }, &out);
    try std.testing.expectEqual(@as(i8, -64), out[0]);
    try std.testing.expectError(error.InvalidPlainSentinel, decodeTile(c8, Words.init(&all80), .{ .strict = true }, &out));
    try decodeTile(c8, Words.init(&all80), .{ .strict = false }, &out);
    try std.testing.expectEqual(@as(i8, -127), out[0]);
}

test "plain slab encode known vectors, rounding, and GPTQ feedback" {
    var w_slab: [TILE_ELEMS]f32 = undefined;
    for (&w_slab, 0..) |*v, i| {
        const m: i32 = @intCast((i * 29 + 3) % 97);
        v.* = @as(f32, @floatFromInt(m - 48)) * 0.25;
    }
    var scale_r: [TILE_H]f32 = undefined;
    for (&scale_r, 0..) |*s, i| s.* = @as(f32, @floatFromInt((i % 7) + 1)) / 16.0;
    var u_gg: [TILE_W * TILE_W]f64 = undefined;
    for (0..TILE_W) |i| {
        for (0..TILE_W) |j| {
            if (j >= i) {
                const off_part: f64 = if (i == j)
                    0.0
                else
                    0.05 * @as(f64, @floatFromInt(@as(i32, @intCast((i * 3 + j * 5) % 7)) - 3));
                const diag: f64 = if (i == j) 2.0 else 0.0;
                u_gg[i * TILE_W + j] = diag + off_part + 0.001 * @as(f64, @floatFromInt(i));
            } else {
                u_gg[i * TILE_W + j] = 0.0;
            }
        }
    }

    const Vec = struct {
        cid: u8,
        use_gg: bool,
        q_fnv: u32,
        w_fnv: u32,
        w0: [4]u32,
        q8: [8]i8,
    };
    const vecs = [_]Vec{
        .{ .cid = 22, .use_gg = false, .q_fnv = 0x23dd59b3, .w_fnv = 0x4ea923fa, .w0 = .{ 0x7fff0141, 0x101ffb40, 0xa004fffc, 0xff90417f }, .q8 = .{ -31, -31, 31, 31, -31, 12, 31, -31 } },
        .{ .cid = 32, .use_gg = false, .q_fnv = 0xfc3ca80f, .w_fnv = 0x5abf3e36, .w0 = .{ 0xfff40181, 0x407fe600, 0x0020ff09, 0xa9001fee }, .q8 = .{ -63, -63, 52, 63, -63, 12, 63, -63 } },
        .{ .cid = 23, .use_gg = false, .q_fnv = 0x77ed2fc7, .w_fnv = 0x77ed2fc7, .w0 = .{ 0x7f34c081, 0x817f0c98, 0xbc8158e4, 0x08947f30 }, .q8 = .{ -127, -64, 52, 127, -104, 12, 127, -127 } },
        .{ .cid = 32, .use_gg = true, .q_fnv = 0x10712e7d, .w_fnv = 0x4be07a56, .w0 = .{ 0xfff48681, 0x807fe3c0, 0xe220ff4d, 0xaa101fef }, .q8 = .{ -63, -58, 52, 63, -63, 7, 63, -63 } },
    };
    for (vecs) |vec| {
        const codec = try codecById(vec.cid);
        var q_out: [TILE_ELEMS]i8 = undefined;
        var words: [MAX_WORDS]u32 = undefined;
        try encodePlainSlab(
            codec,
            &w_slab,
            TILE_H,
            if (vec.use_gg) &u_gg else null,
            &scale_r,
            &q_out,
            words[0..codec.n_words],
        );
        for (0..4) |k| try std.testing.expectEqual(vec.w0[k], words[k]);
        try std.testing.expectEqual(vec.w_fnv, fnvWords(words[0..codec.n_words]));
        try std.testing.expectEqual(vec.q_fnv, fnvI8(q_out[0..]));
        for (0..8) |k| try std.testing.expectEqual(vec.q8[k], q_out[k]);
    }

    const tie_row = [_]f32{
        0.5,      1.5,      2.5,      3.5,      -0.5,     -1.5,     -2.5,     -3.5,
        4.5,      5.5,      -4.5,     -5.5,     0.499999, 0.500001, -0.499999, -0.500001,
    };
    var w_tie: [TILE_ELEMS]f32 = undefined;
    for (0..TILE_H) |r| {
        for (0..TILE_W) |c| w_tie[r * TILE_W + c] = tie_row[c];
    }
    var scale_ones: [TILE_H]f32 = @splat(1.0);
    const c8 = try codecById(23);
    var q_tie: [TILE_ELEMS]i8 = undefined;
    var words_tie: [64]u32 = undefined;
    try encodePlainSlab(c8, &w_tie, TILE_H, null, &scale_ones, &q_tie, &words_tie);
    const expected_row = [_]i8{ 0, 2, 2, 4, 0, -2, -2, -4, 4, 6, -4, -6, 0, 1, 0, -1 };
    for (0..TILE_H) |r| {
        for (0..TILE_W) |c| try std.testing.expectEqual(expected_row[c], q_tie[r * TILE_W + c]);
    }
}

test "decodeTiles container scatters mixed tiles" {
    const c6 = try codecById(22);
    const c8 = try codecById(23);
    var q0: [TILE_ELEMS]i8 = undefined;
    var q1: [TILE_ELEMS]i8 = undefined;
    for (0..TILE_ELEMS) |i| {
        q0[i] = @intCast(@as(i32, @intCast(i % 63)) - 31);
        q1[i] = @intCast(@as(i32, @intCast((i * 3) % 255)) - 127);
    }
    var codes: [48 + 64]u32 = undefined;
    try packPlainTile(c6, q0[0..], codes[0..48]);
    try packPlainTile(c8, q1[0..], codes[48..112]);
    const tile_off = [_]u32{ 0, 48, 112 };
    const tile_ids = [_]u8{ 22, 23 };
    var out: [TILE_H * 2 * TILE_W]i8 = undefined;
    try decodeTiles(Words.init(&codes), &tile_off, &tile_ids, TILE_H, 2 * TILE_W, .{}, &out);
    for (0..TILE_H) |r| {
        for (0..TILE_W) |c| {
            try std.testing.expectEqual(q0[r * TILE_W + c], out[r * (2 * TILE_W) + c]);
            try std.testing.expectEqual(q1[r * TILE_W + c], out[r * (2 * TILE_W) + TILE_W + c]);
        }
    }
}
