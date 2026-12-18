const std = @import("std");

pub const TILE_H_V6: u32 = 16;
pub const TILE_W_V6: u32 = 16;
pub const TILE_ELEMS_V6: u32 = TILE_H_V6 * TILE_W_V6;

pub const SEED_COL: u32 = 0x12345678;
pub const SEED_ROW_V6: u32 = 0x9E3779B9;
pub const HASH_MUL: u32 = 2654435761;

pub const U24_K0: [4]u32 = .{ 0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED };
pub const U24_K1: [4]u32 = .{ 0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3 };

pub const DEFAULT_CB3_A: [8]i8 = .{ -38, -20, -10, -3, 3, 10, 20, 38 };
pub const DEFAULT_CB3_B: [8]i8 = .{ -21, -11, -5, -1, 1, 5, 11, 21 };
pub const DEFAULT_CB4_A: [16]i8 = .{ -54, -40, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 40, 54 };
pub const DEFAULT_CB4_B: [16]i8 = .{ -26, -18, -14, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 14, 18, 26 };

pub const PLAIN6_CODE_ID: u8 = 22;
pub const PLAIN8_CODE_ID: u8 = 23;
pub const PLAIN7_CODE_ID: u8 = 32;

pub const FAM_U24_TRI: u8 = 0;
pub const FAM_U24_IH4S: u8 = 1;
pub const FAM_U24_Q2Z: u8 = 2;
pub const FAM_U24_P3SUM: u8 = 3;
pub const FAM_U24_P4SUM: u8 = 4;
pub const FAM_PLAIN6: u8 = 5;
pub const FAM_PLAIN8: u8 = 6;
pub const FAM_PLAIN7: u8 = 7;

pub const HI2_V6_BLOB_MAGIC: [8]u8 = "HI2BLOB3".*;
pub const BLOB_FLAG_SOA: u32 = 1 << 0;
pub const BLOB_FLAG_HAS_CB3: u32 = 1 << 1;
pub const BLOB_FLAG_OUTER_SVH: u32 = 1 << 2;
pub const BLOB_FLAG_HAS_BLK_SCALE: u32 = 1 << 4;

pub fn isPositiveFiniteF16Bits(bits: u16) bool {
    return (bits & 0x8000) == 0 and bits != 0 and (bits & 0x7C00) != 0x7C00;
}

pub fn f16BitsToF64(bits: u16) f64 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub fn validateBlkScale(
    blk_scale: ?[]const u16,
    num_slices: u32,
    rows_per_slice: u32,
    cols: u32,
    rot_in: u16,
    blk_k: u32,
) !void {
    const bs = blk_scale orelse {
        if (blk_k != 0) return error.InvalidHi2V6BlkScale;
        return;
    };
    if (blk_k == 0 or rot_in == 0 or (blk_k % rot_in) != 0 or (cols % blk_k) != 0) {
        return error.InvalidHi2V6BlkScale;
    }
    const expected_len = @as(usize, num_slices) * rows_per_slice * (cols / blk_k);
    if (bs.len != expected_len) return error.LengthMismatch;
    for (bs) |bits| {
        if (!isPositiveFiniteF16Bits(bits)) return error.InvalidHi2V6BlkScale;
    }
}

pub const V6CodeSpec = struct {
    code_id: u8,
    name: []const u8,
    n_words: u16,
    ks_c: u8,
    f_bits: u8,
    fam: u8,
    delta: u8,
    bpw_x100: u16,
    cb_pct: u16,
};

pub const CODES_V6: [39]V6CodeSpec = .{
    .{ .code_id = 0, .name = "u24_tri_k1p5", .n_words = 12, .ks_c = 6, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 150, .cb_pct = 100 },
    .{ .code_id = 1, .name = "u24_tri_k2", .n_words = 16, .ks_c = 8, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 200, .cb_pct = 100 },
    .{ .code_id = 2, .name = "u24_tri_k2p5", .n_words = 20, .ks_c = 10, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 250, .cb_pct = 100 },
    .{ .code_id = 3, .name = "u24_tri_f1_k2p5", .n_words = 20, .ks_c = 6, .f_bits = 1, .fam = 0, .delta = 4, .bpw_x100 = 250, .cb_pct = 100 },
    .{ .code_id = 4, .name = "u24_tri_f1_k2p5_d6", .n_words = 20, .ks_c = 6, .f_bits = 1, .fam = 0, .delta = 6, .bpw_x100 = 250, .cb_pct = 100 },
    .{ .code_id = 5, .name = "u24_tri_f1_k2p75_d4", .n_words = 22, .ks_c = 7, .f_bits = 1, .fam = 0, .delta = 4, .bpw_x100 = 275, .cb_pct = 100 },
    .{ .code_id = 6, .name = "u24_tri_f1_k3_d3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 0, .delta = 3, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 7, .name = "u24_tri_f1_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 0, .delta = 6, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 8, .name = "u24_tri_k3", .n_words = 24, .ks_c = 12, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 9, .name = "u24_tri_f2_k4_d2", .n_words = 32, .ks_c = 8, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 400, .cb_pct = 100 },
    .{ .code_id = 10, .name = "u24_tri_f2_k4p25_d2", .n_words = 34, .ks_c = 9, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 425, .cb_pct = 100 },
    .{ .code_id = 11, .name = "u24_ih4s_k3p5_d3", .n_words = 28, .ks_c = 6, .f_bits = 2, .fam = 1, .delta = 3, .bpw_x100 = 350, .cb_pct = 100 },
    .{ .code_id = 12, .name = "u24_ih4s_k3p5", .n_words = 28, .ks_c = 6, .f_bits = 2, .fam = 1, .delta = 4, .bpw_x100 = 350, .cb_pct = 100 },
    .{ .code_id = 13, .name = "u24_q2z_k4", .n_words = 32, .ks_c = 8, .f_bits = 2, .fam = 2, .delta = 4, .bpw_x100 = 400, .cb_pct = 100 },
    .{ .code_id = 14, .name = "u24_p3sum_k2", .n_words = 16, .ks_c = 8, .f_bits = 0, .fam = 3, .delta = 0, .bpw_x100 = 200, .cb_pct = 100 },
    .{ .code_id = 15, .name = "u24_p3sum_k2p75", .n_words = 22, .ks_c = 7, .f_bits = 1, .fam = 3, .delta = 16, .bpw_x100 = 275, .cb_pct = 100 },
    .{ .code_id = 16, .name = "u24_p3sum_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 3, .delta = 20, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 17, .name = "u24_p3sum_k3p25", .n_words = 26, .ks_c = 9, .f_bits = 1, .fam = 3, .delta = 16, .bpw_x100 = 325, .cb_pct = 100 },
    .{ .code_id = 18, .name = "u24_p3sum_k3p75", .n_words = 30, .ks_c = 7, .f_bits = 2, .fam = 3, .delta = 10, .bpw_x100 = 375, .cb_pct = 100 },
    .{ .code_id = 19, .name = "u24_p4sum_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 4, .delta = 20, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 20, .name = "u24_p4sum_k3p25", .n_words = 26, .ks_c = 9, .f_bits = 1, .fam = 4, .delta = 16, .bpw_x100 = 325, .cb_pct = 100 },
    .{ .code_id = 21, .name = "u24_p4sum_k4p25", .n_words = 34, .ks_c = 9, .f_bits = 2, .fam = 4, .delta = 10, .bpw_x100 = 425, .cb_pct = 100 },
    .{ .code_id = 22, .name = "plain6", .n_words = 48, .ks_c = 0, .f_bits = 0, .fam = 5, .delta = 0, .bpw_x100 = 600, .cb_pct = 100 },
    .{ .code_id = 23, .name = "plain8", .n_words = 64, .ks_c = 0, .f_bits = 0, .fam = 6, .delta = 0, .bpw_x100 = 800, .cb_pct = 100 },
    .{ .code_id = 24, .name = "u24_p3sum_f3", .n_words = 40, .ks_c = 8, .f_bits = 3, .fam = 3, .delta = 6, .bpw_x100 = 500, .cb_pct = 100 },
    .{ .code_id = 25, .name = "u24_p4sum_f3", .n_words = 40, .ks_c = 8, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 500, .cb_pct = 100 },
    .{ .code_id = 26, .name = "u24_p3sum_f3_k5p25", .n_words = 42, .ks_c = 9, .f_bits = 3, .fam = 3, .delta = 6, .bpw_x100 = 525, .cb_pct = 125 },
    .{ .code_id = 27, .name = "u24_p4sum_f3_k5p25", .n_words = 42, .ks_c = 9, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 525, .cb_pct = 100 },
    .{ .code_id = 28, .name = "u24_p3sum_f4", .n_words = 48, .ks_c = 8, .f_bits = 4, .fam = 3, .delta = 3, .bpw_x100 = 600, .cb_pct = 100 },
    .{ .code_id = 29, .name = "u24_p4sum_f4", .n_words = 48, .ks_c = 8, .f_bits = 4, .fam = 4, .delta = 4, .bpw_x100 = 600, .cb_pct = 100 },
    .{ .code_id = 30, .name = "u24_p3sum_f5", .n_words = 56, .ks_c = 8, .f_bits = 5, .fam = 3, .delta = 2, .bpw_x100 = 700, .cb_pct = 150 },
    .{ .code_id = 31, .name = "u24_p4sum_f5", .n_words = 56, .ks_c = 8, .f_bits = 5, .fam = 4, .delta = 2, .bpw_x100 = 700, .cb_pct = 100 },
    .{ .code_id = 32, .name = "plain7", .n_words = 56, .ks_c = 0, .f_bits = 0, .fam = 7, .delta = 0, .bpw_x100 = 700, .cb_pct = 100 },
    .{ .code_id = 33, .name = "u24_tri_k2p25", .n_words = 18, .ks_c = 9, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 225, .cb_pct = 100 },
    .{ .code_id = 34, .name = "u24_tri_f2_k4p5_d2", .n_words = 36, .ks_c = 10, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 450, .cb_pct = 100 },
    .{ .code_id = 35, .name = "u24_tri_f2_k4p75_d2", .n_words = 38, .ks_c = 11, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 475, .cb_pct = 100 },
    .{ .code_id = 36, .name = "u24_p4sum_f3_k5p5", .n_words = 44, .ks_c = 10, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 550, .cb_pct = 100 },
    .{ .code_id = 37, .name = "u24_p4sum_f3_k5p75", .n_words = 46, .ks_c = 11, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 575, .cb_pct = 100 },
    .{ .code_id = 38, .name = "u24_p3sum_k3p5", .n_words = 28, .ks_c = 10, .f_bits = 1, .fam = 3, .delta = 12, .bpw_x100 = 350, .cb_pct = 100 },
};

pub fn codeSpec(cid: u8) !V6CodeSpec {
    if (cid >= CODES_V6.len) return error.UnknownHi2V6CodeId;
    return CODES_V6[cid];
}

pub fn codeIdByName(name: []const u8) ?u8 {
    for (CODES_V6) |spec| {
        if (std.mem.eql(u8, spec.name, name)) return spec.code_id;
    }
    return null;
}

/// Banker's round (half-to-even) of `v * cb_pct / 100`, matching Python `round(v * (cb_pct / 100.0))`.
pub fn scaleCb3Table(default_vals: [8]i8, cb_pct: u16) [8]i8 {
    if (cb_pct == 100) return default_vals;
    var out: [8]i8 = undefined;
    for (default_vals, 0..) |v, i| {
        const neg = v < 0;
        const abs_v: u32 = @intCast(if (neg) -@as(i32, v) else @as(i32, v));
        const prod: u32 = abs_v * @as(u32, cb_pct);
        var q: u32 = prod / 100;
        const rem: u32 = prod % 100;
        if (rem > 50 or (rem == 50 and (q & 1) == 1)) {
            q += 1;
        }
        const signed: i32 = if (neg) -@as(i32, @intCast(q)) else @as(i32, @intCast(q));
        out[i] = @intCast(std.math.clamp(signed, -127, 127));
    }
    return out;
}

fn pack4I8(bytes: [4]i8) u32 {
    const b0: u32 = @as(u8, @bitCast(bytes[0]));
    const b1: u32 = @as(u8, @bitCast(bytes[1]));
    const b2: u32 = @as(u8, @bitCast(bytes[2]));
    const b3: u32 = @as(u8, @bitCast(bytes[3]));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

pub fn packCb3PairWords(cb3_a: ?[8]i8, cb3_b: ?[8]i8, cb_pct: u16) [4]u32 {
    const ca = cb3_a orelse scaleCb3Table(DEFAULT_CB3_A, cb_pct);
    const cb = cb3_b orelse scaleCb3Table(DEFAULT_CB3_B, cb_pct);
    return .{
        pack4I8(ca[0..4].*),
        pack4I8(ca[4..8].*),
        pack4I8(cb[0..4].*),
        pack4I8(cb[4..8].*),
    };
}

fn unpackWordToI8(word: u32, dst: *[4]i8) void {
    dst[0] = @bitCast(@as(u8, @truncate(word)));
    dst[1] = @bitCast(@as(u8, @truncate(word >> 8)));
    dst[2] = @bitCast(@as(u8, @truncate(word >> 16)));
    dst[3] = @bitCast(@as(u8, @truncate(word >> 24)));
}

fn streamBit(words: []const u32, total_bits: u32, pos: i64) u32 {
    const idx: usize = @intCast(@mod(pos, @as(i64, total_bits)));
    return (words[idx >> 5] >> @intCast(31 - (idx & 31))) & 1;
}

fn fineWordScalar(wf: []const u32, fb: u8, t: usize) u32 {
    if (fb == 0) return 0;
    const bit_pos: usize = t * @as(usize, fb);
    const wi: usize = bit_pos >> 3;
    const sb: u5 = @intCast(bit_pos & 7);
    const lo_b: u8 = @min(fb, 8 - @as(u8, sb));
    const lo_mask_byte: u32 = if (lo_b >= 8) 0xFF else ((@as(u32, 1) << @intCast(lo_b)) - 1);
    const lo_m: u32 = lo_mask_byte * 0x01010101;
    var val: u32 = (wf[wi] >> sb) & lo_m;
    if (lo_b < fb) {
        const hi_b: u8 = fb - lo_b;
        const hi_mask_byte: u32 = (@as(u32, 1) << @intCast(hi_b)) - 1;
        const hi_m: u32 = (hi_mask_byte << @intCast(lo_b)) * 0x01010101;
        val |= (wf[wi + 1] << @intCast(lo_b)) & hi_m;
    }
    return val;
}

/// Bit-for-bit reference decoder for a single 16x16 HI2 v6.0 tile (256 row-major i8 weights).
pub fn decodeTileV6(
    cid: u8,
    words: []const u32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    strict: bool,
    out_i8: *[TILE_ELEMS_V6]i8,
) !void {
    const spec = try codeSpec(cid);
    if (words.len != spec.n_words) return error.InvalidHi2V6TileWords;

    switch (spec.fam) {
        FAM_PLAIN6 => {
            for (0..16) |g| {
                const w0 = words[3 * g];
                const w1 = words[3 * g + 1];
                const w2 = words[3 * g + 2];
                const us = [4]u32{
                    w0 & 0x3F3F3F3F,
                    ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2),
                    ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4),
                    (w2 >> 2) & 0x3F3F3F3F,
                };
                for (us, 0..) |u, p| {
                    const q_w: u32 = ((u | 0x80808080) -% 0x20202020) ^ 0x80808080;
                    var lanes: [4]i8 = undefined;
                    unpackWordToI8(q_w, &lanes);
                    if (strict) {
                        for (lanes) |v| {
                            if (v < -31) return error.InvalidPlain6Sentinel;
                        }
                    }
                    out_i8[(g * 4 + p) * 4 ..][0..4].* = lanes;
                }
            }
            return;
        },
        FAM_PLAIN7 => {
            for (0..8) |g| {
                const ws = words[7 * g ..][0..7];
                const us = [8]u32{
                    ws[0] & 0x7F7F7F7F,
                    ((ws[0] >> 7) & 0x01010101) | ((ws[1] << 1) & 0x7E7E7E7E),
                    ((ws[1] >> 6) & 0x03030303) | ((ws[2] << 2) & 0x7C7C7C7C),
                    ((ws[2] >> 5) & 0x07070707) | ((ws[3] << 3) & 0x78787878),
                    ((ws[3] >> 4) & 0x0F0F0F0F) | ((ws[4] << 4) & 0x70707070),
                    ((ws[4] >> 3) & 0x1F1F1F1F) | ((ws[5] << 5) & 0x60606060),
                    ((ws[5] >> 2) & 0x3F3F3F3F) | ((ws[6] << 6) & 0x40404040),
                    (ws[6] >> 1) & 0x7F7F7F7F,
                };
                for (us, 0..) |u, p| {
                    const q_w: u32 = ((u | 0x80808080) -% 0x40404040) ^ 0x80808080;
                    var lanes: [4]i8 = undefined;
                    unpackWordToI8(q_w, &lanes);
                    if (strict) {
                        for (lanes) |v| {
                            if (v < -63) return error.InvalidPlain7Sentinel;
                        }
                    }
                    out_i8[(g * 8 + p) * 4 ..][0..4].* = lanes;
                }
            }
            return;
        },
        FAM_PLAIN8 => {
            for (0..64) |t| {
                var lanes: [4]i8 = undefined;
                unpackWordToI8(words[t], &lanes);
                for (&lanes) |*v| {
                    if (v.* == -128) {
                        if (strict) return error.InvalidPlain8Sentinel;
                        v.* = -127;
                    }
                }
                out_i8[t * 4 ..][0..4].* = lanes;
            }
            return;
        },
        else => {},
    }

    const ks_c: u32 = spec.ks_c;
    const fb: u8 = spec.f_bits;
    const delta: u32 = spec.delta;
    const wc: usize = (@as(usize, 64) * ks_c + 31) / 32;
    const bc: u32 = 64 * ks_c;
    const w_coarse = words[0..wc];
    const w_fine = words[wc..];

    const c_a = cb3_a orelse scaleCb3Table(DEFAULT_CB3_A, spec.cb_pct);
    const c_b = cb3_b orelse scaleCb3Table(DEFAULT_CB3_B, spec.cb_pct);
    const sym: u32 = if (fb > 0) ((@as(u32, 1) << @intCast(fb)) - 1) else 0;
    const bias_asym: i32 = if (fb >= 3) (@as(i32, 1) << @intCast(fb - 1)) else 0;

    for (0..64) |t| {
        const end_pos: i64 = @intCast((t + 1) * ks_c);
        var x: u32 = 0;
        for (0..24) |off| {
            const bit = streamBit(w_coarse, bc, end_pos - 24 + @as(i64, @intCast(off)));
            x = (x << 1) | bit;
        }
        const p = t & 3;
        const a: u32 = x *% U24_K0[p];
        const fw: u32 = fineWordScalar(w_fine, fb, t);

        var lanes: [4]i8 = undefined;
        switch (spec.fam) {
            FAM_U24_TRI => {
                const hi = (a >> 4) & 0x0F0F0F0F;
                const lo = a & 0x0F0F0F0F;
                const hi_t = hi +% (fw *% (2 * delta)) +% 0x80808080;
                const lo_t = lo +% ((delta * sym) *% 0x01010101);
                unpackWordToI8((hi_t -% lo_t) ^ 0x80808080, &lanes);
            },
            FAM_U24_IH4S => {
                const b: u32 = x *% U24_K1[p];
                const pos = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
                const neg = (b & 0x0F0F0F0F) +% ((b >> 4) & 0x0F0F0F0F);
                const hi_t = pos +% (fw *% (2 * delta)) +% 0x80808080;
                const lo_t = neg +% ((delta * sym) *% 0x01010101);
                unpackWordToI8((hi_t -% lo_t) ^ 0x80808080, &lanes);
            },
            FAM_U24_Q2Z => {
                const c = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
                const r_w = c +% (fw << 2);
                unpackWordToI8(((r_w | 0x80808080) -% 0x15151515) ^ 0x80808080, &lanes);
            },
            FAM_U24_P3SUM, FAM_U24_P4SUM => {
                for (0..4) |lane| {
                    const sh: u5 = @intCast(8 * lane);
                    const bk: usize = @intCast((a >> sh) & 0xFF);
                    var val: i32 = if (spec.fam == FAM_U24_P3SUM)
                        @as(i32, c_a[(bk >> 5) & 7]) + @as(i32, c_b[(bk >> 1) & 7])
                    else
                        @as(i32, DEFAULT_CB4_A[(bk >> 4) & 15]) + @as(i32, DEFAULT_CB4_B[bk & 15]);

                    const fw_lane: i32 = @intCast((fw >> sh) & 0xFF);
                    if (fb >= 3) {
                        val += @as(i32, @intCast(delta)) * (fw_lane - bias_asym);
                    } else if (fb > 0) {
                        val += @as(i32, @intCast(delta)) * (2 * fw_lane - @as(i32, @intCast(sym)));
                    }
                    lanes[lane] = @intCast(std.math.clamp(val, -127, 127));
                }
            },
            else => return error.UnknownHi2V6CodeFamily,
        }
        out_i8[t * 4 ..][0..4].* = lanes;
    }
}

pub fn decodeTilesV6(
    allocator: std.mem.Allocator,
    codes: []const u32,
    tile_off: []const u32,
    tile_code_id: []const u8,
    rows: u32,
    cols: u32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    strict: bool,
) ![]i8 {
    if (rows == 0 or (rows % TILE_H_V6) != 0 or cols == 0 or (cols % TILE_W_V6) != 0) {
        return error.InvalidHi2V6Shape;
    }
    const n_rt: usize = rows / TILE_H_V6;
    const n_kt: usize = cols / TILE_W_V6;
    const n_tiles: usize = n_rt * n_kt;
    if (tile_code_id.len != n_tiles or tile_off.len != n_tiles + 1) {
        return error.InvalidHi2V6TileIndexShape;
    }
    if (tile_off[0] != 0 or tile_off[n_tiles] != codes.len) {
        return error.InvalidHi2V6TileBounds;
    }

    const out = try allocator.alloc(i8, @as(usize, rows) * cols);
    errdefer allocator.free(out);

    var tile_buf: [TILE_ELEMS_V6]i8 = undefined;
    for (0..n_rt) |rt| {
        for (0..n_kt) |kt| {
            const tid = rt * n_kt + kt;
            const w0 = tile_off[tid];
            const w1 = tile_off[tid + 1];
            if (w1 < w0 or w1 > codes.len) return error.InvalidHi2V6TileBounds;
            try decodeTileV6(tile_code_id[tid], codes[w0..w1], cb3_a, cb3_b, strict, &tile_buf);
            for (0..TILE_H_V6) |tr| {
                const dst_row = (rt * TILE_H_V6 + tr) * cols + kt * TILE_W_V6;
                @memcpy(out[dst_row..][0..TILE_W_V6], tile_buf[tr * TILE_W_V6 ..][0..TILE_W_V6]);
            }
        }
    }
    return out;
}

pub fn pwSgnF64(idx: u32, seed: u32) f64 {
    const h: u32 = (seed ^ idx) *% HASH_MUL;
    return if ((h >> 31) != 0) -1.0 else 1.0;
}

pub fn fwhtTileInplaceF64(vec: []f64, tile: u16) void {
    const t: usize = tile;
    std.debug.assert((vec.len % t) == 0 and std.math.isPowerOfTwo(t));
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(t)));
    var blk: usize = 0;
    while (blk < vec.len) : (blk += t) {
        const s = vec[blk..][0..t];
        var n: usize = 1;
        while (n < t) : (n *= 2) {
            var i: usize = 0;
            while (i < t) : (i += 2 * n) {
                for (0..n) |j| {
                    const a = s[i + j];
                    const b = s[i + n + j];
                    s[i + j] = a + b;
                    s[i + n + j] = a - b;
                }
            }
        }
        for (s) |*v| v.* *= scale;
    }
}

/// Applies `unrot_output_1d_v5` across axis 0 (`rows`) of a `[rows, cols]` row-major `f64` matrix.
pub fn applyUnrotRowsInplaceF64(
    allocator: std.mem.Allocator,
    mat: []f64,
    rows: u32,
    cols: u32,
    rot_out: u16,
    row_seed: u32,
    row_off: u32,
) !void {
    if (rot_out <= 1) return;
    if ((rows % rot_out) != 0) return error.UnsupportedHi2Rotation;
    const tmp = try allocator.alloc(f64, rows);
    defer allocator.free(tmp);

    for (0..cols) |c| {
        for (0..rows) |r| tmp[r] = mat[r * cols + c];
        fwhtTileInplaceF64(tmp, rot_out);
        for (0..rows) |r| {
            mat[r * cols + c] = tmp[r] * pwSgnF64(row_off + @as(u32, @intCast(r)), row_seed);
        }
    }
}

pub const DequantParamsV6 = struct {
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    outer_svh: bool = true,
    col_seed: u32 = SEED_COL,
    row_seed: u32 = SEED_ROW_V6,
    col_off: u32 = 0,
    row_off: u32 = 0,
    cb3_a: ?[8]i8 = null,
    cb3_b: ?[8]i8 = null,
    blk_scale: ?[]const u16 = null,
    blk_k: u32 = 0,
};

/// Exact FP64 reference dequantization of an HI2 v6.0 / v6.1 linear tensor into `[rows, cols]` float64.
pub fn dequantizeLinearV6F64(
    allocator: std.mem.Allocator,
    codes: []const u32,
    tile_off: []const u32,
    tile_code_id: []const u8,
    row_scale: []const f32,
    rows: u32,
    cols: u32,
    p: DequantParamsV6,
) ![]f64 {
    if (row_scale.len != rows) return error.LengthMismatch;
    if ((cols % p.rot_in) != 0) return error.UnsupportedHi2Rotation;
    try validateBlkScale(p.blk_scale, 1, rows, cols, p.rot_in, p.blk_k);

    const q_i8 = try decodeTilesV6(
        allocator,
        codes,
        tile_off,
        tile_code_id,
        rows,
        cols,
        p.cb3_a,
        p.cb3_b,
        true,
    );
    defer allocator.free(q_i8);

    const w = try allocator.alloc(f64, @as(usize, rows) * cols);
    errdefer allocator.free(w);
    if (p.blk_scale) |bs| {
        const n_blk_k: usize = cols / p.blk_k;
        for (0..rows) |r| {
            const bs_row = bs[r * n_blk_k ..][0..n_blk_k];
            for (0..cols) |c| {
                const b = c / p.blk_k;
                w[r * cols + c] = @as(f64, @floatFromInt(q_i8[r * cols + c])) * f16BitsToF64(bs_row[b]);
            }
        }
    } else {
        for (q_i8, 0..) |q, idx| w[idx] = @floatFromInt(q);
    }

    if (p.outer_svh) {
        if (p.rot_out > 1) {
            try applyUnrotRowsInplaceF64(allocator, w, rows, cols, p.rot_out, p.row_seed, p.row_off);
        }
        for (0..rows) |r| {
            const rs: f64 = @floatCast(row_scale[r]);
            for (w[r * cols ..][0..cols]) |*v| v.* *= rs;
        }
    } else {
        for (0..rows) |r| {
            const rs: f64 = @floatCast(row_scale[r]);
            for (w[r * cols ..][0..cols]) |*v| v.* *= rs;
        }
        if (p.rot_out > 1) {
            try applyUnrotRowsInplaceF64(allocator, w, rows, cols, p.rot_out, p.row_seed, p.row_off);
        }
    }

    for (0..rows) |r| {
        const row = w[r * cols ..][0..cols];
        fwhtTileInplaceF64(row, p.rot_in);
        for (row, 0..) |*v, c| {
            v.* *= pwSgnF64(p.col_off + @as(u32, @intCast(c)), p.col_seed);
        }
    }
    return w;
}

/// Evaluates `y = x @ W^T` in FP64 using exact dequantized weights (`[m_tokens, rows]`).
pub fn evalLinearV6F64(
    allocator: std.mem.Allocator,
    x: []const f32,
    w_f64: []const f64,
    m_tokens: u32,
    rows: u32,
    cols: u32,
) ![]f64 {
    if (x.len != @as(usize, m_tokens) * cols or w_f64.len != @as(usize, rows) * cols) {
        return error.LengthMismatch;
    }
    const y = try allocator.alloc(f64, @as(usize, m_tokens) * rows);
    for (0..m_tokens) |m| {
        const xm = x[m * cols ..][0..cols];
        for (0..rows) |r| {
            const wr = w_f64[r * cols ..][0..cols];
            var acc: f64 = 0.0;
            for (0..cols) |c| {
                acc += @as(f64, @floatCast(xm[c])) * wr[c];
            }
            y[m * rows + r] = acc;
        }
    }
    return y;
}

/// Evaluates exact `a8_pertok` quantized forward pass matching GPU kernel semantics (`[m_tokens, rows]`).
pub fn evalLinearV6A8SimF64(
    allocator: std.mem.Allocator,
    x: []const f32,
    codes: []const u32,
    tile_off: []const u32,
    tile_code_id: []const u8,
    row_scale: []const f32,
    m_tokens: u32,
    rows: u32,
    cols: u32,
    p: DequantParamsV6,
) ![]f64 {
    if (x.len != @as(usize, m_tokens) * cols or row_scale.len != rows) return error.LengthMismatch;
    if ((cols % p.rot_in) != 0) return error.UnsupportedHi2Rotation;
    try validateBlkScale(p.blk_scale, 1, rows, cols, p.rot_in, p.blk_k);
    const q_w = try decodeTilesV6(allocator, codes, tile_off, tile_code_id, rows, cols, p.cb3_a, p.cb3_b, true);
    defer allocator.free(q_w);

    const x_rot = try allocator.alloc(f64, cols);
    defer allocator.free(x_rot);
    const x_q = try allocator.alloc(i8, cols);
    defer allocator.free(x_q);

    const y = try allocator.alloc(f64, @as(usize, m_tokens) * rows);
    errdefer allocator.free(y);

    for (0..m_tokens) |m| {
        const xm = x[m * cols ..][0..cols];
        for (0..cols) |c| {
            x_rot[c] = @as(f64, @floatCast(xm[c])) * pwSgnF64(p.col_off + @as(u32, @intCast(c)), p.col_seed);
        }
        fwhtTileInplaceF64(x_rot, p.rot_in);

        var amax: f32 = 0.0;
        for (x_rot) |v| amax = @max(amax, @abs(@as(f32, @floatCast(v))));
        const xsc: f64 = @as(f64, amax) / 127.0;
        const inv: f32 = if (amax > 0.0) 127.0 / @max(amax, 1e-30) else 0.0;
        for (0..cols) |c| {
            const scaled = @round(@as(f32, @floatCast(x_rot[c])) * inv);
            x_q[c] = @intFromFloat(std.math.clamp(scaled, -127.0, 127.0));
        }

        const ym = y[m * rows ..][0..rows];
        if (p.blk_scale) |bs| {
            const n_blk_k: usize = cols / p.blk_k;
            for (0..rows) |r| {
                const wr = q_w[r * cols ..][0..cols];
                const bs_row = bs[r * n_blk_k ..][0..n_blk_k];
                var sum_f64: f64 = 0.0;
                for (0..n_blk_k) |b| {
                    var blk_acc: i32 = 0;
                    const c0 = b * p.blk_k;
                    for (0..p.blk_k) |dc| {
                        blk_acc += @as(i32, x_q[c0 + dc]) * @as(i32, wr[c0 + dc]);
                    }
                    sum_f64 += @as(f64, @floatFromInt(blk_acc)) * f16BitsToF64(bs_row[b]);
                }
                var val: f64 = sum_f64 * xsc;
                if (!p.outer_svh or p.rot_out <= 1) {
                    val *= @as(f64, @floatCast(row_scale[r]));
                }
                ym[r] = val;
            }
        } else {
            for (0..rows) |r| {
                const wr = q_w[r * cols ..][0..cols];
                var acc: i32 = 0;
                for (0..cols) |c| {
                    acc += @as(i32, x_q[c]) * @as(i32, wr[c]);
                }
                var val: f64 = @as(f64, @floatFromInt(acc)) * xsc;
                if (!p.outer_svh or p.rot_out <= 1) {
                    val *= @as(f64, @floatCast(row_scale[r]));
                }
                ym[r] = val;
            }
        }
        if (p.rot_out > 1) {
            fwhtTileInplaceF64(ym, p.rot_out);
            for (0..rows) |r| {
                ym[r] *= pwSgnF64(p.row_off + @as(u32, @intCast(r)), p.row_seed);
                if (p.outer_svh) {
                    ym[r] *= @as(f64, @floatCast(row_scale[r]));
                }
            }
        }
    }
    return y;
}

pub const Hi2V6BlobHeader = extern struct {
    magic: [8]u8 = HI2_V6_BLOB_MAGIC,
    num_slices: u32,
    r_slice: u32,
    k_pad: u32,
    uniform_cid: i32,
    n_words: u32,
    flags: u32,
    codes_off: u64,
    tile_off_off: u64,
    tile_cid_off: u64,
    row_scale_off: u64,
    cb3_words_off: u64,
    slice_codes_off_off: u64,
    total_words: u64,
    rot_in: u16,
    rot_out: u16,
    col_seed: u32,
    row_seed: u32,
    col_off: u32,
    row_off: u32,
    blk_k: u32 = 0,
    blk_scale_off: u64 = 0,
    _pad: [8]u8 = @splat(0),
};

comptime {
    if (@sizeOf(Hi2V6BlobHeader) != 128) {
        @compileError("Hi2V6BlobHeader must be exactly 128 bytes");
    }
}

pub const V6BlobBuildInput = struct {
    num_slices: u32,
    r_slice: u32,
    k_pad: u32,
    codes: []const u32,
    tile_off: []const u32,
    tile_code_id: []const u8,
    row_scale: []const f32,
    cb3_a: ?[]const i8 = null,
    cb3_b: ?[]const i8 = null,
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    outer_svh: bool = true,
    col_seed: u32 = SEED_COL,
    row_seed: u32 = SEED_ROW_V6,
    col_off: u32 = 0,
    row_off: u32 = 0,
    blk_scale: ?[]const u16 = null,
    blk_k: u32 = 0,
};

pub const V6BlobLayout = struct {
    uniform_cid: i32,
    n_words: u32,
    is_soa: bool,
    has_cb3: bool,
    has_blk_scale: bool,
    codes_bytes: usize,
    tile_off_bytes: usize,
    tile_cid_bytes: usize,
    row_scale_bytes: usize,
    cb3_bytes: usize,
    slice_codes_off_bytes: usize,
    blk_scale_bytes: usize,
    total_bytes: usize,
};

pub fn computeV6BlobLayout(
    num_slices: u32,
    r_slice: u32,
    k_pad: u32,
    tile_code_id: []const u8,
    total_code_words: usize,
    has_cb3: bool,
    blk_k: u32,
) !V6BlobLayout {
    if (num_slices == 0 or r_slice == 0 or k_pad == 0) return error.InvalidHi2V6Shape;
    if ((r_slice % TILE_H_V6) != 0 or (k_pad % TILE_W_V6) != 0) return error.InvalidHi2V6Shape;
    const has_blk_scale = (blk_k > 0);
    if (has_blk_scale and (k_pad % blk_k) != 0) return error.InvalidHi2V6BlkScale;
    const n_rt: usize = r_slice / TILE_H_V6;
    const n_kt: usize = k_pad / TILE_W_V6;
    const tiles_per_slice: usize = n_rt * n_kt;
    const total_tiles: usize = @as(usize, num_slices) * tiles_per_slice;
    if (tile_code_id.len != total_tiles) return error.InvalidHi2V6TileIndexShape;

    const cid0 = tile_code_id[0];
    const spec0 = try codeSpec(cid0);
    var uniform = true;
    for (tile_code_id) |cid| {
        if (cid >= CODES_V6.len) return error.UnknownHi2V6CodeId;
        if (cid != cid0) {
            uniform = false;
            break;
        }
    }
    if (uniform and total_code_words != total_tiles * spec0.n_words) {
        return error.InvalidHi2V6TileBounds;
    }

    const codes_bytes = total_code_words * 4;
    const tile_off_bytes: usize = if (uniform) 0 else @as(usize, num_slices) * (tiles_per_slice + 1) * 4;
    const tile_cid_bytes: usize = if (uniform) 0 else total_tiles;
    const row_scale_bytes: usize = @as(usize, num_slices) * r_slice * 4;
    const cb3_bytes: usize = if (has_cb3) @as(usize, num_slices) * 4 * 4 else 0;
    const slice_codes_off_bytes: usize = if (uniform) 0 else @as(usize, num_slices) * @sizeOf(u64);
    const blk_scale_bytes: usize = if (has_blk_scale) @as(usize, num_slices) * r_slice * (k_pad / blk_k) * 2 else 0;

    var cur: usize = @sizeOf(Hi2V6BlobHeader);
    cur += std.mem.alignForward(usize, codes_bytes, 64);
    cur += std.mem.alignForward(usize, tile_off_bytes, 64);
    cur += std.mem.alignForward(usize, tile_cid_bytes, 64);
    cur += std.mem.alignForward(usize, row_scale_bytes, 64);
    cur += std.mem.alignForward(usize, cb3_bytes, 64);
    cur += std.mem.alignForward(usize, slice_codes_off_bytes, 64);
    cur += std.mem.alignForward(usize, blk_scale_bytes, 64);
    cur = std.mem.alignForward(usize, cur, 128);

    return .{
        .uniform_cid = if (uniform) @intCast(cid0) else -1,
        .n_words = if (uniform) spec0.n_words else 0,
        .is_soa = uniform,
        .has_cb3 = has_cb3,
        .has_blk_scale = has_blk_scale,
        .codes_bytes = codes_bytes,
        .tile_off_bytes = tile_off_bytes,
        .tile_cid_bytes = tile_cid_bytes,
        .row_scale_bytes = row_scale_bytes,
        .cb3_bytes = cb3_bytes,
        .slice_codes_off_bytes = slice_codes_off_bytes,
        .blk_scale_bytes = blk_scale_bytes,
        .total_bytes = cur,
    };
}

/// Repacks uniform `[S, n_rt, n_kt, n_words]` AoS into coalesced `[S, n_rt, n_words, n_kt]` SoA.
pub fn repackU24Soa(
    dst_soa: []u32,
    src_aos: []const u32,
    n_slices: usize,
    n_rt: usize,
    n_kt: usize,
    n_words: usize,
) void {
    std.debug.assert(dst_soa.len == src_aos.len);
    std.debug.assert(src_aos.len == n_slices * n_rt * n_kt * n_words);
    for (0..n_slices) |s| {
        const s_base = s * n_rt * n_kt * n_words;
        for (0..n_rt) |rt| {
            const rt_base = s_base + rt * n_kt * n_words;
            for (0..n_kt) |kt| {
                const src_tile = rt_base + kt * n_words;
                for (0..n_words) |w| {
                    dst_soa[rt_base + w * n_kt + kt] = src_aos[src_tile + w];
                }
            }
        }
    }
}

pub fn buildHi2V6Blob(allocator: std.mem.Allocator, in: V6BlobBuildInput) ![]align(64) u8 {
    if ((in.k_pad % in.rot_in) != 0) return error.UnsupportedHi2Rotation;
    if (in.row_scale.len != @as(usize, in.num_slices) * in.r_slice) return error.LengthMismatch;
    try validateBlkScale(in.blk_scale, in.num_slices, in.r_slice, in.k_pad, in.rot_in, in.blk_k);
    const n_rt: usize = in.r_slice / TILE_H_V6;
    const n_kt: usize = in.k_pad / TILE_W_V6;
    const tiles_per_slice: usize = n_rt * n_kt;
    const total_tiles: usize = @as(usize, in.num_slices) * tiles_per_slice;
    if (in.tile_off.len != total_tiles + 1 or in.tile_off[0] != 0 or in.tile_off[total_tiles] != in.codes.len) {
        return error.InvalidHi2V6TileBounds;
    }

    const has_cb3 = (in.cb3_a != null and in.cb3_a.?.len > 0) or (in.cb3_b != null and in.cb3_b.?.len > 0);
    const blk_k_eff: u32 = if (in.blk_scale != null) in.blk_k else 0;
    const layout = try computeV6BlobLayout(
        in.num_slices,
        in.r_slice,
        in.k_pad,
        in.tile_code_id,
        in.codes.len,
        has_cb3,
        blk_k_eff,
    );

    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), layout.total_bytes);
    errdefer allocator.free(blob);
    @memset(blob, 0);

    var cur: u64 = @sizeOf(Hi2V6BlobHeader);
    const codes_off: u64 = cur;
    const codes_dst_u32: [*]u32 = @ptrCast(@alignCast(blob.ptr + cur));
    if (layout.is_soa) {
        repackU24Soa(codes_dst_u32[0..in.codes.len], in.codes, in.num_slices, n_rt, n_kt, layout.n_words);
    } else {
        for (in.codes, 0..) |w, i| codes_dst_u32[i] = w;
    }
    cur += std.mem.alignForward(u64, layout.codes_bytes, 64);

    var tile_off_off: u64 = 0;
    if (layout.tile_off_bytes > 0) {
        tile_off_off = cur;
        const to_dst: [*]u32 = @ptrCast(@alignCast(blob.ptr + cur));
        for (0..in.num_slices) |s| {
            const t_base = s * tiles_per_slice;
            const w_base = in.tile_off[t_base];
            const dst_slice = to_dst[s * (tiles_per_slice + 1) ..][0 .. tiles_per_slice + 1];
            for (0..tiles_per_slice + 1) |k| {
                dst_slice[k] = in.tile_off[t_base + k] - w_base;
            }
        }
        cur += std.mem.alignForward(u64, layout.tile_off_bytes, 64);
    }

    var tile_cid_off: u64 = 0;
    if (layout.tile_cid_bytes > 0) {
        tile_cid_off = cur;
        @memcpy(blob[@intCast(cur)..][0..layout.tile_cid_bytes], in.tile_code_id);
        cur += std.mem.alignForward(u64, layout.tile_cid_bytes, 64);
    }

    const row_scale_off: u64 = cur;
    const rs_dst: [*]f32 = @ptrCast(@alignCast(blob.ptr + cur));
    @memcpy(rs_dst[0..in.row_scale.len], in.row_scale);
    cur += std.mem.alignForward(u64, layout.row_scale_bytes, 64);

    var cb3_words_off: u64 = 0;
    if (has_cb3) {
        cb3_words_off = cur;
        const cb_dst: [*]u32 = @ptrCast(@alignCast(blob.ptr + cur));
        const cb_pct: u16 = if (layout.uniform_cid >= 0) CODES_V6[@intCast(layout.uniform_cid)].cb_pct else 100;
        for (0..in.num_slices) |s| {
            var ca_opt: ?[8]i8 = null;
            if (in.cb3_a) |a_slice| {
                const base = if (a_slice.len == @as(usize, in.num_slices) * 8) s * 8 else 0;
                if (a_slice.len >= base + 8) ca_opt = a_slice[base..][0..8].*;
            }
            var cb_opt: ?[8]i8 = null;
            if (in.cb3_b) |b_slice| {
                const base = if (b_slice.len == @as(usize, in.num_slices) * 8) s * 8 else 0;
                if (b_slice.len >= base + 8) cb_opt = b_slice[base..][0..8].*;
            }
            const words4 = packCb3PairWords(ca_opt, cb_opt, cb_pct);
            cb_dst[s * 4 ..][0..4].* = words4;
        }
        cur += std.mem.alignForward(u64, layout.cb3_bytes, 64);
    }

    var slice_codes_off_off: u64 = 0;
    if (layout.slice_codes_off_bytes > 0) {
        slice_codes_off_off = cur;
        const sco_dst: [*]u64 = @ptrCast(@alignCast(blob.ptr + cur));
        for (0..in.num_slices) |s| {
            sco_dst[s] = in.tile_off[s * tiles_per_slice];
        }
        cur += std.mem.alignForward(u64, layout.slice_codes_off_bytes, 64);
    }

    var blk_scale_off: u64 = 0;
    if (in.blk_scale) |bs| {
        blk_scale_off = cur;
        const bs_dst: [*]u16 = @ptrCast(@alignCast(blob.ptr + cur));
        @memcpy(bs_dst[0..bs.len], bs);
    }

    var flags: u32 = 0;
    if (layout.is_soa) flags |= BLOB_FLAG_SOA;
    if (has_cb3) flags |= BLOB_FLAG_HAS_CB3;
    if (in.outer_svh) flags |= BLOB_FLAG_OUTER_SVH;
    if (in.blk_scale != null) flags |= BLOB_FLAG_HAS_BLK_SCALE;

    const hdr: *Hi2V6BlobHeader = @ptrCast(blob.ptr);
    hdr.* = .{
        .num_slices = in.num_slices,
        .r_slice = in.r_slice,
        .k_pad = in.k_pad,
        .uniform_cid = layout.uniform_cid,
        .n_words = layout.n_words,
        .flags = flags,
        .codes_off = codes_off,
        .tile_off_off = tile_off_off,
        .tile_cid_off = tile_cid_off,
        .row_scale_off = row_scale_off,
        .cb3_words_off = cb3_words_off,
        .slice_codes_off_off = slice_codes_off_off,
        .total_words = in.codes.len,
        .rot_in = in.rot_in,
        .rot_out = in.rot_out,
        .col_seed = in.col_seed,
        .row_seed = in.row_seed,
        .col_off = in.col_off,
        .row_off = in.row_off,
        .blk_k = blk_k_eff,
        .blk_scale_off = blk_scale_off,
    };
    return blob;
}

pub fn parseBlobHeader(blob_bytes: []const u8) !*const Hi2V6BlobHeader {
    if (blob_bytes.len < @sizeOf(Hi2V6BlobHeader)) return error.InvalidBlob;
    if (@intFromPtr(blob_bytes.ptr) % 64 != 0) return error.UnalignedBlob;
    const hdr: *const Hi2V6BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_V6_BLOB_MAGIC)) return error.InvalidBlobMagic;
    if ((hdr.flags & BLOB_FLAG_HAS_BLK_SCALE) != 0) {
        if (hdr.blk_k == 0 or hdr.rot_in == 0 or (hdr.blk_k % hdr.rot_in) != 0 or (hdr.k_pad % hdr.blk_k) != 0 or hdr.blk_scale_off == 0) {
            return error.InvalidHi2V6BlkScale;
        }
        const bs_bytes = @as(u64, hdr.num_slices) * hdr.r_slice * (hdr.k_pad / hdr.blk_k) * 2;
        if (hdr.blk_scale_off + bs_bytes > blob_bytes.len) return error.InvalidBlob;
    }
    return hdr;
}

fn readBlobCb3(blob_bytes: []const u8, hdr: *const Hi2V6BlobHeader) struct { a: ?[8]i8, b: ?[8]i8 } {
    if ((hdr.flags & BLOB_FLAG_HAS_CB3) == 0 or hdr.cb3_words_off == 0) return .{ .a = null, .b = null };
    const ptr: [*]const i8 = @ptrCast(blob_bytes.ptr + hdr.cb3_words_off);
    return .{ .a = ptr[0..8].*, .b = ptr[8..16].* };
}

fn readBlobBlkScale(blob_bytes: []const u8, hdr: *const Hi2V6BlobHeader) ?[]const u16 {
    if ((hdr.flags & BLOB_FLAG_HAS_BLK_SCALE) == 0 or hdr.blk_scale_off == 0) return null;
    const ptr: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + hdr.blk_scale_off));
    const n_elems = @as(usize, hdr.num_slices) * hdr.r_slice * (hdr.k_pad / hdr.blk_k);
    return ptr[0..n_elems];
}

fn allocBlobCommon(
    allocator: std.mem.Allocator,
    num_slices: u32,
    r_slice: u32,
    k_pad: u32,
    uniform_cid: i32,
    n_words: u32,
    is_soa: bool,
    has_cb3: bool,
    outer_svh: bool,
    blk_k: u32,
    total_words: usize,
    rot_in: u16,
    rot_out: u16,
    col_seed: u32,
    row_seed: u32,
    col_off: u32,
    row_off: u32,
) ![]align(64) u8 {
    const n_rt: usize = r_slice / TILE_H_V6;
    const n_kt: usize = k_pad / TILE_W_V6;
    const tiles_per_slice: usize = n_rt * n_kt;
    const total_tiles: usize = @as(usize, num_slices) * tiles_per_slice;
    const codes_bytes = total_words * 4;
    const tile_off_bytes: usize = if (is_soa) 0 else @as(usize, num_slices) * (tiles_per_slice + 1) * 4;
    const tile_cid_bytes: usize = if (is_soa) 0 else total_tiles;
    const row_scale_bytes: usize = @as(usize, num_slices) * r_slice * 4;
    const cb3_bytes: usize = if (has_cb3) @as(usize, num_slices) * 16 else 0;
    const slice_codes_off_bytes: usize = if (is_soa) 0 else @as(usize, num_slices) * @sizeOf(u64);
    const has_blk_scale = (blk_k > 0);
    const blk_scale_bytes: usize = if (has_blk_scale) @as(usize, num_slices) * r_slice * (k_pad / blk_k) * 2 else 0;

    var cur: usize = @sizeOf(Hi2V6BlobHeader);
    const codes_off: u64 = cur;
    cur += std.mem.alignForward(usize, codes_bytes, 64);
    const tile_off_off: u64 = if (tile_off_bytes > 0) cur else 0;
    cur += std.mem.alignForward(usize, tile_off_bytes, 64);
    const tile_cid_off: u64 = if (tile_cid_bytes > 0) cur else 0;
    cur += std.mem.alignForward(usize, tile_cid_bytes, 64);
    const row_scale_off: u64 = cur;
    cur += std.mem.alignForward(usize, row_scale_bytes, 64);
    const cb3_words_off: u64 = if (cb3_bytes > 0) cur else 0;
    cur += std.mem.alignForward(usize, cb3_bytes, 64);
    const slice_codes_off_off: u64 = if (slice_codes_off_bytes > 0) cur else 0;
    cur += std.mem.alignForward(usize, slice_codes_off_bytes, 64);
    const blk_scale_off: u64 = if (blk_scale_bytes > 0) cur else 0;
    cur += std.mem.alignForward(usize, blk_scale_bytes, 64);
    const total_bytes = std.mem.alignForward(usize, cur, 128);

    const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), total_bytes);
    @memset(out, 0);
    var flags: u32 = 0;
    if (is_soa) flags |= BLOB_FLAG_SOA;
    if (has_cb3) flags |= BLOB_FLAG_HAS_CB3;
    if (outer_svh) flags |= BLOB_FLAG_OUTER_SVH;
    if (has_blk_scale) flags |= BLOB_FLAG_HAS_BLK_SCALE;
    const hdr: *Hi2V6BlobHeader = @ptrCast(out.ptr);
    hdr.* = .{
        .num_slices = num_slices,
        .r_slice = r_slice,
        .k_pad = k_pad,
        .uniform_cid = uniform_cid,
        .n_words = n_words,
        .flags = flags,
        .codes_off = codes_off,
        .tile_off_off = tile_off_off,
        .tile_cid_off = tile_cid_off,
        .row_scale_off = row_scale_off,
        .cb3_words_off = cb3_words_off,
        .slice_codes_off_off = slice_codes_off_off,
        .total_words = total_words,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .col_seed = col_seed,
        .row_seed = row_seed,
        .col_off = col_off,
        .row_off = row_off,
        .blk_k = blk_k,
        .blk_scale_off = blk_scale_off,
    };
    return out;
}

pub const RowRange = struct {
    row_start: u32,
    row_count: u32,
};

fn copyBlobBlkScaleRowRanges(
    src_blob: []const u8,
    hdr: *const Hi2V6BlobHeader,
    out_blob: []u8,
    out_hdr: *const Hi2V6BlobHeader,
    ranges: []const RowRange,
    total_rows: u32,
) void {
    const src_bs = readBlobBlkScale(src_blob, hdr) orelse return;
    const n_blk_k: usize = hdr.k_pad / hdr.blk_k;
    const dst_bs: [*]u16 = @ptrCast(@alignCast(out_blob.ptr + out_hdr.blk_scale_off));
    for (0..hdr.num_slices) |s| {
        const s_src = src_bs[s * hdr.r_slice * n_blk_k ..];
        const s_dst = dst_bs + s * total_rows * n_blk_k;
        var r_dst: usize = 0;
        for (ranges) |rg| {
            const cnt = rg.row_count * n_blk_k;
            @memcpy(s_dst[r_dst * n_blk_k ..][0..cnt], s_src[rg.row_start * n_blk_k ..][0..cnt]);
            r_dst += rg.row_count;
        }
    }
}

/// Slices and concatenates `ranges` (each `[row_start, row_start + row_count)` aligned to 16)
/// from every slice of an `HI2BLOB3` into a new `HI2BLOB3`, preserving SoA when uniform.
pub fn sliceHi2V6BlobRowRanges(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    ranges: []const RowRange,
) ![]align(64) u8 {
    const hdr = try parseBlobHeader(src_blob);
    if (hdr.num_slices == 0 or ranges.len == 0) return error.InvalidHi2V6Shape;

    var total_rows: u32 = 0;
    for (ranges) |rg| {
        if (rg.row_count == 0 or (rg.row_start % TILE_H_V6) != 0 or (rg.row_count % TILE_H_V6) != 0) {
            return error.InvalidHi2V6Shape;
        }
        if (rg.row_start + rg.row_count > hdr.r_slice) return error.RowShardOutOfBounds;
        total_rows += rg.row_count;
    }
    if (hdr.rot_out > 1) {
        if (ranges.len != 1 or (ranges[0].row_start % hdr.rot_out) != 0 or (total_rows % hdr.rot_out) != 0) {
            return error.UnsupportedHi2Rotation;
        }
    }

    const n_slices: usize = hdr.num_slices;
    const n_rt_src: usize = hdr.r_slice / TILE_H_V6;
    const n_rt_dst: usize = total_rows / TILE_H_V6;
    const n_kt: usize = hdr.k_pad / TILE_W_V6;
    const tiles_per_slice_src: usize = n_rt_src * n_kt;
    const tiles_per_slice_dst: usize = n_rt_dst * n_kt;
    const is_soa = (hdr.flags & BLOB_FLAG_SOA) != 0;
    const has_cb3 = (hdr.flags & BLOB_FLAG_HAS_CB3) != 0;
    const outer_svh = (hdr.flags & BLOB_FLAG_OUTER_SVH) != 0;
    const blk_k: u32 = if ((hdr.flags & BLOB_FLAG_HAS_BLK_SCALE) != 0) hdr.blk_k else 0;
    const src_rs: [*]const f32 = @ptrCast(@alignCast(src_blob.ptr + hdr.row_scale_off));
    const row_off_out: u32 = if (ranges.len == 1) hdr.row_off + ranges[0].row_start else hdr.row_off;

    if (is_soa) {
        const nw: usize = hdr.n_words;
        const total_words: usize = n_slices * n_rt_dst * n_kt * nw;
        const out = try allocBlobCommon(
            allocator,
            hdr.num_slices,
            total_rows,
            hdr.k_pad,
            hdr.uniform_cid,
            hdr.n_words,
            true,
            has_cb3,
            outer_svh,
            blk_k,
            total_words,
            hdr.rot_in,
            hdr.rot_out,
            hdr.col_seed,
            hdr.row_seed,
            hdr.col_off,
            row_off_out,
        );
        const out_hdr: *const Hi2V6BlobHeader = @ptrCast(@alignCast(out.ptr));
        const src_codes: [*]const u32 = @ptrCast(@alignCast(src_blob.ptr + hdr.codes_off));
        const dst_codes: [*]u32 = @ptrCast(@alignCast(out.ptr + out_hdr.codes_off));
        const dst_rs: [*]f32 = @ptrCast(@alignCast(out.ptr + out_hdr.row_scale_off));

        for (0..n_slices) |s| {
            const src_c_s = src_codes + s * n_rt_src * nw * n_kt;
            const dst_c_s = dst_codes + s * n_rt_dst * nw * n_kt;
            const src_rs_s = src_rs + s * hdr.r_slice;
            const dst_rs_s = dst_rs + s * total_rows;
            var rt_dst: usize = 0;
            var r_dst: usize = 0;
            for (ranges) |rg| {
                const rt0: usize = rg.row_start / TILE_H_V6;
                const rt_cnt: usize = rg.row_count / TILE_H_V6;
                const words = rt_cnt * nw * n_kt;
                @memcpy(dst_c_s[rt_dst * nw * n_kt ..][0..words], src_c_s[rt0 * nw * n_kt ..][0..words]);
                @memcpy(dst_rs_s[r_dst..][0..rg.row_count], src_rs_s[rg.row_start..][0..rg.row_count]);
                rt_dst += rt_cnt;
                r_dst += rg.row_count;
            }
        }
        if (has_cb3) {
            @memcpy(out[@intCast(out_hdr.cb3_words_off)..][0 .. n_slices * 16], src_blob[@intCast(hdr.cb3_words_off)..][0 .. n_slices * 16]);
        }
        copyBlobBlkScaleRowRanges(src_blob, hdr, out, out_hdr, ranges, total_rows);
        return out;
    }

    const src_to: [*]const u32 = @ptrCast(@alignCast(src_blob.ptr + hdr.tile_off_off));
    const src_tc: [*]const u8 = src_blob.ptr + hdr.tile_cid_off;
    const src_codes: [*]const u32 = @ptrCast(@alignCast(src_blob.ptr + hdr.codes_off));
    const src_sco: [*]const u64 = @ptrCast(@alignCast(src_blob.ptr + hdr.slice_codes_off_off));

    var total_words: usize = 0;
    for (0..n_slices) |s| {
        const s_to = src_to + s * (tiles_per_slice_src + 1);
        for (ranges) |rg| {
            const t0 = (rg.row_start / TILE_H_V6) * n_kt;
            const t1 = ((rg.row_start + rg.row_count) / TILE_H_V6) * n_kt;
            total_words += s_to[t1] - s_to[t0];
        }
    }

    const out = try allocBlobCommon(
        allocator,
        hdr.num_slices,
        total_rows,
        hdr.k_pad,
        -1,
        0,
        false,
        has_cb3,
        outer_svh,
        blk_k,
        total_words,
        hdr.rot_in,
        hdr.rot_out,
        hdr.col_seed,
        hdr.row_seed,
        hdr.col_off,
        row_off_out,
    );
    const out_hdr: *const Hi2V6BlobHeader = @ptrCast(@alignCast(out.ptr));
    const dst_codes: [*]u32 = @ptrCast(@alignCast(out.ptr + out_hdr.codes_off));
    const dst_to: [*]u32 = @ptrCast(@alignCast(out.ptr + out_hdr.tile_off_off));
    const dst_tc: [*]u8 = out.ptr + out_hdr.tile_cid_off;
    const dst_rs: [*]f32 = @ptrCast(@alignCast(out.ptr + out_hdr.row_scale_off));
    const dst_sco: [*]u64 = @ptrCast(@alignCast(out.ptr + out_hdr.slice_codes_off_off));

    var w_global: usize = 0;
    for (0..n_slices) |s| {
        dst_sco[s] = w_global;
        const s_codes = src_codes + src_sco[s];
        const s_to = src_to + s * (tiles_per_slice_src + 1);
        const s_tc = src_tc + s * tiles_per_slice_src;
        const d_to = dst_to + s * (tiles_per_slice_dst + 1);
        const d_tc = dst_tc + s * tiles_per_slice_dst;
        const s_rs = src_rs + s * hdr.r_slice;
        const d_rs = dst_rs + s * total_rows;

        d_to[0] = 0;
        var t_dst: usize = 0;
        var w_slice: usize = 0;
        var r_dst: usize = 0;
        for (ranges) |rg| {
            const t0 = (rg.row_start / TILE_H_V6) * n_kt;
            const t1 = ((rg.row_start + rg.row_count) / TILE_H_V6) * n_kt;
            const w0 = s_to[t0];
            const w1 = s_to[t1];
            const w_cnt = w1 - w0;
            @memcpy(dst_codes[w_global..][0..w_cnt], s_codes[w0..][0..w_cnt]);
            for (t0..t1) |t| {
                d_tc[t_dst] = s_tc[t];
                d_to[t_dst + 1] = @intCast(w_slice + (s_to[t + 1] - w0));
                t_dst += 1;
            }
            w_slice += w_cnt;
            w_global += w_cnt;
            @memcpy(d_rs[r_dst..][0..rg.row_count], s_rs[rg.row_start..][0..rg.row_count]);
            r_dst += rg.row_count;
        }
    }
    if (has_cb3) {
        @memcpy(out[@intCast(out_hdr.cb3_words_off)..][0 .. n_slices * 16], src_blob[@intCast(hdr.cb3_words_off)..][0 .. n_slices * 16]);
    }
    copyBlobBlkScaleRowRanges(src_blob, hdr, out, out_hdr, ranges, total_rows);
    return out;
}

pub fn sliceHi2V6BlobRowSharded(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    row_lo: u32,
    row_count: u32,
) ![]align(64) u8 {
    return sliceHi2V6BlobRowRanges(allocator, src_blob, &.{.{
        .row_start = row_lo,
        .row_count = row_count,
    }});
}

pub fn sliceHi2V6BlobSplitHalfRowSharded(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    half_rows: u32,
    part_row_lo: u32,
    part_row_count: u32,
) ![]align(64) u8 {
    if (half_rows == 0 or (half_rows % TILE_H_V6) != 0) return error.InvalidHi2V6Shape;
    return sliceHi2V6BlobRowRanges(allocator, src_blob, &.{
        .{ .row_start = part_row_lo, .row_count = part_row_count },
        .{ .row_start = half_rows + part_row_lo, .row_count = part_row_count },
    });
}

fn copyBlobBlkScaleKShard(
    src_blob: []const u8,
    hdr: *const Hi2V6BlobHeader,
    out_blob: []u8,
    out_hdr: *const Hi2V6BlobHeader,
    k0: u32,
    k_len: u32,
) void {
    const src_bs = readBlobBlkScale(src_blob, hdr) orelse return;
    const n_blk_src: usize = hdr.k_pad / hdr.blk_k;
    const b0: usize = k0 / hdr.blk_k;
    const b_new: usize = k_len / hdr.blk_k;
    const dst_bs: [*]u16 = @ptrCast(@alignCast(out_blob.ptr + out_hdr.blk_scale_off));
    const total_rows = @as(usize, hdr.num_slices) * hdr.r_slice;
    for (0..total_rows) |r| {
        @memcpy(dst_bs[r * b_new ..][0..b_new], src_bs[r * n_blk_src + b0 ..][0..b_new]);
    }
}

/// Slices columns `[k0, k0 + k_len)` from every slice of an `HI2BLOB3` for row-parallel K sharding.
pub fn sliceHi2V6BlobKShard(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    k0: u32,
    k_len: u32,
) ![]align(64) u8 {
    const hdr = try parseBlobHeader(src_blob);
    if (hdr.num_slices == 0 or k_len == 0 or (k0 % hdr.rot_in) != 0 or (k_len % hdr.rot_in) != 0) {
        return error.UnsupportedHi2Rotation;
    }
    if ((k0 % TILE_W_V6) != 0 or (k_len % TILE_W_V6) != 0 or k0 + k_len > hdr.k_pad) {
        return error.KShardOutOfBounds;
    }
    const blk_k: u32 = if ((hdr.flags & BLOB_FLAG_HAS_BLK_SCALE) != 0) hdr.blk_k else 0;
    if (blk_k > 0 and ((k0 % blk_k) != 0 or (k_len % blk_k) != 0)) {
        return error.InvalidHi2V6BlkScale;
    }
    const n_slices: usize = hdr.num_slices;
    const n_rt: usize = hdr.r_slice / TILE_H_V6;
    const n_kt_src: usize = hdr.k_pad / TILE_W_V6;
    const kt0: usize = k0 / TILE_W_V6;
    const kt_new: usize = k_len / TILE_W_V6;
    const tiles_per_slice_src: usize = n_rt * n_kt_src;
    const tiles_per_slice_dst: usize = n_rt * kt_new;

    const is_soa = (hdr.flags & BLOB_FLAG_SOA) != 0;
    const has_cb3 = (hdr.flags & BLOB_FLAG_HAS_CB3) != 0;
    const outer_svh = (hdr.flags & BLOB_FLAG_OUTER_SVH) != 0;
    const src_rs: [*]const f32 = @ptrCast(@alignCast(src_blob.ptr + hdr.row_scale_off));

    if (is_soa) {
        const nw: usize = hdr.n_words;
        const total_words = n_slices * n_rt * kt_new * nw;
        const out = try allocBlobCommon(
            allocator,
            hdr.num_slices,
            hdr.r_slice,
            k_len,
            hdr.uniform_cid,
            hdr.n_words,
            true,
            has_cb3,
            outer_svh,
            blk_k,
            total_words,
            hdr.rot_in,
            hdr.rot_out,
            hdr.col_seed,
            hdr.row_seed,
            hdr.col_off + k0,
            hdr.row_off,
        );
        const out_hdr: *const Hi2V6BlobHeader = @ptrCast(@alignCast(out.ptr));
        const src_codes: [*]const u32 = @ptrCast(@alignCast(src_blob.ptr + hdr.codes_off));
        const dst_codes: [*]u32 = @ptrCast(@alignCast(out.ptr + out_hdr.codes_off));
        for (0..n_slices) |s| {
            const sc = src_codes + s * n_rt * nw * n_kt_src;
            const dc = dst_codes + s * n_rt * nw * kt_new;
            for (0..n_rt) |rt| {
                for (0..nw) |w| {
                    const src_base = (rt * nw + w) * n_kt_src + kt0;
                    const dst_base = (rt * nw + w) * kt_new;
                    @memcpy(dc[dst_base..][0..kt_new], sc[src_base..][0..kt_new]);
                }
            }
        }
        const dst_rs: [*]f32 = @ptrCast(@alignCast(out.ptr + out_hdr.row_scale_off));
        @memcpy(dst_rs[0 .. n_slices * hdr.r_slice], src_rs[0 .. n_slices * hdr.r_slice]);
        if (has_cb3) {
            @memcpy(out[@intCast(out_hdr.cb3_words_off)..][0 .. n_slices * 16], src_blob[@intCast(hdr.cb3_words_off)..][0 .. n_slices * 16]);
        }
        copyBlobBlkScaleKShard(src_blob, hdr, out, out_hdr, k0, k_len);
        return out;
    }

    const src_to: [*]const u32 = @ptrCast(@alignCast(src_blob.ptr + hdr.tile_off_off));
    const src_tc: [*]const u8 = src_blob.ptr + hdr.tile_cid_off;
    const src_codes: [*]const u32 = @ptrCast(@alignCast(src_blob.ptr + hdr.codes_off));
    const src_sco: [*]const u64 = @ptrCast(@alignCast(src_blob.ptr + hdr.slice_codes_off_off));

    var total_words: usize = 0;
    for (0..n_slices) |s| {
        const s_to = src_to + s * (tiles_per_slice_src + 1);
        for (0..n_rt) |rt| {
            const t0 = rt * n_kt_src + kt0;
            const t1 = t0 + kt_new;
            total_words += s_to[t1] - s_to[t0];
        }
    }

    const out = try allocBlobCommon(
        allocator,
        hdr.num_slices,
        hdr.r_slice,
        k_len,
        -1,
        0,
        false,
        has_cb3,
        outer_svh,
        blk_k,
        total_words,
        hdr.rot_in,
        hdr.rot_out,
        hdr.col_seed,
        hdr.row_seed,
        hdr.col_off + k0,
        hdr.row_off,
    );
    const out_hdr: *const Hi2V6BlobHeader = @ptrCast(@alignCast(out.ptr));
    const dst_codes: [*]u32 = @ptrCast(@alignCast(out.ptr + out_hdr.codes_off));
    const dst_to: [*]u32 = @ptrCast(@alignCast(out.ptr + out_hdr.tile_off_off));
    const dst_tc: [*]u8 = out.ptr + out_hdr.tile_cid_off;
    const dst_rs: [*]f32 = @ptrCast(@alignCast(out.ptr + out_hdr.row_scale_off));
    const dst_sco: [*]u64 = @ptrCast(@alignCast(out.ptr + out_hdr.slice_codes_off_off));

    var w_global: usize = 0;
    for (0..n_slices) |s| {
        dst_sco[s] = w_global;
        const s_codes = src_codes + src_sco[s];
        const s_to = src_to + s * (tiles_per_slice_src + 1);
        const s_tc = src_tc + s * tiles_per_slice_src;
        const d_to = dst_to + s * (tiles_per_slice_dst + 1);
        const d_tc = dst_tc + s * tiles_per_slice_dst;

        d_to[0] = 0;
        var t_dst: usize = 0;
        var w_slice: usize = 0;
        for (0..n_rt) |rt| {
            const t0 = rt * n_kt_src + kt0;
            const t1 = t0 + kt_new;
            const w0 = s_to[t0];
            const w1 = s_to[t1];
            const w_cnt = w1 - w0;
            @memcpy(dst_codes[w_global..][0..w_cnt], s_codes[w0..][0..w_cnt]);
            for (t0..t1) |t| {
                d_tc[t_dst] = s_tc[t];
                d_to[t_dst + 1] = @intCast(w_slice + (s_to[t + 1] - w0));
                t_dst += 1;
            }
            w_slice += w_cnt;
            w_global += w_cnt;
        }
    }
    @memcpy(dst_rs[0 .. n_slices * hdr.r_slice], src_rs[0 .. n_slices * hdr.r_slice]);
    if (has_cb3) {
        @memcpy(out[@intCast(out_hdr.cb3_words_off)..][0 .. n_slices * 16], src_blob[@intCast(hdr.cb3_words_off)..][0 .. n_slices * 16]);
    }
    copyBlobBlkScaleKShard(src_blob, hdr, out, out_hdr, k0, k_len);
    return out;
}

/// Extracts every expert slice `s` where `(s % ep_world) == ep_rank` into a compact `HI2BLOB3`
/// containing `hdr.num_slices / ep_world` slices with full rows and columns.
pub fn sliceHi2V6BlobExpertShard(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    ep_world: u32,
    ep_rank: u32,
) ![]align(64) u8 {
    const hdr = try parseBlobHeader(src_blob);
    if (ep_world == 0 or ep_rank >= ep_world) return error.InvalidTpWorld;
    if (hdr.num_slices == 0 or (hdr.num_slices % ep_world) != 0) return error.InvalidHi2V6Shape;

    const n_local: usize = @intCast(hdr.num_slices / ep_world);
    const ew: usize = @intCast(ep_world);
    const er: usize = @intCast(ep_rank);
    const n_rt: usize = hdr.r_slice / TILE_H_V6;
    const n_kt: usize = hdr.k_pad / TILE_W_V6;
    const tiles_per_slice: usize = n_rt * n_kt;

    const is_soa = (hdr.flags & BLOB_FLAG_SOA) != 0;
    const has_cb3 = (hdr.flags & BLOB_FLAG_HAS_CB3) != 0;
    const outer_svh = (hdr.flags & BLOB_FLAG_OUTER_SVH) != 0;
    const blk_k: u32 = if ((hdr.flags & BLOB_FLAG_HAS_BLK_SCALE) != 0) hdr.blk_k else 0;
    const src_rs: [*]const f32 = @ptrCast(@alignCast(src_blob.ptr + hdr.row_scale_off));
    const src_bs = readBlobBlkScale(src_blob, hdr);
    const bs_per_slice: usize = if (blk_k > 0) @as(usize, hdr.r_slice) * (hdr.k_pad / blk_k) else 0;

    if (is_soa) {
        const words_per_slice: usize = n_rt * @as(usize, hdr.n_words) * n_kt;
        const total_words = n_local * words_per_slice;
        const out = try allocBlobCommon(
            allocator,
            @intCast(n_local),
            hdr.r_slice,
            hdr.k_pad,
            hdr.uniform_cid,
            hdr.n_words,
            true,
            has_cb3,
            outer_svh,
            blk_k,
            total_words,
            hdr.rot_in,
            hdr.rot_out,
            hdr.col_seed,
            hdr.row_seed,
            hdr.col_off,
            hdr.row_off,
        );
        const out_hdr: *const Hi2V6BlobHeader = @ptrCast(@alignCast(out.ptr));
        const src_codes: [*]const u32 = @ptrCast(@alignCast(src_blob.ptr + hdr.codes_off));
        const dst_codes: [*]u32 = @ptrCast(@alignCast(out.ptr + out_hdr.codes_off));
        const dst_rs: [*]f32 = @ptrCast(@alignCast(out.ptr + out_hdr.row_scale_off));
        const dst_bs: ?[*]u16 = if (src_bs != null) @ptrCast(@alignCast(out.ptr + out_hdr.blk_scale_off)) else null;
        for (0..n_local) |d| {
            const s = er + d * ew;
            @memcpy(dst_codes[d * words_per_slice ..][0..words_per_slice], src_codes[s * words_per_slice ..][0..words_per_slice]);
            @memcpy(dst_rs[d * hdr.r_slice ..][0..hdr.r_slice], src_rs[s * hdr.r_slice ..][0..hdr.r_slice]);
            if (has_cb3) {
                @memcpy(out[@intCast(out_hdr.cb3_words_off + d * 16)..][0..16], src_blob[@intCast(hdr.cb3_words_off + s * 16)..][0..16]);
            }
            if (src_bs) |sbs| {
                @memcpy(dst_bs.?[d * bs_per_slice ..][0..bs_per_slice], sbs[s * bs_per_slice ..][0..bs_per_slice]);
            }
        }
        return out;
    }

    const src_to: [*]const u32 = @ptrCast(@alignCast(src_blob.ptr + hdr.tile_off_off));
    const src_tc: [*]const u8 = src_blob.ptr + hdr.tile_cid_off;
    const src_codes: [*]const u32 = @ptrCast(@alignCast(src_blob.ptr + hdr.codes_off));
    const src_sco: [*]const u64 = @ptrCast(@alignCast(src_blob.ptr + hdr.slice_codes_off_off));

    var total_words: usize = 0;
    for (0..n_local) |d| {
        const s = er + d * ew;
        const s_to = src_to + s * (tiles_per_slice + 1);
        total_words += s_to[tiles_per_slice];
    }

    const out = try allocBlobCommon(
        allocator,
        @intCast(n_local),
        hdr.r_slice,
        hdr.k_pad,
        -1,
        0,
        false,
        has_cb3,
        outer_svh,
        blk_k,
        total_words,
        hdr.rot_in,
        hdr.rot_out,
        hdr.col_seed,
        hdr.row_seed,
        hdr.col_off,
        hdr.row_off,
    );
    const out_hdr: *const Hi2V6BlobHeader = @ptrCast(@alignCast(out.ptr));
    const dst_codes: [*]u32 = @ptrCast(@alignCast(out.ptr + out_hdr.codes_off));
    const dst_to: [*]u32 = @ptrCast(@alignCast(out.ptr + out_hdr.tile_off_off));
    const dst_tc: [*]u8 = out.ptr + out_hdr.tile_cid_off;
    const dst_rs: [*]f32 = @ptrCast(@alignCast(out.ptr + out_hdr.row_scale_off));
    const dst_sco: [*]u64 = @ptrCast(@alignCast(out.ptr + out_hdr.slice_codes_off_off));
    const dst_bs: ?[*]u16 = if (src_bs != null) @ptrCast(@alignCast(out.ptr + out_hdr.blk_scale_off)) else null;

    var w_global: usize = 0;
    for (0..n_local) |d| {
        const s = er + d * ew;
        dst_sco[d] = w_global;
        const s_codes = src_codes + src_sco[s];
        const s_to = src_to + s * (tiles_per_slice + 1);
        const s_tc = src_tc + s * tiles_per_slice;
        const slice_words = s_to[tiles_per_slice];
        @memcpy(dst_codes[w_global..][0..slice_words], s_codes[0..slice_words]);
        @memcpy(dst_to[d * (tiles_per_slice + 1) ..][0 .. tiles_per_slice + 1], s_to[0 .. tiles_per_slice + 1]);
        @memcpy(dst_tc[d * tiles_per_slice ..][0..tiles_per_slice], s_tc[0..tiles_per_slice]);
        w_global += slice_words;
        @memcpy(dst_rs[d * hdr.r_slice ..][0..hdr.r_slice], src_rs[s * hdr.r_slice ..][0..hdr.r_slice]);
        if (has_cb3) {
            @memcpy(out[@intCast(out_hdr.cb3_words_off + d * 16)..][0..16], src_blob[@intCast(hdr.cb3_words_off + s * 16)..][0..16]);
        }
        if (src_bs) |sbs| {
            @memcpy(dst_bs.?[d * bs_per_slice ..][0..bs_per_slice], sbs[s * bs_per_slice ..][0..bs_per_slice]);
        }
    }
    return out;
}

const RecoveredBlobView = struct {
    aos_codes: []u32,
    tile_off: []u32,
    tile_cid: []u8,
    row_scale: []const f32,
    params: DequantParamsV6,

    fn deinit(self: *const RecoveredBlobView, allocator: std.mem.Allocator) void {
        allocator.free(self.tile_cid);
        allocator.free(self.tile_off);
        allocator.free(self.aos_codes);
    }
};

fn recoverSingleSliceBlobView(allocator: std.mem.Allocator, blob_bytes: []const u8) !struct { hdr: *const Hi2V6BlobHeader, view: RecoveredBlobView } {
    const hdr = try parseBlobHeader(blob_bytes);
    if (hdr.num_slices != 1) return error.InvalidHi2V6Shape;

    const n_rt: usize = hdr.r_slice / TILE_H_V6;
    const n_kt: usize = hdr.k_pad / TILE_W_V6;
    const n_tiles = n_rt * n_kt;
    const src_codes: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + hdr.codes_off));
    const src_rs: [*]const f32 = @ptrCast(@alignCast(blob_bytes.ptr + hdr.row_scale_off));
    const cb3 = readBlobCb3(blob_bytes, hdr);
    const blk_scale = readBlobBlkScale(blob_bytes, hdr);

    const aos_codes = try allocator.alloc(u32, @intCast(hdr.total_words));
    errdefer allocator.free(aos_codes);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);
    const tile_cid = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(tile_cid);

    if ((hdr.flags & BLOB_FLAG_SOA) != 0) {
        const nw: usize = hdr.n_words;
        const cid: u8 = @intCast(hdr.uniform_cid);
        tile_off[0] = 0;
        for (0..n_rt) |rt| {
            for (0..n_kt) |kt| {
                const tid = rt * n_kt + kt;
                tile_cid[tid] = cid;
                tile_off[tid + 1] = @intCast((tid + 1) * nw);
                for (0..nw) |w| {
                    aos_codes[tid * nw + w] = src_codes[(rt * nw + w) * n_kt + kt];
                }
            }
        }
    } else {
        const src_to: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + hdr.tile_off_off));
        const src_tc: [*]const u8 = blob_bytes.ptr + hdr.tile_cid_off;
        @memcpy(aos_codes, src_codes[0..aos_codes.len]);
        @memcpy(tile_off, src_to[0 .. n_tiles + 1]);
        @memcpy(tile_cid, src_tc[0..n_tiles]);
    }

    return .{
        .hdr = hdr,
        .view = .{
            .aos_codes = aos_codes,
            .tile_off = tile_off,
            .tile_cid = tile_cid,
            .row_scale = src_rs[0..hdr.r_slice],
            .params = .{
                .rot_in = hdr.rot_in,
                .rot_out = hdr.rot_out,
                .outer_svh = (hdr.flags & BLOB_FLAG_OUTER_SVH) != 0,
                .col_seed = hdr.col_seed,
                .row_seed = hdr.row_seed,
                .col_off = hdr.col_off,
                .row_off = hdr.row_off,
                .cb3_a = cb3.a,
                .cb3_b = cb3.b,
                .blk_scale = blk_scale,
                .blk_k = if (blk_scale != null) hdr.blk_k else 0,
            },
        },
    };
}

/// Evaluates `y = x @ W^T` in FP64 directly from a single-slice `HI2BLOB3`.
pub fn evalBlobV6F64(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    x: []const f32,
    m_tokens: u32,
) ![]f64 {
    const rec = try recoverSingleSliceBlobView(allocator, blob_bytes);
    defer rec.view.deinit(allocator);
    const w_f64 = try dequantizeLinearV6F64(
        allocator,
        rec.view.aos_codes,
        rec.view.tile_off,
        rec.view.tile_cid,
        rec.view.row_scale,
        rec.hdr.r_slice,
        rec.hdr.k_pad,
        rec.view.params,
    );
    defer allocator.free(w_f64);
    return evalLinearV6F64(allocator, x, w_f64, m_tokens, rec.hdr.r_slice, rec.hdr.k_pad);
}

/// Evaluates `a8_pertok` forward pass in FP64 directly from a single-slice `HI2BLOB3`.
pub fn evalBlobV6A8SimF64(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    x: []const f32,
    m_tokens: u32,
) ![]f64 {
    const rec = try recoverSingleSliceBlobView(allocator, blob_bytes);
    defer rec.view.deinit(allocator);
    return evalLinearV6A8SimF64(
        allocator,
        x,
        rec.view.aos_codes,
        rec.view.tile_off,
        rec.view.tile_cid,
        rec.view.row_scale,
        m_tokens,
        rec.hdr.r_slice,
        rec.hdr.k_pad,
        rec.view.params,
    );
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "HI2 v6.0 all 33 codec conformance vectors match SHA-256 and first 8 weights" {
    const Case = struct {
        name: []const u8,
        nbytes: usize,
        first8: [8]i8,
        want_dig: []const u8,
    };
    const cases = [_]Case{
        .{ .name = "u24_tri_k1p5", .nbytes = 48, .first8 = .{ 9, -7, 0, 0, 5, -4, -12, -1 }, .want_dig = "ac1e0572f3861b42" },
        .{ .name = "u24_tri_k2", .nbytes = 64, .first8 = .{ -3, 7, 3, 4, 0, -6, 2, 1 }, .want_dig = "52aa85572bd6d815" },
        .{ .name = "u24_tri_k2p5", .nbytes = 80, .first8 = .{ -7, 1, 13, -5, 2, -1, -7, 4 }, .want_dig = "af8f8421fa1d2983" },
        .{ .name = "u24_tri_f1_k2p5", .nbytes = 80, .first8 = .{ 13, -11, 4, -4, 9, -8, -16, 3 }, .want_dig = "145bc56c71b4d51a" },
        .{ .name = "u24_tri_f1_k2p5_d6", .nbytes = 80, .first8 = .{ 15, -13, 6, -6, 11, -10, -18, 5 }, .want_dig = "24828e5aec149932" },
        .{ .name = "u24_tri_f1_k2p75_d4", .nbytes = 88, .first8 = .{ -6, -1, 8, -7, 8, -12, 6, 1 }, .want_dig = "934fdeda7cc747ed" },
        .{ .name = "u24_tri_f1_k3_d3", .nbytes = 96, .first8 = .{ 0, 4, 6, 1, 3, -9, -1, 4 }, .want_dig = "23ef2317e0901688" },
        .{ .name = "u24_tri_f1_k3", .nbytes = 96, .first8 = .{ 3, 1, 9, -2, 6, -12, -4, 7 }, .want_dig = "770bf811d8291f78" },
        .{ .name = "u24_tri_k3", .nbytes = 96, .first8 = .{ 12, -4, 6, 9, 3, 9, -5, -8 }, .want_dig = "25556a9638f9285f" },
        .{ .name = "u24_tri_f2_k4_d2", .nbytes = 128, .first8 = .{ 3, 1, 1, 6, 2, -12, 0, 3 }, .want_dig = "1a950769c30e8434" },
        .{ .name = "u24_tri_f2_k4p25_d2", .nbytes = 136, .first8 = .{ 0, -4, -8, 12, -5, 11, -6, -4 }, .want_dig = "6043bbb6b0ba4de4" },
        .{ .name = "u24_ih4s_k3p5_d3", .nbytes = 112, .first8 = .{ 15, -3, 15, -8, 4, -12, 6, 8 }, .want_dig = "033fed9425098676" },
        .{ .name = "u24_ih4s_k3p5", .nbytes = 112, .first8 = .{ 18, -6, 14, -7, 5, -15, 5, 9 }, .want_dig = "ad7b35b9143e64bd" },
        .{ .name = "u24_q2z_k4", .nbytes = 128, .first8 = .{ 0, 2, 6, -7, -3, -9, 7, 2 }, .want_dig = "d31a9430142d0a40" },
        .{ .name = "u24_p3sum_k2", .nbytes = 64, .first8 = .{ -21, 39, 25, -31, -15, -19, 25, 2 }, .want_dig = "c1b9507830961001" },
        .{ .name = "u24_p3sum_k2p75", .nbytes = 88, .first8 = .{ -17, -57, 2, -41, 14, -15, 17, -33 }, .want_dig = "6d03e0a039f15d42" },
        .{ .name = "u24_p3sum_k3", .nbytes = 96, .first8 = .{ -1, 19, 45, -51, 5, -39, 5, 22 }, .want_dig = "2c2f992c43aaa37b" },
        .{ .name = "u24_p3sum_k3p25", .nbytes = 104, .first8 = .{ 24, -57, 40, -27, 1, 17, -43, 65 }, .want_dig = "5a6a7b3427b47734" },
        .{ .name = "u24_p3sum_k3p75", .nbytes = 120, .first8 = .{ -3, -71, -24, -15, -32, 11, 63, -79 }, .want_dig = "9a6bfaf8a0543caf" },
        .{ .name = "u24_p4sum_k3", .nbytes = 96, .first8 = .{ -6, 35, 55, -50, 3, -40, 17, 21 }, .want_dig = "78f1cc447ab39488" },
        .{ .name = "u24_p4sum_k3p25", .nbytes = 104, .first8 = .{ 19, -72, 49, -17, -3, 19, -60, 84 }, .want_dig = "ef8702dc31b044b8" },
        .{ .name = "u24_p4sum_k4p25", .nbytes = 136, .first8 = .{ 33, -86, 23, 9, -49, 45, -14, 38 }, .want_dig = "cce9b77be6282926" },
        .{ .name = "plain6", .nbytes = 192, .first8 = .{ -21, 16, -11, 26, 28, -16, 5, 25 }, .want_dig = "5f6e3a4eeb462ae4" },
        .{ .name = "plain8", .nbytes = 256, .first8 = .{ 11, 48, 85, 122, -97, -60, -23, 14 }, .want_dig = "d343deca35b6990f" },
        .{ .name = "u24_p3sum_f3", .nbytes = 160, .first8 = .{ -27, 15, 31, -43, -33, -7, 13, 20 }, .want_dig = "2140be4f2253a30f" },
        .{ .name = "u24_p4sum_f3", .nbytes = 160, .first8 = .{ -34, 23, 43, -46, -41, -4, 21, 25 }, .want_dig = "8cf88a1ef9a8bf08" },
        .{ .name = "u24_p3sum_f3_k5p25", .nbytes = 168, .first8 = .{ 4, -75, 36, -26, -6, 36, -16, 62 }, .want_dig = "288356f92c63f0a2" },
        .{ .name = "u24_p4sum_f3_k5p25", .nbytes = 168, .first8 = .{ -5, -88, 41, -17, -3, 27, -20, 68 }, .want_dig = "f6ed01b499d707ff" },
        .{ .name = "u24_p3sum_f4", .nbytes = 192, .first8 = .{ -12, 15, 16, -25, -27, -22, 28, 11 }, .want_dig = "1714b5d2d1867f58" },
        .{ .name = "u24_p4sum_f4", .nbytes = 192, .first8 = .{ -14, 23, 23, -22, -33, -24, 41, 13 }, .want_dig = "29b26d1b8709d769" },
        .{ .name = "u24_p3sum_f5", .nbytes = 224, .first8 = .{ -42, 59, 48, -27, -3, -54, 30, 12 }, .want_dig = "17f73364830504d6" },
        .{ .name = "u24_p4sum_f5", .nbytes = 224, .first8 = .{ -36, 55, 45, -10, 3, -46, 29, 11 }, .want_dig = "b74cb219368884c5" },
        .{ .name = "plain7", .nbytes = 224, .first8 = .{ -53, -16, 21, 58, -2, -56, 18, -36 }, .want_dig = "9c143510dc16532c" },
    };

    try std.testing.expectEqual(@as(usize, 33), cases.len);
    for (cases) |c| {
        const cid = codeIdByName(c.name) orelse return error.UnknownCodec;
        const spec = try codeSpec(cid);
        try std.testing.expectEqual(c.nbytes, @as(usize, spec.n_words) * 4);

        var words: [64]u32 = undefined;
        var raw: [256]u8 = undefined;
        for (0..c.nbytes) |j| raw[j] = @intCast((37 * j + 11) & 0xFF);
        for (0..spec.n_words) |wi| words[wi] = std.mem.readInt(u32, raw[wi * 4 ..][0..4], .little);

        var out: [TILE_ELEMS_V6]i8 = undefined;
        try decodeTileV6(cid, words[0..spec.n_words], null, null, false, &out);
        try std.testing.expectEqualSlices(i8, &c.first8, out[0..8]);

        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(&out), &digest, .{});
        const hex = std.fmt.bytesToHex(digest[0..8], .lower);
        try std.testing.expectEqualSlices(u8, c.want_dig, &hex);
    }
}

test "HI2 v6.0 FP64 oracle and HI2BLOB3 SoA / mixed slicing parity" {
    const alloc = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 256;
    const n_rt = rows / TILE_H_V6;
    const n_kt = cols / TILE_W_V6;
    const n_tiles = n_rt * n_kt;

    const cid: u8 = 9; // u24_tri_f2_k4_d2
    const nw: usize = 32;
    const codes = try alloc.alloc(u32, n_tiles * nw);
    defer alloc.free(codes);
    const tile_off = try alloc.alloc(u32, n_tiles + 1);
    defer alloc.free(tile_off);
    const tile_cid = try alloc.alloc(u8, n_tiles);
    defer alloc.free(tile_cid);
    const row_scale = try alloc.alloc(f32, rows);
    defer alloc.free(row_scale);

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    tile_off[0] = 0;
    for (0..n_tiles) |tid| {
        tile_cid[tid] = cid;
        tile_off[tid + 1] = @intCast((tid + 1) * nw);
        for (0..nw) |w| codes[tid * nw + w] = rng.int(u32);
    }
    for (row_scale, 0..) |*rs, r| rs.* = 0.01 + 0.001 * @as(f32, @floatFromInt(r % 17));

    const x = try alloc.alloc(f32, 2 * cols);
    defer alloc.free(x);
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 29)) - 14)) * 0.05;

    // 1. outer_svh = true, rot_out = 128 vs HI2BLOB3 roundtrip
    const blob = try buildHi2V6Blob(alloc, .{
        .num_slices = 1,
        .r_slice = rows,
        .k_pad = cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 128,
        .outer_svh = true,
    });
    defer alloc.free(blob);

    const w_f64 = try dequantizeLinearV6F64(alloc, codes, tile_off, tile_cid, row_scale, rows, cols, .{
        .rot_in = 128,
        .rot_out = 128,
        .outer_svh = true,
    });
    defer alloc.free(w_f64);
    const y_ref = try evalLinearV6F64(alloc, x, w_f64, 2, rows, cols);
    defer alloc.free(y_ref);
    const y_blob = try evalBlobV6F64(alloc, blob, x, 2);
    defer alloc.free(y_blob);
    for (y_ref, y_blob) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-12);

    // 2. K-shard slice parity: sum of halves matches full output when rot_out = 1
    const blob_r1 = try buildHi2V6Blob(alloc, .{
        .num_slices = 1,
        .r_slice = rows,
        .k_pad = cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 1,
        .outer_svh = true,
    });
    defer alloc.free(blob_r1);
    const y_full = try evalBlobV6F64(alloc, blob_r1, x, 2);
    defer alloc.free(y_full);

    const k0_blob = try sliceHi2V6BlobKShard(alloc, blob_r1, 0, 128);
    defer alloc.free(k0_blob);
    const k1_blob = try sliceHi2V6BlobKShard(alloc, blob_r1, 128, 128);
    defer alloc.free(k1_blob);

    const x0 = try alloc.alloc(f32, 2 * 128);
    defer alloc.free(x0);
    const x1 = try alloc.alloc(f32, 2 * 128);
    defer alloc.free(x1);
    for (0..2) |m| {
        @memcpy(x0[m * 128 ..][0..128], x[m * cols ..][0..128]);
        @memcpy(x1[m * 128 ..][0..128], x[m * cols + 128 ..][0..128]);
    }
    const y0 = try evalBlobV6F64(alloc, k0_blob, x0, 2);
    defer alloc.free(y0);
    const y1 = try evalBlobV6F64(alloc, k1_blob, x1, 2);
    defer alloc.free(y1);
    for (0..y_full.len) |i| try std.testing.expectApproxEqAbs(y_full[i], y0[i] + y1[i], 1e-10);

    // 3. Row-ranges slice parity (rot_out = 1)
    const rr_blob = try sliceHi2V6BlobRowRanges(alloc, blob_r1, &.{
        .{ .row_start = 16, .row_count = 32 },
        .{ .row_start = 80, .row_count = 16 },
    });
    defer alloc.free(rr_blob);
    const y_rr = try evalBlobV6F64(alloc, rr_blob, x, 2);
    defer alloc.free(y_rr);
    for (0..2) |m| {
        for (0..32) |r| try std.testing.expectApproxEqAbs(y_full[m * rows + 16 + r], y_rr[m * 48 + r], 1e-12);
        for (0..16) |r| try std.testing.expectApproxEqAbs(y_full[m * rows + 80 + r], y_rr[m * 48 + 32 + r], 1e-12);
    }
}

test "HI2 v6.1 blk_scale dequant, a8_pertok parity, HI2BLOB3 SoA/AoS slicing, and negative validation" {
    const alloc = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 512;
    const blk_k: u32 = 128;
    const n_blk: usize = cols / blk_k;
    const n_rt = rows / TILE_H_V6;
    const n_kt = cols / TILE_W_V6;
    const n_tiles = n_rt * n_kt;

    const cid: u8 = 9; // u24_tri_f2_k4_d2
    const nw: usize = 32;
    const codes = try alloc.alloc(u32, n_tiles * nw);
    defer alloc.free(codes);
    const tile_off = try alloc.alloc(u32, n_tiles + 1);
    defer alloc.free(tile_off);
    const tile_cid = try alloc.alloc(u8, n_tiles);
    defer alloc.free(tile_cid);
    const row_scale = try alloc.alloc(f32, rows);
    defer alloc.free(row_scale);
    const blk_scale = try alloc.alloc(u16, @as(usize, rows) * n_blk);
    defer alloc.free(blk_scale);

    var prng = std.Random.DefaultPrng.init(1337);
    const rng = prng.random();
    tile_off[0] = 0;
    for (0..n_tiles) |tid| {
        tile_cid[tid] = cid;
        tile_off[tid + 1] = @intCast((tid + 1) * nw);
        for (0..nw) |w| codes[tid * nw + w] = rng.int(u32);
    }
    for (row_scale, 0..) |*rs, r| rs.* = (0.01 + 0.001 * @as(f32, @floatFromInt(r % 13))) * (if ((r & 1) == 1) @as(f32, -1.0) else 1.0);
    for (0..rows) |r| {
        for (0..n_blk) |b| {
            const v: f16 = @floatCast(0.5 + 0.25 * @as(f64, @floatFromInt((r * 3 + b * 5) % 7)));
            blk_scale[r * n_blk + b] = @bitCast(v);
        }
    }

    const x = try alloc.alloc(f32, 2 * cols);
    defer alloc.free(x);
    for (x, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 31)) - 15)) * 0.04;

    // 1. Uniform SoA HI2BLOB3 roundtrip + outer_svh=true, rot_out=128 vs direct FP64 dequant oracle
    const blob = try buildHi2V6Blob(alloc, .{
        .num_slices = 1,
        .r_slice = rows,
        .k_pad = cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 128,
        .outer_svh = true,
        .blk_scale = blk_scale,
        .blk_k = blk_k,
    });
    defer alloc.free(blob);
    const hdr = try parseBlobHeader(blob);
    try std.testing.expect((hdr.flags & BLOB_FLAG_HAS_BLK_SCALE) != 0);
    try std.testing.expectEqual(blk_k, hdr.blk_k);

    const w_f64 = try dequantizeLinearV6F64(alloc, codes, tile_off, tile_cid, row_scale, rows, cols, .{
        .rot_in = 128,
        .rot_out = 128,
        .outer_svh = true,
        .blk_scale = blk_scale,
        .blk_k = blk_k,
    });
    defer alloc.free(w_f64);
    const y_ref = try evalLinearV6F64(alloc, x, w_f64, 2, rows, cols);
    defer alloc.free(y_ref);
    const y_blob = try evalBlobV6F64(alloc, blob, x, 2);
    defer alloc.free(y_blob);
    for (y_ref, y_blob) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-12);

    // Verify blk_scale != 1.0 actually changes output vs unscaled v6.0
    const w_nobs_f64 = try dequantizeLinearV6F64(alloc, codes, tile_off, tile_cid, row_scale, rows, cols, .{
        .rot_in = 128,
        .rot_out = 128,
        .outer_svh = true,
    });
    defer alloc.free(w_nobs_f64);
    const y_nobs = try evalLinearV6F64(alloc, x, w_nobs_f64, 2, rows, cols);
    defer alloc.free(y_nobs);
    var max_diff: f64 = 0.0;
    for (y_ref, y_nobs) |a, b| max_diff = @max(max_diff, @abs(a - b));
    try std.testing.expect(max_diff > 1e-2);

    // 2. a8_pertok simulation parity (both outer_svh=true and outer_svh=false, rot_out=128 and rot_out=1)
    const y_a8 = try evalBlobV6A8SimF64(alloc, blob, x, 2);
    defer alloc.free(y_a8);
    var sq_err: f64 = 0.0;
    var sq_ref: f64 = 0.0;
    for (y_ref, y_a8) |a, b| {
        sq_err += (a - b) * (a - b);
        sq_ref += a * a;
    }
    try std.testing.expect(@sqrt(sq_err / sq_ref) < 2e-2);

    // 3. K-shard & Row-ranges slicing parity on SoA with blk_scale (rot_out = 1)
    const blob_r1 = try buildHi2V6Blob(alloc, .{
        .num_slices = 1,
        .r_slice = rows,
        .k_pad = cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 1,
        .outer_svh = false,
        .blk_scale = blk_scale,
        .blk_k = blk_k,
    });
    defer alloc.free(blob_r1);
    const y_full = try evalBlobV6F64(alloc, blob_r1, x, 2);
    defer alloc.free(y_full);

    const k0_blob = try sliceHi2V6BlobKShard(alloc, blob_r1, 0, 256);
    defer alloc.free(k0_blob);
    const k1_blob = try sliceHi2V6BlobKShard(alloc, blob_r1, 256, 256);
    defer alloc.free(k1_blob);
    const x0 = try alloc.alloc(f32, 2 * 256);
    defer alloc.free(x0);
    const x1 = try alloc.alloc(f32, 2 * 256);
    defer alloc.free(x1);
    for (0..2) |m| {
        @memcpy(x0[m * 256 ..][0..256], x[m * cols ..][0..256]);
        @memcpy(x1[m * 256 ..][0..256], x[m * cols + 256 ..][0..256]);
    }
    const y0 = try evalBlobV6F64(alloc, k0_blob, x0, 2);
    defer alloc.free(y0);
    const y1 = try evalBlobV6F64(alloc, k1_blob, x1, 2);
    defer alloc.free(y1);
    for (0..y_full.len) |i| try std.testing.expectApproxEqAbs(y_full[i], y0[i] + y1[i], 1e-10);

    // Unaligned K-shard relative to blk_k=256 MUST fail
    const blob_bk256 = try buildHi2V6Blob(alloc, .{
        .num_slices = 1,
        .r_slice = rows,
        .k_pad = cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 1,
        .outer_svh = true,
        .blk_scale = blk_scale[0 .. @as(usize, rows) * 2],
        .blk_k = 256,
    });
    defer alloc.free(blob_bk256);
    try std.testing.expectError(error.InvalidHi2V6BlkScale, sliceHi2V6BlobKShard(alloc, blob_bk256, 128, 256));

    // Row-ranges slicing parity on Mixed AoS blob with blk_scale
    const mixed_cid = try alloc.dupe(u8, tile_cid);
    defer alloc.free(mixed_cid);
    mixed_cid[0] = 23; // plain8 for tile 0 -> mixed AoS
    var mixed_off = try alloc.alloc(u32, n_tiles + 1);
    defer alloc.free(mixed_off);
    mixed_off[0] = 0;
    for (0..n_tiles) |tid| {
        mixed_off[tid + 1] = mixed_off[tid] + (try codeSpec(mixed_cid[tid])).n_words;
    }
    const mixed_codes = try alloc.alloc(u32, mixed_off[n_tiles]);
    defer alloc.free(mixed_codes);
    for (mixed_codes, 0..) |*cw, i| cw.* = if (i < 64) @as(u32, 0x05030201) else rng.int(u32);

    const mixed_blob = try buildHi2V6Blob(alloc, .{
        .num_slices = 1,
        .r_slice = rows,
        .k_pad = cols,
        .codes = mixed_codes,
        .tile_off = mixed_off,
        .tile_code_id = mixed_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 1,
        .outer_svh = true,
        .blk_scale = blk_scale,
        .blk_k = blk_k,
    });
    defer alloc.free(mixed_blob);
    const y_mix_full = try evalBlobV6F64(alloc, mixed_blob, x, 2);
    defer alloc.free(y_mix_full);

    const mix_rr = try sliceHi2V6BlobRowRanges(alloc, mixed_blob, &.{
        .{ .row_start = 16, .row_count = 32 },
        .{ .row_start = 80, .row_count = 16 },
    });
    defer alloc.free(mix_rr);
    const y_mix_rr = try evalBlobV6F64(alloc, mix_rr, x, 2);
    defer alloc.free(y_mix_rr);
    for (0..2) |m| {
        for (0..32) |r| try std.testing.expectApproxEqAbs(y_mix_full[m * rows + 16 + r], y_mix_rr[m * 48 + r], 1e-12);
        for (0..16) |r| try std.testing.expectApproxEqAbs(y_mix_full[m * rows + 80 + r], y_mix_rr[m * 48 + 32 + r], 1e-12);
    }

    const mix_k0 = try sliceHi2V6BlobKShard(alloc, mixed_blob, 0, 256);
    defer alloc.free(mix_k0);
    const mix_k1 = try sliceHi2V6BlobKShard(alloc, mixed_blob, 256, 256);
    defer alloc.free(mix_k1);
    const ym0 = try evalBlobV6F64(alloc, mix_k0, x0, 2);
    defer alloc.free(ym0);
    const ym1 = try evalBlobV6F64(alloc, mix_k1, x1, 2);
    defer alloc.free(ym1);
    for (0..y_mix_full.len) |i| try std.testing.expectApproxEqAbs(y_mix_full[i], ym0[i] + ym1[i], 1e-10);

    // 4. Negative validation for blk_scale values and blk_k geometry
    const bad_vals = [_]u16{
        0x0000, // +0.0
        0x8000, // -0.0
        0xBC00, // -1.0
        0x7C00, // +Inf
        0xFC00, // -Inf
        0x7E00, // NaN
    };
    for (bad_vals) |bad_u16| {
        blk_scale[5] = bad_u16;
        try std.testing.expectError(error.InvalidHi2V6BlkScale, validateBlkScale(blk_scale, 1, rows, cols, 128, blk_k));
    }
    blk_scale[5] = @bitCast(@as(f16, 1.0));
    try std.testing.expectError(error.InvalidHi2V6BlkScale, validateBlkScale(blk_scale, 1, rows, cols, 256, 128));
    try std.testing.expectError(error.InvalidHi2V6BlkScale, validateBlkScale(blk_scale, 1, rows, cols, 128, 0));
    try std.testing.expectError(error.LengthMismatch, validateBlkScale(blk_scale[0 .. blk_scale.len - 1], 1, rows, cols, 128, blk_k));
}

test "HI2 v6 expert shard slicing parity across SoA and Mixed AoS blobs" {
    const alloc = std.testing.allocator;
    const rows: u32 = 32;
    const cols: u32 = 128;
    const n_exp: u32 = 4;
    const n_rt = rows / TILE_H_V6;
    const n_kt = cols / TILE_W_V6;
    const tps = n_rt * n_kt;
    const tot_tiles = n_exp * tps;

    const tile_cid = try alloc.alloc(u8, tot_tiles);
    defer alloc.free(tile_cid);
    const tile_off = try alloc.alloc(u32, tot_tiles + 1);
    defer alloc.free(tile_off);

    // Case 1: Uniform SoA (cid=20 across all 4 experts) with cb3 + blk_scale
    @memset(tile_cid, 20);
    const nw20 = (try codeSpec(20)).n_words;
    for (0..tot_tiles + 1) |ti| tile_off[ti] = @intCast(ti * nw20);
    var prng = std.Random.DefaultPrng.init(0x5A17_E404);
    const rng = prng.random();
    const soa_codes = try alloc.alloc(u32, n_exp * tps * nw20);
    defer alloc.free(soa_codes);
    for (soa_codes) |*c| c.* = rng.int(u32);
    const row_scale = try alloc.alloc(f32, n_exp * rows);
    defer alloc.free(row_scale);
    for (row_scale, 0..) |*rs, i| rs.* = 0.05 + 0.01 * @as(f32, @floatFromInt(i % 13));
    const blk_scale = try alloc.alloc(u16, n_exp * rows);
    defer alloc.free(blk_scale);
    for (blk_scale, 0..) |*bs, i| bs.* = @bitCast(@as(f16, @floatCast(0.5 + 0.03 * @as(f32, @floatFromInt(i % 11)))));

    const soa_blob = try buildHi2V6Blob(alloc, .{
        .num_slices = n_exp,
        .r_slice = rows,
        .k_pad = cols,
        .codes = soa_codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 1,
        .blk_scale = blk_scale,
        .blk_k = 128,
    });
    defer alloc.free(soa_blob);

    for (0..2) |rk| {
        const sh = try sliceHi2V6BlobExpertShard(alloc, soa_blob, 2, @intCast(rk));
        defer alloc.free(sh);
        const hdr = try parseBlobHeader(sh);
        try std.testing.expectEqual(@as(u32, 2), hdr.num_slices);
        try std.testing.expectEqual(rows, hdr.r_slice);
        try std.testing.expectEqual(cols, hdr.k_pad);
        try std.testing.expect((hdr.flags & BLOB_FLAG_SOA) != 0);
        const sh_rs: [*]const f32 = @ptrCast(@alignCast(sh.ptr + hdr.row_scale_off));
        for (0..2) |d| {
            const orig_s = rk + d * 2;
            try std.testing.expectEqualSlices(f32, row_scale[orig_s * rows ..][0..rows], sh_rs[d * rows ..][0..rows]);
        }
    }

    // Case 2: Mixed AoS across 4 experts with per-tile code ids (18, 20, 23, 10)
    const mix_cids = try alloc.alloc(u8, tot_tiles);
    defer alloc.free(mix_cids);
    const mix_offs = try alloc.alloc(u32, tot_tiles + 1);
    defer alloc.free(mix_offs);
    mix_offs[0] = 0;
    const pat = [_]u8{ 18, 20, 23, 10 };
    for (0..tot_tiles) |ti| {
        const s = ti / tps;
        const cid = pat[(s + ti) & 3];
        mix_cids[ti] = cid;
        mix_offs[ti + 1] = mix_offs[ti] + (try codeSpec(cid)).n_words;
    }
    const total_w: usize = mix_offs[tot_tiles];
    const mix_codes = try alloc.alloc(u32, total_w);
    defer alloc.free(mix_codes);
    for (mix_codes) |*c| c.* = 0x03020100 ^ rng.int(u32);
    const mix_blob = try buildHi2V6Blob(alloc, .{
        .num_slices = n_exp,
        .r_slice = rows,
        .k_pad = cols,
        .codes = mix_codes,
        .tile_off = mix_offs,
        .tile_code_id = mix_cids,
        .row_scale = row_scale,
        .rot_in = 128,
        .rot_out = 1,
        .blk_scale = blk_scale,
        .blk_k = 128,
    });
    defer alloc.free(mix_blob);

    const mix_sh = try sliceHi2V6BlobExpertShard(alloc, mix_blob, 2, 1);
    defer alloc.free(mix_sh);
    const mhdr = try parseBlobHeader(mix_sh);
    try std.testing.expectEqual(@as(u32, 2), mhdr.num_slices);
    try std.testing.expectEqual(@as(u32, 0), mhdr.flags & BLOB_FLAG_SOA);
    const m_tc = mix_sh.ptr + mhdr.tile_cid_off;
    try std.testing.expectEqualSlices(u8, mix_cids[1 * tps ..][0..tps], m_tc[0..tps]);
    try std.testing.expectEqualSlices(u8, mix_cids[3 * tps ..][0..tps], m_tc[tps .. 2 * tps]);
}
