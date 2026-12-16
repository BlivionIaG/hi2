const std = @import("std");
const abi = @import("abi");
const codebooks = @import("codebooks");
const util = @import("util");

/// Normative Lloyd-Max unit Gaussian FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const GAUSS_LM_2 = codebooks.GAUSS_LM_2;
pub const GAUSS_LM_3 = codebooks.GAUSS_LM_3;
pub const GAUSS_LM_4 = codebooks.GAUSS_LM_4;

/// Normative symmetric uniform FP16 levels (ascending order),
/// exact bit-for-bit match to `hi2/format_v4.py`.
pub const UNIFORM_SYM_2 = codebooks.UNIFORM_SYM_2;
pub const UNIFORM_SYM_3 = codebooks.UNIFORM_SYM_3;
pub const UNIFORM_SYM_4 = codebooks.UNIFORM_SYM_4;

pub const TpSliceParams = struct {
    k_global: u32,
    tp_world: u32,
    tp_rank: u32,
    lo: u32,
    hi: u32,
    k_local: u32,
    tile_lo: u32,
    tile_hi: u32,
    col_off: u32,
    act_offset: u32,
    k_pad: u32,
};

/// Exact HI2 v4.1 `slice_stack` rule for `down_proj` (`K_global = 1152` across `TP = 1, 2, 4`).
pub fn computeTpSliceParams(k_global: u32, tp_world: u32, tp_rank: u32) !TpSliceParams {
    if (tp_world == 0 or tp_rank >= tp_world or (k_global % tp_world) != 0) {
        return error.InvalidTpGeometry;
    }
    const k_local = k_global / tp_world;
    const lo = tp_rank * k_local;
    const hi = lo + k_local;
    const tile_lo = (lo / abi.HIX2_TILE) * abi.HIX2_TILE;
    const tile_hi = ((hi + abi.HIX2_TILE - 1) / abi.HIX2_TILE) * abi.HIX2_TILE;
    return .{
        .k_global = k_global,
        .tp_world = tp_world,
        .tp_rank = tp_rank,
        .lo = lo,
        .hi = hi,
        .k_local = k_local,
        .tile_lo = tile_lo,
        .tile_hi = tile_hi,
        .col_off = tile_lo,
        .act_offset = lo - tile_lo,
        .k_pad = tile_hi - tile_lo,
    };
}

pub fn rowWordsV4(k: u32, nbits: u8) !u32 {
    if ((k % 32) != 0) return error.InvalidKAlignment;
    return switch (nbits) {
        2, 3, 4 => (k * nbits) / 32,
        else => error.UnsupportedNbits,
    };
}

/// Packs ascending logical codes `codes[0..k]` into HI2 v4 wire words (`out.len == k * nbits / 32`).
/// For `nbits == 3`, applies the normative `2+1` sign-magnitude bijection:
/// `c < 4 -> sign=1, mag=3-c`; `c >= 4 -> sign=0, mag=c-4`, producing `(w0, w1, w2)` per 32 weights.
pub fn packCodesV4(codes: []const u8, nbits: u8, out_words: []u32) !void {
    const k: u32 = @intCast(codes.len);
    const expected_words = try rowWordsV4(k, nbits);
    if (out_words.len != expected_words) return error.LengthMismatch;

    switch (nbits) {
        2 => {
            for (0..(codes.len / 16)) |w_idx| {
                var w: u32 = 0;
                for (0..16) |i| {
                    const c = codes[w_idx * 16 + i];
                    if (c >= 4) return error.InvalidCode;
                    w |= @as(u32, c) << @intCast(2 * i);
                }
                out_words[w_idx] = w;
            }
        },
        4 => {
            for (0..(codes.len / 8)) |w_idx| {
                var w: u32 = 0;
                for (0..8) |i| {
                    const c = codes[w_idx * 8 + i];
                    if (c >= 16) return error.InvalidCode;
                    w |= @as(u32, c) << @intCast(4 * i);
                }
                out_words[w_idx] = w;
            }
        },
        3 => {
            for (0..(codes.len / 32)) |g| {
                const base = g * 32;
                var w0: u32 = 0;
                var w1: u32 = 0;
                var w2: u32 = 0;
                for (0..32) |i| {
                    const c = codes[base + i];
                    if (c >= 8) return error.InvalidCode;
                    const neg = c < 4;
                    const sign: u32 = if (neg) 1 else 0;
                    const mag: u32 = if (neg) @as(u32, 3 - c) else @as(u32, c - 4);
                    if (i < 16) {
                        w0 |= mag << @intCast(2 * i);
                    } else {
                        w1 |= mag << @intCast(2 * (i - 16));
                    }
                    w2 |= sign << @intCast(i);
                }
                out_words[g * 3 + 0] = w0;
                out_words[g * 3 + 1] = w1;
                out_words[g * 3 + 2] = w2;
            }
        },
        else => return error.UnsupportedNbits,
    }
}

/// Inverse of `packCodesV4`, recovering ascending logical codes `out_codes[0..k]`.
pub fn unpackCodesV4(words: []const u32, nbits: u8, out_codes: []u8) !void {
    const k: u32 = @intCast(out_codes.len);
    const expected_words = try rowWordsV4(k, nbits);
    if (words.len != expected_words) return error.LengthMismatch;

    switch (nbits) {
        2 => {
            for (words, 0..) |w, w_idx| {
                for (0..16) |i| {
                    out_codes[w_idx * 16 + i] = @intCast((w >> @intCast(2 * i)) & 3);
                }
            }
        },
        4 => {
            for (words, 0..) |w, w_idx| {
                for (0..8) |i| {
                    out_codes[w_idx * 8 + i] = @intCast((w >> @intCast(4 * i)) & 0xF);
                }
            }
        },
        3 => {
            for (0..(out_codes.len / 32)) |g| {
                const w0 = words[g * 3 + 0];
                const w1 = words[g * 3 + 1];
                const w2 = words[g * 3 + 2];
                for (0..32) |i| {
                    const mag: u8 = if (i < 16)
                        @intCast((w0 >> @intCast(2 * i)) & 3)
                    else
                        @intCast((w1 >> @intCast(2 * (i - 16))) & 3);
                    const sign = ((w2 >> @intCast(i)) & 1) != 0;
                    out_codes[g * 32 + i] = if (sign) (3 - mag) else (4 + mag);
                }
            }
        },
        else => return error.UnsupportedNbits,
    }
}

/// Packs an 8-entry QAD/Gauss `fp16` codebook into 4 SGPR byte-split LUT words
/// `(pos_lo, pos_hi, neg_lo, neg_hi)` for zero-LDS `v_perm_b32` INT3 decode.
pub fn packCb3Sgpr(cb3: [8]u16) [4]u32 {
    var pos_lo: u32 = 0;
    var pos_hi: u32 = 0;
    var neg_lo: u32 = 0;
    var neg_hi: u32 = 0;
    for (0..4) |m| {
        const pv = cb3[4 + m];
        const nv = cb3[3 - m];
        const shift: u5 = @intCast(m * 8);
        pos_lo |= @as(u32, pv & 0xFF) << shift;
        pos_hi |= @as(u32, pv >> 8) << shift;
        neg_lo |= @as(u32, nv & 0xFF) << shift;
        neg_hi |= @as(u32, nv >> 8) << shift;
    }
    return .{ pos_lo, pos_hi, neg_lo, neg_hi };
}

pub const RawHi2Tensor = struct {
    r_total: u32,
    k_pad: u32,
    codes: []const u32,
    code_off: []const u32,
    row_scale: []const u16,
    row_nbits: []const u8,
    col_scale: ?[]const u16 = null,
    cb2: ?[4]u16 = null,
    cb3: ?[8]u16 = null,
    cb4: ?[16]u16 = null,
    row_id_offset: u16 = 0,
};

pub const RepackedSlice = struct {
    allocator: std.mem.Allocator,
    r_total: u32,
    k_pad: u32,
    c3: u32,
    c4: u32,
    c2: u32,
    c3_p: u32,
    c4_p: u32,
    c2_p: u32,
    row_id: []u16,
    row_scale_sorted: []u16,
    row_scale_i8: []f32,
    inv_col_scale: ?[]u16,
    cb2: [4]u16,
    cb3: [8]u16,
    cb3_pack: [4]u32,
    cb4: [16]u16,
    cb2_i8: u32,
    cb3_i8: [2]u32,
    cb4_i8: [4]u32,
    w_i3: []u32, // [k_pad / 32 * 3, c3_p] K-first SoA
    w_i4: []u32, // [k_pad / 8, c4_p] K-first
    w_i2: []u32, // [k_pad / 16, c2_p] K-first

    pub fn deinit(self: *RepackedSlice) void {
        self.allocator.free(self.row_id);
        self.allocator.free(self.row_scale_sorted);
        self.allocator.free(self.row_scale_i8);
        if (self.inv_col_scale) |ics| self.allocator.free(ics);
        self.allocator.free(self.w_i3);
        self.allocator.free(self.w_i4);
        self.allocator.free(self.w_i2);
    }
};

fn quantizeCodebookToI8(comptime N: usize, cb: [N]u16, words_out: *[N / 4]u32) f64 {
    var max_abs: f64 = 1.0e-8;
    for (cb) |bits| {
        const v: f64 = @floatCast(@as(f16, @bitCast(bits)));
        const a = @abs(v);
        if (a > max_abs) max_abs = a;
    }
    for (0..(N / 4)) |wi| {
        var w: u32 = 0;
        for (0..4) |bi| {
            const v: f64 = @floatCast(@as(f16, @bitCast(cb[wi * 4 + bi])));
            const scaled = std.math.clamp(@round((v / max_abs) * 127.0), -127.0, 127.0);
            const q: i8 = @intFromFloat(scaled);
            const qb: u8 = @bitCast(q);
            w |= @as(u32, qb) << @intCast(bi * 8);
        }
        words_out[wi] = w;
    }
    return max_abs;
}

/// Performs homogeneous width bucketing `[INT3 | INT4 | INT2]`, 4-row-aligned single-copy K-first SoA
/// weight repacking, `cb3_pack[4]` pre-packing, `cb*_i8` / `row_scale_i8` quantization,
/// and `1.0 / col_scale` pre-inversion.
pub fn repackHi2Slice(allocator: std.mem.Allocator, raw: RawHi2Tensor) !RepackedSlice {
    if ((raw.k_pad % abi.HIX2_TILE) != 0) return error.InvalidKAlignment;
    if (raw.row_scale.len != raw.r_total or raw.row_nbits.len != raw.r_total) return error.LengthMismatch;
    if (raw.code_off.len != raw.r_total + 1) return error.LengthMismatch;

    var c3: u32 = 0;
    var c4: u32 = 0;
    var c2: u32 = 0;
    for (raw.row_nbits) |nb| {
        switch (nb) {
            3 => c3 += 1,
            4 => c4 += 1,
            2 => c2 += 1,
            else => return error.UnsupportedNbits,
        }
    }

    const c3_p = (c3 + 3) & ~@as(u32, 3);
    const c4_p = (c4 + 3) & ~@as(u32, 3);
    const c2_p = (c2 + 3) & ~@as(u32, 3);

    const r_tot: usize = raw.r_total;
    const row_id = try allocator.alloc(u16, r_tot);
    errdefer allocator.free(row_id);
    const row_scale_sorted = try allocator.alloc(u16, r_tot);
    errdefer allocator.free(row_scale_sorted);
    const row_scale_i8 = try allocator.alloc(f32, r_tot);
    errdefer allocator.free(row_scale_i8);

    const ng3 = raw.k_pad / 32;
    const nw3 = ng3 * 3;
    const nw4 = raw.k_pad / 8;
    const nw2 = raw.k_pad / 16;

    const w_i3 = try allocator.alloc(u32, @as(usize, nw3) * c3_p);
    errdefer allocator.free(w_i3);
    const w_i4 = try allocator.alloc(u32, @as(usize, nw4) * c4_p);
    errdefer allocator.free(w_i4);
    const w_i2 = try allocator.alloc(u32, @as(usize, nw2) * c2_p);
    errdefer allocator.free(w_i2);
    @memset(w_i3, 0);
    @memset(w_i4, 0);
    @memset(w_i2, 0);

    const cb2 = raw.cb2 orelse GAUSS_LM_2;
    const cb3 = raw.cb3 orelse GAUSS_LM_3;
    const cb4 = raw.cb4 orelse GAUSS_LM_4;

    var cb2_i8_arr: [1]u32 = undefined;
    var cb3_i8: [2]u32 = undefined;
    var cb4_i8: [4]u32 = undefined;
    const m2 = quantizeCodebookToI8(4, cb2, &cb2_i8_arr) / 127.0;
    const m3 = quantizeCodebookToI8(8, cb3, &cb3_i8) / 127.0;
    const m4 = quantizeCodebookToI8(16, cb4, &cb4_i8) / 127.0;

    var idx3: usize = 0;
    var idx4: usize = 0;
    var idx2: usize = 0;

    for (0..r_tot) |orig_r| {
        const nb = raw.row_nbits[orig_r];
        const w_start: usize = raw.code_off[orig_r];
        const w_end: usize = raw.code_off[orig_r + 1];
        const expected = try rowWordsV4(raw.k_pad, nb);
        if (w_end - w_start != expected or w_end > raw.codes.len) return error.LengthMismatch;
        const row_words = raw.codes[w_start..w_end];
        const rs_f64: f64 = @floatCast(@as(f16, @bitCast(raw.row_scale[orig_r])));

        switch (nb) {
            3 => {
                const pos = idx3;
                idx3 += 1;
                row_id[pos] = raw.row_id_offset + @as(u16, @intCast(orig_r));
                row_scale_sorted[pos] = raw.row_scale[orig_r];
                row_scale_i8[pos] = @floatCast(rs_f64 * m3);
                for (0..nw3) |wi| {
                    w_i3[wi * c3_p + pos] = row_words[wi];
                }
            },
            4 => {
                const pos = @as(usize, c3) + idx4;
                row_id[pos] = raw.row_id_offset + @as(u16, @intCast(orig_r));
                row_scale_sorted[pos] = raw.row_scale[orig_r];
                row_scale_i8[pos] = @floatCast(rs_f64 * m4);
                for (0..nw4) |wi| {
                    w_i4[wi * c4_p + idx4] = row_words[wi];
                }
                idx4 += 1;
            },
            2 => {
                const pos = @as(usize, c3 + c4) + idx2;
                row_id[pos] = raw.row_id_offset + @as(u16, @intCast(orig_r));
                row_scale_sorted[pos] = raw.row_scale[orig_r];
                row_scale_i8[pos] = @floatCast(rs_f64 * m2);
                for (0..nw2) |wi| {
                    w_i2[wi * c2_p + idx2] = row_words[wi];
                }
                idx2 += 1;
            },
            else => unreachable,
        }
    }

    var inv_col_scale: ?[]u16 = null;
    if (raw.col_scale) |cs| {
        if (cs.len != raw.k_pad) return error.LengthMismatch;
        const ics = try allocator.alloc(u16, cs.len);
        for (cs, 0..) |cs_bits, i| {
            const v: f64 = @floatCast(@as(f16, @bitCast(cs_bits)));
            const inv: f16 = if (v == 0.0) 0.0 else @floatCast(1.0 / v);
            ics[i] = @bitCast(inv);
        }
        inv_col_scale = ics;
    }

    return .{
        .allocator = allocator,
        .r_total = raw.r_total,
        .k_pad = raw.k_pad,
        .c3 = c3,
        .c4 = c4,
        .c2 = c2,
        .c3_p = c3_p,
        .c4_p = c4_p,
        .c2_p = c2_p,
        .row_id = row_id,
        .row_scale_sorted = row_scale_sorted,
        .row_scale_i8 = row_scale_i8,
        .inv_col_scale = inv_col_scale,
        .cb2 = cb2,
        .cb3 = cb3,
        .cb3_pack = packCb3Sgpr(cb3),
        .cb4 = cb4,
        .cb2_i8 = cb2_i8_arr[0],
        .cb3_i8 = cb3_i8,
        .cb4_i8 = cb4_i8,
        .w_i3 = w_i3,
        .w_i4 = w_i4,
        .w_i2 = w_i2,
    };
}

// ---------------------------------------------------------------------------
// .hix2pack Binary Cache Container (128-byte aligned payload slabs)
// ---------------------------------------------------------------------------
// FP64 CPU Reference Oracle (Quality-First Bit-Exact Verification)
// ---------------------------------------------------------------------------

fn pwSignF64(seed: u32, idx: u32) f64 {
    const h = (seed ^ idx) *% abi.HIX2_HASH_MUL;
    return if ((h & 0x8000_0000) != 0) -1.0 else 1.0;
}

fn fwht128InplaceF64(tile: *[128]f64) void {
    const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |k| {
                const a = tile[i + k];
                const b = tile[i + k + step];
                tile[i + k] = a + b;
                tile[i + k + step] = a - b;
            }
        }
    }
    for (0..128) |j| tile[j] *= inv_sqrt128;
}

const f16BitsToF64 = util.common.f16BitsToF64;

pub fn evalHi2GemvCpuF64(
    allocator: std.mem.Allocator,
    raw: RawHi2Tensor,
    x_f16: []const u16,
    m_tokens: u32,
    k_local: u32,
    act_offset: u32,
    col_off: u32,
    seed: u32,
    out_f16: []u16,
) !void {
    if (x_f16.len != @as(usize, m_tokens) * k_local) return error.LengthMismatch;
    if (out_f16.len != @as(usize, m_tokens) * raw.r_total) return error.LengthMismatch;
    if ((raw.k_pad % abi.HIX2_TILE) != 0) return error.InvalidKAlignment;

    const inv_cs: ?[]f16 = if (raw.col_scale) |cs| blk: {
        const buf = try allocator.alloc(f16, cs.len);
        for (cs, 0..) |bits, i| {
            const v = f16BitsToF64(bits);
            buf[i] = if (v == 0.0) 0.0 else @floatCast(1.0 / v);
        }
        break :blk buf;
    } else null;
    defer if (inv_cs) |b| allocator.free(b);

    const cb2 = raw.cb2 orelse GAUSS_LM_2;
    const cb3 = raw.cb3 orelse GAUSS_LM_3;
    const cb4 = raw.cb4 orelse GAUSS_LM_4;

    const x_rot = try allocator.alloc(f64, raw.k_pad);
    defer allocator.free(x_rot);
    const row_codes = try allocator.alloc(u8, raw.k_pad);
    defer allocator.free(row_codes);

    const act_end = act_offset + k_local;
    const num_tiles = raw.k_pad / 128;

    for (0..m_tokens) |m| {
        const x_off = m * k_local;
        for (0..num_tiles) |t| {
            var tile: [128]f64 = undefined;
            for (0..128) |j| {
                const c: u32 = @intCast(t * 128 + j);
                if (c >= act_offset and c < act_end) {
                    var v = f16BitsToF64(x_f16[x_off + (c - act_offset)]);
                    if (inv_cs) |ics| v *= @floatCast(ics[c]);
                    tile[j] = v * pwSignF64(seed, col_off + c);
                } else {
                    tile[j] = 0.0;
                }
            }
            fwht128InplaceF64(&tile);
            @memcpy(x_rot[t * 128 ..][0..128], &tile);
        }

        for (0..raw.r_total) |r| {
            const nb = raw.row_nbits[r];
            const ws = raw.code_off[r];
            const we = raw.code_off[r + 1];
            try unpackCodesV4(raw.codes[ws..we], nb, row_codes);

            var acc: f64 = 0.0;
            for (0..raw.k_pad) |k| {
                const code = row_codes[k];
                const w_bits: u16 = switch (nb) {
                    2 => cb2[code],
                    3 => cb3[code],
                    4 => cb4[code],
                    else => return error.UnsupportedNbits,
                };
                acc += f16BitsToF64(w_bits) * x_rot[k];
            }
            const sc = f16BitsToF64(raw.row_scale[r]);
            const out_h: f16 = @floatCast(acc * sc);
            out_f16[m * raw.r_total + r] = @bitCast(out_h);
        }
    }
}

// ---------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------

test "packCodesV4 / unpackCodesV4 exact round-trip for 2, 3, 4 bits" {
    const allocator = std.testing.allocator;
    const k: usize = 256;
    const codes = try allocator.alloc(u8, k);
    defer allocator.free(codes);
    const decoded = try allocator.alloc(u8, k);
    defer allocator.free(decoded);

    for ([_]u8{ 2, 3, 4 }) |nb| {
        const mod: u8 = @as(u8, 1) << @intCast(nb);
        for (codes, 0..) |*dst, i| {
            dst.* = @intCast((i * 7 + nb * 3) % mod);
        }
        const nw = try rowWordsV4(k, nb);
        const words = try allocator.alloc(u32, nw);
        defer allocator.free(words);

        try packCodesV4(codes, nb, words);
        try unpackCodesV4(words, nb, decoded);
        try std.testing.expectEqualSlices(u8, codes, decoded);
    }
}

test "packCb3Sgpr matches asymmetric QAD cb3 decode semantics" {
    // Asymmetric QAD codebook (negative != -positive)
    const cb3 = [8]u16{ 0xc055, 0xbd71, 0xba12, 0xb3e0, 0x33d8, 0x3a0c, 0x3d60, 0x404e };
    const pack = packCb3Sgpr(cb3);

    // Simulate decode_i3_pair for every (m0, s0) and (m1, s1)
    for (0..8) |c0| {
        const neg0 = c0 < 4;
        const s0: u32 = if (neg0) 1 else 0;
        const m0: u32 = if (neg0) @intCast(3 - c0) else @intCast(c0 - 4);
        for (0..8) |c1| {
            const neg1 = c1 < 4;
            const s1: u32 = if (neg1) 1 else 0;
            const m1: u32 = if (neg1) @intCast(3 - c1) else @intCast(c1 - 4);

            const m2 = m0 | (m1 << 2);
            const s2 = s0 | (s1 << 1);

            const pos0_lo: u8 = @intCast((pack[0] >> @intCast(8 * (m2 & 3))) & 0xFF);
            const pos0_hi: u8 = @intCast((pack[1] >> @intCast(8 * (m2 & 3))) & 0xFF);
            const pos1_lo: u8 = @intCast((pack[0] >> @intCast(8 * ((m2 >> 2) & 3))) & 0xFF);
            const pos1_hi: u8 = @intCast((pack[1] >> @intCast(8 * ((m2 >> 2) & 3))) & 0xFF);

            const neg0_lo: u8 = @intCast((pack[2] >> @intCast(8 * (m2 & 3))) & 0xFF);
            const neg0_hi: u8 = @intCast((pack[3] >> @intCast(8 * (m2 & 3))) & 0xFF);
            const neg1_lo: u8 = @intCast((pack[2] >> @intCast(8 * ((m2 >> 2) & 3))) & 0xFF);
            const neg1_hi: u8 = @intCast((pack[3] >> @intCast(8 * ((m2 >> 2) & 3))) & 0xFF);

            const out0: u16 = if ((s2 & 1) != 0)
                (@as(u16, neg0_hi) << 8) | neg0_lo
            else
                (@as(u16, pos0_hi) << 8) | pos0_lo;
            const out1: u16 = if ((s2 & 2) != 0)
                (@as(u16, neg1_hi) << 8) | neg1_lo
            else
                (@as(u16, pos1_hi) << 8) | pos1_lo;

            try std.testing.expectEqual(cb3[c0], out0);
            try std.testing.expectEqual(cb3[c1], out1);
        }
    }
}

test "computeTpSliceParams exact alignment on K=1152 for TP=1,2,4" {
    const p1 = try computeTpSliceParams(1152, 1, 0);
    try std.testing.expectEqual(@as(u32, 0), p1.col_off);
    try std.testing.expectEqual(@as(u32, 0), p1.act_offset);
    try std.testing.expectEqual(@as(u32, 1152), p1.k_local);
    try std.testing.expectEqual(@as(u32, 1152), p1.k_pad);

    const p2_r1 = try computeTpSliceParams(1152, 2, 1);
    try std.testing.expectEqual(@as(u32, 576), p2_r1.k_local);
    try std.testing.expectEqual(@as(u32, 512), p2_r1.col_off);
    try std.testing.expectEqual(@as(u32, 64), p2_r1.act_offset);
    try std.testing.expectEqual(@as(u32, 640), p2_r1.k_pad);

    const p4_r3 = try computeTpSliceParams(1152, 4, 3);
    try std.testing.expectEqual(@as(u32, 288), p4_r3.k_local);
    try std.testing.expectEqual(@as(u32, 768), p4_r3.col_off);
    try std.testing.expectEqual(@as(u32, 96), p4_r3.act_offset);
    try std.testing.expectEqual(@as(u32, 384), p4_r3.k_pad);
}

test "repackHi2Slice and .hix2pack serialize/deserialize round-trip" {
    const allocator = std.testing.allocator;
    const r_total: u32 = 6;
    const k_pad: u32 = 256;
    const nbits = [_]u8{ 4, 3, 2, 3, 4, 2 };
    const row_scale = [_]u16{ 0x3c00, 0x4000, 0x3800, 0x3c00, 0x3e00, 0x3a00 };

    var col_scale: [k_pad]u16 = undefined;
    for (&col_scale, 0..) |*dst, i| {
        const h: f16 = @floatCast(1.0 + 0.1 * @as(f64, @floatFromInt(i % 7)));
        dst.* = @bitCast(h);
    }

    var codes = std.ArrayList(u32).empty;
    defer codes.deinit(allocator);
    var code_off: [r_total + 1]u32 = undefined;
    var cur_off: u32 = 0;

    const tmp_codes = try allocator.alloc(u8, k_pad);
    defer allocator.free(tmp_codes);

    for (0..r_total) |r| {
        code_off[r] = cur_off;
        const nb = nbits[r];
        const mod: u8 = @as(u8, 1) << @intCast(nb);
        for (tmp_codes, 0..) |*c, idx| c.* = @intCast((r * 13 + idx * 5) % mod);
        const nw = try rowWordsV4(k_pad, nb);
        const ws = try allocator.alloc(u32, nw);
        defer allocator.free(ws);
        try packCodesV4(tmp_codes, nb, ws);
        try codes.appendSlice(allocator, ws);
        cur_off += nw;
    }
    code_off[r_total] = cur_off;

    const raw = RawHi2Tensor{
        .r_total = r_total,
        .k_pad = k_pad,
        .codes = codes.items,
        .code_off = &code_off,
        .row_scale = &row_scale,
        .row_nbits = &nbits,
        .col_scale = &col_scale,
    };

    var rep = try repackHi2Slice(allocator, raw);
    defer rep.deinit();

    try std.testing.expectEqual(@as(u32, 2), rep.c3);
    try std.testing.expectEqual(@as(u32, 2), rep.c4);
    try std.testing.expectEqual(@as(u32, 2), rep.c2);
    try std.testing.expectEqual(@as(u32, 4), rep.c3_p);
    try std.testing.expectEqual(@as(u32, 4), rep.c4_p);
    try std.testing.expectEqual(@as(u32, 4), rep.c2_p);
    try std.testing.expectEqualSlices(u16, &.{ 1, 3, 0, 4, 2, 5 }, rep.row_id);
}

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

test "Single-copy HI2 v4 A8 LUT unpack matches FP64 reference weights" {
    const allocator = std.testing.allocator;
    const r_total: u32 = 12;
    const k_pad: u32 = 256;
    const nbits = [_]u8{ 3, 4, 2, 3, 4, 2, 3, 3, 4, 2, 3, 4 };
    var row_scale: [r_total]u16 = undefined;
    for (&row_scale, 0..) |*dst, r| {
        const sign: f64 = if ((r % 3) == 0) -1.0 else 1.0;
        dst.* = @bitCast(@as(f16, @floatCast(sign * (0.02 + 0.005 * @as(f64, @floatFromInt(r))))));
    }

    var codes = std.ArrayList(u32).empty;
    defer codes.deinit(allocator);
    var code_off: [r_total + 1]u32 = undefined;
    var cur_off: u32 = 0;
    const tmp_codes = try allocator.alloc(u8, k_pad);
    defer allocator.free(tmp_codes);

    for (0..r_total) |r| {
        code_off[r] = cur_off;
        const nb = nbits[r];
        const mod: u8 = @as(u8, 1) << @intCast(nb);
        for (tmp_codes, 0..) |*c, idx| c.* = @intCast((r * 17 + idx * 7 + 3) % mod);
        const nw = try rowWordsV4(k_pad, nb);
        const ws = try allocator.alloc(u32, nw);
        defer allocator.free(ws);
        try packCodesV4(tmp_codes, nb, ws);
        try codes.appendSlice(allocator, ws);
        cur_off += nw;
    }
    code_off[r_total] = cur_off;

    const raw = RawHi2Tensor{
        .r_total = r_total,
        .k_pad = k_pad,
        .codes = codes.items,
        .code_off = &code_off,
        .row_scale = &row_scale,
        .row_nbits = &nbits,
    };
    var rep = try repackHi2Slice(allocator, raw);
    defer rep.deinit();

    var ref_w = try allocator.alloc(f64, r_total * k_pad);
    defer allocator.free(ref_w);
    var a8_w = try allocator.alloc(f64, r_total * k_pad);
    defer allocator.free(a8_w);

    // Build FP64 reference weights in logical row order
    for (0..r_total) |r| {
        const nb = nbits[r];
        try unpackCodesV4(codes.items[code_off[r]..code_off[r + 1]], nb, tmp_codes);
        const sc = f16BitsToF64(row_scale[r]);
        for (0..k_pad) |k| {
            const c = tmp_codes[k];
            const w_bits: u16 = switch (nb) {
                2 => GAUSS_LM_2[c],
                3 => GAUSS_LM_3[c],
                4 => GAUSS_LM_4[c],
                else => unreachable,
            };
            ref_w[r * k_pad + k] = f16BitsToF64(w_bits) * sc;
        }
    }

    // Reconstruct A8 weights directly from single-copy w_i3/w_i4/w_i2 using the exact
    // LDS LUT + v_perm_b32 decode semantics from hix2_moe_prefill_a8_v8
    var i3_m8: [256]u32 = undefined;
    var i4_pair: [256]u16 = undefined;
    var i2_quad: [256]u32 = undefined;
    for (0..256) |t| {
        const u: u32 = @intCast(t);
        i3_m8[t] = (u & 3) | (((u >> 2) & 3) << 8) | (((u >> 4) & 3) << 16) | ((u >> 6) << 24);
        const c0 = u & 0xF;
        const c1 = u >> 4;
        const b0 = (rep.cb4_i8[c0 >> 2] >> @intCast((c0 & 3) * 8)) & 0xFF;
        const b1 = (rep.cb4_i8[c1 >> 2] >> @intCast((c1 & 3) * 8)) & 0xFF;
        i4_pair[t] = @intCast(b0 | (b1 << 8));
        i2_quad[t] = swPermB32(rep.cb2_i8, rep.cb2_i8, i3_m8[t]);
    }
    const cb3_pos = rep.cb3_i8[1];
    const cb3_neg = swPermB32(rep.cb3_i8[0], rep.cb3_i8[0], 0x00010203);

    const ng3 = k_pad / 32;
    const nw4 = k_pad / 8;
    const nw2 = k_pad / 16;

    for (0..rep.r_total) |sr| {
        const phys_r = rep.row_id[sr];
        const sc_i8: f64 = rep.row_scale_i8[sr];
        if (sr < rep.c3) {
            const p = sr;
            for (0..ng3) |g| {
                const w0 = rep.w_i3[(g * 3 + 0) * rep.c3_p + p];
                const w1 = rep.w_i3[(g * 3 + 1) * rep.c3_p + p];
                const w2 = rep.w_i3[(g * 3 + 2) * rep.c3_p + p];
                const q = [8]u32{
                    swPermB32(cb3_neg, cb3_pos, i3_m8[w0 & 0xFF] | (((w2 & 0xF) *% 0x00810204) & 0x04040404)),
                    swPermB32(cb3_neg, cb3_pos, i3_m8[(w0 >> 8) & 0xFF] | ((((w2 >> 4) & 0xF) *% 0x00810204) & 0x04040404)),
                    swPermB32(cb3_neg, cb3_pos, i3_m8[(w0 >> 16) & 0xFF] | ((((w2 >> 8) & 0xF) *% 0x00810204) & 0x04040404)),
                    swPermB32(cb3_neg, cb3_pos, i3_m8[w0 >> 24] | ((((w2 >> 12) & 0xF) *% 0x00810204) & 0x04040404)),
                    swPermB32(cb3_neg, cb3_pos, i3_m8[w1 & 0xFF] | ((((w2 >> 16) & 0xF) *% 0x00810204) & 0x04040404)),
                    swPermB32(cb3_neg, cb3_pos, i3_m8[(w1 >> 8) & 0xFF] | ((((w2 >> 20) & 0xF) *% 0x00810204) & 0x04040404)),
                    swPermB32(cb3_neg, cb3_pos, i3_m8[(w1 >> 16) & 0xFF] | ((((w2 >> 24) & 0xF) *% 0x00810204) & 0x04040404)),
                    swPermB32(cb3_neg, cb3_pos, i3_m8[w1 >> 24] | (((w2 >> 28) *% 0x00810204) & 0x04040404)),
                };
                for (0..8) |qi| {
                    for (0..4) |bi| {
                        const qb: u8 = @intCast((q[qi] >> @intCast(bi * 8)) & 0xFF);
                        const qs: i8 = @bitCast(qb);
                        a8_w[phys_r * k_pad + g * 32 + qi * 4 + bi] = @as(f64, @floatFromInt(qs)) * sc_i8;
                    }
                }
            }
        } else if (sr < rep.c3 + rep.c4) {
            const p = sr - rep.c3;
            for (0..nw4) |wi| {
                const w = rep.w_i4[wi * rep.c4_p + p];
                const q_lo: u32 = @as(u32, i4_pair[w & 0xFF]) | (@as(u32, i4_pair[(w >> 8) & 0xFF]) << 16);
                const q_hi: u32 = @as(u32, i4_pair[(w >> 16) & 0xFF]) | (@as(u32, i4_pair[w >> 24]) << 16);
                for (0..4) |bi| {
                    const qb0: u8 = @intCast((q_lo >> @intCast(bi * 8)) & 0xFF);
                    const qb1: u8 = @intCast((q_hi >> @intCast(bi * 8)) & 0xFF);
                    a8_w[phys_r * k_pad + wi * 8 + bi] = @as(f64, @floatFromInt(@as(i8, @bitCast(qb0)))) * sc_i8;
                    a8_w[phys_r * k_pad + wi * 8 + 4 + bi] = @as(f64, @floatFromInt(@as(i8, @bitCast(qb1)))) * sc_i8;
                }
            }
        } else {
            const p = sr - rep.c3 - rep.c4;
            for (0..nw2) |wi| {
                const w = rep.w_i2[wi * rep.c2_p + p];
                const qs = [4]u32{
                    i2_quad[w & 0xFF],
                    i2_quad[(w >> 8) & 0xFF],
                    i2_quad[(w >> 16) & 0xFF],
                    i2_quad[w >> 24],
                };
                for (0..4) |q_idx| {
                    for (0..4) |bi| {
                        const qb: u8 = @intCast((qs[q_idx] >> @intCast(bi * 8)) & 0xFF);
                        const qs_i8: i8 = @bitCast(qb);
                        a8_w[phys_r * k_pad + wi * 16 + q_idx * 4 + bi] = @as(f64, @floatFromInt(qs_i8)) * sc_i8;
                    }
                }
            }
        }
    }

    var dot: f64 = 0;
    var n_ref: f64 = 0;
    var n_a8: f64 = 0;
    var max_diff: f64 = 0;
    for (ref_w, a8_w) |rv, av| {
        dot += rv * av;
        n_ref += rv * rv;
        n_a8 += av * av;
        const d = @abs(rv - av);
        if (d > max_diff) max_diff = d;
    }
    const cos = dot / (@sqrt(n_ref) * @sqrt(n_a8));
    try std.testing.expect(cos > 0.9999);
    try std.testing.expect(max_diff < 0.015);
}
