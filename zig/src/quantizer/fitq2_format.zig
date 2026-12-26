// SPDX-License-Identifier: Apache-2.0
// Attribution: FITQ 2.0 (Morrowmake/fitq, https://github.com/Morrowmake/fitq)
//! Normative FITQ 2.0 format definitions, bitpacker/unpacker for all 15 trellis
//! codes (`fq0p5..fq6`) + `plain8`, `packedrow`/`int8row`/`exact`/`signs` helpers,
//! Walsh-Hadamard oracle, float-free `weights_sha256`, and 256 B / 16 KiB aligned
//! sharded safetensors + canonical `fitq_manifest.json` writer.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const manifest_filename = "fitq_manifest.json";
pub const index_filename = "model.safetensors.index.json";
pub const tile_order = "input_major";
pub const align_tensor: usize = 256;
pub const align_shard: usize = 16384;
pub const pad_prefix = "__fitq_pad_";
pub const shard_pad_name = "__fitq_shard_pad";
pub const fp32_normal_min: f32 = @bitCast(@as(u32, 0x0080_0000));
pub const fp16_scale_floor: f32 = 6.103515625e-5; // 2^-14, smallest normal fp16
pub const default_a8_block_size: u32 = 128;

/// Frozen FITQ shared odd 32-bit hash multipliers (`K_FITQ10`).
pub const K0: [4]u32 = .{ 0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423 };
pub const K1: [4]u32 = .{ 0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37 };

pub const Fam = enum(u8) {
    v16_lin = 0,
    v16_tern = 1,
    u4_v8 = 2,
    q2_v8 = 3,
    q2 = 4,
    q3 = 5,
    q4 = 6,

    /// Upstream Metal/CUDA `Fitq2CoarseMode` value.
    pub fn modeId(f: Fam) u8 {
        return switch (f) {
            .v16_lin => 19,
            .v16_tern => 17,
            .u4_v8 => 16,
            .q2_v8, .q2 => 1,
            .q3 => 2,
            .q4 => 3,
        };
    }

    pub fn cmax(f: Fam) u8 {
        return switch (f) {
            .v16_lin => 3,
            .v16_tern => 2,
            .u4_v8 => 15,
            .q2_v8, .q2 => 30,
            .q3 => 45,
            .q4 => 60,
        };
    }
};

pub const Code = enum(u8) {
    fq0p5,
    fq0p75,
    fq1,
    fq1p25,
    fq1p5,
    fq1p75,
    fq2,
    fq2p5,
    fq3,
    fq3p5,
    fq4,
    fq4p5,
    fq5,
    fq5p5,
    fq6,

    pub const all = [_]Code{
        .fq0p5, .fq0p75, .fq1, .fq1p25, .fq1p5,
        .fq1p75, .fq2, .fq2p5, .fq3, .fq3p5,
        .fq4, .fq4p5, .fq5, .fq5p5, .fq6,
    };

    pub fn parse(text: []const u8) ?Code {
        if (isV1ForbiddenName(text)) return null;
        return std.meta.stringToEnum(Code, text);
    }

    pub fn name(c: Code) []const u8 {
        return @tagName(c);
    }

    pub fn spec(c: Code) Spec {
        return specs[@intFromEnum(c)];
    }

    /// True iff `q_max > 127`, requiring `^ 0x80` for signed `s8 x s8` kernels.
    pub fn needsXor80(c: Code) bool {
        return c == .fq5 or c == .fq5p5 or c == .fq6;
    }

    pub fn bpw(c: Code) f64 {
        return @as(f64, @floatFromInt(c.spec().quarter_bits)) / 4.0;
    }
};

pub const Spec = struct {
    quarter_bits: u8,
    V: u8,
    L: u8,
    kS_c: u8,
    f_bits: u8,
    fam: Fam,
    sc: u8,
    delta: u8,
    centre256: i32,
    unit_bits: u32,
    W: u8,
    default_keep: u16,
    fast_keep: u16,

    pub fn steps(s: Spec) usize {
        return 256 / @as(usize, s.V);
    }

    pub fn coarseWords(s: Spec) usize {
        return (s.steps() * @as(usize, s.kS_c) + 31) / 32;
    }

    pub fn fineWords(s: Spec) usize {
        return 8 * @as(usize, s.f_bits);
    }

    pub fn effectiveKs(s: Spec) usize {
        return @as(usize, s.kS_c) + @as(usize, s.V) * @as(usize, s.f_bits);
    }

    pub fn maxCoarse(s: Spec) u8 {
        return s.fam.cmax();
    }

    pub fn centre(s: Spec) f64 {
        return @as(f64, @floatFromInt(s.centre256)) / 256.0;
    }

    pub fn centre32(s: Spec) f32 {
        return @floatCast(s.centre());
    }

    pub fn unit32(s: Spec) f32 {
        return @bitCast(s.unit_bits);
    }

    pub fn unit64(s: Spec) f64 {
        return @floatCast(s.unit32());
    }

    pub fn maxQ(s: Spec) u8 {
        const n_f: u16 = if (s.f_bits == 0) 0 else (@as(u16, 1) << @intCast(s.f_bits)) - 1;
        return @intCast(@as(u16, s.sc) * @as(u16, s.maxCoarse()) + @as(u16, s.delta) * n_f);
    }
};

pub const specs = [15]Spec{
    .{ .quarter_bits = 2, .V = 16, .L = 32, .kS_c = 8, .f_bits = 0, .fam = .v16_lin, .sc = 1, .delta = 0, .centre256 = 384, .unit_bits = 0x3F40BFF2, .W = 4, .default_keep = 2048, .fast_keep = 512 },
    .{ .quarter_bits = 3, .V = 16, .L = 32, .kS_c = 12, .f_bits = 0, .fam = .v16_tern, .sc = 1, .delta = 0, .centre256 = 256, .unit_bits = 0x3FA43882, .W = 6, .default_keep = 512, .fast_keep = 256 },
    .{ .quarter_bits = 4, .V = 8, .L = 32, .kS_c = 8, .f_bits = 0, .fam = .u4_v8, .sc = 1, .delta = 0, .centre256 = 1920, .unit_bits = 0x3E56958A, .W = 8, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 5, .V = 8, .L = 32, .kS_c = 10, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E18AD25, .W = 10, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 6, .V = 8, .L = 32, .kS_c = 12, .f_bits = 0, .fam = .q2_v8, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E19EED5, .W = 12, .default_keep = 512, .fast_keep = 256 },
    .{ .quarter_bits = 7, .V = 4, .L = 32, .kS_c = 7, .f_bits = 0, .fam = .q2, .sc = 1, .delta = 0, .centre256 = 3840, .unit_bits = 0x3E24ED9B, .W = 14, .default_keep = 2048, .fast_keep = 1024 },
    .{ .quarter_bits = 8, .V = 4, .L = 32, .kS_c = 8, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E004030, .W = 16, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 10, .V = 4, .L = 32, .kS_c = 10, .f_bits = 0, .fam = .q3, .sc = 1, .delta = 0, .centre256 = 5760, .unit_bits = 0x3E05617A, .W = 20, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 12, .V = 4, .L = 32, .kS_c = 8, .f_bits = 1, .fam = .q2, .sc = 1, .delta = 8, .centre256 = 4864, .unit_bits = 0x3E18A01C, .W = 24, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 14, .V = 4, .L = 24, .kS_c = 6, .f_bits = 2, .fam = .q2, .sc = 1, .delta = 4, .centre256 = 5376, .unit_bits = 0x3E14F4B8, .W = 28, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 16, .V = 4, .L = 32, .kS_c = 8, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DF62ACF, .W = 32, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 18, .V = 4, .L = 32, .kS_c = 10, .f_bits = 2, .fam = .q3, .sc = 1, .delta = 4, .centre256 = 7296, .unit_bits = 0x3DFCE181, .W = 36, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 20, .V = 4, .L = 32, .kS_c = 8, .f_bits = 3, .fam = .q3, .sc = 4, .delta = 7, .centre256 = 29312, .unit_bits = 0x3D073D59, .W = 40, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 22, .V = 4, .L = 24, .kS_c = 6, .f_bits = 4, .fam = .q3, .sc = 3, .delta = 4, .centre256 = 24960, .unit_bits = 0x3D1DDC2B, .W = 44, .default_keep = 1024, .fast_keep = 512 },
    .{ .quarter_bits = 24, .V = 4, .L = 32, .kS_c = 8, .f_bits = 4, .fam = .q4, .sc = 3, .delta = 4, .centre256 = 30720, .unit_bits = 0x3D116618, .W = 48, .default_keep = 1024, .fast_keep = 512 },
};

pub fn isV1ForbiddenName(text: []const u8) bool {
    const forbidden = [_][]const u8{ "t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6" };
    for (forbidden) |f| if (std.mem.eql(u8, text, f)) return true;
    return false;
}

pub fn isNormalPositiveF32(bits: u32) bool {
    return bits >= 0x0080_0000 and bits < 0x7F80_0000;
}

pub fn isPowerOfTwo(v: usize) bool {
    return v > 0 and (v & (v - 1)) == 0;
}

pub fn largestPow2Divisor(n: usize, max_block: usize) usize {
    if (n == 0) return 1;
    const low = n & (~n +% 1);
    return if (max_block > 0) @min(low, max_block) else low;
}

pub fn dtypeByteSize(dtype: []const u8) ?usize {
    if (std.mem.eql(u8, dtype, "BOOL") or std.mem.eql(u8, dtype, "U8") or
        std.mem.eql(u8, dtype, "I8") or std.mem.eql(u8, dtype, "F8_E4M3") or
        std.mem.eql(u8, dtype, "F8_E5M2")) return 1;
    if (std.mem.eql(u8, dtype, "U16") or std.mem.eql(u8, dtype, "I16") or
        std.mem.eql(u8, dtype, "F16") or std.mem.eql(u8, dtype, "BF16")) return 2;
    if (std.mem.eql(u8, dtype, "U32") or std.mem.eql(u8, dtype, "I32") or
        std.mem.eql(u8, dtype, "F32")) return 4;
    if (std.mem.eql(u8, dtype, "U64") or std.mem.eql(u8, dtype, "I64") or
        std.mem.eql(u8, dtype, "F64")) return 8;
    return null;
}

pub fn rowWords(d: usize, code: Code) !usize {
    const s = code.spec();
    if (d == 0 or d % 32 != 0) return error.InvalidRowWidth;
    if (s.V == 16 and (d < 64 or d % 64 != 0)) return error.InvalidRowWidth;
    const nf = d / 256;
    const r = d % 256;
    if (r == 0) return nf * @as(usize, s.W);
    const n_st = r / @as(usize, s.V);
    if (n_st * @as(usize, s.kS_c) < @as(usize, s.L) or (n_st % 4) != 0) {
        return error.InvalidTailRing;
    }
    const wc, const wf = splitRingWords(n_st, s.kS_c, s.f_bits);
    return nf * @as(usize, s.W) + wc + wf;
}

pub fn splitRingWords(n_steps: usize, kS_c: u8, f_bits: u8) struct { usize, usize } {
    const wc = (n_steps * @as(usize, kS_c) + 31) / 32;
    const wf: usize = switch (f_bits) {
        0 => 0,
        1 => (n_steps + 7) / 8,
        2 => n_steps / 4,
        3 => (n_steps / 8) * 3 + (if (n_steps % 8 != 0) @as(usize, 2) else 0),
        4 => n_steps / 2,
        else => unreachable,
    };
    return .{ wc, wf };
}

pub inline fn nib(u: u32) u32 {
    return (u & 0x0F0F0F0F) +% ((u >> 4) & 0x0F0F0F0F);
}

/// Evaluates one packed 4-byte quad (byte `e` holds lane `4*q + e`), wrapping u32 arithmetic.
pub inline fn coarseEvalQ(x: u32, ph: usize, fam: Fam, q: usize) u32 {
    const k0 = K0[ph & 3];
    const k1 = K1[ph & 3];
    return switch (fam) {
        .q2, .q2_v8 => blk: {
            const a = x *% (if (q == 0) k0 else k1);
            break :blk a -% 15 *% ((a >> 4) & 0x0F0F0F0F);
        },
        .q3 => blk: {
            const a = x *% k0;
            const b = x *% k1;
            break :blk (a -% 15 *% ((a >> 4) & 0x0F0F0F0F)) +% (b & 0x0F0F0F0F);
        },
        .q4 => blk: {
            const a = x *% k0;
            const b = x *% k1;
            break :blk (a -% 15 *% ((a >> 4) & 0x0F0F0F0F)) +% (b -% 15 *% ((b >> 4) & 0x0F0F0F0F));
        },
        .u4_v8 => blk: {
            const a = x *% k0;
            break :blk if (q == 0) (a & 0x0F0F0F0F) else ((a >> 4) & 0x0F0F0F0F);
        },
        .v16_tern => blk: {
            const a = x *% k0;
            const sv = a -% ((a >> 1) & 0x55555555);
            break :blk (sv >> @intCast(2 * q)) & 0x03030303;
        },
        .v16_lin => blk: {
            const a = x *% k0;
            break :blk (a >> @intCast(2 * q)) & 0x03030303;
        },
    };
}

inline fn extractFine(wf: []const u32, t: usize, f_bits: u8) u32 {
    return switch (f_bits) {
        0 => 0,
        1 => (wf[t >> 3] >> @intCast(t & 7)) & 0x01010101,
        2 => (wf[t >> 2] >> @intCast(2 * (t & 3))) & 0x03030303,
        3 => blk: {
            const g = t >> 3;
            const s = t & 7;
            const w0 = wf[3 * g];
            const w1 = wf[3 * g + 1];
            const w2 = if (s >= 4) wf[3 * g + 2] else 0;
            break :blk switch (s) {
                0 => w0 & 0x07070707,
                1 => (w0 >> 3) & 0x07070707,
                2 => w1 & 0x07070707,
                3 => (w1 >> 3) & 0x07070707,
                4 => w2 & 0x07070707,
                5 => (w2 >> 3) & 0x07070707,
                6 => ((w0 >> 6) & 0x03030303) | ((w1 >> 4) & 0x04040404),
                else => ((w1 >> 7) & 0x01010101) | ((w2 >> 5) & 0x06060606),
            };
        },
        4 => (wf[t >> 1] >> @intCast(4 * (t & 1))) & 0x0F0F0F0F,
        else => unreachable,
    };
}

pub const PackError = error{
    InvalidRingLength,
    StateOutOfRange,
    NonTailBitingRing,
    FineMissing,
    FineOutOfRange,
    NonZeroPadBits,
    InvalidRowWidth,
    InvalidTailRing,
};

/// Checks that unused coarse and planar fine pad bits in one ring are strictly zero.
pub fn checkRingPadBits(c: Code, words: []const u32, n_steps: usize) PackError!void {
    const s = c.spec();
    const wc, const wf_len = splitRingWords(n_steps, s.kS_c, s.f_bits);
    if (words.len < wc + wf_len) return error.InvalidRingLength;
    const cpad = 32 * wc - n_steps * @as(usize, s.kS_c);
    if (cpad > 0) {
        const mask = (@as(u32, 1) << @intCast(cpad)) - 1;
        if ((words[wc - 1] & mask) != 0) return error.NonZeroPadBits;
    }
    if (s.f_bits == 1 and (n_steps % 8) != 0) {
        const rem_f: u4 = @intCast(n_steps % 8);
        const fpad_byte: u32 = (~((@as(u32, 1) << rem_f) - 1)) & 0xFF;
        if ((words[wc + wf_len - 1] & (fpad_byte * 0x01010101)) != 0) return error.NonZeroPadBits;
    } else if (s.f_bits == 3 and (n_steps % 8) == 4) {
        if (((words[wc + wf_len - 2] | words[wc + wf_len - 1]) & 0xC0C0C0C0) != 0) return error.NonZeroPadBits;
    }
}

/// Packs one validated tail-biting ring (`states[0..n_steps]` and optional `fine_lanes[0..n_steps]`,
/// where nibble `v` holds lane `v`'s `f_bits` integer) into `wc + wf` u32 words.
pub fn packRingWords(
    c: Code,
    states: []const u32,
    fine_lanes: ?[]const u16,
    words_out: []u32,
) PackError!void {
    const s = c.spec();
    const n_steps = states.len;
    const L: usize = s.L;
    const kS: usize = s.kS_c;
    if (n_steps < 4 or (n_steps & 3) != 0 or n_steps * kS < L) return error.InvalidRingLength;
    const wc, const wf_len = splitRingWords(n_steps, s.kS_c, s.f_bits);
    if (words_out.len < wc + wf_len) return error.InvalidRingLength;

    const mask_l: u64 = if (L == 32) 0xFFFF_FFFF else (@as(u64, 1) << @intCast(L)) - 1;
    const mask_s: u32 = (@as(u32, 1) << @intCast(kS)) - 1;
    const mask_h: u32 = if (L - kS == 32) 0xFFFF_FFFF else (@as(u32, 1) << @intCast(L - kS)) - 1;

    @memset(words_out[0 .. wc + wf_len], 0);
    for (0..n_steps) |t| {
        const cur = states[t];
        const prev = states[(t + n_steps - 1) % n_steps];
        if (@as(u64, cur) > mask_l) return error.StateOutOfRange;
        if ((cur >> @intCast(kS)) != (prev & mask_h)) return error.NonTailBitingRing;
        const sym = cur & mask_s;
        const bit_pos = t * kS;
        const w = bit_pos >> 5;
        const off: u6 = @intCast(bit_pos & 31);
        const rem: usize = 32 - @as(usize, off);
        if (rem >= kS) {
            words_out[w] |= sym << @intCast(rem - kS);
        } else {
            const spill = kS - rem;
            words_out[w] |= sym >> @intCast(spill);
            words_out[w + 1] |= sym << @intCast(32 - spill);
        }
    }

    if (s.f_bits == 0) return;
    const fp_slice = fine_lanes orelse return error.FineMissing;
    if (fp_slice.len != n_steps) return error.InvalidRingLength;
    const wf = words_out[wc .. wc + wf_len];
    const lim: u32 = (@as(u32, 1) << @intCast(s.f_bits)) - 1;
    const bad_mask: u32 = ~(lim | (lim << 4) | (lim << 8) | (lim << 12));
    const spread = struct {
        fn call(fp: u16, bad: u32) PackError!u32 {
            const x: u32 = fp;
            if ((x & bad) != 0) return error.FineOutOfRange;
            return (x & 0xF) | ((x & 0xF0) << 4) | ((x & 0xF00) << 8) | ((x & 0xF000) << 12);
        }
    }.call;

    switch (s.f_bits) {
        1 => {
            const ng = n_steps >> 3;
            const rem = n_steps & 7;
            for (0..ng) |g| {
                var acc: u32 = 0;
                for (0..8) |st| acc |= (try spread(fp_slice[8 * g + st], bad_mask)) << @intCast(st);
                wf[g] = acc;
            }
            if (rem != 0) {
                var acc: u32 = 0;
                for (0..rem) |st| acc |= (try spread(fp_slice[8 * ng + st], bad_mask)) << @intCast(st);
                wf[ng] = acc;
            }
        },
        2 => {
            const ng = n_steps >> 2;
            for (0..ng) |g| {
                var acc: u32 = 0;
                for (0..4) |st| acc |= (try spread(fp_slice[4 * g + st], bad_mask)) << @intCast(2 * st);
                wf[g] = acc;
            }
        },
        3 => {
            const ng = n_steps >> 3;
            const rem = n_steps & 7;
            for (0..ng) |g| {
                var fw: [8]u32 = undefined;
                for (0..8) |st| fw[st] = try spread(fp_slice[8 * g + st], bad_mask);
                wf[3 * g + 0] = fw[0] | (fw[1] << 3) | ((fw[6] & 0x03030303) << 6);
                wf[3 * g + 1] = fw[2] | (fw[3] << 3) | ((fw[6] & 0x04040404) << 4) | ((fw[7] & 0x01010101) << 7);
                wf[3 * g + 2] = fw[4] | (fw[5] << 3) | ((fw[7] & 0x06060606) << 5);
            }
            if (rem != 0) {
                var fw: [4]u32 = undefined;
                for (0..4) |st| fw[st] = try spread(fp_slice[8 * ng + st], bad_mask);
                wf[3 * ng + 0] = fw[0] | (fw[1] << 3);
                wf[3 * ng + 1] = fw[2] | (fw[3] << 3);
            }
        },
        4 => {
            const ng = n_steps >> 1;
            for (0..ng) |g| {
                const fw0 = try spread(fp_slice[2 * g], bad_mask);
                const fw1 = try spread(fp_slice[2 * g + 1], bad_mask);
                wf[g] = fw0 | (fw1 << 4);
            }
        },
        else => unreachable,
    }
}

/// Decodes one ring of `n_steps` words (host u32 slice) into `n_steps * V` unsigned u8 codes.
pub fn decodeRingWords(c: Code, words: []const u32, n_steps: usize, q_out: []u8) PackError!void {
    try checkRingPadBits(c, words, n_steps);
    const s = c.spec();
    const wc, _ = splitRingWords(n_steps, s.kS_c, s.f_bits);
    const wf = words[wc..];
    const mask_l: u64 = if (s.L == 32) 0xFFFF_FFFF else (@as(u64, 1) << @intCast(s.L)) - 1;
    const nq = @as(usize, s.V) / 4;
    if (q_out.len < n_steps * @as(usize, s.V)) return error.InvalidRingLength;

    for (0..n_steps) |t| {
        const e = (t + 1) * @as(usize, s.kS_c);
        const w = (e - 1) >> 5;
        const pw = words[(w + wc - 1) % wc];
        const cw_in = words[w];
        const shift: u6 = @intCast(32 * (w + 1) - e);
        const st: u32 = @intCast((((@as(u64, pw) << 32) | @as(u64, cw_in)) >> shift) & mask_l);
        const fv = extractFine(wf, t, s.f_bits);
        for (0..nq) |qi| {
            const cv = coarseEvalQ(st, t & 3, s.fam, qi);
            const r = @as(u32, s.sc) *% cv +% (if (qi == 0) @as(u32, s.delta) *% fv else 0);
            const base = t * @as(usize, s.V) + 4 * qi;
            q_out[base + 0] = @truncate(r);
            q_out[base + 1] = @truncate(r >> 8);
            q_out[base + 2] = @truncate(r >> 16);
            q_out[base + 3] = @truncate(r >> 24);
        }
    }
}

/// Packs one 16x16 tile (`states[0..n_steps]`, optional `fine_lanes[0..n_steps]`) to `W` u32 words.
pub fn packTile(c: Code, states: []const u32, fine_lanes: ?[]const u16, words_out: []u32) PackError!void {
    if (states.len != c.spec().steps() or words_out.len < c.spec().W) return error.InvalidRingLength;
    return packRingWords(c, states, fine_lanes, words_out);
}

/// Decodes one 16x16 tile (`W` little-endian words) to 256 u8 codes in row-major tile order.
pub fn decodeTileWords(c: Code, words: []const u32, q_out: *[256]u8) PackError!void {
    return decodeRingWords(c, words, c.spec().steps(), q_out);
}

/// Decodes one 16x16 tile (`4 * W` little-endian bytes) to 256 u8 codes, matching `hix2/src/loader/fitq2.zig`.
pub fn decodeTileBytes(c: Code, tile_bytes: []const u8, q_out: *[256]u8) PackError!void {
    const w_n = c.spec().W;
    if (tile_bytes.len < @as(usize, w_n) * 4) return error.InvalidRingLength;
    var words: [48]u32 = undefined;
    for (0..w_n) |i| words[i] = std.mem.readInt(u32, tile_bytes[4 * i ..][0..4], .little);
    return decodeTileWords(c, words[0..w_n], q_out);
}

/// Exact left-to-right FP32 dequantization chain: `((fp32(q) - fp32(centre)) * fp32(unit)) * fp32(s_row)`.
pub fn dequantWeightF32(s: Spec, q: u8, unit: f32, s_row: f32) f32 {
    return ((@as(f32, @floatFromInt(q)) - s.centre32()) * unit) * s_row;
}

pub fn plain8WeightF32(u: u8, s_row: f32) f32 {
    return s_row * (@as(f32, @floatFromInt(u)) - 128.0);
}

/// Orthonormal Sylvester FWHT on one block of length `b` at element `stride` in IEEE FP64.
pub fn hadamardF64(x: []f64, b: usize, stride: usize) void {
    var h: usize = 1;
    while (h < b) : (h *= 2) {
        var i: usize = 0;
        while (i < b) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a = x[j * stride];
                const d = x[(j + h) * stride];
                x[j * stride] = a + d;
                x[(j + h) * stride] = a - d;
            }
        }
    }
    const root = @sqrt(@as(f64, @floatFromInt(b)));
    for (0..b) |j| x[j * stride] /= root;
}

/// Deterministic SHA-256 + SplitMix64 sign vector generator (`bit 1 = multiply by -1`).
/// Packs LSB-first u32 words with all unused high bits strictly 0.
pub fn generateSigns(allocator: Allocator, seed: u64, key: []const u8, n: usize) ![]u32 {
    const nw = (n + 31) / 32;
    const words = try allocator.alloc(u32, nw);
    @memset(words, 0);
    var seed_buf: [64]u8 = undefined;
    const hdr = try std.fmt.bufPrint(&seed_buf, "{d}:", .{seed});
    var h = Sha256.init(.{});
    h.update(hdr);
    h.update(key);
    const digest = h.finalResult();
    var z: u64 = std.mem.readInt(u64, digest[0..8], .little);
    for (0..n) |i| {
        z +%= 0x9E3779B97F4A7C15;
        var x = z;
        x = (x ^ (x >> 30)) *% 0xBF58476D1CE4E5B9;
        x = (x ^ (x >> 27)) *% 0x94D049BB133111EB;
        x ^= x >> 31;
        if ((x & 1) == 1) words[i >> 5] |= @as(u32, 1) << @intCast(i & 31);
    }
    return words;
}

pub fn signBit(words: []const u32, i: usize) u1 {
    return @truncate(words[i >> 5] >> @intCast(i & 31));
}

pub fn signMultiplier(words: []const u32, i: usize) f64 {
    return if (signBit(words, i) == 1) -1.0 else 1.0;
}

/// Converts row-major `[N, K]` matrix into input-major `[K/16, N/16, W]` byte stream.
pub fn tileOffsetInputMajor(tki: usize, tni: usize, tn: usize, w_words: usize) usize {
    return (tki * tn + tni) * w_words * 4;
}

/// Decodes a FITQ 2.0 `packed` matrix (`[K/16, N/16, W]` bytes) into original basis `[N, K]` FP32.
pub fn decodePackedOriginal(
    allocator: Allocator,
    c: Code,
    streams_bytes: []const u8,
    s_row: []const f32,
    sign_in: ?[]const u32,
    out_signs: ?[]const u32,
    n: usize,
    k: usize,
    rot_in: usize,
    rot_out: usize,
    unit: f32,
    out_nk: []f32,
) !void {
    const s = c.spec();
    const tn = n / 16;
    const tk = k / 16;
    const tb = @as(usize, s.W) * 4;
    const x = try allocator.alloc(f64, n * k);
    defer allocator.free(x);
    var tile: [256]u8 = undefined;
    for (0..tk) |tki| {
        for (0..tn) |tni| {
            const off = tileOffsetInputMajor(tki, tni, tn, s.W);
            try decodeTileBytes(c, streams_bytes[off..][0..tb], &tile);
            for (0..16) |r| {
                const row = 16 * tni + r;
                const sr = s_row[row];
                for (0..16) |col| {
                    x[row * k + 16 * tki + col] = dequantWeightF32(s, tile[16 * r + col], unit, sr);
                }
            }
        }
    }
    if (rot_in > 1) {
        const si = sign_in orelse return error.FineMissing;
        for (0..n) |r| {
            const row = x[r * k ..][0..k];
            var j: usize = 0;
            while (j < k) : (j += rot_in) hadamardF64(row[j..], rot_in, 1);
            for (row, 0..) |*v, col| v.* *= signMultiplier(si, col);
        }
    }
    if (rot_out > 1) {
        const so = out_signs orelse return error.FineMissing;
        var r: usize = 0;
        while (r < n) : (r += rot_out) {
            for (0..k) |col| hadamardF64(x[r * k + col ..], rot_out, k);
        }
        for (0..n) |row| {
            const mult = signMultiplier(so, row);
            for (x[row * k ..][0..k]) |*v| v.* *= mult;
        }
    }
    for (out_nk, x) |*o, v| o.* = @floatCast(v);
}

// ---------------------------------------------------------------------------
// Normative Sharded Safetensors + Canonical `fitq_manifest.json` Writer
// ---------------------------------------------------------------------------

pub const Kind = enum {
    @"packed",
    plain8,
    int8row,
    packedrow,
    exact,
    signs,

    pub fn str(k: Kind) []const u8 {
        return @tagName(k);
    }
};

pub const PartData = struct {
    /// Logical part name (`bits`, `data`, `out_signs`, `s_row`, `scale`, `streams`, `u8`).
    logical: []const u8,
    /// Safetensors tensor name.
    st_name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []const u8,
    force_align_256: bool = false,
};

pub const TensorEntry = struct {
    name: []const u8,
    kind: Kind,
    layer: i64,
    role: []const u8,
    shape: []const usize,
    group: []const u8 = "core",
    // packed / packedrow
    code: ?Code = null,
    effort: []const u8 = "1x",
    unit_bits: u32 = 0,
    // packed / plain8
    rot_in: u32 = 1,
    rot_out: u32 = 1,
    sign_in: ?[]const u8 = null,
    // exact
    dtype: ?[]const u8 = null,
    // signs
    block: u32 = 0,
    n: usize = 0,
    /// Parts owned by this entry (sorted lazily by logical name during write).
    parts: []const PartData,
    /// Emit `"sign_in":null` when `rot_in == 1` (off by default for `hix2` `src/loader/fitq2.zig` compat).
    emit_null_sign_in: bool = false,
};

pub const MetaNames = struct {
    embedding: []const u8,
    experts: []const u8,
    head: []const u8,
    layers: []const u8,
};

pub const WriteOptions = struct {
    snapshot: []const u8 = "2.0",
    model_type: []const u8 = "unknown",
    config_sha256: [64]u8,
    names: MetaNames,
    a8_block_size: ?u32 = default_a8_block_size,
    shard_bytes: u64 = 0, // 0 => single model.safetensors shard
    split_groups: bool = true,
    stem: []const u8 = "model",
    allow_overwrite: bool = false,
};

const ShardDescriptor = struct {
    file: []const u8,
    bytes: u64,
    data_offset: u64,
    sha256_hex: [64]u8,
    group: []const u8,
};

pub const WriteReceipt = struct {
    weights_sha256: [64]u8,
    signature: [64]u8,
    n_shards: usize,
    total_shard_bytes: u64,
    total_payload_bytes: u64,
};

fn needsAlign256(st_name: []const u8, nbytes: usize, force: bool) bool {
    if (force or nbytes >= align_tensor) return true;
    const suffixes = [_][]const u8{ ".streams", ".q", ".s_row", ".scales" };
    for (suffixes) |sfx| {
        if (std.mem.endsWith(u8, st_name, sfx)) return true;
    }
    return false;
}

fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| {
        switch (ch) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0x08 => try w.writeAll("\\b"),
            0x0c => try w.writeAll("\\f"),
            0x00...0x07, 0x0b, 0x0e...0x1f => try w.print("\\u{x:0>4}", .{ch}),
            else => {
                if (ch < 0x80) {
                    try w.writeByte(ch);
                } else {
                    try w.print("\\u{x:0>4}", .{ch});
                }
            },
        }
    }
    try w.writeByte('"');
}

fn writeShapeArray(w: *std.Io.Writer, shape: []const usize) !void {
    try w.writeByte('[');
    for (shape, 0..) |d, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{d}", .{d});
    }
    try w.writeByte(']');
}

fn writeSortedPartsMap(allocator: Allocator, w: *std.Io.Writer, parts: []const PartData) !void {
    const idxs = try allocator.alloc(usize, parts.len);
    defer allocator.free(idxs);
    for (idxs, 0..) |*ix, i| ix.* = i;
    std.mem.sort(usize, idxs, parts, struct {
        fn less(ctx: []const PartData, a: usize, b: usize) bool {
            return std.mem.order(u8, ctx[a].logical, ctx[b].logical) == .lt;
        }
    }.less);
    try w.writeByte('{');
    for (idxs, 0..) |ix, pos| {
        if (pos > 0) try w.writeByte(',');
        try writeJsonString(w, parts[ix].logical);
        try w.writeByte(':');
        try writeJsonString(w, parts[ix].st_name);
    }
    try w.writeByte('}');
}

/// Writes one tensor entry's canonical JSON object. When `for_weights_digest` is true,
/// omits `"parts"` and `"shard"` and replaces numeric `"unit"` with its 8-char big-endian
/// IEEE binary32 lowercase hex string (normative `FORMAT.md` §1.2.11 float-free algorithm).
fn writeTensorRecordJson(
    allocator: Allocator,
    w: *std.Io.Writer,
    e: *const TensorEntry,
    shard_idx: usize,
    for_weights_digest: bool,
) !void {
    const KV = struct {
        key: []const u8,
        tag: enum {
            block,
            code,
            dtype,
            effort,
            kind,
            layer,
            n,
            parts,
            role,
            rot_in,
            rot_out,
            shape,
            shard,
            sign_in,
            tile_order,
            unit,
        },
    };
    var items: [16]KV = undefined;
    var cnt: usize = 0;
    const push = struct {
        fn add(arr: *[16]KV, len: *usize, kv: KV) void {
            arr[len.*] = kv;
            len.* += 1;
        }
    }.add;

    push(&items, &cnt, .{ .key = "kind", .tag = .kind });
    push(&items, &cnt, .{ .key = "layer", .tag = .layer });
    push(&items, &cnt, .{ .key = "role", .tag = .role });
    push(&items, &cnt, .{ .key = "shape", .tag = .shape });
    if (!for_weights_digest) {
        push(&items, &cnt, .{ .key = "parts", .tag = .parts });
        push(&items, &cnt, .{ .key = "shard", .tag = .shard });
    }
    switch (e.kind) {
        .@"packed" => {
            push(&items, &cnt, .{ .key = "code", .tag = .code });
            push(&items, &cnt, .{ .key = "effort", .tag = .effort });
            push(&items, &cnt, .{ .key = "rot_in", .tag = .rot_in });
            push(&items, &cnt, .{ .key = "rot_out", .tag = .rot_out });
            if (e.rot_in > 1 or e.emit_null_sign_in) {
                push(&items, &cnt, .{ .key = "sign_in", .tag = .sign_in });
            }
            push(&items, &cnt, .{ .key = "tile_order", .tag = .tile_order });
            push(&items, &cnt, .{ .key = "unit", .tag = .unit });
        },
        .plain8 => {
            push(&items, &cnt, .{ .key = "rot_in", .tag = .rot_in });
            push(&items, &cnt, .{ .key = "rot_out", .tag = .rot_out });
            if (e.rot_in > 1 or e.emit_null_sign_in) {
                push(&items, &cnt, .{ .key = "sign_in", .tag = .sign_in });
            }
        },
        .int8row => {},
        .packedrow => {
            push(&items, &cnt, .{ .key = "code", .tag = .code });
            push(&items, &cnt, .{ .key = "effort", .tag = .effort });
            push(&items, &cnt, .{ .key = "unit", .tag = .unit });
        },
        .exact => push(&items, &cnt, .{ .key = "dtype", .tag = .dtype }),
        .signs => {
            push(&items, &cnt, .{ .key = "block", .tag = .block });
            push(&items, &cnt, .{ .key = "n", .tag = .n });
        },
    }
    std.mem.sort(KV, items[0..cnt], {}, struct {
        fn less(_: void, a: KV, b: KV) bool {
            return std.mem.order(u8, a.key, b.key) == .lt;
        }
    }.less);

    try w.writeByte('{');
    for (items[0..cnt], 0..) |kv, i| {
        if (i > 0) try w.writeByte(',');
        try writeJsonString(w, kv.key);
        try w.writeByte(':');
        switch (kv.tag) {
            .kind => try writeJsonString(w, e.kind.str()),
            .layer => try w.print("{d}", .{e.layer}),
            .role => try writeJsonString(w, e.role),
            .shape => try writeShapeArray(w, e.shape),
            .parts => try writeSortedPartsMap(allocator, w, e.parts),
            .shard => try w.print("{d}", .{shard_idx}),
            .code => try writeJsonString(w, (e.code orelse return error.MissingCode).name()),
            .effort => try writeJsonString(w, e.effort),
            .rot_in => try w.print("{d}", .{e.rot_in}),
            .rot_out => try w.print("{d}", .{e.rot_out}),
            .sign_in => {
                if (e.sign_in) |sn| try writeJsonString(w, sn) else try w.writeAll("null");
            },
            .tile_order => try writeJsonString(w, tile_order),
            .unit => {
                if (for_weights_digest) {
                    var ubuf: [8]u8 = undefined;
                    try w.writeByte('"');
                    try w.writeAll(std.fmt.bufPrint(&ubuf, "{x:0>8}", .{e.unit_bits}) catch unreachable);
                    try w.writeByte('"');
                } else {
                    const uf: f64 = @floatCast(@as(f32, @bitCast(e.unit_bits)));
                    try w.print("{d}", .{uf});
                }
            },
            .dtype => try writeJsonString(w, e.dtype orelse return error.MissingDType),
            .block => try w.print("{d}", .{e.block}),
            .n => try w.print("{d}", .{e.n}),
        }
    }
    try w.writeByte('}');
}

fn hexLower64(digest: [32]u8) [64]u8 {
    return std.fmt.bytesToHex(digest, .lower);
}

fn hashTensorParts(allocator: Allocator, parts: []const PartData) ![64]u8 {
    const idxs = try allocator.alloc(usize, parts.len);
    defer allocator.free(idxs);
    for (idxs, 0..) |*ix, i| ix.* = i;
    std.mem.sort(usize, idxs, parts, struct {
        fn less(ctx: []const PartData, a: usize, b: usize) bool {
            return std.mem.order(u8, ctx[a].logical, ctx[b].logical) == .lt;
        }
    }.less);
    var h = Sha256.init(.{});
    for (idxs) |ix| h.update(parts[ix].bytes);
    return hexLower64(h.finalResult());
}

const PlacedPart = struct {
    st_name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: []const u8,
    data_start: usize,
    data_end: usize,
    is_pad: bool = false,
};

const ShardPlan = struct {
    group: []const u8,
    entries: std.ArrayList(usize),
};

fn groupRank(g: []const u8) u8 {
    const order = [_][]const u8{ "native", "core", "experts", "mtp", "vision", "tables" };
    for (order, 0..) |o, i| if (std.mem.eql(u8, g, o)) return @intCast(i);
    return 99;
}

fn encodePaddedStHeader(allocator: Allocator, parts: []const PlacedPart, snapshot: []const u8) ![]u8 {
    const idxs = try allocator.alloc(usize, parts.len);
    defer allocator.free(idxs);
    for (idxs, 0..) |*ix, i| ix.* = i;
    std.mem.sort(usize, idxs, parts, struct {
        fn less(ctx: []const PlacedPart, a: usize, b: usize) bool {
            return std.mem.order(u8, ctx[a].st_name, ctx[b].st_name) == .lt;
        }
    }.less);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("{\"__metadata__\":{\"format\":\"fitq\",\"manifest\":\"");
    try w.writeAll(manifest_filename);
    try w.writeAll("\",\"tile_order\":\"");
    try w.writeAll(tile_order);
    try w.writeAll("\",\"version\":\"");
    try w.writeAll(snapshot);
    try w.writeAll("\"}");
    for (idxs) |ix| {
        const p = parts[ix];
        try w.writeByte(',');
        try writeJsonString(w, p.st_name);
        try w.writeAll(":{\"data_offsets\":[");
        try w.print("{d},{d}", .{ p.data_start, p.data_end });
        try w.writeAll("],\"dtype\":");
        try writeJsonString(w, p.dtype);
        try w.writeAll(",\"shape\":");
        try writeShapeArray(w, p.shape);
        try w.writeByte('}');
    }
    try w.writeByte('}');
    const raw = aw.written();
    const pad = (align_tensor - ((8 + raw.len) % align_tensor)) % align_tensor;
    const out = try allocator.alloc(u8, raw.len + pad);
    @memcpy(out[0..raw.len], raw);
    @memset(out[raw.len..], ' ');
    return out;
}

const WrittenShard = struct {
    bytes: u64,
    data_offset: u64,
    sha256_hex: [64]u8,
    payload_bytes: u64,
};

fn ensureZeroSlice(
    allocator: Allocator,
    zero_buf: []const u8,
    extra_zeros: *?[]u8,
    len: usize,
) ![]const u8 {
    if (len <= zero_buf.len) return zero_buf[0..len];
    if (extra_zeros.* == null or extra_zeros.*.?.len < len) {
        if (extra_zeros.*) |ez| allocator.free(ez);
        const buf = try allocator.alloc(u8, len);
        @memset(buf, 0);
        extra_zeros.* = buf;
    }
    return extra_zeros.*.?.ptr[0..len];
}

fn writeSingleShard(
    allocator: Allocator,
    io: Io,
    dir: Io.Dir,
    fname: []const u8,
    entries: []const TensorEntry,
    entry_idxs: []const usize,
    snapshot: []const u8,
    zero_buf: []const u8,
    out_st_names: ?*std.ArrayList([]const u8),
) !WrittenShard {
    var raw_parts: std.ArrayList(PartData) = .empty;
    defer raw_parts.deinit(allocator);
    for (entry_idxs) |ix| {
        for (entries[ix].parts) |p| try raw_parts.append(allocator, p);
    }

    // 3-bucket deterministic alignment layout (matches fitq/format/safetensors_v2.py).
    var b1: std.ArrayList(PartData) = .empty;
    var b2: std.ArrayList(PartData) = .empty;
    var b3: std.ArrayList(PartData) = .empty;
    defer b1.deinit(allocator);
    defer b2.deinit(allocator);
    defer b3.deinit(allocator);
    for (raw_parts.items) |p| {
        if (p.bytes.len % align_tensor == 0) {
            try b1.append(allocator, p);
        } else if (needsAlign256(p.st_name, p.bytes.len, p.force_align_256)) {
            try b2.append(allocator, p);
        } else {
            try b3.append(allocator, p);
        }
    }
    const byName = struct {
        fn less(_: void, a: PartData, b: PartData) bool {
            return std.mem.order(u8, a.st_name, b.st_name) == .lt;
        }
    }.less;
    std.mem.sort(PartData, b1.items, {}, byName);
    std.mem.sort(PartData, b2.items, {}, byName);
    std.mem.sort(PartData, b3.items, {}, byName);

    var placed: std.ArrayList(PlacedPart) = .empty;
    defer placed.deinit(allocator);
    var pad_names: std.ArrayList([]u8) = .empty;
    defer {
        for (pad_names.items) |pn| allocator.free(pn);
        pad_names.deinit(allocator);
    }
    var pad_shapes: std.ArrayList(*[1]usize) = .empty;
    defer {
        for (pad_shapes.items) |ps| allocator.destroy(ps);
        pad_shapes.deinit(allocator);
    }

    var pos: usize = 0;
    var pad_idx: usize = 0;
    var payload_bytes: u64 = 0;
    const buckets = [_]struct { items: []const PartData, req_align: bool }{
        .{ .items = b1.items, .req_align = true },
        .{ .items = b2.items, .req_align = true },
        .{ .items = b3.items, .req_align = false },
    };
    for (buckets) |bk| {
        for (bk.items) |p| {
            if (bk.req_align and (pos % align_tensor) != 0) {
                const pad_n = align_tensor - (pos % align_tensor);
                const pname = try std.fmt.allocPrint(allocator, "{s}{d}", .{ pad_prefix, pad_idx });
                pad_idx += 1;
                try pad_names.append(allocator, pname);
                const ps = try allocator.create([1]usize);
                errdefer allocator.destroy(ps);
                ps.* = .{pad_n};
                try pad_shapes.append(allocator, ps);
                try placed.append(allocator, .{
                    .st_name = pname,
                    .dtype = "U8",
                    .shape = ps,
                    .bytes = zero_buf[0..pad_n],
                    .data_start = pos,
                    .data_end = pos + pad_n,
                    .is_pad = true,
                });
                pos += pad_n;
            }
            try placed.append(allocator, .{
                .st_name = p.st_name,
                .dtype = p.dtype,
                .shape = p.shape,
                .bytes = p.bytes,
                .data_start = pos,
                .data_end = pos + p.bytes.len,
                .is_pad = false,
            });
            if (out_st_names) |osn| try osn.append(allocator, p.st_name);
            pos += p.bytes.len;
            payload_bytes += p.bytes.len;
        }
    }
    const data_end = pos;

    // Solve fixed-point 16 KiB shard tail padding.
    const hdr0 = try encodePaddedStHeader(allocator, placed.items, snapshot);
    defer allocator.free(hdr0);
    const tot0 = 8 + hdr0.len + data_end;
    var final_hdr: []u8 = undefined;
    var spad_final: usize = 0;
    var shard_pad_shape: [1]usize = .{0};
    var extra_zeros: ?[]u8 = null;
    defer if (extra_zeros) |ez| allocator.free(ez);
    if (tot0 % align_shard == 0) {
        final_hdr = try allocator.dupe(u8, hdr0);
    } else {
        var solved = false;
        var extra_pages: usize = 0;
        outer: while (extra_pages < 3) : (extra_pages += 1) {
            var spad = ((align_shard - (tot0 % align_shard)) % align_shard) + extra_pages * align_shard;
            if (spad == 0) spad = align_shard;
            var iter: usize = 0;
            while (iter < 8) : (iter += 1) {
                shard_pad_shape[0] = spad;
                const prev_len = placed.items.len;
                const zslice = try ensureZeroSlice(allocator, zero_buf, &extra_zeros, spad);
                try placed.append(allocator, .{
                    .st_name = shard_pad_name,
                    .dtype = "U8",
                    .shape = &shard_pad_shape,
                    .bytes = zslice,
                    .data_start = data_end,
                    .data_end = data_end + spad,
                    .is_pad = true,
                });
                const hb = try encodePaddedStHeader(allocator, placed.items, snapshot);
                const tot = 8 + hb.len + data_end + spad;
                if (tot % align_shard == 0) {
                    final_hdr = hb;
                    spad_final = spad;
                    solved = true;
                    break :outer;
                }
                placed.items.len = prev_len;
                const rem = (8 + hb.len + data_end) % align_shard;
                var next = ((align_shard - rem) % align_shard) + extra_pages * align_shard;
                if (next == 0) next = align_shard;
                allocator.free(hb);
                if (next == spad) break;
                spad = next;
            }
        }
        if (!solved) return error.AlignmentFailed;
    }
    defer allocator.free(final_hdr);

    const data_offset: u64 = 8 + @as(u64, final_hdr.len);
    const total_bytes: u64 = data_offset + @as(u64, data_end) + @as(u64, spad_final);
    std.debug.assert(data_offset % align_tensor == 0);
    std.debug.assert(total_bytes % align_shard == 0);

    const f = try dir.createFile(io, fname, .{});
    defer f.close(io);
    var sha = Sha256.init(.{});
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(final_hdr.len), .little);
    try f.writeStreamingAll(io, &len_buf);
    sha.update(&len_buf);
    try f.writeStreamingAll(io, final_hdr);
    sha.update(final_hdr);
    for (placed.items) |pp| {
        var off: usize = 0;
        while (off < pp.bytes.len) {
            const n = @min(pp.bytes.len - off, align_shard);
            const chunk = pp.bytes[off .. off + n];
            try f.writeStreamingAll(io, chunk);
            sha.update(chunk);
            off += n;
        }
    }
    return .{
        .bytes = total_bytes,
        .data_offset = data_offset,
        .sha256_hex = hexLower64(sha.finalResult()),
        .payload_bytes = payload_bytes,
    };
}

/// Streaming FITQ 2.0 checkpoint writer that bounds resident payload RAM by
/// `opts.shard_bytes`: each completed single-group shard is written immediately
/// to a temporary `.safetensors` file and its payload buffers are freed before
/// continuing; `finish()` renames the shards into final order (zero 2x copy)
/// and writes `model.safetensors.index.json` + `fitq_manifest.json`.
pub const StreamingWriter = struct {
    const GroupBuf = struct {
        arena: std.heap.ArenaAllocator,
        entries: std.ArrayList(TensorEntry) = .empty,
        bytes: u64 = 0,
    };
    const TmpShard = struct {
        tmp_name: []u8,
        group: []const u8,
        first_layer: i64,
        first_name: []const u8,
        bytes: u64,
        data_offset: u64,
        sha256_hex: [64]u8,
    };
    const WeightMapTmp = struct {
        st_name: []const u8,
        tmp_shard_idx: usize,
    };

    allocator: Allocator,
    io: Io,
    out_dir: []u8,
    dir: Io.Dir,
    opts: WriteOptions,
    meta_arena: std.heap.ArenaAllocator,
    zero_buf: []u8,
    groups: std.StringHashMapUnmanaged(GroupBuf) = .empty,
    pending_bytes: u64 = 0,
    shards: std.ArrayList(TmpShard) = .empty,
    records: std.ArrayList(TensorEntry) = .empty,
    record_shas: std.ArrayList([64]u8) = .empty,
    record_tmp_shards: std.ArrayList(usize) = .empty,
    weight_map: std.ArrayList(WeightMapTmp) = .empty,
    total_payload_bytes: u64 = 0,
    total_shard_bytes: u64 = 0,
    finished: bool = false,

    pub fn init(allocator: Allocator, io: Io, out_dir: []const u8, opts: WriteOptions) !StreamingWriter {
        if (!std.mem.eql(u8, opts.snapshot, "2.0") and !std.mem.eql(u8, opts.snapshot, "2.0-dev")) {
            return error.BadSnapshot;
        }
        try Io.Dir.cwd().createDirPath(io, out_dir);
        var dir = if (std.fs.path.isAbsolute(out_dir))
            try Io.Dir.openDirAbsolute(io, out_dir, .{ .iterate = true })
        else
            try Io.Dir.cwd().openDir(io, out_dir, .{ .iterate = true });
        errdefer dir.close(io);
        if (!opts.allow_overwrite) {
            var it = dir.iterate();
            if ((try it.next(io)) != null) return error.RefuseOverwrite;
        }
        const zero_buf = try allocator.alloc(u8, align_shard);
        errdefer allocator.free(zero_buf);
        @memset(zero_buf, 0);
        const out_copy = try allocator.dupe(u8, out_dir);
        errdefer allocator.free(out_copy);
        return .{
            .allocator = allocator,
            .io = io,
            .out_dir = out_copy,
            .dir = dir,
            .opts = opts,
            .meta_arena = .init(allocator),
            .zero_buf = zero_buf,
        };
    }

    pub fn deinit(self: *StreamingWriter) void {
        var git = self.groups.iterator();
        while (git.next()) |e| {
            e.value_ptr.entries.deinit(self.allocator);
            e.value_ptr.arena.deinit();
        }
        self.groups.deinit(self.allocator);
        for (self.shards.items) |sd| {
            if (!self.finished) self.dir.deleteFile(self.io, sd.tmp_name) catch {};
            self.allocator.free(sd.tmp_name);
        }
        self.shards.deinit(self.allocator);
        self.records.deinit(self.allocator);
        self.record_shas.deinit(self.allocator);
        self.record_tmp_shards.deinit(self.allocator);
        self.weight_map.deinit(self.allocator);
        self.meta_arena.deinit();
        self.allocator.free(self.zero_buf);
        self.allocator.free(self.out_dir);
        self.dir.close(self.io);
    }

    fn flushGroup(self: *StreamingWriter, grp_key: []const u8) !void {
        const gb = self.groups.getPtr(grp_key) orelse return;
        if (gb.entries.items.len == 0) return;
        const n_e = gb.entries.items.len;
        const idxs = try self.allocator.alloc(usize, n_e);
        defer self.allocator.free(idxs);
        for (idxs, 0..) |*ix, i| ix.* = i;
        std.mem.sort(usize, idxs, gb.entries.items, struct {
            fn less(ctx: []const TensorEntry, a: usize, b: usize) bool {
                if (ctx[a].layer != ctx[b].layer) return ctx[a].layer < ctx[b].layer;
                return std.mem.order(u8, ctx[a].name, ctx[b].name) == .lt;
            }
        }.less);
        const first_e = &gb.entries.items[idxs[0]];
        const tmp_idx = self.shards.items.len;
        const tmp_name = try std.fmt.allocPrint(self.allocator, ".fitq2_tmp_shard_{d:0>5}.safetensors", .{tmp_idx});
        errdefer self.allocator.free(tmp_name);

        var st_names: std.ArrayList([]const u8) = .empty;
        defer st_names.deinit(self.allocator);
        const ws = try writeSingleShard(
            self.allocator,
            self.io,
            self.dir,
            tmp_name,
            gb.entries.items,
            idxs,
            self.opts.snapshot,
            self.zero_buf,
            &st_names,
        );
        const ma = self.meta_arena.allocator();
        for (st_names.items) |sn| {
            try self.weight_map.append(self.allocator, .{
                .st_name = try ma.dupe(u8, sn),
                .tmp_shard_idx = tmp_idx,
            });
        }
        const g_copy = try ma.dupe(u8, grp_key);
        const fn_copy = try ma.dupe(u8, first_e.name);
        try self.shards.append(self.allocator, .{
            .tmp_name = tmp_name,
            .group = g_copy,
            .first_layer = first_e.layer,
            .first_name = fn_copy,
            .bytes = ws.bytes,
            .data_offset = ws.data_offset,
            .sha256_hex = ws.sha256_hex,
        });
        for (idxs) |ix| {
            const e = &gb.entries.items[ix];
            const meta_parts = try ma.alloc(PartData, e.parts.len);
            for (e.parts, 0..) |p, pi| {
                meta_parts[pi] = .{
                    .logical = try ma.dupe(u8, p.logical),
                    .st_name = try ma.dupe(u8, p.st_name),
                    .dtype = try ma.dupe(u8, p.dtype),
                    .shape = try ma.dupe(usize, p.shape),
                    .bytes = &.{},
                    .force_align_256 = p.force_align_256,
                };
            }
            const meta_e: TensorEntry = .{
                .name = try ma.dupe(u8, e.name),
                .kind = e.kind,
                .layer = e.layer,
                .role = try ma.dupe(u8, e.role),
                .shape = try ma.dupe(usize, e.shape),
                .group = g_copy,
                .code = e.code,
                .effort = try ma.dupe(u8, e.effort),
                .unit_bits = e.unit_bits,
                .rot_in = e.rot_in,
                .rot_out = e.rot_out,
                .sign_in = if (e.sign_in) |sn| try ma.dupe(u8, sn) else null,
                .emit_null_sign_in = e.emit_null_sign_in,
                .dtype = if (e.dtype) |dt| try ma.dupe(u8, dt) else null,
                .block = e.block,
                .n = e.n,
                .parts = meta_parts,
            };
            try self.records.append(self.allocator, meta_e);
            try self.record_shas.append(self.allocator, try hashTensorParts(self.allocator, e.parts));
            try self.record_tmp_shards.append(self.allocator, tmp_idx);
        }
        self.total_payload_bytes += ws.payload_bytes;
        self.total_shard_bytes += ws.bytes;
        self.pending_bytes -= gb.bytes;
        gb.bytes = 0;
        gb.entries.clearAndFree(self.allocator);
        _ = gb.arena.reset(.free_all);
    }

    pub fn addEntry(self: *StreamingWriter, e: TensorEntry) !void {
        if ((e.kind == .@"packed" or e.kind == .packedrow) and
            (e.code == null or !isNormalPositiveF32(e.unit_bits)))
        {
            return error.InvalidPackedEntry;
        }
        var tb: u64 = 0;
        for (e.parts) |p| {
            const esz = dtypeByteSize(p.dtype) orelse return error.UnsupportedDType;
            var numel: usize = 1;
            for (p.shape) |d| numel = std.math.mul(usize, numel, d) catch return error.InvalidPartSize;
            if (numel * esz != p.bytes.len) return error.InvalidPartSize;
            tb += p.bytes.len;
        }

        const grp_key = if (self.opts.shard_bytes == 0)
            "core"
        else if (self.opts.split_groups)
            e.group
        else
            "shard";

        if (self.opts.shard_bytes > 0) {
            if (self.groups.getPtr(grp_key)) |gb| {
                if (gb.entries.items.len > 0 and gb.bytes + tb > self.opts.shard_bytes) {
                    try self.flushGroup(grp_key);
                }
            }
        }

        const gop = try self.groups.getOrPut(self.allocator, grp_key);
        if (!gop.found_existing) {
            const ma = self.meta_arena.allocator();
            gop.key_ptr.* = try ma.dupe(u8, grp_key);
            gop.value_ptr.* = .{ .arena = .init(self.allocator) };
        }
        const ga = gop.value_ptr.arena.allocator();
        const parts_copy = try ga.alloc(PartData, e.parts.len);
        for (e.parts, 0..) |p, pi| {
            parts_copy[pi] = .{
                .logical = try ga.dupe(u8, p.logical),
                .st_name = try ga.dupe(u8, p.st_name),
                .dtype = try ga.dupe(u8, p.dtype),
                .shape = try ga.dupe(usize, p.shape),
                .bytes = try ga.dupe(u8, p.bytes),
                .force_align_256 = p.force_align_256,
            };
        }
        const e_copy: TensorEntry = .{
            .name = try ga.dupe(u8, e.name),
            .kind = e.kind,
            .layer = e.layer,
            .role = try ga.dupe(u8, e.role),
            .shape = try ga.dupe(usize, e.shape),
            .group = gop.key_ptr.*,
            .code = e.code,
            .effort = try ga.dupe(u8, e.effort),
            .unit_bits = e.unit_bits,
            .rot_in = e.rot_in,
            .rot_out = e.rot_out,
            .sign_in = if (e.sign_in) |sn| try ga.dupe(u8, sn) else null,
            .emit_null_sign_in = e.emit_null_sign_in,
            .dtype = if (e.dtype) |dt| try ga.dupe(u8, dt) else null,
            .block = e.block,
            .n = e.n,
            .parts = parts_copy,
        };
        try gop.value_ptr.entries.append(self.allocator, e_copy);
        gop.value_ptr.bytes += tb;
        self.pending_bytes += tb;

        // Enforce aggregate RAM ceiling across all pending groups.
        while (self.opts.shard_bytes > 0 and self.pending_bytes > self.opts.shard_bytes) {
            var best_key: ?[]const u8 = null;
            var best_bytes: u64 = 0;
            var git = self.groups.iterator();
            while (git.next()) |ge| {
                if (ge.value_ptr.entries.items.len > 0 and ge.value_ptr.bytes > best_bytes) {
                    best_bytes = ge.value_ptr.bytes;
                    best_key = ge.key_ptr.*;
                }
            }
            if (best_key) |bk| {
                try self.flushGroup(bk);
            } else break;
        }
    }

    pub fn finish(self: *StreamingWriter) !WriteReceipt {
        var pending_keys: std.ArrayList([]const u8) = .empty;
        defer pending_keys.deinit(self.allocator);
        var git = self.groups.iterator();
        while (git.next()) |ge| {
            if (ge.value_ptr.entries.items.len > 0) try pending_keys.append(self.allocator, ge.key_ptr.*);
        }
        std.mem.sort([]const u8, pending_keys.items, {}, struct {
            fn less(_: void, a: []const u8, b: []const u8) bool {
                const ra = groupRank(a);
                const rb = groupRank(b);
                if (ra != rb) return ra < rb;
                return std.mem.order(u8, a, b) == .lt;
            }
        }.less);
        for (pending_keys.items) |k| try self.flushGroup(k);
        if (self.records.items.len == 0) return error.EmptyCheckpoint;

        const n_shards = self.shards.items.len;
        const shard_order = try self.allocator.alloc(usize, n_shards);
        defer self.allocator.free(shard_order);
        for (shard_order, 0..) |*ix, i| ix.* = i;
        std.mem.sort(usize, shard_order, self.shards.items, struct {
            fn less(ctx: []const TmpShard, a: usize, b: usize) bool {
                const sa = &ctx[a];
                const sb = &ctx[b];
                const ra = groupRank(sa.group);
                const rb = groupRank(sb.group);
                if (ra != rb) return ra < rb;
                const go = std.mem.order(u8, sa.group, sb.group);
                if (go != .eq) return go == .lt;
                if (sa.first_layer != sb.first_layer) return sa.first_layer < sb.first_layer;
                return std.mem.order(u8, sa.first_name, sb.first_name) == .lt;
            }
        }.less);

        const tmp_to_final = try self.allocator.alloc(usize, n_shards);
        defer self.allocator.free(tmp_to_final);
        const shard_descs = try self.allocator.alloc(ShardDescriptor, n_shards);
        defer {
            for (shard_descs) |sd| self.allocator.free(sd.file);
            self.allocator.free(shard_descs);
        }
        for (shard_order, 0..) |tmp_i, final_i| {
            tmp_to_final[tmp_i] = final_i;
            const fname = if (n_shards == 1)
                try std.fmt.allocPrint(self.allocator, "{s}.safetensors", .{self.opts.stem})
            else
                try std.fmt.allocPrint(self.allocator, "{s}-{d:0>5}-of-{d:0>5}.safetensors", .{ self.opts.stem, final_i + 1, n_shards });
            try self.dir.rename(self.shards.items[tmp_i].tmp_name, self.dir, fname, self.io);
            const ts = &self.shards.items[tmp_i];
            shard_descs[final_i] = .{
                .file = fname,
                .bytes = ts.bytes,
                .data_offset = ts.data_offset,
                .sha256_hex = ts.sha256_hex,
                .group = ts.group,
            };
        }
        self.finished = true;

        // Write `model.safetensors.index.json`.
        const WMFinal = struct { st_name: []const u8, file: []const u8 };
        const wm_final = try self.allocator.alloc(WMFinal, self.weight_map.items.len);
        defer self.allocator.free(wm_final);
        for (self.weight_map.items, 0..) |wm, i| {
            wm_final[i] = .{
                .st_name = wm.st_name,
                .file = shard_descs[tmp_to_final[wm.tmp_shard_idx]].file,
            };
        }
        std.mem.sort(WMFinal, wm_final, {}, struct {
            fn less(_: void, a: WMFinal, b: WMFinal) bool {
                return std.mem.order(u8, a.st_name, b.st_name) == .lt;
            }
        }.less);
        {
            var idx_aw: std.Io.Writer.Allocating = .init(self.allocator);
            defer idx_aw.deinit();
            const iw = &idx_aw.writer;
            try iw.print(
                "{{\n  \"metadata\": {{\n    \"format\": \"fitq\",\n    \"tile_order\": \"{s}\",\n    \"total_size\": {d},\n    \"version\": \"{s}\"\n  }},\n  \"weight_map\": {{\n",
                .{ tile_order, self.total_payload_bytes, self.opts.snapshot },
            );
            for (wm_final, 0..) |wm, i| {
                try iw.writeAll("    ");
                try writeJsonString(iw, wm.st_name);
                try iw.writeAll(": ");
                try writeJsonString(iw, wm.file);
                if (i + 1 < wm_final.len) try iw.writeByte(',');
                try iw.writeByte('\n');
            }
            try iw.writeAll("  }\n}\n");
            const idx_name = try std.fmt.allocPrint(self.allocator, "{s}.safetensors.index.json", .{self.opts.stem});
            defer self.allocator.free(idx_name);
            try self.dir.writeFile(self.io, .{ .sub_path = idx_name, .data = idx_aw.written() });
        }

        // Compute float-free `weights_sha256` from cached per-tensor SHA-256 digests.
        const sorted = try self.allocator.alloc(usize, self.records.items.len);
        defer self.allocator.free(sorted);
        for (sorted, 0..) |*ix, i| ix.* = i;
        std.mem.sort(usize, sorted, self.records.items, struct {
            fn less(ctx: []const TensorEntry, a: usize, b: usize) bool {
                return std.mem.order(u8, ctx[a].name, ctx[b].name) == .lt;
            }
        }.less);

        var tsha_aw: std.Io.Writer.Allocating = .init(self.allocator);
        defer tsha_aw.deinit();
        try tsha_aw.writer.writeByte('{');
        for (sorted, 0..) |ix, pos| {
            if (pos > 0) try tsha_aw.writer.writeByte(',');
            try writeJsonString(&tsha_aw.writer, self.records.items[ix].name);
            try tsha_aw.writer.writeAll(":\"");
            try tsha_aw.writer.writeAll(&self.record_shas.items[ix]);
            try tsha_aw.writer.writeByte('"');
        }
        try tsha_aw.writer.writeByte('}');

        var wsha_aw: std.Io.Writer.Allocating = .init(self.allocator);
        defer wsha_aw.deinit();
        try wsha_aw.writer.writeAll("{\"tensor_sha256\":");
        try wsha_aw.writer.writeAll(tsha_aw.written());
        try wsha_aw.writer.writeAll(",\"tensors\":{");
        for (sorted, 0..) |ix, pos| {
            if (pos > 0) try wsha_aw.writer.writeByte(',');
            try writeJsonString(&wsha_aw.writer, self.records.items[ix].name);
            try wsha_aw.writer.writeByte(':');
            try writeTensorRecordJson(self.allocator, &wsha_aw.writer, &self.records.items[ix], tmp_to_final[self.record_tmp_shards.items[ix]], true);
        }
        try wsha_aw.writer.writeAll("}}");
        var wh = Sha256.init(.{});
        wh.update(wsha_aw.written());
        const weights_sha_hex = hexLower64(wh.finalResult());

        var man_aw: std.Io.Writer.Allocating = .init(self.allocator);
        defer man_aw.deinit();
        const mw = &man_aw.writer;
        try mw.writeAll("{\"format\":\"FITQ\",\"meta\":{");
        if (self.opts.a8_block_size) |a8| {
            try mw.print("\"a8_block_size\":{d},", .{a8});
        }
        try mw.writeAll("\"model\":{\"config_sha256\":\"");
        try mw.writeAll(&self.opts.config_sha256);
        try mw.writeAll("\",\"model_type\":");
        try writeJsonString(mw, self.opts.model_type);
        try mw.writeAll("},\"names\":{\"embedding\":");
        try writeJsonString(mw, self.opts.names.embedding);
        try mw.writeAll(",\"experts\":");
        try writeJsonString(mw, self.opts.names.experts);
        try mw.writeAll(",\"head\":");
        try writeJsonString(mw, self.opts.names.head);
        try mw.writeAll(",\"layers\":");
        try writeJsonString(mw, self.opts.names.layers);
        try mw.writeAll("},\"partial\":null,\"shards\":[");
        for (shard_descs, 0..) |sd, si| {
            if (si > 0) try mw.writeByte(',');
            try mw.print("{{\"bytes\":{d},\"data_offset\":{d},\"file\":", .{ sd.bytes, sd.data_offset });
            try writeJsonString(mw, sd.file);
            try mw.writeAll(",\"group\":");
            try writeJsonString(mw, sd.group);
            try mw.writeAll(",\"sha256\":\"");
            try mw.writeAll(&sd.sha256_hex);
            try mw.writeAll("\"}");
        }
        try mw.writeAll("],\"signature\":\"");
        const sig_offset = man_aw.written().len;
        try mw.writeAll("0000000000000000000000000000000000000000000000000000000000000000");
        try mw.writeAll("\",\"snapshot\":");
        try writeJsonString(mw, self.opts.snapshot);
        try mw.writeAll(",\"tensor_sha256\":");
        try mw.writeAll(tsha_aw.written());
        try mw.writeAll(",\"weights_sha256\":\"");
        try mw.writeAll(&weights_sha_hex);
        try mw.writeAll("\"},\"tensors\":{");
        for (sorted, 0..) |ix, pos| {
            if (pos > 0) try mw.writeByte(',');
            try writeJsonString(mw, self.records.items[ix].name);
            try mw.writeByte(':');
            try writeTensorRecordJson(self.allocator, mw, &self.records.items[ix], tmp_to_final[self.record_tmp_shards.items[ix]], false);
        }
        try mw.writeAll("},\"tile_order\":\"input_major\",\"version\":2}");

        const man_bytes = man_aw.written();
        var sh = Sha256.init(.{});
        sh.update(man_bytes);
        const sig_hex = hexLower64(sh.finalResult());
        @memcpy(man_bytes[sig_offset .. sig_offset + 64], &sig_hex);
        try self.dir.writeFile(self.io, .{ .sub_path = manifest_filename, .data = man_bytes });

        return .{
            .weights_sha256 = weights_sha_hex,
            .signature = sig_hex,
            .n_shards = n_shards,
            .total_shard_bytes = self.total_shard_bytes,
            .total_payload_bytes = self.total_payload_bytes,
        };
    }
};

/// Writes a complete FITQ 2.0 sharded safetensors checkpoint directory:
/// - `model.safetensors` or `model-0000k-of-0000n.safetensors` (256 B tensor align, 16 KiB shard align)
/// - `model.safetensors.index.json`
/// - `fitq_manifest.json` (canonical ASCII JSON, float-free `weights_sha256`, `signature`)
pub fn writeCheckpoint(
    allocator: Allocator,
    io: Io,
    out_dir: []const u8,
    entries: []const TensorEntry,
    opts: WriteOptions,
) !WriteReceipt {
    if (entries.len == 0) return error.EmptyCheckpoint;
    if (!std.mem.eql(u8, opts.snapshot, "2.0") and !std.mem.eql(u8, opts.snapshot, "2.0-dev")) {
        return error.BadSnapshot;
    }

    // Create output directory and guard against overwriting any non-empty directory.
    try Io.Dir.cwd().createDirPath(io, out_dir);
    var dir = if (std.fs.path.isAbsolute(out_dir))
        try Io.Dir.openDirAbsolute(io, out_dir, .{ .iterate = true })
    else
        try Io.Dir.cwd().openDir(io, out_dir, .{ .iterate = true });
    defer dir.close(io);

    if (!opts.allow_overwrite) {
        var it = dir.iterate();
        if ((try it.next(io)) != null) {
            return error.RefuseOverwrite;
        }
    }

    // Validate entries and compute sorted index order.
    const sorted = try allocator.alloc(usize, entries.len);
    defer allocator.free(sorted);
    for (sorted, 0..) |*ix, i| {
        ix.* = i;
        const e = &entries[i];
        if ((e.kind == .@"packed" or e.kind == .packedrow) and
            (e.code == null or !isNormalPositiveF32(e.unit_bits)))
        {
            return error.InvalidPackedEntry;
        }
        for (e.parts) |p| {
            const esz = dtypeByteSize(p.dtype) orelse return error.UnsupportedDType;
            var numel: usize = 1;
            for (p.shape) |d| numel = std.math.mul(usize, numel, d) catch return error.InvalidPartSize;
            if (numel * esz != p.bytes.len) return error.InvalidPartSize;
        }
    }
    std.mem.sort(usize, sorted, entries, struct {
        fn less(ctx: []const TensorEntry, a: usize, b: usize) bool {
            return std.mem.order(u8, ctx[a].name, ctx[b].name) == .lt;
        }
    }.less);

    // Deterministic shard binning.
    var shard_plans: std.ArrayList(ShardPlan) = .empty;
    defer {
        for (shard_plans.items) |*sp| sp.entries.deinit(allocator);
        shard_plans.deinit(allocator);
    }
    if (opts.shard_bytes == 0) {
        var sp: ShardPlan = .{ .group = "core", .entries = .empty };
        for (sorted) |ix| try sp.entries.append(allocator, ix);
        try shard_plans.append(allocator, sp);
    } else {
        const binned = try allocator.alloc(usize, entries.len);
        defer allocator.free(binned);
        @memcpy(binned, sorted);
        std.mem.sort(usize, binned, entries, struct {
            fn less(ctx: []const TensorEntry, a: usize, b: usize) bool {
                const ea = &ctx[a];
                const eb = &ctx[b];
                const ra = groupRank(ea.group);
                const rb = groupRank(eb.group);
                if (ra != rb) return ra < rb;
                const go = std.mem.order(u8, ea.group, eb.group);
                if (go != .eq) return go == .lt;
                if (ea.layer != eb.layer) return ea.layer < eb.layer;
                return std.mem.order(u8, ea.name, eb.name) == .lt;
            }
        }.less);
        var cur: ?ShardPlan = null;
        var cur_bytes: u64 = 0;
        for (binned) |ix| {
            const e = &entries[ix];
            var tb: u64 = 0;
            for (e.parts) |p| tb += p.bytes.len;
            const grp = if (opts.split_groups) e.group else "shard";
            if (cur) |*c| {
                const same_grp = !opts.split_groups or std.mem.eql(u8, c.group, grp);
                if (!same_grp or (c.entries.items.len > 0 and cur_bytes + tb > opts.shard_bytes)) {
                    try shard_plans.append(allocator, c.*);
                    cur = .{ .group = grp, .entries = .empty };
                    cur_bytes = 0;
                }
            } else {
                cur = .{ .group = grp, .entries = .empty };
            }
            try cur.?.entries.append(allocator, ix);
            cur_bytes += tb;
        }
        if (cur) |c| try shard_plans.append(allocator, c);
    }

    const n_shards = shard_plans.items.len;
    const entry_shard = try allocator.alloc(usize, entries.len);
    defer allocator.free(entry_shard);
    const shard_descs = try allocator.alloc(ShardDescriptor, n_shards);
    defer {
        for (shard_descs) |sd| allocator.free(sd.file);
        allocator.free(shard_descs);
    }

    const WeightMapEntry = struct { st_name: []const u8, file: []const u8 };
    var weight_map_names: std.ArrayList(WeightMapEntry) = .empty;
    defer weight_map_names.deinit(allocator);
    var total_payload_bytes: u64 = 0;
    var total_shard_bytes: u64 = 0;
    const zero_buf = try allocator.alloc(u8, align_shard);
    defer allocator.free(zero_buf);
    @memset(zero_buf, 0);

    for (shard_plans.items, 0..) |*sp, si| {
        const fname = if (n_shards == 1)
            try std.fmt.allocPrint(allocator, "{s}.safetensors", .{opts.stem})
        else
            try std.fmt.allocPrint(allocator, "{s}-{d:0>5}-of-{d:0>5}.safetensors", .{ opts.stem, si + 1, n_shards });

        var raw_parts: std.ArrayList(PartData) = .empty;
        defer raw_parts.deinit(allocator);
        for (sp.entries.items) |ix| {
            entry_shard[ix] = si;
            for (entries[ix].parts) |p| try raw_parts.append(allocator, p);
        }

        // 3-bucket deterministic alignment layout (matches fitq/format/safetensors_v2.py).
        var b1: std.ArrayList(PartData) = .empty;
        var b2: std.ArrayList(PartData) = .empty;
        var b3: std.ArrayList(PartData) = .empty;
        defer b1.deinit(allocator);
        defer b2.deinit(allocator);
        defer b3.deinit(allocator);
        for (raw_parts.items) |p| {
            if (p.bytes.len % align_tensor == 0) {
                try b1.append(allocator, p);
            } else if (needsAlign256(p.st_name, p.bytes.len, p.force_align_256)) {
                try b2.append(allocator, p);
            } else {
                try b3.append(allocator, p);
            }
        }
        const byName = struct {
            fn less(_: void, a: PartData, b: PartData) bool {
                return std.mem.order(u8, a.st_name, b.st_name) == .lt;
            }
        }.less;
        std.mem.sort(PartData, b1.items, {}, byName);
        std.mem.sort(PartData, b2.items, {}, byName);
        std.mem.sort(PartData, b3.items, {}, byName);

        var placed: std.ArrayList(PlacedPart) = .empty;
        defer placed.deinit(allocator);
        var pad_names: std.ArrayList([]u8) = .empty;
        defer {
            for (pad_names.items) |pn| allocator.free(pn);
            pad_names.deinit(allocator);
        }
        var pad_shapes: std.ArrayList(*[1]usize) = .empty;
        defer {
            for (pad_shapes.items) |ps| allocator.destroy(ps);
            pad_shapes.deinit(allocator);
        }

        var pos: usize = 0;
        var pad_idx: usize = 0;
        const buckets = [_]struct { items: []const PartData, req_align: bool }{
            .{ .items = b1.items, .req_align = true },
            .{ .items = b2.items, .req_align = true },
            .{ .items = b3.items, .req_align = false },
        };
        for (buckets) |bk| {
            for (bk.items) |p| {
                if (bk.req_align and (pos % align_tensor) != 0) {
                    const pad_n = align_tensor - (pos % align_tensor);
                    const pname = try std.fmt.allocPrint(allocator, "{s}{d}", .{ pad_prefix, pad_idx });
                    pad_idx += 1;
                    try pad_names.append(allocator, pname);
                    const ps = try allocator.create([1]usize);
                    errdefer allocator.destroy(ps);
                    ps.* = .{pad_n};
                    try pad_shapes.append(allocator, ps);
                    try placed.append(allocator, .{
                        .st_name = pname,
                        .dtype = "U8",
                        .shape = ps,
                        .bytes = zero_buf[0..pad_n],
                        .data_start = pos,
                        .data_end = pos + pad_n,
                        .is_pad = true,
                    });
                    pos += pad_n;
                }
                try placed.append(allocator, .{
                    .st_name = p.st_name,
                    .dtype = p.dtype,
                    .shape = p.shape,
                    .bytes = p.bytes,
                    .data_start = pos,
                    .data_end = pos + p.bytes.len,
                    .is_pad = false,
                });
                try weight_map_names.append(allocator, .{ .st_name = p.st_name, .file = fname });
                pos += p.bytes.len;
                total_payload_bytes += p.bytes.len;
            }
        }
        const data_end = pos;

        // Solve fixed-point 16 KiB shard tail padding.
        const hdr0 = try encodePaddedStHeader(allocator, placed.items, opts.snapshot);
        defer allocator.free(hdr0);
        const tot0 = 8 + hdr0.len + data_end;
        var final_hdr: []u8 = undefined;
        var spad_final: usize = 0;
        var shard_pad_shape: [1]usize = .{0};
        var extra_zeros: ?[]u8 = null;
        defer if (extra_zeros) |ez| allocator.free(ez);
        if (tot0 % align_shard == 0) {
            final_hdr = try allocator.dupe(u8, hdr0);
        } else {
            var solved = false;
            var extra_pages: usize = 0;
            outer: while (extra_pages < 3) : (extra_pages += 1) {
                var spad = ((align_shard - (tot0 % align_shard)) % align_shard) + extra_pages * align_shard;
                if (spad == 0) spad = align_shard;
                var iter: usize = 0;
                while (iter < 8) : (iter += 1) {
                    shard_pad_shape[0] = spad;
                    const prev_len = placed.items.len;
                    const zslice = try ensureZeroSlice(allocator, zero_buf, &extra_zeros, spad);
                    try placed.append(allocator, .{
                        .st_name = shard_pad_name,
                        .dtype = "U8",
                        .shape = &shard_pad_shape,
                        .bytes = zslice,
                        .data_start = data_end,
                        .data_end = data_end + spad,
                        .is_pad = true,
                    });
                    const hb = try encodePaddedStHeader(allocator, placed.items, opts.snapshot);
                    const tot = 8 + hb.len + data_end + spad;
                    if (tot % align_shard == 0) {
                        final_hdr = hb;
                        spad_final = spad;
                        solved = true;
                        break :outer;
                    }
                    placed.items.len = prev_len;
                    const rem = (8 + hb.len + data_end) % align_shard;
                    var next = ((align_shard - rem) % align_shard) + extra_pages * align_shard;
                    if (next == 0) next = align_shard;
                    allocator.free(hb);
                    if (next == spad) break;
                    spad = next;
                }
            }
            if (!solved) return error.AlignmentFailed;
        }
        defer allocator.free(final_hdr);

        const data_offset: u64 = 8 + @as(u64, final_hdr.len);
        const total_bytes: u64 = data_offset + @as(u64, data_end) + @as(u64, spad_final);
        std.debug.assert(data_offset % align_tensor == 0);
        std.debug.assert(total_bytes % align_shard == 0);

        const f = try dir.createFile(io, fname, .{});
        defer f.close(io);
        var sha = Sha256.init(.{});
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, @intCast(final_hdr.len), .little);
        try f.writeStreamingAll(io, &len_buf);
        sha.update(&len_buf);
        try f.writeStreamingAll(io, final_hdr);
        sha.update(final_hdr);
        for (placed.items) |pp| {
            var off: usize = 0;
            while (off < pp.bytes.len) {
                const n = @min(pp.bytes.len - off, align_shard);
                const chunk = pp.bytes[off .. off + n];
                try f.writeStreamingAll(io, chunk);
                sha.update(chunk);
                off += n;
            }
        }
        total_shard_bytes += total_bytes;
        shard_descs[si] = .{
            .file = fname,
            .bytes = total_bytes,
            .data_offset = data_offset,
            .sha256_hex = hexLower64(sha.finalResult()),
            .group = sp.group,
        };
    }

    // Write standard Hugging Face `model.safetensors.index.json`.
    std.mem.sort(WeightMapEntry, weight_map_names.items, {}, struct {
        fn less(_: void, a: WeightMapEntry, b: WeightMapEntry) bool {
            return std.mem.order(u8, a.st_name, b.st_name) == .lt;
        }
    }.less);
    {
        var idx_aw: std.Io.Writer.Allocating = .init(allocator);
        defer idx_aw.deinit();
        const iw = &idx_aw.writer;
        try iw.print(
            "{{\n  \"metadata\": {{\n    \"format\": \"fitq\",\n    \"tile_order\": \"{s}\",\n    \"total_size\": {d},\n    \"version\": \"{s}\"\n  }},\n  \"weight_map\": {{\n",
            .{ tile_order, total_payload_bytes, opts.snapshot },
        );
        for (weight_map_names.items, 0..) |wm, i| {
            try iw.writeAll("    ");
            try writeJsonString(iw, wm.st_name);
            try iw.writeAll(": ");
            try writeJsonString(iw, wm.file);
            if (i + 1 < weight_map_names.items.len) try iw.writeByte(',');
            try iw.writeByte('\n');
        }
        try iw.writeAll("  }\n}\n");
        const idx_name = try std.fmt.allocPrint(allocator, "{s}.safetensors.index.json", .{opts.stem});
        defer allocator.free(idx_name);
        try dir.writeFile(io, .{ .sub_path = idx_name, .data = idx_aw.written() });
    }

    // Compute per-tensor SHA-256 and normative float-free `weights_sha256`.
    const tensor_shas = try allocator.alloc([64]u8, entries.len);
    defer allocator.free(tensor_shas);
    for (sorted) |ix| {
        tensor_shas[ix] = try hashTensorParts(allocator, entries[ix].parts);
    }

    var tsha_aw: std.Io.Writer.Allocating = .init(allocator);
    defer tsha_aw.deinit();
    try tsha_aw.writer.writeByte('{');
    for (sorted, 0..) |ix, pos| {
        if (pos > 0) try tsha_aw.writer.writeByte(',');
        try writeJsonString(&tsha_aw.writer, entries[ix].name);
        try tsha_aw.writer.writeAll(":\"");
        try tsha_aw.writer.writeAll(&tensor_shas[ix]);
        try tsha_aw.writer.writeByte('"');
    }
    try tsha_aw.writer.writeByte('}');

    var wsha_aw: std.Io.Writer.Allocating = .init(allocator);
    defer wsha_aw.deinit();
    try wsha_aw.writer.writeAll("{\"tensor_sha256\":");
    try wsha_aw.writer.writeAll(tsha_aw.written());
    try wsha_aw.writer.writeAll(",\"tensors\":{");
    for (sorted, 0..) |ix, pos| {
        if (pos > 0) try wsha_aw.writer.writeByte(',');
        try writeJsonString(&wsha_aw.writer, entries[ix].name);
        try wsha_aw.writer.writeByte(':');
        try writeTensorRecordJson(allocator, &wsha_aw.writer, &entries[ix], entry_shard[ix], true);
    }
    try wsha_aw.writer.writeAll("}}");
    var wh = Sha256.init(.{});
    wh.update(wsha_aw.written());
    const weights_sha_hex = hexLower64(wh.finalResult());

    // Build canonical `fitq_manifest.json` with 64 zeros placeholder for `meta.signature`.
    var man_aw: std.Io.Writer.Allocating = .init(allocator);
    defer man_aw.deinit();
    const mw = &man_aw.writer;
    try mw.writeAll("{\"format\":\"FITQ\",\"meta\":{");
    if (opts.a8_block_size) |a8| {
        try mw.print("\"a8_block_size\":{d},", .{a8});
    }
    try mw.writeAll("\"model\":{\"config_sha256\":\"");
    try mw.writeAll(&opts.config_sha256);
    try mw.writeAll("\",\"model_type\":");
    try writeJsonString(mw, opts.model_type);
    try mw.writeAll("},\"names\":{\"embedding\":");
    try writeJsonString(mw, opts.names.embedding);
    try mw.writeAll(",\"experts\":");
    try writeJsonString(mw, opts.names.experts);
    try mw.writeAll(",\"head\":");
    try writeJsonString(mw, opts.names.head);
    try mw.writeAll(",\"layers\":");
    try writeJsonString(mw, opts.names.layers);
    try mw.writeAll("},\"partial\":null,\"shards\":[");
    for (shard_descs, 0..) |sd, si| {
        if (si > 0) try mw.writeByte(',');
        try mw.print("{{\"bytes\":{d},\"data_offset\":{d},\"file\":", .{ sd.bytes, sd.data_offset });
        try writeJsonString(mw, sd.file);
        try mw.writeAll(",\"group\":");
        try writeJsonString(mw, sd.group);
        try mw.writeAll(",\"sha256\":\"");
        try mw.writeAll(&sd.sha256_hex);
        try mw.writeAll("\"}");
    }
    try mw.writeAll("],\"signature\":\"");
    const sig_offset = man_aw.written().len;
    try mw.writeAll("0000000000000000000000000000000000000000000000000000000000000000");
    try mw.writeAll("\",\"snapshot\":");
    try writeJsonString(mw, opts.snapshot);
    try mw.writeAll(",\"tensor_sha256\":");
    try mw.writeAll(tsha_aw.written());
    try mw.writeAll(",\"weights_sha256\":\"");
    try mw.writeAll(&weights_sha_hex);
    try mw.writeAll("\"},\"tensors\":{");
    for (sorted, 0..) |ix, pos| {
        if (pos > 0) try mw.writeByte(',');
        try writeJsonString(mw, entries[ix].name);
        try mw.writeByte(':');
        try writeTensorRecordJson(allocator, mw, &entries[ix], entry_shard[ix], false);
    }
    try mw.writeAll("},\"tile_order\":\"input_major\",\"version\":2}");

    const man_bytes = man_aw.written();
    var sh = Sha256.init(.{});
    sh.update(man_bytes);
    const sig_hex = hexLower64(sh.finalResult());
    @memcpy(man_bytes[sig_offset .. sig_offset + 64], &sig_hex);
    try dir.writeFile(io, .{ .sub_path = manifest_filename, .data = man_bytes });

    return .{
        .weights_sha256 = weights_sha_hex,
        .signature = sig_hex,
        .n_shards = n_shards,
        .total_shard_bytes = total_shard_bytes,
        .total_payload_bytes = total_payload_bytes,
    };
}

/// Computes the normative float-free `weights_sha256` directly from an entry slice
/// (layout-invariant across single-shard vs multi-shard).
pub fn computeWeightsSha256(allocator: Allocator, entries: []const TensorEntry) ![64]u8 {
    const sorted = try allocator.alloc(usize, entries.len);
    defer allocator.free(sorted);
    for (sorted, 0..) |*ix, i| ix.* = i;
    std.mem.sort(usize, sorted, entries, struct {
        fn less(ctx: []const TensorEntry, a: usize, b: usize) bool {
            return std.mem.order(u8, ctx[a].name, ctx[b].name) == .lt;
        }
    }.less);
    var tsha_aw: std.Io.Writer.Allocating = .init(allocator);
    defer tsha_aw.deinit();
    try tsha_aw.writer.writeByte('{');
    for (sorted, 0..) |ix, pos| {
        if (pos > 0) try tsha_aw.writer.writeByte(',');
        try writeJsonString(&tsha_aw.writer, entries[ix].name);
        try tsha_aw.writer.writeAll(":\"");
        const digest = try hashTensorParts(allocator, entries[ix].parts);
        try tsha_aw.writer.writeAll(&digest);
        try tsha_aw.writer.writeByte('"');
    }
    try tsha_aw.writer.writeByte('}');
    var wsha_aw: std.Io.Writer.Allocating = .init(allocator);
    defer wsha_aw.deinit();
    try wsha_aw.writer.writeAll("{\"tensor_sha256\":");
    try wsha_aw.writer.writeAll(tsha_aw.written());
    try wsha_aw.writer.writeAll(",\"tensors\":{");
    for (sorted, 0..) |ix, pos| {
        if (pos > 0) try wsha_aw.writer.writeByte(',');
        try writeJsonString(&wsha_aw.writer, entries[ix].name);
        try wsha_aw.writer.writeByte(':');
        try writeTensorRecordJson(allocator, &wsha_aw.writer, &entries[ix], 0, true);
    }
    try wsha_aw.writer.writeAll("}}");
    var wh = Sha256.init(.{});
    wh.update(wsha_aw.written());
    return hexLower64(wh.finalResult());
}

/// Renders `config.json` with a compact FITQ 2.0 `quantization_config` pointer injected.
pub fn injectQuantizationConfig(
    allocator: Allocator,
    raw_config: []const u8,
    snapshot: []const u8,
) ![]u8 {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw_config, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.BadConfigJson;
    var root = parsed.value.object;
    var qc: std.json.ObjectMap = .empty;
    defer qc.deinit(allocator);
    try qc.put(allocator, "quant_method", .{ .string = "fitq" });
    try qc.put(allocator, "version", .{ .string = snapshot });
    try qc.put(allocator, "tile_order", .{ .string = tile_order });
    try qc.put(allocator, "manifest", .{ .string = manifest_filename });
    try root.put(allocator, "quantization_config", .{ .object = qc });
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    try std.json.Stringify.value(std.json.Value{ .object = root }, .{ .whitespace = .indent_2 }, &aw.writer);
    try aw.writer.writeByte('\n');
    return aw.toOwnedSlice();
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "all 15 FITQ 2.0 codes pack and unpack tail-biting rings bit-exactly" {
    var prng = std.Random.DefaultPrng.init(0xF172_2000);
    const rng = prng.random();
    for (Code.all) |code| {
        const s = code.spec();
        const n_steps = s.steps();
        const wc, const wf = splitRingWords(n_steps, s.kS_c, s.f_bits);
        try std.testing.expectEqual(@as(usize, s.W), wc + wf);
        try std.testing.expectEqual(@as(usize, s.coarseWords()), wc);
        try std.testing.expectEqual(@as(usize, s.fineWords()), wf);

        // Generate a valid tail-biting state sequence of length n_steps.
        const sym_len = n_steps * @as(usize, s.kS_c);
        var bits: [1024]u1 = undefined;
        for (0..sym_len) |i| bits[i] = rng.int(u1);
        var states: [64]u32 = undefined;
        var fine: [64]u16 = undefined;
        for (0..n_steps) |t| {
            var st: u32 = 0;
            const end_bit = (t + 1) * @as(usize, s.kS_c);
            for (0..@as(usize, s.L)) |bi| {
                const src_pos = (end_bit + sym_len - @as(usize, s.L) + bi) % sym_len;
                st = (st << 1) | bits[src_pos];
            }
            states[t] = st;
            if (s.f_bits > 0) {
                const fmax: u16 = (@as(u16, 1) << @intCast(s.f_bits)) - 1;
                var fv: u16 = 0;
                for (0..4) |lane| fv |= rng.intRangeAtMost(u16, 0, fmax) << @intCast(4 * lane);
                fine[t] = fv;
            }
        }
        var words: [48]u32 = undefined;
        try packTile(code, states[0..n_steps], if (s.f_bits > 0) fine[0..n_steps] else null, words[0..s.W]);
        var tile_bytes: [48 * 4]u8 = undefined;
        for (0..s.W) |i| std.mem.writeInt(u32, tile_bytes[4 * i ..][0..4], words[i], .little);
        var q_out: [256]u8 = undefined;
        try decodeTileBytes(code, tile_bytes[0 .. @as(usize, s.W) * 4], &q_out);

        // Verify against independent reference matching `hix2/src/loader/fitq2.zig`.
        const mask_l: u64 = if (s.L == 32) 0xFFFF_FFFF else (@as(u64, 1) << @intCast(s.L)) - 1;
        for (0..n_steps) |t| {
            const st = states[t];
            try std.testing.expect(@as(u64, st) <= mask_l);
            const ph = t & 3;
            const a = st *% K0[ph];
            const b = st *% K1[ph];
            for (0..@as(usize, s.V)) |v| {
                const qi = v / 4;
                const ei = v % 4;
                const cw: u32 = switch (s.fam) {
                    .v16_lin => (a >> @intCast(2 * qi)) & 0x03030303,
                    .v16_tern => (a -% ((a >> 1) & 0x55555555)) >> @intCast(2 * qi) & 0x03030303,
                    .u4_v8 => if (qi == 0) (a & 0x0F0F0F0F) else ((a >> 4) & 0x0F0F0F0F),
                    .q2_v8, .q2 => nib(if (qi == 0) a else b),
                    .q3 => nib(a) +% (b & 0x0F0F0F0F),
                    .q4 => nib(a) +% nib(b),
                };
                const cv: u8 = @truncate(cw >> @intCast(8 * ei));
                const fv: u8 = if (s.f_bits > 0) @truncate((fine[t] >> @intCast(4 * v)) & 0xF) else 0;
                const expect_q: u8 = @intCast(@as(u16, s.sc) * cv + @as(u16, s.delta) * fv);
                try std.testing.expectEqual(expect_q, q_out[t * @as(usize, s.V) + v]);
                try std.testing.expect(q_out[t * @as(usize, s.V) + v] <= s.maxQ());
            }
        }
        // Verify zero unused bits are enforced on short-ring tails too.
        try checkRingPadBits(code, words[0..s.W], n_steps);
    }
    try std.testing.expect(Code.parse("t2") == null);
    try std.testing.expect(Code.parse("t4") == null);
    try std.testing.expect(Code.parse("plain8") == null);
}

test "short rings with odd coarse/fine tails pack cleanly and refuse dirty pad bits" {
    // fq3 (f_bits=1, kS_c=8, L=32) with n_steps=12 (half-group fine tail)
    // fq5 (f_bits=3, kS_c=8, L=32) with n_steps=12 (half-group fine tail)
    // fq1p75 (f_bits=0, kS_c=7, L=32) with n_steps=8 (56 coarse bits -> 8 pad bits)
    // fq0p75 (V=16, kS_c=12, L=32) with n_steps=4 (48 coarse bits -> 16 pad bits)
    const cases = [_]struct { code: Code, n_steps: usize }{
        .{ .code = .fq3, .n_steps = 12 },
        .{ .code = .fq5, .n_steps = 12 },
        .{ .code = .fq1p75, .n_steps = 8 },
        .{ .code = .fq0p75, .n_steps = 4 },
    };
    var prng = std.Random.DefaultPrng.init(0xBEEF_1234);
    const rng = prng.random();
    for (cases) |tc| {
        const s = tc.code.spec();
        const sym_len = tc.n_steps * @as(usize, s.kS_c);
        var bits: [256]u1 = undefined;
        for (0..sym_len) |i| bits[i] = rng.int(u1);
        var states: [64]u32 = undefined;
        var fine: [64]u16 = undefined;
        for (0..tc.n_steps) |t| {
            var st: u32 = 0;
            const end_bit = (t + 1) * @as(usize, s.kS_c);
            for (0..@as(usize, s.L)) |bi| {
                st = (st << 1) | bits[(end_bit + sym_len - @as(usize, s.L) + bi) % sym_len];
            }
            states[t] = st;
            var fv: u16 = 0;
            if (s.f_bits > 0) {
                const fmax: u16 = (@as(u16, 1) << @intCast(s.f_bits)) - 1;
                for (0..4) |lane| fv |= rng.intRangeAtMost(u16, 0, fmax) << @intCast(4 * lane);
            }
            fine[t] = fv;
        }
        const wc, const wf = splitRingWords(tc.n_steps, s.kS_c, s.f_bits);
        var words: [48]u32 = undefined;
        try packRingWords(tc.code, states[0..tc.n_steps], if (s.f_bits > 0) fine[0..tc.n_steps] else null, words[0 .. wc + wf]);
        var q: [256]u8 = undefined;
        try decodeRingWords(tc.code, words[0 .. wc + wf], tc.n_steps, q[0 .. tc.n_steps * s.V]);
        // Flip one unused pad bit and assert refusal.
        if (32 * wc > sym_len) {
            words[wc - 1] |= 1;
            try std.testing.expectError(error.NonZeroPadBits, checkRingPadBits(tc.code, words[0 .. wc + wf], tc.n_steps));
        } else if (s.f_bits == 1) {
            words[wc + wf - 1] |= 0x10;
            try std.testing.expectError(error.NonZeroPadBits, checkRingPadBits(tc.code, words[0 .. wc + wf], tc.n_steps));
        } else if (s.f_bits == 3) {
            words[wc + wf - 1] |= 0x40;
            try std.testing.expectError(error.NonZeroPadBits, checkRingPadBits(tc.code, words[0 .. wc + wf], tc.n_steps));
        }
    }
}

test "normative FORMAT.md v2 weights_sha256 vector matches bit-for-bit" {
    const alloc = std.testing.allocator;
    const tsha_pre =
        \\{"tensor_sha256":{"L0.in.q":"1111111111111111111111111111111111111111111111111111111111111111","model.layers.0.self_attn.q_proj.weight":"2222222222222222222222222222222222222222222222222222222222222222"},"tensors":{"L0.in.q":{"block":16,"kind":"signs","layer":0,"n":16,"role":"signs","shape":[16]},"model.layers.0.self_attn.q_proj.weight":{"code":"fq0p5","effort":"1x","kind":"packed","layer":0,"role":"attn","rot_in":16,"rot_out":1,"shape":[16,16],"sign_in":"L0.in.q","tile_order":"input_major","unit":"3f40bff2"}}}
    ;
    var h = Sha256.init(.{});
    h.update(tsha_pre);
    try std.testing.expectEqualStrings(
        "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57",
        &hexLower64(h.finalResult()),
    );

    // Also verify writeTensorRecordJson emits identical canonical preimage!
    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    const s_entry: TensorEntry = .{
        .name = "L0.in.q",
        .kind = .signs,
        .layer = 0,
        .role = "signs",
        .shape = &.{16},
        .block = 16,
        .n = 16,
        .parts = &.{},
    };
    const w_entry: TensorEntry = .{
        .name = "model.layers.0.self_attn.q_proj.weight",
        .kind = .@"packed",
        .layer = 0,
        .role = "attn",
        .shape = &.{ 16, 16 },
        .code = .fq0p5,
        .effort = "1x",
        .unit_bits = 0x3F40BFF2,
        .rot_in = 16,
        .rot_out = 1,
        .sign_in = "L0.in.q",
        .parts = &.{},
    };
    try aw.writer.writeAll("{\"tensor_sha256\":{\"L0.in.q\":\"");
    try aw.writer.writeAll("1111111111111111111111111111111111111111111111111111111111111111");
    try aw.writer.writeAll("\",\"model.layers.0.self_attn.q_proj.weight\":\"");
    try aw.writer.writeAll("2222222222222222222222222222222222222222222222222222222222222222");
    try aw.writer.writeAll("\"},\"tensors\":{\"L0.in.q\":");
    try writeTensorRecordJson(alloc, &aw.writer, &s_entry, 0, true);
    try aw.writer.writeAll(",\"model.layers.0.self_attn.q_proj.weight\":");
    try writeTensorRecordJson(alloc, &aw.writer, &w_entry, 0, true);
    try aw.writer.writeAll("}}");
    try std.testing.expectEqualStrings(tsha_pre, aw.written());
}

test "writeCheckpoint preserves single-vs-multi-shard weights_sha256 and alignment invariants" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const rlen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..rlen];

    const signs = try generateSigns(alloc, 42, "L0.in.q", 16);
    defer alloc.free(signs);
    const s_row: [16]f32 = @splat(0.5);
    const streams: [4]u32 = @splat(0);
    const norm: [16]f32 = @splat(1.0);

    const entries = [_]TensorEntry{
        .{
            .name = "L0.in.q",
            .kind = .signs,
            .layer = 0,
            .role = "signs",
            .shape = &.{16},
            .group = "core",
            .block = 16,
            .n = 16,
            .parts = &.{.{
                .logical = "bits",
                .st_name = "L0.in.q.signs",
                .dtype = "U32",
                .shape = &.{1},
                .bytes = std.mem.sliceAsBytes(signs),
            }},
        },
        .{
            .name = "model.layers.0.self_attn.q_proj.weight",
            .kind = .@"packed",
            .layer = 0,
            .role = "attn",
            .shape = &.{ 16, 16 },
            .group = "core",
            .code = .fq0p5,
            .effort = "1x",
            .unit_bits = Code.fq0p5.spec().unit_bits,
            .rot_in = 16,
            .rot_out = 1,
            .sign_in = "L0.in.q",
            .parts = &.{
                .{ .logical = "streams", .st_name = "model.layers.0.self_attn.q_proj.weight.streams", .dtype = "U32", .shape = &.{ 1, 1, 4 }, .bytes = std.mem.sliceAsBytes(&streams) },
                .{ .logical = "s_row", .st_name = "model.layers.0.self_attn.q_proj.weight.s_row", .dtype = "F32", .shape = &.{16}, .bytes = std.mem.sliceAsBytes(&s_row) },
            },
        },
        .{
            .name = "model.layers.0.input_layernorm.weight",
            .kind = .exact,
            .layer = 0,
            .role = "norms",
            .shape = &.{16},
            .group = "native",
            .dtype = "F32",
            .parts = &.{.{ .logical = "data", .st_name = "model.layers.0.input_layernorm.weight", .dtype = "F32", .shape = &.{16}, .bytes = std.mem.sliceAsBytes(&norm) }},
        },
    };

    const dir1 = try std.fs.path.join(alloc, &.{ root, "single" });
    defer alloc.free(dir1);
    const dir2 = try std.fs.path.join(alloc, &.{ root, "sharded" });
    defer alloc.free(dir2);
    const cfg_sha: [64]u8 = @splat('a');
    const names: MetaNames = .{ .embedding = "embed", .experts = "experts", .head = "lm_head", .layers = "model.layers." };

    const r1 = try writeCheckpoint(alloc, io, dir1, &entries, .{ .config_sha256 = cfg_sha, .model_type = "qwen3_5", .names = names, .shard_bytes = 0 });
    const r2 = try writeCheckpoint(alloc, io, dir2, &entries, .{ .config_sha256 = cfg_sha, .model_type = "qwen3_5", .names = names, .shard_bytes = 16 });
    try std.testing.expectEqual(@as(usize, 1), r1.n_shards);
    try std.testing.expect(r2.n_shards >= 2);
    try std.testing.expectEqualStrings(&r1.weights_sha256, &r2.weights_sha256);
    try std.testing.expectEqual(@as(u64, 0), r1.total_shard_bytes % align_shard);
    // Crash-safe overwrite guard (both FITQ and non-FITQ non-empty directories).
    try std.testing.expectError(error.RefuseOverwrite, writeCheckpoint(alloc, io, dir1, &entries, .{ .config_sha256 = cfg_sha, .model_type = "qwen3_5", .names = names, .shard_bytes = 0 }));

    const dir_hf = try std.fs.path.join(alloc, &.{ root, "existing_hf" });
    defer alloc.free(dir_hf);
    try Io.Dir.cwd().createDirPath(io, dir_hf);
    const existing_st = try std.fs.path.join(alloc, &.{ dir_hf, "model.safetensors" });
    defer alloc.free(existing_st);
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = existing_st, .data = "existing" });
    try std.testing.expectError(error.RefuseOverwrite, writeCheckpoint(alloc, io, dir_hf, &entries, .{ .config_sha256 = cfg_sha, .model_type = "qwen3_5", .names = names, .shard_bytes = 0 }));
    const r_ow = try writeCheckpoint(alloc, io, dir_hf, &entries, .{ .config_sha256 = cfg_sha, .model_type = "qwen3_5", .names = names, .shard_bytes = 0, .allow_overwrite = true });
    try std.testing.expectEqual(@as(usize, 1), r_ow.n_shards);
    try std.testing.expectEqualStrings(&r1.weights_sha256, &r_ow.weights_sha256);

    // StreamingWriter produces identical weights_sha256 and flushes multi-shard output incrementally.
    const dir_stream = try std.fs.path.join(alloc, &.{ root, "streamed" });
    defer alloc.free(dir_stream);
    var sw_out = try StreamingWriter.init(alloc, io, dir_stream, .{ .config_sha256 = cfg_sha, .model_type = "qwen3_5", .names = names, .shard_bytes = 16 });
    defer sw_out.deinit();
    for (entries) |e| try sw_out.addEntry(e);
    try std.testing.expect(sw_out.shards.items.len >= 1);
    const rs = try sw_out.finish();
    try std.testing.expectEqual(r2.n_shards, rs.n_shards);
    try std.testing.expectEqualStrings(&r1.weights_sha256, &rs.weights_sha256);
    try std.testing.expectEqual(@as(u64, 0), rs.total_shard_bytes % align_shard);
}

test "padding shapes stay valid across many alignment gaps (no dangling ArrayList pointers)" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const rlen = try tmp.dir.realPath(io, &pbuf);
    const root = pbuf[0..rlen];

    var arena: std.heap.ArenaAllocator = .init(alloc);
    defer arena.deinit();
    const aa = arena.allocator();

    const n_gaps: usize = 64;
    const entries = try aa.alloc(TensorEntry, n_gaps);
    const one_byte = [_]u8{42};
    const one_shape = [_]usize{1};
    for (0..n_gaps) |i| {
        const nm = try std.fmt.allocPrint(aa, "model.layers.{d}.s_row", .{i});
        const parts = try aa.alloc(PartData, 1);
        parts[0] = .{
            .logical = "data",
            .st_name = nm,
            .dtype = "U8",
            .shape = &one_shape,
            .bytes = &one_byte,
            .force_align_256 = true,
        };
        entries[i] = .{
            .name = nm,
            .kind = .exact,
            .layer = @intCast(i),
            .role = "norms",
            .shape = &one_shape,
            .group = "core",
            .dtype = "U8",
            .parts = parts,
        };
    }

    const cfg_sha: [64]u8 = @splat('b');
    const names: MetaNames = .{ .embedding = "embed", .experts = "experts", .head = "lm_head", .layers = "model.layers." };

    const dirs = [_][]const u8{
        try std.fs.path.join(alloc, &.{ root, "wc_gaps" }),
        try std.fs.path.join(alloc, &.{ root, "sw_gaps" }),
    };
    defer alloc.free(dirs[0]);
    defer alloc.free(dirs[1]);

    _ = try writeCheckpoint(alloc, io, dirs[0], entries, .{ .config_sha256 = cfg_sha, .model_type = "qwen3_5", .names = names, .shard_bytes = 0 });
    var sw_out = try StreamingWriter.init(alloc, io, dirs[1], .{ .config_sha256 = cfg_sha, .model_type = "qwen3_5", .names = names, .shard_bytes = 0 });
    defer sw_out.deinit();
    for (entries) |e| try sw_out.addEntry(e);
    _ = try sw_out.finish();

    for (dirs) |d| {
        const sp = try std.fs.path.join(alloc, &.{ d, "model.safetensors" });
        defer alloc.free(sp);
        const bytes = try Io.Dir.cwd().readFileAlloc(io, sp, alloc, .limited(1024 * 1024));
        defer alloc.free(bytes);
        const hlen = std.mem.readInt(u64, bytes[0..8], .little);
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, bytes[8 .. 8 + hlen], .{});
        defer parsed.deinit();
        var pad_seen: usize = 0;
        var it = parsed.value.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            const obj = kv.value_ptr.object;
            const offs = obj.get("data_offsets").?.array.items;
            const start: usize = @intCast(offs[0].integer);
            const end: usize = @intCast(offs[1].integer);
            const shape = obj.get("shape").?.array.items;
            const sh0: usize = @intCast(shape[0].integer);
            try std.testing.expectEqual(end - start, sh0);
            if (std.mem.startsWith(u8, kv.key_ptr.*, pad_prefix)) {
                pad_seen += 1;
                try std.testing.expectEqual(@as(usize, 255), sh0);
            } else if (!std.mem.eql(u8, kv.key_ptr.*, shard_pad_name)) {
                try std.testing.expectEqual(@as(usize, 0), start % align_tensor);
            }
        }
        try std.testing.expectEqual(n_gaps - 1, pad_seen);
    }
}

test "ensureZeroSlice grows cleanly for extra tail-padding pages (> align_shard)" {
    const alloc = std.testing.allocator;
    const base_zeros = try alloc.alloc(u8, align_shard);
    defer alloc.free(base_zeros);
    @memset(base_zeros, 0);
    var extra_zeros: ?[]u8 = null;
    defer if (extra_zeros) |ez| alloc.free(ez);

    const s0 = try ensureZeroSlice(alloc, base_zeros, &extra_zeros, align_shard);
    try std.testing.expectEqual(align_shard, s0.len);
    try std.testing.expect(extra_zeros == null);

    const s1 = try ensureZeroSlice(alloc, base_zeros, &extra_zeros, align_shard + 256);
    try std.testing.expectEqual(align_shard + 256, s1.len);
    for (s1) |b| try std.testing.expectEqual(@as(u8, 0), b);

    const s2 = try ensureZeroSlice(alloc, base_zeros, &extra_zeros, 2 * align_shard + 512);
    try std.testing.expectEqual(2 * align_shard + 512, s2.len);
    for (s2) |b| try std.testing.expectEqual(@as(u8, 0), b);
}
