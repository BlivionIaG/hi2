const std = @import("std");
const util = @import("util");
const hi2 = @import("../../loader/hi2_repack.zig");
const cfg = @import("config.zig").Inkling2Config;

pub const ErrorStats = util.common.ErrorStats;
pub const compareF32 = util.common.compareF32;
pub const compareF16 = util.common.compareF16;
pub const compareF32VsF64 = util.common.compareF32VsF64;
pub const f16BitsToF64 = util.common.f16BitsToF64;
pub const roundF16 = util.common.roundF16;
pub const f64ToF16Bits = util.common.f64ToF16Bits;

pub fn splitmix64(seed: u64, idx: u64) u64 {
    return util.common.splitmix64(seed +% idx *% util.common.SPLITMIX_GAMMA);
}

pub fn detF32(seed: u64, idx: usize, step: f32) f32 {
    const u = splitmix64(seed, @intCast(idx));
    const centered: i32 = @as(i32, @intCast(u & 0xFF)) - 128;
    return @as(f32, @floatFromInt(centered)) * step;
}

pub fn detF16Bits(seed: u64, idx: usize, step: f32) u16 {
    return @bitCast(@as(f16, @floatCast(detF32(seed, idx, step))));
}

pub const ExpertRaw = struct {
    allocator: std.mem.Allocator,
    w13_codes: []u32,
    w13_off: []u32,
    w13_rscale: []u16,
    w13_nbits: []u8,
    w13_cscale: []u16,
    w2_codes: []u32,
    w2_off: []u32,
    w2_rscale: []u16,
    w2_nbits: []u8,
    w2_cscale: []u16,
    cb2: [4]u16,
    cb3: [8]u16,
    cb4: [16]u16,

    pub fn deinit(self: *ExpertRaw) void {
        self.allocator.free(self.w13_codes);
        self.allocator.free(self.w13_off);
        self.allocator.free(self.w13_rscale);
        self.allocator.free(self.w13_nbits);
        self.allocator.free(self.w13_cscale);
        self.allocator.free(self.w2_codes);
        self.allocator.free(self.w2_off);
        self.allocator.free(self.w2_rscale);
        self.allocator.free(self.w2_nbits);
        self.allocator.free(self.w2_cscale);
    }

    pub fn asW13(self: *const ExpertRaw) hi2.RawHi2Tensor {
        return .{
            .r_total = 2 * cfg.intermediate_size,
            .k_pad = cfg.hidden_size,
            .codes = self.w13_codes,
            .code_off = self.w13_off,
            .row_scale = self.w13_rscale,
            .row_nbits = self.w13_nbits,
            .col_scale = self.w13_cscale,
            .cb2 = self.cb2,
            .cb3 = self.cb3,
            .cb4 = self.cb4,
        };
    }

    pub fn asW2(self: *const ExpertRaw) hi2.RawHi2Tensor {
        return .{
            .r_total = cfg.hidden_size,
            .k_pad = cfg.intermediate_size,
            .codes = self.w2_codes,
            .code_off = self.w2_off,
            .row_scale = self.w2_rscale,
            .row_nbits = self.w2_nbits,
            .col_scale = self.w2_cscale,
            .cb2 = self.cb2,
            .cb3 = self.cb3,
            .cb4 = self.cb4,
        };
    }
};

pub fn buildSynthHi2Matrix(
    allocator: std.mem.Allocator,
    rows: u32,
    cols: u32,
    seed: u64,
    codes_out: *[]u32,
    off_out: *[]u32,
    rscale_out: *[]u16,
    nbits_out: *[]u8,
    cscale_out: *[]u16,
) !void {
    const offs = try allocator.alloc(u32, rows + 1);
    errdefer allocator.free(offs);
    const rscales = try allocator.alloc(u16, rows);
    errdefer allocator.free(rscales);
    const nbits = try allocator.alloc(u8, rows);
    errdefer allocator.free(nbits);
    const cscales = try allocator.alloc(u16, cols);
    errdefer allocator.free(cscales);

    var total_words: usize = 0;
    for (0..rows) |r| {
        const mod7 = (r +% @as(usize, @intCast(seed & 0xFF))) % 7;
        const nb: u8 = if (mod7 < 4) 3 else if (mod7 < 6) 4 else 2;
        nbits[r] = nb;
        offs[r] = @intCast(total_words);
        total_words += try hi2.rowWordsV4(cols, nb);
        const s_val: f32 = 1.0 / 64.0 + detF32(seed +% 11, r, 1.0 / 4096.0);
        rscales[r] = @bitCast(@as(f16, @floatCast(s_val)));
    }
    offs[rows] = @intCast(total_words);

    for (0..cols) |c| {
        const cs: f32 = 1.0 + detF32(seed +% 23, c, 1.0 / 1024.0);
        cscales[c] = @bitCast(@as(f16, @floatCast(cs)));
    }

    const codes = try allocator.alloc(u32, total_words);
    errdefer allocator.free(codes);
    const row_codes = try allocator.alloc(u8, cols);
    defer allocator.free(row_codes);

    for (0..rows) |r| {
        const nb = nbits[r];
        const mask: u64 = (@as(u64, 1) << @intCast(nb)) - 1;
        for (0..cols) |c| {
            const h = splitmix64(seed +% @as(u64, r) *% 131, @intCast(c));
            row_codes[c] = @intCast(h & mask);
        }
        try hi2.packCodesV4(row_codes, nb, codes[offs[r]..offs[r + 1]]);
    }

    codes_out.* = codes;
    off_out.* = offs;
    rscale_out.* = rscales;
    nbits_out.* = nbits;
    cscale_out.* = cscales;
}
