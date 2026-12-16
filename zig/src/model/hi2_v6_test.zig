const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const hi2_v5_test = @import("hi2_v5_test.zig");
const hi2_v6 = @import("../loader/hi2_v6.zig");
const hi2_blob = @import("../loader/hi2_blob.zig");
const util = @import("util");

const xs32 = util.common.xs32;

const Hix2V6UnrotOut128Args = extern struct {
    in_va: u64,
    out_va: u64,
    row_scale_va: u64,
    m_tokens: u32,
    n_cols: u32,
    row_off: u32,
    seed: u32,
    is_f32: u32,
    out_stride: u32,
};

const Hix2Qwen4MoeSwigluFwhtV6Args = abi.Hix2Qwen4MoeSwigluFwhtV6Args;

comptime {
    if (@sizeOf(Hix2V6UnrotOut128Args) != 48) @compileError("Hix2V6UnrotOut128Args must be 48B");
    if (@sizeOf(Hix2Qwen4MoeSwigluFwhtV6Args) != 112) @compileError("Hix2Qwen4MoeSwigluFwhtV6Args must be 112B");
}

pub const Hi2V6Kernels = struct {
    gemv_a8: hal.KernelDesc,
    gemv_a8_cta_sk4: hal.KernelDesc,
    gemv_a8_smallk: hal.KernelDesc,
    gemv_a8_m4: hal.KernelDesc,
    gemv_a8_m6: hal.KernelDesc,
    gemv_a8_m8: hal.KernelDesc,
    gemv_a8_grouped: hal.KernelDesc,
    gemm_a8: hal.KernelDesc,
    gemm_a8_bm16: hal.KernelDesc,
    gemm_a8_bm64: hal.KernelDesc,
    gemm_a8_bm64_bn128: hal.KernelDesc,
    gemm_a8_bm64_bn128_plain8: hal.KernelDesc,
    gemm_a8_splitk: hal.KernelDesc,
    gemm_a8_bm16_splitk: hal.KernelDesc,
    gemm_a8_bm64_splitk: hal.KernelDesc,
    splitk_reduce: hal.KernelDesc,
    mul_row_scale: hal.KernelDesc,
    unrot_out_128: hal.KernelDesc,
    unrot_out_128_moe: hal.KernelDesc,
    moe_group_small_m: hal.KernelDesc,
    moe_unrot_swiglu_fwht_i8: hal.KernelDesc,
    moe_unrot_swiglu_fwht_v6_i8: hal.KernelDesc,
};

pub fn loadHi2V6Kernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !Hi2V6Kernels {
    const v6_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v6.hsaco");
    const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_moe.hsaco");
    return .{
        .gemv_a8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8"),
        .gemv_a8_cta_sk4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cta_sk4"),
        .gemv_a8_smallk = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_smallk"),
        .gemv_a8_m4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m4"),
        .gemv_a8_m6 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m6"),
        .gemv_a8_m8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m8"),
        .gemv_a8_grouped = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_grouped"),
        .gemm_a8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8"),
        .gemm_a8_bm16 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm16"),
        .gemm_a8_bm64 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64"),
        .gemm_a8_bm64_bn128 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128"),
        .gemm_a8_bm64_bn128_plain8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_plain8"),
        .gemm_a8_splitk = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_splitk"),
        .gemm_a8_bm16_splitk = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm16_splitk"),
        .gemm_a8_bm64_splitk = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_splitk"),
        .splitk_reduce = try device.getKernel(v6_mod, "hix2_v6_splitk_reduce"),
        .mul_row_scale = try device.getKernel(v6_mod, "hix2_v6_mul_row_scale"),
        .unrot_out_128 = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128"),
        .unrot_out_128_moe = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128_moe"),
        .moe_group_small_m = try device.getKernel(moe_mod, "hix2_qwen4_moe_group_small_m"),
        .moe_unrot_swiglu_fwht_i8 = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_swiglu_fwht_i8"),
        .moe_unrot_swiglu_fwht_v6_i8 = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_swiglu_fwht_v6_i8"),
    };
}

const SynthV6Data = struct {
    allocator: std.mem.Allocator,
    codes: []u32,
    tile_off: []u32,
    tile_cid: []u8,
    row_scale: []f32,
    blk_scale: ?[]u16,
    blk_k: u32,
    blob: []align(64) u8,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,

    fn deinit(self: *SynthV6Data) void {
        if (self.blk_scale) |bs| self.allocator.free(bs);
        self.allocator.free(self.codes);
        self.allocator.free(self.tile_off);
        self.allocator.free(self.tile_cid);
        self.allocator.free(self.row_scale);
        self.allocator.free(self.blob);
    }
};

fn buildSynthV6Slices(
    allocator: std.mem.Allocator,
    num_slices: u32,
    r_slice: u32,
    k_cols: u32,
    cid_pattern: []const u8,
    rot_in: u16,
    rot_out: u16,
    outer_svh: bool,
    custom_cb3: bool,
    blk_k: u32,
    seed: u32,
) !SynthV6Data {
    var rng = seed;
    const n_rt = r_slice / hi2_v6.TILE_H_V6;
    const n_kt = k_cols / hi2_v6.TILE_W_V6;
    const n_tiles = @as(usize, num_slices) * n_rt * n_kt;

    const tile_cid = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(tile_cid);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);

    var cur_w: u32 = 0;
    for (0..n_tiles) |ti| {
        const cid = cid_pattern[ti % cid_pattern.len];
        const spec = try hi2_v6.codeSpec(cid);
        tile_cid[ti] = cid;
        tile_off[ti] = cur_w;
        cur_w += spec.n_words;
    }
    tile_off[n_tiles] = cur_w;

    const codes = try allocator.alloc(u32, cur_w);
    errdefer allocator.free(codes);
    for (0..n_tiles) |ti| {
        const cid = tile_cid[ti];
        const w0 = tile_off[ti];
        const w1 = tile_off[ti + 1];
        if (cid == hi2_v6.PLAIN8_CODE_ID) {
            for (w0..w1) |wi| {
                var pw: u32 = 0;
                for (0..4) |bi| {
                    const sv: i8 = @intCast(@as(i32, @intCast(xs32(&rng) % 121)) - 60);
                    pw |= @as(u32, @as(u8, @bitCast(sv))) << @intCast(bi * 8);
                }
                codes[wi] = pw;
            }
        } else if (cid == hi2_v6.PLAIN6_CODE_ID) {
            for (0..16) |r| {
                var u: [4]u32 = undefined;
                for (0..4) |p| {
                    var packed_u: u32 = 0;
                    for (0..4) |bi| {
                        const qv: u32 = (xs32(&rng) % 63) + 1; // [1..63], avoids 0 (-32 sentinel)
                        packed_u |= qv << @intCast(bi * 8);
                    }
                    u[p] = packed_u;
                }
                codes[w0 + r * 3 + 0] = u[0] | ((u[1] & 0x03030303) << 6);
                codes[w0 + r * 3 + 1] = ((u[1] >> 2) & 0x0F0F0F0F) | ((u[2] & 0x0F0F0F0F) << 4);
                codes[w0 + r * 3 + 2] = ((u[2] >> 4) & 0x03030303) | (u[3] << 2);
            }
        } else if (cid == hi2_v6.PLAIN7_CODE_ID) {
            for (0..8) |g| {
                var u: [8]u32 = undefined;
                for (0..8) |p| {
                    var packed_u: u32 = 0;
                    for (0..4) |bi| {
                        const qv: u32 = (xs32(&rng) % 127) + 1; // [1..127], avoids 0 (-64 sentinel)
                        packed_u |= qv << @intCast(bi * 8);
                    }
                    u[p] = packed_u;
                }
                const b = w0 + g * 7;
                codes[b + 0] = u[0] | ((u[1] & 0x01010101) << 7);
                codes[b + 1] = ((u[1] >> 1) & 0x3F3F3F3F) | ((u[2] & 0x03030303) << 6);
                codes[b + 2] = ((u[2] >> 2) & 0x1F1F1F1F) | ((u[3] & 0x07070707) << 5);
                codes[b + 3] = ((u[3] >> 3) & 0x0F0F0F0F) | ((u[4] & 0x0F0F0F0F) << 4);
                codes[b + 4] = ((u[4] >> 4) & 0x07070707) | ((u[5] & 0x1F1F1F1F) << 3);
                codes[b + 5] = ((u[5] >> 5) & 0x03030303) | ((u[6] & 0x3F3F3F3F) << 2);
                codes[b + 6] = ((u[6] >> 6) & 0x01010101) | (u[7] << 1);
            }
        } else {
            for (w0..w1) |wi| codes[wi] = xs32(&rng);
        }
    }

    const row_scale = try allocator.alloc(f32, @as(usize, num_slices) * r_slice);
    errdefer allocator.free(row_scale);
    for (row_scale, 0..) |*rs, ri| {
        const mag = @as(f32, @floatFromInt((xs32(&rng) % 70) + 15)) * 0.0005;
        rs.* = if ((ri & 1) == 1) -mag else mag;
    }

    const cb3_a_opt: ?[8]i8 = if (custom_cb3) .{ -45, -24, -12, -4, 4, 12, 24, 45 } else null;
    const cb3_b_opt: ?[8]i8 = if (custom_cb3) .{ -25, -13, -6, -2, 2, 6, 13, 25 } else null;

    const blk_scale_opt: ?[]u16 = if (blk_k > 0) blk: {
        const n_blk = k_cols / blk_k;
        const bs = try allocator.alloc(u16, @as(usize, num_slices) * r_slice * n_blk);
        for (bs) |*v| {
            const fv: f16 = @floatCast(0.35 + 0.15 * @as(f64, @floatFromInt(xs32(&rng) % 9)));
            v.* = @bitCast(fv);
        }
        break :blk bs;
    } else null;
    errdefer if (blk_scale_opt) |bs| allocator.free(bs);

    const blob = try hi2_v6.buildHi2V6Blob(allocator, .{
        .num_slices = num_slices,
        .r_slice = r_slice,
        .k_pad = k_cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .cb3_a = if (cb3_a_opt) |*p| p else null,
        .cb3_b = if (cb3_b_opt) |*p| p else null,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .outer_svh = outer_svh,
        .col_seed = hi2_v6.SEED_COL,
        .row_seed = hi2_v6.SEED_ROW_V6,
        .col_off = 0,
        .row_off = 0,
        .blk_scale = blk_scale_opt,
        .blk_k = blk_k,
    });
    errdefer allocator.free(blob);

    return .{
        .allocator = allocator,
        .codes = codes,
        .tile_off = tile_off,
        .tile_cid = tile_cid,
        .row_scale = row_scale,
        .blk_scale = blk_scale_opt,
        .blk_k = blk_k,
        .blob = blob,
        .cb3_a = cb3_a_opt,
        .cb3_b = cb3_b_opt,
    };
}

fn fillRandF16(buf: []u16, seed: u32) void {
    var rng = seed;
    for (buf) |*dst| {
        const v: i32 = @as(i32, @intCast(xs32(&rng) % 2001)) - 1000;
        dst.* = @bitCast(@as(f16, @floatFromInt(v)) * 0.0025);
    }
}

fn runV6DenseCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k5: hi2_v5_test.Hi2V5Kernels,
    k6: Hi2V6Kernels,
    arena: *arena_mod.VramArena,
    label: []const u8,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cid_pattern: []const u8,
    rot_out: u16,
    outer_svh: bool,
    custom_cb3: bool,
    blk_k: u32,
    mode: enum { gemv, gemv_cta_sk4, gemv_smallk, gemv_m4, gemv_m6, gemv_m8, gemm16, gemm32, gemm64, gemm64_bn128, gemm16_sk, gemm32_sk, gemm64_sk },
    out_f32: bool,
    out: *std.Io.Writer,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);
    var synth = try buildSynthV6Slices(
        allocator,
        1,
        r_total,
        k_cols,
        cid_pattern,
        128,
        rot_out,
        outer_svh,
        custom_cb3,
        blk_k,
        0x5151_0001 ^ r_total ^ m_tokens ^ blk_k,
    );
    defer synth.deinit();

    const blob_dev = try arena.allocUpload(device, synth.blob, 256);
    var desc_host: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(synth.blob, blob_dev.va, &desc_host);
    const desc_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&desc_host), 128);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, 0x7171_2222 ^ m_tokens ^ r_total);
    const x_f32 = try allocator.alloc(f32, x_f16.len);
    defer allocator.free(x_f32);
    for (x_f16, x_f32) |hv, *fv| fv.* = @floatCast(@as(f16, @bitCast(hv)));

    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * 4, 128);
    const elem_bytes: usize = if (out_f32) 4 else 2;
    const out_dev = try arena.alloc(@as(usize, m_tokens) * r_total * elem_bytes, 256);

    const f_args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_dev.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .n_rows = m_tokens,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = k_cols,
        .rot_in = 128,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
    };
    try device.submitKernel(q, k5.fwht_quant_i8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    switch (mode) {
        .gemv => {
            const d_args = abi.Hix2V5GemvA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .desc_va = desc_dev.va,
                .router_ids_va = 0,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .out_stride = r_total,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = if (out_f32) 1 else 0,
                .use_slc = 1,
            };
            try device.submitKernel(q, k6.gemv_a8, .{ (r_total + 15) / 16, m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        },
        .gemv_cta_sk4 => {
            const d_args = abi.Hix2V5GemvA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .desc_va = desc_dev.va,
                .router_ids_va = 0,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .out_stride = r_total,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = if (out_f32) 1 else 0,
                .use_slc = 0,
            };
            try device.submitKernel(q, k6.gemv_a8_cta_sk4, .{ (r_total + 15) / 16, m_tokens, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        },
        .gemv_smallk => {
            const n_rt: u32 = (r_total + 15) / 16;
            const n_kt: u32 = k_cols / 16;
            const gx: u32 = if (n_kt <= 8) (n_rt + 3) / 4 else (n_rt + 1) / 2;
            const d_args = abi.Hix2V5GemvA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .desc_va = desc_dev.va,
                .router_ids_va = 0,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .out_stride = r_total,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = if (out_f32) 1 else 0,
                .use_slc = 0,
            };
            try device.submitKernel(q, k6.gemv_a8_smallk, .{ gx, m_tokens, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        },
        .gemv_m4, .gemv_m6, .gemv_m8 => {
            const tile_m: u32 = switch (mode) {
                .gemv_m4 => 4,
                .gemv_m6 => 6,
                else => 8,
            };
            const kern = switch (mode) {
                .gemv_m4 => k6.gemv_a8_m4,
                .gemv_m6 => k6.gemv_a8_m6,
                else => k6.gemv_a8_m8,
            };
            const d_args = abi.Hix2V5GemvA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .desc_va = desc_dev.va,
                .router_ids_va = 0,
                .out_va = out_dev.va,
                .m_tokens = m_tokens,
                .out_stride = r_total,
                .expert_mod = 1,
                .x_src_div = 1,
                .out_f32 = if (out_f32) 1 else 0,
                .use_slc = 0,
            };
            try device.submitKernel(q, kern, .{ (r_total + 15) / 16, (m_tokens + tile_m - 1) / tile_m, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        },
        .gemm16, .gemm32, .gemm64, .gemm64_bn128, .gemm16_sk, .gemm32_sk, .gemm64_sk => {
            const bm: u32 = switch (mode) {
                .gemm16, .gemm16_sk => 16,
                .gemm64, .gemm64_bn128, .gemm64_sk => 64,
                else => 32,
            };
            const is_sk = (mode == .gemm16_sk or mode == .gemm32_sk or mode == .gemm64_sk);
            const is_bn128 = (mode == .gemm64_bn128);
            const sk: u32 = if (!is_sk) 1 else if (k_cols >= 512) 4 else 2;
            const kern = switch (mode) {
                .gemm16 => k6.gemm_a8_bm16,
                .gemm64 => k6.gemm_a8_bm64,
                .gemm64_bn128 => if ((desc_host[0].flags & abi.HIX2_HI2V6_FLAG_SOA) != 0 and desc_host[0].uniform_cid == 23) k6.gemm_a8_bm64_bn128_plain8 else k6.gemm_a8_bm64_bn128,
                .gemm16_sk => k6.gemm_a8_bm16_splitk,
                .gemm32_sk => k6.gemm_a8_splitk,
                .gemm64_sk => k6.gemm_a8_bm64_splitk,
                else => k6.gemm_a8,
            };
            const part_dev = if (is_sk) try arena.alloc(@as(usize, sk) * m_tokens * r_total * 4, 256) else arena_mod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
            const g_args = abi.Hix2V5GemmA8Args{
                .x_i8_va = x_i8_dev.va,
                .x_sc_va = x_sc_dev.va,
                .sorted_ids_va = 0,
                .cta_info_va = 0,
                .num_ctas_va = 0,
                .descs_va = desc_dev.va,
                .out_va = if (is_sk) part_dev.va else out_dev.va,
                .pairs = m_tokens,
                .x_src_div = 1,
                .out_stride = r_total,
                .expert_mod = 1,
                .out_f32 = if (out_f32) 1 else 0,
                .split_k = if (is_sk) sk else 0,
            };
            const v6_nt: u32 = if (is_bn128) 256 else if (bm == 64 or device.gfxTarget(0) >= 110000) 128 else 64;
            const grid: [3]u32 = if (is_bn128)
                .{ (r_total + 127) / 128, (m_tokens + bm - 1) / bm, sk }
            else
                .{ (m_tokens + bm - 1) / bm, (r_total + 63) / 64, sk };
            try device.submitKernel(q, kern, grid, .{ v6_nt, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            if (is_sk) {
                const apply_rs = (rot_out <= 1) or !outer_svh;
                const red_args = abi.Hix2V5SplitKReduceArgs{
                    .partial_va = part_dev.va,
                    .row_scale_va = if (apply_rs and outer_svh) desc_host[0].row_scale_va else 0,
                    .x_sc_va = x_sc_dev.va,
                    .out_va = out_dev.va,
                    .m_tokens = m_tokens,
                    .r_total = r_total,
                    .out_stride = r_total,
                    .split_k = sk,
                    .out_f32 = if (out_f32) 1 else 0,
                    .pad = 0,
                };
                try device.submitKernel(q, k6.splitk_reduce, .{ (r_total + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&red_args), sig);
                try device.waitSignal(q, sig, 5_000_000_000);
            }
        },
    }

    if (rot_out > 1) {
        const tiles_out = m_tokens * (r_total >> 7);
        const u_args = Hix2V6UnrotOut128Args{
            .in_va = out_dev.va,
            .out_va = out_dev.va,
            .row_scale_va = if (outer_svh) desc_host[0].row_scale_va else 0,
            .m_tokens = m_tokens,
            .n_cols = r_total,
            .row_off = 0,
            .seed = hi2_v6.SEED_ROW_V6,
            .is_f32 = if (out_f32) 1 else 0,
            .out_stride = 0,
        };
        try device.submitKernel(q, k6.unrot_out_128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }

    const ref_a8_f64 = try hi2_v6.evalLinearV6A8SimF64(
        allocator,
        x_f32,
        synth.codes,
        synth.tile_off,
        synth.tile_cid,
        synth.row_scale,
        m_tokens,
        r_total,
        k_cols,
        .{
            .rot_in = 128,
            .rot_out = rot_out,
            .outer_svh = outer_svh,
            .col_seed = hi2_v6.SEED_COL,
            .row_seed = hi2_v6.SEED_ROW_V6,
            .cb3_a = synth.cb3_a,
            .cb3_b = synth.cb3_b,
            .blk_scale = synth.blk_scale,
            .blk_k = synth.blk_k,
        },
    );
    defer allocator.free(ref_a8_f64);

    // Also evaluate the pure FP64 blob weight oracle on the same input to prove
    // end-to-end quantization fidelity stays tight.
    const ref_blob_f64 = try hi2_v6.evalBlobV6F64(allocator, synth.blob, x_f32, m_tokens);
    defer allocator.free(ref_blob_f64);

    if (out_f32) {
        const got = try allocator.alloc(f32, ref_a8_f64.len);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), out_dev);
        const ref = try allocator.alloc(f32, ref_a8_f64.len);
        defer allocator.free(ref);
        const ref_blob = try allocator.alloc(f32, ref_a8_f64.len);
        defer allocator.free(ref_blob);
        for (ref_a8_f64, ref_blob_f64, ref, ref_blob) |v0, v1, *d0, *d1| {
            d0.* = @floatCast(v0);
            d1.* = @floatCast(v1);
        }
        const m_err = util.common.compareF32(got, ref);
        const b_err = util.common.compareF32(got, ref_blob);
        if (m_err.rel_l2 > 1e-3 or b_err.rel_l2 > 2e-2) {
            try out.print("[FAIL] {s}: a8_rel_l2={e:.3} blob_rel_l2={e:.3}\n", .{ label, m_err.rel_l2, b_err.rel_l2 });
            return error.VerificationFailed;
        }
        try out.print("[PASS] {s} (M={d}, R={d}, K={d}, rot_out={d}, svh={any}): a8_rel_l2={e:.3} blob_rel_l2={e:.3}\n", .{
            label, m_tokens, r_total, k_cols, rot_out, outer_svh, m_err.rel_l2, b_err.rel_l2,
        });
    } else {
        const got = try allocator.alloc(u16, ref_a8_f64.len);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), out_dev);
        const ref = try allocator.alloc(u16, ref_a8_f64.len);
        defer allocator.free(ref);
        const ref_blob = try allocator.alloc(u16, ref_a8_f64.len);
        defer allocator.free(ref_blob);
        for (ref_a8_f64, ref_blob_f64, ref, ref_blob) |v0, v1, *d0, *d1| {
            d0.* = @bitCast(@as(f16, @floatCast(v0)));
            d1.* = @bitCast(@as(f16, @floatCast(v1)));
        }
        const m_err = util.common.compareF16(got, ref);
        const b_err = util.common.compareF16(got, ref_blob);
        if (m_err.rel_l2 > 2e-3 or b_err.rel_l2 > 2e-2) {
            try out.print("[FAIL] {s}: a8_rel_l2={e:.3} blob_rel_l2={e:.3}\n", .{ label, m_err.rel_l2, b_err.rel_l2 });
            return error.VerificationFailed;
        }
        try out.print("[PASS] {s} (M={d}, R={d}, K={d}, rot_out={d}, svh={any}): a8_rel_l2={e:.3} blob_rel_l2={e:.3}\n", .{
            label, m_tokens, r_total, k_cols, rot_out, outer_svh, m_err.rel_l2, b_err.rel_l2,
        });
    }
}

fn runV6MoeCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k5: hi2_v5_test.Hi2V5Kernels,
    k6: Hi2V6Kernels,
    arena: *arena_mod.VramArena,
    label: []const u8,
    num_experts: u32,
    m_tokens: u32,
    top_k: u32,
    r_total: u32,
    k_cols: u32,
    x_src_div: u32,
    cid: u8,
    blk_k: u32,
    rot_out: u16,
    outer_svh: bool,
    group_cap_pad: u32,
    mode: enum { gemv, gemv_cta_sk4, gemv_smallk, gemv_grouped, gemm16, gemm32, gemm64, gemm64_bn128 },
    out: *std.Io.Writer,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);
    const cid_pair = [_]u8{ cid, if (cid == 20) @as(u8, 18) else 20 };
    const cid_slice: []const u8 = if (mode == .gemm64_bn128) &cid_pair else &.{cid};
    var synth = try buildSynthV6Slices(
        allocator,
        num_experts,
        r_total,
        k_cols,
        cid_slice,
        128,
        rot_out,
        outer_svh,
        false,
        blk_k,
        0x6060_0000 ^ num_experts ^ m_tokens ^ blk_k ^ rot_out,
    );
    defer synth.deinit();

    const blob_dev = try arena.allocUpload(device, synth.blob, 256);
    const descs_host = try allocator.alloc(abi.Hix2Hi2V6Desc, num_experts);
    defer allocator.free(descs_host);
    try hi2_blob.fillV6DescsFromBlob(synth.blob, blob_dev.va, descs_host);
    const descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(descs_host), 128);

    const pairs: u32 = m_tokens * top_k;
    const x_rows: u32 = if (x_src_div > 1) (pairs / x_src_div) else pairs;

    const router_ids = try allocator.alloc(u32, pairs);
    defer allocator.free(router_ids);
    var rng: u32 = 0x2468_1357 ^ num_experts ^ m_tokens;
    for (router_ids) |*rid| rid.* = xs32(&rng) % num_experts;
    const rids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(router_ids), 128);

    const x_f16 = try allocator.alloc(u16, @as(usize, x_rows) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, 0x3355_7799 ^ num_experts);
    const x_f32 = try allocator.alloc(f32, x_f16.len);
    defer allocator.free(x_f32);
    for (x_f16, x_f32) |hv, *fv| fv.* = @floatCast(@as(f16, @bitCast(hv)));

    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const x_i8_dev = try arena.alloc(@as(usize, x_rows) * k_cols, 256);
    const x_sc_dev = try arena.alloc(@as(usize, x_rows) * 4, 128);
    const out_dev = try arena.alloc(@as(usize, pairs) * r_total * 2, 256);

    const f_args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_dev.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .n_rows = x_rows,
        .x_src_div = 1,
        .expert_mod = num_experts,
        .k_cols = k_cols,
        .rot_in = 128,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
    };
    try device.submitKernel(q, k5.fwht_quant_i8, .{ x_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    if (mode == .gemv) {
        const d_args = abi.Hix2V5GemvA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .desc_va = descs_dev.va,
            .router_ids_va = rids_dev.va,
            .out_va = out_dev.va,
            .m_tokens = pairs,
            .out_stride = r_total,
            .expert_mod = num_experts,
            .x_src_div = x_src_div,
            .out_f32 = 0,
            .use_slc = 1,
        };
        try device.submitKernel(q, k6.gemv_a8, .{ (r_total + 15) / 16, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    } else if (mode == .gemv_cta_sk4) {
        const d_args = abi.Hix2V5GemvA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .desc_va = descs_dev.va,
            .router_ids_va = rids_dev.va,
            .out_va = out_dev.va,
            .m_tokens = pairs,
            .out_stride = r_total,
            .expert_mod = num_experts,
            .x_src_div = x_src_div,
            .out_f32 = 0,
            .use_slc = 1,
        };
        try device.submitKernel(q, k6.gemv_a8_cta_sk4, .{ (r_total + 15) / 16, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    } else if (mode == .gemv_smallk) {
        const n_rt: u32 = (r_total + 15) / 16;
        const n_kt: u32 = k_cols / 16;
        const gx: u32 = if (n_kt <= 8) (n_rt + 3) / 4 else (n_rt + 1) / 2;
        const d_args = abi.Hix2V5GemvA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .desc_va = descs_dev.va,
            .router_ids_va = rids_dev.va,
            .out_va = out_dev.va,
            .m_tokens = pairs,
            .out_stride = r_total,
            .expert_mod = num_experts,
            .x_src_div = x_src_div,
            .out_f32 = 0,
            .use_slc = 1,
        };
        try device.submitKernel(q, k6.gemv_a8_smallk, .{ gx, pairs, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    } else if (mode == .gemv_grouped) {
        const groups_dev = try arena.alloc(@as(usize, pairs) * @sizeOf(abi.Hix2MoeUniqueGroup), 128);
        const num_uniq_dev = try arena.alloc(64, 64);
        const grp_args = abi.Hix2Qwen4MoeGroupSmallMArgs{
            .router_ids_va = rids_dev.va,
            .groups_va = groups_dev.va,
            .num_uniq_va = num_uniq_dev.va,
            .pairs = pairs,
            .top_k = top_k,
            .expert_mod = num_experts,
            .pad = group_cap_pad,
        };
        try device.submitKernel(q, k6.moe_group_small_m, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&grp_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const g_args = abi.Hix2V5GemvA8GroupedArgs{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .desc_va = descs_dev.va,
            .groups_va = groups_dev.va,
            .num_uniq_va = num_uniq_dev.va,
            .out_va = out_dev.va,
            .out_stride = r_total,
            .out_f32 = 0,
            .use_slc = 0,
            .x_is_pid = if (x_src_div == 1) 1 else 0,
        };
        try device.submitKernel(q, k6.gemv_a8_grouped, .{ (r_total + 15) / 16, pairs, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    } else {
        const tile_bm: u32 = switch (mode) {
            .gemm16 => 16,
            .gemm64, .gemm64_bn128 => 64,
            else => 32,
        };
        const max_ctas: usize = @as(usize, num_experts) + @as(usize, pairs);
        const sorted_dev = try arena.alloc(@as(usize, pairs) * 4, 128);
        const cta_info_dev = try arena.alloc(max_ctas * @sizeOf(abi.Hix2MoeCtaInfo), 128);
        const num_ctas_dev = try arena.alloc(64, 64);

        const s_args = abi.Hix2MoeSortTilesArgs{
            .router_ids_va = rids_dev.va,
            .sorted_ids_va = sorted_dev.va,
            .cta_info_va = cta_info_dev.va,
            .num_ctas_va = num_ctas_dev.va,
            .m_tokens = m_tokens,
            .top_k = top_k,
            .expert_mod = num_experts,
            .tile_bm = tile_bm,
        };
        try device.submitKernel(q, k5.sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        var num_ctas_host: [1]u32 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(&num_ctas_host), num_ctas_dev);
        if (num_ctas_host[0] == 0 or num_ctas_host[0] > max_ctas) return error.VerificationFailed;

        const kern = switch (mode) {
            .gemm16 => k6.gemm_a8_bm16,
            .gemm64 => k6.gemm_a8_bm64,
            .gemm64_bn128 => k6.gemm_a8_bm64_bn128,
            else => k6.gemm_a8,
        };
        const g_args = abi.Hix2V5GemmA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .sorted_ids_va = sorted_dev.va,
            .cta_info_va = cta_info_dev.va,
            .num_ctas_va = num_ctas_dev.va,
            .descs_va = descs_dev.va,
            .out_va = out_dev.va,
            .pairs = pairs,
            .x_src_div = x_src_div,
            .out_stride = r_total,
            .expert_mod = num_experts,
            .out_f32 = 0,
            .split_k = 0,
        };
        const is_bn128 = (mode == .gemm64_bn128);
        const v6_nt: u32 = if (is_bn128) 256 else if (tile_bm == 64 or device.gfxTarget(0) >= 110000) 128 else 64;
        const grid: [3]u32 = if (is_bn128)
            .{ (r_total + 127) / 128, num_ctas_host[0], 1 }
        else
            .{ num_ctas_host[0], (r_total + 63) / 64, 1 };
        try device.submitKernel(q, kern, grid, .{ v6_nt, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }

    if (rot_out > 1) {
        const tiles_out = pairs * (r_total >> 7);
        const u_args = abi.Hix2V6MulRowScaleMoeArgs{
            .inout_va = out_dev.va,
            .descs_va = descs_dev.va,
            .router_ids_va = rids_dev.va,
            .pairs = pairs,
            .n_cols = r_total,
            .expert_mod = num_experts,
            ._pad = 0,
        };
        try device.submitKernel(q, k6.unrot_out_128_moe, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }

    const got = try allocator.alloc(u16, @as(usize, pairs) * r_total);
    defer allocator.free(got);
    try arena.copyOut(device, std.mem.sliceAsBytes(got), out_dev);

    const ref = try allocator.alloc(u16, @as(usize, pairs) * r_total);
    defer allocator.free(ref);

    const tiles_per_slice = (r_total / hi2_v6.TILE_H_V6) * (k_cols / hi2_v6.TILE_W_V6);
    const slice_to = try allocator.alloc(u32, tiles_per_slice + 1);
    defer allocator.free(slice_to);

    const bs_per_slice: usize = if (blk_k > 0) @as(usize, r_total) * (k_cols / blk_k) else 0;
    for (0..pairs) |p| {
        const eid = router_ids[p] % num_experts;
        const xrow = p / x_src_div;
        const t0 = eid * tiles_per_slice;
        const w_base = synth.tile_off[t0];
        const w_end = synth.tile_off[t0 + tiles_per_slice];
        for (0..tiles_per_slice + 1) |ti| slice_to[ti] = synth.tile_off[t0 + ti] - w_base;
        const y_f64 = try hi2_v6.evalLinearV6A8SimF64(
            allocator,
            x_f32[xrow * k_cols ..][0..k_cols],
            synth.codes[w_base..w_end],
            slice_to,
            synth.tile_cid[t0..][0..tiles_per_slice],
            synth.row_scale[eid * r_total ..][0..r_total],
            1,
            r_total,
            k_cols,
            .{
                .rot_in = 128,
                .rot_out = rot_out,
                .outer_svh = outer_svh,
                .col_seed = hi2_v6.SEED_COL,
                .row_seed = hi2_v6.SEED_ROW_V6,
                .blk_scale = if (synth.blk_scale) |bs| bs[eid * bs_per_slice ..][0..bs_per_slice] else null,
                .blk_k = synth.blk_k,
            },
        );
        defer allocator.free(y_f64);
        for (y_f64, 0..) |v, ri| {
            ref[p * r_total + ri] = @bitCast(@as(f16, @floatCast(v)));
        }
    }

    const m_err = util.common.compareF16(got, ref);
    if (m_err.rel_l2 > 2e-3) {
        try out.print("[FAIL] {s}: rel_l2={e:.3} max_abs={e:.3}\n", .{ label, m_err.rel_l2, m_err.max_abs });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s} (E={d}, M={d}, top_k={d}, R={d}, K={d}, x_div={d}): rel_l2={e:.3}\n", .{
        label, num_experts, m_tokens, top_k, r_total, k_cols, x_src_div, m_err.rel_l2,
    });
}

fn roundEvenF64(x: f64) f64 {
    const f = @floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1.0;
    if (diff < 0.5) return f;
    const even_test = @rem(f, 2.0);
    return if (even_test == 0.0) f else f + 1.0;
}

fn runV6MoeSwigluFwhtCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k6: Hi2V6Kernels,
    arena: *arena_mod.VramArena,
    label: []const u8,
    num_experts: u32,
    pairs: u32,
    k_cols: u32,
    rot_in: u32,
    rot_out: u32,
    use_v6: bool,
    w2_is_v5: bool,
    apply_w13_rs: bool,
    row_off_gate: u32,
    row_off_up: u32,
    col_off: u32,
    row_seed: u32,
    col_seed: u32,
    out: *std.Io.Writer,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    var rng: u32 = 0x9182_7364 ^ pairs ^ k_cols ^ rot_in ^ col_seed;
    const router_ids = try allocator.alloc(u32, pairs);
    defer allocator.free(router_ids);
    for (router_ids) |*rid| rid.* = xs32(&rng) % num_experts;
    const rids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(router_ids), 128);

    const gu_f16 = try allocator.alloc(u16, @as(usize, pairs) * 2 * k_cols);
    defer allocator.free(gu_f16);
    fillRandF16(gu_f16, 0x4242_1111 ^ k_cols ^ rot_in);
    const gu_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(gu_f16), 256);

    const rs_len: usize = @as(usize, num_experts) * 2 * k_cols;
    const w13_rs = try allocator.alloc(f32, rs_len);
    defer allocator.free(w13_rs);
    for (w13_rs) |*dst| {
        dst.* = @floatCast(0.5 + 0.03 * @as(f64, @floatFromInt(xs32(&rng) % 50)));
    }
    const w13_rs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(w13_rs), 256);

    const ics_len: usize = @as(usize, num_experts) * k_cols;
    const w2_ics = try allocator.alloc(u16, ics_len);
    defer allocator.free(w2_ics);
    for (w2_ics) |*dst| {
        const h: f16 = @floatCast(0.5 + 0.02 * @as(f64, @floatFromInt(xs32(&rng) % 50)));
        dst.* = @bitCast(h);
    }
    const w2_ics_dev = if (w2_is_v5)
        try arena.allocUpload(device, std.mem.sliceAsBytes(w2_ics), 128)
    else
        arena_mod.VramSlice{ .va = 0, .offset = 0, .size = 0 };

    const w13_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, num_experts);
    defer allocator.free(w13_descs);
    @memset(std.mem.sliceAsBytes(w13_descs), 0);
    for (w13_descs, 0..) |*d, e| {
        d.row_scale_va = w13_rs_dev.va + @as(u64, e * 2 * k_cols) * 4;
        d.r_total = 2 * k_cols;
        d.k_cols = k_cols;
        d.rot_in = @intCast(rot_in);
        d.rot_out = @intCast(rot_out);
        d.flags = if (apply_w13_rs) abi.HIX2_HI2V6_FLAG_APPLY_RS else abi.HIX2_HI2V6_FLAG_OUTER_SVH;
        d.col_seed = col_seed;
        d.row_seed = row_seed ^ @as(u32, @intCast(e * 0x101));
    }
    const w13_descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(w13_descs), 128);

    const w2_v5_descs = try allocator.alloc(abi.Hix2Hi2V5Desc, num_experts);
    defer allocator.free(w2_v5_descs);
    @memset(std.mem.sliceAsBytes(w2_v5_descs), 0);
    for (w2_v5_descs, 0..) |*d, e| {
        d.inv_col_scale_va = w2_ics_dev.va + @as(u64, e * k_cols) * 2;
        d.k_cols = k_cols;
        d.rot_in = @intCast(rot_in);
        d.rot_out = 1;
        d.col_off = col_off + @as(u32, @intCast(e * 16));
    }
    const w2_v6_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, num_experts);
    defer allocator.free(w2_v6_descs);
    @memset(std.mem.sliceAsBytes(w2_v6_descs), 0);
    for (w2_v6_descs, 0..) |*d, e| {
        d.k_cols = k_cols;
        d.rot_in = @intCast(rot_in);
        d.rot_out = 1;
        d.col_off = col_off + @as(u32, @intCast(e * 16));
        d.col_seed = col_seed ^ @as(u32, @intCast(e * 0x203));
        d.row_seed = row_seed;
    }
    const w2_descs_dev = if (w2_is_v5)
        try arena.allocUpload(device, std.mem.sliceAsBytes(w2_v5_descs), 128)
    else
        try arena.allocUpload(device, std.mem.sliceAsBytes(w2_v6_descs), 128);

    const out_i8_dev = try arena.alloc(@as(usize, pairs) * k_cols, 256);
    const out_sc_dev = try arena.alloc(@as(usize, pairs) * 4, 128);

    const tiles: u32 = k_cols >> 7;
    const gx: u32 = if (!use_v6 or (tiles <= 4 and rot_in == 128)) blk: {
        const rpc: u32 = if (tiles == 4) 2 else if (tiles == 2) 4 else if (tiles == 1) 8 else 2;
        break :blk (pairs + rpc - 1) / rpc;
    } else pairs;

    if (use_v6) {
        const args = Hix2Qwen4MoeSwigluFwhtV6Args{
            .gu_va = gu_dev.va,
            .w13_descs_va = w13_descs_dev.va,
            .w2_descs_va = w2_descs_dev.va,
            .router_ids_va = rids_dev.va,
            .out_i8_va = out_i8_dev.va,
            .out_sc_va = out_sc_dev.va,
            .pairs = pairs,
            .expert_mod = num_experts,
            .k_cols = k_cols,
            .row_off_gate = row_off_gate,
            .row_off_up = row_off_up,
            .col_off = col_off,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .col_seed = col_seed,
            .row_seed = row_seed,
            .flags = if (w2_is_v5) 1 else 0,
            .pad = 0,
            .sorted_ids_va = 0,
            .num_ctas_va = 0,
        };
        try device.submitKernel(q, k6.moe_unrot_swiglu_fwht_v6_i8, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
    } else {
        const args = abi.Hix2Qwen4MoeSwigluFwhtArgs{
            .gu_va = gu_dev.va,
            .experts_desc_va = w2_descs_dev.va,
            .router_ids_va = rids_dev.va,
            .out_i8_va = out_i8_dev.va,
            .out_sc_va = out_sc_dev.va,
            .pairs = pairs,
            .expert_mod = num_experts,
            .k_cols = k_cols,
            .row_off_gate = row_off_gate,
            .row_off_up = row_off_up,
            .col_off = col_off,
            .rot_out = rot_out,
            .pad = col_seed,
        };
        try device.submitKernel(q, k6.moe_unrot_swiglu_fwht_i8, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
    }
    try device.waitSignal(q, sig, 5_000_000_000);

    const gpu_i8 = try allocator.alloc(i8, @as(usize, pairs) * k_cols);
    defer allocator.free(gpu_i8);
    const gpu_sc = try allocator.alloc(f32, pairs);
    defer allocator.free(gpu_sc);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_i8), out_i8_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sc), out_sc_dev);

    const g_vec = try allocator.alloc(f64, k_cols);
    defer allocator.free(g_vec);
    const u_vec = try allocator.alloc(f64, k_cols);
    defer allocator.free(u_vec);
    const act_vec = try allocator.alloc(f64, k_cols);
    defer allocator.free(act_vec);

    var max_i8_diff: i32 = 0;
    var max_sc_rel: f64 = 0.0;
    for (0..pairs) |p| {
        const eid = router_ids[p] % num_experts;
        for (0..k_cols) |c| {
            g_vec[c] = util.common.f16BitsToF64(gu_f16[p * 2 * k_cols + c]);
            u_vec[c] = util.common.f16BitsToF64(gu_f16[p * 2 * k_cols + k_cols + c]);
        }
        const eff_row_seed = if (use_v6) w13_descs[eid].row_seed else abi.HIX2_SEED_ROW;
        const apply_fused_rs = use_v6 and !apply_w13_rs;
        if (rot_out > 1) {
            hi2_v6.fwhtTileInplaceF64(g_vec, 128);
            hi2_v6.fwhtTileInplaceF64(u_vec, 128);
            for (0..k_cols) |c| {
                const cu: u32 = @intCast(c);
                g_vec[c] *= hi2_v6.pwSgnF64(row_off_gate + cu, eff_row_seed);
                u_vec[c] *= hi2_v6.pwSgnF64(row_off_up + cu, eff_row_seed);
                if (apply_fused_rs) {
                    g_vec[c] *= @floatCast(w13_rs[eid * 2 * k_cols + c]);
                    u_vec[c] *= @floatCast(w13_rs[eid * 2 * k_cols + k_cols + c]);
                }
                g_vec[c] = util.common.roundF16(g_vec[c]);
                u_vec[c] = util.common.roundF16(u_vec[c]);
            }
        } else if (apply_fused_rs) {
            for (0..k_cols) |c| {
                g_vec[c] = util.common.roundF16(g_vec[c] * @as(f64, @floatCast(w13_rs[eid * 2 * k_cols + c])));
                u_vec[c] = util.common.roundF16(u_vec[c] * @as(f64, @floatCast(w13_rs[eid * 2 * k_cols + k_cols + c])));
            }
        }

        const eff_col_off: u32 = if (w2_is_v5) w2_v5_descs[eid].col_off else w2_v6_descs[eid].col_off;
        const eff_col_seed: u32 = if (use_v6 and !w2_is_v5) w2_v6_descs[eid].col_seed else col_seed;
        const eff_rot_in: u16 = if (use_v6) (if (w2_is_v5) w2_v5_descs[eid].rot_in else w2_v6_descs[eid].rot_in) else 128;
        for (0..k_cols) |c| {
            const sig_v = 1.0 / (1.0 + @exp(-g_vec[c]));
            var v = util.common.roundF16((g_vec[c] * sig_v) * u_vec[c]);
            if (w2_is_v5) v *= util.common.f16BitsToF64(w2_ics[eid * k_cols + c]);
            act_vec[c] = v * hi2_v6.pwSgnF64(eff_col_off + @as(u32, @intCast(c)), eff_col_seed);
        }
        hi2_v6.fwhtTileInplaceF64(act_vec, eff_rot_in);

        var amax: f64 = 0.0;
        for (act_vec) |v| amax = @max(amax, @abs(v));
        const sc_ref = amax / 127.0;
        const sc_rel = @abs(@as(f64, @floatCast(gpu_sc[p])) - sc_ref) / @max(sc_ref, 1e-12);
        max_sc_rel = @max(max_sc_rel, sc_rel);
        const inv = if (amax > 0.0) (127.0 / amax) else 0.0;
        for (0..k_cols) |c| {
            const ref_q: i32 = @intFromFloat(std.math.clamp(roundEvenF64(act_vec[c] * inv), -127.0, 127.0));
            const got_q: i32 = gpu_i8[p * k_cols + c];
            max_i8_diff = @max(max_i8_diff, @as(i32, @intCast(@abs(got_q - ref_q))));
        }
    }

    if (max_i8_diff > 1 or max_sc_rel > 2e-3) {
        try out.print("[FAIL] {s}: max_i8_diff={d} sc_rel={e:.3}\n", .{ label, max_i8_diff, max_sc_rel });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s} (pairs={d}, K={d}, rot_in={d}, rot_out={d}): max_i8_diff={d} sc_rel={e:.3}\n", .{
        label, pairs, k_cols, rot_in, rot_out, max_i8_diff, max_sc_rel,
    });
}

pub fn runTestHi2V6Suite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    k5: hi2_v5_test.Hi2V5Kernels,
    arena: *arena_mod.VramArena,
    out: *std.Io.Writer,
) !void {
    const k6 = try loadHi2V6Kernels(allocator, io, device, hsaco_dir);
    try out.print("--- HI2 v6.0 / v6.1 GPU parity tests ---\n", .{});

    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v6_gemv_plain8_m1_f16", 1, 256, 512, &.{23}, 1, true, false, 0, .gemv, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v6_gemv_plain8_m4_f32", 4, 256, 512, &.{23}, 1, true, false, 0, .gemv, true, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v6_gemv_cid9_m1_svh_rot128", 1, 256, 512, &.{9}, 128, true, false, 0, .gemv, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v6_gemv_cid9_m1_nosvh_rot128", 1, 256, 512, &.{9}, 128, false, false, 0, .gemv, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v6_gemv_mixed_cb3_m1", 1, 128, 384, &.{ 9, 23, 12, 16, 22, 32 }, 1, true, true, 0, .gemv, false, out);

    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v6_gemm16_plain8_m16", 16, 256, 512, &.{23}, 1, true, false, 0, .gemm16, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v6_gemm16_mixed_cb3_m16", 16, 128, 384, &.{ 9, 23, 12, 16, 22, 32 }, 128, true, true, 0, .gemm16, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v6_gemm32_cid9_m32_svh_rot128", 32, 256, 512, &.{9}, 128, true, false, 0, .gemm32, false, out);

    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v6_moe_cid9_gemv_decode", 8, 4, 2, 256, 512, 2, 9, 0, 1, true, 1, .gemv, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v6_moe_cid9_gemm16_prefill", 8, 12, 2, 256, 512, 2, 9, 0, 1, true, 1, .gemm16, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v6_moe_cid9_gemm32_prefill", 8, 16, 2, 256, 512, 2, 9, 0, 1, true, 1, .gemm32, out);

    // HI2 v6.1 (per-(row, blk_k) FP16 block scales)
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemv_plain8_m1_blk128_f16", 1, 256, 512, &.{23}, 1, true, false, 128, .gemv, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemv_cid9_m1_blk128_svh_rot128", 1, 256, 512, &.{9}, 128, true, false, 128, .gemv, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemv_cid9_m4_blk256_nosvh_rot128", 4, 256, 512, &.{9}, 128, false, false, 256, .gemv, true, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemv_mixed_cb3_m1_blk128", 1, 128, 384, &.{ 9, 23, 12, 16, 22, 32 }, 1, true, true, 128, .gemv, false, out);

    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm16_plain8_m16_blk128", 16, 256, 512, &.{23}, 1, true, false, 128, .gemm16, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm16_mixed_cb3_m16_blk128", 16, 128, 384, &.{ 9, 23, 12, 16, 22, 32 }, 128, true, true, 128, .gemm16, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm32_cid9_m32_blk128_svh_rot128", 32, 256, 512, &.{9}, 128, true, false, 128, .gemm32, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm32_cid9_m32_blk256", 32, 256, 512, &.{9}, 1, true, false, 256, .gemm32, false, out);

    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid9_gemv_decode_blk128", 8, 4, 2, 256, 512, 2, 9, 128, 1, true, 1, .gemv, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid9_gemm16_prefill_blk128", 8, 12, 2, 256, 512, 2, 9, 128, 1, true, 1, .gemm16, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid9_gemm32_prefill_blk128", 8, 16, 2, 256, 512, 2, 9, 128, 1, true, 1, .gemm32, out);

    // HI2 v6.1 cid=20 / cid=18 SWAR, single-block epilogue (K=128), smallk, m4/m6/m8, bm64, split-k, and grouped MoE
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_cid20_gemv_k128_blk128", 1, 128, 128, &.{20}, 1, true, false, 128, .gemv, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_cid18_gemv_k256_blk128", 1, 128, 256, &.{18}, 1, true, false, 128, .gemv, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_cid20_cid18_gemv_k2560_blk128", 1, 256, 2560, &.{ 20, 18 }, 1, true, false, 128, .gemv, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_cta_sk4_cid20_cid18_k2560_blk128", 1, 256, 2560, &.{ 20, 18 }, 128, true, false, 128, .gemv_cta_sk4, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_smallk_cid20_k128_blk128", 1, 128, 128, &.{20}, 1, true, false, 128, .gemv_smallk, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_smallk_cid18_k256_blk128", 1, 128, 256, &.{18}, 1, true, false, 128, .gemv_smallk, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_m4_cid20_cid18_m3_k2560_blk128", 3, 256, 2560, &.{ 20, 18 }, 128, true, false, 128, .gemv_m4, true, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_m4_cid20_m5_k128_blk128", 5, 128, 128, &.{20}, 1, true, false, 128, .gemv_m4, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_m4_cid18_m8_k2560_blk128", 8, 256, 2560, &.{18}, 1, true, false, 128, .gemv_m4, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_m6_cid20_m5_k128_blk128", 5, 128, 128, &.{20}, 1, true, false, 128, .gemv_m6, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_m6_cid20_cid18_m6_svh_rot128", 6, 256, 2560, &.{ 20, 18 }, 128, true, false, 128, .gemv_m6, true, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_m8_cid18_m8_k2560_blk128", 8, 256, 2560, &.{18}, 1, true, false, 128, .gemv_m8, false, out);

    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm32_cid20_cid18_m32_blk128", 32, 256, 2560, &.{ 20, 18 }, 128, true, false, 128, .gemm32, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm64_cid20_cid18_m64_blk128", 64, 256, 2560, &.{ 20, 18 }, 1, true, false, 128, .gemm64, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm64_cid9_m96_svh_rot128", 96, 256, 512, &.{9}, 128, true, false, 128, .gemm64, true, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm16_sk_cid20_m12_k2560", 12, 256, 2560, &.{20}, 1, true, false, 128, .gemm16_sk, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm32_sk_cid9_m24_svh_rot128", 24, 256, 512, &.{9}, 128, true, false, 128, .gemm32_sk, true, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm64_sk_cid20_cid18_m64_k2560", 64, 256, 2560, &.{ 20, 18 }, 128, true, false, 128, .gemm64_sk, false, out);

    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid20_cta_sk4_w13_k2560", 8, 1, 4, 256, 2560, 4, 20, 128, 1, true, 1, .gemv_cta_sk4, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid20_smallk_k128", 8, 1, 4, 256, 128, 1, 20, 128, 1, true, 1, .gemv_smallk, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid18_grouped_m4_w13", 4, 4, 4, 256, 2560, 4, 18, 128, 1, true, 1, .gemv_grouped, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid18_grouped_m5_w13_cap6", 4, 5, 4, 256, 2560, 4, 18, 128, 1, true, 2, .gemv_grouped, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid20_grouped_m6_w2_cap6", 4, 6, 4, 256, 128, 1, 20, 128, 128, true, 2, .gemv_grouped, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid20_grouped_m8_w2_cap4", 4, 8, 4, 256, 128, 1, 20, 128, 1, true, 1, .gemv_grouped, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid9_gemm64_prefill_blk128", 8, 48, 2, 256, 512, 2, 9, 128, 128, true, 0, .gemm64, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm64_bn128_cid20_cid18_m64_blk128", 64, 256, 2560, &.{ 20, 18 }, 128, true, false, 128, .gemm64_bn128, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm64_bn128_cid9_m96_tail_f32", 96, 192, 512, &.{ 9, 18 }, 1, true, false, 256, .gemm64_bn128, true, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v6_gemm64_bn128_mixed_cb3_m80_noblk", 80, 384, 384, &.{ 9, 23, 12, 16, 22, 32 }, 1, true, true, 0, .gemm64_bn128, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm64_bn128_plain8_m64_blk128", 64, 256, 2560, &.{23}, 128, true, false, 128, .gemm64_bn128, false, out);
    try runV6DenseCase(allocator, device, q, sig, k5, k6, arena, "v61_gemm64_bn128_plain8_m96_f32", 96, 256, 512, &.{23}, 1, true, false, 128, .gemm64_bn128, true, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid20_gemm64_bn128_w13_blk128", 8, 48, 4, 640, 2560, 4, 20, 128, 128, true, 0, .gemm64_bn128, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid18_gemm64_bn128_w2_k384_noblk", 8, 48, 4, 2560, 384, 1, 18, 0, 128, true, 0, .gemm64_bn128, out);
    try runV6MoeCase(allocator, device, q, sig, k5, k6, arena, "v61_moe_cid9_gemm64_bn128_tail_n192", 8, 48, 2, 192, 512, 2, 9, 128, 1, true, 0, .gemm64_bn128, out);

    // MoE unrot + SwiGLU + FWHT + i8 quant (HI2 v6.1 & v5 compatibility)
    try runV6MoeSwigluFwhtCase(allocator, device, q, sig, k6, arena, "v61_moe_swiglu_fwht_k512_rot128_svh", 6, 5, 512, 128, 128, true, false, false, 0, 512, 256, hi2_v6.SEED_ROW_V6, hi2_v6.SEED_COL, out);
    try runV6MoeSwigluFwhtCase(allocator, device, q, sig, k6, arena, "v61_moe_swiglu_fwht_k1024_rot256_svh", 6, 4, 1024, 256, 128, true, false, false, 128, 1024, 512, 0xA5A5_1122, 0x3344_5566, out);
    try runV6MoeSwigluFwhtCase(allocator, device, q, sig, k6, arena, "v61_moe_swiglu_fwht_v5w2_k256", 4, 6, 256, 128, 128, true, true, false, 0, 256, 128, hi2_v6.SEED_ROW_V6, abi.HIX2_SEED_COL, out);
    try runV6MoeSwigluFwhtCase(allocator, device, q, sig, k6, arena, "v5_moe_swiglu_fwht_compat_colseed", 4, 6, 512, 128, 128, false, true, true, 0, 512, 128, abi.HIX2_SEED_ROW, 0x7788_99AA, out);
}
