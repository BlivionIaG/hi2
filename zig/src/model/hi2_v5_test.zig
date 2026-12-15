const std = @import("std");
const hi2_v6_test = @import("hi2_v6_test.zig");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const arena_mod = @import("../mem/arena.zig");
const hi2_v5 = @import("../loader/hi2_v5.zig");

const nowNs = util.common.nowNs;

pub const Hi2V5Kernels = struct {
    fwht_quant_i8: hal.KernelDesc,
    unrot_out_128: hal.KernelDesc,
    gemv_a8: hal.KernelDesc,
    gemm_a8: hal.KernelDesc,
    gemm_a8_splitk: hal.KernelDesc,
    splitk_reduce: hal.KernelDesc,
    sort_tiles_prefill: hal.KernelDesc,
    batch_copy_u32: hal.KernelDesc,
};

pub fn loadHi2V5Kernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !Hi2V5Kernels {
    const v5_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v5.hsaco");
    const pa8_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_prefill_a8.hsaco");
    const common_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "common_ops.hsaco");

    return .{
        .fwht_quant_i8 = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8"),
        .unrot_out_128 = try device.getKernel(v5_mod, "hix2_v5_unrot_out_128"),
        .gemv_a8 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8"),
        .gemm_a8 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8"),
        .gemm_a8_splitk = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_splitk"),
        .splitk_reduce = try device.getKernel(v5_mod, "hix2_v5_splitk_reduce"),
        .sort_tiles_prefill = try device.getKernel(pa8_mod, "hix2_moe_sort_tiles_prefill"),
        .batch_copy_u32 = try device.getKernel(common_mod, "hix2_batch_copy_u32"),
    };
}

fn xs32(state: *u32) u32 {
    var s = state.*;
    if (s == 0) s = 1;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    state.* = s;
    return s;
}

fn pwSignF64(seed: u32, idx: u32) f64 {
    const h = (seed ^ idx) *% abi.HIX2_HASH_MUL;
    return if ((h & 0x8000_0000) != 0) -1.0 else 1.0;
}

fn fwhtOrthoF64(tile: []f64) void {
    const n = tile.len;
    const inv_s = 1.0 / @sqrt(@as(f64, @floatFromInt(n)));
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
    for (tile) |*v| v.* *= inv_s;
}

fn roundEvenF64(x: f64) f64 {
    const f = @floor(x);
    const d = x - f;
    if (d > 0.5) return f + 1.0;
    if (d < 0.5) return f;
    const fi: i64 = @intFromFloat(f);
    return if ((fi & 1) == 0) f else f + 1.0;
}

const SynthV5Matrix = struct {
    allocator: std.mem.Allocator,
    codes: []u32,
    block_off: []u32,
    block_nbits: []u8,
    row_scale: []f32,
    col_scale: ?[]u16,
    cb3_i8: ?[8]i8,
    raw: hi2_v5.RawHi2V5Tensor,
    rep: hi2_v5.RepackedV5Slice,

    fn deinit(self: *SynthV5Matrix) void {
        self.rep.deinit();
        self.allocator.free(self.codes);
        self.allocator.free(self.block_off);
        self.allocator.free(self.block_nbits);
        self.allocator.free(self.row_scale);
        if (self.col_scale) |cs| self.allocator.free(cs);
    }
};

fn makeSynthMatrix(
    allocator: std.mem.Allocator,
    r_total: u32,
    k_cols: u32,
    rot_in: u16,
    rot_out: u16,
    blk_pattern: []const u8,
    use_col_scale: bool,
    asym_cb3: bool,
    col_off: u32,
    row_off: u32,
    seed: u32,
) !SynthV5Matrix {
    var rng = seed;
    const g_r: usize = (r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
    const block_nbits = try allocator.alloc(u8, g_r);
    errdefer allocator.free(block_nbits);
    for (0..g_r) |g| block_nbits[g] = blk_pattern[g % blk_pattern.len];

    const row_scale = try allocator.alloc(f32, r_total);
    errdefer allocator.free(row_scale);
    for (row_scale, 0..) |*rs, r| {
        const mag = @as(f32, @floatFromInt((xs32(&rng) % 80) + 15)) * 0.0004;
        rs.* = if ((r & 1) == 1) -mag else mag;
    }

    var col_scale: ?[]u16 = null;
    if (use_col_scale) {
        const cs = try allocator.alloc(u16, k_cols);
        for (cs) |*c| {
            const f: f16 = @floatCast(0.75 + 0.015 * @as(f64, @floatFromInt(xs32(&rng) % 40)));
            c.* = @bitCast(f);
        }
        col_scale = cs;
    }
    errdefer if (col_scale) |cs| allocator.free(cs);

    const cb3_opt: ?[8]i8 = if (asym_cb3)
        [8]i8{ -127, -81, -46, -15, 13, 44, 78, 126 }
    else
        null;

    var codes = std.ArrayList(u32).empty;
    errdefer codes.deinit(allocator);
    const block_off = try allocator.alloc(u32, g_r + 1);
    errdefer allocator.free(block_off);
    const tmp_row = try allocator.alloc(u8, k_cols);
    defer allocator.free(tmp_row);

    var cur_w: u32 = 0;
    for (0..g_r) |g| {
        block_off[g] = cur_w;
        const nb = block_nbits[g];
        const br: usize = @min(hi2_v5.ROW_GROUP, r_total - @as(u32, @intCast(g)) * hi2_v5.ROW_GROUP);
        const wr = try hi2_v5.rowWordsV5(k_cols, nb);
        const ws = try allocator.alloc(u32, wr);
        defer allocator.free(ws);
        for (0..br) |_| {
            if (nb == 8) {
                for (tmp_row) |*dst| {
                    const q: i8 = @intCast(@as(i32, @intCast(xs32(&rng) % 255)) - 127);
                    dst.* = @bitCast(q);
                }
            } else {
                const mod: u32 = @as(u32, 1) << @intCast(nb);
                for (tmp_row) |*dst| dst.* = @intCast(xs32(&rng) % mod);
            }
            try hi2_v5.packCodesV5(tmp_row, nb, ws);
            try codes.appendSlice(allocator, ws);
            cur_w += wr;
        }
    }
    block_off[g_r] = cur_w;
    const codes_owned = try codes.toOwnedSlice(allocator);
    errdefer allocator.free(codes_owned);

    const raw = hi2_v5.RawHi2V5Tensor{
        .r_total = r_total,
        .k_cols = k_cols,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .codes = codes_owned,
        .block_off = block_off,
        .block_nbits = block_nbits,
        .row_scale = row_scale,
        .col_scale = col_scale,
        .cb3_i8 = cb3_opt,
        .col_off = col_off,
        .row_off = row_off,
    };
    const rep = try hi2_v5.repackHi2V5Slice(allocator, raw);

    return .{
        .allocator = allocator,
        .codes = codes_owned,
        .block_off = block_off,
        .block_nbits = block_nbits,
        .row_scale = row_scale,
        .col_scale = col_scale,
        .cb3_i8 = cb3_opt,
        .raw = raw,
        .rep = rep,
    };
}

fn fillRandF16(buf: []u16, seed: u32) void {
    var rng = seed;
    for (buf) |*dst| {
        const v: i32 = @as(i32, @intCast(xs32(&rng) % 2001)) - 1000;
        dst.* = @bitCast(@as(f16, @floatFromInt(v)) * 0.0025);
    }
}

const relL2F16 = util.common.compareF16;
const relL2F32 = util.common.compareF32;

fn testFwhtQuantCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    kern: hal.KernelDesc,
    arena: *arena_mod.VramArena,
    n_rows: u32,
    k_cols: u32,
    rot_in: u32,
    swiglu_mode: u32,
    use_ics: bool,
    col_off: u32,
    seed: u32,
    label: []const u8,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const x_stride_in: usize = if (swiglu_mode == abi.HIX2_ACT_SWIGLU_NONE) k_cols else 2 * k_cols;
    const x_f16 = try allocator.alloc(u16, @as(usize, n_rows) * x_stride_in);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, seed);

    var ics_host: ?[]u16 = null;
    if (use_ics) {
        const buf = try allocator.alloc(u16, k_cols);
        var rng = seed ^ 0x55551234;
        for (buf) |*dst| {
            const h: f16 = @floatCast(0.5 + 0.02 * @as(f64, @floatFromInt(xs32(&rng) % 50)));
            dst.* = @bitCast(h);
        }
        ics_host = buf;
    }
    defer if (ics_host) |b| allocator.free(b);

    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const ics_dev = if (ics_host) |b| try arena.allocUpload(device, std.mem.sliceAsBytes(b), 128) else arena_mod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
    const out_i8_dev = try arena.alloc(@as(usize, n_rows) * k_cols, 256);
    const out_sc_dev = try arena.alloc(@as(usize, n_rows) * 4, 128);

    const args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_dev.va,
        .inv_col_scale_va = ics_dev.va,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = out_i8_dev.va,
        .out_sc_va = out_sc_dev.va,
        .n_rows = n_rows,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = k_cols,
        .rot_in = rot_in,
        .swiglu_mode = swiglu_mode,
        .gate_cap = 5.0,
        .up_cap = 5.0,
        .col_off = col_off,
        .seed = abi.HIX2_SEED_COL,
    };
    try device.submitKernel(q, kern, .{ n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const gpu_i8 = try allocator.alloc(i8, @as(usize, n_rows) * k_cols);
    defer allocator.free(gpu_i8);
    const gpu_sc = try allocator.alloc(f32, n_rows);
    defer allocator.free(gpu_sc);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_i8), out_i8_dev);
    try arena.copyOut(device, std.mem.sliceAsBytes(gpu_sc), out_sc_dev);

    // CPU reference
    const tile = try allocator.alloc(f64, rot_in);
    defer allocator.free(tile);
    const x_rot = try allocator.alloc(f64, k_cols);
    defer allocator.free(x_rot);
    const n_tiles = k_cols / rot_in;

    var max_i8_diff: i32 = 0;
    var max_sc_rel: f64 = 0.0;
    for (0..n_rows) |m| {
        for (0..n_tiles) |t| {
            for (0..rot_in) |j| {
                const c: u32 = @intCast(t * rot_in + j);
                var v: f64 = 0.0;
                if (swiglu_mode == abi.HIX2_ACT_SWIGLU_NONE) {
                    v = util.common.f16BitsToF64(x_f16[m * x_stride_in + c]);
                } else {
                    const g = util.common.f16BitsToF64(x_f16[m * x_stride_in + c]);
                    const u = util.common.f16BitsToF64(x_f16[m * x_stride_in + k_cols + c]);
                    const sig_v = 1.0 / (1.0 + @exp(-g));
                    const raw_sw = if (swiglu_mode == abi.HIX2_ACT_SWIGLU_SOFTCAPPED)
                        (std.math.tanh(g / 5.0) * 5.0) * sig_v * (std.math.tanh(u / 5.0) * 5.0)
                    else
                        (g * sig_v) * u;
                    v = @floatCast(@as(f16, @floatCast(raw_sw)));
                }
                if (ics_host) |ics| v *= util.common.f16BitsToF64(ics[c]);
                tile[j] = v * pwSignF64(abi.HIX2_SEED_COL, col_off + c);
            }
            fwhtOrthoF64(tile);
            @memcpy(x_rot[t * rot_in ..][0..rot_in], tile);
        }
        var amax: f64 = 0.0;
        for (x_rot) |v| amax = @max(amax, @abs(v));
        const sc_ref = amax / 127.0;
        const sc_rel = @abs(@as(f64, @floatCast(gpu_sc[m])) - sc_ref) / @max(sc_ref, 1e-12);
        max_sc_rel = @max(max_sc_rel, sc_rel);
        const inv = if (amax > 0.0) (127.0 / amax) else 0.0;
        for (0..k_cols) |c| {
            const ref_q: i32 = @intFromFloat(std.math.clamp(roundEvenF64(x_rot[c] * inv), -127.0, 127.0));
            const got_q: i32 = gpu_i8[m * k_cols + c];
            max_i8_diff = @max(max_i8_diff, @as(i32, @intCast(@abs(got_q - ref_q))));
        }
    }
    if (max_i8_diff > 1 or max_sc_rel > 1e-4) {
        try out.print("[FAIL] hi2v5_fwht_quant ({s}): max_i8_diff={d} sc_rel={e:.3}\n", .{ label, max_i8_diff, max_sc_rel });
        return error.VerificationFailed;
    }
    try out.print("[PASS] hi2v5_fwht_quant ({s}, M={d}, K={d}, rot_in={d}): max_i8_diff={d} sc_rel={e:.3}\n", .{
        label, n_rows, k_cols, rot_in, max_i8_diff, max_sc_rel,
    });
}

fn testUnrotOutCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    kern: hal.KernelDesc,
    arena: *arena_mod.VramArena,
    m_tokens: u32,
    n_cols: u32,
    row_off: u32,
    out_stride: u32,
    is_f32: bool,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const n = @as(usize, m_tokens) * n_cols;
    const eff_stride: usize = if (out_stride != 0) out_stride else n_cols;
    const out_n = @as(usize, m_tokens) * eff_stride;
    const in_f16 = try allocator.alloc(u16, n);
    defer allocator.free(in_f16);
    fillRandF16(in_f16, if (is_f32) 0x99881122 else 0x77663344);

    const in_f32 = try allocator.alloc(f32, n);
    defer allocator.free(in_f32);
    for (in_f16, in_f32) |b, *d| d.* = util.common.f16BitsToF32(b);

    const dev_buf = if (out_stride == 0) (if (is_f32)
        try arena.allocUpload(device, std.mem.sliceAsBytes(in_f32), 256)
    else
        try arena.allocUpload(device, std.mem.sliceAsBytes(in_f16), 256)) else blk: {
        if (is_f32) {
            const packed_f32 = try allocator.alloc(f32, out_n);
            defer allocator.free(packed_f32);
            @memset(packed_f32, 0.0);
            for (0..m_tokens) |m| {
                @memcpy(packed_f32[m * eff_stride .. m * eff_stride + n_cols], in_f32[m * n_cols .. (m + 1) * n_cols]);
            }
            break :blk try arena.allocUpload(device, std.mem.sliceAsBytes(packed_f32), 256);
        } else {
            const packed_f16 = try allocator.alloc(u16, out_n);
            defer allocator.free(packed_f16);
            @memset(packed_f16, 0x5A5A);
            for (0..m_tokens) |m| {
                @memcpy(packed_f16[m * eff_stride .. m * eff_stride + n_cols], in_f16[m * n_cols .. (m + 1) * n_cols]);
            }
            break :blk try arena.allocUpload(device, std.mem.sliceAsBytes(packed_f16), 256);
        }
    };

    const tiles = (m_tokens * (n_cols >> 7));
    const gx = (tiles + 1) / 2;
    const args = abi.Hix2UnrotOut128Args{
        .in_va = dev_buf.va,
        .out_va = dev_buf.va,
        .m_tokens = m_tokens,
        .n_cols = n_cols,
        .row_off = row_off,
        .seed = abi.HIX2_SEED_ROW,
        .is_f32 = if (is_f32) 1 else 0,
        .out_stride = out_stride,
    };
    try device.submitKernel(q, kern, .{ gx, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    var tile: [128]f64 = undefined;
    if (is_f32) {
        const got_all = try allocator.alloc(f32, out_n);
        defer allocator.free(got_all);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_all), dev_buf);
        const got32 = try allocator.alloc(f32, n);
        defer allocator.free(got32);
        const ref32 = try allocator.alloc(f32, n);
        defer allocator.free(ref32);
        for (0..m_tokens) |m| {
            @memcpy(got32[m * n_cols .. (m + 1) * n_cols], got_all[m * eff_stride .. m * eff_stride + n_cols]);
            for (0..(n_cols / 128)) |t| {
                for (0..128) |j| tile[j] = @floatCast(in_f32[m * n_cols + t * 128 + j]);
                fwhtOrthoF64(&tile);
                for (0..128) |j| {
                    const r_idx: u32 = @intCast(t * 128 + j);
                    ref32[m * n_cols + r_idx] = @floatCast(tile[j] * pwSignF64(abi.HIX2_SEED_ROW, row_off + r_idx));
                }
            }
        }
        const m_err = relL2F32(got32, ref32);
        if (m_err.rel_l2 > 1e-5) return error.VerificationFailed;
        try out.print("[PASS] hi2v5_unrot_out_128 (f32, M={d}, N={d}, row_off={d}, stride={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{
            m_tokens, n_cols, row_off, out_stride, m_err.rel_l2, m_err.max_abs,
        });
    } else {
        const got_all = try allocator.alloc(u16, out_n);
        defer allocator.free(got_all);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_all), dev_buf);
        const got16 = try allocator.alloc(u16, n);
        defer allocator.free(got16);
        const ref16 = try allocator.alloc(u16, n);
        defer allocator.free(ref16);
        for (0..m_tokens) |m| {
            @memcpy(got16[m * n_cols .. (m + 1) * n_cols], got_all[m * eff_stride .. m * eff_stride + n_cols]);
            if (eff_stride > n_cols) {
                for (got_all[m * eff_stride + n_cols .. (m + 1) * eff_stride]) |s| {
                    if (s != 0x5A5A) return error.VerificationFailed;
                }
            }
            for (0..(n_cols / 128)) |t| {
                for (0..128) |j| tile[j] = util.common.f16BitsToF64(in_f16[m * n_cols + t * 128 + j]);
                fwhtOrthoF64(&tile);
                for (0..128) |j| {
                    const r_idx: u32 = @intCast(t * 128 + j);
                    const h: f16 = @floatCast(tile[j] * pwSignF64(abi.HIX2_SEED_ROW, row_off + r_idx));
                    ref16[m * n_cols + r_idx] = @bitCast(h);
                }
            }
        }
        const m_err = relL2F16(got16, ref16);
        if (m_err.rel_l2 > 1e-3) return error.VerificationFailed;
        try out.print("[PASS] hi2v5_unrot_out_128 (f16, M={d}, N={d}, row_off={d}, stride={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{
            m_tokens, n_cols, row_off, out_stride, m_err.rel_l2, m_err.max_abs,
        });
    }
}

fn testBatchCopyU32(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    kern: hal.KernelDesc,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    // Test both scatter copy (4-byte unaligned offset + tail) and src_va==0 zero-fill.
    const src_u32 = 307;
    const src_host = try allocator.alloc(u32, src_u32);
    defer allocator.free(src_host);
    for (src_host, 0..) |*v, i| v.* = 0xA500_0000 +% @as(u32, @intCast(i));

    const dst_u32 = 512;
    const dst_init = try allocator.alloc(u32, dst_u32);
    defer allocator.free(dst_init);
    @memset(dst_init, 0xDEAD_BEEF);

    const src_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(src_host), 256);
    const dst_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(dst_init), 256);

    const desc_buf = try device.allocMem(0, 3 * @sizeOf(abi.Hix2BatchCopyDesc), .host_pinned);
    defer device.freeMem(desc_buf);
    const descs: [*]abi.Hix2BatchCopyDesc = @ptrCast(@alignCast(desc_buf.host_ptr.?));
    descs[0] = .{ .src_va = src_dev.va + 4, .dst_va = dst_dev.va + 12, .count_u32 = src_u32 - 1, .pad = 0 };
    descs[1] = .{ .src_va = 0, .dst_va = dst_dev.va + 320 * 4, .count_u32 = 131, .pad = 0 };

    const args = abi.Hix2BatchCopyArgs{
        .descs_va = desc_buf.va,
        .num_descs = 2,
        .pad = 0,
    };
    try device.submitKernelEx(q, kern, .{ 2, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig, .{ .acquire = .system });
    try device.waitSignal(q, sig, 5_000_000_000);

    const got = try allocator.alloc(u32, dst_u32);
    defer allocator.free(got);
    try arena.copyOut(device, std.mem.sliceAsBytes(got), dst_dev);

    for (0..3) |i| if (got[i] != 0xDEAD_BEEF) return error.VerificationFailed;
    for (0..(src_u32 - 1)) |i| {
        if (got[3 + i] != src_host[1 + i]) return error.VerificationFailed;
    }
    for ((3 + src_u32 - 1)..320) |i| if (got[i] != 0xDEAD_BEEF) return error.VerificationFailed;
    for (320..451) |i| if (got[i] != 0) return error.VerificationFailed;
    for (451..dst_u32) |i| if (got[i] != 0xDEAD_BEEF) return error.VerificationFailed;
    try out.print("[PASS] hix2_batch_copy_u32 (scatter + zero-fill, descs=2)\n", .{});
}

fn submitDenseV5(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Hi2V5Kernels,
    use_gemm: bool,
    split_k: u32,
    x_i8_va: u64,
    x_sc_va: u64,
    desc_va: u64,
    row_scale_va: u64,
    partial_va: u64,
    dst_va: u64,
    m_tokens: u32,
    r_total: u32,
    out_f32: bool,
    sig: ?*hal.Signal,
) !void {
    const g_r = (r_total + 63) / 64;
    if (!use_gemm) {
        const d_args = abi.Hix2V5GemvA8Args{
            .x_i8_va = x_i8_va,
            .x_sc_va = x_sc_va,
            .desc_va = desc_va,
            .router_ids_va = 0,
            .out_va = dst_va,
            .m_tokens = m_tokens,
            .out_stride = r_total,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = if (out_f32) 1 else 0,
            .use_slc = 1,
        };
        try device.submitKernel(q, k.gemv_a8, .{ g_r, (m_tokens + 3) / 4, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        return;
    }

    const gx = (m_tokens + 31) / 32;
    const gy = (g_r + 3) / 4;
    const g_args = abi.Hix2V5GemmA8Args{
        .x_i8_va = x_i8_va,
        .x_sc_va = x_sc_va,
        .sorted_ids_va = 0,
        .cta_info_va = 0,
        .num_ctas_va = 0,
        .descs_va = desc_va,
        .out_va = if (split_k > 1) partial_va else dst_va,
        .pairs = m_tokens,
        .x_src_div = 1,
        .out_stride = r_total,
        .expert_mod = 1,
        .out_f32 = if (out_f32) 1 else 0,
        .split_k = split_k,
    };
    if (split_k > 1) {
        try device.submitKernel(q, k.gemm_a8_splitk, .{ gx, gy, split_k }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&g_args), null);
        const r_args = abi.Hix2V5SplitKReduceArgs{
            .partial_va = partial_va,
            .row_scale_va = row_scale_va,
            .x_sc_va = x_sc_va,
            .out_va = dst_va,
            .m_tokens = m_tokens,
            .r_total = r_total,
            .out_stride = r_total,
            .split_k = split_k,
            .out_f32 = if (out_f32) 1 else 0,
            .pad = 0,
        };
        try device.submitKernel(q, k.splitk_reduce, .{ (r_total + 255) / 256, m_tokens, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), sig);
    } else {
        try device.submitKernel(q, k.gemm_a8, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
    }
}

fn runDenseV5Case(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Hi2V5Kernels,
    arena: *arena_mod.VramArena,
    r_total: u32,
    k_cols: u32,
    m_tokens: u32,
    rot_in: u16,
    rot_out: u16,
    blk_pattern: []const u8,
    use_col_scale: bool,
    asym_cb3: bool,
    out_f32: bool,
    use_gemm: bool,
    bench_iters: u32,
    force_split_k: ?u32,
    label: []const u8,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    var mat = try makeSynthMatrix(allocator, r_total, k_cols, rot_in, rot_out, blk_pattern, use_col_scale, asym_cb3, 128, 256, 0xCAFE1122 ^ r_total ^ k_cols);
    defer mat.deinit();

    const blob = try hi2_v5.packHi2V5BlobFromSlices(allocator, &.{mat.rep});
    defer allocator.free(blob);
    const blob_dev = try arena.allocUpload(device, blob, 256);
    var desc: [1]abi.Hix2Hi2V5Desc = undefined;
    try hi2_v5.fillV5DescsFromBlob(blob, blob_dev.va, &desc);
    const desc_dev = try arena.allocUpload(device, std.mem.asBytes(&desc[0]), 64);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, 0x31415926 ^ m_tokens ^ r_total);

    const ref_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * r_total);
    defer allocator.free(ref_f16);
    const ref_f32 = try allocator.alloc(f32, @as(usize, m_tokens) * r_total);
    defer allocator.free(ref_f32);
    try hi2_v5.evalHi2V5LinearCpuF64(allocator, mat.raw, x_f16, m_tokens, .a8_pertok, ref_f16, ref_f32);

    const ref_a16 = try allocator.alloc(u16, @as(usize, m_tokens) * r_total);
    defer allocator.free(ref_a16);
    try hi2_v5.evalHi2V5LinearCpuF64(allocator, mat.raw, x_f16, m_tokens, .a16, ref_a16, null);

    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const x_i8_dev = try arena.alloc(@as(usize, m_tokens) * k_cols, 256);
    const x_sc_dev = try arena.alloc(@as(usize, m_tokens) * 4, 128);
    const out_elem_sz: usize = if (out_f32) 4 else 2;
    const out_dev = try arena.alloc(@as(usize, m_tokens) * r_total * out_elem_sz, 256);

    const f_args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_dev.va,
        .inv_col_scale_va = desc[0].inv_col_scale_va,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .n_rows = m_tokens,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = k_cols,
        .rot_in = rot_in,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = desc[0].col_off,
        .seed = abi.HIX2_SEED_COL,
    };
    try device.submitKernel(q, k.fwht_quant_i8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const sk: u32 = if (!use_gemm) 1 else (force_split_k orelse hi2_v5.chooseV5SplitK(m_tokens, r_total, k_cols, hi2_v5.V5_SPLITK_MAX_ELEMS));
    const partial_dev: arena_mod.VramSlice = if (use_gemm and sk > 1)
        try arena.alloc(@as(usize, sk) * m_tokens * r_total * 4, 256)
    else
        .{ .offset = 0, .size = 0, .va = 0 };

    try submitDenseV5(device, q, k, use_gemm, sk, x_i8_dev.va, x_sc_dev.va, desc_dev.va, desc[0].row_scale_va, partial_dev.va, out_dev.va, m_tokens, r_total, out_f32, sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    if (rot_out > 1) {
        const tiles_out = m_tokens * (r_total >> 7);
        const u_args = abi.Hix2UnrotOut128Args{
            .in_va = out_dev.va,
            .out_va = out_dev.va,
            .m_tokens = m_tokens,
            .n_cols = r_total,
            .row_off = desc[0].row_off,
            .seed = abi.HIX2_SEED_ROW,
            .is_f32 = if (out_f32) 1 else 0,
            .out_stride = 0,
        };
        try device.submitKernel(q, k.unrot_out_128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }

    if (use_gemm and sk > 1) {
        const out_bytes = @as(usize, m_tokens) * r_total * out_elem_sz;
        const ref_sk1_dev = try arena.alloc(out_bytes, 256);
        try submitDenseV5(device, q, k, true, 1, x_i8_dev.va, x_sc_dev.va, desc_dev.va, desc[0].row_scale_va, 0, ref_sk1_dev.va, m_tokens, r_total, out_f32, sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        if (rot_out > 1) {
            const tiles_out = m_tokens * (r_total >> 7);
            const u_args = abi.Hix2UnrotOut128Args{
                .in_va = ref_sk1_dev.va,
                .out_va = ref_sk1_dev.va,
                .m_tokens = m_tokens,
                .n_cols = r_total,
                .row_off = desc[0].row_off,
                .seed = abi.HIX2_SEED_ROW,
                .is_f32 = if (out_f32) 1 else 0,
                .out_stride = 0,
            };
            try device.submitKernel(q, k.unrot_out_128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
        }
        const got_b = try allocator.alloc(u8, out_bytes);
        defer allocator.free(got_b);
        const ref_b = try allocator.alloc(u8, out_bytes);
        defer allocator.free(ref_b);
        try arena.copyOut(device, got_b, out_dev);
        try arena.copyOut(device, ref_b, ref_sk1_dev);
        if (!std.mem.eql(u8, got_b, ref_b)) {
            try out.print("[FAIL] {s}: split_k={d} bit-exact parity vs sk=1 mismatch\n", .{ label, sk });
            return error.VerificationFailed;
        }
    }

    if (out_f32) {
        const got = try allocator.alloc(f32, @as(usize, m_tokens) * r_total);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), out_dev);
        const m_a8 = relL2F32(got, ref_f32);
        if (m_a8.rel_l2 > 1e-3) {
            try out.print("[FAIL] {s} (f32): rel_l2={e:.3} max_abs={e:.3}\n", .{ label, m_a8.rel_l2, m_a8.max_abs });
            return error.VerificationFailed;
        }
        try out.print("[PASS] {s} (M={d}, R={d}, K={d}, rot={d}/{d}, f32): rel_l2={e:.3} max_abs={e:.3}\n", .{
            label, m_tokens, r_total, k_cols, rot_in, rot_out, m_a8.rel_l2, m_a8.max_abs,
        });
    } else {
        const got = try allocator.alloc(u16, @as(usize, m_tokens) * r_total);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), out_dev);
        const m_a8 = relL2F16(got, ref_f16);
        const m_a16 = relL2F16(got, ref_a16);
        if (m_a8.rel_l2 > 1e-3) {
            try out.print("[FAIL] {s}: rel_l2_vs_a8={e:.3} rel_l2_vs_a16={e:.3}\n", .{ label, m_a8.rel_l2, m_a16.rel_l2 });
            return error.VerificationFailed;
        }
        try out.print("[PASS] {s} (M={d}, R={d}, K={d}, rot={d}/{d}): vs_a8={e:.3} vs_a16={e:.3}\n", .{
            label, m_tokens, r_total, k_cols, rot_in, rot_out, m_a8.rel_l2, m_a16.rel_l2,
        });
    }

    if (bench_iters > 0) {
        const bench_batch: usize = 16;
        // Warm GPU DPM clocks for ~80 ms before timing back-to-back batches.
        const warm_t0 = nowNs();
        for (0..64) |_| {
            for (0..bench_batch) |bi| {
                const s: ?*hal.Signal = if (bi + 1 == bench_batch) sig else null;
                try submitDenseV5(device, q, k, use_gemm, sk, x_i8_dev.va, x_sc_dev.va, desc_dev.va, desc[0].row_scale_va, partial_dev.va, out_dev.va, m_tokens, r_total, false, s);
            }
            try device.waitSignal(q, sig, 5_000_000_000);
            if (nowNs() - warm_t0 >= 80_000_000) break;
        }

        const lats = try allocator.alloc(i64, bench_iters);
        defer allocator.free(lats);
        for (0..bench_iters) |it| {
            const t0 = nowNs();
            for (0..bench_batch) |bi| {
                const s: ?*hal.Signal = if (bi + 1 == bench_batch) sig else null;
                try submitDenseV5(device, q, k, use_gemm, sk, x_i8_dev.va, x_sc_dev.va, desc_dev.va, desc[0].row_scale_va, partial_dev.va, out_dev.va, m_tokens, r_total, false, s);
            }
            try device.waitSignal(q, sig, 5_000_000_000);
            lats[it] = @intCast(nowNs() - t0);
        }
        std.mem.sort(i64, lats, {}, std.sort.asc(i64));
        const p50_us = (@as(f64, @floatFromInt(lats[bench_iters / 2])) / @as(f64, @floatFromInt(bench_batch))) / 1000.0;
        const p50_s = p50_us * 1.0e-6;
        if (use_gemm) {
            const ops = 2.0 * @as(f64, @floatFromInt(m_tokens)) * @as(f64, @floatFromInt(r_total)) * @as(f64, @floatFromInt(k_cols));
            const top_s = (ops / p50_s) / 1.0e12;
            try out.print("[BENCH] {s}: p50={d:.2} us  {d:.2} TOP/s (batch={d}, sk={d})\n", .{ label, p50_us, top_s, bench_batch, sk });
        } else {
            const w_bytes = @as(f64, @floatFromInt(mat.rep.kfirst_codes.len * 4 + r_total * 4));
            const bw = (w_bytes / p50_s) / 1.0e9;
            try out.print("[BENCH] {s}: p50={d:.2} us  eff_bw={d:.2} GB/s (batch={d})\n", .{ label, p50_us, bw, bench_batch });
        }
    }
}

fn runRoutedMoeV5Case(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Hi2V5Kernels,
    arena: *arena_mod.VramArena,
    m_tokens: u32,
    top_k: u32,
    num_experts: u32,
    r_total: u32,
    k_cols: u32,
    x_src_div: u32,
    rot_out: u16,
    blk_pattern: []const u8,
    use_gemm: bool,
    label: []const u8,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    // Build pool of 16 distinct expert matrices and spread descriptors across all `num_experts` slots.
    const n_unique: usize = 16;
    var mats: [n_unique]SynthV5Matrix = undefined;
    var mats_init: usize = 0;
    defer for (mats[0..mats_init]) |*m| m.deinit();

    const use_cs = (x_src_div == 1);
    for (0..n_unique) |ui| {
        mats[ui] = try makeSynthMatrix(
            allocator,
            r_total,
            k_cols,
            128,
            rot_out,
            blk_pattern,
            use_cs,
            false,
            0,
            0,
            0x7001_0000 ^ @as(u32, @intCast(ui)) *% 0x9E37,
        );
        mats_init += 1;
    }

    var pool_reps: [n_unique]hi2_v5.RepackedV5Slice = undefined;
    for (0..n_unique) |ui| pool_reps[ui] = mats[ui].rep;
    const blob = try hi2_v5.packHi2V5BlobFromSlices(allocator, &pool_reps);
    defer allocator.free(blob);
    const blob_dev = try arena.allocUpload(device, blob, 256);
    var pool_descs: [n_unique]abi.Hix2Hi2V5Desc = undefined;
    try hi2_v5.fillV5DescsFromBlob(blob, blob_dev.va, &pool_descs);

    const descs_full = try allocator.alloc(abi.Hix2Hi2V5Desc, num_experts);
    defer allocator.free(descs_full);
    for (0..num_experts) |e| descs_full[e] = pool_descs[e % n_unique];
    const descs_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(descs_full), 128);

    const pairs: u32 = m_tokens * top_k;
    const x_rows: u32 = if (x_src_div > 1) (pairs / x_src_div) else pairs;

    const router_ids = try allocator.alloc(u32, pairs);
    defer allocator.free(router_ids);
    var rng: u32 = 0x1357_2468 ^ num_experts;
    for (router_ids) |*rid| rid.* = xs32(&rng) % num_experts;
    const rids_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(router_ids), 128);

    const x_f16 = try allocator.alloc(u16, @as(usize, x_rows) * k_cols);
    defer allocator.free(x_f16);
    fillRandF16(x_f16, 0x2244_6688 ^ num_experts);
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);

    const x_i8_dev = try arena.alloc(@as(usize, x_rows) * k_cols, 256);
    const x_sc_dev = try arena.alloc(@as(usize, x_rows) * 4, 128);
    const out_dev = try arena.alloc(@as(usize, pairs) * r_total * 2, 256);

    // 1. FWHT + quant (when x_src_div == top_k, runs x_rows == m_tokens CTAs and reads shared/first desc!)
    const f_args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_dev.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = if (use_cs) descs_dev.va else 0,
        .router_ids_va = if (use_cs) rids_dev.va else 0,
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
        .seed = abi.HIX2_SEED_COL,
    };
    try device.submitKernel(q, k.fwht_quant_i8, .{ x_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const g_r = (r_total + 63) / 64;
    if (use_gemm) {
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
            .tile_bm = 32,
        };
        try device.submitKernel(q, k.sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        var num_ctas_host: [1]u32 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(&num_ctas_host), num_ctas_dev);
        if (num_ctas_host[0] == 0 or num_ctas_host[0] > max_ctas) return error.VerificationFailed;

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
        try device.submitKernel(q, k.gemm_a8, .{ num_ctas_host[0], (g_r + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&g_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    } else {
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
        try device.submitKernel(q, k.gemv_a8, .{ g_r, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }

    if (rot_out > 1) {
        const tiles_out = pairs * (r_total >> 7);
        const u_args = abi.Hix2UnrotOut128Args{
            .in_va = out_dev.va,
            .out_va = out_dev.va,
            .m_tokens = pairs,
            .n_cols = r_total,
            .row_off = 0,
            .seed = abi.HIX2_SEED_ROW,
            .is_f32 = 0,
            .out_stride = 0,
        };
        try device.submitKernel(q, k.unrot_out_128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
    }

    const got = try allocator.alloc(u16, @as(usize, pairs) * r_total);
    defer allocator.free(got);
    try arena.copyOut(device, std.mem.sliceAsBytes(got), out_dev);

    const ref = try allocator.alloc(u16, @as(usize, pairs) * r_total);
    defer allocator.free(ref);
    for (0..pairs) |p| {
        const eid = router_ids[p] % num_experts;
        const xrow = p / x_src_div;
        try hi2_v5.evalHi2V5LinearCpuF64(
            allocator,
            mats[eid % n_unique].raw,
            x_f16[xrow * k_cols ..][0..k_cols],
            1,
            .a8_pertok,
            ref[p * r_total ..][0..r_total],
            null,
        );
    }

    const m_err = relL2F16(got, ref);
    if (m_err.rel_l2 > 1e-3) {
        try out.print("[FAIL] {s}: rel_l2={e:.3} max_abs={e:.3}\n", .{ label, m_err.rel_l2, m_err.max_abs });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s} (E={d}, M={d}, top_k={d}, R={d}, K={d}, x_div={d}, rot_out={d}): rel_l2={e:.3}\n", .{
        label, num_experts, m_tokens, top_k, r_total, k_cols, x_src_div, rot_out, m_err.rel_l2,
    });
}

pub fn runTestHi2V5(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const k = try loadHi2V5Kernels(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 128 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    // 1. fwht_quant_i8: rot_in={128,256,512}, inv_col_scale on/off, SwiGLU={none,softcapped,plain}, K=5120
    try testFwhtQuantCase(allocator, device, q, sig, k.fwht_quant_i8, &arena, 4, 512, 128, abi.HIX2_ACT_SWIGLU_NONE, false, 0, 0x1001, "rot128_no_ics", out);
    try testFwhtQuantCase(allocator, device, q, sig, k.fwht_quant_i8, &arena, 4, 1024, 256, abi.HIX2_ACT_SWIGLU_NONE, true, 256, 0x1002, "rot256_with_ics", out);
    try testFwhtQuantCase(allocator, device, q, sig, k.fwht_quant_i8, &arena, 3, 2048, 512, abi.HIX2_ACT_SWIGLU_SOFTCAPPED, true, 512, 0x1003, "rot512_swiglu_cap", out);
    try testFwhtQuantCase(allocator, device, q, sig, k.fwht_quant_i8, &arena, 2, 1024, 128, abi.HIX2_ACT_SWIGLU_PLAIN, false, 0, 0x1004, "rot128_swiglu_plain", out);
    try testFwhtQuantCase(allocator, device, q, sig, k.fwht_quant_i8, &arena, 2, 5120, 512, abi.HIX2_ACT_SWIGLU_NONE, true, 0, 0x1005, "2pass_K5120_rot512", out);

    // 2. unrot_out_128: f16 + f32 in-place with row_off=256 + strided out-of-place + batch_copy_u32
    try testUnrotOutCase(allocator, device, q, sig, k.unrot_out_128, &arena, 4, 512, 256, 0, false, out);
    try testUnrotOutCase(allocator, device, q, sig, k.unrot_out_128, &arena, 4, 512, 256, 0, true, out);
    try testUnrotOutCase(allocator, device, q, sig, k.unrot_out_128, &arena, 3, 256, 0, 512, false, out);
    try testBatchCopyU32(allocator, device, q, sig, k.batch_copy_u32, &arena, out);

    // 3. gemv_a8: mixed {2,3,4,8}, pure plain8 + bench, pure 4b + bench, routed MoE E=256
    const mixed_pat = [_]u8{ 2, 3, 4, 8 };
    const plain8_pat = [_]u8{8};
    const i4_pat = [_]u8{4};
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 256, 512, 1, 128, 128, &mixed_pat, true, true, false, false, 0, null, "gemv_mixed_m1", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 256, 512, 4, 128, 128, &mixed_pat, true, true, true, false, 0, null, "gemv_mixed_m4_f32", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 2048, 2048, 1, 128, 1, &plain8_pat, false, false, false, false, 20, null, "gemv_plain8_m1", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 2048, 2048, 4, 128, 1, &plain8_pat, false, false, false, false, 20, null, "gemv_plain8_m4", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 2048, 2048, 8, 128, 1, &plain8_pat, false, false, false, false, 20, null, "gemv_plain8_m8", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 1024, 2048, 1, 128, 1, &i4_pat, false, false, false, false, 20, null, "gemv_i4_m1", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 1024, 2048, 4, 128, 1, &i4_pat, false, false, false, false, 20, null, "gemv_i4_m4", out);
    try runRoutedMoeV5Case(allocator, device, q, sig, k, &arena, 4, 8, 256, 512, 1024, 8, 1, &i4_pat, false, "gemv_routed_e256_w13", out);
    try runRoutedMoeV5Case(allocator, device, q, sig, k, &arena, 4, 8, 256, 512, 512, 1, 128, &mixed_pat, false, "gemv_routed_e256_w2", out);

    // 4. gemm_a8: dense mixed rot256/rot128 + split-k f32, dense plain8 + warmed batched A/B, routed E=256/E=512, partial R=288
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 512, 512, 64, 256, 128, &mixed_pat, true, true, false, true, 0, null, "gemm_mixed_m64", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 384, 1024, 64, 256, 128, &mixed_pat, true, true, true, true, 0, null, "gemm_mixed_splitk_f32", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 2048, 2048, 64, 128, 1, &plain8_pat, false, false, false, true, 20, 1, "gemm_plain8_m64_sk1", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 2048, 2048, 64, 128, 1, &plain8_pat, false, false, false, true, 20, null, "gemm_plain8_m64", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 2048, 2048, 256, 128, 1, &plain8_pat, false, false, false, true, 20, null, "gemm_plain8_m256", out);
    try runDenseV5Case(allocator, device, q, sig, k, &arena, 288, 512, 32, 128, 1, &mixed_pat, false, false, false, true, 0, null, "gemm_partial_r288", out);
    try runRoutedMoeV5Case(allocator, device, q, sig, k, &arena, 16, 8, 256, 1024, 2048, 8, 1, &i4_pat, true, "gemm_routed_e256_w13", out);
    try runRoutedMoeV5Case(allocator, device, q, sig, k, &arena, 8, 8, 512, 512, 512, 8, 1, &mixed_pat, true, "gemm_routed_e512_w13", out);

    try hi2_v6_test.runTestHi2V6Suite(allocator, io, device, q, sig, hsaco_dir, k, &arena, out);
    try out.flush();
}
