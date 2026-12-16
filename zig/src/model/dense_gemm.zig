//! Shared launcher for the tiled prefill dense GEMM (`kernels/hip/common/dense_gemm.hip`):
//! out[M, N_i] = x[M, K] * W_i[N_i, K]^T for up to `abi.HIX2_PREFILL_MAX_GEMM_SEG` segments in one launch.
const std = @import("std");
const abi = @import("abi");
const hal = @import("../hal/hal.zig");

pub const Kernels = struct {
    g128: hal.KernelDesc,
    g64: hal.KernelDesc,
    g64x64: ?hal.KernelDesc = null,
    g32x64: ?hal.KernelDesc = null,
    g64x128_sk: ?hal.KernelDesc = null,
    g64x64_sk: ?hal.KernelDesc = null,
    g32x64_sk: ?hal.KernelDesc = null,
    sk_reduce: ?hal.KernelDesc = null,

    pub fn load(device: hal.DeviceHAL, module: hal.ModuleHandle) !Kernels {
        return .{
            .g128 = try device.getKernel(module, "hix2_dense_gemm_128x128"),
            .g64 = try device.getKernel(module, "hix2_dense_gemm_64x128"),
            .g64x64 = device.getKernel(module, "hix2_dense_gemm_64x64") catch null,
            .g32x64 = device.getKernel(module, "hix2_dense_gemm_32x64") catch null,
            .g64x128_sk = device.getKernel(module, "hix2_dense_gemm_64x128_sk") catch null,
            .g64x64_sk = device.getKernel(module, "hix2_dense_gemm_64x64_sk") catch null,
            .g32x64_sk = device.getKernel(module, "hix2_dense_gemm_32x64_sk") catch null,
            .sk_reduce = device.getKernel(module, "hix2_dense_gemm_sk_reduce") catch null,
        };
    }
};

pub const PartialBuf = struct {
    va: u64,
    bytes: usize,
};

pub const LaunchResult = struct {
    used_split_k: u32,
    applied_silu_scale: bool,
};

pub const SkReduceArgs = extern struct {
    partial_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    ldo: u32,
    split_k: u32,
    out_f32: u32,
    apply_silu_scale: u32,
    inv_scale: f32,
    pad: u32,
};

pub const TileKind = enum {
    t128x128,
    t64x128,
    t64x128_sk,
    t64x64,
    t32x64,

    pub fn bm(self: TileKind) u32 {
        return switch (self) {
            .t128x128 => 128,
            .t64x128, .t64x128_sk, .t64x64 => 64,
            .t32x64 => 32,
        };
    }

    pub fn bn(self: TileKind) u32 {
        return switch (self) {
            .t128x128, .t64x128, .t64x128_sk => 128,
            .t64x64, .t32x64 => 64,
        };
    }

    pub fn bk(self: TileKind) u32 {
        return switch (self) {
            .t128x128, .t64x128_sk => 32,
            .t64x128, .t64x64, .t32x64 => 64,
        };
    }

    pub fn ldsBytes(self: TileKind) u32 {
        return switch (self) {
            .t128x128, .t64x64 => 32768,
            .t64x128 => 49152,
            .t64x128_sk, .t32x64 => 24576,
        };
    }
};

pub const GemmConfig = struct {
    tile: TileKind,
    split_k: u32,
};

pub fn cuCountForDevice(device: hal.DeviceHAL, dev_idx: u32) u32 {
    const simd = device.simdCount(dev_idx);
    return @max(@as(u32, 1), simd / 2);
}

pub fn selectConfig(
    cu_count_in: u32,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    k: Kernels,
    partial_bytes: usize,
    force_64x128: bool,
) GemmConfig {
    const cu_count = @max(@as(u32, 1), cu_count_in);
    if (m_tokens == 0 or k_cols == 0 or segs_in.len == 0) {
        return .{ .tile = if (force_64x128 or m_tokens < 128) .t64x128 else .t128x128, .split_k = 1 };
    }

    var n_total: u64 = 0;
    for (segs_in) |sg| n_total += sg.n_rows;
    if (n_total == 0) {
        return .{ .tile = if (force_64x128 or m_tokens < 128) .t64x128 else .t128x128, .split_k = 1 };
    }

    const candidates = [_]TileKind{ .t128x128, .t64x128, .t64x128_sk, .t64x64, .t32x64 };
    var best_cost: f64 = std.math.inf(f64);
    var best_cfg: GemmConfig = .{ .tile = if (force_64x128 or m_tokens < 128) .t64x128 else .t128x128, .split_k = 1 };

    const total_out_elems: u64 = @as(u64, m_tokens) * n_total;
    const cu_f: f64 = @floatFromInt(cu_count);
    const k_f: f64 = @floatFromInt(k_cols);
    const large_a_ws = (@as(u64, m_tokens) * @as(u64, k_cols) * 2 > 4 * 1024 * 1024);

    for (candidates) |tile| {
        if (force_64x128 and tile == .t128x128) continue;
        const has_normal = switch (tile) {
            .t128x128, .t64x128 => true,
            .t64x128_sk => false,
            .t64x64 => k.g64x64 != null,
            .t32x64 => k.g32x64 != null,
        };
        const has_sk = switch (tile) {
            .t64x128_sk => k.g64x128_sk != null and k.sk_reduce != null,
            .t64x64 => k.g64x64_sk != null and k.sk_reduce != null,
            .t32x64 => k.g32x64_sk != null and k.sk_reduce != null,
            else => false,
        };
        if (!has_normal and !has_sk) continue;

        const bm = tile.bm();
        const bn = tile.bn();
        const bk = tile.bk();
        const ntm = (m_tokens + bm - 1) / bm;
        var ntn_sum: u32 = 0;
        for (segs_in) |sg| ntn_sum += (sg.n_rows + bn - 1) / bn;
        const spatial = ntm * ntn_sum;
        if (spatial == 0) continue;
        if (tile == .t64x128_sk and spatial < 12) continue;

        const nk = (k_cols + bk - 1) / bk;
        const m_pad: f64 = @floatFromInt(ntm * bm);
        const n_pad: f64 = @floatFromInt(ntn_sum * bn);
        const work_bytes: f64 = (@as(f64, @floatFromInt(ntn_sum)) * m_pad + @as(f64, @floatFromInt(ntm)) * n_pad) * k_f * 2.0;
        const flops: f64 = m_pad * n_pad * k_f * 2.0;
        const base_work: f64 = work_bytes + flops / 32.0;

        var max_sk: u32 = 1;
        if (has_sk and partial_bytes > 0 and total_out_elems * 4 <= partial_bytes) {
            const by_k: u32 = @max(@as(u32, 1), nk / 4);
            const by_mem: u32 = @intCast(partial_bytes / (total_out_elems * 4));
            max_sk = @min(@as(u32, 16), @min(by_k, by_mem));
            if (max_sk == 0) max_sk = 1;
        }

        var sk: u32 = 1;
        while (sk <= max_sk) : (sk += 1) {
            if (sk == 1 and !has_normal) continue;
            if (sk > 1 and spatial >= 2 * cu_count) break;
            const total_ctas = spatial * sk;
            const waves = (total_ctas + cu_count - 1) / cu_count;
            const k_per = (nk + sk - 1) / sk;
            const imbal: f64 = @as(f64, @floatFromInt(k_per * sk)) / @as(f64, @floatFromInt(nk));
            const occ_factor: f64 = (@as(f64, @floatFromInt(waves)) * cu_f) / @as(f64, @floatFromInt(total_ctas));
            const lat_factor: f64 = if (@as(f64, @floatFromInt(total_ctas)) >= 1.5 * cu_f and tile.ldsBytes() <= 32768) 0.90 else 1.0;
            // In WGP mode (64 KiB LDS per 2 CUs), kernels with >16 KiB LDS are capped at 1 CTA/CU.
            const max_conc: u32 = if (tile.ldsBytes() <= 16384) 2 * cu_count else cu_count;
            const l2_factor: f64 = if (sk > 1 and large_a_ws and total_ctas > max_conc and (total_ctas * 3 >= max_conc * 4)) 0.85 else 1.0;
            // Avoid exact 4 KiB-aligned K-split strides that alias DRAM channels/L2 sets across concurrent splits.
            const k_split_bytes: u32 = (k_cols * 2) / sk;
            const stride_alias: f64 = if (sk > 1 and large_a_ws and k_split_bytes >= 4096 and (k_split_bytes & 4095) == 0) 1.25 else 1.0;

            var cost: f64 = base_work * imbal * occ_factor * lat_factor * l2_factor * stride_alias;
            if (sk > 1) {
                const out_f: f64 = @floatFromInt(total_out_elems);
                cost += (@as(f64, @floatFromInt(sk)) * out_f * 8.0 + out_f * 2.0) + 512.0 * 1024.0;
            }
            if (cost < best_cost) {
                best_cost = cost;
                best_cfg = .{ .tile = tile, .split_k = sk };
            }
        }
    }

    return best_cfg;
}

comptime {
    if (@sizeOf(abi.Hix2DenseGemmSeg) != 48) @compileError("Hix2DenseGemmSeg size mismatch");
    if (@sizeOf(abi.Hix2DenseGemmArgs) != 304) @compileError("Hix2DenseGemmArgs size mismatch");
    if (@sizeOf(SkReduceArgs) != 48) @compileError("SkReduceArgs size mismatch");
}

/// `segs_in[i].g_begin/g_end` are filled here. K must be a multiple of 8; x/W rows 16-byte aligned.
pub fn submit(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    force_64x128: bool,
) !void {
    return submitEx(device, q, k, m_tokens, k_cols, segs_in, force_64x128, .{});
}

pub fn submitEx(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    force_64x128: bool,
    opts: hal.DispatchOpts,
) !void {
    _ = try submitExWithSplitK(device, q, 0, k, m_tokens, k_cols, segs_in, force_64x128, null, null, opts);
}

pub fn submitExWithSplitK(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    dev_idx: u32,
    k: Kernels,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    force_64x128: bool,
    partial_opt: ?PartialBuf,
    silu_scale: ?f32,
    opts: hal.DispatchOpts,
) !LaunchResult {
    const cu_count = cuCountForDevice(device, dev_idx);
    const partial_bytes: usize = if (partial_opt) |p| p.bytes else 0;
    const cfg = selectConfig(cu_count, m_tokens, k_cols, segs_in, k, partial_bytes, force_64x128);
    const bm: u32 = cfg.tile.bm();
    const bn: u32 = cfg.tile.bn();
    const ntm: u32 = (m_tokens + bm - 1) / bm;

    var args: abi.Hix2DenseGemmArgs = std.mem.zeroes(abi.Hix2DenseGemmArgs);
    args.m_tokens = m_tokens;
    args.k_cols = k_cols;
    args.n_seg = @intCast(segs_in.len);

    var g_cur: u32 = 0;
    var part_off: usize = 0;
    for (segs_in, 0..) |sg, i| {
        const tiles = ntm * ((sg.n_rows + bn - 1) / bn);
        args.seg[i] = sg;
        args.seg[i].g_begin = g_cur;
        args.seg[i].g_end = g_cur + tiles;
        if (cfg.split_k > 1) {
            args.seg[i].out_va = partial_opt.?.va + part_off;
            args.seg[i].ldo = sg.n_rows;
            args.seg[i].out_f32 = 1;
            part_off += @as(usize, cfg.split_k) * @as(usize, m_tokens) * @as(usize, sg.n_rows) * @sizeOf(f32);
        }
        g_cur += tiles;
    }
    if (g_cur == 0) return .{ .used_split_k = 1, .applied_silu_scale = false };

    if (cfg.split_k > 1) {
        const sk_kernel = switch (cfg.tile) {
            .t64x128_sk => k.g64x128_sk.?,
            .t64x64 => k.g64x64_sk.?,
            .t32x64 => k.g32x64_sk.?,
            else => unreachable,
        };
        try device.submitKernelEx(q, sk_kernel, .{ g_cur, cfg.split_k, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);

        var red_off: usize = 0;
        const apply_silu: u32 = if (silu_scale != null) 1 else 0;
        const inv_sc: f32 = silu_scale orelse 1.0;
        for (segs_in, 0..) |sg, i| {
            const p_va = partial_opt.?.va + red_off;
            const use_v4 = ((sg.n_rows & 3) == 0) and ((sg.ldo & 3) == 0) and (((p_va | sg.out_va) & 15) == 0);
            const r_args = SkReduceArgs{
                .partial_va = p_va,
                .out_va = sg.out_va,
                .m_tokens = m_tokens,
                .n_rows = sg.n_rows,
                .ldo = sg.ldo,
                .split_k = cfg.split_k,
                .out_f32 = sg.out_f32,
                .apply_silu_scale = apply_silu,
                .inv_scale = inv_sc,
                .pad = if (use_v4) 1 else 0,
            };
            const r_opts: hal.DispatchOpts = if (i == 0)
                .{ .barrier = true, .flush_doorbell = opts.flush_doorbell }
            else
                .{ .barrier = false, .flush_doorbell = opts.flush_doorbell };
            const gx_red: u32 = if (use_v4) (sg.n_rows + 1023) / 1024 else (sg.n_rows + 255) / 256;
            try device.submitKernelEx(
                q,
                k.sk_reduce.?,
                .{ gx_red, m_tokens, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&r_args),
                null,
                r_opts,
            );
            red_off += @as(usize, cfg.split_k) * @as(usize, m_tokens) * @as(usize, sg.n_rows) * @sizeOf(f32);
        }
        return .{ .used_split_k = cfg.split_k, .applied_silu_scale = silu_scale != null };
    }

    const kernel = switch (cfg.tile) {
        .t128x128 => k.g128,
        .t64x128 => k.g64,
        .t64x128_sk => unreachable,
        .t64x64 => k.g64x64.?,
        .t32x64 => k.g32x64.?,
    };
    try device.submitKernelEx(q, kernel, .{ g_cur, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    return .{ .used_split_k = 1, .applied_silu_scale = false };
}

test "selectConfig dynamically adapts tile and split_k across CU counts and shapes" {
    const dummy_k = std.mem.zeroes(hal.KernelDesc);
    const full_k = Kernels{
        .g128 = dummy_k,
        .g64 = dummy_k,
        .g64x64 = dummy_k,
        .g32x64 = dummy_k,
        .g64x128_sk = dummy_k,
        .g64x64_sk = dummy_k,
        .g32x64_sk = dummy_k,
        .sk_reduce = dummy_k,
    };
    const partial_sz: usize = 4 * 1024 * 1024;
    const mkSeg = struct {
        fn seg(n: u32) [1]abi.Hix2DenseGemmSeg {
            return .{.{
                .x_va = 0,
                .w_va = 0,
                .out_va = 0,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = n,
                .ldx = 0,
                .ldo = n,
                .out_f32 = 0,
            }};
        }
    }.seg;

    // Narrow K-heavy hc_down [256, 8192] x [256, 8192]^T uses skinny Split-K on both V620 (72 CU) & XTX (96 CU)
    const c_hc_down_72 = selectConfig(72, 256, 8192, &mkSeg(256), full_k, partial_sz, false);
    try std.testing.expect(c_hc_down_72.tile == .t64x64);
    try std.testing.expect(c_hc_down_72.split_k >= 4);

    const c_hc_down_96 = selectConfig(96, 256, 8192, &mkSeg(256), full_k, partial_sz, false);
    try std.testing.expect(c_hc_down_96.split_k > c_hc_down_72.split_k);

    // Wide short-K hc_up [256, 256] x [8192, 256]^T avoids Split-K
    const c_hc_up = selectConfig(72, 256, 256, &mkSeg(8192), full_k, partial_sz, false);
    try std.testing.expectEqual(@as(u32, 1), c_hc_up.split_k);
    try std.testing.expect(c_hc_up.tile == .t128x128);

    // Router [256, 2048] x [256, 2048]^T uses skinny Split-K
    const c_rtr = selectConfig(72, 256, 2048, &mkSeg(256), full_k, partial_sz, false);
    try std.testing.expect(c_rtr.split_k >= 2);
    try std.testing.expect(c_rtr.tile == .t64x64 or c_rtr.tile == .t32x64);

    // Prefill M=576 hc_down [576, 8192] x [256, 8192]^T uses L2-friendly Split-K >= 6
    const c_hc_down_576 = selectConfig(72, 576, 8192, &mkSeg(256), full_k, partial_sz, false);
    try std.testing.expect(c_hc_down_576.tile == .t64x128_sk or c_hc_down_576.tile == .t64x64);
    try std.testing.expect(c_hc_down_576.split_k >= 6);

    // Mixed batch M=32 PLE kv_proj selects 32x64 tile
    const ple_segs = [_]abi.Hix2DenseGemmSeg{ mkSeg(8192)[0], mkSeg(2048)[0] };
    const c_ple_32 = selectConfig(72, 32, 2048, &ple_segs, full_k, 0, false);
    try std.testing.expect(c_ple_32.tile == .t32x64);
    try std.testing.expectEqual(@as(u32, 1), c_ple_32.split_k);

    // Backward-compatible Kernels without optional skinny/sk fields falls back to g128/g64
    const legacy_k = Kernels{ .g128 = dummy_k, .g64 = dummy_k };
    const c_leg = selectConfig(72, 256, 8192, &mkSeg(256), legacy_k, partial_sz, false);
    try std.testing.expectEqual(@as(u32, 1), c_leg.split_k);
    try std.testing.expect(c_leg.tile == .t64x128);
}
