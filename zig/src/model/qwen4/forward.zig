const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const qwen4_cfg = @import("config.zig");
const ngram = @import("ngram.zig");
const types = @import("types.zig");
const weights = @import("weights.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const qsa_kvstream_mod = @import("qsa_kvstream.zig");
const qsa_ws = @import("qsa_ws.zig");
const dense_gemm = @import("../dense_gemm.zig");
const prefill_heuristics = @import("../prefill_heuristics.zig");
const prof_mod = @import("../../sched/prof.zig");

const q_pipe = types.q_pipe;
const q_par = types.q_par;
const q_sys = types.q_sys;
const SharedStage = types.SharedStage;
const Qwen4RankView = weights.Qwen4RankView;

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

pub const Hix2Qwen4MoeSwigluFwhtV6Args = abi.Hix2Qwen4MoeSwigluFwhtV6Args;

comptime {
    if (@sizeOf(Hix2V6UnrotOut128Args) != 48) @compileError("Hix2V6UnrotOut128Args size mismatch");
    if (@sizeOf(Hix2Qwen4MoeSwigluFwhtV6Args) != 112) @compileError("Hix2Qwen4MoeSwigluFwhtV6Args size mismatch");
}

fn v5InputQuantMatches(a: types.V5WeightHandle, b: types.V5WeightHandle) bool {
    return a.version == b.version and
        a.desc0.k_cols == b.desc0.k_cols and
        a.desc0.rot_in == b.desc0.rot_in and
        a.desc0.col_off == b.desc0.col_off and
        a.desc0.inv_col_scale_va == b.desc0.inv_col_scale_va and
        (!a.isV6() or a.v6_desc0.col_seed == b.v6_desc0.col_seed);
}

fn canUseV5CtaSk4(device: hal.DeviceHAL, dev_idx: u32, m_tokens: u32, r_total: u32, k_cols: u32) bool {
    const max_m: u32 = if (device.gfxTarget(@intCast(dev_idx)) >= 110000) 8 else 4;
    return m_tokens > 0 and m_tokens <= max_m and k_cols >= 512 and r_total <= 16384 and ((r_total + 63) / 64) >= 8;
}

fn chooseV5GemvSplitK(m_tokens: u32, r_total: u32, k_cols: u32) u32 {
    if (m_tokens == 0 or m_tokens > 4 or k_cols < 1024) return 1;
    const g_r = (r_total + 63) / 64;
    var sk: u32 = if (g_r <= 32) 4 else if (g_r <= 64) 2 else 1;
    while (sk > 1 and @as(u64, sk) * m_tokens * r_total > hi2_v5.V5_SPLITK_MAX_ELEMS) {
        sk /= 2;
    }
    return sk;
}

fn deviceCuCount(device: hal.DeviceHAL, dev_idx: u32) u32 {
    const simd_cnt = device.simdCount(dev_idx);
    return if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
}

const DenseGemmKind = enum { v5, v6 };

const DenseGemmCfg = struct {
    bm: u32,
    sk: u32,
};

fn chooseDenseSplitKForBm(
    kind: DenseGemmKind,
    bm: u32,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
) u32 {
    const nchunks: u32 = switch (kind) {
        .v5 => k_cols / 128,
        .v6 => k_cols / 16,
    };
    switch (kind) {
        .v5 => if (nchunks < 8) return 1,
        .v6 => if (nchunks < 16 or k_cols < 512) return 1,
    }
    const gx = (m_tokens + bm - 1) / bm;
    const g_r = (r_total + 63) / 64;
    const gy: u32 = switch (kind) {
        .v5 => (g_r + 3) / 4,
        .v6 => g_r,
    };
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

fn chooseDenseGemmConfig(
    kind: DenseGemmKind,
    m_tokens: u32,
    r_total: u32,
    k_cols: u32,
    cu_count: u32,
    max_partial_elems: usize,
) DenseGemmCfg {
    if (m_tokens <= 16) {
        return .{
            .bm = 16,
            .sk = chooseDenseSplitKForBm(kind, 16, m_tokens, r_total, k_cols, cu_count, max_partial_elems),
        };
    }
    const g_r = (r_total + 63) / 64;
    const eff_cu: u32 = if (cu_count > 0) cu_count else 72;
    if (m_tokens >= 48) {
        const gx64 = (m_tokens + 63) / 64;
        const ctas64: u32 = switch (kind) {
            .v5 => gx64 * ((g_r + 3) / 4),
            .v6 => gx64 * g_r,
        };
        const sk64 = chooseDenseSplitKForBm(kind, 64, m_tokens, r_total, k_cols, cu_count, max_partial_elems);
        const threshold: u32 = switch (kind) {
            .v5 => cu_count,
            .v6 => eff_cu,
        };
        if (ctas64 * sk64 >= threshold) {
            return .{ .bm = 64, .sk = sk64 };
        }
    }
    return .{
        .bm = 32,
        .sk = chooseDenseSplitKForBm(kind, 32, m_tokens, r_total, k_cols, cu_count, max_partial_elems),
    };
}

fn v5DenseUsesSplitK(device: hal.DeviceHAL, dev_idx: u32, vh: types.V5WeightHandle, m_tokens: u32) bool {
    if (vh.isV6()) return false;
    const d0 = vh.desc0;
    if (canUseV5CtaSk4(device, dev_idx, m_tokens, d0.r_total, d0.k_cols)) return false;
    if (m_tokens <= 4) {
        return chooseV5GemvSplitK(m_tokens, d0.r_total, d0.k_cols) > 1;
    }
    const cfg = chooseDenseGemmConfig(
        .v5,
        m_tokens,
        d0.r_total,
        d0.k_cols,
        deviceCuCount(device, dev_idx),
        hi2_v5.V5_SPLITK_MAX_ELEMS,
    );
    return cfg.sk > 1;
}

fn submitDenseExWithMode(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    w_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    allow_tiled: bool,
    opts: hal.DispatchOpts,
) !void {
    const use_tiled_dense = allow_tiled and ((m_tokens > 32) or (m_tokens >= 12 and self.cfg.max_chunk > 32));
    if (use_tiled_dense and n_rows >= 32 and (k_cols & 7) == 0) {
        const seg = [_]abi.Hix2DenseGemmSeg{.{
            .x_va = x_va,
            .w_va = w_va,
            .out_va = out_va,
            .g_begin = 0,
            .g_end = 0,
            .n_rows = n_rows,
            .ldx = k_cols,
            .ldo = n_rows,
            .out_f32 = 0,
        }};
        _ = try submitDenseExSplitK(self, rk, m_tokens, k_cols, &seg, null, opts);
        return;
    }
    const args = abi.Hix2DenseGemvArgs{
        .x_va = x_va,
        .w_va = w_va,
        .out_f16_va = out_va,
        .out_f32_va = 0,
        .m_tokens = m_tokens,
        .n_rows = n_rows,
        .k_cols = k_cols,
        .use_slc = 0,
    };
    if (m_tokens >= 2 and n_rows >= 4) {
        const gx: u32 = (n_rows + 3) / 4;
        const gy: u32 = (m_tokens + 7) / 8;
        try self.device.submitKernelEx(rk.q, rk.k.dense_gemv_m8, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
        return;
    }
    try self.device.submitKernelEx(rk.q, rk.k.dense_gemv, .{ (n_rows + 1) / 2, m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
}

pub fn submitDenseEx(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    w_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    opts: hal.DispatchOpts,
) !void {
    return submitDenseExWithMode(self, rk, x_va, w_va, out_va, m_tokens, n_rows, k_cols, true, opts);
}

fn submitDenseExSplitK(
    self: anytype,
    rk: Qwen4RankView,
    m_tokens: u32,
    k_cols: u32,
    segs: []const abi.Hix2DenseGemmSeg,
    silu_scale: ?f32,
    opts: hal.DispatchOpts,
) !dense_gemm.LaunchResult {
    return dense_gemm.submitExWithSplitK(
        self.device,
        rk.q,
        rk.dev_idx,
        rk.k.dense_gemm,
        m_tokens,
        k_cols,
        segs,
        false,
        .{ .va = rk.scratch.dense_sk_partial.va, .bytes = rk.scratch.dense_sk_partial.size },
        silu_scale,
        opts,
    );
}

fn submitV5FwhtQuantArgs(
    self: anytype,
    rk: Qwen4RankView,
    fq_args: abi.Hix2FwhtQuantI8Args,
    opts: hal.DispatchOpts,
) !void {
    const tiles = fq_args.k_cols >> 7;
    if (fq_args.n_rows > 1 and tiles > 0 and tiles <= 4) {
        const rows_per_cta = 8 / tiles;
        const grid_x = (fq_args.n_rows + rows_per_cta - 1) / rows_per_cta;
        try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant_multirow, .{ grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq_args), null, opts);
        return;
    }
    try self.device.submitKernelEx(rk.q, rk.k.v5_fwht_quant, .{ fq_args.n_rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq_args), null, opts);
}

pub fn submitV5FwhtQuant(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    vh: types.V5WeightHandle,
    out_i8_va: u64,
    out_sc_va: u64,
    m_tokens: u32,
    opts: hal.DispatchOpts,
) !void {
    const d0 = vh.desc0;
    const fq_args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_va,
        .inv_col_scale_va = d0.inv_col_scale_va,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = out_i8_va,
        .out_sc_va = out_sc_va,
        .n_rows = m_tokens,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = d0.k_cols,
        .rot_in = d0.rot_in,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = d0.col_off,
        .seed = if (vh.isV6()) vh.v6_desc0.col_seed else abi.HIX2_SEED_COL,
    };
    try submitV5FwhtQuantArgs(self, rk, fq_args, opts);
}

pub const V5DenseMatmulOp = struct {
    x_i8_va: u64,
    x_sc_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    out_stride: u32,
    out_f32: bool = false,
};

fn makeV5GemvArgs(
    x_i8_va: u64,
    x_sc_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
    use_slc: u32,
) abi.Hix2V5GemvA8Args {
    return .{
        .x_i8_va = x_i8_va,
        .x_sc_va = x_sc_va,
        .desc_va = vh.descs.va,
        .router_ids_va = 0,
        .out_va = out_va,
        .m_tokens = m_tokens,
        .out_stride = out_stride,
        .expert_mod = 1,
        .x_src_div = 1,
        .out_f32 = if (out_f32) @as(u32, 1) else 0,
        .use_slc = use_slc,
    };
}

fn makeV5GemmArgs(
    x_i8_va: u64,
    x_sc_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
    split_k: u32,
) abi.Hix2V5GemmA8Args {
    return .{
        .x_i8_va = x_i8_va,
        .x_sc_va = x_sc_va,
        .sorted_ids_va = 0,
        .cta_info_va = 0,
        .num_ctas_va = 0,
        .descs_va = vh.descs.va,
        .out_va = out_va,
        .pairs = m_tokens,
        .x_src_div = 1,
        .out_stride = out_stride,
        .expert_mod = 1,
        .out_f32 = if (out_f32) 1 else 0,
        .split_k = split_k,
    };
}

fn makeV5SplitKReduceArgs(
    partial_va: u64,
    row_scale_va: u64,
    x_sc_va: u64,
    out_va: u64,
    m_tokens: u32,
    r_total: u32,
    out_stride: u32,
    split_k: u32,
    out_f32: bool,
) abi.Hix2V5SplitKReduceArgs {
    return .{
        .partial_va = partial_va,
        .row_scale_va = row_scale_va,
        .x_sc_va = x_sc_va,
        .out_va = out_va,
        .m_tokens = m_tokens,
        .r_total = r_total,
        .out_stride = out_stride,
        .split_k = split_k,
        .out_f32 = if (out_f32) 1 else 0,
        .pad = 0,
    };
}

pub fn submitV5DenseMatmulGroup(
    self: anytype,
    rk: Qwen4RankView,
    m_tokens: u32,
    ops: []const V5DenseMatmulOp,
    first_opts: hal.DispatchOpts,
) !void {
    std.debug.assert(ops.len <= types.v5_splitk_slots);
    var sks: [types.v5_splitk_slots]u32 = @splat(1);
    var sk_is_v6: [types.v5_splitk_slots]bool = @splat(false);
    var any_splitk = false;
    const cu_count = deviceCuCount(self.device, rk.dev_idx);

    for (ops, 0..) |op, i| {
        const d0 = op.vh.desc0;
        const g_r = (d0.r_total + 63) / 64;
        const opts = if (i == 0) first_opts else q_par;
        if (op.vh.isV6()) {
            if (m_tokens <= 8) {
                const n_rt: u32 = (d0.r_total + 15) / 16;
                const n_kt: u32 = d0.k_cols / 16;
                const use_slc_v6: u32 = if (m_tokens == 1 and d0.r_total > 16384) 1 else 0;
                const dv_args = makeV5GemvArgs(op.x_i8_va, op.x_sc_va, op.vh, op.out_va, m_tokens, op.out_stride, op.out_f32, use_slc_v6);
                if (m_tokens >= 2) {
                    const v6_soa = (op.vh.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                    const m_blk: u32 = if (v6_soa) 128 else 256;
                    const m_kern = if (m_tokens <= 4)
                        rk.k.v6_gemv_a8_m4
                    else if (m_tokens <= 6)
                        rk.k.v6_gemv_a8_m6
                    else
                        rk.k.v6_gemv_a8_m8;
                    try self.device.submitKernelEx(rk.q, m_kern, .{ n_rt, 1, 1 }, .{ m_blk, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
                } else if (n_kt <= 16) {
                    const gx_sk: u32 = if (n_kt <= 8) (n_rt + 3) / 4 else (n_rt + 1) / 2;
                    try self.device.submitKernelEx(rk.q, rk.k.v6_gemv_a8_smallk, .{ gx_sk, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
                } else if (d0.k_cols >= 512 and d0.r_total <= 16384) {
                    try self.device.submitKernelEx(rk.q, rk.k.v6_gemv_a8_cta_sk4, .{ n_rt, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
                } else {
                    try self.device.submitKernelEx(rk.q, rk.k.v6_gemv_a8, .{ n_rt, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
                }
            } else {
                const v6_cfg = chooseDenseGemmConfig(.v6, m_tokens, d0.r_total, d0.k_cols, cu_count, hi2_v5.V5_SPLITK_MAX_ELEMS);
                const bm: u32 = v6_cfg.bm;
                const sk: u32 = v6_cfg.sk;
                sks[i] = sk;
                sk_is_v6[i] = true;
                if (sk > 1) any_splitk = true;
                const gx = (m_tokens + bm - 1) / bm;
                const mm_args = makeV5GemmArgs(
                    op.x_i8_va,
                    op.x_sc_va,
                    op.vh,
                    if (sk > 1) rk.scratch.v5_splitk_partials[i].va else op.out_va,
                    m_tokens,
                    if (sk > 1) d0.r_total else op.out_stride,
                    op.out_f32,
                    sk,
                );
                const v6_bk = op.vh.v6_desc0.blk_k;
                const v6_soa = (op.vh.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                const v6_plain8 = (op.vh.v6_desc0.uniform_cid == 23);
                const use_v6_bn128_geom = (bm == 64 and sk == 1 and self.device.gfxTarget(@intCast(rk.dev_idx)) < 110000 and
                    (v6_bk == 0 or (v6_bk >= 128 and (v6_bk & 127) == 0)) and
                    d0.r_total >= 128 and (d0.r_total & 127) == 0);
                const use_v6_bn128 = use_v6_bn128_geom and !v6_soa;
                const use_v6_bn128_plain8 = use_v6_bn128_geom and v6_soa and v6_plain8;
                const use_v6_bn128_any = use_v6_bn128 or use_v6_bn128_plain8;
                const kern = if (use_v6_bn128_plain8)
                    rk.k.v6_gemm_a8_bm64_bn128_plain8
                else if (use_v6_bn128)
                    rk.k.v6_gemm_a8_bm64_bn128
                else switch (bm) {
                    16 => if (sk > 1) rk.k.v6_gemm_a8_bm16_splitk else rk.k.v6_gemm_a8_bm16,
                    64 => if (sk > 1) rk.k.v6_gemm_a8_bm64_splitk else rk.k.v6_gemm_a8_bm64,
                    else => if (sk > 1) rk.k.v6_gemm_a8_splitk else rk.k.v6_gemm_a8,
                };
                const v6_nt: u32 = if (use_v6_bn128_any) 256 else if (bm == 64 or self.device.gfxTarget(@intCast(rk.dev_idx)) >= 110000) 128 else 64;
                const mm_grid: [3]u32 = if (use_v6_bn128_any)
                    .{ (d0.r_total + 127) / 128, gx, 1 }
                else
                    .{ gx, g_r, sk };
                try self.device.submitKernelEx(rk.q, kern, mm_grid, .{ v6_nt, 1, 1 }, 0, std.mem.asBytes(&mm_args), null, opts);
            }
            continue;
        }
        if (canUseV5CtaSk4(self.device, rk.dev_idx, m_tokens, d0.r_total, d0.k_cols)) {
            const dv_args = makeV5GemvArgs(op.x_i8_va, op.x_sc_va, op.vh, op.out_va, m_tokens, op.out_stride, op.out_f32, 1);
            const use_m8 = (m_tokens > 4);
            try self.device.submitKernelEx(
                rk.q,
                if (use_m8) rk.k.v5_gemv_a8_cta_sk4_m8 else rk.k.v5_gemv_a8_cta_sk4,
                .{ g_r, 1, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&dv_args),
                null,
                opts,
            );
            continue;
        }
        const cfg: DenseGemmCfg = if (m_tokens <= 4)
            .{ .bm = 1, .sk = chooseV5GemvSplitK(m_tokens, d0.r_total, d0.k_cols) }
        else
            chooseDenseGemmConfig(.v5, m_tokens, d0.r_total, d0.k_cols, cu_count, hi2_v5.V5_SPLITK_MAX_ELEMS);
        const sk: u32 = cfg.sk;
        sks[i] = sk;
        if (sk > 1) any_splitk = true;

        if (m_tokens <= 4) {
            const dv_args = makeV5GemvArgs(
                op.x_i8_va,
                op.x_sc_va,
                op.vh,
                if (sk > 1) rk.scratch.v5_splitk_partials[i].va else op.out_va,
                m_tokens,
                if (sk > 1) d0.r_total else op.out_stride,
                if (sk > 1) false else op.out_f32,
                1,
            );
            const kern = if (sk > 1) rk.k.v5_gemv_a8_splitk else rk.k.v5_gemv_a8;
            try self.device.submitKernelEx(rk.q, kern, .{ g_r, (m_tokens + 3) / 4, sk }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dv_args), null, opts);
        } else {
            const bm: u32 = cfg.bm;
            const gx = (m_tokens + bm - 1) / bm;
            const gy = (g_r + 3) / 4;
            const mm_args = makeV5GemmArgs(
                op.x_i8_va,
                op.x_sc_va,
                op.vh,
                if (sk > 1) rk.scratch.v5_splitk_partials[i].va else op.out_va,
                m_tokens,
                if (sk > 1) d0.r_total else op.out_stride,
                op.out_f32,
                sk,
            );
            const kern = switch (bm) {
                16 => if (sk > 1) rk.k.v5_gemm_a8_bm16_splitk else rk.k.v5_gemm_a8_bm16,
                64 => if (sk > 1) rk.k.v5_gemm_a8_bm64_splitk else rk.k.v5_gemm_a8_bm64,
                else => if (sk > 1) rk.k.v5_gemm_a8_splitk else rk.k.v5_gemm_a8,
            };
            try self.device.submitKernelEx(rk.q, kern, .{ gx, gy, sk }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), null, opts);
        }
    }

    if (!any_splitk) return;
    var first_red = true;
    for (ops, 0..) |op, i| {
        const sk = sks[i];
        if (sk <= 1) continue;
        const d0 = op.vh.desc0;
        const red_args = makeV5SplitKReduceArgs(
            rk.scratch.v5_splitk_partials[i].va,
            if (sk_is_v6[i] and op.vh.needsPostUnrotRowScale()) 0 else d0.row_scale_va,
            op.x_sc_va,
            op.out_va,
            m_tokens,
            d0.r_total,
            op.out_stride,
            sk,
            op.out_f32,
        );
        try self.device.submitKernelEx(
            rk.q,
            if (sk_is_v6[i]) rk.k.v6_splitk_reduce else rk.k.v5_splitk_reduce,
            .{ (d0.r_total + 255) / 256, m_tokens, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&red_args),
            null,
            if (first_red) q_pipe else q_par,
        );
        first_red = false;
    }
}

pub fn submitV5DenseMatmul(
    self: anytype,
    rk: Qwen4RankView,
    x_i8_va: u64,
    x_sc_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
    opts: hal.DispatchOpts,
) !void {
    try submitV5DenseMatmulGroup(self, rk, m_tokens, &.{.{
        .x_i8_va = x_i8_va,
        .x_sc_va = x_sc_va,
        .vh = vh,
        .out_va = out_va,
        .out_stride = out_stride,
        .out_f32 = out_f32,
    }}, opts);
}

pub fn submitV5Unrot(
    self: anytype,
    rk: Qwen4RankView,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
    opts: hal.DispatchOpts,
) !void {
    const d0 = vh.desc0;
    if (d0.rot_out <= 1) return;
    const eff_stride: u32 = if (out_stride == d0.r_total or m_tokens == 1) 0 else out_stride;
    const tiles_out = m_tokens * (d0.r_total >> 7);
    if (vh.isV6()) {
        const u6_args = Hix2V6UnrotOut128Args{
            .in_va = out_va,
            .out_va = out_va,
            .row_scale_va = if (vh.needsPostUnrotRowScale()) d0.row_scale_va else 0,
            .m_tokens = m_tokens,
            .n_cols = d0.r_total,
            .row_off = d0.row_off,
            .seed = vh.v6_desc0.row_seed,
            .is_f32 = if (out_f32) 1 else 0,
            .out_stride = eff_stride,
        };
        try self.device.submitKernelEx(rk.q, rk.k.v6_unrot_out_128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u6_args), null, opts);
        return;
    }
    const row_seed: u32 = abi.HIX2_SEED_ROW;
    const u_args = abi.Hix2UnrotOut128Args{
        .in_va = out_va,
        .out_va = out_va,
        .m_tokens = m_tokens,
        .n_cols = d0.r_total,
        .row_off = d0.row_off,
        .seed = row_seed,
        .is_f32 = if (out_f32) 1 else 0,
        .out_stride = eff_stride,
    };
    try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null, opts);
}

fn submitV5UnrotSubslice(
    self: anytype,
    rk: Qwen4RankView,
    buf_va: u64,
    m_tokens: u32,
    n_cols: u32,
    row_off: u32,
    out_stride: u32,
    row_seed: u32,
    opts: hal.DispatchOpts,
) !void {
    const tiles_out = m_tokens * (n_cols >> 7);
    if (tiles_out == 0) return;
    const eff_stride: u32 = if (out_stride == n_cols and m_tokens == 1) 0 else out_stride;
    const u_args = abi.Hix2UnrotOut128Args{
        .in_va = buf_va,
        .out_va = buf_va,
        .m_tokens = m_tokens,
        .n_cols = n_cols,
        .row_off = row_off,
        .seed = row_seed,
        .is_f32 = 0,
        .out_stride = eff_stride,
    };
    try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (tiles_out + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&u_args), null, opts);
}

fn submitW13Unrot(
    self: anytype,
    rk: Qwen4RankView,
    w13: types.V5WeightHandle,
    inter_loc: u32,
    w13_part_off: u32,
    gu_va: u64,
    pairs: u32,
    opts: hal.DispatchOpts,
) !void {
    if (w13.desc0.rot_out <= 1) return;
    const row_seed: u32 = if (w13.isV6()) w13.v6_desc0.row_seed else abi.HIX2_SEED_ROW;
    if (self.tp_world == 1) {
        try submitV5UnrotSubslice(self, rk, gu_va, pairs, 2 * inter_loc, w13.desc0.row_off, 2 * inter_loc, row_seed, opts);
        return;
    }
    try submitV5UnrotSubslice(self, rk, gu_va, pairs, inter_loc, w13_part_off, 2 * inter_loc, row_seed, opts);
    try submitV5UnrotSubslice(self, rk, gu_va + @as(u64, inter_loc) * 2, pairs, inter_loc, rk.w.mc.intermediate_size + w13_part_off, 2 * inter_loc, row_seed, q_par);
}

pub fn submitV5Dense(
    self: anytype,
    rk: Qwen4RankView,
    x_va: u64,
    vh: types.V5WeightHandle,
    out_va: u64,
    m_tokens: u32,
    out_stride: u32,
    out_f32: bool,
) !void {
    try submitV5FwhtQuant(self, rk, x_va, vh, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tokens, q_pipe);
    try submitV5DenseMatmul(self, rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
    try submitV5Unrot(self, rk, vh, out_va, m_tokens, out_stride, out_f32, q_pipe);
}

pub fn advanceSharedExpert(
    self: anytype,
    rk: Qwen4RankView,
    state: *SharedStage,
    moe: types.LayerMoeWeights,
    m: u32,
    opts: hal.DispatchOpts,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const sh_inter: u32 = moe.sh_inter_local;
    const up_matched = v5InputQuantMatches(moe.sh_gate, moe.sh_up);
    const up_i8_va = if (up_matched) rk.scratch.sh_x_i8.va else rk.scratch.aux_x_i8_0.va;
    const up_sc_va = if (up_matched) rk.scratch.sh_x_sc.va else rk.scratch.aux_x_sc_0.va;
    const sh_up_out_va = rk.scratch.sh_gu.va + @as(u64, sh_inter) * 2;

    switch (state.*) {
        .fwht_in => {
            try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, moe.sh_gate, rk.scratch.sh_x_i8.va, rk.scratch.sh_x_sc.va, m, opts);
            if (!up_matched) {
                try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, moe.sh_up, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, m, q_par);
            }
            state.* = .gate_up_mm;
        },
        .gate_up_mm => {
            try submitV5DenseMatmulGroup(self, rk, m, &.{
                .{ .x_i8_va = rk.scratch.sh_x_i8.va, .x_sc_va = rk.scratch.sh_x_sc.va, .vh = moe.sh_gate, .out_va = rk.scratch.sh_gu.va, .out_stride = 2 * sh_inter },
                .{ .x_i8_va = up_i8_va, .x_sc_va = up_sc_va, .vh = moe.sh_up, .out_va = sh_up_out_va, .out_stride = 2 * sh_inter },
            }, opts);
            state.* = if (moe.sh_gate.desc0.rot_out > 1 or moe.sh_up.desc0.rot_out > 1) .gate_up_unrot else .fwht_down;
        },
        .gate_up_unrot => {
            var used_first = false;
            if (moe.sh_gate.desc0.rot_out > 1) {
                try submitV5Unrot(self, rk, moe.sh_gate, rk.scratch.sh_gu.va, m, 2 * sh_inter, false, opts);
                used_first = true;
            }
            if (moe.sh_up.desc0.rot_out > 1) {
                try submitV5Unrot(self, rk, moe.sh_up, sh_up_out_va, m, 2 * sh_inter, false, if (used_first) q_par else opts);
            }
            state.* = .fwht_down;
        },
        .fwht_down => {
            const fw_sh = abi.Hix2FwhtQuantI8Args{
                .x_va = rk.scratch.sh_gu.va,
                .inv_col_scale_va = moe.sh_down.desc0.inv_col_scale_va,
                .experts_desc_va = 0,
                .router_ids_va = 0,
                .out_i8_va = rk.scratch.sh_x_i8.va,
                .out_sc_va = rk.scratch.sh_x_sc.va,
                .n_rows = m,
                .x_src_div = 1,
                .expert_mod = 1,
                .k_cols = sh_inter,
                .rot_in = moe.sh_down.desc0.rot_in,
                .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
                .gate_cap = 0.0,
                .up_cap = 0.0,
                .col_off = moe.sh_down.desc0.col_off,
                .seed = if (moe.sh_down.isV6()) moe.sh_down.v6_desc0.col_seed else abi.HIX2_SEED_COL,
            };
            try submitV5FwhtQuantArgs(self, rk, fw_sh, opts);
            state.* = .down_mm;
        },
        .down_mm => {
            try submitV5DenseMatmul(self, rk, rk.scratch.sh_x_i8.va, rk.scratch.sh_x_sc.va, moe.sh_down, rk.scratch.sh_out.va, m, H, false, opts);
            state.* = if (moe.sh_down.desc0.rot_out > 1) .down_unrot else .done;
        },
        .down_unrot => {
            try submitV5Unrot(self, rk, moe.sh_down, rk.scratch.sh_out.va, m, H, false, opts);
            state.* = .done;
        },
        .done => {},
    }
}

fn maybeAdvanceShared(
    self: anytype,
    rk: Qwen4RankView,
    sh_state: ?*SharedStage,
    moe: types.LayerMoeWeights,
    m_shared: u32,
) !void {
    if (sh_state) |ss| {
        try advanceSharedExpert(self, rk, ss, moe, m_shared, q_par);
    }
}

fn submitMoeW13SwigluFwht(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    rids_va: u64,
    pairs: u32,
    m_tokens: u32,
    sh_state: ?*SharedStage,
    has_sorted_pairs: bool,
) !void {
    const inter: u32 = lw.moe.inter_local;
    const n_exp: u32 = rk.w.mc.n_routed_experts;
    const tiles: u32 = inter >> 7;
    const is_v6_moe = lw.moe.w13.isV6() or lw.moe.w2.isV6();
    if (lw.moe.w2.desc0.rot_in == 128 and (inter & 127) == 0 and tiles >= 1 and
        (lw.moe.w13.desc0.rot_out <= 1 or lw.moe.w13.desc0.rot_out == 128))
    {
        const row_off_gate: u32 = if (self.tp_world == 1) lw.moe.w13.desc0.row_off else lw.moe.w13_part_off;
        const row_off_up: u32 = if (self.tp_world == 1)
            (lw.moe.w13.desc0.row_off + inter)
        else
            (rk.w.mc.intermediate_size + lw.moe.w13_part_off);
        const gx: u32 = if (tiles <= 4) blk: {
            const rows_per_cta: u32 = switch (tiles) {
                4 => 2,
                2 => 4,
                1 => 8,
                else => 2,
            };
            break :blk (pairs + rows_per_cta - 1) / rows_per_cta;
        } else pairs;
        if (is_v6_moe) {
            const ep_bits: u32 = if (rk.w.sh.moe_ep)
                ((@as(u32, rk.w.sh.moe_ep_world) << 8) | (@as(u32, rk.w.sh.moe_ep_rank) << 16))
            else
                0;
            const use_compact_v6 = has_sorted_pairs and tiles <= 5;
            const sf_v6_args = Hix2Qwen4MoeSwigluFwhtV6Args{
                .gu_va = rk.scratch.gu.va,
                .w13_descs_va = if (lw.moe.w13.isV6()) lw.moe.w13.descs.va else 0,
                .w2_descs_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .pairs = pairs,
                .expert_mod = n_exp,
                .k_cols = inter,
                .row_off_gate = row_off_gate,
                .row_off_up = row_off_up,
                .col_off = lw.moe.w2.desc0.col_off,
                .rot_in = lw.moe.w2.desc0.rot_in,
                .rot_out = lw.moe.w13.desc0.rot_out,
                .col_seed = if (lw.moe.w2.isV6()) lw.moe.w2.v6_desc0.col_seed else abi.HIX2_SEED_COL,
                .row_seed = if (lw.moe.w13.isV6()) lw.moe.w13.v6_desc0.row_seed else abi.HIX2_SEED_ROW,
                .flags = (if (lw.moe.w2.isV6()) @as(u32, 0) else 1) | ep_bits,
                .pad = 0,
                .sorted_ids_va = if (use_compact_v6) rk.scratch.srt.va else 0,
                .num_ctas_va = if (use_compact_v6) rk.scratch.ncta.va else 0,
            };
            if (use_compact_v6) {
                const cu_count: u32 = deviceCuCount(self.device, rk.dev_idx);
                const gx_compact: u32 = @max(@as(u32, 1), @min(cu_count * 8, (pairs + 7) / 8));
                try self.device.submitKernelEx(rk.q, rk.k.moe_unrot_swiglu_fwht_v6_i8, .{ gx_compact, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sf_v6_args), null, q_pipe);
            } else {
                try self.device.submitKernelEx(rk.q, rk.k.moe_unrot_swiglu_fwht_v6_i8, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sf_v6_args), null, q_pipe);
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
            return;
        } else if (tiles <= 4) {
            const sf_args = abi.Hix2Qwen4MoeSwigluFwhtArgs{
                .gu_va = rk.scratch.gu.va,
                .experts_desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = rk.scratch.x_sc.va,
                .pairs = pairs,
                .expert_mod = n_exp,
                .k_cols = inter,
                .row_off_gate = row_off_gate,
                .row_off_up = row_off_up,
                .col_off = lw.moe.w2.desc0.col_off,
                .rot_out = lw.moe.w13.desc0.rot_out,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.moe_unrot_swiglu_fwht_i8, .{ gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sf_args), null, q_pipe);
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
            return;
        }
    }

    if (lw.moe.w13.desc0.rot_out > 1) {
        try submitW13Unrot(self, rk, lw.moe.w13, inter, lw.moe.w13_part_off, rk.scratch.gu.va, pairs, q_pipe);
        try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
    }

    const fw2 = abi.Hix2FwhtQuantI8Args{
        .x_va = rk.scratch.gu.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = if (is_v6_moe) 0 else lw.moe.w2.descs.va,
        .router_ids_va = if (is_v6_moe) 0 else rids_va,
        .out_i8_va = rk.scratch.x_i8.va,
        .out_sc_va = rk.scratch.x_sc.va,
        .n_rows = pairs,
        .x_src_div = 1,
        .expert_mod = if (is_v6_moe) 1 else n_exp,
        .k_cols = inter,
        .rot_in = lw.moe.w2.desc0.rot_in,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = lw.moe.w2.desc0.col_off,
        .seed = if (lw.moe.w2.isV6()) lw.moe.w2.v6_desc0.col_seed else abi.HIX2_SEED_COL,
    };
    try submitV5FwhtQuantArgs(self, rk, fw2, q_pipe);
    try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
}

fn canDeferW2Unrot(
    w: usize,
    need_sub_batches: bool,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    H: u32,
    top_k: u32,
) bool {
    return w > 1 and !need_sub_batches and rk.w.sh.moe_ep and
        lw.moe.w2.isV6() and lw.moe.w2.desc0.rot_out == 128 and
        (H & 127) == 0 and top_k <= 16;
}

pub fn submitRoutedMoe(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    blk_in_va: u64,
    rids_va: u64,
    r_out_va: u64,
    m_tokens: u32,
    pairs: u32,
    sh_state: ?*SharedStage,
    early_fwht_w13: bool,
    defer_w2_unrot: bool,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const top_k: u32 = mc.num_experts_per_tok;
    const n_exp: u32 = mc.n_routed_experts;
    const inter: u32 = lw.moe.inter_local;
    const gr13: u32 = (2 * inter + 63) / 64;
    const gr2: u32 = (H + 63) / 64;
    const pair_q = lw.moe.w13.needs_pair_quant;
    const w13_x_src_div: u32 = if (pair_q) 1 else top_k;

    if (!early_fwht_w13) {
        const fw13 = abi.Hix2FwhtQuantI8Args{
            .x_va = blk_in_va,
            .inv_col_scale_va = if (pair_q) 0 else lw.moe.w13.desc0.inv_col_scale_va,
            .experts_desc_va = if (pair_q) lw.moe.w13.descs.va else 0,
            .router_ids_va = if (pair_q) rids_va else 0,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
            .n_rows = if (pair_q) pairs else m_tokens,
            .x_src_div = if (pair_q) top_k else 1,
            .expert_mod = if (pair_q) n_exp else 1,
            .k_cols = H,
            .rot_in = lw.moe.w13.desc0.rot_in,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = lw.moe.w13.desc0.col_off,
            .seed = if (lw.moe.w13.isV6()) lw.moe.w13.v6_desc0.col_seed else abi.HIX2_SEED_COL,
        };
        try submitV5FwhtQuantArgs(self, rk, fw13, q_pipe);
    }

    const is_v6_moe = lw.moe.w13.isV6();
    const is_ep = rk.w.sh.moe_ep;
    const ep_bits: u32 = if (is_ep)
        ((@as(u32, rk.w.sh.moe_ep_world) << 8) | (@as(u32, rk.w.sh.moe_ep_rank) << 16))
    else
        0;
    const n_exp_local: u32 = if (is_ep) rk.w.sh.n_routed_experts_local else n_exp;
    const use_v6_grouped = ((m_tokens >= 2 or is_ep) and is_v6_moe and pairs > 0 and pairs <= 128 and
        rk.scratch.cta.size >= pairs * @sizeOf(abi.Hix2MoeUniqueGroup));
    if (m_tokens <= 8 and (!is_ep or use_v6_grouped)) {
        if (!early_fwht_w13) {
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        }

        const use_v5_grouped = (m_tokens >= 5 and !is_v6_moe and pairs > 0 and pairs <= 64 and
            rk.scratch.cta.size >= pairs * @sizeOf(abi.Hix2MoeUniqueGroup));

        if (use_v6_grouped or use_v5_grouped) {
            const grp_args = abi.Hix2Qwen4MoeGroupSmallMArgs{
                .router_ids_va = rids_va,
                .groups_va = rk.scratch.cta.va,
                .num_uniq_va = rk.scratch.ncta.va,
                .pairs = pairs,
                .top_k = top_k,
                .expert_mod = n_exp,
                .pad = (if (use_v6_grouped) @as(u32, 2) else 0) | ep_bits,
            };
            try self.device.submitKernelEx(
                rk.q,
                rk.k.moe_group_small_m,
                .{ 1, 1, 1 },
                .{ 64, 1, 1 },
                0,
                std.mem.asBytes(&grp_args),
                null,
                q_pipe,
            );

            const g13_args = abi.Hix2V5GemvA8GroupedArgs{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w13.descs.va,
                .groups_va = rk.scratch.cta.va,
                .num_uniq_va = rk.scratch.ncta.va,
                .out_va = rk.scratch.gu.va,
                .out_stride = 2 * inter,
                .out_f32 = 0,
                .use_slc = if (use_v6_grouped) @as(u32, 0) else 1,
                .x_is_pid = if (w13_x_src_div == 1) 1 else 0,
            };
            if (use_v6_grouped) {
                const w13_soa = (lw.moe.w13.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                const w13_blk: u32 = if (w13_soa) 128 else 256;
                try self.device.submitKernelEx(
                    rk.q,
                    rk.k.v6_gemv_a8_grouped,
                    .{ (2 * inter + 15) / 16, pairs, 1 },
                    .{ w13_blk, 1, 1 },
                    0,
                    std.mem.asBytes(&g13_args),
                    null,
                    q_pipe,
                );
            } else {
                const use_sk4_13 = (lw.moe.w13.desc0.k_cols >= 512);
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_sk4_13) rk.k.v5_gemv_a8_cta_sk4_grouped else rk.k.v5_gemv_a8_grouped,
                    .{ gr13, pairs, 1 },
                    .{ if (use_sk4_13) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&g13_args),
                    null,
                    q_pipe,
                );
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);

            try submitMoeW13SwigluFwht(self, rk, lw, rids_va, pairs, m_tokens, sh_state, false);

            const g2_args = abi.Hix2V5GemvA8GroupedArgs{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w2.descs.va,
                .groups_va = rk.scratch.cta.va,
                .num_uniq_va = rk.scratch.ncta.va,
                .out_va = r_out_va,
                .out_stride = H,
                .out_f32 = 0,
                .use_slc = if (use_v6_grouped) @as(u32, 0) else 1,
                .x_is_pid = 1,
            };
            if (use_v6_grouped) {
                const w2_soa = (lw.moe.w2.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                const w2_blk: u32 = if (w2_soa) 128 else 256;
                try self.device.submitKernelEx(
                    rk.q,
                    rk.k.v6_gemv_a8_grouped,
                    .{ (H + 15) / 16, pairs, 1 },
                    .{ w2_blk, 1, 1 },
                    0,
                    std.mem.asBytes(&g2_args),
                    null,
                    q_pipe,
                );
            } else {
                const use_sk4_2 = (lw.moe.w2.desc0.k_cols >= 1024);
                const use_sk2_2 = (!use_sk4_2 and lw.moe.w2.desc0.k_cols >= 512);
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_sk4_2) rk.k.v5_gemv_a8_cta_sk4_grouped else if (use_sk2_2) rk.k.v5_gemv_a8_cta_sk2_grouped else rk.k.v5_gemv_a8_grouped,
                    .{ gr2, pairs, 1 },
                    .{ if (use_sk4_2) @as(u32, 256) else if (use_sk2_2) @as(u32, 128) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&g2_args),
                    null,
                    q_pipe,
                );
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        } else {
            const v6_slc: u32 = if (is_v6_moe and m_tokens > 1) 0 else 1;
            const gv13 = abi.Hix2V5GemvA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w13.descs.va,
                .router_ids_va = rids_va,
                .out_va = rk.scratch.gu.va,
                .m_tokens = pairs,
                .out_stride = 2 * inter,
                .expert_mod = n_exp,
                .x_src_div = w13_x_src_div,
                .out_f32 = 0,
                .use_slc = v6_slc,
            };
            if (is_v6_moe) {
                const n_rt13: u32 = (2 * inter + 15) / 16;
                const n_kt13: u32 = lw.moe.w13.desc0.k_cols / 16;
                const use_sk4_13_v6 = (lw.moe.w13.desc0.k_cols >= 512 and n_kt13 > 16);
                const kern13 = if (n_kt13 <= 16) rk.k.v6_gemv_a8_smallk else if (use_sk4_13_v6) rk.k.v6_gemv_a8_cta_sk4 else rk.k.v6_gemv_a8;
                const gx13: u32 = if (n_kt13 <= 8) (n_rt13 + 3) / 4 else if (n_kt13 <= 16) (n_rt13 + 1) / 2 else n_rt13;
                const nt13: u32 = if (use_sk4_13_v6) 128 else if (n_kt13 <= 16) 32 else 64;
                try self.device.submitKernelEx(
                    rk.q,
                    kern13,
                    .{ gx13, pairs, 1 },
                    .{ nt13, 1, 1 },
                    0,
                    std.mem.asBytes(&gv13),
                    null,
                    q_pipe,
                );
            } else {
                const use_sk4_13 = (lw.moe.w13.desc0.k_cols >= 512);
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_sk4_13) rk.k.v5_gemv_a8_cta_sk4 else rk.k.v5_gemv_a8,
                    .{ gr13, pairs, 1 },
                    .{ if (use_sk4_13) @as(u32, 256) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&gv13),
                    null,
                    q_pipe,
                );
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);

            try submitMoeW13SwigluFwht(self, rk, lw, rids_va, pairs, m_tokens, sh_state, false);

            const gv2 = abi.Hix2V5GemvA8Args{
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .desc_va = lw.moe.w2.descs.va,
                .router_ids_va = rids_va,
                .out_va = r_out_va,
                .m_tokens = pairs,
                .out_stride = H,
                .expert_mod = n_exp,
                .x_src_div = 1,
                .out_f32 = 0,
                .use_slc = v6_slc,
            };
            if (is_v6_moe) {
                const n_rt2: u32 = (H + 15) / 16;
                const n_kt2: u32 = lw.moe.w2.desc0.k_cols / 16;
                const use_sk4_2_v6 = (lw.moe.w2.desc0.k_cols >= 512 and n_kt2 > 16);
                const kern2 = if (n_kt2 <= 16) rk.k.v6_gemv_a8_smallk else if (use_sk4_2_v6) rk.k.v6_gemv_a8_cta_sk4 else rk.k.v6_gemv_a8;
                const gx2: u32 = if (n_kt2 <= 8) (n_rt2 + 3) / 4 else if (n_kt2 <= 16) (n_rt2 + 1) / 2 else n_rt2;
                const nt2: u32 = if (use_sk4_2_v6) 128 else if (n_kt2 <= 16) 32 else 64;
                try self.device.submitKernelEx(
                    rk.q,
                    kern2,
                    .{ gx2, pairs, 1 },
                    .{ nt2, 1, 1 },
                    0,
                    std.mem.asBytes(&gv2),
                    null,
                    q_pipe,
                );
            } else {
                const use_sk4_2 = (lw.moe.w2.desc0.k_cols >= 1024);
                const use_sk2_2 = (!use_sk4_2 and lw.moe.w2.desc0.k_cols >= 512);
                try self.device.submitKernelEx(
                    rk.q,
                    if (use_sk4_2) rk.k.v5_gemv_a8_cta_sk4 else if (use_sk2_2) rk.k.v5_gemv_a8_cta_sk2 else rk.k.v5_gemv_a8,
                    .{ gr2, pairs, 1 },
                    .{ if (use_sk4_2) @as(u32, 256) else if (use_sk2_2) @as(u32, 128) else 64, 1, 1 },
                    0,
                    std.mem.asBytes(&gv2),
                    null,
                    q_pipe,
                );
            }
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        }
    } else {
        const tile_bm: u32 = if (pairs <= n_exp * 12)
            16
        else if (is_v6_moe)
            64
        else
            32;
        const sa_opts = if (!early_fwht_w13 and sh_state != null) q_par else q_pipe;
        const max_g_mem: u32 = if (n_exp > 0 and n_exp <= 512)
            @intCast(@min(@as(usize, 32), rk.scratch.gu.size / (@as(usize, n_exp) * 4)))
        else
            0;
        const pairs_ctas: u32 = (pairs + 255) / 256;
        const cu_count: u32 = deviceCuCount(self.device, rk.dev_idx);
        const g_sort: u32 = @min(pairs_ctas, @min(cu_count, max_g_mem));
        if (n_exp <= 512 and (g_sort > 1 or is_ep)) {
            const g_sort_par: u32 = @max(@as(u32, 1), g_sort);
            const spa = abi.Hix2Qwen4MoeSortParArgs{
                .router_ids_va = rids_va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .cta_hist_va = rk.scratch.gu.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = tile_bm,
                .num_ctas_sort = g_sort_par,
                .pad = ep_bits,
            };
            try self.device.submitKernelEx(rk.q, rk.k.moe_sort_hist, .{ g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, sa_opts);
            try self.device.submitKernelEx(rk.q, rk.k.moe_sort_scatter, .{ g_sort_par, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&spa), null, q_pipe);
        } else {
            const sa = abi.Hix2MoeSortTilesArgs{
                .router_ids_va = rids_va,
                .sorted_ids_va = rk.scratch.srt.va,
                .cta_info_va = rk.scratch.cta.va,
                .num_ctas_va = rk.scratch.ncta.va,
                .m_tokens = m_tokens,
                .top_k = top_k,
                .expert_mod = n_exp,
                .tile_bm = tile_bm,
            };
            const sort_kern = if (n_exp <= 512) rk.k.moe_sort_tiles_1cta else rk.k.moe_sort_tiles;
            try self.device.submitKernelEx(rk.q, sort_kern, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null, sa_opts);
        }
        if (!early_fwht_w13 or m_tokens < 64) {
            try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
        }
        const moe_grid_x: u32 = types.moeMaxCtas(pairs, n_exp_local, tile_bm);
        const is_rdna2 = (self.device.gfxTarget(@intCast(rk.dev_idx)) < 110000);
        const w13_bk = lw.moe.w13.v6_desc0.blk_k;
        const w2_bk = lw.moe.w2.v6_desc0.blk_k;
        const use_v6_bm64_bn128 = is_v6_moe and tile_bm == 64 and is_rdna2 and
            ((lw.moe.w13.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0) and
            ((lw.moe.w2.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) == 0) and
            (w13_bk == 0 or (w13_bk >= 128 and (w13_bk & 127) == 0)) and
            (w2_bk == 0 or (w2_bk >= 128 and (w2_bk & 127) == 0));
        const moe_gemm = if (use_v6_bm64_bn128)
            rk.k.v6_gemm_a8_bm64_bn128
        else if (is_v6_moe) switch (tile_bm) {
            16 => rk.k.v6_gemm_a8_bm16,
            64 => rk.k.v6_gemm_a8_bm64,
            else => rk.k.v6_gemm_a8,
        } else (if (tile_bm == 16) rk.k.v5_gemm_a8_bm16 else rk.k.v5_gemm_a8);
        const moe_gy13: u32 = if (use_v6_bm64_bn128) (2 * inter + 127) / 128 else if (is_v6_moe) gr13 else (gr13 + 3) / 4;
        const moe_gy2: u32 = if (use_v6_bm64_bn128) (H + 127) / 128 else if (is_v6_moe) gr2 else (gr2 + 3) / 4;
        const moe_nt: u32 = if (use_v6_bm64_bn128)
            256
        else if (is_v6_moe)
            (if (tile_bm == 64 or !is_rdna2) @as(u32, 128) else 64)
        else
            128;

        const mm1 = abi.Hix2V5GemmA8Args{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .sorted_ids_va = rk.scratch.srt.va,
            .cta_info_va = rk.scratch.cta.va,
            .num_ctas_va = rk.scratch.ncta.va,
            .descs_va = lw.moe.w13.descs.va,
            .out_va = rk.scratch.gu.va,
            .pairs = pairs,
            .x_src_div = w13_x_src_div,
            .out_stride = 2 * inter,
            .expert_mod = n_exp_local,
            .out_f32 = 0,
            .split_k = 0,
        };
        const mm1_grid: [3]u32 = if (use_v6_bm64_bn128) .{ moe_gy13, moe_grid_x, 1 } else .{ moe_grid_x, moe_gy13, 1 };
        try self.device.submitKernelEx(rk.q, moe_gemm, mm1_grid, .{ moe_nt, 1, 1 }, 0, std.mem.asBytes(&mm1), null, q_pipe);
        try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);

        try submitMoeW13SwigluFwht(self, rk, lw, rids_va, pairs, m_tokens, sh_state, n_exp <= 512);

        const mm2 = abi.Hix2V5GemmA8Args{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .sorted_ids_va = rk.scratch.srt.va,
            .cta_info_va = rk.scratch.cta.va,
            .num_ctas_va = rk.scratch.ncta.va,
            .descs_va = lw.moe.w2.descs.va,
            .out_va = r_out_va,
            .pairs = pairs,
            .x_src_div = 1,
            .out_stride = H,
            .expert_mod = n_exp_local,
            .out_f32 = 0,
            .split_k = 0,
        };
        const mm2_grid: [3]u32 = if (use_v6_bm64_bn128) .{ moe_gy2, moe_grid_x, 1 } else .{ moe_grid_x, moe_gy2, 1 };
        try self.device.submitKernelEx(rk.q, moe_gemm, mm2_grid, .{ moe_nt, 1, 1 }, 0, std.mem.asBytes(&mm2), null, q_pipe);
        try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
    }

    if (lw.moe.w2.desc0.rot_out > 1) {
        if (!defer_w2_unrot) {
            if (lw.moe.w2.isV6()) {
                const ur2_v6 = abi.Hix2V6MulRowScaleMoeArgs{
                    .inout_va = r_out_va,
                    .descs_va = lw.moe.w2.descs.va,
                    .router_ids_va = rids_va,
                    .pairs = pairs,
                    .n_cols = H,
                    .expert_mod = n_exp,
                    ._pad = ep_bits,
                };
                try self.device.submitKernelEx(rk.q, rk.k.v6_unrot_out_128_moe, .{ (pairs * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur2_v6), null, q_pipe);
            } else {
                const ur2 = abi.Hix2UnrotOut128Args{
                    .in_va = r_out_va,
                    .out_va = r_out_va,
                    .m_tokens = pairs,
                    .n_cols = H,
                    .row_off = lw.moe.w2.desc0.row_off,
                    .seed = abi.HIX2_SEED_ROW,
                    .is_f32 = 0,
                    .out_stride = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.v5_unrot_out128, .{ (pairs * (H >> 7) + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur2), null, q_pipe);
            }
        }
        try maybeAdvanceShared(self, rk, sh_state, lw.moe, m_tokens);
    }

    if (sh_state) |ss| {
        while (ss.* != .done) {
            try advanceSharedExpert(self, rk, ss, lw.moe, m_tokens, q_pipe);
        }
    }
}

pub fn submitQsaAttnReduce(
    self: anytype,
    rk: Qwen4RankView,
    tok_off: u64,
    m_tokens: u32,
    split_off: u32,
    n_splits: u32,
    opts: hal.DispatchOpts,
) !void {
    const h_q: u32 = rk.w.sh.h_q_local;
    const D: u32 = rk.w.mc.head_dim;
    const split_ml_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * 2 * 4;
    const split_acc_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * @as(u64, D) * 4;
    const qsa_red = abi.Hix2Qwen4QsaAttnReduceArgs{
        .partial_ml_va = rk.scratch.qsa_split_ml.va + @as(u64, split_off) * split_ml_tok_bytes,
        .partial_acc_va = rk.scratch.qsa_split_acc.va + @as(u64, split_off) * split_acc_tok_bytes,
        .gate_va = rk.scratch.qsa_gate.va + tok_off * @as(u64, h_q * D) * 2,
        .out_va = rk.scratch.qsa_attn_out.va + tok_off * @as(u64, h_q * D) * 2,
        .m_tokens = m_tokens,
        .num_q_heads = h_q,
        .head_dim = D,
        .num_splits = n_splits,
    };
    try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_reduce, .{ m_tokens, h_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qsa_red), null, opts);
}

pub fn computeQsaNumSplits(
    device: hal.DeviceHAL,
    dev_idx: u32,
    h_kv: u32,
    m_tokens: u32,
    span_i: u32,
    batch_n: u32,
) u32 {
    const simd_cnt = device.simdCount(dev_idx);
    const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
    const is_rdna3 = (device.gfxTarget(dev_idx) >= 110000) or (cu_count >= 96);
    const min_items_per_split: u32 = if (is_rdna3) 32 else 48;
    const concurrent_heads: u32 = @max(@as(u32, 1), @max(batch_n, 1) * @max(m_tokens, 1) * @max(h_kv, 1));
    const cu_target_ctas: u32 = cu_count * 2;
    const cu_splits: u32 = @max(@as(u32, 2), (cu_target_ctas + concurrent_heads - 1) / concurrent_heads);
    const work_splits: u32 = @max(@as(u32, 2), span_i / min_items_per_split);
    const raw = @min(@as(u32, types.qsa_max_splits), @min(cu_splits, work_splits));
    const pow2: u32 = @as(u32, 1) << @intCast(std.math.log2_int(u32, @max(@as(u32, 2), raw)));
    return @min(@as(u32, types.qsa_max_splits), @max(@as(u32, 2), pow2));
}

/// Dispatches split-K or single-pass QSA attention for `m_tokens` starting at `pos_start`.
/// When `use_split` and `reduce_inline` are true, immediately dispatches `qsa_attn_reduce`;
/// otherwise returns `n_splits` (> 0) so batched callers can coalesce reductions across items.
pub fn computeQsaStageMode(
    qs: *const qsa_kvstream_mod.QsaKvStream,
    pos_starts: []const u32,
    tok_lens: []const u32,
) bool {
    if (pos_starts.len == 0) return false;
    var max_m: u32 = 0;
    var tot_blks: usize = 0;
    const bs: usize = @max(@as(usize, qs.cfg.block_size), 1);
    for (pos_starts, tok_lens) |ps, tl| {
        if (tl > max_m) max_m = tl;
        const end_pos: usize = @as(usize, ps) + @as(usize, tl);
        tot_blks += (end_pos + bs - 1) / bs;
    }
    if (tot_blks > qs.cfg.stage_cap_blocks) return false;
    return (max_m >= 12) or (max_m > 8 and tot_blks + 32 > qs.cfg.n_ring_slots);
}

pub fn writeQsaLayerResolveItems(
    qs: *qsa_kvstream_mod.QsaKvStream,
    kp: *const KvPagerMod.KvPager,
    layer_idx: usize,
    scratch: *const types.Qwen4Scratch,
    batch_tok_offs: []const u32,
    eff_budget: u32,
    max_sel: u32,
    slot_idxs: []const usize,
    pos_starts: []const u32,
    tok_lens: []const u32,
) void {
    std.debug.assert(slot_idxs.len <= qs.cfg.max_items);
    const max_blks_per_seq: u64 = kp.maxLogicalBlocksForLayer(layer_idx);
    const bt_base = kp.block_table_slices[layer_idx].va;
    var items_buf: [256]abi.Hix2Qwen4QsaKvResolveItem = undefined;
    const n = slot_idxs.len;
    std.debug.assert(n <= items_buf.len);
    for (0..n) |bi| {
        const toff: u64 = batch_tok_offs[bi];
        const len_i: u32 = tok_lens[bi];
        const pos_i: u32 = pos_starts[bi];
        const use_sparse_i: u32 = if (pos_i + len_i > eff_budget) 1 else 0;
        items_buf[bi] = .{
            .block_table_va = bt_base + @as(u64, slot_idxs[bi]) * max_blks_per_seq * 4,
            .sel_blocks_va = if (use_sparse_i != 0) scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
            .sel_counts_va = if (use_sparse_i != 0) scratch.qsa_sel_counts.va + toff * 4 else 0,
            .pos_start = pos_i,
            .m_tokens = len_i,
            .use_sparse = use_sparse_i,
            .pad = 0,
        };
    }
    qs.writeLayerResolveItems(layer_idx, items_buf[0..n]);
    asm volatile ("sfence" ::: .{ .memory = true });
}

pub fn submitQsaRingResolveAndCopy(
    device: hal.DeviceHAL,
    rk: Qwen4RankView,
    qs: *const qsa_kvstream_mod.QsaKvStream,
    layer_idx: usize,
    n_items: u32,
) !void {
    if (n_items == 0) return;
    const ra = abi.Hix2Qwen4QsaKvResolveArgs{
        .items_va = qs.resolveItemsLayerVa(layer_idx),
        .res_va = qs.resVa(layer_idx),
        .slot_block_va = qs.slotBlockVa(layer_idx),
        .slot_state_va = qs.slotStateVa(layer_idx),
        .ctl_va = qs.ctlVa(layer_idx),
        .miss_block_va = qs.missBlockVa(layer_idx),
        .miss_slot_va = qs.missSlotVa(layer_idx),
        .n_items = n_items,
        .n_blocks = @intCast(qs.cfg.n_host_blocks),
        .n_slots = @intCast(qs.cfg.n_ring_slots),
        .compress_ratio = qs.cfg.compress_ratio,
        .block_size = qs.cfg.block_size,
        .max_sel_blocks = qs.cfg.max_sel_blocks,
    };
    try device.submitKernelEx(rk.q, rk.k.qsa_kv_resolve_meta, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_sys);
    const cu_count = deviceCuCount(device, rk.dev_idx);
    const ca = abi.Hix2Qwen4QsaKvCopyMissesArgs{
        .ctl_va = qs.ctlVa(layer_idx),
        .miss_block_va = qs.missBlockVa(layer_idx),
        .miss_slot_va = qs.missSlotVa(layer_idx),
        .host_mirror_va = qs.hostLayerVa(layer_idx),
        .vram_ring_va = qs.ringLayerVa(layer_idx),
        .block_bytes = @intCast(qs.cfg.block_bytes),
        .n_blocks = @intCast(qs.cfg.n_host_blocks),
        .n_slots = @intCast(qs.cfg.n_ring_slots),
    };
    try device.submitKernelEx(
        rk.q,
        rk.k.qsa_kv_copy_misses,
        .{ cu_count, 1, 1 },
        .{ 256, 1, 1 },
        0,
        std.mem.asBytes(&ca),
        null,
        .{ .barrier = true, .acquire = .system, .release = .agent },
    );
}

pub fn submitQsaAttn(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
) !u32 {
    return submitQsaAttnExRes(
        self,
        rk,
        kv_pool_va,
        0,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        tok_off,
        m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        span_i,
        use_split,
        true,
        split_off,
        opts,
        graph_cap,
        batch_item_idx,
        1,
    );
}

pub fn submitQsaAttnEx(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    reduce_inline: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
    batch_n: u32,
) !u32 {
    return submitQsaAttnExRes(
        self,
        rk,
        kv_pool_va,
        0,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        tok_off,
        m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        span_i,
        use_split,
        reduce_inline,
        split_off,
        opts,
        graph_cap,
        batch_item_idx,
        batch_n,
    );
}

pub fn submitQsaAttnExRes(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    kv_res_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    reduce_inline: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
    batch_n: u32,
) !u32 {
    return submitQsaAttnExResPatched(
        self,
        rk,
        kv_pool_va,
        kv_res_va,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        tok_off,
        m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        span_i,
        use_split,
        reduce_inline,
        split_off,
        opts,
        graph_cap,
        batch_item_idx,
        batch_n,
        .pos_u32,
    );
}

pub fn submitQsaAttnExResPatched(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    kv_res_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    span_i: u32,
    use_split: bool,
    reduce_inline: bool,
    split_off: u32,
    opts: hal.DispatchOpts,
    graph_cap: ?*aql_graph.AqlGraph,
    batch_item_idx: usize,
    batch_n: u32,
    pos_patch_kind: aql_graph.PatchKind,
) !u32 {
    const mc = &rk.w.mc;
    const sh = rk.w.sh;
    const h_q: u32 = sh.h_q_local;
    const h_kv: u32 = sh.h_kv_local;
    const D: u32 = mc.head_dim;
    const i_comp: u32 = mc.indexer_compress_ratio;
    const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));

    if (use_split) {
        const n_splits: u32 = computeQsaNumSplits(self.device, @intCast(rk.dev_idx), h_kv, m_tokens, span_i, batch_n);
        const split_ml_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * 2 * 4;
        const split_acc_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * @as(u64, D) * 4;
        const qsa_split = abi.Hix2Qwen4QsaAttnSplitArgs{
            .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
            .kv_pool_va = kv_pool_va,
            .block_table_va = block_table_va,
            .sel_blocks_va = sel_blocks_va,
            .sel_counts_va = sel_counts_va,
            .partial_ml_va = rk.scratch.qsa_split_ml.va + @as(u64, split_off) * split_ml_tok_bytes,
            .partial_acc_va = rk.scratch.qsa_split_acc.va + @as(u64, split_off) * split_acc_tok_bytes,
            .m_tokens = m_tokens,
            .pos_start = pos_start,
            .seq_len_total = seq_len_total,
            .num_q_heads = h_q,
            .num_kv_heads = h_kv,
            .head_dim = D,
            .block_size = 16,
            .compress_ratio = i_comp,
            .max_sel_blocks = max_sel,
            .use_sparse = use_sparse_i,
            .num_splits = n_splits,
            .attn_scale = attn_scale_qsa,
            .kv_mode = @backingInt(self.cfg.kv_mode),
            .pad = 0,
            .kv_res_va = kv_res_va,
        };
        try self.device.submitKernelEx(rk.q, rk.k.qsa_attn_split, .{ m_tokens, h_kv, n_splits }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qsa_split), null, opts);
        if (graph_cap) |gc| {
            try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnSplitArgs, "pos_start"), pos_patch_kind);
            try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnSplitArgs, "seq_len_total"), .seq_len_u32);
        }
        if (reduce_inline) {
            try submitQsaAttnReduce(self, rk, tok_off, m_tokens, split_off, n_splits, q_pipe);
        }
        return n_splits;
    }

    const qaa = abi.Hix2Qwen4QsaAttnArgs{
        .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
        .gate_va = rk.scratch.qsa_gate.va + tok_off * @as(u64, h_q * D) * 2,
        .kv_pool_va = kv_pool_va,
        .block_table_va = block_table_va,
        .sel_blocks_va = sel_blocks_va,
        .sel_counts_va = sel_counts_va,
        .out_va = rk.scratch.qsa_attn_out.va + tok_off * @as(u64, h_q * D) * 2,
        .m_tokens = m_tokens,
        .pos_start = pos_start,
        .seq_len_total = seq_len_total,
        .num_q_heads = h_q,
        .num_kv_heads = h_kv,
        .head_dim = D,
        .block_size = 16,
        .compress_ratio = i_comp,
        .max_sel_blocks = max_sel,
        .use_sparse = use_sparse_i,
        .attn_scale = attn_scale_qsa,
        .kv_mode = @backingInt(self.cfg.kv_mode),
        .kv_res_va = kv_res_va,
    };
    try self.device.submitKernelEx(rk.q, rk.k.qsa_attn, .{ m_tokens, h_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qaa), null, opts);
    if (graph_cap) |gc| {
        try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnArgs, "pos_start"), pos_patch_kind);
        try gc.recordPatch(@intCast(batch_item_idx), @offsetOf(abi.Hix2Qwen4QsaAttnArgs, "seq_len_total"), .seq_len_u32);
    }
    return 0;
}

pub fn submitQsaAttnPrefill(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    n_splits: u32,
    split_off: u32,
    prefill_threads: u32,
    opts: hal.DispatchOpts,
) !void {
    return submitQsaAttnPrefillRes(
        self,
        rk,
        kv_pool_va,
        0,
        block_table_va,
        sel_blocks_va,
        sel_counts_va,
        tok_off,
        m_tokens,
        pos_start,
        seq_len_total,
        use_sparse_i,
        max_sel,
        n_splits,
        split_off,
        prefill_threads,
        opts,
    );
}

pub fn submitQsaAttnPrefillRes(
    self: anytype,
    rk: Qwen4RankView,
    kv_pool_va: u64,
    kv_res_va: u64,
    block_table_va: u64,
    sel_blocks_va: u64,
    sel_counts_va: u64,
    tok_off: u64,
    m_tokens: u32,
    pos_start: u32,
    seq_len_total: u32,
    use_sparse_i: u32,
    max_sel: u32,
    n_splits: u32,
    split_off: u32,
    prefill_threads: u32,
    opts: hal.DispatchOpts,
) !void {
    const mc = &rk.w.mc;
    const sh = rk.w.sh;
    const h_q: u32 = sh.h_q_local;
    const h_kv: u32 = sh.h_kv_local;
    const D: u32 = mc.head_dim;
    const i_comp: u32 = mc.indexer_compress_ratio;
    const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
    const use_bm16: bool = (m_tokens >= 12) and (kv_res_va == 0);
    const gqa: u32 = if (h_kv > 0) h_q / h_kv else 0;
    const is_rdna2_p1: bool = (self.device.gfxTarget(@intCast(rk.dev_idx)) < 110000 and gqa > 0 and gqa <= 8);
    const p1_chunk_br: u32 = if (gqa <= 4) 8 else 32 / gqa;
    const tile_q: u32 = if (use_bm16) (if (prefill_threads == 128) 16 else if (is_rdna2_p1) p1_chunk_br else 8) else 4;
    const gx: u32 = (m_tokens + tile_q - 1) / tile_q;
    const threads: u32 = if (use_bm16) (if (prefill_threads == 128) 512 else 256) else prefill_threads;

    if (n_splits > 1) {
        const split_ml_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * 2 * 4;
        const split_acc_tok_bytes: u64 = @as(u64, h_q) * types.qsa_max_splits * @as(u64, D) * 4;
        const qsa_split = abi.Hix2Qwen4QsaAttnSplitArgs{
            .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
            .kv_pool_va = kv_pool_va,
            .block_table_va = block_table_va,
            .sel_blocks_va = sel_blocks_va,
            .sel_counts_va = sel_counts_va,
            .partial_ml_va = rk.scratch.qsa_split_ml.va + @as(u64, split_off) * split_ml_tok_bytes,
            .partial_acc_va = rk.scratch.qsa_split_acc.va + @as(u64, split_off) * split_acc_tok_bytes,
            .m_tokens = m_tokens,
            .pos_start = pos_start,
            .seq_len_total = seq_len_total,
            .num_q_heads = h_q,
            .num_kv_heads = h_kv,
            .head_dim = D,
            .block_size = 16,
            .compress_ratio = i_comp,
            .max_sel_blocks = max_sel,
            .use_sparse = use_sparse_i,
            .num_splits = n_splits,
            .attn_scale = attn_scale_qsa,
            .kv_mode = @backingInt(self.cfg.kv_mode),
            .pad = 0,
            .kv_res_va = kv_res_va,
        };
        const skern = if (use_bm16)
            (if (is_rdna2_p1) rk.k.qsa_attn_prefill_bm16_p1_split else rk.k.qsa_attn_prefill_bm16_split)
        else
            rk.k.qsa_attn_prefill_split;
        try self.device.submitKernelEx(rk.q, skern, .{ gx, h_kv, n_splits }, .{ threads, 1, 1 }, 0, std.mem.asBytes(&qsa_split), null, opts);
        return;
    }

    const qaa = abi.Hix2Qwen4QsaAttnArgs{
        .q_va = rk.scratch.qsa_q.va + tok_off * @as(u64, h_q * D) * 2,
        .gate_va = rk.scratch.qsa_gate.va + tok_off * @as(u64, h_q * D) * 2,
        .kv_pool_va = kv_pool_va,
        .block_table_va = block_table_va,
        .sel_blocks_va = sel_blocks_va,
        .sel_counts_va = sel_counts_va,
        .out_va = rk.scratch.qsa_attn_out.va + tok_off * @as(u64, h_q * D) * 2,
        .m_tokens = m_tokens,
        .pos_start = pos_start,
        .seq_len_total = seq_len_total,
        .num_q_heads = h_q,
        .num_kv_heads = h_kv,
        .head_dim = D,
        .block_size = 16,
        .compress_ratio = i_comp,
        .max_sel_blocks = max_sel,
        .use_sparse = use_sparse_i,
        .attn_scale = attn_scale_qsa,
        .kv_mode = @backingInt(self.cfg.kv_mode),
        .kv_res_va = kv_res_va,
    };
    const pkern = if (use_bm16)
        (if (is_rdna2_p1) rk.k.qsa_attn_prefill_bm16_p1 else rk.k.qsa_attn_prefill_bm16)
    else
        rk.k.qsa_attn_prefill;
    try self.device.submitKernelEx(rk.q, pkern, .{ gx, h_kv, 1 }, .{ threads, 1, 1 }, 0, std.mem.asBytes(&qaa), null, opts);
}

pub fn submitHcDownUp(
    self: anytype,
    rk: Qwen4RankView,
    down_va: u64,
    inj_va: u64,
    up_va: u64,
    out_va: u64,
    m: u32,
) !void {
    return submitHcDownUpFrom(self, rk, rk.scratch.s_hat.va, down_va, inj_va, up_va, out_va, m);
}

fn canUseFusedHcCombineNormQuantInj(rk: Qwen4RankView, m: u32, hc: types.LayerHcWeights, sharded: bool) bool {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const R_loc: u32 = if (sharded) rk.w.sh.hc_r_shard else mc.hc_lowrank;
    return (m > 32) and (HC <= 4) and (H <= 2560) and ((H & 15) == 0) and ((R_loc & 7) == 0) and
        (hc.down_i8.va != 0) and (hc.down_sc.va != 0) and
        (rk.scratch.r_out.size >= @as(usize, m) * HCH) and
        (rk.scratch.x_sc.size >= @as(usize, m) * 4);
}

fn canUseHcUpShatI8(rk: Qwen4RankView, m: u32, hc: types.LayerHcWeights, sharded_down: bool, sharded_up: bool) bool {
    if (!canUseFusedHcCombineNormQuantInj(rk, m, hc, sharded_down)) return false;
    const mc = &rk.w.mc;
    const H_loc: u32 = if (sharded_up) rk.w.sh.hc_h_shard else mc.hidden_size;
    const R_hc: u32 = mc.hc_lowrank;
    return (m > 64) and (hc.up_i8.va != 0) and (hc.up_sc.va != 0) and
        (H_loc & 7) == 0 and (R_hc & 3) == 0 and
        (rk.scratch.x_i8.size >= @as(usize, m) * R_hc) and
        (rk.scratch.aux_x_sc_0.size >= @as(usize, m) * 4);
}

fn submitHcCombineNormQuantInj(
    self: anytype,
    rk: Qwen4RankView,
    hc: *const types.LayerHcWeights,
    m_tokens: u32,
    skip_shat_f16: bool,
    precomp_inj: bool,
) !void {
    const mc = &rk.w.mc;
    const HC: u32 = mc.hc_count;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const args = abi.Hix2Qwen4HcCombineNormQuantInjArgs{
        .s_io_va = rk.scratch.s.va,
        .sublayer_out_va = rk.scratch.sub_out.va,
        .inj_logits_va = rk.scratch.hc_inj.va,
        .norm_w_va = hc.norm.va,
        .next_inj_w_va = hc.inj.va,
        .s_hat_out_va = if (skip_shat_f16) 0 else rk.scratch.s_hat.va,
        .s_hat_i8_out_va = rk.scratch.r_out.va,
        .s_hat_sc_out_va = rk.scratch.x_sc.va,
        .next_hc_inj_out_va = if (precomp_inj) rk.scratch.hc_inj.va else 0,
        .m_tokens = m_tokens,
        .hidden_size = mc.hidden_size,
        .hc_count = HC,
        .inv_hc = inv_hc,
        .eps = mc.rms_norm_eps,
        .pad = 0,
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_combine_norm_quant_inj, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn submitHcCombineNorm(
    self: anytype,
    rk: Qwen4RankView,
    norm_w_va: u64,
    s_hat_out_va: u64,
    m_tokens: u32,
) !void {
    const mc = &rk.w.mc;
    const HC: u32 = mc.hc_count;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const args = abi.Hix2Qwen4HcCombineNormArgs{
        .s_io_va = rk.scratch.s.va,
        .sublayer_out_va = rk.scratch.sub_out.va,
        .inj_logits_va = rk.scratch.hc_inj.va,
        .norm_w_va = norm_w_va,
        .s_hat_out_va = s_hat_out_va,
        .m_tokens = m_tokens,
        .hidden_size = mc.hidden_size,
        .hc_count = HC,
        .inv_hc = inv_hc,
        .eps = mc.rms_norm_eps,
        .pad = 0,
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_combine_norm, .{ m_tokens, if (m_tokens > 32) @as(u32, 1) else HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn submitHcCombine(
    self: anytype,
    rk: Qwen4RankView,
    m_tokens: u32,
) !void {
    const mc = &rk.w.mc;
    const HC: u32 = mc.hc_count;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const args = abi.Hix2Qwen4HcCombineArgs{
        .s_io_va = rk.scratch.s.va,
        .sublayer_out_va = rk.scratch.sub_out.va,
        .inj_logits_va = rk.scratch.hc_inj.va,
        .m_tokens = m_tokens,
        .hidden_size = mc.hidden_size,
        .hc_count = HC,
        .inv_hc = inv_hc,
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_combine, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, q_pipe);
}

fn submitHcDownPhase(
    self: anytype,
    rk: Qwen4RankView,
    s_hat_va: u64,
    down_va: u64,
    down_i8_va: u64,
    down_sc_va: u64,
    inj_va: u64,
    m: u32,
    sharded: bool,
    prequant_s_hat: bool,
    precomp_inj: bool,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const R_hc: u32 = mc.hc_lowrank;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const R_loc: u32 = if (sharded) rk.w.sh.hc_r_shard else R_hc;
    const u_out_va: u64 = if (sharded) rk.scratch.hc_u_shard.va else rk.scratch.hc_u.va;
    const down_slice_va: u64 = if (sharded and !rk.w.sh.hc_sharded)
        down_va + @as(u64, rk.w.sh.hc_r_shard_off) * HCH * 2
    else
        down_va;

    // Synthetic qwen4-e2e (max_chunk=32) has 1-ULP FP16 argmax ties between GEMV and tiled GEMM; keep tiled GEMM at m > 32, or c = 12..32 when max_chunk > 32 (matching submitLayerPle).
    const use_tiled_hc = (m > 32) or (m >= 12 and self.cfg.max_chunk > 32);
    if (use_tiled_hc and (HCH & 7) == 0 and (R_loc & 7) == 0) {
        const use_i8_down = (m > 32) and down_i8_va != 0 and down_sc_va != 0 and
            (HCH & 15) == 0 and (R_loc & 7) == 0 and
            rk.scratch.r_out.size >= @as(usize, m) * HCH and rk.scratch.x_sc.size >= @as(usize, m) * 4;
        if (use_i8_down) {
            const down_i8_slice_va: u64 = if (sharded and !rk.w.sh.hc_sharded)
                down_i8_va + @as(u64, rk.w.sh.hc_r_shard_off) * HCH
            else
                down_i8_va;
            const down_sc_slice_va: u64 = if (sharded and !rk.w.sh.hc_sharded)
                down_sc_va + @as(u64, rk.w.sh.hc_r_shard_off) * 4
            else
                down_sc_va;

            if (!prequant_s_hat) {
                const q_shat = abi.Hix2Qwen4HcQuantRowsI8Args{
                    .x_va = s_hat_va,
                    .out_i8_va = rk.scratch.r_out.va,
                    .out_sc_va = rk.scratch.x_sc.va,
                    .n_rows = m,
                    .k_cols = HCH,
                };
                try self.device.submitKernelEx(rk.q, rk.k.hc_quant_rows_i8, .{ if (HCH > 512) m else (m + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_shat), null, q_pipe);
            }

            const cu_count = dense_gemm.cuCountForDevice(self.device, rk.dev_idx);
            const ntm = (m + 63) / 64;
            const ntn128 = (R_loc + 127) / 128;
            const use_sk_80 = (R_loc > 0) and ((R_loc % 80) == 0);
            const ntn_sk = if (use_sk_80) (R_loc / 80) else ntn128;
            const base_ctas = ntm * ntn_sk;
            const ctas_64x64 = ntm * ((R_loc + 63) / 64);
            const partial_elem_bytes: u64 = @as(u64, m) * R_loc * 4;
            const max_sk_mem: u32 = if (partial_elem_bytes > 0) @intCast(@min(@as(u64, 16), rk.scratch.dense_sk_partial.size / partial_elem_bytes)) else 1;
            const want_sk: u32 = if (R_loc <= 128) @as(u32, 9) else @as(u32, 4);
            const eff_sk: u32 = if (HCH >= 1024 and max_sk_mem >= 2 and base_ctas < cu_count * 4 and ctas_64x64 < cu_count * 4) @min(want_sk, @min(max_sk_mem, HCH / 256)) else 1;

            if (eff_sk >= 2) {
                const sk_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                    .s_hat_i8_va = rk.scratch.r_out.va,
                    .s_hat_sc_va = rk.scratch.x_sc.va,
                    .down_w_i8_va = down_i8_slice_va,
                    .down_w_sc_va = down_sc_slice_va,
                    .inj_w_va = 0,
                    .hc_u_out_va = rk.scratch.dense_sk_partial.va,
                    .hc_inj_out_va = 0,
                    .m_tokens = m,
                    .r_hc = R_loc,
                    .hc_count = HC,
                    .hch_cols = HCH,
                    .inv_hc = inv_hc,
                    .pad = eff_sk,
                };
                if (use_sk_80) {
                    try self.device.submitKernelEx(rk.q, rk.k.hc_down_splitk_64x80_i8, .{ ntm, ntn_sk, eff_sk }, .{ 160, 1, 1 }, 0, std.mem.asBytes(&sk_args), null, q_pipe);
                } else {
                    try self.device.submitKernelEx(rk.q, rk.k.hc_down_splitk_64x128_i8, .{ ntm, ntn128, eff_sk }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sk_args), null, q_pipe);
                }
                if (inj_va != 0 and !precomp_inj) {
                    const inj_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                        .s_hat_i8_va = rk.scratch.r_out.va,
                        .s_hat_sc_va = rk.scratch.x_sc.va,
                        .down_w_i8_va = 0,
                        .down_w_sc_va = 0,
                        .inj_w_va = inj_va,
                        .hc_u_out_va = 0,
                        .hc_inj_out_va = rk.scratch.hc_inj.va,
                        .m_tokens = m,
                        .r_hc = R_loc,
                        .hc_count = HC,
                        .hch_cols = HCH,
                        .inv_hc = inv_hc,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.hc_inj_i8, .{ (m + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_par);
                }
                const red_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                    .s_hat_i8_va = rk.scratch.dense_sk_partial.va,
                    .s_hat_sc_va = rk.scratch.x_sc.va,
                    .down_w_i8_va = 0,
                    .down_w_sc_va = down_sc_slice_va,
                    .inj_w_va = 0,
                    .hc_u_out_va = u_out_va,
                    .hc_inj_out_va = 0,
                    .m_tokens = m,
                    .r_hc = R_loc,
                    .hc_count = HC,
                    .hch_cols = HCH,
                    .inv_hc = inv_hc,
                    .pad = eff_sk,
                };
                try self.device.submitKernelEx(rk.q, rk.k.hc_down_splitk_reduce_f16, .{ ntn128, (m + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&red_args), null, q_pipe);
            } else {
                const d_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                    .s_hat_i8_va = rk.scratch.r_out.va,
                    .s_hat_sc_va = rk.scratch.x_sc.va,
                    .down_w_i8_va = down_i8_slice_va,
                    .down_w_sc_va = down_sc_slice_va,
                    .inj_w_va = 0,
                    .hc_u_out_va = u_out_va,
                    .hc_inj_out_va = 0,
                    .m_tokens = m,
                    .r_hc = R_loc,
                    .hc_count = HC,
                    .hch_cols = HCH,
                    .inv_hc = inv_hc,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj_64x64_4w_i8, .{ ntm, (R_loc + 63) / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&d_args), null, q_pipe);
                if (inj_va != 0 and !precomp_inj) {
                    const inj_args = abi.Hix2Qwen4HcDownSiluInjI8Args{
                        .s_hat_i8_va = rk.scratch.r_out.va,
                        .s_hat_sc_va = rk.scratch.x_sc.va,
                        .down_w_i8_va = 0,
                        .down_w_sc_va = 0,
                        .inj_w_va = inj_va,
                        .hc_u_out_va = 0,
                        .hc_inj_out_va = rk.scratch.hc_inj.va,
                        .m_tokens = m,
                        .r_hc = R_loc,
                        .hc_count = HC,
                        .hch_cols = HCH,
                        .inv_hc = inv_hc,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.hc_inj_i8, .{ (m + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_par);
                }
            }
            return;
        }
        const down_seg = [_]abi.Hix2DenseGemmSeg{.{
            .x_va = s_hat_va,
            .w_va = down_slice_va,
            .out_va = u_out_va,
            .g_begin = 0,
            .g_end = 0,
            .n_rows = R_loc,
            .ldx = HCH,
            .ldo = R_loc,
            .out_f32 = 0,
        }};
        const down_res = try submitDenseExSplitK(self, rk, m, HCH, &down_seg, inv_hc, q_pipe);
        if (!down_res.applied_silu_scale) {
            const nv4: u32 = (m * R_loc) >> 3;
            const sda = abi.Hix2Qwen4HcSiluDivArgs{
                .x_io_va = u_out_va,
                .m_tokens = m,
                .dim = R_loc,
                .inv_scale = inv_hc,
                .pad = 1,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_silu_div, .{ (nv4 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sda), null, q_pipe);
        }
        if (inj_va != 0) {
            const inj_args = abi.Hix2Qwen4HcDownSiluInjArgs{
                .s_hat_va = s_hat_va,
                .down_w_va = 0,
                .inj_w_va = inj_va,
                .hc_u_out_va = 0,
                .hc_inj_out_va = rk.scratch.hc_inj.va,
                .m_tokens = m,
                .r_hc = R_hc,
                .hc_count = HC,
                .hch_cols = HCH,
                .inv_hc = inv_hc,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_inj, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_par);
        }
        return;
    }

    const inj_rows: u32 = if (inj_va != 0) HC else 0;
    const dsi = abi.Hix2Qwen4HcDownSiluInjArgs{
        .s_hat_va = s_hat_va,
        .down_w_va = down_va,
        .inj_w_va = inj_va,
        .hc_u_out_va = u_out_va,
        .hc_inj_out_va = if (inj_va != 0) rk.scratch.hc_inj.va else 0,
        .m_tokens = m,
        .r_hc = R_loc,
        .hc_count = HC,
        .hch_cols = HCH,
        .inv_hc = inv_hc,
        .pad = 0,
    };
    try self.device.submitKernelEx(rk.q, rk.k.hc_down_silu_inj, .{ R_loc + inj_rows, (m + 5) / 6, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dsi), null, q_pipe);
}

fn submitHcUpPhase(
    self: anytype,
    rk: Qwen4RankView,
    s_hat_va: u64,
    up_va: u64,
    up_i8_va: u64,
    up_sc_va: u64,
    out_va: u64,
    m: u32,
    sharded: bool,
    shat_is_i8: bool,
) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const R_hc: u32 = mc.hc_lowrank;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const R_loc: u32 = if (sharded) rk.w.sh.hc_r_shard else R_hc;
    const H_loc: u32 = if (sharded) rk.w.sh.hc_h_shard else H;
    const h_off_loc: u32 = if (sharded) rk.w.sh.hc_h_shard_off else 0;
    const up_out_va: u64 = if (sharded) rk.scratch.hc_out_shard.va else out_va;
    const h_pad: u32 = if (sharded)
        (H & 0xFFFF) | (h_off_loc << 16) | (if (!rk.w.sh.hc_sharded) @as(u32, 0x80000000) else 0)
    else
        0;

    // Synthetic qwen4-e2e (max_chunk=32) has 1-ULP FP16 argmax ties between GEMV and tiled GEMM; keep tiled GEMM at m > 32, or c = 12..32 when max_chunk > 32 (matching submitLayerPle).
    const use_tiled_hc = (m > 32) or (m >= 12 and self.cfg.max_chunk > 32);
    if (use_tiled_hc and (HCH & 7) == 0 and (R_loc & 7) == 0) {
        const cu_count = dense_gemm.cuCountForDevice(self.device, rk.dev_idx);
        const use_i8_hc = (m > 32) and (up_i8_va != 0) and (up_sc_va != 0) and
            HC <= 8 and (H_loc & 7) == 0 and (R_hc & 3) == 0 and
            rk.scratch.x_i8.size >= @as(usize, m) * R_hc and rk.scratch.x_sc.size >= @as(usize, m) * 4;
        if (use_i8_hc) {
            const use_shat8 = shat_is_i8 and (m > 64) and (rk.scratch.aux_x_sc_0.size >= @as(usize, m) * 4);
            const u_sc_va: u64 = if (use_shat8) rk.scratch.aux_x_sc_0.va else rk.scratch.x_sc.va;
            const qr = abi.Hix2Qwen4HcQuantRowsI8Args{
                .x_va = rk.scratch.hc_u.va,
                .out_i8_va = rk.scratch.x_i8.va,
                .out_sc_va = u_sc_va,
                .n_rows = m,
                .k_cols = R_hc,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_quant_rows_i8, .{ (m + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qr), null, q_pipe);
            const ntn_128 = (H_loc + 127) / 128;
            const ctas_128 = ((m + 63) / 64) * ntn_128;
            const bn_u: u32 = if (use_shat8 or ctas_128 >= cu_count or m > 64) 128 else 64;
            const ugm_i8 = abi.Hix2Qwen4HcUpGateMixI8Args{
                .s_hat_va = if (use_shat8) rk.scratch.r_out.va else s_hat_va,
                .hc_u_i8_va = rk.scratch.x_i8.va,
                .hc_u_sc_va = u_sc_va,
                .up_w_i8_va = up_i8_va,
                .up_w_sc_va = up_sc_va,
                .out_va = up_out_va,
                .s_hat_sc_va = if (use_shat8) rk.scratch.x_sc.va else 0,
                .m_tokens = m,
                .hidden_size = H_loc,
                .hc_count = HC,
                .r_hc = R_hc,
                .inv_hc = inv_hc,
                .pad = h_pad,
            };
            const up_kern = if (use_shat8)
                rk.k.hc_up_gate_mix_64x128_i8_shat8
            else if (bn_u == 128)
                rk.k.hc_up_gate_mix_64x128_i8
            else
                rk.k.hc_up_gate_mix_64x64_i8;
            try self.device.submitKernelEx(
                rk.q,
                up_kern,
                .{ (m + 63) / 64, (H_loc + bn_u - 1) / bn_u, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&ugm_i8),
                null,
                q_pipe,
            );
        } else if (R_hc <= 512 and HC <= 8 and (H_loc & 7) == 0) {
            const ntn_64 = (H_loc + 63) / 64;
            const ctas_64 = ((m + 63) / 64) * ntn_64;
            const use_32 = (m <= 32) or (ctas_64 < 2 * cu_count);
            const bm_u: u32 = if (use_32) 32 else 64;
            const ugm = abi.Hix2Qwen4HcUpGateMixArgs{
                .s_hat_va = s_hat_va,
                .hc_u_va = rk.scratch.hc_u.va,
                .up_w_va = up_va,
                .out_va = up_out_va,
                .m_tokens = m,
                .hidden_size = H_loc,
                .hc_count = HC,
                .r_hc = R_hc,
                .inv_hc = inv_hc,
                .pad = h_pad,
            };
            try self.device.submitKernelEx(
                rk.q,
                if (use_32) rk.k.hc_up_gate_mix_32x64 else rk.k.hc_up_gate_mix_64x64,
                .{ (m + bm_u - 1) / bm_u, ntn_64, 1 },
                .{ 128, 1, 1 },
                0,
                std.mem.asBytes(&ugm),
                null,
                q_pipe,
            );
        } else {
            const up_seg = [_]abi.Hix2DenseGemmSeg{.{
                .x_va = rk.scratch.hc_u.va,
                .w_va = up_va,
                .out_va = rk.scratch.ple_key.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = HCH,
                .ldx = R_hc,
                .ldo = HCH,
                .out_f32 = 0,
            }};
            _ = try submitDenseExSplitK(self, rk, m, R_hc, &up_seg, null, q_pipe);

            const gma = abi.Hix2Qwen4HcGateMixArgs{
                .s_hat_va = s_hat_va,
                .g_logits_va = rk.scratch.ple_key.va,
                .out_va = out_va,
                .m_tokens = m,
                .hidden_size = H,
                .hc_count = HC,
                .inv_hc = inv_hc,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_gate_mix, .{ m, (H + 255) / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gma), null, q_pipe);
        }
        return;
    }

    const ugm = abi.Hix2Qwen4HcUpGateMixArgs{
        .s_hat_va = s_hat_va,
        .hc_u_va = rk.scratch.hc_u.va,
        .up_w_va = up_va,
        .out_va = up_out_va,
        .m_tokens = m,
        .hidden_size = H_loc,
        .hc_count = HC,
        .r_hc = R_hc,
        .inv_hc = inv_hc,
        .pad = h_pad,
    };
    const grid_x: u32 = if (m <= 6 and HC == 4 and R_hc <= 512 and (R_hc & 7) == 0)
        @min((H_loc + 3) / 4, @as(u32, 320))
    else
        (H_loc + 3) / 4;
    try self.device.submitKernelEx(rk.q, rk.k.hc_up_gate_mix, .{ grid_x, (m + 5) / 6, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ugm), null, q_pipe);
}

pub fn submitHcDownUpFrom(
    self: anytype,
    rk: Qwen4RankView,
    s_hat_va: u64,
    down_va: u64,
    inj_va: u64,
    up_va: u64,
    out_va: u64,
    m: u32,
) !void {
    try submitHcDownPhase(self, rk, s_hat_va, down_va, 0, 0, inj_va, m, false, false, false);
    try submitHcUpPhase(self, rk, s_hat_va, up_va, 0, 0, out_va, m, false, false);
}

pub fn submitHcDownUpAllRanks(
    self: anytype,
    w: usize,
    m: u32,
    s_hat_vas: []const u64,
    down_vas: []const u64,
    inj_vas: []const u64,
    up_vas: []const u64,
    out_vas: []const u64,
) !void {
    return submitHcDownUpAllRanksEx(self, w, m, s_hat_vas, down_vas, null, null, inj_vas, up_vas, null, null, out_vas);
}

pub fn submitHcDownUpAllRanksEx(
    self: anytype,
    w: usize,
    m: u32,
    s_hat_vas: []const u64,
    down_vas: []const u64,
    down_i8_vas: ?[]const u64,
    down_sc_vas: ?[]const u64,
    inj_vas: []const u64,
    up_vas: []const u64,
    up_i8_vas: ?[]const u64,
    up_sc_vas: ?[]const u64,
    out_vas: []const u64,
) !void {
    return submitHcDownUpAllRanksOpt(self, w, m, s_hat_vas, down_vas, down_i8_vas, down_sc_vas, inj_vas, up_vas, up_i8_vas, up_sc_vas, out_vas, false, false, false);
}

pub fn submitHcDownUpAllRanksOpt(
    self: anytype,
    w: usize,
    m: u32,
    s_hat_vas: []const u64,
    down_vas: []const u64,
    down_i8_vas: ?[]const u64,
    down_sc_vas: ?[]const u64,
    inj_vas: []const u64,
    up_vas: []const u64,
    up_i8_vas: ?[]const u64,
    up_sc_vas: ?[]const u64,
    out_vas: []const u64,
    prequant_s_hat: bool,
    precomp_inj: bool,
    shat_is_i8: bool,
) !void {
    const use_tiled_hc_hyb = (m > 32) or (m >= 12 and self.cfg.max_chunk > 32);
    if (w > 1 and (self.w.sh.hc_sharded or (self.hc_hybrid_enabled and self.w.sh.hc_hybrid and use_tiled_hc_hyb))) {
        var u_shard_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var u_full_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var out_shard_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            const rk = self.rankAt(r);
            u_shard_vas[r] = rk.scratch.hc_u_shard.va;
            u_full_vas[r] = rk.scratch.hc_u.va;
            out_shard_vas[r] = rk.scratch.hc_out_shard.va;
            const d_i8_va = if (down_i8_vas) |vs| vs[r] else 0;
            const d_sc_va = if (down_sc_vas) |vs| vs[r] else 0;
            try submitHcDownPhase(self, rk, s_hat_vas[r], down_vas[r], d_i8_va, d_sc_va, inj_vas[r], m, true, prequant_s_hat, precomp_inj);
        }
        try self.tp_group.?.allGatherRowsF16Async(u_shard_vas[0..w], u_full_vas[0..w], m, self.w.sh.hc_r_shard, self.tp_queues[0..w]);
        const shard_up = self.w.sh.hc_sharded or self.hc_up_shard_enabled;
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const i8_va = if (up_i8_vas) |vs| vs[r] else 0;
            const sc_va = if (up_sc_vas) |vs| vs[r] else 0;
            try submitHcUpPhase(self, rk, s_hat_vas[r], up_vas[r], i8_va, sc_va, out_vas[r], m, shard_up, shat_is_i8);
        }
        if (shard_up) {
            try self.tp_group.?.allGatherRowsF16Async(out_shard_vas[0..w], out_vas[0..w], m, self.w.sh.hc_h_shard, self.tp_queues[0..w]);
        }
        return;
    }
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const d_i8_va = if (down_i8_vas) |vs| vs[r] else 0;
        const d_sc_va = if (down_sc_vas) |vs| vs[r] else 0;
        try submitHcDownPhase(self, rk, s_hat_vas[r], down_vas[r], d_i8_va, d_sc_va, inj_vas[r], m, false, prequant_s_hat, precomp_inj);
        const i8_va = if (up_i8_vas) |vs| vs[r] else 0;
        const sc_va = if (up_sc_vas) |vs| vs[r] else 0;
        try submitHcUpPhase(self, rk, s_hat_vas[r], up_vas[r], i8_va, sc_va, out_vas[r], m, false, shat_is_i8);
    }
}

pub fn submitHcSublayerIn(self: anytype, rk: Qwen4RankView, hc: types.LayerHcWeights, m: u32, s_hat_ready: bool) !void {
    const mc = &rk.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;

    if (!s_hat_ready) {
        const na = abi.Hix2Qwen4HcNormArgs{
            .x_va = rk.scratch.s.va,
            .weight_va = hc.norm.va,
            .out_va = rk.scratch.s_hat.va,
            .m_tokens = m,
            .hidden_size = H,
            .hc_count = HC,
            .eps = mc.rms_norm_eps,
        };
        try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&na), null, q_pipe);
    }
    try submitHcDownUp(self, rk, hc.down.va, hc.inj.va, hc.up.va, rk.scratch.blk_in.va, m);
}

fn submitGdnQkvUnrot(
    self: anytype,
    rk: Qwen4RankView,
    gw: types.LayerGdnWeights,
    qkv_va: u64,
    m_tokens: u32,
    opts: hal.DispatchOpts,
) !void {
    if (gw.qkv.desc0.rot_out <= 1) return;
    const sh = rk.w.sh;
    const row_seed: u32 = if (gw.qkv.isV6()) gw.qkv.v6_desc0.row_seed else abi.HIX2_SEED_ROW;
    if (self.tp_world == 1) {
        try submitV5Unrot(self, rk, gw.qkv, qkv_va, m_tokens, sh.c_gdn_local, false, opts);
        return;
    }
    const k_bytes: u64 = @as(u64, sh.k_dim_local) * 2;
    try submitV5UnrotSubslice(self, rk, qkv_va, m_tokens, sh.k_dim_local, sh.gdn_q_row_off, sh.c_gdn_local, row_seed, opts);
    try submitV5UnrotSubslice(self, rk, qkv_va + k_bytes, m_tokens, sh.k_dim_local, sh.gdn_k_row_off, sh.c_gdn_local, row_seed, q_par);
    try submitV5UnrotSubslice(self, rk, qkv_va + 2 * k_bytes, m_tokens, sh.v_dim_local, sh.gdn_v_row_off, sh.c_gdn_local, row_seed, q_par);
}

const GdnChunkScratch = struct {
    w_va: u64,
    uv_va: u64,
    kend_va: u64,
    qeff_va: u64,
    ointra_va: u64,
    decay_va: u64,
};

fn carveGdnChunkScratch(
    rk: Qwen4RankView,
    m_tot: u32,
    vdim: u32,
    h_v: u32,
    total_chunks: u32,
) ?GdnChunkScratch {
    const pool = [_]@TypeOf(rk.scratch.x_i8){
        rk.scratch.x_i8,
        rk.scratch.r_out,
        rk.scratch.gu,
        rk.scratch.qsa_attn_out,
        rk.scratch.qsa_q,
        rk.scratch.qsa_gate,
        rk.scratch.aux_x_i8_0,
        rk.scratch.aux_x_i8_1,
    };
    const elem_bytes: u64 = std.mem.alignForward(u64, @as(u64, m_tot) * vdim * 4, 256);
    const decay_bytes: u64 = std.mem.alignForward(u64, @as(u64, h_v) * total_chunks * 4, 256);
    const reqs = [6]u64{ elem_bytes, elem_bytes, elem_bytes, elem_bytes, elem_bytes, decay_bytes };
    var out_vas: [6]u64 = undefined;
    var p_idx: usize = 0;
    var p_off: u64 = 0;

    for (reqs, 0..) |sz, i| {
        while (p_idx < pool.len) {
            const aligned_off = std.mem.alignForward(u64, p_off, 256);
            if (aligned_off + sz <= pool[p_idx].size) {
                out_vas[i] = pool[p_idx].va + aligned_off;
                p_off = aligned_off + sz;
                break;
            }
            p_idx += 1;
            p_off = 0;
        } else {
            return null;
        }
    }

    return .{
        .w_va = out_vas[0],
        .uv_va = out_vas[1],
        .kend_va = out_vas[2],
        .qeff_va = out_vas[3],
        .ointra_va = out_vas[4],
        .decay_va = out_vas[5],
    };
}

fn submitGdnConvStateCommits(
    self: anytype,
    rk: Qwen4RankView,
    sub_idx: usize,
    items: []const types.BatchSeqItem,
    qkv_proj_va: u64,
    c_gdn: u32,
    kernel_size: u32,
    phase1_first: *bool,
) !void {
    const commit_gx: u32 = @max(@as(u32, 1), (c_gdn + 511) / 512);
    for (items, 0..) |it, bi| {
        const off_bytes: u64 = @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2;
        const cca = abi.Hix2Qwen4GdnConvStateCommitArgs{
            .src_va = qkv_proj_va + off_bytes,
            .conv_state_io_va = rk.slots[it.sl.slot_idx].gdn_conv_state[sub_idx].va,
            .m_tokens = @intCast(it.tokens.len),
            .channels = c_gdn,
            .kernel_size = kernel_size,
            .dilation = 1,
        };
        try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_state_commit, .{ commit_gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cca), null, if (phase1_first.*) q_pipe else q_par);
        phase1_first.* = false;
    }
}

const BankStateGroup = enum { ple_conv, gdn_conv, gdn_rec, qsa_ring };

const VerifyBankInfo = struct {
    base_bank: u8,
    num_banks: u8,
};

fn resolveVerifyBankVas(
    rk: Qwen4RankView,
    slot_idx: usize,
    verify_opt: ?VerifyBatchOpts,
    group: BankStateGroup,
    idx: usize,
    out_vas: *[8]u64,
) ?VerifyBankInfo {
    out_vas.* = @splat(0);
    const vo = verify_opt orelse return null;
    if (vo.num_banks < 2 or vo.num_banks > 8) return null;
    if (vo.base_bank >= vo.num_banks) return null;
    const sl = &rk.slots[slot_idx];
    const ref_sl = &rk.slots[0];

    out_vas[0] = switch (group) {
        .ple_conv => sl.ple_conv_state[idx].va,
        .gdn_conv => sl.gdn_conv_state[idx].va,
        .gdn_rec => sl.gdn_rec_state[idx].va,
        .qsa_ring => sl.qsa_idx_k_ring[idx].va,
    };

    var off: usize = 0;
    if (group != .ple_conv) {
        for (ref_sl.ple_conv_state) |s| off += std.mem.alignForward(usize, s.size, 256);
    }
    if (group == .gdn_rec or group == .qsa_ring) {
        for (ref_sl.gdn_conv_state) |s| off += std.mem.alignForward(usize, s.size, 256);
    }
    if (group == .qsa_ring) {
        for (ref_sl.gdn_rec_state) |s| off += std.mem.alignForward(usize, s.size, 256);
    }
    const group_slices = switch (group) {
        .ple_conv => ref_sl.ple_conv_state,
        .gdn_conv => ref_sl.gdn_conv_state,
        .gdn_rec => ref_sl.gdn_rec_state,
        .qsa_ring => ref_sl.qsa_idx_k_ring,
    };
    for (group_slices[0..idx]) |s| off += std.mem.alignForward(usize, s.size, 256);

    for (1..vo.num_banks) |bi| {
        const pool_va = vo.snap_pool_vas[rk.rank][bi - 1];
        if (pool_va == 0) return null;
        out_vas[bi] = pool_va + off;
    }
    return .{ .base_bank = vo.base_bank, .num_banks = vo.num_banks };
}

pub fn submitLayerPle(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    items: []const types.BatchSeqItem,
    m_tot: u32,
    ple_async_active: bool,
    ple_buf_used: u8,
    ple_e_stride: usize,
    active_capture: bool,
    graph_cap: ?*types.Qwen4GraphEntry,
    verify_opt: ?VerifyBatchOpts,
    ple_pre_staged: bool,
) !void {
    const pw = &(lw.ple orelse return);
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const ple_stage_base_va = if (ple_async_active) self.ple_worker.ple_stage_vas[rk.rank][ple_buf_used] else rk.scratch.ple_e.va;
    const ple_stage_va: u64 = ple_stage_base_va + @as(u64, lw.ple_idx) * @as(u64, ple_e_stride);
    const key_opts = q_pipe;
    const val_opts = q_par;
    if (ple_async_active and !ple_pre_staged) {
        const sig_p = self.ple_worker.pleSig(rk.rank, lw.ple_idx);
        const ready_val = @atomicLoad(i64, @as(*const i64, @ptrCast(@volatileCast(sig_p.host_ptr.?))), .acquire);
        if (active_capture or ready_val != 0) {
            try self.device.submitBarrierEx(rk.q, &.{sig_p}, null, .{
                .barrier = false,
                .acquire = .none,
                .release = .none,
                .flush_doorbell = false,
            });
        }
    }
    const simd_cnt = self.device.simdCount(rk.dev_idx);
    const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
    const ple_dim: u32 = mc.ple_embed_dim;
    const use_tiled_ple = (m_tot > 32) or (m_tot >= 12 and self.cfg.max_chunk > 32);
    // Async PLE staging buffers live in host coherent (uncached) RAM; for small-M decode
    // (m_tot=1..11) dense_gemv_m8 launches thousands of waves across key_proj/value_proj that
    // would each re-read ple_e over PCIe unless staged once into VRAM first.
    const stage_ple_vram = (ple_async_active and HCH >= 64 and H >= 64 and (ple_dim & 7) == 0);
    const use_fused_gemm = (use_tiled_ple and HCH >= 64 and H >= 64 and (ple_dim & 7) == 0);
    const tile_reads: u32 = if (use_fused_gemm)
        ((HCH + 127) / 128) + ((H + 127) / 128)
    else
        ((HCH + 1) / 2) + ((H + 1) / 2);
    const stage_vram_va: u64 = rk.scratch.ple_e.va + @as(u64, lw.ple_idx) * @as(u64, ple_e_stride);
    const staged_to_vram = ple_pre_staged or (ple_async_active and stage_ple_vram and tile_reads > 2);
    const ple_e_va: u64 = if (ple_pre_staged)
        stage_vram_va
    else if (staged_to_vram) blk: {
        const ple_bytes: usize = @as(usize, m_tot) * @as(usize, ple_dim) * 2;
        const count_u32: u32 = @intCast(ple_bytes / 4);
        const n_vec: u32 = count_u32 >> 2;
        const copy_blocks: u32 = @min(@max((n_vec + 255) / 256, 1), 1024);
        const copy_args = abi.Hix2CopyBytesU32Args{
            .src_va = ple_stage_va,
            .dst_va = stage_vram_va,
            .count_u32 = count_u32,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.copy_bytes_u32, .{ copy_blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&copy_args), null, q_pipe);
        if (graph_cap) |gc| {
            try gc.graph.recordPatch(@intCast(lw.ple_idx), @offsetOf(abi.Hix2CopyBytesU32Args, "src_va"), .ple_e_va_u64);
        }
        break :blk stage_vram_va;
    } else ple_stage_va;

    if (m_tot <= 8 and (ple_dim & 7) == 0 and @as(u64, m_tot) * (ple_dim >> 3) <= 256) {
        const pkva = abi.Hix2Qwen4PleKvProjArgs{
            .x_va = ple_e_va,
            .key_w_va = pw.key_proj.va,
            .val_w_va = pw.value_proj.va,
            .key_out_va = rk.scratch.ple_key.va,
            .val_out_va = rk.scratch.ple_val.va,
            .m_tokens = m_tot,
            .key_rows = HCH,
            .val_rows = H,
            .k_cols = ple_dim,
        };
        const ple_grid_x: u32 = @min((HCH + H + 7) / 8, @as(u32, 128));
        try self.device.submitKernelEx(rk.q, rk.k.ple_kv_proj, .{ ple_grid_x, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pkva), null, q_pipe);
        if (graph_cap) |gc| {
            if (ple_async_active and !staged_to_vram and m_tot <= 32) {
                try gc.graph.recordPatch(@intCast(lw.ple_idx), @offsetOf(abi.Hix2Qwen4PleKvProjArgs, "x_va"), .ple_e_va_u64);
            }
        }
    } else if (use_fused_gemm) {
        const segs = [_]abi.Hix2DenseGemmSeg{
            .{
                .x_va = ple_e_va,
                .w_va = pw.key_proj.va,
                .out_va = rk.scratch.ple_key.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = HCH,
                .ldx = ple_dim,
                .ldo = HCH,
                .out_f32 = 0,
            },
            .{
                .x_va = ple_e_va,
                .w_va = pw.value_proj.va,
                .out_va = rk.scratch.ple_val.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = H,
                .ldx = ple_dim,
                .ldo = H,
                .out_f32 = 0,
            },
        };
        _ = try submitDenseExSplitK(self, rk, m_tot, ple_dim, &segs, null, key_opts);
    } else {
        const need_gemv_patch = (graph_cap != null and ple_async_active and !staged_to_vram and m_tot <= 32);
        try submitDenseExWithMode(self, rk, ple_e_va, pw.key_proj.va, rk.scratch.ple_key.va, m_tot, HCH, ple_dim, !need_gemv_patch, key_opts);
        if (need_gemv_patch) {
            try graph_cap.?.graph.recordPatch(@intCast(lw.ple_idx), @offsetOf(abi.Hix2DenseGemvArgs, "x_va"), .ple_e_va_u64);
        }
        try submitDenseExWithMode(self, rk, ple_e_va, pw.value_proj.va, rk.scratch.ple_val.va, m_tot, H, ple_dim, !need_gemv_patch, val_opts);
        if (need_gemv_patch) {
            try graph_cap.?.graph.recordPatch(@intCast(lw.ple_idx), @offsetOf(abi.Hix2DenseGemvArgs, "x_va"), .ple_e_va_u64);
        }
    }

    const pga = abi.Hix2Qwen4PleGateArgs{
        .h_in_va = rk.scratch.s.va,
        .key_va = rk.scratch.ple_key.va,
        .value_va = rk.scratch.ple_val.va,
        .norm_key_w_va = pw.norm_key.va,
        .norm_query_w_va = pw.norm_query.va,
        .norm_conv_w_va = pw.norm_conv.va,
        .gated_out_va = rk.scratch.ple_gated.va,
        .conv_in_out_va = rk.scratch.ple_conv_in.va,
        .m_tokens = m_tot,
        .hidden_size = H,
        .hc_count = HC,
        .eps = mc.rms_norm_eps,
    };
    try self.device.submitKernelEx(rk.q, rk.k.ple_gate, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pga), null, q_pipe);

    const conv_gx: u32 = (HCH + 255) / 256;
    const target_ctas: u32 = cu_count * 4;
    const target_gy: u32 = @max(@as(u32, 1), (target_ctas + conv_gx - 1) / conv_gx);
    const min_tokens_per_cta: u32 = 8;
    const conv_dil: u32 = @max(@as(u32, 1), mc.ngram_size);
    const state_len: u32 = (mc.ple_conv_kernel_size -| 1) * conv_dil;
    for (items, 0..) |it, bi| {
        const m_i: u32 = @intCast(it.tokens.len);
        const max_gy: u32 = @max(@as(u32, 1), (m_i + min_tokens_per_cta - 1) / min_tokens_per_cta);
        const conv_gy: u32 = if (m_i > 16 and m_i > state_len) @min(target_gy, max_gy) else 1;
        const row_off: u64 = @as(u64, self.batch_tok_offs[bi]) * @as(u64, HCH) * 2;
        var ple_bank_vas: [8]u64 = @splat(0);
        if (items.len == 1 and conv_gy == 1 and state_len <= 16) {
            if (resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, .ple_conv, lw.ple_idx, &ple_bank_vas)) |vb| {
                const pca_b = abi.Hix2Qwen4PleConvAddBankedArgs{
                    .h_io_va = rk.scratch.s.va + row_off,
                    .gated_va = rk.scratch.ple_gated.va + row_off,
                    .conv_in_va = rk.scratch.ple_conv_in.va + row_off,
                    .conv_w_va = pw.conv1d.va,
                    .conv_state_bank_vas = ple_bank_vas,
                    .m_tokens = m_i,
                    .total_dim = HCH,
                    .kernel_size = mc.ple_conv_kernel_size,
                    .dilation = conv_dil,
                    .base_bank = vb.base_bank,
                    .num_banks = vb.num_banks,
                };
                try self.device.submitKernelEx(rk.q, rk.k.ple_conv_add_banked, .{ conv_gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca_b), null, q_pipe);
                if (graph_cap) |gc| try gc.graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4PleConvAddBankedArgs, "base_bank"), .base_bank_u32);
                continue;
            }
        }
        const pca = abi.Hix2Qwen4PleConvAddArgs{
            .h_io_va = rk.scratch.s.va + row_off,
            .gated_va = rk.scratch.ple_gated.va + row_off,
            .conv_in_va = rk.scratch.ple_conv_in.va + row_off,
            .conv_w_va = pw.conv1d.va,
            .conv_state_io_va = rk.slots[it.sl.slot_idx].ple_conv_state[lw.ple_idx].va,
            .m_tokens = m_i,
            .total_dim = HCH,
            .kernel_size = mc.ple_conv_kernel_size,
            .dilation = conv_dil,
            .update_state = if (conv_gy > 1) 0 else 1,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.ple_conv_add, .{ conv_gx, conv_gy, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca), null, if (bi == 0) q_pipe else q_par);
        if (conv_gy > 1) {
            var pca_st = pca;
            pca_st.update_state = 1;
            try self.device.submitKernelEx(rk.q, rk.k.ple_conv_update_state, .{ conv_gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca_st), null, q_pipe);
        }
    }
}

pub fn submitLayerGdn(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    gw: *const types.LayerGdnWeights,
    items: []const types.BatchSeqItem,
    m_tot: u32,
    graph_cap: ?*types.Qwen4GraphEntry,
    verify_opt: ?VerifyBatchOpts,
) !void {
    const mc = &self.w.mc;
    const sh = rk.w.sh;
    const H: u32 = mc.hidden_size;
    const h_k: u32 = sh.h_k_local;
    const h_v: u32 = sh.h_v_local;
    const c_gdn: u32 = sh.c_gdn_local;
    const vdim: u32 = sh.v_dim_local;
    const d_k: u32 = mc.linear_key_head_dim;
    const d_v: u32 = mc.linear_value_head_dim;
    const q_scale_gdn: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(d_k))));

    const z_matched = v5InputQuantMatches(gw.qkv, gw.z);
    const z_i8_va = if (z_matched) rk.scratch.x_i8.va else rk.scratch.aux_x_i8_0.va;
    const z_sc_va = if (z_matched) rk.scratch.x_sc.va else rk.scratch.aux_x_sc_0.va;

    try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, gw.qkv, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, q_pipe);
    if (!z_matched) {
        try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, gw.z, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, m_tot, q_par);
    }
    if (m_tot > 32 and h_v >= 32 and (H & 7) == 0) {
        const gdn_ab_segs = [_]abi.Hix2DenseGemmSeg{
            .{
                .x_va = rk.scratch.blk_in.va,
                .w_va = gw.in_proj_a.va,
                .out_va = rk.scratch.gdn_a.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = h_v,
                .ldx = H,
                .ldo = h_v,
                .out_f32 = 0,
            },
            .{
                .x_va = rk.scratch.blk_in.va,
                .w_va = gw.in_proj_b.va,
                .out_va = rk.scratch.gdn_b.va,
                .g_begin = 0,
                .g_end = 0,
                .n_rows = h_v,
                .ldx = H,
                .ldo = h_v,
                .out_f32 = 0,
            },
        };
        _ = try submitDenseExSplitK(self, rk, m_tot, H, &gdn_ab_segs, null, q_par);
    } else {
        try submitDenseEx(self, rk, rk.scratch.blk_in.va, gw.in_proj_a.va, rk.scratch.gdn_a.va, m_tot, h_v, H, q_par);
        try submitDenseEx(self, rk, rk.scratch.blk_in.va, gw.in_proj_b.va, rk.scratch.gdn_b.va, m_tot, h_v, H, q_par);
    }

    const cu_count: u32 = prefill_heuristics.cuCount(self.device, @intCast(rk.dev_idx));
    const qkv_sk = v5DenseUsesSplitK(self.device, rk.dev_idx, gw.qkv, m_tot);
    const z_sk = v5DenseUsesSplitK(self.device, rk.dev_idx, gw.z, m_tot);
    const can_fuse_qkv_conv = !qkv_sk and
        !gw.qkv.isV6() and
        (gw.qkv.desc0.rot_out <= 1) and
        (gw.qkv.desc0.r_total == c_gdn) and
        (mc.linear_conv_kernel_dim == 4) and
        (verify_opt == null or verify_opt.?.num_banks == 0 or m_tot <= 4) and
        canUseV5CtaSk4(self.device, rk.dev_idx, m_tot, gw.qkv.desc0.r_total, gw.qkv.desc0.k_cols) and
        (items.len == 1 or (items.len <= 4 and blk: {
            for (items) |it| {
                if (it.tokens.len != 1) break :blk false;
            }
            break :blk true;
        }));
    var any_conv2d_item = false;
    var any_chunk_wy_item = false;
    var total_chunks_upper: u32 = 0;
    for (items) |it| {
        const m_b: u32 = @intCast(it.tokens.len);
        if (m_b >= prefill_heuristics.gdn_chunk_min_tokens) {
            any_conv2d_item = true;
            total_chunks_upper += (m_b + 15) / 16;
            if (prefill_heuristics.useGdnChunkWy(cu_count, h_v, m_b)) {
                any_chunk_wy_item = true;
            }
        }
    }
    const use_conv2d = !can_fuse_qkv_conv and
        any_conv2d_item and
        (mc.linear_conv_kernel_dim == 4) and
        (rk.scratch.qsa_q_gate.size >= @as(u64, m_tot) * c_gdn * 2);
    const qkv_proj_va: u64 = if (use_conv2d) rk.scratch.qsa_q_gate.va else rk.scratch.gdn_qkv.va;

    if (can_fuse_qkv_conv) {
        var conv_bank_vas: [8]u64 = @splat(0);
        const conv_vb = if (items.len == 1 and m_tot <= 4)
            resolveVerifyBankVas(rk, items[0].sl.slot_idx, verify_opt, .gdn_conv, lw.sub_idx, &conv_bank_vas)
        else
            null;
        var conv_vas: [4]u64 = @splat(0);
        var batched_slots: u32 = 0;
        if (conv_vb) |vb| {
            batched_slots = 2;
            for (0..m_tot) |ti| {
                const bi_dst = (@as(usize, vb.base_bank) + ti) % @as(usize, vb.num_banks);
                conv_vas[ti] = conv_bank_vas[bi_dst];
            }
        } else if (items.len > 1) {
            batched_slots = 1;
            for (items, 0..) |it, bi| {
                conv_vas[bi] = rk.slots[it.sl.slot_idx].gdn_conv_state[lw.sub_idx].va;
            }
        } else {
            conv_vas[0] = rk.slots[items[0].sl.slot_idx].gdn_conv_state[lw.sub_idx].va;
        }
        const qkv_conv_args = abi.Hix2V5GemvA8ConvSiluArgs{
            .x_i8_va = rk.scratch.x_i8.va,
            .x_sc_va = rk.scratch.x_sc.va,
            .desc_va = gw.qkv.descs.va,
            .out_va = rk.scratch.gdn_qkv.va,
            .conv_w_va = gw.conv1d.va,
            .conv_state_vas = conv_vas,
            .m_tokens = m_tot,
            .out_stride = c_gdn,
            .kernel_size = mc.linear_conv_kernel_dim,
            .update_state = 1,
            .use_slc = 1,
            .batched_slots = batched_slots,
        };
        const use_m8_conv = (m_tot > 4 and conv_vb == null and items.len == 1);
        const conv_kern = if (use_m8_conv) rk.k.v5_gemv_a8_cta_sk4_conv_silu_m8 else rk.k.v5_gemv_a8_cta_sk4_conv_silu;
        const g_r_qkv = (gw.qkv.desc0.r_total + 63) / 64;
        if (z_sk) {
            try submitV5DenseMatmul(self, rk, z_i8_va, z_sc_va, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
            try self.device.submitKernelEx(rk.q, conv_kern, .{ g_r_qkv, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qkv_conv_args), null, q_par);
            if (conv_vb) |vb| if (graph_cap) |gc| try gc.graph.recordBankVaPatch(@offsetOf(abi.Hix2V5GemvA8ConvSiluArgs, "conv_state_vas"), @intCast(m_tot), vb.num_banks, conv_bank_vas);
        } else {
            try self.device.submitKernelEx(rk.q, conv_kern, .{ g_r_qkv, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qkv_conv_args), null, q_pipe);
            if (conv_vb) |vb| if (graph_cap) |gc| try gc.graph.recordBankVaPatch(@offsetOf(abi.Hix2V5GemvA8ConvSiluArgs, "conv_state_vas"), @intCast(m_tot), vb.num_banks, conv_bank_vas);
            try submitV5DenseMatmul(self, rk, z_i8_va, z_sc_va, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_par);
        }
        if (gw.z.desc0.rot_out > 1) {
            try submitV5Unrot(self, rk, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
        }
    } else {
        try submitV5DenseMatmulGroup(self, rk, m_tot, &.{
            .{ .x_i8_va = rk.scratch.x_i8.va, .x_sc_va = rk.scratch.x_sc.va, .vh = gw.qkv, .out_va = qkv_proj_va, .out_stride = c_gdn },
            .{ .x_i8_va = z_i8_va, .x_sc_va = z_sc_va, .vh = gw.z, .out_va = rk.scratch.gdn_z.va, .out_stride = vdim },
        }, q_pipe);

        const qkv_rot = gw.qkv.desc0.rot_out > 1;
        const z_rot = gw.z.desc0.rot_out > 1;
        if (qkv_rot) {
            try submitGdnQkvUnrot(self, rk, gw.*, qkv_proj_va, m_tot, q_pipe);
            if (z_rot) try submitV5Unrot(self, rk, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_par);
        } else if (z_rot) {
            try submitV5Unrot(self, rk, gw.z, rk.scratch.gdn_z.va, m_tot, vdim, false, q_pipe);
        }
        const gca0_opts = if (!qkv_rot and z_rot) q_par else q_pipe;
        if (use_conv2d) {
            const conv_gx: u32 = @max(@as(u32, 1), (c_gdn + 511) / 512);
            for (items, 0..) |it, bi| {
                const m_b: u32 = @intCast(it.tokens.len);
                const chunk_t: u32 = prefill_heuristics.computeGdnConvChunkT(cu_count, c_gdn, m_b);
                const conv_gy: u32 = (m_b + chunk_t - 1) / chunk_t;
                const off_bytes: u64 = @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2;
                const gca2d = abi.Hix2Qwen4GdnConvSilu2dArgs{
                    .src_va = qkv_proj_va + off_bytes,
                    .dst_va = rk.scratch.gdn_qkv.va + off_bytes,
                    .conv_w_va = gw.conv1d.va,
                    .conv_state_va = rk.slots[it.sl.slot_idx].gdn_conv_state[lw.sub_idx].va,
                    .m_tokens = m_b,
                    .channels = c_gdn,
                    .kernel_size = mc.linear_conv_kernel_dim,
                    .chunk_t = chunk_t,
                };
                try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_silu_2d, .{ conv_gx, conv_gy, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca2d), null, if (bi == 0) gca0_opts else q_par);
            }
        } else {
            var gca_bank_vas: [8]u64 = @splat(0);
            if (items.len == 1) {
                if (resolveVerifyBankVas(rk, items[0].sl.slot_idx, verify_opt, .gdn_conv, lw.sub_idx, &gca_bank_vas)) |vb| {
                    const gca_b = abi.Hix2Qwen4GdnConvSiluBankedArgs{
                        .qkv_io_va = rk.scratch.gdn_qkv.va,
                        .conv_w_va = gw.conv1d.va,
                        .conv_state_bank_vas = gca_bank_vas,
                        .m_tokens = m_tot,
                        .channels = c_gdn,
                        .kernel_size = mc.linear_conv_kernel_dim,
                        .base_bank = vb.base_bank,
                        .num_banks = vb.num_banks,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_silu_banked, .{ c_gdn / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca_b), null, gca0_opts);
                    if (graph_cap) |gc| try gc.graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4GdnConvSiluBankedArgs, "base_bank"), .base_bank_u32);
                } else {
                    for (items, 0..) |it, bi| {
                        const gca = abi.Hix2Qwen4GdnConvSiluArgs{
                            .qkv_io_va = rk.scratch.gdn_qkv.va + @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2,
                            .conv_w_va = gw.conv1d.va,
                            .conv_state_io_va = rk.slots[it.sl.slot_idx].gdn_conv_state[lw.sub_idx].va,
                            .m_tokens = @intCast(it.tokens.len),
                            .channels = c_gdn,
                            .kernel_size = mc.linear_conv_kernel_dim,
                            .update_state = 1,
                        };
                        try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_silu, .{ c_gdn / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca), null, if (bi == 0) gca0_opts else q_par);
                    }
                }
            } else {
                for (items, 0..) |it, bi| {
                    const gca = abi.Hix2Qwen4GdnConvSiluArgs{
                        .qkv_io_va = rk.scratch.gdn_qkv.va + @as(u64, self.batch_tok_offs[bi]) * @as(u64, c_gdn) * 2,
                        .conv_w_va = gw.conv1d.va,
                        .conv_state_io_va = rk.slots[it.sl.slot_idx].gdn_conv_state[lw.sub_idx].va,
                        .m_tokens = @intCast(it.tokens.len),
                        .channels = c_gdn,
                        .kernel_size = mc.linear_conv_kernel_dim,
                        .update_state = 1,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.gdn_conv_silu, .{ c_gdn / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca), null, if (bi == 0) gca0_opts else q_par);
                }
            }
        }
    }

    const can_fwht_out = (gw.out.desc0.rot_in == 128 and vdim <= 4096 and d_v == 128 and gw.out.desc0.k_cols == vdim);
    if (can_fwht_out and items.len <= abi.HIX2_QWEN4_GDN_MAX_BATCH and m_tot <= 8 and h_v <= 32) {
        var rec_bank_vas: [8]u64 = @splat(0);
        if (items.len == 1) {
            if (resolveVerifyBankVas(rk, items[0].sl.slot_idx, verify_opt, .gdn_rec, lw.sub_idx, &rec_bank_vas)) |vb| {
                const rfwa_b = abi.Hix2Qwen4GdnRecNormGateFwhtBankedArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va,
                    .a_va = rk.scratch.gdn_a.va,
                    .b_va = rk.scratch.gdn_b.va,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va,
                    .z_va = rk.scratch.gdn_z.va,
                    .norm_w_va = gw.norm.va,
                    .inv_col_scale_va = gw.out.desc0.inv_col_scale_va,
                    .out_i8_va = rk.scratch.x_i8.va,
                    .out_sc_va = rk.scratch.x_sc.va,
                    .arrive_ctr_va = rk.scratch.gdn_arrive_ctr.va,
                    .state_bank_vas = rec_bank_vas,
                    .m_tokens = m_tot,
                    .base_bank = vb.base_bank,
                    .num_banks = vb.num_banks,
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .output_gate_type = @backingInt(mc.output_gate_type),
                    .col_off = gw.out.desc0.col_off,
                    .seed = if (gw.out.isV6()) gw.out.v6_desc0.col_seed else abi.HIX2_SEED_COL,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.gdn_rec_norm_gate_fwht_banked, .{ h_v, 4, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rfwa_b), null, q_pipe);
                if (graph_cap) |gc| try gc.graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4GdnRecNormGateFwhtBankedArgs, "base_bank"), .base_bank_u32);
                try submitV5DenseMatmul(self, rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, gw.out, rk.scratch.sub_out.va, m_tot, H, false, q_pipe);
                try submitV5Unrot(self, rk, gw.out, rk.scratch.sub_out.va, m_tot, H, false, q_pipe);
                return;
            }
        }
        var state_vas: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u64 = @splat(0);
        var tok_offs: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
        var m_toks: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
        for (items, 0..) |it, bi| {
            state_vas[bi] = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va;
            tok_offs[bi] = self.batch_tok_offs[bi];
            m_toks[bi] = @intCast(it.tokens.len);
        }
        const rfwa = abi.Hix2Qwen4GdnRecNormGateFwhtArgs{
            .qkv_va = rk.scratch.gdn_qkv.va,
            .a_va = rk.scratch.gdn_a.va,
            .b_va = rk.scratch.gdn_b.va,
            .a_log_va = gw.a_log.va,
            .dt_bias_va = gw.dt_bias.va,
            .y_raw_va = rk.scratch.gdn_y_raw.va,
            .z_va = rk.scratch.gdn_z.va,
            .norm_w_va = gw.norm.va,
            .inv_col_scale_va = gw.out.desc0.inv_col_scale_va,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
            .arrive_ctr_va = rk.scratch.gdn_arrive_ctr.va,
            .state_io_vas = state_vas,
            .tok_offs = tok_offs,
            .m_tokens = m_toks,
            .batch_count = @intCast(items.len),
            .num_k_heads = h_k,
            .num_v_heads = h_v,
            .head_dim = d_v,
            .update_state = 1,
            .output_gate_type = @backingInt(mc.output_gate_type),
            .col_off = gw.out.desc0.col_off,
            .seed = if (gw.out.isV6()) gw.out.v6_desc0.col_seed else abi.HIX2_SEED_COL,
            .eps = mc.rms_norm_eps,
            .q_scale = q_scale_gdn,
        };
        try self.device.submitKernelEx(rk.q, rk.k.gdn_rec_norm_gate_fwht, .{ h_v, 4, @intCast(items.len) }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rfwa), null, q_pipe);
        try submitV5DenseMatmul(self, rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, gw.out, rk.scratch.sub_out.va, m_tot, H, false, q_pipe);
        try submitV5Unrot(self, rk, gw.out, rk.scratch.sub_out.va, m_tot, H, false, q_pipe);
        return;
    }

    const chunk_scratch_opt: ?GdnChunkScratch = if (any_chunk_wy_item and d_k == 128 and d_v == 128)
        carveGdnChunkScratch(rk, m_tot, vdim, h_v, @max(@as(u32, 1), total_chunks_upper))
    else
        null;

    if (chunk_scratch_opt) |cs| {
        var phase1_first = true;
        var chunk_off: u32 = 0;

        for (items, 0..) |it, bi| {
            const m_b: u32 = @intCast(it.tokens.len);
            if (m_b >= prefill_heuristics.gdn_chunk_min_tokens) {
                const bt = prefill_heuristics.chooseGdnChunkBt(cu_count, h_v, m_b);
                const n_chunks = (m_b + bt - 1) / bt;
                const toff: u64 = self.batch_tok_offs[bi];
                const elem_off: u64 = toff * @as(u64, vdim) * 4;
                const decay_off: u64 = @as(u64, chunk_off) * @as(u64, h_v) * 4;
                const cpa = abi.Hix2Qwen4GdnChunkPrepArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                    .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                    .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .w_out_va = cs.w_va + elem_off,
                    .uv_out_va = cs.uv_va + elem_off,
                    .kend_out_va = cs.kend_va + elem_off,
                    .qeff_out_va = cs.qeff_va + elem_off,
                    .ointra_out_va = cs.ointra_va + elem_off,
                    .decay_out_va = cs.decay_va + decay_off,
                    .m_tokens = m_b,
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                };
                const prep_k = if (bt == 32) rk.k.gdn_chunk_prep_32 else rk.k.gdn_chunk_prep_16;
                try self.device.submitKernelEx(rk.q, prep_k, .{ h_v, n_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cpa), null, if (phase1_first) q_pipe else q_par);
                phase1_first = false;
                chunk_off += n_chunks;
            }
        }

        if (use_conv2d) {
            try submitGdnConvStateCommits(self, rk, lw.sub_idx, items, qkv_proj_va, c_gdn, mc.linear_conv_kernel_dim, &phase1_first);
        }

        var small_pos: usize = 0;
        while (small_pos < items.len) {
            var state_vas: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u64 = @splat(0);
            var tok_offs: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
            var m_toks: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
            var b_cnt: usize = 0;
            while (small_pos < items.len and b_cnt < abi.HIX2_QWEN4_GDN_MAX_BATCH) : (small_pos += 1) {
                const it = items[small_pos];
                const m_b: u32 = @intCast(it.tokens.len);
                if (m_b < prefill_heuristics.gdn_chunk_min_tokens) {
                    state_vas[b_cnt] = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va;
                    tok_offs[b_cnt] = self.batch_tok_offs[small_pos];
                    m_toks[b_cnt] = m_b;
                    b_cnt += 1;
                }
            }
            if (b_cnt == 0) break;
            const grba = abi.Hix2Qwen4GdnRecurrenceBatchedArgs{
                .qkv_va = rk.scratch.gdn_qkv.va,
                .a_va = rk.scratch.gdn_a.va,
                .b_va = rk.scratch.gdn_b.va,
                .a_log_va = gw.a_log.va,
                .dt_bias_va = gw.dt_bias.va,
                .y_raw_va = rk.scratch.gdn_y_raw.va,
                .state_io_vas = state_vas,
                .tok_offs = tok_offs,
                .m_tokens = m_toks,
                .batch_count = @intCast(b_cnt),
                .num_k_heads = h_k,
                .num_v_heads = h_v,
                .head_dim = d_v,
                .update_state = 1,
                .eps = mc.rms_norm_eps,
                .q_scale = q_scale_gdn,
                .pad = 0,
            };
            const rec_b_y: u32 = if (cu_count > 0 and (h_v * @as(u32, @intCast(b_cnt)) * 12) % cu_count == 0 and (h_v * @as(u32, @intCast(b_cnt)) * 8) % cu_count != 0) 12 else 8;
            try self.device.submitKernelEx(rk.q, rk.k.gdn_recurrence_batched, .{ h_v, rec_b_y, @intCast(b_cnt) }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&grba), null, if (phase1_first) q_pipe else q_par);
            phase1_first = false;
        }

        var scan_first = true;
        var scan_chunk_off: u32 = 0;
        for (items, 0..) |it, bi| {
            const m_b: u32 = @intCast(it.tokens.len);
            if (m_b >= prefill_heuristics.gdn_chunk_min_tokens) {
                const bt = prefill_heuristics.chooseGdnChunkBt(cu_count, h_v, m_b);
                const n_chunks = (m_b + bt - 1) / bt;
                const toff: u64 = self.batch_tok_offs[bi];
                const elem_off: u64 = toff * @as(u64, vdim) * 4;
                const decay_off: u64 = @as(u64, scan_chunk_off) * @as(u64, h_v) * 4;
                const csa = abi.Hix2Qwen4GdnChunkScanArgs{
                    .w_va = cs.w_va + elem_off,
                    .uv_va = cs.uv_va + elem_off,
                    .kend_va = cs.kend_va + elem_off,
                    .qeff_va = cs.qeff_va + elem_off,
                    .ointra_va = cs.ointra_va + elem_off,
                    .decay_va = cs.decay_va + decay_off,
                    .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va + elem_off,
                    .m_tokens = m_b,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .update_state = 1,
                };
                const scan_k = if (bt == 32) rk.k.gdn_chunk_scan_32 else rk.k.gdn_chunk_scan_16;
                const scan_y: u32 = if (cu_count > 0 and (h_v * 12) % cu_count == 0 and (h_v * 8) % cu_count != 0) 12 else 8;
                try self.device.submitKernelEx(rk.q, scan_k, .{ h_v, scan_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&csa), null, if (scan_first) q_pipe else q_par);
                scan_first = false;
                scan_chunk_off += n_chunks;
            }
        }
    } else if (items.len > 1) {
        var phase1_first = true;
        if (use_conv2d) {
            try submitGdnConvStateCommits(self, rk, lw.sub_idx, items, qkv_proj_va, c_gdn, mc.linear_conv_kernel_dim, &phase1_first);
        }
        var b_start: usize = 0;
        while (b_start < items.len) {
            const b_end = @min(b_start + abi.HIX2_QWEN4_GDN_MAX_BATCH, items.len);
            const b_cnt = b_end - b_start;
            var state_vas: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u64 = @splat(0);
            var tok_offs: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
            var m_toks: [abi.HIX2_QWEN4_GDN_MAX_BATCH]u32 = @splat(0);
            for (items[b_start..b_end], 0..) |it, local_bi| {
                state_vas[local_bi] = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va;
                tok_offs[local_bi] = self.batch_tok_offs[b_start + local_bi];
                m_toks[local_bi] = @intCast(it.tokens.len);
            }
            const grba = abi.Hix2Qwen4GdnRecurrenceBatchedArgs{
                .qkv_va = rk.scratch.gdn_qkv.va,
                .a_va = rk.scratch.gdn_a.va,
                .b_va = rk.scratch.gdn_b.va,
                .a_log_va = gw.a_log.va,
                .dt_bias_va = gw.dt_bias.va,
                .y_raw_va = rk.scratch.gdn_y_raw.va,
                .state_io_vas = state_vas,
                .tok_offs = tok_offs,
                .m_tokens = m_toks,
                .batch_count = @intCast(b_cnt),
                .num_k_heads = h_k,
                .num_v_heads = h_v,
                .head_dim = d_v,
                .update_state = 1,
                .eps = mc.rms_norm_eps,
                .q_scale = q_scale_gdn,
                .pad = 0,
            };
            const rec_b_y: u32 = if (cu_count > 0 and (h_v * @as(u32, @intCast(b_cnt)) * 12) % cu_count == 0 and (h_v * @as(u32, @intCast(b_cnt)) * 8) % cu_count != 0) 12 else 8;
            try self.device.submitKernelEx(rk.q, rk.k.gdn_recurrence_batched, .{ h_v, rec_b_y, @intCast(b_cnt) }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&grba), null, if (phase1_first) q_pipe else q_par);
            phase1_first = false;
            b_start = b_end;
        }
    } else {
        const it = items[0];
        const toff: u64 = self.batch_tok_offs[0];
        if (use_conv2d) {
            var phase1_first = true;
            try submitGdnConvStateCommits(self, rk, lw.sub_idx, items, qkv_proj_va, c_gdn, mc.linear_conv_kernel_dim, &phase1_first);
        }
        const rec_y: u32 = if (cu_count > 0 and (h_v * 12) % cu_count == 0 and (h_v * 8) % cu_count != 0) 12 else 8;
        var rec_bank_vas: [8]u64 = @splat(0);
        if (!use_conv2d) {
            if (resolveVerifyBankVas(rk, it.sl.slot_idx, verify_opt, .gdn_rec, lw.sub_idx, &rec_bank_vas)) |vb| {
                const gra_b = abi.Hix2Qwen4GdnRecurrenceBankedArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                    .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                    .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                    .state_bank_vas = rec_bank_vas,
                    .m_tokens = @intCast(it.tokens.len),
                    .base_bank = vb.base_bank,
                    .num_banks = vb.num_banks,
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                };
                try self.device.submitKernelEx(rk.q, rk.k.gdn_recurrence_banked, .{ h_v, rec_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra_b), null, q_pipe);
                if (graph_cap) |gc| try gc.graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4GdnRecurrenceBankedArgs, "base_bank"), .base_bank_u32);
            } else {
                const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
                    .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                    .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                    .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                    .a_log_va = gw.a_log.va,
                    .dt_bias_va = gw.dt_bias.va,
                    .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                    .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                    .m_tokens = @intCast(it.tokens.len),
                    .num_k_heads = h_k,
                    .num_v_heads = h_v,
                    .head_dim = d_v,
                    .update_state = 1,
                    .eps = mc.rms_norm_eps,
                    .q_scale = q_scale_gdn,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.gdn_recurrence, .{ h_v, rec_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), null, q_pipe);
            }
        } else {
            const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
                .qkv_va = rk.scratch.gdn_qkv.va + toff * @as(u64, c_gdn) * 2,
                .a_va = rk.scratch.gdn_a.va + toff * @as(u64, h_v) * 2,
                .b_va = rk.scratch.gdn_b.va + toff * @as(u64, h_v) * 2,
                .a_log_va = gw.a_log.va,
                .dt_bias_va = gw.dt_bias.va,
                .state_io_va = rk.slots[it.sl.slot_idx].gdn_rec_state[lw.sub_idx].va,
                .y_raw_va = rk.scratch.gdn_y_raw.va + toff * @as(u64, vdim) * 4,
                .m_tokens = @intCast(it.tokens.len),
                .num_k_heads = h_k,
                .num_v_heads = h_v,
                .head_dim = d_v,
                .update_state = 1,
                .eps = mc.rms_norm_eps,
                .q_scale = q_scale_gdn,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.gdn_recurrence, .{ h_v, rec_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), null, q_par);
        }
    }

    if (can_fwht_out) {
        const gnfa = abi.Hix2Qwen4GdnNormGateFwhtArgs{
            .y_raw_va = rk.scratch.gdn_y_raw.va,
            .z_va = rk.scratch.gdn_z.va,
            .norm_w_va = gw.norm.va,
            .inv_col_scale_va = gw.out.desc0.inv_col_scale_va,
            .out_i8_va = rk.scratch.x_i8.va,
            .out_sc_va = rk.scratch.x_sc.va,
            .m_tokens = m_tot,
            .num_v_heads = h_v,
            .head_dim = d_v,
            .output_gate_type = @backingInt(mc.output_gate_type),
            .col_off = gw.out.desc0.col_off,
            .seed = if (gw.out.isV6()) gw.out.v6_desc0.col_seed else abi.HIX2_SEED_COL,
            .eps = mc.rms_norm_eps,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.gdn_norm_gate_fwht, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gnfa), null, q_pipe);
        try submitV5DenseMatmul(self, rk, rk.scratch.x_i8.va, rk.scratch.x_sc.va, gw.out, rk.scratch.sub_out.va, m_tot, H, false, q_pipe);
        try submitV5Unrot(self, rk, gw.out, rk.scratch.sub_out.va, m_tot, H, false, q_pipe);
    } else {
        const gna = abi.Hix2Qwen4GdnNormGateArgs{
            .y_raw_va = rk.scratch.gdn_y_raw.va,
            .z_va = rk.scratch.gdn_z.va,
            .norm_w_va = gw.norm.va,
            .out_va = rk.scratch.gdn_out.va,
            .m_tokens = m_tot,
            .num_v_heads = h_v,
            .head_dim = d_v,
            .output_gate_type = @backingInt(mc.output_gate_type),
            .eps = mc.rms_norm_eps,
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.gdn_norm_gate, .{ h_v, m_tot, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gna), null, q_pipe);
        try submitV5Dense(self, rk, rk.scratch.gdn_out.va, gw.out, rk.scratch.sub_out.va, m_tot, H, false);
    }
}

pub fn submitLayerQsa(
    self: anytype,
    rk: Qwen4RankView,
    lw: *const types.LayerWeights,
    qw: *const types.LayerQsaWeights,
    items: []const types.BatchSeqItem,
    m_tot: u32,
    r: usize,
    graph_cap: ?*types.Qwen4GraphEntry,
    verify_opt: ?VerifyBatchOpts,
    qsa_stage_counts: ?qsa_kvstream_mod.QsaKvStream.StageCounts,
) !void {
    const mc = &self.w.mc;
    const sh = rk.w.sh;
    const H: u32 = mc.hidden_size;
    const D: u32 = mc.head_dim;
    const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(D)) * @as(f64, mc.partial_rotary_factor)));
    const h_q: u32 = sh.h_q_local;
    const h_kv: u32 = sh.h_kv_local;
    const i_h: u32 = mc.indexer_n_heads;
    const i_d: u32 = mc.indexer_head_dim;
    const i_comp: u32 = mc.indexer_compress_ratio;
    const eff_budget: u32 = self.effectiveIndexerBudget();
    const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
    const qsa_score_stride: u64 = @as(u64, self.cfg.max_seq_len) / @as(u64, @max(@as(u32, 1), i_comp)) + 1;
    const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(i_d))));
    const prefill_threads: u32 = if (self.device.gfxTarget(@intCast(rk.dev_idx)) >= 110000) 128 else 256;
    const cu_count: u32 = prefill_heuristics.cuCount(self.device, @intCast(rk.dev_idx));

    const k_match_q = v5InputQuantMatches(qw.q, qw.k);
    const k_i8_va = if (k_match_q) rk.scratch.x_i8.va else rk.scratch.aux_x_i8_0.va;
    const k_sc_va = if (k_match_q) rk.scratch.x_sc.va else rk.scratch.aux_x_sc_0.va;
    const v_match_q = v5InputQuantMatches(qw.q, qw.v);
    const v_match_k = (!k_match_q) and v5InputQuantMatches(qw.k, qw.v);
    const v_i8_va = if (v_match_q) rk.scratch.x_i8.va else if (v_match_k) rk.scratch.aux_x_i8_0.va else rk.scratch.aux_x_i8_1.va;
    const v_sc_va = if (v_match_q) rk.scratch.x_sc.va else if (v_match_k) rk.scratch.aux_x_sc_0.va else rk.scratch.aux_x_sc_1.va;

    try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, qw.q, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, q_pipe);
    if (!k_match_q) {
        try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, qw.k, rk.scratch.aux_x_i8_0.va, rk.scratch.aux_x_sc_0.va, m_tot, q_par);
    }
    if (!v_match_q and !v_match_k) {
        try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, qw.v, rk.scratch.aux_x_i8_1.va, rk.scratch.aux_x_sc_1.va, m_tot, q_par);
    }
    try submitDenseEx(self, rk, rk.scratch.blk_in.va, qw.idx_qk.va, rk.scratch.qsa_idx_qk.va, m_tot, (i_h + 1) * i_d, H, q_par);

    try submitV5DenseMatmulGroup(self, rk, m_tot, &.{
        .{ .x_i8_va = rk.scratch.x_i8.va, .x_sc_va = rk.scratch.x_sc.va, .vh = qw.q, .out_va = rk.scratch.qsa_q_gate.va, .out_stride = h_q * 2 * D },
        .{ .x_i8_va = k_i8_va, .x_sc_va = k_sc_va, .vh = qw.k, .out_va = rk.scratch.qsa_k.va, .out_stride = h_kv * D },
        .{ .x_i8_va = v_i8_va, .x_sc_va = v_sc_va, .vh = qw.v, .out_va = rk.scratch.qsa_v.va, .out_stride = h_kv * D },
    }, q_pipe);

    var qsa_ring_banks: [8]u64 = @splat(0);
    const qsa_ring_vb = if (items.len == 1 and i_comp <= 16)
        resolveVerifyBankVas(rk, items[0].sl.slot_idx, verify_opt, .qsa_ring, lw.sub_idx, &qsa_ring_banks)
    else
        null;

    for (items, 0..) |it, bi| {
        const toff: u64 = self.batch_tok_offs[bi];
        const len_i: u32 = @intCast(it.tokens.len);
        const r_sl = &rk.slots[it.sl.slot_idx];
        const ring_read_va = if (qsa_ring_vb) |vb| qsa_ring_banks[vb.base_bank] else r_sl.qsa_idx_k_ring[lw.sub_idx].va;
        const ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
            .qk_idx_va = rk.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
            .q_ln_w_va = qw.idx_q_ln.va,
            .k_ln_w_va = qw.idx_k_ln.va,
            .q_out_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
            .k_raw_ring_va = ring_read_va,
            .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
            .m_tokens = len_i,
            .pos_start = it.pos_start,
            .idx_n_heads = i_h,
            .idx_head_dim = i_d,
            .compress_ratio = i_comp,
            .rotary_dim = rot_dim,
            .rope_theta = mc.rope_theta,
            .eps = mc.rms_norm_eps,
            .mrope_pos_va = if (it.sl.mrope_pos.len > 0) rk.scratch.mrope_pos.va else 0,
            .mrope_len = @intCast(it.sl.mrope_pos.len / 3),
            .rope_delta = it.sl.rope_delta,
        };
        if (len_i > 4 and graph_cap == null and i_h == 4 and i_d == 128) {
            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_prep_prefill, .{ len_i, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_par);
        } else {
            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_prep, .{ len_i, i_h + 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_par);
            if (graph_cap) |gc| {
                try gc.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
                if (qsa_ring_vb) |vb| {
                    try gc.graph.recordBankVaPatch(@offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "k_raw_ring_va"), 1, vb.num_banks, qsa_ring_banks);
                }
            }
        }
    }

    var q3_first = true;
    if (qw.q.desc0.rot_out > 1) {
        try submitV5Unrot(self, rk, qw.q, rk.scratch.qsa_q_gate.va, m_tot, h_q * 2 * D, false, q_pipe);
        q3_first = false;
    }
    if (qw.k.desc0.rot_out > 1) {
        try submitV5Unrot(self, rk, qw.k, rk.scratch.qsa_k.va, m_tot, h_kv * D, false, if (q3_first) q_pipe else q_par);
        q3_first = false;
    }
    if (qw.v.desc0.rot_out > 1) {
        try submitV5Unrot(self, rk, qw.v, rk.scratch.qsa_v.va, m_tot, h_kv * D, false, if (q3_first) q_pipe else q_par);
        q3_first = false;
    }
    var first_rc = true;
    for (items, 0..) |it, bi| {
        const toff: u64 = self.batch_tok_offs[bi];
        const len_i: u32 = @intCast(it.tokens.len);
        const r_sl = &rk.slots[it.sl.slot_idx];
        if (qsa_ring_vb) |vb| {
            const rc_b = abi.Hix2Qwen4QsaIdxRingCommitBankedArgs{
                .qk_idx_va = rk.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
                .ring_vas = qsa_ring_banks,
                .m_tokens = len_i,
                .pos_start = it.pos_start,
                .idx_n_heads = i_h,
                .idx_head_dim = i_d,
                .compress_ratio = i_comp,
                .base_bank = vb.base_bank,
                .num_banks = vb.num_banks,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_ring_commit_banked, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rc_b), null, if (q3_first and first_rc) q_pipe else q_par);
            first_rc = false;
            if (graph_cap) |gc| {
                try gc.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxRingCommitBankedArgs, "pos_start"), .pos_u32);
                try gc.graph.recordPatch(0, @offsetOf(abi.Hix2Qwen4QsaIdxRingCommitBankedArgs, "base_bank"), .base_bank_u32);
            }
            continue;
        }
        if (len_i > 4 and graph_cap == null and ((it.pos_start + len_i) % i_comp) == 0) {
            continue;
        }
        const rc_ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
            .qk_idx_va = rk.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
            .q_ln_w_va = qw.idx_q_ln.va,
            .k_ln_w_va = qw.idx_k_ln.va,
            .q_out_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
            .k_raw_ring_va = r_sl.qsa_idx_k_ring[lw.sub_idx].va,
            .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
            .m_tokens = len_i,
            .pos_start = it.pos_start,
            .idx_n_heads = i_h,
            .idx_head_dim = i_d,
            .compress_ratio = i_comp,
            .rotary_dim = rot_dim,
            .rope_theta = mc.rope_theta,
            .eps = mc.rms_norm_eps,
            .mrope_pos_va = if (it.sl.mrope_pos.len > 0) rk.scratch.mrope_pos.va else 0,
            .mrope_len = @intCast(it.sl.mrope_pos.len / 3),
            .rope_delta = it.sl.rope_delta,
        };
        try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rc_ipa), null, if (q3_first and first_rc) q_pipe else q_par);
        first_rc = false;
        if (graph_cap) |gc| try gc.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
    }

    if (r == 0 and self.qsa_ws != null) {
        try qsa_ws.runQsaLayerWorkingSet(self, &self.qsa_ws.?, lw.*, qw.*, items);
    } else {
        const kp = &(rk.kv_pager.*.?);
        const is_stream = (rk.qsa_kvstream.* != null);
        const is_stage = is_stream and (qsa_stage_counts != null);
        const stage_n_active: u32 = if (qsa_stage_counts) |sc| sc.n_active else 0;
        const stage_n_copy: u32 = if (qsa_stage_counts) |sc| sc.n_copy else 0;
        const stage_in_ring: bool = if (qsa_stage_counts) |sc| sc.in_ring else false;
        const qsa_kv_va: u64 = if (rk.qsa_kvstream.*) |*qs|
            (if (is_stage and !stage_in_ring) qs.stageVa() else qs.ringLayerVa(lw.sub_idx))
        else
            kp.kv_pool_slices[lw.sub_idx].va;
        const qsa_kv_res_va: u64 = if (rk.qsa_kvstream.*) |*qs|
            (if (is_stage) qs.stageMapVa() else qs.resVa(lw.sub_idx))
        else
            0;
        const qsa_host_kv_va: u64 = if (rk.qsa_kvstream.*) |*qs| qs.hostLayerVa(lw.sub_idx) else 0;
        const qsa_stream_blocks: u32 = if (rk.qsa_kvstream.*) |*qs| @intCast(qs.cfg.n_host_blocks) else 0;
        const qsa_stream_slots: u32 = if (rk.qsa_kvstream.*) |*qs|
            (if (is_stage) stage_n_active else @intCast(qs.cfg.n_ring_slots))
        else
            0;
        const max_blks_per_seq: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);

        if (is_stage and stage_n_copy > 0) {
            const qs = &(rk.qsa_kvstream.*.?);
            try self.device.submitBarrierEx(
                rk.q,
                &.{ qs.stage_done_sigs[lw.sub_idx] },
                null,
                .{ .barrier = true, .acquire = .system, .release = .agent },
            );
        }

        for (items, 0..) |it, bi| {
            const toff: u64 = self.batch_tok_offs[bi];
            const len_i: u32 = @intCast(it.tokens.len);
            const r_sl = &rk.slots[it.sl.slot_idx];
            const qsa_bt_va = kp.block_table_slices[lw.sub_idx].va +
                @as(u64, it.sl.slot_idx) * max_blks_per_seq * 4;
            const qpa = abi.Hix2Qwen4QsaPrepArgs{
                .q_gate_va = rk.scratch.qsa_q_gate.va + toff * @as(u64, h_q * 2 * D) * 2,
                .k_va = rk.scratch.qsa_k.va + toff * @as(u64, h_kv * D) * 2,
                .v_va = rk.scratch.qsa_v.va + toff * @as(u64, h_kv * D) * 2,
                .q_norm_w_va = qw.q_norm.va,
                .k_norm_w_va = qw.k_norm.va,
                .q_out_va = rk.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
                .gate_out_va = rk.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
                .kv_pool_va = qsa_kv_va,
                .block_table_va = qsa_bt_va,
                .m_tokens = len_i,
                .pos_start = it.pos_start,
                .num_q_heads = h_q,
                .num_kv_heads = h_kv,
                .head_dim = D,
                .rotary_dim = rot_dim,
                .block_size = 16,
                .rope_theta = mc.rope_theta,
                .eps = mc.rms_norm_eps,
                .kv_mode = @backingInt(self.cfg.kv_mode),
                .mrope_pos_va = if (it.sl.mrope_pos.len > 0) rk.scratch.mrope_pos.va else 0,
                .mrope_len = @intCast(it.sl.mrope_pos.len / 3),
                .rope_delta = it.sl.rope_delta,
                .kv_host_pool_va = qsa_host_kv_va,
                .kv_res_va = qsa_kv_res_va,
                .kv_stream_blocks = qsa_stream_blocks,
                .kv_stream_slots = qsa_stream_slots,
            };
            try self.device.submitKernelEx(rk.q, rk.k.qsa_prep, .{ len_i, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null, if (bi == 0) q_pipe else q_par);
            if (graph_cap) |gc| try gc.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaPrepArgs, "pos_start"), .pos_u32);

            const seq_len_total_i: u32 = it.pos_start + len_i;
            if (seq_len_total_i > eff_budget) {
                const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                    .q_idx_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                    .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
                    .scores_scratch_va = rk.scratch.qsa_scores.va + toff * qsa_score_stride * 4,
                    .sel_blocks_va = rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4,
                    .sel_counts_va = rk.scratch.qsa_sel_counts.va + toff * 4,
                    .m_tokens = len_i,
                    .pos_start = it.pos_start,
                    .seq_len_total = seq_len_total_i,
                    .idx_n_heads = i_h,
                    .idx_head_dim = i_d,
                    .compress_ratio = i_comp,
                    .max_sel_blocks = max_sel,
                    .idx_scale = idx_scale_qsa,
                };
                if (len_i > 4 and graph_cap == null and i_d == 128 and i_h <= 8) {
                    const n_vis_max: u32 = @min(seq_len_total_i / i_comp, (it.pos_start + len_i) / i_comp);
                    if (n_vis_max > max_sel) {
                        const idx_rdna2 = self.device.gfxTarget(@intCast(rk.dev_idx)) < 110000;
                        const idx_bm: u32 = if (idx_rdna2) 64 else 32;
                        const idx_bn: u32 = if (idx_rdna2) 128 else 64;
                        try self.device.submitKernelEx(
                            rk.q,
                            rk.k.qsa_idx_score_gemm,
                            .{ (n_vis_max + idx_bn - 1) / idx_bn, (len_i + idx_bm - 1) / idx_bm, 1 },
                            .{ prefill_threads, 1, 1 },
                            0,
                            std.mem.asBytes(&tka),
                            null,
                            q_par,
                        );
                    }
                } else {
                    try self.device.submitKernelEx(rk.q, rk.k.qsa_idx_topk, .{ len_i, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, q_par);
                    if (graph_cap) |gc| {
                        try gc.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "pos_start"), .pos_u32);
                        try gc.graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "seq_len_total"), .seq_len_u32);
                    }
                }
            }
        }

        if (graph_cap == null and i_d == 128 and i_h <= 8) {
            var first_topk_sel = true;
            for (items, 0..) |it, bi| {
                const toff: u64 = self.batch_tok_offs[bi];
                const len_i: u32 = @intCast(it.tokens.len);
                const seq_len_total_i: u32 = it.pos_start + len_i;
                if (len_i <= 4 or seq_len_total_i <= eff_budget) continue;
                const r_sl = &rk.slots[it.sl.slot_idx];
                const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                    .q_idx_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
                    .k_comp_va = r_sl.qsa_idx_k_comp[lw.sub_idx].va,
                    .scores_scratch_va = rk.scratch.qsa_scores.va + toff * qsa_score_stride * 4,
                    .sel_blocks_va = rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4,
                    .sel_counts_va = rk.scratch.qsa_sel_counts.va + toff * 4,
                    .m_tokens = len_i,
                    .pos_start = it.pos_start,
                    .seq_len_total = seq_len_total_i,
                    .idx_n_heads = i_h,
                    .idx_head_dim = i_d,
                    .compress_ratio = i_comp,
                    .max_sel_blocks = max_sel,
                    .idx_scale = idx_scale_qsa,
                };
                try self.device.submitKernelEx(
                    rk.q,
                    rk.k.qsa_idx_topk_select,
                    .{ len_i, 1, 1 },
                    .{ 256, 1, 1 },
                    0,
                    std.mem.asBytes(&tka),
                    null,
                    if (first_topk_sel) q_pipe else q_par,
                );
                first_topk_sel = false;
            }
        }

        if (is_stream and !is_stage) {
            const qs = &(rk.qsa_kvstream.*.?);
            var s_idxs: [256]usize = undefined;
            var s_pos: [256]u32 = undefined;
            var s_len: [256]u32 = undefined;
            std.debug.assert(items.len <= s_idxs.len);
            for (items, 0..) |it, bi| {
                s_idxs[bi] = it.sl.slot_idx;
                s_pos[bi] = it.pos_start;
                s_len[bi] = @intCast(it.tokens.len);
            }
            writeQsaLayerResolveItems(
                qs,
                kp,
                lw.sub_idx,
                rk.scratch,
                self.batch_tok_offs[0..items.len],
                eff_budget,
                max_sel,
                s_idxs[0..items.len],
                s_pos[0..items.len],
                s_len[0..items.len],
            );
            try submitQsaRingResolveAndCopy(self.device, rk, qs, lw.sub_idx, @intCast(items.len));
        }

        var split_offs: [128]u32 = undefined;
        var split_cnts: [128]u32 = undefined;
        var split_tok_cursor: u32 = 0;
        var any_split = false;
        var first_attn = true;

        for (items, 0..) |it, bi| {
            const toff: u64 = self.batch_tok_offs[bi];
            const len_i: u32 = @intCast(it.tokens.len);
            const seq_len_total_i: u32 = it.pos_start + len_i;
            const use_sparse_i: u32 = if (seq_len_total_i > eff_budget) 1 else 0;
            const qsa_bt_va = kp.block_table_slices[lw.sub_idx].va +
                @as(u64, it.sl.slot_idx) * max_blks_per_seq * 4;
            const attn_bt_va: u64 = if (is_stage) rk.qsa_kvstream.*.?.stageBtVa(lw.sub_idx, bi) else qsa_bt_va;
            const attn_res_va: u64 = if (is_stage) 0 else qsa_kv_res_va;
            const span_i: u32 = if (use_sparse_i != 0) @min(seq_len_total_i, eff_budget) else seq_len_total_i;

            if (len_i > 8 and graph_cap == null and h_kv > 0 and (h_q % h_kv) == 0 and (h_q / h_kv) <= 8 and D == 256) {
                const tile_q_i: u32 = if (len_i >= 12) (if (prefill_threads == 128) 16 else 8) else 4;
                const min_blks_per_split: u32 = if (use_sparse_i != 0) 8 else 4;
                const target_waves: u32 = if (span_i >= 512 and len_i <= self.max_split_toks) 2 else 1;
                const qsa_rec_bytes: u64 = @intCast(KvPagerMod.headRecordBytes(self.cfg.kv_mode, D));
                const kv_bytes_per_key: u64 = if (use_sparse_i == 0) 2 * @as(u64, h_kv) * qsa_rec_bytes else 0;
                const l3_stripe_bytes: u64 = if (use_sparse_i == 0) 64 * 1024 * 1024 else 0;
                const n_splits = prefill_heuristics.computeAttnSplitsL3(
                    cu_count,
                    len_i,
                    tile_q_i,
                    h_kv,
                    span_i,
                    16,
                    min_blks_per_split,
                    @intCast(types.qsa_max_splits),
                    target_waves,
                    kv_bytes_per_key,
                    l3_stripe_bytes,
                );
                if (n_splits <= 1) {
                    try submitQsaAttnPrefillRes(
                        self,
                        rk,
                        qsa_kv_va,
                        attn_res_va,
                        attn_bt_va,
                        if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                        if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                        toff,
                        len_i,
                        it.pos_start,
                        seq_len_total_i,
                        use_sparse_i,
                        max_sel,
                        1,
                        0,
                        prefill_threads,
                        if (first_attn) q_pipe else q_par,
                    );
                    first_attn = false;
                    if (bi < split_cnts.len) split_cnts[bi] = 0;
                } else if (len_i <= self.max_split_toks and bi < split_offs.len) {
                    if (any_split and split_tok_cursor + len_i > self.max_split_toks) {
                        var first_red = true;
                        for (items[0..bi], 0..) |it_r, bi_r| {
                            if (bi_r >= split_cnts.len or split_cnts[bi_r] == 0) continue;
                            try submitQsaAttnReduce(
                                self,
                                rk,
                                self.batch_tok_offs[bi_r],
                                @intCast(it_r.tokens.len),
                                split_offs[bi_r],
                                split_cnts[bi_r],
                                if (first_red) q_pipe else q_par,
                            );
                            split_cnts[bi_r] = 0;
                            first_red = false;
                        }
                        split_tok_cursor = 0;
                        any_split = false;
                        first_attn = true;
                    }
                    try submitQsaAttnPrefillRes(
                        self,
                        rk,
                        qsa_kv_va,
                        attn_res_va,
                        attn_bt_va,
                        if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                        if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                        toff,
                        len_i,
                        it.pos_start,
                        seq_len_total_i,
                        use_sparse_i,
                        max_sel,
                        n_splits,
                        split_tok_cursor,
                        prefill_threads,
                        if (first_attn) q_pipe else q_par,
                    );
                    first_attn = false;
                    split_offs[bi] = split_tok_cursor;
                    split_cnts[bi] = n_splits;
                    split_tok_cursor += len_i;
                    any_split = true;
                } else {
                    if (any_split) {
                        var first_red = true;
                        for (items[0..bi], 0..) |it_r, bi_r| {
                            if (bi_r >= split_cnts.len or split_cnts[bi_r] == 0) continue;
                            try submitQsaAttnReduce(
                                self,
                                rk,
                                self.batch_tok_offs[bi_r],
                                @intCast(it_r.tokens.len),
                                split_offs[bi_r],
                                split_cnts[bi_r],
                                if (first_red) q_pipe else q_par,
                            );
                            split_cnts[bi_r] = 0;
                            first_red = false;
                        }
                        split_tok_cursor = 0;
                        any_split = false;
                    }
                    var sub_off: u32 = 0;
                    while (sub_off < len_i) {
                        const sub_m: u32 = @min(len_i - sub_off, self.max_split_toks);
                        const sub_tile_q: u32 = if (sub_m >= 12) (if (prefill_threads == 128) 16 else 8) else 4;
                        const sub_splits = prefill_heuristics.computeAttnSplitsL3(
                            cu_count,
                            sub_m,
                            sub_tile_q,
                            h_kv,
                            span_i,
                            16,
                            min_blks_per_split,
                            @intCast(types.qsa_max_splits),
                            target_waves,
                            kv_bytes_per_key,
                            l3_stripe_bytes,
                        );
                        try submitQsaAttnPrefillRes(
                            self,
                            rk,
                            qsa_kv_va,
                            attn_res_va,
                            attn_bt_va,
                            if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + (toff + sub_off) * @as(u64, max_sel) * 4 else 0,
                            if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + (toff + sub_off) * 4 else 0,
                            toff + sub_off,
                            sub_m,
                            it.pos_start + sub_off,
                            seq_len_total_i,
                            use_sparse_i,
                            max_sel,
                            sub_splits,
                            0,
                            prefill_threads,
                            q_pipe,
                        );
                        if (sub_splits > 1) {
                            try submitQsaAttnReduce(
                                self,
                                rk,
                                toff + sub_off,
                                sub_m,
                                0,
                                sub_splits,
                                q_pipe,
                            );
                        }
                        sub_off += sub_m;
                    }
                    first_attn = true;
                    if (bi < split_cnts.len) split_cnts[bi] = 0;
                }
                continue;
            }

            const can_split = (bi < split_offs.len and split_tok_cursor + len_i <= self.max_split_toks) and
                ((len_i <= 4 and span_i >= 128) or
                (len_i > 4 and graph_cap == null and prefill_heuristics.computeAttnSplits(
                    cu_count,
                    len_i,
                    1,
                    h_kv,
                    span_i,
                    16,
                    4,
                    @intCast(types.qsa_max_splits),
                ) > 1));
            const n_splits = try submitQsaAttnExRes(
                self,
                rk,
                qsa_kv_va,
                attn_res_va,
                attn_bt_va,
                if (use_sparse_i != 0) rk.scratch.qsa_sel_blocks.va + toff * @as(u64, max_sel) * 4 else 0,
                if (use_sparse_i != 0) rk.scratch.qsa_sel_counts.va + toff * 4 else 0,
                toff,
                len_i,
                it.pos_start,
                seq_len_total_i,
                use_sparse_i,
                max_sel,
                span_i,
                can_split,
                false,
                split_tok_cursor,
                if (first_attn) q_pipe else q_par,
                if (graph_cap) |gc| &gc.graph else null,
                bi,
                @intCast(items.len),
            );
            first_attn = false;
            if (can_split) {
                split_offs[bi] = split_tok_cursor;
                split_cnts[bi] = n_splits;
                split_tok_cursor += len_i;
                any_split = true;
            } else if (bi < split_cnts.len) {
                split_cnts[bi] = 0;
            }
        }
        if (any_split) {
            var first_red = true;
            for (items, 0..) |it, bi| {
                if (bi >= split_cnts.len or split_cnts[bi] == 0) continue;
                try submitQsaAttnReduce(
                    self,
                    rk,
                    self.batch_tok_offs[bi],
                    @intCast(it.tokens.len),
                    split_offs[bi],
                    split_cnts[bi],
                    if (first_red) q_pipe else q_par,
                );
                first_red = false;
            }
        }
        if (is_stage and stage_n_copy > 0) {
            const qs = &(rk.qsa_kvstream.*.?);
            try self.device.submitBarrierEx(
                rk.q,
                &.{},
                &qs.attn_done_sigs[lw.sub_idx],
                .{ .barrier = true, .acquire = .agent, .release = .system },
            );
            if (lw.sub_idx + 1 < qs.cfg.num_qsa_layers) {
                try qs.submitLayerStageCopy(
                    self.device,
                    rk.k.qsa_kv_stage_copy,
                    lw.sub_idx + 1,
                    stage_n_copy,
                    &.{ qs.attn_done_sigs[lw.sub_idx] },
                    &qs.stage_done_sigs[lw.sub_idx + 1],
                );
            }
        }
    }
    try submitV5Dense(self, rk, rk.scratch.qsa_attn_out.va, qw.o, rk.scratch.sub_out.va, m_tot, H, false);
}

fn tryAddTokenExperts(
    tok_rids: []const u32,
    slot_budget: usize,
    seen_bits: *[16]u64,
    uniq_eids: []u32,
    sub_uniq: *usize,
) bool {
    const start_uniq = sub_uniq.*;
    for (tok_rids) |eid| {
        if (eid < 1024) {
            const w = eid >> 6;
            const mask = @as(u64, 1) << @as(u6, @intCast(eid & 63));
            if ((seen_bits[w] & mask) != 0) continue;
            if (sub_uniq.* >= slot_budget or sub_uniq.* >= uniq_eids.len) {
                for (uniq_eids[start_uniq..sub_uniq.*]) |ue| {
                    seen_bits[ue >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(ue & 63)));
                }
                sub_uniq.* = start_uniq;
                return false;
            }
            seen_bits[w] |= mask;
        } else {
            if (std.mem.indexOfScalar(u32, uniq_eids[0..sub_uniq.*], eid) != null) continue;
            if (sub_uniq.* >= slot_budget or sub_uniq.* >= uniq_eids.len) {
                sub_uniq.* = start_uniq;
                return false;
            }
        }
        uniq_eids[sub_uniq.*] = eid;
        sub_uniq.* += 1;
    }
    return true;
}

fn markRank0Phase(
    self: anytype,
    phase: prof_mod.PhaseId,
    emit_phase: bool,
    graph_entry0: ?*types.Qwen4GraphEntry,
) !void {
    if (emit_phase) {
        if (self.prof) |p| {
            if (p.allocPhaseSignal(phase)) |ps| {
                try self.device.submitBarrierEx(self.rankAt(0).q, &.{}, ps, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
            }
        }
    } else if (graph_entry0) |ge| {
        try ge.graph.markPhase(@intFromEnum(phase));
    }
}

pub const NextHcReady = struct {
    s_hat: bool = false,
    s_hat_i8: bool = false,
    inj: bool = false,
    s_hat_skip_f16: bool = false,
};

pub fn submitLayerMoe(
    self: anytype,
    l: usize,
    m_tot: u32,
    w: usize,
    sub_out_vas: *const [abi.HIX2_TP_MAX_WORLD]u64,
    is_last_layer: bool,
    next_has_ple: bool,
    next_attn_norm_va: u64,
    emit_phase: bool,
    graph_entry0: ?*types.Qwen4GraphEntry,
) !NextHcReady {
    _ = is_last_layer;
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
    const top_k: u32 = mc.num_experts_per_tok;
    const n_exp: u32 = mc.n_routed_experts;
    const num_layers = self.w.layers.len;

    var sh_states: [abi.HIX2_TP_MAX_WORLD]SharedStage = @splat(.fwht_in);
    var early_fwht_w13: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
    const pairs: u32 = m_tot * top_k;
    const want_lookahead = self.cfg.moe_lookahead and (m_tot == 1) and (l + 1 < num_layers);
    var mlp_s_hat_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_down_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_down_i8_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_down_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_inj_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_up_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_up_i8_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_up_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var mlp_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    const use_hc_sharded = (w > 1) and (self.w.sh.hc_sharded or (self.hc_hybrid_enabled and self.w.sh.hc_hybrid and ((m_tot > 32) or (m_tot >= 12 and self.cfg.max_chunk > 32))));
    const use_hc_shard_up = use_hc_sharded and (self.w.sh.hc_sharded or self.hc_up_shard_enabled);
    var mlp_prequant = true;
    var mlp_skip_shat_f16 = true;
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const lw = &rk.w.layers[l];
        if (!canUseFusedHcCombineNormQuantInj(rk, m_tot, lw.mlp_hc, use_hc_sharded)) {
            mlp_prequant = false;
            mlp_skip_shat_f16 = false;
            break;
        }
        if (!canUseHcUpShatI8(rk, m_tot, lw.mlp_hc, use_hc_sharded, use_hc_shard_up)) {
            mlp_skip_shat_f16 = false;
        }
    }
    const mlp_precomp_inj = mlp_prequant and (self.rankAt(0).w.layers[l].mlp_hc.inj.va != 0);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const lw = &rk.w.layers[l];
        mlp_s_hat_vas[r] = rk.scratch.s_hat.va;
        mlp_down_vas[r] = lw.mlp_hc.down.va;
        mlp_down_i8_vas[r] = lw.mlp_hc.down_i8.va;
        mlp_down_sc_vas[r] = lw.mlp_hc.down_sc.va;
        mlp_inj_vas[r] = lw.mlp_hc.inj.va;
        mlp_up_vas[r] = lw.mlp_hc.up.va;
        mlp_up_i8_vas[r] = lw.mlp_hc.up_i8.va;
        mlp_up_sc_vas[r] = lw.mlp_hc.up_sc.va;
        mlp_out_vas[r] = rk.scratch.blk_in.va;
        if (mlp_prequant) {
            try submitHcCombineNormQuantInj(self, rk, &lw.mlp_hc, m_tot, mlp_skip_shat_f16, mlp_precomp_inj);
        } else {
            try submitHcCombineNorm(self, rk, lw.mlp_hc.norm.va, rk.scratch.s_hat.va, m_tot);
        }
    }
    try submitHcDownUpAllRanksOpt(self, w, m_tot, mlp_s_hat_vas[0..w], mlp_down_vas[0..w], mlp_down_i8_vas[0..w], mlp_down_sc_vas[0..w], mlp_inj_vas[0..w], mlp_up_vas[0..w], mlp_up_i8_vas[0..w], mlp_up_sc_vas[0..w], mlp_out_vas[0..w], mlp_prequant, mlp_precomp_inj, mlp_skip_shat_f16);
    try markRank0Phase(self, .hc_in, emit_phase, graph_entry0);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const lw = &rk.w.layers[l];

        if (self.w.expert_pager != null) {
            const ra = abi.Hix2Qwen4RouterTopk8Args{
                .x_va = rk.scratch.blk_in.va,
                .gate_w_va = lw.moe.gate.va,
                .out_ids_va = rk.scratch.rids.va,
                .out_weights_va = rk.scratch.rwts.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .num_experts = n_exp,
                .top_k = top_k,
                .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_pipe);
            if (want_lookahead) {
                const pra = abi.Hix2Qwen4RouterTopk8Args{
                    .x_va = rk.scratch.blk_in.va,
                    .gate_w_va = rk.w.layers[l + 1].moe.gate.va,
                    .out_ids_va = rk.scratch.pred_rids.va,
                    .out_weights_va = rk.scratch.pred_rwts.va,
                    .m_tokens = 1,
                    .hidden_size = H,
                    .num_experts = n_exp,
                    .top_k = top_k,
                    .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pra), null, q_par);
            }
            try advanceSharedExpert(self, rk, &sh_states[r], lw.moe, m_tot, q_par);
            try self.device.submitBarrier(rk.q, &.{}, rk.drain_sig);
            while (sh_states[r] != .done) {
                try advanceSharedExpert(self, rk, &sh_states[r], lw.moe, m_tot, q_pipe);
            }
            self.device.flushQueue(rk.q);
        } else if (n_exp <= 512 and @as(u64, m_tot) * n_exp * 4 <= rk.scratch.r_out.size and (m_tot <= 16 or (H & 7) == 0)) {
            if (m_tot <= 32 or (H & 7) != 0) {
                const rl = abi.Hix2Qwen4RouterLogitsArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .gate_w_va = lw.moe.gate.va,
                    .out_logits_va = rk.scratch.r_out.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .num_experts = n_exp,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.router_logits, .{ (n_exp + 7) / 8, (m_tot + 3) / 4, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rl), null, q_pipe);
            } else {
                const rtr_seg = [_]abi.Hix2DenseGemmSeg{.{
                    .x_va = rk.scratch.blk_in.va,
                    .w_va = lw.moe.gate.va,
                    .out_va = rk.scratch.r_out.va,
                    .g_begin = 0,
                    .g_end = 0,
                    .n_rows = n_exp,
                    .ldx = H,
                    .ldo = n_exp,
                    .out_f32 = 1,
                }};
                _ = try submitDenseExSplitK(self, rk, m_tot, H, &rtr_seg, null, q_pipe);
            }
            try advanceSharedExpert(self, rk, &sh_states[r], lw.moe, m_tot, q_par);
            if (!lw.moe.w13.needs_pair_quant) {
                try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, lw.moe.w13, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, q_par);
                early_fwht_w13[r] = true;
            }
            const rs = abi.Hix2Qwen4RouterSelectArgs{
                .logits_va = rk.scratch.r_out.va,
                .out_ids_va = rk.scratch.rids.va,
                .out_weights_va = rk.scratch.rwts.va,
                .m_tokens = m_tot,
                .num_experts = n_exp,
                .top_k = top_k,
                .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                .pad = 0,
                .pad2 = 0,
            };
            if (m_tot > 4) {
                try self.device.submitKernelEx(rk.q, rk.k.router_select_batch, .{ (m_tot + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
            } else {
                try self.device.submitKernelEx(rk.q, rk.k.router_select, .{ m_tot, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
            }
            try advanceSharedExpert(self, rk, &sh_states[r], lw.moe, m_tot, q_par);
        } else {
            const ra = abi.Hix2Qwen4RouterTopk8Args{
                .x_va = rk.scratch.blk_in.va,
                .gate_w_va = lw.moe.gate.va,
                .out_ids_va = rk.scratch.rids.va,
                .out_weights_va = rk.scratch.rwts.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .num_experts = n_exp,
                .top_k = top_k,
                .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_pipe);
            try advanceSharedExpert(self, rk, &sh_states[r], lw.moe, m_tot, q_par);
            if (!lw.moe.w13.needs_pair_quant) {
                try submitV5FwhtQuant(self, rk, rk.scratch.blk_in.va, lw.moe.w13, rk.scratch.x_i8.va, rk.scratch.x_sc.va, m_tot, q_par);
                early_fwht_w13[r] = true;
            }
        }
    }

    var need_sub_batches = false;
    if (self.w.expert_pager) |*ep0| {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.waitSignal(rk.q, rk.drain_sig, 10_000_000_000);
        }
        try self.device.copyD2H(std.mem.sliceAsBytes(self.host_rids[0..pairs]), self.scratch_arena.buf, self.scratch.rids.offset);
        if (want_lookahead) {
            try self.device.copyD2H(std.mem.sliceAsBytes(self.host_pred_rids[0..top_k]), self.scratch_arena.buf, self.scratch.pred_rids.offset);
        }
        const uniq_n = types.dedupU32Into(self.host_rids[0..pairs], self.host_uniq_eids);
        if (uniq_n <= ep0.layerVramSlots(l)) {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                var ep_r = &(rk.w.expert_pager.?);
                try ep_r.prepareLayerExperts(l, self.host_uniq_eids[0..uniq_n], rk.q);
                if (want_lookahead) {
                    try ep_r.prefetchLayerExperts(l + 1, self.host_pred_rids[0..top_k]);
                }
            }
        } else {
            need_sub_batches = true;
        }
    }

    if (need_sub_batches) {
        const slot_budget = self.w.expert_pager.?.layerVramSlots(l);
        var seen_bits: [16]u64 = @splat(0);
        var t_start: usize = 0;
        while (t_start < m_tot) {
            @memset(&seen_bits, 0);
            var sub_uniq: usize = 0;
            var t_end: usize = t_start;
            while (t_end < m_tot) {
                const tok_rids = self.host_rids[t_end * top_k ..][0..top_k];
                if (!tryAddTokenExperts(tok_rids, slot_budget, &seen_bits, self.host_uniq_eids, &sub_uniq)) break;
                t_end += 1;
            }
            if (t_end == t_start) {
                // Should never happen because min_slots_per_layer >= top_k.
                return error.OutOfMemory;
            }

            const sub_m: u32 = @intCast(t_end - t_start);
            const sub_pairs: u32 = sub_m * top_k;
            const more_batches = (t_end < m_tot);
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const lw = &rk.w.layers[l];
                var ep_r = &(rk.w.expert_pager.?);
                try ep_r.prepareLayerExperts(l, self.host_uniq_eids[0..sub_uniq], rk.q);
                const blk_sub_va = rk.scratch.blk_in.va + @as(u64, t_start) * H * 2;
                const rids_sub_va = rk.scratch.rids.va + @as(u64, t_start) * top_k * 4;
                const rout_sub_va = rk.scratch.r_out.va + @as(u64, t_start) * top_k * H * 2;
                try submitRoutedMoe(self, rk, lw, blk_sub_va, rids_sub_va, rout_sub_va, sub_m, sub_pairs, null, false, false);
                if (more_batches) try self.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            if (more_batches) {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
            }
            t_start = t_end;
        }
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const lw = &rk.w.layers[l];
            while (sh_states[r] != .done) {
                try advanceSharedExpert(self, rk, &sh_states[r], lw.moe, m_tot, q_pipe);
            }
        }
    } else {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const lw = &rk.w.layers[l];
            const defer_w2_unrot = canDeferW2Unrot(w, false, rk, lw, H, top_k);
            try submitRoutedMoe(self, rk, lw, rk.scratch.blk_in.va, rk.scratch.rids.va, rk.scratch.r_out.va, m_tot, pairs, &sh_states[r], early_fwht_w13[r], defer_w2_unrot);
        }
    }

    if (w == 1) {
        const rk = self.rankAt(0);
        const lw = &rk.w.layers[l];
        const next_norm: u64 = if (!next_has_ple) next_attn_norm_va else 0;
        const mhcna = abi.Hix2Qwen4MoeHcCombineNormArgs{
            .x_va = rk.scratch.blk_in.va,
            .routed_outs_va = rk.scratch.r_out.va,
            .shared_out_va = rk.scratch.sh_out.va,
            .shared_gate_w_va = lw.moe.sh_gate_w.va,
            .router_wts_va = rk.scratch.rwts.va,
            .inj_logits_va = rk.scratch.hc_inj.va,
            .s_io_va = rk.scratch.s.va,
            .next_norm_w_va = next_norm,
            .s_hat_out_va = rk.scratch.s_hat.va,
            .m_tokens = m_tot,
            .hidden_size = H,
            .top_k = top_k,
            .hc_count = HC,
            .inv_hc = inv_hc,
            .eps = mc.rms_norm_eps,
        };
        const simd_cnt = self.device.simdCount(rk.dev_idx);
        const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
        const waves_per_cta: u32 = 8;
        const min_waves: u32 = 3;
        const tiles: u32 = 1;
        const use_prefill_combine = (m_tot > 32) and
            (H <= 4096 and (H & 7) == 0 and top_k <= 16 and HC <= 4) and
            (@as(u64, m_tot) * tiles * waves_per_cta >= @as(u64, cu_count) * min_waves);
        if (use_prefill_combine) {
            try self.device.submitKernelEx(rk.q, rk.k.moe_hc_combine_norm_prefill, .{ m_tot * tiles, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhcna), null, q_pipe);
        } else {
            try self.device.submitKernelEx(rk.q, rk.k.moe_hc_combine_norm, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhcna), null, q_pipe);
        }
        return .{ .s_hat = (next_norm != 0) };
    } else {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const lw = &rk.w.layers[l];
            if (rk.w.sh.moe_ep) {
                if (canDeferW2Unrot(w, need_sub_batches, rk, lw, H, top_k)) {
                    const mcu_ep = abi.Hix2Qwen4MoeUnrotCombineEpArgs{
                        .x_va = rk.scratch.blk_in.va,
                        .routed_outs_va = rk.scratch.r_out.va,
                        .shared_out_va = rk.scratch.sh_out.va,
                        .shared_gate_w_va = lw.moe.sh_gate_w.va,
                        .router_wts_va = rk.scratch.rwts.va,
                        .router_ids_va = rk.scratch.rids.va,
                        .w2_descs_va = lw.moe.w2.descs.va,
                        .out_va = rk.scratch.sub_out.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .top_k = top_k,
                        .expert_mod = n_exp,
                        .ep_world = rk.w.sh.moe_ep_world,
                        .ep_rank = rk.w.sh.moe_ep_rank,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.moe_unrot_combine_ep, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mcu_ep), null, q_pipe);
                } else {
                    const mca_ep = abi.Hix2Qwen4MoeCombineEpArgs{
                        .x_va = rk.scratch.blk_in.va,
                        .routed_outs_va = rk.scratch.r_out.va,
                        .shared_out_va = rk.scratch.sh_out.va,
                        .shared_gate_w_va = lw.moe.sh_gate_w.va,
                        .router_wts_va = rk.scratch.rwts.va,
                        .router_ids_va = rk.scratch.rids.va,
                        .out_va = rk.scratch.sub_out.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .top_k = top_k,
                        .expert_mod = n_exp,
                        .ep_world = rk.w.sh.moe_ep_world,
                        .ep_rank = rk.w.sh.moe_ep_rank,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.moe_combine_ep, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mca_ep), null, q_pipe);
                }
            } else {
                const mca = abi.Hix2Qwen4MoeCombineArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .routed_outs_va = rk.scratch.r_out.va,
                    .shared_out_va = rk.scratch.sh_out.va,
                    .shared_gate_w_va = lw.moe.sh_gate_w.va,
                    .router_wts_va = rk.scratch.rwts.va,
                    .out_va = rk.scratch.sub_out.va,
                    .m_tokens = m_tot,
                    .hidden_size = H,
                    .top_k = top_k,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.moe_combine, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mca), null, q_pipe);
            }
        }
        try markRank0Phase(self, .moe, emit_phase, graph_entry0);
        try self.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_tot) * @as(usize, H), self.tp_queues[0..w]);
        try markRank0Phase(self, .all_reduce, emit_phase, graph_entry0);
        const fuse_next_norm = (l + 1 < num_layers) and !next_has_ple and (next_attn_norm_va != 0);
        var next_prequant = fuse_next_norm;
        var next_skip_shat_f16 = fuse_next_norm;
        if (next_prequant) {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const next_hc = rk.w.layers[l + 1].attn_hc;
                if (!canUseFusedHcCombineNormQuantInj(rk, m_tot, next_hc, use_hc_sharded)) {
                    next_prequant = false;
                    next_skip_shat_f16 = false;
                    break;
                }
                if (!canUseHcUpShatI8(rk, m_tot, next_hc, use_hc_sharded, use_hc_shard_up)) {
                    next_skip_shat_f16 = false;
                }
            }
        }
        const next_precomp_inj = next_prequant and (self.rankAt(0).w.layers[l + 1].attn_hc.inj.va != 0);
        for (0..w) |r| {
            const rk = self.rankAt(r);
            if (next_prequant) {
                const next_hc = &rk.w.layers[l + 1].attn_hc;
                try submitHcCombineNormQuantInj(self, rk, next_hc, m_tot, next_skip_shat_f16, next_precomp_inj);
            } else if (fuse_next_norm) {
                try submitHcCombineNorm(self, rk, rk.w.layers[l + 1].attn_hc.norm.va, rk.scratch.s_hat.va, m_tot);
            } else {
                try submitHcCombine(self, rk, m_tot);
            }
        }
        return .{ .s_hat = fuse_next_norm, .s_hat_i8 = next_prequant, .inj = next_precomp_inj, .s_hat_skip_f16 = next_skip_shat_f16 };
    }
}

pub fn waitPleTimed(self: anytype, ple_async_active: *bool) !u64 {
    if (!ple_async_active.*) return 0;
    ple_async_active.* = false;
    self.ple_job_pending = false;
    const pw0: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
    try self.ple_worker.waitDone();
    return if (self.prof != null) (prof_mod.nowMonotonicNs() -| pw0) else 0;
}

fn finishProfBatchStep(
    p: *prof_mod.ProfSession,
    self: anytype,
    items: []const types.BatchSeqItem,
    t0_ns: u64,
    gpu_dt: u64,
    graph_replayed: bool,
    ple_ns: u64,
) void {
    var n_dec: usize = 0;
    var n_pf: usize = 0;
    var pf_toks: usize = 0;
    for (items) |it| {
        if (it.tokens.len == 1 and it.do_sample) {
            n_dec += 1;
        } else {
            n_pf += 1;
            pf_toks += it.tokens.len;
        }
    }
    _ = self;
    p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, gpu_dt, n_dec, n_pf, pf_toks, false, graph_replayed, false, ple_ns);
}

fn replayGraphRank(
    self: anytype,
    r: usize,
    q: hal.QueueHandle,
    graph: *const hal.AqlGraph,
    sig: ?*hal.Signal,
) hal.Error!void {
    if (r == 0) {
        if (self.prof) |p| {
            p.beginKernelTraceStep();
            var patch_buf: [prof_mod.MAX_PHASE_SIGNALS]hal.PhaseSignalPatch = undefined;
            const patches = p.buildGraphPhasePatches(graph.phase_marks.items, &patch_buf);
            if (patches.len > 0) {
                return self.device.replayGraphPhases(q, graph, sig, patches);
            }
        }
    }
    return self.device.replayGraph(q, graph, sig);
}

fn submitFinalLmHeadAndSample(
    self: anytype,
    items: []const types.BatchSeqItem,
    n_sample: u32,
    w: usize,
    any_stochastic: bool,
    active_capture: *bool,
    tp_capturing: *[abi.HIX2_TP_MAX_WORLD]bool,
    tp_entries: *[abi.HIX2_TP_MAX_WORLD]*types.Qwen4GraphEntry,
    pos_arr: *const [types.GRAPH_MAX_BATCH]u32,
    rand_arr: *const [types.GRAPH_MAX_BATCH]f32,
    ple_async_active: bool,
    ple_buf_used: u8,
    ple_e_stride: usize,
) !void {
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const HCH: u32 = HC * H;
    const vocab_size: u32 = mc.vocab_size;

    var f_s_hat_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_down_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_inj_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_up_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var f_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        f_s_hat_vas[r] = rk.scratch.s_hat.va;
        f_down_vas[r] = rk.w.final_hc_down.va;
        f_up_vas[r] = rk.w.final_hc_up.va;
        f_out_vas[r] = rk.scratch.final_h.va;

        for (0..n_sample) |s_idx| {
            const bi = self.batch_sample_idx[s_idx];
            const last_tok: u64 = @as(u64, self.batch_tok_offs[bi]) + @as(u64, items[bi].tokens.len - 1);
            const last_s_va: u64 = rk.scratch.s.va + last_tok * @as(u64, HCH) * 2;
            const out_hat_va: u64 = rk.scratch.s_hat.va + @as(u64, s_idx) * @as(u64, HCH) * 2;
            const f_na = abi.Hix2Qwen4HcNormArgs{
                .x_va = last_s_va,
                .weight_va = rk.w.final_hc_norm.va,
                .out_va = out_hat_va,
                .m_tokens = 1,
                .hidden_size = H,
                .hc_count = HC,
                .eps = mc.rms_norm_eps,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ 1, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null, if (s_idx == 0) q_pipe else q_par);
        }
    }
    try submitHcDownUpAllRanks(self, w, n_sample, f_s_hat_vas[0..w], f_down_vas[0..w], f_inj_vas[0..w], f_up_vas[0..w], f_out_vas[0..w]);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const v_loc: u32 = rk.w.sh.vocab_local;
        try submitV5Dense(self, rk, rk.scratch.final_h.va, rk.w.lm_head, rk.scratch.logits.va, n_sample, v_loc, true);
    }

    if (w == 1) {
        const rk = self.rankAt(0);
        const use_two_stage = (vocab_size >= 4096);
        const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (vocab_size + 1023) / 1024) else 0;
        var any_two_stage = false;
        const out_tok_base_va = self.stepOutTokVa(0, rk);

        for (0..n_sample) |s_idx| {
            const bi = self.batch_sample_idx[s_idx];
            const it = items[bi];
            const logits_va_i: u64 = rk.scratch.logits.va + @as(u64, s_idx) * @as(u64, vocab_size) * 4;
            const out_tok_va_i: u64 = out_tok_base_va + @as(u64, s_idx) * 4;
            const s1_opts = if (s_idx == 0) q_pipe else q_par;

            if (it.sampling.temperature > 0.0) {
                const sm_args = abi.Hix2SampleLogitsArgs{
                    .logits_va = logits_va_i,
                    .out_tok_va = out_tok_va_i,
                    .vocab_size = vocab_size,
                    .top_k = it.sampling.top_k,
                    .softcap = mc.final_logit_softcapping,
                    .temperature = it.sampling.temperature,
                    .top_p = it.sampling.top_p,
                    .rand_u01 = util.sampling.randU01FromSeed(it.sampling.seed, it.sl.generated_count),
                };
                try self.device.submitKernelEx(rk.q, rk.k.sample_logits, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sm_args), null, s1_opts);
                if (active_capture.*) try tp_entries[0].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2SampleLogitsArgs, "rand_u01"), .rand_f32);
            } else if (use_two_stage) {
                any_two_stage = true;
                const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                    .logits_va = logits_va_i,
                    .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                    .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, s1_opts);
            } else {
                const am_args = abi.Hix2SoftcapArgmaxArgs{
                    .logits_va = logits_va_i,
                    .out_tok_va = out_tok_va_i,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), null, s1_opts);
            }
        }
        if (any_two_stage) {
            var first_s2 = true;
            for (0..n_sample) |s_idx| {
                const bi = self.batch_sample_idx[s_idx];
                if (items[bi].sampling.temperature > 0.0) continue;
                const out_tok_va_i: u64 = out_tok_base_va + @as(u64, s_idx) * 4;
                const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                    .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                    .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                    .out_tok_va = out_tok_va_i,
                    .out_val_va = 0,
                    .num_parts = n_parts,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (first_s2) q_pipe else q_par);
                first_s2 = false;
            }
        }
        if (active_capture.*) {
            try self.device.endGraphCapture(rk.q);
            tp_capturing[0] = false;
            active_capture.* = false;
            const ple_base: u64 = if (ple_async_active) self.ple_worker.ple_stage_vas[0][ple_buf_used] else 0;
            tp_entries[0].graph.applyPatchesEx(pos_arr[0..items.len], rand_arr[0..items.len], ple_base, ple_e_stride);
            try replayGraphRank(self, 0, rk.q, &tp_entries[0].graph, rk.sig);
            self.graph_captures += 1;
        } else {
            try self.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
    } else if (!any_stochastic) {
        var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);

        for (0..w) |r| {
            const rk = self.rankAt(r);
            const v_loc: u32 = rk.w.sh.vocab_local;
            val_vas[r] = rk.scratch.argmax_tp_val.va;
            idx_vas[r] = rk.scratch.argmax_tp_idx.va;
            out_tok_vas[r] = self.stepOutTokVa(r, rk);
            vocab_offs[r] = rk.w.sh.vocab_start;
            if (v_loc >= 4096) {
                const n_parts_tp: u32 = @min(@as(u32, 64), (v_loc + 1023) / 1024);
                for (0..n_sample) |s_idx| {
                    const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = rk.scratch.logits.va + @as(u64, s_idx) * @as(u64, v_loc) * 4,
                        .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                        .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                        .vocab_size = v_loc,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts_tp, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, if (s_idx == 0) q_pipe else q_par);
                }
                for (0..n_sample) |s_idx| {
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = rk.scratch.argmax_part_val.va + @as(u64, s_idx) * 64 * 4,
                        .part_idx_va = rk.scratch.argmax_part_idx.va + @as(u64, s_idx) * 64 * 4,
                        .out_tok_va = rk.scratch.argmax_tp_idx.va + @as(u64, s_idx) * 4,
                        .out_val_va = rk.scratch.argmax_tp_val.va + @as(u64, s_idx) * 4,
                        .num_parts = n_parts_tp,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (s_idx == 0) q_pipe else q_par);
                }
            } else {
                for (0..n_sample) |s_idx| {
                    const sav = abi.Hix2SoftcapArgmaxValArgs{
                        .logits_va = rk.scratch.logits.va + @as(u64, s_idx) * @as(u64, v_loc) * 4,
                        .out_val_va = rk.scratch.argmax_tp_val.va + @as(u64, s_idx) * 4,
                        .out_idx_va = rk.scratch.argmax_tp_idx.va + @as(u64, s_idx) * 4,
                        .vocab_size = v_loc,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_val, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null, if (s_idx == 0) q_pipe else q_par);
                }
            }
        }
        if (active_capture.*) {
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], n_sample, self.tp_queues[0..w], null);
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.endGraphCapture(rk.q);
                tp_capturing[r] = false;
                const ple_base: u64 = if (ple_async_active) self.ple_worker.ple_stage_vas[r][ple_buf_used] else 0;
                tp_entries[r].graph.applyPatchesEx(pos_arr[0..items.len], rand_arr[0..items.len], ple_base, ple_e_stride);
                try replayGraphRank(self, r, rk.q, &tp_entries[r].graph, rk.sig);
            }
            active_capture.* = false;
            self.graph_captures += 1;
        } else {
            var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
            for (0..w) |r| tp_sigs_val[r] = self.rankAt(r).sig.*;
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], n_sample, self.tp_queues[0..w], tp_sigs_val[0..w]);
        }
    } else if (active_capture.*) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.endGraphCapture(rk.q);
            tp_capturing[r] = false;
            const ple_base: u64 = if (ple_async_active) self.ple_worker.ple_stage_vas[r][ple_buf_used] else 0;
            tp_entries[r].graph.applyPatchesEx(pos_arr[0..items.len], rand_arr[0..items.len], ple_base, ple_e_stride);
            try replayGraphRank(self, r, rk.q, &tp_entries[r].graph, null);
        }
        active_capture.* = false;
        self.graph_captures += 1;
    }
}

pub fn waitAndReadBatchTokens(
    self: anytype,
    items: []const types.BatchSeqItem,
    out_tokens: []u32,
    n_sample: u32,
    w: usize,
    any_stochastic: bool,
    ple_async_active: *bool,
) !void {
    const mc = &self.w.mc;
    const vocab_size: u32 = mc.vocab_size;
    if (w == 1) {
        const rk = self.rankAt(0);
        try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        self.chunk_inflight = .{ false, false };
        if (rk.w.expert_pager) |*ep| ep.unpinAllLayers();
        if (ple_async_active.*) {
            ple_async_active.* = false;
            self.ple_job_pending = false;
            try self.ple_worker.waitDone();
        }
        if (n_sample == 0) return;

        if (self.step_io_bufs[0]) |io_buf| {
            if (io_buf.host_ptr) |hp| {
                asm volatile ("lfence" ::: .{ .memory = true });
                const out_ptr: [*]const u32 = @ptrCast(@alignCast(hp + self.step_io_out_off));
                for (0..n_sample) |s_idx| {
                    out_tokens[self.batch_sample_idx[s_idx]] = out_ptr[s_idx];
                }
                return;
            }
        }
        try self.device.copyD2H(
            std.mem.sliceAsBytes(self.host_batch_out_toks[0..n_sample]),
            rk.scratch_arena.buf,
            rk.scratch.out_tok.offset,
        );
        for (0..n_sample) |s_idx| {
            out_tokens[self.batch_sample_idx[s_idx]] = self.host_batch_out_toks[s_idx];
        }
    } else if (!any_stochastic) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.waitSignal(rk.q, rk.sig, 65_000_000_000);
            if (rk.w.expert_pager) |*ep| ep.unpinAllLayers();
        }
        self.chunk_inflight = .{ false, false };
        try self.tp_group.?.checkAbort();
        if (ple_async_active.*) {
            ple_async_active.* = false;
            self.ple_job_pending = false;
            try self.ple_worker.waitDone();
        }
        if (n_sample == 0) return;

        if (self.step_io_bufs[0]) |io_buf| {
            if (io_buf.host_ptr) |hp| {
                asm volatile ("lfence" ::: .{ .memory = true });
                const out_ptr: [*]const u32 = @ptrCast(@alignCast(hp + self.step_io_out_off));
                for (0..n_sample) |s_idx| {
                    out_tokens[self.batch_sample_idx[s_idx]] = out_ptr[s_idx];
                }
                return;
            }
        }
        try self.device.copyD2H(
            std.mem.sliceAsBytes(self.host_batch_out_toks[0..n_sample]),
            self.scratch_arena.buf,
            self.scratch.out_tok.offset,
        );
        for (0..n_sample) |s_idx| {
            out_tokens[self.batch_sample_idx[s_idx]] = self.host_batch_out_toks[s_idx];
        }
    } else {
        // Stage all rank logit shards asynchronously into `host_pinned` BEFORE waiting,
        // avoiding blocking CPU PCIe BAR reads after waitSignal.
        var all_staged = true;
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const v_loc: usize = rk.w.sh.vocab_local;
            const stage_bytes = @as(usize, n_sample) * v_loc * 4;
            if (rk.tp_logits_stage) |stage| {
                if (stage.host_ptr != null and stage_bytes <= stage.size) {
                    try self.device.submitCopyAsync(rk.q, stage.va, rk.scratch.logits.va, stage_bytes, rk.sig);
                    continue;
                }
            }
            all_staged = false;
            try self.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.waitSignal(rk.q, rk.sig, 65_000_000_000);
            if (rk.w.expert_pager) |*ep| ep.unpinAllLayers();
        }
        self.chunk_inflight = .{ false, false };
        if (ple_async_active.*) {
            ple_async_active.* = false;
            self.ple_job_pending = false;
            try self.ple_worker.waitDone();
        }
        if (all_staged) {
            asm volatile ("lfence" ::: .{ .memory = true });
        }
        for (0..n_sample) |s_idx| {
            const bi = self.batch_sample_idx[s_idx];
            const it = items[bi];
            if (all_staged) {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const v_start: usize = rk.w.sh.vocab_start;
                    const v_loc: usize = rk.w.sh.vocab_local;
                    const src_ptr: [*]const f32 = @ptrCast(@alignCast(rk.tp_logits_stage.?.host_ptr.? + s_idx * v_loc * 4));
                    @memcpy(self.host_tp_logits[v_start .. v_start + v_loc], src_ptr[0..v_loc]);
                }
            } else {
                try self.copyOutFullLogits(self.host_tp_logits, s_idx);
            }
            const sp_u = util.sampling.SamplingParams{
                .max_tokens = it.sampling.max_tokens,
                .temperature = it.sampling.temperature,
                .top_p = it.sampling.top_p,
                .top_k = it.sampling.top_k,
                .seed = it.sampling.seed,
            };
            const rand_u: f64 = util.sampling.randU01FromSeed(it.sampling.seed, it.sl.generated_count);
            out_tokens[bi] = util.sampling.sampleFromLogits(self.host_tp_logits[0..vocab_size], sp_u, mc.final_logit_softcapping, rand_u);
        }
    }
}

pub fn forwardMegakernelStep(self: anytype, it: types.BatchSeqItem, out_tok: *u32) !void {
    const prof_opt = self.prof;
    errdefer if (prof_opt) |p| p.endKernelTraceStep(0, false);
    const t0_ns: u64 = if (prof_opt != null) prof_mod.nowMonotonicNs() else 0;
    const mc = &self.w.mc;
    const w: usize = @intCast(self.tp_world);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        if (rk.kv_pager.*) |*kp| {
            try kp.ensureRangeAllLayers(it.sl.slot_idx, it.pos_start, 1);
            try kp.syncTablesToDevice(self.device, rk.state_arena);
        }
    }

    const ng_eos: u32 = mc.eos_token_id orelse qwen4_cfg.Qwen4Defaults.eos_token_id;
    const ple_dim: usize = mc.ple_embed_dim;
    const ple_e_stride: usize = types.pleEStrideBytes(1, ple_dim);
    var ple_buf_idx: u32 = 0;
    var ple_async_active = false;
    defer if (ple_async_active) {
        self.ple_worker.waitDone() catch {};
    };

    if (self.w.num_ple_layers > 0) {
        if (self.ple_worker.use_async) {
            const buf_idx = self.ple_buf_idx;
            self.ple_buf_idx ^= 1;
            ple_buf_idx = buf_idx;
            self.batch_ple_slices[0] = .{
                .history_ptr = it.sl.history.items.ptr,
                .history_len = it.sl.history.items.len,
                .pos_start = it.pos_start,
                .tok_off = 0,
                .len = 1,
            };
            try self.ple_worker.startJob(buf_idx, 1, ple_e_stride, ng_eos, self.batch_ple_slices[0..1]);
            ple_async_active = true;
        } else {
            const rid_stride: usize = @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
            var n_disk: usize = 0;
            for (self.w.layers) |*lw| {
                const pw = if (lw.ple) |*p| p else continue;
                const n_ng_heads: usize = pw.ngram_offsets.len;
                const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0..n_ng_heads];
                const e_slice = self.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0..ple_dim];
                try ngram.computeNgramRowIdsFromHistory(
                    it.sl.history.items,
                    it.pos_start,
                    1,
                    ng_eos,
                    mc.ngram_size,
                    mc.heads_per_ngram,
                    pw.layer_multipliers,
                    pw.ngram_vocab_sizes,
                    pw.ngram_offsets,
                    rids_slice,
                );
                switch (pw.ngram_backing) {
                    .ram => |rb| try ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice),
                    .disk => |descs| {
                        self.disk_ple_jobs[n_disk] = .{ .row_ids = rids_slice, .shards = descs, .spec = pw.ngram_spec, .out_f16 = e_slice };
                        n_disk += 1;
                    },
                }
            }
            if (n_disk > 0) try self.disk_ple_reader.?.gatherManyToF16(self.disk_ple_jobs[0..n_disk]);
            const up_bytes = (self.w.num_ple_layers - 1) * ple_e_stride + ple_dim * 2;
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try rk.scratch_arena.copyIn(self.device, rk.scratch.ple_e, std.mem.sliceAsBytes(self.host_ngram_f16)[0..up_bytes]);
            }
        }
    }

    self.stopVerifyMegaWorker();
    try self.ensureRingCleanBeforeMegakernel();
    if (self.mtp) |*mt| {
        try mt.syncSlotBankToLive(self, it.sl.slot_idx);
    }
    if (self.dflash2) |*df| {
        try df.syncSlotBankToLive(self, it.sl.slot_idx);
    }
    for (0..w) |r| {
        const mw = self.megaWorkerAt(r);
        if (!mw.worker_active) {
            try mw.startWorker();
        }
    }
    const seq_len_total: u32 = it.pos_start + 1;
    const use_sparse: bool = (seq_len_total > mc.indexer_budget);
    const sp = it.sampling;
    const do_gpu_sample = (sp.temperature > 0.0 and sp.top_k != 1);
    const rand_u01: f32 = if (do_gpu_sample) @floatCast(util.sampling.randU01FromSeed(sp.seed, it.sl.generated_count)) else 0.0;
    var step_seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    for (0..w) |r| {
        step_seqs[r] = try self.megaWorkerAt(r).submitStep(
            it.tokens[0],
            it.pos_start,
            ple_buf_idx,
            @intCast(it.sl.slot_idx),
            use_sparse,
            mc.final_logit_softcapping,
            it.sl.rope_delta,
            @backingInt(self.cfg.kv_mode),
            if (do_gpu_sample) sp.temperature else 0.0,
            sp.top_p,
            sp.top_k,
            rand_u01,
        );
    }
    var res: @import("megakernel.zig").StepOut = undefined;
    for (0..w) |r| {
        const r_out = try self.megaWorkerAt(r).waitStep(step_seqs[r]);
        if (r == 0) res = r_out;
    }
    const ple_wait_ns = try waitPleTimed(self, &ple_async_active);
    out_tok.* = res.token_id;
    self.total_megakernel_steps += 1;
    prof_mod.usdtProbe2("hix2", "step_mega", it.pos_start, res.cycles);
    if (prof_opt) |p| {
        p.recordStep(prof_mod.nowMonotonicNs() -| t0_ns, res.cycles, 1, 0, true, false, ple_wait_ns);
    }
}

pub const VerifyBatchOpts = struct {
    final_h_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    logits_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    preds_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    argmax_part_val_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    argmax_part_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    tp_val_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    tp_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64,
    need_full_logits: bool = false,
    base_bank: u8 = 0,
    num_banks: u8 = 0,
    snap_pool_vas: [abi.HIX2_TP_MAX_WORLD][7]u64 = @splat(@splat(0)),
};

pub fn forwardBatch(
    self: anytype,
    items: []const types.BatchSeqItem,
    out_tokens: []u32,
) !void {
    return forwardBatchImpl(self, items, out_tokens, null);
}

pub fn forwardBatchVerify(
    self: anytype,
    items: []const types.BatchSeqItem,
    verify: VerifyBatchOpts,
) !void {
    return forwardBatchImpl(self, items, &.{}, verify);
}

fn submitVerifyHeadAndFinish(
    self: anytype,
    m_tot: u32,
    n_items: usize,
    w: usize,
    s_hat_ready: bool,
    verify: VerifyBatchOpts,
    active_capture: *bool,
    tp_capturing: *[abi.HIX2_TP_MAX_WORLD]bool,
    tp_entries: *[abi.HIX2_TP_MAX_WORLD]*types.Qwen4GraphEntry,
    pos_arr: *const [types.GRAPH_MAX_BATCH]u32,
    tok_len_arr: *const [types.GRAPH_MAX_BATCH]u32,
    rand_arr: *const [types.GRAPH_MAX_BATCH]f32,
    ple_async_active: *bool,
    ple_buf_used: u8,
    ple_e_stride: usize,
) !void {
    const mc = &self.w.mc;
    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const vocab_size: u32 = mc.vocab_size;

    var v_s_hat_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var v_down_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var v_inj_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var v_up_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        v_s_hat_vas[r] = rk.scratch.s_hat.va;
        v_down_vas[r] = rk.w.final_hc_down.va;
        v_up_vas[r] = rk.w.final_hc_up.va;
        if (!s_hat_ready) {
            const f_na = abi.Hix2Qwen4HcNormArgs{
                .x_va = rk.scratch.s.va,
                .weight_va = rk.w.final_hc_norm.va,
                .out_va = rk.scratch.s_hat.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .hc_count = HC,
                .eps = mc.rms_norm_eps,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_na), null, q_pipe);
        }
    }
    try submitHcDownUpAllRanks(self, w, m_tot, v_s_hat_vas[0..w], v_down_vas[0..w], v_inj_vas[0..w], v_up_vas[0..w], verify.final_h_vas[0..w]);
    for (0..w) |r| {
        const rk = self.rankAt(r);
        const v_loc: u32 = rk.w.sh.vocab_local;
        try submitV5Dense(self, rk, verify.final_h_vas[r], rk.w.lm_head, verify.logits_vas[r], m_tot, v_loc, true);
    }

    if (verify.need_full_logits) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
    } else if (w == 1) {
        const rk = self.rankAt(0);
        const use_two_stage = (vocab_size >= 4096);
        const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (vocab_size + 1023) / 1024) else 0;
        for (0..m_tot) |row| {
            const lg_va = verify.logits_vas[0] + @as(u64, row) * @as(u64, vocab_size) * 4;
            const opts = if (row == 0) q_pipe else q_par;
            if (use_two_stage) {
                const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                    .logits_va = lg_va,
                    .part_val_va = verify.argmax_part_val_vas[0] + @as(u64, row) * 64 * 4,
                    .part_idx_va = verify.argmax_part_idx_vas[0] + @as(u64, row) * 64 * 4,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, opts);
            } else {
                const am_args = abi.Hix2SoftcapArgmaxArgs{
                    .logits_va = lg_va,
                    .out_tok_va = verify.preds_vas[0] + @as(u64, row) * 4,
                    .vocab_size = vocab_size,
                    .softcap = mc.final_logit_softcapping,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), null, opts);
            }
        }
        if (use_two_stage) {
            for (0..m_tot) |row| {
                const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                    .part_val_va = verify.argmax_part_val_vas[0] + @as(u64, row) * 64 * 4,
                    .part_idx_va = verify.argmax_part_idx_vas[0] + @as(u64, row) * 64 * 4,
                    .out_tok_va = verify.preds_vas[0] + @as(u64, row) * 4,
                    .out_val_va = 0,
                    .num_parts = n_parts,
                    .pad = 0,
                };
                try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (row == 0) q_pipe else q_par);
            }
        }
        if (active_capture.*) {
            try self.device.endGraphCapture(rk.q);
            tp_capturing[0] = false;
            active_capture.* = false;
            const ple_base: u64 = if (ple_async_active.*) self.ple_worker.ple_stage_vas[0][ple_buf_used] else 0;
            tp_entries[0].graph.applyPatchesExWithLenAndBank(pos_arr[0..n_items], tok_len_arr[0..n_items], rand_arr[0..n_items], ple_base, ple_e_stride, verify.base_bank);
            try replayGraphRank(self, 0, rk.q, &tp_entries[0].graph, rk.sig);
            self.graph_captures += 1;
        } else {
            try self.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
    } else {
        var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
        var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
        for (0..w) |r| {
            const rk = self.rankAt(r);
            const v_loc: u32 = rk.w.sh.vocab_local;
            val_vas[r] = verify.tp_val_vas[r];
            idx_vas[r] = verify.tp_idx_vas[r];
            out_tok_vas[r] = verify.preds_vas[r];
            vocab_offs[r] = rk.w.sh.vocab_start;
            tp_sigs_val[r] = rk.sig.*;
            if (v_loc >= 4096) {
                const n_parts_tp: u32 = @min(@as(u32, 64), (v_loc + 1023) / 1024);
                for (0..m_tot) |row| {
                    const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = verify.logits_vas[r] + @as(u64, row) * @as(u64, v_loc) * 4,
                        .part_val_va = verify.argmax_part_val_vas[r] + @as(u64, row) * 64 * 4,
                        .part_idx_va = verify.argmax_part_idx_vas[r] + @as(u64, row) * 64 * 4,
                        .vocab_size = v_loc,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts_tp, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, if (row == 0) q_pipe else q_par);
                }
                for (0..m_tot) |row| {
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = verify.argmax_part_val_vas[r] + @as(u64, row) * 64 * 4,
                        .part_idx_va = verify.argmax_part_idx_vas[r] + @as(u64, row) * 64 * 4,
                        .out_tok_va = verify.tp_idx_vas[r] + @as(u64, row) * 4,
                        .out_val_va = verify.tp_val_vas[r] + @as(u64, row) * 4,
                        .num_parts = n_parts_tp,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (row == 0) q_pipe else q_par);
                }
            } else {
                for (0..m_tot) |row| {
                    const sav = abi.Hix2SoftcapArgmaxValArgs{
                        .logits_va = verify.logits_vas[r] + @as(u64, row) * @as(u64, v_loc) * 4,
                        .out_val_va = verify.tp_val_vas[r] + @as(u64, row) * 4,
                        .out_idx_va = verify.tp_idx_vas[r] + @as(u64, row) * 4,
                        .vocab_size = v_loc,
                        .softcap = mc.final_logit_softcapping,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.softcap_argmax_val, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null, if (row == 0) q_pipe else q_par);
                }
            }
        }
        if (active_capture.*) {
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], m_tot, self.tp_queues[0..w], null);
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.endGraphCapture(rk.q);
                tp_capturing[r] = false;
                const ple_base: u64 = if (ple_async_active.*) self.ple_worker.ple_stage_vas[r][ple_buf_used] else 0;
                tp_entries[r].graph.applyPatchesExWithLenAndBank(pos_arr[0..n_items], tok_len_arr[0..n_items], rand_arr[0..n_items], ple_base, ple_e_stride, verify.base_bank);
                try replayGraphRank(self, r, rk.q, &tp_entries[r].graph, rk.sig);
            }
            active_capture.* = false;
            self.graph_captures += 1;
        } else {
            try self.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], m_tot, self.tp_queues[0..w], tp_sigs_val[0..w]);
        }
    }
}

fn forwardBatchImpl(
    self: anytype,
    items: []const types.BatchSeqItem,
    out_tokens: []u32,
    verify_opt: ?VerifyBatchOpts,
) !void {
    if (items.len == 0 or items.len > self.cfg.max_active_seqs or (verify_opt == null and out_tokens.len < items.len)) {
        return error.InvalidBatchSize;
    }
    if (verify_opt == null) {
        @memset(out_tokens[0..items.len], 0);
    }

    if (verify_opt == null and
        !self.mtp_capture_sync and
        !self.dflash2_capture_active and
        self.supportsDecodeMegakernel() and
        items.len == 1 and
        items[0].tokens.len == 1 and
        items[0].do_sample)
    {
        try self.drainInflightPrefill();
        try forwardMegakernelStep(self, items[0], &out_tokens[0]);
        return;
    }
    self.stopMegaWorker();
    if (verify_opt == null) {
        self.stopVerifyMegaWorker();
        if (self.mtp) |*mt| {
            try mt.syncAllDirtyBankToLive(self);
        }
        if (self.dflash2) |*df| {
            try df.syncAllDirtyBankToLive(self);
        }
    }

    const prof_opt = self.prof;
    errdefer if (prof_opt) |p| p.endKernelTraceStep(0, false);
    const t0_ns: u64 = if (prof_opt != null) prof_mod.nowMonotonicNs() else 0;
    const w: usize = @intCast(self.tp_world);
    const mc = &self.w.mc;
    var m_tot: u32 = 0;
    var n_sample: u32 = 0;
    var any_stochastic = false;
    var pos_step_arr: [256]u32 = undefined;
    var len_step_arr: [256]u32 = undefined;
    var slot_step_arr: [256]usize = undefined;
    var end_step_arr: [256]usize = undefined;
    std.debug.assert(items.len <= pos_step_arr.len);
    for (items, 0..) |it, bi| {
        const len_i: u32 = @intCast(it.tokens.len);
        if (len_i == 0 or m_tot + len_i > self.cfg.max_chunk) return error.InvalidChunkSize;
        self.batch_tok_offs[bi] = m_tot;
        @memcpy(self.host_batch_toks[m_tot .. m_tot + len_i], it.tokens);
        m_tot += len_i;
        pos_step_arr[bi] = it.pos_start;
        len_step_arr[bi] = len_i;
        slot_step_arr[bi] = it.sl.slot_idx;
        end_step_arr[bi] = it.pos_start + len_i;
        if (verify_opt == null and it.do_sample) {
            self.batch_sample_idx[n_sample] = @intCast(bi);
            n_sample += 1;
            if (it.sampling.temperature > 0.0) any_stochastic = true;
        }
    }

    const qsa_stage_active: bool = blk_stg: {
        const rk0_st = self.rankAt(0);
        const qs0 = if (rk0_st.qsa_kvstream.*) |*q| q else break :blk_stg false;
        break :blk_stg computeQsaStageMode(qs0, pos_step_arr[0..items.len], len_step_arr[0..items.len]);
    };

    const can_use_graph = self.cfg.enable_graphs and self.w.expert_pager == null and self.qsa_ws == null and !qsa_stage_active and
        ((verify_opt == null and items.len > 0 and items.len <= types.GRAPH_MAX_BATCH and n_sample == items.len and
        blk: {
            for (items) |it| {
                if (it.tokens.len != 1 or it.sl.slot_idx >= 256 or it.sl.rope_delta != 0 or it.sl.mrope_pos.len > 0) break :blk false;
            }
            break :blk true;
        }) or
        (verify_opt == null and n_sample == 0 and (self.dflash2_capture_active or self.mtp_capture_sync) and !any_stochastic and items.len > 0 and items.len <= types.GRAPH_MAX_BATCH and
        blk: {
            for (items) |it| {
                if (it.tokens.len < 1 or it.tokens.len > 8 or it.sl.slot_idx >= 256 or it.sl.rope_delta != 0 or it.sl.mrope_pos.len > 0) break :blk false;
            }
            break :blk true;
        }) or
        (verify_opt != null and !verify_opt.?.need_full_logits and items.len > 0 and items.len <= types.GRAPH_MAX_BATCH and
        (items.len == 1 or verify_opt.?.num_banks == 0) and
        blk: {
            for (items) |it| {
                if (it.tokens.len < 2 or it.tokens.len > 8 or it.sl.slot_idx >= 256 or it.sl.rope_delta != 0 or it.sl.mrope_pos.len > 0) break :blk false;
            }
            break :blk true;
        }));
    const io_slot: u8 = if (can_use_graph) 0 else self.step_io_slot;
    if (!can_use_graph) self.step_io_slot ^= 1;
    if (self.chunk_inflight[io_slot]) {
        try self.drainChunkSlot(io_slot);
    }

    const H: u32 = mc.hidden_size;
    const HC: u32 = mc.hc_count;
    const eff_budget: u32 = self.effectiveIndexerBudget();
    const vocab_size: u32 = mc.vocab_size;
    const ng_eos: u32 = self.w.mc.eos_token_id orelse qwen4_cfg.Qwen4Defaults.eos_token_id;

    var used_pinned_tok = true;
    var rank_stage_counts: [abi.HIX2_TP_MAX_WORLD]?qsa_kvstream_mod.QsaKvStream.StageCounts = @splat(null);
    var need_stream_drain = qsa_stage_active;
    if (!qsa_stage_active) {
        for (0..w) |r| {
            if (self.rankAt(r).qsa_kvstream.*) |*qs| {
                if (qs.ring_dirty) {
                    need_stream_drain = true;
                    break;
                }
            }
        }
    }
    if (need_stream_drain) {
        try self.drainInflightPrefill();
    }
    for (0..w) |r| {
        const rk = self.rankAt(r);
        if (rk.kv_pager.*) |*kp| {
            for (items) |it| {
                try kp.ensureRangeAllLayers(it.sl.slot_idx, it.pos_start, it.tokens.len);
            }
            try kp.syncTablesToDevice(self.device, rk.state_arena);
        }
        if (rk.qsa_kvstream.*) |*qs| {
            if (qsa_stage_active) {
                const kp_s = &(rk.kv_pager.*.?);
                const sc = (if (items.len == 1)
                    try qs.tryBuildAndUploadInRingPrefill(kp_s, slot_step_arr[0], pos_step_arr[0], end_step_arr[0])
                else
                    null) orelse try qs.buildAndUploadCompactedStage(kp_s, slot_step_arr[0..items.len], pos_step_arr[0..items.len], end_step_arr[0..items.len]);
                qs.ring_dirty = true;
                rank_stage_counts[r] = sc;
            } else if (qs.ring_dirty) {
                const kp_s = &(rk.kv_pager.*.?);
                if (!try qs.seedRingMapsFromInRingPrefill(self.device, kp_s)) {
                    try qs.submitResetRingAllLayers(self.device, rk.q, rk.k.qsa_kv_reset_ring, q_pipe);
                }
            }
        }
        if (self.step_io_bufs[r]) |io_buf| {
            if (io_buf.host_ptr) |hp| {
                const dst: [*]u32 = @ptrCast(@alignCast(hp + @as(usize, io_slot) * self.step_io_tok_stride));
                @memcpy(dst[0..m_tot], self.host_batch_toks[0..m_tot]);
                continue;
            }
        }
        used_pinned_tok = false;
        try rk.scratch_arena.copyIn(self.device, rk.scratch.tok_ids, std.mem.sliceAsBytes(self.host_batch_toks[0..m_tot]));
    }
    if (qsa_stage_active) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                if (rank_stage_counts[r]) |sc| {
                    if (sc.n_copy > 0) {
                        try qs.submitLayerStageCopy(self.device, rk.k.qsa_kv_stage_copy, 0, sc.n_copy, &.{}, &qs.stage_done_sigs[0]);
                    }
                }
            }
        }
    }
    if (used_pinned_tok) {
        asm volatile ("sfence" ::: .{ .memory = true });
    }

    const ple_dim: usize = mc.ple_embed_dim;
    const ple_e_stride: usize = types.pleEStrideBytes(m_tot, ple_dim);
    var ple_buf_used: u8 = io_slot;
    var ple_async_active = false;
    defer if (ple_async_active) {
        self.ple_worker.waitDone() catch {};
        self.ple_job_pending = false;
    };
    const ple_mode: u8 = if (self.w.num_ple_layers == 0)
        0
    else if (self.ple_worker.use_async)
        1
    else
        3;

    if (self.w.num_ple_layers > 0) {
        if (self.ple_worker.use_async) {
            if (self.ple_job_pending) {
                self.ple_job_pending = false;
                try self.ple_worker.waitDone();
            }
            ple_buf_used = io_slot;
            self.ple_buf_idx = io_slot ^ 1;
            for (items, 0..) |it, bi| {
                self.batch_ple_slices[bi] = .{
                    .history_ptr = it.sl.history.items.ptr,
                    .history_len = it.sl.history.items.len,
                    .pos_start = it.pos_start,
                    .tok_off = self.batch_tok_offs[bi],
                    .len = @intCast(it.tokens.len),
                };
            }
            try self.ple_worker.startJob(io_slot, m_tot, ple_e_stride, ng_eos, self.batch_ple_slices[0..items.len]);
            ple_async_active = true;
        } else {
            const rid_stride: usize = @as(usize, m_tot) * @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
            var n_disk: usize = 0;
            for (self.w.layers) |*lw| {
                const pw = if (lw.ple) |*p| p else continue;
                const n_ng_heads: usize = pw.ngram_offsets.len;
                const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. @as(usize, m_tot) * n_ng_heads];
                const e_slice = self.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0 .. @as(usize, m_tot) * ple_dim];
                for (items, 0..) |it, bi| {
                    const it_rids = rids_slice[@as(usize, self.batch_tok_offs[bi]) * n_ng_heads ..][0 .. it.tokens.len * n_ng_heads];
                    try ngram.computeNgramRowIdsFromHistory(
                        it.sl.history.items,
                        it.pos_start,
                        it.tokens.len,
                        ng_eos,
                        mc.ngram_size,
                        mc.heads_per_ngram,
                        pw.layer_multipliers,
                        pw.ngram_vocab_sizes,
                        pw.ngram_offsets,
                        it_rids,
                    );
                }
                switch (pw.ngram_backing) {
                    .ram => |rb| try ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice),
                    .disk => |descs| {
                        self.disk_ple_jobs[n_disk] = .{ .row_ids = rids_slice, .shards = descs, .spec = pw.ngram_spec, .out_f16 = e_slice };
                        n_disk += 1;
                    },
                }
            }
            if (n_disk > 0) try self.disk_ple_reader.?.gatherManyToF16(self.disk_ple_jobs[0..n_disk]);
            const up_bytes = (self.w.num_ple_layers - 1) * ple_e_stride + @as(usize, m_tot) * ple_dim * 2;
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try rk.scratch_arena.copyIn(self.device, rk.scratch.ple_e, std.mem.sliceAsBytes(self.host_ngram_f16)[0..up_bytes]);
            }
        }
    }

    var pos_arr: [types.GRAPH_MAX_BATCH]u32 = @splat(0);
    var tok_len_arr: [types.GRAPH_MAX_BATCH]u32 = @splat(1);
    var rand_arr: [types.GRAPH_MAX_BATCH]f32 = @splat(0);
    var graph_replayed = false;
    var active_capture = false;
    var tp_entries: [abi.HIX2_TP_MAX_WORLD]*types.Qwen4GraphEntry = undefined;
    var tp_capturing: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
    errdefer if (active_capture) {
        for (0..w) |r| {
            if (tp_capturing[r]) {
                self.device.endGraphCapture(self.rankAt(r).q) catch {};
                self.rankGraphCache(r).invalidate(tp_entries[r]);
            }
        }
    };

    if (can_use_graph) {
        var g_key: types.Qwen4GraphKey = .{
            .n_seqs = @intCast(items.len),
            .m_tokens = if (verify_opt != null or n_sample == 0) @intCast(items[0].tokens.len) else 1,
            .is_verify = if (verify_opt != null)
                (if (self.dflash2_capture_active) @as(u8, 2) else @as(u8, 1))
            else if (self.dflash2_capture_active)
                (if (n_sample == 0) @as(u8, 3) else @as(u8, 4))
            else
                0,
            .ple_mode = ple_mode,
        };
        const rk0_g = self.rankAt(0);
        const h_kv0_g: u32 = rk0_g.w.sh.h_kv_local;
        const batch_n_g: u32 = @intCast(items.len);
        var split_tok_cursor_g: u32 = 0;
        for (items, 0..) |it, bi| {
            pos_arr[bi] = it.pos_start;
            tok_len_arr[bi] = @intCast(it.tokens.len);
            g_key.slots[bi] = @intCast(it.sl.slot_idx);
            g_key.tok_lens[bi] = @intCast(it.tokens.len);
            if (verify_opt == null and it.sampling.temperature > 0.0) {
                g_key.sampling_mask |= @as(u16, 1) << @intCast(bi);
                rand_arr[bi] = util.sampling.randU01FromSeed(it.sampling.seed, it.sl.generated_count);
                const mix = (@as(u64, @as(u32, @bitCast(it.sampling.temperature))) << 32) ^
                    (@as(u64, @as(u32, @bitCast(it.sampling.top_p))) << 16) ^
                    @as(u64, it.sampling.top_k);
                g_key.sampling_sig = g_key.sampling_sig *% 0x9e3779b97f4a7c15 +% (mix ^ @as(u64, bi));
            }
            const seq_len_total_i: u32 = it.pos_start + @as(u32, @intCast(it.tokens.len));
            const use_sparse_i = (seq_len_total_i > eff_budget);
            if (use_sparse_i) g_key.sparse_mask |= @as(u16, 1) << @intCast(bi);
            const span_i: u32 = if (use_sparse_i) @min(seq_len_total_i, eff_budget) else seq_len_total_i;
            const tok_len_i: u32 = @intCast(it.tokens.len);
            if (tok_len_i <= 4 and span_i >= 128 and split_tok_cursor_g + tok_len_i <= self.max_split_toks) {
                g_key.split_cnts[bi] = @intCast(computeQsaNumSplits(self.device, @intCast(rk0_g.dev_idx), h_kv0_g, tok_len_i, span_i, batch_n_g));
                split_tok_cursor_g += tok_len_i;
            }
        }
        var all_hit = true;
        for (0..w) |r| {
            if (self.rankGraphCache(r).find(g_key)) |entry| {
                tp_entries[r] = entry;
            } else {
                all_hit = false;
            }
        }
        if (all_hit) {
            if (prof_opt) |p| {
                p.resetStepPhaseMarks();
                if (!p.wantPhases() or tp_entries[0].graph.phase_marks.items.len == 0) {
                    if (p.allocPhaseSignal(.step_total)) |ssig| {
                        try self.device.submitBarrierEx(self.rankAt(0).q, &.{}, ssig, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
                    }
                }
            }
            const cur_base_bank: u32 = if (verify_opt) |vo| vo.base_bank else 0;
            const max_sel_replay: u32 = @max(@as(u32, 1), eff_budget / @max(@as(u32, 1), mc.indexer_compress_ratio));
            for (0..w) |r| {
                const rk = self.rankAt(r);
                if (rk.qsa_kvstream.*) |*qs| {
                    const kp_r = &(rk.kv_pager.*.?);
                    for (0..qs.cfg.num_qsa_layers) |ql| {
                        writeQsaLayerResolveItems(
                            qs,
                            kp_r,
                            ql,
                            rk.scratch,
                            self.batch_tok_offs[0..items.len],
                            eff_budget,
                            max_sel_replay,
                            slot_step_arr[0..items.len],
                            pos_step_arr[0..items.len],
                            len_step_arr[0..items.len],
                        );
                    }
                }
                const ple_base: u64 = if (ple_async_active) self.ple_worker.ple_stage_vas[r][ple_buf_used] else 0;
                tp_entries[r].graph.applyPatchesExWithLenAndBank(pos_arr[0..items.len], tok_len_arr[0..items.len], rand_arr[0..items.len], ple_base, ple_e_stride, cur_base_bank);
                try replayGraphRank(self, r, rk.q, &tp_entries[r].graph, if (w > 1 and any_stochastic) null else rk.sig);
            }
            self.graph_hits += 1;
            graph_replayed = true;
        } else {
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const gc = self.rankGraphCache(r);
                if (gc.find(g_key)) |stale| gc.invalidate(stale);
                var hit_r = false;
                tp_entries[r] = try gc.acquire(self.allocator, self.device, rk.dev_idx, g_key, &hit_r);
                try self.device.beginGraphCapture(rk.q, &tp_entries[r].graph);
                tp_capturing[r] = true;
            }
            active_capture = true;
        }
    }

    if (!graph_replayed) {
        var mrope_src: ?[]const u32 = null;
        var vis_cnt: usize = 0;
        for (items) |it| {
            if (it.sl.mrope_pos.len > 0) mrope_src = it.sl.mrope_pos;
            if (it.sl.vis_dst_pos.len > 0 and it.tokens.len > 0) {
                const lo = it.pos_start;
                const hi = it.pos_start + @as(u32, @intCast(it.tokens.len));
                for (it.sl.vis_dst_pos) |dp| {
                    if (dp >= lo and dp < hi) vis_cnt += 1;
                }
            }
        }
        var vis_emb_tmp: []u16 = &.{};
        var vis_dst_tmp: []u32 = &.{};
        defer {
            if (vis_emb_tmp.len > 0) self.allocator.free(vis_emb_tmp);
            if (vis_dst_tmp.len > 0) self.allocator.free(vis_dst_tmp);
        }
        if (vis_cnt > 0) {
            vis_emb_tmp = try self.allocator.alloc(u16, vis_cnt * H);
            vis_dst_tmp = try self.allocator.alloc(u32, vis_cnt);
            var out_i: usize = 0;
            for (items, 0..) |it, bi| {
                if (it.sl.vis_dst_pos.len == 0 or it.tokens.len == 0) continue;
                const lo = it.pos_start;
                const hi = it.pos_start + @as(u32, @intCast(it.tokens.len));
                const toff = self.batch_tok_offs[bi];
                for (it.sl.vis_dst_pos, 0..) |dp, vi| {
                    if (dp >= lo and dp < hi) {
                        vis_dst_tmp[out_i] = toff + (dp - lo);
                        @memcpy(vis_emb_tmp[out_i * H ..][0..H], it.sl.vis_emb[vi * H ..][0..H]);
                        out_i += 1;
                    }
                }
            }
        }

        if (prof_opt) |p| {
            p.resetStepPhaseMarks();
            if (!active_capture) {
                p.beginKernelTraceStep();
                if (p.allocPhaseSignal(.step_total)) |ssig| {
                    try self.device.submitBarrierEx(self.rankAt(0).q, &.{}, ssig, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
                }
            }
        }
        for (0..w) |r| {
            const rk = self.rankAt(r);
            if (mrope_src) |mp| {
                const bytes = std.mem.sliceAsBytes(mp);
                if (bytes.len > rk.scratch.mrope_pos.size) return error.InvalidPromptLength;
                try rk.scratch_arena.copyIn(self.device, rk.scratch.mrope_pos, bytes);
            }
            const em_args = abi.Hix2Qwen4EmbedInt8Args{
                .tok_ids_va = self.stepTokIdsVa(r, io_slot, rk),
                .row_i8_va = rk.w.embed_row_i8.va,
                .row_scale_va = rk.w.embed_row_scale.va,
                .out_f16_va = rk.scratch.x.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .vocab_size = vocab_size,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.embed_int8, .{ m_tot, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_args), null, q_pipe);

            if (vis_cnt > 0) {
                try rk.scratch_arena.copyIn(self.device, rk.scratch.vis_emb, std.mem.sliceAsBytes(vis_emb_tmp));
                try rk.scratch_arena.copyIn(self.device, rk.scratch.vis_dst_pos, std.mem.sliceAsBytes(vis_dst_tmp));
                const inj_args = abi.Hix2Qwen4EmbedInjectArgs{
                    .x_io_va = rk.scratch.x.va,
                    .vis_emb_va = rk.scratch.vis_emb.va,
                    .dst_pos_va = rk.scratch.vis_dst_pos.va,
                    .n_vis = @intCast(vis_cnt),
                    .hidden_size = H,
                };
                try self.device.submitKernelEx(rk.q, rk.k.embed_inject, .{ @intCast(vis_cnt), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_pipe);
            }

            const exp_args = abi.Hix2Qwen4HcExpandArgs{
                .x_va = rk.scratch.x.va,
                .out_va = rk.scratch.s.va,
                .m_tokens = m_tot,
                .hidden_size = H,
                .hc_count = HC,
                .pad = 0,
            };
            try self.device.submitKernelEx(rk.q, rk.k.hc_expand, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&exp_args), null, q_pipe);
        }

        var sub_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            sub_out_vas[r] = self.rankAt(r).scratch.sub_out.va;
        }

        var next_hc_ready: NextHcReady = .{};
        const emit_phase = (prof_opt != null and prof_opt.?.wantPhases() and !active_capture);
        if (emit_phase) {
            if (prof_opt.?.allocPhaseSignal(.embed_hc)) |ps| {
                try self.device.submitBarrierEx(self.rankAt(0).q, &.{}, ps, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
            }
        } else if (active_capture) {
            try tp_entries[0].graph.markPhase(@intFromEnum(prof_mod.PhaseId.embed_hc));
        }
        const num_layers = self.w.layers.len;
        for (0..num_layers) |l| {
            const no_ple = (self.w.layers[l].ple == null);
            const cur_s_hat_ready = next_hc_ready.s_hat and no_ple;
            const cur_s_hat_i8 = next_hc_ready.s_hat_i8 and no_ple;
            const cur_inj_ready = next_hc_ready.inj and no_ple;
            const cur_s_hat_skip_f16 = next_hc_ready.s_hat_skip_f16 and no_ple;
            var attn_s_hat_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var attn_down_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var attn_down_i8_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var attn_down_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var attn_inj_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var attn_up_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var attn_up_i8_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var attn_up_sc_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            var attn_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            // For large TP prefill chunks, avoid w× redundant GPU PCIe reads of host-pinned
            // ple_stage_bufs: each rank pulls only its 1/w slice into scratch.ple_key and
            // exchanges via P2P allGatherF16Async into scratch.ple_e (bit-exact, zero aliasing).
            const ple_pre_staged: bool = blk_ple_ag: {
                if (no_ple or w <= 1 or !ple_async_active or active_capture or m_tot < 64) break :blk_ple_ag false;
                const HCH_loc: u32 = HC * H;
                if (HCH_loc < 64 or H < 64 or (ple_dim & 7) != 0) break :blk_ple_ag false;
                const ple_elems: usize = @as(usize, m_tot) * ple_dim;
                if ((ple_elems % w) != 0) break :blk_ple_ag false;
                const slice_elems: usize = ple_elems / w;
                if ((slice_elems & 7) != 0) break :blk_ple_ag false;
                const slice_bytes: usize = slice_elems * 2;
                if (slice_bytes > self.rankAt(0).scratch.ple_key.size) break :blk_ple_ag false;
                if (self.tp_group == null) break :blk_ple_ag false;
                const ple_idx = self.w.layers[l].ple_idx;
                var ag_in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                var ag_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                const count_u32: u32 = @intCast(slice_bytes / 4);
                const n_vec: u32 = count_u32 >> 2;
                const copy_blocks: u32 = @min(@max((n_vec + 255) / 256, 1), 1024);
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    const sig_p = self.ple_worker.pleSig(r, ple_idx);
                    const ready_val = @atomicLoad(i64, @as(*const i64, @ptrCast(@volatileCast(sig_p.host_ptr.?))), .acquire);
                    if (ready_val != 0) {
                        try self.device.submitBarrierEx(rk.q, &.{sig_p}, null, .{
                            .barrier = false,
                            .acquire = .none,
                            .release = .none,
                            .flush_doorbell = false,
                        });
                    }
                    const src_va = self.ple_worker.ple_stage_vas[r][ple_buf_used] + @as(u64, ple_idx) * @as(u64, ple_e_stride) + @as(u64, r) * @as(u64, slice_bytes);
                    const dst_va = rk.scratch.ple_key.va;
                    const copy_args = abi.Hix2CopyBytesU32Args{
                        .src_va = src_va,
                        .dst_va = dst_va,
                        .count_u32 = count_u32,
                        .pad = 0,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.copy_bytes_u32, .{ copy_blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&copy_args), null, q_pipe);
                    ag_in_vas[r] = dst_va;
                    ag_out_vas[r] = rk.scratch.ple_e.va + @as(u64, ple_idx) * @as(u64, ple_e_stride);
                }
                try self.tp_group.?.allGatherF16Async(ag_in_vas[0..w], ag_out_vas[0..w], slice_elems, self.tp_queues[0..w]);
                break :blk_ple_ag true;
            };
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const lw = &rk.w.layers[l];
                attn_s_hat_vas[r] = rk.scratch.s_hat.va;
                attn_down_vas[r] = lw.attn_hc.down.va;
                attn_down_i8_vas[r] = lw.attn_hc.down_i8.va;
                attn_down_sc_vas[r] = lw.attn_hc.down_sc.va;
                attn_inj_vas[r] = lw.attn_hc.inj.va;
                attn_up_vas[r] = lw.attn_hc.up.va;
                attn_up_i8_vas[r] = lw.attn_hc.up_i8.va;
                attn_up_sc_vas[r] = lw.attn_hc.up_sc.va;
                attn_out_vas[r] = rk.scratch.blk_in.va;
                try submitLayerPle(self, rk, lw, items, m_tot, ple_async_active, ple_buf_used, ple_e_stride, active_capture, if (active_capture) tp_entries[r] else null, verify_opt, ple_pre_staged);
                if (!cur_s_hat_ready) {
                    const na = abi.Hix2Qwen4HcNormArgs{
                        .x_va = rk.scratch.s.va,
                        .weight_va = lw.attn_hc.norm.va,
                        .out_va = rk.scratch.s_hat.va,
                        .m_tokens = m_tot,
                        .hidden_size = H,
                        .hc_count = HC,
                        .eps = mc.rms_norm_eps,
                    };
                    try self.device.submitKernelEx(rk.q, rk.k.hc_norm, .{ m_tot, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&na), null, q_pipe);
                }
            }
            try submitHcDownUpAllRanksOpt(self, w, m_tot, attn_s_hat_vas[0..w], attn_down_vas[0..w], attn_down_i8_vas[0..w], attn_down_sc_vas[0..w], attn_inj_vas[0..w], attn_up_vas[0..w], attn_up_i8_vas[0..w], attn_up_sc_vas[0..w], attn_out_vas[0..w], cur_s_hat_i8, cur_inj_ready, cur_s_hat_skip_f16);
            for (0..w) |r| {
                const rk = self.rankAt(r);
                const lw = &rk.w.layers[l];
                if (r == 0) {
                    if (emit_phase) {
                        if (prof_opt.?.allocPhaseSignal(.hc_in)) |ps| {
                            try self.device.submitBarrierEx(rk.q, &.{}, ps, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
                        }
                    } else if (active_capture) {
                        try tp_entries[0].graph.markPhase(@intFromEnum(prof_mod.PhaseId.hc_in));
                    }
                }
                switch (lw.attn) {
                    .gdn => |*gw| try submitLayerGdn(self, rk, lw, gw, items, m_tot, if (active_capture) tp_entries[r] else null, verify_opt),
                    .qsa => |*qw| try submitLayerQsa(self, rk, lw, qw, items, m_tot, r, if (active_capture) tp_entries[r] else null, verify_opt, rank_stage_counts[r]),
                }
                if (r == 0) {
                    const p_id: prof_mod.PhaseId = if (lw.attn == .gdn) .gdn else .qsa;
                    if (emit_phase) {
                        if (prof_opt.?.allocPhaseSignal(p_id)) |ps| {
                            try self.device.submitBarrierEx(rk.q, &.{}, ps, .{ .barrier = false, .acquire = .none, .release = .agent, .suppress_doorbell = true });
                        }
                    } else if (active_capture) {
                        try tp_entries[0].graph.markPhase(@intFromEnum(p_id));
                    }
                }
            }

            if (w > 1) {
                try self.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_tot) * @as(usize, H), self.tp_queues[0..w]);
                try markRank0Phase(self, .all_reduce, emit_phase, if (active_capture) tp_entries[0] else null);
            }

            const is_last_layer = (l + 1 == num_layers);
            const next_has_ple = if (!is_last_layer) (self.w.layers[l + 1].ple != null) else false;
            const next_attn_norm_va: u64 = if (!is_last_layer and !next_has_ple)
                self.rankAt(0).w.layers[l + 1].attn_hc.norm.va
            else if (is_last_layer and verify_opt != null and w == 1)
                self.rankAt(0).w.final_hc_norm.va
            else
                0;
            next_hc_ready = try submitLayerMoe(self, l, m_tot, w, &sub_out_vas, is_last_layer, next_has_ple, next_attn_norm_va, emit_phase, if (active_capture) tp_entries[0] else null);
            if (self.dflash2_capture_active) {
                for (0..self.dflash2_num_aux) |ai| {
                    if (l == self.dflash2_target_layers[ai]) {
                        for (0..w) |r| {
                            const rk = self.rankAt(r);
                            const hm_args = abi.Hix2Dflash2HcMeanArgs{
                                .s_va = rk.scratch.s.va,
                                .out_va = self.dflash2_aux_vas[r],
                                .m_tokens = m_tot,
                                .hidden_size = H,
                                .hc_count = HC,
                                .num_aux = self.dflash2_num_aux,
                                .aux_slot = @intCast(ai),
                                .pad = 0,
                            };
                            try self.device.submitKernelEx(rk.q, rk.k.dflash2.hc_mean, .{ m_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&hm_args), null, q_pipe);
                        }
                    }
                }
            }
            const end_moe_phase: prof_mod.PhaseId = if (w > 1) .hc_in else .moe;
            try markRank0Phase(self, end_moe_phase, emit_phase, if (active_capture) tp_entries[0] else null);
        }

        if (verify_opt) |vo| {
            try submitVerifyHeadAndFinish(
                self,
                m_tot,
                items.len,
                w,
                next_hc_ready.s_hat,
                vo,
                &active_capture,
                &tp_capturing,
                &tp_entries,
                &pos_arr,
                &tok_len_arr,
                &rand_arr,
                &ple_async_active,
                ple_buf_used,
                ple_e_stride,
            );
        } else if (n_sample == 0) {
            const can_defer_wait = (!active_capture) and (!self.mtp_capture_sync or self.prefill_mtp_handoff) and (!self.dflash2_capture_active) and
                (prof_opt == null or !prof_opt.?.wantPhases()) and
                (self.w.expert_pager == null) and
                (vis_cnt == 0) and
                (mrope_src == null) and
                (self.w.num_ple_layers == 0 or self.ple_worker.use_async) and
                self.chunk_sigs_inited and
                (self.step_io_bufs[0] != null);
            if (can_defer_wait) {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.device.submitBarrier(rk.q, &.{}, &self.chunk_sigs[r][io_slot]);
                }
                self.chunk_inflight[io_slot] = true;
                self.ple_job_pending = ple_async_active;
                ple_async_active = false;
                if (prof_opt) |p| finishProfBatchStep(p, self, items, t0_ns, 0, graph_replayed, 0);
                return;
            }
            if (active_capture) {
                const cur_base_bank: u32 = if (verify_opt) |vo| vo.base_bank else 0;
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.device.endGraphCapture(rk.q);
                    tp_capturing[r] = false;
                    const ple_base: u64 = if (ple_async_active) self.ple_worker.ple_stage_vas[r][ple_buf_used] else 0;
                    tp_entries[r].graph.applyPatchesExWithLenAndBank(pos_arr[0..items.len], tok_len_arr[0..items.len], rand_arr[0..items.len], ple_base, ple_e_stride, cur_base_bank);
                    try replayGraphRank(self, r, rk.q, &tp_entries[r].graph, rk.sig);
                }
                active_capture = false;
                self.graph_captures += 1;
            } else {
                for (0..w) |r| {
                    const rk = self.rankAt(r);
                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
            }
            for (0..w) |r| {
                const rk = self.rankAt(r);
                try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                if (rk.w.expert_pager) |*ep| ep.unpinAllLayers();
            }
            self.chunk_inflight = .{ false, false };
            const ple_ns_chunk = try waitPleTimed(self, &ple_async_active);
            if (prof_opt) |p| {
                const sig_ts = self.device.readSignalTs(self.rankAt(0).sig);
                const step_end_ts = if (sig_ts.end_ts != 0) sig_ts.end_ts else sig_ts.start_ts;
                const gpu_dt = p.harvestPhaseSignals(step_end_ts);
                p.endKernelTraceStep(0, true);
                finishProfBatchStep(p, self, items, t0_ns, gpu_dt, graph_replayed, ple_ns_chunk);
            }
            return;
        } else {
            try submitFinalLmHeadAndSample(self, items, n_sample, w, any_stochastic, &active_capture, &tp_capturing, &tp_entries, &pos_arr, &rand_arr, ple_async_active, ple_buf_used, ple_e_stride);
        }
    }

    if (verify_opt != null) {
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.waitSignal(rk.q, rk.sig, 65_000_000_000);
        }
        self.chunk_inflight = .{ false, false };
        if (ple_async_active) {
            ple_async_active = false;
            self.ple_job_pending = false;
            try self.ple_worker.waitDone();
        }
        prof_mod.usdtProbe2("hix2", "step_batch", items.len, m_tot);
        if (prof_opt) |p| {
            const sig_ts = self.device.readSignalTs(self.rankAt(0).sig);
            const step_end_ts = if (sig_ts.end_ts != 0) sig_ts.end_ts else sig_ts.start_ts;
            const gpu_dt = p.harvestPhaseSignals(step_end_ts);
            p.endKernelTraceStep(0, true);
            finishProfBatchStep(p, self, items, t0_ns, gpu_dt, graph_replayed, 0);
        }
        return;
    }

    try waitAndReadBatchTokens(self, items, out_tokens, n_sample, w, any_stochastic, &ple_async_active);
    prof_mod.usdtProbe2("hix2", "step_batch", items.len, m_tot);
    if (prof_opt) |p| {
        const sig_ts = self.device.readSignalTs(self.rankAt(0).sig);
        const step_end_ts = if (sig_ts.end_ts != 0) sig_ts.end_ts else sig_ts.start_ts;
        const gpu_dt = p.harvestPhaseSignals(step_end_ts);
        p.endKernelTraceStep(0, true);
        if (w > 1) {
            var min_ts: u64 = std.math.maxInt(u64);
            var max_ts: u64 = 0;
            for (0..w) |r| {
                const rts = self.device.readSignalTs(self.rankAt(r).sig);
                const end_r = if (rts.end_ts != 0) rts.end_ts else rts.start_ts;
                if (end_r != 0) {
                    if (end_r < min_ts) min_ts = end_r;
                    if (end_r > max_ts) max_ts = end_r;
                }
            }
            if (max_ts >= min_ts and min_ts != std.math.maxInt(u64)) {
                p.onTpSkew((max_ts - min_ts) * 10);
            }
        }
        finishProfBatchStep(p, self, items, t0_ns, gpu_dt, graph_replayed, 0);
    }
}

test {
    _ = prefill_heuristics;
}
