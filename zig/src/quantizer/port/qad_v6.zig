// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Pure-Zig port of the HI2 v6 QAD numerical path (`hi2/qad_v6.py`).
//!
//! Covers:
//! - QAD rate policy (`default_qad_lr_v6`) and v6 code-plan profile selection.
//! - Per-token symmetric int8 activation quantization with mean-normalized
//!   `RFS-Act` backward (`RFSActPertokV6Fn`).
//! - Differentiable SGPR 64-entry CB3 LUT with 256-stripe backward reduction
//!   (`LookupTable64FastV6Fn`), CB3 parameter bounds and clamping.
//! - `extract_p3_idx6_from_v6_tensor` (shared decoder; no duplicated codec math).
//! - `QuantizedLinearV6QAD`: forward, no-grad forward, LUT/scale backward,
//!   clamp/update and qheal manifest export.
//! - Closed-form row-scale QAD polish, unbiased row-scale initialization and
//!   per-tile RMS scale initialization.
//! - Hessian damping ladder/schedule and v6.2 solver-mode selection helpers.
//! - KL (v6.0 export path) and local MSE objectives, AdamW + cosine schedule,
//!   gradient clipping, non-finite skip/rollback and bitstream checksum checks.
//! - `can_batch_v6_experts` and `BatchedQuantizedExpertsV6` forward/backward.
//!
//! Precision choices are explicit:
//! - Rotation/FWHT uses the shared HIX2-KIR f64-intermediate convention
//!   (`kir_compute` / `hi2_v6`) and rounds each output to f32, matching the
//!   native v6 quantizer preprocessing.
//! - LUT/scale/activation tensors and AdamW state are f32, matching torch's
//!   f32 tensors. Least-squares scale refinement accumulates in f64 and stores
//!   f32, matching `qadRefineRowScales`. Row-scale std initialization computes
//!   the unbiased std in f64 and stores f32.
//! - The three dense `QadLinear` matmuls (`forwardNoGrad`, `forwardGrad`,
//!   `backward` dX/dW) optionally run through `hi4_calib_accel.gemmF32Auto`
//!   (Metal 4 NAX tensor GEMM or KFD when available, deterministic CPU loop
//!   otherwise). GPU FP32 tiled/FMA accumulation can differ from the
//!   sequential CPU loop in the last bits; parity comparisons allow ~1e-4
//!   relative error. `HI2_QAD_NAX=0/off` forces CPU, `1/on` forces GPU when
//!   available, unset = auto.
//!
//! Module gate (module-root rules prevent plain `zig test <file>` from
//! importing sibling/shared modules):
//!   zig test --dep hi2_v6 --dep kir_compute --dep safetensors_write \
//!     -Mroot=src/quantizer/port/qad_v6.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Msafetensors_write=src/loader/safetensors_write.zig

const std = @import("std");
const v6 = @import("hi2_v6");
const kir = @import("kir_compute");
const safetensors_write = @import("safetensors_write");
const qad_pool = @import("qad_pool.zig");
const hi4_calib_accel = @import("hi4_calib_accel.zig");

pub const QAD_RFS_A: f64 = 0.06;
pub const QAD_LR_LOW_BPW: f64 = 5e-4;
pub const QAD_LR_HIGH_BPW: f64 = 1e-4;
pub const QAD_LR_BPW_THRESHOLD: f64 = 2.75;
pub const QAD_LR_ETA_MIN_FRAC: f64 = 0.1;
pub const QAD_ADAM_BETA1: f32 = 0.9;
pub const QAD_ADAM_BETA2: f32 = 0.999;
pub const QAD_ADAM_EPS: f32 = 1e-8;
pub const STREAM_QAD_ADAM_EPS: f32 = 1e-12;
pub const QAD_WEIGHT_DECAY: f32 = 0.0;
pub const QAD_CLIP_NORM: f32 = 1.0;
pub const QAD_SCALE_MIN: f32 = 0.5;
pub const QAD_SCALE_MAX: f32 = 2.0;
pub const QAD_CB3_BOUND_DELTA: f32 = 4.0;
pub const QAD_CB3_A_FLOOR: f32 = 1.0;
pub const QAD_CB3_A_CEIL: f32 = 64.0;
pub const QAD_CB3_B_FLOOR: f32 = 1.0;
pub const QAD_CB3_B_CEIL: f32 = 36.0;
pub const QAD_RFS_MEAN_MIN: f32 = 1e-6;
pub const QAD_ACT_AMAX_MIN: f32 = 1e-12;
pub const QAD_LOG_SOFTMAX_CLAMP_MIN: f32 = -100.0;
pub const QAD_KL_CHUNK: usize = 256;
pub const QAD_LOG_WINDOW: usize = 16;

pub const ROT_TILE = 128;
pub const ROT_TILES_SUPPORTED = [_]u32{ 128, 256, 512 };

/// Torch `torch.clamp(x, min, max)` order: min(max(x, lo), hi). When lo > hi
/// torch clamp returns hi; keeping the same order preserves that quirk.
pub fn clampF32(x: f32, lo: f32, hi: f32) f32 {
    return @min(@max(x, lo), hi);
}

pub fn clampF64(x: f64, lo: f64, hi: f64) f64 {
    return @min(@max(x, lo), hi);
}

/// Banker's rounding (half-to-even), matching `torch.round` / Python `round`.
pub fn roundHalfEvenF64(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    const fl = @floor(x);
    const diff = x - fl;
    if (diff < 0.5) return fl;
    if (diff > 0.5) return fl + 1.0;
    return if (@rem(fl, 2.0) == 0.0) fl else fl + 1.0;
}

pub fn roundHalfEvenF32(x: f32) f32 {
    return @floatCast(roundHalfEvenF64(@floatCast(x)));
}

pub fn isFiniteSlice(xs: []const f32) bool {
    for (xs) |x| {
        if (!std.math.isFinite(x)) return false;
    }
    return true;
}

pub fn bpwOfSpec(spec: v6.V6CodeSpec) f64 {
    return @as(f64, @floatFromInt(spec.bpw_x100)) / 100.0;
}

pub const LadderAnchor = struct {
    bpw: f64,
    name: []const u8,
};

const LADDER_PARETO = [_]LadderAnchor{
    .{ .bpw = 1.50, .name = "u24_tri_k1p5" },
    .{ .bpw = 2.00, .name = "u24_tri_k2" },
    .{ .bpw = 2.25, .name = "u24_tri_k2p25" },
    .{ .bpw = 2.50, .name = "u24_tri_k2p5" },
    .{ .bpw = 2.75, .name = "u24_tri_f1_k2p75_d4" },
    .{ .bpw = 3.00, .name = "u24_tri_f1_k3_d3" },
    .{ .bpw = 3.25, .name = "u24_p3sum_k3p25" },
    .{ .bpw = 3.50, .name = "u24_p3sum_k3p5" },
    .{ .bpw = 3.75, .name = "u24_p3sum_k3p75" },
    .{ .bpw = 4.00, .name = "u24_tri_f2_k4_d2" },
    .{ .bpw = 4.25, .name = "u24_tri_f2_k4p25_d2" },
    .{ .bpw = 4.50, .name = "u24_tri_f2_k4p5_d2" },
    .{ .bpw = 4.75, .name = "u24_tri_f2_k4p75_d2" },
    .{ .bpw = 5.00, .name = "u24_p3sum_f3" },
    .{ .bpw = 5.25, .name = "u24_p3sum_f3_k5p25" },
    .{ .bpw = 6.00, .name = "u24_p3sum_f4" },
    .{ .bpw = 8.00, .name = "plain8" },
};

pub const CodePlan = struct {
    low_code_id: u8,
    high_code_id: u8,
    low_name: []const u8,
    high_name: []const u8,
    high_frac: f64,
    eff_code_bpw: f64,
};

/// Normative v6 code-plan ladder selection (format_v6.py `select_v6_code_plan`).
pub fn selectV6CodePlan(target_bpw: f64) !CodePlan {
    const t = target_bpw;
    if (!(t >= 1.5 and t <= 8.0)) return error.InvalidTargetBpw;
    if (t > 6.0 and t < 8.0) return error.InvalidTargetBpw;
    if (@abs(t - 5.5) < 1e-9 or @abs(t - 5.75) < 1e-9) return error.InvalidTargetBpw;
    const ladder: []const LadderAnchor = &LADDER_PARETO;
    for (ladder) |a| {
        if (@abs(t - a.bpw) < 1e-6) {
            const id = v6.codeIdByName(a.name) orelse return error.UnknownCodeName;
            return .{
                .low_code_id = id,
                .high_code_id = id,
                .low_name = a.name,
                .high_name = a.name,
                .high_frac = 0.0,
                .eff_code_bpw = a.bpw,
            };
        }
    }
    for (0..ladder.len - 1) |i| {
        const b0 = ladder[i].bpw;
        const b1 = ladder[i + 1].bpw;
        if (b0 < t and t < b1) {
            const low_id = v6.codeIdByName(ladder[i].name) orelse return error.UnknownCodeName;
            const high_id = v6.codeIdByName(ladder[i + 1].name) orelse return error.UnknownCodeName;
            return .{
                .low_code_id = low_id,
                .high_code_id = high_id,
                .low_name = ladder[i].name,
                .high_name = ladder[i + 1].name,
                .high_frac = (t - b0) / (b1 - b0),
                .eff_code_bpw = t,
            };
        }
    }
    return error.InvalidTargetBpw;
}

/// Bitrate-adaptive QAD LR (Part B2): `5e-4` <= 2.75 bpw, `1e-4` above.
pub fn defaultQadLrV6(target_bpw: f64) f64 {
    return if (target_bpw <= QAD_LR_BPW_THRESHOLD) QAD_LR_LOW_BPW else QAD_LR_HIGH_BPW;
}

pub const QadLrProfile = enum { low_bitrate, high_bitrate };

pub fn qadLrProfile(target_bpw: f64) QadLrProfile {
    return if (target_bpw <= QAD_LR_BPW_THRESHOLD) .low_bitrate else .high_bitrate;
}

/// Per-window chunk ranges for `qad_seq_len` splitting.
pub const SeqChunk = struct { start: usize, len: usize };

pub fn chunkRangesForWindow(allocator: std.mem.Allocator, seq_len: usize, qad_seq_len: usize) ![]SeqChunk {
    var out = std.ArrayList(SeqChunk).empty;
    errdefer out.deinit(allocator);
    if (qad_seq_len == 0 or seq_len == 0) {
        try out.append(allocator, .{ .start = 0, .len = seq_len });
        return out.toOwnedSlice(allocator);
    }
    const min_chunk = @max(16, qad_seq_len / 4);
    var start: usize = 0;
    while (start < seq_len) : (start += qad_seq_len) {
        const len = @min(qad_seq_len, seq_len - start);
        if (len >= min_chunk) {
            try out.append(allocator, .{ .start = start, .len = len });
        }
    }
    if (out.items.len == 0) {
        try out.append(allocator, .{ .start = 0, .len = seq_len });
    }
    return out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Shared preprocessing: rotation, RFS-Act, row scale init/refinement
// ---------------------------------------------------------------------------

fn validateRotTile(tile: usize) !void {
    if (tile < 2 or tile > 512 or !std.math.isPowerOfTwo(tile)) return error.InvalidRotationTile;
}

pub fn runParallelRows(
    rows: usize,
    work_elems: usize,
    ctx: anytype,
    comptime workerFn: fn (@TypeOf(ctx), usize, usize) void,
) void {
    if (rows == 0) return;
    if (rows < 32 or work_elems < 262_144) {
        workerFn(ctx, 0, rows);
        return;
    }
    const cpu_n = std.Thread.getCpuCount() catch 4;
    const n_workers = @min(@min(@as(usize, 24), rows / 8), cpu_n);
    if (n_workers <= 1) {
        workerFn(ctx, 0, rows);
        return;
    }
    const State = struct {
        ctx: @TypeOf(ctx),
        rows: usize,
        fn dispatch(raw: *anyopaque, wi: usize, total: usize) void {
            const st: *@This() = @ptrCast(@alignCast(raw));
            const chunk = (st.rows + total - 1) / total;
            const lo = wi * chunk;
            if (lo >= st.rows) return;
            const hi = @min(st.rows, lo + chunk);
            workerFn(st.ctx, lo, hi);
        }
    };
    var st = State{
        .ctx = ctx,
        .rows = rows,
    };
    qad_pool.parallelDispatch(n_workers, &st, State.dispatch);
}

fn signThenFwhtRowsInPlace(data: []f32, rows: usize, cols: usize, seed: u32, off: u32, tile: usize) !void {
    if (data.len != rows * cols) return error.InvalidInputShape;
    try validateRotTile(tile);
    if (cols % tile != 0) return error.InvalidRotationLength;
    const Ctx = struct { data: []f32, cols: usize, seed: u32, off: u32, tile: usize };
    const work = struct {
        fn run(c: Ctx, r0: usize, r1: usize) void {
            for (r0..r1) |r| {
                const row = c.data[r * c.cols ..][0..c.cols];
                if (c.tile == ROT_TILE) {
                    var base: usize = 0;
                    while (base < c.cols) : (base += ROT_TILE) {
                        const block: *[ROT_TILE]f32 = row[base..][0..ROT_TILE];
                        const blk_off: u32 = c.off +% @as(u32, @intCast(base));
                        kir.rotate128Inplace(block, blk_off, c.seed);
                    }
                } else {
                    var base: usize = 0;
                    var tmp: [512]f64 = undefined;
                    while (base < c.cols) : (base += c.tile) {
                        for (0..c.tile) |j| {
                            const idx: u32 = c.off +% @as(u32, @intCast(base + j));
                            tmp[j] = @as(f64, row[base + j]) * v6.pwSgnF64(idx, c.seed);
                        }
                        v6.fwhtTileInplaceF64(tmp[0..c.tile], @intCast(c.tile));
                        for (0..c.tile) |j| row[base + j] = @floatCast(tmp[j]);
                    }
                }
            }
        }
    };
    runParallelRows(rows, rows * cols, Ctx{ .data = data, .cols = cols, .seed = seed, .off = off, .tile = tile }, work.run);
}

fn fwhtThenSignRowsInPlace(data: []f32, rows: usize, cols: usize, seed: u32, off: u32, tile: usize) !void {
    if (data.len != rows * cols) return error.InvalidInputShape;
    try validateRotTile(tile);
    if (cols % tile != 0) return error.InvalidRotationLength;
    const Ctx = struct { data: []f32, cols: usize, seed: u32, off: u32, tile: usize };
    const work = struct {
        fn run(c: Ctx, r0: usize, r1: usize) void {
            for (r0..r1) |r| {
                const row = c.data[r * c.cols ..][0..c.cols];
                if (c.tile == ROT_TILE) {
                    var base: usize = 0;
                    while (base < c.cols) : (base += ROT_TILE) {
                        const block: *[ROT_TILE]f32 = row[base..][0..ROT_TILE];
                        const blk_off: u32 = c.off +% @as(u32, @intCast(base));
                        kir.unrotate128Inplace(block, blk_off, c.seed);
                    }
                } else {
                    var base: usize = 0;
                    var tmp: [512]f64 = undefined;
                    while (base < c.cols) : (base += c.tile) {
                        for (0..c.tile) |j| tmp[j] = @as(f64, row[base + j]);
                        v6.fwhtTileInplaceF64(tmp[0..c.tile], @intCast(c.tile));
                        for (0..c.tile) |j| {
                            const idx: u32 = c.off +% @as(u32, @intCast(base + j));
                            row[base + j] = @floatCast(tmp[j] * v6.pwSgnF64(idx, c.seed));
                        }
                    }
                }
            }
        }
    };
    runParallelRows(rows, rows * cols, Ctx{ .data = data, .cols = cols, .seed = seed, .off = off, .tile = tile }, work.run);
}

/// Forward HI2 input rotation on rows of `x`: column signs then normalized FWHT.
/// Uses `kir_compute` for 128-wide tiles and the shared `hi2_v6` f64 FWHT for
/// 256/512-wide tiles.
pub fn rotActivationInPlace(x: []f32, rows: usize, cols: usize, col_seed: u32, col_off: u32, tile: usize) !void {
    return signThenFwhtRowsInPlace(x, rows, cols, col_seed, col_off, tile);
}

/// Backward transpose of `rotActivationInPlace`: normalized FWHT then signs.
pub fn rotActivationBackwardInPlace(grad: []f32, rows: usize, cols: usize, col_seed: u32, col_off: u32, tile: usize) !void {
    return fwhtThenSignRowsInPlace(grad, rows, cols, col_seed, col_off, tile);
}

/// Output rotation (`unrot_output`): normalized FWHT then row signs.
pub fn unrotOutputInPlace(y: []f32, rows: usize, cols: usize, row_seed: u32, row_off: u32, tile: usize) !void {
    return fwhtThenSignRowsInPlace(y, rows, cols, row_seed, row_off, tile);
}

/// Transpose of `unrotOutputInPlace`: signs then normalized FWHT.
pub fn unrotOutputBackwardInPlace(grad: []f32, rows: usize, cols: usize, row_seed: u32, row_off: u32, tile: usize) !void {
    return signThenFwhtRowsInPlace(grad, rows, cols, row_seed, row_off, tile);
}

/// `RFSActPertokV6Fn.forward`: per-row/token symmetric int8 quantization with
/// mean-normalized RFS-Act backward multiplier.
/// `out_q` receives `q * dx` (the value returned by the autograd Function when
/// grad is enabled); `out_g` receives the saved backward multiplier.
/// Exact f32 `cos(pi * (x_norm + q))` for `x_norm = z - floor(z) in [0, 1)` and integer `q`.
/// Eliminates `compiler_rt.cos.cos_f32` / `rem_pio2f` range reduction:
/// `cos(pi * (x_norm + q)) = (-1)^q * cos(pi * x_norm) = (-1)^(q+1) * sin(pi * (x_norm - 0.5))`.
/// Degree-11 Taylor polynomial on `[-pi/2, pi/2]` has max error `< 6e-8` (< 1 f32 ULP).
inline fn fastCosPiNormPlusInt(x_norm: f32, q: f32, pi_f32: f32) f32 {
    const t: f32 = pi_f32 * (x_norm - 0.5);
    const t2: f32 = t * t;
    const p: f32 = @mulAdd(f32, t2, @mulAdd(f32, t2, @mulAdd(f32, t2, @mulAdd(f32, t2, @mulAdd(f32, t2, -1.0 / 39916800.0, 1.0 / 362880.0), -1.0 / 5040.0), 1.0 / 120.0), -1.0 / 6.0), 1.0);
    const s: f32 = t * p;
    const q_i: i32 = @intFromFloat(q);
    return if ((q_i & 1) == 0) -s else s;
}

test "fastCosPiNormPlusInt matches f64 cos to < 1e-6 across signs and boundaries" {
    const pi_f32: f32 = @floatCast(std.math.pi);
    for ([_]f32{ -128.7, -127.0, -3.25, -0.9, -0.5, -0.01, 0.0, 0.25, 0.5, 0.9, 1.5, 42.3, 127.0, 129.4 }) |z| {
        const q = roundHalfEvenF32(clampF32(z, -127.0, 127.0));
        const x_norm = z - @floor(z);
        const got: f64 = fastCosPiNormPlusInt(x_norm, q, pi_f32);
        const ref: f64 = @cos(std.math.pi * (@as(f64, x_norm) + @as(f64, q)));
        try std.testing.expectApproxEqAbs(ref, got, 1e-6);
    }
}

pub fn rfsActPertokForward(
    x_rot: []const f32,
    rows: usize,
    cols: usize,
    rfs_a: f64,
    out_q: []f32,
    out_g: []f32,
) !void {
    if (cols == 0 and rows != 0) return error.InvalidInputShape;
    if (x_rot.len != rows * cols or out_q.len != rows * cols or out_g.len != rows * cols) {
        return error.InvalidInputShape;
    }
    const Ctx = struct {
        x_rot: []const f32,
        cols: usize,
        rfs_a: f64,
        c: f32,
        pi_f32: f32,
        out_q: []f32,
        out_g: []f32,
    };
    const work = struct {
        fn run(ctx: Ctx, r0: usize, r1: usize) void {
            for (r0..r1) |r| {
                const row = ctx.x_rot[r * ctx.cols ..][0..ctx.cols];
                const q_row = ctx.out_q[r * ctx.cols ..][0..ctx.cols];
                const g_row = ctx.out_g[r * ctx.cols ..][0..ctx.cols];
                var amax_v: SimdVec8 = @splat(0.0);
                var ki: usize = 0;
                while (ki + 8 <= ctx.cols) : (ki += 8) {
                    const vv: SimdVec8 = row[ki..][0..8].*;
                    amax_v = @max(amax_v, @abs(vv));
                }
                var amax: f32 = @reduce(.Max, amax_v);
                while (ki < ctx.cols) : (ki += 1) amax = @max(amax, @abs(row[ki]));
                if (!std.math.isFinite(amax)) {
                    const nan = std.math.nan(f32);
                    for (q_row) |*q| q.* = nan;
                    for (g_row) |*g| g.* = nan;
                    continue;
                }
                amax = @max(amax, QAD_ACT_AMAX_MIN);
                const dx: f32 = amax / 127.0;
                var sum_g: f64 = 0.0;
                for (row, 0..) |v, i| {
                    const z: f32 = v / dx;
                    const z_clamped: f32 = clampF32(z, -127.0, 127.0);
                    const q: f32 = roundHalfEvenF32(z_clamped);
                    const in_range: f32 = if (@abs(z) <= 127.5) 1.0 else 0.0;
                    q_row[i] = q * dx;
                    if (ctx.rfs_a > 0.0) {
                        const x_norm: f32 = z - @floor(z);
                        const cs: f32 = fastCosPiNormPlusInt(x_norm, q, ctx.pi_f32);
                        const g: f32 = (1.0 - ctx.c * cs) / (1.0 + ctx.c * cs);
                        g_row[i] = g;
                        sum_g += @as(f64, g);
                    } else {
                        g_row[i] = in_range;
                    }
                }
                if (ctx.rfs_a > 0.0) {
                    const mean: f32 = @floatCast(sum_g / @as(f64, @floatFromInt(ctx.cols)));
                    const denom: f32 = @max(mean, QAD_RFS_MEAN_MIN);
                    for (0..ctx.cols) |i| {
                        const z: f32 = row[i] / dx;
                        const in_range: f32 = if (@abs(z) <= 127.5) 1.0 else 0.0;
                        g_row[i] = (g_row[i] / denom) * in_range;
                    }
                }
            }
        }
    };
    runParallelRows(
        rows,
        rows * cols,
        Ctx{
            .x_rot = x_rot,
            .cols = cols,
            .rfs_a = rfs_a,
            .c = @floatCast(@sqrt(2.0) * std.math.pi * rfs_a),
            .pi_f32 = @floatCast(std.math.pi),
            .out_q = out_q,
            .out_g = out_g,
        },
        work.run,
    );
}

/// Bit-exact forward-only counterpart to `rfsActPertokForward`: quantizes each
/// rotated activation row to symmetric int8 * `dx` without allocating or computing
/// the RFS cosine straight-through gain (`cos(pi * (x_norm + q))`).
pub fn rfsActPertokForwardNoGrad(
    x_rot: []const f32,
    rows: usize,
    cols: usize,
    out_q: []f32,
) !void {
    if (cols == 0 and rows != 0) return error.InvalidInputShape;
    if (x_rot.len != rows * cols or out_q.len != rows * cols) {
        return error.InvalidInputShape;
    }
    for (0..rows) |r| {
        const row = x_rot[r * cols ..][0..cols];
        const q_row = out_q[r * cols ..][0..cols];
        var amax_v: SimdVec8 = @splat(0.0);
        var ki: usize = 0;
        while (ki + 8 <= cols) : (ki += 8) {
            const vv: SimdVec8 = row[ki..][0..8].*;
            amax_v = @max(amax_v, @abs(vv));
        }
        var amax: f32 = @reduce(.Max, amax_v);
        while (ki < cols) : (ki += 1) amax = @max(amax, @abs(row[ki]));
        if (!std.math.isFinite(amax)) {
            @memset(q_row, std.math.nan(f32));
            continue;
        }
        amax = @max(amax, QAD_ACT_AMAX_MIN);
        const dx: f32 = amax / 127.0;
        for (row, 0..) |v, i| {
            const z: f32 = v / dx;
            const z_clamped: f32 = clampF32(z, -127.0, 127.0);
            q_row[i] = roundHalfEvenF32(z_clamped) * dx;
        }
    }
}

pub fn rfsActPertokBackward(grad_out: []const f32, g_saved: []const f32, out: []f32) !void {
    if (grad_out.len != g_saved.len or out.len != grad_out.len) return error.InvalidInputShape;
    for (grad_out, g_saved, out) |g, s, *o| o.* = g * s;
}

/// No-grad activation quantization path used by `forwardNoGrad`: returns
/// integer-valued `x_q` in f32 plus per-token `dx = max(amax, 1e-12) / 127`.
pub fn quantizeActivationPertokNoGrad(
    x_rot: []const f32,
    rows: usize,
    cols: usize,
    x_q_out: []f32,
    dx_out: []f32,
) !void {
    if (x_rot.len != rows * cols or x_q_out.len != rows * cols or dx_out.len != rows) {
        return error.InvalidInputShape;
    }
    const Ctx = struct {
        x_rot: []const f32,
        cols: usize,
        x_q_out: []f32,
        dx_out: []f32,
    };
    const work = struct {
        fn run(ctx: Ctx, r0: usize, r1: usize) void {
            for (r0..r1) |r| {
                const row = ctx.x_rot[r * ctx.cols ..][0..ctx.cols];
                const q_row = ctx.x_q_out[r * ctx.cols ..][0..ctx.cols];
                var amax_v: SimdVec8 = @splat(0.0);
                var ki: usize = 0;
                while (ki + 8 <= ctx.cols) : (ki += 8) {
                    const vv: SimdVec8 = row[ki..][0..8].*;
                    amax_v = @max(amax_v, @abs(vv));
                }
                var amax: f32 = @reduce(.Max, amax_v);
                while (ki < ctx.cols) : (ki += 1) amax = @max(amax, @abs(row[ki]));
                if (!std.math.isFinite(amax)) {
                    ctx.dx_out[r] = std.math.inf(f32);
                    for (q_row) |*q| q.* = std.math.nan(f32);
                    continue;
                }
                amax = @max(amax, QAD_ACT_AMAX_MIN);
                const dx: f32 = amax / 127.0;
                ctx.dx_out[r] = dx;
                for (row, 0..) |v, i| {
                    const z: f32 = v / dx;
                    q_row[i] = clampF32(roundHalfEvenF32(z), -127.0, 127.0);
                }
            }
        }
    };
    runParallelRows(rows, rows * cols, Ctx{ .x_rot = x_rot, .cols = cols, .x_q_out = x_q_out, .dx_out = dx_out }, work.run);
}

/// Unbiased per-row std with clamp(min=1e-6), matching
/// `w_f32.std(dim=1).clamp(min=1e-6)` in encode_v6 (Bessel correction, f64
/// accumulation, f32 result).
pub fn rowScaleInitInto(rows: usize, cols: usize, w: []const f32, out: []f32) !void {
    if (w.len != rows * cols or out.len != rows) return error.InvalidInputShape;
    if (cols == 0 and rows != 0) return error.InvalidInputShape;
    const min_scale: f32 = 1e-6;
    for (0..rows) |r| {
        const row = w[r * cols ..][0..cols];
        var mean: f64 = 0.0;
        for (row) |v| mean += @as(f64, v);
        mean /= @as(f64, @floatFromInt(cols));
        var sumsq: f64 = 0.0;
        for (row) |v| {
            const d: f64 = @as(f64, v) - mean;
            sumsq += d * d;
        }
        const variance: f64 = if (cols > 1) sumsq / @as(f64, @floatFromInt(cols - 1)) else 0.0;
        const std_f32: f32 = @floatCast(@sqrt(variance));
        out[r] = if (std.math.isFinite(std_f32)) @max(std_f32, min_scale) else std_f32;
    }
}

/// Per-tile RMS scale initialization matching `transform.block_rms`:
/// one RMS per `tile x tile` block (default 128x128), f64 accumulation, f32 result.
pub fn tileScaleInitInto(rows: usize, cols: usize, w: []const f32, tile: usize, out: []f32) !void {
    if (tile == 0 or rows == 0 or cols == 0 or rows % tile != 0 or cols % tile != 0) {
        return error.InvalidMatrixShape;
    }
    if (w.len != rows * cols) return error.InvalidInputShape;
    const rt = rows / tile;
    const ct = cols / tile;
    if (out.len != rt * ct) return error.InvalidInputShape;
    const n_elem: f64 = @floatFromInt(tile * tile);
    for (0..rt) |ri| {
        for (0..ct) |ci| {
            var sumsq: f64 = 0.0;
            for (0..tile) |rr| {
                const row = w[(ri * tile + rr) * cols + ci * tile ..][0..tile];
                for (row) |v| {
                    const vf: f64 = @floatCast(v);
                    sumsq += vf * vf;
                }
            }
            out[ri * ct + ci] = @floatCast(@sqrt(sumsq / n_elem));
        }
    }
}

pub fn tileScaleInit128Into(rows: usize, cols: usize, w: []const f32, out: []f32) !void {
    return tileScaleInitInto(rows, cols, w, ROT_TILE, out);
}

// Normative Hessian damping / solver-mode contracts shared by the v6.2 encoder
// and QAD scale-refinement paths.
pub const HESSIAN_DIAG_MEAN_MIN: f64 = 1e-6;
pub const HESSIAN_DAMP_LADDER = [_]f64{ 1.0, 2.0, 5.0, 10.0, 50.0, 200.0 };

fn nameHasSegment(name: []const u8, seg: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, name, pos, seg)) |at| {
        const before_ok = at == 0 or name[at - 1] == '.';
        const after = at + seg.len;
        const after_ok = after == name.len or name[after] == '.';
        if (before_ok and after_ok) return true;
        pos = at + 1;
    }
    return false;
}

/// Normative per-group Hessian damping schedule (hi2 spec §3.2).
pub fn dampingForName(name: []const u8) f32 {
    if (nameHasSegment(name, "down_proj") or nameHasSegment(name, "w2")) return 0.35;
    if (nameHasSegment(name, "gate_proj") or nameHasSegment(name, "up_proj") or
        nameHasSegment(name, "gate_up_proj") or nameHasSegment(name, "gate_up") or
        nameHasSegment(name, "w13"))
    {
        return 0.10;
    }
    return 0.05;
}

pub fn hessianDiagShift(diag_mean: f64, damp_frac: f64, mult: f64) f64 {
    return damp_frac * mult * @max(diag_mean, HESSIAN_DIAG_MEAN_MIN);
}

pub fn coldExpertThreshold(k: usize, min_expert_tokens: usize) usize {
    return @max(@max(@as(usize, 64), k), min_expert_tokens);
}

pub const SolverMode = enum {
    gptq,
    rtn,
    gptq_partial_guard,
    rtn_stability_guard,
    rtn_cold_expert,

    pub fn name(self: SolverMode) []const u8 {
        return switch (self) {
            .gptq => "gptq",
            .rtn => "rtn",
            .gptq_partial_guard => "gptq_partial_guard",
            .rtn_stability_guard => "rtn_stability_guard",
            .rtn_cold_expert => "rtn_cold_expert",
        };
    }
};

pub fn selectSolverMode(is_cold_expert: bool, stability_guard: bool, n_rev: usize, rows: usize) SolverMode {
    if (is_cold_expert) return .rtn_cold_expert;
    if (!stability_guard) return .gptq;
    if (rows > 0 and n_rev >= rows) return .rtn_stability_guard;
    if (n_rev > 0) return .gptq_partial_guard;
    return .gptq;
}

// ---------------------------------------------------------------------------
// LookupTable64FastV6Fn
// ---------------------------------------------------------------------------

pub const CB3_TABLE_LEN = 64;

pub fn lookupTable64Build(
    a_pos: []const f32,
    b_pos: []const f32,
    a_lo: []const f32,
    a_hi: []const f32,
    b_lo: []const f32,
    b_hi: []const f32,
    tab: *[CB3_TABLE_LEN]f32,
) !void {
    if (a_pos.len != 4 or b_pos.len != 4 or a_lo.len != 4 or a_hi.len != 4 or b_lo.len != 4 or b_hi.len != 4) {
        return error.InvalidCb3Shape;
    }
    var a_i: [4]f32 = undefined;
    var b_i: [4]f32 = undefined;
    for (0..4) |i| {
        a_i[i] = roundHalfEvenF32(clampF32(a_pos[i], a_lo[i], a_hi[i]));
        b_i[i] = roundHalfEvenF32(clampF32(b_pos[i], b_lo[i], b_hi[i]));
    }
    var a_full: [8]f32 = undefined;
    var b_full: [8]f32 = undefined;
    for (0..4) |i| {
        a_full[i] = -a_i[3 - i];
        a_full[4 + i] = a_i[i];
        b_full[i] = -b_i[3 - i];
        b_full[4 + i] = b_i[i];
    }
    for (0..8) |i| {
        for (0..8) |j| {
            tab[i * 8 + j] = a_full[i] + b_full[j];
        }
    }
}

pub fn lookupTable64Forward(
    a_pos: []const f32,
    b_pos: []const f32,
    a_lo: []const f32,
    a_hi: []const f32,
    b_lo: []const f32,
    b_hi: []const f32,
    idx6: []const u8,
    f_s: ?[]const i8,
    delta: f32,
    out: []f32,
) !void {
    if (idx6.len != out.len) return error.InvalidInputShape;
    if (f_s) |fs| {
        if (fs.len != idx6.len) return error.InvalidInputShape;
    }
    var tab: [CB3_TABLE_LEN]f32 = undefined;
    try lookupTable64Build(a_pos, b_pos, a_lo, a_hi, b_lo, b_hi, &tab);
    for (idx6, 0..) |idx, i| {
        if (idx >= CB3_TABLE_LEN) return error.InvalidIdx6;
        var wc: f32 = tab[idx];
        if (f_s) |fs| {
            if (delta > 0.0) {
                wc += @as(f32, @floatFromInt(fs[i])) * delta;
            }
        }
        out[i] = clampF32(wc, -127.0, 127.0);
    }
}

pub const LookupTableGrad = struct {
    a_pos: [4]f32,
    b_pos: [4]f32,
};

/// 256-stripe LUT backward reduction matching LookupTable64FastV6Fn.backward.
/// Note: Python's custom autograd Function does not differentiate the clamp in
/// forward; the incoming `grad_w` is reduced directly.
pub fn lookupTable64Backward(
    allocator: std.mem.Allocator,
    grad_w: []const f32,
    idx6: []const u8,
) !LookupTableGrad {
    if (grad_w.len != idx6.len) return error.InvalidInputShape;
    const buf = try allocator.alloc(f32, 256 * CB3_TABLE_LEN);
    defer allocator.free(buf);
    @memset(buf, 0.0);
    for (grad_w, idx6, 0..) |gw, idx, i| {
        if (idx >= CB3_TABLE_LEN) return error.InvalidIdx6;
        const stripe = i & 255;
        buf[stripe * CB3_TABLE_LEN + idx] += gw;
    }
    var g64: [CB3_TABLE_LEN]f32 = @splat(0.0);
    for (0..256) |s| {
        for (0..CB3_TABLE_LEN) |j| {
            g64[j] += buf[s * CB3_TABLE_LEN + j];
        }
    }
    var g_a_full: [8]f32 = @splat(0.0);
    var g_b_full: [8]f32 = @splat(0.0);
    for (0..8) |i| {
        for (0..8) |j| {
            const gij = g64[i * 8 + j];
            g_a_full[i] += gij;
            g_b_full[j] += gij;
        }
    }
    var ga: [4]f32 = undefined;
    var gb: [4]f32 = undefined;
    for (0..4) |k| {
        ga[k] = g_a_full[4 + k] - g_a_full[3 - k];
        gb[k] = g_b_full[4 + k] - g_b_full[3 - k];
    }
    return .{ .a_pos = ga, .b_pos = gb };
}

// ---------------------------------------------------------------------------
// V6 tensor views, shared decoder wrapper, p3sum idx6 extraction
// ---------------------------------------------------------------------------

pub const V6TensorView = struct {
    rows: usize,
    cols: usize,
    codes: []const u32,
    tile_off: []const u32,
    tile_code_id: []const u8,
    row_scale: []const f32,
    rot_in: u32 = ROT_TILE,
    rot_out: u32 = 1,
    outer_svh: bool = true,
    col_seed: u32 = kir.SEED_COL,
    row_seed: u32 = kir.SEED_ROW,
    col_off: u32 = 0,
    row_off: u32 = 0,
    cb3_a: ?[8]i8 = null,
    cb3_b: ?[8]i8 = null,
    blk_scale: ?[]const f16 = null,
    blk_k: u32 = 0,
};

pub fn validateTensorView(t: V6TensorView) !void {
    if (t.rows == 0 or t.rows % v6.TILE_H_V6 != 0 or t.cols == 0 or t.cols % v6.TILE_W_V6 != 0) {
        return error.InvalidMatrixShape;
    }
    if (t.row_scale.len != t.rows) return error.InvalidRowScale;
    if (t.rot_in != 128 and t.rot_in != 256 and t.rot_in != 512) return error.InvalidRotationTile;
    if (t.cols % t.rot_in != 0) return error.InvalidRotationLength;
    if (t.rot_out != 1 and t.rot_out != 128) return error.InvalidRotationTile;
    if (t.rot_out > 1 and t.rows % t.rot_out != 0) return error.InvalidRotationLength;
    const n_rt = t.rows / v6.TILE_H_V6;
    const n_kt = t.cols / v6.TILE_W_V6;
    const n_tiles = n_rt * n_kt;
    if (t.tile_code_id.len != n_tiles) return error.InvalidTensorLayout;
    if (t.tile_off.len != n_tiles + 1) return error.InvalidTensorLayout;
    if (t.tile_off[0] != 0 or t.tile_off[n_tiles] != t.codes.len) return error.InvalidTensorLayout;
    for (0..n_tiles) |i| {
        if (t.tile_off[i + 1] < t.tile_off[i]) return error.InvalidTensorLayout;
        const cid = t.tile_code_id[i];
        if (cid >= v6.CODES_V6.len) return error.UnknownHi2V6CodeId;
    }
    if (t.blk_scale) |bs| {
        if (t.blk_k == 0 or t.cols % t.blk_k != 0 or (t.blk_k % t.rot_in) != 0) {
            return error.InvalidHi2V6BlkScale;
        }
        const n_bk = t.cols / t.blk_k;
        if (bs.len != t.rows * n_bk) return error.LengthMismatch;
        for (bs) |v| {
            const f: f32 = @floatCast(v);
            if (!std.math.isFinite(f) or f <= 0.0) return error.InvalidHi2V6BlkScale;
        }
    } else if (t.blk_k != 0) {
        return error.InvalidHi2V6BlkScale;
    }
}

/// Shared decoder wrapper (`unpack_i8_stored_v6`, strict=True).
pub fn unpackI8StoredV6(allocator: std.mem.Allocator, t: V6TensorView) ![]i8 {
    try validateTensorView(t);
    const q = try v6.decodeTilesV6(
        allocator,
        t.codes,
        t.tile_off,
        t.tile_code_id,
        @intCast(t.rows),
        @intCast(t.cols),
        t.cb3_a,
        t.cb3_b,
        true,
    );
    return q;
}

pub const P3Idx6 = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    idx6: []u8,
    f_s: ?[]i8,
    delta: f64,

    pub fn deinit(self: *P3Idx6) void {
        self.allocator.free(self.idx6);
        if (self.f_s) |fs| self.allocator.free(fs);
        self.* = undefined;
    }
};

fn p3NeutralTables() struct { a_idx: [8]i8, a_zero: [8]i8 } {
    return .{
        .a_idx = .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .a_zero = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
    };
}

/// Extract `(idx6_u8, f_s_i8 | null, delta)` for uniform `u24_p3sum` tensors.
///
/// Uses the shared `v6.decodeTileV6` three times per tile with neutral CB3
/// tables: table=(idx,0) yields `ia + fine`, table=(0,idx) yields
/// `ib + fine`, and table=(0,0) yields `fine`. Therefore `ia = val1 - fine`,
/// `ib = val2 - fine`, `idx6 = (ia << 3) | ib`, and `f_s = fine / delta`.
/// This avoids duplicating bit-unpacking/mask arithmetic in this module.
pub fn extractP3Idx6FromTensor(allocator: std.mem.Allocator, t: V6TensorView) !?P3Idx6 {
    if (t.tile_code_id.len == 0) return null;
    var unique_cid: u8 = t.tile_code_id[0];
    for (t.tile_code_id) |cid| {
        if (cid != unique_cid) {
            unique_cid = 255;
            break;
        }
    }
    if (unique_cid == 255) return null;
    const spec = try v6.codeSpec(unique_cid);
    if (spec.fam != v6.FAM_U24_P3SUM) return null;
    if (t.rows == 0 or t.cols == 0 or t.rows % v6.TILE_H_V6 != 0 or t.cols % v6.TILE_W_V6 != 0) {
        return error.InvalidMatrixShape;
    }
    const n_rt = t.rows / v6.TILE_H_V6;
    const n_kt = t.cols / v6.TILE_W_V6;
    const n_tiles = n_rt * n_kt;
    const n_words: usize = spec.n_words;
    if (t.codes.len != n_tiles * n_words) return error.InvalidTensorLayout;

    const idx6 = try allocator.alloc(u8, t.rows * t.cols);
    errdefer allocator.free(idx6);
    const has_fs = spec.f_bits > 0;
    const f_s: ?[]i8 = if (has_fs) try allocator.alloc(i8, t.rows * t.cols) else null;
    errdefer if (f_s) |fs| allocator.free(fs);

    const tables = p3NeutralTables();
    const delta_i: i32 = spec.delta;
    var tile_a: [256]i8 = undefined;
    var tile_b: [256]i8 = undefined;
    var tile_f: [256]i8 = undefined;
    for (0..n_tiles) |tid| {
        const words = t.codes[tid * n_words ..][0..n_words];
        try v6.decodeTileV6(spec.code_id, words, tables.a_idx, tables.a_zero, false, &tile_a);
        try v6.decodeTileV6(spec.code_id, words, tables.a_zero, tables.a_idx, false, &tile_b);
        try v6.decodeTileV6(spec.code_id, words, tables.a_zero, tables.a_zero, false, &tile_f);
        const rt = tid / n_kt;
        const kt = tid % n_kt;
        for (0..256) |p| {
            const va: i32 = tile_a[p];
            const vb: i32 = tile_b[p];
            const vf: i32 = tile_f[p];
            const ia: i32 = va - vf;
            const ib: i32 = vb - vf;
            if (ia < 0 or ia > 7 or ib < 0 or ib > 7) return error.InvalidP3TableDecomposition;
            const rr = p / 16;
            const cc = p % 16;
            const out_idx = (rt * 16 + rr) * t.cols + (kt * 16 + cc);
            idx6[out_idx] = @intCast((ia << 3) | ib);
            if (f_s) |fs| {
                if (delta_i == 0) return error.InvalidP3Delta;
                if (@rem(vf, delta_i) != 0) return error.InvalidP3FineDecomposition;
                const fv: i32 = @divTrunc(vf, delta_i);
                if (fv < -128 or fv > 127) return error.InvalidP3FineDecomposition;
                fs[out_idx] = @intCast(fv);
            }
        }
    }
    return P3Idx6{
        .allocator = allocator,
        .rows = t.rows,
        .cols = t.cols,
        .idx6 = idx6,
        .f_s = f_s,
        .delta = @floatFromInt(spec.delta),
    };
}

// ---------------------------------------------------------------------------
// QuantizedLinearV6QAD
// ---------------------------------------------------------------------------

pub const Cb3Full = struct {
    a: [8]i8,
    b: [8]i8,
};

pub const OwnedV6Tensor = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    codes: []u32,
    tile_off: []u32,
    tile_code_id: []u8,
    row_scale: []f32,
    rot_in: u32,
    rot_out: u32,
    outer_svh: bool,
    col_seed: u32,
    row_seed: u32,
    col_off: u32,
    row_off: u32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    blk_scale: ?[]f16,
    blk_k: u32,

    pub fn deinit(self: *OwnedV6Tensor) void {
        self.allocator.free(self.codes);
        self.allocator.free(self.tile_off);
        self.allocator.free(self.tile_code_id);
        self.allocator.free(self.row_scale);
        if (self.blk_scale) |bs| self.allocator.free(bs);
        self.* = undefined;
    }

    pub fn view(self: *const OwnedV6Tensor) V6TensorView {
        return .{
            .rows = self.rows,
            .cols = self.cols,
            .codes = self.codes,
            .tile_off = self.tile_off,
            .tile_code_id = self.tile_code_id,
            .row_scale = self.row_scale,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .outer_svh = self.outer_svh,
            .col_seed = self.col_seed,
            .row_seed = self.row_seed,
            .col_off = self.col_off,
            .row_off = self.row_off,
            .cb3_a = self.cb3_a,
            .cb3_b = self.cb3_b,
            .blk_scale = self.blk_scale,
            .blk_k = self.blk_k,
        };
    }
};

pub const QadInitOptions = struct {
    rfs_a: f64 = QAD_RFS_A,
    tune_cb3: bool = true,
    /// Mirrors passing `work_dtype=f32` to QuantizedLinearV6QAD: non-p3sum
    /// weights are dequantized once into `w_eff`. When false, `q_i8` is kept
    /// and dequantized on demand (matching `work_dtype=None`).
    precache_weight_f32: bool = true,
};

pub const QadLinear = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    rot_in: u32,
    rot_out: u32,
    outer_svh: bool,
    col_seed: u32,
    row_seed: u32,
    col_off: u32,
    row_off: u32,
    rfs_a: f64,
    blk_k: u32,

    // Frozen base tensor slices (copied so the wrapper owns its lifetime).
    codes: []u32,
    tile_off: []u32,
    tile_code_id: []u8,
    base_blk_scale: ?[]f16,

    // Trainable QAD parameters.
    row_scale: []f32, // frozen in Python; kept for eff scale and updates
    scale_mult: []f32,

    idx6_u8: ?[]u8,
    f_s_i8: ?[]i8,
    p3_delta: f64,
    cb3_a_pos: ?[4]f32,
    cb3_b_pos: ?[4]f32,
    a_lo: ?[4]f32,
    a_hi: ?[4]f32,
    b_lo: ?[4]f32,
    b_hi: ?[4]f32,

    // Weight caches.
    q_i8: ?[]i8,
    w_eff: ?[]f32,
    gpu_weight: ?hi4_calib_accel.GpuWeightHandle = null,

    pub fn init(allocator: std.mem.Allocator, t: V6TensorView, opts: QadInitOptions) !QadLinear {
        try validateTensorView(t);
        const codes = try allocator.dupe(u32, t.codes);
        errdefer allocator.free(codes);
        const tile_off = try allocator.dupe(u32, t.tile_off);
        errdefer allocator.free(tile_off);
        const tile_code_id = try allocator.dupe(u8, t.tile_code_id);
        errdefer allocator.free(tile_code_id);
        const row_scale = try allocator.dupe(f32, t.row_scale);
        errdefer allocator.free(row_scale);
        const scale_mult = try allocator.alloc(f32, t.rows);
        errdefer allocator.free(scale_mult);
        @memset(scale_mult, 1.0);
        const base_blk_scale: ?[]f16 = if (t.blk_scale) |bs| try allocator.dupe(f16, bs) else null;
        errdefer if (base_blk_scale) |bs| allocator.free(bs);

        var self = QadLinear{
            .allocator = allocator,
            .rows = t.rows,
            .cols = t.cols,
            .rot_in = t.rot_in,
            .rot_out = t.rot_out,
            .outer_svh = t.outer_svh,
            .col_seed = t.col_seed,
            .row_seed = t.row_seed,
            .col_off = t.col_off,
            .row_off = t.row_off,
            .rfs_a = opts.rfs_a,
            .blk_k = t.blk_k,
            .codes = codes,
            .tile_off = tile_off,
            .tile_code_id = tile_code_id,
            .base_blk_scale = base_blk_scale,
            .row_scale = row_scale,
            .scale_mult = scale_mult,
            .idx6_u8 = null,
            .f_s_i8 = null,
            .p3_delta = 0.0,
            .cb3_a_pos = null,
            .cb3_b_pos = null,
            .a_lo = null,
            .a_hi = null,
            .b_lo = null,
            .b_hi = null,
            .q_i8 = null,
            .w_eff = null,
        };
        errdefer self.deinit();

        var p3: ?P3Idx6 = null;
        if (opts.tune_cb3) {
            p3 = try extractP3Idx6FromTensor(allocator, t);
        }
        if (p3) |*p| {
            const owned = p.*;
            p.* = undefined;
            self.idx6_u8 = owned.idx6;
            self.f_s_i8 = owned.f_s;
            self.p3_delta = owned.delta;
            errdefer {
                if (self.f_s_i8) |fs| allocator.free(fs);
                allocator.free(self.idx6_u8.?);
                self.idx6_u8 = null;
                self.f_s_i8 = null;
            }
            const cid = t.tile_code_id[0];
            const spec = try v6.codeSpec(cid);
            var init_a: [4]f32 = undefined;
            var init_b: [4]f32 = undefined;
            if (t.cb3_a) |ca| {
                for (0..4) |i| init_a[i] = @floatFromInt(ca[4 + i]);
            } else {
                const tbl = v6.scaleCb3Table(v6.DEFAULT_CB3_A, spec.cb_pct);
                for (0..4) |i| init_a[i] = @floatFromInt(tbl[4 + i]);
            }
            if (t.cb3_b) |cb| {
                for (0..4) |i| init_b[i] = @floatFromInt(cb[4 + i]);
            } else {
                const tbl = v6.scaleCb3Table(v6.DEFAULT_CB3_B, spec.cb_pct);
                for (0..4) |i| init_b[i] = @floatFromInt(tbl[4 + i]);
            }
            var a_lo: [4]f32 = undefined;
            var a_hi: [4]f32 = undefined;
            var b_lo: [4]f32 = undefined;
            var b_hi: [4]f32 = undefined;
            for (0..4) |i| {
                a_lo[i] = @max(init_a[i] - QAD_CB3_BOUND_DELTA, QAD_CB3_A_FLOOR);
                a_hi[i] = @min(init_a[i] + QAD_CB3_BOUND_DELTA, QAD_CB3_A_CEIL);
                b_lo[i] = @max(init_b[i] - QAD_CB3_BOUND_DELTA, QAD_CB3_B_FLOOR);
                b_hi[i] = @min(init_b[i] + QAD_CB3_BOUND_DELTA, QAD_CB3_B_CEIL);
            }
            self.cb3_a_pos = init_a;
            self.cb3_b_pos = init_b;
            self.a_lo = a_lo;
            self.a_hi = a_hi;
            self.b_lo = b_lo;
            self.b_hi = b_hi;
        } else {
            const q = try unpackI8StoredV6(allocator, t);
            if (opts.precache_weight_f32) {
                defer allocator.free(q);
                const w = try allocator.alloc(f32, t.rows * t.cols);
                errdefer allocator.free(w);
                for (0..t.rows) |r| {
                    for (0..t.cols) |k| {
                        var v: f32 = @floatFromInt(q[r * t.cols + k]);
                        if (self.base_blk_scale) |bs| {
                            const n_bk = t.cols / t.blk_k;
                            const bk: f32 = @floatCast(bs[r * n_bk + k / t.blk_k]);
                            v *= bk;
                        }
                        w[r * t.cols + k] = v;
                    }
                }
                self.w_eff = w;
            } else {
                self.q_i8 = q;
            }
        }
        return self;
    }

    pub fn deinit(self: *QadLinear) void {
        if (self.gpu_weight) |gw| {
            hi4_calib_accel.freeWeight(gw);
            self.gpu_weight = null;
        }
        self.allocator.free(self.codes);
        self.allocator.free(self.tile_off);
        self.allocator.free(self.tile_code_id);
        if (self.base_blk_scale) |bs| self.allocator.free(bs);
        self.allocator.free(self.row_scale);
        self.allocator.free(self.scale_mult);
        if (self.idx6_u8) |s| self.allocator.free(s);
        if (self.f_s_i8) |s| self.allocator.free(s);
        if (self.q_i8) |s| self.allocator.free(s);
        if (self.w_eff) |s| self.allocator.free(s);
        self.* = undefined;
    }

    /// Matches `_free_weight_buffers`: drop dequantized weight caches only.
    pub fn freeWeightBuffers(self: *QadLinear) void {
        if (self.gpu_weight) |gw| {
            hi4_calib_accel.freeWeight(gw);
            self.gpu_weight = null;
        }
        if (self.q_i8) |q| self.allocator.free(q);
        if (self.w_eff) |w| self.allocator.free(w);
        self.q_i8 = null;
        self.w_eff = null;
    }

    /// Pin immutable `w_eff` in VRAM (via `gpu_hint` striping) when cb3 is frozen.
    pub fn cacheWeightOnGpu(self: *QadLinear, gpu_hint: usize) void {
        if (self.idx6_u8 != null or self.w_eff == null or self.gpu_weight != null) return;
        self.gpu_weight = hi4_calib_accel.uploadWeight(self.w_eff.?, self.rows, self.cols, gpu_hint);
    }

    pub fn blkScaleAt(self: *const QadLinear, r: usize, k: usize) f32 {
        const bs = self.base_blk_scale orelse return 1.0;
        const n_bk = self.cols / self.blk_k;
        return @floatCast(bs[r * n_bk + k / self.blk_k]);
    }

    /// True when every tile uses the plain8 codec (id 23).
    pub fn isAllPlain8(self: *const QadLinear) bool {
        if (self.tile_code_id.len == 0) return false;
        for (self.tile_code_id) |cid| {
            if (cid != v6.PLAIN8_CODE_ID) return false;
        }
        return true;
    }

    /// Copy effective frozen weight (int8 code * optional blk_scale) into `out`
    /// as f32. Matches `_effective_frozen_weight`.
    pub fn copyEffectiveWeightInto(self: *const QadLinear, out: []f32) !void {
        if (out.len != self.rows * self.cols) return error.InvalidInputShape;
        if (self.w_eff) |w| {
            @memcpy(out, w);
            return;
        }
        const q = self.q_i8 orelse return error.WeightBuffersFreed;
        for (0..self.rows) |r| {
            for (0..self.cols) |k| {
                var v: f32 = @floatFromInt(q[r * self.cols + k]);
                if (self.base_blk_scale != null) v *= self.blkScaleAt(r, k);
                out[r * self.cols + k] = v;
            }
        }
    }

    /// Build current effective weight matrix [rows, cols] including LUT and
    /// blk_scale (for LUT path) or frozen weight (for non-LUT path).
    pub fn buildEffectiveWeight(self: *const QadLinear, out: []f32) !void {
        if (out.len != self.rows * self.cols) return error.InvalidInputShape;
        if (self.idx6_u8 != null and self.cb3_a_pos != null and self.cb3_b_pos != null) {
            try lookupTable64Forward(
                &self.cb3_a_pos.?,
                &self.cb3_b_pos.?,
                &self.a_lo.?,
                &self.a_hi.?,
                &self.b_lo.?,
                &self.b_hi.?,
                self.idx6_u8.?,
                self.f_s_i8,
                @floatCast(self.p3_delta),
                out,
            );
            if (self.base_blk_scale != null) {
                for (0..self.rows) |r| {
                    for (0..self.cols) |k| {
                        out[r * self.cols + k] *= self.blkScaleAt(r, k);
                    }
                }
            }
        } else {
            try self.copyEffectiveWeightInto(out);
        }
    }

    pub fn clampParams(self: *QadLinear) void {
        for (self.scale_mult) |*v| v.* = clampF32(v.*, QAD_SCALE_MIN, QAD_SCALE_MAX);
        if (self.cb3_a_pos != null and self.a_lo != null and self.a_hi != null) {
            for (0..4) |i| {
                self.cb3_a_pos.?[i] = clampF32(self.cb3_a_pos.?[i], self.a_lo.?[i], self.a_hi.?[i]);
            }
        }
        if (self.cb3_b_pos != null and self.b_lo != null and self.b_hi != null) {
            for (0..4) |i| {
                self.cb3_b_pos.?[i] = clampF32(self.cb3_b_pos.?[i], self.b_lo.?[i], self.b_hi.?[i]);
            }
        }
    }

    pub fn currentCb3Full(self: *const QadLinear) ?Cb3Full {
        if (self.cb3_a_pos == null or self.cb3_b_pos == null or
            self.a_lo == null or self.a_hi == null or self.b_lo == null or self.b_hi == null)
        {
            return null;
        }
        var a_pos_i: [4]i8 = undefined;
        var b_pos_i: [4]i8 = undefined;
        for (0..4) |i| {
            const av = roundHalfEvenF32(clampF32(self.cb3_a_pos.?[i], self.a_lo.?[i], self.a_hi.?[i]));
            const bv = roundHalfEvenF32(clampF32(self.cb3_b_pos.?[i], self.b_lo.?[i], self.b_hi.?[i]));
            a_pos_i[i] = @intFromFloat(av);
            b_pos_i[i] = @intFromFloat(bv);
        }
        var full: Cb3Full = undefined;
        for (0..4) |i| {
            full.a[i] = -a_pos_i[3 - i];
            full.a[4 + i] = a_pos_i[i];
            full.b[i] = -b_pos_i[3 - i];
            full.b[4 + i] = b_pos_i[i];
        }
        return full;
    }

    pub fn toUpdatedTensor(self: *const QadLinear, allocator: std.mem.Allocator) !OwnedV6Tensor {
        const codes = try allocator.dupe(u32, self.codes);
        errdefer allocator.free(codes);
        const tile_off = try allocator.dupe(u32, self.tile_off);
        errdefer allocator.free(tile_off);
        const tile_ids = try allocator.dupe(u8, self.tile_code_id);
        errdefer allocator.free(tile_ids);
        const new_rs = try allocator.alloc(f32, self.rows);
        errdefer allocator.free(new_rs);
        for (0..self.rows) |r| new_rs[r] = self.row_scale[r] * self.scale_mult[r];
        const blk_copy: ?[]f16 = if (self.base_blk_scale) |bs| try allocator.dupe(f16, bs) else null;
        errdefer if (blk_copy) |bs| allocator.free(bs);
        const cb = self.currentCb3Full();
        return OwnedV6Tensor{
            .allocator = allocator,
            .rows = self.rows,
            .cols = self.cols,
            .codes = codes,
            .tile_off = tile_off,
            .tile_code_id = tile_ids,
            .row_scale = new_rs,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .outer_svh = self.outer_svh,
            .col_seed = self.col_seed,
            .row_seed = self.row_seed,
            .col_off = self.col_off,
            .row_off = self.row_off,
            .cb3_a = if (cb) |c| c.a else null,
            .cb3_b = if (cb) |c| c.b else null,
            .blk_scale = blk_copy,
            .blk_k = self.blk_k,
        };
    }

    pub fn bitstreamChecksum(self: *const QadLinear) i64 {
        var sum: i64 = 0;
        for (self.codes) |w| {
            const s: i32 = @bitCast(w);
            sum +%= s;
        }
        return sum;
    }

    /// No-grad forward matching `QuantizedLinearV6QAD.forward` under `no_grad`.
    pub fn forwardNoGrad(self: *const QadLinear, allocator: std.mem.Allocator, x: []const f32, tokens: usize) ![]f32 {
        if (x.len != tokens * self.cols) return error.InvalidInputShape;
        const n = tokens * self.cols;
        const x_rot = try allocator.alloc(f32, n);
        defer allocator.free(x_rot);
        @memcpy(x_rot, x);
        try rotActivationInPlace(x_rot, tokens, self.cols, self.col_seed, self.col_off, self.rot_in);

        const x_q = try allocator.alloc(f32, n);
        defer allocator.free(x_q);
        const dx = try allocator.alloc(f32, tokens);
        defer allocator.free(dx);
        try quantizeActivationPertokNoGrad(x_rot, tokens, self.cols, x_q, dx);

        const owns_w = !(self.idx6_u8 == null and self.w_eff != null);
        const w_q: []f32 = if (owns_w) blk: {
            const buf = try allocator.alloc(f32, self.rows * self.cols);
            errdefer allocator.free(buf);
            try self.buildEffectiveWeight(buf);
            break :blk buf;
        } else self.w_eff.?;
        defer if (owns_w) allocator.free(w_q);

        const y_raw = try allocator.alloc(f32, tokens * self.rows);
        defer allocator.free(y_raw);
        var used_gpu = false;
        if (!owns_w) {
            if (self.gpu_weight) |gw| {
                used_gpu = hi4_calib_accel.gemmF32ResidentB(
                    x_q,
                    gw,
                    y_raw,
                    tokens,
                    self.rows,
                    self.cols,
                    .{ .transpose_right = true },
                ) catch false;
            }
        }
        if (!used_gpu) {
            used_gpu = hi4_calib_accel.gemmF32Auto(
                x_q,
                w_q,
                y_raw,
                tokens,
                self.rows,
                self.cols,
                .{ .transpose_right = true },
            ) catch false;
        }
        if (used_gpu) {
            for (0..tokens) |t| {
                const dxt = dx[t];
                const row = y_raw[t * self.rows ..][0..self.rows];
                for (row) |*v| v.* *= dxt;
            }
        } else {
            simdGemmTransposeRightRange(x_q, w_q, y_raw, dx, tokens, self.rows, self.cols, 0, self.rows);
        }

        const eff_buf = try allocator.alloc(f32, self.rows);
        defer allocator.free(eff_buf);
        for (0..self.rows) |r| eff_buf[r] = self.row_scale[r] * self.scale_mult[r];

        const out = try allocator.alloc(f32, tokens * self.rows);
        errdefer allocator.free(out);
        const EffMul = struct {
            fn mulRange(src_slice: []const f32, dst_slice: []f32, eff: []const f32, rows: usize, t0: usize, t1: usize) void {
                for (t0..t1) |t| {
                    const srow = src_slice[t * rows ..][0..rows];
                    const drow = dst_slice[t * rows ..][0..rows];
                    var r: usize = 0;
                    while (r + 8 <= rows) : (r += 8) {
                        const sv: SimdVec8 = srow[r..][0..8].*;
                        const ev: SimdVec8 = eff[r..][0..8].*;
                        drow[r..][0..8].* = sv * ev;
                    }
                    while (r < rows) : (r += 1) drow[r] = srow[r] * eff[r];
                }
            }
        };
        if (self.outer_svh) {
            @memcpy(out, y_raw);
            if (self.rot_out > 1) {
                try unrotOutputInPlace(out, tokens, self.rows, self.row_seed, self.row_off, self.rot_out);
            }
            const Ctx = struct { dst: []f32, eff: []const f32, rows: usize };
            const work = struct {
                fn run(c: Ctx, t0: usize, t1: usize) void {
                    EffMul.mulRange(c.dst, c.dst, c.eff, c.rows, t0, t1);
                }
            };
            runParallelRows(tokens, tokens * self.rows, Ctx{ .dst = out, .eff = eff_buf, .rows = self.rows }, work.run);
        } else {
            const Ctx = struct { src: []const f32, dst: []f32, eff: []const f32, rows: usize };
            const work = struct {
                fn run(c: Ctx, t0: usize, t1: usize) void {
                    EffMul.mulRange(c.src, c.dst, c.eff, c.rows, t0, t1);
                }
            };
            runParallelRows(tokens, tokens * self.rows, Ctx{ .src = y_raw, .dst = out, .eff = eff_buf, .rows = self.rows }, work.run);
            if (self.rot_out > 1) {
                try unrotOutputInPlace(out, tokens, self.rows, self.row_seed, self.row_off, self.rot_out);
            }
        }
        return out;
    }

    /// Forward with autograd cache matching `forward` under grad enabled.
    pub fn forwardGrad(self: *const QadLinear, allocator: std.mem.Allocator, x: []const f32, tokens: usize) !QadForwardResult {
        if (x.len != tokens * self.cols) return error.InvalidInputShape;
        const n = tokens * self.cols;
        const x_rot = try allocator.alloc(f32, n);
        defer allocator.free(x_rot);
        @memcpy(x_rot, x);
        try rotActivationInPlace(x_rot, tokens, self.cols, self.col_seed, self.col_off, self.rot_in);

        const x_q = try allocator.alloc(f32, n);
        errdefer allocator.free(x_q);
        const g_saved = try allocator.alloc(f32, n);
        errdefer allocator.free(g_saved);
        try rfsActPertokForward(x_rot, tokens, self.cols, self.rfs_a, x_q, g_saved);

        const owns_w = !(self.idx6_u8 == null and self.w_eff != null);
        const w_q: []f32 = if (owns_w) blk: {
            const buf = try allocator.alloc(f32, self.rows * self.cols);
            errdefer allocator.free(buf);
            try self.buildEffectiveWeight(buf);
            break :blk buf;
        } else self.w_eff.?;
        errdefer if (owns_w) allocator.free(w_q);

        const y_raw = try allocator.alloc(f32, tokens * self.rows);
        errdefer allocator.free(y_raw);
        var used_gpu = false;
        if (!owns_w) {
            if (self.gpu_weight) |gw| {
                used_gpu = hi4_calib_accel.gemmF32ResidentB(
                    x_q,
                    gw,
                    y_raw,
                    tokens,
                    self.rows,
                    self.cols,
                    .{ .transpose_right = true },
                ) catch false;
            }
        }
        if (!used_gpu) {
            used_gpu = hi4_calib_accel.gemmF32Auto(
                x_q,
                w_q,
                y_raw,
                tokens,
                self.rows,
                self.cols,
                .{ .transpose_right = true },
            ) catch false;
        }
        if (!used_gpu) {
            simdGemmTransposeRightRange(x_q, w_q, y_raw, null, tokens, self.rows, self.cols, 0, self.rows);
        }

        // y_pre_scale is the value entering the eff_scale multiply in
        // outer_svh mode, and the raw (unrotated) value in !outer_svh mode.
        const y_pre = try allocator.alloc(f32, tokens * self.rows);
        errdefer allocator.free(y_pre);
        @memcpy(y_pre, y_raw);
        if (self.outer_svh and self.rot_out > 1) {
            try unrotOutputInPlace(y_pre, tokens, self.rows, self.row_seed, self.row_off, self.rot_out);
        }
        const eff_buf = try allocator.alloc(f32, self.rows);
        defer allocator.free(eff_buf);
        for (0..self.rows) |r| eff_buf[r] = self.row_scale[r] * self.scale_mult[r];

        const out = try allocator.alloc(f32, tokens * self.rows);
        errdefer allocator.free(out);
        const Ctx = struct { y_pre: []const f32, out: []f32, eff: []const f32, rows: usize };
        const work = struct {
            fn run(c: Ctx, t0: usize, t1: usize) void {
                for (t0..t1) |t| {
                    const yrow = c.y_pre[t * c.rows ..][0..c.rows];
                    const orow = c.out[t * c.rows ..][0..c.rows];
                    var r: usize = 0;
                    while (r + 8 <= c.rows) : (r += 8) {
                        const yv: SimdVec8 = yrow[r..][0..8].*;
                        const ev: SimdVec8 = c.eff[r..][0..8].*;
                        orow[r..][0..8].* = yv * ev;
                    }
                    while (r < c.rows) : (r += 1) orow[r] = yrow[r] * c.eff[r];
                }
            }
        };
        runParallelRows(tokens, tokens * self.rows, Ctx{ .y_pre = y_pre, .out = out, .eff = eff_buf, .rows = self.rows }, work.run);
        if (!self.outer_svh and self.rot_out > 1) {
            try unrotOutputInPlace(out, tokens, self.rows, self.row_seed, self.row_off, self.rot_out);
        }
        allocator.free(y_raw);

        return QadForwardResult{
            .out = out,
            .cache = QadForwardCache{
                .allocator = allocator,
                .tokens = tokens,
                .rows = self.rows,
                .cols = self.cols,
                .x_q = x_q,
                .g_saved = g_saved,
                .w_q = w_q,
                .owns_w_q = owns_w,
                .y_pre_scale = y_pre,
            },
        };
    }

    /// Backward matching torch autograd for `forwardGrad`.
    /// `grads.scale_mult` and optional cb3 arrays are accumulated (`+=`).
    /// `grads.grad_x` (when provided) is overwritten with dL/dx.
    pub fn backward(
        self: *const QadLinear,
        result: *const QadForwardResult,
        grad_out: []const f32,
        grads: *QadLinearGrads,
    ) !void {
        const cache = &result.cache;
        const tokens = cache.tokens;
        if (grad_out.len != tokens * self.rows) return error.InvalidInputShape;
        if (grads.scale_mult.len != self.rows) return error.InvalidGradShape;
        if (grads.cb3_a_pos != null or grads.cb3_b_pos != null) {
            if (self.idx6_u8 == null or self.cb3_a_pos == null or self.cb3_b_pos == null) {
                return error.InvalidGradTarget;
            }
        }
        if (grads.grad_x) |gx| {
            if (gx.len != tokens * self.cols) return error.InvalidGradShape;
        }
        const allocator = cache.allocator;
        const grad_raw = try allocator.alloc(f32, tokens * self.rows);
        defer allocator.free(grad_raw);
        const grad_eff = try allocator.alloc(f32, self.rows);
        defer allocator.free(grad_eff);
        @memset(grad_eff, 0.0);

        const eff_buf = try allocator.alloc(f32, self.rows);
        defer allocator.free(eff_buf);
        for (0..self.rows) |r| eff_buf[r] = self.row_scale[r] * self.scale_mult[r];

        if (self.outer_svh) {
            accumScaleAndGradRaw(grad_out, cache.y_pre_scale, eff_buf, grad_eff, grad_raw, tokens, self.rows);
            if (self.rot_out > 1) {
                try unrotOutputBackwardInPlace(grad_raw, tokens, self.rows, self.row_seed, self.row_off, self.rot_out);
            }
        } else {
            @memcpy(grad_raw, grad_out);
            if (self.rot_out > 1) {
                try unrotOutputBackwardInPlace(grad_raw, tokens, self.rows, self.row_seed, self.row_off, self.rot_out);
            }
            accumScaleAndGradRaw(grad_raw, cache.y_pre_scale, eff_buf, grad_eff, grad_raw, tokens, self.rows);
        }

        for (0..self.rows) |r| {
            grads.scale_mult[r] += grad_eff[r] * self.row_scale[r];
        }

        if (self.idx6_u8 != null and (grads.cb3_a_pos != null or grads.cb3_b_pos != null)) {
            const grad_w = try allocator.alloc(f32, self.rows * self.cols);
            defer allocator.free(grad_w);
            @memset(grad_w, 0.0);
            const used_dw_gpu = hi4_calib_accel.gemmF32Auto(
                grad_raw,
                cache.x_q,
                grad_w,
                self.rows,
                self.cols,
                tokens,
                .{ .transpose_left = true },
            ) catch false;
            if (!used_dw_gpu) {
                // Discard any partial GPU result before the CPU accumulation.
                @memset(grad_w, 0.0);
                simdAccumGradW(grad_raw, cache.x_q, grad_w, tokens, self.rows, self.cols);
            }
            if (self.base_blk_scale != null) {
                for (0..self.rows) |r| {
                    for (0..self.cols) |k| {
                        grad_w[r * self.cols + k] *= self.blkScaleAt(r, k);
                    }
                }
            }
            const lg = try lookupTable64Backward(allocator, grad_w, self.idx6_u8.?);
            if (grads.cb3_a_pos) |ga| {
                for (0..4) |i| ga[i] += lg.a_pos[i];
            }
            if (grads.cb3_b_pos) |gb| {
                for (0..4) |i| gb[i] += lg.b_pos[i];
            }
        }

        if (grads.grad_x) |grad_x| {
            @memset(grad_x, 0.0);
            var used_dx_gpu = false;
            if (self.idx6_u8 == null and !cache.owns_w_q) {
                if (self.gpu_weight) |gw| {
                    used_dx_gpu = hi4_calib_accel.gemmF32ResidentB(
                        grad_raw,
                        gw,
                        grad_x,
                        tokens,
                        self.cols,
                        self.rows,
                        .{},
                    ) catch false;
                }
            }
            if (!used_dx_gpu) {
                used_dx_gpu = hi4_calib_accel.gemmF32Auto(
                    grad_raw,
                    cache.w_q,
                    grad_x,
                    tokens,
                    self.cols,
                    self.rows,
                    .{},
                ) catch false;
            }
            if (!used_dx_gpu) {
                // Discard any partial GPU result before the CPU accumulation.
                @memset(grad_x, 0.0);
                simdAccumGradX(grad_raw, cache.w_q, grad_x, tokens, self.rows, self.cols);
            }
            for (0..tokens * self.cols) |i| grad_x[i] *= cache.g_saved[i];
            try rotActivationBackwardInPlace(grad_x, tokens, self.cols, self.col_seed, self.col_off, self.rot_in);
        }
    }
};

const SimdVec8 = @Vector(8, f32);

fn accumScaleAndGradRawRange(
    grad_in: []const f32,
    y_pre_scale: []const f32,
    eff_buf: []const f32,
    grad_eff: []f32,
    grad_raw: []f32,
    tokens: usize,
    rows: usize,
    r0: usize,
    r1: usize,
) void {
    for (0..tokens) |t| {
        const gi = grad_in[t * rows ..][0..rows];
        const yrow = y_pre_scale[t * rows ..][0..rows];
        const gr = grad_raw[t * rows ..][0..rows];
        var r: usize = r0;
        while (r + 8 <= r1) : (r += 8) {
            const gv: SimdVec8 = gi[r..][0..8].*;
            const yv: SimdVec8 = yrow[r..][0..8].*;
            const ev: SimdVec8 = eff_buf[r..][0..8].*;
            const ge_v: SimdVec8 = grad_eff[r..][0..8].*;
            grad_eff[r..][0..8].* = @mulAdd(SimdVec8, gv, yv, ge_v);
            gr[r..][0..8].* = gv * ev;
        }
        while (r < r1) : (r += 1) {
            const g = gi[r];
            grad_eff[r] += g * yrow[r];
            gr[r] = g * eff_buf[r];
        }
    }
}

fn accumScaleAndGradRaw(
    grad_in: []const f32,
    y_pre_scale: []const f32,
    eff_buf: []const f32,
    grad_eff: []f32,
    grad_raw: []f32,
    tokens: usize,
    rows: usize,
) void {
    if (tokens * rows < 1_048_576 or rows < 64) {
        accumScaleAndGradRawRange(grad_in, y_pre_scale, eff_buf, grad_eff, grad_raw, tokens, rows, 0, rows);
        return;
    }
    const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
    const n_blocks = (rows + 7) / 8;
    const n_workers = @min(cpu_n, n_blocks);
    if (n_workers <= 1) {
        accumScaleAndGradRawRange(grad_in, y_pre_scale, eff_buf, grad_eff, grad_raw, tokens, rows, 0, rows);
        return;
    }
    const State = struct {
        grad_in: []const f32,
        y_pre_scale: []const f32,
        eff_buf: []const f32,
        grad_eff: []f32,
        grad_raw: []f32,
        tokens: usize,
        rows: usize,
        n_blocks: usize,
        fn dispatch(raw: *anyopaque, wi: usize, total: usize) void {
            const st: *@This() = @ptrCast(@alignCast(raw));
            const blocks_per_worker = (st.n_blocks + total - 1) / total;
            const chunk = blocks_per_worker * 8;
            const r0 = wi * chunk;
            if (r0 >= st.rows) return;
            const r1 = @min(st.rows, r0 + chunk);
            accumScaleAndGradRawRange(st.grad_in, st.y_pre_scale, st.eff_buf, st.grad_eff, st.grad_raw, st.tokens, st.rows, r0, r1);
        }
    };
    var st = State{
        .grad_in = grad_in,
        .y_pre_scale = y_pre_scale,
        .eff_buf = eff_buf,
        .grad_eff = grad_eff,
        .grad_raw = grad_raw,
        .tokens = tokens,
        .rows = rows,
        .n_blocks = n_blocks,
    };
    qad_pool.parallelDispatch(n_workers, &st, State.dispatch);
}

pub fn simdGemmTransposeRightRange(
    x: []const f32,
    w: []const f32,
    out: []f32,
    dx_opt: ?[]const f32,
    tokens: usize,
    rows: usize,
    cols: usize,
    r0: usize,
    r1: usize,
) void {
    var t: usize = 0;
    while (t + 4 <= tokens) : (t += 4) {
        const x0 = x[(t + 0) * cols ..][0..cols];
        const x1 = x[(t + 1) * cols ..][0..cols];
        const x2 = x[(t + 2) * cols ..][0..cols];
        const x3 = x[(t + 3) * cols ..][0..cols];
        const d0: f32 = if (dx_opt) |d| d[t + 0] else 1.0;
        const d1: f32 = if (dx_opt) |d| d[t + 1] else 1.0;
        const d2: f32 = if (dx_opt) |d| d[t + 2] else 1.0;
        const d3: f32 = if (dx_opt) |d| d[t + 3] else 1.0;
        for (r0..r1) |r| {
            const wrow = w[r * cols ..][0..cols];
            var acc0: SimdVec8 = @splat(0.0);
            var acc1: SimdVec8 = @splat(0.0);
            var acc2: SimdVec8 = @splat(0.0);
            var acc3: SimdVec8 = @splat(0.0);
            var k: usize = 0;
            while (k + 8 <= cols) : (k += 8) {
                const wv: SimdVec8 = wrow[k..][0..8].*;
                acc0 = @mulAdd(SimdVec8, x0[k..][0..8].*, wv, acc0);
                acc1 = @mulAdd(SimdVec8, x1[k..][0..8].*, wv, acc1);
                acc2 = @mulAdd(SimdVec8, x2[k..][0..8].*, wv, acc2);
                acc3 = @mulAdd(SimdVec8, x3[k..][0..8].*, wv, acc3);
            }
            var s0: f32 = @reduce(.Add, acc0);
            var s1: f32 = @reduce(.Add, acc1);
            var s2: f32 = @reduce(.Add, acc2);
            var s3: f32 = @reduce(.Add, acc3);
            while (k < cols) : (k += 1) {
                const wk = wrow[k];
                s0 += x0[k] * wk;
                s1 += x1[k] * wk;
                s2 += x2[k] * wk;
                s3 += x3[k] * wk;
            }
            out[(t + 0) * rows + r] = s0 * d0;
            out[(t + 1) * rows + r] = s1 * d1;
            out[(t + 2) * rows + r] = s2 * d2;
            out[(t + 3) * rows + r] = s3 * d3;
        }
    }
    while (t < tokens) : (t += 1) {
        const xt = x[t * cols ..][0..cols];
        const dt: f32 = if (dx_opt) |d| d[t] else 1.0;
        for (r0..r1) |r| {
            const wrow = w[r * cols ..][0..cols];
            var acc: SimdVec8 = @splat(0.0);
            var k: usize = 0;
            while (k + 8 <= cols) : (k += 8) {
                acc = @mulAdd(SimdVec8, xt[k..][0..8].*, wrow[k..][0..8].*, acc);
            }
            var s: f32 = @reduce(.Add, acc);
            while (k < cols) : (k += 1) s += xt[k] * wrow[k];
            out[t * rows + r] = s * dt;
        }
    }
}

fn simdAccumGradW(
    grad_raw: []const f32,
    x_q: []const f32,
    grad_w: []f32,
    tokens: usize,
    rows: usize,
    cols: usize,
) void {
    var t: usize = 0;
    while (t + 4 <= tokens) : (t += 4) {
        const x0 = x_q[(t + 0) * cols ..][0..cols];
        const x1 = x_q[(t + 1) * cols ..][0..cols];
        const x2 = x_q[(t + 2) * cols ..][0..cols];
        const x3 = x_q[(t + 3) * cols ..][0..cols];
        for (0..rows) |r| {
            const g0 = grad_raw[(t + 0) * rows + r];
            const g1 = grad_raw[(t + 1) * rows + r];
            const g2 = grad_raw[(t + 2) * rows + r];
            const g3 = grad_raw[(t + 3) * rows + r];
            if (g0 == 0.0 and g1 == 0.0 and g2 == 0.0 and g3 == 0.0) continue;
            const gv0: SimdVec8 = @splat(g0);
            const gv1: SimdVec8 = @splat(g1);
            const gv2: SimdVec8 = @splat(g2);
            const gv3: SimdVec8 = @splat(g3);
            const grow = grad_w[r * cols ..][0..cols];
            var k: usize = 0;
            while (k + 8 <= cols) : (k += 8) {
                var v: SimdVec8 = grow[k..][0..8].*;
                v = @mulAdd(SimdVec8, gv0, x0[k..][0..8].*, v);
                v = @mulAdd(SimdVec8, gv1, x1[k..][0..8].*, v);
                v = @mulAdd(SimdVec8, gv2, x2[k..][0..8].*, v);
                v = @mulAdd(SimdVec8, gv3, x3[k..][0..8].*, v);
                grow[k..][0..8].* = v;
            }
            while (k < cols) : (k += 1) {
                grow[k] += g0 * x0[k] + g1 * x1[k] + g2 * x2[k] + g3 * x3[k];
            }
        }
    }
    while (t < tokens) : (t += 1) {
        const xq = x_q[t * cols ..][0..cols];
        for (0..rows) |r| {
            const g = grad_raw[t * rows + r];
            if (g == 0.0) continue;
            const gv: SimdVec8 = @splat(g);
            const grow = grad_w[r * cols ..][0..cols];
            var k: usize = 0;
            while (k + 8 <= cols) : (k += 8) {
                grow[k..][0..8].* = @mulAdd(SimdVec8, gv, xq[k..][0..8].*, grow[k..][0..8].*);
            }
            while (k < cols) : (k += 1) grow[k] += g * xq[k];
        }
    }
}

fn simdAccumGradX(
    grad_raw: []const f32,
    w_q: []const f32,
    grad_x: []f32,
    tokens: usize,
    rows: usize,
    cols: usize,
) void {
    var t: usize = 0;
    while (t + 4 <= tokens) : (t += 4) {
        const gx0 = grad_x[(t + 0) * cols ..][0..cols];
        const gx1 = grad_x[(t + 1) * cols ..][0..cols];
        const gx2 = grad_x[(t + 2) * cols ..][0..cols];
        const gx3 = grad_x[(t + 3) * cols ..][0..cols];
        for (0..rows) |r| {
            const g0 = grad_raw[(t + 0) * rows + r];
            const g1 = grad_raw[(t + 1) * rows + r];
            const g2 = grad_raw[(t + 2) * rows + r];
            const g3 = grad_raw[(t + 3) * rows + r];
            if (g0 == 0.0 and g1 == 0.0 and g2 == 0.0 and g3 == 0.0) continue;
            const wrow = w_q[r * cols ..][0..cols];
            const gv0: SimdVec8 = @splat(g0);
            const gv1: SimdVec8 = @splat(g1);
            const gv2: SimdVec8 = @splat(g2);
            const gv3: SimdVec8 = @splat(g3);
            var k: usize = 0;
            while (k + 8 <= cols) : (k += 8) {
                const wv: SimdVec8 = wrow[k..][0..8].*;
                gx0[k..][0..8].* = @mulAdd(SimdVec8, gv0, wv, gx0[k..][0..8].*);
                gx1[k..][0..8].* = @mulAdd(SimdVec8, gv1, wv, gx1[k..][0..8].*);
                gx2[k..][0..8].* = @mulAdd(SimdVec8, gv2, wv, gx2[k..][0..8].*);
                gx3[k..][0..8].* = @mulAdd(SimdVec8, gv3, wv, gx3[k..][0..8].*);
            }
            while (k < cols) : (k += 1) {
                const wk = wrow[k];
                gx0[k] += g0 * wk;
                gx1[k] += g1 * wk;
                gx2[k] += g2 * wk;
                gx3[k] += g3 * wk;
            }
        }
    }
    while (t < tokens) : (t += 1) {
        const gx = grad_x[t * cols ..][0..cols];
        for (0..rows) |r| {
            const g = grad_raw[t * rows + r];
            if (g == 0.0) continue;
            const wrow = w_q[r * cols ..][0..cols];
            const gv: SimdVec8 = @splat(g);
            var k: usize = 0;
            while (k + 8 <= cols) : (k += 8) {
                gx[k..][0..8].* = @mulAdd(SimdVec8, gv, wrow[k..][0..8].*, gx[k..][0..8].*);
            }
            while (k < cols) : (k += 1) gx[k] += g * wrow[k];
        }
    }
}

pub const QadLinearGrads = struct {
    scale_mult: []f32,
    cb3_a_pos: ?*[4]f32 = null,
    cb3_b_pos: ?*[4]f32 = null,
    grad_x: ?[]f32 = null,
};

pub const QadForwardCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    rows: usize,
    cols: usize,
    x_q: []f32,
    g_saved: []f32,
    w_q: []f32,
    owns_w_q: bool = true,
    /// Input to the eff_scale/unrot block: unrotated raw for outer_svh,
    /// scaled-before-unrot raw for !outer_svh.
    y_pre_scale: []f32,

    pub fn deinit(self: *QadForwardCache) void {
        self.allocator.free(self.x_q);
        self.allocator.free(self.g_saved);
        if (self.owns_w_q) self.allocator.free(self.w_q);
        self.allocator.free(self.y_pre_scale);
        self.* = undefined;
    }
};

pub const QadForwardResult = struct {
    out: []f32,
    cache: QadForwardCache,

    pub fn deinit(self: *QadForwardResult) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub fn qadLinearSig(self: *const QadLinear) QadLinearSig {
    return .{
        .rot_in = self.rot_in,
        .rot_out = self.rot_out,
        .outer_svh = self.outer_svh,
        .col_seed = self.col_seed,
        .col_off = self.col_off,
        .rfs_a = self.rfs_a,
    };
}

pub const QadLinearSig = struct {
    rot_in: u32,
    rot_out: u32,
    outer_svh: bool,
    col_seed: u32,
    col_off: u32,
    rfs_a: f64,

    pub fn eql(a: QadLinearSig, b: QadLinearSig) bool {
        return a.rot_in == b.rot_in and a.rot_out == b.rot_out and a.outer_svh == b.outer_svh and
            a.col_seed == b.col_seed and a.col_off == b.col_off and a.rfs_a == b.rfs_a;
    }
};

// ---------------------------------------------------------------------------
// Closed-form QAD scale polish (`qadRefineRowScales`)
// ---------------------------------------------------------------------------

/// Closed-form scale-only QAD polish: decode chosen codes and refit each row
/// scale by least squares against the rotated original. Zero code rows
/// (`den == 0`) keep their previous scale. Returns a newly allocated row_scale
/// array; `data` is [rows, cols] original (unrotated) weights.
pub fn refineRowScalesClosedForm(
    allocator: std.mem.Allocator,
    t: V6TensorView,
    data: []const f32,
) ![]f32 {
    try validateTensorView(t);
    if (data.len != t.rows * t.cols) return error.InvalidInputShape;
    const q = try v6.decodeTilesV6(
        allocator,
        t.codes,
        t.tile_off,
        t.tile_code_id,
        @intCast(t.rows),
        @intCast(t.cols),
        t.cb3_a,
        t.cb3_b,
        true,
    );
    defer allocator.free(q);
    const out = try allocator.alloc(f32, t.rows);
    errdefer allocator.free(out);
    const row_buf = try allocator.alloc(f32, t.cols);
    defer allocator.free(row_buf);
    for (0..t.rows) |r| {
        @memcpy(row_buf, data[r * t.cols ..][0..t.cols]);
        try rotActivationInPlace(row_buf, 1, t.cols, t.col_seed, t.col_off, t.rot_in);
        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (0..t.cols) |c| {
            const qv: f64 = @floatFromInt(q[r * t.cols + c]);
            num += @as(f64, row_buf[c]) * qv;
            den += qv * qv;
        }
        out[r] = if (den > 0.0) @floatCast(num / den) else t.row_scale[r];
    }
    return out;
}

// ---------------------------------------------------------------------------
// QAD objectives: KL (log_target, batchmean / seq) and local MSE
// ---------------------------------------------------------------------------

/// `F.log_softmax(logits, dim=-1).clamp(min=clamp_min)` on row-major [rows, cols].
pub fn logSoftmaxClamped(
    logits: []const f32,
    rows: usize,
    cols: usize,
    clamp_min: f32,
    out: []f32,
) !void {
    if (logits.len != rows * cols or out.len != rows * cols) return error.InvalidInputShape;
    if (cols == 0 and rows != 0) return error.InvalidInputShape;
    for (0..rows) |r| {
        const x = logits[r * cols ..][0..cols];
        const y = out[r * cols ..][0..cols];
        var mx: f32 = x[0];
        for (x[1..]) |v| {
            if (v > mx) mx = v;
        }
        var sum: f64 = 0.0;
        for (x) |v| sum += @exp(@as(f64, v - mx));
        const lse: f32 = mx + @as(f32, @floatCast(@log(sum)));
        for (x, 0..) |v, j| {
            y[j] = @max(v - lse, clamp_min);
        }
    }
}

/// Backward of `logSoftmaxClamped` given upstream gradient wrt the clamped
/// log-probabilities. `logp_clamped` is the forward output (clamped values).
pub fn logSoftmaxClampedBackward(
    logits: []const f32,
    logp_clamped: []const f32,
    grad_logp: []const f32,
    rows: usize,
    cols: usize,
    clamp_min: f32,
    out_grad_logits: []f32,
) !void {
    if (logits.len != rows * cols or logp_clamped.len != rows * cols or
        grad_logp.len != rows * cols or out_grad_logits.len != rows * cols)
    {
        return error.InvalidInputShape;
    }
    for (0..rows) |r| {
        const x = logits[r * cols ..][0..cols];
        const lp = logp_clamped[r * cols ..][0..cols];
        const gl = grad_logp[r * cols ..][0..cols];
        const go = out_grad_logits[r * cols ..][0..cols];
        var mx: f32 = x[0];
        for (x[1..]) |v| {
            if (v > mx) mx = v;
        }
        var sum: f64 = 0.0;
        for (x) |v| sum += @exp(@as(f64, v - mx));
        const lse: f32 = mx + @as(f32, @floatCast(@log(sum)));
        var grad_sum: f64 = 0.0;
        for (0..cols) |j| {
            const raw = x[j] - lse;
            const unclamped = raw >= clamp_min or lp[j] > clamp_min;
            const gpre: f32 = if (unclamped) gl[j] else 0.0;
            grad_sum += @as(f64, gpre);
        }
        for (0..cols) |j| {
            const raw = x[j] - lse;
            const unclamped = raw >= clamp_min or lp[j] > clamp_min;
            const gpre: f32 = if (unclamped) gl[j] else 0.0;
            const softmax: f64 = @exp(@as(f64, raw));
            go[j] = @floatCast(@as(f64, gpre) - softmax * grad_sum);
        }
    }
}

/// `F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean") /
/// max(seq_len, 1)` over row-major [batch, seq, vocab].
pub fn klDivLogTargetBatchmean(
    student_logp: []const f32,
    teacher_logp: []const f32,
    batch: usize,
    seq: usize,
    vocab: usize,
) !f32 {
    if (batch == 0 or vocab == 0) return error.InvalidInputShape;
    const n = batch * seq * vocab;
    if (student_logp.len != n or teacher_logp.len != n) return error.InvalidInputShape;
    var sum: f64 = 0.0;
    for (student_logp, teacher_logp) |s, t| {
        const tf: f64 = @floatCast(t);
        sum += @exp(tf) * (tf - @as(f64, @floatCast(s)));
    }
    const denom: f64 = @as(f64, @floatFromInt(batch * @max(seq, 1)));
    return @floatCast(sum / denom);
}

/// Gradient of `klDivLogTargetBatchmean` wrt `student_logp`.
pub fn klGradStudentLogp(
    student_logp: []const f32,
    teacher_logp: []const f32,
    batch: usize,
    seq: usize,
    vocab: usize,
    out: []f32,
) !void {
    const n = batch * seq * vocab;
    if (student_logp.len != n or teacher_logp.len != n or out.len != n) return error.InvalidInputShape;
    const scale: f64 = 1.0 / @as(f64, @floatFromInt(@max(batch, 1) * @max(seq, 1)));
    for (0..n) |i| {
        _ = student_logp[i];
        const tf: f64 = @floatCast(teacher_logp[i]);
        out[i] = @floatCast(-@exp(tf) * scale);
    }
}

pub fn mseLoss(pred: []const f32, target: []const f32) !f32 {
    if (pred.len != target.len) return error.InvalidInputShape;
    if (pred.len == 0) return std.math.nan(f32);
    var sum: f64 = 0.0;
    for (pred, target) |p, t| {
        const d: f64 = @as(f64, p) - @as(f64, t);
        sum += d * d;
    }
    return @floatCast(sum / @as(f64, @floatFromInt(pred.len)));
}

/// Gradient of `scale * mseLoss(pred, target)` wrt `pred`.
pub fn mseLossGrad(pred: []const f32, target: []const f32, scale: f32, out: []f32) !void {
    if (pred.len != target.len or out.len != pred.len) return error.InvalidInputShape;
    if (pred.len == 0) return;
    const f: f32 = scale * 2.0 / @as(f32, @floatFromInt(pred.len));
    for (pred, target, out) |p, t, *o| o.* = (p - t) * f;
}

// ---------------------------------------------------------------------------
// AdamW + cosine LR schedule (mirrors torch.optim.AdamW / CosineAnnealingLR)
// ---------------------------------------------------------------------------

pub const AdamWParamSpec = struct {
    data: []f32,
    grad: []f32,
    lr: f32,
};

pub const AdamWOptions = struct {
    beta1: f32 = QAD_ADAM_BETA1,
    beta2: f32 = QAD_ADAM_BETA2,
    eps: f32 = QAD_ADAM_EPS,
    weight_decay: f32 = QAD_WEIGHT_DECAY,
};

pub const AdamWParam = struct {
    data: []f32,
    grad: []f32,
    exp_avg: []f32,
    exp_avg_sq: []f32,
    base_lr: f32,
    lr: f32,
};

pub const AdamW = struct {
    allocator: std.mem.Allocator,
    params: []AdamWParam,
    step_index: u64,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,

    pub fn init(allocator: std.mem.Allocator, specs: []const AdamWParamSpec, opts: AdamWOptions) !AdamW {
        const params = try allocator.alloc(AdamWParam, specs.len);
        errdefer allocator.free(params);
        var initialized: usize = 0;
        errdefer {
            for (params[0..initialized]) |p| {
                allocator.free(p.exp_avg);
                allocator.free(p.exp_avg_sq);
            }
        }
        for (specs, 0..) |sp, i| {
            if (sp.data.len != sp.grad.len) return error.InvalidGradShape;
            const m = try allocator.alloc(f32, sp.data.len);
            errdefer allocator.free(m);
            const v = try allocator.alloc(f32, sp.data.len);
            errdefer allocator.free(v);
            @memset(m, 0.0);
            @memset(v, 0.0);
            params[i] = .{
                .data = sp.data,
                .grad = sp.grad,
                .exp_avg = m,
                .exp_avg_sq = v,
                .base_lr = sp.lr,
                .lr = sp.lr,
            };
            initialized = i + 1;
        }
        return AdamW{
            .allocator = allocator,
            .params = params,
            .step_index = 0,
            .beta1 = opts.beta1,
            .beta2 = opts.beta2,
            .eps = opts.eps,
            .weight_decay = opts.weight_decay,
        };
    }

    pub fn deinit(self: *AdamW) void {
        for (self.params) |p| {
            self.allocator.free(p.exp_avg);
            self.allocator.free(p.exp_avg_sq);
        }
        self.allocator.free(self.params);
        self.* = undefined;
    }

    pub fn zeroGrad(self: *AdamW) void {
        for (self.params) |p| @memset(p.grad, 0.0);
    }

    /// torch.nn.utils.clip_grad_norm_ semantics over optimizer params.
    /// Returns total L2 norm before clipping.
    pub fn clipGradNorm(self: *AdamW, max_norm: f32) f32 {
        var sum_sq: f64 = 0.0;
        for (self.params) |p| {
            for (p.grad) |g| {
                const gf: f64 = @floatCast(g);
                sum_sq += gf * gf;
            }
        }
        const total: f32 = @floatCast(@sqrt(sum_sq));
        const clip_coef: f32 = max_norm / (total + 1e-6);
        const clamped_coef: f32 = @min(clip_coef, 1.0);
        if (clamped_coef < 1.0) {
            for (self.params) |p| {
                for (p.grad) |*g| g.* *= clamped_coef;
            }
        }
        return total;
    }

    /// CosineAnnealingLR: step 0 uses base lr; step t uses
    /// eta_min + (base_lr - eta_min) * (1 + cos(pi*t/t_max)) / 2.
    pub fn setCosineLrs(self: *AdamW, step_idx: usize, t_max: usize, eta_min: f32) void {
        for (self.params) |*p| {
            if (t_max == 0) {
                p.lr = eta_min;
            } else {
                const phase = std.math.pi * @as(f64, @floatFromInt(step_idx)) / @as(f64, @floatFromInt(t_max));
                const factor: f64 = (1.0 + @cos(phase)) * 0.5;
                const eta: f64 = @floatCast(eta_min);
                const base: f64 = @floatCast(p.base_lr);
                p.lr = @floatCast(eta + (base - eta) * factor);
            }
        }
    }

    pub fn step(self: *AdamW) void {
        const t: u64 = self.step_index + 1;
        self.step_index = t;
        const t_f: f64 = @floatFromInt(t);
        const beta1_f: f64 = @floatCast(self.beta1);
        const beta2_f: f64 = @floatCast(self.beta2);
        const bc1: f32 = @floatCast(1.0 - std.math.pow(f64, beta1_f, t_f));
        const bc2: f32 = @floatCast(1.0 - std.math.pow(f64, beta2_f, t_f));
        const bc2_sqrt: f32 = @sqrt(bc2);
        const one_minus_b1: f32 = 1.0 - self.beta1;
        const one_minus_b2: f32 = 1.0 - self.beta2;
        for (self.params) |p| {
            if (p.data.len == 0) continue;
            const step_size: f32 = p.lr / bc1;
            const decay: f32 = 1.0 - p.lr * self.weight_decay;
            for (0..p.data.len) |i| {
                const g = p.grad[i];
                const m = self.beta1 * p.exp_avg[i] + one_minus_b1 * g;
                const v = self.beta2 * p.exp_avg_sq[i] + one_minus_b2 * g * g;
                p.exp_avg[i] = m;
                p.exp_avg_sq[i] = v;
                const denom: f32 = (@sqrt(v) / bc2_sqrt) + self.eps;
                var param = p.data[i] * decay;
                param -= step_size * m / denom;
                p.data[i] = param;
            }
        }
    }
};

// ---------------------------------------------------------------------------
// run_kl_qad_v6 parameter selection and training loop
// ---------------------------------------------------------------------------

pub const NamedQadParam = struct {
    name: []const u8,
    data: []f32,
    grad: []f32,
};

pub const SelectedQadParams = struct {
    allocator: std.mem.Allocator,
    scale_indices: []usize,
    lut_indices: []usize,

    pub fn deinit(self: *SelectedQadParams) void {
        self.allocator.free(self.scale_indices);
        self.allocator.free(self.lut_indices);
        self.* = undefined;
    }

    pub fn allCount(self: *const SelectedQadParams) usize {
        return self.scale_indices.len + self.lut_indices.len;
    }

    pub fn indexAt(self: *const SelectedQadParams, k: usize) usize {
        if (k < self.scale_indices.len) return self.scale_indices[k];
        return self.lut_indices[k - self.scale_indices.len];
    }
};

/// Match `name in scale_mult or (train_norms and "norm" in name)` first, then
/// `cb3_a_pos` / `cb3_b_pos`.
pub fn selectQadParams(
    allocator: std.mem.Allocator,
    named: []const NamedQadParam,
    train_norms: bool,
) !SelectedQadParams {
    var scale = std.ArrayList(usize).empty;
    errdefer scale.deinit(allocator);
    var lut = std.ArrayList(usize).empty;
    errdefer lut.deinit(allocator);
    for (named, 0..) |p, i| {
        if (std.mem.indexOf(u8, p.name, "scale_mult") != null or
            (train_norms and std.mem.indexOf(u8, p.name, "norm") != null))
        {
            try scale.append(allocator, i);
        } else if (std.mem.indexOf(u8, p.name, "cb3_a_pos") != null or
            std.mem.indexOf(u8, p.name, "cb3_b_pos") != null)
        {
            try lut.append(allocator, i);
        }
    }
    return SelectedQadParams{
        .allocator = allocator,
        .scale_indices = try scale.toOwnedSlice(allocator),
        .lut_indices = try lut.toOwnedSlice(allocator),
    };
}

pub const QadTrainConfig = struct {
    target_bpw: f64 = 2.75,
    steps: usize = 128,
    lr_scale: ?f64 = null,
    lr_cb: f64 = 1e-2,
    train_norms: bool = true,
    adam_eps: f32 = QAD_ADAM_EPS,
    clip_norm: f32 = QAD_CLIP_NORM,
    weight_decay: f32 = QAD_WEIGHT_DECAY,
};

pub const QadRunResult = struct {
    ran: bool,
    steps: usize,
    lr_scale: f64,
    first_kl: f32,
    last_kl: f32,
    skipped_loss: usize,
    skipped_grad: usize,
    rolled_back: usize,
};

/// Callback evaluates one QAD step. It must write gradients into the selected
/// parameters' `grad` slices (already zeroed by the runner) and return the KL
/// loss (NaN to trigger the non-finite skip path).
pub const QadForwardBackwardFn = *const fn (
    ctx: *anyopaque,
    step: usize,
    batch_index: usize,
    named: []NamedQadParam,
) f32;

fn anyNonFiniteData(named: []const NamedQadParam, selected: *const SelectedQadParams) bool {
    for (0..selected.allCount()) |k| {
        const p = named[selected.indexAt(k)];
        if (!isFiniteSlice(p.data)) return true;
    }
    return false;
}

fn anyNonFiniteGrad(named: []const NamedQadParam, selected: *const SelectedQadParams) bool {
    for (0..selected.allCount()) |k| {
        const p = named[selected.indexAt(k)];
        if (!isFiniteSlice(p.grad)) return true;
    }
    return false;
}

fn clipSelectedGradNorm(named: []NamedQadParam, selected: *const SelectedQadParams, max_norm: f32) f32 {
    var sum_sq: f64 = 0.0;
    for (0..selected.allCount()) |k| {
        const p = named[selected.indexAt(k)];
        for (p.grad) |g| {
            const gf: f64 = @floatCast(g);
            sum_sq += gf * gf;
        }
    }
    const total: f32 = @floatCast(@sqrt(sum_sq));
    const coef = @min(max_norm / (total + 1e-6), 1.0);
    if (coef < 1.0) {
        for (0..selected.allCount()) |k| {
            const p = named[selected.indexAt(k)];
            for (p.grad) |*g| g.* *= coef;
        }
    }
    return total;
}

fn qadModulesChecksum(q_modules: []*QadLinear) i64 {
    var sum: i64 = 0;
    for (q_modules) |qm| sum +%= qm.bitstreamChecksum();
    return sum;
}

/// Port of `run_kl_qad_v6` training mechanics: parameter selection, AdamW
/// groups (scale group lr, optional CB3 group lr), cosine annealing, grad
/// clipping, non-finite skip/rollback, module clamping and bitstream
/// invariance verification. Model forward/backward is supplied by `eval`.
pub fn runQadRefinement(
    allocator: std.mem.Allocator,
    named: []NamedQadParam,
    q_modules: []*QadLinear,
    n_batches: usize,
    eval: QadForwardBackwardFn,
    ctx: *anyopaque,
    cfg: QadTrainConfig,
) !QadRunResult {
    if (n_batches == 0 or cfg.steps == 0 or q_modules.len == 0) {
        return .{
            .ran = false,
            .steps = 0,
            .lr_scale = 0.0,
            .first_kl = 0.0,
            .last_kl = 0.0,
            .skipped_loss = 0,
            .skipped_grad = 0,
            .rolled_back = 0,
        };
    }
    const eff_lr_scale: f64 = if (cfg.lr_scale) |v| v else defaultQadLrV6(cfg.target_bpw);
    var selected = try selectQadParams(allocator, named, cfg.train_norms);
    defer selected.deinit();

    var specs = std.ArrayList(AdamWParamSpec).empty;
    defer specs.deinit(allocator);
    for (selected.scale_indices) |idx| {
        try specs.append(allocator, .{
            .data = named[idx].data,
            .grad = named[idx].grad,
            .lr = @floatCast(eff_lr_scale),
        });
    }
    if (cfg.lr_cb > 0.0) {
        for (selected.lut_indices) |idx| {
            try specs.append(allocator, .{
                .data = named[idx].data,
                .grad = named[idx].grad,
                .lr = @floatCast(cfg.lr_cb),
            });
        }
    }
    var opt = try AdamW.init(allocator, specs.items, .{
        .eps = cfg.adam_eps,
        .weight_decay = cfg.weight_decay,
    });
    defer opt.deinit();

    const checksum_before = qadModulesChecksum(q_modules);
    const eta_min: f32 = @floatCast(eff_lr_scale * QAD_LR_ETA_MIN_FRAC);

    // Flat snapshot buffer for rollback.
    var total_data: usize = 0;
    for (0..selected.allCount()) |k| total_data += named[selected.indexAt(k)].data.len;
    const snap = try allocator.alloc(f32, total_data);
    defer allocator.free(snap);

    var res = QadRunResult{
        .ran = true,
        .steps = cfg.steps,
        .lr_scale = eff_lr_scale,
        .first_kl = 0.0,
        .last_kl = 0.0,
        .skipped_loss = 0,
        .skipped_grad = 0,
        .rolled_back = 0,
    };
    var win_kl: f64 = 0.0;

    for (0..cfg.steps) |st| {
        opt.setCosineLrs(st, cfg.steps, eta_min);
        for (0..selected.allCount()) |k| {
            const p = named[selected.indexAt(k)];
            @memset(p.grad, 0.0);
        }
        const batch_index = st % n_batches;
        const loss = eval(ctx, st, batch_index, named);
        if (!std.math.isFinite(loss)) {
            opt.zeroGrad();
            res.skipped_loss += 1;
            continue;
        }
        if (anyNonFiniteGrad(named, &selected)) {
            opt.zeroGrad();
            res.skipped_grad += 1;
            continue;
        }
        if (cfg.clip_norm > 0.0) {
            _ = clipSelectedGradNorm(named, &selected, cfg.clip_norm);
        }
        // Snapshot all selected params before opt.step.
        var snap_pos: usize = 0;
        for (0..selected.allCount()) |k| {
            const p = named[selected.indexAt(k)];
            @memcpy(snap[snap_pos..][0..p.data.len], p.data);
            snap_pos += p.data.len;
        }
        opt.step();
        if (anyNonFiniteData(named, &selected)) {
            var restore_pos: usize = 0;
            for (0..selected.allCount()) |k| {
                const p = named[selected.indexAt(k)];
                @memcpy(p.data, snap[restore_pos..][0..p.data.len]);
                restore_pos += p.data.len;
            }
            opt.zeroGrad();
            res.rolled_back += 1;
            continue;
        }
        for (q_modules) |qm| qm.clampParams();
        const val: f32 = loss;
        if (st == 0) res.first_kl = val;
        res.last_kl = val;
        win_kl += @as(f64, val);
        if ((st + 1) % QAD_LOG_WINDOW == 0) win_kl = 0.0;
    }

    const checksum_after = qadModulesChecksum(q_modules);
    if (checksum_before != checksum_after) return error.QadBitstreamInvarianceViolated;
    return res;
}

// ---------------------------------------------------------------------------
// qheal manifest export
// ---------------------------------------------------------------------------

pub const ManifestLinear = struct {
    name: []const u8,
    linear: *const QadLinear,
};

pub const ManifestNorm = struct {
    name: []const u8,
    weight: []const f32,
};

fn stripWeightSuffix(name: []const u8) []const u8 {
    if (std.mem.endsWith(u8, name, ".weight")) return name[0 .. name.len - ".weight".len];
    return name;
}

fn lessLinearName(_: void, a: ManifestLinear, b: ManifestLinear) bool {
    return std.mem.order(u8, a.name, b.name) == .lt;
}

/// Port of `write_qheal_manifest_v6`: writes row_scale (scaled by scale_mult),
/// optional cb3_a/cb3_b and norm weights into a safetensors manifest using the
/// shared `safetensors_write` module. Returns the allocated output path.
pub fn writeQhealManifestV6(
    allocator: std.mem.Allocator,
    io: std.Io,
    ckpt_dir: []const u8,
    linears: []const ManifestLinear,
    norms: []const ManifestNorm,
    filename: []const u8,
) ![]u8 {
    const sorted = try allocator.dupe(ManifestLinear, linears);
    defer allocator.free(sorted);
    std.mem.sort(ManifestLinear, sorted, {}, lessLinearName);

    var fields = std.ArrayList(safetensors_write.Field).empty;
    defer fields.deinit(allocator);
    var owned_names = std.ArrayList([]u8).empty;
    defer {
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
    }
    var owned_data = std.ArrayList([]u8).empty;
    defer {
        for (owned_data.items) |d| allocator.free(d);
        owned_data.deinit(allocator);
    }
    var owned_shapes = std.ArrayList([]usize).empty;
    defer {
        for (owned_shapes.items) |s| allocator.free(s);
        owned_shapes.deinit(allocator);
    }

    // Build all tensor payloads first so field backing memory is stable.
    var row_scales = std.ArrayList([]f32).empty;
    defer {
        for (row_scales.items) |rs| allocator.free(rs);
        row_scales.deinit(allocator);
    }
    for (sorted) |entry| {
        const base = stripWeightSuffix(entry.name);
        const qm = entry.linear;
        const rs = try allocator.alloc(f32, qm.rows);
        errdefer allocator.free(rs);
        for (0..qm.rows) |r| rs[r] = qm.row_scale[r] * qm.scale_mult[r];
        try row_scales.append(allocator, rs);

        const nm_rs = try std.fmt.allocPrint(allocator, "{s}.hi2v6_row_scale", .{base});
        try owned_names.append(allocator, nm_rs);
        const rs_bytes: []u8 = try allocator.dupe(u8, std.mem.sliceAsBytes(rs));
        try owned_data.append(allocator, rs_bytes);
        const rs_shape = try allocator.alloc(usize, 1);
        rs_shape[0] = qm.rows;
        try owned_shapes.append(allocator, rs_shape);
        try fields.append(allocator, .{
            .name = nm_rs,
            .dtype = "F32",
            .shape = rs_shape,
            .data = rs_bytes,
        });

        if (qm.currentCb3Full()) |cb| {
            const nm_a = try std.fmt.allocPrint(allocator, "{s}.hi2v6_cb3_a", .{base});
            try owned_names.append(allocator, nm_a);
            const a_data = try allocator.dupe(u8, std.mem.sliceAsBytes(cb.a[0..]));
            try owned_data.append(allocator, a_data);
            const a_shape = try allocator.alloc(usize, 1);
            a_shape[0] = 8;
            try owned_shapes.append(allocator, a_shape);
            try fields.append(allocator, .{ .name = nm_a, .dtype = "I8", .shape = a_shape, .data = a_data });

            const nm_b = try std.fmt.allocPrint(allocator, "{s}.hi2v6_cb3_b", .{base});
            try owned_names.append(allocator, nm_b);
            const b_data = try allocator.dupe(u8, std.mem.sliceAsBytes(cb.b[0..]));
            try owned_data.append(allocator, b_data);
            const b_shape = try allocator.alloc(usize, 1);
            b_shape[0] = 8;
            try owned_shapes.append(allocator, b_shape);
            try fields.append(allocator, .{ .name = nm_b, .dtype = "I8", .shape = b_shape, .data = b_data });
        }
    }
    for (norms) |nrm| {
        if (!std.mem.endsWith(u8, nrm.name, ".weight") or
            std.mem.indexOf(u8, nrm.name, "norm") == null)
        {
            continue;
        }
        const nm = try allocator.dupe(u8, nrm.name);
        try owned_names.append(allocator, nm);
        const bytes = try allocator.dupe(u8, std.mem.sliceAsBytes(nrm.weight));
        try owned_data.append(allocator, bytes);
        const nshape = try allocator.alloc(usize, 1);
        nshape[0] = nrm.weight.len;
        try owned_shapes.append(allocator, nshape);
        try fields.append(allocator, .{ .name = nm, .dtype = "F32", .shape = nshape, .data = bytes });
    }

    const out_path = try std.fs.path.join(allocator, &.{ ckpt_dir, filename });
    errdefer allocator.free(out_path);
    if (std.fs.path.dirname(out_path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    try safetensors_write.write(allocator, io, out_path, fields.items);
    return out_path;
}

// ---------------------------------------------------------------------------
// can_batch_v6_experts / BatchedQuantizedExpertsV6
// ---------------------------------------------------------------------------

pub const ExpertProjSet = struct {
    gate: *QadLinear,
    up: *QadLinear,
    down: *QadLinear,
};

pub const ChildPlain8Flags = struct {
    gate: bool,
    up: bool,
    down: bool,
};

pub const CustomActivation = struct {
    ctx: ?*const anyopaque = null,
    fwd_gated: *const fn (?*const anyopaque, f32, f32) f32,
    fwd_ungated: *const fn (?*const anyopaque, f32) f32,
    /// Returns (d out / d gate, d out / d up) for two-argument act(gate, up).
    bwd_gated: *const fn (?*const anyopaque, f32, f32, f32, *f32, *f32) void,
    /// Returns grad_out * d act(x) / dx for one-argument act(x).
    bwd_ungated: *const fn (?*const anyopaque, f32, f32) f32,
};

pub const Activation = union(enum) {
    /// One-argument `F.silu(gate)`, used with `gated=false` in Python's
    /// `UnfusedExperts`.
    silu,
    /// Inkling-2 two-argument `ClampedSwiGLU(limit)`.
    clamped_swiglu: f32,
    custom: CustomActivation,
};

fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn siluGradF32(x: f32) f32 {
    const sig: f32 = 1.0 / (1.0 + @exp(-x));
    return sig * (1.0 + x * (1.0 - sig));
}

fn clampedSwiGluFwd(gate: f32, up: f32, limit: f32) f32 {
    const g = @min(gate, limit);
    const u = clampF32(up, -limit, limit);
    return siluF32(g) * u;
}

fn clampedSwiGluBwd(gate: f32, up: f32, limit: f32, grad_out: f32, grad_gate: *f32, grad_up: *f32) void {
    const g = @min(gate, limit);
    const u = clampF32(up, -limit, limit);
    const mask_g: f32 = if (gate <= limit) 1.0 else 0.0;
    const mask_u: f32 = if (up >= -limit and up <= limit) 1.0 else 0.0;
    grad_gate.* = grad_out * mask_g * siluGradF32(g) * u;
    grad_up.* = grad_out * mask_u * siluF32(g);
}

pub fn canBatchV6Experts(experts: []const ExpertProjSet) bool {
    if (experts.len == 0) return false;
    const g0 = experts[0].gate;
    const up0 = experts[0].up;
    const d0 = experts[0].down;
    if (g0.idx6_u8 != null or up0.idx6_u8 != null or d0.idx6_u8 != null) return false;
    const inter_dim = g0.rows;
    const h_dim = g0.cols;
    if (up0.rows != inter_dim or up0.cols != h_dim or d0.rows != h_dim or d0.cols != inter_dim) {
        return false;
    }
    const gu_sig = qadLinearSig(g0);
    if (gu_sig.rot_out != 1) return false;
    if (!gu_sig.eql(qadLinearSig(up0))) return false;
    const dn_sig = qadLinearSig(d0);
    for (experts[1..]) |ex| {
        const g = ex.gate;
        const u = ex.up;
        const d = ex.down;
        if (g.idx6_u8 != null or u.idx6_u8 != null or d.idx6_u8 != null) return false;
        if (g.rows != inter_dim or g.cols != h_dim or
            u.rows != inter_dim or u.cols != h_dim or
            d.rows != h_dim or d.cols != inter_dim)
        {
            return false;
        }
        if (!qadLinearSig(g).eql(gu_sig) or !qadLinearSig(u).eql(gu_sig)) return false;
        const d_sig = qadLinearSig(d);
        if (!d_sig.eql(dn_sig) or d.row_seed != d0.row_seed or d.row_off != d0.row_off) return false;
    }
    return true;
}

/// True when `experts` can use the per-expert non-batched fallback: all
/// experts share the flat row-scale dimensions and at least one projection is
/// a p3sum tensor that `canBatchV6Experts` rejects.
fn p3sumFallbackEligible(experts: []const ExpertProjSet) bool {
    if (experts.len == 0) return false;
    const g0 = experts[0].gate;
    const inter_dim = g0.rows;
    const h_dim = g0.cols;
    if (inter_dim == 0 or h_dim == 0) return false;
    var has_p3sum = false;
    for (experts) |ex| {
        const g = ex.gate;
        const u = ex.up;
        const d = ex.down;
        if (g.rows != inter_dim or g.cols != h_dim or
            u.rows != inter_dim or u.cols != h_dim or
            d.rows != h_dim or d.cols != inter_dim)
        {
            return false;
        }
        if (g.idx6_u8 != null or u.idx6_u8 != null or d.idx6_u8 != null) has_p3sum = true;
    }
    return has_p3sum;
}

pub const BatchedExpertsV6 = struct {
    allocator: std.mem.Allocator,
    num_experts: usize,
    inter_dim: usize,
    h_dim: usize,
    act: Activation,
    gated: bool,
    acc_fp32: bool,

    gu_rot_in: u32,
    gu_col_seed: u32,
    gu_col_off: u32,
    gu_rfs_a: f64,
    dn_rot_in: u32,
    dn_rot_out: u32,
    dn_outer_svh: bool,
    dn_col_seed: u32,
    dn_col_off: u32,
    dn_row_seed: u32,
    dn_row_off: u32,
    dn_rfs_a: f64,

    plain8_mask_gu: []bool,
    plain8_mask_dn: []bool,
    all_plain8_gu: bool,
    all_plain8_dn: bool,
    has_plain8_gu: bool,
    has_plain8_dn: bool,

    rs_gu: []f32,
    rs_dn: []f32,
    scale_mult_gu: []f32,
    scale_mult_dn: []f32,
    w_gu: []f32,
    w_dn: []f32,
    w_gu_alloc: []align(16384) f32 = &.{},
    w_dn_alloc: []align(16384) f32 = &.{},
    metal_w_gu: hi4_calib_accel.MetalWeightBuf = .{},
    metal_w_dn: hi4_calib_accel.MetalWeightBuf = .{},

    child_projs: []ExpertProjSet,
    child_plain8_flags: []ChildPlain8Flags,

    /// True for the per-expert fallback used when p3sum expert projections
    /// prevent static batching. Forward/backward then go through each child
    /// `QadLinear` so p3sum LUT/scale gradients stay live.
    unbatched: bool = false,
    /// Per-projection CB3 gradient enable flags (`E * 3`: gate, up, down) and
    /// accumulation buffers (`E * 3 * 4` f32 each) used by the fallback.
    cb3_enabled: ?[]bool = null,
    cb3_grad_a: ?[]f32 = null,
    cb3_grad_b: ?[]f32 = null,

    pub fn init(
        allocator: std.mem.Allocator,
        experts: []const ExpertProjSet,
        act: Activation,
        gated: bool,
        acc_fp32: bool,
    ) !BatchedExpertsV6 {
        if (!canBatchV6Experts(experts)) {
            if (p3sumFallbackEligible(experts)) {
                return BatchedExpertsV6.initUnbatched(allocator, experts, act, gated, acc_fp32);
            }
            return error.NotBatchableExperts;
        }
        switch (act) {
            .silu => if (gated) return error.InvalidActivationMode,
            .clamped_swiglu => if (!gated) return error.InvalidActivationMode,
            .custom => {},
        }
        const num_experts = experts.len;
        const g0 = experts[0].gate;
        const d0 = experts[0].down;
        const inter_dim = g0.rows;
        const h_dim = g0.cols;
        if (inter_dim == 0 or h_dim == 0) return error.InvalidMatrixShape;

        const child_projs = try allocator.dupe(ExpertProjSet, experts);
        errdefer allocator.free(child_projs);
        const child_flags = try allocator.alloc(ChildPlain8Flags, num_experts);
        errdefer allocator.free(child_flags);
        const mask_gu = try allocator.alloc(bool, num_experts * 2 * inter_dim);
        errdefer allocator.free(mask_gu);
        const mask_dn = try allocator.alloc(bool, num_experts * h_dim);
        errdefer allocator.free(mask_dn);
        @memset(mask_gu, false);
        @memset(mask_dn, false);

        var all_p8_gu = true;
        var all_p8_dn = true;
        var has_gu = false;
        var has_dn = false;
        for (experts, 0..) |ex, e| {
            const g_p8 = ex.gate.isAllPlain8();
            const u_p8 = ex.up.isAllPlain8();
            const d_p8 = ex.down.isAllPlain8();
            child_flags[e] = .{ .gate = g_p8, .up = u_p8, .down = d_p8 };
            if (g_p8) {
                @memset(mask_gu[(e * 2 * inter_dim)..][0..inter_dim], true);
                has_gu = true;
            } else {
                all_p8_gu = false;
            }
            if (u_p8) {
                @memset(mask_gu[(e * 2 * inter_dim + inter_dim)..][0..inter_dim], true);
                has_gu = true;
            } else {
                all_p8_gu = false;
            }
            if (d_p8) {
                @memset(mask_dn[e * h_dim ..][0..h_dim], true);
                has_dn = true;
            } else {
                all_p8_dn = false;
            }
        }

        const rs_gu = try allocator.alloc(f32, num_experts * 2 * inter_dim);
        errdefer allocator.free(rs_gu);
        const rs_dn = try allocator.alloc(f32, num_experts * h_dim);
        errdefer allocator.free(rs_dn);
        const sm_gu = try allocator.alloc(f32, num_experts * 2 * inter_dim);
        errdefer allocator.free(sm_gu);
        const sm_dn = try allocator.alloc(f32, num_experts * h_dim);
        errdefer allocator.free(sm_dn);
        for (experts, 0..) |ex, e| {
            for (0..inter_dim) |r| {
                rs_gu[(e * 2 * inter_dim) + r] = ex.gate.row_scale[r];
                rs_gu[(e * 2 * inter_dim) + inter_dim + r] = ex.up.row_scale[r];
                sm_gu[(e * 2 * inter_dim) + r] = ex.gate.scale_mult[r];
                sm_gu[(e * 2 * inter_dim) + inter_dim + r] = ex.up.scale_mult[r];
            }
            for (0..h_dim) |r| {
                rs_dn[e * h_dim + r] = ex.down.row_scale[r];
                sm_dn[e * h_dim + r] = ex.down.scale_mult[r];
            }
        }

        const gu_elems = num_experts * 2 * inter_dim * h_dim;
        const dn_elems = num_experts * h_dim * inter_dim;
        const gu_aligned = std.mem.alignForward(usize, gu_elems, 4096);
        const dn_aligned = std.mem.alignForward(usize, dn_elems, 4096);
        const w_gu_alloc = try allocator.alignedAlloc(f32, .fromByteUnits(16384), gu_aligned);
        errdefer allocator.free(w_gu_alloc);
        const w_dn_alloc = try allocator.alignedAlloc(f32, .fromByteUnits(16384), dn_aligned);
        errdefer allocator.free(w_dn_alloc);
        const w_gu = w_gu_alloc[0..gu_elems];
        const w_dn = w_dn_alloc[0..dn_elems];
        for (experts, 0..) |ex, e| {
            const gu_base = e * 2 * inter_dim * h_dim;
            const g_dst = w_gu[gu_base..][0 .. inter_dim * h_dim];
            const u_dst = w_gu[gu_base + inter_dim * h_dim ..][0 .. inter_dim * h_dim];
            try ex.gate.copyEffectiveWeightInto(g_dst);
            try ex.up.copyEffectiveWeightInto(u_dst);
            const d_dst = w_dn[e * h_dim * inter_dim ..][0 .. h_dim * inter_dim];
            try ex.down.copyEffectiveWeightInto(d_dst);
            ex.gate.freeWeightBuffers();
            ex.up.freeWeightBuffers();
            ex.down.freeWeightBuffers();
        }
        var metal_w_gu = hi4_calib_accel.MetalWeightBuf.wrapAligned(w_gu_alloc);
        errdefer metal_w_gu.deinit();
        var metal_w_dn = hi4_calib_accel.MetalWeightBuf.wrapAligned(w_dn_alloc);
        errdefer metal_w_dn.deinit();

        return BatchedExpertsV6{
            .allocator = allocator,
            .num_experts = num_experts,
            .inter_dim = inter_dim,
            .h_dim = h_dim,
            .act = act,
            .gated = gated,
            .acc_fp32 = acc_fp32,
            .gu_rot_in = g0.rot_in,
            .gu_col_seed = g0.col_seed,
            .gu_col_off = g0.col_off,
            .gu_rfs_a = g0.rfs_a,
            .dn_rot_in = d0.rot_in,
            .dn_rot_out = d0.rot_out,
            .dn_outer_svh = d0.outer_svh,
            .dn_col_seed = d0.col_seed,
            .dn_col_off = d0.col_off,
            .dn_row_seed = d0.row_seed,
            .dn_row_off = d0.row_off,
            .dn_rfs_a = d0.rfs_a,
            .plain8_mask_gu = mask_gu,
            .plain8_mask_dn = mask_dn,
            .all_plain8_gu = all_p8_gu,
            .all_plain8_dn = all_p8_dn,
            .has_plain8_gu = has_gu,
            .has_plain8_dn = has_dn,
            .rs_gu = rs_gu,
            .rs_dn = rs_dn,
            .scale_mult_gu = sm_gu,
            .scale_mult_dn = sm_dn,
            .w_gu = w_gu,
            .w_dn = w_dn,
            .w_gu_alloc = w_gu_alloc,
            .w_dn_alloc = w_dn_alloc,
            .metal_w_gu = metal_w_gu,
            .metal_w_dn = metal_w_dn,
            .child_projs = child_projs,
            .child_plain8_flags = child_flags,
        };
    }

    /// Per-expert non-batched fallback constructor for p3sum expert sets.
    pub fn initUnbatched(
        allocator: std.mem.Allocator,
        experts: []const ExpertProjSet,
        act: Activation,
        gated: bool,
        acc_fp32: bool,
    ) !BatchedExpertsV6 {
        if (!p3sumFallbackEligible(experts)) return error.NotBatchableExperts;
        switch (act) {
            .silu => if (gated) return error.InvalidActivationMode,
            .clamped_swiglu => if (!gated) return error.InvalidActivationMode,
            .custom => {},
        }
        const num_experts = experts.len;
        const g0 = experts[0].gate;
        const d0 = experts[0].down;
        const inter_dim = g0.rows;
        const h_dim = g0.cols;
        if (inter_dim == 0 or h_dim == 0) return error.InvalidMatrixShape;

        const child_projs = try allocator.dupe(ExpertProjSet, experts);
        errdefer allocator.free(child_projs);
        const child_flags = try allocator.alloc(ChildPlain8Flags, num_experts);
        errdefer allocator.free(child_flags);
        const mask_gu = try allocator.alloc(bool, num_experts * 2 * inter_dim);
        errdefer allocator.free(mask_gu);
        const mask_dn = try allocator.alloc(bool, num_experts * h_dim);
        errdefer allocator.free(mask_dn);
        @memset(mask_gu, false);
        @memset(mask_dn, false);

        var all_p8_gu = true;
        var all_p8_dn = true;
        var has_gu = false;
        var has_dn = false;
        for (experts, 0..) |ex, e| {
            const g_p8 = ex.gate.isAllPlain8();
            const u_p8 = ex.up.isAllPlain8();
            const d_p8 = ex.down.isAllPlain8();
            child_flags[e] = .{ .gate = g_p8, .up = u_p8, .down = d_p8 };
            if (g_p8) {
                @memset(mask_gu[(e * 2 * inter_dim)..][0..inter_dim], true);
                has_gu = true;
            } else {
                all_p8_gu = false;
            }
            if (u_p8) {
                @memset(mask_gu[(e * 2 * inter_dim + inter_dim)..][0..inter_dim], true);
                has_gu = true;
            } else {
                all_p8_gu = false;
            }
            if (d_p8) {
                @memset(mask_dn[e * h_dim ..][0..h_dim], true);
                has_dn = true;
            } else {
                all_p8_dn = false;
            }
        }

        const rs_gu = try allocator.alloc(f32, num_experts * 2 * inter_dim);
        errdefer allocator.free(rs_gu);
        const rs_dn = try allocator.alloc(f32, num_experts * h_dim);
        errdefer allocator.free(rs_dn);
        const sm_gu = try allocator.alloc(f32, num_experts * 2 * inter_dim);
        errdefer allocator.free(sm_gu);
        const sm_dn = try allocator.alloc(f32, num_experts * h_dim);
        errdefer allocator.free(sm_dn);
        for (experts, 0..) |ex, e| {
            for (0..inter_dim) |r| {
                rs_gu[(e * 2 * inter_dim) + r] = ex.gate.row_scale[r];
                rs_gu[(e * 2 * inter_dim) + inter_dim + r] = ex.up.row_scale[r];
                sm_gu[(e * 2 * inter_dim) + r] = ex.gate.scale_mult[r];
                sm_gu[(e * 2 * inter_dim) + inter_dim + r] = ex.up.scale_mult[r];
            }
            for (0..h_dim) |r| {
                rs_dn[e * h_dim + r] = ex.down.row_scale[r];
                sm_dn[e * h_dim + r] = ex.down.scale_mult[r];
            }
        }

        const cb3_enabled = try allocator.alloc(bool, num_experts * 3);
        errdefer allocator.free(cb3_enabled);
        const cb3_grad_a = try allocator.alloc(f32, num_experts * 3 * 4);
        errdefer allocator.free(cb3_grad_a);
        const cb3_grad_b = try allocator.alloc(f32, num_experts * 3 * 4);
        errdefer allocator.free(cb3_grad_b);
        @memset(cb3_grad_a, 0.0);
        @memset(cb3_grad_b, 0.0);
        for (experts, 0..) |ex, e| {
            cb3_enabled[e * 3] = ex.gate.idx6_u8 != null and
                ex.gate.cb3_a_pos != null and ex.gate.cb3_b_pos != null;
            cb3_enabled[e * 3 + 1] = ex.up.idx6_u8 != null and
                ex.up.cb3_a_pos != null and ex.up.cb3_b_pos != null;
            cb3_enabled[e * 3 + 2] = ex.down.idx6_u8 != null and
                ex.down.cb3_a_pos != null and ex.down.cb3_b_pos != null;
        }

        return BatchedExpertsV6{
            .allocator = allocator,
            .num_experts = num_experts,
            .inter_dim = inter_dim,
            .h_dim = h_dim,
            .act = act,
            .gated = gated,
            .acc_fp32 = acc_fp32,
            .gu_rot_in = g0.rot_in,
            .gu_col_seed = g0.col_seed,
            .gu_col_off = g0.col_off,
            .gu_rfs_a = g0.rfs_a,
            .dn_rot_in = d0.rot_in,
            .dn_rot_out = d0.rot_out,
            .dn_outer_svh = d0.outer_svh,
            .dn_col_seed = d0.col_seed,
            .dn_col_off = d0.col_off,
            .dn_row_seed = d0.row_seed,
            .dn_row_off = d0.row_off,
            .dn_rfs_a = d0.rfs_a,
            .plain8_mask_gu = mask_gu,
            .plain8_mask_dn = mask_dn,
            .all_plain8_gu = all_p8_gu,
            .all_plain8_dn = all_p8_dn,
            .has_plain8_gu = has_gu,
            .has_plain8_dn = has_dn,
            .rs_gu = rs_gu,
            .rs_dn = rs_dn,
            .scale_mult_gu = sm_gu,
            .scale_mult_dn = sm_dn,
            .w_gu = &.{},
            .w_dn = &.{},
            .child_projs = child_projs,
            .child_plain8_flags = child_flags,
            .unbatched = true,
            .cb3_enabled = cb3_enabled,
            .cb3_grad_a = cb3_grad_a,
            .cb3_grad_b = cb3_grad_b,
        };
    }

    pub fn deinit(self: *BatchedExpertsV6) void {
        self.metal_w_gu.deinit();
        self.metal_w_dn.deinit();
        self.allocator.free(self.child_projs);
        self.allocator.free(self.child_plain8_flags);
        self.allocator.free(self.plain8_mask_gu);
        self.allocator.free(self.plain8_mask_dn);
        self.allocator.free(self.rs_gu);
        self.allocator.free(self.rs_dn);
        self.allocator.free(self.scale_mult_gu);
        self.allocator.free(self.scale_mult_dn);
        if (self.w_gu_alloc.len != 0) {
            self.allocator.free(self.w_gu_alloc);
        } else if (self.w_gu.len != 0) {
            self.allocator.free(self.w_gu);
        }
        if (self.w_dn_alloc.len != 0) {
            self.allocator.free(self.w_dn_alloc);
        } else if (self.w_dn.len != 0) {
            self.allocator.free(self.w_dn);
        }
        if (self.cb3_enabled) |s| self.allocator.free(s);
        if (self.cb3_grad_a) |s| self.allocator.free(s);
        if (self.cb3_grad_b) |s| self.allocator.free(s);
        self.* = undefined;
    }

    pub fn isUnbatched(self: *const BatchedExpertsV6) bool {
        return self.unbatched;
    }

    pub fn setCb3GradEnabled(self: *BatchedExpertsV6, expert: usize, proj: usize, enabled: bool) void {
        if (!self.unbatched or expert >= self.num_experts or proj >= 3) return;
        if (self.cb3_enabled) |flags| flags[expert * 3 + proj] = enabled;
    }

    /// Materialize the dense expert weight snapshot expected by `TeacherLayer`.
    /// Only called around teacher target generation; normal fallback
    /// forward/backward keeps decoding through the child `QadLinear`s.
    pub fn materializeEffectiveWeights(self: *BatchedExpertsV6) !void {
        if (!self.unbatched or self.w_gu.len != 0 or self.w_dn.len != 0) return;
        self.syncToWrapped();
        const E = self.num_experts;
        const I = self.inter_dim;
        const H = self.h_dim;
        const w_gu = try self.allocator.alloc(f32, E * 2 * I * H);
        errdefer self.allocator.free(w_gu);
        const w_dn = try self.allocator.alloc(f32, E * H * I);
        errdefer self.allocator.free(w_dn);
        for (self.child_projs, 0..) |ex, e| {
            const gu_base = e * 2 * I * H;
            try ex.gate.buildEffectiveWeight(w_gu[gu_base..][0 .. I * H]);
            try ex.up.buildEffectiveWeight(w_gu[gu_base + I * H ..][0 .. I * H]);
            try ex.down.buildEffectiveWeight(w_dn[e * H * I ..][0 .. H * I]);
        }
        self.w_gu = w_gu;
        self.w_dn = w_dn;
    }

    pub fn releaseEffectiveWeights(self: *BatchedExpertsV6) void {
        if (!self.unbatched) return;
        if (self.w_gu.len != 0) {
            self.allocator.free(self.w_gu);
            self.w_gu = &.{};
        }
        if (self.w_dn.len != 0) {
            self.allocator.free(self.w_dn);
            self.w_dn = &.{};
        }
    }

    fn cb3EnabledAt(self: *const BatchedExpertsV6, idx: usize) bool {
        const flags = self.cb3_enabled orelse return false;
        return idx < flags.len and flags[idx];
    }

    pub fn clampParams(self: *BatchedExpertsV6) void {
        for (self.scale_mult_gu) |*v| v.* = clampF32(v.*, QAD_SCALE_MIN, QAD_SCALE_MAX);
        for (self.scale_mult_dn) |*v| v.* = clampF32(v.*, QAD_SCALE_MIN, QAD_SCALE_MAX);
        if (self.has_plain8_gu) {
            for (self.plain8_mask_gu, 0..) |m, i| {
                if (m) self.scale_mult_gu[i] = 1.0;
            }
        }
        if (self.has_plain8_dn) {
            for (self.plain8_mask_dn, 0..) |m, i| {
                if (m) self.scale_mult_dn[i] = 1.0;
            }
        }
        if (self.unbatched) {
            for (self.child_projs) |ex| {
                ex.gate.clampParams();
                ex.up.clampParams();
                ex.down.clampParams();
            }
        }
    }

    pub fn syncToWrapped(self: *const BatchedExpertsV6) void {
        for (self.child_projs, 0..) |ex, e| {
            const fl = self.child_plain8_flags[e];
            const gu_base = e * 2 * self.inter_dim;
            if (!fl.gate) {
                @memcpy(ex.gate.scale_mult, self.scale_mult_gu[gu_base..][0..self.inter_dim]);
            }
            if (!fl.up) {
                @memcpy(ex.up.scale_mult, self.scale_mult_gu[gu_base + self.inter_dim ..][0..self.inter_dim]);
            }
            if (!fl.down) {
                @memcpy(ex.down.scale_mult, self.scale_mult_dn[e * self.h_dim ..][0..self.h_dim]);
            }
        }
    }

    fn actForwardOne(self: *const BatchedExpertsV6, gate: f32, up: f32) f32 {
        if (self.gated) {
            return switch (self.act) {
                .clamped_swiglu => |limit| clampedSwiGluFwd(gate, up, limit),
                .custom => |c| c.fwd_gated(c.ctx, gate, up),
                .silu => siluF32(gate),
            };
        }
        const a: f32 = switch (self.act) {
            .silu => siluF32(gate),
            .custom => |c| c.fwd_ungated(c.ctx, gate),
            .clamped_swiglu => |limit| clampedSwiGluFwd(gate, up, limit),
        };
        return a * up;
    }

    fn actBackwardOne(self: *const BatchedExpertsV6, gate: f32, up: f32, grad_h: f32, d_gate: *f32, d_up: *f32) void {
        if (self.gated) {
            switch (self.act) {
                .clamped_swiglu => |limit| clampedSwiGluBwd(gate, up, limit, grad_h, d_gate, d_up),
                .custom => |c| c.bwd_gated(c.ctx, gate, up, grad_h, d_gate, d_up),
                .silu => {
                    d_gate.* = grad_h * up * siluGradF32(gate);
                    d_up.* = grad_h * siluF32(gate);
                },
            }
            return;
        }
        switch (self.act) {
            .silu => {
                d_gate.* = grad_h * up * siluGradF32(gate);
                d_up.* = grad_h * siluF32(gate);
            },
            .custom => |c| {
                d_gate.* = c.bwd_ungated(c.ctx, gate, grad_h) * up;
                d_up.* = grad_h * c.fwd_ungated(c.ctx, gate);
            },
            .clamped_swiglu => |limit| {
                var dg: f32 = 0.0;
                var du: f32 = 0.0;
                clampedSwiGluBwd(gate, up, limit, grad_h, &dg, &du);
                d_gate.* = dg;
                d_up.* = du;
            },
        }
    }

    fn forwardUnbatchedImpl(
        self: *const BatchedExpertsV6,
        allocator: std.mem.Allocator,
        hidden: []const f32,
        tokens: usize,
        topk_index: []const u32,
        topk_weights: []const f32,
        k: usize,
        want_grad: bool,
    ) !BatchedForwardResult {
        const H = self.h_dim;
        const I = self.inter_dim;
        const total = tokens * k;
        if (hidden.len != tokens * H) return error.InvalidInputShape;
        if (topk_index.len != total or topk_weights.len != total) return error.InvalidInputShape;
        self.syncToWrapped();

        const out = try allocator.alloc(f32, tokens * H);
        errdefer allocator.free(out);
        @memset(out, 0.0);

        var routing = try computeRouting(allocator, tokens, k, self.num_experts, topk_index);
        defer if (!want_grad) routing.deinit();
        errdefer if (want_grad) routing.deinit();

        var cache_hidden: ?[]f32 = null;
        errdefer if (cache_hidden) |s| allocator.free(s);
        var cache_topk: ?[]f32 = null;
        errdefer if (cache_topk) |s| allocator.free(s);
        if (want_grad) {
            cache_hidden = try allocator.dupe(f32, hidden);
            cache_topk = try allocator.dupe(f32, topk_weights);
        }

        const x_buf = try allocator.alloc(f32, total * H);
        defer allocator.free(x_buf);
        const h_buf = try allocator.alloc(f32, total * I);
        defer allocator.free(h_buf);

        var p: usize = 0;
        while (p < total) {
            const e: usize = routing.expert[p];
            var end = p + 1;
            while (end < total and routing.expert[end] == e) : (end += 1) {}
            const n = end - p;
            if (e >= self.num_experts) return error.InvalidExpertIndex;
            const ex = self.child_projs[e];
            const x_e = x_buf[0 .. n * H];
            for (0..n) |j| {
                const t: usize = routing.src_tok[p + j];
                @memcpy(x_e[j * H ..][0..H], hidden[t * H ..][0..H]);
            }
            const h_e = h_buf[0 .. n * I];
            if (want_grad) {
                var g_res = try ex.gate.forwardGrad(allocator, x_e, n);
                defer g_res.deinit();
                var u_res = try ex.up.forwardGrad(allocator, x_e, n);
                defer u_res.deinit();
                for (0..n) |j| {
                    for (0..I) |l| {
                        h_e[j * I + l] = self.actForwardOne(
                            g_res.out[j * I + l],
                            u_res.out[j * I + l],
                        );
                    }
                }
                var d_res = try ex.down.forwardGrad(allocator, h_e, n);
                defer d_res.deinit();
                for (0..n) |j| {
                    const t: usize = routing.src_tok[p + j];
                    const slot: usize = routing.src_pos[p + j];
                    const w = topk_weights[t * k + slot];
                    const yrow = d_res.out[j * H ..][0..H];
                    for (0..H) |r| out[t * H + r] += yrow[r] * w;
                }
            } else {
                const g_out = try ex.gate.forwardNoGrad(allocator, x_e, n);
                defer allocator.free(g_out);
                const u_out = try ex.up.forwardNoGrad(allocator, x_e, n);
                defer allocator.free(u_out);
                for (0..n) |j| {
                    for (0..I) |l| {
                        h_e[j * I + l] = self.actForwardOne(
                            g_out[j * I + l],
                            u_out[j * I + l],
                        );
                    }
                }
                const d_out = try ex.down.forwardNoGrad(allocator, h_e, n);
                defer allocator.free(d_out);
                for (0..n) |j| {
                    const t: usize = routing.src_tok[p + j];
                    const slot: usize = routing.src_pos[p + j];
                    const w = topk_weights[t * k + slot];
                    const yrow = d_out[j * H ..][0..H];
                    for (0..H) |r| out[t * H + r] += yrow[r] * w;
                }
            }
            p = end;
        }

        if (!want_grad) {
            return BatchedForwardResult{ .allocator = allocator, .out = out, .cache = null };
        }
        const g_x = try allocator.alloc(f32, 0);
        errdefer allocator.free(g_x);
        const g_h = try allocator.alloc(f32, 0);
        errdefer allocator.free(g_h);
        const gu_raw = try allocator.alloc(f32, 0);
        errdefer allocator.free(gu_raw);
        const gu_out = try allocator.alloc(f32, 0);
        errdefer allocator.free(gu_out);
        const y_pre = try allocator.alloc(f32, 0);
        errdefer allocator.free(y_pre);
        const y_out = try allocator.alloc(f32, 0);
        errdefer allocator.free(y_out);
        const src_tok = routing.src_tok;
        const src_pos = routing.src_pos;
        const expert = routing.expert;
        return BatchedForwardResult{
            .allocator = allocator,
            .out = out,
            .cache = BatchedForwardCache{
                .allocator = allocator,
                .tokens = tokens,
                .k = k,
                .h_dim = H,
                .inter_dim = I,
                .src_tok = src_tok,
                .src_pos = src_pos,
                .expert = expert,
                .g_x = g_x,
                .g_h = g_h,
                .gu_raw = gu_raw,
                .gu_out = gu_out,
                .y_pre = y_pre,
                .y_out = y_out,
                .topk_w = cache_topk.?,
                .hidden = cache_hidden.?,
                .unbatched = true,
            },
        };
    }

    const ExpertSegment = struct {
        start: usize,
        end: usize,
        expert: usize,
    };

    fn collectExpertSegments(
        allocator: std.mem.Allocator,
        experts: []const u32,
        total: usize,
    ) !struct { segs: []ExpertSegment, max_n: usize } {
        var segs = std.ArrayList(ExpertSegment).empty;
        errdefer segs.deinit(allocator);
        var max_n: usize = 0;
        var p: usize = 0;
        while (p < total) {
            const e: usize = experts[p];
            var end = p + 1;
            while (end < total and experts[end] == e) : (end += 1) {}
            const n = end - p;
            if (n > max_n) max_n = n;
            try segs.append(allocator, .{ .start = p, .end = end, .expert = e });
            p = end;
        }
        return .{ .segs = try segs.toOwnedSlice(allocator), .max_n = max_n };
    }

    /// C[m, n] = A[m, k] @ B[n, k]^T using 2x4 @Vector(8, f32) register tiling
    /// for larger matrices and exact left-to-right f32 order for tiny test shapes.
    fn simdMatmulTransposeB(a: []const f32, b: []const f32, c: []f32, m: usize, n: usize, k: usize) void {
        if ((m *| n *| k) < 131072) {
            for (0..m) |r| {
                const ar = a[r * k ..][0..k];
                const cr = c[r * n ..][0..n];
                for (0..n) |o| {
                    const bo = b[o * k ..][0..k];
                    var acc: f32 = 0.0;
                    for (0..k) |l| acc += ar[l] * bo[l];
                    cr[o] = acc;
                }
            }
            return;
        }
        const Vec = @Vector(8, f32);
        var r: usize = 0;
        while (r + 2 <= m) : (r += 2) {
            const a0 = a[r * k ..][0..k];
            const a1 = a[(r + 1) * k ..][0..k];
            const c0 = c[r * n ..][0..n];
            const c1 = c[(r + 1) * n ..][0..n];
            var o: usize = 0;
            while (o + 4 <= n) : (o += 4) {
                const b0 = b[o * k ..][0..k];
                const b1 = b[(o + 1) * k ..][0..k];
                const b2 = b[(o + 2) * k ..][0..k];
                const b3 = b[(o + 3) * k ..][0..k];
                var v00: Vec = @splat(0.0);
                var v01: Vec = @splat(0.0);
                var v02: Vec = @splat(0.0);
                var v03: Vec = @splat(0.0);
                var v10: Vec = @splat(0.0);
                var v11: Vec = @splat(0.0);
                var v12: Vec = @splat(0.0);
                var v13: Vec = @splat(0.0);
                var l: usize = 0;
                while (l + 8 <= k) : (l += 8) {
                    const av0: Vec = a0[l..][0..8].*;
                    const av1: Vec = a1[l..][0..8].*;
                    const bv0: Vec = b0[l..][0..8].*;
                    const bv1: Vec = b1[l..][0..8].*;
                    const bv2: Vec = b2[l..][0..8].*;
                    const bv3: Vec = b3[l..][0..8].*;
                    v00 = @mulAdd(Vec, av0, bv0, v00);
                    v01 = @mulAdd(Vec, av0, bv1, v01);
                    v02 = @mulAdd(Vec, av0, bv2, v02);
                    v03 = @mulAdd(Vec, av0, bv3, v03);
                    v10 = @mulAdd(Vec, av1, bv0, v10);
                    v11 = @mulAdd(Vec, av1, bv1, v11);
                    v12 = @mulAdd(Vec, av1, bv2, v12);
                    v13 = @mulAdd(Vec, av1, bv3, v13);
                }
                var s00: f32 = @reduce(.Add, v00);
                var s01: f32 = @reduce(.Add, v01);
                var s02: f32 = @reduce(.Add, v02);
                var s03: f32 = @reduce(.Add, v03);
                var s10: f32 = @reduce(.Add, v10);
                var s11: f32 = @reduce(.Add, v11);
                var s12: f32 = @reduce(.Add, v12);
                var s13: f32 = @reduce(.Add, v13);
                while (l < k) : (l += 1) {
                    s00 += a0[l] * b0[l];
                    s01 += a0[l] * b1[l];
                    s02 += a0[l] * b2[l];
                    s03 += a0[l] * b3[l];
                    s10 += a1[l] * b0[l];
                    s11 += a1[l] * b1[l];
                    s12 += a1[l] * b2[l];
                    s13 += a1[l] * b3[l];
                }
                c0[o] = s00;
                c0[o + 1] = s01;
                c0[o + 2] = s02;
                c0[o + 3] = s03;
                c1[o] = s10;
                c1[o + 1] = s11;
                c1[o + 2] = s12;
                c1[o + 3] = s13;
            }
            while (o < n) : (o += 1) {
                const bo = b[o * k ..][0..k];
                var v0: Vec = @splat(0.0);
                var v1: Vec = @splat(0.0);
                var l: usize = 0;
                while (l + 8 <= k) : (l += 8) {
                    const bv: Vec = bo[l..][0..8].*;
                    v0 = @mulAdd(Vec, a0[l..][0..8].*, bv, v0);
                    v1 = @mulAdd(Vec, a1[l..][0..8].*, bv, v1);
                }
                var s0: f32 = @reduce(.Add, v0);
                var s1: f32 = @reduce(.Add, v1);
                while (l < k) : (l += 1) {
                    s0 += a0[l] * bo[l];
                    s1 += a1[l] * bo[l];
                }
                c0[o] = s0;
                c1[o] = s1;
            }
        }
        while (r < m) : (r += 1) {
            const ar = a[r * k ..][0..k];
            const cr = c[r * n ..][0..n];
            var o: usize = 0;
            while (o + 4 <= n) : (o += 4) {
                const b0 = b[o * k ..][0..k];
                const b1 = b[(o + 1) * k ..][0..k];
                const b2 = b[(o + 2) * k ..][0..k];
                const b3 = b[(o + 3) * k ..][0..k];
                var v0: Vec = @splat(0.0);
                var v1: Vec = @splat(0.0);
                var v2: Vec = @splat(0.0);
                var v3: Vec = @splat(0.0);
                var l: usize = 0;
                while (l + 8 <= k) : (l += 8) {
                    const av: Vec = ar[l..][0..8].*;
                    v0 = @mulAdd(Vec, av, b0[l..][0..8].*, v0);
                    v1 = @mulAdd(Vec, av, b1[l..][0..8].*, v1);
                    v2 = @mulAdd(Vec, av, b2[l..][0..8].*, v2);
                    v3 = @mulAdd(Vec, av, b3[l..][0..8].*, v3);
                }
                var s0: f32 = @reduce(.Add, v0);
                var s1: f32 = @reduce(.Add, v1);
                var s2: f32 = @reduce(.Add, v2);
                var s3: f32 = @reduce(.Add, v3);
                while (l < k) : (l += 1) {
                    s0 += ar[l] * b0[l];
                    s1 += ar[l] * b1[l];
                    s2 += ar[l] * b2[l];
                    s3 += ar[l] * b3[l];
                }
                cr[o] = s0;
                cr[o + 1] = s1;
                cr[o + 2] = s2;
                cr[o + 3] = s3;
            }
            while (o < n) : (o += 1) {
                const bo = b[o * k ..][0..k];
                var v: Vec = @splat(0.0);
                var l: usize = 0;
                while (l + 8 <= k) : (l += 8) {
                    v = @mulAdd(Vec, ar[l..][0..8].*, bo[l..][0..8].*, v);
                }
                var s: f32 = @reduce(.Add, v);
                while (l < k) : (l += 1) s += ar[l] * bo[l];
                cr[o] = s;
            }
        }
    }

    /// C[m, col_dim] = A[m, row_dim] @ W[row_dim, col_dim] via sequential W-row SIMD FMA.
    fn simdMatmulTransLeft(a: []const f32, w: []const f32, c: []f32, m: usize, row_dim: usize, col_dim: usize) void {
        const Vec = @Vector(8, f32);
        @memset(c[0 .. m * col_dim], 0.0);
        var j: usize = 0;
        while (j + 2 <= m) : (j += 2) {
            const a0 = a[j * row_dim ..][0..row_dim];
            const a1 = a[(j + 1) * row_dim ..][0..row_dim];
            const c0 = c[j * col_dim ..][0..col_dim];
            const c1 = c[(j + 1) * col_dim ..][0..col_dim];
            for (0..row_dim) |r| {
                const s0: Vec = @splat(a0[r]);
                const s1: Vec = @splat(a1[r]);
                const wr = w[r * col_dim ..][0..col_dim];
                var l: usize = 0;
                while (l + 8 <= col_dim) : (l += 8) {
                    const wv: Vec = wr[l..][0..8].*;
                    c0[l..][0..8].* = @mulAdd(Vec, s0, wv, c0[l..][0..8].*);
                    c1[l..][0..8].* = @mulAdd(Vec, s1, wv, c1[l..][0..8].*);
                }
                while (l < col_dim) : (l += 1) {
                    c0[l] += a0[r] * wr[l];
                    c1[l] += a1[r] * wr[l];
                }
            }
        }
        while (j < m) : (j += 1) {
            const aj = a[j * row_dim ..][0..row_dim];
            const cj = c[j * col_dim ..][0..col_dim];
            for (0..row_dim) |r| {
                const s: Vec = @splat(aj[r]);
                const wr = w[r * col_dim ..][0..col_dim];
                var l: usize = 0;
                while (l + 8 <= col_dim) : (l += 8) {
                    cj[l..][0..8].* = @mulAdd(Vec, s, wr[l..][0..8].*, cj[l..][0..8].*);
                }
                while (l < col_dim) : (l += 1) cj[l] += aj[r] * wr[l];
            }
        }
    }

    const BatchedFwdWorker = struct {
        self: *const BatchedExpertsV6,
        segs: []const ExpertSegment,
        max_n: usize,
        routing: *const Routing,
        x_q: []const f32,
        dx_opt: ?[]const f32,
        topk_weights: []const f32,
        k: usize,
        want_grad: bool,
        cache_g_h: ?[]f32,
        cache_gu_raw: ?[]f32,
        cache_gu_out: ?[]f32,
        cache_y_pre: ?[]f32,
        cache_y_out: ?[]f32,
        slot_out: []f32,
        next_seg: *std.atomic.Value(usize),
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            const self = ctx.self;
            const H = self.h_dim;
            const I = self.inter_dim;
            const alloc = std.heap.c_allocator;

            const x_e = alloc.alloc(f32, ctx.max_n * H) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(x_e);
            const gu_raw_e = alloc.alloc(f32, ctx.max_n * 2 * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(gu_raw_e);
            const gu_out_e = alloc.alloc(f32, ctx.max_n * 2 * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(gu_out_e);
            const h_e = alloc.alloc(f32, ctx.max_n * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(h_e);
            const h_q_e = alloc.alloc(f32, ctx.max_n * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(h_q_e);
            const dh_e = alloc.alloc(f32, ctx.max_n) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(dh_e);
            const h_g_e = alloc.alloc(f32, if (ctx.want_grad) ctx.max_n * I else 0) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(h_g_e);
            const y_raw_e = alloc.alloc(f32, ctx.max_n * H) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(y_raw_e);
            const y_out_e = alloc.alloc(f32, ctx.max_n * H) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(y_out_e);
            const eff_gu_buf = alloc.alloc(f32, 2 * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(eff_gu_buf);
            const eff_dn_buf = alloc.alloc(f32, H) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(eff_dn_buf);

            while (true) {
                const si = ctx.next_seg.fetchAdd(1, .monotonic);
                if (si >= ctx.segs.len) break;
                const seg = ctx.segs[si];
                const n = seg.end - seg.start;
                const e = seg.expert;

                for (0..n) |j| {
                    const t: usize = ctx.routing.src_tok[seg.start + j];
                    @memcpy(x_e[j * H ..][0..H], ctx.x_q[t * H ..][0..H]);
                }

                const gu_base = e * 2 * I * H;
                simdMatmulTransposeB(x_e[0 .. n * H], self.w_gu[gu_base..][0 .. 2 * I * H], gu_raw_e[0 .. n * 2 * I], n, 2 * I, H);

                for (0..2 * I) |r| {
                    const masked = self.plain8_mask_gu[e * 2 * I + r];
                    const sm = if (masked) 1.0 else self.scale_mult_gu[e * 2 * I + r];
                    eff_gu_buf[r] = self.rs_gu[e * 2 * I + r] * sm;
                }
                for (0..n) |j| {
                    const gr = gu_raw_e[j * 2 * I ..][0 .. 2 * I];
                    const go = gu_out_e[j * 2 * I ..][0 .. 2 * I];
                    if (!ctx.want_grad) {
                        const t: usize = ctx.routing.src_tok[seg.start + j];
                        const dxt = ctx.dx_opt.?[t];
                        for (0..2 * I) |r| {
                            gr[r] *= dxt;
                            go[r] = gr[r] * eff_gu_buf[r];
                        }
                    } else {
                        for (0..2 * I) |r| go[r] = gr[r] * eff_gu_buf[r];
                    }
                    for (0..I) |l| h_e[j * I + l] = self.actForwardOne(go[l], go[I + l]);
                }
                if (ctx.want_grad) {
                    @memcpy(ctx.cache_gu_raw.?[seg.start * 2 * I ..][0 .. n * 2 * I], gu_raw_e[0 .. n * 2 * I]);
                    @memcpy(ctx.cache_gu_out.?[seg.start * 2 * I ..][0 .. n * 2 * I], gu_out_e[0 .. n * 2 * I]);
                }

                rotActivationInPlace(h_e[0 .. n * I], n, I, self.dn_col_seed, self.dn_col_off, self.dn_rot_in) catch |err| {
                    ctx.err = err;
                    return;
                };
                if (ctx.want_grad) {
                    rfsActPertokForward(h_e[0 .. n * I], n, I, self.dn_rfs_a, h_q_e[0 .. n * I], h_g_e[0 .. n * I]) catch |err| {
                        ctx.err = err;
                        return;
                    };
                    @memcpy(ctx.cache_g_h.?[seg.start * I ..][0 .. n * I], h_g_e[0 .. n * I]);
                } else {
                    quantizeActivationPertokNoGrad(h_e[0 .. n * I], n, I, h_q_e[0 .. n * I], dh_e[0..n]) catch |err| {
                        ctx.err = err;
                        return;
                    };
                }

                const dn_base = e * H * I;
                simdMatmulTransposeB(h_q_e[0 .. n * I], self.w_dn[dn_base..][0 .. H * I], y_raw_e[0 .. n * H], n, H, I);
                if (!ctx.want_grad) {
                    for (0..n) |j| {
                        const dh = dh_e[j];
                        for (y_raw_e[j * H ..][0..H]) |*v| v.* *= dh;
                    }
                }
                for (0..H) |r| {
                    const masked = self.plain8_mask_dn[e * H + r];
                    const sm = if (masked) 1.0 else self.scale_mult_dn[e * H + r];
                    eff_dn_buf[r] = self.rs_dn[e * H + r] * sm;
                }
                if (self.dn_outer_svh) {
                    if (self.dn_rot_out > 1) {
                        unrotOutputInPlace(y_raw_e[0 .. n * H], n, H, self.dn_row_seed, self.dn_row_off, self.dn_rot_out) catch |err| {
                            ctx.err = err;
                            return;
                        };
                    }
                    if (ctx.want_grad) {
                        @memcpy(ctx.cache_y_pre.?[seg.start * H ..][0 .. n * H], y_raw_e[0 .. n * H]);
                    }
                    for (0..n) |j| {
                        for (0..H) |r| y_out_e[j * H + r] = y_raw_e[j * H + r] * eff_dn_buf[r];
                    }
                } else {
                    if (ctx.want_grad) {
                        @memcpy(ctx.cache_y_pre.?[seg.start * H ..][0 .. n * H], y_raw_e[0 .. n * H]);
                    }
                    for (0..n) |j| {
                        for (0..H) |r| y_out_e[j * H + r] = y_raw_e[j * H + r] * eff_dn_buf[r];
                    }
                    if (self.dn_rot_out > 1) {
                        unrotOutputInPlace(y_out_e[0 .. n * H], n, H, self.dn_row_seed, self.dn_row_off, self.dn_rot_out) catch |err| {
                            ctx.err = err;
                            return;
                        };
                    }
                }
                if (ctx.want_grad) {
                    @memcpy(ctx.cache_y_out.?[seg.start * H ..][0 .. n * H], y_out_e[0 .. n * H]);
                }
                for (0..n) |j| {
                    const p = seg.start + j;
                    const t: usize = ctx.routing.src_tok[p];
                    const slot: usize = ctx.routing.src_pos[p];
                    const w = ctx.topk_weights[t * ctx.k + slot];
                    const dst = ctx.slot_out[p * H ..][0..H];
                    const src = y_out_e[j * H ..][0..H];
                    const wv: @Vector(8, f32) = @splat(w);
                    var r: usize = 0;
                    while (r + 8 <= H) : (r += 8) {
                        dst[r..][0..8].* = @as(@Vector(8, f32), src[r..][0..8].*) * wv;
                    }
                    while (r < H) : (r += 1) dst[r] = src[r] * w;
                }
            }
        }
    };

    const BatchedBwdWorker = struct {
        self: *const BatchedExpertsV6,
        segs: []const ExpertSegment,
        max_n: usize,
        cache: *const BatchedForwardCache,
        grad_out: []const f32,
        grads: *BatchedExpertsGrads,
        slot_gh: []f32,
        next_seg: *std.atomic.Value(usize),
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            const self = ctx.self;
            const cache = ctx.cache;
            const k = cache.k;
            const H = self.h_dim;
            const I = self.inter_dim;
            const alloc = std.heap.c_allocator;

            const buf_h_e = alloc.alloc(f32, ctx.max_n * H) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(buf_h_e);
            const grad_h_e = alloc.alloc(f32, ctx.max_n * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(grad_h_e);
            const grad_gu_e = alloc.alloc(f32, ctx.max_n * 2 * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(grad_gu_e);
            const eff_dn_buf = alloc.alloc(f32, H) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(eff_dn_buf);
            const eff_gu_buf = alloc.alloc(f32, 2 * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(eff_gu_buf);

            while (true) {
                const si = ctx.next_seg.fetchAdd(1, .monotonic);
                if (si >= ctx.segs.len) break;
                const seg = ctx.segs[si];
                const n = seg.end - seg.start;
                const e = seg.expert;

                for (0..H) |r| {
                    const masked = self.plain8_mask_dn[e * H + r];
                    const sm = if (masked) 1.0 else self.scale_mult_dn[e * H + r];
                    eff_dn_buf[r] = self.rs_dn[e * H + r] * sm;
                }
                for (0..2 * I) |r| {
                    const masked = self.plain8_mask_gu[e * 2 * I + r];
                    const sm = if (masked) 1.0 else self.scale_mult_gu[e * 2 * I + r];
                    eff_gu_buf[r] = self.rs_gu[e * 2 * I + r] * sm;
                }

                for (0..n) |j| {
                    const p = seg.start + j;
                    const t: usize = cache.src_tok[p];
                    const slot: usize = cache.src_pos[p];
                    const w = cache.topk_w[t * k + slot];
                    if (ctx.grads.grad_topk_w) |gtw| {
                        var acc: f32 = 0.0;
                        for (0..H) |r| acc += ctx.grad_out[t * H + r] * cache.y_out[p * H + r];
                        gtw[t * k + slot] += acc;
                    }
                    const bh = buf_h_e[j * H ..][0..H];
                    if (self.dn_outer_svh) {
                        for (0..H) |r| {
                            const g = ctx.grad_out[t * H + r] * w;
                            bh[r] = g * eff_dn_buf[r];
                            if (!self.plain8_mask_dn[e * H + r]) {
                                ctx.grads.scale_mult_dn[e * H + r] += g * cache.y_pre[p * H + r] * self.rs_dn[e * H + r];
                            }
                        }
                    } else {
                        for (0..H) |r| bh[r] = ctx.grad_out[t * H + r] * w;
                    }
                }
                if (self.dn_rot_out > 1) {
                    unrotOutputBackwardInPlace(buf_h_e[0 .. n * H], n, H, self.dn_row_seed, self.dn_row_off, self.dn_rot_out) catch |err| {
                        ctx.err = err;
                        return;
                    };
                }
                if (!self.dn_outer_svh) {
                    for (0..n) |j| {
                        const p = seg.start + j;
                        const bh = buf_h_e[j * H ..][0..H];
                        for (0..H) |r| {
                            const gm = bh[r];
                            if (!self.plain8_mask_dn[e * H + r]) {
                                ctx.grads.scale_mult_dn[e * H + r] += gm * cache.y_pre[p * H + r] * self.rs_dn[e * H + r];
                            }
                            bh[r] = gm * eff_dn_buf[r];
                        }
                    }
                }

                const dn_base = e * H * I;
                simdMatmulTransLeft(buf_h_e[0 .. n * H], self.w_dn[dn_base..][0 .. H * I], grad_h_e[0 .. n * I], n, H, I);
                for (0..n * I) |idx| grad_h_e[idx] *= cache.g_h[seg.start * I + idx];
                rotActivationBackwardInPlace(grad_h_e[0 .. n * I], n, I, self.dn_col_seed, self.dn_col_off, self.dn_rot_in) catch |err| {
                    ctx.err = err;
                    return;
                };

                for (0..n) |j| {
                    const p = seg.start + j;
                    const g_gu = grad_gu_e[j * 2 * I ..][0 .. 2 * I];
                    for (0..I) |l| {
                        const gate = cache.gu_out[p * 2 * I + l];
                        const up = cache.gu_out[p * 2 * I + I + l];
                        var dg: f32 = 0.0;
                        var du: f32 = 0.0;
                        self.actBackwardOne(gate, up, grad_h_e[j * I + l], &dg, &du);
                        g_gu[l] = dg;
                        g_gu[I + l] = du;
                    }
                    for (0..2 * I) |r| {
                        const g_go = g_gu[r];
                        if (!self.plain8_mask_gu[e * 2 * I + r]) {
                            ctx.grads.scale_mult_gu[e * 2 * I + r] += g_go * cache.gu_raw[p * 2 * I + r] * self.rs_gu[e * 2 * I + r];
                        }
                        g_gu[r] = g_go * eff_gu_buf[r];
                    }
                }

                if (ctx.grads.grad_hidden != null) {
                    const gu_base = e * 2 * I * H;
                    simdMatmulTransLeft(grad_gu_e[0 .. n * 2 * I], self.w_gu[gu_base..][0 .. 2 * I * H], ctx.slot_gh[seg.start * H ..][0 .. n * H], n, 2 * I, H);
                }
            }
        }
    };

    fn forwardMetal(
        self: *const BatchedExpertsV6,
        allocator: std.mem.Allocator,
        routing: *const Routing,
        segs: []const ExpertSegment,
        x_q: []const f32,
        dx_opt: ?[]const f32,
        topk_weights: []const f32,
        k: usize,
        want_grad: bool,
        cache_g_h: ?[]f32,
        cache_gu_raw: ?[]f32,
        cache_gu_out: ?[]f32,
        cache_y_pre: ?[]f32,
        cache_y_out: ?[]f32,
        slot_out: []f32,
    ) !bool {
        const H = self.h_dim;
        const I = self.inter_dim;
        const total = routing.src_tok.len;
        if (segs.len == 0 or !hi4_calib_accel.metalBatchedAvailable(@max(2 * I, H), @max(H, I))) {
            return false;
        }

        const segs_gu = try allocator.alloc(hi4_calib_accel.BatchedGemmSeg, segs.len);
        defer allocator.free(segs_gu);
        const segs_dn = try allocator.alloc(hi4_calib_accel.BatchedGemmSeg, segs.len);
        defer allocator.free(segs_dn);
        for (segs, 0..) |seg, si| {
            const n: u32 = @intCast(seg.end - seg.start);
            segs_gu[si] = .{
                .a_elem_off = @intCast(seg.start * H),
                .w_elem_off = @as(u64, seg.expert) * @as(u64, 2 * I * H),
                .c_elem_off = @intCast(seg.start * 2 * I),
                .m = n,
            };
            segs_dn[si] = .{
                .a_elem_off = @intCast(seg.start * I),
                .w_elem_off = @as(u64, seg.expert) * @as(u64, H * I),
                .c_elem_off = @intCast(seg.start * H),
                .m = n,
            };
        }

        const x_all = try allocator.alloc(f32, total * H);
        defer allocator.free(x_all);
        for (0..total) |p| {
            const t: usize = routing.src_tok[p];
            @memcpy(x_all[p * H ..][0..H], x_q[t * H ..][0..H]);
        }

        const gu_raw_all = try allocator.alloc(f32, total * 2 * I);
        defer allocator.free(gu_raw_all);
        const used_gu = try hi4_calib_accel.batchedGemmF32Auto(
            x_all,
            self.w_gu,
            &self.metal_w_gu,
            gu_raw_all,
            2 * I,
            H,
            .{ .transpose_right = true },
            segs_gu,
        );
        if (!used_gu) return false;

        if (want_grad) {
            @memcpy(cache_gu_raw.?[0 .. total * 2 * I], gu_raw_all);
        }

        const gu_out_all = try allocator.alloc(f32, if (want_grad) total * 2 * I else 0);
        defer allocator.free(gu_out_all);
        const h_all = try allocator.alloc(f32, total * I);
        defer allocator.free(h_all);

        // Apply dx (if no-grad), row scales, and activation across segments in parallel.
        const PostGuCtx = struct {
            self: *const BatchedExpertsV6,
            segs: []const ExpertSegment,
            routing: *const Routing,
            dx_opt: ?[]const f32,
            want_grad: bool,
            gu_raw_all: []f32,
            gu_out_all: []f32,
            h_all: []f32,
            fn run(ctx: @This(), s0: usize, s1: usize) void {
                const bx = ctx.self;
                const dim_i = bx.inter_dim;
                var eff_buf: [8192]f32 = undefined;
                const eff_heap = if (2 * dim_i > eff_buf.len)
                    std.heap.c_allocator.alloc(f32, 2 * dim_i) catch return
                else
                    null;
                defer if (eff_heap) |eh| std.heap.c_allocator.free(eh);
                const eff = if (eff_heap) |eh| eh else eff_buf[0 .. 2 * dim_i];
                for (ctx.segs[s0..s1]) |seg| {
                    const e = seg.expert;
                    for (0..2 * dim_i) |r| {
                        const masked = bx.plain8_mask_gu[e * 2 * dim_i + r];
                        const sm = if (masked) 1.0 else bx.scale_mult_gu[e * 2 * dim_i + r];
                        eff[r] = bx.rs_gu[e * 2 * dim_i + r] * sm;
                    }
                    for (seg.start..seg.end) |p| {
                        const gr = ctx.gu_raw_all[p * 2 * dim_i ..][0 .. 2 * dim_i];
                        if (!ctx.want_grad) {
                            const t: usize = ctx.routing.src_tok[p];
                            const dxt = ctx.dx_opt.?[t];
                            for (gr) |*v| v.* *= dxt;
                        }
                        if (ctx.want_grad) {
                            const go = ctx.gu_out_all[p * 2 * dim_i ..][0 .. 2 * dim_i];
                            for (0..2 * dim_i) |r| go[r] = gr[r] * eff[r];
                            for (0..dim_i) |l| ctx.h_all[p * dim_i + l] = bx.actForwardOne(go[l], go[dim_i + l]);
                        } else {
                            for (0..dim_i) |l| {
                                ctx.h_all[p * dim_i + l] = bx.actForwardOne(gr[l] * eff[l], gr[dim_i + l] * eff[dim_i + l]);
                            }
                        }
                    }
                }
            }
        };
        runParallelRows(
            segs.len,
            total * 2 * I,
            PostGuCtx{
                .self = self,
                .segs = segs,
                .routing = routing,
                .dx_opt = dx_opt,
                .want_grad = want_grad,
                .gu_raw_all = gu_raw_all,
                .gu_out_all = gu_out_all,
                .h_all = h_all,
            },
            PostGuCtx.run,
        );
        if (want_grad) {
            @memcpy(cache_gu_out.?[0 .. total * 2 * I], gu_out_all);
        }

        try rotActivationInPlace(h_all, total, I, self.dn_col_seed, self.dn_col_off, self.dn_rot_in);
        const h_q_all = try allocator.alloc(f32, total * I);
        defer allocator.free(h_q_all);
        const dh_all = try allocator.alloc(f32, if (!want_grad) total else 0);
        defer allocator.free(dh_all);
        if (want_grad) {
            try rfsActPertokForward(h_all, total, I, self.dn_rfs_a, h_q_all, cache_g_h.?);
        } else {
            try quantizeActivationPertokNoGrad(h_all, total, I, h_q_all, dh_all);
        }

        const y_raw_all = try allocator.alloc(f32, total * H);
        defer allocator.free(y_raw_all);
        const ok_dn = try hi4_calib_accel.batchedGemmF32Auto(
            h_q_all,
            self.w_dn,
            &self.metal_w_dn,
            y_raw_all,
            H,
            I,
            .{ .transpose_right = true },
            segs_dn,
        );
        if (!ok_dn) return error.GpuGemmFailed;

        if (!want_grad) {
            const ScaleDhCtx = struct {
                y_raw_all: []f32,
                dh_all: []const f32,
                h_dim: usize,
                fn run(ctx: @This(), p0: usize, p1: usize) void {
                    const dim_h = ctx.h_dim;
                    for (p0..p1) |p| {
                        const dh = ctx.dh_all[p];
                        const row = ctx.y_raw_all[p * dim_h ..][0..dim_h];
                        const dhv: @Vector(8, f32) = @splat(dh);
                        var r: usize = 0;
                        while (r + 8 <= dim_h) : (r += 8) {
                            row[r..][0..8].* = @as(@Vector(8, f32), row[r..][0..8].*) * dhv;
                        }
                        while (r < dim_h) : (r += 1) row[r] *= dh;
                    }
                }
            };
            runParallelRows(
                total,
                total * H,
                ScaleDhCtx{ .y_raw_all = y_raw_all, .dh_all = dh_all, .h_dim = H },
                ScaleDhCtx.run,
            );
        }

        const y_out_all = try allocator.alloc(f32, total * H);
        defer allocator.free(y_out_all);
        if (self.dn_outer_svh and self.dn_rot_out > 1) {
            try unrotOutputInPlace(y_raw_all, total, H, self.dn_row_seed, self.dn_row_off, self.dn_rot_out);
        }
        if (want_grad) {
            @memcpy(cache_y_pre.?[0 .. total * H], y_raw_all);
        }

        const PostDnCtx = struct {
            self: *const BatchedExpertsV6,
            segs: []const ExpertSegment,
            y_raw_all: []const f32,
            y_out_all: []f32,
            fn run(ctx: @This(), s0: usize, s1: usize) void {
                const bx = ctx.self;
                const dim_h = bx.h_dim;
                var eff_buf: [8192]f32 = undefined;
                const eff_heap = if (dim_h > eff_buf.len)
                    std.heap.c_allocator.alloc(f32, dim_h) catch return
                else
                    null;
                defer if (eff_heap) |eh| std.heap.c_allocator.free(eh);
                const eff = if (eff_heap) |eh| eh else eff_buf[0..dim_h];
                for (ctx.segs[s0..s1]) |seg| {
                    const e = seg.expert;
                    for (0..dim_h) |r| {
                        const masked = bx.plain8_mask_dn[e * dim_h + r];
                        const sm = if (masked) 1.0 else bx.scale_mult_dn[e * dim_h + r];
                        eff[r] = bx.rs_dn[e * dim_h + r] * sm;
                    }
                    for (seg.start..seg.end) |p| {
                        const src = ctx.y_raw_all[p * dim_h ..][0..dim_h];
                        const dst = ctx.y_out_all[p * dim_h ..][0..dim_h];
                        var r: usize = 0;
                        while (r + 8 <= dim_h) : (r += 8) {
                            const sv: @Vector(8, f32) = src[r..][0..8].*;
                            const ev: @Vector(8, f32) = eff[r..][0..8].*;
                            dst[r..][0..8].* = sv * ev;
                        }
                        while (r < dim_h) : (r += 1) dst[r] = src[r] * eff[r];
                    }
                }
            }
        };
        runParallelRows(
            segs.len,
            total * H,
            PostDnCtx{
                .self = self,
                .segs = segs,
                .y_raw_all = y_raw_all,
                .y_out_all = y_out_all,
            },
            PostDnCtx.run,
        );
        if (!self.dn_outer_svh and self.dn_rot_out > 1) {
            try unrotOutputInPlace(y_out_all, total, H, self.dn_row_seed, self.dn_row_off, self.dn_rot_out);
        }
        if (want_grad) {
            @memcpy(cache_y_out.?[0 .. total * H], y_out_all);
        }

        const SlotScaleCtx = struct {
            routing: *const Routing,
            topk_weights: []const f32,
            y_out_all: []const f32,
            slot_out: []f32,
            k: usize,
            h_dim: usize,
            fn run(ctx: @This(), p0: usize, p1: usize) void {
                const dim_h = ctx.h_dim;
                for (p0..p1) |p| {
                    const t: usize = ctx.routing.src_tok[p];
                    const slot: usize = ctx.routing.src_pos[p];
                    const w = ctx.topk_weights[t * ctx.k + slot];
                    const dst = ctx.slot_out[p * dim_h ..][0..dim_h];
                    const src = ctx.y_out_all[p * dim_h ..][0..dim_h];
                    const wv: @Vector(8, f32) = @splat(w);
                    var r: usize = 0;
                    while (r + 8 <= dim_h) : (r += 8) {
                        dst[r..][0..8].* = @as(@Vector(8, f32), src[r..][0..8].*) * wv;
                    }
                    while (r < dim_h) : (r += 1) dst[r] = src[r] * w;
                }
            }
        };
        runParallelRows(
            total,
            total * H,
            SlotScaleCtx{
                .routing = routing,
                .topk_weights = topk_weights,
                .y_out_all = y_out_all,
                .slot_out = slot_out,
                .k = k,
                .h_dim = H,
            },
            SlotScaleCtx.run,
        );
        return true;
    }

    fn backwardMetal(
        self: *const BatchedExpertsV6,
        allocator: std.mem.Allocator,
        cache: *const BatchedForwardCache,
        segs: []const ExpertSegment,
        grad_out: []const f32,
        grads: *BatchedExpertsGrads,
        slot_gh: []f32,
    ) !bool {
        const H = self.h_dim;
        const I = self.inter_dim;
        const k = cache.k;
        const total = cache.tokens * k;
        if (segs.len == 0 or !hi4_calib_accel.metalBatchedAvailable(@max(2 * I, H), @max(H, I))) {
            return false;
        }

        const segs_dn = try allocator.alloc(hi4_calib_accel.BatchedGemmSeg, segs.len);
        defer allocator.free(segs_dn);
        const segs_gu = try allocator.alloc(hi4_calib_accel.BatchedGemmSeg, segs.len);
        defer allocator.free(segs_gu);
        for (segs, 0..) |seg, si| {
            const n: u32 = @intCast(seg.end - seg.start);
            segs_dn[si] = .{
                .a_elem_off = @intCast(seg.start * H),
                .w_elem_off = @as(u64, seg.expert) * @as(u64, H * I),
                .c_elem_off = @intCast(seg.start * I),
                .m = n,
            };
            segs_gu[si] = .{
                .a_elem_off = @intCast(seg.start * 2 * I),
                .w_elem_off = @as(u64, seg.expert) * @as(u64, 2 * I * H),
                .c_elem_off = @intCast(seg.start * H),
                .m = n,
            };
        }

        const buf_h_all = try allocator.alloc(f32, total * H);
        defer allocator.free(buf_h_all);

        const PreDnBwdCtx = struct {
            self: *const BatchedExpertsV6,
            segs: []const ExpertSegment,
            cache: *const BatchedForwardCache,
            grad_out: []const f32,
            grads: *BatchedExpertsGrads,
            buf_h_all: []f32,
            k: usize,
            fn run(ctx: @This(), s0: usize, s1: usize) void {
                const bx = ctx.self;
                const dim_h = bx.h_dim;
                var eff_buf: [8192]f32 = undefined;
                const eff_heap = if (dim_h > eff_buf.len)
                    std.heap.c_allocator.alloc(f32, dim_h) catch return
                else
                    null;
                defer if (eff_heap) |eh| std.heap.c_allocator.free(eh);
                const eff = if (eff_heap) |eh| eh else eff_buf[0..dim_h];
                for (ctx.segs[s0..s1]) |seg| {
                    const e = seg.expert;
                    if (bx.dn_outer_svh) {
                        for (0..dim_h) |r| {
                            const masked = bx.plain8_mask_dn[e * dim_h + r];
                            const sm = if (masked) 1.0 else bx.scale_mult_dn[e * dim_h + r];
                            eff[r] = bx.rs_dn[e * dim_h + r] * sm;
                        }
                    }
                    for (seg.start..seg.end) |p| {
                        const t: usize = ctx.cache.src_tok[p];
                        const slot: usize = ctx.cache.src_pos[p];
                        const w = ctx.cache.topk_w[t * ctx.k + slot];
                        const go = ctx.grad_out[t * dim_h ..][0..dim_h];
                        if (ctx.grads.grad_topk_w) |gtw| {
                            const yo = ctx.cache.y_out[p * dim_h ..][0..dim_h];
                            var vacc: @Vector(8, f32) = @splat(0.0);
                            var r: usize = 0;
                            while (r + 8 <= dim_h) : (r += 8) {
                                vacc = @mulAdd(@Vector(8, f32), go[r..][0..8].*, yo[r..][0..8].*, vacc);
                            }
                            var acc: f32 = @reduce(.Add, vacc);
                            while (r < dim_h) : (r += 1) acc += go[r] * yo[r];
                            gtw[t * ctx.k + slot] += acc;
                        }
                        const bh = ctx.buf_h_all[p * dim_h ..][0..dim_h];
                        if (bx.dn_outer_svh) {
                            const yp = ctx.cache.y_pre[p * dim_h ..][0..dim_h];
                            const sm_g = ctx.grads.scale_mult_dn[e * dim_h ..][0..dim_h];
                            for (0..dim_h) |r| {
                                const g = go[r] * w;
                                bh[r] = g * eff[r];
                                if (!bx.plain8_mask_dn[e * dim_h + r]) {
                                    sm_g[r] += g * yp[r] * bx.rs_dn[e * dim_h + r];
                                }
                            }
                        } else {
                            const wv: @Vector(8, f32) = @splat(w);
                            var r: usize = 0;
                            while (r + 8 <= dim_h) : (r += 8) {
                                bh[r..][0..8].* = @as(@Vector(8, f32), go[r..][0..8].*) * wv;
                            }
                            while (r < dim_h) : (r += 1) bh[r] = go[r] * w;
                        }
                    }
                }
            }
        };
        runParallelRows(
            segs.len,
            total * H,
            PreDnBwdCtx{
                .self = self,
                .segs = segs,
                .cache = cache,
                .grad_out = grad_out,
                .grads = grads,
                .buf_h_all = buf_h_all,
                .k = k,
            },
            PreDnBwdCtx.run,
        );

        if (self.dn_rot_out > 1) {
            try unrotOutputBackwardInPlace(buf_h_all, total, H, self.dn_row_seed, self.dn_row_off, self.dn_rot_out);
        }

        if (!self.dn_outer_svh) {
            const ScaleDnCtx = struct {
                self: *const BatchedExpertsV6,
                segs: []const ExpertSegment,
                cache: *const BatchedForwardCache,
                grads: *BatchedExpertsGrads,
                buf_h_all: []f32,
                fn run(ctx: @This(), s0: usize, s1: usize) void {
                    const bx = ctx.self;
                    const dim_h = bx.h_dim;
                    var eff_buf: [8192]f32 = undefined;
                    const eff_heap = if (dim_h > eff_buf.len)
                        std.heap.c_allocator.alloc(f32, dim_h) catch return
                    else
                        null;
                    defer if (eff_heap) |eh| std.heap.c_allocator.free(eh);
                    const eff = if (eff_heap) |eh| eh else eff_buf[0..dim_h];
                    for (ctx.segs[s0..s1]) |seg| {
                        const e = seg.expert;
                        for (0..dim_h) |r| {
                            const masked = bx.plain8_mask_dn[e * dim_h + r];
                            const sm = if (masked) 1.0 else bx.scale_mult_dn[e * dim_h + r];
                            eff[r] = bx.rs_dn[e * dim_h + r] * sm;
                        }
                        const sm_g = ctx.grads.scale_mult_dn[e * dim_h ..][0..dim_h];
                        for (seg.start..seg.end) |p| {
                            const bh = ctx.buf_h_all[p * dim_h ..][0..dim_h];
                            const yp = ctx.cache.y_pre[p * dim_h ..][0..dim_h];
                            for (0..dim_h) |r| {
                                const gm = bh[r];
                                if (!bx.plain8_mask_dn[e * dim_h + r]) {
                                    sm_g[r] += gm * yp[r] * bx.rs_dn[e * dim_h + r];
                                }
                                bh[r] = gm * eff[r];
                            }
                        }
                    }
                }
            };
            runParallelRows(
                segs.len,
                total * H,
                ScaleDnCtx{
                    .self = self,
                    .segs = segs,
                    .cache = cache,
                    .grads = grads,
                    .buf_h_all = buf_h_all,
                },
                ScaleDnCtx.run,
            );
        }

        const grad_h_all = try allocator.alloc(f32, total * I);
        defer allocator.free(grad_h_all);
        const ok_dn = try hi4_calib_accel.batchedGemmF32Auto(
            buf_h_all,
            self.w_dn,
            &self.metal_w_dn,
            grad_h_all,
            I,
            H,
            .{},
            segs_dn,
        );
        if (!ok_dn) return error.GpuGemmFailed;

        {
            var idx: usize = 0;
            while (idx + 8 <= total * I) : (idx += 8) {
                const gv: @Vector(8, f32) = grad_h_all[idx..][0..8].*;
                const ghv: @Vector(8, f32) = cache.g_h[idx..][0..8].*;
                grad_h_all[idx..][0..8].* = gv * ghv;
            }
            while (idx < total * I) : (idx += 1) grad_h_all[idx] *= cache.g_h[idx];
        }
        try rotActivationBackwardInPlace(grad_h_all, total, I, self.dn_col_seed, self.dn_col_off, self.dn_rot_in);

        const grad_gu_all = try allocator.alloc(f32, total * 2 * I);
        defer allocator.free(grad_gu_all);
        const ActGuBwdCtx = struct {
            self: *const BatchedExpertsV6,
            segs: []const ExpertSegment,
            cache: *const BatchedForwardCache,
            grads: *BatchedExpertsGrads,
            grad_h_all: []const f32,
            grad_gu_all: []f32,
            fn run(ctx: @This(), s0: usize, s1: usize) void {
                const bx = ctx.self;
                const dim_i = bx.inter_dim;
                var eff_buf: [8192]f32 = undefined;
                const eff_heap = if (2 * dim_i > eff_buf.len)
                    std.heap.c_allocator.alloc(f32, 2 * dim_i) catch return
                else
                    null;
                defer if (eff_heap) |eh| std.heap.c_allocator.free(eh);
                const eff = if (eff_heap) |eh| eh else eff_buf[0 .. 2 * dim_i];
                for (ctx.segs[s0..s1]) |seg| {
                    const e = seg.expert;
                    for (0..2 * dim_i) |r| {
                        const masked = bx.plain8_mask_gu[e * 2 * dim_i + r];
                        const sm = if (masked) 1.0 else bx.scale_mult_gu[e * 2 * dim_i + r];
                        eff[r] = bx.rs_gu[e * 2 * dim_i + r] * sm;
                    }
                    const sm_g = ctx.grads.scale_mult_gu[e * 2 * dim_i ..][0 .. 2 * dim_i];
                    for (seg.start..seg.end) |p| {
                        const g_gu = ctx.grad_gu_all[p * 2 * dim_i ..][0 .. 2 * dim_i];
                        const go_p = ctx.cache.gu_out[p * 2 * dim_i ..][0 .. 2 * dim_i];
                        const gr_p = ctx.cache.gu_raw[p * 2 * dim_i ..][0 .. 2 * dim_i];
                        for (0..dim_i) |l| {
                            var dg: f32 = 0.0;
                            var du: f32 = 0.0;
                            bx.actBackwardOne(go_p[l], go_p[dim_i + l], ctx.grad_h_all[p * dim_i + l], &dg, &du);
                            g_gu[l] = dg;
                            g_gu[dim_i + l] = du;
                        }
                        for (0..2 * dim_i) |r| {
                            const g_go = g_gu[r];
                            if (!bx.plain8_mask_gu[e * 2 * dim_i + r]) {
                                sm_g[r] += g_go * gr_p[r] * bx.rs_gu[e * 2 * dim_i + r];
                            }
                            g_gu[r] = g_go * eff[r];
                        }
                    }
                }
            }
        };
        runParallelRows(
            segs.len,
            total * 2 * I,
            ActGuBwdCtx{
                .self = self,
                .segs = segs,
                .cache = cache,
                .grads = grads,
                .grad_h_all = grad_h_all,
                .grad_gu_all = grad_gu_all,
            },
            ActGuBwdCtx.run,
        );

        if (grads.grad_hidden != null) {
            const ok_gu = try hi4_calib_accel.batchedGemmF32Auto(
                grad_gu_all,
                self.w_gu,
                &self.metal_w_gu,
                slot_gh,
                H,
                2 * I,
                .{},
                segs_gu,
            );
            if (!ok_gu) return error.GpuGemmFailed;
        }
        return true;
    }

    fn forwardImpl(
        self: *const BatchedExpertsV6,
        allocator: std.mem.Allocator,
        hidden: []const f32,
        tokens: usize,
        topk_index: []const u32,
        topk_weights: []const f32,
        k: usize,
        want_grad: bool,
    ) !BatchedForwardResult {
        if (self.unbatched) {
            return self.forwardUnbatchedImpl(allocator, hidden, tokens, topk_index, topk_weights, k, want_grad);
        }
        const H = self.h_dim;
        const I = self.inter_dim;
        const total = tokens * k;
        if (hidden.len != tokens * H) return error.InvalidInputShape;
        if (topk_index.len != total or topk_weights.len != total) return error.InvalidInputShape;
        const out = try allocator.alloc(f32, tokens * H);
        errdefer allocator.free(out);
        @memset(out, 0.0);

        var routing = try computeRouting(allocator, tokens, k, self.num_experts, topk_index);
        defer if (!want_grad) routing.deinit();
        errdefer if (want_grad) routing.deinit();

        if (want_grad and total == 0) {
            // Still return a cache with valid (zero-length or g_x) slices.
            const g_x = try allocator.alloc(f32, tokens * H);
            errdefer allocator.free(g_x);
            const g_h = try allocator.alloc(f32, 0);
            errdefer allocator.free(g_h);
            const gu_raw = try allocator.alloc(f32, 0);
            errdefer allocator.free(gu_raw);
            const gu_out = try allocator.alloc(f32, 0);
            errdefer allocator.free(gu_out);
            const y_pre = try allocator.alloc(f32, 0);
            errdefer allocator.free(y_pre);
            const y_out = try allocator.alloc(f32, 0);
            errdefer allocator.free(y_out);
            const topk_copy = try allocator.dupe(f32, topk_weights);
            errdefer allocator.free(topk_copy);
            const src_tok = routing.src_tok;
            const src_pos = routing.src_pos;
            const expert = routing.expert;
            return BatchedForwardResult{
                .allocator = allocator,
                .out = out,
                .cache = BatchedForwardCache{
                    .allocator = allocator,
                    .tokens = tokens,
                    .k = k,
                    .h_dim = H,
                    .inter_dim = I,
                    .src_tok = src_tok,
                    .src_pos = src_pos,
                    .expert = expert,
                    .g_x = g_x,
                    .g_h = g_h,
                    .gu_raw = gu_raw,
                    .gu_out = gu_out,
                    .y_pre = y_pre,
                    .y_out = y_out,
                    .topk_w = topk_copy,
                },
            };
        }

        const x_rot = try allocator.alloc(f32, tokens * H);
        defer allocator.free(x_rot);
        @memcpy(x_rot, hidden);
        try rotActivationInPlace(x_rot, tokens, H, self.gu_col_seed, self.gu_col_off, self.gu_rot_in);

        const x_q = try allocator.alloc(f32, tokens * H);
        defer allocator.free(x_q);
        var g_x_opt: ?[]f32 = null;
        errdefer if (g_x_opt) |gx| allocator.free(gx);
        var dx_opt: ?[]f32 = null;
        defer if (dx_opt) |dx| allocator.free(dx);
        if (want_grad) {
            const gx = try allocator.alloc(f32, tokens * H);
            g_x_opt = gx;
            try rfsActPertokForward(x_rot, tokens, H, self.gu_rfs_a, x_q, gx);
        } else {
            const dx = try allocator.alloc(f32, tokens);
            dx_opt = dx;
            try quantizeActivationPertokNoGrad(x_rot, tokens, H, x_q, dx);
        }

        var cache_g_h: ?[]f32 = null;
        var cache_gu_raw: ?[]f32 = null;
        var cache_gu_out: ?[]f32 = null;
        var cache_y_pre: ?[]f32 = null;
        var cache_y_out: ?[]f32 = null;
        var cache_topk: ?[]f32 = null;
        if (want_grad) {
            cache_g_h = try allocator.alloc(f32, total * I);
            errdefer allocator.free(cache_g_h.?);
            cache_gu_raw = try allocator.alloc(f32, total * 2 * I);
            errdefer allocator.free(cache_gu_raw.?);
            cache_gu_out = try allocator.alloc(f32, total * 2 * I);
            errdefer allocator.free(cache_gu_out.?);
            cache_y_pre = try allocator.alloc(f32, total * H);
            errdefer allocator.free(cache_y_pre.?);
            cache_y_out = try allocator.alloc(f32, total * H);
            errdefer allocator.free(cache_y_out.?);
            cache_topk = try allocator.dupe(f32, topk_weights);
            errdefer allocator.free(cache_topk.?);
        }

        const seg_info = try collectExpertSegments(allocator, routing.expert, total);
        defer allocator.free(seg_info.segs);
        const slot_out = try allocator.alloc(f32, total * H);
        defer allocator.free(slot_out);

        const try_metal = (total *| H *| I) >= 1_048_576;
        const used_metal = if (try_metal)
            try self.forwardMetal(
                allocator,
                &routing,
                seg_info.segs,
                x_q,
                dx_opt,
                topk_weights,
                k,
                want_grad,
                cache_g_h,
                cache_gu_raw,
                cache_gu_out,
                cache_y_pre,
                cache_y_out,
                slot_out,
            )
        else
            false;

        if (!used_metal) {
            var next_seg = std.atomic.Value(usize).init(0);
            const cpus = @min(std.Thread.getCpuCount() catch 1, 32);
            const want_workers = if (total > 64 and seg_info.segs.len > 1 and cpus > 1)
                @min(cpus, seg_info.segs.len)
            else
                1;
            var w_ctxs: [32]BatchedFwdWorker = undefined;
            var threads: [31]std.Thread = undefined;
            for (0..want_workers) |wi| {
                w_ctxs[wi] = .{
                    .self = self,
                    .segs = seg_info.segs,
                    .max_n = seg_info.max_n,
                    .routing = &routing,
                    .x_q = x_q,
                    .dx_opt = dx_opt,
                    .topk_weights = topk_weights,
                    .k = k,
                    .want_grad = want_grad,
                    .cache_g_h = cache_g_h,
                    .cache_gu_raw = cache_gu_raw,
                    .cache_gu_out = cache_gu_out,
                    .cache_y_pre = cache_y_pre,
                    .cache_y_out = cache_y_out,
                    .slot_out = slot_out,
                    .next_seg = &next_seg,
                };
            }
            var spawned: usize = 0;
            for (1..want_workers) |wi| {
                threads[spawned] = std.Thread.spawn(.{}, BatchedFwdWorker.run, .{&w_ctxs[wi]}) catch break;
                spawned += 1;
            }
            BatchedFwdWorker.run(&w_ctxs[0]);
            for (threads[0..spawned]) |th| th.join();
            for (0..want_workers) |wi| {
                if (w_ctxs[wi].err) |e| return e;
            }
        }

        for (0..total) |p| {
            const t: usize = routing.src_tok[p];
            const dst = out[t * H ..][0..H];
            const src = slot_out[p * H ..][0..H];
            var r: usize = 0;
            while (r + 8 <= H) : (r += 8) {
                const dv: @Vector(8, f32) = dst[r..][0..8].*;
                const sv: @Vector(8, f32) = src[r..][0..8].*;
                dst[r..][0..8].* = dv + sv;
            }
            while (r < H) : (r += 1) dst[r] += src[r];
        }

        if (!want_grad) {
            return BatchedForwardResult{ .allocator = allocator, .out = out, .cache = null };
        }
        const g_x = g_x_opt.?;
        g_x_opt = null; // ownership transferred to cache
        return BatchedForwardResult{
            .allocator = allocator,
            .out = out,
            .cache = BatchedForwardCache{
                .allocator = allocator,
                .tokens = tokens,
                .k = k,
                .h_dim = H,
                .inter_dim = I,
                .src_tok = routing.src_tok,
                .src_pos = routing.src_pos,
                .expert = routing.expert,
                .g_x = g_x,
                .g_h = cache_g_h.?,
                .gu_raw = cache_gu_raw.?,
                .gu_out = cache_gu_out.?,
                .y_pre = cache_y_pre.?,
                .y_out = cache_y_out.?,
                .topk_w = cache_topk.?,
            },
        };
    }

    pub fn forwardNoGrad(
        self: *const BatchedExpertsV6,
        allocator: std.mem.Allocator,
        hidden: []const f32,
        tokens: usize,
        topk_index: []const u32,
        topk_weights: []const f32,
        k: usize,
    ) ![]f32 {
        const res = try self.forwardImpl(allocator, hidden, tokens, topk_index, topk_weights, k, false);
        return res.out;
    }

    pub fn forwardWithGrad(
        self: *const BatchedExpertsV6,
        allocator: std.mem.Allocator,
        hidden: []const f32,
        tokens: usize,
        topk_index: []const u32,
        topk_weights: []const f32,
        k: usize,
    ) !BatchedForwardResult {
        return self.forwardImpl(allocator, hidden, tokens, topk_index, topk_weights, k, true);
    }

    fn backwardUnbatched(
        self: *const BatchedExpertsV6,
        result: *const BatchedForwardResult,
        grad_out: []const f32,
        grads: *BatchedExpertsGrads,
    ) !void {
        const cache = if (result.cache) |*c| c else return error.NoGradCache;
        if (!cache.unbatched) return error.InvalidCache;
        const tokens = cache.tokens;
        const k = cache.k;
        const H = self.h_dim;
        const I = self.inter_dim;
        const total = tokens * k;
        if (grad_out.len != tokens * H) return error.InvalidInputShape;
        if (grads.scale_mult_gu.len != self.num_experts * 2 * I) return error.InvalidGradShape;
        if (grads.scale_mult_dn.len != self.num_experts * H) return error.InvalidGradShape;
        if (grads.grad_hidden) |gh| {
            if (gh.len != tokens * H) return error.InvalidGradShape;
        }
        if (grads.grad_topk_w) |gtw| {
            if (gtw.len != total) return error.InvalidGradShape;
        }
        const cb3_len = self.num_experts * 3 * 4;
        if (grads.cb3_a_pos) |s| {
            if (s.len != cb3_len) return error.InvalidGradShape;
        }
        if (grads.cb3_b_pos) |s| {
            if (s.len != cb3_len) return error.InvalidGradShape;
        }
        if (grads.grad_hidden) |gh| @memset(gh, 0.0);
        if (total == 0) return;

        const hidden = cache.hidden orelse return error.MissingForwardCache;
        if (hidden.len != tokens * H) return error.InvalidInputShape;
        if (cache.expert.len != total or cache.src_tok.len != total or
            cache.src_pos.len != total or cache.topk_w.len != total)
        {
            return error.InvalidGradShape;
        }
        self.syncToWrapped();

        const allocator = cache.allocator;
        var cb3_a_buf: ?[]f32 = self.cb3_grad_a;
        if (grads.cb3_a_pos) |buf| cb3_a_buf = buf;
        var cb3_b_buf: ?[]f32 = self.cb3_grad_b;
        if (grads.cb3_b_pos) |buf| cb3_b_buf = buf;

        const x_buf = try allocator.alloc(f32, total * H);
        defer allocator.free(x_buf);
        const h_buf = try allocator.alloc(f32, total * I);
        defer allocator.free(h_buf);
        const down_grad_out = try allocator.alloc(f32, total * H);
        defer allocator.free(down_grad_out);
        const down_grad_in = try allocator.alloc(f32, total * I);
        defer allocator.free(down_grad_in);
        const act_grad_gate = try allocator.alloc(f32, total * I);
        defer allocator.free(act_grad_gate);
        const act_grad_up = try allocator.alloc(f32, total * I);
        defer allocator.free(act_grad_up);
        const grad_x_tmp = try allocator.alloc(f32, total * H);
        defer allocator.free(grad_x_tmp);
        const masked_scale_grad = try allocator.alloc(f32, @max(I, H));
        defer allocator.free(masked_scale_grad);

        var p: usize = 0;
        while (p < total) {
            const e: usize = cache.expert[p];
            var end = p + 1;
            while (end < total and cache.expert[end] == e) : (end += 1) {}
            const n = end - p;
            if (e >= self.num_experts) return error.InvalidExpertIndex;
            const ex = self.child_projs[e];
            const x_e = x_buf[0 .. n * H];
            for (0..n) |j| {
                const t: usize = cache.src_tok[p + j];
                @memcpy(x_e[j * H ..][0..H], hidden[t * H ..][0..H]);
            }
            const h_e = h_buf[0 .. n * I];
            var g_res = try ex.gate.forwardGrad(allocator, x_e, n);
            defer g_res.deinit();
            var u_res = try ex.up.forwardGrad(allocator, x_e, n);
            defer u_res.deinit();
            for (0..n) |j| {
                for (0..I) |l| {
                    h_e[j * I + l] = self.actForwardOne(
                        g_res.out[j * I + l],
                        u_res.out[j * I + l],
                    );
                }
            }
            var d_res = try ex.down.forwardGrad(allocator, h_e, n);
            defer d_res.deinit();

            const d_out_grad = down_grad_out[0 .. n * H];
            for (0..n) |j| {
                const t: usize = cache.src_tok[p + j];
                const slot: usize = cache.src_pos[p + j];
                const w = cache.topk_w[t * k + slot];
                if (grads.grad_topk_w) |gtw| {
                    var acc: f32 = 0.0;
                    for (0..H) |r| acc += grad_out[t * H + r] * d_res.out[j * H + r];
                    gtw[t * k + slot] += acc;
                }
                for (0..H) |r| d_out_grad[j * H + r] = grad_out[t * H + r] * w;
            }

            const d_base = (e * 3 + 2) * 4;
            var d_cb3_a: ?*[4]f32 = null;
            var d_cb3_b: ?*[4]f32 = null;
            if (self.cb3EnabledAt(e * 3 + 2) and ex.down.idx6_u8 != null and
                ex.down.cb3_a_pos != null and ex.down.cb3_b_pos != null)
            {
                if (cb3_a_buf) |buf| {
                    const ptr: *[4]f32 = @ptrCast(&buf[d_base]);
                    d_cb3_a = ptr;
                }
                if (cb3_b_buf) |buf| {
                    const ptr: *[4]f32 = @ptrCast(&buf[d_base]);
                    d_cb3_b = ptr;
                }
            }
            var d_scale_mult: []f32 = grads.scale_mult_dn[e * H ..][0..H];
            if (self.child_plain8_flags[e].down) {
                @memset(masked_scale_grad[0..H], 0.0);
                d_scale_mult = masked_scale_grad[0..H];
            }
            var d_grads = QadLinearGrads{
                .scale_mult = d_scale_mult,
                .cb3_a_pos = d_cb3_a,
                .cb3_b_pos = d_cb3_b,
                .grad_x = down_grad_in[0 .. n * I],
            };
            try ex.down.backward(&d_res, d_out_grad, &d_grads);

            const gate_act_grad = act_grad_gate[0 .. n * I];
            const up_act_grad = act_grad_up[0 .. n * I];
            for (0..n) |j| {
                for (0..I) |l| {
                    const gh = down_grad_in[j * I + l];
                    var dg: f32 = 0.0;
                    var du: f32 = 0.0;
                    self.actBackwardOne(
                        g_res.out[j * I + l],
                        u_res.out[j * I + l],
                        gh,
                        &dg,
                        &du,
                    );
                    gate_act_grad[j * I + l] = dg;
                    up_act_grad[j * I + l] = du;
                }
            }

            const g_base = (e * 3) * 4;
            var g_cb3_a: ?*[4]f32 = null;
            var g_cb3_b: ?*[4]f32 = null;
            if (self.cb3EnabledAt(e * 3) and ex.gate.idx6_u8 != null and
                ex.gate.cb3_a_pos != null and ex.gate.cb3_b_pos != null)
            {
                if (cb3_a_buf) |buf| {
                    const ptr: *[4]f32 = @ptrCast(&buf[g_base]);
                    g_cb3_a = ptr;
                }
                if (cb3_b_buf) |buf| {
                    const ptr: *[4]f32 = @ptrCast(&buf[g_base]);
                    g_cb3_b = ptr;
                }
            }
            var g_scale_mult: []f32 = grads.scale_mult_gu[e * 2 * I ..][0..I];
            if (self.child_plain8_flags[e].gate) {
                @memset(masked_scale_grad[0..I], 0.0);
                g_scale_mult = masked_scale_grad[0..I];
            }
            var g_grads = QadLinearGrads{
                .scale_mult = g_scale_mult,
                .cb3_a_pos = g_cb3_a,
                .cb3_b_pos = g_cb3_b,
                .grad_x = grad_x_tmp[0 .. n * H],
            };
            try ex.gate.backward(&g_res, gate_act_grad, &g_grads);
            if (grads.grad_hidden) |gh| {
                for (0..n) |j| {
                    const t: usize = cache.src_tok[p + j];
                    for (0..H) |r| gh[t * H + r] += grad_x_tmp[j * H + r];
                }
            }

            const u_base = (e * 3 + 1) * 4;
            var u_cb3_a: ?*[4]f32 = null;
            var u_cb3_b: ?*[4]f32 = null;
            if (self.cb3EnabledAt(e * 3 + 1) and ex.up.idx6_u8 != null and
                ex.up.cb3_a_pos != null and ex.up.cb3_b_pos != null)
            {
                if (cb3_a_buf) |buf| {
                    const ptr: *[4]f32 = @ptrCast(&buf[u_base]);
                    u_cb3_a = ptr;
                }
                if (cb3_b_buf) |buf| {
                    const ptr: *[4]f32 = @ptrCast(&buf[u_base]);
                    u_cb3_b = ptr;
                }
            }
            var u_scale_mult: []f32 = grads.scale_mult_gu[e * 2 * I + I ..][0..I];
            if (self.child_plain8_flags[e].up) {
                @memset(masked_scale_grad[0..I], 0.0);
                u_scale_mult = masked_scale_grad[0..I];
            }
            var u_grads = QadLinearGrads{
                .scale_mult = u_scale_mult,
                .cb3_a_pos = u_cb3_a,
                .cb3_b_pos = u_cb3_b,
                .grad_x = grad_x_tmp[0 .. n * H],
            };
            try ex.up.backward(&u_res, up_act_grad, &u_grads);
            if (grads.grad_hidden) |gh| {
                for (0..n) |j| {
                    const t: usize = cache.src_tok[p + j];
                    for (0..H) |r| gh[t * H + r] += grad_x_tmp[j * H + r];
                }
            }
            p = end;
        }
    }

    pub fn backward(
        self: *const BatchedExpertsV6,
        result: *const BatchedForwardResult,
        grad_out: []const f32,
        grads: *BatchedExpertsGrads,
    ) !void {
        if (self.unbatched) {
            return self.backwardUnbatched(result, grad_out, grads);
        }
        const cache = if (result.cache) |*c| c else return error.NoGradCache;
        const tokens = cache.tokens;
        const k = cache.k;
        const H = self.h_dim;
        const I = self.inter_dim;
        const total = tokens * k;
        if (grad_out.len != tokens * H) return error.InvalidInputShape;
        if (grads.scale_mult_gu.len != self.num_experts * 2 * I) return error.InvalidGradShape;
        if (grads.scale_mult_dn.len != self.num_experts * H) return error.InvalidGradShape;
        if (grads.grad_hidden) |gh| {
            if (gh.len != tokens * H) return error.InvalidGradShape;
        }
        if (grads.grad_topk_w) |gtw| {
            if (gtw.len != total) return error.InvalidGradShape;
        }
        if (grads.grad_hidden) |gh| @memset(gh, 0.0);
        if (total == 0) return;

        const allocator = cache.allocator;
        const seg_info = try collectExpertSegments(allocator, cache.expert, total);
        defer allocator.free(seg_info.segs);
        const slot_gh = try allocator.alloc(f32, if (grads.grad_hidden != null) total * H else 0);
        defer allocator.free(slot_gh);

        const try_metal = (total *| H *| I) >= 1_048_576;
        const used_metal = if (try_metal)
            try self.backwardMetal(allocator, cache, seg_info.segs, grad_out, grads, slot_gh)
        else
            false;

        if (!used_metal) {
            var next_seg = std.atomic.Value(usize).init(0);
            const cpus = @min(std.Thread.getCpuCount() catch 1, 32);
            const want_workers = if (total > 64 and seg_info.segs.len > 1 and cpus > 1)
                @min(cpus, seg_info.segs.len)
            else
                1;
            var w_ctxs: [32]BatchedBwdWorker = undefined;
            var threads: [31]std.Thread = undefined;
            for (0..want_workers) |wi| {
                w_ctxs[wi] = .{
                    .self = self,
                    .segs = seg_info.segs,
                    .max_n = seg_info.max_n,
                    .cache = cache,
                    .grad_out = grad_out,
                    .grads = grads,
                    .slot_gh = slot_gh,
                    .next_seg = &next_seg,
                };
            }
            var spawned: usize = 0;
            for (1..want_workers) |wi| {
                threads[spawned] = std.Thread.spawn(.{}, BatchedBwdWorker.run, .{&w_ctxs[wi]}) catch break;
                spawned += 1;
            }
            BatchedBwdWorker.run(&w_ctxs[0]);
            for (threads[0..spawned]) |th| th.join();
            for (0..want_workers) |wi| {
                if (w_ctxs[wi].err) |e| return e;
            }
        }

        if (grads.grad_hidden) |gh| {
            for (0..total) |p| {
                const t: usize = cache.src_tok[p];
                const dst = gh[t * H ..][0..H];
                const src = slot_gh[p * H ..][0..H];
                var l: usize = 0;
                while (l + 8 <= H) : (l += 8) {
                    const dv: @Vector(8, f32) = dst[l..][0..8].*;
                    const sv: @Vector(8, f32) = src[l..][0..8].*;
                    dst[l..][0..8].* = dv + sv;
                }
                while (l < H) : (l += 1) dst[l] += src[l];
            }
            for (0..tokens * H) |i| gh[i] *= cache.g_x[i];
            try rotActivationBackwardInPlace(gh, tokens, H, self.gu_col_seed, self.gu_col_off, self.gu_rot_in);
        }
    }
};

/// Public name for the fallback-capable expert container.
pub const UnbatchedExpertsV6 = BatchedExpertsV6;

pub const BatchedForwardCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    k: usize,
    h_dim: usize,
    inter_dim: usize,
    src_tok: []u32,
    src_pos: []u32,
    expert: []u32,
    g_x: []f32,
    g_h: []f32,
    gu_raw: []f32,
    gu_out: []f32,
    y_pre: []f32,
    y_out: []f32,
    topk_w: []f32,
    /// Fallback-only padded input retained for per-expert backward recompute.
    hidden: ?[]f32 = null,
    /// Fallback-only flag marking a per-expert recompute cache.
    unbatched: bool = false,

    pub fn deinit(self: *BatchedForwardCache) void {
        self.allocator.free(self.src_tok);
        self.allocator.free(self.src_pos);
        self.allocator.free(self.expert);
        self.allocator.free(self.g_x);
        self.allocator.free(self.g_h);
        self.allocator.free(self.gu_raw);
        self.allocator.free(self.gu_out);
        self.allocator.free(self.y_pre);
        self.allocator.free(self.y_out);
        self.allocator.free(self.topk_w);
        if (self.hidden) |h| self.allocator.free(h);
        self.* = undefined;
    }
};

pub const BatchedForwardResult = struct {
    allocator: std.mem.Allocator,
    out: []f32,
    cache: ?BatchedForwardCache,

    pub fn deinit(self: *BatchedForwardResult) void {
        self.allocator.free(self.out);
        if (self.cache) |*c| c.deinit();
        self.* = undefined;
    }
};

pub const BatchedExpertsGrads = struct {
    scale_mult_gu: []f32,
    scale_mult_dn: []f32,
    grad_hidden: ?[]f32 = null,
    grad_topk_w: ?[]f32 = null,
    /// Optional external CB3 gradient buffers for fallback mode (`E * 3 * 4`
    /// each). When null, the fallback accumulates into its own buffers.
    cb3_a_pos: ?[]f32 = null,
    cb3_b_pos: ?[]f32 = null,
};

const Routing = struct {
    allocator: std.mem.Allocator,
    src_tok: []u32,
    src_pos: []u32,
    expert: []u32,

    fn deinit(self: *Routing) void {
        self.allocator.free(self.src_tok);
        self.allocator.free(self.src_pos);
        self.allocator.free(self.expert);
        self.* = undefined;
    }
};

const ActiveExpert = struct {
    e: usize,
    start: usize,
    count: usize,
};

fn lessActiveCount(_: void, a: ActiveExpert, b: ActiveExpert) bool {
    if (a.count != b.count) return a.count < b.count;
    return a.e < b.e;
}

fn computeRouting(
    allocator: std.mem.Allocator,
    tokens: usize,
    k: usize,
    num_experts: usize,
    topk_index: []const u32,
) !Routing {
    const total = tokens * k;
    if (topk_index.len != total) return error.InvalidInputShape;
    const counts = try allocator.alloc(usize, num_experts);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (topk_index) |ei| {
        if (ei >= num_experts) return error.InvalidExpertIndex;
        counts[ei] += 1;
    }
    const starts = try allocator.alloc(usize, num_experts);
    defer allocator.free(starts);
    var acc: usize = 0;
    for (counts, 0..) |c, e| {
        starts[e] = acc;
        acc += c;
    }
    const cursor = try allocator.dupe(usize, starts);
    defer allocator.free(cursor);
    const order = try allocator.alloc(u32, total);
    defer allocator.free(order);
    for (topk_index, 0..) |ei, flat| {
        order[cursor[ei]] = @intCast(flat);
        cursor[ei] += 1;
    }
    var active = std.ArrayList(ActiveExpert).empty;
    defer active.deinit(allocator);
    for (counts, 0..) |c, e| {
        if (c > 0) try active.append(allocator, .{ .e = e, .start = starts[e], .count = c });
    }
    std.mem.sort(ActiveExpert, active.items, {}, lessActiveCount);

    const src_tok = try allocator.alloc(u32, total);
    errdefer allocator.free(src_tok);
    const src_pos = try allocator.alloc(u32, total);
    errdefer allocator.free(src_pos);
    const expert = try allocator.alloc(u32, total);
    errdefer allocator.free(expert);
    var p: usize = 0;
    for (active.items) |ae| {
        for (0..ae.count) |j| {
            const flat: usize = order[ae.start + j];
            src_tok[p] = @intCast(flat / k);
            src_pos[p] = @intCast(flat % k);
            expert[p] = @intCast(ae.e);
            p += 1;
        }
    }
    return Routing{
        .allocator = allocator,
        .src_tok = src_tok,
        .src_pos = src_pos,
        .expert = expert,
    };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// Gather `src[index[i]]` into `out` for every index entry.
pub fn indexedGatherInto(src: []const f32, index: []const u32, out: []f32) !void {
    if (out.len != index.len) return error.InvalidInputShape;
    for (index, 0..) |idx, i| {
        if (idx >= src.len) return error.IndexOutOfBounds;
        out[i] = src[idx];
    }
}

/// Sum of squares of gathered source values (f64 accumulation, f32 result).
pub fn sumSquaredIndexed(src: []const f32, index: []const u32) f32 {
    var sum: f64 = 0.0;
    for (index) |idx| {
        if (idx >= src.len) continue;
        const v: f64 = @floatCast(src[idx]);
        sum += v * v;
    }
    return @floatCast(sum);
}

/// Backward for `y = (r / rms(x)) * x`, given `grad_y = g` (`out` receives grad_x).
pub fn rmsScaleGrad(x: []const f32, g: []const f32, r: f32, out: []f32) !void {
    if (x.len != g.len or x.len != out.len or x.len == 0) return error.InvalidInputShape;
    const n: f64 = @floatFromInt(x.len);
    var mean_sq: f64 = 0.0;
    for (x) |v| {
        const vf: f64 = @floatCast(v);
        mean_sq += vf * vf;
    }
    mean_sq /= n;
    const s: f64 = @sqrt(@max(mean_sq, 1e-24));
    var dot: f64 = 0.0;
    for (x, g) |xv, gv| dot += @as(f64, @floatCast(xv)) * @as(f64, @floatCast(gv));
    const scale: f64 = @floatCast(r);
    const inv_s = scale / s;
    const proj: f64 = dot / (n * s * s);
    for (x, g, out) |xv, gv, *o| {
        const val: f64 = inv_s * (@as(f64, @floatCast(gv)) - @as(f64, @floatCast(xv)) * proj);
        o.* = @floatCast(val);
    }
}

const testing = std.testing;

const QadTestEnv = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
};

fn expectClose(actual: f32, expected: f32, tol: f32) !void {
    try testing.expectApproxEqAbs(@as(f64, expected), @as(f64, actual), @as(f64, tol));
}

fn expectSliceClose(actual: []const f32, expected: []const f32, tol: f32) !void {
    try testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |e, a| try expectClose(a, e, tol);
}

const TestTensorBuf = struct {
    allocator: std.mem.Allocator,
    codes: []u32,
    tile_off: []u32,
    tile_ids: []u8,
    row_scale: []f32,
    blk_scale: ?[]f16 = null,
    blk_k: u32 = 0,
    rot_in: u32 = ROT_TILE,
    rot_out: u32 = 1,
    outer_svh: bool = true,
    col_seed: u32 = kir.SEED_COL,
    row_seed: u32 = kir.SEED_ROW,
    col_off: u32 = 0,
    row_off: u32 = 0,

    fn deinit(self: *TestTensorBuf) void {
        self.allocator.free(self.codes);
        self.allocator.free(self.tile_off);
        self.allocator.free(self.tile_ids);
        self.allocator.free(self.row_scale);
        if (self.blk_scale) |bs| self.allocator.free(bs);
        self.* = undefined;
    }

    fn view(self: *const TestTensorBuf, rows: usize, cols: usize) V6TensorView {
        return .{
            .rows = rows,
            .cols = cols,
            .codes = self.codes,
            .tile_off = self.tile_off,
            .tile_code_id = self.tile_ids,
            .row_scale = self.row_scale,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .outer_svh = self.outer_svh,
            .col_seed = self.col_seed,
            .row_seed = self.row_seed,
            .col_off = self.col_off,
            .row_off = self.row_off,
            .blk_scale = self.blk_scale,
            .blk_k = self.blk_k,
        };
    }
};

fn packPlain8Tensor(
    allocator: std.mem.Allocator,
    q: []const i8,
    rows: usize,
    cols: usize,
    row_scale: []const f32,
    blk_scale: ?[]const f16,
    blk_k: u32,
) !TestTensorBuf {
    try testing.expectEqual(rows * cols, q.len);
    try testing.expectEqual(@as(usize, 0), rows % 16);
    try testing.expectEqual(@as(usize, 0), cols % 16);
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_tiles = n_rt * n_kt;
    const codes = try allocator.alloc(u32, n_tiles * 64);
    errdefer allocator.free(codes);
    for (codes) |*w| w.* = 0;
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);
    const tile_ids = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(tile_ids);
    for (0..n_tiles) |ti| {
        tile_off[ti] = @intCast(ti * 64);
        tile_ids[ti] = v6.PLAIN8_CODE_ID;
        const rt = ti / n_kt;
        const kt = ti % n_kt;
        for (0..256) |p| {
            const rr = p / 16;
            const cc = p % 16;
            const qv = q[(rt * 16 + rr) * cols + kt * 16 + cc];
            const b: u32 = @as(u8, @bitCast(qv));
            const word_idx = p / 4;
            const lane = p % 4;
            codes[ti * 64 + word_idx] |= b << @intCast(8 * lane);
        }
    }
    tile_off[n_tiles] = @intCast(n_tiles * 64);
    const rs = try allocator.dupe(f32, row_scale);
    errdefer allocator.free(rs);
    const bs_copy: ?[]f16 = if (blk_scale) |bs| try allocator.dupe(f16, bs) else null;
    return TestTensorBuf{
        .allocator = allocator,
        .codes = codes,
        .tile_off = tile_off,
        .tile_ids = tile_ids,
        .row_scale = rs,
        .blk_scale = bs_copy,
        .blk_k = blk_k,
    };
}

fn packUniformWordsTensor(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    row_scale: []const f32,
    seed: u32,
    extra: u32,
) !TestTensorBuf {
    const spec = try v6.codeSpec(cid);
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_tiles = n_rt * n_kt;
    const wpt: usize = spec.n_words;
    const codes = try allocator.alloc(u32, n_tiles * wpt);
    errdefer allocator.free(codes);
    for (0..n_tiles * wpt) |i| {
        codes[i] = (0x9E3779B9 *% @as(u32, @intCast(seed + i + 1))) +% extra;
    }
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);
    for (0..n_tiles + 1) |ti| tile_off[ti] = @intCast(ti * wpt);
    const tile_ids = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(tile_ids);
    @memset(tile_ids, cid);
    const rs = try allocator.dupe(f32, row_scale);
    errdefer allocator.free(rs);
    return TestTensorBuf{
        .allocator = allocator,
        .codes = codes,
        .tile_off = tile_off,
        .tile_ids = tile_ids,
        .row_scale = rs,
    };
}

test "qad lr policy and v6 profile code plan" {
    try testing.expectEqual(@as(f64, 5e-4), defaultQadLrV6(2.0));
    try testing.expectEqual(@as(f64, 5e-4), defaultQadLrV6(2.75));
    try testing.expectEqual(@as(f64, 1e-4), defaultQadLrV6(2.7501));
    try testing.expectEqual(@as(f64, 1e-4), defaultQadLrV6(3.0));
    try testing.expectEqual(QadLrProfile.low_bitrate, qadLrProfile(2.75));
    try testing.expectEqual(QadLrProfile.high_bitrate, qadLrProfile(3.0));

    const f275 = try selectV6CodePlan(2.75);
    try testing.expectEqual(@as(u8, 5), f275.low_code_id);
    try testing.expectEqual(@as(u8, 5), f275.high_code_id);
    try testing.expectEqual(@as(f64, 0.0), f275.high_frac);
    try testing.expectEqualStrings("u24_tri_f1_k2p75_d4", f275.low_name);
    const q275 = try selectV6CodePlan(2.75);
    try testing.expectEqual(@as(u8, 5), q275.low_code_id);
    try testing.expectEqualStrings("u24_tri_f1_k2p75_d4", q275.low_name);
    const mid = try selectV6CodePlan(2.12);
    try testing.expectEqual(@as(u8, 1), mid.low_code_id);
    try testing.expectEqual(@as(u8, 33), mid.high_code_id);
    try testing.expectApproxEqAbs(@as(f64, 0.48), mid.high_frac, 1e-12);
    try testing.expectEqual(@as(f64, 2.12), mid.eff_code_bpw);
    const hi = try selectV6CodePlan(8.0);
    try testing.expectEqual(v6.PLAIN8_CODE_ID, hi.low_code_id);
    try testing.expectError(error.InvalidTargetBpw, selectV6CodePlan(1.49));
    try testing.expectError(error.InvalidTargetBpw, selectV6CodePlan(8.01));

    const chunks = try chunkRangesForWindow(testing.allocator, 1000, 256);
    defer testing.allocator.free(chunks);
    try testing.expectEqual(@as(usize, 4), chunks.len);
    try testing.expectEqual(@as(usize, 0), chunks[0].start);
    try testing.expectEqual(@as(usize, 256), chunks[0].len);
    try testing.expectEqual(@as(usize, 768), chunks[3].start);
    try testing.expectEqual(@as(usize, 232), chunks[3].len);
    const small = try chunkRangesForWindow(testing.allocator, 40, 256);
    defer testing.allocator.free(small);
    try testing.expectEqual(@as(usize, 1), small.len);
    try testing.expectEqual(@as(usize, 40), small[0].len);
}

test "pareto frozen grid covers 2.00 through 6.00 in 0.25 steps" {
    var x100: u16 = 200;
    while (x100 <= 600) : (x100 += 25) {
        const bpw = @as(f64, @floatFromInt(x100)) / 100.0;
        if (x100 == 550 or x100 == 575) {
            try testing.expectError(error.InvalidTargetBpw, selectV6CodePlan(bpw));
            continue;
        }
        const plan = try selectV6CodePlan(bpw);
        try testing.expectEqual(plan.low_code_id, plan.high_code_id);
        try testing.expectApproxEqAbs(@as(f64, 0.0), plan.high_frac, 1e-12);
        try testing.expectEqual(bpw, plan.eff_code_bpw);
    }
    try testing.expectError(error.InvalidTargetBpw, selectV6CodePlan(6.25));
    try testing.expectError(error.InvalidTargetBpw, selectV6CodePlan(7.0));
    const p8 = try selectV6CodePlan(8.0);
    try testing.expectEqual(v6.PLAIN8_CODE_ID, p8.low_code_id);
}

test "rfs act known vector plus zero constant outlier rows" {
    const x = [_]f32{
        0.5,    -0.25, 1.5,  -1.0,  0.125, 0.75, -0.375, 0.25,
        0,      0,     0,    0,     0,     0,    0,      0,
        2.0,    2.0,   2.0,  2.0,   2.0,   2.0,  2.0,    2.0,
        1000.0, 1.0,   -2.0, 0.001, -0.5,  3.0,  -0.25,  0.75,
    };
    var q: [32]f32 = undefined;
    var g: [32]f32 = undefined;
    try rfsActPertokForward(&x, 4, 8, QAD_RFS_A, &q, &g);
    try expectSliceClose(q[0..8], &.{ 0.496062994, -0.248031497, 1.5, -1.003937006, 0.129921257, 0.755905509, -0.377952754, 0.248031497 }, 1e-6);
    // Golden vector was recorded with f32 `cos(pi_f32 * (x_norm + q))`, which loses ~7 bits at q=±127;
    // `fastCosPiNormPlusInt` matches exact f64 `cos(pi * (x_norm + q))` to < 2e-8.
    try expectSliceClose(g[0..8], &.{ 0.713233113, 0.582763493, 1.610526085, 1.219441652, 0.812216401, 0.932603002, 0.63677758, 1.492438436 }, 2e-5);
    // Zero row: q = 0, mean-normalized g = 1.
    for (q[8..16]) |v| try expectClose(v, 0.0, 1e-7);
    for (g[8..16]) |v| try expectClose(v, 1.0, 1e-6);
    // Constant row: q = 2, g = 1 (up to f32 mean rounding).
    for (q[16..24]) |v| try expectClose(v, 2.0, 1e-6);
    for (g[16..24]) |v| try expectClose(v, 1.0, 1e-6);
    // Outlier row: max is saturated to +127 and g varies across the row.
    try expectClose(q[24], 1000.0, 1e-4);
    for (q[25..32]) |v| try expectClose(v, 0.0, 1e-6);
    try expectSliceClose(g[24..32], &.{ 1.499246716, 0.525763094, 1.265205026, 0.502720416, 1.482303977, 0.714120388, 1.494977474, 0.515662968 }, 2e-5);
    var back: [32]f32 = undefined;
    try rfsActPertokBackward(&x, &g, &back);
    for (x, g, back) |xv, gv, bv| try expectClose(bv, xv * gv, 1e-6);

    // rfs_a = 0 is the STE default branch: g = in_range, which is 1 for
    // every finite row because dx = amax / 127; forward q matches RFS-Act.
    var q_ste: [32]f32 = undefined;
    var g_ste: [32]f32 = undefined;
    try rfsActPertokForward(&x, 4, 8, 0.0, &q_ste, &g_ste);
    try expectSliceClose(&q_ste, &q, 1e-6);
    for (g_ste) |v| try expectClose(v, 1.0, 0.0);
    try testing.expectEqual(QAD_RFS_A, (QadInitOptions{}).rfs_a);

    var q_ng: [32]f32 = undefined;
    var dx_ng: [4]f32 = undefined;
    try quantizeActivationPertokNoGrad(&x, 4, 8, &q_ng, &dx_ng);
    try expectClose(dx_ng[0], 1.5 / 127.0, 1e-9);
    try expectClose(dx_ng[1], 1e-12 / 127.0, 1e-18);
    try expectClose(dx_ng[2], 2.0 / 127.0, 1e-9);
    try expectClose(dx_ng[3], 1000.0 / 127.0, 1e-5);
    for (q_ng[8..16]) |v| try expectClose(v, 0.0, 1e-9);
    for (q_ng[16..24]) |v| try expectClose(v, 127.0, 1e-6);
    try expectClose(q_ng[24], 127.0, 1e-6);
    try expectClose(q_ng[25], 0.0, 1e-9);

    // Row-scale std initialization: zero and constant rows clamp to 1e-6; the
    // outlier row uses the unbiased std with Bessel correction.
    const d = [_]f32{
        0,      0,   0,    0,     0,    0,   0,     0,
        2.5,    2.5, 2.5,  2.5,   2.5,  2.5, 2.5,   2.5,
        1000.0, 1.0, -2.0, 0.001, -0.5, 3.0, -0.25, 0.75,
    };
    var rs: [3]f32 = undefined;
    try rowScaleInitInto(3, 8, &d, &rs);
    try expectClose(rs[0], 9.99999997e-7, 1e-12);
    try expectClose(rs[1], 9.99999997e-7, 1e-12);
    try expectClose(rs[2], 353.4552, 1e-3);
}

test "lookup table 64 known vector and 256 stripe backward" {
    const a_pos = [_]f32{ 3.2, 9.5, 20.4, 38.9 };
    const b_pos = [_]f32{ 0.8, 5.2, 10.6, 21.5 };
    const a_lo = [_]f32{ 1.0, 6.0, 16.0, 34.0 };
    const a_hi = [_]f32{ 7.0, 14.0, 24.0, 42.0 };
    const b_lo = [_]f32{ 1.0, 1.0, 7.0, 17.0 };
    const b_hi = [_]f32{ 5.0, 9.0, 15.0, 25.0 };
    var tab: [64]f32 = undefined;
    try lookupTable64Build(&a_pos, &b_pos, &a_lo, &a_hi, &b_lo, &b_hi, &tab);
    try expectClose(tab[0], -61.0, 1e-6); // -39 + -22
    try expectClose(tab[4 * 8 + 4], 4.0, 1e-6); // 3 + 1
    try expectClose(tab[7 * 8 + 7], 61.0, 1e-6); // 39 + 22

    const N = 512;
    var idx6: [N]u8 = undefined;
    var fs: [N]i8 = undefined;
    var gw: [N]f32 = undefined;
    for (0..N) |i| {
        idx6[i] = @intCast((i * 7 + 3) % 64);
        fs[i] = @intCast(@as(i32, @intCast((i * 5) % 9)) - 4);
        gw[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.1;
    }
    var out: [N]f32 = undefined;
    try lookupTable64Forward(&a_pos, &b_pos, &a_lo, &a_hi, &b_lo, &b_hi, &idx6, &fs, 4.0, &out);
    try expectSliceClose(out[0..16], &.{ -56.0, -21.0, -33.0, -17.0, 11.0, 26.0, 11.0, 37.0, 38.0, -60.0, -27.0, -44.0, 20.0, 0.0, 20.0, 7.0 }, 1e-6);
    const lg = try lookupTable64Backward(testing.allocator, &gw, &idx6);
    try expectSliceClose(&lg.a_pos, &.{ -2.099999905, -0.799999833, 0.499999881, -0.799999952 }, 1e-6);
    try expectSliceClose(&lg.b_pos, &.{ -0.700000167, -0.499999911, -0.299999982, -0.100000203 }, 1e-6);
}

test "extract p3sum idx6 from shared decoder" {
    const cid: u8 = 16; // u24_p3sum_k3, f1, delta 20, 24 words
    const spec = try v6.codeSpec(cid);
    try testing.expectEqual(@as(u16, 24), spec.n_words);
    var words: [24]u32 = undefined;
    for (0..24) |i| words[i] = 0x9E3779B9 *% @as(u32, @intCast(i + 1));
    try testing.expectEqual(@as(u32, 2654435769), words[0]);
    try testing.expectEqual(@as(u32, 1013904242), words[1]);
    try testing.expectEqual(@as(u32, 3668340011), words[2]);

    const tile_off = [_]u32{0} ++ [_]u32{24};
    const tile_ids = [_]u8{cid};
    const row_scale: [16]f32 = @splat(1.0);
    const view = V6TensorView{
        .rows = 16,
        .cols = 16,
        .codes = &words,
        .tile_off = &tile_off,
        .tile_code_id = &tile_ids,
        .row_scale = &row_scale,
    };
    var p3 = (try extractP3Idx6FromTensor(testing.allocator, view)).?;
    defer p3.deinit();
    try expectClose(@floatCast(p3.delta), 20.0, 0.0);
    try testing.expect(p3.f_s != null);
    const exp_idx = [_]u8{ 57, 16, 0, 30, 11, 33, 13, 39, 44, 37, 29, 24, 18, 34, 57, 61, 58, 20, 22, 2, 31, 3, 63, 57 };
    const exp_fs = [_]i8{ 1, 1, 1, 1, -1, -1, 1, -1, -1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, -1, -1, -1, 1, -1 };
    try testing.expectEqualSlices(u8, &exp_idx, p3.idx6[0..24]);
    try testing.expectEqualSlices(i8, &exp_fs, p3.f_s.?[0..24]);
    var idx_sum: i64 = 0;
    var fs_sum: i64 = 0;
    for (p3.idx6) |v| idx_sum += v;
    for (p3.f_s.?) |v| fs_sum += v;
    try testing.expectEqual(@as(i64, 7735), idx_sum);
    try testing.expectEqual(@as(i64, 16), fs_sum);

    // Reconstruct against the shared decoder with default CB3 tables.
    var decoded: [256]i8 = undefined;
    try v6.decodeTileV6(cid, &words, null, null, true, &decoded);
    const ca = v6.scaleCb3Table(v6.DEFAULT_CB3_A, spec.cb_pct);
    const cb = v6.scaleCb3Table(v6.DEFAULT_CB3_B, spec.cb_pct);
    for (0..256) |i| {
        const idx = p3.idx6[i];
        const ia = idx >> 3;
        const ib = idx & 7;
        var val: f32 = @as(f32, @floatFromInt(ca[ia])) + @as(f32, @floatFromInt(cb[ib]));
        val += @as(f32, @floatFromInt(p3.f_s.?[i])) * @as(f32, @floatCast(p3.delta));
        val = clampF32(val, -127.0, 127.0);
        try testing.expectEqual(@as(i8, @intFromFloat(val)), decoded[i]);
    }

    // Non-uniform codec ids and non-p3sum tensors return null.
    const mixed_ids = [_]u8{ 16, 14 };
    const mixed_view = V6TensorView{
        .rows = 16,
        .cols = 32,
        .codes = &words,
        .tile_off = &tile_off,
        .tile_code_id = &mixed_ids,
        .row_scale = &row_scale,
    };
    try testing.expect((try extractP3Idx6FromTensor(testing.allocator, mixed_view)) == null);
    const p8_ids = [_]u8{v6.PLAIN8_CODE_ID};
    const p8_view = V6TensorView{
        .rows = 16,
        .cols = 16,
        .codes = &words,
        .tile_off = &tile_off,
        .tile_code_id = &p8_ids,
        .row_scale = &row_scale,
    };
    try testing.expect((try extractP3Idx6FromTensor(testing.allocator, p8_view)) == null);
}

test "qad refinement known vector to 1e-6 with zero constant outlier rows" {
    const allocator = testing.allocator;
    const rows = 16;
    const cols = 128;
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    @memset(data, 0.0);
    // row 0: zero row
    // row 1: constant row
    for (0..cols) |c| data[cols + c] = 2.5;
    // row 2: outlier row
    data[2 * cols] = 1000.0;
    for (1..cols) |c| {
        const ci: i32 = @intCast(c % 7);
        data[2 * cols + c] = @as(f32, @floatFromInt(ci - 3)) * 0.01;
    }
    // rows 3..15: generic smooth rows
    for (3..rows) |r| {
        for (0..cols) |c| {
            const x: f64 = 0.13 * @as(f64, @floatFromInt(r + 1)) + 0.07 * @as(f64, @floatFromInt(c + 1));
            const y: f64 = 0.31 * @as(f64, @floatFromInt(c));
            const amp: f64 = 0.5 + 0.2 * @as(f64, @floatFromInt(r % 5));
            data[r * cols + c] = @floatCast(@sin(x) * amp + 0.05 * @cos(y));
        }
    }
    // Quantize each rotated row to get the encoded plain8 codes.
    const q = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q);
    @memset(q, 0);
    const row_buf = try allocator.alloc(f32, cols);
    defer allocator.free(row_buf);
    for (0..rows) |r| {
        @memcpy(row_buf, data[r * cols ..][0..cols]);
        try rotActivationInPlace(row_buf, 1, cols, kir.SEED_COL, 0, ROT_TILE);
        var amax: f32 = 0.0;
        for (row_buf) |v| amax = @max(amax, @abs(v));
        if (amax <= 1e-12) continue;
        const dx = amax / 127.0;
        for (0..cols) |c| {
            const z = row_buf[c] / dx;
            const qv = roundHalfEvenF32(clampF32(z, -127.0, 127.0));
            q[r * cols + c] = @intFromFloat(qv);
        }
    }
    const initial_scale: [rows]f32 = @splat(0.25);
    var tb = try packPlain8Tensor(allocator, q, rows, cols, &initial_scale, null, 0);
    defer tb.deinit();
    const refined = try refineRowScalesClosedForm(allocator, tb.view(rows, cols), data);
    defer allocator.free(refined);
    const expected = [_]f32{
        0.25,         0.125705389,  0.695971243,  0.028368658,  0.0336137924,
        0.0126735038, 0.0171912486, 0.0210616505, 0.0239423993, 0.0288415289,
        0.0113499538, 0.0161164928, 0.0206239183, 0.024631992,  0.0286530268,
        0.011121262,
    };
    try expectSliceClose(refined, &expected, 1e-6);
    try expectClose(refined[0], 0.25, 0.0); // zero code row: den == 0 leaves scale
    try testing.expect(refined[1] > 0.0); // constant data row
    try testing.expect(std.math.isFinite(refined[2])); // outlier row
    try expectClose(refined[2], 0.695971243, 1e-6);

    var std_out: [rows]f32 = undefined;
    try rowScaleInitInto(rows, cols, data, &std_out);
    const expected_std = [_]f32{
        9.99999997e-7, 9.99999997e-7, 88.3883667,  0.763267457, 0.901490927,
        0.347487599,   0.485331863,   0.623310387, 0.761314452, 0.899325192,
        0.34645319,    0.484243125,   0.622288585, 0.760508537, 0.898896396,
        0.346589804,
    };
    try expectSliceClose(&std_out, &expected_std, 1e-4);
}

fn expectRelCloseSlices(actual: []const f32, expected: []const f32, rel_tol: f32) !void {
    try testing.expectEqual(expected.len, actual.len);
    var max_err: f32 = 0.0;
    var max_abs: f32 = 0.0;
    for (expected) |v| {
        try testing.expect(std.math.isFinite(v));
        max_abs = @max(max_abs, @abs(v));
    }
    for (actual, expected) |a, e| {
        try testing.expect(std.math.isFinite(a));
        max_err = @max(max_err, @abs(a - e));
    }
    for (actual) |v| max_abs = @max(max_abs, @abs(v));
    if (max_abs == 0.0) {
        try testing.expectEqual(@as(f32, 0.0), max_err);
        return;
    }
    const rel_err = max_err / max_abs;
    if (rel_err > rel_tol) {
        std.debug.print(
            "relative error {e} exceeds {e} (max_err={e}, max_abs={e})\n",
            .{ rel_err, rel_tol, max_err, max_abs },
        );
    }
    try testing.expect(rel_err <= rel_tol);
}

const QadGemmParityResult = struct {
    out_ng: []f32,
    out_grad: []f32,
    sm_grad: []f32,
    ga: [4]f32,
    gb: [4]f32,
    x_grad: []f32,

    fn deinit(self: *QadGemmParityResult, allocator: std.mem.Allocator) void {
        allocator.free(self.out_ng);
        allocator.free(self.out_grad);
        allocator.free(self.sm_grad);
        allocator.free(self.x_grad);
        self.* = undefined;
    }
};

fn runQadGemmParityPass(
    allocator: std.mem.Allocator,
    qm: *const QadLinear,
    x_in: []const f32,
    grad_out: []const f32,
    tokens: usize,
) !QadGemmParityResult {
    const out_ng = try qm.forwardNoGrad(allocator, x_in, tokens);
    errdefer allocator.free(out_ng);
    var res = try qm.forwardGrad(allocator, x_in, tokens);
    defer res.deinit();
    const out_grad = try allocator.dupe(f32, res.out);
    errdefer allocator.free(out_grad);
    const sm_grad = try allocator.alloc(f32, qm.rows);
    errdefer allocator.free(sm_grad);
    @memset(sm_grad, 0.0);
    const x_grad = try allocator.alloc(f32, tokens * qm.cols);
    errdefer allocator.free(x_grad);
    @memset(x_grad, 0.0);
    var ga: [4]f32 = @splat(0.0);
    var gb: [4]f32 = @splat(0.0);
    var grads = QadLinearGrads{
        .scale_mult = sm_grad,
        .cb3_a_pos = &ga,
        .cb3_b_pos = &gb,
        .grad_x = x_grad,
    };
    try qm.backward(&res, grad_out, &grads);
    return .{
        .out_ng = out_ng,
        .out_grad = out_grad,
        .sm_grad = sm_grad,
        .ga = ga,
        .gb = gb,
        .x_grad = x_grad,
    };
}

fn fillQgadInputs(
    x_in: []f32,
    tokens: usize,
    cols: usize,
    grad_out: []f32,
    rows: usize,
) void {
    for (0..tokens) |t| {
        for (0..cols) |i| {
            const arg: f64 = if (t == 0)
                0.17 * @as(f64, @floatFromInt(i + 1))
            else
                0.11 * @as(f64, @floatFromInt(i + 1));
            x_in[t * cols + i] = @floatCast(if (t == 0) @sin(arg) else @cos(arg));
        }
    }
    for (0..tokens) |t| {
        for (0..rows) |r| {
            const mod: i32 = @intCast((r * 7 + t * 3) % 11);
            grad_out[t * rows + r] = @as(f32, @floatFromInt(mod - 5)) * 0.1;
        }
    }
}

test "qad linear plain8 forward backward and blk scale" {
    const allocator = testing.allocator;
    const rows = 16;
    const cols = 128;
    const tokens = 2;
    const q = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const v: i32 = @intCast((r * 37 + c * 13 + 5) % 255);
            q[r * cols + c] = @intCast(v - 127);
        }
    }
    var row_scale: [rows]f32 = undefined;
    for (&row_scale, 0..) |*v, r| v.* = 0.01 + 0.002 * @as(f32, @floatFromInt(r));
    const blk: [rows]f16 = @splat(1.0);
    var tb = try packPlain8Tensor(allocator, q, rows, cols, &row_scale, &blk, 128);
    defer tb.deinit();
    var qm = try QadLinear.init(allocator, tb.view(rows, cols), .{
        .rfs_a = QAD_RFS_A,
        .tune_cb3 = true,
        .precache_weight_f32 = true,
    });
    defer qm.deinit();
    try testing.expect(qm.w_eff != null);
    try testing.expect(qm.q_i8 == null);
    try testing.expect(qm.base_blk_scale != null);

    const x_in = try allocator.alloc(f32, tokens * cols);
    defer allocator.free(x_in);
    const grad_out = try allocator.alloc(f32, tokens * rows);
    defer allocator.free(grad_out);
    fillQgadInputs(x_in, tokens, cols, grad_out, rows);

    const expected_y = [_]f32{
        -1.51836944, -10.5459566, -6.78139591,  5.02041912,  0.290405184, 7.31441069,  22.6448135,  -16.4291496,
        -22.704525,  -14.6625938, 16.6937714,   6.43655872,  15.0208454,  44.1768646,  -25.3137932, -18.0455265,
        8.67297935,  3.31938839,  -0.666137755, -16.3903236, 0.981612146, -2.67402267, 21.9914742,  4.20182657,
        8.99028397,  -5.63903427, -28.8200665,  6.39479065,  8.71533489,  34.9518471,  7.21452951,  8.11377525,
    };
    var res = try qm.forwardGrad(allocator, x_in, tokens);
    defer res.deinit();
    try expectSliceClose(res.out, &expected_y, 1e-5);

    const exp_sm = [_]f32{
        -0.975411057, -0.449497193, 1.28966546,  7.42730665,  0.421685368, -2.1943233,  0.261335254, 1.260548,
        8.18278217,   -1.57926142,  -7.43339014, -4.49723768, 7.36183691,  -5.34018803, -14.8212557, 1.44095719,
    };
    const exp_x = [_]f32{
        1.35688984, -1.31965053, 0.982779741, -2.41316032,  0.154888213, -2.5377214,  -0.442090094, -0.779550254,
        -2.4023087, -0.82547015, 0.335892379, -0.677644074, 2.06303525,  -2.34106803, 1.33169127,   -1.14927793,
    };
    var sm_grad: [rows]f32 = @splat(0.0);
    var x_grad: [tokens * cols]f32 = @splat(0.0);
    var grads = QadLinearGrads{
        .scale_mult = &sm_grad,
        .cb3_a_pos = null,
        .cb3_b_pos = null,
        .grad_x = &x_grad,
    };
    try qm.backward(&res, grad_out, &grads);
    try expectSliceClose(&sm_grad, &exp_sm, 2e-5);
    try expectSliceClose(x_grad[0..16], exp_x[0..16], 2e-5);
    for (qm.scale_mult) |v| try expectClose(v, 1.0, 0.0);

    const out_ng = try qm.forwardNoGrad(allocator, x_in, tokens);
    defer allocator.free(out_ng);
    try expectSliceClose(out_ng, &expected_y, 3e-5);
}

test "qad linear p3sum lut forward backward clamp and updated tensor" {
    const allocator = testing.allocator;
    const rows = 16;
    const cols = 128;
    const tokens = 2;
    var row_scale: [rows]f32 = undefined;
    for (&row_scale, 0..) |*v, r| v.* = 0.02 + 0.001 * @as(f32, @floatFromInt(r));
    var tb = try packUniformWordsTensor(allocator, 16, rows, cols, &row_scale, 0, 0x1234567);
    defer tb.deinit();
    var qm = try QadLinear.init(allocator, tb.view(rows, cols), .{
        .rfs_a = QAD_RFS_A,
        .tune_cb3 = true,
        .precache_weight_f32 = false,
    });
    defer qm.deinit();
    try testing.expect(qm.idx6_u8 != null);
    try testing.expect(qm.f_s_i8 != null);
    try testing.expect(qm.q_i8 == null);
    try testing.expect(qm.cb3_a_pos != null);
    try testing.expect(qm.cb3_b_pos != null);
    try expectSliceClose(&qm.cb3_a_pos.?, &.{ 3.0, 10.0, 20.0, 38.0 }, 1e-7);
    try expectSliceClose(&qm.cb3_b_pos.?, &.{ 1.0, 5.0, 11.0, 21.0 }, 1e-7);
    try expectSliceClose(&qm.a_lo.?, &.{ 1.0, 6.0, 16.0, 34.0 }, 1e-7);
    try expectSliceClose(&qm.a_hi.?, &.{ 7.0, 14.0, 24.0, 42.0 }, 1e-7);
    try expectSliceClose(&qm.b_lo.?, &.{ 1.0, 1.0, 7.0, 17.0 }, 1e-7);
    try expectSliceClose(&qm.b_hi.?, &.{ 5.0, 9.0, 15.0, 25.0 }, 1e-7);

    const x_in = try allocator.alloc(f32, tokens * cols);
    defer allocator.free(x_in);
    const grad_out = try allocator.alloc(f32, tokens * rows);
    defer allocator.free(grad_out);
    fillQgadInputs(x_in, tokens, cols, grad_out, rows);

    const exp_y = [_]f32{
        -2.32806516, -3.81921911,  6.06990862,  3.35757637,  0.145353153, -1.67618752, 17.1873283,   2.35580873,
        6.81270933,  -0.999880016, -1.43317735, -1.08208525, 7.17720032,  5.93860388,  0.360570401,  -2.69584727,
        -5.56942415, 3.11183167,   1.611238,    8.06135464,  4.40810728,  -5.45020437, -0.207940295, -12.7882214,
        9.35937977,  2.31069088,   -5.8089304,  -8.21674538, -4.94453239, -5.71065235, -4.39428663,  3.27022815,
    };
    var res = try qm.forwardGrad(allocator, x_in, tokens);
    defer res.deinit();
    try expectSliceClose(res.out, &exp_y, 1e-5);

    const exp_sm = [_]f32{
        2.27791715,  0.792071402, -1.05285788, -0.739617467, 1.77777779,  0.502856255, 6.95810795, -3.83646536,
        -3.66102147, -1.45530891, -1.01846778, 2.18439126,   -1.03682566, -1.75878608, 1.4985714,  1.03850627,
    };
    const exp_ga = [_]f32{ -0.113965794, 0.15978986, 0.169754148, 0.113586217 };
    const exp_gb = [_]f32{ -0.169378713, 0.220529854, -0.402282596, 0.245111495 };
    var sm_grad: [rows]f32 = @splat(0.0);
    var ga: [4]f32 = @splat(0.0);
    var gb: [4]f32 = @splat(0.0);
    var grads = QadLinearGrads{
        .scale_mult = &sm_grad,
        .cb3_a_pos = &ga,
        .cb3_b_pos = &gb,
        .grad_x = null,
    };
    try qm.backward(&res, grad_out, &grads);
    try expectSliceClose(&sm_grad, &exp_sm, 2e-5);
    try expectSliceClose(&ga, &exp_ga, 2e-5);
    try expectSliceClose(&gb, &exp_gb, 2e-5);

    // clampParams + toUpdatedTensor into a V6 tensor view.
    qm.scale_mult[0] = 5.0;
    qm.cb3_a_pos.?[0] = 99.0;
    qm.cb3_b_pos.?[3] = -10.0;
    qm.clampParams();
    try expectClose(qm.scale_mult[0], 2.0, 0.0);
    try expectClose(qm.cb3_a_pos.?[0], 7.0, 0.0);
    try expectClose(qm.cb3_b_pos.?[3], 17.0, 0.0);
    var upd = try qm.toUpdatedTensor(allocator);
    defer upd.deinit();
    try expectClose(upd.row_scale[0], 0.04, 1e-7);
    try testing.expectEqualSlices(u8, tb.tile_ids, upd.tile_code_id);
    try testing.expectEqualSlices(u32, tb.codes, upd.codes);
    try testing.expectEqualSlices(i8, &.{ -38, -20, -10, -7, 7, 10, 20, 38 }, &upd.cb3_a.?);
    try testing.expectEqualSlices(i8, &.{ -17, -11, -5, -1, 1, 5, 11, 17 }, &upd.cb3_b.?);

    // tune_cb3=false keeps the frozen-decoded weight path (no LUT params).
    var qm_frozen = try QadLinear.init(allocator, tb.view(rows, cols), .{
        .rfs_a = QAD_RFS_A,
        .tune_cb3 = false,
        .precache_weight_f32 = false,
    });
    defer qm_frozen.deinit();
    try testing.expect(qm_frozen.idx6_u8 == null);
    try testing.expect(qm_frozen.cb3_a_pos == null);
    try testing.expect(qm_frozen.cb3_b_pos == null);
    try testing.expect(qm_frozen.q_i8 != null);
    const out_frozen = try qm_frozen.forwardNoGrad(allocator, x_in, tokens);
    defer allocator.free(out_frozen);
    try testing.expect(isFiniteSlice(out_frozen));
}

test "qad linear nax gemm parity 64x128x64" {
    const allocator = testing.allocator;
    if (!hi4_calib_accel.naxAvailable()) {
        std.debug.print("SKIP qad linear nax gemm parity: Metal 4 NAX unavailable on this host\n", .{});
        return;
    }
    const rows = 64;
    const cols = 128;
    const tokens = 64;
    var row_scale: [rows]f32 = undefined;
    for (&row_scale, 0..) |*v, r| v.* = 0.02 + 0.001 * @as(f32, @floatFromInt(r));
    var tb = try packUniformWordsTensor(allocator, 16, rows, cols, &row_scale, 0, 0x1234567);
    defer tb.deinit();
    var qm = try QadLinear.init(allocator, tb.view(rows, cols), .{
        .rfs_a = QAD_RFS_A,
        .tune_cb3 = true,
        .precache_weight_f32 = false,
    });
    defer qm.deinit();
    try testing.expect(qm.idx6_u8 != null);
    try testing.expect(qm.f_s_i8 != null);
    try testing.expect(qm.cb3_a_pos != null);
    try testing.expect(qm.cb3_b_pos != null);

    const x_in = try allocator.alloc(f32, tokens * cols);
    defer allocator.free(x_in);
    const grad_out = try allocator.alloc(f32, tokens * rows);
    defer allocator.free(grad_out);
    fillQgadInputs(x_in, tokens, cols, grad_out, rows);

    // Save/restore HI2_QAD_NAX around the in-process CPU vs forced-GPU runs.
    const env_name: [*:0]const u8 = "HI2_QAD_NAX";
    const orig_env: ?[:0]u8 = if (QadTestEnv.getenv(env_name)) |raw| blk: {
        const span = std.mem.span(raw);
        const copy = try allocator.allocSentinel(u8, span.len, 0);
        @memcpy(copy[0..span.len], span);
        break :blk copy;
    } else null;
    defer {
        if (orig_env) |value| {
            _ = QadTestEnv.setenv(env_name, value.ptr, 1);
            allocator.free(value);
        } else {
            _ = QadTestEnv.unsetenv(env_name);
        }
    }

    const fb_a = [_]f32{ 1, 2, 3, 4 };
    const fb_b = [_]f32{ 5, 6, 7, 8 };
    var fb_c = [_]f32{ 9, 10, 11, 12 };

    try testing.expectEqual(@as(c_int, 0), QadTestEnv.setenv(env_name, "0", 1));
    try testing.expect(!try hi4_calib_accel.gemmF32Auto(&fb_a, &fb_b, &fb_c, 2, 2, 2, .{}));
    try testing.expectEqualSlices(f32, &.{ 9, 10, 11, 12 }, &fb_c);
    const calls_before_cpu = hi4_calib_accel.gemmGpuCalls();
    var cpu = try runQadGemmParityPass(allocator, &qm, x_in, grad_out, tokens);
    defer cpu.deinit(allocator);
    const calls_after_cpu = hi4_calib_accel.gemmGpuCalls();
    try testing.expectEqual(calls_before_cpu, calls_after_cpu);

    // Auto mode below GPU_MIN_COLS must also decline without touching C.
    try testing.expectEqual(@as(c_int, 0), QadTestEnv.unsetenv(env_name));
    try testing.expect(!try hi4_calib_accel.gemmF32Auto(&fb_a, &fb_b, &fb_c, 2, 2, 2, .{}));
    try testing.expectEqualSlices(f32, &.{ 9, 10, 11, 12 }, &fb_c);

    try testing.expectEqual(@as(c_int, 0), QadTestEnv.setenv(env_name, "1", 1));
    var gpu = try runQadGemmParityPass(allocator, &qm, x_in, grad_out, tokens);
    defer gpu.deinit(allocator);
    const gpu_calls = hi4_calib_accel.gemmGpuCalls() - calls_after_cpu;
    if (gpu_calls < 4) {
        std.debug.print("expected 4 forced GPU GEMMs, got {d}\n", .{gpu_calls});
    }
    try testing.expect(gpu_calls >= 4);

    try expectRelCloseSlices(gpu.out_ng, cpu.out_ng, 1e-4);
    try expectRelCloseSlices(gpu.out_grad, cpu.out_grad, 1e-4);
    try expectRelCloseSlices(gpu.sm_grad, cpu.sm_grad, 1e-4);
    try expectRelCloseSlices(&gpu.ga, &cpu.ga, 1e-4);
    try expectRelCloseSlices(&gpu.gb, &cpu.gb, 1e-4);
    try expectRelCloseSlices(gpu.x_grad, cpu.x_grad, 1e-4);
}

test "qad helpers indexed gather and rms scale gradient" {
    const src = [_]f32{ 1, 2, 3, 4, 5 };
    const idx = [_]u32{ 4, 0, 2, 0 };
    var out: [4]f32 = undefined;
    try indexedGatherInto(&src, &idx, &out);
    try expectSliceClose(&out, &.{ 5, 1, 3, 1 }, 0.0);
    try expectClose(sumSquaredIndexed(&src, &idx), 25.0 + 1.0 + 9.0 + 1.0, 1e-6);
    const x = [_]f32{ 2, -2, 2, -2 };
    const g = [_]f32{ 1, 0, -1, 0 };
    var gx: [4]f32 = undefined;
    try rmsScaleGrad(&x, &g, 1.0, &gx);
    try expectSliceClose(&gx, &.{ 0.5, 0.0, -0.5, 0.0 }, 1e-6);
}

test "adamw known vector cosine schedule and clipping" {
    const allocator = testing.allocator;
    var p = [_]f32{ 1.0, -0.5, 0.25 };
    var grad = [_]f32{ 0.1, -0.2, 0.05 };
    var opt = try AdamW.init(allocator, &.{.{
        .data = &p,
        .grad = &grad,
        .lr = 5e-4,
    }}, .{});
    defer opt.deinit();
    const expected_lrs = [_]f32{ 0.0005, 0.000434099026, 0.000275, 0.000115900974 };
    const expected_p = [_][3]f32{
        .{ 0.999499977, -0.499500006, 0.249500006 },
        .{ 0.999065876, -0.499065906, 0.249065906 },
        .{ 0.99879086, -0.49879092, 0.248790905 },
        .{ 0.998674989, -0.498675019, 0.248675004 },
    };
    for (0..4) |st| {
        opt.setCosineLrs(st, 4, 5e-5);
        try expectClose(opt.params[0].lr, expected_lrs[st], 1e-7);
        opt.step();
        try expectSliceClose(&p, &expected_p[st], 1e-6);
    }
    var p2 = [_]f32{1.0};
    var g2 = [_]f32{100.0};
    var opt2 = try AdamW.init(allocator, &.{.{
        .data = &p2,
        .grad = &g2,
        .lr = 5e-4,
    }}, .{});
    defer opt2.deinit();
    const total = opt2.clipGradNorm(1.0);
    try expectClose(total, 100.0, 1e-4);
    try expectClose(g2[0], 1.0, 1e-5);
}

test "kl objective log softmax gradient and mse" {
    const s_logits = [_]f32{ 1.0, 0.5, -1.0, 2.0, 0.0 };
    const t_logits = [_]f32{ 0.5, 1.0, 0.0, 1.5, -0.2 };
    var s_lp: [5]f32 = undefined;
    var t_lp: [5]f32 = undefined;
    try logSoftmaxClamped(&s_logits, 1, 5, -100.0, &s_lp);
    try logSoftmaxClamped(&t_logits, 1, 5, -100.0, &t_lp);
    try expectSliceClose(&s_lp, &.{ -1.57443798, -2.0744381, -3.5744381, -0.574437976, -2.5744381 }, 1e-6);
    try expectSliceClose(&t_lp, &.{ -1.86719441, -1.36719441, -2.36719441, -0.867194474, -2.56719446 }, 1e-6);
    const loss = try klDivLogTargetBatchmean(&s_lp, &t_lp, 1, 1, 5);
    try expectClose(loss, 0.125704631, 1e-6);

    var glp: [5]f32 = undefined;
    try klGradStudentLogp(&s_lp, &t_lp, 1, 1, 5, &glp);
    try expectSliceClose(&glp, &.{ -0.154556677, -0.254820883, -0.0937433615, -0.420128584, -0.076750569 }, 1e-6);
    var glogits: [5]f32 = undefined;
    try logSoftmaxClampedBackward(&s_logits, &s_lp, &glp, 1, 5, -100.0, &glogits);
    try expectSliceClose(&glogits, &.{ 0.0525672585, -0.129193887, -0.0657121912, 0.142892599, -0.000553943217 }, 1e-6);

    const big = [_]f32{ 1000.0, -2000.0, 0.0 };
    var cl: [3]f32 = undefined;
    try logSoftmaxClamped(&big, 1, 3, -100.0, &cl);
    try expectClose(cl[1], -100.0, 0.0);
    try expectClose(cl[2], -100.0, 0.0);

    const pred = [_]f32{ 1, 2, 3 };
    const tgt = [_]f32{ 0, 0, 0 };
    try expectClose(try mseLoss(&pred, &tgt), 14.0 / 3.0, 1e-6);
    var mg: [3]f32 = undefined;
    try mseLossGrad(&pred, &tgt, 0.5, &mg);
    try expectSliceClose(&mg, &.{ 0.333333343, 0.666666687, 1.0 }, 1e-6);
}

const RunTestCtx = struct {
    nan_loss_step: ?usize = null,
    nan_grad_step: ?usize = null,
    mutate_linear: ?*QadLinear = null,
    mutated: bool = false,
    calls: usize = 0,
};

fn runTestEval(ctx_ptr: *anyopaque, step: usize, batch_index: usize, named: []NamedQadParam) f32 {
    _ = batch_index;
    const ctx: *RunTestCtx = @ptrCast(@alignCast(ctx_ptr));
    ctx.calls += 1;
    if (ctx.mutate_linear) |qm| {
        if (!ctx.mutated) {
            qm.codes[0] +%= 1;
            ctx.mutated = true;
        }
    }
    for (named) |p| {
        if (std.mem.indexOf(u8, p.name, "scale_mult") != null or std.mem.indexOf(u8, p.name, "norm") != null) {
            for (p.grad, 0..) |*g, i| {
                g.* = 0.01 * @as(f32, @floatFromInt((i % 7) + 1)) + 0.0001 * @as(f32, @floatFromInt(step));
            }
        }
    }
    if (ctx.nan_grad_step) |ns| {
        if (ns == step) {
            for (named) |p| {
                if (std.mem.indexOf(u8, p.name, "scale_mult") != null) {
                    p.grad[0] = std.math.nan(f32);
                    break;
                }
            }
        }
    }
    if (ctx.nan_loss_step) |ns| {
        if (ns == step) return std.math.nan(f32);
    }
    return 1.0 - 0.1 * @as(f32, @floatFromInt(step));
}

test "run qad refinement loop selection, skips, clamp, bitstream invariance" {
    const allocator = testing.allocator;
    const rows = 16;
    const cols = 128;
    const q = try allocator.alloc(i8, rows * cols);
    defer allocator.free(q);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const v: i32 = @intCast((r * 19 + c * 7 + 3) % 255);
            q[r * cols + c] = @intCast(v - 127);
        }
    }
    const row_scale: [rows]f32 = @splat(0.01);
    var tb = try packPlain8Tensor(allocator, q, rows, cols, &row_scale, null, 0);
    defer tb.deinit();
    var qm = try QadLinear.init(allocator, tb.view(rows, cols), .{
        .rfs_a = QAD_RFS_A,
        .tune_cb3 = true,
        .precache_weight_f32 = true,
    });
    defer qm.deinit();

    var norm_data = [_]f32{ 0.5, 1.0, 1.5, 2.0 };
    var norm_grad = [_]f32{ 0, 0, 0, 0 };
    var scale_grad: [rows]f32 = @splat(0.0);
    var named = [_]NamedQadParam{
        .{ .name = "model.layers.0.scale_mult", .data = qm.scale_mult, .grad = &scale_grad },
        .{ .name = "model.layers.0.norm.weight", .data = &norm_data, .grad = &norm_grad },
    };
    var sel = try selectQadParams(allocator, &named, true);
    defer sel.deinit();
    try testing.expectEqualSlices(usize, &.{ 0, 1 }, sel.scale_indices);
    try testing.expectEqual(@as(usize, 0), sel.lut_indices.len);
    var sel_no_norm = try selectQadParams(allocator, &named, false);
    defer sel_no_norm.deinit();
    try testing.expectEqualSlices(usize, &.{0}, sel_no_norm.scale_indices);

    var mods = [_]*QadLinear{&qm};
    var ctx = RunTestCtx{};
    const res = try runQadRefinement(allocator, &named, &mods, 2, runTestEval, &ctx, .{
        .target_bpw = 2.5,
        .steps = 4,
        .lr_cb = 0.0,
        .train_norms = true,
    });
    try testing.expect(res.ran);
    try testing.expectEqual(@as(usize, 4), res.steps);
    try expectClose(@floatCast(res.lr_scale), 5e-4, 1e-12);
    try expectClose(res.first_kl, 1.0, 1e-6);
    try expectClose(res.last_kl, 0.7, 1e-6);
    try testing.expectEqual(@as(usize, 0), res.skipped_loss);
    try testing.expectEqual(@as(usize, 0), res.skipped_grad);
    try testing.expectEqual(@as(usize, 0), res.rolled_back);
    try testing.expect(qm.scale_mult[0] < 1.0 and qm.scale_mult[0] > 0.99);
    try testing.expect(norm_data[0] < 0.5);

    // Non-finite loss and gradient steps are skipped and do not update params.
    const before_scalar = qm.scale_mult[0];
    var skip_ctx = RunTestCtx{ .nan_loss_step = 0, .nan_grad_step = 1 };
    const res_skip = try runQadRefinement(allocator, &named, &mods, 1, runTestEval, &skip_ctx, .{
        .target_bpw = 2.5,
        .steps = 3,
        .lr_cb = 0.0,
        .train_norms = true,
    });
    try testing.expect(res_skip.ran);
    try testing.expectEqual(@as(usize, 1), res_skip.skipped_loss);
    try testing.expectEqual(@as(usize, 1), res_skip.skipped_grad);
    try expectClose(res_skip.first_kl, 0.0, 0.0);
    try expectClose(res_skip.last_kl, 0.8, 1e-6);
    try testing.expectEqual(@as(usize, 3), skip_ctx.calls);
    try testing.expect(qm.scale_mult[0] < before_scalar); // only step 2 updated

    // Large lr is clamped to [0.5, 2.0] after the step (positive grad lowers it).
    var clamp_ctx = RunTestCtx{};
    _ = try runQadRefinement(allocator, &named, &mods, 1, runTestEval, &clamp_ctx, .{
        .target_bpw = 2.5,
        .steps = 1,
        .lr_scale = 5.0,
        .lr_cb = 0.0,
        .train_norms = false,
    });
    try expectClose(qm.scale_mult[0], 0.5, 0.0);

    // clip_norm = 0 disables clipping instead of multiplying gradients by 0.
    qm.scale_mult[0] = 1.0;
    var noclip_ctx = RunTestCtx{};
    _ = try runQadRefinement(allocator, &named, &mods, 1, runTestEval, &noclip_ctx, .{
        .target_bpw = 2.5,
        .steps = 1,
        .lr_scale = 5e-4,
        .lr_cb = 0.0,
        .train_norms = false,
        .clip_norm = 0.0,
    });
    try testing.expect(qm.scale_mult[0] < 1.0 and qm.scale_mult[0] > 0.9);

    // Empty inputs return ran = false.
    const empty = try runQadRefinement(allocator, &named, &mods, 0, runTestEval, &clamp_ctx, .{ .steps = 4 });
    try testing.expect(!empty.ran);
    try testing.expectEqual(@as(usize, 0), empty.steps);
    const empty_mods = [_]*QadLinear{};
    const empty2 = try runQadRefinement(allocator, &named, &empty_mods, 1, runTestEval, &clamp_ctx, .{ .steps = 4 });
    try testing.expect(!empty2.ran);

    // Bitstream invariance is verified before returning.
    var mut_ctx = RunTestCtx{ .mutate_linear = &qm };
    try testing.expectError(error.QadBitstreamInvarianceViolated, runQadRefinement(
        allocator,
        &named,
        &mods,
        1,
        runTestEval,
        &mut_ctx,
        .{ .steps = 1, .lr_cb = 0.0 },
    ));
}

test "clamped swiglu activation known values" {
    try expectClose(clampedSwiGluFwd(1.0, 1.0, 1.5), 0.7310585786, 1e-6);
    var dg: f32 = 0;
    var du: f32 = 0;
    clampedSwiGluBwd(1.0, 1.0, 1.5, 1.0, &dg, &du);
    try expectClose(dg, 0.9276705119, 1e-6);
    try expectClose(du, 0.7310585786, 1e-6);
    try expectClose(clampedSwiGluFwd(2.0, 2.0, 1.5), 1.839541312, 1e-5);
    clampedSwiGluBwd(2.0, 2.0, 1.5, 1.0, &dg, &du);
    try expectClose(dg, 0.0, 0.0);
    try expectClose(du, 0.0, 0.0);
}

test "write qheal manifest v6" {
    const allocator = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const ckpt_dir = path_buf[0..dir_len];

    const rows = 16;
    const cols = 128;
    var row_scale: [rows]f32 = undefined;
    for (&row_scale, 0..) |*v, r| v.* = 0.02 + 0.001 * @as(f32, @floatFromInt(r));
    var tb = try packUniformWordsTensor(allocator, 16, rows, cols, &row_scale, 0, 0x1234567);
    defer tb.deinit();
    var qm = try QadLinear.init(allocator, tb.view(rows, cols), .{
        .rfs_a = QAD_RFS_A,
        .tune_cb3 = true,
        .precache_weight_f32 = false,
    });
    defer qm.deinit();
    qm.scale_mult[0] = 1.5;
    qm.cb3_a_pos.?[0] = 5.0;
    qm.cb3_b_pos.?[0] = 3.0;
    const norm = [_]f32{ 0.5, 1.0, 1.5, 2.0 };
    var linears = [_]ManifestLinear{.{
        .name = "model.layers.0.up_proj.weight",
        .linear = &qm,
    }};
    var norms = [_]ManifestNorm{.{
        .name = "model.layers.0.input_layernorm.weight",
        .weight = &norm,
    }};
    const out_path = try writeQhealManifestV6(
        allocator,
        testing.io,
        ckpt_dir,
        &linears,
        &norms,
        "manifests/hi2v6-manifest-test.safetensors",
    );
    defer allocator.free(out_path);
    const raw = try tmp.dir.readFileAlloc(
        testing.io,
        "manifests/hi2v6-manifest-test.safetensors",
        allocator,
        .limited(1 << 20),
    );
    defer allocator.free(raw);
    try testing.expect(raw.len > 8);
    const header_len = std.mem.readInt(u64, raw[0..8], .little);
    try testing.expect(header_len > 0 and 8 + header_len <= raw.len);
    const header = raw[8 .. 8 + header_len];
    try testing.expect(std.mem.indexOf(u8, header, "model.layers.0.up_proj.hi2v6_row_scale") != null);
    try testing.expect(std.mem.indexOf(u8, header, "model.layers.0.up_proj.hi2v6_cb3_a") != null);
    try testing.expect(std.mem.indexOf(u8, header, "model.layers.0.up_proj.hi2v6_cb3_b") != null);
    try testing.expect(std.mem.indexOf(u8, header, "model.layers.0.input_layernorm.weight") != null);
    try testing.expect(std.mem.indexOf(u8, header, "F32") != null);
}

test "batched quantized experts v6 forward backward and routing" {
    const allocator = testing.allocator;
    const H = 128;
    const I = 128;
    const tokens = 2;
    const total_qms = 6;

    var tensors: [total_qms]TestTensorBuf = undefined;
    var qms: [total_qms]QadLinear = undefined;
    var built: usize = 0;
    defer {
        for (0..built) |i| qms[i].deinit();
        for (0..built) |i| tensors[i].deinit();
    }
    for (0..total_qms) |i| {
        const rs = try allocator.alloc(f32, H);
        defer allocator.free(rs);
        for (rs, 0..) |*v, r| v.* = 0.004 + 0.00002 * @as(f32, @floatFromInt(r));
        tensors[i] = try packUniformWordsTensor(
            allocator,
            5, // u24_tri_f1_k2p75_d4: non-plain8, non-p3sum, batchable
            H,
            I,
            rs,
            @intCast(i * 1000),
            @intCast(i * 17 + 3),
        );
        qms[i] = try QadLinear.init(allocator, tensors[i].view(H, I), .{
            .rfs_a = QAD_RFS_A,
            .tune_cb3 = true,
            .precache_weight_f32 = true,
        });
        built = i + 1;
    }

    var hidden: [tokens * H]f32 = undefined;
    for (0..tokens) |t| {
        for (0..H) |c| {
            const arg: f64 = 0.07 * @as(f64, @floatFromInt(t * H + c + 1));
            hidden[t * H + c] = @floatCast(@sin(arg) + 0.2 * @cos(0.13 * arg));
        }
    }
    var grad_out: [tokens * H]f32 = undefined;
    for (0..tokens) |t| {
        for (0..H) |r| {
            const mod: i32 = @intCast((r * 5 + t * 7) % 13);
            grad_out[t * H + r] = @as(f32, @floatFromInt(mod - 6)) * 0.05;
        }
    }

    // Reference single-expert forward/backward through the unbatched wrappers.
    var res_gate = try qms[0].forwardGrad(allocator, &hidden, tokens);
    defer res_gate.deinit();
    var res_up = try qms[1].forwardGrad(allocator, &hidden, tokens);
    defer res_up.deinit();
    var h_act: [tokens * I]f32 = undefined;
    for (0..tokens * I) |i| {
        const g = res_gate.out[i];
        const sig = 1.0 / (1.0 + @exp(-g));
        h_act[i] = (g * sig) * res_up.out[i];
    }
    var res_down = try qms[2].forwardGrad(allocator, &h_act, tokens);
    defer res_down.deinit();
    var down_grad: [H]f32 = @splat(0.0);
    var h_grad: [tokens * I]f32 = @splat(0.0);
    var dgrads = QadLinearGrads{
        .scale_mult = &down_grad,
        .cb3_a_pos = null,
        .cb3_b_pos = null,
        .grad_x = &h_grad,
    };
    try qms[2].backward(&res_down, &grad_out, &dgrads);
    var dgate_out: [tokens * I]f32 = undefined;
    var dup_out: [tokens * I]f32 = undefined;
    for (0..tokens * I) |i| {
        const g = res_gate.out[i];
        const sig = 1.0 / (1.0 + @exp(-g));
        const silu = g * sig;
        const silu_g = sig * (1.0 + g * (1.0 - sig));
        dgate_out[i] = h_grad[i] * res_up.out[i] * silu_g;
        dup_out[i] = h_grad[i] * silu;
    }
    var gate_grad: [I]f32 = @splat(0.0);
    var up_grad: [I]f32 = @splat(0.0);
    var gate_x: [tokens * H]f32 = @splat(0.0);
    var up_x: [tokens * H]f32 = @splat(0.0);
    var ggrads = QadLinearGrads{
        .scale_mult = &gate_grad,
        .cb3_a_pos = null,
        .cb3_b_pos = null,
        .grad_x = &gate_x,
    };
    var ugrads = QadLinearGrads{
        .scale_mult = &up_grad,
        .cb3_a_pos = null,
        .cb3_b_pos = null,
        .grad_x = &up_x,
    };
    try qms[0].backward(&res_gate, &dgate_out, &ggrads);
    try qms[1].backward(&res_up, &dup_out, &ugrads);
    var grad_hidden_ref: [tokens * H]f32 = undefined;
    for (0..tokens * H) |i| grad_hidden_ref[i] = gate_x[i] + up_x[i];

    // Reference multi-expert no-grad output with k = 2 routing.
    const topk_index = [4]u32{ 0, 1, 1, 0 };
    const topk_weight = [4]f32{ 0.6, 0.4, 0.3, 0.7 };
    var out_ref_ng: [tokens * H]f32 = @splat(0.0);
    for (0..2) |e| {
        const g_ng = try qms[e * 3 + 0].forwardNoGrad(allocator, &hidden, tokens);
        defer allocator.free(g_ng);
        const u_ng = try qms[e * 3 + 1].forwardNoGrad(allocator, &hidden, tokens);
        defer allocator.free(u_ng);
        const h_ng = try allocator.alloc(f32, tokens * I);
        defer allocator.free(h_ng);
        for (0..tokens * I) |i| {
            const g = g_ng[i];
            const sig = 1.0 / (1.0 + @exp(-g));
            h_ng[i] = (g * sig) * u_ng[i];
        }
        const d_ng = try qms[e * 3 + 2].forwardNoGrad(allocator, h_ng, tokens);
        defer allocator.free(d_ng);
        for (0..tokens * 2) |flat| {
            if (topk_index[flat] != @as(u32, @intCast(e))) continue;
            const t = flat / 2;
            const w = topk_weight[flat];
            for (0..H) |r| out_ref_ng[t * H + r] += w * d_ng[t * H + r];
        }
    }

    var projs = [2]ExpertProjSet{
        .{ .gate = &qms[0], .up = &qms[1], .down = &qms[2] },
        .{ .gate = &qms[3], .up = &qms[4], .down = &qms[5] },
    };
    try testing.expect(canBatchV6Experts(&projs));
    var batched = try BatchedExpertsV6.init(allocator, &projs, .silu, false, true);
    defer batched.deinit();
    try testing.expectEqual(@as(usize, 2), batched.num_experts);
    try testing.expectEqual(I, batched.inter_dim);
    try testing.expectEqual(H, batched.h_dim);
    try testing.expect(!batched.has_plain8_gu);
    try testing.expect(!batched.has_plain8_dn);
    try testing.expect(!batched.all_plain8_gu);
    try testing.expect(!batched.all_plain8_dn);

    // Single expert (k=1) forward and backward matches the unbatched chain.
    const idx_single = [2]u32{ 0, 0 };
    const w_single = [2]f32{ 1.0, 1.0 };
    var bres = try batched.forwardWithGrad(allocator, &hidden, tokens, &idx_single, &w_single, 1);
    defer bres.deinit();
    try expectSliceClose(bres.out, res_down.out, 1e-5);

    var bsm_gu: [2 * 2 * I]f32 = @splat(0.0);
    var bsm_dn: [2 * H]f32 = @splat(0.0);
    var bgrad_hidden: [tokens * H]f32 = @splat(0.0);
    var bgrad_tw: [tokens]f32 = @splat(0.0);
    var bgrads = BatchedExpertsGrads{
        .scale_mult_gu = &bsm_gu,
        .scale_mult_dn = &bsm_dn,
        .grad_hidden = &bgrad_hidden,
        .grad_topk_w = &bgrad_tw,
    };
    try batched.backward(&bres, &grad_out, &bgrads);
    try expectSliceClose(bsm_gu[0..I], &gate_grad, 2e-4);
    try expectSliceClose(bsm_gu[I .. 2 * I], &up_grad, 2e-4);
    for (bsm_gu[2 * I ..]) |v| try expectClose(v, 0.0, 0.0);
    try expectSliceClose(bsm_dn[0..H], &down_grad, 2e-4);
    for (bsm_dn[H..]) |v| try expectClose(v, 0.0, 0.0);
    try expectSliceClose(&bgrad_hidden, &grad_hidden_ref, 2e-4);
    for (0..tokens) |t| {
        var dot: f64 = 0.0;
        for (0..H) |r| dot += @as(f64, grad_out[t * H + r]) * @as(f64, res_down.out[t * H + r]);
        try expectClose(bgrad_tw[t], @floatCast(dot), 1e-3);
    }

    // Multi-expert no-grad routing matches the reference sum over expert slots.
    const out_ng = try batched.forwardNoGrad(allocator, &hidden, tokens, &topk_index, &topk_weight, 2);
    defer allocator.free(out_ng);
    try expectSliceClose(out_ng, &out_ref_ng, 1e-5);

    // clamp + sync pushes parameters back into the wrapped children.
    batched.scale_mult_gu[0] = 5.0;
    batched.scale_mult_dn[0] = 0.1;
    batched.clampParams();
    try expectClose(batched.scale_mult_gu[0], 2.0, 0.0);
    try expectClose(batched.scale_mult_dn[0], 0.5, 0.0);
    batched.syncToWrapped();
    try expectClose(qms[0].scale_mult[0], 2.0, 0.0);
    try expectClose(qms[2].scale_mult[0], 0.5, 0.0);
}

test "tile scale initialization damping and solver modes" {
    const allocator = testing.allocator;
    const rows = 384;
    const cols = 128;
    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    @memset(w, 0.0);
    // Tile 0: constant 2.0 -> RMS 2.0.
    for (0..128) |r| {
        for (0..128) |c| w[r * cols + c] = 2.0;
    }
    // Tile 1: zero -> RMS 0.
    // Tile 2: single outlier -> 1000 / sqrt(128*128).
    w[256 * cols] = 1000.0;
    var tiles: [3]f32 = undefined;
    try tileScaleInit128Into(rows, cols, w, &tiles);
    try expectSliceClose(&tiles, &.{ 2.0, 0.0, 7.8125 }, 1e-6);

    try expectClose(dampingForName("model.layers.0.mlp.down_proj.weight"), 0.35, 0.0);
    try expectClose(dampingForName("model.layers.0.w2.weight"), 0.35, 0.0);
    try expectClose(dampingForName("model.layers.0.mlp.gate_proj.weight"), 0.10, 0.0);
    try expectClose(dampingForName("model.layers.0.w13.weight"), 0.10, 0.0);
    try expectClose(dampingForName("model.layers.0.self_attn.o_proj.weight"), 0.05, 0.0);
    try expectClose(dampingForName("model.layers.0.w20.weight"), 0.05, 0.0);
    try testing.expectEqualSlices(f64, &HESSIAN_DAMP_LADDER, &.{ 1, 2, 5, 10, 50, 200 });
    try expectClose(@floatCast(hessianDiagShift(1e-9, 0.01, 50.0)), 5e-7, 1e-12);
    try expectClose(@floatCast(hessianDiagShift(4.0, 0.01, 2.0)), 0.08, 1e-12);
    try testing.expectEqual(@as(usize, 64), coldExpertThreshold(32, 0));
    try testing.expectEqual(@as(usize, 128), coldExpertThreshold(128, 0));
    try testing.expectEqual(@as(usize, 200), coldExpertThreshold(128, 200));

    try testing.expectEqual(SolverMode.gptq, selectSolverMode(false, true, 0, 128));
    try testing.expectEqual(SolverMode.gptq_partial_guard, selectSolverMode(false, true, 3, 128));
    try testing.expectEqual(SolverMode.rtn_stability_guard, selectSolverMode(false, true, 128, 128));
    try testing.expectEqual(SolverMode.gptq, selectSolverMode(false, false, 128, 128));
    try testing.expectEqual(SolverMode.rtn_cold_expert, selectSolverMode(true, true, 0, 128));
    try testing.expectEqualStrings("gptq_partial_guard", SolverMode.gptq_partial_guard.name());
    try testing.expectEqualStrings("rtn_cold_expert", SolverMode.rtn_cold_expert.name());
}

test "rotation forward backward transpose identities" {
    const n = 256;
    var x: [n]f32 = undefined;
    var y: [n]f32 = undefined;
    for (0..n) |i| {
        const fi: f64 = @floatFromInt(i + 1);
        x[i] = @floatCast(@sin(0.11 * fi) + 0.3 * @cos(0.23 * fi));
        y[i] = @floatCast(@cos(0.07 * fi) - 0.2 * @sin(0.19 * fi));
    }
    var rot_x: [n]f32 = undefined;
    @memcpy(&rot_x, &x);
    try rotActivationInPlace(&rot_x, 2, 128, kir.SEED_COL, 5, 128);
    var rot_t_y: [n]f32 = undefined;
    @memcpy(&rot_t_y, &y);
    try rotActivationBackwardInPlace(&rot_t_y, 2, 128, kir.SEED_COL, 5, 128);
    var lhs: f64 = 0.0;
    var rhs: f64 = 0.0;
    for (0..n) |i| {
        lhs += @as(f64, rot_x[i]) * @as(f64, y[i]);
        rhs += @as(f64, x[i]) * @as(f64, rot_t_y[i]);
    }
    try expectClose(@floatCast(lhs), @floatCast(rhs), 1e-4);
    try rotActivationBackwardInPlace(&rot_x, 2, 128, kir.SEED_COL, 5, 128);
    try expectSliceClose(&rot_x, &x, 1e-5);

    var unrot_x: [n]f32 = undefined;
    @memcpy(&unrot_x, &x);
    try unrotOutputInPlace(&unrot_x, 2, 128, kir.SEED_ROW, 3, 128);
    var unrot_t_y: [n]f32 = undefined;
    @memcpy(&unrot_t_y, &y);
    try unrotOutputBackwardInPlace(&unrot_t_y, 2, 128, kir.SEED_ROW, 3, 128);
    lhs = 0.0;
    rhs = 0.0;
    for (0..n) |i| {
        lhs += @as(f64, unrot_x[i]) * @as(f64, y[i]);
        rhs += @as(f64, x[i]) * @as(f64, unrot_t_y[i]);
    }
    try expectClose(@floatCast(lhs), @floatCast(rhs), 1e-4);
    try unrotOutputBackwardInPlace(&unrot_x, 2, 128, kir.SEED_ROW, 3, 128);
    try expectSliceClose(&unrot_x, &x, 1e-5);

    // 256-wide tile path.
    var wide: [n]f32 = undefined;
    @memcpy(&wide, &x);
    try rotActivationInPlace(&wide, 1, 256, kir.SEED_COL, 0, 256);
    try rotActivationBackwardInPlace(&wide, 1, 256, kir.SEED_COL, 0, 256);
    try expectSliceClose(&wide, x[0..n], 1e-5);
    var wide_out: [n]f32 = undefined;
    @memcpy(&wide_out, &x);
    try unrotOutputInPlace(&wide_out, 1, 256, kir.SEED_ROW, 0, 256);
    try unrotOutputBackwardInPlace(&wide_out, 1, 256, kir.SEED_ROW, 0, 256);
    try expectSliceClose(&wide_out, x[0..n], 1e-5);
}

test "extract p3sum scaled cb3 table decomposition" {
    const allocator = testing.allocator;
    const cid: u8 = 26; // u24_p3sum_f3_k5p25, cb_pct=125
    const spec = try v6.codeSpec(cid);
    try testing.expectEqual(@as(u16, 125), spec.cb_pct);
    const n_words: usize = spec.n_words;
    const words = try allocator.alloc(u32, n_words);
    defer allocator.free(words);
    for (0..n_words) |i| {
        words[i] = 0xA5A5A5A5 ^ (@as(u32, @intCast(i + 1)) *% 0x9E3779B9);
    }
    const tile_off = [_]u32{ 0, @intCast(n_words) };
    const tile_ids = [_]u8{cid};
    const row_scale: [16]f32 = @splat(1.0);
    const view = V6TensorView{
        .rows = 16,
        .cols = 16,
        .codes = words,
        .tile_off = &tile_off,
        .tile_code_id = &tile_ids,
        .row_scale = &row_scale,
    };
    var p3 = (try extractP3Idx6FromTensor(allocator, view)).?;
    defer p3.deinit();
    try testing.expect(p3.f_s != null);
    try expectClose(@floatCast(p3.delta), @floatFromInt(spec.delta), 0.0);
    for (p3.f_s.?) |fv| try testing.expect(fv >= -4 and fv <= 3);
    var decoded: [256]i8 = undefined;
    try v6.decodeTileV6(cid, words, null, null, true, &decoded);
    const ca = v6.scaleCb3Table(v6.DEFAULT_CB3_A, spec.cb_pct);
    const cb = v6.scaleCb3Table(v6.DEFAULT_CB3_B, spec.cb_pct);
    for (0..256) |i| {
        const idx = p3.idx6[i];
        var val: f32 = @as(f32, @floatFromInt(ca[idx >> 3])) + @as(f32, @floatFromInt(cb[idx & 7]));
        val += @as(f32, @floatFromInt(p3.f_s.?[i])) * @as(f32, @floatCast(p3.delta));
        val = clampF32(val, -127.0, 127.0);
        try testing.expectEqual(@as(i8, @intFromFloat(val)), decoded[i]);
    }
}

test "batched experts v6 metal forward/backward matches cpu" {
    const allocator = testing.allocator;
    const H: usize = 256;
    const I: usize = 256;
    const E: usize = 3;
    const tokens: usize = 16;
    const k: usize = 2;

    var tensors: [E * 3]TestTensorBuf = undefined;
    var qms: [E * 3]QadLinear = undefined;
    var built: usize = 0;
    defer {
        for (0..built) |i| qms[i].deinit();
        for (0..built) |i| tensors[i].deinit();
    }

    const row_scale_i = try allocator.alloc(f32, I);
    defer allocator.free(row_scale_i);
    const row_scale_h = try allocator.alloc(f32, H);
    defer allocator.free(row_scale_h);
    for (0..I) |i| row_scale_i[i] = 0.004 + 0.00003 * @as(f32, @floatFromInt(i % 17));
    for (0..H) |i| row_scale_h[i] = 0.004 + 0.00003 * @as(f32, @floatFromInt(i % 19));

    for (0..E) |e| {
        for (0..3) |p| {
            const rows = if (p < 2) I else H;
            const cols = if (p < 2) H else I;
            const rs = if (p < 2) row_scale_i else row_scale_h;
            tensors[built] = try packUniformWordsTensor(
                allocator,
                5, // u24_tri_f1_k2p75_d4
                rows,
                cols,
                rs,
                @intCast((e * 3 + p) * 1000),
                @intCast(e * 17 + p * 5 + 3),
            );
            qms[built] = try QadLinear.init(allocator, tensors[built].view(rows, cols), .{
                .rfs_a = QAD_RFS_A,
                .tune_cb3 = true,
                .precache_weight_f32 = true,
            });
            built += 1;
        }
    }

    var projs: [E]ExpertProjSet = undefined;
    for (0..E) |e| {
        projs[e] = .{ .gate = &qms[e * 3], .up = &qms[e * 3 + 1], .down = &qms[e * 3 + 2] };
    }
    var batched = try BatchedExpertsV6.init(allocator, &projs, .{ .clamped_swiglu = 10.0 }, true, true);
    defer batched.deinit();

    if (!hi4_calib_accel.metalBatchedAvailable(2 * I, H)) {
        std.debug.print("SKIP batched experts metal parity: Metal batched GEMM unavailable\n", .{});
        return;
    }

    const hidden = try allocator.alloc(f32, tokens * H);
    defer allocator.free(hidden);
    const grad_out = try allocator.alloc(f32, tokens * H);
    defer allocator.free(grad_out);
    for (0..tokens * H) |i| {
        hidden[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 29) % 41)) - 20)) * 0.04;
        grad_out[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 37)) - 18)) * 0.03;
    }
    const topk_idx = try allocator.alloc(u32, tokens * k);
    defer allocator.free(topk_idx);
    const topk_w = try allocator.alloc(f32, tokens * k);
    defer allocator.free(topk_w);
    for (0..tokens) |t| {
        topk_idx[t * k] = @intCast(t % E);
        topk_idx[t * k + 1] = @intCast((t + 1) % E);
        topk_w[t * k] = 0.65;
        topk_w[t * k + 1] = 0.35;
    }

    // Run CPU reference first.
    hi4_calib_accel.setBackendModeOverride(.cpu);
    defer hi4_calib_accel.setBackendModeOverride(null);
    var res_cpu = try batched.forwardWithGrad(allocator, hidden, tokens, topk_idx, topk_w, k);
    defer res_cpu.deinit();
    const sm_gu_cpu = try allocator.alloc(f32, E * 2 * I);
    defer allocator.free(sm_gu_cpu);
    const sm_dn_cpu = try allocator.alloc(f32, E * H);
    defer allocator.free(sm_dn_cpu);
    const gh_cpu = try allocator.alloc(f32, tokens * H);
    defer allocator.free(gh_cpu);
    const gtw_cpu = try allocator.alloc(f32, tokens * k);
    defer allocator.free(gtw_cpu);
    @memset(sm_gu_cpu, 0.0);
    @memset(sm_dn_cpu, 0.0);
    @memset(gtw_cpu, 0.0);
    var grads_cpu = BatchedExpertsGrads{
        .scale_mult_gu = sm_gu_cpu,
        .scale_mult_dn = sm_dn_cpu,
        .grad_hidden = gh_cpu,
        .grad_topk_w = gtw_cpu,
    };
    try batched.backward(&res_cpu, grad_out, &grads_cpu);

    // Run Metal batched path.
    hi4_calib_accel.setBackendModeOverride(null);
    var res_gpu = try batched.forwardWithGrad(allocator, hidden, tokens, topk_idx, topk_w, k);
    defer res_gpu.deinit();
    const sm_gu_gpu = try allocator.alloc(f32, E * 2 * I);
    defer allocator.free(sm_gu_gpu);
    const sm_dn_gpu = try allocator.alloc(f32, E * H);
    defer allocator.free(sm_dn_gpu);
    const gh_gpu = try allocator.alloc(f32, tokens * H);
    defer allocator.free(gh_gpu);
    const gtw_gpu = try allocator.alloc(f32, tokens * k);
    defer allocator.free(gtw_gpu);
    @memset(sm_gu_gpu, 0.0);
    @memset(sm_dn_gpu, 0.0);
    @memset(gtw_gpu, 0.0);
    var grads_gpu = BatchedExpertsGrads{
        .scale_mult_gu = sm_gu_gpu,
        .scale_mult_dn = sm_dn_gpu,
        .grad_hidden = gh_gpu,
        .grad_topk_w = gtw_gpu,
    };
    try batched.backward(&res_gpu, grad_out, &grads_gpu);

    try expectSliceClose(res_gpu.out, res_cpu.out, 2e-3);
    try expectSliceClose(gh_gpu, gh_cpu, 5e-3);
    try expectSliceClose(gtw_gpu, gtw_cpu, 2e-3);
    try expectSliceClose(sm_gu_gpu, sm_gu_cpu, 5e-3);
    try expectSliceClose(sm_dn_gpu, sm_dn_cpu, 5e-3);
}
