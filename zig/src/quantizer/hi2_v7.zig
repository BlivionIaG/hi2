// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! HI2 v7.0 reference quantizer (TrellisMX Mk2 / QTIP stack).
//!
//! Integrates:
//!   1. SmoothQuant/AWQ activation-outlier pre-scaling (`computeSmoothScales`)
//!   2. Sparse pre-FWHT outlier-channel strip (`selectOutlierChannels`, `K_out in {0,4,8,16}`)
//!   3. Right-to-left 16-column Block-LDLQ error feedback (`hi2_hessian.blockLdlFactor`)
//!   4. Hessian-diagonal-weighted 2-pass tail-biting Viterbi (`B = 256`, up to `512`)
//!      for `u24_tri`, `u24_p3sum`, and `v7_mxfp_e2m1_k2`/`v7_mxfp_e2m1_k3`
//!   5. Alternating closed-form Hessian-optimal scale refinement + scale-grid init
//!   6. Probe-gated `u4` power-of-2 micro-exponents (`probeMicroExpGain`)
//!   7. Lagrangian marginal-gain knapsack rate allocator (`allocateRatesKnapsack`)

const std = @import("std");
const v6 = @import("hi2_v6");
const v7 = @import("hi2_v7");
const hess = @import("hi2_hessian");

pub const DEFAULT_BEAM_WIDTH: u16 = 256;
pub const MAX_BEAM_WIDTH: u16 = 512;
pub const MIN_BEAM_WIDTH: u16 = 16;
/// M5U real-layer empirically tuned defaults (`corpus-curated-real.txt` on `LFM3-1.7B`).
/// `damp=1.00` stabilizes `h_in_blocks` LDLQ under heavy-tailed activations (`+0.76..+4.14 dB`
/// held-out output SQNR vs `v6.2` on `L0`, preserving `w_sqnr` ~12.3 dB).
pub const DEFAULT_DAMP: f64 = 1.00;
pub const DEFAULT_SCALE_ITERS: u8 = 1;
pub const DEFAULT_SMOOTH_ALPHA: f64 = 0.0;
pub const EXTREME_ACT_KURT_THRESHOLD: f64 = 500.0;
pub const AUTO_SMOOTH_ALPHA: f64 = 0.25;
pub const AUTO_STRIP_K_OUT: u16 = 8;
pub const AUTO_STRIP_TOP16_PCT: f64 = 5.0;

/// Empirical trellis-state opportunity cost from
/// `docs/research/v62-lowbit-2p35bpw-2026-12-13.md` §2 (~1.35 dB per 0.25 bpw).
pub const TRELLIS_STATE_DB_PER_BPW: f64 = 5.4;

/// Optional GPU/accelerator batch encoder for right-to-left Block-LDLQ strips.
/// Given `n_tiles` independent 16x16 tiles at one column-block `kt`, encodes
/// each tile with `B=128` weighted 2-pass tail-biting Viterbi (`targets` and
/// `weights` are `[n_tiles * 256]`, `q_out` is `[n_tiles * 256]`, `words_out`
/// is `[n_tiles * n_words]` matching `input_major` contiguous `rt` layout).
pub const TrellisBatchEncoderFn = *const fn (
    ctx: ?*anyopaque,
    cid: u8,
    targets: []const f32,
    weights: []const f32,
    n_tiles: u32,
    q_out: []i8,
    words_out: []u32,
) anyerror!void;

/// Pre-factored block-`rot_in` input Hessian shared across multiple projections
/// (e.g., all 256 routed MoE `w13` experts in a layer), eliminating redundant
/// Cholesky factorizations and FWHT block rotations.
pub const PreFactoredInHessian = struct {
    cols: u32,
    rot_in: u16,
    ldls: []hess.LdlFactor,
    diag_w: []f64,
    n_dead_cols: usize = 0,
    dead_cols_enabled: bool = false,

    pub fn deinit(self: *PreFactoredInHessian, allocator: std.mem.Allocator) void {
        for (self.ldls) |*lf| lf.deinit(allocator);
        allocator.free(self.ldls);
        allocator.free(self.diag_w);
        self.* = undefined;
    }
};

/// Rotates and LDL-factors block-diagonal `[cols / rot_in, rot_in, rot_in]` input
/// Hessian once for reuse via `QuantizeOptionsV7.pre_h_in` (matches the unsmoothed,
/// no-dead-column `h_in_blocks` path bit-for-bit).
pub fn factorInBlocks(
    allocator: std.mem.Allocator,
    h_in_blocks: []const f64,
    cols: u32,
    rot_in: u16,
    damp: f64,
) !PreFactoredInHessian {
    return factorInBlocksWithDeadCols(allocator, h_in_blocks, cols, rot_in, damp, null, 0.0);
}

/// Rotates and LDL-factors block-diagonal `[cols / rot_in, rot_in, rot_in]` input
/// Hessian with optional dead-neuron nullspace harvesting, live-only damping, and
/// `blockLdlFactorPsd` (matching `quantizeMatrixV7`'s `h_in_blocks` path exactly).
pub fn factorInBlocksWithDeadCols(
    allocator: std.mem.Allocator,
    h_in_blocks: []const f64,
    cols: u32,
    rot_in: u16,
    damp: f64,
    act_rms: ?[]const f64,
    dead_neuron_rms_thresh: f64,
) !PreFactoredInHessian {
    if (rot_in == 0 or (cols % rot_in) != 0) return error.InvalidRotationTile;
    const blk_k: usize = rot_in;
    const n_in_blk: usize = @as(usize, cols) / blk_k;
    if (h_in_blocks.len != n_in_blk * blk_k * blk_k) return error.InvalidHessianShape;

    var dead_cols: ?[]bool = null;
    defer if (dead_cols) |dc| allocator.free(dc);
    var n_dead_cols: usize = 0;
    const use_dead = (dead_neuron_rms_thresh > 0.0 and act_rms != null);
    if (use_dead) {
        const arms = act_rms.?;
        if (arms.len != cols) return error.LengthMismatch;
        const dc = try allocator.alloc(bool, cols);
        dead_cols = dc;
        n_dead_cols = hess.detectDeadNeurons(arms, dead_neuron_rms_thresh, dc);
    }

    var global_diag_sum: f64 = 0.0;
    var live_diag_sum: f64 = 0.0;
    var live_count: usize = 0;
    for (0..n_in_blk) |bi| {
        const b0 = bi * blk_k;
        const src_b = h_in_blocks[bi * blk_k * blk_k ..][0 .. blk_k * blk_k];
        for (0..blk_k) |i| {
            const d_ii = src_b[i * blk_k + i];
            global_diag_sum += d_ii;
            if (dead_cols == null or !dead_cols.?[b0 + i]) {
                live_diag_sum += d_ii;
                live_count += 1;
            }
        }
    }
    const global_mean_d = @max(global_diag_sum / @as(f64, @floatFromInt(cols)), 1e-12);
    const global_mean_live_d = if (live_count > 0) @max(live_diag_sum / @as(f64, @floatFromInt(live_count)), 1e-12) else 1e-12;

    const ldls = try allocator.alloc(hess.LdlFactor, n_in_blk);
    var built: usize = 0;
    errdefer {
        for (ldls[0..built]) |*lf| lf.deinit(allocator);
        allocator.free(ldls);
    }
    const diag_w = try allocator.alloc(f64, cols);
    errdefer allocator.free(diag_w);
    const hs_b = try allocator.alloc(f64, blk_k * blk_k);
    defer allocator.free(hs_b);
    while (built < n_in_blk) : (built += 1) {
        const b0 = built * blk_k;
        var blk_dead: usize = 0;
        if (dead_cols) |dc| {
            for (dc[b0..][0..blk_k]) |is_dead| {
                if (is_dead) blk_dead += 1;
            }
        }
        ldls[built] = if (blk_dead == blk_k) zero_blk: {
            const l = try allocator.alloc(f64, blk_k * blk_k);
            errdefer allocator.free(l);
            const d = try allocator.alloc(f64, blk_k);
            @memset(l, 0.0);
            @memset(d, 0.0);
            break :zero_blk .{ .k = blk_k, .l = l, .d = d };
        } else live_blk: {
            @memcpy(hs_b, h_in_blocks[built * blk_k * blk_k ..][0 .. blk_k * blk_k]);
            if (blk_dead > 0) {
                _ = hess.harvestDeadNeuronNullspace(hs_b, blk_k, dead_cols.?[b0..][0..blk_k]);
                break :live_blk try factorHessianFwhtWithNullspaceOffset(allocator, hs_b, dead_cols.?[b0..][0..blk_k], rot_in, rot_in, damp, b0, global_mean_live_d);
            }
            if (n_dead_cols > 0) {
                const d_add = damp * global_mean_live_d;
                for (0..blk_k) |i| hs_b[i * blk_k + i] += d_add;
                const hr_d = try rotateHessianBlockFwht(allocator, hs_b, rot_in, rot_in, b0);
                defer allocator.free(hr_d);
                break :live_blk try hess.blockLdlFactorPsd(allocator, hr_d, blk_k, 1e-11);
            }
            const hr_b = try rotateHessianBlockFwht(allocator, hs_b, rot_in, rot_in, b0);
            defer allocator.free(hr_b);
            break :live_blk try hess.blockLdlFactorAbs(allocator, hr_b, blk_k, damp * global_mean_d);
        };
        @memcpy(diag_w[b0..][0..blk_k], ldls[built].d);
    }
    return .{
        .cols = cols,
        .rot_in = rot_in,
        .ldls = ldls,
        .diag_w = diag_w,
        .n_dead_cols = n_dead_cols,
        .dead_cols_enabled = use_dead,
    };
}

pub const QuantizeOptionsV7 = struct {
    cid: u8,
    rot_in: u16 = 128,
    /// Optional outer-dimension sign-flipped FWHT (`1` = off, `128` = `OUTER_SVH`).
    /// Strict invariant: `rot_out == 128` requires `k_out == 0` and `(rows % 128) == 0`.
    rot_out: u16 = 1,
    k_out: u16 = 0,
    blk_k: u32 = 0,
    /// Optional `[cols, cols]` input Hessian `H = X^T X` (unrotated space).
    /// Mutually exclusive with `h_in_diag` and `h_in_blocks`.
    hessian: ?[]const f64 = null,
    /// Optional `[cols, cols]` cross-covariance `G_st = X_s^T X_t` for asymmetric
    /// Block-LDLQ / GPTAQ (`W_eff_asym = W * G_st * (H_ss + λI)^{-1}`, cancels
    /// upstream quantization error at 0 extra bytes). Requires `hessian != null`.
    hessian_asym_g: ?[]const f64 = null,
    /// Optional `[cols]` diagonal input curvature (`diag(X^T X)`, unrotated space)
    /// for wide projections where dense `[cols, cols]` `H_in` is impractical;
    /// expands into independent `rot_in x rot_in` blocks with zero OOM and preserves
    /// dead-input nullspace harvesting. Mutually exclusive with `hessian` and `h_in_blocks`.
    h_in_diag: ?[]const f64 = null,
    /// Optional block-diagonal `[cols / rot_in, rot_in, rot_in]` input Hessian
    /// capturing exact intra-FWHT block correlations (`~5.9 MB` for `7680`,
    /// `~15.3 MB` for `19968`) with live-only damping and `blockLdlFactorPsd`
    /// dead-neuron nullspace preservation. Mutually exclusive with `hessian` and `h_in_diag`.
    h_in_blocks: ?[]const f64 = null,
    /// Optional pre-factored block-`rot_in` input Hessian shared across projections.
    /// Mutually exclusive with `hessian`, `h_in_diag`, `h_in_blocks`, `act_amax`, and `dead_neuron_rms_thresh > 0`.
    pre_h_in: ?*const PreFactoredInHessian = null,
    /// Optional `[cols]` activation abs-max for SmoothQuant/AWQ pre-scaling.
    act_amax: ?[]const f32 = null,
    smooth_alpha: f64 = DEFAULT_SMOOTH_ALPHA,
    use_ldlq: bool = true,
    hessian_weighted: bool = true,
    beam_width: u16 = DEFAULT_BEAM_WIDTH,
    scale_grid_init: bool = true,
    scale_iters: u8 = DEFAULT_SCALE_ITERS,
    damp: f64 = DEFAULT_DAMP,
    w4nl_lut: ?[16]i8 = null,
    /// Optional `[rows]` diagonal output Fisher curvature (`H_out` diag, 0 B runtime).
    h_out_diag: ?[]const f64 = null,
    /// Optional block-diagonal output Fisher `[rows / 16, 16, 16]` for two-sided Block-LDLQ.
    h_out_block: ?[]const f64 = null,
    h_out_block_size: u32 = 0,
    /// Optional `[cols]` input activation RMS for dead-neuron nullspace harvesting.
    act_rms: ?[]const f64 = null,
    /// When `> 0` (e.g. `1e-4` for `relu^2` MoEs), collapses dead neurons to nullspace
    /// and zeros dead output rows' scales.
    dead_neuron_rms_thresh: f64 = 0.0,
    /// Optional accelerator hook (e.g. M5U Metal `KIR_WEIGHTED=1` `B=128` `simd32`
    /// kernel) invoked once per `kt` column block across all `n_rt` independent
    /// row-tiles when `beam_width == 128` and codec family is `u24_tri`/`u24_p3sum`.
    trellis_batch_fn: ?TrellisBatchEncoderFn = null,
    trellis_batch_ctx: ?*anyopaque = null,
    /// When `false` (e.g. called from an outer expert-parallel worker pool), disables
    /// internal `PackCtx`/strip thread spawning to avoid nested OS thread oversubscription.
    allow_inner_threads: bool = true,
};

pub const MatrixEncodedV7 = struct {
    cid: u8,
    tile_order: v7.TileOrder = .input_major,
    rows: u32,
    cols: u32,
    rot_in: u16,
    rot_out: u16 = 1,
    codes: []u32, // [n_kt, n_rt, n_words] AoS input_major
    row_scale: []f32, // [rows]
    exp_u4: []u8, // [rows, (cols / blk_k) / 2] when blk_k > 0, else empty
    blk_k: u32,
    outliers: v7.OutlierStripOwned,
    draft_groups: []v7.DraftU2GroupParams, // [rows * (cols / 128)] for v7_draft_u2 only
    smooth_scales: []f64, // empty when unused; folded into norm at inference (0 B runtime)
    w4nl_lut: ?[16]i8 = null,

    pub fn deinit(self: *MatrixEncodedV7, allocator: std.mem.Allocator) void {
        allocator.free(self.codes);
        allocator.free(self.row_scale);
        allocator.free(self.exp_u4);
        self.outliers.deinit(allocator);
        allocator.free(self.draft_groups);
        allocator.free(self.smooth_scales);
    }

    pub fn effectiveBpw(self: MatrixEncodedV7) !f64 {
        _ = try v7.codeSpecV7(self.cid);
        const total_elems: f64 = @floatFromInt(@as(usize, self.rows) * self.cols);
        const code_bits: f64 = @floatFromInt(self.codes.len * 32);
        const row_scale_bits: f64 = @floatFromInt(self.row_scale.len * 32);
        const exp_bits: f64 = @floatFromInt(self.exp_u4.len * 8);
        const out_bits: f64 = @floatFromInt(
            self.outliers.idx.len * 16 +
                self.outliers.w.len * 8 +
                self.outliers.scale.len * 16,
        );
        const draft_bits: f64 = @floatFromInt(self.draft_groups.len * 32);
        return (code_bits + row_scale_bits + exp_bits + out_bits + draft_bits) / total_elems;
    }
};

pub const ErrorMetrics = struct {
    sqnr_db: f64,
    max_abs: f64,
    rmse: f64,
};

pub const HessianProxyMetrics = struct {
    tr_ref: f64,
    tr_err: f64,
    proxy_sqnr_db: f64,
};

pub fn computeErrorMetrics(ref: []const f32, approx: []const f64) !ErrorMetrics {
    if (ref.len != approx.len or ref.len == 0) return error.LengthMismatch;
    var sig_sq: f64 = 0.0;
    var err_sq: f64 = 0.0;
    var max_abs: f64 = 0.0;
    for (ref, approx) |r, a| {
        const rf: f64 = r;
        const d = a - rf;
        sig_sq += rf * rf;
        err_sq += d * d;
        max_abs = @max(max_abs, @abs(d));
    }
    const rmse = @sqrt(err_sq / @as(f64, @floatFromInt(ref.len)));
    const sqnr_db = if (err_sq == 0.0)
        std.math.inf(f64)
    else if (sig_sq == 0.0)
        -std.math.inf(f64)
    else
        10.0 * @log10(sig_sq / err_sq);
    return .{ .sqnr_db = sqnr_db, .max_abs = max_abs, .rmse = rmse };
}

/// Computes `tr(W H W^T)`, `tr(dW H dW^T)`, and Hessian proxy-output SQNR (dB).
pub fn computeHessianProxyMetrics(
    w_ref: []const f32,
    w_approx: []const f64,
    h: []const f64,
    rows: u32,
    cols: u32,
) !HessianProxyMetrics {
    const k: usize = cols;
    if (w_ref.len != @as(usize, rows) * k or w_approx.len != w_ref.len or h.len != k * k) {
        return error.LengthMismatch;
    }
    var tr_ref: f64 = 0.0;
    var tr_err: f64 = 0.0;
    for (0..rows) |r| {
        const wr = w_ref[r * k ..][0..k];
        const wa = w_approx[r * k ..][0..k];
        for (0..k) |i| {
            const wi: f64 = wr[i];
            const ei: f64 = wi - wa[i];
            const hi = h[i * k ..][0..k];
            var hr_sum: f64 = 0.0;
            var he_sum: f64 = 0.0;
            for (0..k) |j| {
                const wj: f64 = wr[j];
                const ej: f64 = wj - wa[j];
                hr_sum += hi[j] * wj;
                he_sum += hi[j] * ej;
            }
            tr_ref += wi * hr_sum;
            tr_err += ei * he_sum;
        }
    }
    const sqnr_db = if (tr_err <= 0.0)
        std.math.inf(f64)
    else if (tr_ref <= 0.0)
        -std.math.inf(f64)
    else
        10.0 * @log10(tr_ref / tr_err);
    return .{ .tr_ref = tr_ref, .tr_err = tr_err, .proxy_sqnr_db = sqnr_db };
}

fn sigmaCForV7(cid: u8) f64 {
    return switch (cid) {
        1, 2, 33 => 5.196,
        5 => 6.557,
        6 => 6.0,
        9, 10, 34, 35 => 6.856,
        17 => 31.169,
        18 => 34.864,
        23 => 73.32,
        24 => 28.866,
        26 => 34.605,
        28 => 28.788,
        38 => 33.0,
        v7.V7_W4NL_PERM_CODE_ID => 40.0,
        v7.V7_MXFP_E2M1_K2_CODE_ID => 4.2,
        v7.V7_MXFP_E2M1_K3_CODE_ID => 3.8,
        v7.V7_DRAFT_U2_CODE_ID => 1.0,
        else => 5.196,
    };
}

/// Act-order column ranking from diagonal Hessian (IQR-V4 `tcq_order=1`).
pub fn actOrderPermFromDiagHessian(
    allocator: std.mem.Allocator,
    diag_h: []const f64,
) ![]usize {
    if (diag_h.len == 0) return error.InvalidHessianShape;
    for (diag_h) |d| {
        if (!std.math.isFinite(d) or d < 0.0) return error.InvalidHessianShape;
    }
    const perm = try allocator.alloc(usize, diag_h.len);
    for (perm, 0..) |*p, i| p.* = i;
    const SortCtx = struct {
        diag: []const f64,
        fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            if (ctx.diag[a] != ctx.diag[b]) return ctx.diag[a] > ctx.diag[b];
            return a < b;
        }
    };
    std.mem.sort(usize, perm, SortCtx{ .diag = diag_h }, SortCtx.lessThan);
    return perm;
}

/// SmoothQuant / AWQ activation-outlier pre-scale:
/// `s_act[c] = act_amax[c]^alpha / w_amax[c]^(1 - alpha)`, foldable into the
/// preceding RMSNorm/LayerNorm weight (`gamma /= s_act`) at zero runtime cost.
pub fn computeSmoothScales(
    allocator: std.mem.Allocator,
    data: []const f32,
    rows: u32,
    cols: u32,
    act_amax: []const f32,
    alpha: f64,
) ![]f64 {
    if (data.len != @as(usize, rows) * cols or act_amax.len != cols) return error.LengthMismatch;
    if (!std.math.isFinite(alpha) or alpha < 0.0 or alpha > 1.0) return error.InvalidSmoothAlpha;
    const scales = try allocator.alloc(f64, cols);
    errdefer allocator.free(scales);
    for (0..cols) |c| {
        const aa: f64 = act_amax[c];
        if (!std.math.isFinite(aa) or aa < 0.0) return error.InvalidSmoothScale;
        var wa: f64 = 0.0;
        for (0..rows) |r| wa = @max(wa, @abs(@as(f64, data[r * cols + c])));
        if (aa == 0.0 or wa == 0.0) {
            scales[c] = 1.0;
        } else {
            const s = std.math.pow(f64, aa, alpha) / std.math.pow(f64, wa, 1.0 - alpha);
            scales[c] = if (std.math.isFinite(s) and s > 0.0) s else 1.0;
        }
    }
    return scales;
}

/// Selects the top `k_out` high-energy input columns (optionally weighted by
/// diagonal Hessian) and returns them sorted strictly ascending (`< cols`).
pub fn selectOutlierChannels(
    allocator: std.mem.Allocator,
    data: []const f32,
    rows: u32,
    cols: u32,
    k_out: u16,
    diag_h_opt: ?[]const f64,
) ![]u16 {
    if (data.len != @as(usize, rows) * cols) return error.LengthMismatch;
    try v7.validateKOut(k_out, cols);
    if (k_out == 0) return allocator.alloc(u16, 0);
    if (diag_h_opt) |dh| {
        if (dh.len != cols) return error.InvalidHessianShape;
    }

    const energy = try allocator.alloc(f64, cols);
    defer allocator.free(energy);
    @memset(energy, 0.0);
    for (0..rows) |r| {
        const row = data[r * cols ..][0..cols];
        for (row, 0..) |x, c| {
            const xf: f64 = x;
            energy[c] += xf * xf;
        }
    }
    if (diag_h_opt) |dh| {
        for (energy, 0..) |*e, c| {
            if (!std.math.isFinite(dh[c]) or dh[c] < 0.0) return error.InvalidHessianShape;
            e.* *= dh[c];
        }
    }

    const ranked = try actOrderPermFromDiagHessian(allocator, energy);
    defer allocator.free(ranked);

    const out = try allocator.alloc(u16, k_out);
    for (0..k_out) |i| out[i] = @intCast(ranked[i]);
    std.mem.sort(u16, out, {}, std.sort.asc(u16));
    return out;
}

pub const MicroExpResult = struct {
    row_scale: []f32,
    exp_u4: []u8,

    pub fn deinit(self: *MicroExpResult, allocator: std.mem.Allocator) void {
        allocator.free(self.row_scale);
        allocator.free(self.exp_u4);
    }
};

/// Computes per-row scales and packed `u4` relative power-of-2 micro-exponents
/// in the post-FWHT domain (`delta = clamp(floor(-log2(val / max_b)), 0, 15)`).
pub fn computeMicroExpU4(
    allocator: std.mem.Allocator,
    rotated: []const f64,
    rows: u32,
    cols: u32,
    blk_k: u32,
    rot_in: u16,
    sigma_c: f64,
    is_plain8: bool,
    diag_w_opt: ?[]const f64,
) !MicroExpResult {
    if (rotated.len != @as(usize, rows) * cols) return error.LengthMismatch;
    try v7.validateBlkK(blk_k, cols, rot_in);

    const row_scale = try allocator.alloc(f32, rows);
    errdefer allocator.free(row_scale);

    if (blk_k == 0) {
        for (0..rows) |r| {
            const row = rotated[r * cols ..][0..cols];
            if (is_plain8) {
                var amax: f64 = 0.0;
                for (row) |x| amax = @max(amax, @abs(x));
                row_scale[r] = if (amax > 0.0) @floatCast(amax / 127.0) else 1.0;
            } else {
                var ss: f64 = 0.0;
                var dw_sum: f64 = 0.0;
                for (row, 0..) |x, c| {
                    const dw: f64 = if (diag_w_opt) |d| d[c] else 1.0;
                    ss += dw * x * x;
                    dw_sum += dw;
                }
                const rms = if (dw_sum > 0.0) @sqrt(ss / dw_sum) else 0.0;
                row_scale[r] = if (rms > 0.0 and sigma_c > 0.0) @floatCast(rms / sigma_c) else 1.0;
            }
        }
        return .{ .row_scale = row_scale, .exp_u4 = try allocator.alloc(u8, 0) };
    }

    const n_blk: usize = cols / blk_k;
    const exp_u4 = try allocator.alloc(u8, @as(usize, rows) * (n_blk / 2));
    errdefer allocator.free(exp_u4);
    const vals = try allocator.alloc(f64, n_blk);
    defer allocator.free(vals);
    const deltas = try allocator.alloc(u4, n_blk);
    defer allocator.free(deltas);

    for (0..rows) |r| {
        const row = rotated[r * cols ..][0..cols];
        var max_val: f64 = 0.0;
        for (0..n_blk) |b| {
            const blk = row[b * blk_k ..][0..blk_k];
            const v: f64 = if (is_plain8) blk_amax: {
                var am: f64 = 0.0;
                for (blk) |x| am = @max(am, @abs(x));
                break :blk_amax am;
            } else blk_rms: {
                var ss: f64 = 0.0;
                for (blk) |x| ss += x * x;
                break :blk_rms @sqrt(ss / @as(f64, @floatFromInt(blk_k)));
            };
            vals[b] = v;
            max_val = @max(max_val, v);
        }

        const denom: f64 = if (is_plain8) 127.0 else sigma_c;
        row_scale[r] = if (max_val > 0.0 and denom > 0.0) @floatCast(max_val / denom) else 1.0;
        for (0..n_blk) |b| {
            if (max_val == 0.0 or vals[b] <= 0.0) {
                deltas[b] = 15;
            } else {
                const ratio = @min(1.0, vals[b] / max_val);
                const clamped = std.math.clamp(@floor(-@log2(ratio)), 0.0, 15.0);
                deltas[b] = @intFromFloat(clamped);
            }
        }
        try v7.MicroExpU4.pack(exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2], deltas);
    }

    return .{ .row_scale = row_scale, .exp_u4 = exp_u4 };
}

fn forwardFwhtRowsOffset(mat: []f64, rows: u32, cols: u32, rot_in: u16, col_offset: usize) void {
    for (0..rows) |r| {
        const row = mat[r * cols ..][0..cols];
        for (row, 0..) |*x, c| {
            x.* *= v6.pwSgnF64(@intCast(col_offset + c), v7.SEED_COL);
        }
        v6.fwhtTileInplaceF64(row, rot_in);
    }
}

fn forwardFwhtRows(mat: []f64, rows: u32, cols: u32, rot_in: u16) void {
    forwardFwhtRowsOffset(mat, rows, cols, rot_in, 0);
}

fn inverseFwhtRows(mat: []f64, rows: u32, cols: u32, rot_in: u16) void {
    for (0..rows) |r| {
        const row = mat[r * cols ..][0..cols];
        v6.fwhtTileInplaceF64(row, rot_in);
        for (row, 0..) |*x, c| {
            x.* *= v6.pwSgnF64(@intCast(c), v7.SEED_COL);
        }
    }
}

/// Column-wise sign-flipped orthonormal FWHT (`OUTER_SVH`, `rot_out=128`, 0 extra bpw).
fn forwardOuterSvhCols(allocator: std.mem.Allocator, mat: []f64, rows: u32, cols: u32, rot_out: u16) !void {
    if (rot_out == 1) return;
    if (rot_out != 128 or (rows % rot_out) != 0) return error.InvalidHi2V7Shape;
    const col_buf = try allocator.alloc(f64, rows);
    defer allocator.free(col_buf);
    for (0..cols) |c| {
        for (0..rows) |r| col_buf[r] = mat[r * cols + c] * v6.pwSgnF64(@intCast(r), v7.SEED_ROW_V6);
        v6.fwhtTileInplaceF64(col_buf, rot_out);
        for (0..rows) |r| mat[r * cols + c] = col_buf[r];
    }
}

fn inverseOuterSvhCols(allocator: std.mem.Allocator, mat: []f64, rows: u32, cols: u32, rot_out: u16) !void {
    if (rot_out == 1) return;
    if (rot_out != 128 or (rows % rot_out) != 0) return error.InvalidHi2V7Shape;
    const col_buf = try allocator.alloc(f64, rows);
    defer allocator.free(col_buf);
    for (0..cols) |c| {
        for (0..rows) |r| col_buf[r] = mat[r * cols + c];
        v6.fwhtTileInplaceF64(col_buf, rot_out);
        for (0..rows) |r| mat[r * cols + c] = col_buf[r] * v6.pwSgnF64(@intCast(r), v7.SEED_ROW_V6);
    }
}

/// Asymmetric GPTAQ / Block-LDLQ target transform:
/// Minimizes `||X_s W_asym^T - X_t W^T||_F^2` given `H_ss = X_s^T X_s` and
/// `G_st = X_s^T X_t`, yielding `W_eff_asym = W @ G_st^T @ (H_ss + λI)^{-1}`.
fn applyAsymGptAqTarget(
    allocator: std.mem.Allocator,
    w_rows: []f64,
    h_ss: []const f64,
    g_st: []const f64,
    rows: u32,
    cols: u32,
    damp: f64,
) !void {
    const ku: usize = cols;
    if (h_ss.len != ku * ku or g_st.len != ku * ku) return error.InvalidHessianShape;
    var inv_f = try hess.inverseFactor(allocator, h_ss, ku, damp);
    defer inv_f.deinit(allocator);
    // H_d^{-1} = U^T U (since U is upper triangular).
    const hinv = try allocator.alloc(f64, ku * ku);
    defer allocator.free(hinv);
    for (0..ku) |i| {
        for (0..ku) |j| {
            var s: f64 = 0.0;
            const t_max = @min(i, j) + 1;
            for (0..t_max) |t| s += inv_f.u[t * ku + i] * inv_f.u[t * ku + j];
            hinv[i * ku + j] = s;
        }
    }
    const m_mat = try allocator.alloc(f64, ku * ku);
    defer allocator.free(m_mat);
    for (0..ku) |i| {
        for (0..ku) |j| {
            var s: f64 = 0.0;
            for (0..ku) |t| s += g_st[t * ku + i] * hinv[t * ku + j];
            m_mat[i * ku + j] = s;
        }
    }
    const tmp = try allocator.alloc(f64, ku);
    defer allocator.free(tmp);
    for (0..rows) |r| {
        const row = w_rows[r * ku ..][0..ku];
        for (0..ku) |j| {
            var s: f64 = 0.0;
            for (0..ku) |i| s += row[i] * m_mat[i * ku + j];
            tmp[j] = s;
        }
        @memcpy(row, tmp);
    }
}

/// Computes `H_rot = R_b H_b R_b^T` for one `rot_in x rot_in` diagonal block
/// starting at global column `col_offset` (`R_b = FWHT(rot_in) * D_col[col_offset..]`).
pub fn rotateHessianBlockFwht(
    allocator: std.mem.Allocator,
    h: []const f64,
    k: u32,
    rot_in: u16,
    col_offset: usize,
) ![]f64 {
    const ku: usize = k;
    if (h.len != ku * ku or (k % rot_in) != 0) return error.InvalidHessianShape;
    const out = try allocator.alloc(f64, ku * ku);
    errdefer allocator.free(out);
    @memcpy(out, h);
    forwardFwhtRowsOffset(out, k, k, rot_in, col_offset);
    // Transpose, apply forwardFwhtRowsOffset again (= left-multiply by R_b), transpose back.
    for (0..ku) |i| {
        for (i + 1..ku) |j| std.mem.swap(f64, &out[i * ku + j], &out[j * ku + i]);
    }
    forwardFwhtRowsOffset(out, k, k, rot_in, col_offset);
    for (0..ku) |i| {
        for (i + 1..ku) |j| std.mem.swap(f64, &out[i * ku + j], &out[j * ku + i]);
    }
    return out;
}

/// Computes `H_rot = R H R^T` where `R = FWHT(rot_in) * D_col`.
pub fn rotateHessianFwht(
    allocator: std.mem.Allocator,
    h: []const f64,
    k: u32,
    rot_in: u16,
) ![]f64 {
    return rotateHessianBlockFwht(allocator, h, k, rot_in, 0);
}

/// Factors a nullspace-harvested unrotated Hessian (or `rot_in x rot_in` block
/// starting at `col_offset`) in FWHT space while keeping dead input directions
/// (`dead_cols[i] == true`) strictly in the nullspace. Damping is added only to
/// live unrotated diagonal entries before rotation, and `blockLdlFactorPsd`
/// factors the rotated PSD matrix without re-damping the rotated dead subspace.
fn factorHessianFwhtWithNullspaceOffset(
    allocator: std.mem.Allocator,
    hs: []const f64,
    dead_cols: []const bool,
    cols: u32,
    rot_in: u16,
    damp: f64,
    col_offset: usize,
    mean_live_override: ?f64,
) !hess.LdlFactor {
    const ku: usize = cols;
    if (hs.len != ku * ku or dead_cols.len != ku) return error.InvalidHessianShape;
    const mean_live_d: f64 = if (mean_live_override) |m| m else blk: {
        var live_diag_sum: f64 = 0.0;
        var live_count: usize = 0;
        for (0..ku) |i| {
            if (!dead_cols[i]) {
                live_diag_sum += hs[i * ku + i];
                live_count += 1;
            }
        }
        if (live_count == 0) return error.HessianNotFactorisable;
        break :blk @max(live_diag_sum / @as(f64, @floatFromInt(live_count)), 1e-12);
    };

    const hs_damped = try allocator.alloc(f64, ku * ku);
    defer allocator.free(hs_damped);

    var attempt: u32 = 0;
    while (attempt < 6) : (attempt += 1) {
        @memcpy(hs_damped, hs);
        const d_add = damp * mean_live_d * std.math.pow(f64, 10, @floatFromInt(attempt));
        for (0..ku) |i| {
            if (!dead_cols[i]) hs_damped[i * ku + i] += d_add;
        }
        const hr = try rotateHessianBlockFwht(allocator, hs_damped, cols, rot_in, col_offset);
        defer allocator.free(hr);
        const lf = hess.blockLdlFactorPsd(allocator, hr, cols, 1e-11) catch |err| switch (err) {
            error.HessianNotFactorisable => continue,
            else => return err,
        };
        return lf;
    }
    return error.HessianNotFactorisable;
}

fn factorHessianFwhtWithNullspace(
    allocator: std.mem.Allocator,
    hs: []const f64,
    dead_cols: []const bool,
    cols: u32,
    rot_in: u16,
    damp: f64,
) !hess.LdlFactor {
    return factorHessianFwhtWithNullspaceOffset(allocator, hs, dead_cols, cols, rot_in, damp, 0, null);
}

const TrellisStepResult = struct {
    cost: f32,
    fine_packed: u32,
};

fn evalTrellisStep(
    spec: v7.V7CodeSpec,
    win: u32,
    k0: u32,
    y: *const [4]f32,
    w_err: *const [4]f32,
    cb3_a: [8]i8,
    cb3_b: [8]i8,
) TrellisStepResult {
    const a: u32 = (win & 0xFF_FFFF) *% (k0 & 0xFF_FFFF);
    const fb: u8 = spec.f_bits;
    const delta: i32 = spec.delta;
    const sym: i32 = if (fb > 0) (@as(i32, 1) << @intCast(fb)) - 1 else 0;
    const bias_asym: i32 = if (fb >= 3) (@as(i32, 1) << @intCast(fb - 1)) else 0;

    var err: f32 = 0.0;
    var fine_packed: u32 = 0;

    for (0..4) |lane| {
        const sh: u5 = @intCast(8 * lane);
        var q: i32 = 0;
        var f_lane: i32 = 0;
        switch (spec.fam) {
            v7.FAM_V7_MXFP_E2M1 => {
                const idx: usize = @intCast((a >> @intCast(8 * lane + 4)) & 0x0F);
                q = v7.OCP_E2M1_X2_LUT[idx];
            },
            v6.FAM_U24_TRI => {
                const hi: i32 = @intCast((a >> (sh + 4)) & 0x0F);
                const lo: i32 = @intCast((a >> sh) & 0x0F);
                const base: i32 = hi - lo;
                if (fb == 0) {
                    q = base;
                } else {
                    const ideal = (y[lane] - @as(f32, @floatFromInt(base)) + @as(f32, @floatFromInt(delta * sym))) /
                        @as(f32, @floatFromInt(2 * delta));
                    f_lane = @intFromFloat(std.math.clamp(@round(ideal), 0.0, @as(f32, @floatFromInt(sym))));
                    q = std.math.clamp(base + delta * (2 * f_lane - sym), -127, 127);
                }
            },
            v6.FAM_U24_P3SUM => {
                const bk: usize = @intCast((a >> sh) & 0xFF);
                const base: i32 = @as(i32, cb3_a[(bk >> 5) & 7]) + @as(i32, cb3_b[(bk >> 1) & 7]);
                if (fb == 0) {
                    q = std.math.clamp(base, -127, 127);
                } else if (fb >= 3) {
                    const ideal = (y[lane] - @as(f32, @floatFromInt(base))) / @as(f32, @floatFromInt(delta)) +
                        @as(f32, @floatFromInt(bias_asym));
                    f_lane = @intFromFloat(std.math.clamp(@round(ideal), 0.0, @as(f32, @floatFromInt(sym))));
                    q = std.math.clamp(base + delta * (f_lane - bias_asym), -127, 127);
                } else {
                    const ideal = (y[lane] - @as(f32, @floatFromInt(base)) + @as(f32, @floatFromInt(delta * sym))) /
                        @as(f32, @floatFromInt(2 * delta));
                    f_lane = @intFromFloat(std.math.clamp(@round(ideal), 0.0, @as(f32, @floatFromInt(sym))));
                    q = std.math.clamp(base + delta * (2 * f_lane - sym), -127, 127);
                }
            },
            else => unreachable,
        }
        fine_packed |= @as(u32, @intCast(f_lane)) << sh;
        const d: f32 = @as(f32, @floatFromInt(q)) - y[lane];
        err += w_err[lane] * d * d;
    }
    return .{ .cost = err, .fine_packed = fine_packed };
}

const BeamEntry = struct {
    state: u32,
    cost: f32,
    prev: u16,
    branch: u16,
    fine: u32,
};

fn lessBeamCost(_: void, a: BeamEntry, b: BeamEntry) bool {
    if (a.cost != b.cost) return a.cost < b.cost;
    return a.state < b.state;
}

fn dedupTopBeamFast(
    cands: []BeamEntry,
    beam_out: []BeamEntry,
    hash_slots: []u32,
    survivors: []u32,
) void {
    const mask = hash_slots.len - 1;
    const EMPTY: u32 = 0xFFFF_FFFF;
    @memset(hash_slots, EMPTY);
    var n_surv: usize = 0;

    for (cands, 0..) |c, i| {
        if (!std.math.isFinite(c.cost)) continue;
        var h: usize = (c.state *% 0x9E37_79B1) >> @intCast(32 - @ctz(hash_slots.len));
        while (true) : (h = (h + 1) & mask) {
            const si = hash_slots[h];
            if (si == EMPTY) {
                hash_slots[h] = @intCast(i);
                survivors[n_surv] = @intCast(h);
                n_surv += 1;
                break;
            }
            if (cands[si].state == c.state) {
                if (c.cost < cands[si].cost) hash_slots[h] = @intCast(i);
                break;
            }
        }
    }

    for (0..n_surv) |j| survivors[j] = hash_slots[survivors[j]];
    const surv_idx = survivors[0..n_surv];
    const SortIdx = struct {
        entries: []const BeamEntry,
        fn lessThan(ctx: @This(), a: u32, b: u32) bool {
            const ea = ctx.entries[a];
            const eb = ctx.entries[b];
            if (ea.cost != eb.cost) return ea.cost < eb.cost;
            return ea.state < eb.state;
        }
    };
    std.sort.pdq(u32, surv_idx, SortIdx{ .entries = cands }, SortIdx.lessThan);
    const take = @min(n_surv, beam_out.len);
    for (0..take) |i| beam_out[i] = cands[surv_idx[i]];
    for (take..beam_out.len) |i| {
        beam_out[i] = .{ .state = EMPTY, .cost = std.math.inf(f32), .prev = 0, .branch = 0, .fine = 0 };
    }
}

/// Reusable workspace for `encodeWeightedTrellisTile`.
const TrellisScratch = struct {
    beam_w: usize,
    cur: []BeamEntry,
    next_beam: []BeamEntry,
    cands: []BeamEntry,
    hash_slots: []u32,
    survivors: []u32,
    prev_hist: []u16,
    br_hist: []u16,
    fine_hist: []u32,

    fn init(allocator: std.mem.Allocator, beam_w: usize) !TrellisScratch {
        const cand_cap = beam_w * 4;
        const hash_cap = std.math.ceilPowerOfTwo(usize, cand_cap * 2) catch return error.OutOfMemory;
        const cur = try allocator.alloc(BeamEntry, beam_w);
        errdefer allocator.free(cur);
        const next_beam = try allocator.alloc(BeamEntry, beam_w);
        errdefer allocator.free(next_beam);
        const cands = try allocator.alloc(BeamEntry, cand_cap);
        errdefer allocator.free(cands);
        const hash_slots = try allocator.alloc(u32, hash_cap);
        errdefer allocator.free(hash_slots);
        const survivors = try allocator.alloc(u32, cand_cap);
        errdefer allocator.free(survivors);
        const prev_hist = try allocator.alloc(u16, 64 * beam_w);
        errdefer allocator.free(prev_hist);
        const br_hist = try allocator.alloc(u16, 64 * beam_w);
        errdefer allocator.free(br_hist);
        const fine_hist = try allocator.alloc(u32, 64 * beam_w);
        errdefer allocator.free(fine_hist);
        return .{
            .beam_w = beam_w,
            .cur = cur,
            .next_beam = next_beam,
            .cands = cands,
            .hash_slots = hash_slots,
            .survivors = survivors,
            .prev_hist = prev_hist,
            .br_hist = br_hist,
            .fine_hist = fine_hist,
        };
    }

    fn deinit(self: *TrellisScratch, allocator: std.mem.Allocator) void {
        allocator.free(self.cur);
        allocator.free(self.next_beam);
        allocator.free(self.cands);
        allocator.free(self.hash_slots);
        allocator.free(self.survivors);
        allocator.free(self.prev_hist);
        allocator.free(self.br_hist);
        allocator.free(self.fine_hist);
    }
};

/// Hessian-diagonal-weighted 2-pass tail-biting Viterbi encoder supporting
/// `u24_tri`, `u24_p3sum`, and `v7_mxfp_e2m1_k2`/`v7_mxfp_e2m1_k3`.
fn encodeWeightedTrellisTileWithScratch(
    sc: *TrellisScratch,
    spec: v7.V7CodeSpec,
    target: *const [v7.TILE_ELEMS_V7]f32,
    weights: *const [v7.TILE_ELEMS_V7]f32,
    q_out: *[v7.TILE_ELEMS_V7]i8,
    words_out: []u32,
) !void {
    if (words_out.len != spec.n_words) return error.InvalidHi2V7TileWords;
    const ks: u32 = spec.ks_c;
    const m_bits: u32 = 24 - ks;
    const state_mask: u32 = (@as(u32, 1) << @intCast(m_bits)) - 1;
    const n_close: u32 = (m_bits + ks - 1) / ks;
    const bc: u32 = 64 * ks;
    const wc: usize = (@as(usize, 64) * ks + 31) / 32;
    const n_branches: u32 = @as(u32, 1) << @intCast(ks);
    const beam_w = sc.beam_w;
    const cb3_a = v6.scaleCb3Table(v6.DEFAULT_CB3_A, spec.cb_pct);
    const cb3_b = v6.scaleCb3Table(v6.DEFAULT_CB3_B, spec.cb_pct);

    var s0: u32 = 0;
    for (0..2) |pass| {
        for (sc.cur, 0..) |*e, i| {
            e.* = .{
                .state = if (pass == 0) 0 else s0,
                .cost = if (i == 0) 0.0 else std.math.inf(f32),
                .prev = 0,
                .branch = 0,
                .fine = 0,
            };
        }
        const start_state: u32 = if (pass == 0) 0 else s0;

        for (0..64) |t| {
            var req_mask: u32 = 0;
            var req_val: u32 = 0;
            if (pass == 1 and t >= 64 - n_close) {
                for (0..ks) |j| {
                    const pos: u32 = @intCast(t * ks + j);
                    if (pos >= bc - m_bits) {
                        const s0_bit: u5 = @intCast(bc - 1 - pos);
                        const b_bit: u32 = @as(u32, 1) << @intCast(ks - 1 - j);
                        req_mask |= b_bit;
                        req_val |= ((start_state >> s0_bit) & 1) * b_bit;
                    }
                }
            }
            const k0 = v6.U24_K0[t & 3];
            const y: [4]f32 = target[t * 4 ..][0..4].*;
            const w_err: [4]f32 = weights[t * 4 ..][0..4].*;
            const n_prev: usize = if (t == 0) 1 else beam_w;
            var n_cand: usize = 0;

            for (0..n_prev) |pi| {
                const pe = sc.cur[pi];
                if (!std.math.isFinite(pe.cost)) continue;
                var top4: [4]BeamEntry = @splat(.{
                    .state = 0xFFFF_FFFF,
                    .cost = std.math.inf(f32),
                    .prev = 0,
                    .branch = 0,
                    .fine = 0,
                });
                var bi: u32 = 0;
                while (bi < n_branches) : (bi += 1) {
                    if ((bi & req_mask) != req_val) continue;
                    const win: u32 = ((pe.state << @intCast(ks)) | bi) & 0xFF_FFFF;
                    const res = evalTrellisStep(spec, win, k0, &y, &w_err, cb3_a, cb3_b);
                    const tot = pe.cost + res.cost;
                    if (tot >= top4[3].cost) continue;
                    const entry = BeamEntry{
                        .state = win & state_mask,
                        .cost = tot,
                        .prev = @intCast(pi),
                        .branch = @intCast(bi),
                        .fine = res.fine_packed,
                    };
                    var pos_i: usize = 3;
                    while (pos_i > 0 and entry.cost < top4[pos_i - 1].cost) : (pos_i -= 1) {
                        top4[pos_i] = top4[pos_i - 1];
                    }
                    top4[pos_i] = entry;
                }
                for (top4) |e| {
                    if (!std.math.isFinite(e.cost)) break;
                    sc.cands[n_cand] = e;
                    n_cand += 1;
                }
            }

            dedupTopBeamFast(sc.cands[0..n_cand], sc.next_beam, sc.hash_slots, sc.survivors);
            @memcpy(sc.cur, sc.next_beam);
            for (0..beam_w) |i| {
                sc.prev_hist[t * beam_w + i] = sc.cur[i].prev;
                sc.br_hist[t * beam_w + i] = sc.cur[i].branch;
                sc.fine_hist[t * beam_w + i] = sc.cur[i].fine;
            }
        }
        if (pass == 0) s0 = sc.cur[0].state;
    }

    var branches: [64]u16 = undefined;
    var fines: [64]u32 = undefined;
    var idx: usize = 0;
    var t: usize = 64;
    while (t > 0) {
        t -= 1;
        branches[t] = sc.br_hist[t * beam_w + idx];
        fines[t] = sc.fine_hist[t * beam_w + idx];
        idx = sc.prev_hist[t * beam_w + idx];
    }

    @memset(words_out, 0);
    for (0..64) |step| {
        const br: u32 = branches[step];
        for (0..ks) |j| {
            const pos: usize = step * ks + j;
            const bit: u32 = (br >> @intCast(ks - 1 - j)) & 1;
            words_out[pos >> 5] |= bit << @intCast(31 - (pos & 31));
        }
    }
    if (spec.f_bits > 0) {
        const fb = spec.f_bits;
        const w_fine = words_out[wc..];
        for (0..64) |step| {
            const bit_pos: usize = step * @as(usize, fb);
            const wi: usize = bit_pos >> 3;
            const sb: u5 = @intCast(bit_pos & 7);
            const lo_b: u8 = @min(fb, 8 - @as(u8, sb));
            const lo_mask_byte: u32 = if (lo_b >= 8) 0xFF else ((@as(u32, 1) << @intCast(lo_b)) - 1);
            const lo_m: u32 = lo_mask_byte * 0x01010101;
            w_fine[wi] |= (fines[step] & lo_m) << sb;
            if (lo_b < fb) {
                const hi_b: u8 = fb - lo_b;
                const hi_mask_byte: u32 = (@as(u32, 1) << @intCast(hi_b)) - 1;
                const hi_m: u32 = hi_mask_byte * 0x01010101;
                w_fine[wi + 1] |= (fines[step] >> @intCast(lo_b)) & hi_m;
            }
        }
    }

    try v7.decodeTileV7(spec.code_id, words_out, null, null, null, true, q_out);
}

pub fn encodeWeightedTrellisTile(
    allocator: std.mem.Allocator,
    cid: u8,
    beam_width: u16,
    target: *const [v7.TILE_ELEMS_V7]f32,
    weights: *const [v7.TILE_ELEMS_V7]f32,
    q_out: *[v7.TILE_ELEMS_V7]i8,
    words_out: []u32,
) !void {
    if (beam_width < MIN_BEAM_WIDTH or beam_width > MAX_BEAM_WIDTH) return error.InvalidBeamWidth;
    const spec = try v7.codeSpecV7(cid);
    var scratch = try TrellisScratch.init(allocator, beam_width);
    defer scratch.deinit(allocator);
    try encodeWeightedTrellisTileWithScratch(&scratch, spec, target, weights, q_out, words_out);
}

fn roundEvenF64(x: f64) f64 {
    const f = @floor(x);
    if (x - f == 0.5) {
        const fi: i64 = @intFromFloat(f);
        return if ((fi & 1) == 0) f else f + 1.0;
    }
    return @round(x);
}

fn scalarProxyQuant(spec: v7.V7CodeSpec, val: f64, w4nl_lut: [16]i8) i8 {
    return switch (spec.fam) {
        v6.FAM_PLAIN8 => @intFromFloat(std.math.clamp(roundEvenF64(val), -127.0, 127.0)),
        v7.FAM_V7_W4NL_PERM => best_lut: {
            var best_q: i8 = w4nl_lut[0];
            var best_e: f64 = std.math.inf(f64);
            for (w4nl_lut) |lv| {
                const d = @as(f64, @floatFromInt(lv)) - val;
                if (d * d < best_e) {
                    best_e = d * d;
                    best_q = lv;
                }
            }
            break :best_lut best_q;
        },
        v7.FAM_V7_MXFP_E2M1 => best_mx: {
            var best_q: i8 = 0;
            var best_e: f64 = std.math.inf(f64);
            for (v7.OCP_E2M1_X2_LUT) |lv| {
                const d = @as(f64, @floatFromInt(lv)) - val;
                if (d * d < best_e) {
                    best_e = d * d;
                    best_q = lv;
                }
            }
            break :best_mx best_q;
        },
        v6.FAM_U24_TRI => blk: {
            const sym: f64 = if (spec.f_bits > 0) @floatFromInt((@as(u32, 1) << @intCast(spec.f_bits)) - 1) else 0.0;
            const max_q: f64 = @min(127.0, 15.0 + @as(f64, @floatFromInt(spec.delta)) * sym);
            break :blk @intFromFloat(std.math.clamp(roundEvenF64(val), -max_q, max_q));
        },
        v6.FAM_U24_P3SUM => blk: {
            const sym: f64 = if (spec.f_bits > 0) @floatFromInt((@as(u32, 1) << @intCast(spec.f_bits)) - 1) else 0.0;
            const max_q: f64 = @min(127.0, 59.0 + @as(f64, @floatFromInt(spec.delta)) * sym);
            break :blk @intFromFloat(std.math.clamp(roundEvenF64(val), -max_q, max_q));
        },
        else => 0,
    };
}

fn refineRowScalesGrid(
    spec: v7.V7CodeSpec,
    work: []const f64,
    rows: u32,
    cols: u32,
    blk_k: u32,
    exp_u4: []const u8,
    diag_w: []const f64,
    w4nl_lut: [16]i8,
    row_scale: []f32,
) void {
    var has_pos_w = false;
    for (diag_w) |dw| {
        if (dw > 0.0) {
            has_pos_w = true;
            break;
        }
    }
    if (!has_pos_w) return;
    const grid = [_]f64{ 0.70, 0.85, 1.00, 1.15, 1.30 };
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;
    for (0..rows) |r| {
        const base: f64 = row_scale[r];
        if (!(base > 0.0)) continue;
        const row = work[r * cols ..][0..cols];
        const row_exp: ?[]const u8 = if (blk_k > 0) exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
        var best_s = base;
        var best_err = std.math.inf(f64);
        for (grid) |mul| {
            const cand_s = base * mul;
            var err: f64 = 0.0;
            for (0..cols) |c| {
                const eff = if (row_exp) |eb|
                    v7.MicroExpU4.effectiveScale(cand_s, v7.MicroExpU4.unpack(eb, c / blk_k))
                else
                    cand_s;
                const q = scalarProxyQuant(spec, row[c] / eff, w4nl_lut);
                const d = row[c] - @as(f64, @floatFromInt(q)) * eff;
                err += diag_w[c] * d * d;
            }
            if (err < best_err) {
                best_err = err;
                best_s = cand_s;
            }
        }
        row_scale[r] = @floatCast(best_s);
    }
}

fn encodePlain8TileF32(
    target: *const [v7.TILE_ELEMS_V7]f32,
    q_out: *[v7.TILE_ELEMS_V7]i8,
    words_out: []u32,
) void {
    for (0..v7.TILE_ELEMS_V7) |i| {
        q_out[i] = @intFromFloat(std.math.clamp(roundEvenF64(target[i]), -127.0, 127.0));
    }
    for (0..64) |t| {
        var w: u32 = 0;
        for (0..4) |v| w |= @as(u32, @as(u8, @bitCast(q_out[t * 4 + v]))) << @intCast(8 * v);
        words_out[t] = w;
    }
}

/// Runs one right-to-left 16-column Block-LDLQ (or independent) encoding pass.
/// Parallelizes across independent 16-row strips (`rt`) for bit-exact multi-core scaling.
fn runEncodePass(
    allocator: std.mem.Allocator,
    spec: v7.V7CodeSpec,
    work_orig: []const f64,
    rows: u32,
    cols: u32,
    rot_in: u16,
    blk_k: u32,
    exp_u4: []const u8,
    row_scale: []const f32,
    diag_w: []const f64,
    row_weight: []const f64,
    row_prescale: []const f64,
    dead_rows: []const bool,
    ldl_opt: ?*const hess.LdlFactor,
    h_in_ldls: ?[]const hess.LdlFactor,
    h_out_ldls: ?[]const hess.LdlFactor,
    prev_err_mat: ?[]const f64,
    beam_width: u16,
    w4nl_lut: [16]i8,
    trellis_batch_fn: ?TrellisBatchEncoderFn,
    trellis_batch_ctx: ?*anyopaque,
    allow_inner_threads: bool,
    codes_out: []u32,
    q_mat_out: []i8,
    w_eff_out: ?[]f64,
    err_out: ?[]f64,
) !f64 {
    const n_rt: usize = rows / v7.TILE_H_V7;
    const n_kt: usize = cols / v7.TILE_W_V7;
    const n_words: usize = spec.n_words;
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;
    const is_trellis = (spec.fam == v6.FAM_U24_TRI or
        spec.fam == v6.FAM_U24_P3SUM or
        spec.fam == v7.FAM_V7_MXFP_E2M1);

    // Accelerated per-kt batched path (`n_rt` independent row-tiles sit contiguously
    // in `input_major` layout, so one GPU dispatch encodes an entire column-block).
    if (trellis_batch_fn) |batch_fn| {
        if (beam_width == 128 and (spec.fam == v6.FAM_U24_TRI or spec.fam == v6.FAM_U24_P3SUM or spec.fam == v7.FAM_V7_MXFP_E2M1)) {
            const total_elems = @as(usize, rows) * cols;
            const w_eff_all = try allocator.alloc(f64, total_elems);
            defer allocator.free(w_eff_all);
            const err_all = try allocator.alloc(f64, total_elems);
            defer allocator.free(err_all);
            const all_targets = try allocator.alloc(f32, n_rt * v7.TILE_ELEMS_V7);
            defer allocator.free(all_targets);
            const all_weights = try allocator.alloc(f32, n_rt * v7.TILE_ELEMS_V7);
            defer allocator.free(all_weights);
            const all_q = try allocator.alloc(i8, n_rt * v7.TILE_ELEMS_V7);
            defer allocator.free(all_q);

            @memcpy(w_eff_all, work_orig);
            @memset(err_all, 0.0);

            if (h_out_ldls) |out_ldls| {
                if (prev_err_mat) |pe| {
                    for (0..n_rt) |rt| {
                        const r_base = rt * v7.TILE_H_V7;
                        const lo = &out_ldls[rt];
                        for (0..v7.TILE_H_V7) |tr| {
                            const r = r_base + tr;
                            if (dead_rows[r]) continue;
                            const we_row = w_eff_all[r * cols ..][0..cols];
                            for (tr + 1..v7.TILE_H_V7) |ti| {
                                const ri = r_base + ti;
                                if (dead_rows[ri]) continue;
                                const gain = lo.l[ti * lo.k + tr];
                                if (gain == 0.0) continue;
                                const pe_row = pe[ri * cols ..][0..cols];
                                for (0..cols) |col| we_row[col] += pe_row[col] * gain;
                            }
                        }
                    }
                }
            }

            if (ldl_opt == null and h_in_ldls != null) {
                // Fast block-diagonal GPU path: all `n_in_blk` FWHT blocks are mutually
                // independent, so dispatch `local_kt = (rot_in/16)-1 .. 0` (just 8 GPU
                // launches for `rot_in=128`), packing all `n_in_blk * n_rt` tiles per launch.
                const in_ldls = h_in_ldls.?;
                const n_in_blk: usize = cols / rot_in;
                const local_nkt: usize = rot_in / v7.TILE_W_V7;
                const batch_tiles: usize = n_in_blk * n_rt;
                const b_targets = try allocator.alloc(f32, batch_tiles * v7.TILE_ELEMS_V7);
                defer allocator.free(b_targets);
                const b_weights = try allocator.alloc(f32, batch_tiles * v7.TILE_ELEMS_V7);
                defer allocator.free(b_weights);
                const b_q = try allocator.alloc(i8, batch_tiles * v7.TILE_ELEMS_V7);
                defer allocator.free(b_q);
                const b_words = try allocator.alloc(u32, batch_tiles * n_words);
                defer allocator.free(b_words);

                var lkt: usize = local_nkt;
                while (lkt > 0) {
                    lkt -= 1;
                    const PackCtx = struct {
                        work_orig: []const f64,
                        w_eff_all: []f64,
                        err_all: []const f64,
                        cols: usize,
                        rot_in: usize,
                        n_rt: usize,
                        blk_k: u32,
                        n_blk: usize,
                        exp_u4: []const u8,
                        row_scale: []const f32,
                        diag_w: []const f64,
                        row_weight: []const f64,
                        dead_rows: []const bool,
                        in_ldls: []const hess.LdlFactor,
                        h_out_ldls: ?[]const hess.LdlFactor,
                        lkt: usize,
                        b_targets: []f32,
                        b_weights: []f32,

                        fn run(pc: @This(), cursor: *std.atomic.Value(usize), total: usize) void {
                            while (true) {
                                const bi = cursor.fetchAdd(1, .monotonic);
                                if (bi >= total) break;
                                const b_start = bi * pc.rot_in;
                                const b_end = b_start + pc.rot_in;
                                const c0 = b_start + pc.lkt * v7.TILE_W_V7;
                                const c1 = c0 + v7.TILE_W_V7;
                                const ldl_b = &pc.in_ldls[bi];
                                for (0..pc.n_rt) |rt| {
                                    const r_base = rt * v7.TILE_H_V7;
                                    if (c1 < b_end) {
                                        for (0..v7.TILE_H_V7) |tr| {
                                            const r = r_base + tr;
                                            if (pc.dead_rows[r]) continue;
                                            const we_row = pc.w_eff_all[r * pc.cols ..][0..pc.cols];
                                            const er_row = pc.err_all[r * pc.cols ..][0..pc.cols];
                                            for (c0..c1) |col| {
                                                var corr: f64 = 0.0;
                                                const lc = col - b_start;
                                                for (c1..b_end) |j| corr += er_row[j] * ldl_b.l[(j - b_start) * ldl_b.k + lc];
                                                we_row[col] += corr;
                                            }
                                        }
                                    }
                                    const t_base = (bi * pc.n_rt + rt) * v7.TILE_ELEMS_V7;
                                    var max_tw: f64 = 0.0;
                                    for (0..v7.TILE_H_V7) |tr| {
                                        const r = r_base + tr;
                                        const rs: f64 = if (pc.dead_rows[r]) 0.0 else pc.row_scale[r];
                                        const rw_raw: f64 = if (pc.dead_rows[r]) 0.0 else if (pc.h_out_ldls) |ol| ol[rt].d[tr] else pc.row_weight[r];
                                        const row_exp: ?[]const u8 = if (pc.blk_k > 0) pc.exp_u4[r * (pc.n_blk / 2) ..][0 .. pc.n_blk / 2] else null;
                                        for (0..v7.TILE_W_V7) |tc| {
                                            const col = c0 + tc;
                                            const eff: f64 = if (row_exp) |eb|
                                                v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / pc.blk_k))
                                            else
                                                rs;
                                            const idx = t_base + tr * v7.TILE_W_V7 + tc;
                                            pc.b_targets[idx] = if (eff > 0.0) @floatCast(pc.w_eff_all[r * pc.cols + col] / eff) else 0.0;
                                            const tw = if (rw_raw > 0.0) rw_raw * pc.diag_w[col] * eff * eff else 0.0;
                                            max_tw = @max(max_tw, tw);
                                        }
                                    }
                                    const inv_max_tw: f64 = if (max_tw > 0.0) 1.0 / max_tw else 0.0;
                                    for (0..v7.TILE_H_V7) |tr| {
                                        const r = r_base + tr;
                                        const rs: f64 = if (pc.dead_rows[r]) 0.0 else pc.row_scale[r];
                                        const rw_raw: f64 = if (pc.dead_rows[r]) 0.0 else if (pc.h_out_ldls) |ol| ol[rt].d[tr] else pc.row_weight[r];
                                        const row_exp: ?[]const u8 = if (pc.blk_k > 0) pc.exp_u4[r * (pc.n_blk / 2) ..][0 .. pc.n_blk / 2] else null;
                                        for (0..v7.TILE_W_V7) |tc| {
                                            const col = c0 + tc;
                                            const eff: f64 = if (row_exp) |eb|
                                                v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / pc.blk_k))
                                            else
                                                rs;
                                            const idx = t_base + tr * v7.TILE_W_V7 + tc;
                                            const tw = if (rw_raw > 0.0) rw_raw * pc.diag_w[col] * eff * eff else 0.0;
                                            pc.b_weights[idx] = @floatCast(tw * inv_max_tw);
                                        }
                                    }
                                }
                            }
                        }
                    };
                    const pctx = PackCtx{
                        .work_orig = work_orig,
                        .w_eff_all = w_eff_all,
                        .err_all = err_all,
                        .cols = cols,
                        .rot_in = rot_in,
                        .n_rt = n_rt,
                        .blk_k = blk_k,
                        .n_blk = n_blk,
                        .exp_u4 = exp_u4,
                        .row_scale = row_scale,
                        .diag_w = diag_w,
                        .row_weight = row_weight,
                        .dead_rows = dead_rows,
                        .in_ldls = in_ldls,
                        .h_out_ldls = h_out_ldls,
                        .lkt = lkt,
                        .b_targets = b_targets,
                        .b_weights = b_weights,
                    };
                    var cur_p = std.atomic.Value(usize).init(0);
                    const npw: usize = if (!allow_inner_threads or n_in_blk < 2) 1 else @min(n_in_blk, @min(@as(usize, 16), std.Thread.getCpuCount() catch 1));
                    if (npw <= 1) {
                        PackCtx.run(pctx, &cur_p, n_in_blk);
                    } else {
                        var ths: [15]std.Thread = undefined;
                        var sp: usize = 0;
                        while (sp < npw - 1) : (sp += 1) {
                            ths[sp] = std.Thread.spawn(.{}, PackCtx.run, .{ pctx, &cur_p, n_in_blk }) catch break;
                        }
                        PackCtx.run(pctx, &cur_p, n_in_blk);
                        for (0..sp) |i| ths[i].join();
                    }

                    try batch_fn(trellis_batch_ctx, spec.code_id, b_targets, b_weights, @intCast(batch_tiles), b_q, b_words);

                    for (0..n_in_blk) |bi| {
                        const kt = bi * local_nkt + lkt;
                        const c0 = kt * v7.TILE_W_V7;
                        const dst_kt = codes_out[kt * n_rt * n_words ..][0 .. n_rt * n_words];
                        const src_bi = b_words[bi * n_rt * n_words ..][0 .. n_rt * n_words];
                        @memcpy(dst_kt, src_bi);
                        for (0..n_rt) |rt| {
                            const r_base = rt * v7.TILE_H_V7;
                            const t_base = (bi * n_rt + rt) * v7.TILE_ELEMS_V7;
                            for (0..v7.TILE_H_V7) |tr| {
                                const r = r_base + tr;
                                const rs: f64 = if (dead_rows[r]) 0.0 else row_scale[r];
                                const row_exp: ?[]const u8 = if (blk_k > 0) exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
                                for (0..v7.TILE_W_V7) |tc| {
                                    const col = c0 + tc;
                                    const eff: f64 = if (row_exp) |eb|
                                        v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / blk_k))
                                    else
                                        rs;
                                    const q: i8 = if (dead_rows[r]) 0 else b_q[t_base + tr * v7.TILE_W_V7 + tc];
                                    q_mat_out[r * cols + col] = q;
                                    err_all[r * cols + col] = work_orig[r * cols + col] - @as(f64, @floatFromInt(q)) * eff;
                                }
                            }
                        }
                    }
                }
            } else {
                var kt: usize = n_kt;
                while (kt > 0) {
                    kt -= 1;
                    const c0 = kt * v7.TILE_W_V7;
                    const c1 = c0 + v7.TILE_W_V7;
                    const blk_idx = c0 / rot_in;
                    const b_start = blk_idx * rot_in;
                    const b_end = b_start + rot_in;

                    for (0..n_rt) |rt| {
                        const r_base = rt * v7.TILE_H_V7;
                        if (ldl_opt) |ldl| {
                            if (c1 < cols) {
                                for (0..v7.TILE_H_V7) |tr| {
                                    const r = r_base + tr;
                                    if (dead_rows[r]) continue;
                                    const we_row = w_eff_all[r * cols ..][0..cols];
                                    const er_row = err_all[r * cols ..][0..cols];
                                    for (c0..c1) |col| {
                                        var corr: f64 = 0.0;
                                        for (c1..cols) |j| corr += er_row[j] * ldl.l[j * ldl.k + col];
                                        we_row[col] += corr;
                                    }
                                }
                            }
                        } else if (h_in_ldls) |in_ldls| {
                            if (c1 < b_end) {
                                const ldl_b = &in_ldls[blk_idx];
                                for (0..v7.TILE_H_V7) |tr| {
                                    const r = r_base + tr;
                                    if (dead_rows[r]) continue;
                                    const we_row = w_eff_all[r * cols ..][0..cols];
                                    const er_row = err_all[r * cols ..][0..cols];
                                    for (c0..c1) |col| {
                                        var corr: f64 = 0.0;
                                        for (c1..b_end) |j| corr += er_row[j] * ldl_b.l[(j - b_start) * ldl_b.k + (col - b_start)];
                                        we_row[col] += corr;
                                    }
                                }
                            }
                        }

                        var max_tw: f64 = 0.0;
                        const t_base = rt * v7.TILE_ELEMS_V7;
                        for (0..v7.TILE_H_V7) |tr| {
                            const r = r_base + tr;
                            const rs: f64 = if (dead_rows[r]) 0.0 else row_scale[r];
                            const rw_raw: f64 = if (dead_rows[r]) 0.0 else if (h_out_ldls) |out_ldls| out_ldls[rt].d[tr] else row_weight[r];
                            const row_exp: ?[]const u8 = if (blk_k > 0) exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
                            for (0..v7.TILE_W_V7) |tc| {
                                const col = c0 + tc;
                                const eff: f64 = if (row_exp) |eb|
                                    v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / blk_k))
                                else
                                    rs;
                                const idx = t_base + tr * v7.TILE_W_V7 + tc;
                                all_targets[idx] = if (eff > 0.0) @floatCast(w_eff_all[r * cols + col] / eff) else 0.0;
                                const tw = if (rw_raw > 0.0) rw_raw * diag_w[col] * eff * eff else 0.0;
                                max_tw = @max(max_tw, tw);
                            }
                        }
                        const inv_max_tw: f64 = if (max_tw > 0.0) 1.0 / max_tw else 0.0;
                        for (0..v7.TILE_H_V7) |tr| {
                            const r = r_base + tr;
                            const rs: f64 = if (dead_rows[r]) 0.0 else row_scale[r];
                            const rw_raw: f64 = if (dead_rows[r]) 0.0 else if (h_out_ldls) |out_ldls| out_ldls[rt].d[tr] else row_weight[r];
                            const row_exp: ?[]const u8 = if (blk_k > 0) exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
                            for (0..v7.TILE_W_V7) |tc| {
                                const col = c0 + tc;
                                const eff: f64 = if (row_exp) |eb|
                                    v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / blk_k))
                                else
                                    rs;
                                const idx = t_base + tr * v7.TILE_W_V7 + tc;
                                const tw = if (rw_raw > 0.0) rw_raw * diag_w[col] * eff * eff else 0.0;
                                all_weights[idx] = @floatCast(tw * inv_max_tw);
                            }
                        }
                    }

                    const kt_words = codes_out[kt * n_rt * n_words ..][0 .. n_rt * n_words];
                    try batch_fn(trellis_batch_ctx, spec.code_id, all_targets, all_weights, @intCast(n_rt), all_q, kt_words);

                    for (0..n_rt) |rt| {
                        const r_base = rt * v7.TILE_H_V7;
                        const t_base = rt * v7.TILE_ELEMS_V7;
                        for (0..v7.TILE_H_V7) |tr| {
                            const r = r_base + tr;
                            const rs: f64 = if (dead_rows[r]) 0.0 else row_scale[r];
                            const row_exp: ?[]const u8 = if (blk_k > 0) exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
                            for (0..v7.TILE_W_V7) |tc| {
                                const col = c0 + tc;
                                const eff: f64 = if (row_exp) |eb|
                                    v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / blk_k))
                                else
                                    rs;
                                const q: i8 = if (dead_rows[r]) 0 else all_q[t_base + tr * v7.TILE_W_V7 + tc];
                                q_mat_out[r * cols + col] = q;
                                err_all[r * cols + col] = work_orig[r * cols + col] - @as(f64, @floatFromInt(q)) * eff;
                            }
                        }
                    }
                }
            }

            var total_err: f64 = 0.0;
            for (0..n_rt) |rt| {
                const r_base = rt * v7.TILE_H_V7;
                for (0..v7.TILE_H_V7) |tr| {
                    const r = r_base + tr;
                    if (dead_rows[r]) continue;
                    const rw: f64 = if (h_out_ldls) |out_ldls| out_ldls[rt].d[tr] else row_weight[r];
                    if (rw == 0.0) continue;
                    const we_row = w_eff_all[r * cols ..][0..cols];
                    const q_row = q_mat_out[r * cols ..][0..cols];
                    const rs: f64 = row_scale[r];
                    const row_exp: ?[]const u8 = if (blk_k > 0) exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
                    for (0..cols) |col| {
                        const eff: f64 = if (row_exp) |eb|
                            v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / blk_k))
                        else
                            rs;
                        const e = we_row[col] - @as(f64, @floatFromInt(q_row[col])) * eff;
                        total_err += rw * diag_w[col] * e * e;
                    }
                }
            }
            if (w_eff_out) |dst| @memcpy(dst, w_eff_all);
            if (err_out) |dst| @memcpy(dst, err_all);
            return total_err;
        }
    }

    const StripErr = try allocator.alloc(f64, n_rt);
    defer allocator.free(StripErr);
    @memset(StripErr, 0.0);

    const Ctx = struct {
        alloc: std.mem.Allocator,
        spec: v7.V7CodeSpec,
        work_orig: []const f64,
        cols: usize,
        rot_in: usize,
        n_rt: usize,
        n_kt: usize,
        n_words: usize,
        n_blk: usize,
        blk_k: u32,
        exp_u4: []const u8,
        row_scale: []const f32,
        diag_w: []const f64,
        row_weight: []const f64,
        row_prescale: []const f64,
        dead_rows: []const bool,
        ldl_opt: ?*const hess.LdlFactor,
        h_in_ldls: ?[]const hess.LdlFactor,
        h_out_ldls: ?[]const hess.LdlFactor,
        prev_err_mat: ?[]const f64,
        beam_width: u16,
        is_trellis: bool,
        w4nl_lut: [16]i8,
        codes_out: []u32,
        q_mat_out: []i8,
        w_eff_out: ?[]f64,
        err_out: ?[]f64,
        strip_err: []f64,

        fn work(c: @This(), cursor: *std.atomic.Value(usize)) anyerror!void {
            const strip_elems = v7.TILE_H_V7 * c.cols;
            const w_eff = try c.alloc.alloc(f64, strip_elems);
            defer c.alloc.free(w_eff);
            const err_strip = try c.alloc.alloc(f64, strip_elems);
            defer c.alloc.free(err_strip);
            var scratch: ?TrellisScratch = if (c.is_trellis)
                try TrellisScratch.init(c.alloc, c.beam_width)
            else
                null;
            defer if (scratch) |*sc| sc.deinit(c.alloc);

            var tile_target: [v7.TILE_ELEMS_V7]f32 = undefined;
            var tile_weights: [v7.TILE_ELEMS_V7]f32 = undefined;
            var tile_q: [v7.TILE_ELEMS_V7]i8 = undefined;

            while (true) {
                const rt = cursor.fetchAdd(1, .monotonic);
                if (rt >= c.n_rt) break;
                const r_base = rt * v7.TILE_H_V7;
                @memcpy(w_eff, c.work_orig[r_base * c.cols ..][0..strip_elems]);
                @memset(err_strip, 0.0);

                // Optional two-sided left-side row-block LDLQ feedback from the prior pass
                // (`W_eff[r, c] += sum_{i>r} L_out[i, r] * E_prev[i, c]`),
                // strictly additive onto `work_orig` in the same unscaled space as `d_out`-weighted scoring.
                if (c.h_out_ldls) |out_ldls| {
                    if (c.prev_err_mat) |pe| {
                        const lo = &out_ldls[rt];
                        for (0..v7.TILE_H_V7) |tr| {
                            const r = r_base + tr;
                            if (c.dead_rows[r]) continue;
                            const we_row = w_eff[tr * c.cols ..][0..c.cols];
                            for (tr + 1..v7.TILE_H_V7) |ti| {
                                const ri = r_base + ti;
                                if (c.dead_rows[ri]) continue;
                                const gain = lo.l[ti * lo.k + tr];
                                if (gain == 0.0) continue;
                                const pe_row = pe[ri * c.cols ..][0..c.cols];
                                for (0..c.cols) |col| we_row[col] += pe_row[col] * gain;
                            }
                        }
                    }
                }

                // Right-to-left 16-column blocks: `kt = n_kt - 1` down to `0`.
                var kt: usize = c.n_kt;
                while (kt > 0) {
                    kt -= 1;
                    const c0 = kt * v7.TILE_W_V7;
                    const c1 = c0 + v7.TILE_W_V7;

                    // Exact Block-LDLQ Schur feedback from already-quantized columns `j >= c1`.
                    if (c.ldl_opt) |ldl| {
                        if (c1 < c.cols) {
                            for (0..v7.TILE_H_V7) |tr| {
                                if (c.dead_rows[r_base + tr]) continue;
                                const we_row = w_eff[tr * c.cols ..][0..c.cols];
                                const er_row = err_strip[tr * c.cols ..][0..c.cols];
                                for (c0..c1) |col| {
                                    var corr: f64 = 0.0;
                                    for (c1..c.cols) |j| corr += er_row[j] * ldl.l[j * ldl.k + col];
                                    we_row[col] += corr;
                                }
                            }
                        }
                    } else if (c.h_in_ldls) |in_ldls| {
                        const blk_idx = c0 / c.rot_in;
                        const b_start = blk_idx * c.rot_in;
                        const b_end = b_start + c.rot_in;
                        if (c1 < b_end) {
                            const ldl_b = &in_ldls[blk_idx];
                            for (0..v7.TILE_H_V7) |tr| {
                                if (c.dead_rows[r_base + tr]) continue;
                                const we_row = w_eff[tr * c.cols ..][0..c.cols];
                                const er_row = err_strip[tr * c.cols ..][0..c.cols];
                                for (c0..c1) |col| {
                                    var corr: f64 = 0.0;
                                    for (c1..b_end) |j| corr += er_row[j] * ldl_b.l[(j - b_start) * ldl_b.k + (col - b_start)];
                                    we_row[col] += corr;
                                }
                            }
                        }
                    }

                    // Normalize full element weights (`rw_raw * diag_w[col] * eff^2`) within
                    // the 16x16 tile so CPU matches GPU `PackCtx.run` `inv_max_tw`.
                    var max_tw: f64 = 0.0;
                    for (0..v7.TILE_H_V7) |tr| {
                        const r = r_base + tr;
                        const rs: f64 = if (c.dead_rows[r]) 0.0 else c.row_scale[r];
                        const rw_raw: f64 = if (c.dead_rows[r]) 0.0 else if (c.h_out_ldls) |out_ldls| out_ldls[rt].d[tr] else c.row_weight[r];
                        const row_exp: ?[]const u8 = if (c.blk_k > 0) c.exp_u4[r * (c.n_blk / 2) ..][0 .. c.n_blk / 2] else null;
                        for (0..v7.TILE_W_V7) |tc| {
                            const col = c0 + tc;
                            const eff: f64 = if (row_exp) |eb|
                                v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / c.blk_k))
                            else
                                rs;
                            const tw = if (rw_raw > 0.0) rw_raw * c.diag_w[col] * eff * eff else 0.0;
                            max_tw = @max(max_tw, tw);
                        }
                    }
                    const inv_max_tw: f64 = if (max_tw > 0.0) 1.0 / max_tw else 0.0;

                    for (0..v7.TILE_H_V7) |tr| {
                        const r = r_base + tr;
                        const rs: f64 = if (c.dead_rows[r]) 0.0 else c.row_scale[r];
                        const rw_raw: f64 = if (c.dead_rows[r]) 0.0 else if (c.h_out_ldls) |out_ldls| out_ldls[rt].d[tr] else c.row_weight[r];
                        const row_exp: ?[]const u8 = if (c.blk_k > 0) c.exp_u4[r * (c.n_blk / 2) ..][0 .. c.n_blk / 2] else null;
                        for (0..v7.TILE_W_V7) |tc| {
                            const col = c0 + tc;
                            const eff: f64 = if (row_exp) |eb|
                                v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / c.blk_k))
                            else
                                rs;
                            const idx = tr * v7.TILE_W_V7 + tc;
                            tile_target[idx] = if (eff > 0.0) @floatCast(w_eff[tr * c.cols + col] / eff) else 0.0;
                            const tw = if (rw_raw > 0.0) rw_raw * c.diag_w[col] * eff * eff else 0.0;
                            tile_weights[idx] = @floatCast(tw * inv_max_tw);
                        }
                    }

                    const tid = v7.inputMajorTileIndex(rt, kt, c.n_rt, c.n_kt);
                    const dst_words = c.codes_out[tid * c.n_words ..][0..c.n_words];
                    switch (c.spec.fam) {
                        v7.FAM_V7_W4NL_PERM => try v7.encodeW4nlPermTileF32(&tile_target, c.w4nl_lut, &tile_q, dst_words),
                        v6.FAM_PLAIN8 => encodePlain8TileF32(&tile_target, &tile_q, dst_words),
                        else => try encodeWeightedTrellisTileWithScratch(&scratch.?, c.spec, &tile_target, &tile_weights, &tile_q, dst_words),
                    }

                    for (0..v7.TILE_H_V7) |tr| {
                        const r = r_base + tr;
                        const rs: f64 = if (c.dead_rows[r]) 0.0 else c.row_scale[r];
                        const row_exp: ?[]const u8 = if (c.blk_k > 0) c.exp_u4[r * (c.n_blk / 2) ..][0 .. c.n_blk / 2] else null;
                        for (0..v7.TILE_W_V7) |tc| {
                            const col = c0 + tc;
                            const eff: f64 = if (row_exp) |eb|
                                v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / c.blk_k))
                            else
                                rs;
                            const q: i8 = if (c.dead_rows[r]) 0 else tile_q[tr * v7.TILE_W_V7 + tc];
                            c.q_mat_out[r * c.cols + col] = q;
                            // Store TRUE quantization error `w_orig - w_q` so `sum_{j>=c1} err[j] * L[j, c]`
                            // equals the exact `(E * L)[:, c]` LDLQ compensation without compounding.
                            err_strip[tr * c.cols + col] = c.work_orig[r * c.cols + col] - @as(f64, @floatFromInt(q)) * eff;
                        }
                    }
                }

                var err_acc: f64 = 0.0;
                for (0..v7.TILE_H_V7) |tr| {
                    const r = r_base + tr;
                    if (c.dead_rows[r]) continue;
                    const rw: f64 = if (c.h_out_ldls) |out_ldls| out_ldls[rt].d[tr] else c.row_weight[r];
                    if (rw == 0.0) continue;
                    const we_row = w_eff[tr * c.cols ..][0..c.cols];
                    const q_row = c.q_mat_out[r * c.cols ..][0..c.cols];
                    const rs: f64 = c.row_scale[r];
                    const row_exp: ?[]const u8 = if (c.blk_k > 0) c.exp_u4[r * (c.n_blk / 2) ..][0 .. c.n_blk / 2] else null;
                    for (0..c.cols) |col| {
                        const eff: f64 = if (row_exp) |eb|
                            v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, col / c.blk_k))
                        else
                            rs;
                        const e = we_row[col] - @as(f64, @floatFromInt(q_row[col])) * eff;
                        err_acc += rw * c.diag_w[col] * e * e;
                    }
                }
                if (c.w_eff_out) |dst| {
                    @memcpy(dst[r_base * c.cols ..][0..strip_elems], w_eff);
                }
                if (c.err_out) |dst| {
                    @memcpy(dst[r_base * c.cols ..][0..strip_elems], err_strip);
                }
                c.strip_err[rt] = err_acc;
            }
        }
    };

    const ctx = Ctx{
        .alloc = allocator,
        .spec = spec,
        .work_orig = work_orig,
        .cols = cols,
        .rot_in = rot_in,
        .n_rt = n_rt,
        .n_kt = n_kt,
        .n_words = n_words,
        .n_blk = n_blk,
        .blk_k = blk_k,
        .exp_u4 = exp_u4,
        .row_scale = row_scale,
        .diag_w = diag_w,
        .row_weight = row_weight,
        .row_prescale = row_prescale,
        .dead_rows = dead_rows,
        .ldl_opt = ldl_opt,
        .h_in_ldls = h_in_ldls,
        .h_out_ldls = h_out_ldls,
        .prev_err_mat = prev_err_mat,
        .beam_width = beam_width,
        .is_trellis = is_trellis,
        .w4nl_lut = w4nl_lut,
        .codes_out = codes_out,
        .q_mat_out = q_mat_out,
        .w_eff_out = w_eff_out,
        .err_out = err_out,
        .strip_err = StripErr,
    };

    var cursor = std.atomic.Value(usize).init(0);
    const n_workers: usize = if (!allow_inner_threads or n_rt < 2) 1 else @min(n_rt, @min(@as(usize, 32), std.Thread.getCpuCount() catch 1));
    if (n_workers <= 1) {
        try Ctx.work(ctx, &cursor);
    } else {
        const ThreadEntry = struct {
            fn run(c: Ctx, cur: *std.atomic.Value(usize), thread_err_out: *?anyerror) void {
                Ctx.work(c, cur) catch |err| {
                    thread_err_out.* = err;
                };
            }
        };
        var threads: [31]std.Thread = undefined;
        var errs: [31]?anyerror = @splat(null);
        var spawned: usize = 0;
        while (spawned < n_workers - 1) : (spawned += 1) {
            threads[spawned] = std.Thread.spawn(.{}, ThreadEntry.run, .{ ctx, &cursor, &errs[spawned] }) catch break;
        }
        const main_res = Ctx.work(ctx, &cursor);
        for (0..spawned) |i| threads[i].join();
        try main_res;
        for (0..spawned) |i| {
            if (errs[i]) |e| return e;
        }
    }

    var total: f64 = 0.0;
    for (StripErr) |se| total += se;
    return total;
}

/// Fits a per-tensor symmetric 16-entry `v7_w4nl_perm` signed `int8` LUT
/// (`pos[0..8]` in `0..127`, `neg[k] = -pos[k]`) via exact Hessian-weighted 1D
/// Lloyd-Max over a 256-bin half-integer magnitude histogram (0 extra bytes in
/// `HI2BLOB7`, zero sampling noise).
pub fn fitW4nlLutWeighted(
    target_weights: []const f64,
    row_scale: []const f32,
    blk_k: u32,
    exp_u4: []const u8,
    diag_w: []const f64,
    row_weight: []const f64,
    dead_rows: []const bool,
    rows: u32,
    cols: u32,
    init_lut: [16]i8,
) [16]i8 {
    const N_BINS: usize = 256; // 0.5-unit bins covering |w / eff| in [0, 127.5]
    var w_sum: [N_BINS]f64 = @splat(0.0);
    var wy_sum: [N_BINS]f64 = @splat(0.0);
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;
    var total_w: f64 = 0.0;

    for (0..rows) |r| {
        if (dead_rows[r]) continue;
        const rs: f64 = row_scale[r];
        const rw: f64 = row_weight[r];
        if (!(rs > 0.0) or !(rw > 0.0)) continue;
        const w_row = target_weights[r * cols ..][0..cols];
        const row_exp: ?[]const u8 = if (blk_k > 0) exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
        for (0..cols) |c| {
            const dw = diag_w[c];
            if (!(dw > 0.0)) continue;
            const eff: f64 = if (row_exp) |eb|
                v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, c / blk_k))
            else
                rs;
            if (!(eff > 0.0)) continue;
            const y = @abs(w_row[c] / eff);
            if (!std.math.isFinite(y)) continue;
            const bin_f = std.math.clamp(@round(y * 2.0), 0.0, @as(f64, N_BINS - 1));
            const bi: usize = @intFromFloat(bin_f);
            const wt = rw * dw * eff * eff;
            w_sum[bi] += wt;
            wy_sum[bi] += wt * y;
            total_w += wt;
        }
    }
    if (!(total_w > 0.0)) return init_lut;

    var centroids: [8]f64 = undefined;
    for (0..8) |k| centroids[k] = @floatFromInt(@abs(@as(i32, init_lut[k])));
    // Ensure strictly ascending initialization so empty buckets split cleanly.
    std.mem.sort(f64, &centroids, {}, std.sort.asc(f64));
    for (1..8) |k| {
        if (centroids[k] <= centroids[k - 1]) centroids[k] = @min(127.0, centroids[k - 1] + 1.0);
    }

    for (0..16) |_| {
        var cw: [8]f64 = @splat(0.0);
        var cwy: [8]f64 = @splat(0.0);
        var ci: usize = 0;
        for (0..N_BINS) |bi| {
            const wb = w_sum[bi];
            if (wb == 0.0) continue;
            const yb = wy_sum[bi] / wb;
            while (ci < 7 and yb > 0.5 * (centroids[ci] + centroids[ci + 1])) ci += 1;
            cw[ci] += wb;
            cwy[ci] += wy_sum[bi];
        }
        var max_shift: f64 = 0.0;
        for (0..8) |k| {
            if (cw[k] > 0.0) {
                const next = std.math.clamp(cwy[k] / cw[k], 0.0, 127.0);
                max_shift = @max(max_shift, @abs(next - centroids[k]));
                centroids[k] = next;
            }
        }
        std.mem.sort(f64, &centroids, {}, std.sort.asc(f64));
        if (max_shift < 1e-3) break;
    }

    var lut: [16]i8 = undefined;
    for (0..8) |k| {
        const qi: i8 = @intFromFloat(std.math.clamp(roundEvenF64(centroids[k]), 0.0, 127.0));
        lut[k] = qi;
        lut[8 + k] = -qi;
    }
    return lut;
}

/// Closed-form Hessian-optimal per-row scale update for fixed integer codes.
/// Caller supplies `target_weights` = LDLQ feedback-adjusted `w_eff` when
/// `use_ldlq` is enabled (or `work_orig` otherwise) so the scale fit optimizes
/// the exact same weighted objective as the encoding pass.
fn updateClosedFormRowScales(
    target_weights: []const f64,
    q_mat: []const i8,
    rows: u32,
    cols: u32,
    blk_k: u32,
    exp_u4: []const u8,
    diag_w: []const f64,
    dead_rows: []const bool,
    row_scale: []f32,
) void {
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;
    for (0..rows) |r| {
        if (dead_rows[r]) {
            row_scale[r] = 0.0;
            continue;
        }
        const w_row = target_weights[r * cols ..][0..cols];
        const q_row = q_mat[r * cols ..][0..cols];
        const row_exp: ?[]const u8 = if (blk_k > 0) exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (0..cols) |c| {
            const m: f64 = if (row_exp) |eb|
                v7.MicroExpU4.effectiveScale(1.0, v7.MicroExpU4.unpack(eb, c / blk_k))
            else
                1.0;
            const qm = @as(f64, @floatFromInt(q_row[c])) * m;
            const dw = diag_w[c];
            num += dw * w_row[c] * qm;
            den += dw * qm * qm;
        }
        if (num > 0.0 and den > 0.0 and std.math.isFinite(num / den)) {
            row_scale[r] = @floatCast(num / den);
        }
    }
}

/// Quantizes `[rows, cols]` into HI2 v7 `input_major` format using the full
/// TrellisMX Mk2 / QTIP stack.
pub fn quantizeMatrixV7(
    allocator: std.mem.Allocator,
    opts: QuantizeOptionsV7,
    rows: u32,
    cols: u32,
    data: []const f32,
) !MatrixEncodedV7 {
    const spec = try v7.codeSpecV7(opts.cid);
    if (rows == 0 or cols == 0 or (rows % v7.TILE_H_V7) != 0) return error.InvalidHi2V7Shape;
    if (data.len != @as(usize, rows) * cols) return error.LengthMismatch;
    try v7.validateRotIn(opts.rot_in);
    if ((cols % opts.rot_in) != 0) return error.InvalidHi2V7Shape;
    if (opts.rot_out != 1 and opts.rot_out != 128) return error.InvalidHi2V7Shape;
    if (opts.rot_out == 128) {
        if ((rows % 128) != 0) return error.InvalidHi2V7Shape;
        if (opts.k_out != 0) return error.InvalidOutlierStripShape;
        if (opts.h_out_block != null) return error.InvalidFisherShape;
    }
    if (opts.hessian_asym_g != null and opts.hessian == null) return error.InvalidHessianShape;
    try v7.validateKOut(opts.k_out, cols);
    try v7.validateBlkK(opts.blk_k, cols, opts.rot_in);
    if (opts.beam_width < MIN_BEAM_WIDTH or opts.beam_width > MAX_BEAM_WIDTH) return error.InvalidBeamWidth;
    if (opts.cid == v7.V7_DRAFT_U2_CODE_ID and opts.blk_k != 0) return error.InvalidMicroExpBlockSize;
    const lut = opts.w4nl_lut orelse v7.DEFAULT_W4NL_LUT;
    try v7.validateW4nlLut(lut);

    // Tier 0: SmoothQuant / AWQ activation-outlier pre-scaling (folded into norm).
    const smooth_scales = if (opts.act_amax) |aa|
        try computeSmoothScales(allocator, data, rows, cols, aa, opts.smooth_alpha)
    else
        try allocator.alloc(f64, 0);
    errdefer allocator.free(smooth_scales);

    const w_smoothed = try allocator.alloc(f32, data.len);
    defer allocator.free(w_smoothed);
    if (smooth_scales.len > 0) {
        for (0..rows) |r| {
            for (0..cols) |c| {
                w_smoothed[r * cols + c] = @floatCast(@as(f64, data[r * cols + c]) * smooth_scales[c]);
            }
        }
    } else {
        @memcpy(w_smoothed, data);
    }

    // Prepare Hessian (dense, block-rot_in, or diagonal-block) in smoothed unrotated domain (if provided).
    const h_mode_count: u8 = @as(u8, @intFromBool(opts.hessian != null)) +
        @as(u8, @intFromBool(opts.h_in_diag != null)) +
        @as(u8, @intFromBool(opts.h_in_blocks != null)) +
        @as(u8, @intFromBool(opts.pre_h_in != null));
    if (h_mode_count > 1) return error.InvalidHessianShape;
    if (opts.pre_h_in) |pre| {
        if (opts.act_amax != null) return error.InvalidHessianShape;
        if (opts.dead_neuron_rms_thresh > 0.0 and !pre.dead_cols_enabled) return error.InvalidHessianShape;
        if (pre.cols != cols or pre.rot_in != opts.rot_in) return error.InvalidHessianShape;
    }
    var h_smooth: ?[]f64 = null;
    defer if (h_smooth) |hs| allocator.free(hs);
    var h_blocks_smooth: ?[]f64 = null;
    defer if (h_blocks_smooth) |hbs| allocator.free(hbs);
    var diag_unrot: ?[]f64 = null;
    defer if (diag_unrot) |du| allocator.free(du);
    var dead_cols: ?[]bool = null;
    defer if (dead_cols) |dc| allocator.free(dc);
    var n_dead_cols: usize = 0;
    if (opts.hessian) |h_in| {
        const ku: usize = cols;
        if (h_in.len != ku * ku) return error.InvalidHessianShape;
        const hs = try allocator.alloc(f64, ku * ku);
        h_smooth = hs;
        const du = try allocator.alloc(f64, ku);
        diag_unrot = du;
        for (0..ku) |i| {
            const si = if (smooth_scales.len > 0) smooth_scales[i] else 1.0;
            for (0..ku) |j| {
                const sj = if (smooth_scales.len > 0) smooth_scales[j] else 1.0;
                hs[i * ku + j] = h_in[i * ku + j] / (si * sj);
            }
            du[i] = @max(0.0, hs[i * ku + i]);
        }
        // Dead-neuron nullspace harvesting: collapse inactive input dimensions before FWHT + LDLQ.
        if (opts.dead_neuron_rms_thresh > 0.0) {
            if (opts.act_rms) |arms| {
                if (arms.len != ku) return error.LengthMismatch;
                const dc = try allocator.alloc(bool, ku);
                dead_cols = dc;
                n_dead_cols = hess.detectDeadNeurons(arms, opts.dead_neuron_rms_thresh, dc);
                _ = hess.harvestDeadNeuronNullspace(hs, ku, dc);
                for (dc, 0..) |is_dead, i| {
                    if (is_dead) du[i] = 0.0;
                }
            }
        }
    } else if (opts.h_in_blocks) |hb| {
        const ku: usize = cols;
        const blk_k: usize = opts.rot_in;
        const n_in_blk: usize = ku / blk_k;
        if (hb.len != n_in_blk * blk_k * blk_k) return error.InvalidHessianShape;
        const hbs = try allocator.alloc(f64, hb.len);
        h_blocks_smooth = hbs;
        const du = try allocator.alloc(f64, ku);
        diag_unrot = du;
        for (0..n_in_blk) |bi| {
            const b0 = bi * blk_k;
            const src_b = hb[bi * blk_k * blk_k ..][0 .. blk_k * blk_k];
            const dst_b = hbs[bi * blk_k * blk_k ..][0 .. blk_k * blk_k];
            for (0..blk_k) |i| {
                const si = if (smooth_scales.len > 0) smooth_scales[b0 + i] else 1.0;
                for (0..blk_k) |j| {
                    const sj = if (smooth_scales.len > 0) smooth_scales[b0 + j] else 1.0;
                    const v = src_b[i * blk_k + j] / (si * sj);
                    if (!std.math.isFinite(v)) return error.InvalidHessianShape;
                    dst_b[i * blk_k + j] = v;
                }
                du[b0 + i] = @max(0.0, dst_b[i * blk_k + i]);
            }
        }
        if (opts.dead_neuron_rms_thresh > 0.0) {
            if (opts.act_rms) |arms| {
                if (arms.len != ku) return error.LengthMismatch;
                const dc = try allocator.alloc(bool, ku);
                dead_cols = dc;
                n_dead_cols = hess.detectDeadNeurons(arms, opts.dead_neuron_rms_thresh, dc);
                for (0..n_in_blk) |bi| {
                    const b0 = bi * blk_k;
                    const dst_b = hbs[bi * blk_k * blk_k ..][0 .. blk_k * blk_k];
                    _ = hess.harvestDeadNeuronNullspace(dst_b, blk_k, dc[b0..][0..blk_k]);
                }
                for (dc, 0..) |is_dead, i| {
                    if (is_dead) du[i] = 0.0;
                }
            }
        }
    } else if (opts.h_in_diag) |hd| {
        const ku: usize = cols;
        if (hd.len != ku) return error.InvalidHessianShape;
        const du = try allocator.alloc(f64, ku);
        diag_unrot = du;
        for (0..ku) |i| {
            if (!std.math.isFinite(hd[i]) or hd[i] < 0.0) return error.InvalidHessianShape;
            const si = if (smooth_scales.len > 0) smooth_scales[i] else 1.0;
            du[i] = hd[i] / (si * si);
        }
        if (opts.dead_neuron_rms_thresh > 0.0) {
            if (opts.act_rms) |arms| {
                if (arms.len != ku) return error.LengthMismatch;
                const dc = try allocator.alloc(bool, ku);
                dead_cols = dc;
                n_dead_cols = hess.detectDeadNeurons(arms, opts.dead_neuron_rms_thresh, dc);
                for (dc, 0..) |is_dead, i| {
                    if (is_dead) du[i] = 0.0;
                }
            }
        }
    }

    // Two-sided Kronecker-Fisher output weights, safe `w^0.5` pre-scales, and dead-row mask.
    const row_weight = try allocator.alloc(f64, rows);
    defer allocator.free(row_weight);
    @memset(row_weight, 1.0);
    const row_prescale = try allocator.alloc(f64, rows);
    defer allocator.free(row_prescale);
    @memset(row_prescale, 1.0);
    const dead_rows = try allocator.alloc(bool, rows);
    defer allocator.free(dead_rows);
    @memset(dead_rows, false);

    if (opts.h_out_diag) |ho| {
        if (ho.len != rows) return error.InvalidFisherShape;
        // Under orthogonal sign-flipped Hadamard `U = H_128 * diag(s)` (`OUTER_SVH`),
        // `(U * diag(ho) * U^T)[i, i]` equals the exact 128-row block mean.
        const ho_eff: []f64 = if (opts.rot_out == 128) blk: {
            const rot_ho = try allocator.alloc(f64, rows);
            const bs: usize = opts.rot_out;
            var b0: usize = 0;
            while (b0 < rows) : (b0 += bs) {
                var sum_b: f64 = 0.0;
                var finite = true;
                for (ho[b0..][0..bs]) |v| {
                    if (!std.math.isFinite(v) or v < 0.0) {
                        finite = false;
                        break;
                    }
                    sum_b += v;
                }
                const mean_b: f64 = if (finite) sum_b / @as(f64, @floatFromInt(bs)) else 0.0;
                @memset(rot_ho[b0..][0..bs], mean_b);
            }
            break :blk rot_ho;
        } else &.{};
        defer if (opts.rot_out == 128) allocator.free(ho_eff);
        const ho_use: []const f64 = if (opts.rot_out == 128) ho_eff else ho;

        var sum_d: f64 = 0.0;
        var act_r: usize = 0;
        for (ho_use) |v| {
            if (v > 0.0 and std.math.isFinite(v)) {
                sum_d += v;
                act_r += 1;
            }
        }
        const mean_d: f64 = if (act_r > 0) sum_d / @as(f64, @floatFromInt(act_r)) else 1.0;
        for (ho_use, 0..) |v, r| {
            if (!(v > 0.0) or !std.math.isFinite(v)) {
                row_weight[r] = 0.0;
                row_prescale[r] = 0.0;
                if (opts.dead_neuron_rms_thresh > 0.0) dead_rows[r] = true;
            } else {
                row_weight[r] = v;
                row_prescale[r] = std.math.clamp(@sqrt(v / mean_d), 0.25, 4.0);
            }
        }
    }
    if (opts.dead_neuron_rms_thresh > 0.0) {
        if (opts.rot_out == 128) {
            // Only mark an SVH block dead when every unrotated row in the 128-row
            // block is dead; zeroing individual SVH rows would corrupt live rows.
            const bs: usize = opts.rot_out;
            var b0: usize = 0;
            while (b0 < rows) : (b0 += bs) {
                var all_dead = true;
                for (b0..b0 + bs) |r| {
                    var ss: f64 = 0.0;
                    const wr = w_smoothed[r * cols ..][0..cols];
                    for (wr) |x| ss += @as(f64, x) * @as(f64, x);
                    const r_rms = @sqrt(ss / @as(f64, @floatFromInt(cols)));
                    if (std.math.isFinite(r_rms) and r_rms >= opts.dead_neuron_rms_thresh) {
                        all_dead = false;
                        break;
                    }
                }
                if (all_dead) {
                    for (b0..b0 + bs) |r| {
                        dead_rows[r] = true;
                        row_weight[r] = 0.0;
                        row_prescale[r] = 0.0;
                    }
                }
            }
        } else {
            for (0..rows) |r| {
                var ss: f64 = 0.0;
                const wr = w_smoothed[r * cols ..][0..cols];
                for (wr) |x| ss += @as(f64, x) * @as(f64, x);
                const r_rms = @sqrt(ss / @as(f64, @floatFromInt(cols)));
                if (!std.math.isFinite(r_rms) or r_rms < opts.dead_neuron_rms_thresh) {
                    dead_rows[r] = true;
                    row_weight[r] = 0.0;
                    row_prescale[r] = 0.0;
                }
            }
        }
    }

    var h_out_ldls: ?[]hess.LdlFactor = null;
    defer if (h_out_ldls) |list| {
        for (list) |*lf| lf.deinit(allocator);
        allocator.free(list);
    };
    if (opts.h_out_block) |hob| {
        const bs: usize = if (opts.h_out_block_size == 0) v7.TILE_H_V7 else opts.h_out_block_size;
        if (bs != v7.TILE_H_V7 or (rows % bs) != 0) return error.InvalidFisherShape;
        const n_rb: usize = rows / bs;
        if (hob.len != n_rb * bs * bs) return error.InvalidFisherShape;
        const list = try allocator.alloc(hess.LdlFactor, n_rb);
        var built: usize = 0;
        errdefer {
            for (list[0..built]) |*lf| lf.deinit(allocator);
            allocator.free(list);
        }
        while (built < n_rb) : (built += 1) {
            list[built] = try hess.blockLdlFactor(allocator, hob[built * bs * bs ..][0 .. bs * bs], bs, opts.damp);
        }
        h_out_ldls = list;
        if (opts.h_out_diag == null) {
            var sum_d: f64 = 0.0;
            var act_r: usize = 0;
            for (0..n_rb) |bi| {
                for (0..bs) |tr| {
                    const r = bi * bs + tr;
                    if (dead_rows[r]) continue;
                    const v = list[bi].d[tr];
                    if (v > 0.0 and std.math.isFinite(v)) {
                        sum_d += v;
                        act_r += 1;
                    }
                }
            }
            const mean_d: f64 = if (act_r > 0) sum_d / @as(f64, @floatFromInt(act_r)) else 1.0;
            for (0..n_rb) |bi| {
                for (0..bs) |tr| {
                    const r = bi * bs + tr;
                    if (dead_rows[r]) continue;
                    const v = list[bi].d[tr];
                    row_weight[r] = v;
                    row_prescale[r] = std.math.clamp(@sqrt(v / mean_d), 0.25, 4.0);
                }
            }
        }
    }

    // Tier 1: sparse pre-FWHT outlier-channel strip.
    const out_idx = try selectOutlierChannels(allocator, w_smoothed, rows, cols, opts.k_out, diag_unrot);
    defer allocator.free(out_idx);
    var outliers = try v7.OutlierStripOwned.extractFromRowMajor(allocator, w_smoothed, rows, cols, out_idx);
    errdefer outliers.deinit(allocator);

    const work = try allocator.alloc(f64, data.len);
    defer allocator.free(work);
    for (w_smoothed, 0..) |x, i| work[i] = x;
    if (opts.k_out > 0) {
        // Subtract the dequantized int8 strip (not raw values) so the dense target
        // carries the exact strip reconstruction residual:
        // `W_dense_hat + W_strip_hat - W == W_dense_hat - work`.
        for (0..rows) |r| {
            const sc = v6.f16BitsToF64(outliers.scale[r]);
            const row = work[r * cols ..][0..cols];
            const w_row = outliers.w[r * opts.k_out ..][0..opts.k_out];
            for (out_idx, 0..) |col, j| {
                row[col] -= @as(f64, @floatFromInt(w_row[j])) * sc;
            }
        }
    }

    if (opts.hessian_asym_g) |g_st| {
        const hs = h_smooth.?;
        const ku: usize = cols;
        const g_sm = try allocator.alloc(f64, ku * ku);
        defer allocator.free(g_sm);
        for (0..ku) |i| {
            const si = if (smooth_scales.len > 0) smooth_scales[i] else 1.0;
            for (0..ku) |j| {
                const sj = if (smooth_scales.len > 0) smooth_scales[j] else 1.0;
                g_sm[i * ku + j] = g_st[i * ku + j] / (si * sj);
            }
        }
        try applyAsymGptAqTarget(allocator, work, hs, g_sm, rows, cols, opts.damp);
    }

    forwardFwhtRows(work, rows, cols, opts.rot_in);
    try forwardOuterSvhCols(allocator, work, rows, cols, opts.rot_out);

    // Rotate Hessian into FWHT domain and factor for Block-LDLQ + weighted Viterbi.
    var h_rot: ?[]f64 = null;
    defer if (h_rot) |hr| allocator.free(hr);
    var ldl_opt: ?hess.LdlFactor = null;
    defer if (ldl_opt) |*lf| lf.deinit(allocator);
    var h_in_ldls: ?[]const hess.LdlFactor = null;
    var owns_h_in_ldls = false;
    defer if (owns_h_in_ldls) {
        if (h_in_ldls) |list| {
            for (list) |*lf| @constCast(lf).deinit(allocator);
            allocator.free(list);
        }
    };
    const diag_w = try allocator.alloc(f64, cols);
    defer allocator.free(diag_w);
    @memset(diag_w, 1.0);

    if (opts.pre_h_in) |pre| {
        if (opts.hessian_weighted) @memcpy(diag_w, pre.diag_w);
        if (opts.use_ldlq) h_in_ldls = pre.ldls;
        n_dead_cols = pre.n_dead_cols;
    } else if (h_smooth) |hs| {
        if (opts.use_ldlq or opts.hessian_weighted) {
            if (n_dead_cols == cols) {
                @memset(diag_w, 0.0);
            } else {
                const lf = if (n_dead_cols > 0)
                    try factorHessianFwhtWithNullspace(allocator, hs, dead_cols.?, cols, opts.rot_in, opts.damp)
                else blk: {
                    const hr = try rotateHessianFwht(allocator, hs, cols, opts.rot_in);
                    h_rot = hr;
                    break :blk try hess.blockLdlFactor(allocator, hr, cols, opts.damp);
                };
                if (opts.hessian_weighted) {
                    @memcpy(diag_w, lf.d);
                }
                if (opts.use_ldlq) {
                    ldl_opt = lf;
                } else {
                    var tmp = lf;
                    tmp.deinit(allocator);
                }
            }
        }
    } else if (h_blocks_smooth != null or diag_unrot != null) {
        // Exact block-`rot_in` input Hessian (when `h_blocks_smooth != null`) capturing
        // intra-FWHT correlations with global sign offset `b0`, or zero-OOM `diag(H_in)`.
        if (opts.use_ldlq or opts.hessian_weighted) {
            if (n_dead_cols == cols) {
                @memset(diag_w, 0.0);
            } else {
                const blk_k: usize = opts.rot_in;
                const n_in_blk: usize = cols / blk_k;
                // Compute global diagonal means matching the dense block-diagonal `hessian` path.
                var global_diag_sum: f64 = 0.0;
                var live_diag_sum: f64 = 0.0;
                var live_count: usize = 0;
                if (h_blocks_smooth) |hbs| {
                    for (0..n_in_blk) |bi| {
                        const b0 = bi * blk_k;
                        const src_b = hbs[bi * blk_k * blk_k ..][0 .. blk_k * blk_k];
                        for (0..blk_k) |i| {
                            const d_ii = src_b[i * blk_k + i];
                            global_diag_sum += d_ii;
                            if (dead_cols == null or !dead_cols.?[b0 + i]) {
                                live_diag_sum += d_ii;
                                live_count += 1;
                            }
                        }
                    }
                } else {
                    const du = diag_unrot.?;
                    for (0..cols) |c| {
                        global_diag_sum += du[c];
                        if (dead_cols == null or !dead_cols.?[c]) {
                            live_diag_sum += du[c];
                            live_count += 1;
                        }
                    }
                }
                const global_mean_d = @max(global_diag_sum / @as(f64, @floatFromInt(cols)), 1e-12);
                const global_mean_live_d = if (live_count > 0) @max(live_diag_sum / @as(f64, @floatFromInt(live_count)), 1e-12) else 1e-12;
                const hs_b = try allocator.alloc(f64, blk_k * blk_k);
                defer allocator.free(hs_b);
                const list: ?[]hess.LdlFactor = if (opts.use_ldlq) try allocator.alloc(hess.LdlFactor, n_in_blk) else null;
                var built: usize = 0;
                errdefer if (list) |lst| {
                    for (lst[0..built]) |*lf| lf.deinit(allocator);
                    allocator.free(lst);
                };
                while (built < n_in_blk) : (built += 1) {
                    const b0 = built * blk_k;
                    var blk_dead: usize = 0;
                    if (dead_cols) |dc| {
                        for (dc[b0..][0..blk_k]) |is_dead| {
                            if (is_dead) blk_dead += 1;
                        }
                    }
                    const lf_b: hess.LdlFactor = if (blk_dead == blk_k) zero_blk: {
                        const l = try allocator.alloc(f64, blk_k * blk_k);
                        errdefer allocator.free(l);
                        const d = try allocator.alloc(f64, blk_k);
                        @memset(l, 0.0);
                        @memset(d, 0.0);
                        break :zero_blk .{ .k = blk_k, .l = l, .d = d };
                    } else live_blk: {
                        if (h_blocks_smooth) |hbs| {
                            @memcpy(hs_b, hbs[built * blk_k * blk_k ..][0 .. blk_k * blk_k]);
                        } else {
                            @memset(hs_b, 0.0);
                            const du = diag_unrot.?;
                            for (0..blk_k) |i| hs_b[i * blk_k + i] = du[b0 + i];
                        }
                        if (blk_dead > 0) {
                            break :live_blk try factorHessianFwhtWithNullspaceOffset(allocator, hs_b, dead_cols.?[b0..][0..blk_k], opts.rot_in, opts.rot_in, opts.damp, b0, global_mean_live_d);
                        }
                        if (n_dead_cols > 0) {
                            // Live-only block inside a globally harvested matrix: apply exact unrotated
                            // live-mean damping matching `factorHessianFwhtWithNullspace`.
                            const d_add = opts.damp * global_mean_live_d;
                            for (0..blk_k) |i| hs_b[i * blk_k + i] += d_add;
                            const hr_d = try rotateHessianBlockFwht(allocator, hs_b, opts.rot_in, opts.rot_in, b0);
                            defer allocator.free(hr_d);
                            break :live_blk try hess.blockLdlFactorPsd(allocator, hr_d, blk_k, 1e-11);
                        }
                        const hr_b = try rotateHessianBlockFwht(allocator, hs_b, opts.rot_in, opts.rot_in, b0);
                        defer allocator.free(hr_b);
                        break :live_blk try hess.blockLdlFactorAbs(allocator, hr_b, blk_k, opts.damp * global_mean_d);
                    };
                    if (opts.hessian_weighted) {
                        @memcpy(diag_w[b0..][0..blk_k], lf_b.d);
                    }
                    if (list) |lst| {
                        lst[built] = lf_b;
                    } else {
                        var tmp = lf_b;
                        tmp.deinit(allocator);
                    }
                }
                h_in_ldls = list;
                owns_h_in_ldls = true;
            }
        }
    }

    const n_rt: usize = rows / v7.TILE_H_V7;
    const n_kt: usize = cols / v7.TILE_W_V7;
    const n_words: usize = spec.n_words;
    const codes = try allocator.alloc(u32, n_rt * n_kt * n_words);
    errdefer allocator.free(codes);

    if (opts.cid == v7.V7_DRAFT_U2_CODE_ID) {
        const n_grp: usize = cols / v7.DRAFT_U2_GROUP_SIZE;
        const row_scale = try allocator.alloc(f32, rows);
        errdefer allocator.free(row_scale);
        @memset(row_scale, 1.0);
        const exp_u4 = try allocator.alloc(u8, 0);
        errdefer allocator.free(exp_u4);
        const groups = try allocator.alloc(v7.DraftU2GroupParams, @as(usize, rows) * n_grp);
        errdefer allocator.free(groups);
        const q_mat = try allocator.alloc(u2, data.len);
        defer allocator.free(q_mat);
        var grp_src: [v7.DRAFT_U2_GROUP_SIZE]f32 = undefined;
        var grp_q: [v7.DRAFT_U2_GROUP_SIZE]u2 = undefined;
        for (0..rows) |r| {
            if (dead_rows[r]) {
                row_scale[r] = 0.0;
                @memset(&grp_src, 0.0);
                for (0..n_grp) |g| {
                    const c0 = r * cols + g * v7.DRAFT_U2_GROUP_SIZE;
                    groups[r * n_grp + g] = v7.encodeDraftU2Group128(&grp_src, &grp_q);
                    @memcpy(q_mat[c0..][0..v7.DRAFT_U2_GROUP_SIZE], &grp_q);
                }
                continue;
            }
            for (0..n_grp) |g| {
                const c0 = r * cols + g * v7.DRAFT_U2_GROUP_SIZE;
                for (0..v7.DRAFT_U2_GROUP_SIZE) |j| grp_src[j] = @floatCast(work[c0 + j]);
                groups[r * n_grp + g] = v7.encodeDraftU2Group128(&grp_src, &grp_q);
                @memcpy(q_mat[c0..][0..v7.DRAFT_U2_GROUP_SIZE], &grp_q);
            }
        }
        var tile_q: [v7.TILE_ELEMS_V7]u2 = undefined;
        for (0..n_kt) |kt| {
            for (0..n_rt) |rt| {
                for (0..v7.TILE_H_V7) |tr| {
                    const src_off = (rt * v7.TILE_H_V7 + tr) * cols + kt * v7.TILE_W_V7;
                    @memcpy(tile_q[tr * v7.TILE_W_V7 ..][0..v7.TILE_W_V7], q_mat[src_off..][0..v7.TILE_W_V7]);
                }
                const tid = v7.inputMajorTileIndex(rt, kt, n_rt, n_kt);
                try v7.encodeDraftU2Tile(&tile_q, codes[tid * n_words ..][0..n_words]);
            }
        }
        return .{
            .cid = opts.cid,
            .rows = rows,
            .cols = cols,
            .rot_in = opts.rot_in,
            .rot_out = opts.rot_out,
            .codes = codes,
            .row_scale = row_scale,
            .exp_u4 = exp_u4,
            .blk_k = 0,
            .outliers = outliers,
            .draft_groups = groups,
            .smooth_scales = smooth_scales,
            .w4nl_lut = null,
        };
    }

    // Tier 2: initialize row_scale + optional packed u4 micro-exponents.
    var me = try computeMicroExpU4(
        allocator,
        work,
        rows,
        cols,
        opts.blk_k,
        opts.rot_in,
        sigmaCForV7(opts.cid),
        opts.cid == v6.PLAIN8_CODE_ID,
        if (opts.hessian_weighted) diag_w else null,
    );
    errdefer me.deinit(allocator);

    // `scalarProxyQuant` models uniform scalar rounding, which mis-scores
    // rate-constrained trellis codebooks (e.g. `cid=38` biased to 1.30x, `cid=33`
    // regressed -0.04..-0.27 dB on real LFM3-1.7B layers); restrict to non-trellis.
    if (opts.scale_grid_init and (spec.fam == v6.FAM_PLAIN8 or spec.fam == v7.FAM_V7_W4NL_PERM)) {
        refineRowScalesGrid(spec, work, rows, cols, opts.blk_k, me.exp_u4, diag_w, lut, me.row_scale);
    }
    for (dead_rows, 0..) |is_dead, r| {
        if (is_dead) me.row_scale[r] = 0.0;
    }

    // Alternating two-sided Block-LDLQ encode <-> closed-form Hessian-optimal scale
    // (+ per-tensor weighted Lloyd-Max LUT16 for `v7_w4nl_perm` when no custom LUT is supplied).
    const fit_w4nl_lut = (opts.cid == v7.V7_W4NL_PERM_CODE_ID and opts.w4nl_lut == null);
    var active_lut: [16]i8 = lut;
    var best_lut: [16]i8 = lut;
    if (fit_w4nl_lut) {
        active_lut = fitW4nlLutWeighted(work, me.row_scale, opts.blk_k, me.exp_u4, diag_w, row_weight, dead_rows, rows, cols, lut);
        best_lut = active_lut;
    }

    const best_codes = try allocator.alloc(u32, codes.len);
    defer allocator.free(best_codes);
    const best_scales = try allocator.alloc(f32, rows);
    defer allocator.free(best_scales);
    const q_mat = try allocator.alloc(i8, data.len);
    defer allocator.free(q_mat);
    var best_err = std.math.inf(f64);

    const has_in_ldlq = (ldl_opt != null or h_in_ldls != null);
    const has_out_ldlq = (h_out_ldls != null);
    const min_passes: usize = if (fit_w4nl_lut) 3 else if (has_out_ldlq) 2 else 1;
    const n_passes: usize = @max(@as(usize, opts.scale_iters) + 1, min_passes);
    const ldl_ptr: ?*const hess.LdlFactor = if (ldl_opt) |*lf| lf else null;
    const w_eff_mat: ?[]f64 = if (n_passes > 1 and (has_in_ldlq or has_out_ldlq))
        try allocator.alloc(f64, data.len)
    else
        null;
    defer if (w_eff_mat) |wm| allocator.free(wm);
    const err_buf_a: ?[]f64 = if (has_out_ldlq) try allocator.alloc(f64, data.len) else null;
    defer if (err_buf_a) |ea| allocator.free(ea);
    const err_buf_b: ?[]f64 = if (has_out_ldlq) try allocator.alloc(f64, data.len) else null;
    defer if (err_buf_b) |eb| allocator.free(eb);

    for (0..n_passes) |p| {
        const prev_err: ?[]const f64 = if (has_out_ldlq and p > 0)
            (if ((p % 2) == 1) err_buf_a.? else err_buf_b.?)
        else
            null;
        const next_err: ?[]f64 = if (has_out_ldlq)
            (if ((p % 2) == 0) err_buf_a.? else err_buf_b.?)
        else
            null;
        const pass_err = try runEncodePass(
            allocator,
            spec,
            work,
            rows,
            cols,
            opts.rot_in,
            opts.blk_k,
            me.exp_u4,
            me.row_scale,
            diag_w,
            row_weight,
            row_prescale,
            dead_rows,
            ldl_ptr,
            h_in_ldls,
            h_out_ldls,
            prev_err,
            opts.beam_width,
            active_lut,
            opts.trellis_batch_fn,
            opts.trellis_batch_ctx,
            opts.allow_inner_threads,
            codes,
            q_mat,
            w_eff_mat,
            next_err,
        );
        if (pass_err < best_err) {
            best_err = pass_err;
            @memcpy(best_codes, codes);
            @memcpy(best_scales, me.row_scale);
            best_lut = active_lut;
        }
        if (p + 1 < n_passes) {
            const fit_weights = w_eff_mat orelse work;
            updateClosedFormRowScales(fit_weights, q_mat, rows, cols, opts.blk_k, me.exp_u4, diag_w, dead_rows, me.row_scale);
            if (fit_w4nl_lut) {
                active_lut = fitW4nlLutWeighted(fit_weights, me.row_scale, opts.blk_k, me.exp_u4, diag_w, row_weight, dead_rows, rows, cols, active_lut);
            }
        }
    }
    @memcpy(codes, best_codes);
    @memcpy(me.row_scale, best_scales);

    return .{
        .cid = opts.cid,
        .rows = rows,
        .cols = cols,
        .rot_in = opts.rot_in,
        .rot_out = opts.rot_out,
        .codes = codes,
        .row_scale = me.row_scale,
        .exp_u4 = me.exp_u4,
        .blk_k = opts.blk_k,
        .outliers = outliers,
        .draft_groups = try allocator.alloc(v7.DraftU2GroupParams, 0),
        .smooth_scales = smooth_scales,
        .w4nl_lut = if (fit_w4nl_lut) best_lut else opts.w4nl_lut,
    };
}

/// Exact FP64 reference dequantization back into original (un-smoothed) `W` space.
pub fn dequantizeMatrixV7(allocator: std.mem.Allocator, enc: MatrixEncodedV7) ![]f64 {
    if (enc.tile_order != .input_major) return error.UnsupportedTileOrder;
    const spec = try v7.codeSpecV7(enc.cid);
    const n_rt: usize = enc.rows / v7.TILE_H_V7;
    const n_kt: usize = enc.cols / v7.TILE_W_V7;
    const n_words: usize = spec.n_words;
    if (enc.codes.len != n_rt * n_kt * n_words) return error.InvalidHi2V7TileWords;
    if (enc.row_scale.len != enc.rows) return error.LengthMismatch;
    try enc.outliers.view().validate(enc.rows, enc.cols);
    const me = v7.MicroExpU4{ .blk_k = enc.blk_k, .packed_u4 = enc.exp_u4 };
    try me.validate(enc.rows, enc.cols, enc.rot_in);

    const out = try allocator.alloc(f64, @as(usize, enc.rows) * enc.cols);
    errdefer allocator.free(out);
    var tile_i8: [v7.TILE_ELEMS_V7]i8 = undefined;

    if (enc.cid == v7.V7_DRAFT_U2_CODE_ID) {
        const n_grp: usize = enc.cols / v7.DRAFT_U2_GROUP_SIZE;
        if (enc.draft_groups.len != @as(usize, enc.rows) * n_grp) return error.InvalidDraftU2Params;
        const q_mat = try allocator.alloc(u2, out.len);
        defer allocator.free(q_mat);
        for (0..n_kt) |kt| {
            for (0..n_rt) |rt| {
                const tid = v7.inputMajorTileIndex(rt, kt, n_rt, n_kt);
                try v7.decodeDraftU2Tile(enc.codes[tid * n_words ..][0..n_words], &tile_i8);
                for (0..v7.TILE_H_V7) |tr| {
                    const dst_off = (rt * v7.TILE_H_V7 + tr) * enc.cols + kt * v7.TILE_W_V7;
                    for (0..v7.TILE_W_V7) |tc| q_mat[dst_off + tc] = @intCast(tile_i8[tr * v7.TILE_W_V7 + tc]);
                }
            }
        }
        var g_codes: [v7.DRAFT_U2_GROUP_SIZE]u2 = undefined;
        var g_out: [v7.DRAFT_U2_GROUP_SIZE]f64 = undefined;
        for (0..enc.rows) |r| {
            for (0..n_grp) |g| {
                const off = r * enc.cols + g * v7.DRAFT_U2_GROUP_SIZE;
                @memcpy(&g_codes, q_mat[off..][0..v7.DRAFT_U2_GROUP_SIZE]);
                try v7.decodeDraftU2Group128(&g_codes, enc.draft_groups[r * n_grp + g], &g_out);
                @memcpy(out[off..][0..v7.DRAFT_U2_GROUP_SIZE], &g_out);
            }
        }
    } else {
        const n_blk: usize = if (enc.blk_k == 0) 0 else enc.cols / enc.blk_k;
        for (0..n_kt) |kt| {
            for (0..n_rt) |rt| {
                const tid = v7.inputMajorTileIndex(rt, kt, n_rt, n_kt);
                try v7.decodeTileV7(enc.cid, enc.codes[tid * n_words ..][0..n_words], null, null, enc.w4nl_lut, true, &tile_i8);
                for (0..v7.TILE_H_V7) |tr| {
                    const r = rt * v7.TILE_H_V7 + tr;
                    const rs: f64 = enc.row_scale[r];
                    const row_exp: ?[]const u8 = if (enc.blk_k > 0) enc.exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
                    for (0..v7.TILE_W_V7) |tc| {
                        const c = kt * v7.TILE_W_V7 + tc;
                        const eff: f64 = if (row_exp) |eb|
                            v7.MicroExpU4.effectiveScale(rs, v7.MicroExpU4.unpack(eb, c / enc.blk_k))
                        else
                            rs;
                        out[r * enc.cols + c] = @as(f64, @floatFromInt(tile_i8[tr * v7.TILE_W_V7 + tc])) * eff;
                    }
                }
            }
        }
    }

    try inverseOuterSvhCols(allocator, out, enc.rows, enc.cols, enc.rot_out);
    inverseFwhtRows(out, enc.rows, enc.cols, enc.rot_in);
    try enc.outliers.view().applyToRowMajor(out, enc.rows, enc.cols);
    if (enc.smooth_scales.len > 0) {
        if (enc.smooth_scales.len != enc.cols) return error.InvalidSmoothScale;
        for (0..enc.rows) |r| {
            for (0..enc.cols) |c| out[r * enc.cols + c] /= enc.smooth_scales[c];
        }
    }
    return out;
}

pub const MicroExpProbeResult = struct {
    selected_blk_k: u32,
    sqnr_blk0_db: f64,
    sqnr_blk64_db: f64,
    sqnr_blk32_db: f64,
};

/// Probe-gates `u4` micro-exponents (`blk_k in {0, 32, 64}`): enables `blk_k=64`
/// (`+0.0625 bpw`) or `blk_k=32` (`+0.125 bpw`) only when Hessian proxy-SQNR
/// gain exceeds the trellis-state opportunity cost (`~5.4 dB / bpw`).
pub fn probeMicroExpGain(
    allocator: std.mem.Allocator,
    opts_base: QuantizeOptionsV7,
    rows: u32,
    cols: u32,
    data: []const f32,
) !MicroExpProbeResult {
    const score = struct {
        fn eval(alloc: std.mem.Allocator, base: QuantizeOptionsV7, r: u32, c: u32, w: []const f32, bk: u32) !f64 {
            var o = base;
            o.blk_k = bk;
            var enc = try quantizeMatrixV7(alloc, o, r, c, w);
            defer enc.deinit(alloc);
            const dq = try dequantizeMatrixV7(alloc, enc);
            defer alloc.free(dq);
            if (base.hessian) |h| {
                return (try computeHessianProxyMetrics(w, dq, h, r, c)).proxy_sqnr_db;
            }
            return (try computeErrorMetrics(w, dq)).sqnr_db;
        }
    }.eval;

    const s0 = try score(allocator, opts_base, rows, cols, data, 0);
    const s64 = if ((opts_base.rot_in % 64) == 0 and (cols % 128) == 0)
        try score(allocator, opts_base, rows, cols, data, 64)
    else
        -std.math.inf(f64);
    const s32 = if ((opts_base.rot_in % 32) == 0 and (cols % 64) == 0)
        try score(allocator, opts_base, rows, cols, data, 32)
    else
        -std.math.inf(f64);

    const thr64 = 0.0625 * TRELLIS_STATE_DB_PER_BPW; // ~0.3375 dB
    const thr32 = 0.125 * TRELLIS_STATE_DB_PER_BPW; // ~0.6750 dB
    var selected: u32 = 0;
    if (s64 - s0 >= thr64) selected = 64;
    if (s32 - s0 >= thr32 and (selected == 0 or s32 - s64 >= thr64)) selected = 32;

    return .{
        .selected_blk_k = selected,
        .sqnr_blk0_db = s0,
        .sqnr_blk64_db = s64,
        .sqnr_blk32_db = s32,
    };
}

pub const RatePoint = struct {
    code_id: u8,
    bpw: f64,
    hessian_loss: f64,
};

pub const ExpertRateCurve = struct {
    expert_id: u32,
    routing_weight: f64,
    outlier_score: f64,
    points: []const RatePoint, // sorted ascending by bpw
};

pub const RateAllocation = struct {
    chosen_cid: []u8,
    mean_bpw: f64,
    routing_weighted_bpw: f64,
    total_loss: f64,
    n_plain8_promoted: usize,

    pub fn deinit(self: *RateAllocation, allocator: std.mem.Allocator) void {
        allocator.free(self.chosen_cid);
    }
};

/// Lagrangian marginal-gain knapsack rate allocator honoring both mean bpw
/// target and optional routing-weighted bpw cap (`AGENTS.md` §5), promoting the
/// top `promote_outlier_frac` (e.g. 1–2%) outlier experts uniformly to `plain8`.
pub fn allocateRatesKnapsack(
    allocator: std.mem.Allocator,
    experts: []const ExpertRateCurve,
    mean_bpw_target: f64,
    routing_bpw_cap: ?f64,
    promote_outlier_frac: f64,
) !RateAllocation {
    if (experts.len == 0) return error.EmptyExpertList;
    if (!std.math.isFinite(mean_bpw_target) or mean_bpw_target <= 0.0) return error.InvalidTargetBpw;
    if (promote_outlier_frac < 0.0 or promote_outlier_frac > 1.0) return error.InvalidPromoteFraction;

    var w_sum: f64 = 0.0;
    for (experts) |ex| {
        if (ex.points.len == 0 or ex.routing_weight < 0.0) return error.InvalidExpertCurve;
        for (ex.points, 0..) |pt, i| {
            _ = try v7.codeSpecV7(pt.code_id);
            if (i > 0 and pt.bpw < ex.points[i - 1].bpw) return error.InvalidExpertCurve;
        }
        w_sum += ex.routing_weight;
    }
    const norm_w = if (w_sum > 0.0) w_sum else 1.0;

    const chosen_idx = try allocator.alloc(usize, experts.len);
    defer allocator.free(chosen_idx);
    @memset(chosen_idx, 0);

    const promoted = try allocator.alloc(bool, experts.len);
    defer allocator.free(promoted);
    @memset(promoted, false);

    // Promote top `ceil(promote_outlier_frac * N)` outlier experts uniformly to plain8.
    const n_promote: usize = if (promote_outlier_frac > 0.0)
        @min(experts.len, @as(usize, @intFromFloat(@ceil(promote_outlier_frac * @as(f64, @floatFromInt(experts.len))))))
    else
        0;
    if (n_promote > 0) {
        const order = try allocator.alloc(usize, experts.len);
        defer allocator.free(order);
        for (order, 0..) |*o, i| o.* = i;
        const Ctx = struct {
            evs: []const ExpertRateCurve,
            fn lessThan(ctx: @This(), a: usize, b: usize) bool {
                if (ctx.evs[a].outlier_score != ctx.evs[b].outlier_score)
                    return ctx.evs[a].outlier_score > ctx.evs[b].outlier_score;
                return a < b;
            }
        };
        std.mem.sort(usize, order, Ctx{ .evs = experts }, Ctx.lessThan);
        for (order[0..n_promote]) |ei| {
            for (experts[ei].points, 0..) |pt, pi| {
                if (pt.code_id == v6.PLAIN8_CODE_ID) {
                    chosen_idx[ei] = pi;
                    promoted[ei] = true;
                    break;
                }
            }
        }
    }

    var bpw_sum: f64 = 0.0;
    var rbpw_sum: f64 = 0.0;
    var total_loss: f64 = 0.0;
    for (experts, 0..) |ex, ei| {
        const pt = ex.points[chosen_idx[ei]];
        bpw_sum += pt.bpw;
        rbpw_sum += (ex.routing_weight / norm_w) * pt.bpw;
        total_loss += pt.hessian_loss;
    }

    const n_f: f64 = @floatFromInt(experts.len);
    const eps: f64 = 1e-9;
    if (bpw_sum / n_f > mean_bpw_target + eps) return error.MeanBpwBudgetExceeded;
    if (routing_bpw_cap) |cap| {
        if (!std.math.isFinite(cap) or cap <= 0.0) return error.InvalidTargetBpw;
        if (rbpw_sum > cap + eps) return error.RoutingBpwBudgetExceeded;
    }
    while (true) {
        var best_ei: ?usize = null;
        var best_pi: usize = 0;
        var best_ratio: f64 = 0.0;

        for (experts, 0..) |ex, ei| {
            if (promoted[ei]) continue;
            const cur_pi = chosen_idx[ei];
            const cur_pt = ex.points[cur_pi];
            for (cur_pi + 1..ex.points.len) |cand_pi| {
                const cand_pt = ex.points[cand_pi];
                const d_bpw = cand_pt.bpw - cur_pt.bpw;
                const d_loss = cur_pt.hessian_loss - cand_pt.hessian_loss;
                if (d_bpw <= 0.0 or d_loss <= 0.0) continue;
                const next_mean = (bpw_sum + d_bpw) / n_f;
                if (next_mean > mean_bpw_target + eps) continue;
                if (routing_bpw_cap) |cap| {
                    const next_rbpw = rbpw_sum + (ex.routing_weight / norm_w) * d_bpw;
                    if (next_rbpw > cap + eps) continue;
                }
                const ratio = d_loss / d_bpw;
                if (ratio > best_ratio) {
                    best_ratio = ratio;
                    best_ei = ei;
                    best_pi = cand_pi;
                }
            }
        }
        const ei = best_ei orelse break;
        const ex = experts[ei];
        const old_pt = ex.points[chosen_idx[ei]];
        const new_pt = ex.points[best_pi];
        bpw_sum += new_pt.bpw - old_pt.bpw;
        rbpw_sum += (ex.routing_weight / norm_w) * (new_pt.bpw - old_pt.bpw);
        total_loss += new_pt.hessian_loss - old_pt.hessian_loss;
        chosen_idx[ei] = best_pi;
    }

    const chosen_cid = try allocator.alloc(u8, experts.len);
    var actual_promoted: usize = 0;
    for (experts, 0..) |ex, ei| {
        chosen_cid[ei] = ex.points[chosen_idx[ei]].code_id;
        if (promoted[ei]) actual_promoted += 1;
    }
    return .{
        .chosen_cid = chosen_cid,
        .mean_bpw = bpw_sum / n_f,
        .routing_weighted_bpw = rbpw_sum,
        .total_loss = total_loss,
        .n_plain8_promoted = actual_promoted,
    };
}

/// Builds a two-sided Kronecker-Fisher MCKP rate point (`tr(H_out dW H_in dW^T)`)
/// so `allocateRatesKnapsack` optimizes per-tensor / per-expert (`w1`/`w2`) rates directly.
pub fn buildRatePointFromTwoSidedFisher(
    allocator: std.mem.Allocator,
    code_id: u8,
    bpw: f64,
    w_ref: []const f32,
    w_q: []const f64,
    h_in: []const f64,
    h_out_diag: ?[]const f64,
    rows: usize,
    cols: usize,
) !RatePoint {
    _ = try v7.codeSpecV7(code_id);
    const loss = try hess.twoSidedFisherDistortion(allocator, w_ref, w_q, h_in, h_out_diag, rows, cols);
    return .{ .code_id = code_id, .bpw = bpw, .hessian_loss = loss };
}

pub const TensorProtectionClass = enum {
    protected_high_prec,
    mtp_trunk,
    standard,
};

/// Classifies sensitive projections (`mtp_linear`, `fc_hidden`, `fc_embedding`,
/// `indexer`) for high-precision `plain8` protection, and MTP trunk layers for
/// `v7_mxfp_e2m1_k2` on-policy rollout distillation targets.
pub fn classifyTensorSensitivity(tensor_name: []const u8) TensorProtectionClass {
    if (std.mem.indexOf(u8, tensor_name, "mtp_linear") != null or
        std.mem.indexOf(u8, tensor_name, "fc_hidden") != null or
        std.mem.indexOf(u8, tensor_name, "fc_embedding") != null or
        std.mem.indexOf(u8, tensor_name, "indexer") != null)
    {
        return .protected_high_prec;
    }
    if (std.mem.indexOf(u8, tensor_name, "mtp_layers.") != null or
        std.mem.indexOf(u8, tensor_name, "mtp.layers.") != null or
        std.mem.indexOf(u8, tensor_name, "mtp_trunk") != null)
    {
        return .mtp_trunk;
    }
    return .standard;
}

/// Returns the HI2 v7 codec policy for `tensor_name` (keeping `plain8` pure `sdot4`/`WMMA_i8`,
/// targeting `v7_mxfp_e2m1_k2` for MTP trunk distillation, and `base_cid` otherwise).
pub fn recommendedCodecForTensor(tensor_name: []const u8, base_cid: u8) !u8 {
    return switch (classifyTensorSensitivity(tensor_name)) {
        .protected_high_prec => v6.PLAIN8_CODE_ID,
        .mtp_trunk => v7.V7_MXFP_E2M1_K2_CODE_ID,
        .standard => blk: {
            _ = try v7.codeSpecV7(base_cid);
            break :blk base_cid;
        },
    };
}

pub const FrozenKlCalibConfig = struct {
    steps: u32 = 30,
    lr_dense: f64 = 1e-2,
    lr_moe: f64 = 5e-3,
    is_moe: bool = false,
    eps: f32 = 1e-5,
    /// Relative L2 trust-region penalty around PTQ `(row_scale, norm_w, suh)`.
    l2_reg: f64 = 1e-2,
    /// Disjoint tail fraction of `tokens` held out strictly for validation early-stopping.
    val_frac: f64 = 0.2,
    /// Early-stop after this many consecutive non-improving validation steps (`0` disables).
    patience: u32 = 8,
    /// When `< 2.0` and `suh != null`, also tunes SmoothQuant `suh` (0 extra bytes if folded into norm).
    mean_bpw: f64 = 2.5,
};

pub const FrozenKlCalibResult = struct {
    init_kl: f64,
    final_kl: f64,
    init_val_kl: f64,
    best_val_kl: f64,
    best_step: u32,
    steps_run: u32,
    updated_suh: bool,
};

/// Zero-byte frozen-code scale + RMSNorm full-vocab logit-KL calibration.
/// Keeps every packed trellis word 100% frozen (`0` bytes added to `HI2BLOB7`)
/// while optimizing only existing `row_scale`, preceding `norm_w`, and
/// (when `mean_bpw < 2.0`) SmoothQuant `suh` via Adam against `KL(p_teacher || p_student)`.
pub fn calibrateScalesAndNormsKlFrozen(
    allocator: std.mem.Allocator,
    norm_w: []f32,
    row_scale: []f32,
    suh: ?[]f32,
    q_deq_unit: []const f32,
    x_raw: []const f32,
    teacher_logits: []const f32,
    tokens: usize,
    rows: usize,
    cols: usize,
    cfg: FrozenKlCalibConfig,
) !FrozenKlCalibResult {
    if (tokens == 0 or rows == 0 or cols == 0) return error.InvalidHi2V7Shape;
    if (norm_w.len != cols or row_scale.len != rows or
        q_deq_unit.len != rows * cols or x_raw.len != tokens * cols or
        teacher_logits.len != tokens * rows)
    {
        return error.LengthMismatch;
    }
    const tune_suh = (cfg.mean_bpw < 2.0 and suh != null);
    if (suh) |sv| {
        if (sv.len != cols) return error.LengthMismatch;
    }

    const lr = if (cfg.is_moe) cfg.lr_moe else cfg.lr_dense;
    const b1: f64 = 0.9;
    const b2: f64 = 0.999;
    const adam_eps: f64 = 1e-8;
    const n_val: usize = if (cfg.val_frac > 0.0 and tokens >= 5)
        @max(@as(usize, 1), @min(tokens - 1, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(tokens)) * cfg.val_frac)))))
    else
        0;
    const n_tr: usize = tokens - n_val;
    const inv_tr: f64 = 1.0 / @as(f64, @floatFromInt(n_tr));
    const inv_val: f64 = if (n_val > 0) 1.0 / @as(f64, @floatFromInt(n_val)) else inv_tr;

    const norm0 = try allocator.alloc(f32, cols);
    defer allocator.free(norm0);
    @memcpy(norm0, norm_w);
    const scale0 = try allocator.alloc(f32, rows);
    defer allocator.free(scale0);
    @memcpy(scale0, row_scale);
    const suh0 = if (tune_suh) try allocator.alloc(f32, cols) else null;
    defer if (suh0) |s| allocator.free(s);
    if (suh0) |s| @memcpy(s, suh.?);

    const best_norm = try allocator.alloc(f32, cols);
    defer allocator.free(best_norm);
    @memcpy(best_norm, norm_w);
    const best_scale = try allocator.alloc(f32, rows);
    defer allocator.free(best_scale);
    @memcpy(best_scale, row_scale);
    const best_suh = if (tune_suh) try allocator.alloc(f32, cols) else null;
    defer if (best_suh) |s| allocator.free(s);
    if (best_suh) |s| @memcpy(s, suh.?);

    // Precompute RMSNorm normalized activations `xn[t, c] = x_raw[t, c] / rms(x_raw[t])`.
    const xn = try allocator.alloc(f64, tokens * cols);
    defer allocator.free(xn);
    for (0..tokens) |t| {
        const xr = x_raw[t * cols ..][0..cols];
        var ss: f64 = 0.0;
        for (xr) |v| ss += @as(f64, v) * @as(f64, v);
        const inv_rms = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(cols)) + @as(f64, cfg.eps));
        for (0..cols) |c| xn[t * cols + c] = @as(f64, xr[c]) * inv_rms;
    }

    // Precompute teacher probabilities `p_teacher[t, r]` with log-sum-exp stability.
    const p_t = try allocator.alloc(f64, tokens * rows);
    defer allocator.free(p_t);
    const log_pt = try allocator.alloc(f64, tokens * rows);
    defer allocator.free(log_pt);
    for (0..tokens) |t| {
        const tl = teacher_logits[t * rows ..][0..rows];
        var mx: f64 = -std.math.inf(f64);
        for (tl) |v| mx = @max(mx, @as(f64, v));
        var s: f64 = 0.0;
        for (tl, 0..) |v, r| {
            const e = @exp(@as(f64, v) - mx);
            p_t[t * rows + r] = e;
            s += e;
        }
        const ls = @log(s);
        for (tl, 0..) |v, r| {
            p_t[t * rows + r] /= s;
            log_pt[t * rows + r] = (@as(f64, v) - mx) - ls;
        }
    }

    const g_rs = try allocator.alloc(f64, rows);
    defer allocator.free(g_rs);
    const m_rs = try allocator.alloc(f64, rows);
    defer allocator.free(m_rs);
    const v_rs = try allocator.alloc(f64, rows);
    defer allocator.free(v_rs);
    @memset(m_rs, 0.0);
    @memset(v_rs, 0.0);

    const g_nw = try allocator.alloc(f64, cols);
    defer allocator.free(g_nw);
    const m_nw = try allocator.alloc(f64, cols);
    defer allocator.free(m_nw);
    const v_nw = try allocator.alloc(f64, cols);
    defer allocator.free(v_nw);
    @memset(m_nw, 0.0);
    @memset(v_nw, 0.0);

    const g_suh = try allocator.alloc(f64, cols);
    defer allocator.free(g_suh);
    const m_suh = try allocator.alloc(f64, cols);
    defer allocator.free(m_suh);
    const v_suh = try allocator.alloc(f64, cols);
    defer allocator.free(v_suh);
    @memset(m_suh, 0.0);
    @memset(v_suh, 0.0);

    const s_logits = try allocator.alloc(f64, rows);
    defer allocator.free(s_logits);
    const p_s = try allocator.alloc(f64, rows);
    defer allocator.free(p_s);
    const u_dots = try allocator.alloc(f64, rows);
    defer allocator.free(u_dots);

    var init_kl: f64 = 0.0;
    var final_kl: f64 = 0.0;
    var init_val_kl: f64 = 0.0;
    var best_val_kl: f64 = std.math.inf(f64);
    var best_step: u32 = 0;
    var steps_run: u32 = 0;
    var stale_steps: u32 = 0;
    const total_evals: usize = @as(usize, cfg.steps) + 1;

    for (0..total_evals) |step| {
        @memset(g_rs, 0.0);
        @memset(g_nw, 0.0);
        if (tune_suh) @memset(g_suh, 0.0);
        var tr_kl_sum: f64 = 0.0;
        var val_kl_sum: f64 = 0.0;

        for (0..tokens) |t| {
            const is_val = (t >= n_tr);
            const xnr = xn[t * cols ..][0..cols];
            var mx: f64 = -std.math.inf(f64);
            for (0..rows) |r| {
                const qr = q_deq_unit[r * cols ..][0..cols];
                var dot: f64 = 0.0;
                for (0..cols) |c| {
                    const sc_c: f64 = if (suh) |sv| sv[c] else 1.0;
                    dot += qr[c] * xnr[c] * norm_w[c] * sc_c;
                }
                u_dots[r] = dot;
                const sl = dot * row_scale[r];
                s_logits[r] = sl;
                mx = @max(mx, sl);
            }
            var sum_e: f64 = 0.0;
            for (0..rows) |r| {
                const e = @exp(s_logits[r] - mx);
                p_s[r] = e;
                sum_e += e;
            }
            const lse = @log(sum_e);
            for (0..rows) |r| {
                p_s[r] /= sum_e;
                const pt = p_t[t * rows + r];
                if (pt > 0.0) {
                    const log_ps = (s_logits[r] - mx) - lse;
                    const kl_inc = pt * (log_pt[t * rows + r] - log_ps);
                    if (is_val) val_kl_sum += kl_inc else tr_kl_sum += kl_inc;
                }
                if (is_val) continue;
                const dlog = (p_s[r] - pt) * inv_tr;
                g_rs[r] += dlog * u_dots[r];
                const d_rs = dlog * row_scale[r];
                const qr = q_deq_unit[r * cols ..][0..cols];
                for (0..cols) |c| {
                    const sc_c: f64 = if (suh) |sv| sv[c] else 1.0;
                    g_nw[c] += d_rs * qr[c] * xnr[c] * sc_c;
                    if (tune_suh) g_suh[c] += d_rs * qr[c] * xnr[c] * norm_w[c];
                }
            }
        }
        const mean_tr_kl = tr_kl_sum * inv_tr;
        const mean_val_kl = if (n_val > 0) val_kl_sum * inv_val else mean_tr_kl;
        if (step == 0) {
            init_kl = mean_tr_kl;
            init_val_kl = mean_val_kl;
            best_val_kl = mean_val_kl;
            best_step = 0;
        } else if (mean_val_kl < best_val_kl - 1e-7) {
            best_val_kl = mean_val_kl;
            best_step = @intCast(step);
            stale_steps = 0;
            @memcpy(best_norm, norm_w);
            @memcpy(best_scale, row_scale);
            if (best_suh) |bs| @memcpy(bs, suh.?);
        } else {
            stale_steps += 1;
        }
        final_kl = mean_tr_kl;
        steps_run = @intCast(step);
        if (step == cfg.steps or (cfg.patience > 0 and stale_steps >= cfg.patience)) break;

        // Relative L2 trust-region penalty around PTQ parameters (`0.5 * l2_reg * ((p-p0)/p0)^2`).
        if (cfg.l2_reg > 0.0) {
            for (0..rows) |r| {
                const denom = @max(@as(f64, scale0[r]) * @as(f64, scale0[r]), 1e-12);
                g_rs[r] += cfg.l2_reg * (@as(f64, row_scale[r]) - @as(f64, scale0[r])) / denom;
            }
            for (0..cols) |c| {
                const denom = @max(@as(f64, norm0[c]) * @as(f64, norm0[c]), 1e-12);
                g_nw[c] += cfg.l2_reg * (@as(f64, norm_w[c]) - @as(f64, norm0[c])) / denom;
                if (tune_suh) {
                    const s0c = suh0.?[c];
                    const sdenom = @max(@as(f64, s0c) * @as(f64, s0c), 1e-12);
                    g_suh[c] += cfg.l2_reg * (@as(f64, suh.?[c]) - @as(f64, s0c)) / sdenom;
                }
            }
        }

        const s1: f64 = @floatFromInt(step + 1);
        const bc1 = 1.0 - std.math.pow(f64, b1, s1);
        const bc2 = 1.0 - std.math.pow(f64, b2, s1);
        for (0..rows) |r| {
            m_rs[r] = b1 * m_rs[r] + (1.0 - b1) * g_rs[r];
            v_rs[r] = b2 * v_rs[r] + (1.0 - b2) * g_rs[r] * g_rs[r];
            const upd = lr * (m_rs[r] / bc1) / (@sqrt(v_rs[r] / bc2) + adam_eps);
            const lo = @min(scale0[r] * 0.25, scale0[r] * 4.0);
            const hi = @max(scale0[r] * 0.25, scale0[r] * 4.0);
            row_scale[r] = @floatCast(std.math.clamp(@as(f64, row_scale[r]) - upd, @as(f64, lo), @as(f64, hi)));
        }
        for (0..cols) |c| {
            m_nw[c] = b1 * m_nw[c] + (1.0 - b1) * g_nw[c];
            v_nw[c] = b2 * v_nw[c] + (1.0 - b2) * g_nw[c] * g_nw[c];
            const upd = lr * (m_nw[c] / bc1) / (@sqrt(v_nw[c] / bc2) + adam_eps);
            const lo = @min(norm0[c] * 0.5, norm0[c] * 2.0);
            const hi = @max(norm0[c] * 0.5, norm0[c] * 2.0);
            norm_w[c] = @floatCast(std.math.clamp(@as(f64, norm_w[c]) - upd, @as(f64, lo), @as(f64, hi)));
        }
        if (tune_suh) {
            const sv = suh.?;
            const s0 = suh0.?;
            for (0..cols) |c| {
                m_suh[c] = b1 * m_suh[c] + (1.0 - b1) * g_suh[c];
                v_suh[c] = b2 * v_suh[c] + (1.0 - b2) * g_suh[c] * g_suh[c];
                const upd = lr * (m_suh[c] / bc1) / (@sqrt(v_suh[c] / bc2) + adam_eps);
                const lo = @min(s0[c] * 0.5, s0[c] * 2.0);
                const hi = @max(s0[c] * 0.5, s0[c] * 2.0);
                sv[c] = @floatCast(std.math.clamp(@as(f64, sv[c]) - upd, @as(f64, lo), @as(f64, hi)));
            }
        }
    }

    // Restore best validation checkpoint (guaranteed <= step 0 init_val_kl).
    @memcpy(norm_w, best_norm);
    @memcpy(row_scale, best_scale);
    if (best_suh) |bs| @memcpy(suh.?, bs);

    return .{
        .init_kl = init_kl,
        .final_kl = final_kl,
        .init_val_kl = init_val_kl,
        .best_val_kl = best_val_kl,
        .best_step = best_step,
        .steps_run = steps_run,
        .updated_suh = tune_suh,
    };
}

// NOTE: Unit tests below use deterministic PRNG fixtures strictly for math/codec
// parity verification (NOT for QAD, calibration, or parameter tuning). Real-model,
// real-corpus measurements live in `zig/tools/quantizer/eval_v7.zig`.
fn nextGaussian(prng: *std.Random.DefaultPrng) f32 {
    const r = prng.random();
    const u1_v = @max(r.float(f64), 1e-12);
    const u2_v = r.float(f64);
    return @floatCast(@sqrt(-2.0 * @log(u1_v)) * @cos(2.0 * std.math.pi * u2_v));
}

test "TrellisMX Mk2 / QTIP HI2 v7 beats unweighted v6.2 on Hessian proxy-output SQNR" {
    const alloc = std.testing.allocator;
    const rows: u32 = 32;
    const cols: u32 = 128;
    const n_samples: usize = 256;

    const w = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w);
    const x_samples = try alloc.alloc(f32, n_samples * cols);
    defer alloc.free(x_samples);
    const act_amax = try alloc.alloc(f32, cols);
    defer alloc.free(act_amax);
    @memset(act_amax, 0.0);

    var prng = std.Random.DefaultPrng.init(0x2026_1224);
    // Correlated activations with strong activation outliers on columns {3, 27, 65, 99}.
    const act_outlier_cols = [_]usize{ 3, 27, 65, 99 };
    var hs = try hess.Hessian.init(alloc, cols);
    defer hs.deinit(alloc);
    for (0..n_samples) |s| {
        const z0 = nextGaussian(&prng);
        const row = x_samples[s * cols ..][0..cols];
        for (0..cols) |c| {
            var v = 0.65 * z0 + 0.75 * nextGaussian(&prng);
            if (c >= 96) v *= 4.0;
            for (act_outlier_cols) |oc| {
                if (c == oc) v *= 18.0;
            }
            row[c] = v;
            act_amax[c] = @max(act_amax[c], @abs(v));
        }
        hs.addSample(row);
    }
    // Weight matrix with SwiGLU-like local burst and 50x-magnitude spike channels.
    const spike_cols = [_]usize{ 3, 41, 65, 111 };
    for (0..rows) |r| {
        for (0..cols) |c| {
            const burst: f32 = if (c >= 96) 6.0 else 0.5;
            w[r * cols + c] = nextGaussian(&prng) * burst;
        }
        for (spike_cols, 0..) |sc, si| {
            const sign: f32 = if (((r + si) & 1) == 0) 1.0 else -1.0;
            w[r * cols + sc] = sign * (50.0 + @as(f32, @floatFromInt(si)) * 5.0);
        }
    }

    // Baseline: unweighted HI2 v6.2 row-only (no smooth, no strip, no LDLQ, no D[k], B=128, static scale).
    var enc_v62 = try quantizeMatrixV7(alloc, .{
        .cid = 1,
        .rot_in = 128,
        .k_out = 0,
        .blk_k = 0,
        .hessian = null,
        .act_amax = null,
        .use_ldlq = false,
        .hessian_weighted = false,
        .beam_width = 128,
        .scale_grid_init = false,
        .scale_iters = 0,
    }, rows, cols, w);
    defer enc_v62.deinit(alloc);
    const dq_v62 = try dequantizeMatrixV7(alloc, enc_v62);
    defer alloc.free(dq_v62);
    const hm_v62 = try computeHessianProxyMetrics(w, dq_v62, hs.h, rows, cols);
    const wm_v62 = try computeErrorMetrics(w, dq_v62);

    // Strictly higher-bpw v6.2 baseline (u24_tri_f1_k2p75_d4, 2.75 code bpw).
    var enc_v62_hi = try quantizeMatrixV7(alloc, .{
        .cid = 5,
        .rot_in = 128,
        .k_out = 0,
        .blk_k = 0,
        .use_ldlq = false,
        .hessian_weighted = false,
        .beam_width = 128,
        .scale_grid_init = false,
        .scale_iters = 0,
    }, rows, cols, w);
    defer enc_v62_hi.deinit(alloc);
    const dq_v62_hi = try dequantizeMatrixV7(alloc, enc_v62_hi);
    defer alloc.free(dq_v62_hi);
    const hm_v62_hi = try computeHessianProxyMetrics(w, dq_v62_hi, hs.h, rows, cols);
    const wm_v62_hi = try computeErrorMetrics(w, dq_v62_hi);

    // Probe-gate u4 micro-exponents on the spike/burst matrix with Hessian.
    const v7_base = QuantizeOptionsV7{
        .cid = 1,
        .rot_in = 128,
        .k_out = 4,
        .hessian = hs.h,
        .act_amax = act_amax,
        .smooth_alpha = 0.5,
        .use_ldlq = true,
        .hessian_weighted = true,
        .beam_width = 256,
        .scale_grid_init = true,
        .scale_iters = 2,
    };
    const probe_spike = try probeMicroExpGain(alloc, v7_base, rows, cols, w);
    var v7_opts = v7_base;
    v7_opts.blk_k = probe_spike.selected_blk_k;

    var enc_v7 = try quantizeMatrixV7(alloc, v7_opts, rows, cols, w);
    defer enc_v7.deinit(alloc);
    const dq_v7 = try dequantizeMatrixV7(alloc, enc_v7);
    defer alloc.free(dq_v7);
    const hm_v7 = try computeHessianProxyMetrics(w, dq_v7, hs.h, rows, cols);
    const wm_v7 = try computeErrorMetrics(w, dq_v7);

    // Also validate Block-LDLQ + Hessian-weighted Viterbi on v7_mxfp_e2m1_k2 (strict OCP E2M1x2).
    var enc_mx = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_MXFP_E2M1_K2_CODE_ID,
        .rot_in = 128,
        .k_out = 4,
        .blk_k = probe_spike.selected_blk_k,
        .hessian = hs.h,
        .act_amax = act_amax,
        .smooth_alpha = 0.5,
        .use_ldlq = true,
        .hessian_weighted = true,
        .beam_width = 128,
        .scale_iters = 1,
    }, rows, cols, w);
    defer enc_mx.deinit(alloc);
    const dq_mx = try dequantizeMatrixV7(alloc, enc_mx);
    defer alloc.free(dq_mx);
    const hm_mx = try computeHessianProxyMetrics(w, dq_mx, hs.h, rows, cols);

    std.debug.print(
        "\n[HI2 v7 Hessian Proxy] u24_tri_k2    v6.2_base   : proxy_sqnr={d:.2} dB tr_err={e:.3} w_sqnr={d:.2} dB max_abs={d:.3} bpw={d:.3}\n" ++
            "[HI2 v7 Hessian Proxy] f1_k2p75_d4   v6.2_higher : proxy_sqnr={d:.2} dB tr_err={e:.3} w_sqnr={d:.2} dB max_abs={d:.3} bpw={d:.3}\n" ++
            "[HI2 v7 Hessian Proxy] u24_tri_k2    v7_k4_qtip  : proxy_sqnr={d:.2} dB tr_err={e:.3} w_sqnr={d:.2} dB max_abs={d:.3} bpw={d:.3} blk_k={d}\n" ++
            "[HI2 v7 Hessian Proxy] e2m1_k2       v7_k4_qtip  : proxy_sqnr={d:.2} dB tr_err={e:.3} bpw={d:.3}\n" ++
            "[HI2 v7 Probe Gate]    spike+burst  : blk0={d:.2} dB blk64={d:.2} dB blk32={d:.2} dB -> selected_blk_k={d}\n",
        .{
            hm_v62.proxy_sqnr_db,      hm_v62.tr_err,             wm_v62.sqnr_db,             wm_v62.max_abs,            try enc_v62.effectiveBpw(),
            hm_v62_hi.proxy_sqnr_db,   hm_v62_hi.tr_err,          wm_v62_hi.sqnr_db,          wm_v62_hi.max_abs,         try enc_v62_hi.effectiveBpw(),
            hm_v7.proxy_sqnr_db,       hm_v7.tr_err,              wm_v7.sqnr_db,              wm_v7.max_abs,             try enc_v7.effectiveBpw(),
            v7_opts.blk_k,             hm_mx.proxy_sqnr_db,       hm_mx.tr_err,               try enc_mx.effectiveBpw(), probe_spike.sqnr_blk0_db,
            probe_spike.sqnr_blk64_db, probe_spike.sqnr_blk32_db, probe_spike.selected_blk_k,
        },
    );

    try std.testing.expect(hm_v7.proxy_sqnr_db > hm_v62.proxy_sqnr_db + 10.0);
    try std.testing.expect(hm_v7.proxy_sqnr_db > hm_v62_hi.proxy_sqnr_db + 6.0);
    try std.testing.expect(hm_v7.tr_err < hm_v62.tr_err * 0.1);
    try std.testing.expect(hm_mx.proxy_sqnr_db > hm_v62.proxy_sqnr_db + 10.0);
}

test "exact equal-bpw Block-LDLQ + D[k]-weighted Viterbi beats unweighted v6.2 on correlated Hessian" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const w = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w);
    var hs = try hess.Hessian.init(alloc, cols);
    defer hs.deinit(alloc);
    var prng = std.Random.DefaultPrng.init(0x7777_9999);
    const x_row = try alloc.alloc(f32, cols);
    defer alloc.free(x_row);
    for (0..256) |_| {
        const z = nextGaussian(&prng);
        for (0..cols) |c| x_row[c] = 0.85 * z + 0.5 * nextGaussian(&prng);
        hs.addSample(x_row);
    }
    for (w) |*v| v.* = nextGaussian(&prng);

    var enc_base = try quantizeMatrixV7(alloc, .{
        .cid = 1,
        .k_out = 0,
        .blk_k = 0,
        .use_ldlq = false,
        .hessian_weighted = false,
        .beam_width = 128,
        .scale_grid_init = false,
        .scale_iters = 0,
    }, rows, cols, w);
    defer enc_base.deinit(alloc);
    const dq_base = try dequantizeMatrixV7(alloc, enc_base);
    defer alloc.free(dq_base);
    const hm_base = try computeHessianProxyMetrics(w, dq_base, hs.h, rows, cols);

    var enc_v7_it0 = try quantizeMatrixV7(alloc, .{
        .cid = 1,
        .k_out = 0,
        .blk_k = 0,
        .hessian = hs.h,
        .use_ldlq = true,
        .hessian_weighted = true,
        .beam_width = 256,
        .scale_grid_init = true,
        .scale_iters = 0,
    }, rows, cols, w);
    defer enc_v7_it0.deinit(alloc);
    const dq_v7_it0 = try dequantizeMatrixV7(alloc, enc_v7_it0);
    defer alloc.free(dq_v7_it0);
    const hm_v7_it0 = try computeHessianProxyMetrics(w, dq_v7_it0, hs.h, rows, cols);

    var enc_v7 = try quantizeMatrixV7(alloc, .{
        .cid = 1,
        .k_out = 0,
        .blk_k = 0,
        .hessian = hs.h,
        .use_ldlq = true,
        .hessian_weighted = true,
        .beam_width = 256,
        .scale_grid_init = true,
        .scale_iters = 2,
    }, rows, cols, w);
    defer enc_v7.deinit(alloc);
    const dq_v7 = try dequantizeMatrixV7(alloc, enc_v7);
    defer alloc.free(dq_v7);
    const hm_v7 = try computeHessianProxyMetrics(w, dq_v7, hs.h, rows, cols);

    std.debug.print(
        "[HI2 v7 Equal-BPW]     v6.2_base={d:.2} dB (bpw={d:.3}) vs v7_it0={d:.2} dB vs v7_ldlq_b256={d:.2} dB (bpw={d:.3})\n",
        .{ hm_base.proxy_sqnr_db, try enc_base.effectiveBpw(), hm_v7_it0.proxy_sqnr_db, hm_v7.proxy_sqnr_db, try enc_v7.effectiveBpw() },
    );
    try std.testing.expectApproxEqAbs(try enc_base.effectiveBpw(), try enc_v7.effectiveBpw(), 1e-12);
    try std.testing.expect(hm_v7.proxy_sqnr_db > hm_base.proxy_sqnr_db);
    try std.testing.expect(hm_v7.proxy_sqnr_db >= hm_v7_it0.proxy_sqnr_db - 1e-9);
}

test "probeMicroExpGain disables blk_k on clean Gaussian and enables on multi-block burst" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 256;
    const w_gauss = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w_gauss);
    const w_burst = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w_burst);
    var prng = std.Random.DefaultPrng.init(0xCAFE_BABE);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const g = nextGaussian(&prng);
            w_gauss[r * cols + c] = g;
            // 16x energy burst localized to second FWHT-128 block [128..256).
            w_burst[r * cols + c] = if (c >= 128) g * 16.0 else g * 0.5;
        }
    }
    const base = QuantizeOptionsV7{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .k_out = 0,
        .use_ldlq = false,
        .hessian_weighted = false,
        .scale_iters = 1,
    };
    const p_gauss = try probeMicroExpGain(alloc, base, rows, cols, w_gauss);
    const p_burst = try probeMicroExpGain(alloc, base, rows, cols, w_burst);
    std.debug.print(
        "[HI2 v7 Probe Gate]    clean-gauss  : blk0={d:.2} dB blk64={d:.2} dB blk32={d:.2} dB -> selected_blk_k={d}\n" ++
            "[HI2 v7 Probe Gate]    multi-burst  : blk0={d:.2} dB blk64={d:.2} dB blk32={d:.2} dB -> selected_blk_k={d}\n",
        .{
            p_gauss.sqnr_blk0_db, p_gauss.sqnr_blk64_db, p_gauss.sqnr_blk32_db, p_gauss.selected_blk_k,
            p_burst.sqnr_blk0_db, p_burst.sqnr_blk64_db, p_burst.sqnr_blk32_db, p_burst.selected_blk_k,
        },
    );
    try std.testing.expectEqual(@as(u32, 0), p_gauss.selected_blk_k);
    try std.testing.expect(p_burst.selected_blk_k == 64 or p_burst.selected_blk_k == 32);
}

test "exact round-trip parity for v7_w4nl_perm, v7_mxfp_e2m1_k2/k3, and v7_draft_u2" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const mat = try alloc.alloc(f32, rows * cols);
    defer alloc.free(mat);
    var prng = std.Random.DefaultPrng.init(0x55AA_1234);
    for (mat) |*v| v.* = nextGaussian(&prng);

    // v7_w4nl_perm
    var enc_w4 = try quantizeMatrixV7(alloc, .{ .cid = v7.V7_W4NL_PERM_CODE_ID, .blk_k = 32, .scale_iters = 1 }, rows, cols, mat);
    defer enc_w4.deinit(alloc);
    const dec_w4 = try dequantizeMatrixV7(alloc, enc_w4);
    defer alloc.free(dec_w4);
    try std.testing.expect((try computeErrorMetrics(mat, dec_w4)).sqnr_db > 15.0);

    // v7_mxfp_e2m1_k2 & k3 + strict OCP E2M1x2 alphabet check
    inline for (.{ .{ v7.V7_MXFP_E2M1_K2_CODE_ID, @as(u16, 128) }, .{ v7.V7_MXFP_E2M1_K3_CODE_ID, @as(u16, 16) } }) |pair| {
        const cid = pair[0];
        const bw = pair[1];
        var enc_mx = try quantizeMatrixV7(alloc, .{ .cid = cid, .beam_width = bw, .scale_iters = 0 }, rows, cols, mat);
        defer enc_mx.deinit(alloc);
        const spec = try v7.codeSpecV7(cid);
        var tile_i8: [v7.TILE_ELEMS_V7]i8 = undefined;
        const n_tiles = enc_mx.codes.len / spec.n_words;
        for (0..n_tiles) |ti| {
            try v7.decodeTileV7(cid, enc_mx.codes[ti * spec.n_words ..][0..spec.n_words], null, null, null, true, &tile_i8);
            for (tile_i8) |q| try std.testing.expect(v7.isValidOcpE2m1X2(q));
        }
        const dec_mx = try dequantizeMatrixV7(alloc, enc_mx);
        defer alloc.free(dec_mx);
        try std.testing.expect((try computeErrorMetrics(mat, dec_mx)).sqnr_db > 6.0);
    }

    // v7_draft_u2 (asymmetric group-128)
    var enc_d2 = try quantizeMatrixV7(alloc, .{ .cid = v7.V7_DRAFT_U2_CODE_ID }, rows, cols, mat);
    defer enc_d2.deinit(alloc);
    const dec_d2 = try dequantizeMatrixV7(alloc, enc_d2);
    defer alloc.free(dec_d2);
    try std.testing.expect((try computeErrorMetrics(mat, dec_d2)).sqnr_db > 4.0);
}

test "V7_DRAFT_U2_CODE_ID preserves rot_out=128 and round-trips in unrotated row basis" {
    const alloc = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const mat = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(mat);
    var prng = std.Random.DefaultPrng.init(0xD4AF_7128);
    const rng = prng.random();
    for (mat) |*v| v.* = rng.floatNorm(f32) * 0.5;

    var enc = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_DRAFT_U2_CODE_ID,
        .rot_in = 128,
        .rot_out = 128,
        .k_out = 0,
        .blk_k = 0,
    }, rows, cols, mat);
    defer enc.deinit(alloc);
    try std.testing.expectEqual(@as(u16, 128), enc.rot_out);

    const dec = try dequantizeMatrixV7(alloc, enc);
    defer alloc.free(dec);
    try std.testing.expect((try computeErrorMetrics(mat, dec)).sqnr_db > 4.0);
}

test "OUTER_SVH (rot_out=128) rotates h_out_diag to exact block mean and rejects h_out_block" {
    const alloc = std.testing.allocator;
    const rows: u32 = 256;
    const cols: u32 = 128;
    const mat = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(mat);
    var prng = std.Random.DefaultPrng.init(0x5F4B_1280);
    const rng = prng.random();
    for (mat) |*v| v.* = rng.floatNorm(f32) * 0.4;

    const ho_skew = try alloc.alloc(f64, rows);
    defer alloc.free(ho_skew);
    const ho_mean = try alloc.alloc(f64, rows);
    defer alloc.free(ho_mean);
    for (0..rows) |r| ho_skew[r] = if (r == 0) 1280.0 else if (r < 128) 1.0 else 0.1;
    const mean0 = (1280.0 + 127.0) / 128.0;
    for (0..128) |r| ho_mean[r] = mean0;
    for (128..256) |r| ho_mean[r] = 0.1;

    var e_skew = try quantizeMatrixV7(alloc, .{
        .cid = 6,
        .rot_in = 128,
        .rot_out = 128,
        .k_out = 0,
        .h_out_diag = ho_skew,
        .scale_iters = 0,
    }, rows, cols, mat);
    defer e_skew.deinit(alloc);
    var e_mean = try quantizeMatrixV7(alloc, .{
        .cid = 6,
        .rot_in = 128,
        .rot_out = 128,
        .k_out = 0,
        .h_out_diag = ho_mean,
        .scale_iters = 0,
    }, rows, cols, mat);
    defer e_mean.deinit(alloc);
    try std.testing.expectEqualSlices(u32, e_mean.codes, e_skew.codes);
    try std.testing.expectEqualSlices(f32, e_mean.row_scale, e_skew.row_scale);

    // Reject h_out_block combined with rot_out=128 (cross-block coupling).
    const hob = try alloc.alloc(f64, (rows / 16) * 16 * 16);
    defer alloc.free(hob);
    @memset(hob, 0.0);
    for (0..rows / 16) |bi| {
        for (0..16) |i| hob[bi * 256 + i * 16 + i] = 1.0;
    }
    try std.testing.expectError(error.InvalidFisherShape, quantizeMatrixV7(alloc, .{
        .cid = 6,
        .rot_in = 128,
        .rot_out = 128,
        .k_out = 0,
        .h_out_block = hob,
        .h_out_block_size = 16,
    }, rows, cols, mat));
}

test "allocateRatesKnapsack honors mean bpw, routing cap, and plain8 outlier promotion" {
    const alloc = std.testing.allocator;
    const curve_high = [_]RatePoint{
        .{ .code_id = 1, .bpw = 2.0, .hessian_loss = 100.0 },
        .{ .code_id = 2, .bpw = 2.5, .hessian_loss = 40.0 },
        .{ .code_id = 6, .bpw = 3.0, .hessian_loss = 20.0 },
        .{ .code_id = 23, .bpw = 8.0, .hessian_loss = 0.5 },
    };
    const curve_low = [_]RatePoint{
        .{ .code_id = 1, .bpw = 2.0, .hessian_loss = 10.0 },
        .{ .code_id = 2, .bpw = 2.5, .hessian_loss = 8.0 },
        .{ .code_id = 6, .bpw = 3.0, .hessian_loss = 6.5 },
        .{ .code_id = 23, .bpw = 8.0, .hessian_loss = 0.1 },
    };
    const experts = [_]ExpertRateCurve{
        .{ .expert_id = 0, .routing_weight = 0.40, .outlier_score = 100.0, .points = &curve_high },
        .{ .expert_id = 1, .routing_weight = 0.30, .outlier_score = 10.0, .points = &curve_high },
        .{ .expert_id = 2, .routing_weight = 0.20, .outlier_score = 5.0, .points = &curve_low },
        .{ .expert_id = 3, .routing_weight = 0.10, .outlier_score = 1.0, .points = &curve_low },
    };
    var res = try allocateRatesKnapsack(alloc, &experts, 3.75, 4.65, 0.25);
    defer res.deinit(alloc);
    try std.testing.expectEqual(@as(usize, 1), res.n_plain8_promoted);
    try std.testing.expectEqual(@as(u8, 23), res.chosen_cid[0]);
    try std.testing.expectEqual(@as(u8, 2), res.chosen_cid[1]); // 2.5 bpw (3.0 blocked by routing cap 4.65)
    try std.testing.expectEqual(@as(u8, 2), res.chosen_cid[2]); // fills remaining mean + routing budget
    try std.testing.expectEqual(@as(u8, 1), res.chosen_cid[3]);
    try std.testing.expect(res.mean_bpw <= 3.75 + 1e-9);
    try std.testing.expect(res.routing_weighted_bpw <= 4.65 + 1e-9);

    // Mandatory plain8 promotion pushes mean to 3.50 and routing-weighted bpw to 4.40;
    // reject infeasible caps instead of silently returning an over-budget plan.
    try std.testing.expectError(error.MeanBpwBudgetExceeded, allocateRatesKnapsack(alloc, &experts, 3.00, 5.00, 0.25));
    try std.testing.expectError(error.RoutingBpwBudgetExceeded, allocateRatesKnapsack(alloc, &experts, 4.00, 4.30, 0.25));
}

test "rotateHessianFwht preserves quadratic form tr(W H W^T)" {
    const alloc = std.testing.allocator;
    const k: u32 = 128;
    var prng = std.Random.DefaultPrng.init(0x1337);
    const a = try alloc.alloc(f64, k * k);
    defer alloc.free(a);
    const h = try alloc.alloc(f64, k * k);
    defer alloc.free(h);
    const w = try alloc.alloc(f64, k);
    defer alloc.free(w);
    for (0..k) |i| {
        w[i] = nextGaussian(&prng);
        for (0..k) |j| a[i * k + j] = nextGaussian(&prng) * 0.1;
    }
    for (0..k) |i| {
        for (0..k) |j| {
            var s: f64 = 0.0;
            for (0..k) |t| s += a[t * k + i] * a[t * k + j];
            h[i * k + j] = s;
        }
    }
    const h_rot = try rotateHessianFwht(alloc, h, k, 128);
    defer alloc.free(h_rot);
    const w_rot = try alloc.alloc(f64, k);
    defer alloc.free(w_rot);
    @memcpy(w_rot, w);
    forwardFwhtRows(w_rot, 1, k, 128);

    var q_orig: f64 = 0.0;
    var q_rot: f64 = 0.0;
    for (0..k) |i| {
        for (0..k) |j| {
            q_orig += w[i] * h[i * k + j] * w[j];
            q_rot += w_rot[i] * h_rot[i * k + j] * w_rot[j];
        }
    }
    try std.testing.expectApproxEqRel(q_orig, q_rot, 1e-9);
}

test "act-order diagonal Hessian ranking and negative validation cases" {
    const alloc = std.testing.allocator;
    const perm = try actOrderPermFromDiagHessian(alloc, &.{ 1.0, 9.0, 3.0, 9.0, 0.5 });
    defer alloc.free(perm);
    try std.testing.expectEqualSlices(usize, &.{ 1, 3, 2, 0, 4 }, perm);
    try std.testing.expectError(error.InvalidHessianShape, actOrderPermFromDiagHessian(alloc, &.{ 1.0, -0.1 }));

    const tiny: [16 * 128]f32 = @splat(0.1);
    try std.testing.expectError(error.RemovedPlainCodec, quantizeMatrixV7(alloc, .{ .cid = 22 }, 16, 128, &tiny));
    try std.testing.expectError(error.RemovedPlainCodec, quantizeMatrixV7(alloc, .{ .cid = 32 }, 16, 128, &tiny));
    try std.testing.expectError(error.UnknownHi2V7CodeId, quantizeMatrixV7(alloc, .{ .cid = 99 }, 16, 128, &tiny));
    try std.testing.expectError(error.InvalidMicroExpBlockSize, quantizeMatrixV7(alloc, .{ .cid = v7.V7_DRAFT_U2_CODE_ID, .blk_k = 64 }, 16, 128, &tiny));
    try std.testing.expectError(error.InvalidMicroExpBlockSize, quantizeMatrixV7(alloc, .{ .cid = 1, .blk_k = 16 }, 16, 128, &tiny));
    try std.testing.expectError(error.InvalidBeamWidth, quantizeMatrixV7(alloc, .{ .cid = 1, .beam_width = 1024 }, 16, 128, &tiny));
}

test "KFC primitives: sensitive projection policy, dead-neuron nullspace, two-sided Fisher, frozen-code KL calib" {
    const alloc = std.testing.allocator;

    // 1. Sensitive projection / MTP protection policy.
    try std.testing.expectEqual(TensorProtectionClass.protected_high_prec, classifyTensorSensitivity("model.mtp_linear.weight"));
    try std.testing.expectEqual(TensorProtectionClass.protected_high_prec, classifyTensorSensitivity("model.fc_hidden.weight"));
    try std.testing.expectEqual(TensorProtectionClass.protected_high_prec, classifyTensorSensitivity("model.fc_embedding.weight"));
    try std.testing.expectEqual(TensorProtectionClass.protected_high_prec, classifyTensorSensitivity("layers.4.attn.indexer.wq.weight"));
    try std.testing.expectEqual(TensorProtectionClass.mtp_trunk, classifyTensorSensitivity("mtp_layers.0.ffn.w1.weight"));
    try std.testing.expectEqual(TensorProtectionClass.standard, classifyTensorSensitivity("model.layers.0.feed_forward.w2.weight"));
    try std.testing.expectEqual(@as(u8, v6.PLAIN8_CODE_ID), try recommendedCodecForTensor("model.mtp_linear.weight", 1));
    try std.testing.expectEqual(@as(u8, v7.V7_MXFP_E2M1_K2_CODE_ID), try recommendedCodecForTensor("mtp_layers.0.ffn.w1.weight", 2));
    try std.testing.expectEqual(@as(u8, 2), try recommendedCodecForTensor("model.layers.0.feed_forward.w2.weight", 2));

    // 2. Two-sided Kronecker-Fisher + dead-neuron nullspace harvesting (math fixture only).
    const rows: u32 = 16;
    const cols: u32 = 128;
    var prng = std.Random.DefaultPrng.init(0x20261225);
    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    for (0..rows) |r| {
        for (0..cols) |c| {
            w[r * cols + c] = if (r == 3) 0.0 else nextGaussian(&prng) * 0.5;
        }
    }
    const h_in = try alloc.alloc(f64, @as(usize, cols) * cols);
    defer alloc.free(h_in);
    @memset(h_in, 0.0);
    for (0..cols) |i| h_in[i * cols + i] = 1.0 + @as(f64, @floatFromInt(i % 4)) * 2.0;
    const act_rms = try alloc.alloc(f64, cols);
    defer alloc.free(act_rms);
    @memset(act_rms, 1.0);
    act_rms[7] = 1e-6; // dead input neuron (< 1e-4)

    var h_out_blk: [16 * 16]f64 = @splat(0.0);
    var h_out_diag: [16]f64 = undefined;
    for (0..16) |r| {
        h_out_diag[r] = if (r == 3) 0.0 else 1.0 + @as(f64, @floatFromInt(r));
        h_out_blk[r * 16 + r] = h_out_diag[r];
        if (r + 1 < 16 and r != 2 and r != 3) {
            h_out_blk[r * 16 + (r + 1)] = 0.25;
            h_out_blk[(r + 1) * 16 + r] = 0.25;
        }
    }
    var enc_kfc = try quantizeMatrixV7(alloc, .{
        .cid = 1,
        .hessian = h_in,
        .h_out_diag = &h_out_diag,
        .h_out_block = &h_out_blk,
        .h_out_block_size = 16,
        .act_rms = act_rms,
        .dead_neuron_rms_thresh = 1e-4,
        .scale_iters = 1,
    }, rows, cols, w);
    defer enc_kfc.deinit(alloc);
    try std.testing.expectEqual(@as(f32, 0.0), enc_kfc.row_scale[3]);
    const dq_kfc = try dequantizeMatrixV7(alloc, enc_kfc);
    defer alloc.free(dq_kfc);
    for (0..cols) |c| try std.testing.expectEqual(@as(f64, 0.0), dq_kfc[3 * cols + c]);

    const rp = try buildRatePointFromTwoSidedFisher(alloc, 1, try enc_kfc.effectiveBpw(), w, dq_kfc, h_in, &h_out_diag, rows, cols);
    try std.testing.expect(rp.hessian_loss > 0.0 and std.math.isFinite(rp.hessian_loss));

    // 3. Zero-byte frozen-code scale + RMSNorm KL calibration strictly lowers KL (0 bytes added).
    const tok: usize = 8;
    const v_rows: usize = 8;
    const k_cols: usize = 16;
    const q_unit = try alloc.alloc(f32, v_rows * k_cols);
    defer alloc.free(q_unit);
    const x_raw = try alloc.alloc(f32, tok * k_cols);
    defer alloc.free(x_raw);
    const t_logits = try alloc.alloc(f32, tok * v_rows);
    defer alloc.free(t_logits);
    const norm_w = try alloc.alloc(f32, k_cols);
    defer alloc.free(norm_w);
    const r_scale = try alloc.alloc(f32, v_rows);
    defer alloc.free(r_scale);
    const suh = try alloc.alloc(f32, k_cols);
    defer alloc.free(suh);
    for (q_unit) |*x| x.* = nextGaussian(&prng) * 0.5;
    for (x_raw) |*x| x.* = nextGaussian(&prng);
    @memset(norm_w, 1.0);
    @memset(r_scale, 0.6); // intentionally mis-scaled student
    @memset(suh, 1.0);
    for (0..tok) |t| {
        var ss: f64 = 0.0;
        for (0..k_cols) |c| ss += @as(f64, x_raw[t * k_cols + c]) * @as(f64, x_raw[t * k_cols + c]);
        const inv_rms = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(k_cols)) + 1e-5);
        for (0..v_rows) |r| {
            var d: f64 = 0.0;
            for (0..k_cols) |c| d += q_unit[r * k_cols + c] * x_raw[t * k_cols + c] * inv_rms * 1.15;
            t_logits[t * v_rows + r] = @floatCast(d * 1.1);
        }
    }
    const kl_res = try calibrateScalesAndNormsKlFrozen(
        alloc,
        norm_w,
        r_scale,
        suh,
        q_unit,
        x_raw,
        t_logits,
        tok,
        v_rows,
        k_cols,
        .{ .steps = 40, .lr_dense = 5e-2, .l2_reg = 1e-3, .mean_bpw = 1.75 },
    );
    try std.testing.expect(kl_res.updated_suh);
    try std.testing.expect(kl_res.final_kl < kl_res.init_kl * 0.25);
    try std.testing.expect(kl_res.best_val_kl <= kl_res.init_val_kl + 1e-9);

    // Trust-region + disjoint validation early-stopping: on an already-optimal
    // checkpoint, parameters stay intact and best_val_kl never exceeds init_val_kl.
    const norm_opt = try alloc.alloc(f32, k_cols);
    defer alloc.free(norm_opt);
    @memset(norm_opt, 1.0);
    const scale_opt = try alloc.alloc(f32, v_rows);
    defer alloc.free(scale_opt);
    @memset(scale_opt, 1.0);
    for (0..tok) |t| {
        var ss: f64 = 0.0;
        for (0..k_cols) |c| ss += @as(f64, x_raw[t * k_cols + c]) * @as(f64, x_raw[t * k_cols + c]);
        const inv_rms = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(k_cols)) + 1e-5);
        for (0..v_rows) |r| {
            var d: f64 = 0.0;
            for (0..k_cols) |c| d += q_unit[r * k_cols + c] * x_raw[t * k_cols + c] * inv_rms;
            t_logits[t * v_rows + r] = @floatCast(d);
        }
    }
    const kl_opt = try calibrateScalesAndNormsKlFrozen(alloc, norm_opt, scale_opt, null, q_unit, x_raw, t_logits, tok, v_rows, k_cols, .{ .steps = 20, .lr_dense = 5e-2, .l2_reg = 1e-2, .patience = 4 });
    try std.testing.expectEqual(@as(u32, 0), kl_opt.best_step);
    try std.testing.expect(kl_opt.best_val_kl <= kl_opt.init_val_kl + 1e-12);
    for (scale_opt) |s| try std.testing.expectEqual(@as(f32, 1.0), s);

    // 4. Verify runEncodePass includes h_out_block LDL pivots when h_out_diag is omitted.
    const spec_w4 = try v7.codeSpecV7(v7.V7_W4NL_PERM_CODE_ID);
    const blk_elems: usize = 16 * 128;
    const work_f64 = try alloc.alloc(f64, blk_elems);
    defer alloc.free(work_f64);
    for (0..16) |r| {
        const val: f64 = if (r == 5) 1.37 else 0.0;
        for (0..128) |c| work_f64[r * 128 + c] = val;
    }
    var hob_unif: [16 * 16]f64 = @splat(0.0);
    var hob_nonunif: [16 * 16]f64 = @splat(0.0);
    for (0..16) |r| {
        hob_unif[r * 16 + r] = 1.0;
        hob_nonunif[r * 16 + r] = if (r == 5) 100.0 else 1.0;
    }
    var ldl_unif = [_]hess.LdlFactor{try hess.blockLdlFactor(alloc, &hob_unif, 16, 0.01)};
    defer ldl_unif[0].deinit(alloc);
    var ldl_nonunif = [_]hess.LdlFactor{try hess.blockLdlFactor(alloc, &hob_nonunif, 16, 0.01)};
    defer ldl_nonunif[0].deinit(alloc);
    const ones_r: [16]f64 = @splat(1.0);
    const ones_c: [128]f64 = @splat(1.0);
    const rs_r: [16]f32 = @splat(0.01);
    const no_dead: [16]bool = @splat(false);
    const no_exp: [0]u8 = .{};
    const c_out = try alloc.alloc(u32, 8 * spec_w4.n_words);
    defer alloc.free(c_out);
    const q_out = try alloc.alloc(i8, blk_elems);
    defer alloc.free(q_out);
    const score_unif = try runEncodePass(alloc, spec_w4, work_f64, 16, 128, 128, 0, &no_exp, &rs_r, &ones_c, &ones_r, &ones_r, &no_dead, null, null, &ldl_unif, null, 128, v7.DEFAULT_W4NL_LUT, null, null, true, c_out, q_out, null, null);
    const score_nonunif = try runEncodePass(alloc, spec_w4, work_f64, 16, 128, 128, 0, &no_exp, &rs_r, &ones_c, &ones_r, &ones_r, &no_dead, null, null, &ldl_nonunif, null, 128, v7.DEFAULT_W4NL_LUT, null, null, true, c_out, q_out, null, null);
    try std.testing.expect(score_unif > 0.0);
    try std.testing.expect(score_nonunif > score_unif * 50.0);

    // 5. Verify non-diagonal h_out_block with differing pivots applies exact unscaled
    // `L_out[i, r] * E_prev[i]` feedback (ignoring differing `row_prescale` values).
    var hob_corr: [16 * 16]f64 = @splat(0.0);
    for (0..16) |r| hob_corr[r * 16 + r] = if (r == 5) 100.0 else 1.0;
    hob_corr[5 * 16 + 4] = 4.0;
    hob_corr[4 * 16 + 5] = 4.0;
    var ldl_corr = [_]hess.LdlFactor{try hess.blockLdlFactor(alloc, &hob_corr, 16, 0.01)};
    defer ldl_corr[0].deinit(alloc);
    try std.testing.expect(@abs(ldl_corr[0].l[5 * 16 + 4]) > 1.0);
    try std.testing.expect(ldl_corr[0].d[5] > ldl_corr[0].d[4] * 10.0);

    const zero_work = try alloc.alloc(f64, blk_elems);
    defer alloc.free(zero_work);
    @memset(zero_work, 0.0);
    const prev_err = try alloc.alloc(f64, blk_elems);
    defer alloc.free(prev_err);
    @memset(prev_err, 0.0);
    for (0..128) |c| prev_err[5 * 128 + c] = 0.25;
    const w_eff_out = try alloc.alloc(f64, blk_elems);
    defer alloc.free(w_eff_out);
    var skew_ps: [16]f64 = @splat(1.0);
    skew_ps[4] = 0.25;
    skew_ps[5] = 4.0;
    _ = try runEncodePass(alloc, spec_w4, zero_work, 16, 128, 128, 0, &no_exp, &rs_r, &ones_c, &ones_r, &skew_ps, &no_dead, null, null, &ldl_corr, prev_err, 128, v7.DEFAULT_W4NL_LUT, null, null, true, c_out, q_out, w_eff_out, null);
    const want_r4 = ldl_corr[0].l[5 * 16 + 4] * 0.25;
    for (0..128) |c| {
        try std.testing.expectApproxEqAbs(want_r4, w_eff_out[4 * 128 + c], 1e-12);
    }

    // 6. Verify v7_draft_u2 zeros dead rows (including non-zero weights killed by h_out_diag == 0).
    const w_d2 = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w_d2);
    @memcpy(w_d2, w);
    for (0..cols) |c| w_d2[3 * cols + c] = 1.25; // nonzero weight, dead via h_out_diag[3] == 0
    var enc_d2_dead = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_DRAFT_U2_CODE_ID,
        .h_out_diag = &h_out_diag,
        .dead_neuron_rms_thresh = 1e-4,
    }, rows, cols, w_d2);
    defer enc_d2_dead.deinit(alloc);
    try std.testing.expectEqual(@as(f32, 0.0), enc_d2_dead.row_scale[3]);
    const dq_d2_dead = try dequantizeMatrixV7(alloc, enc_d2_dead);
    defer alloc.free(dq_d2_dead);
    for (0..cols) |c| try std.testing.expectEqual(@as(f64, 0.0), dq_d2_dead[3 * cols + c]);
}

test "harvested dead-input directions stay excluded from damped LDLQ and weighted-scale objectives" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const dead_idx = [_]usize{ 7, 19 };
    const damp: f64 = 0.05;

    var prng = std.Random.DefaultPrng.init(0xDEAD_C015);
    const a = try alloc.alloc(f64, @as(usize, cols) * cols);
    defer alloc.free(a);
    const hs = try alloc.alloc(f64, @as(usize, cols) * cols);
    defer alloc.free(hs);
    for (0..cols) |i| {
        for (0..cols) |j| a[i * cols + j] = nextGaussian(&prng) * 0.1;
    }
    for (0..cols) |i| {
        for (0..cols) |j| {
            var s: f64 = if (i == j) 1.0 else 0.0;
            for (0..cols) |t| s += a[t * cols + i] * a[t * cols + j];
            hs[i * cols + j] = s;
        }
    }
    const hs_orig = try alloc.dupe(f64, hs);
    defer alloc.free(hs_orig);

    const act_rms = try alloc.alloc(f64, cols);
    defer alloc.free(act_rms);
    @memset(act_rms, 1.0);
    const dead_mask = try alloc.alloc(bool, cols);
    defer alloc.free(dead_mask);
    for (dead_idx) |di| act_rms[di] = 1e-6;
    try std.testing.expectEqual(@as(usize, dead_idx.len), hess.detectDeadNeurons(act_rms, 1e-4, dead_mask));
    try std.testing.expectEqual(@as(usize, dead_idx.len), hess.harvestDeadNeuronNullspace(hs, cols, dead_mask));

    var lf = try factorHessianFwhtWithNullspace(alloc, hs, dead_mask, cols, 128, damp);
    defer lf.deinit(alloc);

    var n_zero_pivots: usize = 0;
    for (lf.d) |dv| {
        try std.testing.expect(std.math.isFinite(dv) and dv >= 0.0);
        if (dv == 0.0) n_zero_pivots += 1;
    }
    try std.testing.expectEqual(dead_idx.len, n_zero_pivots);

    // 1. Dead directions in rotated space receive zero energy (not re-weighted by damping).
    const e_rot = try alloc.alloc(f64, cols);
    defer alloc.free(e_rot);
    for (dead_idx) |di| {
        @memset(e_rot, 0.0);
        e_rot[di] = 1.0;
        forwardFwhtRows(e_rot, 1, cols, 128);
        var quad: f64 = 0.0;
        for (0..cols) |t| {
            if (lf.d[t] == 0.0) continue;
            var dot: f64 = 0.0;
            for (0..cols) |i| dot += lf.l[i * cols + t] * e_rot[i];
            quad += lf.d[t] * dot * dot;
        }
        try std.testing.expect(quad < 1e-9);
    }

    // 2. Live subspace matches exact unrotated live submatrix + live-only damping.
    var live_diag_sum: f64 = 0.0;
    var live_count: usize = 0;
    for (0..cols) |i| {
        if (!dead_mask[i]) {
            live_diag_sum += hs[i * cols + i];
            live_count += 1;
        }
    }
    const d_live = damp * (live_diag_sum / @as(f64, @floatFromInt(live_count)));
    const x_live = try alloc.alloc(f64, cols);
    defer alloc.free(x_live);
    for (0..cols) |i| x_live[i] = if (dead_mask[i]) 0.0 else nextGaussian(&prng);
    var expected_live: f64 = 0.0;
    for (0..cols) |i| {
        if (dead_mask[i]) continue;
        for (0..cols) |j| {
            if (dead_mask[j]) continue;
            const hij = hs[i * cols + j] + (if (i == j) d_live else @as(f64, 0.0));
            expected_live += x_live[i] * hij * x_live[j];
        }
    }
    forwardFwhtRows(x_live, 1, cols, 128);
    var actual_live: f64 = 0.0;
    for (0..cols) |t| {
        var dot: f64 = 0.0;
        for (0..cols) |i| dot += lf.l[i * cols + t] * x_live[i];
        actual_live += lf.d[t] * dot * dot;
    }
    try std.testing.expectApproxEqRel(expected_live, actual_live, 1e-9);

    // 3. Perturbing a matrix strictly along dead input columns leaves the damped
    //    LDLQ and weighted-scale objective score unchanged (no NaN, unpenalized error).
    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    const w_pert = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w_pert);
    for (w) |*x| x.* = nextGaussian(&prng) * 0.5;
    @memcpy(w_pert, w);
    for (0..rows) |r| {
        for (dead_idx) |di| w_pert[r * cols + di] += 25.0;
    }
    const w_rot = try alloc.alloc(f64, @as(usize, rows) * cols);
    defer alloc.free(w_rot);
    const wp_rot = try alloc.alloc(f64, @as(usize, rows) * cols);
    defer alloc.free(wp_rot);
    for (w, 0..) |x, i| w_rot[i] = x;
    for (w_pert, 0..) |x, i| wp_rot[i] = x;
    forwardFwhtRows(w_rot, rows, cols, 128);
    forwardFwhtRows(wp_rot, rows, cols, 128);
    var diff_quad: f64 = 0.0;
    for (0..rows) |r| {
        for (0..cols) |t| {
            var dot: f64 = 0.0;
            for (0..cols) |i| dot += lf.l[i * cols + t] * (wp_rot[r * cols + i] - w_rot[r * cols + i]);
            diff_quad += lf.d[t] * dot * dot;
        }
    }
    try std.testing.expect(diff_quad < 1e-9);

    // 4. End-to-end quantizeMatrixV7 with partial and all-dead input columns yields finite outputs.
    var enc_part = try quantizeMatrixV7(alloc, .{
        .cid = 1,
        .hessian = hs_orig,
        .act_rms = act_rms,
        .dead_neuron_rms_thresh = 1e-4,
        .damp = damp,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 1,
    }, rows, cols, w);
    defer enc_part.deinit(alloc);
    for (enc_part.row_scale) |s| try std.testing.expect(std.math.isFinite(s) and s >= 0.0);
    const dq_part = try dequantizeMatrixV7(alloc, enc_part);
    defer alloc.free(dq_part);
    for (dq_part) |v| try std.testing.expect(std.math.isFinite(v));

    const all_dead_rms = try alloc.alloc(f64, cols);
    defer alloc.free(all_dead_rms);
    @memset(all_dead_rms, 1e-6);
    var enc_all_dead = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .hessian = hs_orig,
        .act_rms = all_dead_rms,
        .dead_neuron_rms_thresh = 1e-4,
        .damp = damp,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 1,
    }, rows, cols, w);
    defer enc_all_dead.deinit(alloc);
    for (enc_all_dead.row_scale) |s| try std.testing.expect(std.math.isFinite(s) and s >= 0.0);
    const dq_all_dead = try dequantizeMatrixV7(alloc, enc_all_dead);
    defer alloc.free(dq_all_dead);
    for (dq_all_dead) |v| try std.testing.expect(std.math.isFinite(v));
}

test "h_in_diag matches dense diagonal Hessian and handles dead blocks cleanly" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols_1: u32 = 128;
    var prng = std.Random.DefaultPrng.init(0xD1A6_1280);
    const w1 = try alloc.alloc(f32, @as(usize, rows) * cols_1);
    defer alloc.free(w1);
    for (w1) |*v| v.* = nextGaussian(&prng) * 0.5;
    const h_diag_1 = try alloc.alloc(f64, cols_1);
    defer alloc.free(h_diag_1);
    const h_dense_1 = try alloc.alloc(f64, @as(usize, cols_1) * cols_1);
    defer alloc.free(h_dense_1);
    @memset(h_dense_1, 0.0);
    const act_rms_1 = try alloc.alloc(f64, cols_1);
    defer alloc.free(act_rms_1);
    for (0..cols_1) |c| {
        const d: f64 = if (c == 5 or c == 41) 0.0 else 0.5 + @as(f64, @floatFromInt(c % 7)) * 3.0;
        h_diag_1[c] = d;
        h_dense_1[c * cols_1 + c] = d;
        act_rms_1[c] = if (c == 5 or c == 41) 1e-6 else @sqrt(d);
    }

    var enc_dense = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .hessian = h_dense_1,
        .act_rms = act_rms_1,
        .dead_neuron_rms_thresh = 1e-4,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 1,
    }, rows, cols_1, w1);
    defer enc_dense.deinit(alloc);
    var enc_diag = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .h_in_diag = h_diag_1,
        .act_rms = act_rms_1,
        .dead_neuron_rms_thresh = 1e-4,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 1,
    }, rows, cols_1, w1);
    defer enc_diag.deinit(alloc);
    try std.testing.expectEqualSlices(u32, enc_dense.codes, enc_diag.codes);
    try std.testing.expectEqualSlices(f32, enc_dense.row_scale, enc_diag.row_scale);

    // Mutually exclusive validation.
    try std.testing.expectError(error.InvalidHessianShape, quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .hessian = h_dense_1,
        .h_in_diag = h_diag_1,
    }, rows, cols_1, w1));

    // Wide 2-block matrix: block 0 partial dead, block 1 all dead.
    const cols_2: u32 = 256;
    const w2 = try alloc.alloc(f32, @as(usize, rows) * cols_2);
    defer alloc.free(w2);
    for (w2) |*v| v.* = nextGaussian(&prng) * 0.5;
    const h_diag_2 = try alloc.alloc(f64, cols_2);
    defer alloc.free(h_diag_2);
    const act_rms_2 = try alloc.alloc(f64, cols_2);
    defer alloc.free(act_rms_2);
    for (0..cols_2) |c| {
        const is_dead = (c == 9) or (c >= 128);
        h_diag_2[c] = if (is_dead) 0.0 else 1.0 + @as(f64, @floatFromInt(c % 5));
        act_rms_2[c] = if (is_dead) 0.0 else @sqrt(h_diag_2[c]);
    }
    var enc_wide = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .h_in_diag = h_diag_2,
        .act_rms = act_rms_2,
        .dead_neuron_rms_thresh = 1e-4,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 1,
    }, rows, cols_2, w2);
    defer enc_wide.deinit(alloc);
    for (enc_wide.row_scale) |s| try std.testing.expect(std.math.isFinite(s) and s >= 0.0);
    const dq_wide = try dequantizeMatrixV7(alloc, enc_wide);
    defer alloc.free(dq_wide);
    for (dq_wide) |v| try std.testing.expect(std.math.isFinite(v));
}

test "k_out strip residual stays inside dense target and Hessian feedback" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const k_out: u16 = 4;

    var prng = std.Random.DefaultPrng.init(0x5719_E001);
    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    for (0..rows) |r| {
        for (0..cols) |c| w[r * cols + c] = nextGaussian(&prng) * 0.25;
        // One huge spike forces a coarse shared f16 outlier scale; the other 3
        // outlier columns incur substantial nonzero int8 rounding error.
        w[r * cols + 0] = 500.0;
        w[r * cols + 1] = 2.5 + 0.3 * @as(f32, @floatFromInt(r % 3));
        w[r * cols + 2] = 2.0 + 0.2 * @as(f32, @floatFromInt(r % 5));
        w[r * cols + 3] = 1.9 + 0.1 * @as(f32, @floatFromInt(r % 7));
    }

    // Strongly correlated H_in coupling outlier cols {0..3} with dense cols {4..127}.
    const h = try alloc.alloc(f64, @as(usize, cols) * cols);
    defer alloc.free(h);
    @memset(h, 0.0);
    for (0..cols) |i| {
        for (0..cols) |j| {
            h[i * cols + j] = if (i == j) 2.0 else 0.85;
        }
    }

    // Verify exact identity: with residual subtraction, dequantized dense remainder
    // alone compensates the nonzero strip residual along correlated columns.
    const out_idx = try selectOutlierChannels(alloc, w, rows, cols, k_out, null);
    defer alloc.free(out_idx);
    var strip = try v7.OutlierStripOwned.extractFromRowMajor(alloc, w, rows, cols, out_idx);
    defer strip.deinit(alloc);
    var max_strip_err: f64 = 0.0;
    for (0..rows) |r| {
        const sc = v6.f16BitsToF64(strip.scale[r]);
        for (out_idx, 0..) |col, j| {
            const e = @as(f64, w[r * cols + col]) - @as(f64, @floatFromInt(strip.w[r * k_out + j])) * sc;
            max_strip_err = @max(max_strip_err, @abs(e));
        }
    }
    try std.testing.expect(max_strip_err > 0.5);

    var enc_full = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .k_out = k_out,
        .hessian = h,
        .damp = 0.05,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 2,
    }, rows, cols, w);
    defer enc_full.deinit(alloc);
    const dq_full = try dequantizeMatrixV7(alloc, enc_full);
    defer alloc.free(dq_full);
    const hm_full = try computeHessianProxyMetrics(w, dq_full, h, rows, cols);

    // Compare against the old raw-zeroing behavior (quantizing w with out_idx zeroed,
    // then adding the same int8 strip back).
    const w_zero = try alloc.dupe(f32, w);
    defer alloc.free(w_zero);
    for (0..rows) |r| {
        for (out_idx) |col| w_zero[r * cols + col] = 0.0;
    }
    var enc_old = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .k_out = 0,
        .hessian = h,
        .damp = 0.05,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 2,
    }, rows, cols, w_zero);
    defer enc_old.deinit(alloc);
    const dq_old = try dequantizeMatrixV7(alloc, enc_old);
    defer alloc.free(dq_old);
    try strip.view().applyToRowMajor(dq_old, rows, cols);
    const hm_old = try computeHessianProxyMetrics(w, dq_old, h, rows, cols);

    try std.testing.expect(hm_full.tr_err < hm_old.tr_err);
    try std.testing.expect(hm_full.proxy_sqnr_db > hm_old.proxy_sqnr_db);
}

test "output curvature weights drive trellis symbol selection for nonuniform h_out_diag and h_out_block" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const spec_tri = try v7.codeSpecV7(1); // u24_tri_k2 (trellis)
    var prng = std.Random.DefaultPrng.init(0x7007_F154);
    const work = try alloc.alloc(f64, @as(usize, rows) * cols);
    defer alloc.free(work);
    for (work) |*x| x.* = nextGaussian(&prng) * 4.0;
    const ones_c: [cols]f64 = @splat(1.0);
    const rs: [rows]f32 = @splat(1.0);
    const no_dead: [rows]bool = @splat(false);
    const no_exp: [0]u8 = .{};
    const ones_r: [rows]f64 = @splat(1.0);

    // Focus output Fisher heavily on the closing row (row 15: 1e6 vs 1.0 on rows 0..14),
    // where the tail-biting beam carries state competition from earlier rows.
    var ho_diag: [rows]f64 = @splat(1.0);
    ho_diag[15] = 1.0e6;
    const c_unif = try alloc.alloc(u32, 8 * spec_tri.n_words);
    defer alloc.free(c_unif);
    const c_skew = try alloc.alloc(u32, 8 * spec_tri.n_words);
    defer alloc.free(c_skew);
    const q_unif = try alloc.alloc(i8, @as(usize, rows) * cols);
    defer alloc.free(q_unif);
    const q_skew = try alloc.alloc(i8, @as(usize, rows) * cols);
    defer alloc.free(q_skew);

    _ = try runEncodePass(alloc, spec_tri, work, rows, cols, 128, 0, &no_exp, &rs, &ones_c, &ones_r, &ones_r, &no_dead, null, null, null, null, 64, v7.DEFAULT_W4NL_LUT, null, null, true, c_unif, q_unif, null, null);
    _ = try runEncodePass(alloc, spec_tri, work, rows, cols, 128, 0, &no_exp, &rs, &ones_c, &ho_diag, &ones_r, &no_dead, null, null, null, null, 64, v7.DEFAULT_W4NL_LUT, null, null, true, c_skew, q_skew, null, null);

    var r15_err_unif: f64 = 0.0;
    var r15_err_skew: f64 = 0.0;
    for (0..cols) |c| {
        const du = work[15 * cols + c] - @as(f64, @floatFromInt(q_unif[15 * cols + c]));
        const ds = work[15 * cols + c] - @as(f64, @floatFromInt(q_skew[15 * cols + c]));
        r15_err_unif += du * du;
        r15_err_skew += ds * ds;
    }
    try std.testing.expect(r15_err_skew < r15_err_unif);

    // Same invariant when supplied strictly through h_out_block LDL pivots.
    var hob: [rows * rows]f64 = @splat(0.0);
    for (0..rows) |r| hob[r * rows + r] = if (r == 15) 1.0e6 else 1.0;
    var ldl_blk = [_]hess.LdlFactor{try hess.blockLdlFactor(alloc, &hob, rows, 0.0)};
    defer ldl_blk[0].deinit(alloc);
    const q_blk = try alloc.alloc(i8, @as(usize, rows) * cols);
    defer alloc.free(q_blk);
    _ = try runEncodePass(alloc, spec_tri, work, rows, cols, 128, 0, &no_exp, &rs, &ones_c, &ones_r, &ones_r, &no_dead, null, null, &ldl_blk, null, 64, v7.DEFAULT_W4NL_LUT, null, null, true, c_skew, q_blk, null, null);
    try std.testing.expectEqualSlices(i8, q_skew, q_blk);
}

test "h_in_blocks matches dense block-diagonal hessian bit-for-bit and preserves dead nullspace" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const blk_k: usize = 128;
    const n_blk: usize = 2;
    const cols: u32 = @intCast(blk_k * n_blk);
    var prng = std.Random.DefaultPrng.init(0xB10C_1282);

    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    for (w) |*v| v.* = nextGaussian(&prng) * 0.5;

    const h_blocks = try alloc.alloc(f64, n_blk * blk_k * blk_k);
    defer alloc.free(h_blocks);
    const h_dense = try alloc.alloc(f64, @as(usize, cols) * cols);
    defer alloc.free(h_dense);
    @memset(h_blocks, 0.0);
    @memset(h_dense, 0.0);

    // Build two correlated non-diagonal PSD blocks so global pwSgnF64(b0+i) sign offsets matter.
    const tmp_a = try alloc.alloc(f64, blk_k * blk_k);
    defer alloc.free(tmp_a);
    for (0..n_blk) |bi| {
        const b0 = bi * blk_k;
        for (tmp_a) |*x| x.* = nextGaussian(&prng) * 0.08;
        const dst_b = h_blocks[bi * blk_k * blk_k ..][0 .. blk_k * blk_k];
        for (0..blk_k) |i| {
            for (0..blk_k) |j| {
                var s: f64 = if (i == j) 1.0 + @as(f64, @floatFromInt(bi)) else 0.0;
                for (0..blk_k) |t| s += tmp_a[t * blk_k + i] * tmp_a[t * blk_k + j];
                dst_b[i * blk_k + j] = s;
                h_dense[(b0 + i) * cols + (b0 + j)] = s;
            }
        }
    }

    const act_rms = try alloc.alloc(f64, cols);
    defer alloc.free(act_rms);
    @memset(act_rms, 1.0);
    // Partial-dead columns in both block 0 and block 1 (non-zero offset exercises b0=128).
    act_rms[7] = 1e-6;
    act_rms[128 + 19] = 1e-6;

    // 1. Live case: bit-exact match vs dense block-diagonal `hessian`.
    var enc_dense = try quantizeMatrixV7(alloc, .{
        .cid = 1,
        .rot_in = 128,
        .hessian = h_dense,
        .use_ldlq = true,
        .hessian_weighted = true,
        .beam_width = 64,
        .scale_iters = 1,
    }, rows, cols, w);
    defer enc_dense.deinit(alloc);
    var enc_blk = try quantizeMatrixV7(alloc, .{
        .cid = 1,
        .rot_in = 128,
        .h_in_blocks = h_blocks,
        .use_ldlq = true,
        .hessian_weighted = true,
        .beam_width = 64,
        .scale_iters = 1,
    }, rows, cols, w);
    defer enc_blk.deinit(alloc);
    try std.testing.expectEqualSlices(u32, enc_dense.codes, enc_blk.codes);
    try std.testing.expectEqualSlices(f32, enc_dense.row_scale, enc_blk.row_scale);

    // 2. Dead-column nullspace preserved across blocks (matches dense nullspace-harvested factor).
    var enc_dense_dead = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .hessian = h_dense,
        .act_rms = act_rms,
        .dead_neuron_rms_thresh = 1e-4,
        .use_ldlq = true,
        .hessian_weighted = true,
        .w4nl_lut = v7.DEFAULT_W4NL_LUT,
        .scale_iters = 1,
    }, rows, cols, w);
    defer enc_dense_dead.deinit(alloc);
    var enc_blk_dead = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .h_in_blocks = h_blocks,
        .act_rms = act_rms,
        .dead_neuron_rms_thresh = 1e-4,
        .use_ldlq = true,
        .hessian_weighted = true,
        .w4nl_lut = v7.DEFAULT_W4NL_LUT,
        .scale_iters = 1,
    }, rows, cols, w);
    defer enc_blk_dead.deinit(alloc);
    try std.testing.expectEqualSlices(u32, enc_dense_dead.codes, enc_blk_dead.codes);
    try std.testing.expectEqualSlices(f32, enc_dense_dead.row_scale, enc_blk_dead.row_scale);

    // 3. Mutually exclusive with `hessian` and `h_in_diag`.
    const dummy_diag: [256]f64 = @splat(1.0);
    try std.testing.expectError(error.InvalidHessianShape, quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .hessian = h_dense,
        .h_in_blocks = h_blocks,
    }, rows, cols, w));
    try std.testing.expectError(error.InvalidHessianShape, quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .h_in_diag = &dummy_diag,
        .h_in_blocks = h_blocks,
    }, rows, cols, w));

    // 4. All-dead second block stays finite and unpenalized.
    for (128..256) |c| act_rms[c] = 0.0;
    var enc_all_b1 = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .h_in_blocks = h_blocks,
        .act_rms = act_rms,
        .dead_neuron_rms_thresh = 1e-4,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 1,
    }, rows, cols, w);
    defer enc_all_b1.deinit(alloc);
    for (enc_all_b1.row_scale) |s| try std.testing.expect(std.math.isFinite(s) and s >= 0.0);
}

test "cid=40 Hessian-weighted Lloyd-Max LUT16 beats fixed DEFAULT_W4NL_LUT" {
    const alloc = std.testing.allocator;
    const rows: u32 = 32;
    const cols: u32 = 128;
    var prng = std.Random.DefaultPrng.init(0x4011_0716);
    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    const h = try alloc.alloc(f64, @as(usize, cols) * cols);
    defer alloc.free(h);
    @memset(h, 0.0);
    // Heavy-tailed / bimodal post-FWHT distribution (Laplace-like mixture) where
    // fixed Gaussian DEFAULT_W4NL_LUT misplaces mid/tail levels.
    for (0..rows) |r| {
        for (0..cols) |c| {
            const u = prng.random().float(f64);
            const g = nextGaussian(&prng);
            w[r * cols + c] = if (u < 0.12) g * 2.8 else g * 0.25;
        }
    }
    for (0..cols) |i| {
        h[i * cols + i] = if (i < 32) 10.0 else 1.0;
    }

    var enc_def = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .hessian = h,
        .w4nl_lut = v7.DEFAULT_W4NL_LUT,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 2,
    }, rows, cols, w);
    defer enc_def.deinit(alloc);
    const dq_def = try dequantizeMatrixV7(alloc, enc_def);
    defer alloc.free(dq_def);
    const hm_def = try computeHessianProxyMetrics(w, dq_def, h, rows, cols);

    var enc_fit = try quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_in = 128,
        .hessian = h,
        .w4nl_lut = null,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_iters = 2,
    }, rows, cols, w);
    defer enc_fit.deinit(alloc);
    try std.testing.expect(enc_fit.w4nl_lut != null);
    try v7.validateW4nlLut(enc_fit.w4nl_lut.?);
    const dq_fit = try dequantizeMatrixV7(alloc, enc_fit);
    defer alloc.free(dq_fit);
    const hm_fit = try computeHessianProxyMetrics(w, dq_fit, h, rows, cols);

    try std.testing.expect(hm_fit.proxy_sqnr_db > hm_def.proxy_sqnr_db);
}

test "OUTER_SVH enforces k_out==0 and improves row-spike matrix at 0 extra bpw" {
    const alloc = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 128;
    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    var prng = std.Random.DefaultPrng.init(0x5F47_1280);
    for (0..rows) |r| {
        const mult: f64 = if (r == 3 or r == 67) 40.0 else 1.0;
        for (0..cols) |c| w[r * cols + c] = @floatCast(nextGaussian(&prng) * 0.1 * mult);
    }
    try std.testing.expectError(error.InvalidOutlierStripShape, quantizeMatrixV7(alloc, .{
        .cid = v7.V7_W4NL_PERM_CODE_ID,
        .rot_out = 128,
        .k_out = 4,
    }, rows, cols, w));

    var enc_plain = try quantizeMatrixV7(alloc, .{ .cid = v7.V7_W4NL_PERM_CODE_ID, .rot_out = 1, .k_out = 0 }, rows, cols, w);
    defer enc_plain.deinit(alloc);
    var enc_svh = try quantizeMatrixV7(alloc, .{ .cid = v7.V7_W4NL_PERM_CODE_ID, .rot_out = 128, .k_out = 0 }, rows, cols, w);
    defer enc_svh.deinit(alloc);
    try std.testing.expectApproxEqAbs(try enc_plain.effectiveBpw(), try enc_svh.effectiveBpw(), 1e-12);
    const dq_svh = try dequantizeMatrixV7(alloc, enc_svh);
    defer alloc.free(dq_svh);
    const m_svh = try computeErrorMetrics(w, dq_svh);
    try std.testing.expect(std.math.isFinite(m_svh.sqnr_db) and m_svh.sqnr_db > 15.0);
}

test "asymmetric GPTAQ hessian_asym_g strictly lowers student-vs-teacher output MSE" {
    const alloc = std.testing.allocator;
    const rows: u32 = 16;
    const cols: u32 = 128;
    const n_tok: usize = 64;
    var prng = std.Random.DefaultPrng.init(0xA519_0001);
    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    const x_t = try alloc.alloc(f64, n_tok * cols);
    defer alloc.free(x_t);
    const x_s = try alloc.alloc(f64, n_tok * cols);
    defer alloc.free(x_s);
    for (w) |*v| v.* = @floatCast(nextGaussian(&prng) * 0.25);
    for (0..n_tok * cols) |i| {
        const t = nextGaussian(&prng);
        x_t[i] = t;
        x_s[i] = t + 0.6 * nextGaussian(&prng); // upstream quantized input perturbation
    }
    const h_ss = try alloc.alloc(f64, @as(usize, cols) * cols);
    defer alloc.free(h_ss);
    const g_st = try alloc.alloc(f64, @as(usize, cols) * cols);
    defer alloc.free(g_st);
    @memset(h_ss, 0.0);
    @memset(g_st, 0.0);
    for (0..n_tok) |t| {
        for (0..cols) |i| {
            const xsi = x_s[t * cols + i];
            for (0..cols) |j| {
                h_ss[i * cols + j] += xsi * x_s[t * cols + j];
                g_st[i * cols + j] += xsi * x_t[t * cols + j];
            }
        }
    }
    var enc_sym = try quantizeMatrixV7(alloc, .{ .cid = 9, .hessian = h_ss, .damp = 0.2, .beam_width = 64, .scale_iters = 1 }, rows, cols, w);
    defer enc_sym.deinit(alloc);
    var enc_asym = try quantizeMatrixV7(alloc, .{ .cid = 9, .hessian = h_ss, .hessian_asym_g = g_st, .damp = 0.2, .beam_width = 64, .scale_iters = 1 }, rows, cols, w);
    defer enc_asym.deinit(alloc);
    const dq_sym = try dequantizeMatrixV7(alloc, enc_sym);
    defer alloc.free(dq_sym);
    const dq_asym = try dequantizeMatrixV7(alloc, enc_asym);
    defer alloc.free(dq_asym);
    var err_sym: f64 = 0.0;
    var err_asym: f64 = 0.0;
    for (0..n_tok) |t| {
        for (0..rows) |r| {
            var yt: f64 = 0.0;
            var ys: f64 = 0.0;
            var ya: f64 = 0.0;
            for (0..cols) |c| {
                yt += x_t[t * cols + c] * @as(f64, w[r * cols + c]);
                ys += x_s[t * cols + c] * dq_sym[r * cols + c];
                ya += x_s[t * cols + c] * dq_asym[r * cols + c];
            }
            err_sym += (ys - yt) * (ys - yt);
            err_asym += (ya - yt) * (ya - yt);
        }
    }
    try std.testing.expect(err_asym < err_sym);
}

test "factorInBlocks + pre_h_in matches h_in_blocks bit-for-bit" {
    const alloc = std.testing.allocator;
    const rows: u32 = 32;
    const cols: u32 = 256;
    const rot_in: u16 = 128;
    const n_blk: usize = cols / rot_in;
    var prng = std.Random.DefaultPrng.init(0x7137BEEF);
    const rng = prng.random();
    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    for (w) |*v| v.* = rng.floatNorm(f32) * 0.1;
    const hb = try alloc.alloc(f64, n_blk * rot_in * rot_in);
    defer alloc.free(hb);
    @memset(hb, 0.0);
    for (0..n_blk) |b| {
        const blk = hb[b * rot_in * rot_in ..][0 .. rot_in * rot_in];
        for (0..rot_in) |i| {
            blk[i * rot_in + i] = 1.0 + 0.02 * @as(f64, @floatFromInt(i));
            if (i + 1 < rot_in) {
                blk[i * rot_in + i + 1] = 0.25;
                blk[(i + 1) * rot_in + i] = 0.25;
            }
        }
    }
    var pre = try factorInBlocks(alloc, hb, cols, rot_in, 0.5);
    defer pre.deinit(alloc);
    var enc_ref = try quantizeMatrixV7(alloc, .{ .cid = 9, .rot_in = rot_in, .h_in_blocks = hb, .damp = 0.5, .beam_width = 32, .scale_iters = 1 }, rows, cols, w);
    defer enc_ref.deinit(alloc);
    var enc_pre = try quantizeMatrixV7(alloc, .{ .cid = 9, .rot_in = rot_in, .pre_h_in = &pre, .damp = 0.5, .beam_width = 32, .scale_iters = 1 }, rows, cols, w);
    defer enc_pre.deinit(alloc);
    try std.testing.expectEqualSlices(u32, enc_ref.codes, enc_pre.codes);
    try std.testing.expectEqualSlices(f32, enc_ref.row_scale, enc_pre.row_scale);
}
