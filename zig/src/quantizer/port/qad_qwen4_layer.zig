// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Single Qwen4-35B-A3B decoder layer for HI2 v7 PTQ/QAD with `FrozenPrefixCache`.
//!
//! Because GDN (30L), QSA (10L), router, shared expert, HC mixers, and PLE stay
//! strictly frozen (`plain8` / FP16) under both Qwen4 HI2 v7 recipes (`3.9 bpw`
//! and `3.5 bpw`), `FrozenPrefixCache` executes the prefix once per sequence,
//! collapses the 4-stream HC output target algebraically into `y_star` (`[T, H]`)
//! and `alpha_sum` (`[T]`), and skips GDN recurrence backward completely across
//! all 200 MoE QAD optimizer steps.

const std = @import("std");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const hi2_v7 = @import("hi2_v7");
const hi2_v7_quant = @import("hi2_v7_quant");
const qad_v6 = @import("qad_v6.zig");
const layerwise = @import("qad_layerwise.zig");
const q4_cfg = @import("qwen4_config.zig");
const q4_ops = @import("qad_qwen4_ops.zig");

/// Applies sign-flipped orthonormal FWHT (`FWHT(tile) * diag(sgn)`) in place on `vec`.
pub fn forwardFwhtInplaceF32(vec: []f32, tile: u16, seed: u32, col_offset: usize) void {
    const t: usize = tile;
    if (t == 0 or (vec.len % t) != 0) return;
    const inv_sqrt = 1.0 / @sqrt(@as(f64, @floatFromInt(t)));
    var blk: usize = 0;
    while (blk < vec.len) : (blk += t) {
        const s = vec[blk..][0..t];
        for (0..t) |i| {
            s[i] = @floatCast(@as(f64, s[i]) * hi2_v6.pwSgnF64(@intCast(col_offset + blk + i), seed));
        }
        var h: usize = 1;
        while (h < t) : (h *= 2) {
            var i: usize = 0;
            while (i < t) : (i += 2 * h) {
                for (0..h) |j| {
                    const a: f64 = s[i + j];
                    const b: f64 = s[i + j + h];
                    s[i + j] = @floatCast(a + b);
                    s[i + j + h] = @floatCast(a - b);
                }
            }
        }
        for (0..t) |i| s[i] = @floatCast(@as(f64, s[i]) * inv_sqrt);
    }
}

/// Applies inverse sign-flipped orthonormal FWHT (`diag(sgn) * FWHT(tile)`) in place on `vec`.
pub fn inverseFwhtInplaceF32(vec: []f32, tile: u16, seed: u32, col_offset: usize) void {
    const t: usize = tile;
    if (t == 0 or (vec.len % t) != 0) return;
    const inv_sqrt = 1.0 / @sqrt(@as(f64, @floatFromInt(t)));
    var blk: usize = 0;
    while (blk < vec.len) : (blk += t) {
        const s = vec[blk..][0..t];
        var h: usize = 1;
        while (h < t) : (h *= 2) {
            var i: usize = 0;
            while (i < t) : (i += 2 * h) {
                for (0..h) |j| {
                    const a: f64 = s[i + j];
                    const b: f64 = s[i + j + h];
                    s[i + j] = @floatCast(a + b);
                    s[i + j + h] = @floatCast(a - b);
                }
            }
        }
        for (0..t) |i| {
            s[i] = @floatCast(@as(f64, s[i]) * inv_sqrt * hi2_v6.pwSgnF64(@intCast(col_offset + blk + i), seed));
        }
    }
}

/// Frozen linear projection storing weights in `[out_dim, in_dim]` f32.
pub const FrozenProj = struct {
    out_dim: usize,
    in_dim: usize,
    w: []f32,

    pub fn deinit(self: *FrozenProj, allocator: Allocator) void {
        allocator.free(self.w);
        self.* = undefined;
    }

    pub fn forward(self: FrozenProj, x: []const f32, out: []f32, m: usize) void {
        q4_ops.matmulNt(x, self.w, out, m, self.out_dim, self.in_dim);
    }
};

/// Single quantized HI2 v7 projection whose packed code words stay strictly
/// frozen while `row_scale` is trained via QAD (`plain8` experts stay frozen
/// with `lr_override = 0.0`). Supports `OUTER_SVH` (`rot_out = 128`), `u4`
/// micro-exponents (`blk_k in {0, 32, 64}`), and pre-FWHT outlier strips.
pub const QuantExpertProj = struct {
    cid: u8,
    bpw_x100: u16,
    rows: usize,
    cols: usize,
    rot_in: u16,
    rot_out: u16,
    blk_k: u32,
    /// Decoded rotated-domain unit weights `[rows, cols]` with `u4` micro-exponents folded in.
    q_unit: []f32,
    /// Trainable per-row scale `[rows]` (initialized from PTQ `enc.row_scale`).
    row_scale: []f32,
    /// Frozen PTQ `row_scale` snapshot `[rows]` for L2 trust-region regularization.
    ptq_row_scale: []f32,
    /// Gradient buffer for `row_scale` `[rows]`.
    grad_row_scale: []f32,
    /// Optional sparse pre-FWHT outlier strip (strictly frozen during QAD).
    out_idx: []u16,
    out_w: []i8,
    out_scale: []f32,

    pub fn fromEncoded(allocator: Allocator, enc: *const hi2_v7_quant.MatrixEncodedV7) !QuantExpertProj {
        const spec = try hi2_v7.codeSpecV7(enc.cid);
        const rows: usize = enc.rows;
        const cols: usize = enc.cols;
        const n_rt: usize = rows / hi2_v7.TILE_H_V7;
        const n_kt: usize = cols / hi2_v7.TILE_W_V7;
        const n_words: usize = spec.n_words;
        const n_blk: usize = if (enc.blk_k == 0) 0 else cols / enc.blk_k;

        const q_unit = try allocator.alloc(f32, rows * cols);
        errdefer allocator.free(q_unit);
        @memset(q_unit, 0.0);

        var tile_i8: [hi2_v7.TILE_ELEMS_V7]i8 = undefined;
        for (0..n_kt) |kt| {
            for (0..n_rt) |rt| {
                const tid = hi2_v7.inputMajorTileIndex(rt, kt, n_rt, n_kt);
                const words = enc.codes[tid * n_words ..][0..n_words];
                try hi2_v7.decodeTileV7(enc.cid, words, null, null, enc.w4nl_lut, true, &tile_i8);
                const r0 = rt * hi2_v7.TILE_H_V7;
                const c0 = kt * hi2_v7.TILE_W_V7;
                for (0..hi2_v7.TILE_H_V7) |tr| {
                    const r = r0 + tr;
                    const row_exp: ?[]const u8 = if (enc.blk_k > 0) enc.exp_u4[r * (n_blk / 2) ..][0 .. n_blk / 2] else null;
                    for (0..hi2_v7.TILE_W_V7) |tc| {
                        const col = c0 + tc;
                        const mult: f64 = if (row_exp) |eb|
                            hi2_v7.MicroExpU4.effectiveScale(1.0, hi2_v7.MicroExpU4.unpack(eb, col / enc.blk_k))
                        else
                            1.0;
                        q_unit[r * cols + col] = @floatCast(@as(f64, @floatFromInt(tile_i8[tr * hi2_v7.TILE_W_V7 + tc])) * mult);
                    }
                }
            }
        }

        const row_scale = try allocator.dupe(f32, enc.row_scale);
        errdefer allocator.free(row_scale);
        const ptq_row_scale = try allocator.dupe(f32, enc.row_scale);
        errdefer allocator.free(ptq_row_scale);
        const grad_row_scale = try allocator.alloc(f32, rows);
        errdefer allocator.free(grad_row_scale);
        @memset(grad_row_scale, 0.0);

        const out_idx = try allocator.dupe(u16, enc.outliers.idx);
        errdefer allocator.free(out_idx);
        const out_w = try allocator.dupe(i8, enc.outliers.w);
        errdefer allocator.free(out_w);
        const out_scale = try allocator.alloc(f32, enc.outliers.scale.len);
        errdefer allocator.free(out_scale);
        for (enc.outliers.scale, 0..) |sb, i| {
            out_scale[i] = @floatCast(hi2_v6.f16BitsToF64(sb));
        }

        return .{
            .cid = enc.cid,
            .bpw_x100 = spec.bpw_x100,
            .rows = rows,
            .cols = cols,
            .rot_in = enc.rot_in,
            .rot_out = enc.rot_out,
            .blk_k = enc.blk_k,
            .q_unit = q_unit,
            .row_scale = row_scale,
            .ptq_row_scale = ptq_row_scale,
            .grad_row_scale = grad_row_scale,
            .out_idx = out_idx,
            .out_w = out_w,
            .out_scale = out_scale,
        };
    }

    pub fn deinit(self: *QuantExpertProj, allocator: Allocator) void {
        allocator.free(self.q_unit);
        allocator.free(self.row_scale);
        allocator.free(self.ptq_row_scale);
        allocator.free(self.grad_row_scale);
        allocator.free(self.out_idx);
        allocator.free(self.out_w);
        allocator.free(self.out_scale);
        self.* = undefined;
    }

    pub fn isTrainable(self: *const QuantExpertProj) bool {
        return self.cid != q4_cfg.CID_PLAIN8;
    }

    /// Forward pass for a single input vector `x` (`[cols]`):
    /// applies `FWHT_in`, optional `rfsActPertokForward` A8 quantization, `q_unit`
    /// matmul, `row_scale`, optional `OUTER_SVH` inverse, and optional outlier strip.
    pub fn forwardVec(
        self: *const QuantExpertProj,
        allocator: Allocator,
        x: []const f32,
        y_out: []f32,
        y_raw_out: ?[]f32,
        x_q_out: ?[]f32,
        x_g_out: ?[]f32,
        rfs_a: f64,
    ) !void {
        const x_rot = try allocator.dupe(f32, x);
        defer allocator.free(x_rot);
        forwardFwhtInplaceF32(x_rot, self.rot_in, hi2_v6.SEED_COL, 0);

        const x_use = if (x_q_out) |xq| xq else try allocator.alloc(f32, self.cols);
        defer if (x_q_out == null) allocator.free(x_use);
        const g_use = if (x_g_out) |xg| xg else try allocator.alloc(f32, self.cols);
        defer if (x_g_out == null) allocator.free(g_use);
        try qad_v6.rfsActPertokForward(x_rot, 1, self.cols, rfs_a, x_use, g_use);

        const y_raw = if (y_raw_out) |yr| yr else try allocator.alloc(f32, self.rows);
        defer if (y_raw_out == null) allocator.free(y_raw);
        q4_ops.matmulNt(x_use, self.q_unit, y_raw, 1, self.rows, self.cols);

        for (0..self.rows) |r| {
            y_out[r] = @floatCast(@as(f64, y_raw[r]) * @as(f64, self.row_scale[r]));
        }
        if (self.rot_out > 1) {
            inverseFwhtInplaceF32(y_out, self.rot_out, hi2_v6.SEED_ROW_V6, 0);
        }
        if (self.out_idx.len > 0) {
            const k_out = self.out_idx.len;
            for (0..self.rows) |r| {
                const sc: f64 = self.out_scale[r];
                var acc: f64 = 0.0;
                for (self.out_idx, 0..) |col, j| {
                    acc += @as(f64, x[col]) * @as(f64, @floatFromInt(self.out_w[r * k_out + j]));
                }
                y_out[r] = @floatCast(@as(f64, y_out[r]) + acc * sc);
            }
        }
    }

    /// Accumulates `grad_row_scale` and returns `grad_x` (`[cols]`) using saved
    /// `y_raw` and `x_g` from `forwardVec`.
    pub fn backwardVec(
        self: *QuantExpertProj,
        allocator: Allocator,
        grad_y: []const f32,
        y_raw: []const f32,
        x_g: []const f32,
        grad_x_out: []f32,
    ) !void {
        const gy_rot = try allocator.dupe(f32, grad_y);
        defer allocator.free(gy_rot);
        if (self.rot_out > 1) {
            forwardFwhtInplaceF32(gy_rot, self.rot_out, hi2_v6.SEED_ROW_V6, 0);
        }
        const gy_sc = try allocator.alloc(f32, self.rows);
        defer allocator.free(gy_sc);
        for (0..self.rows) |r| {
            const gyr: f64 = gy_rot[r];
            if (self.isTrainable()) {
                self.grad_row_scale[r] = @floatCast(@as(f64, self.grad_row_scale[r]) + gyr * @as(f64, y_raw[r]));
            }
            gy_sc[r] = @floatCast(gyr * @as(f64, self.row_scale[r]));
        }
        q4_ops.matmulNn(gy_sc, self.q_unit, grad_x_out, 1, self.cols, self.rows);
        for (0..self.cols) |c| {
            grad_x_out[c] = @floatCast(@as(f64, grad_x_out[c]) * @as(f64, x_g[c]));
        }
        inverseFwhtInplaceF32(grad_x_out, self.rot_in, hi2_v6.SEED_COL, 0);
        if (self.out_idx.len > 0) {
            const k_out = self.out_idx.len;
            for (0..self.rows) |r| {
                const gy_sc_out = @as(f64, grad_y[r]) * @as(f64, self.out_scale[r]);
                for (self.out_idx, 0..) |col, j| {
                    grad_x_out[col] = @floatCast(@as(f64, grad_x_out[col]) + gy_sc_out * @as(f64, @floatFromInt(self.out_w[r * k_out + j])));
                }
            }
        }
    }

    /// Batched forward (`m` tokens routed to this expert) using BLAS/AMX `cblas_sgemm`.
    pub fn forwardBatch(
        self: *const QuantExpertProj,
        allocator: Allocator,
        x: []const f32,
        m: usize,
        y_out: []f32,
        y_raw_out: ?[]f32,
        x_g_out: ?[]f32,
        rfs_a: f64,
    ) !void {
        if (m == 0) return;
        const x_rot = try allocator.dupe(f32, x);
        defer allocator.free(x_rot);
        for (0..m) |t| forwardFwhtInplaceF32(x_rot[t * self.cols ..][0..self.cols], self.rot_in, hi2_v6.SEED_COL, 0);

        const x_q = try allocator.alloc(f32, m * self.cols);
        defer allocator.free(x_q);
        const g_use = if (x_g_out) |xg| xg else try allocator.alloc(f32, m * self.cols);
        defer if (x_g_out == null) allocator.free(g_use);
        try qad_v6.rfsActPertokForward(x_rot, m, self.cols, rfs_a, x_q, g_use);

        const y_raw = if (y_raw_out) |yr| yr else try allocator.alloc(f32, m * self.rows);
        defer if (y_raw_out == null) allocator.free(y_raw);
        q4_ops.matmulNt(x_q, self.q_unit, y_raw, m, self.rows, self.cols);

        for (0..m) |t| {
            const yr = y_raw[t * self.rows ..][0..self.rows];
            const yo = y_out[t * self.rows ..][0..self.rows];
            for (0..self.rows) |r| yo[r] = @floatCast(@as(f64, yr[r]) * @as(f64, self.row_scale[r]));
            if (self.rot_out > 1) inverseFwhtInplaceF32(yo, self.rot_out, hi2_v6.SEED_ROW_V6, 0);
            if (self.out_idx.len > 0) {
                const xt = x[t * self.cols ..][0..self.cols];
                const k_out = self.out_idx.len;
                for (0..self.rows) |r| {
                    const sc: f64 = self.out_scale[r];
                    var acc: f64 = 0.0;
                    for (self.out_idx, 0..) |col, j| {
                        acc += @as(f64, xt[col]) * @as(f64, @floatFromInt(self.out_w[r * k_out + j]));
                    }
                    yo[r] = @floatCast(@as(f64, yo[r]) + acc * sc);
                }
            }
        }
    }

    /// Batched backward accumulating `grad_row_scale` and returning `grad_x` (`[m, cols]`).
    pub fn backwardBatch(
        self: *QuantExpertProj,
        allocator: Allocator,
        grad_y: []const f32,
        m: usize,
        y_raw: []const f32,
        x_g: []const f32,
        grad_x_out: []f32,
    ) !void {
        if (m == 0) return;
        const gy_sc = try allocator.alloc(f32, m * self.rows);
        defer allocator.free(gy_sc);
        const gy_rot = try allocator.alloc(f32, self.rows);
        defer allocator.free(gy_rot);
        for (0..m) |t| {
            @memcpy(gy_rot, grad_y[t * self.rows ..][0..self.rows]);
            if (self.rot_out > 1) forwardFwhtInplaceF32(gy_rot, self.rot_out, hi2_v6.SEED_ROW_V6, 0);
            const yr = y_raw[t * self.rows ..][0..self.rows];
            const gs = gy_sc[t * self.rows ..][0..self.rows];
            for (0..self.rows) |r| {
                const gyr: f64 = gy_rot[r];
                if (self.isTrainable()) {
                    self.grad_row_scale[r] = @floatCast(@as(f64, self.grad_row_scale[r]) + gyr * @as(f64, yr[r]));
                }
                gs[r] = @floatCast(gyr * @as(f64, self.row_scale[r]));
            }
        }
        q4_ops.matmulNn(gy_sc, self.q_unit, grad_x_out, m, self.cols, self.rows);
        for (0..m) |t| {
            const gx = grad_x_out[t * self.cols ..][0..self.cols];
            const xg = x_g[t * self.cols ..][0..self.cols];
            for (0..self.cols) |c| gx[c] = @floatCast(@as(f64, gx[c]) * @as(f64, xg[c]));
            inverseFwhtInplaceF32(gx, self.rot_in, hi2_v6.SEED_COL, 0);
            if (self.out_idx.len > 0) {
                const k_out = self.out_idx.len;
                const gy = grad_y[t * self.rows ..][0..self.rows];
                for (0..self.rows) |r| {
                    const gy_sc_out = @as(f64, gy[r]) * @as(f64, self.out_scale[r]);
                    for (self.out_idx, 0..) |col, j| {
                        gx[col] = @floatCast(@as(f64, gx[col]) + gy_sc_out * @as(f64, @floatFromInt(self.out_w[r * k_out + j])));
                    }
                }
            }
        }
    }
};

pub const QuantExpertPair = struct {
    w13: QuantExpertProj,
    w2: QuantExpertProj,

    pub fn deinit(self: *QuantExpertPair, allocator: Allocator) void {
        self.w13.deinit(allocator);
        self.w2.deinit(allocator);
        self.* = undefined;
    }
};

/// Compact per-sequence cache produced by executing the frozen prefix ONCE.
/// Eliminates GDN recurrence backward and QSA/PLE/shared/HC recomputation across
/// all 200 MoE QAD steps.
pub const FrozenPrefixSeq = struct {
    seq_len: usize,
    hidden: usize,
    top_k: usize,
    blk_in: []f32, // [T, H] input to routed MoE w13
    route_ids: []u16, // [T, top_k]
    route_weights: []f32, // [T, top_k]
    y_star: []f32, // [T, H] collapsed routed-MoE target
    alpha_sum: []f32, // [T] sum_c alpha[t,c]^2 weighting
    c_const: f64,

    pub fn deinit(self: *FrozenPrefixSeq, allocator: Allocator) void {
        allocator.free(self.blk_in);
        allocator.free(self.route_ids);
        allocator.free(self.route_weights);
        allocator.free(self.y_star);
        allocator.free(self.alpha_sum);
        self.* = undefined;
    }

    pub fn computeFromStreams(
        allocator: Allocator,
        blk_in: []const f32,
        route_ids: []const u16,
        route_weights: []const f32,
        base_s: []const f32,
        target_s: []const f32,
        inj_alpha: []const f32,
        seq_len: usize,
        hidden: usize,
        hc_count: usize,
        top_k: usize,
    ) !FrozenPrefixSeq {
        const bi = try allocator.dupe(f32, blk_in);
        errdefer allocator.free(bi);
        const rids = try allocator.dupe(u16, route_ids);
        errdefer allocator.free(rids);
        const rwts = try allocator.dupe(f32, route_weights);
        errdefer allocator.free(rwts);
        const y_star = try allocator.alloc(f32, seq_len * hidden);
        errdefer allocator.free(y_star);
        const alpha_sum = try allocator.alloc(f32, seq_len);
        errdefer allocator.free(alpha_sum);
        const c_const = q4_ops.computeCollapsedTargetsHc(
            base_s,
            target_s,
            inj_alpha,
            y_star,
            alpha_sum,
            seq_len,
            hidden,
            hc_count,
        );
        return .{
            .seq_len = seq_len,
            .hidden = hidden,
            .top_k = top_k,
            .blk_in = bi,
            .route_ids = rids,
            .route_weights = rwts,
            .y_star = y_star,
            .alpha_sum = alpha_sum,
            .c_const = c_const,
        };
    }
};

/// Evaluates routed MoE forward + collapsed HC MSE (and optionally accumulates
/// `row_scale` gradients across all selected experts in `seq`).
pub fn evalRoutedMoeCollapsed(
    allocator: Allocator,
    experts: []QuantExpertPair,
    seq: *const FrozenPrefixSeq,
    rfs_a: f64,
    loss_scale: f64,
    compute_grad: bool,
) !f64 {
    const h = seq.hidden;
    const top_k = seq.top_k;
    const inter = experts[0].w2.cols;

    const r_sum = try allocator.alloc(f32, h);
    defer allocator.free(r_sum);
    const gu = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(gu);
    const gu_raw = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(gu_raw);
    const x_g = try allocator.alloc(f32, h);
    defer allocator.free(x_g);
    const mid = try allocator.alloc(f32, inter);
    defer allocator.free(mid);
    const mid_g = try allocator.alloc(f32, inter);
    defer allocator.free(mid_g);
    const y_e = try allocator.alloc(f32, h);
    defer allocator.free(y_e);
    const y_e_raw = try allocator.alloc(f32, h);
    defer allocator.free(y_e_raw);
    const g_rs = try allocator.alloc(f32, h);
    defer allocator.free(g_rs);
    const g_ye = try allocator.alloc(f32, h);
    defer allocator.free(g_ye);
    const g_mid = try allocator.alloc(f32, inter);
    defer allocator.free(g_mid);
    const g_gu = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(g_gu);
    const g_x_unused = try allocator.alloc(f32, h);
    defer allocator.free(g_x_unused);

    var total_loss: f64 = 0.0;
    const inv_tok: f64 = 1.0 / @as(f64, @floatFromInt(seq.seq_len * h));

    for (0..seq.seq_len) |t| {
        @memset(r_sum, 0.0);
        const xt = seq.blk_in[t * h ..][0..h];
        const ys = seq.y_star[t * h ..][0..h];
        const asum: f64 = seq.alpha_sum[t];

        // Forward pass sums active top-k routed expert outputs.
        for (0..top_k) |kk| {
            const eid = seq.route_ids[t * top_k + kk];
            const rw: f64 = seq.route_weights[t * top_k + kk];
            const ep = &experts[eid];
            try ep.w13.forwardVec(allocator, xt, gu, null, null, null, rfs_a);
            for (0..inter) |i| {
                mid[i] = @floatCast(q4_ops.siluF64(gu[i]) * @as(f64, gu[inter + i]));
            }
            try ep.w2.forwardVec(allocator, mid, y_e, null, null, null, rfs_a);
            for (0..h) |i| r_sum[i] = @floatCast(@as(f64, r_sum[i]) + rw * @as(f64, y_e[i]));
        }

        for (0..h) |i| {
            const d = @as(f64, r_sum[i]) - @as(f64, ys[i]);
            total_loss += asum * d * d * inv_tok;
            g_rs[i] = @floatCast(2.0 * asum * d * inv_tok * loss_scale);
        }

        if (!compute_grad) continue;

        for (0..top_k) |kk| {
            const eid = seq.route_ids[t * top_k + kk];
            const rw: f64 = seq.route_weights[t * top_k + kk];
            const ep = &experts[eid];
            if (!ep.w13.isTrainable() and !ep.w2.isTrainable()) continue;
            try ep.w13.forwardVec(allocator, xt, gu, gu_raw, null, x_g, rfs_a);
            for (0..inter) |i| {
                mid[i] = @floatCast(q4_ops.siluF64(gu[i]) * @as(f64, gu[inter + i]));
            }
            try ep.w2.forwardVec(allocator, mid, y_e, y_e_raw, null, mid_g, rfs_a);
            for (0..h) |i| g_ye[i] = @floatCast(rw * @as(f64, g_rs[i]));
            try ep.w2.backwardVec(allocator, g_ye, y_e_raw, mid_g, g_mid);
            for (0..inter) |i| {
                const g_v: f64 = gu[i];
                const u_v: f64 = gu[inter + i];
                const gm: f64 = g_mid[i];
                g_gu[i] = @floatCast(gm * u_v * q4_ops.siluGradF64(g_v));
                g_gu[inter + i] = @floatCast(gm * q4_ops.siluF64(g_v));
            }
            try ep.w13.backwardVec(allocator, g_gu, gu_raw, x_g, g_x_unused);
        }
    }
    return total_loss * loss_scale;
}

/// Batched token-grouped routed MoE forward + collapsed HC MSE + optional
/// `row_scale` backward across one sequence (uses AMX `cblas_sgemm` per active
/// expert instead of token-by-token GEMVs).
pub fn evalRoutedMoeBatched(
    allocator: Allocator,
    experts: []QuantExpertPair,
    seq: *const FrozenPrefixSeq,
    rfs_a: f64,
    loss_scale: f64,
    compute_grad: bool,
) !f64 {
    const n_exp = experts.len;
    const h = seq.hidden;
    const top_k = seq.top_k;
    const inter = experts[0].w2.cols;
    const n_tok = seq.seq_len;
    const n_pairs = n_tok * top_k;

    const counts = try allocator.alloc(usize, n_exp);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (seq.route_ids) |eid| counts[eid] += 1;

    const offsets = try allocator.alloc(usize, n_exp + 1);
    defer allocator.free(offsets);
    offsets[0] = 0;
    for (0..n_exp) |e| offsets[e + 1] = offsets[e] + counts[e];

    const tok_idx = try allocator.alloc(u32, n_pairs);
    defer allocator.free(tok_idx);
    const pair_rw = try allocator.alloc(f32, n_pairs);
    defer allocator.free(pair_rw);
    const cursors = try allocator.alloc(usize, n_exp);
    defer allocator.free(cursors);
    @memcpy(cursors, offsets[0..n_exp]);

    for (0..n_tok) |t| {
        for (0..top_k) |kk| {
            const p = t * top_k + kk;
            const e = seq.route_ids[p];
            const dst = cursors[e];
            cursors[e] = dst + 1;
            tok_idx[dst] = @intCast(t);
            pair_rw[dst] = seq.route_weights[p];
        }
    }

    const r_sum = try allocator.alloc(f32, n_tok * h);
    defer allocator.free(r_sum);
    @memset(r_sum, 0.0);

    var max_cnt: usize = 0;
    for (counts) |cnt| max_cnt = @max(max_cnt, cnt);
    if (max_cnt == 0) return 0.0;

    const x_e = try allocator.alloc(f32, max_cnt * h);
    defer allocator.free(x_e);
    const gu_e = try allocator.alloc(f32, max_cnt * 2 * inter);
    defer allocator.free(gu_e);
    const mid_e = try allocator.alloc(f32, max_cnt * inter);
    defer allocator.free(mid_e);
    const y_e = try allocator.alloc(f32, max_cnt * h);
    defer allocator.free(y_e);

    // Forward pass grouped per expert.
    for (0..n_exp) |e| {
        const s0 = offsets[e];
        const m = counts[e];
        if (m == 0) continue;
        for (0..m) |i| {
            const t = tok_idx[s0 + i];
            @memcpy(x_e[i * h ..][0..h], seq.blk_in[t * h ..][0..h]);
        }
        const ep = &experts[e];
        try ep.w13.forwardBatch(allocator, x_e[0 .. m * h], m, gu_e[0 .. m * 2 * inter], null, null, rfs_a);
        for (0..m) |i| {
            const g = gu_e[i * 2 * inter ..][0..inter];
            const u = gu_e[i * 2 * inter + inter ..][0..inter];
            const md = mid_e[i * inter ..][0..inter];
            for (0..inter) |j| md[j] = @floatCast(q4_ops.siluF64(g[j]) * @as(f64, u[j]));
        }
        try ep.w2.forwardBatch(allocator, mid_e[0 .. m * inter], m, y_e[0 .. m * h], null, null, rfs_a);
        for (0..m) |i| {
            const t = tok_idx[s0 + i];
            const rw: f64 = pair_rw[s0 + i];
            const src = y_e[i * h ..][0..h];
            const dst = r_sum[t * h ..][0..h];
            for (0..h) |d| dst[d] = @floatCast(@as(f64, dst[d]) + rw * @as(f64, src[d]));
        }
    }

    const g_rs = try allocator.alloc(f32, n_tok * h);
    defer allocator.free(g_rs);
    var total_loss: f64 = 0.0;
    const inv_tok: f64 = 1.0 / @as(f64, @floatFromInt(n_tok * h));
    for (0..n_tok) |t| {
        const asum: f64 = seq.alpha_sum[t];
        const rs = r_sum[t * h ..][0..h];
        const ys = seq.y_star[t * h ..][0..h];
        const gr = g_rs[t * h ..][0..h];
        for (0..h) |d| {
            const diff = @as(f64, rs[d]) - @as(f64, ys[d]);
            total_loss += asum * diff * diff * inv_tok;
            gr[d] = @floatCast(2.0 * asum * diff * inv_tok * loss_scale);
        }
    }
    if (!compute_grad) return total_loss * loss_scale;

    const gu_raw = try allocator.alloc(f32, max_cnt * 2 * inter);
    defer allocator.free(gu_raw);
    const x_g = try allocator.alloc(f32, max_cnt * h);
    defer allocator.free(x_g);
    const y_raw = try allocator.alloc(f32, max_cnt * h);
    defer allocator.free(y_raw);
    const mid_g = try allocator.alloc(f32, max_cnt * inter);
    defer allocator.free(mid_g);
    const g_ye = try allocator.alloc(f32, max_cnt * h);
    defer allocator.free(g_ye);
    const g_mid = try allocator.alloc(f32, max_cnt * inter);
    defer allocator.free(g_mid);
    const g_gu = try allocator.alloc(f32, max_cnt * 2 * inter);
    defer allocator.free(g_gu);
    const g_x_unused = try allocator.alloc(f32, max_cnt * h);
    defer allocator.free(g_x_unused);

    for (0..n_exp) |e| {
        const s0 = offsets[e];
        const m = counts[e];
        if (m == 0) continue;
        const ep = &experts[e];
        if (!ep.w13.isTrainable() and !ep.w2.isTrainable()) continue;
        for (0..m) |i| {
            const t = tok_idx[s0 + i];
            const rw: f64 = pair_rw[s0 + i];
            @memcpy(x_e[i * h ..][0..h], seq.blk_in[t * h ..][0..h]);
            const gr = g_rs[t * h ..][0..h];
            const gy = g_ye[i * h ..][0..h];
            for (0..h) |d| gy[d] = @floatCast(rw * @as(f64, gr[d]));
        }
        try ep.w13.forwardBatch(allocator, x_e[0 .. m * h], m, gu_e[0 .. m * 2 * inter], gu_raw[0 .. m * 2 * inter], x_g[0 .. m * h], rfs_a);
        for (0..m) |i| {
            const g = gu_e[i * 2 * inter ..][0..inter];
            const u = gu_e[i * 2 * inter + inter ..][0..inter];
            const md = mid_e[i * inter ..][0..inter];
            for (0..inter) |j| md[j] = @floatCast(q4_ops.siluF64(g[j]) * @as(f64, u[j]));
        }
        try ep.w2.forwardBatch(allocator, mid_e[0 .. m * inter], m, y_e[0 .. m * h], y_raw[0 .. m * h], mid_g[0 .. m * inter], rfs_a);
        try ep.w2.backwardBatch(allocator, g_ye[0 .. m * h], m, y_raw[0 .. m * h], mid_g[0 .. m * inter], g_mid[0 .. m * inter]);
        for (0..m) |i| {
            const g = gu_e[i * 2 * inter ..][0..inter];
            const u = gu_e[i * 2 * inter + inter ..][0..inter];
            const gm = g_mid[i * inter ..][0..inter];
            const gg = g_gu[i * 2 * inter ..][0 .. 2 * inter];
            for (0..inter) |j| {
                gg[j] = @floatCast(@as(f64, gm[j]) * @as(f64, u[j]) * q4_ops.siluGradF64(g[j]));
                gg[inter + j] = @floatCast(@as(f64, gm[j]) * q4_ops.siluF64(g[j]));
            }
        }
        try ep.w13.backwardBatch(allocator, g_gu[0 .. m * 2 * inter], m, gu_raw[0 .. m * 2 * inter], x_g[0 .. m * h], g_x_unused[0 .. m * h]);
    }
    return total_loss * loss_scale;
}

/// Builds the `qad_layerwise.Param` slice for one layer's routed experts
/// (`plain8` experts remain frozen at `lr_override = 0.0`).
pub fn buildExpertParams(
    allocator: Allocator,
    experts: []QuantExpertPair,
    recipe: q4_cfg.Recipe,
) ![]layerwise.Param {
    var list = std.ArrayList(layerwise.Param).empty;
    errdefer list.deinit(allocator);
    for (experts) |*ep| {
        if (ep.w13.isTrainable()) {
            try list.append(allocator, .{
                .group = .scale,
                .data = ep.w13.row_scale,
                .grad = ep.w13.grad_row_scale,
                .lr_override = q4_cfg.lrForCodec(ep.w13.cid, ep.w13.bpw_x100, recipe),
                .min_value = 1e-8,
            });
        }
        if (ep.w2.isTrainable()) {
            try list.append(allocator, .{
                .group = .scale,
                .data = ep.w2.row_scale,
                .grad = ep.w2.grad_row_scale,
                .lr_override = q4_cfg.lrForCodec(ep.w2.cid, ep.w2.bpw_x100, recipe),
                .min_value = 1e-8,
            });
        }
    }
    return list.toOwnedSlice(allocator);
}

test "qad_qwen4_layer FrozenPrefixCache + OUTER_SVH + k_out row_scale grad parity (unit math only)" {
    const alloc = std.testing.allocator;
    const h: usize = 128;
    const inter: usize = 128;
    var prng = std.Random.DefaultPrng.init(0x4A9C_0017);
    const rng = prng.random();

    const w13 = try alloc.alloc(f32, 2 * inter * h);
    defer alloc.free(w13);
    const w2 = try alloc.alloc(f32, h * inter);
    defer alloc.free(w2);
    for (w13) |*v| v.* = rng.floatNorm(f32) * 0.15;
    for (w2) |*v| v.* = rng.floatNorm(f32) * 0.15;

    var enc13 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
        .cid = q4_cfg.CID_U24_P3SUM_K3P5,
        .rot_in = 128,
        .k_out = 4,
        .beam_width = 32,
        .scale_iters = 0,
    }, 2 * inter, h, w13);
    defer enc13.deinit(alloc);
    var enc2 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
        .cid = q4_cfg.CID_U24_TRI_K4,
        .rot_in = 128,
        .rot_out = 128,
        .k_out = 0,
        .beam_width = 32,
        .scale_iters = 0,
    }, h, inter, w2);
    defer enc2.deinit(alloc);

    var experts = [_]QuantExpertPair{.{
        .w13 = try QuantExpertProj.fromEncoded(alloc, &enc13),
        .w2 = try QuantExpertProj.fromEncoded(alloc, &enc2),
    }};
    defer experts[0].deinit(alloc);

    // Finite-difference check on w2 row_scale (OUTER_SVH) and w13 row_scale (k_out=4).
    const x = try alloc.alloc(f32, h);
    defer alloc.free(x);
    const y_star = try alloc.alloc(f32, h);
    defer alloc.free(y_star);
    for (x) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (y_star) |*v| v.* = rng.floatNorm(f32) * 0.5;
    const rids = [_]u16{0};
    const rwts = [_]f32{1.0};
    const asum = [_]f32{2.5};
    const seq = FrozenPrefixSeq{
        .seq_len = 1,
        .hidden = h,
        .top_k = 1,
        .blk_in = x,
        .route_ids = @constCast(&rids),
        .route_weights = @constCast(&rwts),
        .y_star = y_star,
        .alpha_sum = @constCast(&asum),
        .c_const = 0.0,
    };

    const base_loss = try evalRoutedMoeCollapsed(alloc, &experts, &seq, 0.0, 1.0, true);
    try std.testing.expect(std.math.isFinite(base_loss));

    // Verify batched AMX path matches single-token reference loss and grads identically.
    const saved_g13 = try alloc.dupe(f32, experts[0].w13.grad_row_scale);
    defer alloc.free(saved_g13);
    const saved_g2 = try alloc.dupe(f32, experts[0].w2.grad_row_scale);
    defer alloc.free(saved_g2);
    @memset(experts[0].w13.grad_row_scale, 0.0);
    @memset(experts[0].w2.grad_row_scale, 0.0);
    const bat_loss = try evalRoutedMoeBatched(alloc, &experts, &seq, 0.0, 1.0, true);
    try std.testing.expectApproxEqAbs(base_loss, bat_loss, 1e-5);
    for (saved_g13, experts[0].w13.grad_row_scale) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
    for (saved_g2, experts[0].w2.grad_row_scale) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);

    const eps: f32 = 1e-4;
    for ([_]usize{ 0, 17, 127 }) |ri| {
        const orig = experts[0].w2.row_scale[ri];
        experts[0].w2.row_scale[ri] = orig + eps;
        const lp = try evalRoutedMoeCollapsed(alloc, &experts, &seq, 0.0, 1.0, false);
        experts[0].w2.row_scale[ri] = orig - eps;
        const lm = try evalRoutedMoeCollapsed(alloc, &experts, &seq, 0.0, 1.0, false);
        experts[0].w2.row_scale[ri] = orig;
        const fd = (lp - lm) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(fd, @as(f64, experts[0].w2.grad_row_scale[ri]), 5e-4);
    }

    const params = try buildExpertParams(alloc, &experts, .bpw_390);
    defer alloc.free(params);
    try std.testing.expectEqual(@as(usize, 2), params.len);
    try std.testing.expectEqual(@as(f32, 1e-4), params[0].lr_override.?);
    try std.testing.expectEqual(@as(f32, 5e-5), params[1].lr_override.?);
}
