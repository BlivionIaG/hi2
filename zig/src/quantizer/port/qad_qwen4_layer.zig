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
const qad_pool = @import("qad_pool.zig");
const q4_metal = @import("qad_qwen4_metal.zig");

inline fn fwhtButterfliesF32(s: []f32, t: usize) void {
    const V8 = @Vector(8, f32);
    var h: usize = 1;
    while (h < t and h < 8) : (h *= 2) {
        var i: usize = 0;
        while (i < t) : (i += 2 * h) {
            for (0..h) |j| {
                const a = s[i + j];
                const b = s[i + j + h];
                s[i + j] = a + b;
                s[i + j + h] = a - b;
            }
        }
    }
    while (h < t) : (h *= 2) {
        var i: usize = 0;
        while (i < t) : (i += 2 * h) {
            var j: usize = 0;
            while (j < h) : (j += 8) {
                const a: V8 = s[i + j ..][0..8].*;
                const b: V8 = s[i + j + h ..][0..8].*;
                s[i + j ..][0..8].* = a + b;
                s[i + j + h ..][0..8].* = a - b;
            }
        }
    }
}

pub fn fillSignTable(signs: []f32, seed: u32, col_offset: usize) void {
    for (signs, 0..) |*s, i| {
        s.* = @floatCast(hi2_v6.pwSgnF64(@intCast(col_offset + i), seed));
    }
}

/// Applies sign-flipped orthonormal FWHT (`FWHT(tile) * diag(sgn)`) in place on `vec` (SIMD f32).
pub fn forwardFwhtInplaceF32(vec: []f32, tile: u16, seed: u32, col_offset: usize) void {
    const t: usize = tile;
    if (t == 0 or (vec.len % t) != 0) return;
    const inv_sqrt: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(t))));
    const V8 = @Vector(8, f32);
    const inv_v: V8 = @splat(inv_sqrt);
    var blk: usize = 0;
    while (blk < vec.len) : (blk += t) {
        const s = vec[blk..][0..t];
        for (0..t) |i| {
            s[i] *= @as(f32, @floatCast(hi2_v6.pwSgnF64(@intCast(col_offset + blk + i), seed)));
        }
        fwhtButterfliesF32(s, t);
        var i: usize = 0;
        while (i + 8 <= t) : (i += 8) {
            s[i..][0..8].* = @as(V8, s[i..][0..8].*) * inv_v;
        }
        while (i < t) : (i += 1) s[i] *= inv_sqrt;
    }
}

/// Zero-alloc batched `forwardFwhtInplaceF32` using caller-supplied precomputed `signs` (`[cols]`).
pub fn forwardFwhtRowsWithSignsF32(mat: []f32, m: usize, cols: usize, tile: u16, signs: []const f32) void {
    const t: usize = tile;
    if (m == 0 or t == 0 or (cols % t) != 0) return;
    const inv_sqrt: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(t))));
    const V8 = @Vector(8, f32);
    const inv_v: V8 = @splat(inv_sqrt);
    for (0..m) |r| {
        const row = mat[r * cols ..][0..cols];
        var blk: usize = 0;
        while (blk < cols) : (blk += t) {
            const s = row[blk..][0..t];
            const sg = signs[blk..][0..t];
            var i: usize = 0;
            while (i + 8 <= t) : (i += 8) {
                s[i..][0..8].* = @as(V8, s[i..][0..8].*) * @as(V8, sg[i..][0..8].*);
            }
            while (i < t) : (i += 1) s[i] *= sg[i];
            fwhtButterfliesF32(s, t);
            i = 0;
            while (i + 8 <= t) : (i += 8) {
                s[i..][0..8].* = @as(V8, s[i..][0..8].*) * inv_v;
            }
            while (i < t) : (i += 1) s[i] *= inv_sqrt;
        }
    }
}

/// Batched `forwardFwhtInplaceF32`: precomputes the Rademacher sign vector once across `m` rows.
pub fn forwardFwhtRowsF32(allocator: Allocator, mat: []f32, m: usize, cols: usize, tile: u16, seed: u32, col_offset: usize) !void {
    const t: usize = tile;
    if (m == 0 or t == 0 or (cols % t) != 0) return;
    var stack_sgn: [2048]f32 = undefined;
    const signs = if (cols <= stack_sgn.len) stack_sgn[0..cols] else try allocator.alloc(f32, cols);
    defer if (cols > stack_sgn.len) allocator.free(signs);
    fillSignTable(signs, seed, col_offset);
    forwardFwhtRowsWithSignsF32(mat, m, cols, tile, signs);
}

/// Applies inverse sign-flipped orthonormal FWHT (`diag(sgn) * FWHT(tile)`) in place on `vec` (SIMD f32).
pub fn inverseFwhtInplaceF32(vec: []f32, tile: u16, seed: u32, col_offset: usize) void {
    const t: usize = tile;
    if (t == 0 or (vec.len % t) != 0) return;
    const inv_sqrt: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(t))));
    var blk: usize = 0;
    while (blk < vec.len) : (blk += t) {
        const s = vec[blk..][0..t];
        fwhtButterfliesF32(s, t);
        for (0..t) |i| {
            s[i] *= inv_sqrt * @as(f32, @floatCast(hi2_v6.pwSgnF64(@intCast(col_offset + blk + i), seed)));
        }
    }
}

/// Zero-alloc batched `inverseFwhtInplaceF32` using caller-supplied precomputed `signs` (`[cols]`).
pub fn inverseFwhtRowsWithSignsF32(mat: []f32, m: usize, cols: usize, tile: u16, signs: []const f32) void {
    const t: usize = tile;
    if (m == 0 or t == 0 or (cols % t) != 0) return;
    const inv_sqrt: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(t))));
    const V8 = @Vector(8, f32);
    const inv_v: V8 = @splat(inv_sqrt);
    for (0..m) |r| {
        const row = mat[r * cols ..][0..cols];
        var blk: usize = 0;
        while (blk < cols) : (blk += t) {
            const s = row[blk..][0..t];
            const sg = signs[blk..][0..t];
            fwhtButterfliesF32(s, t);
            var i: usize = 0;
            while (i + 8 <= t) : (i += 8) {
                s[i..][0..8].* = @as(V8, s[i..][0..8].*) * inv_v * @as(V8, sg[i..][0..8].*);
            }
            while (i < t) : (i += 1) s[i] *= inv_sqrt * sg[i];
        }
    }
}

/// Batched `inverseFwhtInplaceF32`: precomputes the Rademacher sign vector once across `m` rows.
pub fn inverseFwhtRowsF32(allocator: Allocator, mat: []f32, m: usize, cols: usize, tile: u16, seed: u32, col_offset: usize) !void {
    const t: usize = tile;
    if (m == 0 or t == 0 or (cols % t) != 0) return;
    var stack_sgn: [2048]f32 = undefined;
    const signs = if (cols <= stack_sgn.len) stack_sgn[0..cols] else try allocator.alloc(f32, cols);
    defer if (cols > stack_sgn.len) allocator.free(signs);
    fillSignTable(signs, seed, col_offset);
    inverseFwhtRowsWithSignsF32(mat, m, cols, tile, signs);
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

    pub inline fn hasComplexOut(self: *const QuantExpertProj) bool {
        return self.rot_out > 1 or self.out_idx.len > 0;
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
        try forwardFwhtRowsF32(allocator, x_rot, m, self.cols, self.rot_in, hi2_v6.SEED_COL, 0);

        const x_q = try allocator.alloc(f32, m * self.cols);
        defer allocator.free(x_q);
        if (x_g_out) |xg| {
            q4_ops.rfsActPertokForwardFast(x_rot, m, self.cols, rfs_a, x_q, xg);
        } else {
            q4_ops.rfsActPertokForwardNoGradFast(x_rot, m, self.cols, x_q);
        }

        const y_raw = if (y_raw_out) |yr| yr else try allocator.alloc(f32, m * self.rows);
        defer if (y_raw_out == null) allocator.free(y_raw);
        q4_ops.matmulNt(x_q, self.q_unit, y_raw, m, self.rows, self.cols);

        const V8 = @Vector(8, f32);
        for (0..m) |t| {
            const yr = y_raw[t * self.rows ..][0..self.rows];
            const yo = y_out[t * self.rows ..][0..self.rows];
            var r: usize = 0;
            while (r + 8 <= self.rows) : (r += 8) {
                yo[r..][0..8].* = @as(V8, yr[r..][0..8].*) * @as(V8, self.row_scale[r..][0..8].*);
            }
            while (r < self.rows) : (r += 1) yo[r] = yr[r] * self.row_scale[r];
        }
        if (self.rot_out > 1) {
            try inverseFwhtRowsF32(allocator, y_out, m, self.rows, self.rot_out, hi2_v6.SEED_ROW_V6, 0);
        }
        if (self.out_idx.len > 0) {
            const k_out = self.out_idx.len;
            for (0..m) |t| {
                const xt = x[t * self.cols ..][0..self.cols];
                const yo = y_out[t * self.rows ..][0..self.rows];
                for (0..self.rows) |r| {
                    const sc = self.out_scale[r];
                    var acc: f32 = 0.0;
                    for (self.out_idx, 0..) |col, j| {
                        acc += xt[col] * @as(f32, @floatFromInt(self.out_w[r * k_out + j]));
                    }
                    yo[r] += acc * sc;
                }
            }
        }
    }

    /// Batched backward accumulating `grad_row_scale` and optionally returning `grad_x` (`[m, cols]`).
    pub fn backwardBatch(
        self: *QuantExpertProj,
        allocator: Allocator,
        grad_y: []const f32,
        m: usize,
        y_raw: []const f32,
        x_g: ?[]const f32,
        grad_x_out: ?[]f32,
    ) !void {
        if (m == 0) return;
        const need_gx = grad_x_out != null;
        if (!self.isTrainable() and !need_gx) return;
        var empty_gy: [0]f32 = .{};
        const gy_sc: []f32 = if (need_gx) try allocator.alloc(f32, m * self.rows) else empty_gy[0..];
        defer if (need_gx) allocator.free(gy_sc);
        const gy_rot: []f32 = if (self.rot_out > 1) try allocator.dupe(f32, grad_y) else empty_gy[0..];
        defer if (self.rot_out > 1) allocator.free(gy_rot);
        if (self.rot_out > 1) {
            try forwardFwhtRowsF32(allocator, gy_rot, m, self.rows, self.rot_out, hi2_v6.SEED_ROW_V6, 0);
        }
        const gy_src: []const f32 = if (self.rot_out > 1) gy_rot else grad_y;

        const V8 = @Vector(8, f32);
        const V4f = @Vector(4, f32);
        const V4d = @Vector(4, f64);
        var stack_acc: [2048]f64 = undefined;
        const acc_f64: []f64 = if (self.isTrainable())
            (if (self.rows <= stack_acc.len) stack_acc[0..self.rows] else try allocator.alloc(f64, self.rows))
        else
            &.{};
        defer if (self.isTrainable() and self.rows > stack_acc.len) allocator.free(acc_f64);
        if (self.isTrainable()) @memset(acc_f64, 0.0);

        for (0..m) |t| {
            const gy = gy_src[t * self.rows ..][0..self.rows];
            const yr = y_raw[t * self.rows ..][0..self.rows];
            if (self.isTrainable()) {
                var r: usize = 0;
                while (r + 8 <= self.rows) : (r += 8) {
                    const g0: V4d = @floatCast(@as(V4f, gy[r..][0..4].*));
                    const g1: V4d = @floatCast(@as(V4f, gy[r + 4 ..][0..4].*));
                    const y0: V4d = @floatCast(@as(V4f, yr[r..][0..4].*));
                    const y1: V4d = @floatCast(@as(V4f, yr[r + 4 ..][0..4].*));
                    acc_f64[r..][0..4].* = @as(V4d, acc_f64[r..][0..4].*) + g0 * y0;
                    acc_f64[r + 4 ..][0..4].* = @as(V4d, acc_f64[r + 4 ..][0..4].*) + g1 * y1;
                }
                while (r < self.rows) : (r += 1) {
                    acc_f64[r] += @as(f64, gy[r]) * @as(f64, yr[r]);
                }
            }
            if (need_gx) {
                const gs = gy_sc[t * self.rows ..][0..self.rows];
                var r: usize = 0;
                while (r + 8 <= self.rows) : (r += 8) {
                    gs[r..][0..8].* = @as(V8, gy[r..][0..8].*) * @as(V8, self.row_scale[r..][0..8].*);
                }
                while (r < self.rows) : (r += 1) {
                    gs[r] = gy[r] * self.row_scale[r];
                }
            }
        }
        if (self.isTrainable()) {
            for (0..self.rows) |r| {
                self.grad_row_scale[r] = @floatCast(@as(f64, self.grad_row_scale[r]) + acc_f64[r]);
            }
        }
        const gx_buf = grad_x_out orelse return;
        const xg_buf = x_g orelse return error.MissingInputGain;
        q4_ops.matmulNn(gy_sc, self.q_unit, gx_buf, m, self.cols, self.rows);
        for (0..m) |t| {
            const gx = gx_buf[t * self.cols ..][0..self.cols];
            const xg = xg_buf[t * self.cols ..][0..self.cols];
            var c: usize = 0;
            while (c + 8 <= self.cols) : (c += 8) {
                gx[c..][0..8].* = @as(V8, gx[c..][0..8].*) * @as(V8, xg[c..][0..8].*);
            }
            while (c < self.cols) : (c += 1) gx[c] *= xg[c];
        }
        try inverseFwhtRowsF32(allocator, gx_buf, m, self.cols, self.rot_in, hi2_v6.SEED_COL, 0);
        if (self.out_idx.len > 0) {
            const k_out = self.out_idx.len;
            for (0..m) |t| {
                const gx = gx_buf[t * self.cols ..][0..self.cols];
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

/// Default cap (2 GiB) for caching frozen `w13` `gu_raw` projections across a layer's
/// calibration sequences. Layers exceeding the cap fall back to cached `x_q` (`4x` smaller)
/// or on-the-fly computation.
pub const DEFAULT_W13_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;

pub const W13CacheMode = enum { none, x_q, gu_raw };

const WorkerScratch = struct {
    x_e: []f32 = &.{},
    x_q: []f32 = &.{},
    gu_tmp: []f32 = &.{},
    mid_e: []f32 = &.{},
    mid_q: []f32 = &.{},
    y_e: []f32 = &.{},
    g_ye: []f32 = &.{},
    gy_rot: []f32 = &.{},
    gy_sc: []f32 = &.{},
    g_mid: []f32 = &.{},
    g_gu: []f32 = &.{},
    acc_f64: []f64 = &.{},
    sgn_h: []f32 = &.{},
    sgn_i: []f32 = &.{},
    sgn_out_h: []f32 = &.{},
    sgn_out_2i: []f32 = &.{},
    sgn_h_ready: bool = false,
    sgn_i_ready: bool = false,
    sgn_out_h_ready: bool = false,
    sgn_out_2i_ready: bool = false,

    fn deinit(self: *WorkerScratch, allocator: Allocator) void {
        if (self.x_e.len > 0) allocator.free(self.x_e);
        if (self.x_q.len > 0) allocator.free(self.x_q);
        if (self.gu_tmp.len > 0) allocator.free(self.gu_tmp);
        if (self.mid_e.len > 0) allocator.free(self.mid_e);
        if (self.mid_q.len > 0) allocator.free(self.mid_q);
        if (self.y_e.len > 0) allocator.free(self.y_e);
        if (self.g_ye.len > 0) allocator.free(self.g_ye);
        if (self.gy_rot.len > 0) allocator.free(self.gy_rot);
        if (self.gy_sc.len > 0) allocator.free(self.gy_sc);
        if (self.g_mid.len > 0) allocator.free(self.g_mid);
        if (self.g_gu.len > 0) allocator.free(self.g_gu);
        if (self.acc_f64.len > 0) allocator.free(self.acc_f64);
        if (self.sgn_h.len > 0) allocator.free(self.sgn_h);
        if (self.sgn_i.len > 0) allocator.free(self.sgn_i);
        if (self.sgn_out_h.len > 0) allocator.free(self.sgn_out_h);
        if (self.sgn_out_2i.len > 0) allocator.free(self.sgn_out_2i);
        self.* = .{};
    }

    fn ensure(self: *WorkerScratch, allocator: Allocator, cap: usize, h: usize, inter: usize, need_grad: bool) !void {
        const inter2 = 2 * inter;
        try QadWorkspace.ensureSlice(f32, allocator, &self.x_e, cap * h);
        try QadWorkspace.ensureSlice(f32, allocator, &self.x_q, cap * h);
        try QadWorkspace.ensureSlice(f32, allocator, &self.gu_tmp, cap * inter2);
        try QadWorkspace.ensureSlice(f32, allocator, &self.mid_e, cap * inter);
        try QadWorkspace.ensureSlice(f32, allocator, &self.mid_q, cap * inter);
        try QadWorkspace.ensureSlice(f32, allocator, &self.y_e, cap * h);
        if (need_grad) {
            try QadWorkspace.ensureSlice(f32, allocator, &self.g_ye, cap * h);
            try QadWorkspace.ensureSlice(f32, allocator, &self.gy_rot, cap * h);
            try QadWorkspace.ensureSlice(f32, allocator, &self.gy_sc, cap * h);
            try QadWorkspace.ensureSlice(f32, allocator, &self.g_mid, cap * inter);
            try QadWorkspace.ensureSlice(f32, allocator, &self.g_gu, cap * inter2);
            try QadWorkspace.ensureSlice(f64, allocator, &self.acc_f64, @max(h, inter2));
        }
        if (self.sgn_h.len != h) {
            if (self.sgn_h.len > 0) allocator.free(self.sgn_h);
            self.sgn_h = try allocator.alloc(f32, h);
            self.sgn_h_ready = false;
        }
        if (!self.sgn_h_ready) {
            fillSignTable(self.sgn_h, hi2_v6.SEED_COL, 0);
            self.sgn_h_ready = true;
        }
        if (self.sgn_i.len != inter) {
            if (self.sgn_i.len > 0) allocator.free(self.sgn_i);
            self.sgn_i = try allocator.alloc(f32, inter);
            self.sgn_i_ready = false;
        }
        if (!self.sgn_i_ready) {
            fillSignTable(self.sgn_i, hi2_v6.SEED_COL, 0);
            self.sgn_i_ready = true;
        }
        if (self.sgn_out_h.len != h) {
            if (self.sgn_out_h.len > 0) allocator.free(self.sgn_out_h);
            self.sgn_out_h = try allocator.alloc(f32, h);
            self.sgn_out_h_ready = false;
        }
        if (!self.sgn_out_h_ready) {
            fillSignTable(self.sgn_out_h, hi2_v6.SEED_ROW_V6, 0);
            self.sgn_out_h_ready = true;
        }
        if (self.sgn_out_2i.len != inter2) {
            if (self.sgn_out_2i.len > 0) allocator.free(self.sgn_out_2i);
            self.sgn_out_2i = try allocator.alloc(f32, inter2);
            self.sgn_out_2i_ready = false;
        }
        if (!self.sgn_out_2i_ready) {
            fillSignTable(self.sgn_out_2i, hi2_v6.SEED_ROW_V6, 0);
            self.sgn_out_2i_ready = true;
        }
    }
};

/// Reusable scratch arena and frozen `w13` projection cache for `evalRoutedMoeMicrobatch`,
/// eliminating per-step allocations, redundant `w13` FWHT/A8/GEMMs, and ephemeral thread
/// spawns across all QAD steps and validation checkpoints of one MoE layer.
pub const QadWorkspace = struct {
    counts: []usize = &.{},
    offsets: []usize = &.{},
    cursors: []usize = &.{},
    tok_idx: []u32 = &.{},
    pair_src: []u32 = &.{},
    pair_rw: []f32 = &.{},
    r_sum: []f32 = &.{},
    g_rs: []f32 = &.{},
    gu_save: []f32 = &.{},
    gu_raw_save: []f32 = &.{},
    y_raw_save: []f32 = &.{},
    mid_g_save: []f32 = &.{},
    workers: []WorkerScratch = &.{},
    // Reusable buffers & state for Metal GPU offload (HI2_QAD_METAL=auto|0|1).
    metal_state: q4_metal.MetalQadState = .{},
    metal_eligible: bool = false,
    metal_pair_exp: []u32 = &.{},
    metal_tok_dst_p: []u32 = &.{},
    metal_tok_exp: []u32 = &.{},
    metal_tok_rw: []f32 = &.{},
    metal_tiles: []q4_metal.TileDesc = &.{},
    metal_w13_rs: []f32 = &.{},
    metal_w2_rs: []f32 = &.{},
    metal_w13_grad: []f32 = &.{},
    metal_w2_grad: []f32 = &.{},
    // Frozen w13 cache (exact across all row_scale updates & rfs_a values).
    w13_cache_max_bytes: usize = DEFAULT_W13_CACHE_MAX_BYTES,
    w13_cache_mode: W13CacheMode = .none,
    w13_cache_valid: bool = false,
    w13_any_outliers: bool = false,
    w13_any_complex: bool = false,
    w13_gu_raw: []f32 = &.{},
    w13_out_term: []f32 = &.{},
    w13_x_q: []f32 = &.{},
    cache_experts_ptr: ?[*]const QuantExpertPair = null,
    cache_experts_len: usize = 0,
    cache_seqs_ptr: ?[*]const FrozenPrefixSeq = null,
    cache_seqs_len: usize = 0,
    cache_t_len: usize = 0,
    cache_h: usize = 0,
    cache_inter: usize = 0,
    cache_top_k: usize = 0,
    cache_first_bi_ptr: ?[*]const f32 = null,
    cache_first_ri_ptr: ?[*]const u16 = null,
    cache_last_bi_ptr: ?[*]const f32 = null,
    cache_last_ri_ptr: ?[*]const u16 = null,
    cache_first_q_ptr: ?[*]const f32 = null,
    cache_last_q_ptr: ?[*]const f32 = null,
    tok_locks: [1024]std.atomic.Value(u8) = blk: {
        @setEvalBranchQuota(4000);
        var arr: [1024]std.atomic.Value(u8) = undefined;
        for (&arr) |*v| v.* = .init(0);
        break :blk arr;
    },

    pub fn resetW13Cache(self: *QadWorkspace, allocator: Allocator) void {
        self.metal_state.invalidateStatic();
        self.metal_eligible = false;
        if (self.w13_gu_raw.len > 0) allocator.free(self.w13_gu_raw);
        if (self.w13_out_term.len > 0) allocator.free(self.w13_out_term);
        if (self.w13_x_q.len > 0) allocator.free(self.w13_x_q);
        self.w13_gu_raw = &.{};
        self.w13_out_term = &.{};
        self.w13_x_q = &.{};
        self.w13_cache_mode = .none;
        self.w13_cache_valid = false;
        self.w13_any_outliers = false;
        self.w13_any_complex = false;
        self.cache_experts_ptr = null;
        self.cache_seqs_ptr = null;
    }

    pub fn deinit(self: *QadWorkspace, allocator: Allocator) void {
        self.resetW13Cache(allocator);
        self.metal_state.deinit();
        if (self.metal_pair_exp.len > 0) allocator.free(self.metal_pair_exp);
        if (self.metal_tok_dst_p.len > 0) allocator.free(self.metal_tok_dst_p);
        if (self.metal_tok_exp.len > 0) allocator.free(self.metal_tok_exp);
        if (self.metal_tok_rw.len > 0) allocator.free(self.metal_tok_rw);
        if (self.metal_tiles.len > 0) allocator.free(self.metal_tiles);
        if (self.metal_w13_rs.len > 0) allocator.free(self.metal_w13_rs);
        if (self.metal_w2_rs.len > 0) allocator.free(self.metal_w2_rs);
        if (self.metal_w13_grad.len > 0) allocator.free(self.metal_w13_grad);
        if (self.metal_w2_grad.len > 0) allocator.free(self.metal_w2_grad);
        for (self.workers) |*w| w.deinit(allocator);
        if (self.workers.len > 0) allocator.free(self.workers);
        if (self.counts.len > 0) allocator.free(self.counts);
        if (self.offsets.len > 0) allocator.free(self.offsets);
        if (self.cursors.len > 0) allocator.free(self.cursors);
        if (self.tok_idx.len > 0) allocator.free(self.tok_idx);
        if (self.pair_src.len > 0) allocator.free(self.pair_src);
        if (self.pair_rw.len > 0) allocator.free(self.pair_rw);
        if (self.r_sum.len > 0) allocator.free(self.r_sum);
        if (self.g_rs.len > 0) allocator.free(self.g_rs);
        if (self.gu_save.len > 0) allocator.free(self.gu_save);
        if (self.gu_raw_save.len > 0) allocator.free(self.gu_raw_save);
        if (self.y_raw_save.len > 0) allocator.free(self.y_raw_save);
        if (self.mid_g_save.len > 0) allocator.free(self.mid_g_save);
        self.* = .{};
    }

    fn ensureSlice(comptime T: type, allocator: Allocator, slot: *[]T, need: usize) !void {
        if (slot.len >= need) return;
        const next = try allocator.alloc(T, need);
        if (slot.len > 0) allocator.free(slot.*);
        slot.* = next;
    }

    fn ensureWorkers(self: *QadWorkspace, allocator: Allocator, n_workers: usize, cap: usize, h: usize, inter: usize, need_grad: bool) !void {
        if (self.workers.len < n_workers) {
            const old_len = self.workers.len;
            const nw = try allocator.alloc(WorkerScratch, n_workers);
            for (0..old_len) |i| nw[i] = self.workers[i];
            for (old_len..n_workers) |i| nw[i] = .{};
            if (old_len > 0) allocator.free(self.workers);
            self.workers = nw;
        }
        for (self.workers[0..n_workers]) |*w| {
            try w.ensure(allocator, cap, h, inter, need_grad);
        }
    }

    fn ensureCapacity(
        self: *QadWorkspace,
        allocator: Allocator,
        n_exp: usize,
        total_tok: usize,
        total_pairs: usize,
        h: usize,
        inter: usize,
        compute_grad: bool,
        need_gu_save: bool,
        need_gu_raw_save: bool,
    ) !void {
        try ensureSlice(usize, allocator, &self.counts, n_exp);
        try ensureSlice(usize, allocator, &self.offsets, n_exp + 1);
        try ensureSlice(usize, allocator, &self.cursors, n_exp);
        try ensureSlice(u32, allocator, &self.tok_idx, total_pairs);
        try ensureSlice(u32, allocator, &self.pair_src, total_pairs);
        try ensureSlice(f32, allocator, &self.pair_rw, total_pairs);
        try ensureSlice(f32, allocator, &self.r_sum, total_tok * h);
        try ensureSlice(f32, allocator, &self.g_rs, total_tok * h);
        if (compute_grad) {
            if (need_gu_save) try ensureSlice(f32, allocator, &self.gu_save, total_pairs * 2 * inter);
            if (need_gu_raw_save) try ensureSlice(f32, allocator, &self.gu_raw_save, total_pairs * 2 * inter);
            try ensureSlice(f32, allocator, &self.y_raw_save, total_pairs * h);
            try ensureSlice(f32, allocator, &self.mid_g_save, total_pairs * inter);
        }
    }

    fn cacheMatches(self: *const QadWorkspace, experts: []const QuantExpertPair, seqs: []const FrozenPrefixSeq, h: usize, inter: usize, t_len: usize, top_k: usize) bool {
        if (!self.w13_cache_valid or experts.len == 0 or seqs.len == 0) return false;
        return self.cache_experts_ptr == experts.ptr and
            self.cache_experts_len == experts.len and
            self.cache_seqs_ptr == seqs.ptr and
            self.cache_seqs_len == seqs.len and
            self.cache_t_len == t_len and
            self.cache_h == h and
            self.cache_inter == inter and
            self.cache_top_k == top_k and
            self.cache_first_bi_ptr == seqs[0].blk_in.ptr and
            self.cache_first_ri_ptr == seqs[0].route_ids.ptr and
            self.cache_last_bi_ptr == seqs[seqs.len - 1].blk_in.ptr and
            self.cache_last_ri_ptr == seqs[seqs.len - 1].route_ids.ptr and
            self.cache_first_q_ptr == experts[0].w13.q_unit.ptr and
            self.cache_last_q_ptr == experts[experts.len - 1].w13.q_unit.ptr;
    }

    fn ensureFrozenW13Cache(
        self: *QadWorkspace,
        allocator: Allocator,
        experts: []const QuantExpertPair,
        seqs: []const FrozenPrefixSeq,
    ) !void {
        if (experts.len == 0 or seqs.len == 0) return;
        const n_exp = experts.len;
        const n_seqs = seqs.len;
        const t_len = seqs[0].seq_len;
        const h = seqs[0].hidden;
        const top_k = seqs[0].top_k;
        const inter = experts[0].w2.cols;
        const inter2 = 2 * inter;
        if (self.cacheMatches(experts, seqs, h, inter, t_len, top_k)) return;

        self.resetW13Cache(allocator);
        for (seqs) |*s| {
            if (s.seq_len != t_len or s.hidden != h or s.top_k != top_k) return error.InvalidInputShape;
        }

        var any_outliers = false;
        var any_complex = false;
        var all_metal_ok = true;
        const shared_rot_in: u16 = experts[0].w13.rot_in;
        var same_rot_in = true;
        for (experts) |*ep| {
            if (ep.w13.out_idx.len > 0) any_outliers = true;
            if (ep.w13.hasComplexOut()) any_complex = true;
            if (ep.w13.rot_in != shared_rot_in) same_rot_in = false;
            if (ep.w13.hasComplexOut() or ep.w2.hasComplexOut() or ep.w2.rot_in != 128) all_metal_ok = false;
        }
        self.metal_eligible = all_metal_ok;
        self.w13_any_outliers = any_outliers;
        self.w13_any_complex = any_complex;
        self.cache_experts_ptr = experts.ptr;
        self.cache_experts_len = n_exp;
        self.cache_seqs_ptr = seqs.ptr;
        self.cache_seqs_len = n_seqs;
        self.cache_t_len = t_len;
        self.cache_h = h;
        self.cache_inter = inter;
        self.cache_top_k = top_k;
        self.cache_first_bi_ptr = seqs[0].blk_in.ptr;
        self.cache_first_ri_ptr = seqs[0].route_ids.ptr;
        self.cache_last_bi_ptr = seqs[n_seqs - 1].blk_in.ptr;
        self.cache_last_ri_ptr = seqs[n_seqs - 1].route_ids.ptr;
        self.cache_first_q_ptr = experts[0].w13.q_unit.ptr;
        self.cache_last_q_ptr = experts[n_exp - 1].w13.q_unit.ptr;
        self.w13_cache_valid = true;

        if (self.w13_cache_max_bytes == 0) {
            self.w13_cache_mode = .none;
            return;
        }

        const total_tok = std.math.mul(usize, n_seqs, t_len) catch {
            self.w13_cache_mode = .none;
            return;
        };
        const total_pairs = std.math.mul(usize, total_tok, top_k) catch {
            self.w13_cache_mode = .none;
            return;
        };
        const gu_elems = std.math.mul(usize, total_pairs, inter2) catch {
            self.w13_cache_mode = .none;
            return;
        };
        const gu_bytes_one = std.math.mul(usize, gu_elems, @sizeOf(f32)) catch {
            self.w13_cache_mode = .none;
            return;
        };
        const gu_bytes_tot = if (any_outliers) (std.math.mul(usize, gu_bytes_one, 2) catch std.math.maxInt(usize)) else gu_bytes_one;

        if (gu_bytes_tot <= self.w13_cache_max_bytes) gu_blk: {
            self.w13_gu_raw = allocator.alloc(f32, gu_elems) catch break :gu_blk;
            errdefer {
                allocator.free(self.w13_gu_raw);
                self.w13_gu_raw = &.{};
            }
            if (any_outliers) {
                self.w13_out_term = allocator.alloc(f32, gu_elems) catch {
                    allocator.free(self.w13_gu_raw);
                    self.w13_gu_raw = &.{};
                    break :gu_blk;
                };
            }
            errdefer if (self.w13_out_term.len > 0) {
                allocator.free(self.w13_out_term);
                self.w13_out_term = &.{};
            };

            const counts = try allocator.alloc(usize, n_exp);
            defer allocator.free(counts);
            const offsets = try allocator.alloc(usize, n_exp + 1);
            defer allocator.free(offsets);
            const cursors = try allocator.alloc(usize, n_exp);
            defer allocator.free(cursors);
            const p_src = try allocator.alloc(u32, total_pairs);
            defer allocator.free(p_src);
            @memset(counts, 0);
            for (seqs) |*s| {
                for (s.route_ids) |eid| counts[eid] += 1;
            }
            offsets[0] = 0;
            for (0..n_exp) |e| offsets[e + 1] = offsets[e] + counts[e];
            @memcpy(cursors, offsets[0..n_exp]);
            for (seqs, 0..) |*s, si| {
                const base_p = si * t_len * top_k;
                for (0..t_len * top_k) |p| {
                    const e = s.route_ids[p];
                    const dst = cursors[e];
                    cursors[e] = dst + 1;
                    p_src[dst] = @intCast(base_p + p);
                }
            }

            var max_cnt: usize = 0;
            for (counts) |cnt| max_cnt = @max(max_cnt, cnt);
            if (max_cnt > 0) {
                const chunk_cap: usize = @min(max_cnt, @as(usize, 512));
                const n_workers: usize = if (n_exp >= 16 and total_tok >= 64) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
                try self.ensureWorkers(allocator, n_workers, chunk_cap, h, inter, false);

                const PreCtx = struct {
                    experts: []const QuantExpertPair,
                    seqs: []const FrozenPrefixSeq,
                    counts: []const usize,
                    offsets: []const usize,
                    p_src: []const u32,
                    workers: []WorkerScratch,
                    gu_raw: []f32,
                    out_term: []f32,
                    any_outliers: bool,
                    h: usize,
                    inter: usize,
                    t_len: usize,
                    top_k: usize,
                    chunk_cap: usize,
                    next_exp: std.atomic.Value(usize) = .init(0),

                    fn dispatch(raw: *anyopaque, wi: usize, _: usize) void {
                        const self_c: *@This() = @ptrCast(@alignCast(raw));
                        const w = &self_c.workers[wi];
                        const hh = self_c.h;
                        const i2_c = 2 * self_c.inter;
                        const cap = self_c.chunk_cap;
                        const pairs_per_seq = self_c.t_len * self_c.top_k;
                        while (true) {
                            const e = self_c.next_exp.fetchAdd(1, .monotonic);
                            if (e >= self_c.experts.len) break;
                            const total_e = self_c.counts[e];
                            if (total_e == 0) continue;
                            const s0 = self_c.offsets[e];
                            const ep = &self_c.experts[e].w13;
                            var off: usize = 0;
                            while (off < total_e) {
                                const m = @min(cap, total_e - off);
                                const p0 = s0 + off;
                                for (0..m) |i| {
                                    const sp: usize = self_c.p_src[p0 + i];
                                    const si = sp / pairs_per_seq;
                                    const t = (sp % pairs_per_seq) / self_c.top_k;
                                    @memcpy(w.x_e[i * hh ..][0..hh], self_c.seqs[si].blk_in[t * hh ..][0..hh]);
                                }
                                @memcpy(w.x_q[0 .. m * hh], w.x_e[0 .. m * hh]);
                                forwardFwhtRowsWithSignsF32(w.x_q[0 .. m * hh], m, hh, ep.rot_in, w.sgn_h);
                                q4_ops.rfsActPertokForwardNoGradFast(w.x_q[0 .. m * hh], m, hh, w.x_q[0 .. m * hh]);
                                q4_ops.matmulNt(w.x_q[0 .. m * hh], ep.q_unit, w.gu_tmp[0 .. m * i2_c], m, i2_c, hh);
                                for (0..m) |i| {
                                    const sp: usize = self_c.p_src[p0 + i];
                                    @memcpy(self_c.gu_raw[sp * i2_c ..][0..i2_c], w.gu_tmp[i * i2_c ..][0..i2_c]);
                                }
                                if (self_c.any_outliers) {
                                    if (ep.out_idx.len > 0) {
                                        const k_out = ep.out_idx.len;
                                        for (0..m) |i| {
                                            const sp: usize = self_c.p_src[p0 + i];
                                            const xt = w.x_e[i * hh ..][0..hh];
                                            const ot = self_c.out_term[sp * i2_c ..][0..i2_c];
                                            for (0..i2_c) |r| {
                                                const sc = ep.out_scale[r];
                                                var acc: f32 = 0.0;
                                                for (ep.out_idx, 0..) |col, j| {
                                                    acc += xt[col] * @as(f32, @floatFromInt(ep.out_w[r * k_out + j]));
                                                }
                                                ot[r] = acc * sc;
                                            }
                                        }
                                    } else {
                                        for (0..m) |i| {
                                            const sp: usize = self_c.p_src[p0 + i];
                                            @memset(self_c.out_term[sp * i2_c ..][0..i2_c], 0.0);
                                        }
                                    }
                                }
                                off += m;
                            }
                        }
                    }
                };
                var pctx = PreCtx{
                    .experts = experts,
                    .seqs = seqs,
                    .counts = counts,
                    .offsets = offsets,
                    .p_src = p_src,
                    .workers = self.workers[0..n_workers],
                    .gu_raw = self.w13_gu_raw,
                    .out_term = self.w13_out_term,
                    .any_outliers = any_outliers,
                    .h = h,
                    .inter = inter,
                    .t_len = t_len,
                    .top_k = top_k,
                    .chunk_cap = chunk_cap,
                };
                qad_pool.parallelDispatch(n_workers, &pctx, PreCtx.dispatch);
            }
            self.w13_cache_mode = .gu_raw;
            return;
        }

        // Fallback when gu_raw exceeds cap: cache rotated+quantized x_q once per token (4x-8x smaller).
        if (same_rot_in) {
            const xq_elems = std.math.mul(usize, total_tok, h) catch {
                self.w13_cache_mode = .none;
                return;
            };
            const xq_bytes = std.math.mul(usize, xq_elems, @sizeOf(f32)) catch {
                self.w13_cache_mode = .none;
                return;
            };
            if (xq_bytes <= self.w13_cache_max_bytes) xq_blk: {
                self.w13_x_q = allocator.alloc(f32, xq_elems) catch break :xq_blk;
                var sgn_buf: [2048]f32 = undefined;
                const sgn = if (h <= sgn_buf.len) sgn_buf[0..h] else try allocator.alloc(f32, h);
                defer if (h > sgn_buf.len) allocator.free(sgn);
                fillSignTable(sgn, hi2_v6.SEED_COL, 0);
                for (seqs, 0..) |*s, si| {
                    const dst = self.w13_x_q[si * t_len * h ..][0 .. t_len * h];
                    @memcpy(dst, s.blk_in);
                    forwardFwhtRowsWithSignsF32(dst, t_len, h, shared_rot_in, sgn);
                    q4_ops.rfsActPertokForwardNoGradFast(dst, t_len, h, dst);
                }
                self.w13_cache_mode = .x_q;
                return;
            }
        }
        self.w13_cache_mode = .none;
    }
};

/// Fused multi-sequence routed MoE forward + collapsed HC MSE + optional
/// `row_scale` backward across `idxs` in a single CSR expert pass (reusing `ws`
/// with zero per-call workspace thrash, frozen `w13` `gu_raw` caching, persistent
/// `qad_pool.parallelDispatch`, zero inner-loop heap allocs, and SIMD everywhere).
/// Returns the sum of per-sequence losses multiplied by `loss_scale`.
pub fn evalRoutedMoeMicrobatch(
    allocator: Allocator,
    ws: *QadWorkspace,
    experts: []QuantExpertPair,
    seqs: []const FrozenPrefixSeq,
    idxs: []const usize,
    rfs_a: f64,
    loss_scale: f64,
    compute_grad: bool,
) !f64 {
    if (idxs.len == 0) return 0.0;
    const n_exp = experts.len;
    const s_first = &seqs[idxs[0]];
    const h = s_first.hidden;
    const top_k = s_first.top_k;
    const t_len = s_first.seq_len;
    const inter = experts[0].w2.cols;
    const inter2 = 2 * inter;

    var total_tok: usize = 0;
    for (idxs) |si| {
        const s = &seqs[si];
        if (s.hidden != h or s.top_k != top_k or s.seq_len != t_len) return error.InvalidInputShape;
        total_tok += s.seq_len;
    }
    const total_pairs = total_tok * top_k;

    try ws.ensureFrozenW13Cache(allocator, experts, seqs);
    const cache_mode = ws.w13_cache_mode;
    const need_gu_save = compute_grad and (cache_mode != .gu_raw or ws.w13_any_complex);
    const need_gu_raw_save = compute_grad and (cache_mode != .gu_raw);

    try ws.ensureCapacity(allocator, n_exp, total_tok, total_pairs, h, inter, compute_grad, need_gu_save, need_gu_raw_save);

    const counts = ws.counts[0..n_exp];
    const offsets = ws.offsets[0 .. n_exp + 1];
    const cursors = ws.cursors[0..n_exp];
    const tok_idx = ws.tok_idx[0..total_pairs];
    const pair_src = ws.pair_src[0..total_pairs];
    const pair_rw = ws.pair_rw[0..total_pairs];
    const r_sum = ws.r_sum[0 .. total_tok * h];
    const g_rs = ws.g_rs[0 .. total_tok * h];

    @memset(counts, 0);
    for (idxs) |si| {
        for (seqs[si].route_ids) |eid| counts[eid] += 1;
    }
    offsets[0] = 0;
    for (0..n_exp) |e| offsets[e + 1] = offsets[e] + counts[e];
    @memcpy(cursors, offsets[0..n_exp]);

    for (idxs, 0..) |si, bi| {
        const s = &seqs[si];
        const base_tok = bi * t_len;
        const base_src_pair = si * t_len * top_k;
        for (0..t_len) |t| {
            const flat_t: u32 = @intCast(base_tok + t);
            const row_p0 = t * top_k;
            for (0..top_k) |kk| {
                const p = row_p0 + kk;
                const e = s.route_ids[p];
                const dst = cursors[e];
                cursors[e] = dst + 1;
                tok_idx[dst] = flat_t;
                pair_src[dst] = @intCast(base_src_pair + p);
                pair_rw[dst] = s.route_weights[p];
            }
        }
    }

    @memset(r_sum, 0.0);
    var max_cnt: usize = 0;
    for (counts) |cnt| max_cnt = @max(max_cnt, cnt);
    if (max_cnt == 0) return 0.0;

    // --- Fast Metal GPU path (single command buffer for full post-w13 step) ---
    if (cache_mode == .gu_raw and ws.metal_eligible and q4_metal.shouldTry(total_pairs, h, inter)) {
        const metal_loss = blk: {
            if (!ws.metal_state.valid_static) {
                const sgn_i = try allocator.alloc(f32, inter);
                defer allocator.free(sgn_i);
                fillSignTable(sgn_i, hi2_v6.SEED_COL, 0);
                const w2_qs = try allocator.alloc([]const f32, n_exp);
                defer allocator.free(w2_qs);
                const tr13 = try allocator.alloc(u8, n_exp);
                defer allocator.free(tr13);
                const tr2 = try allocator.alloc(u8, n_exp);
                defer allocator.free(tr2);
                for (experts, 0..) |*ep, e| {
                    w2_qs[e] = ep.w2.q_unit;
                    tr13[e] = if (ep.w13.isTrainable()) 1 else 0;
                    tr2[e] = if (ep.w2.isTrainable()) 1 else 0;
                }
                if (!ws.metal_state.ensureStatic(ws.w13_gu_raw, n_exp, h, inter, sgn_i, w2_qs, tr13, tr2)) break :blk null;
            }
            const tile_bm: usize = 32;
            var n_tiles: usize = 0;
            for (counts) |cnt| {
                if (cnt > 0) n_tiles += (cnt + tile_bm - 1) / tile_bm;
            }
            try QadWorkspace.ensureSlice(u32, allocator, &ws.metal_pair_exp, total_pairs);
            try QadWorkspace.ensureSlice(u32, allocator, &ws.metal_tok_dst_p, total_pairs);
            try QadWorkspace.ensureSlice(u32, allocator, &ws.metal_tok_exp, total_pairs);
            try QadWorkspace.ensureSlice(f32, allocator, &ws.metal_tok_rw, total_pairs);
            try QadWorkspace.ensureSlice(q4_metal.TileDesc, allocator, &ws.metal_tiles, @max(n_tiles, 1));
            try QadWorkspace.ensureSlice(f32, allocator, &ws.metal_w13_rs, n_exp * inter2);
            try QadWorkspace.ensureSlice(f32, allocator, &ws.metal_w2_rs, n_exp * h);
            try QadWorkspace.ensureSlice(f32, allocator, &ws.metal_w13_grad, n_exp * inter2);
            try QadWorkspace.ensureSlice(f32, allocator, &ws.metal_w2_grad, n_exp * h);

            // Upload y_star and alpha_sum directly into storageModeShared Metal buffers (single copy!).
            const ys_slices = try allocator.alloc([]const f32, seqs.len);
            defer allocator.free(ys_slices);
            const as_slices = try allocator.alloc([]const f32, seqs.len);
            defer allocator.free(as_slices);
            for (seqs, 0..) |*s, si| {
                ys_slices[si] = s.y_star;
                as_slices[si] = s.alpha_sum;
            }
            if (!ws.metal_state.ensureYStarTarget(ys_slices, as_slices, idxs, t_len, h)) break :blk null;

            // Build tiles and pair_exp in CSR order, plus deterministic inverse map for token reduce.
            var ti: usize = 0;
            for (0..n_exp) |e| {
                const cnt = counts[e];
                if (cnt == 0) continue;
                const s0 = offsets[e];
                for (0..cnt) |i| ws.metal_pair_exp[s0 + i] = @intCast(e);
                var off: usize = 0;
                while (off < cnt) : (off += tile_bm) {
                    ws.metal_tiles[ti] = .{
                        .exp_id = @intCast(e),
                        .p_start = @intCast(s0 + off),
                        .m_len = @intCast(@min(tile_bm, cnt - off)),
                    };
                    ti += 1;
                }
            }
            @memcpy(cursors, offsets[0..n_exp]);
            for (idxs, 0..) |si, bi| {
                const s = &seqs[si];
                const base_tok = bi * t_len;
                for (0..t_len) |t| {
                    const flat_t = base_tok + t;
                    const t_base = flat_t * top_k;
                    for (0..top_k) |kk| {
                        const p = t * top_k + kk;
                        const e = s.route_ids[p];
                        const dst = cursors[e];
                        cursors[e] = dst + 1;
                        ws.metal_tok_dst_p[t_base + kk] = @intCast(dst);
                        ws.metal_tok_exp[t_base + kk] = @intCast(e);
                        ws.metal_tok_rw[t_base + kk] = s.route_weights[p];
                    }
                }
            }
            for (experts, 0..) |*ep, e| {
                @memcpy(ws.metal_w13_rs[e * inter2 ..][0..inter2], ep.w13.row_scale);
                @memcpy(ws.metal_w2_rs[e * h ..][0..h], ep.w2.row_scale);
                if (compute_grad) {
                    @memcpy(ws.metal_w13_grad[e * inter2 ..][0..inter2], ep.w13.grad_row_scale);
                    @memcpy(ws.metal_w2_grad[e * h ..][0..h], ep.w2.grad_row_scale);
                }
            }
            const res = ws.metal_state.runStep(.{
                .n_exp = n_exp,
                .total_tok = total_tok,
                .total_pairs = total_pairs,
                .t_len = t_len,
                .h = h,
                .inter = inter,
                .top_k = top_k,
                .rfs_a = rfs_a,
                .loss_scale = loss_scale,
                .compute_grad = compute_grad,
                .counts = counts,
                .offsets = offsets,
                .tok_idx = tok_idx,
                .pair_src = pair_src,
                .pair_exp = ws.metal_pair_exp[0..total_pairs],
                .pair_rw = pair_rw,
                .tok_dst_p = ws.metal_tok_dst_p[0..total_pairs],
                .tok_exp = ws.metal_tok_exp[0..total_pairs],
                .tok_rw = ws.metal_tok_rw[0..total_pairs],
                .tiles = ws.metal_tiles[0..ti],
                .w13_rs_flat = ws.metal_w13_rs[0 .. n_exp * inter2],
                .w2_rs_flat = ws.metal_w2_rs[0 .. n_exp * h],
                .w13_grad_flat = ws.metal_w13_grad[0 .. n_exp * inter2],
                .w2_grad_flat = ws.metal_w2_grad[0 .. n_exp * h],
            });
            if (res != null and compute_grad) {
                for (experts, 0..) |*ep, e| {
                    @memcpy(ep.w13.grad_row_scale, ws.metal_w13_grad[e * inter2 ..][0..inter2]);
                    @memcpy(ep.w2.grad_row_scale, ws.metal_w2_grad[e * h ..][0..h]);
                }
            }
            break :blk res;
        };
        if (metal_loss) |ml| return ml;
    }

    const n_workers: usize = if (n_exp >= 16 and total_tok >= 64) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
    const chunk_cap: usize = @min(max_cnt, @as(usize, 512));
    try ws.ensureWorkers(allocator, n_workers, chunk_cap, h, inter, compute_grad);

    var empty_f32: [0]f32 = .{};
    const gu_save: []f32 = if (need_gu_save) ws.gu_save[0 .. total_pairs * inter2] else empty_f32[0..];
    const gu_raw_save: []f32 = if (need_gu_raw_save) ws.gu_raw_save[0 .. total_pairs * inter2] else empty_f32[0..];
    const y_raw_save: []f32 = if (compute_grad) ws.y_raw_save[0 .. total_pairs * h] else empty_f32[0..];
    const mid_g_save: []f32 = if (compute_grad) ws.mid_g_save[0 .. total_pairs * inter] else empty_f32[0..];

    const FwdCtx = struct {
        experts: []QuantExpertPair,
        seqs: []const FrozenPrefixSeq,
        idxs: []const usize,
        counts: []const usize,
        offsets: []const usize,
        tok_idx: []const u32,
        pair_src: []const u32,
        pair_rw: []const f32,
        r_sum: []f32,
        tok_locks: *[1024]std.atomic.Value(u8),
        workers: []WorkerScratch,
        cache_mode: W13CacheMode,
        w13_gu_raw: []const f32,
        w13_out_term: []const f32,
        w13_any_outliers: bool,
        w13_x_q: []const f32,
        rfs_a: f64,
        h: usize,
        inter: usize,
        t_len: usize,
        chunk_cap: usize,
        compute_grad: bool,
        gu_save: []f32,
        gu_raw_save: []f32,
        y_raw_save: []f32,
        mid_g_save: []f32,
        next_exp: std.atomic.Value(usize) = .init(0),

        fn dispatch(raw: *anyopaque, wi: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const V8 = @Vector(8, f32);
            const w = &self.workers[wi];
            const hh = self.h;
            const ii = self.inter;
            const i2_c = 2 * ii;
            const cap = self.chunk_cap;
            const t_len_c = self.t_len;

            while (true) {
                const e = self.next_exp.fetchAdd(1, .monotonic);
                if (e >= self.experts.len) break;
                const total_e = self.counts[e];
                if (total_e == 0) continue;
                const s0 = self.offsets[e];
                const ep = &self.experts[e];
                const w13_complex = ep.w13.hasComplexOut();
                var off: usize = 0;
                while (off < total_e) {
                    const m = @min(cap, total_e - off);
                    const p0 = s0 + off;
                    const mid_e = w.mid_e[0 .. m * ii];

                    // --- w13 + SwiGLU forward ---
                    if (self.cache_mode == .gu_raw and !w13_complex) {
                        const rs_g = ep.w13.row_scale[0..ii];
                        const rs_u = ep.w13.row_scale[ii..i2_c];
                        for (0..m) |i| {
                            const sp: usize = self.pair_src[p0 + i];
                            const gr = self.w13_gu_raw[sp * i2_c ..][0..i2_c];
                            q4_ops.scaledSwigluFwdRow(gr[0..ii], gr[ii..i2_c], rs_g, rs_u, mid_e[i * ii ..][0..ii]);
                        }
                    } else if (self.cache_mode == .gu_raw) {
                        const gu_out = if (self.compute_grad) self.gu_save[p0 * i2_c ..][0 .. m * i2_c] else w.gu_tmp[0 .. m * i2_c];
                        const rs = ep.w13.row_scale;
                        for (0..m) |i| {
                            const sp: usize = self.pair_src[p0 + i];
                            const gr = self.w13_gu_raw[sp * i2_c ..][0..i2_c];
                            const yo = gu_out[i * i2_c ..][0..i2_c];
                            var r: usize = 0;
                            while (r + 8 <= i2_c) : (r += 8) {
                                yo[r..][0..8].* = @as(V8, gr[r..][0..8].*) * @as(V8, rs[r..][0..8].*);
                            }
                            while (r < i2_c) : (r += 1) yo[r] = gr[r] * rs[r];
                        }
                        if (ep.w13.rot_out > 1) {
                            inverseFwhtRowsWithSignsF32(gu_out, m, i2_c, ep.w13.rot_out, w.sgn_out_2i);
                        }
                        if (ep.w13.out_idx.len > 0 and self.w13_any_outliers) {
                            for (0..m) |i| {
                                const sp: usize = self.pair_src[p0 + i];
                                const ot = self.w13_out_term[sp * i2_c ..][0..i2_c];
                                const yo = gu_out[i * i2_c ..][0..i2_c];
                                var r: usize = 0;
                                while (r + 8 <= i2_c) : (r += 8) {
                                    yo[r..][0..8].* = @as(V8, yo[r..][0..8].*) + @as(V8, ot[r..][0..8].*);
                                }
                                while (r < i2_c) : (r += 1) yo[r] += ot[r];
                            }
                        }
                        for (0..m) |i| {
                            const g = gu_out[i * i2_c ..][0..ii];
                            const u = gu_out[i * i2_c + ii ..][0..ii];
                            q4_ops.swigluFwdRow(g, u, mid_e[i * ii ..][0..ii]);
                        }
                    } else {
                        const x_e = w.x_e[0 .. m * hh];
                        const x_q = w.x_q[0 .. m * hh];
                        if (self.cache_mode == .x_q) {
                            for (0..m) |i| {
                                const flat_t = self.tok_idx[p0 + i];
                                const bi = flat_t / t_len_c;
                                const t = flat_t % t_len_c;
                                const si = self.idxs[bi];
                                @memcpy(x_q[i * hh ..][0..hh], self.w13_x_q[(si * t_len_c + t) * hh ..][0..hh]);
                                if (ep.w13.out_idx.len > 0) {
                                    @memcpy(x_e[i * hh ..][0..hh], self.seqs[si].blk_in[t * hh ..][0..hh]);
                                }
                            }
                        } else {
                            for (0..m) |i| {
                                const flat_t = self.tok_idx[p0 + i];
                                const bi = flat_t / t_len_c;
                                const t = flat_t % t_len_c;
                                @memcpy(x_e[i * hh ..][0..hh], self.seqs[self.idxs[bi]].blk_in[t * hh ..][0..hh]);
                            }
                            @memcpy(x_q, x_e);
                            forwardFwhtRowsWithSignsF32(x_q, m, hh, ep.w13.rot_in, w.sgn_h);
                            q4_ops.rfsActPertokForwardNoGradFast(x_q, m, hh, x_q);
                        }
                        const gu_out = if (self.compute_grad) self.gu_save[p0 * i2_c ..][0 .. m * i2_c] else w.gu_tmp[0 .. m * i2_c];
                        const gu_raw = if (self.compute_grad) self.gu_raw_save[p0 * i2_c ..][0 .. m * i2_c] else w.gu_tmp[0 .. m * i2_c];
                        q4_ops.matmulNt(x_q, ep.w13.q_unit, gu_raw, m, i2_c, hh);
                        const rs = ep.w13.row_scale;
                        for (0..m) |i| {
                            const gr = gu_raw[i * i2_c ..][0..i2_c];
                            const yo = gu_out[i * i2_c ..][0..i2_c];
                            var r: usize = 0;
                            while (r + 8 <= i2_c) : (r += 8) {
                                yo[r..][0..8].* = @as(V8, gr[r..][0..8].*) * @as(V8, rs[r..][0..8].*);
                            }
                            while (r < i2_c) : (r += 1) yo[r] = gr[r] * rs[r];
                        }
                        if (ep.w13.rot_out > 1) {
                            inverseFwhtRowsWithSignsF32(gu_out, m, i2_c, ep.w13.rot_out, w.sgn_out_2i);
                        }
                        if (ep.w13.out_idx.len > 0) {
                            const k_out = ep.w13.out_idx.len;
                            for (0..m) |i| {
                                const xt = x_e[i * hh ..][0..hh];
                                const yo = gu_out[i * i2_c ..][0..i2_c];
                                for (0..i2_c) |r| {
                                    const sc = ep.w13.out_scale[r];
                                    var acc: f32 = 0.0;
                                    for (ep.w13.out_idx, 0..) |col, j| {
                                        acc += xt[col] * @as(f32, @floatFromInt(ep.w13.out_w[r * k_out + j]));
                                    }
                                    yo[r] += acc * sc;
                                }
                            }
                        }
                        for (0..m) |i| {
                            const g = gu_out[i * i2_c ..][0..ii];
                            const u = gu_out[i * i2_c + ii ..][0..ii];
                            q4_ops.swigluFwdRow(g, u, mid_e[i * ii ..][0..ii]);
                        }
                    }

                    // --- w2 forward (zero-alloc) ---
                    const w2 = &ep.w2;
                    const mid_q = w.mid_q[0 .. m * ii];
                    const y_e = w.y_e[0 .. m * hh];
                    if (w2.out_idx.len > 0) {
                        // Preserve un-rotated mid_e in mid_q when outliers need raw input; handle below.
                        @memcpy(mid_q, mid_e);
                    }
                    const mid_rot: []f32 = if (w2.out_idx.len > 0) mid_q else mid_e;
                    forwardFwhtRowsWithSignsF32(mid_rot, m, ii, w2.rot_in, w.sgn_i);
                    if (self.compute_grad) {
                        q4_ops.rfsActPertokForwardFast(mid_rot, m, ii, self.rfs_a, mid_rot, self.mid_g_save[p0 * ii ..][0 .. m * ii]);
                    } else {
                        q4_ops.rfsActPertokForwardNoGradFast(mid_rot, m, ii, mid_rot);
                    }
                    const y_raw = if (self.compute_grad) self.y_raw_save[p0 * hh ..][0 .. m * hh] else y_e;
                    q4_ops.matmulNt(mid_rot, w2.q_unit, y_raw, m, hh, ii);
                    const rs2 = w2.row_scale;
                    for (0..m) |i| {
                        const yr = y_raw[i * hh ..][0..hh];
                        const yo = y_e[i * hh ..][0..hh];
                        var r: usize = 0;
                        while (r + 8 <= hh) : (r += 8) {
                            yo[r..][0..8].* = @as(V8, yr[r..][0..8].*) * @as(V8, rs2[r..][0..8].*);
                        }
                        while (r < hh) : (r += 1) yo[r] = yr[r] * rs2[r];
                    }
                    if (w2.rot_out > 1) {
                        inverseFwhtRowsWithSignsF32(y_e, m, hh, w2.rot_out, w.sgn_out_h);
                    }
                    if (w2.out_idx.len > 0) {
                        const k_out = w2.out_idx.len;
                        for (0..m) |i| {
                            const xt = mid_e[i * ii ..][0..ii];
                            const yo = y_e[i * hh ..][0..hh];
                            for (0..hh) |r| {
                                const sc = w2.out_scale[r];
                                var acc: f32 = 0.0;
                                for (w2.out_idx, 0..) |col, j| {
                                    acc += xt[col] * @as(f32, @floatFromInt(w2.out_w[r * k_out + j]));
                                }
                                yo[r] += acc * sc;
                            }
                        }
                    }

                    // --- striped spinlock SIMD scatter-add into r_sum ---
                    for (0..m) |i| {
                        const flat_t = self.tok_idx[p0 + i];
                        const rw: f32 = self.pair_rw[p0 + i];
                        const rw_v: V8 = @splat(rw);
                        const src = y_e[i * hh ..][0..hh];
                        const dst = self.r_sum[flat_t * hh ..][0..hh];
                        const lk = &self.tok_locks[flat_t & 1023];
                        while (lk.swap(1, .acquire) != 0) std.atomic.spinLoopHint();
                        defer lk.store(0, .release);
                        var d: usize = 0;
                        while (d + 8 <= hh) : (d += 8) {
                            dst[d..][0..8].* = @as(V8, dst[d..][0..8].*) + rw_v * @as(V8, src[d..][0..8].*);
                        }
                        while (d < hh) : (d += 1) dst[d] += rw * src[d];
                    }
                    off += m;
                }
            }
        }
    };

    var fctx = FwdCtx{
        .experts = experts,
        .seqs = seqs,
        .idxs = idxs,
        .counts = counts,
        .offsets = offsets,
        .tok_idx = tok_idx,
        .pair_src = pair_src,
        .pair_rw = pair_rw,
        .r_sum = r_sum,
        .tok_locks = &ws.tok_locks,
        .workers = ws.workers[0..n_workers],
        .cache_mode = cache_mode,
        .w13_gu_raw = ws.w13_gu_raw,
        .w13_out_term = ws.w13_out_term,
        .w13_any_outliers = ws.w13_any_outliers,
        .w13_x_q = ws.w13_x_q,
        .rfs_a = rfs_a,
        .h = h,
        .inter = inter,
        .t_len = t_len,
        .chunk_cap = chunk_cap,
        .compute_grad = compute_grad,
        .gu_save = gu_save,
        .gu_raw_save = gu_raw_save,
        .y_raw_save = y_raw_save,
        .mid_g_save = mid_g_save,
    };
    qad_pool.parallelDispatch(n_workers, &fctx, FwdCtx.dispatch);

    var total_loss: f64 = 0.0;
    const inv_tok: f64 = 1.0 / @as(f64, @floatFromInt(t_len * h));
    const V4f = @Vector(4, f32);
    const V4d = @Vector(4, f64);
    const two_inv: f64 = 2.0 * inv_tok * loss_scale;
    for (idxs, 0..) |si, bi| {
        const s = &seqs[si];
        const base_tok = bi * t_len;
        for (0..t_len) |t| {
            const flat_t = base_tok + t;
            const asum: f64 = s.alpha_sum[t];
            const w_loss: f64 = asum * inv_tok;
            const w_grad: f64 = asum * two_inv;
            const wl_v: V4d = @splat(w_loss);
            const wg_v: V4d = @splat(w_grad);
            const rs = r_sum[flat_t * h ..][0..h];
            const ys = s.y_star[t * h ..][0..h];
            const gr = g_rs[flat_t * h ..][0..h];
            var l_acc: V4d = @splat(0.0);
            var d: usize = 0;
            while (d + 4 <= h) : (d += 4) {
                const rsv: V4d = @floatCast(@as(V4f, rs[d..][0..4].*));
                const ysv: V4d = @floatCast(@as(V4f, ys[d..][0..4].*));
                const diff = rsv - ysv;
                l_acc += wl_v * diff * diff;
                gr[d..][0..4].* = @as(V4f, @floatCast(wg_v * diff));
            }
            total_loss += @reduce(.Add, l_acc);
            while (d < h) : (d += 1) {
                const diff = @as(f64, rs[d]) - @as(f64, ys[d]);
                total_loss += w_loss * diff * diff;
                gr[d] = @floatCast(w_grad * diff);
            }
        }
    }
    if (!compute_grad) return total_loss * loss_scale;

    const BwdCtx = struct {
        experts: []QuantExpertPair,
        counts: []const usize,
        offsets: []const usize,
        tok_idx: []const u32,
        pair_src: []const u32,
        pair_rw: []const f32,
        g_rs: []const f32,
        workers: []WorkerScratch,
        cache_mode: W13CacheMode,
        w13_gu_raw: []const f32,
        h: usize,
        inter: usize,
        chunk_cap: usize,
        gu_save: []const f32,
        gu_raw_save: []const f32,
        y_raw_save: []const f32,
        mid_g_save: []const f32,
        next_exp: std.atomic.Value(usize) = .init(0),

        fn dispatch(raw: *anyopaque, wi: usize, _: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const V8 = @Vector(8, f32);
            const V4f_b = @Vector(4, f32);
            const V4d_b = @Vector(4, f64);
            const w = &self.workers[wi];
            const hh = self.h;
            const ii = self.inter;
            const i2_c = 2 * ii;
            const cap = self.chunk_cap;

            while (true) {
                const e = self.next_exp.fetchAdd(1, .monotonic);
                if (e >= self.experts.len) break;
                const total_e = self.counts[e];
                if (total_e == 0) continue;
                const ep = &self.experts[e];
                const need_w13 = ep.w13.isTrainable();
                const train_w2 = ep.w2.isTrainable();
                if (!need_w13 and !train_w2) continue;
                const w13_complex = ep.w13.hasComplexOut();
                const s0 = self.offsets[e];
                var off: usize = 0;
                while (off < total_e) {
                    const m = @min(cap, total_e - off);
                    const p0 = s0 + off;
                    const g_ye = w.g_ye[0 .. m * hh];
                    const gy_sc = w.gy_sc[0 .. m * hh];
                    for (0..m) |i| {
                        const flat_t = self.tok_idx[p0 + i];
                        const rw: f32 = self.pair_rw[p0 + i];
                        const rw_v: V8 = @splat(rw);
                        const gr = self.g_rs[flat_t * hh ..][0..hh];
                        const gy = g_ye[i * hh ..][0..hh];
                        var d: usize = 0;
                        while (d + 8 <= hh) : (d += 8) {
                            gy[d..][0..8].* = rw_v * @as(V8, gr[d..][0..8].*);
                        }
                        while (d < hh) : (d += 1) gy[d] = rw * gr[d];
                    }

                    // --- w2 backward (zero-alloc) ---
                    const w2 = &ep.w2;
                    const gy_src: []const f32 = if (w2.rot_out > 1) blk: {
                        const gyr = w.gy_rot[0 .. m * hh];
                        @memcpy(gyr, g_ye);
                        forwardFwhtRowsWithSignsF32(gyr, m, hh, w2.rot_out, w.sgn_out_h);
                        break :blk gyr;
                    } else g_ye;

                    const acc_w2 = w.acc_f64[0..hh];
                    if (train_w2) @memset(acc_w2, 0.0);
                    const y_raw_e = self.y_raw_save[p0 * hh ..][0 .. m * hh];
                    for (0..m) |i| {
                        const gy = gy_src[i * hh ..][0..hh];
                        const yr = y_raw_e[i * hh ..][0..hh];
                        if (train_w2) {
                            var r: usize = 0;
                            while (r + 8 <= hh) : (r += 8) {
                                const g0: V4d_b = @floatCast(@as(V4f_b, gy[r..][0..4].*));
                                const g1: V4d_b = @floatCast(@as(V4f_b, gy[r + 4 ..][0..4].*));
                                const y0: V4d_b = @floatCast(@as(V4f_b, yr[r..][0..4].*));
                                const y1: V4d_b = @floatCast(@as(V4f_b, yr[r + 4 ..][0..4].*));
                                acc_w2[r..][0..4].* = @as(V4d_b, acc_w2[r..][0..4].*) + g0 * y0;
                                acc_w2[r + 4 ..][0..4].* = @as(V4d_b, acc_w2[r + 4 ..][0..4].*) + g1 * y1;
                            }
                            while (r < hh) : (r += 1) acc_w2[r] += @as(f64, gy[r]) * @as(f64, yr[r]);
                        }
                        if (need_w13) {
                            const gs = gy_sc[i * hh ..][0..hh];
                            var r: usize = 0;
                            while (r + 8 <= hh) : (r += 8) {
                                gs[r..][0..8].* = @as(V8, gy[r..][0..8].*) * @as(V8, w2.row_scale[r..][0..8].*);
                            }
                            while (r < hh) : (r += 1) gs[r] = gy[r] * w2.row_scale[r];
                        }
                    }
                    if (train_w2) {
                        for (0..hh) |r| {
                            w2.grad_row_scale[r] = @floatCast(@as(f64, w2.grad_row_scale[r]) + acc_w2[r]);
                        }
                    }

                    if (need_w13) {
                        const g_mid = w.g_mid[0 .. m * ii];
                        const mid_g = self.mid_g_save[p0 * ii ..][0 .. m * ii];
                        q4_ops.matmulNn(gy_sc, w2.q_unit, g_mid, m, ii, hh);
                        for (0..m) |i| {
                            const gx = g_mid[i * ii ..][0..ii];
                            const xg = mid_g[i * ii ..][0..ii];
                            var c: usize = 0;
                            while (c + 8 <= ii) : (c += 8) {
                                gx[c..][0..8].* = @as(V8, gx[c..][0..8].*) * @as(V8, xg[c..][0..8].*);
                            }
                            while (c < ii) : (c += 1) gx[c] *= xg[c];
                        }
                        inverseFwhtRowsWithSignsF32(g_mid, m, ii, w2.rot_in, w.sgn_i);
                        if (w2.out_idx.len > 0) {
                            const k_out = w2.out_idx.len;
                            for (0..m) |i| {
                                const gx = g_mid[i * ii ..][0..ii];
                                const gy = g_ye[i * hh ..][0..hh];
                                for (0..hh) |r| {
                                    const gy_sc_out = @as(f64, gy[r]) * @as(f64, w2.out_scale[r]);
                                    for (w2.out_idx, 0..) |col, j| {
                                        gx[col] = @floatCast(@as(f64, gx[col]) + gy_sc_out * @as(f64, @floatFromInt(w2.out_w[r * k_out + j])));
                                    }
                                }
                            }
                        }

                        // --- SwiGLU + w13 grad_row_scale backward (zero-alloc) ---
                        const acc_w13 = w.acc_f64[0..i2_c];
                        @memset(acc_w13, 0.0);
                        if (self.cache_mode == .gu_raw and !w13_complex) {
                            const rs_g = ep.w13.row_scale[0..ii];
                            const rs_u = ep.w13.row_scale[ii..i2_c];
                            for (0..m) |i| {
                                const sp: usize = self.pair_src[p0 + i];
                                const gr = self.w13_gu_raw[sp * i2_c ..][0..i2_c];
                                const gm = g_mid[i * ii ..][0..ii];
                                q4_ops.scaledSwigluBwdAccumRow(gr[0..ii], gr[ii..i2_c], rs_g, rs_u, gm, acc_w13[0..ii], acc_w13[ii..i2_c]);
                            }
                        } else {
                            const g_gu = w.g_gu[0 .. m * i2_c];
                            const gu_e = self.gu_save[p0 * i2_c ..][0 .. m * i2_c];
                            for (0..m) |i| {
                                const g = gu_e[i * i2_c ..][0..ii];
                                const u = gu_e[i * i2_c + ii ..][0..ii];
                                const gm = g_mid[i * ii ..][0..ii];
                                const gg = g_gu[i * i2_c ..][0..i2_c];
                                q4_ops.swigluBwdRow(g, u, gm, gg[0..ii], gg[ii..i2_c]);
                            }
                            if (ep.w13.rot_out > 1) {
                                forwardFwhtRowsWithSignsF32(g_gu, m, i2_c, ep.w13.rot_out, w.sgn_out_2i);
                            }
                            for (0..m) |i| {
                                const gg = g_gu[i * i2_c ..][0..i2_c];
                                const gr = if (self.cache_mode == .gu_raw)
                                    self.w13_gu_raw[@as(usize, self.pair_src[p0 + i]) * i2_c ..][0..i2_c]
                                else
                                    self.gu_raw_save[(p0 + i) * i2_c ..][0..i2_c];
                                var r: usize = 0;
                                while (r + 8 <= i2_c) : (r += 8) {
                                    const g0: V4d_b = @floatCast(@as(V4f_b, gg[r..][0..4].*));
                                    const g1: V4d_b = @floatCast(@as(V4f_b, gg[r + 4 ..][0..4].*));
                                    const y0: V4d_b = @floatCast(@as(V4f_b, gr[r..][0..4].*));
                                    const y1: V4d_b = @floatCast(@as(V4f_b, gr[r + 4 ..][0..4].*));
                                    acc_w13[r..][0..4].* = @as(V4d_b, acc_w13[r..][0..4].*) + g0 * y0;
                                    acc_w13[r + 4 ..][0..4].* = @as(V4d_b, acc_w13[r + 4 ..][0..4].*) + g1 * y1;
                                }
                                while (r < i2_c) : (r += 1) acc_w13[r] += @as(f64, gg[r]) * @as(f64, gr[r]);
                            }
                        }
                        for (0..i2_c) |r| {
                            ep.w13.grad_row_scale[r] = @floatCast(@as(f64, ep.w13.grad_row_scale[r]) + acc_w13[r]);
                        }
                    }
                    off += m;
                }
            }
        }
    };

    var bctx = BwdCtx{
        .experts = experts,
        .counts = counts,
        .offsets = offsets,
        .tok_idx = tok_idx,
        .pair_src = pair_src,
        .pair_rw = pair_rw,
        .g_rs = g_rs,
        .workers = ws.workers[0..n_workers],
        .cache_mode = cache_mode,
        .w13_gu_raw = ws.w13_gu_raw,
        .h = h,
        .inter = inter,
        .chunk_cap = chunk_cap,
        .gu_save = gu_save,
        .gu_raw_save = gu_raw_save,
        .y_raw_save = y_raw_save,
        .mid_g_save = mid_g_save,
    };
    qad_pool.parallelDispatch(n_workers, &bctx, BwdCtx.dispatch);
    return total_loss * loss_scale;
}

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

    const n_workers: usize = if (n_exp >= 16 and n_tok >= 64) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;

    var empty_f32: [0]f32 = .{};
    // Single-pass forward saves intermediates when `compute_grad == true`, cutting forward FLOPs ~2x.
    // `w13` never propagates `grad_x` past frozen routing, so `xg_save` and `w13` backward GEMM are omitted.
    const gu_save: []f32 = if (compute_grad) try allocator.alloc(f32, n_pairs * 2 * inter) else empty_f32[0..];
    defer if (compute_grad) allocator.free(gu_save);
    const gu_raw_save: []f32 = if (compute_grad) try allocator.alloc(f32, n_pairs * 2 * inter) else empty_f32[0..];
    defer if (compute_grad) allocator.free(gu_raw_save);
    const y_raw_save: []f32 = if (compute_grad) try allocator.alloc(f32, n_pairs * h) else empty_f32[0..];
    defer if (compute_grad) allocator.free(y_raw_save);
    const mid_g_save: []f32 = if (compute_grad) try allocator.alloc(f32, n_pairs * inter) else empty_f32[0..];
    defer if (compute_grad) allocator.free(mid_g_save);

    const FwdCtx = struct {
        alloc: Allocator,
        experts: []QuantExpertPair,
        seq: *const FrozenPrefixSeq,
        counts: []const usize,
        offsets: []const usize,
        tok_idx: []const u32,
        pair_rw: []const f32,
        rfs_a: f64,
        h: usize,
        inter: usize,
        max_cnt: usize,
        compute_grad: bool,
        gu_save: []f32,
        gu_raw_save: []f32,
        y_raw_save: []f32,
        mid_g_save: []f32,
        next_exp: std.atomic.Value(usize) = .init(0),
        err_flag: std.atomic.Value(bool) = .init(false),
        first_err: ?anyerror = null,

        fn recordErr(self: *@This(), e: anyerror) void {
            if (!self.err_flag.swap(true, .acq_rel)) self.first_err = e;
        }

        fn run(self: *@This(), r_loc: []f32) void {
            const a = self.alloc;
            const hh = self.h;
            const ii = self.inter;
            const mc = self.max_cnt;
            const x_e = a.alloc(f32, mc * hh) catch |e| return self.recordErr(e);
            defer a.free(x_e);
            var empty_gu: [0]f32 = .{};
            const gu_tmp: []f32 = if (!self.compute_grad) a.alloc(f32, mc * 2 * ii) catch |e| return self.recordErr(e) else empty_gu[0..];
            defer if (!self.compute_grad) a.free(gu_tmp);
            const mid_e = a.alloc(f32, mc * ii) catch |e| return self.recordErr(e);
            defer a.free(mid_e);
            const y_e = a.alloc(f32, mc * hh) catch |e| return self.recordErr(e);
            defer a.free(y_e);

            while (true) {
                const e = self.next_exp.fetchAdd(1, .monotonic);
                if (e >= self.experts.len or self.err_flag.load(.acquire)) break;
                const m = self.counts[e];
                if (m == 0) continue;
                const s0 = self.offsets[e];
                for (0..m) |i| {
                    const t = self.tok_idx[s0 + i];
                    @memcpy(x_e[i * hh ..][0..hh], self.seq.blk_in[t * hh ..][0..hh]);
                }
                const ep = &self.experts[e];
                const gu_out = if (self.compute_grad) self.gu_save[s0 * 2 * ii ..][0 .. m * 2 * ii] else gu_tmp[0 .. m * 2 * ii];
                const gu_raw_opt: ?[]f32 = if (self.compute_grad) self.gu_raw_save[s0 * 2 * ii ..][0 .. m * 2 * ii] else null;
                ep.w13.forwardBatch(a, x_e[0 .. m * hh], m, gu_out, gu_raw_opt, null, self.rfs_a) catch |err| return self.recordErr(err);
                for (0..m) |i| {
                    const g = gu_out[i * 2 * ii ..][0..ii];
                    const u = gu_out[i * 2 * ii + ii ..][0..ii];
                    const md = mid_e[i * ii ..][0..ii];
                    for (0..ii) |j| md[j] = @floatCast(q4_ops.siluF64(g[j]) * @as(f64, u[j]));
                }
                const y_raw_opt: ?[]f32 = if (self.compute_grad) self.y_raw_save[s0 * hh ..][0 .. m * hh] else null;
                const mid_g_opt: ?[]f32 = if (self.compute_grad) self.mid_g_save[s0 * ii ..][0 .. m * ii] else null;
                ep.w2.forwardBatch(a, mid_e[0 .. m * ii], m, y_e[0 .. m * hh], y_raw_opt, mid_g_opt, self.rfs_a) catch |err| return self.recordErr(err);
                for (0..m) |i| {
                    const t = self.tok_idx[s0 + i];
                    const rw: f32 = self.pair_rw[s0 + i];
                    const src = y_e[i * hh ..][0..hh];
                    const dst = r_loc[t * hh ..][0..hh];
                    for (0..hh) |d| dst[d] += rw * src[d];
                }
            }
        }
    };

    var fctx = FwdCtx{
        .alloc = allocator,
        .experts = experts,
        .seq = seq,
        .counts = counts,
        .offsets = offsets,
        .tok_idx = tok_idx,
        .pair_rw = pair_rw,
        .rfs_a = rfs_a,
        .h = h,
        .inter = inter,
        .max_cnt = max_cnt,
        .compute_grad = compute_grad,
        .gu_save = gu_save,
        .gu_raw_save = gu_raw_save,
        .y_raw_save = y_raw_save,
        .mid_g_save = mid_g_save,
    };

    if (n_workers == 1) {
        fctx.run(r_sum);
    } else {
        const r_locs = try allocator.alloc([]f32, n_workers);
        defer allocator.free(r_locs);
        var built_r: usize = 0;
        defer for (r_locs[0..built_r]) |rb| allocator.free(rb);
        for (0..n_workers) |wi| {
            r_locs[wi] = try allocator.alloc(f32, n_tok * h);
            @memset(r_locs[wi], 0.0);
            built_r = wi + 1;
        }
        const threads = try allocator.alloc(std.Thread, n_workers);
        defer allocator.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |th| th.join();
        for (0..n_workers) |wi| {
            threads[wi] = try std.Thread.spawn(.{}, FwdCtx.run, .{ &fctx, r_locs[wi] });
            spawned += 1;
        }
        for (threads) |th| th.join();
        spawned = 0;
        for (0..n_workers) |wi| {
            for (0..n_tok * h) |i| r_sum[i] += r_locs[wi][i];
        }
    }
    if (fctx.first_err) |e| return e;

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

    // Parallel backward: each expert exclusively owns `experts[e].{w13,w2}.grad_row_scale` (zero races!).
    const BwdCtx = struct {
        alloc: Allocator,
        experts: []QuantExpertPair,
        counts: []const usize,
        offsets: []const usize,
        tok_idx: []const u32,
        pair_rw: []const f32,
        g_rs: []const f32,
        h: usize,
        inter: usize,
        max_cnt: usize,
        gu_save: []const f32,
        gu_raw_save: []const f32,
        y_raw_save: []const f32,
        mid_g_save: []const f32,
        next_exp: std.atomic.Value(usize) = .init(0),
        err_flag: std.atomic.Value(bool) = .init(false),
        first_err: ?anyerror = null,

        fn recordErr(self: *@This(), e: anyerror) void {
            if (!self.err_flag.swap(true, .acq_rel)) self.first_err = e;
        }

        fn run(self: *@This()) void {
            const a = self.alloc;
            const hh = self.h;
            const ii = self.inter;
            const mc = self.max_cnt;
            const g_ye = a.alloc(f32, mc * hh) catch |e| return self.recordErr(e);
            defer a.free(g_ye);
            const g_mid = a.alloc(f32, mc * ii) catch |e| return self.recordErr(e);
            defer a.free(g_mid);
            const g_gu = a.alloc(f32, mc * 2 * ii) catch |e| return self.recordErr(e);
            defer a.free(g_gu);

            while (true) {
                const e = self.next_exp.fetchAdd(1, .monotonic);
                if (e >= self.experts.len or self.err_flag.load(.acquire)) break;
                const m = self.counts[e];
                if (m == 0) continue;
                const ep = &self.experts[e];
                const need_w13 = ep.w13.isTrainable();
                if (!need_w13 and !ep.w2.isTrainable()) continue;
                const s0 = self.offsets[e];
                for (0..m) |i| {
                    const t = self.tok_idx[s0 + i];
                    const rw: f32 = self.pair_rw[s0 + i];
                    const gr = self.g_rs[t * hh ..][0..hh];
                    const gy = g_ye[i * hh ..][0..hh];
                    for (0..hh) |d| gy[d] = rw * gr[d];
                }
                const g_mid_opt: ?[]f32 = if (need_w13) g_mid[0 .. m * ii] else null;
                const mid_g_opt: ?[]const f32 = if (need_w13) self.mid_g_save[s0 * ii ..][0 .. m * ii] else null;
                ep.w2.backwardBatch(a, g_ye[0 .. m * hh], m, self.y_raw_save[s0 * hh ..][0 .. m * hh], mid_g_opt, g_mid_opt) catch |err| return self.recordErr(err);
                if (!need_w13) continue;
                const gu_e = self.gu_save[s0 * 2 * ii ..][0 .. m * 2 * ii];
                for (0..m) |i| {
                    const g = gu_e[i * 2 * ii ..][0..ii];
                    const u = gu_e[i * 2 * ii + ii ..][0..ii];
                    const gm = g_mid[i * ii ..][0..ii];
                    const gg = g_gu[i * 2 * ii ..][0 .. 2 * ii];
                    for (0..ii) |j| {
                        gg[j] = @floatCast(@as(f64, gm[j]) * @as(f64, u[j]) * q4_ops.siluGradF64(g[j]));
                        gg[ii + j] = @floatCast(@as(f64, gm[j]) * q4_ops.siluF64(g[j]));
                    }
                }
                ep.w13.backwardBatch(a, g_gu[0 .. m * 2 * ii], m, self.gu_raw_save[s0 * 2 * ii ..][0 .. m * 2 * ii], null, null) catch |err| return self.recordErr(err);
            }
        }
    };

    var bctx = BwdCtx{
        .alloc = allocator,
        .experts = experts,
        .counts = counts,
        .offsets = offsets,
        .tok_idx = tok_idx,
        .pair_rw = pair_rw,
        .g_rs = g_rs,
        .h = h,
        .inter = inter,
        .max_cnt = max_cnt,
        .gu_save = gu_save,
        .gu_raw_save = gu_raw_save,
        .y_raw_save = y_raw_save,
        .mid_g_save = mid_g_save,
    };
    if (n_workers == 1) {
        bctx.run();
    } else {
        const threads = try allocator.alloc(std.Thread, n_workers);
        defer allocator.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |th| th.join();
        for (0..n_workers) |wi| {
            threads[wi] = try std.Thread.spawn(.{}, BwdCtx.run, .{&bctx});
            spawned += 1;
        }
        for (threads) |th| th.join();
        spawned = 0;
    }
    if (bctx.first_err) |e| return e;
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

test "qad-qwen4 evalRoutedMoeBatched multi-worker parity with single-token reference" {
    const alloc = std.testing.allocator;
    const n_exp: usize = 16;
    const n_tok: usize = 64;
    const h: usize = 128;
    const inter: usize = 128;
    var prng = std.Random.DefaultPrng.init(0xC0DECAFE);
    const rng = prng.random();

    const w13 = try alloc.alloc(f32, 2 * inter * h);
    defer alloc.free(w13);
    const w2 = try alloc.alloc(f32, h * inter);
    defer alloc.free(w2);
    for (w13) |*v| v.* = rng.floatNorm(f32) * 0.08;
    for (w2) |*v| v.* = rng.floatNorm(f32) * 0.08;

    var enc13 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
        .cid = q4_cfg.CID_U24_P3SUM_K3P5,
        .rot_in = 128,
        .k_out = 0,
        .beam_width = 16,
        .scale_iters = 0,
    }, 2 * inter, h, w13);
    defer enc13.deinit(alloc);
    var enc2 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
        .cid = q4_cfg.CID_U24_TRI_K4,
        .rot_in = 128,
        .k_out = 0,
        .beam_width = 16,
        .scale_iters = 0,
    }, h, inter, w2);
    defer enc2.deinit(alloc);

    const experts = try alloc.alloc(QuantExpertPair, n_exp);
    defer {
        for (experts) |*ep| ep.deinit(alloc);
        alloc.free(experts);
    }
    for (experts) |*ep| {
        ep.* = .{
            .w13 = try QuantExpertProj.fromEncoded(alloc, &enc13),
            .w2 = try QuantExpertProj.fromEncoded(alloc, &enc2),
        };
    }

    const x = try alloc.alloc(f32, n_tok * h);
    defer alloc.free(x);
    const y_star = try alloc.alloc(f32, n_tok * h);
    defer alloc.free(y_star);
    const asum = try alloc.alloc(f32, n_tok);
    defer alloc.free(asum);
    const rids = try alloc.alloc(u16, n_tok * 2);
    defer alloc.free(rids);
    const rwts = try alloc.alloc(f32, n_tok * 2);
    defer alloc.free(rwts);
    for (x) |*v| v.* = rng.floatNorm(f32) * 0.4;
    for (y_star) |*v| v.* = rng.floatNorm(f32) * 0.4;
    for (0..n_tok) |t| {
        asum[t] = 1.0 + 0.01 * @as(f32, @floatFromInt(t));
        rids[t * 2] = @intCast(t % n_exp);
        rids[t * 2 + 1] = @intCast((t * 3 + 5) % n_exp);
        rwts[t * 2] = 0.6;
        rwts[t * 2 + 1] = 0.4;
    }

    const seq = FrozenPrefixSeq{
        .seq_len = n_tok,
        .hidden = h,
        .top_k = 2,
        .blk_in = x,
        .route_ids = rids,
        .route_weights = rwts,
        .y_star = y_star,
        .alpha_sum = asum,
        .c_const = 0.0,
    };

    for ([_]f64{ 0.0, 0.06 }) |rfs_a| {
        for (experts) |*ep| {
            @memset(ep.w13.grad_row_scale, 0.0);
            @memset(ep.w2.grad_row_scale, 0.0);
        }
        const ref_loss = try evalRoutedMoeCollapsed(alloc, experts, &seq, rfs_a, 1.5, true);
        const saved_g13 = try alloc.alloc(f32, n_exp * 2 * inter);
        defer alloc.free(saved_g13);
        const saved_g2 = try alloc.alloc(f32, n_exp * h);
        defer alloc.free(saved_g2);
        for (experts, 0..) |*ep, e| {
            @memcpy(saved_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale);
            @memcpy(saved_g2[e * h ..][0..h], ep.w2.grad_row_scale);
            @memset(ep.w13.grad_row_scale, 0.0);
            @memset(ep.w2.grad_row_scale, 0.0);
        }

        const par_loss = try evalRoutedMoeBatched(alloc, experts, &seq, rfs_a, 1.5, true);
        var max_g13: f32 = 0.0;
        var max_g2: f32 = 0.0;
        for (experts, 0..) |*ep, e| {
            for (saved_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale) |a, b| {
                max_g13 = @max(max_g13, @abs(a - b));
            }
            for (saved_g2[e * h ..][0..h], ep.w2.grad_row_scale) |a, b| {
                max_g2 = @max(max_g2, @abs(a - b));
            }
        }
        try std.testing.expectApproxEqAbs(ref_loss, par_loss, 1e-4);
        // `rfs_a > 0` evaluates `cos(pi * (x_norm + q))`, so a 1-ULP `cblas_sgemm` rounding delta
        // across `m=1` vs batched `m>1` can flip one element's half-even rounding bin in `w13` grad.
        const g13_tol: f32 = if (rfs_a == 0.0) 1e-5 else 2e-3;
        try std.testing.expect(max_g13 <= g13_tol);
        try std.testing.expect(max_g2 <= 1e-5);
    }

    // Verify fused multi-sequence `evalRoutedMoeMicrobatch` matches serial `evalRoutedMoeCollapsed` sum.
    var seqs_mb: [4]FrozenPrefixSeq = undefined;
    var rids_mb: [4][]u16 = undefined;
    defer for (rids_mb) |b| alloc.free(b);
    for (0..4) |bi| {
        rids_mb[bi] = try alloc.dupe(u16, rids);
        for (rids_mb[bi]) |*rid| rid.* = @intCast((rid.* + bi * 3) % n_exp);
        seqs_mb[bi] = .{
            .seq_len = n_tok,
            .hidden = h,
            .top_k = 2,
            .blk_in = x,
            .route_ids = rids_mb[bi],
            .route_weights = rwts,
            .y_star = y_star,
            .alpha_sum = asum,
            .c_const = 0.0,
        };
    }
    const idxs_mb = [_]usize{ 0, 1, 2, 3 };
    for (experts) |*ep| {
        @memset(ep.w13.grad_row_scale, 0.0);
        @memset(ep.w2.grad_row_scale, 0.0);
    }
    var ref_mb_loss: f64 = 0.0;
    for (idxs_mb) |si| ref_mb_loss += try evalRoutedMoeCollapsed(alloc, experts, &seqs_mb[si], 0.0, 1.5, true);
    const saved_mb_g13 = try alloc.alloc(f32, n_exp * 2 * inter);
    defer alloc.free(saved_mb_g13);
    const saved_mb_g2 = try alloc.alloc(f32, n_exp * h);
    defer alloc.free(saved_mb_g2);
    for (experts, 0..) |*ep, e| {
        @memcpy(saved_mb_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale);
        @memcpy(saved_mb_g2[e * h ..][0..h], ep.w2.grad_row_scale);
        @memset(ep.w13.grad_row_scale, 0.0);
        @memset(ep.w2.grad_row_scale, 0.0);
    }
    var ws = QadWorkspace{};
    defer ws.deinit(alloc);
    const fused_mb_loss = try evalRoutedMoeMicrobatch(alloc, &ws, experts, &seqs_mb, &idxs_mb, 0.0, 1.5, true);
    try std.testing.expectApproxEqAbs(ref_mb_loss, fused_mb_loss, 1e-4);
    for (experts, 0..) |*ep, e| {
        for (saved_mb_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale) |a, b| {
            try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }
        for (saved_mb_g2[e * h ..][0..h], ep.w2.grad_row_scale) |a, b| {
            try std.testing.expectApproxEqAbs(a, b, 1e-4);
        }
    }
    // Verify no-grad fused eval matches `compute_grad=true` loss with zero workspace re-alloc errors.
    const fused_eval_loss = try evalRoutedMoeMicrobatch(alloc, &ws, experts, &seqs_mb, &idxs_mb, 0.0, 1.0, false);
    try std.testing.expectApproxEqAbs(ref_mb_loss / 1.5, fused_eval_loss, 1e-4);

    // Verify `rfsActPertokForwardNoGrad` is bit-identical to `rfsActPertokForward` `out_q`
    // and SIMD batched `forwardFwhtRowsF32`/`inverseFwhtRowsF32` match single-row helpers.
    const rfs_q_ref = try alloc.alloc(f32, x.len);
    defer alloc.free(rfs_q_ref);
    const rfs_g_ref = try alloc.alloc(f32, x.len);
    defer alloc.free(rfs_g_ref);
    const rfs_q_ng = try alloc.alloc(f32, x.len);
    defer alloc.free(rfs_q_ng);
    try qad_v6.rfsActPertokForward(x, n_tok, h, 0.06, rfs_q_ref, rfs_g_ref);
    try qad_v6.rfsActPertokForwardNoGrad(x, n_tok, h, rfs_q_ng);
    try std.testing.expectEqualSlices(f32, rfs_q_ref, rfs_q_ng);

    const fw_ref = try alloc.dupe(f32, x);
    defer alloc.free(fw_ref);
    const fw_bat = try alloc.dupe(f32, x);
    defer alloc.free(fw_bat);
    for (0..n_tok) |t| forwardFwhtInplaceF32(fw_ref[t * h ..][0..h], 128, hi2_v6.SEED_COL, 0);
    try forwardFwhtRowsF32(alloc, fw_bat, n_tok, h, 128, hi2_v6.SEED_COL, 0);
    for (fw_ref, fw_bat) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);
    for (0..n_tok) |t| inverseFwhtInplaceF32(fw_ref[t * h ..][0..h], 128, hi2_v6.SEED_COL, 0);
    try inverseFwhtRowsF32(alloc, fw_bat, n_tok, h, 128, hi2_v6.SEED_COL, 0);
    for (fw_ref, fw_bat) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);
}

test "qad_qwen4_layer SIMD fast ops + w13 cache modes (.gu_raw, .x_q, .none) with OUTER_SVH + k_out + rfs_a parity" {
    const alloc = std.testing.allocator;
    const V8 = @Vector(8, f32);

    // 1. Exhaustive half-integer banker's rounding check for roundHalfEvenVec8.
    var k: i32 = -254;
    while (k <= 254) : (k += 8) {
        var arr: [8]f32 = undefined;
        for (0..8) |j| {
            const kk = @min(k + @as(i32, @intCast(j)), 254);
            arr[j] = @as(f32, @floatFromInt(kk)) * 0.5;
        }
        const got: [8]f32 = q4_ops.roundHalfEvenVec8(@as(V8, arr));
        for (0..8) |j| {
            const exp: f32 = @floatCast(qad_v6.roundHalfEvenF64(@floatCast(arr[j])));
            try std.testing.expectEqual(exp, got[j]);
        }
    }

    // 2. rfsActPertokForwardFast / NoGradFast + SwiGLU SIMD parity vs scalar refs.
    var prng = std.Random.DefaultPrng.init(0x7E57_9AD1);
    const rng = prng.random();
    const n_tok: usize = 32;
    const h: usize = 128;
    const inter: usize = 128;
    const x = try alloc.alloc(f32, n_tok * h);
    defer alloc.free(x);
    for (x) |*v| v.* = rng.floatNorm(f32) * 3.0;
    const q_ref = try alloc.alloc(f32, x.len);
    defer alloc.free(q_ref);
    const g_ref = try alloc.alloc(f32, x.len);
    defer alloc.free(g_ref);
    const q_fast = try alloc.alloc(f32, x.len);
    defer alloc.free(q_fast);
    const g_fast = try alloc.alloc(f32, x.len);
    defer alloc.free(g_fast);
    try qad_v6.rfsActPertokForward(x, n_tok, h, 0.06, q_ref, g_ref);
    q4_ops.rfsActPertokForwardFast(x, n_tok, h, 0.06, q_fast, g_fast);
    try std.testing.expectEqualSlices(f32, q_ref, q_fast);
    for (g_ref, g_fast) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-5);
    @memset(q_fast, 0.0);
    q4_ops.rfsActPertokForwardNoGradFast(x, n_tok, h, q_fast);
    try std.testing.expectEqualSlices(f32, q_ref, q_fast);

    // 3. SwiGLU extreme values (must never produce NaN for |x| > 88).
    var g_ext = [_]f32{ -150.0, -90.0, -20.0, -0.5, 0.0, 0.5, 20.0, 150.0 };
    var u_ext = [_]f32{ 1.0, -2.0, 0.5, 1.5, -1.0, 2.0, -0.5, 1.0 };
    var m_ext: [8]f32 = undefined;
    q4_ops.swigluFwdRow(&g_ext, &u_ext, &m_ext);
    for (0..8) |i| {
        try std.testing.expect(std.math.isFinite(m_ext[i]));
        try std.testing.expectApproxEqAbs(q4_ops.siluF32(g_ext[i]) * u_ext[i], m_ext[i], 1e-5);
    }

    // 4. All 3 W13CacheModes (.gu_raw, .x_q, .none) with OUTER_SVH + k_out=4 + rfs_a=0.06.
    const n_exp: usize = 16;
    const w13 = try alloc.alloc(f32, 2 * inter * h);
    defer alloc.free(w13);
    const w2 = try alloc.alloc(f32, h * inter);
    defer alloc.free(w2);
    for (w13) |*v| v.* = rng.floatNorm(f32) * 0.08;
    for (w2) |*v| v.* = rng.floatNorm(f32) * 0.08;
    var enc13 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
        .cid = q4_cfg.CID_U24_P3SUM_K3P5,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 4,
        .beam_width = 16,
        .scale_iters = 0,
    }, 2 * inter, h, w13);
    defer enc13.deinit(alloc);
    var enc2 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
        .cid = q4_cfg.CID_U24_TRI_K4,
        .rot_in = 128,
        .rot_out = 128,
        .k_out = 0,
        .beam_width = 16,
        .scale_iters = 0,
    }, h, inter, w2);
    defer enc2.deinit(alloc);

    const experts = try alloc.alloc(QuantExpertPair, n_exp);
    defer {
        for (experts) |*ep| ep.deinit(alloc);
        alloc.free(experts);
    }
    for (experts) |*ep| {
        ep.* = .{
            .w13 = try QuantExpertProj.fromEncoded(alloc, &enc13),
            .w2 = try QuantExpertProj.fromEncoded(alloc, &enc2),
        };
    }

    const y_star = try alloc.alloc(f32, n_tok * h);
    defer alloc.free(y_star);
    const asum = try alloc.alloc(f32, n_tok);
    defer alloc.free(asum);
    const rwts = try alloc.alloc(f32, n_tok * 2);
    defer alloc.free(rwts);
    for (y_star) |*v| v.* = rng.floatNorm(f32) * 0.4;
    for (0..n_tok) |t| {
        asum[t] = 1.0 + 0.02 * @as(f32, @floatFromInt(t));
        rwts[t * 2] = 0.6;
        rwts[t * 2 + 1] = 0.4;
    }
    var seqs_mb: [4]FrozenPrefixSeq = undefined;
    var rids_mb: [4][]u16 = undefined;
    defer for (rids_mb) |b| alloc.free(b);
    for (0..4) |bi| {
        rids_mb[bi] = try alloc.alloc(u16, n_tok * 2);
        for (0..n_tok) |t| {
            rids_mb[bi][t * 2] = @intCast((t + bi * 3) % n_exp);
            rids_mb[bi][t * 2 + 1] = @intCast((t * 5 + bi + 1) % n_exp);
        }
        seqs_mb[bi] = .{
            .seq_len = n_tok,
            .hidden = h,
            .top_k = 2,
            .blk_in = x,
            .route_ids = rids_mb[bi],
            .route_weights = rwts,
            .y_star = y_star,
            .alpha_sum = asum,
            .c_const = 0.0,
        };
    }
    const idxs_mb = [_]usize{ 0, 1, 2, 3 };
    const xq_cap = 4 * n_tok * h * @sizeOf(f32);

    var ref_loss: f64 = 0.0;
    const ref_g13 = try alloc.alloc(f32, n_exp * 2 * inter);
    defer alloc.free(ref_g13);
    const ref_g2 = try alloc.alloc(f32, n_exp * h);
    defer alloc.free(ref_g2);

    // First run with .none (cap = 0) as baseline.
    for ([_]struct { cap: usize, expect: W13CacheMode }{
        .{ .cap = 0, .expect = .none },
        .{ .cap = xq_cap, .expect = .x_q },
        .{ .cap = DEFAULT_W13_CACHE_MAX_BYTES, .expect = .gu_raw },
    }) |tc| {
        var ws = QadWorkspace{ .w13_cache_max_bytes = tc.cap };
        defer ws.deinit(alloc);
        for (experts) |*ep| {
            @memset(ep.w13.grad_row_scale, 0.0);
            @memset(ep.w2.grad_row_scale, 0.0);
        }
        const loss = try evalRoutedMoeMicrobatch(alloc, &ws, experts, &seqs_mb, &idxs_mb, 0.06, 1.0, true);
        try std.testing.expectEqual(tc.expect, ws.w13_cache_mode);
        if (tc.expect == .none) {
            ref_loss = loss;
            for (experts, 0..) |*ep, e| {
                @memcpy(ref_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale);
                @memcpy(ref_g2[e * h ..][0..h], ep.w2.grad_row_scale);
            }
        } else {
            try std.testing.expectApproxEqAbs(ref_loss, loss, 1e-5);
            for (experts, 0..) |*ep, e| {
                for (ref_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale) |a, b| {
                    try std.testing.expectApproxEqAbs(a, b, 1e-5);
                }
                for (ref_g2[e * h ..][0..h], ep.w2.grad_row_scale) |a, b| {
                    try std.testing.expectApproxEqAbs(a, b, 1e-5);
                }
            }
        }
        // Verify updating row_scale reflects immediately in cached mode without stale cache.
        if (tc.expect == .gu_raw) {
            for (experts) |*ep| {
                for (ep.w13.row_scale) |*rs| rs.* *= 1.05;
                @memset(ep.w13.grad_row_scale, 0.0);
                @memset(ep.w2.grad_row_scale, 0.0);
            }
            const loss_scaled = try evalRoutedMoeMicrobatch(alloc, &ws, experts, &seqs_mb, &idxs_mb, 0.06, 1.0, true);
            var ws_fresh = QadWorkspace{ .w13_cache_max_bytes = 0 };
            defer ws_fresh.deinit(alloc);
            const saved_s13 = try alloc.alloc(f32, n_exp * 2 * inter);
            defer alloc.free(saved_s13);
            for (experts, 0..) |*ep, e| {
                @memcpy(saved_s13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale);
                @memset(ep.w13.grad_row_scale, 0.0);
                @memset(ep.w2.grad_row_scale, 0.0);
            }
            const loss_fresh = try evalRoutedMoeMicrobatch(alloc, &ws_fresh, experts, &seqs_mb, &idxs_mb, 0.06, 1.0, true);
            try std.testing.expectApproxEqAbs(loss_fresh, loss_scaled, 1e-5);
            for (experts, 0..) |*ep, e| {
                for (saved_s13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale) |a, b| {
                    try std.testing.expectApproxEqAbs(a, b, 1e-5);
                }
                for (ep.w13.row_scale) |*rs| rs.* /= 1.05;
            }
        }
    }

    // 5. Metal GPU parity test (rot_out=1, k_out=0, rfs_a=0.06 & 0.0) vs CPU reference.
    if (comptime @import("builtin").os.tag == .macos) {
        try std.testing.expect(q4_metal.metalAvailable());
    }
    if (q4_metal.metalAvailable()) {
        var enc13_m = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
            .cid = q4_cfg.CID_U24_P3SUM_K3P5,
            .rot_in = 128,
            .rot_out = 1,
            .k_out = 0,
            .beam_width = 16,
            .scale_iters = 0,
        }, 2 * inter, h, w13);
        defer enc13_m.deinit(alloc);
        var enc2_m = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
            .cid = q4_cfg.CID_U24_TRI_K4,
            .rot_in = 128,
            .rot_out = 1,
            .k_out = 0,
            .beam_width = 16,
            .scale_iters = 0,
        }, h, inter, w2);
        defer enc2_m.deinit(alloc);
        const m_exp = try alloc.alloc(QuantExpertPair, n_exp);
        defer {
            for (m_exp) |*ep| ep.deinit(alloc);
            alloc.free(m_exp);
        }
        for (m_exp) |*ep| {
            ep.* = .{
                .w13 = try QuantExpertProj.fromEncoded(alloc, &enc13_m),
                .w2 = try QuantExpertProj.fromEncoded(alloc, &enc2_m),
            };
        }
        // Check CPU path by passing cap=0 (.none), then Metal path with cap=DEFAULT.
        var ws_cpu = QadWorkspace{ .w13_cache_max_bytes = 0 };
        defer ws_cpu.deinit(alloc);
        var ws_gpu = QadWorkspace{};
        defer ws_gpu.deinit(alloc);
        for ([_]f64{ 0.0, 0.06 }) |ra| {
            for (m_exp) |*ep| {
                @memset(ep.w13.grad_row_scale, 0.0);
                @memset(ep.w2.grad_row_scale, 0.0);
            }
            const cpu_loss = try evalRoutedMoeMicrobatch(alloc, &ws_cpu, m_exp, &seqs_mb, &idxs_mb, ra, 1.5, true);
            for (m_exp, 0..) |*ep, e| {
                @memcpy(ref_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale);
                @memcpy(ref_g2[e * h ..][0..h], ep.w2.grad_row_scale);
                @memset(ep.w13.grad_row_scale, 0.0);
                @memset(ep.w2.grad_row_scale, 0.0);
            }
            const prev_calls = q4_metal.metalCalls();
            const gpu_loss = try evalRoutedMoeMicrobatch(alloc, &ws_gpu, m_exp, &seqs_mb, &idxs_mb, ra, 1.5, true);
            try std.testing.expect(q4_metal.metalCalls() > prev_calls);
            try std.testing.expectApproxEqAbs(cpu_loss, gpu_loss, 1e-5);
            var max_r13: f32 = 0.0;
            var max_r2: f32 = 0.0;
            var max_g2: f32 = 0.0;
            for (m_exp, 0..) |*ep, e| {
                for (ref_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale) |a, b| {
                    max_r13 = @max(max_r13, @abs(a - b) / @max(@abs(a), 1.0));
                }
                for (ref_g2[e * h ..][0..h], ep.w2.grad_row_scale) |a, b| {
                    const d = @abs(a - b);
                    max_g2 = @max(max_g2, d);
                    max_r2 = @max(max_r2, d / @max(@abs(a), 1.0));
                }
            }
            const r13_tol: f32 = if (ra == 0.0) 1e-5 else 2e-4;
            try std.testing.expect(max_r13 <= r13_tol);
            try std.testing.expect(max_r2 <= 1e-5);
            try std.testing.expect(max_g2 <= 1e-5);
        }
    }
}

test "QadWorkspace.ensureSlice preserves existing buffer on allocation failure" {
    const alloc = std.testing.allocator;
    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 1 });
    const fa = failing.allocator();

    var ws: QadWorkspace = .{};
    defer ws.deinit(fa);

    try QadWorkspace.ensureSlice(f32, fa, &ws.r_sum, 8);
    ws.r_sum[0] = 42.0;
    const old_ptr = ws.r_sum.ptr;
    const old_len = ws.r_sum.len;

    try std.testing.expectError(error.OutOfMemory, QadWorkspace.ensureSlice(f32, fa, &ws.r_sum, 32));
    try std.testing.expectEqual(old_ptr, ws.r_sum.ptr);
    try std.testing.expectEqual(old_len, ws.r_sum.len);
    try std.testing.expectEqual(@as(f32, 42.0), ws.r_sum[0]);
}
