// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Hessian second-moment accumulator and damped Cholesky inverse factor.
//! This is the first native piece of the GPTQ stream: it matches
//! `hi2/hessian.py` numerically and is independent of the tile encoder.

const std = @import("std");

pub const Hessian = struct {
    k: usize,
    h: []f64,
    n: usize,

    pub fn init(allocator: std.mem.Allocator, k: usize) !Hessian {
        const h = try allocator.alloc(f64, k * k);
        @memset(h, 0);
        return .{ .k = k, .h = h, .n = 0 };
    }

    pub fn deinit(self: *Hessian, allocator: std.mem.Allocator) void {
        allocator.free(self.h);
    }

    /// Add one input row `x[K]` to `sum x x^T`.
    pub fn addSample(self: *Hessian, x: []const f32) void {
        std.debug.assert(x.len == self.k);
        for (0..self.k) |i| {
            const xi: f64 = x[i];
            const row = self.h[i * self.k ..][0..self.k];
            for (0..self.k) |j| row[j] += xi * @as(f64, x[j]);
        }
        self.n += 1;
    }

    /// Add a batch of row-major `[n, K]` samples.
    pub fn addBatch(self: *Hessian, x: []const f32, n: usize) void {
        std.debug.assert(x.len == n * self.k);
        for (0..n) |s| self.addSample(x[s * self.k ..][0..self.k]);
    }

    pub fn mean(self: *const Hessian) []const f64 {
        return self.h;
    }
};

pub const InverseFactor = struct {
    k: usize,
    u: []f64,

    pub fn deinit(self: *InverseFactor, allocator: std.mem.Allocator) void {
        allocator.free(self.u);
    }
};

/// Damped upper Cholesky factor of `H^-1`, matching `inverse_factor`:
/// `(H + damp*mean(diag(H))*I)^-1 = U^T U`.
pub fn inverseFactor(
    allocator: std.mem.Allocator,
    h: []const f64,
    k: usize,
    damp: f64,
) !InverseFactor {
    if (h.len != k * k or k == 0) return error.InvalidHessianShape;
    const a = try allocator.alloc(f64, k * k);
    defer allocator.free(a);
    @memcpy(a, h);
    var diag_sum: f64 = 0;
    for (0..k) |i| diag_sum += h[i * k + i];
    const mean = @max(diag_sum / @as(f64, @floatFromInt(k)), 1e-12);

    var attempt: u32 = 0;
    while (attempt < 6) : (attempt += 1) {
        @memcpy(a, h);
        const d = damp * mean * std.math.pow(f64, 10, @floatFromInt(attempt));
        for (0..k) |i| a[i * k + i] = h[i * k + i] + d;
        if (choleskyLower(a, k)) {
            const inv = try invertLower(allocator, a, k);
            defer allocator.free(inv);
            // Hinv = Linv^T Linv.
            const hinv = try allocator.alloc(f64, k * k);
            defer allocator.free(hinv);
            for (0..k) |i| {
                for (0..k) |j| {
                    var s: f64 = 0;
                    for (0..k) |t| s += inv[t * k + i] * inv[t * k + j];
                    hinv[i * k + j] = s;
                }
            }
            const u = try allocator.alloc(f64, k * k);
            @memcpy(u, hinv);
            if (!choleskyLower(u, k)) {
                allocator.free(u);
                continue;
            }
            // Return the upper factor U such that A^-1 = U^T U.
            const out = try allocator.alloc(f64, k * k);
            for (0..k) |i| {
                for (0..k) |j| out[i * k + j] = if (j >= i) u[j * k + i] else 0;
            }
            allocator.free(u);
            return .{ .k = k, .u = out };
        }
    }
    return error.HessianNotFactorisable;
}

/// In-place lower Cholesky. Returns false if the matrix is not SPD.
fn choleskyLower(a: []f64, k: usize) bool {
    for (0..k) |i| {
        for (0..i + 1) |j| {
            var s = a[i * k + j];
            for (0..j) |p| s -= a[i * k + p] * a[j * k + p];
            if (i == j) {
                if (s <= 0) return false;
                a[i * k + j] = @sqrt(s);
            } else {
                a[i * k + j] = s / a[j * k + j];
            }
        }
    }
    return true;
}

/// In-place inverse of a lower-triangular matrix L.
fn invertLower(allocator: std.mem.Allocator, l: []const f64, k: usize) ![]f64 {
    const inv = try allocator.alloc(f64, k * k);
    @memset(inv, 0);
    for (0..k) |i| {
        inv[i * k + i] = 1.0 / l[i * k + i];
        for (0..i) |j| {
            var s: f64 = 0;
            for (j..i) |t| s += l[i * k + t] * inv[t * k + j];
            inv[i * k + j] = -s / l[i * k + i];
        }
    }
    return inv;
}

/// GPTQ error feedback for one already-quantized column `i`.
/// `w` is row-major `[rows, K]`, `hinv` is the dense `[K, K]` inverse Hessian.
pub fn updateRemainingColumns(
    w: []f64,
    rows: usize,
    k: usize,
    col: usize,
    err: []const f64,
    hinv: []const f64,
) void {
    std.debug.assert(w.len == rows * k and err.len == rows and hinv.len == k * k);
    if (col + 1 >= k) return;
    const h_ii = hinv[col * k + col];
    if (h_ii <= 0) return;
    for (0..rows) |r| {
        const e = err[r] / h_ii;
        const row = w[r * k ..][0..k];
        for (col + 1..k) |j| row[j] -= e * hinv[col * k + j];
    }
}

pub const LdlFactor = struct {
    k: usize,
    /// Lower unit-triangular factor L (`[k, k]` row-major) such that
    /// `H + damp*mean(diag(H))*I = L * diag(d) * L^T`.
    l: []f64,
    /// Strictly positive diagonal D (`[k]`).
    d: []f64,

    pub fn deinit(self: *LdlFactor, allocator: std.mem.Allocator) void {
        allocator.free(self.l);
        allocator.free(self.d);
    }
};

/// Damped lower unit-triangular LDL^T factor for right-to-left Block-LDLQ:
/// `H_d = L * diag(d) * L^T`, where `W_eff[:, b] = W[:, b] + sum_{j>b} (W[:, j] - W_q[:, j]) * L[j, b]`.
pub fn blockLdlFactor(
    allocator: std.mem.Allocator,
    h: []const f64,
    k: usize,
    damp: f64,
) !LdlFactor {
    if (h.len != k * k or k == 0) return error.InvalidHessianShape;
    var diag_sum: f64 = 0.0;
    for (0..k) |i| diag_sum += h[i * k + i];
    const mean_d = @max(diag_sum / @as(f64, @floatFromInt(k)), 1e-12);
    return blockLdlFactorAbs(allocator, h, k, damp * mean_d);
}

/// Same as `blockLdlFactor`, taking an explicit absolute diagonal damping term
/// `damp_abs` (used by block-diagonal `h_in_blocks` to match global `mean_diag`).
pub fn blockLdlFactorAbs(
    allocator: std.mem.Allocator,
    h: []const f64,
    k: usize,
    damp_abs: f64,
) !LdlFactor {
    if (h.len != k * k or k == 0) return error.InvalidHessianShape;
    const a = try allocator.alloc(f64, k * k);
    defer allocator.free(a);

    var attempt: u32 = 0;
    while (attempt < 6) : (attempt += 1) {
        @memcpy(a, h);
        const d_add = damp_abs * std.math.pow(f64, 10, @floatFromInt(attempt));
        for (0..k) |i| a[i * k + i] += d_add;
        if (choleskyLower(a, k)) {
            const l = try allocator.alloc(f64, k * k);
            errdefer allocator.free(l);
            const d = try allocator.alloc(f64, k);
            errdefer allocator.free(d);
            @memset(l, 0.0);
            for (0..k) |j| {
                const ljj = a[j * k + j];
                d[j] = ljj * ljj;
                l[j * k + j] = 1.0;
                for (j + 1..k) |i| {
                    l[i * k + j] = a[i * k + j] / ljj;
                }
            }
            return .{ .k = k, .l = l, .d = d };
        }
    }
    return error.HessianNotFactorisable;
}

/// Unpivoted lower unit-triangular LDL^T factor for a PSD matrix `H` that may
/// carry an exact zero nullspace (e.g., after dead-neuron harvesting before FWHT):
/// `H = L * diag(d) * L^T` with `d[j] >= 0` and zeroed columns (`d[j] = 0`,
/// `L[i, j] = 0` for `i > j`) whenever a Schur pivot falls within `tol_rel * max_diag`.
/// Returns `error.HessianNotFactorisable` if a pivot is meaningfully negative or
/// non-finite, without adding uniform diagonal damping.
pub fn blockLdlFactorPsd(
    allocator: std.mem.Allocator,
    h: []const f64,
    k: usize,
    tol_rel: f64,
) !LdlFactor {
    if (h.len != k * k or k == 0) return error.InvalidHessianShape;
    var max_diag: f64 = 0.0;
    for (0..k) |i| {
        const di = h[i * k + i];
        if (!std.math.isFinite(di)) return error.HessianNotFactorisable;
        max_diag = @max(max_diag, @abs(di));
    }
    const tol: f64 = @max(tol_rel * max_diag, 1e-18);
    const neg_tol: f64 = @max(tol * 1e3, 1e-8 * max_diag);

    const l = try allocator.alloc(f64, k * k);
    errdefer allocator.free(l);
    const d = try allocator.alloc(f64, k);
    errdefer allocator.free(d);
    @memset(l, 0.0);
    @memset(d, 0.0);

    for (0..k) |j| {
        var s = h[j * k + j];
        for (0..j) |p| {
            const ljp = l[j * k + p];
            s -= ljp * ljp * d[p];
        }
        if (!std.math.isFinite(s)) return error.HessianNotFactorisable;
        if (s < -neg_tol) return error.HessianNotFactorisable;
        l[j * k + j] = 1.0;
        if (s <= tol) {
            d[j] = 0.0;
            continue;
        }
        d[j] = s;
        for (j + 1..k) |i| {
            var num = h[i * k + j];
            for (0..j) |p| {
                num -= l[i * k + p] * l[j * k + p] * d[p];
            }
            if (!std.math.isFinite(num)) return error.HessianNotFactorisable;
            l[i * k + j] = num / s;
        }
    }
    return .{ .k = k, .l = l, .d = d };
}

/// Deterministic Rademacher sign (`+1.0` or `-1.0`) for 2-draw Hutchinson MC
/// output Fisher curvature probes.
pub fn sampleRademacherSign(seed: u64, draw: u32, idx: usize) f64 {
    var z: u64 = seed ^ (@as(u64, draw) *% 0x9E3779B97F4A7C15) ^ (@as(u64, idx) *% 0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) == 0) 1.0 else -1.0;
}

/// Two-sided Kronecker-Fisher output curvature (`H_out`) accumulated via
/// 2-draw Monte Carlo probes (`diag[r] = E[g_r^2]`, plus optional block-diagonal
/// `[n_blocks, block_size, block_size]` matrices so memory stays `O(R * B)`).
pub const OutputFisher = struct {
    r: usize,
    block_size: usize,
    diag: []f64,
    blocks: []f64,
    diag_sum: []f64,
    blocks_sum: []f64,
    token_draws: usize,
    draws: usize,

    pub fn init(allocator: std.mem.Allocator, r: usize, block_size: usize) !OutputFisher {
        if (r == 0) return error.InvalidFisherShape;
        if (block_size != 0 and (r % block_size) != 0) return error.InvalidFisherShape;
        const diag = try allocator.alloc(f64, r);
        errdefer allocator.free(diag);
        @memset(diag, 0.0);
        const n_blk: usize = if (block_size == 0) 0 else r / block_size;
        const blocks = try allocator.alloc(f64, n_blk * block_size * block_size);
        errdefer allocator.free(blocks);
        @memset(blocks, 0.0);
        const diag_sum = try allocator.alloc(f64, r);
        errdefer allocator.free(diag_sum);
        @memset(diag_sum, 0.0);
        const blocks_sum = try allocator.alloc(f64, n_blk * block_size * block_size);
        @memset(blocks_sum, 0.0);
        return .{
            .r = r,
            .block_size = block_size,
            .diag = diag,
            .blocks = blocks,
            .diag_sum = diag_sum,
            .blocks_sum = blocks_sum,
            .token_draws = 0,
            .draws = 0,
        };
    }

    pub fn deinit(self: *OutputFisher, allocator: std.mem.Allocator) void {
        allocator.free(self.diag);
        allocator.free(self.blocks);
        allocator.free(self.diag_sum);
        allocator.free(self.blocks_sum);
    }

    /// Accumulates two independent MC output-gradient draws (`g0`, `g1`, each `[tokens, r]`).
    /// Keeps raw sums internally and normalizes `diag`/`blocks` by cumulative `token_draws`
    /// so uneven chunk sizes produce the exact token-weighted Fisher mean.
    pub fn accumulate2Draw(self: *OutputFisher, g0: []const f32, g1: []const f32, tokens: usize) !void {
        if (tokens == 0 or g0.len != tokens * self.r or g1.len != tokens * self.r) {
            return error.InvalidFisherShape;
        }
        for (0..tokens) |t| {
            const r0 = g0[t * self.r ..][0..self.r];
            const r1 = g1[t * self.r ..][0..self.r];
            for (0..self.r) |i| {
                const v0: f64 = r0[i];
                const v1: f64 = r1[i];
                self.diag_sum[i] += v0 * v0 + v1 * v1;
            }
            if (self.block_size > 0) {
                const bs = self.block_size;
                const n_blk = self.r / bs;
                for (0..n_blk) |bi| {
                    const base = bi * bs;
                    const blk = self.blocks_sum[bi * bs * bs ..][0 .. bs * bs];
                    for (0..bs) |i| {
                        const a0: f64 = r0[base + i];
                        const a1: f64 = r1[base + i];
                        for (0..bs) |j| {
                            blk[i * bs + j] += a0 * @as(f64, r0[base + j]) + a1 * @as(f64, r1[base + j]);
                        }
                    }
                }
            }
        }
        self.token_draws += 2 * tokens;
        self.draws += 2;
        const inv_denom: f64 = 1.0 / @as(f64, @floatFromInt(self.token_draws));
        for (0..self.r) |i| self.diag[i] = self.diag_sum[i] * inv_denom;
        for (0..self.blocks.len) |i| self.blocks[i] = self.blocks_sum[i] * inv_denom;
    }

    /// Computes safe clamped `w[r]^0.5 = clamp(sqrt(diag[r] / mean), min_scale, max_scale)`
    /// output pre-scaling factors (zero-curvature rows keep `0.0` only when `zero_dead` is true).
    pub fn computeOutputPreScale(
        self: *const OutputFisher,
        allocator: std.mem.Allocator,
        min_scale: f64,
        max_scale: f64,
        zero_dead: bool,
    ) ![]f64 {
        const out = try allocator.alloc(f64, self.r);
        var sum: f64 = 0.0;
        var active: usize = 0;
        for (self.diag) |d| {
            if (d > 0.0 and std.math.isFinite(d)) {
                sum += d;
                active += 1;
            }
        }
        const mean_d: f64 = if (active > 0) sum / @as(f64, @floatFromInt(active)) else 1.0;
        for (self.diag, 0..) |d, i| {
            if (!(d > 0.0) or !std.math.isFinite(d)) {
                out[i] = if (zero_dead) 0.0 else min_scale;
            } else {
                out[i] = std.math.clamp(@sqrt(d / mean_d), min_scale, max_scale);
            }
        }
        return out;
    }
};

/// Marks dead neurons whose activation RMS falls strictly below `thresh`
/// (e.g., `1e-4` for `relu^2` MoE layers). Returns the count of dead neurons.
pub fn detectDeadNeurons(act_rms: []const f64, thresh: f64, dead_mask: []bool) usize {
    std.debug.assert(act_rms.len == dead_mask.len);
    var count: usize = 0;
    for (act_rms, 0..) |rms, i| {
        const is_dead = !std.math.isFinite(rms) or rms < thresh;
        dead_mask[i] = is_dead;
        if (is_dead) count += 1;
    }
    return count;
}

/// Collapses dead neurons' Hessian rows and columns to exact zero nullspace
/// before Block-LDLQ factorization so inactive dimensions never pollute live columns.
pub fn harvestDeadNeuronNullspace(h: []f64, k: usize, dead_mask: []const bool) usize {
    std.debug.assert(h.len == k * k and dead_mask.len == k);
    var collapsed: usize = 0;
    for (0..k) |i| {
        if (!dead_mask[i]) continue;
        collapsed += 1;
        @memset(h[i * k ..][0..k], 0.0);
        for (0..k) |r| h[r * k + i] = 0.0;
    }
    return collapsed;
}

/// Exact two-sided Kronecker-Fisher distortion `tr(H_out * dW * H_in * dW^T)`
/// with diagonal `h_out_diag` (`[rows]`, or uniform `1.0` when null) and dense `h_in` (`[cols, cols]`).
pub fn twoSidedFisherDistortion(
    allocator: std.mem.Allocator,
    w_ref: []const f32,
    w_q: []const f64,
    h_in: []const f64,
    h_out_diag: ?[]const f64,
    rows: usize,
    cols: usize,
) !f64 {
    if (w_ref.len != rows * cols or w_q.len != rows * cols or h_in.len != cols * cols) {
        return error.InvalidHessianShape;
    }
    if (h_out_diag) |ho| {
        if (ho.len != rows) return error.InvalidFisherShape;
    }
    const err_row = try allocator.alloc(f64, cols);
    defer allocator.free(err_row);
    var total: f64 = 0.0;
    for (0..rows) |r| {
        const hw: f64 = if (h_out_diag) |ho| @max(0.0, ho[r]) else 1.0;
        if (hw == 0.0) continue;
        for (0..cols) |c| {
            err_row[c] = @as(f64, w_ref[r * cols + c]) - w_q[r * cols + c];
        }
        var quad: f64 = 0.0;
        for (0..cols) |i| {
            const ei = err_row[i];
            if (ei == 0.0) continue;
            const h_row = h_in[i * cols ..][0..cols];
            var dot: f64 = 0.0;
            for (0..cols) |j| dot += h_row[j] * err_row[j];
            quad += ei * dot;
        }
        total += hw * quad;
    }
    return total;
}

/// Exact two-sided Kronecker-Fisher distortion using block-diagonal `H_out`
/// (`[rows / bs, bs, bs]`) and dense `H_in` (`[cols, cols]`).
pub fn twoSidedFisherDistortionBlocked(
    allocator: std.mem.Allocator,
    w_ref: []const f32,
    w_q: []const f64,
    h_in: []const f64,
    h_out_blocks: []const f64,
    block_size: usize,
    rows: usize,
    cols: usize,
) !f64 {
    if (block_size == 0 or (rows % block_size) != 0) return error.InvalidFisherShape;
    const n_blk = rows / block_size;
    if (w_ref.len != rows * cols or w_q.len != rows * cols or
        h_in.len != cols * cols or h_out_blocks.len != n_blk * block_size * block_size)
    {
        return error.InvalidFisherShape;
    }
    const e_blk = try allocator.alloc(f64, block_size * cols);
    defer allocator.free(e_blk);
    const eh_blk = try allocator.alloc(f64, block_size * cols);
    defer allocator.free(eh_blk);
    var total: f64 = 0.0;
    for (0..n_blk) |bi| {
        const r0 = bi * block_size;
        const ho = h_out_blocks[bi * block_size * block_size ..][0 .. block_size * block_size];
        for (0..block_size) |i| {
            for (0..cols) |c| {
                e_blk[i * cols + c] = @as(f64, w_ref[(r0 + i) * cols + c]) - w_q[(r0 + i) * cols + c];
            }
            for (0..cols) |j| {
                var s: f64 = 0.0;
                for (0..cols) |t| s += e_blk[i * cols + t] * h_in[t * cols + j];
                eh_blk[i * cols + j] = s;
            }
        }
        for (0..block_size) |i| {
            for (0..block_size) |j| {
                const hij = ho[i * block_size + j];
                if (hij == 0.0) continue;
                var dot: f64 = 0.0;
                for (0..cols) |c| dot += eh_blk[i * cols + c] * e_blk[j * cols + c];
                total += hij * dot;
            }
        }
    }
    return total;
}

test "OutputFisher 2-draw MC curvature, safe pre-scale, and two-sided distortion match exact math" {
    const alloc = std.testing.allocator;
    var f = try OutputFisher.init(alloc, 4, 2);
    defer f.deinit(alloc);
    const g0 = [_]f32{ 1.0, 0.0, 3.0, 0.0, 1.0, 0.0, 3.0, 0.0 };
    const g1 = [_]f32{ -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 3.0, 0.0 };
    try f.accumulate2Draw(&g0, &g1, 2);
    try std.testing.expectEqual(@as(usize, 2), f.draws);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), f.diag[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), f.diag[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 7.0), f.diag[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), f.diag[3], 1e-12);

    const ps = try f.computeOutputPreScale(alloc, 0.25, 4.0, true);
    defer alloc.free(ps);
    try std.testing.expectEqual(@as(f64, 0.0), ps[1]);
    try std.testing.expect(ps[2] > ps[0]);
    try std.testing.expectEqual(@as(f64, 1.0), sampleRademacherSign(0x1234, 0, 0) * sampleRademacherSign(0x1234, 0, 0));

    const w_ref = [_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    const w_q = [_]f64{ 0.0, 2.0, 3.0, 4.0, 3.0, 6.0, 7.0, 8.0 };
    const h_in = [_]f64{ 2.0, 0.0, 0.0, 1.0 };
    const d_diag = try twoSidedFisherDistortion(alloc, &w_ref, &w_q, &h_in, f.diag, 4, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0 * 2.0 + 7.0 * 8.0), d_diag, 1e-12);
    const d_blk = try twoSidedFisherDistortionBlocked(alloc, &w_ref, &w_q, &h_in, f.blocks, 2, 4, 2);
    try std.testing.expectApproxEqAbs(d_diag, d_blk, 1e-12);
}

test "OutputFisher weights uneven chunk sizes identically to one combined batch" {
    const alloc = std.testing.allocator;
    const g0 = [_]f32{
        1.0, 2.0, 0.5, -1.0,
        -2.0, 0.5, 1.5, 0.0,
        0.5, -1.5, 2.0, 1.0,
        4.0, 3.0, -1.0, 2.0,
    };
    const g1 = [_]f32{
        -1.0, 1.0, -0.5, 2.0,
        1.0, -0.5, 0.5, 1.5,
        2.0, 0.5, -1.0, 0.5,
        -3.0, 4.0, 2.0, -1.0,
    };
    var f_all = try OutputFisher.init(alloc, 4, 2);
    defer f_all.deinit(alloc);
    try f_all.accumulate2Draw(&g0, &g1, 4);

    var f_split = try OutputFisher.init(alloc, 4, 2);
    defer f_split.deinit(alloc);
    try f_split.accumulate2Draw(g0[0..12], g1[0..12], 3);
    try f_split.accumulate2Draw(g0[12..16], g1[12..16], 1);

    try std.testing.expectEqual(f_all.token_draws, f_split.token_draws);
    try std.testing.expectEqual(@as(usize, 8), f_split.token_draws);
    for (f_all.diag, f_split.diag) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-12);
    for (f_all.blocks, f_split.blocks) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-12);
}

test "inverseFactor restores input matrix across Cholesky damping retries" {
    const alloc = std.testing.allocator;
    // Indefinite H: mean(diag)=2.0; attempt 0 (d=0.1) fails Cholesky after corrupting `a`,
    // attempt 1 (d=1.0) succeeds and must match `(H + 1.0 * I)^-1`.
    const h = [_]f64{ 2.0, 2.5, 2.5, 2.0 };
    var f = try inverseFactor(alloc, &h, 2, 0.05);
    defer f.deinit(alloc);
    const det = 3.0 * 3.0 - 2.5 * 2.5;
    const expected = [4]f64{ 3.0 / det, -2.5 / det, -2.5 / det, 3.0 / det };
    for (0..2) |i| {
        for (0..2) |j| {
            var s: f64 = 0.0;
            for (0..2) |t| s += f.u[t * 2 + i] * f.u[t * 2 + j];
            try std.testing.expectApproxEqAbs(expected[i * 2 + j], s, 1e-9);
        }
    }
}

test "detectDeadNeurons and harvestDeadNeuronNullspace zero inactive rows and cols" {
    const rms = [_]f64{ 1.5, 5e-5, 0.2, 0.0 };
    var mask: [4]bool = undefined;
    try std.testing.expectEqual(@as(usize, 2), detectDeadNeurons(&rms, 1e-4, &mask));
    try std.testing.expect(!mask[0] and mask[1] and !mask[2] and mask[3]);

    var h = [_]f64{
        4, 1, 2, 3,
        1, 5, 6, 7,
        2, 6, 8, 9,
        3, 7, 9, 10,
    };
    try std.testing.expectEqual(@as(usize, 2), harvestDeadNeuronNullspace(&h, 4, &mask));
    for (0..4) |i| {
        try std.testing.expectEqual(@as(f64, 0.0), h[1 * 4 + i]);
        try std.testing.expectEqual(@as(f64, 0.0), h[i * 4 + 1]);
        try std.testing.expectEqual(@as(f64, 0.0), h[3 * 4 + i]);
        try std.testing.expectEqual(@as(f64, 0.0), h[i * 4 + 3]);
    }
    try std.testing.expectEqual(@as(f64, 4.0), h[0]);
    try std.testing.expectEqual(@as(f64, 2.0), h[2]);
    try std.testing.expectEqual(@as(f64, 8.0), h[10]);
}

test "blockLdlFactor obeys L * diag(d) * L^T = H + damp*mean(diag)*I" {
    const allocator = std.testing.allocator;
    const h = [_]f64{
        4.0, 1.5, 0.5,
        1.5, 3.0, 1.0,
        0.5, 1.0, 2.0,
    };
    var f = try blockLdlFactor(allocator, &h, 3, 0.01);
    defer f.deinit(allocator);
    const mean_d = (4.0 + 3.0 + 2.0) / 3.0;
    for (0..3) |i| {
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), f.l[i * 3 + i], 1e-12);
        try std.testing.expect(f.d[i] > 0.0);
        for (i + 1..3) |j| try std.testing.expectEqual(@as(f64, 0.0), f.l[i * 3 + j]);
    }
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f64 = 0.0;
            for (0..3) |t| s += f.l[i * 3 + t] * f.d[t] * f.l[j * 3 + t];
            const expected = h[i * 3 + j] + (if (i == j) 0.01 * mean_d else @as(f64, 0.0));
            try std.testing.expectApproxEqAbs(expected, s, 1e-9);
        }
    }
}

test "blockLdlFactorPsd preserves exact zero nullspace without damping" {
    const allocator = std.testing.allocator;
    const h = [_]f64{
        1.0, 0.0, 1.0,
        0.0, 2.0, 0.0,
        1.0, 0.0, 1.0,
    };
    var f = try blockLdlFactorPsd(allocator, &h, 3, 1e-11);
    defer f.deinit(allocator);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), f.d[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), f.d[1], 1e-12);
    try std.testing.expectEqual(@as(f64, 0.0), f.d[2]);
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f64 = 0.0;
            for (0..3) |t| s += f.l[i * 3 + t] * f.d[t] * f.l[j * 3 + t];
            try std.testing.expectApproxEqAbs(h[i * 3 + j], s, 1e-12);
        }
    }
    const z_null = [_]f64{ 1.0, 0.0, -1.0 };
    var quad: f64 = 0.0;
    for (0..3) |t| {
        var dot: f64 = 0.0;
        for (0..3) |i| dot += f.l[i * 3 + t] * z_null[i];
        quad += f.d[t] * dot * dot;
    }
    try std.testing.expectEqual(@as(f64, 0.0), quad);

    // Indefinite input still rejects instead of silently clamping.
    const h_neg = [_]f64{ 1.0, 2.0, 2.0, 1.0 };
    try std.testing.expectError(error.HessianNotFactorisable, blockLdlFactorPsd(allocator, &h_neg, 2, 1e-11));
}

test "hessian accumulates x x^T" {
    const allocator = std.testing.allocator;
    var hs = try Hessian.init(allocator, 2);
    defer hs.deinit(allocator);
    hs.addSample(&.{ 1, 2 });
    hs.addSample(&.{ 3, 4 });
    try std.testing.expectApproxEqAbs(@as(f64, 10), hs.h[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 14), hs.h[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 14), hs.h[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 20), hs.h[3], 1e-12);
}

test "inverse factor obeys U^T U = (H+damp I)^-1" {
    const allocator = std.testing.allocator;
    var hs = try Hessian.init(allocator, 2);
    defer hs.deinit(allocator);
    hs.addSample(&.{ 1, 0.5 });
    hs.addSample(&.{ -1, 1 });
    var f = try inverseFactor(allocator, hs.h, 2, 0);
    defer f.deinit(allocator);
    var uh: [4]f64 = undefined;
    for (0..2) |i| {
        for (0..2) |j| {
            var s: f64 = 0;
            for (0..2) |t| s += f.u[t * 2 + i] * f.u[t * 2 + j];
            uh[i * 2 + j] = s;
        }
    }
    try std.testing.expectApproxEqAbs(@as(f64, 5.0 / 9.0), uh[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 9.0), uh[1], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 / 9.0), uh[2], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0 / 9.0), uh[3], 1e-9);
}

test "gptq update applies the inverse-Hessian correction" {
    var w = [_]f64{ 1, 2, 3, 4 };
    const hinv = [_]f64{ 0.5, 0.25, 0.25, 0.5 };
    updateRemainingColumns(&w, 2, 2, 0, &.{ 0.2, -0.1 }, &hinv);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 - 0.2 * 0.5), w[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0 + 0.1 * 0.5), w[3], 1e-12);
}
