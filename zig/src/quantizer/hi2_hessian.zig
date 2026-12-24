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
    const a = try allocator.alloc(f64, k * k);
    defer allocator.free(a);
    var diag_sum: f64 = 0.0;
    for (0..k) |i| diag_sum += h[i * k + i];
    const mean_d = @max(diag_sum / @as(f64, @floatFromInt(k)), 1e-12);

    var attempt: u32 = 0;
    while (attempt < 6) : (attempt += 1) {
        @memcpy(a, h);
        const d_add = damp * mean_d * std.math.pow(f64, 10, @floatFromInt(attempt));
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
