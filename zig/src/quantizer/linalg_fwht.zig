// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! Shared pure-Zig IEEE FP64 linear algebra and FWHT helpers used by
//! `hi2_hessian.zig`, `fitq2_hessian.zig`, `fitq2_format.zig`, and `hi2_v7.zig`.
//! Zero external BLAS/Accelerate dependencies so callers can import this module
//! on every target without linking platform frameworks.

const std = @import("std");

inline fn matIdx(i: usize, j: usize, n: usize, comptime col_major: bool) usize {
    return if (col_major) j * n + i else i * n + j;
}

/// Orthonormal strided Fast Walsh-Hadamard Transform in IEEE FP64:
/// transforms `b` elements starting at `x[0]` with stride `stride`, dividing by `sqrt(b)`.
pub fn hadamardStridedF64(x: []f64, b: usize, stride: usize) void {
    var h: usize = 1;
    while (h < b) : (h *= 2) {
        var i: usize = 0;
        while (i < b) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a = x[j * stride];
                const d = x[(j + h) * stride];
                x[j * stride] = a + d;
                x[(j + h) * stride] = a - d;
            }
        }
    }
    const root = @sqrt(@as(f64, @floatFromInt(b)));
    for (0..b) |j| x[j * stride] /= root;
}

/// In-place lower Cholesky factorization (`A = L * L^T`).
/// Returns `false` if the matrix is not strictly positive definite (or non-finite
/// when `check_finite` is true).
pub fn choleskyLowerInPlace(
    a: []f64,
    n: usize,
    comptime col_major: bool,
    comptime check_finite: bool,
) bool {
    for (0..n) |i| {
        for (0..i + 1) |j| {
            var s = a[matIdx(i, j, n, col_major)];
            for (0..j) |p| {
                s -= a[matIdx(i, p, n, col_major)] * a[matIdx(j, p, n, col_major)];
            }
            if (i == j) {
                if (s <= 0.0) return false;
                if (comptime check_finite) {
                    if (!std.math.isFinite(s)) return false;
                }
                a[matIdx(i, j, n, col_major)] = @sqrt(s);
            } else {
                a[matIdx(i, j, n, col_major)] = s / a[matIdx(j, j, n, col_major)];
            }
        }
    }
    return true;
}

/// In-place inverse of a lower-triangular matrix `L` (`n x n`).
/// Returns `false` if a diagonal pivot is zero (or non-finite when `check_finite` is true).
pub fn invertLowerInPlace(
    a: []f64,
    n: usize,
    comptime col_major: bool,
    comptime check_finite: bool,
) bool {
    for (0..n) |j| {
        const d = a[matIdx(j, j, n, col_major)];
        if (d == 0.0) return false;
        if (comptime check_finite) {
            if (!std.math.isFinite(d)) return false;
        }
        a[matIdx(j, j, n, col_major)] = 1.0 / d;
        for (j + 1..n) |i| {
            var s: f64 = 0.0;
            for (j..i) |p| {
                s += a[matIdx(i, p, n, col_major)] * a[matIdx(p, j, n, col_major)];
            }
            a[matIdx(i, j, n, col_major)] = -s / a[matIdx(i, i, n, col_major)];
        }
    }
    return true;
}

/// Out-of-place inverse of a row-major lower-triangular matrix `L` (`n x n`).
pub fn invertLowerOut(allocator: std.mem.Allocator, l: []const f64, n: usize) ![]f64 {
    const inv = try allocator.alloc(f64, n * n);
    @memset(inv, 0.0);
    for (0..n) |i| {
        inv[i * n + i] = 1.0 / l[i * n + i];
        for (0..i) |j| {
            var s: f64 = 0.0;
            for (j..i) |t| s += l[i * n + t] * inv[t * n + j];
            inv[i * n + j] = -s / l[i * n + i];
        }
    }
    return inv;
}

/// Applies orthonormal symmetric rotation `H_tilde = U * H * U^T` in place on row-major `[n, n]`
/// where `U = blockdiag(H_block / sqrt(block)) * diag(sign_fn(ctx, i))`.
pub fn rotateSymmetricFwhtInPlace(
    h: []f64,
    n: usize,
    block: usize,
    ctx: anytype,
    comptime sign_fn: fn (@TypeOf(ctx), usize) f64,
    comptime fwht_fn: fn ([]f64, usize, usize) void,
) void {
    if (block <= 1) return;
    // Left-multiply columns: U * H = H_block * diag(s) * H
    for (0..n) |i| {
        const si = sign_fn(ctx, i);
        for (0..n) |j| h[i * n + j] *= si;
    }
    var r0: usize = 0;
    while (r0 < n) : (r0 += block) {
        for (0..n) |c| fwht_fn(h[r0 * n + c ..], block, n);
    }
    // Right-multiply rows: (U * H) * U^T = (U * H) * diag(s) * H_block
    for (0..n) |i| {
        const row = h[i * n ..][0..n];
        for (row, 0..) |*v, j| v.* *= sign_fn(ctx, j);
        var c0: usize = 0;
        while (c0 < n) : (c0 += block) fwht_fn(row[c0..], block, 1);
    }
}

test "linalg_fwht hadamardStridedF64 is orthonormal involution" {
    var x = [_]f64{ 1.0, -2.5, 3.25, 0.75, -1.5, 4.0, 0.5, -3.0 };
    const orig = x;
    hadamardStridedF64(&x, x.len, 1);
    var e_orig: f64 = 0.0;
    var e_rot: f64 = 0.0;
    for (orig, x) |a, b| {
        e_orig += a * a;
        e_rot += b * b;
    }
    try std.testing.expectApproxEqRel(e_orig, e_rot, 1e-12);
    hadamardStridedF64(&x, x.len, 1);
    for (orig, x) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-12);
}

test "linalg_fwht row-major and col-major Cholesky + inverse agree" {
    const alloc = std.testing.allocator;
    const h_rm = [_]f64{
        4.0, 1.0, -0.5,
        1.0, 3.0, 0.25,
        -0.5, 0.25, 2.5,
    };
    var l_rm = h_rm;
    try std.testing.expect(choleskyLowerInPlace(&l_rm, 3, false, true));
    const inv_rm = try invertLowerOut(alloc, &l_rm, 3);
    defer alloc.free(inv_rm);

    var l_cm: [9]f64 = undefined;
    for (0..3) |i| {
        for (0..3) |j| l_cm[j * 3 + i] = h_rm[i * 3 + j];
    }
    try std.testing.expect(choleskyLowerInPlace(&l_cm, 3, true, true));
    try std.testing.expect(invertLowerInPlace(&l_cm, 3, true, true));

    for (0..3) |i| {
        for (0..i + 1) |j| {
            try std.testing.expectApproxEqAbs(inv_rm[i * 3 + j], l_cm[j * 3 + i], 1e-12);
        }
    }
}

test "linalg_fwht rotateSymmetricFwhtInPlace preserves trace and Frobenius norm" {
    const SignCtx = struct {
        fn sign(_: @This(), idx: usize) f64 {
            return if ((idx & 1) == 0) 1.0 else -1.0;
        }
    };
    const orig = [_]f64{
        4.0, 1.0, -0.5, 0.2,
        1.0, 3.0, 0.7,  -0.4,
        -0.5, 0.7, 2.5, 0.9,
        0.2, -0.4, 0.9, 5.0,
    };
    var h = orig;
    rotateSymmetricFwhtInPlace(&h, 4, 4, SignCtx{}, SignCtx.sign, hadamardStridedF64);
    var tr_orig: f64 = 0.0;
    var tr_rot: f64 = 0.0;
    var f_orig: f64 = 0.0;
    var f_rot: f64 = 0.0;
    for (0..4) |i| {
        tr_orig += orig[i * 4 + i];
        tr_rot += h[i * 4 + i];
    }
    for (orig, h) |a, b| {
        f_orig += a * a;
        f_rot += b * b;
    }
    try std.testing.expectApproxEqAbs(tr_orig, tr_rot, 1e-12);
    try std.testing.expectApproxEqAbs(f_orig, f_rot, 1e-12);
}
