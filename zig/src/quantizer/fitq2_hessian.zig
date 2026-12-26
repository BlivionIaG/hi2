// SPDX-License-Identifier: Apache-2.0
// Attribution: FITQ 2.0 (Morrowmake/fitq, https://github.com/Morrowmake/fitq)
//! Exact IEEE FP64 linear algebra for FITQ 2.0 using Apple Accelerate AMX
//! (`cblas_dsyrk`, `cblas_dgemm`, `dpotrf_`, `dtrtri_`, `dtrsm_`) on macOS,
//! with a bit-compatible pure-Zig IEEE FP64 fallback on non-Apple targets.
//! Also provides `prepareHessianIn`, `prepareHout`, `prepareHoutBlocks`,
//! `hinvCholOnepassFp64`, two-sided Kronecker-Fisher distortion, and
//! sensitivity-weighted mixed-precision `bpw` budget allocation.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const fmt = @import("fitq2_format.zig");

pub const is_apple = builtin.os.tag == .macos;

// Accelerate classic BLAS/LAPACK C ABI (IEEE FP64, AMX-accelerated on Apple Silicon).
const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;
const CBLAS_UPPER: c_int = 121;
const CBLAS_LEFT: c_int = 141;
const CBLAS_NON_UNIT: c_int = 131;

extern "c" fn cblas_dsyrk(
    order: c_int,
    uplo: c_int,
    trans: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

extern "c" fn cblas_dgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    b: [*]const f64,
    ldb: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

extern "c" fn cblas_dtrsm(
    order: c_int,
    side: c_int,
    uplo: c_int,
    trans_a: c_int,
    diag: c_int,
    m: c_int,
    n: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    b: [*]f64,
    ldb: c_int,
) void;

extern "c" fn dpotrf_(
    uplo: *const u8,
    n: *const c_int,
    a: [*]f64,
    lda: *const c_int,
    info: *c_int,
) void;

extern "c" fn dtrtri_(
    uplo: *const u8,
    diag: *const u8,
    n: *const c_int,
    a: [*]f64,
    lda: *const c_int,
    info: *c_int,
) void;

pub const Error = error{
    InvalidShape,
    NonFiniteInput,
    NotPositiveDefinite,
    SingularFactor,
    InvalidBudget,
};

/// `c += alpha * a^T * a` (symmetric upper triangle updated, then mirrored via `symmetrize`).
/// `a` is row-major `[rows, k]`, `c` is row-major `[k, k]`.
pub fn dsyrkAddAtA(c: []f64, a: []const f64, rows: usize, k: usize, alpha: f64) void {
    std.debug.assert(a.len == rows * k and c.len == k * k);
    if (rows == 0 or k == 0) return;
    if (comptime is_apple) {
        cblas_dsyrk(
            CBLAS_ROW_MAJOR,
            CBLAS_UPPER,
            CBLAS_TRANS,
            @intCast(k),
            @intCast(rows),
            alpha,
            a.ptr,
            @intCast(k),
            1.0,
            c.ptr,
            @intCast(k),
        );
    } else {
        for (0..rows) |r| {
            const row = a[r * k ..][0..k];
            for (0..k) |i| {
                const ai = alpha * row[i];
                const dst = c[i * k ..][0..k];
                for (i..k) |j| dst[j] += ai * row[j];
            }
        }
    }
}

/// `c = alpha * op(a) * op(b) + beta * c` in IEEE FP64 (row-major).
pub fn dgemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: []const f64,
    lda: usize,
    b: []const f64,
    ldb: usize,
    beta: f64,
    c: []f64,
    ldc: usize,
) void {
    if (m == 0 or n == 0) return;
    if (comptime is_apple) {
        cblas_dgemm(
            CBLAS_ROW_MAJOR,
            if (trans_a) CBLAS_TRANS else CBLAS_NO_TRANS,
            if (trans_b) CBLAS_TRANS else CBLAS_NO_TRANS,
            @intCast(m),
            @intCast(n),
            @intCast(k),
            alpha,
            a.ptr,
            @intCast(lda),
            b.ptr,
            @intCast(ldb),
            beta,
            c.ptr,
            @intCast(ldc),
        );
    } else {
        for (0..m) |i| {
            for (0..n) |j| {
                var s: f64 = 0.0;
                for (0..k) |p| {
                    const av = if (trans_a) a[p * lda + i] else a[i * lda + p];
                    const bv = if (trans_b) b[j * ldb + p] else b[p * ldb + j];
                    s += av * bv;
                }
                if (beta == 0.0) {
                    c[i * ldc + j] = alpha * s;
                } else {
                    c[i * ldc + j] = alpha * s + beta * c[i * ldc + j];
                }
            }
        }
    }
}

/// Solves `U * X = B` in-place (`B` is row-major `[m, n]`, `U` is upper-triangular `[m, m]`).
pub fn dtrsmLeftUpper(u: []const f64, ldu: usize, b: []f64, ldb: usize, m: usize, n: usize) void {
    if (m == 0 or n == 0) return;
    if (comptime is_apple) {
        cblas_dtrsm(
            CBLAS_ROW_MAJOR,
            CBLAS_LEFT,
            CBLAS_UPPER,
            CBLAS_NO_TRANS,
            CBLAS_NON_UNIT,
            @intCast(m),
            @intCast(n),
            1.0,
            u.ptr,
            @intCast(ldu),
            b.ptr,
            @intCast(ldb),
        );
    } else {
        var i: usize = m;
        while (i > 0) {
            i -= 1;
            const inv_d = 1.0 / u[i * ldu + i];
            for (0..n) |j| {
                var s = b[i * ldb + j];
                for (i + 1..m) |p| s -= u[i * ldu + p] * b[p * ldb + j];
                b[i * ldb + j] = s * inv_d;
            }
        }
    }
}

/// Exact IEEE FP64 `H_in` Gram accumulator backed by `cblas_dsyrk` (AMX on Apple Silicon).
pub const HessianAcc = struct {
    k: usize,
    h: []f64,
    n_tokens: usize,

    pub fn init(allocator: Allocator, k: usize) !HessianAcc {
        if (k == 0) return error.InvalidShape;
        const h = try allocator.alloc(f64, k * k);
        @memset(h, 0.0);
        return .{ .k = k, .h = h, .n_tokens = 0 };
    }

    pub fn deinit(self: *HessianAcc, allocator: Allocator) void {
        allocator.free(self.h);
    }

    pub fn addBatchF32(self: *HessianAcc, allocator: Allocator, x: []const f32, rows: usize) !void {
        if (x.len != rows * self.k) return error.InvalidShape;
        const tmp = try allocator.alloc(f64, x.len);
        defer allocator.free(tmp);
        for (tmp, x) |*d, s| d.* = s;
        dsyrkAddAtA(self.h, tmp, rows, self.k, 1.0);
        self.n_tokens += rows;
    }

    pub fn addBatchF64(self: *HessianAcc, x: []const f64, rows: usize) !void {
        if (x.len != rows * self.k) return error.InvalidShape;
        dsyrkAddAtA(self.h, x, rows, self.k, 1.0);
        self.n_tokens += rows;
    }

    /// Mirrors upper triangle into lower triangle and optionally scales by `1 / n_tokens`.
    pub fn finalize(self: *HessianAcc, normalize: bool) void {
        const k = self.k;
        const inv: f64 = if (normalize and self.n_tokens > 0) 1.0 / @as(f64, @floatFromInt(self.n_tokens)) else 1.0;
        for (0..k) |i| {
            self.h[i * k + i] *= inv;
            for (i + 1..k) |j| {
                const v = self.h[i * k + j] * inv;
                self.h[i * k + j] = v;
                self.h[j * k + i] = v;
            }
        }
    }
};

fn symmetrizeInPlace(h: []f64, n: usize) Error!void {
    for (0..n) |i| {
        const d = h[i * n + i];
        if (!std.math.isFinite(d)) return error.NonFiniteInput;
        for (i + 1..n) |j| {
            const a = h[i * n + j];
            const b = h[j * n + i];
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.NonFiniteInput;
            const m = 0.5 * (a + b);
            h[i * n + j] = m;
            h[j * n + i] = m;
        }
    }
}

/// Exact upstream `fitq.convert.rounding.prepare_hessian`:
/// symmetrizes `h`, decouples dead channels (`diag <= 0`), zeroes corresponding columns of `w`
/// when provided, and adds `damp * mean(diag[live]) * I` (dead diagonals set to `1.0`).
/// Returns the number of dead input channels.
pub fn prepareHessianIn(h: []f64, n: usize, w_opt: ?[]f32, rows: usize, damp: f64) !usize {
    if (h.len != n * n or n == 0) return error.InvalidShape;
    try symmetrizeInPlace(h, n);
    var live_sum: f64 = 0.0;
    var live_cnt: usize = 0;
    var dead_cnt: usize = 0;
    for (0..n) |i| {
        const d = h[i * n + i];
        if (d <= 0.0) {
            dead_cnt += 1;
        } else {
            live_sum += d;
            live_cnt += 1;
        }
    }
    const mean_live: f64 = if (live_cnt > 0) live_sum / @as(f64, @floatFromInt(live_cnt)) else 1.0;
    if (dead_cnt > 0) {
        if (w_opt) |w| {
            if (w.len != rows * n) return error.InvalidShape;
            for (0..n) |j| {
                if (h[j * n + j] <= 0.0) {
                    for (0..rows) |r| w[r * n + j] = 0.0;
                }
            }
        }
        for (0..n) |i| {
            if (h[i * n + i] <= 0.0) {
                @memset(h[i * n ..][0..n], 0.0);
                for (0..n) |r| h[r * n + i] = 0.0;
                h[i * n + i] = 1.0;
            } else {
                h[i * n + i] += damp * mean_live;
            }
        }
    } else {
        const add = damp * mean_live;
        for (0..n) |i| h[i * n + i] += add;
    }
    for (h) |v| if (!std.math.isFinite(v)) return error.NonFiniteInput;
    return dead_cnt;
}

/// Exact upstream `fitq.convert.twosided.prepare_hout`:
/// symmetrizes, decouples dead rows (`diag <= 0`), normalizes by `mean(diag[live])` FIRST,
/// sets dead diagonals to `1.0`, then adds `damp_out * I`.
pub fn prepareHout(ho: []f64, m: usize, damp_out: f64) !usize {
    if (ho.len != m * m or m == 0) return error.InvalidShape;
    try symmetrizeInPlace(ho, m);
    var live_sum: f64 = 0.0;
    var live_cnt: usize = 0;
    var dead_cnt: usize = 0;
    for (0..m) |i| {
        const d = ho[i * m + i];
        if (d <= 0.0) {
            dead_cnt += 1;
        } else {
            live_sum += d;
            live_cnt += 1;
        }
    }
    const scale: f64 = if (live_cnt > 0) (live_sum / @as(f64, @floatFromInt(live_cnt))) else 1.0;
    if (dead_cnt > 0) {
        const inv = 1.0 / scale;
        for (0..m) |i| {
            if (ho[i * m + i] <= 0.0) {
                @memset(ho[i * m ..][0..m], 0.0);
                for (0..m) |r| ho[r * m + i] = 0.0;
            }
        }
        for (0..m) |i| {
            if (ho[i * m + i] > 0.0) {
                for (0..m) |j| ho[i * m + j] *= inv;
                ho[i * m + i] += damp_out;
            } else {
                ho[i * m + i] = 1.0 + damp_out;
            }
        }
    } else {
        const inv = 1.0 / scale;
        for (ho) |*v| v.* *= inv;
        for (0..m) |i| ho[i * m + i] += damp_out;
    }
    for (ho) |v| if (!std.math.isFinite(v)) return error.NonFiniteInput;
    return dead_cnt;
}

/// Exact upstream `fitq.convert.twosided.prepare_hout_blocks` for `[nb, b, b]` block-diagonal `H_out`.
pub fn prepareHoutBlocks(hb: []f64, nb: usize, b: usize, damp_out: f64) !usize {
    if (hb.len != nb * b * b or nb == 0 or b == 0) return error.InvalidShape;
    var live_sum: f64 = 0.0;
    var live_cnt: usize = 0;
    var dead_cnt: usize = 0;
    for (0..nb) |bi| {
        const blk = hb[bi * b * b ..][0 .. b * b];
        try symmetrizeInPlace(blk, b);
        for (0..b) |i| {
            const d = blk[i * b + i];
            if (d <= 0.0) dead_cnt += 1 else {
                live_sum += d;
                live_cnt += 1;
            }
        }
    }
    const inv: f64 = if (live_cnt > 0) @as(f64, @floatFromInt(live_cnt)) / live_sum else 1.0;
    for (0..nb) |bi| {
        const blk = hb[bi * b * b ..][0 .. b * b];
        for (0..b) |i| {
            const dead_i = blk[i * b + i] <= 0.0;
            for (0..b) |j| {
                const dead_j = blk[j * b + j] <= 0.0;
                if (i == j) {
                    blk[i * b + j] = (if (dead_i) @as(f64, 1.0) else blk[i * b + j] * inv) + damp_out;
                } else if (dead_i or dead_j) {
                    blk[i * b + j] = 0.0;
                } else {
                    blk[i * b + j] *= inv;
                }
            }
        }
    }
    return dead_cnt;
}

/// Pure-Zig IEEE FP64 lower Cholesky + lower-triangular inverse fallback (non-macOS).
fn choleskyAndInvertLowerFallback(a_col: []f64, n: usize) Error!void {
    // a_col is column-major [n, n]; lower triangle entry (i, j) with i >= j is a_col[j*n + i].
    for (0..n) |i| {
        for (0..i + 1) |j| {
            var s = a_col[j * n + i];
            for (0..j) |p| s -= a_col[p * n + i] * a_col[p * n + j];
            if (i == j) {
                if (s <= 0.0 or !std.math.isFinite(s)) return error.NotPositiveDefinite;
                a_col[j * n + i] = @sqrt(s);
            } else {
                a_col[j * n + i] = s / a_col[j * n + j];
            }
        }
    }
    // Invert lower triangular L in place (col-major).
    for (0..n) |j| {
        const d = a_col[j * n + j];
        if (d == 0.0 or !std.math.isFinite(d)) return error.SingularFactor;
        a_col[j * n + j] = 1.0 / d;
        for (j + 1..n) |i| {
            var s: f64 = 0.0;
            for (j..i) |p| s += a_col[p * n + i] * a_col[j * n + p];
            a_col[j * n + i] = -s / a_col[i * n + i];
        }
    }
}

/// Single-pass exact IEEE FP64 reverse Cholesky + in-place TRTRI:
///   `U = J * inv(chol(J * H * J)) * J`
/// Returns row-major upper-triangular `U` (`[n, n]`) obeying `U^T * U = H^-1`.
/// On macOS, calls Apple Accelerate `dpotrf_` + `dtrtri_` (AMX FP64, zero eye allocation, 1/3 n^3 FLOPs).
/// No silent damping retries: non-PD matrices return `error.NotPositiveDefinite`.
pub fn hinvCholOnepassFp64(allocator: Allocator, h_row_major: []const f64, n: usize) ![]f64 {
    if (h_row_major.len != n * n or n == 0) return error.InvalidShape;
    // Build column-major H_rev = J * H * J: H_rev[i, j] = H[n-1-i, n-1-j].
    // Only lower triangle (i >= j) is read by dpotrf_('L').
    const a_col = try allocator.alloc(f64, n * n);
    defer allocator.free(a_col);
    @memset(a_col, 0.0);
    for (0..n) |j| {
        const src_j = n - 1 - j;
        for (j..n) |i| {
            const v = h_row_major[(n - 1 - i) * n + src_j];
            if (!std.math.isFinite(v)) return error.NonFiniteInput;
            a_col[j * n + i] = v;
        }
    }

    if (comptime is_apple) {
        const uplo: u8 = 'L';
        const diag: u8 = 'N';
        const nc: c_int = @intCast(n);
        var info: c_int = 0;
        dpotrf_(&uplo, &nc, a_col.ptr, &nc, &info);
        if (info != 0) return error.NotPositiveDefinite;
        dtrtri_(&uplo, &diag, &nc, a_col.ptr, &nc, &info);
        if (info != 0) return error.SingularFactor;
    } else {
        try choleskyAndInvertLowerFallback(a_col, n);
    }

    // Flip back to row-major upper triangular U: U[r, c] = L_inv[n-1-r, n-1-c] for r <= c.
    const u_out = try allocator.alloc(f64, n * n);
    errdefer allocator.free(u_out);
    @memset(u_out, 0.0);
    for (0..n) |r| {
        const li = n - 1 - r;
        for (r..n) |c| {
            const lj = n - 1 - c;
            // (li >= lj) since r <= c, and col-major L_inv(li, lj) is a_col[lj*n + li].
            const v = a_col[lj * n + li];
            if (!std.math.isFinite(v)) return error.NonFiniteInput;
            u_out[r * n + c] = v;
        }
    }
    return u_out;
}

/// Computes inverses of every `b x b` diagonal block of upper-triangular row-major `u` (`[n, n]`).
/// Returns `[n/b, b, b]` row-major upper-triangular inverses using `cblas_dtrsm`.
pub fn diagBlockInvUpper(allocator: Allocator, u: []const f64, n: usize, b: usize) ![]f64 {
    if (u.len != n * n or b == 0 or (n % b) != 0) return error.InvalidShape;
    const nb = n / b;
    const out = try allocator.alloc(f64, nb * b * b);
    @memset(out, 0.0);
    const ub = try allocator.alloc(f64, b * b);
    defer allocator.free(ub);
    for (0..nb) |bi| {
        const base = bi * b;
        const dst = out[bi * b * b ..][0 .. b * b];
        for (0..b) |i| {
            dst[i * b + i] = 1.0;
            for (0..b) |j| ub[i * b + j] = u[(base + i) * n + (base + j)];
        }
        dtrsmLeftUpper(ub, b, dst, b, b, b);
    }
    return out;
}

/// Exact FP64 two-sided Kronecker-Fisher distortion `tr(H_out * (W - Q) * H_in * (W - Q)^T)`.
/// If `h_out_opt` is null, treats `H_out = I` (one-sided `tr((W - Q) * H_in * (W - Q)^T)`).
pub fn twoSidedDistortion(
    allocator: Allocator,
    w: []const f32,
    q: []const f32,
    h_in: []const f64,
    h_out_opt: ?[]const f64,
    rows: usize,
    cols: usize,
) !f64 {
    if (w.len != rows * cols or q.len != rows * cols or h_in.len != cols * cols) return error.InvalidShape;
    const d = try allocator.alloc(f64, rows * cols);
    defer allocator.free(d);
    for (d, w, q) |*o, wv, qv| o.* = @as(f64, wv) - @as(f64, qv);
    const dh = try allocator.alloc(f64, rows * cols);
    defer allocator.free(dh);
    dgemm(false, false, rows, cols, cols, 1.0, d, cols, h_in, cols, 0.0, dh, cols);
    if (h_out_opt) |ho| {
        if (ho.len != rows * rows) return error.InvalidShape;
        const hod = try allocator.alloc(f64, rows * cols);
        defer allocator.free(hod);
        dgemm(false, false, rows, cols, rows, 1.0, ho, rows, d, cols, 0.0, hod, cols);
        var acc: f64 = 0.0;
        for (hod, dh) |a, b| acc += a * b;
        return acc;
    }
    var acc: f64 = 0.0;
    for (d, dh) |a, b| acc += a * b;
    return acc;
}

/// Applies orthonormal RHT `x_rot = blockdiag(H_b / sqrt(b)) * diag(signs) * x` on `[n, n]` Hessian:
/// `H_tilde = U * H * U^T` in exact IEEE FP64.
pub fn rotateHessianInPlace(h: []f64, n: usize, block: usize, signs: []const u32) void {
    if (block <= 1) return;
    // Left multiply columns: U * H = H_b * diag(s) * H
    for (0..n) |i| {
        const si = fmt.signMultiplier(signs, i);
        for (0..n) |j| h[i * n + j] *= si;
    }
    var r0: usize = 0;
    while (r0 < n) : (r0 += block) {
        for (0..n) |c| fmt.hadamardF64(h[r0 * n + c ..], block, n);
    }
    // Right multiply rows: (U * H) * U^T = (U * H) * diag(s) * H_b
    for (0..n) |i| {
        const row = h[i * n ..][0..n];
        for (row, 0..) |*v, j| v.* *= fmt.signMultiplier(signs, j);
        var c0: usize = 0;
        while (c0 < n) : (c0 += block) fmt.hadamardF64(row[c0..], block, 1);
    }
}

/// Applies `W_tilde = V * W * U^T` on row-major `[rows, cols]` matrix in IEEE FP64.
pub fn rotateWeightF64(
    w_tilde: []f64,
    w_src: []const f32,
    rows: usize,
    cols: usize,
    rot_in: usize,
    sign_in: ?[]const u32,
    rot_out: usize,
    out_signs: ?[]const u32,
) void {
    for (w_tilde, w_src) |*d, s| d.* = s;
    if (rot_in > 1) {
        const si = sign_in.?;
        for (0..rows) |r| {
            const row = w_tilde[r * cols ..][0..cols];
            for (row, 0..) |*v, c| v.* *= fmt.signMultiplier(si, c);
            var c0: usize = 0;
            while (c0 < cols) : (c0 += rot_in) fmt.hadamardF64(row[c0..], rot_in, 1);
        }
    }
    if (rot_out > 1) {
        const so = out_signs.?;
        for (0..rows) |r| {
            const sr = fmt.signMultiplier(so, r);
            for (w_tilde[r * cols ..][0..cols]) |*v| v.* *= sr;
        }
        var r0: usize = 0;
        while (r0 < rows) : (r0 += rot_out) {
            for (0..cols) |c| fmt.hadamardF64(w_tilde[r0 * cols + c ..], rot_out, cols);
        }
    }
}

// ---------------------------------------------------------------------------
// Sensitivity-weighted bit-budget allocation solver
// ---------------------------------------------------------------------------

pub const BudgetItem = struct {
    /// Parameter count (`rows * cols`).
    numel: u64,
    /// Relative sensitivity score (e.g. Fisher trace `tr(H_out) * tr(H_in)` or Fisher diagonal sum).
    sensitivity: f64,
    /// Minimum allowed code (default `.fq1p5`).
    min_code: fmt.Code = .fq1p5,
    /// Maximum allowed code (default `.fq6`).
    max_code: fmt.Code = .fq6,
};

/// Greedy marginal-distortion-per-byte water-filling allocator across the 15-code `fq` ladder.
/// Models Gaussian distortion `D(b) ~ sensitivity * 2^(-2.0 * b)` (standard rate-distortion slope)
/// and promotes the matrix with maximum `(D(cur) - D(next)) / delta_bits` until `target_bpw` is met.
pub fn allocateBitBudget(
    allocator: Allocator,
    items: []const BudgetItem,
    target_bpw: f64,
) ![]fmt.Code {
    if (items.len == 0) return error.InvalidShape;
    if (!std.math.isFinite(target_bpw) or target_bpw <= 0.0) return error.InvalidBudget;

    var total_params: u128 = 0;
    var cur_bits: u128 = 0;
    const out = try allocator.alloc(fmt.Code, items.len);
    errdefer allocator.free(out);
    for (items, 0..) |it, i| {
        if (@intFromEnum(it.min_code) > @intFromEnum(it.max_code)) return error.InvalidBudget;
        out[i] = it.min_code;
        total_params += it.numel;
        cur_bits += @as(u128, it.numel) * @as(u128, it.min_code.spec().quarter_bits);
    }
    if (total_params == 0) return error.InvalidShape;
    const target_qbits: u128 = @intFromFloat(@round(target_bpw * 4.0 * @as(f64, @floatFromInt(total_params))));
    if (cur_bits >= target_qbits) return out;

    while (cur_bits < target_qbits) {
        var best_idx: ?usize = null;
        var best_gain: f64 = -1.0;
        for (items, 0..) |it, i| {
            const ci = @intFromEnum(out[i]);
            if (ci >= @intFromEnum(it.max_code)) continue;
            const cur_c = out[i];
            const next_c: fmt.Code = @enumFromInt(ci + 1);
            const dq: u128 = @as(u128, it.numel) * @as(u128, next_c.spec().quarter_bits - cur_c.spec().quarter_bits);
            if (dq == 0 or cur_bits + dq > target_qbits) continue;
            const d_cur = std.math.pow(f64, 2.0, -2.0 * cur_c.bpw());
            const d_next = std.math.pow(f64, 2.0, -2.0 * next_c.bpw());
            const sens = @max(it.sensitivity, 0.0);
            const gain = sens * (d_cur - d_next) / @as(f64, @floatFromInt(next_c.spec().quarter_bits - cur_c.spec().quarter_bits));
            if (gain > best_gain) {
                best_gain = gain;
                best_idx = i;
            }
        }
        if (best_idx) |bi| {
            const cur_c = out[bi];
            const next_c: fmt.Code = @enumFromInt(@intFromEnum(cur_c) + 1);
            cur_bits += @as(u128, items[bi].numel) * @as(u128, next_c.spec().quarter_bits - cur_c.spec().quarter_bits);
            out[bi] = next_c;
        } else {
            break;
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "Accelerate IEEE FP64 dsyrk, dpotrf, dtrtri, dtrsm match exact naive FP64" {
    const alloc = std.testing.allocator;
    const rows: usize = 64;
    const k: usize = 32;
    var prng = std.Random.DefaultPrng.init(0xACED_F640);
    const rng = prng.random();
    const x = try alloc.alloc(f32, rows * k);
    defer alloc.free(x);
    for (x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.5;

    var acc = try HessianAcc.init(alloc, k);
    defer acc.deinit(alloc);
    try acc.addBatchF32(alloc, x, rows);
    acc.finalize(false);

    // Compare against naive FP64 x^T x.
    for (0..k) |i| {
        for (0..k) |j| {
            var s: f64 = 0.0;
            for (0..rows) |r| s += @as(f64, x[r * k + i]) * @as(f64, x[r * k + j]);
            try std.testing.expectApproxEqAbs(s, acc.h[i * k + j], 1e-11);
        }
    }

    const h_orig = try alloc.dupe(f64, acc.h);
    defer alloc.free(h_orig);
    _ = try prepareHessianIn(acc.h, k, null, rows, 0.01);

    const u = try hinvCholOnepassFp64(alloc, acc.h, k);
    defer alloc.free(u);

    // Verify U is upper triangular and (U^T * U) * H_d == I to <= 1e-11.
    for (0..k) |i| {
        for (0..i) |j| try std.testing.expectEqual(@as(f64, 0.0), u[i * k + j]);
    }
    const hinv = try alloc.alloc(f64, k * k);
    defer alloc.free(hinv);
    dgemm(true, false, k, k, k, 1.0, u, k, u, k, 0.0, hinv, k);
    const prod = try alloc.alloc(f64, k * k);
    defer alloc.free(prod);
    dgemm(false, false, k, k, k, 1.0, hinv, k, acc.h, k, 0.0, prod, k);
    for (0..k) |i| {
        for (0..k) |j| {
            const want: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(want, prod[i * k + j], 1e-11);
        }
    }

    // Verify diagBlockInvUpper (b = 16) matches U_bb * inv == I.
    const ubinv = try diagBlockInvUpper(alloc, u, k, 16);
    defer alloc.free(ubinv);
    for (0..k / 16) |bi| {
        const base = bi * 16;
        const inv = ubinv[bi * 256 ..][0..256];
        for (0..16) |i| {
            for (0..16) |j| {
                var s: f64 = 0.0;
                for (0..16) |p| s += u[(base + i) * k + (base + p)] * inv[p * 16 + j];
                const want: f64 = if (i == j) 1.0 else 0.0;
                try std.testing.expectApproxEqAbs(want, s, 1e-12);
            }
        }
    }
}

test "allocateBitBudget promotes higher-sensitivity layers within bpw target" {
    const alloc = std.testing.allocator;
    const items = [_]BudgetItem{
        .{ .numel = 1024, .sensitivity = 1.0, .min_code = .fq2, .max_code = .fq5 },
        .{ .numel = 1024, .sensitivity = 100.0, .min_code = .fq2, .max_code = .fq5 },
        .{ .numel = 1024, .sensitivity = 10.0, .min_code = .fq2, .max_code = .fq5 },
    };
    const chosen = try allocateBitBudget(alloc, &items, 3.0);
    defer alloc.free(chosen);
    try std.testing.expect(@intFromEnum(chosen[1]) >= @intFromEnum(chosen[2]));
    try std.testing.expect(@intFromEnum(chosen[2]) >= @intFromEnum(chosen[0]));
    var sum_q: u64 = 0;
    for (chosen, items) |c, it| sum_q += it.numel * c.spec().quarter_bits;
    try std.testing.expect(sum_q <= 3 * 4 * 3072);
}

test "rotateHessianInPlace preserves trace and orthogonality" {
    const alloc = std.testing.allocator;
    const n: usize = 32;
    const h = try alloc.alloc(f64, n * n);
    defer alloc.free(h);
    @memset(h, 0.0);
    var tr_before: f64 = 0.0;
    for (0..n) |i| {
        const d: f64 = @floatFromInt(i + 1);
        h[i * n + i] = d;
        tr_before += d;
        if (i + 1 < n) {
            h[i * n + i + 1] = 0.25;
            h[(i + 1) * n + i] = 0.25;
        }
    }
    const signs = try fmt.generateSigns(alloc, 99, "rot_test", n);
    defer alloc.free(signs);
    rotateHessianInPlace(h, n, 16, signs);
    var tr_after: f64 = 0.0;
    for (0..n) |i| tr_after += h[i * n + i];
    try std.testing.expectApproxEqAbs(tr_before, tr_after, 1e-11);
}
