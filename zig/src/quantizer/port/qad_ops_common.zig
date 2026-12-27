// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! Shared pure-Zig CPU reference operators and test helpers used across
//! `qad_dsv41_ops.zig`, `qad_mistral5_ops.zig`, `qad_lfm3_ops.zig`, and
//! `qad_qwen4_ops.zig` (zero external BLAS/Accelerate dependencies).

const std = @import("std");
const Allocator = std.mem.Allocator;

// ---------------------------------------------------------------------------
// Scalar & slice helpers
// ---------------------------------------------------------------------------

pub inline fn toF64(x: f32) f64 {
    return @floatCast(x);
}

pub inline fn toF32(x: f64) f32 {
    return @floatCast(x);
}

pub inline fn sigmoidF64(x: f64) f64 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const e = @exp(x);
    return e / (1.0 + e);
}

pub inline fn siluF64(x: f64) f64 {
    return x * sigmoidF64(x);
}

pub inline fn siluGradF64(x: f64) f64 {
    const s = sigmoidF64(x);
    return s * (1.0 + x * (1.0 - s));
}

pub inline fn sigmoidF32(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const e = @exp(x);
    return e / (1.0 + e);
}

pub inline fn siluF32(x: f32) f32 {
    return x * sigmoidF32(x);
}

pub inline fn siluGradF32(x: f32) f32 {
    const s = sigmoidF32(x);
    return s * (1.0 + x * (1.0 - s));
}

pub inline fn softplusF64(x: f64) f64 {
    if (x > 20.0) return x;
    return std.math.log1p(@exp(x));
}

pub fn copyF32(allocator: Allocator, src: []const f32) ![]f32 {
    return allocator.dupe(f32, src);
}

pub fn copyOptF32(allocator: Allocator, src: ?[]const f32) !?[]f32 {
    if (src) |s| return try copyF32(allocator, s);
    return null;
}

pub fn freeOptF32(allocator: Allocator, opt: ?[]f32) void {
    if (opt) |s| allocator.free(s);
}

pub fn sumSqF64(xs: []const f32) f64 {
    var sq: f64 = 0.0;
    for (xs) |v| {
        const vf = toF64(v);
        sq += vf * vf;
    }
    return sq;
}

pub fn expectFiniteSlice(slice: []const f32) !void {
    for (slice) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteOutput;
    }
}

// ---------------------------------------------------------------------------
// Dense Linear cores (y = x @ w^T + b, f64 accumulation)
// ---------------------------------------------------------------------------

pub fn linearForwardCore(
    out: []f32,
    x: []const f32,
    w: []const f32,
    bias: ?[]const f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) void {
    for (0..rows) |r| {
        const xr = x[r * in_dim ..][0..in_dim];
        for (0..out_dim) |o| {
            const wr = w[o * in_dim ..][0..in_dim];
            var acc: f64 = if (bias) |b| toF64(b[o]) else 0.0;
            for (0..in_dim) |k| acc += toF64(xr[k]) * toF64(wr[k]);
            out[r * out_dim + o] = toF32(acc);
        }
    }
}

pub fn linearBackwardCore(
    allocator: Allocator,
    grad_x: []f32,
    grad_w: []f32,
    grad_b: ?[]f32,
    x: []const f32,
    w: []const f32,
    grad_y: []const f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) !void {
    for (0..rows) |r| {
        const gr = grad_y[r * out_dim ..][0..out_dim];
        const gxr = grad_x[r * in_dim ..][0..in_dim];
        for (0..in_dim) |i| {
            var acc: f64 = 0.0;
            for (0..out_dim) |o| acc += toF64(gr[o]) * toF64(w[o * in_dim + i]);
            gxr[i] = toF32(acc);
        }
    }

    if (rows == 1) {
        const xrow = x[0..in_dim];
        const grow = grad_y[0..out_dim];
        for (0..out_dim) |o| {
            const go = toF64(grow[o]);
            for (0..in_dim) |i| {
                grad_w[o * in_dim + i] = toF32(go * toF64(xrow[i]));
            }
        }
    } else {
        const acc_buf = try allocator.alloc(f64, in_dim);
        defer allocator.free(acc_buf);
        for (0..out_dim) |o| {
            @memset(acc_buf, 0.0);
            for (0..rows) |r| {
                const go = toF64(grad_y[r * out_dim + o]);
                const xrow = x[r * in_dim ..][0..in_dim];
                for (0..in_dim) |i| acc_buf[i] += go * toF64(xrow[i]);
            }
            for (0..in_dim) |i| grad_w[o * in_dim + i] = toF32(acc_buf[i]);
        }
    }

    if (grad_b) |gb| {
        for (0..out_dim) |o| {
            var acc: f64 = 0.0;
            for (0..rows) |r| acc += toF64(grad_y[r * out_dim + o]);
            gb[o] = toF32(acc);
        }
    }
}

// ---------------------------------------------------------------------------
// RMSNorm (y[r, i] = x[r, i] * w[i] / sqrt(mean_i(x[r, i]^2) + eps))
// ---------------------------------------------------------------------------

pub const RmsNormCache = struct {
    allocator: Allocator,
    rows: usize,
    cols: usize,
    eps: f32,
    x: []f32,
    w: []f32,

    pub fn deinit(self: *RmsNormCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.w);
        self.* = undefined;
    }
};

pub const RmsNormForward = struct {
    out: []f32,
    cache: RmsNormCache,

    pub fn deinit(self: *RmsNormForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const RmsNormGrads = struct {
    allocator: Allocator,
    grad_x: []f32,
    grad_w: []f32,

    pub fn deinit(self: *RmsNormGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_w);
        self.* = undefined;
    }
};

pub fn rmsNormForward(
    allocator: Allocator,
    x: []const f32,
    w: []const f32,
    rows: usize,
    cols: usize,
    eps: f32,
) !RmsNormForward {
    if (cols == 0) return error.InvalidShape;
    if (x.len != rows * cols or w.len != cols) return error.InvalidShape;

    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    const x_copy = try copyF32(allocator, x);
    errdefer allocator.free(x_copy);
    const w_copy = try copyF32(allocator, w);
    errdefer allocator.free(w_copy);

    const eps_f = toF64(eps);
    const cols_f: f64 = @floatFromInt(cols);
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        const inv = 1.0 / @sqrt(sumSqF64(row) / cols_f + eps_f);
        for (0..cols) |i| {
            out[r * cols + i] = toF32(toF64(row[i]) * inv * toF64(w[i]));
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .rows = rows,
            .cols = cols,
            .eps = eps,
            .x = x_copy,
            .w = w_copy,
        },
    };
}

pub fn rmsNormBackward(
    allocator: Allocator,
    cache: *const RmsNormCache,
    grad_y: []const f32,
) !RmsNormGrads {
    if (grad_y.len != cache.rows * cache.cols) return error.InvalidShape;
    const grad_x = try allocator.alloc(f32, cache.x.len);
    errdefer allocator.free(grad_x);
    const grad_w = try allocator.alloc(f32, cache.cols);
    errdefer allocator.free(grad_w);
    const grad_w64 = try allocator.alloc(f64, cache.cols);
    defer allocator.free(grad_w64);
    @memset(grad_w64, 0.0);

    const eps_f = toF64(cache.eps);
    const cols_f: f64 = @floatFromInt(cache.cols);
    for (0..cache.rows) |r| {
        const xrow = cache.x[r * cache.cols ..][0..cache.cols];
        const grow = grad_y[r * cache.cols ..][0..cache.cols];
        const inv = 1.0 / @sqrt(sumSqF64(xrow) / cols_f + eps_f);
        const inv2 = inv * inv;
        var dot: f64 = 0.0;
        for (0..cache.cols) |i| {
            const gi = toF64(grow[i]);
            const xi = toF64(xrow[i]);
            dot += gi * toF64(cache.w[i]) * xi;
            grad_w64[i] += gi * xi * inv;
        }
        const scale_term = dot * inv2 / cols_f;
        for (0..cache.cols) |i| {
            const gwi = toF64(grow[i]) * toF64(cache.w[i]);
            grad_x[r * cache.cols + i] = toF32(inv * (gwi - toF64(xrow[i]) * scale_term));
        }
    }
    for (0..cache.cols) |i| grad_w[i] = toF32(grad_w64[i]);

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_w = grad_w,
    };
}

// ---------------------------------------------------------------------------
// Finite-difference test helpers
// ---------------------------------------------------------------------------

pub const TestRng = struct {
    state: u64 = 0x9e3779b97f4a7c15,

    pub fn nextU32(self: *TestRng) u32 {
        var x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        const r: u64 = x *% 0x2545F4914F6CDD1D;
        return @truncate(r >> 32);
    }

    pub fn nextF32(self: *TestRng, lo: f32, hi: f32) f32 {
        const u = self.nextU32();
        const t = @as(f32, @floatFromInt(u)) / 4294967296.0;
        return lo + (hi - lo) * t;
    }

    pub fn fill(self: *TestRng, slice: []f32, lo: f32, hi: f32) void {
        for (slice) |*v| v.* = self.nextF32(lo, hi);
    }
};

pub fn dotLoss(a: []const f32, w: []const f32) !f64 {
    if (a.len != w.len) return error.LengthMismatch;
    var s: f64 = 0.0;
    for (a, w) |av, wv| s += toF64(av) * toF64(wv);
    return s;
}

pub fn dotLossUnchecked(xs: []const f32, w: []const f32) f64 {
    var acc: f64 = 0.0;
    for (xs, w) |x, g| acc += toF64(x) * toF64(g);
    return acc;
}

pub const FdTarget = struct {
    name: []const u8,
    param: []f32,
    analytic: []const f32,
};

pub fn checkFiniteDiffRel(
    comptime Ctx: type,
    ctx: *Ctx,
    comptime loss_fn: fn (*Ctx) anyerror!f64,
    targets: []const FdTarget,
    eps: f64,
    tol: f64,
) !void {
    const eps_f: f32 = @floatCast(eps);
    for (targets) |target| {
        try std.testing.expectEqual(target.param.len, target.analytic.len);
        for (target.param, target.analytic) |*p, ana| {
            const orig = p.*;
            p.* = orig + eps_f;
            const lp = try loss_fn(ctx);
            p.* = orig - eps_f;
            const lm = try loss_fn(ctx);
            p.* = orig;
            const fd = (lp - lm) / (2.0 * eps);
            const ana_f = toF64(ana);
            const diff = @abs(fd - ana_f);
            const scale = @max(1.0, @max(@abs(fd), @abs(ana_f)));
            if (diff > tol * scale) {
                std.debug.print("FD mismatch {s}: fd={d:.8} ana={d:.8} diff={d:.8} (tol={d})\n", .{
                    target.name, fd, ana_f, diff, tol,
                });
                return error.FiniteDiffMismatch;
            }
        }
    }
}

pub fn checkFiniteDiffAbs(
    comptime Ctx: type,
    ctx: *Ctx,
    comptime loss_fn: fn (*Ctx) anyerror!f64,
    targets: []const FdTarget,
    eps: f32,
    tol: f32,
) !void {
    for (targets) |tgt| {
        try std.testing.expectEqual(tgt.param.len, tgt.analytic.len);
        for (tgt.param, 0..) |orig, i| {
            tgt.param[i] = orig + eps;
            const lp = try loss_fn(ctx);
            tgt.param[i] = orig - eps;
            const lm = try loss_fn(ctx);
            tgt.param[i] = orig;
            const fd: f32 = @floatCast((lp - lm) / (2.0 * @as(f64, eps)));
            const diff = @abs(fd - tgt.analytic[i]);
            if (diff > tol) {
                std.debug.print("FD mismatch {s}[{d}]: analytic={d} fd={d} diff={d}\n", .{
                    tgt.name, i, tgt.analytic[i], fd, diff,
                });
                return error.FiniteDiffMismatch;
            }
        }
    }
}
