// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Native Zig port of `hi2/moe.py` and `hi2/transform.py`:
//!   - expert tensor discovery, fused-expert expansion, grouping and allocation
//!     weights, plus the MoE `w13` quantization policy;
//!   - TFQ-style Rademacher signs, orthonormal FWHT, 1D/row/2D rotations and
//!     their inverse transforms, with the Python work-dtype rules preserved;
//!   - 128x128 block RMS, excess kurtosis, Lloyd-Max Gaussian levels and tile
//!     quantization with optional per-tile scale polish;
//!   - v6 transform metadata validation and stored-basis reconstruction.
//!
//! Tensor arguments are plain row-major `[]T` slices with explicit dimensions;
//! no Python, no codec/Viterbi math and no external runtime is required.

const std = @import("std");

pub const TILE: usize = 128;
pub const SEED_COL: u64 = 0x12345678;
pub const SEED_ROW: u64 = 0x9E3779B9;
pub const HASH_MUL: u32 = 2654435761; // Knuth's 32-bit multiplicative constant
pub const TILE_H_V6: usize = 16;
pub const TILE_W_V6: usize = 16;
pub const SUPPORTED_ROT_IN = [_]usize{ 128, 256, 512 };
pub const SUPPORTED_ROT_OUT = [_]usize{ 1, 128 };
pub const DEFAULT_SHARE_FLOOR: f64 = 0.05;

pub const DType = enum { f16, bf16, f32, f64, i8, i16, i32, u8 };

pub fn isFloatingPoint(dtype: DType) bool {
    return switch (dtype) {
        .f16, .bf16, .f32, .f64 => true,
        .i8, .i16, .i32, .u8 => false,
    };
}

fn WorkType(comptime T: type) type {
    // `hi2.numerics.work_dtype`: CPU/exporter keeps f32/f64, everything else
    // (f16/bf16) is computed in f64 and cast back to the input dtype.
    comptime std.debug.assert(T == f16 or T == f32 or T == f64);
    return if (T == f32 or T == f64) T else f64;
}

fn isPowerOfTwo(n: usize) bool {
    return n != 0 and (n & (n - 1)) == 0;
}

pub fn validateTile(tile: usize) !void {
    if (tile < 2 or !isPowerOfTwo(tile)) return error.InvalidTile;
}

/// TFQ's `pw_sgn`: deterministic +-1 from `((seed ^ idx) * 2^32/phi)`.
pub fn sgn(seed: u64, idx: u64) i8 {
    const s: u32 = @truncate(seed);
    const i: u32 = @truncate(idx);
    const h: u32 = (s ^ i) *% HASH_MUL;
    return if (((h >> 31) & 1) != 0) -1 else 1;
}

fn signAs(comptime T: type, seed: u64, idx: u64) T {
    return if (sgn(seed, idx) < 0) @as(T, -1.0) else @as(T, 1.0);
}

/// Sign vector for global indices `offset .. offset+size-1`.
pub fn rademacher(allocator: std.mem.Allocator, size: usize, seed: u64, offset: u64) ![]f64 {
    const out = try allocator.alloc(f64, size);
    for (0..size) |j| {
        out[j] = if (sgn(seed, offset +% @as(u64, @intCast(j))) < 0) -1.0 else 1.0;
    }
    return out;
}

/// Normalised Walsh-Hadamard matrix `H_size` (symmetric, `H @ H = I`).
pub fn hadamard(comptime T: type, allocator: std.mem.Allocator, size: usize) ![]T {
    if (size < 2 or !isPowerOfTwo(size)) return error.InvalidTile;
    const out = try allocator.alloc(T, size * size);
    const inv_sqrt: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(size)));
    for (0..size) |r| {
        for (0..size) |c| {
            const positive = (@popCount(@as(usize, r & c)) & 1) == 0;
            const v: f64 = if (positive) inv_sqrt else -inv_sqrt;
            out[r * size + c] = @floatCast(v);
        }
    }
    return out;
}

fn fwhtUnchecked(comptime T: type, data: []T) void {
    const n = data.len;
    var step: usize = 1;
    while (step < n) : (step *= 2) {
        var i: usize = 0;
        while (i < n) : (i += 2 * step) {
            for (0..step) |j| {
                const a = data[i + j];
                const b = data[i + step + j];
                data[i + j] = a + b;
                data[i + step + j] = a - b;
            }
        }
    }
}

fn fwhtOrthoUnchecked(comptime T: type, data: []T) void {
    fwhtUnchecked(T, data);
    if (data.len <= 1) return;
    const s: T = @sqrt(@as(T, @floatFromInt(data.len)));
    for (data) |*v| v.* /= s;
}

fn fwhtAxisUnchecked(comptime T: type, data: []T, axis_len: usize, axis_stride: usize) void {
    if (axis_len <= 1 or data.len == 0) return;
    const group = axis_len * axis_stride;
    const outer = data.len / group;
    var o: usize = 0;
    while (o < outer) : (o += 1) {
        const base = o * group;
        var step: usize = 1;
        while (step < axis_len) : (step *= 2) {
            var block: usize = 0;
            while (block < axis_len) : (block += 2 * step) {
                for (0..step) |j| {
                    const a_base = base + (block + j) * axis_stride;
                    const b_base = base + (block + step + j) * axis_stride;
                    for (0..axis_stride) |off| {
                        const a = data[a_base + off];
                        const b = data[b_base + off];
                        data[a_base + off] = a + b;
                        data[b_base + off] = a - b;
                    }
                }
            }
        }
    }
}

fn fwhtOrthoAxisUnchecked(comptime T: type, data: []T, axis_len: usize, axis_stride: usize) void {
    fwhtAxisUnchecked(T, data, axis_len, axis_stride);
    if (axis_len <= 1) return;
    const s: T = @sqrt(@as(T, @floatFromInt(axis_len)));
    for (data) |*v| v.* /= s;
}

fn validateFwhtAxis(data_len: usize, axis_len: usize, axis_stride: usize) !void {
    if (!isPowerOfTwo(axis_len)) return error.NotPowerOfTwo;
    if (axis_stride == 0) return error.InvalidShape;
    const group = std.math.mul(usize, axis_len, axis_stride) catch return error.InvalidShape;
    if (data_len % group != 0) return error.InvalidShape;
}

/// Unnormalised FWHT along an arbitrary axis laid out as
/// `[outer, axis_len, axis_stride]` row-major.
pub fn fwhtAxis(comptime T: type, data: []T, axis_len: usize, axis_stride: usize) !void {
    try validateFwhtAxis(data.len, axis_len, axis_stride);
    fwhtAxisUnchecked(T, data, axis_len, axis_stride);
}

/// Orthonormal FWHT along an arbitrary axis (its own inverse).
pub fn fwhtOrthoAxis(comptime T: type, data: []T, axis_len: usize, axis_stride: usize) !void {
    try validateFwhtAxis(data.len, axis_len, axis_stride);
    fwhtOrthoAxisUnchecked(T, data, axis_len, axis_stride);
}

fn validateTransformShape(data_len: usize, rows: usize, cols: usize, tile: usize) !void {
    try validateTile(tile);
    const total = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (total != data_len) return error.InvalidShape;
    if (cols % tile != 0) return error.NotDivisibleByTile;
}

fn validateRowsShape(data_len: usize, rows: usize, cols: usize, tile: usize) !void {
    try validateTile(tile);
    const total = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (total != data_len) return error.InvalidShape;
    if (rows % tile != 0) return error.NotDivisibleByTile;
}

fn rot1dWork(
    comptime W: type,
    data: []W,
    rows: usize,
    cols: usize,
    col_seed: u64,
    col_off: u64,
    tile: usize,
) void {
    const ct = cols / tile;
    for (0..rows) |r| {
        const row = data[r * cols ..][0..cols];
        for (0..ct) |ci| {
            const block = row[ci * tile ..][0..tile];
            for (0..tile) |j| {
                const gidx = col_off +% @as(u64, @intCast(ci * tile + j));
                block[j] *= signAs(W, col_seed, gidx);
            }
            fwhtOrthoUnchecked(W, block);
        }
    }
}

fn unrot1dWork(
    comptime W: type,
    data: []W,
    rows: usize,
    cols: usize,
    col_seed: u64,
    col_off: u64,
    tile: usize,
) void {
    const ct = cols / tile;
    for (0..rows) |r| {
        const row = data[r * cols ..][0..cols];
        for (0..ct) |ci| {
            const block = row[ci * tile ..][0..tile];
            fwhtOrthoUnchecked(W, block);
            for (0..tile) |j| {
                const gidx = col_off +% @as(u64, @intCast(ci * tile + j));
                block[j] *= signAs(W, col_seed, gidx);
            }
        }
    }
}

fn rotRows1dWork(
    comptime W: type,
    data: []W,
    rows: usize,
    cols: usize,
    row_seed: u64,
    row_off: u64,
    tile: usize,
) void {
    const rt = rows / tile;
    for (0..rt) |ri| {
        const r0 = ri * tile;
        const block = data[r0 * cols ..][0 .. tile * cols];
        for (0..tile) |j| {
            const gidx = row_off +% @as(u64, @intCast(r0 + j));
            const s = signAs(W, row_seed, gidx);
            const row = block[j * cols ..][0..cols];
            for (row) |*v| v.* *= s;
        }
        fwhtOrthoAxisUnchecked(W, block, tile, cols);
    }
}

fn unrotRows1dWork(
    comptime W: type,
    data: []W,
    rows: usize,
    cols: usize,
    row_seed: u64,
    row_off: u64,
    tile: usize,
) void {
    const rt = rows / tile;
    for (0..rt) |ri| {
        const r0 = ri * tile;
        const block = data[r0 * cols ..][0 .. tile * cols];
        fwhtOrthoAxisUnchecked(W, block, tile, cols);
        for (0..tile) |j| {
            const gidx = row_off +% @as(u64, @intCast(r0 + j));
            const s = signAs(W, row_seed, gidx);
            const row = block[j * cols ..][0..cols];
            for (row) |*v| v.* *= s;
        }
    }
}

fn rot2dWork(
    comptime W: type,
    data: []W,
    rows: usize,
    cols: usize,
    row_seed: u64,
    col_seed: u64,
    row_off: u64,
    col_off: u64,
) void {
    const rt = rows / TILE;
    const ct = cols / TILE;
    for (0..rt) |ri| {
        for (0..ct) |ci| {
            for (0..TILE) |i| {
                const row_idx = ri * TILE + i;
                const dl = signAs(W, row_seed, row_off +% @as(u64, @intCast(row_idx)));
                const row = data[row_idx * cols + ci * TILE ..][0..TILE];
                for (0..TILE) |j| {
                    const dr = signAs(W, col_seed, col_off +% @as(u64, @intCast(ci * TILE + j)));
                    row[j] = row[j] * dr * dl;
                }
            }
        }
    }
    // axis=1 of the [rt, TILE, ct, TILE] view: rows within every TILE-row strip.
    for (0..rt) |ri| {
        const block = data[ri * TILE * cols ..][0 .. TILE * cols];
        fwhtOrthoAxisUnchecked(W, block, TILE, cols);
    }
    // axis=3: columns within every TILE-wide strip.
    for (0..rows) |r| {
        const row = data[r * cols ..][0..cols];
        for (0..ct) |ci| {
            fwhtOrthoUnchecked(W, row[ci * TILE ..][0..TILE]);
        }
    }
}

const WorkKind = enum { rot1d, unrot1d, rot_rows_1d, unrot_rows_1d, rot_2d };

fn runWork(
    comptime kind: WorkKind,
    comptime W: type,
    data: []W,
    rows: usize,
    cols: usize,
    seed_a: u64,
    seed_b: u64,
    off_a: u64,
    off_b: u64,
    tile: usize,
) void {
    switch (kind) {
        .rot1d => rot1dWork(W, data, rows, cols, seed_a, off_a, tile),
        .unrot1d => unrot1dWork(W, data, rows, cols, seed_a, off_a, tile),
        .rot_rows_1d => rotRows1dWork(W, data, rows, cols, seed_a, off_a, tile),
        .unrot_rows_1d => unrotRows1dWork(W, data, rows, cols, seed_a, off_a, tile),
        .rot_2d => rot2dWork(W, data, rows, cols, seed_a, seed_b, off_a, off_b),
    }
}

fn transformAlloc(
    comptime T: type,
    comptime kind: WorkKind,
    allocator: std.mem.Allocator,
    src: []const T,
    rows: usize,
    cols: usize,
    seed_a: u64,
    seed_b: u64,
    off_a: u64,
    off_b: u64,
    tile: usize,
) ![]T {
    const W = WorkType(T);
    if (T == W) {
        const out = try allocator.alloc(T, src.len);
        errdefer allocator.free(out);
        @memcpy(out, src);
        runWork(kind, T, out, rows, cols, seed_a, seed_b, off_a, off_b, tile);
        return out;
    }
    const work = try allocator.alloc(W, src.len);
    defer allocator.free(work);
    for (src, 0..) |v, i| work[i] = @floatCast(v);
    runWork(kind, W, work, rows, cols, seed_a, seed_b, off_a, off_b, tile);
    const out = try allocator.alloc(T, src.len);
    errdefer allocator.free(out);
    for (work, 0..) |v, i| out[i] = @floatCast(v);
    return out;
}

/// `W~ = W D_R H` on every `tile`-wide column strip of `w[rows, cols]`.
pub fn rot1d(
    comptime T: type,
    allocator: std.mem.Allocator,
    src: []const T,
    rows: usize,
    cols: usize,
    col_seed: u64,
    col_off: u64,
    tile: usize,
) ![]T {
    try validateTransformShape(src.len, rows, cols, tile);
    return transformAlloc(T, .rot1d, allocator, src, rows, cols, col_seed, 0, col_off, 0, tile);
}

/// Inverse of `rot1d`: `W = W~ H D_R` per `tile`-wide column strip.
pub fn unrot1d(
    comptime T: type,
    allocator: std.mem.Allocator,
    src: []const T,
    rows: usize,
    cols: usize,
    col_seed: u64,
    col_off: u64,
    tile: usize,
) ![]T {
    try validateTransformShape(src.len, rows, cols, tile);
    return transformAlloc(T, .unrot1d, allocator, src, rows, cols, col_seed, 0, col_off, 0, tile);
}

/// `W~ = H D_L W` on every `tile`-wide row strip along axis -2.
pub fn rotRows1d(
    comptime T: type,
    allocator: std.mem.Allocator,
    src: []const T,
    rows: usize,
    cols: usize,
    row_seed: u64,
    row_off: u64,
    tile: usize,
) ![]T {
    try validateRowsShape(src.len, rows, cols, tile);
    return transformAlloc(T, .rot_rows_1d, allocator, src, rows, cols, row_seed, 0, row_off, 0, tile);
}

/// Inverse of `rotRows1d`: `W = D_L H W~` per `tile`-wide row strip.
pub fn unrotRows1d(
    comptime T: type,
    allocator: std.mem.Allocator,
    src: []const T,
    rows: usize,
    cols: usize,
    row_seed: u64,
    row_off: u64,
    tile: usize,
) ![]T {
    try validateRowsShape(src.len, rows, cols, tile);
    return transformAlloc(T, .unrot_rows_1d, allocator, src, rows, cols, row_seed, 0, row_off, 0, tile);
}

/// Pre-GEMM activation rotation `H D_R x` (row layout: `x D_R H`).
pub fn rotActivation(
    comptime T: type,
    allocator: std.mem.Allocator,
    src: []const T,
    rows: usize,
    k: usize,
    col_seed: u64,
    col_off: u64,
    tile: usize,
) ![]T {
    try validateTransformShape(src.len, rows, k, tile);
    return transformAlloc(T, .rot1d, allocator, src, rows, k, col_seed, 0, col_off, 0, tile);
}

/// Post-GEMM output un-rotation `D_L H y` (row layout: `y H D_L`).
pub fn unrotOutput(
    comptime T: type,
    allocator: std.mem.Allocator,
    src: []const T,
    rows: usize,
    n: usize,
    row_seed: u64,
    row_off: u64,
    tile: usize,
) ![]T {
    try validateTransformShape(src.len, rows, n, tile);
    return transformAlloc(T, .unrot1d, allocator, src, rows, n, row_seed, 0, row_off, 0, tile);
}

/// Full 2-D rotation `W~ = H D_L W D_R H` on every `128 x 128` tile.
pub fn rot2d(
    comptime T: type,
    allocator: std.mem.Allocator,
    src: []const T,
    rows: usize,
    cols: usize,
    row_seed: u64,
    col_seed: u64,
    row_off: u64,
    col_off: u64,
) ![]T {
    const total = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (total != src.len) return error.InvalidShape;
    if (rows % TILE != 0 or cols % TILE != 0) return error.NotDivisibleByTile;
    return transformAlloc(T, .rot_2d, allocator, src, rows, cols, row_seed, col_seed, row_off, col_off, TILE);
}

// ---------------------------------------------------------------- block scaling

/// TFQ's one scale per `128 x 128` tile: `RMS(tile)` cast to float32.
pub fn blockRms(
    comptime T: type,
    allocator: std.mem.Allocator,
    w: []const T,
    rows: usize,
    cols: usize,
) ![]f32 {
    const total = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (total != w.len) return error.InvalidShape;
    if (rows % TILE != 0 or cols % TILE != 0) return error.NotDivisibleByTile;
    const rt = rows / TILE;
    const ct = cols / TILE;
    const out = try allocator.alloc(f32, rt * ct);
    const count: f64 = @floatFromInt(TILE * TILE);
    for (0..rt) |ri| {
        for (0..ct) |ci| {
            var sum: f64 = 0.0;
            for (0..TILE) |i| {
                const row = w[(ri * TILE + i) * cols + ci * TILE ..][0..TILE];
                for (row) |v| {
                    const fv: f64 = @floatCast(v);
                    sum += fv * fv;
                }
            }
            const rms = @sqrt(sum / count);
            out[ri * ct + ci] = @floatCast(rms);
        }
    }
    return out;
}

/// Excess kurtosis; should fall to ~0 for a Gaussianised tile.
pub fn kurtosis(comptime T: type, x: []const T) f64 {
    if (x.len == 0) return std.math.nan(f64);
    const n: f64 = @floatFromInt(x.len);
    var mean: f64 = 0.0;
    for (x) |v| {
        const fv: f64 = @floatCast(v);
        mean += fv;
    }
    mean /= n;
    var variance: f64 = 0.0;
    for (x) |v| {
        const fv: f64 = @floatCast(v);
        const d: f64 = fv - mean;
        variance += d * d;
    }
    variance /= n;
    if (variance == 0.0) return 0.0;
    var fourth: f64 = 0.0;
    for (x) |v| {
        const fv: f64 = @floatCast(v);
        const d: f64 = fv - mean;
        const d2 = d * d;
        fourth += d2 * d2;
    }
    fourth /= n;
    return fourth / (variance * variance) - 3.0;
}

// ---------------------------------------------------------------- Gaussian codebook

const SQRT2: f64 = 1.4142135623730951;
const SQRT2PI: f64 = 2.5066282746310002;

fn erfSeries(x: f64) f64 {
    const x2 = x * x;
    var term = x;
    var sum = x;
    var n: usize = 1;
    while (n < 300) : (n += 1) {
        const nf: f64 = @floatFromInt(n);
        term *= -x2 / nf * (2.0 * nf - 1.0) / (2.0 * nf + 1.0);
        sum += term;
        if (@abs(term) <= @abs(sum) * 1e-17) break;
    }
    return (2.0 / @sqrt(std.math.pi)) * sum;
}

fn erfcPositive(x: f64) f64 {
    if (x < 1.5) return 1.0 - erfSeries(x);
    // Q(1/2, x^2) via the NR incomplete-gamma continued fraction.
    const x2 = x * x;
    var b = x2 + 0.5;
    var c: f64 = 1.0e300;
    var d = 1.0 / b;
    var h = d;
    var i: usize = 1;
    while (i < 1000) : (i += 1) {
        const ii: f64 = @floatFromInt(i);
        const an = -ii * (ii - 0.5);
        b += 2.0;
        d = an * d + b;
        if (@abs(d) < 1e-300) d = 1e-300;
        c = b + an / c;
        if (@abs(c) < 1e-300) c = 1e-300;
        d = 1.0 / d;
        const delta = d * c;
        h *= delta;
        if (@abs(delta - 1.0) < 1e-16) break;
    }
    const factor = @exp(-x2) * x / @sqrt(std.math.pi);
    return factor * h;
}

fn erfcApprox(x: f64) f64 {
    if (x >= 0.0) return erfcPositive(x);
    return 2.0 - erfcPositive(-x);
}

/// Standard normal density.
pub fn normalPdf(x: f64) f64 {
    return @exp(-0.5 * x * x) / SQRT2PI;
}

/// Standard normal cumulative distribution `0.5 * erfc(-x / sqrt(2))`.
pub fn normalCdf(x: f64) f64 {
    return 0.5 * erfcApprox(-x / SQRT2);
}

/// Standard normal inverse CDF (Acklam rational initialiser + Halley polish).
pub fn normalInvCdf(p: f64) !f64 {
    if (!(p > 0.0 and p < 1.0)) return error.InvalidProbability;
    const p_low: f64 = 0.02425;
    const p_high: f64 = 1.0 - p_low;
    const a1: f64 = -3.969683028665376e+01;
    const a2: f64 = 2.209460984245205e+02;
    const a3: f64 = -2.759285104469687e+02;
    const a4: f64 = 1.383577518672690e+02;
    const a5: f64 = -3.066479806614716e+01;
    const a6: f64 = 2.506628277459239e+00;
    const b1: f64 = -5.447609879822406e+01;
    const b2: f64 = 1.615858368580409e+02;
    const b3: f64 = -1.556989798598866e+02;
    const b4: f64 = 6.680131188771972e+01;
    const b5: f64 = -1.328068155288572e+01;
    const c1: f64 = -7.784894002430293e-03;
    const c2: f64 = -3.223964580411365e-01;
    const c3: f64 = -2.400758277161838e+00;
    const c4: f64 = -2.549732539343734e+00;
    const c5: f64 = 4.374664141464968e+00;
    const c6: f64 = 2.938163982698783e+00;
    const d1: f64 = 7.784695709041462e-03;
    const d2: f64 = 3.224671290700398e-01;
    const d3: f64 = 2.445134137142996e+00;
    const d4: f64 = 3.754408661907416e+00;

    var x: f64 = undefined;
    if (p < p_low) {
        const q = @sqrt(-2.0 * @log(p));
        x = (((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    } else if (p <= p_high) {
        const q = p - 0.5;
        const r = q * q;
        x = (((((a1 * r + a2) * r + a3) * r + a4) * r + a5) * r + a6) * q /
            (((((b1 * r + b2) * r + b3) * r + b4) * r + b5) * r + 1.0);
    } else {
        const q = @sqrt(-2.0 * @log(1.0 - p));
        x = -(((((c1 * q + c2) * q + c3) * q + c4) * q + c5) * q + c6) /
            ((((d1 * q + d2) * q + d3) * q + d4) * q + 1.0);
    }
    var refine: usize = 0;
    while (refine < 2) : (refine += 1) {
        const e = normalCdf(x) - p;
        if (e == 0.0) break;
        const u = e * SQRT2PI * @exp(0.5 * x * x);
        x -= u / (1.0 + 0.5 * x * u);
    }
    return x;
}

/// Converged MSE-optimal Lloyd-Max centroids for `N(0, 1)` at `2**bits` levels.
pub fn gaussLevels(allocator: std.mem.Allocator, bits: u8) ![]f64 {
    if (bits < 1) return error.InvalidBits;
    if (bits >= @bitSizeOf(usize)) return error.InvalidBits;
    const k: usize = @as(usize, 1) << @intCast(bits);
    const inf = std.math.inf(f64);
    const edges = try allocator.alloc(f64, k + 1);
    defer allocator.free(edges);
    const levels = try allocator.alloc(f64, k);
    errdefer allocator.free(levels);
    const next_levels = try allocator.alloc(f64, k);
    defer allocator.free(next_levels);

    edges[0] = -inf;
    edges[k] = inf;
    for (1..k) |i| {
        const p = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(k));
        edges[i] = try normalInvCdf(p);
    }
    @memset(levels, 0.0);
    var iter: usize = 0;
    while (iter < 200) : (iter += 1) {
        for (0..k) |i| {
            const a = edges[i];
            const b = edges[i + 1];
            const pa: f64 = if (a == -inf) 0.0 else normalCdf(a);
            const pb: f64 = if (b == inf) 1.0 else normalCdf(b);
            const lo: f64 = if (a == -inf) 0.0 else normalPdf(a);
            const hi: f64 = if (b == inf) 0.0 else normalPdf(b);
            next_levels[i] = (lo - hi) / (pb - pa);
        }
        var max_diff: f64 = 0.0;
        for (0..k) |i| {
            max_diff = @max(max_diff, @abs(next_levels[i] - levels[i]));
            levels[i] = next_levels[i];
        }
        if (max_diff < 1e-13) break;
        for (0..k - 1) |i| {
            edges[i + 1] = 0.5 * (levels[i] + levels[i + 1]);
        }
    }
    return levels;
}

fn bucketize(ratio: f64, bounds: []const f64) usize {
    // `torch.bucketize(..., right=False)`: first boundary >= ratio.
    var lo: usize = 0;
    var hi: usize = bounds.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        if (bounds[mid] < ratio) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

pub fn QuantizedTileGauss(comptime T: type) type {
    return struct {
        dequantized: []T,
        scales: []f32,

        pub fn deinit(self: @This(), allocator: std.mem.Allocator) void {
            allocator.free(self.dequantized);
            allocator.free(self.scales);
        }
    };
}

/// One Gaussian codebook per tile: `w_q = level(nearest) * sigma_tile`.
pub fn quantizeTileGauss(
    comptime T: type,
    allocator: std.mem.Allocator,
    w: []const T,
    rows: usize,
    cols: usize,
    bits: u8,
    polish_scale: bool,
) !QuantizedTileGauss(T) {
    const scales = try blockRms(T, allocator, w, rows, cols);
    errdefer allocator.free(scales);
    const levels = try gaussLevels(allocator, bits);
    defer allocator.free(levels);
    const k = levels.len;
    const bounds = try allocator.alloc(f64, k - 1);
    defer allocator.free(bounds);
    for (0..k - 1) |i| bounds[i] = 0.5 * (levels[i] + levels[i + 1]);

    const rt = rows / TILE;
    const ct = cols / TILE;
    const sc = try allocator.alloc(f64, rt * ct);
    defer allocator.free(sc);
    for (scales, 0..) |s, i| sc[i] = @floatCast(s);

    if (polish_scale) {
        for (0..rt) |ri| {
            for (0..ct) |ci| {
                const sigma = sc[ri * ct + ci];
                const spread = @max(sigma, 1e-30);
                var num: f64 = 0.0;
                var den: f64 = 0.0;
                for (0..TILE) |i| {
                    const row = w[(ri * TILE + i) * cols + ci * TILE ..][0..TILE];
                    for (row) |v| {
                        const wv: f64 = @floatCast(v);
                        const idx = bucketize(wv / spread, bounds);
                        const c = levels[idx];
                        num += wv * c;
                        den += c * c;
                    }
                }
                const refit = num / @max(den, 1e-30);
                sc[ri * ct + ci] = refit;
                scales[ri * ct + ci] = @floatCast(refit);
            }
        }
    }

    const dequantized = try allocator.alloc(T, w.len);
    errdefer allocator.free(dequantized);
    for (0..rt) |ri| {
        for (0..ct) |ci| {
            const sigma = sc[ri * ct + ci];
            const spread = @max(sigma, 1e-30);
            for (0..TILE) |i| {
                const row_off = (ri * TILE + i) * cols + ci * TILE;
                for (0..TILE) |j| {
                    const wv: f64 = @floatCast(w[row_off + j]);
                    const idx = bucketize(wv / spread, bounds);
                    dequantized[row_off + j] = @floatCast(levels[idx] * sigma);
                }
            }
        }
    }
    return .{ .dequantized = dequantized, .scales = scales };
}

// ---------------------------------------------------------------- MoE naming / policy

pub const ExpertParts = struct {
    prefix: []const u8,
    expert: usize,
    proj: []const u8,
};

fn isWordByte(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or
        (b >= '0' and b <= '9') or b == '_' or b >= 0x80;
}

fn prefixHasWordBoundary(name: []const u8, idx: usize) bool {
    return idx == 0 or !isWordByte(name[idx - 1]);
}

const ParsedExpertRest = struct { expert: usize, proj: []const u8 };

fn parseExpertRest(rest: []const u8) ?ParsedExpertRest {
    // `^\.(?P<e>\d+)\.(?P<proj>[^.]+)(?:\.weight)?$`
    if (rest.len < 3 or rest[0] != '.') return null;
    var p: usize = 1;
    const ds = p;
    while (p < rest.len and std.ascii.isDigit(rest[p])) : (p += 1) {}
    if (p == ds) return null;
    const expert = std.fmt.parseInt(usize, rest[ds..p], 10) catch return null;
    if (p >= rest.len or rest[p] != '.') return null;
    p += 1;
    if (p >= rest.len) return null;
    const proj_start = p;
    if (std.mem.indexOfScalarPos(u8, rest, p, '.')) |dot| {
        if (dot == proj_start) return null;
        if (!std.mem.eql(u8, rest[dot + 1 ..], "weight")) return null;
        return .{ .expert = expert, .proj = rest[proj_start..dot] };
    }
    return .{ .expert = expert, .proj = rest[proj_start..] };
}

/// `(group prefix, expert index, projection)` or null for a non-expert name.
pub fn expertParts(name: []const u8) ?ExpertParts {
    var search: usize = 0;
    while (search < name.len) {
        const idx = std.mem.indexOfPos(u8, name, search, "experts") orelse break;
        if (prefixHasWordBoundary(name, idx)) {
            const rest = name[idx + "experts".len ..];
            if (parseExpertRest(rest)) |parsed| {
                return .{
                    .prefix = name[0 .. idx + "experts".len],
                    .expert = parsed.expert,
                    .proj = parsed.proj,
                };
            }
        }
        search = idx + 1;
    }
    return null;
}

/// Name with the expert index replaced by `*`: one key per layer and projection.
pub fn groupKey(allocator: std.mem.Allocator, name: []const u8) ![]u8 {
    const p = expertParts(name) orelse return allocator.dupe(u8, name);
    return std.fmt.allocPrint(allocator, "{s}.*.{s}", .{ p.prefix, p.proj });
}

/// For an expert `up_proj` (`w3`), the `gate_proj` (`w1`) sharing its input.
pub fn siblingLeader(allocator: std.mem.Allocator, name: []const u8) !?[]u8 {
    const p = expertParts(name) orelse return null;
    const leader: []const u8 = if (std.mem.eql(u8, p.proj, "up_proj"))
        "gate_proj"
    else if (std.mem.eql(u8, p.proj, "w3"))
        "w1"
    else
        return null;
    return try std.fmt.allocPrint(allocator, "{s}.{d}.{s}", .{ p.prefix, p.expert, leader });
}

fn matchW13At(name: []const u8, i: usize) bool {
    // `experts?(?:\.\d+)?\.(?:gate_proj|up_proj|gate_up_proj|gate_up|w1|w3|w13)(?:\.|$)`
    const base = "expert";
    if (!std.mem.startsWith(u8, name[i..], base)) return false;
    var p = i + base.len;
    if (p < name.len and name[p] == 's') p += 1;
    if (p < name.len and name[p] == '.') {
        var q = p + 1;
        const ds = q;
        while (q < name.len and std.ascii.isDigit(name[q])) : (q += 1) {}
        if (q > ds) p = q;
    }
    if (p >= name.len or name[p] != '.') return false;
    p += 1;
    const keywords = [_][]const u8{
        "gate_proj", "up_proj", "gate_up_proj", "gate_up", "w1", "w3", "w13",
    };
    for (keywords) |kw| {
        if (std.mem.startsWith(u8, name[p..], kw)) {
            const end = p + kw.len;
            if (end == name.len or name[end] == '.') return true;
        }
    }
    return false;
}

/// True for MoE gate/up (`w13`) projections that must keep `col_scale=None` and
/// `rot_out=1` (shared-token activation transforms stay at `T`, not `T * top_k`).
pub fn isMoeW13Name(name: []const u8) bool {
    var i: usize = 0;
    while (i < name.len) : (i += 1) {
        if (i == 0 or name[i - 1] == '.') {
            if (matchW13At(name, i)) return true;
        }
    }
    return false;
}

fn matchesAnyDotToken(name: []const u8, comptime tokens: []const []const u8) bool {
    var i: usize = 0;
    while (i < name.len) : (i += 1) {
        if (i != 0 and name[i - 1] != '.') continue;
        for (tokens) |tok| {
            if (std.mem.startsWith(u8, name[i..], tok)) {
                const end = i + tok.len;
                if (end == name.len or name[end] == '.') return true;
            }
        }
    }
    return false;
}

/// Selective `rot_out = 128` is permitted only on `w2`/`down_proj` and
/// `o_proj`/`out_proj`, and never on MoE `w13`.
pub fn isRotOutAllowed(name: []const u8) bool {
    const allowed = matchesAnyDotToken(name, &.{ "down_proj", "w2", "o_proj", "out_proj" });
    return allowed and !isMoeW13Name(name);
}

/// MoE `w13` projections must keep `col_scale=None`.
pub fn allowsColScale(name: []const u8) bool {
    return !isMoeW13Name(name);
}

pub const RotPair = struct { rot_in: usize, rot_out: usize };

/// Resolve effective `(rot_in, rot_out)` enforcing the `!w13` guardrail.
pub fn resolveRoleRotV6(name: []const u8, rot_in: usize, rot_out: usize) !RotPair {
    if (!isSupportedRotIn(rot_in)) return error.UnsupportedRotIn;
    const eff_out: usize = if (rot_out > 1 and isRotOutAllowed(name)) rot_out else 1;
    if (isMoeW13Name(name) and eff_out != 1) return error.MoeW13RotOutForbidden;
    return .{ .rot_in = rot_in, .rot_out = eff_out };
}

pub fn validateRotOutV6(name: []const u8, rows: usize, rot_out: usize) !void {
    if (!isSupportedRotOut(rot_out)) return error.UnsupportedRotOut;
    if (rot_out == 1) return;
    if (!isRotOutAllowed(name)) return error.RotOutForbidden;
    if (rows == 0 or rows % rot_out != 0) return error.InvalidRotationShape;
}

// ---------------------------------------------------------------- fused experts

pub const FusedKind = enum { gate_up_proj, down_proj };

pub fn fusedKindName(kind: FusedKind) []const u8 {
    return switch (kind) {
        .gate_up_proj => "gate_up_proj",
        .down_proj => "down_proj",
    };
}

pub const FusedExpertParts = struct {
    prefix: []const u8,
    kind: FusedKind,
};

/// `(experts prefix, 'gate_up_proj'|'down_proj')` or null.
pub fn fusedExpertParts(name: []const u8) ?FusedExpertParts {
    var search: usize = 0;
    while (search < name.len) {
        const idx = std.mem.indexOfPos(u8, name, search, "experts") orelse break;
        if (prefixHasWordBoundary(name, idx)) {
            const rest = name[idx + "experts".len ..];
            if (rest.len >= 2 and rest[0] == '.') {
                const tail = rest[1..];
                const kind: ?FusedKind = if (std.mem.eql(u8, tail, "gate_up_proj") or
                    std.mem.eql(u8, tail, "gate_up_proj.weight"))
                    .gate_up_proj
                else if (std.mem.eql(u8, tail, "down_proj") or
                    std.mem.eql(u8, tail, "down_proj.weight"))
                    .down_proj
                else
                    null;
                if (kind) |k| {
                    return .{ .prefix = name[0 .. idx + "experts".len], .kind = k };
                }
            }
        }
        search = idx + 1;
    }
    return null;
}

pub const NamePredicate = struct {
    ctx: ?*const anyopaque = null,
    matches: *const fn (ctx: ?*const anyopaque, name: []const u8) bool,

    pub fn check(self: NamePredicate, name: []const u8) bool {
        return self.matches(self.ctx, name);
    }
};

/// True for 3-D `experts.{gate_up_proj,down_proj}` weights eligible for HI2.
pub fn isFusedExpertTensor(
    allocator: std.mem.Allocator,
    name: []const u8,
    shape: []const usize,
    dtype: DType,
    include: ?NamePredicate,
    exclude: ?NamePredicate,
) !bool {
    const parts = fusedExpertParts(name) orelse return false;
    if (shape.len != 3 or !isFloatingPoint(dtype)) return false;
    if (shape[0] == 0 or shape[2] == 0 or shape[2] % TILE != 0) return false;
    if (parts.kind == .gate_up_proj and (shape[1] == 0 or shape[1] % 2 != 0)) return false;
    if (include == null and exclude == null) return true;

    const sample1 = if (parts.kind == .gate_up_proj)
        try std.fmt.allocPrint(allocator, "{s}.0.gate_proj.weight", .{parts.prefix})
    else
        try std.fmt.allocPrint(allocator, "{s}.0.down_proj.weight", .{parts.prefix});
    defer allocator.free(sample1);
    const sample2: ?[]u8 = if (parts.kind == .gate_up_proj)
        try std.fmt.allocPrint(allocator, "{s}.0.up_proj.weight", .{parts.prefix})
    else
        null;
    defer if (sample2) |s| allocator.free(s);

    if (include) |inc| {
        var matched = inc.check(name) or inc.check(sample1);
        if (!matched) {
            if (sample2) |s| matched = inc.check(s);
        }
        if (!matched) return false;
    }
    if (exclude) |exc| {
        if (exc.check(name) or exc.check(sample1)) return false;
        if (sample2) |s| {
            if (exc.check(s)) return false;
        }
    }
    return true;
}

pub const LogicalExpertName = struct {
    name: []u8,
    rows: usize,
    cols: usize,
};

pub fn freeLogicalExpertNames(allocator: std.mem.Allocator, names: []LogicalExpertName) void {
    for (names) |n| allocator.free(n.name);
    allocator.free(names);
}

/// Expand a 3-D fused expert tensor into its logical 2-D projections.
pub fn fusedExpertLogicalNames(
    allocator: std.mem.Allocator,
    name: []const u8,
    shape: []const usize,
) ![]LogicalExpertName {
    const parts = fusedExpertParts(name) orelse return error.NotFusedExpertTensor;
    if (shape.len != 3) return error.NotFusedExpertTensor;
    const e_cnt = shape[0];
    const rows = shape[1];
    const k = shape[2];
    if (parts.kind == .gate_up_proj) {
        if (rows % 2 != 0) return error.OddGateUpRows;
        const inter = rows / 2;
        const out = try allocator.alloc(LogicalExpertName, e_cnt * 2);
        var filled: usize = 0;
        errdefer {
            for (out[0..filled]) |item| allocator.free(item.name);
            allocator.free(out);
        }
        for (0..e_cnt) |e| {
            out[filled] = .{
                .name = try std.fmt.allocPrint(allocator, "{s}.{d}.gate_proj.weight", .{ parts.prefix, e }),
                .rows = inter,
                .cols = k,
            };
            filled += 1;
            out[filled] = .{
                .name = try std.fmt.allocPrint(allocator, "{s}.{d}.up_proj.weight", .{ parts.prefix, e }),
                .rows = inter,
                .cols = k,
            };
            filled += 1;
        }
        return out;
    }
    const out = try allocator.alloc(LogicalExpertName, e_cnt);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |item| allocator.free(item.name);
        allocator.free(out);
    }
    for (0..e_cnt) |e| {
        out[filled] = .{
            .name = try std.fmt.allocPrint(allocator, "{s}.{d}.down_proj.weight", .{ parts.prefix, e }),
            .rows = rows,
            .cols = k,
        };
        filled += 1;
    }
    return out;
}

const KeyRename = struct { mod: []const u8, ckpt: []const u8 };

const KEY_RENAMES = [_]KeyRename{
    .{ .mod = ".self_attn.sinks", .ckpt = ".self_attn.learnable_sink_param" },
    .{ .mod = ".self_attn.gate_proj.", .ckpt = ".self_attn.linear_gate." },
    .{ .mod = ".post_self_attn_layernorm.", .ckpt = ".self_attn.post_proj_norm." },
    .{ .mod = ".post_mlp_layernorm.", .ckpt = ".mlp.post_fc2_norm." },
    .{ .mod = ".mlp.pre_expert_proj.", .ckpt = ".mlp.routed_expert_down_proj." },
    .{ .mod = ".mlp.post_expert_proj.", .ckpt = ".mlp.routed_expert_up_proj." },
    .{ .mod = ".attn_hc.fn", .ckpt = ".hc_attn_layer.hc_pre.hc_fn" },
    .{ .mod = ".attn_hc.base", .ckpt = ".hc_attn_layer.hc_pre.hc_base" },
    .{ .mod = ".attn_hc.scale", .ckpt = ".hc_attn_layer.hc_pre.hc_scale" },
    .{ .mod = ".ffn_hc.fn", .ckpt = ".hc_mlp_layer.hc_pre.hc_fn" },
    .{ .mod = ".ffn_hc.base", .ckpt = ".hc_mlp_layer.hc_pre.hc_base" },
    .{ .mod = ".ffn_hc.scale", .ckpt = ".hc_mlp_layer.hc_pre.hc_scale" },
    .{ .mod = ".hc_head.hc_fn", .ckpt = ".hc_head.hc_head_fn" },
    .{ .mod = ".hc_head.hc_base", .ckpt = ".hc_head.hc_head_base" },
    .{ .mod = ".hc_head.hc_scale", .ckpt = ".hc_head.hc_head_scale" },
};

fn pushCandidateText(
    allocator: std.mem.Allocator,
    list: *std.ArrayList([]u8),
    text: []const u8,
) !void {
    for (list.items) |p| {
        if (std.mem.eql(u8, p, text)) return;
    }
    const dup = try allocator.dupe(u8, text);
    errdefer allocator.free(dup);
    try list.append(allocator, dup);
}

fn pushOwnedCandidate(
    allocator: std.mem.Allocator,
    list: *std.ArrayList([]u8),
    owned: []u8,
) !void {
    for (list.items) |p| {
        if (std.mem.eql(u8, p, owned)) {
            allocator.free(owned);
            return;
        }
    }
    errdefer allocator.free(owned);
    try list.append(allocator, owned);
}

fn replaceAll(allocator: std.mem.Allocator, input: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, input, pos, needle)) |hit| {
        try out.appendSlice(allocator, input[pos..hit]);
        try out.appendSlice(allocator, replacement);
        pos = hit + needle.len;
    }
    try out.appendSlice(allocator, input[pos..]);
    return try out.toOwnedSlice(allocator);
}

pub fn freeCandidateKeys(allocator: std.mem.Allocator, keys: [][]u8) void {
    for (keys) |k| allocator.free(k);
    allocator.free(keys);
}

/// Candidate checkpoint keys matching an HF module path (prefix rules and
/// HY-V4-Flash renames from `model_loader.candidate_checkpoint_keys`).
pub fn candidateCheckpointKeys(allocator: std.mem.Allocator, name: []const u8) ![][]u8 {
    var prefixes = std.ArrayList([]u8).empty;
    defer {
        for (prefixes.items) |p| allocator.free(p);
        prefixes.deinit(allocator);
    }
    try pushCandidateText(allocator, &prefixes, name);

    if (std.mem.startsWith(u8, name, "model.language_model.")) {
        const rest = name["model.language_model.".len..];
        const tmp = try std.fmt.allocPrint(allocator, "model.{s}", .{rest});
        defer allocator.free(tmp);
        try pushCandidateText(allocator, &prefixes, tmp);
        try pushCandidateText(allocator, &prefixes, rest);
    } else if (std.mem.startsWith(u8, name, "language_model.")) {
        const rest = name["language_model.".len..];
        try pushCandidateText(allocator, &prefixes, rest);
        const tmp = try std.fmt.allocPrint(allocator, "model.{s}", .{rest});
        defer allocator.free(tmp);
        try pushCandidateText(allocator, &prefixes, tmp);
    } else if (std.mem.startsWith(u8, name, "model.")) {
        const rest = name["model.".len..];
        const tmp = try std.fmt.allocPrint(allocator, "model.language_model.{s}", .{rest});
        defer allocator.free(tmp);
        try pushCandidateText(allocator, &prefixes, tmp);
    } else {
        const t1 = try std.fmt.allocPrint(allocator, "model.{s}", .{name});
        defer allocator.free(t1);
        try pushCandidateText(allocator, &prefixes, t1);
        const t2 = try std.fmt.allocPrint(allocator, "model.language_model.{s}", .{name});
        defer allocator.free(t2);
        try pushCandidateText(allocator, &prefixes, t2);
    }
    if (std.mem.startsWith(u8, name, "model.vision_tower.")) {
        const rest = name["model.vision_tower.".len..];
        const tmp = try std.fmt.allocPrint(allocator, "vit.{s}", .{rest});
        defer allocator.free(tmp);
        try pushCandidateText(allocator, &prefixes, tmp);
    } else if (std.mem.startsWith(u8, name, "vit.")) {
        const rest = name["vit.".len..];
        const tmp = try std.fmt.allocPrint(allocator, "model.vision_tower.{s}", .{rest});
        defer allocator.free(tmp);
        try pushCandidateText(allocator, &prefixes, tmp);
    }

    var out = std.ArrayList([]u8).empty;
    errdefer {
        for (out.items) |p| allocator.free(p);
        out.deinit(allocator);
    }
    for (prefixes.items) |base| {
        try pushCandidateText(allocator, &out, base);
        for (KEY_RENAMES) |rn| {
            if (std.mem.indexOf(u8, base, rn.mod) != null) {
                const replaced = try replaceAll(allocator, base, rn.mod, rn.ckpt);
                try pushOwnedCandidate(allocator, &out, replaced);
            }
            if (std.mem.indexOf(u8, base, rn.ckpt) != null) {
                const replaced = try replaceAll(allocator, base, rn.ckpt, rn.mod);
                try pushOwnedCandidate(allocator, &out, replaced);
            }
        }
    }
    return try out.toOwnedSlice(allocator);
}

pub const FusedTensorInfo = struct {
    key: []const u8,
    shape: []const usize,
};

pub const FusedSlicePlan = struct {
    entry_index: usize,
    expert: usize,
    row_start: usize,
    row_len: usize,
    cols: usize,
};

fn locateFusedGeneric(
    comptime Entry: type,
    allocator: std.mem.Allocator,
    logical_name: []const u8,
    entries: []const Entry,
) !?FusedSlicePlan {
    const p = expertParts(logical_name) orelse return null;
    const kind: FusedKind = if (std.mem.eql(u8, p.proj, "gate_proj") or
        std.mem.eql(u8, p.proj, "up_proj") or
        std.mem.eql(u8, p.proj, "w1") or
        std.mem.eql(u8, p.proj, "w3"))
        .gate_up_proj
    else if (std.mem.eql(u8, p.proj, "down_proj") or
        std.mem.eql(u8, p.proj, "w2"))
        .down_proj
    else
        return null;
    const kind_name = fusedKindName(kind);
    const base1 = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ p.prefix, kind_name });
    defer allocator.free(base1);
    const base2 = try std.fmt.allocPrint(allocator, "{s}.{s}.weight", .{ p.prefix, kind_name });
    defer allocator.free(base2);
    const bases = [_][]const u8{ base1, base2 };
    for (bases) |base| {
        const cands = try candidateCheckpointKeys(allocator, base);
        defer freeCandidateKeys(allocator, cands);
        for (cands) |cand| {
            for (entries, 0..) |entry, ei| {
                if (!std.mem.eql(u8, entry.key, cand)) continue;
                const shape = entry.shape;
                if (shape.len != 3 or p.expert >= shape[0]) continue;
                const rows = shape[1];
                const cols = shape[2];
                if (kind == .gate_up_proj) {
                    const inter = rows / 2;
                    const is_gate = std.mem.eql(u8, p.proj, "gate_proj") or
                        std.mem.eql(u8, p.proj, "w1");
                    return .{
                        .entry_index = ei,
                        .expert = p.expert,
                        .row_start = if (is_gate) 0 else inter,
                        .row_len = if (is_gate) inter else rows - inter,
                        .cols = cols,
                    };
                }
                return .{
                    .entry_index = ei,
                    .expert = p.expert,
                    .row_start = 0,
                    .row_len = rows,
                    .cols = cols,
                };
            }
        }
    }
    return null;
}

pub fn locateFusedExpertSlice(
    allocator: std.mem.Allocator,
    logical_name: []const u8,
    infos: []const FusedTensorInfo,
) !?FusedSlicePlan {
    return locateFusedGeneric(FusedTensorInfo, allocator, logical_name, infos);
}

pub fn FusedExpertStore(comptime T: type) type {
    return struct {
        pub const Entry = struct {
            key: []const u8,
            shape: []const usize,
            data: []const T,
        };
        entries: []const Entry,

        /// Slice one logical 2-D expert projection from a fused 3-D tensor.
        /// Returns null when the fused tensor or expert index is missing.
        pub fn readSlice(
            self: @This(),
            allocator: std.mem.Allocator,
            logical_name: []const u8,
        ) !?[]const T {
            const plan = (try locateFusedGeneric(Entry, allocator, logical_name, self.entries)) orelse return null;
            const entry = self.entries[plan.entry_index];
            const experts = entry.shape[0];
            const rows = entry.shape[1];
            const cols = entry.shape[2];
            const er = std.math.mul(usize, experts, rows) catch return error.InvalidFusedTensorSize;
            const total = std.math.mul(usize, er, cols) catch return error.InvalidFusedTensorSize;
            if (entry.data.len < total) return error.InvalidFusedTensorSize;
            const offset = plan.expert * rows * cols + plan.row_start * cols;
            const len = plan.row_len * cols;
            return entry.data[offset .. offset + len];
        }
    };
}

// ---------------------------------------------------------------- allocation / statistics

pub const TableTokens = struct {
    name: []const u8,
    n_tokens: usize,
};

pub const NamedWeight = struct {
    name: []const u8,
    weight: f64,
};

const WeightGroup = struct {
    key: []u8,
    members: std.ArrayList(usize),
};

/// Allocation multiplier per tensor: 1 for dense tensors (not returned), and
/// `share_e / E` for the experts of one layer and projection, with
/// `share_e = max(n_e / mean(n), share_floor) ** power` (for `power != 1`
/// the powered shares are normalised by their sum, matching `moe.py`).
pub fn expertWeights(
    allocator: std.mem.Allocator,
    tables: []const TableTokens,
    share_floor: f64,
    power: f64,
) ![]NamedWeight {
    var groups = std.ArrayList(WeightGroup).empty;
    defer {
        for (groups.items) |*g| {
            allocator.free(g.key);
            g.members.deinit(allocator);
        }
        groups.deinit(allocator);
    }
    for (tables, 0..) |t, idx| {
        if (expertParts(t.name) == null) continue;
        const key = try groupKey(allocator, t.name);
        var found: ?usize = null;
        for (groups.items, 0..) |g, gi| {
            if (std.mem.eql(u8, g.key, key)) {
                found = gi;
                break;
            }
        }
        if (found) |gi| {
            allocator.free(key);
            try groups.items[gi].members.append(allocator, idx);
        } else {
            var members = std.ArrayList(usize).empty;
            members.append(allocator, idx) catch |err| {
                allocator.free(key);
                return err;
            };
            groups.append(allocator, .{ .key = key, .members = members }) catch |err| {
                allocator.free(key);
                members.deinit(allocator);
                return err;
            };
        }
    }
    var out = std.ArrayList(NamedWeight).empty;
    errdefer out.deinit(allocator);
    for (groups.items) |g| {
        const count = g.members.items.len;
        var sum_n: f64 = 0.0;
        for (g.members.items) |mi| sum_n += @floatFromInt(tables[mi].n_tokens);
        const mean = sum_n / @as(f64, @floatFromInt(count));
        const shares = try allocator.alloc(f64, count);
        defer allocator.free(shares);
        var total: f64 = @floatFromInt(count);
        for (g.members.items, 0..) |mi, j| {
            const raw: f64 = if (mean > 0.0)
                @as(f64, @floatFromInt(tables[mi].n_tokens)) / mean
            else
                1.0;
            shares[j] = @max(raw, share_floor);
        }
        if (power != 1.0) {
            total = 0.0;
            for (shares) |*s| {
                s.* = std.math.pow(f64, s.*, power);
                total += s.*;
            }
        }
        for (g.members.items, 0..) |mi, j| {
            try out.append(allocator, .{
                .name = tables[mi].name,
                .weight = shares[j] / total,
            });
        }
    }
    return try out.toOwnedSlice(allocator);
}

pub const ProbeUnit = struct {
    name: []const u8,
    weight: f64,
};

const ProbeGroup = struct {
    key: []u8,
    items: std.ArrayList(ProbeUnit),
};

fn lookupWeight(weights: []const NamedWeight, name: []const u8) f64 {
    for (weights) |w| {
        if (std.mem.eql(u8, w.name, name)) return w.weight;
    }
    return 1.0;
}

/// Units of the sensitivity probe: dense tensors alone (weight 1) and all
/// experts of a layer/projection together with their allocation weights.
pub fn probeUnits(
    allocator: std.mem.Allocator,
    tables: []const TableTokens,
    weights: []const NamedWeight,
) ![][]ProbeUnit {
    var groups = std.ArrayList(ProbeGroup).empty;
    defer {
        for (groups.items) |*g| {
            allocator.free(g.key);
            g.items.deinit(allocator);
        }
        groups.deinit(allocator);
    }
    for (tables) |t| {
        const key = try groupKey(allocator, t.name);
        var found: ?usize = null;
        for (groups.items, 0..) |g, gi| {
            if (std.mem.eql(u8, g.key, key)) {
                found = gi;
                break;
            }
        }
        if (found) |gi| {
            allocator.free(key);
            try groups.items[gi].items.append(allocator, .{
                .name = t.name,
                .weight = lookupWeight(weights, t.name),
            });
        } else {
            var items = std.ArrayList(ProbeUnit).empty;
            items.append(allocator, .{
                .name = t.name,
                .weight = lookupWeight(weights, t.name),
            }) catch |err| {
                allocator.free(key);
                return err;
            };
            groups.append(allocator, .{ .key = key, .items = items }) catch |err| {
                allocator.free(key);
                items.deinit(allocator);
                return err;
            };
        }
    }
    const out = try allocator.alloc([]ProbeUnit, groups.items.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |unit| allocator.free(unit);
        allocator.free(out);
    }
    for (groups.items, 0..) |*g, gi| {
        out[gi] = try g.items.toOwnedSlice(allocator);
        filled += 1;
    }
    return out;
}

pub fn freeProbeUnits(allocator: std.mem.Allocator, units: [][]ProbeUnit) void {
    for (units) |u| allocator.free(u);
    allocator.free(units);
}

/// Fill `own_sum` with `own + (need - own_n) * avg / max(avg_n, 1)` and return `need`.
pub fn blend(
    comptime T: type,
    own_sum: []T,
    avg_sum: []const T,
    own_n: usize,
    avg_n: usize,
    need: usize,
) !usize {
    if (own_sum.len != avg_sum.len) return error.InvalidShape;
    const denom: f64 = @floatFromInt(@max(avg_n, 1));
    const fill = (@as(f64, @floatFromInt(need)) - @as(f64, @floatFromInt(own_n))) / denom;
    const fill_t: T = @floatCast(fill);
    for (own_sum, avg_sum) |*own, avg| {
        own.* = own.* + fill_t * avg;
    }
    return need;
}

pub const NameCount = struct {
    name: []const u8,
    n: usize,
};

pub const CoverageGroup = struct {
    key: []u8,
    experts: usize,
    min: usize,
    median: f64,
    max: usize,
    fallback: []usize,
};

const NaturalToken = struct {
    is_num: bool,
    text: []const u8,
};

const NaturalStream = struct {
    s: []const u8,
    pos: usize = 0,
    digit_next: bool = false,
    done: bool = false,

    fn next(self: *NaturalStream) ?NaturalToken {
        if (self.done) return null;
        if (self.digit_next) {
            const start = self.pos;
            while (self.pos < self.s.len and std.ascii.isDigit(self.s[self.pos])) : (self.pos += 1) {}
            self.digit_next = false;
            return .{ .is_num = true, .text = self.s[start..self.pos] };
        }
        if (self.pos >= self.s.len) {
            self.done = true;
            return .{ .is_num = false, .text = self.s[self.pos..] };
        }
        const start = self.pos;
        while (self.pos < self.s.len and !std.ascii.isDigit(self.s[self.pos])) : (self.pos += 1) {}
        if (self.pos == self.s.len) {
            self.done = true;
        } else {
            self.digit_next = true;
        }
        return .{ .is_num = false, .text = self.s[start..self.pos] };
    }
};

fn compareDigitRuns(a: []const u8, b: []const u8) std.math.Order {
    var ai: usize = 0;
    while (ai < a.len and a[ai] == '0') : (ai += 1) {}
    var bi: usize = 0;
    while (bi < b.len and b[bi] == '0') : (bi += 1) {}
    const ad = a[ai..];
    const bd = b[bi..];
    if (ad.len != bd.len) return if (ad.len < bd.len) .lt else .gt;
    return std.mem.order(u8, ad, bd);
}

fn naturalCompare(a: []const u8, b: []const u8) std.math.Order {
    var sa = NaturalStream{ .s = a };
    var sb = NaturalStream{ .s = b };
    while (true) {
        const ta = sa.next();
        const tb = sb.next();
        if (ta == null and tb == null) return .eq;
        if (ta == null) return .lt;
        if (tb == null) return .gt;
        const va = ta.?;
        const vb = tb.?;
        if (va.is_num != vb.is_num) return if (va.is_num) .gt else .lt;
        const ord = if (va.is_num)
            compareDigitRuns(va.text, vb.text)
        else
            std.mem.order(u8, va.text, vb.text);
        if (ord != .eq) return ord;
    }
}

const CoverageBuild = struct {
    key: []u8,
    rows: std.ArrayList(CoverageRow),
};

const CoverageRow = struct {
    expert: usize,
    n: usize,
    fallback: bool,
};

fn isInFallback(fallback: []const []const u8, name: []const u8) bool {
    for (fallback) |f| {
        if (std.mem.eql(u8, f, name)) return true;
    }
    return false;
}

fn medianSorted(sorted: []const usize) f64 {
    if (sorted.len == 0) return 0.0;
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) return @floatFromInt(sorted[mid]);
    return 0.5 * (@as(f64, @floatFromInt(sorted[mid - 1])) + @as(f64, @floatFromInt(sorted[mid])));
}

pub fn freeCoverage(allocator: std.mem.Allocator, groups: []CoverageGroup) void {
    for (groups) |g| {
        allocator.free(g.key);
        allocator.free(g.fallback);
    }
    allocator.free(groups);
}

fn coverageGroupLess(_: void, a: CoverageGroup, b: CoverageGroup) bool {
    return naturalCompare(a.key, b.key) == .lt;
}

pub fn coverage(
    allocator: std.mem.Allocator,
    counts: []const NameCount,
    fallback: []const []const u8,
) ![]CoverageGroup {
    var builds = std.ArrayList(CoverageBuild).empty;
    defer {
        for (builds.items) |*g| {
            allocator.free(g.key);
            g.rows.deinit(allocator);
        }
        builds.deinit(allocator);
    }
    for (counts) |c| {
        const p = expertParts(c.name) orelse continue;
        const key = try groupKey(allocator, c.name);
        var found: ?usize = null;
        for (builds.items, 0..) |g, gi| {
            if (std.mem.eql(u8, g.key, key)) {
                found = gi;
                break;
            }
        }
        const row = CoverageRow{
            .expert = p.expert,
            .n = c.n,
            .fallback = isInFallback(fallback, c.name),
        };
        if (found) |gi| {
            allocator.free(key);
            try builds.items[gi].rows.append(allocator, row);
        } else {
            var rows = std.ArrayList(CoverageRow).empty;
            rows.append(allocator, row) catch |err| {
                allocator.free(key);
                return err;
            };
            builds.append(allocator, .{ .key = key, .rows = rows }) catch |err| {
                allocator.free(key);
                rows.deinit(allocator);
                return err;
            };
        }
    }
    const out = try allocator.alloc(CoverageGroup, builds.items.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |g| {
            allocator.free(g.key);
            allocator.free(g.fallback);
        }
        allocator.free(out);
    }
    for (builds.items, 0..) |g, gi| {
        const ns = try allocator.alloc(usize, g.rows.items.len);
        defer allocator.free(ns);
        var fb: usize = 0;
        for (g.rows.items, 0..) |row, j| {
            ns[j] = row.n;
            if (row.fallback) fb += 1;
        }
        const fb_list = try allocator.alloc(usize, fb);
        errdefer allocator.free(fb_list);
        var fbi: usize = 0;
        for (g.rows.items) |row| {
            if (row.fallback) {
                fb_list[fbi] = row.expert;
                fbi += 1;
            }
        }
        std.mem.sort(usize, fb_list, {}, std.sort.asc(usize));
        var min_n: usize = ns[0];
        var max_n: usize = ns[0];
        for (ns) |n| {
            min_n = @min(min_n, n);
            max_n = @max(max_n, n);
        }
        std.mem.sort(usize, ns, {}, std.sort.asc(usize));
        const key_dup = try allocator.dupe(u8, g.key);
        errdefer allocator.free(key_dup);
        out[gi] = .{
            .key = key_dup,
            .experts = g.rows.items.len,
            .min = min_n,
            .median = medianSorted(ns),
            .max = max_n,
            .fallback = fb_list,
        };
        filled += 1;
    }
    std.mem.sort(CoverageGroup, out, {}, coverageGroupLess);
    return out;
}

pub const HessianStat = struct {
    name: []const u8,
    k: usize,
    n: usize,
    s: []const f32, // row-major `k*k` second-moment sum
};

pub const SigmaEntry = struct {
    name: []const u8,
    k: usize,
    values: []f32, // row-major mean second moment `k*k`
};

pub const ExpertFallbackStats = struct {
    total_experts: usize,
    zero_token_experts: usize,
    fallback_experts: usize,
    min_tokens_threshold: usize,
    min_tokens_seen: usize,
    median_tokens_seen: f64,
    max_tokens_seen: usize,
    by_group: []CoverageGroup,
};

pub const ExpertFallbackResult = struct {
    sigmas: []SigmaEntry,
    stats: ExpertFallbackStats,

    pub fn deinit(self: *ExpertFallbackResult, allocator: std.mem.Allocator) void {
        for (self.sigmas) |entry| allocator.free(entry.values);
        allocator.free(self.sigmas);
        freeCoverage(allocator, self.stats.by_group);
    }
};

const HessianGroup = struct {
    key: []u8,
    members: std.ArrayList(usize),
};

fn appendUniqueFallback(
    allocator: std.mem.Allocator,
    list: *std.ArrayList([]const u8),
    name: []const u8,
) !void {
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, name)) return;
    }
    try list.append(allocator, name);
}

fn freeHessianGroups(allocator: std.mem.Allocator, groups: *std.ArrayList(HessianGroup)) void {
    for (groups.items) |*g| {
        allocator.free(g.key);
        g.members.deinit(allocator);
    }
    groups.deinit(allocator);
}

/// Mean second moments with layer-average shrinkage for under-sampled experts.
/// Returns `sigmas` in the same group-major order as `moe.apply_expert_hessian_fallback`
/// plus the coverage/fallback statistics.
pub fn applyExpertHessianFallback(
    allocator: std.mem.Allocator,
    hessians: []const HessianStat,
    min_tokens: usize,
) !ExpertFallbackResult {
    for (hessians) |h| {
        const kk = std.math.mul(usize, h.k, h.k) catch return error.InvalidHessianShape;
        if (h.s.len != kk) return error.InvalidHessianShape;
    }

    var groups = std.ArrayList(HessianGroup).empty;
    defer freeHessianGroups(allocator, &groups);
    for (hessians, 0..) |h, idx| {
        if (expertParts(h.name) == null) continue;
        const key = try groupKey(allocator, h.name);
        var found: ?usize = null;
        for (groups.items, 0..) |g, gi| {
            if (std.mem.eql(u8, g.key, key)) {
                found = gi;
                break;
            }
        }
        if (found) |gi| {
            allocator.free(key);
            try groups.items[gi].members.append(allocator, idx);
        } else {
            var members = std.ArrayList(usize).empty;
            members.append(allocator, idx) catch |err| {
                allocator.free(key);
                return err;
            };
            groups.append(allocator, .{ .key = key, .members = members }) catch |err| {
                allocator.free(key);
                members.deinit(allocator);
                return err;
            };
        }
    }

    var sigmas = std.ArrayList(SigmaEntry).empty;
    errdefer {
        for (sigmas.items) |e| allocator.free(e.values);
        sigmas.deinit(allocator);
    }
    var counts = std.ArrayList(NameCount).empty;
    defer counts.deinit(allocator);
    var fallback_names = std.ArrayList([]const u8).empty;
    defer fallback_names.deinit(allocator);
    const done = try allocator.alloc(bool, hessians.len);
    defer allocator.free(done);
    @memset(done, false);

    var zero_experts: usize = 0;
    var total_experts: usize = 0;

    for (groups.items) |group| {
        const first_idx = group.members.items[0];
        const k = hessians[first_idx].k;
        const kk = k * k;
        const avg_sum = try allocator.alloc(f32, kk);
        defer allocator.free(avg_sum);
        @memset(avg_sum, 0.0);
        var avg_n: usize = 0;
        for (group.members.items) |mi| {
            const h = hessians[mi];
            if (h.k != k) return error.InvalidHessianShape;
            if (h.s.len != kk) return error.InvalidHessianShape;
            for (0..kk) |e| avg_sum[e] += h.s[e];
            avg_n += h.n;
        }
        for (group.members.items) |mi| {
            const h = hessians[mi];
            total_experts += 1;
            const n = h.n;
            try counts.append(allocator, .{ .name = h.name, .n = n });
            if (n == 0) zero_experts += 1;
            const sigma = try allocator.alloc(f32, kk);
            errdefer allocator.free(sigma);
            if (n < min_tokens and avg_n > 0) {
                try appendUniqueFallback(allocator, &fallback_names, h.name);
                if (n == 0) {
                    const avg_nf: f32 = @floatFromInt(avg_n);
                    for (0..kk) |e| sigma[e] = avg_sum[e] / avg_nf;
                } else {
                    const denom: f64 = @floatFromInt(@max(avg_n, 1));
                    const fill = (@as(f64, @floatFromInt(min_tokens)) - @as(f64, @floatFromInt(n))) / denom;
                    const fill_f: f32 = @floatCast(fill);
                    const need_f: f32 = @floatFromInt(min_tokens);
                    for (0..kk) |e| {
                        const blended = h.s[e] + fill_f * avg_sum[e];
                        sigma[e] = blended / need_f;
                    }
                }
            } else if (n == 0) {
                try appendUniqueFallback(allocator, &fallback_names, h.name);
                @memset(sigma, 0.0);
                for (0..k) |di| sigma[di * k + di] = 1.0;
            } else {
                const nf: f32 = @floatFromInt(n);
                for (0..kk) |e| sigma[e] = h.s[e] / nf;
            }
            try sigmas.append(allocator, .{ .name = h.name, .k = k, .values = sigma });
            done[mi] = true;
        }
    }

    for (hessians, 0..) |h, idx| {
        if (done[idx]) continue;
        const k = h.k;
        const kk = k * k;
        const sigma = try allocator.alloc(f32, kk);
        errdefer allocator.free(sigma);
        if (h.n == 0) {
            @memset(sigma, 0.0);
            for (0..k) |di| sigma[di * k + di] = 1.0;
        } else {
            const nf: f32 = @floatFromInt(h.n);
            for (0..kk) |e| sigma[e] = h.s[e] / nf;
        }
        try sigmas.append(allocator, .{ .name = h.name, .k = k, .values = sigma });
    }

    const ns = try allocator.alloc(usize, counts.items.len);
    defer allocator.free(ns);
    var min_seen: usize = 0;
    var max_seen: usize = 0;
    var median_seen: f64 = 0.0;
    if (counts.items.len > 0) {
        for (counts.items, 0..) |c, i| ns[i] = c.n;
        min_seen = ns[0];
        max_seen = ns[0];
        for (ns) |n| {
            min_seen = @min(min_seen, n);
            max_seen = @max(max_seen, n);
        }
        std.mem.sort(usize, ns, {}, std.sort.asc(usize));
        median_seen = medianSorted(ns);
    }
    const by_group = try coverage(allocator, counts.items, fallback_names.items);
    errdefer freeCoverage(allocator, by_group);

    const sigma_slice = try sigmas.toOwnedSlice(allocator);
    return .{
        .sigmas = sigma_slice,
        .stats = .{
            .total_experts = total_experts,
            .zero_token_experts = zero_experts,
            .fallback_experts = fallback_names.items.len,
            .min_tokens_threshold = min_tokens,
            .min_tokens_seen = min_seen,
            .median_tokens_seen = median_seen,
            .max_tokens_seen = max_seen,
            .by_group = by_group,
        },
    };
}

// ---------------------------------------------------------------- v6 transform metadata

pub fn isSupportedRotIn(v: usize) bool {
    for (SUPPORTED_ROT_IN) |x| {
        if (x == v) return true;
    }
    return false;
}

pub fn isSupportedRotOut(v: usize) bool {
    for (SUPPORTED_ROT_OUT) |x| {
        if (x == v) return true;
    }
    return false;
}

pub const TransformMeta = struct {
    rot_in: usize = TILE,
    rot_out: usize = 1,
    col_seed: u64 = SEED_COL,
    row_seed: u64 = SEED_ROW,
    col_off: u64 = 0,
    row_off: u64 = 0,

    /// Shared rotation-parameter validation (`_validate_rot_params`).
    pub fn validateRotParams(self: TransformMeta, rows: usize, cols: usize) !void {
        if (!isSupportedRotIn(self.rot_in)) return error.UnsupportedRotIn;
        if (!isSupportedRotOut(self.rot_out)) return error.UnsupportedRotOut;
        if (cols == 0 or cols % self.rot_in != 0) return error.InvalidRotationShape;
        if (self.rot_out > 1 and (rows == 0 or rows % self.rot_out != 0)) {
            return error.InvalidRotationShape;
        }
    }

    /// `_validate_rot_params_v6` (16-row tile alignment + block rotation).
    pub fn validateV6(self: TransformMeta, rows: usize, cols: usize) !void {
        if (!isSupportedRotIn(self.rot_in)) return error.UnsupportedRotIn;
        if (!isSupportedRotOut(self.rot_out)) return error.UnsupportedRotOut;
        if (rows == 0 or rows % TILE_H_V6 != 0) return error.InvalidRotationShape;
        if (cols == 0 or cols % self.rot_in != 0) return error.InvalidRotationShape;
        if (self.rot_out > 1 and rows % self.rot_out != 0) return error.InvalidRotationShape;
    }

    /// `_slice_v6_row_range` shifts the row sign offset only when rows rotate.
    pub fn sliceRowOffset(self: TransformMeta, r0: usize) u64 {
        return self.row_off + (if (self.rot_out > 1) @as(u64, @intCast(r0)) else 0);
    }
};

pub fn validateRowSliceV6(r0: usize, r1: usize, rot_out: usize) !void {
    if (r0 % TILE_H_V6 != 0 or r1 % TILE_H_V6 != 0) return error.InvalidRowSlice;
    if (r1 < r0) return error.InvalidRowSlice;
    if (rot_out > 1 and (r0 % rot_out != 0 or (r1 - r0) % rot_out != 0)) {
        return error.InvalidRowSlice;
    }
}

/// Validate `[R, K / blk_k]` float16 positive block scales and return inferred `blk_k`.
pub fn validateBlkScaleV6(
    values: []const f16,
    rows: usize,
    cols: usize,
    rot_in: usize,
    blk_k: usize,
) !usize {
    if (rows == 0 or values.len == 0 or values.len % rows != 0) {
        return error.InvalidBlkScaleShape;
    }
    const n_blocks = values.len / rows;
    if (n_blocks == 0 or cols % n_blocks != 0) return error.InvalidBlkScaleShape;
    const inferred_bk = cols / n_blocks;
    if (blk_k > 0 and blk_k != inferred_bk) return error.InvalidBlkK;
    if (inferred_bk == 0 or inferred_bk % rot_in != 0) return error.InvalidBlkK;
    for (values) |v| {
        const fv: f64 = @floatCast(v);
        if (!std.math.isFinite(fv) or fv <= 0.0) return error.InvalidBlkScaleValue;
    }
    return inferred_bk;
}

pub const InverseMetaV6 = struct {
    transform: TransformMeta = .{},
    outer_svh: bool = true,
    blk_k: usize = 0,

    pub fn validate(
        self: InverseMetaV6,
        rows: usize,
        cols: usize,
        blk_scale: ?[]const f16,
    ) !usize {
        try self.transform.validateV6(rows, cols);
        if (blk_scale) |values| {
            return try validateBlkScaleV6(values, rows, cols, self.transform.rot_in, self.blk_k);
        }
        if (self.blk_k != 0) return error.InvalidBlkK;
        return 0;
    }
};

/// Reconstruct `W[rows, cols]` from decoded int8 weights + v6 metadata,
/// block scales and row scales. The inverse-transform ordering matches
/// `outer_svh` and `rot_out`, and the transform math runs in the f32 stored
/// basis before casting to `OutT`.
pub fn dequantizeV6(
    comptime OutT: type,
    allocator: std.mem.Allocator,
    q_i8: []const i8,
    row_scale: []const f32,
    rows: usize,
    cols: usize,
    meta: InverseMetaV6,
    blk_scale: ?[]const f16,
) ![]OutT {
    const total = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (q_i8.len != total) return error.InvalidShape;
    if (row_scale.len != rows) return error.InvalidRowScaleShape;
    _ = try meta.validate(rows, cols, blk_scale);
    const w = try allocator.alloc(f32, total);
    errdefer allocator.free(w);
    for (q_i8, 0..) |q, i| w[i] = @floatFromInt(q);

    if (blk_scale) |bs| {
        const n_blocks = bs.len / rows;
        const bk = cols / n_blocks;
        for (0..rows) |r| {
            for (0..cols) |c| {
                const b = c / bk;
                const scale: f32 = @floatCast(bs[r * n_blocks + b]);
                w[r * cols + c] *= scale;
            }
        }
    }
    const tm = meta.transform;
    if (meta.outer_svh) {
        if (tm.rot_out > 1) {
            unrotRows1dWork(f32, w, rows, cols, tm.row_seed, tm.row_off, tm.rot_out);
        }
        for (0..rows) |r| {
            const rs = row_scale[r];
            for (w[r * cols ..][0..cols]) |*v| v.* *= rs;
        }
    } else {
        for (0..rows) |r| {
            const rs = row_scale[r];
            for (w[r * cols ..][0..cols]) |*v| v.* *= rs;
        }
        if (tm.rot_out > 1) {
            unrotRows1dWork(f32, w, rows, cols, tm.row_seed, tm.row_off, tm.rot_out);
        }
    }
    unrot1dWork(f32, w, rows, cols, tm.col_seed, tm.col_off, tm.rot_in);

    if (OutT == f32) return w;
    const out = try allocator.alloc(OutT, total);
    errdefer allocator.free(out);
    for (w, 0..) |v, i| out[i] = @floatCast(v);
    allocator.free(w);
    return out;
}

// ---------------------------------------------------------------- tests

fn fillDeterministic(comptime T: type, buf: []T, seed: u64) void {
    for (buf, 0..) |*v, i| {
        const x: u64 = (i *% 37 +% seed *% 13 +% 7) % 41;
        const y: f64 = @as(f64, @floatFromInt(x)) * 0.05 - 1.0;
        v.* = @floatCast(y);
    }
}

const TestContainsCtx = struct { needle: []const u8 };

fn testContainsPredicate(ctx: ?*const anyopaque, name: []const u8) bool {
    const c: *const TestContainsCtx = @ptrCast(@alignCast(ctx.?));
    return std.mem.indexOf(u8, name, c.needle) != null;
}

fn testWeightOf(weights: []const NamedWeight, name: []const u8) f64 {
    for (weights) |w| {
        if (std.mem.eql(u8, w.name, name)) return w.weight;
    }
    return std.math.nan(f64);
}

test "TFQ signs, hadamard, and orthonormal FWHT" {
    const allocator = std.testing.allocator;
    const col_expected = [_]i8{ -1, -1, 1, -1, 1, 1, -1, 1 };
    const row_expected = [_]i8{ -1, 1, 1, -1, 1, -1, -1, 1 };
    for (col_expected, 0..) |expected, i| {
        try std.testing.expectEqual(expected, sgn(SEED_COL, i));
    }
    for (row_expected, 0..) |expected, i| {
        try std.testing.expectEqual(expected, sgn(SEED_ROW, i));
    }
    const col128 = [_]i8{ 1, -1, 1, -1 };
    for (col128, 0..) |expected, i| {
        try std.testing.expectEqual(expected, sgn(SEED_COL, 128 + i));
    }

    const r = try rademacher(allocator, 4, SEED_COL, 128);
    defer allocator.free(r);
    const r_expected = [_]f64{ 1, -1, 1, -1 };
    for (r, r_expected) |got, expected| {
        try std.testing.expectEqual(expected, got);
    }

    const h = try hadamard(f64, allocator, 4);
    defer allocator.free(h);
    const h_expected = [_]f64{
        0.5,  0.5,  0.5,  0.5,
        0.5,  -0.5, 0.5,  -0.5,
        0.5,  0.5,  -0.5, -0.5,
        0.5,  -0.5, -0.5, 0.5,
    };
    for (h, h_expected) |got, expected| {
        try std.testing.expectApproxEqAbs(expected, got, 1e-12);
    }
    for (0..4) |i| {
        for (0..4) |j| {
            var dot: f64 = 0;
            for (0..4) |k| dot += h[i * 4 + k] * h[k * 4 + j];
            const expected_dot: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected_dot, dot, 1e-12);
        }
    }
    try std.testing.expectError(error.InvalidTile, hadamard(f64, allocator, 6));

    var v = [_]f64{ 1, 2, 3, 4 };
    try fwhtAxis(f64, &v, 4, 1);
    const fwht_expected = [_]f64{ 10, -2, -4, 0 };
    for (v, fwht_expected) |got, expected| {
        try std.testing.expectApproxEqAbs(expected, got, 1e-12);
    }
    var w = [_]f64{ 1, 2, 3, 4 };
    try fwhtOrthoAxis(f64, &w, 4, 1);
    try fwhtOrthoAxis(f64, &w, 4, 1);
    for (w, [_]f64{ 1, 2, 3, 4 }) |got, expected| {
        try std.testing.expectApproxEqAbs(expected, got, 1e-12);
    }
    try std.testing.expectError(error.NotPowerOfTwo, fwhtAxis(f64, &v, 3, 1));
    try std.testing.expectError(error.InvalidShape, fwhtAxis(f64, &v, 4, 3));
}

test "1D rotation forward/inverse round-trip and dtype semantics" {
    const allocator = std.testing.allocator;
    const inv_sqrt2 = 1.0 / @sqrt(@as(f64, 2.0));

    // tile=2 exact check for the sign/offset ordering.
    const small = [_]f64{ 1, 2 };
    const small_rot = try rot1d(f64, allocator, &small, 1, 2, SEED_COL, 0, 2);
    defer allocator.free(small_rot);
    try std.testing.expectApproxEqAbs(-3.0 * inv_sqrt2, small_rot[0], 1e-12);
    try std.testing.expectApproxEqAbs(1.0 * inv_sqrt2, small_rot[1], 1e-12);
    const small_back = try unrot1d(f64, allocator, small_rot, 1, 2, SEED_COL, 0, 2);
    defer allocator.free(small_back);
    for (small, small_back) |expected, got| {
        try std.testing.expectApproxEqAbs(expected, got, 1e-12);
    }

    // f32 works in f32, with a non-zero global column offset.
    const r32 = 3;
    const c32 = 256;
    const data32 = try allocator.alloc(f32, r32 * c32);
    defer allocator.free(data32);
    fillDeterministic(f32, data32, 1);
    const rot32 = try rot1d(f32, allocator, data32, r32, c32, SEED_COL, 128, 128);
    defer allocator.free(rot32);
    const back32 = try unrot1d(f32, allocator, rot32, r32, c32, SEED_COL, 128, 128);
    defer allocator.free(back32);
    for (data32, back32) |expected, got| {
        try std.testing.expectApproxEqAbs(expected, got, 2e-4);
    }

    // f64 keeps f64 precision.
    const r64 = 2;
    const c64 = 384;
    const data64 = try allocator.alloc(f64, r64 * c64);
    defer allocator.free(data64);
    fillDeterministic(f64, data64, 2);
    const rot64 = try rot1d(f64, allocator, data64, r64, c64, SEED_COL, 37, 128);
    defer allocator.free(rot64);
    const back64 = try unrot1d(f64, allocator, rot64, r64, c64, SEED_COL, 37, 128);
    defer allocator.free(back64);
    for (data64, back64) |expected, got| {
        try std.testing.expectApproxEqAbs(expected, got, 1e-12);
    }

    // f16 computes in f64 then rounds back to f16.
    const r16 = 1;
    const c16 = 256;
    const data16 = try allocator.alloc(f16, r16 * c16);
    defer allocator.free(data16);
    fillDeterministic(f16, data16, 3);
    const rot16 = try rot1d(f16, allocator, data16, r16, c16, SEED_COL, 0, 128);
    defer allocator.free(rot16);
    const back16 = try unrot1d(f16, allocator, rot16, r16, c16, SEED_COL, 0, 128);
    defer allocator.free(back16);
    for (data16, back16) |expected, got| {
        try std.testing.expectApproxEqAbs(@as(f64, @floatCast(expected)), @as(f64, @floatCast(got)), 0.05);
    }

    try std.testing.expectError(error.InvalidTile, rot1d(f32, allocator, data32, r32, c32, SEED_COL, 0, 96));
    try std.testing.expectError(error.InvalidShape, rot1d(f32, allocator, data32[0 .. data32.len - 1], r32, c32, SEED_COL, 0, 128));
}

test "row rotation, activation rotation, and output unrotation" {
    const allocator = std.testing.allocator;
    const inv_sqrt2 = 1.0 / @sqrt(@as(f64, 2.0));

    const col_vec = [_]f64{ 1, 2 }; // rows=2, cols=1
    const rr = try rotRows1d(f64, allocator, &col_vec, 2, 1, SEED_ROW, 0, 2);
    defer allocator.free(rr);
    try std.testing.expectApproxEqAbs(1.0 * inv_sqrt2, rr[0], 1e-12);
    try std.testing.expectApproxEqAbs(-3.0 * inv_sqrt2, rr[1], 1e-12);
    const rr_back = try unrotRows1d(f64, allocator, rr, 2, 1, SEED_ROW, 0, 2);
    defer allocator.free(rr_back);
    for (col_vec, rr_back) |expected, got| {
        try std.testing.expectApproxEqAbs(expected, got, 1e-12);
    }

    const y = [_]f64{ 1, 2 };
    const out = try unrotOutput(f64, allocator, &y, 1, 2, SEED_ROW, 0, 2);
    defer allocator.free(out);
    try std.testing.expectApproxEqAbs(-3.0 * inv_sqrt2, out[0], 1e-12);
    try std.testing.expectApproxEqAbs(-1.0 * inv_sqrt2, out[1], 1e-12);

    const act = try rotActivation(f64, allocator, &y, 1, 2, SEED_COL, 0, 2);
    defer allocator.free(act);
    try std.testing.expectApproxEqAbs(-3.0 * inv_sqrt2, act[0], 1e-12);
    try std.testing.expectApproxEqAbs(1.0 * inv_sqrt2, act[1], 1e-12);

    // Larger row round-trip.
    const rows = 256;
    const cols = 3;
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    fillDeterministic(f32, data, 4);
    const row_rot = try rotRows1d(f32, allocator, data, rows, cols, SEED_ROW, 64, 128);
    defer allocator.free(row_rot);
    const row_back = try unrotRows1d(f32, allocator, row_rot, rows, cols, SEED_ROW, 64, 128);
    defer allocator.free(row_back);
    for (data, row_back) |expected, got| {
        try std.testing.expectApproxEqAbs(expected, got, 2e-4);
    }

    // Input rotation keeps `x @ W^T` invariant when W is column-rotated.
    const n = 128;
    const k = 256;
    const w = try allocator.alloc(f32, n * k);
    defer allocator.free(w);
    fillDeterministic(f32, w, 5);
    const x = try allocator.alloc(f32, k);
    defer allocator.free(x);
    fillDeterministic(f32, x, 6);
    const w_rot = try rot1d(f32, allocator, w, n, k, SEED_COL, 0, 128);
    defer allocator.free(w_rot);
    const x_rot = try rotActivation(f32, allocator, x, 1, k, SEED_COL, 0, 128);
    defer allocator.free(x_rot);
    for (0..n) |row_i| {
        var y_ref: f64 = 0;
        var y_got: f64 = 0;
        for (0..k) |j| {
            const xv: f64 = @floatCast(x[j]);
            const wv: f64 = @floatCast(w[row_i * k + j]);
            y_ref += xv * wv;
            const xrv: f64 = @floatCast(x_rot[j]);
            const wrv: f64 = @floatCast(w_rot[row_i * k + j]);
            y_got += xrv * wrv;
        }
        try std.testing.expectApproxEqAbs(y_ref, y_got, 2e-3);
    }

    // Row rotation / output unrotation keep `y = x @ W^T` invariant.
    const k2 = 4;
    const w2 = try allocator.alloc(f32, n * k2);
    defer allocator.free(w2);
    fillDeterministic(f32, w2, 7);
    const x2 = try allocator.alloc(f32, k2);
    defer allocator.free(x2);
    fillDeterministic(f32, x2, 8);
    const w_rows = try rotRows1d(f32, allocator, w2, n, k2, SEED_ROW, 0, 128);
    defer allocator.free(w_rows);
    const y_rot = try allocator.alloc(f32, n);
    defer allocator.free(y_rot);
    for (0..n) |row_i| {
        var acc: f64 = 0;
        for (0..k2) |j| {
            const xv: f64 = @floatCast(x2[j]);
            const wv: f64 = @floatCast(w_rows[row_i * k2 + j]);
            acc += xv * wv;
        }
        y_rot[row_i] = @floatCast(acc);
    }
    const y_unrot = try unrotOutput(f32, allocator, y_rot, 1, n, SEED_ROW, 0, 128);
    defer allocator.free(y_unrot);
    for (0..n) |row_i| {
        var y_ref: f64 = 0;
        for (0..k2) |j| {
            const xv: f64 = @floatCast(x2[j]);
            const wv: f64 = @floatCast(w2[row_i * k2 + j]);
            y_ref += xv * wv;
        }
        try std.testing.expectApproxEqAbs(y_ref, @as(f64, @floatCast(y_unrot[row_i])), 2e-3);
    }
}

test "2D rotation matches sequential transforms and round-trips" {
    const allocator = std.testing.allocator;
    const rows = 128;
    const cols = 256;
    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    fillDeterministic(f32, w, 9);

    const r2 = try rot2d(f32, allocator, w, rows, cols, SEED_ROW, SEED_COL, 0, 0);
    defer allocator.free(r2);
    const tmp_cols = try rot1d(f32, allocator, w, rows, cols, SEED_COL, 0, 128);
    defer allocator.free(tmp_cols);
    const tmp_seq = try rotRows1d(f32, allocator, tmp_cols, rows, cols, SEED_ROW, 0, 128);
    defer allocator.free(tmp_seq);
    for (r2, tmp_seq) |got, expected| {
        try std.testing.expectApproxEqAbs(expected, got, 2e-4);
    }

    const inv_rows = try unrotRows1d(f32, allocator, r2, rows, cols, SEED_ROW, 0, 128);
    defer allocator.free(inv_rows);
    const inv = try unrot1d(f32, allocator, inv_rows, rows, cols, SEED_COL, 0, 128);
    defer allocator.free(inv);
    for (w, inv) |expected, got| {
        try std.testing.expectApproxEqAbs(expected, got, 1e-3);
    }
}

test "block RMS, kurtosis, Gaussian levels, and tile quantization" {
    const allocator = std.testing.allocator;

    const rows = 128;
    const cols = 256;
    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    for (0..rows) |r| {
        for (0..cols) |c| {
            w[r * cols + c] = if (c < 128) 3.0 else -4.0;
        }
    }
    const rms = try blockRms(f32, allocator, w, rows, cols);
    defer allocator.free(rms);
    try std.testing.expectEqual(@as(usize, 2), rms.len);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), rms[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), rms[1], 1e-5);

    const constant = [_]f32{ 2.5, 2.5, 2.5, 2.5 };
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), kurtosis(f32, &constant), 1e-12);
    const two_point = [_]f32{ -1.0, 1.0, -1.0, 1.0 };
    try std.testing.expectApproxEqAbs(@as(f64, -2.0), kurtosis(f32, &two_point), 1e-12);

    try std.testing.expectApproxEqAbs(@as(f64, 0.0), try normalInvCdf(0.5), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.959963984540054), try normalInvCdf(0.975), 1e-8);
    try std.testing.expectApproxEqAbs(@as(f64, 0.975), normalCdf(1.959963984540054), 1e-8);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), normalCdf(0.0), 1e-15);
    try std.testing.expectError(error.InvalidProbability, normalInvCdf(0.0));
    try std.testing.expectError(error.InvalidProbability, normalInvCdf(1.0));

    const lv1 = try gaussLevels(allocator, 1);
    defer allocator.free(lv1);
    try std.testing.expectEqual(@as(usize, 2), lv1.len);
    try std.testing.expectApproxEqAbs(@as(f64, -0.7978845608028654), lv1[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.7978845608028654), lv1[1], 1e-9);

    const lv2 = try gaussLevels(allocator, 2);
    defer allocator.free(lv2);
    const lv2_expected = [_]f64{ -1.5104176084989587, -0.4527800346364256, 0.45278003463642563, 1.5104176084989587 };
    for (lv2, lv2_expected) |got, expected| {
        try std.testing.expectApproxEqAbs(expected, got, 1e-8);
    }
    const lv3 = try gaussLevels(allocator, 3);
    defer allocator.free(lv3);
    try std.testing.expectEqual(@as(usize, 8), lv3.len);
    const lv3_expected = [_]f64{
        -2.1519457045356707,
        -1.3439092785036677,
        -0.756005281204901,
        -0.24509417894386398,
    };
    for (lv3_expected, 0..) |expected, i| {
        try std.testing.expectApproxEqAbs(expected, lv3[i], 1e-8);
        try std.testing.expectApproxEqAbs(-lv3[7 - i], lv3[i], 1e-9);
    }
    try std.testing.expectError(error.InvalidBits, gaussLevels(allocator, 0));

    const cw = try allocator.alloc(f32, 128 * 128);
    defer allocator.free(cw);
    @memset(cw, 0.3);
    var q_plain = try quantizeTileGauss(f32, allocator, cw, 128, 128, 2, false);
    defer q_plain.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), q_plain.scales.len);
    try std.testing.expectApproxEqAbs(@as(f32, 0.3), q_plain.scales[0], 1e-5);
    const plain_val = q_plain.dequantized[0];
    for (q_plain.dequantized) |got| {
        try std.testing.expectApproxEqAbs(plain_val, got, 1e-6);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 1.5104176084989587 * 0.3), @as(f64, @floatCast(plain_val)), 1e-5);

    var q_polish = try quantizeTileGauss(f32, allocator, cw, 128, 128, 2, true);
    defer q_polish.deinit(allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 0.3 / 1.5104176084989587), q_polish.scales[0], 1e-5);
    for (q_polish.dequantized) |got| {
        try std.testing.expectApproxEqAbs(@as(f32, 0.3), got, 1e-5);
    }

    const cw16 = try allocator.alloc(f16, 128 * 128);
    defer allocator.free(cw16);
    @memset(cw16, @as(f16, 0.5));
    var q16 = try quantizeTileGauss(f16, allocator, cw16, 128, 128, 1, true);
    defer q16.deinit(allocator);
    try std.testing.expect(q16.scales[0] > 0.0 and std.math.isFinite(q16.scales[0]));
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), @as(f64, @floatCast(q16.dequantized[0])), 0.01);
}

test "non-divisible dimensions are rejected" {
    const allocator = std.testing.allocator;
    const data = try allocator.alloc(f32, 128 * 130);
    defer allocator.free(data);
    @memset(data, 1.0);

    try std.testing.expectError(error.NotDivisibleByTile, rot1d(f32, allocator, data, 128, 130, SEED_COL, 0, 128));
    try std.testing.expectError(error.NotDivisibleByTile, unrot1d(f32, allocator, data, 128, 130, SEED_COL, 0, 128));
    try std.testing.expectError(error.NotDivisibleByTile, rotActivation(f32, allocator, data, 128, 130, SEED_COL, 0, 128));
    try std.testing.expectError(error.NotDivisibleByTile, unrotOutput(f32, allocator, data, 128, 130, SEED_ROW, 0, 128));
    try std.testing.expectError(error.NotDivisibleByTile, blockRms(f32, allocator, data, 128, 130));
    try std.testing.expectError(error.NotDivisibleByTile, blockRms(f32, allocator, data, 130, 128));
    try std.testing.expectError(error.NotDivisibleByTile, quantizeTileGauss(f32, allocator, data, 128, 130, 2, false));

    const row_data = try allocator.alloc(f32, 129 * 2);
    defer allocator.free(row_data);
    @memset(row_data, 1.0);
    try std.testing.expectError(error.NotDivisibleByTile, rotRows1d(f32, allocator, row_data, 129, 2, SEED_ROW, 0, 128));
    try std.testing.expectError(error.NotDivisibleByTile, rot2d(f32, allocator, data, 128, 130, SEED_ROW, SEED_COL, 0, 0));

    const meta = TransformMeta{};
    try std.testing.expectError(error.InvalidRotationShape, meta.validateRotParams(128, 130));
    try std.testing.expectError(error.InvalidRotationShape, meta.validateV6(128, 130));
    try std.testing.expectError(error.InvalidRotationShape, meta.validateV6(120, 128));
    try std.testing.expectError(error.UnsupportedRotIn, (TransformMeta{ .rot_in = 64 }).validateRotParams(128, 64));
    try std.testing.expectError(error.UnsupportedRotOut, (TransformMeta{ .rot_out = 64 }).validateRotParams(128, 256));
    try std.testing.expectError(error.InvalidRotationShape, (TransformMeta{ .rot_out = 128 }).validateRotParams(64, 256));

    const odd_shape = [_]usize{ 2, 7, 128 };
    try std.testing.expectError(
        error.OddGateUpRows,
        fusedExpertLogicalNames(allocator, "model.layers.0.mlp.experts.gate_up_proj", &odd_shape),
    );
    try std.testing.expect(!try isFusedExpertTensor(
        allocator,
        "model.layers.0.mlp.experts.gate_up_proj",
        &[_]usize{ 2, 8, 100 },
        .f32,
        null,
        null,
    ));
}

test "inverse transform metadata and v6 reconstruction" {
    const allocator = std.testing.allocator;

    const meta = TransformMeta{
        .rot_in = 128,
        .rot_out = 128,
        .row_off = 3,
        .col_off = 5,
    };
    try meta.validateRotParams(128, 256);
    try meta.validateV6(128, 256);
    try std.testing.expectEqual(@as(u64, 3), (TransformMeta{ .rot_out = 1, .row_off = 3 }).sliceRowOffset(128));
    try std.testing.expectEqual(@as(u64, 131), meta.sliceRowOffset(128));

    try validateRowSliceV6(16, 32, 1);
    try std.testing.expectError(error.InvalidRowSlice, validateRowSliceV6(16, 32, 128));
    try validateRowSliceV6(128, 256, 128);
    try std.testing.expectError(error.InvalidRowSlice, validateRowSliceV6(16, 20, 1));

    const rows = 128;
    const cols = 256;
    const total = rows * cols;
    const q = try allocator.alloc(i8, total);
    defer allocator.free(q);
    for (q, 0..) |*v, i| {
        const rem: usize = (i * 37 + 11) % 255;
        v.* = @intCast(@as(isize, @intCast(rem)) - 127);
    }
    const row_scale = try allocator.alloc(f32, rows);
    defer allocator.free(row_scale);
    for (0..rows) |r| {
        row_scale[r] = 1.0 + (@as(f32, @floatFromInt(r)) - 64.0) * 0.001;
    }
    const n_blocks = 2;
    const blk_scale = try allocator.alloc(f16, rows * n_blocks);
    defer allocator.free(blk_scale);
    for (0..rows) |r| {
        for (0..n_blocks) |b| {
            blk_scale[r * n_blocks + b] = if ((r + b) % 2 == 0) 0.5 else 1.5;
        }
    }
    try std.testing.expectEqual(@as(usize, 128), try validateBlkScaleV6(blk_scale, rows, cols, 128, 0));
    try std.testing.expectEqual(@as(usize, 128), try validateBlkScaleV6(blk_scale, rows, cols, 128, 128));
    try std.testing.expectError(error.InvalidBlkK, validateBlkScaleV6(blk_scale, rows, cols, 128, 64));
    try std.testing.expectError(error.InvalidBlkK, validateBlkScaleV6(blk_scale, rows, cols, 256, 0));
    try std.testing.expectError(error.InvalidBlkScaleShape, validateBlkScaleV6(blk_scale[0 .. rows * n_blocks - 1], rows, cols, 128, 0));

    const inv_meta = InverseMetaV6{ .transform = meta, .outer_svh = true, .blk_k = 0 };
    const got = try dequantizeV6(f32, allocator, q, row_scale, rows, cols, inv_meta, blk_scale);
    defer allocator.free(got);

    // Expected outer_svh=true ordering: blk_scale -> unrot_rows -> row_scale -> unrot_1d.
    const base = try allocator.alloc(f32, total);
    defer allocator.free(base);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const b = c / (cols / n_blocks);
            const bs: f32 = @floatCast(blk_scale[r * n_blocks + b]);
            base[r * cols + c] = @as(f32, @floatFromInt(q[r * cols + c])) * bs;
        }
    }
    const exp_rows = try unrotRows1d(f32, allocator, base, rows, cols, meta.row_seed, meta.row_off, meta.rot_out);
    defer allocator.free(exp_rows);
    for (0..rows) |r| {
        for (exp_rows[r * cols ..][0..cols]) |*v| v.* *= row_scale[r];
    }
    const exp = try unrot1d(f32, allocator, exp_rows, rows, cols, meta.col_seed, meta.col_off, meta.rot_in);
    defer allocator.free(exp);
    for (got, exp) |g, e| {
        try std.testing.expectApproxEqAbs(e, g, 1e-5);
    }

    // Expected outer_svh=false ordering: blk_scale -> row_scale -> unrot_rows -> unrot_1d.
    const inv_meta_inner = InverseMetaV6{ .transform = meta, .outer_svh = false, .blk_k = 0 };
    const got_inner = try dequantizeV6(f32, allocator, q, row_scale, rows, cols, inv_meta_inner, blk_scale);
    defer allocator.free(got_inner);
    const base_inner = try allocator.alloc(f32, total);
    defer allocator.free(base_inner);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const b = c / (cols / n_blocks);
            const bs: f32 = @floatCast(blk_scale[r * n_blocks + b]);
            base_inner[r * cols + c] = @as(f32, @floatFromInt(q[r * cols + c])) * bs * row_scale[r];
        }
    }
    const exp_rows_inner = try unrotRows1d(f32, allocator, base_inner, rows, cols, meta.row_seed, meta.row_off, meta.rot_out);
    defer allocator.free(exp_rows_inner);
    const exp_inner = try unrot1d(f32, allocator, exp_rows_inner, rows, cols, meta.col_seed, meta.col_off, meta.rot_in);
    defer allocator.free(exp_inner);
    for (got_inner, exp_inner) |g, e| {
        try std.testing.expectApproxEqAbs(e, g, 1e-5);
    }
    var differs = false;
    for (got, got_inner) |a, b| {
        if (a != b) {
            differs = true;
            break;
        }
    }
    try std.testing.expect(differs);

    const got16 = try dequantizeV6(f16, allocator, q, row_scale, rows, cols, inv_meta, blk_scale);
    defer allocator.free(got16);
    try std.testing.expectEqual(total, got16.len);
    try std.testing.expectApproxEqAbs(@as(f64, @floatCast(got[0])), @as(f64, @floatCast(got16[0])), 0.05);

    try std.testing.expectError(
        error.InvalidShape,
        dequantizeV6(f32, allocator, q[0 .. total - 1], row_scale, rows, cols, inv_meta, blk_scale),
    );
    try std.testing.expectError(
        error.InvalidRowScaleShape,
        dequantizeV6(f32, allocator, q, row_scale[0 .. rows - 1], rows, cols, inv_meta, blk_scale),
    );
    try std.testing.expectError(
        error.InvalidBlkK,
        dequantizeV6(f32, allocator, q, row_scale, rows, cols, .{ .transform = meta, .blk_k = 128 }, null),
    );
    try std.testing.expectError(
        error.UnsupportedRotIn,
        dequantizeV6(f32, allocator, q, row_scale, rows, cols, .{ .transform = .{ .rot_in = 64 } }, null),
    );
    try std.testing.expectError(error.InvalidRotationShape, (InverseMetaV6{}).validate(120, 256, null));

    const bad_blk = try allocator.alloc(f16, rows * n_blocks);
    defer allocator.free(bad_blk);
    @memcpy(bad_blk, blk_scale);
    bad_blk[0] = -1.0;
    try std.testing.expectError(
        error.InvalidBlkScaleValue,
        dequantizeV6(f32, allocator, q, row_scale, rows, cols, inv_meta, bad_blk),
    );
    bad_blk[0] = 0.0;
    try std.testing.expectError(
        error.InvalidBlkScaleValue,
        dequantizeV6(f32, allocator, q, row_scale, rows, cols, inv_meta, bad_blk),
    );
}

test "expert name discovery, grouping, and quant policy" {
    const allocator = std.testing.allocator;
    const full = "model.layers.3.mlp.experts.4.gate_proj.weight";
    const parts = expertParts(full).?;
    try std.testing.expectEqualStrings("model.layers.3.mlp.experts", parts.prefix);
    try std.testing.expectEqual(@as(usize, 4), parts.expert);
    try std.testing.expectEqualStrings("gate_proj", parts.proj);

    const nw = expertParts("model.layers.3.mlp.experts.4.up_proj").?;
    try std.testing.expectEqual(@as(usize, 4), nw.expert);
    try std.testing.expectEqualStrings("up_proj", nw.proj);

    const weight_named = expertParts("model.layers.3.mlp.experts.0.weight").?;
    try std.testing.expectEqualStrings("weight", weight_named.proj);

    try std.testing.expect(expertParts("model.layers.0.mlp.gate_proj.weight") == null);
    try std.testing.expect(expertParts("foo.notexperts.0.up_proj") == null);
    try std.testing.expect(expertParts("model.layers.0.mlp.experts.0.up_proj.weight.weight") == null);
    const nested = expertParts("a.experts.foo.experts.2.down_proj.weight").?;
    try std.testing.expectEqualStrings("a.experts.foo.experts", nested.prefix);
    try std.testing.expectEqual(@as(usize, 2), nested.expert);
    try std.testing.expectEqualStrings("down_proj", nested.proj);

    const gk = try groupKey(allocator, full);
    defer allocator.free(gk);
    try std.testing.expectEqualStrings("model.layers.3.mlp.experts.*.gate_proj", gk);
    const dense = "model.layers.3.self_attn.q_proj.weight";
    const gkd = try groupKey(allocator, dense);
    defer allocator.free(gkd);
    try std.testing.expectEqualStrings(dense, gkd);

    const leader = (try siblingLeader(allocator, "model.layers.3.mlp.experts.4.up_proj.weight")).?;
    defer allocator.free(leader);
    try std.testing.expectEqualStrings("model.layers.3.mlp.experts.4.gate_proj", leader);
    const leader_m = (try siblingLeader(allocator, "model.layers.3.mlp.experts.1.w3.weight")).?;
    defer allocator.free(leader_m);
    try std.testing.expectEqualStrings("model.layers.3.mlp.experts.1.w1", leader_m);
    try std.testing.expect((try siblingLeader(allocator, full)) == null);
    try std.testing.expect((try siblingLeader(allocator, dense)) == null);

    const fparts = fusedExpertParts("model.layers.0.mlp.experts.gate_up_proj.weight").?;
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts", fparts.prefix);
    try std.testing.expectEqual(FusedKind.gate_up_proj, fparts.kind);
    const dparts = fusedExpertParts("model.layers.0.mlp.experts.down_proj").?;
    try std.testing.expectEqual(FusedKind.down_proj, dparts.kind);
    try std.testing.expect(fusedExpertParts("model.layers.0.mlp.experts.down_proj.weight.weight") == null);

    try std.testing.expect(isMoeW13Name("model.layers.0.mlp.experts.0.gate_proj.weight"));
    try std.testing.expect(isMoeW13Name("model.layers.0.mlp.experts.0.up_proj.weight"));
    try std.testing.expect(isMoeW13Name("model.layers.0.mlp.experts.0.w1.weight"));
    try std.testing.expect(isMoeW13Name("model.layers.0.mlp.experts.0.w3.weight"));
    try std.testing.expect(isMoeW13Name("model.layers.0.mlp.experts.0.w13.weight"));
    try std.testing.expect(isMoeW13Name("model.layers.0.mlp.experts.gate_up_proj.weight"));
    try std.testing.expect(isMoeW13Name("model.layers.0.mlp.experts.gate_up.weight"));
    try std.testing.expect(isMoeW13Name("moe.expert.0.gate_proj.weight"));
    try std.testing.expect(!isMoeW13Name("model.layers.0.mlp.experts.0.down_proj.weight"));
    try std.testing.expect(!isMoeW13Name("model.layers.0.mlp.experts.0.w2.weight"));
    try std.testing.expect(!isMoeW13Name("model.layers.0.self_attn.o_proj.weight"));
    try std.testing.expect(!isMoeW13Name("model.layers.0.mlp.gate_proj.weight"));

    try std.testing.expect(isRotOutAllowed("model.layers.0.mlp.experts.0.down_proj.weight"));
    try std.testing.expect(isRotOutAllowed("model.layers.0.mlp.experts.0.w2.weight"));
    try std.testing.expect(isRotOutAllowed("model.layers.0.self_attn.o_proj.weight"));
    try std.testing.expect(isRotOutAllowed("model.layers.0.self_attn.out_proj.weight"));
    try std.testing.expect(!isRotOutAllowed("model.layers.0.mlp.experts.0.gate_proj.weight"));
    try std.testing.expect(!isRotOutAllowed("model.layers.0.mlp.experts.0.w13.weight"));

    try std.testing.expect(!allowsColScale("model.layers.0.mlp.experts.0.gate_proj.weight"));
    try std.testing.expect(!allowsColScale("model.layers.0.mlp.experts.0.up_proj.weight"));
    try std.testing.expect(allowsColScale("model.layers.0.mlp.experts.0.down_proj.weight"));
    try std.testing.expect(allowsColScale("model.layers.0.self_attn.q_proj.weight"));

    const down_role = try resolveRoleRotV6("model.layers.0.mlp.experts.0.down_proj.weight", 128, 128);
    try std.testing.expectEqual(@as(usize, 128), down_role.rot_in);
    try std.testing.expectEqual(@as(usize, 128), down_role.rot_out);
    const gate_role = try resolveRoleRotV6("model.layers.0.mlp.experts.0.gate_proj.weight", 128, 128);
    try std.testing.expectEqual(@as(usize, 1), gate_role.rot_out);
    const w13_role = try resolveRoleRotV6("model.layers.0.mlp.experts.0.w13.weight", 256, 128);
    try std.testing.expectEqual(@as(usize, 256), w13_role.rot_in);
    try std.testing.expectEqual(@as(usize, 1), w13_role.rot_out);
    try std.testing.expectError(error.UnsupportedRotIn, resolveRoleRotV6("model.layers.0.mlp.experts.0.down_proj.weight", 64, 128));

    try validateRotOutV6("model.layers.0.mlp.experts.0.down_proj.weight", 128, 128);
    try validateRotOutV6("model.layers.0.mlp.experts.0.gate_proj.weight", 128, 1);
    try std.testing.expectError(error.RotOutForbidden, validateRotOutV6("model.layers.0.mlp.experts.0.gate_proj.weight", 128, 128));
    try std.testing.expectError(error.UnsupportedRotOut, validateRotOutV6("model.layers.0.mlp.experts.0.down_proj.weight", 128, 64));
    try std.testing.expectError(error.InvalidRotationShape, validateRotOutV6("model.layers.0.mlp.experts.0.down_proj.weight", 130, 128));
}

test "two-expert toy MoE allocation, coverage, and Hessian fallback" {
    const allocator = std.testing.allocator;
    const dense = "model.layers.0.self_attn.q_proj.weight";
    const g0 = "model.layers.0.mlp.experts.0.gate_proj.weight";
    const g1 = "model.layers.0.mlp.experts.1.gate_proj.weight";
    const up0 = "model.layers.0.mlp.experts.0.up_proj.weight";
    const up1 = "model.layers.0.mlp.experts.1.up_proj.weight";
    const d0 = "model.layers.0.mlp.experts.0.down_proj.weight";
    const d1 = "model.layers.0.mlp.experts.1.down_proj.weight";

    const tables = [_]TableTokens{
        .{ .name = dense, .n_tokens = 1000 },
        .{ .name = g0, .n_tokens = 100 },
        .{ .name = g1, .n_tokens = 300 },
        .{ .name = up0, .n_tokens = 100 },
        .{ .name = up1, .n_tokens = 300 },
        .{ .name = d0, .n_tokens = 200 },
        .{ .name = d1, .n_tokens = 0 },
    };
    const weights = try expertWeights(allocator, &tables, DEFAULT_SHARE_FLOOR, 1.0);
    defer allocator.free(weights);
    try std.testing.expectEqual(@as(usize, 6), weights.len);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), testWeightOf(weights, g0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), testWeightOf(weights, g1), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), testWeightOf(weights, up0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), testWeightOf(weights, up1), 1e-12);
    // With power == 1.0 the reference divides by E, so a clamped share can
    // leave the group sum slightly above one.
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), testWeightOf(weights, d0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.025), testWeightOf(weights, d1), 1e-12);
    try std.testing.expect(std.math.isNan(testWeightOf(weights, dense)));

    const flat_weights = try expertWeights(allocator, &tables, DEFAULT_SHARE_FLOOR, 0.0);
    defer allocator.free(flat_weights);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), testWeightOf(flat_weights, g0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), testWeightOf(flat_weights, g1), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), testWeightOf(flat_weights, d0), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), testWeightOf(flat_weights, d1), 1e-12);

    const units = try probeUnits(allocator, &tables, weights);
    defer freeProbeUnits(allocator, units);
    try std.testing.expectEqual(@as(usize, 4), units.len);
    try std.testing.expectEqual(@as(usize, 1), units[0].len);
    try std.testing.expectEqualStrings(dense, units[0][0].name);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), units[0][0].weight, 1e-12);
    try std.testing.expectEqual(@as(usize, 2), units[1].len);
    try std.testing.expectEqualStrings(g0, units[1][0].name);
    try std.testing.expectApproxEqAbs(@as(f64, 0.25), units[1][0].weight, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.75), units[1][1].weight, 1e-12);
    try std.testing.expectEqual(@as(usize, 2), units[2].len);
    try std.testing.expectEqualStrings(up0, units[2][0].name);
    try std.testing.expectEqual(@as(usize, 2), units[3].len);
    try std.testing.expectEqualStrings(d0, units[3][0].name);

    var own = [_]f32{ 1, 2 };
    const avg = [_]f32{ 4, 4 };
    const need = try blend(f32, &own, &avg, 16, 32, 128);
    try std.testing.expectEqual(@as(usize, 128), need);
    try std.testing.expectApproxEqAbs(@as(f32, 15.0), own[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 16.0), own[1], 1e-6);
    var own2 = [_]f32{ 3, 5 };
    _ = try blend(f32, &own2, &avg, 10, 0, 20);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0 + 10.0 * 4.0), own2[0], 1e-4);

    const eye2 = [_]f32{ 1, 0, 0, 1 };
    var h0_s = [_]f32{ 0, 0, 0, 0 };
    for (0..4) |i| h0_s[i] = eye2[i] * 256.0;
    const h1_s = [_]f32{ 0, 0, 0, 0 };
    const dense_s = [_]f32{ 4, 0, 0, 4 };
    const hessians = [_]HessianStat{
        .{ .name = dense, .k = 2, .n = 4, .s = &dense_s },
        .{ .name = g0, .k = 2, .n = 256, .s = &h0_s },
        .{ .name = g1, .k = 2, .n = 0, .s = &h1_s },
    };
    var res = try applyExpertHessianFallback(allocator, &hessians, 128);
    defer res.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 3), res.sigmas.len);
    try std.testing.expectEqualStrings(g0, res.sigmas[0].name);
    try std.testing.expectEqualStrings(g1, res.sigmas[1].name);
    try std.testing.expectEqualStrings(dense, res.sigmas[2].name);
    for (0..3) |si| {
        for (eye2, res.sigmas[si].values) |expected, got| {
            try std.testing.expectApproxEqAbs(expected, got, 1e-5);
        }
    }
    try std.testing.expectEqual(@as(usize, 2), res.stats.total_experts);
    try std.testing.expectEqual(@as(usize, 1), res.stats.zero_token_experts);
    try std.testing.expectEqual(@as(usize, 1), res.stats.fallback_experts);
    try std.testing.expectEqual(@as(usize, 128), res.stats.min_tokens_threshold);
    try std.testing.expectEqual(@as(usize, 0), res.stats.min_tokens_seen);
    try std.testing.expectApproxEqAbs(@as(f64, 128.0), res.stats.median_tokens_seen, 1e-12);
    try std.testing.expectEqual(@as(usize, 256), res.stats.max_tokens_seen);
    try std.testing.expectEqual(@as(usize, 1), res.stats.by_group.len);
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts.*.gate_proj", res.stats.by_group[0].key);
    try std.testing.expectEqual(@as(usize, 2), res.stats.by_group[0].experts);
    try std.testing.expectEqual(@as(usize, 0), res.stats.by_group[0].min);
    try std.testing.expectApproxEqAbs(@as(f64, 128.0), res.stats.by_group[0].median, 1e-12);
    try std.testing.expectEqual(@as(usize, 256), res.stats.by_group[0].max);
    try std.testing.expectEqualSlices(usize, &[_]usize{1}, res.stats.by_group[0].fallback);

    // Non-zero under-sampled expert uses the layer-average blend.
    const k1_0 = [_]f32{256};
    const k1_1 = [_]f32{128};
    const hessians2 = [_]HessianStat{
        .{ .name = g0, .k = 1, .n = 256, .s = &k1_0 },
        .{ .name = g1, .k = 1, .n = 64, .s = &k1_1 },
    };
    var res2 = try applyExpertHessianFallback(allocator, &hessians2, 128);
    defer res2.deinit(allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), res2.sigmas[0].values[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.6), res2.sigmas[1].values[0], 1e-5);
    try std.testing.expectEqual(@as(usize, 0), res2.stats.zero_token_experts);
    try std.testing.expectEqual(@as(usize, 1), res2.stats.fallback_experts);

    const counts = [_]NameCount{
        .{ .name = "model.layers.10.mlp.experts.0.gate_proj.weight", .n = 5 },
        .{ .name = "model.layers.2.mlp.experts.0.gate_proj.weight", .n = 7 },
        .{ .name = "model.layers.2.mlp.experts.1.gate_proj.weight", .n = 9 },
    };
    const fb = [_][]const u8{"model.layers.10.mlp.experts.0.gate_proj.weight"};
    const cov = try coverage(allocator, &counts, &fb);
    defer freeCoverage(allocator, cov);
    try std.testing.expectEqual(@as(usize, 2), cov.len);
    try std.testing.expectEqualStrings("model.layers.2.mlp.experts.*.gate_proj", cov[0].key);
    try std.testing.expectEqual(@as(usize, 2), cov[0].experts);
    try std.testing.expectEqual(@as(usize, 7), cov[0].min);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), cov[0].median, 1e-12);
    try std.testing.expectEqual(@as(usize, 9), cov[0].max);
    try std.testing.expectEqual(@as(usize, 0), cov[0].fallback.len);
    try std.testing.expectEqualStrings("model.layers.10.mlp.experts.*.gate_proj", cov[1].key);
    try std.testing.expectEqualSlices(usize, &[_]usize{0}, cov[1].fallback);
}

test "fused expert discovery, expansion, and missing tensor slices" {
    const allocator = std.testing.allocator;
    const gate_up_name = "model.layers.0.mlp.experts.gate_up_proj";
    const down_name = "model.layers.0.mlp.experts.down_proj";
    const good_shape = [_]usize{ 2, 8, 128 };
    try std.testing.expect(try isFusedExpertTensor(allocator, gate_up_name, &good_shape, .f32, null, null));
    try std.testing.expect(try isFusedExpertTensor(allocator, gate_up_name, &[_]usize{2, 8, 128}, .f16, null, null));
    try std.testing.expect(!try isFusedExpertTensor(allocator, gate_up_name, &[_]usize{ 2, 8, 127 }, .f32, null, null));
    try std.testing.expect(!try isFusedExpertTensor(allocator, gate_up_name, &[_]usize{ 2, 7, 128 }, .f32, null, null));
    try std.testing.expect(!try isFusedExpertTensor(allocator, gate_up_name, &[_]usize{ 0, 8, 128 }, .f32, null, null));
    try std.testing.expect(!try isFusedExpertTensor(allocator, gate_up_name, &[_]usize{ 2, 8, 128 }, .i8, null, null));
    try std.testing.expect(!try isFusedExpertTensor(allocator, gate_up_name, &[_]usize{ 2, 8 }, .f32, null, null));
    try std.testing.expect(try isFusedExpertTensor(allocator, down_name, &[_]usize{ 2, 128, 256 }, .f32, null, null));
    try std.testing.expect(!try isFusedExpertTensor(allocator, down_name, &[_]usize{ 2, 128, 130 }, .f32, null, null));

    var include_ctx = TestContainsCtx{ .needle = "gate_proj.weight" };
    const include = NamePredicate{ .ctx = &include_ctx, .matches = testContainsPredicate };
    try std.testing.expect(try isFusedExpertTensor(allocator, gate_up_name, &good_shape, .f32, include, null));
    var include_bad_ctx = TestContainsCtx{ .needle = "does_not_match" };
    const include_bad = NamePredicate{ .ctx = &include_bad_ctx, .matches = testContainsPredicate };
    try std.testing.expect(!try isFusedExpertTensor(allocator, gate_up_name, &good_shape, .f32, include_bad, null));
    var exclude_ctx = TestContainsCtx{ .needle = ".0.up_proj.weight" };
    const exclude = NamePredicate{ .ctx = &exclude_ctx, .matches = testContainsPredicate };
    try std.testing.expect(!try isFusedExpertTensor(allocator, gate_up_name, &good_shape, .f32, null, exclude));

    const gate_samples = try fusedExpertLogicalNames(allocator, gate_up_name, &[_]usize{ 2, 8, 128 });
    defer freeLogicalExpertNames(allocator, gate_samples);
    try std.testing.expectEqual(@as(usize, 4), gate_samples.len);
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts.0.gate_proj.weight", gate_samples[0].name);
    try std.testing.expectEqual(@as(usize, 4), gate_samples[0].rows);
    try std.testing.expectEqual(@as(usize, 128), gate_samples[0].cols);
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts.0.up_proj.weight", gate_samples[1].name);
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts.1.gate_proj.weight", gate_samples[2].name);
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts.1.up_proj.weight", gate_samples[3].name);
    const down_samples = try fusedExpertLogicalNames(allocator, down_name, &[_]usize{ 2, 128, 64 });
    defer freeLogicalExpertNames(allocator, down_samples);
    try std.testing.expectEqual(@as(usize, 2), down_samples.len);
    try std.testing.expectEqualStrings("model.layers.0.mlp.experts.0.down_proj.weight", down_samples[0].name);
    try std.testing.expectEqual(@as(usize, 128), down_samples[0].rows);
    try std.testing.expectEqual(@as(usize, 64), down_samples[0].cols);
    try std.testing.expectError(
        error.NotFusedExpertTensor,
        fusedExpertLogicalNames(allocator, "model.layers.0.mlp.gate_proj.weight", &[_]usize{ 2, 8, 128 }),
    );

    // Two-expert fused storage. gate_up_proj is [E, 2I, K] with I=2, K=3.
    var gate_up_data: [2 * 4 * 3]f32 = undefined;
    for (0..2) |e| {
        for (0..4) |r| {
            for (0..3) |c| {
                gate_up_data[(e * 4 + r) * 3 + c] =
                    @floatFromInt(e * 100 + r * 10 + c);
            }
        }
    }
    var down_data: [2 * 3 * 2]f32 = undefined;
    for (0..2) |e| {
        for (0..3) |r| {
            for (0..2) |c| {
                down_data[(e * 3 + r) * 2 + c] =
                    @floatFromInt(e * 1000 + r * 10 + c);
            }
        }
    }
    const gate_shape = [_]usize{ 2, 4, 3 };
    const down_shape = [_]usize{ 2, 3, 2 };
    const entries = [_]FusedExpertStore(f32).Entry{
        .{ .key = "model.layers.0.mlp.experts.gate_up_proj", .shape = &gate_shape, .data = &gate_up_data },
        .{ .key = "model.layers.0.mlp.experts.down_proj.weight", .shape = &down_shape, .data = &down_data },
    };
    const store = FusedExpertStore(f32){ .entries = &entries };

    // Prefix normalization: candidate keys add `model.`.
    const gate0 = (try store.readSlice(allocator, "layers.0.mlp.experts.0.gate_proj.weight")).?;
    const gate0_expected = [_]f32{ 0, 1, 2, 10, 11, 12 };
    try std.testing.expectEqualSlices(f32, &gate0_expected, gate0);
    const up1 = (try store.readSlice(allocator, "model.layers.0.mlp.experts.1.up_proj.weight")).?;
    const up1_expected = [_]f32{ 120, 121, 122, 130, 131, 132 };
    try std.testing.expectEqualSlices(f32, &up1_expected, up1);
    const down1 = (try store.readSlice(allocator, "model.layers.0.mlp.experts.1.down_proj.weight")).?;
    const down1_expected = [_]f32{ 1000, 1001, 1010, 1011, 1020, 1021 };
    try std.testing.expectEqualSlices(f32, &down1_expected, down1);

    // Missing expert index, missing fused tensor, unknown proj, and non-expert names.
    try std.testing.expect((try store.readSlice(allocator, "model.layers.0.mlp.experts.2.gate_proj.weight")) == null);
    try std.testing.expect((try store.readSlice(allocator, "model.layers.0.self_attn.q_proj.weight")) == null);
    try std.testing.expect((try store.readSlice(allocator, "model.layers.0.mlp.experts.0.foo_proj.weight")) == null);

    const gate_only = [_]FusedExpertStore(f32).Entry{
        .{ .key = "model.layers.0.mlp.experts.gate_up_proj", .shape = &gate_shape, .data = &gate_up_data },
    };
    const store_gate_only = FusedExpertStore(f32){ .entries = &gate_only };
    try std.testing.expect((try store_gate_only.readSlice(allocator, "model.layers.0.mlp.experts.0.down_proj.weight")) == null);

    const bad_shape = [_]usize{ 2, 4 };
    const bad_entry = [_]FusedExpertStore(f32).Entry{
        .{ .key = "model.layers.0.mlp.experts.down_proj", .shape = &bad_shape, .data = &down_data },
    };
    const bad_store = FusedExpertStore(f32){ .entries = &bad_entry };
    try std.testing.expect((try bad_store.readSlice(allocator, "model.layers.0.mlp.experts.0.down_proj.weight")) == null);

    const infos = [_]FusedTensorInfo{
        .{ .key = "model.layers.0.mlp.experts.down_proj", .shape = &down_shape },
    };
    const plan = (try locateFusedExpertSlice(allocator, "model.layers.0.mlp.experts.1.w2.weight", &infos)).?;
    try std.testing.expectEqual(@as(usize, 1), plan.expert);
    try std.testing.expectEqual(@as(usize, 3), plan.row_len);
    try std.testing.expect((try locateFusedExpertSlice(allocator, "model.layers.0.mlp.experts.3.w2.weight", &infos)) == null);
}
