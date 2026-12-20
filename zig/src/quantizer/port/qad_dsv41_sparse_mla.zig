// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Sparse-MLA helpers for the DeepSeek-V4.1 QAD layer port.
//!
//! The low-level sparse attention and compressor operators live in
//! `qad_dsv41_ops.zig`. This module supplies the missing indexer wiring for the
//! production layout:
//! - dense frozen-weight linear helpers for the compressor/indexer projections
//!   (the trainable QAD row scales stay in `qad_v6.QadLinear`);
//! - the lightning-indexer projections with partial interleaved RoPE and
//!   causal top-k selection over the compressed KV rows.
//!
//! Everything is deterministic and allocation-owned by the caller.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const ops = @import("qad_dsv41_ops.zig");
const hi4_calib_accel = @import("hi4_calib_accel.zig");
const qad_pool = @import("qad_pool.zig");

/// Vectorized f32 dot product over contiguous slices of equal length.
pub fn dotF32Simd(a: []const f32, b: []const f32) f32 {
    const n = a.len;
    const Vec = @Vector(8, f32);
    var acc0: Vec = @splat(0.0);
    var acc1: Vec = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const va0: Vec = a[i..][0..8].*;
        const vb0: Vec = b[i..][0..8].*;
        const va1: Vec = a[i + 8 ..][0..8].*;
        const vb1: Vec = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(Vec, va0, vb0, acc0);
        acc1 = @mulAdd(Vec, va1, vb1, acc1);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i + 8 <= n) : (i += 8) {
        const va: Vec = a[i..][0..8].*;
        const vb: Vec = b[i..][0..8].*;
        sum += @reduce(.Add, va * vb);
    }
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

fn matmulTransposeBRowsRange(
    x: []const f32,
    w: []const f32,
    out: []f32,
    start_row: usize,
    end_row: usize,
    out_dim: usize,
    in_dim: usize,
) void {
    const Vec = @Vector(8, f32);
    var r = start_row;
    // Tile 2 rows of x against 4 rows of w when possible to cut weight/activation traffic.
    while (r + 2 <= end_row) : (r += 2) {
        const x0 = x[r * in_dim ..][0..in_dim];
        const x1 = x[(r + 1) * in_dim ..][0..in_dim];
        const y0 = out[r * out_dim ..][0..out_dim];
        const y1 = out[(r + 1) * out_dim ..][0..out_dim];
        var o: usize = 0;
        while (o + 4 <= out_dim) : (o += 4) {
            const w0 = w[o * in_dim ..][0..in_dim];
            const w1 = w[(o + 1) * in_dim ..][0..in_dim];
            const w2 = w[(o + 2) * in_dim ..][0..in_dim];
            const w3 = w[(o + 3) * in_dim ..][0..in_dim];
            var a00: Vec = @splat(0.0);
            var a01: Vec = @splat(0.0);
            var a02: Vec = @splat(0.0);
            var a03: Vec = @splat(0.0);
            var a10: Vec = @splat(0.0);
            var a11: Vec = @splat(0.0);
            var a12: Vec = @splat(0.0);
            var a13: Vec = @splat(0.0);
            var k: usize = 0;
            while (k + 8 <= in_dim) : (k += 8) {
                const xv0: Vec = x0[k..][0..8].*;
                const xv1: Vec = x1[k..][0..8].*;
                const wv0: Vec = w0[k..][0..8].*;
                const wv1: Vec = w1[k..][0..8].*;
                const wv2: Vec = w2[k..][0..8].*;
                const wv3: Vec = w3[k..][0..8].*;
                a00 = @mulAdd(Vec, xv0, wv0, a00);
                a01 = @mulAdd(Vec, xv0, wv1, a01);
                a02 = @mulAdd(Vec, xv0, wv2, a02);
                a03 = @mulAdd(Vec, xv0, wv3, a03);
                a10 = @mulAdd(Vec, xv1, wv0, a10);
                a11 = @mulAdd(Vec, xv1, wv1, a11);
                a12 = @mulAdd(Vec, xv1, wv2, a12);
                a13 = @mulAdd(Vec, xv1, wv3, a13);
            }
            var s00: f32 = @reduce(.Add, a00);
            var s01: f32 = @reduce(.Add, a01);
            var s02: f32 = @reduce(.Add, a02);
            var s03: f32 = @reduce(.Add, a03);
            var s10: f32 = @reduce(.Add, a10);
            var s11: f32 = @reduce(.Add, a11);
            var s12: f32 = @reduce(.Add, a12);
            var s13: f32 = @reduce(.Add, a13);
            while (k < in_dim) : (k += 1) {
                const vx0 = x0[k];
                const vx1 = x1[k];
                const vw0 = w0[k];
                const vw1 = w1[k];
                const vw2 = w2[k];
                const vw3 = w3[k];
                s00 += vx0 * vw0;
                s01 += vx0 * vw1;
                s02 += vx0 * vw2;
                s03 += vx0 * vw3;
                s10 += vx1 * vw0;
                s11 += vx1 * vw1;
                s12 += vx1 * vw2;
                s13 += vx1 * vw3;
            }
            y0[o] = s00;
            y0[o + 1] = s01;
            y0[o + 2] = s02;
            y0[o + 3] = s03;
            y1[o] = s10;
            y1[o + 1] = s11;
            y1[o + 2] = s12;
            y1[o + 3] = s13;
        }
        while (o < out_dim) : (o += 1) {
            const wr = w[o * in_dim ..][0..in_dim];
            y0[o] = dotF32Simd(x0, wr);
            y1[o] = dotF32Simd(x1, wr);
        }
    }
    while (r < end_row) : (r += 1) {
        const xr = x[r * in_dim ..][0..in_dim];
        const yr = out[r * out_dim ..][0..out_dim];
        var o: usize = 0;
        while (o + 4 <= out_dim) : (o += 4) {
            const w0 = w[o * in_dim ..][0..in_dim];
            const w1 = w[(o + 1) * in_dim ..][0..in_dim];
            const w2 = w[(o + 2) * in_dim ..][0..in_dim];
            const w3 = w[(o + 3) * in_dim ..][0..in_dim];
            var a0: Vec = @splat(0.0);
            var a1: Vec = @splat(0.0);
            var a2: Vec = @splat(0.0);
            var a3: Vec = @splat(0.0);
            var k: usize = 0;
            while (k + 8 <= in_dim) : (k += 8) {
                const xv: Vec = xr[k..][0..8].*;
                a0 = @mulAdd(Vec, xv, w0[k..][0..8].*, a0);
                a1 = @mulAdd(Vec, xv, w1[k..][0..8].*, a1);
                a2 = @mulAdd(Vec, xv, w2[k..][0..8].*, a2);
                a3 = @mulAdd(Vec, xv, w3[k..][0..8].*, a3);
            }
            var s0: f32 = @reduce(.Add, a0);
            var s1: f32 = @reduce(.Add, a1);
            var s2: f32 = @reduce(.Add, a2);
            var s3: f32 = @reduce(.Add, a3);
            while (k < in_dim) : (k += 1) {
                const vx = xr[k];
                s0 += vx * w0[k];
                s1 += vx * w1[k];
                s2 += vx * w2[k];
                s3 += vx * w3[k];
            }
            yr[o] = s0;
            yr[o + 1] = s1;
            yr[o + 2] = s2;
            yr[o + 3] = s3;
        }
        while (o < out_dim) : (o += 1) {
            yr[o] = dotF32Simd(xr, w[o * in_dim ..][0..in_dim]);
        }
    }
}

fn matmulTransposeBOutColsRange(
    x: []const f32,
    w: []const f32,
    out: []f32,
    rows: usize,
    start_out: usize,
    end_out: usize,
    out_dim: usize,
    in_dim: usize,
) void {
    const Vec = @Vector(8, f32);
    for (0..rows) |r| {
        const xr = x[r * in_dim ..][0..in_dim];
        const yr = out[r * out_dim ..][0..out_dim];
        var o = start_out;
        while (o + 4 <= end_out) : (o += 4) {
            const w0 = w[o * in_dim ..][0..in_dim];
            const w1 = w[(o + 1) * in_dim ..][0..in_dim];
            const w2 = w[(o + 2) * in_dim ..][0..in_dim];
            const w3 = w[(o + 3) * in_dim ..][0..in_dim];
            var a0: Vec = @splat(0.0);
            var a1: Vec = @splat(0.0);
            var a2: Vec = @splat(0.0);
            var a3: Vec = @splat(0.0);
            var k: usize = 0;
            while (k + 8 <= in_dim) : (k += 8) {
                const xv: Vec = xr[k..][0..8].*;
                a0 = @mulAdd(Vec, xv, w0[k..][0..8].*, a0);
                a1 = @mulAdd(Vec, xv, w1[k..][0..8].*, a1);
                a2 = @mulAdd(Vec, xv, w2[k..][0..8].*, a2);
                a3 = @mulAdd(Vec, xv, w3[k..][0..8].*, a3);
            }
            var s0: f32 = @reduce(.Add, a0);
            var s1: f32 = @reduce(.Add, a1);
            var s2: f32 = @reduce(.Add, a2);
            var s3: f32 = @reduce(.Add, a3);
            while (k < in_dim) : (k += 1) {
                const vx = xr[k];
                s0 += vx * w0[k];
                s1 += vx * w1[k];
                s2 += vx * w2[k];
                s3 += vx * w3[k];
            }
            yr[o] = s0;
            yr[o + 1] = s1;
            yr[o + 2] = s2;
            yr[o + 3] = s3;
        }
        while (o < end_out) : (o += 1) {
            yr[o] = dotF32Simd(xr, w[o * in_dim ..][0..in_dim]);
        }
    }
}

/// CPU-only multi-threaded SIMD `out = x @ w^T` (safe to call concurrently from worker threads).
pub fn matmulTransposeBSimdCpu(
    x: []const f32,
    w: []const f32,
    out: []f32,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
    allow_threads: bool,
) void {
    const work = rows *| out_dim *| in_dim;
    if (!allow_threads or work < 131072) {
        matmulTransposeBRowsRange(x, w, out, 0, rows, out_dim, in_dim);
        return;
    }
    const cpus = @min(std.Thread.getCpuCount() catch 1, 32);
    if (cpus <= 1) {
        matmulTransposeBRowsRange(x, w, out, 0, rows, out_dim, in_dim);
        return;
    }
    if (rows >= cpus * 2) {
        const n_workers = @min(cpus, rows);
        const chunk = (rows + n_workers - 1) / n_workers;
        var threads: [32]std.Thread = undefined;
        var spawned: usize = 0;
        for (1..n_workers) |wi| {
            const s = wi * chunk;
            if (s >= rows) break;
            const e = @min(s + chunk, rows);
            threads[spawned] = std.Thread.spawn(.{}, matmulTransposeBRowsRange, .{
                x, w, out, s, e, out_dim, in_dim,
            }) catch break;
            spawned += 1;
        }
        matmulTransposeBRowsRange(x, w, out, 0, @min(chunk, rows), out_dim, in_dim);
        for (threads[0..spawned]) |th| th.join();
    } else if (out_dim >= 8) {
        const n_workers = @min(cpus, out_dim / 4);
        const chunk = (out_dim + n_workers - 1) / n_workers;
        var threads: [32]std.Thread = undefined;
        var spawned: usize = 0;
        for (1..n_workers) |wi| {
            const s = wi * chunk;
            if (s >= out_dim) break;
            const e = @min(s + chunk, out_dim);
            threads[spawned] = std.Thread.spawn(.{}, matmulTransposeBOutColsRange, .{
                x, w, out, rows, s, e, out_dim, in_dim,
            }) catch break;
            spawned += 1;
        }
        matmulTransposeBOutColsRange(x, w, out, rows, 0, @min(chunk, out_dim), out_dim, in_dim);
        for (threads[0..spawned]) |th| th.join();
    } else {
        matmulTransposeBRowsRange(x, w, out, 0, rows, out_dim, in_dim);
    }
}

/// Accelerated `out = x @ w^T` using Metal/KFD GEMM when beneficial, else multi-threaded SIMD.
pub fn matmulTransposeBAuto(
    x: []const f32,
    w: []const f32,
    out: []f32,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) !void {
    if (rows == 0 or out_dim == 0 or in_dim == 0) return error.InvalidShape;
    if (x.len != rows * in_dim or w.len != out_dim * in_dim or out.len != rows * out_dim) {
        return error.InvalidShape;
    }
    const work = rows *| out_dim *| in_dim;
    if (rows >= 16 and work >= 65536) {
        const used_gpu = hi4_calib_accel.gemmF32Auto(
            x,
            w,
            out,
            rows,
            out_dim,
            in_dim,
            .{ .transpose_right = true },
        ) catch false;
        if (used_gpu) return;
    }
    matmulTransposeBSimdCpu(x, w, out, rows, out_dim, in_dim, true);
}

/// Dense frozen-weight projection `out = x @ w^T`.
/// `x` is `[rows, in_dim]`, `w` is `[out_dim, in_dim]`, result `[rows, out_dim]`.
pub fn denseLinearForward(
    allocator: Allocator,
    x: []const f32,
    w: []const f32,
    rows: usize,
    out_dim: usize,
    in_dim: usize,
) ![]f32 {
    if (rows == 0 or out_dim == 0 or in_dim == 0) return error.InvalidShape;
    if (x.len != rows * in_dim) return error.InvalidShape;
    if (w.len != out_dim * in_dim) return error.InvalidShape;
    const out = try allocator.alloc(f32, rows * out_dim);
    errdefer allocator.free(out);
    if ((rows *| out_dim *| in_dim) < 65536) {
        for (0..rows) |r| {
            const xr = x[r * in_dim ..][0..in_dim];
            for (0..out_dim) |o| {
                const wr = w[o * in_dim ..][0..in_dim];
                var acc: f64 = 0.0;
                for (0..in_dim) |k| {
                    acc += @as(f64, @floatCast(xr[k])) * @as(f64, @floatCast(wr[k]));
                }
                out[r * out_dim + o] = @floatCast(acc);
            }
        }
        return out;
    }
    try matmulTransposeBAuto(x, w, out, rows, out_dim, in_dim);
    return out;
}

pub const IndexerOptions = struct {
    tokens: usize,
    num_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    topk: usize,
    compressed_rows: usize,
    compress_ratio: usize,
    hidden_size: usize,
    compressed_dim: usize,
    /// Width of the normalized query input (`q_lora_rank`) consumed by
    /// `indexer.wq_b`.
    query_dim: usize,
    rms_eps: f32 = 1e-6,
    position_offset: u32 = 0,
    scaling: ops.RopeScaling,
};

pub fn buildPositions(
    allocator: Allocator,
    count: usize,
    position_offset: u32,
    stride: usize,
) ![]u32 {
    const out = try allocator.alloc(u32, count);
    errdefer allocator.free(out);
    for (0..count) |i| {
        const idx: u64 = @intCast(i);
        const st: u64 = @intCast(stride);
        if (idx != 0 and st > (std.math.maxInt(u64) / idx)) return error.PositionOverflow;
        const step = idx * st;
        if (step > std.math.maxInt(u64) - @as(u64, position_offset)) return error.PositionOverflow;
        const pos = step + @as(u64, position_offset);
        if (pos > std.math.maxInt(u32)) return error.PositionOverflow;
        out[i] = @intCast(pos);
    }
    return out;
}

const ScoredRow = struct {
    idx: usize,
    score: f64,
};

fn scoredRowBefore(a: ScoredRow, b: ScoredRow) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.idx < b.idx;
}

fn scoredRowLess(_: void, a: ScoredRow, b: ScoredRow) bool {
    return scoredRowBefore(a, b);
}

inline fn dot4HeadsF32Simd(
    q0: []const f32,
    q1: []const f32,
    q2: []const f32,
    q3: []const f32,
    k: []const f32,
) [4]f32 {
    const n = k.len;
    const Vec = @Vector(8, f32);
    var a00: Vec = @splat(0.0);
    var a01: Vec = @splat(0.0);
    var a10: Vec = @splat(0.0);
    var a11: Vec = @splat(0.0);
    var a20: Vec = @splat(0.0);
    var a21: Vec = @splat(0.0);
    var a30: Vec = @splat(0.0);
    var a31: Vec = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const kv0: Vec = k[i..][0..8].*;
        const kv1: Vec = k[i + 8 ..][0..8].*;
        a00 = @mulAdd(Vec, q0[i..][0..8].*, kv0, a00);
        a01 = @mulAdd(Vec, q0[i + 8 ..][0..8].*, kv1, a01);
        a10 = @mulAdd(Vec, q1[i..][0..8].*, kv0, a10);
        a11 = @mulAdd(Vec, q1[i + 8 ..][0..8].*, kv1, a11);
        a20 = @mulAdd(Vec, q2[i..][0..8].*, kv0, a20);
        a21 = @mulAdd(Vec, q2[i + 8 ..][0..8].*, kv1, a21);
        a30 = @mulAdd(Vec, q3[i..][0..8].*, kv0, a30);
        a31 = @mulAdd(Vec, q3[i + 8 ..][0..8].*, kv1, a31);
    }
    var out = [_]f32{
        @reduce(.Add, a00 + a01),
        @reduce(.Add, a10 + a11),
        @reduce(.Add, a20 + a21),
        @reduce(.Add, a30 + a31),
    };
    while (i + 8 <= n) : (i += 8) {
        const kv: Vec = k[i..][0..8].*;
        out[0] += @reduce(.Add, @as(Vec, q0[i..][0..8].*) * kv);
        out[1] += @reduce(.Add, @as(Vec, q1[i..][0..8].*) * kv);
        out[2] += @reduce(.Add, @as(Vec, q2[i..][0..8].*) * kv);
        out[3] += @reduce(.Add, @as(Vec, q3[i..][0..8].*) * kv);
    }
    while (i < n) : (i += 1) {
        const kv = k[i];
        out[0] += q0[i] * kv;
        out[1] += q1[i] * kv;
        out[2] += q2[i] * kv;
        out[3] += q3[i] * kv;
    }
    return out;
}

/// Compute shared indexer keys (`wk` projection + RMSNorm + partial RoPE at
/// group positions) from pre-RoPE compressed latent `[compressed_rows, D]`.
/// Returns `[compressed_rows, head_dim]`.
pub fn computeIndexerKeys(
    allocator: Allocator,
    compressed_pre_rope: []const f32,
    wk: []const f32,
    k_norm: []const f32,
    opts: IndexerOptions,
) ![]f32 {
    const id = opts.head_dim;
    const D = opts.compressed_dim;
    const G = opts.compressed_rows;
    if (id == 0 or D == 0) return error.InvalidShape;
    if (opts.rope_dim == 0 or opts.rope_dim % 2 != 0 or opts.rope_dim > id) return error.InvalidShape;
    if (opts.compress_ratio == 0) return error.InvalidConfig;
    if (!std.math.isFinite(opts.rms_eps) or opts.rms_eps <= 0.0) return error.InvalidConfig;
    if (compressed_pre_rope.len != G * D) return error.InvalidShape;
    if (wk.len != id * D) return error.InvalidShape;
    if (k_norm.len != id) return error.InvalidShape;
    if (G == 0) return allocator.alloc(f32, 0);

    const k_raw = try denseLinearForward(allocator, compressed_pre_rope, wk, G, id, D);
    defer allocator.free(k_raw);
    const k_normed = try allocator.alloc(f32, G * id);
    defer allocator.free(k_normed);
    const id_f: f64 = @floatFromInt(id);
    const eps_f: f64 = @floatCast(opts.rms_eps);
    for (0..G) |g| {
        const row = k_raw[g * id ..][0..id];
        var sq: f64 = 0.0;
        for (row) |v| {
            const vf: f64 = @floatCast(v);
            sq += vf * vf;
        }
        const inv = 1.0 / @sqrt(sq / id_f + eps_f);
        for (0..id) |d| {
            k_normed[g * id + d] = @floatCast(@as(f64, row[d]) * inv * @as(f64, @floatCast(k_norm[d])));
        }
    }
    const pos_g = try buildPositions(allocator, G, opts.position_offset, opts.compress_ratio);
    defer allocator.free(pos_g);
    var k_rope = try ops.ropeForward(allocator, k_normed, .{
        .n_heads = 1,
        .head_dim = id,
        .rope_dim = opts.rope_dim,
        .positions = pos_g,
        .scaling = opts.scaling,
    });
    const out = k_rope.out;
    k_rope.cache.deinit();
    return out;
}

/// Lightning-indexer selection from precomputed RoPE'd indexer keys
/// `k_rope` (`[compressed_rows, head_dim]`, e.g. cached from a `kv_source`
/// layer in DeepSeek-V4.1).
pub fn indexerSelectFromKeys(
    allocator: Allocator,
    q_norm: []const f32,
    hidden: []const f32,
    k_rope: []const f32,
    wq: []const f32,
    weights_proj: []const f32,
    opts: IndexerOptions,
) ![]i32 {
    const T = opts.tokens;
    const ih = opts.num_heads;
    const id = opts.head_dim;
    const H = opts.hidden_size;
    const G = opts.compressed_rows;
    const Q = opts.query_dim;
    if (T == 0 or ih == 0 or id == 0 or H == 0 or Q == 0) return error.InvalidShape;
    if (opts.rope_dim == 0 or opts.rope_dim % 2 != 0 or opts.rope_dim > id) return error.InvalidShape;
    if (opts.compress_ratio == 0) return error.InvalidConfig;
    if (!std.math.isFinite(opts.rms_eps) or opts.rms_eps <= 0.0) return error.InvalidConfig;
    if (q_norm.len != T * Q) return error.InvalidShape;
    if (hidden.len != T * H) return error.InvalidShape;
    if (k_rope.len != G * id) return error.InvalidShape;
    if (wq.len != ih * id * Q) return error.InvalidShape;
    if (weights_proj.len != ih * H) return error.InvalidShape;

    const out = try allocator.alloc(i32, T * opts.topk);
    @memset(out, -1);
    if (opts.topk == 0 or G == 0) return out;

    // Per-token indexer head weights from weights_proj(hidden).
    const tok_weights = try denseLinearForward(allocator, hidden, weights_proj, T, ih, H);
    defer allocator.free(tok_weights);

    // Query projection (`wq_b` over normalized q_lora) + RoPE.
    const q_raw = try denseLinearForward(allocator, q_norm, wq, T, ih * id, Q);
    defer allocator.free(q_raw);
    const pos_t = try buildPositions(allocator, T, opts.position_offset, 1);
    defer allocator.free(pos_t);
    var q_rope = try ops.ropeForward(allocator, q_raw, .{
        .n_heads = ih,
        .head_dim = id,
        .rope_dim = opts.rope_dim,
        .positions = pos_t,
        .scaling = opts.scaling,
    });
    defer q_rope.deinit();

    const IndexerCtx = struct {
        q_rope: []const f32,
        k_rope: []const f32,
        tok_weights: []const f32,
        out: []i32,
        tokens: usize,
        groups: usize,
        ih: usize,
        id: usize,
        topk: usize,
        compress_ratio: usize,
        next_t: std.atomic.Value(usize),
        non_finite: std.atomic.Value(bool),
        alloc_failed: std.atomic.Value(bool),

        fn scoreToken(c: *@This(), t: usize, cand: []ScoredRow) void {
            var n_vis: usize = 0;
            const tw = c.tok_weights[t * c.ih ..][0..c.ih];
            const q_t = c.q_rope[t * c.ih * c.id ..][0 .. c.ih * c.id];
            for (0..c.groups) |g| {
                const need = (g + 1) * c.compress_ratio;
                if (need > t + 1) break;
                const k_row = c.k_rope[g * c.id ..][0..c.id];
                var score: f64 = 0.0;
                var h: usize = 0;
                while (h + 4 <= c.ih) : (h += 4) {
                    const dots = dot4HeadsF32Simd(
                        q_t[(h + 0) * c.id ..][0..c.id],
                        q_t[(h + 1) * c.id ..][0..c.id],
                        q_t[(h + 2) * c.id ..][0..c.id],
                        q_t[(h + 3) * c.id ..][0..c.id],
                        k_row,
                    );
                    inline for (0..4) |j| {
                        const dot: f64 = @floatCast(dots[j]);
                        if (dot > 0.0) {
                            score += @as(f64, @floatCast(tw[h + j])) * dot;
                        }
                    }
                }
                while (h < c.ih) : (h += 1) {
                    const dot: f64 = @floatCast(dotF32Simd(
                        q_t[h * c.id ..][0..c.id],
                        k_row,
                    ));
                    if (dot > 0.0) {
                        score += @as(f64, @floatCast(tw[h])) * dot;
                    }
                }
                if (!std.math.isFinite(score)) {
                    c.non_finite.store(true, .monotonic);
                    return;
                }
                cand[n_vis] = .{ .idx = g, .score = score };
                n_vis += 1;
            }
            if (n_vis <= 32) {
                var si: usize = 1;
                while (si < n_vis) : (si += 1) {
                    const key = cand[si];
                    var sj = si;
                    while (sj > 0 and scoredRowBefore(key, cand[sj - 1])) : (sj -= 1) {
                        cand[sj] = cand[sj - 1];
                    }
                    cand[sj] = key;
                }
            } else {
                std.sort.pdq(ScoredRow, cand[0..n_vis], {}, scoredRowLess);
            }
            const take = @min(c.topk, n_vis);
            for (0..take) |slot| {
                c.out[t * c.topk + slot] = @intCast(cand[slot].idx);
            }
        }

        fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
            const c: *@This() = @ptrCast(@alignCast(raw));
            var cand_stack: [2048]ScoredRow = undefined;
            const fallback_alloc = if (builtin.link_libc) std.heap.c_allocator else std.heap.page_allocator;
            const cand_heap = if (c.groups > cand_stack.len)
                fallback_alloc.alloc(ScoredRow, c.groups) catch {
                    c.alloc_failed.store(true, .monotonic);
                    return;
                }
            else
                null;
            defer if (cand_heap) |ch| fallback_alloc.free(ch);
            const cand = if (cand_heap) |ch| ch else cand_stack[0..c.groups];

            const chunk_t: usize = 8;
            while (!c.non_finite.load(.monotonic) and !c.alloc_failed.load(.monotonic)) {
                const t0 = c.next_t.fetchAdd(chunk_t, .monotonic);
                if (t0 >= c.tokens) break;
                const t1 = @min(c.tokens, t0 + chunk_t);
                for (t0..t1) |t| {
                    c.scoreToken(t, cand);
                    if (c.non_finite.load(.monotonic)) return;
                }
            }
        }
    };

    var ctx = IndexerCtx{
        .q_rope = q_rope.out,
        .k_rope = k_rope,
        .tok_weights = tok_weights,
        .out = out,
        .tokens = T,
        .groups = G,
        .ih = ih,
        .id = id,
        .topk = opts.topk,
        .compress_ratio = opts.compress_ratio,
        .next_t = .init(0),
        .non_finite = .init(false),
        .alloc_failed = .init(false),
    };
    const work = T *| G *| ih *| id;
    if (T >= 16 and work >= 1_048_576) {
        const cpus = std.Thread.getCpuCount() catch 4;
        const n_workers = @min(@min(@as(usize, 24), T / 4), cpus);
        if (n_workers > 1) {
            qad_pool.parallelDispatch(n_workers, &ctx, IndexerCtx.dispatch);
        } else {
            IndexerCtx.dispatch(&ctx, 0, 1);
        }
    } else {
        IndexerCtx.dispatch(&ctx, 0, 1);
    }
    if (ctx.alloc_failed.load(.monotonic)) return error.OutOfMemory;
    if (ctx.non_finite.load(.monotonic)) return error.NonFiniteOutput;
    return out;
}

/// Lightning-indexer forward: project query hidden states and compressed KV
/// rows, apply partial interleaved RoPE with the layer's YaRN scaling, score
/// each causally visible compressed row and return the top-k row indices per
/// token (`[tokens, topk]`, `-1` for unused slots).
pub fn indexerSelect(
    allocator: Allocator,
    q_norm: []const f32,
    hidden: []const f32,
    compressed_pre_rope: []const f32,
    wq: []const f32,
    wk: []const f32,
    weights_proj: []const f32,
    k_norm: []const f32,
    opts: IndexerOptions,
) ![]i32 {
    const k_rope = try computeIndexerKeys(allocator, compressed_pre_rope, wk, k_norm, opts);
    defer allocator.free(k_rope);
    return indexerSelectFromKeys(allocator, q_norm, hidden, k_rope, wq, weights_proj, opts);
}

test "indexerSelect parallel 4-head + pdq sort matches scalar insertion reference" {
    const testing = std.testing;
    const allocator = testing.allocator;
    const T: usize = 48;
    const ih: usize = 16;
    const id: usize = 32;
    const rope_dim: usize = 16;
    const H: usize = 32;
    const D: usize = 32;
    const Q: usize = 32;
    const ratio: usize = 2;
    const G: usize = T / ratio;
    const topk: usize = 12;

    var prng = std.Random.DefaultPrng.init(0x1D3E_5E1E);
    const rng = prng.random();

    const q_norm = try allocator.alloc(f32, T * Q);
    defer allocator.free(q_norm);
    const hidden = try allocator.alloc(f32, T * H);
    defer allocator.free(hidden);
    const comp_pre = try allocator.alloc(f32, G * D);
    defer allocator.free(comp_pre);
    const wq = try allocator.alloc(f32, ih * id * Q);
    defer allocator.free(wq);
    const wk = try allocator.alloc(f32, id * D);
    defer allocator.free(wk);
    const wproj = try allocator.alloc(f32, ih * H);
    defer allocator.free(wproj);
    const knorm = try allocator.alloc(f32, id);
    defer allocator.free(knorm);

    for (q_norm) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
    for (hidden) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
    for (comp_pre) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
    for (wq) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    for (wk) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    for (wproj) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    for (knorm) |*v| v.* = 0.8 + rng.float(f32) * 0.4;

    const opts = IndexerOptions{
        .tokens = T,
        .num_heads = ih,
        .head_dim = id,
        .rope_dim = rope_dim,
        .topk = topk,
        .compressed_rows = G,
        .compress_ratio = ratio,
        .hidden_size = H,
        .compressed_dim = D,
        .query_dim = Q,
        .scaling = .{},
    };

    const got = try indexerSelect(allocator, q_norm, hidden, comp_pre, wq, wk, wproj, knorm, opts);
    defer allocator.free(got);

    // Independent scalar reference.
    const tok_w = try denseLinearForward(allocator, hidden, wproj, T, ih, H);
    defer allocator.free(tok_w);
    const q_raw = try denseLinearForward(allocator, q_norm, wq, T, ih * id, Q);
    defer allocator.free(q_raw);
    const pos_t = try buildPositions(allocator, T, 0, 1);
    defer allocator.free(pos_t);
    var q_rf = try ops.ropeForward(allocator, q_raw, .{
        .n_heads = ih,
        .head_dim = id,
        .rope_dim = rope_dim,
        .positions = pos_t,
        .scaling = .{},
    });
    defer q_rf.deinit();
    const k_raw = try denseLinearForward(allocator, comp_pre, wk, G, id, D);
    defer allocator.free(k_raw);
    const k_normed = try allocator.alloc(f32, G * id);
    defer allocator.free(k_normed);
    const id_f: f64 = @floatFromInt(id);
    const eps_f: f64 = @floatCast(opts.rms_eps);
    for (0..G) |g| {
        const row = k_raw[g * id ..][0..id];
        var sq: f64 = 0.0;
        for (row) |v| {
            const vf: f64 = @floatCast(v);
            sq += vf * vf;
        }
        const inv = 1.0 / @sqrt(sq / id_f + eps_f);
        for (0..id) |d| {
            k_normed[g * id + d] = @floatCast(@as(f64, row[d]) * inv * @as(f64, @floatCast(knorm[d])));
        }
    }
    const pos_g = try buildPositions(allocator, G, 0, ratio);
    defer allocator.free(pos_g);
    var k_rf = try ops.ropeForward(allocator, k_normed, .{
        .n_heads = 1,
        .head_dim = id,
        .rope_dim = rope_dim,
        .positions = pos_g,
        .scaling = .{},
    });
    defer k_rf.deinit();

    const cand = try allocator.alloc(ScoredRow, G);
    defer allocator.free(cand);
    const ref_out = try allocator.alloc(i32, T * topk);
    defer allocator.free(ref_out);
    @memset(ref_out, -1);
    for (0..T) |t| {
        var n_vis: usize = 0;
        for (0..G) |g| {
            if ((g + 1) * ratio > t + 1) continue;
            var score: f64 = 0.0;
            for (0..ih) |h| {
                const dot: f64 = @floatCast(dotF32Simd(
                    q_rf.out[(t * ih + h) * id ..][0..id],
                    k_rf.out[g * id ..][0..id],
                ));
                if (dot > 0.0) score += @as(f64, @floatCast(tok_w[t * ih + h])) * dot;
            }
            cand[n_vis] = .{ .idx = g, .score = score };
            n_vis += 1;
        }
        var si: usize = 1;
        while (si < n_vis) : (si += 1) {
            const key = cand[si];
            var sj = si;
            while (sj > 0 and scoredRowBefore(key, cand[sj - 1])) : (sj -= 1) {
                cand[sj] = cand[sj - 1];
            }
            cand[sj] = key;
        }
        const take = @min(topk, n_vis);
        for (0..take) |slot| ref_out[t * topk + slot] = @intCast(cand[slot].idx);
    }
    try testing.expectEqualSlices(i32, ref_out, got);
}
