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
const Allocator = std.mem.Allocator;
const ops = @import("qad_dsv41_ops.zig");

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

/// Lightning-indexer forward: project query hidden states and compressed KV
/// rows, apply partial interleaved RoPE with the layer's YaRN scaling, score
/// each causally visible compressed row and return the top-k row indices per
/// token (`[tokens, topk]`, `-1` for unused slots).
///
/// Real production layout:
/// - `q_norm` is `[tokens, query_dim]` (`q_lora_rank`),
/// - `hidden` is `[tokens, hidden_size]`,
/// - `wq` is `wq_b` `[num_heads * head_dim, query_dim]`,
/// - `wk` is `[head_dim, compressed_dim]`,
/// - `weights_proj` is `[num_heads, hidden_size]`,
/// - `k_norm` is `[head_dim]`.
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
    const T = opts.tokens;
    const ih = opts.num_heads;
    const id = opts.head_dim;
    const H = opts.hidden_size;
    const D = opts.compressed_dim;
    const G = opts.compressed_rows;
    const Q = opts.query_dim;
    if (T == 0 or ih == 0 or id == 0 or H == 0 or D == 0 or Q == 0) return error.InvalidShape;
    if (opts.rope_dim == 0 or opts.rope_dim % 2 != 0 or opts.rope_dim > id) return error.InvalidShape;
    if (opts.compress_ratio == 0) return error.InvalidConfig;
    if (!std.math.isFinite(opts.rms_eps) or opts.rms_eps <= 0.0) return error.InvalidConfig;
    if (q_norm.len != T * Q) return error.InvalidShape;
    if (hidden.len != T * H) return error.InvalidShape;
    if (compressed_pre_rope.len != G * D) return error.InvalidShape;
    if (wq.len != ih * id * Q) return error.InvalidShape;
    if (wk.len != id * D) return error.InvalidShape;
    if (weights_proj.len != ih * H) return error.InvalidShape;
    if (k_norm.len != id) return error.InvalidShape;

    const out = try allocator.alloc(i32, T * opts.topk);
    @memset(out, -1);
    if (opts.topk == 0) return out;
    if (G == 0) return out;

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

    // Shared indexer key projection + key RMSNorm + RoPE at group positions.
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
    defer k_rope.deinit();

    const cand = try allocator.alloc(ScoredRow, G);
    defer allocator.free(cand);

    for (0..T) |t| {
        var n_vis: usize = 0;
        for (0..G) |g| {
            const need = (g + 1) * opts.compress_ratio;
            if (need > t + 1) continue;
            var score: f64 = 0.0;
            for (0..ih) |h| {
                const q_off = (t * ih + h) * id;
                const k_off = g * id;
                var dot: f64 = 0.0;
                for (0..id) |d| {
                    dot += @as(f64, @floatCast(q_rope.out[q_off + d])) *
                        @as(f64, @floatCast(k_rope.out[k_off + d]));
                }
                if (dot > 0.0) {
                    score += @as(f64, @floatCast(tok_weights[t * ih + h])) * dot;
                }
            }
            if (!std.math.isFinite(score)) return error.NonFiniteOutput;
            cand[n_vis] = .{ .idx = g, .score = score };
            n_vis += 1;
        }
        // Deterministic insertion sort (small compressed row counts in QAD
        // synthetic passes; avoids depending on a specific std sort API).
        var si: usize = 1;
        while (si < n_vis) : (si += 1) {
            const key = cand[si];
            var sj = si;
            while (sj > 0 and scoredRowBefore(key, cand[sj - 1])) : (sj -= 1) {
                cand[sj] = cand[sj - 1];
            }
            cand[sj] = key;
        }
        const take = @min(opts.topk, n_vis);
        for (0..take) |slot| {
            out[t * opts.topk + slot] = @intCast(cand[slot].idx);
        }
    }
    return out;
}
