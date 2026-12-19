// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Native Zig port of the HI4 calibration path (`hi2/hi4.py`, `hi2/calib.py`,
//! `hi2/hessian.py`, and the calibration-window loader used by `hi4_export.py`).
//!
//! Covers:
//!   - calibration token windows from `.txt`/`.jsonl`/`.json` sources (tokenizer
//!     supplied as a callback; no Python/torch runtime);
//!   - per-layer input Hessian accumulation from real calibration activation
//!     rows (`sum x x^T`, mean, and the rotated Hessian `T^T H T`);
//!   - damped Cholesky inverse factor with the v6 damping ladder;
//!   - GPTQ act-order block permutation and block act-order aware HI4
//!     quantization (delegating codec math to the shared `hi4.zig` port);
//!   - Hessian-weighted HI4 group-scale search with LWC clips and E4M3 QAD
//!     neighbour scales;
//!   - closed-form QAD row-scale refinement for a quantized HI4 tensor, with
//!     optional calibration-Hessian weighting and escape-row/column handling;
//!   - HI4 linear eligibility filtering using the shared v6 rules.
//!
//! Public entrypoints use plain slices and explicit dimensions; no codec math
//! is duplicated here. Calibrated quantization consumes the activation rows
//! supplied by the caller and never fabricates or ignores a Hessian.
//!
//! Module gate (the `hi4.zig` codec port imports shared named modules):
//!   zig test --dep kir_compute --dep safetensors_write --dep safetensors_shards \
//!     -Mroot=src/quantizer/port/hi4_calib.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Msafetensors_write=src/loader/safetensors_write.zig \
//!     --dep safetensors_write \
//!     -Msafetensors_shards=src/loader/safetensors_shards.zig

const std = @import("std");
const hi4 = @import("hi4.zig");
const calib = @import("calib.zig");
const accel = @import("hi4_calib_accel.zig");

const HASH_MUL: u32 = 2654435761;
const MAX_WINDOW_CHUNK_BYTES: usize = 200_000;
const DEFAULT_HESSIAN_CHUNK: usize = 4096;
const MIN_ROW_SCALE: f32 = 1e-6;
const F16_MAX: f64 = 65504.0;

// ---------------------------------------------------------------------------
// 128-wide f64 rotation (rot_1d) and Hessian transform
// ---------------------------------------------------------------------------

fn colSignF64(seed: u32, idx: u32) f64 {
    const h: u32 = (seed ^ idx) *% HASH_MUL;
    return if ((h >> 31) != 0) -1.0 else 1.0;
}

fn fwht128InPlaceF64(block: []f64) void {
    std.debug.assert(block.len == hi4.HI4_ROT);
    var n: usize = 1;
    while (n < hi4.HI4_ROT) : (n *= 2) {
        var i: usize = 0;
        while (i < hi4.HI4_ROT) : (i += 2 * n) {
            for (0..n) |j| {
                const a = block[i + j];
                const b = block[i + n + j];
                block[i + j] = a + b;
                block[i + n + j] = a - b;
            }
        }
    }
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(hi4.HI4_ROT)));
    for (block) |*v| v.* *= scale;
}

/// Forward `rot_1d` on one f64 row: column signs then normalized FWHT-128 on
/// each 128-wide block (`W~ = W D_R H`).
pub fn rotateRowF64InPlace(row: []f64, col_seed: u32, col_off: u32) !void {
    if (row.len % hi4.HI4_ROT != 0) return error.InvalidRotationLength;
    var base: usize = 0;
    while (base < row.len) : (base += hi4.HI4_ROT) {
        const block = row[base..][0..hi4.HI4_ROT];
        for (block, 0..) |*v, j| {
            const idx: u32 = col_off +% @as(u32, @intCast(base + j));
            v.* *= colSignF64(col_seed, idx);
        }
        fwht128InPlaceF64(block);
    }
}

/// Port of `transform_sigma_v5(sigma, None, rot_in=128)` in f64:
/// `H_rot = 0.5 * (T^T H T + (T^T H T)^T)` with `T = D_R H_128`.
pub fn rotateHessianF64(
    allocator: std.mem.Allocator,
    h: []const f64,
    cols: usize,
    col_seed: u32,
    col_off: u32,
) ![]f64 {
    if (cols == 0 or cols % hi4.HI4_ROT != 0) return error.InvalidRotationLength;
    const elems = std.math.mul(usize, cols, cols) catch return error.InvalidHessianShape;
    if (h.len != elems) return error.InvalidHessianShape;

    const t0 = accel.nowNs();
    if (try accel.rotateHessianF64(allocator, h, cols, col_seed, col_off)) |gpu_out| {
        if (accel.traceEnabled()) {
            var trace: f64 = 0.0;
            for (0..cols) |i| trace += gpu_out[i * cols + i];
            std.debug.print(
                "hi4-hessian-rotate cols={d} backend={s} ms={d:.2} trace={d:.6}\n",
                .{ cols, accel.backendInfo(), accel.elapsedMs(t0), trace },
            );
        }
        return gpu_out;
    }

    const out = try allocator.alloc(f64, elems);
    errdefer allocator.free(out);
    @memcpy(out, h);

    // s <- s T (row-wise right multiplication).
    for (0..cols) |r| {
        try rotateRowF64InPlace(out[r * cols ..][0..cols], col_seed, col_off);
    }

    // s <- T^T s: rotate each column as a row vector.
    const col_buf = try allocator.alloc(f64, cols);
    defer allocator.free(col_buf);
    for (0..cols) |c| {
        for (0..cols) |r| col_buf[r] = out[r * cols + c];
        try rotateRowF64InPlace(col_buf, col_seed, col_off);
        for (0..cols) |r| out[r * cols + c] = col_buf[r];
    }

    // Symmetrize as in the Python reference.
    for (0..cols) |i| {
        for (i + 1..cols) |j| {
            const sym = 0.5 * (out[i * cols + j] + out[j * cols + i]);
            out[i * cols + j] = sym;
            out[j * cols + i] = sym;
        }
    }
    return out;
}

/// Rotate row-major `[rows, cols]` f32 weights into the HI4 rotated domain in
/// f64 (`W_rot = rot_1d(W)`), used by QAD scale refinement.
pub fn rotateWeightsF64(
    allocator: std.mem.Allocator,
    w: []const f32,
    rows: usize,
    cols: usize,
    col_seed: u32,
    col_off: u32,
) ![]f64 {
    if (rows == 0 or cols == 0) return error.InvalidWeightShape;
    const elems = std.math.mul(usize, rows, cols) catch return error.InvalidWeightShape;
    if (w.len != elems) return error.InvalidWeightShape;
    if (cols % hi4.HI4_ROT != 0) return error.InvalidRotationLength;
    const out = try allocator.alloc(f64, elems);
    errdefer allocator.free(out);
    for (w, 0..) |v, i| out[i] = @floatCast(v);
    for (0..rows) |r| {
        try rotateRowF64InPlace(out[r * cols ..][0..cols], col_seed, col_off);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Calibration sample windows
// ---------------------------------------------------------------------------

pub const CalibrationWindows = struct {
    allocator: std.mem.Allocator,
    tokens: []u32,
    n_seq: usize,
    seq_len: usize,

    pub fn deinit(self: *CalibrationWindows) void {
        self.allocator.free(self.tokens);
        self.* = undefined;
    }

    pub fn tokenCount(self: *const CalibrationWindows) usize {
        return self.tokens.len;
    }

    pub fn window(self: *const CalibrationWindows, index: usize) ![]const u32 {
        if (index >= self.n_seq) return error.InvalidCalibrationWindowIndex;
        const start = index * self.seq_len;
        return self.tokens[start .. start + self.seq_len];
    }

    pub fn rows(self: *const CalibrationWindows) usize {
        return self.n_seq;
    }
};

fn windowShapeNeed(n_seq: usize, seq_len: usize) !usize {
    if (n_seq == 0 or seq_len == 0) return error.InvalidCalibrationWindowShape;
    return std.math.mul(usize, n_seq, seq_len) catch
        error.InvalidCalibrationWindowShape;
}

/// Reshape the first `n_seq * seq_len` calibration tokens into `[n_seq, seq_len]`
/// windows, matching `streaming_common._load_token_windows` (truncating any
/// trailing tokens beyond the requested budget).
pub fn calibrationWindowsFromTokens(
    allocator: std.mem.Allocator,
    tokens: []const u32,
    n_seq: usize,
    seq_len: usize,
) !CalibrationWindows {
    const need = try windowShapeNeed(n_seq, seq_len);
    if (tokens.len == 0) return error.EmptyCalibrationCorpus;
    if (tokens.len < need) return error.CalibrationTooShort;
    const out = try allocator.alloc(u32, need);
    errdefer allocator.free(out);
    @memcpy(out, tokens[0..need]);
    return .{
        .allocator = allocator,
        .tokens = out,
        .n_seq = n_seq,
        .seq_len = seq_len,
    };
}

/// Validate and flatten pre-sliced calibration windows. Empty rows, ragged or
/// odd-sized windows (length != `seq_len`), and short row counts are explicit
/// errors.
pub fn calibrationWindowsFromRows(
    allocator: std.mem.Allocator,
    rows: []const []const u32,
    n_seq: usize,
    seq_len: usize,
) !CalibrationWindows {
    const need = try windowShapeNeed(n_seq, seq_len);
    if (rows.len == 0) return error.EmptyCalibrationWindows;
    if (rows.len < n_seq) return error.CalibrationTooShort;
    for (rows[0..n_seq]) |row| {
        if (row.len == 0) return error.EmptyCalibrationWindow;
        if (row.len != seq_len) return error.CalibrationWindowLengthMismatch;
    }
    const out = try allocator.alloc(u32, need);
    errdefer allocator.free(out);
    for (rows[0..n_seq], 0..) |row, i| {
        @memcpy(out[i * seq_len ..][0..seq_len], row);
    }
    return .{
        .allocator = allocator,
        .tokens = out,
        .n_seq = n_seq,
        .seq_len = seq_len,
    };
}

pub const TokenizeFn = *const fn (
    ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
    text: []const u8,
) anyerror![]u32;

pub const Tokenizer = struct {
    ctx: ?*anyopaque = null,
    func: TokenizeFn,
};

const WindowScanCtx = struct {
    allocator: std.mem.Allocator,
    tokenizer: Tokenizer,
    tokens: *std.ArrayList(u32),
    need: usize,

    fn appendIds(self: *WindowScanCtx, ids: []const u32) !void {
        const remaining = self.need - self.tokens.items.len;
        if (remaining == 0) return error.CalibrationScanDone;
        const take = @min(ids.len, remaining);
        if (take != 0) try self.tokens.appendSlice(self.allocator, ids[0..take]);
        if (self.tokens.items.len >= self.need) return error.CalibrationScanDone;
    }

    fn tokenizeWhole(self: *WindowScanCtx, text: []const u8) !void {
        if (text.len == 0) return;
        const ids = try self.tokenizer.func(self.tokenizer.ctx, self.allocator, text);
        defer self.allocator.free(ids);
        try self.appendIds(ids);
    }

    fn visitDocument(ctx_ptr: ?*anyopaque, text: []const u8) anyerror!void {
        const self: *WindowScanCtx = @ptrCast(@alignCast(ctx_ptr.?));
        if (self.tokens.items.len >= self.need) return error.CalibrationScanDone;
        var start: usize = 0;
        while (start < text.len) {
            if (self.tokens.items.len >= self.need) return error.CalibrationScanDone;
            const take_len = @min(MAX_WINDOW_CHUNK_BYTES, text.len - start);
            const piece = text[start .. start + take_len];
            const ids = try self.tokenizer.func(self.tokenizer.ctx, self.allocator, piece);
            defer self.allocator.free(ids);
            try self.appendIds(ids);
            start += take_len;
        }
    }
};

/// Load calibration windows from `.txt` / `.jsonl` / `.json` sources using a
/// caller-supplied tokenizer (the Zig replacement for `load_tokenizer`).
///
/// `.jsonl`/`.json` documents are tokenized in bounded 200k-byte slices; plain
/// text is tokenized whole, matching `_load_token_windows`. Empty or short
/// corpora produce explicit errors.
pub fn loadCalibrationWindowsFromFiles(
    allocator: std.mem.Allocator,
    io: std.Io,
    paths: []const []const u8,
    tokenizer: Tokenizer,
    n_seq: usize,
    seq_len: usize,
) !CalibrationWindows {
    const need = try windowShapeNeed(n_seq, seq_len);
    if (paths.len == 0) return error.EmptyCalibrationCorpus;
    var tokens = std.ArrayList(u32).empty;
    errdefer tokens.deinit(allocator);

    for (paths) |path| {
        if (tokens.items.len >= need) break;
        const content = try std.Io.Dir.cwd().readFileAlloc(
            io,
            path,
            allocator,
            .limited(1 << 31),
        );
        defer allocator.free(content);
        const suffix = calib.pathSuffix(path);
        if (std.mem.eql(u8, suffix, ".jsonl") or std.mem.eql(u8, suffix, ".json")) {
            var scan = WindowScanCtx{
                .allocator = allocator,
                .tokenizer = tokenizer,
                .tokens = &tokens,
                .need = need,
            };
            calib.forEachDocument(
                allocator,
                suffix,
                content,
                null,
                &scan,
                WindowScanCtx.visitDocument,
            ) catch |err| switch (err) {
                error.CalibrationScanDone => {},
                else => return err,
            };
        } else {
            var scan = WindowScanCtx{
                .allocator = allocator,
                .tokenizer = tokenizer,
                .tokens = &tokens,
                .need = need,
            };
            scan.tokenizeWhole(content) catch |err| switch (err) {
                error.CalibrationScanDone => {},
                else => return err,
            };
        }
    }

    if (tokens.items.len == 0) return error.EmptyCalibrationCorpus;
    if (tokens.items.len < need) return error.CalibrationTooShort;
    const owned = try tokens.toOwnedSlice(allocator);
    return .{
        .allocator = allocator,
        .tokens = owned,
        .n_seq = n_seq,
        .seq_len = seq_len,
    };
}

/// HI2 v4.1+/v5/v6.2 calibration budget validation for the token count held by
/// these windows (`calib.validateCalibBudget`).
pub fn validateWindowsBudget(
    windows: *const CalibrationWindows,
    is_moe: bool,
    allow_short_calib: bool,
    qad: bool,
) !usize {
    return calib.validateCalibBudget(
        windows.tokenCount(),
        is_moe,
        allow_short_calib,
        qad,
    );
}

// ---------------------------------------------------------------------------
// Per-layer input Hessian accumulation
// ---------------------------------------------------------------------------

/// Full input second moment `sum x x^T` of one linear layer, accumulated from
/// real calibration activation rows. Stored in f64 via `calib.HessianStats`.
pub const LayerHessian = struct {
    allocator: std.mem.Allocator,
    cols: usize,
    stats: calib.HessianStats,

    pub fn init(allocator: std.mem.Allocator, cols: usize) !LayerHessian {
        if (cols == 0) return error.InvalidHessianShape;
        const stats = try calib.HessianStats.init(allocator, cols);
        return .{ .allocator = allocator, .cols = cols, .stats = stats };
    }

    pub fn deinit(self: *LayerHessian) void {
        self.stats.deinit(self.allocator);
        self.* = undefined;
    }

    /// Accumulate row-major `[n_rows, cols]` activation rows. Empty batches,
    /// wrong shapes, and non-finite values are explicit errors.
    pub fn accumulate(
        self: *LayerHessian,
        activations: []const f32,
        n_rows: usize,
    ) !void {
        if (n_rows == 0) return error.EmptyCalibrationActivations;
        const need = std.math.mul(usize, n_rows, self.cols) catch
            return error.InvalidActivationShape;
        if (activations.len != need) return error.InvalidActivationShape;
        for (activations) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteCalibrationActivations;
        }
        try self.stats.updateF32(activations, n_rows, DEFAULT_HESSIAN_CHUNK);
    }

    /// Accumulate row-major `[n_rows, cols]` f16 activation rows.
    pub fn accumulateF16(
        self: *LayerHessian,
        activations: []const f16,
        n_rows: usize,
    ) !void {
        if (n_rows == 0) return error.EmptyCalibrationActivations;
        const need = std.math.mul(usize, n_rows, self.cols) catch
            return error.InvalidActivationShape;
        if (activations.len != need) return error.InvalidActivationShape;
        for (activations) |v| {
            if (!std.math.isFinite(@as(f32, @floatCast(v)))) {
                return error.NonFiniteCalibrationActivations;
            }
        }
        try self.stats.updateF16(activations, n_rows, DEFAULT_HESSIAN_CHUNK);
    }

    pub fn merge(self: *LayerHessian, other: *const LayerHessian) !void {
        if (other.cols != self.cols) return error.InvalidHessianShape;
        try self.stats.merge(&other.stats);
    }

    pub fn sampleCount(self: *const LayerHessian) usize {
        return self.stats.n;
    }

    /// Raw accumulated `sum x x^T` (not divided by sample count).
    pub fn sumSlice(self: *const LayerHessian) []const f64 {
        return self.stats.sum;
    }

    /// Mean Hessian `sum x x^T / n` as an owned `[cols, cols]` f64 matrix.
    pub fn meanHessianAlloc(
        self: *const LayerHessian,
        allocator: std.mem.Allocator,
    ) ![]f64 {
        if (self.stats.n == 0) return error.EmptyCalibrationActivations;
        const elems = std.math.mul(usize, self.cols, self.cols) catch
            return error.InvalidHessianShape;
        const out = try allocator.alloc(f64, elems);
        errdefer allocator.free(out);
        try self.stats.meanInto(out);
        return out;
    }

    /// Mean Hessian rotated into the HI4 weight/activation basis (`T^T H T`).
    pub fn rotatedHessianAlloc(
        self: *const LayerHessian,
        allocator: std.mem.Allocator,
        col_seed: u32,
        col_off: u32,
    ) ![]f64 {
        const mean = try self.meanHessianAlloc(allocator);
        defer allocator.free(mean);
        return rotateHessianF64(allocator, mean, self.cols, col_seed, col_off);
    }
};

/// Owned per-layer Hessian table keyed by layer/tensor name.
pub const LayerHessianTable = struct {
    allocator: std.mem.Allocator,
    map: std.StringHashMapUnmanaged(LayerHessian) = .empty,

    pub fn init(allocator: std.mem.Allocator) LayerHessianTable {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *LayerHessianTable) void {
        var it = self.map.iterator();
        while (it.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit();
        }
        self.map.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn accumulate(
        self: *LayerHessianTable,
        layer: []const u8,
        activations: []const f32,
        n_rows: usize,
        cols: usize,
    ) !void {
        if (layer.len == 0) return error.InvalidLayerName;
        if (cols == 0) return error.InvalidHessianShape;
        if (self.map.getPtr(layer)) |existing| {
            if (existing.cols != cols) return error.InvalidHessianShape;
            return existing.accumulate(activations, n_rows);
        }
        const key = try self.allocator.dupe(u8, layer);
        errdefer self.allocator.free(key);
        var hessian = try LayerHessian.init(self.allocator, cols);
        errdefer hessian.deinit();
        try hessian.accumulate(activations, n_rows);
        try self.map.put(self.allocator, key, hessian);
    }

    pub fn get(
        self: *LayerHessianTable,
        layer: []const u8,
    ) ?*LayerHessian {
        return self.map.getPtr(layer);
    }

    pub fn count(self: *const LayerHessianTable) usize {
        return self.map.count();
    }
};

/// Convenience helper: accumulate activations and return the rotated mean
/// Hessian (`T^T H T`) in one call.
pub fn rotatedHessianFromActivations(
    allocator: std.mem.Allocator,
    activations: []const f32,
    n_rows: usize,
    cols: usize,
    col_seed: u32,
    col_off: u32,
) ![]f64 {
    var hs = try LayerHessian.init(allocator, cols);
    defer hs.deinit();
    try hs.accumulate(activations, n_rows);
    return hs.rotatedHessianAlloc(allocator, col_seed, col_off);
}

// ---------------------------------------------------------------------------
// Damping / Cholesky inverse factor (hi4.py prepare_hessian_inv_v6 path)
// ---------------------------------------------------------------------------

/// Upper Cholesky factor `U` of the damped inverse Hessian
/// `(H + damp_frac * mult * mean(diag(H)) I)^-1`, trying the v6 damping
/// ladder `(1, 2, 5, 10, 50, 200)` until the factorisation succeeds.
pub fn prepareHessianInverse(
    allocator: std.mem.Allocator,
    h_rot: []const f64,
    cols: usize,
    damp_frac: f64,
) ![]f64 {
    if (cols == 0 or h_rot.len != cols * cols) return error.InvalidHessianShape;
    if (!std.math.isFinite(damp_frac) or damp_frac < 0.0) return error.InvalidDamping;
    return accel.prepareHessianInverse(allocator, h_rot, cols, damp_frac);
}

// ---------------------------------------------------------------------------
// Group-scale search with Hessian weighting + QAD neighbour scales
// ---------------------------------------------------------------------------

/// `_group_cost`: `sum err^2` or `err^T hgg err` when a group Hessian block is
/// provided.
pub fn groupWeightedCost(err: []const f64, hgg: ?[]const f64) !f64 {
    if (err.len == 0) return 0.0;
    if (hgg) |h| {
        const elems = std.math.mul(usize, err.len, err.len) catch
            return error.InvalidHessianShape;
        if (h.len != elems) return error.InvalidHessianShape;
        var total: f64 = 0.0;
        for (0..err.len) |g| {
            var inner: f64 = 0.0;
            for (0..err.len) |j| inner += h[g * err.len + j] * err[j];
            total += err[g] * inner;
        }
        return total;
    }
    var total: f64 = 0.0;
    for (err) |e| total += e * e;
    return total;
}

/// Port of `hi4._search_scale`: choose one row's group scale from clip
/// candidates (`amax / c`) plus E4M3 QAD neighbours (`s8 * 1.125`, `s8 * 0.875`)
/// minimizing the Hessian-weighted group error. Returns the selected E4M3-rounded
/// f32 scale and writes the clamped int4 codes into `out_q`.
pub fn searchGroupScale(
    blk: []const f64,
    hgg: ?[]const f64,
    qmin: i32,
    qmax: i32,
    clips: []const f64,
    qad: bool,
    out_q: []i8,
) !f32 {
    return hi4.searchScaleRow(blk, hgg, qmin, qmax, clips, qad, out_q);
}

// ---------------------------------------------------------------------------
// GPTQ act-order and HI4 quantization entrypoints
// ---------------------------------------------------------------------------

const ScoredBlock = struct {
    score: f64,
    index: usize,
};

fn lessBlockDesc(_: void, a: ScoredBlock, b: ScoredBlock) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.index < b.index;
}

/// Block act-order column permutation from `quantize_matrix_hi4`:
/// groups of `group` columns sorted by descending mean Hessian diagonal.
pub fn blockActOrderPermutation(
    allocator: std.mem.Allocator,
    h: []const f64,
    cols: usize,
    group: usize,
) ![]usize {
    if (cols == 0 or group == 0 or cols % group != 0) {
        return error.InvalidHessianShape;
    }
    const elems = std.math.mul(usize, cols, cols) catch
        return error.InvalidHessianShape;
    if (h.len != elems) return error.InvalidHessianShape;
    const ng = cols / group;
    const ranked = try allocator.alloc(ScoredBlock, ng);
    defer allocator.free(ranked);
    const group_f: f64 = @floatFromInt(group);
    for (0..ng) |g| {
        var sum: f64 = 0.0;
        for (0..group) |j| {
            const idx = g * group + j;
            sum += h[idx * cols + idx];
        }
        ranked[g] = .{ .score = sum / group_f, .index = g };
    }
    std.mem.sort(ScoredBlock, ranked, {}, lessBlockDesc);
    const col_perm = try allocator.alloc(usize, cols);
    errdefer allocator.free(col_perm);
    for (0..ng) |g| {
        const source_group = ranked[g].index;
        for (0..group) |j| {
            col_perm[g * group + j] = source_group * group + j;
        }
    }
    return col_perm;
}

pub const QuantizeOptions = struct {
    group: usize = hi4.HI4_GROUP,
    gptq: bool = true,
    lwc: bool = true,
    qad: bool = true,
    /// Apply closed-form QAD row-scale refinement after encoding (codes and
    /// group scales stay frozen). Off by default to preserve exact
    /// `quantize_matrix_hi4` parity.
    qad_refine_scales: bool = false,
    damp: f64 = 0.01,
    col_seed: u32 = hi4.HI4_SEED_COL,
    col_off: u32 = 0,
    act_order: bool = true,
    escape_rows: i64 = 0,
    escape_cols: i64 = 0,
};

fn toHi4Options(options: QuantizeOptions) hi4.QuantizeMatrixOptions {
    return .{
        .group = options.group,
        .gptq = options.gptq,
        .lwc = options.lwc,
        .qad = options.qad,
        .damp = options.damp,
        .col_seed = options.col_seed,
        .col_off = options.col_off,
        .act_order = options.act_order and options.gptq,
        .escape_rows = options.escape_rows,
        .escape_cols = options.escape_cols,
    };
}

fn validateWeightInput(w: []const f32, rows: usize, cols: usize) !void {
    if (rows == 0 or cols == 0) return error.InvalidWeightShape;
    const elems = std.math.mul(usize, rows, cols) catch
        return error.InvalidWeightShape;
    if (w.len != elems) return error.InvalidWeightShape;
    for (w) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteWeights;
    }
}

fn refineHi4TensorRowScales(
    allocator: std.mem.Allocator,
    tensor: *hi4.Hi4Tensor,
    w: []const f32,
    rows: usize,
    cols: usize,
    h_rot: ?[]const f64,
    options: QuantizeOptions,
) !void {
    const w_rot = try rotateWeightsF64(
        allocator,
        w,
        rows,
        cols,
        options.col_seed,
        options.col_off,
    );
    defer allocator.free(w_rot);
    const refined = try allocator.alloc(f16, rows);
    errdefer allocator.free(refined);
    _ = try qadRefineHi4RowScales(allocator, tensor, w_rot, h_rot, refined);
    const old = tensor.row_scale;
    tensor.row_scale = refined;
    allocator.free(old);
}

/// RTN-only HI4 baseline (`h_rot = null`, no GPTQ/act-order). LWC and QAD
/// group-scale search flags are preserved from `options`.
pub fn quantizeMatrixRtn(
    allocator: std.mem.Allocator,
    w: []const f32,
    rows: usize,
    cols: usize,
    options: QuantizeOptions,
) !hi4.Hi4Tensor {
    try validateWeightInput(w, rows, cols);
    const w_view = try hi4.F32View.init(w, rows, cols);
    var hi4_opts = toHi4Options(options);
    hi4_opts.gptq = false;
    hi4_opts.act_order = false;
    var tensor = try hi4.quantizeMatrixHi4(allocator, w_view, null, hi4_opts);
    errdefer tensor.deinit(allocator);
    if (options.qad_refine_scales) {
        try refineHi4TensorRowScales(
            allocator,
            &tensor,
            w,
            rows,
            cols,
            null,
            options,
        );
    }
    return tensor;
}

/// Quantize `[rows, cols]` weights with a caller-provided rotated input
/// Hessian `[cols, cols]` (`T^T H T`). Mirrors `quantize_matrix_hi4(w, h_rot)`.
pub fn quantizeMatrixWithHessian(
    allocator: std.mem.Allocator,
    w: []const f32,
    rows: usize,
    cols: usize,
    h_rot: []const f64,
    options: QuantizeOptions,
) !hi4.Hi4Tensor {
    try validateWeightInput(w, rows, cols);
    const hess_elems = std.math.mul(usize, cols, cols) catch
        return error.InvalidHessianShape;
    if (h_rot.len != hess_elems) return error.InvalidHessianShape;
    for (h_rot) |v| {
        if (!std.math.isFinite(v)) return error.InvalidHessianShape;
    }
    var timings = accel.Timings{};
    const can_accel = options.gptq and
        options.escape_rows <= 0 and options.escape_cols <= 0 and
        cols % hi4.HI4_ROT == 0 and cols % options.group == 0 and
        (try accel.shouldUseForQuantize(cols));
    var tensor = if (can_accel) blk: {
        const gpu_opts = accel.QuantizeOptions{
            .group = options.group,
            .gptq = true,
            .lwc = options.lwc,
            .qad = options.qad,
            .damp = options.damp,
            .col_seed = options.col_seed,
            .col_off = options.col_off,
            .act_order = options.act_order,
        };
        break :blk try accel.quantizeMatrixWithHessian(
            allocator,
            w,
            rows,
            cols,
            h_rot,
            gpu_opts,
            &timings,
        );
    } else blk: {
        const w_view = try hi4.F32View.init(w, rows, cols);
        const h_view = try hi4.F64View.init(h_rot, cols, cols);
        break :blk try hi4.quantizeMatrixHi4(
            allocator,
            w_view,
            .{ .f64 = h_view },
            toHi4Options(options),
        );
    };
    errdefer tensor.deinit(allocator);
    if (options.qad_refine_scales) {
        try refineHi4TensorRowScales(
            allocator,
            &tensor,
            w,
            rows,
            cols,
            h_rot,
            options,
        );
        const qms = accel.takeLastQadMs();
        if (qms != 0.0) timings.qad_ms = qms;
    }
    if (accel.traceEnabled()) {
        var trace: f64 = 0.0;
        for (0..cols) |i| trace += h_rot[i * cols + i];
        std.debug.print(
            "hi4-layer rows={d} cols={d} backend={s} trace={d:.6} rotate_w_ms={d:.2} inverse_ms={d:.2} gptq_ms={d:.2} qad_ms={d:.2} total_ms={d:.2}\n",
            .{
                rows,
                cols,
                if (can_accel) accel.backendInfo() else "cpu",
                trace,
                timings.weight_rotate_ms,
                timings.inverse_ms,
                timings.gptq_ms,
                timings.qad_ms,
                timings.total_ms + timings.qad_ms,
            },
        );
    }
    return tensor;
}

/// Calibrated HI4 quantization: accumulate the real activation Hessian
/// `H = X^T X / n` from row-major `[n_samples, cols]` activations, rotate it
/// into the HI4 basis (`T^T H T`), and quantize with Hessian-weighted group
/// scale search + GPTQ act-order. Empty or malformed activations are errors;
/// the Hessian is never fabricated, randomized, or ignored.
pub fn quantizeMatrixCalibrated(
    allocator: std.mem.Allocator,
    w: []const f32,
    rows: usize,
    cols: usize,
    activations: []const f32,
    n_samples: usize,
    options: QuantizeOptions,
) !hi4.Hi4Tensor {
    try validateWeightInput(w, rows, cols);
    if (n_samples == 0) return error.EmptyCalibrationActivations;
    const act_elems = std.math.mul(usize, n_samples, cols) catch
        return error.InvalidActivationShape;
    if (activations.len != act_elems) return error.InvalidActivationShape;

    var hessian = try LayerHessian.init(allocator, cols);
    defer hessian.deinit();
    try hessian.accumulate(activations, n_samples);
    const h_rot = try hessian.rotatedHessianAlloc(
        allocator,
        options.col_seed,
        options.col_off,
    );
    defer allocator.free(h_rot);
    return quantizeMatrixWithHessian(
        allocator,
        w,
        rows,
        cols,
        h_rot,
        options,
    );
}

// ---------------------------------------------------------------------------
// Closed-form QAD row-scale refinement
// ---------------------------------------------------------------------------

pub const QadRefineStats = struct {
    rows: usize = 0,
    improved_rows: usize = 0,
    before_cost: f64 = 0.0,
    after_cost: f64 = 0.0,
};

/// Closed-form QAD row-scale polish for an HI4 tensor with frozen codes and
/// group scales. `w_rot` is the rotated original weight matrix (`rot_1d(W)` in
/// actual weight units). With `h_rot != null`, each row scale minimizes the
/// calibration-weighted error `e_r^T H_rot e_r`; otherwise it minimizes weight
/// MSE. Escape rows use their A8 codes, and non-escaped rows exclude escaped
/// columns from the scale-dependent reconstruction (their fixed escape
/// contribution is kept as the offset). A row keeps its old f16 scale unless
/// the new positive finite scale strictly lowers its cost.
pub fn qadRefineHi4RowScales(
    allocator: std.mem.Allocator,
    tensor: *const hi4.Hi4Tensor,
    w_rot: []const f64,
    h_rot: ?[]const f64,
    out_row_scale: []f16,
) !QadRefineStats {
    try tensor.validate();
    const rows = tensor.rows;
    const cols = tensor.cols;
    const group = tensor.group;
    const ng = cols / group;
    if (w_rot.len != rows * cols) return error.InvalidWeightShape;
    if (out_row_scale.len != rows) return error.InvalidQadOutputShape;
    if (h_rot) |h| {
        if (h.len != cols * cols) return error.InvalidHessianShape;
    }

    const codes = try allocator.alloc(i8, rows * cols);
    defer allocator.free(codes);
    try hi4.unpackInt4(
        try hi4.U32View.init(tensor.weight, rows, cols / 8),
        try hi4.I8Mut.init(codes, rows, cols),
    );

    const esc_row_index = try allocator.alloc(isize, rows);
    defer allocator.free(esc_row_index);
    @memset(esc_row_index, -1);
    for (tensor.esc_rows, 0..) |raw, ei| {
        if (raw < 0) return error.InvalidHi4EscapeIndex;
        const r: usize = @intCast(raw);
        if (r >= rows) return error.InvalidHi4EscapeIndex;
        esc_row_index[r] = @intCast(ei);
    }

    const n_ec = tensor.esc_cols.len;
    const esc_col_index = try allocator.alloc(isize, cols);
    defer allocator.free(esc_col_index);
    @memset(esc_col_index, -1);
    for (tensor.esc_cols, 0..) |raw, ei| {
        if (raw < 0) return error.InvalidHi4EscapeIndex;
        const c: usize = @intCast(raw);
        if (c >= cols) return error.InvalidHi4EscapeIndex;
        esc_col_index[c] = @intCast(ei);
    }

    if (h_rot) |h| {
        if (tensor.esc_rows.len == 0 and tensor.esc_cols.len == 0 and
            try accel.shouldUseForRotation(cols))
        {
            var timings = accel.Timings{};
            if (try accel.qadRefineRowScales(
                allocator,
                codes,
                tensor,
                w_rot,
                h,
                out_row_scale,
                &timings,
            )) |st| {
                return .{
                    .rows = st.rows,
                    .improved_rows = st.improved_rows,
                    .before_cost = st.before_cost,
                    .after_cost = st.after_cost,
                };
            }
        }
    }

    const u = try allocator.alloc(f64, cols);
    defer allocator.free(u);
    const base = try allocator.alloc(f64, cols);
    defer allocator.free(base);
    const group_scale = try allocator.alloc(f64, ng);
    defer allocator.free(group_scale);

    var stats = QadRefineStats{ .rows = rows };
    for (0..rows) |r| {
        for (0..ng) |g| {
            group_scale[g] = @floatCast(hi4.e4m3ToF32(tensor.group_scale[r * ng + g]));
        }
        const w_row = w_rot[r * cols ..][0..cols];
        if (esc_row_index[r] >= 0) {
            const ei: usize = @intCast(esc_row_index[r]);
            const esc_row = tensor.esc_weight8[ei * cols ..][0..cols];
            for (0..cols) |c| {
                const qv: f64 = @floatFromInt(esc_row[c]);
                u[c] = qv * group_scale[c / group];
                base[c] = w_row[c];
            }
        } else {
            const q_row = codes[r * cols ..][0..cols];
            for (0..cols) |c| {
                const g = c / group;
                if (esc_col_index[c] >= 0) {
                    const ei: usize = @intCast(esc_col_index[c]);
                    const q8f: f64 = @floatFromInt(
                        tensor.esc_col_weight8[r * n_ec + ei],
                    );
                    const cs_f32: f32 = @floatCast(tensor.esc_col_scale[ei]);
                    const cs: f64 = @floatCast(cs_f32);
                    const fixed = q8f * cs;
                    u[c] = 0.0;
                    base[c] = w_row[c] - fixed;
                } else {
                    const qv: f64 = @floatFromInt(q_row[c]);
                    u[c] = qv * group_scale[g];
                    base[c] = w_row[c];
                }
            }
        }

        var den: f64 = 0.0;
        var num: f64 = 0.0;
        var base2: f64 = 0.0;
        if (h_rot) |h| {
            for (0..cols) |j| {
                var hu: f64 = 0.0;
                var hb: f64 = 0.0;
                const h_row = h[j * cols ..][0..cols];
                for (0..cols) |k| {
                    const hv = h_row[k];
                    hu += hv * u[k];
                    hb += hv * base[k];
                }
                den += u[j] * hu;
                num += u[j] * hb;
                base2 += base[j] * hb;
            }
        } else {
            for (0..cols) |j| {
                den += u[j] * u[j];
                num += u[j] * base[j];
                base2 += base[j] * base[j];
            }
        }

        const old_h = tensor.row_scale[r];
        const old_s: f64 = @floatCast(@as(f32, @floatCast(old_h)));
        const old_cost = old_s * old_s * den - 2.0 * old_s * num + base2;
        var chosen_h = old_h;
        var chosen_cost = old_cost;
        if (den > 0.0 and std.math.isFinite(den) and std.math.isFinite(num)) {
            const cand = num / den;
            if (std.math.isFinite(cand) and cand > 0.0 and cand <= F16_MAX) {
                const cand_f32: f32 = @floatCast(cand);
                if (std.math.isFinite(cand_f32) and cand_f32 > 0.0) {
                    const cand_h: f16 = @floatCast(cand_f32);
                    const cand_s: f64 = @floatCast(@as(f32, @floatCast(cand_h)));
                    if (cand_s > 0.0 and std.math.isFinite(cand_s)) {
                        const cand_cost =
                            cand_s * cand_s * den - 2.0 * cand_s * num + base2;
                        if (std.math.isFinite(cand_cost) and
                            std.math.isFinite(old_cost) and cand_cost < old_cost)
                        {
                            chosen_h = cand_h;
                            chosen_cost = cand_cost;
                            stats.improved_rows += 1;
                        }
                    }
                }
            }
        }
        out_row_scale[r] = chosen_h;
        stats.before_cost += old_cost;
        stats.after_cost += chosen_cost;
    }
    return stats;
}

// ---------------------------------------------------------------------------
// Eligibility filtering
// ---------------------------------------------------------------------------

/// HI4 linear eligibility using the shared v6 rules (`is_eligible_v6`):
/// 2-D floating `.weight`, `cols % 128 == 0`, `rows >= 16` and `rows % 16 == 0`,
/// shared v6 hard-excludes, and optional include/exclude name predicates.
pub fn isEligibleHi4Named(
    name: []const u8,
    shape: []const usize,
    is_floating: bool,
    include: ?hi4.NamePredicate,
    exclude: ?hi4.NamePredicate,
) bool {
    const meta = hi4.TensorMeta{
        .name = name,
        .rank = shape.len,
        .rows = if (shape.len >= 1) shape[0] else 0,
        .cols = if (shape.len >= 2) shape[1] else 0,
        .is_floating = is_floating,
    };
    return hi4.isEligibleHi4Tensor(meta, include, exclude);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const TestTensorDesc = struct {
    name: []const u8,
    shape: []const usize,
    is_floating: bool,
};

fn testAsciiTokenizer(
    _: ?*anyopaque,
    allocator: std.mem.Allocator,
    text: []const u8,
) anyerror![]u32 {
    const out = try allocator.alloc(u32, text.len);
    errdefer allocator.free(out);
    for (text, 0..) |ch, i| out[i] = ch;
    return out;
}

test "calibration windows handle empty, short, and odd inputs" {
    const allocator = std.testing.allocator;

    try std.testing.expectError(
        error.EmptyCalibrationCorpus,
        calibrationWindowsFromTokens(allocator, &.{}, 2, 4),
    );
    try std.testing.expectError(
        error.CalibrationTooShort,
        calibrationWindowsFromTokens(allocator, &.{ 1, 2, 3 }, 2, 4),
    );
    try std.testing.expectError(
        error.InvalidCalibrationWindowShape,
        calibrationWindowsFromTokens(allocator, &.{ 1, 2 }, 0, 4),
    );
    try std.testing.expectError(
        error.InvalidCalibrationWindowShape,
        calibrationWindowsFromTokens(allocator, &.{ 1, 2 }, 2, 0),
    );

    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 };
    var windows = try calibrationWindowsFromTokens(allocator, &tokens, 2, 4);
    defer windows.deinit();
    try std.testing.expectEqual(@as(usize, 8), windows.tokenCount());
    try std.testing.expectEqual(@as(usize, 2), windows.rows());
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, try windows.window(0));
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 7, 8 }, try windows.window(1));
    try std.testing.expectError(error.InvalidCalibrationWindowIndex, windows.window(2));

    try std.testing.expectError(
        error.EmptyCalibrationWindows,
        calibrationWindowsFromRows(allocator, &.{}, 1, 4),
    );
    const empty_row = [_][]const u32{&.{}, &.{ 1, 2, 3, 4 }};
    try std.testing.expectError(
        error.EmptyCalibrationWindow,
        calibrationWindowsFromRows(allocator, &empty_row, 2, 4),
    );
    const odd_row = [_][]const u32{ &.{ 1, 2, 3 }, &.{ 4, 5, 6, 7 } };
    try std.testing.expectError(
        error.CalibrationWindowLengthMismatch,
        calibrationWindowsFromRows(allocator, &odd_row, 2, 4),
    );
    const short_rows = [_][]const u32{&.{ 1, 2, 3, 4 }};
    try std.testing.expectError(
        error.CalibrationTooShort,
        calibrationWindowsFromRows(allocator, &short_rows, 2, 4),
    );
    const good_rows = [_][]const u32{ &.{ 1, 2, 3, 4 }, &.{ 5, 6, 7, 8 } };
    var row_windows = try calibrationWindowsFromRows(allocator, &good_rows, 2, 4);
    defer row_windows.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 7, 8 }, try row_windows.window(1));
}

test "calibration corpus files and budgets" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "empty.txt", .data = "" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "short.txt", .data = "abcdef" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "ok.txt", .data = "abcdefghij" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "docs.jsonl",
        .data = "{\"text\":\"abcd\"}\n{\"text\":\"efgh\"}\n",
    });
    const empty_path = try tmp.dir.realPathFileAlloc(std.testing.io, "empty.txt", allocator);
    defer allocator.free(empty_path);
    const short_path = try tmp.dir.realPathFileAlloc(std.testing.io, "short.txt", allocator);
    defer allocator.free(short_path);
    const ok_path = try tmp.dir.realPathFileAlloc(std.testing.io, "ok.txt", allocator);
    defer allocator.free(ok_path);
    const docs_path = try tmp.dir.realPathFileAlloc(std.testing.io, "docs.jsonl", allocator);
    defer allocator.free(docs_path);

    const tokenizer = Tokenizer{ .func = &testAsciiTokenizer };
    try std.testing.expectError(
        error.EmptyCalibrationCorpus,
        loadCalibrationWindowsFromFiles(allocator, std.testing.io, &.{empty_path}, tokenizer, 2, 4),
    );
    try std.testing.expectError(
        error.CalibrationTooShort,
        loadCalibrationWindowsFromFiles(allocator, std.testing.io, &.{short_path}, tokenizer, 2, 4),
    );
    var ranges = try loadCalibrationWindowsFromFiles(
        allocator,
        std.testing.io,
        &.{ok_path},
        tokenizer,
        2,
        4,
    );
    defer ranges.deinit();
    try std.testing.expectEqual(@as(usize, 8), ranges.tokenCount());
    try std.testing.expectEqualSlices(u32, &.{ 'a', 'b', 'c', 'd' }, try ranges.window(0));
    try std.testing.expectEqualSlices(u32, &.{ 'e', 'f', 'g', 'h' }, try ranges.window(1));

    var doc_windows = try loadCalibrationWindowsFromFiles(
        allocator,
        std.testing.io,
        &.{docs_path},
        tokenizer,
        2,
        4,
    );
    defer doc_windows.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 'a', 'b', 'c', 'd' }, try doc_windows.window(0));
    try std.testing.expectEqualSlices(u32, &.{ 'e', 'f', 'g', 'h' }, try doc_windows.window(1));

    try std.testing.expectError(
        error.CalibBudgetBelowMinimum,
        validateWindowsBudget(&ranges, false, false, false),
    );
    try std.testing.expectEqual(
        @as(usize, calib.MIN_CALIB_TOKENS_DENSE),
        try validateWindowsBudget(&ranges, false, true, false),
    );

    // `.json` document lists follow the same streaming path.
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "docs.json",
        .data = "[{\"text\":\"abcd\"},{\"text\":\"efgh\"}]",
    });
    const json_path = try tmp.dir.realPathFileAlloc(std.testing.io, "docs.json", allocator);
    defer allocator.free(json_path);
    var json_windows = try loadCalibrationWindowsFromFiles(
        allocator,
        std.testing.io,
        &.{json_path},
        tokenizer,
        1,
        8,
    );
    defer json_windows.deinit();
    try std.testing.expectEqualSlices(u32, &.{ 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h' }, try json_windows.window(0));
}

test "layer Hessian accumulates real activations and rotates" {
    const allocator = std.testing.allocator;
    const cols = 128;
    const rows = 4;
    const x = try allocator.alloc(f32, rows * cols);
    defer allocator.free(x);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const rf: f32 = @floatFromInt(r);
            const cf: f32 = @floatFromInt(c);
            x[r * cols + c] = @sin(cf * 0.11 + rf * 0.37) +
                0.5 * @cos(cf * 0.23 - rf * 0.19);
        }
    }

    var table = LayerHessianTable.init(allocator);
    defer table.deinit();
    try table.accumulate("layer.0.q_proj", x, rows, cols);
    try table.accumulate("layer.1.q_proj", x[0 .. rows * cols], rows, cols);
    try std.testing.expectEqual(@as(usize, 2), table.count());
    const h0 = table.get("layer.0.q_proj") orelse return error.MissingTestLayer;
    const h1 = table.get("layer.1.q_proj") orelse return error.MissingTestLayer;
    try std.testing.expectEqual(@as(usize, rows), h0.sampleCount());
    try std.testing.expectEqual(@as(usize, rows), h1.sampleCount());

    const sum = h0.sumSlice();
    for (0..cols) |i| {
        for (0..cols) |j| {
            var expected: f64 = 0.0;
            for (0..rows) |r| {
                expected += @as(f64, x[r * cols + i]) * @as(f64, x[r * cols + j]);
            }
            try std.testing.expectApproxEqAbs(expected, sum[i * cols + j], 1e-10);
            try std.testing.expectApproxEqAbs(expected, sum[j * cols + i], 1e-10);
        }
    }

    const mean = try h0.meanHessianAlloc(allocator);
    defer allocator.free(mean);
    for (sum, mean) |s, m| {
        try std.testing.expectApproxEqAbs(s / @as(f64, @floatFromInt(rows)), m, 1e-10);
    }

    const rot = try h0.rotatedHessianAlloc(allocator, hi4.HI4_SEED_COL, 0);
    defer allocator.free(rot);
    // Orthogonal similarity preserves the trace and yields a symmetric matrix.
    var trace_orig: f64 = 0.0;
    var trace_rot: f64 = 0.0;
    for (0..cols) |i| {
        trace_orig += mean[i * cols + i];
        trace_rot += rot[i * cols + i];
        for (0..cols) |j| {
            try std.testing.expectApproxEqAbs(rot[i * cols + j], rot[j * cols + i], 1e-9);
        }
    }
    try std.testing.expectApproxEqAbs(trace_orig, trace_rot, 1e-7);

    // Rotating the identity Hessian must leave it unchanged.
    const eye = try allocator.alloc(f64, cols * cols);
    defer allocator.free(eye);
    @memset(eye, 0.0);
    for (0..cols) |i| eye[i * cols + i] = 1.0;
    const eye_rot = try rotateHessianF64(allocator, eye, cols, hi4.HI4_SEED_COL, 0);
    defer allocator.free(eye_rot);
    for (0..cols) |i| {
        for (0..cols) |j| {
            const expected: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, eye_rot[i * cols + j], 1e-10);
        }
    }

    // Accumulation rejects empty/non-finite/mis-shaped activations.
    try std.testing.expectError(
        error.EmptyCalibrationActivations,
        h0.accumulate(&.{}, 0),
    );
    try std.testing.expectError(
        error.InvalidActivationShape,
        h0.accumulate(x[0..10], 1),
    );
    var bad_row: [cols]f32 = undefined;
    for (&bad_row) |*v| v.* = 1.0;
    bad_row[3] = std.math.inf(f32);
    try std.testing.expectError(
        error.NonFiniteCalibrationActivations,
        h0.accumulate(&bad_row, 1),
    );
}

test "prepareHessianInverse matches damped inverse and ladder" {
    const allocator = std.testing.allocator;
    const k = 4;
    const h = [_]f64{
        4.0, 1.0, 0.0, 0.5,
        1.0, 3.0, 0.25, 0.0,
        0.0, 0.25, 2.0, 0.5,
        0.5, 0.0, 0.5, 2.5,
    };
    const damp: f64 = 0.01;
    const u = try prepareHessianInverse(allocator, &h, k, damp);
    defer allocator.free(u);

    var diag_sum: f64 = 0.0;
    for (0..k) |i| diag_sum += h[i * k + i];
    const shift = damp * (diag_sum / @as(f64, @floatFromInt(k)));
    var reg: [k * k]f64 = undefined;
    for (0..k) |i| {
        for (0..k) |j| reg[i * k + j] = h[i * k + j];
        reg[i * k + i] += shift;
    }
    for (0..k) |i| {
        for (0..i) |j| try std.testing.expectEqual(@as(f64, 0.0), u[i * k + j]);
    }
    // (U^T U) * reg = I.
    for (0..k) |i| {
        for (0..k) |j| {
            var acc: f64 = 0.0;
            for (0..k) |p| {
                for (0..k) |q| {
                    acc += u[p * k + i] * u[p * k + q] * reg[q * k + j];
                }
            }
            const expected: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(expected, acc, 1e-10);
        }
    }

    // Rank-deficient Hessian succeeds through the damping ladder.
    const singular = [_]f64{ 1.0, 1.0, 1.0, 1.0 };
    const u_sing = try prepareHessianInverse(allocator, &singular, 2, 0.01);
    defer allocator.free(u_sing);
    for (u_sing) |v| try std.testing.expect(std.math.isFinite(v));
    try std.testing.expectError(
        error.CholeskyFailed,
        prepareHessianInverse(allocator, &singular, 2, 0.0),
    );
    try std.testing.expectError(
        error.InvalidHessianShape,
        prepareHessianInverse(allocator, &singular, 3, 0.01),
    );
}

test "group scale search uses Hessian weighting and QAD neighbours" {
    // 4-level block with two outlying taps. A non-diagonal Hessian shifts the
    // preferred scale away from plain L2.
    const blk = [_]f64{ 3.0, -2.5, 0.4, -0.3 };
    const hgg = [_]f64{
        4.0, -2.0, 0.0, 0.0,
        -2.0, 4.0, 0.0, 0.0,
        0.0, 0.0, 0.25, 0.0,
        0.0, 0.0, 0.0, 0.25,
    };
    const clips = [_]f64{ 7.0, 7.5, 8.0 };
    var q_plain: [4]i8 = undefined;
    var q_qad: [4]i8 = undefined;
    const s_plain = try searchGroupScale(&blk, &hgg, -8, 7, &clips, false, &q_plain);
    const s_qad = try searchGroupScale(&blk, &hgg, -8, 7, &clips, true, &q_qad);
    try std.testing.expect(s_plain > 0.0 and s_qad > 0.0);

    var err_plain: [4]f64 = undefined;
    var err_qad: [4]f64 = undefined;
    for (0..4) |i| {
        err_plain[i] = blk[i] - @as(f64, @floatFromInt(q_plain[i])) * s_plain;
        err_qad[i] = blk[i] - @as(f64, @floatFromInt(q_qad[i])) * s_qad;
    }
    const cost_plain = try groupWeightedCost(&err_plain, &hgg);
    const cost_qad = try groupWeightedCost(&err_qad, &hgg);
    try std.testing.expect(cost_qad < cost_plain);

    // The returned mapping is exactly the minimizer over the clip/QAD candidate
    // set for this block and Hessian.
    var best_cost = std.math.inf(f64);
    for (clips) |c| {
        const amax = 3.0;
        const s0 = @as(f32, @floatCast(amax / c));
        const s8 = hi4.e4m3RoundF32(s0);
        const scales = [_]f32{ s8, hi4.e4m3RoundF32(s8 * 1.125), hi4.e4m3RoundF32(s8 * 0.875) };
        for (scales) |s| {
            var err: [4]f64 = undefined;
            for (0..4) |i| {
                const qf = hi4.roundHalfEvenF64(blk[i] / @as(f64, @floatCast(s)));
                const qc = if (qf < -8.0) -8.0 else if (qf > 7.0) 7.0 else qf;
                err[i] = blk[i] - qc * @as(f64, @floatCast(s));
            }
            const cost = try groupWeightedCost(&err, &hgg);
            if (cost < best_cost) best_cost = cost;
        }
    }
    try std.testing.expectApproxEqAbs(best_cost, cost_qad, 1e-12);
    try std.testing.expect(cost_qad < cost_plain);
}

test "block act-order permutation sorts group mean diagonal descending" {
    const allocator = std.testing.allocator;
    const cols = 128;
    const group = 32;
    const h = try allocator.alloc(f64, cols * cols);
    defer allocator.free(h);
    @memset(h, 0.0);
    // Block 0 mean diag 1, block 1 mean diag 4, block 2 mean diag 2,
    // block 3 mean diag 4 (ties break by lower index).
    const block_means = [_]f64{ 1.0, 4.0, 2.0, 4.0 };
    for (0..cols) |i| h[i * cols + i] = block_means[i / group];
    const perm = try blockActOrderPermutation(allocator, h, cols, group);
    defer allocator.free(perm);
    const expected = [_]usize{ 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    try std.testing.expectEqualSlices(usize, &expected, perm);
}

test "calibrated GPTQ lowers toy linear Hessian-weighted error below RTN" {
    const allocator = std.testing.allocator;
    const rows = 4;
    const cols = 128;
    const n_samples = 16;
    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const num: i32 = @as(i32, @intCast((c * 17 + r * 29) % 61)) - 30;
            w[r * cols + c] = @as(f32, @floatFromInt(num)) / 8.0;
        }
    }
    const x = try allocator.alloc(f32, n_samples * cols);
    defer allocator.free(x);
    for (0..n_samples) |m| {
        for (0..cols) |c| {
            const mf: f32 = @floatFromInt(m);
            const cf: f32 = @floatFromInt(c);
            x[m * cols + c] = @sin(cf * 0.17 + mf * 0.41) +
                0.6 * @cos(cf * 0.09 - mf * 0.23) +
                0.25 * @sin(cf * 0.031 + mf * 0.13);
        }
    }

    const options = QuantizeOptions{
        .group = 32,
        .gptq = true,
        .lwc = true,
        .qad = true,
        .act_order = true,
        .damp = 0.01,
    };
    var calibrated = try quantizeMatrixCalibrated(
        allocator,
        w,
        rows,
        cols,
        x,
        n_samples,
        options,
    );
    defer calibrated.deinit(allocator);
    try calibrated.validate();

    var rtn = try quantizeMatrixRtn(allocator, w, rows, cols, options);
    defer rtn.deinit(allocator);
    try rtn.validate();

    const deq_gptq = try hi4.dequantizeHi4Unrotated(allocator, &calibrated, true);
    defer allocator.free(deq_gptq);
    const deq_rtn = try hi4.dequantizeHi4Unrotated(allocator, &rtn, true);
    defer allocator.free(deq_rtn);

    // Known unrotated Hessian H = X^T X / n from the real activation rows.
    const h = try allocator.alloc(f64, cols * cols);
    defer allocator.free(h);
    @memset(h, 0.0);
    const inv_n = 1.0 / @as(f64, @floatFromInt(n_samples));
    for (0..cols) |i| {
        for (0..cols) |j| {
            var acc: f64 = 0.0;
            for (0..n_samples) |m| {
                acc += @as(f64, x[m * cols + i]) * @as(f64, x[m * cols + j]);
            }
            h[i * cols + j] = acc * inv_n;
        }
    }

    // Hessian-weighted weight error: for the toy linear layer, the squared
    // output error on the calibration activations is n_samples times this sum.
    const WeightedError = struct {
        fn compute(
            alloc: std.mem.Allocator,
            w_orig: []const f32,
            deq: []const f32,
            rws: usize,
            cls: usize,
            hessian: []const f64,
        ) !f64 {
            var weighted: f64 = 0.0;
            const err = try alloc.alloc(f64, cls);
            defer alloc.free(err);
            for (0..rws) |r| {
                for (0..cls) |c| {
                    err[c] = @as(f64, w_orig[r * cls + c]) -
                        @as(f64, deq[r * cls + c]);
                }
                for (0..cls) |i| {
                    var acc: f64 = 0.0;
                    for (0..cls) |j| {
                        acc += hessian[i * cls + j] * err[j];
                    }
                    weighted += err[i] * acc;
                }
            }
            return weighted;
        }
    }.compute;

    const err_gptq = try WeightedError(allocator, w, deq_gptq, rows, cols, h);
    const err_rtn = try WeightedError(allocator, w, deq_rtn, rows, cols, h);
    try std.testing.expect(err_gptq < err_rtn);
    try std.testing.expect(err_gptq < err_rtn * 0.99);

    // Calibrated quantization refuses missing/malformed activation input
    // instead of fabricating or ignoring a Hessian.
    try std.testing.expectError(
        error.EmptyCalibrationActivations,
        quantizeMatrixCalibrated(allocator, w, rows, cols, &.{}, 0, options),
    );
    try std.testing.expectError(
        error.InvalidActivationShape,
        quantizeMatrixCalibrated(allocator, w, rows, cols, x[0..10], 1, options),
    );
    var bad_x = try allocator.dupe(f32, x);
    defer allocator.free(bad_x);
    bad_x[5] = std.math.nan(f32);
    try std.testing.expectError(
        error.NonFiniteCalibrationActivations,
        quantizeMatrixCalibrated(allocator, w, rows, cols, bad_x, n_samples, options),
    );
}

test "act-order GPTQ matches Python-derived weight vector" {
    const allocator = std.testing.allocator;
    const rows = 4;
    const cols = 128;
    var w_buf: [rows * cols]f32 = undefined;
    for (0..rows) |r| {
        for (0..cols) |c| {
            const num: i32 = @as(i32, @intCast((c * 17 + r * 29) % 61)) - 30;
            w_buf[r * cols + c] = @as(f32, @floatFromInt(num)) / 8.0;
        }
    }
    const h_buf = try allocator.alloc(f32, cols * cols);
    defer allocator.free(h_buf);
    @memset(h_buf, 0.0);
    for (0..cols) |i| {
        h_buf[i * cols + i] = 2.0 + @as(f32, @floatFromInt(i % 4)) * 0.25;
    }
    for (0..cols - 1) |i| {
        const v = @as(f32, 0.125) + @as(f32, @floatFromInt(i % 3)) * 0.0625;
        h_buf[i * cols + (i + 1)] = v;
        h_buf[(i + 1) * cols + i] = v;
    }
    for (0..cols - 4) |i| {
        h_buf[i * cols + (i + 4)] = 0.03125;
        h_buf[(i + 4) * cols + i] = 0.03125;
    }
    const h_f64 = try allocator.alloc(f64, cols * cols);
    defer allocator.free(h_f64);
    for (h_buf, h_f64) |v, *dst| dst.* = @floatCast(v);

    var t = try quantizeMatrixWithHessian(
        allocator,
        &w_buf,
        rows,
        cols,
        h_f64,
        .{
            .group = 32,
            .gptq = true,
            .lwc = true,
            .qad = true,
            .act_order = true,
            .escape_rows = 1,
            .escape_cols = 2,
        },
    );
    defer t.deinit(allocator);
    try t.validate();

    // Python-derived vector (`hi4.py` reference / hi4.zig act-order test).
    const expected_weight = [_]u32{
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x12000d11, 0x142bb404, 0xf6fc2f6e, 0x50f8ded1, 0x4de0433e, 0xf1f93ddd, 0xd3db00b1, 0x6da7f4f0,
        0x2fde4022, 0x0146e111, 0x7c4bfe1d, 0xc0f1cfc4, 0xbe1d45f2, 0x15ef3404, 0x00e23f10, 0x5023eee9,
        0x2d13dbe0, 0x5610e6f1, 0xeae1cf8e, 0xe447e130, 0x01ff0d4d, 0xe27ad914, 0x6a02f1fd, 0xd65d6db9,
        0xef412fbd, 0xb2f0de0e, 0xc6b72f02, 0x500d1e1b, 0x21d1cb01, 0xcae0e0f4, 0x016ce4cd, 0xa3ba31f0,
        0xfffdd020, 0x0540df16, 0x272d3e30, 0x0ee9bd20, 0xdd220c5c, 0x5cc862e2, 0xaea32e26, 0x6dd6a3ae,
        0x20e10153, 0xe0161e02, 0x7859eb02, 0xd005b1f1, 0xb11d7523, 0x2002e0f5, 0x0fc72cfd, 0x2f72df1e,
    };
    try std.testing.expectEqualSlices(u32, &expected_weight, t.weight);
    const expected_group_scale = [_]u8{
        0x0a, 0x0a, 0x0d, 0x0a, 0x2a, 0x28, 0x2b, 0x29,
        0x28, 0x27, 0x29, 0x2a, 0x2b, 0x24, 0x2a, 0x29,
    };
    try std.testing.expectEqualSlices(u8, &expected_group_scale, t.group_scale);
    try std.testing.expectEqualSlices(i32, &[_]i32{0}, t.esc_rows);
    try std.testing.expectEqualSlices(i32, &[_]i32{ 94, 119 }, t.esc_cols);
}

test "QAD row-scale refinement reduces error with frozen codes" {
    const allocator = std.testing.allocator;
    const rows = 4;
    const cols = 128;
    const n_samples = 16;
    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const rf: f32 = @floatFromInt(r);
            const cf: f32 = @floatFromInt(c);
            w[r * cols + c] = 0.65 * @sin(cf * 0.19 + rf * 0.7) +
                0.35 * @cos(cf * 0.41 - rf * 0.3);
        }
    }
    const x = try allocator.alloc(f32, n_samples * cols);
    defer allocator.free(x);
    for (0..n_samples) |m| {
        for (0..cols) |c| {
            const mf: f32 = @floatFromInt(m);
            const cf: f32 = @floatFromInt(c);
            x[m * cols + c] = @sin(cf * 0.13 + mf * 0.29) +
                0.4 * @cos(cf * 0.27 - mf * 0.17);
        }
    }

    const h_rot = try rotatedHessianFromActivations(
        allocator,
        x,
        n_samples,
        cols,
        hi4.HI4_SEED_COL,
        0,
    );
    defer allocator.free(h_rot);
    const w_rot = try rotateWeightsF64(
        allocator,
        w,
        rows,
        cols,
        hi4.HI4_SEED_COL,
        0,
    );
    defer allocator.free(w_rot);

    var tensor = try quantizeMatrixWithHessian(
        allocator,
        w,
        rows,
        cols,
        h_rot,
        .{
            .group = 32,
            .gptq = true,
            .lwc = true,
            .qad = true,
            .act_order = true,
            .qad_refine_scales = false,
        },
    );
    defer tensor.deinit(allocator);
    try tensor.validate();

    const old_scale = try allocator.dupe(f16, tensor.row_scale);
    defer allocator.free(old_scale);
    const weight_before = try allocator.dupe(u32, tensor.weight);
    defer allocator.free(weight_before);
    const gs_before = try allocator.dupe(u8, tensor.group_scale);
    defer allocator.free(gs_before);

    const refined = try allocator.alloc(f16, rows);
    defer allocator.free(refined);
    const stats = try qadRefineHi4RowScales(
        allocator,
        &tensor,
        w_rot,
        h_rot,
        refined,
    );
    try std.testing.expectEqual(@as(usize, rows), stats.rows);
    try std.testing.expect(stats.improved_rows > 0);
    try std.testing.expect(stats.after_cost < stats.before_cost);
    try std.testing.expectEqualSlices(u32, weight_before, tensor.weight);
    try std.testing.expectEqualSlices(u8, gs_before, tensor.group_scale);
    {
        var changed = false;
        for (old_scale, refined) |old, next| {
            if (old != next) changed = true;
        }
        try std.testing.expect(changed);
    }

    // Swap in the refined scales into a copy and compare the actual dequantized
    // error (codes and group scales unchanged).
    var refreshed = tensor;
    refreshed.row_scale = refined;
    try refreshed.validate();
    const deq_before = try hi4.dequantizeHi4(allocator, &tensor, true);
    defer allocator.free(deq_before);
    const deq_after = try hi4.dequantizeHi4(allocator, &refreshed, true);
    defer allocator.free(deq_after);
    var before_weighted: f64 = 0.0;
    var after_weighted: f64 = 0.0;
    const err_vec = try allocator.alloc(f64, cols);
    defer allocator.free(err_vec);
    for (0..rows) |r| {
        for (0..cols) |c| {
            err_vec[c] = w_rot[r * cols + c] - @as(f64, deq_before[r * cols + c]);
        }
        for (0..cols) |i| {
            var acc: f64 = 0.0;
            for (0..cols) |j| acc += h_rot[i * cols + j] * err_vec[j];
            before_weighted += err_vec[i] * acc;
        }
        for (0..cols) |c| {
            err_vec[c] = w_rot[r * cols + c] - @as(f64, deq_after[r * cols + c]);
        }
        for (0..cols) |i| {
            var acc: f64 = 0.0;
            for (0..cols) |j| acc += h_rot[i * cols + j] * err_vec[j];
            after_weighted += err_vec[i] * acc;
        }
    }
    try std.testing.expect(after_weighted <= before_weighted + 1e-6);

    // Plain (unweighted) closed-form refinement is accepted too.
    const refined_plain = try allocator.alloc(f16, rows);
    defer allocator.free(refined_plain);
    const plain_stats = try qadRefineHi4RowScales(
        allocator,
        &tensor,
        w_rot,
        null,
        refined_plain,
    );
    try std.testing.expect(plain_stats.after_cost < plain_stats.before_cost);

    // Escaped rows/columns exercise the A8 paths during refinement.
    var escaped = try quantizeMatrixWithHessian(
        allocator,
        w,
        rows,
        cols,
        h_rot,
        .{
            .group = 32,
            .gptq = true,
            .lwc = true,
            .qad = true,
            .act_order = true,
            .escape_rows = 1,
            .escape_cols = 2,
        },
    );
    defer escaped.deinit(allocator);
    try escaped.validate();
    const escaped_scales = try allocator.alloc(f16, rows);
    defer allocator.free(escaped_scales);
    const escaped_stats = try qadRefineHi4RowScales(
        allocator,
        &escaped,
        w_rot,
        h_rot,
        escaped_scales,
    );
    try std.testing.expect(escaped_stats.after_cost <= escaped_stats.before_cost + 1e-12);
}

test "HI4 eligibility filtering matches shared v6 rules" {
    const q_shape = [_]usize{ 16, 128 };
    try std.testing.expect(isEligibleHi4Named(
        "model.layers.0.self_attn.q_proj.weight",
        &q_shape,
        true,
        null,
        null,
    ));
    try std.testing.expect(!isEligibleHi4Named(
        "model.layers.0.self_attn.q_proj.bias",
        &q_shape,
        true,
        null,
        null,
    ));
    try std.testing.expect(!isEligibleHi4Named(
        "model.layers.0.self_attn.q_proj.weight",
        &.{ 8, 128 },
        true,
        null,
        null,
    ));
    try std.testing.expect(!isEligibleHi4Named(
        "model.layers.0.self_attn.q_proj.weight",
        &.{ 16, 64 },
        true,
        null,
        null,
    ));
    try std.testing.expect(!isEligibleHi4Named(
        "model.layers.0.self_attn.q_proj.weight",
        &q_shape,
        false,
        null,
        null,
    ));
    try std.testing.expect(!isEligibleHi4Named(
        "model.norm.weight",
        &q_shape,
        true,
        null,
        null,
    ));
    const pred_q = struct {
        fn f(_: ?*anyopaque, name: []const u8) bool {
            return std.mem.indexOf(u8, name, "q_proj") != null;
        }
    }.f;
    const pred_down = struct {
        fn f(_: ?*anyopaque, name: []const u8) bool {
            return std.mem.indexOf(u8, name, "down_proj") != null;
        }
    }.f;
    const include = hi4.NamePredicate{ .func = &pred_q };
    const exclude = hi4.NamePredicate{ .func = &pred_down };
    try std.testing.expect(isEligibleHi4Named(
        "model.layers.0.self_attn.q_proj.weight",
        &q_shape,
        true,
        include,
        exclude,
    ));
    try std.testing.expect(!isEligibleHi4Named(
        "model.layers.0.self_attn.down_proj.weight",
        &q_shape,
        true,
        include,
        exclude,
    ));
    try std.testing.expect(!isEligibleHi4Named(
        "model.layers.0.self_attn.k_proj.weight",
        &q_shape,
        true,
        include,
        exclude,
    ));
}

test "GPU accelerator matches CPU reference on 512-wide calibrated layer" {
    const allocator = std.testing.allocator;
    const cols: usize = 512;
    const rows: usize = 8;
    const n_samples: usize = 16;
    if (!(try accel.shouldUseForRotation(cols))) {
        std.debug.print("hi4 accel parity test skipped: no GPU backend\n", .{});
        return;
    }
    const w = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const rf: f64 = @floatFromInt(r);
            const cf: f64 = @floatFromInt(c);
            w[r * cols + c] = @floatCast(@sin(cf * 0.071 + rf * 0.29) +
                0.4 * @cos(cf * 0.033 - rf * 0.17));
        }
    }
    const x = try allocator.alloc(f32, n_samples * cols);
    defer allocator.free(x);
    for (0..n_samples) |m| {
        for (0..cols) |c| {
            const mf: f64 = @floatFromInt(m);
            const cf: f64 = @floatFromInt(c);
            x[m * cols + c] = @floatCast(@sin(cf * 0.113 + mf * 0.37) +
                0.6 * @cos(cf * 0.047 - mf * 0.21) +
                0.2 * @sin(cf * 0.019 + mf * 0.13));
        }
    }
    // Symmetric positive-definite Hessian H = X^T X / n + 0.25 I.
    const h = try allocator.alloc(f64, cols * cols);
    defer allocator.free(h);
    for (0..cols) |i| {
        for (0..cols) |j| {
            var sum: f64 = 0.0;
            for (0..n_samples) |m| {
                sum += @as(f64, @floatCast(x[m * cols + i])) *
                    @as(f64, @floatCast(x[m * cols + j]));
            }
            h[i * cols + j] = sum / @as(f64, @floatFromInt(n_samples));
            if (i == j) h[i * cols + j] += 0.25;
        }
    }
    // CPU reference Hessian rotation.
    const cpu_rot = try allocator.alloc(f64, cols * cols);
    defer allocator.free(cpu_rot);
    @memcpy(cpu_rot, h);
    for (0..cols) |r| {
        try rotateRowF64InPlace(
            cpu_rot[r * cols ..][0..cols],
            hi4.HI4_SEED_COL,
            0,
        );
    }
    const col_buf = try allocator.alloc(f64, cols);
    defer allocator.free(col_buf);
    for (0..cols) |c| {
        for (0..cols) |r| col_buf[r] = cpu_rot[r * cols + c];
        try rotateRowF64InPlace(col_buf, hi4.HI4_SEED_COL, 0);
        for (0..cols) |r| cpu_rot[r * cols + c] = col_buf[r];
    }
    for (0..cols) |i| {
        for (i + 1..cols) |j| {
            const sym = 0.5 * (cpu_rot[i * cols + j] + cpu_rot[j * cols + i]);
            cpu_rot[i * cols + j] = sym;
            cpu_rot[j * cols + i] = sym;
        }
    }
    // GPU Hessian rotation.
    const gpu_rot = (try accel.rotateHessianF64(
        allocator,
        h,
        cols,
        hi4.HI4_SEED_COL,
        0,
    )) orelse return error.TestUnexpectedResult;
    defer allocator.free(gpu_rot);
    var rot_max_diff: f64 = 0.0;
    for (0..cols * cols) |i| {
        const d = @abs(cpu_rot[i] - gpu_rot[i]);
        if (d > rot_max_diff) rot_max_diff = d;
    }
    // CPU and GPU inverse factors of the same rotated Hessian.
    const cpu_h_view = try hi4.F64View.init(cpu_rot, cols, cols);
    const cpu_u = try hi4.prepareHessianInvV6(allocator, cpu_h_view, 0.01);
    defer allocator.free(cpu_u);
    const gpu_u = try accel.prepareHessianInverse(allocator, cpu_rot, cols, 0.01);
    defer allocator.free(gpu_u);
    var inv_max_diff: f64 = 0.0;
    for (0..cols * cols) |i| {
        const d = @abs(cpu_u[i] - gpu_u[i]);
        if (d > inv_max_diff) inv_max_diff = d;
    }
    // CPU and GPU Hessian-weighted GPTQ + group-scale search.
    const cpu_opts = hi4.QuantizeMatrixOptions{
        .group = 32,
        .gptq = true,
        .lwc = true,
        .qad = true,
        .damp = 0.01,
        .act_order = true,
    };
    const w_view = try hi4.F32View.init(w, rows, cols);
    var cpu_tensor = try hi4.quantizeMatrixHi4(
        allocator,
        w_view,
        .{ .f64 = cpu_h_view },
        cpu_opts,
    );
    defer cpu_tensor.deinit(allocator);
    var timings = accel.Timings{};
    const gpu_opts = accel.QuantizeOptions{
        .group = 32,
        .gptq = true,
        .lwc = true,
        .qad = true,
        .damp = 0.01,
        .act_order = true,
    };
    var gpu_tensor = try accel.quantizeMatrixWithHessian(
        allocator,
        w,
        rows,
        cols,
        cpu_rot,
        gpu_opts,
        &timings,
    );
    defer gpu_tensor.deinit(allocator);
    const cpu_deq = try hi4.dequantizeHi4Unrotated(allocator, &cpu_tensor, true);
    defer allocator.free(cpu_deq);
    const gpu_deq = try hi4.dequantizeHi4Unrotated(allocator, &gpu_tensor, true);
    defer allocator.free(gpu_deq);
    var deq_max_diff: f64 = 0.0;
    for (0..rows * cols) |i| {
        const d = @abs(@as(f64, cpu_deq[i]) - @as(f64, gpu_deq[i]));
        if (d > deq_max_diff) deq_max_diff = d;
    }
    std.debug.print(
        "hi4 512 parity: rot_max_diff={e:.3} inv_max_diff={e:.3} deq_max_diff={e:.3} backend={s}\n",
        .{ rot_max_diff, inv_max_diff, deq_max_diff, accel.backendInfo() },
    );
    try std.testing.expect(rot_max_diff < 1e-8);
    try std.testing.expect(inv_max_diff < 1e-3);
    try std.testing.expect(deq_max_diff < 0.1);

    // QAD row-scale refinement parity on the same tensor and rotated weights.
    const w_rot = try rotateWeightsF64(allocator, w, rows, cols, hi4.HI4_SEED_COL, 0);
    defer allocator.free(w_rot);
    const cpu_scales = try allocator.alloc(f16, rows);
    defer allocator.free(cpu_scales);
    const gpu_scales = try allocator.alloc(f16, rows);
    defer allocator.free(gpu_scales);
    accel.setBackendModeOverride(.cpu);
    defer accel.setBackendModeOverride(null);
    const cpu_qad = try qadRefineHi4RowScales(
        allocator,
        &gpu_tensor,
        w_rot,
        cpu_rot,
        cpu_scales,
    );
    accel.setBackendModeOverride(if (comptime @import("builtin").os.tag == .macos) .metal else .kfd);
    const gpu_qad = try qadRefineHi4RowScales(
        allocator,
        &gpu_tensor,
        w_rot,
        cpu_rot,
        gpu_scales,
    );
    var qad_scale_diff: f64 = 0.0;
    for (0..rows) |r| {
        const a: f64 = @floatCast(@as(f32, @floatCast(cpu_scales[r])));
        const b: f64 = @floatCast(@as(f32, @floatCast(gpu_scales[r])));
        const d = @abs(a - b);
        if (d > qad_scale_diff) qad_scale_diff = d;
    }
    std.debug.print(
        "hi4 512 QAD parity: scale_max_diff={e:.3} improved cpu={d} gpu={d} before_diff={e:.3} after_diff={e:.3}\n",
        .{
            qad_scale_diff,
            cpu_qad.improved_rows,
            gpu_qad.improved_rows,
            @abs(cpu_qad.before_cost - gpu_qad.before_cost),
            @abs(cpu_qad.after_cost - gpu_qad.after_cost),
        },
    );
    try std.testing.expect(qad_scale_diff < 1e-4);
    try std.testing.expectEqual(cpu_qad.improved_rows, gpu_qad.improved_rows);
}
