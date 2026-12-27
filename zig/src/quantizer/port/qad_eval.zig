// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! QAD quality gate: base vs quant logits, PPL, mean KL, top-1, seeded
//! bootstrap CI, per-layer QAD deltas, and bitstream invariance.
//!
//! The gate consumes precomputed or model-forward logits through slices; it
//! never runs a model and has no Python dependency. Row `r` of the logits is
//! expected to predict `targets[r]` (callers shift token ids and drop the last
//! sequence position before calling).
//!
//! Primary entry points:
//! - `evaluateLogits` / `SampleAccumulator`: base-vs-quant metrics and CI.
//! - `blockBootstrapCi`: deterministic seeded circular block bootstrap.
//! - `computeLayerDeltas` / `computeLayerDeltasAligned`: per-layer QAD delta.
//! - `verifyBitstreamInvariance` / `bitstreamChecksum`: frozen code-word check.
//! - `evaluateQadGate` / `buildGateReport`: QAD-on vs QAD-off gate report.
//! - `appendGateReportJson` / `renderGateReportJson` / `writeGateReportJsonFile`:
//!   machine-readable JSON report.
//!
//! `zig test src/quantizer/port/qad_eval.zig` runs with only `std`.

const std = @import("std");

pub const GATE_SCHEMA = "hi2.qad_eval.gate.v1";
pub const DEFAULT_BOOTSTRAP_SAMPLES: usize = 1000;
pub const DEFAULT_BOOTSTRAP_BLOCK_TOKENS: usize = 64;
/// Shared with the LFM3 quality gate so both gates draw the same block order.
pub const DEFAULT_BOOTSTRAP_SEED: u64 = 0x48495832_2026_0001;

pub const FINAL_KL_OPT_IN_REASON =
    "final-KL calibration is disabled by default and not recommended " ++
    "(in qad-qwen4 it tunes only final_hc.norm + lm_head.row_scale, adds ~74 min, " ++
    "and val-gated to best_step=0, applied=false in prior production runs qwen4_390 and qwen4_350_kfc).";

pub fn formatFinalKlWarning(buf: []u8, flag: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "WARNING: {s} enabled — {s}\n", .{ flag, FINAL_KL_OPT_IN_REASON }) catch
        "WARNING: final-KL enabled — " ++ FINAL_KL_OPT_IN_REASON ++ "\n";
}

pub fn warnFinalKlOptIn(flag: []const u8) void {
    var buf: [512]u8 = undefined;
    std.debug.print("{s}", .{formatFinalKlWarning(&buf, flag)});
}

test "formatFinalKlWarning includes flag and opt-in rationale" {
    var buf: [512]u8 = undefined;
    const msg = formatFinalKlWarning(&buf, "--final-kl");
    try std.testing.expect(std.mem.indexOf(u8, msg, "--final-kl") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "disabled by default") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "not recommended") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "final_hc.norm") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "lm_head.row_scale") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "qwen4_390") != null);
    try std.testing.expect(std.mem.indexOf(u8, msg, "qwen4_350_kfc") != null);
}

// ---------------------------------------------------------------------------
// Shapes, options and report types
// ---------------------------------------------------------------------------

pub const LogitsShape = struct {
    /// Number of scored token positions.
    rows: usize,
    /// Vocabulary size (columns of each row).
    vocab: usize,

    /// Returns `rows * vocab` or an explicit error for empty/oversized input.
    pub fn checkedLen(self: LogitsShape) !usize {
        if (self.rows == 0 or self.vocab == 0) return error.InvalidShape;
        if (self.vocab > std.math.maxInt(u32)) return error.InvalidShape;
        return try std.math.mul(usize, self.rows, self.vocab);
    }
};

pub const Ci95 = struct {
    low: f64,
    high: f64,
};

pub const BootstrapOptions = struct {
    samples: usize = DEFAULT_BOOTSTRAP_SAMPLES,
    block_tokens: usize = DEFAULT_BOOTSTRAP_BLOCK_TOKENS,
    seed: u64 = DEFAULT_BOOTSTRAP_SEED,
};

pub const BootstrapResult = struct {
    ppl_ratio_ci95: Ci95,
    mean_kl_ci95: Ci95,
    samples: usize,
    block_tokens: usize,
    seed: u64,
};

pub const Metrics = struct {
    n_tokens: usize,
    ppl_base: f64,
    ppl_quant: f64,
    ppl_ratio: f64,
    mean_kl: f64,
    top1_agree: f64,
    top1_matches: usize,
    base_nll_mean: f64,
    quant_nll_mean: f64,
};

pub const Evaluation = struct {
    metrics: Metrics,
    bootstrap: BootstrapResult,
};

pub const LayerMetric = enum {
    held_out_loss,
    held_out_kl,
    ppl_ratio,
    top1_agree,

    pub fn label(self: LayerMetric) []const u8 {
        return switch (self) {
            .held_out_loss => "held_out_loss",
            .held_out_kl => "held_out_kl",
            .ppl_ratio => "ppl_ratio",
            .top1_agree => "top1_agree",
        };
    }

    pub fn lowerIsBetter(self: LayerMetric) bool {
        return switch (self) {
            .held_out_loss, .held_out_kl, .ppl_ratio => true,
            .top1_agree => false,
        };
    }

    pub fn value(self: LayerMetric, metrics: Metrics) f64 {
        return switch (self) {
            .held_out_loss => metrics.quant_nll_mean,
            .held_out_kl => metrics.mean_kl,
            .ppl_ratio => metrics.ppl_ratio,
            .top1_agree => metrics.top1_agree,
        };
    }
};

pub const LayerScore = struct {
    layer: usize,
    qad_off: f64,
    qad_on: f64,
};

pub const LayerDelta = struct {
    layer: usize,
    qad_off: f64,
    qad_on: f64,
    /// `qad_on - qad_off`.
    delta: f64,
    /// `delta / |qad_off|`, or `0.0` when `qad_off == 0`.
    rel_delta: f64,
    improved: bool,
    regressed: bool,
};

pub const LayerSummary = struct {
    total_layers: usize,
    improved_layers: usize,
    regressed_layers: usize,
    unchanged_layers: usize,
    mean_delta: f64,
    mean_abs_delta: f64,
    mean_rel_delta: f64,
    improved_fraction: f64,
    /// Non-vacuous: requires at least one layer and all layers improved.
    all_improved: bool,
};

pub const BitstreamInvariance = struct {
    invariant: bool,
    /// True when the check compared every frozen word, not only checksums.
    exact_compared: bool,
    words: usize,
    checksum_before: i64,
    checksum_after: i64,
    first_mismatch: ?usize,
};

pub const Thresholds = struct {
    max_ppl_ratio: f64 = 1.06,
    max_mean_kl: f64 = 0.08,
    min_top1_agree: f64 = 0.90,
};

pub const GateCriteria = struct {
    thresholds: Thresholds = .{},
    layer_metric: LayerMetric = .held_out_loss,
    require_thresholds: bool = true,
    require_bitstream_invariant: bool = true,
    require_kl_improvement: bool = true,
    /// Required `qad_off.mean_kl - qad_on.mean_kl` (lower KL is better).
    min_kl_improvement: f64 = 0.0,
    require_ppl_no_regression: bool = true,
    require_top1_no_regression: bool = true,
    require_all_layers_improved: bool = false,
};

pub const GateOptions = struct {
    bootstrap: BootstrapOptions = .{},
    criteria: GateCriteria = .{},
};

pub const GateChecks = struct {
    quality_thresholds: bool,
    bitstream_invariant: bool,
    kl_improvement: bool,
    ppl_no_regression: bool,
    top1_no_regression: bool,
    all_layers_improved: bool,

    pub fn passed(self: GateChecks) bool {
        return self.quality_thresholds and
            self.bitstream_invariant and
            self.kl_improvement and
            self.ppl_no_regression and
            self.top1_no_regression and
            self.all_layers_improved;
    }
};

pub const MetricsDelta = struct {
    ppl_base: f64,
    ppl_quant: f64,
    ppl_ratio: f64,
    mean_kl: f64,
    top1_agree: f64,
    base_nll_mean: f64,
    quant_nll_mean: f64,
};

pub const GateReport = struct {
    qad_off: Evaluation,
    qad_on: Evaluation,
    delta: MetricsDelta,
    layer_metric: LayerMetric,
    layer_deltas: []LayerDelta,
    layer_summary: LayerSummary,
    bitstream: BitstreamInvariance,
    criteria: GateCriteria,
    checks: GateChecks,
    passed: bool,

    pub fn deinit(self: *GateReport, allocator: std.mem.Allocator) void {
        allocator.free(self.layer_deltas);
        self.* = undefined;
    }
};

// ---------------------------------------------------------------------------
// Row primitives
// ---------------------------------------------------------------------------

pub const RowStats = struct {
    lse: f64,
    top1: u32,
};

/// Numerically stable log-sum-exp and argmax (first index wins ties).
pub fn rowStats(row: []const f32) !RowStats {
    @setFloatMode(.strict);
    if (row.len == 0 or row.len > std.math.maxInt(u32)) return error.InvalidShape;
    var max_v: f32 = row[0];
    if (!std.math.isFinite(max_v)) return error.NonFiniteLogits;
    var top1: u32 = 0;
    for (row[1..], 1..) |x, i| {
        if (!std.math.isFinite(x)) return error.NonFiniteLogits;
        if (x > max_v) {
            max_v = x;
            top1 = @intCast(i);
        }
    }
    const max_f: f64 = @floatCast(max_v);
    var sum: f64 = 0.0;
    for (row) |x| {
        sum += @exp(@as(f64, @floatCast(x)) - max_f);
    }
    if (!(sum > 0.0) or !std.math.isFinite(sum)) return error.NonFiniteResult;
    return .{ .lse = max_f + @log(sum), .top1 = top1 };
}

/// Negative log-likelihood `lse - logits[target]` for one row.
pub fn nllAt(row: []const f32, lse: f64, target: u32) !f64 {
    @setFloatMode(.strict);
    if (@as(usize, target) >= row.len) return error.InvalidTarget;
    const value = lse - @as(f64, @floatCast(row[target]));
    if (!std.math.isFinite(value)) return error.NonFiniteResult;
    return value;
}

/// `KL(base || quant)` for one row given precomputed log-sum-exps.
pub fn klRowStats(base: []const f32, base_lse: f64, quant: []const f32, quant_lse: f64) !f64 {
    @setFloatMode(.strict);
    if (base.len == 0 or base.len != quant.len) return error.InvalidShape;
    var kl: f64 = 0.0;
    for (base, quant) |b, q| {
        const logp_base = @as(f64, @floatCast(b)) - base_lse;
        const logp_quant = @as(f64, @floatCast(q)) - quant_lse;
        kl += @exp(logp_base) * (logp_base - logp_quant);
    }
    if (!std.math.isFinite(kl)) return error.NonFiniteResult;
    // Guard against tiny negative rounding noise so the KL is a valid metric.
    return @max(0.0, kl);
}

/// Convenience `KL(base || quant)` for one row, computing both LSEs.
pub fn klRow(base: []const f32, quant: []const f32) !f64 {
    @setFloatMode(.strict);
    if (base.len == 0 or base.len != quant.len) return error.InvalidShape;
    const bs = try rowStats(base);
    const qs = try rowStats(quant);
    return klRowStats(base, bs.lse, quant, qs.lse);
}

const RowScore = struct {
    base_nll: f64,
    quant_nll: f64,
    kl: f64,
    top1_match: bool,
};

fn scoreRow(base: []const f32, quant: []const f32, target: u32) !RowScore {
    @setFloatMode(.strict);
    if (base.len == 0 or base.len != quant.len) return error.InvalidShape;
    if (@as(usize, target) >= base.len) return error.InvalidTarget;
    const bs = try rowStats(base);
    const qs = try rowStats(quant);
    return .{
        .base_nll = try nllAt(base, bs.lse, target),
        .quant_nll = try nllAt(quant, qs.lse, target),
        .kl = try klRowStats(base, bs.lse, quant, qs.lse),
        .top1_match = bs.top1 == qs.top1,
    };
}

// ---------------------------------------------------------------------------
// Per-token samples, accumulation, and evaluation
// ---------------------------------------------------------------------------

pub const TokenSamples = struct {
    allocator: std.mem.Allocator,
    base_nll: []f64,
    quant_nll: []f64,
    row_kl: []f64,
    top1_matches: usize,

    pub fn deinit(self: *TokenSamples) void {
        self.allocator.free(self.base_nll);
        self.allocator.free(self.quant_nll);
        self.allocator.free(self.row_kl);
        self.* = undefined;
    }

    pub fn metrics(self: *const TokenSamples) !Metrics {
        return metricsFromSlices(self.base_nll, self.quant_nll, self.row_kl, self.top1_matches);
    }

    pub fn bootstrap(self: *const TokenSamples, opts: BootstrapOptions) !BootstrapResult {
        return blockBootstrapCi(self.allocator, self.base_nll, self.quant_nll, self.row_kl, opts);
    }

    pub fn evaluate(self: *const TokenSamples, opts: BootstrapOptions) !Evaluation {
        return .{
            .metrics = try self.metrics(),
            .bootstrap = try self.bootstrap(opts),
        };
    }
};

/// Chunked base-vs-quant scorer for streaming model-forward logits.
pub const SampleAccumulator = struct {
    allocator: std.mem.Allocator,
    base_nll: std.ArrayList(f64) = .empty,
    quant_nll: std.ArrayList(f64) = .empty,
    row_kl: std.ArrayList(f64) = .empty,
    top1_matches: usize = 0,

    pub fn init(allocator: std.mem.Allocator) SampleAccumulator {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *SampleAccumulator) void {
        self.base_nll.deinit(self.allocator);
        self.quant_nll.deinit(self.allocator);
        self.row_kl.deinit(self.allocator);
        self.* = undefined;
    }

    /// Score `targets.len` rows laid out as `[rows, vocab]` in row-major order.
    pub fn appendRows(
        self: *SampleAccumulator,
        base: []const f32,
        quant: []const f32,
        vocab: usize,
        targets: []const u32,
    ) !void {
        if (vocab == 0 or vocab > std.math.maxInt(u32)) return error.InvalidShape;
        const rows = targets.len;
        const total = try std.math.mul(usize, rows, vocab);
        if (base.len != total or quant.len != total) return error.InvalidShape;
        for (targets) |t| {
            if (@as(usize, t) >= vocab) return error.InvalidTarget;
        }
        try self.base_nll.ensureUnusedCapacity(self.allocator, rows);
        try self.quant_nll.ensureUnusedCapacity(self.allocator, rows);
        try self.row_kl.ensureUnusedCapacity(self.allocator, rows);
        for (0..rows) |r| {
            const base_row = base[r * vocab ..][0..vocab];
            const quant_row = quant[r * vocab ..][0..vocab];
            const score = try scoreRow(base_row, quant_row, targets[r]);
            self.base_nll.appendAssumeCapacity(score.base_nll);
            self.quant_nll.appendAssumeCapacity(score.quant_nll);
            self.row_kl.appendAssumeCapacity(score.kl);
            if (score.top1_match) self.top1_matches += 1;
        }
    }

    pub fn nTokens(self: *const SampleAccumulator) usize {
        return self.base_nll.items.len;
    }

    pub fn metrics(self: *const SampleAccumulator) !Metrics {
        return metricsFromSlices(
            self.base_nll.items,
            self.quant_nll.items,
            self.row_kl.items,
            self.top1_matches,
        );
    }

    pub fn evaluate(self: *const SampleAccumulator, opts: BootstrapOptions) !Evaluation {
        return .{
            .metrics = try self.metrics(),
            .bootstrap = try blockBootstrapCi(
                self.allocator,
                self.base_nll.items,
                self.quant_nll.items,
                self.row_kl.items,
                opts,
            ),
        };
    }

    /// Transfer ownership of the per-token arrays to a `TokenSamples`.
    pub fn intoSamples(self: *SampleAccumulator) !TokenSamples {
        const base = try self.base_nll.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(base);
        const quant = try self.quant_nll.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(quant);
        const kl = try self.row_kl.toOwnedSlice(self.allocator);
        const matches = self.top1_matches;
        self.top1_matches = 0;
        return .{
            .allocator = self.allocator,
            .base_nll = base,
            .quant_nll = quant,
            .row_kl = kl,
            .top1_matches = matches,
        };
    }
};

pub fn collectSamples(
    allocator: std.mem.Allocator,
    base_logits: []const f32,
    quant_logits: []const f32,
    shape: LogitsShape,
    targets: []const u32,
) !TokenSamples {
    const total = try shape.checkedLen();
    if (base_logits.len != total or quant_logits.len != total) return error.InvalidShape;
    if (targets.len != shape.rows) return error.InvalidShape;
    for (targets) |t| {
        if (@as(usize, t) >= shape.vocab) return error.InvalidTarget;
    }

    const n = shape.rows;
    const base_nll = try allocator.alloc(f64, n);
    errdefer allocator.free(base_nll);
    const quant_nll = try allocator.alloc(f64, n);
    errdefer allocator.free(quant_nll);
    const row_kl = try allocator.alloc(f64, n);
    errdefer allocator.free(row_kl);

    var matches: usize = 0;
    const vocab = shape.vocab;
    for (0..n) |r| {
        const base_row = base_logits[r * vocab ..][0..vocab];
        const quant_row = quant_logits[r * vocab ..][0..vocab];
        const score = try scoreRow(base_row, quant_row, targets[r]);
        base_nll[r] = score.base_nll;
        quant_nll[r] = score.quant_nll;
        row_kl[r] = score.kl;
        if (score.top1_match) matches += 1;
    }
    return .{
        .allocator = allocator,
        .base_nll = base_nll,
        .quant_nll = quant_nll,
        .row_kl = row_kl,
        .top1_matches = matches,
    };
}

pub fn evaluateLogits(
    allocator: std.mem.Allocator,
    base_logits: []const f32,
    quant_logits: []const f32,
    shape: LogitsShape,
    targets: []const u32,
    opts: BootstrapOptions,
) !Evaluation {
    @setFloatMode(.strict);
    var samples = try collectSamples(allocator, base_logits, quant_logits, shape, targets);
    defer samples.deinit();
    return samples.evaluate(opts);
}

fn metricsFromSlices(
    base_nll: []const f64,
    quant_nll: []const f64,
    row_kl: []const f64,
    top1_matches: usize,
) !Metrics {
    @setFloatMode(.strict);
    const n = base_nll.len;
    if (n == 0) return error.NoSamples;
    if (quant_nll.len != n or row_kl.len != n) return error.InvalidSamples;
    if (top1_matches > n) return error.InvalidSamples;

    var base_sum: f64 = 0.0;
    var quant_sum: f64 = 0.0;
    var kl_sum: f64 = 0.0;
    for (base_nll, quant_nll, row_kl) |b, q, k| {
        base_sum += b;
        quant_sum += q;
        kl_sum += k;
    }
    if (!std.math.isFinite(base_sum) or !std.math.isFinite(quant_sum) or !std.math.isFinite(kl_sum)) {
        return error.NonFiniteResult;
    }
    const n_f: f64 = @floatFromInt(n);
    const base_mean = base_sum / n_f;
    const quant_mean = quant_sum / n_f;
    const mean_kl = kl_sum / n_f;
    const ppl_base = @exp(base_mean);
    const ppl_quant = @exp(quant_mean);
    if (!std.math.isFinite(ppl_base) or !std.math.isFinite(ppl_quant) or ppl_base <= 0.0) {
        return error.NonFiniteResult;
    }
    const ppl_ratio = ppl_quant / ppl_base;
    const top1_agree = @as(f64, @floatFromInt(top1_matches)) / n_f;
    if (!std.math.isFinite(ppl_ratio) or !std.math.isFinite(top1_agree) or !std.math.isFinite(mean_kl)) {
        return error.NonFiniteResult;
    }
    return .{
        .n_tokens = n,
        .ppl_base = ppl_base,
        .ppl_quant = ppl_quant,
        .ppl_ratio = ppl_ratio,
        .mean_kl = mean_kl,
        .top1_agree = top1_agree,
        .top1_matches = top1_matches,
        .base_nll_mean = base_mean,
        .quant_nll_mean = quant_mean,
    };
}

// ---------------------------------------------------------------------------
// Deterministic circular block bootstrap
// ---------------------------------------------------------------------------

fn splitmix64(state: *u64) u64 {
    state.* +%= 0x9e3779b97f4a7c15;
    var z = state.*;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

const PrefixSums = struct {
    base: []f64,
    quant: []f64,
    kl: []f64,
    n: usize,

    fn init(
        allocator: std.mem.Allocator,
        base_nll: []const f64,
        quant_nll: []const f64,
        row_kl: []const f64,
    ) !PrefixSums {
        const n = base_nll.len;
        const base = try allocator.alloc(f64, n + 1);
        errdefer allocator.free(base);
        const quant = try allocator.alloc(f64, n + 1);
        errdefer allocator.free(quant);
        const kl = try allocator.alloc(f64, n + 1);
        errdefer allocator.free(kl);
        base[0] = 0.0;
        quant[0] = 0.0;
        kl[0] = 0.0;
        for (0..n) |i| {
            base[i + 1] = base[i] + base_nll[i];
            quant[i + 1] = quant[i] + quant_nll[i];
            kl[i + 1] = kl[i] + row_kl[i];
        }
        return .{ .base = base, .quant = quant, .kl = kl, .n = n };
    }

    fn deinit(self: *PrefixSums, allocator: std.mem.Allocator) void {
        allocator.free(self.base);
        allocator.free(self.quant);
        allocator.free(self.kl);
    }

    fn blockSum(prefix: []const f64, offset: usize, len: usize, n: usize) f64 {
        if (len >= n) return prefix[n];
        const end = offset + len;
        if (end <= n) return prefix[end] - prefix[offset];
        return (prefix[n] - prefix[offset]) + prefix[end - n];
    }
};

fn quantile(sorted: []const f64, p: f64) f64 {
    if (sorted.len == 1) return sorted[0];
    const pos = p * @as(f64, @floatFromInt(sorted.len - 1));
    const lo_f = @floor(pos);
    const lo: usize = @intFromFloat(lo_f);
    const hi: usize = @min(sorted.len - 1, lo + 1);
    const frac = pos - lo_f;
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

/// Deterministic circular block bootstrap over per-token NLL/KL arrays.
/// The same seed, block length, and sample count reproduce identical CIs.
pub fn blockBootstrapCi(
    allocator: std.mem.Allocator,
    base_nll: []const f64,
    quant_nll: []const f64,
    row_kl: []const f64,
    opts: BootstrapOptions,
) !BootstrapResult {
    @setFloatMode(.strict);
    const n = base_nll.len;
    if (n == 0) return error.InvalidBootstrapInput;
    if (quant_nll.len != n or row_kl.len != n) return error.InvalidBootstrapInput;
    if (opts.samples == 0) return error.InvalidBootstrapSamples;
    if (opts.block_tokens == 0) return error.InvalidBootstrapBlock;
    for (base_nll, quant_nll, row_kl) |b, q, k| {
        if (!std.math.isFinite(b) or !std.math.isFinite(q) or !std.math.isFinite(k)) {
            return error.NonFiniteSamples;
        }
    }

    var prefixes = try PrefixSums.init(allocator, base_nll, quant_nll, row_kl);
    defer prefixes.deinit(allocator);
    const ratio_samples = try allocator.alloc(f64, opts.samples);
    defer allocator.free(ratio_samples);
    const kl_samples = try allocator.alloc(f64, opts.samples);
    defer allocator.free(kl_samples);

    var rng_state: u64 = opts.seed;
    const n_u64: u64 = @intCast(n);
    const n_f: f64 = @floatFromInt(n);
    for (0..opts.samples) |s| {
        var sum_base: f64 = 0.0;
        var sum_quant: f64 = 0.0;
        var sum_kl: f64 = 0.0;
        var filled: usize = 0;
        while (filled < n) {
            const offset: usize = @intCast(splitmix64(&rng_state) % n_u64);
            const len = @min(opts.block_tokens, n - filled);
            sum_base += PrefixSums.blockSum(prefixes.base, offset, len, n);
            sum_quant += PrefixSums.blockSum(prefixes.quant, offset, len, n);
            sum_kl += PrefixSums.blockSum(prefixes.kl, offset, len, n);
            filled += len;
        }
        const ratio = @exp((sum_quant - sum_base) / n_f);
        const mean_kl = sum_kl / n_f;
        if (!std.math.isFinite(ratio) or !std.math.isFinite(mean_kl)) return error.NonFiniteResult;
        ratio_samples[s] = ratio;
        kl_samples[s] = mean_kl;
    }
    std.mem.sort(f64, ratio_samples, {}, std.sort.asc(f64));
    std.mem.sort(f64, kl_samples, {}, std.sort.asc(f64));
    const ratio_low = quantile(ratio_samples, 0.025);
    const ratio_high = quantile(ratio_samples, 0.975);
    const kl_low = quantile(kl_samples, 0.025);
    const kl_high = quantile(kl_samples, 0.975);
    return .{
        .ppl_ratio_ci95 = .{ .low = @min(ratio_low, ratio_high), .high = @max(ratio_low, ratio_high) },
        .mean_kl_ci95 = .{ .low = @min(kl_low, kl_high), .high = @max(kl_low, kl_high) },
        .samples = opts.samples,
        .block_tokens = opts.block_tokens,
        .seed = opts.seed,
    };
}

// ---------------------------------------------------------------------------
// Per-layer QAD delta
// ---------------------------------------------------------------------------

fn layerDeltaFromScore(score: LayerScore, lower_is_better: bool) !LayerDelta {
    if (!std.math.isFinite(score.qad_off) or !std.math.isFinite(score.qad_on)) {
        return error.NonFiniteScores;
    }
    const delta = score.qad_on - score.qad_off;
    const rel_delta = if (score.qad_off != 0.0) delta / @abs(score.qad_off) else 0.0;
    if (!std.math.isFinite(delta) or !std.math.isFinite(rel_delta)) return error.NonFiniteScores;
    const improved = if (lower_is_better) score.qad_on < score.qad_off else score.qad_on > score.qad_off;
    const regressed = if (lower_is_better) score.qad_on > score.qad_off else score.qad_on < score.qad_off;
    return .{
        .layer = score.layer,
        .qad_off = score.qad_off,
        .qad_on = score.qad_on,
        .delta = delta,
        .rel_delta = rel_delta,
        .improved = improved,
        .regressed = regressed,
    };
}

/// Compute QAD-on vs QAD-off deltas from explicitly indexed per-layer scores.
pub fn computeLayerDeltas(
    allocator: std.mem.Allocator,
    scores: []const LayerScore,
    metric: LayerMetric,
) ![]LayerDelta {
    const out = try allocator.alloc(LayerDelta, scores.len);
    errdefer allocator.free(out);
    const lower = metric.lowerIsBetter();
    for (scores, 0..) |score, i| {
        out[i] = try layerDeltaFromScore(score, lower);
    }
    return out;
}

/// Same as `computeLayerDeltas` for score arrays aligned by layer index.
pub fn computeLayerDeltasAligned(
    allocator: std.mem.Allocator,
    qad_off_scores: []const f64,
    qad_on_scores: []const f64,
    metric: LayerMetric,
) ![]LayerDelta {
    if (qad_off_scores.len != qad_on_scores.len) return error.InvalidShape;
    const out = try allocator.alloc(LayerDelta, qad_off_scores.len);
    errdefer allocator.free(out);
    const lower = metric.lowerIsBetter();
    for (qad_off_scores, qad_on_scores, 0..) |off, on, i| {
        out[i] = try layerDeltaFromScore(.{ .layer = i, .qad_off = off, .qad_on = on }, lower);
    }
    return out;
}

pub fn summarizeLayerDeltas(deltas: []const LayerDelta) LayerSummary {
    var improved: usize = 0;
    var regressed: usize = 0;
    var unchanged: usize = 0;
    var sum_delta: f64 = 0.0;
    var sum_abs_delta: f64 = 0.0;
    var sum_rel_delta: f64 = 0.0;
    for (deltas) |d| {
        if (d.improved) {
            improved += 1;
        } else if (d.regressed) {
            regressed += 1;
        } else {
            unchanged += 1;
        }
        sum_delta += d.delta;
        sum_abs_delta += @abs(d.delta);
        sum_rel_delta += d.rel_delta;
    }
    const total = deltas.len;
    const total_f: f64 = @floatFromInt(total);
    const mean_delta = if (total > 0) sum_delta / total_f else 0.0;
    const mean_abs_delta = if (total > 0) sum_abs_delta / total_f else 0.0;
    const mean_rel_delta = if (total > 0) sum_rel_delta / total_f else 0.0;
    const improved_fraction = if (total > 0)
        @as(f64, @floatFromInt(improved)) / total_f
    else
        0.0;
    return .{
        .total_layers = total,
        .improved_layers = improved,
        .regressed_layers = regressed,
        .unchanged_layers = unchanged,
        .mean_delta = mean_delta,
        .mean_abs_delta = mean_abs_delta,
        .mean_rel_delta = mean_rel_delta,
        .improved_fraction = improved_fraction,
        .all_improved = total > 0 and improved == total,
    };
}

// ---------------------------------------------------------------------------
// Bitstream invariance
// ---------------------------------------------------------------------------

/// Matches `qad_v6.QadLinear.bitstreamChecksum`: wrapping sum of bitcast i32 words.
pub fn bitstreamChecksum(words: []const u32) i64 {
    var sum: i64 = 0;
    for (words) |word| {
        const signed: i32 = @bitCast(word);
        sum +%= @as(i64, signed);
    }
    return sum;
}

/// Exact word-by-word invariance check plus the v6-compatible checksum.
pub fn verifyBitstreamInvariance(before: []const u32, after: []const u32) !BitstreamInvariance {
    if (before.len != after.len) return error.InvalidBitstreamShape;
    const checksum_before = bitstreamChecksum(before);
    const checksum_after = bitstreamChecksum(after);
    var first_mismatch: ?usize = null;
    for (before, after, 0..) |b, a, i| {
        if (b != a) {
            first_mismatch = i;
            break;
        }
    }
    return .{
        .invariant = first_mismatch == null and checksum_before == checksum_after,
        .exact_compared = true,
        .words = before.len,
        .checksum_before = checksum_before,
        .checksum_after = checksum_after,
        .first_mismatch = first_mismatch,
    };
}

/// Checksum-only invariance check for callers that only retain sums.
pub fn checksumBitstreamInvariance(
    checksum_before: i64,
    checksum_after: i64,
    words: usize,
) BitstreamInvariance {
    return .{
        .invariant = checksum_before == checksum_after,
        .exact_compared = false,
        .words = words,
        .checksum_before = checksum_before,
        .checksum_after = checksum_after,
        .first_mismatch = null,
    };
}

// ---------------------------------------------------------------------------
// Thresholds and gate report
// ---------------------------------------------------------------------------

pub fn evaluateThresholds(thresholds: Thresholds, metrics: Metrics) bool {
    return metrics.ppl_ratio <= thresholds.max_ppl_ratio and
        metrics.mean_kl <= thresholds.max_mean_kl and
        metrics.top1_agree >= thresholds.min_top1_agree;
}

pub fn computeMetricsDelta(qad_off: Metrics, qad_on: Metrics) MetricsDelta {
    return .{
        .ppl_base = qad_on.ppl_base - qad_off.ppl_base,
        .ppl_quant = qad_on.ppl_quant - qad_off.ppl_quant,
        .ppl_ratio = qad_on.ppl_ratio - qad_off.ppl_ratio,
        .mean_kl = qad_on.mean_kl - qad_off.mean_kl,
        .top1_agree = qad_on.top1_agree - qad_off.top1_agree,
        .base_nll_mean = qad_on.base_nll_mean - qad_off.base_nll_mean,
        .quant_nll_mean = qad_on.quant_nll_mean - qad_off.quant_nll_mean,
    };
}

pub fn evaluateGateChecks(
    criteria: GateCriteria,
    qad_off: Metrics,
    qad_on: Metrics,
    layer_summary: LayerSummary,
    bitstream: BitstreamInvariance,
) GateChecks {
    return .{
        .quality_thresholds = !criteria.require_thresholds or
            evaluateThresholds(criteria.thresholds, qad_on),
        .bitstream_invariant = !criteria.require_bitstream_invariant or bitstream.invariant,
        .kl_improvement = !criteria.require_kl_improvement or
            (qad_off.mean_kl - qad_on.mean_kl >= criteria.min_kl_improvement),
        .ppl_no_regression = !criteria.require_ppl_no_regression or
            (qad_on.ppl_ratio <= qad_off.ppl_ratio),
        .top1_no_regression = !criteria.require_top1_no_regression or
            (qad_on.top1_agree >= qad_off.top1_agree),
        .all_layers_improved = !criteria.require_all_layers_improved or layer_summary.all_improved,
    };
}

/// Combine two precomputed evaluations (base vs QAD-off and base vs QAD-on)
/// with per-layer scores and bitstream evidence into a gate report.
pub fn buildGateReport(
    allocator: std.mem.Allocator,
    qad_off: Evaluation,
    qad_on: Evaluation,
    layer_scores: []const LayerScore,
    bitstream: BitstreamInvariance,
    criteria: GateCriteria,
) !GateReport {
    const layer_deltas = try computeLayerDeltas(allocator, layer_scores, criteria.layer_metric);
    errdefer allocator.free(layer_deltas);
    const layer_summary = summarizeLayerDeltas(layer_deltas);
    const delta = computeMetricsDelta(qad_off.metrics, qad_on.metrics);
    const checks = evaluateGateChecks(criteria, qad_off.metrics, qad_on.metrics, layer_summary, bitstream);
    return .{
        .qad_off = qad_off,
        .qad_on = qad_on,
        .delta = delta,
        .layer_metric = criteria.layer_metric,
        .layer_deltas = layer_deltas,
        .layer_summary = layer_summary,
        .bitstream = bitstream,
        .criteria = criteria,
        .checks = checks,
        .passed = checks.passed(),
    };
}

/// Full-logits gate: evaluate base-vs-QAD-off and base-vs-QAD-on, then build
/// the machine-readable gate report.
pub fn evaluateQadGate(
    allocator: std.mem.Allocator,
    base_logits: []const f32,
    qad_off_logits: []const f32,
    qad_on_logits: []const f32,
    shape: LogitsShape,
    targets: []const u32,
    layer_scores: []const LayerScore,
    bitstream: BitstreamInvariance,
    opts: GateOptions,
) !GateReport {
    const qad_off = try evaluateLogits(allocator, base_logits, qad_off_logits, shape, targets, opts.bootstrap);
    const qad_on = try evaluateLogits(allocator, base_logits, qad_on_logits, shape, targets, opts.bootstrap);
    return buildGateReport(allocator, qad_off, qad_on, layer_scores, bitstream, opts.criteria);
}

// ---------------------------------------------------------------------------
// Machine-readable JSON report
// ---------------------------------------------------------------------------

fn boolStr(b: bool) []const u8 {
    return if (b) "true" else "false";
}

fn appendEvaluationJson(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    name: []const u8,
    eval: Evaluation,
) !void {
    const m = eval.metrics;
    const b = eval.bootstrap;
    try buf.print(allocator, "  \"{s}\": {{\n", .{name});
    try buf.print(allocator, "    \"n_tokens\": {d},\n", .{m.n_tokens});
    try buf.print(allocator, "    \"top1_matches\": {d},\n", .{m.top1_matches});
    try buf.print(allocator, "    \"ppl_base\": {d},\n", .{m.ppl_base});
    try buf.print(allocator, "    \"ppl_quant\": {d},\n", .{m.ppl_quant});
    try buf.print(allocator, "    \"ppl_ratio\": {d},\n", .{m.ppl_ratio});
    try buf.print(allocator, "    \"ppl_ratio_ci95\": [{d}, {d}],\n", .{ b.ppl_ratio_ci95.low, b.ppl_ratio_ci95.high });
    try buf.print(allocator, "    \"mean_kl\": {d},\n", .{m.mean_kl});
    try buf.print(allocator, "    \"mean_kl_ci95\": [{d}, {d}],\n", .{ b.mean_kl_ci95.low, b.mean_kl_ci95.high });
    try buf.print(allocator, "    \"top1_agree\": {d},\n", .{m.top1_agree});
    try buf.print(allocator, "    \"base_nll_mean\": {d},\n", .{m.base_nll_mean});
    try buf.print(allocator, "    \"quant_nll_mean\": {d},\n", .{m.quant_nll_mean});
    try buf.print(allocator, "    \"bootstrap_samples\": {d},\n", .{b.samples});
    try buf.print(allocator, "    \"bootstrap_block_tokens\": {d},\n", .{b.block_tokens});
    try buf.print(allocator, "    \"bootstrap_seed\": {d}\n", .{b.seed});
    try buf.appendSlice(allocator, "  },\n");
}

pub fn appendGateReportJson(
    allocator: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    report: GateReport,
) !void {
    try buf.appendSlice(allocator, "{\n");
    try buf.print(allocator, "  \"schema\": \"{s}\",\n", .{GATE_SCHEMA});
    try appendEvaluationJson(allocator, buf, "qad_off", report.qad_off);
    try appendEvaluationJson(allocator, buf, "qad_on", report.qad_on);

    try buf.appendSlice(allocator, "  \"delta\": {\n");
    try buf.print(allocator, "    \"ppl_base\": {d},\n", .{report.delta.ppl_base});
    try buf.print(allocator, "    \"ppl_quant\": {d},\n", .{report.delta.ppl_quant});
    try buf.print(allocator, "    \"ppl_ratio\": {d},\n", .{report.delta.ppl_ratio});
    try buf.print(allocator, "    \"mean_kl\": {d},\n", .{report.delta.mean_kl});
    try buf.print(allocator, "    \"top1_agree\": {d},\n", .{report.delta.top1_agree});
    try buf.print(allocator, "    \"base_nll_mean\": {d},\n", .{report.delta.base_nll_mean});
    try buf.print(allocator, "    \"quant_nll_mean\": {d}\n", .{report.delta.quant_nll_mean});
    try buf.appendSlice(allocator, "  },\n");

    try buf.appendSlice(allocator, "  \"per_layer\": [\n");
    for (report.layer_deltas, 0..) |d, i| {
        try buf.print(
            allocator,
            "    {{\"layer\": {d}, \"qad_off\": {d}, \"qad_on\": {d}, \"delta\": {d}, \"rel_delta\": {d}, \"improved\": {s}, \"regressed\": {s}}}",
            .{ d.layer, d.qad_off, d.qad_on, d.delta, d.rel_delta, boolStr(d.improved), boolStr(d.regressed) },
        );
        if (i + 1 < report.layer_deltas.len) try buf.appendSlice(allocator, ",");
        try buf.appendSlice(allocator, "\n");
    }
    try buf.appendSlice(allocator, "  ],\n");

    const ls = report.layer_summary;
    try buf.appendSlice(allocator, "  \"per_layer_summary\": {\n");
    try buf.print(allocator, "    \"metric\": \"{s}\",\n", .{report.layer_metric.label()});
    try buf.print(allocator, "    \"lower_is_better\": {s},\n", .{boolStr(report.layer_metric.lowerIsBetter())});
    try buf.print(allocator, "    \"total_layers\": {d},\n", .{ls.total_layers});
    try buf.print(allocator, "    \"improved_layers\": {d},\n", .{ls.improved_layers});
    try buf.print(allocator, "    \"regressed_layers\": {d},\n", .{ls.regressed_layers});
    try buf.print(allocator, "    \"unchanged_layers\": {d},\n", .{ls.unchanged_layers});
    try buf.print(allocator, "    \"mean_delta\": {d},\n", .{ls.mean_delta});
    try buf.print(allocator, "    \"mean_abs_delta\": {d},\n", .{ls.mean_abs_delta});
    try buf.print(allocator, "    \"mean_rel_delta\": {d},\n", .{ls.mean_rel_delta});
    try buf.print(allocator, "    \"improved_fraction\": {d},\n", .{ls.improved_fraction});
    try buf.print(allocator, "    \"all_improved\": {s}\n", .{boolStr(ls.all_improved)});
    try buf.appendSlice(allocator, "  },\n");

    const bs = report.bitstream;
    try buf.appendSlice(allocator, "  \"bitstream\": {\n");
    try buf.print(allocator, "    \"invariant\": {s},\n", .{boolStr(bs.invariant)});
    try buf.print(allocator, "    \"exact_compared\": {s},\n", .{boolStr(bs.exact_compared)});
    try buf.print(allocator, "    \"words\": {d},\n", .{bs.words});
    try buf.print(allocator, "    \"checksum_before\": {d},\n", .{bs.checksum_before});
    try buf.print(allocator, "    \"checksum_after\": {d},\n", .{bs.checksum_after});
    if (bs.first_mismatch) |idx| {
        try buf.print(allocator, "    \"first_mismatch\": {d}\n", .{idx});
    } else {
        try buf.appendSlice(allocator, "    \"first_mismatch\": null\n");
    }
    try buf.appendSlice(allocator, "  },\n");

    const th = report.criteria.thresholds;
    try buf.appendSlice(allocator, "  \"thresholds\": {\n");
    try buf.print(allocator, "    \"max_ppl_ratio\": {d},\n", .{th.max_ppl_ratio});
    try buf.print(allocator, "    \"max_mean_kl\": {d},\n", .{th.max_mean_kl});
    try buf.print(allocator, "    \"min_top1_agree\": {d}\n", .{th.min_top1_agree});
    try buf.appendSlice(allocator, "  },\n");

    const c = report.criteria;
    try buf.appendSlice(allocator, "  \"criteria\": {\n");
    try buf.print(allocator, "    \"layer_metric\": \"{s}\",\n", .{c.layer_metric.label()});
    try buf.print(allocator, "    \"require_thresholds\": {s},\n", .{boolStr(c.require_thresholds)});
    try buf.print(allocator, "    \"require_bitstream_invariant\": {s},\n", .{boolStr(c.require_bitstream_invariant)});
    try buf.print(allocator, "    \"require_kl_improvement\": {s},\n", .{boolStr(c.require_kl_improvement)});
    try buf.print(allocator, "    \"min_kl_improvement\": {d},\n", .{c.min_kl_improvement});
    try buf.print(allocator, "    \"require_ppl_no_regression\": {s},\n", .{boolStr(c.require_ppl_no_regression)});
    try buf.print(allocator, "    \"require_top1_no_regression\": {s},\n", .{boolStr(c.require_top1_no_regression)});
    try buf.print(allocator, "    \"require_all_layers_improved\": {s}\n", .{boolStr(c.require_all_layers_improved)});
    try buf.appendSlice(allocator, "  },\n");

    const ck = report.checks;
    try buf.appendSlice(allocator, "  \"checks\": {\n");
    try buf.print(allocator, "    \"quality_thresholds\": {s},\n", .{boolStr(ck.quality_thresholds)});
    try buf.print(allocator, "    \"bitstream_invariant\": {s},\n", .{boolStr(ck.bitstream_invariant)});
    try buf.print(allocator, "    \"kl_improvement\": {s},\n", .{boolStr(ck.kl_improvement)});
    try buf.print(allocator, "    \"ppl_no_regression\": {s},\n", .{boolStr(ck.ppl_no_regression)});
    try buf.print(allocator, "    \"top1_no_regression\": {s},\n", .{boolStr(ck.top1_no_regression)});
    try buf.print(allocator, "    \"all_layers_improved\": {s}\n", .{boolStr(ck.all_layers_improved)});
    try buf.appendSlice(allocator, "  },\n");

    try buf.print(allocator, "  \"pass\": {s}\n", .{boolStr(report.passed)});
    try buf.appendSlice(allocator, "}\n");
}

pub fn renderGateReportJson(allocator: std.mem.Allocator, report: GateReport) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(allocator);
    try appendGateReportJson(allocator, &buf, report);
    return try buf.toOwnedSlice(allocator);
}

pub fn writeGateReportJsonFile(
    io: std.Io,
    allocator: std.mem.Allocator,
    path: []const u8,
    report: GateReport,
) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    try appendGateReportJson(allocator, &buf, report);
    if (std.fs.path.isAbsolute(path)) {
        const file = try std.Io.Dir.createFileAbsolute(io, path, .{});
        defer file.close(io);
        try file.writeStreamingAll(io, buf.items);
    } else {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.items });
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn expectClose(actual: f64, expected: f64, tol: f64) !void {
    try testing.expectApproxEqAbs(expected, actual, tol);
}

fn jsonNumber(value: std.json.Value) !f64 {
    return switch (value) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        .number_string => |s| std.fmt.parseFloat(f64, s),
        else => error.UnexpectedJsonType,
    };
}

test "synthetic logits produce exact PPL KL and top-1" {
    const allocator = testing.allocator;
    // Row 0: base [0,0], quant [0,0], target 0 -> identical (nll ln2, KL 0, top-1 agree).
    // Row 1: base [0,0], quant [0,1], target 1
    //   -> base nll ln2, quant nll ln(1+e)-1, KL = ln(1+e)-ln2-1/2, top-1 disagree.
    const base = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const quant = [_]f32{ 0.0, 0.0, 0.0, 1.0 };
    const targets = [_]u32{ 0, 1 };
    const shape: LogitsShape = .{ .rows = 2, .vocab = 2 };

    const bs0 = try rowStats(base[0..2]);
    const qs0 = try rowStats(quant[0..2]);
    try expectClose(bs0.lse, @log(@as(f64, 2.0)), 1e-12);
    try expectClose(qs0.lse, @log(@as(f64, 2.0)), 1e-12);
    try testing.expectEqual(@as(u32, 0), bs0.top1);
    try testing.expectEqual(@as(u32, 0), qs0.top1);
    try expectClose(try nllAt(base[0..2], bs0.lse, 0), @log(@as(f64, 2.0)), 1e-12);
    try testing.expectEqual(@as(f64, 0.0), try klRowStats(base[0..2], bs0.lse, quant[0..2], qs0.lse));

    const bs1 = try rowStats(base[2..4]);
    const qs1 = try rowStats(quant[2..4]);
    const one_plus_e = 1.0 + @exp(@as(f64, 1.0));
    try expectClose(qs1.lse, @log(one_plus_e), 1e-12);
    try testing.expectEqual(@as(u32, 0), bs1.top1);
    try testing.expectEqual(@as(u32, 1), qs1.top1);
    try expectClose(try nllAt(quant[2..4], qs1.lse, 1), @log(one_plus_e) - 1.0, 1e-12);
    const kl1 = try klRow(base[2..4], quant[2..4]);
    try expectClose(kl1, @log(one_plus_e) - @log(@as(f64, 2.0)) - 0.5, 1e-12);

    const eval = try evaluateLogits(
        allocator,
        &base,
        &quant,
        shape,
        &targets,
        .{ .samples = 32, .block_tokens = 64, .seed = 7 },
    );

    const expected_base_nll = @log(@as(f64, 2.0));
    const expected_quant_mean = (expected_base_nll + (@log(one_plus_e) - 1.0)) / 2.0;
    const expected_mean_kl = kl1 / 2.0;
    const expected_ppl_base = @exp(expected_base_nll);
    const expected_ppl_quant = @exp(expected_quant_mean);
    try expectClose(eval.metrics.ppl_base, expected_ppl_base, 1e-12);
    try expectClose(eval.metrics.ppl_quant, expected_ppl_quant, 1e-12);
    try expectClose(eval.metrics.ppl_ratio, expected_ppl_quant / expected_ppl_base, 1e-12);
    try expectClose(eval.metrics.mean_kl, expected_mean_kl, 1e-12);
    try expectClose(eval.metrics.top1_agree, 0.5, 1e-12);
    try expectClose(eval.metrics.base_nll_mean, expected_base_nll, 1e-12);
    try expectClose(eval.metrics.quant_nll_mean, expected_quant_mean, 1e-12);
    try testing.expectEqual(@as(usize, 2), eval.metrics.n_tokens);
    try testing.expectEqual(@as(usize, 1), eval.metrics.top1_matches);
    try testing.expect(eval.bootstrap.ppl_ratio_ci95.low <= eval.bootstrap.ppl_ratio_ci95.high);
    try testing.expect(eval.bootstrap.mean_kl_ci95.low <= eval.bootstrap.mean_kl_ci95.high);
    try testing.expectEqual(@as(u64, 7), eval.bootstrap.seed);

    // Chunked accumulation produces identical metrics and bootstrap draws.
    var acc = SampleAccumulator.init(allocator);
    defer acc.deinit();
    try acc.appendRows(base[0..2], quant[0..2], 2, targets[0..1]);
    try acc.appendRows(base[2..4], quant[2..4], 2, targets[1..2]);
    const acc_eval = try acc.evaluate(.{ .samples = 32, .block_tokens = 64, .seed = 7 });
    try testing.expectEqual(eval.metrics.n_tokens, acc_eval.metrics.n_tokens);
    try testing.expectEqual(eval.metrics.ppl_ratio, acc_eval.metrics.ppl_ratio);
    try testing.expectEqual(eval.metrics.mean_kl, acc_eval.metrics.mean_kl);
    try testing.expectEqual(eval.metrics.top1_agree, acc_eval.metrics.top1_agree);
    try testing.expectEqual(eval.bootstrap.ppl_ratio_ci95.low, acc_eval.bootstrap.ppl_ratio_ci95.low);
    try testing.expectEqual(eval.bootstrap.mean_kl_ci95.high, acc_eval.bootstrap.mean_kl_ci95.high);

    // Transfer from accumulator to owned samples preserves exact stats.
    var transferred = try acc.intoSamples();
    defer transferred.deinit();
    const transferred_eval = try transferred.evaluate(.{ .samples = 32, .block_tokens = 64, .seed = 7 });
    try testing.expectEqual(eval.metrics.ppl_ratio, transferred_eval.metrics.ppl_ratio);
    try testing.expectEqual(eval.metrics.mean_kl, transferred_eval.metrics.mean_kl);

    // Top-1 tie keeps the first index.
    const tie = [_]f32{ 2.0, 2.0, 1.0 };
    try testing.expectEqual(@as(u32, 0), (try rowStats(&tie)).top1);

    // Explicit validation errors.
    try testing.expectError(error.InvalidShape, rowStats(&[_]f32{}));
    const nan_row = [_]f32{ 0.0, std.math.nan(f32) };
    try testing.expectError(error.NonFiniteLogits, rowStats(&nan_row));
    try testing.expectError(error.InvalidTarget, nllAt(base[0..2], bs0.lse, 2));
    try testing.expectError(error.InvalidTarget, collectSamples(allocator, &base, &quant, shape, &[_]u32{ 0, 2 }));
    try testing.expectError(error.InvalidShape, collectSamples(allocator, base[0..3], &quant, shape, &targets));
    try testing.expectError(error.InvalidShape, collectSamples(allocator, &base, &quant, .{ .rows = 0, .vocab = 2 }, &targets));
}

test "bootstrap CI is deterministic under seed" {
    const allocator = testing.allocator;
    var base: [192]f64 = undefined;
    var quant: [192]f64 = undefined;
    var kl: [192]f64 = undefined;
    for (0..192) |i| {
        base[i] = 1.0 + @as(f64, @floatFromInt(i % 7)) * 0.01;
        quant[i] = base[i] + 0.05 + @as(f64, @floatFromInt(i % 11)) * 0.002;
        kl[i] = 0.01 + @as(f64, @floatFromInt(i % 5)) * 0.004;
    }
    const opts: BootstrapOptions = .{ .samples = 256, .block_tokens = 64, .seed = 0x1234_5678_9abc_def0 };
    const a = try blockBootstrapCi(allocator, &base, &quant, &kl, opts);
    const b = try blockBootstrapCi(allocator, &base, &quant, &kl, opts);
    try testing.expectEqual(a.ppl_ratio_ci95.low, b.ppl_ratio_ci95.low);
    try testing.expectEqual(a.ppl_ratio_ci95.high, b.ppl_ratio_ci95.high);
    try testing.expectEqual(a.mean_kl_ci95.low, b.mean_kl_ci95.low);
    try testing.expectEqual(a.mean_kl_ci95.high, b.mean_kl_ci95.high);
    try testing.expectEqual(a.seed, b.seed);
    try testing.expectEqual(a.samples, b.samples);
    try testing.expectEqual(a.block_tokens, b.block_tokens);

    const other_seed = try blockBootstrapCi(allocator, &base, &quant, &kl, .{ .samples = 256, .block_tokens = 64, .seed = 0x0fed_cba9_8765_4321 });
    try testing.expect(
        other_seed.ppl_ratio_ci95.low != a.ppl_ratio_ci95.low or
            other_seed.ppl_ratio_ci95.high != a.ppl_ratio_ci95.high or
            other_seed.mean_kl_ci95.low != a.mean_kl_ci95.low or
            other_seed.mean_kl_ci95.high != a.mean_kl_ci95.high,
    );
    try testing.expect(a.ppl_ratio_ci95.low <= a.ppl_ratio_ci95.high);
    try testing.expect(a.mean_kl_ci95.low <= a.mean_kl_ci95.high);
    try testing.expect(a.ppl_ratio_ci95.low > 1.0);

    // A single sample with one full block equals the exact full-circle statistic.
    const one = try blockBootstrapCi(allocator, base[0..64], quant[0..64], kl[0..64], .{ .samples = 1, .block_tokens = 64, .seed = 99 });
    var mean_diff: f64 = 0.0;
    var mean_kl: f64 = 0.0;
    for (0..64) |i| {
        mean_diff += (quant[i] - base[i]) / 64.0;
        mean_kl += kl[i] / 64.0;
    }
    try expectClose(one.ppl_ratio_ci95.low, @exp(mean_diff), 1e-12);
    try expectClose(one.ppl_ratio_ci95.high, @exp(mean_diff), 1e-12);
    try expectClose(one.mean_kl_ci95.low, mean_kl, 1e-12);
    try expectClose(one.mean_kl_ci95.high, mean_kl, 1e-12);
    // A block larger than the series degenerates to the full-circle statistic too.
    const wrap = try blockBootstrapCi(allocator, base[0..40], quant[0..40], kl[0..40], .{ .samples = 8, .block_tokens = 64, .seed = 5 });
    try expectClose(wrap.ppl_ratio_ci95.low, wrap.ppl_ratio_ci95.high, 1e-12);
    try expectClose(wrap.mean_kl_ci95.low, wrap.mean_kl_ci95.high, 1e-12);

    // Validation errors.
    try testing.expectError(error.InvalidBootstrapSamples, blockBootstrapCi(allocator, &base, &quant, &kl, .{ .samples = 0 }));
    try testing.expectError(error.InvalidBootstrapBlock, blockBootstrapCi(allocator, &base, &quant, &kl, .{ .block_tokens = 0 }));
    try testing.expectError(error.InvalidBootstrapInput, blockBootstrapCi(allocator, base[0..0], quant[0..0], kl[0..0], opts));
    try testing.expectError(error.InvalidBootstrapInput, blockBootstrapCi(allocator, base[0..10], quant[0..9], kl[0..10], opts));
    var bad = base;
    bad[3] = std.math.nan(f64);
    try testing.expectError(error.NonFiniteSamples, blockBootstrapCi(allocator, &bad, &quant, &kl, opts));
}

test "per-layer QAD delta and summary" {
    const allocator = testing.allocator;
    const scores = [_]LayerScore{
        .{ .layer = 0, .qad_off = 0.20, .qad_on = 0.10 },
        .{ .layer = 1, .qad_off = 0.10, .qad_on = 0.40 },
        .{ .layer = 2, .qad_off = 0.05, .qad_on = 0.05 },
    };
    const deltas = try computeLayerDeltas(allocator, &scores, .held_out_loss);
    defer allocator.free(deltas);
    try testing.expectEqual(@as(usize, 3), deltas.len);
    try testing.expectEqual(@as(usize, 0), deltas[0].layer);
    try expectClose(deltas[0].delta, -0.10, 1e-15);
    try expectClose(deltas[0].rel_delta, -0.5, 1e-15);
    try testing.expect(deltas[0].improved);
    try testing.expect(!deltas[0].regressed);
    try expectClose(deltas[1].delta, 0.30, 1e-15);
    try expectClose(deltas[1].rel_delta, 3.0, 1e-15);
    try testing.expect(!deltas[1].improved);
    try testing.expect(deltas[1].regressed);
    try expectClose(deltas[2].delta, 0.0, 0.0);
    try testing.expect(!deltas[2].improved);
    try testing.expect(!deltas[2].regressed);

    const summary = summarizeLayerDeltas(deltas);
    try testing.expectEqual(@as(usize, 3), summary.total_layers);
    try testing.expectEqual(@as(usize, 1), summary.improved_layers);
    try testing.expectEqual(@as(usize, 1), summary.regressed_layers);
    try testing.expectEqual(@as(usize, 1), summary.unchanged_layers);
    try expectClose(summary.mean_delta, 0.20 / 3.0, 1e-15);
    try expectClose(summary.mean_abs_delta, 0.40 / 3.0, 1e-15);
    try expectClose(summary.mean_rel_delta, 2.5 / 3.0, 1e-15);
    try expectClose(summary.improved_fraction, 1.0 / 3.0, 1e-15);
    try testing.expect(!summary.all_improved);

    const aligned = try computeLayerDeltasAligned(allocator, &[_]f64{ 0.2, 0.1 }, &[_]f64{ 0.1, 0.2 }, .held_out_kl);
    defer allocator.free(aligned);
    try testing.expect(aligned[0].improved);
    try testing.expect(aligned[1].regressed);
    try testing.expectEqual(@as(usize, 1), aligned[1].layer);

    const top1_deltas = try computeLayerDeltas(allocator, &[_]LayerScore{
        .{ .layer = 3, .qad_off = 0.80, .qad_on = 0.85 },
        .{ .layer = 4, .qad_off = 0.90, .qad_on = 0.95 },
    }, .top1_agree);
    defer allocator.free(top1_deltas);
    try testing.expect(top1_deltas[0].improved);
    try testing.expect(top1_deltas[1].improved);
    const top1_summary = summarizeLayerDeltas(top1_deltas);
    try testing.expect(top1_summary.all_improved);
    try testing.expectEqual(@as(usize, 2), top1_summary.improved_layers);

    const zero_off = try computeLayerDeltas(allocator, &[_]LayerScore{
        .{ .layer = 0, .qad_off = 0.0, .qad_on = 1.0 },
    }, .held_out_loss);
    defer allocator.free(zero_off);
    try expectClose(zero_off[0].rel_delta, 0.0, 0.0);

    const empty = summarizeLayerDeltas(&[_]LayerDelta{});
    try testing.expectEqual(@as(usize, 0), empty.total_layers);
    try testing.expect(!empty.all_improved);

    try testing.expectError(error.InvalidShape, computeLayerDeltasAligned(allocator, &[_]f64{1.0}, &[_]f64{}, .held_out_loss));
    try testing.expectError(error.NonFiniteScores, computeLayerDeltas(allocator, &[_]LayerScore{
        .{ .layer = 0, .qad_off = std.math.nan(f64), .qad_on = 0.0 },
    }, .held_out_loss));
}

test "bitstream invariance exact and checksum" {
    const words = [_]u32{ 1, 0xFFFF_FFFF, 0x8000_0000 };
    // 1 + (-1) + (-2147483648) = -2147483648.
    try testing.expectEqual(@as(i64, -2147483648), bitstreamChecksum(&words));

    const same = try verifyBitstreamInvariance(&words, &words);
    try testing.expect(same.invariant);
    try testing.expect(same.exact_compared);
    try testing.expectEqual(@as(?usize, null), same.first_mismatch);
    try testing.expectEqual(@as(usize, 3), same.words);
    try testing.expectEqual(@as(i64, -2147483648), same.checksum_before);
    try testing.expectEqual(@as(i64, -2147483648), same.checksum_after);

    // Same checksum but different word order: exact invariance still fails.
    const swapped = [_]u32{ 2, 1 };
    const before = [_]u32{ 1, 2 };
    const exact = try verifyBitstreamInvariance(&before, &swapped);
    try testing.expect(!exact.invariant);
    try testing.expect(exact.exact_compared);
    try testing.expectEqual(@as(?usize, 0), exact.first_mismatch);
    try testing.expectEqual(exact.checksum_before, exact.checksum_after);
    try testing.expectEqual(@as(i64, 3), exact.checksum_before);

    const cs_ok = checksumBitstreamInvariance(3, 3, 2);
    try testing.expect(cs_ok.invariant);
    try testing.expect(!cs_ok.exact_compared);
    try testing.expectEqual(@as(?usize, null), cs_ok.first_mismatch);
    const cs_bad = checksumBitstreamInvariance(3, 4, 2);
    try testing.expect(!cs_bad.invariant);

    try testing.expectError(error.InvalidBitstreamShape, verifyBitstreamInvariance(&before, &[_]u32{1}));
}

test "QAD-on vs QAD-off gate report is machine-readable" {
    const allocator = testing.allocator;
    // Base and QAD-on are identical (perfect quality); QAD-off disagrees with base.
    const base = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const qad_off = [_]f32{ 0.0, 1.0, 0.0, 1.0 };
    const qad_on = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const targets = [_]u32{ 0, 1 };
    const shape: LogitsShape = .{ .rows = 2, .vocab = 2 };
    const layer_scores = [_]LayerScore{
        .{ .layer = 0, .qad_off = 0.30, .qad_on = 0.10 },
        .{ .layer = 1, .qad_off = 0.20, .qad_on = 0.20 },
    };
    const codes_before = [_]u32{ 7, 11, 13 };
    const codes_after = [_]u32{ 7, 11, 13 };
    const bitstream = try verifyBitstreamInvariance(&codes_before, &codes_after);
    const opts: GateOptions = .{
        .bootstrap = .{ .samples = 64, .block_tokens = 64, .seed = 0xabc },
        .criteria = .{},
    };
    var report = try evaluateQadGate(
        allocator,
        &base,
        &qad_off,
        &qad_on,
        shape,
        &targets,
        &layer_scores,
        bitstream,
        opts,
    );
    defer report.deinit(allocator);

    try testing.expect(report.passed);
    try testing.expect(report.checks.passed());
    try testing.expect(report.checks.quality_thresholds);
    try testing.expect(report.checks.bitstream_invariant);
    try testing.expect(report.checks.kl_improvement);
    try testing.expect(report.checks.ppl_no_regression);
    try testing.expect(report.checks.top1_no_regression);
    try testing.expect(report.checks.all_layers_improved);
    try expectClose(report.qad_on.metrics.ppl_ratio, 1.0, 1e-12);
    try expectClose(report.qad_on.metrics.mean_kl, 0.0, 1e-12);
    try expectClose(report.qad_on.metrics.top1_agree, 1.0, 1e-12);
    try testing.expect(report.qad_off.metrics.mean_kl > report.qad_on.metrics.mean_kl);
    try testing.expect(report.delta.mean_kl < 0.0);
    try testing.expectEqual(@as(usize, 2), report.layer_deltas.len);
    try testing.expect(report.layer_deltas[0].improved);
    try testing.expect(!report.layer_deltas[0].regressed);
    try testing.expect(!report.layer_deltas[1].improved);
    try testing.expect(!report.layer_deltas[1].regressed);
    try testing.expectEqual(@as(usize, 1), report.layer_summary.improved_layers);
    try testing.expectEqual(@as(usize, 1), report.layer_summary.unchanged_layers);
    try testing.expect(!report.layer_summary.all_improved);

    const json = try renderGateReportJson(allocator, report);
    defer allocator.free(json);

    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json, .{});
    defer parsed.deinit();
    try testing.expect(parsed.value == .object);
    const obj = parsed.value.object;
    try testing.expectEqualStrings(GATE_SCHEMA, obj.get("schema").?.string);
    try testing.expect(obj.get("pass").?.bool);
    try testing.expect(obj.get("qad_off").? == .object);
    try testing.expect(obj.get("qad_on").? == .object);
    try testing.expect(obj.get("delta").? == .object);
    try testing.expect(obj.get("per_layer").? == .array);
    try testing.expect(obj.get("per_layer_summary").? == .object);
    try testing.expect(obj.get("bitstream").? == .object);
    try testing.expect(obj.get("thresholds").? == .object);
    try testing.expect(obj.get("criteria").? == .object);
    try testing.expect(obj.get("checks").? == .object);

    const on_obj = obj.get("qad_on").?.object;
    try expectClose(try jsonNumber(on_obj.get("ppl_ratio").?), 1.0, 1e-12);
    try expectClose(try jsonNumber(on_obj.get("mean_kl").?), 0.0, 1e-12);
    try expectClose(try jsonNumber(on_obj.get("top1_agree").?), 1.0, 1e-12);
    try testing.expectEqual(@as(i64, 2), on_obj.get("n_tokens").?.integer);
    try testing.expectEqual(@as(i64, 64), on_obj.get("bootstrap_samples").?.integer);
    try testing.expectEqual(@as(i64, 64), on_obj.get("bootstrap_block_tokens").?.integer);
    try testing.expectEqual(@as(i64, 0xabc), on_obj.get("bootstrap_seed").?.integer);

    const delta_obj = obj.get("delta").?.object;
    try testing.expect((try jsonNumber(delta_obj.get("mean_kl").?)) < 0.0);
    const layers = obj.get("per_layer").?.array.items;
    try testing.expectEqual(@as(usize, 2), layers.len);
    try testing.expectEqual(@as(i64, 0), layers[0].object.get("layer").?.integer);
    try testing.expect(layers[0].object.get("improved").?.bool);
    try testing.expect(!layers[1].object.get("improved").?.bool);
    const summary_obj = obj.get("per_layer_summary").?.object;
    try testing.expectEqualStrings("held_out_loss", summary_obj.get("metric").?.string);
    try testing.expectEqual(@as(i64, 1), summary_obj.get("improved_layers").?.integer);
    try testing.expectEqual(@as(i64, 1), summary_obj.get("unchanged_layers").?.integer);
    const bitstream_obj = obj.get("bitstream").?.object;
    try testing.expect(bitstream_obj.get("invariant").?.bool);
    try testing.expect(bitstream_obj.get("first_mismatch").? == .null);
    const checks_obj = obj.get("checks").?.object;
    try testing.expect(checks_obj.get("quality_thresholds").?.bool);
    try testing.expect(checks_obj.get("bitstream_invariant").?.bool);
    try testing.expect(checks_obj.get("kl_improvement").?.bool);

    // A gate failure is also machine-readable: non-invariant bitstream and
    // a required all-layer improvement.
    const bad_codes_after = [_]u32{ 7, 11, 14 };
    const bad_bitstream = try verifyBitstreamInvariance(&codes_before, &bad_codes_after);
    var fail_report = try evaluateQadGate(
        allocator,
        &base,
        &qad_off,
        &qad_on,
        shape,
        &targets,
        &layer_scores,
        bad_bitstream,
        .{
            .bootstrap = .{ .samples = 16, .block_tokens = 64, .seed = 1 },
            .criteria = .{ .require_all_layers_improved = true },
        },
    );
    defer fail_report.deinit(allocator);
    try testing.expect(!fail_report.passed);
    try testing.expect(!fail_report.checks.bitstream_invariant);
    try testing.expect(!fail_report.checks.all_layers_improved);
    const fail_json = try renderGateReportJson(allocator, fail_report);
    defer allocator.free(fail_json);
    var fail_parsed = try std.json.parseFromSlice(std.json.Value, allocator, fail_json, .{});
    defer fail_parsed.deinit();
    try testing.expect(!fail_parsed.value.object.get("pass").?.bool);
    try testing.expect(!fail_parsed.value.object.get("bitstream").?.object.get("invariant").?.bool);
    try testing.expectEqual(@as(i64, 2), fail_parsed.value.object.get("bitstream").?.object.get("first_mismatch").?.integer);
    try testing.expect(!fail_parsed.value.object.get("checks").?.object.get("bitstream_invariant").?.bool);
    try testing.expect(!fail_parsed.value.object.get("checks").?.object.get("all_layers_improved").?.bool);

    // QAD-on worse than QAD-off must fail improvement checks.
    var regression_report = try evaluateQadGate(
        allocator,
        &base,
        &qad_on,
        &qad_off,
        shape,
        &targets,
        &layer_scores,
        bitstream,
        .{ .bootstrap = .{ .samples = 16, .block_tokens = 64, .seed = 1 } },
    );
    defer regression_report.deinit(allocator);
    try testing.expect(!regression_report.passed);
    try testing.expect(!regression_report.checks.kl_improvement);
    try testing.expect(!regression_report.checks.ppl_no_regression);
    try testing.expect(!regression_report.checks.top1_no_regression);
    try testing.expect(!regression_report.checks.quality_thresholds);

    // Threshold boundaries are inclusive.
    const prod = Thresholds{};
    const good_metrics = Metrics{
        .n_tokens = 100,
        .ppl_base = 2.0,
        .ppl_quant = 2.12,
        .ppl_ratio = 1.06,
        .mean_kl = 0.08,
        .top1_agree = 0.90,
        .top1_matches = 90,
        .base_nll_mean = 0.693,
        .quant_nll_mean = 0.751,
    };
    try testing.expect(evaluateThresholds(prod, good_metrics));
    var worse = good_metrics;
    worse.ppl_ratio = 1.06 + 1e-9;
    try testing.expect(!evaluateThresholds(prod, worse));
    worse = good_metrics;
    worse.mean_kl = 0.08 + 1e-9;
    try testing.expect(!evaluateThresholds(prod, worse));
    worse = good_metrics;
    worse.top1_agree = 0.90 - 1e-9;
    try testing.expect(!evaluateThresholds(prod, worse));

    // File writer produces the same valid report on disk.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const out_path = try std.fmt.allocPrint(allocator, "{s}/qad_gate.json", .{path_buf[0..dir_len]});
    defer allocator.free(out_path);
    try writeGateReportJsonFile(std.testing.io, allocator, out_path, report);
    const raw = try tmp.dir.readFileAlloc(std.testing.io, "qad_gate.json", allocator, .limited(64 * 1024));
    defer allocator.free(raw);
    var disk_parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer disk_parsed.deinit();
    try testing.expect(disk_parsed.value.object.get("pass").?.bool);
    try testing.expectEqualStrings(GATE_SCHEMA, disk_parsed.value.object.get("schema").?.string);
}
