// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Generic layer-wise QAD driver ported from the production HI2 v6 streaming
//! layer QAD loop (`hi2/streaming_v6.py`, QAD block around lines 2865-3303).
//!
//! The engine owns the policy and leaves model execution to callbacks:
//!
//! - Validation split: sequences `[0, train_count)` train and the final
//!   `val_count` sequences are held out. `validationSplit` ports the exact
//!   production rule (`qad_val` capped at `max(1, n_sequences // 8)` when
//!   `n_sequences >= 4`, else zero). With no held-out split, the layer is
//!   accepted unconditionally, matching production.
//! - Snapshot: trainable parameter buffers are copied byte-for-byte before
//!   base validation. The base held-out MSE is evaluated on that PTQ state.
//! - Micro-batches: each optimizer step consumes `batch` sequences per
//!   micro-batch times `accum` micro-batches, drawn from deterministic shuffled
//!   epochs (`seed = 0x5A17 + layer_index` by default). The microbatch hook
//!   receives the sequence indices and `loss_scale = 1 / total_sequences`,
//!   writes gradients into the supplied parameter `grad` slices, and returns
//!   the scaled loss contribution. The engine zeroes gradients before the
//!   first micro-batch and accumulates across the whole step.
//! - Optimizer: `qad_engine.AdamW` with `eps = 1e-12`, `weight_decay = 0`,
//!   explicit `scale` / `lut` / `norm` learning-rate groups, cosine annealing
//!   with `eta_min = 0.1 * lr_scale`, and global gradient-norm clipping at
//!   `1.0`.
//! - Non-finite handling: a non-finite loss or gradient skips the step.
//!   Parameter data is snapshotted before each optimizer update and restored
//!   byte-for-byte if the update produces a non-finite value (rolled back).
//!   A skipped step still advances the cosine schedule, matching the torch
//!   scheduler/AdamW split in the reference.
//! - Per-step clamp: after a committed update the optional `clamp` hook runs
//!   (porting `qm.clamp_params()` / `be.clamp_params()`) followed by explicit
//!   per-parameter bounds from `Param`.
//! - Accept/reject: post held-out MSE is evaluated after training. With a
//!   held-out split, the layer is accepted only when `post_val_mse` is finite
//!   and strictly below `base_val_mse`; otherwise all trainable parameters are
//!   restored from the PTQ snapshot byte-for-byte. The `export` callback runs
//!   only when accepted. The `propagate` callback runs after the decision
//!   (caller passes null for the last layer).
//! - Report: `base_val_mse`, `post_val_mse`, `accepted`, `skipped_steps` and a
//!   deterministic `checksum` (FNV-1a over the trainable parameter bytes after
//!   the decision, or an optional model-specific checksum hook).
//!
//! The module is std-only apart from the relative import of the std-only
//! `qad_engine.zig`, so its gate is a plain standalone test:
//!   zig test src/quantizer/port/qad_layerwise.zig

const std = @import("std");
const Allocator = std.mem.Allocator;
const qe = @import("qad_engine.zig");

/// Production streaming v6 QAD AdamW epsilon (`STREAM_QAD_ADAM_EPS`).
pub const ADAM_EPS: f32 = 1e-12;
/// Production streaming v6 QAD global gradient-norm clip.
pub const CLIP_NORM: f32 = 1.0;
/// `CosineAnnealingLR(..., eta_min=lr_s * 0.1)`.
pub const ETA_MIN_FRAC: f32 = 0.1;
/// `default_qad_lr_v6`: `5e-4` at or below `2.75` bpw, `1e-4` above.
pub const TARGET_BPW_LOW_LR: f64 = 5e-4;
pub const TARGET_BPW_HIGH_LR: f64 = 1e-4;
pub const TARGET_BPW_THRESHOLD: f64 = 2.75;
/// Default LUT group learning rate (`qad_lr_cb`).
pub const DEFAULT_LR_LUT: f32 = 1e-2;
/// Production torch generator seed base (`0x5A17 + layer_index`).
pub const RNG_SEED_BASE: u64 = 0x5A17;

pub const ParamGroup = enum { scale, lut, norm };

pub const Param = struct {
    group: ParamGroup,
    /// Trainable data updated in place.
    data: []f32,
    /// Gradient buffer accumulated by the microbatch hook and consumed by the
    /// optimizer. Its length must equal `data.len`.
    grad: []f32,
    name: []const u8 = "",
    /// Optional per-parameter base learning rate (overrides the group default
    /// so mixed-codec blocks can keep high-codec projections at <= 1e-4).
    lr_override: ?f32 = null,
    min_value: ?f32 = null,
    max_value: ?f32 = null,
    min_values: ?[]const f32 = null,
    max_values: ?[]const f32 = null,
};

pub const ResolvedLrs = struct {
    scale: f32,
    lut: f32,
    norm: f32,
};

pub const Config = struct {
    layer_index: usize = 0,
    steps: usize = 64,
    /// Sequences per micro-batch (`qad_batch` when `accum == 1`).
    batch: usize = 4,
    /// Micro-batches accumulated before each optimizer step (`qad.py accum`).
    accum: usize = 1,
    /// Requested held-out validation sequences (`qad_val`); the production
    /// split may cap this at `max(1, n_sequences // 8)`.
    val: usize = 8,
    target_bpw: f64 = 3.0,
    /// Scale (and default norm) learning rate; null selects
    /// `defaultQadLrV6(target_bpw)`.
    lr_scale: ?f32 = null,
    lr_lut: f32 = DEFAULT_LR_LUT,
    /// Norm learning rate; null folds norms into the scale group like
    /// `streaming_v6.py`.
    lr_norm: ?f32 = null,
    /// Global `CosineAnnealingLR(..., eta_min=lr_scale * frac)` floor shared
    /// by all parameter groups, matching the production torch scheduler.
    eta_min_frac: f32 = ETA_MIN_FRAC,
    clip_norm: f32 = CLIP_NORM,
    adam_eps: f32 = ADAM_EPS,
    weight_decay: f32 = 0.0,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    /// Optional L2 trust-region penalty (`l2_reg * (p - p_ptq)`) added to
    /// gradients before clipping and optimizer update (0 disables).
    l2_reg: f32 = 0.0,
    /// Optional periodic held-out MSE evaluation interval (`0` evaluates only
    /// at the end; `> 0` keeps the best checkpoint and rolls back byte-for-byte
    /// if `best_val_mse >= base_val_mse`).
    eval_every: usize = 0,
    /// Added to `layer_index`; default is `RNG_SEED_BASE + layer_index`.
    seed: u64 = RNG_SEED_BASE,

    pub fn resolvedLrs(self: Config) ResolvedLrs {
        const scale = self.lr_scale orelse defaultQadLrV6(self.target_bpw);
        return .{
            .scale = scale,
            .lut = self.lr_lut,
            .norm = self.lr_norm orelse scale,
        };
    }

    pub fn resolvedEtaMin(self: Config) f32 {
        return self.resolvedLrs().scale * self.eta_min_frac;
    }

    pub fn validate(self: Config) !void {
        if (!std.math.isFinite(self.target_bpw)) return error.InvalidConfig;
        const lrs = self.resolvedLrs();
        if (!std.math.isFinite(lrs.scale) or lrs.scale < 0.0) return error.InvalidLearningRate;
        if (!std.math.isFinite(lrs.lut) or lrs.lut < 0.0) return error.InvalidLearningRate;
        if (!std.math.isFinite(lrs.norm) or lrs.norm < 0.0) return error.InvalidLearningRate;
        if (!std.math.isFinite(self.eta_min_frac) or self.eta_min_frac < 0.0) return error.InvalidEtaMin;
        if (!std.math.isFinite(self.clip_norm) or self.clip_norm < 0.0) return error.InvalidClipNorm;
        if (!std.math.isFinite(self.adam_eps) or self.adam_eps < 0.0) return error.InvalidAdamEps;
        if (!std.math.isFinite(self.weight_decay)) return error.InvalidWeightDecay;
        if (!std.math.isFinite(self.beta1) or self.beta1 < 0.0 or self.beta1 >= 1.0) return error.InvalidBeta;
        if (!std.math.isFinite(self.beta2) or self.beta2 < 0.0 or self.beta2 >= 1.0) return error.InvalidBeta;
        if (!std.math.isFinite(self.l2_reg) or self.l2_reg < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.resolvedEtaMin())) return error.InvalidEtaMin;
        if (self.batch == 0) return error.InvalidBatch;
        if (self.accum == 0) return error.InvalidAccum;
    }
};

pub const ValidationSplit = struct {
    /// Training sequences are `[0, train_count)`; validation sequences are
    /// `[val_start, val_start + val_count)`.
    train_count: usize,
    val_start: usize,
    val_count: usize,
};

/// Held-out split used by `streaming_v6.py`:
/// `eff_val = min(val, max(1, n // 8))` when `val > 0 && n >= 4`, else 0.
pub fn effectiveValCount(num_sequences: usize, requested_val: usize) usize {
    if (requested_val == 0 or num_sequences < 4) return 0;
    const cap = @max(@as(usize, 1), num_sequences / 8);
    return @min(requested_val, cap);
}

pub fn validationSplit(num_sequences: usize, requested_val: usize) ValidationSplit {
    const val_count = effectiveValCount(num_sequences, requested_val);
    const val_start = num_sequences - val_count;
    return .{
        .train_count = val_start,
        .val_start = val_start,
        .val_count = val_count,
    };
}

/// `eff_batch = min(max(1, qad_batch), max(1, len(idx_tr)))`.
pub fn effectiveBatch(train_count: usize, requested_batch: usize) usize {
    return @min(@max(@as(usize, 1), requested_batch), @max(@as(usize, 1), train_count));
}

/// Bit-rate adaptive learning rate from `qad_v6.default_qad_lr_v6`.
pub fn defaultQadLrV6(target_bpw: f64) f32 {
    return if (target_bpw <= TARGET_BPW_THRESHOLD)
        @floatCast(TARGET_BPW_LOW_LR)
    else
        @floatCast(TARGET_BPW_HIGH_LR);
}

/// Classify a parameter name following the production selection order:
/// `scale_mult` first, then 1-D `norm` weights (caller checks dimensionality
/// and freeze rules), then the trainable CB3 LUT positions.
pub fn classifyParamName(name: []const u8) ?ParamGroup {
    if (std.mem.indexOf(u8, name, "scale_mult") != null) return .scale;
    if (std.mem.indexOf(u8, name, "norm") != null) return .norm;
    if (std.mem.indexOf(u8, name, "cb3_a_pos") != null or
        std.mem.indexOf(u8, name, "cb3_b_pos") != null) return .lut;
    return null;
}

/// Name-scope nodes whose 1-D norm weights are frozen when the attention
/// block has no trainable wrapped projections (streaming_v6.py).
fn isAttentionNormScope(name: []const u8) bool {
    const prefixes = [_][]const u8{
        "self_attn.",
        "linear_attn.",
        "input_layernorm.",
        "attn_hyper_connection.",
    };
    for (prefixes) |p| {
        if (std.mem.startsWith(u8, name, p)) return true;
    }
    const contains = [_][]const u8{
        ".self_attn.",
        ".linear_attn.",
        ".input_layernorm.",
        ".attn_hyper_connection.",
    };
    for (contains) |c| {
        if (std.mem.indexOf(u8, name, c) != null) return true;
    }
    return false;
}

/// `mn not in plain8_mnames and (attn module name)` from streaming_v6.py:
/// a wrapped projection contributes trainable attention parameters only when
/// it is not an all-plain8 tensor and belongs to an attention module.
pub fn moduleHasTrainableAttention(module_name: []const u8, module_all_plain8: bool) bool {
    if (module_all_plain8) return false;
    if (std.mem.startsWith(u8, module_name, "self_attn.") or
        std.mem.startsWith(u8, module_name, "linear_attn.")) return true;
    return std.mem.indexOf(u8, module_name, ".self_attn.") != null or
        std.mem.indexOf(u8, module_name, ".linear_attn.") != null;
}

/// `freeze_attn_norms = has_attn_block and not attn_has_trainable`.
pub fn attentionNormsFrozen(has_attn_block: bool, any_trainable_attention_module: bool) bool {
    return has_attn_block and !any_trainable_attention_module;
}

/// Exact production trainable-parameter selection for one named parameter:
/// - frozen plain8 `scale_mult` ids are skipped (`frozen_plain8_scale`);
/// - `"scale_mult"` or (`"norm"` and `ndim == 1`) is a scale/optimizer group,
///   except attention-scoped 1-D norms while `freeze_attn_norms` is active;
/// - `cb3_a_pos` / `cb3_b_pos` joins the LUT group;
/// - everything else (codes, 2-D tensors, frozen plain8 scales) is skipped.
pub fn selectParamGroup(
    name: []const u8,
    ndim: usize,
    frozen_plain8_scale: bool,
    freeze_attn_norms: bool,
) ?ParamGroup {
    if (frozen_plain8_scale) return null;
    const has_scale = std.mem.indexOf(u8, name, "scale_mult") != null;
    const has_norm = std.mem.indexOf(u8, name, "norm") != null;
    if (has_scale or (has_norm and ndim == 1)) {
        if (freeze_attn_norms and has_norm and isAttentionNormScope(name)) return null;
        return if (has_scale) .scale else .norm;
    }
    if (std.mem.indexOf(u8, name, "cb3_a_pos") != null or
        std.mem.indexOf(u8, name, "cb3_b_pos") != null) return .lut;
    return null;
}

/// Deterministic FNV-1a hash over raw trainable parameter bytes in parameter
/// order. Bit-exact restoration implies an identical checksum.
pub fn paramsChecksum(params: []const Param) u64 {
    var h: u64 = 0xcbf29ce484222325;
    for (params) |p| {
        const bytes = std.mem.sliceAsBytes(p.data);
        for (bytes) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
    }
    return h;
}

/// Python `round()` on a finite f64 for non-negative values: ties to even.
fn roundHalfEvenNonNeg(x: f64) i64 {
    const fl = @floor(x);
    const frac = x - fl;
    const fi: i64 = @intFromFloat(fl);
    if (frac > 0.5) return fi + 1;
    if (frac < 0.5) return fi;
    return if (@mod(fi, 2) == 0) fi else fi + 1;
}

/// Exact port of `hi2/qad.py:StepBudget`: spreads
/// `budget * steps * n_layers` optimizer steps over trained layers, weighting
/// each layer by its previous relative held-out gain (first layer 2x, ratio
/// clamped to 0.5..2, within `[min_steps, steps]`). Steps left unused by an
/// early stop go to later layers; `budget >= 1` allots the full cap.
pub const StepBudget = struct {
    allocator: Allocator,
    cap: usize,
    floor: usize,
    full: bool,
    n: usize,
    total: usize,
    left: usize,
    spent: usize,
    gains: std.ArrayList(f64),
    step_sec: std.ArrayList(f64),

    pub fn init(
        allocator: Allocator,
        steps: usize,
        budget: f64,
        min_steps: usize,
        n_layers: usize,
    ) !StepBudget {
        if (!std.math.isFinite(budget) or budget < 0.0) return error.InvalidConfig;
        const floor = @min(@max(min_steps, 1), steps);
        const full = budget >= 1.0;
        const total: usize = if (full)
            try std.math.mul(usize, steps, n_layers)
        else blk: {
            const r = roundHalfEvenNonNeg(budget * @as(f64, @floatFromInt(steps)) *
                @as(f64, @floatFromInt(n_layers)));
            break :blk if (r <= 0) 0 else @intCast(r);
        };
        return .{
            .allocator = allocator,
            .cap = steps,
            .floor = floor,
            .full = full,
            .n = n_layers,
            .total = total,
            .left = n_layers,
            .spent = 0,
            .gains = .empty,
            .step_sec = .empty,
        };
    }

    pub fn deinit(self: *StepBudget) void {
        self.gains.deinit(self.allocator);
        self.step_sec.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn allot(self: *const StepBudget) usize {
        if (self.full) return self.cap;
        const left_f: f64 = @floatFromInt(@max(self.left, 1));
        const base = (@as(f64, @floatFromInt(self.total)) -
            @as(f64, @floatFromInt(self.spent))) / left_f;
        var w: f64 = 2.0;
        if (self.gains.items.len > 0) {
            var sum: f64 = 0.0;
            for (self.gains.items) |g| sum += g;
            const mean = sum / @as(f64, @floatFromInt(self.gains.items.len));
            w = if (mean > 0.0)
                @min(2.0, @max(0.5, self.gains.items[self.gains.items.len - 1] / mean))
            else
                0.5;
        }
        const rounded = roundHalfEvenNonNeg(base * w);
        const cap_i: i64 = @intCast(self.cap);
        const floor_i: i64 = @intCast(self.floor);
        const clamped = @min(@max(floor_i, @min(cap_i, rounded)), cap_i);
        if (clamped <= 0) return 0;
        return @intCast(clamped);
    }

    pub fn record(
        self: *StepBudget,
        steps_spent: usize,
        val_before: ?f32,
        val_after: ?f32,
        seconds: ?f64,
    ) !void {
        if (self.left > 0) self.left -= 1;
        self.spent += steps_spent;
        if (val_before) |vb| {
            const before: f64 = @max(@as(f64, vb), 1e-30);
            const after: f64 = @floatCast(val_after orelse vb);
            try self.gains.append(self.allocator, @max(0.0, 1.0 - after / before));
        }
        if (steps_spent > 0) {
            if (seconds) |s| {
                if (s != 0.0) try self.step_sec.append(self.allocator, s / @as(f64, @floatFromInt(steps_spent)));
            }
        }
    }

    pub fn summaryAlloc(self: *const StepBudget, allocator: Allocator) ![]u8 {
        const nominal = self.cap * self.n;
        var sec: f64 = 0.0;
        if (self.step_sec.items.len > 0) {
            for (self.step_sec.items) |s| sec += s;
            sec /= @as(f64, @floatFromInt(self.step_sec.items.len));
        }
        const saved = @as(f64, @floatFromInt(if (nominal > self.spent) nominal - self.spent else 0)) * sec;
        const pct = roundHalfEvenNonNeg(100.0 * @as(f64, @floatFromInt(self.spent)) /
            @as(f64, @floatFromInt(@max(nominal, 1))));
        const mins = roundHalfEvenNonNeg(saved / 60.0);
        return std.fmt.allocPrint(
            allocator,
            "QAD steps spent {d} of {d} ({d} %), saved about {d} min",
            .{ self.spent, nominal, pct, mins },
        );
    }
};

pub const LayerReport = struct {
    layer_index: usize,
    /// Mean held-out MSE before QAD and after QAD (0.0 when `has_val` is
    /// false, matching the reference's internal defaults).
    base_val_mse: f32,
    post_val_mse: f32,
    accepted: bool,
    /// Total steps that did not commit: non-finite loss, non-finite gradient,
    /// or non-finite parameter update rolled back.
    skipped_steps: usize,
    skipped_loss_steps: usize,
    skipped_grad_steps: usize,
    rolled_back_steps: usize,
    steps: usize,
    optimizer_steps: usize,
    has_val: bool,
    num_sequences: usize,
    train_sequences: usize,
    val_sequences: usize,
    /// Layer state checksum after the accept/reject decision and export (or
    /// the optional checksum hook result).
    checksum: u64,
    /// Checksum captured on the PTQ state before training.
    initial_checksum: u64,
    /// FNV-1a over trainable parameter bytes regardless of checksum hook.
    param_checksum: u64,
    lr_scale: f32,
    lr_lut: f32,
    lr_norm: f32,
    eta_min: f32,
    exported: bool,
    propagated: bool,
};

pub const Hooks = struct {
    /// Run forward+backward for one micro-batch of sequences, accumulate the
    /// scaled gradients into the `Param.grad` slices (zeroed before the first
    /// micro-batch of each step), and return the scaled loss contribution.
    microbatch: *const fn (
        ctx: ?*anyopaque,
        step: usize,
        micro_step: usize,
        seq_indices: []const usize,
        loss_scale: f32,
    ) anyerror!f32,
    /// Evaluate the no-grad MSE of the layer output against the clean target
    /// for one sequence. Called for held-out sequences only.
    eval_mse: *const fn (ctx: ?*anyopaque, seq_index: usize) anyerror!f32,
    /// Optional fused validation hook evaluating `seq_indices` in one batched
    /// pass and returning their mean MSE.
    eval_mse_batch: ?*const fn (ctx: ?*anyopaque, seq_indices: []const usize) anyerror!f32 = null,
    ctx: ?*anyopaque = null,
    /// Optional setup hook run before the PTQ snapshot/base validation.
    init: ?*const fn (ctx: ?*anyopaque) anyerror!void = null,
    /// Optional per-optimizer-step setup hook; called after gradients are
    /// zeroed and before the first micro-batch.
    begin_step: ?*const fn (
        ctx: ?*anyopaque,
        step: usize,
        total_sequences: usize,
    ) anyerror!void = null,
    /// Optional accumulation-boundary hook; `committed` is true only when the
    /// optimizer update was applied and clamped.
    end_step: ?*const fn (
        ctx: ?*anyopaque,
        step: usize,
        committed: bool,
    ) anyerror!void = null,
    /// Per-step model clamp (port of `qm.clamp_params` / `be.clamp_params`).
    clamp: ?*const fn (ctx: ?*anyopaque) void = null,
    /// Export callback invoked only after an accepted layer.
    export_layer: ?*const fn (ctx: ?*anyopaque, report: *const LayerReport) anyerror!void = null,
    /// Closed-loop propagation callback invoked after acceptance/rejection and
    /// rollback. Pass null for the final layer.
    propagate: ?*const fn (ctx: ?*anyopaque, report: *const LayerReport) anyerror!void = null,
    /// Optional model-specific checksum hook (e.g. exported bitstream
    /// checksum). Defaults to `paramsChecksum(params)`.
    checksum: ?*const fn (ctx: ?*anyopaque) anyerror!u64 = null,
};

fn groupKind(group: ParamGroup) qe.ParamKind {
    return switch (group) {
        .scale => .row_scale,
        .lut => .lut,
        .norm => .generic,
    };
}

fn paramLower(p: Param, idx: usize) f32 {
    if (p.min_values) |bounds| return bounds[idx];
    return p.min_value orelse -std.math.inf(f32);
}

fn paramUpper(p: Param, idx: usize) f32 {
    if (p.max_values) |bounds| return bounds[idx];
    return p.max_value orelse std.math.inf(f32);
}

fn validateParams(params: []const Param) !void {
    for (params) |p| {
        if (p.data.len != p.grad.len) return error.InvalidGradShape;
        if (p.lr_override) |lr| {
            if (!std.math.isFinite(lr) or lr < 0.0) return error.InvalidLearningRate;
        }
        if (p.min_values) |bounds| {
            if (bounds.len != p.data.len) return error.InvalidBounds;
        }
        if (p.max_values) |bounds| {
            if (bounds.len != p.data.len) return error.InvalidBounds;
        }
        for (0..p.data.len) |i| {
            if (paramLower(p, i) > paramUpper(p, i)) return error.InvalidBounds;
        }
    }
}

fn clampParamBounds(params: []Param) void {
    for (params) |p| {
        if (p.min_values) |mins| {
            for (p.data, mins) |*v, lo| {
                if (v.* < lo) v.* = lo;
            }
        } else if (p.min_value) |lo| {
            for (p.data) |*v| {
                if (v.* < lo) v.* = lo;
            }
        }
        if (p.max_values) |maxs| {
            for (p.data, maxs) |*v, hi| {
                if (v.* > hi) v.* = hi;
            }
        } else if (p.max_value) |hi| {
            for (p.data) |*v| {
                if (v.* > hi) v.* = hi;
            }
        }
    }
}

fn paramsFinite(params: []const Param) bool {
    for (params) |p| {
        for (p.data) |v| {
            if (!std.math.isFinite(v)) return false;
        }
    }
    return true;
}

fn gradsFinite(params: []const Param) bool {
    for (params) |p| {
        for (p.grad) |g| {
            if (!std.math.isFinite(g)) return false;
        }
    }
    return true;
}

fn paramsByteLen(params: []const Param) !usize {
    var total: usize = 0;
    for (params) |p| {
        const bytes = try std.math.mul(usize, p.data.len, @sizeOf(f32));
        total = try std.math.add(usize, total, bytes);
    }
    return total;
}

fn copyParamsToBytes(params: []const Param, dst: []u8) void {
    var off: usize = 0;
    for (params) |p| {
        const bytes = std.mem.sliceAsBytes(p.data);
        @memcpy(dst[off..][0..bytes.len], bytes);
        off += bytes.len;
    }
}

fn restoreParamsFromBytes(params: []Param, src: []const u8) void {
    var off: usize = 0;
    for (params) |p| {
        const bytes = std.mem.sliceAsBytes(p.data);
        @memcpy(bytes, src[off..][0..bytes.len]);
        off += bytes.len;
    }
}

fn evalMeanMse(
    allocator: Allocator,
    hooks: Hooks,
    split: ValidationSplit,
    num_sequences: usize,
) !f32 {
    if (split.val_count == 0) return 0.0;
    if (hooks.eval_mse_batch) |batch_fn| {
        const count = num_sequences -| split.val_start;
        if (count == 0) return 0.0;
        const idxs = try allocator.alloc(usize, count);
        defer allocator.free(idxs);
        for (0..count) |i| idxs[i] = split.val_start + i;
        return try batch_fn(hooks.ctx, idxs);
    }
    var acc: f64 = 0.0;
    var count: usize = 0;
    var seq = split.val_start;
    while (seq < num_sequences) : (seq += 1) {
        const mse = try hooks.eval_mse(hooks.ctx, seq);
        acc += @as(f64, mse);
        count += 1;
    }
    if (count == 0) return 0.0;
    return @floatCast(acc / @as(f64, @floatFromInt(count)));
}

/// Run the layerwise QAD driver on one layer.
///
/// `params` are the trainable parameters (already filtered for plain-8 frozen
/// scales / frozen attention norms); `num_sequences` is the number of
/// calibration sequences in the layer's hidden-state batch. The caller owns
/// all parameter/model memory; the engine only mutates `Param.data`, writes
/// `Param.grad`, and invokes the hooks.
pub fn runLayer(
    allocator: Allocator,
    cfg: Config,
    params: []Param,
    num_sequences: usize,
    hooks: Hooks,
) !LayerReport {
    try cfg.validate();
    if (num_sequences == 0) return error.InvalidSequenceCount;
    try validateParams(params);

    if (hooks.init) |init_fn| try init_fn(hooks.ctx);

    const split = validationSplit(num_sequences, cfg.val);
    if (split.train_count == 0) return error.NoTrainSequences;

    const lrs = cfg.resolvedLrs();
    const eta_min = cfg.resolvedEtaMin();

    const total_bytes = try paramsByteLen(params);
    const snapshot = try allocator.alloc(u8, total_bytes);
    defer allocator.free(snapshot);
    copyParamsToBytes(params, snapshot);

    const param_checksum_before = paramsChecksum(params);
    const initial_checksum = if (hooks.checksum) |checksum_fn|
        try checksum_fn(hooks.ctx)
    else
        param_checksum_before;

    const has_val = split.val_count > 0;
    const base_val_mse: f32 = if (has_val)
        try evalMeanMse(allocator, hooks, split, num_sequences)
    else
        0.0;
    var best_val_mse: f32 = base_val_mse;
    const best_snapshot: ?[]u8 = if (has_val and cfg.eval_every > 0 and params.len > 0) blk: {
        const buf = try allocator.alloc(u8, total_bytes);
        @memcpy(buf, snapshot);
        break :blk buf;
    } else null;
    defer if (best_snapshot) |bs| allocator.free(bs);

    var skipped_loss_steps: usize = 0;
    var skipped_grad_steps: usize = 0;
    var rolled_back_steps: usize = 0;
    var optimizer_steps: usize = 0;

    if (cfg.steps > 0 and params.len > 0) {
        var specs = std.ArrayList(qe.ParamSpec).empty;
        defer specs.deinit(allocator);
        try specs.ensureTotalCapacity(allocator, params.len);
        for (params) |p| {
            specs.appendAssumeCapacity(.{
                .name = p.name,
                .kind = groupKind(p.group),
                .data = p.data,
                .grad = p.grad,
                .lr = p.lr_override orelse switch (p.group) {
                    .scale => lrs.scale,
                    .lut => lrs.lut,
                    .norm => lrs.norm,
                },
                // Bounds are applied after the non-finite check below so a
                // non-finite AdamW update rolls back instead of being masked
                // by a finite clamp bound.
            });
        }
        var opt = try qe.AdamW.init(allocator, specs.items, .{
            .beta1 = cfg.beta1,
            .beta2 = cfg.beta2,
            .eps = cfg.adam_eps,
            .weight_decay = cfg.weight_decay,
        });
        defer opt.deinit();

        const per_micro = effectiveBatch(split.train_count, cfg.batch);
        const total_per_step = try std.math.mul(usize, per_micro, cfg.accum);
        const order_cap = try std.math.add(usize, total_per_step, split.train_count);
        const order = try allocator.alloc(usize, order_cap);
        defer allocator.free(order);
        var order_len: usize = 0;

        const step_snapshot = try allocator.alloc(u8, total_bytes);
        defer allocator.free(step_snapshot);

        const seed = cfg.seed +% @as(u64, @intCast(cfg.layer_index));
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        const t_max = @max(cfg.steps, 1);
        const total_f: f32 = @floatFromInt(total_per_step);
        const loss_scale: f32 = 1.0 / total_f;

        for (0..cfg.steps) |st| {
            opt.setCosineLrs(st, t_max, eta_min);
            // A zero-LR group is excluded from the production optimizer (e.g.
            // `qad_lr_cb <= 0`), and capped per-param overrides must not be
            // lifted above `base_lr` by a higher block `eta_min`.
            for (opt.params) |*p| {
                if (p.base_lr == 0.0) {
                    p.lr = 0.0;
                } else if (p.lr > p.base_lr) {
                    const p_eta: f64 = @floatCast(p.base_lr * cfg.eta_min_frac);
                    const phase = std.math.pi * @as(f64, @floatFromInt(st)) / @as(f64, @floatFromInt(t_max));
                    const factor: f64 = (1.0 + @cos(phase)) * 0.5;
                    p.lr = @floatCast(p_eta + (@as(f64, p.base_lr) - p_eta) * factor);
                }
            }

            while (order_len < total_per_step) {
                const dst = order[order_len..][0..split.train_count];
                for (dst, 0..) |*slot, j| slot.* = j;
                rng.shuffleWithIndex(usize, dst, u32);
                order_len += split.train_count;
            }
            const step_seqs = order[0..total_per_step];
            defer {
                if (total_per_step < order_len) {
                    std.mem.copyForwards(
                        usize,
                        order[0 .. order_len - total_per_step],
                        order[total_per_step..order_len],
                    );
                }
                order_len -= total_per_step;
            }

            opt.zeroGrad();
            if (hooks.begin_step) |begin_fn| try begin_fn(hooks.ctx, st, total_per_step);

            var nonfinite_loss = false;
            for (0..cfg.accum) |micro| {
                const seqs = step_seqs[micro * per_micro ..][0..per_micro];
                const loss = try hooks.microbatch(
                    hooks.ctx,
                    st,
                    micro,
                    seqs,
                    loss_scale,
                );
                if (!std.math.isFinite(loss)) {
                    nonfinite_loss = true;
                    break;
                }
            }

            if (nonfinite_loss) {
                opt.zeroGrad();
                if (hooks.end_step) |end_fn| try end_fn(hooks.ctx, st, false);
                skipped_loss_steps += 1;
                continue;
            }

            if (!gradsFinite(params)) {
                opt.zeroGrad();
                if (hooks.end_step) |end_fn| try end_fn(hooks.ctx, st, false);
                skipped_grad_steps += 1;
                continue;
            }

            if (cfg.l2_reg > 0.0) {
                var off: usize = 0;
                for (params) |p| {
                    const n_bytes = p.data.len * @sizeOf(f32);
                    const ptq_slice: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, snapshot[off..][0..n_bytes]));
                    for (p.data, p.grad, ptq_slice) |pv, *gv, rv| gv.* += cfg.l2_reg * (pv - rv);
                    off += n_bytes;
                }
            }

            if (cfg.clip_norm > 0.0) {
                _ = opt.clipGradNorm(cfg.clip_norm);
            }

            copyParamsToBytes(params, step_snapshot);
            opt.step();
            if (!paramsFinite(params)) {
                restoreParamsFromBytes(params, step_snapshot);
                opt.zeroGrad();
                if (hooks.end_step) |end_fn| try end_fn(hooks.ctx, st, false);
                rolled_back_steps += 1;
                continue;
            }

            if (hooks.clamp) |clamp_fn| clamp_fn(hooks.ctx);
            clampParamBounds(params);
            optimizer_steps += 1;
            if (hooks.end_step) |end_fn| try end_fn(hooks.ctx, st, true);

            if (best_snapshot) |bs| {
                if ((st + 1) % cfg.eval_every == 0) {
                    const cur_val = try evalMeanMse(allocator, hooks, split, num_sequences);
                    if (std.math.isFinite(cur_val) and cur_val < best_val_mse) {
                        best_val_mse = cur_val;
                        copyParamsToBytes(params, bs);
                    }
                }
            }
        }
    }

    const post_val_mse: f32 = if (has_val) blk: {
        if (cfg.steps == 0 or params.len == 0) break :blk base_val_mse;
        const end_val = try evalMeanMse(allocator, hooks, split, num_sequences);
        if (best_snapshot) |bs| {
            if (std.math.isFinite(end_val) and end_val < best_val_mse) {
                best_val_mse = end_val;
                copyParamsToBytes(params, bs);
            } else {
                restoreParamsFromBytes(params, bs);
            }
            break :blk best_val_mse;
        }
        break :blk end_val;
    } else 0.0;

    const accepted = if (has_val)
        (std.math.isFinite(post_val_mse) and post_val_mse < base_val_mse)
    else
        true;

    if (!accepted) {
        restoreParamsFromBytes(params, snapshot);
    }

    const param_checksum_after = paramsChecksum(params);
    const skipped_steps = skipped_loss_steps + skipped_grad_steps + rolled_back_steps;
    var report = LayerReport{
        .layer_index = cfg.layer_index,
        .base_val_mse = base_val_mse,
        .post_val_mse = post_val_mse,
        .accepted = accepted,
        .skipped_steps = skipped_steps,
        .skipped_loss_steps = skipped_loss_steps,
        .skipped_grad_steps = skipped_grad_steps,
        .rolled_back_steps = rolled_back_steps,
        .steps = cfg.steps,
        .optimizer_steps = optimizer_steps,
        .has_val = has_val,
        .num_sequences = num_sequences,
        .train_sequences = split.train_count,
        .val_sequences = split.val_count,
        .checksum = param_checksum_after,
        .initial_checksum = initial_checksum,
        .param_checksum = param_checksum_after,
        .lr_scale = lrs.scale,
        .lr_lut = lrs.lut,
        .lr_norm = lrs.norm,
        .eta_min = eta_min,
        .exported = false,
        .propagated = false,
    };

    if (accepted) {
        if (hooks.export_layer) |export_fn| {
            try export_fn(hooks.ctx, &report);
            report.exported = true;
        }
    }
    if (hooks.checksum) |checksum_fn| {
        report.checksum = try checksum_fn(hooks.ctx);
    }
    if (hooks.propagate) |propagate_fn| {
        try propagate_fn(hooks.ctx, &report);
        report.propagated = true;
    }
    return report;
}

// ---------------------------------------------------------------------------
// Synthetic model tests
// ---------------------------------------------------------------------------

const testing = std.testing;

const SyntheticState = struct {
    dim: usize,
    xs: []const f32,
    targets: []const f32,
    scale: []f32,
    scale_grad: []f32,
    lut: []f32,
    lut_grad: []f32,
    norm: []f32,
    norm_grad: []f32,

    nan_loss_step: ?usize = null,
    nan_grad_step: ?usize = null,

    init_calls: usize = 0,
    begin_step_calls: usize = 0,
    end_step_calls: usize = 0,
    committed_steps: usize = 0,
    clamp_calls: usize = 0,
    export_calls: usize = 0,
    propagate_calls: usize = 0,
    export_report: ?LayerReport = null,
    propagate_report: ?LayerReport = null,

    fn predict(self: *const SyntheticState, seq: usize) f32 {
        const x = self.xs[seq * self.dim ..][0..self.dim];
        var dot: f32 = 0.0;
        for (0..self.dim) |i| {
            dot += x[i] * self.scale[i] * self.lut[i];
        }
        return self.norm[0] * dot;
    }
};

fn synthInit(ctx: ?*anyopaque) anyerror!void {
    const self: *SyntheticState = @ptrCast(@alignCast(ctx.?));
    self.init_calls += 1;
}

fn synthBeginStep(ctx: ?*anyopaque, step: usize, total_sequences: usize) anyerror!void {
    _ = step;
    _ = total_sequences;
    const self: *SyntheticState = @ptrCast(@alignCast(ctx.?));
    self.begin_step_calls += 1;
}

fn synthEndStep(ctx: ?*anyopaque, step: usize, committed: bool) anyerror!void {
    _ = step;
    const self: *SyntheticState = @ptrCast(@alignCast(ctx.?));
    self.end_step_calls += 1;
    if (committed) self.committed_steps += 1;
}

fn synthClamp(ctx: ?*anyopaque) void {
    const self: *SyntheticState = @ptrCast(@alignCast(ctx.?));
    self.clamp_calls += 1;
    for (self.scale) |*v| {
        if (v.* < 0.5) v.* = 0.5;
        if (v.* > 2.0) v.* = 2.0;
    }
    for (self.lut) |*v| {
        if (v.* < 0.5) v.* = 0.5;
        if (v.* > 2.0) v.* = 2.0;
    }
}

fn synthExport(ctx: ?*anyopaque, report: *const LayerReport) anyerror!void {
    const self: *SyntheticState = @ptrCast(@alignCast(ctx.?));
    self.export_calls += 1;
    self.export_report = report.*;
}

fn synthPropagate(ctx: ?*anyopaque, report: *const LayerReport) anyerror!void {
    const self: *SyntheticState = @ptrCast(@alignCast(ctx.?));
    self.propagate_calls += 1;
    self.propagate_report = report.*;
}

fn synthEvalMse(ctx: ?*anyopaque, seq_index: usize) anyerror!f32 {
    const self: *SyntheticState = @ptrCast(@alignCast(ctx.?));
    const err = self.predict(seq_index) - self.targets[seq_index];
    return err * err;
}

fn synthMicrobatch(
    ctx: ?*anyopaque,
    step: usize,
    micro_step: usize,
    seq_indices: []const usize,
    loss_scale: f32,
) anyerror!f32 {
    _ = micro_step;
    const self: *SyntheticState = @ptrCast(@alignCast(ctx.?));
    var loss: f64 = 0.0;
    for (seq_indices) |seq| {
        const x = self.xs[seq * self.dim ..][0..self.dim];
        var dot: f32 = 0.0;
        for (0..self.dim) |i| {
            dot += x[i] * self.scale[i] * self.lut[i];
        }
        const pred = self.norm[0] * dot;
        const err = pred - self.targets[seq];
        loss += @as(f64, err * err) * @as(f64, loss_scale);
        const d_pred: f32 = 2.0 * err * loss_scale;
        for (0..self.dim) |i| {
            self.scale_grad[i] += d_pred * self.norm[0] * x[i] * self.lut[i];
            self.lut_grad[i] += d_pred * self.norm[0] * x[i] * self.scale[i];
        }
        self.norm_grad[0] += d_pred * dot;
    }
    if (self.nan_grad_step) |bad_step| {
        if (bad_step == step) self.scale_grad[0] = std.math.nan(f32);
    }
    if (self.nan_loss_step) |bad_step| {
        if (bad_step == step) return std.math.nan(f32);
    }
    return @floatCast(loss);
}

fn synthHooks(state: *SyntheticState) Hooks {
    return .{
        .ctx = @ptrCast(state),
        .microbatch = synthMicrobatch,
        .eval_mse = synthEvalMse,
        .init = synthInit,
        .begin_step = synthBeginStep,
        .end_step = synthEndStep,
        .clamp = synthClamp,
        .export_layer = synthExport,
        .propagate = synthPropagate,
    };
}

fn fillSynthData(
    xs: []f32,
    targets: []f32,
    dim: usize,
    true_w: []const f32,
    target_fn: *const fn (seq: usize, seq_count: usize, true_value: f32) f32,
) void {
    const seq_count = targets.len;
    for (0..seq_count) |s| {
        var dot: f32 = 0.0;
        for (0..dim) |i| {
            const h = (s * 7 + i * 5 + 3) % 13;
            const x = (@as(f32, @floatFromInt(h)) - 6.0) / 6.0;
            xs[s * dim + i] = x;
            dot += x * true_w[i];
        }
        targets[s] = target_fn(s, seq_count, dot);
    }
}

fn trainTargetFn(_: usize, _: usize, value: f32) f32 {
    return value;
}

fn rejectTargetFn(seq: usize, seq_count: usize, value: f32) f32 {
    _ = value;
    return if (seq + 1 == seq_count) 0.0 else 1.0;
}

fn expectParamBytesEqual(params: []const Param, expected: []const u8) !void {
    var off: usize = 0;
    for (params) |p| {
        const bytes = std.mem.sliceAsBytes(p.data);
        try testing.expectEqualSlices(u8, expected[off..][0..bytes.len], bytes);
        off += bytes.len;
    }
    try testing.expectEqual(expected.len, off);
}

test "helpers match v6 validation split, parameter selection and defaults" {
    try testing.expectEqual(@as(usize, 2), effectiveValCount(16, 8));
    try testing.expectEqual(@as(usize, 1), effectiveValCount(8, 8));
    try testing.expectEqual(@as(usize, 0), effectiveValCount(3, 8));
    try testing.expectEqual(@as(usize, 0), effectiveValCount(16, 0));
    const split = validationSplit(32, 8);
    try testing.expectEqual(@as(usize, 28), split.train_count);
    try testing.expectEqual(@as(usize, 28), split.val_start);
    try testing.expectEqual(@as(usize, 4), split.val_count);
    try testing.expectEqual(@as(usize, 4), effectiveBatch(14, 4));
    try testing.expectEqual(@as(usize, 3), effectiveBatch(3, 4));
    try testing.expectEqual(@as(usize, 1), effectiveBatch(3, 0));

    try testing.expectEqual(@as(f32, 5e-4), defaultQadLrV6(2.75));
    try testing.expectEqual(@as(f32, 1e-4), defaultQadLrV6(2.76));
    try testing.expectEqual(ParamGroup.scale, classifyParamName("layer.self_attn.q_a.scale_mult").?);
    try testing.expectEqual(ParamGroup.lut, classifyParamName("layer.self_attn.q_b.cb3_a_pos").?);
    try testing.expectEqual(ParamGroup.norm, classifyParamName("layer.input_layernorm.weight").?);
    try testing.expect(classifyParamName("layer.self_attn.q_a.codes") == null);

    // Streaming attention trainability / norm-freeze selection rules.
    try testing.expect(moduleHasTrainableAttention("self_attn.q_a", false));
    try testing.expect(moduleHasTrainableAttention("model.layers.0.linear_attn.in_proj", false));
    try testing.expect(!moduleHasTrainableAttention("self_attn.q_a", true));
    try testing.expect(!moduleHasTrainableAttention("mlp.experts.0.gate_proj", false));
    try testing.expect(attentionNormsFrozen(true, false));
    try testing.expect(!attentionNormsFrozen(false, false));
    try testing.expect(!attentionNormsFrozen(true, true));
    try testing.expectEqual(@as(?ParamGroup, null), selectParamGroup("layer.self_attn.q_a.scale_mult", 1, true, false));
    try testing.expectEqual(@as(?ParamGroup, ParamGroup.scale), selectParamGroup("layer.self_attn.q_a.scale_mult", 1, false, true));
    try testing.expectEqual(@as(?ParamGroup, ParamGroup.lut), selectParamGroup("layer.self_attn.q_b.cb3_a_pos", 1, false, true));
    try testing.expectEqual(@as(?ParamGroup, ParamGroup.norm), selectParamGroup("layer.input_layernorm.weight", 1, false, false));
    try testing.expectEqual(@as(?ParamGroup, null), selectParamGroup("layer.input_layernorm.weight", 1, false, true));
    try testing.expectEqual(@as(?ParamGroup, null), selectParamGroup("layer.self_attn.q_norm.weight", 1, false, true));
    try testing.expectEqual(@as(?ParamGroup, null), selectParamGroup("layer.attn_hyper_connection.norm.weight", 1, false, true));
    try testing.expectEqual(@as(?ParamGroup, ParamGroup.norm), selectParamGroup("layer.ffn_norm.weight", 1, false, true));
    try testing.expectEqual(@as(?ParamGroup, null), selectParamGroup("layer.ffn_norm.weight", 2, false, false));

    // StepBudget arithmetic matches hi2/qad.py:StepBudget.
    var budget = try StepBudget.init(testing.allocator, 300, 0.5, 20, 4);
    defer budget.deinit();
    try testing.expectEqual(@as(usize, 600), budget.total);
    try testing.expectEqual(@as(usize, 300), budget.allot());
    try budget.record(150, 1.0, 0.75, 30.0);
    try testing.expectEqual(@as(usize, 150), budget.allot());
    try budget.record(100, 1.0, 0.95, 20.0);
    try testing.expectEqual(@as(usize, 88), budget.allot());
    const summary = try budget.summaryAlloc(testing.allocator);
    defer testing.allocator.free(summary);
    try testing.expectEqualStrings(
        "QAD steps spent 250 of 1200 (21 %), saved about 3 min",
        summary,
    );
    var full_budget = try StepBudget.init(testing.allocator, 200, 1.0, 0, 3);
    defer full_budget.deinit();
    try testing.expectEqual(@as(usize, 600), full_budget.total);
    try testing.expectEqual(@as(usize, 200), full_budget.allot());

    const cfg = Config{};
    try testing.expectEqual(@as(f32, 1e-12), cfg.adam_eps);
    try testing.expectEqual(@as(f32, 1.0), cfg.clip_norm);
    try testing.expectEqual(@as(f32, 0.0), cfg.weight_decay);
    try testing.expectEqual(@as(usize, 64), cfg.steps);
    try testing.expectEqual(@as(usize, 4), cfg.batch);
    try testing.expectEqual(@as(usize, 1), cfg.accum);
    try testing.expectApproxEqAbs(@as(f32, 0.1), cfg.eta_min_frac, 1e-7);
    try testing.expectEqual(@as(f32, 1e-4), cfg.resolvedLrs().scale);
    try testing.expectEqual(@as(f32, 1e-4), cfg.resolvedLrs().norm);
    try testing.expectEqual(@as(f32, 1e-2), cfg.resolvedLrs().lut);
}

test "synthetic QAD improves held-out val MSE and runs full hooks" {
    const allocator = testing.allocator;
    const dim = 4;
    const nseq = 32;
    const true_w = [_]f32{ 1.2, 0.8, 0.9, 0.6 };

    const xs = try allocator.alloc(f32, nseq * dim);
    defer allocator.free(xs);
    const targets = try allocator.alloc(f32, nseq);
    defer allocator.free(targets);
    fillSynthData(xs, targets, dim, &true_w, trainTargetFn);

    var scale_buf = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var lut_buf = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    var norm_buf = [_]f32{1.0};
    var scale_grad: [dim]f32 = @splat(0.0);
    var lut_grad: [dim]f32 = @splat(0.0);
    var norm_grad = [_]f32{0.0};

    var state = SyntheticState{
        .dim = dim,
        .xs = xs,
        .targets = targets,
        .scale = scale_buf[0..],
        .scale_grad = scale_grad[0..],
        .lut = lut_buf[0..],
        .lut_grad = lut_grad[0..],
        .norm = norm_buf[0..],
        .norm_grad = norm_grad[0..],
    };
    var params = [_]Param{
        .{
            .group = .scale,
            .name = "layer.self_attn.q_a.scale_mult",
            .data = scale_buf[0..],
            .grad = scale_grad[0..],
            .min_value = 0.5,
            .max_value = 2.0,
        },
        .{
            .group = .lut,
            .name = "layer.self_attn.q_b.cb3_a_pos",
            .data = lut_buf[0..],
            .grad = lut_grad[0..],
            .min_value = 0.5,
            .max_value = 2.0,
        },
        .{
            .group = .norm,
            .name = "layer.input_layernorm.weight",
            .data = norm_buf[0..],
            .grad = norm_grad[0..],
        },
    };

    const cfg = Config{
        .layer_index = 3,
        .steps = 24,
        .batch = 4,
        .accum = 2,
        .val = 8,
        .lr_scale = 0.05,
        .lr_lut = 0.05,
        .lr_norm = 0.05,
    };
    const report = try runLayer(allocator, cfg, &params, nseq, synthHooks(&state));

    try testing.expect(report.has_val);
    try testing.expectEqual(@as(usize, 28), report.train_sequences);
    try testing.expectEqual(@as(usize, 4), report.val_sequences);
    try testing.expect(std.math.isFinite(report.base_val_mse));
    try testing.expect(std.math.isFinite(report.post_val_mse));
    try testing.expect(report.post_val_mse < report.base_val_mse);
    try testing.expect(report.accepted);
    try testing.expectEqual(@as(usize, 0), report.skipped_steps);
    try testing.expectEqual(cfg.steps, report.optimizer_steps);
    try testing.expect(report.exported);
    try testing.expect(report.propagated);
    try testing.expect(report.checksum != report.initial_checksum);
    try testing.expectEqual(report.param_checksum, report.checksum);

    try testing.expectEqual(@as(usize, 1), state.init_calls);
    try testing.expectEqual(cfg.steps, state.begin_step_calls);
    try testing.expectEqual(cfg.steps, state.end_step_calls);
    try testing.expectEqual(cfg.steps, state.committed_steps);
    try testing.expectEqual(cfg.steps, state.clamp_calls);
    try testing.expectEqual(@as(usize, 1), state.export_calls);
    try testing.expectEqual(@as(usize, 1), state.propagate_calls);
    try testing.expect(state.export_report.?.accepted);
    try testing.expect(state.export_report.?.post_val_mse < state.export_report.?.base_val_mse);
    try testing.expect(state.propagate_report.?.accepted);
}

test "rejected perturbed run restores PTQ snapshot byte-exactly" {
    const allocator = testing.allocator;
    const dim = 2;
    const nseq = 8;
    const true_w = [_]f32{ 1.0, 0.5 };

    const xs = try allocator.alloc(f32, nseq * dim);
    defer allocator.free(xs);
    const targets = try allocator.alloc(f32, nseq);
    defer allocator.free(targets);
    fillSynthData(xs, targets, dim, &true_w, rejectTargetFn);
    // Held-out sequence target 0.0 while training targets are 1.0: fitting the
    // training sequences must worsen the held-out MSE and be rejected.
    try testing.expectEqual(@as(f32, 0.0), targets[nseq - 1]);

    var scale_buf = [_]f32{ 0.6, 0.6 };
    var lut_buf = [_]f32{ 0.6, 0.6 };
    var norm_buf = [_]f32{1.0};
    var scale_grad: [dim]f32 = @splat(0.0);
    var lut_grad: [dim]f32 = @splat(0.0);
    var norm_grad = [_]f32{0.0};

    var state = SyntheticState{
        .dim = dim,
        .xs = xs,
        .targets = targets,
        .scale = scale_buf[0..],
        .scale_grad = scale_grad[0..],
        .lut = lut_buf[0..],
        .lut_grad = lut_grad[0..],
        .norm = norm_buf[0..],
        .norm_grad = norm_grad[0..],
    };
    var params = [_]Param{
        .{
            .group = .scale,
            .name = "scale_mult",
            .data = scale_buf[0..],
            .grad = scale_grad[0..],
            .min_value = 0.5,
            .max_value = 2.0,
        },
        .{
            .group = .lut,
            .name = "cb3_b_pos",
            .data = lut_buf[0..],
            .grad = lut_grad[0..],
            .min_value = 0.5,
            .max_value = 2.0,
        },
        .{
            .group = .norm,
            .name = "norm.weight",
            .data = norm_buf[0..],
            .grad = norm_grad[0..],
        },
    };

    const before = try allocator.alloc(u8, (2 * dim + 1) * @sizeOf(f32));
    defer allocator.free(before);
    var off: usize = 0;
    for (params) |p| {
        const bytes = std.mem.sliceAsBytes(p.data);
        @memcpy(before[off..][0..bytes.len], bytes);
        off += bytes.len;
    }
    try testing.expectEqual(before.len, off);

    const cfg = Config{
        .layer_index = 1,
        .steps = 8,
        .batch = 2,
        .accum = 1,
        .val = 8,
        .lr_scale = 0.05,
        .lr_lut = 0.05,
        .lr_norm = 0.05,
    };
    const report = try runLayer(allocator, cfg, &params, nseq, synthHooks(&state));

    try testing.expect(report.has_val);
    try testing.expectEqual(@as(usize, 7), report.train_sequences);
    try testing.expectEqual(@as(usize, 1), report.val_sequences);
    try testing.expect(std.math.isFinite(report.base_val_mse));
    try testing.expect(std.math.isFinite(report.post_val_mse));
    try testing.expect(report.post_val_mse >= report.base_val_mse);
    try testing.expect(!report.accepted);
    try testing.expectEqual(@as(usize, 0), report.skipped_steps);
    try testing.expectEqual(cfg.steps, report.optimizer_steps);
    try testing.expect(!report.exported);
    try testing.expect(report.propagated);
    try testing.expectEqual(@as(usize, 0), state.export_calls);
    try testing.expectEqual(@as(usize, 1), state.propagate_calls);
    try testing.expectEqual(cfg.steps, state.clamp_calls);
    try testing.expectEqual(report.initial_checksum, report.checksum);
    try testing.expectEqual(report.initial_checksum, report.param_checksum);
    try testing.expect(state.export_report == null);
    try testing.expectEqual(false, state.propagate_report.?.accepted);

    // Byte-exact restoration of every trainable parameter buffer.
    try expectParamBytesEqual(&params, before);
}

test "non-finite loss and gradient steps are skipped without updating params" {
    const allocator = testing.allocator;
    const dim = 2;
    const nseq = 8;
    const true_w = [_]f32{ 1.0, 0.5 };

    const xs = try allocator.alloc(f32, nseq * dim);
    defer allocator.free(xs);
    const targets = try allocator.alloc(f32, nseq);
    defer allocator.free(targets);
    fillSynthData(xs, targets, dim, &true_w, trainTargetFn);

    const InitArrays = struct {
        scale: [dim]f32 = .{ 1.0, 1.0 },
        lut: [dim]f32 = .{ 0.5, 0.5 },
        norm: [1]f32 = .{1.0},
    };

    const RunResult = struct {
        scale: [dim]f32,
        lut: [dim]f32,
        norm: [1]f32,
        report: LayerReport,
        state: SyntheticState,
    };

    const runCase = struct {
        fn call(
            alloc: Allocator,
            seqs_xs: []const f32,
            seqs_targets: []const f32,
            in_steps: usize,
            nan_loss_step: ?usize,
            nan_grad_step: ?usize,
        ) !RunResult {
            var init_arrays = InitArrays{};
            var scale_grad: [dim]f32 = @splat(0.0);
            var lut_grad: [dim]f32 = @splat(0.0);
            var norm_grad = [_]f32{0.0};
            var state = SyntheticState{
                .dim = dim,
                .xs = seqs_xs,
                .targets = seqs_targets,
                .scale = init_arrays.scale[0..],
                .scale_grad = scale_grad[0..],
                .lut = init_arrays.lut[0..],
                .lut_grad = lut_grad[0..],
                .norm = init_arrays.norm[0..],
                .norm_grad = norm_grad[0..],
                .nan_loss_step = nan_loss_step,
                .nan_grad_step = nan_grad_step,
            };
            var params = [_]Param{
                .{
                    .group = .scale,
                    .name = "scale_mult",
                    .data = init_arrays.scale[0..],
                    .grad = scale_grad[0..],
                },
                .{
                    .group = .lut,
                    .name = "cb3_a_pos",
                    .data = init_arrays.lut[0..],
                    .grad = lut_grad[0..],
                },
                .{
                    .group = .norm,
                    .name = "norm.weight",
                    .data = init_arrays.norm[0..],
                    .grad = norm_grad[0..],
                },
            };
            const cfg = Config{
                .steps = in_steps,
                .batch = 2,
                .accum = 1,
                .val = 0,
                .lr_scale = 0.05,
                .lr_lut = 0.05,
                .lr_norm = 0.05,
            };
            const rep = try runLayer(alloc, cfg, &params, nseq, synthHooks(&state));
            return .{
                .scale = init_arrays.scale,
                .lut = init_arrays.lut,
                .norm = init_arrays.norm,
                .report = rep,
                .state = state,
            };
        }
    }.call;

    // One committed step is the control. With steps=2 the cosine schedule at
    // step 0 still uses the base LR, and the sampler draws the same first
    // batch, so skipping step 1 must leave byte-identical parameters.
    const control = try runCase(allocator, xs, targets, 1, null, null);
    const skip_loss = try runCase(allocator, xs, targets, 2, 1, null);
    const skip_grad = try runCase(allocator, xs, targets, 2, null, 1);

    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(control.scale[0..]), std.mem.sliceAsBytes(skip_loss.scale[0..]));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(control.lut[0..]), std.mem.sliceAsBytes(skip_loss.lut[0..]));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(control.norm[0..]), std.mem.sliceAsBytes(skip_loss.norm[0..]));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(control.scale[0..]), std.mem.sliceAsBytes(skip_grad.scale[0..]));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(control.lut[0..]), std.mem.sliceAsBytes(skip_grad.lut[0..]));
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(control.norm[0..]), std.mem.sliceAsBytes(skip_grad.norm[0..]));

    try testing.expectEqual(@as(usize, 1), control.report.optimizer_steps);
    try testing.expectEqual(@as(usize, 0), control.report.skipped_steps);

    try testing.expectEqual(@as(usize, 2), skip_loss.report.steps);
    try testing.expectEqual(@as(usize, 1), skip_loss.report.optimizer_steps);
    try testing.expectEqual(@as(usize, 1), skip_loss.report.skipped_steps);
    try testing.expectEqual(@as(usize, 1), skip_loss.report.skipped_loss_steps);
    try testing.expectEqual(@as(usize, 0), skip_loss.report.skipped_grad_steps);
    try testing.expectEqual(@as(usize, 0), skip_loss.report.rolled_back_steps);
    try testing.expectEqual(@as(usize, 1), skip_loss.state.committed_steps);
    try testing.expectEqual(@as(usize, 2), skip_loss.state.end_step_calls);

    try testing.expectEqual(@as(usize, 2), skip_grad.report.steps);
    try testing.expectEqual(@as(usize, 1), skip_grad.report.optimizer_steps);
    try testing.expectEqual(@as(usize, 1), skip_grad.report.skipped_steps);
    try testing.expectEqual(@as(usize, 0), skip_grad.report.skipped_loss_steps);
    try testing.expectEqual(@as(usize, 1), skip_grad.report.skipped_grad_steps);
    try testing.expectEqual(@as(usize, 0), skip_grad.report.rolled_back_steps);
    try testing.expectEqual(@as(usize, 1), skip_grad.state.committed_steps);
    try testing.expectEqual(@as(usize, 2), skip_grad.state.end_step_calls);
}

test "non-finite parameter update rolls back byte-exactly and skips step" {
    const allocator = testing.allocator;
    const RollbackState = struct {
        w: []f32,
        grad: []f32,
        clamp_calls: usize = 0,
        committed: usize = 0,

        fn microbatch(
            ctx: ?*anyopaque,
            step: usize,
            micro_step: usize,
            seq_indices: []const usize,
            loss_scale: f32,
        ) anyerror!f32 {
            _ = step;
            _ = micro_step;
            _ = seq_indices;
            _ = loss_scale;
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.grad[0] = 1.0;
            return 1.0;
        }
        fn evalMse(_: ?*anyopaque, _: usize) anyerror!f32 {
            return 0.0;
        }
        fn clamp(ctx: ?*anyopaque) void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.clamp_calls += 1;
        }
        fn endStep(ctx: ?*anyopaque, _: usize, committed: bool) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            if (committed) self.committed += 1;
        }
    };

    var w = [_]f32{3.0e38};
    var grad = [_]f32{0.0};
    const initial_bits: u32 = @bitCast(w[0]);
    var state = RollbackState{ .w = w[0..], .grad = grad[0..] };
    var params = [_]Param{.{
        .group = .scale,
        .name = "scale_mult",
        .data = w[0..],
        .grad = grad[0..],
    }};
    const cfg = Config{
        .steps = 1,
        .batch = 1,
        .accum = 1,
        .val = 0,
        .lr_scale = 1.0e38,
    };
    const hooks = Hooks{
        .ctx = @ptrCast(&state),
        .microbatch = RollbackState.microbatch,
        .eval_mse = RollbackState.evalMse,
        .clamp = RollbackState.clamp,
        .end_step = RollbackState.endStep,
    };
    const report = try runLayer(allocator, cfg, &params, 1, hooks);

    try testing.expectEqual(@as(usize, 1), report.steps);
    try testing.expectEqual(@as(usize, 0), report.optimizer_steps);
    try testing.expectEqual(@as(usize, 1), report.rolled_back_steps);
    try testing.expectEqual(@as(usize, 1), report.skipped_steps);
    try testing.expectEqual(@as(usize, 0), report.skipped_loss_steps);
    try testing.expectEqual(@as(usize, 0), report.skipped_grad_steps);
    try testing.expectEqual(@as(usize, 0), state.clamp_calls);
    try testing.expectEqual(@as(usize, 0), state.committed);
    try testing.expectEqual(initial_bits, @as(u32, @bitCast(w[0])));
    try testing.expectEqual(report.initial_checksum, report.checksum);
    try testing.expectEqual(report.initial_checksum, report.param_checksum);
}

test "AdamW group learning rates, bounds clamp and resolved schedule" {
    const allocator = testing.allocator;
    const GroupCtx = struct {
        scale_grad: []f32,
        lut_grad: []f32,
        norm_grad: []f32,

        fn microbatch(
            ctx: ?*anyopaque,
            _: usize,
            _: usize,
            _: []const usize,
            _: f32,
        ) anyerror!f32 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.scale_grad[0] = 1.0;
            self.lut_grad[0] = 1.0;
            self.norm_grad[0] = 1.0;
            return 1.0;
        }
        fn evalMse(_: ?*anyopaque, _: usize) anyerror!f32 {
            return 0.0;
        }
    };

    var scale = [_]f32{0.0};
    var lut = [_]f32{0.0};
    var norm = [_]f32{0.0};
    var scale_grad = [_]f32{0.0};
    var lut_grad = [_]f32{0.0};
    var norm_grad = [_]f32{0.0};
    var state = GroupCtx{
        .scale_grad = scale_grad[0..],
        .lut_grad = lut_grad[0..],
        .norm_grad = norm_grad[0..],
    };
    var params = [_]Param{
        .{
            .group = .scale,
            .name = "scale_mult",
            .data = scale[0..],
            .grad = scale_grad[0..],
            .min_value = -0.05,
            .max_value = 0.05,
        },
        .{
            .group = .lut,
            .name = "cb3_a_pos",
            .data = lut[0..],
            .grad = lut_grad[0..],
        },
        .{
            .group = .norm,
            .name = "norm.weight",
            .data = norm[0..],
            .grad = norm_grad[0..],
        },
    };
    const cfg = Config{
        .steps = 1,
        .batch = 1,
        .accum = 1,
        .val = 0,
        .lr_scale = 0.1,
        .lr_lut = 0.01,
        .lr_norm = 0.02,
    };
    const hooks = Hooks{
        .ctx = @ptrCast(&state),
        .microbatch = GroupCtx.microbatch,
        .eval_mse = GroupCtx.evalMse,
    };
    const report = try runLayer(allocator, cfg, &params, 1, hooks);

    try testing.expectEqual(@as(usize, 1), report.optimizer_steps);
    try testing.expectEqual(@as(f32, 0.1), report.lr_scale);
    try testing.expectEqual(@as(f32, 0.01), report.lr_lut);
    try testing.expectEqual(@as(f32, 0.02), report.lr_norm);
    try testing.expectApproxEqAbs(@as(f32, 0.01), report.eta_min, 1e-8);
    // First AdamW step moves by -lr; the scale param hits its explicit bound,
    // proving the per-step clamp bounds are applied after the update.
    try testing.expectEqual(@as(f32, -0.05), scale[0]);
    try testing.expectApproxEqAbs(@as(f32, -0.01), lut[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -0.02), norm[0], 1e-6);
}

test "zero LUT lr stays frozen and custom checksum hook is used" {
    const allocator = testing.allocator;
    const ZeroLrCtx = struct {
        scale_grad: []f32,
        lut_grad: []f32,
        checksum_calls: usize = 0,

        fn microbatch(
            ctx: ?*anyopaque,
            _: usize,
            _: usize,
            _: []const usize,
            _: f32,
        ) anyerror!f32 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.scale_grad[0] = 1.0;
            self.lut_grad[0] = 1.0;
            return 1.0;
        }
        fn evalMse(_: ?*anyopaque, _: usize) anyerror!f32 {
            return 0.0;
        }
        fn checksum(ctx: ?*anyopaque) anyerror!u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.checksum_calls += 1;
            return 0x1234_5678;
        }
    };

    var scale = [_]f32{0.0};
    var lut = [_]f32{0.0};
    var scale_grad = [_]f32{0.0};
    var lut_grad = [_]f32{0.0};
    var state = ZeroLrCtx{
        .scale_grad = scale_grad[0..],
        .lut_grad = lut_grad[0..],
    };
    var params = [_]Param{
        .{
            .group = .scale,
            .name = "scale_mult",
            .data = scale[0..],
            .grad = scale_grad[0..],
        },
        .{
            .group = .lut,
            .name = "cb3_a_pos",
            .data = lut[0..],
            .grad = lut_grad[0..],
        },
    };
    const cfg = Config{
        .steps = 2,
        .batch = 1,
        .accum = 1,
        .val = 0,
        .lr_scale = 0.1,
        .lr_lut = 0.0,
    };
    const hooks = Hooks{
        .ctx = @ptrCast(&state),
        .microbatch = ZeroLrCtx.microbatch,
        .eval_mse = ZeroLrCtx.evalMse,
        .checksum = ZeroLrCtx.checksum,
    };
    const report = try runLayer(allocator, cfg, &params, 1, hooks);

    try testing.expect(report.accepted);
    try testing.expect(!report.has_val);
    try testing.expectEqual(@as(usize, 2), report.optimizer_steps);
    try testing.expectEqual(@as(usize, 0), report.skipped_steps);
    try testing.expectEqual(@as(usize, 2), state.checksum_calls);
    try testing.expectEqual(@as(u64, 0x1234_5678), report.initial_checksum);
    try testing.expectEqual(@as(u64, 0x1234_5678), report.checksum);
    try testing.expect(scale[0] < 0.0);
    try testing.expectEqual(@as(f32, 0.0), lut[0]);
    try testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(lut[0])));
}

test "Param lr_override caps individual param LR below group eta_min" {
    const allocator = testing.allocator;
    var low_codec = [_]f32{1.0};
    var low_grad = [_]f32{0.0};
    var high_codec = [_]f32{1.0};
    var high_grad = [_]f32{0.0};
    const OverrideCtx = struct {
        low_g: []f32,
        high_g: []f32,
        fn microbatch(raw: ?*anyopaque, _: usize, _: usize, seqs: []const usize, loss_scale: f32) !f32 {
            _ = seqs;
            _ = loss_scale;
            const st: *@This() = @ptrCast(@alignCast(raw.?));
            st.low_g[0] = 1.0;
            st.high_g[0] = 1.0;
            return 1.0;
        }
        fn evalMse(_: ?*anyopaque, _: usize) !f32 {
            return 0.0;
        }
    };
    var state = OverrideCtx{
        .low_g = low_grad[0..],
        .high_g = high_grad[0..],
    };
    var params = [_]Param{
        .{ .group = .scale, .name = "experts.0.w1.scale_mult", .data = low_codec[0..], .grad = low_grad[0..] },
        .{ .group = .scale, .name = "shared_experts.w1.scale_mult", .data = high_codec[0..], .grad = high_grad[0..], .lr_override = 1e-4 },
    };
    const cfg = Config{
        .steps = 1,
        .batch = 1,
        .accum = 1,
        .val = 0,
        .lr_scale = 5e-3, // eta_min = 5e-4 > 1e-4 override -> must stay capped at 1e-4
    };
    const rep = try runLayer(allocator, cfg, &params, 1, .{
        .ctx = @ptrCast(&state),
        .microbatch = OverrideCtx.microbatch,
        .eval_mse = OverrideCtx.evalMse,
    });
    try testing.expectEqual(@as(usize, 1), rep.optimizer_steps);
    try testing.expectApproxEqAbs(@as(f32, 1.0 - 5e-3), low_codec[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1.0 - 1e-4), high_codec[0], 1e-6);
}

test "l2_reg trust-region and eval_every keep-best restore optimal checkpoint" {
    const allocator = testing.allocator;
    var w = [_]f32{1.0};
    var g = [_]f32{0.0};
    const Ctx = struct {
        w: []f32,
        g: []f32,
        fn microbatch(raw: ?*anyopaque, _: usize, _: usize, _: []const usize, _: f32) !f32 {
            const st: *@This() = @ptrCast(@alignCast(raw.?));
            st.g[0] = 1.0; // pushes w[0] monotonically below 1.0 -> 0.5 -> 0.0
            return 1.0;
        }
        fn evalMse(raw: ?*anyopaque, _: usize) !f32 {
            const st: *@This() = @ptrCast(@alignCast(raw.?));
            // Minimum at w[0] == 0.8 (overshoots later -> keep-best must restore step ~2).
            const d = st.w[0] - 0.8;
            return d * d;
        }
    };
    var ctx = Ctx{ .w = &w, .g = &g };
    var params = [_]Param{.{ .group = .scale, .name = "s", .data = &w, .grad = &g }};
    const rep = try runLayer(allocator, .{
        .steps = 6,
        .batch = 1,
        .accum = 1,
        .val = 1,
        .lr_scale = 0.1,
        .l2_reg = 0.05,
        .eval_every = 1,
    }, &params, 4, .{
        .ctx = @ptrCast(&ctx),
        .microbatch = Ctx.microbatch,
        .eval_mse = Ctx.evalMse,
    });
    try testing.expect(rep.accepted);
    try testing.expect(rep.post_val_mse < rep.base_val_mse);
    try testing.expectApproxEqAbs(@as(f32, 0.8), w[0], 0.12);
}
