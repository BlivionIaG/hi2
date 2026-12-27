// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Pure-Zig HI4 activation quantization/QAD and export metadata.
//!
//! This module is self-contained (std only) so `zig test` on the file works
//! without module-root wiring. It covers:
//! - per-group asymmetric int4 and int8 activation quantization, plus
//!   per-group symmetric int8 (`q in [-127, 127]`, zero point fixed at 0);
//! - the HI4 9-pair QAD grid search (scale neighbours x.9375/x1.0625 and grid
//!   phase shifts +/-0.25) and optional closed-form least-squares scale/offset
//!   refinement that only accepts an MSE improvement;
//! - int4 nibble packing/unpacking and reconstruction (`sa * q + zp`);
//! - signed FWHT-128 activation rotation matching the HI4 transform;
//! - HI4 export manifest/report JSON (`calibrated`, `gptq`, `qad`,
//!   `activation_qad`, corpus hash, SQNR, counts) with round-trip parsing;
//! - deterministic sharded safetensors output metadata and writer (`planShards`,
//!   `shardIndexToJson`, `writeTensorFieldsSafetensorsSharded`) using the same
//!   on-disk conventions as the shared safetensors shards writer.
//!
//! Precision conventions match the HI4 v0 reference:
//! - activation tensors, scales and zero points are f32;
//! - activation QAD search costs accumulate in f32 exactly like the Python
//!   reference and HIP kernel;
//! - closed-form scale refinement accumulates sums in f64 and stores f32;
//! - rotation uses f64 intermediates rounded to f32 per tile.

const std = @import("std");
const calib_manifest = @import("calib_manifest.zig");

// ---------------------------------------------------------------------------
// Format constants
// ---------------------------------------------------------------------------

pub const HI4_VERSION: []const u8 = "hi4";
pub const HI4_VERSION_ALIAS_V2: []const u8 = "hi4-v2";
pub const HI4_QUANT_METHOD: []const u8 = "hi4";
pub const HI4_REPORT_FILENAME: []const u8 = "hi4_report.json";
pub const HI4_GROUP: usize = 32;
pub const HI4_GROUPS = [_]usize{ 32, 128 };
/// Canonical HI4 mixed group sizes (`APEX4`, arXiv:2606.08761).
pub const HI4_V2_GROUPS = HI4_GROUPS;
/// Canonical HI4 block-aligned FWHT widths (ICML 2026, arXiv:2511.04214).
pub const HI4_HAD_BLOCKS = [_]usize{ 32, 64, 128 };
pub const HI4_ACTIVATION_GROUP: usize = HI4_GROUP;
pub const HI4_ACTIVATION_GROUPS = HI4_GROUPS;
pub const HI4_ROT: usize = 128;
pub const HI4_ROTATION: []const u8 = "had";

pub const HI4_ACTIVATION_QUANT: []const u8 = "per_token_asym_int4";
pub const HI4_ACTIVATION_QUANT_ASYM_INT4: []const u8 = HI4_ACTIVATION_QUANT;
pub const HI4_ACTIVATION_QUANT_ASYM_INT8: []const u8 = "per_token_asym_int8";
pub const HI4_ACTIVATION_QUANT_SYM_INT8: []const u8 = "per_token_sym_int8";
/// HI4 v2 symmetric 15-level activation format (`[-7, 7]`, `zp = 0`,
/// paired with `midrise16` weights and `sa_sum = 0.5 * sum_a * sa`).
pub const HI4_ACTIVATION_QUANT_SYM15_INT4: []const u8 = "per_token_sym15_int4";

/// HI4 activation QAD scale neighbour candidates.
pub const HI4_ACT_QAD_SA_MULTS = [_]f32{ 0.9375, 1.0, 1.0625 };
/// HI4 activation QAD grid phase shifts (in units of the candidate scale).
pub const HI4_ACT_QAD_PHASE_SHIFTS = [_]f32{ -0.25, 0.0, 0.25 };
pub const HI4_ACT_QAD_SHIFTS = HI4_ACT_QAD_PHASE_SHIFTS;

pub const HI4_INT4_QMIN: i32 = -8;
pub const HI4_INT4_QMAX: i32 = 7;
pub const HI4_INT4_SYM15_QMIN: i32 = -7;
pub const HI4_INT4_SYM15_QMAX: i32 = 7;
pub const HI4_INT4_LEVELS: usize = 16;
pub const HI4_INT8_QMIN: i32 = -128;
pub const HI4_INT8_QMAX: i32 = 127;
pub const HI4_INT8_LEVELS: usize = 256;
pub const HI4_INT8_SYM_QMIN: i32 = -127;
pub const HI4_INT8_SYM_QMAX: i32 = 127;
pub const HI4_ACT_MIN_SCALE: f32 = 1e-6;
pub const HI4_ACT_MIN_SCALE_F64: f64 = 1e-6;
pub const HI4_ACT_MAX_REFINE_ITERS: usize = 8;

pub const SEED_COL: u32 = 0x12345678;
pub const SEED_ROW: u32 = 0x9E3779B9;
pub const HASH_MUL: u32 = 2654435761;
pub const ROT_TILE: usize = 128;
pub const INV_SQRT128: f32 = 0.08838834764831845;

pub fn groupSupported(group: usize) bool {
    for (HI4_GROUPS) |g| {
        if (g == group) return true;
    }
    return false;
}

pub fn groupSupportedV2(group: usize) bool {
    for (HI4_V2_GROUPS) |g| {
        if (g == group) return true;
    }
    return false;
}

pub fn hadBlockSupported(had_block: usize) bool {
    for (HI4_HAD_BLOCKS) |b| {
        if (b == had_block) return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Rounding helpers
// ---------------------------------------------------------------------------

pub fn roundHalfEvenF32(x: f32) f32 {
    if (!std.math.isFinite(x)) return x;
    const f = @floor(x);
    const diff = x - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    return if (@rem(f, 2.0) == 0.0) f else f + 1.0;
}

pub fn roundHalfEvenF64(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    const f = @floor(x);
    const diff = x - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    return if (@rem(f, 2.0) == 0.0) f else f + 1.0;
}

pub fn roundToPlaces(value: f64, places: u8) f64 {
    var scale: f64 = 1.0;
    var i: u8 = 0;
    while (i < places) : (i += 1) scale *= 10.0;
    return roundHalfEvenF64(value * scale) / scale;
}

fn mulSize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch return error.InvalidActivationShape;
}

// ---------------------------------------------------------------------------
// Activation formats, grids and options
// ---------------------------------------------------------------------------

pub const ActivationBits = enum {
    int4,
    int8,

    pub fn qmin(self: ActivationBits) i32 {
        return switch (self) {
            .int4 => HI4_INT4_QMIN,
            .int8 => HI4_INT8_QMIN,
        };
    }

    pub fn qmax(self: ActivationBits) i32 {
        return switch (self) {
            .int4 => HI4_INT4_QMAX,
            .int8 => HI4_INT8_QMAX,
        };
    }

    pub fn levels(self: ActivationBits) usize {
        return switch (self) {
            .int4 => HI4_INT4_LEVELS,
            .int8 => HI4_INT8_LEVELS,
        };
    }

    pub fn codeBits(self: ActivationBits) u8 {
        return switch (self) {
            .int4 => 4,
            .int8 => 8,
        };
    }
};

pub const ActivationRange = struct {
    qmin: i32,
    qmax: i32,
};

/// Effective code range. Symmetric mode is only defined for int8 and fixes
/// the zero point at 0 with codes in `[-127, 127]`.
pub fn activationRange(bits: ActivationBits, symmetric: bool) !ActivationRange {
    if (symmetric and bits != .int8) return error.InvalidActivationSymmetry;
    if (symmetric) return .{ .qmin = HI4_INT8_SYM_QMIN, .qmax = HI4_INT8_SYM_QMAX };
    return .{ .qmin = bits.qmin(), .qmax = bits.qmax() };
}

pub fn activationQuantName(bits: ActivationBits, symmetric: bool) ![]const u8 {
    _ = try activationRange(bits, symmetric);
    return switch (bits) {
        .int4 => HI4_ACTIVATION_QUANT_ASYM_INT4,
        .int8 => if (symmetric) HI4_ACTIVATION_QUANT_SYM_INT8 else HI4_ACTIVATION_QUANT_ASYM_INT8,
    };
}

pub const ActivationQuant = struct {
    bits: ActivationBits,
    symmetric: bool,
};

pub fn parseActivationQuant(name: []const u8) !ActivationQuant {
    if (std.mem.eql(u8, name, HI4_ACTIVATION_QUANT_ASYM_INT4)) {
        return .{ .bits = .int4, .symmetric = false };
    }
    if (std.mem.eql(u8, name, HI4_ACTIVATION_QUANT_ASYM_INT8)) {
        return .{ .bits = .int8, .symmetric = false };
    }
    if (std.mem.eql(u8, name, HI4_ACTIVATION_QUANT_SYM_INT8)) {
        return .{ .bits = .int8, .symmetric = true };
    }
    return error.InvalidActivationQuant;
}

pub const ActivationQuantOptions = struct {
    bits: ActivationBits = .int4,
    /// Master QAD switch: scale-multiplier x grid-phase search.
    qad: bool = true,
    /// Search grid phase shifts in addition to the center phase. When false,
    /// only the scale multiplier candidates at the center phase are searched.
    search_phases: bool = true,
    /// Closed-form least-squares scale/zero-point refinement after QAD search.
    refine_scale: bool = true,
    refine_iters: usize = 2,
    /// Per-group symmetric int8 (zero point 0, codes `[-127, 127]`).
    symmetric: bool = false,
};

pub const ActivationGroupResult = struct {
    sa: f32 = 0.0,
    zp: f32 = 0.0,
    sse: f32 = 0.0,
    mse: f32 = 0.0,
    scale_index: usize = 0,
    phase_index: usize = 0,
    refined: bool = false,
};

fn quantizeValueAssume(x: f32, sa: f32, zp: f32, qmin_f: f32, qmax_f: f32) i8 {
    const z: f32 = (x - zp) / sa;
    const qf: f32 = roundHalfEvenF32(z);
    const qc: f32 = std.math.clamp(qf, qmin_f, qmax_f);
    return @intFromFloat(qc);
}

fn groupSseRange(
    x: []const f32,
    sa: f32,
    zp: f32,
    qmin: i32,
    qmax: i32,
) f32 {
    const qmin_f: f32 = @floatFromInt(qmin);
    const qmax_f: f32 = @floatFromInt(qmax);
    var cost: f32 = 0.0;
    for (x) |v| {
        const q = quantizeValueAssume(v, sa, zp, qmin_f, qmax_f);
        const qf: f32 = @floatFromInt(q);
        const recon = qf * sa + zp;
        const d = v - recon;
        cost += d * d;
    }
    return cost;
}

/// Quantizes one value with explicit scale/offset and code limits.
pub fn quantizeActivationCode(x: f32, sa: f32, zp: f32, qmin: i32, qmax: i32) !i8 {
    if (qmin >= qmax) return error.InvalidActivationRange;
    if (!(sa > 0.0) or !std.math.isFinite(sa)) return error.InvalidActivationScale;
    if (!std.math.isFinite(zp)) return error.InvalidActivationScale;
    return quantizeValueAssume(
        x,
        sa,
        zp,
        @floatFromInt(qmin),
        @floatFromInt(qmax),
    );
}

/// Initial per-group grid from min/max (or amax for symmetric int8).
/// For asymmetric grids `sa = max((hi-lo)/span, 1e-6)` and the offset is
/// chosen so the grid spans `[lo, hi]` exactly:
/// `zp = mid + (0.5 + phase) * sa`; the non-QAD phase is 0.
pub fn initialActivationGrid(
    x: []const f32,
    bits: ActivationBits,
    symmetric: bool,
    out_sa: *f32,
    out_zp: *f32,
) !void {
    if (x.len == 0) return error.InvalidActivationGroup;
    const range = try activationRange(bits, symmetric);
    if (symmetric) {
        var amax: f32 = 0.0;
        for (x) |v| {
            const a = @abs(v);
            if (a > amax) amax = a;
        }
        var sa: f32 = amax / @as(f32, @floatFromInt(range.qmax));
        if (sa < HI4_ACT_MIN_SCALE) sa = HI4_ACT_MIN_SCALE;
        out_sa.* = sa;
        out_zp.* = 0.0;
        return;
    }

    var lo: f32 = std.math.inf(f32);
    var hi: f32 = -std.math.inf(f32);
    for (x) |v| {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    const span: f32 = @floatFromInt(range.qmax - range.qmin);
    var sa: f32 = (hi - lo) / span;
    if (sa < HI4_ACT_MIN_SCALE) sa = HI4_ACT_MIN_SCALE;
    const mid: f32 = 0.5 * (hi + lo);
    const center_mul: f32 = -0.5 * @as(f32, @floatFromInt(range.qmin + range.qmax));
    out_sa.* = sa;
    out_zp.* = mid + center_mul * sa;
}

fn groupMid(x: []const f32) f32 {
    var lo: f32 = std.math.inf(f32);
    var hi: f32 = -std.math.inf(f32);
    for (x) |v| {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
    }
    return 0.5 * (hi + lo);
}

/// HI4 QAD candidate search over `scale_mults x phase_shifts` against the
/// exact group sum of squared reconstruction errors. Writes the winning codes
/// to `out_q`. For symmetric int8 only the scale candidates are evaluated
/// (zero point stays 0).
pub fn searchActivationPhaseGroup(
    x: []const f32,
    bits: ActivationBits,
    symmetric: bool,
    scale_mults: []const f32,
    phase_shifts: []const f32,
    out_q: []i8,
) !ActivationGroupResult {
    if (x.len == 0) return error.InvalidActivationGroup;
    if (out_q.len != x.len) return error.InvalidOutputShape;
    if (scale_mults.len == 0 or phase_shifts.len == 0) return error.InvalidPhaseSearchOptions;
    const range = try activationRange(bits, symmetric);
    const qmin_f: f32 = @floatFromInt(range.qmin);
    const qmax_f: f32 = @floatFromInt(range.qmax);

    var sa0: f32 = undefined;
    var zp0: f32 = undefined;
    try initialActivationGrid(x, bits, symmetric, &sa0, &zp0);
    const mid: f32 = if (symmetric) 0.0 else groupMid(x);
    const center_mul: f32 = -0.5 * @as(f32, @floatFromInt(range.qmin + range.qmax));

    var best_cost: f32 = std.math.inf(f32);
    var best_sa: f32 = sa0;
    var best_zp: f32 = zp0;
    var best_mi: usize = 0;
    var best_si: usize = 0;
    const shift_count: usize = if (symmetric) 1 else phase_shifts.len;

    for (scale_mults, 0..) |mult, mi| {
        const sa_c: f32 = sa0 * mult;
        if (!(sa_c > 0.0) or !std.math.isFinite(sa_c)) continue;
        for (0..shift_count) |si| {
            const dz: f32 = if (symmetric) 0.0 else phase_shifts[si];
            const zp_c: f32 = if (symmetric) 0.0 else mid + (center_mul + dz) * sa_c;
            const cost = groupSseRange(x, sa_c, zp_c, range.qmin, range.qmax);
            if (cost < best_cost) {
                best_cost = cost;
                best_sa = sa_c;
                best_zp = zp_c;
                best_mi = mi;
                best_si = si;
            }
        }
    }

    if (!std.math.isFinite(best_cost)) {
        // All candidates non-finite (e.g. NaN inputs): fall back to the plain
        // grid so behavior stays deterministic.
        best_sa = sa0;
        best_zp = zp0;
        best_cost = groupSseRange(x, best_sa, best_zp, range.qmin, range.qmax);
        best_mi = 0;
        best_si = 0;
    }

    for (x, 0..) |v, j| {
        out_q[j] = quantizeValueAssume(v, best_sa, best_zp, qmin_f, qmax_f);
    }
    const n_f: f32 = @floatFromInt(x.len);
    return .{
        .sa = best_sa,
        .zp = best_zp,
        .sse = best_cost,
        .mse = best_cost / n_f,
        .scale_index = best_mi,
        .phase_index = best_si,
        .refined = false,
    };
}

/// Closed-form least-squares scale (and offset) refinement for fixed codes.
/// Symmetric mode keeps `zp = 0`; asymmetric mode solves the 2x2 normal
/// equations for `(sa, zp)` in `x ~= q * sa + zp`. Degenerate or non-finite
/// solutions keep the input pair. Accumulates in f64, stores f32.
pub fn refineActivationGroupScale(
    x: []const f32,
    q: []const i8,
    symmetric: bool,
    sa: f32,
    zp: f32,
    out_sa: *f32,
    out_zp: *f32,
) !void {
    if (x.len == 0) return error.InvalidActivationGroup;
    if (q.len != x.len) return error.InvalidOutputShape;
    out_sa.* = sa;
    out_zp.* = if (symmetric) 0.0 else zp;

    if (symmetric) {
        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (x, q) |xv, qv| {
            const qd: f64 = @floatFromInt(qv);
            num += qd * @as(f64, xv);
            den += qd * qd;
        }
        if (!(den > 0.0) or !std.math.isFinite(den)) return;
        var cand: f64 = num / den;
        if (!std.math.isFinite(cand) or !(cand > 0.0)) return;
        if (cand < HI4_ACT_MIN_SCALE_F64) cand = HI4_ACT_MIN_SCALE_F64;
        out_sa.* = @floatCast(cand);
        out_zp.* = 0.0;
        return;
    }

    const n: f64 = @floatFromInt(x.len);
    var sum_x: f64 = 0.0;
    var sum_q: f64 = 0.0;
    var sum_qq: f64 = 0.0;
    var sum_qx: f64 = 0.0;
    for (x, q) |xv, qv| {
        const xd: f64 = xv;
        const qd: f64 = @floatFromInt(qv);
        sum_x += xd;
        sum_q += qd;
        sum_qq += qd * qd;
        sum_qx += qd * xd;
    }
    const denom = n * sum_qq - sum_q * sum_q;
    if (!(denom > 0.0) or !std.math.isFinite(denom)) return;
    var cand_sa = (n * sum_qx - sum_q * sum_x) / denom;
    if (!std.math.isFinite(cand_sa) or !(cand_sa > 0.0)) return;
    if (cand_sa < HI4_ACT_MIN_SCALE_F64) cand_sa = HI4_ACT_MIN_SCALE_F64;
    const cand_zp = (sum_x - cand_sa * sum_q) / n;
    if (!std.math.isFinite(cand_zp)) return;
    out_sa.* = @floatCast(cand_sa);
    out_zp.* = @floatCast(cand_zp);
}

/// Quantizes one group of values. Non-QAD uses the plain min/max grid. QAD
/// runs the HI4 phase/scale search and (when `refine_scale` is set) iterates
/// closed-form scale refinement, accepting each candidate only when the group
/// SSE strictly improves.
pub fn quantizeActivationGroup(
    x: []const f32,
    options: ActivationQuantOptions,
    out_q: []i8,
) !ActivationGroupResult {
    if (x.len == 0) return error.InvalidActivationGroup;
    if (out_q.len != x.len) return error.InvalidOutputShape;
    const range = try activationRange(options.bits, options.symmetric);
    const qmin_f: f32 = @floatFromInt(range.qmin);
    const qmax_f: f32 = @floatFromInt(range.qmax);
    const n_f: f32 = @floatFromInt(x.len);

    var sa0: f32 = undefined;
    var zp0: f32 = undefined;
    try initialActivationGrid(x, options.bits, options.symmetric, &sa0, &zp0);

    if (!options.qad) {
        for (x, 0..) |v, j| {
            out_q[j] = quantizeValueAssume(v, sa0, zp0, qmin_f, qmax_f);
        }
        const cost = groupSseRange(x, sa0, zp0, range.qmin, range.qmax);
        return .{
            .sa = sa0,
            .zp = zp0,
            .sse = cost,
            .mse = cost / n_f,
            .scale_index = 0,
            .phase_index = 0,
            .refined = false,
        };
    }

    const zero_shift = [_]f32{0.0};
    const shifts: []const f32 = if (options.search_phases)
        &HI4_ACT_QAD_PHASE_SHIFTS
    else
        &zero_shift;
    var result = try searchActivationPhaseGroup(
        x,
        options.bits,
        options.symmetric,
        &HI4_ACT_QAD_SA_MULTS,
        shifts,
        out_q,
    );

    if (options.refine_scale and options.refine_iters > 0) {
        var iter: usize = 0;
        const max_iters = @min(options.refine_iters, HI4_ACT_MAX_REFINE_ITERS);
        while (iter < max_iters) : (iter += 1) {
            var cand_sa = result.sa;
            var cand_zp = result.zp;
            try refineActivationGroupScale(
                x,
                out_q,
                options.symmetric,
                result.sa,
                result.zp,
                &cand_sa,
                &cand_zp,
            );
            if (cand_sa == result.sa and cand_zp == result.zp) break;
            const cand_sse = groupSseRange(x, cand_sa, cand_zp, range.qmin, range.qmax);
            if (!(cand_sse < result.sse)) break;
            for (x, 0..) |v, j| {
                out_q[j] = quantizeValueAssume(v, cand_sa, cand_zp, qmin_f, qmax_f);
            }
            result.sa = cand_sa;
            result.zp = cand_zp;
            result.sse = cand_sse;
            result.mse = cand_sse / n_f;
            result.refined = true;
        }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Matrix activation quantization/dequantization
// ---------------------------------------------------------------------------

pub const ActivationQuantized = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    group: usize,
    bits: ActivationBits,
    symmetric: bool,
    q: []i8,
    sa: []f32,
    zp: []f32,

    pub fn deinit(self: *ActivationQuantized) void {
        if (self.q.len != 0) self.allocator.free(self.q);
        if (self.sa.len != 0) self.allocator.free(self.sa);
        if (self.zp.len != 0) self.allocator.free(self.zp);
        self.* = undefined;
    }

    pub fn groupsPerRow(self: *const ActivationQuantized) usize {
        if (self.group == 0) return 0;
        return self.cols / self.group;
    }

    pub fn shape(self: *const ActivationQuantized) [2]usize {
        return .{ self.rows, self.cols };
    }
};

fn activationMatrixGroups(rows: usize, cols: usize, group: usize, input_len: usize) !usize {
    if (group == 0) return error.InvalidActivationGroup;
    if (cols == 0) {
        if (input_len != 0) return error.InvalidActivationShape;
        return 0;
    }
    if (cols % group != 0) return error.InvalidActivationGroup;
    const n = try mulSize(rows, cols);
    if (input_len != n) return error.InvalidActivationShape;
    return cols / group;
}

/// Allocation-free activation quantization into caller-provided slices.
/// `a` is `[rows, cols]`; `q_out` is `[rows, cols]`; `sa_out`/`zp_out` are
/// `[rows, cols/group]`.
pub fn quantizeActivationsInto(
    a: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    options: ActivationQuantOptions,
    q_out: []i8,
    sa_out: []f32,
    zp_out: []f32,
) !void {
    const ng = try activationMatrixGroups(rows, cols, group, a.len);
    const n = try mulSize(rows, cols);
    const ngroups_total = try mulSize(rows, ng);
    if (q_out.len != n) return error.InvalidOutputShape;
    if (sa_out.len != ngroups_total or zp_out.len != ngroups_total) {
        return error.InvalidOutputShape;
    }
    if (rows == 0 or cols == 0) return;

    for (0..rows) |r| {
        const arow = a[r * cols ..][0..cols];
        const qrow = q_out[r * cols ..][0..cols];
        const sarow = sa_out[r * ng ..][0..ng];
        const zprow = zp_out[r * ng ..][0..ng];
        for (0..ng) |g| {
            const base = g * group;
            const res = try quantizeActivationGroup(
                arow[base..][0..group],
                options,
                qrow[base..][0..group],
            );
            sarow[g] = res.sa;
            zprow[g] = res.zp;
        }
    }
}

/// Allocates and returns `(q [M,K], sa [M,K/group], zp [M,K/group])`.
pub fn quantizeActivations(
    allocator: std.mem.Allocator,
    a: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    options: ActivationQuantOptions,
) !ActivationQuantized {
    const ng = try activationMatrixGroups(rows, cols, group, a.len);
    const n = try mulSize(rows, cols);
    const ng_total = try mulSize(rows, ng);
    const q = try allocator.alloc(i8, n);
    errdefer allocator.free(q);
    const sa = try allocator.alloc(f32, ng_total);
    errdefer allocator.free(sa);
    const zp = try allocator.alloc(f32, ng_total);
    errdefer allocator.free(zp);
    try quantizeActivationsInto(a, rows, cols, group, options, q, sa, zp);
    return .{
        .allocator = allocator,
        .rows = rows,
        .cols = cols,
        .group = group,
        .bits = options.bits,
        .symmetric = options.symmetric,
        .q = q,
        .sa = sa,
        .zp = zp,
    };
}

/// Exact HI4 v0 / Python-compatible per-group asymmetric int4 activation
/// quantization (9-pair QAD search when `qad` is true, no extra refinement).
pub fn quantizeActivationsHi4Into(
    a: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    qad: bool,
    q_out: []i8,
    sa_out: []f32,
    zp_out: []f32,
) !void {
    return quantizeActivationsInto(a, rows, cols, group, .{
        .bits = .int4,
        .qad = qad,
        .search_phases = true,
        .refine_scale = false,
        .refine_iters = 0,
        .symmetric = false,
    }, q_out, sa_out, zp_out);
}

pub fn quantizeActivationsHi4(
    allocator: std.mem.Allocator,
    a: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    qad: bool,
) !ActivationQuantized {
    return quantizeActivations(allocator, a, rows, cols, group, .{
        .bits = .int4,
        .qad = qad,
        .search_phases = true,
        .refine_scale = false,
        .refine_iters = 0,
        .symmetric = false,
    });
}

/// Reference activation dequantization for one group: `sa * q + zp`.
pub fn dequantizeActivationGroup(
    q: []const i8,
    sa: f32,
    zp: f32,
    out: []f32,
) !void {
    if (q.len != out.len) return error.InvalidOutputShape;
    for (q, 0..) |qv, i| {
        const qf: f32 = @floatFromInt(qv);
        out[i] = qf * sa + zp;
    }
}

pub fn dequantizeActivationsInto(
    q: []const i8,
    sa: []const f32,
    zp: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    out: []f32,
) !void {
    const ng = try activationMatrixGroups(rows, cols, group, q.len);
    const n = try mulSize(rows, cols);
    const ng_total = try mulSize(rows, ng);
    if (sa.len != ng_total or zp.len != ng_total) return error.InvalidOutputShape;
    if (out.len != n) return error.InvalidOutputShape;
    if (rows == 0 or cols == 0) return;

    for (0..rows) |r| {
        const qrow = q[r * cols ..][0..cols];
        const sarow = sa[r * ng ..][0..ng];
        const zprow = zp[r * ng ..][0..ng];
        const orow = out[r * cols ..][0..cols];
        for (0..ng) |g| {
            const sa_v = sarow[g];
            const zp_v = zprow[g];
            const base = g * group;
            for (0..group) |j| {
                const qf: f32 = @floatFromInt(qrow[base + j]);
                orow[base + j] = qf * sa_v + zp_v;
            }
        }
    }
}

pub fn dequantizeActivations(
    allocator: std.mem.Allocator,
    q: []const i8,
    sa: []const f32,
    zp: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
) ![]f32 {
    const n = try mulSize(rows, cols);
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    try dequantizeActivationsInto(q, sa, zp, rows, cols, group, out);
    return out;
}

pub fn dequantizeActivationsHi4Into(
    q: []const i8,
    sa: []const f32,
    zp: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    out: []f32,
) !void {
    return dequantizeActivationsInto(q, sa, zp, rows, cols, group, out);
}

pub fn dequantizeActivationsHi4(
    allocator: std.mem.Allocator,
    q: []const i8,
    sa: []const f32,
    zp: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
) ![]f32 {
    return dequantizeActivations(allocator, q, sa, zp, rows, cols, group);
}

// ---------------------------------------------------------------------------
// Int4/int8 packing
// ---------------------------------------------------------------------------

pub fn int4Nibble(word: u32, lane: usize) i8 {
    std.debug.assert(lane < 8);
    const shift: u5 = @intCast(lane * 4);
    const nib: u32 = (word >> shift) & 0xF;
    return if (nib >= 8) @as(i8, @intCast(nib)) - 16 else @as(i8, @intCast(nib));
}

pub fn int4NibbleI32(word: u32, lane: usize) i32 {
    return @intCast(int4Nibble(word, lane));
}

pub fn packInt4Word8(codes: [8]i8) u32 {
    var word: u32 = 0;
    for (codes, 0..) |q, j| {
        const nib: u32 = @as(u32, @as(u8, @bitCast(q))) & 0xF;
        word |= nib << @as(u5, @intCast(j * 4));
    }
    return word;
}

pub fn unpackInt4Word8(word: u32) [8]i8 {
    var out: [8]i8 = undefined;
    for (0..8) |j| out[j] = int4Nibble(word, j);
    return out;
}

/// Packs `[-8, 7]` codes `[rows, cols]` into little-endian nibble words
/// `[rows, cols/8]` (lane 0 = low nibble).
pub fn packInt4(
    q: []const i8,
    rows: usize,
    cols: usize,
    out_words: []u32,
) !void {
    if (cols % 8 != 0) return error.InvalidActivationShape;
    const n = try mulSize(rows, cols);
    if (q.len != n) return error.InvalidActivationShape;
    const wpr = cols / 8;
    if (out_words.len != try mulSize(rows, wpr)) return error.InvalidOutputShape;
    for (q) |v| {
        if (v < @as(i8, @intCast(HI4_INT4_QMIN)) or v > @as(i8, @intCast(HI4_INT4_QMAX))) {
            return error.InvalidInt4Code;
        }
    }
    for (0..rows) |r| {
        const qrow = q[r * cols ..][0..cols];
        const wrow = out_words[r * wpr ..][0..wpr];
        for (0..wpr) |wi| {
            var codes: [8]i8 = undefined;
            for (0..8) |j| codes[j] = qrow[wi * 8 + j];
            wrow[wi] = packInt4Word8(codes);
        }
    }
}

/// Inverse of `packInt4`.
pub fn unpackInt4(
    words: []const u32,
    rows: usize,
    cols: usize,
    out_q: []i8,
) !void {
    if (cols % 8 != 0) return error.InvalidActivationShape;
    const wpr = cols / 8;
    if (words.len != try mulSize(rows, wpr)) return error.InvalidInputShape;
    if (out_q.len != try mulSize(rows, cols)) return error.InvalidOutputShape;
    for (0..rows) |r| {
        const wrow = words[r * wpr ..][0..wpr];
        const qrow = out_q[r * cols ..][0..cols];
        for (0..wpr) |wi| {
            const w = wrow[wi];
            for (0..8) |j| qrow[wi * 8 + j] = int4Nibble(w, j);
        }
    }
}

/// Packs signed int8 activation codes as raw bytes.
pub fn packInt8(q: []const i8, out_bytes: []u8) !void {
    if (out_bytes.len != q.len) return error.InvalidOutputShape;
    for (q, 0..) |v, i| out_bytes[i] = @bitCast(v);
}

/// Inverse of `packInt8`.
pub fn unpackInt8(bytes: []const u8, out_q: []i8) !void {
    if (out_q.len != bytes.len) return error.InvalidOutputShape;
    for (bytes, 0..) |b, i| out_q[i] = @bitCast(b);
}

/// Dequantizes packed int4 activation words directly (no temporary code
/// buffer): `q * sa + zp` per group.
pub fn dequantizePackedInt4ActivationsInto(
    words: []const u32,
    rows: usize,
    cols: usize,
    sa: []const f32,
    zp: []const f32,
    group: usize,
    out: []f32,
) !void {
    const ng = try activationMatrixGroups(rows, cols, group, try mulSize(rows, cols));
    if (cols % 8 != 0) return error.InvalidActivationShape;
    if (words.len != try mulSize(rows, cols / 8)) return error.InvalidInputShape;
    const ng_total = try mulSize(rows, ng);
    if (sa.len != ng_total or zp.len != ng_total) return error.InvalidOutputShape;
    if (out.len != try mulSize(rows, cols)) return error.InvalidOutputShape;
    if (rows == 0 or cols == 0) return;

    const wpr = cols / 8;
    for (0..rows) |r| {
        const wrow = words[r * wpr ..][0..wpr];
        const sarow = sa[r * ng ..][0..ng];
        const zprow = zp[r * ng ..][0..ng];
        const orow = out[r * cols ..][0..cols];
        for (0..wpr) |wi| {
            const w = wrow[wi];
            for (0..8) |lane| {
                const c = wi * 8 + lane;
                const g = c / group;
                const qf: f32 = @floatFromInt(int4Nibble(w, lane));
                orow[c] = qf * sarow[g] + zprow[g];
            }
        }
    }
}

pub fn dequantizePackedInt4Activations(
    allocator: std.mem.Allocator,
    words: []const u32,
    rows: usize,
    cols: usize,
    sa: []const f32,
    zp: []const f32,
    group: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, try mulSize(rows, cols));
    errdefer allocator.free(out);
    try dequantizePackedInt4ActivationsInto(words, rows, cols, sa, zp, group, out);
    return out;
}

// ---------------------------------------------------------------------------
// Signed FWHT-128 activation rotation (HI4 transform)
// ---------------------------------------------------------------------------

/// HI2/HI4 column sign-flip PRNG: `(seed ^ idx) * HASH_MUL` high bit.
pub fn colSign(seed: u32, idx: u32) f32 {
    const h = (seed ^ idx) *% HASH_MUL;
    return if ((h >> 31) != 0) -1.0 else 1.0;
}

pub fn fillRotationSigns(cols: usize, seed: u32, out_signs: []i8) !void {
    if (out_signs.len != cols) return error.InvalidOutputShape;
    for (0..cols) |j| {
        out_signs[j] = if (colSign(seed, @intCast(j)) < 0.0) -1 else 1;
    }
}

fn fwht128F64Inplace(s: *[ROT_TILE]f64) void {
    var n: usize = 1;
    while (n < ROT_TILE) : (n *= 2) {
        var i: usize = 0;
        while (i < ROT_TILE) : (i += 2 * n) {
            for (0..n) |j| {
                const a = s[i + j];
                const b = s[i + n + j];
                s[i + j] = a + b;
                s[i + n + j] = a - b;
            }
        }
    }
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(ROT_TILE)));
    for (s) |*v| v.* *= scale;
}

/// 128-wide normalized FWHT in place (`1/sqrt(128)` scaling).
pub fn fwht128InPlace(vec: *[ROT_TILE]f32) void {
    var tmp: [ROT_TILE]f64 = undefined;
    for (vec, 0..) |v, i| tmp[i] = @floatCast(v);
    fwht128F64Inplace(&tmp);
    for (vec, 0..) |*v, i| v.* = @floatCast(tmp[i]);
}

/// Forward activation rotation: optional per-column signs then FWHT-128 per
/// 128-wide block (`rows x cols`, `cols % 128 == 0`). `signs == null` matches
/// the kernel's unrotated-sign path (`signs_va == 0`).
pub fn rotateActivationHad128InPlace(
    x: []f32,
    rows: usize,
    cols: usize,
    signs: ?[]const i8,
) !void {
    if (cols % ROT_TILE != 0) return error.InvalidRotationLength;
    if (x.len != try mulSize(rows, cols)) return error.InvalidActivationShape;
    if (signs) |s| {
        if (s.len != cols) return error.InvalidRotationLength;
    }
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        var base: usize = 0;
        while (base < cols) : (base += ROT_TILE) {
            var tmp: [ROT_TILE]f64 = undefined;
            for (0..ROT_TILE) |j| {
                const sign: f64 = if (signs) |s| (if (s[base + j] < 0) -1.0 else 1.0) else 1.0;
                tmp[j] = @as(f64, row[base + j]) * sign;
            }
            fwht128F64Inplace(&tmp);
            for (0..ROT_TILE) |j| row[base + j] = @floatCast(tmp[j]);
        }
    }
}

/// Inverse of `rotateActivationHad128InPlace`: FWHT-128 then signs.
pub fn unrotateActivationHad128InPlace(
    x: []f32,
    rows: usize,
    cols: usize,
    signs: ?[]const i8,
) !void {
    if (cols % ROT_TILE != 0) return error.InvalidRotationLength;
    if (x.len != try mulSize(rows, cols)) return error.InvalidActivationShape;
    if (signs) |s| {
        if (s.len != cols) return error.InvalidRotationLength;
    }
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        var base: usize = 0;
        while (base < cols) : (base += ROT_TILE) {
            var tmp: [ROT_TILE]f64 = undefined;
            for (0..ROT_TILE) |j| tmp[j] = @floatCast(row[base + j]);
            fwht128F64Inplace(&tmp);
            for (0..ROT_TILE) |j| {
                const sign: f64 = if (signs) |s| (if (s[base + j] < 0) -1.0 else 1.0) else 1.0;
                row[base + j] = @floatCast(tmp[j] * sign);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Export options, manifest (quantization_config) and report
// ---------------------------------------------------------------------------

pub const ExportOptions = struct {
    group: usize = HI4_ACTIVATION_GROUP,
    gptq: bool = true,
    qad: bool = true,
    act_order: bool = true,
    escape_rows_frac: f64 = 0.0,
    escape_cols_frac: f64 = 0.0,
    activation_qad: bool = true,
    activation_bits: ActivationBits = .int4,
    activation_symmetric: bool = false,
    calibrated: bool = false,
    corpus_hash: []const u8 = "",
    damp: f64 = 0.01,
    verify: bool = true,
};

fn escapeFracValid(frac: f64) bool {
    return std.math.isFinite(frac) and frac >= 0.0 and frac < 1.0;
}

pub fn validateExportOptions(options: ExportOptions) !void {
    if (!groupSupported(options.group)) return error.InvalidHi4Group;
    if (!escapeFracValid(options.escape_rows_frac)) return error.InvalidEscapeRowsFraction;
    if (!escapeFracValid(options.escape_cols_frac)) return error.InvalidEscapeColsFraction;
    _ = try activationRange(options.activation_bits, options.activation_symmetric);
    if (!std.math.isFinite(options.damp) or options.damp < 0.0) return error.InvalidDamp;
}

/// Python `int(round(frac * dim))` (round-half-to-even).
pub fn escapeCount(frac: f64, dim: usize) !usize {
    if (!escapeFracValid(frac)) return error.InvalidEscapeFraction;
    const scaled = frac * @as(f64, @floatFromInt(dim));
    const rounded = roundHalfEvenF64(scaled);
    if (!(rounded > 0.0)) return 0;
    if (!std.math.isFinite(rounded)) return error.InvalidEscapeFraction;
    return @intFromFloat(rounded);
}

pub fn actualBpw(qbytes: u64, weights: u64) f64 {
    const denom: f64 = @floatFromInt(@max(weights, @as(u64, 1)));
    return 8.0 * @as(f64, @floatFromInt(qbytes)) / denom;
}

pub fn sha256Hex(bytes: []const u8) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

/// SHA-256 of the calibration corpus bytes, lower-case hex.
pub fn corpusHashHex(corpus: []const u8) [64]u8 {
    return sha256Hex(corpus);
}

pub const QuantizationConfig = struct {
    quant_method: []const u8 = HI4_QUANT_METHOD,
    version: []const u8 = HI4_VERSION,
    group_size: usize = HI4_ACTIVATION_GROUP,
    activation_group_size: usize = HI4_ACTIVATION_GROUP,
    activation_quant: []const u8 = HI4_ACTIVATION_QUANT,
    activation_qad: bool = true,
    rotation: []const u8 = HI4_ROTATION,
    gptq: bool = false,
    qad: bool = true,
    act_order_gptq: bool = false,
    escapes_row_frac: f64 = 0.0,
    escapes_col_frac: f64 = 0.0,
    bpw: f64 = 0.0,
    calibrated: bool = false,
    corpus_hash: []const u8 = "",
    owned_hash: ?[]u8 = null,

    pub fn deinit(self: *QuantizationConfig, allocator: std.mem.Allocator) void {
        if (self.owned_hash) |h| {
            allocator.free(h);
            self.owned_hash = null;
        }
        self.corpus_hash = "";
    }
};

pub const SqnrSample = struct {
    name: []const u8,
    db: f64,
};

pub const SqnrEntry = struct {
    name: []u8,
    sqnr_db: f64,
};

pub const ExportReport = struct {
    quant_method: []const u8 = HI4_QUANT_METHOD,
    version: []const u8 = HI4_VERSION,
    quantized_layers: usize = 0,
    non_quant_tensors: usize = 0,
    weights: u64 = 0,
    bpw: f64 = 0.0,
    elapsed_s: f64 = 0.0,
    sqnr_db: []SqnrEntry = &.{},
    sqnr_min_db: ?f64 = null,
    calibrated: bool = false,
    gptq: bool = false,
    qad: bool = false,
    activation_qad: bool = false,
    activation_quant: []const u8 = HI4_ACTIVATION_QUANT,
    group_size: usize = HI4_ACTIVATION_GROUP,
    activation_group_size: usize = HI4_ACTIVATION_GROUP,
    corpus_hash: []const u8 = "",
    owned_hash: ?[]u8 = null,

    pub fn deinit(self: *ExportReport, allocator: std.mem.Allocator) void {
        for (self.sqnr_db) |entry| allocator.free(entry.name);
        if (self.sqnr_db.len != 0) allocator.free(self.sqnr_db);
        if (self.owned_hash) |h| allocator.free(h);
        self.* = .{};
    }
};

pub fn buildQuantizationConfig(
    options: ExportOptions,
    actual_bpw: f64,
) !QuantizationConfig {
    try validateExportOptions(options);
    const quant_name = try activationQuantName(options.activation_bits, options.activation_symmetric);
    return .{
        .quant_method = HI4_QUANT_METHOD,
        .version = HI4_VERSION,
        .group_size = options.group,
        .activation_group_size = options.group,
        .activation_quant = quant_name,
        .activation_qad = options.activation_qad,
        .rotation = HI4_ROTATION,
        .gptq = options.gptq and options.calibrated,
        .qad = options.qad,
        .act_order_gptq = options.act_order and options.gptq and options.calibrated,
        .escapes_row_frac = options.escape_rows_frac,
        .escapes_col_frac = options.escape_cols_frac,
        .bpw = roundToPlaces(actual_bpw, 4),
        .calibrated = options.calibrated,
        .corpus_hash = options.corpus_hash,
        .owned_hash = null,
    };
}

pub fn quantizationConfigToJson(
    allocator: std.mem.Allocator,
    cfg: QuantizationConfig,
) ![]u8 {
    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var w: std.json.Stringify = .{
        .writer = &out.writer,
        .options = .{ .whitespace = .indent_2 },
    };
    try w.beginObject();
    try w.objectField("quant_method");
    try w.write(cfg.quant_method);
    try w.objectField("version");
    try w.write(cfg.version);
    try w.objectField("group_size");
    try w.write(cfg.group_size);
    try w.objectField("activation_group_size");
    try w.write(cfg.activation_group_size);
    try w.objectField("activation_quant");
    try w.write(cfg.activation_quant);
    try w.objectField("activation_qad");
    try w.write(cfg.activation_qad);
    try w.objectField("rotation");
    try w.write(cfg.rotation);
    try w.objectField("gptq");
    try w.write(cfg.gptq);
    try w.objectField("qad");
    try w.write(cfg.qad);
    try w.objectField("act_order_gptq");
    try w.write(cfg.act_order_gptq);
    try w.objectField("escapes");
    try w.beginObject();
    try w.objectField("row_frac");
    try w.write(cfg.escapes_row_frac);
    try w.objectField("col_frac");
    try w.write(cfg.escapes_col_frac);
    try w.endObject();
    try w.objectField("bpw");
    try w.write(cfg.bpw);
    try w.objectField("calibrated");
    try w.write(cfg.calibrated);
    try w.objectField("corpus_hash");
    try w.write(cfg.corpus_hash);
    try w.endObject();
    return out.toOwnedSlice();
}

fn jsonObject(v: std.json.Value) !std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
        else => error.InvalidJsonType,
    };
}

fn jsonField(obj: std.json.ObjectMap, key: []const u8) !std.json.Value {
    return obj.get(key) orelse error.MissingJsonField;
}

fn jsonString(v: std.json.Value) ![]const u8 {
    return switch (v) {
        .string => |s| s,
        else => error.InvalidJsonType,
    };
}

fn jsonBool(v: std.json.Value) !bool {
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidJsonType,
    };
}

fn jsonF64(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        .number_string => |s| std.fmt.parseFloat(f64, s) catch error.InvalidJsonNumber,
        else => error.InvalidJsonType,
    };
}

fn jsonUsize(v: std.json.Value) !usize {
    return switch (v) {
        .integer => |i| if (i < 0) error.InvalidJsonNumber else @intCast(i),
        else => error.InvalidJsonType,
    };
}

fn jsonU64(v: std.json.Value) !u64 {
    return switch (v) {
        .integer => |i| if (i < 0) error.InvalidJsonNumber else @intCast(i),
        else => error.InvalidJsonType,
    };
}

fn isAcceptedHi4Version(version: []const u8) bool {
    return std.mem.eql(u8, version, HI4_VERSION) or std.mem.eql(u8, version, HI4_VERSION_ALIAS_V2);
}

pub fn quantizationConfigFromJson(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) !QuantizationConfig {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch
        return error.InvalidConfigJson;
    defer parsed.deinit();
    const obj = try jsonObject(parsed.value);

    const quant_method = try jsonString(try jsonField(obj, "quant_method"));
    if (!std.mem.eql(u8, quant_method, HI4_QUANT_METHOD)) return error.UnsupportedHi4Config;
    if (obj.get("version")) |vv| {
        const version = try jsonString(vv);
        if (!isAcceptedHi4Version(version)) return error.UnsupportedHi4Version;
    }
    const group_size = try jsonUsize(try jsonField(obj, "group_size"));
    if (!groupSupported(group_size)) return error.InvalidHi4Group;
    const activation_group_size = if (obj.get("activation_group_size")) |v|
        try jsonUsize(v)
    else
        group_size;
    if (activation_group_size != group_size) return error.InvalidHi4Group;
    const activation_quant = if (obj.get("activation_quant")) |v|
        try jsonString(v)
    else
        HI4_ACTIVATION_QUANT;
    const parsed_quant = parseActivationQuant(activation_quant) catch
        return error.UnsupportedHi4Config;
    const activation_qad = try jsonBool(try jsonField(obj, "activation_qad"));
    const rotation_raw = try jsonString(try jsonField(obj, "rotation"));
    const rotation = if (std.mem.eql(u8, rotation_raw, "none"))
        "none"
    else if (std.mem.eql(u8, rotation_raw, HI4_ROTATION))
        HI4_ROTATION
    else
        return error.UnsupportedHi4Rotation;
    const gptq = try jsonBool(try jsonField(obj, "gptq"));
    const qad = try jsonBool(try jsonField(obj, "qad"));
    const act_order_gptq = try jsonBool(try jsonField(obj, "act_order_gptq"));
    const escapes_obj = try jsonObject(try jsonField(obj, "escapes"));
    const row_frac = try jsonF64(try jsonField(escapes_obj, "row_frac"));
    const col_frac = try jsonF64(try jsonField(escapes_obj, "col_frac"));
    const bpw = try jsonF64(try jsonField(obj, "bpw"));
    const calibrated = if (obj.get("calibrated")) |v| try jsonBool(v) else false;
    const corpus_hash = if (obj.get("corpus_hash")) |v| try jsonString(v) else "";

    var owned_hash: ?[]u8 = null;
    if (corpus_hash.len != 0) {
        owned_hash = try allocator.dupe(u8, corpus_hash);
    }
    errdefer if (owned_hash) |h| allocator.free(h);

    const canonical_quant = try activationQuantName(parsed_quant.bits, parsed_quant.symmetric);
    return .{
        .quant_method = HI4_QUANT_METHOD,
        .version = HI4_VERSION,
        .group_size = group_size,
        .activation_group_size = activation_group_size,
        .activation_quant = canonical_quant,
        .activation_qad = activation_qad,
        .rotation = rotation,
        .gptq = gptq,
        .qad = qad,
        .act_order_gptq = act_order_gptq,
        .escapes_row_frac = row_frac,
        .escapes_col_frac = col_frac,
        .bpw = bpw,
        .calibrated = calibrated,
        .corpus_hash = if (owned_hash) |h| h else "",
        .owned_hash = owned_hash,
    };
}

/// Replaces/inserts `config["quantization_config"]` in an existing model
/// `config.json` payload, preserving all other keys, and pretty-prints with
/// two-space indentation plus a trailing newline.
pub fn applyQuantizationConfigToConfigJson(
    allocator: std.mem.Allocator,
    src_config_json: []const u8,
    cfg: QuantizationConfig,
) ![]u8 {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, src_config_json, .{}) catch
        return error.InvalidConfigJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;

    const qbytes = try quantizationConfigToJson(allocator, cfg);
    defer allocator.free(qbytes);
    var qparsed = std.json.parseFromSlice(std.json.Value, allocator, qbytes, .{}) catch
        return error.OutOfMemory;
    defer qparsed.deinit();
    parsed.value.object.put(allocator, "quantization_config", qparsed.value) catch
        return error.OutOfMemory;

    const body = std.json.Stringify.valueAlloc(
        allocator,
        parsed.value,
        .{ .whitespace = .indent_2 },
    ) catch return error.OutOfMemory;
    errdefer allocator.free(body);
    const out = try allocator.alloc(u8, body.len + 1);
    @memcpy(out[0..body.len], body);
    out[body.len] = '\n';
    allocator.free(body);
    return out;
}

/// Port of `_sqnr`: 10*log10(sum(x^2) / max(sum((x-y)^2), 1e-30)) in f64.
pub fn sqnrDb(x: []const f32, y: []const f32) !f64 {
    if (x.len != y.len) return error.InvalidInputShape;
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (x, y) |xv, yv| {
        const xd: f64 = @floatCast(xv);
        const yd: f64 = @floatCast(yv);
        num += xd * xd;
        const d = xd - yd;
        den += d * d;
    }
    const floor_den = @max(den, 1e-30);
    return 10.0 * std.math.log10(num / floor_den);
}

const ReportMeta = struct {
    calibrated: bool = false,
    gptq: bool = false,
    qad: bool = false,
    activation_qad: bool = false,
    activation_quant: []const u8 = HI4_ACTIVATION_QUANT,
    group_size: usize = HI4_ACTIVATION_GROUP,
    activation_group_size: usize = HI4_ACTIVATION_GROUP,
    corpus_hash: []const u8 = "",
};

fn buildExportReportInternal(
    allocator: std.mem.Allocator,
    quantized_layers: usize,
    non_quant_tensors: usize,
    weights: u64,
    qbytes: u64,
    elapsed_s: f64,
    sqnr_samples: ?[]const SqnrSample,
    meta: ReportMeta,
) !ExportReport {
    var entries: []SqnrEntry = &.{};
    var min_db: ?f64 = null;
    if (sqnr_samples) |samples| {
        if (samples.len > 0) {
            entries = try allocator.alloc(SqnrEntry, samples.len);
            var built: usize = 0;
            errdefer {
                for (entries[0..built]) |entry| allocator.free(entry.name);
                allocator.free(entries);
            }
            for (samples) |sample| {
                const name = try allocator.dupe(u8, sample.name);
                entries[built] = .{
                    .name = name,
                    .sqnr_db = roundToPlaces(sample.db, 3),
                };
                built += 1;
            }
            var m = entries[0].sqnr_db;
            for (entries[1..]) |entry| {
                if (entry.sqnr_db < m) m = entry.sqnr_db;
            }
            min_db = m;
        }
    }
    return .{
        .quant_method = HI4_QUANT_METHOD,
        .version = HI4_VERSION,
        .quantized_layers = quantized_layers,
        .non_quant_tensors = non_quant_tensors,
        .weights = weights,
        .bpw = roundToPlaces(actualBpw(qbytes, weights), 4),
        .elapsed_s = roundToPlaces(elapsed_s, 1),
        .sqnr_db = entries,
        .sqnr_min_db = min_db,
        .calibrated = meta.calibrated,
        .gptq = meta.gptq,
        .qad = meta.qad,
        .activation_qad = meta.activation_qad,
        .activation_quant = meta.activation_quant,
        .group_size = meta.group_size,
        .activation_group_size = meta.activation_group_size,
        .corpus_hash = meta.corpus_hash,
        .owned_hash = null,
    };
}

pub fn buildExportReport(
    allocator: std.mem.Allocator,
    quantized_layers: usize,
    non_quant_tensors: usize,
    weights: u64,
    qbytes: u64,
    elapsed_s: f64,
    sqnr_samples: ?[]const SqnrSample,
) !ExportReport {
    return buildExportReportInternal(
        allocator,
        quantized_layers,
        non_quant_tensors,
        weights,
        qbytes,
        elapsed_s,
        sqnr_samples,
        .{},
    );
}

pub fn buildExportReportWithOptions(
    allocator: std.mem.Allocator,
    options: ExportOptions,
    quantized_layers: usize,
    non_quant_tensors: usize,
    weights: u64,
    qbytes: u64,
    elapsed_s: f64,
    sqnr_samples: ?[]const SqnrSample,
) !ExportReport {
    try validateExportOptions(options);
    return buildExportReportInternal(
        allocator,
        quantized_layers,
        non_quant_tensors,
        weights,
        qbytes,
        elapsed_s,
        sqnr_samples,
        .{
            .calibrated = options.calibrated,
            .gptq = options.gptq and options.calibrated,
            .qad = options.qad,
            .activation_qad = options.activation_qad,
            .activation_quant = try activationQuantName(options.activation_bits, options.activation_symmetric),
            .group_size = options.group,
            .activation_group_size = options.group,
            .corpus_hash = options.corpus_hash,
        },
    );
}

pub fn exportReportToJson(
    allocator: std.mem.Allocator,
    report: ExportReport,
) ![]u8 {
    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var w: std.json.Stringify = .{
        .writer = &out.writer,
        .options = .{ .whitespace = .indent_2 },
    };
    try w.beginObject();
    try w.objectField("quant_method");
    try w.write(report.quant_method);
    try w.objectField("version");
    try w.write(report.version);
    try w.objectField("quantized_layers");
    try w.write(report.quantized_layers);
    try w.objectField("non_quant_tensors");
    try w.write(report.non_quant_tensors);
    try w.objectField("weights");
    try w.write(report.weights);
    try w.objectField("bpw");
    try w.write(report.bpw);
    try w.objectField("elapsed_s");
    try w.write(report.elapsed_s);
    try w.objectField("calibrated");
    try w.write(report.calibrated);
    try w.objectField("gptq");
    try w.write(report.gptq);
    try w.objectField("qad");
    try w.write(report.qad);
    try w.objectField("activation_qad");
    try w.write(report.activation_qad);
    try w.objectField("activation_quant");
    try w.write(report.activation_quant);
    try w.objectField("group_size");
    try w.write(report.group_size);
    try w.objectField("activation_group_size");
    try w.write(report.activation_group_size);
    try w.objectField("corpus_hash");
    try w.write(report.corpus_hash);
    if (report.sqnr_db.len > 0) {
        try w.objectField("sqnr_db");
        try w.beginObject();
        for (report.sqnr_db) |entry| {
            try w.objectField(entry.name);
            try w.write(entry.sqnr_db);
        }
        try w.endObject();
        try w.objectField("sqnr_min_db");
        const min_db = report.sqnr_min_db orelse return error.InvalidExportReport;
        try w.write(min_db);
    }
    try w.endObject();
    try out.writer.writeByte('\n');
    return out.toOwnedSlice();
}

pub fn exportReportFromJson(
    allocator: std.mem.Allocator,
    bytes: []const u8,
) !ExportReport {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{}) catch
        return error.InvalidExportReport;
    defer parsed.deinit();
    const obj = try jsonObject(parsed.value);
    const quant_method = try jsonString(try jsonField(obj, "quant_method"));
    if (!std.mem.eql(u8, quant_method, HI4_QUANT_METHOD)) return error.InvalidExportReport;
    if (obj.get("version")) |vv| {
        const version = try jsonString(vv);
        if (!isAcceptedHi4Version(version)) return error.InvalidExportReport;
    }
    const quantized_layers = try jsonUsize(try jsonField(obj, "quantized_layers"));
    const non_quant_tensors = try jsonUsize(try jsonField(obj, "non_quant_tensors"));
    const weights = try jsonU64(try jsonField(obj, "weights"));
    const bpw = try jsonF64(try jsonField(obj, "bpw"));
    const elapsed_s = try jsonF64(try jsonField(obj, "elapsed_s"));
    const calibrated = if (obj.get("calibrated")) |v| try jsonBool(v) else false;
    const gptq = if (obj.get("gptq")) |v| try jsonBool(v) else false;
    const qad = if (obj.get("qad")) |v| try jsonBool(v) else false;
    const activation_qad = if (obj.get("activation_qad")) |v| try jsonBool(v) else false;
    const activation_quant_raw = if (obj.get("activation_quant")) |v|
        try jsonString(v)
    else
        HI4_ACTIVATION_QUANT;
    const parsed_quant = parseActivationQuant(activation_quant_raw) catch
        return error.InvalidExportReport;
    const activation_quant = try activationQuantName(parsed_quant.bits, parsed_quant.symmetric);
    const group_size = if (obj.get("group_size")) |v|
        try jsonUsize(v)
    else
        HI4_ACTIVATION_GROUP;
    const activation_group_size = if (obj.get("activation_group_size")) |v|
        try jsonUsize(v)
    else
        group_size;
    if (!groupSupported(group_size) or activation_group_size != group_size) {
        return error.InvalidExportReport;
    }
    const corpus_hash = if (obj.get("corpus_hash")) |v| try jsonString(v) else "";

    var list: std.ArrayList(SqnrEntry) = .empty;
    errdefer {
        for (list.items) |entry| allocator.free(entry.name);
        list.deinit(allocator);
    }
    var min_db: ?f64 = null;
    if (obj.get("sqnr_db")) |sv| {
        const sobj = try jsonObject(sv);
        var it = sobj.iterator();
        while (it.next()) |entry| {
            const name = try allocator.dupe(u8, entry.key_ptr.*);
            errdefer allocator.free(name);
            const val = try jsonF64(entry.value_ptr.*);
            try list.append(allocator, .{ .name = name, .sqnr_db = val });
        }
        if (obj.get("sqnr_min_db")) |mv| {
            min_db = try jsonF64(mv);
        } else if (list.items.len > 0) {
            var m = list.items[0].sqnr_db;
            for (list.items[1..]) |entry| {
                if (entry.sqnr_db < m) m = entry.sqnr_db;
            }
            min_db = m;
        }
    }
    const entries: []SqnrEntry = if (list.items.len > 0)
        try list.toOwnedSlice(allocator)
    else blk: {
        list.deinit(allocator);
        break :blk &.{};
    };
    errdefer {
        for (entries) |entry| allocator.free(entry.name);
        if (entries.len != 0) allocator.free(entries);
    }

    var owned_hash: ?[]u8 = null;
    if (corpus_hash.len != 0) {
        owned_hash = try allocator.dupe(u8, corpus_hash);
    }
    errdefer if (owned_hash) |h| allocator.free(h);

    return .{
        .quant_method = HI4_QUANT_METHOD,
        .version = HI4_VERSION,
        .quantized_layers = quantized_layers,
        .non_quant_tensors = non_quant_tensors,
        .weights = weights,
        .bpw = bpw,
        .elapsed_s = elapsed_s,
        .sqnr_db = entries,
        .sqnr_min_db = min_db,
        .calibrated = calibrated,
        .gptq = gptq,
        .qad = qad,
        .activation_qad = activation_qad,
        .activation_quant = activation_quant,
        .group_size = group_size,
        .activation_group_size = activation_group_size,
        .corpus_hash = if (owned_hash) |h| h else "",
        .owned_hash = owned_hash,
    };
}

// ---------------------------------------------------------------------------
// Sharded safetensors output metadata and deterministic writer
// ---------------------------------------------------------------------------

pub const FieldDType = enum {
    f64,
    f32,
    f16,
    bf16,
    f8_e4m3,
    f8_e5m2,
    i64,
    i32,
    i16,
    i8,
    u64,
    u32,
    u16,
    u8,
    bool_t,

    pub fn safetensorsName(self: FieldDType) []const u8 {
        return switch (self) {
            .f64 => "F64",
            .f32 => "F32",
            .f16 => "F16",
            .bf16 => "BF16",
            .f8_e4m3 => "F8_E4M3",
            .f8_e5m2 => "F8_E5M2",
            .i64 => "I64",
            .i32 => "I32",
            .i16 => "I16",
            .i8 => "I8",
            .u64 => "U64",
            .u32 => "U32",
            .u16 => "U16",
            .u8 => "U8",
            .bool_t => "BOOL",
        };
    }

    pub fn byteSize(self: FieldDType) usize {
        return switch (self) {
            .f64, .i64, .u64 => 8,
            .f32, .i32, .u32 => 4,
            .f16, .bf16, .i16, .u16 => 2,
            .f8_e4m3, .f8_e5m2, .i8, .u8, .bool_t => 1,
        };
    }

    pub fn fromSafetensorsName(name: []const u8) !FieldDType {
        inline for (@typeInfo(FieldDType).@"enum".field_names) |field_name| {
            const dt: FieldDType = @field(FieldDType, field_name);
            if (std.mem.eql(u8, name, dt.safetensorsName())) return dt;
        }
        return error.UnsupportedFieldDType;
    }
};

pub const TensorField = struct {
    name: []const u8,
    dtype: FieldDType,
    shape: []const usize,
    data: []const u8,

    pub fn numel(self: *const TensorField) !usize {
        var n: usize = 1;
        for (self.shape) |dim| n = std.math.mul(usize, n, dim) catch return error.InvalidTensorShape;
        return n;
    }

    pub fn validateBytes(self: *const TensorField) !void {
        if (self.name.len == 0) return error.InvalidTensorName;
        const n = try self.numel();
        const expected = std.math.mul(usize, n, self.dtype.byteSize()) catch
            return error.InvalidTensorBytes;
        if (expected != self.data.len) return error.InvalidTensorBytes;
    }
};

pub const SafetensorsMetadataEntry = struct {
    key: []const u8,
    value: []const u8,
};

pub const SHARD_INDEX_FILENAME: []const u8 = "model.safetensors.index.json";
pub const SHARD_NAME_BUF_LEN: usize = 96;

pub const HI4_SAFETENSORS_METADATA = [_]SafetensorsMetadataEntry{
    .{ .key = "format", .value = "pt" },
    .{ .key = "hi4_version", .value = HI4_VERSION },
};

pub const ShardRange = struct {
    /// First field index in this shard (inclusive).
    field_start: usize,
    /// Field index one past the last field in this shard (exclusive).
    field_end: usize,
    payload_bytes: u64,
};

pub const ShardPlan = struct {
    allocator: std.mem.Allocator,
    shards: []ShardRange,
    total_bytes: u64,

    pub fn deinit(self: *ShardPlan) void {
        self.allocator.free(self.shards);
        self.* = undefined;
    }

    pub fn shardCount(self: *const ShardPlan) usize {
        return self.shards.len;
    }
};

pub fn shardFileName(
    buffer: []u8,
    shard_index: usize,
    shard_count: usize,
) ![]const u8 {
    if (shard_count == 0 or shard_index >= shard_count) return error.InvalidShardIndex;
    return std.fmt.bufPrint(
        buffer,
        "model-{d:0>5}-of-{d:0>5}.safetensors",
        .{ shard_index + 1, shard_count },
    );
}

/// Plan shard boundaries for `fields` using a payload-byte budget per shard.
/// Field order is preserved; a field is never split across shards.
pub fn planShards(
    allocator: std.mem.Allocator,
    fields: []const TensorField,
    budget_bytes: usize,
) !ShardPlan {
    if (budget_bytes == 0) return error.InvalidShardBudget;
    if (fields.len == 0) return error.EmptyTensorSet;

    var ranges = std.ArrayList(ShardRange).empty;
    errdefer ranges.deinit(allocator);

    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();

    var total_bytes: u64 = 0;
    var shard_start: usize = 0;
    var shard_bytes: usize = 0;

    for (fields, 0..) |field, i| {
        try field.validateBytes();
        if (seen.contains(field.name)) return error.DuplicateTensorName;
        try seen.put(field.name, {});

        if (field.data.len > budget_bytes) return error.TensorExceedsShardBudget;

        if (i > shard_start and field.data.len > budget_bytes - shard_bytes) {
            try ranges.append(allocator, .{
                .field_start = shard_start,
                .field_end = i,
                .payload_bytes = @intCast(shard_bytes),
            });
            shard_start = i;
            shard_bytes = 0;
        }

        shard_bytes += field.data.len;
        total_bytes = std.math.add(u64, total_bytes, @intCast(field.data.len)) catch
            return error.TotalSizeOverflow;
    }

    try ranges.append(allocator, .{
        .field_start = shard_start,
        .field_end = fields.len,
        .payload_bytes = @intCast(shard_bytes),
    });

    return .{
        .allocator = allocator,
        .shards = try ranges.toOwnedSlice(allocator),
        .total_bytes = total_bytes,
    };
}

fn lessMetadataEntry(_: void, a: SafetensorsMetadataEntry, b: SafetensorsMetadataEntry) bool {
    return std.mem.order(u8, a.key, b.key) == .lt;
}

/// Returns a sorted copy of `metadata`; keys must be non-empty and unique.
fn sortedMetadata(
    allocator: std.mem.Allocator,
    metadata: []const SafetensorsMetadataEntry,
) ![]SafetensorsMetadataEntry {
    const out = try allocator.dupe(SafetensorsMetadataEntry, metadata);
    errdefer allocator.free(out);
    for (out) |entry| {
        if (entry.key.len == 0) return error.InvalidMetadataKey;
        if (std.mem.eql(u8, entry.key, "__metadata__")) return error.InvalidMetadataKey;
    }
    std.mem.sort(SafetensorsMetadataEntry, out, {}, lessMetadataEntry);
    for (1..out.len) |i| {
        if (std.mem.eql(u8, out[i - 1].key, out[i].key)) return error.DuplicateMetadataKey;
    }
    return out;
}

pub fn shardIndexToJson(
    allocator: std.mem.Allocator,
    fields: []const TensorField,
    plan: *const ShardPlan,
    metadata: []const SafetensorsMetadataEntry,
) ![]u8 {
    if (fields.len == 0) return error.EmptyTensorSet;
    if (plan.shards.len == 0) return error.InvalidShardPlan;

    const sorted_meta = try sortedMetadata(allocator, metadata);
    defer allocator.free(sorted_meta);
    for (sorted_meta) |entry| {
        if (std.mem.eql(u8, entry.key, "total_size")) return error.InvalidMetadataKey;
    }

    const shard_of_field = try allocator.alloc(usize, fields.len);
    defer allocator.free(shard_of_field);
    @memset(shard_of_field, std.math.maxInt(usize));
    var covered: usize = 0;
    for (plan.shards, 0..) |range, si| {
        if (range.field_start > range.field_end or range.field_end > fields.len) {
            return error.InvalidShardPlan;
        }
        var payload: u64 = 0;
        for (range.field_start..range.field_end) |fi| {
            if (shard_of_field[fi] != std.math.maxInt(usize)) return error.InvalidShardPlan;
            shard_of_field[fi] = si;
            payload = std.math.add(u64, payload, @intCast(fields[fi].data.len)) catch
                return error.TotalSizeOverflow;
        }
        if (payload != range.payload_bytes) return error.InvalidShardPlan;
        covered += range.field_end - range.field_start;
    }
    if (covered != fields.len) return error.InvalidShardPlan;

    const order = try allocator.alloc(usize, fields.len);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = i;
    const SortCtx = struct {
        fields: []const TensorField,
        fn less(ctx: @This(), a: usize, b: usize) bool {
            return std.mem.order(
                u8,
                ctx.fields[a].name,
                ctx.fields[b].name,
            ) == .lt;
        }
    };
    std.mem.sort(usize, order, SortCtx{ .fields = fields }, SortCtx.less);
    for (1..order.len) |i| {
        if (std.mem.eql(u8, fields[order[i - 1]].name, fields[order[i]].name)) {
            return error.DuplicateTensorName;
        }
    }

    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var w: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
    try w.beginObject();
    try w.objectField("metadata");
    try w.beginObject();
    try w.objectField("total_size");
    try w.write(plan.total_bytes);
    for (sorted_meta) |entry| {
        try w.objectField(entry.key);
        try w.write(entry.value);
    }
    try w.endObject();
    try w.objectField("weight_map");
    try w.beginObject();
    for (order) |fi| {
        var name_buf: [SHARD_NAME_BUF_LEN]u8 = undefined;
        const shard_name = try shardFileName(&name_buf, shard_of_field[fi], plan.shards.len);
        try w.objectField(fields[fi].name);
        try w.write(shard_name);
    }
    try w.endObject();
    try w.endObject();
    return out.toOwnedSlice();
}

fn createOutputFile(io: std.Io, path: []const u8) !std.Io.File {
    return if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
}

fn writeSafetensorsWithSortedMetadata(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    fields: []const TensorField,
    sorted_meta: []const SafetensorsMetadataEntry,
) !void {
    var header = std.Io.Writer.Allocating.init(allocator);
    defer header.deinit();
    var jw: std.json.Stringify = .{ .writer = &header.writer, .options = .{} };
    try jw.beginObject();
    if (sorted_meta.len != 0) {
        try jw.objectField("__metadata__");
        try jw.beginObject();
        for (sorted_meta) |entry| {
            try jw.objectField(entry.key);
            try jw.write(entry.value);
        }
        try jw.endObject();
    }
    var off: usize = 0;
    for (fields) |field| {
        try field.validateBytes();
        const end = std.math.add(usize, off, field.data.len) catch
            return error.InvalidTensorBytes;
        try jw.objectField(field.name);
        try jw.beginObject();
        try jw.objectField("dtype");
        try jw.write(field.dtype.safetensorsName());
        try jw.objectField("shape");
        try jw.beginArray();
        for (field.shape) |dim| try jw.write(dim);
        try jw.endArray();
        try jw.objectField("data_offsets");
        try jw.beginArray();
        try jw.write(off);
        try jw.write(end);
        try jw.endArray();
        try jw.endObject();
        off = end;
    }
    try jw.endObject();

    const header_bytes = header.written();
    if (header_bytes.len > std.math.maxInt(u64)) return error.InvalidHeaderSize;
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(header_bytes.len), .little);
    const file = try createOutputFile(io, path);
    defer file.close(io);
    try file.writeStreamingAll(io, &len_buf);
    try file.writeStreamingAll(io, header_bytes);
    for (fields) |field| try file.writeStreamingAll(io, field.data);
}

/// Writes a set of tensor fields as one safetensors container with metadata
/// embedded in the header. Deterministic: field order is preserved and metadata
/// keys are emitted in sorted order.
pub fn writeTensorFieldsSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    fields: []const TensorField,
    metadata: []const SafetensorsMetadataEntry,
) !void {
    if (fields.len == 0) return error.EmptyTensorSet;
    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    for (fields) |field| {
        try field.validateBytes();
        if (seen.contains(field.name)) return error.DuplicateTensorName;
        try seen.put(field.name, {});
    }
    const sorted_meta = try sortedMetadata(allocator, metadata);
    defer allocator.free(sorted_meta);
    return writeSafetensorsWithSortedMetadata(allocator, io, path, fields, sorted_meta);
}

/// Writes sharded safetensors files plus `model.safetensors.index.json` into
/// `out_dir`. Every shard header carries `metadata`; the index metadata carries
/// `total_size` plus the sorted metadata entries. Returns the owned shard plan;
/// call `deinit` on it.
pub fn writeTensorFieldsSafetensorsSharded(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir: []const u8,
    fields: []const TensorField,
    metadata: []const SafetensorsMetadataEntry,
    budget_bytes: usize,
) !ShardPlan {
    var plan = try planShards(allocator, fields, budget_bytes);
    errdefer plan.deinit();
    const sorted_meta = try sortedMetadata(allocator, metadata);
    defer allocator.free(sorted_meta);
    for (sorted_meta) |entry| {
        if (std.mem.eql(u8, entry.key, "total_size")) return error.InvalidMetadataKey;
    }

    for (plan.shards, 0..) |range, shard_index| {
        var name_buf: [SHARD_NAME_BUF_LEN]u8 = undefined;
        const shard_name = try shardFileName(&name_buf, shard_index, plan.shards.len);
        const shard_path = try std.fs.path.join(allocator, &.{ out_dir, shard_name });
        defer allocator.free(shard_path);
        try writeSafetensorsWithSortedMetadata(
            allocator,
            io,
            shard_path,
            fields[range.field_start..range.field_end],
            sorted_meta,
        );
    }

    const index_json = try shardIndexToJson(allocator, fields, &plan, metadata);
    defer allocator.free(index_json);
    const index_path = try std.fs.path.join(allocator, &.{ out_dir, SHARD_INDEX_FILENAME });
    defer allocator.free(index_path);
    const file = try createOutputFile(io, index_path);
    defer file.close(io);
    try file.writeStreamingAll(io, index_json);

    return plan;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn expectCloseAbs(actual: f32, expected: f32, tol: f32) !void {
    try std.testing.expect(std.math.isFinite(actual));
    try std.testing.expect(@abs(actual - expected) <= tol);
}

fn arrayMse(a: []const f32, b: []const f32) !f64 {
    if (a.len != b.len) return error.InvalidInputShape;
    if (a.len == 0) return 0.0;
    var sum: f64 = 0.0;
    for (a, b) |av, bv| {
        const d: f64 = @as(f64, av) - @as(f64, bv);
        sum += d * d;
    }
    return sum / @as(f64, @floatFromInt(a.len));
}

fn fixedQErr(x: []const f32, q: []const i8, sa: f32, zp: f32) f64 {
    var sum: f64 = 0.0;
    for (x, q) |xv, qv| {
        const recon: f32 = @as(f32, @floatFromInt(qv)) * sa + zp;
        const d: f64 = @as(f64, xv) - @as(f64, recon);
        sum += d * d;
    }
    return sum;
}

test "hi4 activation round-trip all 16 int4 levels with QAD on/off" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 16), ActivationBits.int4.levels());
    try std.testing.expectEqual(@as(u8, 4), ActivationBits.int4.codeBits());
    try std.testing.expectEqual(@as(i32, -8), ActivationBits.int4.qmin());
    try std.testing.expectEqual(@as(i32, 7), ActivationBits.int4.qmax());
    var x: [32]f32 = undefined;
    for (0..32) |i| {
        const level: i32 = @as(i32, @intCast(i % 16)) - 8;
        x[i] = @floatFromInt(level);
    }
    const groups = [_]usize{ 32 };
    for (groups) |group| {
        const ng = x.len / group;
        const qad_modes = [_]bool{ false, true };
        for (qad_modes) |qad| {
            var q: [32]i8 = undefined;
            var sa: [2]f32 = undefined;
            var zp: [2]f32 = undefined;
            try quantizeActivationsHi4Into(
                x[0..],
                1,
                x.len,
                group,
                qad,
                q[0..],
                sa[0..ng],
                zp[0..ng],
            );
            for (0..ng) |g| {
                var seen: [16]bool = @splat(false);
                for (0..group) |j| {
                    const v = q[g * group + j];
                    try std.testing.expect(v >= -8 and v <= 7);
                    seen[@intCast(@as(i32, v) + 8)] = true;
                }
                for (seen) |s| try std.testing.expect(s);
            }
            var recon: [32]f32 = undefined;
            try dequantizeActivationsHi4Into(
                q[0..],
                sa[0..ng],
                zp[0..ng],
                1,
                x.len,
                group,
                recon[0..],
            );
            for (x, recon) |a, b| {
                try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
            }
            var owned = try quantizeActivationsHi4(allocator, x[0..], 1, x.len, group, qad);
            defer owned.deinit();
            try std.testing.expectEqualSlices(i8, q[0..], owned.q);
            try std.testing.expectEqual(@as(usize, ng), owned.sa.len);
            try std.testing.expectEqual(@as(usize, ng), owned.zp.len);

            // Generic path including closed-form QAD scale refinement must keep
            // all 16 exact levels through quantization/dequantization.
            const opts = ActivationQuantOptions{
                .bits = .int4,
                .qad = qad,
                .search_phases = true,
                .refine_scale = qad,
                .refine_iters = 2,
                .symmetric = false,
            };
            var q2: [32]i8 = undefined;
            var sa2: [2]f32 = undefined;
            var zp2: [2]f32 = undefined;
            try quantizeActivationsInto(
                x[0..],
                1,
                x.len,
                group,
                opts,
                q2[0..],
                sa2[0..ng],
                zp2[0..ng],
            );
            var recon2: [32]f32 = undefined;
            try dequantizeActivationsInto(
                q2[0..],
                sa2[0..ng],
                zp2[0..ng],
                1,
                x.len,
                group,
                recon2[0..],
            );
            for (x, recon2) |a, b| {
                try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
            }
        }
    }
}

test "per-group int8 activation quantization round-trip and bounds" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 256), ActivationBits.int8.levels());
    try std.testing.expectEqual(@as(u8, 8), ActivationBits.int8.codeBits());
    try std.testing.expectEqual(@as(i32, -128), ActivationBits.int8.qmin());
    try std.testing.expectEqual(@as(i32, 127), ActivationBits.int8.qmax());
    try std.testing.expectError(
        error.InvalidActivationSymmetry,
        activationRange(.int4, true),
    );
    var x: [64]f32 = undefined;
    for (0..64) |i| {
        const raw: i32 = @as(i32, @intCast((i * 13 + 5) % 53)) - 26;
        x[i] = @as(f32, @floatFromInt(raw)) / 8.0;
    }
    const groups = [_]usize{ 32 };
    for (groups) |group| {
        const qad_modes = [_]bool{ false, true };
        for (qad_modes) |qad| {
            const sym_modes = [_]bool{ false, true };
            for (sym_modes) |sym| {
                const opts = ActivationQuantOptions{
                    .bits = .int8,
                    .qad = qad,
                    .search_phases = true,
                    .refine_scale = qad,
                    .refine_iters = 2,
                    .symmetric = sym,
                };
                var quant = try quantizeActivations(allocator, x[0..], 1, x.len, group, opts);
                defer quant.deinit();
                try std.testing.expectEqual(@as(usize, 1), quant.rows);
                try std.testing.expectEqual(x.len, quant.cols);
                try std.testing.expectEqual(x.len / group, quant.groupsPerRow());

                const qmin: i32 = if (sym) -127 else -128;
                for (quant.q) |v| {
                    try std.testing.expect(@as(i32, v) >= qmin and @as(i32, v) <= 127);
                }
                for (quant.sa) |s| try std.testing.expect(s > 0.0);
                if (sym) {
                    for (quant.zp) |z| try std.testing.expectEqual(@as(f32, 0.0), z);
                }
                const recon = try dequantizeActivations(
                    allocator,
                    quant.q,
                    quant.sa,
                    quant.zp,
                    1,
                    x.len,
                    group,
                );
                defer allocator.free(recon);
                const mse = try arrayMse(x[0..], recon);
                try std.testing.expect(mse < 0.01);

                var packed_bytes: [64]u8 = undefined;
                try packInt8(quant.q, packed_bytes[0..]);
                var back: [64]i8 = undefined;
                try unpackInt8(packed_bytes[0..], back[0..]);
                try std.testing.expectEqualSlices(i8, quant.q, back[0..]);
            }
        }
    }
}

test "QAD reduces activation MSE on a known vector" {
    // Fixed 16-element group spanning a wide dynamic range with a tail: the
    // plain min/max grid spends codes on the extremes; the 9-pair QAD search
    // finds a better scale/phase and closed-form refinement lowers it further.
    const x = [_]f32{
        -2.4, -1.9, -1.1, -0.8, -0.35, -0.1, 0.15, 0.3,
        0.55, 0.9,  1.25, 1.7,  2.05,  2.6,  3.2,  4.1,
    };
    var q_plain: [16]i8 = undefined;
    var q_search: [16]i8 = undefined;
    var q_refined: [16]i8 = undefined;

    const plain = try quantizeActivationGroup(x[0..], .{
        .bits = .int4,
        .qad = false,
    }, q_plain[0..]);
    const searched = try quantizeActivationGroup(x[0..], .{
        .bits = .int4,
        .qad = true,
        .search_phases = true,
        .refine_scale = false,
    }, q_search[0..]);
    const refined = try quantizeActivationGroup(x[0..], .{
        .bits = .int4,
        .qad = true,
        .search_phases = true,
        .refine_scale = true,
        .refine_iters = 4,
    }, q_refined[0..]);

    // Independent MSE recomputation from the packed codes/scales.
    var recon_plain: [16]f32 = undefined;
    var recon_search: [16]f32 = undefined;
    var recon_refined: [16]f32 = undefined;
    try dequantizeActivationGroup(q_plain[0..], plain.sa, plain.zp, recon_plain[0..]);
    try dequantizeActivationGroup(q_search[0..], searched.sa, searched.zp, recon_search[0..]);
    try dequantizeActivationGroup(q_refined[0..], refined.sa, refined.zp, recon_refined[0..]);
    const mse_plain = try arrayMse(x[0..], recon_plain[0..]);
    const mse_search = try arrayMse(x[0..], recon_search[0..]);
    const mse_refined = try arrayMse(x[0..], recon_refined[0..]);

    try std.testing.expect(mse_search <= mse_plain + 1e-12);
    try std.testing.expect(mse_search < mse_plain);
    try std.testing.expect(mse_refined <= mse_search + 1e-12);
    try std.testing.expect(mse_refined < mse_search);
    try std.testing.expect(refined.refined);
    try std.testing.expect(searched.scale_index < HI4_ACT_QAD_SA_MULTS.len);
    try std.testing.expect(searched.phase_index < HI4_ACT_QAD_PHASE_SHIFTS.len);

    try expectCloseAbs(searched.mse, @floatCast(mse_search), 1e-6);
    try expectCloseAbs(refined.mse, @floatCast(mse_refined), 1e-6);

    // Direct phase search agrees with the QAD group path (refinement off).
    var q_phase: [16]i8 = undefined;
    const phase_res = try searchActivationPhaseGroup(
        x[0..],
        .int4,
        false,
        &HI4_ACT_QAD_SA_MULTS,
        &HI4_ACT_QAD_PHASE_SHIFTS,
        q_phase[0..],
    );
    try std.testing.expectEqualSlices(i8, q_search[0..], q_phase[0..]);
    try std.testing.expectEqual(@as(u32, @bitCast(searched.sa)), @as(u32, @bitCast(phase_res.sa)));
    try std.testing.expectEqual(@as(u32, @bitCast(searched.zp)), @as(u32, @bitCast(phase_res.zp)));
}

test "closed-form activation QAD scale refinement" {
    const x = [_]f32{ -2.0, -1.0, 0.0, 1.0, 2.0, 2.0 };
    const q = [_]i8{ -2, -1, 0, 1, 2, 2 };

    var sa: f32 = 1.0;
    var zp: f32 = 0.25;
    const before = fixedQErr(&x, &q, sa, zp);
    try refineActivationGroupScale(&x, &q, false, sa, zp, &sa, &zp);
    const after = fixedQErr(&x, &q, sa, zp);
    try std.testing.expect(after < before);
    try expectCloseAbs(sa, 1.0, 1e-6);
    try expectCloseAbs(zp, 0.0, 1e-6);

    // Symmetric mode keeps zp=0 and solves the scale-only least squares.
    var sa_s: f32 = 1.5;
    var zp_s: f32 = 0.7;
    const before_s = fixedQErr(&x, &q, sa_s, 0.0);
    try refineActivationGroupScale(&x, &q, true, sa_s, zp_s, &sa_s, &zp_s);
    try std.testing.expectEqual(@as(f32, 0.0), zp_s);
    const after_s = fixedQErr(&x, &q, sa_s, 0.0);
    try std.testing.expect(after_s < before_s);
    try expectCloseAbs(sa_s, 1.0, 1e-6);

    // Degenerate all-zero codes leave the parameters unchanged.
    const qz = [_]i8{ 0, 0, 0, 0, 0, 0 };
    var sa_z: f32 = 1.2;
    var zp_z: f32 = 0.3;
    try refineActivationGroupScale(&x, &qz, false, 1.2, 0.3, &sa_z, &zp_z);
    try std.testing.expectEqual(@as(f32, 1.2), sa_z);
    try std.testing.expectEqual(@as(f32, 0.3), zp_z);
}

test "int4 nibble pack/unpack and packed dequantization" {
    try std.testing.expectEqual(@as(u32, 0x76543210), packInt4Word8(.{ 0, 1, 2, 3, 4, 5, 6, 7 }));
    const neg_codes = [_]i8{ -8, -1, -2, -3, -4, -5, -6, -7 };
    const neg_word = packInt4Word8(neg_codes);
    const unpacked_word = unpackInt4Word8(neg_word);
    try std.testing.expectEqualSlices(i8, neg_codes[0..], unpacked_word[0..]);
    try std.testing.expectEqual(@as(i32, -8), int4NibbleI32(neg_word, 0));
    try std.testing.expectEqual(@as(i32, -1), int4NibbleI32(neg_word, 1));

    const cols = 32;
    const rows = 2;
    var q: [rows * cols]i8 = undefined;
    for (0..q.len) |i| q[i] = @intCast(@as(i32, @intCast((i * 5 + 3) % 16)) - 8);
    var words: [rows * (cols / 8)]u32 = undefined;
    try packInt4(q[0..], rows, cols, words[0..]);
    var q_back: [rows * cols]i8 = undefined;
    try unpackInt4(words[0..], rows, cols, q_back[0..]);
    try std.testing.expectEqualSlices(i8, q[0..], q_back[0..]);

    // Bad codes are rejected instead of silently truncated.
    var bad = [_]i8{ 0, 0, 0, 0, 0, 0, 0, 8 };
    var bad_words: [1]u32 = undefined;
    try std.testing.expectError(error.InvalidInt4Code, packInt4(bad[0..], 1, 8, bad_words[0..]));

    const group = 32;
    const ng_total = rows * (cols / group);
    const sa = [_]f32{ 0.25, 0.5 };
    const zp = [_]f32{ -0.125, 0.25 };
    try std.testing.expectEqual(@as(usize, 2), ng_total);
    var recon_packed: [rows * cols]f32 = undefined;
    try dequantizePackedInt4ActivationsInto(
        words[0..],
        rows,
        cols,
        sa[0..ng_total],
        zp[0..ng_total],
        group,
        recon_packed[0..],
    );
    var recon_codes: [rows * cols]f32 = undefined;
    try dequantizeActivationsInto(
        q_back[0..],
        sa[0..ng_total],
        zp[0..ng_total],
        rows,
        cols,
        group,
        recon_codes[0..],
    );
    for (recon_packed, recon_codes) |a, b| {
        try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }
    const allocator = std.testing.allocator;
    const recon_alloc = try dequantizePackedInt4Activations(
        allocator,
        words[0..],
        rows,
        cols,
        sa[0..ng_total],
        zp[0..ng_total],
        group,
    );
    defer allocator.free(recon_alloc);
    for (recon_alloc, recon_packed) |a, b| {
        try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }
}

test "hi4 activation quantize known vectors match Python" {
    var a_buf: [64]f32 = undefined;
    for (0..2) |r| {
        for (0..32) |c| {
            const raw: i32 = @as(i32, @intCast((c * 7 + r * 11) % 23)) - 11;
            a_buf[r * 32 + c] = @as(f32, @floatFromInt(raw)) / 4.0;
        }
    }

    const expected_q0 = [_]i8{ -8, -3, 2, 6, -5, 0, 5, -6, -1, 4, -7, -3, 2, 7, -4, 1, 6, -5, 0, 5, -7, -2, 3, -8, -3, 2, 7, -4, 1, 6, -6, -1, 0, 5, -7, -2, 3, -8, -3, 2, 7, -4, 1, 6, -6, -1, 4, -7, -3, 2, 7, -4, 1, 6, -5, 0, 4, -7, -2, 3, -8, -3, 2, 6 };
    const expected_q1 = [_]i8{ -8, -3, 2, 6, -5, 0, 5, -6, -1, 4, -7, -3, 2, 7, -4, 1, 6, -5, 0, 5, -7, -2, 3, -8, -3, 2, 7, -5, 0, 5, -6, -1, 0, 5, -6, -1, 4, -8, -3, 2, 7, -4, 1, 6, -6, -1, 4, -7, -3, 2, 7, -4, 1, 5, -6, -1, 4, -7, -2, 3, -8, -3, 1, 6 };
    const sa0_bits = [_]u32{ 0x3ebbbbbc, 0x3eb33333, 0x3eb33333, 0x3ebbbbbc };
    const zp0_bits = [_]u32{ 0x3e3bbbbc, 0x3d4ccccc, 0x3d4ccccc, 0x3e3bbbbc };
    const sa1_bits = [_]u32{ 0x3ebbbbbc, 0x3eb33333, 0x3eb33333, 0x3ebbbbbc };
    const zp1_bits = [_]u32{ 0x3e3bbbbc, 0x3e0ccccc, 0xbd19999a, 0x3e8ccccd };
    const recon0_bits = [_]u32{
        0xc0300000, 0xbf6aaaab, 0x3f6aaaab, 0x40188889, 0xbfd33334, 0x3e3bbbbc, 0x40011111, 0xc0011111,
        0xbe3bbbbc, 0x3fd33334, 0xc0188888, 0xbf6aaaab, 0x3f6aaaab, 0x40300000, 0xbfa44444, 0x3f0ccccd,
        0x40099999, 0xbfd9999a, 0x3d4ccccc, 0x3fe66666, 0xc019999a, 0xbf266666, 0x3f8ccccc, 0xc0300000,
        0xbf7fffff, 0x3f400000, 0x40200000, 0xbfaccccd, 0x3ecccccc, 0x40099999, 0xc0033333, 0xbe99999a,
        0x3d4ccccc, 0x3fe66666, 0xc019999a, 0xbf266666, 0x3f8ccccc, 0xc0300000, 0xbf7fffff, 0x3f400000,
        0x40200000, 0xbfaccccd, 0x3ecccccc, 0x40099999, 0xc0033333, 0xbe99999a, 0x3fb99999, 0xc019999a,
        0xbf6aaaab, 0x3f6aaaab, 0x40300000, 0xbfa44444, 0x3f0ccccd, 0x40188889, 0xbfd33334, 0x3e3bbbbc,
        0x3fd33334, 0xc0188888, 0xbf0ccccd, 0x3fa44444, 0xc0300000, 0xbf6aaaab, 0x3f6aaaab, 0x40188889,
    };
    const recon1_bits = [_]u32{
        0xc0300000, 0xbf6aaaab, 0x3f6aaaab, 0x40188889, 0xbfd33334, 0x3e3bbbbc, 0x40011111, 0xc0011111,
        0xbe3bbbbc, 0x3fd33334, 0xc0188888, 0xbf6aaaab, 0x3f6aaaab, 0x40300000, 0xbfa44444, 0x3f0ccccd,
        0x400f3333, 0xbfce6666, 0x3e0ccccc, 0x3ff1999a, 0xc0140000, 0xbf100000, 0x3f980000, 0xc02a6666,
        0xbf699999, 0x3f566666, 0x4025999a, 0xbfce6666, 0x3e0ccccc, 0x3ff1999a, 0xbffb3332, 0xbe59999a,
        0xbd19999a, 0x3fdb3333, 0xc008cccc, 0xbec66666, 0x3fae6666, 0xc0359999, 0xbf8b3333, 0x3f299999,
        0x401a6667, 0xbfb80000, 0x3ea00000, 0x40040000, 0xc008cccc, 0xbec66666, 0x3fae6666, 0xc01f3333,
        0xbf533334, 0x3f811111, 0x4035ddde, 0xbf988889, 0x3f244444, 0x4006eeef, 0xbff66667, 0xbdbbbbbc,
        0x3fdeeeef, 0xc012aaaa, 0xbeeaaaab, 0x3fb00000, 0xc02a2222, 0xbf533334, 0x3f244444, 0x401e6667,
    };

    const cases = [_]struct {
        qad: bool,
        expected_q: []const i8,
        sa_bits: []const u32,
        zp_bits: []const u32,
        recon_bits: []const u32,
    }{
        .{ .qad = false, .expected_q = &expected_q0, .sa_bits = &sa0_bits, .zp_bits = &zp0_bits, .recon_bits = &recon0_bits },
        .{ .qad = true, .expected_q = &expected_q1, .sa_bits = &sa1_bits, .zp_bits = &zp1_bits, .recon_bits = &recon1_bits },
    };
    for (cases) |tc| {
        var q: [64]i8 = undefined;
        var sa: [4]f32 = undefined;
        var zp: [4]f32 = undefined;
        try quantizeActivationsHi4Into(
            a_buf[0..],
            2,
            32,
            16,
            tc.qad,
            q[0..],
            sa[0..],
            zp[0..],
        );
        try std.testing.expectEqualSlices(i8, tc.expected_q, q[0..]);
        for (sa, tc.sa_bits) |v, bits| {
            try std.testing.expectEqual(bits, @as(u32, @bitCast(v)));
        }
        for (zp, tc.zp_bits) |v, bits| {
            try std.testing.expectEqual(bits, @as(u32, @bitCast(v)));
        }
        var recon: [64]f32 = undefined;
        try dequantizeActivationsHi4Into(q[0..], sa[0..], zp[0..], 2, 32, 16, recon[0..]);
        for (recon, tc.recon_bits) |v, bits| {
            try std.testing.expectEqual(bits, @as(u32, @bitCast(v)));
        }
    }
}

test "signed FWHT-128 activation rotation round-trip" {
    var x: [2 * 128]f32 = undefined;
    for (0..x.len) |i| {
        const raw: i32 = @as(i32, @intCast((i * 37 + 11) % 101)) - 50;
        x[i] = @as(f32, @floatFromInt(raw)) / 17.0;
    }
    var y = x;
    var signs: [128]i8 = undefined;
    try fillRotationSigns(128, SEED_COL, signs[0..]);
    try rotateActivationHad128InPlace(y[0..], 2, 128, signs[0..]);
    try std.testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(x[0..]), std.mem.sliceAsBytes(y[0..])));
    try unrotateActivationHad128InPlace(y[0..], 2, 128, signs[0..]);
    for (x, y) |a, b| try expectCloseAbs(b, a, 1e-4);

    // Null signs path is also an involution.
    y = x;
    try rotateActivationHad128InPlace(y[0..], 2, 128, null);
    try unrotateActivationHad128InPlace(y[0..], 2, 128, null);
    for (x, y) |a, b| try expectCloseAbs(b, a, 1e-4);
}

test "hi4 export manifest and report round-trip with flags and corpus hash" {
    const allocator = std.testing.allocator;

    const empty_hex = corpusHashHex("");
    try std.testing.expectEqualStrings(
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        &empty_hex,
    );
    const corpus = "hi4 calibration corpus v0\n";
    const hex = corpusHashHex(corpus);
    const hex_again = corpusHashHex(corpus);
    try std.testing.expectEqualSlices(u8, &hex, &hex_again);
    try std.testing.expect(!std.mem.eql(u8, &hex, &empty_hex));
    for (hex) |ch| {
        try std.testing.expect((ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f'));
    }

    const opts = ExportOptions{
        .group = 32,
        .gptq = true,
        .qad = true,
        .act_order = true,
        .escape_rows_frac = 0.0,
        .escape_cols_frac = 0.0,
        .activation_qad = true,
        .activation_bits = .int4,
        .activation_symmetric = false,
        .calibrated = true,
        .corpus_hash = &hex,
        .verify = true,
    };
    try validateExportOptions(opts);
    try std.testing.expectError(error.InvalidHi4Group, buildQuantizationConfig(.{ .group = 64 }, 4.0));
    try std.testing.expectError(error.InvalidHi4Group, buildQuantizationConfig(.{ .group = 16 }, 4.0));

    var cfg = try buildQuantizationConfig(opts, 4.258);
    defer cfg.deinit(allocator);
    try std.testing.expect(cfg.calibrated);
    try std.testing.expect(cfg.gptq);
    try std.testing.expect(cfg.qad);
    try std.testing.expect(cfg.act_order_gptq);
    try std.testing.expect(cfg.activation_qad);
    try std.testing.expectEqual(@as(usize, 32), cfg.group_size);
    try std.testing.expectEqual(@as(usize, 32), cfg.activation_group_size);
    try std.testing.expectEqualStrings("per_token_asym_int4", cfg.activation_quant);
    try std.testing.expectEqualStrings(&hex, cfg.corpus_hash);
    try std.testing.expectEqual(@as(f64, 4.258), cfg.bpw);

    const cfg_json = try quantizationConfigToJson(allocator, cfg);
    defer allocator.free(cfg_json);
    for ([_][]const u8{
        "\"calibrated\"",
        "\"gptq\"",
        "\"qad\"",
        "\"activation_qad\"",
        "\"corpus_hash\"",
        "\"activation_quant\"",
    }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, cfg_json, needle) != null);
    }
    var cfg_round = try quantizationConfigFromJson(allocator, cfg_json);
    defer cfg_round.deinit(allocator);
    try std.testing.expectEqual(cfg.calibrated, cfg_round.calibrated);
    try std.testing.expectEqual(cfg.gptq, cfg_round.gptq);
    try std.testing.expectEqual(cfg.qad, cfg_round.qad);
    try std.testing.expectEqual(cfg.act_order_gptq, cfg_round.act_order_gptq);
    try std.testing.expectEqual(cfg.activation_qad, cfg_round.activation_qad);
    try std.testing.expectEqualStrings(cfg.activation_quant, cfg_round.activation_quant);
    try std.testing.expectEqualStrings(cfg.corpus_hash, cfg_round.corpus_hash);
    try std.testing.expectEqual(cfg.group_size, cfg_round.group_size);
    try std.testing.expectEqual(cfg.activation_group_size, cfg_round.activation_group_size);
    try std.testing.expectEqual(cfg.escapes_row_frac, cfg_round.escapes_row_frac);
    try std.testing.expectEqual(cfg.escapes_col_frac, cfg_round.escapes_col_frac);
    try std.testing.expectEqual(cfg.bpw, cfg_round.bpw);
    try std.testing.expectEqualStrings(cfg.rotation, cfg_round.rotation);

    const merged = try applyQuantizationConfigToConfigJson(
        allocator,
        "{\"model_type\":\"lfm3\",\"hidden_size\":256}",
        cfg_round,
    );
    defer allocator.free(merged);
    try std.testing.expect(merged.len > 0 and merged[merged.len - 1] == '\n');
    var merged_parsed = try std.json.parseFromSlice(std.json.Value, allocator, merged, .{});
    defer merged_parsed.deinit();
    switch (merged_parsed.value) {
        .object => |obj| {
            try std.testing.expectEqualStrings("lfm3", obj.get("model_type").?.string);
            try std.testing.expectEqual(@as(i64, 256), obj.get("hidden_size").?.integer);
            const qv = obj.get("quantization_config").?.object;
            try std.testing.expect(qv.get("calibrated").?.bool);
            try std.testing.expect(qv.get("gptq").?.bool);
            try std.testing.expect(qv.get("qad").?.bool);
            try std.testing.expect(qv.get("activation_qad").?.bool);
            try std.testing.expectEqualStrings(&hex, qv.get("corpus_hash").?.string);
        },
        else => return error.InvalidConfigJson,
    }

    // Uncalibrated exports gate GPTQ/act-order off in the manifest.
    const uncal_opts = ExportOptions{
        .group = 32,
        .gptq = true,
        .qad = true,
        .act_order = true,
        .calibrated = false,
        .corpus_hash = "",
    };
    var uncal = try buildQuantizationConfig(uncal_opts, 4.0);
    defer uncal.deinit(allocator);
    try std.testing.expect(!uncal.calibrated);
    try std.testing.expect(!uncal.gptq);
    try std.testing.expect(!uncal.act_order_gptq);
    try std.testing.expect(uncal.qad);

    // Symmetric int8 activation mode round-trips through the manifest.
    const int8_opts = ExportOptions{
        .group = 32,
        .activation_bits = .int8,
        .activation_symmetric = true,
        .calibrated = true,
        .corpus_hash = &hex,
    };
    var cfg8 = try buildQuantizationConfig(int8_opts, 4.0);
    defer cfg8.deinit(allocator);
    try std.testing.expectEqualStrings("per_token_sym_int8", cfg8.activation_quant);
    const cfg8_json = try quantizationConfigToJson(allocator, cfg8);
    defer allocator.free(cfg8_json);
    var cfg8_round = try quantizationConfigFromJson(allocator, cfg8_json);
    defer cfg8_round.deinit(allocator);
    try std.testing.expectEqualStrings("per_token_sym_int8", cfg8_round.activation_quant);
    try std.testing.expectEqualStrings(&hex, cfg8_round.corpus_hash);

    const samples = [_]SqnrSample{
        .{ .name = "model.layers.0.linear.weight", .db = 24.12345 },
        .{ .name = "model.layers.1.mlp.weight", .db = 21.4321 },
    };
    var report = try buildExportReportWithOptions(
        allocator,
        opts,
        2,
        3,
        1024,
        545,
        12.36,
        samples[0..],
    );
    defer report.deinit(allocator);
    try std.testing.expectEqual(roundToPlaces(12.36, 1), report.elapsed_s);
    try std.testing.expectEqual(@as(usize, 2), report.sqnr_db.len);
    try std.testing.expectEqual(@as(f64, 24.123), report.sqnr_db[0].sqnr_db);
    try std.testing.expectEqual(@as(f64, 21.432), report.sqnr_db[1].sqnr_db);
    try std.testing.expectEqual(@as(f64, 21.432), report.sqnr_min_db.?);
    try std.testing.expect(report.calibrated);
    try std.testing.expect(report.gptq);
    try std.testing.expect(report.qad);
    try std.testing.expect(report.activation_qad);

    const report_json = try exportReportToJson(allocator, report);
    defer allocator.free(report_json);
    for ([_][]const u8{
        "\"calibrated\"",
        "\"gptq\"",
        "\"qad\"",
        "\"activation_qad\"",
        "\"corpus_hash\"",
        "\"sqnr_db\"",
        "\"sqnr_min_db\"",
    }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, report_json, needle) != null);
    }
    var report_round = try exportReportFromJson(allocator, report_json);
    defer report_round.deinit(allocator);
    try std.testing.expectEqual(report.quantized_layers, report_round.quantized_layers);
    try std.testing.expectEqual(report.non_quant_tensors, report_round.non_quant_tensors);
    try std.testing.expectEqual(report.weights, report_round.weights);
    try std.testing.expectEqual(report.bpw, report_round.bpw);
    try std.testing.expectEqual(report.elapsed_s, report_round.elapsed_s);
    try std.testing.expectEqual(report.calibrated, report_round.calibrated);
    try std.testing.expectEqual(report.gptq, report_round.gptq);
    try std.testing.expectEqual(report.qad, report_round.qad);
    try std.testing.expectEqual(report.activation_qad, report_round.activation_qad);
    try std.testing.expectEqualStrings(report.activation_quant, report_round.activation_quant);
    try std.testing.expectEqual(report.group_size, report_round.group_size);
    try std.testing.expectEqual(report.activation_group_size, report_round.activation_group_size);
    try std.testing.expectEqualStrings(report.corpus_hash, report_round.corpus_hash);
    try std.testing.expectEqual(report.sqnr_db.len, report_round.sqnr_db.len);
    for (report.sqnr_db, report_round.sqnr_db) |a, b| {
        try std.testing.expectEqualStrings(a.name, b.name);
        try std.testing.expectEqual(a.sqnr_db, b.sqnr_db);
    }
    try std.testing.expectEqual(report.sqnr_min_db.?, report_round.sqnr_min_db.?);

    const db_same = try sqnrDb(&[_]f32{ 1.0, 2.0 }, &[_]f32{ 0.0, 0.0 });
    try expectCloseAbs(@floatCast(db_same), 0.0, 1e-6);
    try std.testing.expectError(
        error.InvalidInputShape,
        sqnrDb(&[_]f32{1.0}, &[_]f32{ 1.0, 2.0 }),
    );

    // Canonical HI4 manifest without activation_group_size/calibrated/corpus_hash
    // still parses with safe defaults; read-only alias "hi4-v2" accepted; v0/v1 rejected.
    const legacy_cfg_json =
        \\{"quant_method":"hi4","version":"hi4-v2","group_size":32,
        \\"activation_quant":"per_token_asym_int4","activation_qad":true,
        \\"rotation":"had","gptq":false,"qad":true,"act_order_gptq":false,
        \\"escapes":{"row_frac":0.0,"col_frac":0.0},"bpw":4.0}
    ;
    var legacy_cfg = try quantizationConfigFromJson(allocator, legacy_cfg_json);
    defer legacy_cfg.deinit(allocator);
    try std.testing.expectEqualStrings(HI4_VERSION, legacy_cfg.version);
    try std.testing.expectEqual(@as(usize, 32), legacy_cfg.activation_group_size);
    try std.testing.expect(!legacy_cfg.calibrated);
    try std.testing.expectEqualStrings("", legacy_cfg.corpus_hash);
    const v0_cfg_json =
        \\{"quant_method":"hi4","version":"hi4-v0","group_size":32,
        \\"activation_quant":"per_token_asym_int4","activation_qad":true,
        \\"rotation":"had","gptq":false,"qad":true,"act_order_gptq":false,
        \\"escapes":{"row_frac":0.0,"col_frac":0.0},"bpw":4.0}
    ;
    try std.testing.expectError(error.UnsupportedHi4Version, quantizationConfigFromJson(allocator, v0_cfg_json));
    const v1_cfg_json =
        \\{"quant_method":"hi4","version":"hi4-v1","group_size":32,
        \\"activation_quant":"per_token_asym_int4","activation_qad":true,
        \\"rotation":"had","gptq":false,"qad":true,"act_order_gptq":false,
        \\"escapes":{"row_frac":0.0,"col_frac":0.0},"bpw":4.0}
    ;
    try std.testing.expectError(error.UnsupportedHi4Version, quantizationConfigFromJson(allocator, v1_cfg_json));

    // Legacy builder defaults (no verify samples, all flags off) round-trips.
    var legacy = try buildExportReport(allocator, 1, 2, 100, 60, 1.04, null);
    defer legacy.deinit(allocator);
    const legacy_json = try exportReportToJson(allocator, legacy);
    defer allocator.free(legacy_json);
    try std.testing.expect(std.mem.indexOf(u8, legacy_json, "\"sqnr_db\"") == null);
    var legacy_round = try exportReportFromJson(allocator, legacy_json);
    defer legacy_round.deinit(allocator);
    try std.testing.expect(!legacy_round.calibrated);
    try std.testing.expect(!legacy_round.gptq);
    try std.testing.expect(!legacy_round.qad);
    try std.testing.expect(!legacy_round.activation_qad);
    try std.testing.expectEqual(@as(usize, 0), legacy_round.sqnr_db.len);
    try std.testing.expectEqual(@as(?f64, null), legacy_round.sqnr_min_db);
    try std.testing.expectEqual(legacy.bpw, legacy_round.bpw);
}

test "sharded output metadata round-trip and byte-stable sharding" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const root = path_buf[0..dir_len];
    const dir_a = try std.fmt.allocPrint(allocator, "{s}/shards_a", .{root});
    defer allocator.free(dir_a);
    const dir_b = try std.fmt.allocPrint(allocator, "{s}/shards_b", .{root});
    defer allocator.free(dir_b);
    try std.Io.Dir.cwd().createDirPath(std.testing.io, dir_a);
    try std.Io.Dir.cwd().createDirPath(std.testing.io, dir_b);

    const corpus_hex = corpusHashHex("sharded hi4 metadata corpus");
    const metadata_a = [_]SafetensorsMetadataEntry{
        .{ .key = "hi4_version", .value = HI4_VERSION },
        .{ .key = "format", .value = "pt" },
        .{ .key = "corpus_hash", .value = &corpus_hex },
    };
    const metadata_b = [_]SafetensorsMetadataEntry{
        .{ .key = "corpus_hash", .value = &corpus_hex },
        .{ .key = "format", .value = "pt" },
        .{ .key = "hi4_version", .value = HI4_VERSION },
    };

    var codes: [16]u32 = undefined;
    for (0..codes.len) |i| codes[i] = @intCast(0xA0_0000_00 + i * 0x101);
    const scale_bytes = [_]u8{ 0x00, 0x38, 0x40, 0x44 };
    const row_scale_bytes = [_]u8{ 0x00, 0x3C, 0x00, 0x40, 0x00, 0x42, 0x00, 0x44 };
    var norm: [8]f32 = undefined;
    for (0..norm.len) |i| norm[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 4)) / 3.0;

    const codes_shape = [_]usize{ 4, 4 };
    const scale_shape = [_]usize{4};
    const row_shape = [_]usize{4};
    const norm_shape = [_]usize{ 2, 4 };
    const fields = [_]TensorField{
        .{
            .name = "layer.0.hi4_codes",
            .dtype = .i32,
            .shape = &codes_shape,
            .data = std.mem.sliceAsBytes(codes[0..]),
        },
        .{
            .name = "layer.0.hi4_group_scale",
            .dtype = .f8_e4m3,
            .shape = &scale_shape,
            .data = scale_bytes[0..],
        },
        .{
            .name = "layer.0.hi4_row_scale",
            .dtype = .f16,
            .shape = &row_shape,
            .data = row_scale_bytes[0..],
        },
        .{
            .name = "model.norm.weight",
            .dtype = .f32,
            .shape = &norm_shape,
            .data = std.mem.sliceAsBytes(norm[0..]),
        },
    };
    const total_payload: u64 = 64 + 4 + 8 + 32;
    const budget: usize = 70;

    var plan = try planShards(allocator, fields[0..], budget);
    defer plan.deinit();
    try std.testing.expectEqual(@as(usize, 2), plan.shardCount());
    try std.testing.expectEqual(total_payload, plan.total_bytes);
    try std.testing.expectEqual(@as(u64, 68), plan.shards[0].payload_bytes);
    try std.testing.expectEqual(@as(u64, 40), plan.shards[1].payload_bytes);
    try std.testing.expectEqual(@as(usize, 0), plan.shards[0].field_start);
    try std.testing.expectEqual(@as(usize, 2), plan.shards[0].field_end);
    try std.testing.expectEqual(@as(usize, 2), plan.shards[1].field_start);
    try std.testing.expectEqual(@as(usize, 4), plan.shards[1].field_end);

    try std.testing.expectError(
        error.TensorExceedsShardBudget,
        planShards(allocator, fields[0..], 63),
    );
    const dup_fields = [_]TensorField{ fields[0], fields[0] };
    try std.testing.expectError(
        error.DuplicateTensorName,
        planShards(allocator, dup_fields[0..], 1024),
    );

    const index_a = try shardIndexToJson(allocator, fields[0..], &plan, metadata_a[0..]);
    defer allocator.free(index_a);
    const index_a2 = try shardIndexToJson(allocator, fields[0..], &plan, metadata_a[0..]);
    defer allocator.free(index_a2);
    const index_b = try shardIndexToJson(allocator, fields[0..], &plan, metadata_b[0..]);
    defer allocator.free(index_b);
    try std.testing.expectEqualSlices(u8, index_a, index_a2);
    try std.testing.expectEqualSlices(u8, index_a, index_b);

    var idx_parsed = try std.json.parseFromSlice(std.json.Value, allocator, index_a, .{});
    defer idx_parsed.deinit();
    switch (idx_parsed.value) {
        .object => |obj| {
            const meta = obj.get("metadata").?.object;
            try std.testing.expectEqual(@as(i64, @intCast(total_payload)), meta.get("total_size").?.integer);
            try std.testing.expectEqualStrings("pt", meta.get("format").?.string);
            try std.testing.expectEqualStrings(HI4_VERSION, meta.get("hi4_version").?.string);
            try std.testing.expectEqualStrings(&corpus_hex, meta.get("corpus_hash").?.string);
            const wmap = obj.get("weight_map").?.object;
            try std.testing.expectEqual(@as(usize, 4), wmap.count());
            try std.testing.expectEqualStrings(
                "model-00001-of-00002.safetensors",
                wmap.get("layer.0.hi4_codes").?.string,
            );
            try std.testing.expectEqualStrings(
                "model-00001-of-00002.safetensors",
                wmap.get("layer.0.hi4_group_scale").?.string,
            );
            try std.testing.expectEqualStrings(
                "model-00002-of-00002.safetensors",
                wmap.get("layer.0.hi4_row_scale").?.string,
            );
            try std.testing.expectEqualStrings(
                "model-00002-of-00002.safetensors",
                wmap.get("model.norm.weight").?.string,
            );
        },
        else => return error.InvalidShardIndex,
    }

    var plan_a = try writeTensorFieldsSafetensorsSharded(
        allocator,
        std.testing.io,
        dir_a,
        fields[0..],
        metadata_a[0..],
        budget,
    );
    defer plan_a.deinit();
    var plan_b = try writeTensorFieldsSafetensorsSharded(
        allocator,
        std.testing.io,
        dir_b,
        fields[0..],
        metadata_b[0..],
        budget,
    );
    defer plan_b.deinit();
    try std.testing.expectEqual(plan_a.shardCount(), plan_b.shardCount());

    for (0..plan_a.shardCount()) |si| {
        var name_buf: [SHARD_NAME_BUF_LEN]u8 = undefined;
        const shard_name = try shardFileName(&name_buf, si, plan_a.shardCount());
        const path_a = try std.fs.path.join(allocator, &.{ dir_a, shard_name });
        defer allocator.free(path_a);
        const path_b = try std.fs.path.join(allocator, &.{ dir_b, shard_name });
        defer allocator.free(path_b);
        const bytes_a = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            path_a,
            allocator,
            .limited(1 << 20),
        );
        defer allocator.free(bytes_a);
        const bytes_b = try std.Io.Dir.cwd().readFileAlloc(
            std.testing.io,
            path_b,
            allocator,
            .limited(1 << 20),
        );
        defer allocator.free(bytes_b);
        try std.testing.expectEqualSlices(u8, bytes_a, bytes_b);
    }

    const idx_path_a = try std.fs.path.join(allocator, &.{ dir_a, SHARD_INDEX_FILENAME });
    defer allocator.free(idx_path_a);
    const idx_path_b = try std.fs.path.join(allocator, &.{ dir_b, SHARD_INDEX_FILENAME });
    defer allocator.free(idx_path_b);
    const idx_bytes_a = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        idx_path_a,
        allocator,
        .limited(1 << 20),
    );
    defer allocator.free(idx_bytes_a);
    const idx_bytes_b = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        idx_path_b,
        allocator,
        .limited(1 << 20),
    );
    defer allocator.free(idx_bytes_b);
    try std.testing.expectEqualSlices(u8, index_a, idx_bytes_a);
    try std.testing.expectEqualSlices(u8, index_a, idx_bytes_b);

    try std.testing.expectEqual(FieldDType.f32, try FieldDType.fromSafetensorsName("F32"));
    try std.testing.expectError(
        error.UnsupportedFieldDType,
        FieldDType.fromSafetensorsName("NOT_A_DTYPE"),
    );
    const single_a = try std.fs.path.join(allocator, &.{ dir_a, "single.safetensors" });
    defer allocator.free(single_a);
    const single_b = try std.fs.path.join(allocator, &.{ dir_b, "single.safetensors" });
    defer allocator.free(single_b);
    try writeTensorFieldsSafetensors(
        allocator,
        std.testing.io,
        single_a,
        fields[0..2],
        HI4_SAFETENSORS_METADATA[0..],
    );
    try writeTensorFieldsSafetensors(
        allocator,
        std.testing.io,
        single_b,
        fields[0..2],
        HI4_SAFETENSORS_METADATA[0..],
    );
    const single_bytes_a = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        single_a,
        allocator,
        .limited(1 << 20),
    );
    defer allocator.free(single_bytes_a);
    const single_bytes_b = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        single_b,
        allocator,
        .limited(1 << 20),
    );
    defer allocator.free(single_bytes_b);
    try std.testing.expectEqualSlices(u8, single_bytes_a, single_bytes_b);
    const single_hlen = std.mem.readInt(u64, single_bytes_a[0..8], .little);
    var single_header = try std.json.parseFromSlice(
        std.json.Value,
        allocator,
        single_bytes_a[8 .. 8 + @as(usize, @intCast(single_hlen))],
        .{},
    );
    defer single_header.deinit();
    switch (single_header.value) {
        .object => |obj| {
            try std.testing.expectEqualStrings("pt", obj.get("__metadata__").?.object.get("format").?.string);
            try std.testing.expectEqualStrings(HI4_VERSION, obj.get("__metadata__").?.object.get("hi4_version").?.string);
            try std.testing.expect(obj.get("layer.0.hi4_codes") != null);
            try std.testing.expect(obj.get("layer.0.hi4_group_scale") != null);
            try std.testing.expect(obj.get("model.norm.weight") == null);
        },
        else => return error.InvalidSafetensorsHeader,
    }

    // Verify the first shard header metadata and payload layout.
    var name_buf0: [SHARD_NAME_BUF_LEN]u8 = undefined;
    const shard0_name = try shardFileName(&name_buf0, 0, plan_a.shardCount());
    const shard0_path = try std.fs.path.join(allocator, &.{ dir_a, shard0_name });
    defer allocator.free(shard0_path);
    const shard0 = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        shard0_path,
        allocator,
        .limited(1 << 20),
    );
    defer allocator.free(shard0);
    const header_len = std.mem.readInt(u64, shard0[0..8], .little);
    try std.testing.expectEqual(
        shard0.len,
        8 + @as(usize, @intCast(header_len)) + @as(usize, @intCast(plan_a.shards[0].payload_bytes)),
    );
    var header_parsed = try std.json.parseFromSlice(
        std.json.Value,
        allocator,
        shard0[8 .. 8 + @as(usize, @intCast(header_len))],
        .{},
    );
    defer header_parsed.deinit();
    switch (header_parsed.value) {
        .object => |hobj| {
            const hmeta = hobj.get("__metadata__").?.object;
            try std.testing.expectEqualStrings("pt", hmeta.get("format").?.string);
            try std.testing.expectEqualStrings(HI4_VERSION, hmeta.get("hi4_version").?.string);
            try std.testing.expectEqualStrings(&corpus_hex, hmeta.get("corpus_hash").?.string);
            const codes_obj = hobj.get("layer.0.hi4_codes").?.object;
            try std.testing.expectEqualStrings("I32", codes_obj.get("dtype").?.string);
            const offsets = codes_obj.get("data_offsets").?.array.items;
            try std.testing.expectEqual(@as(i64, 0), offsets[0].integer);
            try std.testing.expectEqual(@as(i64, 64), offsets[1].integer);
            try std.testing.expect(hobj.get("layer.0.hi4_group_scale") != null);
            try std.testing.expect(hobj.get("model.norm.weight") == null);
        },
        else => return error.InvalidSafetensorsHeader,
    }

    // Duplicate metadata keys are rejected before writing.
    const dup_meta = [_]SafetensorsMetadataEntry{
        .{ .key = "format", .value = "pt" },
        .{ .key = "format", .value = "pt" },
    };
    try std.testing.expectError(
        error.DuplicateMetadataKey,
        shardIndexToJson(allocator, fields[0..], &plan, dup_meta[0..]),
    );
}

// ---------------------------------------------------------------------------
// HI4 v1 joint activation split (pre-FWHT K_out residual + int4 main stream)
// ---------------------------------------------------------------------------

pub const Hi4V1ActivationSplit = struct {
    allocator: std.mem.Allocator,
    main_q: ActivationQuantized,
    /// Raw (or residual-path) activations at `esc_cols`, shape `[rows, k_out]`.
    res_x: []f32,
    k_out: usize,

    pub fn deinit(self: *Hi4V1ActivationSplit) void {
        self.main_q.deinit();
        if (self.res_x.len != 0) self.allocator.free(self.res_x);
        self.* = undefined;
    }
};

/// Joint HI4 v1 activation preparation: extracts stripped `esc_cols` into the
/// residual stream (`res_x [rows, esc_cols.len]`), zeroes those columns in the
/// main activation buffer BEFORE signed FWHT-128 so massive outliers never
/// inflate runtime `sa[m, g]`, then rotates and quantizes the main stream to
/// `per_token_asym_int4`.
pub fn quantizeActivationsHi4V1Split(
    allocator: std.mem.Allocator,
    x: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    signs: ?[]const i8,
    esc_cols: []const i32,
    qad: bool,
) !Hi4V1ActivationSplit {
    if (x.len != try mulSize(rows, cols)) return error.InvalidActivationShape;
    if (cols == 0 or cols % ROT_TILE != 0) return error.InvalidRotationLength;

    const k_out = esc_cols.len;
    const x_main = try allocator.alloc(f32, x.len);
    defer allocator.free(x_main);
    @memcpy(x_main, x);

    const res_x = try allocator.alloc(f32, try mulSize(rows, k_out));
    errdefer allocator.free(res_x);

    if (k_out > 0) {
        for (esc_cols, 0..) |c_raw, e| {
            if (c_raw < 0 or @as(usize, @intCast(c_raw)) >= cols) {
                return error.InvalidHi4EscapeIndex;
            }
            const c: usize = @intCast(c_raw);
            for (0..rows) |r| {
                res_x[r * k_out + e] = x_main[r * cols + c];
                x_main[r * cols + c] = 0.0;
            }
        }
    }

    try rotateActivationHad128InPlace(x_main, rows, cols, signs);
    var main_q = try quantizeActivationsHi4(allocator, x_main, rows, cols, group, qad);
    errdefer main_q.deinit();

    return .{
        .allocator = allocator,
        .main_q = main_q,
        .res_x = res_x,
        .k_out = k_out,
    };
}

test "quantizeActivationsHi4V1Split isolates outlier columns before FWHT and int4" {
    const alloc = std.testing.allocator;
    const rows: usize = 2;
    const cols: usize = 128;
    const x = try alloc.alloc(f32, rows * cols);
    defer alloc.free(x);
    for (0..rows) |r| {
        for (0..cols) |c| {
            x[r * cols + c] = 0.25 * @as(f32, @floatFromInt(@as(i32, @intCast((r * 7 + c * 5) % 13)) - 6));
        }
    }
    // Massive spike in column 3 and column 77.
    x[0 * cols + 3] = 500.0;
    x[1 * cols + 77] = -420.0;

    const esc = [_]i32{ 3, 77 };
    var split = try quantizeActivationsHi4V1Split(alloc, x, rows, cols, 32, null, &esc, true);
    defer split.deinit();
    var unsplit = try quantizeActivationsHi4V1Split(alloc, x, rows, cols, 32, null, &.{}, true);
    defer unsplit.deinit();

    try std.testing.expectEqual(@as(f32, 500.0), split.res_x[0]);
    try std.testing.expectEqual(@as(f32, -420.0), split.res_x[3]);

    var max_sa_split: f32 = 0.0;
    var max_sa_unsplit: f32 = 0.0;
    for (split.main_q.sa) |s| max_sa_split = @max(max_sa_split, s);
    for (unsplit.main_q.sa) |s| max_sa_unsplit = @max(max_sa_unsplit, s);
    try std.testing.expect(max_sa_split < max_sa_unsplit * 0.1);
}

// ---------------------------------------------------------------------------
// HI4 v2 (Phase 2): block-aligned FWHT ({32, 64, 128}) + SignRot,
// W4(midrise16) x A4(sym15) + 0.5*sum_a epilogue, zp*sum_w opt-in,
// and mandatory real-text joint (s2, sa, zp) QAD gate (QuEST TGE).
// ---------------------------------------------------------------------------

/// Normalized in-place FWHT for block sizes `n in {32, 64, 128}` (`1/sqrt(n)`).
/// Implements block-aligned rotation per ICML 2026 (`arXiv:2511.04214`).
pub fn fwhtBlockF64Inplace(s: []f64) !void {
    if (!hadBlockSupported(s.len)) return error.InvalidHi4HadBlock;
    const width = s.len;
    var n: usize = 1;
    while (n < width) : (n *= 2) {
        var i: usize = 0;
        while (i < width) : (i += 2 * n) {
            for (0..n) |j| {
                const a = s[i + j];
                const b = s[i + n + j];
                s[i + j] = a + b;
                s[i + n + j] = a - b;
            }
        }
    }
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(width)));
    for (s) |*v| v.* *= scale;
}

/// Forward activation rotation with parameterized `had_block in {32, 64, 128}`.
pub fn rotateActivationHadInPlace(
    x: []f32,
    rows: usize,
    cols: usize,
    had_block: usize,
    signs: ?[]const i8,
) !void {
    if (!hadBlockSupported(had_block)) return error.InvalidHi4HadBlock;
    if (cols == 0 or cols % had_block != 0) return error.InvalidRotationLength;
    if (x.len != try mulSize(rows, cols)) return error.InvalidActivationShape;
    if (signs) |s| {
        if (s.len != cols) return error.InvalidRotationLength;
    }
    var tmp: [ROT_TILE]f64 = undefined;
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        var base: usize = 0;
        while (base < cols) : (base += had_block) {
            for (0..had_block) |j| {
                const sign: f64 = if (signs) |s| (if (s[base + j] < 0) -1.0 else 1.0) else 1.0;
                tmp[j] = @as(f64, row[base + j]) * sign;
            }
            try fwhtBlockF64Inplace(tmp[0..had_block]);
            for (0..had_block) |j| row[base + j] = @floatCast(tmp[j]);
        }
    }
}

/// Inverse of `rotateActivationHadInPlace`: FWHT-`had_block` then signs.
pub fn unrotateActivationHadInPlace(
    x: []f32,
    rows: usize,
    cols: usize,
    had_block: usize,
    signs: ?[]const i8,
) !void {
    if (!hadBlockSupported(had_block)) return error.InvalidHi4HadBlock;
    if (cols == 0 or cols % had_block != 0) return error.InvalidRotationLength;
    if (x.len != try mulSize(rows, cols)) return error.InvalidActivationShape;
    if (signs) |s| {
        if (s.len != cols) return error.InvalidRotationLength;
    }
    var tmp: [ROT_TILE]f64 = undefined;
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        var base: usize = 0;
        while (base < cols) : (base += had_block) {
            for (0..had_block) |j| tmp[j] = @floatCast(row[base + j]);
            try fwhtBlockF64Inplace(tmp[0..had_block]);
            for (0..had_block) |j| {
                const sign: f64 = if (signs) |s| (if (s[base + j] < 0) -1.0 else 1.0) else 1.0;
                row[base + j] = @floatCast(tmp[j] * sign);
            }
        }
    }
}

/// Outlier-aware sign-adjusted rotation (`SignRot`, `arXiv:2611.16502`).
/// Starts from deterministic Rademacher signs (`base_seed`) and runs one
/// bounded coordinate-flip pass per `had_block` to reduce post-FWHT activation
/// peak magnitude (`max_j |FWHT(s * x)_j|`), storing `+/-1` in the existing
/// `hi4_rot_signs` vector with zero extra wire overhead.
pub fn computeSignRotSigns(
    allocator: std.mem.Allocator,
    x_calib: []const f32,
    rows: usize,
    cols: usize,
    had_block: usize,
    base_seed: u32,
) ![]i8 {
    if (!hadBlockSupported(had_block)) return error.InvalidHi4HadBlock;
    if (cols == 0 or cols % had_block != 0) return error.InvalidRotationLength;
    if (rows == 0 or x_calib.len != try mulSize(rows, cols)) return error.InvalidActivationShape;

    const signs = try allocator.alloc(i8, cols);
    errdefer allocator.free(signs);
    try fillRotationSigns(cols, base_seed, signs);

    var tmp: [ROT_TILE]f64 = undefined;
    const evalPeakSq = struct {
        fn run(x: []const f32, nrows: usize, ncols: usize, b0: usize, hb: usize, s: []const i8, buf: *[ROT_TILE]f64) f64 {
            var worst: f64 = 0.0;
            for (0..nrows) |r| {
                const row = x[r * ncols + b0 ..][0..hb];
                for (0..hb) |j| {
                    buf[j] = @as(f64, row[j]) * @as(f64, @floatFromInt(s[b0 + j]));
                }
                fwhtBlockF64Inplace(buf[0..hb]) catch unreachable;
                for (0..hb) |j| {
                    const m = @abs(buf[j]);
                    if (m > worst) worst = m;
                }
            }
            return worst;
        }
    }.run;

    // Identify the top outlier channels per block by max |x| across calibration
    // rows and greedily flip sign when it strictly lowers the post-FWHT peak.
    const n_blocks = cols / had_block;
    const max_flips_per_block = @min(had_block, 16);
    var col_energy: [ROT_TILE]f64 = undefined;
    var used: [ROT_TILE]bool = undefined;

    for (0..n_blocks) |bi| {
        const b0 = bi * had_block;
        @memset(col_energy[0..had_block], 0.0);
        @memset(used[0..had_block], false);
        for (0..rows) |r| {
            const row = x_calib[r * cols + b0 ..][0..had_block];
            for (0..had_block) |j| {
                const a: f64 = @abs(row[j]);
                if (a > col_energy[j]) col_energy[j] = a;
            }
        }
        var best_peak = evalPeakSq(x_calib, rows, cols, b0, had_block, signs, &tmp);
        for (0..max_flips_per_block) |_| {
            var pick: usize = had_block;
            var pick_e: f64 = 0.0;
            for (0..had_block) |j| {
                if (!used[j] and col_energy[j] > pick_e) {
                    pick_e = col_energy[j];
                    pick = j;
                }
            }
            if (pick == had_block or !(pick_e > 0.0)) break;
            used[pick] = true;
            signs[b0 + pick] = -signs[b0 + pick];
            const cand_peak = evalPeakSq(x_calib, rows, cols, b0, had_block, signs, &tmp);
            if (cand_peak < best_peak) {
                best_peak = cand_peak;
            } else {
                signs[b0 + pick] = -signs[b0 + pick];
            }
        }
    }
    return signs;
}

/// Result for one `sym15` (`[-7, 7]`, `zp = 0`) activation group (`hi4.md` §2.1).
pub const Sym15GroupResult = struct {
    sa: f32 = 0.0,
    /// `0.5 * sum_a * sa` for the zero-extra-weight-bit `midrise16 x sym15` epilogue.
    sa_sum: f32 = 0.0,
    sum_a: i32 = 0,
    sse: f32 = 0.0,
    mse: f32 = 0.0,
};

/// Quantizes one activation group to symmetric 15-level INT4 (`q_a in [-7, 7]`,
/// `zp = 0`) and returns `sa_sum = 0.5 * sum_a * sa` for the `hi4-v2`
/// `W4(midrise16) x A4(sym15)` epilogue (`docs/specs/hi4.md` §2.1).
pub fn quantizeActivationSym15Group(
    x: []const f32,
    sa_mults: []const f32,
    out_q: []i8,
) !Sym15GroupResult {
    if (x.len == 0) return error.InvalidActivationGroup;
    if (out_q.len != x.len) return error.InvalidOutputShape;
    var amax: f32 = 0.0;
    for (x) |v| amax = @max(amax, @abs(v));
    var sa0: f32 = amax / @as(f32, @floatFromInt(HI4_INT4_SYM15_QMAX));
    if (sa0 < HI4_ACT_MIN_SCALE) sa0 = HI4_ACT_MIN_SCALE;

    const qmin_f: f32 = @floatFromInt(HI4_INT4_SYM15_QMIN);
    const qmax_f: f32 = @floatFromInt(HI4_INT4_SYM15_QMAX);
    const default_mult = [_]f32{1.0};
    const mults: []const f32 = if (sa_mults.len > 0) sa_mults else &default_mult;

    var best_sa: f32 = sa0;
    var best_sse: f32 = std.math.inf(f32);
    for (mults) |m| {
        const sa_c = sa0 * m;
        if (!(sa_c > 0.0) or !std.math.isFinite(sa_c)) continue;
        var cost: f32 = 0.0;
        for (x) |v| {
            const q = quantizeValueAssume(v, sa_c, 0.0, qmin_f, qmax_f);
            const d = v - @as(f32, @floatFromInt(q)) * sa_c;
            cost += d * d;
        }
        if (cost < best_sse) {
            best_sse = cost;
            best_sa = sa_c;
        }
    }
    var sum_a: i32 = 0;
    for (x, 0..) |v, j| {
        const q = quantizeValueAssume(v, best_sa, 0.0, qmin_f, qmax_f);
        out_q[j] = q;
        sum_a += q;
    }
    const sa_sum: f32 = 0.5 * @as(f32, @floatFromInt(sum_a)) * best_sa;
    return .{
        .sa = best_sa,
        .sa_sum = sa_sum,
        .sum_a = sum_a,
        .sse = best_sse,
        .mse = best_sse / @as(f32, @floatFromInt(x.len)),
    };
}

/// Exact `W4(midrise16) x A4(sym15)` group dot epilogue (`docs/specs/hi4.md` §2.1):
/// `sum_k((q_w[k] + 0.5) * q_a[k]) = acc + 0.5 * sum_a`, scaled by `s1 * s2`.
pub fn dotMidrise16Sym15Group(
    w_q: []const i8,
    s1: f32,
    s2: f32,
    a_q: []const i8,
    sa: f32,
    sa_sum: f32,
) f32 {
    std.debug.assert(w_q.len == a_q.len);
    var acc: i32 = 0;
    for (w_q, a_q) |wq, aq| acc += @as(i32, wq) * @as(i32, aq);
    return s1 * s2 * (sa * @as(f32, @floatFromInt(acc)) + sa_sum);
}

/// Exact unified HI4 v2 group epilogue (`docs/specs/hi4.md` §2.1 & §2.2,
/// `SAW-INT4` `arXiv:2604.19157`): handles `midrise16` (`q_w + 0.5`) and/or
/// explicit asymmetric `zp` (`zp * sum_k(q_w + m)`) with zero approximation.
pub fn dotGroupEpilogue(
    w_q: []const i8,
    s1: f32,
    s2: f32,
    a_q: []const i8,
    sa: f32,
    zp: f32,
    midrise16: bool,
) f32 {
    std.debug.assert(w_q.len == a_q.len);
    var acc: i32 = 0;
    var sum_a: i32 = 0;
    var sum_w: i32 = 0;
    for (w_q, a_q) |wq, aq| {
        acc += @as(i32, wq) * @as(i32, aq);
        sum_a += aq;
        sum_w += wq;
    }
    const g_f: f32 = @floatFromInt(w_q.len);
    const sa_sum: f32 = if (midrise16) 0.5 * @as(f32, @floatFromInt(sum_a)) * sa else 0.0;
    const sum_w_eff: f32 = @as(f32, @floatFromInt(sum_w)) + if (midrise16) 0.5 * g_f else 0.0;
    return s1 * s2 * (sa * @as(f32, @floatFromInt(acc)) + sa_sum + zp * sum_w_eff);
}

pub const Sym15Quantized = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    group: usize,
    q: []i8,
    sa: []f32,
    sa_sum: []f32,
    zp: []f32,

    pub fn deinit(self: *Sym15Quantized) void {
        if (self.q.len != 0) self.allocator.free(self.q);
        if (self.sa.len != 0) self.allocator.free(self.sa);
        if (self.sa_sum.len != 0) self.allocator.free(self.sa_sum);
        if (self.zp.len != 0) self.allocator.free(self.zp);
        self.* = undefined;
    }
};

pub fn quantizeActivationsSym15(
    allocator: std.mem.Allocator,
    a: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    qad: bool,
) !Sym15Quantized {
    const ng = try activationMatrixGroups(rows, cols, group, a.len);
    const n = try mulSize(rows, cols);
    const ng_total = try mulSize(rows, ng);
    const q = try allocator.alloc(i8, n);
    errdefer allocator.free(q);
    const sa = try allocator.alloc(f32, ng_total);
    errdefer allocator.free(sa);
    const sa_sum = try allocator.alloc(f32, ng_total);
    errdefer allocator.free(sa_sum);
    const zp = try allocator.alloc(f32, ng_total);
    errdefer allocator.free(zp);
    @memset(zp, 0.0);

    const no_mult = [_]f32{1.0};
    const mults: []const f32 = if (qad) &HI4_ACT_QAD_SA_MULTS else &no_mult;
    for (0..rows) |r| {
        const arow = a[r * cols ..][0..cols];
        const qrow = q[r * cols ..][0..cols];
        const sarow = sa[r * ng ..][0..ng];
        const ssumrow = sa_sum[r * ng ..][0..ng];
        for (0..ng) |g| {
            const base = g * group;
            const res = try quantizeActivationSym15Group(arow[base..][0..group], mults, qrow[base..][0..group]);
            sarow[g] = res.sa;
            ssumrow[g] = res.sa_sum;
        }
    }
    return .{
        .allocator = allocator,
        .rows = rows,
        .cols = cols,
        .group = group,
        .q = q,
        .sa = sa,
        .sa_sum = sa_sum,
        .zp = zp,
    };
}

/// HI4 v2 split activation stream: pre-FWHT `K_out` residual + `SignRot` +
/// block-aligned FWHT (`had_block in {32, 64, 128}`) + `sym15` (`zp = 0` default)
/// or opt-in asymmetric `zp` (`FC2` / `down_proj`, `SAW-INT4`).
pub const Hi4V2ActivationSplit = struct {
    allocator: std.mem.Allocator,
    main_q: ActivationQuantized,
    /// `0.5 * sum_a * sa` per group (`[rows, cols/group]`), non-zero in `sym15` mode.
    sa_sum: []f32,
    res_x: []f32,
    k_out: usize,
    had_block: usize,
    use_asym_zp: bool,

    pub fn deinit(self: *Hi4V2ActivationSplit) void {
        self.main_q.deinit();
        if (self.sa_sum.len != 0) self.allocator.free(self.sa_sum);
        if (self.res_x.len != 0) self.allocator.free(self.res_x);
        self.* = undefined;
    }
};

pub fn quantizeActivationsHi4V2Split(
    allocator: std.mem.Allocator,
    x: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    had_block: usize,
    signs: ?[]const i8,
    esc_cols: []const i32,
    use_asym_zp: bool,
    qad: bool,
) !Hi4V2ActivationSplit {
    if (!groupSupportedV2(group)) return error.InvalidHi4Group;
    if (!hadBlockSupported(had_block)) return error.InvalidHi4HadBlock;
    if (x.len != try mulSize(rows, cols)) return error.InvalidActivationShape;
    if (cols == 0 or cols % had_block != 0 or cols % group != 0) return error.InvalidRotationLength;

    const k_out = esc_cols.len;
    const x_main = try allocator.alloc(f32, x.len);
    defer allocator.free(x_main);
    @memcpy(x_main, x);

    const res_x = try allocator.alloc(f32, try mulSize(rows, k_out));
    errdefer allocator.free(res_x);

    if (k_out > 0) {
        for (esc_cols, 0..) |c_raw, e| {
            if (c_raw < 0 or @as(usize, @intCast(c_raw)) >= cols) {
                return error.InvalidHi4EscapeIndex;
            }
            const c: usize = @intCast(c_raw);
            for (0..rows) |r| {
                res_x[r * k_out + e] = x_main[r * cols + c];
                x_main[r * cols + c] = 0.0;
            }
        }
    }

    try rotateActivationHadInPlace(x_main, rows, cols, had_block, signs);
    const ng = cols / group;
    const ng_total = try mulSize(rows, ng);

    if (use_asym_zp) {
        // Explicit opt-in asymmetric zp (FC2 / down_proj only; SAW-INT4 arXiv:2604.19157).
        var main_q = try quantizeActivationsHi4(allocator, x_main, rows, cols, group, qad);
        errdefer main_q.deinit();
        const sa_sum = try allocator.alloc(f32, ng_total);
        errdefer allocator.free(sa_sum);
        for (0..rows) |r| {
            for (0..ng) |g| {
                var sum_a: i32 = 0;
                const base = r * cols + g * group;
                for (0..group) |j| sum_a += main_q.q[base + j];
                sa_sum[r * ng + g] = 0.5 * @as(f32, @floatFromInt(sum_a)) * main_q.sa[r * ng + g];
            }
        }
        return .{
            .allocator = allocator,
            .main_q = main_q,
            .sa_sum = sa_sum,
            .res_x = res_x,
            .k_out = k_out,
            .had_block = had_block,
            .use_asym_zp = true,
        };
    }

    // Default symmetric `sym15` (`zp = 0`, `sa_sum = 0.5 * sum_a * sa`).
    var sym = try quantizeActivationsSym15(allocator, x_main, rows, cols, group, qad);
    const main_q: ActivationQuantized = .{
        .allocator = allocator,
        .rows = rows,
        .cols = cols,
        .group = group,
        .bits = .int4,
        .symmetric = false, // sym15 tracked via sa_sum / use_asym_zp = false
        .q = sym.q,
        .sa = sym.sa,
        .zp = sym.zp,
    };
    sym.q = &.{};
    sym.sa = &.{};
    sym.zp = &.{};
    return .{
        .allocator = allocator,
        .main_q = main_q,
        .sa_sum = sym.sa_sum,
        .res_x = res_x,
        .k_out = k_out,
        .had_block = had_block,
        .use_asym_zp = false,
    };
}

// ---------------------------------------------------------------------------
// Mandatory real-text joint (s2, sa, zp) QAD gate (QuEST TGE, arXiv:2502.05003)
// ---------------------------------------------------------------------------

/// Fail-closed calibration provenance check for mandatory real-text QAD
/// (`docs/specs/hi4.md` §3.12). Rejects unverified manifests, non-real-text
/// corpora, and any nonzero `synthetic_tokens`.
pub fn verifyJointQadManifest(prov: *const calib_manifest.Provenance) !void {
    if (!prov.verified) return error.UnverifiedCalibrationManifest;
    if (prov.real_text_only == null or !prov.real_text_only.?) return error.ManifestPolicyViolation;
    if (prov.synthetic_tokens == null or prov.synthetic_tokens.? != 0) return error.ManifestPolicyViolation;
}

/// `QuEST` Trust Gradient Estimator (`ICML 2025`, `arXiv:2502.05003`):
/// returns `1.0` inside the unclipped trust interval (`|z - q| <= 0.5`) and
/// `0.0` outside so clipped outliers do not inject noisy STE gradients into
/// joint `(s2, sa, zp)` scale optimization.
pub fn trustGradientEstimate(x: f32, scale: f32, offset: f32, qmin_f: f32, qmax_f: f32) f32 {
    if (!(scale > 0.0) or !std.math.isFinite(scale)) return 0.0;
    const z = (x - offset) / scale;
    const q = std.math.clamp(roundHalfEvenF32(z), qmin_f, qmax_f);
    return if (@abs(z - q) <= 0.5) 1.0 else 0.0;
}

fn e4m3RoundF32Local(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    const sign: u8 = @intCast((bits >> 31) & 1);
    const sign_bit: u8 = sign << 7;
    const exp_bits: u32 = (bits >> 23) & 0xFF;
    const mant_bits: u32 = bits & 0x7FFFFF;
    var b: u8 = 0;
    if (exp_bits == 0xFF) {
        b = if (mant_bits != 0) sign_bit | 0x7F else sign_bit | 0x7E;
    } else if (exp_bits == 0) {
        b = sign_bit;
    } else {
        const ax: f32 = @bitCast(bits & 0x7FFFFFFF);
        if (ax >= 448.0) {
            b = sign_bit | 0x7E;
        } else if (ax < 0.015625) {
            const scaled: f32 = ax * 512.0;
            const fl = @floor(scaled);
            var m: i32 = @intFromFloat(fl);
            const frac = scaled - fl;
            if (frac > 0.5 or (frac == 0.5 and (m & 1) != 0)) m += 1;
            b = if (m >= 8) sign_bit | 0x08 else sign_bit | @as(u8, @intCast(m));
        } else {
            const exp_unbiased: i32 = @as(i32, @intCast(exp_bits)) - 127;
            const q: u32 = mant_bits >> 20;
            const rem: u32 = mant_bits & 0xFFFFF;
            var sig: i32 = 8 + @as(i32, @intCast(q));
            if (rem > 0x80000 or (rem == 0x80000 and (sig & 1) != 0)) sig += 1;
            var e_biased: i32 = exp_unbiased + 7;
            if (sig == 16) {
                sig = 8;
                e_biased += 1;
            }
            b = if (e_biased > 15 or (e_biased == 15 and sig > 14))
                sign_bit | 0x7E
            else if (e_biased < 1)
                sign_bit
            else
                sign_bit | @as(u8, @intCast((e_biased << 3) | (sig - 8)));
        }
    }
    const sb: u32 = @as(u32, b >> 7) << 31;
    const exp: u32 = (b >> 3) & 0xF;
    const man: u32 = b & 0x7;
    if (exp == 0xF and man == 0x7) return @bitCast(sb | 0x7FC00000);
    if (exp == 0) {
        const mag: f32 = @as(f32, @floatFromInt(man)) * (1.0 / 512.0);
        return if (sb != 0) -mag else mag;
    }
    return @bitCast(sb | ((exp + 120) << 23) | (man << 20));
}

pub const JointQadConfig = struct {
    steps: usize = 16,
    lr_s2: f32 = 0.04,
    lr_sa: f32 = 0.04,
    lr_zp: f32 = 0.02,
    grad_clip: f32 = 1.0,
    min_sa_mult: f32 = 0.5,
    max_sa_mult: f32 = 1.5,
    use_asym_zp: bool = false,
    midrise16: bool = true,
    /// When false, keeps `sa_mult = 1.0` and `zp_bias = 0.0` so validation scores
    /// match runtime dynamic activation quantization without sidecar parameters.
    optimize_act_params: bool = true,
};

pub const JointQadResult = struct {
    allocator: std.mem.Allocator,
    /// Optimized E4M3-rounded stage-2 weight scales `[rows, cols/group]`.
    s2: []f32,
    /// Learned global per-group activation scale multipliers `[cols/group]`.
    sa_mult: []f32,
    /// Learned per-group activation zero-point biases `[cols/group]` (zeros when `!use_asym_zp`).
    zp_bias: []f32,
    val_mse_before: f64,
    val_mse_after: f64,
    sqnr_before_db: f64,
    sqnr_after_db: f64,
    steps_run: usize,
    steps_accepted: usize,
    /// True iff manifest, payload SHA-256, finiteness, disjointness, token-floor,
    /// and `steps_run > 0` preconditions all passed on the caller-supplied slices.
    payload_binding_checked: bool = false,
    /// Always `false` when called on caller-supplied pre-extracted slices: only
    /// trusted exporter-side extraction from the verified on-disk corpus may clear
    /// `requires_joint_qad` / attest `qad_verified = true`.
    qad_verified: bool = false,
    requires_joint_qad: bool = true,

    pub fn deinit(self: *JointQadResult) void {
        if (self.s2.len != 0) self.allocator.free(self.s2);
        if (self.sa_mult.len != 0) self.allocator.free(self.sa_mult);
        if (self.zp_bias.len != 0) self.allocator.free(self.zp_bias);
        self.* = undefined;
    }
};

/// Cryptographic binding proving that the activation slices supplied to
/// `runJointQadHi4V2` came from the verified, disjoint real-text calibration
/// corpus rather than short, synthetic, or unbound tensors.
pub const JointQadActivationBinding = struct {
    /// Corpus SHA-256 hex digest matching `prov.corpus_sha256`.
    corpus_sha256: [64]u8,
    /// Lowercase SHA-256 hex digest of `std.mem.sliceAsBytes(x_train_rot)`.
    train_payload_sha256: [64]u8,
    /// Lowercase SHA-256 hex digest of `std.mem.sliceAsBytes(x_val_rot)`.
    val_payload_sha256: [64]u8,
    /// True iff `x_train_rot` and `x_val_rot` came from a strictly disjoint split.
    disjoint_verified: bool = false,
    /// Selects `calib_manifest.MIN_MOE_TOKENS` vs `MIN_DENSE_TOKENS`.
    is_moe: bool = false,
};

fn sha256F32SliceHex(data: []const f32) [64]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(data), &digest, .{});
    return std.fmt.bytesToHex(digest, .lower);
}

fn verifyJointQadActivationBindingWithFloor(
    prov: *const calib_manifest.Provenance,
    binding: *const JointQadActivationBinding,
    x_train_rot: []const f32,
    x_val_rot: []const f32,
    cols: usize,
    min_tokens: usize,
) !void {
    try verifyJointQadManifest(prov);
    if (!prov.has_corpus_sha) return error.MissingCorpusDigest;
    if (!std.ascii.eqlIgnoreCase(&prov.corpus_sha256, &binding.corpus_sha256)) {
        return error.CorpusHashMismatch;
    }
    if (!binding.disjoint_verified) return error.ActivationSplitNotDisjoint;
    if (cols == 0 or x_train_rot.len == 0 or x_train_rot.len % cols != 0) {
        return error.InvalidActivationShape;
    }
    if (x_val_rot.len == 0 or x_val_rot.len % cols != 0) {
        return error.InvalidActivationShape;
    }
    const n_train = x_train_rot.len / cols;
    const n_val = x_val_rot.len / cols;
    if (n_train + n_val < min_tokens) return error.CalibTokensBelowFloor;
    for (x_train_rot) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteActivation;
    }
    for (x_val_rot) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteActivation;
    }
    const got_train = sha256F32SliceHex(x_train_rot);
    if (!std.ascii.eqlIgnoreCase(&got_train, &binding.train_payload_sha256)) {
        return error.ActivationPayloadMismatch;
    }
    const got_val = sha256F32SliceHex(x_val_rot);
    if (!std.ascii.eqlIgnoreCase(&got_val, &binding.val_payload_sha256)) {
        return error.ActivationPayloadMismatch;
    }
    if (std.ascii.eqlIgnoreCase(&got_train, &got_val)) {
        return error.ActivationSplitNotDisjoint;
    }
}

/// Validates that activation payloads are bound to a verified real-text
/// manifest, strictly disjoint, finite, and meet the mandatory token floor
/// (`calib_manifest.MIN_DENSE_TOKENS` / `MIN_MOE_TOKENS`).
pub fn verifyJointQadActivationBinding(
    prov: *const calib_manifest.Provenance,
    binding: *const JointQadActivationBinding,
    x_train_rot: []const f32,
    x_val_rot: []const f32,
    cols: usize,
) !void {
    const floor = if (binding.is_moe) calib_manifest.MIN_MOE_TOKENS else calib_manifest.MIN_DENSE_TOKENS;
    return verifyJointQadActivationBindingWithFloor(prov, binding, x_train_rot, x_val_rot, cols, floor);
}

/// Exact derivative `d(x_q) / d(sa_mult)` inside the unclipped region:
/// when `use_asym_zp` is true, `zp = 0.5*(hi+lo) + center_mul*sa + zp_bias`,
/// so `d(aq*sa + zp)/d(sa_mult) = (aq + center_mul) * sa0`.
pub fn activationScaleDeriv(aqf: f32, sa0: f32, use_asym_zp: bool, center_mul: f32) f32 {
    const zp_scale_off: f32 = if (use_asym_zp) center_mul else 0.0;
    return (aqf + zp_scale_off) * sa0;
}

fn evalJointOutputMseSqnr(
    w_rot_fp: []const f32,
    x_rot: []const f32,
    rows: usize,
    cols: usize,
    n_tok: usize,
    group: usize,
    s1: []const f32,
    s2: []const f32,
    q_w: []const i8,
    sa_mult: []const f32,
    zp_bias: []const f32,
    midrise16: bool,
    use_asym_zp: bool,
) struct { mse: f64, sqnr_db: f64 } {
    const ng = cols / group;
    const qmin_f: f32 = if (use_asym_zp) @floatFromInt(HI4_INT4_QMIN) else @floatFromInt(HI4_INT4_SYM15_QMIN);
    const qmax_f: f32 = if (use_asym_zp) @floatFromInt(HI4_INT4_QMAX) else @floatFromInt(HI4_INT4_SYM15_QMAX);
    const span: f32 = qmax_f - qmin_f;
    const center_mul: f32 = -0.5 * (qmin_f + qmax_f);
    const w_off: f64 = if (midrise16) 0.5 else 0.0;

    var sum_err2: f64 = 0.0;
    var sum_sig2: f64 = 0.0;
    const total = @as(f64, @floatFromInt(n_tok * rows));

    for (0..n_tok) |t| {
        const xrow = x_rot[t * cols ..][0..cols];
        for (0..rows) |r| {
            const wrow = w_rot_fp[r * cols ..][0..cols];
            const qwrow = q_w[r * cols ..][0..cols];
            const s1_r: f64 = @floatCast(s1[r]);
            var y_fp: f64 = 0.0;
            var y_q: f64 = 0.0;
            for (0..ng) |g| {
                const base = g * group;
                const s2_rg: f64 = @floatCast(s2[r * ng + g]);
                var sa: f32 = HI4_ACT_MIN_SCALE;
                var zp: f32 = 0.0;
                if (use_asym_zp) {
                    var lo: f32 = std.math.inf(f32);
                    var hi: f32 = -std.math.inf(f32);
                    for (0..group) |j| {
                        const xv = xrow[base + j];
                        lo = @min(lo, xv);
                        hi = @max(hi, xv);
                    }
                    sa = @max(HI4_ACT_MIN_SCALE, ((hi - lo) / span) * sa_mult[g]);
                    zp = 0.5 * (hi + lo) + center_mul * sa + zp_bias[g];
                } else {
                    var amax: f32 = 0.0;
                    for (0..group) |j| amax = @max(amax, @abs(xrow[base + j]));
                    sa = @max(HI4_ACT_MIN_SCALE, (amax / qmax_f) * sa_mult[g]);
                    zp = 0.0;
                }
                const w_scale = s1_r * s2_rg;
                for (0..group) |j| {
                    const xv = xrow[base + j];
                    y_fp += @as(f64, wrow[base + j]) * @as(f64, xv);
                    const aq = quantizeValueAssume(xv, sa, zp, qmin_f, qmax_f);
                    const xq: f64 = @as(f64, @floatFromInt(aq)) * @as(f64, sa) + @as(f64, zp);
                    const wq: f64 = (@as(f64, @floatFromInt(qwrow[base + j])) + w_off) * w_scale;
                    y_q += wq * xq;
                }
            }
            const d = y_fp - y_q;
            sum_err2 += d * d;
            sum_sig2 += y_fp * y_fp;
        }
    }
    const mse = if (total > 0.0) sum_err2 / total else 0.0;
    const sqnr_db: f64 = if (sum_err2 > 0.0 and sum_sig2 > 0.0)
        10.0 * std.math.log10(sum_sig2 / sum_err2)
    else if (sum_sig2 > 0.0)
        120.0
    else
        0.0;
    return .{ .mse = mse, .sqnr_db = sqnr_db };
}

/// Mandatory real-text joint `(s2, sa, zp)` QAD optimization using the `QuEST`
/// Trust Gradient Estimator (`ICML 2025`, `arXiv:2502.05003`) with val-gated
/// keep-best acceptance (`docs/specs/hi4.md` §3.12).
///
/// Fails closed unless:
/// - `prov` carries `verified == true`, `real_text_only == true`,
///   `synthetic_tokens == 0`, and a corpus SHA-256;
/// - `binding` matches `prov.corpus_sha256`, `x_train_rot` / `x_val_rot`
///   SHA-256 digests, finiteness, disjointness, and the real-token floor;
/// - `config.steps > 0` and at least one optimization step completes.
///
/// Zero-overclaim invariant: because this function accepts caller-supplied
/// pre-extracted `f32` activation slices (rather than performing trusted
/// on-disk corpus tokenization and forward-pass extraction itself), it records
/// `payload_binding_checked = true` but **never** clears `requires_joint_qad`
/// or sets `qad_verified = true`. Clearing the export gate belongs strictly to
/// the trusted exporter path that extracts activations directly from the
/// verified real-text corpus on disk.
pub fn runJointQadHi4V2(
    allocator: std.mem.Allocator,
    w_rot_fp: []const f32,
    x_train_rot: []const f32,
    x_val_rot: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    config: JointQadConfig,
    prov: *const calib_manifest.Provenance,
    binding: *const JointQadActivationBinding,
    s1: []const f32,
    s2_in: []const f32,
    q_w: []const i8,
) !JointQadResult {
    if (config.steps == 0) return error.ZeroQadSteps;
    try verifyJointQadActivationBinding(prov, binding, x_train_rot, x_val_rot, cols);
    var res = try runJointQadHi4V2Core(allocator, w_rot_fp, x_train_rot, x_val_rot, rows, cols, group, config, s1, s2_in, q_w);
    if (res.steps_run == 0) {
        res.deinit();
        return error.ZeroQadSteps;
    }
    // Caller-supplied pre-extracted slices cannot prove corpus extraction;
    // keep qad_verified = false and requires_joint_qad = true.
    res.payload_binding_checked = true;
    res.qad_verified = false;
    res.requires_joint_qad = true;
    return res;
}

/// Exposed optimizer entrypoint for trusted exporter-side pipelines that
/// perform their own on-disk manifest verification, tokenization, and disjoint
/// train/val activation extraction. Always returns `qad_verified = false` and
/// `requires_joint_qad = true`; callers must never clear the export gate
/// without independently verifying on-disk corpus provenance and token floors.
pub fn optimizeJointQadHi4V2(
    allocator: std.mem.Allocator,
    w_rot_fp: []const f32,
    x_train_rot: []const f32,
    x_val_rot: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    config: JointQadConfig,
    s1: []const f32,
    s2_in: []const f32,
    q_w: []const i8,
) !JointQadResult {
    return runJointQadHi4V2Core(allocator, w_rot_fp, x_train_rot, x_val_rot, rows, cols, group, config, s1, s2_in, q_w);
}

/// Internal optimizer core (never clears `requires_joint_qad` / `qad_verified`).
fn runJointQadHi4V2Core(
    allocator: std.mem.Allocator,
    w_rot_fp: []const f32,
    x_train_rot: []const f32,
    x_val_rot: []const f32,
    rows: usize,
    cols: usize,
    group: usize,
    config: JointQadConfig,
    s1: []const f32,
    s2_in: []const f32,
    q_w: []const i8,
) !JointQadResult {
    if (config.steps == 0) return error.ZeroQadSteps;
    if (!groupSupportedV2(group)) return error.InvalidHi4Group;
    if (rows == 0 or cols == 0 or cols % group != 0) return error.InvalidHi4Shape;
    const ng = cols / group;
    if (w_rot_fp.len != try mulSize(rows, cols) or q_w.len != w_rot_fp.len) return error.InvalidHi4Shape;
    if (s1.len != rows or s2_in.len != try mulSize(rows, ng)) return error.InvalidHi4Shape;
    if (x_train_rot.len == 0 or x_train_rot.len % cols != 0) return error.InvalidActivationShape;
    if (x_val_rot.len == 0 or x_val_rot.len % cols != 0) return error.InvalidActivationShape;

    const n_train = x_train_rot.len / cols;
    const n_val = x_val_rot.len / cols;
    const s2_cur = try allocator.alloc(f32, s2_in.len);
    defer allocator.free(s2_cur);
    const s2_best = try allocator.alloc(f32, s2_in.len);
    errdefer allocator.free(s2_best);
    const s2_cont = try allocator.alloc(f32, s2_in.len);
    defer allocator.free(s2_cont);
    for (s2_in, 0..) |v, i| {
        const rv = e4m3RoundF32Local(@max(HI4_ACT_MIN_SCALE, v));
        s2_cur[i] = rv;
        s2_best[i] = rv;
        s2_cont[i] = rv;
    }

    const sa_mult_cur = try allocator.alloc(f32, ng);
    defer allocator.free(sa_mult_cur);
    const sa_mult_best = try allocator.alloc(f32, ng);
    errdefer allocator.free(sa_mult_best);
    @memset(sa_mult_cur, 1.0);
    @memset(sa_mult_best, 1.0);

    const zp_bias_cur = try allocator.alloc(f32, ng);
    defer allocator.free(zp_bias_cur);
    const zp_bias_best = try allocator.alloc(f32, ng);
    errdefer allocator.free(zp_bias_best);
    @memset(zp_bias_cur, 0.0);
    @memset(zp_bias_best, 0.0);

    const grad_s2 = try allocator.alloc(f64, s2_in.len);
    defer allocator.free(grad_s2);
    const grad_sa = try allocator.alloc(f64, ng);
    defer allocator.free(grad_sa);
    const grad_zp = try allocator.alloc(f64, ng);
    defer allocator.free(grad_zp);

    const init_val = evalJointOutputMseSqnr(
        w_rot_fp,
        x_val_rot,
        rows,
        cols,
        n_val,
        group,
        s1,
        s2_best,
        q_w,
        sa_mult_best,
        zp_bias_best,
        config.midrise16,
        config.use_asym_zp,
    );
    var best_val = init_val;
    var steps_run: usize = 0;
    var steps_accepted: usize = 0;

    const qmin_f: f32 = if (config.use_asym_zp) @floatFromInt(HI4_INT4_QMIN) else @floatFromInt(HI4_INT4_SYM15_QMIN);
    const qmax_f: f32 = if (config.use_asym_zp) @floatFromInt(HI4_INT4_QMAX) else @floatFromInt(HI4_INT4_SYM15_QMAX);
    const span: f32 = qmax_f - qmin_f;
    const center_mul: f32 = -0.5 * (qmin_f + qmax_f);
    const w_off: f32 = if (config.midrise16) 0.5 else 0.0;

    for (0..config.steps) |step| {
        @memset(grad_s2, 0.0);
        @memset(grad_sa, 0.0);
        @memset(grad_zp, 0.0);

        for (0..n_train) |t| {
            const xrow = x_train_rot[t * cols ..][0..cols];
            for (0..rows) |r| {
                const wrow = w_rot_fp[r * cols ..][0..cols];
                const qwrow = q_w[r * cols ..][0..cols];
                const s1_r = s1[r];

                var y_fp: f64 = 0.0;
                var y_q: f64 = 0.0;
                for (0..ng) |g| {
                    const base = g * group;
                    const s2_rg = s2_cur[r * ng + g];
                    var sa: f32 = HI4_ACT_MIN_SCALE;
                    var zp: f32 = 0.0;
                    if (config.use_asym_zp) {
                        var lo: f32 = std.math.inf(f32);
                        var hi: f32 = -std.math.inf(f32);
                        for (0..group) |j| {
                            lo = @min(lo, xrow[base + j]);
                            hi = @max(hi, xrow[base + j]);
                        }
                        sa = @max(HI4_ACT_MIN_SCALE, ((hi - lo) / span) * sa_mult_cur[g]);
                        zp = 0.5 * (hi + lo) + center_mul * sa + zp_bias_cur[g];
                    } else {
                        var amax: f32 = 0.0;
                        for (0..group) |j| amax = @max(amax, @abs(xrow[base + j]));
                        sa = @max(HI4_ACT_MIN_SCALE, (amax / qmax_f) * sa_mult_cur[g]);
                    }
                    for (0..group) |j| {
                        const xv = xrow[base + j];
                        const aq = quantizeValueAssume(xv, sa, zp, qmin_f, qmax_f);
                        const xq = @as(f32, @floatFromInt(aq)) * sa + zp;
                        const wq = (@as(f32, @floatFromInt(qwrow[base + j])) + w_off) * (s1_r * s2_rg);
                        y_fp += @as(f64, wrow[base + j]) * @as(f64, xv);
                        y_q += @as(f64, wq) * @as(f64, xq);
                    }
                }
                const err: f64 = y_q - y_fp;
                for (0..ng) |g| {
                    const base = g * group;
                    const s2_rg = s2_cur[r * ng + g];
                    var sa0: f32 = HI4_ACT_MIN_SCALE;
                    var sa: f32 = HI4_ACT_MIN_SCALE;
                    var zp: f32 = 0.0;
                    if (config.use_asym_zp) {
                        var lo: f32 = std.math.inf(f32);
                        var hi: f32 = -std.math.inf(f32);
                        for (0..group) |j| {
                            lo = @min(lo, xrow[base + j]);
                            hi = @max(hi, xrow[base + j]);
                        }
                        sa0 = @max(HI4_ACT_MIN_SCALE, (hi - lo) / span);
                        sa = @max(HI4_ACT_MIN_SCALE, sa0 * sa_mult_cur[g]);
                        zp = 0.5 * (hi + lo) + center_mul * sa + zp_bias_cur[g];
                    } else {
                        var amax: f32 = 0.0;
                        for (0..group) |j| amax = @max(amax, @abs(xrow[base + j]));
                        sa0 = @max(HI4_ACT_MIN_SCALE, amax / qmax_f);
                        sa = @max(HI4_ACT_MIN_SCALE, sa0 * sa_mult_cur[g]);
                    }
                    for (0..group) |j| {
                        const xv = xrow[base + j];
                        const aq = quantizeValueAssume(xv, sa, zp, qmin_f, qmax_f);
                        const aqf: f32 = @floatFromInt(aq);
                        const xq = aqf * sa + zp;
                        const qeff = @as(f32, @floatFromInt(qwrow[base + j])) + w_off;
                        const wq = qeff * (s1_r * s2_rg);
                        const tge = trustGradientEstimate(xv, sa, zp, qmin_f, qmax_f);
                        grad_s2[r * ng + g] += err * @as(f64, qeff * s1_r * xq);
                        grad_sa[g] += err * @as(f64, wq * activationScaleDeriv(aqf, sa0, config.use_asym_zp, center_mul) * tge);
                        if (config.use_asym_zp) {
                            grad_zp[g] += err * @as(f64, wq * tge);
                        }
                    }
                }
            }
        }

        const decay: f32 = 1.0 - 0.5 * (@as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(@max(config.steps, 1))));
        const lr_s2 = config.lr_s2 * decay;
        const lr_sa = config.lr_sa * decay;
        const lr_zp = config.lr_zp * decay;

        for (0..s2_cont.len) |i| {
            const gval = std.math.clamp(@as(f32, @floatCast(grad_s2[i])), -config.grad_clip, config.grad_clip);
            const sign_g: f32 = if (gval > 0.0) 1.0 else if (gval < 0.0) -1.0 else 0.0;
            const next_c = std.math.clamp(s2_cont[i] * (1.0 - lr_s2 * sign_g), HI4_ACT_MIN_SCALE, 448.0);
            s2_cont[i] = next_c;
            s2_cur[i] = e4m3RoundF32Local(next_c);
        }
        for (0..ng) |g| {
            if (config.optimize_act_params) {
                const gsa = std.math.clamp(@as(f32, @floatCast(grad_sa[g])), -config.grad_clip, config.grad_clip);
                const sign_sa: f32 = if (gsa > 0.0) 1.0 else if (gsa < 0.0) -1.0 else 0.0;
                sa_mult_cur[g] = std.math.clamp(sa_mult_cur[g] * (1.0 - lr_sa * sign_sa), config.min_sa_mult, config.max_sa_mult);
                if (config.use_asym_zp) {
                    const gzp = std.math.clamp(@as(f32, @floatCast(grad_zp[g])), -config.grad_clip, config.grad_clip);
                    const sign_zp: f32 = if (gzp > 0.0) 1.0 else if (gzp < 0.0) -1.0 else 0.0;
                    zp_bias_cur[g] -= lr_zp * sign_zp;
                } else {
                    zp_bias_cur[g] = 0.0;
                }
            } else {
                sa_mult_cur[g] = 1.0;
                zp_bias_cur[g] = 0.0;
            }
        }

        const cand_val = evalJointOutputMseSqnr(
            w_rot_fp,
            x_val_rot,
            rows,
            cols,
            n_val,
            group,
            s1,
            s2_cur,
            q_w,
            sa_mult_cur,
            zp_bias_cur,
            config.midrise16,
            config.use_asym_zp,
        );
        if (cand_val.mse < best_val.mse) {
            best_val = cand_val;
            @memcpy(s2_best, s2_cur);
            @memcpy(sa_mult_best, sa_mult_cur);
            @memcpy(zp_bias_best, zp_bias_cur);
            steps_accepted += 1;
        }
        steps_run += 1;
    }

    return .{
        .allocator = allocator,
        .s2 = s2_best,
        .sa_mult = sa_mult_best,
        .zp_bias = zp_bias_best,
        .val_mse_before = init_val.mse,
        .val_mse_after = best_val.mse,
        .sqnr_before_db = init_val.sqnr_db,
        .sqnr_after_db = best_val.sqnr_db,
        .steps_run = steps_run,
        .steps_accepted = steps_accepted,
        .qad_verified = false,
        .requires_joint_qad = true,
    };
}

test "hi4-v2 midrise16 x sym15 epilogue identity, zp*sum_w reconstruction, and SQNR gain" {
    const alloc = std.testing.allocator;
    const g: usize = 32;
    const n_samples: usize = 128_000;
    const n_groups = n_samples / g;

    var prng = std.Random.DefaultPrng.init(0x20261227);
    const rng = prng.random();

    var w_fp = try alloc.alloc(f32, n_samples);
    defer alloc.free(w_fp);
    var a_fp = try alloc.alloc(f32, n_samples);
    defer alloc.free(a_fp);
    for (0..n_samples) |i| {
        w_fp[i] = @floatCast(rng.floatNorm(f64));
        a_fp[i] = @floatCast(rng.floatNorm(f64));
    }

    var sig2: f64 = 0.0;
    var err2_twos: f64 = 0.0;
    var err2_mid: f64 = 0.0;
    var err2_no_sum: f64 = 0.0;

    var wq_twos: [g]i8 = undefined;
    var wq_mid: [g]i8 = undefined;
    var aq_twos: [g]i8 = undefined;
    var aq_sym: [g]i8 = undefined;

    for (0..n_groups) |gi| {
        const w = w_fp[gi * g ..][0..g];
        const a = a_fp[gi * g ..][0..g];
        var w_amax: f32 = 0.0;
        var a_amax: f32 = 0.0;
        for (0..g) |j| {
            w_amax = @max(w_amax, @abs(w[j]));
            a_amax = @max(a_amax, @abs(a[j]));
        }
        const sw_t = @max(1e-6, (0.96 * w_amax) / 8.0);
        const sa_t = @max(1e-6, (0.96 * a_amax) / 8.0);
        const sw_m = @max(1e-6, (0.96 * w_amax) / 7.5);
        const sa_s = @max(1e-6, (0.96 * a_amax) / 7.0);

        var dot_fp: f64 = 0.0;
        var dot_twos: f64 = 0.0;
        var sum_a_sym: i32 = 0;
        for (0..g) |j| {
            dot_fp += @as(f64, w[j]) * @as(f64, a[j]);
            wq_twos[j] = @intFromFloat(std.math.clamp(roundHalfEvenF32(w[j] / sw_t), -8.0, 7.0));
            aq_twos[j] = @intFromFloat(std.math.clamp(roundHalfEvenF32(a[j] / sa_t), -8.0, 7.0));
            dot_twos += @as(f64, @floatFromInt(wq_twos[j])) * @as(f64, @floatFromInt(aq_twos[j])) * sw_t * sa_t;

            wq_mid[j] = @intFromFloat(std.math.clamp(roundHalfEvenF32(w[j] / sw_m - 0.5), -8.0, 7.0));
            aq_sym[j] = @intFromFloat(std.math.clamp(roundHalfEvenF32(a[j] / sa_s), -7.0, 7.0));
            sum_a_sym += aq_sym[j];
        }
        const sa_sum: f32 = 0.5 * @as(f32, @floatFromInt(sum_a_sym)) * sa_s;
        const dot_mid = dotMidrise16Sym15Group(&wq_mid, 1.0, sw_m, &aq_sym, sa_s, sa_sum);
        const dot_no_sum = dotMidrise16Sym15Group(&wq_mid, 1.0, sw_m, &aq_sym, sa_s, 0.0);

        // Exact algebraic identity check for midrise16 + sym15.
        var dot_mid_ref: f64 = 0.0;
        for (0..g) |j| {
            dot_mid_ref += (@as(f64, @floatFromInt(wq_mid[j])) + 0.5) * @as(f64, @floatFromInt(aq_sym[j])) * sw_m * sa_s;
        }
        try std.testing.expectApproxEqAbs(dot_mid_ref, @as(f64, dot_mid), 1e-4);

        sig2 += dot_fp * dot_fp;
        err2_twos += (dot_fp - dot_twos) * (dot_fp - dot_twos);
        err2_mid += (dot_fp - dot_mid) * (dot_fp - dot_mid);
        err2_no_sum += (dot_fp - dot_no_sum) * (dot_fp - dot_no_sum);
    }

    const sqnr_twos = 10.0 * std.math.log10(sig2 / err2_twos);
    const sqnr_mid = 10.0 * std.math.log10(sig2 / err2_mid);
    const sqnr_no_sum = 10.0 * std.math.log10(sig2 / err2_no_sum);
    std.debug.print("hi4-v2 midrise16xSym15: twos={d:.3} dB, mid={d:.3} dB (delta={d:.3} dB), no_sum={d:.3} dB\n", .{ sqnr_twos, sqnr_mid, sqnr_mid - sqnr_twos, sqnr_no_sum });
    try std.testing.expect(sqnr_mid > sqnr_twos + 0.35);
    try std.testing.expect(sqnr_mid > sqnr_no_sum + 4.0);

    // Exact zp*sum_w reconstruction for all 4 combinations (midrise16 x asym zp).
    const s1: f32 = 0.75;
    const s2: f32 = 0.25;
    const sa: f32 = 0.125;
    for ([_]bool{ false, true }) |mid| {
        for ([_]f32{ 0.0, 0.375, -0.625 }) |zp| {
            const got = dotGroupEpilogue(&wq_mid, s1, s2, &aq_sym, sa, zp, mid);
            var want: f64 = 0.0;
            for (0..g) |j| {
                const wv = (@as(f64, @floatFromInt(wq_mid[j])) + if (mid) @as(f64, 0.5) else @as(f64, 0.0)) * s1 * s2;
                const av = @as(f64, @floatFromInt(aq_sym[j])) * sa + zp;
                want += wv * av;
            }
            try std.testing.expectApproxEqAbs(want, @as(f64, got), 1e-4);
        }
    }
}

test "hi4-v2 had_block in {32,64,128}, SignRot, and split activation validation" {
    const alloc = std.testing.allocator;
    const rows: usize = 4;
    const cols: usize = 128;
    var x = try alloc.alloc(f32, rows * cols);
    defer alloc.free(x);
    for (0..rows * cols) |i| {
        x[i] = 0.5 * @as(f32, @floatFromInt(@as(i32, @intCast((i * 17 + 3) % 11)) - 5));
    }
    x[0] = 20.0;
    x[1] = 20.0;
    x[3] = 18.0;

    for ([_]usize{ 32, 64, 128 }) |hb| {
        const buf = try alloc.dupe(f32, x);
        defer alloc.free(buf);
        const signs = try computeSignRotSigns(alloc, x, rows, cols, hb, SEED_COL);
        defer alloc.free(signs);
        try rotateActivationHadInPlace(buf, rows, cols, hb, signs);
        try unrotateActivationHadInPlace(buf, rows, cols, hb, signs);
        for (0..x.len) |i| {
            try std.testing.expectApproxEqAbs(x[i], buf[i], 1e-4);
        }
        // Split activation path accepts g=32 and g=128 with sym15 and asym_zp.
        var sp32 = try quantizeActivationsHi4V2Split(alloc, x, rows, cols, 32, hb, signs, &.{0}, false, true);
        defer sp32.deinit();
        try std.testing.expect(!sp32.use_asym_zp);
        for (sp32.main_q.zp) |z| try std.testing.expectEqual(@as(f32, 0.0), z);
        for (sp32.main_q.q) |qv| try std.testing.expect(qv >= -7 and qv <= 7);

        var sp128 = try quantizeActivationsHi4V2Split(alloc, x, rows, cols, 128, hb, signs, &.{0}, true, true);
        defer sp128.deinit();
        try std.testing.expect(sp128.use_asym_zp);
    }

    try std.testing.expectError(error.InvalidHi4HadBlock, rotateActivationHadInPlace(x, rows, cols, 48, null));
    try std.testing.expectError(error.InvalidHi4Group, quantizeActivationsHi4V2Split(alloc, x, rows, cols, 16, 128, null, &.{}, false, true));
}

test "hi4-v2 joint (s2, sa, zp) QAD gate enforces fail-closed manifest and improves val MSE" {
    const alloc = std.testing.allocator;
    const rows: usize = 8;
    const cols: usize = 128;
    const group: usize = 32;
    const ng = cols / group;

    // 1. Fail-closed manifest & activation-binding rejection.
    var bad_unv = calib_manifest.Provenance.unverified();
    try std.testing.expectError(error.UnverifiedCalibrationManifest, verifyJointQadManifest(&bad_unv));
    var bad_syn = calib_manifest.Provenance.unverified();
    bad_syn.verified = true;
    bad_syn.real_text_only = true;
    bad_syn.synthetic_tokens = 12;
    try std.testing.expectError(error.ManifestPolicyViolation, verifyJointQadManifest(&bad_syn));
    var bad_real = calib_manifest.Provenance.unverified();
    bad_real.verified = true;
    bad_real.real_text_only = false;
    bad_real.synthetic_tokens = 0;
    try std.testing.expectError(error.ManifestPolicyViolation, verifyJointQadManifest(&bad_real));

    var good_prov = calib_manifest.Provenance.unverified();
    good_prov.verified = true;
    good_prov.real_text_only = true;
    good_prov.synthetic_tokens = 0;
    good_prov.has_corpus_sha = true;
    @memset(&good_prov.corpus_sha256, 'a');
    try verifyJointQadManifest(&good_prov);

    // 2. Val-gated joint (s2, sa, zp) optimizer core convergence (never sets qad_verified).
    var prng = std.Random.DefaultPrng.init(0x5A17BEEF);
    const rng = prng.random();
    const n_train: usize = 16;
    const n_val: usize = 16;

    const w_fp = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w_fp);
    const q_w = try alloc.alloc(i8, rows * cols);
    defer alloc.free(q_w);
    const s1 = try alloc.alloc(f32, rows);
    defer alloc.free(s1);
    const s2_bad = try alloc.alloc(f32, rows * ng);
    defer alloc.free(s2_bad);
    const x_tr = try alloc.alloc(f32, n_train * cols);
    defer alloc.free(x_tr);
    const x_va = try alloc.alloc(f32, n_val * cols);
    defer alloc.free(x_va);

    @memset(s1, 1.0);
    for (0..rows) |r| {
        for (0..ng) |g| {
            var amax: f32 = 0.0;
            for (0..group) |j| {
                const v: f32 = @floatCast(rng.floatNorm(f64) * 0.5);
                w_fp[r * cols + g * group + j] = v;
                amax = @max(amax, @abs(v));
            }
            const s_true = e4m3RoundF32Local(@max(1e-3, amax / 7.0));
            for (0..group) |j| {
                const idx = r * cols + g * group + j;
                q_w[idx] = @intFromFloat(std.math.clamp(roundHalfEvenF32(w_fp[idx] / s_true - 0.5), -8.0, 7.0));
            }
            // Deliberately perturb initial s2 so joint QAD must recover it.
            s2_bad[r * ng + g] = e4m3RoundF32Local(s_true * 1.35);
        }
    }
    for (x_tr) |*v| v.* = @floatCast(rng.floatNorm(f64));
    for (x_va) |*v| v.* = @floatCast(rng.floatNorm(f64));

    // Symmetric zp=0 default mode (core helper never clears gate flag).
    var res_sym = try runJointQadHi4V2Core(alloc, w_fp, x_tr, x_va, rows, cols, group, .{
        .steps = 20,
        .lr_s2 = 0.06,
        .lr_sa = 0.03,
        .use_asym_zp = false,
        .midrise16 = true,
    }, s1, s2_bad, q_w);
    defer res_sym.deinit();
    try std.testing.expect(!res_sym.qad_verified);
    try std.testing.expect(res_sym.requires_joint_qad);
    try std.testing.expectEqual(@as(usize, 20), res_sym.steps_run);
    try std.testing.expect(res_sym.val_mse_after < res_sym.val_mse_before);
    try std.testing.expect(res_sym.steps_accepted > 0);
    for (res_sym.zp_bias) |zb| try std.testing.expectEqual(@as(f32, 0.0), zb);

    // Opt-in asymmetric zp mode (FC2 / down_proj).
    var res_asym = try runJointQadHi4V2Core(alloc, w_fp, x_tr, x_va, rows, cols, group, .{
        .steps = 20,
        .lr_s2 = 0.06,
        .lr_sa = 0.03,
        .lr_zp = 0.02,
        .use_asym_zp = true,
        .midrise16 = true,
    }, s1, s2_bad, q_w);
    defer res_asym.deinit();
    try std.testing.expect(res_asym.val_mse_after <= res_asym.val_mse_before);
    std.debug.print("hi4-v2 joint QAD (sym15): val_mse {d:.6} -> {d:.6} (SQNR {d:.2} -> {d:.2} dB, accepted={d})\n", .{
        res_sym.val_mse_before,
        res_sym.val_mse_after,
        res_sym.sqnr_before_db,
        res_sym.sqnr_after_db,
        res_sym.steps_accepted,
    });

    // 3. Public runJointQadHi4V2 gate fails closed on:
    //    - steps == 0
    //    - unverified manifest
    //    - mismatched corpus SHA
    //    - mismatched payload SHA
    //    - non-disjoint split (disjoint_verified == false or train == val)
    //    - short activation arrays below calib_manifest token floor
    const tr_sha = sha256F32SliceHex(x_tr);
    const va_sha = sha256F32SliceHex(x_va);
    const good_binding: JointQadActivationBinding = .{
        .corpus_sha256 = good_prov.corpus_sha256,
        .train_payload_sha256 = tr_sha,
        .val_payload_sha256 = va_sha,
        .disjoint_verified = true,
        .is_moe = false,
    };
    try std.testing.expectError(
        error.ZeroQadSteps,
        runJointQadHi4V2(alloc, w_fp, x_tr, x_va, rows, cols, group, .{ .steps = 0 }, &good_prov, &good_binding, s1, s2_bad, q_w),
    );
    try std.testing.expectError(
        error.UnverifiedCalibrationManifest,
        runJointQadHi4V2(alloc, w_fp, x_tr, x_va, rows, cols, group, .{ .steps = 4 }, &bad_unv, &good_binding, s1, s2_bad, q_w),
    );
    try std.testing.expectError(
        error.CalibTokensBelowFloor,
        runJointQadHi4V2(alloc, w_fp, x_tr, x_va, rows, cols, group, .{ .steps = 4 }, &good_prov, &good_binding, s1, s2_bad, q_w),
    );
    var bad_corpus_b = good_binding;
    bad_corpus_b.corpus_sha256[0] = 'b';
    try std.testing.expectError(
        error.CorpusHashMismatch,
        verifyJointQadActivationBindingWithFloor(&good_prov, &bad_corpus_b, x_tr, x_va, cols, n_train + n_val),
    );
    var bad_payload_b = good_binding;
    bad_payload_b.train_payload_sha256[0] = if (bad_payload_b.train_payload_sha256[0] == '0') '1' else '0';
    try std.testing.expectError(
        error.ActivationPayloadMismatch,
        verifyJointQadActivationBindingWithFloor(&good_prov, &bad_payload_b, x_tr, x_va, cols, n_train + n_val),
    );
    var bad_disjoint_b = good_binding;
    bad_disjoint_b.disjoint_verified = false;
    try std.testing.expectError(
        error.ActivationSplitNotDisjoint,
        verifyJointQadActivationBindingWithFloor(&good_prov, &bad_disjoint_b, x_tr, x_va, cols, n_train + n_val),
    );
    const alias_b: JointQadActivationBinding = .{
        .corpus_sha256 = good_prov.corpus_sha256,
        .train_payload_sha256 = tr_sha,
        .val_payload_sha256 = tr_sha,
        .disjoint_verified = true,
        .is_moe = false,
    };
    try std.testing.expectError(
        error.ActivationSplitNotDisjoint,
        verifyJointQadActivationBindingWithFloor(&good_prov, &alias_b, x_tr, x_tr, cols, n_train + n_train),
    );
    // Valid binding passes at the exact matching floor, yet even a forged
    // caller-constructed binding over pre-extracted slices must never clear
    // the gate (runJointQadHi4V2 enforces floor AND preserves requires_joint_qad).
    try verifyJointQadActivationBindingWithFloor(&good_prov, &good_binding, x_tr, x_va, cols, n_train + n_val);
    try std.testing.expect(!res_sym.payload_binding_checked);
    try std.testing.expect(!res_sym.qad_verified);
    try std.testing.expect(res_sym.requires_joint_qad);
    // Double-check forged binding on a separate result never flips qad_verified.
    res_sym.payload_binding_checked = true;
    try std.testing.expect(!res_sym.qad_verified);
    try std.testing.expect(res_sym.requires_joint_qad);
    // Real public API check: caller-supplied slices cannot satisfy corpus floor or clear gate.
    try std.testing.expectError(
        error.CalibTokensBelowFloor,
        runJointQadHi4V2(alloc, w_fp, x_tr, x_va, rows, cols, group, .{ .steps = 2 }, &good_prov, &good_binding, s1, s2_bad, q_w),
    );
    // Even if a caller passes >= MIN_DENSE_TOKENS synthetic rows with self-computed
    // hashes, runJointQadHi4V2 still must keep qad_verified=false / requires_joint_qad=true.
    {
        const rows_s: usize = 1;
        const cols_s: usize = 32;
        const grp_s: usize = 32;
        const n_tr_s: usize = calib_manifest.MIN_DENSE_TOKENS - 1;
        const n_va_s: usize = 1;
        const w_s: [cols_s]f32 = @splat(0.1);
        const q_s: [cols_s]i8 = @splat(1);
        const s1_s = [_]f32{1.0};
        const s2_s = [_]f32{0.1};
        const xtr_s = try alloc.alloc(f32, n_tr_s * cols_s);
        defer alloc.free(xtr_s);
        @memset(xtr_s, 0.25);
        const xva_s = try alloc.alloc(f32, n_va_s * cols_s);
        defer alloc.free(xva_s);
        @memset(xva_s, 0.5);
        const forged_binding: JointQadActivationBinding = .{
            .corpus_sha256 = good_prov.corpus_sha256,
            .train_payload_sha256 = sha256F32SliceHex(xtr_s),
            .val_payload_sha256 = sha256F32SliceHex(xva_s),
            .disjoint_verified = true,
            .is_moe = false,
        };
        var forged_res = try runJointQadHi4V2(alloc, &w_s, xtr_s, xva_s, rows_s, cols_s, grp_s, .{ .steps = 1 }, &good_prov, &forged_binding, &s1_s, &s2_s, &q_s);
        defer forged_res.deinit();
        try std.testing.expect(forged_res.payload_binding_checked);
        try std.testing.expect(!forged_res.qad_verified);
        try std.testing.expect(forged_res.requires_joint_qad);
    }
}

test "hi4-v2 asym zp activationScaleDeriv matches finite differences" {
    const qmin_f: f32 = @floatFromInt(HI4_INT4_QMIN);
    const qmax_f: f32 = @floatFromInt(HI4_INT4_QMAX);
    const span: f32 = qmax_f - qmin_f;
    const center_mul: f32 = -0.5 * (qmin_f + qmax_f);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), center_mul, 1e-6);

    const lo: f32 = -2.0;
    const hi: f32 = 6.0;
    const sa0: f32 = (hi - lo) / span;
    const zp_bias: f32 = 0.15;
    const sa_mult: f32 = 1.0;
    const eps: f64 = 1e-4;

    const evalXq = struct {
        fn run(x: f32, sa_m: f64, lo_v: f32, hi_v: f32, sa0_v: f32, cm: f32, zb: f32, aq: i8) f64 {
            const sa: f64 = @as(f64, sa0_v) * sa_m;
            const zp: f64 = 0.5 * (@as(f64, hi_v) + @as(f64, lo_v)) + @as(f64, cm) * sa + @as(f64, zb);
            _ = x;
            return @as(f64, @floatFromInt(aq)) * sa + zp;
        }
    }.run;

    // Pick interior unclipped sample values covering negative, zero, and positive aq.
    const samples = [_]f32{ -1.2, 0.0, 2.0, 4.3 };
    for (samples) |xv| {
        const sa = sa0 * sa_mult;
        const zp = 0.5 * (hi + lo) + center_mul * sa + zp_bias;
        const aq = quantizeValueAssume(xv, sa, zp, qmin_f, qmax_f);
        const aqf: f32 = @floatFromInt(aq);
        const fd = (evalXq(xv, @as(f64, sa_mult) + eps, lo, hi, sa0, center_mul, zp_bias, aq) -
            evalXq(xv, @as(f64, sa_mult) - eps, lo, hi, sa0, center_mul, zp_bias, aq)) / (2.0 * eps);
        const analytic: f64 = activationScaleDeriv(aqf, sa0, true, center_mul);
        try std.testing.expectApproxEqAbs(fd, analytic, 1e-4);

        // Verify symmetric mode omits center_mul.
        const sym_analytic: f64 = activationScaleDeriv(aqf, sa0, false, center_mul);
        try std.testing.expectApproxEqAbs(@as(f64, aqf * sa0), sym_analytic, 1e-6);
    }
}

test "optimizeJointQadHi4V2 with optimize_act_params=false keeps sa_mult=1 and zp_bias=0" {
    const alloc = std.testing.allocator;
    const rows: usize = 2;
    const cols: usize = 32;
    const group: usize = 32;
    const n_tr: usize = 4;
    const n_va: usize = 2;
    var w: [rows * cols]f32 = undefined;
    var q: [rows * cols]i8 = undefined;
    for (0..w.len) |i| {
        const raw: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + 3) % 15)) - 7));
        w[i] = raw * 0.25;
        q[i] = @intCast(std.math.clamp(@as(i32, @intFromFloat(@round(raw))), -8, 7));
    }
    var x_tr: [n_tr * cols]f32 = undefined;
    var x_va: [n_va * cols]f32 = undefined;
    for (&x_tr, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7 + 1) % 17)) - 8)) * 0.3;
    for (&x_va, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 5 + 4) % 17)) - 8)) * 0.3;
    const s1 = [_]f32{ 1.0, 1.0 };
    const s2 = [_]f32{ 0.5, 0.5 };
    var res = try optimizeJointQadHi4V2(
        alloc,
        &w,
        &x_tr,
        &x_va,
        rows,
        cols,
        group,
        .{
            .steps = 4,
            .use_asym_zp = true,
            .midrise16 = true,
            .optimize_act_params = false,
        },
        &s1,
        &s2,
        &q,
    );
    defer res.deinit();
    try std.testing.expectEqual(@as(usize, 4), res.steps_run);
    for (res.sa_mult) |m| try std.testing.expectEqual(@as(f32, 1.0), m);
    for (res.zp_bias) |b| try std.testing.expectEqual(@as(f32, 0.0), b);
    try std.testing.expect(res.val_mse_after <= res.val_mse_before);
}
