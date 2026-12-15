// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Native Zig port of `hi2/hessian.py`, `hi2/calib.py`, and `hi2/sensitivity.py`.
//!
//! The module owns three preprocessing concerns of the HI2 v6.2 quantizer:
//!   - Hessian second-moment accumulation, damped Cholesky inverse factor, and
//!     the GPTQ safe-step helper (`hessian.py`);
//!   - mixed-domain calibration corpus preparation: source parsing, document
//!     interleaving, content-addressed holdout split, budgets, and compliance
//!     reporting (`calib.py`);
//!   - placement planning, layer-index parsing, per-unit sensitivity reduction
//!     and tensor eligibility filtering (`sensitivity.py` plus the probe scoring
//!     reduction retained by the v6 reference lineage).
//!
//! All tensor inputs are explicit slices with explicit dimensions; matrix views
//! below make the row/column contracts unambiguous. There is no runtime Python
//! or torch dependency, and no codec/arch math is duplicated here.

const std = @import("std");

// ---------------------------------------------------------------------------
// Explicit matrix views
// ---------------------------------------------------------------------------

/// Row-major immutable matrix view over a flat `f64` buffer.
pub const MatrixView = struct {
    data: []const f64,
    rows: usize,
    cols: usize,
    stride: usize,

    pub fn init(data: []const f64, rows: usize, cols: usize) !MatrixView {
        if (rows != 0 and cols > data.len / rows) return error.InvalidMatrixShape;
        if (data.len < rows * cols) return error.InvalidMatrixShape;
        return .{ .data = data, .rows = rows, .cols = cols, .stride = cols };
    }

    pub fn initStrided(
        data: []const f64,
        rows: usize,
        cols: usize,
        stride: usize,
    ) !MatrixView {
        if (cols > stride) return error.InvalidMatrixShape;
        if (rows != 0) {
            if (data.len < cols) return error.InvalidMatrixShape;
            if (rows > 1 and stride > (data.len - cols) / (rows - 1)) {
                return error.InvalidMatrixShape;
            }
            const last = (rows - 1) * stride;
            if (cols > data.len - last) return error.InvalidMatrixShape;
        }
        return .{ .data = data, .rows = rows, .cols = cols, .stride = stride };
    }

    pub fn at(self: MatrixView, r: usize, c: usize) f64 {
        std.debug.assert(r < self.rows and c < self.cols);
        return self.data[r * self.stride + c];
    }

    pub fn row(self: MatrixView, r: usize) []const f64 {
        std.debug.assert(r < self.rows);
        const start = r * self.stride;
        return self.data[start .. start + self.cols];
    }
};

/// Row-major mutable matrix view over a flat `f64` buffer.
pub const MatrixMut = struct {
    data: []f64,
    rows: usize,
    cols: usize,
    stride: usize,

    pub fn init(data: []f64, rows: usize, cols: usize) !MatrixMut {
        if (rows != 0 and cols > data.len / rows) return error.InvalidMatrixShape;
        if (data.len < rows * cols) return error.InvalidMatrixShape;
        return .{ .data = data, .rows = rows, .cols = cols, .stride = cols };
    }

    pub fn initStrided(
        data: []f64,
        rows: usize,
        cols: usize,
        stride: usize,
    ) !MatrixMut {
        if (cols > stride) return error.InvalidMatrixShape;
        if (rows != 0) {
            if (data.len < cols) return error.InvalidMatrixShape;
            if (rows > 1 and stride > (data.len - cols) / (rows - 1)) {
                return error.InvalidMatrixShape;
            }
            const last = (rows - 1) * stride;
            if (cols > data.len - last) return error.InvalidMatrixShape;
        }
        return .{ .data = data, .rows = rows, .cols = cols, .stride = stride };
    }

    pub fn at(self: MatrixMut, r: usize, c: usize) f64 {
        std.debug.assert(r < self.rows and c < self.cols);
        return self.data[r * self.stride + c];
    }

    pub fn set(self: MatrixMut, r: usize, c: usize, value: f64) void {
        std.debug.assert(r < self.rows and c < self.cols);
        self.data[r * self.stride + c] = value;
    }

    pub fn row(self: MatrixMut, r: usize) []f64 {
        std.debug.assert(r < self.rows);
        const start = r * self.stride;
        return self.data[start .. start + self.cols];
    }
};

// ---------------------------------------------------------------------------
// hessian.py
// ---------------------------------------------------------------------------

pub const BLOCK_COLUMNS: usize = 128; // lazy-update block of GPTQ
pub const DEFAULT_DAMP: f64 = 0.01;

/// Replace zero steps by one, mirroring `_safe(step)`.
pub fn safeStep(step: f64) f64 {
    return if (step == 0.0) 1.0 else step;
}

pub fn safeSteps(steps: []f64) void {
    for (steps) |*step| step.* = safeStep(step.*);
}

/// Full second moment `sum x x^T` of a Linear's input.
///
/// Stored in `f64` row-major to preserve the small-Hessian conditioning used by
/// the GPTQ inverse factor; `x` may be `f32` or `f16` rows and is accumulated in
/// bounded chunks just like `HessianStats.update`.
pub const HessianStats = struct {
    k: usize,
    sum: []f64,
    n: usize,

    pub fn init(allocator: std.mem.Allocator, k: usize) !HessianStats {
        const elems = std.math.mul(usize, k, k) catch return error.InvalidHessianShape;
        const data = try allocator.alloc(f64, elems);
        @memset(data, 0.0);
        return .{ .k = k, .sum = data, .n = 0 };
    }

    pub fn deinit(self: *HessianStats, allocator: std.mem.Allocator) void {
        allocator.free(self.sum);
        self.* = undefined;
    }

    fn updateTyped(
        self: *HessianStats,
        comptime T: type,
        x: []const T,
        n_rows: usize,
        chunk: usize,
    ) !void {
        if (chunk == 0) return error.InvalidChunk;
        const elems = std.math.mul(usize, n_rows, self.k) catch return error.InvalidShape;
        if (x.len != elems) return error.InvalidShape;
        if (self.k == 0) {
            self.n += n_rows;
            return;
        }
        var start: usize = 0;
        while (start < n_rows) {
            const remaining = n_rows - start;
            const count = if (chunk >= remaining) remaining else chunk;
            const end = start + count;
            for (start..end) |r| {
                const row = x[r * self.k ..][0..self.k];
                for (0..self.k) |i| {
                    const xi: f64 = @floatCast(row[i]);
                    const out_row = self.sum[i * self.k ..][0..self.k];
                    for (0..self.k) |j| {
                        out_row[j] += xi * @as(f64, @floatCast(row[j]));
                    }
                }
            }
            start = end;
        }
        self.n += n_rows;
    }

    /// Accumulate row-major `[n_rows, K]` input rows.
    pub fn updateF32(
        self: *HessianStats,
        x: []const f32,
        n_rows: usize,
        chunk: usize,
    ) !void {
        return self.updateTyped(f32, x, n_rows, chunk);
    }

    /// Accumulate row-major `[n_rows, K]` input rows supplied as `f16`.
    pub fn updateF16(
        self: *HessianStats,
        x: []const f16,
        n_rows: usize,
        chunk: usize,
    ) !void {
        return self.updateTyped(f16, x, n_rows, chunk);
    }

    pub fn merge(self: *HessianStats, other: *const HessianStats) !void {
        if (other.k != self.k) return error.ShapeMismatch;
        if (other.sum.len != self.sum.len) return error.ShapeMismatch;
        for (self.sum, other.sum) |*dst, src| dst.* += src;
        self.n += other.n;
    }

    /// Write `S / max(n, 1)` into a `[K, K]` row-major destination.
    pub fn meanInto(self: *const HessianStats, out: []f64) !void {
        if (out.len != self.sum.len) return error.InvalidShape;
        const denom: f64 = @floatFromInt(@max(self.n, 1));
        for (self.sum, out) |s, *dst| dst.* = s / denom;
    }

    pub fn view(self: *const HessianStats) MatrixView {
        return .{
            .data = self.sum,
            .rows = self.k,
            .cols = self.k,
            .stride = self.k,
        };
    }
};

pub const InverseFactor = struct {
    k: usize,
    upper: []f64,

    pub fn deinit(self: *InverseFactor, allocator: std.mem.Allocator) void {
        allocator.free(self.upper);
        self.* = undefined;
    }

    pub fn view(self: *const InverseFactor) MatrixView {
        return .{
            .data = self.upper,
            .rows = self.k,
            .cols = self.k,
            .stride = self.k,
        };
    }

    pub fn at(self: *const InverseFactor, r: usize, c: usize) f64 {
        return self.upper[r * self.k + c];
    }
};

/// Upper Cholesky factor `U` of `(Hs + damp * mean(diag(Hs)) I)^-1`, matching
/// `inverse_factor`. The damping is raised tenfold (up to five times) when the
/// factorisation fails; zero diagonals are bounded by `clamp_min(1e-12)`.
pub fn inverseFactor(
    allocator: std.mem.Allocator,
    hs: MatrixView,
    damp: f64,
) !InverseFactor {
    if (hs.rows == 0 or hs.rows != hs.cols) return error.InvalidHessianShape;
    if (hs.data.len < hs.rows * hs.cols) return error.InvalidHessianShape;
    const k = hs.rows;
    const elems = std.math.mul(usize, k, k) catch return error.InvalidHessianShape;

    var diag_sum: f64 = 0.0;
    for (0..k) |i| diag_sum += hs.at(i, i);
    const mean = @max(diag_sum / @as(f64, @floatFromInt(k)), 1e-12);

    const reg = try allocator.alloc(f64, elems);
    defer allocator.free(reg);
    const linv = try allocator.alloc(f64, elems);
    defer allocator.free(linv);
    const hinv = try allocator.alloc(f64, elems);
    errdefer allocator.free(hinv);

    var mult: f64 = 1.0;
    for (0..6) |_| {
        const d = damp * mean * mult;
        for (0..k) |r| {
            for (0..k) |c| {
                reg[r * k + c] = hs.at(r, c);
            }
            reg[r * k + r] += d;
        }
        if (choleskyLowerInPlace(reg, k)) {
            invertLower(reg, k, linv);
            // hinv = linv^T linv, symmetrised as in the reference.
            for (0..k) |i| {
                for (0..k) |j| {
                    var s: f64 = 0.0;
                    for (0..k) |t| s += linv[t * k + i] * linv[t * k + j];
                    hinv[i * k + j] = s;
                }
            }
            for (0..k) |i| {
                for (i + 1..k) |j| {
                    const sym = 0.5 * (hinv[i * k + j] + hinv[j * k + i]);
                    hinv[i * k + j] = sym;
                    hinv[j * k + i] = sym;
                }
            }
            if (choleskyUpperInPlace(hinv, k)) {
                return .{ .k = k, .upper = hinv };
            }
        }
        mult *= 10.0;
    }
    return error.HessianNotFactorisable;
}

/// Convenience wrapper for the existing flat-Hessian call shape.
pub fn inverseFactorSlice(
    allocator: std.mem.Allocator,
    h: []const f64,
    k: usize,
    damp: f64,
) !InverseFactor {
    const view = try MatrixView.init(h, k, k);
    return inverseFactor(allocator, view, damp);
}

fn choleskyLowerInPlace(a: []f64, k: usize) bool {
    for (0..k) |i| {
        for (0..i + 1) |j| {
            var s = a[i * k + j];
            for (0..j) |p| s -= a[i * k + p] * a[j * k + p];
            if (i == j) {
                if (!(s > 0.0) or !std.math.isFinite(s)) return false;
                a[i * k + j] = @sqrt(s);
            } else {
                const diag = a[j * k + j];
                if (diag == 0.0) return false;
                a[i * k + j] = s / diag;
            }
        }
    }
    return true;
}

fn invertLower(l: []const f64, k: usize, inv: []f64) void {
    @memset(inv, 0.0);
    for (0..k) |i| {
        inv[i * k + i] = 1.0 / l[i * k + i];
        for (0..i) |j| {
            var s: f64 = 0.0;
            for (j..i) |t| s += l[i * k + t] * inv[t * k + j];
            inv[i * k + j] = -s / l[i * k + i];
        }
    }
}

/// In-place upper Cholesky of a symmetric matrix: returns U with A = U^T U.
fn choleskyUpperInPlace(a: []f64, k: usize) bool {
    for (0..k) |i| {
        for (i..k) |j| {
            var s = a[i * k + j];
            for (0..i) |p| s -= a[p * k + i] * a[p * k + j];
            if (i == j) {
                if (!(s > 0.0) or !std.math.isFinite(s)) return false;
                a[i * k + i] = @sqrt(s);
            } else {
                const diag = a[i * k + i];
                if (diag == 0.0) return false;
                a[i * k + j] = s / diag;
            }
        }
    }
    for (0..k) |i| {
        for (0..i) |j| a[i * k + j] = 0.0;
    }
    return true;
}

// ---------------------------------------------------------------------------
// calib.py — constants, budgets, compliance
// ---------------------------------------------------------------------------

pub const CHARS_PER_TOKEN: usize = 4;
pub const MIN_DOC_CHARS: usize = 2000;

pub const DEFAULT_CALIB_SEQS: usize = 256;
pub const DEFAULT_SEQ_LEN: usize = 2048;
pub const DEFAULT_CALIB_TOKENS: usize = DEFAULT_CALIB_SEQS * DEFAULT_SEQ_LEN;
pub const MIN_CALIB_TOKENS_DENSE: usize = 65_536;
pub const MIN_CALIB_TOKENS_MOE: usize = 131_072;
pub const MIN_QAD_CALIB_TOKENS_DENSE: usize = 262_144;
pub const MIN_QAD_CALIB_TOKENS_MOE: usize = 524_288;
pub const RECOMMENDED_CALIB_TOKENS_LARGE_MOE: usize = MIN_QAD_CALIB_TOKENS_MOE;

const EXPERT_COUNT_KEYS = [_][]const u8{
    "n_routed_experts",
    "num_experts",
    "num_local_experts",
    "moe_num_experts",
};

fn jsonTruthy(v: std.json.Value) bool {
    return switch (v) {
        .null => false,
        .bool => |b| b,
        .integer => |i| i != 0,
        .float => |f| f != 0.0,
        .number_string => |s| blk: {
            const parsed = std.fmt.parseFloat(f64, s) catch break :blk s.len != 0;
            break :blk parsed != 0.0;
        },
        .string => |s| s.len != 0,
        .array => |a| a.items.len != 0,
        .object => |o| o.count() != 0,
    };
}

/// Return the routed/local expert count from HF `config.json`, or null.
pub fn extractNumExperts(config: ?std.json.Value) ?usize {
    const cfg_val = config orelse return null;
    if (cfg_val != .object) return null;
    const cfg = cfg_val.object;
    var text_obj: ?std.json.ObjectMap = null;
    if (cfg.get("text_config")) |tv| {
        if (tv == .object) text_obj = tv.object;
    }
    const sources = [_]?std.json.ObjectMap{ text_obj, cfg };
    for (sources) |maybe_src| {
        const src = maybe_src orelse continue;
        for (EXPERT_COUNT_KEYS) |key| {
            const val = src.get(key) orelse continue;
            switch (val) {
                .integer => |iv| {
                    if (iv >= 2) return @intCast(iv);
                },
                else => {},
            }
        }
    }
    return null;
}

/// Whether checkpoint metadata or tensor inventory describes an MoE model.
pub fn isMoEModel(config: ?std.json.Value, fused_expert_tensors: usize) bool {
    if (fused_expert_tensors > 0) return true;
    if (extractNumExperts(config) != null) return true;
    const cfg_val = config orelse return false;
    if (cfg_val != .object) return false;
    const mt = cfg_val.object.get("model_type") orelse return false;
    return mt == .string and std.mem.eql(u8, mt.string, "hy_v4_flash");
}

pub fn minQadCalibTokens(is_moe: bool) usize {
    return if (is_moe) MIN_QAD_CALIB_TOKENS_MOE else MIN_QAD_CALIB_TOKENS_DENSE;
}

pub fn minCalibTokens(is_moe: bool, qad: bool) usize {
    if (qad) return minQadCalibTokens(is_moe);
    return if (is_moe) MIN_CALIB_TOKENS_MOE else MIN_CALIB_TOKENS_DENSE;
}

/// Enforce the HI2 minimum calibration token budget unless explicitly bypassed.
/// Returns the required minimum on success.
pub fn validateCalibBudget(
    calib_tokens: usize,
    is_moe: bool,
    allow_short_calib: bool,
    qad: bool,
) !usize {
    const required = minCalibTokens(is_moe, qad);
    if (!allow_short_calib and calib_tokens < required) {
        return error.CalibBudgetBelowMinimum;
    }
    return required;
}

pub const NonConformantReason = enum {
    uncalibrated_datafree_ptq,
    short_calib_below_minimum,
    large_moe_calib_below_recommended,
    ptq_only_no_qad,
    qad_without_ste_latents,
};

pub const V5ComplianceReport = struct {
    production_conformant: bool,
    calibrated: bool,
    calib_tokens: usize,
    calib_floor_ok: bool,
    high_expert_moe_calib_ok: bool,
    qad_enabled: bool,
    qad_ste_latents: bool,
    required_min: usize,
    reasons: [4]NonConformantReason = @splat(.uncalibrated_datafree_ptq),
    reason_count: usize = 0,

    pub fn reasonSlice(self: *const V5ComplianceReport) []const NonConformantReason {
        return self.reasons[0..self.reason_count];
    }

    fn addReason(self: *V5ComplianceReport, reason: NonConformantReason) void {
        self.reasons[self.reason_count] = reason;
        self.reason_count += 1;
    }
};

/// Assess conformance with the HI2 v5.0 production quality standard.
pub fn assessV5StandardCompliance(
    calibrated: bool,
    calib_tokens: usize,
    is_moe: bool,
    num_experts: ?usize,
    allow_short_calib: bool,
    qad_enabled: bool,
    qad_ste_latents: bool,
) V5ComplianceReport {
    const required_min = if (calibrated) minCalibTokens(is_moe, qad_enabled) else 0;
    const calib_floor_ok = calibrated and
        calib_tokens >= required_min and
        !(allow_short_calib and calib_tokens < required_min);
    const large_moe = if (num_experts) |n| n >= 256 else false;
    const high_expert_moe_calib_ok = !large_moe or
        (calibrated and calib_tokens >= RECOMMENDED_CALIB_TOKENS_LARGE_MOE);
    var report = V5ComplianceReport{
        .production_conformant = false,
        .calibrated = calibrated,
        .calib_tokens = calib_tokens,
        .calib_floor_ok = calib_floor_ok,
        .high_expert_moe_calib_ok = high_expert_moe_calib_ok,
        .qad_enabled = qad_enabled,
        .qad_ste_latents = qad_ste_latents,
        .required_min = required_min,
    };
    if (!calibrated) {
        report.addReason(.uncalibrated_datafree_ptq);
    } else {
        if (!calib_floor_ok) report.addReason(.short_calib_below_minimum);
        if (large_moe and !high_expert_moe_calib_ok) {
            report.addReason(.large_moe_calib_below_recommended);
        }
        if (!qad_enabled) {
            report.addReason(.ptq_only_no_qad);
        } else if (!qad_ste_latents) {
            report.addReason(.qad_without_ste_latents);
        }
    }
    report.production_conformant = calibrated and
        calib_floor_ok and
        high_expert_moe_calib_ok and
        qad_enabled and
        qad_ste_latents;
    return report;
}

// ---------------------------------------------------------------------------
// calib.py — chat/document preparation
// ---------------------------------------------------------------------------

fn isUnicodeWhitespace(cp: u21) bool {
    return switch (cp) {
        0x09...0x0D, 0x20, 0x85, 0xA0, 0x1680 => true,
        0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000 => true,
        else => false,
    };
}

fn hasNonWhitespace(text: []const u8) bool {
    var i: usize = 0;
    while (i < text.len) {
        const len = std.unicode.utf8ByteSequenceLength(text[i]) catch return true;
        if (i + len > text.len) return true;
        const cp = std.unicode.utf8Decode(text[i .. i + len]) catch return true;
        if (!isUnicodeWhitespace(cp)) return true;
        i += len;
    }
    return false;
}

pub const ChatTurn = struct {
    role: ?[]const u8 = null,
    from: ?[]const u8 = null,
    content: ?[]const u8 = null,
    value: ?[]const u8 = null,
    has_content: bool = false,
};

pub const ChatMessage = struct {
    role: []const u8,
    content: []const u8,
};

pub const RenderChatFn = *const fn (
    ctx: ?*anyopaque,
    allocator: std.mem.Allocator,
    messages: []const ChatMessage,
) anyerror![]u8;

pub const ChatRenderer = struct {
    ctx: ?*anyopaque = null,
    func: RenderChatFn,
};

fn nonempty(s: ?[]const u8) ?[]const u8 {
    const v = s orelse return null;
    return if (v.len == 0) null else v;
}

fn turnRoleRaw(turn: ChatTurn) []const u8 {
    if (nonempty(turn.role)) |r| return r;
    if (nonempty(turn.from)) |r| return r;
    return "user";
}

fn turnContent(turn: ChatTurn) ?[]const u8 {
    if (turn.has_content) return turn.content;
    if (turn.value) |v| return v;
    return turn.content;
}

fn mapShareGptRole(role: []const u8) []const u8 {
    if (std.mem.eql(u8, role, "human")) return "user";
    if (std.mem.eql(u8, role, "gpt")) return "assistant";
    return role;
}

/// Default chat rendering: one `role: content` line per nonempty turn.
/// Returns null when no turn contributes content.
pub fn renderChatDefault(
    allocator: std.mem.Allocator,
    turns: []const ChatTurn,
) !?[]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (turns) |turn| {
        const role = turnRoleRaw(turn);
        const content = turnContent(turn) orelse continue;
        if (content.len == 0) continue;
        if (out.items.len != 0) try out.append(allocator, '\n');
        try out.appendSlice(allocator, role);
        try out.appendSlice(allocator, ": ");
        try out.appendSlice(allocator, content);
    }
    if (out.items.len == 0) {
        out.deinit(allocator);
        return null;
    }
    return try out.toOwnedSlice(allocator);
}

/// Explicit chat-template rendering. Returns null for an empty turn list.
/// The callback must return non-whitespace text.
pub fn renderChatTurns(
    allocator: std.mem.Allocator,
    turns: []const ChatTurn,
    renderer: ChatRenderer,
) !?[]u8 {
    if (turns.len == 0) return null;
    const messages = try allocator.alloc(ChatMessage, turns.len);
    defer allocator.free(messages);
    for (turns, 0..) |turn, i| {
        const role_field_truthy = if (nonempty(turn.role)) |_| true else false;
        var role = turnRoleRaw(turn);
        if (!role_field_truthy) role = mapShareGptRole(role);
        const content = turnContent(turn) orelse
            return error.ChatTemplateRequiresTextOnlyMessages;
        messages[i] = .{ .role = role, .content = content };
    }
    const text = renderer.func(renderer.ctx, allocator, messages) catch |err| return err;
    if (!hasNonWhitespace(text)) {
        allocator.free(text);
        return error.RenderChatMustReturnNonemptyText;
    }
    return text;
}

fn parseChatTurns(
    allocator: std.mem.Allocator,
    turns_val: std.json.Value,
) ![]ChatTurn {
    if (turns_val != .array) return error.ChatTurnsMustBeList;
    const items = turns_val.array.items;
    const turns = try allocator.alloc(ChatTurn, items.len);
    errdefer allocator.free(turns);
    for (items, 0..) |item, i| {
        if (item != .object) return error.InvalidChatTurn;
        const obj = item.object;
        var turn = ChatTurn{};
        if (obj.get("role")) |rv| {
            switch (rv) {
                .string => |s| turn.role = s,
                .null => {},
                else => {
                    if (jsonTruthy(rv)) return error.ChatTemplateRequiresTextOnlyMessages;
                },
            }
        }
        if (obj.get("from")) |fv| {
            switch (fv) {
                .string => |s| turn.from = s,
                .null => {},
                else => {
                    if (jsonTruthy(fv)) return error.ChatTemplateRequiresTextOnlyMessages;
                },
            }
        }
        if (obj.get("content")) |cv| {
            turn.has_content = true;
            switch (cv) {
                .string => |s| turn.content = s,
                .null => {},
                else => {
                    if (jsonTruthy(cv)) return error.ChatTemplateRequiresTextOnlyMessages;
                },
            }
        } else if (obj.get("value")) |vv| {
            switch (vv) {
                .string => |s| turn.value = s,
                .null => {},
                else => {
                    if (jsonTruthy(vv)) return error.ChatTemplateRequiresTextOnlyMessages;
                },
            }
        }
        turns[i] = turn;
    }
    return turns;
}

fn getChatTurns(obj: std.json.ObjectMap) ?std.json.Value {
    if (obj.get("messages")) |v| {
        if (jsonTruthy(v)) return v;
    }
    if (obj.get("conversations")) |v| {
        if (jsonTruthy(v)) return v;
    }
    return null;
}

fn chatFromJsonObject(
    allocator: std.mem.Allocator,
    obj: std.json.ObjectMap,
    renderer: ?ChatRenderer,
) !?[]u8 {
    const turns_val = getChatTurns(obj) orelse return null;
    if (turns_val != .array) return error.ChatTurnsMustBeList;
    if (turns_val.array.items.len == 0) return null;
    const turns = try parseChatTurns(allocator, turns_val);
    defer allocator.free(turns);
    if (renderer) |r| {
        return try renderChatTurns(allocator, turns, r);
    }
    return try renderChatDefault(allocator, turns);
}

/// Convert one parsed JSON record to text, mirroring `_record`:
/// strings pass through, objects prefer `text` then chats; other values yield null.
pub fn recordTextFromJson(
    allocator: std.mem.Allocator,
    record: std.json.Value,
    renderer: ?ChatRenderer,
) !?[]u8 {
    switch (record) {
        .string => |s| return try allocator.dupe(u8, s),
        .object => |obj| {
            if (obj.get("text")) |text_val| {
                if (jsonTruthy(text_val)) {
                    if (text_val != .string) return error.TextRecordMustBeString;
                    return try allocator.dupe(u8, text_val.string);
                }
            }
            return try chatFromJsonObject(allocator, obj, renderer);
        },
        else => return null,
    }
}

/// Suffix of a path component (including the leading dot), or "".
pub fn pathSuffix(path: []const u8) []const u8 {
    const base_start = if (std.mem.lastIndexOfScalar(u8, path, '/')) |i| i + 1 else 0;
    const base = path[base_start..];
    if (base.len == 0) return "";
    const dot = std.mem.lastIndexOfScalar(u8, base, '.') orelse return "";
    if (dot == 0) return "";
    return base[dot..];
}

pub const DocumentVisitorFn = *const fn (
    ctx: ?*anyopaque,
    text: []const u8,
) anyerror!void;

/// Stream prepared documents from one source's text, mirroring `_iter_documents`.
/// `suffix` selects `.jsonl`, `.json`, or plain-text block grouping.
pub fn forEachDocument(
    allocator: std.mem.Allocator,
    suffix: []const u8,
    content: []const u8,
    renderer: ?ChatRenderer,
    ctx: ?*anyopaque,
    visit: DocumentVisitorFn,
) !void {
    if (std.mem.eql(u8, suffix, ".jsonl")) {
        var it = std.mem.splitScalar(u8, content, '\n');
        while (it.next()) |line| {
            if (!hasNonWhitespace(line)) continue;
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
            defer parsed.deinit();
            if (try recordTextFromJson(allocator, parsed.value, renderer)) |text| {
                defer allocator.free(text);
                if (text.len != 0 and hasNonWhitespace(text)) {
                    try visit(ctx, text);
                }
            }
        }
    } else if (std.mem.eql(u8, suffix, ".json")) {
        var parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
        defer parsed.deinit();
        if (parsed.value != .array) return error.JsonSourceMustBeList;
        for (parsed.value.array.items) |record| {
            if (try recordTextFromJson(allocator, record, renderer)) |text| {
                defer allocator.free(text);
                if (text.len != 0 and hasNonWhitespace(text)) {
                    try visit(ctx, text);
                }
            }
        }
    } else {
        var cur = std.ArrayList(u8).empty;
        defer cur.deinit(allocator);
        var it = std.mem.splitSequence(u8, content, "\n\n");
        while (it.next()) |block| {
            if (cur.items.len != 0) try cur.appendSlice(allocator, "\n\n");
            try cur.appendSlice(allocator, block);
            if (cur.items.len >= MIN_DOC_CHARS) {
                if (hasNonWhitespace(cur.items)) try visit(ctx, cur.items);
                cur.clearRetainingCapacity();
            }
        }
        if (cur.items.len != 0 and hasNonWhitespace(cur.items)) {
            try visit(ctx, cur.items);
        }
    }
}

const DocumentCollector = struct {
    allocator: std.mem.Allocator,
    docs: *std.ArrayList([]u8),
};

fn collectDocument(ctx: ?*anyopaque, text: []const u8) anyerror!void {
    const collector: *DocumentCollector = @ptrCast(@alignCast(ctx.?));
    const copy = try collector.allocator.dupe(u8, text);
    errdefer collector.allocator.free(copy);
    try collector.docs.append(collector.allocator, copy);
}

/// Read documents from an in-memory source body.
pub fn readDocumentsFromContent(
    allocator: std.mem.Allocator,
    suffix: []const u8,
    content: []const u8,
    renderer: ?ChatRenderer,
) ![][]u8 {
    var docs = std.ArrayList([]u8).empty;
    errdefer {
        for (docs.items) |doc| allocator.free(doc);
        docs.deinit(allocator);
    }
    var collector = DocumentCollector{ .allocator = allocator, .docs = &docs };
    try forEachDocument(allocator, suffix, content, renderer, &collector, collectDocument);
    return try docs.toOwnedSlice(allocator);
}

/// Decode bytes as UTF-8 while ignoring invalid bytes, matching `errors="ignore"`.
fn readFileUtf8Ignore(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) ![]u8 {
    const raw = try std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        allocator,
        .limited(1 << 31),
    );
    if (std.unicode.utf8ValidateSlice(raw)) return raw;
    var out = std.ArrayList(u8).empty;
    errdefer {
        out.deinit(allocator);
        allocator.free(raw);
    }
    var i: usize = 0;
    while (i < raw.len) {
        const len = std.unicode.utf8ByteSequenceLength(raw[i]) catch {
            i += 1;
            continue;
        };
        if (i + len > raw.len) {
            i += 1;
            continue;
        }
        _ = std.unicode.utf8Decode(raw[i .. i + len]) catch {
            i += 1;
            continue;
        };
        try out.appendSlice(allocator, raw[i .. i + len]);
        i += len;
    }
    allocator.free(raw);
    return try out.toOwnedSlice(allocator);
}

/// Read documents from a source path.
pub fn readDocuments(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    renderer: ?ChatRenderer,
) ![][]u8 {
    const content = try readFileUtf8Ignore(allocator, io, path);
    defer allocator.free(content);
    return readDocumentsFromContent(allocator, pathSuffix(path), content, renderer);
}

pub fn freeDocuments(allocator: std.mem.Allocator, docs: [][]u8) void {
    for (docs) |doc| allocator.free(doc);
    allocator.free(docs);
}

/// Text of one or several `.txt` / `.jsonl` (`text` field) files, concatenated.
pub fn readCalibrationText(
    allocator: std.mem.Allocator,
    io: std.Io,
    paths: []const []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (paths, 0..) |path, pi| {
        if (pi != 0) try out.appendSlice(allocator, "\n\n");
        const raw = try readFileUtf8Ignore(allocator, io, path);
        defer allocator.free(raw);
        if (std.mem.eql(u8, pathSuffix(path), ".jsonl")) {
            var first = true;
            var it = std.mem.splitScalar(u8, raw, '\n');
            while (it.next()) |line| {
                if (!hasNonWhitespace(line)) continue;
                var parsed = try std.json.parseFromSlice(std.json.Value, allocator, line, .{});
                defer parsed.deinit();
                if (parsed.value != .object) return error.InvalidCalibrationText;
                const tv = parsed.value.object.get("text") orelse
                    return error.InvalidCalibrationText;
                if (tv != .string) return error.InvalidCalibrationText;
                if (!first) try out.appendSlice(allocator, "\n\n");
                first = false;
                try out.appendSlice(allocator, tv.string);
            }
        } else {
            try out.appendSlice(allocator, raw);
        }
    }
    return try out.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// calib.py — source parsing and mixed-domain corpus builder
// ---------------------------------------------------------------------------

pub const Source = struct {
    path: []const u8,
    weight: f64,
};

/// Parse `path` or `path:weight`, returning weight 1.0 when no valid suffix
/// weight is present. The returned path slice references `spec`.
pub fn parseSource(spec: []const u8) Source {
    if (std.mem.lastIndexOfScalar(u8, spec, ':')) |colon| {
        const head = spec[0..colon];
        const tail = spec[colon + 1 ..];
        if (std.fmt.parseFloat(f64, tail)) |weight| {
            return .{ .path = head, .weight = weight };
        } else |_| {}
    }
    return .{ .path = spec, .weight = 1.0 };
}

pub const TokenCountFn = *const fn (
    ctx: ?*anyopaque,
    text: []const u8,
) anyerror!usize;

pub const TokenCounter = struct {
    ctx: ?*anyopaque = null,
    func: ?TokenCountFn = null,
};

pub const BuildMixOptions = struct {
    count: TokenCounter = .{},
    holdout_share: f64 = 0.0,
    holdout_tokens: usize = 200_000,
    render_chat: ?ChatRenderer = null,
    tokenizer_id: ?[]const u8 = null,
    chat_template_id: ?[]const u8 = null,
    min_holdout_tokens: usize = 1,
};

pub const PreparationReport = struct {
    chat_format: []const u8,
    token_count: []const u8,
    tokenizer_id: ?[]const u8,
    chat_template_id: ?[]const u8,
};

pub const SourceReport = struct {
    name: []const u8,
    documents: usize = 0,
    used: usize = 0,
    tokens: usize = 0,
    held_out_documents: usize = 0,
    held_out_tokens: usize = 0,
    requested_share: f64 = 0.0,
    token_share: f64 = 0.0,
    held_out_token_share: f64 = 0.0,
};

pub const MixReport = struct {
    sources: []SourceReport,
    tokens_target: usize,
    holdout_tokens_target: usize,
    min_holdout_tokens: usize,
    holdout_share: f64,
    split_method: []const u8,
    preparation: PreparationReport,
    documents: usize,
    unique_documents: usize,
    duplicate_documents: usize,
    cross_source_duplicate_documents: usize,
    reserved_holdout_documents: usize,
    reserved_holdout_share: f64,
    source_count: usize,
    mixed_domain: bool,
    tokens: usize,
    document_tokens: usize,
    calibration_documents: usize,
    calibration_unique_documents: usize,
    held_out_documents: usize,
    held_out_unique_documents: usize,
    held_out_tokens: usize,
    held_out_document_tokens: usize,
    warnings: []const []const u8,
    warning_joined: ?[]const u8,
};

pub const MixResult = struct {
    text: []const u8,
    held_text: []const u8,
    report: MixReport,
    arena: std.heap.ArenaAllocator,

    pub fn deinit(self: *MixResult) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

fn defaultTokenCount(text: []const u8) usize {
    const codepoints = std.unicode.utf8CountCodepoints(text) catch text.len;
    return @max(1, codepoints / CHARS_PER_TOKEN);
}

fn tokenCount(spec: TokenCounter, text: []const u8) !usize {
    if (spec.func) |func| return try func(spec.ctx, text);
    return defaultTokenCount(text);
}

const MixDocCtx = struct {
    doc_allocator: std.mem.Allocator,
    ids: *std.ArrayList(usize),
    identities: *std.StringHashMap(usize),
    documents: *std.ArrayList([]const u8),
    owners: *std.ArrayList([]const u8),
    shared: *std.AutoHashMap(usize, void),
    name: []const u8,
};

fn visitMixDocument(ctx: ?*anyopaque, text: []const u8) anyerror!void {
    const c: *MixDocCtx = @ptrCast(@alignCast(ctx.?));
    if (c.identities.get(text)) |id| {
        if (!std.mem.eql(u8, c.owners.items[id], c.name)) {
            try c.shared.put(id, {});
        }
        try c.ids.append(c.doc_allocator, id);
        return;
    }
    const owned = try c.doc_allocator.dupe(u8, text);
    const id = c.documents.items.len;
    try c.documents.append(c.doc_allocator, owned);
    try c.owners.append(c.doc_allocator, c.name);
    try c.identities.put(owned, id);
    try c.ids.append(c.doc_allocator, id);
}

const DocCounter = struct {
    spec: TokenCounter,
    documents: []const []const u8,
    counts: []usize,
    counted: []bool,

    fn get(self: *DocCounter, id: usize) !usize {
        if (!self.counted[id]) {
            self.counts[id] = try tokenCount(self.spec, self.documents[id]);
            self.counted[id] = true;
        }
        return self.counts[id];
    }
};

const InterleaveResult = struct {
    picked: []usize,
    token_totals: []usize,
    doc_totals: []usize,
};

fn filterIds(
    allocator: std.mem.Allocator,
    ids: []const usize,
    reserved: []const bool,
    want_reserved: bool,
) ![]usize {
    var out = std.ArrayList(usize).empty;
    errdefer out.deinit(allocator);
    for (ids) |id| {
        const is_reserved = reserved.len != 0 and reserved[id];
        if (is_reserved == want_reserved) try out.append(allocator, id);
    }
    return try out.toOwnedSlice(allocator);
}

/// Take whole documents, the source furthest behind its token share first.
fn interleave(
    allocator: std.mem.Allocator,
    source_ids: []const []const usize,
    shares: []const f64,
    target_tokens: usize,
    counter: *DocCounter,
) !InterleaveResult {
    const n = source_ids.len;
    const quota = try allocator.alloc(f64, n);
    const used = try allocator.alloc(usize, n);
    @memset(used, 0);
    const docs = try allocator.alloc(usize, n);
    @memset(docs, 0);
    const live = try allocator.alloc(bool, n);
    const cursor = try allocator.alloc(usize, n);
    @memset(cursor, 0);
    const target_f: f64 = @floatFromInt(target_tokens);
    for (0..n) |k| {
        quota[k] = target_f * shares[k];
        live[k] = quota[k] > 0.0;
    }
    var picked = std.ArrayList(usize).empty;
    errdefer picked.deinit(allocator);
    while (true) {
        var best: ?usize = null;
        var best_ratio: f64 = 0.0;
        for (0..n) |k| {
            if (!live[k]) continue;
            const ratio = @as(f64, @floatFromInt(used[k])) / shares[k];
            if (best == null or ratio < best_ratio) {
                best = k;
                best_ratio = ratio;
            }
        }
        const k = best orelse break;
        if (cursor[k] >= source_ids[k].len) {
            live[k] = false;
            continue;
        }
        const id = source_ids[k][cursor[k]];
        cursor[k] += 1;
        const count = try counter.get(id);
        used[k] += count;
        docs[k] += 1;
        try picked.append(allocator, id);
        if (@as(f64, @floatFromInt(used[k])) >= quota[k]) live[k] = false;
    }
    return .{
        .picked = try picked.toOwnedSlice(allocator),
        .token_totals = used,
        .doc_totals = docs,
    };
}

fn joinDocumentIds(
    allocator: std.mem.Allocator,
    ids: []const usize,
    documents: []const []const u8,
) ![]const u8 {
    var total: usize = 0;
    for (ids, 0..) |id, i| {
        if (i != 0) total += 2;
        total += documents[id].len;
    }
    const buf = try allocator.alloc(u8, total);
    var off: usize = 0;
    for (ids, 0..) |id, i| {
        if (i != 0) {
            buf[off] = '\n';
            buf[off + 1] = '\n';
            off += 2;
        }
        const doc = documents[id];
        @memcpy(buf[off .. off + doc.len], doc);
        off += doc.len;
    }
    return buf;
}

fn countUniqueIds(
    allocator: std.mem.Allocator,
    ids: []const usize,
    universe: usize,
) !usize {
    const seen = try allocator.alloc(bool, universe);
    @memset(seen, false);
    defer allocator.free(seen);
    var count: usize = 0;
    for (ids) |id| {
        if (!seen[id]) {
            seen[id] = true;
            count += 1;
        }
    }
    return count;
}

fn joinStrings(allocator: std.mem.Allocator, separator: []const u8, parts: []const []const u8) ![]u8 {
    var total: usize = 0;
    for (parts, 0..) |part, i| {
        if (i != 0) total += separator.len;
        total += part.len;
    }
    const buf = try allocator.alloc(u8, total);
    var off: usize = 0;
    for (parts, 0..) |part, i| {
        if (i != 0) {
            @memcpy(buf[off .. off + separator.len], separator);
            off += separator.len;
        }
        @memcpy(buf[off .. off + part.len], part);
        off += part.len;
    }
    return buf;
}

const HeldCandidate = struct {
    index: usize,
    digest: [32]u8,
    text: []const u8,
};

fn lessHeldCandidate(_: void, lhs: HeldCandidate, rhs: HeldCandidate) bool {
    const order = std.mem.order(u8, &lhs.digest, &rhs.digest);
    if (order != .eq) return order == .lt;
    return std.mem.order(u8, lhs.text, rhs.text) == .lt;
}

/// Return calibration text, held-out text and their preparation/split report.
///
/// Mirrors `build_mix`:
///  - validates sources, shares, budgets, identities and callbacks before I/O;
///  - normalizes weights by max before summing to avoid overflow;
///  - reserves whole-document identities globally by SHA256 of prepared text;
///  - interleaves each source's documents by share, reporting shortfalls.
pub fn buildMix(
    allocator: std.mem.Allocator,
    io: std.Io,
    sources: []const Source,
    tokens: usize,
    options: BuildMixOptions,
) !MixResult {
    if (sources.len == 0) return error.NoSources;
    for (sources) |src| {
        if (!std.math.isFinite(src.weight) or src.weight <= 0.0) {
            return error.InvalidSourceWeight;
        }
    }
    if (!std.math.isFinite(options.holdout_share) or
        options.holdout_share < 0.0 or options.holdout_share >= 1.0)
    {
        return error.InvalidHoldoutShare;
    }
    if (tokens == 0) return error.TokensMustBePositive;
    if (options.holdout_tokens == 0) return error.HoldoutTokensMustBePositive;
    if (options.min_holdout_tokens == 0) return error.MinHoldoutTokensMustBePositive;
    if (options.holdout_share != 0.0 and
        options.min_holdout_tokens > options.holdout_tokens)
    {
        return error.MinHoldoutExceedsHoldoutTokens;
    }
    if (options.tokenizer_id) |id| {
        if (!hasNonWhitespace(id)) return error.TokenizerIdMustBeNonempty;
    }
    if (options.chat_template_id) |id| {
        if (!hasNonWhitespace(id)) return error.ChatTemplateIdMustBeNonempty;
    }
    if (options.tokenizer_id != null and options.count.func == null) {
        return error.TokenizerIdRequiresTokenCount;
    }
    if (options.render_chat != null) {
        if (options.chat_template_id == null or options.tokenizer_id == null) {
            return error.RenderChatRequiresTokenizerAndTemplate;
        }
    } else if (options.chat_template_id != null) {
        return error.ChatTemplateIdRequiresRenderChat;
    }

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const a = arena.allocator();

    const count_method: []const u8 = if (options.count.func == null)
        "characters/4-estimate"
    else if (options.tokenizer_id != null)
        "tokenizer"
    else
        "callback";
    const chat_format: []const u8 = if (options.render_chat != null)
        "chat-template"
    else
        "role-content";

    // Normalize before summing so large finite weights cannot overflow.
    var scale: f64 = 0.0;
    for (sources) |src| scale = @max(scale, src.weight);
    var weight_sum: f64 = 0.0;
    const shares = try a.alloc(f64, sources.len);
    const normalized = try a.alloc(f64, sources.len);
    for (sources, 0..) |src, i| {
        normalized[i] = src.weight / scale;
        weight_sum += normalized[i];
    }
    for (normalized, 0..) |w, i| shares[i] = w / weight_sum;

    var documents = std.ArrayList([]const u8).empty;
    var owners = std.ArrayList([]const u8).empty;
    var identities = std.StringHashMap(usize).init(a);
    var shared = std.AutoHashMap(usize, void).init(a);
    const by_source = try a.alloc(std.ArrayList(usize), sources.len);
    for (by_source) |*list| list.* = std.ArrayList(usize).empty;

    var source_reports = std.ArrayList(SourceReport).empty;
    var source_report_map = std.StringHashMap(usize).init(a);
    const source_entry = try a.alloc(usize, sources.len);

    for (sources, 0..) |src, k| {
        const content = try readFileUtf8Ignore(allocator, io, src.path);
        defer allocator.free(content);
        var ctx = MixDocCtx{
            .doc_allocator = a,
            .ids = &by_source[k],
            .identities = &identities,
            .documents = &documents,
            .owners = &owners,
            .shared = &shared,
            .name = src.path,
        };
        try forEachDocument(
            allocator,
            pathSuffix(src.path),
            content,
            options.render_chat,
            &ctx,
            visitMixDocument,
        );
        const ids = by_source[k].items;
        if (ids.len == 0) return error.NoDocuments;
        if (source_report_map.get(src.path)) |ri| {
            source_entry[k] = ri;
            source_reports.items[ri].documents += ids.len;
            source_reports.items[ri].requested_share += shares[k];
        } else {
            const ri = source_reports.items.len;
            const owned_name = try a.dupe(u8, src.path);
            try source_reports.append(a, .{
                .name = owned_name,
                .documents = ids.len,
                .requested_share = shares[k],
            });
            try source_report_map.put(owned_name, ri);
            source_entry[k] = ri;
        }
    }

    var total_documents: usize = 0;
    for (by_source) |list| total_documents += list.items.len;
    const unique_documents = documents.items.len;

    const reserved = try a.alloc(bool, unique_documents);
    @memset(reserved, false);
    var reserved_count: usize = 0;
    if (options.holdout_share != 0.0) {
        if (unique_documents < 2) return error.HoldoutNeedsAtLeastTwoUniqueDocuments;
        const held_cap: f64 = @floatFromInt(unique_documents - 1);
        const raw_held = @min(
            held_cap,
            @floor(@as(f64, @floatFromInt(unique_documents)) * options.holdout_share),
        );
        const floored: usize = @intFromFloat(raw_held);
        var n_held = @max(@as(usize, 1), floored);
        if (n_held > unique_documents - 1) n_held = unique_documents - 1;
        const order = try a.alloc(HeldCandidate, unique_documents);
        for (0..unique_documents) |i| {
            var digest: [32]u8 = undefined;
            std.crypto.hash.sha2.Sha256.hash(documents.items[i], &digest, .{});
            order[i] = .{ .index = i, .digest = digest, .text = documents.items[i] };
        }
        std.mem.sort(HeldCandidate, order, {}, lessHeldCandidate);
        for (order[0..n_held]) |cand| reserved[cand.index] = true;
        reserved_count = n_held;
    }
    const reserved_share: f64 = if (unique_documents != 0)
        @as(f64, @floatFromInt(reserved_count)) / @as(f64, @floatFromInt(unique_documents))
    else
        0.0;

    const filtered_cal = try a.alloc([]usize, sources.len);
    const filtered_held = try a.alloc([]usize, sources.len);
    for (0..sources.len) |k| {
        filtered_cal[k] = try filterIds(a, by_source[k].items, reserved, false);
        filtered_held[k] = try filterIds(a, by_source[k].items, reserved, true);
    }

    const doc_counts = try a.alloc(usize, unique_documents);
    @memset(doc_counts, 0);
    const doc_counted = try a.alloc(bool, unique_documents);
    @memset(doc_counted, false);
    var counter = DocCounter{
        .spec = options.count,
        .documents = documents.items,
        .counts = doc_counts,
        .counted = doc_counted,
    };

    const cal = try interleave(a, filtered_cal, shares, tokens, &counter);
    const held = if (options.holdout_share != 0.0)
        try interleave(a, filtered_held, shares, options.holdout_tokens, &counter)
    else
        InterleaveResult{
            .picked = try a.alloc(usize, 0),
            .token_totals = try a.alloc(usize, sources.len),
            .doc_totals = try a.alloc(usize, sources.len),
        };
    if (options.holdout_share == 0.0) {
        @memset(held.token_totals, 0);
        @memset(held.doc_totals, 0);
    }

    const text = try joinDocumentIds(a, cal.picked, documents.items);
    const held_text = try joinDocumentIds(a, held.picked, documents.items);
    const got: usize = if (text.len != 0) try tokenCount(options.count, text) else 0;
    const held_got: usize = if (held_text.len != 0)
        try tokenCount(options.count, held_text)
    else
        0;

    if (got == 0) return error.NoUsableCalibrationTokens;
    if (options.holdout_share != 0.0 and
        (held.picked.len == 0 or held_got < options.min_holdout_tokens))
    {
        return error.HoldoutBelowMinimumTokens;
    }

    var document_tokens: usize = 0;
    for (cal.token_totals) |v| document_tokens += v;
    var held_document_tokens: usize = 0;
    for (held.token_totals) |v| held_document_tokens += v;

    for (0..sources.len) |k| {
        const ri = source_entry[k];
        source_reports.items[ri].used += cal.doc_totals[k];
        source_reports.items[ri].tokens += cal.token_totals[k];
        source_reports.items[ri].held_out_documents += held.doc_totals[k];
        source_reports.items[ri].held_out_tokens += held.token_totals[k];
    }
    for (source_reports.items) |*sr| {
        sr.token_share = if (document_tokens != 0)
            @as(f64, @floatFromInt(sr.tokens)) / @as(f64, @floatFromInt(document_tokens))
        else
            0.0;
        sr.held_out_token_share = if (held_document_tokens != 0)
            @as(f64, @floatFromInt(sr.held_out_tokens)) /
                @as(f64, @floatFromInt(held_document_tokens))
        else
            0.0;
    }

    var warnings = std.ArrayList([]const u8).empty;
    if (@as(f64, @floatFromInt(got)) < 0.95 * @as(f64, @floatFromInt(tokens))) {
        try warnings.append(a, try std.fmt.allocPrint(
            a,
            "the sources hold {d} tokens, fewer than the {d} requested",
            .{ got, tokens },
        ));
    }
    if (options.holdout_share != 0.0 and held_got < options.holdout_tokens) {
        try warnings.append(a, try std.fmt.allocPrint(
            a,
            "holdout has {d} tokens ({s}), fewer than the {d} requested; add distinct source documents, increase holdout_share, or lower holdout_tokens to your evaluation requirement",
            .{ held_got, count_method, options.holdout_tokens },
        ));
    }
    const warnings_slice = try warnings.toOwnedSlice(a);
    const warning_joined: ?[]const u8 = if (warnings_slice.len != 0)
        try joinStrings(a, "; ", warnings_slice)
    else
        null;
    const source_count = source_reports.items.len;
    const mixed_domain = source_count >= 2;

    const tokenizer_id_copy: ?[]const u8 = if (options.tokenizer_id) |id|
        try a.dupe(u8, id)
    else
        null;
    const chat_template_id_copy: ?[]const u8 = if (options.chat_template_id) |id|
        try a.dupe(u8, id)
    else
        null;

    const report = MixReport{
        .sources = try source_reports.toOwnedSlice(a),
        .tokens_target = tokens,
        .holdout_tokens_target = if (options.holdout_share != 0.0) options.holdout_tokens else 0,
        .min_holdout_tokens = if (options.holdout_share != 0.0) options.min_holdout_tokens else 0,
        .holdout_share = options.holdout_share,
        .split_method = if (options.holdout_share != 0.0)
            "sha256-exact-text-v1"
        else
            "none",
        .preparation = .{
            .chat_format = chat_format,
            .token_count = count_method,
            .tokenizer_id = tokenizer_id_copy,
            .chat_template_id = chat_template_id_copy,
        },
        .documents = total_documents,
        .unique_documents = unique_documents,
        .duplicate_documents = total_documents - unique_documents,
        .cross_source_duplicate_documents = shared.count(),
        .reserved_holdout_documents = reserved_count,
        .reserved_holdout_share = reserved_share,
        .source_count = source_count,
        .mixed_domain = mixed_domain,
        .tokens = got,
        .document_tokens = document_tokens,
        .calibration_documents = cal.picked.len,
        .calibration_unique_documents = try countUniqueIds(a, cal.picked, unique_documents),
        .held_out_documents = held.picked.len,
        .held_out_unique_documents = try countUniqueIds(a, held.picked, unique_documents),
        .held_out_tokens = held_got,
        .held_out_document_tokens = held_document_tokens,
        .warnings = warnings_slice,
        .warning_joined = warning_joined,
    };

    return .{
        .text = text,
        .held_text = held_text,
        .report = report,
        .arena = arena,
    };
}

// ---------------------------------------------------------------------------
// sensitivity.py — placement, per-layer scoring, tensor filtering
// ---------------------------------------------------------------------------

pub const FIT_FRACTION: f64 = 0.6;
pub const SHARD_FRACTION: f64 = 0.8;
pub const HOST_FIT_FRACTION: f64 = 0.9;
pub const REF_CANDIDATE_BITS: usize = 2;
pub const REF_CANDIDATE_BLOCK: usize = 32;
pub const REF_ON_DEVICE_BYTES: u64 = 4 << 30;
pub const TILE_H_V6: usize = 16;
pub const DEFAULT_ROT_IN: usize = 128;

fn isWordByte(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c >= 0x80;
}

/// Extract the decoder layer index from a parameter name, matching
/// `_layer_index`: `\blayers\.(\d+)\.`, or 0 when absent.
pub fn layerIndex(name: []const u8) usize {
    const needle = "layers.";
    var search_from: usize = 0;
    while (std.mem.indexOfPos(u8, name, search_from, needle)) |pos| {
        search_from = pos + 1;
        const boundary_before = pos == 0 or !isWordByte(name[pos - 1]);
        if (!boundary_before) continue;
        var digit_pos = pos + needle.len;
        const digit_start = digit_pos;
        while (digit_pos < name.len and std.ascii.isDigit(name[digit_pos])) : (digit_pos += 1) {}
        if (digit_pos == digit_start) continue;
        if (digit_pos >= name.len or name[digit_pos] != '.') continue;
        const digits = name[digit_start..digit_pos];
        var value: usize = 0;
        for (digits) |d| {
            value = std.math.mul(usize, value, 10) catch
                return std.math.maxInt(usize);
            value = std.math.add(usize, value, d - '0') catch
                return std.math.maxInt(usize);
        }
        return value;
    }
    return 0;
}

/// Whether the model fits on one device or split over `n_devices`.
pub fn probeFits(weight_bytes: u64, device_bytes: u64, n_devices: usize) bool {
    const weight: f64 = @floatFromInt(weight_bytes);
    const device: f64 = @floatFromInt(device_bytes);
    if (weight <= FIT_FRACTION * device) return true;
    if (n_devices == 0) return false;
    return weight / @as(f64, @floatFromInt(n_devices)) <= SHARD_FRACTION * device;
}

pub const Placement = enum {
    single,
    shard,
    host_shard,
};

/// Choose `single`, `shard`, or `host_shard` placement.
pub fn planPlacement(
    weight_bytes: u64,
    device_bytes: u64,
    n_devices: usize,
    host_bytes: u64,
) !Placement {
    const weight: f64 = @floatFromInt(weight_bytes);
    const device: f64 = @floatFromInt(device_bytes);
    if (weight <= FIT_FRACTION * device) return .single;
    if (probeFits(weight_bytes, device_bytes, n_devices)) return .shard;
    if (host_bytes != 0 and
        weight <= HOST_FIT_FRACTION * @as(f64, @floatFromInt(host_bytes)))
    {
        return .host_shard;
    }
    return error.ModelDoesNotFit;
}

pub const LayerRange = struct {
    start: usize,
    end: usize,
};

/// Contiguous layer slice `[layers*k/n, layers*(k+1)/n)` for device `k`.
pub fn shardLayerRange(
    layers: usize,
    device_index: usize,
    n_devices: usize,
) !LayerRange {
    if (n_devices == 0 or device_index >= n_devices) return error.InvalidDeviceIndex;
    const start_num = @as(u128, layers) * @as(u128, device_index);
    const end_num = @as(u128, layers) * @as(u128, device_index + 1);
    const start: usize = @intCast(start_num / @as(u128, n_devices));
    const end: usize = @intCast(end_num / @as(u128, n_devices));
    return .{ .start = start, .end = end };
}

/// Ratio converting stored checkpoint bytes to float32 bytes.
pub fn dtypeScale(dtype_name: []const u8) u64 {
    if (std.ascii.eqlIgnoreCase(dtype_name, "float32") or
        std.ascii.eqlIgnoreCase(dtype_name, "fp32"))
    {
        return 1;
    }
    return 2;
}

pub fn fp32WeightBytesFromTotal(dtype_name: []const u8, storage_bytes: u64) u64 {
    return storage_bytes * dtypeScale(dtype_name);
}

fn configDtypeName(obj: std.json.ObjectMap) []const u8 {
    if (obj.get("torch_dtype")) |v| {
        if (jsonTruthy(v)) {
            return if (v == .string) v.string else "";
        }
    }
    if (obj.get("dtype")) |v| {
        if (jsonTruthy(v)) {
            return if (v == .string) v.string else "";
        }
    }
    return "bfloat16";
}

/// Model weight bytes in float32, estimated from config and checkpoint shards.
pub fn fp32WeightBytes(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_dir: []const u8,
) !u64 {
    const config_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{src_dir});
    defer allocator.free(config_path);
    const raw = try readFileUtf8Ignore(allocator, io, config_path);
    defer allocator.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, raw, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfig;
    const dtype_name = configDtypeName(parsed.value.object);

    var dir = try std.Io.Dir.cwd().openDir(io, src_dir, .{ .iterate = true });
    defer dir.close(io);

    var safetensors_total: u64 = 0;
    var bin_total: u64 = 0;
    var has_safetensors = false;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .directory) continue;
        const is_st = std.mem.endsWith(u8, entry.name, ".safetensors");
        const is_bin = std.mem.endsWith(u8, entry.name, ".bin");
        if (!is_st and !is_bin) continue;
        const file = dir.openFile(io, entry.name, .{}) catch continue;
        defer file.close(io);
        const size = file.length(io) catch continue;
        if (is_st) {
            has_safetensors = true;
            safetensors_total += size;
        } else {
            bin_total += size;
        }
    }
    const storage_bytes = if (has_safetensors) safetensors_total else bin_total;
    return fp32WeightBytesFromTotal(dtype_name, storage_bytes);
}

/// Host total memory in bytes.
pub fn hostMemBytes() !u64 {
    return std.process.totalSystemMemory();
}

// ---------------------------------------------------------------------------
// sensitivity scoring (probe reduction) and tensor filtering
// ---------------------------------------------------------------------------

pub const SensitivityMember = struct {
    name: []const u8,
    weight: f64,
};

pub const SensitivityUnit = struct {
    members: []const SensitivityMember,
    dkl: f64,
    rel_err: f64,
};

pub const TensorSensitivity = struct {
    name: []const u8,
    score: f64,
};

fn containsName(names: []const []const u8, name: []const u8) bool {
    for (names) |candidate| {
        if (std.mem.eql(u8, candidate, name)) return true;
    }
    return false;
}

/// Keep only members whose checkpoint tensor is present for probing, mirroring
/// `members = [(n, w) for n, w in unit if n in params]`.
pub fn filterProbeMembers(
    allocator: std.mem.Allocator,
    members: []const SensitivityMember,
    params: []const []const u8,
) ![]SensitivityMember {
    var out = std.ArrayList(SensitivityMember).empty;
    errdefer out.deinit(allocator);
    for (members) |member| {
        if (containsName(params, member.name)) try out.append(allocator, member);
    }
    return try out.toOwnedSlice(allocator);
}

/// First decoder layer touched by a unit, mirroring
/// `min((_layer_index(n) for n, _ in members), default=0)`.
pub fn unitFirstLayer(members: []const SensitivityMember) usize {
    if (members.len == 0) return 0;
    var first = layerIndex(members[0].name);
    for (members[1..]) |member| {
        first = @min(first, layerIndex(member.name));
    }
    return first;
}

fn lessF64(_: void, lhs: f64, rhs: f64) bool {
    return lhs < rhs;
}

/// Normalize raw unit sensitivities `dKL / max(rel_err, 1e-12)` to median 1
/// with a floor, preserving member routing weights. All-zero probes return
/// neutral unit weights (`weight`), as required by the zero-signal fix.
pub fn normalizeSensitivityScores(
    allocator: std.mem.Allocator,
    raw_units: []const SensitivityUnit,
    floor: f64,
) ![]TensorSensitivity {
    var active = std.ArrayList(usize).empty;
    defer active.deinit(allocator);
    var s_units = std.ArrayList(f64).empty;
    defer s_units.deinit(allocator);
    for (raw_units, 0..) |unit, i| {
        if (unit.members.len == 0) continue;
        try active.append(allocator, i);
        try s_units.append(allocator, unit.dkl / @max(unit.rel_err, 1e-12));
    }
    const vals = try allocator.alloc(f64, s_units.items.len);
    defer allocator.free(vals);
    @memcpy(vals, s_units.items);
    std.mem.sort(f64, vals, {}, lessF64);
    var med: f64 = if (vals.len != 0) vals[vals.len / 2] else 1.0;
    var positive_vals: usize = vals.len;
    if (med == 0.0) {
        var write: usize = 0;
        for (vals) |v| {
            if (v > 0.0) {
                vals[write] = v;
                write += 1;
            }
        }
        positive_vals = write;
        med = if (positive_vals != 0) vals[positive_vals / 2] else 1.0;
    }

    var out = std.ArrayList(TensorSensitivity).empty;
    errdefer out.deinit(allocator);
    var index = std.StringHashMap(usize).init(allocator);
    defer index.deinit();

    for (active.items, 0..) |unit_idx, ai| {
        const unit = raw_units[unit_idx];
        const su = s_units.items[ai];
        const unit_score = if (positive_vals != 0) @max(su / med, floor) else 1.0;
        for (unit.members) |member| {
            const score = unit_score * member.weight;
            if (index.get(member.name)) |existing| {
                out.items[existing].score = score;
            } else {
                const out_idx = out.items.len;
                try out.append(allocator, .{ .name = member.name, .score = score });
                try index.put(member.name, out_idx);
            }
        }
    }
    return try out.toOwnedSlice(allocator);
}

const RankedScore = struct {
    item: TensorSensitivity,
    order: usize,
};

fn lessRankedScore(_: void, lhs: RankedScore, rhs: RankedScore) bool {
    if (lhs.item.score != rhs.item.score) return lhs.item.score > rhs.item.score;
    return lhs.order < rhs.order;
}

/// Order tensors by descending sensitivity (stable for ties), matching the
/// top-tensor ordering used by allocation rules such as `force_int8`.
pub fn rankSensitivityDescending(
    allocator: std.mem.Allocator,
    scores: []const TensorSensitivity,
) ![]TensorSensitivity {
    const tmp = try allocator.alloc(RankedScore, scores.len);
    defer allocator.free(tmp);
    for (scores, 0..) |score, i| tmp[i] = .{ .item = score, .order = i };
    std.mem.sort(RankedScore, tmp, {}, lessRankedScore);
    const out = try allocator.alloc(TensorSensitivity, scores.len);
    for (tmp, 0..) |entry, i| out[i] = entry.item;
    return out;
}

/// A tensor is probeable when it exists in the tensor tables and is 2-D
/// (`if ckpt in tables and p.ndim == 2`).
pub fn isProbeTensorEligible(in_tables: bool, ndim: usize) bool {
    return in_tables and ndim == 2;
}

pub const NamePredicate = struct {
    ctx: ?*anyopaque = null,
    func: *const fn (ctx: ?*anyopaque, name: []const u8) bool,

    pub fn matches(self: NamePredicate, name: []const u8) bool {
        return self.func(self.ctx, name);
    }
};

pub const TensorMeta = struct {
    name: []const u8,
    rank: usize = 2,
    rows: usize = 0,
    cols: usize = 0,
    is_floating: bool = true,
};

/// Structural eligibility from `checkpoint.is_eligible`:
/// 2-D floating `.weight` with `K % 128 == 0` and include/exclude matches.
pub fn isEligibleTensor(
    meta: TensorMeta,
    include: ?NamePredicate,
    exclude: ?NamePredicate,
) bool {
    if (meta.rank != 2) return false;
    if (!std.mem.endsWith(u8, meta.name, ".weight")) return false;
    if (!meta.is_floating) return false;
    if (meta.cols % 128 != 0) return false;
    if (include) |pred| {
        if (!pred.matches(meta.name)) return false;
    }
    if (exclude) |pred| {
        if (pred.matches(meta.name)) return false;
    }
    return true;
}

pub const V6EligibilityOptions = struct {
    include: ?NamePredicate = null,
    exclude: ?NamePredicate = null,
    hard_exclude: ?NamePredicate = null,
    plain6_include: ?NamePredicate = null,
    tier6_include: ?NamePredicate = null,
    plain8_include: ?NamePredicate = null,
    row_table_include: ?NamePredicate = null,
    rot_in: usize = DEFAULT_ROT_IN,
};

/// HI2 v6.2 linear eligibility from `export_v6.is_eligible_v6`:
/// rows % 16 == 0 (nonempty), cols % rot_in == 0, with hard-exclude and tier
/// override predicates. Pattern matching stays an injected predicate.
pub fn isEligibleV6Tensor(
    meta: TensorMeta,
    options: V6EligibilityOptions,
) bool {
    if (meta.rank != 2) return false;
    if (!std.mem.endsWith(u8, meta.name, ".weight")) return false;
    if (!meta.is_floating) return false;
    if (meta.cols == 0 or options.rot_in == 0) return false;
    if ((meta.cols % options.rot_in) != 0) return false;
    if (meta.rows < TILE_H_V6 or (meta.rows % TILE_H_V6) != 0) return false;
    if (options.row_table_include) |pred| {
        if (pred.matches(meta.name)) return false;
    }
    if (options.hard_exclude) |pred| {
        if (pred.matches(meta.name)) return false;
    }
    if (options.include) |pred| {
        if (!pred.matches(meta.name)) return false;
    }
    if (options.plain8_include) |pred| {
        if (pred.matches(meta.name)) return true;
    }
    if (options.tier6_include) |pred| {
        if (pred.matches(meta.name)) return true;
    }
    if (options.plain6_include) |pred| {
        if (pred.matches(meta.name)) return true;
    }
    if (options.exclude) |pred| {
        return !pred.matches(meta.name);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn lenTokenCount(_: ?*anyopaque, text: []const u8) anyerror!usize {
    return text.len;
}

fn tagRenderer(
    _: ?*anyopaque,
    allocator: std.mem.Allocator,
    messages: []const ChatMessage,
) anyerror![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    for (messages) |message| {
        try out.appendSlice(allocator, "<");
        try out.appendSlice(allocator, message.role);
        try out.appendSlice(allocator, ">");
        try out.appendSlice(allocator, message.content);
        try out.appendSlice(allocator, "</");
        try out.appendSlice(allocator, message.role);
        try out.appendSlice(allocator, ">");
    }
    return try out.toOwnedSlice(allocator);
}

fn containsPredicate(ctx: ?*anyopaque, name: []const u8) bool {
    const needle: *const []const u8 = @ptrCast(@alignCast(ctx.?));
    return std.mem.indexOf(u8, name, needle.*) != null;
}

fn expectUpperProductIsIdentity(
    factor: *const InverseFactor,
    target: []const f64,
    rows_cols: usize,
) !void {
    const u = factor.view();
    var hinv: [16]f64 = @splat(0.0);
    const n = rows_cols * rows_cols;
    std.debug.assert(n <= hinv.len);
    for (0..rows_cols) |i| {
        for (0..rows_cols) |j| {
            var sum: f64 = 0.0;
            for (0..rows_cols) |t| sum += u.at(t, i) * u.at(t, j);
            hinv[i * rows_cols + j] = sum;
        }
    }
    for (0..rows_cols) |i| {
        for (0..rows_cols) |j| {
            var sum: f64 = 0.0;
            for (0..rows_cols) |t| {
                sum += hinv[i * rows_cols + t] * target[t * rows_cols + j];
            }
            const want: f64 = if (i == j) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(want, sum, 1e-10);
        }
    }
}

test "2x2 Hessian inverse factor" {
    const allocator = std.testing.allocator;
    const h = [_]f64{ 4.0, 1.0, 1.0, 3.0 };
    const view = try MatrixView.init(h[0..], 2, 2);
    var factor = try inverseFactor(allocator, view, 0.0);
    defer factor.deinit(allocator);

    try std.testing.expectEqual(@as(f64, 0.0), factor.at(1, 0));
    const u = factor.view();
    var hinv: [4]f64 = @splat(0.0);
    for (0..2) |i| {
        for (0..2) |j| {
            var sum: f64 = 0.0;
            for (0..2) |t| sum += u.at(t, i) * u.at(t, j);
            hinv[i * 2 + j] = sum;
        }
    }
    try std.testing.expectApproxEqAbs(3.0 / 11.0, hinv[0], 1e-12);
    try std.testing.expectApproxEqAbs(-1.0 / 11.0, hinv[1], 1e-12);
    try std.testing.expectApproxEqAbs(-1.0 / 11.0, hinv[2], 1e-12);
    try std.testing.expectApproxEqAbs(4.0 / 11.0, hinv[3], 1e-12);
    try expectUpperProductIsIdentity(&factor, &h, 2);
}

test "damping and damping ladder" {
    const allocator = std.testing.allocator;
    const h = [_]f64{ 4.0, 0.0, 0.0, 1.0 };
    const damp: f64 = 0.1;
    const mean = 2.5;
    const d = damp * mean;
    const damped = [_]f64{ 4.0 + d, 0.0, 0.0, 1.0 + d };
    var factor = try inverseFactorSlice(allocator, h[0..], 2, damp);
    defer factor.deinit(allocator);
    try expectUpperProductIsIdentity(&factor, &damped, 2);

    // Singular Hessian survives with the minimum diagonal clamp.
    const singular = [_]f64{ 1.0, 0.0, 0.0, 0.0 };
    var singular_factor = try inverseFactorSlice(allocator, singular[0..], 2, 0.01);
    defer singular_factor.deinit(allocator);
    for (singular_factor.upper) |v| try std.testing.expect(std.math.isFinite(v));
    const singular_d = 0.01 * 0.5;
    const singular_damped = [_]f64{ 1.0 + singular_d, 0.0, 0.0, singular_d };
    try expectUpperProductIsIdentity(&singular_factor, &singular_damped, 2);

    // Attempt 0 fails (negative pivot), attempt 1 raises damping tenfold.
    const difficult = [_]f64{ 1.0, 0.0, 0.0, -0.01 };
    const difficult_mean = (1.0 - 0.01) / 2.0;
    const difficult_d = 0.01 * difficult_mean * 10.0;
    const difficult_damped = [_]f64{
        1.0 + difficult_d,
        0.0,
        0.0,
        -0.01 + difficult_d,
    };
    var difficult_factor = try inverseFactorSlice(
        allocator,
        difficult[0..],
        2,
        0.01,
    );
    defer difficult_factor.deinit(allocator);
    try expectUpperProductIsIdentity(&difficult_factor, &difficult_damped, 2);

    const indefinite = [_]f64{ 1.0, 0.0, 0.0, -2.0 };
    try std.testing.expectError(
        error.HessianNotFactorisable,
        inverseFactorSlice(allocator, indefinite[0..], 2, 0.01),
    );
}

test "HessianStats chunked accumulation and merge" {
    const allocator = std.testing.allocator;
    var hs = try HessianStats.init(allocator, 2);
    defer hs.deinit(allocator);
    const x = [_]f32{ 1, 2, 3, 4, 5, 6 };
    try hs.updateF32(x[0..], 3, 2);
    try std.testing.expectEqual(@as(usize, 3), hs.n);
    try std.testing.expectApproxEqAbs(@as(f64, 35.0), hs.sum[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 44.0), hs.sum[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 44.0), hs.sum[2], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 56.0), hs.sum[3], 1e-12);

    var mean: [4]f64 = @splat(0.0);
    try hs.meanInto(mean[0..]);
    try std.testing.expectApproxEqAbs(35.0 / 3.0, mean[0], 1e-12);

    var other = try HessianStats.init(allocator, 2);
    defer other.deinit(allocator);
    try other.updateF16(&[_]f16{ 7, 8 }, 1, 4096);
    try hs.merge(&other);
    try std.testing.expectEqual(@as(usize, 4), hs.n);
    try std.testing.expectApproxEqAbs(@as(f64, 84.0), hs.sum[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), hs.sum[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 120.0), hs.sum[3], 1e-12);

    try std.testing.expectEqual(@as(f64, 1.0), safeStep(0.0));
    try std.testing.expectEqual(@as(f64, 0.25), safeStep(0.25));
}

test "sensitivity normalization ordering and zero-signal handling" {
    const allocator = std.testing.allocator;
    const m0 = [_]SensitivityMember{.{ .name = "a", .weight = 1.0 }};
    const m1 = [_]SensitivityMember{.{ .name = "b", .weight = 1.0 }};
    const m2 = [_]SensitivityMember{.{ .name = "c", .weight = 1.0 }};
    const units = [_]SensitivityUnit{
        .{ .members = m0[0..], .dkl = 10.0, .rel_err = 10.0 },
        .{ .members = m1[0..], .dkl = 20.0, .rel_err = 10.0 },
        .{ .members = m2[0..], .dkl = 40.0, .rel_err = 10.0 },
    };
    const scores = try normalizeSensitivityScores(allocator, units[0..], 0.05);
    defer allocator.free(scores);
    try std.testing.expectEqual(@as(usize, 3), scores.len);
    try std.testing.expectApproxEqAbs(0.5, scores[0].score, 1e-12);
    try std.testing.expectApproxEqAbs(1.0, scores[1].score, 1e-12);
    try std.testing.expectApproxEqAbs(2.0, scores[2].score, 1e-12);
    try std.testing.expect(scores[0].score < scores[1].score);
    try std.testing.expect(scores[1].score < scores[2].score);

    const ranked = try rankSensitivityDescending(allocator, scores);
    defer allocator.free(ranked);
    try std.testing.expectEqualStrings("c", ranked[0].name);
    try std.testing.expectEqualStrings("b", ranked[1].name);
    try std.testing.expectEqualStrings("a", ranked[2].name);

    // A zero median falls back to the upper median of positive effects.
    const zm0 = [_]SensitivityMember{.{ .name = "z0", .weight = 1.0 }};
    const zm1 = [_]SensitivityMember{.{ .name = "z1", .weight = 1.0 }};
    const zm2 = [_]SensitivityMember{.{ .name = "z2", .weight = 1.0 }};
    const zm3 = [_]SensitivityMember{.{ .name = "lower", .weight = 1.0 }};
    const zm4 = [_]SensitivityMember{.{ .name = "upper", .weight = 1.0 }};
    const zero_median_units = [_]SensitivityUnit{
        .{ .members = zm0[0..], .dkl = 0.0, .rel_err = 1.0 },
        .{ .members = zm1[0..], .dkl = 0.0, .rel_err = 1.0 },
        .{ .members = zm2[0..], .dkl = 0.0, .rel_err = 1.0 },
        .{ .members = zm3[0..], .dkl = 1.0, .rel_err = 1.0 },
        .{ .members = zm4[0..], .dkl = 3.0, .rel_err = 1.0 },
    };
    const zscores = try normalizeSensitivityScores(
        allocator,
        zero_median_units[0..],
        0.1,
    );
    defer allocator.free(zscores);
    try std.testing.expectApproxEqAbs(0.1, zscores[0].score, 1e-12);
    try std.testing.expectApproxEqAbs(0.1, zscores[1].score, 1e-12);
    try std.testing.expectApproxEqAbs(0.1, zscores[2].score, 1e-12);
    try std.testing.expect(zscores[3].score > 0.1);
    try std.testing.expect(zscores[3].score < 1.0);
    try std.testing.expectApproxEqAbs(1.0, zscores[4].score, 1e-12);

    // All-zero probes keep neutral unit weights (routing shares intact).
    const grouped = [_]SensitivityMember{
        .{ .name = "expert.0", .weight = 0.25 },
        .{ .name = "expert.1", .weight = 0.75 },
    };
    const zero_units = [_]SensitivityUnit{
        .{ .members = grouped[0..], .dkl = 0.0, .rel_err = 1.0 },
    };
    const neutral = try normalizeSensitivityScores(allocator, zero_units[0..], 0.2);
    defer allocator.free(neutral);
    try std.testing.expectApproxEqAbs(0.25, neutral[0].score, 1e-12);
    try std.testing.expectApproxEqAbs(0.75, neutral[1].score, 1e-12);
}

test "sensitivity layer index, placement, and tensor filtering" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 12), layerIndex("model.layers.12.self_attn.q_proj"));
    try std.testing.expectEqual(@as(usize, 0), layerIndex("lm_head"));
    try std.testing.expectEqual(@as(usize, 0), layerIndex("xlayers.5.foo"));
    try std.testing.expectEqual(@as(usize, 0), layerIndex("layers.12"));
    try std.testing.expectEqual(@as(usize, 104), layerIndex("model.layers.104.mlp.down_proj"));

    try std.testing.expect(probeFits(400, 1000, 1));
    try std.testing.expect(probeFits(700, 1000, 2));
    try std.testing.expect(!probeFits(1800, 1000, 2));
    try std.testing.expectEqual(Placement.single, try planPlacement(400, 1000, 1, 0));
    try std.testing.expectEqual(Placement.shard, try planPlacement(700, 1000, 2, 0));
    try std.testing.expectEqual(
        Placement.host_shard,
        try planPlacement(1800, 1000, 2, 4000),
    );
    try std.testing.expectError(
        error.ModelDoesNotFit,
        planPlacement(5000, 1000, 2, 1000),
    );

    try std.testing.expectEqual(@as(u64, 1), dtypeScale("float32"));
    try std.testing.expectEqual(@as(u64, 2), dtypeScale("bfloat16"));
    try std.testing.expectEqual(
        LayerRange{ .start = 0, .end = 3 },
        try shardLayerRange(10, 0, 3),
    );
    try std.testing.expectEqual(
        LayerRange{ .start = 6, .end = 10 },
        try shardLayerRange(10, 2, 3),
    );

    const members = [_]SensitivityMember{
        .{ .name = "model.layers.4.a.weight", .weight = 1.0 },
        .{ .name = "model.layers.2.b.weight", .weight = 0.5 },
        .{ .name = "model.layers.6.c.weight", .weight = 1.0 },
    };
    const params = [_][]const u8{ "model.layers.4.a.weight", "model.layers.6.c.weight" };
    const kept = try filterProbeMembers(allocator, members[0..], params[0..]);
    defer allocator.free(kept);
    try std.testing.expectEqual(@as(usize, 2), kept.len);
    try std.testing.expectEqualStrings("model.layers.4.a.weight", kept[0].name);
    try std.testing.expectEqualStrings("model.layers.6.c.weight", kept[1].name);
    try std.testing.expectEqual(@as(usize, 4), unitFirstLayer(kept));

    try std.testing.expect(isProbeTensorEligible(true, 2));
    try std.testing.expect(!isProbeTensorEligible(true, 3));
    try std.testing.expect(!isProbeTensorEligible(false, 2));

    const meta = TensorMeta{
        .name = "model.layers.0.mlp.down_proj.weight",
        .rank = 2,
        .rows = 16,
        .cols = 128,
        .is_floating = true,
    };
    try std.testing.expect(isEligibleTensor(meta, null, null));
    try std.testing.expect(!isEligibleTensor(
        TensorMeta{ .name = meta.name, .rank = 1, .rows = 16, .cols = 128 },
        null,
        null,
    ));
    try std.testing.expect(!isEligibleTensor(
        TensorMeta{ .name = meta.name, .rank = 2, .rows = 16, .cols = 100 },
        null,
        null,
    ));
    // Generic eligibility admits lm_head.weight unless the caller's exclude rule rejects it.
    try std.testing.expect(isEligibleTensor(
        TensorMeta{ .name = "lm_head.weight", .rank = 2, .rows = 16, .cols = 128 },
        null,
        null,
    ));
    try std.testing.expect(isEligibleV6Tensor(meta, .{}));
    try std.testing.expect(!isEligibleV6Tensor(
        TensorMeta{ .name = meta.name, .rank = 2, .rows = 15, .cols = 128 },
        .{},
    ));
    try std.testing.expect(!isEligibleV6Tensor(
        TensorMeta{ .name = meta.name, .rank = 2, .rows = 16, .cols = 0 },
        .{},
    ));

    var needle: []const u8 = "layers.0";
    const pred = NamePredicate{ .ctx = @ptrCast(&needle), .func = containsPredicate };
    try std.testing.expect(isEligibleV6Tensor(meta, .{ .include = pred }));
    try std.testing.expect(!isEligibleV6Tensor(meta, .{ .exclude = pred }));
    try std.testing.expect(isEligibleV6Tensor(meta, .{ .plain8_include = pred }));
}

test "calibration budgets reject short input" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(
        error.CalibBudgetBelowMinimum,
        validateCalibBudget(32768, false, false, false),
    );
    try std.testing.expectEqual(
        @as(usize, 65_536),
        try validateCalibBudget(65_536, false, false, false),
    );
    try std.testing.expectEqual(
        @as(usize, 65_536),
        try validateCalibBudget(32_768, false, true, false),
    );
    try std.testing.expectError(
        error.CalibBudgetBelowMinimum,
        validateCalibBudget(65_536, true, false, false),
    );
    try std.testing.expectEqual(
        @as(usize, 131_072),
        try validateCalibBudget(131_072, true, false, false),
    );
    try std.testing.expectError(
        error.CalibBudgetBelowMinimum,
        validateCalibBudget(262_143, false, false, true),
    );
    try std.testing.expectEqual(
        @as(usize, 262_144),
        try validateCalibBudget(262_144, false, false, true),
    );
    try std.testing.expectEqual(@as(usize, 524_288), minQadCalibTokens(true));
    try std.testing.expectEqual(@as(usize, 524_288), minCalibTokens(true, true));
    try std.testing.expectEqual(@as(usize, 524_288), DEFAULT_CALIB_TOKENS);

    const uncal = assessV5StandardCompliance(false, 0, false, null, false, false, false);
    try std.testing.expect(!uncal.production_conformant);
    try std.testing.expectEqual(@as(usize, 1), uncal.reason_count);
    try std.testing.expectEqual(
        NonConformantReason.uncalibrated_datafree_ptq,
        uncal.reasonSlice()[0],
    );
    const good = assessV5StandardCompliance(true, 262_144, false, null, false, true, true);
    try std.testing.expect(good.production_conformant);
    try std.testing.expectEqual(@as(usize, 0), good.reason_count);
    const short = assessV5StandardCompliance(true, 32_768, false, null, true, true, true);
    try std.testing.expect(!short.production_conformant);
    try std.testing.expect(!short.calib_floor_ok);
    try std.testing.expectEqual(@as(usize, 1), short.reason_count);
    const moe_short = assessV5StandardCompliance(true, 131_072, true, 512, false, true, true);
    try std.testing.expect(!moe_short.high_expert_moe_calib_ok);
    try std.testing.expect(!moe_short.production_conformant);

    var parsed = try std.json.parseFromSlice(
        std.json.Value,
        allocator,
        "{\"text_config\":{\"n_routed_experts\":512},\"model_type\":\"hy_v4_flash\"}",
        .{},
    );
    defer parsed.deinit();
    try std.testing.expectEqual(@as(?usize, 512), extractNumExperts(parsed.value));
    try std.testing.expect(isMoEModel(parsed.value, 0));
    var parsed2 = try std.json.parseFromSlice(
        std.json.Value,
        allocator,
        "{\"num_experts\":1,\"vocab_size\":128}",
        .{},
    );
    defer parsed2.deinit();
    try std.testing.expectEqual(@as(?usize, null), extractNumExperts(parsed2.value));
    try std.testing.expect(!isMoEModel(parsed2.value, 0));
    try std.testing.expect(isMoEModel(parsed2.value, 1));
}

test "empty and short calibration inputs" {
    const allocator = std.testing.allocator;

    const empty_txt = try readDocumentsFromContent(allocator, ".txt", "", null);
    defer freeDocuments(allocator, empty_txt);
    try std.testing.expectEqual(@as(usize, 0), empty_txt.len);

    const empty_jsonl = try readDocumentsFromContent(allocator, ".jsonl", "\n  \n", null);
    defer freeDocuments(allocator, empty_jsonl);
    try std.testing.expectEqual(@as(usize, 0), empty_jsonl.len);

    const empty_json = try readDocumentsFromContent(allocator, ".json", "[]", null);
    defer freeDocuments(allocator, empty_json);
    try std.testing.expectEqual(@as(usize, 0), empty_json.len);

    const blank = try readDocumentsFromContent(allocator, ".txt", "  \n\n  ", null);
    defer freeDocuments(allocator, blank);
    try std.testing.expectEqual(@as(usize, 0), blank.len);

    const one = try readDocumentsFromContent(allocator, ".txt", "short text", null);
    defer freeDocuments(allocator, one);
    try std.testing.expectEqual(@as(usize, 1), one.len);
    try std.testing.expectEqualStrings("short text", one[0]);

    // A JSON string may hold U+0085/U+2028; JSONL splits on '\n' only.
    const jl = "{\"text\":\"code\xc2\x85with\xe2\x80\xa8sep\"}\n{\"text\":\"second\"}\n";
    const docs = try readDocumentsFromContent(allocator, ".jsonl", jl, null);
    defer freeDocuments(allocator, docs);
    try std.testing.expectEqual(@as(usize, 2), docs.len);
    try std.testing.expect(std.mem.indexOf(u8, docs[0], "code") != null);
    try std.testing.expectEqualStrings("second", docs[1]);

    const parsed_spec = parseSource("data/x.jsonl:2.5");
    try std.testing.expectEqualStrings("data/x.jsonl", parsed_spec.path);
    try std.testing.expectApproxEqAbs(2.5, parsed_spec.weight, 1e-12);
    const plain_spec = parseSource("data/x.jsonl");
    try std.testing.expectEqualStrings("data/x.jsonl", plain_spec.path);
    try std.testing.expectApproxEqAbs(1.0, plain_spec.weight, 1e-12);
    const colon_spec = parseSource("C:/tmp/a.txt");
    try std.testing.expectEqualStrings("C:/tmp/a.txt", colon_spec.path);
    try std.testing.expectApproxEqAbs(1.0, colon_spec.weight, 1e-12);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "empty.jsonl", .data = "" });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "short.jsonl",
        .data = "{\"text\":\"aaaa\"}\n{\"text\":\"bbbb\"}\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "one.jsonl",
        .data = "{\"text\":\"only document\"}\n",
    });
    const empty_path = try tmp.dir.realPathFileAlloc(
        std.testing.io,
        "empty.jsonl",
        allocator,
    );
    defer allocator.free(empty_path);
    const short_path = try tmp.dir.realPathFileAlloc(
        std.testing.io,
        "short.jsonl",
        allocator,
    );
    defer allocator.free(short_path);
    const one_path = try tmp.dir.realPathFileAlloc(
        std.testing.io,
        "one.jsonl",
        allocator,
    );
    defer allocator.free(one_path);

    const file_docs = try readDocuments(
        allocator,
        std.testing.io,
        short_path,
        null,
    );
    defer freeDocuments(allocator, file_docs);
    try std.testing.expectEqual(@as(usize, 2), file_docs.len);
    try std.testing.expectEqualStrings("aaaa", file_docs[0]);

    const calibration_paths = [_][]const u8{ short_path, one_path };
    const calibration_text = try readCalibrationText(
        allocator,
        std.testing.io,
        calibration_paths[0..],
    );
    defer allocator.free(calibration_text);
    try std.testing.expectEqualStrings(
        "aaaa\n\nbbbb\n\nonly document",
        calibration_text,
    );

    try std.testing.expectError(
        error.NoSources,
        buildMix(allocator, std.testing.io, &.{}, 10, .{}),
    );
    try std.testing.expectError(
        error.NoDocuments,
        buildMix(
            allocator,
            std.testing.io,
            &.{.{ .path = empty_path, .weight = 1.0 }},
            10,
            .{},
        ),
    );
    try std.testing.expectError(
        error.TokensMustBePositive,
        buildMix(
            allocator,
            std.testing.io,
            &.{.{ .path = short_path, .weight = 1.0 }},
            0,
            .{ .count = .{ .func = lenTokenCount } },
        ),
    );

    var result = try buildMix(
        allocator,
        std.testing.io,
        &.{.{ .path = short_path, .weight = 1.0 }},
        100,
        .{ .count = .{ .func = lenTokenCount } },
    );
    defer result.deinit();
    try std.testing.expectEqualStrings("aaaa\n\nbbbb", result.text);
    try std.testing.expectEqual(@as(usize, 0), result.held_text.len);
    try std.testing.expectEqual(@as(usize, 10), result.report.tokens);
    try std.testing.expect(result.report.warning_joined != null);
    try std.testing.expect(
        std.mem.indexOf(u8, result.report.warning_joined.?, "fewer than") != null,
    );
    try std.testing.expectError(
        error.CalibBudgetBelowMinimum,
        validateCalibBudget(result.report.tokens, false, false, false),
    );

    try std.testing.expectError(
        error.HoldoutNeedsAtLeastTwoUniqueDocuments,
        buildMix(
            allocator,
            std.testing.io,
            &.{.{ .path = one_path, .weight = 1.0 }},
            10,
            .{ .count = .{ .func = lenTokenCount }, .holdout_share = 0.5 },
        ),
    );
}

test "calibration interleaving, holdout, and chat preparation" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "a.jsonl",
        .data = "{\"text\":\"aaaa\"}\n{\"text\":\"bbbb\"}\n{\"text\":\"aaaa\"}\n{\"text\":\"cccc\"}\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "b.jsonl",
        .data = "{\"text\":\"dddd\"}\n{\"text\":\"eeee\"}\n{\"text\":\"dddd\"}\n{\"text\":\"ffff\"}\n",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "hold.jsonl",
        .data = "{\"text\":\"aa\"}\n{\"text\":\"bb\"}\n{\"text\":\"cc\"}\n{\"text\":\"dd\"}\n",
    });
    const chat_data =
        "{\"messages\":[{\"role\":\"user\",\"content\":\"hello\"},{\"role\":\"assistant\",\"content\":\"world\"}]}\n" ++
        "{\"conversations\":[{\"from\":\"human\",\"value\":\"hi\"},{\"from\":\"gpt\",\"value\":\"yo\"}]}\n";
    const a_path = try tmp.dir.realPathFileAlloc(std.testing.io, "a.jsonl", allocator);
    defer allocator.free(a_path);
    const b_path = try tmp.dir.realPathFileAlloc(std.testing.io, "b.jsonl", allocator);
    defer allocator.free(b_path);
    const hold_path = try tmp.dir.realPathFileAlloc(std.testing.io, "hold.jsonl", allocator);
    defer allocator.free(hold_path);

    var mixed = try buildMix(
        allocator,
        std.testing.io,
        &.{
            .{ .path = a_path, .weight = 2.0 },
            .{ .path = b_path, .weight = 1.0 },
        },
        12,
        .{ .count = .{ .func = lenTokenCount } },
    );
    defer mixed.deinit();
    try std.testing.expectEqualStrings("aaaa\n\ndddd\n\nbbbb", mixed.text);
    try std.testing.expectEqual(@as(usize, 0), mixed.held_text.len);
    try std.testing.expectEqual(@as(usize, 12), mixed.report.document_tokens);
    try std.testing.expectEqual(@as(usize, 2), mixed.report.duplicate_documents);
    try std.testing.expectEqual(@as(usize, 3), mixed.report.calibration_documents);
    try std.testing.expectEqual(@as(usize, 2), mixed.report.source_count);
    try std.testing.expect(mixed.report.mixed_domain);
    try std.testing.expectEqualStrings("none", mixed.report.split_method);
    try std.testing.expectApproxEqAbs(2.0 / 3.0, mixed.report.sources[0].requested_share, 1e-12);
    try std.testing.expectApproxEqAbs(1.0 / 3.0, mixed.report.sources[1].requested_share, 1e-12);

    var split = try buildMix(
        allocator,
        std.testing.io,
        &.{.{ .path = hold_path, .weight = 1.0 }},
        4,
        .{
            .count = .{ .func = lenTokenCount },
            .holdout_share = 0.5,
            .holdout_tokens = 6,
            .min_holdout_tokens = 6,
        },
    );
    defer split.deinit();
    try std.testing.expectEqual(@as(usize, 6), split.report.tokens);
    try std.testing.expectEqual(@as(usize, 6), split.report.held_out_tokens);
    try std.testing.expectEqual(@as(usize, 4), split.report.document_tokens);
    try std.testing.expectEqual(@as(usize, 4), split.report.held_out_document_tokens);
    try std.testing.expectEqual(@as(usize, 2), split.report.reserved_holdout_documents);
    try std.testing.expectEqualStrings(
        "sha256-exact-text-v1",
        split.report.split_method,
    );
    try std.testing.expectEqual(@as(usize, 2), split.report.calibration_documents);
    try std.testing.expectEqual(@as(usize, 2), split.report.held_out_documents);
    try std.testing.expect(split.report.warning_joined == null);
    try std.testing.expect(std.mem.indexOf(u8, split.text, "\n\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, split.held_text, "\n\n") != null);

    const default_docs = try readDocumentsFromContent(allocator, ".jsonl", chat_data, null);
    defer freeDocuments(allocator, default_docs);
    try std.testing.expectEqual(@as(usize, 2), default_docs.len);
    try std.testing.expectEqualStrings(
        "user: hello\nassistant: world",
        default_docs[0],
    );
    try std.testing.expectEqualStrings("human: hi\ngpt: yo", default_docs[1]);

    const rendered_docs = try readDocumentsFromContent(
        allocator,
        ".jsonl",
        chat_data,
        .{ .func = tagRenderer },
    );
    defer freeDocuments(allocator, rendered_docs);
    try std.testing.expectEqualStrings(
        "<user>hello</user><assistant>world</assistant>",
        rendered_docs[0],
    );
    try std.testing.expectEqualStrings(
        "<user>hi</user><assistant>yo</assistant>",
        rendered_docs[1],
    );

    try std.testing.expectError(
        error.TokenizerIdRequiresTokenCount,
        buildMix(
            allocator,
            std.testing.io,
            &.{.{ .path = a_path, .weight = 1.0 }},
            10,
            .{ .tokenizer_id = "tok" },
        ),
    );
    try std.testing.expectError(
        error.ChatTemplateIdRequiresRenderChat,
        buildMix(
            allocator,
            std.testing.io,
            &.{.{ .path = a_path, .weight = 1.0 }},
            10,
            .{
                .count = .{ .func = lenTokenCount },
                .tokenizer_id = "tok",
                .chat_template_id = "tpl",
            },
        ),
    );
    try std.testing.expectError(
        error.RenderChatRequiresTokenizerAndTemplate,
        buildMix(
            allocator,
            std.testing.io,
            &.{.{ .path = a_path, .weight = 1.0 }},
            10,
            .{
                .count = .{ .func = lenTokenCount },
                .render_chat = .{ .func = tagRenderer },
            },
        ),
    );
}

test "fp32 weight bytes reads config and shards" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "config.json",
        .data = "{\"torch_dtype\":\"bfloat16\"}",
    });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "a.safetensors",
        .data = "0123456789abcdef",
    });
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const dir_path = path_buf[0..dir_len];
    try std.testing.expectEqual(@as(u64, 32), try fp32WeightBytes(
        allocator,
        std.testing.io,
        dir_path,
    ));
    try std.testing.expectEqual(
        @as(u64, 16),
        fp32WeightBytesFromTotal("float32", 16),
    );
}
