const std = @import("std");
const util = @import("util");

/// Speculative decoding backend selection across architectures.
pub const SpeculatorMode = enum {
    auto,
    none,
    mtp,
    dflash2,
    dspark,
};

pub fn parseSpeculatorMode(raw: []const u8) !SpeculatorMode {
    if (std.mem.eql(u8, raw, "auto")) return .auto;
    if (std.mem.eql(u8, raw, "none") or std.mem.eql(u8, raw, "off")) return .none;
    if (std.mem.eql(u8, raw, "mtp")) return .mtp;
    if (std.mem.eql(u8, raw, "dflash2")) return .dflash2;
    if (std.mem.eql(u8, raw, "dspark")) return .dspark;
    return error.InvalidArgument;
}

pub fn speculatorModeName(mode: SpeculatorMode) []const u8 {
    return switch (mode) {
        .auto => "auto",
        .none => "none",
        .mtp => "mtp",
        .dflash2 => "dflash2",
        .dspark => "dspark",
    };
}

pub const VerifyResult = struct {
    n_accepted: usize,
    bonus_or_fix_tok: u32,
};

pub const StochasticVerifyResult = VerifyResult;

pub const argmaxF32 = util.common.argmaxF32;

pub fn verifyGreedy(
    draft_tokens: []const u32,
    target_logits_rows: []const f32,
    vocab_size: usize,
) VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(target_logits_rows.len == (k + 1) * vocab_size);
    for (0..k) |i| {
        const pred = argmaxF32(target_logits_rows[i * vocab_size ..][0..vocab_size]);
        if (pred != draft_tokens[i]) {
            return .{ .n_accepted = i, .bonus_or_fix_tok = pred };
        }
    }
    const bonus = argmaxF32(target_logits_rows[k * vocab_size ..][0..vocab_size]);
    return .{ .n_accepted = k, .bonus_or_fix_tok = bonus };
}

fn nextRandU01(state: *u64) f64 {
    return util.sampling.nextPrngU01(state, 0);
}

pub fn softmaxTempF64(logits: []const f32, temp: f64, probs: []f64) void {
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| {
        const fv: f64 = if (std.math.isNan(v)) -1.0e30 else @as(f64, v) / temp;
        if (fv > mx) mx = fv;
    }
    var sum: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const fv: f64 = if (std.math.isNan(v)) -1.0e30 else @as(f64, v) / temp;
        const e = @exp(fv - mx);
        probs[i] = e;
        sum += e;
    }
    const inv = if (sum > 0.0) 1.0 / sum else 0.0;
    for (probs) |*p| p.* *= inv;
}

pub fn sampleCategorical(probs: []const f64, rng_state: *u64) u32 {
    const u = nextRandU01(rng_state);
    var cum: f64 = 0.0;
    for (probs, 0..) |p, i| {
        cum += p;
        if (u < cum) return @intCast(i);
    }
    return @intCast(probs.len - 1);
}

pub fn applyTopKTopP(probs: []f64, top_k: u32, top_p: f64, tmp_idx: []usize) void {
    const V = probs.len;
    if ((top_k == 0 or top_k >= V) and top_p >= 1.0) return;

    const k_lim: usize = if (top_k > 0 and top_k < V) @intCast(top_k) else V;
    for (0..V) |i| tmp_idx[i] = i;

    if (top_p < 1.0 or k_lim < V) {
        if (top_p >= 1.0 and k_lim <= 128) {
            for (0..k_lim) |i| {
                var best = i;
                var best_p = probs[tmp_idx[i]];
                for (i + 1..V) |j| {
                    const pj = probs[tmp_idx[j]];
                    if (pj > best_p) {
                        best_p = pj;
                        best = j;
                    }
                }
                const sw = tmp_idx[i];
                tmp_idx[i] = tmp_idx[best];
                tmp_idx[best] = sw;
            }
        } else {
            const Ctx = struct { p: []const f64 };
            std.mem.sort(usize, tmp_idx, Ctx{ .p = probs }, struct {
                fn lessThan(ctx: Ctx, a: usize, b: usize) bool {
                    return ctx.p[a] > ctx.p[b];
                }
            }.lessThan);
        }
    }

    var keep: usize = 0;
    var cum: f64 = 0.0;
    while (keep < k_lim) {
        cum += probs[tmp_idx[keep]];
        keep += 1;
        if (top_p < 1.0 and cum >= top_p) break;
    }
    if (keep == 0) keep = 1;

    for (keep..V) |i| probs[tmp_idx[i]] = 0.0;
    var sum: f64 = 0.0;
    for (0..keep) |i| sum += probs[tmp_idx[i]];
    if (sum > 0.0) {
        const inv = 1.0 / sum;
        for (0..keep) |i| probs[tmp_idx[i]] *= inv;
    }
}

pub fn verifyStochastic(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits_rows: []const f32,
    target_logits_rows: []const f32,
    vocab_size: usize,
    temp: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(draft_logits_rows.len == k * vocab_size);
    std.debug.assert(target_logits_rows.len == (k + 1) * vocab_size);
    const p = try allocator.alloc(f64, vocab_size);
    defer allocator.free(p);
    const q = try allocator.alloc(f64, vocab_size);
    defer allocator.free(q);

    for (0..k) |i| {
        softmaxTempF64(target_logits_rows[i * vocab_size ..][0..vocab_size], temp, p);
        softmaxTempF64(draft_logits_rows[i * vocab_size ..][0..vocab_size], temp, q);
        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            const d = @max(0.0, p[v] - q[v]);
            p[v] = d;
            res_sum += d;
        }
        if (res_sum > 0.0) {
            const inv = 1.0 / res_sum;
            for (p) |*pv_ref| pv_ref.* *= inv;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        softmaxTempF64(target_logits_rows[i * vocab_size ..][0..vocab_size], temp, p);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }
    softmaxTempF64(target_logits_rows[k * vocab_size ..][0..vocab_size], temp, p);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

pub const VerifyScratch = struct {
    p: []f64 = &.{},
    q: []f64 = &.{},
    t_row: []f32 = &.{},
    d_row: []f32 = &.{},
    tmp_idx: []usize = &.{},

    pub fn ensure(self: *VerifyScratch, allocator: std.mem.Allocator, vocab_size: usize) !void {
        if (self.p.len >= vocab_size) return;
        self.deinit(allocator);
        self.p = try allocator.alloc(f64, vocab_size);
        errdefer self.deinit(allocator);
        self.q = try allocator.alloc(f64, vocab_size);
        self.t_row = try allocator.alloc(f32, vocab_size);
        self.d_row = try allocator.alloc(f32, vocab_size);
        self.tmp_idx = try allocator.alloc(usize, vocab_size);
    }

    pub fn deinit(self: *VerifyScratch, allocator: std.mem.Allocator) void {
        if (self.p.len > 0) allocator.free(self.p);
        if (self.q.len > 0) allocator.free(self.q);
        if (self.t_row.len > 0) allocator.free(self.t_row);
        if (self.d_row.len > 0) allocator.free(self.d_row);
        if (self.tmp_idx.len > 0) allocator.free(self.tmp_idx);
        self.* = .{};
    }
};

fn fillSoftcappedRow(raw_row: []const f32, out_sc: []f32, sc: f32) void {
    if (sc > 0.0) {
        for (raw_row, 0..) |rv, vi| {
            out_sc[vi] = util.sampling.applySoftcap(rv, sc);
        }
    } else {
        @memcpy(out_sc, raw_row);
    }
}

pub fn verifyStochasticFiltered(
    allocator: std.mem.Allocator,
    draft_tokens: []const u32,
    draft_logits_f16: []const u16,
    hot_ids: ?[]const u32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    var vs: VerifyScratch = .{};
    defer vs.deinit(allocator);
    return verifyStochasticFilteredWithScratch(
        allocator,
        &vs,
        draft_tokens,
        draft_logits_f16,
        hot_ids,
        target_logits_f32,
        vocab_size,
        softcap,
        temp,
        top_k,
        top_p,
        rng_state,
    );
}

pub fn verifyStochasticFilteredWithScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_f16: []const u16,
    hot_ids: ?[]const u32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    const d_vocab = if (hot_ids) |h| h.len else vocab_size;
    std.debug.assert(draft_logits_f16.len == k * d_vocab);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const q = vs.q[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const d_row = vs.d_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];

    for (0..k) |i| {
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);

        const src_d = draft_logits_f16[i * d_vocab ..][0..d_vocab];
        if (hot_ids) |hids| {
            @memset(d_row, -1.0e30);
            for (hids, 0..) |gid, li| {
                d_row[gid] = @floatCast(@as(f16, @bitCast(src_d[li])));
            }
        } else {
            for (src_d, 0..) |hv, vi| {
                d_row[vi] = @floatCast(@as(f16, @bitCast(hv)));
            }
        }
        softmaxTempF64(d_row, temp, q);
        applyTopKTopP(q, top_k, top_p, tmp_idx);

        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            res_sum += @max(0.0, p[v] - q[v]);
        }
        if (res_sum > 0.0) {
            for (0..vocab_size) |v| p[v] = @max(0.0, p[v] - q[v]) / res_sum;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }

    fillSoftcappedRow(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, softcap);
    softmaxTempF64(t_row, temp, p);
    applyTopKTopP(p, top_k, top_p, tmp_idx);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

/// Lossless stochastic speculative verification when each draft position has a per-step
/// sparse candidate list (`cand_ids[i, 0..cand_k]`, `realized_scores[i, 0..cand_k]`,
/// as in DFlash2's path-conditioned candidate selector).
pub fn verifyStochasticSparseTopKWithScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    cand_ids: []const u32,
    realized_scores: []const f32,
    cand_k: usize,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(cand_k > 0 and cand_k <= 64);
    std.debug.assert(cand_ids.len == k * cand_k);
    std.debug.assert(realized_scores.len == k * cand_k);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const q = vs.q[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];
    var q_sparse: [64]f64 = undefined;
    var q_idx: [64]usize = undefined;

    for (0..k) |i| {
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);

        const c_row = cand_ids[i * cand_k ..][0..cand_k];
        const s_row = realized_scores[i * cand_k ..][0..cand_k];
        softmaxTempF64(s_row, temp, q_sparse[0..cand_k]);
        applyTopKTopP(q_sparse[0..cand_k], top_k, top_p, q_idx[0..cand_k]);

        const dt = draft_tokens[i];
        const pv = p[dt];
        var qv: f64 = 0.0;
        for (c_row, 0..) |cid, j| {
            if (cid == dt) qv += q_sparse[j];
        }
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        @memcpy(q, p);
        for (c_row, 0..) |cid, j| {
            if (cid < vocab_size) {
                q[cid] = @max(0.0, q[cid] - q_sparse[j]);
            }
        }
        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| res_sum += q[v];
        if (res_sum > 0.0) {
            const inv = 1.0 / res_sum;
            for (0..vocab_size) |v| p[v] = q[v] * inv;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }

    fillSoftcappedRow(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, softcap);
    softmaxTempF64(t_row, temp, p);
    applyTopKTopP(p, top_k, top_p, tmp_idx);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

/// Lossless stochastic speculative verification when draft logits are full-vocab f32
/// (e.g. Qwen4 MTP sharing the target f32 LM head).
pub fn verifyStochasticF32WithScratch(
    allocator: std.mem.Allocator,
    vs: *VerifyScratch,
    draft_tokens: []const u32,
    draft_logits_f32: []const f32,
    target_logits_f32: []const f32,
    vocab_size: usize,
    softcap: f32,
    temp: f64,
    top_k: u32,
    top_p: f64,
    rng_state: *u64,
) !VerifyResult {
    const k = draft_tokens.len;
    std.debug.assert(draft_logits_f32.len == k * vocab_size);
    std.debug.assert(target_logits_f32.len == (k + 1) * vocab_size);

    try vs.ensure(allocator, vocab_size);
    const p = vs.p[0..vocab_size];
    const q = vs.q[0..vocab_size];
    const t_row = vs.t_row[0..vocab_size];
    const d_row = vs.d_row[0..vocab_size];
    const tmp_idx = vs.tmp_idx[0..vocab_size];

    for (0..k) |i| {
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);

        fillSoftcappedRow(draft_logits_f32[i * vocab_size ..][0..vocab_size], d_row, softcap);
        softmaxTempF64(d_row, temp, q);
        applyTopKTopP(q, top_k, top_p, tmp_idx);

        const dt = draft_tokens[i];
        const pv = p[dt];
        const qv = q[dt];
        const r = nextRandU01(rng_state);
        if (qv > 0.0 and r * qv < pv) continue;

        var res_sum: f64 = 0.0;
        for (0..vocab_size) |v| {
            res_sum += @max(0.0, p[v] - q[v]);
        }
        if (res_sum > 0.0) {
            for (0..vocab_size) |v| p[v] = @max(0.0, p[v] - q[v]) / res_sum;
            return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
        }
        fillSoftcappedRow(target_logits_f32[i * vocab_size ..][0..vocab_size], t_row, softcap);
        softmaxTempF64(t_row, temp, p);
        applyTopKTopP(p, top_k, top_p, tmp_idx);
        return .{ .n_accepted = i, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
    }

    fillSoftcappedRow(target_logits_f32[k * vocab_size ..][0..vocab_size], t_row, softcap);
    softmaxTempF64(t_row, temp, p);
    applyTopKTopP(p, top_k, top_p, tmp_idx);
    return .{ .n_accepted = k, .bonus_or_fix_tok = sampleCategorical(p, rng_state) };
}

/// Adaptive speculative draft-length controller with per-request reset and
/// periodic cooldown re-probe so low-acceptance warmups do not permanently
/// latch speculation off for the remainder of server lifetime.
pub const AdaptiveSpecSchedule = struct {
    max_draft: u32 = 7,
    ema_accept: f64 = 0.72,
    initial_ema: f64 = 0.72,
    decay: f64 = 0.85,
    min_ema: f64 = 0.35,
    cooldown_interval: u32 = 64,
    cooldown_steps: u32 = 0,
    probe_k: u32 = 1,
    k7_ema: f64 = 0.82,
    k5_ema: f64 = 0.68,
    k4_ema: f64 = 0.52,
    k3_ema: f64 = 2.0,
    k2_ema: f64 = 0.35,

    pub fn selectK(self: *const AdaptiveSpecSchedule, batch_size: u32) u32 {
        if (batch_size == 0 or batch_size >= 4) return 0;
        if (batch_size == 3) return if (self.ema_accept >= 0.75) @min(self.max_draft, 2) else 0;
        if (batch_size == 2) {
            if (self.ema_accept >= 0.65) return @min(self.max_draft, 3);
            if (self.ema_accept >= 0.45) return @min(self.max_draft, 2);
            return 0;
        }
        if (self.ema_accept >= self.k7_ema) return @min(self.max_draft, 7);
        if (self.ema_accept >= self.k5_ema) return @min(self.max_draft, 5);
        if (self.ema_accept >= self.k4_ema) return @min(self.max_draft, 4);
        if (self.ema_accept >= self.k3_ema) return @min(self.max_draft, 3);
        if (self.ema_accept >= self.k2_ema) return @min(self.max_draft, 2);
        if (self.ema_accept >= self.min_ema) return @min(self.max_draft, 1);
        return 0;
    }

    /// Select draft count for a decode step; if below `min_ema` at small batch,
    /// periodically emits a small re-probe (`probe_k`) after `cooldown_interval`
    /// non-speculative steps so speculation can recover mid-request or across tasks.
    pub fn stepSelectK(self: *AdaptiveSpecSchedule, batch_size: u32) u32 {
        const k = self.selectK(batch_size);
        if (k > 0) {
            self.cooldown_steps = 0;
            return k;
        }
        if (self.cooldown_interval > 0 and batch_size > 0 and batch_size <= 2 and self.max_draft > 0) {
            self.cooldown_steps +%= 1;
            if (self.cooldown_steps >= self.cooldown_interval) {
                self.cooldown_steps = 0;
                return @min(self.max_draft, @max(@as(u32, 1), self.probe_k));
            }
        }
        return 0;
    }

    pub fn observe(self: *AdaptiveSpecSchedule, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const rate = @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(drafted));
        const was_disabled = self.ema_accept < self.min_ema;
        self.ema_accept = self.decay * self.ema_accept + (1.0 - self.decay) * rate;
        if (was_disabled and rate >= self.min_ema) {
            self.ema_accept = @max(self.ema_accept, self.min_ema);
        }
        self.cooldown_steps = 0;
    }

    pub fn resetForRequest(self: *AdaptiveSpecSchedule) void {
        self.ema_accept = self.initial_ema;
        self.cooldown_steps = 0;
    }
};

test "spec AdaptiveSpecSchedule recovers via cooldown and request reset" {
    var sched = AdaptiveSpecSchedule{
        .max_draft = 4,
        .ema_accept = 0.72,
        .initial_ema = 0.72,
        .cooldown_interval = 4,
    };
    for (0..30) |_| sched.observe(0, 4);
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(1));
    try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 0), sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 1), sched.stepSelectK(1));
    sched.observe(1, 1);
    try std.testing.expect(sched.selectK(1) >= 2);

    for (0..30) |_| sched.observe(0, 4);
    try std.testing.expectEqual(@as(u32, 0), sched.selectK(1));
    sched.resetForRequest();
    try std.testing.expect(sched.selectK(1) >= 4);

    // 1-step MTP mode (max_draft = 1): selects K=1 until EMA drops below min_ema,
    // then cools down and re-probes.
    var mtp_sched = AdaptiveSpecSchedule{
        .max_draft = 1,
        .ema_accept = 0.70,
        .initial_ema = 0.70,
        .min_ema = 0.35,
        .cooldown_interval = 4,
        .probe_k = 1,
    };
    try std.testing.expectEqual(@as(u32, 1), mtp_sched.selectK(1));
    try std.testing.expectEqual(@as(u32, 1), mtp_sched.selectK(2));
    for (0..25) |_| mtp_sched.observe(0, 1);
    try std.testing.expectEqual(@as(u32, 0), mtp_sched.selectK(1));
    for (0..3) |_| try std.testing.expectEqual(@as(u32, 0), mtp_sched.stepSelectK(1));
    try std.testing.expectEqual(@as(u32, 1), mtp_sched.stepSelectK(1));

    var q4_sched = AdaptiveSpecSchedule{
        .max_draft = 3,
        .ema_accept = 0.65,
        .initial_ema = 0.65,
        .decay = 0.85,
        .min_ema = 0.42,
        .k2_ema = 0.74,
        .k3_ema = 0.88,
        .k4_ema = 2.0,
        .k5_ema = 2.0,
        .k7_ema = 2.0,
        .cooldown_interval = 24,
        .probe_k = 1,
    };
    try std.testing.expectEqual(@as(u32, 1), q4_sched.selectK(1));
    for (0..12) |_| q4_sched.observe(1, 1);
    try std.testing.expectEqual(@as(u32, 3), q4_sched.selectK(1));
    for (0..10) |_| q4_sched.observe(0, 3);
    try std.testing.expectEqual(@as(u32, 0), q4_sched.selectK(1));
}

test "spec verifyGreedy and verifyStochasticF32WithScratch preserve target distribution" {
    const V: usize = 4;
    const draft_toks = [_]u32{ 1, 2 };
    var target_rows: [3 * V]f32 = .{
        -5.0, 4.0, -5.0, -5.0,
        -5.0, -5.0, 5.0, -5.0,
        -5.0, -5.0, -5.0, 6.0,
    };
    const gr = verifyGreedy(&draft_toks, &target_rows, V);
    try std.testing.expectEqual(@as(usize, 2), gr.n_accepted);
    try std.testing.expectEqual(@as(u32, 3), gr.bonus_or_fix_tok);

    var target_2rows: [2 * V]f32 = .{
        1.2,  0.3, -0.4, -0.9,
        -0.3, 0.9, 0.2,  -1.1,
    };
    const draft_row: [V]f32 = .{ 0.1, 1.4, -0.2, -1.0 };
    var p_exact: [V]f64 = undefined;
    var q_exact: [V]f64 = undefined;
    softmaxTempF64(target_2rows[0..V], 1.0, &p_exact);
    softmaxTempF64(&draft_row, 1.0, &q_exact);

    var vs: VerifyScratch = .{};
    defer vs.deinit(std.testing.allocator);
    var rng: u64 = 0x1234_5678_9abc_def0;
    var counts: [V]usize = .{ 0, 0, 0, 0 };
    const N: usize = 16_000;
    for (0..N) |_| {
        const dt = sampleCategorical(&q_exact, &rng);
        const res = try verifyStochasticF32WithScratch(
            std.testing.allocator,
            &vs,
            &[_]u32{dt},
            &draft_row,
            &target_2rows,
            V,
            0.0,
            1.0,
            0,
            1.0,
            &rng,
        );
        const tok = if (res.n_accepted >= 1) dt else res.bonus_or_fix_tok;
        counts[tok] += 1;
    }
    var tvd: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(counts[v])) / @as(f64, @floatFromInt(N));
        tvd += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(tvd < 0.015);

    // Sparse per-step candidate verification preserves exact target distribution too.
    const cand_ids = [_]u32{ 1, 0, 2 };
    const sparse_scores = [_]f32{ 1.4, 0.1, -0.2 };
    var q_sp: [3]f64 = undefined;
    softmaxTempF64(&sparse_scores, 1.0, &q_sp);
    var sp_counts: [V]usize = .{ 0, 0, 0, 0 };
    for (0..N) |_| {
        const pick = sampleCategorical(&q_sp, &rng);
        const dt = cand_ids[pick];
        const res = try verifyStochasticSparseTopKWithScratch(
            std.testing.allocator,
            &vs,
            &[_]u32{dt},
            &cand_ids,
            &sparse_scores,
            3,
            &target_2rows,
            V,
            0.0,
            1.0,
            0,
            1.0,
            &rng,
        );
        const tok = if (res.n_accepted >= 1) dt else res.bonus_or_fix_tok;
        sp_counts[tok] += 1;
    }
    var sp_tvd: f64 = 0.0;
    for (0..V) |v| {
        const emp = @as(f64, @floatFromInt(sp_counts[v])) / @as(f64, @floatFromInt(N));
        sp_tvd += 0.5 * @abs(emp - p_exact[v]);
    }
    try std.testing.expect(sp_tvd < 0.015);
}
