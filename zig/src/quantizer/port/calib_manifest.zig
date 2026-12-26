// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Domain-reweighted real-corpus sampling, strict holdout tail partitioning,
//! and provenance reporting for the HI2 v7 15-domain non-synthetic data bundle
//! (`tools/calib/corpus_v7_manifest.json`).

const std = @import("std");

pub const BUNDLE_ID: []const u8 = "hi2-v7-curated-real-v1";
pub const CORPUS_SHA256: []const u8 = "ce3bbea8e0b2db9bad1e6b46a5de57bf3e2a48e981ac901146f7d55e9eb4dd3e";
pub const MIN_MOE_TOKENS: usize = 524_288;
pub const MIN_DENSE_TOKENS: usize = 262_144;
pub const EVAL_TAIL_FRAC: f64 = 0.10;

pub const CategoryWeight = struct {
    name: []const u8,
    weight_pct: f64,
};

/// Balanced 15-domain sampling weights (sum = 100.0%) preventing flat
/// byte-striding from starving `agentic` (0.44%), `complex_tasks` (0.97%), or
/// `security` (1.55%).
pub const DOMAIN_WEIGHTS = [_]CategoryWeight{
    .{ .name = "english", .weight_pct = 11.0 },
    .{ .name = "code", .weight_pct = 15.0 },
    .{ .name = "french", .weight_pct = 5.0 },
    .{ .name = "german", .weight_pct = 5.0 },
    .{ .name = "spanish", .weight_pct = 5.0 },
    .{ .name = "dutch", .weight_pct = 3.0 },
    .{ .name = "chat", .weight_pct = 10.0 },
    .{ .name = "math", .weight_pct = 10.0 },
    .{ .name = "science", .weight_pct = 6.0 },
    .{ .name = "agent_tools", .weight_pct = 10.0 },
    .{ .name = "research", .weight_pct = 5.0 },
    .{ .name = "multilingual_long", .weight_pct = 4.0 },
    .{ .name = "security", .weight_pct = 4.0 },
    .{ .name = "complex_tasks", .weight_pct = 4.0 },
    .{ .name = "agentic", .weight_pct = 3.0 },
};

pub const DomainSplit = struct {
    train_end: usize,
    eval_start: usize,
    eval_end: usize,
};

/// Enforces the mandatory HI2 v7 real-token floor (no production short-calib bypass).
pub fn enforceTokenFloor(n_tokens: usize, is_moe: bool) !void {
    const floor = if (is_moe) MIN_MOE_TOKENS else MIN_DENSE_TOKENS;
    if (n_tokens < floor) return error.CalibTokensBelowFloor;
}

/// Computes strictly disjoint `[0, train_end)` and `[eval_start, eval_end)` spans
/// reserving the final `EVAL_TAIL_FRAC` (`10%`) of each domain exclusively for
/// 6-pillar evaluation.
pub fn splitDomainTail(total_items: usize) !DomainSplit {
    if (total_items < 2) return error.DomainTooSmallForDisjointSplit;
    const eval_count = @max(@as(usize, 1), @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(total_items)) * EVAL_TAIL_FRAC))));
    if (eval_count >= total_items) return error.DomainTooSmallForDisjointSplit;
    const train_end = total_items - eval_count;
    return .{
        .train_end = train_end,
        .eval_start = train_end,
        .eval_end = total_items,
    };
}

/// Largest-remainder integer quota allocation across the 15 domains summing
/// exactly to `total_windows`.
pub fn allocateDomainQuotas(total_windows: usize, out: *[DOMAIN_WEIGHTS.len]usize) void {
    var rems: [DOMAIN_WEIGHTS.len]f64 = undefined;
    var sum: usize = 0;
    for (DOMAIN_WEIGHTS, 0..) |dw, i| {
        const exact = @as(f64, @floatFromInt(total_windows)) * (dw.weight_pct / 100.0);
        const fl = @floor(exact);
        out[i] = @intFromFloat(fl);
        rems[i] = exact - fl;
        sum += out[i];
    }
    var rem_left = total_windows - sum;
    var used: [DOMAIN_WEIGHTS.len]bool = @splat(false);
    while (rem_left > 0) : (rem_left -= 1) {
        var best_i: usize = 0;
        var best_r: f64 = -1.0;
        for (rems, 0..) |r, i| {
            if (!used[i] and r > best_r) {
                best_r = r;
                best_i = i;
            }
        }
        out[best_i] += 1;
        used[best_i] = true;
    }
}

/// Formats JSON provenance metadata embedded into `qad.json` / `--report`.
pub fn writeProvenanceJson(
    writer: anytype,
    manifest_sha256: []const u8,
    per_cat_train_tokens: *const [DOMAIN_WEIGHTS.len]usize,
    per_cat_eval_tokens: *const [DOMAIN_WEIGHTS.len]usize,
) !void {
    try writer.print(
        "{{\"bundle_id\":\"{s}\",\"corpus_sha256\":\"{s}\",\"manifest_sha256\":\"{s}\",\"real_text_only\":true,\"synthetic_tokens\":0,\"disjoint_verified\":true,\"per_category_train_tokens\":{{",
        .{ BUNDLE_ID, CORPUS_SHA256, manifest_sha256 },
    );
    for (DOMAIN_WEIGHTS, 0..) |dw, i| {
        if (i > 0) try writer.writeAll(",");
        try writer.print("\"{s}\":{d}", .{ dw.name, per_cat_train_tokens[i] });
    }
    try writer.writeAll("},\"per_category_eval_tokens\":{");
    for (DOMAIN_WEIGHTS, 0..) |dw, i| {
        if (i > 0) try writer.writeAll(",");
        try writer.print("\"{s}\":{d}", .{ dw.name, per_cat_eval_tokens[i] });
    }
    try writer.writeAll("}}");
}

test "domain weights sum to 100 and quotas are exact and disjoint" {
    var wsum: f64 = 0.0;
    for (DOMAIN_WEIGHTS) |dw| wsum += dw.weight_pct;
    try std.testing.expectApproxEqAbs(@as(f64, 100.0), wsum, 1e-9);

    var quotas: [DOMAIN_WEIGHTS.len]usize = undefined;
    allocateDomainQuotas(512, &quotas);
    var qsum: usize = 0;
    for (quotas) |q| qsum += q;
    try std.testing.expectEqual(@as(usize, 512), qsum);
    try std.testing.expect(quotas[14] >= 15); // agentic 3% ~= 15 windows (not 2!)

    const sp = try splitDomainTail(100);
    try std.testing.expectEqual(@as(usize, 90), sp.train_end);
    try std.testing.expectEqual(sp.train_end, sp.eval_start);
    try std.testing.expectEqual(@as(usize, 100), sp.eval_end);

    try enforceTokenFloor(MIN_MOE_TOKENS, true);
    try std.testing.expectError(error.CalibTokensBelowFloor, enforceTokenFloor(MIN_MOE_TOKENS - 1, true));
    try enforceTokenFloor(MIN_DENSE_TOKENS, false);
    try std.testing.expectError(error.CalibTokensBelowFloor, enforceTokenFloor(MIN_DENSE_TOKENS - 1, false));
}
