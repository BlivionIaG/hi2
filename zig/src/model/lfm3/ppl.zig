//! LFM3-Omni text-backbone quality evaluation: perplexity, mean KL(base || quant), and top-1 agreement.
//!
//! Both packs are run through the production `Runner.forward` path; final-norm + tied-head logits come
//! from `Runner.allLogits` in bounded chunks. Row `t` predicts `ids[t + 1]`, so the last row has no target.
//!
//! Memory bound: packs are loaded sequentially and freed between runs. The base model's logits for the
//! `ids.len - 1` scored rows are kept in one host f32 table (`(T - 1) * vocab * 4` bytes) so the quantized
//! pass can compare each row as it streams; quantized logits use a bounded `logit_chunk_rows` device + host
//! staging buffer, so two full `T * vocab` tables are never allocated.
const std = @import("std");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const cfgm = @import("config.zig");

const C = cfgm.Lfm3Config;

pub const Activation = enum {
    a16,
    a8,

    pub fn label(self: Activation) []const u8 {
        return switch (self) {
            .a16 => "a16",
            .a8 => "a8",
        };
    }

    pub fn parse(s: []const u8) !Activation {
        if (std.mem.eql(u8, s, "a16")) return .a16;
        if (std.mem.eql(u8, s, "a8")) return .a8;
        return error.InvalidArgs;
    }
};

pub const GateTier = enum {
    production,
    near,

    pub fn label(self: GateTier) []const u8 {
        return switch (self) {
            .production => "production",
            .near => "near",
        };
    }

    pub fn parse(s: []const u8) !GateTier {
        if (std.mem.eql(u8, s, "production")) return .production;
        if (std.mem.eql(u8, s, "near")) return .near;
        return error.InvalidArgs;
    }
};

pub const TargetBpw = enum {
    bpw_2_75,
    bpw_3_0,

    pub fn label(self: TargetBpw) []const u8 {
        return switch (self) {
            .bpw_2_75 => "2.75",
            .bpw_3_0 => "3.0",
        };
    }

    pub fn parse(s: []const u8) !TargetBpw {
        if (std.mem.eql(u8, s, "2.75")) return .bpw_2_75;
        if (std.mem.eql(u8, s, "3.0")) return .bpw_3_0;
        return error.InvalidArgs;
    }
};

pub const Profile = struct {
    target_bpw: TargetBpw,
    activation: Activation,
    tier: GateTier,
    max_ppl_ratio: f64,
    max_mean_kl: f64,
    min_top1_agree: f64,
};

pub const Ci95 = struct {
    low: f64,
    high: f64,
};

pub const BootstrapResult = struct {
    ppl_ratio_ci95: Ci95,
    mean_kl_ci95: Ci95,
};

pub const Options = struct {
    target_bpw: TargetBpw = .bpw_3_0,
    activation: Activation = .a16,
    gate_tier: GateTier = .production,
    bootstrap_samples: usize = 1000,
    min_tokens: usize = 50000,
};

pub const bootstrap_block_tokens: usize = 64;
pub const bootstrap_seed: u64 = 0x48495832_2026_0001;

pub fn selectProfile(target_bpw: TargetBpw, activation: Activation, tier: GateTier) Profile {
    return switch (target_bpw) {
        .bpw_3_0 => switch (activation) {
            .a16 => switch (tier) {
                .production => .{ .target_bpw = target_bpw, .activation = activation, .tier = tier, .max_ppl_ratio = 1.06, .max_mean_kl = 0.08, .min_top1_agree = 0.90 },
                .near => .{ .target_bpw = target_bpw, .activation = activation, .tier = tier, .max_ppl_ratio = 1.03, .max_mean_kl = 0.03, .min_top1_agree = 0.94 },
            },
            .a8 => switch (tier) {
                .production => .{ .target_bpw = target_bpw, .activation = activation, .tier = tier, .max_ppl_ratio = 1.08, .max_mean_kl = 0.10, .min_top1_agree = 0.88 },
                .near => .{ .target_bpw = target_bpw, .activation = activation, .tier = tier, .max_ppl_ratio = 1.05, .max_mean_kl = 0.05, .min_top1_agree = 0.92 },
            },
        },
        .bpw_2_75 => switch (activation) {
            .a16 => switch (tier) {
                .production => .{ .target_bpw = target_bpw, .activation = activation, .tier = tier, .max_ppl_ratio = 1.10, .max_mean_kl = 0.12, .min_top1_agree = 0.85 },
                .near => .{ .target_bpw = target_bpw, .activation = activation, .tier = tier, .max_ppl_ratio = 1.06, .max_mean_kl = 0.06, .min_top1_agree = 0.90 },
            },
            .a8 => switch (tier) {
                .production => .{ .target_bpw = target_bpw, .activation = activation, .tier = tier, .max_ppl_ratio = 1.15, .max_mean_kl = 0.18, .min_top1_agree = 0.80 },
                .near => .{ .target_bpw = target_bpw, .activation = activation, .tier = tier, .max_ppl_ratio = 1.10, .max_mean_kl = 0.10, .min_top1_agree = 0.86 },
            },
        },
    };
}

pub fn evaluateThresholds(profile: Profile, ppl_ratio: f64, mean_kl: f64, top1_agree: f64) bool {
    return ppl_ratio <= profile.max_ppl_ratio and
        mean_kl <= profile.max_mean_kl and
        top1_agree >= profile.min_top1_agree;
}

pub fn passesThresholds(report: Report) bool {
    return evaluateThresholds(report.profile, report.ppl_ratio, report.mean_kl, report.top1_agree);
}

pub const Report = struct {
    ppl_base: f64,
    ppl_quant: f64,
    ppl_ratio: f64,
    mean_kl: f64,
    top1_agree: f64,
    n_tokens: usize,
    profile: Profile,
    ppl_ratio_ci95: Ci95,
    mean_kl_ci95: Ci95,
    bootstrap_samples: usize,
    a8_simulation: bool,
};

const a8_sim_env: [*:0]const u8 = "HIX2_A8_SIM";

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
extern "c" fn unsetenv(name: [*:0]const u8) c_int;

fn envGet(key: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(key) orelse return null;
    return std.mem.span(raw);
}

/// Compile-time/runtime probe for the runner's A8 simulation path.
pub fn a8SimAvailable() bool {
    if (@hasDecl(runner, "a8SimAvailable")) return runner.a8SimAvailable();
    return false;
}

fn requireA8Available(available: bool, out: *std.Io.Writer) !void {
    if (!available) {
        try out.print("Error: --activation a8 requested, but the A8 simulation path is unavailable\n", .{});
        try out.flush();
        return error.A8SimulationUnavailable;
    }
}

/// Sets `HIX2_A8_SIM=1` for the runner and restores the previous value on deinit.
pub const A8SimEnvGuard = struct {
    allocator: std.mem.Allocator = std.heap.page_allocator,
    prev: ?[:0]u8 = null,
    active: bool = false,

    pub fn activate(self: *A8SimEnvGuard, allocator: std.mem.Allocator) !void {
        self.allocator = allocator;
        if (envGet(a8_sim_env)) |value| {
            self.prev = try allocator.dupeSentinel(u8, value, 0);
        }
        errdefer if (self.prev) |p| {
            allocator.free(p);
            self.prev = null;
        };
        if (setenv(a8_sim_env, "1", 1) != 0) return error.EnvSetFailed;
        self.active = true;
    }

    pub fn deinit(self: *A8SimEnvGuard) void {
        if (self.active) {
            if (self.prev) |p| {
                _ = setenv(a8_sim_env, p.ptr, 1);
            } else {
                _ = unsetenv(a8_sim_env);
            }
        }
        if (self.prev) |p| self.allocator.free(p);
        self.prev = null;
        self.active = false;
    }
};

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

/// Deterministic circular block bootstrap (block = 64 tokens) over per-token NLL/KL.
pub fn blockBootstrapCi(
    allocator: std.mem.Allocator,
    base_nll: []const f64,
    quant_nll: []const f64,
    row_kl: []const f64,
    samples: usize,
) !BootstrapResult {
    if (base_nll.len == 0 or base_nll.len != quant_nll.len or base_nll.len != row_kl.len) {
        return error.InvalidBootstrapInput;
    }
    if (samples == 0) return error.InvalidBootstrapSamples;
    const n = base_nll.len;
    var prefixes = try PrefixSums.init(allocator, base_nll, quant_nll, row_kl);
    defer prefixes.deinit(allocator);
    const ratio_samples = try allocator.alloc(f64, samples);
    defer allocator.free(ratio_samples);
    const kl_samples = try allocator.alloc(f64, samples);
    defer allocator.free(kl_samples);

    var rng_state: u64 = bootstrap_seed;
    const n_u64: u64 = @intCast(n);
    const n_f: f64 = @floatFromInt(n);
    for (0..samples) |s| {
        var sum_base: f64 = 0.0;
        var sum_quant: f64 = 0.0;
        var sum_kl: f64 = 0.0;
        var filled: usize = 0;
        while (filled < n) {
            const offset: usize = @intCast(splitmix64(&rng_state) % n_u64);
            const len = @min(bootstrap_block_tokens, n - filled);
            sum_base += PrefixSums.blockSum(prefixes.base, offset, len, n);
            sum_quant += PrefixSums.blockSum(prefixes.quant, offset, len, n);
            sum_kl += PrefixSums.blockSum(prefixes.kl, offset, len, n);
            filled += len;
        }
        ratio_samples[s] = @exp((sum_quant - sum_base) / n_f);
        kl_samples[s] = sum_kl / n_f;
    }
    std.mem.sort(f64, ratio_samples, {}, std.sort.asc(f64));
    std.mem.sort(f64, kl_samples, {}, std.sort.asc(f64));
    return .{
        .ppl_ratio_ci95 = .{ .low = quantile(ratio_samples, 0.025), .high = quantile(ratio_samples, 0.975) },
        .mean_kl_ci95 = .{ .low = quantile(kl_samples, 0.025), .high = quantile(kl_samples, 0.975) },
    };
}

/// Upper bound on LFM3 text-backbone weights `loadWeights` consumes (matches `engine.zig`).
const weights_budget: usize = 3584 * 1024 * 1024;
/// Tokens forwarded per `Runner.forward` call; also `Runner`'s `max_m` activation bound.
const forward_chunk_max: u32 = 512;
/// Rows per `allLogits` call and host/device staging buffer (`64 * 128k * 4 B = 32 MiB` each).
const logit_chunk_rows: u32 = 64;

const RowSummary = struct {
    lse: f64,
    top1: u32,
};

fn rowSummary(logits: []const f32) RowSummary {
    std.debug.assert(logits.len > 0);
    var max_v: f32 = logits[0];
    var top1: u32 = 0;
    for (logits, 0..) |x, i| {
        if (x > max_v) {
            max_v = x;
            top1 = @intCast(i);
        }
    }
    const max_f: f64 = @as(f64, max_v);
    var sum: f64 = 0.0;
    for (logits) |x| sum += @exp(@as(f64, x) - max_f);
    return .{ .lse = max_f + @log(sum), .top1 = top1 };
}

fn nllFor(lse: f64, logits: []const f32, target: u32) f64 {
    return lse - @as(f64, logits[@as(usize, target)]);
}

fn rowKl(base: []const f32, base_lse: f64, quant: []const f32, quant_lse: f64) f64 {
    std.debug.assert(base.len == quant.len);
    var kl: f64 = 0.0;
    for (base, quant) |b, q| {
        const logp_base = @as(f64, b) - base_lse;
        const p_base = @exp(logp_base);
        const logp_quant = @as(f64, q) - quant_lse;
        kl += p_base * (logp_base - logp_quant);
    }
    return kl;
}

fn buildReport(
    n_tokens: usize,
    base_nll_sum: f64,
    quant_nll_sum: f64,
    kl_sum: f64,
    top1_matches: usize,
    profile: Profile,
    ratio_ci95: Ci95,
    kl_ci95: Ci95,
    bootstrap_samples: usize,
    a8_simulation: bool,
) Report {
    std.debug.assert(n_tokens > 0);
    const n: f64 = @floatFromInt(n_tokens);
    const ppl_base = @exp(base_nll_sum / n);
    const ppl_quant = @exp(quant_nll_sum / n);
    return .{
        .ppl_base = ppl_base,
        .ppl_quant = ppl_quant,
        .ppl_ratio = ppl_quant / ppl_base,
        .mean_kl = kl_sum / n,
        .top1_agree = @as(f64, @floatFromInt(top1_matches)) / n,
        .n_tokens = n_tokens,
        .profile = profile,
        .ppl_ratio_ci95 = ratio_ci95,
        .mean_kl_ci95 = kl_ci95,
        .bootstrap_samples = bootstrap_samples,
        .a8_simulation = a8_simulation,
    };
}

fn appendReportJson(allocator: std.mem.Allocator, buf: *std.ArrayList(u8), report: Report) !void {
    const p = report.profile;
    try buf.appendSlice(allocator, "{\n");
    try buf.print(allocator, "  \"profile\": \"{s}-{s}\",\n", .{ p.target_bpw.label(), p.activation.label() });
    try buf.print(allocator, "  \"target_bpw\": {s},\n", .{p.target_bpw.label()});
    try buf.print(allocator, "  \"activation\": \"{s}\",\n", .{p.activation.label()});
    try buf.print(allocator, "  \"tier\": \"{s}\",\n", .{p.tier.label()});
    try buf.appendSlice(allocator, "  \"thresholds\": {\n");
    try buf.print(allocator, "    \"max_ppl_ratio\": {d},\n", .{p.max_ppl_ratio});
    try buf.print(allocator, "    \"max_mean_kl\": {d},\n", .{p.max_mean_kl});
    try buf.print(allocator, "    \"min_top1_agree\": {d}\n", .{p.min_top1_agree});
    try buf.appendSlice(allocator, "  },\n");
    try buf.print(allocator, "  \"ppl_base\": {d},\n", .{report.ppl_base});
    try buf.print(allocator, "  \"ppl_quant\": {d},\n", .{report.ppl_quant});
    try buf.print(allocator, "  \"ppl_ratio\": {d},\n", .{report.ppl_ratio});
    try buf.print(allocator, "  \"ppl_ratio_ci95\": [{d}, {d}],\n", .{ report.ppl_ratio_ci95.low, report.ppl_ratio_ci95.high });
    try buf.print(allocator, "  \"mean_kl\": {d},\n", .{report.mean_kl});
    try buf.print(allocator, "  \"mean_kl_ci95\": [{d}, {d}],\n", .{ report.mean_kl_ci95.low, report.mean_kl_ci95.high });
    try buf.print(allocator, "  \"top1_agree\": {d},\n", .{report.top1_agree});
    try buf.print(allocator, "  \"n_tokens\": {d},\n", .{report.n_tokens});
    try buf.print(allocator, "  \"bootstrap_samples\": {d},\n", .{report.bootstrap_samples});
    try buf.print(allocator, "  \"a8_simulation\": {s},\n", .{if (report.a8_simulation) "true" else "false"});
    try buf.print(allocator, "  \"pass\": {s}\n", .{if (passesThresholds(report)) "true" else "false"});
    try buf.appendSlice(allocator, "}\n");
}

fn writeJsonFile(io: std.Io, allocator: std.mem.Allocator, path: []const u8, report: Report) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    try appendReportJson(allocator, &buf, report);
    if (std.fs.path.isAbsolute(path)) {
        const file = try std.Io.Dir.createFileAbsolute(io, path, .{});
        defer file.close(io);
        try file.writeStreamingAll(io, buf.items);
    } else {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = buf.items });
    }
}

const ModelRunner = struct {
    arena: arena_mod.VramArena,
    rn: runner.Runner,
    st: runner.SeqState,
    h: arena_mod.VramSlice,
    logits_dev: arena_mod.VramSlice,

    fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: runner.Kernels,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        num_tokens: usize,
        max_m: u32,
        logit_rows: u32,
    ) !ModelRunner {
        const arena_bytes = weights_budget +
            runner.Runner.bytes(max_m, 1) +
            runner.SeqState.bytes(@intCast(num_tokens)) +
            @as(usize, max_m) * C.hidden * 2 +
            @as(usize, logit_rows) * C.vocab_size * 4 +
            64 * 1024 * 1024;
        var arena = try arena_mod.VramArena.init(device, 0, arena_bytes, mem_kind);
        errdefer arena.deinit(device);
        var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
        defer pack.deinit();
        const w = try runner.loadWeights(allocator, device, &arena, &pack);
        var rn = try runner.Runner.init(allocator, device, q, sig, k, w, &arena, max_m, 1);
        errdefer rn.deinit();
        const st = try runner.SeqState.init(allocator, device, &arena, @intCast(num_tokens));
        const h = try arena.alloc(@as(usize, max_m) * C.hidden * 2, 256);
        const logits_dev = try arena.alloc(@as(usize, logit_rows) * C.vocab_size * 4, 256);
        return .{
            .arena = arena,
            .rn = rn,
            .st = st,
            .h = h,
            .logits_dev = logits_dev,
        };
    }

    fn deinit(self: *ModelRunner, device: hal.DeviceHAL) void {
        self.rn.deinit();
        self.arena.deinit(device);
    }
};

fn streamModelLogits(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: runner.Kernels,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    ids: []const u32,
    max_m: u32,
    logit_rows: u32,
    context: anytype,
    comptime on_rows: anytype,
) !void {
    var model = try ModelRunner.init(allocator, device, q, sig, k, mem_kind, pack_path, ids.len, max_m, logit_rows);
    defer model.deinit(device);

    const chunk_host = try allocator.alloc(f32, @as(usize, logit_rows) * C.vocab_size);
    defer allocator.free(chunk_host);

    const total = ids.len;
    const n_pred = total - 1;
    const max_m_usize: usize = max_m;
    const num_chunks = (total + max_m_usize - 1) / max_m_usize;
    const chunk_len = (total + num_chunks - 1) / num_chunks;

    var pos: usize = 0;
    while (pos < total) {
        const m = @min(chunk_len, total - pos);
        try model.rn.embed(&model.arena, ids[pos .. pos + m], model.h.va);
        try model.rn.forward(&model.st, model.h.va, @intCast(m), @intCast(pos), null);

        const predict_end = @min(pos + m, n_pred);
        if (pos < predict_end) {
            const n_use = predict_end - pos;
            var done: usize = 0;
            while (done < n_use) {
                const n = @min(@as(usize, logit_rows), n_use - done);
                const rows_va = model.h.va + @as(u64, done) * C.hidden * 2;
                try model.rn.allLogits(rows_va, @intCast(n), model.logits_dev.va);
                try model.rn.sync();
                const logits = chunk_host[0 .. n * C.vocab_size];
                try model.arena.copyOut(device, std.mem.sliceAsBytes(logits), model.logits_dev);
                try on_rows(context, pos + done, logits);
                done += n;
            }
        }
        pos += m;
    }
}

const BaseCollector = struct {
    ids: []const u32,
    base_logits: []f32,
    base_lse: []f64,
    base_top1: []u32,
    base_nll: []f64,
    base_nll_sum: f64 = 0.0,
    vocab_size: usize,

    fn onRows(self: *BaseCollector, row_start: usize, logits: []const f32) !void {
        std.debug.assert(logits.len % self.vocab_size == 0);
        const n = logits.len / self.vocab_size;
        for (0..n) |i| {
            const t = row_start + i;
            const row = logits[i * self.vocab_size ..][0..self.vocab_size];
            const summary = rowSummary(row);
            const target = self.ids[t + 1];
            const nll = nllFor(summary.lse, row, target);
            self.base_lse[t] = summary.lse;
            self.base_top1[t] = summary.top1;
            self.base_nll[t] = nll;
            self.base_nll_sum += nll;
            @memcpy(self.base_logits[t * self.vocab_size ..][0..self.vocab_size], row);
        }
    }
};

const QuantCollector = struct {
    ids: []const u32,
    base_logits: []const f32,
    base_lse: []const f64,
    base_top1: []const u32,
    quant_nll: []f64,
    row_kl: []f64,
    quant_nll_sum: f64 = 0.0,
    kl_sum: f64 = 0.0,
    top1_matches: usize = 0,
    vocab_size: usize,

    fn onRows(self: *QuantCollector, row_start: usize, logits: []const f32) !void {
        std.debug.assert(logits.len % self.vocab_size == 0);
        const n = logits.len / self.vocab_size;
        for (0..n) |i| {
            const t = row_start + i;
            const qrow = logits[i * self.vocab_size ..][0..self.vocab_size];
            const qsum = rowSummary(qrow);
            const target = self.ids[t + 1];
            const qnll = nllFor(qsum.lse, qrow, target);
            const brow = self.base_logits[t * self.vocab_size ..][0..self.vocab_size];
            const kl = @max(0.0, rowKl(brow, self.base_lse[t], qrow, qsum.lse));
            self.quant_nll[t] = qnll;
            self.row_kl[t] = kl;
            self.quant_nll_sum += qnll;
            self.kl_sum += kl;
            if (qsum.top1 == self.base_top1[t]) self.top1_matches += 1;
        }
    }
};

pub fn validateMinTokens(ids_len: usize, min_tokens: usize) !usize {
    if (ids_len < 2) return error.TooFewTokens;
    const n_pred = ids_len - 1;
    if (n_pred < min_tokens) return error.TooFewTokens;
    return n_pred;
}

pub fn evaluate(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    base_pack: []const u8,
    quant_pack: []const u8,
    ids: []const u32,
    out_json_path: ?[]const u8,
    out: *std.Io.Writer,
) !Report {
    return evaluateWithOptions(allocator, io, device, q, sig, hsaco_dir, mem_kind, base_pack, quant_pack, ids, .{}, out_json_path, out);
}

pub fn evaluateWithOptions(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    base_pack: []const u8,
    quant_pack: []const u8,
    ids: []const u32,
    opts: Options,
    out_json_path: ?[]const u8,
    out: *std.Io.Writer,
) !Report {
    if (ids.len < 2) return error.TooFewTokens;
    if (ids.len > std.math.maxInt(u32)) return error.TooManyTokens;
    for (ids) |id| {
        if (id >= C.vocab_size) return error.InvalidTokenId;
    }
    const n_pred = ids.len - 1;
    if (n_pred < opts.min_tokens) {
        try out.print("Error: quality evaluation requires at least {d} scored tokens (--min-tokens), got {d}\n", .{ opts.min_tokens, n_pred });
        try out.flush();
        return error.TooFewTokens;
    }
    if (opts.bootstrap_samples == 0) return error.InvalidBootstrapSamples;

    const profile = selectProfile(opts.target_bpw, opts.activation, opts.gate_tier);
    const a8_simulation = opts.activation == .a8;
    var a8_guard: A8SimEnvGuard = .{};
    if (a8_simulation) {
        try requireA8Available(a8SimAvailable(), out);
        try a8_guard.activate(allocator);
    }
    defer a8_guard.deinit();

    const max_m: u32 = @intCast(@min(ids.len, @as(usize, forward_chunk_max)));
    const logit_rows: u32 = @intCast(@min(@as(usize, max_m), @min(@as(usize, logit_chunk_rows), n_pred)));
    const vocab_size: usize = C.vocab_size;

    const k = try runner.loadKernels(allocator, io, device, hsaco_dir);

    const base_total = try std.math.mul(usize, n_pred, vocab_size);
    const base_logits = try allocator.alloc(f32, base_total);
    defer allocator.free(base_logits);
    const base_lse = try allocator.alloc(f64, n_pred);
    defer allocator.free(base_lse);
    const base_top1 = try allocator.alloc(u32, n_pred);
    defer allocator.free(base_top1);
    const base_nll = try allocator.alloc(f64, n_pred);
    defer allocator.free(base_nll);
    const quant_nll = try allocator.alloc(f64, n_pred);
    defer allocator.free(quant_nll);
    const row_kl = try allocator.alloc(f64, n_pred);
    defer allocator.free(row_kl);

    var base_ctx = BaseCollector{
        .ids = ids,
        .base_logits = base_logits,
        .base_lse = base_lse,
        .base_top1 = base_top1,
        .base_nll = base_nll,
        .vocab_size = vocab_size,
    };
    try streamModelLogits(allocator, device, q, sig, k, mem_kind, base_pack, ids, max_m, logit_rows, &base_ctx, BaseCollector.onRows);
    try out.print("[lfm3-ppl] base pass done: {d} scored tokens\n", .{n_pred});
    try out.flush();

    var quant_ctx = QuantCollector{
        .ids = ids,
        .base_logits = base_logits,
        .base_lse = base_lse,
        .base_top1 = base_top1,
        .quant_nll = quant_nll,
        .row_kl = row_kl,
        .vocab_size = vocab_size,
    };
    try streamModelLogits(allocator, device, q, sig, k, mem_kind, quant_pack, ids, max_m, logit_rows, &quant_ctx, QuantCollector.onRows);

    const boot = try blockBootstrapCi(allocator, base_nll, quant_nll, row_kl, opts.bootstrap_samples);
    const report = buildReport(
        n_pred,
        base_ctx.base_nll_sum,
        quant_ctx.quant_nll_sum,
        quant_ctx.kl_sum,
        quant_ctx.top1_matches,
        profile,
        boot.ppl_ratio_ci95,
        boot.mean_kl_ci95,
        opts.bootstrap_samples,
        a8_simulation,
    );
    const pass = passesThresholds(report);
    if (out_json_path) |path| {
        try writeJsonFile(io, allocator, path, report);
    }
    try out.print(
        "[lfm3-ppl] profile={s}-{s} activation={s} tier={s} a8_simulation={s} n_tokens={d} ppl_base={d:.6} ppl_quant={d:.6} ppl_ratio={d:.6} ppl_ratio_ci95=[{d:.6},{d:.6}] mean_kl={d:.6} mean_kl_ci95=[{d:.6},{d:.6}] top1_agree={d:.6} pass={s}\n",
        .{
            report.profile.target_bpw.label(),
            report.profile.activation.label(),
            report.profile.activation.label(),
            report.profile.tier.label(),
            if (report.a8_simulation) "true" else "false",
            report.n_tokens,
            report.ppl_base,
            report.ppl_quant,
            report.ppl_ratio,
            report.ppl_ratio_ci95.low,
            report.ppl_ratio_ci95.high,
            report.mean_kl,
            report.mean_kl_ci95.low,
            report.mean_kl_ci95.high,
            report.top1_agree,
            if (pass) "true" else "false",
        },
    );
    try out.flush();
    return report;
}

test "ppl math on synthetic logits" {
    const base = [_]f32{ 0.0, 0.0 };
    const quant = [_]f32{ @as(f32, @floatCast(@log(@as(f64, 3.0)))), 0.0 };

    const bs = rowSummary(&base);
    const qs = rowSummary(&quant);
    try std.testing.expectApproxEqAbs(@log(@as(f64, 2.0)), bs.lse, 1e-12);
    try std.testing.expectEqual(@as(u32, 0), bs.top1);
    try std.testing.expectApproxEqAbs(@log(@as(f64, 4.0)), qs.lse, 1e-6);
    try std.testing.expectEqual(@as(u32, 0), qs.top1);
    try std.testing.expectApproxEqAbs(@log(@as(f64, 2.0)), nllFor(bs.lse, &base, 1), 1e-12);
    try std.testing.expectApproxEqAbs(@log(@as(f64, 4.0)), nllFor(qs.lse, &quant, 1), 1e-6);
    try std.testing.expectApproxEqAbs(0.5 * @log(@as(f64, 4.0 / 3.0)), rowKl(&base, bs.lse, &quant, qs.lse), 1e-6);
}

test "report aggregation, thresholds, and JSON" {
    const allocator = std.testing.allocator;

    // Row 0: base [0, 0], quant [0, 0], target 0 -> nll ln2 / ln2, KL 0, top1 agree.
    // Row 1: base [0, 0], quant [0, ln3], target 1 -> nll ln2 / ln(4/3), KL 0.5*ln(4/3), top1 disagree (0 vs 1).
    const base = [_]f32{ 0.0, 0.0 };
    const quant0 = [_]f32{ 0.0, 0.0 };
    const quant1 = [_]f32{ 0.0, @as(f32, @floatCast(@log(@as(f64, 3.0)))) };

    var base_nll_sum: f64 = 0.0;
    var quant_nll_sum: f64 = 0.0;
    var kl_sum: f64 = 0.0;
    var top1_matches: usize = 0;
    const bs = rowSummary(&base);
    const rows = [_]struct { q: []const f32, target: u32 }{
        .{ .q = &quant0, .target = 0 },
        .{ .q = &quant1, .target = 1 },
    };
    for (rows) |row| {
        const qs = rowSummary(row.q);
        base_nll_sum += nllFor(bs.lse, &base, row.target);
        quant_nll_sum += nllFor(qs.lse, row.q, row.target);
        kl_sum += @max(0.0, rowKl(&base, bs.lse, row.q, qs.lse));
        if (bs.top1 == qs.top1) top1_matches += 1;
    }

    const profile = selectProfile(.bpw_3_0, .a16, .production);
    const report = buildReport(
        2,
        base_nll_sum,
        quant_nll_sum,
        kl_sum,
        top1_matches,
        profile,
        .{ .low = 0.8, .high = 0.85 },
        .{ .low = 0.06, .high = 0.08 },
        16,
        false,
    );
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), report.ppl_base, 1e-12);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 8.0 / 3.0)), report.ppl_quant, 1e-6);
    try std.testing.expectApproxEqAbs(@sqrt(@as(f64, 2.0 / 3.0)), report.ppl_ratio, 1e-6);
    try std.testing.expectApproxEqAbs(0.25 * @log(@as(f64, 4.0 / 3.0)), report.mean_kl, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), report.top1_agree, 1e-12);
    try std.testing.expectEqual(@as(usize, 2), report.n_tokens);
    try std.testing.expectEqual(profile, report.profile);
    try std.testing.expect(!passesThresholds(report));

    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    try appendReportJson(allocator, &buf, report);
    inline for (.{
        "profile",
        "target_bpw",
        "activation",
        "tier",
        "thresholds",
        "max_ppl_ratio",
        "max_mean_kl",
        "min_top1_agree",
        "ppl_base",
        "ppl_quant",
        "ppl_ratio",
        "ppl_ratio_ci95",
        "mean_kl",
        "mean_kl_ci95",
        "top1_agree",
        "n_tokens",
        "bootstrap_samples",
        "a8_simulation",
        "pass",
    }) |key| {
        try std.testing.expect(std.mem.indexOf(u8, buf.items, key) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"a8_simulation\": false") != null);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"pass\": false") != null);

    const good = Report{
        .ppl_base = 2.0,
        .ppl_quant = 2.1,
        .ppl_ratio = 1.05,
        .mean_kl = 0.02,
        .top1_agree = 0.95,
        .n_tokens = 100,
        .profile = profile,
        .ppl_ratio_ci95 = .{ .low = 1.0, .high = 1.08 },
        .mean_kl_ci95 = .{ .low = 0.01, .high = 0.09 },
        .bootstrap_samples = 1000,
        .a8_simulation = false,
    };
    try std.testing.expect(passesThresholds(good));
    buf.clearRetainingCapacity();
    try appendReportJson(allocator, &buf, good);
    try std.testing.expect(std.mem.indexOf(u8, buf.items, "\"pass\": true") != null);
}

test "writeJsonFile writes report with pass field" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const out_path = try std.fmt.allocPrint(std.testing.allocator, "{s}/report.json", .{path_buf[0..dir_len]});
    defer std.testing.allocator.free(out_path);
    const report = Report{
        .ppl_base = 2.0,
        .ppl_quant = 2.1,
        .ppl_ratio = 1.05,
        .mean_kl = 0.02,
        .top1_agree = 0.95,
        .n_tokens = 7,
        .profile = selectProfile(.bpw_3_0, .a16, .production),
        .ppl_ratio_ci95 = .{ .low = 1.0, .high = 1.1 },
        .mean_kl_ci95 = .{ .low = 0.01, .high = 0.03 },
        .bootstrap_samples = 1000,
        .a8_simulation = false,
    };
    try writeJsonFile(std.testing.io, std.testing.allocator, out_path, report);
    const raw = try tmp.dir.readFileAlloc(std.testing.io, "report.json", std.testing.allocator, .limited(64 * 1024));
    defer std.testing.allocator.free(raw);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"n_tokens\": 7") != null);
    try std.testing.expect(std.mem.indexOf(u8, raw, "\"pass\": true") != null);
}

test "profile selection maps bitrate, activation, and tier to thresholds" {
    const Case = struct {
        bpw: TargetBpw,
        activation: Activation,
        tier: GateTier,
        ratio: f64,
        kl: f64,
        top1: f64,
    };
    const cases = [_]Case{
        .{ .bpw = .bpw_3_0, .activation = .a16, .tier = .production, .ratio = 1.06, .kl = 0.08, .top1 = 0.90 },
        .{ .bpw = .bpw_3_0, .activation = .a16, .tier = .near, .ratio = 1.03, .kl = 0.03, .top1 = 0.94 },
        .{ .bpw = .bpw_2_75, .activation = .a16, .tier = .production, .ratio = 1.10, .kl = 0.12, .top1 = 0.85 },
        .{ .bpw = .bpw_2_75, .activation = .a16, .tier = .near, .ratio = 1.06, .kl = 0.06, .top1 = 0.90 },
        .{ .bpw = .bpw_3_0, .activation = .a8, .tier = .production, .ratio = 1.08, .kl = 0.10, .top1 = 0.88 },
        .{ .bpw = .bpw_3_0, .activation = .a8, .tier = .near, .ratio = 1.05, .kl = 0.05, .top1 = 0.92 },
        .{ .bpw = .bpw_2_75, .activation = .a8, .tier = .production, .ratio = 1.15, .kl = 0.18, .top1 = 0.80 },
        .{ .bpw = .bpw_2_75, .activation = .a8, .tier = .near, .ratio = 1.10, .kl = 0.10, .top1 = 0.86 },
    };
    for (cases) |c| {
        const p = selectProfile(c.bpw, c.activation, c.tier);
        try std.testing.expectEqual(c.bpw, p.target_bpw);
        try std.testing.expectEqual(c.activation, p.activation);
        try std.testing.expectEqual(c.tier, p.tier);
        try std.testing.expectEqual(c.ratio, p.max_ppl_ratio);
        try std.testing.expectEqual(c.kl, p.max_mean_kl);
        try std.testing.expectEqual(c.top1, p.min_top1_agree);
    }

    try std.testing.expectEqual(TargetBpw.bpw_2_75, try TargetBpw.parse("2.75"));
    try std.testing.expectEqual(TargetBpw.bpw_3_0, try TargetBpw.parse("3.0"));
    try std.testing.expectError(error.InvalidArgs, TargetBpw.parse("2.5"));
    try std.testing.expectEqual(Activation.a8, try Activation.parse("a8"));
    try std.testing.expectError(error.InvalidArgs, Activation.parse("a4"));
    try std.testing.expectEqual(GateTier.near, try GateTier.parse("near"));
    try std.testing.expectError(error.InvalidArgs, GateTier.parse("strict"));
}

test "threshold boundaries are inclusive and profile-specific" {
    const prod = selectProfile(.bpw_3_0, .a16, .production);
    try std.testing.expect(evaluateThresholds(prod, 1.06, 0.08, 0.90));
    try std.testing.expect(!evaluateThresholds(prod, 1.06 + 1e-9, 0.08, 0.90));
    try std.testing.expect(!evaluateThresholds(prod, 1.06, 0.08 + 1e-9, 0.90));
    try std.testing.expect(!evaluateThresholds(prod, 1.06, 0.08, 0.90 - 1e-9));

    const near = selectProfile(.bpw_3_0, .a16, .near);
    try std.testing.expect(!evaluateThresholds(near, 1.06, 0.08, 0.90));
    try std.testing.expect(evaluateThresholds(near, 1.03, 0.03, 0.94));
    try std.testing.expect(!evaluateThresholds(near, 1.03 + 1e-9, 0.03, 0.94));

    const a8_prod = selectProfile(.bpw_2_75, .a8, .production);
    try std.testing.expect(evaluateThresholds(a8_prod, 1.15, 0.18, 0.80));
    try std.testing.expect(!evaluateThresholds(a8_prod, 1.15 + 1e-9, 0.18, 0.80));
    try std.testing.expect(!evaluateThresholds(a8_prod, 1.15, 0.18 + 1e-9, 0.80));
    try std.testing.expect(!evaluateThresholds(a8_prod, 1.15, 0.18, 0.80 - 1e-9));
}

test "block bootstrap is deterministic with 64-token blocks" {
    const allocator = std.testing.allocator;
    var base: [192]f64 = undefined;
    var quant: [192]f64 = undefined;
    var kl: [192]f64 = undefined;
    for (0..192) |i| {
        base[i] = 1.0 + @as(f64, @floatFromInt(i % 7)) * 0.01;
        quant[i] = base[i] + 0.05 + @as(f64, @floatFromInt(i % 11)) * 0.002;
        kl[i] = 0.01 + @as(f64, @floatFromInt(i % 5)) * 0.004;
    }
    const a = try blockBootstrapCi(allocator, &base, &quant, &kl, 256);
    const b = try blockBootstrapCi(allocator, &base, &quant, &kl, 256);
    try std.testing.expectEqual(a.ppl_ratio_ci95.low, b.ppl_ratio_ci95.low);
    try std.testing.expectEqual(a.ppl_ratio_ci95.high, b.ppl_ratio_ci95.high);
    try std.testing.expectEqual(a.mean_kl_ci95.low, b.mean_kl_ci95.low);
    try std.testing.expectEqual(a.mean_kl_ci95.high, b.mean_kl_ci95.high);
    try std.testing.expect(a.ppl_ratio_ci95.low <= a.ppl_ratio_ci95.high);
    try std.testing.expect(a.mean_kl_ci95.low <= a.mean_kl_ci95.high);
    try std.testing.expect(a.ppl_ratio_ci95.low > 1.0);

    // One full 64-token block with one sample equals the exact full-circle statistic.
    const one = try blockBootstrapCi(allocator, base[0..64], quant[0..64], kl[0..64], 1);
    var mean_diff: f64 = 0.0;
    var mean_kl: f64 = 0.0;
    for (0..64) |i| {
        mean_diff += (quant[i] - base[i]) / 64.0;
        mean_kl += kl[i] / 64.0;
    }
    try std.testing.expectApproxEqAbs(@exp(mean_diff), one.ppl_ratio_ci95.low, 1e-9);
    try std.testing.expectApproxEqAbs(@exp(mean_diff), one.ppl_ratio_ci95.high, 1e-9);
    try std.testing.expectApproxEqAbs(mean_kl, one.mean_kl_ci95.low, 1e-9);
    try std.testing.expectApproxEqAbs(mean_kl, one.mean_kl_ci95.high, 1e-9);
    try std.testing.expectError(error.InvalidBootstrapSamples, blockBootstrapCi(allocator, &base, &quant, &kl, 0));
}

test "min-tokens is enforced before scoring" {
    try std.testing.expectEqual(@as(usize, 100), try validateMinTokens(101, 100));
    try std.testing.expectError(error.TooFewTokens, validateMinTokens(100, 100));
    try std.testing.expectError(error.TooFewTokens, validateMinTokens(1, 0));

    var out_buf: [512]u8 = undefined;
    var out = std.Io.Writer.fixed(&out_buf);
    const ids: [100]u32 = @splat(0);
    try std.testing.expectError(error.TooFewTokens, evaluateWithOptions(
        std.testing.allocator,
        std.testing.io,
        undefined,
        undefined,
        undefined,
        "",
        undefined,
        "base.hix2pack",
        "quant.hix2pack",
        &ids,
        .{ .min_tokens = 101, .bootstrap_samples = 8 },
        null,
        &out,
    ));
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "--min-tokens") != null);
}

test "a8 activation fails explicitly when the A8 path is unavailable" {
    var out_buf: [512]u8 = undefined;
    var out = std.Io.Writer.fixed(&out_buf);
    try requireA8Available(true, &out);
    try std.testing.expectEqual(@as(usize, 0), out.end);
    try std.testing.expectError(error.A8SimulationUnavailable, requireA8Available(false, &out));
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "A8 simulation path is unavailable") != null);
}

test "A8 sim env guard sets HIX2_A8_SIM=1 and restores previous value" {
    const allocator = std.testing.allocator;
    const before_ptr = std.c.getenv(a8_sim_env);
    const before = if (before_ptr) |p| try allocator.dupeSentinel(u8, std.mem.span(p), 0) else null;
    defer {
        if (before) |v| {
            _ = setenv(a8_sim_env, v.ptr, 1);
            allocator.free(v);
        } else {
            _ = unsetenv(a8_sim_env);
        }
    }

    var guard = A8SimEnvGuard{};
    try guard.activate(allocator);
    try std.testing.expectEqualStrings("1", envGet(a8_sim_env).?);
    guard.deinit();
    if (before) |v| {
        try std.testing.expectEqualStrings(std.mem.span(v.ptr), envGet(a8_sim_env).?);
    } else {
        try std.testing.expect(envGet(a8_sim_env) == null);
    }
}
