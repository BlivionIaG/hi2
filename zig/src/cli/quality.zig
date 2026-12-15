//! `hix2 quality`: base-vs-quant LFM3 perplexity/KL/top-1 quality gate.
//!
//! Input preparation happens before GPU initialization so missing/empty tokenizer or corpus
//! inputs fail without touching the device. Evaluation itself delegates to `model/lfm3/ppl.zig`.
const std = @import("std");
const hal = @import("../hal/hal.zig");
const tokenizer = @import("../loader/tokenizer.zig");
const ppl = @import("../model/lfm3/ppl.zig");

pub const Options = ppl.Options;

var configured_options: Options = .{};

pub fn setOptions(opts: Options) void {
    configured_options = opts;
}

pub fn getOptions() Options {
    return configured_options;
}

pub fn resetOptions() void {
    configured_options = .{};
}

const max_corpus_bytes: usize = 256 * 1024 * 1024;

pub const Inputs = struct {
    ids: []u32,

    pub fn deinit(self: *Inputs, allocator: std.mem.Allocator) void {
        allocator.free(self.ids);
    }
};

pub fn checkMinTokens(n_ids: usize, min_tokens: usize, out: *std.Io.Writer) !void {
    if (n_ids < 2) return;
    const scored = n_ids - 1;
    if (scored < min_tokens) {
        try out.print("Error: corpus has {d} scored token(s), below --min-tokens {d}\n", .{ scored, min_tokens });
        return error.InvalidArgs;
    }
}

/// Read + encode `--text` with `--tokenizer` and apply `--max-tokens` truncation.
/// All user-facing failures are printed to `out` before returning `error.InvalidArgs`.
pub fn loadInputs(
    allocator: std.mem.Allocator,
    io: std.Io,
    tokenizer_path: []const u8,
    text_path: []const u8,
    max_tokens: ?usize,
    out: *std.Io.Writer,
) !Inputs {
    const text = std.Io.Dir.cwd().readFileAlloc(io, text_path, allocator, .limited(max_corpus_bytes)) catch |err| {
        try out.print("Error: failed to read --text corpus '{s}': {s}\n", .{ text_path, @errorName(err) });
        return error.InvalidArgs;
    };
    defer allocator.free(text);

    if (std.mem.trim(u8, text, " \t\r\n").len == 0) {
        try out.print("Error: --text corpus is empty: '{s}'\n", .{text_path});
        return error.InvalidArgs;
    }

    var tok = tokenizer.BpeTokenizer.loadFromFile(allocator, tokenizer_path) catch |err| {
        try out.print("Error: failed to load --tokenizer '{s}': {s} (expected HuggingFace tokenizer.json)\n", .{ tokenizer_path, @errorName(err) });
        return error.InvalidArgs;
    };
    defer tok.deinit();

    const encoded = tok.encode(allocator, text, true) catch |err| {
        try out.print("Error: failed to encode --text corpus '{s}' with --tokenizer '{s}': {s}\n", .{ text_path, tokenizer_path, @errorName(err) });
        return error.InvalidArgs;
    };

    const min_tokens = configured_options.min_tokens;
    if (max_tokens) |limit| {
        if (encoded.len > limit) {
            const trimmed = allocator.dupe(u32, encoded[0..limit]) catch |err| {
                allocator.free(encoded);
                return err;
            };
            allocator.free(encoded);
            if (trimmed.len < 2) {
                try out.print("Error: --text corpus '{s}' has fewer than 2 tokens after --max-tokens {d}\n", .{ text_path, limit });
                allocator.free(trimmed);
                return error.InvalidArgs;
            }
            checkMinTokens(trimmed.len, min_tokens, out) catch |err| {
                allocator.free(trimmed);
                return err;
            };
            return .{ .ids = trimmed };
        }
    }

    if (encoded.len < 2) {
        try out.print("Error: --text corpus '{s}' encoded to {d} token(s); quality evaluation requires at least 2 tokens\n", .{ text_path, encoded.len });
        allocator.free(encoded);
        return error.InvalidArgs;
    }
    checkMinTokens(encoded.len, min_tokens, out) catch |err| {
        allocator.free(encoded);
        return err;
    };
    return .{ .ids = encoded };
}

pub fn passesThresholds(report: ppl.Report) bool {
    return ppl.passesThresholds(report);
}

pub fn run(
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
    out_path: ?[]const u8,
    out: *std.Io.Writer,
) !ppl.Report {
    return runWithOptions(
        allocator,
        io,
        device,
        q,
        sig,
        hsaco_dir,
        mem_kind,
        base_pack,
        quant_pack,
        ids,
        configured_options,
        out_path,
        out,
    );
}

pub fn runWithOptions(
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
    out_path: ?[]const u8,
    out: *std.Io.Writer,
) !ppl.Report {
    const report = try ppl.evaluateWithOptions(
        allocator,
        io,
        device,
        q,
        sig,
        hsaco_dir,
        mem_kind,
        base_pack,
        quant_pack,
        ids,
        opts,
        out_path,
        out,
    );

    const pass = passesThresholds(report);
    const p = report.profile;
    try out.print("[quality] profile={s} activation={s} tier={s} a8_simulation={s}\n", .{
        p.target_bpw.label(),
        p.activation.label(),
        p.tier.label(),
        if (report.a8_simulation) "true" else "false",
    });
    try out.print("[quality] ppl_base={d:.6} ppl_quant={d:.6} ppl_ratio={d:.6} ppl_ratio_ci95=[{d:.6}, {d:.6}]\n", .{
        report.ppl_base,
        report.ppl_quant,
        report.ppl_ratio,
        report.ppl_ratio_ci95.low,
        report.ppl_ratio_ci95.high,
    });
    try out.print("[quality] mean_kl={d:.6} mean_kl_ci95=[{d:.6}, {d:.6}] top1_agree={d:.6} n_tokens={d} bootstrap_samples={d}\n", .{
        report.mean_kl,
        report.mean_kl_ci95.low,
        report.mean_kl_ci95.high,
        report.top1_agree,
        report.n_tokens,
        report.bootstrap_samples,
    });
    try out.print(
        "[{s}] quality_gate pass={s} profile={s}-{s} activation={s} tier={s} (thresholds: ppl_ratio<={d:.2}, mean_kl<={d:.2}, top1_agree>={d:.2}) n_tokens={d}\n",
        .{
            if (pass) "PASS" else "FAIL",
            if (pass) "true" else "false",
            p.target_bpw.label(),
            p.activation.label(),
            p.activation.label(),
            p.tier.label(),
            p.max_ppl_ratio,
            p.max_mean_kl,
            p.min_top1_agree,
            report.n_tokens,
        },
    );
    try out.flush();

    if (!pass) return error.QualityGateFailed;
    return report;
}

test "loadInputs reports empty corpus and missing tokenizer clearly" {
    resetOptions();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "empty.txt", .data = " \n\t\n" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "corpus.txt", .data = "hello quality gate\n" });

    var empty_path_buf: [256]u8 = undefined;
    const empty_path = try std.fmt.bufPrint(&empty_path_buf, ".zig-cache/tmp/{s}/empty.txt", .{tmp.sub_path});
    var corpus_path_buf: [256]u8 = undefined;
    const corpus_path = try std.fmt.bufPrint(&corpus_path_buf, ".zig-cache/tmp/{s}/corpus.txt", .{tmp.sub_path});
    var missing_tok_buf: [256]u8 = undefined;
    const missing_tok = try std.fmt.bufPrint(&missing_tok_buf, ".zig-cache/tmp/{s}/missing-tokenizer.json", .{tmp.sub_path});

    {
        var out_buf: [512]u8 = undefined;
        var out = std.Io.Writer.fixed(&out_buf);
        try std.testing.expectError(error.InvalidArgs, loadInputs(std.testing.allocator, std.testing.io, missing_tok, empty_path, null, &out));
        try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "empty") != null);
    }
    {
        var out_buf: [512]u8 = undefined;
        var out = std.Io.Writer.fixed(&out_buf);
        try std.testing.expectError(error.InvalidArgs, loadInputs(std.testing.allocator, std.testing.io, missing_tok, corpus_path, null, &out));
        try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "tokenizer") != null);
    }
}

test "checkMinTokens rejects corpora below the configured minimum" {
    var out_buf: [512]u8 = undefined;
    var out = std.Io.Writer.fixed(&out_buf);
    try std.testing.expectError(error.InvalidArgs, checkMinTokens(100, 100, &out));
    try std.testing.expect(std.mem.indexOf(u8, out_buf[0..out.end], "--min-tokens") != null);
    try checkMinTokens(101, 100, &out);
    try checkMinTokens(2, 1, &out);
}

test "quality gate uses selected profile thresholds" {
    const prod = ppl.selectProfile(.bpw_3_0, .a16, .production);
    const at_boundary = ppl.Report{
        .ppl_base = 2.0,
        .ppl_quant = 2.12,
        .ppl_ratio = 1.06,
        .mean_kl = 0.08,
        .top1_agree = 0.90,
        .n_tokens = 100,
        .profile = prod,
        .ppl_ratio_ci95 = .{ .low = 1.02, .high = 1.09 },
        .mean_kl_ci95 = .{ .low = 0.05, .high = 0.09 },
        .bootstrap_samples = 1000,
        .a8_simulation = false,
    };
    try std.testing.expect(passesThresholds(at_boundary));

    var over = at_boundary;
    over.ppl_ratio = 1.07;
    try std.testing.expect(!passesThresholds(over));

    const near = ppl.selectProfile(.bpw_3_0, .a16, .near);
    var strict = at_boundary;
    strict.profile = near;
    try std.testing.expect(!passesThresholds(strict));
}
