// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! CLI entrypoint for `hi2-zig qad-qwen4` (`Qwen4-35B-A3B` HI2 v7 PTQ + QAD).
//!
//! Enforces:
//! - Balanced 15-domain real-corpus sampling (`calib_manifest.zig`)
//! - Strict `>= 524,288` real-token MoE floor (no production short-calib bypass)
//! - Final `10%` per-category tail strictly disjoint from PTQ/Fisher/QAD/final-KL
//! - Zero synthetic data in any runtime path
//! - Provenance metadata (`bundle_id`, `corpus_sha256`, `manifest_sha256`,
//!   per-domain train/eval token counts, `disjoint_verified: true`) in `qad.json`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const q4_cfg = @import("qwen4_config.zig");
const q4_model = @import("qad_qwen4_model.zig");
const q4_engine = @import("qad_qwen4_engine.zig");
const qad_eval = @import("qad_eval.zig");
const calib_m = @import("calib_manifest.zig");
const shards = @import("safetensors_shards");

pub const usage =
    \\usage: hi2-zig qad-qwen4 <bf16_model_dir> <corpus_curated_real_txt> <out_dir> [options]
    \\  --recipe 3.9|3.75|3.5|2.75  target HI2 v7 recipe (default: 3.9)
    \\  --steps N              layerwise QAD steps per layer (default: 200)
    \\  --batch N              sequences per micro-batch (default: 4)
    \\  --seq-len N            calibration window length (default: 2048)
    \\  --train-seqs N         stratified 15-domain train windows (default: 512 -> 1,048,576 tok)
    \\  --eval-seqs N          disjoint held-out tail eval windows (default: 8)
    \\  --rfs-a F              RFS-Act backward factor (default: 0.06)
    \\  --l2-reg F             PTQ trust-region L2 penalty (default: 0.01)
    \\  --eval-every N         keep-best val eval interval (default: 25)
    \\  --final-kl             run val-gated post-QAD frozen-code final KL calibration (disabled by default; not recommended)
    \\  --plan-only            verify config/shards and emit qad_plan.json without running QAD
    \\  --share-static-from D  APFS cp -c clone PLE/static shards from existing HI2 v7 dir
    \\  --manifest-sha HEX     corpus manifest SHA-256 recorded in qad.json provenance
    \\  --scratch DIR          scratch directory for ping-pong calibration stores
    \\  --report PATH          optional report JSON output path
    \\  --help                 show this help
    \\
;

pub const Options = struct {
    model_dir: []const u8 = "",
    corpus_path: []const u8 = "",
    out_dir: []const u8 = "",
    recipe: q4_cfg.Recipe = .bpw_390,
    steps: usize = 200,
    batch: usize = 4,
    seq_len: usize = 2048,
    train_seqs: usize = 512,
    eval_seqs: usize = 8,
    rfs_a: f64 = 0.06,
    l2_reg: f32 = 1e-2,
    eval_every: usize = 25,
    final_kl: bool = false,
    plan_only: bool = false,
    share_static_from: ?[]const u8 = null,
    manifest_sha: []const u8 = "unverified-local",
    scratch_dir: ?[]const u8 = null,
    report_path: ?[]const u8 = null,
};

pub const ParseResult = struct {
    help: bool = false,
    options: ?Options = null,
};

fn nextVal(args: []const []const u8, i: *usize, inline_v: ?[]const u8) ![]const u8 {
    if (inline_v) |v| {
        if (v.len == 0) return error.MissingOptionValue;
        return v;
    }
    if (i.* + 1 >= args.len) return error.MissingOptionValue;
    i.* += 1;
    return args[i.*];
}

pub fn parseArgs(raw_args: []const []const u8) !ParseResult {
    var opts = Options{};
    var pos: [3][]const u8 = undefined;
    var npos: usize = 0;

    var i: usize = 0;
    while (i < raw_args.len) : (i += 1) {
        const arg = raw_args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) return .{ .help = true };
        if (!std.mem.startsWith(u8, arg, "--")) {
            if (npos >= pos.len) return error.TooManyArguments;
            pos[npos] = arg;
            npos += 1;
            continue;
        }
        var name = arg[2..];
        var inline_v: ?[]const u8 = null;
        if (std.mem.indexOfScalar(u8, name, '=')) |eq| {
            inline_v = name[eq + 1 ..];
            name = name[0..eq];
        }
        if (std.mem.eql(u8, name, "recipe")) {
            opts.recipe = try q4_cfg.Recipe.parse(try nextVal(raw_args, &i, inline_v));
        } else if (std.mem.eql(u8, name, "steps")) {
            opts.steps = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidQadSteps;
        } else if (std.mem.eql(u8, name, "batch")) {
            opts.batch = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidBatch;
        } else if (std.mem.eql(u8, name, "seq-len") or std.mem.eql(u8, name, "seq_len")) {
            opts.seq_len = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidSeqLen;
        } else if (std.mem.eql(u8, name, "train-seqs") or std.mem.eql(u8, name, "train_seqs")) {
            opts.train_seqs = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidTrainSeqs;
        } else if (std.mem.eql(u8, name, "eval-seqs") or std.mem.eql(u8, name, "eval_seqs")) {
            opts.eval_seqs = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidEvalSeqs;
        } else if (std.mem.eql(u8, name, "rfs-a") or std.mem.eql(u8, name, "rfs_a")) {
            opts.rfs_a = std.fmt.parseFloat(f64, try nextVal(raw_args, &i, inline_v)) catch return error.InvalidRfsA;
        } else if (std.mem.eql(u8, name, "l2-reg") or std.mem.eql(u8, name, "l2_reg")) {
            opts.l2_reg = std.fmt.parseFloat(f32, try nextVal(raw_args, &i, inline_v)) catch return error.InvalidL2Reg;
        } else if (std.mem.eql(u8, name, "eval-every") or std.mem.eql(u8, name, "eval_every")) {
            opts.eval_every = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidEvalEvery;
        } else if (std.mem.eql(u8, name, "final-kl") or std.mem.eql(u8, name, "final_kl")) {
            opts.final_kl = true;
            qad_eval.warnFinalKlOptIn("--final-kl");
        } else if (std.mem.eql(u8, name, "plan-only") or std.mem.eql(u8, name, "plan_only")) {
            opts.plan_only = true;
        } else if (std.mem.eql(u8, name, "share-static-from")) {
            opts.share_static_from = try nextVal(raw_args, &i, inline_v);
        } else if (std.mem.eql(u8, name, "manifest-sha")) {
            opts.manifest_sha = try nextVal(raw_args, &i, inline_v);
        } else if (std.mem.eql(u8, name, "scratch")) {
            opts.scratch_dir = try nextVal(raw_args, &i, inline_v);
        } else if (std.mem.eql(u8, name, "report")) {
            opts.report_path = try nextVal(raw_args, &i, inline_v);
        } else {
            return error.UnknownQadQwen4Option;
        }
    }
    if (npos < 3) return error.MissingQadQwen4Arguments;
    opts.model_dir = pos[0];
    opts.corpus_path = pos[1];
    opts.out_dir = pos[2];
    if (opts.steps == 0 or opts.batch == 0 or opts.seq_len < 2 or opts.eval_seqs == 0) {
        return error.InvalidQadQwen4Options;
    }
    // Enforce hard HI2 v7 MoE real-token floor (`>= 524,288` real tokens).
    try calib_m.enforceTokenFloor(opts.train_seqs * opts.seq_len, true);
    if (!std.math.isFinite(opts.rfs_a) or opts.rfs_a < 0.0) return error.InvalidRfsA;
    if (!std.math.isFinite(opts.l2_reg) or opts.l2_reg < 0.0) return error.InvalidL2Reg;
    return .{ .options = opts };
}

fn readConfigJson(allocator: Allocator, io: std.Io, model_dir: []const u8) ![]u8 {
    const p = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
    defer allocator.free(p);
    const f = if (std.fs.path.isAbsolute(p))
        try std.Io.Dir.openFileAbsolute(io, p, .{})
    else
        try std.Io.Dir.cwd().openFile(io, p, .{});
    defer f.close(io);
    var fr = f.reader(io, &.{});
    return fr.interface.allocRemaining(allocator, .limited(16 * 1024 * 1024)) catch |err| switch (err) {
        error.ReadFailed => return fr.err.?,
        else => |e| return e,
    };
}

pub fn runCli(allocator: Allocator, io: std.Io, raw_args: []const []const u8) !void {
    return runCliWithEncoder(allocator, io, raw_args, null, null);
}

pub fn runCliWithEncoder(
    allocator: Allocator,
    io: std.Io,
    raw_args: []const []const u8,
    trellis_batch_fn: ?@import("hi2_v7_quant").TrellisBatchEncoderFn,
    trellis_batch_ctx: ?*anyopaque,
) !void {
    const parsed = parseArgs(raw_args) catch |err| {
        std.debug.print("qad-qwen4 error: {s}\n{s}", .{ @errorName(err), usage });
        return err;
    };
    if (parsed.help) {
        std.debug.print("{s}", .{usage});
        return;
    }
    const opts = parsed.options.?;

    const cfg_bytes = try readConfigJson(allocator, io, opts.model_dir);
    defer allocator.free(cfg_bytes);
    const cfg = try q4_cfg.parseConfigJson(allocator, cfg_bytes);
    try cfg.enforceQsaIndexerBudget(opts.seq_len);

    var sr = try shards.SourceReader.open(allocator, io, opts.model_dir, .{});
    defer sr.deinit();

    var train_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    calib_m.allocateDomainQuotas(opts.train_seqs, &train_quotas);
    calib_m.allocateDomainQuotas(opts.eval_seqs, &eval_quotas);
    var train_toks: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_toks: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    for (0..calib_m.DOMAIN_WEIGHTS.len) |i| {
        train_toks[i] = train_quotas[i] * opts.seq_len;
        eval_toks[i] = eval_quotas[i] * opts.seq_len;
    }

    std.debug.print(
        "qad-qwen4: model={s} recipe={s} layers={d} experts={d} tensors={d} train_tok={d} eval_tok={d} steps={d} l2_reg={e:.1} eval_every={d} rfs_a={d:.2} final_kl={}\n",
        .{
            opts.model_dir,
            opts.recipe.name(),
            cfg.num_hidden_layers,
            cfg.num_experts,
            sr.count(),
            opts.train_seqs * opts.seq_len,
            opts.eval_seqs * opts.seq_len,
            opts.steps,
            opts.l2_reg,
            opts.eval_every,
            opts.rfs_a,
            opts.final_kl,
        },
    );

    if (!opts.plan_only) {
        const default_scratch = if (opts.scratch_dir == null)
            try std.fmt.allocPrint(allocator, "{s}.scratch", .{std.mem.trimEnd(u8, opts.out_dir, "/")})
        else
            null;
        defer if (default_scratch) |p| allocator.free(p);
        const sdir = opts.scratch_dir orelse default_scratch.?;
        try q4_engine.runFullQwen4Pipeline(
            allocator,
            io,
            opts.model_dir,
            opts.corpus_path,
            opts.out_dir,
            sdir,
            opts.manifest_sha,
            opts.train_seqs,
            opts.eval_seqs,
            opts.seq_len,
            .{
                .recipe = opts.recipe,
                .steps = opts.steps,
                .batch = opts.batch,
                .eval_seqs = opts.eval_seqs,
                .rfs_a = opts.rfs_a,
                .l2_reg = opts.l2_reg,
                .eval_every = opts.eval_every,
                .final_kl = opts.final_kl,
                .final_kl_warned = opts.final_kl,
                .trellis_batch_fn = trellis_batch_fn,
                .trellis_batch_ctx = trellis_batch_ctx,
            },
            opts.share_static_from,
            opts.report_path,
        );
        return;
    }

    if (opts.share_static_from) |src_dir| {
        try std.Io.Dir.cwd().createDirPath(io, opts.out_dir);
        const ple_name = "ple_static.safetensors";
        const src_ple = try std.fs.path.join(allocator, &.{ src_dir, ple_name });
        defer allocator.free(src_ple);
        const dst_ple = try std.fs.path.join(allocator, &.{ opts.out_dir, ple_name });
        defer allocator.free(dst_ple);
        q4_model.cloneStaticShard(allocator, io, src_ple, dst_ple) catch {};
    }

    // Write verified plan + provenance summary into <out_dir>/qad_plan.json.
    try std.Io.Dir.cwd().createDirPath(io, opts.out_dir);
    const plan_path = opts.report_path orelse try std.fs.path.join(allocator, &.{ opts.out_dir, "qad_plan.json" });
    defer if (opts.report_path == null) allocator.free(plan_path);

    var jbuf = std.Io.Writer.Allocating.init(allocator);
    defer jbuf.deinit();
    const w = &jbuf.writer;
    try w.print(
        "{{\"schema\":\"qad_qwen4_plan_v1\",\"recipe\":\"{s}\",\"layers\":{d},\"num_experts\":{d},\"routed_mean_target_bpw\":{d:.2},\"steps\":{d},\"batch\":{d},\"seq_len\":{d},\"rfs_a\":{d:.3},\"l2_reg\":{e:.3},\"eval_every\":{d},\"final_kl\":{},\"source_tensors\":{d},\"provenance\":",
        .{
            opts.recipe.name(),
            cfg.num_hidden_layers,
            cfg.num_experts,
            opts.recipe.routedMeanTargetBpw(),
            opts.steps,
            opts.batch,
            opts.seq_len,
            opts.rfs_a,
            opts.l2_reg,
            opts.eval_every,
            opts.final_kl,
            sr.count(),
        },
    );
    var plan_paths = try calib_m.resolveCorpusPaths(allocator, opts.corpus_path);
    defer plan_paths.deinit(allocator);
    var plan_prov = try calib_m.verifyCorpusBundle(allocator, io, opts.corpus_path, plan_paths, opts.manifest_sha);
    defer plan_prov.deinit(allocator);
    try calib_m.writeProvenanceJson(w, &plan_prov, &train_toks, &eval_toks);
    try w.writeAll("}\n");

    const pf = if (std.fs.path.isAbsolute(plan_path))
        try std.Io.Dir.createFileAbsolute(io, plan_path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, plan_path, .{});
    defer pf.close(io);
    try pf.writeStreamingAll(io, jbuf.written());
    std.debug.print("qad-qwen4: wrote {s}\n", .{plan_path});
}

test "qad_qwen4_run parses recipes and enforces mandatory 524,288 real-token MoE floor" {
    const ok = try parseArgs(&.{
        "/models/Qwen4-35B-A3B",
        "/data/corpus-curated-real.txt",
        "/out/qwen4-3.9",
        "--recipe",
        "3.9",
        "--train-seqs",
        "512",
        "--seq-len",
        "2048",
        "--final-kl",
    });
    try std.testing.expect(!ok.help);
    try std.testing.expectEqual(q4_cfg.Recipe.bpw_390, ok.options.?.recipe);
    try std.testing.expectEqual(@as(usize, 200), ok.options.?.steps);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-2), ok.options.?.l2_reg, 1e-9);
    try std.testing.expectEqual(@as(usize, 25), ok.options.?.eval_every);
    try std.testing.expect(ok.options.?.final_kl);

    try std.testing.expectError(error.CalibTokensBelowFloor, parseArgs(&.{
        "/models/Qwen4-35B-A3B",
        "/data/corpus-curated-real.txt",
        "/out/qwen4-short",
        "--train-seqs",
        "100",
        "--seq-len",
        "2048",
    }));

    const ok_375 = try parseArgs(&.{
        "/models/Qwen4-35B-A3B",
        "/data/corpus-curated-real.txt",
        "/out/qwen4-3.75",
        "--recipe",
        "3.75",
        "--train-seqs",
        "256",
        "--seq-len",
        "2048",
    });
    try std.testing.expect(!ok_375.options.?.final_kl);
    try std.testing.expect(!(q4_engine.RunConfig{}).final_kl);
    try std.testing.expectEqual(q4_cfg.Recipe.bpw_375, ok_375.options.?.recipe);
    try std.testing.expectApproxEqAbs(@as(f64, 3.75), ok_375.options.?.recipe.routedMeanTargetBpw(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.020), ok_375.options.?.recipe.outlierPromoteFrac(), 1e-9);

    const ok_275 = try parseArgs(&.{
        "/models/Qwen4-35B-A3B",
        "/data/corpus-curated-real.txt",
        "/out/qwen4-2.75",
        "--recipe",
        "2.75",
        "--train-seqs",
        "256",
        "--seq-len",
        "2048",
    });
    try std.testing.expectEqual(q4_cfg.Recipe.bpw_275, ok_275.options.?.recipe);
    try std.testing.expectApproxEqAbs(@as(f64, 2.55), ok_275.options.?.recipe.routedMeanTargetBpw(), 1e-9);
}
