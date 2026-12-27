// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! CLI entrypoint for `hi2-zig qad-inkling2` (`thinkingmachines/Inkling-2-Mini`
//! HI2 v7 PTQ/QAD quantizer with vision tower + MTP/DSpark preservation).

const std = @import("std");
const Allocator = std.mem.Allocator;
const i2_cfg = @import("inkling2_config.zig");
const i2_engine = @import("qad_inkling2_engine.zig");
const qad_eval = @import("qad_eval.zig");
const calib_m = @import("calib_manifest.zig");
const shards = @import("safetensors_shards");

pub const usage =
    \\usage: hi2-zig qad-inkling2 <inkling2_model_dir> <corpus_curated_real_txt> <out_dir> [options]
    \\  --recipe 3.9|3.75|3.5|2.75  target HI2 v7 recipe (default: 3.75)
    \\  --steps N              layerwise QAD steps per layer (default: 200)
    \\  --batch N              sequences per micro-batch (default: 4)
    \\  --seq-len N            calibration window length (default: 2048)
    \\  --train-seqs N         stratified 15-domain train windows (default: 256 -> 524,288 tok)
    \\  --eval-seqs N          disjoint held-out tail eval windows (default: 8)
    \\  --rfs-a F              RFS-Act backward factor (default: 0.06)
    \\  --l2-reg F             PTQ trust-region L2 penalty (default: 0.01)
    \\  --eval-every N         keep-best val eval interval (default: 25)
    \\  --final-kl             run opt-in post-QAD final KL calibration (disabled by default; not recommended)
    \\  --plan-only            verify config/shards and emit qad_plan.json without running quantization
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
    recipe: i2_cfg.Recipe = .bpw_375,
    steps: usize = 200,
    batch: usize = 4,
    seq_len: usize = 2048,
    train_seqs: usize = 256,
    eval_seqs: usize = 8,
    rfs_a: f64 = 0.06,
    l2_reg: f32 = 1e-2,
    eval_every: usize = 25,
    final_kl: bool = false,
    plan_only: bool = false,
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
            opts.recipe = try i2_cfg.Recipe.parse(try nextVal(raw_args, &i, inline_v));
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
        } else if (std.mem.eql(u8, name, "manifest-sha")) {
            opts.manifest_sha = try nextVal(raw_args, &i, inline_v);
        } else if (std.mem.eql(u8, name, "scratch")) {
            opts.scratch_dir = try nextVal(raw_args, &i, inline_v);
        } else if (std.mem.eql(u8, name, "report")) {
            opts.report_path = try nextVal(raw_args, &i, inline_v);
        } else {
            return error.UnknownQadInkling2Option;
        }
    }
    if (npos < 3) return error.MissingQadInkling2Arguments;
    opts.model_dir = pos[0];
    opts.corpus_path = pos[1];
    opts.out_dir = pos[2];
    if (opts.steps == 0 or opts.batch == 0 or opts.seq_len < 2 or opts.eval_seqs == 0) {
        return error.InvalidQadInkling2Options;
    }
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
        std.debug.print("qad-inkling2 error: {s}\n{s}", .{ @errorName(err), usage });
        return err;
    };
    if (parsed.help) {
        std.debug.print("{s}", .{usage});
        return;
    }
    const opts = parsed.options.?;

    const cfg_bytes = try readConfigJson(allocator, io, opts.model_dir);
    defer allocator.free(cfg_bytes);
    const cfg = try i2_cfg.parseConfigJson(allocator, cfg_bytes);

    var sr = try shards.SourceReader.open(allocator, io, opts.model_dir, .{});
    defer sr.deinit();

    std.debug.print(
        "qad-inkling2: model={s} recipe={s} layers={d} visits={d} experts={d} tensors={d} train_tok={d} eval_tok={d} final_kl={}\n",
        .{
            opts.model_dir,
            opts.recipe.name(),
            cfg.num_hidden_layers,
            cfg.totalVisits(),
            cfg.n_routed_experts,
            sr.count(),
            opts.train_seqs * opts.seq_len,
            opts.eval_seqs * opts.seq_len,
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
        try i2_engine.runInkling2Pipeline(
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
            opts.report_path,
        );
        return;
    }

    try std.Io.Dir.cwd().createDirPath(io, opts.out_dir);
    const plan_path = opts.report_path orelse try std.fs.path.join(allocator, &.{ opts.out_dir, "qad_plan.json" });
    defer if (opts.report_path == null) allocator.free(plan_path);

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

    var jbuf = std.Io.Writer.Allocating.init(allocator);
    defer jbuf.deinit();
    const w = &jbuf.writer;
    try w.print(
        "{{\"schema\":\"qad_inkling2_plan_v1\",\"recipe\":\"{s}\",\"layers\":{d},\"visits\":{d},\"num_experts\":{d},\"routed_mean_target_bpw\":{d:.2},\"steps\":{d},\"batch\":{d},\"seq_len\":{d},\"final_kl\":{},\"source_tensors\":{d},\"provenance\":",
        .{
            opts.recipe.name(),
            cfg.num_hidden_layers,
            cfg.totalVisits(),
            cfg.n_routed_experts,
            opts.recipe.routedMeanTargetBpw(),
            opts.steps,
            opts.batch,
            opts.seq_len,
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
    std.debug.print("qad-inkling2: wrote {s}\n", .{plan_path});
}

test "qad_inkling2_run keeps final_kl OFF by default and enforces 524,288 real-token MoE floor" {
    const ok = try parseArgs(&.{
        "/models/Inkling-2-Mini",
        "/data/corpus-curated-real.txt",
        "/out/inkling2-3.75",
    });
    try std.testing.expect(!ok.help);
    try std.testing.expectEqual(i2_cfg.Recipe.bpw_375, ok.options.?.recipe);
    try std.testing.expect(!ok.options.?.final_kl);
    try std.testing.expect(!(i2_engine.RunConfig{}).final_kl);

    const opt_in = try parseArgs(&.{
        "/models/Inkling-2-Mini",
        "/data/corpus-curated-real.txt",
        "/out/inkling2-3.5",
        "--recipe",
        "3.5",
        "--final-kl",
    });
    try std.testing.expect(opt_in.options.?.final_kl);
    try std.testing.expectEqual(i2_cfg.Recipe.bpw_350, opt_in.options.?.recipe);

    try std.testing.expectError(error.CalibTokensBelowFloor, parseArgs(&.{
        "/models/Inkling-2-Mini",
        "/data/corpus-curated-real.txt",
        "/out/inkling2-short",
        "--train-seqs",
        "100",
        "--seq-len",
        "2048",
    }));
}
