// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! CLI entrypoint for `hi2-zig qad-glimmer` (`meta-models/Muse-Glimmer-1.5-30B`
//! BF16 -> HI2 v7 PTQ/QAD quantizer sized for RX 6700 XT 12 GiB + 200K KV).

const std = @import("std");
const Allocator = std.mem.Allocator;
const g_cfg = @import("glimmer_config.zig");
const g_engine = @import("qad_glimmer_engine.zig");
const calib_m = @import("calib_manifest.zig");
const shards = @import("safetensors_shards");

pub const usage =
    \\usage: hi2-zig qad-glimmer <glimmer_model_dir> <corpus_curated_real_txt> <out_dir> [options]
    \\  --recipe NAME          6700xt-200k|6700xt-200k-int8|6700xt-200k-fp16|6700xt-200k-k2p5|3.5|3.75|4.0
    \\  --lm-head-cid N        override lm_head codec ID (23=plain8, 40=w4nl_perm)
    \\  --steps N              layerwise QAD AdamW steps per layer (default: 120)
    \\  --batch N              sequences per micro-batch (default: 4)
    \\  --seq-len N            calibration window length (default: 2048)
    \\  --train-seqs N         train windows (default: 128 -> 262,144 tok dense floor)
    \\  --eval-seqs N          disjoint held-out tail eval windows (default: 8)
    \\  --lr F                 QAD AdamW learning rate (default: 0.005)
    \\  --l2-reg F             trust-region L2 penalty toward scale_mult=1 (default: 0.01)
    \\  --eval-every N         keep-best val eval interval (default: 20)
    \\  --beam N               Viterbi beam width (default: 128 GPU / 256 CPU)
    \\  --damp F               Hessian damping (default: 1.00)
    \\  --scale-iters N        alternating scale refine iterations (default: 1)
    \\  --max-layers N         process only first N layers (smoke testing; 0=all)
    \\  --swa-gu-cid N         override 36L SWA mlp.gate/up codec ID
    \\  --swa-down-cid N       override 36L SWA mlp.down codec ID
    \\  --global-gu-cid N      override 12L global mlp.gate/up codec ID
    \\  --global-down-cid N    override 12L global mlp.down codec ID
    \\  --edge-qgo-cid N       override 4L edge q/gate/o codec ID
    \\  --down-k-out N         override mlp.down outlier strip width (default: 8)
    \\  --down-blk-k N         override mlp.down micro-exp block size (default: 64)
    \\  --final-kl             opt-in final-KL warning/flag (default: OFF)
    \\  --skip-eval            skip 6-pillar held-out eval gate
    \\  --resume               resume from scratch qad_progress.json
    \\  --plan-only            verify config/shards/footprint and emit qad_plan.json
    \\  --manifest-sha HEX     corpus manifest SHA-256 recorded in qad.json provenance
    \\  --scratch DIR          scratch directory for ping-pong BF16 stores
    \\  --report PATH          optional report JSON output path
    \\  --help                 show this help
    \\
;

pub const Options = struct {
    model_dir: []const u8 = "",
    corpus_path: []const u8 = "",
    out_dir: []const u8 = "",
    recipe: g_cfg.Recipe = .r6700xt_200k,
    overrides: g_cfg.RecipeOverrides = .{},
    steps: usize = 120,
    batch: usize = 4,
    seq_len: usize = 2048,
    train_seqs: usize = 128, // 128 * 2048 = 262,144 tok dense floor
    eval_seqs: usize = 8,
    lr: f64 = 5e-3,
    l2_reg: f32 = 5e-2,
    eval_every: usize = 20,
    beam_width: u16 = 0,
    damp: f64 = @import("hi2_v7_quant").DEFAULT_DAMP,
    scale_iters: u8 = @import("hi2_v7_quant").DEFAULT_SCALE_ITERS,
    max_layers: usize = 0,
    final_kl: bool = false,
    skip_eval: bool = false,
    resume_run: bool = false,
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
            opts.recipe = try g_cfg.Recipe.parse(try nextVal(raw_args, &i, inline_v));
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
        } else if (std.mem.eql(u8, name, "lr")) {
            opts.lr = std.fmt.parseFloat(f64, try nextVal(raw_args, &i, inline_v)) catch return error.InvalidLr;
        } else if (std.mem.eql(u8, name, "l2-reg") or std.mem.eql(u8, name, "l2_reg")) {
            opts.l2_reg = std.fmt.parseFloat(f32, try nextVal(raw_args, &i, inline_v)) catch return error.InvalidL2Reg;
        } else if (std.mem.eql(u8, name, "eval-every") or std.mem.eql(u8, name, "eval_every")) {
            opts.eval_every = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidEvalEvery;
        } else if (std.mem.eql(u8, name, "beam")) {
            opts.beam_width = std.fmt.parseInt(u16, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidBeamWidth;
        } else if (std.mem.eql(u8, name, "damp")) {
            opts.damp = std.fmt.parseFloat(f64, try nextVal(raw_args, &i, inline_v)) catch return error.InvalidDamp;
        } else if (std.mem.eql(u8, name, "scale-iters") or std.mem.eql(u8, name, "scale_iters")) {
            opts.scale_iters = std.fmt.parseInt(u8, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidScaleIters;
        } else if (std.mem.eql(u8, name, "max-layers") or std.mem.eql(u8, name, "max_layers")) {
            opts.max_layers = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidMaxLayers;
        } else if (std.mem.eql(u8, name, "lm-head-cid")) {
            opts.overrides.lm_head_cid = std.fmt.parseInt(u8, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidCodecId;
        } else if (std.mem.eql(u8, name, "swa-gu-cid")) {
            opts.overrides.swa_gu_cid = std.fmt.parseInt(u8, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidCodecId;
        } else if (std.mem.eql(u8, name, "swa-down-cid")) {
            opts.overrides.swa_down_cid = std.fmt.parseInt(u8, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidCodecId;
        } else if (std.mem.eql(u8, name, "global-gu-cid")) {
            opts.overrides.global_gu_cid = std.fmt.parseInt(u8, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidCodecId;
        } else if (std.mem.eql(u8, name, "global-down-cid")) {
            opts.overrides.global_down_cid = std.fmt.parseInt(u8, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidCodecId;
        } else if (std.mem.eql(u8, name, "edge-qgo-cid")) {
            opts.overrides.edge_qgo_cid = std.fmt.parseInt(u8, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidCodecId;
        } else if (std.mem.eql(u8, name, "down-k-out")) {
            opts.overrides.down_k_out = std.fmt.parseInt(u16, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidOutlierStripWidth;
        } else if (std.mem.eql(u8, name, "down-blk-k")) {
            opts.overrides.down_blk_k = std.fmt.parseInt(u32, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidMicroExpBlockSize;
        } else if (std.mem.eql(u8, name, "final-kl") or std.mem.eql(u8, name, "final_kl")) {
            opts.final_kl = true;
        } else if (std.mem.eql(u8, name, "skip-eval") or std.mem.eql(u8, name, "skip_eval")) {
            opts.skip_eval = true;
        } else if (std.mem.eql(u8, name, "resume")) {
            opts.resume_run = true;
        } else if (std.mem.eql(u8, name, "plan-only") or std.mem.eql(u8, name, "plan_only")) {
            opts.plan_only = true;
        } else if (std.mem.eql(u8, name, "manifest-sha")) {
            opts.manifest_sha = try nextVal(raw_args, &i, inline_v);
        } else if (std.mem.eql(u8, name, "scratch")) {
            opts.scratch_dir = try nextVal(raw_args, &i, inline_v);
        } else if (std.mem.eql(u8, name, "report")) {
            opts.report_path = try nextVal(raw_args, &i, inline_v);
        } else {
            return error.UnknownQadGlimmerOption;
        }
    }
    if (npos < 3) return error.MissingQadGlimmerArguments;
    opts.model_dir = pos[0];
    opts.corpus_path = pos[1];
    opts.out_dir = pos[2];
    if (opts.batch == 0 or opts.seq_len < 2 or opts.eval_seqs == 0) {
        return error.InvalidQadGlimmerOptions;
    }
    try calib_m.enforceTokenFloor(opts.train_seqs * opts.seq_len, false);
    if (!std.math.isFinite(opts.lr) or opts.lr <= 0.0) return error.InvalidLr;
    if (!std.math.isFinite(opts.l2_reg) or opts.l2_reg < 0.0) return error.InvalidL2Reg;
    if (!std.math.isFinite(opts.damp) or opts.damp < 0.0) return error.InvalidDamp;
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
        std.debug.print("qad-glimmer error: {s}\n{s}", .{ @errorName(err), usage });
        return err;
    };
    if (parsed.help) {
        std.debug.print("{s}", .{usage});
        return;
    }
    const opts = parsed.options.?;

    const cfg_bytes = try readConfigJson(allocator, io, opts.model_dir);
    defer allocator.free(cfg_bytes);
    const cfg = try g_cfg.parseConfigJson(allocator, cfg_bytes);
    const fp = try g_cfg.estimateFootprint(cfg, opts.recipe, opts.overrides);

    var sr = try shards.SourceReader.open(allocator, io, opts.model_dir, .{});
    defer sr.deinit();

    const gib: f64 = 1024.0 * 1024.0 * 1024.0;
    std.debug.print(
        "qad-glimmer: model={s} recipe={s} layers={d} gpu_est={d:.2}GiB ({d:.3}bpw) host_embed={d:.2}GiB tensors={d} train_tok={d} eval_tok={d} main_safe={}\n",
        .{
            opts.model_dir,
            opts.recipe.name(),
            cfg.num_hidden_layers,
            @as(f64, @floatFromInt(fp.gpu_bytes)) / gib,
            fp.avg_gpu_bpw,
            @as(f64, @floatFromInt(fp.host_embed_bytes)) / gib,
            sr.count(),
            opts.train_seqs * opts.seq_len,
            opts.eval_seqs * opts.seq_len,
            opts.recipe.isHix2MainSafe(),
        },
    );

    if (!opts.plan_only) {
        const default_scratch = if (opts.scratch_dir == null)
            try std.fmt.allocPrint(allocator, "{s}.scratch", .{std.mem.trimEnd(u8, opts.out_dir, "/")})
        else
            null;
        defer if (default_scratch) |p| allocator.free(p);
        const sdir = opts.scratch_dir orelse default_scratch.?;
        try g_engine.runGlimmerPipeline(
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
                .overrides = opts.overrides,
                .steps = opts.steps,
                .batch = opts.batch,
                .eval_seqs = opts.eval_seqs,
                .lr = opts.lr,
                .l2_reg = opts.l2_reg,
                .eval_every = opts.eval_every,
                .beam_width = opts.beam_width,
                .damp = opts.damp,
                .scale_iters = opts.scale_iters,
                .final_kl = opts.final_kl,
                .skip_eval = opts.skip_eval,
                .resume_run = opts.resume_run,
                .max_layers = opts.max_layers,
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

    var jbuf = std.Io.Writer.Allocating.init(allocator);
    defer jbuf.deinit();
    const w = &jbuf.writer;
    try w.print(
        "{{\"schema\":\"qad_glimmer_plan_v1\",\"recipe\":\"{s}\",\"hix2_main_safe\":{},\"layers\":{d},\"edge_layers\":{d},\"global_layers\":{d},\"swa_layers\":{d},\"gpu_bytes_est\":{d},\"host_embed_bytes\":{d},\"avg_gpu_bpw\":{d:.4},\"steps\":{d},\"batch\":{d},\"seq_len\":{d},\"train_seqs\":{d},\"eval_seqs\":{d},\"final_kl\":{},\"source_tensors\":{d},\"provenance\":",
        .{
            opts.recipe.name(),
            opts.recipe.isHix2MainSafe(),
            cfg.num_hidden_layers,
            fp.edge_layers,
            fp.global_layers,
            fp.swa_layers,
            fp.gpu_bytes,
            fp.host_embed_bytes,
            fp.avg_gpu_bpw,
            opts.steps,
            opts.batch,
            opts.seq_len,
            opts.train_seqs,
            opts.eval_seqs,
            opts.final_kl,
            sr.count(),
        },
    );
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
    std.debug.print("qad-glimmer: wrote {s}\n", .{plan_path});
}

test "qad_glimmer_run defaults to 6700xt-200k, enforces 262,144 dense floor, and supports overrides" {
    const ok = try parseArgs(&.{
        "/models/Muse-Glimmer-1.5-30B",
        "/data/corpus-curated-real.txt",
        "/out/glimmer-6700xt",
    });
    try std.testing.expect(!ok.help);
    try std.testing.expectEqual(g_cfg.Recipe.r6700xt_200k, ok.options.?.recipe);
    try std.testing.expect(!ok.options.?.final_kl);
    try std.testing.expectEqual(@as(usize, 262_144), ok.options.?.train_seqs * ok.options.?.seq_len);

    const ov = try parseArgs(&.{
        "/models/Muse-Glimmer-1.5-30B",
        "/data/corpus-curated-real.txt",
        "/out/glimmer-k25",
        "--recipe",
        "6700xt-200k-k2p5",
        "--swa-gu-cid",
        "5",
        "--resume",
        "--plan-only",
    });
    try std.testing.expectEqual(g_cfg.Recipe.r6700xt_200k_k2p5, ov.options.?.recipe);
    try std.testing.expectEqual(@as(?u8, 5), ov.options.?.overrides.swa_gu_cid);
    try std.testing.expect(ov.options.?.resume_run);
    try std.testing.expect(ov.options.?.plan_only);

    try std.testing.expectError(error.CalibTokensBelowFloor, parseArgs(&.{
        "/models/Muse-Glimmer-1.5-30B",
        "/data/corpus-curated-real.txt",
        "/out/glimmer-short",
        "--train-seqs",
        "64",
        "--seq-len",
        "2048",
    }));
}
