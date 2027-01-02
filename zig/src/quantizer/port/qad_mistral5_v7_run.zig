// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! CLI entrypoint for `hi2-zig qad-mistral5-v7` (`mistralai/NemoChonk-Nano-95B-A7B-Preview`
//! -> HI2 v7.0 `3.75 bpw` with `plain8` dense/`lm_head`, zero `cid=2`, byte-exact
//! `vision` + `mtp` preservation, and `tensor_sha256_manifest.json`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const hi2_v7_quant = @import("hi2_v7_quant");
const shards = @import("safetensors_shards");
const calib_m = @import("calib_manifest.zig");
const qad_eval = @import("qad_eval.zig");
const m5_cfg = @import("mistral5_config.zig");
const m5_v7 = @import("qad_mistral5_v7_engine.zig");

pub const usage =
    \\usage: hi2-zig qad-mistral5-v7 <nemochonk_model_dir> <corpus_curated_real_txt> <out_dir> [options]
    \\  --recipe 3.75          target HI2 v7.0 recipe (default: 3.75; zero cid=2)
    \\  --steps N              layerwise QAD steps per block (default: 200)
    \\  --full-corpus          cover every training window (streaming full-corpus QAD)
    \\  --batch N              sequences per micro-batch (default: 4)
    \\  --seq-len N            calibration window length (default: 2048)
    \\  --train-seqs N         stratified 15-domain train windows (default: 256 -> 524,288 tok)
    \\  --eval-seqs N          disjoint held-out tail eval windows (default: 8)
    \\  --lr F                 QAD AdamW learning rate (default: 0.005)
    \\  --l2-reg F             trust-region L2 penalty toward scale_mult=1 (default: 0.01)
    \\  --eval-every N         keep-best val eval interval (default: 25)
    \\  --beam N               Viterbi beam width (default: 128 GPU / 256 CPU)
    \\  --damp F               Hessian damping (default: 1.00)
    \\  --scale-iters N        alternating scale refine iterations (default: 1)
    \\  --final-kl             opt-in final-KL warning/flag (default: OFF, not recommended)
    \\  --plan-only            verify params.json/shards/footprint/zero-cid2 and emit qad_plan.json
    \\  --manifest-sha HEX     corpus manifest SHA-256 recorded in provenance
    \\  --scratch DIR          scratch directory for ping-pong BF16 stores
    \\  --resume               resume interrupted run from scratch state
    \\  --max-layers N         optional cap on blocks to process (0 = all 44; smoke test)
    \\  --report PATH          optional JSON report path
    \\  --help                 show this help
    \\
;

pub const Options = struct {
    model_dir: []const u8 = "",
    corpus_path: []const u8 = "",
    out_dir: []const u8 = "",
    recipe: m5_cfg.PlanProfile = .v7_375,
    steps: usize = 200,
    full_corpus: bool = false,
    batch: usize = 4,
    seq_len: usize = 2048,
    train_seqs: usize = 256,
    eval_seqs: usize = 8,
    lr: f64 = 5e-3,
    l2_reg: f32 = 1e-2,
    eval_every: usize = 25,
    beam_width: u16 = 0,
    damp: f64 = hi2_v7_quant.DEFAULT_DAMP,
    scale_iters: u8 = hi2_v7_quant.DEFAULT_SCALE_ITERS,
    final_kl: bool = false,
    plan_only: bool = false,
    resume_run: bool = false,
    max_layers: usize = 0,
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
            const r = try nextVal(raw_args, &i, inline_v);
            if (std.mem.eql(u8, r, "3.75") or std.mem.eql(u8, r, "3.75bpw") or std.mem.eql(u8, r, "v7_375")) {
                opts.recipe = .v7_375;
            } else {
                return error.UnsupportedMistral5V7Recipe;
            }
        } else if (std.mem.eql(u8, name, "steps")) {
            opts.steps = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidQadSteps;
        } else if (std.mem.eql(u8, name, "full-corpus") or std.mem.eql(u8, name, "full_corpus")) {
            opts.full_corpus = true;
        } else if (std.mem.eql(u8, name, "batch")) {
            opts.batch = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidBatch;
        } else if (std.mem.eql(u8, name, "seq-len") or std.mem.eql(u8, name, "seq_len")) {
            opts.seq_len = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidSeqLen;
        } else if (std.mem.eql(u8, name, "train-seqs") or std.mem.eql(u8, name, "train_seqs")) {
            opts.train_seqs = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidTrainSeqs;
        } else if (std.mem.eql(u8, name, "eval-seqs") or std.mem.eql(u8, name, "eval_seqs")) {
            opts.eval_seqs = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidEvalSeqs;
        } else if (std.mem.eql(u8, name, "lr")) {
            opts.lr = std.fmt.parseFloat(f64, try nextVal(raw_args, &i, inline_v)) catch return error.InvalidLearningRate;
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
        } else if (std.mem.eql(u8, name, "final-kl") or std.mem.eql(u8, name, "final_kl")) {
            opts.final_kl = true;
            qad_eval.warnFinalKlOptIn("--final-kl");
        } else if (std.mem.eql(u8, name, "plan-only") or std.mem.eql(u8, name, "plan_only")) {
            opts.plan_only = true;
        } else if (std.mem.eql(u8, name, "resume")) {
            opts.resume_run = true;
        } else if (std.mem.eql(u8, name, "max-layers") or std.mem.eql(u8, name, "max_layers")) {
            opts.max_layers = std.fmt.parseInt(usize, try nextVal(raw_args, &i, inline_v), 10) catch return error.InvalidMaxLayers;
        } else if (std.mem.eql(u8, name, "manifest-sha")) {
            opts.manifest_sha = try nextVal(raw_args, &i, inline_v);
        } else if (std.mem.eql(u8, name, "scratch")) {
            opts.scratch_dir = try nextVal(raw_args, &i, inline_v);
        } else if (std.mem.eql(u8, name, "report")) {
            opts.report_path = try nextVal(raw_args, &i, inline_v);
        } else {
            return error.UnknownQadMistral5V7Option;
        }
    }
    if (npos < 3) return error.MissingQadMistral5V7Arguments;
    opts.model_dir = pos[0];
    opts.corpus_path = pos[1];
    opts.out_dir = pos[2];
    if (opts.steps == 0 or opts.batch == 0 or opts.seq_len < 2 or opts.eval_seqs == 0) {
        return error.InvalidQadMistral5V7Options;
    }
    try calib_m.enforceTokenFloor(opts.train_seqs * opts.seq_len, true);
    if (!std.math.isFinite(opts.lr) or opts.lr < 0.0) return error.InvalidLearningRate;
    if (!std.math.isFinite(opts.l2_reg) or opts.l2_reg < 0.0) return error.InvalidL2Reg;
    if (!std.math.isFinite(opts.damp) or opts.damp <= 0.0) return error.InvalidDamp;
    return .{ .options = opts };
}

fn readParamsOrConfigJson(allocator: Allocator, io: std.Io, model_dir: []const u8) ![]u8 {
    for ([_][]const u8{ "params.json", "config.json" }) |fname| {
        const p = try std.fs.path.join(allocator, &.{ model_dir, fname });
        defer allocator.free(p);
        const f = (if (std.fs.path.isAbsolute(p))
            std.Io.Dir.openFileAbsolute(io, p, .{})
        else
            std.Io.Dir.cwd().openFile(io, p, .{})) catch continue;
        defer f.close(io);
        var fr = f.reader(io, &.{});
        return fr.interface.allocRemaining(allocator, .limited(16 * 1024 * 1024)) catch |err| switch (err) {
            error.ReadFailed => return fr.err.?,
            else => |e| return e,
        };
    }
    return error.MissingModelConfig;
}

pub fn runCli(allocator: Allocator, io: std.Io, raw_args: []const []const u8) !void {
    return runCliWithEncoder(allocator, io, raw_args, null, null);
}

pub fn runCliWithEncoder(
    allocator: Allocator,
    io: std.Io,
    raw_args: []const []const u8,
    trellis_batch_fn: ?hi2_v7_quant.TrellisBatchEncoderFn,
    trellis_batch_ctx: ?*anyopaque,
) !void {
    const parsed = parseArgs(raw_args) catch |err| {
        std.debug.print("qad-mistral5-v7 error: {s}\n{s}", .{ @errorName(err), usage });
        return err;
    };
    if (parsed.help) {
        std.debug.print("{s}", .{usage});
        return;
    }
    const opts = parsed.options.?;

    const cfg_bytes = try readParamsOrConfigJson(allocator, io, opts.model_dir);
    defer allocator.free(cfg_bytes);
    var cfg = try m5_cfg.parse(allocator, cfg_bytes);
    defer cfg.deinit();

    var sr = try shards.SourceReader.open(allocator, io, opts.model_dir, .{});
    defer sr.deinit();

    const rcfg = m5_v7.RunConfig{
        .recipe = opts.recipe,
        .steps = opts.steps,
        .full_corpus = opts.full_corpus,
        .batch = opts.batch,
        .seq_len = opts.seq_len,
        .train_seqs = opts.train_seqs,
        .eval_seqs = opts.eval_seqs,
        .max_layers = opts.max_layers,
        .lr = opts.lr,
        .l2_reg = opts.l2_reg,
        .eval_every = opts.eval_every,
        .beam_width = opts.beam_width,
        .damp = opts.damp,
        .scale_iters = opts.scale_iters,
        .final_kl = opts.final_kl,
        .final_kl_warned = opts.final_kl,
        .resume_run = opts.resume_run,
        .trellis_batch_fn = trellis_batch_fn,
        .trellis_batch_ctx = trellis_batch_ctx,
    };

    if (opts.plan_only) {
        try m5_v7.runPlanOnly(
            allocator,
            io,
            &cfg,
            &sr,
            opts.corpus_path,
            opts.manifest_sha,
            opts.out_dir,
            opts.report_path,
            opts.train_seqs,
            opts.eval_seqs,
            rcfg,
        );
        return;
    }

    try m5_v7.runMistral5V7Pipeline(
        allocator,
        io,
        opts.model_dir,
        opts.corpus_path,
        opts.out_dir,
        opts.scratch_dir,
        opts.manifest_sha,
        opts.report_path,
        &cfg,
        rcfg,
    );
}

test "qad_mistral5_v7_run keeps final_kl OFF by default and enforces 524,288 real-token MoE floor" {
    const ok = try parseArgs(&.{
        "/models/NemoChonk-Nano-95B-A7B-Preview",
        "/data/corpus-curated-real.txt",
        "/out/mistral5-v7-3.75",
        "--plan-only",
    });
    try std.testing.expect(!ok.help);
    try std.testing.expectEqual(m5_cfg.PlanProfile.v7_375, ok.options.?.recipe);
    try std.testing.expect(!ok.options.?.final_kl);
    try std.testing.expect(ok.options.?.plan_only);
    try std.testing.expect(!(m5_v7.RunConfig{}).final_kl);

    try std.testing.expectError(error.UnsupportedMistral5V7Recipe, parseArgs(&.{
        "/models/NemoChonk-Nano-95B-A7B-Preview",
        "/data/corpus-curated-real.txt",
        "/out/mistral5-v7-2.625",
        "--recipe",
        "2.625",
    }));

    try std.testing.expectError(error.CalibTokensBelowFloor, parseArgs(&.{
        "/models/NemoChonk-Nano-95B-A7B-Preview",
        "/data/corpus-curated-real.txt",
        "/out/mistral5-short",
        "--train-seqs",
        "100",
        "--seq-len",
        "2048",
    }));
}
