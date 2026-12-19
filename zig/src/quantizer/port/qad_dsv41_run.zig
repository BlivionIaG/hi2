// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! DeepSeek-V4.1 layerwise QAD orchestration for the `qad-dsv41` CLI.
//!
//! Loads a HI2 v6 DSV4.1 checkpoint and its `<checkpoint>/tokenizer.json`,
//! tokenizes the calibration corpus into `--seq-len` windows with
//! `--eval-seqs` held out, captures each decoder layer's input hidden states
//! through the streaming `ModelShell` chunked-prefix path into a bf16 scratch
//! store, trains one layer at a time with clean teacher targets (`targets =
//! null`), and patches only row scales / codebooks into an APFS-cloned PTQ
//! checkpoint.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tokenizer = @import("tokenizer");
const qad = @import("qad_v6.zig");
const layerwise = @import("qad_layerwise.zig");
const ds_model = @import("qad_dsv41_model.zig");
const hi4_calib_accel = @import("hi4_calib_accel.zig");

pub const DEFAULT_TEACHER_MAX_WINDOWS: usize = 180;
pub const DEFAULT_TEACHER_MAX_SCRATCH_BYTES: u64 = 32 * 1024 * 1024 * 1024;

pub const usage =
    \\usage: hi2-zig qad-dsv41 <hi2v6_checkpoint_dir> <calibration_corpus> <out_dir> [options]
    \\  --teacher DIR      unquantized source checkpoint for clean teacher targets
    \\  --max-windows N    cap calibration windows (default when --teacher: <= 180 / 32 GiB)
    \\  --max-layers N     cap decoder layers processed (useful for 1-layer preflight)
    \\  --steps N          layerwise QAD optimizer steps (default: 200)
    \\  --full-corpus      cover every training window for --epochs (overrides --steps)
    \\  --epochs N         full-corpus passes (default: 1)
    \\  --seq-len N        calibration window length (default: 2048)
    \\  --eval-seqs N      held-out eval windows (default: 8)
    \\  --target-bpw F     target bpw for v6 code plan / LR selection (default: 2.75)
    \\  --seed N           deterministic seed offset (default: 0)
    \\  --lr-scale F       explicit row-scale LR override
    \\  --lr-cb F          LUT learning rate (default: 0.01)
    \\  --scratch DIR      disk-backed bf16 calibration scratch directory
    \\  --report PATH      optional JSON report path
    \\  --help             show this help
    \\
;

pub const Options = struct {
    checkpoint_dir: []const u8,
    calibration_corpus: []const u8,
    out_dir: []const u8,
    teacher_dir: ?[]const u8 = null,
    max_windows: ?usize = null,
    max_layers: ?usize = null,
    steps: usize = 200,
    full_corpus: bool = false,
    epochs: usize = 1,
    seq_len: usize = 2048,
    eval_seqs: usize = 8,
    target_bpw: f64 = 2.75,
    seed: u64 = 0,
    lr_scale: ?f64 = null,
    lr_cb: f64 = 0.01,
    scratch_dir: ?[]const u8 = null,
    report_path: ?[]const u8 = null,
};

pub const ParseResult = struct {
    help: bool = false,
    options: ?Options = null,
};

fn optionValue(
    raw_args: []const []const u8,
    index: *usize,
    inline_value: ?[]const u8,
) ![]const u8 {
    if (inline_value) |v| {
        if (v.len == 0) return error.MissingOptionValue;
        return v;
    }
    if (index.* + 1 >= raw_args.len) return error.MissingOptionValue;
    index.* += 1;
    return raw_args[index.*];
}

fn validateOptions(opts: Options) !void {
    if (opts.checkpoint_dir.len == 0 or opts.calibration_corpus.len == 0 or opts.out_dir.len == 0) {
        return error.InvalidQadDsv41Options;
    }
    if (opts.steps == 0) return error.InvalidQadSteps;
    if (opts.epochs == 0) return error.InvalidQadEpochs;
    if (opts.seq_len < 2) return error.InvalidQadSeqLen;
    if (opts.eval_seqs == 0) return error.InvalidQadEvalSeqs;
    if (!std.math.isFinite(opts.target_bpw)) return error.InvalidTargetBpw;
    if (!std.math.isFinite(opts.lr_cb) or opts.lr_cb < 0.0) return error.InvalidLearningRate;
    const lr_cb_f: f32 = @floatCast(opts.lr_cb);
    if (!std.math.isFinite(lr_cb_f)) return error.InvalidLearningRate;
    if (opts.lr_scale) |lr| {
        if (!std.math.isFinite(lr) or lr < 0.0) return error.InvalidLearningRate;
        const lr_f: f32 = @floatCast(lr);
        if (!std.math.isFinite(lr_f)) return error.InvalidLearningRate;
    }
    if (opts.scratch_dir) |s| {
        if (s.len == 0) return error.InvalidScratchPath;
    }
    if (opts.teacher_dir) |t| {
        if (t.len == 0) return error.InvalidTeacherDirectory;
    }
    if (opts.max_windows) |mw| {
        if (mw <= opts.eval_seqs) return error.InvalidMaxWindows;
    }
    if (opts.max_layers) |ml| {
        if (ml == 0) return error.InvalidMaxLayers;
    }
}

pub fn parseArgs(raw_args: []const []const u8) !ParseResult {
    var positionals: [3][]const u8 = undefined;
    var positional_count: usize = 0;
    var opts = Options{
        .checkpoint_dir = "",
        .calibration_corpus = "",
        .out_dir = "",
    };

    var i: usize = 0;
    while (i < raw_args.len) : (i += 1) {
        const arg = raw_args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            return .{ .help = true };
        }
        if (!std.mem.startsWith(u8, arg, "--")) {
            if (positional_count >= positionals.len) return error.TooManyArgumentsForQadDsv41;
            positionals[positional_count] = arg;
            positional_count += 1;
            continue;
        }
        var name = arg[2..];
        var inline_value: ?[]const u8 = null;
        if (std.mem.indexOfScalar(u8, name, '=')) |eq| {
            inline_value = name[eq + 1 ..];
            name = name[0..eq];
        }
        if (std.mem.eql(u8, name, "help")) {
            return .{ .help = true };
        } else if (std.mem.eql(u8, name, "steps")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.steps = std.fmt.parseInt(usize, v, 10) catch return error.InvalidQadSteps;
        } else if (std.mem.eql(u8, name, "full-corpus") or std.mem.eql(u8, name, "full_corpus")) {
            opts.full_corpus = true;
        } else if (std.mem.eql(u8, name, "epochs")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.epochs = std.fmt.parseInt(usize, v, 10) catch return error.InvalidQadEpochs;
        } else if (std.mem.eql(u8, name, "seq-len") or std.mem.eql(u8, name, "seq_len")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.seq_len = std.fmt.parseInt(usize, v, 10) catch return error.InvalidQadSeqLen;
        } else if (std.mem.eql(u8, name, "eval-seqs") or std.mem.eql(u8, name, "eval_seqs")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.eval_seqs = std.fmt.parseInt(usize, v, 10) catch return error.InvalidQadEvalSeqs;
        } else if (std.mem.eql(u8, name, "target-bpw") or std.mem.eql(u8, name, "target_bpw")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.target_bpw = std.fmt.parseFloat(f64, v) catch return error.InvalidTargetBpw;
        } else if (std.mem.eql(u8, name, "seed")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.seed = std.fmt.parseInt(u64, v, 10) catch return error.InvalidSeed;
        } else if (std.mem.eql(u8, name, "lr-scale") or std.mem.eql(u8, name, "lr_scale")) {
            const v = try optionValue(raw_args, &i, inline_value);
            const lr = std.fmt.parseFloat(f64, v) catch return error.InvalidLearningRate;
            opts.lr_scale = lr;
        } else if (std.mem.eql(u8, name, "lr-cb") or std.mem.eql(u8, name, "lr_cb")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.lr_cb = std.fmt.parseFloat(f64, v) catch return error.InvalidLearningRate;
        } else if (std.mem.eql(u8, name, "teacher") or
            std.mem.eql(u8, name, "teacher-dir") or
            std.mem.eql(u8, name, "teacher_dir"))
        {
            opts.teacher_dir = try optionValue(raw_args, &i, inline_value);
        } else if (std.mem.eql(u8, name, "max-windows") or std.mem.eql(u8, name, "max_windows")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.max_windows = std.fmt.parseInt(usize, v, 10) catch return error.InvalidMaxWindows;
        } else if (std.mem.eql(u8, name, "max-layers") or std.mem.eql(u8, name, "max_layers")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.max_layers = std.fmt.parseInt(usize, v, 10) catch return error.InvalidMaxLayers;
        } else if (std.mem.eql(u8, name, "report")) {
            opts.report_path = try optionValue(raw_args, &i, inline_value);
        } else if (std.mem.eql(u8, name, "scratch") or
            std.mem.eql(u8, name, "scratch-dir") or
            std.mem.eql(u8, name, "scratch_dir"))
        {
            opts.scratch_dir = try optionValue(raw_args, &i, inline_value);
        } else {
            return error.UnknownQadDsv41Option;
        }
    }

    if (positional_count < 3) return error.MissingQadDsv41Arguments;
    opts.checkpoint_dir = positionals[0];
    opts.calibration_corpus = positionals[1];
    opts.out_dir = positionals[2];
    try validateOptions(opts);
    return .{ .options = opts };
}

pub const WindowSplit = struct {
    window_count: usize,
    train_windows: usize,
    eval_start: usize,
    eval_windows: usize,
};

/// Partition tokenized corpus into `seq_len` windows using the layerwise QAD
/// held-out split. The requested `eval_seqs` windows must be held out exactly.
pub fn partitionWindows(total_tokens: usize, seq_len: usize, eval_seqs: usize) !WindowSplit {
    if (seq_len < 2) return error.InvalidQadSeqLen;
    if (eval_seqs == 0) return error.InvalidQadEvalSeqs;
    const window_count = total_tokens / seq_len;
    if (window_count == 0) return error.InsufficientCalibrationTokens;
    const split = layerwise.validationSplit(window_count, eval_seqs);
    if (split.train_count == 0) return error.InsufficientCalibrationTokens;
    if (split.val_count != eval_seqs) return error.InsufficientEvalWindows;
    return .{
        .window_count = window_count,
        .train_windows = split.train_count,
        .eval_start = split.val_start,
        .eval_windows = split.val_count,
    };
}

pub const WindowedCorpus = struct {
    allocator: Allocator,
    tokens: []u32,
    split: WindowSplit,

    pub fn deinit(self: *WindowedCorpus) void {
        self.allocator.free(self.tokens);
        self.* = undefined;
    }
};

fn readFileLimited(
    io: std.Io,
    allocator: Allocator,
    path: []const u8,
    max_bytes: usize,
) ![]u8 {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var fr = file.reader(io, &.{});
    return fr.interface.allocRemaining(allocator, .limited(max_bytes)) catch |err| switch (err) {
        error.ReadFailed => return fr.err.?,
        error.OutOfMemory, error.StreamTooLong => |e| return e,
    };
}

fn writeBytesFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

/// Load `tokenizer_path` via `BpeTokenizer` and tokenize `corpus_path` into
/// complete `seq_len` windows with `eval_seqs` held out by the layerwise split.
pub fn tokenizeCorpusWindows(
    allocator: Allocator,
    io: std.Io,
    tokenizer_path: []const u8,
    corpus_path: []const u8,
    seq_len: usize,
    eval_seqs: usize,
) !WindowedCorpus {
    const tok_bytes = readFileLimited(io, allocator, tokenizer_path, 512 * 1024 * 1024) catch |err| switch (err) {
        error.FileNotFound => return error.MissingTokenizer,
        else => return err,
    };
    defer allocator.free(tok_bytes);
    var tok = try tokenizer.BpeTokenizer.loadFromSlice(allocator, tok_bytes);
    defer tok.deinit();
    if (tok.bos_id == null) {
        const bos_names = [_][]const u8{
            "<\u{200b}\u{ff5c}begin\u{2581}of\u{2581}sentence\u{ff5c}>",
            "<|begin_of_text|>",
            "<|startoftext|>",
            "<s>",
        };
        for (bos_names) |name| {
            if (tok.vocab.get(name)) |id| {
                tok.bos_id = id;
                break;
            }
        }
    }

    const corpus_bytes = readFileLimited(io, allocator, corpus_path, 1 << 31) catch |err| switch (err) {
        error.FileNotFound => return error.MissingCalibrationCorpus,
        else => return err,
    };
    defer allocator.free(corpus_bytes);
    if (corpus_bytes.len == 0) return error.EmptyCalibrationCorpus;
    const all_tokens = try tok.encode(allocator, corpus_bytes, true);
    defer allocator.free(all_tokens);
    if (all_tokens.len == 0) return error.EmptyCalibrationCorpus;

    const split = try partitionWindows(all_tokens.len, seq_len, eval_seqs);
    const used = std.math.mul(usize, split.window_count, seq_len) catch return error.InsufficientCalibrationTokens;
    const tokens = try allocator.dupe(u32, all_tokens[0..used]);
    return .{
        .allocator = allocator,
        .tokens = tokens,
        .split = split,
    };
}

pub const RunSummary = struct {
    layer_count: usize,
    token_count: usize,
    window_count: usize,
    train_windows: usize,
    eval_windows: usize,
    export_result: ds_model.ExportResult,
    lr_scale: f32,
    lr_profile: qad.QadLrProfile,
    plan: qad.CodePlan,
};

fn writeJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0...8, 11, 12, 14...31 => {
                const hex = "0123456789abcdef";
                try w.writeAll("\\u00");
                try w.writeByte(hex[c >> 4]);
                try w.writeByte(hex[c & 0x0f]);
            },
            else => try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

fn writeReportJson(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    opts: Options,
    plan: qad.CodePlan,
    lr_profile: qad.QadLrProfile,
    lr_scale: f32,
    split: WindowSplit,
    token_count: usize,
    reports: []const layerwise.LayerReport,
    exp: ds_model.ExportResult,
) !void {
    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\n");
    try w.writeAll("  \"schema\": \"qad_dsv41_run_v1\",\n");
    try w.writeAll("  \"checkpoint\": ");
    try writeJsonString(w, opts.checkpoint_dir);
    if (opts.teacher_dir) |td| {
        try w.writeAll(",\n  \"teacher_dir\": ");
        try writeJsonString(w, td);
    }
    try w.writeAll(",\n  \"calibration_corpus\": ");
    try writeJsonString(w, opts.calibration_corpus);
    try w.writeAll(",\n  \"out_dir\": ");
    try writeJsonString(w, opts.out_dir);
    try w.print(",\n  \"steps\": {d},\n", .{opts.steps});
    try w.print("  \"seq_len\": {d},\n", .{opts.seq_len});
    try w.print("  \"eval_seqs\": {d},\n", .{opts.eval_seqs});
    try w.print("  \"seed\": {d},\n", .{opts.seed});
    try w.print("  \"target_bpw\": {d},\n", .{opts.target_bpw});
    try w.writeAll("  \"code_plan\": {\"low\": ");
    try writeJsonString(w, plan.low_name);
    try w.writeAll(", \"high\": ");
    try writeJsonString(w, plan.high_name);
    try w.print(", \"low_code_id\": {d}, \"high_code_id\": {d}, \"high_frac\": {d}, \"eff_code_bpw\": {d}}},\n", .{
        plan.low_code_id,
        plan.high_code_id,
        plan.high_frac,
        plan.eff_code_bpw,
    });
    try w.print("  \"lr_scale\": {d},\n", .{lr_scale});
    try w.print("  \"lr_cb\": {d},\n", .{opts.lr_cb});
    try w.print("  \"lr_profile\": \"{s}\",\n", .{@tagName(lr_profile)});
    try w.print("  \"calibration_tokens\": {d},\n", .{token_count});
    try w.print("  \"windows\": {d},\n", .{split.window_count});
    try w.print("  \"train_windows\": {d},\n", .{split.train_windows});
    try w.print("  \"eval_windows\": {d},\n", .{split.eval_windows});
    try w.print("  \"export\": {{\"tensor_count\": {d}, \"updated_row_scales\": {d}, \"updated_cb3_fields\": {d}}},\n", .{
        exp.tensor_count,
        exp.updated_row_scales,
        exp.updated_cb3_fields,
    });
    try w.writeAll("  \"layers\": [\n");
    for (reports, 0..) |r, idx| {
        try w.print(
            "    {{\"layer_index\": {d}, \"base_val_mse\": {d}, \"post_val_mse\": {d}, " ++
                "\"accepted\": {}, \"skipped_steps\": {d}, \"steps\": {d}, \"optimizer_steps\": {d}, " ++
                "\"has_val\": {}, \"num_sequences\": {d}, \"train_sequences\": {d}, \"val_sequences\": {d}, " ++
                "\"checksum\": {d}, \"initial_checksum\": {d}, \"param_checksum\": {d}, " ++
                "\"lr_scale\": {d}, \"lr_lut\": {d}, \"lr_norm\": {d}, \"eta_min\": {d}, " ++
                "\"exported\": {}, \"propagated\": {}}}",
            .{
                r.layer_index,
                r.base_val_mse,
                r.post_val_mse,
                r.accepted,
                r.skipped_steps,
                r.steps,
                r.optimizer_steps,
                r.has_val,
                r.num_sequences,
                r.train_sequences,
                r.val_sequences,
                r.checksum,
                r.initial_checksum,
                r.param_checksum,
                r.lr_scale,
                r.lr_lut,
                r.lr_norm,
                r.eta_min,
                r.exported,
                r.propagated,
            },
        );
        if (idx + 1 < reports.len) try w.writeByte(',');
        try w.writeByte('\n');
    }
    try w.writeAll("  ]\n}\n");
    try writeBytesFile(io, path, out.written());
}

pub fn computeBoundedWindows(
    has_teacher: bool,
    explicit_max: ?usize,
    eval_seqs: usize,
    per_window_scratch: u64,
    scratch_free: u64,
    patch_est: u64,
) !usize {
    var window_cap: usize = explicit_max orelse
        (if (has_teacher) DEFAULT_TEACHER_MAX_WINDOWS else std.math.maxInt(usize));
    if (has_teacher and per_window_scratch > 0) {
        const usable_free = scratch_free -| patch_est -| ds_model.MIN_DISK_SAFETY_BYTES;
        const budget = @min(DEFAULT_TEACHER_MAX_SCRATCH_BYTES, usable_free);
        const fit_windows: usize = @intCast(budget / per_window_scratch);
        if (fit_windows <= eval_seqs) return error.InsufficientScratchSpace;
        window_cap = @min(window_cap, fit_windows);
    }
    return window_cap;
}

/// Full-corpus QAD covers every non-held-out window: each optimizer step sees
/// `layerwise.Config.batch` windows, so ceil(train_windows / batch) steps per
/// epoch. This is the production override for `--steps`.
pub fn fullCorpusOptimizerSteps(train_windows: usize, epochs: usize) !usize {
    if (epochs == 0) return error.InvalidQadSteps;
    const full_batch: usize = (layerwise.Config{}).batch;
    if (full_batch == 0) return error.InvalidQadSteps;
    const steps_per_epoch = (train_windows + full_batch - 1) / full_batch;
    return std.math.mul(usize, steps_per_epoch, epochs) catch error.InvalidQadSteps;
}

pub fn runQadDsv41(
    allocator: Allocator,
    io: std.Io,
    opts: Options,
) !RunSummary {
    try validateOptions(opts);
    const plan = qad.selectV6CodePlan(opts.target_bpw) catch |err| switch (err) {
        error.InvalidTargetBpw => return error.InvalidTargetBpw,
        error.UnknownCodeName => return error.InvalidTargetBpw,
    };
    const lr_profile = qad.qadLrProfile(plan.eff_code_bpw);
    const lr_scale: f32 = blk: {
        const lr = opts.lr_scale orelse qad.defaultQadLrV6(plan.eff_code_bpw);
        if (!std.math.isFinite(lr) or lr < 0.0) return error.InvalidLearningRate;
        const lr_f: f32 = @floatCast(lr);
        if (!std.math.isFinite(lr_f)) return error.InvalidLearningRate;
        break :blk lr_f;
    };

    const tok_path = try std.fs.path.join(allocator, &.{ opts.checkpoint_dir, "tokenizer.json" });
    defer allocator.free(tok_path);
    var corpus = try tokenizeCorpusWindows(
        allocator,
        io,
        tok_path,
        opts.calibration_corpus,
        opts.seq_len,
        opts.eval_seqs,
    );
    defer corpus.deinit();
    var shell = try ds_model.ModelShell.init(allocator, io, opts.checkpoint_dir, .{});
    defer shell.deinit();
    const layer_count = shell.layerCount();
    if (layer_count == 0) return error.NoDecoderLayers;
    const active_layers = if (opts.max_layers) |ml| @min(ml, layer_count) else layer_count;

    var teacher_src_opt: ?ds_model.TeacherSource = null;
    defer if (teacher_src_opt) |*ts| ts.deinit();
    if (opts.teacher_dir) |tdir| {
        teacher_src_opt = try ds_model.TeacherSource.init(allocator, io, tdir, &shell.cfg);
    }

    const hidden = shell.hiddenSize();
    const stream_prefix = active_layers > 1;
    const res_dtype: ds_model.CalibDtype = if (opts.teacher_dir != null) .bf16 else .f32;

    const out_base = std.mem.trimEnd(u8, opts.out_dir, "/");
    const default_scratch_dir = if (opts.scratch_dir == null)
        try std.fmt.allocPrint(allocator, "{s}.scratch", .{if (out_base.len == 0) "qad_out" else out_base})
    else
        null;
    defer if (default_scratch_dir) |p| allocator.free(p);
    const scratch_dir = opts.scratch_dir orelse default_scratch_dir.?;
    const scratch_file = try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-calib.bf16" });
    defer allocator.free(scratch_file);

    const patch_est = shell.estimateOutputPatchBytes();
    const out_probe = if (std.fs.path.dirname(opts.out_dir)) |p| p else ".";
    const out_free = try ds_model.freeSpaceAtNearestExisting(allocator, out_probe);
    const out_need = std.math.add(u64, patch_est, ds_model.MIN_DISK_SAFETY_BYTES) catch
        return error.DiskSpaceOverflow;
    if (out_free < out_need) return error.InsufficientOutputSpace;

    const scratch_free = try ds_model.freeSpaceAtNearestExisting(allocator, scratch_file);
    const one_store = try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, hidden, .bf16);
    const one_target: u64 = if (opts.teacher_dir != null)
        try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, hidden, .f32)
    else
        0;
    const one_res: u64 = if (stream_prefix)
        try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, shell.cfg.hc_mult * hidden, res_dtype)
    else
        0;
    const one_pp: u64 = if (stream_prefix)
        try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, shell.cfg.hc_mult, .f32)
    else
        0;
    const per_window_scratch = one_store +| one_target +| one_res +| one_pp;

    const window_cap = try computeBoundedWindows(
        opts.teacher_dir != null,
        opts.max_windows,
        opts.eval_seqs,
        per_window_scratch,
        scratch_free,
        patch_est,
    );
    if (corpus.split.window_count > window_cap) {
        const capped_tokens = std.math.mul(usize, window_cap, opts.seq_len) catch
            return error.InsufficientCalibrationTokens;
        const trimmed = try allocator.dupe(u32, corpus.tokens[0..capped_tokens]);
        allocator.free(corpus.tokens);
        corpus.tokens = trimmed;
        corpus.split = try partitionWindows(capped_tokens, opts.seq_len, opts.eval_seqs);
    }
    const token_count = std.math.mul(usize, corpus.split.window_count, opts.seq_len) catch
        return error.InsufficientCalibrationTokens;

    const store_total = try ds_model.CalibStore.totalBytesFor(
        corpus.split.window_count,
        opts.seq_len,
        hidden,
        .bf16,
    );
    const target_total: u64 = if (opts.teacher_dir != null)
        try ds_model.CalibStore.totalBytesFor(
            corpus.split.window_count,
            opts.seq_len,
            hidden,
            .f32,
        )
    else
        0;
    const prefix_res_total: u64 = if (stream_prefix)
        try ds_model.CalibStore.totalBytesFor(
            corpus.split.window_count,
            opts.seq_len,
            shell.cfg.hc_mult * hidden,
            res_dtype,
        )
    else
        0;
    const prefix_pp_total: u64 = if (stream_prefix)
        try ds_model.CalibStore.totalBytesFor(
            corpus.split.window_count,
            opts.seq_len,
            shell.cfg.hc_mult,
            .f32,
        )
    else
        0;

    const scratch_stores = std.math.add(u64, store_total +| target_total, std.math.add(u64, prefix_res_total, prefix_pp_total) catch
        return error.DiskSpaceOverflow) catch return error.DiskSpaceOverflow;
    const scratch_with_patch = std.math.add(u64, scratch_stores, patch_est) catch
        return error.DiskSpaceOverflow;
    const scratch_need = std.math.add(u64, scratch_with_patch, ds_model.MIN_DISK_SAFETY_BYTES) catch
        return error.DiskSpaceOverflow;
    if (scratch_free < scratch_need) return error.InsufficientScratchSpace;

    const scratch_dir_owned = opts.scratch_dir == null;
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);
    defer {
        if (scratch_dir_owned) std.Io.Dir.cwd().deleteDir(io, scratch_dir) catch {};
    }
    defer std.Io.Dir.cwd().deleteFile(io, scratch_file) catch {};
    const target_file = try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-target.f32" });
    defer allocator.free(target_file);
    defer if (opts.teacher_dir != null) std.Io.Dir.cwd().deleteFile(io, target_file) catch {};
    const res_file = try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-res.calib" });
    defer allocator.free(res_file);
    const pp_file = try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-pp.f32" });
    defer allocator.free(pp_file);
    defer if (stream_prefix) {
        std.Io.Dir.cwd().deleteFile(io, res_file) catch {};
        std.Io.Dir.cwd().deleteFile(io, pp_file) catch {};
    };

    var overlay = ds_model.QadOverlay.init(allocator);
    defer overlay.deinit();
    var exporter = try ds_model.CheckpointExporter.begin(allocator, io, &shell, opts.out_dir);
    defer exporter.deinit();

    const resolved_steps = if (opts.full_corpus)
        try fullCorpusOptimizerSteps(corpus.split.train_windows, opts.epochs)
    else
        opts.steps;
    const lw_cfg = layerwise.Config{
        .steps = resolved_steps,
        .val = opts.eval_seqs,
        .target_bpw = opts.target_bpw,
        .lr_scale = lr_scale,
        .lr_lut = @floatCast(opts.lr_cb),
        .seed = layerwise.RNG_SEED_BASE +% opts.seed,
    };
    try lw_cfg.validate();

    const reports = try allocator.alloc(layerwise.LayerReport, active_layers);
    defer allocator.free(reports);
    var expected_exports: usize = 0;

    std.debug.print(
        "[qad-dsv41] accel=\"{s}\" layers={d}/{d} windows={d} (train={d} eval={d} seq_len={d}) steps={d} scratch={d} MiB teacher={s}\n",
        .{
            hi4_calib_accel.backendInfo(),
            active_layers,
            layer_count,
            corpus.split.window_count,
            corpus.split.train_windows,
            corpus.split.eval_windows,
            opts.seq_len,
            lw_cfg.steps,
            scratch_stores / (1024 * 1024),
            opts.teacher_dir orelse "none(ptq-self)",
        },
    );

    var target_store_opt: ?ds_model.CalibStore = null;
    defer if (target_store_opt) |*ts| ts.deinit();
    if (opts.teacher_dir != null) {
        target_store_opt = try ds_model.CalibStore.initFile(
            allocator,
            io,
            target_file,
            corpus.split.window_count,
            opts.seq_len,
            hidden,
            .f32,
        );
    }

    var res_store_opt: ?ds_model.CalibStore = null;
    defer if (res_store_opt) |*rs| rs.deinit();
    var pp_store_opt: ?ds_model.CalibStore = null;
    defer if (pp_store_opt) |*ps| ps.deinit();
    if (stream_prefix) {
        res_store_opt = try ds_model.CalibStore.initFile(
            allocator,
            io,
            res_file,
            corpus.split.window_count,
            opts.seq_len,
            shell.cfg.hc_mult * hidden,
            res_dtype,
        );
        pp_store_opt = try ds_model.CalibStore.initFile(
            allocator,
            io,
            pp_file,
            corpus.split.window_count,
            opts.seq_len,
            shell.cfg.hc_mult,
            .f32,
        );
        try shell.initPrefixStreams(allocator, corpus.tokens, opts.seq_len, &res_store_opt.?, &pp_store_opt.?);
    }

    for (0..active_layers) |li| {
        const layer_t0 = hi4_calib_accel.nowNs();
        var store = try ds_model.CalibStore.initFile(
            allocator,
            io,
            scratch_file,
            corpus.split.window_count,
            opts.seq_len,
            hidden,
            .bf16,
        );
        defer store.deinit();
        const input_t0 = hi4_calib_accel.nowNs();
        if (li == 0 or !stream_prefix) {
            try shell.captureLayerInputs(
                allocator,
                corpus.tokens,
                opts.seq_len,
                li,
                &store,
                &overlay,
            );
        } else {
            try shell.collapsePrefixToStore(
                allocator,
                &res_store_opt.?,
                &pp_store_opt.?,
                opts.seq_len,
                &store,
            );
        }
        const input_s = hi4_calib_accel.elapsedMs(input_t0) / 1000.0;
        const tgt_t0 = hi4_calib_accel.nowNs();
        if (teacher_src_opt) |*tsrc| {
            try tsrc.computeLayerTargets(
                allocator,
                &shell,
                li,
                &store,
                &target_store_opt.?,
                opts.seq_len,
            );
        }
        const tgt_s = hi4_calib_accel.elapsedMs(tgt_t0) / 1000.0;
        const qad_t0 = hi4_calib_accel.nowNs();
        var loader = try ds_model.LayerLoader.load(&shell, li, &overlay);
        defer loader.deinit();
        expected_exports += loader.exportEntryCount();
        var layer_lw_cfg = lw_cfg;
        layer_lw_cfg.target_bpw = loader.effectiveCodeBpw() catch opts.target_bpw;
        var ql = try shell.qadLayerStreaming(allocator, &loader, &store, opts.seq_len, .{
            .layerwise = layer_lw_cfg,
            .targets = null,
            .target_store = if (target_store_opt) |*ts| ts else null,
            .overlay = &overlay,
            .exporter = &exporter,
        });
        defer ql.deinit();
        reports[li] = try ql.run();
        if (!ql.exported) {
            try loader.commitPatch(&shell, &overlay, &exporter);
        }
        const qad_s = hi4_calib_accel.elapsedMs(qad_t0) / 1000.0;
        const prefix_t0 = hi4_calib_accel.nowNs();
        if (stream_prefix and li + 1 < active_layers) {
            try shell.advancePrefixStreams(
                allocator,
                &loader.layer,
                &loader.mhc,
                &res_store_opt.?,
                &pp_store_opt.?,
                opts.seq_len,
                li > 0,
            );
        }
        const prefix_s = hi4_calib_accel.elapsedMs(prefix_t0) / 1000.0;
        const layer_s = hi4_calib_accel.elapsedMs(layer_t0) / 1000.0;
        std.debug.print(
            "[qad-dsv41] layer {d}/{d}: input={d:.1}s targets={d:.1}s qad={d:.1}s prefix={d:.1}s total={d:.1}s base_val={e:.4} post_val={e:.4} accepted={}\n",
            .{
                li + 1,
                active_layers,
                input_s,
                tgt_s,
                qad_s,
                prefix_s,
                layer_s,
                reports[li].base_val_mse,
                reports[li].post_val_mse,
                reports[li].accepted,
            },
        );
    }

    try exporter.verifyRowScaleCount(expected_exports);
    const exp = try exporter.finish();
    const default_report = try std.fs.path.join(allocator, &.{ opts.out_dir, "qad.json" });
    defer allocator.free(default_report);
    try writeReportJson(
        allocator,
        io,
        default_report,
        opts,
        plan,
        lr_profile,
        lr_scale,
        corpus.split,
        token_count,
        reports,
        exp,
    );
    if (opts.report_path) |report_path| {
        if (!std.mem.eql(u8, report_path, default_report)) {
            try writeReportJson(
                allocator,
                io,
                report_path,
                opts,
                plan,
                lr_profile,
                lr_scale,
                corpus.split,
                token_count,
                reports,
                exp,
            );
        }
    }
    std.debug.print(
        "qad-dsv41: wrote {s} (layers={d}, windows={d}, tokens={d}, exported_row_scales={d}, exported_cb3={d})\n",
        .{
            opts.out_dir,
            active_layers,
            corpus.split.window_count,
            token_count,
            exp.updated_row_scales,
            exp.updated_cb3_fields,
        },
    );
    return .{
        .layer_count = active_layers,
        .token_count = token_count,
        .window_count = corpus.split.window_count,
        .train_windows = corpus.split.train_windows,
        .eval_windows = corpus.split.eval_windows,
        .export_result = exp,
        .lr_scale = lr_scale,
        .lr_profile = lr_profile,
        .plan = plan,
    };
}

pub fn runCli(allocator: Allocator, io: std.Io, raw_args: []const []const u8) !void {
    const parsed = parseArgs(raw_args) catch |err| {
        std.debug.print("qad-dsv41 error: {s}\n{s}", .{ @errorName(err), usage });
        return err;
    };
    if (parsed.help) {
        std.debug.print("{s}", .{usage});
        return;
    }
    const opts = parsed.options orelse return error.MissingQadDsv41Arguments;
    _ = try runQadDsv41(allocator, io, opts);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

fn testByteCodepoint(byte: u8) u21 {
    var next_extra: u21 = 256;
    for (0..256) |b| {
        const direct = (b >= '!' and b <= '~') or
            (b >= 0xA1 and b <= 0xAC) or
            (b >= 0xAE and b <= 0xFF);
        const cp: u21 = if (direct) @intCast(b) else blk: {
            const v = next_extra;
            next_extra += 1;
            break :blk v;
        };
        if (b == byte) return cp;
    }
    unreachable;
}

fn writeSyntheticByteTokenizer(allocator: Allocator, io: std.Io, path: []const u8) !void {
    var out = std.ArrayList(u8).empty;
    defer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    for (0..256) |b| {
        if (b != 0) try out.append(allocator, ',');
        const cp = testByteCodepoint(@intCast(b));
        var utf8: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(cp, &utf8) catch unreachable;
        try out.append(allocator, '"');
        if (n == 1 and (utf8[0] == '"' or utf8[0] == '\\')) try out.append(allocator, '\\');
        try out.appendSlice(allocator, utf8[0..n]);
        try out.append(allocator, '"');
        try out.append(allocator, ':');
        var id_buf: [16]u8 = undefined;
        const id_str = try std.fmt.bufPrint(&id_buf, "{d}", .{b});
        try out.appendSlice(allocator, id_str);
    }
    try out.appendSlice(allocator, "},\"merges\":[]},\"added_tokens\":[]}");
    try writeBytesFile(io, path, out.items);
}

test "qad-dsv41 parses options and partitions tokenizer windows" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const defaults = try parseArgs(&.{ "ckpt", "corpus.txt", "out" });
    try std.testing.expect(!defaults.help);
    const d = defaults.options.?;
    try std.testing.expectEqualStrings("ckpt", d.checkpoint_dir);
    try std.testing.expectEqualStrings("corpus.txt", d.calibration_corpus);
    try std.testing.expectEqualStrings("out", d.out_dir);
    try std.testing.expectEqual(@as(usize, 200), d.steps);
    try std.testing.expectEqual(@as(usize, 2048), d.seq_len);
    try std.testing.expectEqual(@as(usize, 8), d.eval_seqs);
    try std.testing.expectApproxEqAbs(@as(f64, 2.75), d.target_bpw, 1e-12);
    try std.testing.expectEqual(@as(u64, 0), d.seed);
    try std.testing.expect(d.lr_scale == null);
    try std.testing.expectApproxEqAbs(@as(f64, 0.01), d.lr_cb, 1e-12);
    try std.testing.expect(d.report_path == null);

    const explicit = try parseArgs(&.{
        "--steps",
        "2",
        "--seq-len=8",
        "--eval-seqs",
        "1",
        "--target-bpw",
        "2.5",
        "--seed",
        "7",
        "--lr-scale",
        "0.001",
        "--lr-cb=0.02",
        "--report",
        "report.json",
        "ckpt",
        "corpus",
        "out",
    });
    const e = explicit.options.?;
    try std.testing.expectEqual(@as(usize, 2), e.steps);
    try std.testing.expectEqual(@as(usize, 8), e.seq_len);
    try std.testing.expectEqual(@as(usize, 1), e.eval_seqs);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), e.target_bpw, 1e-12);
    try std.testing.expectEqual(@as(u64, 7), e.seed);
    try std.testing.expectApproxEqAbs(@as(f64, 0.001), e.lr_scale.?, 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 0.02), e.lr_cb, 1e-15);
    try std.testing.expectEqualStrings("report.json", e.report_path.?);

    const help = try parseArgs(&.{"--help"});
    try std.testing.expect(help.help);
    try std.testing.expectError(error.MissingQadDsv41Arguments, parseArgs(&.{"ckpt"}));
    try std.testing.expectError(error.UnknownQadDsv41Option, parseArgs(&.{ "--bogus", "a", "b", "c" }));
    try std.testing.expectError(error.InvalidQadSteps, parseArgs(&.{ "--steps", "0", "a", "b", "c" }));
    try std.testing.expectError(error.InvalidQadSeqLen, parseArgs(&.{ "--seq-len", "1", "a", "b", "c" }));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..dir_len];
    const tok_path = try std.fs.path.join(allocator, &.{ root, "tokenizer.json" });
    defer allocator.free(tok_path);
    const corpus_path = try std.fs.path.join(allocator, &.{ root, "corpus.txt" });
    defer allocator.free(corpus_path);
    const missing_tok = try std.fs.path.join(allocator, &.{ root, "missing-tokenizer.json" });
    defer allocator.free(missing_tok);
    const missing_corpus = try std.fs.path.join(allocator, &.{ root, "missing-corpus.txt" });
    defer allocator.free(missing_corpus);
    try writeSyntheticByteTokenizer(allocator, io, tok_path);
    try writeBytesFile(io, corpus_path, "abcdefghijklmnopqrstuvwxyz0123456789ABCD");

    var windows = try tokenizeCorpusWindows(allocator, io, tok_path, corpus_path, 8, 1);
    defer windows.deinit();
    try std.testing.expectEqual(@as(usize, 40), windows.tokens.len);
    try std.testing.expectEqual(@as(usize, 5), windows.split.window_count);
    try std.testing.expectEqual(@as(usize, 4), windows.split.train_windows);
    try std.testing.expectEqual(@as(usize, 1), windows.split.eval_windows);
    try std.testing.expectEqual(@as(usize, 4), windows.split.eval_start);
    try std.testing.expectEqual(@as(u32, 'a'), windows.tokens[0]);
    try std.testing.expectEqual(@as(u32, 'D'), windows.tokens[39]);

    try std.testing.expectError(
        error.MissingTokenizer,
        tokenizeCorpusWindows(allocator, io, missing_tok, corpus_path, 8, 1),
    );
    try std.testing.expectError(
        error.MissingCalibrationCorpus,
        tokenizeCorpusWindows(allocator, io, tok_path, missing_corpus, 8, 1),
    );
}

test "full-corpus QAD covers every training window and epoch" {
    try std.testing.expectEqual(@as(usize, 1), try fullCorpusOptimizerSteps(0, 1));
    try std.testing.expectEqual(@as(usize, 1), try fullCorpusOptimizerSteps(4, 1));
    try std.testing.expectEqual(@as(usize, 2), try fullCorpusOptimizerSteps(5, 1));
    try std.testing.expectEqual(@as(usize, 4), try fullCorpusOptimizerSteps(5, 2));
    try std.testing.expectError(error.InvalidQadSteps, fullCorpusOptimizerSteps(5, 0));
}

test "qad-dsv41 parses --teacher and --max-windows options" {
    const parsed = try parseArgs(&.{
        "--teacher",
        "/tmp/raw-teacher",
        "--max-windows=160",
        "--max-layers=1",
        "ckpt",
        "corpus.txt",
        "out",
    });
    const opts = parsed.options.?;
    try std.testing.expectEqualStrings("/tmp/raw-teacher", opts.teacher_dir.?);
    try std.testing.expectEqual(@as(usize, 160), opts.max_windows.?);
    try std.testing.expectEqual(@as(usize, 1), opts.max_layers.?);
    try std.testing.expectEqual(@as(usize, 180), DEFAULT_TEACHER_MAX_WINDOWS);
    try std.testing.expectError(error.InvalidTeacherDirectory, parseArgs(&.{ "--teacher=", "ckpt", "corpus", "out" }));
    try std.testing.expectError(error.InvalidMaxWindows, parseArgs(&.{ "--eval-seqs", "4", "--max-windows", "4", "ckpt", "corpus", "out" }));
    try std.testing.expectError(error.InvalidMaxLayers, parseArgs(&.{ "--max-layers", "0", "ckpt", "corpus", "out" }));

    // Teacher scratch bounds: 180 windows @ ~140 MiB/window on M5U ~36 GiB free,
    // tight disk clamps safely below 32 GiB / free space, and impossible disk errors.
    const dsv41_per_win: u64 = 140 * 1024 * 1024 + 32 * 1024;
    const gi36: u64 = 36 * 1024 * 1024 * 1024;
    const gi16: u64 = 16 * 1024 * 1024 * 1024;
    const mi100: u64 = 100 * 1024 * 1024;
    try std.testing.expectEqual(@as(usize, 180), try computeBoundedWindows(true, null, 8, dsv41_per_win, gi36, mi100));
    const tight_cap = try computeBoundedWindows(true, 180, 8, dsv41_per_win, gi16, mi100);
    try std.testing.expect(tight_cap > 8 and tight_cap < 120);
    try std.testing.expectError(
        error.InsufficientScratchSpace,
        computeBoundedWindows(true, null, 8, dsv41_per_win, 2 * 1024 * 1024 * 1024, mi100),
    );
}
