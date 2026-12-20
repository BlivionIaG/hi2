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
    \\  --resume           resume from per-layer scratch checkpoint if present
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
    resume_run: bool = false,
    stop_after_layer: ?usize = null,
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
        } else if (std.mem.eql(u8, name, "resume")) {
            opts.resume_run = true;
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
    effective_steps: usize,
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
    try w.print(",\n  \"steps\": {d},\n", .{effective_steps});
    try w.print("  \"requested_steps\": {d},\n", .{opts.steps});
    try w.print("  \"full_corpus\": {},\n", .{opts.full_corpus});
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

pub fn resolveBoundedWindowCap(
    has_teacher: bool,
    explicit_max: ?usize,
    eval_seqs: usize,
    per_window_scratch: u64,
    scratch_free: u64,
    patch_est: u64,
    has_resume_file: bool,
    saved_windows_opt: ?usize,
) !usize {
    const raw_cap = try computeBoundedWindows(
        has_teacher,
        explicit_max,
        eval_seqs,
        if (has_resume_file) 0 else per_window_scratch,
        scratch_free,
        if (has_resume_file) 0 else patch_est,
    );
    return if (saved_windows_opt) |sw| @min(raw_cap, sw) else raw_cap;
}

pub fn estimatePeakScratchStoresBytes(
    stream_prefix: bool,
    store_total: u64,
    target_total: u64,
    prefix_res_total: u64,
    prefix_pp_total: u64,
    student_shared_total: u64,
    teacher_shared_total: u64,
    has_resume_file: bool,
) !u64 {
    const staged_delta: u64 = if (stream_prefix)
        std.math.add(u64, prefix_res_total, std.math.add(u64, prefix_pp_total, student_shared_total) catch return error.DiskSpaceOverflow) catch return error.DiskSpaceOverflow
    else
        0;
    if (has_resume_file) {
        return std.math.add(u64, store_total +| target_total, staged_delta);
    }
    const prefix_live_plus_staged = std.math.mul(u64, staged_delta, 2) catch return error.DiskSpaceOverflow;
    const base_stores = std.math.add(u64, store_total +| target_total, teacher_shared_total) catch return error.DiskSpaceOverflow;
    return std.math.add(u64, base_stores, prefix_live_plus_staged);
}

/// Full-corpus QAD covers every non-held-out window: each optimizer step sees
/// `layerwise.Config.batch` windows, so ceil(train_windows / batch) steps per
/// epoch. This is the production override for `--steps`.
pub fn fullCorpusOptimizerSteps(train_windows: usize, epochs: usize) !usize {
    if (epochs == 0) return error.InvalidQadSteps;
    const full_batch: usize = (layerwise.Config{}).batch;
    if (full_batch == 0) return error.InvalidQadSteps;
    const steps_per_epoch = @max(@as(usize, 1), (train_windows + full_batch - 1) / full_batch);
    return std.math.mul(usize, steps_per_epoch, epochs) catch error.InvalidQadSteps;
}

fn fileExistsFlex(io: std.Io, path: []const u8) bool {
    const f = if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{}) catch return false
    else
        std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

fn dirExistsNonEmptyFlex(io: std.Io, path: []const u8) !bool {
    var d = if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true }) catch |err| switch (err) {
            error.FileNotFound => return false,
            else => return err,
        }
    else
        std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch |err| switch (err) {
            error.FileNotFound => return false,
            else => return err,
        };
    defer d.close(io);
    var it = d.iterate();
    return (try it.next(io)) != null;
}

fn deleteFileFlex(io: std.Io, path: []const u8) void {
    if (std.fs.path.isAbsolute(path)) {
        std.Io.Dir.deleteFileAbsolute(io, path) catch {};
    } else {
        std.Io.Dir.cwd().deleteFile(io, path) catch {};
    }
}

fn renameFileFlex(io: std.Io, old_path: []const u8, new_path: []const u8) !void {
    if (std.fs.path.isAbsolute(old_path) and std.fs.path.isAbsolute(new_path)) {
        try std.Io.Dir.renameAbsolute(old_path, new_path, io);
        return;
    }
    try std.Io.Dir.cwd().rename(old_path, std.Io.Dir.cwd(), new_path, io);
}

const RESUME_MAGIC = "HI2QADR2";

const ResumeSharedMeta = struct {
    groups: usize,
    has_compress: bool,
    has_index_k: bool,
    has_topk: bool,
    ckv_gen: u8,
    ik_gen: u8,
    topk_gen: u8,
};

const LoadedResumeState = struct {
    completed_layers: usize,
    expected_exports: usize,
    updated_row_scales: usize,
    updated_cb3_fields: usize,
    prefix_gen: u8,
    student_shared: ResumeSharedMeta,
    teacher_shared: ResumeSharedMeta,
};

fn computeRunFingerprint(
    config_bytes: []const u8,
    student_identity: u64,
    teacher_identity: ?u64,
    active_layers: usize,
    requested_max_windows: ?usize,
    window_count: usize,
    seq_len: usize,
    eval_seqs: usize,
    lw_cfg: layerwise.Config,
    stream_prefix: bool,
    tokens: []const u32,
) u64 {
    var h: u64 = 14695981039346656037;
    const fnv = struct {
        fn mix(acc: *u64, bytes: []const u8) void {
            for (bytes) |b| {
                acc.* ^= b;
                acc.* *%= 1099511628211;
            }
        }
        fn mixU64(acc: *u64, v: u64) void {
            var buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &buf, v, .little);
            mix(acc, &buf);
        }
    };
    fnv.mixU64(&h, config_bytes.len);
    fnv.mix(&h, config_bytes);
    fnv.mixU64(&h, student_identity);
    fnv.mixU64(&h, @intFromBool(teacher_identity != null));
    fnv.mixU64(&h, teacher_identity orelse 0);
    fnv.mixU64(&h, active_layers);
    fnv.mixU64(&h, if (requested_max_windows) |mw| @as(u64, mw) else std.math.maxInt(u64));
    fnv.mixU64(&h, window_count);
    fnv.mixU64(&h, seq_len);
    fnv.mixU64(&h, eval_seqs);
    fnv.mixU64(&h, lw_cfg.steps);
    fnv.mixU64(&h, @bitCast(lw_cfg.target_bpw));
    fnv.mixU64(&h, if (lw_cfg.lr_scale) |v| @as(u64, @as(u32, @bitCast(v))) else std.math.maxInt(u64));
    fnv.mixU64(&h, @as(u32, @bitCast(lw_cfg.lr_lut)));
    fnv.mixU64(&h, lw_cfg.seed);
    fnv.mixU64(&h, @intFromBool(stream_prefix));
    fnv.mixU64(&h, tokens.len);
    fnv.mix(&h, std.mem.sliceAsBytes(tokens));
    return h;
}

fn appendU64(list: *std.ArrayList(u8), a: Allocator, v: u64) !void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, v, .little);
    try list.appendSlice(a, &buf);
}

fn appendU32(list: *std.ArrayList(u8), a: Allocator, v: u32) !void {
    var buf: [4]u8 = undefined;
    std.mem.writeInt(u32, &buf, v, .little);
    try list.appendSlice(a, &buf);
}

fn appendLayerReport(list: *std.ArrayList(u8), a: Allocator, r: layerwise.LayerReport) !void {
    try appendU64(list, a, r.layer_index);
    try appendU32(list, a, @bitCast(r.base_val_mse));
    try appendU32(list, a, @bitCast(r.post_val_mse));
    try list.append(a, @intFromBool(r.accepted));
    try appendU64(list, a, r.skipped_steps);
    try appendU64(list, a, r.skipped_loss_steps);
    try appendU64(list, a, r.skipped_grad_steps);
    try appendU64(list, a, r.rolled_back_steps);
    try appendU64(list, a, r.steps);
    try appendU64(list, a, r.optimizer_steps);
    try list.append(a, @intFromBool(r.has_val));
    try appendU64(list, a, r.num_sequences);
    try appendU64(list, a, r.train_sequences);
    try appendU64(list, a, r.val_sequences);
    try appendU64(list, a, r.checksum);
    try appendU64(list, a, r.initial_checksum);
    try appendU64(list, a, r.param_checksum);
    try appendU32(list, a, @bitCast(r.lr_scale));
    try appendU32(list, a, @bitCast(r.lr_lut));
    try appendU32(list, a, @bitCast(r.lr_norm));
    try appendU32(list, a, @bitCast(r.eta_min));
    try list.append(a, @intFromBool(r.exported));
    try list.append(a, @intFromBool(r.propagated));
}

fn readU64(data: []const u8, pos: *usize) !u64 {
    if (pos.* + 8 > data.len) return error.CorruptResumeState;
    const v = std.mem.readInt(u64, data[pos.*..][0..8], .little);
    pos.* += 8;
    return v;
}

fn readU32(data: []const u8, pos: *usize) !u32 {
    if (pos.* + 4 > data.len) return error.CorruptResumeState;
    const v = std.mem.readInt(u32, data[pos.*..][0..4], .little);
    pos.* += 4;
    return v;
}

fn readU8(data: []const u8, pos: *usize) !u8 {
    if (pos.* + 1 > data.len) return error.CorruptResumeState;
    const v = data[pos.*];
    pos.* += 1;
    return v;
}

fn readLayerReport(data: []const u8, pos: *usize) !layerwise.LayerReport {
    return .{
        .layer_index = @intCast(try readU64(data, pos)),
        .base_val_mse = @bitCast(try readU32(data, pos)),
        .post_val_mse = @bitCast(try readU32(data, pos)),
        .accepted = (try readU8(data, pos)) != 0,
        .skipped_steps = @intCast(try readU64(data, pos)),
        .skipped_loss_steps = @intCast(try readU64(data, pos)),
        .skipped_grad_steps = @intCast(try readU64(data, pos)),
        .rolled_back_steps = @intCast(try readU64(data, pos)),
        .steps = @intCast(try readU64(data, pos)),
        .optimizer_steps = @intCast(try readU64(data, pos)),
        .has_val = (try readU8(data, pos)) != 0,
        .num_sequences = @intCast(try readU64(data, pos)),
        .train_sequences = @intCast(try readU64(data, pos)),
        .val_sequences = @intCast(try readU64(data, pos)),
        .checksum = try readU64(data, pos),
        .initial_checksum = try readU64(data, pos),
        .param_checksum = try readU64(data, pos),
        .lr_scale = @bitCast(try readU32(data, pos)),
        .lr_lut = @bitCast(try readU32(data, pos)),
        .lr_norm = @bitCast(try readU32(data, pos)),
        .eta_min = @bitCast(try readU32(data, pos)),
        .exported = (try readU8(data, pos)) != 0,
        .propagated = (try readU8(data, pos)) != 0,
    };
}

fn peekResumeWindowCount(io: std.Io, path: []const u8) !usize {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const hdr_len = RESUME_MAGIC.len + 16;
    var hdr: [RESUME_MAGIC.len + 16]u8 = undefined;
    const file_len = try file.length(io);
    if (file_len < hdr_len) return error.CorruptResumeState;
    const got = try file.readPositionalAll(io, &hdr, 0);
    if (got != hdr_len) return error.CorruptResumeState;
    if (!std.mem.eql(u8, hdr[0..RESUME_MAGIC.len], RESUME_MAGIC)) return error.CorruptResumeState;
    const saved_windows_u64 = std.mem.readInt(u64, hdr[RESUME_MAGIC.len + 8 ..][0..8], .little);
    if (saved_windows_u64 == 0 or saved_windows_u64 > std.math.maxInt(usize)) {
        return error.CorruptResumeState;
    }
    return @intCast(saved_windows_u64);
}

fn writeResumeStateAtomic(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    fingerprint: u64,
    window_count: usize,
    completed_layers: usize,
    expected_exports: usize,
    prefix_gen: u8,
    exporter: *const ds_model.CheckpointExporter,
    student_shared: ?*const ds_model.SharedAttnStores,
    teacher_shared: ?*const ds_model.SharedAttnStores,
    reports: []const layerwise.LayerReport,
    overlay: *const ds_model.QadOverlay,
) !void {
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);
    try buf.appendSlice(allocator, RESUME_MAGIC);
    try appendU64(&buf, allocator, fingerprint);
    try appendU64(&buf, allocator, window_count);
    try appendU64(&buf, allocator, completed_layers);
    try appendU64(&buf, allocator, expected_exports);
    try appendU64(&buf, allocator, exporter.updated_row_scales);
    try appendU64(&buf, allocator, exporter.updated_cb3_fields);
    try buf.append(allocator, prefix_gen & 1);

    const writeSharedMeta = struct {
        fn write(b: *std.ArrayList(u8), a: Allocator, s_opt: ?*const ds_model.SharedAttnStores) !void {
            if (s_opt) |s| {
                try appendU64(b, a, s.effectiveCompressGroups());
                const flags: u8 = (@as(u8, @intFromBool(s.effectiveHasCompress()))) |
                    (@as(u8, @intFromBool(s.effectiveHasIndexK())) << 1) |
                    (@as(u8, @intFromBool(s.effectiveHasTopk())) << 2);
                try b.append(a, flags);
                const gens: u8 = (s.effectiveCkvGen() & 1) |
                    ((s.effectiveIkGen() & 1) << 1) |
                    ((s.effectiveTopkGen() & 1) << 2);
                try b.append(a, gens);
            } else {
                try appendU64(b, a, 0);
                try b.append(a, 0);
                try b.append(a, 0);
            }
        }
    }.write;
    try writeSharedMeta(&buf, allocator, student_shared);
    try writeSharedMeta(&buf, allocator, teacher_shared);

    for (reports[0..completed_layers]) |rep| {
        try appendLayerReport(&buf, allocator, rep);
    }
    try overlay.serialize(&buf, allocator);

    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{path});
    defer allocator.free(tmp_path);
    const file = if (std.fs.path.isAbsolute(tmp_path))
        try std.Io.Dir.createFileAbsolute(io, tmp_path, .{ .read = true, .truncate = true })
    else
        try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .read = true, .truncate = true });
    var closed = false;
    errdefer {
        if (!closed) file.close(io);
        deleteFileFlex(io, tmp_path);
    }
    var woff: usize = 0;
    const chunk: usize = 64 * 1024 * 1024;
    while (woff < buf.items.len) {
        const end = @min(woff + chunk, buf.items.len);
        try file.writeStreamingAll(io, buf.items[woff..end]);
        woff = end;
    }
    try file.sync(io);
    file.close(io);
    closed = true;
    try renameFileFlex(io, tmp_path, path);
}

fn loadResumeState(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    expected_fingerprint: u64,
    active_layers: usize,
    reports_out: []layerwise.LayerReport,
    overlay_out: *ds_model.QadOverlay,
) !LoadedResumeState {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const file_len = try file.length(io);
    const max_resume_bytes: u64 = 4 * @as(u64, 1024 * 1024 * 1024);
    if (file_len < RESUME_MAGIC.len + 74 or file_len > max_resume_bytes) {
        return error.CorruptResumeState;
    }
    const data = try allocator.alloc(u8, @intCast(file_len));
    defer allocator.free(data);
    var roff: usize = 0;
    const chunk: usize = 64 * 1024 * 1024;
    while (roff < data.len) {
        const end = @min(roff + chunk, data.len);
        const got = try file.readPositionalAll(io, data[roff..end], roff);
        if (got != end - roff) return error.CorruptResumeState;
        roff = end;
    }

    var pos: usize = 0;
    if (!std.mem.eql(u8, data[0..RESUME_MAGIC.len], RESUME_MAGIC)) return error.CorruptResumeState;
    pos += RESUME_MAGIC.len;
    const fp = try readU64(data, &pos);
    if (fp != expected_fingerprint) return error.ResumeConfigMismatch;
    _ = try readU64(data, &pos); // saved window_count (already enforced in fingerprint & window_cap)
    const completed_layers: usize = @intCast(try readU64(data, &pos));
    if (completed_layers > active_layers or completed_layers > reports_out.len) {
        return error.CorruptResumeState;
    }
    const expected_exports: usize = @intCast(try readU64(data, &pos));
    const updated_row_scales: usize = @intCast(try readU64(data, &pos));
    const updated_cb3_fields: usize = @intCast(try readU64(data, &pos));
    const prefix_gen: u8 = (try readU8(data, &pos)) & 1;

    const readSharedMeta = struct {
        fn read(d: []const u8, p: *usize) !ResumeSharedMeta {
            const g: usize = @intCast(try readU64(d, p));
            const flags = try readU8(d, p);
            const gens = try readU8(d, p);
            return .{
                .groups = g,
                .has_compress = (flags & 1) != 0,
                .has_index_k = (flags & 2) != 0,
                .has_topk = (flags & 4) != 0,
                .ckv_gen = gens & 1,
                .ik_gen = (gens >> 1) & 1,
                .topk_gen = (gens >> 2) & 1,
            };
        }
    }.read;
    const student_shared = try readSharedMeta(data, &pos);
    const teacher_shared = try readSharedMeta(data, &pos);

    for (0..completed_layers) |li| {
        reports_out[li] = try readLayerReport(data, &pos);
    }
    try overlay_out.deserializeInto(data, &pos);
    if (pos != data.len) return error.CorruptResumeState;

    return .{
        .completed_layers = completed_layers,
        .expected_exports = expected_exports,
        .updated_row_scales = updated_row_scales,
        .updated_cb3_fields = updated_cb3_fields,
        .prefix_gen = prefix_gen,
        .student_shared = student_shared,
        .teacher_shared = teacher_shared,
    };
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
    try shell.cfg.validateCandidateSeqLen(opts.seq_len);
    const layer_count = shell.layerCount();
    if (layer_count == 0) return error.NoDecoderLayers;
    const active_layers = if (opts.max_layers) |ml| @min(ml, layer_count) else layer_count;

    var teacher_src_opt: ?ds_model.TeacherSource = null;
    defer if (teacher_src_opt) |*ts| ts.deinit();
    if (opts.teacher_dir) |tdir| {
        teacher_src_opt = try ds_model.TeacherSource.init(allocator, io, tdir, &shell.cfg);
        try teacher_src_opt.?.cfg.validateCandidateSeqLen(opts.seq_len);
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
    const resume_file = try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-resume.bin" });
    defer allocator.free(resume_file);

    const has_resume_file = if (opts.resume_run) fileExistsFlex(io, resume_file) else false;
    if (opts.resume_run and !has_resume_file) {
        if (try dirExistsNonEmptyFlex(io, opts.out_dir)) return error.MissingResumeState;
    }

    const patch_est = shell.estimateOutputPatchBytes();
    const out_probe = if (std.fs.path.dirname(opts.out_dir)) |p| p else ".";
    const out_free = try ds_model.freeSpaceAtNearestExisting(allocator, out_probe);
    const out_need = std.math.add(u64, patch_est, ds_model.MIN_DISK_SAFETY_BYTES) catch
        return error.DiskSpaceOverflow;
    if (out_free < out_need) return error.InsufficientOutputSpace;

    const qk_dim = shell.cfg.qk_nope_head_dim + shell.cfg.qk_rope_head_dim;
    const idx_head_dim = if (shell.cfg.index_head_dim > 0) shell.cfg.index_head_dim else 128;
    const idx_topk = shell.cfg.index_topk;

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
    const one_shared_side: u64 = if (stream_prefix and qk_dim > 0)
        (try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, qk_dim, .f32)) +|
            (if (idx_topk > 0)
                (try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, idx_head_dim, .f32)) +|
                    (try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, idx_topk, .i32))
            else
                0)
    else
        0;
    const one_teacher_shared: u64 = if (opts.teacher_dir != null and qk_dim > 0)
        (try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, qk_dim, .f32)) +|
            (if (idx_topk > 0)
                (try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, idx_head_dim, .f32)) +|
                    (try ds_model.CalibStore.totalBytesFor(1, opts.seq_len, idx_topk, .i32))
            else
                0)
    else
        0;
    const staged_mult: u64 = if (stream_prefix) 2 else 1;
    const per_window_scratch = one_store +| one_target +| (one_res *| staged_mult) +| (one_pp *| staged_mult) +| (one_shared_side *| staged_mult) +| one_teacher_shared;

    const saved_windows_opt: ?usize = if (has_resume_file)
        try peekResumeWindowCount(io, resume_file)
    else
        null;
    const window_cap = try resolveBoundedWindowCap(
        opts.teacher_dir != null,
        opts.max_windows,
        opts.eval_seqs,
        per_window_scratch,
        scratch_free,
        patch_est,
        has_resume_file,
        saved_windows_opt,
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
    const student_shared_total: u64 = if (stream_prefix)
        std.math.mul(u64, @intCast(corpus.split.window_count), one_shared_side) catch return error.DiskSpaceOverflow
    else
        0;
    const teacher_shared_total: u64 = std.math.mul(
        u64,
        @intCast(corpus.split.window_count),
        one_teacher_shared,
    ) catch return error.DiskSpaceOverflow;

    const scratch_stores = try estimatePeakScratchStoresBytes(
        stream_prefix,
        store_total,
        target_total,
        prefix_res_total,
        prefix_pp_total,
        student_shared_total,
        teacher_shared_total,
        has_resume_file,
    );
    if (!has_resume_file) {
        const scratch_with_patch = std.math.add(u64, scratch_stores, patch_est) catch
            return error.DiskSpaceOverflow;
        const scratch_need = std.math.add(u64, scratch_with_patch, ds_model.MIN_DISK_SAFETY_BYTES) catch
            return error.DiskSpaceOverflow;
        if (scratch_free < scratch_need) return error.InsufficientScratchSpace;
    } else {
        const resume_headroom = std.math.add(u64, scratch_stores, ds_model.MIN_DISK_SAFETY_BYTES) catch
            return error.DiskSpaceOverflow;
        if (scratch_free < resume_headroom) return error.InsufficientScratchSpace;
    }

    const scratch_dir_owned = opts.scratch_dir == null;
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);
    const target_file = try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-target.f32" });
    defer allocator.free(target_file);
    const res_files = [2][]u8{
        try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-res.gen0.calib" }),
        try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-res.gen1.calib" }),
    };
    defer {
        allocator.free(res_files[0]);
        allocator.free(res_files[1]);
    }
    const pp_files = [2][]u8{
        try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-pp.gen0.f32" }),
        try std.fs.path.join(allocator, &.{ scratch_dir, "qad-dsv41-pp.gen1.f32" }),
    };
    defer {
        allocator.free(pp_files[0]);
        allocator.free(pp_files[1]);
    }

    var run_completed = false;
    defer {
        if (run_completed) {
            deleteFileFlex(io, scratch_file);
            deleteFileFlex(io, resume_file);
            if (opts.teacher_dir != null) deleteFileFlex(io, target_file);
            if (stream_prefix) {
                deleteFileFlex(io, res_files[0]);
                deleteFileFlex(io, res_files[1]);
                deleteFileFlex(io, pp_files[0]);
                deleteFileFlex(io, pp_files[1]);
            }
            if (scratch_dir_owned) std.Io.Dir.cwd().deleteDir(io, scratch_dir) catch {};
        }
    }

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

    const student_identity = shell.contentFingerprint();
    const teacher_identity: ?u64 = if (teacher_src_opt) |*ts| try ts.contentFingerprint() else null;
    const fingerprint = computeRunFingerprint(
        shell.config_bytes,
        student_identity,
        teacher_identity,
        active_layers,
        opts.max_windows,
        corpus.split.window_count,
        opts.seq_len,
        opts.eval_seqs,
        lw_cfg,
        stream_prefix,
        corpus.tokens,
    );

    const reports = try allocator.alloc(layerwise.LayerReport, active_layers);
    defer allocator.free(reports);

    var overlay = ds_model.QadOverlay.init(allocator);
    defer overlay.deinit();

    var start_layer: usize = 0;
    var expected_exports: usize = 0;
    var resumed_state: ?LoadedResumeState = null;
    if (has_resume_file) {
        resumed_state = try loadResumeState(
            allocator,
            io,
            resume_file,
            fingerprint,
            active_layers,
            reports,
            &overlay,
        );
        start_layer = resumed_state.?.completed_layers;
        expected_exports = resumed_state.?.expected_exports;
    }

    var exporter = if (resumed_state) |rs|
        try ds_model.CheckpointExporter.resumeExisting(
            allocator,
            io,
            &shell,
            opts.out_dir,
            rs.updated_row_scales,
            rs.updated_cb3_fields,
        )
    else
        try ds_model.CheckpointExporter.begin(allocator, io, &shell, opts.out_dir);
    defer exporter.deinit();
    // Never delete completed layers/shards on mid-run errors once cloning has started.
    exporter.keep_on_error = true;

    std.debug.print(
        "[qad-dsv41] accel=\"{s}\" layers={d}/{d} start_layer={d} windows={d} (train={d} eval={d} seq_len={d}) steps={d} scratch={d} MiB teacher={s} resume={}\n",
        .{
            hi4_calib_accel.backendInfo(),
            active_layers,
            layer_count,
            start_layer,
            corpus.split.window_count,
            corpus.split.train_windows,
            corpus.split.eval_windows,
            opts.seq_len,
            lw_cfg.steps,
            scratch_stores / (1024 * 1024),
            opts.teacher_dir orelse "none(ptq-self)",
            resumed_state != null,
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

    var student_shared_opt: ?ds_model.SharedAttnStores = null;
    defer {
        if (student_shared_opt) |*ss| {
            if (run_completed) ss.deleteAllFiles();
            ss.deinit();
        }
    }
    var teacher_shared_opt: ?ds_model.SharedAttnStores = null;
    defer {
        if (teacher_shared_opt) |*ts| {
            if (run_completed) ts.deleteAllFiles();
            ts.deinit();
        }
    }

    if (qk_dim > 0) {
        student_shared_opt = try ds_model.SharedAttnStores.init(
            allocator,
            io,
            scratch_dir,
            "student",
            corpus.split.window_count,
            opts.seq_len,
            qk_dim,
            idx_head_dim,
            idx_topk,
        );
        if (resumed_state) |rs| {
            try student_shared_opt.?.reopenExisting(
                rs.student_shared.groups,
                rs.student_shared.has_compress,
                rs.student_shared.has_index_k,
                rs.student_shared.has_topk,
                rs.student_shared.ckv_gen,
                rs.student_shared.ik_gen,
                rs.student_shared.topk_gen,
            );
        }
        if (opts.teacher_dir != null) {
            teacher_shared_opt = try ds_model.SharedAttnStores.init(
                allocator,
                io,
                scratch_dir,
                "teacher",
                corpus.split.window_count,
                opts.seq_len,
                qk_dim,
                idx_head_dim,
                idx_topk,
            );
            if (resumed_state) |rs| {
                try teacher_shared_opt.?.reopenExisting(
                    rs.teacher_shared.groups,
                    rs.teacher_shared.has_compress,
                    rs.teacher_shared.has_index_k,
                    rs.teacher_shared.has_topk,
                    rs.teacher_shared.ckv_gen,
                    rs.teacher_shared.ik_gen,
                    rs.teacher_shared.topk_gen,
                );
            }
        }
    }

    var prefix_gen: u8 = if (resumed_state) |rs| rs.prefix_gen else 0;
    var res_store_opt: ?ds_model.CalibStore = null;
    defer if (res_store_opt) |*rs| rs.deinit();
    var pp_store_opt: ?ds_model.CalibStore = null;
    defer if (pp_store_opt) |*ps| ps.deinit();
    if (stream_prefix) {
        if (resumed_state != null) {
            res_store_opt = try ds_model.CalibStore.openExisting(
                allocator,
                io,
                res_files[prefix_gen],
                corpus.split.window_count,
                opts.seq_len,
                shell.cfg.hc_mult * hidden,
                res_dtype,
            );
            pp_store_opt = try ds_model.CalibStore.openExisting(
                allocator,
                io,
                pp_files[prefix_gen],
                corpus.split.window_count,
                opts.seq_len,
                shell.cfg.hc_mult,
                .f32,
            );
        } else {
            res_store_opt = try ds_model.CalibStore.initFile(
                allocator,
                io,
                res_files[0],
                corpus.split.window_count,
                opts.seq_len,
                shell.cfg.hc_mult * hidden,
                res_dtype,
            );
            pp_store_opt = try ds_model.CalibStore.initFile(
                allocator,
                io,
                pp_files[0],
                corpus.split.window_count,
                opts.seq_len,
                shell.cfg.hc_mult,
                .f32,
            );
            try shell.initPrefixStreams(allocator, corpus.tokens, opts.seq_len, &res_store_opt.?, &pp_store_opt.?);
            try res_store_opt.?.sync();
            try pp_store_opt.?.sync();
            try writeResumeStateAtomic(
                allocator,
                io,
                resume_file,
                fingerprint,
                corpus.split.window_count,
                0,
                0,
                0,
                &exporter,
                if (student_shared_opt) |*ss| ss else null,
                if (teacher_shared_opt) |*ts| ts else null,
                reports,
                &overlay,
            );
        }
    } else if (resumed_state == null) {
        try writeResumeStateAtomic(
            allocator,
            io,
            resume_file,
            fingerprint,
            corpus.split.window_count,
            0,
            0,
            0,
            &exporter,
            if (student_shared_opt) |*ss| ss else null,
            if (teacher_shared_opt) |*ts| ts else null,
            reports,
            &overlay,
        );
    }

    for (start_layer..active_layers) |li| {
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
            try tsrc.computeLayerTargetsShared(
                allocator,
                &shell,
                li,
                &store,
                &target_store_opt.?,
                opts.seq_len,
                if (teacher_shared_opt) |*ts| ts else null,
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
            .shared_stores = if (student_shared_opt) |*ss| ss else null,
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
            const next_gen: u8 = 1 - prefix_gen;
            var res_next = try res_store_opt.?.cloneTo(res_files[next_gen]);
            var res_next_owned = true;
            errdefer if (res_next_owned) res_next.deinit();
            var pp_next = try pp_store_opt.?.cloneTo(pp_files[next_gen]);
            var pp_next_owned = true;
            errdefer if (pp_next_owned) pp_next.deinit();
            if (student_shared_opt) |*ss| {
                errdefer ss.discardStaged();
            }
            try shell.advancePrefixStreamsShared(
                allocator,
                &loader.layer,
                &loader.mhc,
                &res_next,
                &pp_next,
                opts.seq_len,
                li > 0,
                if (student_shared_opt) |*ss| ss else null,
                true,
            );
            try res_next.sync();
            try pp_next.sync();
            if (student_shared_opt) |*ss| {
                try ss.syncStaged();
            }
            try exporter.syncShards();
            // Commit the resume file BEFORE retiring the previous prefix/shared
            // generation so a crash before rename never exposes `li + 1` stores
            // with `completed_layers = li`.
            try writeResumeStateAtomic(
                allocator,
                io,
                resume_file,
                fingerprint,
                corpus.split.window_count,
                li + 1,
                expected_exports,
                next_gen,
                &exporter,
                if (student_shared_opt) |*ss| ss else null,
                if (teacher_shared_opt) |*ts| ts else null,
                reports,
                &overlay,
            );
            res_store_opt.?.deinit();
            res_store_opt = res_next;
            res_next_owned = false;
            deleteFileFlex(io, res_files[prefix_gen]);
            pp_store_opt.?.deinit();
            pp_store_opt = pp_next;
            pp_next_owned = false;
            deleteFileFlex(io, pp_files[prefix_gen]);
            if (student_shared_opt) |*ss| {
                ss.activateStaged();
            }
            prefix_gen = next_gen;
        } else {
            try exporter.syncShards();
            try writeResumeStateAtomic(
                allocator,
                io,
                resume_file,
                fingerprint,
                corpus.split.window_count,
                li + 1,
                expected_exports,
                prefix_gen,
                &exporter,
                if (student_shared_opt) |*ss| ss else null,
                if (teacher_shared_opt) |*ts| ts else null,
                reports,
                &overlay,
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
        if (opts.stop_after_layer) |stop_at| {
            if (li + 1 >= stop_at) return error.StoppedAtRequestedLayer;
        }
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
        resolved_steps,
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
                resolved_steps,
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
    run_completed = true;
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
    try std.testing.expectError(error.MissingOptionValue, parseArgs(&.{ "--teacher=", "ckpt", "corpus", "out" }));
    try std.testing.expectError(error.InvalidTeacherDirectory, parseArgs(&.{ "--teacher", "", "ckpt", "corpus", "out" }));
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
    // On resume, passing per_window_scratch=0 must still preserve the original
    // disk-capped `saved_windows` instead of expanding back to `DEFAULT_TEACHER_MAX_WINDOWS`.
    const resumed_cap = try resolveBoundedWindowCap(true, null, 8, dsv41_per_win, gi16, mi100, true, tight_cap);
    try std.testing.expectEqual(tight_cap, resumed_cap);
    try std.testing.expectError(
        error.InsufficientScratchSpace,
        computeBoundedWindows(true, null, 8, dsv41_per_win, 2 * 1024 * 1024 * 1024, mi100),
    );
    // Multi-layer scratch budget accounts for two simultaneous prefix + student-shared generations
    // on initial run and one additional staged generation on resume.
    const fresh_peak = try estimatePeakScratchStoresBytes(true, 100, 200, 400, 20, 80, 90, false);
    try std.testing.expectEqual(@as(u64, 100 + 200 + 90 + 2 * (400 + 20 + 80)), fresh_peak);
    const resume_peak = try estimatePeakScratchStoresBytes(true, 100, 200, 400, 20, 80, 90, true);
    try std.testing.expectEqual(@as(u64, 100 + 200 + 400 + 20 + 80), resume_peak);
}

test "qad-dsv41 parses --resume option" {
    const parsed = try parseArgs(&.{ "--resume", "ckpt", "corpus.txt", "out" });
    try std.testing.expect(parsed.options.?.resume_run);
}

test "qad-dsv41 candidate block guard and per-layer --resume bit-parity across partial indexer sharing" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..dir_len];

    const ptq_dir = try std.fs.path.join(allocator, &.{ root, "ptq" });
    defer allocator.free(ptq_dir);
    const teacher_dir = try std.fs.path.join(allocator, &.{ root, "teacher" });
    defer allocator.free(teacher_dir);
    try ds_model.buildPartialSparseV41FixtureForTest(allocator, io, ptq_dir, true, 0.05, null, 8);
    try ds_model.buildPartialSparseV41FixtureForTest(allocator, io, teacher_dir, false, 0.05, null, 8);

    const tok_path = try std.fs.path.join(allocator, &.{ ptq_dir, "tokenizer.json" });
    defer allocator.free(tok_path);
    try writeSyntheticByteTokenizer(allocator, io, tok_path);

    const corpus_path = try std.fs.path.join(allocator, &.{ root, "corpus.txt" });
    defer allocator.free(corpus_path);
    try writeBytesFile(
        io,
        corpus_path,
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!?" ++
            "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!?",
    );

    const out_blocked = try std.fs.path.join(allocator, &.{ root, "out_blocked" });
    defer allocator.free(out_blocked);
    // seq_len=12 exceeds candidate_topk_blocks * candidate_block_size = 8 -> fail fast.
    try std.testing.expectError(
        error.UnsupportedCandidateBlockFiltering,
        runQadDsv41(allocator, io, .{
            .checkpoint_dir = ptq_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_blocked,
            .teacher_dir = teacher_dir,
            .seq_len = 12,
            .eval_seqs = 1,
            .steps = 2,
            .max_layers = 5,
        }),
    );

    // Uninterrupted 5-layer run (`SWA -> kv+idx r2 -> kv+idx r1 -> idx-only -> consumer`).
    const out_full = try std.fs.path.join(allocator, &.{ root, "out_full" });
    defer allocator.free(out_full);
    const scratch_full = try std.fs.path.join(allocator, &.{ root, "scratch_full" });
    defer allocator.free(scratch_full);
    const full_summary = try runQadDsv41(allocator, io, .{
        .checkpoint_dir = ptq_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_full,
        .teacher_dir = teacher_dir,
        .scratch_dir = scratch_full,
        .seq_len = 8,
        .eval_seqs = 1,
        .steps = 4,
        .max_windows = 5,
        .max_layers = 5,
        .resume_run = true,
    });
    try std.testing.expectEqual(@as(usize, 5), full_summary.layer_count);

    // Simulate interruption after 3 layers (L0=SWA, L1=kv+idx r2, L2=kv+idx r1 done;
    // L3=index_source-only, L4=consumer remaining), then resume and assert exact
    // bit-for-bit parity in output safetensors and summary counts.
    const out_res = try std.fs.path.join(allocator, &.{ root, "out_res" });
    defer allocator.free(out_res);
    const scratch_res = try std.fs.path.join(allocator, &.{ root, "scratch_res" });
    defer allocator.free(scratch_res);

    try std.testing.expectError(
        error.StoppedAtRequestedLayer,
        runQadDsv41(allocator, io, .{
            .checkpoint_dir = ptq_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_res,
            .teacher_dir = teacher_dir,
            .scratch_dir = scratch_res,
            .seq_len = 8,
            .eval_seqs = 1,
            .steps = 4,
            .max_windows = 5,
            .max_layers = 5,
            .resume_run = true,
            .stop_after_layer = 3,
        }),
    );

    const res_summary = try runQadDsv41(allocator, io, .{
        .checkpoint_dir = ptq_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_res,
        .teacher_dir = teacher_dir,
        .scratch_dir = scratch_res,
        .seq_len = 8,
        .eval_seqs = 1,
        .steps = 4,
        .max_windows = 5,
        .max_layers = 5,
        .resume_run = true,
    });
    try std.testing.expectEqual(full_summary.layer_count, res_summary.layer_count);
    try std.testing.expectEqual(full_summary.export_result.updated_row_scales, res_summary.export_result.updated_row_scales);
    try std.testing.expectEqual(full_summary.export_result.updated_cb3_fields, res_summary.export_result.updated_cb3_fields);

    const full_shard_p = try std.fs.path.join(allocator, &.{ out_full, "model.safetensors" });
    defer allocator.free(full_shard_p);
    const full_f = try std.Io.Dir.openFileAbsolute(io, full_shard_p, .{});
    defer full_f.close(io);
    const full_len = try full_f.length(io);
    const full_bytes = try allocator.alloc(u8, @intCast(full_len));
    defer allocator.free(full_bytes);
    try std.testing.expectEqual(full_bytes.len, try full_f.readPositionalAll(io, full_bytes, 0));

    const res_shard_p = try std.fs.path.join(allocator, &.{ out_res, "model.safetensors" });
    defer allocator.free(res_shard_p);
    const res_f = try std.Io.Dir.openFileAbsolute(io, res_shard_p, .{});
    defer res_f.close(io);
    const res_len = try res_f.length(io);
    try std.testing.expectEqual(full_len, res_len);
    const res_bytes = try allocator.alloc(u8, @intCast(res_len));
    defer allocator.free(res_bytes);
    try std.testing.expectEqual(res_bytes.len, try res_f.readPositionalAll(io, res_bytes, 0));
    try std.testing.expectEqualSlices(u8, full_bytes, res_bytes);

    const full_rep_p = try std.fs.path.join(allocator, &.{ out_full, "qad.json" });
    defer allocator.free(full_rep_p);
    const full_rf = try std.Io.Dir.openFileAbsolute(io, full_rep_p, .{});
    defer full_rf.close(io);
    const full_rlen = try full_rf.length(io);
    const full_rbytes = try allocator.alloc(u8, @intCast(full_rlen));
    defer allocator.free(full_rbytes);
    try std.testing.expectEqual(full_rbytes.len, try full_rf.readPositionalAll(io, full_rbytes, 0));

    const res_rep_p = try std.fs.path.join(allocator, &.{ out_res, "qad.json" });
    defer allocator.free(res_rep_p);
    const res_rf = try std.Io.Dir.openFileAbsolute(io, res_rep_p, .{});
    defer res_rf.close(io);
    const res_rlen = try res_rf.length(io);
    const res_rbytes = try allocator.alloc(u8, @intCast(res_rlen));
    defer allocator.free(res_rbytes);
    try std.testing.expectEqual(res_rbytes.len, try res_rf.readPositionalAll(io, res_rbytes, 0));
    const normalized_full_rbytes = try std.mem.replaceOwned(u8, allocator, full_rbytes, out_full, out_res);
    defer allocator.free(normalized_full_rbytes);
    try std.testing.expectEqualSlices(u8, normalized_full_rbytes, res_rbytes);

    // Also verify missing resume state rejects reusing an existing non-empty out_dir.
    try std.testing.expectError(
        error.MissingResumeState,
        runQadDsv41(allocator, io, .{
            .checkpoint_dir = ptq_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_full,
            .teacher_dir = teacher_dir,
            .scratch_dir = scratch_res,
            .seq_len = 8,
            .eval_seqs = 1,
            .steps = 4,
            .max_windows = 5,
            .max_layers = 5,
            .resume_run = true,
        }),
    );

    // P1/P2 resume safety checks:
    // (a) Uncommitted next-generation stores (`gen1`) written before `resume.bin`
    //     commits do not corrupt resuming from the committed generation (`gen0`).
    // (b) Changing teacher or student weight content (with identical `config.json`)
    //     fails fast with `error.ResumeConfigMismatch`.
    const out_gen = try std.fs.path.join(allocator, &.{ root, "out_gen" });
    defer allocator.free(out_gen);
    const scratch_gen = try std.fs.path.join(allocator, &.{ root, "scratch_gen" });
    defer allocator.free(scratch_gen);
    try std.testing.expectError(
        error.StoppedAtRequestedLayer,
        runQadDsv41(allocator, io, .{
            .checkpoint_dir = ptq_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_gen,
            .teacher_dir = teacher_dir,
            .scratch_dir = scratch_gen,
            .seq_len = 8,
            .eval_seqs = 1,
            .steps = 4,
            .max_windows = 5,
            .max_layers = 5,
            .resume_run = true,
            .stop_after_layer = 3,
        }),
    );
    // Write garbage into the inactive prefix generation (`gen0` when active is `gen1`,
    // or vice-versa) to simulate an interrupted prefix update prior to resume commit.
    for ([_][]const u8{ "qad-dsv41-res.gen0.calib", "qad-dsv41-res.gen1.calib", "qad-dsv41-pp.gen0.f32", "qad-dsv41-pp.gen1.f32" }) |cand_name| {
        const cp = try std.fs.path.join(allocator, &.{ scratch_gen, cand_name });
        defer allocator.free(cp);
        if (!fileExistsFlex(io, cp)) {
            const jf = try std.Io.Dir.createFileAbsolute(io, cp, .{ .read = true, .truncate = true });
            defer jf.close(io);
            try jf.writeStreamingAll(io, "UNCOMMITTED_NEXT_GEN");
        }
    }
    const tch_alt = try std.fs.path.join(allocator, &.{ root, "teacher_alt" });
    defer allocator.free(tch_alt);
    try ds_model.buildPartialSparseV41FixtureForTest(allocator, io, tch_alt, false, 0.09, null, 8);
    try std.testing.expectError(
        error.ResumeConfigMismatch,
        runQadDsv41(allocator, io, .{
            .checkpoint_dir = ptq_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_gen,
            .teacher_dir = tch_alt,
            .scratch_dir = scratch_gen,
            .seq_len = 8,
            .eval_seqs = 1,
            .steps = 4,
            .max_windows = 5,
            .max_layers = 5,
            .resume_run = true,
        }),
    );
    const ptq_alt = try std.fs.path.join(allocator, &.{ root, "ptq_alt" });
    defer allocator.free(ptq_alt);
    try ds_model.buildPartialSparseV41FixtureForTest(allocator, io, ptq_alt, true, 0.09, null, 8);
    const tok_alt = try std.fs.path.join(allocator, &.{ ptq_alt, "tokenizer.json" });
    defer allocator.free(tok_alt);
    try writeSyntheticByteTokenizer(allocator, io, tok_alt);
    try std.testing.expectError(
        error.ResumeConfigMismatch,
        runQadDsv41(allocator, io, .{
            .checkpoint_dir = ptq_alt,
            .calibration_corpus = corpus_path,
            .out_dir = out_gen,
            .teacher_dir = teacher_dir,
            .scratch_dir = scratch_gen,
            .seq_len = 8,
            .eval_seqs = 1,
            .steps = 4,
            .max_windows = 5,
            .max_layers = 5,
            .resume_run = true,
        }),
    );
    // Resuming with matching original checkpoints ignores uncommitted generation
    // garbage and still produces exact bit-identical output shard bytes.
    _ = try runQadDsv41(allocator, io, .{
        .checkpoint_dir = ptq_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_gen,
        .teacher_dir = teacher_dir,
        .scratch_dir = scratch_gen,
        .seq_len = 8,
        .eval_seqs = 1,
        .steps = 4,
        .max_windows = 5,
        .max_layers = 5,
        .resume_run = true,
    });
    const gen_shard_p = try std.fs.path.join(allocator, &.{ out_gen, "model.safetensors" });
    defer allocator.free(gen_shard_p);
    const gen_f = try std.Io.Dir.openFileAbsolute(io, gen_shard_p, .{});
    defer gen_f.close(io);
    const gen_bytes = try allocator.alloc(u8, @intCast(try gen_f.length(io)));
    defer allocator.free(gen_bytes);
    try std.testing.expectEqual(gen_bytes.len, try gen_f.readPositionalAll(io, gen_bytes, 0));
    try std.testing.expectEqualSlices(u8, full_bytes, gen_bytes);

    // Full-corpus report records resolved optimizer steps (1 for 4 train windows @ batch=4),
    // distinct from requested `opts.steps`.
    const out_fc = try std.fs.path.join(allocator, &.{ root, "out_fc" });
    defer allocator.free(out_fc);
    const scratch_fc = try std.fs.path.join(allocator, &.{ root, "scratch_fc" });
    defer allocator.free(scratch_fc);
    _ = try runQadDsv41(allocator, io, .{
        .checkpoint_dir = ptq_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_fc,
        .teacher_dir = teacher_dir,
        .scratch_dir = scratch_fc,
        .seq_len = 8,
        .eval_seqs = 1,
        .full_corpus = true,
        .epochs = 1,
        .max_windows = 5,
        .max_layers = 1,
    });
    const fc_rep_p = try std.fs.path.join(allocator, &.{ out_fc, "qad.json" });
    defer allocator.free(fc_rep_p);
    const fc_rf = try std.Io.Dir.openFileAbsolute(io, fc_rep_p, .{});
    defer fc_rf.close(io);
    const fc_rbytes = try allocator.alloc(u8, @intCast(try fc_rf.length(io)));
    defer allocator.free(fc_rbytes);
    try std.testing.expectEqual(fc_rbytes.len, try fc_rf.readPositionalAll(io, fc_rbytes, 0));
    try std.testing.expect(std.mem.indexOf(u8, fc_rbytes, "\"steps\": 1,") != null);
    try std.testing.expect(std.mem.indexOf(u8, fc_rbytes, "\"requested_steps\": 200,") != null);
    try std.testing.expect(std.mem.indexOf(u8, fc_rbytes, "\"full_corpus\": true,") != null);
}
