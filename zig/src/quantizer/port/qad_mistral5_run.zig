// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Mistral-5-Nano (NemoChonk) layerwise QAD orchestration for `qad-mistral5`.
//!
//! Loads a HI2 v6.2 NemoChonk checkpoint and `<checkpoint>/tekken.json` (or
//! `tokenizer.json`), tokenizes the calibration corpus into `--seq-len` windows
//! with `--eval-seqs` held out, streams 3-stream wide residuals through
//! ping-pong bf16 disk stores (`O(L)` total layer loads, 1 layer resident at a
//! time), trains `u24_p3sum_k3p75` expert row scales and CB3 LUTs, patches
//! `out_dir` + sets `"qad": true`, and emits `qad.json` / `--report`.
//!
//! Module gate:
//!   zig test --dep hi2_v6 --dep kir_compute --dep safetensors_write --dep safetensors_shards --dep tokenizer \
//!     -Mroot=src/quantizer/port/qad_mistral5_run.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Msafetensors_write=src/loader/safetensors_write.zig \
//!     --dep safetensors_write -Msafetensors_shards=src/loader/safetensors_shards.zig \
//!     --dep util -Mtokenizer=src/loader/tokenizer.zig \
//!     -Mutil=src/util/util.zig

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const tokenizer = @import("tokenizer");
const qad = @import("qad_v6.zig");
const layerwise = @import("qad_layerwise.zig");
const m5_model = @import("qad_mistral5_model.zig");

pub const MIN_QAD_CALIB_TOKENS_MOE: usize = 524_288;

pub const usage =
    \\usage: hi2-zig qad-mistral5 <hi2v6_checkpoint_dir> <calibration_corpus> <out_dir> [options]
    \\  --steps N          layerwise QAD optimizer steps (default: 200)
    \\  --full-corpus      cover every training window for --epochs (overrides --steps)
    \\  --epochs N         full-corpus passes (default: 1)
    \\  --seq-len N        calibration window length (default: 1024)
    \\  --eval-seqs N      held-out eval windows (default: 8)
    \\  --target-bpw F     target bpw for LR selection (default: 3.90)
    \\  --max-tokens N     truncate tokenized corpus after N tokens (0 = all)
    \\  --seed N           deterministic seed offset (default: 0)
    \\  --lr-scale F       explicit row-scale LR override
    \\  --lr-cb F          LUT learning rate (default: 0.01)
    \\  --teacher DIR      unquantized source checkpoint for clean QAD targets
    \\  --scratch DIR      disk-backed bf16 calibration scratch directory
    \\  --resume           resume interrupted run from <out_dir>/qad_resume.json
    \\  --report PATH      optional JSON report path
    \\  --help             show this help
    \\
;

pub const Options = struct {
    checkpoint_dir: []const u8,
    calibration_corpus: []const u8,
    out_dir: []const u8,
    steps: usize = 200,
    full_corpus: bool = false,
    epochs: usize = 1,
    seq_len: usize = 1024,
    eval_seqs: usize = 8,
    target_bpw: f64 = 3.90,
    target_bpw_set: bool = false,
    max_tokens: usize = 0,
    seed: u64 = 0,
    lr_scale: ?f64 = null,
    lr_cb: f64 = 0.01,
    teacher_dir: ?[]const u8 = null,
    scratch_dir: ?[]const u8 = null,
    resume_run: bool = false,
    report_path: ?[]const u8 = null,
    enforce_min_tokens: bool = true,
};

pub const ParseResult = struct {
    help: bool = false,
    options: ?Options = null,
};

fn optionValue(raw_args: []const []const u8, index: *usize, inline_value: ?[]const u8) ![]const u8 {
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
        return error.InvalidQadMistral5Options;
    }
    if (opts.steps == 0) return error.InvalidQadSteps;
    if (opts.epochs == 0) return error.InvalidQadEpochs;
    if (opts.seq_len < 2) return error.InvalidQadSeqLen;
    if (opts.eval_seqs == 0) return error.InvalidQadEvalSeqs;
    if (!std.math.isFinite(opts.target_bpw) or opts.target_bpw <= 0.0) return error.InvalidTargetBpw;
    if (!std.math.isFinite(opts.lr_cb) or opts.lr_cb < 0.0) return error.InvalidLearningRate;
    if (opts.lr_scale) |lr| {
        if (!std.math.isFinite(lr) or lr < 0.0) return error.InvalidLearningRate;
    }
    if (opts.teacher_dir) |t| {
        if (t.len == 0) return error.InvalidTeacherDirectory;
    }
    if (opts.scratch_dir) |s| {
        if (s.len == 0) return error.InvalidScratchPath;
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
            if (positional_count >= positionals.len) return error.TooManyArgumentsForQadMistral5;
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
            opts.target_bpw_set = true;
        } else if (std.mem.eql(u8, name, "max-tokens") or std.mem.eql(u8, name, "max_tokens")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.max_tokens = std.fmt.parseInt(usize, v, 10) catch return error.InvalidMaxTokens;
        } else if (std.mem.eql(u8, name, "seed")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.seed = std.fmt.parseInt(u64, v, 10) catch return error.InvalidSeed;
        } else if (std.mem.eql(u8, name, "lr-scale") or std.mem.eql(u8, name, "lr_scale")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.lr_scale = std.fmt.parseFloat(f64, v) catch return error.InvalidLearningRate;
        } else if (std.mem.eql(u8, name, "lr-cb") or std.mem.eql(u8, name, "lr_cb")) {
            const v = try optionValue(raw_args, &i, inline_value);
            opts.lr_cb = std.fmt.parseFloat(f64, v) catch return error.InvalidLearningRate;
        } else if (std.mem.eql(u8, name, "report")) {
            opts.report_path = try optionValue(raw_args, &i, inline_value);
        } else if (std.mem.eql(u8, name, "teacher") or
            std.mem.eql(u8, name, "teacher-dir") or
            std.mem.eql(u8, name, "teacher_dir"))
        {
            opts.teacher_dir = try optionValue(raw_args, &i, inline_value);
        } else if (std.mem.eql(u8, name, "scratch") or
            std.mem.eql(u8, name, "scratch-dir") or
            std.mem.eql(u8, name, "scratch_dir"))
        {
            opts.scratch_dir = try optionValue(raw_args, &i, inline_value);
        } else if (std.mem.eql(u8, name, "resume")) {
            opts.resume_run = true;
        } else {
            return error.UnknownQadMistral5Option;
        }
    }

    if (positional_count < 3) return error.MissingQadMistral5Arguments;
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

fn readFileLimited(io: std.Io, allocator: Allocator, path: []const u8, max_bytes: usize) ![]u8 {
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

fn writeBytesFileAtomic(allocator: Allocator, io: std.Io, path: []const u8, bytes: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{path});
    defer allocator.free(tmp_path);
    const file = if (std.fs.path.isAbsolute(tmp_path))
        try std.Io.Dir.createFileAbsolute(io, tmp_path, .{ .truncate = true })
    else
        try std.Io.Dir.cwd().createFile(io, tmp_path, .{ .truncate = true });
    var closed = false;
    errdefer {
        if (!closed) file.close(io);
        deleteFileFlex(io, tmp_path);
    }
    try file.writeStreamingAll(io, bytes);
    try file.sync(io);
    file.close(io);
    closed = true;
    try renameFileFlex(io, tmp_path, path);
}

pub fn tokenizeCorpusWindows(
    allocator: Allocator,
    io: std.Io,
    checkpoint_dir: []const u8,
    corpus_path: []const u8,
    seq_len: usize,
    eval_seqs: usize,
    min_tokens: usize,
    max_tokens: usize,
) !WindowedCorpus {
    var tok = tokenizer.BpeTokenizer.loadAutoFromDirIo(allocator, io, checkpoint_dir) catch |err| switch (err) {
        error.FileNotFound => return error.MissingTokenizer,
        else => return err,
    };
    defer tok.deinit();

    const corpus_bytes = readFileLimited(io, allocator, corpus_path, 1 << 31) catch |err| switch (err) {
        error.FileNotFound => return error.MissingCalibrationCorpus,
        else => return err,
    };
    defer allocator.free(corpus_bytes);
    if (corpus_bytes.len == 0) return error.EmptyCalibrationCorpus;

    const all_tokens = try tok.encode(allocator, corpus_bytes, true);
    defer allocator.free(all_tokens);
    const effective_len = if (max_tokens > 0) @min(all_tokens.len, max_tokens) else all_tokens.len;
    if (effective_len < min_tokens) return error.InsufficientCalibrationTokens;

    const split = try partitionWindows(effective_len, seq_len, eval_seqs);
    const used = try std.math.mul(usize, split.window_count, seq_len);
    const tokens = try allocator.dupe(u32, all_tokens[0..used]);
    return .{
        .allocator = allocator,
        .tokens = tokens,
        .split = split,
    };
}

pub fn fullCorpusOptimizerSteps(train_windows: usize, epochs: usize) !usize {
    if (epochs == 0) return error.InvalidQadSteps;
    const full_batch: usize = (layerwise.Config{}).batch;
    if (full_batch == 0) return error.InvalidQadSteps;
    const steps_per_epoch = (train_windows + full_batch - 1) / full_batch;
    return std.math.mul(usize, steps_per_epoch, epochs) catch error.InvalidQadSteps;
}

pub const RunSummary = struct {
    block_count: usize,
    token_count: usize,
    window_count: usize,
    train_windows: usize,
    eval_windows: usize,
    export_result: m5_model.ExportResult,
    lr_scale: f32,
    effective_target_bpw: f64,
    resumed_from_block: usize = 0,
};

const ResumeState = struct {
    completed_blocks: usize = 0,
    expected_exports: usize = 0,
    updated_row_scales: usize = 0,
    updated_cb3_fields: usize = 0,
    curr_is_b: bool = false,
    curr_t_is_b: bool = false,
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

fn hashCorpusTokens(tokens: []const u32) u64 {
    return std.hash.Wyhash.hash(0xC04905, std.mem.sliceAsBytes(tokens));
}

fn writeResumeJson(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    opts: Options,
    scratch_dir: []const u8,
    checkpoint_fingerprint: u64,
    teacher_fingerprint: u64,
    corpus_hash: u64,
    resolved_steps: usize,
    effective_target_bpw: f64,
    window_count: usize,
    state: ResumeState,
    reports: []const layerwise.LayerReport,
    layer_bpws: []const f64,
) !void {
    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\n");
    try w.writeAll("  \"schema\": \"qad_mistral5_resume_v1\",\n");
    try w.writeAll("  \"checkpoint\": ");
    try writeJsonString(w, opts.checkpoint_dir);
    try w.print(",\n  \"checkpoint_fingerprint\": {d},\n", .{checkpoint_fingerprint});
    try w.writeAll("  \"scratch_dir\": ");
    try writeJsonString(w, scratch_dir);
    try w.writeAll(",\n  \"calibration_corpus\": ");
    try writeJsonString(w, opts.calibration_corpus);
    try w.print(",\n  \"corpus_hash\": {d},\n", .{corpus_hash});
    try w.writeAll("  \"teacher_dir\": ");
    try writeJsonString(w, opts.teacher_dir orelse "");
    try w.print(",\n  \"teacher_fingerprint\": {d},\n", .{teacher_fingerprint});
    try w.print("  \"seq_len\": {d},\n", .{opts.seq_len});
    try w.print("  \"window_count\": {d},\n", .{window_count});
    try w.print("  \"eval_seqs\": {d},\n", .{opts.eval_seqs});
    try w.print("  \"seed\": {d},\n", .{opts.seed});
    try w.print("  \"steps\": {d},\n", .{resolved_steps});
    if (opts.lr_scale) |lr| {
        try w.print("  \"lr_scale\": {d},\n", .{lr});
    } else {
        try w.writeAll("  \"lr_scale\": null,\n");
    }
    try w.print("  \"lr_cb\": {d},\n", .{opts.lr_cb});
    try w.print("  \"target_bpw\": {d},\n", .{effective_target_bpw});
    try w.print("  \"completed_blocks\": {d},\n", .{state.completed_blocks});
    try w.print("  \"expected_exports\": {d},\n", .{state.expected_exports});
    try w.print("  \"updated_row_scales\": {d},\n", .{state.updated_row_scales});
    try w.print("  \"updated_cb3_fields\": {d},\n", .{state.updated_cb3_fields});
    try w.print("  \"curr_is_b\": {},\n", .{state.curr_is_b});
    try w.print("  \"curr_t_is_b\": {},\n", .{state.curr_t_is_b});
    try w.writeAll("  \"layers\": [\n");
    for (0..state.completed_blocks) |idx| {
        const r = reports[idx];
        try w.print(
            "    {{\"block_index\": {d}, \"base_val_mse\": {d}, \"post_val_mse\": {d}, " ++
                "\"accepted\": {}, \"skipped_steps\": {d}, \"skipped_loss_steps\": {d}, " ++
                "\"skipped_grad_steps\": {d}, \"rolled_back_steps\": {d}, \"steps\": {d}, " ++
                "\"optimizer_steps\": {d}, \"has_val\": {}, \"num_sequences\": {d}, " ++
                "\"train_sequences\": {d}, \"val_sequences\": {d}, \"checksum\": {d}, " ++
                "\"initial_checksum\": {d}, \"param_checksum\": {d}, \"exported\": {}, " ++
                "\"propagated\": {}, \"effective_bpw\": {d}, \"lr_scale\": {d}, " ++
                "\"lr_lut\": {d}, \"lr_norm\": {d}, \"eta_min\": {d}}}",
            .{
                r.layer_index,
                r.base_val_mse,
                r.post_val_mse,
                r.accepted,
                r.skipped_steps,
                r.skipped_loss_steps,
                r.skipped_grad_steps,
                r.rolled_back_steps,
                r.steps,
                r.optimizer_steps,
                r.has_val,
                r.num_sequences,
                r.train_sequences,
                r.val_sequences,
                r.checksum,
                r.initial_checksum,
                r.param_checksum,
                r.exported,
                r.propagated,
                layer_bpws[idx],
                r.lr_scale,
                r.lr_lut,
                r.lr_norm,
                r.eta_min,
            },
        );
        if (idx + 1 < state.completed_blocks) try w.writeByte(',');
        try w.writeByte('\n');
    }
    try w.writeAll("  ]\n}\n");
    try writeBytesFileAtomic(allocator, io, path, out.written());
}

fn jsonNumberMatches(v: std.json.Value, expected: f64) !bool {
    const got: f64 = switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => return error.CorruptResumeState,
    };
    if (!std.math.isFinite(got) or !std.math.isFinite(expected)) return error.CorruptResumeState;
    const scale = @max(@as(f64, 1e-12), @max(@abs(got), @abs(expected)));
    return @abs(got - expected) <= 1e-9 * scale;
}

fn parseJsonU64(v: std.json.Value) !u64 {
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else error.CorruptResumeState,
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch error.CorruptResumeState,
        else => error.CorruptResumeState,
    };
}

fn loadResumeJson(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    opts: Options,
    scratch_dir: []const u8,
    checkpoint_fingerprint: u64,
    teacher_fingerprint: u64,
    corpus_hash: u64,
    resolved_steps: usize,
    effective_target_bpw: f64,
    window_count: usize,
    reports_out: []layerwise.LayerReport,
    layer_bpws_out: []f64,
) !?ResumeState {
    const file = (if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        std.Io.Dir.cwd().openFile(io, path, .{})) catch |err| switch (err) {
        error.FileNotFound => return null,
        else => return err,
    };
    defer file.close(io);

    var fr = file.reader(io, &.{});
    const bytes = fr.interface.allocRemaining(allocator, .limited(8 << 20)) catch |err| switch (err) {
        error.ReadFailed => return fr.err.?,
        else => return err,
    };
    defer allocator.free(bytes);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const parsed = try std.json.parseFromSlice(std.json.Value, arena_state.allocator(), bytes, .{});
    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.CorruptResumeState,
    };

    const ckpt_v = obj.get("checkpoint") orelse return error.CorruptResumeState;
    if (ckpt_v != .string or !std.mem.eql(u8, ckpt_v.string, opts.checkpoint_dir)) return error.ResumeConfigMismatch;
    const ckpt_fp_v = obj.get("checkpoint_fingerprint") orelse return error.ResumeConfigMismatch;
    if ((try parseJsonU64(ckpt_fp_v)) != checkpoint_fingerprint) return error.ResumeConfigMismatch;
    const sdir_v = obj.get("scratch_dir") orelse return error.ResumeConfigMismatch;
    if (sdir_v != .string) return error.CorruptResumeState;
    if (!std.mem.eql(u8, sdir_v.string, scratch_dir)) return error.ResumeConfigMismatch;
    const corp_v = obj.get("calibration_corpus") orelse return error.ResumeConfigMismatch;
    if (corp_v != .string) return error.CorruptResumeState;
    if (!std.mem.eql(u8, corp_v.string, opts.calibration_corpus)) return error.ResumeConfigMismatch;
    const corp_hash_v = obj.get("corpus_hash") orelse return error.ResumeConfigMismatch;
    if ((try parseJsonU64(corp_hash_v)) != corpus_hash) return error.ResumeConfigMismatch;
    const tchr_v = obj.get("teacher_dir") orelse return error.CorruptResumeState;
    if (tchr_v != .string or !std.mem.eql(u8, tchr_v.string, opts.teacher_dir orelse "")) return error.ResumeConfigMismatch;
    const tchr_fp_v = obj.get("teacher_fingerprint") orelse return error.ResumeConfigMismatch;
    if ((try parseJsonU64(tchr_fp_v)) != teacher_fingerprint) return error.ResumeConfigMismatch;
    const seq_v = obj.get("seq_len") orelse return error.CorruptResumeState;
    const win_v = obj.get("window_count") orelse return error.CorruptResumeState;
    const seed_v = obj.get("seed") orelse return error.CorruptResumeState;
    if (seq_v != .integer or win_v != .integer) return error.CorruptResumeState;
    const seed_val = try parseJsonU64(seed_v);
    if (seq_v.integer != @as(i64, @intCast(opts.seq_len)) or
        win_v.integer != @as(i64, @intCast(window_count)) or
        seed_val != opts.seed)
    {
        return error.ResumeConfigMismatch;
    }

    const eval_v = obj.get("eval_seqs") orelse return error.ResumeConfigMismatch;
    if (eval_v != .integer or eval_v.integer < 0) return error.CorruptResumeState;
    if (eval_v.integer != @as(i64, @intCast(opts.eval_seqs))) return error.ResumeConfigMismatch;

    const steps_v = obj.get("steps") orelse return error.ResumeConfigMismatch;
    if (steps_v != .integer or steps_v.integer <= 0) return error.CorruptResumeState;
    if (steps_v.integer != @as(i64, @intCast(resolved_steps))) return error.ResumeConfigMismatch;

    const lr_scale_v = obj.get("lr_scale") orelse return error.ResumeConfigMismatch;
    if (opts.lr_scale) |expected_lr| {
        if (lr_scale_v == .null) return error.ResumeConfigMismatch;
        if (!(try jsonNumberMatches(lr_scale_v, expected_lr))) return error.ResumeConfigMismatch;
    } else {
        if (lr_scale_v != .null) return error.ResumeConfigMismatch;
    }

    const lr_cb_v = obj.get("lr_cb") orelse return error.ResumeConfigMismatch;
    if (!(try jsonNumberMatches(lr_cb_v, opts.lr_cb))) return error.ResumeConfigMismatch;

    const bpw_v = obj.get("target_bpw") orelse return error.ResumeConfigMismatch;
    if (!(try jsonNumberMatches(bpw_v, effective_target_bpw))) return error.ResumeConfigMismatch;

    const cb_v = obj.get("completed_blocks") orelse return error.CorruptResumeState;
    const exp_ex_v = obj.get("expected_exports") orelse return error.CorruptResumeState;
    const upd_rs_v = obj.get("updated_row_scales") orelse return error.CorruptResumeState;
    const upd_cb3_v = obj.get("updated_cb3_fields") orelse return error.CorruptResumeState;
    const curr_b_v = obj.get("curr_is_b") orelse return error.CorruptResumeState;
    const curr_tb_v = obj.get("curr_t_is_b") orelse return error.CorruptResumeState;
    const layers_v = obj.get("layers") orelse return error.CorruptResumeState;
    if (cb_v != .integer or exp_ex_v != .integer or upd_rs_v != .integer or
        upd_cb3_v != .integer or curr_b_v != .bool or curr_tb_v != .bool or layers_v != .array)
    {
        return error.CorruptResumeState;
    }
    if (cb_v.integer < 0 or @as(usize, @intCast(cb_v.integer)) > reports_out.len) return error.CorruptResumeState;
    const completed_blocks: usize = @intCast(cb_v.integer);
    if (layers_v.array.items.len != completed_blocks) return error.CorruptResumeState;

    const getF = struct {
        fn val(o: std.json.ObjectMap, k: []const u8) !f64 {
            const v = o.get(k) orelse return error.CorruptResumeState;
            return switch (v) {
                .float => |f| f,
                .integer => |i| @floatFromInt(i),
                else => error.CorruptResumeState,
            };
        }
    }.val;
    const getU = struct {
        fn val(o: std.json.ObjectMap, k: []const u8) !u64 {
            const v = o.get(k) orelse return error.CorruptResumeState;
            return switch (v) {
                .integer => |i| if (i >= 0) @intCast(i) else error.CorruptResumeState,
                .number_string => |s| std.fmt.parseInt(u64, s, 10) catch error.CorruptResumeState,
                else => error.CorruptResumeState,
            };
        }
    }.val;
    const getB = struct {
        fn val(o: std.json.ObjectMap, k: []const u8) !bool {
            const v = o.get(k) orelse return error.CorruptResumeState;
            return switch (v) {
                .bool => |b| b,
                else => error.CorruptResumeState,
            };
        }
    }.val;

    for (layers_v.array.items, 0..) |item, idx| {
        if (item != .object) return error.CorruptResumeState;
        const lo = item.object;
        reports_out[idx] = .{
            .layer_index = @intCast(try getU(lo, "block_index")),
            .base_val_mse = @floatCast(try getF(lo, "base_val_mse")),
            .post_val_mse = @floatCast(try getF(lo, "post_val_mse")),
            .accepted = try getB(lo, "accepted"),
            .skipped_steps = @intCast(try getU(lo, "skipped_steps")),
            .skipped_loss_steps = @intCast(getU(lo, "skipped_loss_steps") catch 0),
            .skipped_grad_steps = @intCast(getU(lo, "skipped_grad_steps") catch 0),
            .rolled_back_steps = @intCast(getU(lo, "rolled_back_steps") catch 0),
            .steps = @intCast(try getU(lo, "steps")),
            .optimizer_steps = @intCast(try getU(lo, "optimizer_steps")),
            .has_val = try getB(lo, "has_val"),
            .num_sequences = @intCast(try getU(lo, "num_sequences")),
            .train_sequences = @intCast(try getU(lo, "train_sequences")),
            .val_sequences = @intCast(try getU(lo, "val_sequences")),
            .checksum = try getU(lo, "checksum"),
            .initial_checksum = try getU(lo, "initial_checksum"),
            .param_checksum = try getU(lo, "param_checksum"),
            .lr_scale = @floatCast(try getF(lo, "lr_scale")),
            .lr_lut = @floatCast(getF(lo, "lr_lut") catch opts.lr_cb),
            .lr_norm = @floatCast(getF(lo, "lr_norm") catch 0.0),
            .eta_min = @floatCast(getF(lo, "eta_min") catch 0.0),
            .exported = try getB(lo, "exported"),
            .propagated = try getB(lo, "propagated"),
        };
        layer_bpws_out[idx] = try getF(lo, "effective_bpw");
    }

    return .{
        .completed_blocks = completed_blocks,
        .expected_exports = @intCast(exp_ex_v.integer),
        .updated_row_scales = @intCast(upd_rs_v.integer),
        .updated_cb3_fields = @intCast(upd_cb3_v.integer),
        .curr_is_b = curr_b_v.bool,
        .curr_t_is_b = curr_tb_v.bool,
    };
}

fn writeReportJson(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    opts: Options,
    effective_target_bpw: f64,
    lr_scale: f32,
    split: WindowSplit,
    token_count: usize,
    reports: []const layerwise.LayerReport,
    layer_bpws: []const f64,
    exp: m5_model.ExportResult,
) !void {
    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\n");
    try w.writeAll("  \"schema\": \"qad_mistral5_run_v1\",\n");
    try w.writeAll("  \"qad\": true,\n");
    try w.writeAll("  \"checkpoint\": ");
    try writeJsonString(w, opts.checkpoint_dir);
    try w.writeAll(",\n  \"calibration_corpus\": ");
    try writeJsonString(w, opts.calibration_corpus);
    try w.writeAll(",\n  \"out_dir\": ");
    try writeJsonString(w, opts.out_dir);
    if (opts.teacher_dir) |tdir| {
        try w.writeAll(",\n  \"teacher_dir\": ");
        try writeJsonString(w, tdir);
    }
    try w.print(",\n  \"steps\": {d},\n", .{opts.steps});
    try w.print("  \"seq_len\": {d},\n", .{opts.seq_len});
    try w.print("  \"eval_seqs\": {d},\n", .{opts.eval_seqs});
    try w.print("  \"seed\": {d},\n", .{opts.seed});
    try w.print("  \"resume\": {},\n", .{opts.resume_run});
    try w.print("  \"target_bpw\": {d},\n", .{effective_target_bpw});
    try w.print("  \"lr_scale\": {d},\n", .{lr_scale});
    try w.print("  \"lr_cb\": {d},\n", .{opts.lr_cb});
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
            "    {{\"block_index\": {d}, \"base_val_mse\": {d}, \"post_val_mse\": {d}, " ++
                "\"accepted\": {}, \"skipped_steps\": {d}, \"skipped_loss_steps\": {d}, " ++
                "\"skipped_grad_steps\": {d}, \"rolled_back_steps\": {d}, \"steps\": {d}, " ++
                "\"optimizer_steps\": {d}, \"has_val\": {}, \"num_sequences\": {d}, " ++
                "\"train_sequences\": {d}, \"val_sequences\": {d}, \"checksum\": {d}, " ++
                "\"initial_checksum\": {d}, \"param_checksum\": {d}, \"exported\": {}, " ++
                "\"propagated\": {}, \"effective_bpw\": {d}, \"lr_scale\": {d}, " ++
                "\"lr_lut\": {d}, \"lr_norm\": {d}, \"eta_min\": {d}}}",
            .{
                r.layer_index,
                r.base_val_mse,
                r.post_val_mse,
                r.accepted,
                r.skipped_steps,
                r.skipped_loss_steps,
                r.skipped_grad_steps,
                r.rolled_back_steps,
                r.steps,
                r.optimizer_steps,
                r.has_val,
                r.num_sequences,
                r.train_sequences,
                r.val_sequences,
                r.checksum,
                r.initial_checksum,
                r.param_checksum,
                r.exported,
                r.propagated,
                layer_bpws[idx],
                r.lr_scale,
                r.lr_lut,
                r.lr_norm,
                r.eta_min,
            },
        );
        if (idx + 1 < reports.len) try w.writeByte(',');
        try w.writeByte('\n');
    }
    try w.writeAll("  ]\n}\n");
    try writeBytesFileAtomic(allocator, io, path, out.written());
}

fn tuneLinuxAllocator() void {
    if (comptime builtin.os.tag == .linux and builtin.abi.isGnu()) {
        const c_malloc = struct {
            extern "c" fn mallopt(param: c_int, value: c_int) c_int;
        };
        const M_TRIM_THRESHOLD: c_int = -1;
        const M_MMAP_THRESHOLD: c_int = -3;
        _ = c_malloc.mallopt(M_MMAP_THRESHOLD, 256 * 1024 * 1024);
        _ = c_malloc.mallopt(M_TRIM_THRESHOLD, -1);
    }
}

pub fn runQadMistral5(allocator: Allocator, io: std.Io, opts: Options) !RunSummary {
    tuneLinuxAllocator();
    try validateOptions(opts);

    const min_tokens: usize = if (opts.enforce_min_tokens) MIN_QAD_CALIB_TOKENS_MOE else 0;
    var corpus = try tokenizeCorpusWindows(
        allocator,
        io,
        opts.checkpoint_dir,
        opts.calibration_corpus,
        opts.seq_len,
        opts.eval_seqs,
        min_tokens,
        opts.max_tokens,
    );
    defer corpus.deinit();
    const token_count = corpus.split.window_count * opts.seq_len;
    const corpus_hash = hashCorpusTokens(corpus.tokens);

    var shell = try m5_model.ModelShell.init(allocator, io, opts.checkpoint_dir, .{});
    defer shell.deinit();
    const block_count = shell.blockCount();
    if (block_count == 0) return error.NoDecoderLayers;
    const checkpoint_fingerprint = try shell.contentFingerprint();

    var teacher_src_opt: ?m5_model.TeacherSource = if (opts.teacher_dir) |tdir|
        try m5_model.TeacherSource.init(allocator, io, tdir, &shell.cfg, shell.quant)
    else
        null;
    defer if (teacher_src_opt) |*ts| ts.deinit();
    const teacher_fingerprint: u64 = if (teacher_src_opt) |*ts| try ts.contentFingerprint() else 0;

    const effective_target_bpw: f64 = if (opts.target_bpw_set)
        opts.target_bpw
    else
        shell.quant.target_bpw orelse opts.target_bpw;
    const global_lr_override: ?f32 = if (opts.lr_scale) |lr| @floatCast(lr) else null;
    const report_lr_scale: f32 = global_lr_override orelse @floatCast(qad.defaultQadLrV6(effective_target_bpw));
    const resolved_steps = if (opts.full_corpus)
        try fullCorpusOptimizerSteps(corpus.split.train_windows, opts.epochs)
    else
        opts.steps;

    const out_base = std.mem.trimEnd(u8, opts.out_dir, "/");
    const default_scratch = if (opts.scratch_dir == null)
        try std.fmt.allocPrint(allocator, "{s}.scratch", .{if (out_base.len == 0) "qad_m5_out" else out_base})
    else
        null;
    defer if (default_scratch) |p| allocator.free(p);
    const scratch_dir = opts.scratch_dir orelse default_scratch.?;
    const scratch_a = try std.fs.path.join(allocator, &.{ scratch_dir, "qad-mistral5-calib-a.bf16" });
    defer allocator.free(scratch_a);
    const scratch_b = try std.fs.path.join(allocator, &.{ scratch_dir, "qad-mistral5-calib-b.bf16" });
    defer allocator.free(scratch_b);

    const scratch_ta: ?[]u8 = if (opts.teacher_dir != null)
        try std.fs.path.join(allocator, &.{ scratch_dir, "qad-mistral5-teacher-a.bf16" })
    else
        null;
    defer if (scratch_ta) |p| allocator.free(p);
    const scratch_tb: ?[]u8 = if (opts.teacher_dir != null)
        try std.fs.path.join(allocator, &.{ scratch_dir, "qad-mistral5-teacher-b.bf16" })
    else
        null;
    defer if (scratch_tb) |p| allocator.free(p);

    const resume_path = try std.fs.path.join(allocator, &.{ opts.out_dir, "qad_resume.json" });
    defer allocator.free(resume_path);
    const reports = try allocator.alloc(layerwise.LayerReport, block_count);
    defer allocator.free(reports);
    const layer_bpws = try allocator.alloc(f64, block_count);
    defer allocator.free(layer_bpws);

    const resumed_state: ?ResumeState = if (opts.resume_run)
        try loadResumeJson(allocator, io, resume_path, opts, scratch_dir, checkpoint_fingerprint, teacher_fingerprint, corpus_hash, resolved_steps, effective_target_bpw, corpus.split.window_count, reports, layer_bpws)
    else
        null;

    const store_bytes = try m5_model.CalibStore.totalBytesFor(
        corpus.split.window_count,
        opts.seq_len,
        shell.wideDim(),
        .bf16,
    );
    const patch_est = shell.estimateOutputPatchBytes();
    const out_probe = if (std.fs.path.dirname(opts.out_dir)) |p| p else ".";
    if (resumed_state == null) {
        const out_free = try m5_model.freeSpaceAtNearestExisting(allocator, out_probe);
        const out_need = std.math.add(u64, patch_est, m5_model.MIN_DISK_SAFETY_BYTES) catch
            return error.DiskSpaceOverflow;
        if (out_free < out_need) return error.InsufficientOutputSpace;
    }

    const n_stores: u64 = if (opts.teacher_dir != null) 4 else 2;
    if (resumed_state == null) {
        const scratch_free = try m5_model.freeSpaceAtNearestExisting(allocator, scratch_a);
        const scratch_need = std.math.add(u64, store_bytes * n_stores + patch_est, m5_model.MIN_DISK_SAFETY_BYTES) catch
            return error.DiskSpaceOverflow;
        if (scratch_free < scratch_need) return error.InsufficientScratchSpace;
    }

    const scratch_owned = opts.scratch_dir == null;
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);
    var keep_scratch_on_exit: bool = (resumed_state != null);
    defer if (scratch_owned and !keep_scratch_on_exit) {
        std.Io.Dir.cwd().deleteDir(io, scratch_dir) catch {};
    };
    defer if (scratch_owned and !keep_scratch_on_exit) {
        std.Io.Dir.cwd().deleteFile(io, scratch_a) catch {};
        std.Io.Dir.cwd().deleteFile(io, scratch_b) catch {};
        if (scratch_ta) |p| std.Io.Dir.cwd().deleteFile(io, p) catch {};
        if (scratch_tb) |p| std.Io.Dir.cwd().deleteFile(io, p) catch {};
    };

    var store_a = if (resumed_state != null)
        try m5_model.CalibStore.openFileExisting(allocator, io, scratch_a, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16)
    else
        try m5_model.CalibStore.initFile(allocator, io, scratch_a, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16);
    defer store_a.deinit();
    var store_b = if (resumed_state != null)
        try m5_model.CalibStore.openFileExisting(allocator, io, scratch_b, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16)
    else
        try m5_model.CalibStore.initFile(allocator, io, scratch_b, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16);
    defer store_b.deinit();
    if (resumed_state == null) {
        try shell.populateInitialStreams(allocator, corpus.tokens, opts.seq_len, &store_a);
    }

    var store_ta_opt: ?m5_model.CalibStore = if (scratch_ta) |p|
        (if (resumed_state != null)
            try m5_model.CalibStore.openFileExisting(allocator, io, p, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16)
        else
            try m5_model.CalibStore.initFile(allocator, io, p, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16))
    else
        null;
    defer if (store_ta_opt) |*s| s.deinit();

    var store_tb_opt: ?m5_model.CalibStore = if (scratch_tb) |p|
        (if (resumed_state != null)
            try m5_model.CalibStore.openFileExisting(allocator, io, p, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16)
        else
            try m5_model.CalibStore.initFile(allocator, io, p, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16))
    else
        null;
    defer if (store_tb_opt) |*s| s.deinit();

    if (resumed_state == null) {
        if (teacher_src_opt) |*ts| {
            try ts.populateInitialStreams(allocator, corpus.tokens, opts.seq_len, &store_ta_opt.?);
        }
    }

    var overlay = m5_model.QadOverlay.init(allocator);
    defer overlay.deinit();
    var exporter = if (resumed_state) |rs| blk: {
        var ex = try m5_model.CheckpointExporter.beginExisting(allocator, io, &shell, opts.out_dir);
        ex.updated_row_scales = rs.updated_row_scales;
        ex.updated_cb3_fields = rs.updated_cb3_fields;
        break :blk ex;
    } else try m5_model.CheckpointExporter.begin(allocator, io, &shell, opts.out_dir);
    defer exporter.deinit();

    const lw_cfg = layerwise.Config{
        .steps = resolved_steps,
        .val = opts.eval_seqs,
        .target_bpw = effective_target_bpw,
        .lr_scale = global_lr_override,
        .lr_lut = @floatCast(opts.lr_cb),
        .seed = layerwise.RNG_SEED_BASE +% opts.seed,
    };
    try lw_cfg.validate();

    const start_block: usize = if (resumed_state) |rs| rs.completed_blocks else 0;
    var curr_ptr: *m5_model.CalibStore = if (resumed_state != null and resumed_state.?.curr_is_b) &store_b else &store_a;
    var next_ptr: *m5_model.CalibStore = if (curr_ptr == &store_a) &store_b else &store_a;
    var curr_t_ptr: ?*m5_model.CalibStore = if (store_ta_opt) |*sa|
        (if (resumed_state != null and resumed_state.?.curr_t_is_b) &store_tb_opt.? else sa)
    else
        null;
    var next_t_ptr: ?*m5_model.CalibStore = if (curr_t_ptr) |ct|
        (if (ct == &store_ta_opt.?) &store_tb_opt.? else &store_ta_opt.?)
    else
        null;
    var expected_exports: usize = if (resumed_state) |rs| rs.expected_exports else 0;

    for (start_block..block_count) |bi| {
        const block_t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;
        var teacher_ns: i128 = 0;
        var target_store: ?*m5_model.CalibStore = null;
        if (teacher_src_opt) |*ts| {
            const t_t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;
            var teacher = try ts.loadTeacherLayer(std.heap.page_allocator, bi);
            defer teacher.deinit();
            try m5_model.TeacherSource.propagateTeacherBlock(allocator, &teacher, curr_t_ptr.?, next_t_ptr.?);
            teacher_ns = std.Io.Timestamp.now(io, .awake).nanoseconds - t_t0;
            target_store = next_t_ptr.?;
        }

        var loader = try m5_model.LayerLoader.load(&shell, bi, &overlay);
        defer loader.deinit();
        expected_exports += loader.exportEntryCount();

        var layer_lw_cfg = lw_cfg;
        layer_lw_cfg.target_bpw = loader.effectiveCodeBpw() catch effective_target_bpw;
        layer_bpws[bi] = layer_lw_cfg.target_bpw;
        const block_lr = layer_lw_cfg.resolvedLrs().scale;
        const next_opt: ?*m5_model.CalibStore = if (bi + 1 < block_count) next_ptr else null;

        var ql = try shell.qadLayerStreaming(allocator, &loader, curr_ptr, next_opt, .{
            .layerwise = layer_lw_cfg,
            .overlay = &overlay,
            .exporter = &exporter,
            .target_store = target_store,
        });
        defer ql.deinit();

        reports[bi] = try ql.run();
        if (!ql.exported) {
            try loader.commitPatch(&shell, &overlay, &exporter);
        }

        const block_elapsed_s = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).nanoseconds - block_t0)) / 1_000_000_000.0;
        const teacher_s = @as(f64, @floatFromInt(teacher_ns)) / 1_000_000_000.0;
        const eval_s = @as(f64, @floatFromInt(ql.eval_ns)) / 1_000_000_000.0;
        const train_s = @as(f64, @floatFromInt(ql.train_ns)) / 1_000_000_000.0;
        const prop_s = @as(f64, @floatFromInt(ql.prop_ns)) / 1_000_000_000.0;
        if (opts.teacher_dir != null) {
            std.debug.print(
                "qad-mistral5: block {d}/{d} base_mse={e:.4} post_mse={e:.4} accepted={} skipped={d} lr={e:.1} teacher={d:.1}s eval={d:.1}s train={d:.1}s prop={d:.1}s total={d:.1}s\n",
                .{ bi + 1, block_count, reports[bi].base_val_mse, reports[bi].post_val_mse, reports[bi].accepted, reports[bi].skipped_steps, block_lr, teacher_s, eval_s, train_s, prop_s, block_elapsed_s },
            );
        } else {
            std.debug.print(
                "qad-mistral5: block {d}/{d} base_mse={e:.4} post_mse={e:.4} accepted={} skipped={d} lr={e:.1} eval={d:.1}s train={d:.1}s prop={d:.1}s total={d:.1}s\n",
                .{ bi + 1, block_count, reports[bi].base_val_mse, reports[bi].post_val_mse, reports[bi].accepted, reports[bi].skipped_steps, block_lr, eval_s, train_s, prop_s, block_elapsed_s },
            );
        }

        const tmp_s = curr_ptr;
        curr_ptr = next_ptr;
        next_ptr = tmp_s;
        if (curr_t_ptr != null) {
            const tmp_t = curr_t_ptr;
            curr_t_ptr = next_t_ptr;
            next_t_ptr = tmp_t;
        }

        if (bi + 1 < block_count) {
            try writeResumeJson(allocator, io, resume_path, opts, scratch_dir, checkpoint_fingerprint, teacher_fingerprint, corpus_hash, resolved_steps, effective_target_bpw, corpus.split.window_count, .{
                .completed_blocks = bi + 1,
                .expected_exports = expected_exports,
                .updated_row_scales = exporter.updated_row_scales,
                .updated_cb3_fields = exporter.updated_cb3_fields,
                .curr_is_b = (curr_ptr == &store_b),
                .curr_t_is_b = if (curr_t_ptr) |ct| (ct == &store_tb_opt.?) else false,
            }, reports, layer_bpws);
            keep_scratch_on_exit = true;
            exporter.resumed = true;
        }
    }

    try exporter.verifyRowScaleCount(expected_exports);
    const exp = try exporter.finish();
    keep_scratch_on_exit = false;
    std.Io.Dir.cwd().deleteFile(io, resume_path) catch {};
    if (!scratch_owned) {
        std.Io.Dir.cwd().deleteFile(io, scratch_a) catch {};
        std.Io.Dir.cwd().deleteFile(io, scratch_b) catch {};
        if (scratch_ta) |p| std.Io.Dir.cwd().deleteFile(io, p) catch {};
        if (scratch_tb) |p| std.Io.Dir.cwd().deleteFile(io, p) catch {};
    }

    const default_report = try std.fs.path.join(allocator, &.{ opts.out_dir, "qad.json" });
    defer allocator.free(default_report);
    try writeReportJson(allocator, io, default_report, opts, effective_target_bpw, report_lr_scale, corpus.split, token_count, reports, layer_bpws, exp);
    if (opts.report_path) |report_path| {
        if (!std.mem.eql(u8, report_path, default_report)) {
            try writeReportJson(allocator, io, report_path, opts, effective_target_bpw, report_lr_scale, corpus.split, token_count, reports, layer_bpws, exp);
        }
    }

    std.debug.print(
        "qad-mistral5: wrote {s} (blocks={d}, windows={d}, tokens={d}, updated_row_scales={d}, updated_cb3={d})\n",
        .{ opts.out_dir, block_count, corpus.split.window_count, token_count, exp.updated_row_scales, exp.updated_cb3_fields },
    );

    return .{
        .block_count = block_count,
        .token_count = token_count,
        .window_count = corpus.split.window_count,
        .train_windows = corpus.split.train_windows,
        .eval_windows = corpus.split.eval_windows,
        .export_result = exp,
        .lr_scale = report_lr_scale,
        .effective_target_bpw = effective_target_bpw,
        .resumed_from_block = start_block,
    };
}

pub fn runCli(allocator: Allocator, io: std.Io, raw_args: []const []const u8) !void {
    const parsed = parseArgs(raw_args) catch |err| {
        std.debug.print("qad-mistral5 error: {s}\n{s}", .{ @errorName(err), usage });
        return err;
    };
    if (parsed.help) {
        std.debug.print("{s}", .{usage});
        return;
    }
    const opts = parsed.options orelse return error.MissingQadMistral5Arguments;
    _ = try runQadMistral5(allocator, io, opts);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "qad_mistral5_run parses args and runs full synthetic Tekken + QAD pipeline" {
    const alloc = testing.allocator;
    const io = testing.io;

    const def = try parseArgs(&.{ "ckpt", "corpus.txt", "out" });
    try testing.expect(!def.help);
    try testing.expectEqual(@as(usize, 200), def.options.?.steps);
    try testing.expectEqual(@as(usize, 1024), def.options.?.seq_len);
    try testing.expectEqual(@as(usize, 8), def.options.?.eval_seqs);
    try testing.expectApproxEqAbs(@as(f64, 3.90), def.options.?.target_bpw, 1e-12);

    const exp_args = try parseArgs(&.{ "--steps=2", "--seq-len", "4", "--eval-seqs", "1", "--max-tokens=8", "--report", "rep.json", "ckpt", "corp", "out" });
    try testing.expectEqual(@as(usize, 2), exp_args.options.?.steps);
    try testing.expectEqual(@as(usize, 4), exp_args.options.?.seq_len);
    try testing.expectEqual(@as(usize, 1), exp_args.options.?.eval_seqs);
    try testing.expectEqual(@as(usize, 8), exp_args.options.?.max_tokens);
    try testing.expectEqualStrings("rep.json", exp_args.options.?.report_path.?);
    try testing.expectError(error.InvalidMaxTokens, parseArgs(&.{ "--max-tokens", "abc", "a", "b", "c" }));
    try testing.expectError(error.MissingQadMistral5Arguments, parseArgs(&.{"ckpt"}));
    try testing.expectError(error.UnknownQadMistral5Option, parseArgs(&.{ "--nope", "a", "b", "c" }));

    // Full end-to-end synthetic run with tekken.json + 1-block "ME" checkpoint + corpus.txt
    const shards = @import("safetensors_shards");
    const sw = @import("safetensors_write");
    const hi2_v6 = @import("hi2_v6");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const ckpt_dir = try std.fs.path.join(alloc, &.{ root, "ckpt" });
    defer alloc.free(ckpt_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "out" });
    defer alloc.free(out_dir);
    const report_path = try std.fs.path.join(alloc, &.{ root, "custom_report.json" });
    defer alloc.free(report_path);
    const corpus_path = try std.fs.path.join(alloc, &.{ root, "corpus.txt" });
    defer alloc.free(corpus_path);
    try std.Io.Dir.cwd().createDirPath(io, ckpt_dir);

    // Write minimal tekken.json (specials 0..9 + bytes 0..255 at ranks 0..255)
    var tk_buf = std.ArrayList(u8).empty;
    defer tk_buf.deinit(alloc);
    try tk_buf.appendSlice(alloc, "{\"config\":{\"num_vocab_tokens\":266,\"default_vocab_size\":266,\"default_num_special_tokens\":10,\"version\":\"v15\"},\"special_tokens\":[{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true},{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true}],\"vocab\":[");
    const enc = std.base64.standard.Encoder;
    for (0..256) |b| {
        const raw = [_]u8{@intCast(b)};
        var b64: [8]u8 = undefined;
        const e_str = enc.encode(&b64, &raw);
        if (b > 0) try tk_buf.append(alloc, ',');
        const it = try std.fmt.allocPrint(alloc, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, e_str });
        defer alloc.free(it);
        try tk_buf.appendSlice(alloc, it);
    }
    try tk_buf.appendSlice(alloc, "]}");
    const tk_path = try std.fs.path.join(alloc, &.{ ckpt_dir, "tekken.json" });
    defer alloc.free(tk_path);
    try writeBytesFile(io, tk_path, tk_buf.items);

    const cfg_json =
        \\{
        \\  "dim": 128, "n_layers": 2, "head_dim": 64, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 1, "vocab_size": 266,
        \\  "hybrid_layer_pattern": "ME",
        \\  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "moe": {"num_experts": 2, "num_experts_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 128},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "quantization_config": {"quant_method": "hi2", "format_version": "6.2", "rot_in": 128, "rot_out": 1, "outer_svh": true, "qad": false}
        \\}
    ;
    const cfg_path = try std.fs.path.join(alloc, &.{ ckpt_dir, "config.json" });
    defer alloc.free(cfg_path);
    try writeBytesFile(io, cfg_path, cfg_json);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const aa = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xBEEF);
    const rng = prng.random();
    var fields = std.ArrayList(sw.Field).empty;

    const addF32 = struct {
        fn f(a: Allocator, fs: *std.ArrayList(sw.Field), name: []const u8, shape: []const usize, val: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const buf = try a.alloc(f32, n);
            @memset(buf, val);
            try fs.append(a, .{ .name = name, .dtype = "F32", .shape = try a.dupe(usize, shape), .data = std.mem.sliceAsBytes(buf) });
        }
        fn q(a: Allocator, r: std.Random, fs: *std.ArrayList(sw.Field), base: []const u8, rows: usize, cols: usize, cid: u8) !void {
            const spec = try hi2_v6.codeSpec(cid);
            const n_rt = rows / hi2_v6.TILE_H_V6;
            const n_tiles = n_rt * (cols / hi2_v6.TILE_W_V6);
            const nw = n_tiles * spec.n_words;
            const codes = try a.alloc(i32, nw);
            for (codes) |*c| {
                if (cid == hi2_v6.PLAIN8_CODE_ID) {
                    var bs: [4]u8 = undefined;
                    for (&bs) |*b| b.* = @bitCast(@as(i8, @intCast(r.intRangeAtMost(i32, -40, 40))));
                    c.* = @bitCast(std.mem.readInt(u32, &bs, .little));
                } else c.* = @bitCast(r.int(u32));
            }
            const rs = try a.alloc(f32, rows);
            @memset(rs, 0.03);
            const tid = try a.alloc(u8, n_rt);
            @memset(tid, cid);
            try fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_codes", .{base}), .dtype = "I32", .shape = try a.dupe(usize, &.{nw}), .data = std.mem.sliceAsBytes(codes) });
            try fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_row_scale", .{base}), .dtype = "F32", .shape = try a.dupe(usize, &.{rows}), .data = std.mem.sliceAsBytes(rs) });
            try fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_tile_code_id", .{base}), .dtype = "U8", .shape = try a.dupe(usize, &.{n_rt}), .data = tid });
            if (spec.fam == hi2_v6.FAM_U24_P3SUM) {
                const cba = try a.alloc(i8, 8);
                const cbb = try a.alloc(i8, 8);
                @memcpy(cba, &hi2_v6.DEFAULT_CB3_A);
                @memcpy(cbb, &hi2_v6.DEFAULT_CB3_B);
                try fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_cb3_a", .{base}), .dtype = "I8", .shape = try a.dupe(usize, &.{8}), .data = std.mem.sliceAsBytes(cba) });
                try fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_cb3_b", .{base}), .dtype = "I8", .shape = try a.dupe(usize, &.{8}), .data = std.mem.sliceAsBytes(cbb) });
            }
        }
    };

    try addF32.f(aa, &fields, "tok_embeddings.weight", &.{ 266, 128 }, 0.04);
    try addF32.f(aa, &fields, "output.weight", &.{ 266, 128 }, 0.02);
    try addF32.f(aa, &fields, "norm.weight", &.{128}, 1.0);
    try addF32.f(aa, &fields, "wide_residual_readout.read_logit", &.{3}, 0.0);
    try addF32.f(aa, &fields, "layers.0.attention_norm.weight", &.{128}, 1.0);
    try addF32.f(aa, &fields, "layers.0.attention_connection.reader.read_logit", &.{3}, 0.0);
    try addF32.f(aa, &fields, "layers.0.attention_connection.writer.write_logit", &.{3}, 0.0);
    try addF32.f(aa, &fields, "layers.0.attention_connection.writer.discount.retention_logit", &.{3}, 2.0);
    try addF32.q(aa, rng, &fields, "layers.0.attention.wq", 128, 128, 23);
    try addF32.q(aa, rng, &fields, "layers.0.attention.wk", 384, 128, 23);
    try addF32.q(aa, rng, &fields, "layers.0.attention.wv", 384, 128, 23);
    try addF32.q(aa, rng, &fields, "layers.0.attention.wo_gate", 128, 128, 23);
    try addF32.q(aa, rng, &fields, "layers.0.attention.wo", 128, 128, 23);
    try addF32.f(aa, &fields, "layers.0.attention.w_decay.weight", &.{ 2, 128 }, 0.02);
    try addF32.f(aa, &fields, "layers.0.attention.w_beta.weight", &.{ 6, 128 }, 0.02);
    try addF32.f(aa, &fields, "layers.0.attention.q_conv1d.weight", &.{ 128, 4 }, 0.1);
    try addF32.f(aa, &fields, "layers.0.attention.k_conv1d.weight", &.{ 384, 4 }, 0.1);
    try addF32.f(aa, &fields, "layers.0.attention.v_conv1d.weight", &.{ 384, 4 }, 0.1);
    try addF32.f(aa, &fields, "layers.0.attention.decay.A_log", &.{2}, -0.5);
    try addF32.f(aa, &fields, "layers.0.attention.decay.dt_bias", &.{2}, 0.1);
    try addF32.f(aa, &fields, "layers.0.attention.o_norm.weight", &.{128}, 1.0);
    try addF32.f(aa, &fields, "layers.0.ffn_norm.weight", &.{128}, 1.0);
    try addF32.f(aa, &fields, "layers.0.ffn_connection.reader.read_logit", &.{3}, 0.0);
    try addF32.f(aa, &fields, "layers.0.ffn_connection.writer.write_logit", &.{3}, 0.0);
    try addF32.f(aa, &fields, "layers.0.ffn_connection.writer.discount.retention_logit", &.{3}, 2.0);
    try addF32.f(aa, &fields, "layers.0.shortcut_moe_pre_norm.weight", &.{128}, 1.0);
    try addF32.f(aa, &fields, "layers.0.shortcut_moe_reader.read_logit", &.{3}, 0.0);
    try addF32.f(aa, &fields, "layers.0.gate.weight", &.{ 2, 128 }, 0.03);
    try addF32.f(aa, &fields, "layers.0.router_biases", &.{2}, 0.0);
    try addF32.f(aa, &fields, "layers.0.routed_expert_norm.weight", &.{128}, 1.0);
    try addF32.q(aa, rng, &fields, "layers.0.routed_expert_down_proj", 128, 128, 23);
    try addF32.q(aa, rng, &fields, "layers.0.routed_expert_up_proj", 128, 128, 23);
    try addF32.q(aa, rng, &fields, "layers.0.shared_experts.w1", 128, 128, 23);
    try addF32.q(aa, rng, &fields, "layers.0.shared_experts.w2", 128, 128, 23);
    try addF32.q(aa, rng, &fields, "layers.0.experts.0.w1", 128, 128, 18);
    try addF32.q(aa, rng, &fields, "layers.0.experts.0.w2", 128, 128, 18);
    try addF32.q(aa, rng, &fields, "layers.0.experts.1.w1", 128, 128, 18);
    try addF32.q(aa, rng, &fields, "layers.0.experts.1.w2", 128, 128, 18);

    var splan = try shards.writeShards(alloc, io, ckpt_dir, fields.items, 64 * 1024 * 1024);
    defer splan.deinit();

    try writeBytesFile(io, corpus_path, "The quick brown fox jumps over the lazy dog 1234567890!");

    const summary = try runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_dir,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .report_path = report_path,
        .enforce_min_tokens = false,
    });
    try testing.expectEqual(@as(usize, 1), summary.block_count);
    try testing.expect(summary.export_result.updated_row_scales > 0);

    const rep_bytes = try readFileLimited(io, alloc, report_path, 1 << 20);
    defer alloc.free(rep_bytes);
    try testing.expect(std.mem.indexOf(u8, rep_bytes, "\"schema\": \"qad_mistral5_run_v1\"") != null);
    try testing.expect(std.mem.indexOf(u8, rep_bytes, "\"qad\": true") != null);
}

test "qad_mistral5_run --teacher with unquantized BF16 + MXFP4 source reduces MSE and accepts block" {
    const alloc = testing.allocator;
    const io = testing.io;
    const shards = @import("safetensors_shards");
    const sw = @import("safetensors_write");
    const hi2_v6 = @import("hi2_v6");

    const parsed_t = try parseArgs(&.{ "--teacher", "src_dir", "--steps=4", "ckpt", "corp", "out" });
    try testing.expectEqualStrings("src_dir", parsed_t.options.?.teacher_dir.?);

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const ckpt_dir = try std.fs.path.join(alloc, &.{ root, "ckpt" });
    defer alloc.free(ckpt_dir);
    const src_dir = try std.fs.path.join(alloc, &.{ root, "src" });
    defer alloc.free(src_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "out" });
    defer alloc.free(out_dir);
    const report_path = try std.fs.path.join(alloc, &.{ root, "teacher_report.json" });
    defer alloc.free(report_path);
    const corpus_path = try std.fs.path.join(alloc, &.{ root, "corpus.txt" });
    defer alloc.free(corpus_path);
    try std.Io.Dir.cwd().createDirPath(io, ckpt_dir);
    try std.Io.Dir.cwd().createDirPath(io, src_dir);

    // Write minimal tekken.json into ckpt_dir.
    var tk_buf = std.ArrayList(u8).empty;
    defer tk_buf.deinit(alloc);
    try tk_buf.appendSlice(alloc, "{\"config\":{\"num_vocab_tokens\":266,\"default_vocab_size\":266,\"default_num_special_tokens\":10,\"version\":\"v15\"},\"special_tokens\":[{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true},{\"rank\":1,\"token_str\":\"<s>\",\"is_control\":true},{\"rank\":2,\"token_str\":\"</s>\",\"is_control\":true}],\"vocab\":[");
    const enc = std.base64.standard.Encoder;
    for (0..256) |b| {
        const raw = [_]u8{@intCast(b)};
        var b64: [8]u8 = undefined;
        const e_str = enc.encode(&b64, &raw);
        if (b > 0) try tk_buf.append(alloc, ',');
        const it = try std.fmt.allocPrint(alloc, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, e_str });
        defer alloc.free(it);
        try tk_buf.appendSlice(alloc, it);
    }
    try tk_buf.appendSlice(alloc, "]}");
    const tk_path = try std.fs.path.join(alloc, &.{ ckpt_dir, "tekken.json" });
    defer alloc.free(tk_path);
    try writeBytesFile(io, tk_path, tk_buf.items);

    const cfg_json =
        \\{
        \\  "dim": 128, "n_layers": 2, "head_dim": 64, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 1, "vocab_size": 266,
        \\  "hybrid_layer_pattern": "ME",
        \\  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "moe": {"num_experts": 2, "num_experts_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 128},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "quantization_config": {"quant_method": "hi2", "format_version": "6.2", "rot_in": 128, "rot_out": 1, "outer_svh": true, "qad": false}
        \\}
    ;
    const cfg_path = try std.fs.path.join(alloc, &.{ ckpt_dir, "config.json" });
    defer alloc.free(cfg_path);
    try writeBytesFile(io, cfg_path, cfg_json);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const aa = arena.allocator();
    var prng = std.Random.DefaultPrng.init(0xCAFE);
    const rng = prng.random();
    var ptq_fields = std.ArrayList(sw.Field).empty;
    var src_fields = std.ArrayList(sw.Field).empty;

    const Helpers = struct {
        fn addBothF32(a: Allocator, fs1: *std.ArrayList(sw.Field), fs2: *std.ArrayList(sw.Field), name: []const u8, shape: []const usize, val: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const buf = try a.alloc(f32, n);
            @memset(buf, val);
            const raw = std.mem.sliceAsBytes(buf);
            try fs1.append(a, .{ .name = name, .dtype = "F32", .shape = try a.dupe(usize, shape), .data = raw });
            try fs2.append(a, .{ .name = name, .dtype = "F32", .shape = try a.dupe(usize, shape), .data = raw });
        }

        fn addPairLinear(
            a: Allocator,
            r: std.Random,
            ptq_fs: *std.ArrayList(sw.Field),
            src_fs: *std.ArrayList(sw.Field),
            base: []const u8,
            rows: usize,
            cols: usize,
            cid: u8,
            src_scale_mult: f32,
            src_mxfp4: bool,
        ) !void {
            const spec = try hi2_v6.codeSpec(cid);
            const n_rt = rows / hi2_v6.TILE_H_V6;
            const n_tiles = n_rt * (cols / hi2_v6.TILE_W_V6);
            const nw = n_tiles * spec.n_words;
            const codes = try a.alloc(i32, nw);
            for (codes) |*c| {
                if (cid == hi2_v6.PLAIN8_CODE_ID) {
                    var bs: [4]u8 = undefined;
                    for (&bs) |*b| b.* = @bitCast(@as(i8, @intCast(r.intRangeAtMost(i32, -40, 40))));
                    c.* = @bitCast(std.mem.readInt(u32, &bs, .little));
                } else c.* = @bitCast(r.int(u32));
            }
            const rs = try a.alloc(f32, rows);
            @memset(rs, 0.02);
            const tid = try a.alloc(u8, n_rt);
            @memset(tid, cid);

            const codes_u32 = try a.alloc(u32, nw);
            for (codes, 0..) |c, idx| codes_u32[idx] = @bitCast(c);
            const tid_full = try a.alloc(u8, n_tiles);
            @memset(tid_full, cid);
            const off = try a.alloc(u32, n_tiles + 1);
            for (0..n_tiles + 1) |t_i| {
                off[t_i] = @intCast(t_i * spec.n_words);
            }

            var ql = try qad.QadLinear.init(a, .{
                .rows = rows,
                .cols = cols,
                .codes = codes_u32,
                .tile_off = off,
                .tile_code_id = tid_full,
                .row_scale = rs,
                .rot_in = 128,
                .rot_out = 1,
                .outer_svh = true,
                .col_seed = hi2_v6.SEED_COL,
                .row_seed = hi2_v6.SEED_ROW_V6,
                .col_off = 0,
                .row_off = 0,
                .cb3_a = if (spec.fam == hi2_v6.FAM_U24_P3SUM) hi2_v6.DEFAULT_CB3_A else null,
                .cb3_b = if (spec.fam == hi2_v6.FAM_U24_P3SUM) hi2_v6.DEFAULT_CB3_B else null,
                .blk_scale = null,
                .blk_k = 0,
            }, .{ .tune_cb3 = false });
            defer ql.deinit();

            const w_eff = try a.alloc(f32, rows * cols);
            try ql.buildEffectiveWeight(w_eff);
            // Reconstruct physical unrotated logical weights matching PTQ, then scale by src_scale_mult.
            for (0..rows) |row| {
                const eff = rs[row] * src_scale_mult;
                for (0..cols) |col| {
                    w_eff[row * cols + col] *= eff;
                }
            }
            try qad.rotActivationBackwardInPlace(w_eff, rows, cols, hi2_v6.SEED_COL, 0, 128);

            try ptq_fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_codes", .{base}), .dtype = "I32", .shape = try a.dupe(usize, &.{nw}), .data = std.mem.sliceAsBytes(codes) });
            try ptq_fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_row_scale", .{base}), .dtype = "F32", .shape = try a.dupe(usize, &.{rows}), .data = std.mem.sliceAsBytes(rs) });
            try ptq_fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_tile_code_id", .{base}), .dtype = "U8", .shape = try a.dupe(usize, &.{n_rt}), .data = tid });
            if (spec.fam == hi2_v6.FAM_U24_P3SUM) {
                const cba = try a.alloc(i8, 8);
                const cbb = try a.alloc(i8, 8);
                @memcpy(cba, &hi2_v6.DEFAULT_CB3_A);
                @memcpy(cbb, &hi2_v6.DEFAULT_CB3_B);
                try ptq_fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_cb3_a", .{base}), .dtype = "I8", .shape = try a.dupe(usize, &.{8}), .data = std.mem.sliceAsBytes(cba) });
                try ptq_fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_cb3_b", .{base}), .dtype = "I8", .shape = try a.dupe(usize, &.{8}), .data = std.mem.sliceAsBytes(cbb) });
            }

            if (src_mxfp4) {
                const n_blocks = cols / 32;
                const packed_w = try a.alloc(u8, rows * (cols / 2));
                const scale_u8 = try a.alloc(u8, rows * n_blocks);
                const mags = [_]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };
                const quantNibble = struct {
                    fn q(val: f32, inv_s: f32, ms: *const [8]f32) u8 {
                        const sign: u8 = if (val < 0.0) 8 else 0;
                        const av = @abs(val) * inv_s;
                        var best_i: u8 = 0;
                        var best_d: f32 = std.math.inf(f32);
                        for (ms, 0..) |m, mi| {
                            const d = @abs(av - m);
                            if (d < best_d) {
                                best_d = d;
                                best_i = @intCast(mi);
                            }
                        }
                        return sign | best_i;
                    }
                }.q;
                for (0..rows) |r_idx| {
                    for (0..n_blocks) |b| {
                        const blk = w_eff[r_idx * cols + b * 32 ..][0..32];
                        var amax: f32 = 0.0;
                        for (blk) |v| amax = @max(amax, @abs(v));
                        var exp_i: i32 = 127 - 8;
                        if (amax > 0.0) {
                            const raw_exp: i32 = @intFromFloat(@ceil(@log2(amax / 6.0)));
                            exp_i = @max(0, @min(254, raw_exp + 127));
                        }
                        scale_u8[r_idx * n_blocks + b] = @intCast(exp_i);
                        const s_val: f32 = @bitCast(@as(u32, @intCast(exp_i)) << 23);
                        const inv_s: f32 = if (s_val > 0.0) 1.0 / s_val else 0.0;
                        for (0..16) |pi| {
                            const lo = quantNibble(blk[2 * pi], inv_s, &mags);
                            const hi = quantNibble(blk[2 * pi + 1], inv_s, &mags);
                            packed_w[r_idx * (cols / 2) + b * 16 + pi] = lo | (hi << 4);
                        }
                    }
                }
                try src_fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.weight", .{base}), .dtype = "U8", .shape = try a.dupe(usize, &.{ rows, cols / 2 }), .data = packed_w });
                try src_fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.weight_scale", .{base}), .dtype = "U8", .shape = try a.dupe(usize, &.{ rows, n_blocks }), .data = scale_u8 });
            } else {
                try src_fs.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.weight", .{base}), .dtype = "F32", .shape = try a.dupe(usize, &.{ rows, cols }), .data = std.mem.sliceAsBytes(w_eff) });
            }
        }
    };

    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "tok_embeddings.weight", &.{ 266, 128 }, 0.04);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "output.weight", &.{ 266, 128 }, 0.02);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "norm.weight", &.{128}, 1.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "wide_residual_readout.read_logit", &.{3}, 0.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention_norm.weight", &.{128}, 1.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention_connection.reader.read_logit", &.{3}, 0.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention_connection.writer.write_logit", &.{3}, 0.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention_connection.writer.discount.retention_logit", &.{3}, 2.0);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.attention.wq", 128, 128, 23, 1.0, false);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.attention.wk", 384, 128, 23, 1.0, false);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.attention.wv", 384, 128, 23, 1.0, false);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.attention.wo_gate", 128, 128, 23, 1.0, false);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.attention.wo", 128, 128, 23, 1.0, false);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention.w_decay.weight", &.{ 2, 128 }, 0.02);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention.w_beta.weight", &.{ 6, 128 }, 0.02);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention.q_conv1d.weight", &.{ 128, 4 }, 0.1);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention.k_conv1d.weight", &.{ 384, 4 }, 0.1);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention.v_conv1d.weight", &.{ 384, 4 }, 0.1);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention.decay.A_log", &.{2}, -0.5);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention.decay.dt_bias", &.{2}, 0.1);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.attention.o_norm.weight", &.{128}, 1.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.ffn_norm.weight", &.{128}, 1.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.ffn_connection.reader.read_logit", &.{3}, 0.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.ffn_connection.writer.write_logit", &.{3}, 0.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.ffn_connection.writer.discount.retention_logit", &.{3}, 2.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.shortcut_moe_pre_norm.weight", &.{128}, 1.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.shortcut_moe_reader.read_logit", &.{3}, 0.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.gate.weight", &.{ 2, 128 }, 0.03);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.router_biases", &.{2}, 0.0);
    try Helpers.addBothF32(aa, &ptq_fields, &src_fields, "layers.0.routed_expert_norm.weight", &.{128}, 1.0);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.routed_expert_down_proj", 128, 128, 23, 1.0, false);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.routed_expert_up_proj", 128, 128, 23, 1.0, false);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.shared_experts.w1", 128, 128, 23, 1.0, false);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.shared_experts.w2", 128, 128, 23, 1.0, false);
    // Teacher routed experts are MXFP4 at 2.0x scale of PTQ so QAD optimizes against a real unquantized gap.
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.experts.0.w1", 128, 128, 18, 2.0, true);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.experts.0.w2", 128, 128, 18, 2.0, true);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.experts.1.w1", 128, 128, 18, 2.0, true);
    try Helpers.addPairLinear(aa, rng, &ptq_fields, &src_fields, "layers.0.experts.1.w2", 128, 128, 18, 2.0, true);

    var splan_ptq = try shards.writeShards(alloc, io, ckpt_dir, ptq_fields.items, 64 * 1024 * 1024);
    defer splan_ptq.deinit();
    var splan_src = try shards.writeShards(alloc, io, src_dir, src_fields.items, 64 * 1024 * 1024);
    defer splan_src.deinit();

    try writeBytesFile(io, corpus_path, "The quick brown fox jumps over the lazy dog 1234567890! Packing tests clean teacher targets.");

    const summary = try runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_dir,
        .teacher_dir = src_dir,
        .steps = 8,
        .seq_len = 4,
        .eval_seqs = 1,
        .lr_scale = 0.05,
        .report_path = report_path,
        .enforce_min_tokens = false,
    });
    try testing.expectEqual(@as(usize, 1), summary.block_count);
    try testing.expect(summary.export_result.updated_row_scales > 0);

    const rep_bytes = try readFileLimited(io, alloc, report_path, 1 << 20);
    defer alloc.free(rep_bytes);
    try testing.expect(std.mem.indexOf(u8, rep_bytes, "\"teacher_dir\"") != null);
    try testing.expect(std.mem.indexOf(u8, rep_bytes, "\"accepted\": true") != null);
}

test "qad_mistral5_run auto-selects 5e-4 LR for Option C4 mixed blocks and supports --resume" {
    const alloc = testing.allocator;
    const io = testing.io;
    const shards = @import("safetensors_shards");
    const sw = @import("safetensors_write");
    const hi2_v6 = @import("hi2_v6");

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const ckpt_dir = try std.fs.path.join(alloc, &.{ root, "ckpt_c4" });
    defer alloc.free(ckpt_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "out_c4" });
    defer alloc.free(out_dir);
    const scratch_dir = try std.fs.path.join(alloc, &.{ root, "scratch_c4" });
    defer alloc.free(scratch_dir);
    const corpus_path = try std.fs.path.join(alloc, &.{ root, "corpus.txt" });
    defer alloc.free(corpus_path);
    try std.Io.Dir.cwd().createDirPath(io, ckpt_dir);

    const parsed_cli = try parseArgs(&.{ "--resume", "--steps=2", "--seq-len=4", "--eval-seqs=1", ckpt_dir, corpus_path, out_dir });
    try testing.expect(parsed_cli.options.?.resume_run);

    var tk_buf = std.ArrayList(u8).empty;
    defer tk_buf.deinit(alloc);
    try tk_buf.appendSlice(alloc, "{\"config\":{\"num_vocab_tokens\":266,\"default_vocab_size\":266,\"default_num_special_tokens\":10,\"version\":\"v15\"},\"special_tokens\":[{\"rank\":0,\"token_str\":\"<unk>\",\"is_control\":true}],\"vocab\":[");
    const enc = std.base64.standard.Encoder;
    for (0..256) |b| {
        const raw = [_]u8{@intCast(b)};
        var b64: [8]u8 = undefined;
        const e_str = enc.encode(&b64, &raw);
        if (b > 0) try tk_buf.append(alloc, ',');
        const it = try std.fmt.allocPrint(alloc, "{{\"rank\":{d},\"token_bytes\":\"{s}\"}}", .{ b, e_str });
        defer alloc.free(it);
        try tk_buf.appendSlice(alloc, it);
    }
    try tk_buf.appendSlice(alloc, "]}");
    const tk_path = try std.fs.path.join(alloc, &.{ ckpt_dir, "tekken.json" });
    defer alloc.free(tk_path);
    try writeBytesFile(io, tk_path, tk_buf.items);

    // 2 blocks: block 0 = "-" (dense cid=9 @ 4.0 bpw -> 1e-4), block 1 = "ME" (MoE cid=5 @ 2.75 bpw -> 5e-4).
    const cfg_json =
        \\{
        \\  "dim": 128, "n_layers": 3, "head_dim": 64, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 1, "vocab_size": 266,
        \\  "hybrid_layer_pattern": "-ME",
        \\  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "moe": {"num_experts": 2, "num_experts_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 128},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "quantization_config": {"quant_method": "hi2", "format_version": "6.2", "target_bpw": 2.625, "rot_in": 128, "rot_out": 1, "outer_svh": true, "embed_format": "hi2v5_row_i8", "qad": false}
        \\}
    ;
    const cfg_path = try std.fs.path.join(alloc, &.{ ckpt_dir, "config.json" });
    defer alloc.free(cfg_path);
    try writeBytesFile(io, cfg_path, cfg_json);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const aa = arena.allocator();
    var fields = std.ArrayList(sw.Field).empty;
    var prng = std.Random.DefaultPrng.init(17);
    const rng = prng.random();

    const addF32 = struct {
        fn push(a: Allocator, l: *std.ArrayList(sw.Field), name: []const u8, sh: []const usize, val: f32) !void {
            var n: usize = 1;
            for (sh) |d| n *= d;
            const buf = try a.alloc(f32, n);
            @memset(buf, val);
            try l.append(a, .{ .name = name, .dtype = "F32", .shape = try a.dupe(usize, sh), .data = std.mem.sliceAsBytes(buf) });
        }
    }.push;
    const addV6 = struct {
        fn push(a: Allocator, r: std.Random, l: *std.ArrayList(sw.Field), base: []const u8, rows: usize, cols: usize, cid: u8) !void {
            const sp = try hi2_v6.codeSpec(cid);
            const n_rt = rows / 16;
            const n_kt = cols / 16;
            const codes = try a.alloc(u32, n_rt * n_kt * sp.n_words);
            for (codes) |*c| c.* = if (cid == 23) 0x0102_0304 else (r.int(u32) & 0x0FFF_FFFF);
            const tids = try a.alloc(u8, n_rt);
            @memset(tids, cid);
            const rs = try a.alloc(f32, rows);
            @memset(rs, 0.02);
            try l.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_codes", .{base}), .dtype = "I32", .shape = try a.dupe(usize, &.{codes.len}), .data = std.mem.sliceAsBytes(codes) });
            try l.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_tile_code_id", .{base}), .dtype = "U8", .shape = try a.dupe(usize, &.{tids.len}), .data = tids });
            try l.append(a, .{ .name = try std.fmt.allocPrint(a, "{s}.hi2v6_row_scale", .{base}), .dtype = "F32", .shape = try a.dupe(usize, &.{rs.len}), .data = std.mem.sliceAsBytes(rs) });
        }
    }.push;

    const emb_i8 = try aa.alloc(i8, 266 * 128);
    for (emb_i8, 0..) |*e, idx| e.* = @intCast(@as(i32, @intCast(idx % 15)) - 7);
    const emb_sc = try aa.alloc(f16, 266);
    @memset(emb_sc, @as(f16, @floatCast(@as(f32, 0.05))));
    try fields.append(aa, .{ .name = "tok_embeddings.hi2v5_row_i8", .dtype = "I8", .shape = &.{ 266, 128 }, .data = std.mem.sliceAsBytes(emb_i8) });
    try fields.append(aa, .{ .name = "tok_embeddings.hi2v5_row_scale", .dtype = "F16", .shape = &.{266}, .data = std.mem.sliceAsBytes(emb_sc) });

    // Block 0: dense (layers.0) @ cid=9 (4.00 bpw)
    try addF32(aa, &fields, "layers.0.ffn_norm.weight", &.{128}, 1.0);
    try addF32(aa, &fields, "layers.0.ffn_connection.reader.read_logit", &.{3}, 0.0);
    try addF32(aa, &fields, "layers.0.ffn_connection.writer.write_logit", &.{3}, 0.0);
    try addF32(aa, &fields, "layers.0.ffn_connection.writer.discount.retention_logit", &.{3}, 2.0);
    try addV6(aa, rng, &fields, "layers.0.ffn.ffn.w1", 128, 128, 9);
    try addV6(aa, rng, &fields, "layers.0.ffn.ffn.w2", 128, 128, 9);

    // Block 1: ME (layers.1) -> experts @ cid=5 (2.75 bpw), shared @ cid=9 (4.00), attn/proj @ cid=23 (plain8)
    try addF32(aa, &fields, "layers.1.attention_norm.weight", &.{128}, 1.0);
    try addF32(aa, &fields, "layers.1.attention.q_conv1d.weight", &.{ 128, 1, 4 }, 0.1);
    try addF32(aa, &fields, "layers.1.attention.k_conv1d.weight", &.{ 384, 1, 4 }, 0.1);
    try addF32(aa, &fields, "layers.1.attention.v_conv1d.weight", &.{ 384, 1, 4 }, 0.1);
    try addF32(aa, &fields, "layers.1.attention.w_beta.weight", &.{ 6, 128 }, 0.02);
    try addF32(aa, &fields, "layers.1.attention.w_decay.weight", &.{ 2, 128 }, 0.02);
    try addF32(aa, &fields, "layers.1.attention.decay.A_log", &.{2}, -1.0);
    try addF32(aa, &fields, "layers.1.attention.decay.dt_bias", &.{2}, 0.0);
    try addF32(aa, &fields, "layers.1.attention_connection.reader.read_logit", &.{3}, 0.0);
    try addF32(aa, &fields, "layers.1.attention_connection.writer.write_logit", &.{3}, 0.0);
    try addF32(aa, &fields, "layers.1.attention_connection.writer.discount.retention_logit", &.{3}, 2.0);
    try addF32(aa, &fields, "layers.1.attention.o_norm.weight", &.{128}, 1.0);
    try addF32(aa, &fields, "layers.1.ffn_norm.weight", &.{128}, 1.0);
    try addF32(aa, &fields, "layers.1.ffn_connection.reader.read_logit", &.{3}, 0.0);
    try addF32(aa, &fields, "layers.1.ffn_connection.writer.write_logit", &.{3}, 0.0);
    try addF32(aa, &fields, "layers.1.ffn_connection.writer.discount.retention_logit", &.{3}, 2.0);
    try addF32(aa, &fields, "layers.1.shortcut_moe_pre_norm.weight", &.{128}, 1.0);
    try addF32(aa, &fields, "layers.1.shortcut_moe_reader.read_logit", &.{3}, 0.0);
    try addF32(aa, &fields, "layers.1.gate.weight", &.{ 2, 128 }, 0.03);
    try addF32(aa, &fields, "layers.1.router_biases", &.{2}, 0.0);
    try addF32(aa, &fields, "layers.1.routed_expert_norm.weight", &.{128}, 1.0);
    try addV6(aa, rng, &fields, "layers.1.attention.wq", 128, 128, 23);
    try addV6(aa, rng, &fields, "layers.1.attention.wk", 384, 128, 23);
    try addV6(aa, rng, &fields, "layers.1.attention.wv", 384, 128, 23);
    try addV6(aa, rng, &fields, "layers.1.attention.wo_gate", 128, 128, 23);
    try addV6(aa, rng, &fields, "layers.1.attention.wo", 128, 128, 23);
    try addV6(aa, rng, &fields, "layers.1.routed_expert_down_proj", 128, 128, 23);
    try addV6(aa, rng, &fields, "layers.1.routed_expert_up_proj", 128, 128, 23);
    try addV6(aa, rng, &fields, "layers.1.shared_experts.w1", 128, 128, 9);
    try addV6(aa, rng, &fields, "layers.1.shared_experts.w2", 128, 128, 9);
    try addV6(aa, rng, &fields, "layers.1.experts.0.w1", 128, 128, 5);
    try addV6(aa, rng, &fields, "layers.1.experts.0.w2", 128, 128, 5);
    try addV6(aa, rng, &fields, "layers.1.experts.1.w1", 128, 128, 5);
    try addV6(aa, rng, &fields, "layers.1.experts.1.w2", 128, 128, 5);

    var sp = try shards.writeShards(alloc, io, ckpt_dir, fields.items, 64 * 1024 * 1024);
    sp.deinit();

    try writeBytesFile(io, corpus_path, "The quick brown fox jumps over the lazy dog 1234567890!");

    // Run without --lr-scale so defaultQadLrV6 activates per block (1e-4 for dense cid=9, 5e-4 for MoE cid=5).
    const summary = try runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_dir,
        .scratch_dir = scratch_dir,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .enforce_min_tokens = false,
    });
    try testing.expectApproxEqAbs(@as(f64, 2.625), summary.effective_target_bpw, 1e-9);
    try testing.expectApproxEqAbs(@as(f32, 5e-4), summary.lr_scale, 1e-8);

    const qad_json_path = try std.fs.path.join(alloc, &.{ out_dir, "qad.json" });
    defer alloc.free(qad_json_path);
    const qad_json = try readFileLimited(io, alloc, qad_json_path, 1 << 20);
    defer alloc.free(qad_json);
    try testing.expect(std.mem.indexOf(u8, qad_json, "\"effective_bpw\": 4") != null);
    try testing.expect(std.mem.indexOf(u8, qad_json, "\"effective_bpw\": 2.75") != null);
    try testing.expect(std.mem.indexOf(u8, qad_json, "\"lr_scale\": 0.0005") != null);
    try testing.expect(std.mem.indexOf(u8, qad_json, "\"lr_scale\": 0.0001") != null);

    // Verify resume mechanics: simulate partial run at block 1 and resume block 2 cleanly.
    const out_res_dir = try std.fs.path.join(alloc, &.{ root, "out_c4_res" });
    defer alloc.free(out_res_dir);
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);
    var shell_res = try m5_model.ModelShell.init(alloc, io, ckpt_dir, .{});
    defer shell_res.deinit();
    var corpus_res = try tokenizeCorpusWindows(alloc, io, ckpt_dir, corpus_path, 4, 1, 0, 0);
    defer corpus_res.deinit();

    const sa_p = try std.fs.path.join(alloc, &.{ scratch_dir, "qad-mistral5-calib-a.bf16" });
    defer alloc.free(sa_p);
    const sb_p = try std.fs.path.join(alloc, &.{ scratch_dir, "qad-mistral5-calib-b.bf16" });
    defer alloc.free(sb_p);
    var sa = try m5_model.CalibStore.initFile(alloc, io, sa_p, corpus_res.split.window_count, 4, shell_res.wideDim(), .bf16);
    var sb = try m5_model.CalibStore.initFile(alloc, io, sb_p, corpus_res.split.window_count, 4, shell_res.wideDim(), .bf16);
    try shell_res.populateInitialStreams(alloc, corpus_res.tokens, 4, &sa);
    // Run block 0 manually into sb + out_res_dir and write qad_resume.json.
    var ov_res = m5_model.QadOverlay.init(alloc);
    defer ov_res.deinit();
    var ex_res = try m5_model.CheckpointExporter.begin(alloc, io, &shell_res, out_res_dir);
    var l0 = try m5_model.LayerLoader.load(&shell_res, 0, &ov_res);
    var ql0 = try shell_res.qadLayerStreaming(alloc, &l0, &sa, &sb, .{
        .layerwise = .{ .steps = 2, .val = 1, .target_bpw = 4.0, .lr_scale = null },
        .overlay = &ov_res,
        .exporter = &ex_res,
    });
    const rep0 = try ql0.run();
    if (!ql0.exported) try l0.commitPatch(&shell_res, &ov_res, &ex_res);
    ql0.deinit();
    l0.deinit();

    // Verify Option C4 MoE block (cid=5 routed experts + cid=9 shared_experts)
    // assigns <= 1e-4 to shared_experts while keeping 5e-4 on routed experts.
    {
        var l1_chk = try m5_model.LayerLoader.load(&shell_res, 1, &ov_res);
        defer l1_chk.deinit();
        const bpw1 = try l1_chk.effectiveCodeBpw();
        for ([_]?f32{ null, 5e-4 }) |explicit_lr| {
            var ql1 = try shell_res.qadLayerStreaming(alloc, &l1_chk, &sb, null, .{
                .layerwise = .{ .steps = 2, .val = 1, .target_bpw = bpw1, .lr_scale = explicit_lr },
            });
            defer ql1.deinit();
            try testing.expectApproxEqAbs(@as(f32, 5e-4), ql1.layerwise_cfg.resolvedLrs().scale, 1e-9);
            var n_shared: usize = 0;
            var n_exp: usize = 0;
            for (ql1.params) |p| {
                if (std.mem.indexOf(u8, p.name, "shared_experts.") != null) {
                    try testing.expect(p.lr_override != null and p.lr_override.? <= 1e-4 + 1e-9);
                    try testing.expectApproxEqAbs(@as(f32, 1e-4), p.lr_override.?, 1e-9);
                    n_shared += 1;
                } else if (std.mem.indexOf(u8, p.name, ".experts.") != null) {
                    try testing.expect(p.lr_override == null);
                    n_exp += 1;
                }
            }
            try testing.expectEqual(@as(usize, 2), n_shared);
            try testing.expectEqual(@as(usize, 4), n_exp);
        }
    }
    sa.deinit();
    sb.deinit();
    const res_file_p = try std.fs.path.join(alloc, &.{ out_res_dir, "qad_resume.json" });
    defer alloc.free(res_file_p);
    const corpus_res_hash = hashCorpusTokens(corpus_res.tokens);
    const ckpt_fp = try shell_res.contentFingerprint();
    try writeResumeJson(alloc, io, res_file_p, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_res_dir,
        .scratch_dir = scratch_dir,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
    }, scratch_dir, ckpt_fp, 0, corpus_res_hash, 2, 2.625, corpus_res.split.window_count, .{
        .completed_blocks = 1,
        .expected_exports = 2,
        .updated_row_scales = ex_res.updated_row_scales,
        .updated_cb3_fields = ex_res.updated_cb3_fields,
        .curr_is_b = true,
        .curr_t_is_b = false,
    }, &.{ rep0, rep0 }, &.{ 4.0, 2.75 });
    ex_res.committed = true;
    ex_res.deinit();

    // Atomic write must leave no stale .tmp file beside qad_resume.json.
    {
        const res_tmp_p = try std.fmt.allocPrint(alloc, "{s}.tmp", .{res_file_p});
        defer alloc.free(res_tmp_p);
        try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().openFile(io, res_tmp_p, .{}));
    }

    // Mismatched or omitted --scratch directory must reject cleanly before reading activations.
    const other_scratch_dir = try std.fs.path.join(alloc, &.{ root, "scratch_other" });
    defer alloc.free(other_scratch_dir);
    try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_res_dir,
        .scratch_dir = other_scratch_dir,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .resume_run = true,
        .enforce_min_tokens = false,
    }));
    try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_res_dir,
        .scratch_dir = null,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .resume_run = true,
        .enforce_min_tokens = false,
    }));

    // Alternate corpus producing the exact same window_count must be rejected cleanly.
    const alt_corpus_path = try std.fs.path.join(alloc, &.{ root, "corpus_alt.txt" });
    defer alloc.free(alt_corpus_path);
    try writeBytesFile(io, alt_corpus_path, "The other brown fox jumps over the lazy cat 9876543210!");
    var alt_corpus = try tokenizeCorpusWindows(alloc, io, ckpt_dir, alt_corpus_path, 4, 1, 0, 0);
    defer alt_corpus.deinit();
    try testing.expectEqual(corpus_res.split.window_count, alt_corpus.split.window_count);
    try testing.expect(hashCorpusTokens(alt_corpus.tokens) != corpus_res_hash);
    try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = alt_corpus_path,
        .out_dir = out_res_dir,
        .scratch_dir = scratch_dir,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .resume_run = true,
        .enforce_min_tokens = false,
    }));
    // Same path with modified tokens (hash mismatch) must also reject cleanly.
    {
        var hash_reps: [2]layerwise.LayerReport = undefined;
        var hash_bpws: [2]f64 = undefined;
        try testing.expectError(error.ResumeConfigMismatch, loadResumeJson(alloc, io, res_file_p, .{
            .checkpoint_dir = ckpt_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_res_dir,
            .scratch_dir = scratch_dir,
            .steps = 2,
            .seq_len = 4,
            .eval_seqs = 1,
        }, scratch_dir, ckpt_fp, 0, corpus_res_hash ^ 1, 2, 2.625, corpus_res.split.window_count, &hash_reps, &hash_bpws));
    }

    // Mismatched optimizer/eval settings must reject before honoring completed_blocks.
    try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_res_dir,
        .scratch_dir = scratch_dir,
        .steps = 4,
        .seq_len = 4,
        .eval_seqs = 1,
        .resume_run = true,
        .enforce_min_tokens = false,
    }));
    try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_res_dir,
        .scratch_dir = scratch_dir,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .lr_scale = 5e-4,
        .resume_run = true,
        .enforce_min_tokens = false,
    }));
    try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_res_dir,
        .scratch_dir = scratch_dir,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .lr_cb = 0.02,
        .resume_run = true,
        .enforce_min_tokens = false,
    }));
    {
        var eval_reps: [2]layerwise.LayerReport = undefined;
        var eval_bpws: [2]f64 = undefined;
        try testing.expectError(error.ResumeConfigMismatch, loadResumeJson(alloc, io, res_file_p, .{
            .checkpoint_dir = ckpt_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_res_dir,
            .scratch_dir = scratch_dir,
            .steps = 2,
            .seq_len = 4,
            .eval_seqs = 2,
        }, scratch_dir, ckpt_fp, 0, corpus_res_hash, 2, 2.625, corpus_res.split.window_count, &eval_reps, &eval_bpws));
    }
    try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_res_dir,
        .scratch_dir = scratch_dir,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .target_bpw = 3.90,
        .target_bpw_set = true,
        .resume_run = true,
        .enforce_min_tokens = false,
    }));

    // Simulated failure during resumed run (verifyRowScaleCount mismatch) must preserve out_dir & qad_resume.json.
    const bad_res_dir = try std.fs.path.join(alloc, &.{ root, "out_c4_res_fail" });
    defer alloc.free(bad_res_dir);
    {
        var sa_f = try m5_model.CalibStore.initFile(alloc, io, sa_p, corpus_res.split.window_count, 4, shell_res.wideDim(), .bf16);
        defer sa_f.deinit();
        var sb_f = try m5_model.CalibStore.initFile(alloc, io, sb_p, corpus_res.split.window_count, 4, shell_res.wideDim(), .bf16);
        defer sb_f.deinit();
        try shell_res.populateInitialStreams(alloc, corpus_res.tokens, 4, &sa_f);
        var ov_f = m5_model.QadOverlay.init(alloc);
        defer ov_f.deinit();
        var ex_f = try m5_model.CheckpointExporter.begin(alloc, io, &shell_res, bad_res_dir);
        var ex_f_active = true;
        errdefer if (ex_f_active) ex_f.deinit();
        var l0_f = try m5_model.LayerLoader.load(&shell_res, 0, &ov_f);
        defer l0_f.deinit();
        var ql0_f = try shell_res.qadLayerStreaming(alloc, &l0_f, &sa_f, &sb_f, .{
            .layerwise = .{ .steps = 2, .val = 1, .target_bpw = 4.0, .lr_scale = 5e-4 },
            .overlay = &ov_f,
            .exporter = &ex_f,
        });
        defer ql0_f.deinit();
        const rep0_f = try ql0_f.run();
        if (!ql0_f.exported) try l0_f.commitPatch(&shell_res, &ov_f, &ex_f);
        const bad_res_file = try std.fs.path.join(alloc, &.{ bad_res_dir, "qad_resume.json" });
        defer alloc.free(bad_res_file);
        try writeResumeJson(alloc, io, bad_res_file, .{
            .checkpoint_dir = ckpt_dir,
            .calibration_corpus = corpus_path,
            .out_dir = bad_res_dir,
            .scratch_dir = scratch_dir,
            .steps = 2,
            .seq_len = 4,
            .eval_seqs = 1,
            .lr_scale = 5e-4,
        }, scratch_dir, ckpt_fp, 0, corpus_res_hash, 2, 2.625, corpus_res.split.window_count, .{
            .completed_blocks = 1,
            .expected_exports = 999, // triggers verifyRowScaleCount failure after block 1
            .updated_row_scales = ex_f.updated_row_scales,
            .updated_cb3_fields = ex_f.updated_cb3_fields,
            .curr_is_b = true,
            .curr_t_is_b = false,
        }, &.{ rep0_f, rep0_f }, &.{ 4.0, 2.75 });
        ex_f.committed = true;
        ex_f_active = false;
        ex_f.deinit();

        // Explicit non-null lr_scale mismatch also fails cleanly before touching out_dir.
        try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
            .checkpoint_dir = ckpt_dir,
            .calibration_corpus = corpus_path,
            .out_dir = bad_res_dir,
            .scratch_dir = scratch_dir,
            .steps = 2,
            .seq_len = 4,
            .eval_seqs = 1,
            .lr_scale = 1e-4,
            .resume_run = true,
            .enforce_min_tokens = false,
        }));
        try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
            .checkpoint_dir = ckpt_dir,
            .calibration_corpus = corpus_path,
            .out_dir = bad_res_dir,
            .scratch_dir = scratch_dir,
            .steps = 2,
            .seq_len = 4,
            .eval_seqs = 1,
            .lr_scale = null,
            .resume_run = true,
            .enforce_min_tokens = false,
        }));

        // Matching lr_scale enters resumed run and fails at verifyRowScaleCount, retaining bad_res_dir.
        try testing.expectError(error.MissingHi2V6Tensor, runQadMistral5(alloc, io, .{
            .checkpoint_dir = ckpt_dir,
            .calibration_corpus = corpus_path,
            .out_dir = bad_res_dir,
            .scratch_dir = scratch_dir,
            .steps = 2,
            .seq_len = 4,
            .eval_seqs = 1,
            .lr_scale = 5e-4,
            .resume_run = true,
            .enforce_min_tokens = false,
        }));
        var preserved_dir = try std.Io.Dir.cwd().openDir(io, bad_res_dir, .{});
        preserved_dir.close(io);
        const preserved_res = try readFileLimited(io, alloc, bad_res_file, 1 << 20);
        defer alloc.free(preserved_res);
        try testing.expect(std.mem.indexOf(u8, preserved_res, "\"completed_blocks\": 1") != null);
    }

    // Re-populate sa/sb for valid matching resume into out_res_dir (since bad_res_dir test overwrote sa/sb streams).
    {
        var sa_ok = try m5_model.CalibStore.initFile(alloc, io, sa_p, corpus_res.split.window_count, 4, shell_res.wideDim(), .bf16);
        defer sa_ok.deinit();
        var sb_ok = try m5_model.CalibStore.initFile(alloc, io, sb_p, corpus_res.split.window_count, 4, shell_res.wideDim(), .bf16);
        defer sb_ok.deinit();
        try shell_res.populateInitialStreams(alloc, corpus_res.tokens, 4, &sa_ok);
        var ov_ok = m5_model.QadOverlay.init(alloc);
        defer ov_ok.deinit();
        var l0_ok = try m5_model.LayerLoader.load(&shell_res, 0, &ov_ok);
        defer l0_ok.deinit();
        var ql0_ok = try shell_res.qadLayerStreaming(alloc, &l0_ok, &sa_ok, &sb_ok, .{
            .layerwise = .{ .steps = 2, .val = 1, .target_bpw = 4.0, .lr_scale = null },
            .overlay = &ov_ok,
        });
        defer ql0_ok.deinit();
        _ = try ql0_ok.run();
    }

    const res_summary = try runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_res_dir,
        .scratch_dir = scratch_dir,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .resume_run = true,
        .enforce_min_tokens = false,
    });
    try testing.expectEqual(@as(usize, 1), res_summary.resumed_from_block);
    try testing.expectEqual(summary.export_result.updated_row_scales, res_summary.export_result.updated_row_scales);

    // Default-scratch (scratch_dir = null) runs must also be resumable via <out_dir>.scratch.
    const out_def_res_dir = try std.fs.path.join(alloc, &.{ root, "out_c4_def_res" });
    defer alloc.free(out_def_res_dir);
    const def_scratch_dir = try std.fmt.allocPrint(alloc, "{s}.scratch", .{out_def_res_dir});
    defer alloc.free(def_scratch_dir);
    try std.Io.Dir.cwd().createDirPath(io, def_scratch_dir);
    {
        const def_sa_p = try std.fs.path.join(alloc, &.{ def_scratch_dir, "qad-mistral5-calib-a.bf16" });
        defer alloc.free(def_sa_p);
        const def_sb_p = try std.fs.path.join(alloc, &.{ def_scratch_dir, "qad-mistral5-calib-b.bf16" });
        defer alloc.free(def_sb_p);
        var def_sa = try m5_model.CalibStore.initFile(alloc, io, def_sa_p, corpus_res.split.window_count, 4, shell_res.wideDim(), .bf16);
        defer def_sa.deinit();
        var def_sb = try m5_model.CalibStore.initFile(alloc, io, def_sb_p, corpus_res.split.window_count, 4, shell_res.wideDim(), .bf16);
        defer def_sb.deinit();
        try shell_res.populateInitialStreams(alloc, corpus_res.tokens, 4, &def_sa);
        var ov_def = m5_model.QadOverlay.init(alloc);
        defer ov_def.deinit();
        var ex_def = try m5_model.CheckpointExporter.begin(alloc, io, &shell_res, out_def_res_dir);
        var ex_def_active = true;
        errdefer if (ex_def_active) ex_def.deinit();
        var l0_def = try m5_model.LayerLoader.load(&shell_res, 0, &ov_def);
        defer l0_def.deinit();
        var ql0_def = try shell_res.qadLayerStreaming(alloc, &l0_def, &def_sa, &def_sb, .{
            .layerwise = .{ .steps = 2, .val = 1, .target_bpw = 4.0, .lr_scale = null },
            .overlay = &ov_def,
            .exporter = &ex_def,
        });
        defer ql0_def.deinit();
        const rep0_def = try ql0_def.run();
        if (!ql0_def.exported) try l0_def.commitPatch(&shell_res, &ov_def, &ex_def);
        const def_res_file = try std.fs.path.join(alloc, &.{ out_def_res_dir, "qad_resume.json" });
        defer alloc.free(def_res_file);
        try writeResumeJson(alloc, io, def_res_file, .{
            .checkpoint_dir = ckpt_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_def_res_dir,
            .scratch_dir = null,
            .steps = 2,
            .seq_len = 4,
            .eval_seqs = 1,
        }, def_scratch_dir, ckpt_fp, 0, corpus_res_hash, 2, 2.625, corpus_res.split.window_count, .{
            .completed_blocks = 1,
            .expected_exports = 2,
            .updated_row_scales = ex_def.updated_row_scales,
            .updated_cb3_fields = ex_def.updated_cb3_fields,
            .curr_is_b = true,
            .curr_t_is_b = false,
        }, &.{ rep0_def, rep0_def }, &.{ 4.0, 2.75 });
        ex_def.committed = true;
        ex_def_active = false;
        ex_def.deinit();
    }
    const def_res_summary = try runQadMistral5(alloc, io, .{
        .checkpoint_dir = ckpt_dir,
        .calibration_corpus = corpus_path,
        .out_dir = out_def_res_dir,
        .scratch_dir = null,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
        .resume_run = true,
        .enforce_min_tokens = false,
    });
    try testing.expectEqual(@as(usize, 1), def_res_summary.resumed_from_block);
    try testing.expectEqual(summary.export_result.updated_row_scales, def_res_summary.export_result.updated_row_scales);
    try testing.expectError(error.FileNotFound, std.Io.Dir.cwd().openDir(io, def_scratch_dir, .{}));

    // In-place modification of source checkpoint files must invalidate resume via checkpoint_fingerprint.
    const out_mut_dir = try std.fs.path.join(alloc, &.{ root, "out_c4_mut" });
    defer alloc.free(out_mut_dir);
    {
        var ex_mut = try m5_model.CheckpointExporter.begin(alloc, io, &shell_res, out_mut_dir);
        var ex_mut_active = true;
        errdefer if (ex_mut_active) ex_mut.deinit();
        const mut_res_file = try std.fs.path.join(alloc, &.{ out_mut_dir, "qad_resume.json" });
        defer alloc.free(mut_res_file);
        try writeResumeJson(alloc, io, mut_res_file, .{
            .checkpoint_dir = ckpt_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_mut_dir,
            .scratch_dir = scratch_dir,
            .steps = 2,
            .seq_len = 4,
            .eval_seqs = 1,
        }, scratch_dir, ckpt_fp, 0, corpus_res_hash, 2, 2.625, corpus_res.split.window_count, .{
            .completed_blocks = 1,
            .expected_exports = 2,
            .updated_row_scales = 0,
            .updated_cb3_fields = 0,
            .curr_is_b = true,
            .curr_t_is_b = false,
        }, &.{ rep0, rep0 }, &.{ 4.0, 2.75 });
        ex_mut.committed = true;
        ex_mut_active = false;
        ex_mut.deinit();

        // Modify config.json in place under ckpt_dir (e.g., extra whitespace) and confirm rejection.
        const altered_cfg = try std.fmt.allocPrint(alloc, "{s}\n", .{cfg_json});
        defer alloc.free(altered_cfg);
        try writeBytesFile(io, cfg_path, altered_cfg);
        try testing.expectError(error.ResumeConfigMismatch, runQadMistral5(alloc, io, .{
            .checkpoint_dir = ckpt_dir,
            .calibration_corpus = corpus_path,
            .out_dir = out_mut_dir,
            .scratch_dir = scratch_dir,
            .steps = 2,
            .seq_len = 4,
            .eval_seqs = 1,
            .resume_run = true,
            .enforce_min_tokens = false,
        }));
    }
}

test "loadResumeJson fails closed when legacy resume file omits training hyperparameters" {
    const alloc = testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.Io.Dir.realPathFileAlloc(tmp.dir, io, ".", alloc);
    defer alloc.free(root);
    const legacy_p = try std.fs.path.join(alloc, &.{ root, "qad_resume.json" });
    defer alloc.free(legacy_p);

    try writeBytesFile(io, legacy_p,
        \\{
        \\  "schema": "qad_mistral5_resume_v1",
        \\  "checkpoint": "ckpt",
        \\  "teacher_dir": "",
        \\  "seq_len": 4,
        \\  "window_count": 2,
        \\  "seed": 0,
        \\  "target_bpw": 2.625,
        \\  "completed_blocks": 0,
        \\  "expected_exports": 0,
        \\  "updated_row_scales": 0,
        \\  "updated_cb3_fields": 0,
        \\  "curr_is_b": false,
        \\  "curr_t_is_b": false,
        \\  "layers": []
        \\}
    );

    var reps: [1]layerwise.LayerReport = undefined;
    var bpws: [1]f64 = undefined;
    try testing.expectError(error.ResumeConfigMismatch, loadResumeJson(alloc, io, legacy_p, .{
        .checkpoint_dir = "ckpt",
        .calibration_corpus = "corp",
        .out_dir = root,
        .steps = 2,
        .seq_len = 4,
        .eval_seqs = 1,
    }, "scratch", 0, 0, 0, 2, 2.625, 2, &reps, &bpws));
}
