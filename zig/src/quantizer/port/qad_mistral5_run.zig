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
    \\  --scratch DIR      disk-backed bf16 calibration scratch directory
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
    max_tokens: usize = 0,
    seed: u64 = 0,
    lr_scale: ?f64 = null,
    lr_cb: f64 = 0.01,
    scratch_dir: ?[]const u8 = null,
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
        } else if (std.mem.eql(u8, name, "scratch") or
            std.mem.eql(u8, name, "scratch-dir") or
            std.mem.eql(u8, name, "scratch_dir"))
        {
            opts.scratch_dir = try optionValue(raw_args, &i, inline_value);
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
    lr_scale: f32,
    split: WindowSplit,
    token_count: usize,
    reports: []const layerwise.LayerReport,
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
    try w.print(",\n  \"steps\": {d},\n", .{opts.steps});
    try w.print("  \"seq_len\": {d},\n", .{opts.seq_len});
    try w.print("  \"eval_seqs\": {d},\n", .{opts.eval_seqs});
    try w.print("  \"seed\": {d},\n", .{opts.seed});
    try w.print("  \"target_bpw\": {d},\n", .{opts.target_bpw});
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
                "\"accepted\": {}, \"skipped_steps\": {d}, \"steps\": {d}, \"optimizer_steps\": {d}, " ++
                "\"has_val\": {}, \"num_sequences\": {d}, \"train_sequences\": {d}, \"val_sequences\": {d}, " ++
                "\"checksum\": {d}, \"initial_checksum\": {d}, \"param_checksum\": {d}, " ++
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
    const lr_scale: f32 = if (opts.lr_scale) |lr|
        @floatCast(lr)
    else
        @floatCast(qad.defaultQadLrV6(opts.target_bpw));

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

    var shell = try m5_model.ModelShell.init(allocator, io, opts.checkpoint_dir, .{});
    defer shell.deinit();
    const block_count = shell.blockCount();
    if (block_count == 0) return error.NoDecoderLayers;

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

    const store_bytes = try m5_model.CalibStore.totalBytesFor(
        corpus.split.window_count,
        opts.seq_len,
        shell.wideDim(),
        .bf16,
    );
    const patch_est = shell.estimateOutputPatchBytes();
    const out_probe = if (std.fs.path.dirname(opts.out_dir)) |p| p else ".";
    const out_free = try m5_model.freeSpaceAtNearestExisting(allocator, out_probe);
    const out_need = std.math.add(u64, patch_est, m5_model.MIN_DISK_SAFETY_BYTES) catch
        return error.DiskSpaceOverflow;
    if (out_free < out_need) return error.InsufficientOutputSpace;

    const scratch_free = try m5_model.freeSpaceAtNearestExisting(allocator, scratch_a);
    const scratch_need = std.math.add(u64, store_bytes * 2 + patch_est, m5_model.MIN_DISK_SAFETY_BYTES) catch
        return error.DiskSpaceOverflow;
    if (scratch_free < scratch_need) return error.InsufficientScratchSpace;

    const scratch_owned = opts.scratch_dir == null;
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);
    defer if (scratch_owned) {
        std.Io.Dir.cwd().deleteDir(io, scratch_dir) catch {};
    };
    defer std.Io.Dir.cwd().deleteFile(io, scratch_a) catch {};
    defer std.Io.Dir.cwd().deleteFile(io, scratch_b) catch {};

    var store_a = try m5_model.CalibStore.initFile(allocator, io, scratch_a, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16);
    defer store_a.deinit();
    var store_b = try m5_model.CalibStore.initFile(allocator, io, scratch_b, corpus.split.window_count, opts.seq_len, shell.wideDim(), .bf16);
    defer store_b.deinit();
    try shell.populateInitialStreams(allocator, corpus.tokens, opts.seq_len, &store_a);

    var overlay = m5_model.QadOverlay.init(allocator);
    defer overlay.deinit();
    var exporter = try m5_model.CheckpointExporter.begin(allocator, io, &shell, opts.out_dir);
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

    const reports = try allocator.alloc(layerwise.LayerReport, block_count);
    defer allocator.free(reports);

    var curr_ptr: *m5_model.CalibStore = &store_a;
    var next_ptr: *m5_model.CalibStore = &store_b;
    var expected_exports: usize = 0;

    for (0..block_count) |bi| {
        const block_t0 = std.Io.Timestamp.now(io, .awake).nanoseconds;
        var loader = try m5_model.LayerLoader.load(&shell, bi, &overlay);
        defer loader.deinit();
        expected_exports += loader.exportEntryCount();

        var layer_lw_cfg = lw_cfg;
        layer_lw_cfg.target_bpw = loader.effectiveCodeBpw() catch opts.target_bpw;
        const next_opt: ?*m5_model.CalibStore = if (bi + 1 < block_count) next_ptr else null;

        var ql = try shell.qadLayerStreaming(allocator, &loader, curr_ptr, next_opt, .{
            .layerwise = layer_lw_cfg,
            .overlay = &overlay,
            .exporter = &exporter,
        });
        defer ql.deinit();

        reports[bi] = try ql.run();
        if (!ql.exported) {
            try loader.commitPatch(&shell, &overlay, &exporter);
        }

        const block_elapsed_s = @as(f64, @floatFromInt(std.Io.Timestamp.now(io, .awake).nanoseconds - block_t0)) / 1_000_000_000.0;
        const eval_s = @as(f64, @floatFromInt(ql.eval_ns)) / 1_000_000_000.0;
        const train_s = @as(f64, @floatFromInt(ql.train_ns)) / 1_000_000_000.0;
        const prop_s = @as(f64, @floatFromInt(ql.prop_ns)) / 1_000_000_000.0;
        std.debug.print(
            "qad-mistral5: block {d}/{d} base_mse={e:.4} post_mse={e:.4} accepted={} skipped={d} eval={d:.1}s train={d:.1}s prop={d:.1}s total={d:.1}s\n",
            .{ bi + 1, block_count, reports[bi].base_val_mse, reports[bi].post_val_mse, reports[bi].accepted, reports[bi].skipped_steps, eval_s, train_s, prop_s, block_elapsed_s },
        );

        const tmp_s = curr_ptr;
        curr_ptr = next_ptr;
        next_ptr = tmp_s;
    }

    try exporter.verifyRowScaleCount(expected_exports);
    const exp = try exporter.finish();

    const default_report = try std.fs.path.join(allocator, &.{ opts.out_dir, "qad.json" });
    defer allocator.free(default_report);
    try writeReportJson(allocator, io, default_report, opts, lr_scale, corpus.split, token_count, reports, exp);
    if (opts.report_path) |report_path| {
        if (!std.mem.eql(u8, report_path, default_report)) {
            try writeReportJson(allocator, io, report_path, opts, lr_scale, corpus.split, token_count, reports, exp);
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
        .lr_scale = lr_scale,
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
