// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Full-model canonical unified `--format hi4` CLI exporter.
//!
//! Wires together:
//! - Fail-closed `calib_manifest` bundle verification (when `--manifest-sha256`
//!   is supplied) and SHA-256 binding against the exact tokenized corpus bytes.
//! - Trusted exporter-side real-text activation extraction via
//!   `lfm3_activation_feed` on strictly disjoint train/val token splits.
//! - Mandatory preservation of `embed_tokens`, norms, `conv.conv`, attention
//!   gates (`self_attn.gate_proj` / `g_proj`), vision tower tensors (`vision`,
//!   `visual`, `mmproj`, `vis.*`, `vit`), and MTP/speculator tensors (`mtp.*`).
//! - `hi4.quantizeMatrixHi4V2` (Tier-A encoder: `midrise16`, `APEX4` `g in {32,128}`,
//!   `had_block in {32,64,128}`, `K_out`, `SignRot`, `Qronos/GPTAQ`, `CDQuant`,
//!   `use_asym_zp`, damping).
//! - Joint weight-scale QAD optimization via `hi4_act_qad.optimizeJointQadHi4V2`
//!   (with `optimize_act_params = false` so validation scores strictly evaluate
//!   the persisted `s2` E4M3 scales with runtime dynamic `sa_mult=1, zp_bias=0`),
//!   recording `export_qad_passed = true` when verified on-disk corpus
//!   provenance, token floor, disjoint extraction, distinct finite payload
//!   SHA-256s, and `steps_run > 0` all hold. `qad_verified` remains `false`
//!   (reserved strictly for the production layer-wise runner `qad-dsv41`).
//! - Complete emission of `config.json` (`quantization_config`),
//!   `model.safetensors.index.json` (both single-file and sharded), and
//!   `hi4_report.json`.

const std = @import("std");
const sfp = @import("safetensors_portable");
const port = @import("port_mod");
const hi4 = port.hi4;
const hi4_calib = port.hi4_calib;
const hi4_act_qad = port.hi4_act_qad;
const calib_manifest = port.calib_manifest;
const port_pipeline = port.pipeline;
const lfm3_feed = @import("lfm3_activation_feed");

pub const HI4_REPORT_FILENAME: []const u8 = "hi4_report.json";
pub const HI4_V2_REPORT_FILENAME: []const u8 = HI4_REPORT_FILENAME;
pub const HI4_V2_DEFAULT_QAD_STEPS: usize = 16;
pub const HI4_V2_DEFAULT_CD_PASSES: u8 = 2;
pub const HI4_V2_DEFAULT_MAX_QAD_TRAIN_ROWS: usize = 256;
pub const HI4_V2_DEFAULT_MAX_QAD_VAL_ROWS: usize = 64;

pub const Hi4V2ExportOptions = struct {
    allow_nonproduction: bool = false,
    calib_path: ?[]const u8 = null,
    manifest_sha256: ?[]const u8 = null,
    midrise16: bool = true,
    group_size: usize = hi4.HI4_GROUP,
    had_block: usize = hi4.HI4_ROT,
    /// When null, uses `hi4.recommendedKOutForLayer(name)` (`16` for `down_proj`/`fc2`/`w2`, `8` otherwise).
    k_out: ?u16 = null,
    use_asym_zp: bool = false,
    signrot: bool = true,
    qronos: bool = true,
    cd_passes: u8 = HI4_V2_DEFAULT_CD_PASSES,
    damp: f64 = hi4.HI4_V1_DEFAULT_DENSE_DAMP,
    block_damp: f64 = 1.0,
    qad: bool = true,
    qad_steps: usize = HI4_V2_DEFAULT_QAD_STEPS,
    max_qad_train_rows: usize = HI4_V2_DEFAULT_MAX_QAD_TRAIN_ROWS,
    max_qad_val_rows: usize = HI4_V2_DEFAULT_MAX_QAD_VAL_ROWS,
    shard_bytes: ?usize = null,
    is_moe: bool = false,
};

pub fn isValidKOut(k_out: u16) bool {
    return k_out == 0 or k_out == 4 or k_out == 8 or k_out == 16;
}

pub fn validateHi4V2Options(opts: *const Hi4V2ExportOptions) !void {
    if (!opts.midrise16) return error.UnsupportedHi4Config;
    if (!hi4.groupSupportedV2(opts.group_size)) return error.InvalidHi4Group;
    if (!hi4.hadBlockSupported(opts.had_block)) return error.InvalidHi4HadBlock;
    if (opts.k_out) |k| {
        if (!isValidKOut(k)) return error.InvalidHi4KOut;
    }
    if (opts.cd_passes > hi4.HI4_V2_MAX_CD_PASSES) return error.InvalidHi4CdPasses;
    if (!std.math.isFinite(opts.damp) or !(opts.damp > 0.0)) return error.InvalidHi4Damp;
    if (!std.math.isFinite(opts.block_damp) or !(opts.block_damp > 0.0)) return error.InvalidHi4Damp;
    if (opts.qad_steps == 0 and !opts.allow_nonproduction) return error.ZeroQadSteps;
    if (!opts.qad and !opts.allow_nonproduction) return error.ProductionQadOptionRequiresAllowNonproduction;
    if (opts.max_qad_train_rows == 0 or opts.max_qad_val_rows == 0) return error.InvalidHi4QadRows;
}

// ---------------------------------------------------------------------------
// Preservation rules (mandatory FP16/BF16/F32 preservation)
// ---------------------------------------------------------------------------

pub const PreservationKind = enum {
    none,
    embed,
    norm,
    conv_kernel,
    attn_gate,
    vision,
    mtp,
    other_fp,
};

fn hasDottedSegment(name: []const u8, seg: []const u8) bool {
    var start: usize = 0;
    while (start < name.len) {
        const pos = std.mem.indexOfPos(u8, name, start, seg) orelse return false;
        const prev_ok = (pos == 0) or (name[pos - 1] == '.');
        const end = pos + seg.len;
        const next_ok = (end == name.len) or (name[end] == '.');
        if (prev_ok and next_ok) return true;
        start = pos + 1;
    }
    return false;
}

fn isVisionTensorName(name: []const u8) bool {
    const substrs = [_][]const u8{
        "vision_tower",
        "vision_model",
        "vision_proj",
        "vision.",
        ".vision.",
        "vision_",
        "_vision",
        "visual",
        "mmproj",
        "vit.",
        ".vit.",
    };
    for (substrs) |needle| {
        if (std.mem.indexOf(u8, name, needle) != null) return true;
    }
    if (hasDottedSegment(name, "vis") or hasDottedSegment(name, "vision") or hasDottedSegment(name, "vit")) {
        return true;
    }
    return false;
}

fn isMtpTensorName(name: []const u8) bool {
    if (hasDottedSegment(name, "mtp") or hasDottedSegment(name, "speculator")) return true;
    if (std.mem.indexOf(u8, name, "mtp_") != null) return true;
    if (std.mem.indexOf(u8, name, "_mtp.") != null) return true;
    return false;
}

/// Identifies attention gating projections (e.g. `LFM3` `use_attention_gate=True`:
/// `self_attn.gate_proj`, `self_attn.g_proj`, `attn.gate_proj`, `attn.g_proj`).
/// Does NOT match MLP SwiGLU gates (`mlp.gate_proj`, `experts.*.gate_proj`).
fn isAttnGateTensorName(name: []const u8) bool {
    const patterns = [_][]const u8{
        "self_attn.gate_proj",
        "self_attn.g_proj",
        "attn.gate_proj",
        "attn.g_proj",
        "attention.gate_proj",
        "attention.g_proj",
    };
    for (patterns) |pat| {
        const pos = std.mem.indexOf(u8, name, pat) orelse continue;
        const prev_ok = (pos == 0) or (name[pos - 1] == '.');
        const end = pos + pat.len;
        const next_ok = (end == name.len) or (name[end] == '.');
        if (prev_ok and next_ok) return true;
    }
    return false;
}

pub fn classifyPreservedTensor(name: []const u8) PreservationKind {
    if (isVisionTensorName(name)) return .vision;
    if (isMtpTensorName(name)) return .mtp;
    if (isAttnGateTensorName(name)) return .attn_gate;
    if (std.mem.indexOf(u8, name, "conv.conv") != null) return .conv_kernel;
    if (std.mem.indexOf(u8, name, "embed_tokens") != null or
        std.mem.indexOf(u8, name, "word_embeddings") != null or
        std.mem.eql(u8, name, "wte") or
        std.mem.startsWith(u8, name, "wte."))
    {
        return .embed;
    }
    if (std.mem.indexOf(u8, name, "norm") != null) return .norm;
    if (hi4.shouldPreserveFpHi4V2(name)) return .other_fp;
    return .none;
}

pub fn shouldPreserveForHi4V2(name: []const u8) bool {
    return classifyPreservedTensor(name) != .none;
}

// ---------------------------------------------------------------------------
// Disjoint real-text train/val activation extraction (trusted exporter side)
// ---------------------------------------------------------------------------

const SplitPhase = enum { train, val };

const SplitLayerAccum = struct {
    cols: usize,
    hessian: hi4_calib.LayerHessian,
    train_rows: std.ArrayList(f32) = .empty,
    train_row_count: usize = 0,
    train_total_rows: usize = 0,
    val_rows: std.ArrayList(f32) = .empty,
    val_row_count: usize = 0,
    val_total_rows: usize = 0,

    fn deinit(self: *SplitLayerAccum, allocator: std.mem.Allocator) void {
        self.hessian.deinit();
        self.train_rows.deinit(allocator);
        self.val_rows.deinit(allocator);
        self.* = undefined;
    }
};

pub const DualSplitCollector = struct {
    allocator: std.mem.Allocator,
    max_train_rows: usize,
    max_val_rows: usize,
    phase: SplitPhase = .train,
    expected: std.StringHashMapUnmanaged(usize) = .empty,
    accum: std.StringHashMapUnmanaged(SplitLayerAccum) = .empty,

    pub fn init(
        allocator: std.mem.Allocator,
        max_train_rows: usize,
        max_val_rows: usize,
    ) DualSplitCollector {
        return .{
            .allocator = allocator,
            .max_train_rows = max_train_rows,
            .max_val_rows = max_val_rows,
        };
    }

    pub fn deinit(self: *DualSplitCollector) void {
        var eit = self.expected.iterator();
        while (eit.next()) |e| self.allocator.free(e.key_ptr.*);
        self.expected.deinit(self.allocator);
        var ait = self.accum.iterator();
        while (ait.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            e.value_ptr.deinit(self.allocator);
        }
        self.accum.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn expectLayer(self: *DualSplitCollector, name_or_key: []const u8, cols: usize) !void {
        if (cols == 0) return error.InvalidActivationWidth;
        const key = lfm3_feed.canonicalLayerKey(name_or_key);
        if (key.len == 0) return error.InvalidLayerName;
        if (self.expected.get(key)) |existing| {
            if (existing != cols) return error.Hi4ActivationWidthMismatch;
            return;
        }
        const key_dup = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(key_dup);
        try self.expected.put(self.allocator, key_dup, cols);
    }

    pub fn expectedCount(self: *const DualSplitCollector) usize {
        return self.expected.count();
    }

    pub fn setPhase(self: *DualSplitCollector, phase: SplitPhase) void {
        self.phase = phase;
    }

    pub fn handler(self: *DualSplitCollector) lfm3_feed.ActivationHandler {
        return .{ .ctx = @ptrCast(self), .func = &onActivationCb };
    }

    fn onActivationCb(
        ctx: *anyopaque,
        layer_key: []const u8,
        cols: usize,
        rows: usize,
        data: []const f32,
    ) anyerror!void {
        const self: *DualSplitCollector = @ptrCast(@alignCast(ctx));
        return self.observe(layer_key, cols, rows, data);
    }

    pub fn observe(
        self: *DualSplitCollector,
        layer_key: []const u8,
        cols: usize,
        rows: usize,
        data: []const f32,
    ) !void {
        const expected_cols = self.expected.get(layer_key) orelse return;
        if (expected_cols != cols) return error.Hi4ActivationWidthMismatch;
        if (rows == 0) return error.EmptyCalibrationActivations;
        const need = std.math.mul(usize, rows, cols) catch return error.InvalidActivationShape;
        if (data.len != need) return error.InvalidActivationShape;
        for (data) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteCalibrationActivations;
        }

        const entry: *SplitLayerAccum = if (self.accum.getPtr(layer_key)) |e|
            e
        else blk: {
            const key_dup = try self.allocator.dupe(u8, layer_key);
            errdefer self.allocator.free(key_dup);
            const h = try hi4_calib.LayerHessian.init(self.allocator, cols);
            try self.accum.put(self.allocator, key_dup, .{
                .cols = cols,
                .hessian = h,
            });
            break :blk self.accum.getPtr(layer_key).?;
        };

        switch (self.phase) {
            .train => {
                try entry.hessian.accumulate(data, rows);
                if (entry.train_row_count < self.max_train_rows) {
                    const take = @min(self.max_train_rows - entry.train_row_count, rows);
                    try entry.train_rows.appendSlice(self.allocator, data[0 .. take * cols]);
                    entry.train_row_count += take;
                }
                entry.train_total_rows += rows;
            },
            .val => {
                if (entry.val_row_count < self.max_val_rows) {
                    const take = @min(self.max_val_rows - entry.val_row_count, rows);
                    try entry.val_rows.appendSlice(self.allocator, data[0 .. take * cols]);
                    entry.val_row_count += take;
                }
                entry.val_total_rows += rows;
            },
        }
    }

    pub fn validate(self: *const DualSplitCollector, require_val: bool) !void {
        var it = self.expected.iterator();
        while (it.next()) |e| {
            const key = e.key_ptr.*;
            const acc = self.accum.getPtr(key) orelse return error.Hi4MissingLayerActivation;
            if (acc.cols != e.value_ptr.*) return error.Hi4ActivationWidthMismatch;
            if (acc.train_total_rows == 0 or acc.train_row_count == 0) {
                return error.EmptyCalibrationActivations;
            }
            if (require_val and (acc.val_total_rows == 0 or acc.val_row_count == 0)) {
                return error.EmptyValidationActivations;
            }
        }
    }

    pub fn liveAccumCount(self: *const DualSplitCollector) usize {
        return self.accum.count();
    }

    pub fn releaseLayer(self: *DualSplitCollector, name_or_key: []const u8) void {
        const key = lfm3_feed.canonicalLayerKey(name_or_key);
        if (self.accum.fetchRemove(key)) |kv| {
            var val = kv.value;
            val.deinit(self.allocator);
            self.allocator.free(kv.key);
        }
    }

    pub fn get(self: *const DualSplitCollector, name_or_key: []const u8) !*const SplitLayerAccum {
        const key = lfm3_feed.canonicalLayerKey(name_or_key);
        return self.accum.getPtr(key) orelse error.Hi4MissingLayerActivation;
    }
};

/// Upper bound on live `f64` input Hessians held simultaneously during
/// `quantizeModelHi4V2` (keeps peak Hessian RAM <= ~512 MiB on 24L LFM3-1.7B
/// instead of ~10.5 GiB across all `7680x7680` `w2` matrices).
pub const HI4_MAX_LIVE_HESSIAN_BYTES: usize = 512 * 1024 * 1024;

const HessianBatchRange = struct {
    start: usize,
    end: usize,
};

fn planHessianBatches(
    allocator: std.mem.Allocator,
    hessian_bytes: []const usize,
    max_live_bytes: usize,
) ![]HessianBatchRange {
    var ranges = std.ArrayList(HessianBatchRange).empty;
    errdefer ranges.deinit(allocator);
    var i: usize = 0;
    while (i < hessian_bytes.len) {
        const start = i;
        var sum: usize = 0;
        while (i < hessian_bytes.len) : (i += 1) {
            const b = hessian_bytes[i];
            if (i > start and sum > max_live_bytes -| b) break;
            sum +|= b;
        }
        try ranges.append(allocator, .{ .start = start, .end = i });
    }
    return ranges.toOwnedSlice(allocator);
}

// ---------------------------------------------------------------------------
// Helpers: reading weights, corpus checks, metadata/index/report JSON
// ---------------------------------------------------------------------------

fn readTensorF32(
    allocator: std.mem.Allocator,
    sf: *const sfp.SafetensorsFile,
    meta: *const sfp.TensorMeta,
    n: usize,
) ![]f32 {
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    const bytes = sf.data(meta);
    switch (meta.dtype) {
        .f32 => {
            if (bytes.len != n * 4) return error.InvalidTensorSize;
            for (0..n) |i| {
                const bits = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
                out[i] = @bitCast(bits);
            }
        },
        .f16 => {
            if (bytes.len != n * 2) return error.InvalidTensorSize;
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
                out[i] = @floatCast(@as(f16, @bitCast(bits)));
            }
        },
        .bf16 => {
            if (bytes.len != n * 2) return error.InvalidTensorSize;
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
                out[i] = @bitCast(@as(u32, bits) << 16);
            }
        },
        else => return error.UnsupportedDType,
    }
    return out;
}

fn pathEndsWithIgnoreCase(path: []const u8, suffix: []const u8) bool {
    if (path.len < suffix.len) return false;
    return std.ascii.eqlIgnoreCase(path[path.len - suffix.len ..], suffix);
}

fn isCorpusTextPath(path: []const u8) bool {
    return pathEndsWithIgnoreCase(path, ".txt") or
        pathEndsWithIgnoreCase(path, ".jsonl") or
        pathEndsWithIgnoreCase(path, ".json");
}

fn writeFileBytes(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{ .truncate = true })
    else
        try std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

fn shardOutputDir(allocator: std.mem.Allocator, out_path: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, out_path, ".safetensors")) {
        const parent = std.fs.path.dirname(out_path) orelse ".";
        return allocator.dupe(u8, if (parent.len == 0) "." else parent);
    }
    return allocator.dupe(u8, out_path);
}

fn hi4ActQadFields(
    allocator: std.mem.Allocator,
    fields: []const hi4.TensorField,
) ![]hi4_act_qad.TensorField {
    const out = try allocator.alloc(hi4_act_qad.TensorField, fields.len);
    errdefer allocator.free(out);
    for (fields, 0..) |field, i| {
        const dtype = try hi4_act_qad.FieldDType.fromSafetensorsName(
            field.dtype.safetensorsName(),
        );
        out[i] = .{
            .name = field.name,
            .dtype = dtype,
            .shape = field.shape,
            .data = field.data,
        };
    }
    return out;
}

fn boolStr(v: bool) []const u8 {
    return if (v) "true" else "false";
}

fn sha256SliceHex(bytes: []const u8) [64]u8 {
    return hi4_act_qad.sha256Hex(bytes);
}

fn writeSingleFileIndexJson(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_st_path: []const u8,
    fields: []const hi4_act_qad.TensorField,
    metadata: []const hi4_act_qad.SafetensorsMetadataEntry,
) !void {
    const out_dir = std.fs.path.dirname(out_st_path) orelse ".";
    const dir_use = if (out_dir.len == 0) "." else out_dir;
    const shard_name = std.fs.path.basename(out_st_path);

    var total_size: u64 = 0;
    for (fields) |f| {
        total_size = std.math.add(u64, total_size, @intCast(f.data.len)) catch return error.TotalSizeOverflow;
    }

    const order = try allocator.alloc(usize, fields.len);
    defer allocator.free(order);
    for (order, 0..) |*o, i| o.* = i;
    const SortCtx = struct {
        fields: []const hi4_act_qad.TensorField,
        fn less(ctx: @This(), a: usize, b: usize) bool {
            return std.mem.order(u8, ctx.fields[a].name, ctx.fields[b].name) == .lt;
        }
    };
    std.mem.sort(usize, order, SortCtx{ .fields = fields }, SortCtx.less);

    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var w: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };
    try w.beginObject();
    try w.objectField("metadata");
    try w.beginObject();
    try w.objectField("total_size");
    try w.write(total_size);
    for (metadata) |entry| {
        if (std.mem.eql(u8, entry.key, "total_size")) continue;
        try w.objectField(entry.key);
        try w.write(entry.value);
    }
    try w.endObject();
    try w.objectField("weight_map");
    try w.beginObject();
    for (order) |idx| {
        try w.objectField(fields[idx].name);
        try w.write(shard_name);
    }
    try w.endObject();
    try w.endObject();
    try out.writer.writeByte('\n');

    const index_path = try std.fs.path.join(allocator, &.{ dir_use, "model.safetensors.index.json" });
    defer allocator.free(index_path);
    try writeFileBytes(io, index_path, out.written());
}

const LayerReportStat = struct {
    name: []const u8,
    rows: usize,
    cols: usize,
    group_size: usize,
    k_out: u16,
    samples: usize,
    trace: f64,
    mean_diag: f64,
    frobenius: f64,
    used_dense_h: bool,
    used_qronos_a4: bool,
    n_dead_cols: usize,
    sqnr_db: ?f64,
    qad_steps_run: usize,
    qad_steps_accepted: usize,
    val_mse_before: ?f64,
    val_mse_after: ?f64,
    qad_sqnr_before_db: ?f64,
    qad_sqnr_after_db: ?f64,
    train_payload_sha256: ?[64]u8,
    val_payload_sha256: ?[64]u8,
};

const PreservedCounts = struct {
    total: usize = 0,
    embed: usize = 0,
    norm: usize = 0,
    conv_kernel: usize = 0,
    attn_gate: usize = 0,
    vision: usize = 0,
    mtp: usize = 0,
    other_fp: usize = 0,

    fn record(self: *PreservedCounts, kind: PreservationKind) void {
        self.total += 1;
        switch (kind) {
            .embed => self.embed += 1,
            .norm => self.norm += 1,
            .conv_kernel => self.conv_kernel += 1,
            .attn_gate => self.attn_gate += 1,
            .vision => self.vision += 1,
            .mtp => self.mtp += 1,
            .other_fp, .none => self.other_fp += 1,
        }
    }
};

pub fn buildHessianBlocks(
    allocator: std.mem.Allocator,
    mean_h: []const f64,
    cols: usize,
    had_block: usize,
) ![]f64 {
    const n_blk = cols / had_block;
    const bb = had_block * had_block;
    const out = try allocator.alloc(f64, n_blk * bb);
    for (0..n_blk) |bi| {
        const off = bi * had_block;
        for (0..had_block) |i| {
            for (0..had_block) |j| {
                out[bi * bb + i * had_block + j] = mean_h[(off + i) * cols + (off + j)];
            }
        }
    }
    return out;
}

pub fn prepareRotatedQronosActivations(
    allocator: std.mem.Allocator,
    x_raw: []const f32,
    n_rows: usize,
    cols: usize,
    group_size: usize,
    had_block: usize,
    rot_signs: []const i8,
    use_asym_zp: bool,
) !struct { x_fp: []f32, x_q: []f32 } {
    const x_fp = try allocator.dupe(f32, x_raw);
    errdefer allocator.free(x_fp);
    try hi4_act_qad.rotateActivationHadInPlace(x_fp, n_rows, cols, had_block, rot_signs);

    const x_q = try allocator.alloc(f32, x_fp.len);
    errdefer allocator.free(x_q);
    if (use_asym_zp) {
        var aq = try hi4_act_qad.quantizeActivationsHi4(allocator, x_fp, n_rows, cols, group_size, true);
        defer aq.deinit();
        try hi4_act_qad.dequantizeActivationsHi4Into(aq.q, aq.sa, aq.zp, n_rows, cols, group_size, x_q);
    } else {
        var sq = try hi4_act_qad.quantizeActivationsSym15(allocator, x_fp, n_rows, cols, group_size, true);
        defer sq.deinit();
        const ng = cols / group_size;
        for (0..n_rows) |r| {
            for (0..ng) |g| {
                const sa = sq.sa[r * ng + g];
                const base = r * cols + g * group_size;
                for (0..group_size) |j| {
                    x_q[base + j] = @as(f32, @floatFromInt(sq.q[base + j])) * sa;
                }
            }
        }
    }
    return .{ .x_fp = x_fp, .x_q = x_q };
}

fn rotateMainWeightForQad(
    allocator: std.mem.Allocator,
    w_raw: []const f32,
    rows: usize,
    cols: usize,
    had_block: usize,
    rot_signs: []const i8,
    esc_cols: []const i32,
) ![]f32 {
    const w_rot = try allocator.dupe(f32, w_raw);
    errdefer allocator.free(w_rot);
    for (esc_cols) |c_raw| {
        const c: usize = @intCast(c_raw);
        for (0..rows) |r| w_rot[r * cols + c] = 0.0;
    }
    try hi4_act_qad.rotateActivationHadInPlace(w_rot, rows, cols, had_block, rot_signs);
    return w_rot;
}

fn isMoeConfigObject(obj: std.json.ObjectMap) bool {
    const count_fields = [_][]const u8{
        "num_local_experts",
        "num_experts",
        "n_routed_experts",
    };
    for (count_fields) |field| {
        if (obj.get(field)) |v| {
            if (v == .integer and v.integer > 1) return true;
        }
    }
    if (obj.get("moe_intermediate_size")) |v| {
        if (v == .integer and v.integer > 0) return true;
    }
    return false;
}

pub fn detectIsMoeFromConfigJson(allocator: std.mem.Allocator, config_json: []const u8) bool {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, config_json, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    if (isMoeConfigObject(parsed.value.object)) return true;
    if (parsed.value.object.get("text_config")) |tc| {
        if (tc == .object and isMoeConfigObject(tc.object)) return true;
    }
    return false;
}

fn detectIsMoeFromTensors(sf: *const sfp.SafetensorsFile) bool {
    for (sf.tensors) |*meta| {
        if (std.mem.indexOf(u8, meta.name, ".experts.") != null or
            std.mem.indexOf(u8, meta.name, ".block_sparse_moe.") != null)
        {
            return true;
        }
    }
    return false;
}

fn writeQuantConfigJson(
    allocator: std.mem.Allocator,
    w: *std.json.Stringify,
    opts: *const Hi4V2ExportOptions,
    actual_bpw: f64,
    corpus_sha: []const u8,
    manifest_sha: []const u8,
    bundle_id: []const u8,
    prov_real_text_only: ?bool,
    prov_synthetic_tokens: ?u64,
    token_count: usize,
    train_tokens: usize,
    val_tokens: usize,
    export_qad_passed: bool,
    preserved: PreservedCounts,
    stats: []const LayerReportStat,
) !void {
    _ = allocator;
    const act_quant: []const u8 = if (opts.use_asym_zp)
        hi4_act_qad.HI4_ACTIVATION_QUANT_ASYM_INT4
    else
        hi4_act_qad.HI4_ACTIVATION_QUANT_SYM15_INT4;
    const k_out_default: u16 = opts.k_out orelse hi4.HI4_V1_DEFAULT_K_OUT;

    try w.beginObject();
    try w.objectField("quant_method");
    try w.write(hi4.HI4_QUANT_METHOD);
    try w.objectField("version");
    try w.write(hi4.HI4_VERSION);
    try w.objectField("midrise16");
    try w.write(opts.midrise16);
    try w.objectField("group_size");
    try w.write(opts.group_size);
    try w.objectField("activation_group_size");
    try w.write(opts.group_size);
    try w.objectField("activation_quant");
    try w.write(act_quant);
    try w.objectField("activation_qad");
    try w.write(opts.qad and opts.qad_steps > 0);
    try w.objectField("rotation");
    try w.write(hi4.HI4_ROTATION);
    try w.objectField("had_block");
    try w.write(opts.had_block);
    try w.objectField("k_out");
    try w.write(k_out_default);
    try w.objectField("use_asym_zp");
    try w.write(opts.use_asym_zp);
    try w.objectField("signrot");
    try w.write(opts.signrot);
    try w.objectField("qronos");
    try w.write(opts.qronos);
    try w.objectField("cd_passes");
    try w.write(opts.cd_passes);
    try w.objectField("damp");
    try w.write(opts.damp);
    try w.objectField("block_damp");
    try w.write(opts.block_damp);
    try w.objectField("qad_steps");
    try w.write(opts.qad_steps);
    try w.objectField("qad");
    try w.write(opts.qad);
    try w.objectField("export_qad_passed");
    try w.write(export_qad_passed);
    try w.objectField("qad_verified");
    try w.write(false);
    try w.objectField("requires_joint_qad");
    try w.write(true);
    try w.objectField("calibrated");
    try w.write(true);
    try w.objectField("gptq");
    try w.write(true);
    try w.objectField("act_order");
    try w.write(false);
    try w.objectField("act_order_gptq");
    try w.write(false);
    try w.objectField("escapes");
    try w.beginObject();
    try w.objectField("row_frac");
    try w.write(@as(f64, 0.0));
    try w.objectField("col_frac");
    try w.write(@as(f64, 0.0));
    try w.endObject();
    try w.objectField("bpw");
    try w.write(hi4_act_qad.roundToPlaces(actual_bpw, 4));
    try w.objectField("corpus_hash");
    try w.write(corpus_sha);
    try w.objectField("corpus_sha256");
    try w.write(corpus_sha);
    try w.objectField("manifest_sha256");
    try w.write(manifest_sha);
    try w.objectField("bundle_id");
    try w.write(bundle_id);
    if (prov_real_text_only) |rto| {
        try w.objectField("real_text_only");
        try w.write(rto);
    }
    if (prov_synthetic_tokens) |st| {
        try w.objectField("synthetic_tokens");
        try w.write(st);
    }
    try w.objectField("token_count");
    try w.write(token_count);
    try w.objectField("train_tokens");
    try w.write(train_tokens);
    try w.objectField("val_tokens");
    try w.write(val_tokens);
    try w.objectField("preserved_tensors");
    try w.write(preserved.total);
    try w.objectField("preserved_vision_tensors");
    try w.write(preserved.vision);
    try w.objectField("preserved_mtp_tensors");
    try w.write(preserved.mtp);
    try w.objectField("preserved_gate_proj_tensors");
    try w.write(preserved.attn_gate);
    try w.objectField("hessian_stats");
    try w.beginArray();
    for (stats) |s| {
        try w.beginObject();
        try w.objectField("name");
        try w.write(s.name);
        try w.objectField("samples");
        try w.write(s.samples);
        try w.objectField("cols");
        try w.write(s.cols);
        try w.objectField("trace");
        try w.write(s.trace);
        try w.objectField("mean_diag");
        try w.write(s.mean_diag);
        try w.objectField("frobenius");
        try w.write(s.frobenius);
        try w.objectField("damped_cholesky");
        try w.write(true);
        try w.endObject();
    }
    try w.endArray();
    try w.endObject();
}

fn writeMergedConfigJson(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_cfg: []const u8,
    out_cfg: []const u8,
    qcfg_json: []const u8,
) !void {
    const cfg_data = try std.Io.Dir.cwd().readFileAlloc(io, src_cfg, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(cfg_data);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, cfg_data, .{}) catch
        return error.InvalidConfigJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;
    var qparsed = try std.json.parseFromSlice(std.json.Value, allocator, qcfg_json, .{});
    defer qparsed.deinit();
    try parsed.value.object.put(allocator, "quantization_config", qparsed.value);
    const body = try std.json.Stringify.valueAlloc(allocator, parsed.value, .{ .whitespace = .indent_2 });
    defer allocator.free(body);
    const out = try allocator.alloc(u8, body.len + 1);
    defer allocator.free(out);
    @memcpy(out[0..body.len], body);
    out[body.len] = '\n';
    try writeFileBytes(io, out_cfg, out);
}

fn writeV2ReportJson(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_cfg: []const u8,
    opts: *const Hi4V2ExportOptions,
    nq: usize,
    preserved: PreservedCounts,
    weights: u64,
    qbytes: u64,
    elapsed_s: f64,
    corpus_sha: []const u8,
    manifest_sha: []const u8,
    bundle_id: []const u8,
    prov_real_text_only: ?bool,
    prov_synthetic_tokens: ?u64,
    token_count: usize,
    train_tokens: usize,
    val_tokens: usize,
    export_qad_passed: bool,
    stats: []const LayerReportStat,
) ![]u8 {
    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var w: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };

    var min_sqnr: ?f64 = null;
    for (stats) |s| {
        if (s.sqnr_db) |db| {
            if (min_sqnr == null or db < min_sqnr.?) min_sqnr = db;
        }
    }
    const act_quant: []const u8 = if (opts.use_asym_zp)
        hi4_act_qad.HI4_ACTIVATION_QUANT_ASYM_INT4
    else
        hi4_act_qad.HI4_ACTIVATION_QUANT_SYM15_INT4;
    const k_out_default: u16 = opts.k_out orelse hi4.HI4_V1_DEFAULT_K_OUT;

    try w.beginObject();
    try w.objectField("quant_method");
    try w.write(hi4.HI4_QUANT_METHOD);
    try w.objectField("version");
    try w.write(hi4.HI4_VERSION);
    try w.objectField("midrise16");
    try w.write(opts.midrise16);
    try w.objectField("group_size");
    try w.write(opts.group_size);
    try w.objectField("had_block");
    try w.write(opts.had_block);
    try w.objectField("k_out");
    try w.write(k_out_default);
    try w.objectField("use_asym_zp");
    try w.write(opts.use_asym_zp);
    try w.objectField("signrot");
    try w.write(opts.signrot);
    try w.objectField("qronos");
    try w.write(opts.qronos);
    try w.objectField("cd_passes");
    try w.write(opts.cd_passes);
    try w.objectField("damp");
    try w.write(opts.damp);
    try w.objectField("block_damp");
    try w.write(opts.block_damp);
    try w.objectField("activation_quant");
    try w.write(act_quant);
    try w.objectField("qad");
    try w.write(opts.qad);
    try w.objectField("qad_steps");
    try w.write(opts.qad_steps);
    try w.objectField("export_qad_passed");
    try w.write(export_qad_passed);
    try w.objectField("qad_verified");
    try w.write(false);
    try w.objectField("requires_joint_qad");
    try w.write(true);
    try w.objectField("trusted_exporter_extraction");
    try w.write(true);
    try w.objectField("quantized_layers");
    try w.write(nq);
    try w.objectField("non_quant_tensors");
    try w.write(preserved.total);
    try w.objectField("preserved_counts");
    try w.beginObject();
    try w.objectField("total");
    try w.write(preserved.total);
    try w.objectField("embed");
    try w.write(preserved.embed);
    try w.objectField("norm");
    try w.write(preserved.norm);
    try w.objectField("conv_kernel");
    try w.write(preserved.conv_kernel);
    try w.objectField("attn_gate");
    try w.write(preserved.attn_gate);
    try w.objectField("vision");
    try w.write(preserved.vision);
    try w.objectField("mtp");
    try w.write(preserved.mtp);
    try w.objectField("other_fp");
    try w.write(preserved.other_fp);
    try w.endObject();
    try w.objectField("weights");
    try w.write(weights);
    try w.objectField("qbytes");
    try w.write(qbytes);
    try w.objectField("bpw");
    try w.write(hi4_act_qad.roundToPlaces(hi4.actualBpw(qbytes, weights), 4));
    try w.objectField("elapsed_s");
    try w.write(hi4_act_qad.roundToPlaces(elapsed_s, 3));
    try w.objectField("corpus_sha256");
    try w.write(corpus_sha);
    try w.objectField("manifest_sha256");
    try w.write(manifest_sha);
    try w.objectField("bundle_id");
    try w.write(bundle_id);
    if (prov_real_text_only) |rto| {
        try w.objectField("real_text_only");
        try w.write(rto);
    }
    if (prov_synthetic_tokens) |st| {
        try w.objectField("synthetic_tokens");
        try w.write(st);
    }
    try w.objectField("token_count");
    try w.write(token_count);
    try w.objectField("train_tokens");
    try w.write(train_tokens);
    try w.objectField("val_tokens");
    try w.write(val_tokens);
    if (min_sqnr) |m| {
        try w.objectField("sqnr_min_db");
        try w.write(hi4_act_qad.roundToPlaces(m, 3));
    }
    try w.objectField("layers");
    try w.beginArray();
    for (stats) |s| {
        try w.beginObject();
        try w.objectField("name");
        try w.write(s.name);
        try w.objectField("rows");
        try w.write(s.rows);
        try w.objectField("cols");
        try w.write(s.cols);
        try w.objectField("group_size");
        try w.write(s.group_size);
        try w.objectField("k_out");
        try w.write(s.k_out);
        try w.objectField("samples");
        try w.write(s.samples);
        try w.objectField("trace");
        try w.write(s.trace);
        try w.objectField("used_dense_h");
        try w.write(s.used_dense_h);
        try w.objectField("used_qronos_a4");
        try w.write(s.used_qronos_a4);
        try w.objectField("n_dead_cols");
        try w.write(s.n_dead_cols);
        if (s.sqnr_db) |db| {
            try w.objectField("sqnr_db");
            try w.write(hi4_act_qad.roundToPlaces(db, 3));
        }
        try w.objectField("qad_steps_run");
        try w.write(s.qad_steps_run);
        try w.objectField("qad_steps_accepted");
        try w.write(s.qad_steps_accepted);
        if (s.val_mse_before) |v| {
            try w.objectField("val_mse_before");
            try w.write(v);
        }
        if (s.val_mse_after) |v| {
            try w.objectField("val_mse_after");
            try w.write(v);
        }
        if (s.qad_sqnr_before_db) |v| {
            try w.objectField("qad_sqnr_before_db");
            try w.write(hi4_act_qad.roundToPlaces(v, 3));
        }
        if (s.qad_sqnr_after_db) |v| {
            try w.objectField("qad_sqnr_after_db");
            try w.write(hi4_act_qad.roundToPlaces(v, 3));
        }
        if (s.train_payload_sha256) |h| {
            try w.objectField("train_payload_sha256");
            try w.write(h[0..]);
        }
        if (s.val_payload_sha256) |h| {
            try w.objectField("val_payload_sha256");
            try w.write(h[0..]);
        }
        try w.endObject();
    }
    try w.endArray();
    try w.endObject();
    try out.writer.writeByte('\n');

    const cfg_dir = std.fs.path.dirname(out_cfg) orelse ".";
    const report_path = try std.fs.path.join(allocator, &.{ cfg_dir, HI4_V2_REPORT_FILENAME });
    errdefer allocator.free(report_path);
    try writeFileBytes(io, report_path, out.written());
    return report_path;
}

// ---------------------------------------------------------------------------
// Public full-model HI4 v2 exporter entrypoint
// ---------------------------------------------------------------------------

pub const ExportSummary = struct {
    quantized_layers: usize,
    preserved: PreservedCounts,
    export_qad_passed: bool,
    qad_verified: bool,
    token_count: usize,
    train_tokens: usize,
    val_tokens: usize,
    bpw: f64,
};

pub fn quantizeModelHi4V2(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_st: []const u8,
    src_cfg: []const u8,
    out_st: []const u8,
    out_cfg: []const u8,
    opts: *const Hi4V2ExportOptions,
) !ExportSummary {
    var is_moe = opts.is_moe;
    if (!is_moe) {
        if (std.Io.Dir.cwd().readFileAlloc(io, src_cfg, allocator, .limited(8 * 1024 * 1024))) |cfg_bytes| {
            defer allocator.free(cfg_bytes);
            is_moe = detectIsMoeFromConfigJson(allocator, cfg_bytes);
        } else |_| {}
    }
    if (!is_moe) {
        if (sfp.SafetensorsFile.open(allocator, io, src_st)) |sf_val| {
            var sf = sf_val;
            defer sf.deinit();
            is_moe = detectIsMoeFromTensors(&sf);
        } else |_| {}
    }
    const floor: usize = if (is_moe) calib_manifest.MIN_MOE_TOKENS else calib_manifest.MIN_DENSE_TOKENS;
    return quantizeModelHi4V2Internal(allocator, io, src_st, src_cfg, out_st, out_cfg, opts, floor);
}

fn quantizeModelHi4V2Internal(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_st: []const u8,
    src_cfg: []const u8,
    out_st: []const u8,
    out_cfg: []const u8,
    opts: *const Hi4V2ExportOptions,
    min_tokens_required: usize,
) !ExportSummary {
    try validateHi4V2Options(opts);
    const calib_path = opts.calib_path orelse return error.Hi4CalibrationRequired;
    if (!isCorpusTextPath(calib_path)) return error.Hi4CalibrationCorpusRequired;

    const start_ns = std.Io.Clock.awake.now(io).nanoseconds;

    // 1. Verify corpus bundle provenance from disk (fail-closed if manifest_sha256 given).
    var cpaths = try calib_manifest.resolveCorpusPaths(allocator, calib_path);
    defer cpaths.deinit(allocator);
    const expected_manifest = opts.manifest_sha256 orelse "";
    var prov = try calib_manifest.verifyCorpusBundle(allocator, io, calib_path, cpaths, expected_manifest);
    defer prov.deinit(allocator);
    if (expected_manifest.len > 0) {
        try hi4_act_qad.verifyJointQadManifest(&prov);
    }

    // 2. Open source safetensors, preserve non-eligible tensors, and collect
    //    eligible linear layer indices for bounded-Hessian batch processing.
    var sf = try sfp.SafetensorsFile.open(allocator, io, src_st);
    defer sf.deinit();

    var all_fields = std.ArrayList(hi4.TensorField).empty;
    defer all_fields.deinit(allocator);
    var field_sets = std.ArrayList(hi4.TensorFieldSet).empty;
    defer {
        for (field_sets.items) |*fs| fs.deinit();
        field_sets.deinit(allocator);
    }
    var tensors = std.ArrayList(hi4.Hi4Tensor).empty;
    defer {
        for (tensors.items) |*t| t.deinit(allocator);
        tensors.deinit(allocator);
    }
    var layer_stats = std.ArrayList(LayerReportStat).empty;
    defer layer_stats.deinit(allocator);

    var eligible_indices = std.ArrayList(usize).empty;
    defer eligible_indices.deinit(allocator);
    var eligible_hbytes = std.ArrayList(usize).empty;
    defer eligible_hbytes.deinit(allocator);
    var preserved = PreservedCounts{};
    for (sf.tensors, 0..) |*meta, ti| {
        const floating = meta.dtype == .f32 or meta.dtype == .f16 or meta.dtype == .bf16;
        const hi4_meta = hi4.TensorMeta{
            .name = meta.name,
            .rank = meta.ndim,
            .rows = if (meta.ndim >= 1) meta.shape[0] else 0,
            .cols = if (meta.ndim >= 2) meta.shape[1] else 0,
            .is_floating = floating,
        };
        const pkind = classifyPreservedTensor(meta.name);
        if (pkind != .none or !hi4.isEligibleHi4Tensor(hi4_meta, null, null)) {
            const dtype = try hi4.FieldDType.fromSafetensorsName(meta.dtype.name());
            try all_fields.append(allocator, .{
                .name = meta.name,
                .dtype = dtype,
                .shape = meta.shapeSlice(),
                .data = sf.data(meta),
            });
            preserved.record(if (pkind != .none) pkind else .other_fp);
            continue;
        }
        if (meta.ndim < 2) return error.InvalidTensorShape;
        const cols = meta.shape[1];
        const hb = std.math.mul(usize, std.math.mul(usize, cols, cols) catch return error.InvalidMatrixShape, @sizeOf(f64)) catch
            std.math.maxInt(usize);
        try eligible_indices.append(allocator, ti);
        try eligible_hbytes.append(allocator, hb);
    }
    if (eligible_indices.items.len == 0) return error.NoEligibleWeights;

    // 3. Load model checkpoint & tokenize verified on-disk corpus.
    var model = try lfm3_feed.loadCheckpointFiles(allocator, io, src_st, src_cfg);
    defer model.deinit();
    var corpus = try lfm3_feed.tokenizeCorpusFiles(allocator, io, model.tokenizer_path, &.{calib_path}, 0);
    defer corpus.deinit();
    if (corpus.tokens.len == 0) return error.EmptyCalibrationCorpus;
    if (prov.verified) {
        if (!prov.has_corpus_sha or !std.ascii.eqlIgnoreCase(&corpus.hash, &prov.corpus_sha256)) {
            return error.CorpusHashMismatch;
        }
    }

    const meets_token_floor = corpus.tokens.len >= min_tokens_required;
    if (!meets_token_floor and (prov.verified or !opts.allow_nonproduction)) {
        return error.CalibTokensBelowFloor;
    }

    // 4-5. Strictly disjoint train/val token split processed in bounded-Hessian
    //      batches (<= HI4_MAX_LIVE_HESSIAN_BYTES live at once). Each layer's
    //      Hessian + cached activations are freed immediately after export.
    const split = try calib_manifest.splitDomainTail(corpus.tokens.len);
    const train_tokens = corpus.tokens[0..split.train_end];
    const val_tokens = corpus.tokens[split.eval_start..split.eval_end];
    const train_win = @min(train_tokens.len, 128);
    const val_win = @min(val_tokens.len, 128);

    const batches = try planHessianBatches(allocator, eligible_hbytes.items, HI4_MAX_LIVE_HESSIAN_BYTES);
    defer allocator.free(batches);

    var nq: usize = 0;
    var weights: u64 = 0;
    var qbytes: u64 = 0;
    var all_layers_qad_ok = opts.qad and opts.qad_steps > 0;

    for (batches) |batch| {
        var collector = DualSplitCollector.init(allocator, opts.max_qad_train_rows, opts.max_qad_val_rows);
        defer collector.deinit();
        for (eligible_indices.items[batch.start..batch.end]) |ti| {
            const meta = &sf.tensors[ti];
            try collector.expectLayer(meta.name, meta.shape[1]);
        }

        collector.setPhase(.train);
        var t_off: usize = 0;
        while (t_off < train_tokens.len) {
            const end = @min(train_tokens.len, t_off + train_win);
            try model.runWindow(train_tokens[t_off..end], collector.handler());
            t_off = end;
        }
        collector.setPhase(.val);
        var v_off: usize = 0;
        while (v_off < val_tokens.len) {
            const end = @min(val_tokens.len, v_off + val_win);
            try model.runWindow(val_tokens[v_off..end], collector.handler());
            v_off = end;
        }
        try collector.validate(opts.qad and opts.qad_steps > 0);

        for (eligible_indices.items[batch.start..batch.end]) |ti| {
            const meta = &sf.tensors[ti];
            defer collector.releaseLayer(meta.name);

            const rows = meta.shape[0];
            const cols = meta.shape[1];
            const n = std.math.mul(usize, rows, cols) catch return error.InvalidMatrixShape;
            const w_f32 = try readTensorF32(allocator, &sf, meta, n);
            defer allocator.free(w_f32);

            const acc = try collector.get(meta.name);
            const hessian_samples = acc.hessian.sampleCount();
            const mean_h = try acc.hessian.meanHessianAlloc(allocator);
            defer allocator.free(mean_h);
            var trace: f64 = 0.0;
            var frob_sq: f64 = 0.0;
            const act_rms = try allocator.alloc(f64, cols);
            defer allocator.free(act_rms);
            for (0..cols) |r| {
                const d = mean_h[r * cols + r];
                trace += d;
                act_rms[r] = @sqrt(@max(0.0, d));
                for (0..cols) |c| {
                    const v = mean_h[r * cols + c];
                    frob_sq += v * v;
                }
            }
            if (!std.math.isFinite(trace) or !std.math.isFinite(frob_sq)) {
                return error.InvalidCalibrationHessian;
            }

            const k_out: u16 = opts.k_out orelse hi4.recommendedKOutForLayer(meta.name);
            const use_block_path = opts.signrot or opts.had_block != hi4.HI4_ROT;
            var h_blocks: []f64 = &.{};
            defer if (h_blocks.len != 0) allocator.free(h_blocks);
            var h_rot_dense: []f64 = &.{};
            defer if (h_rot_dense.len != 0) allocator.free(h_rot_dense);
            if (use_block_path) {
                h_blocks = try buildHessianBlocks(allocator, mean_h, cols, opts.had_block);
            } else {
                h_rot_dense = try hi4_calib.rotateHessianF64(allocator, mean_h, cols, hi4.HI4_SEED_COL, 0);
            }

            const x_tr_raw = acc.train_rows.items;
            const n_tr = acc.train_row_count;
            const x_va_raw = acc.val_rows.items;
            const n_va = acc.val_row_count;

            const rot_signs_q: []i8 = if (opts.signrot)
                try hi4_act_qad.computeSignRotSigns(allocator, x_tr_raw, n_tr, cols, opts.had_block, hi4.HI4_SEED_COL)
            else blk: {
                const s = try allocator.alloc(i8, cols);
                try hi4_act_qad.fillRotationSigns(cols, hi4.HI4_SEED_COL, s);
                break :blk s;
            };
            defer allocator.free(rot_signs_q);

            var qronos_fp: []f32 = &.{};
            defer if (qronos_fp.len != 0) allocator.free(qronos_fp);
            var qronos_q: []f32 = &.{};
            defer if (qronos_q.len != 0) allocator.free(qronos_q);
            if (opts.qronos) {
                const qr = try prepareRotatedQronosActivations(
                    allocator,
                    x_tr_raw,
                    n_tr,
                    cols,
                    opts.group_size,
                    opts.had_block,
                    rot_signs_q,
                    opts.use_asym_zp,
                );
                qronos_fp = qr.x_fp;
                qronos_q = qr.x_q;
            }

            const enc_opts: hi4.Hi4V2Options = .{
                .group = opts.group_size,
                .had_block = opts.had_block,
                .k_out = k_out,
                .midrise16 = opts.midrise16,
                .use_asym_zp = opts.use_asym_zp,
                .damp = opts.block_damp,
                .dense_damp = opts.damp,
                .cd_passes = opts.cd_passes,
                .qad = opts.qad,
                .h_rot = if (!use_block_path) .{ .f64 = try hi4.F64View.init(h_rot_dense, cols, cols) } else null,
                .h_in_blocks = if (use_block_path) h_blocks else null,
                .act_rms = if (use_block_path) act_rms else null,
                .qronos_x_fp = if (opts.qronos) qronos_fp else null,
                .qronos_x_q = if (opts.qronos) qronos_q else null,
                .signrot_calib_x = if (opts.signrot) x_tr_raw else null,
            };
            const res = try hi4.quantizeMatrixHi4V2(allocator, try hi4.F32View.init(w_f32, rows, cols), enc_opts);
            // Transfer ownership of res.tensor; free only res.packed_input_major.
            if (res.packed_input_major.len != 0) allocator.free(res.packed_input_major);
            var tensor = res.tensor;
            errdefer tensor.deinit(allocator);

            var qad_steps_run: usize = 0;
            var qad_steps_accepted: usize = 0;
            var val_mse_before: ?f64 = null;
            var val_mse_after: ?f64 = null;
            var qad_sqnr_before_db: ?f64 = null;
            var qad_sqnr_after_db: ?f64 = null;
            var train_payload_sha: ?[64]u8 = null;
            var val_payload_sha: ?[64]u8 = null;

            if (opts.qad and opts.qad_steps > 0) {
                const x_tr_rot = try allocator.dupe(f32, x_tr_raw);
                defer allocator.free(x_tr_rot);
                try hi4_act_qad.rotateActivationHadInPlace(x_tr_rot, n_tr, cols, opts.had_block, tensor.rot_signs);
                const x_va_rot = try allocator.dupe(f32, x_va_raw);
                defer allocator.free(x_va_rot);
                try hi4_act_qad.rotateActivationHadInPlace(x_va_rot, n_va, cols, opts.had_block, tensor.rot_signs);

                const tr_sha = sha256SliceHex(std.mem.sliceAsBytes(x_tr_rot));
                const va_sha = sha256SliceHex(std.mem.sliceAsBytes(x_va_rot));
                if (std.ascii.eqlIgnoreCase(&tr_sha, &va_sha)) {
                    return error.ActivationSplitNotDisjoint;
                }
                train_payload_sha = tr_sha;
                val_payload_sha = va_sha;

                const s1_f32 = try allocator.alloc(f32, rows);
                defer allocator.free(s1_f32);
                for (0..rows) |r| s1_f32[r] = @floatCast(tensor.row_scale[r]);

                const ng = cols / opts.group_size;
                const s2_in = try allocator.alloc(f32, rows * ng);
                defer allocator.free(s2_in);
                for (tensor.group_scale, 0..) |b, i| s2_in[i] = hi4.e4m3ToF32(b);

                const q_w = try allocator.alloc(i8, n);
                defer allocator.free(q_w);
                try hi4.unpackInt4(
                    try hi4.U32View.init(tensor.weight, rows, cols / 8),
                    try hi4.I8Mut.init(q_w, rows, cols),
                );

                const w_rot_fp = try rotateMainWeightForQad(
                    allocator,
                    w_f32,
                    rows,
                    cols,
                    opts.had_block,
                    tensor.rot_signs,
                    tensor.esc_cols,
                );
                defer allocator.free(w_rot_fp);

                var qad_res = try hi4_act_qad.optimizeJointQadHi4V2(
                    allocator,
                    w_rot_fp,
                    x_tr_rot,
                    x_va_rot,
                    rows,
                    cols,
                    opts.group_size,
                    .{
                        .steps = opts.qad_steps,
                        .use_asym_zp = opts.use_asym_zp,
                        .midrise16 = opts.midrise16,
                        .optimize_act_params = false,
                    },
                    s1_f32,
                    s2_in,
                    q_w,
                );
                defer qad_res.deinit();

                if (qad_res.steps_run == 0 or
                    !std.math.isFinite(qad_res.val_mse_before) or
                    !std.math.isFinite(qad_res.val_mse_after) or
                    qad_res.val_mse_after > qad_res.val_mse_before)
                {
                    all_layers_qad_ok = false;
                } else {
                    const new_gs = try allocator.alloc(u8, qad_res.s2.len);
                    for (qad_res.s2, 0..) |v, i| new_gs[i] = hi4.e4m3FromF32(v);
                    allocator.free(tensor.group_scale);
                    tensor.group_scale = new_gs;
                }
                qad_steps_run = qad_res.steps_run;
                qad_steps_accepted = qad_res.steps_accepted;
                val_mse_before = qad_res.val_mse_before;
                val_mse_after = qad_res.val_mse_after;
                qad_sqnr_before_db = qad_res.sqnr_before_db;
                qad_sqnr_after_db = qad_res.sqnr_after_db;
            } else {
                all_layers_qad_ok = false;
            }

            const decoded = try hi4.dequantizeHi4V2(allocator, &tensor, opts.had_block, opts.midrise16);
            defer allocator.free(decoded);
            const layer_sqnr = try hi4_act_qad.sqnrDb(w_f32, decoded);

            tensors.append(allocator, tensor) catch |err| {
                tensor.deinit(allocator);
                return err;
            };
            const tptr = &tensors.items[tensors.items.len - 1];

            var base: []const u8 = meta.name;
            if (std.mem.endsWith(u8, base, ".weight")) base = base[0 .. base.len - ".weight".len];
            var field_set = try hi4.toTensorsHi4(allocator, tptr, base);
            field_sets.append(allocator, field_set) catch |err| {
                field_set.deinit();
                return err;
            };
            const stored = &field_sets.items[field_sets.items.len - 1];
            try all_fields.appendSlice(allocator, stored.fields);

            try layer_stats.append(allocator, .{
                .name = meta.name,
                .rows = rows,
                .cols = cols,
                .group_size = opts.group_size,
                .k_out = k_out,
                .samples = hessian_samples,
                .trace = trace,
                .mean_diag = trace / @as(f64, @floatFromInt(cols)),
                .frobenius = @sqrt(frob_sq),
                .used_dense_h = res.used_dense_h,
                .used_qronos_a4 = res.used_qronos_a4,
                .n_dead_cols = res.n_dead_cols,
                .sqnr_db = layer_sqnr,
                .qad_steps_run = qad_steps_run,
                .qad_steps_accepted = qad_steps_accepted,
                .val_mse_before = val_mse_before,
                .val_mse_after = val_mse_after,
                .qad_sqnr_before_db = qad_sqnr_before_db,
                .qad_sqnr_after_db = qad_sqnr_after_db,
                .train_payload_sha256 = train_payload_sha,
                .val_payload_sha256 = val_payload_sha,
            });

            qbytes = try std.math.add(u64, qbytes, try hi4.tensorSetPayloadBytes(tptr));
            weights = try std.math.add(u64, weights, try std.math.mul(u64, @intCast(rows), @intCast(cols)));
            nq += 1;
        }
    }

    // Record exporter-side scale-QAD checks separately; `qad_verified` is
    // reserved strictly for the production layer-wise runner (`qad-dsv41`).
    const export_qad_passed: bool = prov.verified and
        prov.has_corpus_sha and
        (prov.real_text_only orelse false) and
        (prov.synthetic_tokens orelse 1) == 0 and
        meets_token_floor and
        all_layers_qad_ok and
        nq > 0;
    const qad_verified = false;

    // 6. Write safetensors (single-file or sharded) + model.safetensors.index.json.
    const act_fields = try hi4ActQadFields(allocator, all_fields.items);
    defer allocator.free(act_fields);
    var group_buf: [32]u8 = undefined;
    var hb_buf: [32]u8 = undefined;
    const group_str = try std.fmt.bufPrint(&group_buf, "{d}", .{opts.group_size});
    const hb_str = try std.fmt.bufPrint(&hb_buf, "{d}", .{opts.had_block});
    const metadata = [_]hi4_act_qad.SafetensorsMetadataEntry{
        .{ .key = "format", .value = "pt" },
        .{ .key = "hi4_version", .value = hi4.HI4_VERSION },
        .{ .key = "midrise16", .value = boolStr(opts.midrise16) },
        .{ .key = "group_size", .value = group_str },
        .{ .key = "had_block", .value = hb_str },
        .{ .key = "use_asym_zp", .value = boolStr(opts.use_asym_zp) },
        .{ .key = "calibrated", .value = "true" },
        .{ .key = "export_qad_passed", .value = boolStr(export_qad_passed) },
        .{ .key = "qad_verified", .value = boolStr(qad_verified) },
        .{ .key = "corpus_hash", .value = corpus.hash[0..] },
    };

    var shard_plan: ?hi4_act_qad.ShardPlan = null;
    defer if (shard_plan) |*p| p.deinit();
    var shard_dir_owned: ?[]u8 = null;
    defer if (shard_dir_owned) |d| allocator.free(d);

    if (opts.shard_bytes) |budget_bytes| {
        const sdir = try shardOutputDir(allocator, out_st);
        shard_dir_owned = sdir;
        try std.Io.Dir.cwd().createDirPath(io, sdir);
        shard_plan = try hi4_act_qad.writeTensorFieldsSafetensorsSharded(
            allocator,
            io,
            sdir,
            act_fields,
            &metadata,
            budget_bytes,
        );
    } else {
        try hi4_act_qad.writeTensorFieldsSafetensors(allocator, io, out_st, act_fields, &metadata);
        try writeSingleFileIndexJson(allocator, io, out_st, act_fields, &metadata);
    }

    // 7. Write merged config.json and hi4_report.json.
    const actual_bpw = hi4.actualBpw(qbytes, weights);
    var qcfg_out = std.Io.Writer.Allocating.init(allocator);
    defer qcfg_out.deinit();
    var qcfg_w: std.json.Stringify = .{ .writer = &qcfg_out.writer, .options = .{ .whitespace = .indent_2 } };
    try writeQuantConfigJson(
        allocator,
        &qcfg_w,
        opts,
        actual_bpw,
        corpus.hash[0..],
        prov.manifestSha(),
        prov.bundleId(),
        prov.real_text_only,
        prov.synthetic_tokens,
        corpus.tokens.len,
        train_tokens.len,
        val_tokens.len,
        export_qad_passed,
        preserved,
        layer_stats.items,
    );
    try writeMergedConfigJson(allocator, io, src_cfg, out_cfg, qcfg_out.written());

    const elapsed_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - start_ns)) / 1_000_000_000.0;
    const report_path = try writeV2ReportJson(
        allocator,
        io,
        out_cfg,
        opts,
        nq,
        preserved,
        weights,
        qbytes,
        elapsed_s,
        corpus.hash[0..],
        prov.manifestSha(),
        prov.bundleId(),
        prov.real_text_only,
        prov.synthetic_tokens,
        corpus.tokens.len,
        train_tokens.len,
        val_tokens.len,
        export_qad_passed,
        layer_stats.items,
    );
    defer allocator.free(report_path);

    if (shard_plan) |plan| {
        std.debug.print("wrote {s} ({d} shards), {s}, and {s}: {d} quantized, {d} preserved (hi4, export_qad_passed={s}, qad_verified=false)\n", .{
            shard_dir_owned.?, plan.shardCount(), out_cfg, report_path, nq, preserved.total, boolStr(export_qad_passed),
        });
    } else {
        std.debug.print("wrote {s}, {s}, and {s}: {d} quantized, {d} preserved (hi4, export_qad_passed={s}, qad_verified=false)\n", .{
            out_st, out_cfg, report_path, nq, preserved.total, boolStr(export_qad_passed),
        });
    }

    return .{
        .quantized_layers = nq,
        .preserved = preserved,
        .export_qad_passed = export_qad_passed,
        .qad_verified = false,
        .token_count = corpus.tokens.len,
        .train_tokens = train_tokens.len,
        .val_tokens = val_tokens.len,
        .bpw = actual_bpw,
    };
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "hi4-v2 preservation rules keep embed, norms, conv.conv, attn gate, vision, and MTP untouched" {
    // Must preserve:
    try std.testing.expectEqual(PreservationKind.embed, classifyPreservedTensor("model.embed_tokens.weight"));
    try std.testing.expectEqual(PreservationKind.embed, classifyPreservedTensor("word_embeddings.weight"));
    try std.testing.expectEqual(PreservationKind.other_fp, classifyPreservedTensor("lm_head.weight"));
    try std.testing.expectEqual(PreservationKind.norm, classifyPreservedTensor("model.layers.0.operator_norm.weight"));
    try std.testing.expectEqual(PreservationKind.norm, classifyPreservedTensor("model.norm.weight"));
    try std.testing.expectEqual(PreservationKind.conv_kernel, classifyPreservedTensor("model.layers.0.conv.conv.weight"));
    try std.testing.expectEqual(PreservationKind.attn_gate, classifyPreservedTensor("model.layers.1.self_attn.gate_proj.weight"));
    try std.testing.expectEqual(PreservationKind.attn_gate, classifyPreservedTensor("model.layers.1.self_attn.g_proj.weight"));
    try std.testing.expectEqual(PreservationKind.attn_gate, classifyPreservedTensor("layers.2.attn.g_proj.weight"));
    try std.testing.expectEqual(PreservationKind.vision, classifyPreservedTensor("model.visual.blocks.0.attn.qkv.weight"));
    try std.testing.expectEqual(PreservationKind.vision, classifyPreservedTensor("vision_tower.encoder.layers.0.weight"));
    try std.testing.expectEqual(PreservationKind.vision, classifyPreservedTensor("vision.patch_embed.proj.weight"));
    try std.testing.expectEqual(PreservationKind.vision, classifyPreservedTensor("mmproj.linear_1.weight"));
    try std.testing.expectEqual(PreservationKind.vision, classifyPreservedTensor("vis.blocks.0.proj.weight"));
    try std.testing.expectEqual(PreservationKind.mtp, classifyPreservedTensor("model.mtp.0.attn.q_proj.weight"));
    try std.testing.expectEqual(PreservationKind.mtp, classifyPreservedTensor("mtp.head.weight"));
    try std.testing.expectEqual(PreservationKind.mtp, classifyPreservedTensor("mtp_layers.0.fc.weight"));
    try std.testing.expectEqual(PreservationKind.other_fp, classifyPreservedTensor("model.layers.0.mlp.gate.weight"));
    try std.testing.expectEqual(PreservationKind.other_fp, classifyPreservedTensor("model.layers.0.router.weight"));

    // Must remain eligible (NOT falsely preserved):
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.self_attn.q_proj.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.self_attn.k_proj.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.self_attn.v_proj.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.self_attn.o_proj.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.feed_forward.w1.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.feed_forward.w2.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.feed_forward.w3.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.mlp.gate_proj.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.mlp.down_proj.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.conv.in_proj.weight"));
    try std.testing.expect(!shouldPreserveForHi4V2("model.layers.0.conv.out_proj.weight"));
}

test "hi4-v2 option validation rejects bad group_size, had_block, k_out, cd_passes, damp" {
    const base = Hi4V2ExportOptions{ .calib_path = "calib.txt" };
    try validateHi4V2Options(&base);

    var bad_g = base;
    bad_g.group_size = 16;
    try std.testing.expectError(error.InvalidHi4Group, validateHi4V2Options(&bad_g));

    var bad_hb = base;
    bad_hb.had_block = 48;
    try std.testing.expectError(error.InvalidHi4HadBlock, validateHi4V2Options(&bad_hb));

    var bad_k = base;
    bad_k.k_out = 5;
    try std.testing.expectError(error.InvalidHi4KOut, validateHi4V2Options(&bad_k));

    var bad_cd = base;
    bad_cd.cd_passes = 99;
    try std.testing.expectError(error.InvalidHi4CdPasses, validateHi4V2Options(&bad_cd));

    var bad_damp = base;
    bad_damp.damp = 0.0;
    try std.testing.expectError(error.InvalidHi4Damp, validateHi4V2Options(&bad_damp));

    var zero_steps = base;
    zero_steps.qad_steps = 0;
    try std.testing.expectError(error.ZeroQadSteps, validateHi4V2Options(&zero_steps));
    zero_steps.allow_nonproduction = true;
    try validateHi4V2Options(&zero_steps);
}

fn writeVerifiedBundleFixture(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
    corpus_text: []const u8,
    real_text_only: bool,
    synthetic_tokens: u64,
) !struct { corpus_path: []u8, manifest_sha: [64]u8 } {
    const corpus_path = try std.fs.path.join(allocator, &.{ dir_path, "corpus.txt" });
    errdefer allocator.free(corpus_path);
    try writeFileBytes(io, corpus_path, corpus_text);
    const corpus_sha = sha256SliceHex(corpus_text);

    const cat_dir = try std.fs.path.join(allocator, &.{ dir_path, "categories" });
    defer allocator.free(cat_dir);
    try std.Io.Dir.cwd().createDirPath(io, cat_dir);

    var m_out = std.Io.Writer.Allocating.init(allocator);
    defer m_out.deinit();
    var w: std.json.Stringify = .{ .writer = &m_out.writer, .options = .{} };
    try w.beginObject();
    try w.objectField("bundle_id");
    try w.write("test-verified-bundle-v7");
    try w.objectField("real_text_only");
    try w.write(real_text_only);
    try w.objectField("synthetic_tokens");
    try w.write(synthetic_tokens);
    try w.objectField("corpus");
    try w.beginObject();
    try w.objectField("sha256");
    try w.write(corpus_sha[0..]);
    try w.endObject();
    try w.objectField("categories");
    try w.beginArray();
    for (calib_manifest.DOMAIN_WEIGHTS) |dw| {
        const fname = try std.fmt.allocPrint(allocator, "{s}.txt", .{dw.name});
        defer allocator.free(fname);
        const fpath = try std.fs.path.join(allocator, &.{ cat_dir, fname });
        defer allocator.free(fpath);
        try writeFileBytes(io, fpath, dw.name);
        const csha = sha256SliceHex(dw.name);
        const rel = try std.fmt.allocPrint(allocator, "categories/{s}.txt", .{dw.name});
        defer allocator.free(rel);
        try w.beginObject();
        try w.objectField("name");
        try w.write(dw.name);
        try w.objectField("file");
        try w.write(rel);
        try w.objectField("sha256");
        try w.write(csha[0..]);
        try w.endObject();
    }
    try w.endArray();
    try w.endObject();

    const manifest_bytes = m_out.written();
    const manifest_path = try std.fs.path.join(allocator, &.{ dir_path, "corpus_v7_manifest.json" });
    defer allocator.free(manifest_path);
    try writeFileBytes(io, manifest_path, manifest_bytes);
    return .{
        .corpus_path = corpus_path,
        .manifest_sha = sha256SliceHex(manifest_bytes),
    };
}

test "hi4-v2 exporter end-to-end: preservation, index/config/report, and trusted qad_verified gate" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &pbuf);
    const dir_path = pbuf[0..dir_len];

    try port_pipeline.writeTestLfm3Checkpoint(alloc, io, dir_path, &.{ .conv, .full_attention });
    const src_st = try std.fmt.allocPrint(alloc, "{s}/model.safetensors", .{dir_path});
    defer alloc.free(src_st);
    const src_cfg = try std.fmt.allocPrint(alloc, "{s}/config.json", .{dir_path});
    defer alloc.free(src_cfg);

    // Augment with FP16 vision/mmproj/vis/mtp/g_proj tensors (all 16x128 so eligible without preservation!).
    {
        const sw = @import("safetensors_write");
        var sf = try sfp.SafetensorsFile.open(alloc, io, src_st);
        const orig_fields = try alloc.alloc(sw.Field, sf.tensors.len + 5);
        defer alloc.free(orig_fields);
        for (sf.tensors, 0..) |*m, i| {
            orig_fields[i] = .{
                .name = m.name,
                .dtype = m.dtype.name(),
                .shape = m.shapeSlice(),
                .data = sf.data(m),
            };
        }
        const rows: usize = 16;
        const cols: usize = 128;
        const n = rows * cols;
        const bufs = try alloc.alloc(f16, n * 5);
        defer alloc.free(bufs);
        for (bufs, 0..) |*v, i| v.* = @floatCast(@as(f32, @floatFromInt((i % 13) + 1)) * 0.125);
        const shape = [_]usize{ rows, cols };
        const extra_names = [_][]const u8{
            "model.visual.blocks.0.proj.weight",
            "mmproj.linear.weight",
            "vis.patch_embed.weight",
            "model.mtp.0.attn.q_proj.weight",
            "model.layers.1.self_attn.g_proj.weight",
        };
        for (extra_names, 0..) |ename, i| {
            orig_fields[sf.tensors.len + i] = .{
                .name = ename,
                .dtype = "F16",
                .shape = &shape,
                .data = std.mem.sliceAsBytes(bufs[i * n .. (i + 1) * n]),
            };
        }
        const tmp_st = try std.fmt.allocPrint(alloc, "{s}.aug", .{src_st});
        defer alloc.free(tmp_st);
        try sw.write(alloc, io, tmp_st, orig_fields);
        sf.deinit();
        try std.Io.Dir.cwd().rename(tmp_st, std.Io.Dir.cwd(), src_st, io);
    }

    const corpus_text =
        "hello world calibration corpus for hi4 v2 exporter testing\n" ++
        "second distinct line with numbers 123 456 789 and code fn main() {}\n" ++
        "third validation line ensuring strictly disjoint token splits!\n";

    // Case A: Verified bundle -> export_qad_passed = true, while qad_verified stays
    // false (reserved for the production layer-wise runner `qad-dsv41`).
    const verified_dir = try std.fmt.allocPrint(alloc, "{s}/verified_corpus", .{dir_path});
    defer alloc.free(verified_dir);
    try std.Io.Dir.cwd().createDirPath(io, verified_dir);
    const vbundle = try writeVerifiedBundleFixture(alloc, io, verified_dir, corpus_text, true, 0);
    defer alloc.free(vbundle.corpus_path);

    const out_dir_v = try std.fmt.allocPrint(alloc, "{s}/out_verified", .{dir_path});
    defer alloc.free(out_dir_v);
    try std.Io.Dir.cwd().createDirPath(io, out_dir_v);
    const out_st_v = try std.fmt.allocPrint(alloc, "{s}/model.safetensors", .{out_dir_v});
    defer alloc.free(out_st_v);
    const out_cfg_v = try std.fmt.allocPrint(alloc, "{s}/config.json", .{out_dir_v});
    defer alloc.free(out_cfg_v);

    const opts_v: Hi4V2ExportOptions = .{
        .calib_path = vbundle.corpus_path,
        .manifest_sha256 = vbundle.manifest_sha[0..],
        .midrise16 = true,
        .group_size = 32,
        .had_block = 64,
        .k_out = 8,
        .use_asym_zp = false,
        .signrot = true,
        .qronos = true,
        .cd_passes = 1,
        .qad = true,
        .qad_steps = 4,
    };
    const sum_v = try quantizeModelHi4V2Internal(alloc, io, src_st, src_cfg, out_st_v, out_cfg_v, &opts_v, 16);
    try std.testing.expect(sum_v.export_qad_passed);
    try std.testing.expect(!sum_v.qad_verified);
    try std.testing.expect(sum_v.quantized_layers > 0);
    try std.testing.expectEqual(@as(usize, 3), sum_v.preserved.vision);
    try std.testing.expectEqual(@as(usize, 1), sum_v.preserved.mtp);
    try std.testing.expectEqual(@as(usize, 2), sum_v.preserved.attn_gate); // gate_proj + g_proj
    try std.testing.expectEqual(@as(usize, 1), sum_v.preserved.conv_kernel);
    try std.testing.expectEqual(@as(usize, 1), sum_v.preserved.embed);

    // Check config.json parses via hi4.parseHi4ConfigParams & has complete fields.
    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, out_cfg_v, alloc, .limited(1 << 20));
    defer alloc.free(cfg_bytes);
    const hp = try hi4.parseHi4ConfigParams(alloc, cfg_bytes);
    try std.testing.expect(hp.midrise16);
    try std.testing.expectEqual(@as(usize, 64), hp.had_block);
    try std.testing.expect(hp.midrise16);
    try std.testing.expect(!hp.use_asym_zp);
    var parsed_cfg = try std.json.parseFromSlice(std.json.Value, alloc, cfg_bytes, .{});
    defer parsed_cfg.deinit();
    const qc = parsed_cfg.value.object.get("quantization_config").?.object;
    try std.testing.expectEqual(true, qc.get("export_qad_passed").?.bool);
    try std.testing.expectEqual(false, qc.get("qad_verified").?.bool);
    try std.testing.expectEqual(true, qc.get("requires_joint_qad").?.bool);
    try std.testing.expectEqual(@as(i64, 32), qc.get("group_size").?.integer);
    try std.testing.expectEqual(@as(i64, 64), qc.get("had_block").?.integer);
    try std.testing.expectEqual(@as(i64, 8), qc.get("k_out").?.integer);
    try std.testing.expectEqual(true, qc.get("midrise16").?.bool);
    try std.testing.expectEqual(false, qc.get("use_asym_zp").?.bool);
    const expected_sha = sha256SliceHex(corpus_text);
    try std.testing.expectEqualStrings(&expected_sha, qc.get("corpus_sha256").?.string);

    // Check model.safetensors.index.json exists and covers emitted tensors.
    const idx_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors.index.json", .{out_dir_v});
    defer alloc.free(idx_path);
    const idx_bytes = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, alloc, .limited(1 << 20));
    defer alloc.free(idx_bytes);
    var parsed_idx = try std.json.parseFromSlice(std.json.Value, alloc, idx_bytes, .{});
    defer parsed_idx.deinit();
    const wmap = parsed_idx.value.object.get("weight_map").?.object;
    try std.testing.expect(wmap.get("model.visual.blocks.0.proj.weight") != null);
    try std.testing.expect(wmap.get("mmproj.linear.weight") != null);
    try std.testing.expect(wmap.get("vis.patch_embed.weight") != null);
    try std.testing.expect(wmap.get("model.mtp.0.attn.q_proj.weight") != null);
    try std.testing.expect(wmap.get("model.layers.1.self_attn.g_proj.weight") != null);
    try std.testing.expect(wmap.get("model.layers.1.self_attn.gate_proj.weight") != null);
    try std.testing.expect(wmap.get("model.layers.0.conv.conv.weight") != null);
    try std.testing.expect(wmap.get("model.embed_tokens.weight") != null);
    try std.testing.expect(wmap.get("model.norm.weight") != null);
    try std.testing.expect(wmap.get("model.layers.1.self_attn.q_proj.hi4_weight") != null);

    // Check preserved FP16 tensors stayed exact dtype F16 in output safetensors header,
    // and verify full reload through hi4.loadDequantizedHi4!
    {
        const raw_st = try std.Io.Dir.cwd().readFileAlloc(io, out_st_v, alloc, .limited(64 * 1024 * 1024));
        defer alloc.free(raw_st);
        const hlen: usize = @intCast(std.mem.readInt(u64, raw_st[0..8], .little));
        const header_json = raw_st[8 .. 8 + hlen];
        const body = raw_st[8 + hlen ..];
        var hp_st = try std.json.parseFromSlice(std.json.Value, alloc, header_json, .{});
        defer hp_st.deinit();

        const check_f16 = [_][]const u8{
            "model.visual.blocks.0.proj.weight",
            "mmproj.linear.weight",
            "vis.patch_embed.weight",
            "model.mtp.0.attn.q_proj.weight",
            "model.layers.1.self_attn.g_proj.weight",
        };
        for (check_f16) |pname| {
            const entry = (hp_st.value.object.get(pname) orelse return error.MissingPreservedTensor).object;
            try std.testing.expectEqualStrings("F16", entry.get("dtype").?.string);
        }
        try std.testing.expect(hp_st.value.object.get("model.layers.1.self_attn.q_proj.weight") == null);
        try std.testing.expectEqualStrings(
            "F8_E4M3",
            hp_st.value.object.get("model.layers.1.self_attn.q_proj.hi4_group_scale").?.object.get("dtype").?.string,
        );

        var loaded_fields = std.ArrayList(hi4.TensorField).empty;
        defer {
            for (loaded_fields.items) |lf| alloc.free(lf.shape);
            loaded_fields.deinit(alloc);
        }
        var it = hp_st.value.object.iterator();
        while (it.next()) |kv| {
            if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) continue;
            const obj = kv.value_ptr.*.object;
            const dt = try hi4.FieldDType.fromSafetensorsName(obj.get("dtype").?.string);
            const sh_arr = obj.get("shape").?.array.items;
            const sh = try alloc.alloc(usize, sh_arr.len);
            errdefer alloc.free(sh);
            for (sh_arr, 0..) |dv, di| sh[di] = @intCast(dv.integer);
            const offs = obj.get("data_offsets").?.array.items;
            const s0: usize = @intCast(offs[0].integer);
            const s1: usize = @intCast(offs[1].integer);
            try loaded_fields.append(alloc, .{
                .name = kv.key_ptr.*,
                .dtype = dt,
                .shape = sh,
                .data = body[s0..s1],
            });
        }
        var state = try hi4.loadDequantizedHi4(alloc, cfg_bytes, loaded_fields.items);
        defer state.deinit();
        const dq_q = (try state.getF32("model.layers.1.self_attn.q_proj.weight")) orelse return error.MissingLoadedWeight;
        try std.testing.expectEqual(@as(usize, 128 * 128), dq_q.len);
        for (dq_q) |v| try std.testing.expect(std.math.isFinite(v));
        const kept_g = state.get("model.layers.1.self_attn.g_proj.weight") orelse return error.MissingPreservedTensor;
        try std.testing.expectEqual(hi4.FieldDType.f16, kept_g.dtype);
    }

    // Check hi4_report.json exists: export_qad_passed=true while qad_verified stays false.
    const rep_path = try std.fmt.allocPrint(alloc, "{s}/{s}", .{ out_dir_v, HI4_V2_REPORT_FILENAME });
    defer alloc.free(rep_path);
    const rep_bytes = try std.Io.Dir.cwd().readFileAlloc(io, rep_path, alloc, .limited(1 << 20));
    defer alloc.free(rep_bytes);
    var parsed_rep = try std.json.parseFromSlice(std.json.Value, alloc, rep_bytes, .{});
    defer parsed_rep.deinit();
    try std.testing.expectEqual(true, parsed_rep.value.object.get("export_qad_passed").?.bool);
    try std.testing.expectEqual(false, parsed_rep.value.object.get("qad_verified").?.bool);
    try std.testing.expectEqual(true, parsed_rep.value.object.get("requires_joint_qad").?.bool);
    try std.testing.expectEqualStrings("hi4", parsed_rep.value.object.get("version").?.string);
    try std.testing.expectEqualStrings(&expected_sha, parsed_rep.value.object.get("corpus_sha256").?.string);
    try std.testing.expectEqual(sum_v.quantized_layers, parsed_rep.value.object.get("layers").?.array.items.len);

    // Case B: Unverified local corpus (no manifest_sha256) -> qad_verified = false!
    const out_dir_u = try std.fmt.allocPrint(alloc, "{s}/out_unverified", .{dir_path});
    defer alloc.free(out_dir_u);
    try std.Io.Dir.cwd().createDirPath(io, out_dir_u);
    const out_st_u = try std.fmt.allocPrint(alloc, "{s}/model.safetensors", .{out_dir_u});
    defer alloc.free(out_st_u);
    const out_cfg_u = try std.fmt.allocPrint(alloc, "{s}/config.json", .{out_dir_u});
    defer alloc.free(out_cfg_u);
    const opts_u: Hi4V2ExportOptions = .{
        .allow_nonproduction = true,
        .calib_path = vbundle.corpus_path,
        .manifest_sha256 = null,
        .had_block = 128,
        .group_size = 128,
        .signrot = false,
        .qronos = true,
        .qad_steps = 2,
    };
    const sum_u = try quantizeModelHi4V2Internal(alloc, io, src_st, src_cfg, out_st_u, out_cfg_u, &opts_u, 16);
    try std.testing.expect(!sum_u.export_qad_passed);
    try std.testing.expect(!sum_u.qad_verified);

    // Case B2: Sharded export emits valid model.safetensors.index.json + preserved tensors.
    const out_dir_sh = try std.fmt.allocPrint(alloc, "{s}/out_sharded", .{dir_path});
    defer alloc.free(out_dir_sh);
    try std.Io.Dir.cwd().createDirPath(io, out_dir_sh);
    const out_st_sh = try std.fmt.allocPrint(alloc, "{s}/model.safetensors", .{out_dir_sh});
    defer alloc.free(out_st_sh);
    const out_cfg_sh = try std.fmt.allocPrint(alloc, "{s}/config.json", .{out_dir_sh});
    defer alloc.free(out_cfg_sh);
    var opts_sh = opts_v;
    opts_sh.shard_bytes = 200_000;
    const sum_sh = try quantizeModelHi4V2Internal(alloc, io, src_st, src_cfg, out_st_sh, out_cfg_sh, &opts_sh, 16);
    try std.testing.expect(sum_sh.export_qad_passed);
    try std.testing.expect(!sum_sh.qad_verified);
    try std.testing.expectEqual(@as(usize, 3), sum_sh.preserved.vision);
    try std.testing.expectEqual(@as(usize, 1), sum_sh.preserved.mtp);
    try std.testing.expectEqual(@as(usize, 2), sum_sh.preserved.attn_gate);
    const sh_idx_path = try std.fmt.allocPrint(alloc, "{s}/model.safetensors.index.json", .{out_dir_sh});
    defer alloc.free(sh_idx_path);
    const sh_idx_bytes = try std.Io.Dir.cwd().readFileAlloc(io, sh_idx_path, alloc, .limited(1 << 20));
    defer alloc.free(sh_idx_bytes);
    var sh_idx = try std.json.parseFromSlice(std.json.Value, alloc, sh_idx_bytes, .{});
    defer sh_idx.deinit();
    try std.testing.expect(sh_idx.value.object.get("weight_map").?.object.get("model.visual.blocks.0.proj.weight") != null);
    try std.testing.expect(sh_idx.value.object.get("weight_map").?.object.get("model.mtp.0.attn.q_proj.weight") != null);

    // Case C: Synthetic manifest policy rejected fail-closed!
    const synth_dir = try std.fmt.allocPrint(alloc, "{s}/synth_corpus", .{dir_path});
    defer alloc.free(synth_dir);
    try std.Io.Dir.cwd().createDirPath(io, synth_dir);
    const sbundle = try writeVerifiedBundleFixture(alloc, io, synth_dir, corpus_text, true, 42);
    defer alloc.free(sbundle.corpus_path);
    const opts_s: Hi4V2ExportOptions = .{
        .calib_path = sbundle.corpus_path,
        .manifest_sha256 = sbundle.manifest_sha[0..],
        .qad_steps = 2,
    };
    try std.testing.expectError(
        error.ManifestPolicyViolation,
        quantizeModelHi4V2Internal(alloc, io, src_st, src_cfg, out_st_u, out_cfg_u, &opts_s, 16),
    );
}

test "hi4_export regression: unnormalized QAD weights, MoE floor detection, and group_size in Qronos" {
    const alloc = std.testing.allocator;
    const rows: usize = 2;
    const cols: usize = 128;

    // 1. rotateMainWeightForQad preserves original weight magnitude (does NOT divide by s1).
    var w_raw: [rows * cols]f32 = undefined;
    for (0..rows) |r| {
        for (0..cols) |c| {
            const v: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((r * 17 + c * 5) % 19)) - 9));
            w_raw[r * cols + c] = if (r == 0) v * 0.5 else v * 3.0;
        }
    }
    var signs: [cols]i8 = undefined;
    try hi4_act_qad.fillRotationSigns(cols, hi4.HI4_SEED_COL, &signs);
    const w_rot = try rotateMainWeightForQad(alloc, &w_raw, rows, cols, 128, &signs, &.{});
    defer alloc.free(w_rot);
    // Orthogonality of signed FWHT preserves per-row L2 energy exactly.
    for (0..rows) |r| {
        var e_raw: f64 = 0.0;
        var e_rot: f64 = 0.0;
        for (0..cols) |c| {
            const a: f64 = w_raw[r * cols + c];
            const b: f64 = w_rot[r * cols + c];
            e_raw += a * a;
            e_rot += b * b;
        }
        try std.testing.expectApproxEqRel(e_raw, e_rot, 1e-4);
    }

    // 2. prepareRotatedQronosActivations respects group_size=128 vs 32.
    var x_raw: [2 * cols]f32 = undefined;
    for (0..x_raw.len) |i| {
        const base: f32 = if ((i % cols) < 32) 0.1 else 4.0;
        x_raw[i] = base * @as(f32, @floatFromInt(@as(i32, @intCast((i * 7 + 3) % 11)) - 5));
    }
    const q32 = try prepareRotatedQronosActivations(alloc, &x_raw, 2, cols, 32, 128, &signs, false);
    defer alloc.free(q32.x_fp);
    defer alloc.free(q32.x_q);
    const q128 = try prepareRotatedQronosActivations(alloc, &x_raw, 2, cols, 128, 128, &signs, false);
    defer alloc.free(q128.x_fp);
    defer alloc.free(q128.x_q);
    var ref128 = try hi4_act_qad.quantizeActivationsSym15(alloc, q128.x_fp, 2, cols, 128, true);
    defer ref128.deinit();
    for (0..2) |r| {
        const sa = ref128.sa[r];
        for (0..cols) |c| {
            const expected = @as(f32, @floatFromInt(ref128.q[r * cols + c])) * sa;
            try std.testing.expectEqual(expected, q128.x_q[r * cols + c]);
        }
    }
    try std.testing.expect(!std.mem.eql(u8, std.mem.sliceAsBytes(q32.x_q), std.mem.sliceAsBytes(q128.x_q)));

    // 3. detectIsMoeFromConfigJson detects dense vs MoE configs (including nested text_config).
    try std.testing.expect(!detectIsMoeFromConfigJson(alloc, "{\"model_type\":\"lfm3\",\"hidden_size\":128}"));
    try std.testing.expect(!detectIsMoeFromConfigJson(alloc, "{\"num_local_experts\":1}"));
    try std.testing.expect(detectIsMoeFromConfigJson(alloc, "{\"num_local_experts\":8}"));
    try std.testing.expect(detectIsMoeFromConfigJson(alloc, "{\"num_experts\":32}"));
    try std.testing.expect(detectIsMoeFromConfigJson(alloc, "{\"n_routed_experts\":64}"));
    try std.testing.expect(detectIsMoeFromConfigJson(alloc, "{\"text_config\":{\"moe_intermediate_size\":1024}}"));

    // 4. planHessianBatches caps live Hessian bytes and isolates oversized layers.
    const sizes = [_]usize{ 300, 200, 250, 600, 100 };
    const batches = try planHessianBatches(alloc, &sizes, 512);
    defer alloc.free(batches);
    try std.testing.expectEqual(@as(usize, 4), batches.len);
    try std.testing.expectEqual(@as(usize, 0), batches[0].start);
    try std.testing.expectEqual(@as(usize, 2), batches[0].end); // 300 + 200 = 500 <= 512
    try std.testing.expectEqual(@as(usize, 2), batches[1].start);
    try std.testing.expectEqual(@as(usize, 3), batches[1].end); // 250
    try std.testing.expectEqual(@as(usize, 3), batches[2].start);
    try std.testing.expectEqual(@as(usize, 4), batches[2].end); // 600 alone
    try std.testing.expectEqual(@as(usize, 4), batches[3].start);
    try std.testing.expectEqual(@as(usize, 5), batches[3].end); // 100

    // 5. DualSplitCollector.releaseLayer drops live Hessian state immediately.
    var col = DualSplitCollector.init(alloc, 4, 2);
    defer col.deinit();
    try col.expectLayer("model.layers.0.mlp.w2.weight", 4);
    col.setPhase(.train);
    const act = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try col.observe(lfm3_feed.canonicalLayerKey("model.layers.0.mlp.w2.weight"), 4, 1, &act);
    try std.testing.expectEqual(@as(usize, 1), col.liveAccumCount());
    col.releaseLayer("model.layers.0.mlp.w2.weight");
    try std.testing.expectEqual(@as(usize, 0), col.liveAccumCount());
}
