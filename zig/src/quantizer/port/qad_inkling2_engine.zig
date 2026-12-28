// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! Production streaming Inkling-2-Mini HI2 v7 PTQ + 48-visit looped calibration
//! & pooled frozen-code `row_scale` QAD engine.
//!
//! Reuses shared HI2 v7, Fisher/Hessian, rate-allocation, QAD, and export modules:
//! - `dsv_source.Source` (reads stock `thinkingmachines/Inkling-2-Mini` NVFP4 L0-19 +
//!   MXFP8 L20-23 stacked interleaved `w13_weight` / `w2_weight` without staging)
//! - `hi2_v7_quant` (`factorInBlocksWithDeadCols`, `quantizeMatrixV7`)
//! - `qad_qwen4_layer` (`QuantExpertProj`, `QuantExpertPair`, `buildExpertParams`)
//! - `qad_qwen4_model` (`appendEncodedFieldsV7`, `accumInputHessianBlocksInto`,
//!   `symmetrizeInputHessianBlocks`, `decodeTensorToF32`)
//! - `qad_qwen4_engine` (`loadRealDomainSplits`, `Bf16CalibStore`, `exportVisionShard`,
//!   `exportMtpShard`, `writeQuantizedConfigJson`)
//! - `qad_layerwise.runLayer` (AdamW + cosine + `l2_reg` trust-region + `eval_every` keep-best rollback)
//! - `calib_manifest` (`>= 524,288` real-token MoE floor, 15-domain quotas, provenance)
//! - `--final-kl` is not yet implemented for Inkling-2 and fails closed if passed
//!
//! Export schema (`qad_inkling2_run_v1`, intermediate HI2 v7.0 artifact pending
//! the companion runtime Inkling HI2 v7 serving loader — the existing Inkling
//! loader still requires stock NVFP4/MXFP8 `hf_quant_config.json`):
//! - `static.safetensors`: dense BF16/F16/F32 text tensors (`model.llm.*` verbatim except experts)
//! - `layer_{l:02}.safetensors`: `L{l}.moe.e{e}.{w13,w2}.hi2v7_*` per routed expert
//! - `vision.safetensors`: BF16/F16/F32 `model.visual.*` preserved verbatim (when present)
//! - `mtp.safetensors`: BF16/F16/F32 MTP/DSpark weights preserved verbatim from either
//!   indexed `mtp.*` tensors OR standalone unindexed `model_dir/mtp.safetensors` (when present;
//!   kept out of `model.safetensors.index.json` because DSpark loads it as a companion shard)
//! - `config.json`: injects `quantization_config: {quant_method: "hi2", format_version: "7.0", ...}`
//! - `model.safetensors.index.json`: covers every main `*.safetensors` shard (excludes `mtp.safetensors`)
//! - `qad.json`: run report with provenance, `avg_layer_bpw`, `has_vision`, `has_mtp`,
//!   `final_kl_enabled`, and per-layer QAD metrics (`base_val_mse`, `post_val_mse`, `accepted`,
//!   `skipped_steps`, `dead_w13`, `dead_w2_tot`, `visits`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const hi2_v7 = @import("hi2_v7");
const hi2_v7_quant = @import("hi2_v7_quant");
const dsv_source = @import("dsv_source");
const shards = @import("safetensors_shards");
const sw = @import("safetensors_write");
const tok_mod = @import("tokenizer");
const calib_m = @import("calib_manifest.zig");
const layerwise = @import("qad_layerwise.zig");
const qad_pool = @import("qad_pool.zig");
const q4_ops = @import("qad_qwen4_ops.zig");
const q4_layer = @import("qad_qwen4_layer.zig");
const q4_metal = @import("qad_qwen4_metal.zig");
const q4_model = @import("qad_qwen4_model.zig");
const q4_engine = @import("qad_qwen4_engine.zig");
const i2_cfg = @import("inkling2_config.zig");
const i2_ops = @import("qad_inkling2_ops.zig");

pub const SCHEMA_NAME: []const u8 = "qad_inkling2_run_v1";

pub const RunConfig = struct {
    recipe: i2_cfg.Recipe = .bpw_375,
    steps: usize = 200,
    batch: usize = 4,
    eval_seqs: usize = 8,
    rfs_a: f64 = 0.06,
    l2_reg: f32 = 1e-2,
    eval_every: usize = 25,
    /// Disabled by default (must pass `--final-kl` explicitly to opt in).
    final_kl: bool = false,
    final_kl_warned: bool = false,
    beam_width: u16 = 128,
    damp: f64 = hi2_v7_quant.DEFAULT_DAMP,
    scale_iters: u8 = hi2_v7_quant.DEFAULT_SCALE_ITERS,
    dead_neuron_rms_thresh: f64 = 1e-4,
    trellis_batch_fn: ?hi2_v7_quant.TrellisBatchEncoderFn = null,
    trellis_batch_ctx: ?*anyopaque = null,
};

pub const LayerQadSummary = struct {
    layer_idx: usize,
    mean_routed_bpw: f64,
    n_plain8_experts: usize,
    visit_count: usize,
    base_val_mse: f64,
    post_val_mse: f64,
    accepted: bool,
    skipped_steps: usize,
    dead_w13_cols: usize = 0,
    dead_w2_cols_tot: usize = 0,
    hessian_s: f64 = 0.0,
    viterbi_s: f64 = 0.0,
    qad_s: f64 = 0.0,
    export_s: f64 = 0.0,
};

/// Single `(seq, visit)` MoE calibration sample passed to pooled Hessian/QAD.
pub const MoeVisitSample = struct {
    seq_len: usize,
    top_k: usize,
    /// Teacher MLP input `[seq_len, hidden]`.
    x_in: []const f32,
    /// Selected expert IDs `[seq_len, top_k]`.
    route_ids: []const u16,
    /// Router scaling weights `[seq_len, top_k]` (normalized * `route_scale`).
    route_wts: []const f32,
    /// Teacher routed MoE output `[seq_len, hidden]` (before post-MLP sconv).
    y_target: []const f32,
};

fn openFileFlex(io: std.Io, path: []const u8, opts: std.Io.Dir.OpenFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, opts);
    return std.Io.Dir.cwd().openFile(io, path, opts);
}

fn createFileFlex(io: std.Io, path: []const u8, opts: std.Io.Dir.CreateFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.createFileAbsolute(io, path, opts);
    return std.Io.Dir.cwd().createFile(io, path, opts);
}

fn fileExists(io: std.Io, path: []const u8) bool {
    const f = openFileFlex(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

fn copyFileVerbatim(io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    const src = try openFileFlex(io, src_path, .{});
    defer src.close(io);
    const dst = try createFileFlex(io, dst_path, .{ .truncate = true });
    defer dst.close(io);
    var buf: [256 * 1024]u8 = undefined;
    var off: u64 = 0;
    while (true) {
        const n = try src.readPositionalAll(io, &buf, off);
        if (n == 0) break;
        try dst.writeStreamingAll(io, buf[0..n]);
        off += n;
        if (n < buf.len) break;
    }
}

fn readF32FieldOpt(allocator: Allocator, sr: *shards.SourceReader, name: []const u8) !?[]f32 {
    const f = sr.getField(name) orelse return null;
    const raw = try sr.readField(allocator, f);
    defer allocator.free(raw);
    return try q4_model.decodeTensorToF32(allocator, f.dtype, raw);
}

fn readF32FieldReq(allocator: Allocator, sr: *shards.SourceReader, name: []const u8) ![]f32 {
    return (try readF32FieldOpt(allocator, sr, name)) orelse {
        std.debug.print("qad-inkling2: missing required tensor {s}\n", .{name});
        return error.MissingTensor;
    };
}

/// Writes `model.safetensors.index.json` across every emitted main shard in
/// `out_dir`, explicitly excluding the standalone `mtp.safetensors` companion
/// shard (which Inkling's DSpark path loads separately and the main model
/// loader rejects as unmapped).
pub fn writeMainSafetensorsIndex(
    allocator: Allocator,
    io: std.Io,
    out_dir: []const u8,
) !usize {
    var dir = if (std.fs.path.isAbsolute(out_dir))
        try std.Io.Dir.openDirAbsolute(io, out_dir, .{ .iterate = true })
    else
        try std.Io.Dir.cwd().openDir(io, out_dir, .{ .iterate = true });
    defer dir.close(io);

    var shard_names = std.ArrayList([]u8).empty;
    defer {
        for (shard_names.items) |nm| allocator.free(nm);
        shard_names.deinit(allocator);
    }

    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (std.mem.eql(u8, entry.name, "mtp.safetensors")) continue;
        try shard_names.append(allocator, try allocator.dupe(u8, entry.name));
    }
    std.mem.sort([]u8, shard_names.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);

    var total_size: u64 = 0;
    var wm_entries = std.ArrayList(struct { key: []u8, shard: []const u8 }).empty;
    defer {
        for (wm_entries.items) |e| allocator.free(e.key);
        wm_entries.deinit(allocator);
    }

    for (shard_names.items) |sname| {
        const spath = try std.fs.path.join(allocator, &.{ out_dir, sname });
        defer allocator.free(spath);
        var s_reader = try shards.SourceReader.open(allocator, io, spath, .{});
        defer s_reader.deinit();
        for (s_reader.names()) |tname| {
            const f = s_reader.getField(tname) orelse continue;
            total_size += f.data_len;
            try wm_entries.append(allocator, .{ .key = try allocator.dupe(u8, tname), .shard = sname });
        }
    }

    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };
    try jw.beginObject();
    try jw.objectField("metadata");
    try jw.beginObject();
    try jw.objectField("total_size");
    try jw.write(total_size);
    try jw.endObject();
    try jw.objectField("weight_map");
    try jw.beginObject();
    for (wm_entries.items) |e| {
        try jw.objectField(e.key);
        try jw.write(e.shard);
    }
    try jw.endObject();
    try jw.endObject();

    const idx_path = try std.fs.path.join(allocator, &.{ out_dir, shards.INDEX_FILE_NAME });
    defer allocator.free(idx_path);
    const f_out = if (std.fs.path.isAbsolute(idx_path))
        try std.Io.Dir.createFileAbsolute(io, idx_path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, idx_path, .{});
    defer f_out.close(io);
    try f_out.writeStreamingAll(io, out.written());
    return wm_entries.items.len;
}

/// Preserves MTP/DSpark weights verbatim into `out_dir/mtp.safetensors`:
/// first tries indexed `mtp.*` tensors (via `qad_qwen4_engine.exportMtpShard`);
/// if absent, checks for the standalone unindexed `model_dir/mtp.safetensors`
/// shipped by `thinkingmachines/Inkling-2-Mini` and copies it byte-exact.
pub fn preserveMtpCompanion(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    model_dir: []const u8,
    out_dir: []const u8,
) !bool {
    if (try q4_engine.exportMtpShard(allocator, io, sr, out_dir)) return true;

    const src_mtp = try std.fs.path.join(allocator, &.{ model_dir, "mtp.safetensors" });
    defer allocator.free(src_mtp);
    if (!fileExists(io, src_mtp)) return false;

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const dst_mtp = try std.fs.path.join(allocator, &.{ out_dir, "mtp.safetensors" });
    defer allocator.free(dst_mtp);
    try copyFileVerbatim(io, src_mtp, dst_mtp);
    return true;
}

/// Exports all non-expert, non-vision, non-MTP text tensors into
/// `out_dir/static.safetensors`:
/// - Core safe dense attention + `lm_head` linears (`i2_cfg.isPlain8DenseProjection`)
///   are quantized to canonical `hi2v7` `plain8` (`cid=23`, `rot_in=128`, `rot_out=1`,
///   `k_out=0`, `blk_k=0`), emitting `{prefix}.hi2v7_{codes,row_scale,uniform_cid}`
///   (`U32`/`F32`/`U8=[23]`) and omitting the legacy BF16 `{prefix}.weight`.
///   Non-16-aligned `rows` (e.g. `model.llm.unembed.weight` `[200058, 2304]`) are
///   zero-padded to the next multiple of `16` (`200064`) with zero `row_scale` on pad rows.
/// - All other non-expert text tensors (embeddings, norms, routers, `attn_res`,
///   `middle_cycle_cross_pass*`, loop `controllers.*`, `*_sconv.*`, `wr_du`,
///   `attn_sink_proj`, `rel_logits_proj`, `*_l2_clip.scale`) are copied verbatim.
pub fn exportStaticTextShard(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    out_dir: []const u8,
) !usize {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var fields = std.ArrayList(sw.Field).empty;
    var owned_bufs = std.ArrayList([]u8).empty;
    var owned_shapes = std.ArrayList([]usize).empty;
    var n_logical: usize = 0;

    for (sr.names()) |name| {
        if (!i2_cfg.isFrozenBodyProjection(name)) continue;
        if (std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "visual.")) continue;
        if (std.mem.startsWith(u8, name, "mtp.")) continue;

        const f = sr.getField(name) orelse continue;
        if (i2_cfg.isPlain8DenseProjection(name) and f.shape.len == 2 and std.mem.endsWith(u8, name, ".weight")) {
            const rows: usize = f.shape[0];
            const cols: usize = f.shape[1];
            const raw = try sr.readField(arena, f);
            const wf = try q4_model.decodeTensorToF32(arena, f.dtype, raw);
            const padded_rows: usize = std.mem.alignForward(usize, rows, 16);
            const src_f32: []const f32 = if (padded_rows == rows) wf else blk: {
                const pad = try arena.alloc(f32, padded_rows * cols);
                @memset(pad, 0.0);
                @memcpy(pad[0 .. rows * cols], wf);
                break :blk pad;
            };
            var enc = try q4_model.quantizeDensePlain8V7(arena, src_f32, @intCast(padded_rows), @intCast(cols));
            defer enc.deinit(arena);
            const prefix = name[0 .. name.len - ".weight".len];
            try q4_model.appendPlain8FieldsV7(arena, &fields, &owned_bufs, &owned_shapes, prefix, &enc);
            n_logical += 1;
            continue;
        }

        const dn = try arena.dupe(u8, name);
        const raw = try sr.readField(arena, f);
        const ds = try arena.dupe(usize, f.shape);
        try fields.append(arena, .{ .name = dn, .dtype = f.dtype, .shape = ds, .data = raw });
        n_logical += 1;
    }
    if (fields.items.len == 0) return 0;

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const out_path = try std.fs.path.join(arena, &.{ out_dir, "static.safetensors" });
    try sw.write(arena, io, out_path, fields.items);
    return n_logical;
}

/// Loads a dense projection for the calibration forward pass from the exported
/// `static.safetensors` `hi2v7` `plain8` tensors (exact weights served at runtime),
/// falling back to the raw BF16/F16/F32 source tensor if not `plain8`-encoded.
fn readStaticPlain8OrF32(
    allocator: Allocator,
    static_sr: *shards.SourceReader,
    src_sr: *shards.SourceReader,
    prefix: []const u8,
) ![]f32 {
    var kbuf: [256]u8 = undefined;
    const codes_k = try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_codes", .{prefix});
    if (static_sr.getField(codes_k)) |_| {
        const cb = try static_sr.readByName(allocator, codes_k);
        defer allocator.free(cb);
        const rs_k = try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_row_scale", .{prefix});
        const rsf = static_sr.getField(rs_k) orelse return error.MissingTensor;
        const rsb = try static_sr.readField(allocator, rsf);
        defer allocator.free(rsb);
        const rs = try q4_model.decodeTensorToF32(allocator, rsf.dtype, rsb);
        defer allocator.free(rs);
        const cid_k = try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_uniform_cid", .{prefix});
        const cidb = try static_sr.readByName(allocator, cid_k);
        defer allocator.free(cidb);
        if (cidb.len != 1 or cidb[0] != i2_cfg.CID_PLAIN8) return error.InvalidPlain8CodecId;
        const wt_k = try std.fmt.bufPrint(&kbuf, "{s}.weight", .{prefix});
        const src_f = src_sr.getField(wt_k) orelse return error.MissingTensor;
        if (src_f.shape.len != 2) return error.InvalidHi2V7Shape;
        const orig_rows: usize = src_f.shape[0];
        const cols: usize = src_f.shape[1];
        const padded_rows: usize = rs.len;
        const codes = try allocator.alloc(u32, cb.len / 4);
        defer allocator.free(codes);
        for (codes, 0..) |*w, i| w.* = std.mem.readInt(u32, cb[i * 4 ..][0..4], .little);
        const full = try allocator.alloc(f32, padded_rows * cols);
        defer if (padded_rows != orig_rows) allocator.free(full);
        const enc = q4_model.Plain8DenseV7{
            .rows = @intCast(padded_rows),
            .cols = @intCast(cols),
            .codes = codes,
            .row_scale = rs,
        };
        try q4_model.dequantizePlain8DenseV7Into(allocator, &enc, full);
        if (padded_rows == orig_rows) return full;
        const out = try allocator.alloc(f32, orig_rows * cols);
        @memcpy(out, full[0 .. orig_rows * cols]);
        return out;
    }
    const wt_k = try std.fmt.bufPrint(&kbuf, "{s}.weight", .{prefix});
    return readF32FieldReq(allocator, src_sr, wt_k);
}

/// Copies Inkling-2-Mini tokenizer/generation metadata files into `out_dir`.
/// Explicitly omits `config.json` (rewritten with HI2 v7.0 `quantization_config`)
/// and `hf_quant_config.json` (describes stock NVFP4/MXFP8, no longer valid).
pub fn copyInklingMetadataFiles(
    allocator: Allocator,
    io: std.Io,
    src_dir: []const u8,
    dst_dir: []const u8,
) !void {
    const names = [_][]const u8{
        "tokenizer.json",
        "tokenizer-compat/tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "processor_config.json",
        "tiktoken/tokenizer.model",
    };
    for (names) |nm| {
        const sp = try std.fs.path.join(allocator, &.{ src_dir, nm });
        defer allocator.free(sp);
        if (!fileExists(io, sp)) continue;
        const dp = try std.fs.path.join(allocator, &.{ dst_dir, nm });
        defer allocator.free(dp);
        if (std.fs.path.dirname(dp)) |parent| {
            try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        try copyFileVerbatim(io, sp, dp);
    }
}

/// Decodes one routed expert's fused `w13` (`[2*I, H]`, contiguous `[gate; up]` rows)
/// and `w2` (`[H, I]`) from `dsv_source.Source` (handles NVFP4, MXFP8, and BF16/F16/F32).
pub fn decodeExpertPairF32(
    allocator: Allocator,
    src: *const dsv_source.Source,
    layer_idx: usize,
    expert_idx: usize,
    inter: usize,
    hidden: usize,
) !struct { w13: []f32, w2: []f32 } {
    const ev = try src.expert(layer_idx, expert_idx);
    var w1 = try ev.decode(.w1, allocator);
    defer w1.deinit();
    var w3 = try ev.decode(.w3, allocator);
    defer w3.deinit();
    var w2 = try ev.decode(.w2, allocator);
    errdefer w2.deinit();

    if (w1.rows != inter or w1.cols != hidden or w3.rows != inter or w3.cols != hidden) {
        return error.ExpertShapeMismatch;
    }
    if (w2.rows != hidden or w2.cols != inter) return error.ExpertShapeMismatch;

    const w13 = try allocator.alloc(f32, 2 * inter * hidden);
    errdefer allocator.free(w13);
    @memcpy(w13[0 .. inter * hidden], w1.data);
    @memcpy(w13[inter * hidden ..][0 .. inter * hidden], w3.data);
    const w2_out = try allocator.dupe(f32, w2.data);
    w2.deinit();
    return .{ .w13 = w13, .w2 = w2_out };
}

/// Writes one layer's quantized routed experts into `out_dir/layer_{l:02}.safetensors`
/// using the canonical `L{l}.moe.e{e}.{w13,w2}.hi2v7_*` tensor schema.
pub fn writeLayerShardV7(
    allocator: Allocator,
    io: std.Io,
    out_dir: []const u8,
    layer_idx: usize,
    enc_w13s: []const hi2_v7_quant.MatrixEncodedV7,
    enc_w2s: []const hi2_v7_quant.MatrixEncodedV7,
) !void {
    if (enc_w13s.len != enc_w2s.len) return error.LengthMismatch;
    // Per-shard arena avoids the pre-existing alignment mismatch in
    // q4_model.appendEncodedFieldsV7 (stores `[]usize` shapes via `sliceAsBytes`).
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var fields = std.ArrayList(sw.Field).empty;
    var owned_bufs = std.ArrayList([]u8).empty;
    var owned_shapes = std.ArrayList([]usize).empty;

    for (0..enc_w13s.len) |ei| {
        const p13 = try std.fmt.allocPrint(arena, "L{d}.moe.e{d}.w13", .{ layer_idx, ei });
        const p2 = try std.fmt.allocPrint(arena, "L{d}.moe.e{d}.w2", .{ layer_idx, ei });
        try q4_model.appendEncodedFieldsV7(arena, &fields, &owned_bufs, &owned_shapes, p13, &enc_w13s[ei]);
        try q4_model.appendEncodedFieldsV7(arena, &fields, &owned_bufs, &owned_shapes, p2, &enc_w2s[ei]);
    }
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const out_shard = try std.fmt.allocPrint(arena, "{s}/layer_{d:0>2}.safetensors", .{ out_dir, layer_idx });
    try sw.write(arena, io, out_shard, fields.items);
}

/// Counts how many visits each physical layer receives in the Inkling-2 schedule.
pub fn countVisitsPerLayer(allocator: Allocator, cfg: i2_cfg.Config) ![]usize {
    const sched = try cfg.buildVisitSchedule(allocator);
    defer allocator.free(sched);
    const counts = try allocator.alloc(usize, cfg.num_hidden_layers);
    @memset(counts, 0);
    for (sched) |v| counts[v.layer_idx] += 1;
    return counts;
}

/// Evaluates one Inkling-2-Mini HI2 v7 quantized expert pair forward using softcapped SwiGLU
/// (`mlp_gate_softcap`, `mlp_up_softcap`), reusing `qad_qwen4_layer.QuantExpertProj`.
pub fn forwardQuantExpertSoftcap(
    allocator: Allocator,
    w13: *const q4_layer.QuantExpertProj,
    w2: *const q4_layer.QuantExpertProj,
    x: []const f32,
    out: []f32,
    m: usize,
    gate_cap: f32,
    up_cap: f32,
    rfs_a: f64,
) !void {
    const inter = w2.cols;
    const gu = try allocator.alloc(f32, m * 2 * inter);
    defer allocator.free(gu);
    const mid = try allocator.alloc(f32, m * inter);
    defer allocator.free(mid);
    try w13.forwardBatch(allocator, x, m, gu, null, null, rfs_a);
    i2_ops.softcappedSwiGluForwardSplit(gu, mid, m, inter, gate_cap, up_cap);
    try w2.forwardBatch(allocator, mid, m, out, null, null, rfs_a);
}

/// Evaluates normalized MSE (and optional exact analytic `row_scale` gradients
/// with softcapped SwiGLU backward) across a microbatch of pooled `(seq, visit)`
/// samples using the persistent `qad_pool` + SIMD + optional Metal accelerator
/// (`evalSoftcapMoeMicrobatchWs`). Preserves the exact standalone signature for
/// callers and unit tests; `plain8` experts stay strictly frozen (`isTrainable() == false`).
pub fn evalSoftcapMoeMicrobatch(
    allocator: Allocator,
    pairs: []q4_layer.QuantExpertPair,
    samples: []const MoeVisitSample,
    sample_idxs: []const usize,
    gate_cap: f32,
    up_cap: f32,
    rfs_a: f64,
    loss_scale: f64,
    do_backward: bool,
) !f64 {
    var ws = InklingQadWorkspace{ .w13_cache_max_bytes = 0, .allow_metal = false };
    defer ws.deinit(allocator);
    return evalSoftcapMoeMicrobatchWs(allocator, &ws, pairs, samples, sample_idxs, null, gate_cap, up_cap, rfs_a, loss_scale, do_backward);
}

/// Reusable workspace for Inkling-2 routed MoE QAD (`qad_inkling2_engine.zig`).
/// Supports:
/// - Full-layer frozen `w13` `gu_raw` (+ additive `out_term` for `k_out > 0`) caching
///   up to `w13_cache_max_bytes` (default `2 GiB`, graceful OOM fallback to per-microbatch).
/// - Streaming per-microbatch parallel `w13` compute via `qad_pool.parallelDispatch`
///   when full-layer cache exceeds the cap (e.g. `768 x 2048` looped calibration).
/// - Orthogonal `OUTER_SVH` target transform for `w2` (`rot_out = 128` -> rotate `y_target`
///   once via `FWHT_128`, eliminating all per-step `w2` output FWHTs on CPU and Metal).
/// - Single-command-buffer Metal offload via `qad_qwen4_metal.zig` (`HI2_QAD_METAL=auto|0|1`).
/// - Zero per-step heap allocations across all QAD steps and eval passes.
pub const InklingQadWorkspace = struct {
    pub const DEFAULT_W13_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;

    const WorkerScratch = struct {
        x_e: []f32 = &.{},
        x_q: []f32 = &.{},
        gu_tmp: []f32 = &.{},
        mid_e: []f32 = &.{},
        mid_q: []f32 = &.{},
        mid_g: []f32 = &.{},
        y_e: []f32 = &.{},
        gy_sc: []f32 = &.{},
        g_mid: []f32 = &.{},
        sgn_h: []f32 = &.{},
        sgn_i: []f32 = &.{},
        acc_g13: []f64 = &.{},
        acc_u13: []f64 = &.{},
        acc_rs2: []f64 = &.{},

        fn deinit(self: *WorkerScratch, allocator: Allocator) void {
            inline for (.{ "x_e", "x_q", "gu_tmp", "mid_e", "mid_q", "mid_g", "y_e", "gy_sc", "g_mid", "sgn_h", "sgn_i" }) |f| {
                const s = @field(self, f);
                if (s.len > 0) allocator.free(s);
                @field(self, f) = &.{};
            }
            inline for (.{ "acc_g13", "acc_u13", "acc_rs2" }) |f| {
                const s = @field(self, f);
                if (s.len > 0) allocator.free(s);
                @field(self, f) = &.{};
            }
        }
    };

    w13_cache_max_bytes: usize = DEFAULT_W13_CACHE_MAX_BYTES,
    allow_metal: bool = true,
    use_metal_override: ?bool = null,

    // Shared per-layer metadata/cache.
    cache_inited: bool = false,
    full_cache_valid: bool = false,
    any_w13_outliers: bool = false,
    w13_same_rot_in: bool = false,
    w13_rot_out_plain: bool = false,
    w2_same_rot_in: bool = false,
    w2_same_rot_out: bool = false,
    w2_rot_out: u16 = 1,
    w2_no_out_strip: bool = false,
    w13_gu_raw: []f32 = &.{},
    w13_out_term: []f32 = &.{},
    cache_seq_len: usize = 0,
    cache_top_k: usize = 0,
    cache_inter2: usize = 0,
    sgn_o_w2: []f32 = &.{},

    // Microbatch-reusable buffers.
    counts: []usize = &.{},
    offsets: []usize = &.{},
    cursors: []usize = &.{},
    tok_idx: []u32 = &.{},
    pair_src: []u32 = &.{},
    pair_exp: []u32 = &.{},
    pair_rw: []f32 = &.{},
    tok_dst_p: []u32 = &.{},
    tok_exp: []u32 = &.{},
    tok_rw: []f32 = &.{},
    denoms: []f64 = &.{},
    alpha_sum: []f32 = &.{},
    y_star_rot: []f32 = &.{},
    y_pred: []f32 = &.{},
    g_rs: []f32 = &.{},
    gu_batch: []f32 = &.{},
    ot_batch: []f32 = &.{},
    y_raw_save: []f32 = &.{},
    mid_g_save: []f32 = &.{},
    tiles: []q4_metal.TileDesc = &.{},
    w13_rs: []f32 = &.{},
    w2_rs: []f32 = &.{},
    w13_grad: []f32 = &.{},
    w2_grad: []f32 = &.{},
    workers: []WorkerScratch = &.{},
    metal_state: q4_metal.MetalQadState = .{},

    fn ensureSlice(comptime T: type, allocator: Allocator, slice: *[]T, need: usize) !void {
        if (slice.len >= need) return;
        const next = try allocator.alloc(T, @max(need, 1));
        if (slice.len > 0) allocator.free(slice.*);
        slice.* = next;
    }

    pub fn deinit(self: *InklingQadWorkspace, allocator: Allocator) void {
        self.metal_state.deinit();
        for (self.workers) |*w| w.deinit(allocator);
        if (self.workers.len > 0) allocator.free(self.workers);
        inline for (.{ "w13_gu_raw", "w13_out_term", "sgn_o_w2", "pair_rw", "tok_rw", "alpha_sum", "y_star_rot", "y_pred", "g_rs", "gu_batch", "ot_batch", "y_raw_save", "mid_g_save", "w13_rs", "w2_rs", "w13_grad", "w2_grad" }) |f| {
            const s = @field(self, f);
            if (s.len > 0) allocator.free(s);
        }
        inline for (.{ "counts", "offsets", "cursors" }) |f| {
            const s = @field(self, f);
            if (s.len > 0) allocator.free(s);
        }
        inline for (.{ "tok_idx", "pair_src", "pair_exp", "tok_dst_p", "tok_exp" }) |f| {
            const s = @field(self, f);
            if (s.len > 0) allocator.free(s);
        }
        if (self.denoms.len > 0) allocator.free(self.denoms);
        if (self.tiles.len > 0) allocator.free(self.tiles);
        self.* = .{};
    }

    fn ensureWorkers(self: *InklingQadWorkspace, allocator: Allocator, n_workers: usize, chunk_cap: usize, h: usize, inter: usize) !void {
        if (self.workers.len < n_workers) {
            const next = try allocator.alloc(WorkerScratch, n_workers);
            for (0..self.workers.len) |i| next[i] = self.workers[i];
            for (self.workers.len..n_workers) |i| next[i] = .{};
            if (self.workers.len > 0) allocator.free(self.workers);
            self.workers = next;
        }
        const inter2 = 2 * inter;
        for (self.workers[0..n_workers]) |*w| {
            try ensureSlice(f32, allocator, &w.x_e, chunk_cap * h);
            try ensureSlice(f32, allocator, &w.x_q, chunk_cap * h);
            try ensureSlice(f32, allocator, &w.gu_tmp, chunk_cap * inter2);
            try ensureSlice(f32, allocator, &w.mid_e, chunk_cap * inter);
            try ensureSlice(f32, allocator, &w.mid_q, chunk_cap * inter);
            try ensureSlice(f32, allocator, &w.mid_g, chunk_cap * inter);
            try ensureSlice(f32, allocator, &w.y_e, chunk_cap * h);
            try ensureSlice(f32, allocator, &w.gy_sc, chunk_cap * h);
            try ensureSlice(f32, allocator, &w.g_mid, chunk_cap * inter);
            if (w.sgn_h.len < h) {
                try ensureSlice(f32, allocator, &w.sgn_h, h);
                q4_layer.fillSignTable(w.sgn_h[0..h], hi2_v6.SEED_COL, 0);
            }
            if (w.sgn_i.len < inter) {
                try ensureSlice(f32, allocator, &w.sgn_i, inter);
                q4_layer.fillSignTable(w.sgn_i[0..inter], hi2_v6.SEED_COL, 0);
            }
            try ensureSlice(f64, allocator, &w.acc_g13, inter);
            try ensureSlice(f64, allocator, &w.acc_u13, inter);
            try ensureSlice(f64, allocator, &w.acc_rs2, h);
        }
    }

    fn inspectLayerGeometry(self: *InklingQadWorkspace, allocator: Allocator, pairs: []const q4_layer.QuantExpertPair) !void {
        if (self.cache_inited or pairs.len == 0) return;
        const h = pairs[0].w2.rows;
        const r13 = pairs[0].w13.rot_in;
        const r2i = pairs[0].w2.rot_in;
        const r2o = pairs[0].w2.rot_out;
        var any_out = false;
        var same_r13 = true;
        var r13_plain = true;
        var same_r2i = true;
        var same_r2o = true;
        var no_w2_out = true;
        for (pairs) |*ep| {
            if (ep.w13.out_idx.len > 0) any_out = true;
            if (ep.w13.rot_in != r13) same_r13 = false;
            if (ep.w13.rot_out > 1) r13_plain = false;
            if (ep.w2.rot_in != r2i) same_r2i = false;
            if (ep.w2.rot_out != r2o) same_r2o = false;
            if (ep.w2.out_idx.len > 0) no_w2_out = false;
        }
        self.any_w13_outliers = any_out;
        self.w13_same_rot_in = same_r13;
        self.w13_rot_out_plain = r13_plain;
        self.w2_same_rot_in = same_r2i;
        self.w2_same_rot_out = same_r2o;
        self.w2_rot_out = r2o;
        self.w2_no_out_strip = no_w2_out;
        if (same_r2o and r2o > 1) {
            try ensureSlice(f32, allocator, &self.sgn_o_w2, h);
            q4_layer.fillSignTable(self.sgn_o_w2[0..h], hi2_v6.SEED_ROW_V6, 0);
        }
        self.cache_inited = true;
    }

    /// Precomputes frozen `w13` `gu_raw` (+ additive `out_term`) across ALL pooled samples
    /// when total footprint fits `w13_cache_max_bytes` (graceful OOM fallback to streaming).
    pub fn tryBuildFullW13Cache(
        self: *InklingQadWorkspace,
        allocator: Allocator,
        pairs: []const q4_layer.QuantExpertPair,
        source: PooledVisitSource,
        ordered_idxs: []const usize,
    ) !void {
        try self.inspectLayerGeometry(allocator, pairs);
        if (self.full_cache_valid or self.w13_cache_max_bytes == 0 or pairs.len == 0 or !self.w13_rot_out_plain) return;
        const h = pairs[0].w2.rows;
        const inter = pairs[0].w2.cols;
        const inter2 = 2 * inter;
        const n_exp = pairs.len;
        const n_samples = ordered_idxs.len;
        const seq_len = source.seq_len;
        const top_k = source.top_k;
        const total_tok = std.math.mul(usize, n_samples, seq_len) catch return;
        const total_pairs = std.math.mul(usize, total_tok, top_k) catch return;
        const gu_elems = std.math.mul(usize, total_pairs, inter2) catch return;
        const gu_bytes_one = std.math.mul(usize, gu_elems, @sizeOf(f32)) catch return;
        const gu_bytes_tot = if (self.any_w13_outliers) (std.math.mul(usize, gu_bytes_one, 2) catch std.math.maxInt(usize)) else gu_bytes_one;
        if (gu_bytes_tot > self.w13_cache_max_bytes) return;

        self.w13_gu_raw = allocator.alloc(f32, gu_elems) catch return;
        errdefer {
            allocator.free(self.w13_gu_raw);
            self.w13_gu_raw = &.{};
        }
        if (self.any_w13_outliers) {
            self.w13_out_term = allocator.alloc(f32, gu_elems) catch {
                allocator.free(self.w13_gu_raw);
                self.w13_gu_raw = &.{};
                return;
            };
        }
        errdefer if (self.w13_out_term.len > 0) {
            allocator.free(self.w13_out_term);
            self.w13_out_term = &.{};
        };

        const x_one = try allocator.alloc(f32, seq_len * h);
        defer allocator.free(x_one);
        const rids_one = try allocator.alloc(u16, seq_len * top_k);
        defer allocator.free(rids_one);
        const rwts_one = try allocator.alloc(f32, seq_len * top_k);
        defer allocator.free(rwts_one);
        const s_cnt = try allocator.alloc(usize, n_exp);
        defer allocator.free(s_cnt);
        const s_off = try allocator.alloc(usize, n_exp + 1);
        defer allocator.free(s_off);
        const s_cur = try allocator.alloc(usize, n_exp);
        defer allocator.free(s_cur);
        const s_sp = try allocator.alloc(u32, seq_len * top_k);
        defer allocator.free(s_sp);
        const s_tok = try allocator.alloc(u32, seq_len * top_k);
        defer allocator.free(s_tok);

        const chunk_cap: usize = @min(seq_len * top_k, @as(usize, 512));
        const n_workers: usize = if (n_exp >= 16 and seq_len >= 64) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
        try self.ensureWorkers(allocator, n_workers, chunk_cap, h, inter);

        for (ordered_idxs, 0..) |raw_idx, si| {
            try source.read_x_fn(source.ctx, raw_idx, x_one);
            try source.read_route_fn(source.ctx, raw_idx, rids_one, rwts_one);
            @memset(s_cnt, 0);
            for (rids_one) |eid| s_cnt[eid] += 1;
            s_off[0] = 0;
            for (0..n_exp) |e| s_off[e + 1] = s_off[e] + s_cnt[e];
            @memcpy(s_cur, s_off[0..n_exp]);
            const base_p = si * seq_len * top_k;
            for (0..seq_len) |t| {
                for (0..top_k) |k| {
                    const p = t * top_k + k;
                    const e = rids_one[p];
                    const dst = s_cur[e];
                    s_cur[e] = dst + 1;
                    s_sp[dst] = @intCast(base_p + p);
                    s_tok[dst] = @intCast(t);
                }
            }
            const PreCtx = struct {
                pairs: []const q4_layer.QuantExpertPair,
                x_one: []const f32,
                s_cnt: []const usize,
                s_off: []const usize,
                s_sp: []const u32,
                s_tok: []const u32,
                workers: []WorkerScratch,
                gu_raw: []f32,
                out_term: []f32,
                any_out: bool,
                h: usize,
                inter: usize,
                chunk_cap: usize,
                next_exp: std.atomic.Value(usize) = .init(0),

                fn dispatch(raw: *anyopaque, wi: usize, _: usize) void {
                    const c: *@This() = @ptrCast(@alignCast(raw));
                    const w = &c.workers[wi];
                    const hh = c.h;
                    const i2_c = 2 * c.inter;
                    while (true) {
                        const e = c.next_exp.fetchAdd(1, .monotonic);
                        if (e >= c.pairs.len) break;
                        const cnt_e = c.s_cnt[e];
                        if (cnt_e == 0) continue;
                        const s0 = c.s_off[e];
                        const ep = &c.pairs[e].w13;
                        var off: usize = 0;
                        while (off < cnt_e) {
                            const m = @min(c.chunk_cap, cnt_e - off);
                            for (0..m) |i| {
                                const t: usize = c.s_tok[s0 + off + i];
                                @memcpy(w.x_e[i * hh ..][0..hh], c.x_one[t * hh ..][0..hh]);
                            }
                            @memcpy(w.x_q[0 .. m * hh], w.x_e[0 .. m * hh]);
                            q4_layer.forwardFwhtRowsWithSignsF32(w.x_q[0 .. m * hh], m, hh, ep.rot_in, w.sgn_h[0..hh]);
                            q4_ops.rfsActPertokForwardNoGradFast(w.x_q[0 .. m * hh], m, hh, w.x_q[0 .. m * hh]);
                            q4_ops.matmulNt(w.x_q[0 .. m * hh], ep.q_unit, w.gu_tmp[0 .. m * i2_c], m, i2_c, hh);
                            for (0..m) |i| {
                                const sp: usize = c.s_sp[s0 + off + i];
                                @memcpy(c.gu_raw[sp * i2_c ..][0..i2_c], w.gu_tmp[i * i2_c ..][0..i2_c]);
                            }
                            if (c.any_out) {
                                if (ep.out_idx.len > 0) {
                                    const k_out = ep.out_idx.len;
                                    for (0..m) |i| {
                                        const sp: usize = c.s_sp[s0 + off + i];
                                        const xt = w.x_e[i * hh ..][0..hh];
                                        const ot = c.out_term[sp * i2_c ..][0..i2_c];
                                        for (0..i2_c) |r| {
                                            const sc = ep.out_scale[r];
                                            var acc: f32 = 0.0;
                                            for (ep.out_idx, 0..) |col, j| {
                                                acc += xt[col] * @as(f32, @floatFromInt(ep.out_w[r * k_out + j]));
                                            }
                                            ot[r] = acc * sc;
                                        }
                                    }
                                } else {
                                    for (0..m) |i| {
                                        const sp: usize = c.s_sp[s0 + off + i];
                                        @memset(c.out_term[sp * i2_c ..][0..i2_c], 0.0);
                                    }
                                }
                            }
                            off += m;
                        }
                    }
                }
            };
            var pctx = PreCtx{
                .pairs = pairs,
                .x_one = x_one,
                .s_cnt = s_cnt,
                .s_off = s_off,
                .s_sp = s_sp,
                .s_tok = s_tok,
                .workers = self.workers[0..n_workers],
                .gu_raw = self.w13_gu_raw,
                .out_term = self.w13_out_term,
                .any_out = self.any_w13_outliers,
                .h = h,
                .inter = inter,
                .chunk_cap = chunk_cap,
            };
            qad_pool.parallelDispatch(n_workers, &pctx, PreCtx.dispatch);
        }
        self.cache_seq_len = seq_len;
        self.cache_top_k = top_k;
        self.cache_inter2 = inter2;
        self.full_cache_valid = true;
    }
};

/// Fast workspace-backed softcapped MoE forward/backward step using:
/// - Full-layer cached `w13` `gu_raw` (+ `out_term`) OR streaming parallel `qad_pool` `w13`,
/// - Orthogonal `OUTER_SVH` target rotation for `w2` (`rot_out = 128`),
/// - Single-command-buffer Metal offload (`qad_qwen4_metal.zig`) when eligible,
/// - Persistent `qad_pool.parallelDispatch` + SIMD + `fastCosPiNormPlusIntVec8` CPU fallback.
pub fn evalSoftcapMoeMicrobatchWs(
    allocator: Allocator,
    ws: *InklingQadWorkspace,
    pairs: []q4_layer.QuantExpertPair,
    samples: []const MoeVisitSample,
    sample_idxs: []const usize,
    raw_sample_idxs: ?[]const usize,
    gate_cap: f32,
    up_cap: f32,
    rfs_a: f64,
    loss_scale: f64,
    do_backward: bool,
) !f64 {
    if (sample_idxs.len == 0 or pairs.len == 0) return 0.0;
    try ws.inspectLayerGeometry(allocator, pairs);
    const h = pairs[0].w2.rows;
    const inter = pairs[0].w2.cols;
    const inter2 = 2 * inter;
    const n_exp = pairs.len;
    const seq_len = samples[sample_idxs[0]].seq_len;
    const top_k = samples[sample_idxs[0]].top_k;
    for (sample_idxs[1..]) |si| {
        if (samples[si].seq_len != seq_len or samples[si].top_k != top_k) return error.InvalidLayerInputs;
    }
    const n_b = sample_idxs.len;
    const total_tok = n_b * seq_len;
    const total_pairs = total_tok * top_k;
    if (total_pairs == 0) return 0.0;

    // 1. Pre-allocate reusable CSR + target buffers (zero heap churn across steps).
    try InklingQadWorkspace.ensureSlice(usize, allocator, &ws.counts, n_exp);
    try InklingQadWorkspace.ensureSlice(usize, allocator, &ws.offsets, n_exp + 1);
    try InklingQadWorkspace.ensureSlice(usize, allocator, &ws.cursors, n_exp);
    try InklingQadWorkspace.ensureSlice(u32, allocator, &ws.tok_idx, total_pairs);
    try InklingQadWorkspace.ensureSlice(u32, allocator, &ws.pair_src, total_pairs);
    try InklingQadWorkspace.ensureSlice(u32, allocator, &ws.pair_exp, total_pairs);
    try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.pair_rw, total_pairs);
    try InklingQadWorkspace.ensureSlice(u32, allocator, &ws.tok_dst_p, total_pairs);
    try InklingQadWorkspace.ensureSlice(u32, allocator, &ws.tok_exp, total_pairs);
    try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.tok_rw, total_pairs);
    try InklingQadWorkspace.ensureSlice(f64, allocator, &ws.denoms, n_b);
    try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.alpha_sum, total_tok);
    try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.y_star_rot, total_tok * h);

    const counts = ws.counts[0..n_exp];
    const offsets = ws.offsets[0 .. n_exp + 1];
    const cursors = ws.cursors[0..n_exp];
    const tok_idx = ws.tok_idx[0..total_pairs];
    const pair_src = ws.pair_src[0..total_pairs];
    const pair_exp = ws.pair_exp[0..total_pairs];
    const pair_rw = ws.pair_rw[0..total_pairs];
    const tok_dst_p = ws.tok_dst_p[0..total_pairs];
    const tok_exp = ws.tok_exp[0..total_pairs];
    const tok_rw = ws.tok_rw[0..total_pairs];
    const denoms = ws.denoms[0..n_b];
    const alpha_sum = ws.alpha_sum[0..total_tok];
    const y_star_rot = ws.y_star_rot[0 .. total_tok * h];

    const use_full_cache = ws.full_cache_valid and raw_sample_idxs != null and ws.cache_seq_len == seq_len and ws.cache_top_k == top_k and ws.cache_inter2 == inter2;
    const use_fast_w2_ortho = ws.w13_rot_out_plain and ws.w2_same_rot_out and ws.w2_no_out_strip;

    @memset(counts, 0);
    for (sample_idxs, 0..) |si, bi| {
        const s = samples[si];
        var tgt_sq: f64 = 0.0;
        const ys_dst = y_star_rot[bi * seq_len * h ..][0 .. seq_len * h];
        const V8 = @Vector(8, f32);
        var sq_v: @Vector(4, f64) = @splat(0.0);
        var i: usize = 0;
        while (i + 8 <= seq_len * h) : (i += 8) {
            const v: V8 = s.y_target[i..][0..8].*;
            ys_dst[i..][0..8].* = v;
            const va: [8]f32 = v;
            const v0: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), va[0..4].*));
            const v1: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), va[4..8].*));
            sq_v += v0 * v0 + v1 * v1;
        }
        tgt_sq = @reduce(.Add, sq_v);
        while (i < seq_len * h) : (i += 1) {
            ys_dst[i] = s.y_target[i];
            tgt_sq += @as(f64, s.y_target[i]) * @as(f64, s.y_target[i]);
        }
        denoms[bi] = tgt_sq + 1.0e-12;
        const asum_val: f32 = @floatCast(@as(f64, @floatFromInt(seq_len * h)) / denoms[bi]);
        @memset(alpha_sum[bi * seq_len ..][0..seq_len], asum_val);
        for (s.route_ids[0 .. seq_len * top_k]) |eid| counts[eid] += 1;
    }
    if (use_fast_w2_ortho and ws.w2_rot_out > 1) {
        q4_layer.forwardFwhtRowsWithSignsF32(y_star_rot, total_tok, h, ws.w2_rot_out, ws.sgn_o_w2[0..h]);
    }

    offsets[0] = 0;
    var max_cnt: usize = 0;
    for (0..n_exp) |e| {
        offsets[e + 1] = offsets[e] + counts[e];
        if (counts[e] > max_cnt) max_cnt = counts[e];
    }
    if (max_cnt == 0) return 0.0;
    @memcpy(cursors, offsets[0..n_exp]);

    for (sample_idxs, 0..) |si, bi| {
        const s = samples[si];
        const base_tok = bi * seq_len;
        const src_base: usize = if (use_full_cache) raw_sample_idxs.?[bi] * seq_len * top_k else bi * seq_len * top_k;
        for (0..seq_len) |t| {
            const flat_t = base_tok + t;
            const t_base = flat_t * top_k;
            for (0..top_k) |k| {
                const p = t * top_k + k;
                const e: usize = s.route_ids[p];
                const dst = cursors[e];
                cursors[e] = dst + 1;
                tok_idx[dst] = @intCast(flat_t);
                pair_src[dst] = @intCast(if (use_full_cache) src_base + p else dst);
                pair_exp[dst] = @intCast(e);
                pair_rw[dst] = s.route_wts[p];
                tok_dst_p[t_base + k] = @intCast(dst);
                tok_exp[t_base + k] = @intCast(e);
                tok_rw[t_base + k] = s.route_wts[p];
            }
        }
    }

    // 2. If not using the full-layer cache, compute w13 gu_raw (+ out_term) for this microbatch
    //    in parallel using persistent qad_pool workers and reusable scratch.
    const chunk_cap: usize = @min(max_cnt, @as(usize, 512));
    const n_workers: usize = if (n_exp >= 8 and total_tok >= 32) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
    try ws.ensureWorkers(allocator, n_workers, chunk_cap, h, inter);

    if (use_fast_w2_ortho and !use_full_cache) {
        try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.gu_batch, total_pairs * inter2);
        if (ws.any_w13_outliers) {
            try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.ot_batch, total_pairs * inter2);
        }
        const gu_b = ws.gu_batch[0 .. total_pairs * inter2];
        const ot_b = if (ws.any_w13_outliers) ws.ot_batch[0 .. total_pairs * inter2] else gu_b[0..0];

        const W13Ctx = struct {
            pairs: []const q4_layer.QuantExpertPair,
            samples: []const MoeVisitSample,
            sample_idxs: []const usize,
            counts: []const usize,
            offsets: []const usize,
            tok_idx: []const u32,
            workers: []InklingQadWorkspace.WorkerScratch,
            gu_b: []f32,
            ot_b: []f32,
            any_out: bool,
            h: usize,
            inter: usize,
            seq_len: usize,
            chunk_cap: usize,
            next_exp: std.atomic.Value(usize) = .init(0),

            fn dispatch(raw: *anyopaque, wi: usize, _: usize) void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                const w = &c.workers[wi];
                const hh = c.h;
                const i2_c = 2 * c.inter;
                while (true) {
                    const e = c.next_exp.fetchAdd(1, .monotonic);
                    if (e >= c.pairs.len) break;
                    const cnt_e = c.counts[e];
                    if (cnt_e == 0) continue;
                    const s0 = c.offsets[e];
                    const ep = &c.pairs[e].w13;
                    var off: usize = 0;
                    while (off < cnt_e) {
                        const m = @min(c.chunk_cap, cnt_e - off);
                        const p0 = s0 + off;
                        for (0..m) |i| {
                            const ft: usize = c.tok_idx[p0 + i];
                            const bi = ft / c.seq_len;
                            const t = ft % c.seq_len;
                            @memcpy(w.x_e[i * hh ..][0..hh], c.samples[c.sample_idxs[bi]].x_in[t * hh ..][0..hh]);
                        }
                        @memcpy(w.x_q[0 .. m * hh], w.x_e[0 .. m * hh]);
                        q4_layer.forwardFwhtRowsWithSignsF32(w.x_q[0 .. m * hh], m, hh, ep.rot_in, w.sgn_h[0..hh]);
                        q4_ops.rfsActPertokForwardNoGradFast(w.x_q[0 .. m * hh], m, hh, w.x_q[0 .. m * hh]);
                        q4_ops.matmulNt(w.x_q[0 .. m * hh], ep.q_unit, c.gu_b[p0 * i2_c ..][0 .. m * i2_c], m, i2_c, hh);
                        if (c.any_out) {
                            if (ep.out_idx.len > 0) {
                                const k_out = ep.out_idx.len;
                                for (0..m) |i| {
                                    const xt = w.x_e[i * hh ..][0..hh];
                                    const ot = c.ot_b[(p0 + i) * i2_c ..][0..i2_c];
                                    for (0..i2_c) |r| {
                                        const sc = ep.out_scale[r];
                                        var acc: f32 = 0.0;
                                        for (ep.out_idx, 0..) |col, j| {
                                            acc += xt[col] * @as(f32, @floatFromInt(ep.out_w[r * k_out + j]));
                                        }
                                        ot[r] = acc * sc;
                                    }
                                }
                            } else {
                                @memset(c.ot_b[p0 * i2_c ..][0 .. m * i2_c], 0.0);
                            }
                        }
                        off += m;
                    }
                }
            }
        };
        var w13_ctx = W13Ctx{
            .pairs = pairs,
            .samples = samples,
            .sample_idxs = sample_idxs,
            .counts = counts,
            .offsets = offsets,
            .tok_idx = tok_idx,
            .workers = ws.workers[0..n_workers],
            .gu_b = gu_b,
            .ot_b = ot_b,
            .any_out = ws.any_w13_outliers,
            .h = h,
            .inter = inter,
            .seq_len = seq_len,
            .chunk_cap = chunk_cap,
        };
        qad_pool.parallelDispatch(n_workers, &w13_ctx, W13Ctx.dispatch);
    }

    // 3. Fast Metal GPU path (single command buffer for full post-w13 step, including softcap + k_out + w2 OUTER_SVH).
    const try_metal = ws.allow_metal and (ws.use_metal_override orelse q4_metal.shouldTry(total_pairs, h, inter));
    const metal_eligible = use_fast_w2_ortho and ws.w13_same_rot_in and ws.w2_same_rot_in and
        pairs[0].w13.rot_in == 128 and pairs[0].w2.rot_in == 128 and
        (h % 64) == 0 and (inter % 128) == 0 and inter <= 2048;
    if (try_metal and metal_eligible and q4_metal.metalAvailable()) {
        const gu_src: []const f32 = if (use_full_cache) ws.w13_gu_raw else ws.gu_batch[0 .. total_pairs * inter2];
        const ot_src: ?[]const f32 = if (ws.any_w13_outliers) (if (use_full_cache) ws.w13_out_term else ws.ot_batch[0 .. total_pairs * inter2]) else null;
        const metal_loss = blk: {
            if (!ws.metal_state.valid_static) {
                const sgn_i = try allocator.alloc(f32, inter);
                defer allocator.free(sgn_i);
                q4_layer.fillSignTable(sgn_i, hi2_v6.SEED_COL, 0);
                const w2_qs = try allocator.alloc([]const f32, n_exp);
                defer allocator.free(w2_qs);
                const tr13 = try allocator.alloc(u8, n_exp);
                defer allocator.free(tr13);
                const tr2 = try allocator.alloc(u8, n_exp);
                defer allocator.free(tr2);
                for (pairs, 0..) |*ep, e| {
                    w2_qs[e] = ep.w2.q_unit;
                    tr13[e] = if (ep.w13.isTrainable()) 1 else 0;
                    tr2[e] = if (ep.w2.isTrainable()) 1 else 0;
                }
                if (!ws.metal_state.ensureStaticWithOutTerm(gu_src, ot_src, n_exp, h, inter, sgn_i, w2_qs, tr13, tr2)) break :blk null;
            } else if (!use_full_cache) {
                if (!ws.metal_state.updateW13Batch(gu_src, ot_src)) break :blk null;
            }

            const tile_bm: usize = 32;
            var n_tiles: usize = 0;
            for (counts) |cnt| {
                if (cnt > 0) n_tiles += (cnt + tile_bm - 1) / tile_bm;
            }
            try InklingQadWorkspace.ensureSlice(q4_metal.TileDesc, allocator, &ws.tiles, @max(n_tiles, 1));
            try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.w13_rs, n_exp * inter2);
            try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.w2_rs, n_exp * h);
            try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.w13_grad, n_exp * inter2);
            try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.w2_grad, n_exp * h);

            var ti: usize = 0;
            for (0..n_exp) |e| {
                const cnt = counts[e];
                if (cnt == 0) continue;
                const s0 = offsets[e];
                var off: usize = 0;
                while (off < cnt) : (off += tile_bm) {
                    ws.tiles[ti] = .{
                        .exp_id = @intCast(e),
                        .p_start = @intCast(s0 + off),
                        .m_len = @intCast(@min(tile_bm, cnt - off)),
                    };
                    ti += 1;
                }
            }
            for (pairs, 0..) |*ep, e| {
                @memcpy(ws.w13_rs[e * inter2 ..][0..inter2], ep.w13.row_scale);
                @memcpy(ws.w2_rs[e * h ..][0..h], ep.w2.row_scale);
                if (do_backward) {
                    @memcpy(ws.w13_grad[e * inter2 ..][0..inter2], ep.w13.grad_row_scale);
                    @memcpy(ws.w2_grad[e * h ..][0..h], ep.w2.grad_row_scale);
                }
            }
            const ys_one = [_][]const f32{y_star_rot};
            const as_one = [_][]const f32{alpha_sum};
            const idx_zero = [_]usize{0};
            const res = ws.metal_state.runStep(.{
                .n_exp = n_exp,
                .total_tok = total_tok,
                .total_pairs = total_pairs,
                .t_len = seq_len,
                .h = h,
                .inter = inter,
                .top_k = top_k,
                .rfs_a = rfs_a,
                .loss_scale = loss_scale,
                .compute_grad = do_backward,
                .counts = counts,
                .offsets = offsets,
                .tok_idx = tok_idx,
                .pair_src = pair_src,
                .pair_exp = pair_exp,
                .pair_rw = pair_rw,
                .tok_dst_p = tok_dst_p,
                .tok_exp = tok_exp,
                .tok_rw = tok_rw,
                .tiles = ws.tiles[0..ti],
                .y_star = ys_one[0],
                .alpha_sum = as_one[0],
                .w13_rs_flat = ws.w13_rs[0 .. n_exp * inter2],
                .w2_rs_flat = ws.w2_rs[0 .. n_exp * h],
                .w13_grad_flat = ws.w13_grad[0 .. n_exp * inter2],
                .w2_grad_flat = ws.w2_grad[0 .. n_exp * h],
                .gate_cap = gate_cap,
                .up_cap = up_cap,
            });
            _ = idx_zero;
            if (res != null and do_backward) {
                for (pairs, 0..) |*ep, e| {
                    @memcpy(ep.w13.grad_row_scale, ws.w13_grad[e * inter2 ..][0..inter2]);
                    @memcpy(ep.w2.grad_row_scale, ws.w2_grad[e * h ..][0..h]);
                }
            }
            break :blk res;
        };
        if (metal_loss) |ml| return ml;
    }

    // 4. Fast parallel CPU path (reusable qad_pool + WorkerScratch + SIMD + fastCosPiNormPlusIntVec8).
    if (use_fast_w2_ortho) {
        const gu_src: []const f32 = if (use_full_cache) ws.w13_gu_raw else ws.gu_batch[0 .. total_pairs * inter2];
        const ot_src: ?[]const f32 = if (ws.any_w13_outliers) (if (use_full_cache) ws.w13_out_term else ws.ot_batch[0 .. total_pairs * inter2]) else null;

        try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.y_raw_save, total_pairs * h);
        try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.y_pred, total_tok * h);
        if (do_backward) {
            try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.mid_g_save, total_pairs * inter);
            try InklingQadWorkspace.ensureSlice(f32, allocator, &ws.g_rs, total_tok * h);
        }
        const y_raw_save = ws.y_raw_save[0 .. total_pairs * h];
        const y_pred = ws.y_pred[0 .. total_tok * h];
        const mid_g_save = if (do_backward) ws.mid_g_save[0 .. total_pairs * inter] else y_raw_save[0..0];
        const g_rs = if (do_backward) ws.g_rs[0 .. total_tok * h] else y_raw_save[0..0];

        const FwdCtx = struct {
            pairs: []const q4_layer.QuantExpertPair,
            counts: []const usize,
            offsets: []const usize,
            pair_src: []const u32,
            gu_src: []const f32,
            ot_src: ?[]const f32,
            workers: []InklingQadWorkspace.WorkerScratch,
            y_raw_save: []f32,
            mid_g_save: []f32,
            h: usize,
            inter: usize,
            chunk_cap: usize,
            gate_cap: f32,
            up_cap: f32,
            rfs_a: f64,
            do_bwd: bool,
            next_exp: std.atomic.Value(usize) = .init(0),

            fn dispatch(raw: *anyopaque, wi: usize, _: usize) void {
                const c: *@This() = @ptrCast(@alignCast(raw));
                const w = &c.workers[wi];
                const hh = c.h;
                const ii = c.inter;
                const i2_c = 2 * ii;
                while (true) {
                    const e = c.next_exp.fetchAdd(1, .monotonic);
                    if (e >= c.pairs.len) break;
                    const cnt_e = c.counts[e];
                    if (cnt_e == 0) continue;
                    const s0 = c.offsets[e];
                    const ep = &c.pairs[e];
                    const rs_g = ep.w13.row_scale[0..ii];
                    const rs_u = ep.w13.row_scale[ii..i2_c];
                    var off: usize = 0;
                    while (off < cnt_e) {
                        const m = @min(c.chunk_cap, cnt_e - off);
                        const p0 = s0 + off;
                        for (0..m) |i| {
                            const sp: usize = c.pair_src[p0 + i];
                            const gr_row = c.gu_src[sp * i2_c ..][0..i2_c];
                            const ot_g: ?[]const f32 = if (c.ot_src) |ot| ot[sp * i2_c ..][0..ii] else null;
                            const ot_u: ?[]const f32 = if (c.ot_src) |ot| ot[sp * i2_c + ii ..][0..ii] else null;
                            i2_ops.softcappedSwiGluFwdScaledRow(gr_row[0..ii], gr_row[ii..i2_c], ot_g, ot_u, rs_g, rs_u, w.mid_e[i * ii ..][0..ii], c.gate_cap, c.up_cap);
                        }
                        q4_layer.forwardFwhtRowsWithSignsF32(w.mid_e[0 .. m * ii], m, ii, ep.w2.rot_in, w.sgn_i[0..ii]);
                        if (c.do_bwd) {
                            const mg_s = c.mid_g_save[p0 * ii ..][0 .. m * ii];
                            q4_ops.rfsActPertokForwardFast(w.mid_e[0 .. m * ii], m, ii, c.rfs_a, w.mid_q[0 .. m * ii], mg_s);
                        } else {
                            q4_ops.rfsActPertokForwardNoGradFast(w.mid_e[0 .. m * ii], m, ii, w.mid_q[0 .. m * ii]);
                        }
                        q4_ops.matmulNt(w.mid_q[0 .. m * ii], ep.w2.q_unit, c.y_raw_save[p0 * hh ..][0 .. m * hh], m, hh, ii);
                        off += m;
                    }
                }
            }
        };
        var fctx = FwdCtx{
            .pairs = pairs,
            .counts = counts,
            .offsets = offsets,
            .pair_src = pair_src,
            .gu_src = gu_src,
            .ot_src = ot_src,
            .workers = ws.workers[0..n_workers],
            .y_raw_save = y_raw_save,
            .mid_g_save = mid_g_save,
            .h = h,
            .inter = inter,
            .chunk_cap = chunk_cap,
            .gate_cap = gate_cap,
            .up_cap = up_cap,
            .rfs_a = rfs_a,
            .do_bwd = do_backward,
        };
        qad_pool.parallelDispatch(n_workers, &fctx, FwdCtx.dispatch);

        // Deterministic top_k gather + normalized MSE + g_rs.
        var total_loss: f64 = 0.0;
        for (0..total_tok) |ft| {
            const bi = ft / seq_len;
            const t_base = ft * top_k;
            const pred = y_pred[ft * h ..][0..h];
            const ys = y_star_rot[ft * h ..][0..h];
            const inv_den: f64 = 1.0 / denoms[bi];
            const w_grad: f64 = 2.0 * loss_scale * inv_den;
            @memset(pred, 0.0);
            for (0..top_k) |k| {
                const p = tok_dst_p[t_base + k];
                const eid = tok_exp[t_base + k];
                const rw = tok_rw[t_base + k];
                const yr = y_raw_save[p * h ..][0..h];
                const rs = pairs[eid].w2.row_scale;
                for (0..h) |d| pred[d] += rw * (yr[d] * rs[d]);
            }
            var diff_sq: f64 = 0.0;
            if (do_backward) {
                const gr = g_rs[ft * h ..][0..h];
                for (0..h) |d| {
                    const diff: f64 = @as(f64, pred[d]) - @as(f64, ys[d]);
                    diff_sq += diff * diff;
                    gr[d] = @floatCast(w_grad * diff);
                }
            } else {
                for (0..h) |d| {
                    const diff: f64 = @as(f64, pred[d]) - @as(f64, ys[d]);
                    diff_sq += diff * diff;
                }
            }
            total_loss += diff_sq * inv_den;
        }

        if (do_backward) {
            const BwdCtx = struct {
                pairs: []q4_layer.QuantExpertPair,
                counts: []const usize,
                offsets: []const usize,
                tok_idx: []const u32,
                pair_src: []const u32,
                pair_rw: []const f32,
                gu_src: []const f32,
                ot_src: ?[]const f32,
                y_raw_save: []const f32,
                mid_g_save: []const f32,
                g_rs: []const f32,
                workers: []InklingQadWorkspace.WorkerScratch,
                h: usize,
                inter: usize,
                chunk_cap: usize,
                gate_cap: f32,
                up_cap: f32,
                next_exp: std.atomic.Value(usize) = .init(0),

                fn dispatch(raw: *anyopaque, wi: usize, _: usize) void {
                    const c: *@This() = @ptrCast(@alignCast(raw));
                    const w = &c.workers[wi];
                    const hh = c.h;
                    const ii = c.inter;
                    const i2_c = 2 * ii;
                    while (true) {
                        const e = c.next_exp.fetchAdd(1, .monotonic);
                        if (e >= c.pairs.len) break;
                        const cnt_e = c.counts[e];
                        if (cnt_e == 0) continue;
                        const ep = &c.pairs[e];
                        const tr13 = ep.w13.isTrainable();
                        const tr2 = ep.w2.isTrainable();
                        if (!tr13 and !tr2) continue;
                        const s0 = c.offsets[e];
                        const acc_g13 = w.acc_g13[0..ii];
                        const acc_u13 = w.acc_u13[0..ii];
                        const acc_rs2 = w.acc_rs2[0..hh];
                        if (tr13) {
                            @memset(acc_g13, 0.0);
                            @memset(acc_u13, 0.0);
                        }
                        if (tr2) @memset(acc_rs2, 0.0);
                        const rs13_g = ep.w13.row_scale[0..ii];
                        const rs13_u = ep.w13.row_scale[ii..i2_c];
                        const rs2 = ep.w2.row_scale;

                        var off: usize = 0;
                        while (off < cnt_e) {
                            const m = @min(c.chunk_cap, cnt_e - off);
                            const p0 = s0 + off;
                            for (0..m) |i| {
                                const ft: usize = c.tok_idx[p0 + i];
                                const rw: f32 = c.pair_rw[p0 + i];
                                const gr = c.g_rs[ft * hh ..][0..hh];
                                const yr = c.y_raw_save[(p0 + i) * hh ..][0..hh];
                                const gys = w.gy_sc[i * hh ..][0..hh];
                                if (tr2) {
                                    for (0..hh) |d| {
                                        const g_rot = rw * gr[d];
                                        acc_rs2[d] += @as(f64, g_rot) * @as(f64, yr[d]);
                                        gys[d] = g_rot * rs2[d];
                                    }
                                } else {
                                    for (0..hh) |d| gys[d] = (rw * gr[d]) * rs2[d];
                                }
                            }
                            if (tr13) {
                                q4_ops.matmulNn(w.gy_sc[0 .. m * hh], ep.w2.q_unit, w.g_mid[0 .. m * ii], m, ii, hh);
                                const mg_s = c.mid_g_save[p0 * ii ..][0 .. m * ii];
                                for (0..m * ii) |k| w.g_mid[k] *= mg_s[k];
                                q4_layer.inverseFwhtRowsWithSignsF32(w.g_mid[0 .. m * ii], m, ii, ep.w2.rot_in, w.sgn_i[0..ii]);
                                for (0..m) |i| {
                                    const sp: usize = c.pair_src[p0 + i];
                                    const gr_row = c.gu_src[sp * i2_c ..][0..i2_c];
                                    const ot_g: ?[]const f32 = if (c.ot_src) |ot| ot[sp * i2_c ..][0..ii] else null;
                                    const ot_u: ?[]const f32 = if (c.ot_src) |ot| ot[sp * i2_c + ii ..][0..ii] else null;
                                    i2_ops.softcappedSwiGluBwdAccumScaledRow(
                                        gr_row[0..ii],
                                        gr_row[ii..i2_c],
                                        ot_g,
                                        ot_u,
                                        rs13_g,
                                        rs13_u,
                                        w.g_mid[i * ii ..][0..ii],
                                        acc_g13,
                                        acc_u13,
                                        c.gate_cap,
                                        c.up_cap,
                                    );
                                }
                            }
                            off += m;
                        }
                        if (tr2) {
                            for (0..hh) |d| ep.w2.grad_row_scale[d] = @floatCast(@as(f64, ep.w2.grad_row_scale[d]) + acc_rs2[d]);
                        }
                        if (tr13) {
                            for (0..ii) |j| {
                                ep.w13.grad_row_scale[j] = @floatCast(@as(f64, ep.w13.grad_row_scale[j]) + acc_g13[j]);
                                ep.w13.grad_row_scale[ii + j] = @floatCast(@as(f64, ep.w13.grad_row_scale[ii + j]) + acc_u13[j]);
                            }
                        }
                    }
                }
            };
            var bctx = BwdCtx{
                .pairs = pairs,
                .counts = counts,
                .offsets = offsets,
                .tok_idx = tok_idx,
                .pair_src = pair_src,
                .pair_rw = pair_rw,
                .gu_src = gu_src,
                .ot_src = ot_src,
                .y_raw_save = y_raw_save,
                .mid_g_save = mid_g_save,
                .g_rs = g_rs,
                .workers = ws.workers[0..n_workers],
                .h = h,
                .inter = inter,
                .chunk_cap = chunk_cap,
                .gate_cap = gate_cap,
                .up_cap = up_cap,
            };
            qad_pool.parallelDispatch(n_workers, &bctx, BwdCtx.dispatch);
        }
        return total_loss * loss_scale;
    }

    // 5. Generic fallback for mixed rot_out / w2 outlier strips (should not occur on Inkling-2-Mini).
    return evalSoftcapMoeMicrobatchGeneric(allocator, pairs, samples, sample_idxs, gate_cap, up_cap, rfs_a, loss_scale, do_backward);
}

pub fn evalSoftcapMoeMicrobatchRef(
    allocator: Allocator,
    pairs: []q4_layer.QuantExpertPair,
    samples: []const MoeVisitSample,
    sample_idxs: []const usize,
    gate_cap: f32,
    up_cap: f32,
    rfs_a: f64,
    loss_scale: f64,
    do_backward: bool,
) !f64 {
    return evalSoftcapMoeMicrobatchGeneric(allocator, pairs, samples, sample_idxs, gate_cap, up_cap, rfs_a, loss_scale, do_backward);
}

fn evalSoftcapMoeMicrobatchGeneric(
    allocator: Allocator,
    pairs: []q4_layer.QuantExpertPair,
    samples: []const MoeVisitSample,
    sample_idxs: []const usize,
    gate_cap: f32,
    up_cap: f32,
    rfs_a: f64,
    loss_scale: f64,
    do_backward: bool,
) !f64 {
    if (sample_idxs.len == 0 or pairs.len == 0) return 0.0;
    const h = pairs[0].w2.rows;
    const inter = pairs[0].w2.cols;
    const n_exp = pairs.len;
    const n_samples_b = sample_idxs.len;

    // 1. Per-sample denominators, zeroed predictions, and global expert counts.
    const denoms = try allocator.alloc(f64, n_samples_b);
    defer allocator.free(denoms);
    const y_preds = try allocator.alloc([]f32, n_samples_b);
    var yp_alloc: usize = 0;
    defer {
        for (y_preds[0..yp_alloc]) |p| allocator.free(p);
        allocator.free(y_preds);
    }
    const counts = try allocator.alloc(usize, n_exp);
    defer allocator.free(counts);
    @memset(counts, 0);

    var total_pairs: usize = 0;
    for (sample_idxs, 0..) |si, bi| {
        const s = samples[si];
        var tgt_sq: f64 = 0.0;
        for (s.y_target) |v| tgt_sq += @as(f64, v) * @as(f64, v);
        denoms[bi] = tgt_sq + 1.0e-12;
        y_preds[bi] = try allocator.alloc(f32, s.seq_len * h);
        yp_alloc += 1;
        @memset(y_preds[bi], 0.0);
        const np = s.seq_len * s.top_k;
        total_pairs += np;
        for (s.route_ids[0..np]) |eid| counts[eid] += 1;
    }
    if (total_pairs == 0) return 0.0;

    // 2. CSR-group every `(bi, t, k)` routed pair by expert `ei` across the microbatch.
    const offsets = try allocator.alloc(usize, n_exp + 1);
    defer allocator.free(offsets);
    offsets[0] = 0;
    var max_c: usize = 0;
    for (0..n_exp) |e| {
        offsets[e + 1] = offsets[e] + counts[e];
        if (counts[e] > max_c) max_c = counts[e];
    }
    const cursor = try allocator.alloc(usize, n_exp);
    defer allocator.free(cursor);
    @memcpy(cursor, offsets[0..n_exp]);

    const grp_b = try allocator.alloc(u32, total_pairs);
    defer allocator.free(grp_b);
    const grp_t = try allocator.alloc(u32, total_pairs);
    defer allocator.free(grp_t);
    const grp_w = try allocator.alloc(f32, total_pairs);
    defer allocator.free(grp_w);

    for (sample_idxs, 0..) |si, bi| {
        const s = samples[si];
        for (0..s.seq_len) |t| {
            for (0..s.top_k) |k| {
                const p_idx = t * s.top_k + k;
                const e: usize = s.route_ids[p_idx];
                const dst = cursor[e];
                cursor[e] = dst + 1;
                grp_b[dst] = @intCast(bi);
                grp_t[dst] = @intCast(t);
                grp_w[dst] = s.route_wts[p_idx];
            }
        }
    }

    // 3. Allocate reusable per-expert scratch (and saved activations across experts iff `do_backward`).
    const x_pack = try allocator.alloc(f32, max_c * h);
    defer allocator.free(x_pack);
    const gu_pack = try allocator.alloc(f32, max_c * 2 * inter);
    defer allocator.free(gu_pack);
    const mid_pack = try allocator.alloc(f32, max_c * inter);
    defer allocator.free(mid_pack);
    const ye_pack = try allocator.alloc(f32, max_c * h);
    defer allocator.free(ye_pack);

    var empty_f32: [0]f32 = .{};
    const saved_gu: []f32 = if (do_backward) try allocator.alloc(f32, total_pairs * 2 * inter) else empty_f32[0..];
    defer if (do_backward) allocator.free(saved_gu);
    const saved_gu_raw: []f32 = if (do_backward) try allocator.alloc(f32, total_pairs * 2 * inter) else empty_f32[0..];
    defer if (do_backward) allocator.free(saved_gu_raw);
    const saved_y2_raw: []f32 = if (do_backward) try allocator.alloc(f32, total_pairs * h) else empty_f32[0..];
    defer if (do_backward) allocator.free(saved_y2_raw);
    const saved_x2_g: []f32 = if (do_backward) try allocator.alloc(f32, total_pairs * inter) else empty_f32[0..];
    defer if (do_backward) allocator.free(saved_x2_g);

    // 4. Batched forward per expert (`m = c`), scatter-add into `y_preds[bi]`.
    for (0..n_exp) |ei| {
        const c = counts[ei];
        if (c == 0) continue;
        const s0 = offsets[ei];
        const ep = &pairs[ei];
        for (0..c) |i| {
            const bi: usize = grp_b[s0 + i];
            const t: usize = grp_t[s0 + i];
            @memcpy(x_pack[i * h ..][0..h], samples[sample_idxs[bi]].x_in[t * h ..][0..h]);
        }
        const xp = x_pack[0 .. c * h];
        const mp = mid_pack[0 .. c * inter];
        const yp = ye_pack[0 .. c * h];
        if (do_backward) {
            const gu_s = saved_gu[s0 * 2 * inter ..][0 .. c * 2 * inter];
            const gur_s = saved_gu_raw[s0 * 2 * inter ..][0 .. c * 2 * inter];
            const y2r_s = saved_y2_raw[s0 * h ..][0 .. c * h];
            const x2g_s = saved_x2_g[s0 * inter ..][0 .. c * inter];
            try ep.w13.forwardBatch(allocator, xp, c, gu_s, gur_s, null, rfs_a);
            i2_ops.softcappedSwiGluForwardSplit(gu_s, mp, c, inter, gate_cap, up_cap);
            try ep.w2.forwardBatch(allocator, mp, c, yp, y2r_s, x2g_s, rfs_a);
        } else {
            const gp = gu_pack[0 .. c * 2 * inter];
            try ep.w13.forwardBatch(allocator, xp, c, gp, null, null, rfs_a);
            i2_ops.softcappedSwiGluForwardSplit(gp, mp, c, inter, gate_cap, up_cap);
            try ep.w2.forwardBatch(allocator, mp, c, yp, null, null, rfs_a);
        }
        for (0..c) |i| {
            const bi: usize = grp_b[s0 + i];
            const t: usize = grp_t[s0 + i];
            const rw: f32 = grp_w[s0 + i];
            const src = yp[i * h ..][0..h];
            const dst = y_preds[bi][t * h ..][0..h];
            for (0..h) |d| dst[d] += rw * src[d];
        }
    }

    // 5. Normalized MSE across the microbatch.
    var total_loss: f64 = 0.0;
    for (sample_idxs, 0..) |si, bi| {
        const s = samples[si];
        var diff_sq: f64 = 0.0;
        for (0..s.seq_len * h) |i| {
            const d: f64 = @as(f64, y_preds[bi][i]) - @as(f64, s.y_target[i]);
            diff_sq += d * d;
        }
        total_loss += diff_sq / denoms[bi];
    }

    // 6. Batched backward per trainable expert (`m = c`).
    if (do_backward) {
        const d_y_pack = try allocator.alloc(f32, max_c * h);
        defer allocator.free(d_y_pack);
        const d_mid_pack = try allocator.alloc(f32, max_c * inter);
        defer allocator.free(d_mid_pack);
        const d_gu_pack = try allocator.alloc(f32, max_c * 2 * inter);
        defer allocator.free(d_gu_pack);
        for (0..n_exp) |ei| {
            const c = counts[ei];
            if (c == 0) continue;
            const ep = &pairs[ei];
            if (!ep.w13.isTrainable() and !ep.w2.isTrainable()) continue;
            const s0 = offsets[ei];
            for (0..c) |i| {
                const bi: usize = grp_b[s0 + i];
                const t: usize = grp_t[s0 + i];
                const rw: f64 = grp_w[s0 + i];
                const coeff: f64 = (2.0 * loss_scale) / denoms[bi];
                const pred_t = y_preds[bi][t * h ..][0..h];
                const tgt_t = samples[sample_idxs[bi]].y_target[t * h ..][0..h];
                const dy_row = d_y_pack[i * h ..][0..h];
                for (0..h) |d| dy_row[d] = @floatCast(coeff * rw * (@as(f64, pred_t[d]) - @as(f64, tgt_t[d])));
            }
            const dyp = d_y_pack[0 .. c * h];
            const y2r_s = saved_y2_raw[s0 * h ..][0 .. c * h];
            const x2g_s = saved_x2_g[s0 * inter ..][0 .. c * inter];
            if (ep.w13.isTrainable()) {
                const dmp = d_mid_pack[0 .. c * inter];
                const dgp = d_gu_pack[0 .. c * 2 * inter];
                const gu_s = saved_gu[s0 * 2 * inter ..][0 .. c * 2 * inter];
                const gur_s = saved_gu_raw[s0 * 2 * inter ..][0 .. c * 2 * inter];
                try ep.w2.backwardBatch(allocator, dyp, c, y2r_s, x2g_s, dmp);
                for (0..c) |i| {
                    i2_ops.softcappedSwiGluBackward(
                        gu_s[i * 2 * inter ..][0..inter],
                        gu_s[i * 2 * inter + inter ..][0..inter],
                        dmp[i * inter ..][0..inter],
                        dgp[i * 2 * inter ..][0..inter],
                        dgp[i * 2 * inter + inter ..][0..inter],
                        gate_cap,
                        up_cap,
                    );
                }
                try ep.w13.backwardBatch(allocator, dgp, c, gur_s, null, null);
            } else {
                try ep.w2.backwardBatch(allocator, dyp, c, y2r_s, x2g_s, null);
            }
        }
    }
    return total_loss * loss_scale;
}

/// Allocates per-expert uniform HI2 v7 codec IDs across the recipe ladder via
/// `qad_qwen4_model.planRoutedExpertCodecs` (rate-distortion knapsack, promoting
/// the top `outlierPromoteFrac` worst-Fisher experts to `plain8`, `cid = 23`).
pub fn allocateLayerExpertCodecs(
    allocator: Allocator,
    recipe: i2_cfg.Recipe,
    expert_importance: []const f64,
) ![]u8 {
    return q4_model.planRoutedExpertCodecs(allocator, expert_importance, recipe);
}

/// Abstract pooled visit sample source allowing `quantizeAndTrainLayerStreamed`
/// to stream activations and routing metadata one sample / microbatch at a time
/// from disk-backed `Bf16CalibStore` files without materializing every visit in RAM.
pub const PooledVisitSource = struct {
    n_samples: usize,
    seq_len: usize,
    top_k: usize,
    h: usize,
    ctx: ?*const anyopaque,
    is_train_fn: *const fn (ctx: ?*const anyopaque, idx: usize) bool,
    read_x_fn: *const fn (ctx: ?*const anyopaque, idx: usize, x_out: []f32) anyerror!void,
    read_route_fn: *const fn (ctx: ?*const anyopaque, idx: usize, rids_out: []u16, rwts_out: []f32) anyerror!void,
    read_y_fn: *const fn (ctx: ?*const anyopaque, idx: usize, y_out: []f32) anyerror!void,
};

/// Quantizes and QAD-trains one Inkling-2-Mini physical layer using **pooled**
/// samples across ALL scheduled visits (`1` for non-loop layers, `3` for loop
/// layers `6..17`):
/// 1. Pools input Hessian `h_in_w13` + `act_rms_w13` over train samples (`0..n_train_samples`).
/// 2. Pre-factors `pre_h_in_w13` once with `hi2_v7_quant.factorInBlocksWithDeadCols`.
/// 3. Builds per-expert CSR token lists across ALL pooled visits, accumulates
///    per-expert `h_in_w2` + `act_rms_w2` via softcapped SwiGLU, and encodes
///    `w13` (`rot_in=128, rot_out=1, k_out=4`) and `w2` (`rot_in=128, rot_out=128, k_out=0`).
/// 4. Runs frozen-code `row_scale` QAD via `q4_layer.buildExpertParams` +
///    `layerwise.runLayer` (`l2_reg = 1e-2`, `eval_every = 25`, keep-best rollback).
/// 5. Patches trained `row_scale` in-place and exports `layer_{l:02}.safetensors`.
pub fn quantizeAndTrainLayerFromVisits(
    allocator: Allocator,
    io: std.Io,
    layer_idx: usize,
    visit_count: usize,
    cfg: i2_cfg.Config,
    rcfg: RunConfig,
    w13_weights: []const []const f32,
    w2_weights: []const []const f32,
    samples: []const MoeVisitSample,
    is_train_sample: []const bool,
    out_dir: []const u8,
) !LayerQadSummary {
    if (samples.len == 0 or is_train_sample.len != samples.len) {
        return error.InvalidLayerInputs;
    }
    const seq_len = samples[0].seq_len;
    const top_k = samples[0].top_k;
    for (samples[1..]) |s| {
        if (s.seq_len != seq_len or s.top_k != top_k) return error.InvalidLayerInputs;
    }
    const MemCtx = struct {
        samples: []const MoeVisitSample,
        is_train: []const bool,
        fn isTrain(ptr: ?*const anyopaque, idx: usize) bool {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            return c.is_train[idx];
        }
        fn readX(ptr: ?*const anyopaque, idx: usize, x_out: []f32) anyerror!void {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            @memcpy(x_out, c.samples[idx].x_in);
        }
        fn readRoute(ptr: ?*const anyopaque, idx: usize, rids_out: []u16, rwts_out: []f32) anyerror!void {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            @memcpy(rids_out, c.samples[idx].route_ids);
            @memcpy(rwts_out, c.samples[idx].route_wts);
        }
        fn readY(ptr: ?*const anyopaque, idx: usize, y_out: []f32) anyerror!void {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            @memcpy(y_out, c.samples[idx].y_target);
        }
    };
    const mctx = MemCtx{ .samples = samples, .is_train = is_train_sample };
    return quantizeAndTrainLayerStreamed(
        allocator,
        io,
        layer_idx,
        visit_count,
        cfg,
        rcfg,
        w13_weights,
        w2_weights,
        .{
            .n_samples = samples.len,
            .seq_len = seq_len,
            .top_k = top_k,
            .h = cfg.hidden_size,
            .ctx = @ptrCast(&mctx),
            .is_train_fn = MemCtx.isTrain,
            .read_x_fn = MemCtx.readX,
            .read_route_fn = MemCtx.readRoute,
            .read_y_fn = MemCtx.readY,
        },
        out_dir,
    );
}

/// Streaming variant of `quantizeAndTrainLayerFromVisits`: reads samples on
/// demand from `source` so peak sample RAM stays bounded to O(`batch * seq_len * h`)
/// rather than O(`n_visits * total_seqs * seq_len * h`), while producing identical
/// Hessians, encodings, and QAD updates.
pub fn quantizeAndTrainLayerStreamed(
    allocator: Allocator,
    io: std.Io,
    layer_idx: usize,
    visit_count: usize,
    cfg: i2_cfg.Config,
    rcfg: RunConfig,
    w13_weights: []const []const f32,
    w2_weights: []const []const f32,
    source: PooledVisitSource,
    out_dir: []const u8,
) !LayerQadSummary {
    const h = cfg.hidden_size;
    const inter = cfg.intermediate_size;
    const n_exp = w13_weights.len;
    const rot_in: usize = cfg.hi2_rot_in;
    const seq_len = source.seq_len;
    const top_k = source.top_k;
    const n_samples = source.n_samples;
    if (w2_weights.len != n_exp or n_samples == 0 or source.h != h) {
        return error.InvalidLayerInputs;
    }

    // Reorder sample indices so train precede val (required by `qad_layerwise.runLayer`).
    var ordered_idxs = try allocator.alloc(usize, n_samples);
    defer allocator.free(ordered_idxs);
    var n_train: usize = 0;
    for (0..n_samples) |i| {
        if (source.is_train_fn(source.ctx, i)) {
            ordered_idxs[n_train] = i;
            n_train += 1;
        }
    }
    var n_val: usize = 0;
    for (0..n_samples) |i| {
        if (!source.is_train_fn(source.ctx, i)) {
            ordered_idxs[n_train + n_val] = i;
            n_val += 1;
        }
    }

    // Single-sample reusable scratch for Hessian + routing passes.
    const x_one = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(x_one);
    const rids_one = try allocator.alloc(u16, seq_len * top_k);
    defer allocator.free(rids_one);
    const rwts_one = try allocator.alloc(f32, seq_len * top_k);
    defer allocator.free(rwts_one);

    // 1. Pool shared w13 input Hessian + RMS and routed expert counts/importance across ALL train visits.
    const t_hess_0 = std.Io.Timestamp.now(io, .awake);
    const n_blk_w13 = h / rot_in;
    const h_in_w13 = try allocator.alloc(f64, n_blk_w13 * rot_in * rot_in);
    defer allocator.free(h_in_w13);
    @memset(h_in_w13, 0.0);
    const sum_sq_w13 = try allocator.alloc(f64, h);
    defer allocator.free(sum_sq_w13);
    @memset(sum_sq_w13, 0.0);
    const counts = try allocator.alloc(usize, n_exp);
    defer allocator.free(counts);
    @memset(counts, 0);
    const importance = try allocator.alloc(f64, n_exp);
    defer allocator.free(importance);
    @memset(importance, 0.0);

    var n_tok_tr: usize = 0;
    const blk_buf = try allocator.alloc(f64, @max(seq_len, 512) * rot_in);
    defer allocator.free(blk_buf);

    for (ordered_idxs[0..n_train]) |raw_idx| {
        try source.read_x_fn(source.ctx, raw_idx, x_one);
        try source.read_route_fn(source.ctx, raw_idx, rids_one, rwts_one);
        try q4_model.accumInputHessianBlocksInto(h_in_w13, blk_buf, x_one, seq_len, h, rot_in);
        for (0..seq_len) |t| {
            const xr = x_one[t * h ..][0..h];
            for (0..h) |d| sum_sq_w13[d] += @as(f64, xr[d]) * @as(f64, xr[d]);
        }
        for (rids_one, rwts_one) |eid, rw| {
            counts[eid] += 1;
            importance[eid] += @as(f64, rw) * @as(f64, rw);
        }
        n_tok_tr += seq_len;
    }
    q4_model.symmetrizeInputHessianBlocks(h_in_w13, h, rot_in);
    const act_rms_w13 = try allocator.alloc(f64, h);
    defer allocator.free(act_rms_w13);
    if (n_tok_tr > 0) {
        const inv_nt = 1.0 / @as(f64, @floatFromInt(n_tok_tr));
        for (0..h) |d| act_rms_w13[d] = @sqrt(sum_sq_w13[d] * inv_nt);
    } else {
        @memset(act_rms_w13, 0.0);
    }

    var pre_h_in_w13 = try hi2_v7_quant.factorInBlocksWithDeadCols(
        allocator,
        h_in_w13,
        @intCast(h),
        cfg.hi2_rot_in,
        rcfg.damp,
        if (rcfg.dead_neuron_rms_thresh > 0.0 and n_tok_tr > 0) act_rms_w13 else null,
        rcfg.dead_neuron_rms_thresh,
    );
    defer pre_h_in_w13.deinit(allocator);

    // 2. Allocate per-expert HI2 v7 codecs from pooled importance.
    const cids = try allocateLayerExpertCodecs(allocator, rcfg.recipe, importance);
    defer allocator.free(cids);

    // 3. Per-expert pooled w2 Hessian (softcapped SwiGLU intermediate) + HI2 v7 encode,
    //    computed in bounded-memory expert chunks (<= 128 MiB of Hessian state) so each
    //    chunk reads the disk-backed train visits in a single streaming pass.
    const n_blk_w2 = inter / rot_in;
    const h_w2_elems = n_blk_w2 * rot_in * rot_in;
    const hess_bytes_per_exp = @max(@as(usize, 1), (h_w2_elems + inter) * @sizeOf(f64) + @sizeOf(usize));
    const hess_budget_bytes: usize = 128 * 1024 * 1024;
    const chunk_cap: usize = @max(@as(usize, 1), @min(n_exp, hess_budget_bytes / hess_bytes_per_exp));

    const enc_w13s = try allocator.alloc(hi2_v7_quant.MatrixEncodedV7, n_exp);
    var enc_w13_inited: usize = 0;
    defer {
        for (enc_w13s[0..enc_w13_inited]) |*e| e.deinit(allocator);
        allocator.free(enc_w13s);
    }
    const enc_w2s = try allocator.alloc(hi2_v7_quant.MatrixEncodedV7, n_exp);
    var enc_w2_inited: usize = 0;
    defer {
        for (enc_w2s[0..enc_w2_inited]) |*e| e.deinit(allocator);
        allocator.free(enc_w2s);
    }
    const pairs = try allocator.alloc(q4_layer.QuantExpertPair, n_exp);
    var pairs_inited: usize = 0;
    defer {
        for (pairs[0..pairs_inited]) |*p| p.deinit(allocator);
        allocator.free(pairs);
    }

    var layer_bpw_sum: f64 = 0.0;
    var n_p8: usize = 0;
    var dead_w2_tot: usize = 0;
    var hessian_ns: i96 = 0;
    var viterbi_ns: i96 = 0;
    hessian_ns += t_hess_0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
    {
        const h_blk_cap: usize = 512;
        const x_h_pack = try allocator.alloc(f32, h_blk_cap * h);
        defer allocator.free(x_h_pack);
        const gu_h_pack = try allocator.alloc(f32, h_blk_cap * 2 * inter);
        defer allocator.free(gu_h_pack);
        const mid_h_pack = try allocator.alloc(f32, h_blk_cap * inter);
        defer allocator.free(mid_h_pack);
        const act_rms_w2 = try allocator.alloc(f64, inter);
        defer allocator.free(act_rms_w2);

        const h_in_w2_chunk = try allocator.alloc(f64, chunk_cap * h_w2_elems);
        defer allocator.free(h_in_w2_chunk);
        const sum_sq_w2_chunk = try allocator.alloc(f64, chunk_cap * inter);
        defer allocator.free(sum_sq_w2_chunk);
        const n_tr_e_chunk = try allocator.alloc(usize, chunk_cap);
        defer allocator.free(n_tr_e_chunk);

        const s_counts = try allocator.alloc(usize, chunk_cap);
        defer allocator.free(s_counts);
        const s_offsets = try allocator.alloc(usize, chunk_cap + 1);
        defer allocator.free(s_offsets);
        const s_cursor = try allocator.alloc(usize, chunk_cap);
        defer allocator.free(s_cursor);
        const s_tok_idx = try allocator.alloc(u32, seq_len * top_k);
        defer allocator.free(s_tok_idx);

        var e0: usize = 0;
        while (e0 < n_exp) {
            const e1 = @min(e0 + chunk_cap, n_exp);
            const ce = e1 - e0;
            @memset(h_in_w2_chunk[0 .. ce * h_w2_elems], 0.0);
            @memset(sum_sq_w2_chunk[0 .. ce * inter], 0.0);
            @memset(n_tr_e_chunk[0..ce], 0);

            const t_w2h_0 = std.Io.Timestamp.now(io, .awake);
            for (ordered_idxs[0..n_train]) |raw_idx| {
                try source.read_x_fn(source.ctx, raw_idx, x_one);
                try source.read_route_fn(source.ctx, raw_idx, rids_one, rwts_one);
                @memset(s_counts[0..ce], 0);
                var n_hits: usize = 0;
                for (0..seq_len) |t| {
                    const row_r = rids_one[t * top_k ..][0..top_k];
                    for (0..top_k) |k| {
                        const eid: usize = row_r[k];
                        if (eid < e0 or eid >= e1) continue;
                        var dup = false;
                        for (0..k) |k2| {
                            if (row_r[k2] == eid) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                        s_counts[eid - e0] += 1;
                        n_hits += 1;
                    }
                }
                if (n_hits == 0) continue;
                s_offsets[0] = 0;
                for (0..ce) |le| s_offsets[le + 1] = s_offsets[le] + s_counts[le];
                @memcpy(s_cursor[0..ce], s_offsets[0..ce]);
                for (0..seq_len) |t| {
                    const row_r = rids_one[t * top_k ..][0..top_k];
                    for (0..top_k) |k| {
                        const eid: usize = row_r[k];
                        if (eid < e0 or eid >= e1) continue;
                        var dup = false;
                        for (0..k) |k2| {
                            if (row_r[k2] == eid) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) continue;
                        const le = eid - e0;
                        const dst = s_cursor[le];
                        s_cursor[le] = dst + 1;
                        s_tok_idx[dst] = @intCast(t);
                    }
                }
                for (0..ce) |le| {
                    const c_total = s_counts[le];
                    if (c_total == 0) continue;
                    const ei = e0 + le;
                    const h_e = h_in_w2_chunk[le * h_w2_elems ..][0..h_w2_elems];
                    const sq_e = sum_sq_w2_chunk[le * inter ..][0..inter];
                    const base = s_offsets[le];
                    var off: usize = 0;
                    while (off < c_total) {
                        const b_fill = @min(h_blk_cap, c_total - off);
                        for (0..b_fill) |bi| {
                            const t: usize = s_tok_idx[base + off + bi];
                            @memcpy(x_h_pack[bi * h ..][0..h], x_one[t * h ..][0..h]);
                        }
                        i2_ops.matmulNt(x_h_pack[0 .. b_fill * h], w13_weights[ei], gu_h_pack[0 .. b_fill * 2 * inter], b_fill, 2 * inter, h);
                        i2_ops.softcappedSwiGluForwardSplit(gu_h_pack[0 .. b_fill * 2 * inter], mid_h_pack[0 .. b_fill * inter], b_fill, inter, cfg.mlp_gate_softcap, cfg.mlp_up_softcap);
                        try q4_model.accumInputHessianBlocksInto(h_e, blk_buf, mid_h_pack[0 .. b_fill * inter], b_fill, inter, rot_in);
                        for (0..b_fill) |bi| {
                            const row = mid_h_pack[bi * inter ..][0..inter];
                            for (0..inter) |j| sq_e[j] += @as(f64, row[j]) * @as(f64, row[j]);
                        }
                        off += b_fill;
                    }
                    n_tr_e_chunk[le] += c_total;
                }
            }
            hessian_ns += t_w2h_0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
            const t_vit_0 = std.Io.Timestamp.now(io, .awake);

            for (0..ce) |le| {
                const ei = e0 + le;
                const h_in_w2 = h_in_w2_chunk[le * h_w2_elems ..][0..h_w2_elems];
                const sum_sq_w2 = sum_sq_w2_chunk[le * inter ..][0..inter];
                const n_tr_e = n_tr_e_chunk[le];
                q4_model.symmetrizeInputHessianBlocks(h_in_w2, inter, rot_in);
                const arms_w2_opt: ?[]const f64 = if (rcfg.dead_neuron_rms_thresh > 0.0 and n_tr_e > 0) blk: {
                    const inv_ne = 1.0 / @as(f64, @floatFromInt(n_tr_e));
                    for (0..inter) |j| {
                        const rms = @sqrt(sum_sq_w2[j] * inv_ne);
                        act_rms_w2[j] = rms;
                        if (rms < rcfg.dead_neuron_rms_thresh) dead_w2_tot += 1;
                    }
                    break :blk act_rms_w2;
                } else null;

                const cid = cids[ei];
                if (cid == i2_cfg.CID_PLAIN8) n_p8 += 1;
                enc_w13s[ei] = try hi2_v7_quant.quantizeMatrixV7(allocator, .{
                    .cid = cid,
                    .rot_in = cfg.hi2_rot_in,
                    .rot_out = 1,
                    .k_out = 4,
                    .pre_h_in = &pre_h_in_w13,
                    .act_rms = if (rcfg.dead_neuron_rms_thresh > 0.0 and n_tok_tr > 0) act_rms_w13 else null,
                    .dead_neuron_rms_thresh = if (n_tok_tr > 0) rcfg.dead_neuron_rms_thresh else 0.0,
                    .beam_width = rcfg.beam_width,
                    .damp = rcfg.damp,
                    .scale_iters = rcfg.scale_iters,
                    .scale_grid_init = false,
                    .trellis_batch_fn = rcfg.trellis_batch_fn,
                    .trellis_batch_ctx = rcfg.trellis_batch_ctx,
                    .allow_inner_threads = true,
                }, @intCast(2 * inter), @intCast(h), w13_weights[ei]);
                enc_w13_inited += 1;
                enc_w2s[ei] = try hi2_v7_quant.quantizeMatrixV7(allocator, .{
                    .cid = cid,
                    .rot_in = cfg.hi2_rot_in,
                    .rot_out = 128,
                    .k_out = 0,
                    .h_in_blocks = if (n_tr_e > 0) h_in_w2 else null,
                    .act_rms = arms_w2_opt,
                    .dead_neuron_rms_thresh = if (arms_w2_opt != null) rcfg.dead_neuron_rms_thresh else 0.0,
                    .beam_width = rcfg.beam_width,
                    .damp = rcfg.damp,
                    .scale_iters = rcfg.scale_iters,
                    .scale_grid_init = false,
                    .trellis_batch_fn = rcfg.trellis_batch_fn,
                    .trellis_batch_ctx = rcfg.trellis_batch_ctx,
                    .allow_inner_threads = true,
                }, @intCast(h), @intCast(inter), w2_weights[ei]);
                enc_w2_inited += 1;

                var pw13 = try q4_layer.QuantExpertProj.fromEncoded(allocator, &enc_w13s[ei]);
                errdefer pw13.deinit(allocator);
                const pw2 = try q4_layer.QuantExpertProj.fromEncoded(allocator, &enc_w2s[ei]);
                pairs[ei] = .{ .w13 = pw13, .w2 = pw2 };
                pairs_inited += 1;

                const spec = try hi2_v7.codeSpecV7(cid);
                layer_bpw_sum += @as(f64, @floatFromInt(spec.bpw_x100)) * 0.01;
            }
            viterbi_ns += t_vit_0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds;
            e0 = e1;
        }
    }

    // 4. Frozen-code `row_scale` QAD using persistent InklingQadWorkspace (cached w13 / qad_pool / Metal).
    const t_qad_0 = std.Io.Timestamp.now(io, .awake);
    const params = try q4_layer.buildExpertParams(allocator, pairs, rcfg.recipe);
    defer allocator.free(params);
    var base_val_mse: f64 = 0.0;
    var post_val_mse: f64 = 0.0;
    var accepted: bool = false;
    var skipped_steps: usize = 0;

    if (params.len > 0 and n_train > 0 and n_val > 0 and rcfg.steps > 0) {
        var ws = InklingQadWorkspace{};
        defer ws.deinit(allocator);
        try ws.tryBuildFullW13Cache(allocator, pairs, source, ordered_idxs);

        const eff_batch = @min(rcfg.batch, n_train);
        const max_batch = @max(@as(usize, 1), eff_batch);
        const BatchBuf = struct { x: []f32, y: []f32, rids: []u16, rwts: []f32 };
        const batch_bufs = try allocator.alloc(BatchBuf, max_batch);
        var bb_alloc: usize = 0;
        defer {
            for (batch_bufs[0..bb_alloc]) |b| {
                allocator.free(b.x);
                allocator.free(b.y);
                allocator.free(b.rids);
                allocator.free(b.rwts);
            }
            allocator.free(batch_bufs);
        }
        const batch_samples = try allocator.alloc(MoeVisitSample, max_batch);
        defer allocator.free(batch_samples);
        const seq_idxs = try allocator.alloc(usize, max_batch);
        defer allocator.free(seq_idxs);
        for (0..max_batch) |bi| {
            const xb = try allocator.alloc(f32, seq_len * h);
            errdefer allocator.free(xb);
            const yb = try allocator.alloc(f32, seq_len * h);
            errdefer allocator.free(yb);
            const rb = try allocator.alloc(u16, seq_len * top_k);
            errdefer allocator.free(rb);
            const wb = try allocator.alloc(f32, seq_len * top_k);
            errdefer allocator.free(wb);
            batch_bufs[bi] = .{ .x = xb, .y = yb, .rids = rb, .rwts = wb };
            bb_alloc += 1;
            batch_samples[bi] = .{
                .seq_len = seq_len,
                .top_k = top_k,
                .x_in = xb,
                .route_ids = rb,
                .route_wts = wb,
                .y_target = yb,
            };
            seq_idxs[bi] = bi;
        }

        const Ctx = struct {
            alloc: Allocator,
            ws: *InklingQadWorkspace,
            pairs: []q4_layer.QuantExpertPair,
            source: PooledVisitSource,
            ordered_idxs: []const usize,
            batch_bufs: []BatchBuf,
            batch_samples: []MoeVisitSample,
            seq_idxs: []const usize,
            max_batch: usize,
            gate_cap: f32,
            up_cap: f32,
            rfs_a: f64,

            fn loadBatch(c: *@This(), idxs: []const usize) !void {
                const need_x = !c.ws.full_cache_valid;
                for (idxs, 0..) |si, bi| {
                    const raw_idx = c.ordered_idxs[si];
                    const b = &c.batch_bufs[bi];
                    if (need_x) try c.source.read_x_fn(c.source.ctx, raw_idx, b.x);
                    try c.source.read_route_fn(c.source.ctx, raw_idx, b.rids, b.rwts);
                    try c.source.read_y_fn(c.source.ctx, raw_idx, b.y);
                }
            }

            fn evalLoss(ptr: ?*anyopaque, si: usize) anyerror!f32 {
                const c: *@This() = @ptrCast(@alignCast(ptr.?));
                const one = [_]usize{si};
                try c.loadBatch(&one);
                return @floatCast(try evalSoftcapMoeMicrobatchWs(c.alloc, c.ws, c.pairs, c.batch_samples[0..1], c.seq_idxs[0..1], &one, c.gate_cap, c.up_cap, c.rfs_a, 1.0, false));
            }

            fn evalLossBatch(ptr: ?*anyopaque, idxs: []const usize) anyerror!f32 {
                const c: *@This() = @ptrCast(@alignCast(ptr.?));
                if (idxs.len == 0) return 0.0;
                var total: f64 = 0.0;
                var off: usize = 0;
                while (off < idxs.len) {
                    const end = @min(off + c.max_batch, idxs.len);
                    const sub = idxs[off..end];
                    try c.loadBatch(sub);
                    total += try evalSoftcapMoeMicrobatchWs(c.alloc, c.ws, c.pairs, c.batch_samples[0..sub.len], c.seq_idxs[0..sub.len], sub, c.gate_cap, c.up_cap, c.rfs_a, 1.0, false);
                    off = end;
                }
                return @floatCast(total / @as(f64, @floatFromInt(idxs.len)));
            }

            fn microbatch(ptr: ?*anyopaque, _: usize, _: usize, idxs: []const usize, loss_scale: f32) anyerror!f32 {
                const c: *@This() = @ptrCast(@alignCast(ptr.?));
                var total: f64 = 0.0;
                var off: usize = 0;
                while (off < idxs.len) {
                    const end = @min(off + c.max_batch, idxs.len);
                    const sub = idxs[off..end];
                    try c.loadBatch(sub);
                    total += try evalSoftcapMoeMicrobatchWs(c.alloc, c.ws, c.pairs, c.batch_samples[0..sub.len], c.seq_idxs[0..sub.len], sub, c.gate_cap, c.up_cap, c.rfs_a, loss_scale, true);
                    off = end;
                }
                return @floatCast(total);
            }
        };
        var lctx = Ctx{
            .alloc = allocator,
            .ws = &ws,
            .pairs = pairs,
            .source = source,
            .ordered_idxs = ordered_idxs,
            .batch_bufs = batch_bufs,
            .batch_samples = batch_samples,
            .seq_idxs = seq_idxs,
            .max_batch = max_batch,
            .gate_cap = cfg.mlp_gate_softcap,
            .up_cap = cfg.mlp_up_softcap,
            .rfs_a = rcfg.rfs_a,
        };
        const report = try layerwise.runLayer(allocator, .{
            .layer_index = layer_idx,
            .steps = rcfg.steps,
            .batch = eff_batch,
            .val = n_val,
            .target_bpw = rcfg.recipe.routedMeanTargetBpw(),
            .lr_norm = rcfg.recipe.defaultLrNorm(),
            .lr_lut = rcfg.recipe.defaultLrCb(),
            .l2_reg = rcfg.l2_reg,
            .eval_every = rcfg.eval_every,
        }, params, n_samples, .{
            .ctx = @ptrCast(&lctx),
            .eval_mse = Ctx.evalLoss,
            .eval_mse_batch = Ctx.evalLossBatch,
            .microbatch = Ctx.microbatch,
        });
        base_val_mse = report.base_val_mse;
        post_val_mse = report.post_val_mse;
        accepted = report.accepted;
        skipped_steps = report.skipped_steps;
    }
    const qad_s = @as(f64, @floatFromInt(t_qad_0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;

    // 5. Patch trained `row_scale` back into encoded shards and export.
    const t_exp_0 = std.Io.Timestamp.now(io, .awake);
    for (0..n_exp) |ei| {
        @memcpy(enc_w13s[ei].row_scale, pairs[ei].w13.row_scale);
        @memcpy(enc_w2s[ei].row_scale, pairs[ei].w2.row_scale);
    }
    try writeLayerShardV7(allocator, io, out_dir, layer_idx, enc_w13s, enc_w2s);
    const export_s = @as(f64, @floatFromInt(t_exp_0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e9;

    return .{
        .layer_idx = layer_idx,
        .mean_routed_bpw = if (n_exp > 0) layer_bpw_sum / @as(f64, @floatFromInt(n_exp)) else 0.0,
        .n_plain8_experts = n_p8,
        .visit_count = visit_count,
        .base_val_mse = base_val_mse,
        .post_val_mse = post_val_mse,
        .accepted = accepted,
        .skipped_steps = skipped_steps,
        .dead_w13_cols = pre_h_in_w13.n_dead_cols,
        .dead_w2_cols_tot = dead_w2_tot,
        .hessian_s = @as(f64, @floatFromInt(hessian_ns)) / 1e9,
        .viterbi_s = @as(f64, @floatFromInt(viterbi_ns)) / 1e9,
        .qad_s = qad_s,
        .export_s = export_s,
    };
}

/// Loaded cross-pass message-gate controller weights for one loop stream (`attn`/`k`/`v`/`mlp`).
pub const MsgControllerWeights = struct {
    down: []f32, // [rank, 2 * hidden]
    forget: []f32, // [hidden, rank]
    gain: []f32, // [hidden, rank]

    pub fn load(allocator: Allocator, sr: *shards.SourceReader, layer_idx: usize, stream: []const u8) !MsgControllerWeights {
        var kbuf: [256]u8 = undefined;
        const down = try readF32FieldReq(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.controllers.{s}.down_weight", .{ layer_idx, stream }));
        errdefer allocator.free(down);
        const forget = try readF32FieldReq(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.controllers.{s}.forget_weight", .{ layer_idx, stream }));
        errdefer allocator.free(forget);
        const gain = try readF32FieldReq(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.controllers.{s}.gain_weight", .{ layer_idx, stream }));
        return .{ .down = down, .forget = forget, .gain = gain };
    }

    pub fn deinit(self: *MsgControllerWeights, allocator: Allocator) void {
        allocator.free(self.down);
        allocator.free(self.forget);
        allocator.free(self.gain);
    }
};

/// Computes Stage A (`attn_res` + optional cross-pass `msg_gate` + input RMSNorm) for one
/// sequence across the 3 attention input streams (`hq`, `hk`, `hv`), matching
/// `hix2/src/model/inkling2/visit_ops.zig:submitVisitStageAandB` and `layer0.zig`.
pub fn evalStageAAttnInput(
    allocator: Allocator,
    layer_idx: usize,
    is_sliding: bool,
    has_msgs: bool,
    hidden: []const f32,
    block_slices: []const []const f32,
    attn_ar_q: ?[]const f32,
    msgs: ?[4][]const f32,
    ctrls_qkv: ?[3]MsgControllerWeights,
    attn_norm_w: ?[]const f32,
    q_norm_w: ?[]const f32,
    k_norm_w: ?[]const f32,
    v_norm_w: ?[]const f32,
    hq_out: []f32,
    hk_out: []f32,
    hv_out: []f32,
    seq_len: usize,
    h: usize,
    gate_rank: usize,
    eps: f32,
) !void {
    if (layer_idx == 0) {
        const nw = attn_norm_w orelse return error.MissingAttnNorm;
        for (0..seq_len) |t| i2_ops.plainRmsNorm(hidden[t * h ..][0..h], nw, hq_out[t * h ..][0..h], eps);
        @memcpy(hk_out, hq_out);
        @memcpy(hv_out, hq_out);
        return;
    }

    const arq = attn_ar_q orelse return error.MissingAttnResQuery;
    const ar_q = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(ar_q);
    try i2_ops.attnResMix(allocator, block_slices, hidden, arq[0..h], ar_q, seq_len, h, eps);

    if (is_sliding) {
        const nw = attn_norm_w orelse return error.MissingAttnNorm;
        if (has_msgs) {
            const ms = msgs orelse return error.MissingCrossPassMessages;
            const cs = ctrls_qkv orelse return error.MissingLoopControllers;
            const tmp = try allocator.alloc(f32, seq_len * h);
            defer allocator.free(tmp);
            try i2_ops.msgGateMix(allocator, ar_q, ms[0], cs[0].down, cs[0].forget, cs[0].gain, tmp, seq_len, h, gate_rank, eps);
            for (0..seq_len) |t| i2_ops.plainRmsNorm(tmp[t * h ..][0..h], nw, hq_out[t * h ..][0..h], eps);
            try i2_ops.msgGateMix(allocator, ar_q, ms[1], cs[1].down, cs[1].forget, cs[1].gain, tmp, seq_len, h, gate_rank, eps);
            for (0..seq_len) |t| i2_ops.plainRmsNorm(tmp[t * h ..][0..h], nw, hk_out[t * h ..][0..h], eps);
            try i2_ops.msgGateMix(allocator, ar_q, ms[2], cs[2].down, cs[2].forget, cs[2].gain, tmp, seq_len, h, gate_rank, eps);
            for (0..seq_len) |t| i2_ops.plainRmsNorm(tmp[t * h ..][0..h], nw, hv_out[t * h ..][0..h], eps);
        } else {
            for (0..seq_len) |t| i2_ops.plainRmsNorm(ar_q[t * h ..][0..h], nw, hq_out[t * h ..][0..h], eps);
            @memcpy(hk_out, hq_out);
            @memcpy(hv_out, hq_out);
        }
    } else {
        const ar_k = try allocator.alloc(f32, seq_len * h);
        defer allocator.free(ar_k);
        const ar_v = try allocator.alloc(f32, seq_len * h);
        defer allocator.free(ar_v);
        try i2_ops.attnResMix(allocator, block_slices, hidden, arq[h .. 2 * h], ar_k, seq_len, h, eps);
        try i2_ops.attnResMix(allocator, block_slices, hidden, arq[2 * h .. 3 * h], ar_v, seq_len, h, eps);
        const qnw = q_norm_w orelse return error.MissingQInputNorm;
        const knw = k_norm_w orelse return error.MissingKInputNorm;
        const vnw = v_norm_w orelse return error.MissingVInputNorm;
        if (has_msgs) {
            const ms = msgs orelse return error.MissingCrossPassMessages;
            const cs = ctrls_qkv orelse return error.MissingLoopControllers;
            const tmp = try allocator.alloc(f32, seq_len * h);
            defer allocator.free(tmp);
            try i2_ops.msgGateMix(allocator, ar_q, ms[0], cs[0].down, cs[0].forget, cs[0].gain, tmp, seq_len, h, gate_rank, eps);
            for (0..seq_len) |t| i2_ops.plainRmsNorm(tmp[t * h ..][0..h], qnw, hq_out[t * h ..][0..h], eps);
            try i2_ops.msgGateMix(allocator, ar_k, ms[1], cs[1].down, cs[1].forget, cs[1].gain, tmp, seq_len, h, gate_rank, eps);
            for (0..seq_len) |t| i2_ops.plainRmsNorm(tmp[t * h ..][0..h], knw, hk_out[t * h ..][0..h], eps);
            try i2_ops.msgGateMix(allocator, ar_v, ms[2], cs[2].down, cs[2].forget, cs[2].gain, tmp, seq_len, h, gate_rank, eps);
            for (0..seq_len) |t| i2_ops.plainRmsNorm(tmp[t * h ..][0..h], vnw, hv_out[t * h ..][0..h], eps);
        } else {
            for (0..seq_len) |t| i2_ops.plainRmsNorm(ar_q[t * h ..][0..h], qnw, hq_out[t * h ..][0..h], eps);
            for (0..seq_len) |t| i2_ops.plainRmsNorm(ar_k[t * h ..][0..h], knw, hk_out[t * h ..][0..h], eps);
            for (0..seq_len) |t| i2_ops.plainRmsNorm(ar_v[t * h ..][0..h], vnw, hv_out[t * h ..][0..h], eps);
        }
    }
}

/// Computes Stage D3 (MLP `attn_res` + optional cross-pass `msg_gate` + `mlp_norm`) for one
/// sequence, matching `hix2/src/model/inkling2/visit_ops.zig:submitVisitD3AndRouter` and `layer0.zig`.
pub fn evalStageD3MlpInput(
    allocator: Allocator,
    has_msgs: bool,
    residual: []const f32,
    block_slices_mlp: []const []const f32,
    mlp_ar_q: []const f32,
    msg_mlp: ?[]const f32,
    ctrl_mlp: ?MsgControllerWeights,
    mlp_norm_w: []const f32,
    x_mlp_out: []f32,
    seq_len: usize,
    h: usize,
    gate_rank: usize,
    eps: f32,
) !void {
    const ar_m = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(ar_m);
    try i2_ops.attnResMix(allocator, block_slices_mlp, residual, mlp_ar_q, ar_m, seq_len, h, eps);
    if (has_msgs) {
        const mm = msg_mlp orelse return error.MissingCrossPassMessages;
        const cm = ctrl_mlp orelse return error.MissingLoopControllers;
        const tmp = try allocator.alloc(f32, seq_len * h);
        defer allocator.free(tmp);
        try i2_ops.msgGateMix(allocator, ar_m, mm, cm.down, cm.forget, cm.gain, tmp, seq_len, h, gate_rank, eps);
        for (0..seq_len) |t| i2_ops.plainRmsNorm(tmp[t * h ..][0..h], mlp_norm_w, x_mlp_out[t * h ..][0..h], eps);
    } else {
        for (0..seq_len) |t| i2_ops.plainRmsNorm(ar_m[t * h ..][0..h], mlp_norm_w, x_mlp_out[t * h ..][0..h], eps);
    }
}

fn copyCalibStore(src: *q4_engine.Bf16CalibStore, dst: *q4_engine.Bf16CalibStore, buf: []f32, total_seqs: usize) !void {
    for (0..total_seqs) |si| {
        try src.readSeqInto(si, buf);
        try dst.writeSeq(si, buf);
    }
}

fn ensureBlockStore(
    allocator: Allocator,
    io: std.Io,
    list: *std.ArrayList(q4_engine.Bf16CalibStore),
    idx: usize,
    scratch_dir: []const u8,
    prefix: []const u8,
    total_seqs: usize,
    seq_len: usize,
    h: usize,
) !*q4_engine.Bf16CalibStore {
    while (list.items.len <= idx) {
        const p = try std.fmt.allocPrint(allocator, "{s}/{s}_{d}.bf16", .{ scratch_dir, prefix, list.items.len });
        defer allocator.free(p);
        const st = try q4_engine.Bf16CalibStore.initFile(allocator, io, p, total_seqs, seq_len, h);
        try list.append(allocator, st);
    }
    return &list.items[idx];
}

inline fn f32ToBf16Local(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7F80_0000) == 0x7F80_0000 and (u & 0x007F_FFFF) != 0) return @truncate((u >> 16) | 0x0040);
    const lsb: u32 = (u >> 16) & 1;
    return @truncate((u +% 0x7FFF +% lsb) >> 16);
}

inline fn bf16ToF32Local(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn readBf16SeqPos(store: *const q4_engine.Bf16CalibStore, seq_idx: usize, bf16_tmp: []u16, out_f32: []f32) !void {
    const elems = store.seq_len * store.dim;
    const off: u64 = @as(u64, seq_idx) * @as(u64, elems) * 2;
    const n = try store.file.readPositionalAll(store.io, std.mem.sliceAsBytes(bf16_tmp), off);
    if (n != elems * 2) return error.TruncatedCalibStore;
    for (0..elems) |i| out_f32[i] = bf16ToF32Local(bf16_tmp[i]);
}

fn writeBf16SeqPos(store: *const q4_engine.Bf16CalibStore, seq_idx: usize, bf16_tmp: []u16, in_f32: []const f32) !void {
    const elems = store.seq_len * store.dim;
    for (0..elems) |i| bf16_tmp[i] = f32ToBf16Local(in_f32[i]);
    const off: u64 = @as(u64, seq_idx) * @as(u64, elems) * 2;
    try store.file.writePositionalAll(store.io, std.mem.sliceAsBytes(bf16_tmp), off);
}

/// Evaluates routed MoE across one sequence using expert-grouped batched `matmulNt`
/// (Accelerate `cblas_sgemm` on macOS) instead of per-token `m=1` GEMVs.
fn evalMoEGroupedBatched(
    allocator: Allocator,
    x_mlp: []const f32,
    w13_list: []const []const f32,
    w2_list: []const []const f32,
    rids: []const u16,
    rwts: []const f32,
    y_moe: []f32,
    seq_len: usize,
    h: usize,
    inter: usize,
    n_exp: usize,
    top_k: usize,
    gate_cap: f32,
    up_cap: f32,
) !void {
    const n_pairs = seq_len * top_k;
    const counts = try allocator.alloc(usize, n_exp);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (rids[0..n_pairs]) |eid| counts[eid] += 1;

    var max_c: usize = 0;
    for (counts) |c| if (c > max_c) {
        max_c = c;
    };
    if (max_c == 0) {
        @memset(y_moe, 0.0);
        return;
    }

    const offsets = try allocator.alloc(usize, n_exp + 1);
    defer allocator.free(offsets);
    offsets[0] = 0;
    for (0..n_exp) |e| offsets[e + 1] = offsets[e] + counts[e];

    const cursor = try allocator.alloc(usize, n_exp);
    defer allocator.free(cursor);
    @memcpy(cursor, offsets[0..n_exp]);

    const tok_idx = try allocator.alloc(u32, n_pairs);
    defer allocator.free(tok_idx);
    const pair_wt = try allocator.alloc(f32, n_pairs);
    defer allocator.free(pair_wt);

    for (0..seq_len) |t| {
        for (0..top_k) |k| {
            const p = t * top_k + k;
            const e: usize = rids[p];
            const dst = cursor[e];
            cursor[e] = dst + 1;
            tok_idx[dst] = @intCast(t);
            pair_wt[dst] = rwts[p];
        }
    }

    const x_pack = try allocator.alloc(f32, max_c * h);
    defer allocator.free(x_pack);
    const gu_pack = try allocator.alloc(f32, max_c * 2 * inter);
    defer allocator.free(gu_pack);
    const mid_pack = try allocator.alloc(f32, max_c * inter);
    defer allocator.free(mid_pack);
    const out_pack = try allocator.alloc(f32, max_c * h);
    defer allocator.free(out_pack);

    @memset(y_moe, 0.0);
    for (0..n_exp) |e| {
        const c = counts[e];
        if (c == 0) continue;
        const s0 = offsets[e];
        for (0..c) |i| {
            const t: usize = tok_idx[s0 + i];
            @memcpy(x_pack[i * h ..][0..h], x_mlp[t * h ..][0..h]);
        }
        i2_ops.matmulNt(x_pack[0 .. c * h], w13_list[e], gu_pack[0 .. c * 2 * inter], c, 2 * inter, h);
        i2_ops.softcappedSwiGluForwardSplit(gu_pack[0 .. c * 2 * inter], mid_pack[0 .. c * inter], c, inter, gate_cap, up_cap);
        i2_ops.matmulNt(mid_pack[0 .. c * inter], w2_list[e], out_pack[0 .. c * h], c, h, inter);
        for (0..c) |i| {
            const t: usize = tok_idx[s0 + i];
            const rw = pair_wt[s0 + i];
            const src = out_pack[i * h ..][0..h];
            const dst = y_moe[t * h ..][0..h];
            for (0..h) |d| dst[d] += rw * src[d];
        }
    }
}

fn deinitBlockStores(allocator: Allocator, io: std.Io, list: *std.ArrayList(q4_engine.Bf16CalibStore)) void {
    for (list.items) |*s| {
        const p_dup = allocator.dupe(u8, s.path) catch null;
        s.deinit();
        if (p_dup) |p| {
            defer allocator.free(p);
            std.Io.Dir.cwd().deleteFile(io, p) catch {};
        }
    }
    list.deinit(allocator);
}

/// Runs the production streaming Inkling-2-Mini 48-visit looped calibration +
/// pooled Hessian + frozen-code `row_scale` QAD pipeline over real 15-domain
/// corpus windows and emits `qad.json` (`qad_inkling2_run_v1`). Matches
/// `hix2/src/model/inkling2/visit_ops.zig` for `attn_res` block-state
/// accumulation and cross-pass `msg_queries`/`msg_gate` mixing.
pub fn runInkling2Pipeline(
    allocator: Allocator,
    io: std.Io,
    model_dir: []const u8,
    corpus_path: []const u8,
    out_dir: []const u8,
    scratch_dir: []const u8,
    manifest_sha: []const u8,
    n_train: usize,
    n_eval: usize,
    seq_len: usize,
    rcfg: RunConfig,
    report_path_opt: ?[]const u8,
) !void {
    const cfg_path = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
    defer allocator.free(cfg_path);
    const cf = try openFileFlex(io, cfg_path, .{});
    defer cf.close(io);
    var cfr = cf.reader(io, &.{});
    const cfg_bytes = try cfr.interface.allocRemaining(allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(cfg_bytes);
    const cfg = try i2_cfg.parseConfigJson(allocator, cfg_bytes);

    var tok = try tok_mod.BpeTokenizer.loadAutoFromDirIo(allocator, io, model_dir);
    defer tok.deinit();

    var splits = try q4_engine.loadRealDomainSplits(allocator, io, corpus_path, manifest_sha, &tok, n_train, n_eval, seq_len);
    defer splits.deinit();

    var sr = try shards.SourceReader.open(allocator, io, model_dir, .{});
    defer sr.deinit();
    var src = try dsv_source.Source.open(allocator, io, model_dir);
    defer src.deinit();

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);
    _ = try exportStaticTextShard(allocator, io, &sr, out_dir);
    const static_path = try std.fs.path.join(allocator, &.{ out_dir, "static.safetensors" });
    defer allocator.free(static_path);
    var static_sr = try shards.SourceReader.open(allocator, io, static_path, .{});
    defer static_sr.deinit();
    const has_vision = try q4_engine.exportVisionShard(allocator, io, &sr, out_dir);
    const has_mtp = try preserveMtpCompanion(allocator, io, &sr, model_dir, out_dir);
    try copyInklingMetadataFiles(allocator, io, model_dir, out_dir);
    std.debug.print("qad-inkling2: preserved companion shards vision={} mtp={}\n", .{ has_vision, has_mtp });

    if (rcfg.final_kl) return error.FinalKlNotSupportedForInkling2;

    const total_seqs = n_train + n_eval;
    const h = cfg.hidden_size;
    const inter = cfg.intermediate_size;
    const n_exp = cfg.n_routed_experts;
    const top_k = cfg.num_experts_per_tok;

    const sched = try cfg.buildVisitSchedule(allocator);
    defer allocator.free(sched);
    const visit_counts = try countVisitsPerLayer(allocator, cfg);
    defer allocator.free(visit_counts);
    const visits_seen = try allocator.alloc(usize, cfg.num_hidden_layers);
    defer allocator.free(visits_seen);
    @memset(visits_seen, 0);

    // Pooled visit storage per physical layer (disk-backed BF16 activations + routing files).
    const LayerPool = struct {
        n_visits: usize = 0,
        x_stores: std.ArrayList(q4_engine.Bf16CalibStore) = .empty,
        y_stores: std.ArrayList(q4_engine.Bf16CalibStore) = .empty,
        rids_paths: std.ArrayList([]u8) = .empty,
        rwts_paths: std.ArrayList([]u8) = .empty,

        fn deinit(self: *@This(), alloc: Allocator, io_h: std.Io) void {
            for (self.x_stores.items) |*s| {
                const p_dup = alloc.dupe(u8, s.path) catch null;
                s.deinit();
                if (p_dup) |p| {
                    defer alloc.free(p);
                    std.Io.Dir.cwd().deleteFile(io_h, p) catch {};
                }
            }
            self.x_stores.deinit(alloc);
            for (self.y_stores.items) |*s| {
                const p_dup = alloc.dupe(u8, s.path) catch null;
                s.deinit();
                if (p_dup) |p| {
                    defer alloc.free(p);
                    std.Io.Dir.cwd().deleteFile(io_h, p) catch {};
                }
            }
            self.y_stores.deinit(alloc);
            for (self.rids_paths.items) |p| {
                std.Io.Dir.cwd().deleteFile(io_h, p) catch {};
                alloc.free(p);
            }
            self.rids_paths.deinit(alloc);
            for (self.rwts_paths.items) |p| {
                std.Io.Dir.cwd().deleteFile(io_h, p) catch {};
                alloc.free(p);
            }
            self.rwts_paths.deinit(alloc);
        }
    };
    const pools = try allocator.alloc(LayerPool, cfg.num_hidden_layers);
    for (pools) |*p| p.* = .{};
    defer {
        for (pools) |*p| p.deinit(allocator, io);
        allocator.free(pools);
    }

    // Initial hidden stream from `model.llm.embed.weight` + `model.llm.embed_norm.weight`.
    const cur_path = try std.fs.path.join(allocator, &.{ scratch_dir, "inkling2-cur.bf16" });
    defer allocator.free(cur_path);
    const pre_path = try std.fs.path.join(allocator, &.{ scratch_dir, "inkling2-pre.bf16" });
    defer allocator.free(pre_path);
    const prev_path = try std.fs.path.join(allocator, &.{ scratch_dir, "inkling2-prev.bf16" });
    defer allocator.free(prev_path);
    var cur_store = try q4_engine.Bf16CalibStore.initFile(allocator, io, cur_path, total_seqs, seq_len, h);
    defer {
        cur_store.deinit();
        std.Io.Dir.cwd().deleteFile(io, cur_path) catch {};
    }
    var pre_store = try q4_engine.Bf16CalibStore.initFile(allocator, io, pre_path, total_seqs, seq_len, h);
    defer {
        pre_store.deinit();
        std.Io.Dir.cwd().deleteFile(io, pre_path) catch {};
    }
    var prev_store = try q4_engine.Bf16CalibStore.initFile(allocator, io, prev_path, total_seqs, seq_len, h);
    defer {
        prev_store.deinit();
        std.Io.Dir.cwd().deleteFile(io, prev_path) catch {};
    }
    var block_stores = std.ArrayList(q4_engine.Bf16CalibStore).empty;
    defer deinitBlockStores(allocator, io, &block_stores);
    var prev_block_stores = std.ArrayList(q4_engine.Bf16CalibStore).empty;
    defer deinitBlockStores(allocator, io, &prev_block_stores);
    var n_blocks: usize = 0;
    var n_pre: usize = 0;
    var n_prev: usize = 0;

    const embed_w = try readF32FieldReq(allocator, &sr, "model.llm.embed.weight");
    defer allocator.free(embed_w);
    const embed_norm_w = try readF32FieldReq(allocator, &sr, "model.llm.embed_norm.weight");
    defer allocator.free(embed_norm_w);
    const seq_buf = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(seq_buf);
    const all_tokens = try allocator.alloc(u32, total_seqs * seq_len);
    defer allocator.free(all_tokens);
    @memcpy(all_tokens[0 .. n_train * seq_len], splits.train_tokens);
    @memcpy(all_tokens[n_train * seq_len ..], splits.eval_tokens);
    for (0..total_seqs) |si| {
        for (0..seq_len) |t| {
            const tid = all_tokens[si * seq_len + t];
            const dst = seq_buf[t * h ..][0..h];
            i2_ops.plainRmsNorm(embed_w[@as(usize, tid) * h ..][0..h], embed_norm_w, dst, cfg.rms_norm_eps);
        }
        try cur_store.writeSeq(si, seq_buf);
    }

    // Track pre-loop state + block states + cross-pass queries across the 48-visit looped schedule.
    const msg_queries = try readF32FieldOpt(allocator, &sr, "model.llm.middle_cycle_cross_pass_queries");
    defer if (msg_queries) |p| allocator.free(p);
    const msg_kv_queries = try readF32FieldOpt(allocator, &sr, "model.llm.middle_cycle_cross_pass_kv_queries");
    defer if (msg_kv_queries) |p| allocator.free(p);

    const summaries = try allocator.alloc(LayerQadSummary, cfg.num_hidden_layers);
    defer allocator.free(summaries);

    var bpw_sum: f64 = 0.0;
    const x_mlp_buf = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(x_mlp_buf);
    const y_moe_buf = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(y_moe_buf);
    const rids_buf = try allocator.alloc(u16, seq_len * top_k);
    defer allocator.free(rids_buf);
    const rwts_buf = try allocator.alloc(f32, seq_len * top_k);
    defer allocator.free(rwts_buf);

    // Pre-allocate scratch for one attention + sconv + MoE visit.
    const q_dim = cfg.qDim();
    const kv_dim = cfg.kvDim();
    const q_raw = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(q_raw);
    const k_raw = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(k_raw);
    const v_raw = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(v_raw);
    const k_conv = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(k_conv);
    const v_conv = try allocator.alloc(f32, seq_len * kv_dim);
    defer allocator.free(v_conv);
    const gate_raw = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(gate_raw);
    const rel_raw = try allocator.alloc(f32, seq_len * cfg.num_attention_heads * cfg.d_rel);
    defer allocator.free(rel_raw);
    const sinks = try allocator.alloc(f32, seq_len * cfg.num_attention_heads);
    defer allocator.free(sinks);
    const ao_buf = try allocator.alloc(f32, seq_len * q_dim);
    defer allocator.free(ao_buf);
    const o_buf = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(o_buf);
    const o_conv = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(o_conv);
    const m_conv = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(m_conv);
    const gu_tmp = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(gu_tmp);
    const mid_tmp = try allocator.alloc(f32, inter);
    defer allocator.free(mid_tmp);
    const ye_tmp = try allocator.alloc(f32, h);
    defer allocator.free(ye_tmp);
    const hq_buf = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(hq_buf);
    const hk_buf = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(hk_buf);
    const hv_buf = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(hv_buf);
    const residual_buf = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(residual_buf);
    const prev_hid_buf = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(prev_hid_buf);
    var msg_bufs: [4][]f32 = undefined;
    for (0..4) |mi| msg_bufs[mi] = try allocator.alloc(f32, seq_len * h);
    defer for (0..4) |mi| allocator.free(msg_bufs[mi]);

    for (sched, 0..) |visit, v_idx| {
        const l = visit.layer_idx;
        var kbuf: [256]u8 = undefined;
        // Load dense weights for this visit's physical layer (`plain8`-dequantized
        // from exported `static.safetensors` for wq/wk/wv/wo/gate_attn so MoE QAD
        // compensates for the exact served `plain8` weights).
        const w_q = try readStaticPlain8OrF32(allocator, &static_sr, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wq_du", .{l}));
        defer allocator.free(w_q);
        const w_k = try readStaticPlain8OrF32(allocator, &static_sr, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wk_dv", .{l}));
        defer allocator.free(w_k);
        const w_v = try readStaticPlain8OrF32(allocator, &static_sr, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wv_dv", .{l}));
        defer allocator.free(w_v);
        const w_o = try readStaticPlain8OrF32(allocator, &static_sr, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wo_ud", .{l}));
        defer allocator.free(w_o);
        const w_gate = try readStaticPlain8OrF32(allocator, &static_sr, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.gate_attn", .{l}));
        defer allocator.free(w_gate);
        const w_rel = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.wr_du.weight", .{l}));
        defer allocator.free(w_rel);
        const w_sink = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.attn_sink_proj.weight", .{l}));
        defer allocator.free(w_sink);
        const q_sc = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.q_l2_clip.scale", .{l}));
        defer allocator.free(q_sc);
        const r_sc = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.rel_l2_clip.scale", .{l}));
        defer allocator.free(r_sc);
        const rel_proj = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.rel_logits_proj.proj", .{l}));
        defer allocator.free(rel_proj);
        const rel_proj_t = try allocator.alloc(f32, cfg.rel_extent * cfg.d_rel);
        defer allocator.free(rel_proj_t);
        for (0..cfg.d_rel) |ri| {
            for (0..cfg.rel_extent) |ci| rel_proj_t[ci * cfg.d_rel + ri] = rel_proj[ri * cfg.rel_extent + ci];
        }
        const attn_norm_w = if (visit.is_sliding)
            try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn_norm.weight", .{l}))
        else
            null;
        defer if (attn_norm_w) |p| allocator.free(p);
        const q_norm_w = if (!visit.is_sliding)
            try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.q_input_norm.weight", .{l}))
        else
            null;
        defer if (q_norm_w) |p| allocator.free(p);
        const k_norm_w = if (!visit.is_sliding)
            try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.k_input_norm.weight", .{l}))
        else
            null;
        defer if (k_norm_w) |p| allocator.free(p);
        const v_norm_w = if (!visit.is_sliding)
            try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.v_input_norm.weight", .{l}))
        else
            null;
        defer if (v_norm_w) |p| allocator.free(p);
        const attn_ar_q = if (l > 0)
            try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.attn_res.attn_queries.{d}", .{l - 1}))
        else
            null;
        defer if (attn_ar_q) |p| allocator.free(p);
        const mlp_ar_q = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.attn_res.mlp_queries.{d}", .{l}));
        defer allocator.free(mlp_ar_q);
        const mlp_norm_w = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp_norm.weight", .{l}));
        defer allocator.free(mlp_norm_w);
        var ctrls_qkv: ?[3]MsgControllerWeights = null;
        var ctrl_mlp: ?MsgControllerWeights = null;
        if (visit.has_msgs) {
            const c_attn = try MsgControllerWeights.load(allocator, &sr, l, "attn");
            errdefer {
                var tmp = c_attn;
                tmp.deinit(allocator);
            }
            const c_k = try MsgControllerWeights.load(allocator, &sr, l, "k");
            errdefer {
                var tmp = c_k;
                tmp.deinit(allocator);
            }
            const c_v = try MsgControllerWeights.load(allocator, &sr, l, "v");
            errdefer {
                var tmp = c_v;
                tmp.deinit(allocator);
            }
            ctrls_qkv = .{ c_attn, c_k, c_v };
            ctrl_mlp = try MsgControllerWeights.load(allocator, &sr, l, "mlp");
        }
        defer {
            if (ctrls_qkv) |*cs| for (cs) |*c| c.deinit(allocator);
            if (ctrl_mlp) |*cm| cm.deinit(allocator);
        }
        const pa_conv_w = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn_sconv.weight", .{l}));
        defer allocator.free(pa_conv_w);
        const pm_conv_w = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp_sconv.weight", .{l}));
        defer allocator.free(pm_conv_w);
        const k_sw_fmt = if (visit.is_sliding)
            try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.k_sconv.weight", .{l})
        else
            try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.k_sconv.static_w", .{l});
        const k_sw = try readF32FieldReq(allocator, &sr, k_sw_fmt);
        defer allocator.free(k_sw);
        const v_sw_fmt = if (visit.is_sliding)
            try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.v_sconv.weight", .{l})
        else
            try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.v_sconv.static_w", .{l});
        const v_sw = try readF32FieldReq(allocator, &sr, v_sw_fmt);
        defer allocator.free(v_sw);
        const k_dw_proj = if (!visit.is_sliding) try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.k_sconv.weight_proj", .{l})) else null;
        defer if (k_dw_proj) |p| allocator.free(p);
        const v_dw_proj = if (!visit.is_sliding) try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.attn.v_sconv.weight_proj", .{l})) else null;
        defer if (v_dw_proj) |p| allocator.free(p);
        const w_router = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.gate.weight", .{l}));
        defer allocator.free(w_router);
        const router_bias = try readF32FieldReq(allocator, &sr, try std.fmt.bufPrint(&kbuf, "model.llm.layers.{d}.mlp.gate.bias", .{l}));
        defer allocator.free(router_bias);

        // Decode this layer's routed experts once via `dsv_source` (NVFP4/MXFP8 -> f32).
        const w13_list = try allocator.alloc([]f32, n_exp);
        var w13_loaded: usize = 0;
        defer {
            for (w13_list[0..w13_loaded]) |p| allocator.free(p);
            allocator.free(w13_list);
        }
        const w2_list = try allocator.alloc([]f32, n_exp);
        var w2_loaded: usize = 0;
        defer {
            for (w2_list[0..w2_loaded]) |p| allocator.free(p);
            allocator.free(w2_list);
        }
        for (0..n_exp) |ei| {
            const pair = try decodeExpertPairF32(allocator, &src, l, ei, inter, h);
            w13_list[ei] = pair.w13;
            w13_loaded += 1;
            w2_list[ei] = pair.w2;
            w2_loaded += 1;
        }

        // Allocate per-visit scratch stores for pooling across loop passes.
        const xp = try std.fmt.allocPrint(allocator, "{s}/v{d:0>2}_L{d:0>2}_x.bf16", .{ scratch_dir, v_idx, l });
        defer allocator.free(xp);
        const yp = try std.fmt.allocPrint(allocator, "{s}/v{d:0>2}_L{d:0>2}_y.bf16", .{ scratch_dir, v_idx, l });
        defer allocator.free(yp);
        var x_store = try q4_engine.Bf16CalibStore.initFile(allocator, io, xp, total_seqs, seq_len, h);
        errdefer x_store.deinit();
        var y_store = try q4_engine.Bf16CalibStore.initFile(allocator, io, yp, total_seqs, seq_len, h);
        errdefer y_store.deinit();
        const rids_p = try std.fmt.allocPrint(allocator, "{s}/v{d:0>2}_L{d:0>2}_rids.bin", .{ scratch_dir, v_idx, l });
        errdefer allocator.free(rids_p);
        const rwts_p = try std.fmt.allocPrint(allocator, "{s}/v{d:0>2}_L{d:0>2}_rwts.bin", .{ scratch_dir, v_idx, l });
        errdefer allocator.free(rwts_p);
        const rids_f = try createFileFlex(io, rids_p, .{ .truncate = true });
        defer rids_f.close(io);
        const rwts_f = try createFileFlex(io, rwts_p, .{ .truncate = true });
        defer rwts_f.close(io);

        // Pre-loop snapshot and cross-pass reset matching `hix2/src/model/inkling2/visit_ops.zig:submitPreLoopMessages`.
        if (visit.pass_idx == 0 and l == cfg.loop_start) {
            n_pre = n_blocks;
            try copyCalibStore(&cur_store, &pre_store, seq_buf, total_seqs);
        }
        if (visit.has_msgs and l == cfg.loop_start) {
            n_prev = if (n_blocks > n_pre + 1) (n_blocks - n_pre - 1) else 0;
            try copyCalibStore(&cur_store, &prev_store, seq_buf, total_seqs);
            for (0..n_prev) |bi| {
                const dst_pb = try ensureBlockStore(allocator, io, &prev_block_stores, bi, scratch_dir, "inkling2-prevblk", total_seqs, seq_len, h);
                try copyCalibStore(&block_stores.items[n_pre + 1 + bi], dst_pb, seq_buf, total_seqs);
            }
            try copyCalibStore(&pre_store, &cur_store, seq_buf, total_seqs);
            n_blocks = n_pre;
        }
        if (visit.is_boundary) {
            _ = try ensureBlockStore(allocator, io, &block_stores, n_blocks, scratch_dir, "inkling2-blk", total_seqs, seq_len, h);
        }

        // Parallelize per-sequence forward across worker threads (each owns disjoint scratch buffers
        // and reads/writes disjoint sequence offsets via positional pread/pwrite).
        const VisitWorkerCtx = struct {
            alloc: Allocator,
            io: std.Io,
            cfg: i2_cfg.Config,
            visit: i2_cfg.VisitEntry,
            l: usize,
            total_seqs: usize,
            seq_len: usize,
            h: usize,
            inter: usize,
            q_dim: usize,
            kv_dim: usize,
            n_exp: usize,
            top_k: usize,
            n_blocks: usize,
            n_prev: usize,
            cur_store: *const q4_engine.Bf16CalibStore,
            prev_store: *const q4_engine.Bf16CalibStore,
            block_stores: []const q4_engine.Bf16CalibStore,
            prev_block_stores: []const q4_engine.Bf16CalibStore,
            x_store: *const q4_engine.Bf16CalibStore,
            y_store: *const q4_engine.Bf16CalibStore,
            rids_f: std.Io.File,
            rwts_f: std.Io.File,
            msg_queries: ?[]const f32,
            msg_kv_queries: ?[]const f32,
            attn_ar_q: ?[]const f32,
            mlp_ar_q: []const f32,
            ctrls_qkv: ?[3]MsgControllerWeights,
            ctrl_mlp: ?MsgControllerWeights,
            attn_norm_w: ?[]const f32,
            q_norm_w: ?[]const f32,
            k_norm_w: ?[]const f32,
            v_norm_w: ?[]const f32,
            mlp_norm_w: []const f32,
            w_q: []const f32,
            w_k: []const f32,
            w_v: []const f32,
            w_o: []const f32,
            w_gate: []const f32,
            w_rel: []const f32,
            w_sink: []const f32,
            q_sc: []const f32,
            r_sc: []const f32,
            rel_proj_t: []const f32,
            pa_conv_w: []const f32,
            pm_conv_w: []const f32,
            k_sw: []const f32,
            v_sw: []const f32,
            k_dw_proj: ?[]const f32,
            v_dw_proj: ?[]const f32,
            w_router: []const f32,
            router_bias: []const f32,
            w13_list: []const []const f32,
            w2_list: []const []const f32,
            next_si: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
            err_flag: std.atomic.Value(bool) = std.atomic.Value(bool).init(false),
            err_mu: std.Io.Mutex = .init,
            first_err: ?anyerror = null,

            fn run(self: *@This()) void {
                self.runInner() catch |err| {
                    self.err_mu.lockUncancelable(self.io);
                    if (self.first_err == null) self.first_err = err;
                    self.err_mu.unlock(self.io);
                    self.err_flag.store(true, .release);
                };
            }

            fn runInner(self: *@This()) !void {
                const a = self.alloc;
                const sl = self.seq_len;
                const hh = self.h;
                const bf16_tmp = try a.alloc(u16, sl * hh);
                defer a.free(bf16_tmp);
                const s_buf = try a.alloc(f32, sl * hh);
                defer a.free(s_buf);
                const hq = try a.alloc(f32, sl * hh);
                defer a.free(hq);
                const hk = try a.alloc(f32, sl * hh);
                defer a.free(hk);
                const hv = try a.alloc(f32, sl * hh);
                defer a.free(hv);
                const res = try a.alloc(f32, sl * hh);
                defer a.free(res);
                const ph = try a.alloc(f32, sl * hh);
                defer a.free(ph);
                const qr = try a.alloc(f32, sl * self.q_dim);
                defer a.free(qr);
                const kr = try a.alloc(f32, sl * self.kv_dim);
                defer a.free(kr);
                const vr = try a.alloc(f32, sl * self.kv_dim);
                defer a.free(vr);
                const kc = try a.alloc(f32, sl * self.kv_dim);
                defer a.free(kc);
                const vc = try a.alloc(f32, sl * self.kv_dim);
                defer a.free(vc);
                const gr = try a.alloc(f32, sl * self.q_dim);
                defer a.free(gr);
                const rr = try a.alloc(f32, sl * self.cfg.num_attention_heads * self.cfg.d_rel);
                defer a.free(rr);
                const sk = try a.alloc(f32, sl * self.cfg.num_attention_heads);
                defer a.free(sk);
                const ao = try a.alloc(f32, sl * self.q_dim);
                defer a.free(ao);
                const ob = try a.alloc(f32, sl * hh);
                defer a.free(ob);
                const oc = try a.alloc(f32, sl * hh);
                defer a.free(oc);
                const mc = try a.alloc(f32, sl * hh);
                defer a.free(mc);
                const xm = try a.alloc(f32, sl * hh);
                defer a.free(xm);
                const ym = try a.alloc(f32, sl * hh);
                defer a.free(ym);
                const ri_b = try a.alloc(u16, sl * self.top_k);
                defer a.free(ri_b);
                const rw_b = try a.alloc(f32, sl * self.top_k);
                defer a.free(rw_b);
                var mb: [4][]f32 = undefined;
                for (0..4) |mi| mb[mi] = try a.alloc(f32, sl * hh);
                defer for (0..4) |mi| a.free(mb[mi]);

                var empty_d: [0]f32 = .{};
                const db: []f32 = if (!self.visit.is_sliding) try a.alloc(f32, sl * self.cfg.num_key_value_heads * 4) else empty_d[0..];
                defer if (!self.visit.is_sliding) a.free(db);

                const bb = try a.alloc([]f32, self.n_blocks);
                var ba: usize = 0;
                defer {
                    for (bb[0..ba]) |p| a.free(p);
                    a.free(bb);
                }
                for (0..self.n_blocks) |bi| {
                    bb[bi] = try a.alloc(f32, sl * hh);
                    ba += 1;
                }
                const bc = try a.alloc([]const f32, self.n_blocks);
                defer a.free(bc);
                for (0..self.n_blocks) |bi| bc[bi] = bb[bi];
                const bmc = try a.alloc([]const f32, self.n_blocks + @as(usize, if (self.visit.is_boundary) 1 else 0));
                defer a.free(bmc);
                for (0..self.n_blocks) |bi| bmc[bi] = bb[bi];
                if (self.visit.is_boundary) bmc[self.n_blocks] = s_buf;

                const pbb = try a.alloc([]f32, if (self.visit.has_msgs) self.n_prev else 0);
                var pba: usize = 0;
                defer {
                    for (pbb[0..pba]) |p| a.free(p);
                    a.free(pbb);
                }
                const pbc = try a.alloc([]const f32, pbb.len);
                defer a.free(pbc);
                for (0..pbb.len) |bi| {
                    pbb[bi] = try a.alloc(f32, sl * hh);
                    pba += 1;
                    pbc[bi] = pbb[bi];
                }

                while (!self.err_flag.load(.acquire)) {
                    const si = self.next_si.fetchAdd(1, .monotonic);
                    if (si >= self.total_seqs) break;
                    try readBf16SeqPos(self.cur_store, si, bf16_tmp, s_buf);
                    for (0..self.n_blocks) |bi| try readBf16SeqPos(&self.block_stores[bi], si, bf16_tmp, bb[bi]);
                    var msgs_const: ?[4][]const f32 = null;
                    if (self.visit.has_msgs) {
                        const cpq = self.msg_queries orelse return error.MissingCrossPassQueries;
                        const cpkvq = self.msg_kv_queries orelse return error.MissingCrossPassKvQueries;
                        try readBf16SeqPos(self.prev_store, si, bf16_tmp, ph);
                        for (0..self.n_prev) |bi| try readBf16SeqPos(&self.prev_block_stores[bi], si, bf16_tmp, pbb[bi]);
                        try i2_ops.assembleCrossPassMessages(a, pbc, ph, cpq, cpkvq, self.l - self.cfg.loop_start, mb, sl, hh, self.cfg.rms_norm_eps);
                        msgs_const = .{ mb[0], mb[1], mb[2], mb[3] };
                    }
                    try evalStageAAttnInput(
                        a,
                        self.l,
                        self.visit.is_sliding,
                        self.visit.has_msgs,
                        s_buf,
                        bc,
                        self.attn_ar_q,
                        msgs_const,
                        self.ctrls_qkv,
                        self.attn_norm_w,
                        self.q_norm_w,
                        self.k_norm_w,
                        self.v_norm_w,
                        hq,
                        hk,
                        hv,
                        sl,
                        hh,
                        self.cfg.loop_gate_rank,
                        self.cfg.rms_norm_eps,
                    );
                    i2_ops.matmulNt(hq, self.w_q, qr, sl, self.q_dim, hh);
                    i2_ops.matmulNt(hk, self.w_k, kr, sl, self.kv_dim, hh);
                    i2_ops.matmulNt(hv, self.w_v, vr, sl, self.kv_dim, hh);
                    i2_ops.matmulNt(hq, self.w_gate, gr, sl, self.q_dim, hh);
                    i2_ops.matmulNt(hq, self.w_rel, rr, sl, self.cfg.num_attention_heads * self.cfg.d_rel, hh);
                    i2_ops.matmulNt(hq, self.w_sink, sk, sl, self.cfg.num_attention_heads, hh);
                    if (self.visit.is_sliding) {
                        i2_ops.staticCausalSconv(kr, self.k_sw, kc, sl, self.kv_dim);
                        i2_ops.staticCausalSconv(vr, self.v_sw, vc, sl, self.kv_dim);
                    } else {
                        i2_ops.matmulNt(hk, self.k_dw_proj.?, db, sl, self.cfg.num_key_value_heads * 4, hh);
                        i2_ops.dynamicCausalSconv(kr, self.k_sw, db, kc, sl, self.kv_dim, self.cfg.num_key_value_heads);
                        i2_ops.matmulNt(hv, self.v_dw_proj.?, db, sl, self.cfg.num_key_value_heads * 4, hh);
                        i2_ops.dynamicCausalSconv(vr, self.v_sw, db, vc, sl, self.kv_dim, self.cfg.num_key_value_heads);
                    }
                    try i2_ops.relAttnForward(
                        a,
                        qr,
                        kc,
                        vc,
                        self.q_sc,
                        rr,
                        self.r_sc,
                        self.rel_proj_t,
                        sk,
                        gr,
                        ao,
                        sl,
                        self.cfg.num_attention_heads,
                        self.cfg.num_key_value_heads,
                        self.cfg.head_dim,
                        self.cfg.d_rel,
                        self.cfg.rel_extent,
                        if (self.visit.is_sliding) self.cfg.sliding_window_size else 0,
                        self.cfg.qk_l2_clip_threshold,
                        self.cfg.rel_l2_clip_threshold,
                        self.cfg.log_scaling_alpha,
                        @floatFromInt(self.cfg.log_scaling_n_floor),
                        self.cfg.rms_norm_eps,
                    );
                    i2_ops.matmulNt(ao, self.w_o, ob, sl, hh, self.q_dim);
                    i2_ops.staticCausalSconv(ob, self.pa_conv_w, oc, sl, hh);
                    if (self.visit.is_boundary) {
                        try writeBf16SeqPos(&self.block_stores[self.n_blocks], si, bf16_tmp, s_buf);
                        @memcpy(res, oc);
                    } else {
                        for (0..sl * hh) |i| res[i] = s_buf[i] + oc[i];
                    }
                    try evalStageD3MlpInput(
                        a,
                        self.visit.has_msgs,
                        res,
                        bmc,
                        self.mlp_ar_q,
                        if (msgs_const) |ms| ms[3] else null,
                        self.ctrl_mlp,
                        self.mlp_norm_w,
                        xm,
                        sl,
                        hh,
                        self.cfg.loop_gate_rank,
                        self.cfg.rms_norm_eps,
                    );
                    try i2_ops.sigmoidRouterTopk(a, xm, self.w_router, self.router_bias, ri_b, rw_b, sl, hh, self.n_exp, self.top_k, self.cfg.route_scale);
                    try evalMoEGroupedBatched(
                        a,
                        xm,
                        self.w13_list,
                        self.w2_list,
                        ri_b,
                        rw_b,
                        ym,
                        sl,
                        hh,
                        self.inter,
                        self.n_exp,
                        self.top_k,
                        self.cfg.mlp_gate_softcap,
                        self.cfg.mlp_up_softcap,
                    );
                    try writeBf16SeqPos(self.x_store, si, bf16_tmp, xm);
                    try writeBf16SeqPos(self.y_store, si, bf16_tmp, ym);
                    try self.rids_f.writePositionalAll(self.io, std.mem.sliceAsBytes(ri_b), @as(u64, si) * ri_b.len * 2);
                    try self.rwts_f.writePositionalAll(self.io, std.mem.sliceAsBytes(rw_b), @as(u64, si) * rw_b.len * 4);
                    i2_ops.staticCausalSconv(ym, self.pm_conv_w, mc, sl, hh);
                    for (0..sl * hh) |i| s_buf[i] = res[i] + mc[i];
                    try writeBf16SeqPos(self.cur_store, si, bf16_tmp, s_buf);
                }
            }
        };

        var wctx = VisitWorkerCtx{
            .alloc = allocator,
            .io = io,
            .cfg = cfg,
            .visit = visit,
            .l = l,
            .total_seqs = total_seqs,
            .seq_len = seq_len,
            .h = h,
            .inter = inter,
            .q_dim = q_dim,
            .kv_dim = kv_dim,
            .n_exp = n_exp,
            .top_k = top_k,
            .n_blocks = n_blocks,
            .n_prev = n_prev,
            .cur_store = &cur_store,
            .prev_store = &prev_store,
            .block_stores = block_stores.items,
            .prev_block_stores = prev_block_stores.items,
            .x_store = &x_store,
            .y_store = &y_store,
            .rids_f = rids_f,
            .rwts_f = rwts_f,
            .msg_queries = msg_queries,
            .msg_kv_queries = msg_kv_queries,
            .attn_ar_q = attn_ar_q,
            .mlp_ar_q = mlp_ar_q,
            .ctrls_qkv = ctrls_qkv,
            .ctrl_mlp = ctrl_mlp,
            .attn_norm_w = attn_norm_w,
            .q_norm_w = q_norm_w,
            .k_norm_w = k_norm_w,
            .v_norm_w = v_norm_w,
            .mlp_norm_w = mlp_norm_w,
            .w_q = w_q,
            .w_k = w_k,
            .w_v = w_v,
            .w_o = w_o,
            .w_gate = w_gate,
            .w_rel = w_rel,
            .w_sink = w_sink,
            .q_sc = q_sc,
            .r_sc = r_sc,
            .rel_proj_t = rel_proj_t,
            .pa_conv_w = pa_conv_w,
            .pm_conv_w = pm_conv_w,
            .k_sw = k_sw,
            .v_sw = v_sw,
            .k_dw_proj = k_dw_proj,
            .v_dw_proj = v_dw_proj,
            .w_router = w_router,
            .router_bias = router_bias,
            .w13_list = @ptrCast(w13_list),
            .w2_list = @ptrCast(w2_list),
        };
        const n_workers: usize = if (total_seqs >= 8) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
        const VisitPoolWrap = struct {
            wctx: *VisitWorkerCtx,
            fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                const self_w: *@This() = @ptrCast(@alignCast(raw));
                self_w.wctx.run();
            }
        };
        var vwrap = VisitPoolWrap{ .wctx = &wctx };
        qad_pool.parallelDispatch(n_workers, &vwrap, VisitPoolWrap.dispatch);
        if (wctx.first_err) |err| return err;
        if (visit.is_boundary) n_blocks += 1;

        try pools[l].x_stores.append(allocator, x_store);
        try pools[l].y_stores.append(allocator, y_store);
        try pools[l].rids_paths.append(allocator, rids_p);
        try pools[l].rwts_paths.append(allocator, rwts_p);
        pools[l].n_visits += 1;
        visits_seen[l] += 1;

        // When this layer's final visit completes (visit 3/3 for loop layers 6..17),
        // stream pooled samples from disk in QAD-sized batches, run Hessian + HI2 v7 encode + QAD,
        // export, and free.
        if (visits_seen[l] == visit_counts[l]) {
            const nv = pools[l].n_visits;
            const n_samples = nv * total_seqs;
            const rids_files = try allocator.alloc(std.Io.File, nv);
            var rf_open: usize = 0;
            defer {
                for (rids_files[0..rf_open]) |f| f.close(io);
                allocator.free(rids_files);
            }
            const rwts_files = try allocator.alloc(std.Io.File, nv);
            var wf_open: usize = 0;
            defer {
                for (rwts_files[0..wf_open]) |f| f.close(io);
                allocator.free(rwts_files);
            }
            for (0..nv) |vi| {
                rids_files[vi] = try openFileFlex(io, pools[l].rids_paths.items[vi], .{});
                rf_open += 1;
                rwts_files[vi] = try openFileFlex(io, pools[l].rwts_paths.items[vi], .{});
                wf_open += 1;
            }
            const bf16_read_tmp = try allocator.alloc(u16, seq_len * h);
            defer allocator.free(bf16_read_tmp);

            const DiskCtx = struct {
                io: std.Io,
                total_seqs: usize,
                n_train: usize,
                x_stores: []const q4_engine.Bf16CalibStore,
                y_stores: []const q4_engine.Bf16CalibStore,
                rids_files: []const std.Io.File,
                rwts_files: []const std.Io.File,
                bf16_tmp: []u16,

                fn isTrain(ptr: ?*const anyopaque, idx: usize) bool {
                    const c: *const @This() = @ptrCast(@alignCast(ptr.?));
                    return (idx % c.total_seqs) < c.n_train;
                }
                fn readX(ptr: ?*const anyopaque, idx: usize, x_out: []f32) anyerror!void {
                    const c: *const @This() = @ptrCast(@alignCast(ptr.?));
                    const vi = idx / c.total_seqs;
                    const si = idx % c.total_seqs;
                    try readBf16SeqPos(&c.x_stores[vi], si, c.bf16_tmp, x_out);
                }
                fn readRoute(ptr: ?*const anyopaque, idx: usize, rids_out: []u16, rwts_out: []f32) anyerror!void {
                    const c: *const @This() = @ptrCast(@alignCast(ptr.?));
                    const vi = idx / c.total_seqs;
                    const si = idx % c.total_seqs;
                    const rn = try c.rids_files[vi].readPositionalAll(c.io, std.mem.sliceAsBytes(rids_out), @as(u64, si) * rids_out.len * 2);
                    if (rn != rids_out.len * 2) return error.TruncatedCalibStore;
                    const wn = try c.rwts_files[vi].readPositionalAll(c.io, std.mem.sliceAsBytes(rwts_out), @as(u64, si) * rwts_out.len * 4);
                    if (wn != rwts_out.len * 4) return error.TruncatedCalibStore;
                }
                fn readY(ptr: ?*const anyopaque, idx: usize, y_out: []f32) anyerror!void {
                    const c: *const @This() = @ptrCast(@alignCast(ptr.?));
                    const vi = idx / c.total_seqs;
                    const si = idx % c.total_seqs;
                    try readBf16SeqPos(&c.y_stores[vi], si, c.bf16_tmp, y_out);
                }
            };
            const dctx = DiskCtx{
                .io = io,
                .total_seqs = total_seqs,
                .n_train = n_train,
                .x_stores = pools[l].x_stores.items,
                .y_stores = pools[l].y_stores.items,
                .rids_files = rids_files,
                .rwts_files = rwts_files,
                .bf16_tmp = bf16_read_tmp,
            };

            const w13_const: []const []const f32 = @ptrCast(w13_list);
            const w2_const: []const []const f32 = @ptrCast(w2_list);
            summaries[l] = try quantizeAndTrainLayerStreamed(
                allocator,
                io,
                l,
                nv,
                cfg,
                rcfg,
                w13_const,
                w2_const,
                .{
                    .n_samples = n_samples,
                    .seq_len = seq_len,
                    .top_k = top_k,
                    .h = h,
                    .ctx = @ptrCast(&dctx),
                    .is_train_fn = DiskCtx.isTrain,
                    .read_x_fn = DiskCtx.readX,
                    .read_route_fn = DiskCtx.readRoute,
                    .read_y_fn = DiskCtx.readY,
                },
                out_dir,
            );
            bpw_sum += summaries[l].mean_routed_bpw;
            std.debug.print(
                "qad-inkling2: L{d:0>2}/{d} visits={d} bpw={d:.3} plain8={d} base_val={e:.4} post_val={e:.4} accepted={} skipped={d} phases=[hess={d:.2}s vit={d:.2}s qad={d:.2}s exp={d:.2}s]\n",
                .{
                    l + 1,
                    cfg.num_hidden_layers,
                    nv,
                    summaries[l].mean_routed_bpw,
                    summaries[l].n_plain8_experts,
                    summaries[l].base_val_mse,
                    summaries[l].post_val_mse,
                    summaries[l].accepted,
                    summaries[l].skipped_steps,
                    summaries[l].hessian_s,
                    summaries[l].viterbi_s,
                    summaries[l].qad_s,
                    summaries[l].export_s,
                },
            );
            pools[l].deinit(allocator, io);
            pools[l] = .{};
        }
    }

    const avg_layer_bpw: f64 = if (summaries.len > 0) bpw_sum / @as(f64, @floatFromInt(summaries.len)) else 0.0;
    try q4_engine.writeQuantizedConfigJson(allocator, io, cfg_bytes, out_dir, rcfg.recipe, avg_layer_bpw, has_vision, has_mtp);
    const indexed_tensors = try writeMainSafetensorsIndex(allocator, io, out_dir);
    std.debug.print("qad-inkling2: wrote config.json (hi2 v7.0, avg_layer_bpw={d:.4}, has_vision={}, has_mtp={}) and {s} ({d} tensors)\n", .{
        avg_layer_bpw,
        has_vision,
        has_mtp,
        shards.INDEX_FILE_NAME,
        indexed_tensors,
    });

    const rpath = report_path_opt orelse try std.fs.path.join(allocator, &.{ out_dir, "qad.json" });
    defer if (report_path_opt == null) allocator.free(rpath);
    var jbuf = std.Io.Writer.Allocating.init(allocator);
    defer jbuf.deinit();
    const w = &jbuf.writer;
    try w.print(
        "{{\"schema\":\"{s}\",\"recipe\":\"{s}\",\"layers\":{d},\"visits_total\":{d},\"avg_layer_bpw\":{d:.4},\"has_vision\":{},\"has_mtp\":{},\"steps\":{d},\"batch\":{d},\"seq_len\":{d},\"rfs_a\":{d:.3},\"l2_reg\":{e:.3},\"eval_every\":{d},\"final_kl_enabled\":{},\"provenance\":",
        .{ SCHEMA_NAME, rcfg.recipe.name(), cfg.num_hidden_layers, sched.len, avg_layer_bpw, has_vision, has_mtp, rcfg.steps, rcfg.batch, seq_len, rcfg.rfs_a, rcfg.l2_reg, rcfg.eval_every, rcfg.final_kl },
    );
    try calib_m.writeProvenanceJson(w, &splits.provenance, &splits.per_cat_train_tokens, &splits.per_cat_eval_tokens);
    try w.writeAll(",\"layer_reports\":[");
    for (summaries, 0..) |sm, idx| {
        if (idx > 0) try w.writeAll(",");
        try w.print(
            "{{\"layer\":{d},\"visits\":{d},\"bpw\":{d:.4},\"plain8\":{d},\"base_val_mse\":{e:.6},\"post_val_mse\":{e:.6},\"accepted\":{},\"skipped_steps\":{d},\"dead_w13\":{d},\"dead_w2_tot\":{d},\"hessian_s\":{d:.3},\"viterbi_s\":{d:.3},\"qad_s\":{d:.3},\"export_s\":{d:.3}}}",
            .{ sm.layer_idx, sm.visit_count, sm.mean_routed_bpw, sm.n_plain8_experts, sm.base_val_mse, sm.post_val_mse, sm.accepted, sm.skipped_steps, sm.dead_w13_cols, sm.dead_w2_cols_tot, sm.hessian_s, sm.viterbi_s, sm.qad_s, sm.export_s },
        );
    }
    try w.writeAll("]}\n");
    const rf = try createFileFlex(io, rpath, .{ .truncate = true });
    defer rf.close(io);
    try rf.writeStreamingAll(io, jbuf.written());
}

test "qad_inkling2_engine pooled looped QAD + softcapped SwiGLU grad parity + companion preservation" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const src_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/src", .{tmp.sub_path});
    defer alloc.free(src_dir);
    const out_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/out", .{tmp.sub_path});
    defer alloc.free(out_dir);
    const empty_src_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/empty_src", .{tmp.sub_path});
    defer alloc.free(empty_src_dir);
    const empty_out_dir = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}/empty_out", .{tmp.sub_path});
    defer alloc.free(empty_out_dir);
    try std.Io.Dir.cwd().createDirPath(io, src_dir);
    try std.Io.Dir.cwd().createDirPath(io, empty_src_dir);

    const vis_bytes = [_]u8{ 0x3C, 0x00, 0x3F, 0x80, 0x40, 0x00, 0x3B, 0xF0 };
    const dense_bytes = [_]u8{ 0x3F, 0x80, 0x00, 0x00 };
    const mtp_bytes = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD, 0x11, 0x22, 0x33, 0x44 };
    const main_path = try std.fs.path.join(alloc, &.{ src_dir, "model-00001-of-00001.safetensors" });
    defer alloc.free(main_path);
    try sw.write(alloc, io, main_path, &.{
        .{ .name = "model.llm.embed_norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &dense_bytes },
        .{ .name = "model.visual.proj_out.weight", .dtype = "BF16", .shape = &.{4}, .data = &vis_bytes },
        .{ .name = "model.llm.layers.0.mlp.experts.w13_weight", .dtype = "U8", .shape = &.{4}, .data = &dense_bytes },
    });

    const idx_src_path = try std.fs.path.join(alloc, &.{ src_dir, shards.INDEX_FILE_NAME });
    defer alloc.free(idx_src_path);
    const idx_f = try createFileFlex(io, idx_src_path, .{ .truncate = true });
    defer idx_f.close(io);
    try idx_f.writeStreamingAll(io,
        \\{"metadata":{"total_size":16},"weight_map":{
        \\"model.llm.embed_norm.weight":"model-00001-of-00001.safetensors",
        \\"model.visual.proj_out.weight":"model-00001-of-00001.safetensors",
        \\"model.llm.layers.0.mlp.experts.w13_weight":"model-00001-of-00001.safetensors"
        \\}}
    );

    const mtp_src_path = try std.fs.path.join(alloc, &.{ src_dir, "mtp.safetensors" });
    defer alloc.free(mtp_src_path);
    try sw.write(alloc, io, mtp_src_path, &.{
        .{ .name = "fuse_weight", .dtype = "BF16", .shape = &.{4}, .data = &mtp_bytes },
    });

    for ([_]struct { name: []const u8, body: []const u8 }{
        .{ .name = "tokenizer.json", .body = "{}" },
        .{ .name = "hf_quant_config.json", .body = "{\"quant_method\":\"modelopt\"}" },
    }) |mf| {
        const p = try std.fs.path.join(alloc, &.{ src_dir, mf.name });
        defer alloc.free(p);
        const f = try createFileFlex(io, p, .{ .truncate = true });
        defer f.close(io);
        try f.writeStreamingAll(io, mf.body);
    }

    var sr = try shards.SourceReader.open(alloc, io, src_dir, .{});
    defer sr.deinit();

    const n_static = try exportStaticTextShard(alloc, io, &sr, out_dir);
    try std.testing.expectEqual(@as(usize, 1), n_static);
    const has_vision = try q4_engine.exportVisionShard(alloc, io, &sr, out_dir);
    const has_mtp = try preserveMtpCompanion(alloc, io, &sr, src_dir, out_dir);
    try copyInklingMetadataFiles(alloc, io, src_dir, out_dir);
    try std.testing.expect(has_vision);
    try std.testing.expect(has_mtp);

    const leaked_hf_qcfg = try std.fs.path.join(alloc, &.{ out_dir, "hf_quant_config.json" });
    defer alloc.free(leaked_hf_qcfg);
    try std.testing.expect(!fileExists(io, leaked_hf_qcfg));
    const copied_tok = try std.fs.path.join(alloc, &.{ out_dir, "tokenizer.json" });
    defer alloc.free(copied_tok);
    try std.testing.expect(fileExists(io, copied_tok));

    // Pooled looped quantize + frozen-code `row_scale` QAD test (2 experts, 2 visits × 2 seqs = 4 samples).
    const hidden: usize = 128;
    const inter: usize = 128;
    var prng = std.Random.DefaultPrng.init(0x14C1_7722);
    const rng = prng.random();
    const w13_e0 = try alloc.alloc(f32, 2 * inter * hidden);
    defer alloc.free(w13_e0);
    const w2_e0 = try alloc.alloc(f32, hidden * inter);
    defer alloc.free(w2_e0);
    const w13_e1 = try alloc.alloc(f32, 2 * inter * hidden);
    defer alloc.free(w13_e1);
    const w2_e1 = try alloc.alloc(f32, hidden * inter);
    defer alloc.free(w2_e1);
    for (w13_e0) |*v| v.* = rng.floatNorm(f32) * 0.12;
    for (w2_e0) |*v| v.* = rng.floatNorm(f32) * 0.12;
    for (w13_e1) |*v| v.* = rng.floatNorm(f32) * 0.12;
    for (w2_e1) |*v| v.* = rng.floatNorm(f32) * 0.12;

    const x_s = try alloc.alloc(f32, 4 * hidden);
    defer alloc.free(x_s);
    const y_s = try alloc.alloc(f32, 4 * hidden);
    defer alloc.free(y_s);
    for (x_s) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (y_s) |*v| v.* = rng.floatNorm(f32) * 0.5;

    const rids_e0 = [_]u16{0};
    const rids_e1 = [_]u16{1};
    const rwts = [_]f32{8.0};
    // Amplify sample 1 (e1) so e1 is promoted to plain8 while e0 stays trainable.
    for (x_s[hidden .. 2 * hidden]) |*v| v.* *= 4.0;
    const samples = [_]MoeVisitSample{
        .{ .seq_len = 1, .top_k = 1, .x_in = x_s[0..hidden], .route_ids = &rids_e0, .route_wts = &rwts, .y_target = y_s[0..hidden] },
        .{ .seq_len = 1, .top_k = 1, .x_in = x_s[hidden .. 2 * hidden], .route_ids = &rids_e1, .route_wts = &rwts, .y_target = y_s[hidden .. 2 * hidden] },
        .{ .seq_len = 1, .top_k = 1, .x_in = x_s[2 * hidden .. 3 * hidden], .route_ids = &rids_e0, .route_wts = &rwts, .y_target = y_s[2 * hidden .. 3 * hidden] },
        .{ .seq_len = 1, .top_k = 1, .x_in = x_s[3 * hidden .. 4 * hidden], .route_ids = &rids_e1, .route_wts = &rwts, .y_target = y_s[3 * hidden .. 4 * hidden] },
    };
    const is_tr = [_]bool{ true, true, false, false };

    // Use 16 experts so ceil(16 * 0.020) = 1 plain8 fits strictly under the 3.75 mean target.
    const tcfg = i2_cfg.Config{
        .hidden_size = hidden,
        .intermediate_size = inter,
        .n_routed_experts = 16,
        .num_experts_per_tok = 1,
        .num_hidden_layers = 1,
    };
    var w13_list: [16][]const f32 = undefined;
    var w2_list: [16][]const f32 = undefined;
    w13_list[0] = w13_e0;
    w2_list[0] = w2_e0;
    for (1..16) |ei| {
        w13_list[ei] = w13_e1;
        w2_list[ei] = w2_e1;
    }
    const sm = try quantizeAndTrainLayerFromVisits(
        alloc,
        io,
        0,
        2,
        tcfg,
        .{ .recipe = .bpw_375, .steps = 4, .batch = 2, .eval_seqs = 2, .eval_every = 2, .beam_width = 16, .scale_iters = 0 },
        &w13_list,
        &w2_list,
        &samples,
        &is_tr,
        out_dir,
    );
    try std.testing.expectEqual(@as(usize, 2), sm.visit_count);
    try std.testing.expect(std.math.isFinite(sm.base_val_mse));
    try std.testing.expect(std.math.isFinite(sm.post_val_mse));

    // Verify finite-difference parity of softcapped SwiGLU `row_scale` backward on k_out=4 w13 and OUTER_SVH w2.
    var enc13 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{ .cid = 17, .rot_in = 128, .k_out = 4, .beam_width = 16, .scale_iters = 0 }, 2 * inter, hidden, w13_e0);
    defer enc13.deinit(alloc);
    var enc2 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{ .cid = 9, .rot_in = 128, .rot_out = 128, .k_out = 0, .beam_width = 16, .scale_iters = 0 }, hidden, inter, w2_e0);
    defer enc2.deinit(alloc);
    var qpairs = [_]q4_layer.QuantExpertPair{.{
        .w13 = try q4_layer.QuantExpertProj.fromEncoded(alloc, &enc13),
        .w2 = try q4_layer.QuantExpertProj.fromEncoded(alloc, &enc2),
    }};
    defer qpairs[0].deinit(alloc);
    const idxs_one = [_]usize{0};
    _ = try evalSoftcapMoeMicrobatch(alloc, &qpairs, samples[0..1], &idxs_one, 4.0, 25.0, 0.0, 1.0, true);
    // Check w2.row_scale (strictly smooth post-quantization scale) matches finite differences tightly.
    const eps: f32 = 1e-4;
    for ([_]usize{ 0, 17, 127 }) |ri| {
        const orig_w2 = qpairs[0].w2.row_scale[ri];
        qpairs[0].w2.row_scale[ri] = orig_w2 + eps;
        const lp2 = try evalSoftcapMoeMicrobatch(alloc, &qpairs, samples[0..1], &idxs_one, 4.0, 25.0, 0.0, 1.0, false);
        qpairs[0].w2.row_scale[ri] = orig_w2 - eps;
        const lm2 = try evalSoftcapMoeMicrobatch(alloc, &qpairs, samples[0..1], &idxs_one, 4.0, 25.0, 0.0, 1.0, false);
        qpairs[0].w2.row_scale[ri] = orig_w2;
        const fd2 = (lp2 - lm2) / (2.0 * @as(f64, eps));
        try std.testing.expectApproxEqAbs(fd2, @as(f64, qpairs[0].w2.grad_row_scale[ri]), 5e-2 * (@max(1.0, @abs(fd2))));
    }
    // Check w13.row_scale gradient from evalSoftcapMoeMicrobatch is finite and non-zero.
    // (In the full MoE block, ep.w2.forwardBatch applies discrete per-token INT8 rounding
    // to mid_s via rfsActPertokForwardNoGrad, so central FD through w2 jumps O(step/eps)
    // whenever a bin boundary is crossed. Verify exact w13.row_scale FD parity directly
    // through softcappedSwiGlu below, without crossing w2's quantization step.)
    var any_nonzero_w13_grad = false;
    for (qpairs[0].w13.grad_row_scale) |g| {
        try std.testing.expect(std.math.isFinite(g));
        if (@abs(g) > 1e-4) any_nonzero_w13_grad = true;
    }
    try std.testing.expect(any_nonzero_w13_grad);

    // Exact smooth finite-difference check for w13.row_scale (k_out=4) through softcapped SwiGLU.
    @memset(qpairs[0].w13.grad_row_scale, 0.0);
    const gu_t = try alloc.alloc(f32, 2 * inter);
    defer alloc.free(gu_t);
    const gur_t = try alloc.alloc(f32, 2 * inter);
    defer alloc.free(gur_t);
    const mid_t = try alloc.alloc(f32, inter);
    defer alloc.free(mid_t);
    const d_mid_t = try alloc.alloc(f32, inter);
    defer alloc.free(d_mid_t);
    const d_gu_t = try alloc.alloc(f32, 2 * inter);
    defer alloc.free(d_gu_t);
    const target_mid = try alloc.alloc(f32, inter);
    defer alloc.free(target_mid);
    for (target_mid) |*v| v.* = rng.floatNorm(f32) * 0.5;
    try qpairs[0].w13.forwardBatch(alloc, x_s[0..hidden], 1, gu_t, gur_t, null, 0.0);
    i2_ops.softcappedSwiGluForwardSplit(gu_t, mid_t, 1, inter, 4.0, 25.0);
    for (0..inter) |j| d_mid_t[j] = mid_t[j] - target_mid[j];
    i2_ops.softcappedSwiGluBackward(
        gu_t[0..inter],
        gu_t[inter..][0..inter],
        d_mid_t,
        d_gu_t[0..inter],
        d_gu_t[inter..][0..inter],
        4.0,
        25.0,
    );
    try qpairs[0].w13.backwardBatch(alloc, d_gu_t, 1, gur_t, null, null);
    const eps13: f32 = 1e-4;
    for ([_]usize{ 0, 17, 255 }) |ri| {
        const orig_w13 = qpairs[0].w13.row_scale[ri];
        qpairs[0].w13.row_scale[ri] = orig_w13 + eps13;
        try qpairs[0].w13.forwardBatch(alloc, x_s[0..hidden], 1, gu_t, null, null, 0.0);
        i2_ops.softcappedSwiGluForwardSplit(gu_t, mid_t, 1, inter, 4.0, 25.0);
        var lp13: f64 = 0.0;
        for (0..inter) |j| {
            const d: f64 = @as(f64, mid_t[j]) - @as(f64, target_mid[j]);
            lp13 += 0.5 * d * d;
        }
        qpairs[0].w13.row_scale[ri] = orig_w13 - eps13;
        try qpairs[0].w13.forwardBatch(alloc, x_s[0..hidden], 1, gu_t, null, null, 0.0);
        i2_ops.softcappedSwiGluForwardSplit(gu_t, mid_t, 1, inter, 4.0, 25.0);
        var lm13: f64 = 0.0;
        for (0..inter) |j| {
            const d: f64 = @as(f64, mid_t[j]) - @as(f64, target_mid[j]);
            lm13 += 0.5 * d * d;
        }
        qpairs[0].w13.row_scale[ri] = orig_w13;
        const fd13 = (lp13 - lm13) / (2.0 * @as(f64, eps13));
        try std.testing.expectApproxEqAbs(fd13, @as(f64, qpairs[0].w13.grad_row_scale[ri]), 5e-2 * (@max(1.0, @abs(fd13))));
    }

    // Emit config.json with HI2 v7.0 quantization_config and index across main shards (excluding mtp.safetensors).
    const base_cfg = "{\"model_type\":\"inkling2_loop\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"}}";
    try q4_engine.writeQuantizedConfigJson(alloc, io, base_cfg, out_dir, .bpw_375, 3.75, has_vision, has_mtp);
    const n_idx = try writeMainSafetensorsIndex(alloc, io, out_dir);
    try std.testing.expect(n_idx >= 3);
    const idx_p = try std.fs.path.join(alloc, &.{ out_dir, shards.INDEX_FILE_NAME });
    defer alloc.free(idx_p);
    const idx_file = try openFileFlex(io, idx_p, .{});
    defer idx_file.close(io);
    var idx_fr = idx_file.reader(io, &.{});
    const idx_b = try idx_fr.interface.allocRemaining(alloc, .limited(1024 * 1024));
    defer alloc.free(idx_b);
    var idx_parsed = try std.json.parseFromSlice(std.json.Value, alloc, idx_b, .{});
    defer idx_parsed.deinit();
    const wm = idx_parsed.value.object.get("weight_map").?.object;
    var wm_it = wm.iterator();
    while (wm_it.next()) |entry| {
        try std.testing.expect(!std.mem.startsWith(u8, entry.key_ptr.*, "mtp."));
        try std.testing.expect(!std.mem.eql(u8, entry.value_ptr.*.string, "mtp.safetensors"));
    }

    // Verify canonical HI2 v7.0 plain8/dtype metadata in emitted config.json.
    const cfg_out_p = try std.fs.path.join(alloc, &.{ out_dir, "config.json" });
    defer alloc.free(cfg_out_p);
    const cfg_file = try openFileFlex(io, cfg_out_p, .{});
    defer cfg_file.close(io);
    var cfg_fr = cfg_file.reader(io, &.{});
    const cfg_out_b = try cfg_fr.interface.allocRemaining(alloc, .limited(1024 * 1024));
    defer alloc.free(cfg_out_b);
    var cfg_parsed = try std.json.parseFromSlice(std.json.Value, alloc, cfg_out_b, .{});
    defer cfg_parsed.deinit();
    const qc = cfg_parsed.value.object.get("quantization_config").?.object;
    try std.testing.expectEqualStrings("hi2v7_plain8", qc.get("dense_dtype").?.string);
    try std.testing.expectEqualStrings("hi2v7_plain8", qc.get("lm_head_dtype").?.string);
    try std.testing.expectEqualStrings("bfloat16", qc.get("vision_dtype").?.string);
    try std.testing.expectEqualStrings("bfloat16", qc.get("mtp_dtype").?.string);
    try std.testing.expect(qc.get("has_vision").?.bool);
    try std.testing.expect(qc.get("has_mtp").?.bool);

    const empty_main = try std.fs.path.join(alloc, &.{ empty_src_dir, "model.safetensors" });
    defer alloc.free(empty_main);
    try sw.write(alloc, io, empty_main, &.{
        .{ .name = "model.llm.embed_norm.weight", .dtype = "BF16", .shape = &.{2}, .data = &dense_bytes },
    });
    var empty_sr = try shards.SourceReader.open(alloc, io, empty_src_dir, .{});
    defer empty_sr.deinit();
    try std.testing.expect(!(try q4_engine.exportVisionShard(alloc, io, &empty_sr, empty_out_dir)));
    try std.testing.expect(!(try preserveMtpCompanion(alloc, io, &empty_sr, empty_src_dir, empty_out_dir)));
}

test "qad_inkling2_engine attn_res + cross-pass msg_queries/msg_gate match hix2 layer0 reference" {
    const alloc = std.testing.allocator;
    const h: usize = 16;
    const rank: usize = 4;
    const seq_len: usize = 3;
    const eps: f32 = 1.0e-6;
    var prng = std.Random.DefaultPrng.init(0xA77E_2E51);
    const rng = prng.random();

    const fill = struct {
        fn run(r: std.Random, buf: []f32, std_v: f32) void {
            for (buf) |*v| v.* = r.floatNorm(f32) * std_v;
        }
    }.run;

    // Independent f64 reference transcription of hix2/src/model/inkling2/layer0.zig:{evalAttnResF64,evalMsgGateF64}.
    const refAttnRes = struct {
        fn run(a: Allocator, blocks: []const []const f32, partial: []const f32, q: []const f32, out: []f32, m: usize, dim: usize, e: f32) !void {
            const nb = blocks.len;
            const ns = nb + 1;
            const inv = try a.alloc(f64, ns);
            defer a.free(inv);
            const sc = try a.alloc(f64, ns);
            defer a.free(sc);
            const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dim)));
            for (0..m) |t| {
                const off = t * dim;
                for (0..ns) |s| {
                    const st = if (s < nb) blocks[s][off..][0..dim] else partial[off..][0..dim];
                    var sq: f64 = 0.0;
                    for (st) |xv| sq += @as(f64, xv) * @as(f64, xv);
                    inv[s] = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dim)) + @as(f64, e));
                }
                var mx: f64 = -std.math.inf(f64);
                for (0..ns) |s| {
                    const st = if (s < nb) blocks[s][off..][0..dim] else partial[off..][0..dim];
                    var dot: f64 = 0.0;
                    for (0..dim) |d| dot += @as(f64, q[d]) * @as(f64, st[d]);
                    sc[s] = dot * inv[s] * scale;
                    if (sc[s] > mx) mx = sc[s];
                }
                var den: f64 = 0.0;
                for (0..ns) |s| {
                    sc[s] = @exp(sc[s] - mx);
                    den += sc[s];
                }
                for (0..dim) |d| {
                    var acc: f64 = 0.0;
                    for (0..ns) |s| {
                        const st = if (s < nb) blocks[s][off..][0..dim] else partial[off..][0..dim];
                        acc += (sc[s] / den) * inv[s] * @as(f64, st[d]);
                    }
                    out[off + d] = @floatCast(acc);
                }
            }
        }
    }.run;

    const refMsgGate = struct {
        fn run(hid: []const f32, msg: []const f32, wd: []const f32, wf: []const f32, wg: []const f32, out: []f32, m: usize, dim: usize, rk: usize, e: f32) void {
            var nh: [h]f64 = undefined;
            var nm: [h]f64 = undefined;
            var gl: [rank]f64 = undefined;
            for (0..m) |t| {
                const off = t * dim;
                var sqh: f64 = 0.0;
                var sqm: f64 = 0.0;
                for (0..dim) |d| {
                    sqh += @as(f64, hid[off + d]) * @as(f64, hid[off + d]);
                    sqm += @as(f64, msg[off + d]) * @as(f64, msg[off + d]);
                }
                const ih = 1.0 / @sqrt(sqh / @as(f64, @floatFromInt(dim)) + @as(f64, e));
                const im = 1.0 / @sqrt(sqm / @as(f64, @floatFromInt(dim)) + @as(f64, e));
                for (0..dim) |d| {
                    nh[d] = @as(f64, hid[off + d]) * ih;
                    nm[d] = @as(f64, msg[off + d]) * im;
                }
                for (0..rk) |r| {
                    var acc: f64 = 0.0;
                    for (0..dim) |d| acc += nh[d] * @as(f64, wd[r * 2 * dim + d]);
                    for (0..dim) |d| acc += nm[d] * @as(f64, wd[r * 2 * dim + dim + d]);
                    gl[r] = acc;
                }
                for (0..dim) |d| {
                    var df: f64 = 0.0;
                    var dm: f64 = 0.0;
                    for (0..rk) |r| {
                        df += @as(f64, wf[d * rk + r]) * gl[r];
                        dm += @as(f64, wg[d * rk + r]) * gl[r];
                    }
                    out[off + d] = @floatCast((1.0 - std.math.tanh(df)) * @as(f64, hid[off + d]) + std.math.tanh(dm) * @as(f64, msg[off + d]));
                }
            }
        }
    }.run;

    var blk0: [seq_len * h]f32 = undefined;
    var blk1: [seq_len * h]f32 = undefined;
    var hid: [seq_len * h]f32 = undefined;
    var prev_blk: [seq_len * h]f32 = undefined;
    var prev_hid: [seq_len * h]f32 = undefined;
    var residual: [seq_len * h]f32 = undefined;
    var attn_q_full: [3 * h]f32 = undefined;
    var mlp_q: [h]f32 = undefined;
    var cp_q: [4 * h]f32 = undefined;
    var cp_kv_q: [4 * h]f32 = undefined;
    var norm_a: [h]f32 = undefined;
    var norm_q: [h]f32 = undefined;
    var norm_k: [h]f32 = undefined;
    var norm_v: [h]f32 = undefined;
    var norm_m: [h]f32 = undefined;
    fill(rng, &blk0, 1.0);
    fill(rng, &blk1, 1.0);
    fill(rng, &hid, 1.0);
    fill(rng, &prev_blk, 1.0);
    fill(rng, &prev_hid, 1.0);
    fill(rng, &residual, 1.0);
    fill(rng, &attn_q_full, 0.5);
    fill(rng, &mlp_q, 0.5);
    fill(rng, &cp_q, 0.5);
    fill(rng, &cp_kv_q, 0.5);
    for (0..h) |i| {
        norm_a[i] = 1.0 + rng.floatNorm(f32) * 0.1;
        norm_q[i] = 1.0 + rng.floatNorm(f32) * 0.1;
        norm_k[i] = 1.0 + rng.floatNorm(f32) * 0.1;
        norm_v[i] = 1.0 + rng.floatNorm(f32) * 0.1;
        norm_m[i] = 1.0 + rng.floatNorm(f32) * 0.1;
    }

    var wd_bufs: [4][rank * 2 * h]f32 = undefined;
    var wf_bufs: [4][h * rank]f32 = undefined;
    var wg_bufs: [4][h * rank]f32 = undefined;
    var ctrls: [4]MsgControllerWeights = undefined;
    for (0..4) |ci| {
        fill(rng, &wd_bufs[ci], 0.2);
        fill(rng, &wf_bufs[ci], 0.2);
        fill(rng, &wg_bufs[ci], 0.2);
        ctrls[ci] = .{ .down = &wd_bufs[ci], .forget = &wf_bufs[ci], .gain = &wg_bufs[ci] };
    }

    // Assemble 4 cross-pass messages for loop_offset=1 (`q=cp_q[2]`, `mlp=cp_q[3]`, `k=cp_kv_q[2]`, `v=cp_kv_q[3]`).
    var msgs: [4][seq_len * h]f32 = undefined;
    const prev_blks = [_][]const f32{&prev_blk};
    try i2_ops.assembleCrossPassMessages(alloc, &prev_blks, &prev_hid, &cp_q, &cp_kv_q, 1, .{ &msgs[0], &msgs[1], &msgs[2], &msgs[3] }, seq_len, h, eps);
    const msgs_const: [4][]const f32 = .{ &msgs[0], &msgs[1], &msgs[2], &msgs[3] };
    const blks = [_][]const f32{ &blk0, &blk1 };

    // 1. Sliding loop visit with `has_msgs=true` (broadcast 1 attn_res stream to 3 controllers + attn_norm).
    var hq: [seq_len * h]f32 = undefined;
    var hk: [seq_len * h]f32 = undefined;
    var hv: [seq_len * h]f32 = undefined;
    try evalStageAAttnInput(alloc, 7, true, true, &hid, &blks, attn_q_full[0..h], msgs_const, .{ ctrls[0], ctrls[1], ctrls[2] }, &norm_a, null, null, null, &hq, &hk, &hv, seq_len, h, rank, eps);
    var ref_ar: [seq_len * h]f32 = undefined;
    var ref_m: [seq_len * h]f32 = undefined;
    var ref_mg: [seq_len * h]f32 = undefined;
    var ref_out: [seq_len * h]f32 = undefined;
    try refAttnRes(alloc, &blks, &hid, attn_q_full[0..h], &ref_ar, seq_len, h, eps);
    try refAttnRes(alloc, &prev_blks, &prev_hid, cp_q[2 * h ..][0..h], &ref_m, seq_len, h, eps);
    refMsgGate(&ref_ar, &ref_m, &wd_bufs[0], &wf_bufs[0], &wg_bufs[0], &ref_mg, seq_len, h, rank, eps);
    for (0..seq_len) |t| i2_ops.plainRmsNorm(ref_mg[t * h ..][0..h], &norm_a, ref_out[t * h ..][0..h], eps);
    for (0..seq_len * h) |i| try std.testing.expectApproxEqAbs(ref_out[i], hq[i], 1e-5);

    // 2. Full-attn loop visit (`g_ar=3`, `q/k/v_input_norm`, `has_msgs=true`) + Stage D3 MLP input.
    try evalStageAAttnInput(alloc, 11, false, true, &hid, &blks, &attn_q_full, msgs_const, .{ ctrls[0], ctrls[1], ctrls[2] }, null, &norm_q, &norm_k, &norm_v, &hq, &hk, &hv, seq_len, h, rank, eps);
    try refAttnRes(alloc, &blks, &hid, attn_q_full[h .. 2 * h], &ref_ar, seq_len, h, eps);
    try refAttnRes(alloc, &prev_blks, &prev_hid, cp_kv_q[2 * h ..][0..h], &ref_m, seq_len, h, eps);
    refMsgGate(&ref_ar, &ref_m, &wd_bufs[1], &wf_bufs[1], &wg_bufs[1], &ref_mg, seq_len, h, rank, eps);
    for (0..seq_len) |t| i2_ops.plainRmsNorm(ref_mg[t * h ..][0..h], &norm_k, ref_out[t * h ..][0..h], eps);
    for (0..seq_len * h) |i| try std.testing.expectApproxEqAbs(ref_out[i], hk[i], 1e-5);

    try refAttnRes(alloc, &blks, &hid, attn_q_full[2 * h .. 3 * h], &ref_ar, seq_len, h, eps);
    try refAttnRes(alloc, &prev_blks, &prev_hid, cp_kv_q[3 * h ..][0..h], &ref_m, seq_len, h, eps);
    refMsgGate(&ref_ar, &ref_m, &wd_bufs[2], &wf_bufs[2], &wg_bufs[2], &ref_mg, seq_len, h, rank, eps);
    for (0..seq_len) |t| i2_ops.plainRmsNorm(ref_mg[t * h ..][0..h], &norm_v, ref_out[t * h ..][0..h], eps);
    for (0..seq_len * h) |i| try std.testing.expectApproxEqAbs(ref_out[i], hv[i], 1e-5);

    // Stage D3 boundary push: `mlp` sees `blk0, blk1, hid` as blocks and `residual` as partial.
    const blks_mlp = [_][]const f32{ &blk0, &blk1, &hid };
    var x_mlp: [seq_len * h]f32 = undefined;
    try evalStageD3MlpInput(alloc, true, &residual, &blks_mlp, &mlp_q, msgs_const[3], ctrls[3], &norm_m, &x_mlp, seq_len, h, rank, eps);
    try refAttnRes(alloc, &blks_mlp, &residual, &mlp_q, &ref_ar, seq_len, h, eps);
    try refAttnRes(alloc, &prev_blks, &prev_hid, cp_q[3 * h ..][0..h], &ref_m, seq_len, h, eps);
    refMsgGate(&ref_ar, &ref_m, &wd_bufs[3], &wf_bufs[3], &wg_bufs[3], &ref_mg, seq_len, h, rank, eps);
    for (0..seq_len) |t| i2_ops.plainRmsNorm(ref_mg[t * h ..][0..h], &norm_m, ref_out[t * h ..][0..h], eps);
    for (0..seq_len * h) |i| try std.testing.expectApproxEqAbs(ref_out[i], x_mlp[i], 1e-5);
}

test "qad_inkling2_engine exports plain8 core dense + padded unembed, reads back exact plain8 weights, and uses upgraded bpw_375 knapsack" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const src_dir = try std.fs.path.join(alloc, &.{ root, "src_p8" });
    defer alloc.free(src_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "out_p8" });
    defer alloc.free(out_dir);
    try std.Io.Dir.cwd().createDirPath(io, src_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var prng = std.Random.DefaultPrng.init(0x14C1_0023);
    const rng = prng.random();
    const cols: usize = 128;
    const unembed_rows: usize = 34; // non-16-aligned like real 200,058 -> zero-padded to 48
    const attn_rows: usize = 16;

    const makeBf16 = struct {
        fn go(al: Allocator, r: std.Random, n: usize) ![]u16 {
            const b = try al.alloc(u16, n);
            for (b) |*v| v.* = @truncate(@as(u32, @bitCast(r.floatNorm(f32) * 0.3)) >> 16);
            return b;
        }
    }.go;

    const unembed_b = try makeBf16(alloc, rng, unembed_rows * cols);
    defer alloc.free(unembed_b);
    const wq_b = try makeBf16(alloc, rng, attn_rows * cols);
    defer alloc.free(wq_b);
    const wk_b = try makeBf16(alloc, rng, attn_rows * cols);
    defer alloc.free(wk_b);
    const wv_b = try makeBf16(alloc, rng, attn_rows * cols);
    defer alloc.free(wv_b);
    const wo_b = try makeBf16(alloc, rng, attn_rows * cols);
    defer alloc.free(wo_b);
    const wg_b = try makeBf16(alloc, rng, attn_rows * cols);
    defer alloc.free(wg_b);
    const sensitive_b = try makeBf16(alloc, rng, 16);
    defer alloc.free(sensitive_b);

    const src_model_p = try std.fs.path.join(alloc, &.{ src_dir, "model.safetensors" });
    defer alloc.free(src_model_p);
    try sw.write(alloc, io, src_model_p, &.{
        .{ .name = "model.llm.unembed.weight", .dtype = "BF16", .shape = &.{ unembed_rows, cols }, .data = std.mem.sliceAsBytes(unembed_b) },
        .{ .name = "model.llm.layers.0.attn.wq_du.weight", .dtype = "BF16", .shape = &.{ attn_rows, cols }, .data = std.mem.sliceAsBytes(wq_b) },
        .{ .name = "model.llm.layers.0.attn.wk_dv.weight", .dtype = "BF16", .shape = &.{ attn_rows, cols }, .data = std.mem.sliceAsBytes(wk_b) },
        .{ .name = "model.llm.layers.0.attn.wv_dv.weight", .dtype = "BF16", .shape = &.{ attn_rows, cols }, .data = std.mem.sliceAsBytes(wv_b) },
        .{ .name = "model.llm.layers.0.attn.wo_ud.weight", .dtype = "BF16", .shape = &.{ attn_rows, cols }, .data = std.mem.sliceAsBytes(wo_b) },
        .{ .name = "model.llm.layers.0.attn.gate_attn.weight", .dtype = "BF16", .shape = &.{ attn_rows, cols }, .data = std.mem.sliceAsBytes(wg_b) },
        .{ .name = "model.llm.embed.weight", .dtype = "BF16", .shape = &.{ 1, 16 }, .data = std.mem.sliceAsBytes(sensitive_b) },
        .{ .name = "model.llm.layers.0.attn_norm.weight", .dtype = "BF16", .shape = &.{16}, .data = std.mem.sliceAsBytes(sensitive_b) },
        .{ .name = "model.llm.layers.0.attn.wr_du.weight", .dtype = "BF16", .shape = &.{ 1, 16 }, .data = std.mem.sliceAsBytes(sensitive_b) },
        .{ .name = "model.llm.layers.0.attn.attn_sink_proj.weight", .dtype = "BF16", .shape = &.{ 1, 16 }, .data = std.mem.sliceAsBytes(sensitive_b) },
        .{ .name = "model.llm.layers.0.mlp.gate.weight", .dtype = "BF16", .shape = &.{ 1, 16 }, .data = std.mem.sliceAsBytes(sensitive_b) },
        .{ .name = "model.llm.layers.6.controllers.attn.down_weight", .dtype = "BF16", .shape = &.{ 1, 16 }, .data = std.mem.sliceAsBytes(sensitive_b) },
    });

    var sr = try shards.SourceReader.open(alloc, io, src_dir, .{});
    defer sr.deinit();
    const n_logical = try exportStaticTextShard(alloc, io, &sr, out_dir);
    try std.testing.expectEqual(@as(usize, 12), n_logical);

    const static_p = try std.fs.path.join(alloc, &.{ out_dir, "static.safetensors" });
    defer alloc.free(static_p);
    var static_sr = try shards.SourceReader.open(alloc, io, static_p, .{});
    defer static_sr.deinit();

    // All 6 core dense + lm_head projections emitted as plain8 (no legacy BF16 .weight).
    inline for (.{
        "model.llm.unembed",
        "model.llm.layers.0.attn.wq_du",
        "model.llm.layers.0.attn.wk_dv",
        "model.llm.layers.0.attn.wv_dv",
        "model.llm.layers.0.attn.wo_ud",
        "model.llm.layers.0.attn.gate_attn",
    }) |pref| {
        try std.testing.expect(static_sr.getField(pref ++ ".weight") == null);
        try std.testing.expectEqualStrings("U32", static_sr.getField(pref ++ ".hi2v7_codes").?.dtype);
        try std.testing.expectEqualStrings("F32", static_sr.getField(pref ++ ".hi2v7_row_scale").?.dtype);
        try std.testing.expectEqualStrings("U8", static_sr.getField(pref ++ ".hi2v7_uniform_cid").?.dtype);
        const cb = try static_sr.readByName(alloc, pref ++ ".hi2v7_uniform_cid");
        defer alloc.free(cb);
        try std.testing.expectEqual(@as(u8, i2_cfg.CID_PLAIN8), cb[0]);
        try std.testing.expect(static_sr.getField(pref ++ ".hi2v7_exp_u4") == null);
        try std.testing.expect(static_sr.getField(pref ++ ".hi2v7_out_idx") == null);
    }

    // Non-16-aligned unembed padded cleanly 34 -> 48 with zero row_scale on trailing pad rows.
    const u_rs_b = try static_sr.readByName(alloc, "model.llm.unembed.hi2v7_row_scale");
    defer alloc.free(u_rs_b);
    try std.testing.expectEqual(@as(usize, 48 * 4), u_rs_b.len);
    for (34..48) |ri| {
        const s: f32 = @bitCast(std.mem.readInt(u32, u_rs_b[ri * 4 ..][0..4], .little));
        try std.testing.expectEqual(@as(f32, 0.0), s);
    }

    // readStaticPlain8OrF32 recovers exact original shapes and achieves NMSE < 1e-4.
    const wq_deq = try readStaticPlain8OrF32(alloc, &static_sr, &sr, "model.llm.layers.0.attn.wq_du");
    defer alloc.free(wq_deq);
    try std.testing.expectEqual(attn_rows * cols, wq_deq.len);
    var err_ss: f64 = 0.0;
    var sig_ss: f64 = 0.0;
    for (wq_b, wq_deq) |orig_b, got| {
        const orig: f32 = @bitCast(@as(u32, orig_b) << 16);
        const d: f64 = @as(f64, orig) - @as(f64, got);
        err_ss += d * d;
        sig_ss += @as(f64, orig) * @as(f64, orig);
    }
    try std.testing.expect(err_ss / @max(sig_ss, 1e-12) < 1e-4);
    const u_deq = try readStaticPlain8OrF32(alloc, &static_sr, &sr, "model.llm.unembed");
    defer alloc.free(u_deq);
    try std.testing.expectEqual(unembed_rows * cols, u_deq.len);

    // Sensitive tensors remain strictly BF16.
    inline for (.{
        "model.llm.embed.weight",
        "model.llm.layers.0.attn_norm.weight",
        "model.llm.layers.0.attn.wr_du.weight",
        "model.llm.layers.0.attn.attn_sink_proj.weight",
        "model.llm.layers.0.mlp.gate.weight",
        "model.llm.layers.6.controllers.attn.down_weight",
    }) |bfk| {
        try std.testing.expectEqualStrings("BF16", static_sr.getField(bfk).?.dtype);
    }

    // Upgraded bpw_375 knapsack on 128 experts: 3.25..4.25 ladder (no 3.00 floor, unlocks 4.25),
    // promotes ceil(128 * 0.020) = 3 worst-Fisher experts to plain8.
    var imp: [128]f64 = undefined;
    for (&imp, 0..) |*v, i| v.* = 1.0 + @as(f64, @floatFromInt(i)) * 0.05;
    for (125..128) |i| imp[i] = 100.0 + @as(f64, @floatFromInt(i - 125)) * 10.0;
    const cids = try allocateLayerExpertCodecs(alloc, .bpw_375, &imp);
    defer alloc.free(cids);
    var n_p8: usize = 0;
    var sum_bpw: f64 = 0.0;
    for (cids, 0..) |cid, i| {
        if (i >= 125) try std.testing.expectEqual(@as(u8, i2_cfg.CID_PLAIN8), cid);
        const spec = try hi2_v7.codeSpecV7(cid);
        if (cid == i2_cfg.CID_PLAIN8) {
            n_p8 += 1;
        } else {
            try std.testing.expect(spec.bpw_x100 >= 325 and spec.bpw_x100 <= 425);
        }
        sum_bpw += @as(f64, @floatFromInt(spec.bpw_x100)) / 100.0;
    }
    try std.testing.expectEqual(@as(usize, 3), n_p8);
    try std.testing.expect(sum_bpw / 128.0 <= i2_cfg.Recipe.bpw_375.routedMeanTargetBpw() + 0.05);
    try std.testing.expect(sum_bpw / 128.0 >= 3.55);
}

test "qad_inkling2_engine InklingQadWorkspace CPU/cache/Metal parity (k_out=4 w13 + OUTER_SVH w2 + softcap + rfs_a)" {
    const alloc = std.testing.allocator;
    if (comptime @import("builtin").os.tag == .macos) {
        try std.testing.expect(q4_metal.metalAvailable());
    }
    const n_exp: usize = 16;
    const h: usize = 128;
    const inter: usize = 128;
    const seq_len: usize = 32;
    const top_k: usize = 4;
    const n_seqs: usize = 4;
    const gate_cap: f32 = 4.0;
    const up_cap: f32 = 25.0;

    var prng = std.Random.DefaultPrng.init(0x1234_ABCD);
    const rng = prng.random();
    const w13 = try alloc.alloc(f32, 2 * inter * h);
    defer alloc.free(w13);
    const w2 = try alloc.alloc(f32, h * inter);
    defer alloc.free(w2);
    for (w13) |*v| v.* = rng.floatNorm(f32) * 0.1;
    for (w2) |*v| v.* = rng.floatNorm(f32) * 0.1;

    var enc13 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{ .cid = 17, .rot_in = 128, .rot_out = 1, .k_out = 4, .beam_width = 16, .scale_iters = 0 }, 2 * inter, h, w13);
    defer enc13.deinit(alloc);
    var enc2 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{ .cid = 9, .rot_in = 128, .rot_out = 128, .k_out = 0, .beam_width = 16, .scale_iters = 0 }, h, inter, w2);
    defer enc2.deinit(alloc);

    const pairs = try alloc.alloc(q4_layer.QuantExpertPair, n_exp);
    defer {
        for (pairs) |*ep| ep.deinit(alloc);
        alloc.free(pairs);
    }
    for (pairs) |*ep| {
        ep.* = .{
            .w13 = try q4_layer.QuantExpertProj.fromEncoded(alloc, &enc13),
            .w2 = try q4_layer.QuantExpertProj.fromEncoded(alloc, &enc2),
        };
    }

    const xs = try alloc.alloc(f32, n_seqs * seq_len * h);
    defer alloc.free(xs);
    const ys = try alloc.alloc(f32, n_seqs * seq_len * h);
    defer alloc.free(ys);
    const rids = try alloc.alloc(u16, n_seqs * seq_len * top_k);
    defer alloc.free(rids);
    const rwts = try alloc.alloc(f32, n_seqs * seq_len * top_k);
    defer alloc.free(rwts);
    for (xs) |*v| v.* = rng.floatNorm(f32) * 0.6;
    for (ys) |*v| v.* = rng.floatNorm(f32) * 0.6;
    for (0..n_seqs * seq_len) |t| {
        for (0..top_k) |k| {
            rids[t * top_k + k] = @intCast((t * 3 + k * 5) % n_exp);
            rwts[t * top_k + k] = 8.0 / @as(f32, @floatFromInt(top_k));
        }
    }
    var samples: [n_seqs]MoeVisitSample = undefined;
    var ordered_idxs: [n_seqs]usize = undefined;
    for (0..n_seqs) |si| {
        samples[si] = .{
            .seq_len = seq_len,
            .top_k = top_k,
            .x_in = xs[si * seq_len * h ..][0 .. seq_len * h],
            .route_ids = rids[si * seq_len * top_k ..][0 .. seq_len * top_k],
            .route_wts = rwts[si * seq_len * top_k ..][0 .. seq_len * top_k],
            .y_target = ys[si * seq_len * h ..][0 .. seq_len * h],
        };
        ordered_idxs[si] = si;
    }
    const MemCtx = struct {
        samples: []const MoeVisitSample,
        fn isTrain(_: ?*const anyopaque, _: usize) bool {
            return true;
        }
        fn readX(ptr: ?*const anyopaque, idx: usize, out: []f32) anyerror!void {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            @memcpy(out, c.samples[idx].x_in);
        }
        fn readRoute(ptr: ?*const anyopaque, idx: usize, r_o: []u16, w_o: []f32) anyerror!void {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            @memcpy(r_o, c.samples[idx].route_ids);
            @memcpy(w_o, c.samples[idx].route_wts);
        }
        fn readY(ptr: ?*const anyopaque, idx: usize, out: []f32) anyerror!void {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            @memcpy(out, c.samples[idx].y_target);
        }
    };
    const mctx = MemCtx{ .samples = &samples };
    const src = PooledVisitSource{
        .n_samples = n_seqs,
        .seq_len = seq_len,
        .top_k = top_k,
        .h = h,
        .ctx = @ptrCast(&mctx),
        .is_train_fn = MemCtx.isTrain,
        .read_x_fn = MemCtx.readX,
        .read_route_fn = MemCtx.readRoute,
        .read_y_fn = MemCtx.readY,
    };

    const ref_g13 = try alloc.alloc(f32, n_exp * 2 * inter);
    defer alloc.free(ref_g13);
    const ref_g2 = try alloc.alloc(f32, n_exp * h);
    defer alloc.free(ref_g2);

    var ws_cpu_stream = InklingQadWorkspace{ .w13_cache_max_bytes = 0, .allow_metal = false };
    defer ws_cpu_stream.deinit(alloc);
    var ws_cpu_cache = InklingQadWorkspace{ .allow_metal = false };
    defer ws_cpu_cache.deinit(alloc);
    try ws_cpu_cache.tryBuildFullW13Cache(alloc, pairs, src, &ordered_idxs);
    try std.testing.expect(ws_cpu_cache.full_cache_valid);

    var ws_gpu_stream = InklingQadWorkspace{ .w13_cache_max_bytes = 0, .use_metal_override = true };
    defer ws_gpu_stream.deinit(alloc);
    var ws_gpu_cache = InklingQadWorkspace{ .use_metal_override = true };
    defer ws_gpu_cache.deinit(alloc);
    try ws_gpu_cache.tryBuildFullW13Cache(alloc, pairs, src, &ordered_idxs);
    try std.testing.expect(ws_gpu_cache.full_cache_valid);

    const idxs = [_]usize{ 0, 1, 2, 3 };
    const gpu_stream_g13 = try alloc.alloc(f32, n_exp * 2 * inter);
    defer alloc.free(gpu_stream_g13);
    for ([_]f64{ 0.0, 0.06 }) |ra| {
        for (pairs) |*ep| {
            @memset(ep.w13.grad_row_scale, 0.0);
            @memset(ep.w2.grad_row_scale, 0.0);
        }
        const ref_loss = try evalSoftcapMoeMicrobatchRef(alloc, pairs, &samples, &idxs, gate_cap, up_cap, ra, 1.5, true);
        var ref_g13_sq: f64 = 0.0;
        for (pairs, 0..) |*ep, e| {
            @memcpy(ref_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale);
            @memcpy(ref_g2[e * h ..][0..h], ep.w2.grad_row_scale);
            for (ep.w13.grad_row_scale) |v| ref_g13_sq += @as(f64, v) * @as(f64, v);
        }
        const ref_g13_norm = @sqrt(ref_g13_sq);

        const ModeCase = struct { ws: *InklingQadWorkspace, expect_metal: bool, is_cache: bool };
        const cases = [_]ModeCase{
            .{ .ws = &ws_cpu_stream, .expect_metal = false, .is_cache = false },
            .{ .ws = &ws_cpu_cache, .expect_metal = false, .is_cache = true },
            .{ .ws = &ws_gpu_stream, .expect_metal = true, .is_cache = false },
            .{ .ws = &ws_gpu_cache, .expect_metal = true, .is_cache = true },
        };
        for (cases) |mc| {
            if (mc.expect_metal and !q4_metal.metalAvailable()) continue;
            for (pairs) |*ep| {
                @memset(ep.w13.grad_row_scale, 0.0);
                @memset(ep.w2.grad_row_scale, 0.0);
            }
            const prev_calls = q4_metal.metalCalls();
            const got_loss = try evalSoftcapMoeMicrobatchWs(alloc, mc.ws, pairs, &samples, &idxs, &idxs, gate_cap, up_cap, ra, 1.5, true);
            if (mc.expect_metal) try std.testing.expect(q4_metal.metalCalls() > prev_calls);
            try std.testing.expectApproxEqAbs(ref_loss, got_loss, 1e-4 * @max(1.0, @abs(ref_loss)));
            var max_r13: f32 = 0.0;
            var max_r2: f32 = 0.0;
            var got_g13_sq: f64 = 0.0;
            var exact_experts: usize = 0;
            const tol: f32 = if (mc.expect_metal) 2e-4 else 2e-5;
            for (pairs, 0..) |*ep, e| {
                var e_ok = true;
                for (ref_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale) |a, b| {
                    const rel = @abs(a - b) / @max(@abs(a), 1.0);
                    if (rel > tol) e_ok = false;
                    max_r13 = @max(max_r13, rel);
                    got_g13_sq += @as(f64, b) * @as(f64, b);
                }
                if (e_ok) exact_experts += 1;
                for (ref_g2[e * h ..][0..h], ep.w2.grad_row_scale) |a, b| {
                    max_r2 = @max(max_r2, @abs(a - b) / @max(@abs(a), 1.0));
                }
            }
            try std.testing.expect(max_r2 <= tol);
            if (!mc.expect_metal or ra == 0.0) {
                if (max_r13 > tol) {
                    std.debug.print("PARITY FAIL metal={} cache={} ra={d:.2} loss_ref={d:.6} loss_got={d:.6} max_r13={e:.4} max_r2={e:.4} exact_exp={d}/{d} tol={e:.2}\n", .{ mc.expect_metal, mc.is_cache, ra, ref_loss, got_loss, max_r13, max_r2, exact_experts, n_exp, tol });
                }
                try std.testing.expect(max_r13 <= tol);
            } else {
                // With ra > 0, rare 1-ULP MSL tanh() vs Accelerate vvtanhf() diffs at z = k + 0.5
                // flip q by +-1, inverting cos(pi*(x_norm+q)) across that expert's FWHT-128 block.
                try std.testing.expect(exact_experts >= n_exp / 2);
                const g_rel = @abs(@sqrt(got_g13_sq) - ref_g13_norm) / @max(ref_g13_norm, 1.0);
                try std.testing.expect(g_rel <= 2e-2);
            }
            // Streaming and cached Metal paths must match identically on every element.
            if (mc.expect_metal) {
                if (!mc.is_cache) {
                    for (pairs, 0..) |*ep, e| {
                        @memcpy(gpu_stream_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale);
                    }
                } else {
                    for (pairs, 0..) |*ep, e| {
                        for (gpu_stream_g13[e * 2 * inter ..][0 .. 2 * inter], ep.w13.grad_row_scale) |a, b| {
                            try std.testing.expectApproxEqAbs(a, b, 1e-6 * @max(1.0, @abs(a)));
                        }
                    }
                }
            }
        }
    }
}

test "InklingQadWorkspace.ensureSlice preserves existing buffer on allocation failure" {
    const alloc = std.testing.allocator;
    var failing = std.testing.FailingAllocator.init(alloc, .{ .fail_index = 1 });
    const fa = failing.allocator();

    var ws: InklingQadWorkspace = .{};
    defer ws.deinit(fa);

    try InklingQadWorkspace.ensureSlice(f32, fa, &ws.y_pred, 8);
    ws.y_pred[0] = 42.0;
    const old_ptr = ws.y_pred.ptr;
    const old_len = ws.y_pred.len;

    try std.testing.expectError(error.OutOfMemory, InklingQadWorkspace.ensureSlice(f32, fa, &ws.y_pred, 32));
    try std.testing.expectEqual(old_ptr, ws.y_pred.ptr);
    try std.testing.expectEqual(old_len, ws.y_pred.len);
    try std.testing.expectEqual(@as(f32, 42.0), ws.y_pred[0]);
}
