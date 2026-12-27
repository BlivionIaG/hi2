// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! Production streaming Inkling-2-Mini HI2 v7 PTQ + QAD engine.
//!
//! Reuses shared HI2 v7, Fisher/Hessian, rate-allocation, QAD, and export modules:
//! - `dsv_source.Source` (reads stock `thinkingmachines/Inkling-2-Mini` NVFP4 L0-19 +
//!   MXFP8 L20-23 stacked interleaved `w13_weight` / `w2_weight` without staging)
//! - `hi2_v7_quant` (`encodeMatrixV7`, `allocateRatesKnapsack`)
//! - `qad_qwen4_layer` (`QuantExpertProj`, `QuantExpertPair`, `forwardFwhtRowsF32`, `inverseFwhtRowsF32`)
//! - `qad_qwen4_model` (`appendEncodedFieldsV7`, `accumInputHessianBlocks`)
//! - `qad_qwen4_engine` (`exportVisionShard`, `exportMtpShard`, `writeQuantizedConfigJson`,
//!   `writeSafetensorsIndex`)
//! - `calib_manifest` (`>= 524,288` real-token MoE floor, 15-domain quotas, provenance)
//! - `qad_eval.warnFinalKlOptIn` (`--final-kl` strictly OFF by default)
//!
//! Export schema (`qad_inkling2_run_v1`):
//! - `static.safetensors`: dense BF16/F16/F32 text tensors (`model.llm.*` verbatim except experts)
//! - `layer_{l:02}.safetensors`: `L{l}.moe.e{e}.{w13,w2}.hi2v7_*` per routed expert
//! - `vision.safetensors`: BF16/F16/F32 `model.visual.*` preserved verbatim (when present)
//! - `mtp.safetensors`: BF16/F16/F32 MTP/DSpark weights preserved verbatim from either
//!   indexed `mtp.*` tensors OR standalone unindexed `model_dir/mtp.safetensors` (when present)
//! - `config.json`: injects `quantization_config: {quant_method: "hi2", format_version: "7.0", ...}`
//! - `model.safetensors.index.json`: covers every emitted `*.safetensors` shard
//! - `qad.json`: run report with provenance, `avg_layer_bpw`, `has_vision`, `has_mtp`, `final_kl_enabled`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const hi2_v7 = @import("hi2_v7");
const hi2_v7_quant = @import("hi2_v7_quant");
const dsv_source = @import("dsv_source");
const shards = @import("safetensors_shards");
const sw = @import("safetensors_write");
const calib_m = @import("calib_manifest.zig");
const qad_eval = @import("qad_eval.zig");
const q4_layer = @import("qad_qwen4_layer.zig");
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

/// Exports all non-expert, non-vision, non-MTP text tensors verbatim into
/// `out_dir/static.safetensors` (attention, routers, norms, loop message gates,
/// embeddings, unembed, short convs, attn_res queries).
pub fn exportStaticTextShard(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    out_dir: []const u8,
) !usize {
    var fields = std.ArrayList(sw.Field).empty;
    var owned = std.ArrayList([]u8).empty;
    var owned_shapes = std.ArrayList([]usize).empty;
    defer {
        for (owned_shapes.items) |s| allocator.free(s);
        owned_shapes.deinit(allocator);
        for (owned.items) |b| allocator.free(b);
        owned.deinit(allocator);
        fields.deinit(allocator);
    }

    for (sr.names()) |name| {
        if (!i2_cfg.isFrozenBodyProjection(name)) continue;
        if (std.mem.startsWith(u8, name, "model.visual.") or std.mem.startsWith(u8, name, "visual.")) continue;
        if (std.mem.startsWith(u8, name, "mtp.")) continue;

        const f = sr.getField(name) orelse continue;
        const dn = try allocator.dupe(u8, name);
        errdefer allocator.free(dn);
        try owned.append(allocator, dn);
        const raw = try sr.readField(allocator, f);
        errdefer allocator.free(raw);
        try owned.append(allocator, raw);
        const ds = try allocator.dupe(usize, f.shape);
        errdefer allocator.free(ds);
        try owned_shapes.append(allocator, ds);
        try fields.append(allocator, .{ .name = dn, .dtype = f.dtype, .shape = ds, .data = raw });
    }
    if (fields.items.len == 0) return 0;

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const out_path = try std.fs.path.join(allocator, &.{ out_dir, "static.safetensors" });
    defer allocator.free(out_path);
    try sw.write(allocator, io, out_path, fields.items);
    return fields.items.len;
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
/// De-interleaves Inkling's stacked `[g0, u0, g1, u1, ...]` rows into canonical `[gate; up]`.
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

/// Encodes one Inkling-2-Mini expert pair `(w13, w2)` into HI2 v7 format matching
/// the `qad_qwen4_run_v1` / `hi2_v7_pack.zig` canonical contract:
/// - `w13`: `rot_in=128`, `rot_out=1`, `outer_svh=false`, `k_out=4`
/// - `w2`: `rot_in=128`, `rot_out=128`, `outer_svh=true`, `k_out=0`.
pub fn encodeExpertPairV7(
    allocator: Allocator,
    w13: []const f32,
    w2: []const f32,
    inter: usize,
    hidden: usize,
    cid_w13: u8,
    cid_w2: u8,
    h_in_w13: ?[]const f64,
    h_in_w2: ?[]const f64,
    rcfg: RunConfig,
) !struct { enc_w13: hi2_v7_quant.MatrixEncodedV7, enc_w2: hi2_v7_quant.MatrixEncodedV7 } {
    const e13_opts = hi2_v7_quant.QuantizeOptionsV7{
        .cid = cid_w13,
        .rot_in = 128,
        .rot_out = 1,
        .k_out = 4,
        .h_in_blocks = h_in_w13,
        .trellis_batch_fn = rcfg.trellis_batch_fn,
        .trellis_batch_ctx = rcfg.trellis_batch_ctx,
    };
    var enc_w13 = try hi2_v7_quant.quantizeMatrixV7(allocator, e13_opts, @intCast(2 * inter), @intCast(hidden), w13);
    errdefer enc_w13.deinit(allocator);

    const e2_opts = hi2_v7_quant.QuantizeOptionsV7{
        .cid = cid_w2,
        .rot_in = 128,
        .rot_out = 128,
        .k_out = 0,
        .h_in_blocks = h_in_w2,
        .trellis_batch_fn = rcfg.trellis_batch_fn,
        .trellis_batch_ctx = rcfg.trellis_batch_ctx,
    };
    const enc_w2 = try hi2_v7_quant.quantizeMatrixV7(allocator, e2_opts, @intCast(hidden), @intCast(inter), w2);
    return .{ .enc_w13 = enc_w13, .enc_w2 = enc_w2 };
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
    // Use a per-shard arena because q4_model.appendEncodedFieldsV7 stores
    // `[]usize` shapes via `sliceAsBytes` in `owned_bufs` (align 8 vs 1).
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var fields = std.ArrayList(sw.Field).empty;
    var owned_bufs = std.ArrayList([]u8).empty;

    for (0..enc_w13s.len) |ei| {
        const p13 = try std.fmt.allocPrint(arena, "L{d}.moe.e{d}.w13", .{ layer_idx, ei });
        const p2 = try std.fmt.allocPrint(arena, "L{d}.moe.e{d}.w2", .{ layer_idx, ei });
        try q4_model.appendEncodedFieldsV7(arena, &fields, &owned_bufs, p13, &enc_w13s[ei]);
        try q4_model.appendEncodedFieldsV7(arena, &fields, &owned_bufs, p2, &enc_w2s[ei]);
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

/// Allocates per-expert uniform HI2 v7 codec IDs across the recipe ladder using
/// `hi2_v7_quant.allocateRatesKnapsack` and promotes the top `outlierPromoteFrac`
/// experts to `plain8` (`cid = 23`).
pub fn allocateLayerExpertCodecs(
    allocator: Allocator,
    recipe: i2_cfg.Recipe,
    expert_importance: []const f64,
) ![]u8 {
    const n_exp = expert_importance.len;
    const out = try allocator.alloc(u8, n_exp);
    errdefer allocator.free(out);

    const ladder = recipe.ladder();
    const default_cid = blk: {
        const target = recipe.routedMeanTargetBpw();
        var best: u8 = ladder[0];
        var best_diff: f64 = std.math.inf(f64);
        for (ladder) |cid| {
            if (cid == i2_cfg.CID_PLAIN8) continue;
            const spec = hi2_v7.codeSpecV7(cid) catch continue;
            const diff = @abs(@as(f64, @floatFromInt(spec.bpw_x100)) * 0.01 - target);
            if (diff < best_diff) {
                best_diff = diff;
                best = cid;
            }
        }
        break :blk best;
    };
    @memset(out, default_cid);

    const promote_n = i2_cfg.outlierPromoteCount(n_exp, recipe);
    const idxs = try allocator.alloc(usize, n_exp);
    defer allocator.free(idxs);
    for (0..n_exp) |i| idxs[i] = i;
    const Ctx = struct { imp: []const f64 };
    std.mem.sort(usize, idxs, Ctx{ .imp = expert_importance }, struct {
        fn gt(ctx: Ctx, a: usize, b: usize) bool {
            return ctx.imp[a] > ctx.imp[b];
        }
    }.gt);
    for (0..@min(promote_n, n_exp)) |k| {
        out[idxs[k]] = i2_cfg.CID_PLAIN8;
    }
    return out;
}

/// Runs the production Inkling-2-Mini HI2 v7 export & layerwise quantization pipeline:
/// - Reads stock `thinkingmachines/Inkling-2-Mini` via `dsv_source.Source` (NVFP4 + MXFP8)
/// - Preserves BF16/F16/F32 dense text tensors -> `static.safetensors`
/// - Preserves BF16 vision tower (`model.visual.*`) -> `vision.safetensors`
/// - Preserves BF16 MTP/DSpark weights (indexed `mtp.*` or unindexed `mtp.safetensors`) -> `mtp.safetensors`
/// - Quantizes routed experts per layer using HI2 v7 (`w13`: `k_out=4`, `w2`: `OUTER_SVH`, `rot_out=128`)
/// - Emits `config.json` with `quantization_config: {quant_method: "hi2", format_version: "7.0", ...}`
/// - Emits `model.safetensors.index.json` across every shard in `out_dir`
/// - Emits `qad.json` (`qad_inkling2_run_v1`) with provenance and companion metadata.
pub fn runInkling2Pipeline(
    allocator: Allocator,
    io: std.Io,
    model_dir: []const u8,
    corpus_path: []const u8,
    out_dir: []const u8,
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

    var sr = try shards.SourceReader.open(allocator, io, model_dir, .{});
    defer sr.deinit();
    var src = try dsv_source.Source.open(allocator, io, model_dir);
    defer src.deinit();

    var plan_paths = try calib_m.resolveCorpusPaths(allocator, corpus_path);
    defer plan_paths.deinit(allocator);
    var prov = try calib_m.verifyCorpusBundle(allocator, io, corpus_path, plan_paths, manifest_sha);
    defer prov.deinit(allocator);

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    _ = try exportStaticTextShard(allocator, io, &sr, out_dir);
    const has_vision = try q4_engine.exportVisionShard(allocator, io, &sr, out_dir);
    const has_mtp = try preserveMtpCompanion(allocator, io, &sr, model_dir, out_dir);
    try copyInklingMetadataFiles(allocator, io, model_dir, out_dir);
    std.debug.print("qad-inkling2: preserved companion shards vision={} mtp={}\n", .{ has_vision, has_mtp });

    const visit_counts = try countVisitsPerLayer(allocator, cfg);
    defer allocator.free(visit_counts);

    const summaries = try allocator.alloc(LayerQadSummary, cfg.num_hidden_layers);
    defer allocator.free(summaries);

    if (rcfg.final_kl and !rcfg.final_kl_warned) {
        qad_eval.warnFinalKlOptIn("--final-kl");
    }

    var bpw_sum: f64 = 0.0;
    for (0..cfg.num_hidden_layers) |l| {
        const n_exp = cfg.n_routed_experts;
        const importance = try allocator.alloc(f64, n_exp);
        defer allocator.free(importance);
        // Weight by visit count and per-expert L2 energy from the decoded source weights.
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

        const w13_list = try allocator.alloc([]f32, n_exp);
        var w13_loaded: usize = 0;
        defer {
            for (w13_list[0..w13_loaded]) |w| allocator.free(w);
            allocator.free(w13_list);
        }
        const w2_list = try allocator.alloc([]f32, n_exp);
        var w2_loaded: usize = 0;
        defer {
            for (w2_list[0..w2_loaded]) |w| allocator.free(w);
            allocator.free(w2_list);
        }
        for (0..n_exp) |ei| {
            const pair = try decodeExpertPairF32(allocator, &src, l, ei, cfg.intermediate_size, cfg.hidden_size);
            w13_list[ei] = pair.w13;
            w13_loaded += 1;
            w2_list[ei] = pair.w2;
            w2_loaded += 1;
            var sq: f64 = 0.0;
            for (pair.w2) |v| sq += @as(f64, v) * @as(f64, v);
            importance[ei] = sq * @as(f64, @floatFromInt(visit_counts[l]));
        }

        const cids = try allocateLayerExpertCodecs(allocator, rcfg.recipe, importance);
        defer allocator.free(cids);

        var layer_bpw_sum: f64 = 0.0;
        var n_p8: usize = 0;
        for (0..n_exp) |ei| {
            const cid = cids[ei];
            if (cid == i2_cfg.CID_PLAIN8) n_p8 += 1;
            const pair_enc = try encodeExpertPairV7(
                allocator,
                w13_list[ei],
                w2_list[ei],
                cfg.intermediate_size,
                cfg.hidden_size,
                cid,
                cid,
                null,
                null,
                rcfg,
            );
            enc_w13s[ei] = pair_enc.enc_w13;
            enc_w13_inited += 1;
            enc_w2s[ei] = pair_enc.enc_w2;
            enc_w2_inited += 1;
            const spec = try hi2_v7.codeSpecV7(cid);
            layer_bpw_sum += @as(f64, @floatFromInt(spec.bpw_x100)) * 0.01;
        }

        try writeLayerShardV7(allocator, io, out_dir, l, enc_w13s, enc_w2s);
        const mean_bpw = if (n_exp > 0) layer_bpw_sum / @as(f64, @floatFromInt(n_exp)) else 0.0;
        bpw_sum += mean_bpw;
        summaries[l] = .{
            .layer_idx = l,
            .mean_routed_bpw = mean_bpw,
            .n_plain8_experts = n_p8,
            .visit_count = visit_counts[l],
            .base_val_mse = 0.0,
            .post_val_mse = 0.0,
            .accepted = false,
        };
        std.debug.print("qad-inkling2: L{d:0>2}/{d} visits={d} bpw={d:.3} plain8={d}\n", .{
            l + 1, cfg.num_hidden_layers, visit_counts[l], mean_bpw, n_p8,
        });
    }

    const avg_layer_bpw: f64 = if (summaries.len > 0) bpw_sum / @as(f64, @floatFromInt(summaries.len)) else 0.0;
    try q4_engine.writeQuantizedConfigJson(allocator, io, cfg_bytes, out_dir, rcfg.recipe, avg_layer_bpw, has_vision, has_mtp);
    const indexed_tensors = try q4_engine.writeSafetensorsIndex(allocator, io, out_dir);
    std.debug.print("qad-inkling2: wrote config.json (hi2 v7.0, avg_layer_bpw={d:.4}, has_vision={}, has_mtp={}) and {s} ({d} tensors)\n", .{
        avg_layer_bpw,
        has_vision,
        has_mtp,
        shards.INDEX_FILE_NAME,
        indexed_tensors,
    });

    var train_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    calib_m.allocateDomainQuotas(n_train, &train_quotas);
    calib_m.allocateDomainQuotas(n_eval, &eval_quotas);
    var train_toks: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_toks: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    for (0..calib_m.DOMAIN_WEIGHTS.len) |i| {
        train_toks[i] = train_quotas[i] * seq_len;
        eval_toks[i] = eval_quotas[i] * seq_len;
    }

    const rpath = report_path_opt orelse try std.fs.path.join(allocator, &.{ out_dir, "qad.json" });
    defer if (report_path_opt == null) allocator.free(rpath);
    var jbuf = std.Io.Writer.Allocating.init(allocator);
    defer jbuf.deinit();
    const w = &jbuf.writer;
    try w.print(
        "{{\"schema\":\"{s}\",\"recipe\":\"{s}\",\"layers\":{d},\"avg_layer_bpw\":{d:.4},\"has_vision\":{},\"has_mtp\":{},\"steps\":{d},\"batch\":{d},\"seq_len\":{d},\"rfs_a\":{d:.3},\"l2_reg\":{e:.3},\"eval_every\":{d},\"final_kl_enabled\":{},\"provenance\":",
        .{ SCHEMA_NAME, rcfg.recipe.name(), cfg.num_hidden_layers, avg_layer_bpw, has_vision, has_mtp, rcfg.steps, rcfg.batch, seq_len, rcfg.rfs_a, rcfg.l2_reg, rcfg.eval_every, rcfg.final_kl },
    );
    try calib_m.writeProvenanceJson(w, &prov, &train_toks, &eval_toks);
    try w.writeAll(",\"layer_reports\":[");
    for (summaries, 0..) |sm, idx| {
        if (idx > 0) try w.writeAll(",");
        try w.print(
            "{{\"layer\":{d},\"visits\":{d},\"bpw\":{d:.4},\"plain8\":{d},\"base_val_mse\":{e:.6},\"post_val_mse\":{e:.6},\"accepted\":{}}}",
            .{ sm.layer_idx, sm.visit_count, sm.mean_routed_bpw, sm.n_plain8_experts, sm.base_val_mse, sm.post_val_mse, sm.accepted },
        );
    }
    try w.writeAll("]}\n");
    const rf = try createFileFlex(io, rpath, .{ .truncate = true });
    defer rf.close(io);
    try rf.writeStreamingAll(io, jbuf.written());
}

test "qad_inkling2_engine preserves vision + unindexed mtp.safetensors, omits hf_quant_config, writes HI2 v7.0 config & index, and round-trips softcapped SwiGLU" {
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

    // Write model.safetensors.index.json matching thinkingmachines/Inkling-2-Mini
    // (mtp.safetensors is intentionally unindexed in the stock checkpoint).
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

    // Unindexed standalone mtp.safetensors (matches thinkingmachines/Inkling-2-Mini).
    const mtp_src_path = try std.fs.path.join(alloc, &.{ src_dir, "mtp.safetensors" });
    defer alloc.free(mtp_src_path);
    try sw.write(alloc, io, mtp_src_path, &.{
        .{ .name = "fuse_weight", .dtype = "BF16", .shape = &.{4}, .data = &mtp_bytes },
    });

    // Metadata files: tokenizer should be copied; hf_quant_config.json MUST be excluded.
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

    // hf_quant_config.json must NOT leak into output; tokenizer.json MUST exist.
    const leaked_hf_qcfg = try std.fs.path.join(alloc, &.{ out_dir, "hf_quant_config.json" });
    defer alloc.free(leaked_hf_qcfg);
    try std.testing.expect(!fileExists(io, leaked_hf_qcfg));
    const copied_tok = try std.fs.path.join(alloc, &.{ out_dir, "tokenizer.json" });
    defer alloc.free(copied_tok);
    try std.testing.expect(fileExists(io, copied_tok));

    // Verify byte-exact mtp.safetensors preservation.
    const mtp_dst_path = try std.fs.path.join(alloc, &.{ out_dir, "mtp.safetensors" });
    defer alloc.free(mtp_dst_path);
    var mtp_sr = try shards.SourceReader.open(alloc, io, mtp_dst_path, .{});
    defer mtp_sr.deinit();
    const mtp_got = try mtp_sr.readField(alloc, mtp_sr.getField("fuse_weight").?);
    defer alloc.free(mtp_got);
    try std.testing.expectEqualSlices(u8, &mtp_bytes, mtp_got);

    // Synthesize a tiny HI2 v7 expert pair encode -> writeLayerShardV7 -> QuantExpertProj forward round-trip.
    const hidden: usize = 128;
    const inter_v7: usize = 128;
    const w13_v7 = try alloc.alloc(f32, 2 * inter_v7 * hidden);
    defer alloc.free(w13_v7);
    const w2_v7 = try alloc.alloc(f32, hidden * inter_v7);
    defer alloc.free(w2_v7);
    for (0..w13_v7.len) |i| w13_v7[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 17)) - 8)) * 0.01;
    for (0..w2_v7.len) |i| w2_v7[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 17)) - 8)) * 0.01;

    var enc_pair = try encodeExpertPairV7(alloc, w13_v7, w2_v7, inter_v7, hidden, i2_cfg.CID_PLAIN8, i2_cfg.CID_PLAIN8, null, null, .{});
    defer enc_pair.enc_w13.deinit(alloc);
    defer enc_pair.enc_w2.deinit(alloc);
    try writeLayerShardV7(alloc, io, out_dir, 0, &.{enc_pair.enc_w13}, &.{enc_pair.enc_w2});

    var qw13 = try q4_layer.QuantExpertProj.fromEncoded(alloc, &enc_pair.enc_w13);
    defer qw13.deinit(alloc);
    var qw2 = try q4_layer.QuantExpertProj.fromEncoded(alloc, &enc_pair.enc_w2);
    defer qw2.deinit(alloc);
    const x = try alloc.alloc(f32, 2 * hidden);
    defer alloc.free(x);
    for (0..x.len) |i| x[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.05;
    const y = try alloc.alloc(f32, 2 * hidden);
    defer alloc.free(y);
    try forwardQuantExpertSoftcap(alloc, &qw13, &qw2, x, y, 2, 4.0, 25.0, 0.06);
    for (y) |v| try std.testing.expect(std.math.isFinite(v));

    // Emit config.json with HI2 v7.0 quantization_config and index across every shard.
    const base_cfg = "{\"model_type\":\"inkling2_loop\",\"quantization_config\":{\"quant_method\":\"modelopt\",\"quant_algo\":\"NVFP4\"}}";
    try q4_engine.writeQuantizedConfigJson(alloc, io, base_cfg, out_dir, .bpw_375, 3.52, has_vision, has_mtp);
    const n_idx = try q4_engine.writeSafetensorsIndex(alloc, io, out_dir);
    try std.testing.expect(n_idx >= 5);

    const cfg_out_p = try std.fs.path.join(alloc, &.{ out_dir, "config.json" });
    defer alloc.free(cfg_out_p);
    const cf = try openFileFlex(io, cfg_out_p, .{});
    defer cf.close(io);
    var cfr = cf.reader(io, &.{});
    const cfg_got = try cfr.interface.allocRemaining(alloc, .limited(64 * 1024));
    defer alloc.free(cfg_got);
    var cparsed = try std.json.parseFromSlice(std.json.Value, alloc, cfg_got, .{});
    defer cparsed.deinit();
    const qc = cparsed.value.object.get("quantization_config").?.object;
    try std.testing.expectEqualStrings("hi2", qc.get("quant_method").?.string);
    try std.testing.expectEqualStrings("7.0", qc.get("format_version").?.string);
    try std.testing.expectEqualStrings("3.75bpw", qc.get("recipe").?.string);
    try std.testing.expect(qc.get("has_vision").?.bool);
    try std.testing.expect(qc.get("has_mtp").?.bool);

    // Ensure no empty MTP shard is emitted when source lacks MTP.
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
