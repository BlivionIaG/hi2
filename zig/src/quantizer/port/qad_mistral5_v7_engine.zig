// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Mistral-5-Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) HI2 v7.0
//! `3.75 bpw` quantizer & layerwise streaming QAD engine (`hi2-zig qad-mistral5-v7`):
//!   - Exact MXFP4 routed-expert decoding (reusing `mx_source_decode` / `TeacherSource`)
//!   - Fisher-knapsack routed-expert allocation over `LADDER_375_V7` (zero `cid=2`)
//!   - `plain8` (`cid=23`) dense / attention / shared / routed_proj / `lm_head` (`output.weight`)
//!   - Sparse outlier strip `k_out=4` on non-`plain8` routed `w1` (`k_out=0` on `w2`/`plain8`)
//!   - Exact `RowScaleStats` O(rows)-RAM frozen-code per-row `scale_mult` QAD across 100%
//!     of train windows with disjoint tail eval keep-best rollback and unscaled outlier strips
//!   - Byte-exact preservation of `vision_encoder.*`, `patch_merger.*`,
//!     `pre_mm_projector_norm.*`, `mtp_layers.0.*`, `tok_embeddings.weight`,
//!     and static norms/biases/logits + `tensor_sha256_manifest.json`
//!   - `--final-kl` strictly OFF by default (`final_kl_enabled: false`)
//!   - Atomic per-block `layer_{b:0>2}.safetensors` + `qad_v7_progress.json` for `--resume`

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const hi2_v7 = @import("hi2_v7");
const hi2_v7_quant = @import("hi2_v7_quant");
const shards = @import("safetensors_shards");
const sw = @import("safetensors_write");
const tok_mod = @import("tokenizer");
const mx = @import("mx_source_decode");
const m5_cfg = @import("mistral5_config.zig");
const m5_layer = @import("qad_mistral5_layer.zig");
const m5_model = @import("qad_mistral5_model.zig");
const m5_ops = @import("qad_mistral5_ops.zig");
const calib_m = @import("calib_manifest.zig");
const g_engine = @import("qad_glimmer_engine.zig");
const v5 = @import("v5.zig");

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;

extern "c" fn cblas_sgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

/// Fast `out[rows, out_dim] = x[rows, in_dim] @ w[out_dim, in_dim]^T` that uses
/// Accelerate AMX `cblas_sgemm` directly on macOS so parallel expert workers never
/// contend with Metal Viterbi command buffers.
fn gemmNtF32Fast(
    x: []const f32,
    w: []const f32,
    out: []f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) void {
    if (rows == 0 or in_dim == 0 or out_dim == 0) return;
    if (comptime builtin.os.tag == .macos) {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            @intCast(rows),
            @intCast(out_dim),
            @intCast(in_dim),
            1.0,
            x.ptr,
            @intCast(in_dim),
            w.ptr,
            @intCast(in_dim),
            0.0,
            out.ptr,
            @intCast(out_dim),
        );
        return;
    }
    m5_layer.denseLinearNoAlloc(x, w, out, rows, in_dim, out_dim);
}

pub const MANIFEST_FILENAME: []const u8 = v5.MANIFEST_FILENAME_V5; // "tensor_sha256_manifest.json"
pub const SCHEMA_NAME: []const u8 = "qad_mistral5_v7_run_v1";
pub const ROUTING_BPW_CAP: f64 = 4.65;
pub const DEAD_NEURON_RMS_THRESH: f64 = 1e-4;
pub const ROT_IN: u16 = 128;

pub const RunConfig = struct {
    recipe: m5_cfg.PlanProfile = .v7_375,
    target_routed_bpw: f64 = m5_cfg.V7_375_TARGET_ROUTED_BPW,
    outlier_promote_frac: f64 = m5_cfg.V7_375_OUTLIER_PROMOTE_FRAC,
    steps: usize = 200,
    full_corpus: bool = false,
    batch: usize = 4,
    seq_len: usize = 2048,
    train_seqs: usize = 256,
    eval_seqs: usize = 8,
    max_layers: usize = 0, // 0 => all cfg.blockCount()
    lr: f64 = 5e-3,
    l2_reg: f32 = 1e-2,
    eval_every: usize = 25,
    beam_width: u16 = 0,
    damp: f64 = hi2_v7_quant.DEFAULT_DAMP,
    scale_iters: u8 = hi2_v7_quant.DEFAULT_SCALE_ITERS,
    final_kl: bool = false,
    final_kl_warned: bool = false,
    resume_run: bool = false,
    trellis_batch_fn: ?hi2_v7_quant.TrellisBatchEncoderFn = null,
    trellis_batch_ctx: ?*anyopaque = null,
    enforce_token_floor: bool = true,
};

pub const PreservedKind = enum {
    vision,
    mtp,
    embed,
    static_param,
};

pub fn classifyPreserved(name: []const u8) ?PreservedKind {
    if (m5_cfg.isVisionTensor(name)) return .vision;
    if (m5_cfg.isMtpTensor(name)) return .mtp;
    if (std.mem.eql(u8, name, "tok_embeddings.weight")) return .embed;
    if (std.mem.eql(u8, name, "output.weight")) return null; // quantized to plain8 HI2BLOB7 in head.safetensors
    const info = m5_cfg.classifyTensor(name);
    return switch (info.role) {
        .static_bf16 => .static_param,
        else => null,
    };
}

/// Decodes a packed MXFP4 routed expert projection (`[rows, cols/2]` U8 +
/// `[rows, cols/32]` UE8M0 scale bytes) to exact FP32 via `mx_source_decode`.
pub fn decodeMxfp4ExpertToF32(
    allocator: Allocator,
    packed_bytes: []const u8,
    weight_shape: []const usize,
    scale_bytes: []const u8,
    scale_shape: []const usize,
) ![]f32 {
    if (weight_shape.len != 2) return error.InvalidShape;
    const rows = weight_shape[0];
    const cols = weight_shape[1] * 2;
    const out = try allocator.alloc(f32, rows * cols);
    errdefer allocator.free(out);
    try mx.decodeMxfp4(out, packed_bytes, scale_bytes, weight_shape, scale_shape);
    return out;
}

/// Allocates per-expert uniform codec IDs across `m5_cfg.LADDER_375_V7` via
/// `hi2_v7_quant.allocateRatesKnapsack`, hard-rejecting `cid=2`.
pub fn planRoutedExpertCodecs(
    allocator: Allocator,
    curves: []const hi2_v7_quant.ExpertRateCurve,
    target_mean_bpw: f64,
    routing_cap_bpw: f64,
    outlier_promote_frac: f64,
) !hi2_v7_quant.RateAllocation {
    if (m5_cfg.ladderContainsCid2(&m5_cfg.LADDER_375_V7)) return error.ForbiddenCid2;
    var alloc_res = try hi2_v7_quant.allocateRatesKnapsack(
        allocator,
        curves,
        target_mean_bpw,
        routing_cap_bpw,
        outlier_promote_frac,
    );
    for (alloc_res.chosen_cid) |cid| {
        if (cid == m5_cfg.CID_MOE_TRUNK_250) {
            alloc_res.deinit(allocator);
            return error.ForbiddenCid2;
        }
    }
    return alloc_res;
}

/// Builds empirical Fisher rate-distortion curves over `m5_cfg.LADDER_375_V7`
/// (matching `qad_qwen4_model.planRoutedExpertCodecs`) and allocates codecs with
/// zero `cid=2`.
pub fn allocateLayerExpertCodecsV7(
    allocator: Allocator,
    expert_energies: []const f64,
    routing_weights: []const f64,
    target_mean_bpw: f64,
    outlier_promote_frac: f64,
) !hi2_v7_quant.RateAllocation {
    const n_exp = expert_energies.len;
    if (n_exp == 0 or routing_weights.len != n_exp) return error.InvalidShape;
    if (m5_cfg.ladderContainsCid2(&m5_cfg.LADDER_375_V7)) return error.ForbiddenCid2;
    const n_opts = m5_cfg.LADDER_375_V7.len;

    const points = try allocator.alloc(hi2_v7_quant.RatePoint, n_exp * n_opts);
    defer allocator.free(points);
    const curves = try allocator.alloc(hi2_v7_quant.ExpertRateCurve, n_exp);
    defer allocator.free(curves);

    var rw_sum: f64 = 0.0;
    for (routing_weights) |rw| rw_sum += @max(rw, 0.0);
    const inv_rw = if (rw_sum > 0.0) 1.0 / rw_sum else 1.0 / @as(f64, @floatFromInt(n_exp));

    for (0..n_exp) |ei| {
        const energy = @max(expert_energies[ei], 1e-12);
        const rw = if (rw_sum > 0.0) @max(routing_weights[ei], 0.0) * inv_rw else inv_rw;
        const slice = points[ei * n_opts ..][0..n_opts];
        for (m5_cfg.LADDER_375_V7, 0..) |cid, oi| {
            const spec = try hi2_v7.codeSpecV7(cid);
            const bpw: f64 = @as(f64, @floatFromInt(spec.bpw_x100)) / 100.0;
            const loss: f64 = if (cid == m5_cfg.CID_PLAIN8) 0.0 else energy * std.math.pow(f64, 2.0, -1.6 * bpw);
            slice[oi] = .{
                .code_id = cid,
                .bpw = bpw,
                .hessian_loss = loss,
            };
        }
        curves[ei] = .{
            .expert_id = @intCast(ei),
            .routing_weight = rw,
            .outlier_score = energy,
            .points = slice,
        };
    }

    return planRoutedExpertCodecs(allocator, curves, target_mean_bpw, ROUTING_BPW_CAP, outlier_promote_frac);
}

/// Encodes a matrix as an HI2 v7.0 `plain8` (`cid=23`) `HI2BLOB7` byte buffer.
pub fn encodePlain8Hi2V7Blob(
    allocator: Allocator,
    rows: usize,
    cols: usize,
    w_f32: []const f32,
) ![]align(64) u8 {
    var enc = try hi2_v7_quant.quantizeMatrixV7(allocator, .{
        .cid = m5_cfg.CID_PLAIN8,
        .rot_in = ROT_IN,
        .rot_out = 1,
        .damp = hi2_v7_quant.DEFAULT_DAMP,
        .scale_iters = hi2_v7_quant.DEFAULT_SCALE_ITERS,
    }, @intCast(rows), @intCast(cols), w_f32);
    defer enc.deinit(allocator);
    return try g_engine.buildHi2V7BlobBytes(allocator, enc);
}

// ---------------------------------------------------------------------------
// File / JSON / Corpus helpers
// ---------------------------------------------------------------------------

fn openFileFlex(io: std.Io, path: []const u8, opts: std.Io.Dir.OpenFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, opts);
    return std.Io.Dir.cwd().openFile(io, path, opts);
}

fn createFileFlex(io: std.Io, path: []const u8) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.createFileAbsolute(io, path, .{ .truncate = true });
    return std.Io.Dir.cwd().createFile(io, path, .{ .truncate = true });
}

fn fileExists(io: std.Io, path: []const u8) bool {
    const f = openFileFlex(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

fn renameFlex(io: std.Io, src: []const u8, dst: []const u8) !void {
    if (std.fs.path.isAbsolute(src) and std.fs.path.isAbsolute(dst)) {
        try std.Io.Dir.renameAbsolute(src, dst, io);
    } else {
        try std.Io.Dir.cwd().rename(src, std.Io.Dir.cwd(), dst, io);
    }
}

fn copyFileVerbatim(io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    const src = try openFileFlex(io, src_path, .{});
    defer src.close(io);
    const dst = try createFileFlex(io, dst_path);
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

fn readRangeBytes(io: std.Io, allocator: Allocator, path: []const u8, offset: u64, len: usize) ![]u8 {
    const f = try openFileFlex(io, path, .{});
    defer f.close(io);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    const n = try f.readPositionalAll(io, buf, offset);
    if (n < len) return allocator.realloc(buf, n);
    return buf;
}

fn readFileLimited(io: std.Io, allocator: Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const f = try openFileFlex(io, path, .{});
    defer f.close(io);
    var fr = f.reader(io, &.{});
    return fr.interface.allocRemaining(allocator, .limited(max_bytes)) catch |err| switch (err) {
        error.ReadFailed => return fr.err.?,
        else => |e| return e,
    };
}

fn writeJsonStringEscaped(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |ch| switch (ch) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (ch < 0x20) try w.print("\\u{x:0>4}", .{ch}) else try w.writeByte(ch),
    };
    try w.writeByte('"');
}

fn sha256Hex(bytes: []const u8, out_hex: *[64]u8) void {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &digest, .{});
    const hex_chars = "0123456789abcdef";
    for (digest, 0..) |b, i| {
        out_hex[i * 2] = hex_chars[b >> 4];
        out_hex[i * 2 + 1] = hex_chars[b & 0xF];
    }
}

pub const CompanionCounts = struct {
    vision_tensors: usize = 0,
    mtp_tensors: usize = 0,
    embed_tensors: usize = 0,
    static_tensors: usize = 0,
    total_preserved_bytes: u64 = 0,
};

pub fn countCompanions(sr: *shards.SourceReader) CompanionCounts {
    var out = CompanionCounts{};
    for (sr.names()) |name| {
        const kind = classifyPreserved(name) orelse continue;
        const f = sr.getField(name) orelse continue;
        switch (kind) {
            .vision => out.vision_tensors += 1,
            .mtp => out.mtp_tensors += 1,
            .embed => out.embed_tensors += 1,
            .static_param => out.static_tensors += 1,
        }
        out.total_preserved_bytes += f.data_len;
    }
    return out;
}

/// Copies preserved tensors (`vision`, `mtp`, `tok_embeddings`, static params)
/// byte-exact into `out_dir/preserved.safetensors` and emits
/// `out_dir/tensor_sha256_manifest.json` containing the SHA-256 of every entry.
pub fn preserveCompanionsAndWriteManifest(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    out_dir: []const u8,
) !CompanionCounts {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    var entries = std.ArrayList(sw.Field).empty;
    defer entries.deinit(allocator);
    var owned_bufs = std.ArrayList([]u8).empty;
    defer {
        for (owned_bufs.items) |b| allocator.free(b);
        owned_bufs.deinit(allocator);
    }
    var manifest_buf = std.Io.Writer.Allocating.init(allocator);
    defer manifest_buf.deinit();
    const mw = &manifest_buf.writer;
    try mw.writeAll("{\"schema\":\"hi2_preserved_sha256_v1\",\"tensors\":{\n");

    var counts = CompanionCounts{};
    var first = true;
    for (sr.names()) |name| {
        const kind = classifyPreserved(name) orelse continue;
        const field = sr.getField(name) orelse continue;
        const raw = try sr.readField(allocator, field);
        try owned_bufs.append(allocator, raw);
        var hex: [64]u8 = undefined;
        sha256Hex(raw, &hex);

        try entries.append(allocator, .{
            .name = name,
            .dtype = field.dtype,
            .shape = field.shape,
            .data = raw,
        });

        if (!first) try mw.writeAll(",\n");
        first = false;
        try mw.writeAll("  ");
        try writeJsonStringEscaped(mw, name);
        try mw.print(":{{\"sha256\":\"{s}\",\"bytes\":{d},\"kind\":\"{s}\"}}", .{
            hex,
            raw.len,
            @tagName(kind),
        });

        switch (kind) {
            .vision => counts.vision_tensors += 1,
            .mtp => counts.mtp_tensors += 1,
            .embed => counts.embed_tensors += 1,
            .static_param => counts.static_tensors += 1,
        }
        counts.total_preserved_bytes += raw.len;
    }
    try mw.writeAll("\n}}\n");

    if (entries.items.len > 0) {
        const out_st = try std.fs.path.join(allocator, &.{ out_dir, "preserved.safetensors" });
        defer allocator.free(out_st);
        const tmp_st = try std.fmt.allocPrint(allocator, "{s}.tmp", .{out_st});
        defer allocator.free(tmp_st);
        try sw.write(allocator, io, tmp_st, entries.items);
        try renameFlex(io, tmp_st, out_st);
    }

    const manifest_path = try std.fs.path.join(allocator, &.{ out_dir, MANIFEST_FILENAME });
    defer allocator.free(manifest_path);
    const mf = try createFileFlex(io, manifest_path);
    defer mf.close(io);
    try mf.writeStreamingAll(io, manifest_buf.written());
    return counts;
}

/// Validates `params.json` + shard layout + companion preservation + zero `cid=2`
/// `LADDER_375_V7` plan and writes `qad_plan.json`.
pub fn runPlanOnly(
    allocator: Allocator,
    io: std.Io,
    cfg: *const m5_cfg.Config,
    sr: *shards.SourceReader,
    corpus_path: []const u8,
    manifest_sha: []const u8,
    out_dir: []const u8,
    report_path_opt: ?[]const u8,
    train_seqs: usize,
    eval_seqs: usize,
    rcfg: RunConfig,
) !void {
    if (m5_cfg.ladderContainsCid2(&m5_cfg.LADDER_375_V7)) return error.ForbiddenCid2;
    const plan = try m5_cfg.planFromConfigWithProfile(cfg, .v7_375);
    const comp = countCompanions(sr);

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const plan_path = report_path_opt orelse try std.fs.path.join(allocator, &.{ out_dir, "qad_plan.json" });
    defer if (report_path_opt == null) allocator.free(plan_path);

    var train_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    calib_m.allocateDomainQuotas(train_seqs, &train_quotas);
    calib_m.allocateDomainQuotas(eval_seqs, &eval_quotas);
    var train_toks: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_toks: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    for (0..calib_m.DOMAIN_WEIGHTS.len) |i| {
        train_toks[i] = train_quotas[i] * rcfg.seq_len;
        eval_toks[i] = eval_quotas[i] * rcfg.seq_len;
    }

    var jbuf = std.Io.Writer.Allocating.init(allocator);
    defer jbuf.deinit();
    const w = &jbuf.writer;
    try w.print(
        "{{\"schema\":\"qad_mistral5_v7_plan_v1\",\"format_version\":\"7.0\",\"recipe\":\"3.75bpw\",\"zero_cid2\":true,\"blocks\":{d},\"n_layers\":{d},\"plain8_tensors\":{d},\"expert_tensors\":{d},\"routed_mean_target_bpw\":{d:.2},\"weighted_bpw\":{d:.4},\"outlier_promote_frac\":{d:.3},\"vision_tensors\":{d},\"mtp_tensors\":{d},\"embed_tensors\":{d},\"static_tensors\":{d},\"preserved_bytes\":{d},\"source_tensors\":{d},\"steps\":{d},\"batch\":{d},\"seq_len\":{d},\"final_kl_enabled\":{},\"provenance\":",
        .{
            cfg.blockCount(),
            cfg.n_layers,
            plan.plain8_tensors,
            plan.expert_tensors,
            plan.expert_bpw,
            plan.weighted_bpw,
            rcfg.outlier_promote_frac,
            comp.vision_tensors,
            comp.mtp_tensors,
            comp.embed_tensors,
            comp.static_tensors,
            comp.total_preserved_bytes,
            sr.count(),
            rcfg.steps,
            rcfg.batch,
            rcfg.seq_len,
            rcfg.final_kl,
        },
    );
    var plan_paths = try calib_m.resolveCorpusPaths(allocator, corpus_path);
    defer plan_paths.deinit(allocator);
    var plan_prov = try calib_m.verifyCorpusBundle(allocator, io, corpus_path, plan_paths, manifest_sha);
    defer plan_prov.deinit(allocator);
    try calib_m.writeProvenanceJson(w, &plan_prov, &train_toks, &eval_toks);
    try w.writeAll("}\n");

    const pf = try createFileFlex(io, plan_path);
    defer pf.close(io);
    try pf.writeStreamingAll(io, jbuf.written());
    std.debug.print("qad-mistral5-v7: wrote {s}\n", .{plan_path});
}

// ---------------------------------------------------------------------------
// 15-domain real-text balanced split loader (strictly disjoint [0,90%) / [90%,100%))
// ---------------------------------------------------------------------------

const RealDomainSplits = struct {
    allocator: Allocator,
    all_tokens: []u32, // [0 .. n_train*seq_len) = train, [n_train*seq_len ..) = eval
    n_train: usize,
    n_eval: usize,
    seq_len: usize,
    per_cat_train_tokens: [calib_m.DOMAIN_WEIGHTS.len]usize,
    per_cat_eval_tokens: [calib_m.DOMAIN_WEIGHTS.len]usize,
    provenance: calib_m.Provenance,

    fn deinit(self: *RealDomainSplits) void {
        self.allocator.free(self.all_tokens);
        self.provenance.deinit(self.allocator);
        self.* = undefined;
    }
};

fn loadRealDomainSplits(
    allocator: Allocator,
    io: std.Io,
    corpus_path: []const u8,
    manifest_sha: []const u8,
    tok: *const tok_mod.BpeTokenizer,
    n_train: usize,
    n_eval: usize,
    seq_len: usize,
    enforce_floor: bool,
) !RealDomainSplits {
    try calib_m.enforceTokenFloor(n_train * seq_len, enforce_floor);
    if (n_eval == 0 or seq_len < 2) return error.InvalidSplitConfig;

    var paths = try calib_m.resolveCorpusPaths(allocator, corpus_path);
    defer paths.deinit(allocator);
    var provenance = try calib_m.verifyCorpusBundle(allocator, io, corpus_path, paths, manifest_sha);
    errdefer provenance.deinit(allocator);

    var train_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    calib_m.allocateDomainQuotas(n_train, &train_quotas);
    calib_m.allocateDomainQuotas(n_eval, &eval_quotas);

    const all_tokens = try allocator.alloc(u32, (n_train + n_eval) * seq_len);
    errdefer allocator.free(all_tokens);

    var per_cat_tr: [calib_m.DOMAIN_WEIGHTS.len]usize = @splat(0);
    var per_cat_ev: [calib_m.DOMAIN_WEIGHTS.len]usize = @splat(0);
    var tr_cursor: usize = 0;
    var ev_cursor: usize = n_train;
    const chunk_bytes_cap: usize = @max(@as(usize, 16384), seq_len * 10);

    for (calib_m.DOMAIN_WEIGHTS, 0..) |_, ci| {
        const fpath = try provenance.categoryFilePath(allocator, paths, ci);
        defer allocator.free(fpath);
        const f = try openFileFlex(io, fpath, .{});
        const st = f.stat(io) catch |err| {
            f.close(io);
            return err;
        };
        f.close(io);
        const file_len: usize = @intCast(st.size);
        const split = try calib_m.splitDomainTail(file_len);

        const tq = train_quotas[ci];
        if (tq > 0) {
            const read_len = @min(chunk_bytes_cap, split.train_end);
            const max_off = split.train_end - read_len;
            for (0..tq) |wi| {
                const off: u64 = if (tq == 1 or max_off == 0)
                    0
                else
                    @intCast((@as(u128, max_off) * wi) / (tq - 1));
                const raw = try readRangeBytes(io, allocator, fpath, off, read_len);
                defer allocator.free(raw);
                const ids = try tok.encode(allocator, raw, false);
                defer allocator.free(ids);
                if (ids.len < seq_len) return error.DomainWindowTooShort;
                @memcpy(all_tokens[tr_cursor * seq_len ..][0..seq_len], ids[0..seq_len]);
                tr_cursor += 1;
                per_cat_tr[ci] += seq_len;
            }
        }

        const eq = eval_quotas[ci];
        if (eq > 0) {
            const eval_span = split.eval_end - split.eval_start;
            const read_len = @min(chunk_bytes_cap, eval_span);
            const max_off = eval_span - read_len;
            for (0..eq) |wi| {
                const off: u64 = @intCast(split.eval_start + if (eq == 1 or max_off == 0)
                    0
                else
                    @as(usize, @intCast((@as(u128, max_off) * wi) / (eq - 1))));
                const raw = try readRangeBytes(io, allocator, fpath, off, read_len);
                defer allocator.free(raw);
                const ids = try tok.encode(allocator, raw, false);
                defer allocator.free(ids);
                if (ids.len < seq_len) return error.DomainWindowTooShort;
                @memcpy(all_tokens[ev_cursor * seq_len ..][0..seq_len], ids[0..seq_len]);
                ev_cursor += 1;
                per_cat_ev[ci] += seq_len;
            }
        }
    }

    return .{
        .allocator = allocator,
        .all_tokens = all_tokens,
        .n_train = n_train,
        .n_eval = n_eval,
        .seq_len = seq_len,
        .per_cat_train_tokens = per_cat_tr,
        .per_cat_eval_tokens = per_cat_ev,
        .provenance = provenance,
    };
}

// ---------------------------------------------------------------------------
// Block Hessian accumulator + projection quantizer/QAD helpers
// ---------------------------------------------------------------------------

const BlockHessian = struct {
    cols: usize,
    n_blk: usize,
    h_blocks: []f64,
    amax: []f32,
    sq_sum: []f64,
    n_rows: usize = 0,

    fn init(allocator: Allocator, cols: usize) !BlockHessian {
        const blk: usize = ROT_IN;
        if (cols == 0 or (cols % blk) != 0) return error.InvalidRotationTile;
        const n_blk = cols / blk;
        const h_blocks = try allocator.alloc(f64, n_blk * blk * blk);
        errdefer allocator.free(h_blocks);
        const amax = try allocator.alloc(f32, cols);
        errdefer allocator.free(amax);
        const sq_sum = try allocator.alloc(f64, cols);
        errdefer allocator.free(sq_sum);
        @memset(h_blocks, 0.0);
        @memset(amax, 0.0);
        @memset(sq_sum, 0.0);
        return .{ .cols = cols, .n_blk = n_blk, .h_blocks = h_blocks, .amax = amax, .sq_sum = sq_sum };
    }

    fn deinit(self: *BlockHessian, allocator: Allocator) void {
        allocator.free(self.h_blocks);
        allocator.free(self.amax);
        allocator.free(self.sq_sum);
        self.* = undefined;
    }

    fn accum(self: *BlockHessian, x: []const f32, rows: usize) void {
        if (rows == 0) return;
        g_engine.accumBlockHessian(x, rows, self.cols, ROT_IN, self.h_blocks, self.amax, self.sq_sum);
        self.n_rows += rows;
    }

    fn computeActRms(self: *const BlockHessian, allocator: Allocator) ![]f64 {
        const out = try allocator.alloc(f64, self.cols);
        const inv: f64 = if (self.n_rows > 0) 1.0 / @as(f64, @floatFromInt(self.n_rows)) else 0.0;
        for (0..self.cols) |i| out[i] = @sqrt(self.sq_sum[i] * inv);
        return out;
    }
};

const EncodedTensorOut = struct {
    prefix: []u8,
    blob: []align(64) u8,
    scale_mult: ?[]f32 = null,
    cid: u8,
    rows: usize,
    cols: usize,
    ptq_mse: f64 = 0.0,
    qad_mse: f64 = 0.0,
    qad_applied: bool = false,

    fn deinit(self: *EncodedTensorOut, allocator: Allocator) void {
        allocator.free(self.prefix);
        allocator.free(self.blob);
        if (self.scale_mult) |sm| allocator.free(sm);
        self.* = undefined;
    }
};

const QuantResult = struct {
    blob: []align(64) u8,
    w_q_f32: []f32,
    outliers: ?hi2_v7.OutlierStripOwned,
};

fn quantizeMatrixAndBuildBlob(
    allocator: Allocator,
    w_f32: []const f32,
    rows: usize,
    cols: usize,
    cid: u8,
    k_out: u16,
    pre_h: ?*const hi2_v7_quant.PreFactoredInHessian,
    h_blocks: ?[]const f64,
    act_rms: ?[]const f64,
    dead_thresh: f64,
    rcfg: RunConfig,
    allow_inner_threads: bool,
) !QuantResult {
    const use_gpu = (rcfg.trellis_batch_fn != null);
    const beam: u16 = if (rcfg.beam_width > 0)
        rcfg.beam_width
    else if (use_gpu)
        128
    else
        hi2_v7_quant.DEFAULT_BEAM_WIDTH;

    const opts = hi2_v7_quant.QuantizeOptionsV7{
        .cid = cid,
        .rot_in = ROT_IN,
        .rot_out = 1,
        .k_out = k_out,
        .pre_h_in = pre_h,
        .h_in_blocks = if (pre_h == null) h_blocks else null,
        .act_rms = if (pre_h == null) act_rms else null,
        .dead_neuron_rms_thresh = if (pre_h == null) dead_thresh else 0.0,
        .beam_width = beam,
        .damp = rcfg.damp,
        .scale_iters = rcfg.scale_iters,
        .scale_grid_init = false,
        .trellis_batch_fn = rcfg.trellis_batch_fn,
        .trellis_batch_ctx = rcfg.trellis_batch_ctx,
        .allow_inner_threads = allow_inner_threads,
    };

    var enc = try hi2_v7_quant.quantizeMatrixV7(allocator, opts, @intCast(rows), @intCast(cols), w_f32);
    defer enc.deinit(allocator);

    const blob = try g_engine.buildHi2V7BlobBytes(allocator, enc);
    errdefer allocator.free(blob);

    const w_q_f64 = try hi2_v7_quant.dequantizeMatrixV7(allocator, enc);
    defer allocator.free(w_q_f64);
    const w_q_f32 = try allocator.alloc(f32, rows * cols);
    errdefer allocator.free(w_q_f32);
    for (w_q_f64, w_q_f32) |v, *o| o.* = @floatCast(v);

    var outliers = try g_engine.cloneOutlierStrip(allocator, enc.outliers);
    errdefer if (outliers) |*o| o.deinit(allocator);

    return .{ .blob = blob, .w_q_f32 = w_q_f32, .outliers = outliers };
}

fn replaceDenseLinearWeight(dl: *m5_layer.DenseLinear, new_w: []f32) void {
    const alloc = dl.allocator;
    const rows = dl.rows;
    const cols = dl.cols;
    dl.deinit();
    dl.* = m5_layer.DenseLinear.initRaw(alloc, rows, cols, new_w);
}

/// Quantizes a `plain8` (`cid=23`) projection in place on `layer_dl` and appends
/// its `HI2BLOB7` record to `out_list`.
fn quantizePlain8InPlace(
    allocator: Allocator,
    prefix: []const u8,
    dl: *m5_layer.DenseLinear,
    hess: ?*const BlockHessian,
    rcfg: RunConfig,
    out_list: *std.ArrayList(EncodedTensorOut),
) !void {
    const h_blocks: ?[]const f64 = if (hess) |h| (if (h.n_rows > 0) h.h_blocks else null) else null;
    const qr = try quantizeMatrixAndBuildBlob(
        allocator,
        dl.weight,
        dl.rows,
        dl.cols,
        m5_cfg.CID_PLAIN8,
        0,
        null,
        h_blocks,
        null,
        0.0,
        rcfg,
        true,
    );
    var outliers = qr.outliers;
    if (outliers) |*o| o.deinit(allocator);
    replaceDenseLinearWeight(dl, qr.w_q_f32);
    try out_list.append(allocator, .{
        .prefix = try allocator.dupe(u8, prefix),
        .blob = qr.blob,
        .cid = m5_cfg.CID_PLAIN8,
        .rows = dl.rows,
        .cols = dl.cols,
    });
}

fn writeLayerShardAtomic(
    allocator: Allocator,
    io: std.Io,
    out_dir: []const u8,
    block_idx: usize,
    entries: []const EncodedTensorOut,
) !u64 {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var fields = std.ArrayList(sw.Field).empty;
    var total_bytes: u64 = 0;

    for (entries) |e| {
        const blob_name = try std.fmt.allocPrint(arena, "{s}.hi2v7blob", .{e.prefix});
        const sh_blob = try arena.dupe(usize, &.{e.blob.len});
        try fields.append(arena, .{
            .name = blob_name,
            .dtype = "U8",
            .shape = sh_blob,
            .data = e.blob,
        });
        total_bytes += e.blob.len;

        if (e.qad_applied) {
            if (e.scale_mult) |sm| {
                const sm_name = try std.fmt.allocPrint(arena, "{s}.hi2v7_scale_mult", .{e.prefix});
                const sh_sm = try arena.dupe(usize, &.{sm.len});
                try fields.append(arena, .{
                    .name = sm_name,
                    .dtype = "F32",
                    .shape = sh_sm,
                    .data = std.mem.sliceAsBytes(sm),
                });
                total_bytes += sm.len * @sizeOf(f32);
            }
        }
    }

    const final_path = try std.fmt.allocPrint(allocator, "{s}/layer_{d:0>2}.safetensors", .{ out_dir, block_idx });
    defer allocator.free(final_path);
    const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{final_path});
    defer allocator.free(tmp_path);
    try sw.write(allocator, io, tmp_path, fields.items);
    try renameFlex(io, tmp_path, final_path);
    return total_bytes;
}

/// Scans all `*.safetensors` shards in `out_dir` (header-only) and writes a
/// HuggingFace-compatible `model.safetensors.index.json`.
pub fn writeSafetensorsIndex(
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
        try shard_names.append(allocator, try allocator.dupe(u8, entry.name));
    }
    std.mem.sort([]u8, shard_names.items, {}, struct {
        fn lt(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);

    var total_size: u64 = 0;
    var entries = std.ArrayList(struct { key: []u8, shard: []const u8 }).empty;
    defer {
        for (entries.items) |e| allocator.free(e.key);
        entries.deinit(allocator);
    }

    for (shard_names.items) |sname| {
        const spath = try std.fs.path.join(allocator, &.{ out_dir, sname });
        defer allocator.free(spath);
        var s_reader = try shards.SourceReader.open(allocator, io, spath, .{});
        defer s_reader.deinit();
        for (s_reader.names()) |tname| {
            const f = s_reader.getField(tname) orelse continue;
            total_size += f.data_len;
            try entries.append(allocator, .{ .key = try allocator.dupe(u8, tname), .shard = sname });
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
    for (entries.items) |e| {
        try jw.objectField(e.key);
        try jw.write(e.shard);
    }
    try jw.endObject();
    try jw.endObject();

    const idx_path = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors.index.json" });
    defer allocator.free(idx_path);
    const f = try createFileFlex(io, idx_path);
    defer f.close(io);
    try f.writeStreamingAll(io, out.written());
    return entries.items.len;
}

// ---------------------------------------------------------------------------
// Per-block progress / resume state
// ---------------------------------------------------------------------------

const BlockSummary = struct {
    block_index: usize,
    src_layer_index: usize,
    attn_kind: []const u8,
    ffn_kind: []const u8,
    blob_bytes: u64 = 0,
    routed_mean_bpw: f64 = 0.0,
    n_plain8_experts: usize = 0,
    n_cid2_experts: usize = 0,
    n_qad_applied: usize = 0,
    mean_ptq_mse: f64 = 0.0,
    mean_qad_mse: f64 = 0.0,
    elapsed_s: f64 = 0.0,
};

const ProgressState = struct {
    completed_blocks: usize = 0,
    active_store_idx: u8 = 0, // 0 => store_a, 1 => store_b
};

fn saveProgressAtomic(io: std.Io, allocator: Allocator, path: []const u8, st: ProgressState) !void {
    const tmp = try std.fmt.allocPrint(allocator, "{s}.tmp", .{path});
    defer allocator.free(tmp);
    var buf: [256]u8 = undefined;
    const text = try std.fmt.bufPrint(
        &buf,
        "{{\"schema\":\"qad_mistral5_v7_progress_v1\",\"completed_blocks\":{d},\"active_store_idx\":{d}}}\n",
        .{ st.completed_blocks, st.active_store_idx },
    );
    const f = try createFileFlex(io, tmp);
    defer f.close(io);
    try f.writeStreamingAll(io, text);
    try renameFlex(io, tmp, path);
}

fn loadProgress(io: std.Io, allocator: Allocator, path: []const u8) !ProgressState {
    const bytes = try readFileLimited(io, allocator, path, 64 * 1024);
    defer allocator.free(bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const o = parsed.value.object;
    return .{
        .completed_blocks = @intCast(o.get("completed_blocks").?.integer),
        .active_store_idx = @intCast(o.get("active_store_idx").?.integer),
    };
}

// ---------------------------------------------------------------------------
// Expert CSR & per-expert row-scale QAD helper
// ---------------------------------------------------------------------------

fn runExpertQadFromBatch(
    allocator: Allocator,
    x_tr: []const f32,
    x_va: []const f32,
    w_ref: []const f32,
    w_q: []f32,
    outliers: ?hi2_v7.OutlierStrip,
    rows: usize,
    cols: usize,
    rcfg: RunConfig,
) !struct { mult: ?[]f32, ptq_mse: f64, best_mse: f64, applied: bool } {
    const n_tr = x_tr.len / cols;
    const n_va = x_va.len / cols;
    if (n_tr == 0 or rcfg.steps == 0) {
        return .{ .mult = null, .ptq_mse = 0.0, .best_mse = 0.0, .applied = false };
    }

    var stats = try g_engine.RowScaleStats.init(allocator, rows);
    defer stats.deinit(allocator);

    const chunk: usize = 1024;
    const y_q = try allocator.alloc(f32, @min(chunk, @max(n_tr, n_va)) * rows);
    defer allocator.free(y_q);
    const y_ref = try allocator.alloc(f32, y_q.len);
    defer allocator.free(y_ref);

    var off: usize = 0;
    while (off < n_tr) {
        const take = @min(chunk, n_tr - off);
        const xs = x_tr[off * cols ..][0 .. take * cols];
        const yqs = y_q[0 .. take * rows];
        const yrs = y_ref[0 .. take * rows];
        gemmNtF32Fast(xs, w_q, yqs, take, cols, rows);
        gemmNtF32Fast(xs, w_ref, yrs, take, cols, rows);
        g_engine.subtractOutlierStripDot(xs, take, rows, cols, outliers, yqs, yrs);
        stats.accumulateTrain(yqs, yrs, take);
        off += take;
    }

    off = 0;
    while (off < n_va) {
        const take = @min(chunk, n_va - off);
        const xs = x_va[off * cols ..][0 .. take * cols];
        const yqs = y_q[0 .. take * rows];
        const yrs = y_ref[0 .. take * rows];
        gemmNtF32Fast(xs, w_q, yqs, take, cols, rows);
        gemmNtF32Fast(xs, w_ref, yrs, take, cols, rows);
        g_engine.subtractOutlierStripDot(xs, take, rows, cols, outliers, yqs, yrs);
        stats.accumulateVal(yqs, yrs, take);
        off += take;
    }

    // If no validation tokens hit this expert, fall back to train MSE for keep-best guard.
    if (stats.n_va == 0) {
        @memcpy(stats.a_va, stats.a_tr);
        @memcpy(stats.b_va, stats.b_tr);
        @memcpy(stats.c_va, stats.c_tr);
        stats.n_va = stats.n_tr;
    }

    const res = try g_engine.tuneRowScaleMultFromStats(
        allocator,
        &stats,
        rcfg.steps,
        rcfg.lr,
        rcfg.l2_reg,
        rcfg.eval_every,
    );
    if (res.applied) {
        g_engine.applyScaleMultToWeight(w_q, rows, cols, res.mult, outliers);
        return .{ .mult = res.mult, .ptq_mse = res.ptq_mse, .best_mse = res.best_val_mse, .applied = true };
    }
    allocator.free(res.mult);
    return .{ .mult = null, .ptq_mse = res.ptq_mse, .best_mse = res.best_val_mse, .applied = false };
}

fn runExpertW2QadWithTeacherRef(
    allocator: Allocator,
    act_q_tr: []const f32,
    act_ref_tr: []const f32,
    act_q_va: []const f32,
    act_ref_va: []const f32,
    w2_ref: []const f32,
    w2_q: []f32,
    rows: usize,
    cols: usize,
    rcfg: RunConfig,
) !struct { mult: ?[]f32, ptq_mse: f64, best_mse: f64, applied: bool } {
    const n_tr = act_q_tr.len / cols;
    const n_va = act_q_va.len / cols;
    if (n_tr == 0 or rcfg.steps == 0) {
        return .{ .mult = null, .ptq_mse = 0.0, .best_mse = 0.0, .applied = false };
    }

    var stats = try g_engine.RowScaleStats.init(allocator, rows);
    defer stats.deinit(allocator);

    const chunk: usize = 1024;
    const y_q = try allocator.alloc(f32, @min(chunk, @max(n_tr, n_va)) * rows);
    defer allocator.free(y_q);
    const y_ref = try allocator.alloc(f32, y_q.len);
    defer allocator.free(y_ref);

    var off: usize = 0;
    while (off < n_tr) {
        const take = @min(chunk, n_tr - off);
        gemmNtF32Fast(act_q_tr[off * cols ..][0 .. take * cols], w2_q, y_q[0 .. take * rows], take, cols, rows);
        gemmNtF32Fast(act_ref_tr[off * cols ..][0 .. take * cols], w2_ref, y_ref[0 .. take * rows], take, cols, rows);
        stats.accumulateTrain(y_q[0 .. take * rows], y_ref[0 .. take * rows], take);
        off += take;
    }
    off = 0;
    while (off < n_va) {
        const take = @min(chunk, n_va - off);
        gemmNtF32Fast(act_q_va[off * cols ..][0 .. take * cols], w2_q, y_q[0 .. take * rows], take, cols, rows);
        gemmNtF32Fast(act_ref_va[off * cols ..][0 .. take * cols], w2_ref, y_ref[0 .. take * rows], take, cols, rows);
        stats.accumulateVal(y_q[0 .. take * rows], y_ref[0 .. take * rows], take);
        off += take;
    }
    if (stats.n_va == 0) {
        @memcpy(stats.a_va, stats.a_tr);
        @memcpy(stats.b_va, stats.b_tr);
        @memcpy(stats.c_va, stats.c_tr);
        stats.n_va = stats.n_tr;
    }

    const res = try g_engine.tuneRowScaleMultFromStats(
        allocator,
        &stats,
        rcfg.steps,
        rcfg.lr,
        rcfg.l2_reg,
        rcfg.eval_every,
    );
    if (res.applied) {
        g_engine.applyScaleMultToWeight(w2_q, rows, cols, res.mult, null);
        return .{ .mult = res.mult, .ptq_mse = res.ptq_mse, .best_mse = res.best_val_mse, .applied = true };
    }
    allocator.free(res.mult);
    return .{ .mult = null, .ptq_mse = res.ptq_mse, .best_mse = res.best_val_mse, .applied = false };
}

// ---------------------------------------------------------------------------
// Main 44-block HI2 v7.0 3.75 bpw pipeline
// ---------------------------------------------------------------------------

pub fn runMistral5V7Pipeline(
    allocator: Allocator,
    io: std.Io,
    model_dir: []const u8,
    corpus_path: []const u8,
    out_dir: []const u8,
    scratch_dir_opt: ?[]const u8,
    manifest_sha: []const u8,
    report_path_opt: ?[]const u8,
    cfg: *const m5_cfg.Config,
    rcfg: RunConfig,
) !void {
    if (rcfg.final_kl) {
        std.debug.print("qad-mistral5-v7: WARNING --final-kl is opt-in and not wired in HI2 v7.0 3.75 bpw (keeping final_kl_enabled=false)\n", .{});
    }
    if (m5_cfg.ladderContainsCid2(&m5_cfg.LADDER_375_V7)) return error.ForbiddenCid2;

    const t_total_0 = std.Io.Timestamp.now(io, .awake);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const scratch_dir = if (scratch_dir_opt) |sd|
        try allocator.dupe(u8, sd)
    else
        try std.fs.path.join(allocator, &.{ out_dir, ".scratch" });
    defer allocator.free(scratch_dir);
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);

    // 1. Load tekken.json & balanced 15-domain real-text windows.
    var tok = tok_mod.BpeTokenizer.loadAutoFromDirIo(allocator, io, model_dir) catch |err| switch (err) {
        error.FileNotFound => return error.MissingTokenizer,
        else => return err,
    };
    defer tok.deinit();

    const n_train = rcfg.train_seqs;
    const n_eval = rcfg.eval_seqs;
    const seq_len = rcfg.seq_len;
    const total_seqs = n_train + n_eval;
    std.debug.print(
        "qad-mistral5-v7: loading 15-domain real corpus (train={d}x{d}={d} tok, eval={d}x{d}={d} tok, final_kl=OFF, zero_cid2=true)...\n",
        .{ n_train, seq_len, n_train * seq_len, n_eval, seq_len, n_eval * seq_len },
    );
    var splits = try loadRealDomainSplits(
        allocator,
        io,
        corpus_path,
        manifest_sha,
        &tok,
        n_train,
        n_eval,
        seq_len,
        rcfg.enforce_token_floor,
    );
    defer splits.deinit();

    // 2. Open source model & embed table.
    const quant_meta = m5_model.QuantMeta{ .rot_in = ROT_IN, .rot_out = 1 };
    var teacher = try m5_model.TeacherSource.init(allocator, io, model_dir, cfg, quant_meta);
    defer teacher.deinit();

    const n_blocks_total = cfg.blockCount();
    const n_blocks_run = if (rcfg.max_layers > 0 and rcfg.max_layers < n_blocks_total)
        rcfg.max_layers
    else
        n_blocks_total;

    // 3. Preserve vision, mtp, tok_embeddings, static params byte-exact + SHA-256 manifest.
    const preserved_path = try std.fs.path.join(allocator, &.{ out_dir, "preserved.safetensors" });
    defer allocator.free(preserved_path);
    const manifest_path = try std.fs.path.join(allocator, &.{ out_dir, MANIFEST_FILENAME });
    defer allocator.free(manifest_path);

    var comp_counts = countCompanions(&teacher.reader);
    if (!rcfg.resume_run or !fileExists(io, preserved_path) or !fileExists(io, manifest_path)) {
        const t_p0 = std.Io.Timestamp.now(io, .awake);
        std.debug.print("qad-mistral5-v7: preserving vision/mtp/embed/static byte-exact ({d:.2} GiB)...\n", .{
            @as(f64, @floatFromInt(comp_counts.total_preserved_bytes)) / (1024.0 * 1024.0 * 1024.0),
        });
        comp_counts = try preserveCompanionsAndWriteManifest(allocator, io, &teacher.reader, out_dir);
        const t_p1 = std.Io.Timestamp.now(io, .awake);
        std.debug.print(
            "qad-mistral5-v7: preserved vision={d} mtp={d} embed={d} static={d} ({d:.1}s)\n",
            .{
                comp_counts.vision_tensors,
                comp_counts.mtp_tensors,
                comp_counts.embed_tensors,
                comp_counts.static_tensors,
                @as(f64, @floatFromInt(t_p0.durationTo(t_p1).toNanoseconds())) / 1e9,
            },
        );
    }

    for ([_][]const u8{ "tekken.json", "params.json" }) |fname| {
        const src_f = try std.fs.path.join(allocator, &.{ model_dir, fname });
        defer allocator.free(src_f);
        const dst_f = try std.fs.path.join(allocator, &.{ out_dir, fname });
        defer allocator.free(dst_f);
        if (fileExists(io, src_f) and !fileExists(io, dst_f)) {
            try copyFileVerbatim(io, src_f, dst_f);
        }
    }

    // 4. Initialize ping-pong BF16 disk stores (`store_a`, `store_b`).
    const store_a_path = try std.fs.path.join(allocator, &.{ scratch_dir, "stream_a.bf16" });
    defer allocator.free(store_a_path);
    const store_b_path = try std.fs.path.join(allocator, &.{ scratch_dir, "stream_b.bf16" });
    defer allocator.free(store_b_path);
    const progress_path = try std.fs.path.join(allocator, &.{ scratch_dir, "qad_v7_progress.json" });
    defer allocator.free(progress_path);

    const wide_dim = cfg.wideDim();
    var progress = ProgressState{};
    if (rcfg.resume_run and fileExists(io, progress_path) and fileExists(io, store_a_path) and fileExists(io, store_b_path)) {
        progress = try loadProgress(io, allocator, progress_path);
        std.debug.print("qad-mistral5-v7: resuming from block {d}/{d} (active_store={d})\n", .{
            progress.completed_blocks,
            n_blocks_run,
            progress.active_store_idx,
        });
    }

    var store_a = if (progress.completed_blocks > 0)
        try m5_model.CalibStore.openFileExisting(allocator, io, store_a_path, total_seqs, seq_len, wide_dim, .bf16)
    else
        try m5_model.CalibStore.initFile(allocator, io, store_a_path, total_seqs, seq_len, wide_dim, .bf16);
    defer store_a.deinit();
    var store_b = if (progress.completed_blocks > 0)
        try m5_model.CalibStore.openFileExisting(allocator, io, store_b_path, total_seqs, seq_len, wide_dim, .bf16)
    else
        try m5_model.CalibStore.initFile(allocator, io, store_b_path, total_seqs, seq_len, wide_dim, .bf16);
    defer store_b.deinit();

    if (progress.completed_blocks == 0) {
        std.debug.print("qad-mistral5-v7: populating initial BF16 stream store ({d:.2} GiB)...\n", .{
            @as(f64, @floatFromInt(try m5_model.CalibStore.totalBytesFor(total_seqs, seq_len, wide_dim, .bf16))) / (1024.0 * 1024.0 * 1024.0),
        });
        try teacher.populateInitialStreams(allocator, splits.all_tokens, seq_len, &store_a);
        try saveProgressAtomic(io, allocator, progress_path, progress);
    }

    // Global codec histogram across all routed experts.
    var codec_hist: [64]u64 = @splat(0);
    var total_expert_count: u64 = 0;
    var total_expert_bpw_sum: f64 = 0.0;
    var total_plain8_count: u64 = 0;
    var total_blob_bytes: u64 = 0;

    var summaries = std.ArrayList(BlockSummary).empty;
    defer summaries.deinit(allocator);

    const batch_size = rcfg.batch;
    const batch_buf = try allocator.alloc(f32, batch_size * seq_len * wide_dim);
    defer allocator.free(batch_buf);

    // 5. Block-by-block PTQ + QAD + quantized forward propagation.
    var b: usize = progress.completed_blocks;
    while (b < n_blocks_run) : (b += 1) {
        const t_b0 = std.Io.Timestamp.now(io, .awake);
        const blk = cfg.blocks[b];
        const L = blk.src_layer_index;
        const cur_store: *m5_model.CalibStore = if (progress.active_store_idx == 0) &store_a else &store_b;
        const next_store: *m5_model.CalibStore = if (progress.active_store_idx == 0) &store_b else &store_a;

        std.debug.print(
            "qad-mistral5-v7: [block {d:0>2}/{d} src=layers.{d} attn={s} ffn={s}] loading...\n",
            .{ b, n_blocks_run, L, @tagName(blk.attn_kind), @tagName(blk.ffn_kind) },
        );
        var tl = try teacher.loadTeacherLayer(allocator, b);
        defer tl.deinit();
        const lc = tl.cfg;

        var out_entries = std.ArrayList(EncodedTensorOut).empty;
        defer {
            for (out_entries.items) |*e| e.deinit(allocator);
            out_entries.deinit(allocator);
        }

        // Per-projection Hessians (allocated only for projections present in this block).
        var h_attn_in = if (lc.attn_kind != .none) try BlockHessian.init(allocator, lc.dim) else null;
        defer if (h_attn_in) |*h| h.deinit(allocator);
        var h_gdp_o = if (lc.attn_kind == .gdp) try BlockHessian.init(allocator, lc.gdpVoDim()) else null;
        defer if (h_gdp_o) |*h| h.deinit(allocator);
        var h_dsa_o = if (lc.attn_kind == .dsa) try BlockHessian.init(allocator, lc.dsaQDim()) else null;
        defer if (h_dsa_o) |*h| h.deinit(allocator);
        var h_ffn_in = if (lc.ffn_kind != .none) try BlockHessian.init(allocator, lc.dim) else null;
        defer if (h_ffn_in) |*h| h.deinit(allocator);
        var h_dense_w2 = if (lc.ffn_kind == .dense) try BlockHessian.init(allocator, lc.hidden_dim) else null;
        defer if (h_dense_w2) |*h| h.deinit(allocator);
        var h_shared_w2 = if (lc.ffn_kind == .shortcut_moe) try BlockHessian.init(allocator, lc.shared_hidden_dim) else null;
        defer if (h_shared_w2) |*h| h.deinit(allocator);
        var h_shortcut_in = if (lc.ffn_kind == .shortcut_moe) try BlockHessian.init(allocator, lc.dim) else null;
        defer if (h_shortcut_in) |*h| h.deinit(allocator);
        var h_routed_up = if (lc.ffn_kind == .shortcut_moe) try BlockHessian.init(allocator, lc.expert_latent_dim) else null;
        defer if (h_routed_up) |*h| h.deinit(allocator);
        var h_exp_w1 = if (lc.ffn_kind == .shortcut_moe) try BlockHessian.init(allocator, lc.expert_latent_dim) else null;
        defer if (h_exp_w1) |*h| h.deinit(allocator);

        // Routed MoE cached inputs (down_out + router ids/wts) for fast zero-reload per-expert pass.
        const total_toks = total_seqs * seq_len;
        var down_out_all: ?[]f32 = null;
        defer if (down_out_all) |s| allocator.free(s);
        var route_ids_all: ?[]u16 = null;
        defer if (route_ids_all) |s| allocator.free(s);
        var route_wts_all: ?[]f32 = null;
        defer if (route_wts_all) |s| allocator.free(s);
        var expert_energy: ?[]f64 = null;
        defer if (expert_energy) |s| allocator.free(s);
        var expert_rw_sum: ?[]f64 = null;
        defer if (expert_rw_sum) |s| allocator.free(s);

        if (lc.ffn_kind == .shortcut_moe) {
            down_out_all = try allocator.alloc(f32, total_toks * lc.expert_latent_dim);
            route_ids_all = try allocator.alloc(u16, total_toks * lc.top_k);
            route_wts_all = try allocator.alloc(f32, total_toks * lc.top_k);
            expert_energy = try allocator.alloc(f64, lc.num_experts);
            expert_rw_sum = try allocator.alloc(f64, lc.num_experts);
            @memset(expert_energy.?, 0.0);
            @memset(expert_rw_sum.?, 0.0);
        }

        // Pass 1: single streaming pass over `cur_store` to collect Hessians & MoE routing.
        var seq_off: usize = 0;
        while (seq_off < total_seqs) {
            const take_s = @min(batch_size, total_seqs - seq_off);
            const is_train_batch = (seq_off < n_train);
            const train_seqs_in_batch = if (is_train_batch) @min(take_s, n_train - seq_off) else 0;
            const n_tok_b = take_s * seq_len;
            const n_tok_tr = train_seqs_in_batch * seq_len;

            for (0..take_s) |bi| {
                try cur_store.readSeqInto(seq_off + bi, batch_buf[bi * seq_len * wide_dim ..][0 .. seq_len * wide_dim]);
            }
            const streams_in = batch_buf[0 .. n_tok_b * wide_dim];
            var cur_streams = try allocator.dupe(f32, streams_in);
            defer allocator.free(cur_streams);

            var shortcut_in_owned: ?[]f32 = null;
            defer if (shortcut_in_owned) |s| allocator.free(s);
            if (lc.ffn_kind == .shortcut_moe) {
                const sr_out = try m5_ops.wideResidualReadForwardNoGrad(allocator, streams_in, tl.shortcut_read_logit, n_tok_b, lc.num_residuals, lc.dim);
                defer allocator.free(sr_out);
                var sn = try m5_ops.rmsNormForward(allocator, sr_out, tl.shortcut_pre_norm_w, n_tok_b, lc.dim, lc.norm_eps);
                defer sn.deinit();
                shortcut_in_owned = try allocator.dupe(f32, sn.out);
                if (n_tok_tr > 0) h_shortcut_in.?.accum(sn.out[0 .. n_tok_tr * lc.dim], n_tok_tr);
            }

            if (lc.attn_kind != .none) {
                const ar_out = try m5_ops.wideResidualReadForwardNoGrad(allocator, cur_streams, tl.attn_read_logit, n_tok_b, lc.num_residuals, lc.dim);
                defer allocator.free(ar_out);
                var an = try m5_ops.rmsNormForward(allocator, ar_out, tl.attn_norm_w, n_tok_b, lc.dim, lc.norm_eps);
                defer an.deinit();
                if (n_tok_tr > 0) h_attn_in.?.accum(an.out[0 .. n_tok_tr * lc.dim], n_tok_tr);

                const attn_out: []f32 = switch (lc.attn_kind) {
                    .gdp => blk_g: {
                        const q_proj = try tl.gdp_wq.?.forwardLogical(allocator, an.out, n_tok_b, lc.dim);
                        defer allocator.free(q_proj);
                        const k_proj = try tl.gdp_wk.?.forwardLogical(allocator, an.out, n_tok_b, lc.dim);
                        defer allocator.free(k_proj);
                        const v_proj = try tl.gdp_wv.?.forwardLogical(allocator, an.out, n_tok_b, lc.dim);
                        defer allocator.free(v_proj);
                        const g_proj = try tl.gdp_wo_gate.?.forwardLogical(allocator, an.out, n_tok_b, lc.dim);
                        defer allocator.free(g_proj);
                        const a_raw = try allocator.alloc(f32, n_tok_b * lc.gdp_n_v_heads);
                        defer allocator.free(a_raw);
                        m5_layer.denseLinearNoAlloc(an.out, tl.gdp_w_decay, a_raw, n_tok_b, lc.dim, lc.gdp_n_v_heads);
                        const b_raw = try allocator.alloc(f32, n_tok_b * lc.gdp_n_v_heads * lc.gdp_num_householder);
                        defer allocator.free(b_raw);
                        m5_layer.denseLinearNoAlloc(an.out, tl.gdp_w_beta, b_raw, n_tok_b, lc.dim, lc.gdp_n_v_heads * lc.gdp_num_householder);
                        const gdp_out = try m5_layer.runGdpBatch(
                            lc,
                            allocator,
                            q_proj,
                            k_proj,
                            v_proj,
                            g_proj,
                            a_raw,
                            b_raw,
                            tl.gdp_q_conv1d,
                            tl.gdp_k_conv1d,
                            tl.gdp_v_conv1d,
                            tl.gdp_a_log,
                            tl.gdp_dt_bias,
                            tl.gdp_o_norm_w,
                            take_s,
                            seq_len,
                        );
                        defer allocator.free(gdp_out);
                        if (n_tok_tr > 0) h_gdp_o.?.accum(gdp_out[0 .. n_tok_tr * lc.gdpVoDim()], n_tok_tr);
                        break :blk_g try tl.gdp_wo.?.forwardLogical(allocator, gdp_out, n_tok_b, lc.gdpVoDim());
                    },
                    .dsa => blk_d: {
                        const q_proj = try tl.dsa_wq.?.forwardLogical(allocator, an.out, n_tok_b, lc.dim);
                        defer allocator.free(q_proj);
                        const k_proj = try tl.dsa_wk.?.forwardLogical(allocator, an.out, n_tok_b, lc.dim);
                        defer allocator.free(k_proj);
                        const v_proj = try tl.dsa_wv.?.forwardLogical(allocator, an.out, n_tok_b, lc.dim);
                        defer allocator.free(v_proj);

                        var idx_q_buf: ?[]f32 = null;
                        defer if (idx_q_buf) |s| allocator.free(s);
                        var idx_k_ln: ?m5_ops.LayerNormForward = null;
                        defer if (idx_k_ln) |*x| x.deinit();
                        var idx_w_buf: ?[]f32 = null;
                        defer if (idx_w_buf) |s| allocator.free(s);
                        if (seq_len > lc.dsa_idx_topk) {
                            var qin_ln = try m5_ops.layerNormForward(allocator, an.out, tl.dsa_idx_q_input_norm_w, tl.dsa_idx_q_input_norm_b, n_tok_b, lc.dim, lc.dsa_idx_norm_eps);
                            defer qin_ln.deinit();
                            idx_q_buf = try tl.dsa_idx_wq_b.?.forwardLogical(allocator, qin_ln.out, n_tok_b, lc.dim);
                            const idx_k_raw = try tl.dsa_idx_wk.?.forwardLogical(allocator, an.out, n_tok_b, lc.dim);
                            defer allocator.free(idx_k_raw);
                            idx_k_ln = try m5_ops.layerNormForward(allocator, idx_k_raw, tl.dsa_idx_k_norm_w, tl.dsa_idx_k_norm_b, n_tok_b, lc.dsa_idx_head_dim, lc.dsa_idx_norm_eps);
                            const iw = try allocator.alloc(f32, n_tok_b * lc.dsa_idx_n_heads);
                            m5_layer.denseLinearNoAlloc(an.out, tl.dsa_idx_weights_proj, iw, n_tok_b, lc.dim, lc.dsa_idx_n_heads);
                            idx_w_buf = iw;
                        }
                        const mqa_out = try m5_layer.runDsaBatch(
                            lc,
                            allocator,
                            q_proj,
                            k_proj,
                            v_proj,
                            idx_q_buf,
                            if (idx_k_ln) |*kl| kl.out else null,
                            idx_w_buf,
                            take_s,
                            seq_len,
                        );
                        defer allocator.free(mqa_out);
                        if (n_tok_tr > 0) h_dsa_o.?.accum(mqa_out[0 .. n_tok_tr * lc.dsaQDim()], n_tok_tr);
                        break :blk_d try tl.dsa_wo.?.forwardLogical(allocator, mqa_out, n_tok_b, lc.dsaQDim());
                    },
                    .none => unreachable,
                };
                defer allocator.free(attn_out);

                if (lc.ffn_kind != .none) {
                    const next_s = try m5_ops.wideResidualWriteForwardNoGrad(allocator, cur_streams, attn_out, tl.attn_write_logit, tl.attn_retention_logit, n_tok_b, lc.num_residuals, lc.dim, lc.max_forget);
                    allocator.free(cur_streams);
                    cur_streams = next_s;
                }
            }

            if (lc.ffn_kind != .none and n_tok_tr > 0) {
                const fr_out = try m5_ops.wideResidualReadForwardNoGrad(allocator, cur_streams, tl.ffn_read_logit, n_tok_tr, lc.num_residuals, lc.dim);
                defer allocator.free(fr_out);
                var fn_res = try m5_ops.rmsNormForward(allocator, fr_out, tl.ffn_norm_w, n_tok_tr, lc.dim, lc.norm_eps);
                defer fn_res.deinit();
                h_ffn_in.?.accum(fn_res.out, n_tok_tr);
                switch (lc.ffn_kind) {
                    .dense => {
                        const h1 = try tl.dense_w1.?.forwardLogical(allocator, fn_res.out, n_tok_tr, lc.dim);
                        defer allocator.free(h1);
                        const act = try m5_ops.clampedRelu2ForwardNoGrad(allocator, h1, lc.clamp_scale);
                        defer allocator.free(act);
                        h_dense_w2.?.accum(act, n_tok_tr);
                    },
                    .shortcut_moe => {
                        const s1 = try tl.shared_w1.?.forwardLogical(allocator, fn_res.out, n_tok_tr, lc.dim);
                        defer allocator.free(s1);
                        const sact = try m5_ops.clampedRelu2ForwardNoGrad(allocator, s1, lc.clamp_scale);
                        defer allocator.free(sact);
                        h_shared_w2.?.accum(sact, n_tok_tr);
                    },
                    .none => unreachable,
                }
            }

            if (lc.ffn_kind == .shortcut_moe) {
                const shortcut_in = shortcut_in_owned.?;
                const r_logits = try allocator.alloc(f32, n_tok_b * lc.num_experts);
                defer allocator.free(r_logits);
                m5_layer.denseLinearNoAlloc(shortcut_in, tl.router_gate_w, r_logits, n_tok_b, lc.dim, lc.num_experts);
                var route_f = try m5_ops.sigmoidTopkRouteForward(allocator, r_logits, tl.router_biases, n_tok_b, lc.num_experts, lc.top_k, lc.routed_scale);
                defer route_f.deinit();

                const down_out = try tl.routed_down_proj.?.forwardLogical(allocator, shortcut_in, n_tok_b, lc.dim);
                defer allocator.free(down_out);

                const tok_base = seq_off * seq_len;
                @memcpy(down_out_all.?[tok_base * lc.expert_latent_dim ..][0 .. n_tok_b * lc.expert_latent_dim], down_out);
                for (route_f.ids, 0..) |id, i| {
                    route_ids_all.?[tok_base * lc.top_k + i] = @intCast(id);
                }
                @memcpy(route_wts_all.?[tok_base * lc.top_k ..][0 .. n_tok_b * lc.top_k], route_f.weights);

                if (n_tok_tr > 0) {
                    h_exp_w1.?.accum(down_out[0 .. n_tok_tr * lc.expert_latent_dim], n_tok_tr);
                    for (0..n_tok_tr) |ti| {
                        const dx = down_out[ti * lc.expert_latent_dim ..][0..lc.expert_latent_dim];
                        var x_sq: f64 = 0.0;
                        for (dx) |v| x_sq += @as(f64, v) * @as(f64, v);
                        for (0..lc.top_k) |ki| {
                            const eid = route_f.ids[ti * lc.top_k + ki];
                            const wt: f64 = route_f.weights[ti * lc.top_k + ki];
                            expert_energy.?[eid] += wt * wt * x_sq;
                            expert_rw_sum.?[eid] += @abs(wt);
                        }
                    }
                }
            }

            seq_off += take_s;
        }

        const t_p1 = std.Io.Timestamp.now(io, .awake);

        // Step B: Quantize all plain8 projections (`attn`, `dense`, `shared_experts`, `routed_proj`).
        var nbuf: [192]u8 = undefined;
        switch (lc.attn_kind) {
            .gdp => {
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wq", .{L}), &tl.gdp_wq.?, if (h_attn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wk", .{L}), &tl.gdp_wk.?, if (h_attn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wv", .{L}), &tl.gdp_wv.?, if (h_attn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo_gate", .{L}), &tl.gdp_wo_gate.?, if (h_attn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo", .{L}), &tl.gdp_wo.?, if (h_gdp_o) |*h| h else null, rcfg, &out_entries);
                total_plain8_count += 5;
            },
            .dsa => {
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wq", .{L}), &tl.dsa_wq.?, if (h_attn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wk", .{L}), &tl.dsa_wk.?, if (h_attn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wv", .{L}), &tl.dsa_wv.?, if (h_attn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo", .{L}), &tl.dsa_wo.?, if (h_dsa_o) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.wq_b", .{L}), &tl.dsa_idx_wq_b.?, if (h_attn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.wk", .{L}), &tl.dsa_idx_wk.?, if (h_attn_in) |*h| h else null, rcfg, &out_entries);
                total_plain8_count += 6;
            },
            .none => {},
        }
        switch (lc.ffn_kind) {
            .dense => {
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.ffn.w1", .{L}), &tl.dense_w1.?, if (h_ffn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.ffn.w2", .{L}), &tl.dense_w2.?, if (h_dense_w2) |*h| h else null, rcfg, &out_entries);
                total_plain8_count += 2;
            },
            .shortcut_moe => {
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.shared_experts.w1", .{L}), &tl.shared_w1.?, if (h_ffn_in) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.shared_experts.w2", .{L}), &tl.shared_w2.?, if (h_shared_w2) |*h| h else null, rcfg, &out_entries);
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_down_proj", .{L}), &tl.routed_down_proj.?, if (h_shortcut_in) |*h| h else null, rcfg, &out_entries);
                // Keep routed_up_proj unscaled until after expert outputs are accumulated? Its input Hessian is well-conditioned in plain8.
                try quantizePlain8InPlace(allocator, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_up_proj", .{L}), &tl.routed_up_proj.?, null, rcfg, &out_entries);
                total_plain8_count += 4;
            },
            .none => {},
        }

        // Step C (MoE blocks): knapsack codec allocation + per-expert Viterbi + RowScaleStats QAD.
        var blk_routed_bpw: f64 = 0.0;
        var blk_n_p8: usize = 0;
        const blk_n_cid2: usize = 0;
        var blk_n_qad: usize = 0;
        var blk_ptq_mse_sum: f64 = 0.0;
        var blk_qad_mse_sum: f64 = 0.0;
        var blk_mse_cnt: usize = 0;

        if (lc.ffn_kind == .shortcut_moe) {
            const n_exp = lc.num_experts;
            const lat_d = lc.expert_latent_dim;
            const exp_h = lc.expert_hidden_dim;
            const n_train_toks = n_train * seq_len;

            var rate_alloc = try allocateLayerExpertCodecsV7(
                allocator,
                expert_energy.?,
                expert_rw_sum.?,
                rcfg.target_routed_bpw,
                rcfg.outlier_promote_frac,
            );
            defer rate_alloc.deinit(allocator);
            blk_routed_bpw = rate_alloc.mean_bpw;

            // Pre-factor shared w1 input Hessian once across all 512 experts.
            const act_rms_w1 = try h_exp_w1.?.computeActRms(allocator);
            defer allocator.free(act_rms_w1);
            var pre_h_w1 = try hi2_v7_quant.factorInBlocksWithDeadCols(
                allocator,
                h_exp_w1.?.h_blocks,
                @intCast(lat_d),
                ROT_IN,
                rcfg.damp,
                if (h_exp_w1.?.n_rows > 0) act_rms_w1 else null,
                if (h_exp_w1.?.n_rows > 0) DEAD_NEURON_RMS_THRESH else 0.0,
            );
            defer pre_h_w1.deinit(allocator);

            // Build CSR token indices per expert (train vs eval split preserved strictly!).
            const tr_counts = try allocator.alloc(usize, n_exp);
            defer allocator.free(tr_counts);
            const va_counts = try allocator.alloc(usize, n_exp);
            defer allocator.free(va_counts);
            @memset(tr_counts, 0);
            @memset(va_counts, 0);
            for (0..total_toks) |ti| {
                const is_tr = (ti < n_train_toks);
                const rrow = route_ids_all.?[ti * lc.top_k ..][0..lc.top_k];
                for (0..lc.top_k) |ki| {
                    const eid: usize = rrow[ki];
                    if (is_tr) tr_counts[eid] += 1 else va_counts[eid] += 1;
                }
            }
            const tr_off = try allocator.alloc(usize, n_exp + 1);
            defer allocator.free(tr_off);
            const va_off = try allocator.alloc(usize, n_exp + 1);
            defer allocator.free(va_off);
            tr_off[0] = 0;
            va_off[0] = 0;
            for (0..n_exp) |e| {
                tr_off[e + 1] = tr_off[e] + tr_counts[e];
                va_off[e + 1] = va_off[e] + va_counts[e];
            }
            const tr_toks_csr = try allocator.alloc(u32, tr_off[n_exp]);
            defer allocator.free(tr_toks_csr);
            const va_toks_csr = try allocator.alloc(u32, va_off[n_exp]);
            defer allocator.free(va_toks_csr);
            const tr_cur = try allocator.dupe(usize, tr_off[0..n_exp]);
            defer allocator.free(tr_cur);
            const va_cur = try allocator.dupe(usize, va_off[0..n_exp]);
            defer allocator.free(va_cur);
            for (0..total_toks) |ti| {
                const is_tr = (ti < n_train_toks);
                const rrow = route_ids_all.?[ti * lc.top_k ..][0..lc.top_k];
                for (0..lc.top_k) |ki| {
                    const eid: usize = rrow[ki];
                    if (is_tr) {
                        tr_toks_csr[tr_cur[eid]] = @intCast(ti);
                        tr_cur[eid] += 1;
                    } else {
                        va_toks_csr[va_cur[eid]] = @intCast(ti);
                        va_cur[eid] += 1;
                    }
                }
            }

            const t_e0 = std.Io.Timestamp.now(io, .awake);
            const cpu_n = std.Thread.getCpuCount() catch 4;
            const n_exp_workers: usize = @min(@as(usize, 8), @min(cpu_n, n_exp));

            const exp_slots = try allocator.alloc(?EncodedTensorOut, n_exp * 2);
            defer {
                for (exp_slots) |*slot| {
                    if (slot.*) |*e| e.deinit(allocator);
                }
                allocator.free(exp_slots);
            }
            @memset(exp_slots, null);

            const ExpWorkerCtx = struct {
                allocator: Allocator,
                io: std.Io,
                b: usize,
                L: usize,
                n_exp: usize,
                lat_d: usize,
                exp_h: usize,
                clamp_scale: f32,
                rcfg: RunConfig,
                allow_inner: bool,
                tl: *m5_layer.TeacherLayer,
                chosen_cid: []const u8,
                pre_h_w1: *const hi2_v7_quant.PreFactoredInHessian,
                down_out_all: []const f32,
                tr_counts: []const usize,
                va_counts: []const usize,
                tr_off: []const usize,
                va_off: []const usize,
                tr_toks_csr: []const u32,
                va_toks_csr: []const u32,
                exp_slots: []?EncodedTensorOut,
                blk_routed_bpw: f64,
                t_e0: std.Io.Timestamp,
                next_exp: std.atomic.Value(usize) = .init(0),
                done_exp: std.atomic.Value(usize) = .init(0),
                blk_n_p8: std.atomic.Value(usize) = .init(0),
                blk_n_qad: std.atomic.Value(usize) = .init(0),
                stats_lock: std.atomic.Value(u32) = .init(0),
                blk_ptq_mse_sum: f64 = 0.0,
                blk_qad_mse_sum: f64 = 0.0,
                blk_mse_cnt: usize = 0,
                t_vit_ns: u64 = 0,
                t_qad_ns: u64 = 0,
                t_w2h_ns: u64 = 0,
                first_err: ?anyerror = null,

                fn recordErr(ctx: *@This(), err: anyerror) void {
                    while (ctx.stats_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
                    defer ctx.stats_lock.store(0, .release);
                    if (ctx.first_err == null) ctx.first_err = err;
                }

                fn run(ctx: *@This()) void {
                    const a = ctx.allocator;
                    const lat = ctx.lat_d;
                    const eh = ctx.exp_h;
                    while (true) {
                        if (ctx.first_err != null) return;
                        const e = ctx.next_exp.fetchAdd(1, .monotonic);
                        if (e >= ctx.n_exp) break;
                        const cid = ctx.chosen_cid[e];
                        if (cid == m5_cfg.CID_MOE_TRUNK_250) {
                            ctx.recordErr(error.ForbiddenCid2);
                            return;
                        }
                        if (cid == m5_cfg.CID_PLAIN8) _ = ctx.blk_n_p8.fetchAdd(1, .monotonic);

                        const n_tr_e = ctx.tr_counts[e];
                        const n_va_e = ctx.va_counts[e];
                        const x_tr_e = a.alloc(f32, n_tr_e * lat) catch |err| return ctx.recordErr(err);
                        defer a.free(x_tr_e);
                        const x_va_e = a.alloc(f32, n_va_e * lat) catch |err| return ctx.recordErr(err);
                        defer a.free(x_va_e);
                        for (0..n_tr_e) |j| {
                            const ti: usize = ctx.tr_toks_csr[ctx.tr_off[e] + j];
                            @memcpy(x_tr_e[j * lat ..][0..lat], ctx.down_out_all[ti * lat ..][0..lat]);
                        }
                        for (0..n_va_e) |j| {
                            const ti: usize = ctx.va_toks_csr[ctx.va_off[e] + j];
                            @memcpy(x_va_e[j * lat ..][0..lat], ctx.down_out_all[ti * lat ..][0..lat]);
                        }

                        // 1) Quantize + QAD experts.{e}.w1 (`k_out=4` for non-plain8, `0` for plain8).
                        const w1_k_out: u16 = if (cid == m5_cfg.CID_PLAIN8) 0 else 4;
                        const tv1_0 = std.Io.Timestamp.now(ctx.io, .awake);
                        const qr1 = quantizeMatrixAndBuildBlob(
                            a,
                            ctx.tl.experts_w1[e].weight,
                            eh,
                            lat,
                            cid,
                            w1_k_out,
                            ctx.pre_h_w1,
                            null,
                            null,
                            0.0,
                            ctx.rcfg,
                            ctx.allow_inner,
                        ) catch |err| return ctx.recordErr(err);
                        const tv1_1 = std.Io.Timestamp.now(ctx.io, .awake);
                        var outliers1 = qr1.outliers;
                        defer if (outliers1) |*o| o.deinit(a);
                        var sm1: ?[]f32 = null;
                        var qad1_applied = false;
                        var ptq1_mse: f64 = 0.0;
                        var qad1_mse: f64 = 0.0;
                        const tq1_0 = std.Io.Timestamp.now(ctx.io, .awake);
                        if (cid != m5_cfg.CID_PLAIN8 and n_tr_e > 0) {
                            const qres1 = runExpertQadFromBatch(
                                a,
                                x_tr_e,
                                x_va_e,
                                ctx.tl.experts_w1[e].weight,
                                qr1.w_q_f32,
                                if (outliers1) |o| o.view() else null,
                                eh,
                                lat,
                                ctx.rcfg,
                            ) catch |err| return ctx.recordErr(err);
                            sm1 = qres1.mult;
                            qad1_applied = qres1.applied;
                            ptq1_mse = qres1.ptq_mse;
                            qad1_mse = qres1.best_mse;
                            if (qad1_applied) _ = ctx.blk_n_qad.fetchAdd(1, .monotonic);
                        }
                        const tq1_1 = std.Io.Timestamp.now(ctx.io, .awake);

                        // 2) Teacher & quantized w1 activations for w2 Hessian + QAD.
                        const th2_0 = std.Io.Timestamp.now(ctx.io, .awake);
                        const act_q_tr = a.alloc(f32, n_tr_e * eh) catch |err| return ctx.recordErr(err);
                        defer a.free(act_q_tr);
                        const act_ref_tr = a.alloc(f32, n_tr_e * eh) catch |err| return ctx.recordErr(err);
                        defer a.free(act_ref_tr);
                        const act_q_va = a.alloc(f32, n_va_e * eh) catch |err| return ctx.recordErr(err);
                        defer a.free(act_q_va);
                        const act_ref_va = a.alloc(f32, n_va_e * eh) catch |err| return ctx.recordErr(err);
                        defer a.free(act_ref_va);

                        if (n_tr_e > 0) {
                            gemmNtF32Fast(x_tr_e, qr1.w_q_f32, act_q_tr, n_tr_e, lat, eh);
                            gemmNtF32Fast(x_tr_e, ctx.tl.experts_w1[e].weight, act_ref_tr, n_tr_e, lat, eh);
                            m5_ops.fillClampedRelu2Out(act_q_tr, act_q_tr, ctx.clamp_scale) catch |err| return ctx.recordErr(err);
                            m5_ops.fillClampedRelu2Out(act_ref_tr, act_ref_tr, ctx.clamp_scale) catch |err| return ctx.recordErr(err);
                        }
                        if (n_va_e > 0) {
                            gemmNtF32Fast(x_va_e, qr1.w_q_f32, act_q_va, n_va_e, lat, eh);
                            gemmNtF32Fast(x_va_e, ctx.tl.experts_w1[e].weight, act_ref_va, n_va_e, lat, eh);
                            m5_ops.fillClampedRelu2Out(act_q_va, act_q_va, ctx.clamp_scale) catch |err| return ctx.recordErr(err);
                            m5_ops.fillClampedRelu2Out(act_ref_va, act_ref_va, ctx.clamp_scale) catch |err| return ctx.recordErr(err);
                        }
                        replaceDenseLinearWeight(&ctx.tl.experts_w1[e], qr1.w_q_f32);
                        const p1_name = std.fmt.allocPrint(a, "layers.{d}.experts.{d}.w1", .{ ctx.L, e }) catch |err| return ctx.recordErr(err);
                        ctx.exp_slots[e * 2] = .{
                            .prefix = p1_name,
                            .blob = qr1.blob,
                            .scale_mult = sm1,
                            .cid = cid,
                            .rows = eh,
                            .cols = lat,
                            .ptq_mse = ptq1_mse,
                            .qad_mse = qad1_mse,
                            .qad_applied = qad1_applied,
                        };

                        // 3) Per-expert w2 input Hessian + quantize + QAD.
                        var h_w2 = BlockHessian.init(a, eh) catch |err| return ctx.recordErr(err);
                        defer h_w2.deinit(a);
                        if (n_tr_e > 0) h_w2.accum(act_q_tr, n_tr_e);
                        const act_rms_w2 = h_w2.computeActRms(a) catch |err| return ctx.recordErr(err);
                        defer a.free(act_rms_w2);
                        const th2_1 = std.Io.Timestamp.now(ctx.io, .awake);

                        const tv2_0 = std.Io.Timestamp.now(ctx.io, .awake);
                        const qr2 = quantizeMatrixAndBuildBlob(
                            a,
                            ctx.tl.experts_w2[e].weight,
                            lat,
                            eh,
                            cid,
                            0,
                            null,
                            if (n_tr_e > 0) h_w2.h_blocks else null,
                            if (n_tr_e > 0) act_rms_w2 else null,
                            if (n_tr_e > 0) DEAD_NEURON_RMS_THRESH else 0.0,
                            ctx.rcfg,
                            ctx.allow_inner,
                        ) catch |err| return ctx.recordErr(err);
                        const tv2_1 = std.Io.Timestamp.now(ctx.io, .awake);
                        var outliers2 = qr2.outliers;
                        if (outliers2) |*o| o.deinit(a);

                        var sm2: ?[]f32 = null;
                        var qad2_applied = false;
                        var ptq2_mse: f64 = 0.0;
                        var qad2_mse: f64 = 0.0;
                        const tq2_0 = std.Io.Timestamp.now(ctx.io, .awake);
                        if (cid != m5_cfg.CID_PLAIN8 and n_tr_e > 0) {
                            const qres2 = runExpertW2QadWithTeacherRef(
                                a,
                                act_q_tr,
                                act_ref_tr,
                                act_q_va,
                                act_ref_va,
                                ctx.tl.experts_w2[e].weight,
                                qr2.w_q_f32,
                                lat,
                                eh,
                                ctx.rcfg,
                            ) catch |err| return ctx.recordErr(err);
                            sm2 = qres2.mult;
                            qad2_applied = qres2.applied;
                            ptq2_mse = qres2.ptq_mse;
                            qad2_mse = qres2.best_mse;
                            if (qad2_applied) _ = ctx.blk_n_qad.fetchAdd(1, .monotonic);
                        }
                        const tq2_1 = std.Io.Timestamp.now(ctx.io, .awake);
                        replaceDenseLinearWeight(&ctx.tl.experts_w2[e], qr2.w_q_f32);
                        const p2_name = std.fmt.allocPrint(a, "layers.{d}.experts.{d}.w2", .{ ctx.L, e }) catch |err| return ctx.recordErr(err);
                        ctx.exp_slots[e * 2 + 1] = .{
                            .prefix = p2_name,
                            .blob = qr2.blob,
                            .scale_mult = sm2,
                            .cid = cid,
                            .rows = lat,
                            .cols = eh,
                            .ptq_mse = ptq2_mse,
                            .qad_mse = qad2_mse,
                            .qad_applied = qad2_applied,
                        };

                        const vit_ns: u64 = @intCast(@max(@as(i128, 0), tv1_0.durationTo(tv1_1).toNanoseconds() + tv2_0.durationTo(tv2_1).toNanoseconds()));
                        const qad_ns: u64 = @intCast(@max(@as(i128, 0), tq1_0.durationTo(tq1_1).toNanoseconds() + tq2_0.durationTo(tq2_1).toNanoseconds()));
                        const w2h_ns: u64 = @intCast(@max(@as(i128, 0), th2_0.durationTo(th2_1).toNanoseconds()));
                        {
                            while (ctx.stats_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
                            defer ctx.stats_lock.store(0, .release);
                            ctx.t_vit_ns += vit_ns;
                            ctx.t_qad_ns += qad_ns;
                            ctx.t_w2h_ns += w2h_ns;
                            if (cid != m5_cfg.CID_PLAIN8 and n_tr_e > 0) {
                                ctx.blk_ptq_mse_sum += ptq1_mse + ptq2_mse;
                                ctx.blk_qad_mse_sum += qad1_mse + qad2_mse;
                                ctx.blk_mse_cnt += 2;
                            }
                        }

                        const done = ctx.done_exp.fetchAdd(1, .monotonic) + 1;
                        if (done % 64 == 0 or done == ctx.n_exp) {
                            const t_en = std.Io.Timestamp.now(ctx.io, .awake);
                            std.debug.print(
                                "  block {d:0>2} experts {d}/{d} ({d:.1}s, w={d}, mean_bpw={d:.3}, p8={d}, qad={d}, avg_ms vit={d:.0} w2h={d:.0} qad={d:.0})\n",
                                .{
                                    ctx.b,
                                    done,
                                    ctx.n_exp,
                                    @as(f64, @floatFromInt(ctx.t_e0.durationTo(t_en).toNanoseconds())) / 1e9,
                                    @as(usize, if (ctx.allow_inner) 1 else 8),
                                    ctx.blk_routed_bpw,
                                    ctx.blk_n_p8.load(.monotonic),
                                    ctx.blk_n_qad.load(.monotonic),
                                    @as(f64, @floatFromInt(ctx.t_vit_ns)) / (@as(f64, @floatFromInt(done)) * 1e6),
                                    @as(f64, @floatFromInt(ctx.t_w2h_ns)) / (@as(f64, @floatFromInt(done)) * 1e6),
                                    @as(f64, @floatFromInt(ctx.t_qad_ns)) / (@as(f64, @floatFromInt(done)) * 1e6),
                                },
                            );
                        }
                    }
                }
            };

            var ew_ctx = ExpWorkerCtx{
                .allocator = allocator,
                .io = io,
                .b = b,
                .L = L,
                .n_exp = n_exp,
                .lat_d = lat_d,
                .exp_h = exp_h,
                .clamp_scale = lc.clamp_scale,
                .rcfg = rcfg,
                .allow_inner = (n_exp_workers <= 1),
                .tl = &tl,
                .chosen_cid = rate_alloc.chosen_cid,
                .pre_h_w1 = &pre_h_w1,
                .down_out_all = down_out_all.?,
                .tr_counts = tr_counts,
                .va_counts = va_counts,
                .tr_off = tr_off,
                .va_off = va_off,
                .tr_toks_csr = tr_toks_csr,
                .va_toks_csr = va_toks_csr,
                .exp_slots = exp_slots,
                .blk_routed_bpw = blk_routed_bpw,
                .t_e0 = t_e0,
            };

            if (n_exp_workers <= 1) {
                ew_ctx.run();
            } else {
                const threads = try allocator.alloc(std.Thread, n_exp_workers - 1);
                defer allocator.free(threads);
                var spawned: usize = 0;
                errdefer {
                    for (threads[0..spawned]) |th| th.join();
                }
                for (0..n_exp_workers - 1) |ti| {
                    threads[ti] = try std.Thread.spawn(.{ .stack_size = 4 * 1024 * 1024 }, ExpWorkerCtx.run, .{&ew_ctx});
                    spawned += 1;
                }
                ew_ctx.run();
                for (threads[0..spawned]) |th| th.join();
            }
            if (ew_ctx.first_err) |err| return err;

            for (0..n_exp) |e| {
                const cid = rate_alloc.chosen_cid[e];
                if (cid < codec_hist.len) codec_hist[cid] += 2;
                const spec_e = try hi2_v7.codeSpecV7(cid);
                total_expert_count += 2;
                total_expert_bpw_sum += 2.0 * (@as(f64, @floatFromInt(spec_e.bpw_x100)) / 100.0);
                try out_entries.append(allocator, exp_slots[e * 2].?);
                exp_slots[e * 2] = null;
                try out_entries.append(allocator, exp_slots[e * 2 + 1].?);
                exp_slots[e * 2 + 1] = null;
            }
            blk_n_p8 = ew_ctx.blk_n_p8.load(.monotonic);
            blk_n_qad = ew_ctx.blk_n_qad.load(.monotonic);
            blk_ptq_mse_sum = ew_ctx.blk_ptq_mse_sum;
            blk_qad_mse_sum = ew_ctx.blk_qad_mse_sum;
            blk_mse_cnt = ew_ctx.blk_mse_cnt;
        }

        // Step D: Write atomic `layer_{b:0>2}.safetensors`.
        const blob_bytes = try writeLayerShardAtomic(allocator, io, out_dir, b, out_entries.items);
        total_blob_bytes += blob_bytes;

        // Step E: Propagate quantized + QAD-adjusted block outputs into `next_store`.
        tl.cacheWeightsOnGpu();
        try m5_model.TeacherSource.propagateTeacherBlock(allocator, &tl, cur_store, next_store);

        progress.completed_blocks = b + 1;
        progress.active_store_idx = 1 - progress.active_store_idx;
        try saveProgressAtomic(io, allocator, progress_path, progress);

        const t_b1 = std.Io.Timestamp.now(io, .awake);
        const dt_b = @as(f64, @floatFromInt(t_b0.durationTo(t_b1).toNanoseconds())) / 1e9;
        const dt_p1 = @as(f64, @floatFromInt(t_b0.durationTo(t_p1).toNanoseconds())) / 1e9;
        const inv_mc: f64 = if (blk_mse_cnt > 0) 1.0 / @as(f64, @floatFromInt(blk_mse_cnt)) else 0.0;
        std.debug.print(
            "qad-mistral5-v7: [block {d:0>2}/{d}] DONE {d:.1}s (pass1={d:.1}s, shard={d:.2} MiB, routed_bpw={d:.3}, p8={d}, cid2={d}, qad={d}, mse {e:.3}->{e:.3})\n",
            .{
                b,
                n_blocks_run,
                dt_b,
                dt_p1,
                @as(f64, @floatFromInt(blob_bytes)) / (1024.0 * 1024.0),
                blk_routed_bpw,
                blk_n_p8,
                blk_n_cid2,
                blk_n_qad,
                blk_ptq_mse_sum * inv_mc,
                blk_qad_mse_sum * inv_mc,
            },
        );
        try summaries.append(allocator, .{
            .block_index = b,
            .src_layer_index = L,
            .attn_kind = @tagName(blk.attn_kind),
            .ffn_kind = @tagName(blk.ffn_kind),
            .blob_bytes = blob_bytes,
            .routed_mean_bpw = blk_routed_bpw,
            .n_plain8_experts = blk_n_p8,
            .n_cid2_experts = blk_n_cid2,
            .n_qad_applied = blk_n_qad,
            .mean_ptq_mse = blk_ptq_mse_sum * inv_mc,
            .mean_qad_mse = blk_qad_mse_sum * inv_mc,
            .elapsed_s = dt_b,
        });
    }

    // 6. Quantize `output.weight` (`lm_head`) as `plain8` (`cid=23`) -> `head.safetensors`.
    const head_path = try std.fs.path.join(allocator, &.{ out_dir, "head.safetensors" });
    defer allocator.free(head_path);
    if (n_blocks_run == n_blocks_total and (!rcfg.resume_run or !fileExists(io, head_path))) {
        std.debug.print("qad-mistral5-v7: quantizing output.weight (lm_head [{d}, {d}]) as plain8 (cid=23)...\n", .{ cfg.vocab_size, cfg.dim });
        const head_w = try m5_model.readDenseF32(allocator, &teacher.reader, "output.weight", cfg.vocab_size * cfg.dim);
        defer allocator.free(head_w);
        const head_blob = try encodePlain8Hi2V7Blob(allocator, cfg.vocab_size, cfg.dim, head_w);
        defer allocator.free(head_blob);
        const sh_hb = [_]usize{head_blob.len};
        const fields_h = [_]sw.Field{.{
            .name = "output.hi2v7blob",
            .dtype = "U8",
            .shape = &sh_hb,
            .data = head_blob,
        }};
        const tmp_h = try std.fmt.allocPrint(allocator, "{s}.tmp", .{head_path});
        defer allocator.free(tmp_h);
        try sw.write(allocator, io, tmp_h, &fields_h);
        try renameFlex(io, tmp_h, head_path);
        total_plain8_count += 1;
        total_blob_bytes += head_blob.len;
    }

    // 7. Write config.json, model.safetensors.index.json, and qad.json.
    const routed_mean_bpw = if (total_expert_count > 0) total_expert_bpw_sum / @as(f64, @floatFromInt(total_expert_count)) else 0.0;
    const plan = try m5_cfg.planFromConfigWithProfile(cfg, .v7_375);
    const actual_bpw = if (plan.total_quant_weights > 0)
        (@as(f64, @floatFromInt(plan.plain8_weights)) * 8.0 + @as(f64, @floatFromInt(plan.expert_weights)) * (if (routed_mean_bpw > 0.0) routed_mean_bpw else rcfg.target_routed_bpw)) / @as(f64, @floatFromInt(plan.total_quant_weights))
    else
        plan.weighted_bpw;

    const cfg_json = try m5_cfg.synthesizeHfConfigJson(allocator, cfg, .{
        .profile = .v7_375,
        .qad = true,
        .actual_bpw = actual_bpw,
        .quantized_tensors = @intCast(total_plain8_count + total_expert_count),
        .total_weights = plan.total_quant_weights,
        .embed_format = "bf16_verbatim",
        .lm_head_format = "hi2v7_plain8",
        .mtp_quant = "preserved_verbatim",
    });
    defer allocator.free(cfg_json);
    const cfg_out_path = try std.fs.path.join(allocator, &.{ out_dir, "config.json" });
    defer allocator.free(cfg_out_path);
    const cf = try createFileFlex(io, cfg_out_path);
    defer cf.close(io);
    try cf.writeStreamingAll(io, cfg_json);

    const indexed_tensors = try writeSafetensorsIndex(allocator, io, out_dir);

    const t_total_1 = std.Io.Timestamp.now(io, .awake);
    const total_s = @as(f64, @floatFromInt(t_total_0.durationTo(t_total_1).toNanoseconds())) / 1e9;

    const report_path = report_path_opt orelse try std.fs.path.join(allocator, &.{ out_dir, "qad.json" });
    defer if (report_path_opt == null) allocator.free(report_path);

    var jbuf = std.Io.Writer.Allocating.init(allocator);
    defer jbuf.deinit();
    const jw = &jbuf.writer;
    try jw.print(
        "{{\"schema\":\"{s}\",\"format_version\":\"7.0\",\"recipe\":\"3.75bpw\",\"zero_cid2\":true,\"final_kl_enabled\":false,\"blocks_completed\":{d},\"blocks_total\":{d},\"train_seqs\":{d},\"eval_seqs\":{d},\"seq_len\":{d},\"train_tokens\":{d},\"eval_tokens\":{d},\"steps\":{d},\"batch\":{d},\"lr\":{e:.4},\"l2_reg\":{e:.4},\"damp\":{d:.2},\"scale_iters\":{d},\"routed_mean_bpw\":{d:.4},\"actual_bpw\":{d:.4},\"plain8_tensors\":{d},\"expert_tensors\":{d},\"total_blob_bytes\":{d},\"indexed_tensors\":{d},\"vision_tensors\":{d},\"mtp_tensors\":{d},\"embed_tensors\":{d},\"static_tensors\":{d},\"preserved_bytes\":{d},\"elapsed_s\":{d:.1},\"codec_histogram\":{{",
        .{
            SCHEMA_NAME,
            n_blocks_run,
            n_blocks_total,
            n_train,
            n_eval,
            seq_len,
            n_train * seq_len,
            n_eval * seq_len,
            rcfg.steps,
            rcfg.batch,
            rcfg.lr,
            rcfg.l2_reg,
            rcfg.damp,
            rcfg.scale_iters,
            routed_mean_bpw,
            actual_bpw,
            total_plain8_count,
            total_expert_count,
            total_blob_bytes,
            indexed_tensors,
            comp_counts.vision_tensors,
            comp_counts.mtp_tensors,
            comp_counts.embed_tensors,
            comp_counts.static_tensors,
            comp_counts.total_preserved_bytes,
            total_s,
        },
    );
    var first_h = true;
    for (codec_hist, 0..) |cnt, cid| {
        if (cnt == 0) continue;
        if (!first_h) try jw.writeByte(',');
        first_h = false;
        try jw.print("\"{d}\":{d}", .{ cid, cnt });
    }
    try jw.writeAll("},\"layers\":[");
    for (summaries.items, 0..) |s, si| {
        if (si > 0) try jw.writeByte(',');
        try jw.print(
            "{{\"block\":{d},\"src_layer\":{d},\"attn\":\"{s}\",\"ffn\":\"{s}\",\"blob_bytes\":{d},\"routed_mean_bpw\":{d:.4},\"plain8_experts\":{d},\"cid2_experts\":{d},\"qad_applied\":{d},\"mean_ptq_mse\":{e:.4},\"mean_qad_mse\":{e:.4},\"elapsed_s\":{d:.1}}}",
            .{ s.block_index, s.src_layer_index, s.attn_kind, s.ffn_kind, s.blob_bytes, s.routed_mean_bpw, s.n_plain8_experts, s.n_cid2_experts, s.n_qad_applied, s.mean_ptq_mse, s.mean_qad_mse, s.elapsed_s },
        );
    }
    try jw.writeAll("],\"provenance\":");
    try calib_m.writeProvenanceJson(jw, &splits.provenance, &splits.per_cat_train_tokens, &splits.per_cat_eval_tokens);
    try jw.writeAll("}\n");

    const rf = try createFileFlex(io, report_path);
    defer rf.close(io);
    try rf.writeStreamingAll(io, jbuf.written());
    std.debug.print(
        "qad-mistral5-v7: COMPLETE {d}/{d} blocks in {d:.1}s -> {s} (routed_bpw={d:.4}, actual_bpw={d:.4}, indexed={d})\n",
        .{ n_blocks_run, n_blocks_total, total_s, out_dir, routed_mean_bpw, actual_bpw, indexed_tensors },
    );
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "qad_mistral5_v7_engine keeps final_kl OFF and forbids cid=2 in knapsack" {
    const allocator = std.testing.allocator;
    const rc = RunConfig{};
    try std.testing.expect(!rc.final_kl);
    try std.testing.expect(!m5_cfg.ladderContainsCid2(&m5_cfg.LADDER_375_V7));

    const pts_a = [_]hi2_v7_quant.RatePoint{
        .{ .code_id = 17, .bpw = 3.25, .hessian_loss = 10.0 },
        .{ .code_id = 18, .bpw = 3.75, .hessian_loss = 4.0 },
        .{ .code_id = 9, .bpw = 4.00, .hessian_loss = 2.0 },
        .{ .code_id = 23, .bpw = 8.00, .hessian_loss = 0.0 },
    };
    const pts_b = [_]hi2_v7_quant.RatePoint{
        .{ .code_id = 17, .bpw = 3.25, .hessian_loss = 3.0 },
        .{ .code_id = 18, .bpw = 3.75, .hessian_loss = 1.5 },
        .{ .code_id = 9, .bpw = 4.00, .hessian_loss = 0.8 },
        .{ .code_id = 23, .bpw = 8.00, .hessian_loss = 0.0 },
    };
    const curves = [_]hi2_v7_quant.ExpertRateCurve{
        .{ .expert_id = 0, .routing_weight = 0.5, .outlier_score = 10.0, .points = &pts_a },
        .{ .expert_id = 1, .routing_weight = 0.5, .outlier_score = 1.0, .points = &pts_b },
    };
    var alloc_res = try planRoutedExpertCodecs(allocator, &curves, 3.75, 4.65, 0.0);
    defer alloc_res.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), alloc_res.chosen_cid.len);
    for (alloc_res.chosen_cid) |cid| {
        try std.testing.expect(cid != m5_cfg.CID_MOE_TRUNK_250);
    }

    // With 64 experts and 2% outlier promotion (ceil(64*0.02)=2 plain8), mean target 3.75 stays feasible.
    var many_curves: [64]hi2_v7_quant.ExpertRateCurve = undefined;
    for (0..64) |i| {
        many_curves[i] = .{
            .expert_id = @intCast(i),
            .routing_weight = 1.0 / 64.0,
            .outlier_score = @floatFromInt(i + 1),
            .points = if (i % 2 == 0) &pts_a else &pts_b,
        };
    }
    var many_res = try planRoutedExpertCodecs(allocator, &many_curves, 3.75, 4.65, 0.02);
    defer many_res.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 64), many_res.chosen_cid.len);
    try std.testing.expectEqual(@as(usize, 2), many_res.n_plain8_promoted);
    for (many_res.chosen_cid) |cid| {
        try std.testing.expect(cid != m5_cfg.CID_MOE_TRUNK_250);
    }
}

test "decodeMxfp4ExpertToF32 matches exact E2M1 * UE8M0 reference" {
    const allocator = std.testing.allocator;
    var packed_w: [16]u8 = undefined;
    for (0..16) |i| {
        packed_w[i] = @as(u8, @intCast((i & 0xF))) | (@as(u8, @intCast(((i + 3) & 0xF))) << 4);
    }
    const scales = [_]u8{128}; // 2.0
    const out = try decodeMxfp4ExpertToF32(allocator, &packed_w, &.{ 1, 16 }, &scales, &.{ 1, 1 });
    defer allocator.free(out);
    for (0..16) |i| {
        const lo = mx.e2m1ToF32(@intCast(i & 0xF)) * 2.0;
        const hi = mx.e2m1ToF32(@intCast((i + 3) & 0xF)) * 2.0;
        try std.testing.expectEqual(lo, out[i * 2]);
        try std.testing.expectEqual(hi, out[i * 2 + 1]);
    }
}

test "classifyPreserved preserves vision, mtp, and tok_embeddings while excluding experts" {
    try std.testing.expectEqual(@as(?PreservedKind, .vision), classifyPreserved("vision_encoder.ln_pre.weight"));
    try std.testing.expectEqual(@as(?PreservedKind, .vision), classifyPreserved("patch_merger.merging_layer.weight"));
    try std.testing.expectEqual(@as(?PreservedKind, .mtp), classifyPreserved("mtp_layers.0.experts.0.w1.weight"));
    try std.testing.expectEqual(@as(?PreservedKind, .embed), classifyPreserved("tok_embeddings.weight"));
    try std.testing.expectEqual(@as(?PreservedKind, null), classifyPreserved("layers.12.experts.0.w1.weight"));
    try std.testing.expectEqual(@as(?PreservedKind, null), classifyPreserved("output.weight"));
}
