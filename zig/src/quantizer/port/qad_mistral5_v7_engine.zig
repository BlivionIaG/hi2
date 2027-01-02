// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Mistral-5-Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) HI2 v7.0
//! `3.75 bpw` quantizer & layerwise QAD building blocks:
//!   - Exact MXFP4 routed-expert decoding (reusing `mx_source_decode`)
//!   - Fisher-knapsack routed-expert allocation over `LADDER_375_V7` (zero `cid=2`)
//!   - `plain8` (`cid=23`) dense / attention / shared / routed_proj / `lm_head`
//!   - Byte-exact preservation of `vision_encoder.*`, `patch_merger.*`,
//!     `pre_mm_projector_norm.*`, `mtp_layers.0.*`, `tok_embeddings.weight`,
//!     and static norms/biases/logits + `tensor_sha256_manifest.json`
//!   - `--final-kl` strictly OFF by default (`final_kl_enabled: false`)
//!   - Reuses `qad_glimmer_engine.buildHi2V7BlobBytes`, `hi2_v7_quant`,
//!     `calib_manifest`, `qad_mistral5_ops`, and `qad_mistral5_model`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const hi2_v7 = @import("hi2_v7");
const hi2_v7_quant = @import("hi2_v7_quant");
const shards = @import("safetensors_shards");
const sw = @import("safetensors_write");
const mx = @import("mx_source_decode");
const m5_cfg = @import("mistral5_config.zig");
const calib_m = @import("calib_manifest.zig");
const g_engine = @import("qad_glimmer_engine.zig");
const v5 = @import("v5.zig");

pub const MANIFEST_FILENAME: []const u8 = v5.MANIFEST_FILENAME_V5; // "tensor_sha256_manifest.json"

pub const RunConfig = struct {
    recipe: m5_cfg.PlanProfile = .v7_375,
    target_routed_bpw: f64 = m5_cfg.V7_375_TARGET_ROUTED_BPW,
    outlier_promote_frac: f64 = m5_cfg.V7_375_OUTLIER_PROMOTE_FRAC,
    steps: usize = 200,
    full_corpus: bool = false,
    batch: usize = 4,
    seq_len: usize = 2048,
    eval_seqs: usize = 8,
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
    const alloc_res = try hi2_v7_quant.allocateRatesKnapsack(
        allocator,
        curves,
        target_mean_bpw,
        routing_cap_bpw,
        outlier_promote_frac,
    );
    for (alloc_res.assigned_cid) |cid| {
        if (cid == m5_cfg.CID_MOE_TRUNK_250) {
            alloc_res.deinit(allocator);
            return error.ForbiddenCid2;
        }
    }
    return alloc_res;
}

/// Encodes a matrix as an HI2 v7.0 `plain8` (`cid=23`) `HI2BLOB7` byte buffer.
pub fn encodePlain8Hi2V7Blob(
    allocator: Allocator,
    rows: usize,
    cols: usize,
    w_f32: []const f32,
) ![]align(64) u8 {
    var enc = try hi2_v7_quant.quantizeMatrixV7(allocator, w_f32, rows, cols, .{
        .cid = m5_cfg.CID_PLAIN8,
        .rot_in = 128,
        .rot_out = 1,
        .damp = hi2_v7_quant.DEFAULT_DAMP,
        .scale_iters = hi2_v7_quant.DEFAULT_SCALE_ITERS,
    });
    defer enc.deinit(allocator);
    return try g_engine.buildHi2V7BlobBytes(allocator, enc);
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

fn createFileFlex(io: std.Io, path: []const u8) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.createFileAbsolute(io, path, .{});
    return std.Io.Dir.cwd().createFile(io, path, .{});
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
        try sw.write(allocator, io, out_st, entries.items);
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
// Tests
// ---------------------------------------------------------------------------

test "qad_mistral5_v7_engine keeps final_kl OFF and forbids cid=2 in knapsack" {
    const allocator = std.testing.allocator;
    const rc = RunConfig{};
    try std.testing.expect(!rc.final_kl);
    try std.testing.expect(!m5_cfg.ladderContainsCid2(&m5_cfg.LADDER_375_V7));

    const pts_a = [_]hi2_v7_quant.RatePoint{
        .{ .cid = 17, .bpw = 3.25, .fisher_distortion = 10.0 },
        .{ .cid = 18, .bpw = 3.75, .fisher_distortion = 4.0 },
        .{ .cid = 9, .bpw = 4.00, .fisher_distortion = 2.0 },
        .{ .cid = 23, .bpw = 8.00, .fisher_distortion = 0.0 },
    };
    const pts_b = [_]hi2_v7_quant.RatePoint{
        .{ .cid = 17, .bpw = 3.25, .fisher_distortion = 3.0 },
        .{ .cid = 18, .bpw = 3.75, .fisher_distortion = 1.5 },
        .{ .cid = 9, .bpw = 4.00, .fisher_distortion = 0.8 },
        .{ .cid = 23, .bpw = 8.00, .fisher_distortion = 0.0 },
    };
    const curves = [_]hi2_v7_quant.ExpertRateCurve{
        .{ .points = &pts_a },
        .{ .points = &pts_b },
    };
    const alloc_res = try planRoutedExpertCodecs(allocator, &curves, 3.75, 4.65, 0.02);
    defer alloc_res.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), alloc_res.assigned_cid.len);
    for (alloc_res.assigned_cid) |cid| {
        try std.testing.expect(cid != m5_cfg.CID_MOE_TRUNK_250);
    }
}

test "decodeMxfp4ExpertToF32 matches exact E2M1 * UE8M0 reference" {
    const allocator = std.testing.allocator;
    // 1 row x 32 cols -> 16 packed bytes, 1 scale byte (code 127 => 1.0)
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
