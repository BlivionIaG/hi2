// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! End-to-end 40-layer Qwen4-35B-A3B 6-pillar evaluator for HI2 v7 checkpoints
//! (`layer_{00..39}.safetensors` + `ple_static.safetensors` + `head.safetensors`)
//! against the unmodified BF16 teacher on paired token-ID bins (`--eval-tokens-bin`).
//!
//! Reports:
//! - Pillar 1 & 2: `bpw`, `PPL`, `NLL`, `MeanKLD`, `MedKLD`, `PostKLD(pos>=64)`,
//!   `Top1`, `Top5`, `ConfFlip (m>0.25)`, `HMFlip (m>2.0)`, `HPFlip (p>=0.90)`
//! - Pillar 3: MoE router top-8 agreement % and router-gate KL across all 40 layers.
//! - Zero synthetic data: requires an external paired token-ID bin produced from
//!   `real_v7_eval.jsonl` (strictly disjoint 10% per-domain tail).

const std = @import("std");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const hi2_v7 = @import("hi2_v7");
const shards = @import("safetensors_shards");
const eval_common = @import("eval_common");
const eval_v7 = @import("eval_v7");
const port = @import("port_mod");

const q4_cfg = port.qwen4_config;
const q4_ops = port.qad_qwen4_ops;
const q4_model = port.qad_qwen4_model;
const q4_engine = port.qad_qwen4_engine;

const Config = struct {
    bf16_dir: []const u8 = "",
    quant_dir: ?[]const u8 = null,
    eval_tokens_bin: []const u8 = "",
    eval_windows: usize = 8,
    seq_len: usize = 256,
    post_window_pos: usize = 64,
    rfs_a: f64 = 0.0,
    report_path: ?[]const u8 = null,
};

fn parseArgs(args: []const []const u8) !Config {
    var cfg = Config{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print(
                \\usage: hi2-zig eval-qwen4 --bf16 DIR [--quant DIR] --eval-tokens-bin PATH
                \\                          [--eval-windows N] [--seq-len N] [--post-window-pos N]
                \\                          [--rfs-a F] [--report PATH]
                \\
            , .{});
            return error.HelpShown;
        }
        const need = struct {
            fn next(list: []const []const u8, idx: *usize) ![]const u8 {
                if (idx.* + 1 >= list.len) return error.MissingOptionValue;
                idx.* += 1;
                return list[idx.*];
            }
        }.next;
        if (std.mem.eql(u8, a, "--bf16")) {
            cfg.bf16_dir = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--quant")) {
            cfg.quant_dir = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--eval-tokens-bin")) {
            cfg.eval_tokens_bin = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--eval-windows")) {
            cfg.eval_windows = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--seq-len")) {
            cfg.seq_len = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--post-window-pos")) {
            cfg.post_window_pos = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--rfs-a")) {
            cfg.rfs_a = try std.fmt.parseFloat(f64, try need(args, &i));
        } else if (std.mem.eql(u8, a, "--report")) {
            cfg.report_path = try need(args, &i);
        } else {
            return error.UnknownEvalOption;
        }
    }
    if (cfg.bf16_dir.len == 0 or cfg.eval_tokens_bin.len == 0 or cfg.eval_windows == 0 or cfg.seq_len < 2) {
        return error.MissingEvalArgs;
    }
    return cfg;
}

const openFileFlex = eval_common.openFileFlex;
const loadTokensBinFlat = eval_common.loadTokensBinFlat;

fn readF32Opt(alloc: Allocator, sr: *shards.SourceReader, name: []const u8) !?[]f32 {
    const f = sr.getField(name) orelse return null;
    const bytes = try sr.readField(alloc, f);
    defer allocatorFree(alloc, bytes);
    return try q4_model.decodeTensorToF32(alloc, f.dtype, bytes);
}

inline fn allocatorFree(alloc: Allocator, bytes: []u8) void {
    alloc.free(bytes);
}

fn readF32(alloc: Allocator, sr: *shards.SourceReader, name: []const u8) ![]f32 {
    return (try readF32Opt(alloc, sr, name)) orelse error.MissingTensor;
}

/// Reads a dense or `lm_head` projection from either pre-quantized `hi2v7` `plain8`
/// (`{prefix}.hi2v7_{codes,row_scale,uniform_cid}`) or legacy BF16/F16/F32 `{prefix}.weight`.
fn readDenseOrPlain8F32(
    alloc: Allocator,
    sr: *shards.SourceReader,
    prefix: []const u8,
    rows: usize,
    cols: usize,
) ![]f32 {
    var nbuf: [256]u8 = undefined;
    const codes_k = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_codes", .{prefix});
    if (sr.getField(codes_k)) |_| {
        const cb = try sr.readByName(alloc, codes_k);
        defer alloc.free(cb);
        const rs_k = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_row_scale", .{prefix});
        const rsf = sr.getField(rs_k) orelse return error.MissingTensor;
        const rsb = try sr.readField(alloc, rsf);
        defer alloc.free(rsb);
        const rs = try q4_model.decodeTensorToF32(alloc, rsf.dtype, rsb);
        defer alloc.free(rs);
        const cid_k = try std.fmt.bufPrint(&nbuf, "{s}.hi2v7_uniform_cid", .{prefix});
        const cidb = try sr.readByName(alloc, cid_k);
        defer alloc.free(cidb);
        if (cidb.len != 1 or cidb[0] != q4_cfg.CID_PLAIN8) return error.InvalidPlain8CodecId;
        const codes = try alloc.alloc(u32, cb.len / 4);
        defer alloc.free(codes);
        for (codes, 0..) |*w, i| w.* = std.mem.readInt(u32, cb[i * 4 ..][0..4], .little);
        const out = try alloc.alloc(f32, rows * cols);
        errdefer alloc.free(out);
        const enc = q4_model.Plain8DenseV7{ .rows = @intCast(rows), .cols = @intCast(cols), .codes = codes, .row_scale = rs };
        try q4_model.dequantizePlain8DenseV7Into(alloc, &enc, out);
        return out;
    }
    const wt_k = try std.fmt.bufPrint(&nbuf, "{s}.weight", .{prefix});
    return readF32(alloc, sr, wt_k);
}

fn readI64(alloc: Allocator, sr: *shards.SourceReader, name: []const u8) ![]i64 {
    const f = sr.getField(name) orelse return error.MissingTensor;
    const bytes = try sr.readField(alloc, f);
    defer alloc.free(bytes);
    const n = bytes.len / 8;
    const out = try alloc.alloc(i64, n);
    for (0..n) |i| out[i] = std.mem.readInt(i64, bytes[i * 8 ..][0..8], .little);
    return out;
}

/// Decodes one row of a quantized `row_i8` + `row_scale` (`F16`) table on demand.
fn readRowI8Dequant(alloc: Allocator, sr: *shards.SourceReader, prefix: []const u8, row_idx: usize, dst: []f32) !void {
    var kbuf: [256]u8 = undefined;
    const n_i8 = try std.fmt.bufPrint(&kbuf, "{s}.row_i8", .{prefix});
    const f_i8 = sr.getField(n_i8) orelse return error.MissingTensor;
    var sbuf: [256]u8 = undefined;
    const n_sc = try std.fmt.bufPrint(&sbuf, "{s}.row_scale", .{prefix});
    const f_sc = sr.getField(n_sc) orelse return error.MissingTensor;
    const cols: usize = f_i8.shape[1];
    std.debug.assert(dst.len == cols and row_idx < f_i8.shape[0]);

    const sh_i8 = &sr.shards[f_i8.shard_index];
    if (sh_i8.file == null) sh_i8.file = try openFileFlex(sr.io, sh_i8.path);
    const sh_sc = &sr.shards[f_sc.shard_index];
    if (sh_sc.file == null) sh_sc.file = try openFileFlex(sr.io, sh_sc.path);

    const row_b = try alloc.alloc(u8, cols);
    defer alloc.free(row_b);
    const nr = try sh_i8.file.?.readPositionalAll(sr.io, row_b, f_i8.data_offset + @as(u64, row_idx) * @as(u64, cols));
    if (nr != cols) return error.TruncatedSafetensors;
    var sc_raw: [2]u8 = undefined;
    const ns = try sh_sc.file.?.readPositionalAll(sr.io, &sc_raw, f_sc.data_offset + @as(u64, row_idx) * 2);
    if (ns != 2) return error.TruncatedSafetensors;
    const sc: f64 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, &sc_raw, .little))));
    for (0..cols) |c| {
        const qv: i8 = @bitCast(row_b[c]);
        dst[c] = @floatCast(@as(f64, @floatFromInt(qv)) * sc);
    }
}

/// Decodes one `hi2v7_*` quantized expert matrix directly into dense rotated-unit
/// weights + `row_scale` + optional `OUTER_SVH` and pre-FWHT outlier strip.
const EvalQuantProj = struct {
    rows: usize,
    cols: usize,
    rot_in: u16,
    rot_out: u16,
    cid: u8,
    bits_stored: u64,
    q_unit: []f32,
    row_scale: []f32,
    out_idx: []u16,
    out_w: []i8,
    out_scale: []f32,

    fn deinit(self: *EvalQuantProj, alloc: Allocator) void {
        alloc.free(self.q_unit);
        alloc.free(self.row_scale);
        alloc.free(self.out_idx);
        alloc.free(self.out_w);
        alloc.free(self.out_scale);
        self.* = undefined;
    }

    fn loadFromReader(
        alloc: Allocator,
        sr: *shards.SourceReader,
        prefix: []const u8,
        rows: usize,
        cols: usize,
        rot_in: u16,
        rot_out: u16,
    ) !EvalQuantProj {
        var kbuf: [256]u8 = undefined;
        const cid_f = sr.getField(try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_uniform_cid", .{prefix})) orelse return error.MissingTensor;
        const cid_raw = try sr.readField(alloc, cid_f);
        defer alloc.free(cid_raw);
        const cid: u8 = cid_raw[0];
        const spec = try hi2_v7.codeSpecV7(cid);

        const codes_f = sr.getField(try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_codes", .{prefix})) orelse return error.MissingTensor;
        const codes_raw = try sr.readField(alloc, codes_f);
        defer alloc.free(codes_raw);
        const n_words_tot = codes_raw.len / 4;
        const codes = try alloc.alloc(u32, n_words_tot);
        defer alloc.free(codes);
        for (0..n_words_tot) |i| codes[i] = std.mem.readInt(u32, codes_raw[i * 4 ..][0..4], .little);

        const rs_f = sr.getField(try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_row_scale", .{prefix})) orelse return error.MissingTensor;
        const rs_raw = try sr.readField(alloc, rs_f);
        defer alloc.free(rs_raw);
        const row_scale = try alloc.alloc(f32, rows);
        errdefer alloc.free(row_scale);
        for (0..rows) |r| {
            row_scale[r] = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, rs_raw[r * 2 ..][0..2], .little))));
        }

        const exp_opt: ?[]u8 = if (sr.getField(try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_exp_u4", .{prefix}))) |ef|
            try sr.readField(alloc, ef)
        else
            null;
        defer if (exp_opt) |eb| alloc.free(eb);
        const blk_k: usize = if (exp_opt) |eb| blk: {
            const nibs_per_row = (eb.len * 2) / rows;
            break :blk if (nibs_per_row > 0) cols / nibs_per_row else 0;
        } else 0;
        const n_blk: usize = if (blk_k > 0) cols / blk_k else 0;

        var w4nl_lut: ?[16]i8 = null;
        if (sr.getField(try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_w4nl_lut", .{prefix}))) |lf| {
            const lr = try sr.readField(alloc, lf);
            defer alloc.free(lr);
            var lut: [16]i8 = undefined;
            for (0..16) |i| lut[i] = @bitCast(lr[i]);
            w4nl_lut = lut;
        }

        const n_rt = rows / hi2_v7.TILE_H_V7;
        const n_kt = cols / hi2_v7.TILE_W_V7;
        const q_unit = try alloc.alloc(f32, rows * cols);
        errdefer alloc.free(q_unit);
        var tile_i8: [hi2_v7.TILE_ELEMS_V7]i8 = undefined;
        for (0..n_kt) |kt| {
            for (0..n_rt) |rt| {
                const tid = hi2_v7.inputMajorTileIndex(rt, kt, n_rt, n_kt);
                const words = codes[tid * spec.n_words ..][0..spec.n_words];
                try hi2_v7.decodeTileV7(cid, words, null, null, w4nl_lut, true, &tile_i8);
                const r0 = rt * hi2_v7.TILE_H_V7;
                const c0 = kt * hi2_v7.TILE_W_V7;
                for (0..hi2_v7.TILE_H_V7) |tr| {
                    const r = r0 + tr;
                    const re: ?[]const u8 = if (exp_opt) |eb|
                        eb[r * (n_blk / 2) ..][0 .. n_blk / 2]
                    else
                        null;
                    for (0..hi2_v7.TILE_W_V7) |tc| {
                        const col = c0 + tc;
                        const mult: f64 = if (re) |eb|
                            hi2_v7.MicroExpU4.effectiveScale(1.0, hi2_v7.MicroExpU4.unpack(eb, col / blk_k))
                        else
                            1.0;
                        q_unit[r * cols + col] = @floatCast(@as(f64, @floatFromInt(tile_i8[tr * hi2_v7.TILE_W_V7 + tc])) * mult);
                    }
                }
            }
        }

        var out_idx: []u16 = try alloc.alloc(u16, 0);
        errdefer alloc.free(out_idx);
        var out_w: []i8 = try alloc.alloc(i8, 0);
        errdefer alloc.free(out_w);
        var out_scale: []f32 = try alloc.alloc(f32, 0);
        errdefer alloc.free(out_scale);
        var extra_bits: u64 = 0;

        if (sr.getField(try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_out_idx", .{prefix}))) |oi_f| {
            const oi_raw = try sr.readField(alloc, oi_f);
            defer alloc.free(oi_raw);
            alloc.free(out_idx);
            out_idx = try alloc.alloc(u16, oi_raw.len / 2);
            for (0..out_idx.len) |i| out_idx[i] = std.mem.readInt(u16, oi_raw[i * 2 ..][0..2], .little);
            extra_bits += oi_raw.len * 8;

            const ow_f = sr.getField(try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_out_w", .{prefix})) orelse return error.MissingTensor;
            const ow_raw = try sr.readField(alloc, ow_f);
            defer alloc.free(ow_raw);
            alloc.free(out_w);
            out_w = try alloc.alloc(i8, ow_raw.len);
            for (0..ow_raw.len) |i| out_w[i] = @bitCast(ow_raw[i]);
            extra_bits += ow_raw.len * 8;

            const os_f = sr.getField(try std.fmt.bufPrint(&kbuf, "{s}.hi2v7_out_scale", .{prefix})) orelse return error.MissingTensor;
            const os_raw = try sr.readField(alloc, os_f);
            defer alloc.free(os_raw);
            alloc.free(out_scale);
            out_scale = try alloc.alloc(f32, os_raw.len / 2);
            for (0..out_scale.len) |i| {
                out_scale[i] = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, os_raw[i * 2 ..][0..2], .little))));
            }
            extra_bits += os_raw.len * 8;
        }
        const bits_stored: u64 = @as(u64, codes_raw.len) * 8 + @as(u64, rs_raw.len) * 8 +
            (if (exp_opt) |eb| @as(u64, eb.len) * 8 else 0) + extra_bits;
        return .{
            .rows = rows,
            .cols = cols,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .cid = cid,
            .bits_stored = bits_stored,
            .q_unit = q_unit,
            .row_scale = row_scale,
            .out_idx = out_idx,
            .out_w = out_w,
            .out_scale = out_scale,
        };
    }

    fn forwardBatch(self: *const EvalQuantProj, alloc: Allocator, x: []const f32, m: usize, y_out: []f32) !void {
        const x_rot = try alloc.dupe(f32, x);
        defer alloc.free(x_rot);
        for (0..m) |t| port.qad_qwen4_layer.forwardFwhtInplaceF32(x_rot[t * self.cols ..][0..self.cols], self.rot_in, hi2_v6.SEED_COL, 0);
        q4_ops.matmulNt(x_rot, self.q_unit, y_out, m, self.rows, self.cols);
        for (0..m) |t| {
            const yo = y_out[t * self.rows ..][0..self.rows];
            for (0..self.rows) |r| yo[r] = @floatCast(@as(f64, yo[r]) * @as(f64, self.row_scale[r]));
            if (self.rot_out > 1) port.qad_qwen4_layer.inverseFwhtInplaceF32(yo, self.rot_out, hi2_v6.SEED_ROW_V6, 0);
            if (self.out_idx.len > 0) {
                const xt = x[t * self.cols ..][0..self.cols];
                const k_out = self.out_idx.len;
                for (0..self.rows) |r| {
                    const sc: f64 = self.out_scale[r];
                    var acc: f64 = 0.0;
                    for (self.out_idx, 0..) |col, j| acc += @as(f64, xt[col]) * @as(f64, @floatFromInt(self.out_w[r * k_out + j]));
                    yo[r] = @floatCast(@as(f64, yo[r]) + acc * sc);
                }
            }
        }
    }
};

fn gatherPleEval(
    alloc: Allocator,
    sr_meta: *shards.SourceReader,
    sr_table: *shards.SourceReader,
    layer_idx: usize,
    cfg: q4_cfg.Config,
    tokens: []const u32,
    use_row_i8: bool,
) ![]f32 {
    if (!use_row_i8) return q4_engine.gatherPleEmbeddingF32(alloc, sr_table, layer_idx, cfg, tokens);
    var kbuf: [256]u8 = undefined;
    const mults = try readI64(alloc, sr_meta, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.layer_multipliers", .{layer_idx}));
    defer alloc.free(mults);
    const offs = try readI64(alloc, sr_meta, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_offsets", .{layer_idx}));
    defer alloc.free(offs);
    const vszs = try readI64(alloc, sr_meta, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_vocab_sizes", .{layer_idx}));
    defer alloc.free(vszs);

    const total_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    const head_dim = cfg.ple_embed_dim / total_heads;
    const row_ids = try alloc.alloc(u64, tokens.len * total_heads);
    defer alloc.free(row_ids);
    try q4_engine.computePleRowIds(tokens, cfg.eos_token_id, cfg.ngram_size, cfg.heads_per_ngram, mults, vszs, offs, row_ids);

    const s0_f = sr_table.getField(try std.fmt.bufPrint(&kbuf, "L{d}.ple.ngram.s0.row_i8", .{layer_idx})) orelse return error.MissingTensor;
    const shard_rows: u64 = @intCast(s0_f.shape[0]);
    const out = try alloc.alloc(f32, tokens.len * cfg.ple_embed_dim);
    errdefer alloc.free(out);
    for (0..tokens.len) |t| {
        for (0..total_heads) |g| {
            const rid = row_ids[t * total_heads + g];
            const si: usize = @intCast(rid / shard_rows);
            const lr: usize = @intCast(rid % shard_rows);
            const pfx = try std.fmt.bufPrint(&kbuf, "L{d}.ple.ngram.s{d}", .{ layer_idx, si });
            try readRowI8Dequant(alloc, sr_table, pfx, lr, out[t * cfg.ple_embed_dim + g * head_dim ..][0..head_dim]);
        }
    }
    return out;
}

const EvalRunResult = struct {
    logits: []f32,
    router_gates: []f32, // [L * n_tok * n_exp]
    routed_bpw: f64,
    wall_s: f64,

    fn deinit(self: *EvalRunResult, alloc: Allocator) void {
        alloc.free(self.logits);
        alloc.free(self.router_gates);
        self.* = undefined;
    }
};

fn evalPleThenAttnHc(
    alloc: Allocator,
    s_seq: []f32,
    ple_e: ?[]const f32,
    ple_kp: ?[]const f32,
    ple_vp: ?[]const f32,
    ple_nk: ?[]const f32,
    ple_nq: ?[]const f32,
    ple_nc: ?[]const f32,
    ple_cw: ?[]const f32,
    attn_hc_norm: []const f32,
    attn_hc_down: []const f32,
    attn_hc_up: []const f32,
    attn_hc_inj: []const f32,
    seq_len: usize,
    cfg: q4_cfg.Config,
) !q4_ops.HcSublayerOut {
    // Matches Qwen4 architecture and hix2/src/model/qwen4/forward.zig:
    // PLE injects into the residual stream BEFORE attn_hc reads it.
    if (ple_e) |pe| {
        try q4_ops.pleForwardInplace(alloc, s_seq, pe, ple_kp.?, ple_vp.?, ple_nk.?, ple_nq.?, ple_nc.?, ple_cw.?, seq_len, cfg.hidden_size, cfg.hc_count, cfg.ple_embed_dim, cfg.ple_conv_kernel_size, cfg.ngram_size, cfg.rms_norm_eps);
    }
    return q4_ops.hcSublayerIn(alloc, s_seq, attn_hc_norm, attn_hc_down, attn_hc_up, attn_hc_inj, seq_len, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank, cfg.rms_norm_eps);
}

fn runEvalPass(
    alloc: Allocator,
    io: std.Io,
    cfg: q4_cfg.Config,
    tokens: []const u32,
    n_ev: usize,
    seq_len: usize,
    bf16_dir: []const u8,
    quant_dir: ?[]const u8,
) !EvalRunResult {
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    const h = cfg.hidden_size;
    const hc = cfg.hc_count;
    const hch = cfg.hcHidden();
    const r_hc = cfg.hc_lowrank;
    const inter = cfg.moe_intermediate_size;
    const n_exp = cfg.num_experts;
    const top_k = cfg.num_experts_per_tok;
    const n_tok = n_ev * seq_len;
    const is_quant = (quant_dir != null);

    var sr_bf16 = if (!is_quant) try shards.SourceReader.open(alloc, io, bf16_dir, .{}) else undefined;
    defer if (!is_quant) sr_bf16.deinit();

    const ple_path = if (quant_dir) |qd| try std.fs.path.join(alloc, &.{ qd, "ple_static.safetensors" }) else null;
    defer if (ple_path) |p| alloc.free(p);
    const head_path = if (quant_dir) |qd| try std.fs.path.join(alloc, &.{ qd, "head.safetensors" }) else null;
    defer if (head_path) |p| alloc.free(p);

    var sr_ple = if (is_quant) try shards.SourceReader.open(alloc, io, ple_path.?, .{}) else undefined;
    defer if (is_quant) sr_ple.deinit();
    var sr_head = if (is_quant) try shards.SourceReader.open(alloc, io, head_path.?, .{}) else undefined;
    defer if (is_quant) sr_head.deinit();

    const streams = try alloc.alloc(f32, n_tok * hch);
    defer alloc.free(streams);
    const x_emb = try alloc.alloc(f32, n_tok * h);
    defer alloc.free(x_emb);

    if (is_quant) {
        for (0..n_tok) |gt| try readRowI8Dequant(alloc, &sr_ple, "embed", tokens[gt], x_emb[gt * h ..][0..h]);
    } else {
        const ef = sr_bf16.getField("model.language_model.embed_tokens.weight") orelse return error.MissingTensor;
        const sh = &sr_bf16.shards[ef.shard_index];
        if (sh.file == null) sh.file = try openFileFlex(io, sh.path);
        const raw = try alloc.alloc(u8, h * 2);
        defer alloc.free(raw);
        for (0..n_tok) |gt| {
            const n = try sh.file.?.readPositionalAll(io, raw, ef.data_offset + @as(u64, tokens[gt]) * @as(u64, h * 2));
            if (n != h * 2) return error.TruncatedSafetensors;
            const dec = try q4_model.decodeTensorToF32(alloc, ef.dtype, raw);
            defer alloc.free(dec);
            @memcpy(x_emb[gt * h ..][0..h], dec);
        }
    }
    q4_ops.hcExpand(x_emb, streams, n_tok, h, hc);

    const router_gates = try alloc.alloc(f32, cfg.num_hidden_layers * n_tok * n_exp);
    errdefer alloc.free(router_gates);

    const attn_out = try alloc.alloc(f32, seq_len * h);
    defer alloc.free(attn_out);
    const blk_ins = try alloc.alloc(f32, n_tok * h);
    defer alloc.free(blk_ins);
    const mlp_injs = try alloc.alloc(f32, n_tok * hc);
    defer alloc.free(mlp_injs);
    const all_rids = try alloc.alloc(u16, n_tok * top_k);
    defer alloc.free(all_rids);
    const all_rwts = try alloc.alloc(f32, n_tok * top_k);
    defer alloc.free(all_rwts);
    const r_sums = try alloc.alloc(f32, n_tok * h);
    defer alloc.free(r_sums);

    var routed_bits: u64 = 0;
    var routed_elems: u64 = 0;
    var kbuf: [256]u8 = undefined;

    for (0..cfg.num_hidden_layers) |l| {
        const layer_file = if (quant_dir) |qd| try std.fmt.allocPrint(alloc, "{s}/layer_{d:0>2}.safetensors", .{ qd, l }) else null;
        defer if (layer_file) |p| alloc.free(p);
        var sr_q = if (is_quant) try shards.SourceReader.open(alloc, io, layer_file.?, .{}) else undefined;
        defer if (is_quant) sr_q.deinit();
        const sr_p: *shards.SourceReader = if (is_quant) &sr_q else &sr_bf16;

        const attn_hc_norm = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l}));
        defer alloc.free(attn_hc_norm);
        const attn_hc_down = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l}));
        defer alloc.free(attn_hc_down);
        const attn_hc_up = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l}));
        defer alloc.free(attn_hc_up);
        const attn_hc_inj = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l}));
        defer alloc.free(attn_hc_inj);
        const mlp_hc_norm = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l}));
        defer alloc.free(mlp_hc_norm);
        const mlp_hc_down = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l}));
        defer alloc.free(mlp_hc_down);
        const mlp_hc_up = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l}));
        defer alloc.free(mlp_hc_up);
        const mlp_hc_inj = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l}));
        defer alloc.free(mlp_hc_inj);
        const router_gate = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.gate.weight", .{l}));
        defer alloc.free(router_gate);
        const sh_gate_w = try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}));
        defer alloc.free(sh_gate_w);
        const sh_gate = try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj", .{l}), cfg.shared_expert_intermediate_size, h);
        defer alloc.free(sh_gate);
        const sh_up = try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj", .{l}), cfg.shared_expert_intermediate_size, h);
        defer alloc.free(sh_up);
        const sh_down = try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj", .{l}), h, cfg.shared_expert_intermediate_size);
        defer alloc.free(sh_down);

        const is_qsa = cfg.isFullAttnLayer(l);
        const is_ple = cfg.isPleLayer(l);
        const gdn_qkv = if (!is_qsa) try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{l}), cfg.gdnConvDim(), h) else null;
        defer if (gdn_qkv) |p| alloc.free(p);
        const gdn_z = if (!is_qsa) try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{l}), cfg.gdnVDim(), h) else null;
        defer if (gdn_z) |p| alloc.free(p);
        const gdn_out = if (!is_qsa) try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.out_proj", .{l}), h, cfg.gdnVDim()) else null;
        defer if (gdn_out) |p| alloc.free(p);
        const gdn_a = if (!is_qsa) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l})) else null;
        defer if (gdn_a) |p| alloc.free(p);
        const gdn_b = if (!is_qsa) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l})) else null;
        defer if (gdn_b) |p| alloc.free(p);
        const gdn_conv = if (!is_qsa) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l})) else null;
        defer if (gdn_conv) |p| alloc.free(p);
        const gdn_alog = if (!is_qsa) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l})) else null;
        defer if (gdn_alog) |p| alloc.free(p);
        const gdn_dt = if (!is_qsa) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l})) else null;
        defer if (gdn_dt) |p| alloc.free(p);
        const gdn_norm = if (!is_qsa) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l})) else null;
        defer if (gdn_norm) |p| alloc.free(p);

        const qsa_q = if (is_qsa) try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_proj", .{l}), cfg.num_attention_heads * 2 * cfg.head_dim, h) else null;
        defer if (qsa_q) |p| alloc.free(p);
        const qsa_k = if (is_qsa) try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_proj", .{l}), cfg.num_key_value_heads * cfg.head_dim, h) else null;
        defer if (qsa_k) |p| alloc.free(p);
        const qsa_v = if (is_qsa) try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.v_proj", .{l}), cfg.num_key_value_heads * cfg.head_dim, h) else null;
        defer if (qsa_v) |p| alloc.free(p);
        const qsa_o = if (is_qsa) try readDenseOrPlain8F32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.o_proj", .{l}), h, cfg.num_attention_heads * cfg.head_dim) else null;
        defer if (qsa_o) |p| alloc.free(p);
        const qsa_qn = if (is_qsa) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l})) else null;
        defer if (qsa_qn) |p| alloc.free(p);
        const qsa_kn = if (is_qsa) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l})) else null;
        defer if (qsa_kn) |p| alloc.free(p);

        const ple_kp = if (is_ple) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.key_proj.weight", .{l})) else null;
        defer if (ple_kp) |p| alloc.free(p);
        const ple_vp = if (is_ple) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.value_proj.weight", .{l})) else null;
        defer if (ple_vp) |p| alloc.free(p);
        const ple_nk = if (is_ple) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_key.weight", .{l})) else null;
        defer if (ple_nk) |p| alloc.free(p);
        const ple_nq = if (is_ple) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_query.weight", .{l})) else null;
        defer if (ple_nq) |p| alloc.free(p);
        const ple_nc = if (is_ple) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_conv.weight", .{l})) else null;
        defer if (ple_nc) |p| alloc.free(p);
        const ple_cw = if (is_ple) try readF32(alloc, sr_p, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.conv1d.weight", .{l})) else null;
        defer if (ple_cw) |p| alloc.free(p);

        for (0..n_ev) |si| {
            const s_seq = streams[si * seq_len * hch ..][0 .. seq_len * hch];
            const ple_e: ?[]f32 = if (is_ple)
                try gatherPleEval(alloc, sr_p, if (is_quant) &sr_ple else &sr_bf16, l, cfg, tokens[si * seq_len ..][0..seq_len], is_quant)
            else
                null;
            defer if (ple_e) |pe| alloc.free(pe);
            var ahc = try evalPleThenAttnHc(alloc, s_seq, ple_e, ple_kp, ple_vp, ple_nk, ple_nq, ple_nc, ple_cw, attn_hc_norm, attn_hc_down, attn_hc_up, attn_hc_inj, seq_len, cfg);
            defer ahc.deinit();
            if (!is_qsa) {
                const c_gdn = cfg.gdnConvDim();
                const vdim = cfg.gdnVDim();
                const qkv_b = try alloc.alloc(f32, seq_len * c_gdn);
                defer alloc.free(qkv_b);
                const z_b = try alloc.alloc(f32, seq_len * vdim);
                defer alloc.free(z_b);
                const a_b = try alloc.alloc(f32, seq_len * cfg.linear_num_value_heads);
                defer alloc.free(a_b);
                const b_b = try alloc.alloc(f32, seq_len * cfg.linear_num_value_heads);
                defer alloc.free(b_b);
                const gv_b = try alloc.alloc(f32, seq_len * vdim);
                defer alloc.free(gv_b);
                q4_ops.matmulNt(ahc.blk_in, gdn_qkv.?, qkv_b, seq_len, c_gdn, h);
                q4_ops.matmulNt(ahc.blk_in, gdn_z.?, z_b, seq_len, vdim, h);
                q4_ops.matmulNt(ahc.blk_in, gdn_a.?, a_b, seq_len, cfg.linear_num_value_heads, h);
                q4_ops.matmulNt(ahc.blk_in, gdn_b.?, b_b, seq_len, cfg.linear_num_value_heads, h);
                try q4_ops.gdnForward(alloc, qkv_b, z_b, a_b, b_b, gdn_conv.?, gdn_alog.?, gdn_dt.?, gdn_norm.?, gv_b, seq_len, cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_conv_kernel_dim, cfg.output_gate_is_silu, cfg.rms_norm_eps);
                q4_ops.matmulNt(gv_b, gdn_out.?, attn_out, seq_len, h, vdim);
            } else {
                const qdim2 = cfg.num_attention_heads * 2 * cfg.head_dim;
                const kvdim = cfg.num_key_value_heads * cfg.head_dim;
                const q_b = try alloc.alloc(f32, seq_len * qdim2);
                defer alloc.free(q_b);
                const k_b = try alloc.alloc(f32, seq_len * kvdim);
                defer alloc.free(k_b);
                const v_b = try alloc.alloc(f32, seq_len * kvdim);
                defer alloc.free(v_b);
                const ao_b = try alloc.alloc(f32, seq_len * cfg.num_attention_heads * cfg.head_dim);
                defer alloc.free(ao_b);
                q4_ops.matmulNt(ahc.blk_in, qsa_q.?, q_b, seq_len, qdim2, h);
                q4_ops.matmulNt(ahc.blk_in, qsa_k.?, k_b, seq_len, kvdim, h);
                q4_ops.matmulNt(ahc.blk_in, qsa_v.?, v_b, seq_len, kvdim, h);
                try q4_ops.qsaAttnForward(alloc, q_b, k_b, v_b, qsa_qn.?, qsa_kn.?, ao_b, seq_len, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps);
                q4_ops.matmulNt(ao_b, qsa_o.?, attn_out, seq_len, h, cfg.num_attention_heads * cfg.head_dim);
            }
            q4_ops.hcCombineInplace(s_seq, attn_out, ahc.inj_alpha, seq_len, h, hc);
            var mhc = try q4_ops.hcSublayerIn(alloc, s_seq, mlp_hc_norm, mlp_hc_down, mlp_hc_up, mlp_hc_inj, seq_len, h, hc, r_hc, cfg.rms_norm_eps);
            defer mhc.deinit();

            const sh_inter = cfg.shared_expert_intermediate_size;
            const sh_g = try alloc.alloc(f32, seq_len * sh_inter);
            defer alloc.free(sh_g);
            const sh_u = try alloc.alloc(f32, seq_len * sh_inter);
            defer alloc.free(sh_u);
            const sh_o = try alloc.alloc(f32, seq_len * h);
            defer alloc.free(sh_o);
            q4_ops.matmulNt(mhc.blk_in, sh_gate, sh_g, seq_len, sh_inter, h);
            q4_ops.matmulNt(mhc.blk_in, sh_up, sh_u, seq_len, sh_inter, h);
            for (0..seq_len * sh_inter) |ii| sh_g[ii] = @floatCast(q4_ops.siluF64(sh_g[ii]) * @as(f64, sh_u[ii]));
            q4_ops.matmulNt(sh_g, sh_down, sh_o, seq_len, h, sh_inter);
            for (0..seq_len) |t| {
                var dot: f64 = 0.0;
                for (0..h) |d| dot += @as(f64, mhc.blk_in[t * h + d]) * @as(f64, sh_gate_w[d]);
                const sg = q4_ops.sigmoidF64(dot);
                for (0..h) |d| sh_o[t * h + d] = @floatCast(@as(f64, sh_o[t * h + d]) * sg);
            }
            q4_ops.hcCombineInplace(s_seq, sh_o, mhc.inj_alpha, seq_len, h, hc);

            // Capture raw router gate logits for Pillar 3 fidelity check.
            const rg_dst = router_gates[(l * n_tok + si * seq_len) * n_exp ..][0 .. seq_len * n_exp];
            q4_ops.matmulNt(mhc.blk_in, router_gate, rg_dst, seq_len, n_exp, h);
            try q4_ops.routerTopkForward(alloc, mhc.blk_in, router_gate, all_rids[si * seq_len * top_k ..][0 .. seq_len * top_k], all_rwts[si * seq_len * top_k ..][0 .. seq_len * top_k], seq_len, h, n_exp, top_k, cfg.norm_topk_prob);
            @memcpy(blk_ins[si * seq_len * h ..][0 .. seq_len * h], mhc.blk_in);
            @memcpy(mlp_injs[si * seq_len * hc ..][0 .. seq_len * hc], mhc.inj_alpha);
        }

        // Batched CSR routed MoE pass (streams each expert once).
        const counts = try alloc.alloc(usize, n_exp);
        defer alloc.free(counts);
        @memset(counts, 0);
        for (all_rids) |eid| counts[eid] += 1;
        const offsets = try alloc.alloc(usize, n_exp + 1);
        defer alloc.free(offsets);
        offsets[0] = 0;
        for (0..n_exp) |ei| offsets[ei + 1] = offsets[ei] + counts[ei];
        const csr_tok = try alloc.alloc(u32, n_tok * top_k);
        defer alloc.free(csr_tok);
        const csr_rw = try alloc.alloc(f32, n_tok * top_k);
        defer alloc.free(csr_rw);
        const cursors = try alloc.alloc(usize, n_exp);
        defer alloc.free(cursors);
        @memcpy(cursors, offsets[0..n_exp]);
        for (0..n_tok) |gt| {
            for (0..top_k) |kk| {
                const p = gt * top_k + kk;
                const ei = all_rids[p];
                const dst = cursors[ei];
                cursors[ei] = dst + 1;
                csr_tok[dst] = @intCast(gt);
                csr_rw[dst] = all_rwts[p];
            }
        }
        @memset(r_sums, 0.0);
        var max_cnt: usize = 0;
        for (counts) |c| max_cnt = @max(max_cnt, c);
        if (max_cnt > 0) {
            const x_e = try alloc.alloc(f32, max_cnt * h);
            defer alloc.free(x_e);
            const gu_e = try alloc.alloc(f32, max_cnt * 2 * inter);
            defer alloc.free(gu_e);
            const mid_e = try alloc.alloc(f32, max_cnt * inter);
            defer alloc.free(mid_e);
            const y_e = try alloc.alloc(f32, max_cnt * h);
            defer alloc.free(y_e);
            const gu_name = try std.fmt.allocPrint(alloc, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{l});
            defer alloc.free(gu_name);
            const dn_name = try std.fmt.allocPrint(alloc, "model.language_model.layers.{d}.mlp.experts.down_proj", .{l});
            defer alloc.free(dn_name);

            for (0..n_exp) |ei| {
                const m = counts[ei];
                if (m == 0) continue;
                const s0 = offsets[ei];
                for (0..m) |i| @memcpy(x_e[i * h ..][0..h], blk_ins[csr_tok[s0 + i] * h ..][0..h]);
                if (is_quant) {
                    const p13 = try std.fmt.bufPrint(&kbuf, "L{d}.moe.e{d}.w13", .{ l, ei });
                    var w13 = try EvalQuantProj.loadFromReader(alloc, &sr_q, p13, 2 * inter, h, cfg.hi2_rot_in, 1);
                    defer w13.deinit(alloc);
                    const p2 = try std.fmt.bufPrint(&kbuf, "L{d}.moe.e{d}.w2", .{ l, ei });
                    var w2 = try EvalQuantProj.loadFromReader(alloc, &sr_q, p2, h, inter, cfg.hi2_rot_in, 128);
                    defer w2.deinit(alloc);
                    routed_bits += w13.bits_stored + w2.bits_stored;
                    routed_elems += 2 * inter * h + h * inter;
                    try w13.forwardBatch(alloc, x_e[0 .. m * h], m, gu_e[0 .. m * 2 * inter]);
                    for (0..m) |i| {
                        const g = gu_e[i * 2 * inter ..][0..inter];
                        const u = gu_e[i * 2 * inter + inter ..][0..inter];
                        const md = mid_e[i * inter ..][0..inter];
                        for (0..inter) |j| md[j] = @floatCast(q4_ops.siluF64(g[j]) * @as(f64, u[j]));
                    }
                    try w2.forwardBatch(alloc, mid_e[0 .. m * inter], m, y_e[0 .. m * h]);
                } else {
                    const w13_f = try q4_engine.readStackedExpertF32(alloc, &sr_bf16, gu_name, ei, 2 * inter, h);
                    defer alloc.free(w13_f);
                    const w2_f = try q4_engine.readStackedExpertF32(alloc, &sr_bf16, dn_name, ei, h, inter);
                    defer alloc.free(w2_f);
                    q4_ops.matmulNt(x_e[0 .. m * h], w13_f, gu_e[0 .. m * 2 * inter], m, 2 * inter, h);
                    for (0..m) |i| {
                        const g = gu_e[i * 2 * inter ..][0..inter];
                        const u = gu_e[i * 2 * inter + inter ..][0..inter];
                        const md = mid_e[i * inter ..][0..inter];
                        for (0..inter) |j| md[j] = @floatCast(q4_ops.siluF64(g[j]) * @as(f64, u[j]));
                    }
                    q4_ops.matmulNt(mid_e[0 .. m * inter], w2_f, y_e[0 .. m * h], m, h, inter);
                }
                for (0..m) |i| {
                    const gt = csr_tok[s0 + i];
                    const rw: f64 = csr_rw[s0 + i];
                    const dst = r_sums[gt * h ..][0..h];
                    const src = y_e[i * h ..][0..h];
                    for (0..h) |d| dst[d] = @floatCast(@as(f64, dst[d]) + rw * @as(f64, src[d]));
                }
            }
        }
        for (0..n_ev) |si| {
            q4_ops.hcCombineInplace(streams[si * seq_len * hch ..][0 .. seq_len * hch], r_sums[si * seq_len * h ..][0 .. seq_len * h], mlp_injs[si * seq_len * hc ..][0 .. seq_len * hc], seq_len, h, hc);
        }
        if ((l + 1) % 10 == 0 or l == 0 or l + 1 == cfg.num_hidden_layers) {
            std.debug.print("  [{s}] layer {d:2}/{d} done\n", .{ if (is_quant) "hi2_v7" else "bf16", l + 1, cfg.num_hidden_layers });
        }
    }

    const head_sr: *shards.SourceReader = if (is_quant) &sr_head else &sr_bf16;
    const f_norm = try readF32(alloc, head_sr, if (is_quant) "final_hc.norm" else "model.language_model.hyper_connection_mixer.hc_norm.weight");
    defer alloc.free(f_norm);
    const f_down = try readF32(alloc, head_sr, if (is_quant) "final_hc.down" else "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    defer alloc.free(f_down);
    const f_up = try readF32(alloc, head_sr, if (is_quant) "final_hc.up" else "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    defer alloc.free(f_up);
    const lm_w = try readDenseOrPlain8F32(alloc, head_sr, "lm_head", cfg.vocab_size, h);
    defer alloc.free(lm_w);

    const x_final = try alloc.alloc(f32, n_tok * h);
    defer alloc.free(x_final);
    for (0..n_ev) |si| {
        var fhc = try q4_ops.hcSublayerIn(alloc, streams[si * seq_len * hch ..][0 .. seq_len * hch], f_norm, f_down, f_up, null, seq_len, h, hc, r_hc, cfg.rms_norm_eps);
        defer fhc.deinit();
        @memcpy(x_final[si * seq_len * h ..][0 .. seq_len * h], fhc.blk_in);
    }
    const logits = try alloc.alloc(f32, n_tok * cfg.vocab_size);
    errdefer alloc.free(logits);
    q4_ops.matmulNt(x_final, lm_w, logits, n_tok, cfg.vocab_size, h);

    const wall_s = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) * 1e-9;
    return .{
        .logits = logits,
        .router_gates = router_gates,
        .routed_bpw = if (routed_elems > 0) @as(f64, @floatFromInt(routed_bits)) / @as(f64, @floatFromInt(routed_elems)) else 16.0,
        .wall_s = wall_s,
    };
}

fn summarizeEval(
    alloc: Allocator,
    label: []const u8,
    bpw: f64,
    ref_logits: []const f32,
    cand_logits: []const f32,
    ref_gates: []const f32,
    cand_gates: []const f32,
    tokens: []const u32,
    n_ev: usize,
    seq_len: usize,
    vocab: usize,
    n_layers: usize,
    n_exp: usize,
    top_k: usize,
    post_pos: usize,
    wall_s: f64,
) !void {
    const n_tok = n_ev * seq_len;
    const stats = try alloc.alloc(eval_v7.TokenLogitStats, n_tok);
    defer alloc.free(stats);
    const poss = try alloc.alloc(usize, n_tok);
    defer alloc.free(poss);
    var nll_sum: f64 = 0.0;
    var nll_cnt: usize = 0;
    for (0..n_ev) |wi| {
        for (0..seq_len) |t| {
            const gi = wi * seq_len + t;
            poss[gi] = t;
            const rl = ref_logits[gi * vocab ..][0..vocab];
            const cl = cand_logits[gi * vocab ..][0..vocab];
            const next_t: ?u32 = if (t + 1 < seq_len) tokens[gi + 1] else null;
            stats[gi] = eval_v7.computeTokenLogitTailStats(rl, cl, next_t);
            if (next_t) |tid| {
                var mx: f64 = -std.math.inf(f64);
                for (cl) |lv| mx = @max(mx, @as(f64, lv));
                var se: f64 = 0.0;
                for (cl) |lv| se += @exp(@as(f64, lv) - mx);
                nll_sum += mx + @log(se) - @as(f64, cl[tid]);
                nll_cnt += 1;
            }
        }
    }
    const tail = try eval_v7.summarizeLogitTailMetrics(alloc, stats, poss, post_pos);
    const rf = try eval_v7.computeRouterFidelity(alloc, ref_gates, cand_gates, n_layers * n_tok, n_exp, top_k);
    const nll = nll_sum / @as(f64, @floatFromInt(nll_cnt));
    std.debug.print(
        "  [{s:<8}] routed_bpw={d:.4} PPL={d:6.2} NLL={d:.4} MeanKLD={d:.5} MedKLD={d:.5} PostKLD={d:.5} Top1={d:6.2}% Top5={d:6.2}% ConfFlip={d:5.2}%({d}/{d}) HMFlip={d:5.2}%({d}/{d}) HPFlip={d:5.2}%({d}/{d}) RouterTopK={d:6.2}% RouterKL={d:.5} wall={d:.1}s\n",
        .{
            label,
            bpw,
            @exp(nll),
            nll,
            tail.mean_kl,
            tail.median_kl,
            tail.post_window_kl,
            tail.top1_pct,
            tail.top5_pct,
            tail.conf_flip_pct,
            tail.conf_flips,
            tail.conf_eligible,
            tail.hm_flip_pct,
            tail.hm_flips,
            tail.hm_eligible,
            tail.hp_flip_pct,
            tail.hp_flips,
            tail.hp_eligible,
            rf.topk_agreement_pct,
            rf.gate_kl,
            wall_s,
        },
    );
}

pub fn runCli(alloc: Allocator, io: std.Io, raw_args: []const []const u8) !void {
    const cfg_arg = parseArgs(raw_args) catch |err| switch (err) {
        error.HelpShown => return,
        else => return err,
    };
    const cfg_path = try std.fs.path.join(alloc, &.{ cfg_arg.bf16_dir, "config.json" });
    defer alloc.free(cfg_path);
    const cf = try openFileFlex(io, cfg_path);
    defer cf.close(io);
    var cfr = cf.reader(io, &.{});
    const cfg_bytes = try cfr.interface.allocRemaining(alloc, .limited(16 * 1024 * 1024));
    defer alloc.free(cfg_bytes);
    const mcfg = try q4_cfg.parseConfigJson(alloc, cfg_bytes);
    try mcfg.enforceQsaIndexerBudget(cfg_arg.seq_len);

    const tokens = try loadTokensBinFlat(alloc, io, cfg_arg.eval_tokens_bin, cfg_arg.eval_windows * cfg_arg.seq_len);
    defer alloc.free(tokens);

    std.debug.print(
        "\n=== Qwen4-35B-A3B 6-PILLAR EVAL (layers={d}, eval={d}x{d}={d} real tok, post_window pos>={d}) ===\n",
        .{ mcfg.num_hidden_layers, cfg_arg.eval_windows, cfg_arg.seq_len, cfg_arg.eval_windows * cfg_arg.seq_len, cfg_arg.post_window_pos },
    );
    var ref = try runEvalPass(alloc, io, mcfg, tokens, cfg_arg.eval_windows, cfg_arg.seq_len, cfg_arg.bf16_dir, null);
    defer ref.deinit(alloc);
    try summarizeEval(alloc, "bf16", 16.0, ref.logits, ref.logits, ref.router_gates, ref.router_gates, tokens, cfg_arg.eval_windows, cfg_arg.seq_len, mcfg.vocab_size, mcfg.num_hidden_layers, mcfg.num_experts, mcfg.num_experts_per_tok, cfg_arg.post_window_pos, ref.wall_s);

    if (cfg_arg.quant_dir) |qd| {
        var cand = try runEvalPass(alloc, io, mcfg, tokens, cfg_arg.eval_windows, cfg_arg.seq_len, cfg_arg.bf16_dir, qd);
        defer cand.deinit(alloc);
        try summarizeEval(alloc, "hi2_v7", cand.routed_bpw, ref.logits, cand.logits, ref.router_gates, cand.router_gates, tokens, cfg_arg.eval_windows, cfg_arg.seq_len, mcfg.vocab_size, mcfg.num_hidden_layers, mcfg.num_experts, mcfg.num_experts_per_tok, cfg_arg.post_window_pos, cand.wall_s);
    }
}

test "qwen4_eval parses CLI args cleanly" {
    const c = try parseArgs(&.{ "--bf16", "/models/Qwen4-35B-A3B", "--quant", "/out/q4", "--eval-tokens-bin", "/tmp/ev.bin", "--eval-windows", "8", "--seq-len", "256" });
    try std.testing.expectEqual(@as(usize, 8), c.eval_windows);
    try std.testing.expectEqual(@as(usize, 256), c.seq_len);
}

test "qwen4_eval applies PLE before attn_hc (matches hix2 forward.zig)" {
    const alloc = std.testing.allocator;
    const cfg = q4_cfg.Config{
        .hidden_size = 4,
        .hc_count = 2,
        .hc_lowrank = 2,
        .ple_embed_dim = 4,
        .ple_conv_kernel_size = 2,
        .ngram_size = 2,
        .rms_norm_eps = 1e-6,
    };
    const m: usize = 2;
    const h = cfg.hidden_size;
    const hc = cfg.hc_count;
    const hch = cfg.hcHidden();
    const r_hc = cfg.hc_lowrank;

    var s_fn = [_]f32{ 0.1, -0.2, 0.3, 0.4, -0.1, 0.5, -0.3, 0.2, 0.2, 0.1, -0.4, 0.3, 0.5, -0.2, 0.1, -0.1 };
    var s_ref = s_fn;
    var s_bug = s_fn;
    const ple_e = [_]f32{ 0.8, -0.5, 0.2, 0.9, -0.3, 0.7, 0.6, -0.4 };
    const ple_kp = [_]f32{
        0.5, 0.1, -0.2, 0.3, -0.1, 0.4, 0.2, -0.3,
        0.2, -0.3, 0.5, 0.1, 0.3, 0.2, -0.4, 0.6,
        -0.2, 0.5, 0.1, 0.4, 0.6, -0.1, 0.3, 0.2,
        0.1, 0.3, -0.5, 0.2, -0.4, 0.2, 0.5, -0.1,
    };
    const ple_vp = [_]f32{
        0.7, -0.2, 0.4, 0.1, -0.3, 0.8, 0.2, -0.5,
        0.5, 0.3, -0.6, 0.4, 0.2, -0.1, 0.9, 0.3,
    };
    const zero_hch: [8]f32 = @splat(0.0);
    const conv_w = [_]f32{ 0.2, 0.3, -0.1, 0.4, 0.3, -0.2, 0.5, 0.1, 0.1, 0.2, -0.3, 0.4, 0.2, 0.1, 0.4, -0.2 };
    const down_w = [_]f32{ 0.2, -0.1, 0.3, 0.1, -0.2, 0.4, 0.1, -0.3, -0.1, 0.3, 0.2, -0.2, 0.4, -0.1, -0.3, 0.2 };
    const up_w = [_]f32{ 0.3, -0.2, 0.1, 0.4, -0.2, 0.3, 0.4, -0.1, 0.2, 0.1, -0.3, 0.5, 0.1, -0.4, 0.5, 0.2 };
    const inj_w = [_]f32{ 0.3, -0.1, 0.2, 0.4, -0.3, 0.2, 0.1, -0.2, -0.2, 0.4, 0.1, -0.3, 0.5, -0.1, 0.2, 0.3 };

    var got = try evalPleThenAttnHc(alloc, &s_fn, &ple_e, &ple_kp, &ple_vp, &zero_hch, &zero_hch, &zero_hch, &conv_w, &zero_hch, &down_w, &up_w, &inj_w, m, cfg);
    defer got.deinit();

    // Expected order: PLE first, then attn_hc.
    try q4_ops.pleForwardInplace(alloc, &s_ref, &ple_e, &ple_kp, &ple_vp, &zero_hch, &zero_hch, &zero_hch, &conv_w, m, h, hc, cfg.ple_embed_dim, cfg.ple_conv_kernel_size, cfg.ngram_size, cfg.rms_norm_eps);
    var ref = try q4_ops.hcSublayerIn(alloc, &s_ref, &zero_hch, &down_w, &up_w, &inj_w, m, h, hc, r_hc, cfg.rms_norm_eps);
    defer ref.deinit();

    // Buggy order: attn_hc before PLE produces materially different blk_in and inj_alpha.
    var bug = try q4_ops.hcSublayerIn(alloc, &s_bug, &zero_hch, &down_w, &up_w, &inj_w, m, h, hc, r_hc, cfg.rms_norm_eps);
    defer bug.deinit();
    try q4_ops.pleForwardInplace(alloc, &s_bug, &ple_e, &ple_kp, &ple_vp, &zero_hch, &zero_hch, &zero_hch, &conv_w, m, h, hc, cfg.ple_embed_dim, cfg.ple_conv_kernel_size, cfg.ngram_size, cfg.rms_norm_eps);

    try std.testing.expectEqualSlices(f32, &s_ref, &s_fn);
    try std.testing.expectEqualSlices(f32, ref.blk_in, got.blk_in);
    try std.testing.expectEqualSlices(f32, ref.inj_alpha, got.inj_alpha);
    _ = hch;
    var max_diff: f32 = 0.0;
    for (ref.blk_in, bug.blk_in) |a, b| max_diff = @max(max_diff, @abs(a - b));
    try std.testing.expect(max_diff > 1e-2);
}
