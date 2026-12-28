// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! End-to-end streaming 40-layer Qwen4-35B-A3B HI2 v7 PTQ + `FrozenPrefixCache`
//! QAD engine using real 15-domain text corpora (`tools/calib/corpus_v7_manifest.json`).
//!
//! Uses verified HuggingFace `Qwen/Qwen4-35B-A3B` tensor names:
//!   - `model.language_model.embed_tokens.weight`
//!   - `model.language_model.hyper_connection_mixer.{hc_norm,input_mix_weight_down,input_mix_weight_up}.weight`
//!   - `model.language_model.layers.{l}.attn_hyper_connection.*`
//!   - `model.language_model.layers.{l}.mlp_hyper_connection.*`
//!   - `model.language_model.layers.{l}.linear_attn.{in_proj_qkv,in_proj_z,out_proj,in_proj_a,in_proj_b,conv1d,norm}.weight`, `A_log`, `dt_bias`
//!   - `model.language_model.layers.{l}.self_attn.{q_proj,k_proj,v_proj,o_proj,q_norm,k_norm}.weight`
//!   - `model.language_model.layers.{l}.ple.{key_proj,value_proj,norm_key,norm_query,norm_conv,conv1d}.weight`
//!   - `model.language_model.layers.{l}.ple.ple_embedding.{layer_multipliers,ngram_heads_offsets,ngram_heads_vocab_sizes}`
//!   - `model.language_model.layers.{l}.ple.ple_embedding.ngram_embedding.shard_{s}.weight`
//!   - `model.language_model.layers.{l}.mlp.{gate,shared_expert_gate}.weight`
//!   - `model.language_model.layers.{l}.mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight`
//!   - `model.language_model.layers.{l}.mlp.experts.{gate_up_proj,down_proj}`
//!   - `lm_head.weight`

const std = @import("std");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const hi2_v7 = @import("hi2_v7");
const hi2_v7_quant = @import("hi2_v7_quant");
const shards = @import("safetensors_shards");
const sw = @import("safetensors_write");
const tok_mod = @import("tokenizer");
const calib_m = @import("calib_manifest.zig");
const qad_eval = @import("qad_eval.zig");
const layerwise = @import("qad_layerwise.zig");
const q4_cfg = @import("qwen4_config.zig");
const q4_ops = @import("qad_qwen4_ops.zig");
const q4_layer = @import("qad_qwen4_layer.zig");
const q4_model = @import("qad_qwen4_model.zig");

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    const rounded = u +% (0x7FFF + lsb);
    return @intCast(rounded >> 16);
}

pub inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

fn openFileFlex(io: std.Io, path: []const u8, opts: std.Io.Dir.OpenFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, opts);
    return std.Io.Dir.cwd().openFile(io, path, opts);
}

fn createFileFlex(io: std.Io, path: []const u8, opts: std.Io.Dir.CreateFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.createFileAbsolute(io, path, opts);
    return std.Io.Dir.cwd().createFile(io, path, opts);
}

/// Disk-backed BF16 ping-pong activation store (`[num_seqs, seq_len, dim]`).
/// For `512 x 2048 x 8192 x 2 B`, one store is exactly `16 GiB` (`32 GiB` pair).
pub const Bf16CalibStore = struct {
    io: std.Io,
    file: std.Io.File,
    path: []u8,
    allocator: Allocator,
    num_seqs: usize,
    seq_len: usize,
    dim: usize,
    bf16_buf: []u16,

    pub fn initFile(
        allocator: Allocator,
        io: std.Io,
        path: []const u8,
        num_seqs: usize,
        seq_len: usize,
        dim: usize,
    ) !Bf16CalibStore {
        if (std.fs.path.dirname(path)) |parent| {
            if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        const f = try createFileFlex(io, path, .{ .read = true, .truncate = true });
        errdefer f.close(io);
        const total_bytes: u64 = @as(u64, num_seqs) * @as(u64, seq_len) * @as(u64, dim) * 2;
        if (total_bytes > 0) try f.setLength(io, total_bytes);
        const p_dup = try allocator.dupe(u8, path);
        errdefer allocator.free(p_dup);
        const buf = try allocator.alloc(u16, seq_len * dim);
        return .{
            .io = io,
            .file = f,
            .path = p_dup,
            .allocator = allocator,
            .num_seqs = num_seqs,
            .seq_len = seq_len,
            .dim = dim,
            .bf16_buf = buf,
        };
    }

    pub fn deinit(self: *Bf16CalibStore) void {
        self.file.close(self.io);
        self.allocator.free(self.bf16_buf);
        self.allocator.free(self.path);
        self.* = undefined;
    }

    pub fn writeSeq(self: *Bf16CalibStore, seq_idx: usize, x_f32: []const f32) !void {
        const elems = self.seq_len * self.dim;
        std.debug.assert(seq_idx < self.num_seqs and x_f32.len == elems);
        for (0..elems) |i| self.bf16_buf[i] = f32ToBf16(x_f32[i]);
        const off: u64 = @as(u64, seq_idx) * @as(u64, elems) * 2;
        try self.file.writePositionalAll(self.io, std.mem.sliceAsBytes(self.bf16_buf), off);
    }

    pub fn readSeqInto(self: *Bf16CalibStore, seq_idx: usize, out_f32: []f32) !void {
        const elems = self.seq_len * self.dim;
        std.debug.assert(seq_idx < self.num_seqs and out_f32.len == elems);
        const off: u64 = @as(u64, seq_idx) * @as(u64, elems) * 2;
        const n = try self.file.readPositionalAll(self.io, std.mem.sliceAsBytes(self.bf16_buf), off);
        if (n != elems * 2) return error.TruncatedCalibStore;
        for (0..elems) |i| out_f32[i] = bf16ToF32(self.bf16_buf[i]);
    }
};

pub const RealDomainSplits = struct {
    allocator: Allocator,
    train_tokens: []u32, // [n_train * seq_len]
    eval_tokens: []u32, // [n_eval * seq_len]
    n_train: usize,
    n_eval: usize,
    seq_len: usize,
    per_cat_train_tokens: [calib_m.DOMAIN_WEIGHTS.len]usize,
    per_cat_eval_tokens: [calib_m.DOMAIN_WEIGHTS.len]usize,
    provenance: calib_m.Provenance,

    pub fn deinit(self: *RealDomainSplits) void {
        self.allocator.free(self.train_tokens);
        self.allocator.free(self.eval_tokens);
        self.provenance.deinit(self.allocator);
        self.* = undefined;
    }
};

fn readRangeBytes(io: std.Io, allocator: Allocator, path: []const u8, off: u64, len: usize) ![]u8 {
    const f = try openFileFlex(io, path, .{});
    defer f.close(io);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    const n = try f.readPositionalAll(io, buf, off);
    if (n != len) return error.TruncatedCorpusFile;
    return buf;
}

/// Loads balanced 15-domain real-text windows from `<corpus_dir>/categories/{name}.txt`,
/// strictly reserving each domain's final 10% byte tail for disjoint 6-pillar eval.
/// Never falls back to synthetic data.
pub fn loadRealDomainSplits(
    allocator: Allocator,
    io: std.Io,
    corpus_path: []const u8,
    manifest_sha: []const u8,
    tok: *const tok_mod.BpeTokenizer,
    n_train: usize,
    n_eval: usize,
    seq_len: usize,
) !RealDomainSplits {
    try calib_m.enforceTokenFloor(n_train * seq_len, true);
    if (n_eval == 0 or seq_len < 2) return error.InvalidSplitConfig;

    var paths = try calib_m.resolveCorpusPaths(allocator, corpus_path);
    defer paths.deinit(allocator);
    var provenance = try calib_m.verifyCorpusBundle(allocator, io, corpus_path, paths, manifest_sha);
    errdefer provenance.deinit(allocator);

    var train_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    calib_m.allocateDomainQuotas(n_train, &train_quotas);
    calib_m.allocateDomainQuotas(n_eval, &eval_quotas);

    const train_toks = try allocator.alloc(u32, n_train * seq_len);
    errdefer allocator.free(train_toks);
    const eval_toks = try allocator.alloc(u32, n_eval * seq_len);
    errdefer allocator.free(eval_toks);

    var per_cat_tr: [calib_m.DOMAIN_WEIGHTS.len]usize = @splat(0);
    var per_cat_ev: [calib_m.DOMAIN_WEIGHTS.len]usize = @splat(0);
    var tr_cursor: usize = 0;
    var ev_cursor: usize = 0;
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

        // Train windows strictly inside [0, split.train_end).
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
                @memcpy(train_toks[tr_cursor * seq_len ..][0..seq_len], ids[0..seq_len]);
                tr_cursor += 1;
                per_cat_tr[ci] += seq_len;
            }
        }

        // Eval windows strictly inside [split.eval_start, split.eval_end).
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
                @memcpy(eval_toks[ev_cursor * seq_len ..][0..seq_len], ids[0..seq_len]);
                ev_cursor += 1;
                per_cat_ev[ci] += seq_len;
            }
        }
    }

    return .{
        .allocator = allocator,
        .train_tokens = train_toks,
        .eval_tokens = eval_toks,
        .n_train = n_train,
        .n_eval = n_eval,
        .seq_len = seq_len,
        .per_cat_train_tokens = per_cat_tr,
        .per_cat_eval_tokens = per_cat_ev,
        .provenance = provenance,
    };
}

/// Computes exact Qwen4 PLE n-gram row IDs matching `src/model/qwen4/ngram.zig`.
pub fn computePleRowIds(
    tokens: []const u32,
    eos_token_id: u32,
    ngram_size: usize,
    heads_per_ngram: usize,
    multipliers: []const i64,
    head_vocab_sizes: []const i64,
    head_offsets: []const i64,
    out_row_ids: []u64,
) !void {
    if (ngram_size < 2 or ngram_size > 16 or heads_per_ngram == 0) return error.UnsupportedDimensions;
    const total_heads = (ngram_size - 1) * heads_per_ngram;
    if (out_row_ids.len != tokens.len * total_heads) return error.LengthMismatch;
    var ctx_toks: [16]i64 = undefined;
    for (0..tokens.len) |t| {
        ctx_toks[0] = @intCast(tokens[t]);
        var crossed = false;
        var shift: usize = 1;
        while (shift < ngram_size) : (shift += 1) {
            if (crossed or t < shift) {
                ctx_toks[shift] = @intCast(eos_token_id);
                if (t < shift) crossed = true;
            } else {
                const prev = tokens[t - shift];
                if (prev == eos_token_id) crossed = true;
                ctx_toks[shift] = @intCast(prev);
            }
        }
        const base = t * total_heads;
        for (0..total_heads) |g| {
            const order = (g / heads_per_ngram) + 2;
            var mixed: i64 = ctx_toks[0] *% multipliers[0];
            var k: usize = 1;
            while (k < order) : (k += 1) mixed ^= ctx_toks[k] *% multipliers[k];
            const sz = head_vocab_sizes[g];
            var rem = @rem(mixed, sz);
            if (rem < 0) rem += sz;
            out_row_ids[base + g] = @intCast(rem + head_offsets[g]);
        }
    }
}

fn readI64Field(allocator: Allocator, sr: *shards.SourceReader, name: []const u8) ![]i64 {
    const f = sr.getField(name) orelse return error.MissingTensor;
    const bytes = try sr.readField(allocator, f);
    defer allocator.free(bytes);
    if ((bytes.len % 8) != 0) return error.InvalidTensorPayload;
    const n = bytes.len / 8;
    const out = try allocator.alloc(i64, n);
    for (0..n) |i| out[i] = std.mem.readInt(i64, bytes[i * 8 ..][0..8], .little);
    return out;
}

fn readF32Field(allocator: Allocator, sr: *shards.SourceReader, name: []const u8) ![]f32 {
    const f = sr.getField(name) orelse return error.MissingTensor;
    const bytes = try sr.readField(allocator, f);
    defer allocator.free(bytes);
    return q4_model.decodeTensorToF32(allocator, f.dtype, bytes);
}

/// Reads a single `[rows, cols]` expert slice from a stacked 3D BF16/F16/F32
/// tensor (`[E, rows, cols]` or transposed `[E, cols, rows]`) without loading
/// all 256 experts into RAM simultaneously.
pub fn readStackedExpertF32(
    allocator: Allocator,
    sr: *shards.SourceReader,
    name: []const u8,
    expert_idx: usize,
    exp_rows: usize,
    exp_cols: usize,
) ![]f32 {
    const f = sr.getField(name) orelse return error.MissingTensor;
    if (f.shape.len != 3 or expert_idx >= f.shape[0]) return error.InvalidTensorShape;
    const elem_sz: usize = if (std.mem.eql(u8, f.dtype, "F32"))
        4
    else if (std.mem.eql(u8, f.dtype, "BF16") or std.mem.eql(u8, f.dtype, "F16"))
        2
    else
        return error.UnsupportedTensorDType;
    const slice_elems = exp_rows * exp_cols;
    const slice_bytes = slice_elems * elem_sz;
    const shard = &sr.shards[f.shard_index];
    if (shard.file == null) shard.file = try openFileFlex(sr.io, shard.path, .{});
    const raw = try allocator.alloc(u8, slice_bytes);
    defer allocator.free(raw);
    const off = f.data_offset + @as(u64, expert_idx) * @as(u64, slice_bytes);
    const n = try shard.file.?.readPositionalAll(sr.io, raw, off);
    if (n != slice_bytes) return error.TruncatedSafetensors;
    const dec = try q4_model.decodeTensorToF32(allocator, f.dtype, raw);
    if (f.shape[1] == exp_rows and f.shape[2] == exp_cols) return dec;
    if (f.shape[1] == exp_cols and f.shape[2] == exp_rows) {
        // Transpose `[cols, rows]` -> `[rows, cols]`.
        defer allocator.free(dec);
        const tr = try allocator.alloc(f32, slice_elems);
        for (0..exp_rows) |r| {
            for (0..exp_cols) |c| tr[r * exp_cols + c] = dec[c * exp_rows + r];
        }
        return tr;
    }
    allocator.free(dec);
    return error.InvalidTensorShape;
}

/// Gathers `ple_e [tokens, ple_dim]` on demand directly from `shard_{0..}.weight`
/// without holding the full 40 GB BF16 PLE table in RAM.
pub fn gatherPleEmbeddingF32(
    allocator: Allocator,
    sr: *shards.SourceReader,
    layer_idx: usize,
    cfg: q4_cfg.Config,
    tokens: []const u32,
) ![]f32 {
    var kbuf: [256]u8 = undefined;
    const mults = try readI64Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.layer_multipliers", .{layer_idx}));
    defer allocator.free(mults);
    const offs = try readI64Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_offsets", .{layer_idx}));
    defer allocator.free(offs);
    const vszs = try readI64Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_heads_vocab_sizes", .{layer_idx}));
    defer allocator.free(vszs);

    const total_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    const head_dim = cfg.ple_embed_dim / total_heads;
    const row_ids = try allocator.alloc(u64, tokens.len * total_heads);
    defer allocator.free(row_ids);
    try computePleRowIds(tokens, cfg.eos_token_id, cfg.ngram_size, cfg.heads_per_ngram, mults, vszs, offs, row_ids);

    // Derive exact shard_rows from shard_0.weight shape.
    const s0_name = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_0.weight", .{layer_idx});
    const s0 = sr.getField(s0_name) orelse return error.MissingTensor;
    const shard_rows: u64 = @intCast(s0.shape[0]);
    const elem_sz: usize = if (std.mem.eql(u8, s0.dtype, "F32")) 4 else 2;
    const row_bytes = head_dim * elem_sz;
    const raw_row = try allocator.alloc(u8, row_bytes);
    defer allocator.free(raw_row);

    const out = try allocator.alloc(f32, tokens.len * cfg.ple_embed_dim);
    errdefer allocator.free(out);
    for (0..tokens.len) |t| {
        for (0..total_heads) |g| {
            const rid = row_ids[t * total_heads + g];
            const si: usize = @intCast(rid / shard_rows);
            const lr: usize = @intCast(rid % shard_rows);
            const sn = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ layer_idx, si });
            const sf = sr.getField(sn) orelse return error.MissingTensor;
            const sh = &sr.shards[sf.shard_index];
            if (sh.file == null) sh.file = try openFileFlex(sr.io, sh.path, .{});
            const n = try sh.file.?.readPositionalAll(sr.io, raw_row, sf.data_offset + @as(u64, lr) * @as(u64, row_bytes));
            if (n != row_bytes) return error.TruncatedSafetensors;
            const dec = try q4_model.decodeTensorToF32(allocator, sf.dtype, raw_row);
            defer allocator.free(dec);
            @memcpy(out[t * cfg.ple_embed_dim + g * head_dim ..][0..head_dim], dec);
        }
    }
    return out;
}

/// Computes `y = embed_tokens[tok_ids]` expanding into `hc_count` streams `[T, HC*H]`.
pub fn populateInitialStreams(
    allocator: Allocator,
    sr: *shards.SourceReader,
    cfg: q4_cfg.Config,
    tokens: []const u32,
    n_seqs: usize,
    seq_len: usize,
    dst: *Bf16CalibStore,
) !void {
    const f = sr.getField("model.language_model.embed_tokens.weight") orelse return error.MissingTensor;
    const elem_sz: usize = if (std.mem.eql(u8, f.dtype, "F32")) 4 else 2;
    const row_bytes = cfg.hidden_size * elem_sz;
    const sh = &sr.shards[f.shard_index];
    if (sh.file == null) sh.file = try openFileFlex(sr.io, sh.path, .{});

    const raw_row = try allocator.alloc(u8, row_bytes);
    defer allocator.free(raw_row);
    const x_seq = try allocator.alloc(f32, seq_len * cfg.hidden_size);
    defer allocator.free(x_seq);
    const s_seq = try allocator.alloc(f32, seq_len * cfg.hcHidden());
    defer allocator.free(s_seq);

    for (0..n_seqs) |si| {
        for (0..seq_len) |t| {
            const tid = tokens[si * seq_len + t];
            const n = try sh.file.?.readPositionalAll(sr.io, raw_row, f.data_offset + @as(u64, tid) * @as(u64, row_bytes));
            if (n != row_bytes) return error.TruncatedSafetensors;
            const dec = try q4_model.decodeTensorToF32(allocator, f.dtype, raw_row);
            defer allocator.free(dec);
            @memcpy(x_seq[t * cfg.hidden_size ..][0..cfg.hidden_size], dec);
        }
        q4_ops.hcExpand(x_seq, s_seq, seq_len, cfg.hidden_size, cfg.hc_count);
        try dst.writeSeq(si, s_seq);
    }
}

pub const RunConfig = struct {
    recipe: q4_cfg.Recipe = .bpw_390,
    steps: usize = 200,
    batch: usize = 4,
    eval_seqs: usize = 8,
    rfs_a: f64 = 0.06,
    l2_reg: f32 = 1e-2,
    eval_every: usize = 25,
    final_kl: bool = false,
    final_kl_warned: bool = false,
    kl_seqs: usize = 32,
    beam_width: u16 = 128,
    damp: f64 = hi2_v7_quant.DEFAULT_DAMP,
    scale_iters: u8 = hi2_v7_quant.DEFAULT_SCALE_ITERS,
    trellis_batch_fn: ?hi2_v7_quant.TrellisBatchEncoderFn = null,
    trellis_batch_ctx: ?*anyopaque = null,
    dead_neuron_rms_thresh: f64 = 1e-4,
    fisher_seqs: usize = 15,
    fisher_seq_len: usize = 64,
    fisher_draws: usize = 2,
};

pub const LayerQadSummary = struct {
    layer_idx: usize,
    base_val_mse: f64,
    post_val_mse: f64,
    accepted: bool,
    skipped_steps: usize,
    mean_routed_bpw: f64,
    n_plain8_experts: usize,
    dead_w13_cols: usize = 0,
    dead_w2_cols_tot: usize = 0,
    fisher_experts_used: usize = 0,
    prefix_s: f64 = 0.0,
    hessian_s: f64 = 0.0,
    viterbi_s: f64 = 0.0,
    qad_s: f64 = 0.0,
    export_s: f64 = 0.0,
    prop_s: f64 = 0.0,
};

/// Deterministically selects `want_n` sequence indices distributed round-robin across
/// all populated domains in `per_cat_train_tokens` (matching `loadRealDomainSplits`'s
/// contiguous domain layout inside `splits.train_tokens`). Returns count of distinct
/// domains covered.
pub fn sampleStratifiedSeqIndices(
    allocator: Allocator,
    per_cat_train_tokens: []const usize,
    seq_len: usize,
    want_n: usize,
) !struct { indices: []usize, domains_covered: usize } {
    const n_dom = per_cat_train_tokens.len;
    const dom_start = try allocator.alloc(usize, n_dom);
    defer allocator.free(dom_start);
    const dom_len = try allocator.alloc(usize, n_dom);
    defer allocator.free(dom_len);
    const dom_taken = try allocator.alloc(usize, n_dom);
    defer allocator.free(dom_taken);
    @memset(dom_taken, 0);

    var cursor: usize = 0;
    var total_avail: usize = 0;
    for (0..n_dom) |ci| {
        const cnt = per_cat_train_tokens[ci] / seq_len;
        dom_start[ci] = cursor;
        dom_len[ci] = cnt;
        cursor += cnt;
        total_avail += cnt;
    }
    const n_out = @min(want_n, total_avail);
    const out = try allocator.alloc(usize, n_out);
    errdefer allocator.free(out);
    const dom_hit = try allocator.alloc(bool, n_dom);
    defer allocator.free(dom_hit);
    @memset(dom_hit, false);

    var filled: usize = 0;
    while (filled < n_out) {
        var progressed = false;
        for (0..n_dom) |ci| {
            if (filled >= n_out) break;
            if (dom_taken[ci] >= dom_len[ci]) continue;
            // Evenly stride inside each domain span so samples represent the whole domain.
            const t_idx = dom_taken[ci];
            const k = dom_len[ci];
            const local_off = if (k == 1) 0 else ((t_idx * (k - 1)) / @max(@as(usize, 1), @min(k, n_out) - 1)) % k;
            // Guarantee uniqueness via linear probe if rounding collides.
            var pos = local_off;
            var dup = true;
            while (dup) {
                dup = false;
                const cand = dom_start[ci] + pos;
                for (out[0..filled]) |prev| {
                    if (prev == cand) {
                        dup = true;
                        break;
                    }
                }
                if (dup) pos = (pos + 1) % k;
            }
            out[filled] = dom_start[ci] + pos;
            dom_taken[ci] += 1;
            dom_hit[ci] = true;
            filled += 1;
            progressed = true;
        }
        if (!progressed) break;
    }
    var n_cov: usize = 0;
    for (dom_hit) |h| {
        if (h) n_cov += 1;
    }
    return .{ .indices = out, .domains_covered = n_cov };
}

inline fn sampleRademacherSign(seed: u64, draw: u32, idx: usize) f64 {
    var z: u64 = seed ^ (@as(u64, draw) *% 0x9E3779B97F4A7C15) ^ (@as(u64, idx) *% 0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z ^= z >> 31;
    return if ((z & 1) == 0) 1.0 else -1.0;
}

inline fn centerSoftmaxFisherDraw(probs: []const f64, draw_signs: []const f64, out: []f32) void {
    var s: f64 = 0.0;
    for (probs, draw_signs) |p, z| s += @sqrt(p) * z;
    for (probs, draw_signs, out) |p, z, *dst| {
        dst.* = @floatCast(@sqrt(p) * z - p * s);
    }
}

/// All-layer reverse-mode centered softmax KL Fisher output diagonals (`0 B` runtime).
pub const Qwen4AllLayerFisher = struct {
    allocator: Allocator,
    n_layers: usize,
    n_exp: usize,
    inter2: usize,
    hidden: usize,
    w13_diag: []f64, // [n_layers * n_exp * 2 * inter]
    w2_diag: []f64, // [n_layers * n_exp * hidden]
    hits: []u32, // [n_layers * n_exp]

    pub fn deinit(self: *Qwen4AllLayerFisher) void {
        self.allocator.free(self.w13_diag);
        self.allocator.free(self.w2_diag);
        self.allocator.free(self.hits);
        self.* = undefined;
    }

    pub fn finalizeAndFloor(self: *Qwen4AllLayerFisher, norm_draws: f64, min_hits: u32) void {
        const inv_d = if (norm_draws > 0.0) 1.0 / norm_draws else 1.0;
        for (0..self.n_layers * self.n_exp) |le| {
            const h_cnt = self.hits[le];
            const d13 = self.w13_diag[le * self.inter2 ..][0..self.inter2];
            const d2 = self.w2_diag[le * self.hidden ..][0..self.hidden];
            if (h_cnt < min_hits) {
                @memset(d13, 0.0);
                @memset(d2, 0.0);
                continue;
            }
            const inv = inv_d / @as(f64, @floatFromInt(h_cnt));
            var s13: f64 = 0.0;
            for (d13) |*v| {
                v.* *= inv;
                s13 += v.*;
            }
            const f13 = @max(1e-18, 1e-6 * (s13 / @as(f64, @floatFromInt(self.inter2))));
            for (d13) |*v| {
                if (!(v.* >= f13) or !std.math.isFinite(v.*)) v.* = f13;
            }
            var s2: f64 = 0.0;
            for (d2) |*v| {
                v.* *= inv;
                s2 += v.*;
            }
            const f2 = @max(1e-18, 1e-6 * (s2 / @as(f64, @floatFromInt(self.hidden))));
            for (d2) |*v| {
                if (!(v.* >= f2) or !std.math.isFinite(v.*)) v.* = f2;
            }
        }
    }

    pub fn getW13(self: *const Qwen4AllLayerFisher, layer_idx: usize, ei: usize, min_hits: u32) ?[]const f64 {
        const le = layer_idx * self.n_exp + ei;
        if (self.hits[le] < min_hits) return null;
        const sl = self.w13_diag[le * self.inter2 ..][0..self.inter2];
        var mx: f64 = 0.0;
        for (sl) |v| mx = @max(mx, v);
        return if (mx > 0.0) sl else null;
    }

    pub fn getW2(self: *const Qwen4AllLayerFisher, layer_idx: usize, ei: usize, min_hits: u32) ?[]const f64 {
        const le = layer_idx * self.n_exp + ei;
        if (self.hits[le] < min_hits) return null;
        const sl = self.w2_diag[le * self.hidden ..][0..self.hidden];
        var mx: f64 = 0.0;
        for (sl) |v| mx = @max(mx, v);
        return if (mx > 0.0) sl else null;
    }
};

/// Exact all-layer reverse-mode centered softmax KL Fisher across `Qwen4-35B-A3B`
/// (`L-1 -> 0`) on stratified real windows (`n_fisher_seqs x fisher_seq_len` tokens).
/// Uses CSR expert batching so each BF16 expert shard is streamed once in forward
/// and once in backward across all `n_draws` independent centered Rademacher draws.
pub fn computeQwen4AllLayerFisher(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    cfg: q4_cfg.Config,
    tokens: []const u32,
    n_seqs: usize,
    t_len: usize,
    n_draws: usize,
) !Qwen4AllLayerFisher {
    const n_layers = cfg.num_hidden_layers;
    const h = cfg.hidden_size;
    const hc = cfg.hc_count;
    const hch = cfg.hcHidden();
    const r_hc = cfg.hc_lowrank;
    const inter = cfg.moe_intermediate_size;
    const sh_inter = cfg.shared_expert_intermediate_size;
    const n_exp = cfg.num_experts;
    const top_k = cfg.num_experts_per_tok;
    const n_tok = n_seqs * t_len;
    const vocab = cfg.vocab_size;
    try cfg.enforceQsaIndexerBudget(t_len);

    var res = Qwen4AllLayerFisher{
        .allocator = allocator,
        .n_layers = n_layers,
        .n_exp = n_exp,
        .inter2 = 2 * inter,
        .hidden = h,
        .w13_diag = try allocator.alloc(f64, n_layers * n_exp * 2 * inter),
        .w2_diag = try allocator.alloc(f64, n_layers * n_exp * h),
        .hits = try allocator.alloc(u32, n_layers * n_exp),
    };
    errdefer res.deinit();
    @memset(res.w13_diag, 0.0);
    @memset(res.w2_diag, 0.0);
    @memset(res.hits, 0);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const SavedLayer = struct {
        s_in: []f32,
        s_post_ple: []f32,
        s_mid: []f32,
        attn_blk_in: []f32,
        attn_inj: []f32,
        attn_out: []f32,
        mlp_blk_in: []f32,
        mlp_inj: []f32,
        sh_out: []f32,
        r_sum: []f32,
        rids: []u16,
        rwts: []f32,
    };
    const saved = try a.alloc(SavedLayer, n_layers);

    // Embed initial 4-stream residuals.
    var s_curr = try a.alloc(f32, n_tok * hch);
    {
        const f_emb = sr.getField("model.language_model.embed_tokens.weight") orelse return error.MissingTensor;
        const elem_sz: usize = if (std.mem.eql(u8, f_emb.dtype, "F32")) 4 else 2;
        const row_bytes = h * elem_sz;
        const sh = &sr.shards[f_emb.shard_index];
        if (sh.file == null) sh.file = try openFileFlex(sr.io, sh.path, .{});
        const raw_row = try allocator.alloc(u8, row_bytes);
        defer allocator.free(raw_row);
        const x_row = try allocator.alloc(f32, h);
        defer allocator.free(x_row);
        for (0..n_tok) |gt| {
            const tid = tokens[gt];
            const nr = try sh.file.?.readPositionalAll(sr.io, raw_row, f_emb.data_offset + @as(u64, tid) * @as(u64, row_bytes));
            if (nr != row_bytes) return error.TruncatedSafetensors;
            const dec = try q4_model.decodeTensorToF32(allocator, f_emb.dtype, raw_row);
            defer allocator.free(dec);
            @memcpy(x_row, dec);
            for (0..hc) |c| @memcpy(s_curr[(gt * hc + c) * h ..][0..h], x_row);
        }
    }

    var kbuf: [256]u8 = undefined;
    const t_f0 = std.Io.Clock.Timestamp.now(io, .awake);

    // Forward 0 -> L-1 caching compact per-layer tensors.
    for (0..n_layers) |l| {
        const is_qsa = cfg.isFullAttnLayer(l);
        const is_ple = cfg.isPleLayer(l);
        const s_in = try a.dupe(f32, s_curr);

        const attn_hc_norm = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l}));
        defer allocator.free(attn_hc_norm);
        const attn_hc_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l}));
        defer allocator.free(attn_hc_down);
        const attn_hc_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l}));
        defer allocator.free(attn_hc_up);
        const attn_hc_inj = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l}));
        defer allocator.free(attn_hc_inj);

        const mlp_hc_norm = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l}));
        defer allocator.free(mlp_hc_norm);
        const mlp_hc_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l}));
        defer allocator.free(mlp_hc_down);
        const mlp_hc_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l}));
        defer allocator.free(mlp_hc_up);
        const mlp_hc_inj = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l}));
        defer allocator.free(mlp_hc_inj);

        const router_gate = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.gate.weight", .{l}));
        defer allocator.free(router_gate);
        const sh_gate_w = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}));
        defer allocator.free(sh_gate_w);
        const sh_gate = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{l}));
        defer allocator.free(sh_gate);
        const sh_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{l}));
        defer allocator.free(sh_up);
        const sh_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{l}));
        defer allocator.free(sh_down);

        const attn_blk_in = try a.alloc(f32, n_tok * h);
        const attn_inj = try a.alloc(f32, n_tok * hc);
        const attn_out = try a.alloc(f32, n_tok * h);
        const s_post_ple = try a.dupe(f32, s_curr);

        const gdn_qkv = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{l})) else null;
        defer if (gdn_qkv) |p| allocator.free(p);
        const gdn_z = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{l})) else null;
        defer if (gdn_z) |p| allocator.free(p);
        const gdn_out = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{l})) else null;
        defer if (gdn_out) |p| allocator.free(p);
        const gdn_a = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l})) else null;
        defer if (gdn_a) |p| allocator.free(p);
        const gdn_b = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l})) else null;
        defer if (gdn_b) |p| allocator.free(p);
        const gdn_conv = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l})) else null;
        defer if (gdn_conv) |p| allocator.free(p);
        const gdn_alog = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l})) else null;
        defer if (gdn_alog) |p| allocator.free(p);
        const gdn_dt = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l})) else null;
        defer if (gdn_dt) |p| allocator.free(p);
        const gdn_norm = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l})) else null;
        defer if (gdn_norm) |p| allocator.free(p);

        const qsa_q = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{l})) else null;
        defer if (qsa_q) |p| allocator.free(p);
        const qsa_k = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{l})) else null;
        defer if (qsa_k) |p| allocator.free(p);
        const qsa_v = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{l})) else null;
        defer if (qsa_v) |p| allocator.free(p);
        const qsa_o = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l})) else null;
        defer if (qsa_o) |p| allocator.free(p);
        const qsa_qn = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l})) else null;
        defer if (qsa_qn) |p| allocator.free(p);
        const qsa_kn = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l})) else null;
        defer if (qsa_kn) |p| allocator.free(p);

        const ple_kp = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.key_proj.weight", .{l})) else null;
        defer if (ple_kp) |p| allocator.free(p);
        const ple_vp = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.value_proj.weight", .{l})) else null;
        defer if (ple_vp) |p| allocator.free(p);
        const ple_nk = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_key.weight", .{l})) else null;
        defer if (ple_nk) |p| allocator.free(p);
        const ple_nq = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_query.weight", .{l})) else null;
        defer if (ple_nq) |p| allocator.free(p);
        const ple_nc = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_conv.weight", .{l})) else null;
        defer if (ple_nc) |p| allocator.free(p);
        const ple_cw = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.conv1d.weight", .{l})) else null;
        defer if (ple_cw) |p| allocator.free(p);

        for (0..n_seqs) |si| {
            const s_seq = s_curr[si * t_len * hch ..][0 .. t_len * hch];
            if (is_ple) {
                const ple_e = try gatherPleEmbeddingF32(allocator, sr, l, cfg, tokens[si * t_len ..][0..t_len]);
                defer allocator.free(ple_e);
                try q4_ops.pleForwardInplace(allocator, s_seq, ple_e, ple_kp.?, ple_vp.?, ple_nk.?, ple_nq.?, ple_nc.?, ple_cw.?, t_len, h, hc, cfg.ple_embed_dim, cfg.ple_conv_kernel_size, cfg.ngram_size, cfg.rms_norm_eps);
                @memcpy(s_post_ple[si * t_len * hch ..][0 .. t_len * hch], s_seq);
            }
            var ahc = try q4_ops.hcSublayerIn(allocator, s_seq, attn_hc_norm, attn_hc_down, attn_hc_up, attn_hc_inj, t_len, h, hc, r_hc, cfg.rms_norm_eps);
            defer ahc.deinit();
            @memcpy(attn_blk_in[si * t_len * h ..][0 .. t_len * h], ahc.blk_in);
            @memcpy(attn_inj[si * t_len * hc ..][0 .. t_len * hc], ahc.inj_alpha);
            const ao = attn_out[si * t_len * h ..][0 .. t_len * h];
            if (!is_qsa) {
                const c_gdn = cfg.gdnConvDim();
                const vdim = cfg.gdnVDim();
                const qkv_b = try allocator.alloc(f32, t_len * c_gdn);
                defer allocator.free(qkv_b);
                const z_b = try allocator.alloc(f32, t_len * vdim);
                defer allocator.free(z_b);
                const a_b = try allocator.alloc(f32, t_len * cfg.linear_num_value_heads);
                defer allocator.free(a_b);
                const b_b = try allocator.alloc(f32, t_len * cfg.linear_num_value_heads);
                defer allocator.free(b_b);
                const gv_b = try allocator.alloc(f32, t_len * vdim);
                defer allocator.free(gv_b);
                q4_ops.matmulNt(ahc.blk_in, gdn_qkv.?, qkv_b, t_len, c_gdn, h);
                q4_ops.matmulNt(ahc.blk_in, gdn_z.?, z_b, t_len, vdim, h);
                q4_ops.matmulNt(ahc.blk_in, gdn_a.?, a_b, t_len, cfg.linear_num_value_heads, h);
                q4_ops.matmulNt(ahc.blk_in, gdn_b.?, b_b, t_len, cfg.linear_num_value_heads, h);
                try q4_ops.gdnForward(allocator, qkv_b, z_b, a_b, b_b, gdn_conv.?, gdn_alog.?, gdn_dt.?, gdn_norm.?, gv_b, t_len, cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_conv_kernel_dim, cfg.output_gate_is_silu, cfg.rms_norm_eps);
                q4_ops.matmulNt(gv_b, gdn_out.?, ao, t_len, h, vdim);
            } else {
                const qdim2 = cfg.num_attention_heads * 2 * cfg.head_dim;
                const kvdim = cfg.num_key_value_heads * cfg.head_dim;
                const q_b = try allocator.alloc(f32, t_len * qdim2);
                defer allocator.free(q_b);
                const k_b = try allocator.alloc(f32, t_len * kvdim);
                defer allocator.free(k_b);
                const v_b = try allocator.alloc(f32, t_len * kvdim);
                defer allocator.free(v_b);
                const ao_b = try allocator.alloc(f32, t_len * cfg.num_attention_heads * cfg.head_dim);
                defer allocator.free(ao_b);
                q4_ops.matmulNt(ahc.blk_in, qsa_q.?, q_b, t_len, qdim2, h);
                q4_ops.matmulNt(ahc.blk_in, qsa_k.?, k_b, t_len, kvdim, h);
                q4_ops.matmulNt(ahc.blk_in, qsa_v.?, v_b, t_len, kvdim, h);
                try q4_ops.qsaAttnForward(allocator, q_b, k_b, v_b, qsa_qn.?, qsa_kn.?, ao_b, t_len, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps);
                q4_ops.matmulNt(ao_b, qsa_o.?, ao, t_len, h, cfg.num_attention_heads * cfg.head_dim);
            }
            q4_ops.hcCombineInplace(s_seq, ao, ahc.inj_alpha, t_len, h, hc);
        }

        const s_mid = try a.dupe(f32, s_curr);
        const mlp_blk_in = try a.alloc(f32, n_tok * h);
        const mlp_inj = try a.alloc(f32, n_tok * hc);
        const sh_out = try a.alloc(f32, n_tok * h);
        const r_sum = try a.alloc(f32, n_tok * h);
        @memset(r_sum, 0.0);
        const rids = try a.alloc(u16, n_tok * top_k);
        const rwts = try a.alloc(f32, n_tok * top_k);

        for (0..n_seqs) |si| {
            const s_seq = s_curr[si * t_len * hch ..][0 .. t_len * hch];
            var mhc = try q4_ops.hcSublayerIn(allocator, s_seq, mlp_hc_norm, mlp_hc_down, mlp_hc_up, mlp_hc_inj, t_len, h, hc, r_hc, cfg.rms_norm_eps);
            defer mhc.deinit();
            @memcpy(mlp_blk_in[si * t_len * h ..][0 .. t_len * h], mhc.blk_in);
            @memcpy(mlp_inj[si * t_len * hc ..][0 .. t_len * hc], mhc.inj_alpha);

            const sh_g = try allocator.alloc(f32, t_len * sh_inter);
            defer allocator.free(sh_g);
            const sh_u = try allocator.alloc(f32, t_len * sh_inter);
            defer allocator.free(sh_u);
            const so = sh_out[si * t_len * h ..][0 .. t_len * h];
            q4_ops.matmulNt(mhc.blk_in, sh_gate, sh_g, t_len, sh_inter, h);
            q4_ops.matmulNt(mhc.blk_in, sh_up, sh_u, t_len, sh_inter, h);
            for (0..t_len * sh_inter) |ii| sh_g[ii] = @floatCast(q4_ops.siluF64(sh_g[ii]) * @as(f64, sh_u[ii]));
            q4_ops.matmulNt(sh_g, sh_down, so, t_len, h, sh_inter);
            for (0..t_len) |t| {
                var dot: f64 = 0.0;
                for (0..h) |d| dot += @as(f64, mhc.blk_in[t * h + d]) * @as(f64, sh_gate_w[d]);
                const sg = q4_ops.sigmoidF64(dot);
                for (0..h) |d| so[t * h + d] = @floatCast(@as(f64, so[t * h + d]) * sg);
            }
            try q4_ops.routerTopkForward(allocator, mhc.blk_in, router_gate, rids[si * t_len * top_k ..][0 .. t_len * top_k], rwts[si * t_len * top_k ..][0 .. t_len * top_k], t_len, h, n_exp, top_k, cfg.norm_topk_prob);
        }

        // Batched CSR routed MoE forward.
        const counts = try allocator.alloc(usize, n_exp);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (rids) |eid| counts[eid] += 1;
        for (0..n_exp) |ei| res.hits[l * n_exp + ei] = @intCast(counts[ei]);
        const offsets = try allocator.alloc(usize, n_exp + 1);
        defer allocator.free(offsets);
        offsets[0] = 0;
        for (0..n_exp) |ei| offsets[ei + 1] = offsets[ei] + counts[ei];
        const csr_tok = try allocator.alloc(u32, n_tok * top_k);
        defer allocator.free(csr_tok);
        const csr_rw = try allocator.alloc(f32, n_tok * top_k);
        defer allocator.free(csr_rw);
        const cursors = try allocator.alloc(usize, n_exp);
        defer allocator.free(cursors);
        @memcpy(cursors, offsets[0..n_exp]);
        for (0..n_tok) |gt| {
            for (0..top_k) |kk| {
                const p = gt * top_k + kk;
                const ei = rids[p];
                const dst = cursors[ei];
                cursors[ei] = dst + 1;
                csr_tok[dst] = @intCast(gt);
                csr_rw[dst] = rwts[p];
            }
        }
        var max_cnt: usize = 0;
        for (counts) |c| max_cnt = @max(max_cnt, c);
        if (max_cnt > 0) {
            const x_e = try allocator.alloc(f32, max_cnt * h);
            defer allocator.free(x_e);
            const gu_e = try allocator.alloc(f32, max_cnt * 2 * inter);
            defer allocator.free(gu_e);
            const mid_e = try allocator.alloc(f32, max_cnt * inter);
            defer allocator.free(mid_e);
            const y_e = try allocator.alloc(f32, max_cnt * h);
            defer allocator.free(y_e);
            const gu_name = try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{l});
            defer allocator.free(gu_name);
            const dn_name = try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.experts.down_proj", .{l});
            defer allocator.free(dn_name);
            for (0..n_exp) |ei| {
                const m = counts[ei];
                if (m == 0) continue;
                const w13_f = try readStackedExpertF32(allocator, sr, gu_name, ei, 2 * inter, h);
                defer allocator.free(w13_f);
                const w2_f = try readStackedExpertF32(allocator, sr, dn_name, ei, h, inter);
                defer allocator.free(w2_f);
                const s0 = offsets[ei];
                for (0..m) |i| @memcpy(x_e[i * h ..][0..h], mlp_blk_in[csr_tok[s0 + i] * h ..][0..h]);
                q4_ops.matmulNt(x_e[0 .. m * h], w13_f, gu_e[0 .. m * 2 * inter], m, 2 * inter, h);
                for (0..m) |i| {
                    const g = gu_e[i * 2 * inter ..][0..inter];
                    const u = gu_e[i * 2 * inter + inter ..][0..inter];
                    const md = mid_e[i * inter ..][0..inter];
                    for (0..inter) |j| md[j] = @floatCast(q4_ops.siluF64(g[j]) * @as(f64, u[j]));
                }
                q4_ops.matmulNt(mid_e[0 .. m * inter], w2_f, y_e[0 .. m * h], m, h, inter);
                for (0..m) |i| {
                    const gt = csr_tok[s0 + i];
                    const rw: f64 = csr_rw[s0 + i];
                    const dst = r_sum[gt * h ..][0..h];
                    const src = y_e[i * h ..][0..h];
                    for (0..h) |d| dst[d] = @floatCast(@as(f64, dst[d]) + rw * @as(f64, src[d]));
                }
            }
        }
        for (0..n_seqs) |si| {
            const s_seq = s_curr[si * t_len * hch ..][0 .. t_len * hch];
            q4_ops.hcCombineInplace(s_seq, sh_out[si * t_len * h ..][0 .. t_len * h], mlp_inj[si * t_len * hc ..][0 .. t_len * hc], t_len, h, hc);
            q4_ops.hcCombineInplace(s_seq, r_sum[si * t_len * h ..][0 .. t_len * h], mlp_inj[si * t_len * hc ..][0 .. t_len * hc], t_len, h, hc);
        }
        saved[l] = .{
            .s_in = s_in,
            .s_post_ple = s_post_ple,
            .s_mid = s_mid,
            .attn_blk_in = attn_blk_in,
            .attn_inj = attn_inj,
            .attn_out = attn_out,
            .mlp_blk_in = mlp_blk_in,
            .mlp_inj = mlp_inj,
            .sh_out = sh_out,
            .r_sum = r_sum,
            .rids = rids,
            .rwts = rwts,
        };
    }

    // Final HC + lm_head logits -> centered softmax KL Rademacher draw seeding d_s[draw, n_tok, hch].
    const final_norm = try readF32Field(allocator, sr, "model.language_model.hyper_connection_mixer.hc_norm.weight");
    defer allocator.free(final_norm);
    const final_down = try readF32Field(allocator, sr, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    defer allocator.free(final_down);
    const final_up = try readF32Field(allocator, sr, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    defer allocator.free(final_up);
    const lm_w = try readF32Field(allocator, sr, "lm_head.weight");
    defer allocator.free(lm_w);

    const x_final = try allocator.alloc(f32, n_tok * h);
    defer allocator.free(x_final);
    for (0..n_seqs) |si| {
        var fhc = try q4_ops.hcSublayerIn(allocator, s_curr[si * t_len * hch ..][0 .. t_len * hch], final_norm, final_down, final_up, null, t_len, h, hc, r_hc, cfg.rms_norm_eps);
        defer fhc.deinit();
        @memcpy(x_final[si * t_len * h ..][0 .. t_len * h], fhc.blk_in);
    }

    const d_s_draws = try allocator.alloc([]f32, n_draws);
    defer {
        for (d_s_draws) |b| allocator.free(b);
        allocator.free(d_s_draws);
    }
    for (0..n_draws) |di| {
        d_s_draws[di] = try allocator.alloc(f32, n_tok * hch);
        @memset(d_s_draws[di], 0.0);
    }
    {
        const chunk: usize = 32;
        const lg_buf = try allocator.alloc(f32, chunk * vocab);
        defer allocator.free(lg_buf);
        const v_buf = try allocator.alloc(f32, chunk * vocab);
        defer allocator.free(v_buf);
        const d_xf = try allocator.alloc(f32, chunk * h);
        defer allocator.free(d_xf);
        const probs = try allocator.alloc(f64, vocab);
        defer allocator.free(probs);
        const signs = try allocator.alloc(f64, vocab);
        defer allocator.free(signs);

        var t0: usize = 0;
        while (t0 < n_tok) : (t0 += chunk) {
            const m = @min(chunk, n_tok - t0);
            q4_ops.matmulNt(x_final[t0 * h ..][0 .. m * h], lm_w, lg_buf[0 .. m * vocab], m, vocab, h);
            for (0..n_draws) |di| {
                for (0..m) |li| {
                    const lr = lg_buf[li * vocab ..][0..vocab];
                    var mx: f64 = -std.math.inf(f64);
                    for (lr) |lv| mx = @max(mx, @as(f64, lv));
                    var se: f64 = 0.0;
                    for (lr, 0..) |lv, j| {
                        const e = @exp(@as(f64, lv) - mx);
                        probs[j] = e;
                        se += e;
                    }
                    const inv_s = 1.0 / se;
                    const gt = t0 + li;
                    for (0..vocab) |j| {
                        probs[j] *= inv_s;
                        signs[j] = sampleRademacherSign(0x4F71_E215 ^ @as(u64, gt), @intCast(di), j);
                    }
                    centerSoftmaxFisherDraw(probs, signs, v_buf[li * vocab ..][0..vocab]);
                }
                q4_ops.matmulNn(v_buf[0 .. m * vocab], lm_w, d_xf[0 .. m * h], m, h, vocab);
                try q4_ops.hcSublayerInBackward(allocator, s_curr[t0 * hch ..][0 .. m * hch], final_norm, final_down, final_up, null, d_xf[0 .. m * h], null, d_s_draws[di][t0 * hch ..][0 .. m * hch], null, m, h, hc, r_hc, cfg.rms_norm_eps);
            }
        }
    }

    // Reverse sweep L-1 -> 0 across all draws simultaneously (each BF16 expert loaded once!).
    const d_mlp_out = try allocator.alloc(f32, n_tok * h);
    defer allocator.free(d_mlp_out);
    const d_mlp_inj = try allocator.alloc(f32, n_tok * hc);
    defer allocator.free(d_mlp_inj);
    const d_mlp_blk_in = try allocator.alloc(f32, n_tok * h);
    defer allocator.free(d_mlp_blk_in);
    const d_attn_out = try allocator.alloc(f32, n_tok * h);
    defer allocator.free(d_attn_out);
    const d_attn_inj = try allocator.alloc(f32, n_tok * hc);
    defer allocator.free(d_attn_inj);
    const d_attn_blk_in = try allocator.alloc(f32, n_tok * h);
    defer allocator.free(d_attn_blk_in);

    var l_rev: usize = n_layers;
    while (l_rev > 0) {
        l_rev -= 1;
        const l = l_rev;
        const is_qsa = cfg.isFullAttnLayer(l);
        const is_ple = cfg.isPleLayer(l);
        const sl = &saved[l];

        const attn_hc_norm = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l}));
        defer allocator.free(attn_hc_norm);
        const attn_hc_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l}));
        defer allocator.free(attn_hc_down);
        const attn_hc_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l}));
        defer allocator.free(attn_hc_up);
        const attn_hc_inj = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l}));
        defer allocator.free(attn_hc_inj);

        const mlp_hc_norm = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l}));
        defer allocator.free(mlp_hc_norm);
        const mlp_hc_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l}));
        defer allocator.free(mlp_hc_down);
        const mlp_hc_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l}));
        defer allocator.free(mlp_hc_up);
        const mlp_hc_inj = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l}));
        defer allocator.free(mlp_hc_inj);

        const sh_gate_w = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}));
        defer allocator.free(sh_gate_w);
        const sh_gate = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{l}));
        defer allocator.free(sh_gate);
        const sh_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{l}));
        defer allocator.free(sh_up);
        const sh_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{l}));
        defer allocator.free(sh_down);

        const gdn_qkv = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{l})) else null;
        defer if (gdn_qkv) |p| allocator.free(p);
        const gdn_z = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{l})) else null;
        defer if (gdn_z) |p| allocator.free(p);
        const gdn_out = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{l})) else null;
        defer if (gdn_out) |p| allocator.free(p);
        const gdn_a = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l})) else null;
        defer if (gdn_a) |p| allocator.free(p);
        const gdn_b = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l})) else null;
        defer if (gdn_b) |p| allocator.free(p);
        const gdn_conv = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l})) else null;
        defer if (gdn_conv) |p| allocator.free(p);
        const gdn_alog = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l})) else null;
        defer if (gdn_alog) |p| allocator.free(p);
        const gdn_dt = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l})) else null;
        defer if (gdn_dt) |p| allocator.free(p);
        const gdn_norm = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l})) else null;
        defer if (gdn_norm) |p| allocator.free(p);

        const qsa_q = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{l})) else null;
        defer if (qsa_q) |p| allocator.free(p);
        const qsa_k = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{l})) else null;
        defer if (qsa_k) |p| allocator.free(p);
        const qsa_v = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{l})) else null;
        defer if (qsa_v) |p| allocator.free(p);
        const qsa_o = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l})) else null;
        defer if (qsa_o) |p| allocator.free(p);
        const qsa_qn = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l})) else null;
        defer if (qsa_qn) |p| allocator.free(p);
        const qsa_kn = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l})) else null;
        defer if (qsa_kn) |p| allocator.free(p);

        const ple_kp = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.key_proj.weight", .{l})) else null;
        defer if (ple_kp) |p| allocator.free(p);
        const ple_vp = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.value_proj.weight", .{l})) else null;
        defer if (ple_vp) |p| allocator.free(p);
        const ple_nk = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_key.weight", .{l})) else null;
        defer if (ple_nk) |p| allocator.free(p);
        const ple_nq = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_query.weight", .{l})) else null;
        defer if (ple_nq) |p| allocator.free(p);
        const ple_nc = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_conv.weight", .{l})) else null;
        defer if (ple_nc) |p| allocator.free(p);
        const ple_cw = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.conv1d.weight", .{l})) else null;
        defer if (ple_cw) |p| allocator.free(p);

        // Build CSR table once per layer for routed MoE backward.
        const counts = try allocator.alloc(usize, n_exp);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (sl.rids) |eid| counts[eid] += 1;
        const offsets = try allocator.alloc(usize, n_exp + 1);
        defer allocator.free(offsets);
        offsets[0] = 0;
        for (0..n_exp) |ei| offsets[ei + 1] = offsets[ei] + counts[ei];
        const csr_tok = try allocator.alloc(u32, n_tok * top_k);
        defer allocator.free(csr_tok);
        const csr_rw = try allocator.alloc(f32, n_tok * top_k);
        defer allocator.free(csr_rw);
        const cursors = try allocator.alloc(usize, n_exp);
        defer allocator.free(cursors);
        @memcpy(cursors, offsets[0..n_exp]);
        for (0..n_tok) |gt| {
            for (0..top_k) |kk| {
                const p = gt * top_k + kk;
                const ei = sl.rids[p];
                const dst = cursors[ei];
                cursors[ei] = dst + 1;
                csr_tok[dst] = @intCast(gt);
                csr_rw[dst] = sl.rwts[p];
            }
        }
        var max_cnt: usize = 0;
        for (counts) |c| max_cnt = @max(max_cnt, c);

        // Per-draw MLP combine backward + shared expert backward (routed MoE backward batched across draws below).
        const d_mlp_out_draws = try allocator.alloc([]f32, n_draws);
        defer {
            for (d_mlp_out_draws) |b| allocator.free(b);
            allocator.free(d_mlp_out_draws);
        }
        const d_mlp_blk_draws = try allocator.alloc([]f32, n_draws);
        defer {
            for (d_mlp_blk_draws) |b| allocator.free(b);
            allocator.free(d_mlp_blk_draws);
        }
        const mlp_tot_out = try allocator.alloc(f32, n_tok * h);
        defer allocator.free(mlp_tot_out);
        for (0..n_tok * h) |i| mlp_tot_out[i] = sl.sh_out[i] + sl.r_sum[i];

        const sh_g = try allocator.alloc(f32, n_tok * sh_inter);
        defer allocator.free(sh_g);
        const sh_u = try allocator.alloc(f32, n_tok * sh_inter);
        defer allocator.free(sh_u);
        const sh_mid = try allocator.alloc(f32, n_tok * sh_inter);
        defer allocator.free(sh_mid);
        const sh_y = try allocator.alloc(f32, n_tok * h);
        defer allocator.free(sh_y);
        const d_sh_mid = try allocator.alloc(f32, n_tok * sh_inter);
        defer allocator.free(d_sh_mid);
        const d_sh_g = try allocator.alloc(f32, n_tok * sh_inter);
        defer allocator.free(d_sh_g);
        const d_sh_u = try allocator.alloc(f32, n_tok * sh_inter);
        defer allocator.free(d_sh_u);
        const d_sh_y = try allocator.alloc(f32, n_tok * h);
        defer allocator.free(d_sh_y);
        q4_ops.matmulNt(sl.mlp_blk_in, sh_gate, sh_g, n_tok, sh_inter, h);
        q4_ops.matmulNt(sl.mlp_blk_in, sh_up, sh_u, n_tok, sh_inter, h);
        for (0..n_tok * sh_inter) |i| sh_mid[i] = @floatCast(q4_ops.siluF64(sh_g[i]) * @as(f64, sh_u[i]));
        q4_ops.matmulNt(sh_mid, sh_down, sh_y, n_tok, h, sh_inter);

        for (0..n_draws) |di| {
            d_mlp_out_draws[di] = try allocator.alloc(f32, n_tok * h);
            d_mlp_blk_draws[di] = try allocator.alloc(f32, n_tok * h);
            @memset(d_mlp_blk_draws[di], 0.0);
            q4_ops.hcCombineBackward(mlp_tot_out, sl.mlp_inj, d_s_draws[di], d_mlp_out_draws[di], d_mlp_inj, n_tok, h, hc);
            // Shared expert backward into d_mlp_blk_draws[di].
            for (0..n_tok) |t| {
                var dot: f64 = 0.0;
                for (0..h) |d| dot += @as(f64, sl.mlp_blk_in[t * h + d]) * @as(f64, sh_gate_w[d]);
                const sg = q4_ops.sigmoidF64(dot);
                var d_sg: f64 = 0.0;
                for (0..h) |d| {
                    const dy: f64 = d_mlp_out_draws[di][t * h + d];
                    d_sg += dy * @as(f64, sh_y[t * h + d]);
                    d_sh_y[t * h + d] = @floatCast(dy * sg);
                }
                const d_dot = d_sg * sg * (1.0 - sg);
                for (0..h) |d| d_mlp_blk_draws[di][t * h + d] += @floatCast(d_dot * @as(f64, sh_gate_w[d]));
            }
            q4_ops.matmulNn(d_sh_y, sh_down, d_sh_mid, n_tok, sh_inter, h);
            for (0..n_tok * sh_inter) |i| {
                const gm: f64 = d_sh_mid[i];
                const g: f64 = sh_g[i];
                const u: f64 = sh_u[i];
                d_sh_g[i] = @floatCast(gm * u * q4_ops.siluGradF64(g));
                d_sh_u[i] = @floatCast(gm * q4_ops.siluF64(g));
            }
            q4_ops.matmulNn(d_sh_g, sh_gate, d_mlp_out, n_tok, h, sh_inter);
            for (0..n_tok * h) |i| d_mlp_blk_draws[di][i] += d_mlp_out[i];
            q4_ops.matmulNn(d_sh_u, sh_up, d_mlp_out, n_tok, h, sh_inter);
            for (0..n_tok * h) |i| d_mlp_blk_draws[di][i] += d_mlp_out[i];
            // Also record d_inj_alpha contribution on d_s_draws[di] after routed MoE below.
        }

        // Batched CSR routed MoE backward: load each BF16 expert ONCE across all draws!
        if (max_cnt > 0) {
            const x_e = try allocator.alloc(f32, max_cnt * h);
            defer allocator.free(x_e);
            const gu_e = try allocator.alloc(f32, max_cnt * 2 * inter);
            defer allocator.free(gu_e);
            const dy_e = try allocator.alloc(f32, max_cnt * h);
            defer allocator.free(dy_e);
            const dmid_e = try allocator.alloc(f32, max_cnt * inter);
            defer allocator.free(dmid_e);
            const dgu_e = try allocator.alloc(f32, max_cnt * 2 * inter);
            defer allocator.free(dgu_e);
            const dx_e = try allocator.alloc(f32, max_cnt * h);
            defer allocator.free(dx_e);
            const gu_name = try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{l});
            defer allocator.free(gu_name);
            const dn_name = try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.experts.down_proj", .{l});
            defer allocator.free(dn_name);

            for (0..n_exp) |ei| {
                const m = counts[ei];
                if (m == 0) continue;
                const w13_f = try readStackedExpertF32(allocator, sr, gu_name, ei, 2 * inter, h);
                defer allocator.free(w13_f);
                const w2_f = try readStackedExpertF32(allocator, sr, dn_name, ei, h, inter);
                defer allocator.free(w2_f);
                const s0 = offsets[ei];
                for (0..m) |i| @memcpy(x_e[i * h ..][0..h], sl.mlp_blk_in[csr_tok[s0 + i] * h ..][0..h]);
                q4_ops.matmulNt(x_e[0 .. m * h], w13_f, gu_e[0 .. m * 2 * inter], m, 2 * inter, h);

                const w13_acc = res.w13_diag[(l * n_exp + ei) * 2 * inter ..][0 .. 2 * inter];
                const w2_acc = res.w2_diag[(l * n_exp + ei) * h ..][0..h];
                for (0..n_draws) |di| {
                    for (0..m) |i| {
                        const gt = csr_tok[s0 + i];
                        const rw: f64 = csr_rw[s0 + i];
                        const src = d_mlp_out_draws[di][gt * h ..][0..h];
                        const dst = dy_e[i * h ..][0..h];
                        for (0..h) |d| {
                            const gv = rw * @as(f64, src[d]);
                            dst[d] = @floatCast(gv);
                            w2_acc[d] += gv * gv;
                        }
                    }
                    q4_ops.matmulNn(dy_e[0 .. m * h], w2_f, dmid_e[0 .. m * inter], m, inter, h);
                    for (0..m) |i| {
                        const g_row = gu_e[i * 2 * inter ..][0..inter];
                        const u_row = gu_e[i * 2 * inter + inter ..][0..inter];
                        const dm = dmid_e[i * inter ..][0..inter];
                        const dg = dgu_e[i * 2 * inter ..][0..inter];
                        const du = dgu_e[i * 2 * inter + inter ..][0..inter];
                        for (0..inter) |j| {
                            const gm: f64 = dm[j];
                            const gv: f64 = g_row[j];
                            const uv: f64 = u_row[j];
                            const d_g = gm * uv * q4_ops.siluGradF64(gv);
                            const d_u = gm * q4_ops.siluF64(gv);
                            dg[j] = @floatCast(d_g);
                            du[j] = @floatCast(d_u);
                            w13_acc[j] += d_g * d_g;
                            w13_acc[inter + j] += d_u * d_u;
                        }
                    }
                    if (l > 0) {
                        q4_ops.matmulNn(dgu_e[0 .. m * 2 * inter], w13_f, dx_e[0 .. m * h], m, h, 2 * inter);
                        for (0..m) |i| {
                            const gt = csr_tok[s0 + i];
                            const dst = d_mlp_blk_draws[di][gt * h ..][0..h];
                            const src = dx_e[i * h ..][0..h];
                            for (0..h) |d| dst[d] += src[d];
                        }
                    }
                }
            }
        }

        if (l == 0) break;

        // Propagate d_s through MLP HC, attention (GDN/QSA), optional PLE, and attn HC.
        for (0..n_draws) |di| {
            q4_ops.hcCombineBackward(mlp_tot_out, sl.mlp_inj, d_s_draws[di], d_mlp_out, d_mlp_inj, n_tok, h, hc);
            try q4_ops.hcSublayerInBackward(allocator, sl.s_mid, mlp_hc_norm, mlp_hc_down, mlp_hc_up, mlp_hc_inj, d_mlp_blk_draws[di], d_mlp_inj, d_s_draws[di], null, n_tok, h, hc, r_hc, cfg.rms_norm_eps);
            q4_ops.hcCombineBackward(sl.attn_out, sl.attn_inj, d_s_draws[di], d_attn_out, d_attn_inj, n_tok, h, hc);

            @memset(d_attn_blk_in, 0.0);
            for (0..n_seqs) |si| {
                const bi = sl.attn_blk_in[si * t_len * h ..][0 .. t_len * h];
                const dao = d_attn_out[si * t_len * h ..][0 .. t_len * h];
                const dbi = d_attn_blk_in[si * t_len * h ..][0 .. t_len * h];
                if (!is_qsa) {
                    const c_gdn = cfg.gdnConvDim();
                    const vdim = cfg.gdnVDim();
                    const nvh = cfg.linear_num_value_heads;
                    const qkv_b = try allocator.alloc(f32, t_len * c_gdn);
                    defer allocator.free(qkv_b);
                    const z_b = try allocator.alloc(f32, t_len * vdim);
                    defer allocator.free(z_b);
                    const a_b = try allocator.alloc(f32, t_len * nvh);
                    defer allocator.free(a_b);
                    const b_b = try allocator.alloc(f32, t_len * nvh);
                    defer allocator.free(b_b);
                    const dgv = try allocator.alloc(f32, t_len * vdim);
                    defer allocator.free(dgv);
                    const dqkv = try allocator.alloc(f32, t_len * c_gdn);
                    defer allocator.free(dqkv);
                    const dz = try allocator.alloc(f32, t_len * vdim);
                    defer allocator.free(dz);
                    const da = try allocator.alloc(f32, t_len * nvh);
                    defer allocator.free(da);
                    const db = try allocator.alloc(f32, t_len * nvh);
                    defer allocator.free(db);
                    const dtmp = try allocator.alloc(f32, t_len * h);
                    defer allocator.free(dtmp);
                    q4_ops.matmulNt(bi, gdn_qkv.?, qkv_b, t_len, c_gdn, h);
                    q4_ops.matmulNt(bi, gdn_z.?, z_b, t_len, vdim, h);
                    q4_ops.matmulNt(bi, gdn_a.?, a_b, t_len, nvh, h);
                    q4_ops.matmulNt(bi, gdn_b.?, b_b, t_len, nvh, h);
                    q4_ops.matmulNn(dao, gdn_out.?, dgv, t_len, vdim, h);
                    try q4_ops.gdnBackward(allocator, qkv_b, z_b, a_b, b_b, gdn_conv.?, gdn_alog.?, gdn_dt.?, gdn_norm.?, dgv, dqkv, dz, da, db, t_len, cfg.linear_num_key_heads, nvh, cfg.linear_key_head_dim, cfg.linear_conv_kernel_dim, cfg.output_gate_is_silu, cfg.rms_norm_eps);
                    q4_ops.matmulNn(dqkv, gdn_qkv.?, dtmp, t_len, h, c_gdn);
                    for (0..t_len * h) |i| dbi[i] += dtmp[i];
                    q4_ops.matmulNn(dz, gdn_z.?, dtmp, t_len, h, vdim);
                    for (0..t_len * h) |i| dbi[i] += dtmp[i];
                    q4_ops.matmulNn(da, gdn_a.?, dtmp, t_len, h, nvh);
                    for (0..t_len * h) |i| dbi[i] += dtmp[i];
                    q4_ops.matmulNn(db, gdn_b.?, dtmp, t_len, h, nvh);
                    for (0..t_len * h) |i| dbi[i] += dtmp[i];
                } else {
                    const qdim2 = cfg.num_attention_heads * 2 * cfg.head_dim;
                    const kvdim = cfg.num_key_value_heads * cfg.head_dim;
                    const aodim = cfg.num_attention_heads * cfg.head_dim;
                    const q_b = try allocator.alloc(f32, t_len * qdim2);
                    defer allocator.free(q_b);
                    const k_b = try allocator.alloc(f32, t_len * kvdim);
                    defer allocator.free(k_b);
                    const v_b = try allocator.alloc(f32, t_len * kvdim);
                    defer allocator.free(v_b);
                    const daob = try allocator.alloc(f32, t_len * aodim);
                    defer allocator.free(daob);
                    const dqb = try allocator.alloc(f32, t_len * qdim2);
                    defer allocator.free(dqb);
                    const dkb = try allocator.alloc(f32, t_len * kvdim);
                    defer allocator.free(dkb);
                    const dvb = try allocator.alloc(f32, t_len * kvdim);
                    defer allocator.free(dvb);
                    const dtmp = try allocator.alloc(f32, t_len * h);
                    defer allocator.free(dtmp);
                    q4_ops.matmulNt(bi, qsa_q.?, q_b, t_len, qdim2, h);
                    q4_ops.matmulNt(bi, qsa_k.?, k_b, t_len, kvdim, h);
                    q4_ops.matmulNt(bi, qsa_v.?, v_b, t_len, kvdim, h);
                    q4_ops.matmulNn(dao, qsa_o.?, daob, t_len, aodim, h);
                    try q4_ops.qsaAttnBackward(allocator, q_b, k_b, v_b, qsa_qn.?, qsa_kn.?, daob, dqb, dkb, dvb, t_len, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps);
                    q4_ops.matmulNn(dqb, qsa_q.?, dtmp, t_len, h, qdim2);
                    for (0..t_len * h) |i| dbi[i] += dtmp[i];
                    q4_ops.matmulNn(dkb, qsa_k.?, dtmp, t_len, h, kvdim);
                    for (0..t_len * h) |i| dbi[i] += dtmp[i];
                    q4_ops.matmulNn(dvb, qsa_v.?, dtmp, t_len, h, kvdim);
                    for (0..t_len * h) |i| dbi[i] += dtmp[i];
                }
            }
            try q4_ops.hcSublayerInBackward(allocator, if (is_ple) sl.s_post_ple else sl.s_in, attn_hc_norm, attn_hc_down, attn_hc_up, attn_hc_inj, d_attn_blk_in, d_attn_inj, d_s_draws[di], null, n_tok, h, hc, r_hc, cfg.rms_norm_eps);
            if (is_ple) {
                for (0..n_seqs) |si| {
                    const ple_e = try gatherPleEmbeddingF32(allocator, sr, l, cfg, tokens[si * t_len ..][0..t_len]);
                    defer allocator.free(ple_e);
                    try q4_ops.pleBackwardInplace(allocator, sl.s_in[si * t_len * hch ..][0 .. t_len * hch], ple_e, ple_kp.?, ple_vp.?, ple_nk.?, ple_nq.?, ple_nc.?, ple_cw.?, d_s_draws[di][si * t_len * hch ..][0 .. t_len * hch], t_len, h, hc, cfg.ple_embed_dim, cfg.ple_conv_kernel_size, cfg.ngram_size, cfg.rms_norm_eps);
                }
            }
        }
        if ((l % 10) == 0 or l + 1 == n_layers) {
            const dt_s = @as(f64, @floatFromInt(t_f0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) * 1e-9;
            std.debug.print("  [fisher] L{d:0>2}/{d} backward done ({d:.1}s)\n", .{ l, n_layers, dt_s });
        }
    }

    res.finalizeAndFloor(@floatFromInt(n_draws), 4);
    const dt_tot = @as(f64, @floatFromInt(t_f0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) * 1e-9;
    var cov: usize = 0;
    for (res.hits) |hc_v| {
        if (hc_v >= 4) cov += 1;
    }
    std.debug.print(
        "qad-qwen4: fisher done ({d:.1}s) seqs={d}x{d}={d} tok draws={d} expert_cov={d}/{d}\n",
        .{ dt_tot, n_seqs, t_len, n_tok, n_draws, cov, n_layers * n_exp },
    );
    return res;
}

/// Executes streaming HI2 v7 PTQ + `FrozenPrefixCache` QAD for one Qwen4 layer,
/// reading frozen prefix & stacked experts from `sr`, writing `layer_{l:02}.safetensors`
/// in `out_dir`, and propagating updated 4-stream residuals `curr_store -> next_store`.
pub fn processLayerStreaming(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    cfg: q4_cfg.Config,
    layer_idx: usize,
    all_tokens: []const u32,
    curr_store: *Bf16CalibStore,
    next_store: *Bf16CalibStore,
    out_dir: []const u8,
    rcfg: RunConfig,
    fisher: ?*const Qwen4AllLayerFisher,
) !LayerQadSummary {
    const h = cfg.hidden_size;
    const hc = cfg.hc_count;
    const hch = cfg.hcHidden();
    const r_hc = cfg.hc_lowrank;
    const inter = cfg.moe_intermediate_size;
    const n_exp = cfg.num_experts;
    const top_k = cfg.num_experts_per_tok;
    const n_seqs = curr_store.num_seqs;
    const n_train_seqs = if (rcfg.eval_seqs < n_seqs) n_seqs - rcfg.eval_seqs else n_seqs;
    const t_len = curr_store.seq_len;
    const total_tok = n_train_seqs * t_len;
    var kbuf: [256]u8 = undefined;

    // Load frozen prefix weights for this layer (1 layer resident at a time).
    const attn_hc_norm = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{layer_idx}));
    defer allocator.free(attn_hc_norm);
    const attn_hc_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{layer_idx}));
    defer allocator.free(attn_hc_down);
    const attn_hc_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{layer_idx}));
    defer allocator.free(attn_hc_up);
    const attn_hc_inj = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{layer_idx}));
    defer allocator.free(attn_hc_inj);

    const mlp_hc_norm = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{layer_idx}));
    defer allocator.free(mlp_hc_norm);
    const mlp_hc_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{layer_idx}));
    defer allocator.free(mlp_hc_down);
    const mlp_hc_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{layer_idx}));
    defer allocator.free(mlp_hc_up);
    const mlp_hc_inj = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{layer_idx}));
    defer allocator.free(mlp_hc_inj);

    const router_gate = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.gate.weight", .{layer_idx}));
    defer allocator.free(router_gate);
    const sh_gate_w = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{layer_idx}));
    defer allocator.free(sh_gate_w);
    const sh_gate = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{layer_idx}));
    defer allocator.free(sh_gate);
    const sh_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{layer_idx}));
    defer allocator.free(sh_up);
    const sh_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{layer_idx}));
    defer allocator.free(sh_down);

    const is_qsa = cfg.isFullAttnLayer(layer_idx);
    const is_ple = cfg.isPleLayer(layer_idx);

    const gdn_qkv = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{layer_idx})) else null;
    defer if (gdn_qkv) |p| allocator.free(p);
    const gdn_z = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{layer_idx})) else null;
    defer if (gdn_z) |p| allocator.free(p);
    const gdn_out = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{layer_idx})) else null;
    defer if (gdn_out) |p| allocator.free(p);
    const gdn_a = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{layer_idx})) else null;
    defer if (gdn_a) |p| allocator.free(p);
    const gdn_b = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{layer_idx})) else null;
    defer if (gdn_b) |p| allocator.free(p);
    const gdn_conv = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{layer_idx})) else null;
    defer if (gdn_conv) |p| allocator.free(p);
    const gdn_alog = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{layer_idx})) else null;
    defer if (gdn_alog) |p| allocator.free(p);
    const gdn_dt = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{layer_idx})) else null;
    defer if (gdn_dt) |p| allocator.free(p);
    const gdn_norm = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{layer_idx})) else null;
    defer if (gdn_norm) |p| allocator.free(p);

    const qsa_q = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{layer_idx})) else null;
    defer if (qsa_q) |p| allocator.free(p);
    const qsa_k = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{layer_idx})) else null;
    defer if (qsa_k) |p| allocator.free(p);
    const qsa_v = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{layer_idx})) else null;
    defer if (qsa_v) |p| allocator.free(p);
    const qsa_o = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{layer_idx})) else null;
    defer if (qsa_o) |p| allocator.free(p);
    const qsa_qn = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{layer_idx})) else null;
    defer if (qsa_qn) |p| allocator.free(p);
    const qsa_kn = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{layer_idx})) else null;
    defer if (qsa_kn) |p| allocator.free(p);

    const ple_kp = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.key_proj.weight", .{layer_idx})) else null;
    defer if (ple_kp) |p| allocator.free(p);
    const ple_vp = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.value_proj.weight", .{layer_idx})) else null;
    defer if (ple_vp) |p| allocator.free(p);
    const ple_nk = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_key.weight", .{layer_idx})) else null;
    defer if (ple_nk) |p| allocator.free(p);
    const ple_nq = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_query.weight", .{layer_idx})) else null;
    defer if (ple_nq) |p| allocator.free(p);
    const ple_nc = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_conv.weight", .{layer_idx})) else null;
    defer if (ple_nc) |p| allocator.free(p);
    const ple_cw = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.conv1d.weight", .{layer_idx})) else null;
    defer if (ple_cw) |p| allocator.free(p);

    // Pre-quantize the safe dense projections to `hi2v7` `plain8` (cid=23, rot_in=128,
    // rot_out=1, k_out=0, blk_k=0) and overwrite the in-memory f32 buffers with their
    // dequantized values so FrozenPrefixCache + MoE QAD compensate for plain8 error.
    var p8_sh_gate = try q4_model.quantizePlain8AndDequantInplace(allocator, sh_gate, @intCast(cfg.shared_expert_intermediate_size), @intCast(h));
    defer p8_sh_gate.deinit(allocator);
    var p8_sh_up = try q4_model.quantizePlain8AndDequantInplace(allocator, sh_up, @intCast(cfg.shared_expert_intermediate_size), @intCast(h));
    defer p8_sh_up.deinit(allocator);
    var p8_sh_down = try q4_model.quantizePlain8AndDequantInplace(allocator, sh_down, @intCast(h), @intCast(cfg.shared_expert_intermediate_size));
    defer p8_sh_down.deinit(allocator);

    var p8_gdn_qkv: ?q4_model.Plain8DenseV7 = if (!is_qsa)
        try q4_model.quantizePlain8AndDequantInplace(allocator, gdn_qkv.?, @intCast(cfg.gdnConvDim()), @intCast(h))
    else
        null;
    defer if (p8_gdn_qkv) |*p| p.deinit(allocator);
    var p8_gdn_z: ?q4_model.Plain8DenseV7 = if (!is_qsa)
        try q4_model.quantizePlain8AndDequantInplace(allocator, gdn_z.?, @intCast(cfg.gdnVDim()), @intCast(h))
    else
        null;
    defer if (p8_gdn_z) |*p| p.deinit(allocator);
    var p8_gdn_out: ?q4_model.Plain8DenseV7 = if (!is_qsa)
        try q4_model.quantizePlain8AndDequantInplace(allocator, gdn_out.?, @intCast(h), @intCast(cfg.gdnVDim()))
    else
        null;
    defer if (p8_gdn_out) |*p| p.deinit(allocator);

    var p8_qsa_q: ?q4_model.Plain8DenseV7 = if (is_qsa)
        try q4_model.quantizePlain8AndDequantInplace(allocator, qsa_q.?, @intCast(cfg.num_attention_heads * 2 * cfg.head_dim), @intCast(h))
    else
        null;
    defer if (p8_qsa_q) |*p| p.deinit(allocator);
    var p8_qsa_k: ?q4_model.Plain8DenseV7 = if (is_qsa)
        try q4_model.quantizePlain8AndDequantInplace(allocator, qsa_k.?, @intCast(cfg.num_key_value_heads * cfg.head_dim), @intCast(h))
    else
        null;
    defer if (p8_qsa_k) |*p| p.deinit(allocator);
    var p8_qsa_v: ?q4_model.Plain8DenseV7 = if (is_qsa)
        try q4_model.quantizePlain8AndDequantInplace(allocator, qsa_v.?, @intCast(cfg.num_key_value_heads * cfg.head_dim), @intCast(h))
    else
        null;
    defer if (p8_qsa_v) |*p| p.deinit(allocator);
    var p8_qsa_o: ?q4_model.Plain8DenseV7 = if (is_qsa)
        try q4_model.quantizePlain8AndDequantInplace(allocator, qsa_o.?, @intCast(h), @intCast(cfg.num_attention_heads * cfg.head_dim))
    else
        null;
    defer if (p8_qsa_o) |*p| p.deinit(allocator);

    // 1. Run frozen prefix ONCE across all sequences & cache compact FrozenPrefixSeq.
    const prefix_seqs = try allocator.alloc(q4_layer.FrozenPrefixSeq, n_seqs);
    var built_seqs: usize = 0;
    defer {
        for (prefix_seqs[0..built_seqs]) |*ps| ps.deinit(allocator);
        allocator.free(prefix_seqs);
    }
    const inj_alphas = try allocator.alloc(f32, n_seqs * t_len * hc);
    defer allocator.free(inj_alphas);
    const s_buf = try allocator.alloc(f32, t_len * hch);
    defer allocator.free(s_buf);
    const attn_out = try allocator.alloc(f32, t_len * h);
    defer allocator.free(attn_out);
    const rids = try allocator.alloc(u16, t_len * top_k);
    defer allocator.free(rids);
    const rwts = try allocator.alloc(f32, t_len * top_k);
    defer allocator.free(rwts);
    const expert_energies = try allocator.alloc(f64, n_exp);
    defer allocator.free(expert_energies);
    @memset(expert_energies, 0.0);

    const t_layer0 = std.Io.Clock.Timestamp.now(io, .awake);
    const rot_in: usize = cfg.hi2_rot_in;
    const n_blk_w13 = h / rot_in;
    const h_in_w13 = try allocator.alloc(f64, n_blk_w13 * rot_in * rot_in);
    defer allocator.free(h_in_w13);
    @memset(h_in_w13, 0.0);
    const sum_sq_w13 = try allocator.alloc(f64, h);
    defer allocator.free(sum_sq_w13);
    @memset(sum_sq_w13, 0.0);

    // Parallelize the independent frozen-prefix pass across sequences (16 workers on M5U,
    // single worker on small unit runs). `io_mutex` serializes shared `bf16_buf` / PLE reads.
    const n_workers: usize = if (n_seqs >= 16) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
    var io_mutex = std.Io.Mutex.init;
    const PrefixCtx = struct {
        alloc: Allocator,
        io: std.Io,
        sr: *shards.SourceReader,
        cfg: q4_cfg.Config,
        layer_idx: usize,
        all_tokens: []const u32,
        curr_store: *Bf16CalibStore,
        next_store: *Bf16CalibStore,
        io_mutex: *std.Io.Mutex,
        is_qsa: bool,
        is_ple: bool,
        t_len: usize,
        h: usize,
        hc: usize,
        hch: usize,
        r_hc: usize,
        n_exp: usize,
        top_k: usize,
        rot_in: usize,
        n_train_seqs: usize,
        n_seqs: usize,
        t_layer0: std.Io.Clock.Timestamp,
        attn_hc_norm: []const f32,
        attn_hc_down: []const f32,
        attn_hc_up: []const f32,
        attn_hc_inj: []const f32,
        mlp_hc_norm: []const f32,
        mlp_hc_down: []const f32,
        mlp_hc_up: []const f32,
        mlp_hc_inj: []const f32,
        router_gate: []const f32,
        sh_gate_w: []const f32,
        sh_gate: []const f32,
        sh_up: []const f32,
        sh_down: []const f32,
        gdn_qkv: ?[]const f32,
        gdn_z: ?[]const f32,
        gdn_out: ?[]const f32,
        gdn_a: ?[]const f32,
        gdn_b: ?[]const f32,
        gdn_conv: ?[]const f32,
        gdn_alog: ?[]const f32,
        gdn_dt: ?[]const f32,
        gdn_norm: ?[]const f32,
        qsa_q: ?[]const f32,
        qsa_k: ?[]const f32,
        qsa_v: ?[]const f32,
        qsa_o: ?[]const f32,
        qsa_qn: ?[]const f32,
        qsa_kn: ?[]const f32,
        ple_kp: ?[]const f32,
        ple_vp: ?[]const f32,
        ple_nk: ?[]const f32,
        ple_nq: ?[]const f32,
        ple_nc: ?[]const f32,
        ple_cw: ?[]const f32,
        prefix_seqs: []q4_layer.FrozenPrefixSeq,
        inj_alphas: []f32,
        built_flags: []bool,
        next_idx: std.atomic.Value(usize) = .init(0),
        done_cnt: std.atomic.Value(usize) = .init(0),
        err_flag: std.atomic.Value(bool) = .init(false),
        first_err: ?anyerror = null,

        fn recordErr(self: *@This(), e: anyerror) void {
            if (!self.err_flag.swap(true, .acq_rel)) self.first_err = e;
        }

        fn runWorker(self: *@This(), loc_h: []f64, loc_e: []f64, loc_ss: []f64) void {
            const s_loc = self.alloc.alloc(f32, self.t_len * self.hch) catch |e| {
                self.recordErr(e);
                return;
            };
            defer self.alloc.free(s_loc);
            const ao_loc = self.alloc.alloc(f32, self.t_len * self.h) catch |e| {
                self.recordErr(e);
                return;
            };
            defer self.alloc.free(ao_loc);
            const ri_loc = self.alloc.alloc(u16, self.t_len * self.top_k) catch |e| {
                self.recordErr(e);
                return;
            };
            defer self.alloc.free(ri_loc);
            const rw_loc = self.alloc.alloc(f32, self.t_len * self.top_k) catch |e| {
                self.recordErr(e);
                return;
            };
            defer self.alloc.free(rw_loc);
            while (true) {
                const si = self.next_idx.fetchAdd(1, .monotonic);
                if (si >= self.n_seqs or self.err_flag.load(.acquire)) break;
                self.runOne(si, s_loc, ao_loc, ri_loc, rw_loc, loc_h, loc_e, loc_ss) catch |e| {
                    self.recordErr(e);
                    break;
                };
            }
        }

        fn runOne(self: *@This(), si: usize, s_loc: []f32, ao_loc: []f32, ri_loc: []u16, rw_loc: []f32, loc_h: []f64, loc_e: []f64, loc_ss: []f64) !void {
            const tl = self.t_len;
            const hh = self.h;
            const hcc = self.hc;
            const r_hc_l = self.r_hc;
            const a = self.alloc;
            {
                self.io_mutex.lockUncancelable(self.io);
                defer self.io_mutex.unlock(self.io);
                try self.curr_store.readSeqInto(si, s_loc);
            }
            if (self.is_ple) {
                const ple_e = blk: {
                    self.io_mutex.lockUncancelable(self.io);
                    defer self.io_mutex.unlock(self.io);
                    break :blk try gatherPleEmbeddingF32(a, self.sr, self.layer_idx, self.cfg, self.all_tokens[si * tl ..][0..tl]);
                };
                defer a.free(ple_e);
                try q4_ops.pleForwardInplace(a, s_loc, ple_e, self.ple_kp.?, self.ple_vp.?, self.ple_nk.?, self.ple_nq.?, self.ple_nc.?, self.ple_cw.?, tl, hh, hcc, self.cfg.ple_embed_dim, self.cfg.ple_conv_kernel_size, self.cfg.ngram_size, self.cfg.rms_norm_eps);
            }
            var ahc = try q4_ops.hcSublayerIn(a, s_loc, self.attn_hc_norm, self.attn_hc_down, self.attn_hc_up, self.attn_hc_inj, tl, hh, hcc, r_hc_l, self.cfg.rms_norm_eps);
            defer ahc.deinit();

            if (!self.is_qsa) {
                const c_gdn = self.cfg.gdnConvDim();
                const vdim = self.cfg.gdnVDim();
                const qkv_b = try a.alloc(f32, tl * c_gdn);
                defer a.free(qkv_b);
                const z_b = try a.alloc(f32, tl * vdim);
                defer a.free(z_b);
                const a_b = try a.alloc(f32, tl * self.cfg.linear_num_value_heads);
                defer a.free(a_b);
                const b_b = try a.alloc(f32, tl * self.cfg.linear_num_value_heads);
                defer a.free(b_b);
                const gv_b = try a.alloc(f32, tl * vdim);
                defer a.free(gv_b);
                q4_ops.matmulNt(ahc.blk_in, self.gdn_qkv.?, qkv_b, tl, c_gdn, hh);
                q4_ops.matmulNt(ahc.blk_in, self.gdn_z.?, z_b, tl, vdim, hh);
                q4_ops.matmulNt(ahc.blk_in, self.gdn_a.?, a_b, tl, self.cfg.linear_num_value_heads, hh);
                q4_ops.matmulNt(ahc.blk_in, self.gdn_b.?, b_b, tl, self.cfg.linear_num_value_heads, hh);
                try q4_ops.gdnForward(a, qkv_b, z_b, a_b, b_b, self.gdn_conv.?, self.gdn_alog.?, self.gdn_dt.?, self.gdn_norm.?, gv_b, tl, self.cfg.linear_num_key_heads, self.cfg.linear_num_value_heads, self.cfg.linear_key_head_dim, self.cfg.linear_conv_kernel_dim, self.cfg.output_gate_is_silu, self.cfg.rms_norm_eps);
                q4_ops.matmulNt(gv_b, self.gdn_out.?, ao_loc, tl, hh, vdim);
            } else {
                const qdim2 = self.cfg.num_attention_heads * 2 * self.cfg.head_dim;
                const kvdim = self.cfg.num_key_value_heads * self.cfg.head_dim;
                const q_b = try a.alloc(f32, tl * qdim2);
                defer a.free(q_b);
                const k_b = try a.alloc(f32, tl * kvdim);
                defer a.free(k_b);
                const v_b = try a.alloc(f32, tl * kvdim);
                defer a.free(v_b);
                const ao_b = try a.alloc(f32, tl * self.cfg.num_attention_heads * self.cfg.head_dim);
                defer a.free(ao_b);
                q4_ops.matmulNt(ahc.blk_in, self.qsa_q.?, q_b, tl, qdim2, hh);
                q4_ops.matmulNt(ahc.blk_in, self.qsa_k.?, k_b, tl, kvdim, hh);
                q4_ops.matmulNt(ahc.blk_in, self.qsa_v.?, v_b, tl, kvdim, hh);
                try q4_ops.qsaAttnForward(a, q_b, k_b, v_b, self.qsa_qn.?, self.qsa_kn.?, ao_b, tl, self.cfg.num_attention_heads, self.cfg.num_key_value_heads, self.cfg.head_dim, self.cfg.rotary_dim, self.cfg.rope_theta, self.cfg.rms_norm_eps);
                q4_ops.matmulNt(ao_b, self.qsa_o.?, ao_loc, tl, hh, self.cfg.num_attention_heads * self.cfg.head_dim);
            }

            q4_ops.hcCombineInplace(s_loc, ao_loc, ahc.inj_alpha, tl, hh, hcc);
            var mhc = try q4_ops.hcSublayerIn(a, s_loc, self.mlp_hc_norm, self.mlp_hc_down, self.mlp_hc_up, self.mlp_hc_inj, tl, hh, hcc, r_hc_l, self.cfg.rms_norm_eps);
            defer mhc.deinit();

            const sh_inter = self.cfg.shared_expert_intermediate_size;
            const sh_g = try a.alloc(f32, tl * sh_inter);
            defer a.free(sh_g);
            const sh_u = try a.alloc(f32, tl * sh_inter);
            defer a.free(sh_u);
            const sh_o = try a.alloc(f32, tl * hh);
            defer a.free(sh_o);
            q4_ops.matmulNt(mhc.blk_in, self.sh_gate, sh_g, tl, sh_inter, hh);
            q4_ops.matmulNt(mhc.blk_in, self.sh_up, sh_u, tl, sh_inter, hh);
            for (0..tl * sh_inter) |ii| sh_g[ii] = @floatCast(q4_ops.siluF64(sh_g[ii]) * @as(f64, sh_u[ii]));
            q4_ops.matmulNt(sh_g, self.sh_down, sh_o, tl, hh, sh_inter);
            for (0..tl) |t| {
                var dot: f64 = 0.0;
                for (0..hh) |d| dot += @as(f64, mhc.blk_in[t * hh + d]) * @as(f64, self.sh_gate_w[d]);
                const sg = q4_ops.sigmoidF64(dot);
                for (0..hh) |d| sh_o[t * hh + d] = @floatCast(@as(f64, sh_o[t * hh + d]) * sg);
            }
            q4_ops.hcCombineInplace(s_loc, sh_o, mhc.inj_alpha, tl, hh, hcc);
            {
                self.io_mutex.lockUncancelable(self.io);
                defer self.io_mutex.unlock(self.io);
                try self.next_store.writeSeq(si, s_loc);
            }
            @memcpy(self.inj_alphas[si * tl * hcc ..][0 .. tl * hcc], mhc.inj_alpha);

            try q4_ops.routerTopkForward(a, mhc.blk_in, self.router_gate, ri_loc, rw_loc, tl, hh, self.n_exp, self.top_k, self.cfg.norm_topk_prob);

            if (si < self.n_train_seqs) {
                const hb_seq = try q4_model.accumInputHessianBlocks(a, mhc.blk_in, tl, hh, self.rot_in);
                defer a.free(hb_seq);
                for (0..loc_h.len) |i| loc_h[i] += hb_seq[i];
                for (0..tl) |t| {
                    var xsq: f64 = 0.0;
                    const xt = mhc.blk_in[t * hh ..][0..hh];
                    for (xt, 0..) |v, ci| {
                        const vf: f64 = v;
                        const vv = vf * vf;
                        xsq += vv;
                        loc_ss[ci] += vv;
                    }
                    for (0..self.top_k) |kk| {
                        const eid = ri_loc[t * self.top_k + kk];
                        const rw: f64 = rw_loc[t * self.top_k + kk];
                        loc_e[eid] += rw * rw * xsq;
                    }
                }
            }

            const y_star = try a.alloc(f32, tl * hh);
            errdefer a.free(y_star);
            @memset(y_star, 0.0);
            const alpha_sum = try a.alloc(f32, tl);
            errdefer a.free(alpha_sum);
            for (0..tl) |t| {
                var asum: f64 = 0.0;
                for (0..hcc) |c| {
                    const al: f64 = mhc.inj_alpha[t * hcc + c];
                    asum += al * al;
                }
                alpha_sum[t] = @floatCast(asum);
            }
            self.prefix_seqs[si] = .{
                .seq_len = tl,
                .hidden = hh,
                .top_k = self.top_k,
                .blk_in = try a.dupe(f32, mhc.blk_in),
                .route_ids = try a.dupe(u16, ri_loc),
                .route_weights = try a.dupe(f32, rw_loc),
                .y_star = y_star,
                .alpha_sum = alpha_sum,
                .c_const = 0.0,
            };
            self.built_flags[si] = true;
            const d = self.done_cnt.fetchAdd(1, .monotonic) + 1;
            if (d % 128 == 0 or d == self.n_seqs) {
                const dt_s = @as(f64, @floatFromInt(self.t_layer0.durationTo(std.Io.Clock.Timestamp.now(self.io, .awake)).raw.nanoseconds)) * 1e-9;
                std.debug.print("  [L{d:0>2}] prefix {d}/{d} ({d:.1}s)\n", .{ self.layer_idx, d, self.n_seqs, dt_s });
            }
        }
    };
    const built_flags = try allocator.alloc(bool, n_seqs);
    defer allocator.free(built_flags);
    @memset(built_flags, false);
    defer {
        for (prefix_seqs, 0..) |*ps, si| {
            if (built_flags[si]) ps.deinit(allocator);
        }
        built_seqs = 0; // owned/freed via built_flags above
    }
    var pctx = PrefixCtx{
        .alloc = allocator,
        .io = io,
        .sr = sr,
        .cfg = cfg,
        .layer_idx = layer_idx,
        .all_tokens = all_tokens,
        .curr_store = curr_store,
        .next_store = next_store,
        .io_mutex = &io_mutex,
        .is_qsa = is_qsa,
        .is_ple = is_ple,
        .t_len = t_len,
        .h = h,
        .hc = hc,
        .hch = hch,
        .r_hc = r_hc,
        .n_exp = n_exp,
        .top_k = top_k,
        .rot_in = rot_in,
        .n_train_seqs = n_train_seqs,
        .n_seqs = n_seqs,
        .t_layer0 = t_layer0,
        .attn_hc_norm = attn_hc_norm,
        .attn_hc_down = attn_hc_down,
        .attn_hc_up = attn_hc_up,
        .attn_hc_inj = attn_hc_inj,
        .mlp_hc_norm = mlp_hc_norm,
        .mlp_hc_down = mlp_hc_down,
        .mlp_hc_up = mlp_hc_up,
        .mlp_hc_inj = mlp_hc_inj,
        .router_gate = router_gate,
        .sh_gate_w = sh_gate_w,
        .sh_gate = sh_gate,
        .sh_up = sh_up,
        .sh_down = sh_down,
        .gdn_qkv = gdn_qkv,
        .gdn_z = gdn_z,
        .gdn_out = gdn_out,
        .gdn_a = gdn_a,
        .gdn_b = gdn_b,
        .gdn_conv = gdn_conv,
        .gdn_alog = gdn_alog,
        .gdn_dt = gdn_dt,
        .gdn_norm = gdn_norm,
        .qsa_q = qsa_q,
        .qsa_k = qsa_k,
        .qsa_v = qsa_v,
        .qsa_o = qsa_o,
        .qsa_qn = qsa_qn,
        .qsa_kn = qsa_kn,
        .ple_kp = ple_kp,
        .ple_vp = ple_vp,
        .ple_nk = ple_nk,
        .ple_nq = ple_nq,
        .ple_nc = ple_nc,
        .ple_cw = ple_cw,
        .prefix_seqs = prefix_seqs,
        .inj_alphas = inj_alphas,
        .built_flags = built_flags,
    };
    const loc_hs = try allocator.alloc([]f64, n_workers);
    defer allocator.free(loc_hs);
    const loc_es = try allocator.alloc([]f64, n_workers);
    defer allocator.free(loc_es);
    const loc_sss = try allocator.alloc([]f64, n_workers);
    defer allocator.free(loc_sss);
    for (0..n_workers) |wi| {
        loc_hs[wi] = try allocator.alloc(f64, h_in_w13.len);
        @memset(loc_hs[wi], 0.0);
        loc_es[wi] = try allocator.alloc(f64, n_exp);
        @memset(loc_es[wi], 0.0);
        loc_sss[wi] = try allocator.alloc(f64, h);
        @memset(loc_sss[wi], 0.0);
    }
    defer {
        for (0..n_workers) |wi| {
            allocator.free(loc_hs[wi]);
            allocator.free(loc_es[wi]);
            allocator.free(loc_sss[wi]);
        }
    }
    if (n_workers == 1) {
        pctx.runWorker(loc_hs[0], loc_es[0], loc_sss[0]);
    } else {
        const threads = try allocator.alloc(std.Thread, n_workers);
        defer allocator.free(threads);
        var spawned: usize = 0;
        errdefer for (threads[0..spawned]) |th| th.join();
        for (0..n_workers) |wi| {
            threads[wi] = try std.Thread.spawn(.{}, PrefixCtx.runWorker, .{ &pctx, loc_hs[wi], loc_es[wi], loc_sss[wi] });
            spawned += 1;
        }
        for (threads) |th| th.join();
        spawned = 0;
    }
    if (pctx.first_err) |e| return e;
    for (0..n_workers) |wi| {
        for (0..h_in_w13.len) |i| h_in_w13[i] += loc_hs[wi][i];
        for (0..n_exp) |i| expert_energies[i] += loc_es[wi][i];
        for (0..h) |i| sum_sq_w13[i] += loc_sss[wi][i];
    }
    const act_rms_w13 = try allocator.alloc(f64, h);
    defer allocator.free(act_rms_w13);
    const inv_tr_tok = if (n_train_seqs * t_len > 0) 1.0 / @as(f64, @floatFromInt(n_train_seqs * t_len)) else 0.0;
    for (0..h) |i| act_rms_w13[i] = @sqrt(sum_sq_w13[i] * inv_tr_tok);
    const t_after_prefix = std.Io.Clock.Timestamp.now(io, .awake);

    // 2. Plan uniform per-expert codecs via HI2 v7 knapsack (top 1-2% -> plain8).
    const expert_cids = try q4_model.planRoutedExpertCodecs(allocator, expert_energies, rcfg.recipe);
    defer allocator.free(expert_cids);
    var sum_bpw: f64 = 0.0;
    var n_p8: usize = 0;
    for (expert_cids) |cid| {
        if (cid == q4_cfg.CID_PLAIN8) n_p8 += 1;
        sum_bpw += @as(f64, @floatFromInt((try hi2_v7.codeSpecV7(cid)).bpw_x100)) / 100.0;
    }

    // 3. Build single-pass CSR token routing table per expert (avoids E*N*T*K scan)
    //    and stream each BF16 expert once using batched AMX cblas_sgemm.
    //    Only train sequences (`si < n_train_seqs`) feed `h_in_w2` so the eval tail stays disjoint.
    const all_tok_pairs = n_seqs * t_len * top_k;
    const counts = try allocator.alloc(usize, n_exp);
    defer allocator.free(counts);
    @memset(counts, 0);
    for (prefix_seqs) |ps| {
        for (ps.route_ids) |eid| counts[eid] += 1;
    }
    const offsets = try allocator.alloc(usize, n_exp + 1);
    defer allocator.free(offsets);
    offsets[0] = 0;
    for (0..n_exp) |ei| offsets[ei + 1] = offsets[ei] + counts[ei];
    const csr_seq = try allocator.alloc(u32, all_tok_pairs);
    defer allocator.free(csr_seq);
    const csr_tok = try allocator.alloc(u32, all_tok_pairs);
    defer allocator.free(csr_tok);
    const csr_rw = try allocator.alloc(f32, all_tok_pairs);
    defer allocator.free(csr_rw);
    _ = total_tok;
    const cursors = try allocator.alloc(usize, n_exp);
    defer allocator.free(cursors);
    @memcpy(cursors, offsets[0..n_exp]);
    for (prefix_seqs, 0..) |ps, si| {
        for (0..t_len) |t| {
            for (0..top_k) |kk| {
                const p = t * top_k + kk;
                const ei = ps.route_ids[p];
                const dst = cursors[ei];
                cursors[ei] = dst + 1;
                csr_seq[dst] = @intCast(si);
                csr_tok[dst] = @intCast(t);
                csr_rw[dst] = ps.route_weights[p];
            }
        }
    }

    const gu_name = try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{layer_idx});
    defer allocator.free(gu_name);
    const dn_name = try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.experts.down_proj", .{layer_idx});
    defer allocator.free(dn_name);

    const pairs = try allocator.alloc(q4_layer.QuantExpertPair, n_exp);
    const pairs_done = try allocator.alloc(bool, n_exp);
    @memset(pairs_done, false);
    defer {
        for (pairs_done, 0..) |done, ei| {
            if (done) pairs[ei].deinit(allocator);
        }
        allocator.free(pairs_done);
        allocator.free(pairs);
    }
    var fields = std.ArrayList(sw.Field).empty;
    var owned_bufs = std.ArrayList([]u8).empty;
    var owned_shapes = std.ArrayList([]usize).empty;
    defer {
        for (owned_shapes.items) |s| allocator.free(s);
        owned_shapes.deinit(allocator);
        for (owned_bufs.items) |b| allocator.free(b);
        owned_bufs.deinit(allocator);
        fields.deinit(allocator);
    }
    const enc_w13s = try allocator.alloc(?hi2_v7_quant.MatrixEncodedV7, n_exp);
    const enc_w2s = try allocator.alloc(?hi2_v7_quant.MatrixEncodedV7, n_exp);
    @memset(enc_w13s, null);
    @memset(enc_w2s, null);
    defer {
        for (enc_w13s) |*e| if (e.*) |*ev| ev.deinit(allocator);
        for (enc_w2s) |*e| if (e.*) |*ev| ev.deinit(allocator);
        allocator.free(enc_w13s);
        allocator.free(enc_w2s);
    }

    // Pre-factor shared `h_in_w13` Cholesky ONCE per layer with dead-neuron nullspace
    // harvesting, live-only damping, and `blockLdlFactorPsd`.
    const t_prefac0 = std.Io.Clock.Timestamp.now(io, .awake);
    var pre_h_in_w13 = try hi2_v7_quant.factorInBlocksWithDeadCols(
        allocator,
        h_in_w13,
        @intCast(h),
        cfg.hi2_rot_in,
        rcfg.damp,
        if (rcfg.dead_neuron_rms_thresh > 0.0) act_rms_w13 else null,
        rcfg.dead_neuron_rms_thresh,
    );
    defer pre_h_in_w13.deinit(allocator);
    const prefac_s = @as(f64, @floatFromInt(t_prefac0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) * 1e-9;

    // Pre-open expert shard files once on the main thread so `readPositionalAll` is lock-free across workers.
    inline for (.{ gu_name, dn_name }) |ename| {
        const ef = sr.getField(ename) orelse return error.MissingTensor;
        const sh = &sr.shards[ef.shard_index];
        if (sh.file == null) sh.file = try openFileFlex(sr.io, sh.path, .{});
    }

    const chunk_cap: usize = 512;
    const n_blk_w2 = inter / rot_in;
    const exp_seq_locks = try allocator.alloc(std.atomic.Value(u8), n_seqs);
    defer allocator.free(exp_seq_locks);
    for (exp_seq_locks) |*lk| lk.* = .init(0);

    const ExpCtx = struct {
        alloc: Allocator,
        io: std.Io,
        sr: *shards.SourceReader,
        gu_name: []const u8,
        dn_name: []const u8,
        cfg: q4_cfg.Config,
        rcfg: RunConfig,
        pre_h_in_w13: *const hi2_v7_quant.PreFactoredInHessian,
        act_rms_w13: []const f64,
        fisher: ?*const Qwen4AllLayerFisher,
        expert_cids: []const u8,
        prefix_seqs: []q4_layer.FrozenPrefixSeq,
        n_train_seqs: usize,
        offsets: []const usize,
        counts: []const usize,
        csr_seq: []const u32,
        csr_tok: []const u32,
        csr_rw: []const f32,
        seq_locks: []std.atomic.Value(u8),
        enc_w13s: []?hi2_v7_quant.MatrixEncodedV7,
        enc_w2s: []?hi2_v7_quant.MatrixEncodedV7,
        pairs: []q4_layer.QuantExpertPair,
        pairs_done: []bool,
        h: usize,
        inter: usize,
        rot_in: usize,
        n_blk_w2: usize,
        chunk_cap: usize,
        next_exp: std.atomic.Value(usize) = .init(0),
        done_exp: std.atomic.Value(usize) = .init(0),
        hess_ns: std.atomic.Value(u64) = .init(0),
        quant_ns: std.atomic.Value(u64) = .init(0),
        dead_w2_tot: std.atomic.Value(usize) = .init(0),
        fisher_used: std.atomic.Value(usize) = .init(0),
        layer_idx: usize,
        t_after_prefix: std.Io.Clock.Timestamp,
        err_flag: std.atomic.Value(bool) = .init(false),
        first_err: ?anyerror = null,

        fn recordErr(self: *@This(), e: anyerror) void {
            if (!self.err_flag.swap(true, .acq_rel)) self.first_err = e;
        }

        fn run(self: *@This()) void {
            const a = self.alloc;
            const hh = self.h;
            const ii = self.inter;
            const cap = self.chunk_cap;
            const x_chunk = a.alloc(f32, cap * hh) catch |e| return self.recordErr(e);
            defer a.free(x_chunk);
            const gu_chunk = a.alloc(f32, cap * 2 * ii) catch |e| return self.recordErr(e);
            defer a.free(gu_chunk);
            const mid_chunk = a.alloc(f32, cap * ii) catch |e| return self.recordErr(e);
            defer a.free(mid_chunk);
            const ye_chunk = a.alloc(f32, cap * hh) catch |e| return self.recordErr(e);
            defer a.free(ye_chunk);
            const mid_tr = a.alloc(f32, cap * ii) catch |e| return self.recordErr(e);
            defer a.free(mid_tr);
            const h_in_w2 = a.alloc(f64, self.n_blk_w2 * self.rot_in * self.rot_in) catch |e| return self.recordErr(e);
            defer a.free(h_in_w2);
            const sum_sq_w2 = a.alloc(f64, ii) catch |e| return self.recordErr(e);
            defer a.free(sum_sq_w2);
            const act_rms_w2 = a.alloc(f64, ii) catch |e| return self.recordErr(e);
            defer a.free(act_rms_w2);
            const blk_buf = a.alloc(f64, cap * self.rot_in) catch |e| return self.recordErr(e);
            defer a.free(blk_buf);

            while (true) {
                const ei = self.next_exp.fetchAdd(1, .monotonic);
                if (ei >= self.expert_cids.len or self.err_flag.load(.acquire)) break;
                const t0 = std.Io.Clock.Timestamp.now(self.io, .awake);
                const w13_f = readStackedExpertF32(a, self.sr, self.gu_name, ei, 2 * ii, hh) catch |err| return self.recordErr(err);
                defer a.free(w13_f);
                const w2_f = readStackedExpertF32(a, self.sr, self.dn_name, ei, hh, ii) catch |err| return self.recordErr(err);
                defer a.free(w2_f);

                @memset(h_in_w2, 0.0);
                @memset(sum_sq_w2, 0.0);
                var n_tr_e: usize = 0;
                const s0 = self.offsets[ei];
                const total_e = self.counts[ei];
                var off: usize = 0;
                while (off < total_e) {
                    const m = @min(cap, total_e - off);
                    for (0..m) |i| {
                        const si = self.csr_seq[s0 + off + i];
                        const t = self.csr_tok[s0 + off + i];
                        @memcpy(x_chunk[i * hh ..][0..hh], self.prefix_seqs[si].blk_in[t * hh ..][0..hh]);
                    }
                    q4_ops.matmulNt(x_chunk[0 .. m * hh], w13_f, gu_chunk[0 .. m * 2 * ii], m, 2 * ii, hh);
                    for (0..m) |i| {
                        const g = gu_chunk[i * 2 * ii ..][0..ii];
                        const u = gu_chunk[i * 2 * ii + ii ..][0..ii];
                        const md = mid_chunk[i * ii ..][0..ii];
                        for (0..ii) |j| md[j] = @floatCast(q4_ops.siluF64(g[j]) * @as(f64, u[j]));
                    }
                    q4_ops.matmulNt(mid_chunk[0 .. m * ii], w2_f, ye_chunk[0 .. m * hh], m, hh, ii);
                    var n_tr_m: usize = 0;
                    for (0..m) |i| {
                        const si = self.csr_seq[s0 + off + i];
                        const t = self.csr_tok[s0 + off + i];
                        const rw: f32 = self.csr_rw[s0 + off + i];
                        const ys = self.prefix_seqs[si].y_star[t * hh ..][0..hh];
                        const ye = ye_chunk[i * hh ..][0..hh];
                        {
                            const lk = &self.seq_locks[si];
                            while (lk.swap(1, .acquire) != 0) std.atomic.spinLoopHint();
                            defer lk.store(0, .release);
                            for (0..hh) |d| ys[d] += rw * ye[d];
                        }
                        if (si < self.n_train_seqs) {
                            @memcpy(mid_tr[n_tr_m * ii ..][0..ii], mid_chunk[i * ii ..][0..ii]);
                            n_tr_m += 1;
                        }
                    }
                    if (n_tr_m > 0) {
                        for (0..n_tr_m) |mi| {
                            const mr = mid_tr[mi * ii ..][0..ii];
                            for (mr, 0..) |v, j| sum_sq_w2[j] += @as(f64, v) * @as(f64, v);
                        }
                        n_tr_e += n_tr_m;
                        q4_model.accumInputHessianBlocksInto(h_in_w2, blk_buf, mid_tr[0 .. n_tr_m * ii], n_tr_m, ii, self.rot_in) catch |err| return self.recordErr(err);
                    }
                    off += m;
                }
                q4_model.symmetrizeInputHessianBlocks(h_in_w2, ii, self.rot_in);
                const arms_w2_opt: ?[]const f64 = if (self.rcfg.dead_neuron_rms_thresh > 0.0 and n_tr_e > 0) blk: {
                    const inv_ne = 1.0 / @as(f64, @floatFromInt(n_tr_e));
                    var nd: usize = 0;
                    for (0..ii) |j| {
                        const rms = @sqrt(sum_sq_w2[j] * inv_ne);
                        act_rms_w2[j] = rms;
                        if (rms < self.rcfg.dead_neuron_rms_thresh) nd += 1;
                    }
                    if (nd > 0) _ = self.dead_w2_tot.fetchAdd(nd, .monotonic);
                    break :blk act_rms_w2;
                } else null;
                const t1 = std.Io.Clock.Timestamp.now(self.io, .awake);
                _ = self.hess_ns.fetchAdd(@intCast(@max(0, t0.durationTo(t1).raw.nanoseconds)), .monotonic);

                const ho_w13: ?[]const f64 = if (self.fisher) |f| f.getW13(self.layer_idx, ei, 4) else null;
                const ho_w2: ?[]const f64 = if (self.fisher) |f| f.getW2(self.layer_idx, ei, 4) else null;
                if (ho_w13 != null or ho_w2 != null) _ = self.fisher_used.fetchAdd(1, .monotonic);

                const cid = self.expert_cids[ei];
                const e13 = hi2_v7_quant.quantizeMatrixV7(a, .{
                    .cid = cid,
                    .rot_in = self.cfg.hi2_rot_in,
                    .rot_out = 1,
                    .k_out = 4,
                    .pre_h_in = self.pre_h_in_w13,
                    .h_out_diag = ho_w13,
                    .act_rms = if (self.rcfg.dead_neuron_rms_thresh > 0.0) self.act_rms_w13 else null,
                    .dead_neuron_rms_thresh = self.rcfg.dead_neuron_rms_thresh,
                    .beam_width = self.rcfg.beam_width,
                    .damp = self.rcfg.damp,
                    .scale_iters = self.rcfg.scale_iters,
                    .scale_grid_init = false,
                    .trellis_batch_fn = self.rcfg.trellis_batch_fn,
                    .trellis_batch_ctx = self.rcfg.trellis_batch_ctx,
                    .allow_inner_threads = false,
                }, @intCast(2 * ii), @intCast(hh), w13_f) catch |err| return self.recordErr(err);
                self.enc_w13s[ei] = e13;
                const e2 = hi2_v7_quant.quantizeMatrixV7(a, .{
                    .cid = cid,
                    .rot_in = self.cfg.hi2_rot_in,
                    .rot_out = 128,
                    .k_out = 0,
                    .h_in_blocks = h_in_w2,
                    .h_out_diag = ho_w2,
                    .act_rms = arms_w2_opt,
                    .dead_neuron_rms_thresh = if (arms_w2_opt != null) self.rcfg.dead_neuron_rms_thresh else 0.0,
                    .beam_width = self.rcfg.beam_width,
                    .damp = self.rcfg.damp,
                    .scale_iters = self.rcfg.scale_iters,
                    .scale_grid_init = false,
                    .trellis_batch_fn = self.rcfg.trellis_batch_fn,
                    .trellis_batch_ctx = self.rcfg.trellis_batch_ctx,
                    .allow_inner_threads = false,
                }, @intCast(hh), @intCast(ii), w2_f) catch |err| return self.recordErr(err);
                self.enc_w2s[ei] = e2;
                const pw13 = q4_layer.QuantExpertProj.fromEncoded(a, &self.enc_w13s[ei].?) catch |err| return self.recordErr(err);
                const pw2 = q4_layer.QuantExpertProj.fromEncoded(a, &self.enc_w2s[ei].?) catch |err| {
                    var tmp = pw13;
                    tmp.deinit(a);
                    return self.recordErr(err);
                };
                self.pairs[ei] = .{ .w13 = pw13, .w2 = pw2 };
                self.pairs_done[ei] = true;
                const t2 = std.Io.Clock.Timestamp.now(self.io, .awake);
                _ = self.quant_ns.fetchAdd(@intCast(@max(0, t1.durationTo(t2).raw.nanoseconds)), .monotonic);

                const done = self.done_exp.fetchAdd(1, .monotonic) + 1;
                if (done % 64 == 0 or done == self.expert_cids.len) {
                    const dt_s = @as(f64, @floatFromInt(self.t_after_prefix.durationTo(t2).raw.nanoseconds)) * 1e-9;
                    std.debug.print("  [L{d:0>2}] experts {d}/{d} ({d:.1}s)\n", .{ self.layer_idx, done, self.expert_cids.len, dt_s });
                }
            }
        }
    };

    const exp_workers: usize = if (n_exp >= 16) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
    var exp_ctx = ExpCtx{
        .alloc = allocator,
        .io = io,
        .sr = sr,
        .gu_name = gu_name,
        .dn_name = dn_name,
        .cfg = cfg,
        .rcfg = rcfg,
        .pre_h_in_w13 = &pre_h_in_w13,
        .act_rms_w13 = act_rms_w13,
        .fisher = fisher,
        .expert_cids = expert_cids,
        .prefix_seqs = prefix_seqs,
        .n_train_seqs = n_train_seqs,
        .offsets = offsets,
        .counts = counts,
        .csr_seq = csr_seq,
        .csr_tok = csr_tok,
        .csr_rw = csr_rw,
        .seq_locks = exp_seq_locks,
        .enc_w13s = enc_w13s,
        .enc_w2s = enc_w2s,
        .pairs = pairs,
        .pairs_done = pairs_done,
        .h = h,
        .inter = inter,
        .rot_in = rot_in,
        .n_blk_w2 = n_blk_w2,
        .chunk_cap = chunk_cap,
        .layer_idx = layer_idx,
        .t_after_prefix = t_after_prefix,
    };
    if (exp_workers == 1) {
        exp_ctx.run();
    } else {
        const ethreads = try allocator.alloc(std.Thread, exp_workers);
        defer allocator.free(ethreads);
        var espawned: usize = 0;
        errdefer for (ethreads[0..espawned]) |th| th.join();
        for (0..exp_workers) |wi| {
            ethreads[wi] = try std.Thread.spawn(.{}, ExpCtx.run, .{&exp_ctx});
            espawned += 1;
        }
        for (ethreads) |th| th.join();
        espawned = 0;
    }
    if (exp_ctx.first_err) |e| return e;
    const t_after_exp = std.Io.Clock.Timestamp.now(io, .awake);
    const inv_nw = 1.0 / @as(f64, @floatFromInt(exp_workers));
    std.debug.print(
        "  [L{d:0>2}] experts breakdown: pre_fac={d:.2}s avg_hess={d:.1}s avg_quant={d:.1}s workers={d} dead_w13={d} dead_w2_tot={d} fisher={d}/{d}\n",
        .{
            layer_idx,
            prefac_s,
            @as(f64, @floatFromInt(exp_ctx.hess_ns.load(.monotonic))) * 1e-9 * inv_nw,
            @as(f64, @floatFromInt(exp_ctx.quant_ns.load(.monotonic))) * 1e-9 * inv_nw,
            exp_workers,
            pre_h_in_w13.n_dead_cols,
            exp_ctx.dead_w2_tot.load(.monotonic),
            exp_ctx.fisher_used.load(.monotonic),
            n_exp,
        },
    );

    // 4. FrozenPrefixCache QAD (`l2_reg=1e-2`, `eval_every=25`, byte-exact rollback)
    //    with fused multi-sequence microbatch & persistent workspace.
    const params = try q4_layer.buildExpertParams(allocator, pairs, rcfg.recipe);
    defer allocator.free(params);
    var qad_ws = q4_layer.QadWorkspace{};
    defer qad_ws.deinit(allocator);
    const Ctx = struct {
        alloc: Allocator,
        io: std.Io,
        layer_idx: usize,
        t_qad0: std.Io.Clock.Timestamp,
        ws: *q4_layer.QadWorkspace,
        pairs: []q4_layer.QuantExpertPair,
        seqs: []const q4_layer.FrozenPrefixSeq,
        rfs_a: f64,
        last_step_printed: usize = 0,

        fn evalLoss(ptr: ?*anyopaque, seq_index: usize) anyerror!f32 {
            const c: *@This() = @ptrCast(@alignCast(ptr.?));
            const one = [_]usize{seq_index};
            return @floatCast(try q4_layer.evalRoutedMoeMicrobatch(c.alloc, c.ws, c.pairs, c.seqs, &one, c.rfs_a, 1.0, false));
        }

        fn evalLossBatch(ptr: ?*anyopaque, seq_indices: []const usize) anyerror!f32 {
            const c: *@This() = @ptrCast(@alignCast(ptr.?));
            if (seq_indices.len == 0) return 0.0;
            const sum = try q4_layer.evalRoutedMoeMicrobatch(c.alloc, c.ws, c.pairs, c.seqs, seq_indices, c.rfs_a, 1.0, false);
            return @floatCast(sum / @as(f64, @floatFromInt(seq_indices.len)));
        }

        fn microbatch(ptr: ?*anyopaque, step: usize, _: usize, idxs: []const usize, loss_scale: f32) anyerror!f32 {
            const c: *@This() = @ptrCast(@alignCast(ptr.?));
            const sum = try q4_layer.evalRoutedMoeMicrobatch(c.alloc, c.ws, c.pairs, c.seqs, idxs, c.rfs_a, loss_scale, true);
            if ((step + 1) % 50 == 0 and step + 1 != c.last_step_printed) {
                c.last_step_printed = step + 1;
                const dt_s = @as(f64, @floatFromInt(c.t_qad0.durationTo(std.Io.Clock.Timestamp.now(c.io, .awake)).raw.nanoseconds)) * 1e-9;
                std.debug.print("  [L{d:0>2}] qad step {d} ({d:.1}s)\n", .{ c.layer_idx, step + 1, dt_s });
            }
            return @floatCast(sum);
        }
    };
    var lctx = Ctx{ .alloc = allocator, .io = io, .layer_idx = layer_idx, .t_qad0 = t_after_exp, .ws = &qad_ws, .pairs = pairs, .seqs = prefix_seqs, .rfs_a = rcfg.rfs_a };
    const report = try layerwise.runLayer(allocator, .{
        .layer_index = layer_idx,
        .steps = rcfg.steps,
        .batch = @min(rcfg.batch, n_seqs),
        .val = rcfg.eval_seqs,
        .target_bpw = rcfg.recipe.routedMeanTargetBpw(),
        .lr_norm = rcfg.recipe.defaultLrNorm(),
        .lr_lut = rcfg.recipe.defaultLrCb(),
        .l2_reg = rcfg.l2_reg,
        .eval_every = rcfg.eval_every,
    }, params, n_seqs, .{
        .ctx = @ptrCast(&lctx),
        .eval_mse = Ctx.evalLoss,
        .eval_mse_batch = Ctx.evalLossBatch,
        .microbatch = Ctx.microbatch,
    });
    const t_after_qad = std.Io.Clock.Timestamp.now(io, .awake);
    std.debug.print(
        "  [L{d:0>2}] qad done ({d:.1}s)\n",
        .{ layer_idx, @as(f64, @floatFromInt(t_after_exp.durationTo(t_after_qad).raw.nanoseconds)) * 1e-9 },
    );

    // 5. Patch trained row_scales in-place & export layer_{l:02}.safetensors
    //    (including frozen prefix weights so the output shard is self-contained).
    const copyPrefix = struct {
        fn go(alloc: Allocator, reader: *shards.SourceReader, fs: *std.ArrayList(sw.Field), obs: *std.ArrayList([]u8), osh: *std.ArrayList([]usize), name: []const u8) !void {
            const f = reader.getField(name) orelse return;
            const raw = try reader.readField(alloc, f);
            errdefer alloc.free(raw);
            const nm = try alloc.dupe(u8, name);
            errdefer alloc.free(nm);
            const shp = try alloc.dupe(usize, f.shape);
            errdefer alloc.free(shp);
            try obs.append(alloc, nm);
            try obs.append(alloc, raw);
            try osh.append(alloc, shp);
            try fs.append(alloc, .{ .name = nm, .dtype = f.dtype, .shape = shp, .data = raw });
        }
    }.go;
    const prefix_keys = [_][]const u8{
        "attn_hyper_connection.hc_norm.weight",
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.input_mix_weight_up.weight",
        "attn_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
        "mlp.gate.weight",
        "mlp.shared_expert_gate.weight",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
        "linear_attn.out_proj.weight",
        "linear_attn.in_proj_a.weight",
        "linear_attn.in_proj_b.weight",
        "linear_attn.conv1d.weight",
        "linear_attn.A_log",
        "linear_attn.dt_bias",
        "linear_attn.norm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.indexer.index_qk_proj.weight",
        "self_attn.indexer.k_layernorm.weight",
        "self_attn.indexer.q_layernorm.weight",
        "ple.key_proj.weight",
        "ple.value_proj.weight",
        "ple.norm_key.weight",
        "ple.norm_query.weight",
        "ple.norm_conv.weight",
        "ple.conv1d.weight",
        "ple.ple_embedding.layer_multipliers",
        "ple.ple_embedding.ngram_heads_offsets",
        "ple.ple_embedding.ngram_heads_vocab_sizes",
    };
    for (prefix_keys) |pk| {
        const full_k = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.{s}", .{ layer_idx, pk });
        if (q4_cfg.isPlain8DenseProjection(full_k)) continue;
        try copyPrefix(allocator, sr, &fields, &owned_bufs, &owned_shapes, full_k);
    }

    // Export the pre-quantized `hi2v7` `plain8` safe dense projections for this layer.
    try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj", .{layer_idx}), &p8_sh_gate);
    try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj", .{layer_idx}), &p8_sh_up);
    try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj", .{layer_idx}), &p8_sh_down);
    if (!is_qsa) {
        try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{layer_idx}), &p8_gdn_qkv.?);
        try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{layer_idx}), &p8_gdn_z.?);
        try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.out_proj", .{layer_idx}), &p8_gdn_out.?);
    } else {
        try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_proj", .{layer_idx}), &p8_qsa_q.?);
        try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_proj", .{layer_idx}), &p8_qsa_k.?);
        try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.v_proj", .{layer_idx}), &p8_qsa_v.?);
        try q4_model.appendPlain8FieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.o_proj", .{layer_idx}), &p8_qsa_o.?);
    }

    for (0..n_exp) |ei| {
        const ew13 = &enc_w13s[ei].?;
        const ew2 = &enc_w2s[ei].?;
        @memcpy(ew13.row_scale, pairs[ei].w13.row_scale);
        @memcpy(ew2.row_scale, pairs[ei].w2.row_scale);
        const p13 = try std.fmt.allocPrint(allocator, "L{d}.moe.e{d}.w13", .{ layer_idx, ei });
        defer allocator.free(p13);
        const p2 = try std.fmt.allocPrint(allocator, "L{d}.moe.e{d}.w2", .{ layer_idx, ei });
        defer allocator.free(p2);
        try q4_model.appendEncodedFieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, p13, ew13);
        try q4_model.appendEncodedFieldsV7(allocator, &fields, &owned_bufs, &owned_shapes, p2, ew2);
    }
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const out_shard = try std.fmt.allocPrint(allocator, "{s}/layer_{d:0>2}.safetensors", .{ out_dir, layer_idx });
    defer allocator.free(out_shard);
    try sw.write(allocator, io, out_shard, fields.items);
    const t_after_save = std.Io.Clock.Timestamp.now(io, .awake);
    std.debug.print(
        "  [L{d:0>2}] save done ({d:.1}s)\n",
        .{ layer_idx, @as(f64, @floatFromInt(t_after_qad.durationTo(t_after_save).raw.nanoseconds)) * 1e-9 },
    );

    // 6. Propagate student routed output onto base_s saved in next_store using
    //    expert-parallel batched CSR AMX forwardBatch (streams each expert once!).
    const r_all = try allocator.alloc(f32, n_seqs * t_len * h);
    defer allocator.free(r_all);
    @memset(r_all, 0.0);

    const seq_locks = try allocator.alloc(std.atomic.Value(u8), n_seqs);
    defer allocator.free(seq_locks);
    for (seq_locks) |*lk| lk.* = .init(0);

    const PropCtx = struct {
        alloc: Allocator,
        pairs: []const q4_layer.QuantExpertPair,
        prefix_seqs: []const q4_layer.FrozenPrefixSeq,
        offsets: []const usize,
        counts: []const usize,
        csr_seq: []const u32,
        csr_tok: []const u32,
        csr_rw: []const f32,
        r_all: []f32,
        seq_locks: []std.atomic.Value(u8),
        h: usize,
        inter: usize,
        t_len: usize,
        chunk_cap: usize,
        rfs_a: f64,
        next_exp: std.atomic.Value(usize) = .init(0),
        err_flag: std.atomic.Value(bool) = .init(false),
        first_err: ?anyerror = null,

        fn recordErr(self: *@This(), e: anyerror) void {
            if (!self.err_flag.swap(true, .acq_rel)) self.first_err = e;
        }

        fn run(self: *@This()) void {
            const a = self.alloc;
            const hh = self.h;
            const ii = self.inter;
            const cap = self.chunk_cap;
            const x_c = a.alloc(f32, cap * hh) catch |e| return self.recordErr(e);
            defer a.free(x_c);
            const gu_c = a.alloc(f32, cap * 2 * ii) catch |e| return self.recordErr(e);
            defer a.free(gu_c);
            const mid_c = a.alloc(f32, cap * ii) catch |e| return self.recordErr(e);
            defer a.free(mid_c);
            const ye_c = a.alloc(f32, cap * hh) catch |e| return self.recordErr(e);
            defer a.free(ye_c);

            while (true) {
                const ei = self.next_exp.fetchAdd(1, .monotonic);
                if (ei >= self.pairs.len or self.err_flag.load(.acquire)) break;
                const s0 = self.offsets[ei];
                const total_e = self.counts[ei];
                if (total_e == 0) continue;
                const ep = &self.pairs[ei];
                var off: usize = 0;
                while (off < total_e) {
                    const m = @min(cap, total_e - off);
                    for (0..m) |i| {
                        const si = self.csr_seq[s0 + off + i];
                        const t = self.csr_tok[s0 + off + i];
                        @memcpy(x_c[i * hh ..][0..hh], self.prefix_seqs[si].blk_in[t * hh ..][0..hh]);
                    }
                    ep.w13.forwardBatch(a, x_c[0 .. m * hh], m, gu_c[0 .. m * 2 * ii], null, null, self.rfs_a) catch |err| return self.recordErr(err);
                    for (0..m) |i| {
                        const g = gu_c[i * 2 * ii ..][0..ii];
                        const u = gu_c[i * 2 * ii + ii ..][0..ii];
                        const md = mid_c[i * ii ..][0..ii];
                        for (0..ii) |j| md[j] = q4_ops.siluF32(g[j]) * u[j];
                    }
                    ep.w2.forwardBatch(a, mid_c[0 .. m * ii], m, ye_c[0 .. m * hh], null, null, self.rfs_a) catch |err| return self.recordErr(err);
                    for (0..m) |i| {
                        const si = self.csr_seq[s0 + off + i];
                        const t = self.csr_tok[s0 + off + i];
                        const rw: f32 = self.csr_rw[s0 + off + i];
                        const dst = self.r_all[(si * self.t_len + t) * hh ..][0..hh];
                        const ye = ye_c[i * hh ..][0..hh];
                        while (self.seq_locks[si].swap(1, .acquire) != 0) std.atomic.spinLoopHint();
                        defer self.seq_locks[si].store(0, .release);
                        for (0..hh) |d| dst[d] += rw * ye[d];
                    }
                    off += m;
                }
            }
        }
    };

    var prop_ctx = PropCtx{
        .alloc = allocator,
        .pairs = pairs,
        .prefix_seqs = prefix_seqs,
        .offsets = offsets,
        .counts = counts,
        .csr_seq = csr_seq,
        .csr_tok = csr_tok,
        .csr_rw = csr_rw,
        .r_all = r_all,
        .seq_locks = seq_locks,
        .h = h,
        .inter = inter,
        .t_len = t_len,
        .chunk_cap = chunk_cap,
        .rfs_a = rcfg.rfs_a,
    };
    const prop_workers: usize = if (n_exp >= 16 and n_seqs >= 16) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
    if (prop_workers == 1) {
        prop_ctx.run();
    } else {
        const pthreads = try allocator.alloc(std.Thread, prop_workers);
        defer allocator.free(pthreads);
        var pspawned: usize = 0;
        errdefer for (pthreads[0..pspawned]) |th| th.join();
        for (0..prop_workers) |wi| {
            pthreads[wi] = try std.Thread.spawn(.{}, PropCtx.run, .{&prop_ctx});
            pspawned += 1;
        }
        for (pthreads) |th| th.join();
        pspawned = 0;
    }
    if (prop_ctx.first_err) |e| return e;
    const t_after_prop = std.Io.Clock.Timestamp.now(io, .awake);
    std.debug.print(
        "  [L{d:0>2}] prop done ({d:.1}s)\n",
        .{ layer_idx, @as(f64, @floatFromInt(t_after_save.durationTo(t_after_prop).raw.nanoseconds)) * 1e-9 },
    );
    for (0..n_seqs) |si| {
        try next_store.readSeqInto(si, s_buf);
        q4_ops.hcCombineInplace(s_buf, r_all[si * t_len * h ..][0 .. t_len * h], inj_alphas[si * t_len * hc ..][0 .. t_len * hc], t_len, h, hc);
        try next_store.writeSeq(si, s_buf);
    }
    const prefix_s = @as(f64, @floatFromInt(t_layer0.durationTo(t_after_prefix).raw.nanoseconds)) * 1e-9;
    const hessian_s = prefac_s + @as(f64, @floatFromInt(exp_ctx.hess_ns.load(.monotonic))) * 1e-9 * inv_nw;
    const viterbi_s = @as(f64, @floatFromInt(exp_ctx.quant_ns.load(.monotonic))) * 1e-9 * inv_nw;
    const qad_s = @as(f64, @floatFromInt(t_after_exp.durationTo(t_after_qad).raw.nanoseconds)) * 1e-9;
    const export_s = @as(f64, @floatFromInt(t_after_qad.durationTo(t_after_save).raw.nanoseconds)) * 1e-9;
    const prop_s = @as(f64, @floatFromInt(t_after_save.durationTo(t_after_prop).raw.nanoseconds)) * 1e-9;
    const total_s = @as(f64, @floatFromInt(t_layer0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) * 1e-9;
    std.debug.print(
        "  [L{d:0>2}] phases: prefix={d:.2}s hessian={d:.2}s viterbi={d:.2}s qad={d:.2}s export={d:.2}s prop={d:.2}s total={d:.2}s\n",
        .{ layer_idx, prefix_s, hessian_s, viterbi_s, qad_s, export_s, prop_s, total_s },
    );

    return .{
        .layer_idx = layer_idx,
        .base_val_mse = report.base_val_mse,
        .post_val_mse = report.post_val_mse,
        .accepted = report.accepted,
        .skipped_steps = report.skipped_steps,
        .mean_routed_bpw = sum_bpw / @as(f64, @floatFromInt(n_exp)),
        .n_plain8_experts = n_p8,
        .dead_w13_cols = pre_h_in_w13.n_dead_cols,
        .dead_w2_cols_tot = exp_ctx.dead_w2_tot.load(.monotonic),
        .fisher_experts_used = exp_ctx.fisher_used.load(.monotonic),
        .prefix_s = prefix_s,
        .hessian_s = hessian_s,
        .viterbi_s = viterbi_s,
        .qad_s = qad_s,
        .export_s = export_s,
        .prop_s = prop_s,
    };
}

/// Quantizes static `embed_tokens` and `ple.ngram` shards (`row_i8` + `row_scale f16`)
/// once into `out_dir/ple_static.safetensors` so `3.9` and `3.5 bpw` checkpoints share
/// the `~20.48 GB` static shard via APFS `cp -c` CoW clone without breaking CoW on
/// `--final-kl` updates to `head.safetensors`.
pub fn exportStaticPleAndHead(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    cfg: q4_cfg.Config,
    out_dir: []const u8,
) !void {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const ple_path = try std.fs.path.join(allocator, &.{ out_dir, "ple_static.safetensors" });
    defer allocator.free(ple_path);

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

    const pushRowI8 = struct {
        fn go(
            alloc: Allocator,
            fs: *std.ArrayList(sw.Field),
            obs: *std.ArrayList([]u8),
            osh: *std.ArrayList([]usize),
            reader: *shards.SourceReader,
            src_name: []const u8,
            dst_prefix: []const u8,
        ) !void {
            const f = reader.getField(src_name) orelse return;
            if (f.shape.len != 2) return error.InvalidTensorShape;
            const raw = try reader.readField(alloc, f);
            defer alloc.free(raw);
            const dec = try q4_model.decodeTensorToF32(alloc, f.dtype, raw);
            defer alloc.free(dec);
            const qres = try q4_model.quantizeRowsSymI8(alloc, dec, f.shape[0], f.shape[1]);
            defer alloc.free(qres.row_i8);
            defer alloc.free(qres.row_scale_f16);

            const n_i8 = try std.fmt.allocPrint(alloc, "{s}.row_i8", .{dst_prefix});
            try obs.append(alloc, n_i8);
            const d_i8 = try alloc.dupe(u8, std.mem.sliceAsBytes(qres.row_i8));
            try obs.append(alloc, d_i8);
            const s_i8 = try alloc.dupe(usize, &.{ f.shape[0], f.shape[1] });
            try osh.append(alloc, s_i8);
            try fs.append(alloc, .{ .name = n_i8, .dtype = "I8", .shape = s_i8, .data = d_i8 });

            const n_sc = try std.fmt.allocPrint(alloc, "{s}.row_scale", .{dst_prefix});
            try obs.append(alloc, n_sc);
            const d_sc = try alloc.dupe(u8, std.mem.sliceAsBytes(qres.row_scale_f16));
            try obs.append(alloc, d_sc);
            const s_sc = try alloc.dupe(usize, &.{f.shape[0]});
            try osh.append(alloc, s_sc);
            try fs.append(alloc, .{ .name = n_sc, .dtype = "F16", .shape = s_sc, .data = d_sc });
        }
    }.go;

    try pushRowI8(allocator, &fields, &owned, &owned_shapes, sr, "model.language_model.embed_tokens.weight", "embed");

    var kbuf: [256]u8 = undefined;
    for (0..cfg.num_hidden_layers) |l| {
        if (!cfg.isPleLayer(l)) continue;
        for (0..cfg.split_ngram_parts) |s| {
            const sn = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.ple_embedding.ngram_embedding.shard_{d}.weight", .{ l, s });
            const dp = try std.fmt.allocPrint(allocator, "L{d}.ple.ngram.s{d}", .{ l, s });
            defer allocator.free(dp);
            try pushRowI8(allocator, &fields, &owned, &owned_shapes, sr, sn, dp);
        }
    }
    if (fields.items.len > 0) try sw.write(allocator, io, ple_path, fields.items);
    try exportHeadShard(allocator, io, sr, out_dir, null, null, true);
}

/// Writes `head.safetensors` (`final_hc.{norm,down,up}` in BF16 + `lm_head`).
/// When `plain8_lm_head` is true (default for `qad-qwen4`), folds optional
/// `lm_head_row_scale` in f32 and exports `lm_head.hi2v7_{codes,row_scale,uniform_cid}`
/// (`cid=23`, `rot_in=128`, `rot_out=1`, `k_out=0`, `blk_k=0`); otherwise preserves
/// legacy BF16 `lm_head.weight`.
pub fn exportHeadShard(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    out_dir: []const u8,
    lm_head_row_scale: ?[]const f32,
    final_hc_norm_override: ?[]const f32,
    plain8_lm_head: bool,
) !void {
    const out_path = try std.fs.path.join(allocator, &.{ out_dir, "head.safetensors" });
    defer allocator.free(out_path);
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

    const finals = [_]struct { src: []const u8, dst: []const u8 }{
        .{ .src = "model.language_model.hyper_connection_mixer.hc_norm.weight", .dst = "final_hc.norm" },
        .{ .src = "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", .dst = "final_hc.down" },
        .{ .src = "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", .dst = "final_hc.up" },
    };
    for (finals) |pair| {
        const f = sr.getField(pair.src) orelse continue;
        const raw = try sr.readField(allocator, f);
        defer allocator.free(raw);
        const dn = try allocator.dupe(u8, pair.dst);
        try owned.append(allocator, dn);
        var dtype_out = f.dtype;
        const dd = if (std.mem.eql(u8, pair.dst, "final_hc.norm") and final_hc_norm_override != null) blk: {
            const nw = final_hc_norm_override.?;
            var n: usize = 1;
            for (f.shape) |d| n *= d;
            if (nw.len != n) return error.LengthMismatch;
            const buf = try allocator.alloc(u8, n * 2);
            for (0..n) |i| std.mem.writeInt(u16, buf[i * 2 ..][0..2], f32ToBf16(nw[i]), .little);
            dtype_out = "BF16";
            break :blk buf;
        } else try allocator.dupe(u8, raw);
        try owned.append(allocator, dd);
        const ds = try allocator.dupe(usize, f.shape);
        try owned_shapes.append(allocator, ds);
        try fields.append(allocator, .{ .name = dn, .dtype = dtype_out, .shape = ds, .data = dd });
    }
    if (sr.getField("lm_head.weight")) |lmf| {
        const raw = try sr.readField(allocator, lmf);
        defer allocator.free(raw);
        if (plain8_lm_head) {
            const rows = lmf.shape[0];
            const cols = lmf.shape[1];
            const dec = try q4_model.decodeTensorToF32(allocator, lmf.dtype, raw);
            defer allocator.free(dec);
            if (lm_head_row_scale) |rs| {
                if (rs.len != rows) return error.LengthMismatch;
                for (0..rows) |r| {
                    const sc: f64 = rs[r];
                    for (0..cols) |c| {
                        dec[r * cols + c] = @floatCast(@as(f64, dec[r * cols + c]) * sc);
                    }
                }
            }
            var p8 = try q4_model.quantizeDensePlain8V7(allocator, dec, @intCast(rows), @intCast(cols));
            defer p8.deinit(allocator);
            const names = [_][]const u8{ "lm_head.hi2v7_codes", "lm_head.hi2v7_row_scale", "lm_head.hi2v7_uniform_cid" };
            const dtypes = [_][]const u8{ "U32", "F32", "U8" };
            const meta_cid = [_]u8{q4_cfg.CID_PLAIN8};
            const raws = [_][]const u8{ std.mem.sliceAsBytes(p8.codes), std.mem.sliceAsBytes(p8.row_scale), &meta_cid };
            const lens = [_]usize{ p8.codes.len, p8.row_scale.len, 1 };
            for (0..3) |ki| {
                const dn = try allocator.dupe(u8, names[ki]);
                try owned.append(allocator, dn);
                const dd = try allocator.dupe(u8, raws[ki]);
                try owned.append(allocator, dd);
                const ds = try allocator.dupe(usize, &.{lens[ki]});
                try owned_shapes.append(allocator, ds);
                try fields.append(allocator, .{ .name = dn, .dtype = dtypes[ki], .shape = ds, .data = dd });
            }
        } else {
            const dn = try allocator.dupe(u8, "lm_head.weight");
            try owned.append(allocator, dn);
            var dtype_out = lmf.dtype;
            const dd = if (lm_head_row_scale) |rs| blk: {
                const rows = lmf.shape[0];
                const cols = lmf.shape[1];
                if (rs.len != rows) return error.LengthMismatch;
                const dec = try q4_model.decodeTensorToF32(allocator, lmf.dtype, raw);
                defer allocator.free(dec);
                const buf = try allocator.alloc(u8, rows * cols * 2);
                for (0..rows) |r| {
                    const sc: f64 = rs[r];
                    for (0..cols) |c| {
                        const idx = (r * cols + c) * 2;
                        std.mem.writeInt(u16, buf[idx..][0..2], f32ToBf16(@floatCast(@as(f64, dec[r * cols + c]) * sc)), .little);
                    }
                }
                dtype_out = "BF16";
                break :blk buf;
            } else try allocator.dupe(u8, raw);
            try owned.append(allocator, dd);
            const ds = try allocator.dupe(usize, lmf.shape);
            try owned_shapes.append(allocator, ds);
            try fields.append(allocator, .{ .name = dn, .dtype = dtype_out, .shape = ds, .data = dd });
        }
    }
    if (fields.items.len > 0) try sw.write(allocator, io, out_path, fields.items);
}

fn exportMatchingShard(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    out_dir: []const u8,
    shard_name: []const u8,
    comptime matchAndMapName: fn (Allocator, []const u8) anyerror!?[]u8,
) !bool {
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

    for (sr.names()) |src_name| {
        const dst_name = (try matchAndMapName(allocator, src_name)) orelse continue;
        var dst_owned = true;
        errdefer if (dst_owned) allocator.free(dst_name);
        try owned.append(allocator, dst_name);
        dst_owned = false;

        const f = sr.getField(src_name) orelse continue;
        const raw = try sr.readField(allocator, f);
        var raw_owned = true;
        errdefer if (raw_owned) allocator.free(raw);
        try owned.append(allocator, raw);
        raw_owned = false;

        const ds = try allocator.dupe(usize, f.shape);
        var ds_owned = true;
        errdefer if (ds_owned) allocator.free(ds);
        try owned_shapes.append(allocator, ds);
        ds_owned = false;

        try fields.append(allocator, .{ .name = dst_name, .dtype = f.dtype, .shape = ds, .data = raw });
    }
    if (fields.items.len == 0) return false;

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const out_path = try std.fs.path.join(allocator, &.{ out_dir, shard_name });
    defer allocator.free(out_path);
    try sw.write(allocator, io, out_path, fields.items);
    return true;
}

fn mapVisionTensorName(allocator: Allocator, src_name: []const u8) anyerror!?[]u8 {
    if (std.mem.startsWith(u8, src_name, "model.visual.")) {
        return try allocator.dupe(u8, src_name);
    }
    if (std.mem.startsWith(u8, src_name, "visual.")) {
        return try std.fmt.allocPrint(allocator, "model.{s}", .{src_name});
    }
    return null;
}

fn mapMtpTensorName(allocator: Allocator, src_name: []const u8) anyerror!?[]u8 {
    if (std.mem.startsWith(u8, src_name, "mtp.")) {
        return try allocator.dupe(u8, src_name);
    }
    return null;
}

/// Preserves BF16/F16/F32 vision tower tensors (`model.visual.*` / `visual.*`)
/// verbatim into `out_dir/vision.safetensors`, normalizing `visual.*` to `model.visual.*`.
pub fn exportVisionShard(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    out_dir: []const u8,
) !bool {
    return try exportMatchingShard(allocator, io, sr, out_dir, "vision.safetensors", mapVisionTensorName);
}

/// Preserves BF16/F16/F32 MTP/speculator tensors (`mtp.*`) verbatim into
/// `out_dir/mtp.safetensors`.
pub fn exportMtpShard(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    out_dir: []const u8,
) !bool {
    return try exportMatchingShard(allocator, io, sr, out_dir, "mtp.safetensors", mapMtpTensorName);
}

/// Writes `out_dir/config.json` derived from `src_cfg_bytes`, injecting HI2 v7.0
/// `quantization_config` metadata (`quant_method`, `format_version`, `recipe`,
/// `avg_layer_bpw`, `has_vision`, `has_mtp`).
pub fn writeQuantizedConfigJson(
    allocator: Allocator,
    io: std.Io,
    src_cfg_bytes: []const u8,
    out_dir: []const u8,
    recipe: q4_cfg.Recipe,
    avg_layer_bpw: f64,
    has_vision: bool,
    has_mtp: bool,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var parsed = try std.json.parseFromSlice(std.json.Value, arena, src_cfg_bytes, .{});
    if (parsed.value != .object) return error.InvalidQwen4Config;
    const root = &parsed.value.object;

    var qc_obj: std.json.ObjectMap = .empty;
    try qc_obj.put(arena, "quant_method", .{ .string = "hi2" });
    try qc_obj.put(arena, "format_version", .{ .string = "7.0" });
    try qc_obj.put(arena, "recipe", .{ .string = recipe.name() });
    try qc_obj.put(arena, "avg_layer_bpw", .{ .float = avg_layer_bpw });
    try qc_obj.put(arena, "dense_dtype", .{ .string = "hi2v7_plain8" });
    try qc_obj.put(arena, "lm_head_dtype", .{ .string = "hi2v7_plain8" });
    try qc_obj.put(arena, "vision_dtype", .{ .string = "bfloat16" });
    try qc_obj.put(arena, "mtp_dtype", .{ .string = "bfloat16" });
    try qc_obj.put(arena, "has_vision", .{ .bool = has_vision });
    try qc_obj.put(arena, "has_mtp", .{ .bool = has_mtp });
    try root.put(arena, "quantization_config", .{ .object = qc_obj });

    var out = std.Io.Writer.Allocating.init(arena);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };
    try jw.write(parsed.value);
    try out.writer.writeAll("\n");

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const out_path = try std.fs.path.join(allocator, &.{ out_dir, "config.json" });
    defer allocator.free(out_path);
    const f = try createFileFlex(io, out_path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, out.written());
}

/// Scans all `*.safetensors` shards in `out_dir` (header-only) and writes a
/// HuggingFace-compatible `model.safetensors.index.json` across every shard.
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
    try out.writer.writeAll("\n");

    const idx_path = try std.fs.path.join(allocator, &.{ out_dir, shards.INDEX_FILE_NAME });
    defer allocator.free(idx_path);
    const f = try createFileFlex(io, idx_path, .{ .truncate = true });
    defer f.close(io);
    try f.writeStreamingAll(io, out.written());
    return wm_entries.items.len;
}

fn copyOptionalMetadataFiles(allocator: Allocator, io: std.Io, src_dir: []const u8, dst_dir: []const u8) !void {
    const names = [_][]const u8{ "tokenizer.json", "tokenizer-compat/tokenizer.json", "tokenizer_config.json", "generation_config.json" };
    for (names) |nm| {
        const sp = try std.fs.path.join(allocator, &.{ src_dir, nm });
        defer allocator.free(sp);
        const dp = try std.fs.path.join(allocator, &.{ dst_dir, std.fs.path.basename(nm) });
        defer allocator.free(dp);
        q4_model.cloneStaticShard(allocator, io, sp, dp) catch {};
    }
}

/// Runs a streaming 40L BF16 teacher forward pass over `n_kl_seqs` from the train
/// pool (`[0, n_kl_seqs * seq_len)`) and returns collapsed post-`final_hc` hidden
/// states (`[n_kl_seqs * seq_len, hidden]`) for whole-network `--final-kl`.
fn captureTeacherFinalHidden(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    cfg: q4_cfg.Config,
    tokens: []const u32,
    n_kl_seqs: usize,
    seq_len: usize,
    scratch_dir: []const u8,
) ![]f32 {
    const h = cfg.hidden_size;
    const hc = cfg.hc_count;
    const hch = cfg.hcHidden();
    const r_hc = cfg.hc_lowrank;
    const inter = cfg.moe_intermediate_size;
    const n_exp = cfg.num_experts;
    const top_k = cfg.num_experts_per_tok;

    const sa_p = try std.fs.path.join(allocator, &.{ scratch_dir, "qwen4-teacher-a.bf16" });
    defer allocator.free(sa_p);
    const sb_p = try std.fs.path.join(allocator, &.{ scratch_dir, "qwen4-teacher-b.bf16" });
    defer allocator.free(sb_p);
    var sta = try Bf16CalibStore.initFile(allocator, io, sa_p, n_kl_seqs, seq_len, hch);
    defer sta.deinit();
    var stb = try Bf16CalibStore.initFile(allocator, io, sb_p, n_kl_seqs, seq_len, hch);
    defer stb.deinit();
    defer {
        std.Io.Dir.cwd().deleteFile(io, sa_p) catch {};
        std.Io.Dir.cwd().deleteFile(io, sb_p) catch {};
    }
    try populateInitialStreams(allocator, sr, cfg, tokens, n_kl_seqs, seq_len, &sta);

    var curr: *Bf16CalibStore = &sta;
    var next: *Bf16CalibStore = &stb;
    var kbuf: [256]u8 = undefined;
    const s_buf = try allocator.alloc(f32, seq_len * hch);
    defer allocator.free(s_buf);
    const attn_out = try allocator.alloc(f32, seq_len * h);
    defer allocator.free(attn_out);
    const rids = try allocator.alloc(u16, seq_len * top_k);
    defer allocator.free(rids);
    const rwts = try allocator.alloc(f32, seq_len * top_k);
    defer allocator.free(rwts);

    for (0..cfg.num_hidden_layers) |l| {
        const attn_hc_norm = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l}));
        defer allocator.free(attn_hc_norm);
        const attn_hc_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l}));
        defer allocator.free(attn_hc_down);
        const attn_hc_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l}));
        defer allocator.free(attn_hc_up);
        const attn_hc_inj = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l}));
        defer allocator.free(attn_hc_inj);
        const mlp_hc_norm = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l}));
        defer allocator.free(mlp_hc_norm);
        const mlp_hc_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l}));
        defer allocator.free(mlp_hc_down);
        const mlp_hc_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l}));
        defer allocator.free(mlp_hc_up);
        const mlp_hc_inj = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l}));
        defer allocator.free(mlp_hc_inj);
        const router_gate = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.gate.weight", .{l}));
        defer allocator.free(router_gate);
        const sh_gate_w = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}));
        defer allocator.free(sh_gate_w);
        const sh_gate = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj.weight", .{l}));
        defer allocator.free(sh_gate);
        const sh_up = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj.weight", .{l}));
        defer allocator.free(sh_up);
        const sh_down = try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj.weight", .{l}));
        defer allocator.free(sh_down);

        const is_qsa = cfg.isFullAttnLayer(l);
        const is_ple = cfg.isPleLayer(l);
        const gdn_qkv = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{l})) else null;
        defer if (gdn_qkv) |p| allocator.free(p);
        const gdn_z = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{l})) else null;
        defer if (gdn_z) |p| allocator.free(p);
        const gdn_out = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{l})) else null;
        defer if (gdn_out) |p| allocator.free(p);
        const gdn_a = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l})) else null;
        defer if (gdn_a) |p| allocator.free(p);
        const gdn_b = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l})) else null;
        defer if (gdn_b) |p| allocator.free(p);
        const gdn_conv = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l})) else null;
        defer if (gdn_conv) |p| allocator.free(p);
        const gdn_alog = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l})) else null;
        defer if (gdn_alog) |p| allocator.free(p);
        const gdn_dt = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l})) else null;
        defer if (gdn_dt) |p| allocator.free(p);
        const gdn_norm = if (!is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l})) else null;
        defer if (gdn_norm) |p| allocator.free(p);

        const qsa_q = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{l})) else null;
        defer if (qsa_q) |p| allocator.free(p);
        const qsa_k = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{l})) else null;
        defer if (qsa_k) |p| allocator.free(p);
        const qsa_v = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{l})) else null;
        defer if (qsa_v) |p| allocator.free(p);
        const qsa_o = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{l})) else null;
        defer if (qsa_o) |p| allocator.free(p);
        const qsa_qn = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{l})) else null;
        defer if (qsa_qn) |p| allocator.free(p);
        const qsa_kn = if (is_qsa) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{l})) else null;
        defer if (qsa_kn) |p| allocator.free(p);

        const ple_kp = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.key_proj.weight", .{l})) else null;
        defer if (ple_kp) |p| allocator.free(p);
        const ple_vp = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.value_proj.weight", .{l})) else null;
        defer if (ple_vp) |p| allocator.free(p);
        const ple_nk = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_key.weight", .{l})) else null;
        defer if (ple_nk) |p| allocator.free(p);
        const ple_nq = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_query.weight", .{l})) else null;
        defer if (ple_nq) |p| allocator.free(p);
        const ple_nc = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.norm_conv.weight", .{l})) else null;
        defer if (ple_nc) |p| allocator.free(p);
        const ple_cw = if (is_ple) try readF32Field(allocator, sr, try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.ple.conv1d.weight", .{l})) else null;
        defer if (ple_cw) |p| allocator.free(p);

        const gu_name = try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.experts.gate_up_proj", .{l});
        defer allocator.free(gu_name);
        const dn_name = try std.fmt.allocPrint(allocator, "model.language_model.layers.{d}.mlp.experts.down_proj", .{l});
        defer allocator.free(dn_name);

        const blk_ins = try allocator.alloc(f32, n_kl_seqs * seq_len * h);
        defer allocator.free(blk_ins);
        const all_rids = try allocator.alloc(u16, n_kl_seqs * seq_len * top_k);
        defer allocator.free(all_rids);
        const all_rwts = try allocator.alloc(f32, n_kl_seqs * seq_len * top_k);
        defer allocator.free(all_rwts);
        const mlp_injs = try allocator.alloc(f32, n_kl_seqs * seq_len * hc);
        defer allocator.free(mlp_injs);
        const r_sums = try allocator.alloc(f32, n_kl_seqs * seq_len * h);
        defer allocator.free(r_sums);
        @memset(r_sums, 0.0);

        for (0..n_kl_seqs) |si| {
            try curr.readSeqInto(si, s_buf);
            if (is_ple) {
                const ple_e = try gatherPleEmbeddingF32(allocator, sr, l, cfg, tokens[si * seq_len ..][0..seq_len]);
                defer allocator.free(ple_e);
                try q4_ops.pleForwardInplace(allocator, s_buf, ple_e, ple_kp.?, ple_vp.?, ple_nk.?, ple_nq.?, ple_nc.?, ple_cw.?, seq_len, h, hc, cfg.ple_embed_dim, cfg.ple_conv_kernel_size, cfg.ngram_size, cfg.rms_norm_eps);
            }
            var ahc = try q4_ops.hcSublayerIn(allocator, s_buf, attn_hc_norm, attn_hc_down, attn_hc_up, attn_hc_inj, seq_len, h, hc, r_hc, cfg.rms_norm_eps);
            defer ahc.deinit();
            if (!is_qsa) {
                const c_gdn = cfg.gdnConvDim();
                const vdim = cfg.gdnVDim();
                const qkv_b = try allocator.alloc(f32, seq_len * c_gdn);
                defer allocator.free(qkv_b);
                const z_b = try allocator.alloc(f32, seq_len * vdim);
                defer allocator.free(z_b);
                const a_b = try allocator.alloc(f32, seq_len * cfg.linear_num_value_heads);
                defer allocator.free(a_b);
                const b_b = try allocator.alloc(f32, seq_len * cfg.linear_num_value_heads);
                defer allocator.free(b_b);
                const gv_b = try allocator.alloc(f32, seq_len * vdim);
                defer allocator.free(gv_b);
                q4_ops.matmulNt(ahc.blk_in, gdn_qkv.?, qkv_b, seq_len, c_gdn, h);
                q4_ops.matmulNt(ahc.blk_in, gdn_z.?, z_b, seq_len, vdim, h);
                q4_ops.matmulNt(ahc.blk_in, gdn_a.?, a_b, seq_len, cfg.linear_num_value_heads, h);
                q4_ops.matmulNt(ahc.blk_in, gdn_b.?, b_b, seq_len, cfg.linear_num_value_heads, h);
                try q4_ops.gdnForward(allocator, qkv_b, z_b, a_b, b_b, gdn_conv.?, gdn_alog.?, gdn_dt.?, gdn_norm.?, gv_b, seq_len, cfg.linear_num_key_heads, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_conv_kernel_dim, cfg.output_gate_is_silu, cfg.rms_norm_eps);
                q4_ops.matmulNt(gv_b, gdn_out.?, attn_out, seq_len, h, vdim);
            } else {
                const qdim2 = cfg.num_attention_heads * 2 * cfg.head_dim;
                const kvdim = cfg.num_key_value_heads * cfg.head_dim;
                const q_b = try allocator.alloc(f32, seq_len * qdim2);
                defer allocator.free(q_b);
                const k_b = try allocator.alloc(f32, seq_len * kvdim);
                defer allocator.free(k_b);
                const v_b = try allocator.alloc(f32, seq_len * kvdim);
                defer allocator.free(v_b);
                const ao_b = try allocator.alloc(f32, seq_len * cfg.num_attention_heads * cfg.head_dim);
                defer allocator.free(ao_b);
                q4_ops.matmulNt(ahc.blk_in, qsa_q.?, q_b, seq_len, qdim2, h);
                q4_ops.matmulNt(ahc.blk_in, qsa_k.?, k_b, seq_len, kvdim, h);
                q4_ops.matmulNt(ahc.blk_in, qsa_v.?, v_b, seq_len, kvdim, h);
                try q4_ops.qsaAttnForward(allocator, q_b, k_b, v_b, qsa_qn.?, qsa_kn.?, ao_b, seq_len, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rotary_dim, cfg.rope_theta, cfg.rms_norm_eps);
                q4_ops.matmulNt(ao_b, qsa_o.?, attn_out, seq_len, h, cfg.num_attention_heads * cfg.head_dim);
            }
            q4_ops.hcCombineInplace(s_buf, attn_out, ahc.inj_alpha, seq_len, h, hc);
            var mhc = try q4_ops.hcSublayerIn(allocator, s_buf, mlp_hc_norm, mlp_hc_down, mlp_hc_up, mlp_hc_inj, seq_len, h, hc, r_hc, cfg.rms_norm_eps);
            defer mhc.deinit();

            const sh_inter = cfg.shared_expert_intermediate_size;
            const sh_g = try allocator.alloc(f32, seq_len * sh_inter);
            defer allocator.free(sh_g);
            const sh_u = try allocator.alloc(f32, seq_len * sh_inter);
            defer allocator.free(sh_u);
            const sh_o = try allocator.alloc(f32, seq_len * h);
            defer allocator.free(sh_o);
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
            q4_ops.hcCombineInplace(s_buf, sh_o, mhc.inj_alpha, seq_len, h, hc);
            try next.writeSeq(si, s_buf);
            try q4_ops.routerTopkForward(allocator, mhc.blk_in, router_gate, rids, rwts, seq_len, h, n_exp, top_k, cfg.norm_topk_prob);
            @memcpy(blk_ins[si * seq_len * h ..][0 .. seq_len * h], mhc.blk_in);
            @memcpy(all_rids[si * seq_len * top_k ..][0 .. seq_len * top_k], rids);
            @memcpy(all_rwts[si * seq_len * top_k ..][0 .. seq_len * top_k], rwts);
            @memcpy(mlp_injs[si * seq_len * hc ..][0 .. seq_len * hc], mhc.inj_alpha);
        }

        // Stream each BF16 expert once across all kl tokens using CSR routing.
        const counts = try allocator.alloc(usize, n_exp);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (all_rids) |eid| counts[eid] += 1;
        const offsets = try allocator.alloc(usize, n_exp + 1);
        defer allocator.free(offsets);
        offsets[0] = 0;
        for (0..n_exp) |ei| offsets[ei + 1] = offsets[ei] + counts[ei];
        const total_pairs = n_kl_seqs * seq_len * top_k;
        const csr_tok = try allocator.alloc(u32, total_pairs);
        defer allocator.free(csr_tok);
        const csr_rw = try allocator.alloc(f32, total_pairs);
        defer allocator.free(csr_rw);
        const cursors = try allocator.alloc(usize, n_exp);
        defer allocator.free(cursors);
        @memcpy(cursors, offsets[0..n_exp]);
        for (0..n_kl_seqs * seq_len) |gt| {
            for (0..top_k) |kk| {
                const p = gt * top_k + kk;
                const ei = all_rids[p];
                const dst = cursors[ei];
                cursors[ei] = dst + 1;
                csr_tok[dst] = @intCast(gt);
                csr_rw[dst] = all_rwts[p];
            }
        }
        var max_cnt: usize = 0;
        for (counts) |c| max_cnt = @max(max_cnt, c);
        if (max_cnt > 0) {
            const x_e = try allocator.alloc(f32, max_cnt * h);
            defer allocator.free(x_e);
            const gu_e = try allocator.alloc(f32, max_cnt * 2 * inter);
            defer allocator.free(gu_e);
            const mid_e = try allocator.alloc(f32, max_cnt * inter);
            defer allocator.free(mid_e);
            const y_e = try allocator.alloc(f32, max_cnt * h);
            defer allocator.free(y_e);
            for (0..n_exp) |ei| {
                const m = counts[ei];
                if (m == 0) continue;
                const w13_f = try readStackedExpertF32(allocator, sr, gu_name, ei, 2 * inter, h);
                defer allocator.free(w13_f);
                const w2_f = try readStackedExpertF32(allocator, sr, dn_name, ei, h, inter);
                defer allocator.free(w2_f);
                const s0 = offsets[ei];
                for (0..m) |i| @memcpy(x_e[i * h ..][0..h], blk_ins[csr_tok[s0 + i] * h ..][0..h]);
                q4_ops.matmulNt(x_e[0 .. m * h], w13_f, gu_e[0 .. m * 2 * inter], m, 2 * inter, h);
                for (0..m) |i| {
                    const g = gu_e[i * 2 * inter ..][0..inter];
                    const u = gu_e[i * 2 * inter + inter ..][0..inter];
                    const md = mid_e[i * inter ..][0..inter];
                    for (0..inter) |j| md[j] = @floatCast(q4_ops.siluF64(g[j]) * @as(f64, u[j]));
                }
                q4_ops.matmulNt(mid_e[0 .. m * inter], w2_f, y_e[0 .. m * h], m, h, inter);
                for (0..m) |i| {
                    const gt = csr_tok[s0 + i];
                    const rw: f64 = csr_rw[s0 + i];
                    const dst = r_sums[gt * h ..][0..h];
                    const src = y_e[i * h ..][0..h];
                    for (0..h) |d| dst[d] = @floatCast(@as(f64, dst[d]) + rw * @as(f64, src[d]));
                }
            }
        }
        for (0..n_kl_seqs) |si| {
            try next.readSeqInto(si, s_buf);
            q4_ops.hcCombineInplace(s_buf, r_sums[si * seq_len * h ..][0 .. seq_len * h], mlp_injs[si * seq_len * hc ..][0 .. seq_len * hc], seq_len, h, hc);
            try next.writeSeq(si, s_buf);
        }
        const tmp = curr;
        curr = next;
        next = tmp;
    }

    const final_norm = try readF32Field(allocator, sr, "model.language_model.hyper_connection_mixer.hc_norm.weight");
    defer allocator.free(final_norm);
    const final_down = try readF32Field(allocator, sr, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
    defer allocator.free(final_down);
    const final_up = try readF32Field(allocator, sr, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
    defer allocator.free(final_up);
    const out_x = try allocator.alloc(f32, n_kl_seqs * seq_len * h);
    errdefer allocator.free(out_x);
    for (0..n_kl_seqs) |si| {
        try curr.readSeqInto(si, s_buf);
        var fhc = try q4_ops.hcSublayerIn(allocator, s_buf, final_norm, final_down, final_up, null, seq_len, h, hc, r_hc, cfg.rms_norm_eps);
        defer fhc.deinit();
        @memcpy(out_x[si * seq_len * h ..][0 .. seq_len * h], fhc.blk_in);
    }
    return out_x;
}

/// Executes the full streaming Qwen4-35B-A3B HI2 v7 PTQ + `FrozenPrefixCache`
/// QAD pipeline over real 15-domain corpus windows and emits `qad.json`.
pub fn runFullQwen4Pipeline(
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
    share_static_from: ?[]const u8,
    report_path_opt: ?[]const u8,
) !void {
    const cfg_path = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
    defer allocator.free(cfg_path);
    const cf = try openFileFlex(io, cfg_path, .{});
    defer cf.close(io);
    var cfr = cf.reader(io, &.{});
    const cfg_bytes = try cfr.interface.allocRemaining(allocator, .limited(16 * 1024 * 1024));
    defer allocator.free(cfg_bytes);
    const cfg = try q4_cfg.parseConfigJson(allocator, cfg_bytes);
    try cfg.enforceQsaIndexerBudget(seq_len);

    var tok = try tok_mod.BpeTokenizer.loadAutoFromDirIo(allocator, io, model_dir);
    defer tok.deinit();

    var splits = try loadRealDomainSplits(allocator, io, corpus_path, manifest_sha, &tok, n_train, n_eval, seq_len);
    defer splits.deinit();

    var sr = try shards.SourceReader.open(allocator, io, model_dir, .{});
    defer sr.deinit();

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const ple_dst = try std.fs.path.join(allocator, &.{ out_dir, "ple_static.safetensors" });
    defer allocator.free(ple_dst);
    if (share_static_from) |src_dir| {
        const ple_src = try std.fs.path.join(allocator, &.{ src_dir, "ple_static.safetensors" });
        defer allocator.free(ple_src);
        try q4_model.cloneStaticShard(allocator, io, ple_src, ple_dst);
        try exportHeadShard(allocator, io, &sr, out_dir, null, null, true);
    } else {
        try exportStaticPleAndHead(allocator, io, &sr, cfg, out_dir);
    }
    const has_vision = try exportVisionShard(allocator, io, &sr, out_dir);
    const has_mtp = try exportMtpShard(allocator, io, &sr, out_dir);
    if (has_vision or has_mtp) {
        std.debug.print("qad-qwen4: preserved companion shards vision={} mtp={}\n", .{ has_vision, has_mtp });
    }
    try copyOptionalMetadataFiles(allocator, io, model_dir, out_dir);

    // Optional Full-KFC all-layer reverse-mode centered softmax KL Fisher (`L-1 -> 0`)
    // computed once upfront on stratified real tokens across all 15 domains (`0 B` runtime).
    var fisher_opt: ?Qwen4AllLayerFisher = null;
    defer if (fisher_opt) |*fo| fo.deinit();
    if (rcfg.fisher_seqs > 0 and rcfg.fisher_seq_len >= 2 and rcfg.fisher_draws > 0) {
        const fs = try sampleStratifiedSeqIndices(allocator, &splits.per_cat_train_tokens, seq_len, rcfg.fisher_seqs);
        defer allocator.free(fs.indices);
        const ft_len = @min(seq_len, rcfg.fisher_seq_len);
        const f_tokens = try allocator.alloc(u32, fs.indices.len * ft_len);
        defer allocator.free(f_tokens);
        for (fs.indices, 0..) |si, idx| {
            @memcpy(f_tokens[idx * ft_len ..][0..ft_len], splits.train_tokens[si * seq_len ..][0..ft_len]);
        }
        std.debug.print(
            "qad-qwen4: computing Full-KFC reverse-mode KL Fisher (L{d}->{d}) on {d}x{d}={d} stratified tok ({d} domains, draws={d})...\n",
            .{ cfg.num_hidden_layers - 1, 0, fs.indices.len, ft_len, f_tokens.len, fs.domains_covered, rcfg.fisher_draws },
        );
        fisher_opt = try computeQwen4AllLayerFisher(allocator, io, &sr, cfg, f_tokens, fs.indices.len, ft_len, rcfg.fisher_draws);
    }

    const total_seqs = n_train + n_eval;
    const all_tokens = try allocator.alloc(u32, total_seqs * seq_len);
    defer allocator.free(all_tokens);
    @memcpy(all_tokens[0 .. n_train * seq_len], splits.train_tokens);
    @memcpy(all_tokens[n_train * seq_len ..], splits.eval_tokens);

    const sa_path = try std.fs.path.join(allocator, &.{ scratch_dir, "qwen4-calib-a.bf16" });
    defer allocator.free(sa_path);
    const sb_path = try std.fs.path.join(allocator, &.{ scratch_dir, "qwen4-calib-b.bf16" });
    defer allocator.free(sb_path);
    var store_a = try Bf16CalibStore.initFile(allocator, io, sa_path, total_seqs, seq_len, cfg.hcHidden());
    defer store_a.deinit();
    var store_b = try Bf16CalibStore.initFile(allocator, io, sb_path, total_seqs, seq_len, cfg.hcHidden());
    defer store_b.deinit();
    defer {
        std.Io.Dir.cwd().deleteFile(io, sa_path) catch {};
        std.Io.Dir.cwd().deleteFile(io, sb_path) catch {};
    }

    try populateInitialStreams(allocator, &sr, cfg, all_tokens, total_seqs, seq_len, &store_a);
    const summaries = try allocator.alloc(LayerQadSummary, cfg.num_hidden_layers);
    defer allocator.free(summaries);

    var curr_ptr: *Bf16CalibStore = &store_a;
    var next_ptr: *Bf16CalibStore = &store_b;
    for (0..cfg.num_hidden_layers) |l| {
        summaries[l] = try processLayerStreaming(
            allocator,
            io,
            &sr,
            cfg,
            l,
            all_tokens,
            curr_ptr,
            next_ptr,
            out_dir,
            rcfg,
            if (fisher_opt) |*fo| fo else null,
        );
        std.debug.print(
            "qad-qwen4: L{d:0>2}/{d} bpw={d:.3} plain8={d} base_val={e:.4} post_val={e:.4} accepted={} skipped={d}\n",
            .{ l + 1, cfg.num_hidden_layers, summaries[l].mean_routed_bpw, summaries[l].n_plain8_experts, summaries[l].base_val_mse, summaries[l].post_val_mse, summaries[l].accepted, summaries[l].skipped_steps },
        );
        const tmp = curr_ptr;
        curr_ptr = next_ptr;
        next_ptr = tmp;
    }

    var final_kl_res: ?q4_model.FinalHeadKlResult = null;
    if (rcfg.final_kl) {
        if (!rcfg.final_kl_warned) qad_eval.warnFinalKlOptIn("--final-kl");
        const kl_n = @min(n_train, rcfg.kl_seqs);
        if (kl_n >= 1) {
            const ks = try sampleStratifiedSeqIndices(allocator, &splits.per_cat_train_tokens, seq_len, kl_n);
            defer allocator.free(ks.indices);
            const kl_tokens = try allocator.alloc(u32, ks.indices.len * seq_len);
            defer allocator.free(kl_tokens);
            for (ks.indices, 0..) |si, idx| {
                @memcpy(kl_tokens[idx * seq_len ..][0..seq_len], splits.train_tokens[si * seq_len ..][0..seq_len]);
            }
            std.debug.print(
                "qad-qwen4: running stratified val-gated --final-kl (final_hc.norm + lm_head.row_scale) on {d}x{d}={d} tok ({d} domains)...\n",
                .{ ks.indices.len, seq_len, ks.indices.len * seq_len, ks.domains_covered },
            );
            const teacher_x = try captureTeacherFinalHidden(allocator, io, &sr, cfg, kl_tokens, ks.indices.len, seq_len, scratch_dir);
            defer allocator.free(teacher_x);

            const final_norm = try readF32Field(allocator, &sr, "model.language_model.hyper_connection_mixer.hc_norm.weight");
            defer allocator.free(final_norm);
            const final_down = try readF32Field(allocator, &sr, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
            defer allocator.free(final_down);
            const final_up = try readF32Field(allocator, &sr, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
            defer allocator.free(final_up);
            const hch = cfg.hcHidden();
            const student_s = try allocator.alloc(f32, ks.indices.len * seq_len * hch);
            defer allocator.free(student_s);
            const student_x = try allocator.alloc(f32, ks.indices.len * seq_len * cfg.hidden_size);
            defer allocator.free(student_x);
            for (ks.indices, 0..) |si, idx| {
                const s_dst = student_s[idx * seq_len * hch ..][0 .. seq_len * hch];
                try curr_ptr.readSeqInto(si, s_dst);
                var fhc = try q4_ops.hcSublayerIn(allocator, s_dst, final_norm, final_down, final_up, null, seq_len, cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank, cfg.rms_norm_eps);
                defer fhc.deinit();
                @memcpy(student_x[idx * seq_len * cfg.hidden_size ..][0 .. seq_len * cfg.hidden_size], fhc.blk_in);
            }

            if (sr.getField("lm_head.weight")) |lmf| {
                const lm_f32 = try readF32Field(allocator, &sr, "lm_head.weight");
                defer allocator.free(lm_f32);
                const rs = try allocator.alloc(f32, lmf.shape[0]);
                defer allocator.free(rs);
                @memset(rs, 1.0);
                const res = try q4_model.calibrateFinalHeadKlChunked(
                    allocator,
                    lm_f32,
                    rs,
                    student_x,
                    teacher_x,
                    ks.indices.len * seq_len,
                    lmf.shape[0],
                    lmf.shape[1],
                    .{
                        .final_hc = .{
                            .student_s = student_s,
                            .norm_w = final_norm,
                            .w_down = final_down,
                            .w_up = final_up,
                            .hc_count = cfg.hc_count,
                            .r_hc = cfg.hc_lowrank,
                            .eps = cfg.rms_norm_eps,
                        },
                    },
                );
                final_kl_res = res;
                if (res.applied) try exportHeadShard(allocator, io, &sr, out_dir, rs, final_norm, true);
                std.debug.print(
                    "qad-qwen4: final-kl init_val={d:.5} best_val={d:.5} best_step={d} applied={}\n",
                    .{ res.init_val_kl, res.best_val_kl, res.best_step, res.applied },
                );
            }
        }
    }

    var bpw_sum: f64 = 0.0;
    for (summaries) |sm| bpw_sum += sm.mean_routed_bpw;
    const avg_layer_bpw: f64 = if (summaries.len > 0) bpw_sum / @as(f64, @floatFromInt(summaries.len)) else 0.0;

    try writeQuantizedConfigJson(allocator, io, cfg_bytes, out_dir, rcfg.recipe, avg_layer_bpw, has_vision, has_mtp);
    const indexed_tensors = try writeSafetensorsIndex(allocator, io, out_dir);
    std.debug.print("qad-qwen4: wrote config.json (hi2 v7.0, avg_layer_bpw={d:.4}, has_vision={}, has_mtp={}) and {s} ({d} tensors)\n", .{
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
        "{{\"schema\":\"qad_qwen4_run_v1\",\"recipe\":\"{s}\",\"layers\":{d},\"avg_layer_bpw\":{d:.4},\"has_vision\":{},\"has_mtp\":{},\"steps\":{d},\"batch\":{d},\"seq_len\":{d},\"rfs_a\":{d:.3},\"l2_reg\":{e:.3},\"eval_every\":{d},\"final_kl_enabled\":{},\"provenance\":",
        .{ rcfg.recipe.name(), cfg.num_hidden_layers, avg_layer_bpw, has_vision, has_mtp, rcfg.steps, rcfg.batch, seq_len, rcfg.rfs_a, rcfg.l2_reg, rcfg.eval_every, rcfg.final_kl },
    );
    try calib_m.writeProvenanceJson(w, &splits.provenance, &splits.per_cat_train_tokens, &splits.per_cat_eval_tokens);
    if (final_kl_res) |fkl| {
        try w.print(
            ",\"final_kl\":{{\"init_tr_kl\":{d:.6},\"final_tr_kl\":{d:.6},\"init_val_kl\":{d:.6},\"best_val_kl\":{d:.6},\"best_step\":{d},\"steps_run\":{d},\"applied\":{}}}",
            .{ fkl.init_tr_kl, fkl.final_tr_kl, fkl.init_val_kl, fkl.best_val_kl, fkl.best_step, fkl.steps_run, fkl.applied },
        );
    }
    try w.writeAll(",\"layer_reports\":[");
    for (summaries, 0..) |sm, idx| {
        if (idx > 0) try w.writeAll(",");
        try w.print(
            "{{\"layer\":{d},\"bpw\":{d:.4},\"plain8\":{d},\"base_val_mse\":{e:.6},\"post_val_mse\":{e:.6},\"accepted\":{},\"skipped_steps\":{d},\"dead_w13\":{d},\"dead_w2_tot\":{d},\"fisher_used\":{d}}}",
            .{ sm.layer_idx, sm.mean_routed_bpw, sm.n_plain8_experts, sm.base_val_mse, sm.post_val_mse, sm.accepted, sm.skipped_steps, sm.dead_w13_cols, sm.dead_w2_cols_tot, sm.fisher_experts_used },
        );
    }
    try w.writeAll("]}\n");
    const rf = try createFileFlex(io, rpath, .{ .truncate = true });
    defer rf.close(io);
    try rf.writeStreamingAll(io, jbuf.written());
}

test "qad_qwen4_engine Bf16CalibStore round-trip and PLE hash parity (unit math only)" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const p = try std.fs.path.join(alloc, &.{ root, "store.bf16" });
    defer alloc.free(p);

    var st = try Bf16CalibStore.initFile(alloc, io, p, 2, 4, 8);
    defer st.deinit();
    var src: [32]f32 = undefined;
    var dst: [32]f32 = undefined;
    for (&src, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.25 - 3.0;
    try st.writeSeq(1, &src);
    try st.readSeqInto(1, &dst);
    for (src, dst) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-2);

    // Verify PLE n-gram hash EOS reset matches src/model/qwen4/ngram.zig.
    const toks = [_]u32{ 11, 22, 248_044, 44 };
    const mults = [_]i64{ 3, 5, 7 };
    const vszs = [_]i64{ 17, 19, 23, 29 };
    const offs = [_]i64{ 0, 17, 36, 59 };
    var rids: [4 * 4]u64 = undefined;
    try computePleRowIds(&toks, 248_044, 3, 2, &mults, &vszs, &offs, &rids);
    for (0..4) |t| {
        for (0..4) |g| {
            try std.testing.expect(rids[t * 4 + g] >= @as(u64, @intCast(offs[g])));
            try std.testing.expect(rids[t * 4 + g] < @as(u64, @intCast(offs[g] + vszs[g])));
        }
    }

    // Verify 15-domain round-robin stratification covers all 15 domains (not English-only).
    const per_cat = [_]usize{ 114688, 157696, 53248, 53248, 53248, 30720, 104448, 104448, 63488, 104448, 53248, 43008, 40960, 40960, 30720 };
    const st_res = try sampleStratifiedSeqIndices(alloc, &per_cat, 2048, 32);
    defer alloc.free(st_res.indices);
    try std.testing.expectEqual(@as(usize, 32), st_res.indices.len);
    try std.testing.expectEqual(@as(usize, 15), st_res.domains_covered);
    for (st_res.indices, 0..) |a, i| {
        for (st_res.indices[i + 1 ..]) |b| try std.testing.expect(a != b);
    }

    // Verify QSA indexer budget guard accepts <= budget and fails closed above budget.
    const cfg_d = q4_cfg.Config{};
    try cfg_d.enforceQsaIndexerBudget(cfg_d.indexer_budget);
    try std.testing.expectError(error.SeqLenExceedsIndexerBudget, cfg_d.enforceQsaIndexerBudget(cfg_d.indexer_budget + 1));
}

test "qad_qwen4_engine preserves vision and MTP shards, emits HI2 v7.0 quantization_config, and writes shard index" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const src_dir = try std.fs.path.join(alloc, &.{ root, "src" });
    defer alloc.free(src_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "out" });
    defer alloc.free(out_dir);
    try std.Io.Dir.cwd().createDirPath(io, src_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    const bf16_vis_a = [_]u16{ 0x3F80, 0x4000, 0xC000, 0x3E80 };
    const bf16_vis_b = [_]u16{ 0x3F00, 0x4040 };
    const bf16_mtp = [_]u16{ 0x3D80, 0x3E00, 0x3F80, 0xBF80 };
    const bf16_lm = [_]u16{ 0x3F80, 0x3F80 };
    const src_fields = [_]sw.Field{
        .{ .name = "model.visual.patch_embed.proj.weight", .dtype = "BF16", .shape = &.{ 2, 2 }, .data = std.mem.sliceAsBytes(&bf16_vis_a) },
        .{ .name = "visual.patch_embed.proj.bias", .dtype = "BF16", .shape = &.{2}, .data = std.mem.sliceAsBytes(&bf16_vis_b) },
        .{ .name = "mtp.fc_embedding.weight", .dtype = "BF16", .shape = &.{ 2, 2 }, .data = std.mem.sliceAsBytes(&bf16_mtp) },
        .{ .name = "lm_head.weight", .dtype = "BF16", .shape = &.{ 1, 2 }, .data = std.mem.sliceAsBytes(&bf16_lm) },
    };
    const src_model_path = try std.fs.path.join(alloc, &.{ src_dir, "model.safetensors" });
    defer alloc.free(src_model_path);
    try sw.write(alloc, io, src_model_path, &src_fields);

    var sr = try shards.SourceReader.open(alloc, io, src_dir, .{});
    defer sr.deinit();

    const has_vision = try exportVisionShard(alloc, io, &sr, out_dir);
    const has_mtp = try exportMtpShard(alloc, io, &sr, out_dir);
    try std.testing.expect(has_vision);
    try std.testing.expect(has_mtp);
    try exportHeadShard(alloc, io, &sr, out_dir, null, null, false);

    // Emit a synthetic layer shard alongside companion shards to verify full indexing.
    const layer_bytes = [_]u8{ 1, 2, 3, 4 };
    const layer_fields = [_]sw.Field{
        .{ .name = "L0.moe.e0.w13.hi2v7_codes", .dtype = "U32", .shape = &.{1}, .data = &layer_bytes },
    };
    const layer_path = try std.fs.path.join(alloc, &.{ out_dir, "layer_00.safetensors" });
    defer alloc.free(layer_path);
    try sw.write(alloc, io, layer_path, &layer_fields);

    // Verify BF16 payload preservation and visual.* -> model.visual.* normalization.
    const vis_path = try std.fs.path.join(alloc, &.{ out_dir, "vision.safetensors" });
    defer alloc.free(vis_path);
    var vis_sr = try shards.SourceReader.open(alloc, io, vis_path, .{});
    defer vis_sr.deinit();
    try std.testing.expectEqual(@as(usize, 2), vis_sr.count());
    const got_vis_a = try vis_sr.readByName(alloc, "model.visual.patch_embed.proj.weight");
    defer alloc.free(got_vis_a);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&bf16_vis_a), got_vis_a);
    try std.testing.expectEqualStrings("BF16", vis_sr.getField("model.visual.patch_embed.proj.weight").?.dtype);
    const got_vis_b = try vis_sr.readByName(alloc, "model.visual.patch_embed.proj.bias");
    defer alloc.free(got_vis_b);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&bf16_vis_b), got_vis_b);

    const mtp_path = try std.fs.path.join(alloc, &.{ out_dir, "mtp.safetensors" });
    defer alloc.free(mtp_path);
    var mtp_sr = try shards.SourceReader.open(alloc, io, mtp_path, .{});
    defer mtp_sr.deinit();
    try std.testing.expectEqual(@as(usize, 1), mtp_sr.count());
    const got_mtp = try mtp_sr.readByName(alloc, "mtp.fc_embedding.weight");
    defer alloc.free(got_mtp);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&bf16_mtp), got_mtp);

    // Verify config.json emits HI2 v7.0 quantization_config fields.
    const base_cfg = "{\"architectures\":[\"Qwen4ExpForConditionalGeneration\"],\"model_type\":\"qwen4_exp\",\"hidden_size\":128}";
    try writeQuantizedConfigJson(alloc, io, base_cfg, out_dir, .bpw_390, 3.6875, has_vision, has_mtp);
    const out_cfg_path = try std.fs.path.join(alloc, &.{ out_dir, "config.json" });
    defer alloc.free(out_cfg_path);
    const cfg_file = try openFileFlex(io, out_cfg_path, .{});
    defer cfg_file.close(io);
    var cfg_fr = cfg_file.reader(io, &.{});
    const out_cfg_bytes = try cfg_fr.interface.allocRemaining(alloc, .limited(1024 * 1024));
    defer alloc.free(out_cfg_bytes);
    var parsed_cfg = try std.json.parseFromSlice(std.json.Value, alloc, out_cfg_bytes, .{});
    defer parsed_cfg.deinit();
    const qc = parsed_cfg.value.object.get("quantization_config").?.object;
    try std.testing.expectEqualStrings("hi2", qc.get("quant_method").?.string);
    try std.testing.expectEqualStrings("7.0", qc.get("format_version").?.string);
    try std.testing.expectEqualStrings("3.9bpw", qc.get("recipe").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 3.6875), qc.get("avg_layer_bpw").?.float, 1e-6);
    try std.testing.expectEqualStrings("hi2v7_plain8", qc.get("dense_dtype").?.string);
    try std.testing.expectEqualStrings("hi2v7_plain8", qc.get("lm_head_dtype").?.string);
    try std.testing.expectEqualStrings("bfloat16", qc.get("vision_dtype").?.string);
    try std.testing.expectEqualStrings("bfloat16", qc.get("mtp_dtype").?.string);
    try std.testing.expect(qc.get("has_vision").?.bool);
    try std.testing.expect(qc.get("has_mtp").?.bool);

    // Verify model.safetensors.index.json indexes all written shards.
    const n_idx = try writeSafetensorsIndex(alloc, io, out_dir);
    try std.testing.expectEqual(@as(usize, 5), n_idx);
    const idx_path = try std.fs.path.join(alloc, &.{ out_dir, shards.INDEX_FILE_NAME });
    defer alloc.free(idx_path);
    const idx_file = try openFileFlex(io, idx_path, .{});
    defer idx_file.close(io);
    var idx_fr = idx_file.reader(io, &.{});
    const idx_bytes = try idx_fr.interface.allocRemaining(alloc, .limited(1024 * 1024));
    defer alloc.free(idx_bytes);
    var parsed_idx = try std.json.parseFromSlice(std.json.Value, alloc, idx_bytes, .{});
    defer parsed_idx.deinit();
    const wm = parsed_idx.value.object.get("weight_map").?.object;
    try std.testing.expectEqualStrings("vision.safetensors", wm.get("model.visual.patch_embed.proj.weight").?.string);
    try std.testing.expectEqualStrings("vision.safetensors", wm.get("model.visual.patch_embed.proj.bias").?.string);
    try std.testing.expectEqualStrings("mtp.safetensors", wm.get("mtp.fc_embedding.weight").?.string);
    try std.testing.expectEqualStrings("head.safetensors", wm.get("lm_head.weight").?.string);
    try std.testing.expectEqualStrings("layer_00.safetensors", wm.get("L0.moe.e0.w13.hi2v7_codes").?.string);
    try std.testing.expectEqual(@as(i64, 28), parsed_idx.value.object.get("metadata").?.object.get("total_size").?.integer);

    // Verify absence of vision/MTP does not create empty shards.
    const empty_src_dir = try std.fs.path.join(alloc, &.{ root, "empty_src" });
    defer alloc.free(empty_src_dir);
    const empty_out_dir = try std.fs.path.join(alloc, &.{ root, "empty_out" });
    defer alloc.free(empty_out_dir);
    try std.Io.Dir.cwd().createDirPath(io, empty_src_dir);
    const lm_only_path = try std.fs.path.join(alloc, &.{ empty_src_dir, "model.safetensors" });
    defer alloc.free(lm_only_path);
    try sw.write(alloc, io, lm_only_path, src_fields[3..4]);
    var empty_sr = try shards.SourceReader.open(alloc, io, empty_src_dir, .{});
    defer empty_sr.deinit();
    try std.testing.expect(!(try exportVisionShard(alloc, io, &empty_sr, empty_out_dir)));
    try std.testing.expect(!(try exportMtpShard(alloc, io, &empty_sr, empty_out_dir)));
}

test "qad_qwen4_engine exports lm_head as plain8 hi2v7 and preserves sensitive head/layer tensors BF16" {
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

    const rows: usize = 32;
    const cols: usize = 128;
    var prng = std.Random.DefaultPrng.init(0xA1B2_C3D4);
    const rng = prng.random();
    const lm_bf16 = try alloc.alloc(u16, rows * cols);
    defer alloc.free(lm_bf16);
    const lm_ref = try alloc.alloc(f32, rows * cols);
    defer alloc.free(lm_ref);
    for (0..rows * cols) |i| {
        const b = f32ToBf16(rng.floatNorm(f32) * 0.3);
        lm_bf16[i] = b;
        lm_ref[i] = bf16ToF32(b);
    }
    const hc_norm_bf16 = [_]u16{ f32ToBf16(1.0), f32ToBf16(0.5) };
    const src_fields = [_]sw.Field{
        .{ .name = "lm_head.weight", .dtype = "BF16", .shape = &.{ rows, cols }, .data = std.mem.sliceAsBytes(lm_bf16) },
        .{ .name = "model.language_model.hyper_connection_mixer.hc_norm.weight", .dtype = "BF16", .shape = &.{2}, .data = std.mem.sliceAsBytes(&hc_norm_bf16) },
    };
    const src_model_path = try std.fs.path.join(alloc, &.{ src_dir, "model.safetensors" });
    defer alloc.free(src_model_path);
    try sw.write(alloc, io, src_model_path, &src_fields);

    var sr = try shards.SourceReader.open(alloc, io, src_dir, .{});
    defer sr.deinit();
    try exportHeadShard(alloc, io, &sr, out_dir, null, null, true);

    const head_path = try std.fs.path.join(alloc, &.{ out_dir, "head.safetensors" });
    defer alloc.free(head_path);
    var head_sr = try shards.SourceReader.open(alloc, io, head_path, .{});
    defer head_sr.deinit();
    // Legacy lm_head.weight must NOT be emitted when plain8_lm_head=true.
    try std.testing.expect(head_sr.getField("lm_head.weight") == null);
    // final_hc.norm stays strictly BF16.
    try std.testing.expectEqualStrings("BF16", head_sr.getField("final_hc.norm").?.dtype);
    // Verify plain8 fields and round-trip NMSE < 1e-4.
    try std.testing.expectEqualStrings("U32", head_sr.getField("lm_head.hi2v7_codes").?.dtype);
    try std.testing.expectEqualStrings("F32", head_sr.getField("lm_head.hi2v7_row_scale").?.dtype);
    try std.testing.expectEqualStrings("U8", head_sr.getField("lm_head.hi2v7_uniform_cid").?.dtype);
    const cid_b = try head_sr.readByName(alloc, "lm_head.hi2v7_uniform_cid");
    defer alloc.free(cid_b);
    try std.testing.expectEqual(@as(u8, q4_cfg.CID_PLAIN8), cid_b[0]);
    const codes_b = try head_sr.readByName(alloc, "lm_head.hi2v7_codes");
    defer alloc.free(codes_b);
    const rs_b = try head_sr.readByName(alloc, "lm_head.hi2v7_row_scale");
    defer alloc.free(rs_b);
    const codes = try alloc.alloc(u32, codes_b.len / 4);
    defer alloc.free(codes);
    for (codes, 0..) |*w, i| w.* = std.mem.readInt(u32, codes_b[i * 4 ..][0..4], .little);
    const rs = try alloc.alloc(f32, rs_b.len / 4);
    defer alloc.free(rs);
    for (rs, 0..) |*s, i| s.* = @bitCast(std.mem.readInt(u32, rs_b[i * 4 ..][0..4], .little));
    const enc = q4_model.Plain8DenseV7{ .rows = rows, .cols = cols, .codes = codes, .row_scale = rs };
    const deq = try alloc.alloc(f32, rows * cols);
    defer alloc.free(deq);
    try q4_model.dequantizePlain8DenseV7Into(alloc, &enc, deq);
    var err_ss: f64 = 0.0;
    var sig_ss: f64 = 0.0;
    for (lm_ref, deq) |a, b| {
        const d = @as(f64, a) - @as(f64, b);
        err_ss += d * d;
        sig_ss += @as(f64, a) * @as(f64, a);
    }
    try std.testing.expect(err_ss / @max(sig_ss, 1e-12) < 1e-4);
}

test "qad_qwen4_engine processLayerStreaming exports plain8 safe dense linears and keeps sensitive tensors BF16" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const src_dir = try std.fs.path.join(alloc, &.{ root, "src_l" });
    defer alloc.free(src_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "out_l" });
    defer alloc.free(out_dir);
    const scratch_dir = try std.fs.path.join(alloc, &.{ root, "scr_l" });
    defer alloc.free(scratch_dir);
    try std.Io.Dir.cwd().createDirPath(io, src_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);

    const cfg = q4_cfg.Config{
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 1,
        .num_experts = 16,
        .num_experts_per_tok = 1,
        .moe_intermediate_size = 128,
        .shared_expert_intermediate_size = 128,
        .hc_count = 2,
        .hc_lowrank = 16,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .rotary_dim = 16,
        .full_attention_interval = 4,
        .linear_conv_kernel_dim = 4,
        .linear_key_head_dim = 128,
        .linear_num_key_heads = 1,
        .linear_num_value_heads = 1,
        .linear_value_head_dim = 128,
        .ple_layer_id_1idx = 99,
    };
    const h = cfg.hidden_size;
    const hc = cfg.hc_count;
    const hch = cfg.hcHidden();
    const r_hc = cfg.hc_lowrank;
    const c_gdn = cfg.gdnConvDim();
    const vdim = cfg.gdnVDim();

    var prng = std.Random.DefaultPrng.init(0x51C0_4201);
    const rng = prng.random();
    var fields = std.ArrayList(sw.Field).empty;
    var bufs = std.ArrayList([]u8).empty;
    var shps = std.ArrayList([]usize).empty;
    defer {
        for (shps.items) |s| alloc.free(s);
        shps.deinit(alloc);
        for (bufs.items) |b| alloc.free(b);
        bufs.deinit(alloc);
        fields.deinit(alloc);
    }
    const pushBf16 = struct {
        fn go(al: Allocator, r: std.Random, fs: *std.ArrayList(sw.Field), bs: *std.ArrayList([]u8), ss: *std.ArrayList([]usize), name: []const u8, shape: []const usize, scale: f32) !void {
            var n: usize = 1;
            for (shape) |d| n *= d;
            const raw = try al.alloc(u8, n * 2);
            for (0..n) |i| std.mem.writeInt(u16, raw[i * 2 ..][0..2], f32ToBf16(r.floatNorm(f32) * scale), .little);
            const nm = try al.dupe(u8, name);
            const sh = try al.dupe(usize, shape);
            try bs.append(al, nm);
            try bs.append(al, raw);
            try ss.append(al, sh);
            try fs.append(al, .{ .name = nm, .dtype = "BF16", .shape = sh, .data = raw });
        }
    }.go;

    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", &.{hch}, 0.1);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", &.{ r_hc, hch }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight", &.{ hch, r_hc }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight", &.{ hc, hch }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight", &.{hch}, 0.1);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", &.{ r_hc, hch }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", &.{ hch, r_hc }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight", &.{ hc, hch }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp.gate.weight", &.{ 16, h }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp.shared_expert_gate.weight", &.{h}, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", &.{ 128, h }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp.shared_expert.up_proj.weight", &.{ 128, h }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp.shared_expert.down_proj.weight", &.{ h, 128 }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.linear_attn.in_proj_qkv.weight", &.{ c_gdn, h }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.linear_attn.in_proj_z.weight", &.{ vdim, h }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.linear_attn.out_proj.weight", &.{ h, vdim }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.linear_attn.in_proj_a.weight", &.{ 1, h }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.linear_attn.in_proj_b.weight", &.{ 1, h }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.linear_attn.conv1d.weight", &.{ c_gdn, 4 }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.linear_attn.A_log", &.{1}, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.linear_attn.dt_bias", &.{1}, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.linear_attn.norm.weight", &.{128}, 0.1);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp.experts.gate_up_proj", &.{ 16, 256, h }, 0.05);
    try pushBf16(alloc, rng, &fields, &bufs, &shps, "model.language_model.layers.0.mlp.experts.down_proj", &.{ 16, h, 128 }, 0.05);

    const src_p = try std.fs.path.join(alloc, &.{ src_dir, "model.safetensors" });
    defer alloc.free(src_p);
    try sw.write(alloc, io, src_p, fields.items);
    var sr = try shards.SourceReader.open(alloc, io, src_dir, .{});
    defer sr.deinit();

    const sa_p = try std.fs.path.join(alloc, &.{ scratch_dir, "a.bf16" });
    defer alloc.free(sa_p);
    const sb_p = try std.fs.path.join(alloc, &.{ scratch_dir, "b.bf16" });
    defer alloc.free(sb_p);
    var sta = try Bf16CalibStore.initFile(alloc, io, sa_p, 2, 4, hch);
    defer sta.deinit();
    var stb = try Bf16CalibStore.initFile(alloc, io, sb_p, 2, 4, hch);
    defer stb.deinit();
    const s_init = try alloc.alloc(f32, 4 * hch);
    defer alloc.free(s_init);
    for (s_init) |*v| v.* = rng.floatNorm(f32) * 0.2;
    try sta.writeSeq(0, s_init);
    try sta.writeSeq(1, s_init);
    const toks = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };

    _ = try processLayerStreaming(alloc, io, &sr, cfg, 0, &toks, &sta, &stb, out_dir, .{
        .recipe = .bpw_375,
        .steps = 1,
        .batch = 1,
        .eval_seqs = 1,
        .beam_width = 16,
        .scale_iters = 0,
        .fisher_seqs = 0,
    }, null);

    const out_lp = try std.fs.path.join(alloc, &.{ out_dir, "layer_00.safetensors" });
    defer alloc.free(out_lp);
    var lsr = try shards.SourceReader.open(alloc, io, out_lp, .{});
    defer lsr.deinit();

    // All 6 GDN/shared safe dense projections must be exported as plain8 hi2v7 (no legacy BF16 .weight).
    inline for (.{
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj",
        "model.language_model.layers.0.mlp.shared_expert.up_proj",
        "model.language_model.layers.0.mlp.shared_expert.down_proj",
    }) |pref| {
        const wt_k = pref ++ ".weight";
        try std.testing.expect(lsr.getField(wt_k) == null);
        try std.testing.expectEqualStrings("U32", lsr.getField(pref ++ ".hi2v7_codes").?.dtype);
        try std.testing.expectEqualStrings("F32", lsr.getField(pref ++ ".hi2v7_row_scale").?.dtype);
        try std.testing.expectEqualStrings("U8", lsr.getField(pref ++ ".hi2v7_uniform_cid").?.dtype);
        const cb = try lsr.readByName(alloc, pref ++ ".hi2v7_uniform_cid");
        defer alloc.free(cb);
        try std.testing.expectEqual(@as(u8, q4_cfg.CID_PLAIN8), cb[0]);
    }

    // All sensitive tensors must remain strictly BF16.
    inline for (.{
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.dt_bias",
        "model.language_model.layers.0.linear_attn.norm.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight",
    }) |bfk| {
        try std.testing.expectEqualStrings("BF16", lsr.getField(bfk).?.dtype);
    }
}
