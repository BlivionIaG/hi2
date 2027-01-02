// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Production streaming 52-layer `Muse-Glimmer-1.5-30B` BF16 -> HI2 v7 PTQ +
//! real-text layerwise QAD engine (`hi2-zig qad-glimmer`).
//!
//! Format contract matches `hix2/src/model/glimmer/{config,weights,runner}.zig`:
//!   - Every quantized projection emitted as `<prefix>.hi2v7blob` (128-byte
//!     `HI2BLOB7` container validated through `hi2_v7.parseBlob`)
//!   - Learned per-row QAD multipliers emitted as `<prefix>.hi2v7_scale_mult`
//!     (`F32 [rows]`, omitted when `max |m - 1| <= 1e-6`)
//!   - `model.language_model.embed_tokens.weight` kept verbatim in BF16 (hix2
//!     auto-places it in host RAM -> 0 B VRAM)
//!   - `lm_head.hi2v7blob` quantized to `plain8` (`cid=23`, 8.00 bpw)
//!   - 4 centered `(w - 1)` RMSNorms/layer and uncentered final RMSNorm kept verbatim
//!   - Sidecars (`tokenizer.json`, `chat_template.jinja`, `generation_config.json`,
//!     `LICENSE`, `USAGE_POLICY.md`, etc.) copied verbatim; `config.json` rewritten
//!     with `quantization_config: { quant_method: "hi2", format_version: "7.0", ... }`
//!   - `model.safetensors.index.json` + `qad.json` (`qad_glimmer_run_v1`) written
//!   - Resumable per-layer checkpointing (`qad_progress.json` + atomic shards)

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const hi2_v7 = @import("hi2_v7");
const hi2_v7_quant = @import("hi2_v7_quant");
const shards = @import("safetensors_shards");
const sw = @import("safetensors_write");
const tok_mod = @import("tokenizer");
const calib_m = @import("calib_manifest.zig");
const qad_eval = @import("qad_eval.zig");
const qad_ops = @import("qad_ops_common.zig");
const qad_pool = @import("qad_pool.zig");
const g_cfg = @import("glimmer_config.zig");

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

pub const RunConfig = struct {
    recipe: g_cfg.Recipe = .r6700xt_200k,
    overrides: g_cfg.RecipeOverrides = .{},
    steps: usize = 120,
    batch: usize = 4,
    eval_seqs: usize = 8,
    lr: f64 = 5e-3,
    l2_reg: f32 = 5e-2,
    eval_every: usize = 20,
    beam_width: u16 = 0, // 0 => auto (128 when Metal Viterbi active, else 256)
    damp: f64 = hi2_v7_quant.DEFAULT_DAMP,
    scale_iters: u8 = hi2_v7_quant.DEFAULT_SCALE_ITERS,
    dead_thresh: f64 = 1e-4,
    final_kl: bool = false,
    skip_eval: bool = false,
    resume_run: bool = false,
    max_layers: usize = 0, // 0 => all cfg.num_hidden_layers
    trellis_batch_fn: ?hi2_v7_quant.TrellisBatchEncoderFn = null,
    trellis_batch_ctx: ?*anyopaque = null,
    enforce_token_floor: bool = true,
};

pub const SixPillarStats = struct {
    n_tokens: usize = 0,
    ppl_base: f64 = 0.0,
    ppl_quant: f64 = 0.0,
    ppl_ratio: f64 = 0.0,
    mean_kld: f64 = 0.0,
    top1_agree: f64 = 0.0,
    top5_agree: f64 = 0.0,
    conf_flip_rate: f64 = 0.0,
    hm_flip_rate: f64 = 0.0,
    hp_flip_rate: f64 = 0.0,
};

pub const LayerReport = struct {
    layer_idx: usize,
    is_full_attn: bool,
    ptq_mse: f64 = 0.0,
    qad_best_val_mse: f64 = 0.0,
    qad_best_step: usize = 0,
    qad_applied: bool = false,
    blob_bytes: u64 = 0,
    resumed: bool = false,
};

// ---------------------------------------------------------------------------
// File / JSON / BF16 helpers
// ---------------------------------------------------------------------------

inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @intCast((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    const rounded = u +% (0x7FFF + lsb);
    return @intCast(rounded >> 16);
}

inline fn bf16ToF32(b: u16) f32 {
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

fn decodeToF32(allocator: Allocator, dtype: []const u8, raw: []const u8) ![]f32 {
    if (std.mem.eql(u8, dtype, "F32")) {
        const n = raw.len / 4;
        const out = try allocator.alloc(f32, n);
        @memcpy(std.mem.sliceAsBytes(out), raw[0 .. n * 4]);
        return out;
    }
    if (std.mem.eql(u8, dtype, "BF16")) {
        const n = raw.len / 2;
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            out[i] = bf16ToF32(bits);
        }
        return out;
    }
    if (std.mem.eql(u8, dtype, "F16")) {
        const n = raw.len / 2;
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            const bits = std.mem.readInt(u16, raw[i * 2 ..][0..2], .little);
            const h: f16 = @bitCast(bits);
            out[i] = @floatCast(h);
        }
        return out;
    }
    return error.UnsupportedWeightDType;
}

fn readF32Req(allocator: Allocator, sr: *shards.SourceReader, name: []const u8) ![]f32 {
    const f = sr.getField(name) orelse {
        std.debug.print("qad-glimmer: missing required tensor '{s}'\n", .{name});
        return error.MissingTensor;
    };
    const raw = try sr.readField(allocator, f);
    defer allocator.free(raw);
    return decodeToF32(allocator, f.dtype, raw);
}

fn readNormReq(allocator: Allocator, sr: *shards.SourceReader, name: []const u8, add_one: bool) ![]f32 {
    const w = try readF32Req(allocator, sr, name);
    if (add_one) {
        for (w) |*v| v.* += 1.0;
    }
    return w;
}

/// Resolves layer prefix (`model.language_model.layers.` or `model.layers.`).
fn detectLayerPrefix(sr: *shards.SourceReader) []const u8 {
    if (sr.getField("model.language_model.layers.0.input_layernorm.weight") != null) {
        return "model.language_model.layers.";
    }
    return "model.layers.";
}

fn detectEmbedName(sr: *shards.SourceReader) ?[]const u8 {
    if (sr.getField("model.language_model.embed_tokens.weight") != null) return "model.language_model.embed_tokens.weight";
    if (sr.getField("model.embed_tokens.weight") != null) return "model.embed_tokens.weight";
    return null;
}

fn detectFinalNormName(sr: *shards.SourceReader) ?[]const u8 {
    if (sr.getField("model.language_model.norm.weight") != null) return "model.language_model.norm.weight";
    if (sr.getField("model.norm.weight") != null) return "model.norm.weight";
    return null;
}

fn detectLmHeadName(sr: *shards.SourceReader) ?[]const u8 {
    if (sr.getField("lm_head.weight") != null) return "lm_head.weight";
    if (sr.getField("model.language_model.lm_head.weight") != null) return "model.language_model.lm_head.weight";
    return detectEmbedName(sr);
}

// ---------------------------------------------------------------------------
// HI2BLOB7 wire serializer (byte-exact with hix2/src/quant/hi2_v7_loader.zig)
// ---------------------------------------------------------------------------

pub fn buildHi2V7BlobBytes(allocator: Allocator, enc: hi2_v7_quant.MatrixEncodedV7) ![]align(64) u8 {
    const code_spec = try hi2_v7.codeSpecV7(enc.cid);
    const n_rt: usize = enc.rows / hi2_v7.TILE_H_V7;
    const n_kt: usize = enc.cols / hi2_v7.TILE_W_V7;
    const expected_words: usize = n_rt * n_kt * @as(usize, code_spec.n_words);
    if (enc.codes.len != expected_words) return error.LengthMismatch;
    if (enc.row_scale.len != enc.rows) return error.LengthMismatch;

    const k_out: u16 = std.math.cast(u16, enc.outliers.idx.len) orelse return error.InvalidOutlierStripWidth;
    if (k_out > 0) {
        try enc.outliers.view().validate(enc.rows, enc.cols);
    }
    const exp_u4_view = hi2_v7.MicroExpU4{ .blk_k = enc.blk_k, .packed_u4 = enc.exp_u4 };
    try exp_u4_view.validate(enc.rows, enc.cols, enc.rot_in);
    if (enc.w4nl_lut) |lut| try hi2_v7.validateW4nlLut(lut);

    var cursor: usize = @sizeOf(hi2_v7.Hi2V7BlobHeader);
    var flags: u32 = 0;
    if (enc.rot_out == 128) flags |= hi2_v7.BLOB_FLAG_OUTER_SVH;

    const codes_off = cursor;
    cursor = std.mem.alignForward(usize, cursor + enc.codes.len * @sizeOf(u32), 64);

    const rs_off = cursor;
    cursor = std.mem.alignForward(usize, cursor + enc.row_scale.len * @sizeOf(f32), 64);

    var exp_off: usize = 0;
    if (enc.blk_k > 0) {
        flags |= hi2_v7.BLOB_FLAG_HAS_MICRO_EXP_U4;
        exp_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + enc.exp_u4.len, 64);
    }

    var out_idx_off: usize = 0;
    var out_w_off: usize = 0;
    var out_sc_off: usize = 0;
    if (k_out > 0) {
        flags |= hi2_v7.BLOB_FLAG_HAS_OUTLIER_STRIP;
        out_idx_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + enc.outliers.idx.len * @sizeOf(u16), 64);
        out_w_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + enc.outliers.w.len * @sizeOf(i8), 64);
        out_sc_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + enc.outliers.scale.len * @sizeOf(u16), 64);
    }

    var lut_off: usize = 0;
    if (enc.w4nl_lut != null) {
        flags |= hi2_v7.BLOB_FLAG_HAS_W4NL_LUT;
        lut_off = cursor;
        cursor = std.mem.alignForward(usize, cursor + 16 * @sizeOf(i8), 64);
    }

    const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), cursor);
    errdefer allocator.free(buf);
    @memset(buf, 0);

    const hdr = hi2_v7.Hi2V7BlobHeader{
        .num_slices = 1,
        .r_slice = enc.rows,
        .k_pad = enc.cols,
        .n_words = code_spec.n_words,
        .flags = flags,
        .uniform_cid = enc.cid,
        .tile_order = @backingInt(hi2_v7.TileOrder.input_major),
        .k_out = k_out,
        .rot_in = enc.rot_in,
        .rot_out = enc.rot_out,
        .blk_k = enc.blk_k,
        .col_seed = hi2_v7.SEED_COL,
        .row_seed = hi2_v7.SEED_ROW_V6,
        .codes_off = codes_off,
        .row_scale_off = rs_off,
        .exp_u4_off = exp_off,
        .out_idx_off = out_idx_off,
        .out_w_off = out_w_off,
        .out_scale_off = out_sc_off,
        .cb3_words_off = 0,
        .w4nl_lut_off = lut_off,
        .total_words = expected_words,
    };
    @memcpy(buf[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)], std.mem.asBytes(&hdr));
    @memcpy(buf[codes_off..][0 .. enc.codes.len * @sizeOf(u32)], std.mem.sliceAsBytes(enc.codes));
    @memcpy(buf[rs_off..][0 .. enc.row_scale.len * @sizeOf(f32)], std.mem.sliceAsBytes(enc.row_scale));
    if (enc.blk_k > 0) {
        @memcpy(buf[exp_off..][0..enc.exp_u4.len], enc.exp_u4);
    }
    if (k_out > 0) {
        @memcpy(buf[out_idx_off..][0 .. enc.outliers.idx.len * @sizeOf(u16)], std.mem.sliceAsBytes(enc.outliers.idx));
        @memcpy(buf[out_w_off..][0 .. enc.outliers.w.len * @sizeOf(i8)], std.mem.sliceAsBytes(enc.outliers.w));
        @memcpy(buf[out_sc_off..][0 .. enc.outliers.scale.len * @sizeOf(u16)], std.mem.sliceAsBytes(enc.outliers.scale));
    }
    if (enc.w4nl_lut) |lut| {
        @memcpy(buf[lut_off..][0..16], std.mem.sliceAsBytes(&lut));
    }

    var hdr_chk: hi2_v7.Hi2V7BlobHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr_chk), buf[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)]);
    _ = try hi2_v7.validateBlobHeader(&hdr_chk);
    if (hdr_chk.total_words != expected_words) return error.InvalidHi2V7TotalWords;
    if (hdr_chk.codes_off + expected_words * @sizeOf(u32) > buf.len) return error.TruncatedHi2V7Blob;
    if (hdr_chk.row_scale_off + @as(usize, enc.rows) * @sizeOf(f32) > buf.len) return error.TruncatedHi2V7Blob;
    return buf;
}

// ---------------------------------------------------------------------------
// Disk-backed BF16 ping-pong activation store
// ---------------------------------------------------------------------------

pub const Bf16CalibStore = struct {
    io: std.Io,
    file: std.Io.File,
    path: []u8,
    allocator: Allocator,
    num_seqs: usize,
    seq_len: usize,
    dim: usize,
    bf16_buf: []u16,

    pub fn initFile(allocator: Allocator, io: std.Io, path: []const u8, num_seqs: usize, seq_len: usize, dim: usize) !Bf16CalibStore {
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
        return .{ .io = io, .file = f, .path = p_dup, .allocator = allocator, .num_seqs = num_seqs, .seq_len = seq_len, .dim = dim, .bf16_buf = buf };
    }

    pub fn openExisting(allocator: Allocator, io: std.Io, path: []const u8, num_seqs: usize, seq_len: usize, dim: usize) !Bf16CalibStore {
        const f = try openFileFlex(io, path, .{ .mode = .read_write });
        errdefer f.close(io);
        const p_dup = try allocator.dupe(u8, path);
        errdefer allocator.free(p_dup);
        const buf = try allocator.alloc(u16, seq_len * dim);
        return .{ .io = io, .file = f, .path = p_dup, .allocator = allocator, .num_seqs = num_seqs, .seq_len = seq_len, .dim = dim, .bf16_buf = buf };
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
        if (n != self.bf16_buf.len * 2) return error.UnexpectedEof;
        for (0..elems) |i| out_f32[i] = bf16ToF32(self.bf16_buf[i]);
    }
};

// ---------------------------------------------------------------------------
// Fast math ops (Accelerate AMX on macOS, pure Zig elsewhere — mirrors glimmer_eval.zig)
// ---------------------------------------------------------------------------

fn gemmMtF32(x: []const f32, w: []const f32, m: usize, n: usize, k: usize, out: []f32) void {
    std.debug.assert(x.len >= m * k and w.len >= n * k and out.len >= m * n);
    if (comptime builtin.os.tag == .macos) {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            @intCast(m),
            @intCast(n),
            @intCast(k),
            1.0,
            x.ptr,
            @intCast(k),
            w.ptr,
            @intCast(k),
            0.0,
            out.ptr,
            @intCast(n),
        );
        return;
    }
    const Ctx = struct {
        x: []const f32,
        w: []const f32,
        m: usize,
        n: usize,
        k: usize,
        out: []f32,
        fn work(raw: *anyopaque, wi: usize, total: usize) void {
            const self: *@This() = @ptrCast(@alignCast(raw));
            const chunk = (self.m + total - 1) / total;
            const lo = wi * chunk;
            if (lo >= self.m) return;
            const hi = @min(self.m, lo + chunk);
            for (lo..hi) |mi| {
                const xm = self.x[mi * self.k ..][0..self.k];
                for (0..self.n) |ni| {
                    const wn = self.w[ni * self.k ..][0..self.k];
                    var acc: f32 = 0.0;
                    for (0..self.k) |ci| acc += xm[ci] * wn[ci];
                    self.out[mi * self.n + ni] = acc;
                }
            }
        }
    };
    var ctx = Ctx{ .x = x, .w = w, .m = m, .n = n, .k = k, .out = out };
    qad_pool.parallelDispatch(if (m * n >= 65536) 8 else 1, &ctx, Ctx.work);
}

fn rmsNormRows(x: []const f32, w: ?[]const f32, tokens: usize, hidden: usize, eps: f32, out: []f32) void {
    const hd_f: f64 = @floatFromInt(hidden);
    for (0..tokens) |t| {
        const xr = x[t * hidden ..][0..hidden];
        const orow = out[t * hidden ..][0..hidden];
        var ss: f64 = 0.0;
        for (xr) |v| ss += @as(f64, v) * @as(f64, v);
        const inv: f32 = @floatCast(1.0 / @sqrt(ss / hd_f + @as(f64, eps)));
        if (w) |wv| {
            for (0..hidden) |i| orow[i] = xr[i] * inv * wv[i];
        } else {
            for (0..hidden) |i| orow[i] = xr[i] * inv;
        }
    }
}

fn rmsNormAddRows(x: []const f32, w: []const f32, tokens: usize, hidden: usize, eps: f32, resid_io: []f32) void {
    const hd_f: f64 = @floatFromInt(hidden);
    for (0..tokens) |t| {
        const xr = x[t * hidden ..][0..hidden];
        const rr = resid_io[t * hidden ..][0..hidden];
        var ss: f64 = 0.0;
        for (xr) |v| ss += @as(f64, v) * @as(f64, v);
        const inv: f32 = @floatCast(1.0 / @sqrt(ss / hd_f + @as(f64, eps)));
        for (0..hidden) |i| rr[i] += xr[i] * inv * w[i];
    }
}

fn qkPrepHeads(q: []f32, k: []f32, cfg: g_cfg.Config, tokens: usize, pos_start: usize, rope_theta: f32) void {
    const nq = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const hd = cfg.head_dim;
    const half = hd / 2;
    var freqs_buf: [256]f32 = undefined;
    const freqs = freqs_buf[0..half];
    if (rope_theta > 0.0) {
        for (0..half) |j| {
            freqs[j] = std.math.pow(f32, rope_theta, -2.0 * @as(f32, @floatFromInt(j)) / @as(f32, @floatFromInt(hd)));
        }
    }
    const hd_f: f64 = @floatFromInt(hd);
    for (0..tokens) |t| {
        const pos: f32 = @floatFromInt(pos_start + t);
        for (0..nq) |h| {
            const qh = q[(t * nq + h) * hd ..][0..hd];
            var ss: f64 = 0.0;
            for (qh) |v| ss += @as(f64, v) * @as(f64, v);
            const sc: f32 = @floatCast(cfg.qk_scale_factor / @sqrt(ss / hd_f + @as(f64, cfg.rms_norm_eps)));
            for (qh) |*v| v.* *= sc;
            if (rope_theta > 0.0) {
                for (0..half) |j| {
                    const ang = pos * freqs[j];
                    const ca = @cos(ang);
                    const sa = @sin(ang);
                    const r0 = qh[j];
                    const r1 = qh[j + half];
                    qh[j] = r0 * ca - r1 * sa;
                    qh[j + half] = r1 * ca + r0 * sa;
                }
            }
        }
        for (0..nkv) |kh| {
            const khp = k[(t * nkv + kh) * hd ..][0..hd];
            var ss: f64 = 0.0;
            for (khp) |v| ss += @as(f64, v) * @as(f64, v);
            const inv: f32 = @floatCast(1.0 / @sqrt(ss / hd_f + @as(f64, cfg.rms_norm_eps)));
            for (khp) |*v| v.* *= inv;
            if (rope_theta > 0.0) {
                for (0..half) |j| {
                    const ang = pos * freqs[j];
                    const ca = @cos(ang);
                    const sa = @sin(ang);
                    const r0 = khp[j];
                    const r1 = khp[j + half];
                    khp[j] = r0 * ca - r1 * sa;
                    khp[j + half] = r1 * ca + r0 * sa;
                }
            }
        }
    }
}

fn causalGqaGatedAttn(
    alloc: Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    gate: []const f32,
    cfg: g_cfg.Config,
    tokens: usize,
    window: usize,
    out: []f32,
) !void {
    const nq = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const hd = cfg.head_dim;
    const group = nq / nkv;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    if (comptime builtin.os.tag == .macos) {
        // Batched AMX cblas_sgemm per head: ~500x faster than scalar loops at seq_len=2048.
        const q_h = try alloc.alloc(f32, tokens * hd);
        defer alloc.free(q_h);
        const k_h = try alloc.alloc(f32, tokens * hd);
        defer alloc.free(k_h);
        const v_h = try alloc.alloc(f32, tokens * hd);
        defer alloc.free(v_h);
        const scores = try alloc.alloc(f32, tokens * tokens);
        defer alloc.free(scores);
        const o_h = try alloc.alloc(f32, tokens * hd);
        defer alloc.free(o_h);

        var last_kvh: usize = std.math.maxInt(usize);
        for (0..nq) |qh| {
            const kvh = qh / group;
            if (kvh != last_kvh) {
                for (0..tokens) |t| {
                    @memcpy(k_h[t * hd ..][0..hd], k[(t * nkv + kvh) * hd ..][0..hd]);
                    @memcpy(v_h[t * hd ..][0..hd], v[(t * nkv + kvh) * hd ..][0..hd]);
                }
                last_kvh = kvh;
            }
            for (0..tokens) |t| {
                @memcpy(q_h[t * hd ..][0..hd], q[(t * nq + qh) * hd ..][0..hd]);
            }
            // scores[T, T] = scale * q_h[T, D] @ k_h[T, D]^T
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_TRANS,
                @intCast(tokens),
                @intCast(tokens),
                @intCast(hd),
                scale,
                q_h.ptr,
                @intCast(hd),
                k_h.ptr,
                @intCast(hd),
                0.0,
                scores.ptr,
                @intCast(tokens),
            );
            // Causal + optional SWA mask + softmax row-wise across persistent pool.
            const MaskCtx = struct {
                scores: []f32,
                tokens: usize,
                window: usize,
                fn work(raw: *anyopaque, wi: usize, total: usize) void {
                    const self: *@This() = @ptrCast(@alignCast(raw));
                    const chunk = (self.tokens + total - 1) / total;
                    const lo = wi * chunk;
                    if (lo >= self.tokens) return;
                    const hi = @min(self.tokens, lo + chunk);
                    for (lo..hi) |qt| {
                        const row = self.scores[qt * self.tokens ..][0..self.tokens];
                        const k_lo: usize = if (self.window > 0 and qt + 1 > self.window) qt + 1 - self.window else 0;
                        const k_hi: usize = qt + 1;
                        var mx: f32 = -std.math.inf(f32);
                        for (k_lo..k_hi) |kp| mx = @max(mx, row[kp]);
                        var sum_e: f32 = 0.0;
                        for (0..k_lo) |kp| row[kp] = 0.0;
                        for (k_lo..k_hi) |kp| {
                            const e = @exp(row[kp] - mx);
                            row[kp] = e;
                            sum_e += e;
                        }
                        for (k_hi..self.tokens) |kp| row[kp] = 0.0;
                        const inv_s: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
                        for (k_lo..k_hi) |kp| row[kp] *= inv_s;
                    }
                }
            };
            var mctx = MaskCtx{ .scores = scores, .tokens = tokens, .window = window };
            qad_pool.parallelDispatch(if (tokens >= 256) 16 else 1, &mctx, MaskCtx.work);

            // o_h[T, D] = scores[T, T] @ v_h[T, D]
            cblas_sgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_NO_TRANS,
                CBLAS_NO_TRANS,
                @intCast(tokens),
                @intCast(hd),
                @intCast(tokens),
                1.0,
                scores.ptr,
                @intCast(tokens),
                v_h.ptr,
                @intCast(hd),
                0.0,
                o_h.ptr,
                @intCast(hd),
            );
            for (0..tokens) |t| {
                const gv = gate[(t * nq + qh) * hd ..][0..hd];
                const ov = out[(t * nq + qh) * hd ..][0..hd];
                const oh = o_h[t * hd ..][0..hd];
                for (0..hd) |d| ov[d] = oh[d] * qad_ops.sigmoidF32(gv[d]);
            }
        }
        return;
    }

    const scores = try alloc.alloc(f32, tokens);
    defer alloc.free(scores);

    for (0..tokens) |qt| {
        const k_lo: usize = if (window > 0 and qt + 1 > window) qt + 1 - window else 0;
        const k_hi: usize = qt + 1;
        for (0..nq) |qh| {
            const kvh = qh / group;
            const qv = q[(qt * nq + qh) * hd ..][0..hd];
            const gv = gate[(qt * nq + qh) * hd ..][0..hd];
            const ov = out[(qt * nq + qh) * hd ..][0..hd];
            var mx: f32 = -std.math.inf(f32);
            for (k_lo..k_hi) |kp| {
                const kv = k[(kp * nkv + kvh) * hd ..][0..hd];
                var dot: f32 = 0.0;
                for (0..hd) |d| dot += qv[d] * kv[d];
                const sc = dot * scale;
                scores[kp] = sc;
                mx = @max(mx, sc);
            }
            var sum_e: f32 = 0.0;
            for (k_lo..k_hi) |kp| {
                const e = @exp(scores[kp] - mx);
                scores[kp] = e;
                sum_e += e;
            }
            const inv_s: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
            @memset(ov, 0.0);
            for (k_lo..k_hi) |kp| {
                const p = scores[kp] * inv_s;
                const vv = v[(kp * nkv + kvh) * hd ..][0..hd];
                for (0..hd) |d| ov[d] += p * vv[d];
            }
            for (0..hd) |d| {
                ov[d] *= qad_ops.sigmoidF32(gv[d]);
            }
        }
    }
}

fn swiglu(gate: []const f32, up: []const f32, out: []f32) void {
    for (gate, up, out) |g, u, *o| {
        o.* = qad_ops.siluF32(g) * u;
    }
}

fn applyOutputSoftcap(logits: []f32, cfg: g_cfg.Config) void {
    const om = cfg.output_multiplier;
    const sc = cfg.final_logit_softcapping;
    for (logits) |*v| {
        const s = v.* * om;
        v.* = std.math.tanh(s / sc) * sc;
    }
}

/// Accumulates block-diagonal `[cols / blk, blk, blk]` input Hessian `X^T X` +
/// per-column `act_amax` + `sum_sq` (for `act_rms`).
pub fn accumBlockHessian(
    x: []const f32,
    rows: usize,
    cols: usize,
    blk: usize,
    h_blocks: []f64,
    amax: []f32,
    sq_sum: []f64,
) void {
    const n_blk = cols / blk;
    for (0..rows) |r| {
        const xr = x[r * cols ..][0..cols];
        for (0..cols) |c| {
            const v = xr[c];
            const av = @abs(v);
            if (av > amax[c]) amax[c] = av;
            sq_sum[c] += @as(f64, v) * @as(f64, v);
        }
    }
    if (comptime builtin.os.tag == .macos) {
        // Compute each [blk, blk] Gram block in parallel across the persistent pool using Accelerate AMX cblas_sgemm.
        if (blk <= 128) {
            const Ctx = struct {
                x: []const f32,
                rows: usize,
                cols: usize,
                blk: usize,
                n_blk: usize,
                h_blocks: []f64,
                fn work(raw: *anyopaque, wi: usize, total: usize) void {
                    const self: *@This() = @ptrCast(@alignCast(raw));
                    const chunk = (self.n_blk + total - 1) / total;
                    const lo = wi * chunk;
                    if (lo >= self.n_blk) return;
                    const hi = @min(self.n_blk, lo + chunk);
                    var blk_f32: [128 * 128]f32 = undefined;
                    for (lo..hi) |bi| {
                        const b0 = bi * self.blk;
                        const hb = self.h_blocks[bi * self.blk * self.blk ..][0 .. self.blk * self.blk];
                        cblas_sgemm(
                            CBLAS_ROW_MAJOR,
                            CBLAS_TRANS,
                            CBLAS_NO_TRANS,
                            @intCast(self.blk),
                            @intCast(self.blk),
                            @intCast(self.rows),
                            1.0,
                            self.x.ptr + b0,
                            @intCast(self.cols),
                            self.x.ptr + b0,
                            @intCast(self.cols),
                            0.0,
                            &blk_f32,
                            @intCast(self.blk),
                        );
                        for (0..self.blk * self.blk) |idx| hb[idx] += blk_f32[idx];
                    }
                }
            };
            var ctx = Ctx{ .x = x, .rows = rows, .cols = cols, .blk = blk, .n_blk = n_blk, .h_blocks = h_blocks };
            qad_pool.parallelDispatch(@min(n_blk, 16), &ctx, Ctx.work);
            return;
        }
    }
    for (0..rows) |r| {
        const xr = x[r * cols ..][0..cols];
        for (0..n_blk) |bi| {
            const b0 = bi * blk;
            const xb = xr[b0..][0..blk];
            const hb = h_blocks[bi * blk * blk ..][0 .. blk * blk];
            for (0..blk) |i| {
                const xi: f64 = xb[i];
                for (i..blk) |j| {
                    hb[i * blk + j] += xi * @as(f64, xb[j]);
                }
            }
        }
    }
    for (0..n_blk) |bi| {
        const hb = h_blocks[bi * blk * blk ..][0 .. blk * blk];
        for (0..blk) |i| {
            for (0..i) |j| hb[i * blk + j] = hb[j * blk + i];
        }
    }
}

/// Applies per-row `scale_mult` (`[rows]`) to `y[M, rows]` -> `out[M, rows]`.
fn applyRowMult(y: []const f32, mult: []const f32, m: usize, rows: usize, out: []f32) void {
    for (0..m) |t| {
        const yr = y[t * rows ..][0..rows];
        const orow = out[t * rows ..][0..rows];
        for (0..rows) |r| orow[r] = yr[r] * mult[r];
    }
}

const SCALE_MULT_MIN: f64 = 0.85;
const SCALE_MULT_MAX: f64 = 1.15;

/// O(rows)-RAM sufficient-statistics accumulator for per-row `scale_mult[rows]` QAD:
///   MSE(m_r) = (m_r^2 * a - 2*m_r*b + c) / N + l2_reg * (m_r - 1)^2
/// Allows streaming over 100% of `train_seqs` and `eval_seqs` with zero token caps.
pub const RowScaleStats = struct {
    rows: usize,
    n_tr: usize = 0,
    n_va: usize = 0,
    a_tr: []f64,
    b_tr: []f64,
    c_tr: []f64,
    a_va: []f64,
    b_va: []f64,
    c_va: []f64,

    pub fn init(allocator: Allocator, rows: usize) !RowScaleStats {
        const a_tr = try allocator.alloc(f64, rows);
        errdefer allocator.free(a_tr);
        const b_tr = try allocator.alloc(f64, rows);
        errdefer allocator.free(b_tr);
        const c_tr = try allocator.alloc(f64, rows);
        errdefer allocator.free(c_tr);
        const a_va = try allocator.alloc(f64, rows);
        errdefer allocator.free(a_va);
        const b_va = try allocator.alloc(f64, rows);
        errdefer allocator.free(b_va);
        const c_va = try allocator.alloc(f64, rows);
        errdefer allocator.free(c_va);
        @memset(a_tr, 0.0);
        @memset(b_tr, 0.0);
        @memset(c_tr, 0.0);
        @memset(a_va, 0.0);
        @memset(b_va, 0.0);
        @memset(c_va, 0.0);
        return .{
            .rows = rows,
            .a_tr = a_tr,
            .b_tr = b_tr,
            .c_tr = c_tr,
            .a_va = a_va,
            .b_va = b_va,
            .c_va = c_va,
        };
    }

    pub fn deinit(self: *RowScaleStats, allocator: Allocator) void {
        allocator.free(self.a_tr);
        allocator.free(self.b_tr);
        allocator.free(self.c_tr);
        allocator.free(self.a_va);
        allocator.free(self.b_va);
        allocator.free(self.c_va);
        self.* = undefined;
    }

    pub fn accumulateTrain(self: *RowScaleStats, y_q: []const f32, y_ref: []const f32, n_tok: usize) void {
        for (0..n_tok) |t| {
            const qrow = y_q[t * self.rows ..][0..self.rows];
            const rrow = y_ref[t * self.rows ..][0..self.rows];
            for (0..self.rows) |r| {
                const qv: f64 = qrow[r];
                const rv: f64 = rrow[r];
                self.a_tr[r] += qv * qv;
                self.b_tr[r] += qv * rv;
                self.c_tr[r] += rv * rv;
            }
        }
        self.n_tr += n_tok;
    }

    pub fn accumulateVal(self: *RowScaleStats, y_q: []const f32, y_ref: []const f32, n_tok: usize) void {
        for (0..n_tok) |t| {
            const qrow = y_q[t * self.rows ..][0..self.rows];
            const rrow = y_ref[t * self.rows ..][0..self.rows];
            for (0..self.rows) |r| {
                const qv: f64 = qrow[r];
                const rv: f64 = rrow[r];
                self.a_va[r] += qv * qv;
                self.b_va[r] += qv * rv;
                self.c_va[r] += rv * rv;
            }
        }
        self.n_va += n_tok;
    }
};

/// Subtracts the unscaled sparse outlier-strip contribution `y_out[t, r]` from both
/// `y_q` and `y_ref` so `scale_mult[r]` fits `hix2`'s exact runtime formula:
///   `y[t, r] = scale_mult[r] * (x_i8 @ W_base^T)[t, r] + out_sc[r] * dot(out_w[r], x_raw[t, out_idx])`.
pub fn subtractOutlierStripDot(
    x_raw: []const f32,
    n_tok: usize,
    rows: usize,
    cols: usize,
    outliers: ?hi2_v7.OutlierStrip,
    y_q: []f32,
    y_ref: []f32,
) void {
    const strip = outliers orelse return;
    if (strip.k_out == 0) return;
    const k_out: usize = strip.k_out;
    for (0..n_tok) |t| {
        const xr = x_raw[t * cols ..][0..cols];
        const yqr = y_q[t * rows ..][0..rows];
        const yrr = y_ref[t * rows ..][0..rows];
        for (0..rows) |r| {
            const osc: f32 = @floatCast(hi2_v6.f16BitsToF64(strip.scale[r]));
            const ow = strip.w[r * k_out ..][0..k_out];
            var acc: f32 = 0.0;
            for (strip.idx, 0..) |col, j| {
                acc += @as(f32, @floatFromInt(ow[j])) * xr[col];
            }
            const yo = acc * osc;
            yqr[r] -= yo;
            yrr[r] -= yo;
        }
    }
}

/// Applies `scale_mult[r]` strictly to `W_base` while leaving sparse `OutlierStrip`
/// columns unscaled (`W_eff = mult * W_base + W_outlier`), matching `hix2` kernels.
pub fn applyScaleMultToWeight(
    w_q_f32: []f32,
    rows: usize,
    cols: usize,
    mult: []const f32,
    outliers: ?hi2_v7.OutlierStrip,
) void {
    const strip_opt = if (outliers) |s| (if (s.k_out > 0) s else null) else null;
    for (0..rows) |r| {
        const sm = mult[r];
        const row = w_q_f32[r * cols ..][0..cols];
        for (row) |*wv| wv.* *= sm;
        if (strip_opt) |strip| {
            const k_out: usize = strip.k_out;
            const osc: f32 = @floatCast(hi2_v6.f16BitsToF64(strip.scale[r]));
            const ow = strip.w[r * k_out ..][0..k_out];
            const unscaled_fac: f32 = 1.0 - sm;
            for (strip.idx, 0..) |col, j| {
                const out_v: f32 = @as(f32, @floatFromInt(ow[j])) * osc;
                row[col] += out_v * unscaled_fac;
            }
        }
    }
}

const ScaleMultResult = struct {
    mult: []f32,
    ptq_mse: f64,
    best_val_mse: f64,
    best_step: usize,
    applied: bool,
};

pub fn tuneRowScaleMultFromStats(
    allocator: Allocator,
    stats: *const RowScaleStats,
    steps: usize,
    lr: f64,
    l2_reg: f32,
    eval_every: usize,
) !ScaleMultResult {
    const rows = stats.rows;
    const mult = try allocator.alloc(f32, rows);
    errdefer allocator.free(mult);
    const best_m = try allocator.alloc(f32, rows);
    defer allocator.free(best_m);
    @memset(mult, 1.0);
    @memset(best_m, 1.0);

    const valMse = struct {
        fn eval(a: []const f64, b: []const f64, c: []const f64, m: []const f32, n: usize) f64 {
            if (n == 0 or a.len == 0) return 0.0;
            var s: f64 = 0.0;
            for (a, b, c, m) |ai, bi, ci, mi| {
                const mf: f64 = mi;
                s += mf * mf * ai - 2.0 * mf * bi + ci;
            }
            return s / @as(f64, @floatFromInt(n * a.len));
        }
    }.eval;

    const ptq_mse = valMse(stats.a_va, stats.b_va, stats.c_va, mult, stats.n_va);
    var best_val_mse = ptq_mse;
    var best_step: usize = 0;

    if (steps > 0 and stats.n_tr > 0) {
        const adam_m = try allocator.alloc(f64, rows);
        defer allocator.free(adam_m);
        const adam_v = try allocator.alloc(f64, rows);
        defer allocator.free(adam_v);
        @memset(adam_m, 0.0);
        @memset(adam_v, 0.0);
        const beta1: f64 = 0.9;
        const beta2: f64 = 0.999;
        const eps: f64 = 1e-8;
        const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(stats.n_tr));
        const reg_f: f64 = l2_reg;
        const eff_eval = @max(@as(usize, 1), eval_every);

        for (1..steps + 1) |step| {
            const bc1 = 1.0 - std.math.pow(f64, beta1, @floatFromInt(step));
            const bc2 = 1.0 - std.math.pow(f64, beta2, @floatFromInt(step));
            // Cosine decay from lr -> 0.1 * lr.
            const t_frac: f64 = @as(f64, @floatFromInt(step - 1)) / @as(f64, @floatFromInt(@max(@as(usize, 1), steps)));
            const cur_lr = lr * (0.1 + 0.45 * (1.0 + @cos(std.math.pi * t_frac)));
            for (0..rows) |r| {
                const mf: f64 = mult[r];
                const g = 2.0 * (mf * stats.a_tr[r] - stats.b_tr[r]) * inv_n + 2.0 * reg_f * (mf - 1.0);
                adam_m[r] = beta1 * adam_m[r] + (1.0 - beta1) * g;
                adam_v[r] = beta2 * adam_v[r] + (1.0 - beta2) * g * g;
                const mh = adam_m[r] / bc1;
                const vh = adam_v[r] / bc2;
                const nxt = std.math.clamp(mf - cur_lr * mh / (@sqrt(vh) + eps), SCALE_MULT_MIN, SCALE_MULT_MAX);
                mult[r] = @floatCast(nxt);
            }
            if ((step % eff_eval) == 0 or step == steps) {
                const vm = valMse(stats.a_va, stats.b_va, stats.c_va, mult, stats.n_va);
                if (vm < best_val_mse) {
                    best_val_mse = vm;
                    best_step = step;
                    @memcpy(best_m, mult);
                }
            }
        }
    }

    @memcpy(mult, best_m);
    var max_delta: f32 = 0.0;
    for (mult) |v| max_delta = @max(max_delta, @abs(v - 1.0));
    return .{
        .mult = mult,
        .ptq_mse = ptq_mse,
        .best_val_mse = best_val_mse,
        .best_step = best_step,
        .applied = (best_step > 0 and max_delta > 1e-6),
    };
}

/// Optimizes per-row `scale_mult[rows]` via AdamW so `x @ (W_q * diag(scale_mult))^T`
/// matches `target_y[n_train_rows, rows]` with L2 trust region toward `1.0`,
/// evaluating keep-best on disjoint `val_y[n_val_rows, rows]`.
fn tuneRowScaleMult(
    allocator: Allocator,
    y_q_train: []const f32,
    y_ref_train: []const f32,
    y_q_val: []const f32,
    y_ref_val: []const f32,
    n_train: usize,
    n_val: usize,
    rows: usize,
    steps: usize,
    lr: f64,
    l2_reg: f32,
    eval_every: usize,
) !ScaleMultResult {
    var stats = try RowScaleStats.init(allocator, rows);
    defer stats.deinit(allocator);
    stats.accumulateTrain(y_q_train, y_ref_train, n_train);
    stats.accumulateVal(y_q_val, y_ref_val, n_val);
    return tuneRowScaleMultFromStats(allocator, &stats, steps, lr, l2_reg, eval_every);
}

// ---------------------------------------------------------------------------
// Quantization + dequantization helper for one projection
// ---------------------------------------------------------------------------

pub fn cloneOutlierStrip(allocator: Allocator, src: hi2_v7.OutlierStripOwned) !?hi2_v7.OutlierStripOwned {
    if (src.k_out == 0) return null;
    const idx = try allocator.alloc(u16, src.idx.len);
    errdefer allocator.free(idx);
    const w = try allocator.alloc(i8, src.w.len);
    errdefer allocator.free(w);
    const sc = try allocator.alloc(u16, src.scale.len);
    errdefer allocator.free(sc);
    @memcpy(idx, src.idx);
    @memcpy(w, src.w);
    @memcpy(sc, src.scale);
    return .{ .k_out = src.k_out, .idx = idx, .w = w, .scale = sc };
}

const QuantizedProj = struct {
    prefix: []u8,
    blob: []align(64) u8,
    w_q_f32: []f32, // dequantized [rows * cols] matching hix2 forward (before scale_mult)
    scale_mult: ?[]f32 = null, // optional learned [rows] overlay applied ONLY to W_base
    outliers: ?hi2_v7.OutlierStripOwned = null, // kept unscaled when scale_mult is applied
    cid: u8 = 0,
    rows: usize,
    cols: usize,

    fn deinit(self: *QuantizedProj, allocator: Allocator) void {
        allocator.free(self.prefix);
        allocator.free(self.blob);
        allocator.free(self.w_q_f32);
        if (self.scale_mult) |sm| allocator.free(sm);
        if (self.outliers) |*o| o.deinit(allocator);
        self.* = undefined;
    }
};

fn quantizeOneProj(
    allocator: Allocator,
    prefix: []const u8,
    w_f32: []const f32,
    rows: usize,
    cols: usize,
    spec: g_cfg.ProjSpec,
    pre_h: ?*const hi2_v7_quant.PreFactoredInHessian,
    act_amax: ?[]const f32,
    act_rms: ?[]const f64,
    run_cfg: RunConfig,
) !QuantizedProj {
    try spec.validate(@intCast(rows), @intCast(cols));
    const use_gpu_viterbi = (run_cfg.trellis_batch_fn != null);
    const beam: u16 = if (run_cfg.beam_width > 0)
        run_cfg.beam_width
    else if (use_gpu_viterbi)
        128
    else
        hi2_v7_quant.DEFAULT_BEAM_WIDTH;

    var opts = hi2_v7_quant.QuantizeOptionsV7{
        .cid = spec.cid,
        .rot_in = spec.rot_in,
        .rot_out = spec.rot_out,
        .k_out = spec.k_out,
        .blk_k = spec.blk_k,
        .pre_h_in = pre_h,
        .act_amax = if (pre_h == null) act_amax else null,
        .act_rms = if (pre_h == null) act_rms else null,
        .dead_neuron_rms_thresh = if (pre_h == null) run_cfg.dead_thresh else 0.0,
        .beam_width = beam,
        .damp = run_cfg.damp,
        .scale_iters = run_cfg.scale_iters,
        .trellis_batch_fn = run_cfg.trellis_batch_fn,
        .trellis_batch_ctx = run_cfg.trellis_batch_ctx,
    };
    _ = &opts;

    var enc = try hi2_v7_quant.quantizeMatrixV7(allocator, opts, @intCast(rows), @intCast(cols), w_f32);
    defer enc.deinit(allocator);

    const blob = try buildHi2V7BlobBytes(allocator, enc);
    errdefer allocator.free(blob);

    const w_q_f64 = try hi2_v7_quant.dequantizeMatrixV7(allocator, enc);
    defer allocator.free(w_q_f64);
    const w_q_f32 = try allocator.alloc(f32, rows * cols);
    errdefer allocator.free(w_q_f32);
    for (w_q_f64, w_q_f32) |v, *o| o.* = @floatCast(v);

    var outliers_copy = try cloneOutlierStrip(allocator, enc.outliers);
    errdefer if (outliers_copy) |*o| o.deinit(allocator);

    return .{
        .prefix = try allocator.dupe(u8, prefix),
        .blob = blob,
        .w_q_f32 = w_q_f32,
        .outliers = outliers_copy,
        .cid = spec.cid,
        .rows = rows,
        .cols = cols,
    };
}

// ---------------------------------------------------------------------------
// Export helpers (layer shard, static shard, sidecars, config.json, index)
// ---------------------------------------------------------------------------

fn writeLayerShard(
    allocator: Allocator,
    io: std.Io,
    out_dir: []const u8,
    layer_idx: usize,
    layer_prefix: []const u8,
    norm_names: [4][]const u8,
    norm_raw: [4][]const u8,
    norm_dtypes: [4][]const u8,
    norm_shapes: [4][]const usize,
    projs: []const QuantizedProj,
) !u64 {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var fields = std.ArrayList(sw.Field).empty;
    var total_blob_bytes: u64 = 0;

    for (0..4) |ni| {
        const sh = try arena.dupe(usize, norm_shapes[ni]);
        try fields.append(arena, .{
            .name = try arena.dupe(u8, norm_names[ni]),
            .dtype = try arena.dupe(u8, norm_dtypes[ni]),
            .shape = sh,
            .data = norm_raw[ni],
        });
    }

    for (projs) |p| {
        const bname = try std.fmt.allocPrint(arena, "{s}.hi2v7blob", .{p.prefix});
        const bshape = try arena.dupe(usize, &.{p.blob.len});
        try fields.append(arena, .{
            .name = bname,
            .dtype = "U8",
            .shape = bshape,
            .data = p.blob,
        });
        total_blob_bytes += p.blob.len;
        if (p.scale_mult) |sm| {
            const sname = try std.fmt.allocPrint(arena, "{s}.hi2v7_scale_mult", .{p.prefix});
            const sshape = try arena.dupe(usize, &.{sm.len});
            try fields.append(arena, .{
                .name = sname,
                .dtype = "F32",
                .shape = sshape,
                .data = std.mem.sliceAsBytes(sm),
            });
            total_blob_bytes += sm.len * @sizeOf(f32);
        }
    }
    _ = layer_prefix;

    const shard_name = try std.fmt.allocPrint(arena, "model-layer-{d:0>2}.safetensors", .{layer_idx});
    const final_path = try std.fs.path.join(arena, &.{ out_dir, shard_name });
    const tmp_path = try std.fmt.allocPrint(arena, "{s}.tmp", .{final_path});
    try sw.write(arena, io, tmp_path, fields.items);
    try std.Io.Dir.rename(std.Io.Dir.cwd(), tmp_path, std.Io.Dir.cwd(), final_path, io);
    return total_blob_bytes;
}

fn exportStaticShard(
    allocator: Allocator,
    io: std.Io,
    sr: *shards.SourceReader,
    out_dir: []const u8,
    cfg: g_cfg.Config,
    run_cfg: RunConfig,
) !u64 {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const emb_name = detectEmbedName(sr) orelse return error.MissingEmbedTokens;
    const fn_name = detectFinalNormName(sr) orelse return error.MissingFinalNorm;
    const head_name = detectLmHeadName(sr) orelse return error.MissingLmHead;

    const emb_f = sr.getField(emb_name).?;
    const emb_raw = try sr.readField(allocator, emb_f);
    defer allocator.free(emb_raw);

    const fn_f = sr.getField(fn_name).?;
    const fn_raw = try sr.readField(allocator, fn_f);
    defer allocator.free(fn_raw);

    const head_f = sr.getField(head_name).?;
    const head_raw = try sr.readField(allocator, head_f);
    defer allocator.free(head_raw);
    const head_f32 = try decodeToF32(allocator, head_f.dtype, head_raw);
    defer allocator.free(head_f32);

    const head_spec = g_cfg.resolveProjSpec(run_cfg.recipe, run_cfg.overrides, .edge, .lm_head);
    var head_q = try quantizeOneProj(
        allocator,
        if (std.mem.endsWith(u8, head_name, ".weight")) head_name[0 .. head_name.len - ".weight".len] else "lm_head",
        head_f32,
        cfg.vocab_size,
        cfg.hidden_size,
        head_spec,
        null,
        null,
        null,
        run_cfg,
    );
    defer head_q.deinit(allocator);

    var fields = std.ArrayList(sw.Field).empty;
    try fields.append(arena, .{
        .name = try arena.dupe(u8, emb_name),
        .dtype = emb_f.dtype,
        .shape = try arena.dupe(usize, emb_f.shape),
        .data = emb_raw,
    });
    try fields.append(arena, .{
        .name = try arena.dupe(u8, fn_name),
        .dtype = fn_f.dtype,
        .shape = try arena.dupe(usize, fn_f.shape),
        .data = fn_raw,
    });
    const hb_name = if (std.mem.startsWith(u8, head_name, "model.language_model.lm_head"))
        "model.language_model.lm_head.hi2v7blob"
    else
        "lm_head.hi2v7blob";
    try fields.append(arena, .{
        .name = hb_name,
        .dtype = "U8",
        .shape = try arena.dupe(usize, &.{head_q.blob.len}),
        .data = head_q.blob,
    });

    const out_path = try std.fs.path.join(arena, &.{ out_dir, "static.safetensors" });
    try sw.write(arena, io, out_path, fields.items);
    return head_q.blob.len;
}

const SIDECAR_FILES = [_][]const u8{
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "generation_config.json",
    "vocab.json",
    "merges.txt",
    "LICENSE",
    "USAGE_POLICY.md",
};

pub fn copyGlimmerSidecars(allocator: Allocator, io: std.Io, model_dir: []const u8, out_dir: []const u8) !usize {
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    var copied: usize = 0;
    for (SIDECAR_FILES) |fnm| {
        const sp = try std.fs.path.join(allocator, &.{ model_dir, fnm });
        defer allocator.free(sp);
        if (!fileExists(io, sp)) continue;
        const dp = try std.fs.path.join(allocator, &.{ out_dir, fnm });
        defer allocator.free(dp);
        try copyFileVerbatim(io, sp, dp);
        copied += 1;
    }
    return copied;
}

pub fn writeQuantizedConfigJson(
    allocator: Allocator,
    io: std.Io,
    src_cfg_bytes: []const u8,
    out_dir: []const u8,
    recipe: g_cfg.Recipe,
    overrides: g_cfg.RecipeOverrides,
    fp: g_cfg.FootprintSummary,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var parsed = try std.json.parseFromSlice(std.json.Value, arena, src_cfg_bytes, .{});
    if (parsed.value != .object) return error.InvalidGlimmerConfig;
    const root = &parsed.value.object;

    const lm_head_spec = g_cfg.resolveProjSpec(recipe, overrides, .edge, .lm_head);
    const kv_spec = g_cfg.resolveProjSpec(recipe, overrides, .interior_swa, .k_proj);
    const lm_head_name = (try hi2_v7.codeSpecV7(lm_head_spec.cid)).name;
    const kv_name = (try hi2_v7.codeSpecV7(kv_spec.cid)).name;
    const lm_head_dtype = try std.fmt.allocPrint(arena, "hi2v7_{s}", .{lm_head_name});
    const kv_proj_dtype = try std.fmt.allocPrint(arena, "hi2v7_{s}", .{kv_name});

    var qc_obj: std.json.ObjectMap = .empty;
    try qc_obj.put(arena, "quant_method", .{ .string = "hi2" });
    try qc_obj.put(arena, "format_version", .{ .string = "7.0" });
    try qc_obj.put(arena, "recipe", .{ .string = recipe.name() });
    try qc_obj.put(arena, "avg_gpu_bpw", .{ .float = fp.avg_gpu_bpw });
    try qc_obj.put(arena, "gpu_bytes_est", .{ .integer = @intCast(fp.gpu_bytes) });
    try qc_obj.put(arena, "host_embed_bytes", .{ .integer = @intCast(fp.host_embed_bytes) });
    try qc_obj.put(arena, "embed_dtype", .{ .string = "bfloat16" });
    try qc_obj.put(arena, "lm_head_dtype", .{ .string = lm_head_dtype });
    try qc_obj.put(arena, "kv_proj_dtype", .{ .string = kv_proj_dtype });
    try qc_obj.put(arena, "blob_format", .{ .string = "HI2BLOB7" });
    try root.put(arena, "quantization_config", .{ .object = qc_obj });

    var out = std.Io.Writer.Allocating.init(arena);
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

pub fn writeSafetensorsIndex(allocator: Allocator, io: std.Io, out_dir: []const u8) !usize {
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
    const Entry = struct { key: []u8, shard: []const u8 };
    var wm_entries = std.ArrayList(Entry).empty;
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
    const f_out = try createFileFlex(io, idx_path, .{ .truncate = true });
    defer f_out.close(io);
    try f_out.writeStreamingAll(io, out.written());
    return wm_entries.items.len;
}

fn readProgressCompletedLayers(allocator: Allocator, io: std.Io, scratch_dir: []const u8) !usize {
    const p = try std.fs.path.join(allocator, &.{ scratch_dir, "qad_progress.json" });
    defer allocator.free(p);
    if (!fileExists(io, p)) return 0;
    const f = try openFileFlex(io, p, .{});
    defer f.close(io);
    var fr = f.reader(io, &.{});
    const raw = fr.interface.allocRemaining(allocator, .limited(1024 * 1024)) catch return 0;
    defer allocator.free(raw);
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, raw, .{}) catch return 0;
    defer parsed.deinit();
    if (parsed.value != .object) return 0;
    const cv = parsed.value.object.get("completed_layers") orelse return 0;
    return if (cv == .integer and cv.integer >= 0) @intCast(cv.integer) else 0;
}

fn writeProgressCompletedLayers(allocator: Allocator, io: std.Io, scratch_dir: []const u8, completed: usize) !void {
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);
    const p = try std.fs.path.join(allocator, &.{ scratch_dir, "qad_progress.json" });
    defer allocator.free(p);
    const tmp = try std.fmt.allocPrint(allocator, "{s}.tmp", .{p});
    defer allocator.free(tmp);
    const body = try std.fmt.allocPrint(allocator, "{{\"completed_layers\":{d}}}\n", .{completed});
    defer allocator.free(body);
    const f = try createFileFlex(io, tmp, .{ .truncate = true });
    try f.writeStreamingAll(io, body);
    f.close(io);
    try std.Io.Dir.rename(std.Io.Dir.cwd(), tmp, std.Io.Dir.cwd(), p, io);
}

// ---------------------------------------------------------------------------
// 6-pillar held-out eval gate (teacher BF16 vs student HI2 v7 logits)
// ---------------------------------------------------------------------------

fn updateSixPillarRow(
    base_row: []const f32,
    quant_row: []const f32,
    target_tok: u32,
    probs_b: []f64,
    probs_q: []f64,
    top5_b: *[5]usize,
    top5_q: *[5]usize,
    stats: *SixPillarStats,
    sum_nll_b: *f64,
    sum_nll_q: *f64,
    top1_hit: *usize,
    top5_hit: *usize,
    conf_flip: *usize,
    hm_flip: *usize,
    hp_flip: *usize,
) void {
    const v = base_row.len;
    var mb: f64 = -std.math.inf(f64);
    var mq: f64 = -std.math.inf(f64);
    for (base_row, quant_row) |bv, qv| {
        mb = @max(mb, @as(f64, bv));
        mq = @max(mq, @as(f64, qv));
    }
    var sb: f64 = 0.0;
    var sq: f64 = 0.0;
    for (base_row, quant_row, 0..) |bv, qv, j| {
        const eb = @exp(@as(f64, bv) - mb);
        const eq = @exp(@as(f64, qv) - mq);
        probs_b[j] = eb;
        probs_q[j] = eq;
        sb += eb;
        sq += eq;
    }
    const inv_b = 1.0 / sb;
    const inv_q = 1.0 / sq;
    var kld: f64 = 0.0;
    var tb_vals: [5]f64 = @splat(-1.0);
    var tq_vals: [5]f64 = @splat(-1.0);
    @memset(top5_b, 0);
    @memset(top5_q, 0);

    for (0..v) |j| {
        const pb = probs_b[j] * inv_b;
        const pq = probs_q[j] * inv_q;
        if (pb > 1e-18) kld += pb * @log(pb / @max(pq, 1e-18));
        if (pb > tb_vals[4]) {
            var pos: usize = 4;
            while (pos > 0 and pb > tb_vals[pos - 1]) : (pos -= 1) {
                tb_vals[pos] = tb_vals[pos - 1];
                top5_b[pos] = top5_b[pos - 1];
            }
            tb_vals[pos] = pb;
            top5_b[pos] = j;
        }
        if (pq > tq_vals[4]) {
            var pos: usize = 4;
            while (pos > 0 and pq > tq_vals[pos - 1]) : (pos -= 1) {
                tq_vals[pos] = tq_vals[pos - 1];
                top5_q[pos] = top5_q[pos - 1];
            }
            tq_vals[pos] = pq;
            top5_q[pos] = j;
        }
    }

    const tgt: usize = @min(@as(usize, target_tok), v - 1);
    sum_nll_b.* -= @log(@max(probs_b[tgt] * inv_b, 1e-18));
    sum_nll_q.* -= @log(@max(probs_q[tgt] * inv_q, 1e-18));
    stats.mean_kld += kld;
    stats.n_tokens += 1;

    const flip = (top5_b[0] != top5_q[0]);
    if (!flip) top1_hit.* += 1;
    var in5 = false;
    for (top5_q) |qj| {
        if (qj == top5_b[0]) {
            in5 = true;
            break;
        }
    }
    if (in5) top5_hit.* += 1;
    if (flip) {
        if (tb_vals[0] >= 0.5) conf_flip.* += 1;
        if (tb_vals[0] - tb_vals[1] >= 0.25) hm_flip.* += 1;
        if (tb_vals[0] >= 0.8) hp_flip.* += 1;
    }
}

fn evalFinalSixPillars(
    allocator: Allocator,
    cfg: g_cfg.Config,
    h_teacher: *Bf16CalibStore,
    h_quant: *Bf16CalibStore,
    eval_seqs_ids: []const []const u32,
    final_norm: []const f32,
    lm_head_f32: []const f32,
    lm_head_q_f32: []const f32,
    train_offset: usize,
) !SixPillarStats {
    const H = cfg.hidden_size;
    const V = cfg.vocab_size;
    const S = h_teacher.seq_len;
    var stats = SixPillarStats{};
    if (eval_seqs_ids.len == 0 or S < 2) return stats;

    const xt = try allocator.alloc(f32, S * H);
    defer allocator.free(xt);
    const xq = try allocator.alloc(f32, S * H);
    defer allocator.free(xq);
    const nt = try allocator.alloc(f32, S * H);
    defer allocator.free(nt);
    const nq = try allocator.alloc(f32, S * H);
    defer allocator.free(nq);
    // Chunk vocab logits to keep peak RAM bounded even at V=202048.
    const chunk_t: usize = @max(@as(usize, 1), @min(S - 1, 16));
    const lb = try allocator.alloc(f32, chunk_t * V);
    defer allocator.free(lb);
    const lq = try allocator.alloc(f32, chunk_t * V);
    defer allocator.free(lq);
    const pb = try allocator.alloc(f64, V);
    defer allocator.free(pb);
    const pq = try allocator.alloc(f64, V);
    defer allocator.free(pq);

    var sum_nll_b: f64 = 0.0;
    var sum_nll_q: f64 = 0.0;
    var top1_hit: usize = 0;
    var top5_hit: usize = 0;
    var conf_flip: usize = 0;
    var hm_flip: usize = 0;
    var hp_flip: usize = 0;
    var top5_b: [5]usize = undefined;
    var top5_q: [5]usize = undefined;

    for (eval_seqs_ids, 0..) |ids, ei| {
        const idx = train_offset + ei;
        try h_teacher.readSeqInto(idx, xt);
        try h_quant.readSeqInto(idx, xq);
        rmsNormRows(xt, final_norm, S, H, cfg.rms_norm_eps, nt);
        rmsNormRows(xq, final_norm, S, H, cfg.rms_norm_eps, nq);
        var pos: usize = 0;
        while (pos < S - 1) : (pos += chunk_t) {
            const mt = @min(chunk_t, (S - 1) - pos);
            gemmMtF32(nt[pos * H ..][0 .. mt * H], lm_head_f32, mt, V, H, lb[0 .. mt * V]);
            gemmMtF32(nq[pos * H ..][0 .. mt * H], lm_head_q_f32, mt, V, H, lq[0 .. mt * V]);
            applyOutputSoftcap(lb[0 .. mt * V], cfg);
            applyOutputSoftcap(lq[0 .. mt * V], cfg);
            for (0..mt) |row| {
                updateSixPillarRow(
                    lb[row * V ..][0..V],
                    lq[row * V ..][0..V],
                    ids[pos + row + 1],
                    pb,
                    pq,
                    &top5_b,
                    &top5_q,
                    &stats,
                    &sum_nll_b,
                    &sum_nll_q,
                    &top1_hit,
                    &top5_hit,
                    &conf_flip,
                    &hm_flip,
                    &hp_flip,
                );
            }
        }
    }

    if (stats.n_tokens > 0) {
        const inv_n = 1.0 / @as(f64, @floatFromInt(stats.n_tokens));
        stats.mean_kld *= inv_n;
        stats.ppl_base = @exp(sum_nll_b * inv_n);
        stats.ppl_quant = @exp(sum_nll_q * inv_n);
        stats.ppl_ratio = stats.ppl_quant / @max(stats.ppl_base, 1e-12);
        stats.top1_agree = @as(f64, @floatFromInt(top1_hit)) * inv_n;
        stats.top5_agree = @as(f64, @floatFromInt(top5_hit)) * inv_n;
        stats.conf_flip_rate = @as(f64, @floatFromInt(conf_flip)) * inv_n;
        stats.hm_flip_rate = @as(f64, @floatFromInt(hm_flip)) * inv_n;
        stats.hp_flip_rate = @as(f64, @floatFromInt(hp_flip)) * inv_n;
    }
    return stats;
}

// ---------------------------------------------------------------------------
// Real corpus tokenization (stratified 15-domain splits with strict held-out tail)
// ---------------------------------------------------------------------------

fn loadTokenizedSplits(
    allocator: Allocator,
    io: std.Io,
    model_dir: []const u8,
    corpus_path: []const u8,
    corpus_paths: calib_m.CorpusPaths,
    prov: *const calib_m.Provenance,
    n_train: usize,
    n_eval: usize,
    seq_len: usize,
) !struct { train: [][]u32, eval: [][]u32 } {
    const tok_path = try std.fs.path.join(allocator, &.{ model_dir, "tokenizer.json" });
    defer allocator.free(tok_path);
    var tok = try tok_mod.BpeTokenizer.loadFromFile(allocator, tok_path);
    defer tok.deinit();

    // Prefer true 15-domain stratified sampling with strict per-category 10% disjoint eval tail
    // whenever `categories/<domain>.txt` files exist alongside the corpus bundle.
    var has_cats = true;
    for (0..calib_m.DOMAIN_WEIGHTS.len) |ci| {
        const cp = try prov.categoryFilePath(allocator, corpus_paths, ci);
        defer allocator.free(cp);
        if (!fileExists(io, cp)) {
            has_cats = false;
            break;
        }
    }

    if (has_cats) {
        var train_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
        var eval_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
        calib_m.allocateDomainQuotas(n_train, &train_quotas);
        calib_m.allocateDomainQuotas(n_eval, &eval_quotas);

        var train_list = std.ArrayList([]u32).empty;
        errdefer {
            for (train_list.items) |s| allocator.free(s);
            train_list.deinit(allocator);
        }
        var eval_list = std.ArrayList([]u32).empty;
        errdefer {
            for (eval_list.items) |s| allocator.free(s);
            eval_list.deinit(allocator);
        }

        for (0..calib_m.DOMAIN_WEIGHTS.len) |ci| {
            const nt = train_quotas[ci];
            const ne = eval_quotas[ci];
            if (nt == 0 and ne == 0) continue;
            const cp = try prov.categoryFilePath(allocator, corpus_paths, ci);
            defer allocator.free(cp);
            const cf = try openFileFlex(io, cp, .{});
            defer cf.close(io);
            var fr = cf.reader(io, &.{});
            const text = fr.interface.allocRemaining(allocator, .limited(64 * 1024 * 1024)) catch |err| switch (err) {
                error.ReadFailed => return fr.err.?,
                else => |e| return e,
            };
            defer allocator.free(text);
            const ids = try tok.encode(allocator, text, false);
            defer allocator.free(ids);

            const tail_cut_pct: usize = @intFromFloat(@as(f64, @floatFromInt(ids.len)) * (1.0 - calib_m.EVAL_TAIL_FRAC));
            const eval_need = ne * seq_len;
            const eval_start = if (ids.len >= eval_need) @min(tail_cut_pct, ids.len - eval_need) else return error.CorpusTooSmall;
            if (eval_start < nt * seq_len) return error.CorpusTooSmall;

            if (nt > 0) {
                const stride: usize = if (nt > 1) (eval_start - seq_len) / (nt - 1) else 0;
                for (0..nt) |wi| {
                    const off = @min(wi * stride, eval_start - seq_len);
                    try train_list.append(allocator, try allocator.dupe(u32, ids[off .. off + seq_len]));
                }
            }
            if (ne > 0) {
                const ev_avail = ids.len - eval_start;
                const stride: usize = if (ne > 1) (ev_avail - seq_len) / (ne - 1) else 0;
                for (0..ne) |wi| {
                    const off = eval_start + @min(wi * stride, ev_avail - seq_len);
                    try eval_list.append(allocator, try allocator.dupe(u32, ids[off .. off + seq_len]));
                }
            }
        }
        return .{
            .train = try train_list.toOwnedSlice(allocator),
            .eval = try eval_list.toOwnedSlice(allocator),
        };
    }

    const cf = try openFileFlex(io, corpus_path, .{});
    defer cf.close(io);
    var fr = cf.reader(io, &.{});
    const text = fr.interface.allocRemaining(allocator, .limited(256 * 1024 * 1024)) catch |err| switch (err) {
        error.ReadFailed => return fr.err.?,
        else => |e| return e,
    };
    defer allocator.free(text);

    const all_ids = try tok.encode(allocator, text, false);
    defer allocator.free(all_ids);
    const need_tok = (n_train + n_eval) * seq_len;
    if (all_ids.len < need_tok) return error.CorpusTooSmall;

    const eval_start = all_ids.len - n_eval * seq_len;
    const train_avail = eval_start;
    if (train_avail < n_train * seq_len) return error.CorpusTooSmall;

    const train = try allocator.alloc([]u32, n_train);
    var t_done: usize = 0;
    errdefer {
        for (train[0..t_done]) |s| allocator.free(s);
        allocator.free(train);
    }
    const stride: usize = if (n_train > 1) (train_avail - seq_len) / (n_train - 1) else 0;
    while (t_done < n_train) : (t_done += 1) {
        const off = @min(t_done * stride, train_avail - seq_len);
        train[t_done] = try allocator.dupe(u32, all_ids[off .. off + seq_len]);
    }

    const eval = try allocator.alloc([]u32, n_eval);
    var e_done: usize = 0;
    errdefer {
        for (eval[0..e_done]) |s| allocator.free(s);
        allocator.free(eval);
    }
    while (e_done < n_eval) : (e_done += 1) {
        const off = eval_start + e_done * seq_len;
        eval[e_done] = try allocator.dupe(u32, all_ids[off .. off + seq_len]);
    }
    return .{ .train = train, .eval = eval };
}

fn freeSplits(allocator: Allocator, train: [][]u32, eval: [][]u32) void {
    for (train) |s| allocator.free(s);
    allocator.free(train);
    for (eval) |s| allocator.free(s);
    allocator.free(eval);
}

// ---------------------------------------------------------------------------
// End-to-end streaming pipeline
// ---------------------------------------------------------------------------

pub fn runGlimmerPipeline(
    allocator: Allocator,
    io: std.Io,
    model_dir: []const u8,
    corpus_path: []const u8,
    out_dir: []const u8,
    scratch_dir: []const u8,
    manifest_sha: []const u8,
    train_seqs: usize,
    eval_seqs: usize,
    seq_len: usize,
    run_cfg: RunConfig,
    report_path_opt: ?[]const u8,
) !void {
    if (run_cfg.enforce_token_floor) {
        try calib_m.enforceTokenFloor(train_seqs * seq_len, false);
    }
    if (run_cfg.final_kl) {
        qad_eval.warnFinalKlOptIn("--final-kl");
    }

    // Parse & validate model config.
    const cfg_path = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
    defer allocator.free(cfg_path);
    const cf = try openFileFlex(io, cfg_path, .{});
    defer cf.close(io);
    var cfr = cf.reader(io, &.{});
    const cfg_bytes = cfr.interface.allocRemaining(allocator, .limited(16 * 1024 * 1024)) catch |err| switch (err) {
        error.ReadFailed => return cfr.err.?,
        else => |e| return e,
    };
    defer allocator.free(cfg_bytes);
    const cfg = try g_cfg.parseConfigJson(allocator, cfg_bytes);
    const fp = try g_cfg.estimateFootprint(cfg, run_cfg.recipe, run_cfg.overrides);

    const n_layers_run = if (run_cfg.max_layers > 0) @min(run_cfg.max_layers, cfg.num_hidden_layers) else cfg.num_hidden_layers;
    const total_seqs = train_seqs + eval_seqs;
    const H = cfg.hidden_size;
    const I = cfg.intermediate_size;
    const Q = cfg.qDim();
    const KV = cfg.kvDim();

    // Warn loudly if any resolved codec is not natively supported on unmodified hix2 main.
    for (0..n_layers_run) |li| {
        const lr = cfg.layerRole(li);
        inline for (.{ g_cfg.ProjRole.q_proj, g_cfg.ProjRole.k_proj, g_cfg.ProjRole.v_proj, g_cfg.ProjRole.gate_proj, g_cfg.ProjRole.o_proj, g_cfg.ProjRole.mlp_gate, g_cfg.ProjRole.mlp_up, g_cfg.ProjRole.mlp_down }) |pr| {
            const sp = g_cfg.resolveProjSpec(run_cfg.recipe, run_cfg.overrides, lr, pr);
            if (!g_cfg.isCodecSupportedOnHix2Main(sp.cid)) {
                std.debug.print("qad-glimmer: WARNING layer {d} {s} uses cid={d} which requires companion hix2 kernel support\n", .{ li, @tagName(pr), sp.cid });
            }
        }
    }

    var corpus_paths = try calib_m.resolveCorpusPaths(allocator, corpus_path);
    defer corpus_paths.deinit(allocator);
    var prov = try calib_m.verifyCorpusBundle(allocator, io, corpus_path, corpus_paths, manifest_sha);
    defer prov.deinit(allocator);

    var sr = try shards.SourceReader.open(allocator, io, model_dir, .{});
    defer sr.deinit();
    const layer_prefix = detectLayerPrefix(&sr);
    const emb_name = detectEmbedName(&sr) orelse return error.MissingEmbedTokens;

    const splits = try loadTokenizedSplits(allocator, io, model_dir, corpus_path, corpus_paths, &prov, train_seqs, eval_seqs, seq_len);
    defer freeSplits(allocator, splits.train, splits.eval);

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    try std.Io.Dir.cwd().createDirPath(io, scratch_dir);

    const store_a_path = try std.fs.path.join(allocator, &.{ scratch_dir, "act_a.bf16" });
    defer allocator.free(store_a_path);
    const store_b_path = try std.fs.path.join(allocator, &.{ scratch_dir, "act_b.bf16" });
    defer allocator.free(store_b_path);
    const t_store_a_path = try std.fs.path.join(allocator, &.{ scratch_dir, "teach_a.bf16" });
    defer allocator.free(t_store_a_path);
    const t_store_b_path = try std.fs.path.join(allocator, &.{ scratch_dir, "teach_b.bf16" });
    defer allocator.free(t_store_b_path);

    const resume_from: usize = if (run_cfg.resume_run) try readProgressCompletedLayers(allocator, io, scratch_dir) else 0;
    const start_layer = @min(resume_from, n_layers_run);

    var store_in = if (start_layer > 0 and fileExists(io, if ((start_layer & 1) == 0) store_a_path else store_b_path))
        try Bf16CalibStore.openExisting(allocator, io, if ((start_layer & 1) == 0) store_a_path else store_b_path, total_seqs, seq_len, H)
    else
        try Bf16CalibStore.initFile(allocator, io, store_a_path, total_seqs, seq_len, H);
    defer store_in.deinit();

    var store_out = try Bf16CalibStore.initFile(allocator, io, if ((start_layer & 1) == 0) store_b_path else store_a_path, total_seqs, seq_len, H);
    defer store_out.deinit();

    const track_teacher = (!run_cfg.skip_eval or run_cfg.final_kl);
    var t_in: ?Bf16CalibStore = null;
    var t_out: ?Bf16CalibStore = null;
    defer if (t_in) |*s| s.deinit();
    defer if (t_out) |*s| s.deinit();
    if (track_teacher) {
        t_in = if (start_layer > 0 and fileExists(io, if ((start_layer & 1) == 0) t_store_a_path else t_store_b_path))
            try Bf16CalibStore.openExisting(allocator, io, if ((start_layer & 1) == 0) t_store_a_path else t_store_b_path, total_seqs, seq_len, H)
        else
            try Bf16CalibStore.initFile(allocator, io, t_store_a_path, total_seqs, seq_len, H);
        t_out = try Bf16CalibStore.initFile(allocator, io, if ((start_layer & 1) == 0) t_store_b_path else t_store_a_path, total_seqs, seq_len, H);
    }

    // Seed initial post-embed RMSNorm activations when starting fresh.
    if (start_layer == 0) {
        const emb_f = sr.getField(emb_name).?;
        const emb_raw = try sr.readField(allocator, emb_f);
        defer allocator.free(emb_raw);
        const emb_row = try allocator.alloc(f32, H);
        defer allocator.free(emb_row);
        const seq_buf = try allocator.alloc(f32, seq_len * H);
        defer allocator.free(seq_buf);

        for (0..total_seqs) |si| {
            const ids = if (si < train_seqs) splits.train[si] else splits.eval[si - train_seqs];
            for (ids, 0..) |tok, t| {
                const tok_idx: usize = @min(@as(usize, tok), cfg.vocab_size - 1);
                const off = tok_idx * H;
                if (std.mem.eql(u8, emb_f.dtype, "BF16")) {
                    for (0..H) |c| emb_row[c] = bf16ToF32(std.mem.readInt(u16, emb_raw[(off + c) * 2 ..][0..2], .little));
                } else if (std.mem.eql(u8, emb_f.dtype, "F32")) {
                    @memcpy(emb_row, std.mem.bytesAsSlice(f32, emb_raw[off * 4 ..][0 .. H * 4]));
                } else if (std.mem.eql(u8, emb_f.dtype, "F16")) {
                    for (0..H) |c| {
                        const h: f16 = @bitCast(std.mem.readInt(u16, emb_raw[(off + c) * 2 ..][0..2], .little));
                        emb_row[c] = @floatCast(h);
                    }
                } else return error.UnsupportedWeightDType;
                rmsNormRows(emb_row, null, 1, H, cfg.rms_norm_eps, seq_buf[t * H ..][0..H]);
            }
            try store_in.writeSeq(si, seq_buf);
            if (t_in) |*ti| try ti.writeSeq(si, seq_buf);
        }
    }

    const reports = try allocator.alloc(LayerReport, n_layers_run);
    defer allocator.free(reports);
    for (0..n_layers_run) |li| {
        reports[li] = .{
            .layer_idx = li,
            .is_full_attn = cfg.isFullAttentionLayer(li),
            .resumed = (li < start_layer),
        };
    }

    // Reusable per-sequence scratch buffers.
    const x_seq = try allocator.alloc(f32, seq_len * H);
    defer allocator.free(x_seq);
    const hn = try allocator.alloc(f32, seq_len * H);
    defer allocator.free(hn);
    const h_mid = try allocator.alloc(f32, seq_len * H);
    defer allocator.free(h_mid);
    const q_buf = try allocator.alloc(f32, seq_len * Q);
    defer allocator.free(q_buf);
    const k_buf = try allocator.alloc(f32, seq_len * KV);
    defer allocator.free(k_buf);
    const v_buf = try allocator.alloc(f32, seq_len * KV);
    defer allocator.free(v_buf);
    const g_buf = try allocator.alloc(f32, seq_len * Q);
    defer allocator.free(g_buf);
    const attn_o = try allocator.alloc(f32, seq_len * Q);
    defer allocator.free(attn_o);
    const o_buf = try allocator.alloc(f32, seq_len * H);
    defer allocator.free(o_buf);
    const mg_buf = try allocator.alloc(f32, seq_len * I);
    defer allocator.free(mg_buf);
    const mu_buf = try allocator.alloc(f32, seq_len * I);
    defer allocator.free(mu_buf);
    const mh_buf = try allocator.alloc(f32, seq_len * I);
    defer allocator.free(mh_buf);

    // Block-diagonal input Hessians + amax + sq_sum (reused every layer).
    const blk_k: usize = 128;
    const h_attn = try allocator.alloc(f64, (H / blk_k) * blk_k * blk_k);
    defer allocator.free(h_attn);
    const amax_attn = try allocator.alloc(f32, H);
    defer allocator.free(amax_attn);
    const sq_attn = try allocator.alloc(f64, H);
    defer allocator.free(sq_attn);

    const h_oproj = try allocator.alloc(f64, (Q / blk_k) * blk_k * blk_k);
    defer allocator.free(h_oproj);
    const amax_oproj = try allocator.alloc(f32, Q);
    defer allocator.free(amax_oproj);
    const sq_oproj = try allocator.alloc(f64, Q);
    defer allocator.free(sq_oproj);

    const h_mlp = try allocator.alloc(f64, (H / blk_k) * blk_k * blk_k);
    defer allocator.free(h_mlp);
    const amax_mlp = try allocator.alloc(f32, H);
    defer allocator.free(amax_mlp);
    const sq_mlp = try allocator.alloc(f64, H);
    defer allocator.free(sq_mlp);

    const h_down = try allocator.alloc(f64, (I / blk_k) * blk_k * blk_k);
    defer allocator.free(h_down);
    const amax_down = try allocator.alloc(f32, I);
    defer allocator.free(amax_down);
    const sq_down = try allocator.alloc(f64, I);
    defer allocator.free(sq_down);

    var nbuf: [256]u8 = undefined;
    var pbuf: [256]u8 = undefined;

    for (start_layer..n_layers_run) |li| {
        const lrole = cfg.layerRole(li);
        const theta = cfg.layerRopeTheta(li);
        const win_sz = cfg.layerWindow(li);

        const norm_suffixes = [4][]const u8{
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
        };
        var norm_names_own: [4][]u8 = undefined;
        var norm_raw_own: [4][]u8 = undefined;
        var norm_dtypes: [4][]const u8 = undefined;
        var norm_shapes: [4][]const usize = undefined;
        var norm_f32: [4][]f32 = undefined;
        defer for (0..4) |ni| {
            allocator.free(norm_names_own[ni]);
            allocator.free(norm_raw_own[ni]);
            allocator.free(norm_f32[ni]);
        };
        for (0..4) |ni| {
            norm_names_own[ni] = try std.fmt.allocPrint(allocator, "{s}{d}.{s}", .{ layer_prefix, li, norm_suffixes[ni] });
            const nf = sr.getField(norm_names_own[ni]) orelse return error.MissingNorm;
            norm_raw_own[ni] = try sr.readField(allocator, nf);
            norm_dtypes[ni] = nf.dtype;
            norm_shapes[ni] = nf.shape;
            norm_f32[ni] = try decodeToF32(allocator, nf.dtype, norm_raw_own[ni]);
            for (norm_f32[ni]) |*v| v.* += 1.0; // centered (w - 1) -> (1 + w)
        }

        const proj_suffixes = [8][]const u8{
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.gate_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        };
        const proj_roles = [8]g_cfg.ProjRole{ .q_proj, .k_proj, .v_proj, .gate_proj, .o_proj, .mlp_gate, .mlp_up, .mlp_down };
        const proj_dims = [8][2]usize{
            .{ Q, H }, .{ KV, H }, .{ KV, H }, .{ Q, H }, .{ H, Q }, .{ I, H }, .{ I, H }, .{ H, I },
        };

        var w_bf16_f32: [8][]f32 = undefined;
        var w_loaded: usize = 0;
        defer for (0..w_loaded) |pi| allocator.free(w_bf16_f32[pi]);
        while (w_loaded < 8) : (w_loaded += 1) {
            const wname = try std.fmt.bufPrint(&nbuf, "{s}{d}.{s}.weight", .{ layer_prefix, li, proj_suffixes[w_loaded] });
            w_bf16_f32[w_loaded] = try readF32Req(allocator, &sr, wname);
        }

        // Pass 1: accumulate exact input Hessians across train windows (using current h_q!).
        @memset(h_attn, 0.0);
        @memset(amax_attn, 0.0);
        @memset(sq_attn, 0.0);
        @memset(h_oproj, 0.0);
        @memset(amax_oproj, 0.0);
        @memset(sq_oproj, 0.0);
        @memset(h_mlp, 0.0);
        @memset(amax_mlp, 0.0);
        @memset(sq_mlp, 0.0);
        @memset(h_down, 0.0);
        @memset(amax_down, 0.0);
        @memset(sq_down, 0.0);

        for (0..train_seqs) |si| {
            try store_in.readSeqInto(si, x_seq);
            rmsNormRows(x_seq, norm_f32[0], seq_len, H, cfg.rms_norm_eps, hn);
            accumBlockHessian(hn, seq_len, H, blk_k, h_attn, amax_attn, sq_attn);

            gemmMtF32(hn, w_bf16_f32[0], seq_len, Q, H, q_buf);
            gemmMtF32(hn, w_bf16_f32[1], seq_len, KV, H, k_buf);
            gemmMtF32(hn, w_bf16_f32[2], seq_len, KV, H, v_buf);
            gemmMtF32(hn, w_bf16_f32[3], seq_len, Q, H, g_buf);
            qkPrepHeads(q_buf, k_buf, cfg, seq_len, 0, theta);
            try causalGqaGatedAttn(allocator, q_buf, k_buf, v_buf, g_buf, cfg, seq_len, win_sz, attn_o);
            accumBlockHessian(attn_o, seq_len, Q, blk_k, h_oproj, amax_oproj, sq_oproj);

            gemmMtF32(attn_o, w_bf16_f32[4], seq_len, H, Q, o_buf);
            @memcpy(h_mid, x_seq);
            rmsNormAddRows(o_buf, norm_f32[1], seq_len, H, cfg.post_norm_eps, h_mid);

            rmsNormRows(h_mid, norm_f32[2], seq_len, H, cfg.rms_norm_eps, hn);
            accumBlockHessian(hn, seq_len, H, blk_k, h_mlp, amax_mlp, sq_mlp);
            gemmMtF32(hn, w_bf16_f32[5], seq_len, I, H, mg_buf);
            gemmMtF32(hn, w_bf16_f32[6], seq_len, I, H, mu_buf);
            swiglu(mg_buf, mu_buf, mh_buf);
            accumBlockHessian(mh_buf, seq_len, I, blk_k, h_down, amax_down, sq_down);
        }

        // Factor shared input Hessians once per input space.
        const inv_toks = 1.0 / @as(f64, @floatFromInt(train_seqs * seq_len));
        for (sq_attn) |*v| v.* = @sqrt(v.* * inv_toks);
        for (sq_oproj) |*v| v.* = @sqrt(v.* * inv_toks);
        for (sq_mlp) |*v| v.* = @sqrt(v.* * inv_toks);
        for (sq_down) |*v| v.* = @sqrt(v.* * inv_toks);

        var pre_attn = try hi2_v7_quant.factorInBlocksWithDeadCols(allocator, h_attn, @intCast(H), blk_k, run_cfg.damp, sq_attn, run_cfg.dead_thresh);
        defer pre_attn.deinit(allocator);
        var pre_oproj = try hi2_v7_quant.factorInBlocksWithDeadCols(allocator, h_oproj, @intCast(Q), blk_k, run_cfg.damp, sq_oproj, run_cfg.dead_thresh);
        defer pre_oproj.deinit(allocator);
        var pre_mlp = try hi2_v7_quant.factorInBlocksWithDeadCols(allocator, h_mlp, @intCast(H), blk_k, run_cfg.damp, sq_mlp, run_cfg.dead_thresh);
        defer pre_mlp.deinit(allocator);
        var pre_down = try hi2_v7_quant.factorInBlocksWithDeadCols(allocator, h_down, @intCast(I), blk_k, run_cfg.damp, sq_down, run_cfg.dead_thresh);
        defer pre_down.deinit(allocator);

        // Pass 2: quantize all 8 projections to HI2 v7 (HI2BLOB7).
        var q_projs: [8]QuantizedProj = undefined;
        var q_done: usize = 0;
        defer for (0..q_done) |pi| q_projs[pi].deinit(allocator);
        while (q_done < 8) : (q_done += 1) {
            const pre_h: *const hi2_v7_quant.PreFactoredInHessian = switch (proj_roles[q_done]) {
                .q_proj, .k_proj, .v_proj, .gate_proj => &pre_attn,
                .o_proj => &pre_oproj,
                .mlp_gate, .mlp_up => &pre_mlp,
                .mlp_down => &pre_down,
                .lm_head => unreachable,
            };
            const pfx = try std.fmt.bufPrint(&pbuf, "{s}{d}.{s}", .{ layer_prefix, li, proj_suffixes[q_done] });
            const sp = g_cfg.resolveProjSpec(run_cfg.recipe, run_cfg.overrides, lrole, proj_roles[q_done]);
            q_projs[q_done] = try quantizeOneProj(
                allocator,
                pfx,
                w_bf16_f32[q_done],
                proj_dims[q_done][0],
                proj_dims[q_done][1],
                sp,
                pre_h,
                null,
                null,
                run_cfg,
            );
        }

        // Pass 3: streaming per-row QAD scale_mult refinement across 100% of train_seqs and eval_seqs
        // in O(rows) RAM (zero token cap). Tunes all non-plain8 projections (q, attn.gate, o, mlp.gate,
        // mlp.up, mlp.down); for projections with sparse OutlierStrip (k_out > 0), subtracts y_out so
        // scale_mult matches hix2's exact runtime formula `scale_mult * W_base + W_outlier`.
        const qad_projs = [_]usize{ 0, 3, 4, 5, 6, 7 };
        var proj_stats: [qad_projs.len]?RowScaleStats = .{ null, null, null, null, null, null };
        defer for (&proj_stats) |*ps_opt| {
            if (ps_opt.*) |*ps| ps.deinit(allocator);
        };
        for (qad_projs, 0..) |pi, qi| {
            if (q_projs[pi].cid == g_cfg.CID_PLAIN8) continue;
            proj_stats[qi] = try RowScaleStats.init(allocator, proj_dims[pi][0]);
        }

        const max_qad_rows: usize = @max(Q, @max(H, I));
        const y_q_seq = try allocator.alloc(f32, seq_len * max_qad_rows);
        defer allocator.free(y_q_seq);
        const y_r_seq = try allocator.alloc(f32, seq_len * max_qad_rows);
        defer allocator.free(y_r_seq);

        for (0..total_seqs) |si| {
            const is_val = (si >= train_seqs);
            try store_in.readSeqInto(si, x_seq);
            rmsNormRows(x_seq, norm_f32[0], seq_len, H, cfg.rms_norm_eps, hn);

            // q_proj (pi=0) and attn.gate_proj (pi=3)
            for ([_]struct { pi: usize, qi: usize }{ .{ .pi = 0, .qi = 0 }, .{ .pi = 3, .qi = 1 } }) |entry| {
                const pi = entry.pi;
                const rows_p = proj_dims[pi][0];
                const cols_p = proj_dims[pi][1];
                const y_r_dst: []f32 = if (pi == 0) q_buf else g_buf;
                gemmMtF32(hn, w_bf16_f32[pi], seq_len, rows_p, cols_p, y_r_dst);
                if (proj_stats[entry.qi]) |*st| {
                    const yq = y_q_seq[0 .. seq_len * rows_p];
                    const yr = y_r_seq[0 .. seq_len * rows_p];
                    gemmMtF32(hn, q_projs[pi].w_q_f32, seq_len, rows_p, cols_p, yq);
                    @memcpy(yr, y_r_dst);
                    const strip = if (q_projs[pi].outliers) |o| o.view() else null;
                    subtractOutlierStripDot(hn, seq_len, rows_p, cols_p, strip, yq, yr);
                    if (is_val) st.accumulateVal(yq, yr, seq_len) else st.accumulateTrain(yq, yr, seq_len);
                }
            }
            gemmMtF32(hn, w_bf16_f32[1], seq_len, KV, H, k_buf);
            gemmMtF32(hn, w_bf16_f32[2], seq_len, KV, H, v_buf);
            qkPrepHeads(q_buf, k_buf, cfg, seq_len, 0, theta);
            try causalGqaGatedAttn(allocator, q_buf, k_buf, v_buf, g_buf, cfg, seq_len, win_sz, attn_o);

            // o_proj (pi=4)
            gemmMtF32(attn_o, w_bf16_f32[4], seq_len, H, Q, o_buf);
            if (proj_stats[2]) |*st| {
                const yq = y_q_seq[0 .. seq_len * H];
                const yr = y_r_seq[0 .. seq_len * H];
                gemmMtF32(attn_o, q_projs[4].w_q_f32, seq_len, H, Q, yq);
                @memcpy(yr, o_buf);
                const strip = if (q_projs[4].outliers) |o| o.view() else null;
                subtractOutlierStripDot(attn_o, seq_len, H, Q, strip, yq, yr);
                if (is_val) st.accumulateVal(yq, yr, seq_len) else st.accumulateTrain(yq, yr, seq_len);
            }

            @memcpy(h_mid, x_seq);
            rmsNormAddRows(o_buf, norm_f32[1], seq_len, H, cfg.post_norm_eps, h_mid);
            rmsNormRows(h_mid, norm_f32[2], seq_len, H, cfg.rms_norm_eps, hn);

            // mlp.gate_proj (pi=5) and mlp.up_proj (pi=6)
            for ([_]struct { pi: usize, qi: usize }{ .{ .pi = 5, .qi = 3 }, .{ .pi = 6, .qi = 4 } }) |entry| {
                const pi = entry.pi;
                const rows_p = proj_dims[pi][0];
                const cols_p = proj_dims[pi][1];
                const y_r_dst: []f32 = if (pi == 5) mg_buf else mu_buf;
                gemmMtF32(hn, w_bf16_f32[pi], seq_len, rows_p, cols_p, y_r_dst);
                if (proj_stats[entry.qi]) |*st| {
                    const yq = y_q_seq[0 .. seq_len * rows_p];
                    const yr = y_r_seq[0 .. seq_len * rows_p];
                    gemmMtF32(hn, q_projs[pi].w_q_f32, seq_len, rows_p, cols_p, yq);
                    @memcpy(yr, y_r_dst);
                    const strip = if (q_projs[pi].outliers) |o| o.view() else null;
                    subtractOutlierStripDot(hn, seq_len, rows_p, cols_p, strip, yq, yr);
                    if (is_val) st.accumulateVal(yq, yr, seq_len) else st.accumulateTrain(yq, yr, seq_len);
                }
            }

            // mlp.down_proj (pi=7, typically k_out=8 OutlierStrip!)
            swiglu(mg_buf, mu_buf, mh_buf);
            if (proj_stats[5]) |*st| {
                const yq = y_q_seq[0 .. seq_len * H];
                const yr = y_r_seq[0 .. seq_len * H];
                gemmMtF32(mh_buf, q_projs[7].w_q_f32, seq_len, H, I, yq);
                gemmMtF32(mh_buf, w_bf16_f32[7], seq_len, H, I, yr);
                const strip = if (q_projs[7].outliers) |o| o.view() else null;
                subtractOutlierStripDot(mh_buf, seq_len, H, I, strip, yq, yr);
                if (is_val) st.accumulateVal(yq, yr, seq_len) else st.accumulateTrain(yq, yr, seq_len);
            }
        }

        var sum_ptq_mse: f64 = 0.0;
        var sum_qad_mse: f64 = 0.0;
        var n_tuned: usize = 0;
        var any_applied = false;
        var max_best_step: usize = 0;

        for (qad_projs, 0..) |pi, qi| {
            const st = if (proj_stats[qi]) |*s| s else continue;
            const rows_p = proj_dims[pi][0];
            const cols_p = proj_dims[pi][1];
            const res = try tuneRowScaleMultFromStats(
                allocator,
                st,
                run_cfg.steps,
                run_cfg.lr,
                run_cfg.l2_reg,
                run_cfg.eval_every,
            );
            sum_ptq_mse += res.ptq_mse;
            sum_qad_mse += res.best_val_mse;
            n_tuned += 1;
            if (res.applied) {
                any_applied = true;
                max_best_step = @max(max_best_step, res.best_step);
                q_projs[pi].scale_mult = res.mult;
                const strip = if (q_projs[pi].outliers) |o| o.view() else null;
                applyScaleMultToWeight(q_projs[pi].w_q_f32, rows_p, cols_p, res.mult, strip);
            } else {
                allocator.free(res.mult);
            }
        }

        // Pass 4: advance quantized (and optional teacher) activations to li + 1.
        for (0..total_seqs) |si| {
            try store_in.readSeqInto(si, x_seq);
            rmsNormRows(x_seq, norm_f32[0], seq_len, H, cfg.rms_norm_eps, hn);
            gemmMtF32(hn, q_projs[0].w_q_f32, seq_len, Q, H, q_buf);
            gemmMtF32(hn, q_projs[1].w_q_f32, seq_len, KV, H, k_buf);
            gemmMtF32(hn, q_projs[2].w_q_f32, seq_len, KV, H, v_buf);
            gemmMtF32(hn, q_projs[3].w_q_f32, seq_len, Q, H, g_buf);
            qkPrepHeads(q_buf, k_buf, cfg, seq_len, 0, theta);
            try causalGqaGatedAttn(allocator, q_buf, k_buf, v_buf, g_buf, cfg, seq_len, win_sz, attn_o);
            gemmMtF32(attn_o, q_projs[4].w_q_f32, seq_len, H, Q, o_buf);
            @memcpy(h_mid, x_seq);
            rmsNormAddRows(o_buf, norm_f32[1], seq_len, H, cfg.post_norm_eps, h_mid);
            rmsNormRows(h_mid, norm_f32[2], seq_len, H, cfg.rms_norm_eps, hn);
            gemmMtF32(hn, q_projs[5].w_q_f32, seq_len, I, H, mg_buf);
            gemmMtF32(hn, q_projs[6].w_q_f32, seq_len, I, H, mu_buf);
            swiglu(mg_buf, mu_buf, mh_buf);
            gemmMtF32(mh_buf, q_projs[7].w_q_f32, seq_len, H, I, o_buf);
            rmsNormAddRows(o_buf, norm_f32[3], seq_len, H, cfg.post_norm_eps, h_mid);
            try store_out.writeSeq(si, h_mid);

            if (t_in) |*ti| {
                if (t_out) |*to| {
                    try ti.readSeqInto(si, x_seq);
                    rmsNormRows(x_seq, norm_f32[0], seq_len, H, cfg.rms_norm_eps, hn);
                    gemmMtF32(hn, w_bf16_f32[0], seq_len, Q, H, q_buf);
                    gemmMtF32(hn, w_bf16_f32[1], seq_len, KV, H, k_buf);
                    gemmMtF32(hn, w_bf16_f32[2], seq_len, KV, H, v_buf);
                    gemmMtF32(hn, w_bf16_f32[3], seq_len, Q, H, g_buf);
                    qkPrepHeads(q_buf, k_buf, cfg, seq_len, 0, theta);
                    try causalGqaGatedAttn(allocator, q_buf, k_buf, v_buf, g_buf, cfg, seq_len, win_sz, attn_o);
                    gemmMtF32(attn_o, w_bf16_f32[4], seq_len, H, Q, o_buf);
                    @memcpy(h_mid, x_seq);
                    rmsNormAddRows(o_buf, norm_f32[1], seq_len, H, cfg.post_norm_eps, h_mid);
                    rmsNormRows(h_mid, norm_f32[2], seq_len, H, cfg.rms_norm_eps, hn);
                    gemmMtF32(hn, w_bf16_f32[5], seq_len, I, H, mg_buf);
                    gemmMtF32(hn, w_bf16_f32[6], seq_len, I, H, mu_buf);
                    swiglu(mg_buf, mu_buf, mh_buf);
                    gemmMtF32(mh_buf, w_bf16_f32[7], seq_len, H, I, o_buf);
                    rmsNormAddRows(o_buf, norm_f32[3], seq_len, H, cfg.post_norm_eps, h_mid);
                    try to.writeSeq(si, h_mid);
                }
            }
        }

        const norm_names_const = [4][]const u8{ norm_names_own[0], norm_names_own[1], norm_names_own[2], norm_names_own[3] };
        const norm_raw_const = [4][]const u8{ norm_raw_own[0], norm_raw_own[1], norm_raw_own[2], norm_raw_own[3] };
        const blob_bytes = try writeLayerShard(
            allocator,
            io,
            out_dir,
            li,
            layer_prefix,
            norm_names_const,
            norm_raw_const,
            norm_dtypes,
            norm_shapes,
            &q_projs,
        );
        try writeProgressCompletedLayers(allocator, io, scratch_dir, li + 1);

        reports[li] = .{
            .layer_idx = li,
            .is_full_attn = cfg.isFullAttentionLayer(li),
            .ptq_mse = if (n_tuned > 0) sum_ptq_mse / @as(f64, @floatFromInt(n_tuned)) else 0.0,
            .qad_best_val_mse = if (n_tuned > 0) sum_qad_mse / @as(f64, @floatFromInt(n_tuned)) else 0.0,
            .qad_best_step = max_best_step,
            .qad_applied = any_applied,
            .blob_bytes = blob_bytes,
            .resumed = false,
        };
        std.debug.print(
            "qad-glimmer: layer {d}/{d} ({s}) ptq_mse={d:.6} qad_mse={d:.6} applied={} blob={d:.2}MiB\n",
            .{
                li + 1,
                n_layers_run,
                if (reports[li].is_full_attn) "global" else "swa",
                reports[li].ptq_mse,
                reports[li].qad_best_val_mse,
                reports[li].qad_applied,
                @as(f64, @floatFromInt(blob_bytes)) / (1024.0 * 1024.0),
            },
        );

        std.mem.swap(Bf16CalibStore, &store_in, &store_out);
        if (t_in != null and t_out != null) {
            std.mem.swap(Bf16CalibStore, &t_in.?, &t_out.?);
        }
    }

    var head_q_opt: ?QuantizedProj = null;
    defer if (head_q_opt) |*hq| hq.deinit(allocator);
    {
        const fn_name = detectFinalNormName(&sr) orelse return error.MissingFinalNorm;
        const head_name = detectLmHeadName(&sr) orelse return error.MissingLmHead;
        const emb_f = sr.getField(emb_name).?;
        const emb_raw = try sr.readField(allocator, emb_f);
        defer allocator.free(emb_raw);
        const fn_f = sr.getField(fn_name).?;
        const fn_raw = try sr.readField(allocator, fn_f);
        defer allocator.free(fn_raw);
        const head_f = sr.getField(head_name).?;
        const head_raw = try sr.readField(allocator, head_f);
        defer allocator.free(head_raw);
        const head_f32 = try decodeToF32(allocator, head_f.dtype, head_raw);
        defer allocator.free(head_f32);

        const head_spec = g_cfg.resolveProjSpec(run_cfg.recipe, run_cfg.overrides, .edge, .lm_head);
        var head_q = try quantizeOneProj(
            allocator,
            if (std.mem.endsWith(u8, head_name, ".weight")) head_name[0 .. head_name.len - ".weight".len] else "lm_head",
            head_f32,
            cfg.vocab_size,
            cfg.hidden_size,
            head_spec,
            null,
            null,
            null,
            run_cfg,
        );
        errdefer head_q.deinit(allocator);

        var arena_st = std.heap.ArenaAllocator.init(allocator);
        defer arena_st.deinit();
        const arena = arena_st.allocator();
        var fields = std.ArrayList(sw.Field).empty;
        try fields.append(arena, .{
            .name = try arena.dupe(u8, emb_name),
            .dtype = emb_f.dtype,
            .shape = try arena.dupe(usize, emb_f.shape),
            .data = emb_raw,
        });
        try fields.append(arena, .{
            .name = try arena.dupe(u8, fn_name),
            .dtype = fn_f.dtype,
            .shape = try arena.dupe(usize, fn_f.shape),
            .data = fn_raw,
        });
        const hb_name = if (std.mem.startsWith(u8, head_name, "model.language_model.lm_head"))
            "model.language_model.lm_head.hi2v7blob"
        else
            "lm_head.hi2v7blob";
        try fields.append(arena, .{
            .name = hb_name,
            .dtype = "U8",
            .shape = try arena.dupe(usize, &.{head_q.blob.len}),
            .data = head_q.blob,
        });
        const out_path = try std.fs.path.join(arena, &.{ out_dir, "static.safetensors" });
        try sw.write(arena, io, out_path, fields.items);
        head_q_opt = head_q;
    }
    const n_sidecars = try copyGlimmerSidecars(allocator, io, model_dir, out_dir);
    try writeQuantizedConfigJson(allocator, io, cfg_bytes, out_dir, run_cfg.recipe, run_cfg.overrides, fp);
    const n_indexed = try writeSafetensorsIndex(allocator, io, out_dir);

    // Optional 6-pillar held-out eval gate (teacher BF16 vs student HI2 v7), reusing quantized lm_head.
    var six_pillars = SixPillarStats{};
    if (!run_cfg.skip_eval and t_in != null and eval_seqs > 0) {
        const fn_name = detectFinalNormName(&sr) orelse return error.MissingFinalNorm;
        const head_name = detectLmHeadName(&sr) orelse return error.MissingLmHead;
        const fn_w = try readNormReq(allocator, &sr, fn_name, false);
        defer allocator.free(fn_w);
        const head_f32 = try readF32Req(allocator, &sr, head_name);
        defer allocator.free(head_f32);
        six_pillars = try evalFinalSixPillars(allocator, cfg, &t_in.?, &store_in, splits.eval, fn_w, head_f32, head_q_opt.?.w_q_f32, train_seqs);
        std.debug.print(
            "qad-glimmer eval: n={d} ppl_base={d:.4} ppl_q={d:.4} ratio={d:.4} kld={d:.5} top1={d:.4} top5={d:.4} conf_flip={d:.4} hm_flip={d:.4} hp_flip={d:.4}\n",
            .{
                six_pillars.n_tokens,
                six_pillars.ppl_base,
                six_pillars.ppl_quant,
                six_pillars.ppl_ratio,
                six_pillars.mean_kld,
                six_pillars.top1_agree,
                six_pillars.top5_agree,
                six_pillars.conf_flip_rate,
                six_pillars.hm_flip_rate,
                six_pillars.hp_flip_rate,
            },
        );
    }

    // Write qad.json report.
    const rpath = report_path_opt orelse try std.fs.path.join(allocator, &.{ out_dir, "qad.json" });
    defer if (report_path_opt == null) allocator.free(rpath);
    var jbuf = std.Io.Writer.Allocating.init(allocator);
    defer jbuf.deinit();
    const w = &jbuf.writer;
    try w.print(
        "{{\"schema\":\"qad_glimmer_run_v1\",\"recipe\":\"{s}\",\"layers_run\":{d},\"avg_gpu_bpw\":{d:.4},\"gpu_bytes_est\":{d},\"host_embed_bytes\":{d},\"indexed_tensors\":{d},\"sidecars_copied\":{d},\"final_kl\":{},\"six_pillars\":{{\"n_tokens\":{d},\"ppl_base\":{d:.6},\"ppl_quant\":{d:.6},\"ppl_ratio\":{d:.6},\"mean_kld\":{d:.6},\"top1_agree\":{d:.6},\"top5_agree\":{d:.6},\"conf_flip_rate\":{d:.6},\"hm_flip_rate\":{d:.6},\"hp_flip_rate\":{d:.6}}},\"layers\":[",
        .{
            run_cfg.recipe.name(),
            n_layers_run,
            fp.avg_gpu_bpw,
            fp.gpu_bytes,
            fp.host_embed_bytes,
            n_indexed,
            n_sidecars,
            run_cfg.final_kl,
            six_pillars.n_tokens,
            six_pillars.ppl_base,
            six_pillars.ppl_quant,
            six_pillars.ppl_ratio,
            six_pillars.mean_kld,
            six_pillars.top1_agree,
            six_pillars.top5_agree,
            six_pillars.conf_flip_rate,
            six_pillars.hm_flip_rate,
            six_pillars.hp_flip_rate,
        },
    );
    for (reports, 0..) |rep, i| {
        if (i > 0) try w.writeByte(',');
        try w.print(
            "{{\"layer\":{d},\"full_attn\":{},\"ptq_mse\":{d:.8},\"qad_val_mse\":{d:.8},\"best_step\":{d},\"applied\":{},\"blob_bytes\":{d},\"resumed\":{}}}",
            .{ rep.layer_idx, rep.is_full_attn, rep.ptq_mse, rep.qad_best_val_mse, rep.qad_best_step, rep.qad_applied, rep.blob_bytes, rep.resumed },
        );
    }
    try w.writeAll("],\"provenance\":");
    var train_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_quotas: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    calib_m.allocateDomainQuotas(train_seqs, &train_quotas);
    calib_m.allocateDomainQuotas(eval_seqs, &eval_quotas);
    var train_toks: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    var eval_toks: [calib_m.DOMAIN_WEIGHTS.len]usize = undefined;
    for (0..calib_m.DOMAIN_WEIGHTS.len) |i| {
        train_toks[i] = train_quotas[i] * seq_len;
        eval_toks[i] = eval_quotas[i] * seq_len;
    }
    try calib_m.writeProvenanceJson(w, &prov, &train_toks, &eval_toks);
    try w.writeAll("}\n");

    const rf = try createFileFlex(io, rpath, .{ .truncate = true });
    defer rf.close(io);
    try rf.writeStreamingAll(io, jbuf.written());
    std.debug.print("qad-glimmer: complete -> {s} (report={s}, indexed={d}, sidecars={d})\n", .{ out_dir, rpath, n_indexed, n_sidecars });
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "buildHi2V7BlobBytes round-trips plain8 and k_out=8/blk_k=64 u24_p3sum via hi2_v7.parseBlob" {
    const alloc = std.testing.allocator;
    const rows: u32 = 128;
    const cols: u32 = 256;
    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    var rng = qad_ops.TestRng{ .state = 0x12345678_9abcdef0 };
    rng.fill(w, -0.25, 0.25);

    var enc_p8 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
        .cid = g_cfg.CID_PLAIN8,
        .rot_in = 128,
        .beam_width = 16,
    }, rows, cols, w);
    defer enc_p8.deinit(alloc);
    const blob_p8 = try buildHi2V7BlobBytes(alloc, enc_p8);
    defer alloc.free(blob_p8);
    const view_p8 = blk: {
        var h: hi2_v7.Hi2V7BlobHeader = undefined;
        @memcpy(std.mem.asBytes(&h), blob_p8[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)]);
        _ = try hi2_v7.validateBlobHeader(&h);
        break :blk h;
    };
    try std.testing.expectEqual(@as(u8, g_cfg.CID_PLAIN8), view_p8.uniform_cid);
    try std.testing.expectEqual(@as(u32, rows), view_p8.r_slice);
    try std.testing.expectEqual(@as(u32, cols), view_p8.k_pad);
    try std.testing.expectEqual(@as(u32, 1), view_p8.num_slices);

    var enc_p3 = try hi2_v7_quant.quantizeMatrixV7(alloc, .{
        .cid = g_cfg.CID_U24_P3SUM_K3P5,
        .rot_in = 128,
        .k_out = 8,
        .blk_k = 64,
        .beam_width = 16,
    }, rows, cols, w);
    defer enc_p3.deinit(alloc);
    const blob_p3 = try buildHi2V7BlobBytes(alloc, enc_p3);
    defer alloc.free(blob_p3);
    const view_p3 = blk: {
        var h: hi2_v7.Hi2V7BlobHeader = undefined;
        @memcpy(std.mem.asBytes(&h), blob_p3[0..@sizeOf(hi2_v7.Hi2V7BlobHeader)]);
        _ = try hi2_v7.validateBlobHeader(&h);
        break :blk h;
    };
    try std.testing.expectEqual(@as(u8, g_cfg.CID_U24_P3SUM_K3P5), view_p3.uniform_cid);
    try std.testing.expectEqual(@as(u16, 8), view_p3.k_out);
    try std.testing.expectEqual(@as(u32, 64), view_p3.blk_k);
    try std.testing.expect((view_p3.flags & hi2_v7.BLOB_FLAG_HAS_OUTLIER_STRIP) != 0);
    try std.testing.expect((view_p3.flags & hi2_v7.BLOB_FLAG_HAS_MICRO_EXP_U4) != 0);
}

test "tuneRowScaleMult strictly improves val MSE on scaled mismatch" {
    const alloc = std.testing.allocator;
    const n_tr: usize = 32;
    const n_va: usize = 16;
    const rows: usize = 16;
    const yqt = try alloc.alloc(f32, n_tr * rows);
    defer alloc.free(yqt);
    const yrt = try alloc.alloc(f32, n_tr * rows);
    defer alloc.free(yrt);
    const yqv = try alloc.alloc(f32, n_va * rows);
    defer alloc.free(yqv);
    const yrv = try alloc.alloc(f32, n_va * rows);
    defer alloc.free(yrv);
    var rng = qad_ops.TestRng{};
    rng.fill(yqt, -1.0, 1.0);
    rng.fill(yqv, -1.0, 1.0);
    for (0..n_tr) |t| {
        for (0..rows) |r| yrt[t * rows + r] = yqt[t * rows + r] * 1.18;
    }
    for (0..n_va) |t| {
        for (0..rows) |r| yrv[t * rows + r] = yqv[t * rows + r] * 1.18;
    }
    const res = try tuneRowScaleMult(alloc, yqt, yrt, yqv, yrv, n_tr, n_va, rows, 80, 2e-2, 1e-4, 10);
    defer alloc.free(res.mult);
    try std.testing.expect(res.applied);
    try std.testing.expect(res.best_val_mse < res.ptq_mse * 0.05);
    for (res.mult) |mv| {
        try std.testing.expect(mv >= @as(f32, @floatCast(SCALE_MULT_MIN)) and mv <= @as(f32, @floatCast(SCALE_MULT_MAX)));
    }
}

test "streaming RowScaleStats matches dense tuneRowScaleMult past 4096 tokens and clamps trust region" {
    const alloc = std.testing.allocator;
    const rows: usize = 8;
    const chunk: usize = 2048;
    const n_chunks: usize = 3; // 6144 train tokens (> legacy 4096 cap)
    const n_tr: usize = chunk * n_chunks;
    const n_va: usize = 2048;

    const yqt = try alloc.alloc(f32, n_tr * rows);
    defer alloc.free(yqt);
    const yrt = try alloc.alloc(f32, n_tr * rows);
    defer alloc.free(yrt);
    const yqv = try alloc.alloc(f32, n_va * rows);
    defer alloc.free(yqv);
    const yrv = try alloc.alloc(f32, n_va * rows);
    defer alloc.free(yrv);

    var rng = qad_ops.TestRng{};
    rng.fill(yqt, -1.0, 1.0);
    rng.fill(yqv, -1.0, 1.0);
    for (0..n_tr) |t| {
        for (0..rows) |r| {
            // Extreme 1.40x mismatch on row 0 must clamp at 1.15; row 1 stays near 0.92.
            const target: f32 = if (r == 0) 1.40 else if (r == 1) 0.92 else 1.05;
            yrt[t * rows + r] = yqt[t * rows + r] * target;
        }
    }
    for (0..n_va) |t| {
        for (0..rows) |r| {
            const target: f32 = if (r == 0) 1.40 else if (r == 1) 0.92 else 1.05;
            yrv[t * rows + r] = yqv[t * rows + r] * target;
        }
    }

    var stats = try RowScaleStats.init(alloc, rows);
    defer stats.deinit(alloc);
    for (0..n_chunks) |ci| {
        const s = ci * chunk * rows;
        const e = s + chunk * rows;
        stats.accumulateTrain(yqt[s..e], yrt[s..e], chunk);
    }
    stats.accumulateVal(yqv, yrv, n_va);
    try std.testing.expectEqual(n_tr, stats.n_tr);
    try std.testing.expectEqual(n_va, stats.n_va);

    const r_stream = try tuneRowScaleMultFromStats(alloc, &stats, 120, 5e-3, 5e-2, 20);
    defer alloc.free(r_stream.mult);
    const r_dense = try tuneRowScaleMult(alloc, yqt, yrt, yqv, yrv, n_tr, n_va, rows, 120, 5e-3, 5e-2, 20);
    defer alloc.free(r_dense.mult);

    try std.testing.expect(r_stream.applied);
    try std.testing.expectEqual(r_dense.best_step, r_stream.best_step);
    try std.testing.expectApproxEqAbs(r_dense.ptq_mse, r_stream.ptq_mse, 1e-12);
    try std.testing.expectApproxEqAbs(r_dense.best_val_mse, r_stream.best_val_mse, 1e-12);
    for (r_stream.mult, r_dense.mult) |ms, md| {
        try std.testing.expectEqual(md, ms);
        try std.testing.expect(ms >= @as(f32, @floatCast(SCALE_MULT_MIN)) and ms <= @as(f32, @floatCast(SCALE_MULT_MAX)));
    }
    try std.testing.expect(r_stream.mult[0] <= @as(f32, @floatCast(SCALE_MULT_MAX)));
}

test "applyScaleMultToWeight and subtractOutlierStripDot match hix2 W_base * mult + W_outlier contract" {
    const alloc = std.testing.allocator;
    const rows: usize = 2;
    const cols: usize = 16;
    const n_tok: usize = 3;
    const idx = [_]u16{ 1, 7 };
    const out_w = [_]i8{ 10, -20, 5, 15 }; // [2, 2]
    const out_sc = [_]u16{ @bitCast(@as(f16, 0.25)), @bitCast(@as(f16, 0.5)) };
    const strip = hi2_v7.OutlierStrip{ .k_out = 2, .idx = &idx, .w = &out_w, .scale = &out_sc };

    var w_base: [rows * cols]f32 = @splat(0.1);
    var w_q: [rows * cols]f32 = w_base;
    for (0..rows) |r| {
        const sc: f32 = @floatCast(hi2_v6.f16BitsToF64(out_sc[r]));
        for (idx, 0..) |c, j| w_q[r * cols + c] += @as(f32, @floatFromInt(out_w[r * 2 + j])) * sc;
    }
    const mult = [_]f32{ 1.12, 0.88 };
    applyScaleMultToWeight(&w_q, rows, cols, &mult, strip);

    var x: [n_tok * cols]f32 = undefined;
    var rng = qad_ops.TestRng{};
    rng.fill(&x, -1.0, 1.0);

    var y_applied: [n_tok * rows]f32 = undefined;
    gemmMtF32(&x, &w_q, n_tok, rows, cols, &y_applied);

    var y_base: [n_tok * rows]f32 = undefined;
    gemmMtF32(&x, &w_base, n_tok, rows, cols, &y_base);
    var y_ref_copy = y_base;
    // Build full unscaled y_q then subtract outlier strip to confirm exact recovery of y_base.
    var w_q_orig: [rows * cols]f32 = w_base;
    for (0..rows) |r| {
        const sc: f32 = @floatCast(hi2_v6.f16BitsToF64(out_sc[r]));
        for (idx, 0..) |c, j| w_q_orig[r * cols + c] += @as(f32, @floatFromInt(out_w[r * 2 + j])) * sc;
    }
    var y_full: [n_tok * rows]f32 = undefined;
    gemmMtF32(&x, &w_q_orig, n_tok, rows, cols, &y_full);
    subtractOutlierStripDot(&x, n_tok, rows, cols, strip, &y_full, &y_ref_copy);
    for (0..n_tok) |t| {
        for (0..rows) |r| {
            try std.testing.expectApproxEqAbs(y_base[t * rows + r], y_full[t * rows + r], 1e-5);
            const sc: f32 = @floatCast(hi2_v6.f16BitsToF64(out_sc[r]));
            const out_dot = (@as(f32, @floatFromInt(out_w[r * 2 + 0])) * x[t * cols + idx[0]] +
                @as(f32, @floatFromInt(out_w[r * 2 + 1])) * x[t * cols + idx[1]]) * sc;
            const hix2_expected = mult[r] * y_base[t * rows + r] + out_dot;
            try std.testing.expectApproxEqAbs(hix2_expected, y_applied[t * rows + r], 1e-5);
        }
    }
    _ = alloc;
}

test "glimmer export emits config.json HI2 v7.0 metadata and valid index" {
    const alloc = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const out_dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", alloc);
    defer alloc.free(out_dir);

    const cfg = g_cfg.Config{};
    const fp = try g_cfg.estimateFootprint(cfg, .r6700xt_200k, .{});
    const base_cfg = "{\"model_type\":\"muse_glimmer\",\"hidden_size\":6656,\"num_hidden_layers\":52}";
    try writeQuantizedConfigJson(alloc, std.testing.io, base_cfg, out_dir, .r6700xt_200k, .{}, fp);

    const cp = try std.fs.path.join(alloc, &.{ out_dir, "config.json" });
    defer alloc.free(cp);
    const f = try openFileFlex(std.testing.io, cp, .{});
    defer f.close(std.testing.io);
    var fr = f.reader(std.testing.io, &.{});
    const raw = try fr.interface.allocRemaining(alloc, .limited(64 * 1024));
    defer alloc.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw, .{});
    defer parsed.deinit();
    const qc = parsed.value.object.get("quantization_config").?.object;
    try std.testing.expectEqualStrings("hi2", qc.get("quant_method").?.string);
    try std.testing.expectEqualStrings("7.0", qc.get("format_version").?.string);
    try std.testing.expectEqualStrings("6700xt-200k", qc.get("recipe").?.string);
    try std.testing.expectEqualStrings("hi2v7_plain8", qc.get("lm_head_dtype").?.string);
    try std.testing.expectEqualStrings("hi2v7_plain8", qc.get("kv_proj_dtype").?.string);
    try std.testing.expectEqualStrings("HI2BLOB7", qc.get("blob_format").?.string);

    // Non-plain8 recipe / override emits actual codec names.
    const fp_f16 = try g_cfg.estimateFootprint(cfg, .r6700xt_200k_fp16, .{ .kv_cid = g_cfg.CID_U24_P3SUM_K3P5 });
    try writeQuantizedConfigJson(alloc, std.testing.io, base_cfg, out_dir, .r6700xt_200k_fp16, .{ .kv_cid = g_cfg.CID_U24_P3SUM_K3P5 }, fp_f16);
    const f2 = try openFileFlex(std.testing.io, cp, .{});
    defer f2.close(std.testing.io);
    var fr2 = f2.reader(std.testing.io, &.{});
    const raw2 = try fr2.interface.allocRemaining(alloc, .limited(64 * 1024));
    defer alloc.free(raw2);
    var parsed2 = try std.json.parseFromSlice(std.json.Value, alloc, raw2, .{});
    defer parsed2.deinit();
    const qc2 = parsed2.value.object.get("quantization_config").?.object;
    const expected_lm = try std.fmt.allocPrint(alloc, "hi2v7_{s}", .{(try hi2_v7.codeSpecV7(g_cfg.CID_V7_W4NL_PERM)).name});
    defer alloc.free(expected_lm);
    const expected_kv = try std.fmt.allocPrint(alloc, "hi2v7_{s}", .{(try hi2_v7.codeSpecV7(g_cfg.CID_U24_P3SUM_K3P5)).name});
    defer alloc.free(expected_kv);
    try std.testing.expectEqualStrings(expected_lm, qc2.get("lm_head_dtype").?.string);
    try std.testing.expectEqualStrings(expected_kv, qc2.get("kv_proj_dtype").?.string);
}

test "causalGqaGatedAttn AMX path matches scalar causal+SWA reference" {
    const alloc = std.testing.allocator;
    const cfg = g_cfg.Config{
        .num_attention_heads = 4,
        .num_key_value_heads = 2,
        .head_dim = 8,
    };
    const tokens: usize = 10;
    const window: usize = 4;
    const q = try alloc.alloc(f32, tokens * cfg.qDim());
    defer alloc.free(q);
    const k = try alloc.alloc(f32, tokens * cfg.kvDim());
    defer alloc.free(k);
    const v = try alloc.alloc(f32, tokens * cfg.kvDim());
    defer alloc.free(v);
    const g = try alloc.alloc(f32, tokens * cfg.qDim());
    defer alloc.free(g);
    const out = try alloc.alloc(f32, tokens * cfg.qDim());
    defer alloc.free(out);
    var rng = qad_ops.TestRng{ .state = 0xCAFE_BABE_1234_5678 };
    rng.fill(q, -0.5, 0.5);
    rng.fill(k, -0.5, 0.5);
    rng.fill(v, -0.5, 0.5);
    rng.fill(g, -1.0, 1.0);

    try causalGqaGatedAttn(alloc, q, k, v, g, cfg, tokens, window, out);

    // Reference scalar check.
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(cfg.head_dim)));
    const group = cfg.num_attention_heads / cfg.num_key_value_heads;
    var sc: [10]f32 = undefined;
    var max_err: f32 = 0.0;
    for (0..tokens) |qt| {
        const k_lo = if (qt + 1 > window) qt + 1 - window else 0;
        const k_hi = qt + 1;
        for (0..cfg.num_attention_heads) |qh| {
            const kvh = qh / group;
            const qv = q[(qt * cfg.num_attention_heads + qh) * cfg.head_dim ..][0..cfg.head_dim];
            const gv = g[(qt * cfg.num_attention_heads + qh) * cfg.head_dim ..][0..cfg.head_dim];
            const ov = out[(qt * cfg.num_attention_heads + qh) * cfg.head_dim ..][0..cfg.head_dim];
            var mx: f32 = -std.math.inf(f32);
            for (k_lo..k_hi) |kp| {
                const kv = k[(kp * cfg.num_key_value_heads + kvh) * cfg.head_dim ..][0..cfg.head_dim];
                var dot: f32 = 0.0;
                for (0..cfg.head_dim) |d| dot += qv[d] * kv[d];
                sc[kp] = dot * scale;
                mx = @max(mx, sc[kp]);
            }
            var se: f32 = 0.0;
            for (k_lo..k_hi) |kp| {
                sc[kp] = @exp(sc[kp] - mx);
                se += sc[kp];
            }
            for (0..cfg.head_dim) |d| {
                var acc: f32 = 0.0;
                for (k_lo..k_hi) |kp| acc += (sc[kp] / se) * v[(kp * cfg.num_key_value_heads + kvh) * cfg.head_dim + d];
                const ref = acc * qad_ops.sigmoidF32(gv[d]);
                max_err = @max(max_err, @abs(ov[d] - ref));
            }
        }
    }
    try std.testing.expect(max_err < 1e-5);
}
