// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Qwen4-35B-A3B streaming HI2 v7 PTQ + QAD model driver.
//!
//! Architecture & memory guarantees:
//! - Streams HuggingFace BF16/F16/F32 safetensors shards via
//!   `safetensors_shards.SourceReader` (only 1 layer resident at a time).
//! - Keeps GDN (30L), QSA (10L), router, shared expert, HC mixers, and PLE
//!   strictly frozen (`plain8` / FP16) so `FrozenPrefixCache` skips GDN
//!   recurrence backward across all 200 MoE QAD steps.
//! - Quantizes routed experts (`w13` with `k_out = 4`, `w2` with `OUTER_SVH`
//!   `rot_out = 128, k_out = 0`) uniformly per expert using
//!   `hi2_v7_quant.allocateRatesKnapsack` across the recipe ladder
//!   (`3.9 bpw`: `{6,17,38,18,9,10,23}`, top 1-2% -> `plain8`;
//!    `3.5 bpw`: `{5,6,17,38,18,23}`, top 1% -> `plain8`).
//! - Trains frozen-code `row_scale` via `qad_layerwise` (`l2_reg = 1e-2`,
//!   `eval_every = 25` keep-best rollback, `rfs_a = 0.06`, per-codec LR map).
//! - Supports post-QAD whole-network frozen-code KL calibration
//!   (`calibrateScalesAndNormsKlFrozen`) on `final_hc.norm` + `lm_head`
//!   `row_scale` (val-gated, `0` extra bytes, in-place shard export).
//! - Supports APFS `cp -c` CoW cloning of `ple.ngram` `row_i8`/static shards
//!   between `3.9` and `3.5 bpw` checkpoints on macOS.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const hi2_v7 = @import("hi2_v7");
const hi2_v7_quant = @import("hi2_v7_quant");
const shards = @import("safetensors_shards");
const sw = @import("safetensors_write");
const layerwise = @import("qad_layerwise.zig");
const q4_cfg = @import("qwen4_config.zig");
const q4_ops = @import("qad_qwen4_ops.zig");
const q4_layer = @import("qad_qwen4_layer.zig");

/// Decodes BF16/F16/F32 safetensors payload bytes into f32.
pub fn decodeTensorToF32(allocator: Allocator, dtype: []const u8, bytes: []const u8) ![]f32 {
    if (std.mem.eql(u8, dtype, "F32")) {
        if ((bytes.len % 4) != 0) return error.InvalidTensorPayload;
        const n = bytes.len / 4;
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            const u = std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little);
            out[i] = @bitCast(u);
        }
        return out;
    }
    if (std.mem.eql(u8, dtype, "BF16")) {
        if ((bytes.len % 2) != 0) return error.InvalidTensorPayload;
        const n = bytes.len / 2;
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            const h: u32 = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
            out[i] = @bitCast(h << 16);
        }
        return out;
    }
    if (std.mem.eql(u8, dtype, "F16")) {
        if ((bytes.len % 2) != 0) return error.InvalidTensorPayload;
        const n = bytes.len / 2;
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
            out[i] = @floatCast(@as(f16, @bitCast(bits)));
        }
        return out;
    }
    return error.UnsupportedTensorDType;
}

const cblas_use_dsyrk = (builtin.os.tag == .macos);
const CblasRowMajor: c_int = 101;
const CblasUpper: c_int = 121;
const CblasTrans: c_int = 112;

extern fn cblas_dsyrk(
    order: c_int,
    uplo: c_int,
    trans: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

/// Accumulates exact intra-FWHT block-`rot_in` input Hessians into an existing
/// zero-initialized `[n_blk, rot_in, rot_in]` upper-triangle buffer (reusing `blk_buf`
/// with zero allocations per chunk). Call `symmetrizeInputHessianBlocks` once after
/// all chunks have been accumulated.
pub fn accumInputHessianBlocksInto(
    h_blk: []f64,
    blk_buf: []f64,
    x: []const f32,
    tokens: usize,
    cols: usize,
    rot_in: usize,
) !void {
    if (rot_in == 0 or (cols % rot_in) != 0 or x.len != tokens * cols) {
        return error.InvalidHessianShape;
    }
    const n_blk = cols / rot_in;
    if (h_blk.len != n_blk * rot_in * rot_in) return error.InvalidHessianShape;
    if (tokens == 0) return;
    if (comptime cblas_use_dsyrk) {
        if (blk_buf.len < tokens * rot_in) return error.InvalidHessianShape;
        for (0..n_blk) |b| {
            for (0..tokens) |t| {
                const src = x[t * cols + b * rot_in ..][0..rot_in];
                const dst = blk_buf[t * rot_in ..][0..rot_in];
                for (0..rot_in) |i| dst[i] = @as(f64, src[i]);
            }
            const hb = h_blk[b * rot_in * rot_in ..][0 .. rot_in * rot_in];
            cblas_dsyrk(CblasRowMajor, CblasUpper, CblasTrans, @intCast(rot_in), @intCast(tokens), 1.0, blk_buf.ptr, @intCast(rot_in), 1.0, hb.ptr, @intCast(rot_in));
        }
        return;
    }
    for (0..tokens) |t| {
        const xr = x[t * cols ..][0..cols];
        for (0..n_blk) |b| {
            const xb = xr[b * rot_in ..][0..rot_in];
            const hb = h_blk[b * rot_in * rot_in ..][0 .. rot_in * rot_in];
            for (0..rot_in) |i| {
                const xi: f64 = xb[i];
                if (xi == 0.0) continue;
                for (i..rot_in) |j| {
                    hb[i * rot_in + j] += xi * @as(f64, xb[j]);
                }
            }
        }
    }
}

/// Copies the accumulated upper triangle to the lower triangle for every block in `h_blk`.
pub fn symmetrizeInputHessianBlocks(h_blk: []f64, cols: usize, rot_in: usize) void {
    const n_blk = cols / rot_in;
    for (0..n_blk) |b| {
        const hb = h_blk[b * rot_in * rot_in ..][0 .. rot_in * rot_in];
        for (0..rot_in) |i| {
            for (0..i) |j| hb[i * rot_in + j] = hb[j * rot_in + i];
        }
    }
}

/// Accumulates exact intra-FWHT block-`rot_in` input Hessians `[n_blk, rot_in, rot_in]`
/// from row-major activations `x` (`[tokens, cols]`) using Accelerate `cblas_dsyrk` on macOS.
pub fn accumInputHessianBlocks(
    allocator: Allocator,
    x: []const f32,
    tokens: usize,
    cols: usize,
    rot_in: usize,
) ![]f64 {
    if (rot_in == 0 or (cols % rot_in) != 0 or x.len != tokens * cols) {
        return error.InvalidHessianShape;
    }
    const n_blk = cols / rot_in;
    const h_blk = try allocator.alloc(f64, n_blk * rot_in * rot_in);
    @memset(h_blk, 0.0);
    if (tokens == 0) return h_blk;
    const blk_buf = if (comptime cblas_use_dsyrk) try allocator.alloc(f64, tokens * rot_in) else &[_]f64{};
    defer if (comptime cblas_use_dsyrk) allocator.free(blk_buf);
    try accumInputHessianBlocksInto(h_blk, blk_buf, x, tokens, cols, rot_in);
    symmetrizeInputHessianBlocks(h_blk, cols, rot_in);
    return h_blk;
}

/// Symmetric row-wise int8 quantization (`row_i8` + `row_scale f16`) matching
/// `ple.ngram` / `embed_tokens` HI2 storage format (`-128` forbidden).
pub fn quantizeRowsSymI8(
    allocator: Allocator,
    src: []const f32,
    rows: usize,
    cols: usize,
) !struct { row_i8: []i8, row_scale_f16: []u16 } {
    if (src.len != rows * cols) return error.InvalidShape;
    const row_i8 = try allocator.alloc(i8, rows * cols);
    errdefer allocator.free(row_i8);
    const row_scale_f16 = try allocator.alloc(u16, rows);
    errdefer allocator.free(row_scale_f16);
    for (0..rows) |r| {
        const sr = src[r * cols ..][0..cols];
        const dr = row_i8[r * cols ..][0..cols];
        var amax: f64 = 0.0;
        for (sr) |v| amax = @max(amax, @abs(@as(f64, v)));
        const sc_h: f16 = if (amax > 0.0) @floatCast(@max(amax / 127.0, 1e-7)) else 1.0;
        const sc_f: f64 = @floatCast(sc_h);
        const inv: f64 = if (amax > 0.0) 1.0 / sc_f else 0.0;
        row_scale_f16[r] = @bitCast(sc_h);
        for (0..cols) |c| {
            const q = std.math.clamp(@round(@as(f64, sr[c]) * inv), -127.0, 127.0);
            dr[c] = @intFromFloat(q);
        }
    }
    return .{ .row_i8 = row_i8, .row_scale_f16 = row_scale_f16 };
}

/// Plans per-expert uniform codec IDs via `hi2_v7_quant.allocateRatesKnapsack`
/// using the recipe ladder (`LADDER_390`, `LADDER_375`, `LADDER_350`, or `LADDER_275`) and promoting the
/// top `1–2%` (`3.9`) / `1%` (`3.5`) outlier experts uniformly to `plain8` (`23`).
pub fn planRoutedExpertCodecs(
    allocator: Allocator,
    expert_energies: []const f64,
    recipe: q4_cfg.Recipe,
) ![]u8 {
    const n_exp = expert_energies.len;
    if (n_exp == 0) return error.InvalidQwen4Config;
    const ladder = recipe.ladder();
    const n_opts = ladder.len;

    const points = try allocator.alloc(hi2_v7_quant.RatePoint, n_exp * n_opts);
    defer allocator.free(points);
    const items = try allocator.alloc(hi2_v7_quant.ExpertRateCurve, n_exp);
    defer allocator.free(items);

    for (0..n_exp) |ei| {
        const energy = @max(expert_energies[ei], 1e-12);
        const slice = points[ei * n_opts ..][0..n_opts];
        for (ladder, 0..) |cid, oi| {
            const spec = try hi2_v7.codeSpecV7(cid);
            const bpw: f64 = @as(f64, @floatFromInt(spec.bpw_x100)) / 100.0;
            // Smooth empirical rate-distortion curve ~ energy * 2^(-1.6 * bpw)
            // anchored at exact zero error for plain8.
            const loss: f64 = if (cid == q4_cfg.CID_PLAIN8) 0.0 else energy * std.math.pow(f64, 2.0, -1.6 * bpw);
            slice[oi] = .{
                .code_id = cid,
                .bpw = bpw,
                .hessian_loss = loss,
            };
        }
        items[ei] = .{
            .expert_id = @intCast(ei),
            .routing_weight = 1.0 / @as(f64, @floatFromInt(n_exp)),
            .outlier_score = energy,
            .points = slice,
        };
    }

    var res = try hi2_v7_quant.allocateRatesKnapsack(
        allocator,
        items,
        recipe.routedMeanTargetBpw(),
        null,
        recipe.outlierPromoteFrac(),
    );
    defer res.deinit(allocator);
    return try allocator.dupe(u8, res.chosen_cid);
}

/// Copies a static shard file using APFS copy-on-write (`cp -c`) on macOS,
/// falling back to a plain copy elsewhere.
pub fn cloneStaticShard(allocator: Allocator, io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    if (std.fs.path.dirname(dst_path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    if (comptime builtin.os.tag == .macos) {
        var child = std.process.spawn(io, .{
            .argv = &.{ "/bin/cp", "-c", src_path, dst_path },
        }) catch return copyFilePlain(allocator, io, src_path, dst_path);
        const term = child.wait(io) catch return copyFilePlain(allocator, io, src_path, dst_path);
        switch (term) {
            .exited => |code| if (code == 0) return,
            else => {},
        }
    }
    return copyFilePlain(allocator, io, src_path, dst_path);
}

fn copyFilePlain(allocator: Allocator, io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    const sf = if (std.fs.path.isAbsolute(src_path))
        try std.Io.Dir.openFileAbsolute(io, src_path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, src_path, .{});
    defer sf.close(io);
    const df = if (std.fs.path.isAbsolute(dst_path))
        try std.Io.Dir.createFileAbsolute(io, dst_path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, dst_path, .{});
    defer df.close(io);
    const buf = try allocator.alloc(u8, 4 * 1024 * 1024);
    defer allocator.free(buf);
    var fr = sf.reader(io, &.{});
    while (true) {
        const n = fr.interface.readSliceShort(buf) catch |err| switch (err) {
            error.ReadFailed => return fr.err.?,
        };
        if (n == 0) break;
        try df.writeStreamingAll(io, buf[0..n]);
    }
}

/// Writes one quantized `MatrixEncodedV7` layer projection as safetensors fields
/// (in-place `hi2v7_*` schema, `0` extra bytes beyond the normative header).
pub fn appendEncodedFieldsV7(
    allocator: Allocator,
    fields: *std.ArrayList(sw.Field),
    owned_bufs: *std.ArrayList([]u8),
    owned_shapes: *std.ArrayList([]usize),
    name_prefix: []const u8,
    enc: *const hi2_v7_quant.MatrixEncodedV7,
) !void {
    const addBuf = struct {
        fn go(
            alloc: Allocator,
            fs: *std.ArrayList(sw.Field),
            obs: *std.ArrayList([]u8),
            osh: *std.ArrayList([]usize),
            prefix: []const u8,
            suf: []const u8,
            dtype: []const u8,
            shape: []const usize,
            raw: []const u8,
        ) !void {
            const name = try std.fmt.allocPrint(alloc, "{s}{s}", .{ prefix, suf });
            errdefer alloc.free(name);
            const data = try alloc.dupe(u8, raw);
            errdefer alloc.free(data);
            const shp = try alloc.dupe(usize, shape);
            errdefer alloc.free(shp);
            try obs.append(alloc, name);
            try obs.append(alloc, data);
            try osh.append(alloc, shp);
            try fs.append(alloc, .{
                .name = name,
                .dtype = dtype,
                .shape = shp,
                .data = data,
            });
        }
    }.go;

    const n_words_tot = enc.codes.len;
    try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_codes", "U32", &.{n_words_tot}, std.mem.sliceAsBytes(enc.codes));
    const rs_f16 = try allocator.alloc(u16, enc.row_scale.len);
    defer allocator.free(rs_f16);
    for (enc.row_scale, 0..) |v, i| rs_f16[i] = @bitCast(@as(f16, @floatCast(v)));
    try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_row_scale", "F16", &.{rs_f16.len}, std.mem.sliceAsBytes(rs_f16));
    if (enc.exp_u4.len > 0) {
        try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_exp_u4", "U8", &.{enc.exp_u4.len}, enc.exp_u4);
    }
    if (enc.outliers.k_out > 0) {
        try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_out_idx", "U16", &.{enc.outliers.idx.len}, std.mem.sliceAsBytes(enc.outliers.idx));
        try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_out_w", "I8", &.{ enc.rows, enc.outliers.k_out }, std.mem.sliceAsBytes(enc.outliers.w));
        try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_out_scale", "F16", &.{enc.outliers.scale.len}, std.mem.sliceAsBytes(enc.outliers.scale));
    }
    if (enc.w4nl_lut) |lut| {
        try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_w4nl_lut", "I8", &.{16}, std.mem.sliceAsBytes(&lut));
    }
    const meta_cid = [_]u8{enc.cid};
    try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_uniform_cid", "U8", &.{1}, &meta_cid);
}

/// Pre-quantized `hi2v7` `plain8` (`cid=23`, `rot_in=128`, `rot_out=1`, `k_out=0`,
/// `blk_k=0`) dense projection matching `hix2`'s canonical `HI2BLOB7` layout bit-for-bit.
pub const Plain8DenseV7 = struct {
    rows: u32,
    cols: u32,
    codes: []u32, // [n_kt * n_rt * 64], input_major AoS
    row_scale: []f32, // [rows], exact f32 matching HI2BLOB7

    pub fn deinit(self: *Plain8DenseV7, allocator: Allocator) void {
        allocator.free(self.codes);
        allocator.free(self.row_scale);
        self.* = undefined;
    }
};

/// Quantizes a row-major `f32[rows, cols]` dense matrix to canonical `hi2v7` `plain8`
/// (`cid=23`, `rot_in=128`, `rot_out=1`, `k_out=0`, `blk_k=0`, `SEED_COL`).
pub fn quantizeDensePlain8V7(
    allocator: Allocator,
    w_f32: []const f32,
    rows: u32,
    cols: u32,
) !Plain8DenseV7 {
    if ((rows % hi2_v7.TILE_H_V7) != 0 or (cols % 128) != 0) return error.InvalidHi2V7Shape;
    const r_usize: usize = rows;
    const c_usize: usize = cols;
    if (w_f32.len != r_usize * c_usize) return error.ShapeMismatch;

    const n_rt: usize = r_usize / hi2_v7.TILE_H_V7;
    const n_kt: usize = c_usize / hi2_v7.TILE_W_V7;
    const nw: usize = 64; // plain8: 256 i8 / 4 = 64 u32 words per 16x16 tile

    const q_mat = try allocator.alloc(i8, r_usize * c_usize);
    defer allocator.free(q_mat);
    const row_scale = try allocator.alloc(f32, r_usize);
    errdefer allocator.free(row_scale);
    const row_f64 = try allocator.alloc(f64, c_usize);
    defer allocator.free(row_f64);
    const col_sgn = try allocator.alloc(f64, c_usize);
    defer allocator.free(col_sgn);
    for (0..c_usize) |col| col_sgn[col] = hi2_v6.pwSgnF64(@intCast(col), hi2_v7.SEED_COL);

    for (0..r_usize) |r| {
        const src = w_f32[r * c_usize ..][0..c_usize];
        for (0..c_usize) |col| row_f64[col] = @as(f64, src[col]) * col_sgn[col];
        hi2_v6.fwhtTileInplaceF64(row_f64, 128);
        var max_abs: f64 = 0.0;
        for (row_f64) |v| max_abs = @max(max_abs, @abs(v));
        const sc: f64 = if (max_abs > 0.0) max_abs / 127.0 else 0.0;
        row_scale[r] = @floatCast(sc);
        const dst = q_mat[r * c_usize ..][0..c_usize];
        if (sc > 0.0) {
            const inv_sc = 1.0 / sc;
            for (0..c_usize) |col| {
                const q = @round(row_f64[col] * inv_sc);
                dst[col] = @intFromFloat(std.math.clamp(q, -127.0, 127.0));
            }
        } else {
            @memset(dst, 0);
        }
    }

    const codes = try allocator.alloc(u32, n_kt * n_rt * nw);
    errdefer allocator.free(codes);
    for (0..n_kt) |kt| {
        for (0..n_rt) |rt| {
            const tile_off = (kt * n_rt + rt) * nw;
            for (0..16) |tr| {
                const r = rt * 16 + tr;
                const row_q = q_mat[r * c_usize + kt * 16 ..][0..16];
                for (0..4) |g| {
                    var word: u32 = 0;
                    for (0..4) |b| {
                        const byte: u8 = @bitCast(row_q[g * 4 + b]);
                        word |= @as(u32, byte) << @intCast(b * 8);
                    }
                    codes[tile_off + tr * 4 + g] = word;
                }
            }
        }
    }

    return .{
        .rows = rows,
        .cols = cols,
        .codes = codes,
        .row_scale = row_scale,
    };
}

/// Dequantizes a `Plain8DenseV7` back into row-major `f32[rows * cols]` in-place
/// (exact inverse of `quantizeDensePlain8V7` for `FrozenPrefixCache` and unit tests).
pub fn dequantizePlain8DenseV7Into(
    allocator: Allocator,
    enc: *const Plain8DenseV7,
    out_f32: []f32,
) !void {
    const r_usize: usize = enc.rows;
    const c_usize: usize = enc.cols;
    if (out_f32.len != r_usize * c_usize) return error.ShapeMismatch;
    if ((enc.rows % hi2_v7.TILE_H_V7) != 0 or (enc.cols % 128) != 0) return error.InvalidHi2V7Shape;
    const n_rt: usize = r_usize / hi2_v7.TILE_H_V7;
    const n_kt: usize = c_usize / hi2_v7.TILE_W_V7;
    const nw: usize = 64;
    if (enc.codes.len != n_kt * n_rt * nw or enc.row_scale.len != r_usize) return error.ShapeMismatch;

    const row_f64 = try allocator.alloc(f64, c_usize);
    defer allocator.free(row_f64);
    const col_sgn = try allocator.alloc(f64, c_usize);
    defer allocator.free(col_sgn);
    for (0..c_usize) |col| col_sgn[col] = hi2_v6.pwSgnF64(@intCast(col), hi2_v7.SEED_COL);

    for (0..r_usize) |r| {
        const rt = r / hi2_v7.TILE_H_V7;
        const tr = r % hi2_v7.TILE_H_V7;
        const sc: f64 = enc.row_scale[r];
        for (0..n_kt) |kt| {
            const tile_off = (kt * n_rt + rt) * nw;
            for (0..4) |g| {
                const word = enc.codes[tile_off + tr * 4 + g];
                for (0..4) |b| {
                    const byte: u8 = @truncate(word >> @intCast(b * 8));
                    const q: i8 = @bitCast(byte);
                    row_f64[kt * 16 + g * 4 + b] = @as(f64, @floatFromInt(q)) * sc;
                }
            }
        }
        hi2_v6.fwhtTileInplaceF64(row_f64, 128);
        const dst = out_f32[r * c_usize ..][0..c_usize];
        for (0..c_usize) |col| dst[col] = @floatCast(row_f64[col] * col_sgn[col]);
    }
}

/// Quantizes `w_f32` to `plain8` and immediately overwrites `w_f32` with its
/// dequantized values so `FrozenPrefixCache` runs with exact `plain8` weights.
pub fn quantizePlain8AndDequantInplace(
    allocator: Allocator,
    w_f32: []f32,
    rows: u32,
    cols: u32,
) !Plain8DenseV7 {
    var enc = try quantizeDensePlain8V7(allocator, w_f32, rows, cols);
    errdefer enc.deinit(allocator);
    try dequantizePlain8DenseV7Into(allocator, &enc, w_f32);
    return enc;
}

/// Appends one pre-quantized `Plain8DenseV7` as safetensors fields:
/// `{name_prefix}.hi2v7_codes` (`U32`), `{name_prefix}.hi2v7_row_scale` (`F32`),
/// and `{name_prefix}.hi2v7_uniform_cid` (`U8`, `[1]` = `{23}`).
pub fn appendPlain8FieldsV7(
    allocator: Allocator,
    fields: *std.ArrayList(sw.Field),
    owned_bufs: *std.ArrayList([]u8),
    owned_shapes: *std.ArrayList([]usize),
    name_prefix: []const u8,
    enc: *const Plain8DenseV7,
) !void {
    const addBuf = struct {
        fn go(
            alloc: Allocator,
            fs: *std.ArrayList(sw.Field),
            obs: *std.ArrayList([]u8),
            osh: *std.ArrayList([]usize),
            prefix: []const u8,
            suf: []const u8,
            dtype: []const u8,
            shape: []const usize,
            raw: []const u8,
        ) !void {
            const name = try std.fmt.allocPrint(alloc, "{s}{s}", .{ prefix, suf });
            errdefer alloc.free(name);
            const data = try alloc.dupe(u8, raw);
            errdefer alloc.free(data);
            const shp = try alloc.dupe(usize, shape);
            errdefer alloc.free(shp);
            try obs.append(alloc, name);
            try obs.append(alloc, data);
            try osh.append(alloc, shp);
            try fs.append(alloc, .{
                .name = name,
                .dtype = dtype,
                .shape = shp,
                .data = data,
            });
        }
    }.go;

    try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_codes", "U32", &.{enc.codes.len}, std.mem.sliceAsBytes(enc.codes));
    try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_row_scale", "F32", &.{enc.row_scale.len}, std.mem.sliceAsBytes(enc.row_scale));
    const meta_cid = [_]u8{q4_cfg.CID_PLAIN8};
    try addBuf(allocator, fields, owned_bufs, owned_shapes, name_prefix, ".hi2v7_uniform_cid", "U8", &.{1}, &meta_cid);
}

/// Result from chunked BLAS/AMX frozen-code head KL calibration.
pub const FinalHeadKlResult = struct {
    init_tr_kl: f64,
    final_tr_kl: f64,
    init_val_kl: f64,
    best_val_kl: f64,
    best_step: u32,
    steps_run: u32,
    applied: bool,
};

pub const FinalHcKlCtx = struct {
    /// Post-L39 4-stream residual states (`[tokens, hc_count * hidden]`).
    student_s: []const f32,
    /// Mutable `final_hc.norm` (`[hc_count * hidden]`), updated jointly with
    /// `lm_head` `row_scale` and rolled back byte-exact if val KL does not improve.
    norm_w: []f32,
    w_down: []const f32,
    w_up: []const f32,
    hc_count: usize,
    r_hc: usize,
    eps: f32,
};

pub const FinalHeadKlConfig = struct {
    steps: u32 = 40,
    lr: f64 = 5e-3,
    lr_norm: f64 = 1e-3,
    l2_reg: f64 = 1e-2,
    val_frac: f64 = 0.20,
    patience: u32 = 10,
    chunk_tok: usize = 32,
    eps: f32 = 1e-6,
    final_hc: ?FinalHcKlCtx = null,
};

/// Chunked BLAS/AMX frozen-code KL calibration for `lm_head` `row_scale` (`[rows]`)
/// and optional `final_hc.norm` (`[hc_count * cols]`). Uses `O(chunk_tok * rows)`
/// scratch memory so full `vocab = 248,320` calibration scales cleanly to `>= 65K`
/// stratified real tokens. Strictly val-gated on the trailing `val_frac` slice
/// (or caller-stratified token layout) with byte-exact rollback of both parameters.
pub fn calibrateFinalHeadKlChunked(
    allocator: Allocator,
    lm_head_f32: []const f32,
    row_scale: []f32,
    student_x: []const f32,
    teacher_x: []const f32,
    tokens: usize,
    rows: usize,
    cols: usize,
    cfg: FinalHeadKlConfig,
) !FinalHeadKlResult {
    if (tokens < 2 or rows == 0 or cols == 0) return error.InvalidShape;
    if (lm_head_f32.len != rows * cols or row_scale.len != rows or
        student_x.len != tokens * cols or teacher_x.len != tokens * cols)
    {
        return error.LengthMismatch;
    }
    const hc_opt = cfg.final_hc;
    const hch: usize = if (hc_opt) |hc| hc.hc_count * cols else 0;
    if (hc_opt) |hc| {
        if (hc.student_s.len != tokens * hch or hc.norm_w.len != hch or
            hc.w_down.len != hc.r_hc * hch or hc.w_up.len != hch * hc.r_hc)
        {
            return error.LengthMismatch;
        }
    }

    const n_val: usize = @max(@as(usize, 1), @min(tokens - 1, @as(usize, @intFromFloat(@round(@as(f64, @floatFromInt(tokens)) * cfg.val_frac)))));
    const n_tr: usize = tokens - n_val;
    const inv_tr: f64 = 1.0 / @as(f64, @floatFromInt(n_tr));
    const inv_val: f64 = 1.0 / @as(f64, @floatFromInt(n_val));
    const chunk: usize = @max(@as(usize, 1), cfg.chunk_tok);

    const scale0 = try allocator.dupe(f32, row_scale);
    defer allocator.free(scale0);
    const best_scale = try allocator.dupe(f32, row_scale);
    defer allocator.free(best_scale);

    const norm0 = if (hc_opt) |hc| try allocator.dupe(f32, hc.norm_w) else null;
    defer if (norm0) |n0| allocator.free(n0);
    const best_norm = if (hc_opt) |hc| try allocator.dupe(f32, hc.norm_w) else null;
    defer if (best_norm) |bn| allocator.free(bn);

    const g_rs = try allocator.alloc(f64, rows);
    defer allocator.free(g_rs);
    const m_rs = try allocator.alloc(f64, rows);
    defer allocator.free(m_rs);
    const v_rs = try allocator.alloc(f64, rows);
    defer allocator.free(v_rs);
    @memset(m_rs, 0.0);
    @memset(v_rs, 0.0);

    const g_nw = if (hc_opt != null) try allocator.alloc(f32, hch) else null;
    defer if (g_nw) |p| allocator.free(p);
    const m_nw = if (hc_opt != null) try allocator.alloc(f64, hch) else null;
    defer if (m_nw) |p| allocator.free(p);
    const v_nw = if (hc_opt != null) try allocator.alloc(f64, hch) else null;
    defer if (v_nw) |p| allocator.free(p);
    if (m_nw) |p| @memset(p, 0.0);
    if (v_nw) |p| @memset(p, 0.0);

    const t_logits = try allocator.alloc(f32, chunk * rows);
    defer allocator.free(t_logits);
    const s_dots = try allocator.alloc(f32, chunk * rows);
    defer allocator.free(s_dots);
    const d_logits = if (hc_opt != null) try allocator.alloc(f32, chunk * rows) else null;
    defer if (d_logits) |p| allocator.free(p);
    const d_x_chunk = if (hc_opt != null) try allocator.alloc(f32, chunk * cols) else null;
    defer if (d_x_chunk) |p| allocator.free(p);
    const d_s_chunk = if (hc_opt != null) try allocator.alloc(f32, chunk * hch) else null;
    defer if (d_s_chunk) |p| allocator.free(p);
    const p_t = try allocator.alloc(f64, rows);
    defer allocator.free(p_t);
    const log_pt = try allocator.alloc(f64, rows);
    defer allocator.free(log_pt);
    const p_s = try allocator.alloc(f64, rows);
    defer allocator.free(p_s);

    var init_tr_kl: f64 = 0.0;
    var final_tr_kl: f64 = 0.0;
    var init_val_kl: f64 = 0.0;
    var best_val_kl: f64 = std.math.inf(f64);
    var best_step: u32 = 0;
    var steps_run: u32 = 0;
    var stale: u32 = 0;

    const b1: f64 = 0.9;
    const b2: f64 = 0.999;
    const adam_eps: f64 = 1e-8;
    const total_evals: usize = @as(usize, cfg.steps) + 1;

    for (0..total_evals) |step| {
        @memset(g_rs, 0.0);
        if (g_nw) |p| @memset(p, 0.0);
        var tr_kl_sum: f64 = 0.0;
        var val_kl_sum: f64 = 0.0;

        var t0: usize = 0;
        while (t0 < tokens) : (t0 += chunk) {
            const m = @min(chunk, tokens - t0);
            q4_ops.matmulNt(teacher_x[t0 * cols ..][0 .. m * cols], lm_head_f32, t_logits[0 .. m * rows], m, rows, cols);
            if (hc_opt) |hc| {
                var fhc = try q4_ops.hcSublayerIn(
                    allocator,
                    hc.student_s[t0 * hch ..][0 .. m * hch],
                    hc.norm_w,
                    hc.w_down,
                    hc.w_up,
                    null,
                    m,
                    cols,
                    hc.hc_count,
                    hc.r_hc,
                    hc.eps,
                );
                defer fhc.deinit();
                q4_ops.matmulNt(fhc.blk_in, lm_head_f32, s_dots[0 .. m * rows], m, rows, cols);
            } else {
                q4_ops.matmulNt(student_x[t0 * cols ..][0 .. m * cols], lm_head_f32, s_dots[0 .. m * rows], m, rows, cols);
            }

            if (d_logits) |dl| @memset(dl[0 .. m * rows], 0.0);
            var chunk_has_tr = false;
            for (0..m) |li| {
                const is_val = (t0 + li >= n_tr);
                const tl = t_logits[li * rows ..][0..rows];
                const sd = s_dots[li * rows ..][0..rows];

                var mx_t: f64 = -std.math.inf(f64);
                var mx_s: f64 = -std.math.inf(f64);
                for (0..rows) |r| {
                    mx_t = @max(mx_t, @as(f64, tl[r]));
                    mx_s = @max(mx_s, @as(f64, sd[r]) * @as(f64, row_scale[r]));
                }
                var sum_t: f64 = 0.0;
                var sum_s: f64 = 0.0;
                for (0..rows) |r| {
                    const et = @exp(@as(f64, tl[r]) - mx_t);
                    const es = @exp(@as(f64, sd[r]) * @as(f64, row_scale[r]) - mx_s);
                    p_t[r] = et;
                    p_s[r] = es;
                    sum_t += et;
                    sum_s += es;
                }
                const lse_t = @log(sum_t);
                const lse_s = @log(sum_s);
                for (0..rows) |r| {
                    const pt = p_t[r] / sum_t;
                    const ps = p_s[r] / sum_s;
                    const lpt = (@as(f64, tl[r]) - mx_t) - lse_t;
                    const lps = (@as(f64, sd[r]) * @as(f64, row_scale[r]) - mx_s) - lse_s;
                    log_pt[r] = lpt;
                    if (pt > 0.0) {
                        const kl_inc = pt * (lpt - lps);
                        if (is_val) val_kl_sum += kl_inc else tr_kl_sum += kl_inc;
                    }
                    if (!is_val) {
                        chunk_has_tr = true;
                        const diff = (ps - pt) * inv_tr;
                        g_rs[r] += diff * @as(f64, sd[r]);
                        if (d_logits) |dl| dl[li * rows + r] = @floatCast(diff * @as(f64, row_scale[r]));
                    }
                }
            }
            if (hc_opt) |hc| {
                if (chunk_has_tr) {
                    q4_ops.matmulNn(d_logits.?[0 .. m * rows], lm_head_f32, d_x_chunk.?[0 .. m * cols], m, cols, rows);
                    @memset(d_s_chunk.?[0 .. m * hch], 0.0);
                    try q4_ops.hcSublayerInBackward(
                        allocator,
                        hc.student_s[t0 * hch ..][0 .. m * hch],
                        hc.norm_w,
                        hc.w_down,
                        hc.w_up,
                        null,
                        d_x_chunk.?[0 .. m * cols],
                        null,
                        d_s_chunk.?[0 .. m * hch],
                        g_nw.?,
                        m,
                        cols,
                        hc.hc_count,
                        hc.r_hc,
                        hc.eps,
                    );
                }
            }
        }

        const mean_tr = tr_kl_sum * inv_tr;
        const mean_val = val_kl_sum * inv_val;
        if (step == 0) {
            init_tr_kl = mean_tr;
            init_val_kl = mean_val;
            best_val_kl = mean_val;
            best_step = 0;
        } else if (mean_val < best_val_kl - 1e-7) {
            best_val_kl = mean_val;
            best_step = @intCast(step);
            stale = 0;
            @memcpy(best_scale, row_scale);
            if (hc_opt) |hc| @memcpy(best_norm.?, hc.norm_w);
        } else {
            stale += 1;
        }
        final_tr_kl = mean_tr;
        steps_run = @intCast(step);
        if (step == cfg.steps or (cfg.patience > 0 and stale >= cfg.patience)) break;

        if (cfg.l2_reg > 0.0) {
            for (0..rows) |r| {
                const s0: f64 = scale0[r];
                const denom = @max(s0 * s0, 1e-12);
                g_rs[r] += cfg.l2_reg * (@as(f64, row_scale[r]) - s0) / denom;
            }
        }
        const s1: f64 = @floatFromInt(step + 1);
        const bc1 = 1.0 - std.math.pow(f64, b1, s1);
        const bc2 = 1.0 - std.math.pow(f64, b2, s1);
        for (0..rows) |r| {
            m_rs[r] = b1 * m_rs[r] + (1.0 - b1) * g_rs[r];
            v_rs[r] = b2 * v_rs[r] + (1.0 - b2) * g_rs[r] * g_rs[r];
            const upd = cfg.lr * (m_rs[r] / bc1) / (@sqrt(v_rs[r] / bc2) + adam_eps);
            row_scale[r] = @floatCast(std.math.clamp(@as(f64, row_scale[r]) - upd, @as(f64, scale0[r]) * 0.5, @as(f64, scale0[r]) * 2.0));
        }
        if (hc_opt) |hc| {
            const gn = g_nw.?;
            const mn = m_nw.?;
            const vn = v_nw.?;
            const n0 = norm0.?;
            for (0..hch) |i| {
                const g_i = @as(f64, gn[i]) + cfg.l2_reg * (@as(f64, hc.norm_w[i]) - @as(f64, n0[i]));
                mn[i] = b1 * mn[i] + (1.0 - b1) * g_i;
                vn[i] = b2 * vn[i] + (1.0 - b2) * g_i * g_i;
                const upd = cfg.lr_norm * (mn[i] / bc1) / (@sqrt(vn[i] / bc2) + adam_eps);
                hc.norm_w[i] = @floatCast(std.math.clamp(@as(f64, hc.norm_w[i]) - upd, @as(f64, n0[i]) - 0.5, @as(f64, n0[i]) + 0.5));
            }
        }
    }

    const applied = best_step > 0 and best_val_kl < init_val_kl - 1e-7;
    if (applied) {
        @memcpy(row_scale, best_scale);
        if (hc_opt) |hc| @memcpy(hc.norm_w, best_norm.?);
    } else {
        @memcpy(row_scale, scale0);
        if (hc_opt) |hc| @memcpy(hc.norm_w, norm0.?);
    }
    return .{
        .init_tr_kl = init_tr_kl,
        .final_tr_kl = final_tr_kl,
        .init_val_kl = init_val_kl,
        .best_val_kl = best_val_kl,
        .best_step = best_step,
        .steps_run = steps_run,
        .applied = applied,
    };
}

/// Optional post-QAD whole-network frozen-code KL calibration over `final_hc.norm`
/// + `lm_head` `row_scale` (val-gated, byte-exact rollback if val KL does not drop).
pub fn runFinalKlCalibration(
    allocator: Allocator,
    norm_w: []f32,
    row_scale: []f32,
    q_deq_unit: []const f32,
    x_raw: []const f32,
    teacher_logits: []const f32,
    tokens: usize,
    rows: usize,
    cols: usize,
    mean_bpw: f64,
) !hi2_v7_quant.FrozenKlCalibResult {
    return hi2_v7_quant.calibrateScalesAndNormsKlFrozen(
        allocator,
        norm_w,
        row_scale,
        null,
        q_deq_unit,
        x_raw,
        teacher_logits,
        tokens,
        rows,
        cols,
        .{
            .mean_bpw = mean_bpw,
            .is_moe = false,
            .val_frac = 0.20,
        },
    );
}

test "qad_qwen4_model calibrateFinalHeadKlChunked reduces KL and rolls back cleanly (unit math only)" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x71E2_3344);
    const rng = prng.random();
    const tokens: usize = 20;
    const rows: usize = 16;
    const cols: usize = 8;
    const lm = try alloc.alloc(f32, rows * cols);
    defer alloc.free(lm);
    const tx = try alloc.alloc(f32, tokens * cols);
    defer alloc.free(tx);
    const sx = try alloc.alloc(f32, tokens * cols);
    defer alloc.free(sx);
    const rs = try alloc.alloc(f32, rows);
    defer alloc.free(rs);

    for (lm) |*v| v.* = rng.floatNorm(f32) * 0.4;
    for (tx, sx) |*tv, *sv| {
        const g = rng.floatNorm(f32);
        tv.* = g;
        sv.* = g * 0.65; // scaled down student logits -> row_scale > 1 should recover KL!
    }
    @memset(rs, 1.0);

    const res = try calibrateFinalHeadKlChunked(alloc, lm, rs, sx, tx, tokens, rows, cols, .{
        .steps = 60,
        .lr = 0.05,
        .l2_reg = 0.0,
        .chunk_tok = 6,
    });
    try std.testing.expect(res.applied);
    try std.testing.expect(res.best_val_kl < res.init_val_kl - 1e-3);

    // Exact match: rollback must leave row_scale untouched at 1.0.
    @memset(rs, 1.0);
    const res_id = try calibrateFinalHeadKlChunked(alloc, lm, rs, tx, tx, tokens, rows, cols, .{
        .steps = 5,
        .lr = 0.05,
        .chunk_tok = 6,
    });
    try std.testing.expect(!res_id.applied);
    for (rs) |v| try std.testing.expectEqual(@as(f32, 1.0), v);

    // Joint final_hc.norm + lm_head row_scale optimization check.
    const hc: usize = 2;
    const r_hc: usize = 4;
    const hch = hc * cols;
    const stu_s = try alloc.alloc(f32, tokens * hch);
    defer alloc.free(stu_s);
    const nw_t = try alloc.alloc(f32, hch);
    defer alloc.free(nw_t);
    const nw_s = try alloc.alloc(f32, hch);
    defer alloc.free(nw_s);
    const wd = try alloc.alloc(f32, r_hc * hch);
    defer alloc.free(wd);
    const wu = try alloc.alloc(f32, hch * r_hc);
    defer alloc.free(wu);
    for (stu_s) |*v| v.* = rng.floatNorm(f32);
    for (nw_t, nw_s) |*a, *b| {
        a.* = rng.floatNorm(f32) * 0.25;
        b.* = a.* + 0.2;
    }
    for (wd) |*v| v.* = rng.floatNorm(f32) * 0.3;
    for (wu) |*v| v.* = rng.floatNorm(f32) * 0.3;
    var tfhc = try q4_ops.hcSublayerIn(alloc, stu_s, nw_t, wd, wu, null, tokens, cols, hc, r_hc, 1e-6);
    defer tfhc.deinit();
    var sfhc = try q4_ops.hcSublayerIn(alloc, stu_s, nw_s, wd, wu, null, tokens, cols, hc, r_hc, 1e-6);
    defer sfhc.deinit();
    @memset(rs, 1.0);
    const res_hc = try calibrateFinalHeadKlChunked(alloc, lm, rs, sfhc.blk_in, tfhc.blk_in, tokens, rows, cols, .{
        .steps = 40,
        .lr = 0.02,
        .lr_norm = 0.03,
        .l2_reg = 0.0,
        .chunk_tok = 6,
        .final_hc = .{
            .student_s = stu_s,
            .norm_w = nw_s,
            .w_down = wd,
            .w_up = wu,
            .hc_count = hc,
            .r_hc = r_hc,
            .eps = 1e-6,
        },
    });
    try std.testing.expect(res_hc.applied);
    try std.testing.expect(res_hc.best_val_kl < res_hc.init_val_kl - 1e-4);
}

test "qad_qwen4_model expert knapsack promotes top 1-2% to plain8 and honors recipe bounds (unit math only)" {
    const alloc = std.testing.allocator;
    var energies: [128]f64 = undefined;
    for (&energies, 0..) |*e, i| e.* = 1.0 + @as(f64, @floatFromInt(i)) * 0.05;
    energies[127] = 100.0;
    energies[126] = 90.0;

    const cids_390 = try planRoutedExpertCodecs(alloc, &energies, .bpw_390);
    defer alloc.free(cids_390);
    try std.testing.expectEqual(@as(u8, q4_cfg.CID_PLAIN8), cids_390[127]);
    try std.testing.expectEqual(@as(u8, q4_cfg.CID_PLAIN8), cids_390[126]);

    var sum_bpw: f64 = 0.0;
    for (cids_390) |cid| {
        const spec = try hi2_v7.codeSpecV7(cid);
        sum_bpw += @as(f64, @floatFromInt(spec.bpw_x100)) / 100.0;
    }
    try std.testing.expect(sum_bpw / 128.0 <= q4_cfg.Recipe.bpw_390.routedMeanTargetBpw() + 0.05);

    const cids_375 = try planRoutedExpertCodecs(alloc, &energies, .bpw_375);
    defer alloc.free(cids_375);
    // ceil(128 * 0.020) = 3 worst-Fisher experts -> plain8.
    try std.testing.expectEqual(@as(u8, q4_cfg.CID_PLAIN8), cids_375[127]);
    try std.testing.expectEqual(@as(u8, q4_cfg.CID_PLAIN8), cids_375[126]);
    try std.testing.expectEqual(@as(u8, q4_cfg.CID_PLAIN8), cids_375[125]);
    var sum_bpw_375: f64 = 0.0;
    for (cids_375) |cid| {
        const spec = try hi2_v7.codeSpecV7(cid);
        if (cid != q4_cfg.CID_PLAIN8) {
            try std.testing.expect(spec.bpw_x100 >= 325 and spec.bpw_x100 <= 425);
        }
        sum_bpw_375 += @as(f64, @floatFromInt(spec.bpw_x100)) / 100.0;
    }
    try std.testing.expect(sum_bpw_375 / 128.0 <= q4_cfg.Recipe.bpw_375.routedMeanTargetBpw() + 0.05);

    const cids_350 = try planRoutedExpertCodecs(alloc, &energies, .bpw_350);
    defer alloc.free(cids_350);
    try std.testing.expectEqual(@as(u8, q4_cfg.CID_PLAIN8), cids_350[127]);

    var x: [2 * 128]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x55AA);
    const rng = prng.random();
    for (&x) |*v| v.* = rng.floatNorm(f32);
    const hb = try accumInputHessianBlocks(alloc, &x, 2, 128, 128);
    defer alloc.free(hb);
    try std.testing.expectEqual(@as(usize, 128 * 128), hb.len);
    try std.testing.expectApproxEqAbs(hb[3 * 128 + 11], hb[11 * 128 + 3], 1e-12);
}

test "qad_qwen4_model upgraded bpw_375 knapsack on 256 experts honors 3.25..4.25 ladder and 2.0% plain8 promotion" {
    const alloc = std.testing.allocator;
    var energies: [256]f64 = undefined;
    for (&energies, 0..) |*e, i| e.* = 1.0 + @as(f64, @floatFromInt(i)) * 0.05;
    // Top 6 worst-Fisher experts (ceil(256 * 0.020) = 6).
    for (250..256) |i| energies[i] = 100.0 + @as(f64, @floatFromInt(i - 250)) * 10.0;

    const cids_375 = try planRoutedExpertCodecs(alloc, &energies, .bpw_375);
    defer alloc.free(cids_375);

    var n_p8: usize = 0;
    var sum_bpw: f64 = 0.0;
    for (cids_375, 0..) |cid, i| {
        if (i >= 250) try std.testing.expectEqual(@as(u8, q4_cfg.CID_PLAIN8), cid);
        const spec = try hi2_v7.codeSpecV7(cid);
        if (cid == q4_cfg.CID_PLAIN8) {
            n_p8 += 1;
        } else {
            // No 3.00 bpw floor; unlocks 4.25 bpw (cid=10).
            try std.testing.expect(spec.bpw_x100 >= 325 and spec.bpw_x100 <= 425);
        }
        sum_bpw += @as(f64, @floatFromInt(spec.bpw_x100)) / 100.0;
    }
    try std.testing.expectEqual(@as(usize, 6), n_p8);
    try std.testing.expect(sum_bpw / 256.0 <= q4_cfg.Recipe.bpw_375.routedMeanTargetBpw() + 0.05);
    try std.testing.expect(sum_bpw / 256.0 >= 3.55);
}

test "qad_qwen4_model plain8 dense export round-trip achieves NMSE < 1e-4" {
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0xC0DE_8823);
    const rng = prng.random();
    const rows: u32 = 64;
    const cols: u32 = 256;
    const orig = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(orig);
    for (orig) |*v| v.* = rng.floatNorm(f32) * 0.35;
    // Also exercise an all-zero row edge case.
    @memset(orig[7 * cols ..][0..cols], 0.0);

    var enc = try quantizeDensePlain8V7(alloc, orig, rows, cols);
    defer enc.deinit(alloc);
    try std.testing.expectEqual(@as(usize, (rows / 16) * (cols / 16) * 64), enc.codes.len);
    try std.testing.expectEqual(@as(usize, rows), enc.row_scale.len);
    try std.testing.expectEqual(@as(f32, 0.0), enc.row_scale[7]);

    const deq = try alloc.alloc(f32, orig.len);
    defer alloc.free(deq);
    try dequantizePlain8DenseV7Into(alloc, &enc, deq);

    var err_ss: f64 = 0.0;
    var sig_ss: f64 = 0.0;
    for (orig, deq) |a, b| {
        const d = @as(f64, a) - @as(f64, b);
        err_ss += d * d;
        sig_ss += @as(f64, a) * @as(f64, a);
    }
    const nmse = err_ss / @max(sig_ss, 1e-12);
    try std.testing.expect(nmse < 1e-4);
    for (deq[7 * cols ..][0..cols]) |v| try std.testing.expectEqual(@as(f32, 0.0), v);

    // Verify in-place helper matches standalone encode + dequantize.
    const inplace = try alloc.dupe(f32, orig);
    defer alloc.free(inplace);
    var enc2 = try quantizePlain8AndDequantInplace(alloc, inplace, rows, cols);
    defer enc2.deinit(alloc);
    try std.testing.expectEqualSlices(u32, enc.codes, enc2.codes);
    try std.testing.expectEqualSlices(f32, enc.row_scale, enc2.row_scale);
    try std.testing.expectEqualSlices(f32, deq, inplace);
}
