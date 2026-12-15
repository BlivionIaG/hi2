// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Dequantize an HI2 v6.2 slim safetensors checkpoint into an HF-compatible
//! FP16 `model.safetensors` plus config/tokenizer/generation sidecar files.
//!
//! Quantized tensors (`<prefix>.hi2v6_codes`, `<prefix>.hi2v6_tile_code_id`,
//! `<prefix>.hi2v6_row_scale`, optional `<prefix>.hi2v6_blk_scale`, optional
//! `<prefix>.hi2v6_cb3_a` / `_b`) are decoded with the canonical
//! `hi2_v6.dequantizeLinearV6F64` exact FP64 dequantization path (strict tile
//! decode, per-row and optional per-block scales, inverse FWHT-128 with column
//! signs, and optional outer unrotation). Parameters match the quantizer's
//! `quantization_config`: `rot_in=128`, `rot_out=1`, `outer_svh=true`,
//! `col_seed=SEED_COL`, `col_off=row_off=0`. Unquantized tensors are copied unchanged.

const std = @import("std");
const v6 = @import("hi2_v6");
const sfp = @import("safetensors_portable");
const sw = @import("safetensors_write");

const CODES_SUFFIX = ".hi2v6_codes";
const TILE_ID_SUFFIX = ".hi2v6_tile_code_id";
const ROW_SCALE_SUFFIX = ".hi2v6_row_scale";
const BLK_SCALE_SUFFIX = ".hi2v6_blk_scale";
const CB3_A_SUFFIX = ".hi2v6_cb3_a";
const CB3_B_SUFFIX = ".hi2v6_cb3_b";
const ROT_BLOCK: usize = 128;

pub const DequantStats = struct {
    /// Total tensors written to `model.safetensors`.
    tensors: usize = 0,
    /// Tensors decoded from `hi2v6_*` wire fields.
    quantized_tensors: usize = 0,
    /// Unquantized tensors copied through unchanged.
    unquantized_tensors: usize = 0,
    /// Total elements across all output tensors.
    weights: usize = 0,
    /// Elements decoded from quantized tensors.
    quantized_weights: usize = 0,
    /// Sum of output tensor payload bytes.
    payload_bytes: usize = 0,
    /// Total `model.safetensors` file bytes (header + payload).
    bytes: usize = 0,
    /// Config/tokenizer/generation sidecar files copied from the source dir.
    copied_files: usize = 0,
};

const DecodedTensor = struct {
    rows: usize,
    cols: usize,
    data: []u8,
};

fn expectDType(meta: *const sfp.TensorMeta, want: sfp.DType) !void {
    if (meta.dtype != want) return error.DTypeMismatch;
}

fn isHi2V6FieldName(name: []const u8) bool {
    const suffixes = [_][]const u8{
        CODES_SUFFIX,
        TILE_ID_SUFFIX,
        ROW_SCALE_SUFFIX,
        BLK_SCALE_SUFFIX,
        ".hi2v6_tile_off",
        ".hi2v6_cb3_a",
        ".hi2v6_cb3_b",
        ".hi2v6_part_off",
    };
    for (suffixes) |suffix| {
        if (std.mem.endsWith(u8, name, suffix)) return true;
    }
    return false;
}

const DecodedF64 = struct {
    rows: usize,
    cols: usize,
    data: []f64,
};

fn readCb3Field(
    allocator: std.mem.Allocator,
    sf: *const sfp.SafetensorsFile,
    prefix: []const u8,
    suffix: []const u8,
) !?[8]i8 {
    const name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, suffix });
    defer allocator.free(name);
    const meta = sf.get(name) orelse return null;
    try expectDType(meta, .i8);
    if (meta.numel() != 8) return error.ShapeMismatch;
    const bytes = sf.data(meta);
    if (bytes.len != 8) return error.ShapeMismatch;
    var out: [8]i8 = undefined;
    for (0..8) |i| out[i] = @bitCast(bytes[i]);
    return out;
}

/// Decode one quantized tensor into FP64 using `hi2_v6.dequantizeLinearV6F64`.
fn decodeQuantizedTensorF64(
    allocator: std.mem.Allocator,
    sf: *const sfp.SafetensorsFile,
    prefix: []const u8,
    codes_meta: *const sfp.TensorMeta,
) !DecodedF64 {
    const ids_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, TILE_ID_SUFFIX });
    defer allocator.free(ids_name);
    const ids_meta = sf.get(ids_name) orelse return error.MissingHi2V6Tensor;

    const scale_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, ROW_SCALE_SUFFIX });
    defer allocator.free(scale_name);
    const scale_meta = sf.get(scale_name) orelse return error.MissingHi2V6Tensor;

    const blk_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, BLK_SCALE_SUFFIX });
    defer allocator.free(blk_name);
    const blk_meta_opt = sf.get(blk_name);

    if (codes_meta.ndim != 1 or ids_meta.ndim != 1 or scale_meta.ndim != 1) {
        return error.ShapeMismatch;
    }
    try expectDType(codes_meta, .i32);
    try expectDType(ids_meta, .u8);
    try expectDType(scale_meta, .f32);

    const rows = scale_meta.numel();
    if (rows == 0 or rows % v6.TILE_H_V6 != 0) return error.InvalidHi2V6Shape;
    const scale_bytes = sf.data(scale_meta);
    if (scale_bytes.len != rows * 4) return error.ShapeMismatch;

    const ids_bytes = sf.data(ids_meta);
    if (ids_bytes.len != ids_meta.numel()) return error.ShapeMismatch;
    const n_rt = rows / v6.TILE_H_V6;

    const codes_numel = codes_meta.numel();
    const codes_bytes = sf.data(codes_meta);
    if (codes_bytes.len != codes_numel * 4) return error.ShapeMismatch;

    const per_strip_ids = ids_bytes.len == n_rt;
    var n_tiles: usize = undefined;
    var cols: usize = undefined;
    if (per_strip_ids) {
        var words_per_strip: usize = 0;
        for (ids_bytes) |cid| {
            const spec = try v6.codeSpec(cid);
            words_per_strip = std.math.add(usize, words_per_strip, spec.n_words) catch
                return error.InvalidHi2V6TileBounds;
        }
        if (words_per_strip == 0 or codes_numel % words_per_strip != 0) {
            return error.ShapeMismatch;
        }
        const n_kt = codes_numel / words_per_strip;
        if (n_kt == 0) return error.ShapeMismatch;
        n_tiles = n_rt * n_kt;
        cols = n_kt * v6.TILE_W_V6;
    } else {
        if (ids_bytes.len == 0 or ids_bytes.len % n_rt != 0) return error.ShapeMismatch;
        n_tiles = ids_bytes.len;
        const n_kt = n_tiles / n_rt;
        cols = n_kt * v6.TILE_W_V6;
    }
    if (rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32)) return error.ShapeMismatch;
    if (cols % ROT_BLOCK != 0) return error.InvalidRotationLength;
    if (codes_numel > std.math.maxInt(u32)) return error.InvalidHi2V6TileBounds;

    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    defer allocator.free(tile_off);
    const tile_ids = try allocator.alloc(u8, n_tiles);
    defer allocator.free(tile_ids);

    tile_off[0] = 0;
    if (per_strip_ids) {
        const n_kt = cols / v6.TILE_W_V6;
        for (0..n_rt) |rt| {
            const cid = ids_bytes[rt];
            const spec = try v6.codeSpec(cid);
            for (0..n_kt) |kt| {
                const tid = rt * n_kt + kt;
                tile_ids[tid] = cid;
                tile_off[tid + 1] = std.math.add(u32, tile_off[tid], spec.n_words) catch
                    return error.InvalidHi2V6TileBounds;
            }
        }
    } else {
        for (0..n_tiles) |tid| {
            const cid = ids_bytes[tid];
            const spec = try v6.codeSpec(cid);
            tile_ids[tid] = cid;
            tile_off[tid + 1] = std.math.add(u32, tile_off[tid], spec.n_words) catch
                return error.InvalidHi2V6TileBounds;
        }
    }
    if (tile_off[n_tiles] != codes_numel) return error.ShapeMismatch;

    const codes = try allocator.alloc(u32, codes_numel);
    defer allocator.free(codes);
    for (0..codes_numel) |i| {
        codes[i] = std.mem.readInt(u32, codes_bytes[i * 4 ..][0..4], .little);
    }

    const row_scale = try allocator.alloc(f32, rows);
    defer allocator.free(row_scale);
    for (0..rows) |r| {
        row_scale[r] = @bitCast(std.mem.readInt(u32, scale_bytes[r * 4 ..][0..4], .little));
    }

    var blk_scale_bits: ?[]u16 = null;
    defer if (blk_scale_bits) |b| allocator.free(b);
    var blk_k: u32 = 0;
    if (blk_meta_opt) |blk_meta| {
        try expectDType(blk_meta, .f16);
        var n_blk: usize = 0;
        if (blk_meta.ndim == 2) {
            if (blk_meta.shape[0] != rows) return error.ShapeMismatch;
            n_blk = blk_meta.shape[1];
        } else if (blk_meta.ndim == 1) {
            if (blk_meta.numel() % rows != 0) return error.ShapeMismatch;
            n_blk = blk_meta.numel() / rows;
        } else {
            return error.ShapeMismatch;
        }
        if (n_blk == 0 or cols % n_blk != 0) return error.InvalidHi2V6BlkScale;
        blk_k = @intCast(cols / n_blk);
        const blk_bytes = sf.data(blk_meta);
        if (blk_bytes.len != rows * n_blk * 2) return error.ShapeMismatch;
        const bits = try allocator.alloc(u16, rows * n_blk);
        blk_scale_bits = bits;
        for (0..bits.len) |i| {
            bits[i] = std.mem.readInt(u16, blk_bytes[i * 2 ..][0..2], .little);
        }
    }

    const cb3_a = try readCb3Field(allocator, sf, prefix, CB3_A_SUFFIX);
    const cb3_b = try readCb3Field(allocator, sf, prefix, CB3_B_SUFFIX);
    const blk_scale_param: ?[]const u16 = if (blk_scale_bits) |b| b else null;

    // Canonical exact FP64 dequantization. Parameters match quantize-model's
    // `quantization_config`: rot_in=128, rot_out=1, outer_svh=true,
    // col_seed=SEED_COL, row_seed=SEED_ROW_V6, col_off=row_off=0.
    const data = try v6.dequantizeLinearV6F64(
        allocator,
        codes,
        tile_off,
        tile_ids,
        row_scale,
        @intCast(rows),
        @intCast(cols),
        .{
            .rot_in = @intCast(ROT_BLOCK),
            .rot_out = 1,
            .outer_svh = true,
            .col_seed = v6.SEED_COL,
            .row_seed = v6.SEED_ROW_V6,
            .col_off = 0,
            .row_off = 0,
            .cb3_a = cb3_a,
            .cb3_b = cb3_b,
            .blk_scale = blk_scale_param,
            .blk_k = blk_k,
        },
    );
    return .{ .rows = rows, .cols = cols, .data = data };
}

fn decodeQuantizedTensor(
    allocator: std.mem.Allocator,
    sf: *const sfp.SafetensorsFile,
    prefix: []const u8,
    codes_meta: *const sfp.TensorMeta,
) !DecodedTensor {
    const decoded = try decodeQuantizedTensorF64(allocator, sf, prefix, codes_meta);
    defer allocator.free(decoded.data);
    const elems = std.math.mul(usize, decoded.rows, decoded.cols) catch return error.ShapeMismatch;
    const out_len = std.math.mul(usize, elems, 2) catch return error.ShapeMismatch;
    const out_bytes = try allocator.alloc(u8, out_len);
    errdefer allocator.free(out_bytes);
    for (decoded.data, 0..) |v, i| {
        const h: f16 = @floatCast(v);
        std.mem.writeInt(u16, out_bytes[i * 2 ..][0..2], @bitCast(h), .little);
    }
    return .{ .rows = decoded.rows, .cols = decoded.cols, .data = out_bytes };
}

fn isSidecarFileName(name: []const u8) bool {
    if (std.mem.startsWith(u8, name, "tokenizer")) return true;
    const exact = [_][]const u8{
        "config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "added_tokens.json",
        "sentencepiece.bpe.model",
        "spiece.model",
        "chat_template.jinja",
        "chat_template.json",
        "qwen.tiktoken",
        "tiktoken.model",
    };
    for (exact) |candidate| {
        if (std.mem.eql(u8, name, candidate)) return true;
    }
    return false;
}

fn copySidecarFiles(
    io: std.Io,
    quant_path: []const u8,
    out_dir: []const u8,
) !usize {
    const src_dir_path = std.fs.path.dirname(quant_path) orelse ".";
    var src_dir = try std.Io.Dir.cwd().openDir(io, src_dir_path, .{ .iterate = true });
    defer src_dir.close(io);
    var dst_dir = try std.Io.Dir.cwd().openDir(io, out_dir, .{});
    defer dst_dir.close(io);

    var copied: usize = 0;
    var it = src_dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .directory) continue;
        if (!isSidecarFileName(entry.name)) continue;
        try src_dir.copyFile(entry.name, dst_dir, entry.name, io, .{ .replace = true });
        copied += 1;
    }
    return copied;
}

/// Decode every HI2 v6.2 quantized tensor in `quant_path` to FP16, preserve
/// unquantized tensors, and write `out_dir/model.safetensors` plus any
/// config/tokenizer/generation files present beside `quant_path`.
pub fn dequantModel(
    allocator: std.mem.Allocator,
    quant_path: []const u8,
    out_dir: []const u8,
    out: *std.Io.Writer,
) !DequantStats {
    const io = std.Io.Threaded.global_single_threaded.io();
    var stats: DequantStats = .{};

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    var quant_sf = try sfp.SafetensorsFile.open(allocator, io, quant_path);
    defer quant_sf.deinit();

    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var fields = std.ArrayList(sw.Field).empty;
    defer fields.deinit(allocator);

    var owned_buffers = std.ArrayList([]u8).empty;
    defer {
        for (owned_buffers.items) |buf| allocator.free(buf);
        owned_buffers.deinit(allocator);
    }

    for (quant_sf.tensors) |*meta| {
        if (std.mem.endsWith(u8, meta.name, CODES_SUFFIX)) {
            const prefix = meta.name[0 .. meta.name.len - CODES_SUFFIX.len];
            const decoded = try decodeQuantizedTensor(allocator, &quant_sf, prefix, meta);
            owned_buffers.append(allocator, decoded.data) catch |err| {
                allocator.free(decoded.data);
                return err;
            };
            const name = if (std.mem.endsWith(u8, prefix, ".weight"))
                try arena.dupe(u8, prefix)
            else
                try std.fmt.allocPrint(arena, "{s}.weight", .{prefix});
            const shape = try arena.alloc(usize, 2);
            shape[0] = decoded.rows;
            shape[1] = decoded.cols;
            try fields.append(allocator, .{
                .name = name,
                .dtype = "F16",
                .shape = shape,
                .data = decoded.data,
            });
            const elems = std.math.mul(usize, decoded.rows, decoded.cols) catch
                return error.ShapeMismatch;
            stats.tensors += 1;
            stats.quantized_tensors += 1;
            stats.weights += elems;
            stats.quantized_weights += elems;
            stats.payload_bytes += decoded.data.len;
            continue;
        }
        if (isHi2V6FieldName(meta.name)) continue;
        try fields.append(allocator, .{
            .name = meta.name,
            .dtype = meta.dtype.name(),
            .shape = meta.shapeSlice(),
            .data = quant_sf.data(meta),
        });
        stats.tensors += 1;
        stats.unquantized_tensors += 1;
        stats.weights += meta.numel();
        stats.payload_bytes += meta.data_off_end - meta.data_off_start;
    }

    const model_path = try std.fs.path.join(arena, &.{ out_dir, "model.safetensors" });
    try sw.write(allocator, io, model_path, fields.items);

    {
        const file = if (std.fs.path.isAbsolute(model_path))
            try std.Io.Dir.openFileAbsolute(io, model_path, .{})
        else
            try std.Io.Dir.cwd().openFile(io, model_path, .{});
        defer file.close(io);
        const st = try file.stat(io);
        stats.bytes = @intCast(st.size);
    }

    stats.copied_files = try copySidecarFiles(io, quant_path, out_dir);

    try out.print(
        "dequant-model: {d} tensors ({d} quantized, {d} unquantized), {d} weights, {d} bytes -> {s} ({d} sidecar files copied)\n",
        .{
            stats.tensors,
            stats.quantized_tensors,
            stats.unquantized_tensors,
            stats.weights,
            stats.bytes,
            model_path,
            stats.copied_files,
        },
    );
    return stats;
}

fn hexNibble(c: u8) !u8 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        else => error.InvalidFixtureHex,
    };
}

fn decodeHexBytes(out: []u8, hex: []const u8) !void {
    if (hex.len != out.len * 2) return error.InvalidFixtureHex;
    for (out, 0..) |*b, i| {
        const hi = try hexNibble(hex[i * 2]);
        const lo = try hexNibble(hex[i * 2 + 1]);
        b.* = (hi << 4) | lo;
    }
}

fn packPlain8Words(
    rows: usize,
    cols: usize,
    q: []const i8,
    out_words: []u32,
) void {
    const n_tiles = (rows / 16) * (cols / 16);
    const n_kt = cols / 16;
    const n_words: usize = 64;
    for (0..n_tiles) |tid| {
        const rt = tid / n_kt;
        const kt = tid % n_kt;
        var tile_q: [256]i8 = undefined;
        for (0..16) |tr| {
            for (0..16) |tc| {
                tile_q[tr * 16 + tc] = q[(rt * 16 + tr) * cols + kt * 16 + tc];
            }
        }
        for (0..n_words) |w| {
            const lane = tile_q[w * 4 ..][0..4];
            out_words[tid * n_words + w] =
                @as(u32, @as(u8, @bitCast(lane[0]))) |
                (@as(u32, @as(u8, @bitCast(lane[1]))) << 8) |
                (@as(u32, @as(u8, @bitCast(lane[2]))) << 16) |
                (@as(u32, @as(u8, @bitCast(lane[3]))) << 24);
        }
    }
}

test "dequantModel decodes 16x128 HI2 v6.2 tensors and copies sidecars" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    const n_tiles = (rows / 16) * (cols / 16);
    const n_words: usize = 64;
    const cid: u8 = 23; // plain8
    const row_scale: f32 = 0.5;

    var q_plain: [rows * cols]i8 = undefined;
    for (&q_plain, 0..) |*v, i| {
        v.* = @intCast(@as(i32, @intCast((i * 13) % 29)) - 14);
    }
    var words_plain: [n_tiles * n_words]u32 = undefined;
    packPlain8Words(rows, cols, &q_plain, &words_plain);
    const scales: [rows]f32 = @splat(row_scale);
    const ids_plain = [_]u8{cid};

    var q_blk: [rows * cols]i8 = undefined;
    for (&q_blk, 0..) |*v, i| {
        v.* = @intCast(@as(i32, @intCast((i * 7 + 3) % 31)) - 15);
    }
    var words_blk: [n_tiles * n_words]u32 = undefined;
    packPlain8Words(rows, cols, &q_blk, &words_blk);
    var ids_blk: [n_tiles]u8 = undefined;
    @memset(&ids_blk, cid);
    var blk_scales: [rows]f16 = undefined;
    for (0..rows) |r| {
        blk_scales[r] = @floatCast(0.25 + 0.125 * @as(f32, @floatFromInt(r % 5)));
    }

    const bias: [cols]f32 = blk: {
        var values: [cols]f32 = undefined;
        for (&values, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * -0.25;
        break :blk values;
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &dir_buf);
    const root = dir_buf[0..dir_len];
    const quant_path = try std.fmt.allocPrint(allocator, "{s}/quant.safetensors", .{root});
    defer allocator.free(quant_path);
    const out_dir = try std.fmt.allocPrint(allocator, "{s}/out", .{root});
    defer allocator.free(out_dir);

    const codes_shape = [_]usize{words_plain.len};
    const ids_plain_shape = [_]usize{ids_plain.len};
    const scale_shape = [_]usize{rows};
    const blk_ids_shape = [_]usize{ids_blk.len};
    const blk_shape = [_]usize{ rows, 1 };
    const bias_shape = [_]usize{cols};
    try sw.write(allocator, std.testing.io, quant_path, &.{
        .{
            .name = "layer.hi2v6_codes",
            .dtype = "I32",
            .shape = &codes_shape,
            .data = std.mem.sliceAsBytes(&words_plain),
        },
        .{
            .name = "layer.hi2v6_tile_code_id",
            .dtype = "U8",
            .shape = &ids_plain_shape,
            .data = &ids_plain,
        },
        .{
            .name = "layer.hi2v6_row_scale",
            .dtype = "F32",
            .shape = &scale_shape,
            .data = std.mem.sliceAsBytes(&scales),
        },
        .{
            .name = "block.hi2v6_codes",
            .dtype = "I32",
            .shape = &codes_shape,
            .data = std.mem.sliceAsBytes(&words_blk),
        },
        .{
            .name = "block.hi2v6_tile_code_id",
            .dtype = "U8",
            .shape = &blk_ids_shape,
            .data = &ids_blk,
        },
        .{
            .name = "block.hi2v6_row_scale",
            .dtype = "F32",
            .shape = &scale_shape,
            .data = std.mem.sliceAsBytes(&scales),
        },
        .{
            .name = "block.hi2v6_blk_scale",
            .dtype = "F16",
            .shape = &blk_shape,
            .data = std.mem.sliceAsBytes(&blk_scales),
        },
        .{
            .name = "layer.bias",
            .dtype = "F32",
            .shape = &bias_shape,
            .data = std.mem.sliceAsBytes(&bias),
        },
    });

    const config_text = "{\"model_type\":\"test\"}";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = config_text });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "tokenizer_config.json", .data = "{}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "generation_config.json", .data = "{}" });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "notes.txt", .data = "not a sidecar" });

    var report_buf: [512]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&report_buf);
    const stats = try dequantModel(allocator, quant_path, out_dir, &disc.writer);

    try std.testing.expectEqual(@as(usize, 3), stats.tensors);
    try std.testing.expectEqual(@as(usize, 2), stats.quantized_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.unquantized_tensors);
    try std.testing.expectEqual(@as(usize, rows * cols * 2 + cols), stats.weights);
    try std.testing.expectEqual(@as(usize, rows * cols * 2), stats.quantized_weights);
    try std.testing.expectEqual(@as(usize, rows * cols * 2 * 2 + cols * 4), stats.payload_bytes);
    try std.testing.expect(stats.bytes > stats.payload_bytes);
    try std.testing.expectEqual(@as(usize, 4), stats.copied_files);
    try std.testing.expect(disc.fullCount() > 0);

    const model_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{out_dir});
    defer allocator.free(model_path);
    var out_sf = try sfp.SafetensorsFile.open(allocator, std.testing.io, model_path);
    defer out_sf.deinit();
    try std.testing.expectEqual(@as(usize, 3), out_sf.tensors.len);

    const layer_meta = out_sf.get("layer.weight") orelse return error.MissingTensor;
    try std.testing.expectEqual(sfp.DType.f16, layer_meta.dtype);
    try std.testing.expectEqual(@as(u8, 2), layer_meta.ndim);
    try std.testing.expectEqualSlices(usize, &.{ rows, cols }, layer_meta.shapeSlice());
    const layer_data = out_sf.data(layer_meta);
    try std.testing.expectEqual(@as(usize, rows * cols * 2), layer_data.len);
    for (0..rows) |r| {
        var expected_row: [cols]f64 = undefined;
        for (0..cols) |c| {
            expected_row[c] = @as(f64, @floatFromInt(q_plain[r * cols + c])) * row_scale;
        }
        v6.fwhtTileInplaceF64(&expected_row, 128);
        for (0..cols) |c| expected_row[c] *= v6.pwSgnF64(@intCast(c), v6.SEED_COL);
        for (0..cols) |c| {
            const i = r * cols + c;
            const bits = std.mem.readInt(u16, layer_data[i * 2 ..][0..2], .little);
            const got: f16 = @bitCast(bits);
            try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(got))));
            const expected: f16 = @floatCast(expected_row[c]);
            try std.testing.expectEqual(expected, got);
        }
    }

    const block_meta = out_sf.get("block.weight") orelse return error.MissingTensor;
    try std.testing.expectEqual(sfp.DType.f16, block_meta.dtype);
    try std.testing.expectEqualSlices(usize, &.{ rows, cols }, block_meta.shapeSlice());
    const block_data = out_sf.data(block_meta);
    try std.testing.expectEqual(@as(usize, rows * cols * 2), block_data.len);
    for (0..rows) |r| {
        const bscale: f64 = @floatCast(blk_scales[r]);
        var expected_row: [cols]f64 = undefined;
        for (0..cols) |c| {
            const idx = r * cols + c;
            expected_row[c] = (@as(f64, @floatFromInt(q_blk[idx])) * bscale) * @as(f64, row_scale);
        }
        v6.fwhtTileInplaceF64(&expected_row, 128);
        for (0..cols) |c| expected_row[c] *= v6.pwSgnF64(@intCast(c), v6.SEED_COL);
        for (0..cols) |c| {
            const idx = r * cols + c;
            const bits = std.mem.readInt(u16, block_data[idx * 2 ..][0..2], .little);
            const got: f16 = @bitCast(bits);
            try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(got))));
            const expected: f16 = @floatCast(expected_row[c]);
            try std.testing.expectEqual(expected, got);
        }
    }

    const bias_meta = out_sf.get("layer.bias") orelse return error.MissingTensor;
    try std.testing.expectEqual(sfp.DType.f32, bias_meta.dtype);
    try std.testing.expectEqualSlices(usize, &.{cols}, bias_meta.shapeSlice());
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&bias), out_sf.data(bias_meta));

    const config_out = try tmp.dir.readFileAlloc(std.testing.io, "out/config.json", allocator, .limited(1024));
    defer allocator.free(config_out);
    try std.testing.expectEqualStrings(config_text, config_out);
    const tok_out = try tmp.dir.readFileAlloc(std.testing.io, "out/tokenizer.json", allocator, .limited(1024));
    defer allocator.free(tok_out);
    try std.testing.expectEqualStrings("{}", tok_out);
    const gen_out = try tmp.dir.readFileAlloc(std.testing.io, "out/generation_config.json", allocator, .limited(1024));
    defer allocator.free(gen_out);
    try std.testing.expectEqualStrings("{}", gen_out);
    try std.testing.expectError(
        error.FileNotFound,
        tmp.dir.readFileAlloc(std.testing.io, "out/notes.txt", allocator, .limited(1024)),
    );
}

test "dequantModel round-trips 16x256 forward-rotated plain8 tensor" {
    const allocator = std.testing.allocator;
    // Mirrors the quantizer's forward `rot1d` (column signs, then FWHT-128);
    // test-only so the module keeps a single inverse rotation implementation.
    const forwardRot1dRow = struct {
        fn apply(row: []f32) void {
            var base: usize = 0;
            while (base < row.len) : (base += 128) {
                var tmp: [128]f64 = undefined;
                for (0..128) |j| {
                    tmp[j] = @as(f64, row[base + j]) *
                        v6.pwSgnF64(@as(u32, @intCast(base + j)), v6.SEED_COL);
                }
                v6.fwhtTileInplaceF64(&tmp, 128);
                for (0..128) |j| row[base + j] = @floatCast(tmp[j]);
            }
        }
    }.apply;
    const rows: usize = 16;
    const cols: usize = 256;
    const n_tiles = (rows / 16) * (cols / 16);
    const n_words: usize = 64;
    const cid: u8 = 23;

    var prng = std.Random.DefaultPrng.init(0x51ce);
    const rng = prng.random();
    var src: [rows * cols]f32 = undefined;
    for (&src) |*v| v.* = rng.floatNorm(f32) * 0.5;

    var q: [rows * cols]i8 = undefined;
    var row_scales: [rows]f32 = undefined;
    for (0..rows) |r| {
        var rotated: [cols]f32 = undefined;
        @memcpy(rotated[0..], src[r * cols ..][0..cols]);
        forwardRot1dRow(&rotated);
        var max_abs: f64 = 0;
        for (rotated) |v| max_abs = @max(max_abs, @abs(@as(f64, v)));
        const scale: f32 = if (max_abs > 0) @floatCast(max_abs / 127.0) else 1.0;
        row_scales[r] = scale;
        for (0..cols) |c| {
            const raw = @as(f64, rotated[c]) / @as(f64, scale);
            const qf = std.math.clamp(@round(raw), -127.0, 127.0);
            q[r * cols + c] = @intFromFloat(qf);
        }
    }

    var words: [n_tiles * n_words]u32 = undefined;
    packPlain8Words(rows, cols, &q, &words);
    const ids = [_]u8{cid};

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &dir_buf);
    const root = dir_buf[0..dir_len];
    const quant_path = try std.fmt.allocPrint(allocator, "{s}/quant.safetensors", .{root});
    defer allocator.free(quant_path);
    const out_dir = try std.fmt.allocPrint(allocator, "{s}/out", .{root});
    defer allocator.free(out_dir);

    const codes_shape = [_]usize{words.len};
    const ids_shape = [_]usize{ids.len};
    const scale_shape = [_]usize{rows};
    try sw.write(allocator, std.testing.io, quant_path, &.{
        .{
            .name = "roundtrip.hi2v6_codes",
            .dtype = "I32",
            .shape = &codes_shape,
            .data = std.mem.sliceAsBytes(&words),
        },
        .{
            .name = "roundtrip.hi2v6_tile_code_id",
            .dtype = "U8",
            .shape = &ids_shape,
            .data = &ids,
        },
        .{
            .name = "roundtrip.hi2v6_row_scale",
            .dtype = "F32",
            .shape = &scale_shape,
            .data = std.mem.sliceAsBytes(&row_scales),
        },
    });

    var report_buf: [512]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&report_buf);
    const stats = try dequantModel(allocator, quant_path, out_dir, &disc.writer);
    try std.testing.expectEqual(@as(usize, 1), stats.tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.quantized_tensors);
    try std.testing.expectEqual(@as(usize, rows * cols), stats.weights);

    const model_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{out_dir});
    defer allocator.free(model_path);
    var out_sf = try sfp.SafetensorsFile.open(allocator, std.testing.io, model_path);
    defer out_sf.deinit();
    const meta = out_sf.get("roundtrip.weight") orelse return error.MissingTensor;
    try std.testing.expectEqual(sfp.DType.f16, meta.dtype);
    try std.testing.expectEqualSlices(usize, &.{ rows, cols }, meta.shapeSlice());
    const data = out_sf.data(meta);
    try std.testing.expectEqual(@as(usize, rows * cols * 2), data.len);

    var sum_sq: f64 = 0;
    var err_sq: f64 = 0;
    for (0..rows * cols) |i| {
        const bits = std.mem.readInt(u16, data[i * 2 ..][0..2], .little);
        const got: f16 = @bitCast(bits);
        try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(got))));
        const got_f64: f64 = @floatCast(@as(f32, @floatCast(got)));
        const want: f64 = @floatCast(src[i]);
        sum_sq += want * want;
        const d = got_f64 - want;
        err_sq += d * d;
    }
    const rel_l2 = @sqrt(err_sq / sum_sq);
    try std.testing.expect(rel_l2 < 0.02);
}

test "dequantModel rejects quantized columns not divisible by 128" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 64;
    const n_tiles = (rows / 16) * (cols / 16);
    const n_words: usize = 64;
    const cid: u8 = 23;

    var q: [rows * cols]i8 = undefined;
    for (&q, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i % 29)) - 14);
    var words: [n_tiles * n_words]u32 = undefined;
    packPlain8Words(rows, cols, &q, &words);
    const scales: [rows]f32 = @splat(0.5);
    const ids = [_]u8{cid};

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &dir_buf);
    const root = dir_buf[0..dir_len];
    const quant_path = try std.fmt.allocPrint(allocator, "{s}/quant.safetensors", .{root});
    defer allocator.free(quant_path);
    const out_dir = try std.fmt.allocPrint(allocator, "{s}/out", .{root});
    defer allocator.free(out_dir);

    const codes_shape = [_]usize{words.len};
    const ids_shape = [_]usize{ids.len};
    const scale_shape = [_]usize{rows};
    try sw.write(allocator, std.testing.io, quant_path, &.{
        .{
            .name = "bad.hi2v6_codes",
            .dtype = "I32",
            .shape = &codes_shape,
            .data = std.mem.sliceAsBytes(&words),
        },
        .{
            .name = "bad.hi2v6_tile_code_id",
            .dtype = "U8",
            .shape = &ids_shape,
            .data = &ids,
        },
        .{
            .name = "bad.hi2v6_row_scale",
            .dtype = "F32",
            .shape = &scale_shape,
            .data = std.mem.sliceAsBytes(&scales),
        },
    });

    var report_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&report_buf);
    try std.testing.expectError(
        error.InvalidRotationLength,
        dequantModel(allocator, quant_path, out_dir, &disc.writer),
    );
}

test "dequantModel matches canonical dequantizeLinearV6F64 on real 16x128 f1 fixture" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    const n_tiles: usize = 8;
    const n_words: usize = 22;
    const cid: u8 = 5; // u24_tri_f1_k2p75_d4 from the par1-cs25 2.75 checkpoint
    const prefix = "model.layers.0.feed_forward.w1";

    // Real slice extracted from par1-cs25 lfm3-2.75: codes = 8 tiles * 22 words,
    // row_scale = 16 f32 values.
    const codes_hex =
        "301b6c2cad9a7d844208c92f58176b4e453d9497f9997b0b043bb315ec5baf472d54f7ed32178308c588a8445d747df9bac744fbbce3ef783d3cb78226f6ad5a" ++
        "f7a4c3258dbb23e6f8654564b8025f0f936feb888f50d986af45ec6f90e89316a6c42d4530c3d9de8b919dabf0b760d7f4724072d2170110d5c1207e662ce309" ++
        "748ac9287ba77b8674a3ee74747566f641a3a8e06e0a5126874d1874d5feb7018d0672709d1b063e9348f0d10559a83368a95ae1cf7936e34d10bcc234f027cd" ++
        "d9451e78bbb7aba5bc474ceb4c94465d01ed3b960b8e6548e1e8507800228caeb846d5f61302edceb31d5699dd781c880d4c5abd5111864b9265831c6c1da1b1" ++
        "bb714729c3a555cfdf0c64fdb37b129f6443b2b431bef05c846a9fc444d999943ef913ae3c3cda4cba217ed790d713a8294075f34a6042777f144dce8beaaf3f" ++
        "79dc58a415ce5543f10017174fa3f6399f4de69b517e1979a276bd5de90093f5dbc186197b479da6517c5bd244175b242ffd59d384fb088ea8a4ecc06d8c2b9a" ++
        "8ebe36623e6155470030f4f5e5e07986dbfb1156c1c20a3295a28786b13d821885868a1d7fb70dcb1b37116f4644e59b3b93df112ad90d37f2c58a008f81f439" ++
        "d20d6501c419cc1355559d12f6bb9743f498dd9e874236ed603a0c988d328c2a09b6d97df77bac490800d562a379ea828868847641c62ddc738078001f913c8d" ++
        "8fe03baa1a218feeca33e85a79761caa9366ccdf40f7a26326e726f3c307c1085f4911d1575a51736481591ace966002d6ef3e0fb6c1535bb3d3398eb6c8713b" ++
        "e86df5ae01dde622a825c553973bab716ad1c4c8bc3356071247a079e4b6c6d470cf93fa0e501743f18ea38118a06089a5e9a09b5a9c96959a523b9b797d2224" ++
        "33be7fcecfc087c01a3165c85fb74b74c1d27b759d568f444fde8c7f8af849ebb201efce070ce4a30497cb75000c976ab93d87e02823301698ee69e6030872c5";
    const scale_hex =
        "c0f16f3bdea85b3b7437583b37c95c3b7377693b4d68663b6cd1533bc7cc523b94f83f3b8a28693b0531643be685573b6aba663b05a8473bfbb36c3be511373b";

    var codes_bytes: [n_tiles * n_words * 4]u8 = undefined;
    try decodeHexBytes(&codes_bytes, codes_hex);
    var scale_bytes: [rows * 4]u8 = undefined;
    try decodeHexBytes(&scale_bytes, scale_hex);

    const spec = try v6.codeSpec(cid);
    try std.testing.expectEqual(@as(usize, 22), @as(usize, spec.n_words));

    var codes: [n_tiles * n_words]u32 = undefined;
    for (0..codes.len) |i| {
        codes[i] = std.mem.readInt(u32, codes_bytes[i * 4 ..][0..4], .little);
    }
    var row_scale: [rows]f32 = undefined;
    for (0..rows) |r| {
        row_scale[r] = @bitCast(std.mem.readInt(u32, scale_bytes[r * 4 ..][0..4], .little));
    }
    var tile_off: [n_tiles + 1]u32 = undefined;
    var tile_ids: [n_tiles]u8 = undefined;
    for (0..n_tiles) |kt| {
        tile_off[kt] = @intCast(kt * n_words);
        tile_ids[kt] = cid;
    }
    tile_off[n_tiles] = @intCast(codes.len);

    const canonical = try v6.dequantizeLinearV6F64(
        allocator,
        &codes,
        &tile_off,
        &tile_ids,
        &row_scale,
        rows,
        cols,
        .{},
    );
    defer allocator.free(canonical);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &dir_buf);
    const root = dir_buf[0..dir_len];
    const quant_path = try std.fmt.allocPrint(allocator, "{s}/quant.safetensors", .{root});
    defer allocator.free(quant_path);
    const out_dir = try std.fmt.allocPrint(allocator, "{s}/out", .{root});
    defer allocator.free(out_dir);

    const codes_name = try std.fmt.allocPrint(allocator, "{s}.hi2v6_codes", .{prefix});
    defer allocator.free(codes_name);
    const ids_name = try std.fmt.allocPrint(allocator, "{s}.hi2v6_tile_code_id", .{prefix});
    defer allocator.free(ids_name);
    const scale_name = try std.fmt.allocPrint(allocator, "{s}.hi2v6_row_scale", .{prefix});
    defer allocator.free(scale_name);
    const ids_strip = [_]u8{cid};
    const codes_shape = [_]usize{codes.len};
    const ids_shape = [_]usize{ids_strip.len};
    const scale_shape = [_]usize{rows};
    try sw.write(allocator, std.testing.io, quant_path, &.{
        .{
            .name = codes_name,
            .dtype = "I32",
            .shape = &codes_shape,
            .data = &codes_bytes,
        },
        .{
            .name = ids_name,
            .dtype = "U8",
            .shape = &ids_shape,
            .data = &ids_strip,
        },
        .{
            .name = scale_name,
            .dtype = "F32",
            .shape = &scale_shape,
            .data = &scale_bytes,
        },
    });

    // Exact FP64 dequant path against canonical dequantizeLinearV6F64.
    var qsf = try sfp.SafetensorsFile.open(allocator, std.testing.io, quant_path);
    defer qsf.deinit();
    const fixture_codes_meta = qsf.get(codes_name) orelse return error.MissingTensor;
    const decoded_f64 = try decodeQuantizedTensorF64(allocator, &qsf, prefix, fixture_codes_meta);
    defer allocator.free(decoded_f64.data);
    try std.testing.expectEqual(rows, decoded_f64.rows);
    try std.testing.expectEqual(cols, decoded_f64.cols);
    var f64_err_sq: f64 = 0;
    var f64_ref_sq: f64 = 0;
    for (canonical, decoded_f64.data) |ref, got| {
        try std.testing.expect(std.math.isFinite(got));
        const d = got - ref;
        f64_err_sq += d * d;
        f64_ref_sq += ref * ref;
    }
    const f64_rel_l2 = @sqrt(f64_err_sq / f64_ref_sq);
    try std.testing.expect(f64_rel_l2 < 1e-4);

    // Public dequantModel output (F16) against canonical rounded to F16.
    var report_buf: [512]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&report_buf);
    const stats = try dequantModel(allocator, quant_path, out_dir, &disc.writer);
    try std.testing.expectEqual(@as(usize, 1), stats.tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.quantized_tensors);
    try std.testing.expectEqual(@as(usize, rows * cols), stats.weights);

    const model_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{out_dir});
    defer allocator.free(model_path);
    var out_sf = try sfp.SafetensorsFile.open(allocator, std.testing.io, model_path);
    defer out_sf.deinit();
    const out_name = try std.fmt.allocPrint(allocator, "{s}.weight", .{prefix});
    defer allocator.free(out_name);
    const meta = out_sf.get(out_name) orelse return error.MissingTensor;
    try std.testing.expectEqual(sfp.DType.f16, meta.dtype);
    try std.testing.expectEqualSlices(usize, &.{ rows, cols }, meta.shapeSlice());
    const data = out_sf.data(meta);
    try std.testing.expectEqual(@as(usize, rows * cols * 2), data.len);

    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (0..canonical.len) |i| {
        const bits = std.mem.readInt(u16, data[i * 2 ..][0..2], .little);
        const got: f16 = @bitCast(bits);
        try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(got))));
        const ref_f16: f16 = @floatCast(canonical[i]);
        try std.testing.expectEqual(@as(u16, @bitCast(ref_f16)), bits);
        const got_f64: f64 = @floatCast(@as(f32, @floatCast(got)));
        const ref_f64: f64 = @floatCast(@as(f32, @floatCast(ref_f16)));
        const d = got_f64 - ref_f64;
        err_sq += d * d;
        ref_sq += ref_f64 * ref_f64;
    }
    const rel_l2 = @sqrt(err_sq / ref_sq);
    try std.testing.expect(rel_l2 < 1e-4);
}
