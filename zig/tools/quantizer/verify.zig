// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Weight reconstruction SQNR checker for HI2 v6.2 slim safetensors files.

const std = @import("std");
const v6 = @import("hi2_v6");
const sfp = @import("safetensors_portable");

const CODES_SUFFIX = ".hi2v6_codes";
const TILE_ID_SUFFIX = ".hi2v6_tile_code_id";
const ROW_SCALE_SUFFIX = ".hi2v6_row_scale";
const ROW_IDS_SUFFIX = ".hi2v6_row_ids";
const BLK_SCALE_SUFFIX = ".hi2v6_blk_scale";
const WEIGHT_SUFFIX = ".weight";
const ROW_SENTINEL: u32 = 0xFFFF_FFFF;

/// 1D FWHT-128 with the column signs used by HI2 v6.2 (`rot_1d`).
/// Copied verbatim from the encoder in `src/quantizer/hi2_v62.zig`.
pub fn rot1d(row: []f32, col_off: u32) !void {
    if (row.len % 128 != 0) return error.InvalidRotationLength;
    var tmp: [128]f64 = undefined;
    var base: usize = 0;
    while (base < row.len) : (base += 128) {
        for (0..128) |j| {
            tmp[j] = @as(f64, row[base + j]) *
                v6.pwSgnF64(col_off + @as(u32, @intCast(base + j)), v6.SEED_COL);
        }
        v6.fwhtTileInplaceF64(&tmp, 128);
        for (0..128) |j| row[base + j] = @floatCast(tmp[j]);
    }
}

fn sqnrDb(sumsq: f64, sumerr: f64) f64 {
    if (sumsq <= 0.0) return if (sumerr == 0.0) 0.0 else -std.math.inf(f64);
    if (sumerr <= 0.0) return std.math.inf(f64);
    if (!std.math.isFinite(sumerr)) return -std.math.inf(f64);
    return 10.0 * std.math.log10(sumsq / sumerr);
}

pub const TensorResult = struct {
    name: []u8,
    rows: usize,
    cols: usize,
    cid: ?u8,
    sumsq: f64,
    sumerr: f64,
    sqnr_db: f64,
};

pub const Report = struct {
    tensors: []TensorResult,
    elems: usize,
    sumsq: f64,
    sumerr: f64,
    sqnr_db: f64,

    pub fn deinit(self: *Report, allocator: std.mem.Allocator) void {
        for (self.tensors) |t| allocator.free(t.name);
        allocator.free(self.tensors);
        self.* = undefined;
    }
};

const TensorStats = struct {
    sumsq: f64,
    sumerr: f64,
    elems: usize,
    cid: ?u8,
};

fn expectDType(name: []const u8, meta: *const sfp.TensorMeta, want: sfp.DType) !void {
    if (meta.dtype != want) {
        std.debug.print(
            "verify-model: {s}: expected dtype {s}, got {s}\n",
            .{ name, want.name(), meta.dtype.name() },
        );
        return error.DTypeMismatch;
    }
}

fn expectShape(ok: bool, name: []const u8, detail: []const u8) !void {
    if (!ok) {
        std.debug.print("verify-model: {s}: shape mismatch: {s}\n", .{ name, detail });
        return error.ShapeMismatch;
    }
}

fn verifyTensor(
    allocator: std.mem.Allocator,
    src_sf: *const sfp.SafetensorsFile,
    quant_sf: *const sfp.SafetensorsFile,
    src_meta: *const sfp.TensorMeta,
    prefix: []const u8,
    codes_meta: *const sfp.TensorMeta,
) !TensorStats {
    const ids_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, TILE_ID_SUFFIX });
    defer allocator.free(ids_name);
    const ids_meta = quant_sf.get(ids_name) orelse {
        std.debug.print("verify-model: {s}: missing tensor {s}\n", .{ src_meta.name, ids_name });
        return error.MissingHi2V6Tensor;
    };
    const scale_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, ROW_SCALE_SUFFIX });
    defer allocator.free(scale_name);
    const scale_meta = quant_sf.get(scale_name) orelse {
        std.debug.print("verify-model: {s}: missing tensor {s}\n", .{ src_meta.name, scale_name });
        return error.MissingHi2V6Tensor;
    };
    const row_ids_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, ROW_IDS_SUFFIX });
    defer allocator.free(row_ids_name);
    const row_ids_meta = quant_sf.get(row_ids_name);

    try expectDType(codes_meta.name, codes_meta, .i32);
    try expectDType(ids_meta.name, ids_meta, .u8);
    try expectDType(scale_meta.name, scale_meta, .f32);
    const src_elem_size: usize = switch (src_meta.dtype) {
        .f32 => 4,
        .f16, .bf16 => 2,
        else => {
            std.debug.print(
                "verify-model: {s}: unsupported source dtype {s}\n",
                .{ src_meta.name, src_meta.dtype.name() },
            );
            return error.DTypeMismatch;
        },
    };

    try expectShape(src_meta.ndim == 2, src_meta.name, "source tensor must be 2D");
    const rows = src_meta.shape[0];
    const cols = src_meta.shape[1];
    try expectShape(
        rows > 0 and cols > 0 and cols % 128 == 0 and (row_ids_meta != null or rows % 16 == 0),
        src_meta.name,
        "source tensor requires rows % 16 == 0 and cols % 128 == 0",
    );
    var r_total: usize = rows;
    if (row_ids_meta) |rim| {
        if (rim.dtype != .u32 and rim.dtype != .i32) {
            std.debug.print(
                "verify-model: {s}: expected dtype U32 or I32, got {s}\n",
                .{ rim.name, rim.dtype.name() },
            );
            return error.DTypeMismatch;
        }
        try expectShape(rim.ndim == 1, src_meta.name, "hi2v6_row_ids must be 1D");
        r_total = rim.numel();
        try expectShape(
            r_total >= rows and r_total % 16 == 0,
            src_meta.name,
            "hi2v6_row_ids length must be >= rows and a multiple of 16",
        );
        try expectShape(quant_sf.data(rim).len == r_total * 4, src_meta.name, "hi2v6_row_ids byte length mismatch");
    }
    try expectShape(
        codes_meta.ndim == 1 and ids_meta.ndim == 1 and scale_meta.ndim == 1,
        src_meta.name,
        "hi2v6 fields must be 1D",
    );

    const n_rt = r_total / 16;
    const n_kt = cols / 16;
    const n_tiles = n_rt * n_kt;
    const codes_bytes = quant_sf.data(codes_meta);
    const ids_bytes = quant_sf.data(ids_meta);
    const scale_bytes = quant_sf.data(scale_meta);

    try expectShape(scale_meta.numel() == r_total, src_meta.name, "row_scale length must equal rows");
    try expectShape(scale_bytes.len == r_total * 4, src_meta.name, "row_scale byte length mismatch");
    try expectShape(ids_bytes.len == ids_meta.numel(), src_meta.name, "tile_code_id byte length mismatch");
    try expectShape(
        ids_meta.numel() == n_rt or ids_meta.numel() == n_tiles,
        src_meta.name,
        "tile_code_id length must equal row tiles or tile count",
    );

    const per_strip_ids = ids_meta.numel() == n_rt;
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    defer allocator.free(tile_off);
    const tile_ids = try allocator.alloc(u8, n_tiles);
    defer allocator.free(tile_ids);

    tile_off[0] = 0;
    if (per_strip_ids) {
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
    const total_words: usize = tile_off[n_tiles];
    try expectShape(
        codes_meta.numel() == total_words,
        src_meta.name,
        "codes length does not match tiles and codec word counts",
    );
    try expectShape(codes_bytes.len == total_words * 4, src_meta.name, "codes byte length mismatch");
    try expectShape(r_total <= std.math.maxInt(u32) and cols <= std.math.maxInt(u32), src_meta.name, "tensor dimensions exceed u32");

    var uniform_cid: ?u8 = tile_ids[0];
    for (tile_ids[1..]) |cid| {
        if (uniform_cid) |u| {
            if (cid != u) {
                uniform_cid = null;
                break;
            }
        }
    }

    const codes = try allocator.alloc(u32, total_words);
    defer allocator.free(codes);
    for (0..total_words) |i| {
        codes[i] = std.mem.readInt(u32, codes_bytes[i * 4 ..][0..4], .little);
    }

    const q = try v6.decodeTilesV6(
        allocator,
        codes,
        tile_off,
        tile_ids,
        @intCast(r_total),
        @intCast(cols),
        null,
        null,
        true,
    );
    defer allocator.free(q);

    const src_bytes = src_sf.data(src_meta);
    const src_elems = try std.math.mul(usize, rows, cols);
    try expectShape(
        src_bytes.len == try std.math.mul(usize, src_elems, src_elem_size),
        src_meta.name,
        "source byte length does not match shape and dtype",
    );

    const row_buf = try allocator.alloc(f32, cols);
    defer allocator.free(row_buf);

    var sumsq: f64 = 0.0;
    var sumerr: f64 = 0.0;
    const row_bytes = cols * src_elem_size;
    const row_ids_bytes: ?[]const u8 = if (row_ids_meta) |rim| quant_sf.data(rim) else null;
    if (row_ids_bytes) |rib| {
        const seen = try allocator.alloc(bool, rows);
        defer allocator.free(seen);
        @memset(seen, false);
        var seen_rows: usize = 0;
        for (0..r_total) |r| {
            const gid = std.mem.readInt(u32, rib[r * 4 ..][0..4], .little);
            if (gid == ROW_SENTINEL) continue;
            try expectShape(gid < rows, src_meta.name, "hi2v6_row_ids entry out of range");
            try expectShape(!seen[gid], src_meta.name, "duplicate hi2v6_row_ids entry");
            seen[gid] = true;
            seen_rows += 1;
        }
        try expectShape(seen_rows == rows, src_meta.name, "hi2v6_row_ids missing source rows");
    }
    for (0..r_total) |r| {
        const src_row: usize = if (row_ids_bytes) |rib| blk: {
            const gid = std.mem.readInt(u32, rib[r * 4 ..][0..4], .little);
            if (gid == ROW_SENTINEL) continue;
            break :blk gid;
        } else r;
        const bytes = src_bytes[src_row * row_bytes ..][0..row_bytes];
        switch (src_meta.dtype) {
            .f32 => {
                for (0..cols) |c| {
                    const bits = std.mem.readInt(u32, bytes[c * 4 ..][0..4], .little);
                    row_buf[c] = @bitCast(bits);
                }
            },
            .f16 => {
                for (0..cols) |c| {
                    const bits = std.mem.readInt(u16, bytes[c * 2 ..][0..2], .little);
                    row_buf[c] = @floatCast(@as(f16, @bitCast(bits)));
                }
            },
            .bf16 => {
                for (0..cols) |c| {
                    const bits = std.mem.readInt(u16, bytes[c * 2 ..][0..2], .little);
                    row_buf[c] = @bitCast(@as(u32, bits) << 16);
                }
            },
            else => unreachable,
        }
        try rot1d(row_buf, 0);

        const scale_bits = std.mem.readInt(u32, scale_bytes[r * 4 ..][0..4], .little);
        const row_scale: f64 = @floatCast(@as(f32, @bitCast(scale_bits)));
        const q_row = q[r * cols ..][0..cols];
        for (0..cols) |c| {
            const ref: f64 = @floatCast(row_buf[c]);
            const recon: f64 = @as(f64, @floatFromInt(q_row[c])) * row_scale;
            sumsq += ref * ref;
            const d = recon - ref;
            sumerr += d * d;
        }
    }

    return .{
        .sumsq = sumsq,
        .sumerr = sumerr,
        .elems = src_elems,
        .cid = uniform_cid,
    };
}

/// Computes per-tensor and overall weight SQNR for every quantized tensor.
pub fn verifyModel(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    quant_path: []const u8,
) !Report {
    var src_sf = try sfp.SafetensorsFile.open(allocator, io, src_path);
    defer src_sf.deinit();
    var quant_sf = try sfp.SafetensorsFile.open(allocator, io, quant_path);
    defer quant_sf.deinit();

    for (quant_sf.tensors) |tm| {
        if (std.mem.endsWith(u8, tm.name, BLK_SCALE_SUFFIX)) {
            std.debug.print(
                "verify-model: unsupported tensor {s}: blk_scale is not supported yet\n",
                .{tm.name},
            );
            return error.UnsupportedHi2V6BlkScale;
        }
    }

    var results = std.ArrayList(TensorResult).empty;
    errdefer {
        for (results.items) |r| allocator.free(r.name);
        results.deinit(allocator);
    }

    var total_elems: usize = 0;
    var total_sumsq: f64 = 0.0;
    var total_sumerr: f64 = 0.0;

    for (src_sf.tensors) |*src_meta| {
        const prefix = if (std.mem.endsWith(u8, src_meta.name, WEIGHT_SUFFIX))
            src_meta.name[0 .. src_meta.name.len - WEIGHT_SUFFIX.len]
        else
            src_meta.name;
        const codes_name = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, CODES_SUFFIX });
        defer allocator.free(codes_name);
        const codes_meta = quant_sf.get(codes_name) orelse continue;

        const stats = try verifyTensor(
            allocator,
            &src_sf,
            &quant_sf,
            src_meta,
            prefix,
            codes_meta,
        );
        const name_copy = try allocator.dupe(u8, src_meta.name);
        results.append(allocator, .{
            .name = name_copy,
            .rows = src_meta.shape[0],
            .cols = src_meta.shape[1],
            .cid = stats.cid,
            .sumsq = stats.sumsq,
            .sumerr = stats.sumerr,
            .sqnr_db = sqnrDb(stats.sumsq, stats.sumerr),
        }) catch |err| {
            allocator.free(name_copy);
            return err;
        };

        total_elems += stats.elems;
        total_sumsq += stats.sumsq;
        total_sumerr += stats.sumerr;
    }

    if (results.items.len == 0) return error.NoQuantizedTensors;
    return .{
        .tensors = try results.toOwnedSlice(allocator),
        .elems = total_elems,
        .sumsq = total_sumsq,
        .sumerr = total_sumerr,
        .sqnr_db = sqnrDb(total_sumsq, total_sumerr),
    };
}

pub fn run(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_path: []const u8,
    quant_path: []const u8,
) !void {
    var report = try verifyModel(allocator, io, src_path, quant_path);
    defer report.deinit(allocator);

    for (report.tensors) |t| {
        if (t.cid) |cid| {
            std.debug.print(
                "{s}\t{d}x{d}\tcid={d}\tsqnr={d:.4} dB\n",
                .{ t.name, t.rows, t.cols, cid, t.sqnr_db },
            );
        } else {
            std.debug.print(
                "{s}\t{d}x{d}\tcid=mixed\tsqnr={d:.4} dB\n",
                .{ t.name, t.rows, t.cols, t.sqnr_db },
            );
        }
    }
    std.debug.print(
        "overall: {d} tensors, {d} weights, sqnr={d:.4} dB\n",
        .{ report.tensors.len, report.elems, report.sqnr_db },
    );
}

test "verifyModel decodes plain8 and reports SQNR" {
    const allocator = std.testing.allocator;
    const sw = @import("safetensors_write");

    const rows: usize = 16;
    const cols: usize = 128;
    const n_tiles = (rows / 16) * (cols / 16);
    const cid: u8 = 23; // plain8
    const n_words: usize = 64;
    const scale: f32 = 0.5;

    var q: [rows * cols]i8 = undefined;
    for (&q, 0..) |*v, i| {
        v.* = @intCast(@as(i32, @intCast((i * 13) % 29)) - 14);
    }

    var words: [n_tiles * n_words]u32 = undefined;
    const n_kt = cols / 16;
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
            words[tid * n_words + w] =
                @as(u32, @as(u8, @bitCast(lane[0]))) |
                (@as(u32, @as(u8, @bitCast(lane[1]))) << 8) |
                (@as(u32, @as(u8, @bitCast(lane[2]))) << 16) |
                (@as(u32, @as(u8, @bitCast(lane[3]))) << 24);
        }
    }
    const scales: [rows]f32 = @splat(scale);

    // Source weights whose per-row rot1d equals q * scale.
    var src: [rows * cols]f32 = undefined;
    for (0..rows) |r| {
        var block: [128]f64 = undefined;
        for (0..128) |j| {
            block[j] = @as(f64, @floatFromInt(q[r * cols + j])) * @as(f64, scale);
        }
        v6.fwhtTileInplaceF64(&block, 128);
        for (0..128) |j| {
            src[r * cols + j] = @floatCast(block[j] * v6.pwSgnF64(@intCast(j), v6.SEED_COL));
        }
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const src_path = try std.fmt.allocPrint(allocator, "{s}/src.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(src_path);
    const quant_path = try std.fmt.allocPrint(allocator, "{s}/quant.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(quant_path);

    const src_shape = [_]usize{ rows, cols };
    try sw.write(allocator, std.testing.io, src_path, &.{
        .{ .name = "layer.weight", .dtype = "F32", .shape = &src_shape, .data = std.mem.sliceAsBytes(&src) },
    });
    const codes_shape = [_]usize{words.len};
    const ids_shape = [_]usize{rows / 16};
    const scales_shape = [_]usize{rows};
    const ids = [_]u8{cid};
    try sw.write(allocator, std.testing.io, quant_path, &.{
        .{ .name = "layer.hi2v6_codes", .dtype = "I32", .shape = &codes_shape, .data = std.mem.sliceAsBytes(&words) },
        .{ .name = "layer.hi2v6_tile_code_id", .dtype = "U8", .shape = &ids_shape, .data = &ids },
        .{ .name = "layer.hi2v6_row_scale", .dtype = "F32", .shape = &scales_shape, .data = std.mem.sliceAsBytes(&scales) },
    });

    var report = try verifyModel(allocator, std.testing.io, src_path, quant_path);
    defer report.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), report.tensors.len);
    try std.testing.expectEqual(@as(usize, rows * cols), report.elems);
    try std.testing.expectEqual(@as(?u8, cid), report.tensors[0].cid);
    try std.testing.expect(report.sqnr_db > 60.0);

    const blk_path = try std.fmt.allocPrint(allocator, "{s}/quant_blk.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(blk_path);
    const blk_shape = [_]usize{ rows, 1 };
    const blk_data: [rows]u16 = @splat(0);
    try sw.write(allocator, std.testing.io, blk_path, &.{
        .{ .name = "layer.hi2v6_codes", .dtype = "I32", .shape = &codes_shape, .data = std.mem.sliceAsBytes(&words) },
        .{ .name = "layer.hi2v6_tile_code_id", .dtype = "U8", .shape = &ids_shape, .data = &ids },
        .{ .name = "layer.hi2v6_row_scale", .dtype = "F32", .shape = &scales_shape, .data = std.mem.sliceAsBytes(&scales) },
        .{ .name = "layer.hi2v6_blk_scale", .dtype = "F16", .shape = &blk_shape, .data = std.mem.sliceAsBytes(&blk_data) },
    });
    try std.testing.expectError(
        error.UnsupportedHi2V6BlkScale,
        verifyModel(allocator, std.testing.io, src_path, blk_path),
    );

    // Also verify row_ids permutation/padding support (HIX2VHB1-style vocab head).
    const rids_path = try std.fmt.allocPrint(allocator, "{s}/quant_rids.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(rids_path);
    const padded_rows: usize = 32;
    var pad_scales: [padded_rows]f32 = @splat(scale);
    var pad_words: [(padded_rows / 16) * (cols / 16) * 64]u32 = @splat(0);
    var row_ids: [padded_rows]u32 = @splat(ROW_SENTINEL);
    // Reverse order rows 15..0 in the first strip, padded with ROW_SENTINEL in the second strip.
    for (0..rows) |pr| {
        const gid = rows - 1 - pr;
        row_ids[pr] = @intCast(gid);
        for (0..n_kt) |kt| {
            for (0..16) |cc| {
                const qv = q[gid * cols + kt * 16 + cc];
                const lin = pr * 16 + cc;
                const w_idx = kt * 64 + (lin >> 2);
                const sh: u5 = @intCast((lin & 3) * 8);
                pad_words[w_idx] |= @as(u32, @as(u8, @bitCast(qv))) << sh;
            }
        }
    }
    const pad_codes_shape = [_]usize{pad_words.len};
    const pad_ids_shape = [_]usize{padded_rows / 16};
    const pad_scales_shape = [_]usize{padded_rows};
    const pad_ids = [_]u8{ cid, cid };
    try sw.write(allocator, std.testing.io, rids_path, &.{
        .{ .name = "layer.hi2v6_codes", .dtype = "I32", .shape = &pad_codes_shape, .data = std.mem.sliceAsBytes(&pad_words) },
        .{ .name = "layer.hi2v6_tile_code_id", .dtype = "U8", .shape = &pad_ids_shape, .data = &pad_ids },
        .{ .name = "layer.hi2v6_row_scale", .dtype = "F32", .shape = &pad_scales_shape, .data = std.mem.sliceAsBytes(&pad_scales) },
        .{ .name = "layer.hi2v6_row_ids", .dtype = "U32", .shape = &pad_scales_shape, .data = std.mem.sliceAsBytes(&row_ids) },
    });
    var rid_rep = try verifyModel(allocator, std.testing.io, src_path, rids_path);
    defer rid_rep.deinit(allocator);
    try std.testing.expectEqual(@as(usize, rows * cols), rid_rep.elems);
    try std.testing.expect(rid_rep.sqnr_db > 60.0);

    // Duplicate ID leaving a source row unverified must fail.
    var dup_row_ids = row_ids;
    dup_row_ids[0] = dup_row_ids[1];
    const dup_rids_path = try std.fs.path.join(allocator, &.{ path_buf[0..dir_len], "quant_dup_rids.safetensors" });
    defer allocator.free(dup_rids_path);
    try sw.write(allocator, std.testing.io, dup_rids_path, &.{
        .{ .name = "layer.hi2v6_codes", .dtype = "I32", .shape = &pad_codes_shape, .data = std.mem.sliceAsBytes(&pad_words) },
        .{ .name = "layer.hi2v6_tile_code_id", .dtype = "U8", .shape = &pad_ids_shape, .data = &pad_ids },
        .{ .name = "layer.hi2v6_row_scale", .dtype = "F32", .shape = &pad_scales_shape, .data = std.mem.sliceAsBytes(&pad_scales) },
        .{ .name = "layer.hi2v6_row_ids", .dtype = "U32", .shape = &pad_scales_shape, .data = std.mem.sliceAsBytes(&dup_row_ids) },
    });
    try std.testing.expectError(error.ShapeMismatch, verifyModel(allocator, std.testing.io, src_path, dup_rids_path));

    // Sentinel replacing a real source row (incomplete vocab coverage) must fail.
    var miss_row_ids = row_ids;
    miss_row_ids[0] = ROW_SENTINEL;
    const miss_rids_path = try std.fs.path.join(allocator, &.{ path_buf[0..dir_len], "quant_miss_rids.safetensors" });
    defer allocator.free(miss_rids_path);
    try sw.write(allocator, std.testing.io, miss_rids_path, &.{
        .{ .name = "layer.hi2v6_codes", .dtype = "I32", .shape = &pad_codes_shape, .data = std.mem.sliceAsBytes(&pad_words) },
        .{ .name = "layer.hi2v6_tile_code_id", .dtype = "U8", .shape = &pad_ids_shape, .data = &pad_ids },
        .{ .name = "layer.hi2v6_row_scale", .dtype = "F32", .shape = &pad_scales_shape, .data = std.mem.sliceAsBytes(&pad_scales) },
        .{ .name = "layer.hi2v6_row_ids", .dtype = "U32", .shape = &pad_scales_shape, .data = std.mem.sliceAsBytes(&miss_row_ids) },
    });
    try std.testing.expectError(error.ShapeMismatch, verifyModel(allocator, std.testing.io, src_path, miss_rids_path));

    // Out-of-range ID must fail.
    var oob_row_ids = row_ids;
    oob_row_ids[0] = @intCast(rows);
    const oob_rids_path = try std.fs.path.join(allocator, &.{ path_buf[0..dir_len], "quant_oob_rids.safetensors" });
    defer allocator.free(oob_rids_path);
    try sw.write(allocator, std.testing.io, oob_rids_path, &.{
        .{ .name = "layer.hi2v6_codes", .dtype = "I32", .shape = &pad_codes_shape, .data = std.mem.sliceAsBytes(&pad_words) },
        .{ .name = "layer.hi2v6_tile_code_id", .dtype = "U8", .shape = &pad_ids_shape, .data = &pad_ids },
        .{ .name = "layer.hi2v6_row_scale", .dtype = "F32", .shape = &pad_scales_shape, .data = std.mem.sliceAsBytes(&pad_scales) },
        .{ .name = "layer.hi2v6_row_ids", .dtype = "U32", .shape = &pad_scales_shape, .data = std.mem.sliceAsBytes(&oob_row_ids) },
    });
    try std.testing.expectError(error.ShapeMismatch, verifyModel(allocator, std.testing.io, src_path, oob_rids_path));
}
