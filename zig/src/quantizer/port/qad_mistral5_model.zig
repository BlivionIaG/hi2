// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Mistral-5-Nano (NemoChonk) QAD model runner over a PTQ HI2 v6.2 checkpoint.
//!
//! Architecture & streaming design:
//! - Uses `safetensors_shards.SourceReader` (supporting `model.safetensors.index.json`,
//!   `consolidated.safetensors.index.json`, `model.safetensors`, and
//!   `consolidated.safetensors`).
//! - Parses `config.json` (or `params.json`) via `mistral5_config` plus
//!   `quantization_config`.
//! - Streams calibration 3-stream wide residuals (`[num_sequences, seq_len, 3 * dim]`)
//!   between ping-pong bf16 disk stores (`CalibStore`), keeping only ONE layer
//!   resident in RAM at a time (`O(L)` total layer loads).
//! - Trains row scales (`scale_mult`) and CB3 LUTs (`cb3_a_pos`, `cb3_b_pos`) on
//!   non-plain8 projections (`u24_p3sum_k3p75` routed experts) via `qad_layerwise`.
//! - Exports updated `row_scale` / `cb3_a` / `cb3_b` and patches `"qad": true` in
//!   `config.json` in `out_dir`.
//!
//! Module gate:
//!   zig test --dep hi2_v6 --dep kir_compute --dep safetensors_write --dep safetensors_shards \
//!     -Mroot=src/quantizer/port/qad_mistral5_model.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Msafetensors_write=src/loader/safetensors_write.zig \
//!     -Msafetensors_shards=src/loader/safetensors_shards.zig

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const vocab_head = @import("vocab_head");
const safetensors_write = @import("safetensors_write");
const shards = @import("safetensors_shards");
const qad = @import("qad_v6.zig");
const cfg_mod = @import("mistral5_config.zig");
const m5_layer = @import("qad_mistral5_layer.zig");
const mx_decode = @import("mx_source_decode");
const ops = @import("qad_mistral5_ops.zig");
const layerwise = @import("qad_layerwise.zig");

const SUF_CODES = ".hi2v6_codes";
const SUF_ROW_SCALE = ".hi2v6_row_scale";
const SUF_TILE_ID = ".hi2v6_tile_code_id";
const SUF_TILE_OFF = ".hi2v6_tile_off";
const SUF_CB3_A = ".hi2v6_cb3_a";
const SUF_CB3_B = ".hi2v6_cb3_b";
const SUF_BLK_SCALE = ".hi2v6_blk_scale";

pub const MIN_DISK_SAFETY_BYTES: u64 = 1 << 30;

pub const Options = struct {
    qad: qad.QadInitOptions = .{},
};

pub const QuantMeta = struct {
    outer_svh: bool = true,
    rot_in: u32 = 128,
    rot_out: u32 = 1,
    col_seed: u32 = hi2_v6.SEED_COL,
    row_seed: u32 = hi2_v6.SEED_ROW_V6,
    col_off: u32 = 0,
    row_off: u32 = 0,
    blk_k: u32 = 0,
    target_bpw: ?f64 = null,
};

pub const ExportResult = struct {
    tensor_count: usize,
    updated_row_scales: usize,
    updated_cb3_fields: usize,
};

// ---------------------------------------------------------------------------
// File / Disk helpers
// ---------------------------------------------------------------------------

fn openFileAny(io: std.Io, path: []const u8, options: std.Io.Dir.OpenFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, options);
    return std.Io.Dir.cwd().openFile(io, path, options);
}

fn createFileAny(io: std.Io, path: []const u8) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.createFileAbsolute(io, path, .{ .read = true });
    return std.Io.Dir.cwd().createFile(io, path, .{ .read = true });
}

fn openDirFlex(io: std.Io, path: []const u8, iterate: bool) !std.Io.Dir {
    if (std.fs.path.isAbsolute(path)) {
        return std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = iterate });
    }
    return std.Io.Dir.cwd().openDir(io, path, .{ .iterate = iterate });
}

fn readFileLimited(io: std.Io, allocator: Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    var file = try openFileAny(io, path, .{});
    defer file.close(io);
    var fr = file.reader(io, &.{});
    return fr.interface.allocRemaining(allocator, .limited(max_bytes)) catch |err| switch (err) {
        error.ReadFailed => return fr.err.?,
        error.OutOfMemory, error.StreamTooLong => |e| return e,
    };
}

fn writeBytesFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    var file = try createFileAny(io, path);
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

fn dupeZ(allocator: Allocator, s: []const u8) ![:0]u8 {
    const out = try allocator.allocSentinel(u8, s.len, 0);
    @memcpy(out, s);
    return out;
}

const StatFs = extern struct {
    f_bsize: c_ulong,
    f_blocks: u64,
    f_bfree: u64,
    f_bavail: u64,
    f_files: u64,
    f_ffree: u64,
    f_fsid: [2]i32,
    f_namelen: c_long,
    f_frsize: c_ulong,
    f_flags: c_long,
    f_spare: [4]c_long,
};

extern "c" fn statvfs(path: [*:0]const u8, buf: *StatFs) c_int;
extern "c" fn clonefile(src: [*:0]const u8, dst: [*:0]const u8, flags: c_int) c_int;

pub fn freeSpaceAtNearestExisting(allocator: Allocator, path: []const u8) !u64 {
    var probe: []const u8 = if (path.len == 0) "." else path;
    while (true) {
        const z = try dupeZ(allocator, probe);
        defer allocator.free(z);
        if (builtin.os.tag == .linux or builtin.os.tag == .macos) {
            var st: StatFs = undefined;
            if (statvfs(z.ptr, &st) == 0) {
                const bsize: u64 = if (st.f_frsize != 0) @intCast(st.f_frsize) else @intCast(st.f_bsize);
                return st.f_bavail *| bsize;
            }
        }
        const parent = std.fs.path.dirname(probe) orelse break;
        if (parent.len == 0 or std.mem.eql(u8, parent, probe)) break;
        probe = parent;
    }
    const dot_z = try dupeZ(allocator, ".");
    defer allocator.free(dot_z);
    var st: StatFs = undefined;
    if (statvfs(dot_z.ptr, &st) == 0) {
        const bsize: u64 = if (st.f_frsize != 0) @intCast(st.f_frsize) else @intCast(st.f_bsize);
        return st.f_bavail *| bsize;
    }
    return std.math.maxInt(u64);
}

// ---------------------------------------------------------------------------
// quantization_config parsing
// ---------------------------------------------------------------------------

fn qObjInt(obj: std.json.ObjectMap, key: []const u8) !?i64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| i,
        .float => |f| if (f >= @as(f64, @floatFromInt(std.math.minInt(i64))) and
            f <= @as(f64, @floatFromInt(std.math.maxInt(i64))))
            @intFromFloat(f)
        else
            error.InvalidQuantConfig,
        else => error.InvalidQuantConfig,
    };
}

fn qObjBool(obj: std.json.ObjectMap, key: []const u8) !?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidQuantConfig,
    };
}

fn qObjString(obj: std.json.ObjectMap, key: []const u8) !?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => error.InvalidQuantConfig,
    };
}

fn qObjFloat(obj: std.json.ObjectMap, key: []const u8) !?f64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| if (std.math.isFinite(f)) f else error.InvalidQuantConfig,
        .integer => |i| @as(f64, @floatFromInt(i)),
        else => error.InvalidQuantConfig,
    };
}

fn parseQuantMeta(allocator: Allocator, config_bytes: []const u8) !QuantMeta {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, config_bytes, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidConfig,
    };
    const qv = root.get("quantization_config") orelse return QuantMeta{};
    const qobj = switch (qv) {
        .object => |o| o,
        else => return error.InvalidQuantConfig,
    };
    if (try qObjString(qobj, "quant_method")) |method| {
        if (!std.mem.eql(u8, method, "hi2") and !std.mem.eql(u8, method, "hi2v6")) {
            return error.UnsupportedQuantMethod;
        }
    }
    if (try qObjString(qobj, "format_version")) |ver| {
        if (ver.len == 0 or ver[0] != '6') return error.UnsupportedQuantFormat;
    }
    const outer_svh = (try qObjBool(qobj, "outer_svh")) orelse true;
    const rot_in_i = (try qObjInt(qobj, "rot_in")) orelse 128;
    if (rot_in_i <= 0 or rot_in_i > std.math.maxInt(u32)) return error.InvalidQuantConfig;
    const rot_in: u32 = @intCast(rot_in_i);
    var rot_ok = false;
    for (qad.ROT_TILES_SUPPORTED) |r| {
        if (r == rot_in) rot_ok = true;
    }
    if (!rot_ok) return error.UnsupportedQuantRotation;
    const rot_out_i = (try qObjInt(qobj, "rot_out")) orelse 1;
    if (rot_out_i != 1) return error.UnsupportedQuantRotation;
    const col_seed = if (try qObjInt(qobj, "col_seed")) |v| @as(u32, @truncate(@as(u64, @bitCast(v)))) else hi2_v6.SEED_COL;
    const row_seed = if (try qObjInt(qobj, "row_seed")) |v| @as(u32, @truncate(@as(u64, @bitCast(v)))) else hi2_v6.SEED_ROW_V6;
    const col_off_i = (try qObjInt(qobj, "col_off")) orelse 0;
    const row_off_i = (try qObjInt(qobj, "row_off")) orelse 0;
    const blk_k_i = (try qObjInt(qobj, "blk_k")) orelse 0;
    if (col_off_i < 0 or row_off_i < 0 or blk_k_i < 0) return error.InvalidQuantConfig;
    const target_bpw = (try qObjFloat(qobj, "target_bpw")) orelse (try qObjFloat(qobj, "actual_encoded_bpw"));
    return .{
        .outer_svh = outer_svh,
        .rot_in = rot_in,
        .rot_out = 1,
        .col_seed = col_seed,
        .row_seed = row_seed,
        .col_off = @intCast(col_off_i),
        .row_off = @intCast(row_off_i),
        .blk_k = @intCast(blk_k_i),
        .target_bpw = target_bpw,
    };
}

// ---------------------------------------------------------------------------
// BF16 / F32 / F16 field decoding from SourceReader
// ---------------------------------------------------------------------------

fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn f32ToBf16Truncate(v: f32) u16 {
    const u: u32 = @bitCast(v);
    // Round-to-nearest-even to bf16
    const lsb = (u >> 16) & 1;
    const rounded = u +% 0x7FFF +% lsb;
    return @intCast(rounded >> 16);
}

fn readDenseF32(
    allocator: Allocator,
    reader: *shards.SourceReader,
    name: []const u8,
    expected_numel: ?usize,
) ![]f32 {
    const field = reader.getField(name) orelse return error.MissingTensor;
    const raw = try reader.readField(allocator, field);
    defer allocator.free(raw);

    var n: usize = 1;
    for (field.shape) |d| n *= d;
    if (expected_numel) |exp| {
        if (n != exp) return error.UnexpectedTensorShape;
    }
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);

    if (std.mem.eql(u8, field.dtype, "F32")) {
        if (raw.len != n * 4) return error.InvalidTensorSize;
        for (0..n) |i| {
            out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        }
    } else if (std.mem.eql(u8, field.dtype, "BF16")) {
        if (raw.len != n * 2) return error.InvalidTensorSize;
        for (0..n) |i| {
            out[i] = bf16ToF32(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
        }
    } else if (std.mem.eql(u8, field.dtype, "F16")) {
        if (raw.len != n * 2) return error.InvalidTensorSize;
        for (0..n) |i| {
            const h: f16 = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
            out[i] = @floatCast(h);
        }
    } else {
        return error.UnsupportedDType;
    }
    return out;
}

fn readEmbedWeightF32(
    allocator: Allocator,
    reader: *shards.SourceReader,
    vocab_size: usize,
    dim: usize,
) ![]f32 {
    const expected = try std.math.mul(usize, vocab_size, dim);
    const prefixes = [_][]const u8{ "tok_embeddings", "model.embed_tokens" };
    var pbuf: [96]u8 = undefined;
    for (prefixes) |prefix| {
        const w_name = std.fmt.bufPrint(&pbuf, "{s}.weight", .{prefix}) catch unreachable;
        if (reader.getField(w_name) != null) {
            return readDenseF32(allocator, reader, w_name, expected);
        }
    }
    var matched_prefix: ?[]const u8 = null;
    var i8_field_opt: ?*const shards.SourceField = null;
    for (prefixes) |prefix| {
        const i8_name = std.fmt.bufPrint(&pbuf, "{s}.hi2v5_row_i8", .{prefix}) catch unreachable;
        if (reader.getField(i8_name)) |f| {
            matched_prefix = prefix;
            i8_field_opt = f;
            break;
        }
    }
    const i8_field = i8_field_opt orelse return error.MissingTensor;
    if (!std.mem.eql(u8, i8_field.dtype, "I8")) return error.UnsupportedDType;
    const raw_i8 = try reader.readField(allocator, i8_field);
    defer allocator.free(raw_i8);
    if (raw_i8.len != expected) return error.InvalidTensorSize;

    const sc_name = std.fmt.bufPrint(&pbuf, "{s}.hi2v5_row_scale", .{matched_prefix.?}) catch unreachable;
    const scales = try readDenseF32(allocator, reader, sc_name, vocab_size);
    defer allocator.free(scales);

    const out = try allocator.alloc(f32, expected);
    for (0..vocab_size) |r| {
        const sc = scales[r];
        const row_off = r * dim;
        for (0..dim) |c| {
            const qv: i8 = @bitCast(raw_i8[row_off + c]);
            out[row_off + c] = @as(f32, @floatFromInt(qv)) * sc;
        }
    }
    return out;
}

fn readOutputWeightF32(
    allocator: Allocator,
    reader: *shards.SourceReader,
    vocab_size: usize,
    dim: usize,
    qmeta: QuantMeta,
) ![]f32 {
    const expected = try std.math.mul(usize, vocab_size, dim);
    const prefixes = [_][]const u8{ "output", "lm_head", "model.lm_head" };
    var pbuf: [96]u8 = undefined;
    for (prefixes) |prefix| {
        const w_name = std.fmt.bufPrint(&pbuf, "{s}.weight", .{prefix}) catch unreachable;
        if (reader.getField(w_name) != null) {
            return readDenseF32(allocator, reader, w_name, expected);
        }
    }

    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const sa = scratch.allocator();

    for (prefixes) |prefix| {
        const vhb_name = std.fmt.bufPrint(&pbuf, "{s}.vocab_v6blob", .{prefix}) catch unreachable;
        if (reader.getField(vhb_name)) |vhb_field| {
            const vhb_raw = try reader.readField(sa, vhb_field);
            const vhb_aligned = try sa.alignedAlloc(u8, .@"64", vhb_raw.len);
            @memcpy(vhb_aligned, vhb_raw);
            const parsed = try vocab_head.parseVocabHeadHeader(vhb_aligned);
            if (parsed.header.vocab_total != vocab_size or parsed.header.k_cols != dim) {
                return error.UnexpectedTensorShape;
            }
            if (dim % hi2_v6.TILE_W_V6 != 0) return error.InvalidHi2V6Shape;

            const out = try allocator.alloc(f32, expected);
            errdefer allocator.free(out);
            @memset(out, 0.0);

            const n_kt = dim / hi2_v6.TILE_W_V6;
            for (parsed.classes, 0..) |ch, ci| {
                if (parsed.classBlkScales(ci) != null) return error.UnsupportedHi2V6BlkScale;
                const r_c: usize = ch.n_rows_padded;
                if (r_c == 0) continue;
                if (r_c % hi2_v6.TILE_H_V6 != 0) return error.InvalidHi2V6Shape;
                const n_tiles_c = (r_c / hi2_v6.TILE_H_V6) * n_kt;
                const cid: u8 = std.math.cast(u8, ch.code_id) orelse return error.InvalidHi2V6Shape;
                const spec = try hi2_v6.codeSpec(cid);
                const tile_code_id = try sa.alloc(u8, n_tiles_c);
                @memset(tile_code_id, cid);
                const tile_off = try sa.alloc(u32, n_tiles_c + 1);
                tile_off[0] = 0;
                for (0..n_tiles_c) |tid| {
                    tile_off[tid + 1] = tile_off[tid] + spec.n_words;
                }

                const w_f64 = try hi2_v6.dequantizeLinearV6F64(
                    allocator,
                    parsed.classCodes(ci),
                    tile_off,
                    tile_code_id,
                    parsed.classScales(ci),
                    @intCast(r_c),
                    @intCast(dim),
                    .{
                        .rot_in = @intCast(parsed.header.rot_in),
                        .rot_out = @intCast(parsed.header.rot_out),
                        .outer_svh = false,
                        .col_seed = parsed.header.col_seed,
                        .row_seed = parsed.header.row_seed,
                    },
                );
                defer allocator.free(w_f64);

                for (0..r_c) |r| {
                    const gid = parsed.row_ids[ch.stage_off + r];
                    if (gid == vocab_head.ROW_SENTINEL) continue;
                    if (gid >= vocab_size) return error.UnexpectedTensorShape;
                    const src_off = r * dim;
                    const dst_off = @as(usize, gid) * dim;
                    for (0..dim) |c| {
                        out[dst_off + c] = @floatCast(w_f64[src_off + c]);
                    }
                }
            }
            return out;
        }
    }

    var matched_prefix: ?[]const u8 = null;
    var codes_field_opt: ?*const shards.SourceField = null;
    for (prefixes) |prefix| {
        const c_name = std.fmt.bufPrint(&pbuf, "{s}.hi2v6_codes", .{prefix}) catch unreachable;
        if (reader.getField(c_name)) |f| {
            matched_prefix = prefix;
            codes_field_opt = f;
            break;
        }
    }
    const codes_field = codes_field_opt orelse return error.MissingTensor;
    const prefix = matched_prefix.?;
    const rs_field = reader.getField(std.fmt.bufPrint(&pbuf, "{s}.hi2v6_row_scale", .{prefix}) catch unreachable) orelse return error.MissingHi2V6Tensor;
    const tid_field = reader.getField(std.fmt.bufPrint(&pbuf, "{s}.hi2v6_tile_code_id", .{prefix}) catch unreachable) orelse return error.MissingHi2V6Tensor;

    const codes_raw = try reader.readField(sa, codes_field);
    const rs_raw = try reader.readField(sa, rs_field);
    const tid_raw = try reader.readField(sa, tid_field);
    if (codes_raw.len % 4 != 0 or rs_raw.len % 4 != 0) return error.InvalidTensorSize;

    const r_total = rs_raw.len / 4;
    if (r_total == 0 or r_total % hi2_v6.TILE_H_V6 != 0) return error.InvalidHi2V6Shape;
    const n_rt = r_total / hi2_v6.TILE_H_V6;

    const codes = try sa.alloc(u32, codes_raw.len / 4);
    for (codes, 0..) |*dst, idx| {
        dst.* = std.mem.readInt(u32, codes_raw[idx * 4 ..][0..4], .little);
    }
    const row_scale = try sa.alloc(f32, r_total);
    for (row_scale, 0..) |*dst, idx| {
        dst.* = @bitCast(std.mem.readInt(u32, rs_raw[idx * 4 ..][0..4], .little));
    }

    const ids_len = tid_raw.len;
    if (ids_len < n_rt) return error.InvalidHi2V6Shape;
    const n_kt: usize = if (ids_len == n_rt) blk: {
        var words_per_k: usize = 0;
        for (tid_raw) |cid| {
            const spec = try hi2_v6.codeSpec(cid);
            words_per_k += spec.n_words;
        }
        if (words_per_k == 0 or codes.len % words_per_k != 0) return error.InvalidHi2V6Shape;
        break :blk codes.len / words_per_k;
    } else blk: {
        if (ids_len % n_rt != 0) return error.InvalidHi2V6Shape;
        break :blk ids_len / n_rt;
    };
    const cols = n_kt * hi2_v6.TILE_W_V6;
    if (cols != dim) return error.UnexpectedTensorShape;
    const n_tiles = n_rt * n_kt;

    const tile_code_id = try sa.alloc(u8, n_tiles);
    if (ids_len == n_rt) {
        for (0..n_rt) |rt| @memset(tile_code_id[rt * n_kt ..][0..n_kt], tid_raw[rt]);
    } else {
        @memcpy(tile_code_id, tid_raw);
    }

    const tile_off = try sa.alloc(u32, n_tiles + 1);
    tile_off[0] = 0;
    for (0..n_tiles) |tid| {
        const spec = try hi2_v6.codeSpec(tile_code_id[tid]);
        tile_off[tid + 1] = tile_off[tid] + spec.n_words;
    }

    const w_f64 = try hi2_v6.dequantizeLinearV6F64(
        allocator,
        codes,
        tile_off,
        tile_code_id,
        row_scale,
        @intCast(r_total),
        @intCast(cols),
        .{
            .rot_in = @intCast(qmeta.rot_in),
            .outer_svh = qmeta.outer_svh,
            .col_seed = qmeta.col_seed,
            .row_seed = qmeta.row_seed,
        },
    );
    defer allocator.free(w_f64);

    const out = try allocator.alloc(f32, expected);
    errdefer allocator.free(out);
    const rid_name = std.fmt.bufPrint(&pbuf, "{s}.hi2v6_row_ids", .{prefix}) catch unreachable;
    if (reader.getField(rid_name)) |row_ids_field| {
        @memset(out, 0.0);
        const rid_raw = try reader.readField(sa, row_ids_field);
        if (rid_raw.len != r_total * 4) return error.InvalidTensorSize;
        for (0..r_total) |r| {
            const gid: u32 = if (std.mem.eql(u8, row_ids_field.dtype, "I32")) blk: {
                const v = std.mem.readInt(i32, rid_raw[r * 4 ..][0..4], .little);
                break :blk if (v < 0) 0xFFFF_FFFF else @intCast(v);
            } else std.mem.readInt(u32, rid_raw[r * 4 ..][0..4], .little);
            if (gid == 0xFFFF_FFFF) continue;
            if (gid >= vocab_size) return error.UnexpectedTensorShape;
            const src_off = r * dim;
            const dst_off = @as(usize, gid) * dim;
            for (0..dim) |c| {
                out[dst_off + c] = @floatCast(w_f64[src_off + c]);
            }
        }
    } else {
        if (r_total != vocab_size) return error.UnexpectedTensorShape;
        for (0..expected) |i| out[i] = @floatCast(w_f64[i]);
    }
    return out;
}

fn loadQadFromReader(
    allocator: Allocator,
    reader: *shards.SourceReader,
    base: []const u8,
    qmeta: QuantMeta,
    qopts: qad.QadInitOptions,
    overlay: *const QadOverlay,
) !qad.QadLinear {
    var scratch = std.heap.ArenaAllocator.init(allocator);
    defer scratch.deinit();
    const sa = scratch.allocator();

    const codes_name = try std.fmt.allocPrint(sa, "{s}{s}", .{ base, SUF_CODES });
    const rs_name = try std.fmt.allocPrint(sa, "{s}{s}", .{ base, SUF_ROW_SCALE });
    const tid_name = try std.fmt.allocPrint(sa, "{s}{s}", .{ base, SUF_TILE_ID });
    const toff_name = try std.fmt.allocPrint(sa, "{s}{s}", .{ base, SUF_TILE_OFF });
    const cb3a_name = try std.fmt.allocPrint(sa, "{s}{s}", .{ base, SUF_CB3_A });
    const cb3b_name = try std.fmt.allocPrint(sa, "{s}{s}", .{ base, SUF_CB3_B });
    const blk_name = try std.fmt.allocPrint(sa, "{s}{s}", .{ base, SUF_BLK_SCALE });

    const codes_field = reader.getField(codes_name) orelse return error.MissingHi2V6Tensor;
    const rs_field = reader.getField(rs_name) orelse return error.MissingHi2V6Tensor;
    const tid_field = reader.getField(tid_name) orelse return error.MissingHi2V6Tensor;

    if (rs_field.shape.len != 1 or rs_field.shape[0] == 0 or rs_field.shape[0] % hi2_v6.TILE_H_V6 != 0) {
        return error.InvalidHi2V6RowScale;
    }
    const rows = rs_field.shape[0];
    const n_rt = rows / hi2_v6.TILE_H_V6;

    const codes_raw = try reader.readField(sa, codes_field);
    const rs_raw = try reader.readField(sa, rs_field);
    const tid_raw = try reader.readField(sa, tid_field);

    const n_words_total = codes_raw.len / 4;
    if (codes_raw.len != n_words_total * 4) return error.InvalidTensorSize;
    const codes = try sa.alloc(u32, n_words_total);
    for (0..n_words_total) |i| {
        codes[i] = std.mem.readInt(u32, codes_raw[i * 4 ..][0..4], .little);
    }

    if (rs_raw.len != rows * 4) return error.InvalidTensorSize;
    const row_scale = try sa.alloc(f32, rows);
    for (0..rows) |i| {
        row_scale[i] = @bitCast(std.mem.readInt(u32, rs_raw[i * 4 ..][0..4], .little));
    }

    // Determine n_kt from tile_code_id and codes total words.
    const ids_len = tid_raw.len;
    if (ids_len == 0) return error.InvalidHi2V6TileBounds;
    var n_kt: usize = 0;
    if (ids_len == n_rt) {
        // Slim v6.2: 1 codec id per 16-row strip
        var words_per_kt: usize = 0;
        for (tid_raw) |cid| {
            const spec = try hi2_v6.codeSpec(cid);
            words_per_kt += spec.n_words;
        }
        if (words_per_kt == 0 or n_words_total % words_per_kt != 0) return error.InvalidHi2V6TileBounds;
        n_kt = n_words_total / words_per_kt;
    } else {
        if (ids_len % n_rt != 0) return error.InvalidHi2V6TileBounds;
        n_kt = ids_len / n_rt;
    }
    const cols = n_kt * hi2_v6.TILE_W_V6;
    const n_tiles = n_rt * n_kt;

    const tile_code_id = try sa.alloc(u8, n_tiles);
    if (ids_len == n_rt) {
        for (0..n_rt) |rt| {
            @memset(tile_code_id[rt * n_kt ..][0..n_kt], tid_raw[rt]);
        }
    } else {
        @memcpy(tile_code_id, tid_raw);
    }

    const tile_off = try sa.alloc(u32, n_tiles + 1);
    if (reader.getField(toff_name)) |toff_field| {
        const toff_raw = try reader.readField(sa, toff_field);
        if (toff_raw.len != (n_tiles + 1) * 4) return error.InvalidHi2V6TileBounds;
        for (0..n_tiles + 1) |i| {
            tile_off[i] = std.mem.readInt(u32, toff_raw[i * 4 ..][0..4], .little);
        }
    } else {
        tile_off[0] = 0;
        for (0..n_tiles) |tid| {
            const spec = try hi2_v6.codeSpec(tile_code_id[tid]);
            tile_off[tid + 1] = tile_off[tid] + spec.n_words;
        }
    }

    var cb3_a: ?[8]i8 = null;
    var cb3_b: ?[8]i8 = null;
    if (reader.getField(cb3a_name)) |af| {
        const ar = try reader.readField(sa, af);
        if (ar.len != 8) return error.InvalidHi2V6Cb3Shape;
        var a8: [8]i8 = undefined;
        for (0..8) |i| a8[i] = @bitCast(ar[i]);
        cb3_a = a8;
    }
    if (reader.getField(cb3b_name)) |bf| {
        const br = try reader.readField(sa, bf);
        if (br.len != 8) return error.InvalidHi2V6Cb3Shape;
        var b8: [8]i8 = undefined;
        for (0..8) |i| b8[i] = @bitCast(br[i]);
        cb3_b = b8;
    }

    var blk_scale: ?[]f16 = null;
    if (reader.getField(blk_name)) |blkf| {
        const br = try reader.readField(sa, blkf);
        const nf = br.len / 2;
        const bs = try sa.alloc(f16, nf);
        for (0..nf) |i| {
            bs[i] = @bitCast(std.mem.readInt(u16, br[i * 2 ..][0..2], .little));
        }
        blk_scale = bs;
    }

    const cb3_on_disk = cb3_a != null and cb3_b != null;
    var effective_qopts = qopts;
    if (!cb3_on_disk) {
        // When cb3 tables are absent on disk, cb3 is frozen; skip idx6 extraction
        // and cache f32 weights once per active block so forward/backward borrow `w_eff`.
        effective_qopts.tune_cb3 = false;
        effective_qopts.precache_weight_f32 = true;
    }

    var qm = try qad.QadLinear.init(allocator, .{
        .rows = rows,
        .cols = cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_code_id,
        .row_scale = row_scale,
        .rot_in = qmeta.rot_in,
        .rot_out = qmeta.rot_out,
        .outer_svh = qmeta.outer_svh,
        .col_seed = qmeta.col_seed,
        .row_seed = qmeta.row_seed,
        .col_off = qmeta.col_off,
        .row_off = qmeta.row_off,
        .cb3_a = cb3_a,
        .cb3_b = cb3_b,
        .blk_scale = blk_scale,
        .blk_k = qmeta.blk_k,
    }, effective_qopts);
    errdefer qm.deinit();

    try overlay.applyToQad(base, &qm);
    return qm;
}

// ---------------------------------------------------------------------------
// CalibStore (bf16 file-backed store for [num_sequences, seq_len, wide_dim])
// ---------------------------------------------------------------------------

pub const CalibDtype = enum { bf16, f32 };

pub const CalibStore = struct {
    allocator: Allocator,
    io: std.Io,
    file: std.Io.File,
    num_sequences: usize,
    seq_len: usize,
    width: usize,
    dtype: CalibDtype,
    seq_bytes: usize,

    pub fn totalBytesFor(num_sequences: usize, seq_len: usize, width: usize, dtype: CalibDtype) !u64 {
        const elems = try std.math.mul(u64, @intCast(num_sequences), @intCast(seq_len));
        const total_elems = try std.math.mul(u64, elems, @intCast(width));
        const elem_b: u64 = if (dtype == .bf16) 2 else 4;
        return std.math.mul(u64, total_elems, elem_b);
    }

    pub fn initFile(
        allocator: Allocator,
        io: std.Io,
        path: []const u8,
        num_sequences: usize,
        seq_len: usize,
        width: usize,
        dtype: CalibDtype,
    ) !CalibStore {
        if (num_sequences == 0 or seq_len == 0 or width == 0) return error.InvalidShape;
        if (std.fs.path.dirname(path)) |parent| {
            if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        const elem_b: usize = if (dtype == .bf16) 2 else 4;
        const seq_elems = try std.math.mul(usize, seq_len, width);
        const seq_bytes = try std.math.mul(usize, seq_elems, elem_b);

        const file = try createFileAny(io, path);
        errdefer file.close(io);
        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .num_sequences = num_sequences,
            .seq_len = seq_len,
            .width = width,
            .dtype = dtype,
            .seq_bytes = seq_bytes,
        };
    }

    pub fn openFileExisting(
        allocator: Allocator,
        io: std.Io,
        path: []const u8,
        num_sequences: usize,
        seq_len: usize,
        width: usize,
        dtype: CalibDtype,
    ) !CalibStore {
        if (num_sequences == 0 or seq_len == 0 or width == 0) return error.InvalidShape;
        const elem_b: usize = if (dtype == .bf16) 2 else 4;
        const seq_elems = try std.math.mul(usize, seq_len, width);
        const seq_bytes = try std.math.mul(usize, seq_elems, elem_b);
        const min_total = try std.math.mul(u64, @intCast(num_sequences), @intCast(seq_bytes));

        const file = try openFileAny(io, path, .{ .mode = .read_write });
        errdefer file.close(io);
        const file_len = try file.length(io);
        if (file_len < min_total) return error.CorruptResumeCalibStore;

        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .num_sequences = num_sequences,
            .seq_len = seq_len,
            .width = width,
            .dtype = dtype,
            .seq_bytes = seq_bytes,
        };
    }

    pub fn deinit(self: *CalibStore) void {
        self.file.close(self.io);
        self.* = undefined;
    }

    pub fn writeSeq(self: *CalibStore, seq: usize, x: []const f32) !void {
        if (seq >= self.num_sequences) return error.SequenceOutOfRange;
        if (x.len != self.seq_len * self.width) return error.InvalidShape;
        const offset: u64 = @intCast(seq * self.seq_bytes);
        if (self.dtype == .f32) {
            const buf = try self.allocator.alloc(u8, self.seq_bytes);
            defer self.allocator.free(buf);
            for (x, 0..) |v, i| {
                std.mem.writeInt(u32, buf[i * 4 ..][0..4], @bitCast(v), .little);
            }
            try self.file.writePositionalAll(self.io, buf, offset);
        } else {
            const buf = try self.allocator.alloc(u8, self.seq_bytes);
            defer self.allocator.free(buf);
            for (x, 0..) |v, i| {
                std.mem.writeInt(u16, buf[i * 2 ..][0..2], f32ToBf16Truncate(v), .little);
            }
            try self.file.writePositionalAll(self.io, buf, offset);
        }
    }

    pub fn readSeqInto(self: *CalibStore, seq: usize, out: []f32) !void {
        if (seq >= self.num_sequences) return error.SequenceOutOfRange;
        if (out.len != self.seq_len * self.width) return error.InvalidShape;
        const offset: u64 = @intCast(seq * self.seq_bytes);
        const buf = try self.allocator.alloc(u8, self.seq_bytes);
        defer self.allocator.free(buf);
        const n = try self.file.readPositionalAll(self.io, buf, offset);
        if (n != self.seq_bytes) return error.TruncatedFile;
        if (self.dtype == .f32) {
            for (out, 0..) |*dst, i| {
                dst.* = @bitCast(std.mem.readInt(u32, buf[i * 4 ..][0..4], .little));
            }
        } else {
            for (out, 0..) |*dst, i| {
                dst.* = bf16ToF32(std.mem.readInt(u16, buf[i * 2 ..][0..2], .little));
            }
        }
    }
};

// ---------------------------------------------------------------------------
// QadOverlay & CheckpointExporter
// ---------------------------------------------------------------------------

pub const LayerPatch = struct {
    base: []u8,
    row_scale: []f32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
};

pub const QadOverlay = struct {
    allocator: Allocator,
    map: std.StringHashMap(usize),
    patches: std.ArrayList(LayerPatch),

    pub fn init(allocator: Allocator) QadOverlay {
        return .{
            .allocator = allocator,
            .map = std.StringHashMap(usize).init(allocator),
            .patches = .empty,
        };
    }

    pub fn deinit(self: *QadOverlay) void {
        for (self.patches.items) |p| {
            self.allocator.free(p.base);
            self.allocator.free(p.row_scale);
        }
        self.patches.deinit(self.allocator);
        self.map.deinit();
        self.* = undefined;
    }

    pub fn getPatch(self: *const QadOverlay, base: []const u8) ?*const LayerPatch {
        const idx = self.map.get(base) orelse return null;
        return &self.patches.items[idx];
    }

    pub fn applyToQad(self: *const QadOverlay, base: []const u8, qm: *qad.QadLinear) !void {
        const patch = self.getPatch(base) orelse return;
        if (qm.rows != patch.row_scale.len) return error.InvalidOverlayShape;
        for (0..qm.rows) |r| {
            const v = patch.row_scale[r];
            if (!std.math.isFinite(v)) return error.NonFiniteQadParameter;
            qm.row_scale[r] = v;
            qm.scale_mult[r] = 1.0;
        }
        if (qm.idx6_u8 != null) {
            if (patch.cb3_a) |ca| {
                if (qm.cb3_a_pos) |*pos| {
                    for (0..4) |i| pos[i] = @floatFromInt(ca[4 + i]);
                }
            }
            if (patch.cb3_b) |cb| {
                if (qm.cb3_b_pos) |*pos| {
                    for (0..4) |i| pos[i] = @floatFromInt(cb[4 + i]);
                }
            }
        }
    }

    pub fn putEntry(self: *QadOverlay, base: []const u8, qm: *const qad.QadLinear, has_cb3: bool) !void {
        if (self.map.contains(base)) return error.DuplicateQadPatch;
        const base_dup = try self.allocator.dupe(u8, base);
        errdefer self.allocator.free(base_dup);
        const rs = try self.allocator.alloc(f32, qm.rows);
        errdefer self.allocator.free(rs);
        for (0..qm.rows) |r| rs[r] = qm.row_scale[r] * qm.scale_mult[r];
        const cb = if (has_cb3) qm.currentCb3Full() else null;
        const idx = self.patches.items.len;
        try self.patches.append(self.allocator, .{
            .base = base_dup,
            .row_scale = rs,
            .cb3_a = if (cb) |c| c.a else null,
            .cb3_b = if (cb) |c| c.b else null,
        });
        try self.map.put(base_dup, idx);
    }
};

pub const ExportEntry = struct {
    base: []u8,
    qm: *const qad.QadLinear,
    has_cb3: bool,
};

fn copyFileAny(io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    if (std.fs.path.isAbsolute(src_path) and std.fs.path.isAbsolute(dst_path)) {
        try std.Io.Dir.copyFileAbsolute(src_path, dst_path, io, .{ .replace = false });
        return;
    }
    try std.Io.Dir.cwd().copyFile(src_path, std.Io.Dir.cwd(), dst_path, io, .{ .replace = false });
}

fn cloneOrCopyFile(
    allocator: Allocator,
    io: std.Io,
    src_path: []const u8,
    dst_path: []const u8,
    full_copy_checked: *bool,
    total_source_bytes: u64,
    out_probe_path: []const u8,
) !void {
    if (builtin.os.tag == .macos) {
        const src_z = try dupeZ(allocator, src_path);
        defer allocator.free(src_z);
        const dst_z = try dupeZ(allocator, dst_path);
        defer allocator.free(dst_z);
        if (clonefile(src_z.ptr, dst_z.ptr, 0) == 0) return;
    }
    if (!full_copy_checked.*) {
        const free = try freeSpaceAtNearestExisting(allocator, out_probe_path);
        const need = std.math.add(u64, total_source_bytes, MIN_DISK_SAFETY_BYTES) catch
            return error.DiskSpaceOverflow;
        if (free < need) return error.InsufficientOutputSpace;
        full_copy_checked.* = true;
    }
    try copyFileAny(io, src_path, dst_path);
}

fn cloneTree(
    arena: Allocator,
    allocator: Allocator,
    io: std.Io,
    src_dir_path: []const u8,
    dst_dir_path: []const u8,
    full_copy_checked: *bool,
    total_source_bytes: u64,
    out_probe_path: []const u8,
) !void {
    const src_dir = try openDirFlex(io, src_dir_path, true);
    defer src_dir.close(io);
    var it = src_dir.iterate();
    while (try it.next(io)) |entry| {
        const src_child = try std.fs.path.join(arena, &.{ src_dir_path, entry.name });
        const dst_child = try std.fs.path.join(arena, &.{ dst_dir_path, entry.name });
        if (entry.kind == .directory) {
            try std.Io.Dir.cwd().createDirPath(io, dst_child);
            try cloneTree(arena, allocator, io, src_child, dst_child, full_copy_checked, total_source_bytes, out_probe_path);
        } else {
            try cloneOrCopyFile(allocator, io, src_child, dst_child, full_copy_checked, total_source_bytes, out_probe_path);
        }
    }
}

fn patchQadConfig(allocator: Allocator, io: std.Io, cfg: *const cfg_mod.Config, out_dir: []const u8) !void {
    const cfg_path = try std.fs.path.join(allocator, &.{ out_dir, "config.json" });
    defer allocator.free(cfg_path);

    const existing = readFileLimited(io, allocator, cfg_path, 8 << 20) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    if (existing == null) {
        const synth = try cfg_mod.synthesizeHfConfigJson(allocator, cfg, .{ .qad = true });
        defer allocator.free(synth);
        try writeBytesFile(io, cfg_path, synth);
        return;
    }
    defer allocator.free(existing.?);

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const aa = arena_state.allocator();

    var parsed = try std.json.parseFromSlice(std.json.Value, aa, existing.?, .{});
    const root_obj = switch (parsed.value) {
        .object => |*o| o,
        else => return error.InvalidConfig,
    };
    if (root_obj.getPtr("quantization_config")) |qptr| {
        if (qptr.* == .object) {
            try qptr.object.put(aa, "qad", .{ .bool = true });
        }
    } else {
        var qobj: std.json.ObjectMap = .empty;
        try qobj.put(aa, "quant_method", .{ .string = "hi2" });
        try qobj.put(aa, "format_version", .{ .string = "6.2" });
        try qobj.put(aa, "qad", .{ .bool = true });
        try root_obj.put(aa, "quantization_config", .{ .object = qobj });
    }
    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{ .whitespace = .indent_2 } };
    try jw.write(parsed.value);
    try out.writer.writeByte('\n');
    try writeBytesFile(io, cfg_path, out.written());
}

pub const CheckpointExporter = struct {
    allocator: Allocator,
    io: std.Io,
    src_dir: []u8,
    out_dir: []u8,
    shard_files: []?std.Io.File,
    tensor_count: usize,
    updated_row_scales: usize,
    updated_cb3_fields: usize,
    committed: bool,
    resumed: bool = false,

    pub fn beginExisting(allocator: Allocator, io: std.Io, shell: *const ModelShell, out_dir: []const u8) !CheckpointExporter {
        if (out_dir.len == 0) return error.InvalidOutputDirectory;
        var existing = openDirFlex(io, out_dir, false) catch return error.MissingResumeOutputDirectory;
        existing.close(io);
        try patchQadConfig(allocator, io, &shell.cfg, out_dir);

        const shard_files = try allocator.alloc(?std.Io.File, shell.reader.shards.len);
        errdefer allocator.free(shard_files);
        @memset(shard_files, null);

        const src_dup = try allocator.dupe(u8, shell.checkpoint_dir);
        errdefer allocator.free(src_dup);
        const out_dup = try allocator.dupe(u8, out_dir);
        errdefer allocator.free(out_dup);

        return .{
            .allocator = allocator,
            .io = io,
            .src_dir = src_dup,
            .out_dir = out_dup,
            .shard_files = shard_files,
            .tensor_count = shell.reader.count(),
            .updated_row_scales = 0,
            .updated_cb3_fields = 0,
            .committed = false,
            .resumed = true,
        };
    }

    pub fn begin(allocator: Allocator, io: std.Io, shell: *const ModelShell, out_dir: []const u8) !CheckpointExporter {
        if (out_dir.len == 0) return error.InvalidOutputDirectory;
        var out_existed_empty = false;
        if (openDirFlex(io, out_dir, true)) |existing_const| {
            var existing = existing_const;
            defer existing.close(io);
            var eit = existing.iterate();
            if ((try eit.next(io)) != null) return error.OutputDirectoryExists;
            out_existed_empty = true;
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
        if (!out_existed_empty) try std.Io.Dir.cwd().createDirPath(io, out_dir);
        errdefer std.Io.Dir.cwd().deleteTree(io, out_dir) catch {};

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        var full_copy_checked = false;
        const out_probe = if (std.fs.path.dirname(out_dir)) |p| p else ".";
        try cloneTree(
            arena_state.allocator(),
            allocator,
            io,
            shell.checkpoint_dir,
            out_dir,
            &full_copy_checked,
            shell.totalSourceBytes(),
            out_probe,
        );
        try patchQadConfig(allocator, io, &shell.cfg, out_dir);

        const shard_files = try allocator.alloc(?std.Io.File, shell.reader.shards.len);
        errdefer allocator.free(shard_files);
        @memset(shard_files, null);

        const src_dup = try allocator.dupe(u8, shell.checkpoint_dir);
        errdefer allocator.free(src_dup);
        const out_dup = try allocator.dupe(u8, out_dir);
        errdefer allocator.free(out_dup);

        return .{
            .allocator = allocator,
            .io = io,
            .src_dir = src_dup,
            .out_dir = out_dup,
            .shard_files = shard_files,
            .tensor_count = shell.reader.count(),
            .updated_row_scales = 0,
            .updated_cb3_fields = 0,
            .committed = false,
            .resumed = false,
        };
    }

    pub fn deinit(self: *CheckpointExporter) void {
        self.closeShardFiles();
        self.allocator.free(self.shard_files);
        if (!self.committed and !self.resumed) {
            std.Io.Dir.cwd().deleteTree(self.io, self.out_dir) catch {};
        }
        self.allocator.free(self.src_dir);
        self.allocator.free(self.out_dir);
        self.* = undefined;
    }

    fn closeShardFiles(self: *CheckpointExporter) void {
        for (self.shard_files) |*slot| {
            if (slot.*) |f| {
                f.close(self.io);
                slot.* = null;
            }
        }
    }

    fn writePatch(self: *CheckpointExporter, shell: *const ModelShell, field: *const shards.SourceField, bytes: []const u8) !void {
        if (bytes.len != field.data_len) return error.InvalidPatchLength;
        const si = field.shard_index;
        if (si >= shell.reader.shards.len or si >= self.shard_files.len) return error.InvalidShardIndex;
        if (self.shard_files[si] == null) {
            const shard_path = shell.reader.shards[si].path;
            const base = std.fs.path.basename(shard_path);
            const out_path = try std.fs.path.join(self.allocator, &.{ self.out_dir, base });
            defer self.allocator.free(out_path);
            self.shard_files[si] = if (std.fs.path.isAbsolute(out_path))
                try std.Io.Dir.openFileAbsolute(self.io, out_path, .{ .mode = .read_write })
            else
                try std.Io.Dir.cwd().openFile(self.io, out_path, .{ .mode = .read_write });
        }
        try self.shard_files[si].?.writePositionalAll(self.io, bytes, field.data_offset);
    }

    pub fn patchLayer(
        self: *CheckpointExporter,
        shell: *const ModelShell,
        entries: []const ExportEntry,
        overlay: *const QadOverlay,
    ) !void {
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        for (entries) |entry| {
            const patch = overlay.getPatch(entry.base) orelse return error.MissingQadPatch;
            const rs_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ entry.base, SUF_ROW_SCALE });
            const rs_field = shell.reader.getField(rs_name) orelse return error.MissingHi2V6Tensor;
            const rs_bytes = try arena.alloc(u8, patch.row_scale.len * 4);
            for (patch.row_scale, 0..) |v, i| {
                std.mem.writeInt(u32, rs_bytes[i * 4 ..][0..4], @bitCast(v), .little);
            }
            try self.writePatch(shell, rs_field, rs_bytes);
            self.updated_row_scales += 1;

            if (!entry.has_cb3) continue;
            if (patch.cb3_a) |ca| {
                const a_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ entry.base, SUF_CB3_A });
                const a_field = shell.reader.getField(a_name) orelse return error.MissingHi2V6Tensor;
                var abytes: [8]u8 = undefined;
                for (0..8) |i| abytes[i] = @bitCast(ca[i]);
                try self.writePatch(shell, a_field, &abytes);
                self.updated_cb3_fields += 1;
            }
            if (patch.cb3_b) |cb| {
                const b_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ entry.base, SUF_CB3_B });
                const b_field = shell.reader.getField(b_name) orelse return error.MissingHi2V6Tensor;
                var bbytes: [8]u8 = undefined;
                for (0..8) |i| bbytes[i] = @bitCast(cb[i]);
                try self.writePatch(shell, b_field, &bbytes);
                self.updated_cb3_fields += 1;
            }
        }
    }

    pub fn verifyRowScaleCount(self: *const CheckpointExporter, expected: usize) !void {
        if (self.updated_row_scales != expected) return error.MissingHi2V6Tensor;
    }

    pub fn finish(self: *CheckpointExporter) !ExportResult {
        self.closeShardFiles();
        self.committed = true;
        return .{
            .tensor_count = self.tensor_count,
            .updated_row_scales = self.updated_row_scales,
            .updated_cb3_fields = self.updated_cb3_fields,
        };
    }
};

// ---------------------------------------------------------------------------
// LayerLoader & ModelShell
// ---------------------------------------------------------------------------

fn makeLayerConfig(
    cfg: *const cfg_mod.Config,
    quant: QuantMeta,
    block_index: usize,
) m5_layer.LayerConfig {
    const blk = cfg.blocks[block_index];
    return .{
        .block_index = block_index,
        .src_layer_index = blk.src_layer_index,
        .attn_kind = blk.attn_kind,
        .ffn_kind = blk.ffn_kind,
        .dim = cfg.dim,
        .num_residuals = cfg.residual.num_residuals,
        .max_forget = cfg.residual.max_forget,
        .norm_eps = cfg.norm_eps,
        .clamp_scale = cfg.squared_relu_tanh_clamp_scale,
        .gdp_n_qk_heads = cfg.gdp.n_qk_heads,
        .gdp_n_v_heads = cfg.gdp.n_v_heads,
        .gdp_qk_head_dim = cfg.gdp.qk_head_dim,
        .gdp_v_head_dim = cfg.gdp.v_head_dim,
        .gdp_conv_k = cfg.gdp.conv_kernel_size,
        .gdp_num_householder = cfg.gdp.num_householder,
        .dsa_n_heads = cfg.n_heads,
        .dsa_n_kv_heads = cfg.n_kv_heads,
        .dsa_head_dim = cfg.head_dim,
        .dsa_idx_n_heads = cfg.dsa.n_heads,
        .dsa_idx_head_dim = cfg.dsa.head_dim,
        .dsa_idx_topk = cfg.dsa.topk,
        .dsa_idx_norm_eps = cfg.dsa.norm_eps,
        .hidden_dim = cfg.hidden_dim,
        .num_experts = cfg.moe.num_experts,
        .top_k = cfg.moe.num_experts_per_tok,
        .routed_scale = cfg.moe.routed_scale,
        .expert_hidden_dim = cfg.moe.expert_hidden_dim,
        .shared_hidden_dim = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts,
        .expert_latent_dim = cfg.moe.expert_latent_dim,
        .rot_in = quant.rot_in,
        .col_seed = quant.col_seed,
        .row_seed = quant.row_seed,
    };
}

fn populateInitialStreamsWithEmbed(
    allocator: Allocator,
    embed_weight: []const f32,
    cfg: *const cfg_mod.Config,
    token_ids: []const u32,
    seq_len: usize,
    store: *CalibStore,
) !void {
    const S = cfg.residual.num_residuals;
    const D = cfg.dim;
    const W = S * D;
    if (store.width != W or store.seq_len != seq_len) return error.InvalidShape;
    if (token_ids.len != store.num_sequences * seq_len) return error.InvalidShape;

    const seq_buf = try allocator.alloc(f32, seq_len * W);
    defer allocator.free(seq_buf);

    for (0..store.num_sequences) |wi| {
        for (0..seq_len) |t| {
            const tid = token_ids[wi * seq_len + t];
            if (tid >= cfg.vocab_size) return error.TokenIdOutOfRange;
            const emb = embed_weight[@as(usize, tid) * D ..][0..D];
            for (0..S) |s| {
                @memcpy(seq_buf[(t * S + s) * D ..][0..D], emb);
            }
        }
        try store.writeSeq(wi, seq_buf);
    }
}

pub const LayerLoader = struct {
    export_allocator: Allocator,
    layer_allocator: Allocator,
    block_index: usize,
    layer: m5_layer.Layer,
    exports: []ExportEntry,

    pub fn load(
        shell: *ModelShell,
        block_index: usize,
        overlay: *const QadOverlay,
    ) !LayerLoader {
        if (block_index >= shell.cfg.blocks.len) return error.LayerIndexOutOfRange;
        const blk = shell.cfg.blocks[block_index];
        const L = blk.src_layer_index;

        // Use page_allocator for heavy layer buffers so OS reclaims immediately on deinit().
        const la = std.heap.page_allocator;
        const ea = shell.allocator;

        var lc = makeLayerConfig(&shell.cfg, shell.quant, block_index);

        // Infer shared_hidden_dim from checkpoint if present (e.g. 4096 vs 12288).
        if (blk.ffn_kind == .shortcut_moe) {
            var nb: [128]u8 = undefined;
            const sw1_rs = try std.fmt.bufPrint(&nb, "layers.{d}.shared_experts.w1{s}", .{ L, SUF_ROW_SCALE });
            if (shell.reader.getField(sw1_rs)) |f| {
                if (f.shape.len == 1 and f.shape[0] > 0) lc.shared_hidden_dim = f.shape[0];
            }
        }
        try lc.validate();

        var layer = m5_layer.Layer{ .allocator = la, .cfg = lc };
        errdefer layer.deinit();

        var exports = std.ArrayList(ExportEntry).empty;
        errdefer {
            for (exports.items) |ex| ea.free(ex.base);
            exports.deinit(ea);
        }

        const rdr = &shell.reader;
        var nbuf: [256]u8 = undefined;

        const addQad = struct {
            fn load(
                alloc: Allocator,
                exp_alloc: Allocator,
                r: *shards.SourceReader,
                qm: QuantMeta,
                qo: qad.QadInitOptions,
                ov: *const QadOverlay,
                ex_list: *std.ArrayList(ExportEntry),
                base: []const u8,
            ) !qad.QadLinear {
                var lin = try loadQadFromReader(alloc, r, base, qm, qo, ov);
                errdefer lin.deinit();
                var cb_a_buf: [256]u8 = undefined;
                var cb_b_buf: [256]u8 = undefined;
                const a_name = try std.fmt.bufPrint(&cb_a_buf, "{s}{s}", .{ base, SUF_CB3_A });
                const b_name = try std.fmt.bufPrint(&cb_b_buf, "{s}{s}", .{ base, SUF_CB3_B });
                const cb3_on_disk = r.getField(a_name) != null and r.getField(b_name) != null;
                const has_cb3 = cb3_on_disk and lin.idx6_u8 != null and lin.cb3_a_pos != null and lin.cb3_b_pos != null;
                const bdup = try exp_alloc.dupe(u8, base);
                errdefer exp_alloc.free(bdup);
                try ex_list.append(exp_alloc, .{ .base = bdup, .qm = undefined, .has_cb3 = has_cb3 });
                return lin;
            }
        };

        // Load attention weights
        if (blk.attn_kind != .none) {
            layer.attn_norm_w = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_norm.weight", .{L}), lc.dim);
            layer.attn_read_logit = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_connection.reader.read_logit", .{L}), lc.num_residuals);
            layer.attn_write_logit = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_connection.writer.write_logit", .{L}), lc.num_residuals);
            layer.attn_retention_logit = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_connection.writer.discount.retention_logit", .{L}), lc.num_residuals);
        }
        switch (blk.attn_kind) {
            .gdp => {
                layer.gdp_wq = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wq", .{L}));
                layer.gdp_wk = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wk", .{L}));
                layer.gdp_wv = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wv", .{L}));
                layer.gdp_wo_gate = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo_gate", .{L}));
                layer.gdp_wo = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo", .{L}));

                layer.gdp_w_decay = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.w_decay.weight", .{L}), lc.gdp_n_v_heads * lc.dim);
                layer.gdp_w_beta = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.w_beta.weight", .{L}), lc.gdp_n_v_heads * lc.gdp_num_householder * lc.dim);
                layer.gdp_q_conv1d = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.q_conv1d.weight", .{L}), lc.gdpQDim() * lc.gdp_conv_k);
                layer.gdp_k_conv1d = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.k_conv1d.weight", .{L}), lc.gdpKDim() * lc.gdp_conv_k);
                layer.gdp_v_conv1d = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.v_conv1d.weight", .{L}), lc.gdpVDim() * lc.gdp_conv_k);
                layer.gdp_a_log = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.decay.A_log", .{L}), lc.gdp_n_v_heads);
                layer.gdp_dt_bias = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.decay.dt_bias", .{L}), lc.gdp_n_v_heads);
                layer.gdp_o_norm_w = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.o_norm.weight", .{L}), lc.gdpVoDim());
            },
            .dsa => {
                layer.dsa_wq = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wq", .{L}));
                layer.dsa_wk = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wk", .{L}));
                layer.dsa_wv = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wv", .{L}));
                layer.dsa_wo = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo", .{L}));
                layer.dsa_idx_wq_b = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.wq_b", .{L}));
                layer.dsa_idx_wk = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.wk", .{L}));

                layer.dsa_idx_weights_proj = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.weights_proj.weight", .{L}), lc.dsa_idx_n_heads * lc.dim);
                layer.dsa_idx_q_input_norm_w = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.q_input_norm.weight", .{L}), lc.dim);
                layer.dsa_idx_q_input_norm_b = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.q_input_norm.bias", .{L}), lc.dim);
                layer.dsa_idx_k_norm_w = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.k_norm.weight", .{L}), lc.dsa_idx_head_dim);
                layer.dsa_idx_k_norm_b = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.k_norm.bias", .{L}), lc.dsa_idx_head_dim);
            },
            .none => {},
        }

        // Load FFN weights
        if (blk.ffn_kind != .none) {
            layer.ffn_norm_w = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_norm.weight", .{L}), lc.dim);
            layer.ffn_read_logit = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_connection.reader.read_logit", .{L}), lc.num_residuals);
            layer.ffn_write_logit = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_connection.writer.write_logit", .{L}), lc.num_residuals);
            layer.ffn_retention_logit = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_connection.writer.discount.retention_logit", .{L}), lc.num_residuals);
        }
        switch (blk.ffn_kind) {
            .dense => {
                layer.dense_w1 = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.ffn.w1", .{L}));
                layer.dense_w2 = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.ffn.w2", .{L}));
            },
            .shortcut_moe => {
                layer.shortcut_pre_norm_w = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.shortcut_moe_pre_norm.weight", .{L}), lc.dim);
                layer.shortcut_read_logit = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.shortcut_moe_reader.read_logit", .{L}), lc.num_residuals);
                layer.router_gate_w = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.gate.weight", .{L}), lc.num_experts * lc.dim);
                layer.router_biases = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.router_biases", .{L}), lc.num_experts);
                layer.routed_expert_norm_w = try readDenseF32(la, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_norm.weight", .{L}), lc.expert_latent_dim);

                layer.routed_down_proj = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_down_proj", .{L}));
                layer.routed_up_proj = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_up_proj", .{L}));
                layer.shared_w1 = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.shared_experts.w1", .{L}));
                layer.shared_w2 = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.shared_experts.w2", .{L}));

                layer.experts_w1 = try la.alloc(qad.QadLinear, lc.num_experts);
                layer.experts_w2 = try la.alloc(qad.QadLinear, lc.num_experts);
                var e1_b: usize = 0;
                var e2_b: usize = 0;
                errdefer {
                    for (layer.experts_w1[0..e1_b]) |*m| m.deinit();
                    for (layer.experts_w2[0..e2_b]) |*m| m.deinit();
                }
                for (0..lc.num_experts) |e| {
                    layer.experts_w1[e] = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.experts.{d}.w1", .{ L, e }));
                    e1_b += 1;
                    layer.experts_w2[e] = try addQad.load(la, ea, rdr, shell.quant, shell.qad_options, overlay, &exports, try std.fmt.bufPrint(&nbuf, "layers.{d}.experts.{d}.w2", .{ L, e }));
                    e2_b += 1;
                }
            },
            .none => {},
        }

        // Pin immutable f32 weights across GPUs (striped by expert index for MoE).
        var gpu_cursor: usize = 0;
        inline for (.{
            &layer.gdp_wq,      &layer.gdp_wk,           &layer.gdp_wv,     &layer.gdp_wo_gate,
            &layer.gdp_wo,      &layer.dsa_wq,           &layer.dsa_wk,     &layer.dsa_wv,
            &layer.dsa_wo,      &layer.dsa_idx_wq_b,     &layer.dsa_idx_wk, &layer.dense_w1,
            &layer.dense_w2,    &layer.routed_down_proj, &layer.routed_up_proj,
            &layer.shared_w1,   &layer.shared_w2,
        }) |qm_slot| {
            if (qm_slot.*) |*m| {
                m.cacheWeightOnGpu(gpu_cursor);
                gpu_cursor += 1;
            }
        }
        for (layer.experts_w1, 0..) |*m, e| m.cacheWeightOnGpu(e);
        for (layer.experts_w2, 0..) |*m, e| m.cacheWeightOnGpu(e);

        // Bind ExportEntry.qm pointers now that `layer` is pinned in the returned struct?
        // Note: returning by value moves `layer`, so bind pointers to `layer` fields inside a helper OR look up by index!
        var loader = LayerLoader{
            .export_allocator = ea,
            .layer_allocator = la,
            .block_index = block_index,
            .layer = layer,
            .exports = try exports.toOwnedSlice(ea),
        };
        loader.rebindExportPointers();
        return loader;
    }

    pub fn rebindExportPointers(self: *LayerLoader) void {
        var idx: usize = 0;
        const l = &self.layer;
        switch (l.cfg.attn_kind) {
            .gdp => {
                self.exports[idx].qm = &l.gdp_wq.?;
                idx += 1;
                self.exports[idx].qm = &l.gdp_wk.?;
                idx += 1;
                self.exports[idx].qm = &l.gdp_wv.?;
                idx += 1;
                self.exports[idx].qm = &l.gdp_wo_gate.?;
                idx += 1;
                self.exports[idx].qm = &l.gdp_wo.?;
                idx += 1;
            },
            .dsa => {
                self.exports[idx].qm = &l.dsa_wq.?;
                idx += 1;
                self.exports[idx].qm = &l.dsa_wk.?;
                idx += 1;
                self.exports[idx].qm = &l.dsa_wv.?;
                idx += 1;
                self.exports[idx].qm = &l.dsa_wo.?;
                idx += 1;
                self.exports[idx].qm = &l.dsa_idx_wq_b.?;
                idx += 1;
                self.exports[idx].qm = &l.dsa_idx_wk.?;
                idx += 1;
            },
            .none => {},
        }
        switch (l.cfg.ffn_kind) {
            .dense => {
                self.exports[idx].qm = &l.dense_w1.?;
                idx += 1;
                self.exports[idx].qm = &l.dense_w2.?;
                idx += 1;
            },
            .shortcut_moe => {
                self.exports[idx].qm = &l.routed_down_proj.?;
                idx += 1;
                self.exports[idx].qm = &l.routed_up_proj.?;
                idx += 1;
                self.exports[idx].qm = &l.shared_w1.?;
                idx += 1;
                self.exports[idx].qm = &l.shared_w2.?;
                idx += 1;
                for (0..l.cfg.num_experts) |e| {
                    self.exports[idx].qm = &l.experts_w1[e];
                    idx += 1;
                    self.exports[idx].qm = &l.experts_w2[e];
                    idx += 1;
                }
            },
            .none => {},
        }
    }

    pub fn deinit(self: *LayerLoader) void {
        for (self.exports) |ex| self.export_allocator.free(ex.base);
        self.export_allocator.free(self.exports);
        self.layer.deinit();
        self.* = undefined;
    }

    pub fn exportEntryCount(self: *const LayerLoader) usize {
        return self.exports.len;
    }

    pub fn qadLinearCodeBpw(qm: *const qad.QadLinear) !f64 {
        if (qm.tile_code_id.len == 0) return error.MissingHi2V6Tensor;
        var w_sum: f64 = 0.0;
        for (qm.tile_code_id) |cid| {
            const spec = try hi2_v6.codeSpec(cid);
            w_sum += @as(f64, @floatFromInt(spec.bpw_x100)) / 100.0;
        }
        return w_sum / @as(f64, @floatFromInt(qm.tile_code_id.len));
    }

    pub fn effectiveCodeBpw(self: *const LayerLoader) !f64 {
        self.rebindConstCheck();
        var has_experts = false;
        var has_trainable = false;
        for (self.exports) |ex| {
            if (std.mem.indexOf(u8, ex.base, ".experts.") != null) has_experts = true;
            if (!ex.qm.isAllPlain8()) has_trainable = true;
        }
        var weighted: f64 = 0.0;
        var elems_total: f64 = 0.0;
        for (self.exports) |ex| {
            if (has_experts) {
                if (std.mem.indexOf(u8, ex.base, ".experts.") == null) continue;
            } else if (has_trainable) {
                if (ex.qm.isAllPlain8()) continue;
            }
            const qm = ex.qm;
            const n_elems: f64 = @floatFromInt(qm.rows * qm.cols);
            const avg_bpw = try qadLinearCodeBpw(qm);
            weighted += avg_bpw * n_elems;
            elems_total += n_elems;
        }
        if (elems_total == 0.0) return error.MissingHi2V6Tensor;
        return weighted / elems_total;
    }

    fn rebindConstCheck(self: *const LayerLoader) void {
        _ = self;
    }

    pub fn commitPatch(
        self: *LayerLoader,
        shell: *const ModelShell,
        overlay: *QadOverlay,
        exporter: *CheckpointExporter,
    ) !void {
        self.rebindExportPointers();
        for (self.exports) |ex| {
            try overlay.putEntry(ex.base, ex.qm, ex.has_cb3);
        }
        try exporter.patchLayer(shell, self.exports, overlay);
    }
};

fn hashDirSourceContent(
    allocator: Allocator,
    io: std.Io,
    dir_path: ?[]const u8,
    reader: *const shards.SourceReader,
) !u64 {
    var hasher = std.hash.Wyhash.init(0x51A7B17E);
    const mixU64 = struct {
        fn f(h: *std.hash.Wyhash, v: u64) void {
            var buf: [8]u8 = undefined;
            std.mem.writeInt(u64, &buf, v, .little);
            h.update(&buf);
        }
    }.f;
    if (dir_path) |dp| {
        for ([_][]const u8{ "config.json", "params.json" }) |cfg_name| {
            const cfg_p = try std.fs.path.join(allocator, &.{ dp, cfg_name });
            defer allocator.free(cfg_p);
            const cfg_bytes = readFileLimited(io, allocator, cfg_p, 8 << 20) catch |err| switch (err) {
                error.FileNotFound => continue,
                else => return err,
            };
            defer allocator.free(cfg_bytes);
            mixU64(&hasher, cfg_name.len);
            hasher.update(cfg_name);
            mixU64(&hasher, cfg_bytes.len);
            hasher.update(cfg_bytes);
        }
    }
    mixU64(&hasher, reader.shards.len);
    mixU64(&hasher, reader.fields.len);
    const chunk_buf = try allocator.alloc(u8, 4 * 1024 * 1024);
    defer allocator.free(chunk_buf);
    for (reader.shards) |shard| {
        mixU64(&hasher, shard.name.len);
        hasher.update(shard.name);
        mixU64(&hasher, shard.file_size);
        mixU64(&hasher, shard.payload_start);
        const sf = shard.file orelse if (std.fs.path.isAbsolute(shard.path))
            try std.Io.Dir.openFileAbsolute(io, shard.path, .{})
        else
            try std.Io.Dir.cwd().openFile(io, shard.path, .{});
        defer if (shard.file == null) sf.close(io);
        var pos: usize = 0;
        while (pos < shard.file_size) {
            const n = @min(chunk_buf.len, shard.file_size - pos);
            const got = try sf.readPositionalAll(io, chunk_buf[0..n], pos);
            if (got != n) return error.UnexpectedEndOfFile;
            hasher.update(chunk_buf[0..n]);
            pos += n;
        }
    }
    return hasher.final();
}

pub const ModelShell = struct {
    allocator: Allocator,
    io: std.Io,
    checkpoint_dir: []u8,
    cfg: cfg_mod.Config,
    quant: QuantMeta,
    reader: shards.SourceReader,
    qad_options: qad.QadInitOptions,
    embed_weight: []f32,

    pub fn init(allocator: Allocator, io: std.Io, checkpoint_dir: []const u8, options: Options) !ModelShell {
        if (checkpoint_dir.len == 0) return error.InvalidCheckpointDirectory;
        const dir_dup = try allocator.dupe(u8, checkpoint_dir);
        errdefer allocator.free(dir_dup);

        const cfg_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "config.json" });
        defer allocator.free(cfg_path);
        const params_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "params.json" });
        defer allocator.free(params_path);

        const config_bytes = readFileLimited(io, allocator, cfg_path, 8 << 20) catch |err| switch (err) {
            error.FileNotFound => try readFileLimited(io, allocator, params_path, 8 << 20),
            else => return err,
        };
        defer allocator.free(config_bytes);

        var cfg = try cfg_mod.parse(allocator, config_bytes);
        errdefer cfg.deinit();
        const quant = try parseQuantMeta(allocator, config_bytes);

        var reader = try shards.SourceReader.open(allocator, io, checkpoint_dir, .{});
        errdefer reader.deinit();

        const embed_weight = try readEmbedWeightF32(allocator, &reader, cfg.vocab_size, cfg.dim);
        errdefer allocator.free(embed_weight);

        return .{
            .allocator = allocator,
            .io = io,
            .checkpoint_dir = dir_dup,
            .cfg = cfg,
            .quant = quant,
            .reader = reader,
            .qad_options = options.qad,
            .embed_weight = embed_weight,
        };
    }

    pub fn deinit(self: *ModelShell) void {
        self.allocator.free(self.embed_weight);
        self.reader.deinit();
        self.cfg.deinit();
        self.allocator.free(self.checkpoint_dir);
        self.* = undefined;
    }

    pub fn blockCount(self: *const ModelShell) usize {
        return self.cfg.blockCount();
    }

    pub fn wideDim(self: *const ModelShell) usize {
        return self.cfg.wideDim();
    }

    pub fn totalSourceBytes(self: *const ModelShell) u64 {
        return self.reader.stats.source_total_bytes;
    }

    pub fn contentFingerprint(self: *const ModelShell) !u64 {
        return hashDirSourceContent(self.allocator, self.io, self.checkpoint_dir, &self.reader);
    }

    pub fn estimateOutputPatchBytes(self: *const ModelShell) u64 {
        var total: u64 = 0;
        for (self.reader.fields) |f| {
            if (std.mem.endsWith(u8, f.name, SUF_ROW_SCALE) or
                std.mem.endsWith(u8, f.name, SUF_CB3_A) or
                std.mem.endsWith(u8, f.name, SUF_CB3_B))
            {
                total +|= @intCast(f.data_len);
            }
        }
        return total;
    }

    pub fn populateInitialStreams(
        self: *const ModelShell,
        allocator: Allocator,
        token_ids: []const u32,
        seq_len: usize,
        store: *CalibStore,
    ) !void {
        try populateInitialStreamsWithEmbed(allocator, self.embed_weight, &self.cfg, token_ids, seq_len, store);
    }

    fn propagateStoreBatched(
        allocator: Allocator,
        wide_dim: usize,
        src_store: *CalibStore,
        dst_store: *CalibStore,
        fwd_ctx: anytype,
        comptime forwardBatchFn: fn (@TypeOf(fwd_ctx), Allocator, []const f32, usize, usize) anyerror![]f32,
    ) !void {
        const seq_len = src_store.seq_len;
        if (src_store.width != wide_dim or dst_store.width != wide_dim or
            dst_store.num_sequences != src_store.num_sequences or dst_store.seq_len != seq_len)
        {
            return error.InvalidShape;
        }
        const seq_elems = seq_len * wide_dim;
        const batch_size: usize = 8;
        const n_batches = (src_store.num_sequences + batch_size - 1) / batch_size;
        const cpu_n = std.Thread.getCpuCount() catch 4;
        const n_workers = if (src_store.num_sequences <= batch_size)
            1
        else
            @min(@min(@as(usize, 8), n_batches), cpu_n);

        const State = struct {
            allocator: Allocator,
            fwd_ctx: @TypeOf(fwd_ctx),
            src_store: *CalibStore,
            dst_store: *CalibStore,
            seq_len: usize,
            seq_elems: usize,
            batch_size: usize,
            next_start: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
            io_lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
            err_lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
            first_err: ?anyerror = null,

            fn lockFlag(flag: *std.atomic.Value(u8)) void {
                while (flag.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
                    std.atomic.spinLoopHint();
                }
            }

            fn unlockFlag(flag: *std.atomic.Value(u8)) void {
                flag.store(0, .release);
            }

            fn recordErr(st: *@This(), err: anyerror) void {
                lockFlag(&st.err_lock);
                defer unlockFlag(&st.err_lock);
                if (st.first_err == null) st.first_err = err;
            }

            fn run(st: *@This()) void {
                const batch_buf = st.allocator.alloc(f32, st.batch_size * st.seq_elems) catch |err| {
                    st.recordErr(err);
                    return;
                };
                defer st.allocator.free(batch_buf);

                var worker_arena = ThreadSafeArena.init(st.allocator);
                defer worker_arena.deinit();
                const worker_alloc = worker_arena.allocator();

                while (true) {
                    const start = st.next_start.fetchAdd(st.batch_size, .monotonic);
                    if (start >= st.src_store.num_sequences) break;
                    const n = @min(st.batch_size, st.src_store.num_sequences - start);

                    {
                        lockFlag(&st.io_lock);
                        defer unlockFlag(&st.io_lock);
                        for (0..n) |bi| {
                            st.src_store.readSeqInto(start + bi, batch_buf[bi * st.seq_elems ..][0..st.seq_elems]) catch |err| {
                                st.recordErr(err);
                                return;
                            };
                        }
                    }

                    _ = worker_arena.reset(.retain_capacity);
                    const out_buf = forwardBatchFn(st.fwd_ctx, worker_alloc, batch_buf[0 .. n * st.seq_elems], n, st.seq_len) catch |err| {
                        st.recordErr(err);
                        return;
                    };

                    {
                        lockFlag(&st.io_lock);
                        defer unlockFlag(&st.io_lock);
                        for (0..n) |bi| {
                            st.dst_store.writeSeq(start + bi, out_buf[bi * st.seq_elems ..][0..st.seq_elems]) catch |err| {
                                st.recordErr(err);
                                return;
                            };
                        }
                    }
                }
            }
        };

        var state = State{
            .allocator = allocator,
            .fwd_ctx = fwd_ctx,
            .src_store = src_store,
            .dst_store = dst_store,
            .seq_len = seq_len,
            .seq_elems = seq_elems,
            .batch_size = batch_size,
        };
        if (n_workers <= 1) {
            state.run();
        } else {
            var threads: [8]std.Thread = undefined;
            var spawned: usize = 0;
            for (0..n_workers) |_| {
                threads[spawned] = std.Thread.spawn(.{}, State.run, .{&state}) catch break;
                spawned += 1;
            }
            if (spawned == 0) state.run();
            for (threads[0..spawned]) |th| th.join();
        }
        if (state.first_err) |err| return err;
    }

    pub fn propagateBlock(
        self: *const ModelShell,
        allocator: Allocator,
        loader: *const LayerLoader,
        src_store: *CalibStore,
        dst_store: *CalibStore,
    ) !void {
        const Call = struct {
            fn fwd(l: *const LayerLoader, a: Allocator, buf: []const f32, n: usize, sl: usize) anyerror![]f32 {
                return l.layer.forwardNoGradBatch(a, buf, n, sl);
            }
        };
        try propagateStoreBatched(allocator, self.wideDim(), src_store, dst_store, loader, Call.fwd);
    }

    pub fn forwardLogits(
        self: *ModelShell,
        allocator: Allocator,
        token_ids: []const u32,
        overlay: *const QadOverlay,
    ) ![]f32 {
        const T = token_ids.len;
        if (T == 0) return error.InvalidShape;
        const S = self.cfg.residual.num_residuals;
        const D = self.cfg.dim;
        const W = S * D;

        var streams = try allocator.alloc(f32, T * W);
        defer allocator.free(streams);
        for (0..T) |t| {
            const tid = token_ids[t];
            if (tid >= self.cfg.vocab_size) return error.TokenIdOutOfRange;
            const emb = self.embed_weight[@as(usize, tid) * D ..][0..D];
            for (0..S) |s| {
                @memcpy(streams[(t * S + s) * D ..][0..D], emb);
            }
        }

        for (0..self.blockCount()) |bi| {
            var loader = try LayerLoader.load(self, bi, overlay);
            defer loader.deinit();
            const next = try loader.layer.forwardNoGrad(allocator, streams, T);
            allocator.free(streams);
            streams = next;
        }

        const read_logit = try readDenseF32(allocator, &self.reader, "wide_residual_readout.read_logit", S);
        defer allocator.free(read_logit);
        const norm_w = try readDenseF32(allocator, &self.reader, "norm.weight", D);
        defer allocator.free(norm_w);
        const lm_head_w = try readOutputWeightF32(allocator, &self.reader, self.cfg.vocab_size, D, self.quant);
        defer allocator.free(lm_head_w);

        var ro = try ops.wideResidualReadForward(allocator, streams, read_logit, T, S, D);
        defer ro.deinit();
        var rn = try ops.rmsNormForward(allocator, ro.out, norm_w, T, D, self.cfg.norm_eps);
        defer rn.deinit();
        var lf = try ops.linearForward(allocator, rn.out, lm_head_w, null, T, D, self.cfg.vocab_size);
        const logits = lf.out;
        lf.out = &.{};
        lf.deinit();
        return logits;
    }

    pub fn qadLayerStreaming(
        self: *ModelShell,
        allocator: Allocator,
        loader: *LayerLoader,
        curr_store: *CalibStore,
        next_store: ?*CalibStore,
        options: QadLayerOptions,
    ) !QadLayer {
        loader.rebindExportPointers();
        const wide_dim = self.wideDim();
        const seq_len = curr_store.seq_len;
        if (curr_store.width != wide_dim) return error.InvalidShape;

        if (options.target_store) |ts| {
            if (ts.width != wide_dim or ts.seq_len != seq_len or ts.num_sequences != curr_store.num_sequences) {
                return error.InvalidShape;
            }
        }

        const frozen_cache: ?FrozenPrefixCache = if (options.target_store) |ts| blk: {
            if (loader.layer.canUseFrozenPrefixMoe()) {
                break :blk try FrozenPrefixCache.init(allocator, &loader.layer, curr_store, next_store, ts);
            }
            break :blk null;
        } else null;
        errdefer if (frozen_cache) |fc| {
            var mut_fc = fc;
            mut_fc.deinit();
        };

        const teacher: ?m5_layer.TeacherLayer = if (options.target_store == null) blk: {
            const teacher_alloc = std.heap.page_allocator;
            break :blk try loader.layer.makeTeacher(teacher_alloc);
        } else null;
        errdefer if (teacher) |t| {
            var mut_t = t;
            mut_t.deinit();
        };

        const grads = try allocator.create(m5_layer.LayerGrads);
        errdefer allocator.destroy(grads);
        grads.* = try loader.layer.makeGrads(allocator);
        errdefer grads.deinit();

        var lw_cfg = options.layerwise;
        lw_cfg.layer_index = loader.block_index;

        const params = try buildQadParams(allocator, &loader.layer, loader.exports, grads, lw_cfg);
        errdefer {
            for (params) |p| allocator.free(p.name);
            allocator.free(params);
        }

        const seq_elems = seq_len * wide_dim;
        const x_buf = try allocator.alloc(f32, seq_elems);
        errdefer allocator.free(x_buf);
        const grad_out = try allocator.alloc(f32, seq_elems);
        errdefer allocator.free(grad_out);

        return QadLayer{
            .allocator = allocator,
            .step_arena = ThreadSafeArena.init(allocator),
            .shell = self,
            .loader = loader,
            .curr_store = curr_store,
            .next_store = next_store,
            .target_store = options.target_store,
            .frozen_cache = frozen_cache,
            .overlay = options.overlay,
            .exporter = options.exporter,
            .teacher = teacher,
            .grads = grads,
            .params = params,
            .x_buf = x_buf,
            .grad_out = grad_out,
            .layerwise_cfg = lw_cfg,
            .exported = false,
        };
    }
};

pub const FrozenPrefixCache = struct {
    allocator: Allocator,
    num_sequences: usize,
    seq_len: usize,
    latent_dim: usize,
    top_k: usize,
    num_residuals: usize,
    dim: usize,
    w2_sum: f64,
    w_fac: []f32,
    ffn_in: ?[]f32 = null,
    down_out: []f32,
    route_ids: []u32,
    route_weights: []f32,
    y_star: []f32,
    c_const: []f64,

    pub fn init(
        passed_alloc: Allocator,
        layer: *const m5_layer.Layer,
        curr_store: *CalibStore,
        next_store: ?*CalibStore,
        target_store: *CalibStore,
    ) !FrozenPrefixCache {
        const c = layer.cfg;
        const n_seqs = curr_store.num_sequences;
        const seq_len = curr_store.seq_len;
        const total_tokens = n_seqs * seq_len;
        const alloc = if (total_tokens * c.dim > 1_000_000) std.heap.page_allocator else passed_alloc;

        const w_fac = try alloc.alloc(f32, c.num_residuals);
        errdefer alloc.free(w_fac);
        const w2_sum = layer.ffnWriteWeights(w_fac);

        const ffn_in: ?[]f32 = if (!layer.sharedAllPlain8())
            try alloc.alloc(f32, total_tokens * c.dim)
        else
            null;
        errdefer if (ffn_in) |fi| alloc.free(fi);
        const down_out = try alloc.alloc(f32, total_tokens * c.expert_latent_dim);
        errdefer alloc.free(down_out);
        const route_ids = try alloc.alloc(u32, total_tokens * c.top_k);
        errdefer alloc.free(route_ids);
        const route_weights = try alloc.alloc(f32, total_tokens * c.top_k);
        errdefer alloc.free(route_weights);
        const y_star = try alloc.alloc(f32, total_tokens * c.dim);
        errdefer alloc.free(y_star);
        const c_const = try alloc.alloc(f64, n_seqs);
        errdefer alloc.free(c_const);

        const seq_elems = seq_len * c.wideDim();
        const batch_size: usize = 8;
        const n_batches = (n_seqs + batch_size - 1) / batch_size;
        const cpu_n = std.Thread.getCpuCount() catch 4;
        const n_workers = if (n_seqs <= batch_size) 1 else @min(@min(@as(usize, 8), n_batches), cpu_n);

        const Worker = struct {
            allocator: Allocator,
            layer: *const m5_layer.Layer,
            curr_store: *CalibStore,
            next_store: ?*CalibStore,
            target_store: *CalibStore,
            w_fac: []const f32,
            w2_sum: f64,
            ffn_in: ?[]f32,
            down_out: []f32,
            route_ids: []u32,
            route_weights: []f32,
            y_star: []f32,
            c_const: []f64,
            n_seqs: usize,
            seq_len: usize,
            seq_elems: usize,
            batch_size: usize,
            next_start: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
            io_lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
            err_lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
            first_err: ?anyerror = null,

            fn lockFlag(flag: *std.atomic.Value(u8)) void {
                while (flag.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
                    std.atomic.spinLoopHint();
                }
            }

            fn unlockFlag(flag: *std.atomic.Value(u8)) void {
                flag.store(0, .release);
            }

            fn recordErr(st: *@This(), err: anyerror) void {
                lockFlag(&st.err_lock);
                defer unlockFlag(&st.err_lock);
                if (st.first_err == null) st.first_err = err;
            }

            fn run(st: *@This()) void {
                const lc = st.layer.cfg;
                const T = st.seq_len;
                const x_buf = st.allocator.alloc(f32, st.batch_size * st.seq_elems) catch |err| {
                    st.recordErr(err);
                    return;
                };
                defer st.allocator.free(x_buf);
                const tgt_buf = st.allocator.alloc(f32, st.batch_size * st.seq_elems) catch |err| {
                    st.recordErr(err);
                    return;
                };
                defer st.allocator.free(tgt_buf);
                const base_buf = st.allocator.alloc(f32, st.batch_size * st.seq_elems) catch |err| {
                    st.recordErr(err);
                    return;
                };
                defer st.allocator.free(base_buf);

                var worker_arena = ThreadSafeArena.init(st.allocator);
                defer worker_arena.deinit();
                const worker_alloc = worker_arena.allocator();

                while (true) {
                    const start = st.next_start.fetchAdd(st.batch_size, .monotonic);
                    if (start >= st.n_seqs) break;
                    const n = @min(st.batch_size, st.n_seqs - start);

                    {
                        lockFlag(&st.io_lock);
                        defer unlockFlag(&st.io_lock);
                        for (0..n) |bi| {
                            st.curr_store.readSeqInto(start + bi, x_buf[bi * st.seq_elems ..][0..st.seq_elems]) catch |err| {
                                st.recordErr(err);
                                return;
                            };
                            st.target_store.readSeqInto(start + bi, tgt_buf[bi * st.seq_elems ..][0..st.seq_elems]) catch |err| {
                                st.recordErr(err);
                                return;
                            };
                        }
                    }

                    const tok0 = start * T;
                    const n_tok = n * T;
                    _ = worker_arena.reset(.retain_capacity);
                    const ffn_in_slice: ?[]f32 = if (st.ffn_in) |fi|
                        fi[tok0 * lc.dim ..][0 .. n_tok * lc.dim]
                    else
                        null;
                    st.layer.forwardFrozenPrefixBatchEx(
                        worker_alloc,
                        x_buf[0 .. n * st.seq_elems],
                        n,
                        T,
                        st.down_out[tok0 * lc.expert_latent_dim ..][0 .. n_tok * lc.expert_latent_dim],
                        st.route_ids[tok0 * lc.top_k ..][0 .. n_tok * lc.top_k],
                        st.route_weights[tok0 * lc.top_k ..][0 .. n_tok * lc.top_k],
                        base_buf[0 .. n * st.seq_elems],
                        ffn_in_slice,
                    ) catch |err| {
                        st.recordErr(err);
                        return;
                    };

                    for (0..n) |bi| {
                        const s_idx = start + bi;
                        const ys_seq = st.y_star[s_idx * T * lc.dim ..][0 .. T * lc.dim];
                        st.c_const[s_idx] = m5_layer.Layer.computeCollapsedTargets(
                            base_buf[bi * st.seq_elems ..][0..st.seq_elems],
                            tgt_buf[bi * st.seq_elems ..][0..st.seq_elems],
                            st.w_fac,
                            st.w2_sum,
                            ys_seq,
                            T,
                            lc.num_residuals,
                            lc.dim,
                        );
                    }

                    if (st.next_store) |ns| {
                        lockFlag(&st.io_lock);
                        defer unlockFlag(&st.io_lock);
                        for (0..n) |bi| {
                            ns.writeSeq(start + bi, base_buf[bi * st.seq_elems ..][0..st.seq_elems]) catch |err| {
                                st.recordErr(err);
                                return;
                            };
                        }
                    }
                }
            }
        };

        var st = Worker{
            .allocator = passed_alloc,
            .layer = layer,
            .curr_store = curr_store,
            .next_store = next_store,
            .target_store = target_store,
            .w_fac = w_fac,
            .w2_sum = w2_sum,
            .ffn_in = ffn_in,
            .down_out = down_out,
            .route_ids = route_ids,
            .route_weights = route_weights,
            .y_star = y_star,
            .c_const = c_const,
            .n_seqs = n_seqs,
            .seq_len = seq_len,
            .seq_elems = seq_elems,
            .batch_size = batch_size,
        };
        if (n_workers <= 1) {
            st.run();
        } else {
            var threads: [8]std.Thread = undefined;
            var spawned: usize = 0;
            for (0..n_workers) |_| {
                threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{&st}) catch break;
                spawned += 1;
            }
            if (spawned == 0) st.run();
            for (threads[0..spawned]) |th| th.join();
        }
        if (st.first_err) |err| return err;

        return .{
            .allocator = alloc,
            .num_sequences = n_seqs,
            .seq_len = seq_len,
            .latent_dim = c.expert_latent_dim,
            .top_k = c.top_k,
            .num_residuals = c.num_residuals,
            .dim = c.dim,
            .w2_sum = w2_sum,
            .w_fac = w_fac,
            .ffn_in = ffn_in,
            .down_out = down_out,
            .route_ids = route_ids,
            .route_weights = route_weights,
            .y_star = y_star,
            .c_const = c_const,
        };
    }

    pub fn deinit(self: *FrozenPrefixCache) void {
        self.allocator.free(self.c_const);
        self.allocator.free(self.y_star);
        self.allocator.free(self.route_weights);
        self.allocator.free(self.route_ids);
        self.allocator.free(self.down_out);
        if (self.ffn_in) |fi| self.allocator.free(fi);
        self.allocator.free(self.w_fac);
        self.* = undefined;
    }

    pub fn propagateToNextStore(
        self: *const FrozenPrefixCache,
        passed_alloc: Allocator,
        layer: *const m5_layer.Layer,
        next_store: *CalibStore,
    ) !void {
        const T = self.seq_len;
        const seq_elems = T * self.num_residuals * self.dim;
        const batch_size: usize = 8;
        const n_batches = (self.num_sequences + batch_size - 1) / batch_size;
        const cpu_n = std.Thread.getCpuCount() catch 4;
        const n_workers = if (self.num_sequences <= batch_size) 1 else @min(@min(@as(usize, 8), n_batches), cpu_n);

        const Worker = struct {
            allocator: Allocator,
            fc: *const FrozenPrefixCache,
            layer: *const m5_layer.Layer,
            next_store: *CalibStore,
            seq_elems: usize,
            batch_size: usize,
            next_start: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
            io_lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
            err_lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
            first_err: ?anyerror = null,

            fn lockFlag(flag: *std.atomic.Value(u8)) void {
                while (flag.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
                    std.atomic.spinLoopHint();
                }
            }

            fn unlockFlag(flag: *std.atomic.Value(u8)) void {
                flag.store(0, .release);
            }

            fn recordErr(st: *@This(), err: anyerror) void {
                lockFlag(&st.err_lock);
                defer unlockFlag(&st.err_lock);
                if (st.first_err == null) st.first_err = err;
            }

            fn run(st: *@This()) void {
                const fc = st.fc;
                const T_l = fc.seq_len;
                const base_buf = st.allocator.alloc(f32, st.batch_size * st.seq_elems) catch |err| {
                    st.recordErr(err);
                    return;
                };
                defer st.allocator.free(base_buf);

                var arena = ThreadSafeArena.init(st.allocator);
                defer arena.deinit();
                const wa = arena.allocator();

                while (true) {
                    const start = st.next_start.fetchAdd(st.batch_size, .monotonic);
                    if (start >= fc.num_sequences) break;
                    const n = @min(st.batch_size, fc.num_sequences - start);

                    {
                        lockFlag(&st.io_lock);
                        defer unlockFlag(&st.io_lock);
                        for (0..n) |bi| {
                            st.next_store.readSeqInto(start + bi, base_buf[bi * st.seq_elems ..][0..st.seq_elems]) catch |err| {
                                st.recordErr(err);
                                return;
                            };
                        }
                    }

                    const tok0 = start * T_l;
                    const n_tok = n * T_l;
                    _ = arena.reset(.retain_capacity);
                    const ffn_in_slice: ?[]const f32 = if (fc.ffn_in) |fi|
                        fi[tok0 * fc.dim ..][0 .. n_tok * fc.dim]
                    else
                        null;
                    var rf = st.layer.forwardFfnFrozenBatch(
                        wa,
                        ffn_in_slice,
                        fc.down_out[tok0 * fc.latent_dim ..][0 .. n_tok * fc.latent_dim],
                        fc.route_ids[tok0 * fc.top_k ..][0 .. n_tok * fc.top_k],
                        fc.route_weights[tok0 * fc.top_k ..][0 .. n_tok * fc.top_k],
                        n_tok,
                        false,
                    ) catch |err| {
                        st.recordErr(err);
                        return;
                    };
                    defer rf.deinit();

                    m5_layer.Layer.applyRoutedAddToBaseStreams(
                        base_buf[0 .. n * st.seq_elems],
                        rf.out,
                        fc.w_fac,
                        n_tok,
                        fc.num_residuals,
                        fc.dim,
                    );

                    {
                        lockFlag(&st.io_lock);
                        defer unlockFlag(&st.io_lock);
                        for (0..n) |bi| {
                            st.next_store.writeSeq(start + bi, base_buf[bi * st.seq_elems ..][0..st.seq_elems]) catch |err| {
                                st.recordErr(err);
                                return;
                            };
                        }
                    }
                }
            }
        };

        var st = Worker{
            .allocator = passed_alloc,
            .fc = self,
            .layer = layer,
            .next_store = next_store,
            .seq_elems = seq_elems,
            .batch_size = batch_size,
        };
        if (n_workers <= 1) {
            st.run();
        } else {
            var threads: [8]std.Thread = undefined;
            var spawned: usize = 0;
            for (0..n_workers) |_| {
                threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{&st}) catch break;
                spawned += 1;
            }
            if (spawned == 0) st.run();
            for (threads[0..spawned]) |th| th.join();
        }
        if (st.first_err) |err| return err;
    }
};

fn readRawLinear(
    allocator: Allocator,
    rdr: *shards.SourceReader,
    base: []const u8,
    expected_rows: usize,
    expected_cols: usize,
) !m5_layer.DenseLinear {
    var w_buf: [256]u8 = undefined;
    var s_buf: [256]u8 = undefined;
    const w_name = try std.fmt.bufPrint(&w_buf, "{s}.weight", .{base});
    const s_name = try std.fmt.bufPrint(&s_buf, "{s}.weight_scale", .{base});

    const wf = rdr.getField(w_name) orelse return error.MissingTensor;
    if (wf.shape.len != 2 or wf.shape[0] != expected_rows) return error.UnexpectedTensorShape;

    if (rdr.getField(s_name)) |sf| {
        if (std.mem.eql(u8, wf.dtype, "U8") or std.mem.eql(u8, wf.dtype, "I8")) {
            if (wf.shape[1] * 2 != expected_cols) return error.UnexpectedTensorShape;
            const w_bytes = try rdr.readField(allocator, wf);
            defer allocator.free(w_bytes);
            const s_bytes = try rdr.readField(allocator, sf);
            defer allocator.free(s_bytes);
            const out = try allocator.alloc(f32, expected_rows * expected_cols);
            errdefer allocator.free(out);
            try mx_decode.decodeMxfp4(out, w_bytes, s_bytes, wf.shape, sf.shape);
            return m5_layer.DenseLinear.initRaw(allocator, expected_rows, expected_cols, out);
        }
    }

    if (wf.shape[1] != expected_cols) return error.UnexpectedTensorShape;
    const data = try readDenseF32(allocator, rdr, w_name, expected_rows * expected_cols);
    return m5_layer.DenseLinear.initRaw(allocator, expected_rows, expected_cols, data);
}

pub const TeacherSource = struct {
    allocator: Allocator,
    io: std.Io,
    cfg: *const cfg_mod.Config,
    quant: QuantMeta,
    reader: shards.SourceReader,
    embed_weight: []f32,

    pub fn init(
        allocator: Allocator,
        io: std.Io,
        teacher_dir: []const u8,
        cfg: *const cfg_mod.Config,
        quant: QuantMeta,
    ) !TeacherSource {
        if (teacher_dir.len == 0) return error.InvalidTeacherDirectory;
        var reader = try shards.SourceReader.open(allocator, io, teacher_dir, .{});
        errdefer reader.deinit();

        const embed_weight = try readEmbedWeightF32(allocator, &reader, cfg.vocab_size, cfg.dim);
        errdefer allocator.free(embed_weight);

        return .{
            .allocator = allocator,
            .io = io,
            .cfg = cfg,
            .quant = quant,
            .reader = reader,
            .embed_weight = embed_weight,
        };
    }

    pub fn deinit(self: *TeacherSource) void {
        self.allocator.free(self.embed_weight);
        self.reader.deinit();
        self.* = undefined;
    }

    pub fn contentFingerprint(self: *const TeacherSource) !u64 {
        return hashDirSourceContent(self.allocator, self.io, null, &self.reader);
    }

    pub fn populateInitialStreams(
        self: *const TeacherSource,
        allocator: Allocator,
        token_ids: []const u32,
        seq_len: usize,
        store: *CalibStore,
    ) !void {
        try populateInitialStreamsWithEmbed(allocator, self.embed_weight, self.cfg, token_ids, seq_len, store);
    }

    pub fn loadTeacherLayer(
        self: *TeacherSource,
        allocator: Allocator,
        block_index: usize,
    ) !m5_layer.TeacherLayer {
        if (block_index >= self.cfg.blocks.len) return error.LayerIndexOutOfRange;
        const blk = self.cfg.blocks[block_index];
        const L = blk.src_layer_index;

        var lc = makeLayerConfig(self.cfg, self.quant, block_index);
        if (blk.ffn_kind == .shortcut_moe) {
            var nb: [128]u8 = undefined;
            const sw1_w = try std.fmt.bufPrint(&nb, "layers.{d}.shared_experts.w1.weight", .{L});
            if (self.reader.getField(sw1_w)) |f| {
                if (f.shape.len == 2 and f.shape[0] > 0) lc.shared_hidden_dim = f.shape[0];
            }
        }
        try lc.validate();

        var teacher = m5_layer.TeacherLayer{ .allocator = allocator, .cfg = lc };
        errdefer teacher.deinit();

        const rdr = &self.reader;
        var nbuf: [256]u8 = undefined;

        if (blk.attn_kind != .none) {
            teacher.attn_norm_w = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_norm.weight", .{L}), lc.dim);
            teacher.attn_read_logit = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_connection.reader.read_logit", .{L}), lc.num_residuals);
            teacher.attn_write_logit = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_connection.writer.write_logit", .{L}), lc.num_residuals);
            teacher.attn_retention_logit = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention_connection.writer.discount.retention_logit", .{L}), lc.num_residuals);
        }
        switch (blk.attn_kind) {
            .gdp => {
                teacher.gdp_wq = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wq", .{L}), lc.gdpQDim(), lc.dim);
                teacher.gdp_wk = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wk", .{L}), lc.gdpKDim(), lc.dim);
                teacher.gdp_wv = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wv", .{L}), lc.gdpVDim(), lc.dim);
                teacher.gdp_wo_gate = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo_gate", .{L}), lc.gdpVoDim(), lc.dim);
                teacher.gdp_wo = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo", .{L}), lc.dim, lc.gdpVoDim());

                teacher.gdp_w_decay = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.w_decay.weight", .{L}), lc.gdp_n_v_heads * lc.dim);
                teacher.gdp_w_beta = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.w_beta.weight", .{L}), lc.gdp_n_v_heads * lc.gdp_num_householder * lc.dim);
                teacher.gdp_q_conv1d = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.q_conv1d.weight", .{L}), lc.gdpQDim() * lc.gdp_conv_k);
                teacher.gdp_k_conv1d = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.k_conv1d.weight", .{L}), lc.gdpKDim() * lc.gdp_conv_k);
                teacher.gdp_v_conv1d = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.v_conv1d.weight", .{L}), lc.gdpVDim() * lc.gdp_conv_k);
                teacher.gdp_a_log = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.decay.A_log", .{L}), lc.gdp_n_v_heads);
                teacher.gdp_dt_bias = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.decay.dt_bias", .{L}), lc.gdp_n_v_heads);
                teacher.gdp_o_norm_w = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.o_norm.weight", .{L}), lc.gdpVoDim());
            },
            .dsa => {
                teacher.dsa_wq = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wq", .{L}), lc.dsaQDim(), lc.dim);
                teacher.dsa_wk = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wk", .{L}), lc.dsaKvDim(), lc.dim);
                teacher.dsa_wv = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wv", .{L}), lc.dsaKvDim(), lc.dim);
                teacher.dsa_wo = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo", .{L}), lc.dim, lc.dsaQDim());
                teacher.dsa_idx_wq_b = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.wq_b", .{L}), lc.dsaIdxQDim(), lc.dim);
                teacher.dsa_idx_wk = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.wk", .{L}), lc.dsa_idx_head_dim, lc.dim);

                teacher.dsa_idx_weights_proj = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.weights_proj.weight", .{L}), lc.dsa_idx_n_heads * lc.dim);
                teacher.dsa_idx_q_input_norm_w = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.q_input_norm.weight", .{L}), lc.dim);
                teacher.dsa_idx_q_input_norm_b = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.q_input_norm.bias", .{L}), lc.dim);
                teacher.dsa_idx_k_norm_w = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.k_norm.weight", .{L}), lc.dsa_idx_head_dim);
                teacher.dsa_idx_k_norm_b = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.k_norm.bias", .{L}), lc.dsa_idx_head_dim);
            },
            .none => {},
        }

        if (blk.ffn_kind != .none) {
            teacher.ffn_norm_w = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_norm.weight", .{L}), lc.dim);
            teacher.ffn_read_logit = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_connection.reader.read_logit", .{L}), lc.num_residuals);
            teacher.ffn_write_logit = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_connection.writer.write_logit", .{L}), lc.num_residuals);
            teacher.ffn_retention_logit = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn_connection.writer.discount.retention_logit", .{L}), lc.num_residuals);
        }
        switch (blk.ffn_kind) {
            .dense => {
                teacher.dense_w1 = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.ffn.w1", .{L}), lc.hidden_dim, lc.dim);
                teacher.dense_w2 = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.ffn.w2", .{L}), lc.dim, lc.hidden_dim);
            },
            .shortcut_moe => {
                teacher.shortcut_pre_norm_w = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.shortcut_moe_pre_norm.weight", .{L}), lc.dim);
                teacher.shortcut_read_logit = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.shortcut_moe_reader.read_logit", .{L}), lc.num_residuals);
                teacher.router_gate_w = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.gate.weight", .{L}), lc.num_experts * lc.dim);
                teacher.router_biases = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.router_biases", .{L}), lc.num_experts);
                teacher.routed_expert_norm_w = try readDenseF32(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_norm.weight", .{L}), lc.expert_latent_dim);

                teacher.routed_down_proj = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_down_proj", .{L}), lc.expert_latent_dim, lc.dim);
                teacher.routed_up_proj = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_up_proj", .{L}), lc.dim, lc.expert_latent_dim);
                teacher.shared_w1 = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.shared_experts.w1", .{L}), lc.shared_hidden_dim, lc.dim);
                teacher.shared_w2 = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.shared_experts.w2", .{L}), lc.dim, lc.shared_hidden_dim);

                teacher.experts_w1 = try allocator.alloc(m5_layer.DenseLinear, lc.num_experts);
                teacher.experts_w2 = try allocator.alloc(m5_layer.DenseLinear, lc.num_experts);
                var e1_b: usize = 0;
                var e2_b: usize = 0;
                errdefer {
                    for (teacher.experts_w1[0..e1_b]) |*m| m.deinit();
                    for (teacher.experts_w2[0..e2_b]) |*m| m.deinit();
                }
                for (0..lc.num_experts) |e| {
                    teacher.experts_w1[e] = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.experts.{d}.w1", .{ L, e }), lc.expert_hidden_dim, lc.expert_latent_dim);
                    e1_b += 1;
                    teacher.experts_w2[e] = try readRawLinear(allocator, rdr, try std.fmt.bufPrint(&nbuf, "layers.{d}.experts.{d}.w2", .{ L, e }), lc.expert_latent_dim, lc.expert_hidden_dim);
                    e2_b += 1;
                }
            },
            .none => {},
        }

        teacher.cacheWeightsOnGpu();
        return teacher;
    }

    pub fn propagateTeacherBlock(
        allocator: Allocator,
        teacher: *const m5_layer.TeacherLayer,
        src_store: *CalibStore,
        dst_store: *CalibStore,
    ) !void {
        const Call = struct {
            fn fwd(t: *const m5_layer.TeacherLayer, a: Allocator, buf: []const f32, n: usize, sl: usize) anyerror![]f32 {
                return t.forwardBatch(a, buf, n, sl);
            }
        };
        try ModelShell.propagateStoreBatched(allocator, teacher.cfg.wideDim(), src_store, dst_store, teacher, Call.fwd);
    }
};

pub const QadLayerOptions = struct {
    layerwise: layerwise.Config = .{},
    overlay: ?*QadOverlay = null,
    exporter: ?*CheckpointExporter = null,
    target_store: ?*CalibStore = null,
};

fn hasCb3Export(exports: []const ExportEntry, idx_hint: *usize, base: []const u8) bool {
    if (idx_hint.* < exports.len and std.mem.eql(u8, exports[idx_hint.*].base, base)) {
        const res = exports[idx_hint.*].has_cb3;
        idx_hint.* += 1;
        return res;
    }
    for (exports, 0..) |ex, i| {
        if (std.mem.eql(u8, ex.base, base)) {
            idx_hint.* = i + 1;
            return ex.has_cb3;
        }
    }
    return false;
}

fn buildQadParams(
    allocator: Allocator,
    layer: *m5_layer.Layer,
    exports: []const ExportEntry,
    grads: *m5_layer.LayerGrads,
    lw_cfg: layerwise.Config,
) ![]layerwise.Param {
    var list = std.ArrayList(layerwise.Param).empty;
    errdefer {
        for (list.items) |p| allocator.free(p.name);
        list.deinit(allocator);
    }
    var ex_hint: usize = 0;
    const block_scale_lr = lw_cfg.resolvedLrs().scale;

    const appendQm = struct {
        fn call(
            alloc: Allocator,
            out: *std.ArrayList(layerwise.Param),
            exp_list: []const ExportEntry,
            hint: *usize,
            prefix: []const u8,
            qm: *qad.QadLinear,
            gbuf: *m5_layer.LinearGradBuf,
            blk_lr: f32,
            cap_high_codec: bool,
        ) !void {
            const allow_cb3 = hasCb3Export(exp_list, hint, prefix);
            if (qm.isAllPlain8()) return;
            const scale_lr_override: ?f32 = if (cap_high_codec) blk: {
                const qm_bpw = try LayerLoader.qadLinearCodeBpw(qm);
                const codec_lr: f32 = @floatCast(qad.defaultQadLrV6(qm_bpw));
                break :blk if (codec_lr < blk_lr) codec_lr else null;
            } else null;
            try out.append(alloc, .{
                .group = .scale,
                .data = qm.scale_mult,
                .grad = gbuf.scale_mult,
                .name = try std.fmt.allocPrint(alloc, "{s}.scale_mult", .{prefix}),
                .lr_override = scale_lr_override,
                .min_value = qad.QAD_SCALE_MIN,
                .max_value = qad.QAD_SCALE_MAX,
            });
            if (allow_cb3 and qm.idx6_u8 != null and qm.cb3_a_pos != null and qm.cb3_b_pos != null and
                qm.a_lo != null and qm.a_hi != null and qm.b_lo != null and qm.b_hi != null)
            {
                try out.append(alloc, .{
                    .group = .lut,
                    .data = qm.cb3_a_pos.?[0..],
                    .grad = gbuf.cb3_a_pos[0..],
                    .name = try std.fmt.allocPrint(alloc, "{s}.cb3_a_pos", .{prefix}),
                    .min_values = qm.a_lo.?[0..],
                    .max_values = qm.a_hi.?[0..],
                });
                try out.append(alloc, .{
                    .group = .lut,
                    .data = qm.cb3_b_pos.?[0..],
                    .grad = gbuf.cb3_b_pos[0..],
                    .name = try std.fmt.allocPrint(alloc, "{s}.cb3_b_pos", .{prefix}),
                    .min_values = qm.b_lo.?[0..],
                    .max_values = qm.b_hi.?[0..],
                });
            }
        }
    };

    var nbuf: [128]u8 = undefined;
    const L = layer.cfg.src_layer_index;
    switch (layer.cfg.attn_kind) {
        .gdp => {
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wq", .{L}), &layer.gdp_wq.?, &grads.gdp_wq.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wk", .{L}), &layer.gdp_wk.?, &grads.gdp_wk.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wv", .{L}), &layer.gdp_wv.?, &grads.gdp_wv.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo_gate", .{L}), &layer.gdp_wo_gate.?, &grads.gdp_wo_gate.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo", .{L}), &layer.gdp_wo.?, &grads.gdp_wo.?, block_scale_lr, true);
        },
        .dsa => {
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wq", .{L}), &layer.dsa_wq.?, &grads.dsa_wq.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wk", .{L}), &layer.dsa_wk.?, &grads.dsa_wk.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wv", .{L}), &layer.dsa_wv.?, &grads.dsa_wv.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.wo", .{L}), &layer.dsa_wo.?, &grads.dsa_wo.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.wq_b", .{L}), &layer.dsa_idx_wq_b.?, &grads.dsa_idx_wq_b.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.attention.indexer.wk", .{L}), &layer.dsa_idx_wk.?, &grads.dsa_idx_wk.?, block_scale_lr, true);
        },
        .none => {},
    }
    switch (layer.cfg.ffn_kind) {
        .dense => {
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.ffn.w1", .{L}), &layer.dense_w1.?, &grads.dense_w1.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.ffn.ffn.w2", .{L}), &layer.dense_w2.?, &grads.dense_w2.?, block_scale_lr, true);
        },
        .shortcut_moe => {
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_down_proj", .{L}), &layer.routed_down_proj.?, &grads.routed_down.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.routed_expert_up_proj", .{L}), &layer.routed_up_proj.?, &grads.routed_up.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.shared_experts.w1", .{L}), &layer.shared_w1.?, &grads.shared_w1.?, block_scale_lr, true);
            try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.shared_experts.w2", .{L}), &layer.shared_w2.?, &grads.shared_w2.?, block_scale_lr, true);
            for (0..layer.experts_w1.len) |e| {
                try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.experts.{d}.w1", .{ L, e }), &layer.experts_w1[e], &grads.experts[e].w1, block_scale_lr, false);
                try appendQm.call(allocator, &list, exports, &ex_hint, try std.fmt.bufPrint(&nbuf, "layers.{d}.experts.{d}.w2", .{ L, e }), &layer.experts_w2[e], &grads.experts[e].w2, block_scale_lr, false);
            }
        },
        .none => {},
    }
    return try list.toOwnedSlice(allocator);
}

const ThreadSafeArena = struct {
    inner: std.heap.ArenaAllocator,
    lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),

    fn init(child: Allocator) ThreadSafeArena {
        return .{ .inner = std.heap.ArenaAllocator.init(child) };
    }

    fn deinit(self: *ThreadSafeArena) void {
        self.inner.deinit();
    }

    fn acquire(self: *ThreadSafeArena) void {
        while (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn release(self: *ThreadSafeArena) void {
        self.lock.store(0, .release);
    }

    fn reset(self: *ThreadSafeArena, mode: std.heap.ArenaAllocator.ResetMode) bool {
        self.acquire();
        defer self.release();
        return self.inner.reset(mode);
    }

    fn allocator(self: *ThreadSafeArena) Allocator {
        return .{
            .ptr = self,
            .vtable = &.{
                .alloc = allocFn,
                .resize = resizeFn,
                .remap = remapFn,
                .free = freeFn,
            },
        };
    }

    fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *ThreadSafeArena = @ptrCast(@alignCast(ctx));
        self.acquire();
        defer self.release();
        return self.inner.allocator().rawAlloc(len, alignment, ret_addr);
    }

    fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        const self: *ThreadSafeArena = @ptrCast(@alignCast(ctx));
        self.acquire();
        defer self.release();
        return self.inner.allocator().rawResize(memory, alignment, new_len, ret_addr);
    }

    fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        const self: *ThreadSafeArena = @ptrCast(@alignCast(ctx));
        self.acquire();
        defer self.release();
        return self.inner.allocator().rawRemap(memory, alignment, new_len, ret_addr);
    }

    fn freeFn(_: *anyopaque, _: []u8, _: std.mem.Alignment, _: usize) void {}
};

pub const QadLayer = struct {
    allocator: Allocator,
    step_arena: ThreadSafeArena,
    shell: *ModelShell,
    loader: *LayerLoader,
    curr_store: *CalibStore,
    next_store: ?*CalibStore,
    target_store: ?*CalibStore = null,
    frozen_cache: ?FrozenPrefixCache = null,
    overlay: ?*QadOverlay,
    exporter: ?*CheckpointExporter,
    teacher: ?m5_layer.TeacherLayer = null,
    grads: *m5_layer.LayerGrads,
    params: []layerwise.Param,
    x_buf: []f32,
    grad_out: []f32,
    layerwise_cfg: layerwise.Config,
    exported: bool,
    eval_ns: i128 = 0,
    train_ns: i128 = 0,
    prop_ns: i128 = 0,

    pub fn deinit(self: *QadLayer) void {
        self.step_arena.deinit();
        self.allocator.free(self.grad_out);
        self.allocator.free(self.x_buf);
        for (self.params) |p| self.allocator.free(p.name);
        self.allocator.free(self.params);
        self.grads.deinit();
        self.allocator.destroy(self.grads);
        if (self.frozen_cache) |*fc| fc.deinit();
        if (self.teacher) |*t| t.deinit();
        self.* = undefined;
    }

    fn hookMicrobatch(ctx_raw: ?*anyopaque, _: usize, _: usize, seqs: []const usize, loss_scale: f32) anyerror!f32 {
        const self: *QadLayer = @ptrCast(@alignCast(ctx_raw.?));
        if (seqs.len == 0) return 0.0;
        const t0 = std.Io.Timestamp.now(self.shell.io, .awake).nanoseconds;
        defer self.train_ns += std.Io.Timestamp.now(self.shell.io, .awake).nanoseconds - t0;
        _ = self.step_arena.reset(.retain_capacity);
        const step_alloc = self.step_arena.allocator();
        const T = self.curr_store.seq_len;
        const batch_scale = loss_scale * @as(f32, @floatFromInt(seqs.len));

        if (self.frozen_cache) |*fc| {
            const lat_tok = T * fc.latent_dim;
            const rk_tok = T * fc.top_k;
            const dim_tok = T * fc.dim;
            const batch_ffn_in: ?[]f32 = if (fc.ffn_in != null)
                try step_alloc.alloc(f32, seqs.len * dim_tok)
            else
                null;
            const batch_down = try step_alloc.alloc(f32, seqs.len * lat_tok);
            const batch_rids = try step_alloc.alloc(u32, seqs.len * rk_tok);
            const batch_rwts = try step_alloc.alloc(f32, seqs.len * rk_tok);
            const batch_ystar = try step_alloc.alloc(f32, seqs.len * dim_tok);
            var c_sum: f64 = 0.0;
            for (seqs, 0..) |seq_idx, bi| {
                if (batch_ffn_in) |bfi| {
                    @memcpy(bfi[bi * dim_tok ..][0..dim_tok], fc.ffn_in.?[seq_idx * dim_tok ..][0..dim_tok]);
                }
                @memcpy(batch_down[bi * lat_tok ..][0..lat_tok], fc.down_out[seq_idx * lat_tok ..][0..lat_tok]);
                @memcpy(batch_rids[bi * rk_tok ..][0..rk_tok], fc.route_ids[seq_idx * rk_tok ..][0..rk_tok]);
                @memcpy(batch_rwts[bi * rk_tok ..][0..rk_tok], fc.route_weights[seq_idx * rk_tok ..][0..rk_tok]);
                @memcpy(batch_ystar[bi * dim_tok ..][0..dim_tok], fc.y_star[seq_idx * dim_tok ..][0..dim_tok]);
                c_sum += fc.c_const[seq_idx];
            }
            const c_mean = c_sum / @as(f64, @floatFromInt(seqs.len));
            const mse = try self.loader.layer.lossAndBackwardFfnFrozenBatch(
                step_alloc,
                batch_ffn_in,
                batch_down,
                batch_rids,
                batch_rwts,
                batch_ystar,
                c_mean,
                fc.w2_sum,
                seqs.len,
                T,
                batch_scale,
                self.grads,
            );
            return mse * batch_scale;
        }

        const seq_elems = self.x_buf.len;
        const batch_buf = try step_alloc.alloc(f32, seqs.len * seq_elems);
        for (seqs, 0..) |seq_idx, bi| {
            try self.curr_store.readSeqInto(seq_idx, batch_buf[bi * seq_elems ..][0..seq_elems]);
        }
        const tgt: []const f32 = if (self.target_store) |ts| blk: {
            const tgt_buf = try step_alloc.alloc(f32, seqs.len * seq_elems);
            for (seqs, 0..) |seq_idx, bi| {
                try ts.readSeqInto(seq_idx, tgt_buf[bi * seq_elems ..][0..seq_elems]);
            }
            break :blk tgt_buf;
        } else try self.teacher.?.forwardBatch(step_alloc, batch_buf, seqs.len, T);
        const mse = try self.loader.layer.lossAndBackwardBatch(
            step_alloc,
            batch_buf,
            tgt,
            seqs.len,
            T,
            batch_scale,
            self.grads,
        );
        return mse * batch_scale;
    }

    fn hookEvalVal(ctx_raw: ?*anyopaque, seq_idx: usize) anyerror!f32 {
        const self: *QadLayer = @ptrCast(@alignCast(ctx_raw.?));
        const t0 = std.Io.Timestamp.now(self.shell.io, .awake).nanoseconds;
        defer self.eval_ns += std.Io.Timestamp.now(self.shell.io, .awake).nanoseconds - t0;
        _ = self.step_arena.reset(.retain_capacity);
        const step_alloc = self.step_arena.allocator();
        const T = self.curr_store.seq_len;
        if (self.frozen_cache) |*fc| {
            const lat_tok = T * fc.latent_dim;
            const rk_tok = T * fc.top_k;
            const dim_tok = T * fc.dim;
            const ffn_slice: ?[]const f32 = if (fc.ffn_in) |fi|
                fi[seq_idx * dim_tok ..][0..dim_tok]
            else
                null;
            return self.loader.layer.evalMseFfnFrozenSeq(
                step_alloc,
                ffn_slice,
                fc.down_out[seq_idx * lat_tok ..][0..lat_tok],
                fc.route_ids[seq_idx * rk_tok ..][0..rk_tok],
                fc.route_weights[seq_idx * rk_tok ..][0..rk_tok],
                fc.y_star[seq_idx * dim_tok ..][0..dim_tok],
                fc.c_const[seq_idx],
                fc.w2_sum,
                T,
            );
        }
        try self.curr_store.readSeqInto(seq_idx, self.x_buf);
        const tgt: []const f32 = if (self.target_store) |ts| blk: {
            const tgt_buf = try step_alloc.alloc(f32, self.x_buf.len);
            try ts.readSeqInto(seq_idx, tgt_buf);
            break :blk tgt_buf;
        } else try self.teacher.?.forward(step_alloc, self.x_buf, T);
        const pred = try self.loader.layer.forwardNoGrad(step_alloc, self.x_buf, T);
        return qad.mseLoss(pred, tgt);
    }

    fn hookClamp(ctx_raw: ?*anyopaque) void {
        const self: *QadLayer = @ptrCast(@alignCast(ctx_raw.?));
        self.loader.layer.clampParams();
    }

    fn hookExport(ctx_raw: ?*anyopaque, _: *const layerwise.LayerReport) anyerror!void {
        const self: *QadLayer = @ptrCast(@alignCast(ctx_raw.?));
        if (self.overlay) |ov| {
            if (self.exporter) |exp| {
                try self.loader.commitPatch(self.shell, ov, exp);
                self.exported = true;
            }
        }
    }

    fn hookPropagate(ctx_raw: ?*anyopaque, _: *const layerwise.LayerReport) anyerror!void {
        const self: *QadLayer = @ptrCast(@alignCast(ctx_raw.?));
        if (self.next_store) |ns| {
            const t0 = std.Io.Timestamp.now(self.shell.io, .awake).nanoseconds;
            defer self.prop_ns += std.Io.Timestamp.now(self.shell.io, .awake).nanoseconds - t0;
            if (self.frozen_cache) |*fc| {
                try fc.propagateToNextStore(self.allocator, &self.loader.layer, ns);
            } else {
                try self.shell.propagateBlock(self.allocator, self.loader, self.curr_store, ns);
            }
        }
    }

    pub fn run(self: *QadLayer) !layerwise.LayerReport {
        var cfg = self.layerwise_cfg;
        if (self.params.len == 0) cfg.steps = 0;
        return layerwise.runLayer(
            self.allocator,
            cfg,
            self.params,
            self.curr_store.num_sequences,
            .{
                .ctx = self,
                .microbatch = hookMicrobatch,
                .eval_mse = hookEvalVal,
                .clamp = hookClamp,
                .export_layer = if (self.overlay != null and self.exporter != null) hookExport else null,
                .propagate = if (self.next_store != null) hookPropagate else null,
            },
        );
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn writeSyntheticQadTensor(
    alloc: Allocator,
    rng: std.Random,
    fields: *std.ArrayList(safetensors_write.Field),
    base: []const u8,
    rows: usize,
    cols: usize,
    cid: u8,
) !void {
    const spec = try hi2_v6.codeSpec(cid);
    const n_rt = rows / hi2_v6.TILE_H_V6;
    const n_kt = cols / hi2_v6.TILE_W_V6;
    const n_tiles = n_rt * n_kt;
    const n_words = n_tiles * spec.n_words;

    const codes = try alloc.alloc(i32, n_words);
    for (codes) |*c| {
        if (cid == hi2_v6.PLAIN8_CODE_ID) {
            var bs: [4]u8 = undefined;
            for (&bs) |*b| {
                const v: i8 = @intCast(rng.intRangeAtMost(i32, -64, 64));
                b.* = @bitCast(v);
            }
            c.* = @bitCast(std.mem.readInt(u32, &bs, .little));
        } else {
            c.* = @bitCast(rng.int(u32));
        }
    }
    const rs = try alloc.alloc(f32, rows);
    for (rs) |*v| v.* = 0.02 + 0.02 * rng.float(f32);
    const tid = try alloc.alloc(u8, n_rt);
    @memset(tid, cid);

    const s_codes = try alloc.dupe(usize, &.{n_words});
    const s_rs = try alloc.dupe(usize, &.{rows});
    const s_tid = try alloc.dupe(usize, &.{n_rt});

    try fields.append(alloc, .{
        .name = try std.fmt.allocPrint(alloc, "{s}{s}", .{ base, SUF_CODES }),
        .dtype = "I32",
        .shape = s_codes,
        .data = std.mem.sliceAsBytes(codes),
    });
    try fields.append(alloc, .{
        .name = try std.fmt.allocPrint(alloc, "{s}{s}", .{ base, SUF_ROW_SCALE }),
        .dtype = "F32",
        .shape = s_rs,
        .data = std.mem.sliceAsBytes(rs),
    });
    try fields.append(alloc, .{
        .name = try std.fmt.allocPrint(alloc, "{s}{s}", .{ base, SUF_TILE_ID }),
        .dtype = "U8",
        .shape = s_tid,
        .data = tid,
    });
    if (spec.fam == hi2_v6.FAM_U24_P3SUM) {
        const cb_a = try alloc.alloc(i8, 8);
        const cb_b = try alloc.alloc(i8, 8);
        @memcpy(cb_a, &hi2_v6.DEFAULT_CB3_A);
        @memcpy(cb_b, &hi2_v6.DEFAULT_CB3_B);
        const s_cb = try alloc.dupe(usize, &.{8});
        try fields.append(alloc, .{
            .name = try std.fmt.allocPrint(alloc, "{s}{s}", .{ base, SUF_CB3_A }),
            .dtype = "I8",
            .shape = s_cb,
            .data = std.mem.sliceAsBytes(cb_a),
        });
        try fields.append(alloc, .{
            .name = try std.fmt.allocPrint(alloc, "{s}{s}", .{ base, SUF_CB3_B }),
            .dtype = "I8",
            .shape = s_cb,
            .data = std.mem.sliceAsBytes(cb_b),
        });
    }
}

fn addF32Field(
    alloc: Allocator,
    fields: *std.ArrayList(safetensors_write.Field),
    name: []const u8,
    shape: []const usize,
    val: f32,
) !void {
    var n: usize = 1;
    for (shape) |d| n *= d;
    const buf = try alloc.alloc(f32, n);
    @memset(buf, val);
    try fields.append(alloc, .{
        .name = try alloc.dupe(u8, name),
        .dtype = "F32",
        .shape = try alloc.dupe(usize, shape),
        .data = std.mem.sliceAsBytes(buf),
    });
}

test "qad_mistral5_model loads synthetic 4-block HI2 v6.2 checkpoint, runs streaming QAD and forwardLogits" {
    const alloc = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const ckpt_dir = try std.fs.path.join(alloc, &.{ root, "ckpt" });
    defer alloc.free(ckpt_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "qad_out" });
    defer alloc.free(out_dir);
    try std.Io.Dir.cwd().createDirPath(io, ckpt_dir);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const aa = arena.allocator();

    // 4 populated blocks from pattern "M-*EME" (6 pattern indices -> 4 blocks at 0, 1, 2, 4)
    const cfg_json =
        \\{
        \\  "dim": 128,
        \\  "n_layers": 6,
        \\  "head_dim": 64,
        \\  "hidden_dim": 128,
        \\  "n_heads": 2,
        \\  "n_kv_heads": 1,
        \\  "vocab_size": 32,
        \\  "hybrid_layer_pattern": "M-*EME",
        \\  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "dsa": {"topk": 4, "n_heads": 2, "head_dim": 64, "norm_eps": 1e-6},
        \\  "moe": {"num_experts": 4, "num_experts_per_tok": 2, "routed_scale": 3.16, "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 128},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "quantization_config": {"quant_method": "hi2", "format_version": "6.2", "rot_in": 128, "rot_out": 1, "outer_svh": true, "qad": false}
        \\}
    ;
    const cfg_path = try std.fs.path.join(aa, &.{ ckpt_dir, "config.json" });
    try writeBytesFile(io, cfg_path, cfg_json);

    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rng = prng.random();
    var fields = std.ArrayList(safetensors_write.Field).empty;

    try addF32Field(aa, &fields, "tok_embeddings.weight", &.{ 32, 128 }, 0.05);
    try addF32Field(aa, &fields, "output.weight", &.{ 32, 128 }, 0.03);
    try addF32Field(aa, &fields, "norm.weight", &.{128}, 1.0);
    try addF32Field(aa, &fields, "wide_residual_readout.read_logit", &.{3}, 0.0);

    var cfg = try cfg_mod.parse(alloc, cfg_json);
    defer cfg.deinit();
    for (cfg.blocks) |b| {
        const L = b.src_layer_index;
        if (b.attn_kind != .none) {
            try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention_norm.weight", .{L}), &.{128}, 1.0);
            try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention_connection.reader.read_logit", .{L}), &.{3}, 0.0);
            try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention_connection.writer.write_logit", .{L}), &.{3}, 0.0);
            try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention_connection.writer.discount.retention_logit", .{L}), &.{3}, 2.0);
        }
        switch (b.attn_kind) {
            .gdp => {
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.wq", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.wk", .{L}), 384, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.wv", .{L}), 384, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.wo_gate", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.wo", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.w_decay.weight", .{L}), &.{ 2, 128 }, 0.02);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.w_beta.weight", .{L}), &.{ 6, 128 }, 0.02);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.q_conv1d.weight", .{L}), &.{ 128, 4 }, 0.1);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.k_conv1d.weight", .{L}), &.{ 384, 4 }, 0.1);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.v_conv1d.weight", .{L}), &.{ 384, 4 }, 0.1);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.decay.A_log", .{L}), &.{2}, -0.5);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.decay.dt_bias", .{L}), &.{2}, 0.1);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.o_norm.weight", .{L}), &.{128}, 1.0);
            },
            .dsa => {
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.wq", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.wk", .{L}), 64, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.wv", .{L}), 64, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.wo", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.indexer.wq_b", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.indexer.wk", .{L}), 64, 128, m5_layer.CID_PLAIN8);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.indexer.weights_proj.weight", .{L}), &.{ 2, 128 }, 0.05);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.indexer.q_input_norm.weight", .{L}), &.{128}, 1.0);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.indexer.q_input_norm.bias", .{L}), &.{128}, 0.0);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.indexer.k_norm.weight", .{L}), &.{64}, 1.0);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.attention.indexer.k_norm.bias", .{L}), &.{64}, 0.0);
            },
            .none => {},
        }
        if (b.ffn_kind != .none) {
            try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.ffn_norm.weight", .{L}), &.{128}, 1.0);
            try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.ffn_connection.reader.read_logit", .{L}), &.{3}, 0.0);
            try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.ffn_connection.writer.write_logit", .{L}), &.{3}, 0.0);
            try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.ffn_connection.writer.discount.retention_logit", .{L}), &.{3}, 2.0);
        }
        switch (b.ffn_kind) {
            .dense => {
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.ffn.ffn.w1", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.ffn.ffn.w2", .{L}), 128, 128, m5_layer.CID_PLAIN8);
            },
            .shortcut_moe => {
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.shortcut_moe_pre_norm.weight", .{L}), &.{128}, 1.0);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.shortcut_moe_reader.read_logit", .{L}), &.{3}, 0.0);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.gate.weight", .{L}), &.{ 4, 128 }, 0.03);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.router_biases", .{L}), &.{4}, 0.0);
                try addF32Field(aa, &fields, try std.fmt.allocPrint(aa, "layers.{d}.routed_expert_norm.weight", .{L}), &.{128}, 1.0);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.routed_expert_down_proj", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.routed_expert_up_proj", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.shared_experts.w1", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.shared_experts.w2", .{L}), 128, 128, m5_layer.CID_PLAIN8);
                for (0..4) |e| {
                    try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.experts.{d}.w1", .{ L, e }), 128, 128, m5_layer.CID_EXPERT_P3SUM);
                    try writeSyntheticQadTensor(aa, rng, &fields, try std.fmt.allocPrint(aa, "layers.{d}.experts.{d}.w2", .{ L, e }), 128, 128, m5_layer.CID_EXPERT_P3SUM);
                }
            },
            .none => {},
        }
    }

    var plan = try shards.writeShards(alloc, io, ckpt_dir, fields.items, 64 * 1024 * 1024);
    defer plan.deinit();

    var shell = try ModelShell.init(alloc, io, ckpt_dir, .{});
    defer shell.deinit();
    try testing.expectEqual(@as(usize, 4), shell.blockCount());

    const scratch_a = try std.fs.path.join(alloc, &.{ root, "calib_a.bf16" });
    defer alloc.free(scratch_a);
    const scratch_b = try std.fs.path.join(alloc, &.{ root, "calib_b.bf16" });
    defer alloc.free(scratch_b);

    const n_seqs: usize = 5;
    const seq_len: usize = 4;
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };

    var store_a = try CalibStore.initFile(alloc, io, scratch_a, n_seqs, seq_len, shell.wideDim(), .bf16);
    defer store_a.deinit();
    var store_b = try CalibStore.initFile(alloc, io, scratch_b, n_seqs, seq_len, shell.wideDim(), .bf16);
    defer store_b.deinit();
    try shell.populateInitialStreams(alloc, &tokens, seq_len, &store_a);

    var overlay = QadOverlay.init(alloc);
    defer overlay.deinit();
    var exporter = try CheckpointExporter.begin(alloc, io, &shell, out_dir);
    defer exporter.deinit();

    var curr_ptr: *CalibStore = &store_a;
    var next_ptr: *CalibStore = &store_b;
    var expected_exports: usize = 0;

    for (0..shell.blockCount()) |bi| {
        var loader = try LayerLoader.load(&shell, bi, &overlay);
        defer loader.deinit();
        expected_exports += loader.exportEntryCount();

        const next_opt: ?*CalibStore = if (bi + 1 < shell.blockCount()) next_ptr else null;
        var ql = try shell.qadLayerStreaming(alloc, &loader, curr_ptr, next_opt, .{
            .layerwise = .{ .steps = 2, .val = 1, .target_bpw = 3.90 },
            .overlay = &overlay,
            .exporter = &exporter,
        });
        defer ql.deinit();
        const rep = try ql.run();
        try testing.expect(std.math.isFinite(rep.base_val_mse));
        try testing.expect(std.math.isFinite(rep.post_val_mse));
        if (!ql.exported) {
            try loader.commitPatch(&shell, &overlay, &exporter);
        }
        const tmp_s = curr_ptr;
        curr_ptr = next_ptr;
        next_ptr = tmp_s;
    }

    try exporter.verifyRowScaleCount(expected_exports);
    const exp_res = try exporter.finish();
    try testing.expectEqual(expected_exports, exp_res.updated_row_scales);

    // Reload exported checkpoint and verify forwardLogits + "qad": true in config.json
    var out_shell = try ModelShell.init(alloc, io, out_dir, .{});
    defer out_shell.deinit();
    var empty_ov = QadOverlay.init(alloc);
    defer empty_ov.deinit();
    const logits = try out_shell.forwardLogits(alloc, &.{ 1, 2, 3, 4 }, &empty_ov);
    defer alloc.free(logits);
    try testing.expectEqual(@as(usize, 4 * 32), logits.len);
    for (logits) |v| try testing.expect(std.math.isFinite(v));

    const out_cfg_path = try std.fs.path.join(alloc, &.{ out_dir, "config.json" });
    defer alloc.free(out_cfg_path);
    const out_cfg_bytes = try readFileLimited(io, alloc, out_cfg_path, 4 << 20);
    defer alloc.free(out_cfg_bytes);
    try testing.expect(std.mem.indexOf(u8, out_cfg_bytes, "\"qad\": true") != null);
}

test "qad_mistral5_model Option C4 mixed cid=5/cid=9 + embed.hi2v5_row_i8 + output.hi2v6_row_ids + effectiveCodeBpw" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const ckpt_dir = try std.fs.path.join(alloc, &.{ root, "ckpt_c4" });
    defer alloc.free(ckpt_dir);
    const out_dir = try std.fs.path.join(alloc, &.{ root, "out_c4" });
    defer alloc.free(out_dir);
    try std.Io.Dir.cwd().createDirPath(io, ckpt_dir);

    const cfg_json =
        \\{
        \\  "dim": 128, "n_layers": 2, "head_dim": 64, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 1, "vocab_size": 32,
        \\  "hybrid_layer_pattern": "ME",
        \\  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "moe": {"num_experts": 2, "num_experts_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 128},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "6.2",
        \\    "requires": ["u24_tri_k2p5", "u24_tri_f1_k2p75_d4", "u24_tri_f2_k4_d2", "plain8"],
        \\    "target_bpw": 2.625,
        \\    "rot_in": 128,
        \\    "rot_out": 1,
        \\    "outer_svh": true,
        \\    "embed_format": "hi2v5_row_i8",
        \\    "lm_head_format": "hix2vhb1",
        \\    "qad": false
        \\  }
        \\}
    ;
    const cfg_p = try std.fs.path.join(alloc, &.{ ckpt_dir, "config.json" });
    defer alloc.free(cfg_p);
    try writeBytesFile(io, cfg_p, cfg_json);

    var fields = std.ArrayList(safetensors_write.Field).empty;
    defer {
        for (fields.items) |f| {
            alloc.free(f.name);
            alloc.free(f.shape);
            alloc.free(f.data);
        }
        fields.deinit(alloc);
    }

    const addF = struct {
        fn add(a: Allocator, list: *std.ArrayList(safetensors_write.Field), name: []const u8, dtype: []const u8, shape: []const usize, bytes: []const u8) !void {
            const nm = try a.dupe(u8, name);
            const sh = try a.dupe(usize, shape);
            const dt = try a.dupe(u8, bytes);
            try list.append(a, .{ .name = nm, .dtype = dtype, .shape = sh, .data = dt });
        }
    }.add;

    // tok_embeddings.hi2v5_row_i8 [32, 128] + hi2v5_row_scale [32]
    const emb_i8 = try alloc.alloc(i8, 32 * 128);
    defer alloc.free(emb_i8);
    for (emb_i8, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i % 21)) - 10);
    const emb_sc = try alloc.alloc(f16, 32);
    defer alloc.free(emb_sc);
    @memset(emb_sc, @as(f16, @floatCast(@as(f32, 0.05))));
    try addF(alloc, &fields, "tok_embeddings.hi2v5_row_i8", "I8", &.{ 32, 128 }, std.mem.sliceAsBytes(emb_i8));
    try addF(alloc, &fields, "tok_embeddings.hi2v5_row_scale", "F16", &.{32}, std.mem.sliceAsBytes(emb_sc));

    // Reversed row_ids HIX2VHB1-style output [32, 128] plain8 (cid=23)
    const spec_p8 = try hi2_v6.codeSpec(23);
    const out_n_tiles: usize = (32 / 16) * (128 / 16);
    const out_codes = try alloc.alloc(u32, out_n_tiles * spec_p8.n_words);
    defer alloc.free(out_codes);
    @memset(out_codes, 0x01020304);
    const out_tids = [_]u8{ 23, 23 };
    const out_rs: [32]f32 = @splat(0.02);
    var out_row_ids: [32]u32 = undefined;
    for (&out_row_ids, 0..) |*id, i| id.* = @intCast(31 - i);
    try addF(alloc, &fields, "output.hi2v6_codes", "I32", &.{out_codes.len}, std.mem.sliceAsBytes(out_codes));
    try addF(alloc, &fields, "output.hi2v6_tile_code_id", "U8", &.{out_tids.len}, &out_tids);
    try addF(alloc, &fields, "output.hi2v6_row_scale", "F32", &.{out_rs.len}, std.mem.sliceAsBytes(&out_rs));
    try addF(alloc, &fields, "output.hi2v6_row_ids", "U32", &.{out_row_ids.len}, std.mem.sliceAsBytes(&out_row_ids));

    const addV6 = struct {
        fn push(a: Allocator, list: *std.ArrayList(safetensors_write.Field), base: []const u8, rows: usize, cols: usize, cid: u8) !void {
            const sp = try hi2_v6.codeSpec(cid);
            const n_rt = rows / 16;
            const n_kt = cols / 16;
            const n_tiles = n_rt * n_kt;
            const codes = try a.alloc(u32, n_tiles * sp.n_words);
            defer a.free(codes);
            @memset(codes, 0);
            const tids = try a.alloc(u8, n_rt);
            defer a.free(tids);
            @memset(tids, cid);
            const rs = try a.alloc(f32, rows);
            defer a.free(rs);
            @memset(rs, 0.01);

            const n0 = try std.fmt.allocPrint(a, "{s}.hi2v6_codes", .{base});
            defer a.free(n0);
            const n1 = try std.fmt.allocPrint(a, "{s}.hi2v6_tile_code_id", .{base});
            defer a.free(n1);
            const n2 = try std.fmt.allocPrint(a, "{s}.hi2v6_row_scale", .{base});
            defer a.free(n2);
            try addF(a, list, n0, "I32", &.{codes.len}, std.mem.sliceAsBytes(codes));
            try addF(a, list, n1, "U8", &.{tids.len}, tids);
            try addF(a, list, n2, "F32", &.{rs.len}, std.mem.sliceAsBytes(rs));
        }
    }.push;

    const addZeroF32 = struct {
        fn push(a: Allocator, list: *std.ArrayList(safetensors_write.Field), name: []const u8, shape: []const usize, val: f32) !void {
            var numel: usize = 1;
            for (shape) |d| numel *= d;
            const buf = try a.alloc(f32, numel);
            defer a.free(buf);
            @memset(buf, val);
            try addF(a, list, name, "F32", shape, std.mem.sliceAsBytes(buf));
        }
    }.push;

    try addZeroF32(alloc, &fields, "wide_residual_readout.read_logit", &.{3}, 0.0);
    try addZeroF32(alloc, &fields, "norm.weight", &.{128}, 1.0);
    // Block 0 (layers.0): attention plain8 (23), shared cid=9, routed_proj plain8 (23), experts cid=5 (2.75 bpw)
    try addZeroF32(alloc, &fields, "layers.0.attention_norm.weight", &.{128}, 1.0);
    try addZeroF32(alloc, &fields, "layers.0.attention.o_norm.weight", &.{128}, 1.0);
    try addZeroF32(alloc, &fields, "layers.0.attention.q_conv1d.weight", &.{ 128, 1, 4 }, 0.1);
    try addZeroF32(alloc, &fields, "layers.0.attention.k_conv1d.weight", &.{ 384, 1, 4 }, 0.1);
    try addZeroF32(alloc, &fields, "layers.0.attention.v_conv1d.weight", &.{ 384, 1, 4 }, 0.1);
    try addZeroF32(alloc, &fields, "layers.0.attention.w_beta.weight", &.{ 6, 128 }, 0.01);
    try addZeroF32(alloc, &fields, "layers.0.attention.w_decay.weight", &.{ 2, 128 }, 0.01);
    try addZeroF32(alloc, &fields, "layers.0.attention.decay.A_log", &.{2}, -1.0);
    try addZeroF32(alloc, &fields, "layers.0.attention.decay.dt_bias", &.{2}, 0.0);
    try addZeroF32(alloc, &fields, "layers.0.attention_connection.reader.read_logit", &.{3}, 0.0);
    try addZeroF32(alloc, &fields, "layers.0.attention_connection.writer.write_logit", &.{3}, 0.0);
    try addZeroF32(alloc, &fields, "layers.0.attention_connection.writer.discount.retention_logit", &.{3}, -2.0);
    try addZeroF32(alloc, &fields, "layers.0.ffn_norm.weight", &.{128}, 1.0);
    try addZeroF32(alloc, &fields, "layers.0.shortcut_moe_pre_norm.weight", &.{128}, 1.0);
    try addZeroF32(alloc, &fields, "layers.0.shortcut_moe_reader.read_logit", &.{3}, 0.0);
    try addZeroF32(alloc, &fields, "layers.0.routed_expert_norm.weight", &.{128}, 1.0);
    try addZeroF32(alloc, &fields, "layers.0.gate.weight", &.{ 2, 128 }, 0.01);
    try addZeroF32(alloc, &fields, "layers.0.router_biases", &.{2}, 0.0);
    try addZeroF32(alloc, &fields, "layers.0.ffn_connection.reader.read_logit", &.{3}, 0.0);
    try addZeroF32(alloc, &fields, "layers.0.ffn_connection.writer.write_logit", &.{3}, 0.0);
    try addZeroF32(alloc, &fields, "layers.0.ffn_connection.writer.discount.retention_logit", &.{3}, -2.0);

    try addV6(alloc, &fields, "layers.0.attention.wq", 128, 128, 23);
    try addV6(alloc, &fields, "layers.0.attention.wk", 384, 128, 23);
    try addV6(alloc, &fields, "layers.0.attention.wv", 384, 128, 23);
    try addV6(alloc, &fields, "layers.0.attention.wo_gate", 128, 128, 23);
    try addV6(alloc, &fields, "layers.0.attention.wo", 128, 128, 23);
    try addV6(alloc, &fields, "layers.0.routed_expert_down_proj", 128, 128, 23);
    try addV6(alloc, &fields, "layers.0.routed_expert_up_proj", 128, 128, 23);
    try addV6(alloc, &fields, "layers.0.shared_experts.w1", 128, 128, 9);
    try addV6(alloc, &fields, "layers.0.shared_experts.w2", 128, 128, 9);
    try addV6(alloc, &fields, "layers.0.experts.0.w1", 128, 128, 5);
    try addV6(alloc, &fields, "layers.0.experts.0.w2", 128, 128, 5);
    try addV6(alloc, &fields, "layers.0.experts.1.w1", 128, 128, 5);
    try addV6(alloc, &fields, "layers.0.experts.1.w2", 128, 128, 5);

    const st_p = try std.fs.path.join(alloc, &.{ ckpt_dir, "model.safetensors" });
    defer alloc.free(st_p);
    try safetensors_write.write(alloc, io, st_p, fields.items);

    var shell = try ModelShell.init(alloc, io, ckpt_dir, .{});
    defer shell.deinit();
    try std.testing.expectApproxEqAbs(@as(f64, 2.625), shell.quant.target_bpw.?, 1e-9);

    var overlay = QadOverlay.init(alloc);
    defer overlay.deinit();
    var loader = try LayerLoader.load(&shell, 0, &overlay);
    defer loader.deinit();

    // effectiveCodeBpw isolates routed experts -> exact 2.75 bpw -> defaultQadLrV6 == 5e-4!
    const eff_bpw = try loader.effectiveCodeBpw();
    try std.testing.expectApproxEqAbs(@as(f64, 2.75), eff_bpw, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 5e-4), qad.defaultQadLrV6(eff_bpw), 1e-9);

    // forwardLogits reads tok_embeddings.hi2v5_row_i8 + output.hi2v6_row_ids cleanly.
    const logits = try shell.forwardLogits(alloc, &.{ 0, 5, 31 }, &overlay);
    defer alloc.free(logits);
    try std.testing.expectEqual(@as(usize, 3 * 32), logits.len);
    for (logits) |v| try std.testing.expect(std.math.isFinite(v));

    // Also run 2-step QAD with target_store (FrozenPrefixCache active for shared cid=9 + routed cid=5)
    // and export verifying config.json preserves dynamic requires and next_store propagation works.
    const scratch_a = try std.fs.path.join(alloc, &.{ root, "sc_a.bf16" });
    defer alloc.free(scratch_a);
    const scratch_next = try std.fs.path.join(alloc, &.{ root, "sc_next.bf16" });
    defer alloc.free(scratch_next);
    const scratch_tgt = try std.fs.path.join(alloc, &.{ root, "sc_tgt.bf16" });
    defer alloc.free(scratch_tgt);
    var store_a = try CalibStore.initFile(alloc, io, scratch_a, 2, 4, shell.wideDim(), .bf16);
    defer store_a.deinit();
    var store_next = try CalibStore.initFile(alloc, io, scratch_next, 2, 4, shell.wideDim(), .f32);
    defer store_next.deinit();
    var store_tgt = try CalibStore.initFile(alloc, io, scratch_tgt, 2, 4, shell.wideDim(), .bf16);
    defer store_tgt.deinit();
    try shell.populateInitialStreams(alloc, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, 4, &store_a);
    {
        var teacher = try loader.layer.makeTeacher(alloc);
        defer teacher.deinit();
        try TeacherSource.propagateTeacherBlock(alloc, &teacher, &store_a, &store_tgt);
    }
    var exporter = try CheckpointExporter.begin(alloc, io, &shell, out_dir);
    defer exporter.deinit();
    var ql = try shell.qadLayerStreaming(alloc, &loader, &store_a, &store_next, .{
        .layerwise = .{ .steps = 2, .val = 1, .target_bpw = eff_bpw, .lr_scale = null },
        .overlay = &overlay,
        .exporter = &exporter,
        .target_store = &store_tgt,
    });
    defer ql.deinit();
    try std.testing.expect(ql.frozen_cache != null);
    try std.testing.expect(ql.frozen_cache.?.ffn_in != null);
    // Mixed Option C4 block: routed experts (cid=5) get block 5e-4 rate,
    // while cid=9 (4.00 bpw) shared_experts keep the <= 1e-4 high-codec heal rate.
    try std.testing.expectApproxEqAbs(@as(f32, 5e-4), ql.layerwise_cfg.resolvedLrs().scale, 1e-9);
    var shared_param_count: usize = 0;
    var expert_param_count: usize = 0;
    for (ql.params) |p| {
        if (std.mem.indexOf(u8, p.name, "shared_experts.") != null) {
            try std.testing.expect(p.lr_override != null);
            try std.testing.expect(p.lr_override.? <= 1e-4 + 1e-9);
            try std.testing.expectApproxEqAbs(@as(f32, 1e-4), p.lr_override.?, 1e-9);
            shared_param_count += 1;
        } else if (std.mem.indexOf(u8, p.name, ".experts.") != null) {
            try std.testing.expect(p.lr_override == null);
            expert_param_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 2), shared_param_count);
    try std.testing.expectEqual(@as(usize, 4), expert_param_count);
    const rep = try ql.run();
    try std.testing.expect(rep.post_val_mse <= rep.base_val_mse + 1e-6);
    if (!ql.exported) try loader.commitPatch(&shell, &overlay, &exporter);
    _ = try exporter.finish();

    const got_next0 = try alloc.alloc(f32, 4 * shell.wideDim());
    defer alloc.free(got_next0);
    const x0 = try alloc.alloc(f32, 4 * shell.wideDim());
    defer alloc.free(x0);
    try store_a.readSeqInto(0, x0);
    try store_next.readSeqInto(0, got_next0);
    const ref_next0 = try loader.layer.forwardNoGrad(alloc, x0, 4);
    defer alloc.free(ref_next0);
    for (ref_next0, got_next0) |r_v, g_v| {
        try std.testing.expectApproxEqAbs(r_v, g_v, @max(@as(f32, 1e-4), @abs(r_v) * 1e-4));
    }

    const out_cfg_p = try std.fs.path.join(alloc, &.{ out_dir, "config.json" });
    defer alloc.free(out_cfg_p);
    const out_cfg_b = try readFileLimited(io, alloc, out_cfg_p, 4 << 20);
    defer alloc.free(out_cfg_b);
    try std.testing.expect(std.mem.indexOf(u8, out_cfg_b, "\"qad\": true") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_cfg_b, "\"u24_tri_f1_k2p75_d4\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_cfg_b, "\"embed_format\": \"hi2v5_row_i8\"") != null);
}

test "CheckpointExporter beginExisting preserves output dir on uncommitted deinit while begin cleans up" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.Io.Dir.realPathFileAlloc(tmp.dir, io, ".", alloc);
    defer alloc.free(root);

    const ckpt_dir = try std.fs.path.join(alloc, &.{ root, "ckpt" });
    defer alloc.free(ckpt_dir);
    try std.Io.Dir.cwd().createDirPath(io, ckpt_dir);

    const cfg_p = try std.fs.path.join(alloc, &.{ ckpt_dir, "config.json" });
    defer alloc.free(cfg_p);
    try writeBytesFile(io, cfg_p,
        \\{
        \\  "dim": 128, "n_layers": 1, "head_dim": 64, "hidden_dim": 128, "n_heads": 2, "n_kv_heads": 1, "vocab_size": 32,
        \\  "hybrid_layer_pattern": "M",
        \\  "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 64, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "moe": {"num_experts": 2, "num_experts_per_tok": 1, "routed_scale": 3.16, "expert_hidden_dim": 128, "num_shared_experts": 1, "expert_latent_dim": 128},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "retention": {"max_forget": 0.1}}},
        \\  "quantization_config": {"quant_method": "hi2", "format_version": "6.2", "target_bpw": 2.625}
        \\}
    );
    const tok_p = try std.fs.path.join(alloc, &.{ ckpt_dir, "tokenizer.json" });
    defer alloc.free(tok_p);
    try writeBytesFile(io, tok_p, "{}");

    var fields: std.ArrayList(safetensors_write.Field) = .empty;
    defer {
        for (fields.items) |f| alloc.free(f.data);
        fields.deinit(alloc);
    }
    var emb_bytes: [32 * 128 * 2]u8 = undefined;
    @memset(&emb_bytes, 0);
    try fields.append(alloc, .{
        .name = "tok_embeddings.weight",
        .dtype = "F16",
        .shape = &.{ 32, 128 },
        .data = try alloc.dupe(u8, &emb_bytes),
    });
    const st_p = try std.fs.path.join(alloc, &.{ ckpt_dir, "model.safetensors" });
    defer alloc.free(st_p);
    try safetensors_write.write(alloc, io, st_p, fields.items);

    var shell = try ModelShell.init(alloc, io, ckpt_dir, .{});
    defer shell.deinit();

    // Fresh exporter dropped without finish() must clean up its newly created directory.
    const abort_dir = try std.fs.path.join(alloc, &.{ root, "abort_fresh" });
    defer alloc.free(abort_dir);
    {
        var fresh_abort = try CheckpointExporter.begin(alloc, io, &shell, abort_dir);
        try std.testing.expect(!fresh_abort.resumed);
        fresh_abort.deinit();
    }
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().openDir(io, abort_dir, .{}));

    // Resumed exporter failing before finish() must keep existing checkpoint and resume state.
    const res_dir = try std.fs.path.join(alloc, &.{ root, "resumed_keep" });
    defer alloc.free(res_dir);
    {
        var initial = try CheckpointExporter.begin(alloc, io, &shell, res_dir);
        _ = try initial.finish();
        initial.deinit();
    }
    const marker_p = try std.fs.path.join(alloc, &.{ res_dir, "qad_resume.json" });
    defer alloc.free(marker_p);
    try writeBytesFile(io, marker_p, "{\"completed_blocks\":1}\n");

    const out_st_p = try std.fs.path.join(alloc, &.{ res_dir, "model.safetensors" });
    defer alloc.free(out_st_p);
    {
        var resumed_ex = try CheckpointExporter.beginExisting(alloc, io, &shell, res_dir);
        defer resumed_ex.deinit();
        try std.testing.expect(resumed_ex.resumed);
        try std.testing.expect(!resumed_ex.committed);
        // Simulate failure during resumed export verification before finish().
        try std.testing.expectError(error.MissingHi2V6Tensor, resumed_ex.verifyRowScaleCount(999));
    }

    var kept_dir = try std.Io.Dir.cwd().openDir(io, res_dir, .{});
    kept_dir.close(io);
    const kept_marker = try readFileLimited(io, alloc, marker_p, 4096);
    defer alloc.free(kept_marker);
    try std.testing.expectEqualStrings("{\"completed_blocks\":1}\n", kept_marker);
    const kept_st = try readFileLimited(io, alloc, out_st_p, 4 << 20);
    defer alloc.free(kept_st);
    try std.testing.expect(kept_st.len > 0);
}

test "qad_mistral5_model accepts model.embed_tokens and lm_head aliases" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPathFile(io, ".", &path_buf);
    const root = path_buf[0..root_len];
    const ckpt_dir = try std.fs.path.join(alloc, &.{ root, "ckpt_alias" });
    defer alloc.free(ckpt_dir);
    try std.Io.Dir.cwd().createDirPath(io, ckpt_dir);

    const p_path = try std.fmt.allocPrint(alloc, "{s}/params.json", .{ckpt_dir});
    defer alloc.free(p_path);
    try writeBytesFile(io, p_path,
        \\{"dim":128,"n_layers":2,"head_dim":128,"hidden_dim":128,"n_heads":4,"n_kv_heads":1,"vocab_size":16,"hybrid_layer_pattern":"M-","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":64,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3},"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}}}
    );
    const c_path = try std.fmt.allocPrint(alloc, "{s}/config.json", .{ckpt_dir});
    defer alloc.free(c_path);
    try writeBytesFile(io, c_path,
        \\{"model_type":"mistral5_nano","quantization_config":{"quant_method":"hi2","format_version":"6.2","rot_in":128,"rot_out":1,"outer_svh":true,"col_seed":305419896,"row_seed":2654435769,"embed_format":"hi2v5_row_i8","lm_head_format":"hix2vhb1"}}
    );
    var fields = std.ArrayList(safetensors_write.Field).empty;
    defer {
        for (fields.items) |f| {
            alloc.free(f.name);
            alloc.free(f.shape);
            alloc.free(f.data);
        }
        fields.deinit(alloc);
    }
    const addT = struct {
        fn call(a: Allocator, list: *std.ArrayList(safetensors_write.Field), name: []const u8, dtype: []const u8, shp: []const usize, data: []const u8) !void {
            try list.append(a, .{
                .name = try a.dupe(u8, name),
                .dtype = dtype,
                .shape = try a.dupe(usize, shp),
                .data = try a.dupe(u8, data),
            });
        }
    }.call;

    const emb_i8 = try alloc.alloc(u8, 16 * 128);
    defer alloc.free(emb_i8);
    @memset(emb_i8, 3);
    const emb_sc: [16]f16 = @splat(@as(f16, 0.05));
    try addT(alloc, &fields, "model.embed_tokens.hi2v5_row_i8", "I8", &.{ 16, 128 }, emb_i8);
    try addT(alloc, &fields, "model.embed_tokens.hi2v5_row_scale", "F16", &.{16}, std.mem.sliceAsBytes(&emb_sc));

    const out_codes = try alloc.alloc(i32, 8 * 64);
    defer alloc.free(out_codes);
    @memset(out_codes, 0x04040404);
    const out_tids: [1]u8 = .{23};
    const out_rs: [16]f32 = @splat(0.02);
    var out_rids: [16]u32 = undefined;
    for (0..16) |r| out_rids[r] = @intCast(15 - r);
    try addT(alloc, &fields, "lm_head.hi2v6_codes", "I32", &.{out_codes.len}, std.mem.sliceAsBytes(out_codes));
    try addT(alloc, &fields, "lm_head.hi2v6_tile_code_id", "U8", &.{1}, &out_tids);
    try addT(alloc, &fields, "lm_head.hi2v6_row_scale", "F32", &.{16}, std.mem.sliceAsBytes(&out_rs));
    try addT(alloc, &fields, "lm_head.hi2v6_row_ids", "U32", &.{16}, std.mem.sliceAsBytes(&out_rids));
    const norm_w: [128]f32 = @splat(1.0);
    try addT(alloc, &fields, "norm.weight", "F32", &.{128}, std.mem.sliceAsBytes(&norm_w));

    const st_p = try std.fs.path.join(alloc, &.{ ckpt_dir, "model.safetensors" });
    defer alloc.free(st_p);
    try safetensors_write.write(alloc, io, st_p, fields.items);

    var rdr = try shards.SourceReader.open(alloc, io, ckpt_dir, .{});
    defer rdr.deinit();
    const emb_loaded = try readEmbedWeightF32(alloc, &rdr, 16, 128);
    defer alloc.free(emb_loaded);
    try std.testing.expectEqual(@as(usize, 16 * 128), emb_loaded.len);
    for (emb_loaded) |v| try std.testing.expectApproxEqAbs(@as(f32, 3.0 * @as(f32, @floatCast(@as(f16, 0.05)))), v, 1e-4);

    const out_loaded = try readOutputWeightF32(alloc, &rdr, 16, 128, .{});
    defer alloc.free(out_loaded);
    try std.testing.expectEqual(@as(usize, 16 * 128), out_loaded.len);
    for (out_loaded) |v| try std.testing.expect(std.math.isFinite(v));
}

test "readOutputWeightF32 decodes single-blob output.vocab_v6blob with parity to hi2v6_codes" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const ckpt_dir = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(ckpt_dir);

    const vocab: usize = 32;
    const dim: usize = 128;
    const n_rt: usize = vocab / hi2_v6.TILE_H_V6;
    const n_kt: usize = dim / hi2_v6.TILE_W_V6;
    const tids = [_]u8{ 23, 6 };
    const sp23 = try hi2_v6.codeSpec(23);
    const sp6 = try hi2_v6.codeSpec(6);

    const tile_off = try alloc.alloc(u32, n_rt * n_kt + 1);
    defer alloc.free(tile_off);
    const expanded_tids = try alloc.alloc(u8, n_rt * n_kt);
    defer alloc.free(expanded_tids);
    tile_off[0] = 0;
    for (0..n_rt) |rt| {
        const cid = tids[rt];
        const sp = try hi2_v6.codeSpec(cid);
        for (0..n_kt) |kt| {
            const tid = rt * n_kt + kt;
            expanded_tids[tid] = cid;
            tile_off[tid + 1] = tile_off[tid] + sp.n_words;
        }
    }
    const codes = try alloc.alloc(u32, n_kt * (sp23.n_words + sp6.n_words));
    defer alloc.free(codes);
    for (codes, 0..) |*c, idx| c.* = @truncate(((idx * 0x0103_0507) ^ 0x1234_5678) & 0x1F1F_1F1F);
    var row_scales: [vocab]f32 = undefined;
    var row_ids: [vocab]u32 = undefined;
    for (0..vocab) |r| {
        row_scales[r] = 0.01 + @as(f32, @floatFromInt(r)) * 0.001;
        row_ids[r] = @intCast(vocab - 1 - r);
    }

    const vhb_blob = try vocab_head.packVocabHeadFromHi2V6(
        alloc,
        @intCast(vocab),
        @intCast(dim),
        codes,
        tile_off,
        expanded_tids,
        &row_scales,
        null,
        0,
        &row_ids,
        128,
    );
    defer alloc.free(vhb_blob);

    const ref_f64 = try hi2_v6.dequantizeLinearV6F64(
        alloc,
        codes,
        tile_off,
        expanded_tids,
        &row_scales,
        @intCast(vocab),
        @intCast(dim),
        .{ .rot_in = 128 },
    );
    defer alloc.free(ref_f64);

    const st_p = try std.fs.path.join(alloc, &.{ ckpt_dir, "model.safetensors" });
    defer alloc.free(st_p);
    const vhb_shape = [_]usize{vhb_blob.len};
    try safetensors_write.write(alloc, io, st_p, &.{
        .{ .name = "output.vocab_v6blob", .dtype = "U8", .shape = &vhb_shape, .data = vhb_blob },
    });

    var rdr = try shards.SourceReader.open(alloc, io, ckpt_dir, .{});
    defer rdr.deinit();
    const got = try readOutputWeightF32(alloc, &rdr, vocab, dim, .{ .rot_in = 128, .outer_svh = true });
    defer alloc.free(got);

    for (0..vocab) |r| {
        const gid = row_ids[r];
        for (0..dim) |c| {
            const want: f32 = @floatCast(ref_f64[r * dim + c]);
            try std.testing.expectEqual(want, got[@as(usize, gid) * dim + c]);
        }
    }
}
