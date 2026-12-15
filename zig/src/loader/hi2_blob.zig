const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hi2 = @import("hi2_repack.zig");
const hi2_v5 = @import("hi2_v5.zig");
const hi2_v6 = @import("hi2_v6.zig");
const st_dir = @import("safetensors_dir.zig");

const SafetensorsDir = st_dir.SafetensorsDir;

/// Reads an HI2 v4.1 tensor group (`<prefix>.hi2v4_*`) from a `SafetensorsDir` and
/// runs `hi2_repack.repackHi2Slice` for direct GPU consumption.
pub fn repackHi2ExpertFromSafetensors(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    k_pad: u32,
) !hi2.RepackedSlice {
    var name_buf: [256]u8 = undefined;

    const codes_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_codes", .{prefix});
    const codes_res = (try dir.getTensor(codes_k)) orelse return error.MissingHi2Tensor;
    const code_off_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_code_off", .{prefix});
    const code_off_res = (try dir.getTensor(code_off_k)) orelse return error.MissingHi2Tensor;
    const rs_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_scale", .{prefix});
    const rs_res = (try dir.getTensor(rs_k)) orelse return error.MissingHi2Tensor;
    const rnb_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_nbits", .{prefix});
    const rnb_res = (try dir.getTensor(rnb_k)) orelse return error.MissingHi2Tensor;

    const r_total: u32 = @intCast(rs_res.meta.numel());
    if (rnb_res.meta.numel() != r_total or code_off_res.meta.numel() != r_total + 1) {
        return error.LengthMismatch;
    }

    const codes = try allocator.alloc(u32, codes_res.meta.numel());
    defer allocator.free(codes);
    for (0..codes.len) |i| codes[i] = std.mem.readInt(u32, codes_res.bytes[i * 4 ..][0..4], .little);

    const code_off = try allocator.alloc(u32, code_off_res.meta.numel());
    defer allocator.free(code_off);
    for (0..code_off.len) |i| code_off[i] = std.mem.readInt(u32, code_off_res.bytes[i * 4 ..][0..4], .little);

    const row_scale = try allocator.alloc(u16, r_total);
    defer allocator.free(row_scale);
    for (0..r_total) |i| row_scale[i] = std.mem.readInt(u16, rs_res.bytes[i * 2 ..][0..2], .little);

    var col_scale_opt: ?[]u16 = null;
    defer if (col_scale_opt) |cs| allocator.free(cs);
    const cs_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_col_scale", .{prefix});
    if (try dir.getTensor(cs_k)) |cs_res| {
        const cs = try allocator.alloc(u16, cs_res.meta.numel());
        for (0..cs.len) |i| cs[i] = std.mem.readInt(u16, cs_res.bytes[i * 2 ..][0..2], .little);
        col_scale_opt = cs;
    }

    var cb2_opt: ?[4]u16 = null;
    const cb2_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb2", .{prefix});
    if (try dir.getTensor(cb2_k)) |cb2_res| {
        if (cb2_res.bytes.len >= 8) {
            var arr: [4]u16 = undefined;
            for (0..4) |i| arr[i] = std.mem.readInt(u16, cb2_res.bytes[i * 2 ..][0..2], .little);
            cb2_opt = arr;
        }
    }

    var cb3_opt: ?[8]u16 = null;
    const cb3_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb3", .{prefix});
    if (try dir.getTensor(cb3_k)) |cb3_res| {
        if (cb3_res.bytes.len >= 16) {
            var arr: [8]u16 = undefined;
            for (0..8) |i| arr[i] = std.mem.readInt(u16, cb3_res.bytes[i * 2 ..][0..2], .little);
            cb3_opt = arr;
        }
    }

    var cb4_opt: ?[16]u16 = null;
    const cb4_k = try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb4", .{prefix});
    if (try dir.getTensor(cb4_k)) |cb4_res| {
        if (cb4_res.bytes.len >= 32) {
            var arr: [16]u16 = undefined;
            for (0..16) |i| arr[i] = std.mem.readInt(u16, cb4_res.bytes[i * 2 ..][0..2], .little);
            cb4_opt = arr;
        }
    }

    return try hi2.repackHi2Slice(allocator, .{
        .r_total = r_total,
        .k_pad = k_pad,
        .codes = codes,
        .code_off = code_off,
        .row_scale = row_scale,
        .row_nbits = rnb_res.bytes,
        .col_scale = col_scale_opt,
        .cb2 = cb2_opt,
        .cb3 = cb3_opt,
        .cb4 = cb4_opt,
    });
}

fn readV5RowScale(allocator: std.mem.Allocator, res: SafetensorsDir.LookupResult, r0: usize, r_len: usize) ![]f32 {
    const out = try allocator.alloc(f32, r_len);
    if (res.meta.dtype == .f32) {
        for (0..r_len) |i| {
            const u = std.mem.readInt(u32, res.bytes[(r0 + i) * 4 ..][0..4], .little);
            out[i] = @bitCast(u);
        }
    } else if (res.meta.dtype == .f16) {
        for (0..r_len) |i| {
            const b = std.mem.readInt(u16, res.bytes[(r0 + i) * 2 ..][0..2], .little);
            out[i] = util.common.f16BitsToF32(b);
        }
    } else if (res.meta.dtype == .bf16) {
        for (0..r_len) |i| {
            const b = std.mem.readInt(u16, res.bytes[(r0 + i) * 2 ..][0..2], .little);
            out[i] = util.common.bf16BitsToF32(b);
        }
    } else {
        allocator.free(out);
        return error.UnsupportedDType;
    }
    return out;
}

const OwnedSingleHi2V5 = struct {
    allocator: std.mem.Allocator,
    raw: hi2_v5.RawHi2V5Tensor,
    codes: []u32,
    block_off: []u32,
    block_nbits: []const u8,
    row_scale: []f32,
    col_scale_opt: ?[]u16,

    fn deinit(self: *OwnedSingleHi2V5) void {
        if (self.col_scale_opt) |cs| self.allocator.free(cs);
        self.allocator.free(self.row_scale);
        self.allocator.free(self.block_off);
        self.allocator.free(self.codes);
    }
};

fn readSingleHi2V5FromDir(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    rot_in: u16,
    rot_out: u16,
) !OwnedSingleHi2V5 {
    var name_buf: [256]u8 = undefined;
    const codes_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_codes", .{prefix}))) orelse return error.MissingHi2Tensor;
    const bo_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_block_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    const bnb_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_block_nbits", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rs_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_row_scale", .{prefix}))) orelse return error.MissingHi2Tensor;

    const r_total: u32 = @intCast(rs_res.meta.numel());
    const g_r = (r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
    if (bnb_res.meta.numel() != g_r or bo_res.meta.numel() != g_r + 1) return error.LengthMismatch;

    const codes = try allocator.alloc(u32, codes_res.meta.numel());
    errdefer allocator.free(codes);
    for (0..codes.len) |i| codes[i] = std.mem.readInt(u32, codes_res.bytes[i * 4 ..][0..4], .little);

    const block_off = try allocator.alloc(u32, bo_res.meta.numel());
    errdefer allocator.free(block_off);
    for (0..block_off.len) |i| block_off[i] = std.mem.readInt(u32, bo_res.bytes[i * 4 ..][0..4], .little);

    const br0: u32 = @min(hi2_v5.ROW_GROUP, r_total);
    const w_blk0 = block_off[1] - block_off[0];
    if (br0 == 0 or (w_blk0 % br0) != 0 or bnb_res.bytes.len == 0 or bnb_res.bytes[0] == 0) return error.LengthMismatch;
    const k_cols: u32 = ((w_blk0 / br0) * 32) / bnb_res.bytes[0];

    const row_scale = try readV5RowScale(allocator, rs_res, 0, r_total);
    errdefer allocator.free(row_scale);

    var col_scale_opt: ?[]u16 = null;
    errdefer if (col_scale_opt) |cs| allocator.free(cs);
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_col_scale", .{prefix}))) |cs_res| {
        const cs = try allocator.alloc(u16, cs_res.meta.numel());
        for (0..cs.len) |i| cs[i] = std.mem.readInt(u16, cs_res.bytes[i * 2 ..][0..2], .little);
        col_scale_opt = cs;
    }

    var cb2_opt: ?[4]i8 = null;
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_cb2_i8", .{prefix}))) |r2| {
        if (r2.bytes.len >= 4) cb2_opt = @as(*const [4]i8, @ptrCast(r2.bytes.ptr)).*;
    }
    var cb3_opt: ?[8]i8 = null;
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_cb3_i8", .{prefix}))) |r3| {
        if (r3.bytes.len >= 8) cb3_opt = @as(*const [8]i8, @ptrCast(r3.bytes.ptr)).*;
    }
    var cb4_opt: ?[16]i8 = null;
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_cb4_i8", .{prefix}))) |r4| {
        if (r4.bytes.len >= 16) cb4_opt = @as(*const [16]i8, @ptrCast(r4.bytes.ptr)).*;
    }

    return .{
        .allocator = allocator,
        .codes = codes,
        .block_off = block_off,
        .block_nbits = bnb_res.bytes,
        .row_scale = row_scale,
        .col_scale_opt = col_scale_opt,
        .raw = .{
            .r_total = r_total,
            .k_cols = k_cols,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .codes = codes,
            .block_off = block_off,
            .block_nbits = bnb_res.bytes,
            .row_scale = row_scale,
            .col_scale = col_scale_opt,
            .cb2_i8 = cb2_opt,
            .cb3_i8 = cb3_opt,
            .cb4_i8 = cb4_opt,
        },
    };
}

/// Loads and repacks a single HI2 v5.0 linear matrix (`<prefix>.hi2v5_*`) from `SafetensorsDir`.
pub fn loadSingleHi2V5FromDir(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    rot_in: u16,
    rot_out: u16,
) !hi2_v5.RepackedV5Slice {
    var owned = try readSingleHi2V5FromDir(allocator, dir, prefix, rot_in, rot_out);
    defer owned.deinit();
    return try hi2_v5.repackHi2V5Slice(allocator, owned.raw);
}

/// Dequantizes a single HI2 v5.0 linear matrix (`<prefix>.hi2v5_*`) to `[r_total, k_cols]` FP16 (`u16`).
pub fn dequantSingleHi2V5FromDirToF16(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    rot_in: u16,
    rot_out: u16,
) ![]u16 {
    var owned = try readSingleHi2V5FromDir(allocator, dir, prefix, rot_in, rot_out);
    defer owned.deinit();
    return try hi2_v5.dequantHi2V5ToF16(allocator, owned.raw);
}

pub fn measureSingleHi2V5BlobBytes(
    dir: *SafetensorsDir,
    prefix: []const u8,
) !u64 {
    var name_buf: [256]u8 = undefined;
    const bo_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_block_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    const bnb_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_block_nbits", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rs_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_row_scale", .{prefix}))) orelse return error.MissingHi2Tensor;
    const has_cs = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_col_scale", .{prefix}))) != null;

    const r_total: u32 = @intCast(rs_res.meta.numel());
    const g_r = (r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
    if (bnb_res.meta.numel() != g_r or bo_res.meta.numel() != g_r + 1) return error.LengthMismatch;
    const br0: u32 = @min(hi2_v5.ROW_GROUP, r_total);
    const w0: u32 = @intCast(std.mem.readInt(i32, bo_res.bytes[0..4], .little));
    const w1: u32 = @intCast(std.mem.readInt(i32, bo_res.bytes[4..8], .little));
    const w_blk0 = w1 - w0;
    if (br0 == 0 or (w_blk0 % br0) != 0 or bnb_res.bytes.len == 0 or bnb_res.bytes[0] == 0) return error.LengthMismatch;
    const k_cols: u32 = ((w_blk0 / br0) * 32) / bnb_res.bytes[0];

    return hi2_v5.measureHi2V5BlobHeaderBytes(1) + try hi2_v5.measureHi2V5SliceBytes(r_total, k_cols, bnb_res.bytes, has_cs);
}

pub fn packSingleHi2V5BlobFromDir(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    rot_in: u16,
    rot_out: u16,
) ![]u8 {
    var sl = try loadSingleHi2V5FromDir(allocator, dir, prefix, rot_in, rot_out);
    defer sl.deinit();
    return try hi2_v5.packHi2V5BlobFromSlices(allocator, &.{sl});
}

fn readCodebookForPart(
    comptime width: usize,
    res_opt: ?SafetensorsDir.LookupResult,
    num_experts: usize,
    num_parts: usize,
    e: usize,
) !?[width]i8 {
    const r = res_opt orelse return null;
    if (r.bytes.len == width) {
        return @as(*const [width]i8, @ptrCast(r.bytes.ptr)).*;
    }
    if (r.bytes.len != num_experts * num_parts * width) {
        return error.IncompatibleMergedCodebooks;
    }
    const idx0 = e * num_parts;
    const off0 = idx0 * width;
    for (1..num_parts) |p| {
        if (!std.mem.eql(u8, r.bytes[off0..][0..width], r.bytes[(idx0 + p) * width ..][0..width])) {
            return error.IncompatibleMergedCodebooks;
        }
    }
    return @as(*const [width]i8, @ptrCast(r.bytes.ptr + off0)).*;
}

fn readNonNegI32(bytes: []const u8, elem_idx: usize) !usize {
    if (elem_idx >= bytes.len / 4) return error.InvalidRowSlice;
    const v = std.mem.readInt(i32, bytes[elem_idx * 4 ..][0..4], .little);
    if (v < 0) return error.InvalidRowSlice;
    return @intCast(v);
}

pub fn measureStackedHi2V5MergedPartsBytes(
    dir: *SafetensorsDir,
    prefix: []const u8,
    num_experts: usize,
    num_parts: usize,
    expected_part_rows: usize,
    k_cols: u32,
) !u64 {
    if (num_experts == 0 or num_parts == 0) return error.LengthMismatch;
    var name_buf: [256]u8 = undefined;
    const bnb_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_block_nbits", .{prefix}))) orelse return error.MissingHi2Tensor;
    const po_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_part_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    if (po_res.meta.numel() != num_experts * num_parts + 1) return error.LengthMismatch;
    const has_cs = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_col_scale", .{prefix}))) != null;

    var total: u64 = hi2_v5.measureHi2V5BlobHeaderBytes(num_experts);
    for (0..num_experts) |e| {
        const idx0 = e * num_parts;
        const idx1 = (e + 1) * num_parts;
        const r0 = try readNonNegI32(po_res.bytes, idx0);
        const r1 = try readNonNegI32(po_res.bytes, idx1);
        if ((r0 % hi2_v5.ROW_GROUP) != 0 or (r1 % hi2_v5.ROW_GROUP) != 0 or r1 <= r0) return error.InvalidRowSlice;
        if (expected_part_rows > 0) {
            for (0..num_parts) |p| {
                const pa = try readNonNegI32(po_res.bytes, idx0 + p);
                const pb = try readNonNegI32(po_res.bytes, idx0 + p + 1);
                if (pb <= pa or (pb - pa) != expected_part_rows) return error.InvalidRowSlice;
            }
        }
        const b0 = r0 / hi2_v5.ROW_GROUP;
        const b1 = r1 / hi2_v5.ROW_GROUP;
        total += try hi2_v5.measureHi2V5SliceBytes(@intCast(r1 - r0), k_cols, bnb_res.bytes[b0..b1], has_cs);
    }
    return total;
}

pub fn packStackedHi2V5MergedPartsFromDir(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    num_experts: usize,
    num_parts: usize,
    expected_part_rows: usize,
    k_cols: u32,
    rot_in: u16,
    rot_out: u16,
) ![]u8 {
    if (num_experts == 0 or num_parts == 0) return error.LengthMismatch;
    var name_buf: [256]u8 = undefined;
    const codes_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_codes", .{prefix}))) orelse return error.MissingHi2Tensor;
    const bo_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_block_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    const bnb_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_block_nbits", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rs_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_row_scale", .{prefix}))) orelse return error.MissingHi2Tensor;
    const po_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_part_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    if (po_res.meta.numel() != num_experts * num_parts + 1) return error.LengthMismatch;

    const cs_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_col_scale", .{prefix}));
    const cb2_res = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_cb2_i8", .{prefix}));
    const cb3_res = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_cb3_i8", .{prefix}));
    const cb4_res = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v5_cb4_i8", .{prefix}));

    const slices = try allocator.alloc(hi2_v5.RepackedV5Slice, num_experts);
    var init_cnt: usize = 0;
    defer {
        for (slices[0..init_cnt]) |*sl| sl.deinit();
        allocator.free(slices);
    }

    for (0..num_experts) |e| {
        const idx0 = e * num_parts;
        const idx1 = (e + 1) * num_parts;
        const r0 = try readNonNegI32(po_res.bytes, idx0);
        const r1 = try readNonNegI32(po_res.bytes, idx1);
        if ((r0 % hi2_v5.ROW_GROUP) != 0 or (r1 % hi2_v5.ROW_GROUP) != 0 or r1 <= r0) return error.InvalidRowSlice;
        if (expected_part_rows > 0) {
            for (0..num_parts) |p| {
                const pa = try readNonNegI32(po_res.bytes, idx0 + p);
                const pb = try readNonNegI32(po_res.bytes, idx0 + p + 1);
                if (pb <= pa or (pb - pa) != expected_part_rows) return error.InvalidRowSlice;
            }
        }
        const b0 = r0 / hi2_v5.ROW_GROUP;
        const b1 = r1 / hi2_v5.ROW_GROUP;
        const w0 = try readNonNegI32(bo_res.bytes, b0);
        const w1 = try readNonNegI32(bo_res.bytes, b1);
        if (w1 < w0 or w1 > codes_res.bytes.len / 4) return error.InvalidRowSlice;

        const exp_codes = try allocator.alloc(u32, w1 - w0);
        defer allocator.free(exp_codes);
        for (0..exp_codes.len) |wi| exp_codes[wi] = std.mem.readInt(u32, codes_res.bytes[(w0 + wi) * 4 ..][0..4], .little);

        const exp_bo = try allocator.alloc(u32, (b1 - b0) + 1);
        defer allocator.free(exp_bo);
        for (0..exp_bo.len) |bi| {
            const raw_w = try readNonNegI32(bo_res.bytes, b0 + bi);
            if (raw_w < w0) return error.InvalidRowSlice;
            exp_bo[bi] = @intCast(raw_w - w0);
        }

        const exp_rs = try readV5RowScale(allocator, rs_res, r0, r1 - r0);
        defer allocator.free(exp_rs);

        var col_scale_buf: ?[]u16 = null;
        defer if (col_scale_buf) |cs| allocator.free(cs);
        if (cs_opt) |csr| {
            if ((e * k_cols + k_cols) * 2 > csr.bytes.len) return error.LengthMismatch;
            const cs = try allocator.alloc(u16, k_cols);
            for (0..k_cols) |ki| cs[ki] = std.mem.readInt(u16, csr.bytes[(e * k_cols + ki) * 2 ..][0..2], .little);
            col_scale_buf = cs;
        }

        const cb2_opt = try readCodebookForPart(4, cb2_res, num_experts, num_parts, e);
        const cb3_opt = try readCodebookForPart(8, cb3_res, num_experts, num_parts, e);
        const cb4_opt = try readCodebookForPart(16, cb4_res, num_experts, num_parts, e);

        slices[e] = try hi2_v5.repackHi2V5Slice(allocator, .{
            .r_total = @intCast(r1 - r0),
            .k_cols = k_cols,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .codes = exp_codes,
            .block_off = exp_bo,
            .block_nbits = bnb_res.bytes[b0..b1],
            .row_scale = exp_rs,
            .col_scale = col_scale_buf,
            .cb2_i8 = cb2_opt,
            .cb3_i8 = cb3_opt,
            .cb4_i8 = cb4_opt,
        });
        init_cnt += 1;
    }

    return try hi2_v5.packHi2V5BlobFromSlices(allocator, slices);
}

// ---------------------------------------------------------------------------
// Compact Layer HI2 Expert Blob Container (`HI2BLOB1`)
// ---------------------------------------------------------------------------

pub const HI2_BLOB_MAGIC: [8]u8 = "HI2BLOB1".*;

pub const Hi2BlobHeader = extern struct {
    magic: [8]u8 = HI2_BLOB_MAGIC,
    num_experts: u32,
    pad0: u32 = 0,
};

pub const Hi2BlobExpertRecord = extern struct {
    w_i3_off: u64,
    w_i4_off: u64,
    w_i2_off: u64,
    row_scale_off: u64,
    row_id_off: u64,
    inv_col_scale_off: u64,
    cb2_off: u64,
    cb4_off: u64,
    w_i3_i8_off: u64,
    w_i4_i8_off: u64,
    w_i2_i8_off: u64,
    row_scale_i8_off: u64,
    cb3_pack: [4]u32,
    cb2_i8: u32,
    cb3_i8: [2]u32,
    cb4_i8: [4]u32,
    r_total: u32,
    c3: u32,
    c4: u32,
    c2: u32,
    k_pad: u32,
    has_inv_col_scale: u32,

    pub const FieldSizes = struct {
        c3: u32 = 0,
        c4: u32 = 0,
        c2: u32 = 0,
        w_i3_bytes: u64,
        w_i4_bytes: u64,
        w_i2_bytes: u64,
        row_scale_bytes: u64,
        row_id_bytes: u64,
        inv_col_scale_bytes: u64,
        cb2_bytes: u64 = 8,
        cb4_bytes: u64 = 32,
        row_scale_i8_bytes: u64,

        pub fn fromCounts(
            r_total: u32,
            c3: u32,
            c4: u32,
            c2: u32,
            k_pad: u32,
            opts: struct {
                has_w3: bool = true,
                has_w4: bool = true,
                has_w2: bool = true,
                has_inv_col_scale: bool = false,
                has_row_scale_i8: bool = true,
            },
        ) FieldSizes {
            const c3_p: u64 = (c3 + 3) & ~@as(u32, 3);
            const c4_p: u64 = (c4 + 3) & ~@as(u32, 3);
            const c2_p: u64 = (c2 + 3) & ~@as(u32, 3);
            const kp: u64 = k_pad;
            return .{
                .c3 = c3,
                .c4 = c4,
                .c2 = c2,
                .w_i3_bytes = if (opts.has_w3) ((kp / 32) * 3) * c3_p * 4 else 0,
                .w_i4_bytes = if (opts.has_w4) (kp / 8) * c4_p * 4 else 0,
                .w_i2_bytes = if (opts.has_w2) (kp / 16) * c2_p * 4 else 0,
                .row_scale_bytes = @as(u64, r_total) * @sizeOf(u16),
                .row_id_bytes = @as(u64, r_total) * @sizeOf(u16),
                .inv_col_scale_bytes = if (opts.has_inv_col_scale) kp * @sizeOf(u16) else 0,
                .row_scale_i8_bytes = if (opts.has_row_scale_i8) @as(u64, r_total) * @sizeOf(f32) else 0,
            };
        }

        pub fn alignedPayloadBytes(self: FieldSizes) u64 {
            var tot: u64 = 0;
            inline for (.{
                self.w_i3_bytes,
                self.w_i4_bytes,
                self.w_i2_bytes,
                self.row_scale_bytes,
                self.row_id_bytes,
                self.inv_col_scale_bytes,
                self.cb2_bytes,
                self.cb4_bytes,
                self.row_scale_i8_bytes,
            }) |sz| {
                if (sz > 0) tot += std.mem.alignForward(u64, sz, 64);
            }
            return tot;
        }
    };

    pub fn fieldSizes(self: Hi2BlobExpertRecord) FieldSizes {
        return FieldSizes.fromCounts(self.r_total, self.c3, self.c4, self.c2, self.k_pad, .{
            .has_w3 = self.w_i3_off != 0,
            .has_w4 = self.w_i4_off != 0,
            .has_w2 = self.w_i2_off != 0,
            .has_inv_col_scale = self.inv_col_scale_off != 0 and self.has_inv_col_scale != 0,
            .has_row_scale_i8 = self.row_scale_i8_off != 0,
        });
    }

    pub fn alignedPayloadBytes(self: Hi2BlobExpertRecord) u64 {
        return self.fieldSizes().alignedPayloadBytes();
    }
};

fn blobHeaderBytes(num_experts: usize) u64 {
    return std.mem.alignForward(u64, @sizeOf(Hi2BlobHeader) + num_experts * @sizeOf(Hi2BlobExpertRecord), 128);
}

fn computeBlobExpertSizes(r_total: u32, k_pad: u32, row_nbits: []const u8, has_col_scale: bool) !Hi2BlobExpertRecord.FieldSizes {
    var c3: u32 = 0;
    var c4: u32 = 0;
    var c2: u32 = 0;
    for (row_nbits) |nb| {
        switch (nb) {
            3 => c3 += 1,
            4 => c4 += 1,
            2 => c2 += 1,
            else => return error.UnsupportedNbits,
        }
    }
    return Hi2BlobExpertRecord.FieldSizes.fromCounts(r_total, c3, c4, c2, k_pad, .{
        .has_inv_col_scale = has_col_scale,
    });
}

pub fn measureStackedHi2BlobBytes(
    dir: *SafetensorsDir,
    prefix: []const u8,
    num_experts: usize,
    num_parts: usize,
    part_idx: usize,
    k_pad: u32,
) !u64 {
    var name_buf: [256]u8 = undefined;
    const po_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_part_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rnb_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_nbits", .{prefix}))) orelse return error.MissingHi2Tensor;
    const cs_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_col_scale", .{prefix}));
    const has_cs = cs_opt != null;
    if (po_res.meta.numel() != num_experts * num_parts + 1) return error.LengthMismatch;

    var cursor: u64 = blobHeaderBytes(num_experts);
    for (0..num_experts) |e| {
        const idx = e * num_parts + part_idx;
        const r0: usize = @intCast(std.mem.readInt(i32, po_res.bytes[idx * 4 ..][0..4], .little));
        const r1: usize = @intCast(std.mem.readInt(i32, po_res.bytes[(idx + 1) * 4 ..][0..4], .little));
        const r_part: u32 = @intCast(r1 - r0);
        const sz = try computeBlobExpertSizes(r_part, k_pad, rnb_res.bytes[r0..r1], has_cs);
        cursor += sz.alignedPayloadBytes();
    }
    return std.mem.alignForward(u64, cursor, 128);
}

fn appendBlobAligned64(dst_blob: []u8, cur: *u64, bytes: []const u8) u64 {
    if (bytes.len == 0) return 0;
    const off = cur.*;
    @memcpy(dst_blob[@intCast(off)..][0..bytes.len], bytes);
    cur.* += std.mem.alignForward(u64, @intCast(bytes.len), 64);
    return off;
}

fn allocBlobAligned64(dst_blob: []u8, cur: *u64, byte_len: usize) ?u64 {
    if (byte_len == 0) return null;
    const off = cur.*;
    @memset(dst_blob[@intCast(off)..][0..byte_len], 0);
    cur.* += std.mem.alignForward(u64, @intCast(byte_len), 64);
    return off;
}

fn writeRepackedRecordToBlob(blob: []u8, cursor: *u64, rep: *const hi2.RepackedSlice) Hi2BlobExpertRecord {
    return .{
        .w_i3_off = appendBlobAligned64(blob, cursor, std.mem.sliceAsBytes(rep.w_i3)),
        .w_i4_off = appendBlobAligned64(blob, cursor, std.mem.sliceAsBytes(rep.w_i4)),
        .w_i2_off = appendBlobAligned64(blob, cursor, std.mem.sliceAsBytes(rep.w_i2)),
        .row_scale_off = appendBlobAligned64(blob, cursor, std.mem.sliceAsBytes(rep.row_scale_sorted)),
        .row_id_off = appendBlobAligned64(blob, cursor, std.mem.sliceAsBytes(rep.row_id)),
        .inv_col_scale_off = if (rep.inv_col_scale) |ics| appendBlobAligned64(blob, cursor, std.mem.sliceAsBytes(ics)) else 0,
        .cb2_off = appendBlobAligned64(blob, cursor, std.mem.sliceAsBytes(&rep.cb2)),
        .cb4_off = appendBlobAligned64(blob, cursor, std.mem.sliceAsBytes(&rep.cb4)),
        .w_i3_i8_off = 0,
        .w_i4_i8_off = 0,
        .w_i2_i8_off = 0,
        .row_scale_i8_off = appendBlobAligned64(blob, cursor, std.mem.sliceAsBytes(rep.row_scale_i8)),
        .cb3_pack = rep.cb3_pack,
        .cb2_i8 = rep.cb2_i8,
        .cb3_i8 = rep.cb3_i8,
        .cb4_i8 = rep.cb4_i8,
        .r_total = rep.r_total,
        .c3 = rep.c3,
        .c4 = rep.c4,
        .c2 = rep.c2,
        .k_pad = rep.k_pad,
        .has_inv_col_scale = if (rep.inv_col_scale != null) 1 else 0,
    };
}

pub fn buildMultiExpertHi2Blob(allocator: std.mem.Allocator, reps: []const hi2.RepackedSlice) ![]align(64) u8 {
    if (reps.len == 0) return error.InvalidArgs;
    const hdr_total = blobHeaderBytes(reps.len);
    var tot: u64 = hdr_total;
    for (reps) |*rep| {
        const fs = Hi2BlobExpertRecord.FieldSizes.fromCounts(rep.r_total, rep.c3, rep.c4, rep.c2, rep.k_pad, .{
            .has_w3 = rep.w_i3.len > 0,
            .has_w4 = rep.w_i4.len > 0,
            .has_w2 = rep.w_i2.len > 0,
            .has_inv_col_scale = rep.inv_col_scale != null,
            .has_row_scale_i8 = rep.row_scale_i8.len > 0,
        });
        tot += fs.alignedPayloadBytes();
    }
    tot = std.mem.alignForward(u64, tot, 128);
    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(tot));
    errdefer allocator.free(blob);
    @memset(blob, 0);
    const hdr: *Hi2BlobHeader = @ptrCast(blob.ptr);
    hdr.* = .{ .num_experts = @intCast(reps.len) };
    const recs: [*]Hi2BlobExpertRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = hdr_total;
    for (reps, 0..) |*rep, e| {
        recs[e] = writeRepackedRecordToBlob(blob, &cursor, rep);
    }
    return blob;
}

pub fn buildSingleExpertHi2Blob(allocator: std.mem.Allocator, rep: *const hi2.RepackedSlice) ![]align(64) u8 {
    return buildMultiExpertHi2Blob(allocator, &.{rep.*});
}

pub fn buildStackedHi2Blob(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    num_experts: usize,
    num_parts: usize,
    part_idx: usize,
    k_pad: u32,
    row_id_offset: u16,
) ![]align(64) u8 {
    var name_buf: [256]u8 = undefined;
    const codes_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_codes", .{prefix}))) orelse return error.MissingHi2Tensor;
    const co_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_code_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rs_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_scale", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rnb_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_row_nbits", .{prefix}))) orelse return error.MissingHi2Tensor;
    const po_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_part_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    const cs_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_col_scale", .{prefix}));
    const cb2_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb2", .{prefix}));
    const cb3_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb3", .{prefix}));
    const cb4_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v4_cb4", .{prefix}));

    const total_len: usize = @intCast(try measureStackedHi2BlobBytes(dir, prefix, num_experts, num_parts, part_idx, k_pad));
    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), total_len);
    errdefer allocator.free(blob);
    @memset(blob, 0);

    const hdr_ptr: *Hi2BlobHeader = @ptrCast(blob.ptr);
    hdr_ptr.* = .{ .magic = HI2_BLOB_MAGIC, .num_experts = @intCast(num_experts), .pad0 = 0 };
    const recs: [*]Hi2BlobExpertRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = std.mem.alignForward(u64, @sizeOf(Hi2BlobHeader) + num_experts * @sizeOf(Hi2BlobExpertRecord), 128);

    var tmp_codes = std.ArrayList(u32).empty;
    defer tmp_codes.deinit(allocator);
    var tmp_co = std.ArrayList(u32).empty;
    defer tmp_co.deinit(allocator);
    var tmp_rs = std.ArrayList(u16).empty;
    defer tmp_rs.deinit(allocator);
    var tmp_cs = std.ArrayList(u16).empty;
    defer tmp_cs.deinit(allocator);

    for (0..num_experts) |e| {
        const idx = e * num_parts + part_idx;
        const r0: usize = @intCast(std.mem.readInt(i32, po_res.bytes[idx * 4 ..][0..4], .little));
        const r1: usize = @intCast(std.mem.readInt(i32, po_res.bytes[(idx + 1) * 4 ..][0..4], .little));
        const r_part: u32 = @intCast(r1 - r0);

        const c_start: usize = @intCast(std.mem.readInt(i32, co_res.bytes[r0 * 4 ..][0..4], .little));
        const c_end: usize = @intCast(std.mem.readInt(i32, co_res.bytes[r1 * 4 ..][0..4], .little));
        try tmp_codes.resize(allocator, c_end - c_start);
        for (c_start..c_end, 0..) |ci, k| {
            tmp_codes.items[k] = std.mem.readInt(u32, codes_res.bytes[ci * 4 ..][0..4], .little);
        }
        try tmp_co.resize(allocator, r_part + 1);
        for (r0..r1 + 1, 0..) |ri, k| {
            const abs_c: usize = @intCast(std.mem.readInt(i32, co_res.bytes[ri * 4 ..][0..4], .little));
            tmp_co.items[k] = @intCast(abs_c - c_start);
        }
        try tmp_rs.resize(allocator, r_part);
        for (r0..r1, 0..) |ri, k| {
            tmp_rs.items[k] = std.mem.readInt(u16, rs_res.bytes[ri * 2 ..][0..2], .little);
        }

        var cs_slice: ?[]const u16 = null;
        if (cs_opt) |cs_res| {
            try tmp_cs.resize(allocator, k_pad);
            const cs_base = e * k_pad * 2;
            for (0..k_pad) |k| {
                tmp_cs.items[k] = std.mem.readInt(u16, cs_res.bytes[cs_base + k * 2 ..][0..2], .little);
            }
            cs_slice = tmp_cs.items;
        }

        var cb2_arr_opt: ?[4]u16 = null;
        if (cb2_opt) |cb2_res| {
            var arr: [4]u16 = undefined;
            const row_off = if (cb2_res.meta.ndim == 2) idx * 4 else 0;
            for (0..4) |j| arr[j] = std.mem.readInt(u16, cb2_res.bytes[(row_off + j) * 2 ..][0..2], .little);
            cb2_arr_opt = arr;
        }
        var cb3_arr_opt: ?[8]u16 = null;
        if (cb3_opt) |cb3_res| {
            var arr: [8]u16 = undefined;
            const row_off = if (cb3_res.meta.ndim == 2) idx * 8 else 0;
            for (0..8) |j| arr[j] = std.mem.readInt(u16, cb3_res.bytes[(row_off + j) * 2 ..][0..2], .little);
            cb3_arr_opt = arr;
        }
        var cb4_arr_opt: ?[16]u16 = null;
        if (cb4_opt) |cb4_res| {
            var arr: [16]u16 = undefined;
            const row_off = if (cb4_res.meta.ndim == 2) idx * 16 else 0;
            for (0..16) |j| arr[j] = std.mem.readInt(u16, cb4_res.bytes[(row_off + j) * 2 ..][0..2], .little);
            cb4_arr_opt = arr;
        }

        var rep = try hi2.repackHi2Slice(allocator, .{
            .r_total = r_part,
            .k_pad = k_pad,
            .codes = tmp_codes.items,
            .code_off = tmp_co.items,
            .row_scale = tmp_rs.items,
            .row_nbits = rnb_res.bytes[r0..r1],
            .col_scale = cs_slice,
            .cb2 = cb2_arr_opt,
            .cb3 = cb3_arr_opt,
            .cb4 = cb4_arr_opt,
            .row_id_offset = row_id_offset,
        });
        defer rep.deinit();

        recs[e] = writeRepackedRecordToBlob(blob, &cursor, &rep);
    }
    return blob;
}

pub fn fillExpertDescsFromBlob(
    blob_bytes: []const u8,
    base_va: u64,
    out_descs: []abi.Hix2Hi2ExpertDesc,
    max_tiles_dec_out: ?*u32,
    max_tiles_a8_out: ?*u32,
) !void {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return error.InvalidBlobMagic;
    if (hdr.num_experts != out_descs.len) return error.LengthMismatch;
    const recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));
    var max_t_dec: u32 = 1;
    var max_t_a8: u32 = 1;
    for (0..out_descs.len) |e| {
        const r = recs[e];
        const t_dec = ((r.c3 + 63) / 64) + ((r.c4 + 63) / 64) + ((r.c2 + 63) / 64);
        const t_a8 = ((r.c3 + 511) / 512) + ((r.c4 + 511) / 512) + ((r.c2 + 511) / 512);
        max_t_dec = @max(max_t_dec, t_dec);
        max_t_a8 = @max(max_t_a8, t_a8);
        out_descs[e] = .{
            .w_i3_va = if (r.w_i3_off != 0) base_va + r.w_i3_off else 0,
            .w_i4_va = if (r.w_i4_off != 0) base_va + r.w_i4_off else 0,
            .w_i2_va = if (r.w_i2_off != 0) base_va + r.w_i2_off else 0,
            .row_scale_va = base_va + r.row_scale_off,
            .row_id_va = base_va + r.row_id_off,
            .inv_col_scale_va = if (r.inv_col_scale_off != 0) base_va + r.inv_col_scale_off else 0,
            .cb2_va = base_va + r.cb2_off,
            .cb4_va = base_va + r.cb4_off,
            .w_i3_i8_va = if (r.w_i3_i8_off != 0) base_va + r.w_i3_i8_off else 0,
            .w_i4_i8_va = if (r.w_i4_i8_off != 0) base_va + r.w_i4_i8_off else 0,
            .w_i2_i8_va = if (r.w_i2_i8_off != 0) base_va + r.w_i2_i8_off else 0,
            .row_scale_i8_va = if (r.row_scale_i8_off != 0) base_va + r.row_scale_i8_off else 0,
            .cb3_pack = r.cb3_pack,
            .cb2_i8 = r.cb2_i8,
            .cb3_i8 = r.cb3_i8,
            .cb4_i8 = r.cb4_i8,
            .r_total = r.r_total,
            .c3 = r.c3,
            .c4 = r.c4,
            .c2 = r.c2,
            .k_pad = r.k_pad,
        };
    }
    if (max_tiles_dec_out) |p| p.* = @max(p.*, max_t_dec);
    if (max_tiles_a8_out) |p| p.* = @max(p.*, max_t_a8);
}

pub fn hi2BlobHasI8(blob_bytes: []const u8) bool {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return false;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return false;
    const n_exp: usize = hdr.num_experts;
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader) + n_exp * @sizeOf(Hi2BlobExpertRecord)) return false;
    const recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));
    for (0..n_exp) |e| {
        const r = recs[e];
        if (r.w_i3_i8_off != 0 or r.w_i4_i8_off != 0 or r.w_i2_i8_off != 0) return true;
    }
    return false;
}

/// Strips legacy duplicate INT8-activation weight slabs (`w_i3_i8`, `w_i4_i8`, `w_i2_i8`)
/// from an older dual-copy `.hi2blob`, keeping the single K-first SoA weight copy AND
/// `row_scale_i8` used by both INT8 and FP16 prefill as well as FP16 decode.
pub fn stripI8FromHi2Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
) ![]align(64) u8 {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return error.InvalidBlobMagic;
    const n_exp: usize = hdr.num_experts;
    const recs_bytes = n_exp * @sizeOf(Hi2BlobExpertRecord);
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader) + recs_bytes) return error.InvalidBlob;
    const recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));

    const hdr_total: usize = @intCast(blobHeaderBytes(n_exp));
    var total_payload: u64 = 0;

    const keeps = try allocator.alloc(Hi2BlobExpertRecord.FieldSizes, n_exp);
    defer allocator.free(keeps);

    for (0..n_exp) |e| {
        const r = recs[e];
        if ((r.k_pad % abi.HIX2_TILE) != 0) return error.InvalidKAlignment;
        const kp = r.fieldSizes();
        keeps[e] = kp;
        total_payload += kp.alignedPayloadBytes();
    }

    const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(hdr_total + total_payload));
    errdefer allocator.free(out);
    @memset(out, 0);

    const out_hdr: *Hi2BlobHeader = @ptrCast(out.ptr);
    out_hdr.* = .{ .num_experts = hdr.num_experts };
    const out_recs: [*]Hi2BlobExpertRecord = @ptrCast(@alignCast(out.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = hdr_total;

    const copySlice = struct {
        fn go(dst_blob: []u8, cur: *u64, src_blob: []const u8, off_u64: u64, byte_len: u64) !u64 {
            if (byte_len == 0 or off_u64 == 0) return 0;
            const off: usize = @intCast(off_u64);
            const len: usize = @intCast(byte_len);
            if (off + len > src_blob.len) return error.InvalidBlob;
            return appendBlobAligned64(dst_blob, cur, src_blob[off..][0..len]);
        }
    }.go;

    for (0..n_exp) |e| {
        const r = recs[e];
        const kp = keeps[e];
        out_recs[e] = .{
            .w_i3_off = try copySlice(out, &cursor, blob_bytes, r.w_i3_off, kp.w_i3_bytes),
            .w_i4_off = try copySlice(out, &cursor, blob_bytes, r.w_i4_off, kp.w_i4_bytes),
            .w_i2_off = try copySlice(out, &cursor, blob_bytes, r.w_i2_off, kp.w_i2_bytes),
            .row_scale_off = try copySlice(out, &cursor, blob_bytes, r.row_scale_off, kp.row_scale_bytes),
            .row_id_off = try copySlice(out, &cursor, blob_bytes, r.row_id_off, kp.row_id_bytes),
            .inv_col_scale_off = try copySlice(out, &cursor, blob_bytes, r.inv_col_scale_off, kp.inv_col_scale_bytes),
            .cb2_off = try copySlice(out, &cursor, blob_bytes, r.cb2_off, kp.cb2_bytes),
            .cb4_off = try copySlice(out, &cursor, blob_bytes, r.cb4_off, kp.cb4_bytes),
            .w_i3_i8_off = 0,
            .w_i4_i8_off = 0,
            .w_i2_i8_off = 0,
            .row_scale_i8_off = try copySlice(out, &cursor, blob_bytes, r.row_scale_i8_off, kp.row_scale_i8_bytes),
            .cb3_pack = r.cb3_pack,
            .cb2_i8 = r.cb2_i8,
            .cb3_i8 = r.cb3_i8,
            .cb4_i8 = r.cb4_i8,
            .r_total = r.r_total,
            .c3 = r.c3,
            .c4 = r.c4,
            .c2 = r.c2,
            .k_pad = r.k_pad,
            .has_inv_col_scale = r.has_inv_col_scale,
        };
    }
    return out;
}

/// Slices a packed multi-expert `.hi2blob` along its output-row dimension (e.g. `w1`, `w3`, `w13`)
/// keeping rows where `src_row_lo <= orig_r < src_row_hi` and rebasing `row_id` to
/// `dst_row_base + (orig_r - src_row_lo)` directly in K-first layout without unpack/repack.
pub fn sliceRowShardedHi2Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    src_row_lo: u16,
    src_row_hi: u16,
    dst_row_base: u16,
) ![]align(64) u8 {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return error.InvalidBlobMagic;
    const num_experts: usize = @intCast(hdr.num_experts);
    const hdr_total: usize = @intCast(blobHeaderBytes(num_experts));
    if (blob_bytes.len < hdr_total) return error.InvalidBlob;
    const src_recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));

    var total_bytes: u64 = hdr_total;
    for (0..num_experts) |e| {
        const sr = src_recs[e];
        const src_rid: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(sr.row_id_off))));
        var dc3: u32 = 0;
        var dc4: u32 = 0;
        var dc2: u32 = 0;
        for (0..sr.c3) |j| {
            const rid = src_rid[j];
            if (rid >= src_row_lo and rid < src_row_hi) dc3 += 1;
        }
        for (0..sr.c4) |j| {
            const rid = src_rid[sr.c3 + j];
            if (rid >= src_row_lo and rid < src_row_hi) dc4 += 1;
        }
        for (0..sr.c2) |j| {
            const rid = src_rid[sr.c3 + sr.c4 + j];
            if (rid >= src_row_lo and rid < src_row_hi) dc2 += 1;
        }
        const dr: u32 = dc3 + dc4 + dc2;
        total_bytes += Hi2BlobExpertRecord.FieldSizes.fromCounts(dr, dc3, dc4, dc2, sr.k_pad, .{
            .has_inv_col_scale = sr.has_inv_col_scale != 0,
            .has_row_scale_i8 = sr.row_scale_i8_off != 0,
        }).alignedPayloadBytes();
    }
    total_bytes = std.mem.alignForward(u64, total_bytes, 128);

    const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(total_bytes));
    errdefer allocator.free(out);
    @memset(out, 0);

    const out_hdr: *Hi2BlobHeader = @ptrCast(out.ptr);
    out_hdr.* = .{ .magic = HI2_BLOB_MAGIC, .num_experts = hdr.num_experts, .pad0 = 0 };
    const dst_recs: [*]Hi2BlobExpertRecord = @ptrCast(@alignCast(out.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = hdr_total;

    var kept_c3 = std.ArrayList(u32).empty;
    defer kept_c3.deinit(allocator);
    var kept_c4 = std.ArrayList(u32).empty;
    defer kept_c4.deinit(allocator);
    var kept_c2 = std.ArrayList(u32).empty;
    defer kept_c2.deinit(allocator);

    for (0..num_experts) |e| {
        const sr = src_recs[e];
        const src_rid: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(sr.row_id_off))));
        const src_rs: [*]const u16 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(sr.row_scale_off))));
        const src_rsi8: ?[*]const f32 = if (sr.row_scale_i8_off != 0)
            @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(sr.row_scale_i8_off))))
        else
            null;

        kept_c3.clearRetainingCapacity();
        kept_c4.clearRetainingCapacity();
        kept_c2.clearRetainingCapacity();
        for (0..sr.c3) |j| {
            const rid = src_rid[j];
            if (rid >= src_row_lo and rid < src_row_hi) try kept_c3.append(allocator, @intCast(j));
        }
        for (0..sr.c4) |j| {
            const rid = src_rid[sr.c3 + j];
            if (rid >= src_row_lo and rid < src_row_hi) try kept_c4.append(allocator, @intCast(j));
        }
        for (0..sr.c2) |j| {
            const rid = src_rid[sr.c3 + sr.c4 + j];
            if (rid >= src_row_lo and rid < src_row_hi) try kept_c2.append(allocator, @intCast(j));
        }

        const dc3: u32 = @intCast(kept_c3.items.len);
        const dc4: u32 = @intCast(kept_c4.items.len);
        const dc2: u32 = @intCast(kept_c2.items.len);
        const dr: u32 = dc3 + dc4 + dc2;
        const sc3_p: usize = @intCast((sr.c3 + 3) & ~@as(u32, 3));
        const sc4_p: usize = @intCast((sr.c4 + 3) & ~@as(u32, 3));
        const sc2_p: usize = @intCast((sr.c2 + 3) & ~@as(u32, 3));
        const dc3_p: usize = @intCast((dc3 + 3) & ~@as(u32, 3));
        const dc4_p: usize = @intCast((dc4 + 3) & ~@as(u32, 3));
        const dc2_p: usize = @intCast((dc2 + 3) & ~@as(u32, 3));
        const nw3: usize = @intCast((sr.k_pad / 32) * 3);
        const nw4: usize = @intCast(sr.k_pad / 8);
        const nw2: usize = @intCast(sr.k_pad / 16);

        const copyBucket = struct {
            fn copy(dst_blob: []u8, dst_off_opt: ?u64, src_bytes: []const u8, src_off: u64, nw: usize, sp: usize, dp: usize, kept: []const u32) void {
                const dst_off = dst_off_opt orelse return;
                if (src_off == 0) return;
                const s: [*]const u32 = @ptrCast(@alignCast(src_bytes.ptr + @as(usize, @intCast(src_off))));
                const d: [*]u32 = @ptrCast(@alignCast(dst_blob.ptr + @as(usize, @intCast(dst_off))));
                for (0..nw) |wi| {
                    const s_row = s + wi * sp;
                    const d_row = d + wi * dp;
                    for (kept, 0..) |src_col, dj| {
                        d_row[dj] = s_row[src_col];
                    }
                }
            }
        }.copy;

        const w3_off = allocBlobAligned64(out, &cursor, nw3 * dc3_p * 4) orelse 0;
        copyBucket(out, if (w3_off != 0) w3_off else null, blob_bytes, sr.w_i3_off, nw3, sc3_p, dc3_p, kept_c3.items);
        const w4_off = allocBlobAligned64(out, &cursor, nw4 * dc4_p * 4) orelse 0;
        copyBucket(out, if (w4_off != 0) w4_off else null, blob_bytes, sr.w_i4_off, nw4, sc4_p, dc4_p, kept_c4.items);
        const w2_off = allocBlobAligned64(out, &cursor, nw2 * dc2_p * 4) orelse 0;
        copyBucket(out, if (w2_off != 0) w2_off else null, blob_bytes, sr.w_i2_off, nw2, sc2_p, dc2_p, kept_c2.items);

        const rs_off = allocBlobAligned64(out, &cursor, @as(usize, dr) * 2) orelse 0;
        const rid_off = allocBlobAligned64(out, &cursor, @as(usize, dr) * 2) orelse 0;
        const ics_off = if (sr.has_inv_col_scale != 0 and sr.inv_col_scale_off != 0)
            appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.inv_col_scale_off)..][0 .. @as(usize, sr.k_pad) * 2])
        else
            0;
        const cb2_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.cb2_off)..][0..8]);
        const cb4_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.cb4_off)..][0..32]);
        const rsi8_off = if (sr.row_scale_i8_off != 0) (allocBlobAligned64(out, &cursor, @as(usize, dr) * 4) orelse 0) else 0;

        if (dr > 0) {
            const d_rs: [*]u16 = @ptrCast(@alignCast(out.ptr + @as(usize, @intCast(rs_off))));
            const d_rid: [*]u16 = @ptrCast(@alignCast(out.ptr + @as(usize, @intCast(rid_off))));
            const d_rsi8: ?[*]f32 = if (rsi8_off != 0) @ptrCast(@alignCast(out.ptr + @as(usize, @intCast(rsi8_off)))) else null;
            var pos: usize = 0;
            for (kept_c3.items) |j| {
                d_rs[pos] = src_rs[j];
                d_rid[pos] = dst_row_base + (src_rid[j] - src_row_lo);
                if (d_rsi8) |dr8| if (src_rsi8) |sr8| {
                    dr8[pos] = sr8[j];
                };
                pos += 1;
            }
            for (kept_c4.items) |j| {
                const idx = @as(usize, sr.c3) + j;
                d_rs[pos] = src_rs[idx];
                d_rid[pos] = dst_row_base + (src_rid[idx] - src_row_lo);
                if (d_rsi8) |dr8| if (src_rsi8) |sr8| {
                    dr8[pos] = sr8[idx];
                };
                pos += 1;
            }
            for (kept_c2.items) |j| {
                const idx = @as(usize, sr.c3) + sr.c4 + j;
                d_rs[pos] = src_rs[idx];
                d_rid[pos] = dst_row_base + (src_rid[idx] - src_row_lo);
                if (d_rsi8) |dr8| if (src_rsi8) |sr8| {
                    dr8[pos] = sr8[idx];
                };
                pos += 1;
            }
        }

        dst_recs[e] = .{
            .w_i3_off = w3_off,
            .w_i4_off = w4_off,
            .w_i2_off = w2_off,
            .row_scale_off = rs_off,
            .row_id_off = rid_off,
            .inv_col_scale_off = ics_off,
            .cb2_off = cb2_off,
            .cb4_off = cb4_off,
            .w_i3_i8_off = 0,
            .w_i4_i8_off = 0,
            .w_i2_i8_off = 0,
            .row_scale_i8_off = rsi8_off,
            .cb3_pack = sr.cb3_pack,
            .cb2_i8 = sr.cb2_i8,
            .cb3_i8 = sr.cb3_i8,
            .cb4_i8 = sr.cb4_i8,
            .r_total = dr,
            .c3 = dc3,
            .c4 = dc4,
            .c2 = dc2,
            .k_pad = sr.k_pad,
            .has_inv_col_scale = sr.has_inv_col_scale,
        };
    }
    return out;
}

/// Slices a K-sharded `.hi2blob` (e.g. `w2` / `down_proj`) using `computeTpSliceParams`,
/// copying contiguous K-word bands `[tile_lo .. tile_lo + k_pad)` in K-first layout without unpack/repack.
pub fn sliceKShardedHi2Blob(
    allocator: std.mem.Allocator,
    blob_bytes: []const u8,
    k_global: u32,
    tp_world: u32,
    tp_rank: u32,
) ![]align(64) u8 {
    if (blob_bytes.len < @sizeOf(Hi2BlobHeader)) return error.InvalidBlob;
    const hdr: *const Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
    if (!std.mem.eql(u8, &hdr.magic, &HI2_BLOB_MAGIC)) return error.InvalidBlobMagic;
    const tp = try hi2.computeTpSliceParams(k_global, tp_world, tp_rank);
    const num_experts: usize = @intCast(hdr.num_experts);
    const hdr_total: usize = @intCast(blobHeaderBytes(num_experts));
    if (blob_bytes.len < hdr_total) return error.InvalidBlob;
    const src_recs: [*]const Hi2BlobExpertRecord = @ptrCast(@alignCast(blob_bytes.ptr + @sizeOf(Hi2BlobHeader)));

    const nw3_new: u64 = (tp.k_pad / 32) * 3;
    const nw4_new: u64 = tp.k_pad / 8;
    const nw2_new: u64 = tp.k_pad / 16;

    var total_bytes: u64 = hdr_total;
    for (0..num_experts) |e| {
        const sr = src_recs[e];
        if (sr.k_pad < tp.tile_hi) return error.InvalidBlob;
        total_bytes += Hi2BlobExpertRecord.FieldSizes.fromCounts(sr.r_total, sr.c3, sr.c4, sr.c2, tp.k_pad, .{
            .has_inv_col_scale = sr.has_inv_col_scale != 0,
            .has_row_scale_i8 = sr.row_scale_i8_off != 0,
        }).alignedPayloadBytes();
    }
    total_bytes = std.mem.alignForward(u64, total_bytes, 128);

    const out = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(total_bytes));
    errdefer allocator.free(out);
    @memset(out, 0);

    const out_hdr: *Hi2BlobHeader = @ptrCast(out.ptr);
    out_hdr.* = .{ .magic = HI2_BLOB_MAGIC, .num_experts = hdr.num_experts, .pad0 = 0 };
    const dst_recs: [*]Hi2BlobExpertRecord = @ptrCast(@alignCast(out.ptr + @sizeOf(Hi2BlobHeader)));
    var cursor: u64 = hdr_total;

    const wi3_lo: usize = @intCast((tp.tile_lo / 32) * 3);
    const wi4_lo: usize = @intCast(tp.tile_lo / 8);
    const wi2_lo: usize = @intCast(tp.tile_lo / 16);

    for (0..num_experts) |e| {
        const sr = src_recs[e];
        const c3_p: usize = @intCast((sr.c3 + 3) & ~@as(u32, 3));
        const c4_p: usize = @intCast((sr.c4 + 3) & ~@as(u32, 3));
        const c2_p: usize = @intCast((sr.c2 + 3) & ~@as(u32, 3));

        const sliceBand = struct {
            fn cp(dst_blob: []u8, cur: *u64, src_bytes: []const u8, src_off: u64, wi_lo: usize, nw_new: usize, c_p: usize) u64 {
                const nbytes = nw_new * c_p * 4;
                if (nbytes == 0 or src_off == 0) return 0;
                const byte_off: usize = @intCast(src_off + wi_lo * c_p * 4);
                return appendBlobAligned64(dst_blob, cur, src_bytes[byte_off..][0..nbytes]);
            }
        }.cp;

        const w3_off = sliceBand(out, &cursor, blob_bytes, sr.w_i3_off, wi3_lo, @intCast(nw3_new), c3_p);
        const w4_off = sliceBand(out, &cursor, blob_bytes, sr.w_i4_off, wi4_lo, @intCast(nw4_new), c4_p);
        const w2_off = sliceBand(out, &cursor, blob_bytes, sr.w_i2_off, wi2_lo, @intCast(nw2_new), c2_p);
        const rs_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.row_scale_off)..][0 .. @as(usize, sr.r_total) * 2]);
        const rid_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.row_id_off)..][0 .. @as(usize, sr.r_total) * 2]);
        const ics_off = if (sr.has_inv_col_scale != 0 and sr.inv_col_scale_off != 0)
            appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.inv_col_scale_off + @as(u64, tp.tile_lo) * 2)..][0 .. @as(usize, tp.k_pad) * 2])
        else
            0;
        const cb2_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.cb2_off)..][0..8]);
        const cb4_off = appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.cb4_off)..][0..32]);
        const rsi8_off = if (sr.row_scale_i8_off != 0)
            appendBlobAligned64(out, &cursor, blob_bytes[@intCast(sr.row_scale_i8_off)..][0 .. @as(usize, sr.r_total) * 4])
        else
            0;

        dst_recs[e] = .{
            .w_i3_off = w3_off,
            .w_i4_off = w4_off,
            .w_i2_off = w2_off,
            .row_scale_off = rs_off,
            .row_id_off = rid_off,
            .inv_col_scale_off = ics_off,
            .cb2_off = cb2_off,
            .cb4_off = cb4_off,
            .w_i3_i8_off = 0,
            .w_i4_i8_off = 0,
            .w_i2_i8_off = 0,
            .row_scale_i8_off = rsi8_off,
            .cb3_pack = sr.cb3_pack,
            .cb2_i8 = sr.cb2_i8,
            .cb3_i8 = sr.cb3_i8,
            .cb4_i8 = sr.cb4_i8,
            .r_total = sr.r_total,
            .c3 = sr.c3,
            .c4 = sr.c4,
            .c2 = sr.c2,
            .k_pad = tp.k_pad,
            .has_inv_col_scale = sr.has_inv_col_scale,
        };
    }
    return out;
}

test "fillExpertDescsFromBlob populates aligned VA offsets" {
    const allocator = std.testing.allocator;
    const rec = Hi2BlobExpertRecord{
        .w_i3_off = 128,
        .w_i4_off = 256,
        .w_i2_off = 384,
        .row_scale_off = 512,
        .row_id_off = 576,
        .inv_col_scale_off = 640,
        .cb2_off = 704,
        .cb4_off = 768,
        .w_i3_i8_off = 832,
        .w_i4_i8_off = 896,
        .w_i2_i8_off = 960,
        .row_scale_i8_off = 1024,
        .cb3_pack = .{ 1, 2, 3, 4 },
        .cb2_i8 = 5,
        .cb3_i8 = .{ 6, 7 },
        .cb4_i8 = .{ 8, 9, 10, 11 },
        .r_total = 1152,
        .c3 = 129,
        .c4 = 129,
        .c2 = 65,
        .k_pad = 2304,
        .has_inv_col_scale = 1,
    };
    const hdr = Hi2BlobHeader{ .num_experts = 1 };
    const hdr_bytes = std.mem.alignForward(usize, @sizeOf(Hi2BlobHeader) + @sizeOf(Hi2BlobExpertRecord), 64);
    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), hdr_bytes + 1152);
    defer allocator.free(blob);
    @memset(blob, 0);
    @memcpy(blob[0..@sizeOf(Hi2BlobHeader)], std.mem.asBytes(&hdr));
    @memcpy(blob[@sizeOf(Hi2BlobHeader) .. @sizeOf(Hi2BlobHeader) + @sizeOf(Hi2BlobExpertRecord)], std.mem.asBytes(&rec));

    var descs: [1]abi.Hix2Hi2ExpertDesc = undefined;
    var max_dec: u32 = 1;
    var max_a8: u32 = 1;
    try fillExpertDescsFromBlob(blob, 0x1000_0000, &descs, &max_dec, &max_a8);
    try std.testing.expectEqual(@as(u32, 8), max_dec);
    try std.testing.expectEqual(@as(u32, 3), max_a8);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + 128), descs[0].w_i3_va);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + 832), descs[0].w_i3_i8_va);
    try std.testing.expectEqual(@as(u64, 0x1000_0000 + 640), descs[0].inv_col_scale_va);
}

test "sliceRowShardedHi2Blob and sliceKShardedHi2Blob preserve K-first layout and TP geometry" {
    const allocator = std.testing.allocator;
    const r_total: u32 = 8;
    const k_pad: u32 = 1152;
    const row_nbits = [_]u8{ 3, 4, 2, 3, 4, 2, 3, 4 };
    var row_scales: [r_total]u16 = undefined;
    var col_scales: [k_pad]u16 = undefined;
    for (0..r_total) |r| {
        const rs_f: f16 = @floatFromInt(r + 1);
        row_scales[r] = @bitCast(rs_f);
    }
    for (0..k_pad) |k| {
        const cs_f: f16 = 1.0;
        col_scales[k] = @bitCast(cs_f);
    }
    var co: [r_total + 1]u32 = @splat(0);
    var total_words: usize = 0;
    for (row_nbits, 0..) |nb, r| {
        co[r] = @intCast(total_words);
        total_words += (k_pad * nb) / 32;
    }
    co[r_total] = @intCast(total_words);
    const codes = try allocator.alloc(u32, total_words);
    defer allocator.free(codes);
    for (codes, 0..) |*w, i| w.* = @as(u32, @truncate(i *% 0x0101_0001 +% 0x1234_5678));

    var rep = try hi2.repackHi2Slice(allocator, .{
        .r_total = r_total,
        .k_pad = k_pad,
        .codes = codes,
        .code_off = &co,
        .row_scale = &row_scales,
        .row_nbits = &row_nbits,
        .col_scale = &col_scales,
        .row_id_offset = 1152,
    });
    defer rep.deinit();

    const sz = try computeBlobExpertSizes(r_total, k_pad, &row_nbits, true);
    const hdr_total: usize = @intCast(blobHeaderBytes(1));
    const fake_i8_w3 = (k_pad / 32) * 3 * rep.c3_p * 4;
    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(hdr_total + sz.alignedPayloadBytes() + fake_i8_w3));
    defer allocator.free(blob);
    @memset(blob, 0);
    const hp: *Hi2BlobHeader = @ptrCast(blob.ptr);
    hp.* = .{ .num_experts = 1 };
    const rp: *Hi2BlobExpertRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(Hi2BlobHeader)));
    var cur: u64 = hdr_total;
    const legacy_w3_i8_off = cur;
    cur += std.mem.alignForward(u64, @intCast(fake_i8_w3), 64);
    rp.* = .{
        .w_i3_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.w_i3)),
        .w_i4_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.w_i4)),
        .w_i2_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.w_i2)),
        .row_scale_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.row_scale_sorted)),
        .row_id_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.row_id)),
        .inv_col_scale_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.inv_col_scale.?)),
        .cb2_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(&rep.cb2)),
        .cb4_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(&rep.cb4)),
        .w_i3_i8_off = legacy_w3_i8_off,
        .w_i4_i8_off = 0,
        .w_i2_i8_off = 0,
        .row_scale_i8_off = appendBlobAligned64(blob, &cur, std.mem.sliceAsBytes(rep.row_scale_i8)),
        .cb3_pack = rep.cb3_pack,
        .cb2_i8 = rep.cb2_i8,
        .cb3_i8 = rep.cb3_i8,
        .cb4_i8 = rep.cb4_i8,
        .r_total = rep.r_total,
        .c3 = rep.c3,
        .c4 = rep.c4,
        .c2 = rep.c2,
        .k_pad = rep.k_pad,
        .has_inv_col_scale = 1,
    };

    const row_sl = try sliceRowShardedHi2Blob(allocator, blob, 1156, 1160, 4);
    defer allocator.free(row_sl);
    const row_rec: *const Hi2BlobExpertRecord = @ptrCast(@alignCast(row_sl.ptr + @sizeOf(Hi2BlobHeader)));
    try std.testing.expectEqual(@as(u32, 4), row_rec.r_total);
    try std.testing.expectEqual(@as(u32, 1), row_rec.c3);
    try std.testing.expectEqual(@as(u32, 2), row_rec.c4);
    try std.testing.expectEqual(@as(u32, 1), row_rec.c2);
    const rids: [*]const u16 = @ptrCast(@alignCast(row_sl.ptr + @as(usize, @intCast(row_rec.row_id_off))));
    try std.testing.expectEqual(@as(u16, 6), rids[0]);
    try std.testing.expectEqual(@as(u16, 4), rids[1]);
    try std.testing.expectEqual(@as(u16, 7), rids[2]);
    try std.testing.expectEqual(@as(u16, 5), rids[3]);
    const sc4_p: usize = (rep.c4 + 3) & ~@as(u32, 3);
    const dc4_p: usize = (row_rec.c4 + 3) & ~@as(u32, 3);
    const sw4: [*]const u32 = @ptrCast(@alignCast(blob.ptr + @as(usize, @intCast(rp.w_i4_off))));
    const dw4: [*]const u32 = @ptrCast(@alignCast(row_sl.ptr + @as(usize, @intCast(row_rec.w_i4_off))));
    const nw4: usize = k_pad / 8;
    for (0..nw4) |wi| {
        try std.testing.expectEqual(sw4[wi * sc4_p + 2], dw4[wi * dc4_p + 1]);
    }

    const k_sl = try sliceKShardedHi2Blob(allocator, blob, 1152, 4, 3);
    defer allocator.free(k_sl);
    const k_rec: *const Hi2BlobExpertRecord = @ptrCast(@alignCast(k_sl.ptr + @sizeOf(Hi2BlobHeader)));
    try std.testing.expectEqual(@as(u32, 384), k_rec.k_pad);
    try std.testing.expectEqual(rep.r_total, k_rec.r_total);
    const kw4: [*]const u32 = @ptrCast(@alignCast(k_sl.ptr + @as(usize, @intCast(k_rec.w_i4_off))));
    const wi4_lo = 768 / 8;
    for (0..384 / 8) |wi| {
        for (0..rep.c4) |j| {
            try std.testing.expectEqual(sw4[(wi4_lo + wi) * sc4_p + j], kw4[wi * sc4_p + j]);
        }
    }

    const single_b = try stripI8FromHi2Blob(allocator, blob);
    defer allocator.free(single_b);
    try std.testing.expect(single_b.len + fake_i8_w3 <= blob.len);
    var s_descs: [1]abi.Hix2Hi2ExpertDesc = undefined;
    try fillExpertDescsFromBlob(single_b, 0x2000_0000, &s_descs, null, null);
    try std.testing.expectEqual(@as(u64, 0), s_descs[0].w_i3_i8_va);
    try std.testing.expectEqual(@as(u64, 0), s_descs[0].w_i4_i8_va);
    try std.testing.expectEqual(@as(u64, 0), s_descs[0].w_i2_i8_va);
    try std.testing.expect(s_descs[0].row_scale_i8_va != 0);
    const s_rec: *const Hi2BlobExpertRecord = @ptrCast(@alignCast(single_b.ptr + @sizeOf(Hi2BlobHeader)));
    const s_rsi8: [*]const f32 = @ptrCast(@alignCast(single_b.ptr + @as(usize, @intCast(s_rec.row_scale_i8_off))));
    try std.testing.expectEqualSlices(f32, rep.row_scale_i8, s_rsi8[0..r_total]);
    const sw4_single: [*]const u32 = @ptrCast(@alignCast(single_b.ptr + @as(usize, @intCast(s_rec.w_i4_off))));
    for (0..nw4 * sc4_p) |idx| {
        try std.testing.expectEqual(sw4[idx], sw4_single[idx]);
    }
    try std.testing.expect(!hi2BlobHasI8(single_b));
    try std.testing.expect(hi2BlobHasI8(blob));

    const row_single = try sliceRowShardedHi2Blob(allocator, blob, 1156, 1160, 4);
    defer allocator.free(row_single);
    try std.testing.expect(!hi2BlobHasI8(row_single));
    var rs_descs: [1]abi.Hix2Hi2ExpertDesc = undefined;
    try fillExpertDescsFromBlob(row_single, 0x3000_0000, &rs_descs, null, null);
    try std.testing.expectEqual(@as(u64, 0), rs_descs[0].w_i3_i8_va);
    try std.testing.expect(rs_descs[0].row_scale_i8_va != 0);

    const k_single = try sliceKShardedHi2Blob(allocator, blob, 1152, 4, 3);
    defer allocator.free(k_single);
    try std.testing.expect(!hi2BlobHasI8(k_single));
    try fillExpertDescsFromBlob(k_single, 0x4000_0000, &rs_descs, null, null);
    try std.testing.expectEqual(@as(u64, 0), rs_descs[0].w_i4_i8_va);
    try std.testing.expect(rs_descs[0].row_scale_i8_va != 0);
}

test "readNonNegI32 validates alignment and non-negative i32 offsets" {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(i32, buf[0..4], 0, .little);
    std.mem.writeInt(i32, buf[4..8], -1, .little);
    try std.testing.expectEqual(@as(usize, 0), try readNonNegI32(&buf, 0));
    try std.testing.expectError(error.InvalidRowSlice, readNonNegI32(&buf, 1));
    try std.testing.expectError(error.InvalidRowSlice, readNonNegI32(&buf, 2));
}

// ---------------------------------------------------------------------------
// HI2 v6.0 (HI2BLOB3) Safetensors measurement, packing, and descriptor fill
// ---------------------------------------------------------------------------

fn readU32TensorAlloc(allocator: std.mem.Allocator, res: SafetensorsDir.LookupResult) ![]u32 {
    const n = res.meta.numel();
    if (res.bytes.len < n * 4) return error.LengthMismatch;
    const out = try allocator.alloc(u32, n);
    for (0..n) |i| {
        out[i] = std.mem.readInt(u32, res.bytes[i * 4 ..][0..4], .little);
    }
    return out;
}

pub fn fillV6DescsFromBlob(
    blob_bytes: []const u8,
    base_va: u64,
    out_descs: []abi.Hix2Hi2V6Desc,
) !void {
    const hdr = try hi2_v6.parseBlobHeader(blob_bytes);
    if (hdr.num_slices != out_descs.len) return error.LengthMismatch;
    const is_soa = (hdr.flags & hi2_v6.BLOB_FLAG_SOA) != 0;
    const has_cb3 = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_CB3) != 0;
    const outer_svh = (hdr.flags & hi2_v6.BLOB_FLAG_OUTER_SVH) != 0;
    const has_blk_scale = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_BLK_SCALE) != 0;
    const apply_rs = (!outer_svh) or (hdr.rot_out <= 1);
    var desc_flags: u32 = hdr.flags;
    if (apply_rs) desc_flags |= abi.HIX2_HI2V6_FLAG_APPLY_RS;

    const n_rt: usize = hdr.r_slice / hi2_v6.TILE_H_V6;
    const n_kt: usize = hdr.k_pad / hi2_v6.TILE_W_V6;
    const tiles_per_slice: usize = n_rt * n_kt;
    const n_blk_k: usize = if (has_blk_scale) hdr.k_pad / hdr.blk_k else 0;
    const cb3_pct: u16 = if (hdr.uniform_cid >= 0) hi2_v6.CODES_V6[@intCast(hdr.uniform_cid)].cb_pct else 100;
    const default_cb3 = hi2_v6.packCb3PairWords(null, null, cb3_pct);
    const cb3_ptr: ?[*]const u32 = if (has_cb3) @ptrCast(@alignCast(blob_bytes.ptr + hdr.cb3_words_off)) else null;
    const sco_ptr: ?[*]const u64 = if (!is_soa) @ptrCast(@alignCast(blob_bytes.ptr + hdr.slice_codes_off_off)) else null;

    for (0..out_descs.len) |s| {
        const codes_va: u64 = if (is_soa)
            base_va + hdr.codes_off + @as(u64, s * tiles_per_slice * hdr.n_words) * 4
        else
            base_va + hdr.codes_off + sco_ptr.?[s] * 4;
        const tile_off_va: u64 = if (is_soa)
            0
        else
            base_va + hdr.tile_off_off + @as(u64, s * (tiles_per_slice + 1)) * 4;
        const tile_cid_va: u64 = if (is_soa)
            0
        else
            base_va + hdr.tile_cid_off + @as(u64, s * tiles_per_slice);
        const blk_scale_va: u64 = if (has_blk_scale)
            base_va + hdr.blk_scale_off + @as(u64, s * hdr.r_slice * n_blk_k) * 2
        else
            0;
        const cb4 = if (cb3_ptr) |p| p[s * 4 ..][0..4].* else default_cb3;

        out_descs[s] = .{
            .codes_va = codes_va,
            .tile_off_va = tile_off_va,
            .tile_cid_va = tile_cid_va,
            .row_scale_va = base_va + hdr.row_scale_off + @as(u64, s * hdr.r_slice) * 4,
            .cb3_a_words = .{ cb4[0], cb4[1] },
            .cb3_b_words = .{ cb4[2], cb4[3] },
            .r_total = hdr.r_slice,
            .k_cols = hdr.k_pad,
            .uniform_cid = hdr.uniform_cid,
            .n_words = hdr.n_words,
            .rot_in = hdr.rot_in,
            .rot_out = hdr.rot_out,
            .flags = desc_flags,
            .col_off = hdr.col_off,
            .row_off = hdr.row_off,
            .col_seed = hdr.col_seed,
            .row_seed = hdr.row_seed,
            .blk_scale_va = blk_scale_va,
            .blk_k = if (has_blk_scale) hdr.blk_k else 0,
            ._pad = 0,
        };
    }
}

fn inferHi2V6BlkScaleShape(
    bs_res: SafetensorsDir.LookupResult,
    total_rows: usize,
    k_cols: u32,
    rot_in: u16,
    expected_blk_k: u32,
) !u32 {
    if (bs_res.meta.dtype != .f16) return error.UnsupportedDType;
    const shp = bs_res.meta.shapeSlice();
    if (shp.len != 2 or shp[0] != total_rows or shp[1] == 0) return error.ShapeMismatch;
    const n_blk = shp[1];
    if ((k_cols % n_blk) != 0) return error.InvalidHi2V6BlkScale;
    const blk_k: u32 = @intCast(k_cols / n_blk);
    if (blk_k == 0 or rot_in == 0 or (blk_k % rot_in) != 0) return error.InvalidHi2V6BlkScale;
    if (expected_blk_k != 0 and blk_k != expected_blk_k) return error.InvalidHi2V6BlkScale;
    if (bs_res.bytes.len != total_rows * n_blk * 2) return error.LengthMismatch;
    return blk_k;
}

fn readHi2V6BlkScaleAlloc(
    allocator: std.mem.Allocator,
    bs_res: SafetensorsDir.LookupResult,
    total_rows: usize,
    k_cols: u32,
    rot_in: u16,
    expected_blk_k: u32,
) !struct { data: []u16, blk_k: u32 } {
    const blk_k = try inferHi2V6BlkScaleShape(bs_res, total_rows, k_cols, rot_in, expected_blk_k);
    const nel = bs_res.meta.numel();
    const out = try allocator.alloc(u16, nel);
    errdefer allocator.free(out);
    for (0..nel) |i| {
        const bits = std.mem.readInt(u16, bs_res.bytes[i * 2 ..][0..2], .little);
        if (!hi2_v6.isPositiveFiniteF16Bits(bits)) return error.InvalidHi2V6BlkScale;
        out[i] = bits;
    }
    return .{ .data = out, .blk_k = blk_k };
}

const SlimHi2V6Layout = struct {
    tile_code_id: []u8,
    tile_off: []u32,
    n_kt: usize,

    fn deinit(self: *SlimHi2V6Layout, allocator: std.mem.Allocator) void {
        allocator.free(self.tile_code_id);
        allocator.free(self.tile_off);
    }
};

/// Expand a v6.2 slim per-strip `tile_code_id` plane into the per-tile planes
/// the blob builder consumes.  Mirrors `hi2.format_v6.expand_slim_layout_v6`.
fn expandSlimHi2V6Layout(
    allocator: std.mem.Allocator,
    cid_bytes: []const u8,
    codes_words: usize,
    n_rt: usize,
) !SlimHi2V6Layout {
    if (n_rt == 0 or cid_bytes.len != n_rt) return error.LengthMismatch;
    if (codes_words == 0) return error.InvalidHi2V6TileBounds;
    var nws = try allocator.alloc(usize, n_rt);
    defer allocator.free(nws);
    var tot: usize = 0;
    for (cid_bytes, 0..) |cid, i| {
        const spec = try hi2_v6.codeSpec(cid);
        if (spec.n_words == 0) return error.InvalidHi2V6TileBounds;
        nws[i] = spec.n_words;
        tot += spec.n_words;
    }
    if (tot == 0 or (codes_words % tot) != 0) return error.InvalidHi2V6TileBounds;
    const n_kt = codes_words / tot;
    if (n_kt == 0) return error.InvalidHi2V6TileBounds;
    const n_tiles = std.math.mul(usize, n_rt, n_kt) catch return error.InvalidHi2V6TileBounds;

    const tile_code_id = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(tile_code_id);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);

    var word_base: usize = 0;
    for (0..n_rt) |rt| {
        const cid = cid_bytes[rt];
        const nw = nws[rt];
        const base = word_base;
        for (0..n_kt) |kt| {
            const tid = rt * n_kt + kt;
            tile_code_id[tid] = cid;
            const off = base + kt * nw;
            if (off > std.math.maxInt(u32)) return error.InvalidHi2V6TileBounds;
            tile_off[tid] = @intCast(off);
        }
        word_base += nw * n_kt;
    }
    if (word_base != codes_words or word_base > std.math.maxInt(u32)) return error.InvalidHi2V6TileBounds;
    tile_off[n_tiles] = @intCast(word_base);
    return .{ .tile_code_id = tile_code_id, .tile_off = tile_off, .n_kt = n_kt };
}

pub fn measureSingleHi2V6BlobBytes(
    dir: *SafetensorsDir,
    prefix: []const u8,
    rot_in: u16,
    expected_blk_k: u32,
) !u64 {
    var name_buf: [256]u8 = undefined;
    const codes_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_codes", .{prefix}))) orelse return error.MissingHi2Tensor;
    const tc_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_tile_code_id", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rs_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_row_scale", .{prefix}))) orelse return error.MissingHi2Tensor;
    const to_res_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_tile_off", .{prefix}));
    const has_cb3 = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_cb3_a", .{prefix}))) != null or
        (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_cb3_b", .{prefix}))) != null;

    const r_total: u32 = @intCast(rs_res.meta.numel());
    if (r_total == 0 or (r_total % hi2_v6.TILE_H_V6) != 0) return error.InvalidHi2V6Shape;
    const n_rt: usize = r_total / hi2_v6.TILE_H_V6;

    const scratch = std.heap.page_allocator;
    var slim_opt: ?SlimHi2V6Layout = null;
    defer if (slim_opt) |*s| s.deinit(scratch);
    var tile_code_id: []const u8 = tc_res.bytes;
    var total_words: usize = 0;
    var k_cols: u32 = 0;
    if (to_res_opt) |to_res| {
        const n_tiles: usize = tc_res.meta.numel();
        if (n_tiles == 0 or (n_tiles % n_rt) != 0 or to_res.meta.numel() != n_tiles + 1) return error.LengthMismatch;
        k_cols = @intCast((n_tiles / n_rt) * hi2_v6.TILE_W_V6);
        total_words = try readNonNegI32(to_res.bytes, n_tiles);
    } else {
        // Slim container: one code id per 16-row strip, tile offsets derived.
        const codes_words = codes_res.meta.numel();
        const slim = try expandSlimHi2V6Layout(scratch, tc_res.bytes, codes_words, n_rt);
        slim_opt = slim;
        tile_code_id = slim.tile_code_id;
        total_words = codes_words;
        k_cols = @intCast(slim.n_kt * hi2_v6.TILE_W_V6);
    }

    const blk_k: u32 = if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_blk_scale", .{prefix}))) |bs_res|
        try inferHi2V6BlkScaleShape(bs_res, r_total, k_cols, rot_in, expected_blk_k)
    else
        0;

    const layout = try hi2_v6.computeV6BlobLayout(1, r_total, k_cols, tile_code_id, total_words, has_cb3, blk_k);
    return @intCast(layout.total_bytes);
}

const OwnedSingleHi2V6 = struct {
    allocator: std.mem.Allocator,
    r_total: u32,
    k_cols: u32,
    codes: []u32,
    tile_off: []u32,
    tile_code_id: []const u8,
    row_scale: []f32,
    cb3_a_opt: ?[]const i8,
    cb3_b_opt: ?[]const i8,
    blk_scale_opt: ?[]u16,
    blk_k: u32,
    owns_tile_code_id: bool,

    fn deinit(self: *OwnedSingleHi2V6) void {
        if (self.blk_scale_opt) |bs| self.allocator.free(bs);
        if (self.owns_tile_code_id) self.allocator.free(self.tile_code_id);
        self.allocator.free(self.row_scale);
        self.allocator.free(self.tile_off);
        self.allocator.free(self.codes);
    }
};

fn readSingleHi2V6FromDir(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    rot_in: u16,
    expected_blk_k: u32,
) !OwnedSingleHi2V6 {
    var name_buf: [256]u8 = undefined;
    const codes_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_codes", .{prefix}))) orelse return error.MissingHi2Tensor;
    const to_res_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_tile_off", .{prefix}));
    const tc_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_tile_code_id", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rs_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_row_scale", .{prefix}))) orelse return error.MissingHi2Tensor;

    const r_total: u32 = @intCast(rs_res.meta.numel());
    if (r_total == 0 or (r_total % hi2_v6.TILE_H_V6) != 0) return error.InvalidHi2V6Shape;
    const n_rt: usize = r_total / hi2_v6.TILE_H_V6;

    const codes = try readU32TensorAlloc(allocator, codes_res);
    errdefer allocator.free(codes);
    var tile_off: []u32 = undefined;
    var tile_code_id: []const u8 = tc_res.bytes;
    var owns_tile_code_id = false;
    var k_cols: u32 = 0;
    if (to_res_opt) |to_res| {
        const n_tiles: usize = tc_res.meta.numel();
        if (n_tiles == 0 or (n_tiles % n_rt) != 0 or to_res.meta.numel() != n_tiles + 1) return error.LengthMismatch;
        k_cols = @intCast((n_tiles / n_rt) * hi2_v6.TILE_W_V6);
        tile_off = try readU32TensorAlloc(allocator, to_res);
    } else {
        const slim = try expandSlimHi2V6Layout(allocator, tc_res.bytes, codes.len, n_rt);
        tile_off = slim.tile_off;
        tile_code_id = slim.tile_code_id;
        owns_tile_code_id = true;
        k_cols = @intCast(slim.n_kt * hi2_v6.TILE_W_V6);
    }
    errdefer allocator.free(tile_off);
    errdefer if (owns_tile_code_id) allocator.free(tile_code_id);
    const row_scale = try readV5RowScale(allocator, rs_res, 0, r_total);
    errdefer allocator.free(row_scale);

    var blk_scale_opt: ?[]u16 = null;
    var blk_k: u32 = 0;
    errdefer if (blk_scale_opt) |bs| allocator.free(bs);
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_blk_scale", .{prefix}))) |bs_res| {
        const got = try readHi2V6BlkScaleAlloc(allocator, bs_res, r_total, k_cols, rot_in, expected_blk_k);
        blk_scale_opt = got.data;
        blk_k = got.blk_k;
    }

    var cb3_a_opt: ?[]const i8 = null;
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_cb3_a", .{prefix}))) |r| {
        if (r.bytes.len >= 8) cb3_a_opt = @as([*]const i8, @ptrCast(r.bytes.ptr))[0..r.bytes.len];
    }
    var cb3_b_opt: ?[]const i8 = null;
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_cb3_b", .{prefix}))) |r| {
        if (r.bytes.len >= 8) cb3_b_opt = @as([*]const i8, @ptrCast(r.bytes.ptr))[0..r.bytes.len];
    }

    return .{
        .allocator = allocator,
        .r_total = r_total,
        .k_cols = k_cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_code_id,
        .row_scale = row_scale,
        .cb3_a_opt = cb3_a_opt,
        .cb3_b_opt = cb3_b_opt,
        .blk_scale_opt = blk_scale_opt,
        .blk_k = blk_k,
        .owns_tile_code_id = owns_tile_code_id,
    };
}

pub fn packSingleHi2V6BlobFromDir(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    rot_in: u16,
    rot_out: u16,
    outer_svh: bool,
    col_seed: u32,
    row_seed: u32,
    expected_blk_k: u32,
) ![]align(64) u8 {
    var owned = try readSingleHi2V6FromDir(allocator, dir, prefix, rot_in, expected_blk_k);
    defer owned.deinit();

    return try hi2_v6.buildHi2V6Blob(allocator, .{
        .num_slices = 1,
        .r_slice = owned.r_total,
        .k_pad = owned.k_cols,
        .codes = owned.codes,
        .tile_off = owned.tile_off,
        .tile_code_id = owned.tile_code_id,
        .row_scale = owned.row_scale,
        .cb3_a = owned.cb3_a_opt,
        .cb3_b = owned.cb3_b_opt,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .outer_svh = outer_svh,
        .col_seed = col_seed,
        .row_seed = row_seed,
        .blk_scale = owned.blk_scale_opt,
        .blk_k = owned.blk_k,
    });
}

/// Dequantizes a single HI2 v6.0 / v6.1 linear matrix (`<prefix>.hi2v6_*`) to `[r_total, k_cols]` FP16 (`u16`).
pub fn dequantSingleHi2V6FromDirToF16(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    rot_in: u16,
    rot_out: u16,
    outer_svh: bool,
    col_seed: u32,
    row_seed: u32,
    expected_blk_k: u32,
) ![]u16 {
    var owned = try readSingleHi2V6FromDir(allocator, dir, prefix, rot_in, expected_blk_k);
    defer owned.deinit();
    const w_f64 = try hi2_v6.dequantizeLinearV6F64(
        allocator,
        owned.codes,
        owned.tile_off,
        owned.tile_code_id,
        owned.row_scale,
        owned.r_total,
        owned.k_cols,
        .{
            .rot_in = rot_in,
            .rot_out = rot_out,
            .outer_svh = outer_svh,
            .col_seed = col_seed,
            .row_seed = row_seed,
            .cb3_a = if (owned.cb3_a_opt) |a| a[0..8].* else null,
            .cb3_b = if (owned.cb3_b_opt) |b| b[0..8].* else null,
            .blk_scale = owned.blk_scale_opt,
            .blk_k = owned.blk_k,
        },
    );
    defer allocator.free(w_f64);
    const out_f16 = try allocator.alloc(u16, w_f64.len);
    for (w_f64, 0..) |v, i| {
        const h: f16 = @floatCast(v);
        out_f16[i] = @bitCast(h);
    }
    return out_f16;
}

pub fn measureStackedHi2V6MergedPartsBytes(
    dir: *SafetensorsDir,
    prefix: []const u8,
    num_experts: usize,
    num_parts: usize,
    expected_part_rows: usize,
    k_cols: u32,
    rot_in: u16,
    expected_blk_k: u32,
) !u64 {
    if (num_experts == 0 or num_parts == 0) return error.LengthMismatch;
    var name_buf: [256]u8 = undefined;
    const codes_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_codes", .{prefix}))) orelse return error.MissingHi2Tensor;
    const to_res_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_tile_off", .{prefix}));
    const tc_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_tile_code_id", .{prefix}))) orelse return error.MissingHi2Tensor;
    const po_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_part_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    if (po_res.meta.numel() != num_experts * num_parts + 1) return error.LengthMismatch;
    const has_cb3 = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_cb3_a", .{prefix}))) != null or
        (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_cb3_b", .{prefix}))) != null;

    const r_slice: u32 = @intCast(num_parts * expected_part_rows);
    for (0..num_experts) |e| {
        const idx0 = e * num_parts;
        for (0..num_parts) |p| {
            const pa = try readNonNegI32(po_res.bytes, idx0 + p);
            const pb = try readNonNegI32(po_res.bytes, idx0 + p + 1);
            if (pb <= pa or (pb - pa) != expected_part_rows) return error.InvalidRowSlice;
        }
    }
    const blk_k: u32 = if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_blk_scale", .{prefix}))) |bs_res|
        try inferHi2V6BlkScaleShape(bs_res, num_experts * r_slice, k_cols, rot_in, expected_blk_k)
    else
        0;
    const scratch = std.heap.page_allocator;
    var slim_opt: ?SlimHi2V6Layout = null;
    defer if (slim_opt) |*s| s.deinit(scratch);
    var tile_code_id: []const u8 = tc_res.bytes;
    var total_words: usize = 0;
    if (to_res_opt) |to_res| {
        const n_tiles = tc_res.meta.numel();
        if (to_res.meta.numel() != n_tiles + 1) return error.LengthMismatch;
        total_words = try readNonNegI32(to_res.bytes, n_tiles);
    } else {
        const total_rows: usize = @as(usize, num_experts) * r_slice;
        if ((total_rows % hi2_v6.TILE_H_V6) != 0) return error.InvalidHi2V6Shape;
        const n_rt = total_rows / hi2_v6.TILE_H_V6;
        const slim = try expandSlimHi2V6Layout(scratch, tc_res.bytes, codes_res.meta.numel(), n_rt);
        slim_opt = slim;
        if (slim.n_kt * hi2_v6.TILE_W_V6 != k_cols) return error.InvalidHi2V6Shape;
        tile_code_id = slim.tile_code_id;
        total_words = codes_res.meta.numel();
    }
    const layout = try hi2_v6.computeV6BlobLayout(@intCast(num_experts), r_slice, k_cols, tile_code_id, total_words, has_cb3, blk_k);
    return @intCast(layout.total_bytes);
}

pub fn packStackedHi2V6MergedPartsFromDir(
    allocator: std.mem.Allocator,
    dir: *SafetensorsDir,
    prefix: []const u8,
    num_experts: usize,
    num_parts: usize,
    expected_part_rows: usize,
    k_cols: u32,
    rot_in: u16,
    rot_out: u16,
    outer_svh: bool,
    col_seed: u32,
    row_seed: u32,
    expected_blk_k: u32,
) ![]align(64) u8 {
    if (num_experts == 0 or num_parts == 0) return error.LengthMismatch;
    var name_buf: [256]u8 = undefined;
    const codes_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_codes", .{prefix}))) orelse return error.MissingHi2Tensor;
    const to_res_opt = try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_tile_off", .{prefix}));
    const tc_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_tile_code_id", .{prefix}))) orelse return error.MissingHi2Tensor;
    const rs_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_row_scale", .{prefix}))) orelse return error.MissingHi2Tensor;
    const po_res = (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_part_off", .{prefix}))) orelse return error.MissingHi2Tensor;
    if (po_res.meta.numel() != num_experts * num_parts + 1) return error.LengthMismatch;

    const r_slice: u32 = @intCast(num_parts * expected_part_rows);
    for (0..num_experts) |e| {
        const idx0 = e * num_parts;
        for (0..num_parts) |p| {
            const pa = try readNonNegI32(po_res.bytes, idx0 + p);
            const pb = try readNonNegI32(po_res.bytes, idx0 + p + 1);
            if (pb <= pa or (pb - pa) != expected_part_rows) return error.InvalidRowSlice;
        }
    }
    if (rs_res.meta.numel() != num_experts * r_slice) return error.LengthMismatch;

    const codes = try readU32TensorAlloc(allocator, codes_res);
    defer allocator.free(codes);
    var tile_off: []u32 = undefined;
    var tile_code_id: []const u8 = tc_res.bytes;
    var owns_tile_code_id = false;
    if (to_res_opt) |to_res| {
        tile_off = try readU32TensorAlloc(allocator, to_res);
    } else {
        const total_rows: usize = @as(usize, num_experts) * r_slice;
        if ((total_rows % hi2_v6.TILE_H_V6) != 0) return error.InvalidHi2V6Shape;
        const n_rt = total_rows / hi2_v6.TILE_H_V6;
        const slim = try expandSlimHi2V6Layout(allocator, tc_res.bytes, codes.len, n_rt);
        if (slim.n_kt * hi2_v6.TILE_W_V6 != k_cols) {
            allocator.free(slim.tile_code_id);
            allocator.free(slim.tile_off);
            return error.InvalidHi2V6Shape;
        }
        tile_off = slim.tile_off;
        tile_code_id = slim.tile_code_id;
        owns_tile_code_id = true;
    }
    defer allocator.free(tile_off);
    defer if (owns_tile_code_id) allocator.free(tile_code_id);
    const row_scale = try readV5RowScale(allocator, rs_res, 0, num_experts * r_slice);
    defer allocator.free(row_scale);

    var blk_scale_opt: ?[]u16 = null;
    var blk_k: u32 = 0;
    defer if (blk_scale_opt) |bs| allocator.free(bs);
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_blk_scale", .{prefix}))) |bs_res| {
        const got = try readHi2V6BlkScaleAlloc(allocator, bs_res, num_experts * r_slice, k_cols, rot_in, expected_blk_k);
        blk_scale_opt = got.data;
        blk_k = got.blk_k;
    }

    var cb3_a_buf: ?[]i8 = null;
    defer if (cb3_a_buf) |b| allocator.free(b);
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_cb3_a", .{prefix}))) |r| {
        if (r.bytes.len == 8) {
            cb3_a_buf = try allocator.alloc(i8, 8);
            @memcpy(cb3_a_buf.?, @as([*]const i8, @ptrCast(r.bytes.ptr))[0..8]);
        } else if (r.bytes.len == num_experts * num_parts * 8) {
            cb3_a_buf = try allocator.alloc(i8, num_experts * 8);
            for (0..num_experts) |e| {
                const c = (try readCodebookForPart(8, r, num_experts, num_parts, e)).?;
                cb3_a_buf.?[e * 8 ..][0..8].* = c;
            }
        } else {
            return error.IncompatibleMergedCodebooks;
        }
    }
    var cb3_b_buf: ?[]i8 = null;
    defer if (cb3_b_buf) |b| allocator.free(b);
    if (try dir.getTensor(try std.fmt.bufPrint(&name_buf, "{s}.hi2v6_cb3_b", .{prefix}))) |r| {
        if (r.bytes.len == 8) {
            cb3_b_buf = try allocator.alloc(i8, 8);
            @memcpy(cb3_b_buf.?, @as([*]const i8, @ptrCast(r.bytes.ptr))[0..8]);
        } else if (r.bytes.len == num_experts * num_parts * 8) {
            cb3_b_buf = try allocator.alloc(i8, num_experts * 8);
            for (0..num_experts) |e| {
                const c = (try readCodebookForPart(8, r, num_experts, num_parts, e)).?;
                cb3_b_buf.?[e * 8 ..][0..8].* = c;
            }
        } else {
            return error.IncompatibleMergedCodebooks;
        }
    }

    return try hi2_v6.buildHi2V6Blob(allocator, .{
        .num_slices = @intCast(num_experts),
        .r_slice = r_slice,
        .k_pad = k_cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_code_id,
        .row_scale = row_scale,
        .cb3_a = cb3_a_buf,
        .cb3_b = cb3_b_buf,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .outer_svh = outer_svh,
        .col_seed = col_seed,
        .row_seed = row_seed,
        .blk_scale = blk_scale_opt,
        .blk_k = blk_k,
    });
}

test "expandSlimHi2V6Layout matches v6.2 slim derivation" {
    const allocator = std.testing.allocator;
    const cids = [_]u8{ 14, 2, 1 };
    var slim = try expandSlimHi2V6Layout(allocator, &cids, 104, 3);
    defer slim.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), slim.n_kt);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 14, 14, 2, 2, 1, 1 }, slim.tile_code_id);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 16, 32, 52, 72, 88, 104 }, slim.tile_off);

    const uniform = [_]u8{ 1, 1, 1 };
    var u = try expandSlimHi2V6Layout(allocator, &uniform, 96, 3);
    defer u.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2), u.n_kt);
    try std.testing.expectEqualSlices(u8, &[_]u8{ 1, 1, 1, 1, 1, 1 }, u.tile_code_id);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 16, 32, 48, 64, 80, 96 }, u.tile_off);

    const bad_id = [_]u8{200};
    try std.testing.expectError(error.UnknownHi2V6CodeId, expandSlimHi2V6Layout(allocator, &bad_id, 16, 1));
    const one = [_]u8{1};
    try std.testing.expectError(error.InvalidHi2V6TileBounds, expandSlimHi2V6Layout(allocator, &one, 17, 1));
}

test "inferHi2V6BlkScaleShape and readHi2V6BlkScaleAlloc validate v6.1 blk_scale" {
    const allocator = std.testing.allocator;
    const sf_mod = @import("safetensors.zig");
    // 16 rows x 2 blocks (K = 256, blk_k = 128, rot_in = 128)
    var valid_bytes: [16 * 2 * 2]u8 = undefined;
    for (0..32) |i| {
        std.mem.writeInt(u16, valid_bytes[i * 2 ..][0..2], 0x3C00, .little); // 1.0 in f16
    }
    var meta = sf_mod.TensorMeta{
        .name = @constCast("w.hi2v6_blk_scale"),
        .dtype = .f16,
        .shape = .{ 16, 2, 0, 0, 0, 0, 0, 0 },
        .ndim = 2,
        .data_off_start = 0,
        .data_off_end = valid_bytes.len,
    };
    const valid_res = SafetensorsDir.LookupResult{ .meta = &meta, .bytes = &valid_bytes };
    try std.testing.expectEqual(@as(u32, 128), try inferHi2V6BlkScaleShape(valid_res, 16, 256, 128, 0));
    try std.testing.expectEqual(@as(u32, 128), try inferHi2V6BlkScaleShape(valid_res, 16, 256, 128, 128));
    const got = try readHi2V6BlkScaleAlloc(allocator, valid_res, 16, 256, 128, 128);
    defer allocator.free(got.data);
    try std.testing.expectEqual(@as(u32, 128), got.blk_k);
    try std.testing.expectEqual(@as(usize, 32), got.data.len);

    // Mismatched expected_blk_k
    try std.testing.expectError(error.InvalidHi2V6BlkScale, inferHi2V6BlkScaleShape(valid_res, 16, 256, 128, 256));
    // Non-multiple of rot_in (blk_k=128 vs rot_in=256)
    try std.testing.expectError(error.InvalidHi2V6BlkScale, inferHi2V6BlkScaleShape(valid_res, 16, 256, 256, 0));
    // K not divisible by n_blk
    try std.testing.expectError(error.InvalidHi2V6BlkScale, inferHi2V6BlkScaleShape(valid_res, 16, 272, 128, 0));

    // Wrong dtype
    meta.dtype = .f32;
    try std.testing.expectError(error.UnsupportedDType, inferHi2V6BlkScaleShape(valid_res, 16, 256, 128, 0));
    meta.dtype = .f16;

    // Wrong row count / ndim
    try std.testing.expectError(error.ShapeMismatch, inferHi2V6BlkScaleShape(valid_res, 32, 256, 128, 0));
    meta.ndim = 1;
    try std.testing.expectError(error.ShapeMismatch, inferHi2V6BlkScaleShape(valid_res, 16, 256, 128, 0));
    meta.ndim = 2;

    // Non-positive / non-finite values: 0.0, -1.0, +inf, NaN
    const bad_bits = [_]u16{ 0x0000, 0xBC00, 0x7C00, 0x7E00 };
    for (bad_bits) |bits| {
        std.mem.writeInt(u16, valid_bytes[0..2], bits, .little);
        try std.testing.expectError(error.InvalidHi2V6BlkScale, readHi2V6BlkScaleAlloc(allocator, valid_res, 16, 256, 128, 128));
    }
}
