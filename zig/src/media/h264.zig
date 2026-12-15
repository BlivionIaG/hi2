//! Software H.264 / AVC decoder (ITU-T H.264), std-only, single file.
//!
//! Scope: progressive 8-bit 4:2:0 streams of the Baseline, Constrained Baseline, Main and High profiles
//! (also the 8-bit 4:2:0 subset of High 10/4:2:2/4:4:4 profile ids). I/P/B slices, CAVLC and CABAC,
//! multiple reference frames, reference list modification, MMCO and sliding window marking, long-term
//! references, POC types 0/1/2 with display-order output (bumping), spatial and temporal direct
//! prediction, explicit and implicit weighted prediction, 8x8 transform with SPS/PPS scaling matrices,
//! I_PCM, constrained intra prediction, the in-loop deblocking filter (idc 0/1/2, alpha/beta offsets),
//! multiple slices per picture and SPS cropping. The output is bit-exact with the normative decoding
//! process (verified against libavcodec, see the tests at the end of the file).
//!
//! Not supported (error.Unsupported): interlaced coding (field pictures, MBAFF), FMO/ASO (slice
//! groups, arbitrary slice order), redundant slices, data partitioning, SP/SI slices, SVC/MVC NAL
//! units, 4:0:0 / 4:2:2 / 4:4:4, bit depths above 8, lossless transform bypass.
//!
//! Corrupt input never crashes: every read is bounds-checked and errors are returned
//! (error.InvalidData); the decoder stays usable afterwards.
//!
//! Usage:
//!     var dec = Decoder.init(allocator);
//!     defer dec.deinit();
//!     try dec.decodeAnnexB(bytes);           // or dec.feed(nal) per NAL unit, or initFromAvcC + decodeAvcSample
//!     while (dec.nextFrame()) |f| { ... }   // frames in display order; valid until the next decoder call
//!     try dec.flush();                      // end of stream: release the frames still held for reordering
//!     while (dec.nextFrame()) |f| { ... }
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{ Unsupported, InvalidData, OutOfMemory };

// ---------------------------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------------------------

/// 4x4 zigzag scan: scan position -> raster index.
const zigzag4 = [16]u8{ 0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15 };
/// 8x8 zigzag scan: scan position -> raster index.
const zigzag8 = [64]u8{
    0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
};
/// luma4x4BlkIdx -> x, y (in 4x4 block units inside the macroblock).
const blk_x = [16]u8{ 0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3 };
const blk_y = [16]u8{ 0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3 };
/// raster 4x4 index (y*4+x) -> luma4x4BlkIdx
const raster_to_blk = [16]u8{ 0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15 };

const chroma_qp_tab = [52]u8{
    0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
};

const default_scaling4 = [2][16]u8{
    .{ 6, 13, 20, 28, 13, 20, 28, 32, 20, 28, 32, 37, 28, 32, 37, 42 },
    .{ 10, 14, 20, 24, 14, 20, 24, 27, 20, 24, 27, 30, 24, 27, 30, 34 },
};
const default_scaling8 = [2][64]u8{
    .{
        6,  10, 13, 16, 18, 23, 25, 27, 10, 11, 16, 18, 23, 25, 27, 29,
        13, 16, 18, 23, 25, 27, 29, 31, 16, 18, 23, 25, 27, 29, 31, 33,
        18, 23, 25, 27, 29, 31, 33, 36, 23, 25, 27, 29, 31, 33, 36, 38,
        25, 27, 29, 31, 33, 36, 38, 40, 27, 29, 31, 33, 36, 38, 40, 42,
    },
    .{
        9,  13, 15, 17, 19, 21, 22, 24, 13, 13, 17, 19, 21, 22, 24, 25,
        15, 17, 19, 21, 22, 24, 25, 27, 17, 19, 21, 22, 24, 25, 27, 28,
        19, 21, 22, 24, 25, 27, 28, 30, 21, 22, 24, 25, 27, 28, 30, 32,
        22, 24, 25, 27, 28, 30, 32, 33, 24, 25, 27, 28, 30, 32, 33, 35,
    },
};
const flat16: [64]u8 = @splat(16);

const norm4 = [6][3]u8{ .{ 10, 16, 13 }, .{ 11, 18, 14 }, .{ 13, 20, 16 }, .{ 14, 23, 18 }, .{ 16, 25, 20 }, .{ 18, 29, 23 } };
const norm8 = [6][6]u8{
    .{ 20, 18, 32, 19, 25, 24 }, .{ 22, 19, 35, 21, 28, 26 }, .{ 26, 23, 42, 24, 33, 31 },
    .{ 28, 25, 45, 26, 35, 33 }, .{ 32, 28, 51, 30, 40, 38 }, .{ 36, 32, 58, 34, 46, 43 },
};

fn norm4Idx(i: usize, j: usize) usize {
    if (i % 2 == 0 and j % 2 == 0) return 0;
    if (i % 2 == 1 and j % 2 == 1) return 1;
    return 2;
}
fn norm8Idx(i: usize, j: usize) usize {
    if (i % 4 == 0 and j % 4 == 0) return 0;
    if (i % 2 == 1 and j % 2 == 1) return 1;
    if (i % 4 == 2 and j % 4 == 2) return 2;
    if ((i % 4 == 0 and j % 2 == 1) or (i % 2 == 1 and j % 4 == 0)) return 3;
    if ((i % 4 == 0 and j % 4 == 2) or (i % 4 == 2 and j % 4 == 0)) return 4;
    return 5;
}

const golomb_to_intra_cbp = [48]u8{
    47, 31, 15, 0,  23, 27, 29, 30, 7,  11, 13, 14, 39, 43, 45, 46,
    16, 3,  5,  10, 12, 19, 21, 26, 28, 35, 37, 42, 44, 1,  2,  4,
    8,  17, 18, 20, 24, 6,  9,  22, 25, 32, 33, 34, 36, 40, 38, 41,
};
const golomb_to_inter_cbp = [48]u8{
    0,  16, 1,  2,  4,  8,  32, 3,  5,  10, 12, 15, 47, 7,  11, 13,
    14, 6,  9,  31, 35, 37, 42, 44, 33, 34, 36, 40, 39, 43, 45, 46,
    17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
};

// Partition description. pred bits: 1 = list 0, 2 = list 1.
const Shape = enum(u8) { p16x16, p16x8, p8x16, p8x8 };
const BType = struct { shape: Shape, p0: u8, p1: u8 };
const b_mb_types = [23]BType{
    .{ .shape = .p16x16, .p0 = 0, .p1 = 0 }, // direct (handled separately)
    .{ .shape = .p16x16, .p0 = 1, .p1 = 0 },
    .{ .shape = .p16x16, .p0 = 2, .p1 = 0 },
    .{ .shape = .p16x16, .p0 = 3, .p1 = 0 },
    .{ .shape = .p16x8, .p0 = 1, .p1 = 1 },
    .{ .shape = .p8x16, .p0 = 1, .p1 = 1 },
    .{ .shape = .p16x8, .p0 = 2, .p1 = 2 },
    .{ .shape = .p8x16, .p0 = 2, .p1 = 2 },
    .{ .shape = .p16x8, .p0 = 1, .p1 = 2 },
    .{ .shape = .p8x16, .p0 = 1, .p1 = 2 },
    .{ .shape = .p16x8, .p0 = 2, .p1 = 1 },
    .{ .shape = .p8x16, .p0 = 2, .p1 = 1 },
    .{ .shape = .p16x8, .p0 = 1, .p1 = 3 },
    .{ .shape = .p8x16, .p0 = 1, .p1 = 3 },
    .{ .shape = .p16x8, .p0 = 2, .p1 = 3 },
    .{ .shape = .p8x16, .p0 = 2, .p1 = 3 },
    .{ .shape = .p16x8, .p0 = 3, .p1 = 1 },
    .{ .shape = .p8x16, .p0 = 3, .p1 = 1 },
    .{ .shape = .p16x8, .p0 = 3, .p1 = 2 },
    .{ .shape = .p8x16, .p0 = 3, .p1 = 2 },
    .{ .shape = .p16x8, .p0 = 3, .p1 = 3 },
    .{ .shape = .p8x16, .p0 = 3, .p1 = 3 },
    .{ .shape = .p8x8, .p0 = 0, .p1 = 0 },
};
/// Sub-macroblock partition: 0 = 8x8, 1 = 8x4, 2 = 4x8, 3 = 4x4.
const SubType = struct { part: u8, pred: u8, direct: bool = false };
const b_sub_types = [13]SubType{
    .{ .part = 0, .pred = 3, .direct = true },
    .{ .part = 0, .pred = 1 }, .{ .part = 0, .pred = 2 }, .{ .part = 0, .pred = 3 },
    .{ .part = 1, .pred = 1 }, .{ .part = 2, .pred = 1 }, .{ .part = 1, .pred = 2 },
    .{ .part = 2, .pred = 2 }, .{ .part = 1, .pred = 3 }, .{ .part = 2, .pred = 3 },
    .{ .part = 3, .pred = 1 }, .{ .part = 3, .pred = 2 }, .{ .part = 3, .pred = 3 },
};
const sub_part_count = [4]u8{ 1, 2, 2, 4 };

// ---------------------------------------------------------------------------------------------
// Bit reader (RBSP, emulation prevention already removed). Reads past the end return zero bits;
// callers check `overrun()` at syntax checkpoints, so corrupt data can never index out of bounds.
// ---------------------------------------------------------------------------------------------

const BitReader = struct {
    data: []const u8,
    pos: usize = 0,
    end: usize,

    fn init(data: []const u8) BitReader {
        return .{ .data = data, .end = data.len * 8 };
    }

    inline fn peek32(self: *const BitReader) u32 {
        const byte = self.pos >> 3;
        var v: u64 = 0;
        if (byte + 8 <= self.data.len) {
            v = std.mem.readInt(u64, self.data[byte..][0..8], .big);
        } else {
            var i: usize = 0;
            while (i < 8) : (i += 1) {
                v <<= 8;
                if (byte + i < self.data.len) v |= self.data[byte + i];
            }
        }
        const sh: u6 = @intCast(self.pos & 7);
        return @truncate((v << sh) >> 32);
    }

    inline fn bits(self: *BitReader, n: u32) u32 {
        if (n == 0) return 0;
        const v = self.peek32() >> @as(u5, @intCast(32 - n));
        self.pos += n;
        return v;
    }

    inline fn bit(self: *BitReader) u32 {
        return self.bits(1);
    }

    inline fn flag(self: *BitReader) bool {
        return self.bits(1) != 0;
    }

    fn ue(self: *BitReader) Error!u32 {
        const p = self.peek32();
        if (p == 0) return error.InvalidData;
        const lz: u32 = @clz(p);
        if (lz < 16) {
            const len = 2 * lz + 1;
            const v = p >> @as(u5, @intCast(32 - len));
            self.pos += len;
            return v - 1;
        }
        self.pos += lz;
        const v: u64 = self.bits(lz + 1);
        return @intCast(v - 1);
    }

    fn ueMax(self: *BitReader, max: u32) Error!u32 {
        const v = try self.ue();
        if (v > max) return error.InvalidData;
        return v;
    }

    fn se(self: *BitReader) Error!i32 {
        const k = try self.ue();
        const m: i64 = @as(i64, k >> 1) + (k & 1);
        const v: i64 = if (k & 1 == 1) m else -m;
        if (v > std.math.maxInt(i32) or v < std.math.minInt(i32)) return error.InvalidData;
        return @intCast(v);
    }

    fn seRange(self: *BitReader, lo: i32, hi: i32) Error!i32 {
        const v = try self.se();
        if (v < lo or v > hi) return error.InvalidData;
        return v;
    }

    inline fn overrun(self: *const BitReader) bool {
        return self.pos > self.end;
    }

    fn byteAligned(self: *const BitReader) bool {
        return self.pos & 7 == 0;
    }
};

/// Bit position of the rbsp_stop_one_bit (the last set bit), or 0 when there is none.
fn rbspStopBit(data: []const u8) usize {
    var i = data.len;
    while (i > 0) {
        i -= 1;
        const b = data[i];
        if (b != 0) return i * 8 + 7 - @as(usize, @ctz(b));
    }
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Parameter sets
// ---------------------------------------------------------------------------------------------

const Sps = struct {
    profile_idc: u8 = 0,
    level_idc: u8 = 0,
    log2_max_frame_num: u5 = 4,
    poc_type: u32 = 0,
    log2_max_poc_lsb: u5 = 4,
    delta_pic_order_always_zero: bool = false,
    offset_for_non_ref_pic: i32 = 0,
    offset_for_top_to_bottom: i32 = 0,
    num_ref_frames_in_poc_cycle: u32 = 0,
    offset_for_ref_frame: [256]i32 = undefined,
    max_num_ref_frames: u32 = 0,
    gaps_allowed: bool = false,
    mb_width: u32 = 0,
    mb_height: u32 = 0,
    frame_mbs_only: bool = true,
    mbaff: bool = false,
    direct_8x8_inference: bool = true,
    crop_left: u32 = 0,
    crop_right: u32 = 0,
    crop_top: u32 = 0,
    crop_bottom: u32 = 0,
    scaling_present: bool = false,
    scaling4: [6][16]u8 = undefined,
    scaling8: [2][64]u8 = undefined,
    // VUI
    full_range: bool = false,
    matrix_coefficients: u8 = 2,
    has_reorder_info: bool = false,
    max_num_reorder_frames: u32 = 0,
    max_dec_frame_buffering: u32 = 0,
};

const Pps = struct {
    sps_id: u32 = 0,
    cabac: bool = false,
    bottom_field_pic_order_present: bool = false,
    num_ref_idx_default: [2]u32 = .{ 1, 1 },
    weighted_pred: bool = false,
    weighted_bipred_idc: u32 = 0,
    pic_init_qp: i32 = 26,
    chroma_qp_offset: [2]i32 = .{ 0, 0 },
    deblocking_control: bool = false,
    constrained_intra: bool = false,
    redundant_pic_cnt_present: bool = false,
    transform_8x8: bool = false,
    scaling4: [6][16]u8 = undefined,
    scaling8: [2][64]u8 = undefined,
};

fn parseScalingList(br: *BitReader, out: []u8, default_list: []const u8, fallback: []const u8) Error!void {
    const n = out.len;
    if (!br.flag()) {
        @memcpy(out, fallback);
        return;
    }
    const scan: []const u8 = if (n == 16) &zigzag4 else &zigzag8;
    var last: i32 = 8;
    var next: i32 = 8;
    for (0..n) |j| {
        if (next != 0) {
            const delta = try br.seRange(-128, 127);
            next = @mod(last + delta + 256, 256);
            if (j == 0 and next == 0) {
                @memcpy(out, default_list);
                return;
            }
        }
        const v: i32 = if (next == 0) last else next;
        out[scan[j]] = @intCast(v);
        last = v;
    }
}

fn parseHrd(br: *BitReader) Error!void {
    const cnt = try br.ueMax(31);
    _ = br.bits(8);
    for (0..cnt + 1) |_| {
        _ = try br.ue();
        _ = try br.ue();
        _ = br.bit();
    }
    _ = br.bits(20);
}

fn parseVui(br: *BitReader, sps: *Sps) Error!void {
    if (br.flag()) { // aspect_ratio_info_present
        if (br.bits(8) == 255) _ = br.bits(32);
    }
    if (br.flag()) _ = br.bit(); // overscan
    if (br.flag()) { // video_signal_type_present
        _ = br.bits(3);
        sps.full_range = br.flag();
        if (br.flag()) {
            _ = br.bits(8);
            _ = br.bits(8);
            sps.matrix_coefficients = @intCast(br.bits(8));
        }
    }
    if (br.flag()) { // chroma_loc_info
        _ = try br.ue();
        _ = try br.ue();
    }
    if (br.flag()) { // timing_info
        _ = br.bits(32);
        _ = br.bits(32);
        _ = br.bit();
    }
    const nal_hrd = br.flag();
    if (nal_hrd) try parseHrd(br);
    const vcl_hrd = br.flag();
    if (vcl_hrd) try parseHrd(br);
    if (nal_hrd or vcl_hrd) _ = br.bit(); // low_delay_hrd_flag
    _ = br.bit(); // pic_struct_present
    if (br.flag()) { // bitstream_restriction
        _ = br.bit();
        _ = try br.ue();
        _ = try br.ue();
        _ = try br.ue();
        _ = try br.ue();
        const reorder = try br.ue();
        const dfb = try br.ue();
        if (!br.overrun() and reorder <= 16) {
            sps.has_reorder_info = true;
            sps.max_num_reorder_frames = reorder;
            sps.max_dec_frame_buffering = dfb;
        }
    }
}

fn parseSps(br: *BitReader, sps: *Sps) Error!u32 {
    sps.* = .{};
    sps.profile_idc = @intCast(br.bits(8));
    _ = br.bits(8); // constraint flags
    sps.level_idc = @intCast(br.bits(8));
    const id = try br.ueMax(31);
    switch (sps.profile_idc) {
        66, 77, 88 => {},
        100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135 => {
            const chroma_format_idc = try br.ueMax(3);
            if (chroma_format_idc == 3) _ = br.bit();
            const bdl = try br.ue();
            const bdc = try br.ue();
            const bypass = br.flag();
            if (chroma_format_idc != 1 or bdl != 0 or bdc != 0 or bypass) return error.Unsupported;
            sps.scaling_present = br.flag();
            if (sps.scaling_present) {
                try parseScalingList(br, &sps.scaling4[0], &default_scaling4[0], &default_scaling4[0]);
                try parseScalingList(br, &sps.scaling4[1], &default_scaling4[0], &sps.scaling4[0]);
                try parseScalingList(br, &sps.scaling4[2], &default_scaling4[0], &sps.scaling4[1]);
                try parseScalingList(br, &sps.scaling4[3], &default_scaling4[1], &default_scaling4[1]);
                try parseScalingList(br, &sps.scaling4[4], &default_scaling4[1], &sps.scaling4[3]);
                try parseScalingList(br, &sps.scaling4[5], &default_scaling4[1], &sps.scaling4[4]);
                try parseScalingList(br, &sps.scaling8[0], &default_scaling8[0], &default_scaling8[0]);
                try parseScalingList(br, &sps.scaling8[1], &default_scaling8[1], &default_scaling8[1]);
            }
        },
        else => return error.Unsupported,
    }
    if (!sps.scaling_present) {
        for (&sps.scaling4) |*l| @memcpy(l, flat16[0..16]);
        for (&sps.scaling8) |*l| @memcpy(l, flat16[0..64]);
    }
    sps.log2_max_frame_num = @intCast((try br.ueMax(12)) + 4);
    sps.poc_type = try br.ueMax(2);
    if (sps.poc_type == 0) {
        sps.log2_max_poc_lsb = @intCast((try br.ueMax(12)) + 4);
    } else if (sps.poc_type == 1) {
        sps.delta_pic_order_always_zero = br.flag();
        sps.offset_for_non_ref_pic = try br.se();
        sps.offset_for_top_to_bottom = try br.se();
        sps.num_ref_frames_in_poc_cycle = try br.ueMax(255);
        for (0..sps.num_ref_frames_in_poc_cycle) |i| sps.offset_for_ref_frame[i] = try br.se();
    }
    sps.max_num_ref_frames = try br.ueMax(16);
    sps.gaps_allowed = br.flag();
    sps.mb_width = (try br.ueMax(1023)) + 1;
    const map_units = (try br.ueMax(1023)) + 1;
    sps.frame_mbs_only = br.flag();
    sps.mb_height = if (sps.frame_mbs_only) map_units else map_units * 2;
    if (!sps.frame_mbs_only) sps.mbaff = br.flag();
    sps.direct_8x8_inference = br.flag();
    if (br.flag()) { // frame_cropping
        const cl = try br.ue();
        const cr = try br.ue();
        const ct = try br.ue();
        const cb = try br.ue();
        const unit_y: u64 = if (sps.frame_mbs_only) 2 else 4;
        if (@as(u64, cl) * 2 + @as(u64, cr) * 2 >= @as(u64, sps.mb_width) * 16 or
            @as(u64, ct) * unit_y + @as(u64, cb) * unit_y >= @as(u64, sps.mb_height) * 16)
            return error.InvalidData;
        sps.crop_left = cl * 2;
        sps.crop_right = cr * 2;
        sps.crop_top = ct * @as(u32, @intCast(unit_y));
        sps.crop_bottom = cb * @as(u32, @intCast(unit_y));
    }
    if (br.flag()) parseVui(br, sps) catch {}; // a broken VUI is not fatal
    if (@as(u64, sps.mb_width) * sps.mb_height > 139264) return error.Unsupported;
    if (br.overrun()) return error.InvalidData;
    return id;
}

fn parsePps(br: *BitReader, pps: *Pps, spss: []const ?*Sps, stop_bit: usize) Error!u32 {
    pps.* = .{};
    const id = try br.ueMax(255);
    pps.sps_id = try br.ueMax(31);
    const sps = spss[pps.sps_id] orelse return error.InvalidData;
    pps.cabac = br.flag();
    pps.bottom_field_pic_order_present = br.flag();
    const num_slice_groups = (try br.ue()) + 1;
    if (num_slice_groups > 1) return error.Unsupported; // FMO
    pps.num_ref_idx_default[0] = (try br.ueMax(31)) + 1;
    pps.num_ref_idx_default[1] = (try br.ueMax(31)) + 1;
    pps.weighted_pred = br.flag();
    pps.weighted_bipred_idc = br.bits(2);
    if (pps.weighted_bipred_idc > 2) return error.InvalidData;
    pps.pic_init_qp = 26 + try br.seRange(-26, 25);
    _ = try br.seRange(-26, 25); // pic_init_qs
    pps.chroma_qp_offset[0] = try br.seRange(-12, 12);
    pps.chroma_qp_offset[1] = pps.chroma_qp_offset[0];
    pps.deblocking_control = br.flag();
    pps.constrained_intra = br.flag();
    pps.redundant_pic_cnt_present = br.flag();
    pps.scaling4 = sps.scaling4;
    pps.scaling8 = sps.scaling8;
    if (br.pos < stop_bit) {
        pps.transform_8x8 = br.flag();
        if (br.flag()) { // pic_scaling_matrix_present
            const fb4a: []const u8 = if (sps.scaling_present) &sps.scaling4[0] else &default_scaling4[0];
            const fb4b: []const u8 = if (sps.scaling_present) &sps.scaling4[3] else &default_scaling4[1];
            const fb8a: []const u8 = if (sps.scaling_present) &sps.scaling8[0] else &default_scaling8[0];
            const fb8b: []const u8 = if (sps.scaling_present) &sps.scaling8[1] else &default_scaling8[1];
            var l4: [6][16]u8 = undefined;
            try parseScalingList(br, &l4[0], &default_scaling4[0], fb4a);
            try parseScalingList(br, &l4[1], &default_scaling4[0], &l4[0]);
            try parseScalingList(br, &l4[2], &default_scaling4[0], &l4[1]);
            try parseScalingList(br, &l4[3], &default_scaling4[1], fb4b);
            try parseScalingList(br, &l4[4], &default_scaling4[1], &l4[3]);
            try parseScalingList(br, &l4[5], &default_scaling4[1], &l4[4]);
            pps.scaling4 = l4;
            if (pps.transform_8x8) {
                try parseScalingList(br, &pps.scaling8[0], &default_scaling8[0], fb8a);
                try parseScalingList(br, &pps.scaling8[1], &default_scaling8[1], fb8b);
            }
        }
        pps.chroma_qp_offset[1] = try br.seRange(-12, 12);
    }
    if (br.overrun()) return error.InvalidData;
    return id;
}

// ---------------------------------------------------------------------------------------------
// CABAC arithmetic decoding engine (9.3.1.2 / 9.3.3.2). `value` holds the 9-bit codIOffset plus
// 7 look-ahead bits; reading past the end of the slice data feeds zero bits.
// ---------------------------------------------------------------------------------------------

const renorm_tab = [32]u8{ 6, 5, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 };

const Cabac = struct {
    data: []const u8,
    pos: usize,
    value: u32,
    range: u32,
    bits_needed: i32,
    state: [460]u8, // (pStateIdx << 1) | valMPS

    inline fn nextByte(self: *Cabac) u32 {
        if (self.pos < self.data.len) {
            const b = self.data[self.pos];
            self.pos += 1;
            return b;
        }
        self.pos += 1; // counts as consumed so that overrun can be detected
        return 0;
    }

    fn initEngine(self: *Cabac, data: []const u8, start: usize) void {
        self.data = data;
        self.pos = start;
        self.range = 510;
        self.bits_needed = 8;
        self.value = 0;
        self.value = self.nextByte() << 8;
        self.bits_needed -= 8;
        self.value |= self.nextByte();
        self.bits_needed -= 8;
    }

    fn initContexts(self: *Cabac, slice_type: SliceType, cabac_init_idc: u32, qp: i32) void {
        const tab: *const [460][2]i8 = if (slice_type == .I) &cabac_init_I else switch (cabac_init_idc) {
            0 => &cabac_init_PB0,
            1 => &cabac_init_PB1,
            else => &cabac_init_PB2,
        };
        const q = std.math.clamp(qp, 0, 51);
        for (0..460) |i| {
            const m: i32 = tab[i][0];
            const n: i32 = tab[i][1];
            const pre = std.math.clamp(((m * q) >> 4) + n, 1, 126);
            if (pre <= 63) {
                self.state[i] = @intCast((63 - pre) << 1);
            } else {
                self.state[i] = @intCast(((pre - 64) << 1) | 1);
            }
        }
    }

    inline fn decision(self: *Cabac, ctx: usize) u32 {
        const s = self.state[ctx];
        const st = s >> 1;
        const mps: u32 = s & 1;
        const lps: u32 = range_lps[st][(self.range >> 6) & 3];
        self.range -= lps;
        const scaled = self.range << 7;
        if (self.value < scaled) {
            // MPS
            const ns: u8 = @min(st + 1, 62);
            self.state[ctx] = (ns << 1) | @as(u8, @intCast(mps));
            if (scaled < (256 << 7)) {
                self.range = scaled >> 6;
                self.value <<= 1;
                self.bits_needed += 1;
                if (self.bits_needed == 0) {
                    self.bits_needed = -8;
                    self.value |= self.nextByte();
                }
            }
            return mps;
        } else {
            self.value -= scaled;
            const nb: u5 = @intCast(renorm_tab[lps >> 3]);
            self.value <<= nb;
            self.range = lps << nb;
            const new_mps: u8 = if (st == 0) @intCast(mps ^ 1) else @intCast(mps);
            self.state[ctx] = (trans_lps[st] << 1) | new_mps;
            self.bits_needed += nb;
            if (self.bits_needed >= 0) {
                self.value |= self.nextByte() << @as(u5, @intCast(self.bits_needed));
                self.bits_needed -= 8;
            }
            return mps ^ 1;
        }
    }

    inline fn bypass(self: *Cabac) u32 {
        self.value <<= 1;
        self.bits_needed += 1;
        if (self.bits_needed >= 0) {
            self.bits_needed = -8;
            self.value |= self.nextByte();
        }
        const scaled = self.range << 7;
        if (self.value >= scaled) {
            self.value -= scaled;
            return 1;
        }
        return 0;
    }

    fn terminate(self: *Cabac) u32 {
        self.range -= 2;
        const scaled = self.range << 7;
        if (self.value >= scaled) return 1;
        if (scaled < (256 << 7)) {
            self.range = scaled >> 6;
            self.value <<= 1;
            self.bits_needed += 1;
            if (self.bits_needed == 0) {
                self.bits_needed = -8;
                self.value |= self.nextByte();
            }
        }
        return 0;
    }

    /// Byte position following the arithmetic code after a terminate bin equal to 1 (for I_PCM).
    fn pcmStart(self: *const Cabac) usize {
        // bits consumed by the normative decoder = 8 * pos + bits_needed + 1 (see init)
        const consumed: i64 = @as(i64, @intCast(self.pos)) * 8 + self.bits_needed + 1;
        return @intCast(@divTrunc(consumed + 7, 8));
    }

    fn overrun(self: *const Cabac) bool {
        return self.pos > self.data.len + 2;
    }
};

const cabac_init_I = [460][2]i8{
    .{ 20, -15 }, .{ 2, 54 }, .{ 3, 74 }, .{ 20, -15 }, .{ 2, 54 }, .{ 3, 74 }, .{ -28, 127 }, .{ -23, 104 }, .{ -6, 53 }, .{ -1, 54 },
    .{ 7, 51 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 },
    .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 },
    .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 },
    .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 },
    .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 },
    .{ 0, 41 }, .{ 0, 63 }, .{ 0, 63 }, .{ 0, 63 }, .{ -9, 83 }, .{ 4, 86 }, .{ 0, 97 }, .{ -7, 72 }, .{ 13, 41 }, .{ 3, 62 },
    .{ 0, 11 }, .{ 1, 55 }, .{ 0, 69 }, .{ -17, 127 }, .{ -13, 102 }, .{ 0, 82 }, .{ -7, 74 }, .{ -21, 107 }, .{ -27, 127 }, .{ -31, 127 },
    .{ -24, 127 }, .{ -18, 95 }, .{ -27, 127 }, .{ -21, 114 }, .{ -30, 127 }, .{ -17, 123 }, .{ -12, 115 }, .{ -16, 122 }, .{ -11, 115 }, .{ -12, 63 },
    .{ -2, 68 }, .{ -15, 84 }, .{ -13, 104 }, .{ -3, 70 }, .{ -8, 93 }, .{ -10, 90 }, .{ -30, 127 }, .{ -1, 74 }, .{ -6, 97 }, .{ -7, 91 },
    .{ -20, 127 }, .{ -4, 56 }, .{ -5, 82 }, .{ -7, 76 }, .{ -22, 125 }, .{ -7, 93 }, .{ -11, 87 }, .{ -3, 77 }, .{ -5, 71 }, .{ -4, 63 },
    .{ -4, 68 }, .{ -12, 84 }, .{ -7, 62 }, .{ -7, 65 }, .{ 8, 61 }, .{ 5, 56 }, .{ -2, 66 }, .{ 1, 64 }, .{ 0, 61 }, .{ -2, 78 },
    .{ 1, 50 }, .{ 7, 52 }, .{ 10, 35 }, .{ 0, 44 }, .{ 11, 38 }, .{ 1, 45 }, .{ 0, 46 }, .{ 5, 44 }, .{ 31, 17 }, .{ 1, 51 },
    .{ 7, 50 }, .{ 28, 19 }, .{ 16, 33 }, .{ 14, 62 }, .{ -13, 108 }, .{ -15, 100 }, .{ -13, 101 }, .{ -13, 91 }, .{ -12, 94 }, .{ -10, 88 },
    .{ -16, 84 }, .{ -10, 86 }, .{ -7, 83 }, .{ -13, 87 }, .{ -19, 94 }, .{ 1, 70 }, .{ 0, 72 }, .{ -5, 74 }, .{ 18, 59 }, .{ -8, 102 },
    .{ -15, 100 }, .{ 0, 95 }, .{ -4, 75 }, .{ 2, 72 }, .{ -11, 75 }, .{ -3, 71 }, .{ 15, 46 }, .{ -13, 69 }, .{ 0, 62 }, .{ 0, 65 },
    .{ 21, 37 }, .{ -15, 72 }, .{ 9, 57 }, .{ 16, 54 }, .{ 0, 62 }, .{ 12, 72 }, .{ 24, 0 }, .{ 15, 9 }, .{ 8, 25 }, .{ 13, 18 },
    .{ 15, 9 }, .{ 13, 19 }, .{ 10, 37 }, .{ 12, 18 }, .{ 6, 29 }, .{ 20, 33 }, .{ 15, 30 }, .{ 4, 45 }, .{ 1, 58 }, .{ 0, 62 },
    .{ 7, 61 }, .{ 12, 38 }, .{ 11, 45 }, .{ 15, 39 }, .{ 11, 42 }, .{ 13, 44 }, .{ 16, 45 }, .{ 12, 41 }, .{ 10, 49 }, .{ 30, 34 },
    .{ 18, 42 }, .{ 10, 55 }, .{ 17, 51 }, .{ 17, 46 }, .{ 0, 89 }, .{ 26, -19 }, .{ 22, -17 }, .{ 26, -17 }, .{ 30, -25 }, .{ 28, -20 },
    .{ 33, -23 }, .{ 37, -27 }, .{ 33, -23 }, .{ 40, -28 }, .{ 38, -17 }, .{ 33, -11 }, .{ 40, -15 }, .{ 41, -6 }, .{ 38, 1 }, .{ 41, 17 },
    .{ 30, -6 }, .{ 27, 3 }, .{ 26, 22 }, .{ 37, -16 }, .{ 35, -4 }, .{ 38, -8 }, .{ 38, -3 }, .{ 37, 3 }, .{ 38, 5 }, .{ 42, 0 },
    .{ 35, 16 }, .{ 39, 22 }, .{ 14, 48 }, .{ 27, 37 }, .{ 21, 60 }, .{ 12, 68 }, .{ 2, 97 }, .{ -3, 71 }, .{ -6, 42 }, .{ -5, 50 },
    .{ -3, 54 }, .{ -2, 62 }, .{ 0, 58 }, .{ 1, 63 }, .{ -2, 72 }, .{ -1, 74 }, .{ -9, 91 }, .{ -5, 67 }, .{ -5, 27 }, .{ -3, 39 },
    .{ -2, 44 }, .{ 0, 46 }, .{ -16, 64 }, .{ -8, 68 }, .{ -10, 78 }, .{ -6, 77 }, .{ -10, 86 }, .{ -12, 92 }, .{ -15, 55 }, .{ -10, 60 },
    .{ -6, 62 }, .{ -4, 65 }, .{ -12, 73 }, .{ -8, 76 }, .{ -7, 80 }, .{ -9, 88 }, .{ -17, 110 }, .{ -11, 97 }, .{ -20, 84 }, .{ -11, 79 },
    .{ -6, 73 }, .{ -4, 74 }, .{ -13, 86 }, .{ -13, 96 }, .{ -11, 97 }, .{ -19, 117 }, .{ -8, 78 }, .{ -5, 33 }, .{ -4, 48 }, .{ -2, 53 },
    .{ -3, 62 }, .{ -13, 71 }, .{ -10, 79 }, .{ -12, 86 }, .{ -13, 90 }, .{ -14, 97 }, .{ 0, 0 }, .{ -6, 93 }, .{ -6, 84 }, .{ -8, 79 },
    .{ 0, 66 }, .{ -1, 71 }, .{ 0, 62 }, .{ -2, 60 }, .{ -2, 59 }, .{ -5, 75 }, .{ -3, 62 }, .{ -4, 58 }, .{ -9, 66 }, .{ -1, 79 },
    .{ 0, 71 }, .{ 3, 68 }, .{ 10, 44 }, .{ -7, 62 }, .{ 15, 36 }, .{ 14, 40 }, .{ 16, 27 }, .{ 12, 29 }, .{ 1, 44 }, .{ 20, 36 },
    .{ 18, 32 }, .{ 5, 42 }, .{ 1, 48 }, .{ 10, 62 }, .{ 17, 46 }, .{ 9, 64 }, .{ -12, 104 }, .{ -11, 97 }, .{ -16, 96 }, .{ -7, 88 },
    .{ -8, 85 }, .{ -7, 85 }, .{ -9, 85 }, .{ -13, 88 }, .{ 4, 66 }, .{ -3, 77 }, .{ -3, 76 }, .{ -6, 76 }, .{ 10, 58 }, .{ -1, 76 },
    .{ -1, 83 }, .{ -7, 99 }, .{ -14, 95 }, .{ 2, 95 }, .{ 0, 76 }, .{ -5, 74 }, .{ 0, 70 }, .{ -11, 75 }, .{ 1, 68 }, .{ 0, 65 },
    .{ -14, 73 }, .{ 3, 62 }, .{ 4, 62 }, .{ -1, 68 }, .{ -13, 75 }, .{ 11, 55 }, .{ 5, 64 }, .{ 12, 70 }, .{ 15, 6 }, .{ 6, 19 },
    .{ 7, 16 }, .{ 12, 14 }, .{ 18, 13 }, .{ 13, 11 }, .{ 13, 15 }, .{ 15, 16 }, .{ 12, 23 }, .{ 13, 23 }, .{ 15, 20 }, .{ 14, 26 },
    .{ 14, 44 }, .{ 17, 40 }, .{ 17, 47 }, .{ 24, 17 }, .{ 21, 21 }, .{ 25, 22 }, .{ 31, 27 }, .{ 22, 29 }, .{ 19, 35 }, .{ 14, 50 },
    .{ 10, 57 }, .{ 7, 63 }, .{ -2, 77 }, .{ -4, 82 }, .{ -3, 94 }, .{ 9, 69 }, .{ -12, 109 }, .{ 36, -35 }, .{ 36, -34 }, .{ 32, -26 },
    .{ 37, -30 }, .{ 44, -32 }, .{ 34, -18 }, .{ 34, -15 }, .{ 40, -15 }, .{ 33, -7 }, .{ 35, -5 }, .{ 33, 0 }, .{ 38, 2 }, .{ 33, 13 },
    .{ 23, 35 }, .{ 13, 58 }, .{ 29, -3 }, .{ 26, 0 }, .{ 22, 30 }, .{ 31, -7 }, .{ 35, -15 }, .{ 34, -3 }, .{ 34, 3 }, .{ 36, -1 },
    .{ 34, 5 }, .{ 32, 11 }, .{ 35, 5 }, .{ 34, 12 }, .{ 39, 11 }, .{ 30, 29 }, .{ 34, 26 }, .{ 29, 39 }, .{ 19, 66 }, .{ 31, 21 },
    .{ 31, 31 }, .{ 25, 50 }, .{ -17, 120 }, .{ -20, 112 }, .{ -18, 114 }, .{ -11, 85 }, .{ -15, 92 }, .{ -14, 89 }, .{ -26, 71 }, .{ -15, 81 },
    .{ -14, 80 }, .{ 0, 68 }, .{ -14, 70 }, .{ -24, 56 }, .{ -23, 68 }, .{ -24, 50 }, .{ -11, 74 }, .{ 23, -13 }, .{ 26, -13 }, .{ 40, -15 },
    .{ 49, -14 }, .{ 44, 3 }, .{ 45, 6 }, .{ 44, 34 }, .{ 33, 54 }, .{ 19, 82 }, .{ -3, 75 }, .{ -1, 23 }, .{ 1, 34 }, .{ 1, 43 },
    .{ 0, 54 }, .{ -2, 55 }, .{ 0, 61 }, .{ 1, 64 }, .{ 0, 68 }, .{ -9, 92 }, .{ -14, 106 }, .{ -13, 97 }, .{ -15, 90 }, .{ -12, 90 },
    .{ -18, 88 }, .{ -10, 73 }, .{ -9, 79 }, .{ -14, 86 }, .{ -10, 73 }, .{ -10, 70 }, .{ -10, 69 }, .{ -5, 66 }, .{ -9, 64 }, .{ -5, 58 },
    .{ 2, 59 }, .{ 21, -10 }, .{ 24, -11 }, .{ 28, -8 }, .{ 28, -1 }, .{ 29, 3 }, .{ 29, 9 }, .{ 35, 20 }, .{ 29, 36 }, .{ 14, 67 },
};
const cabac_init_PB0 = [460][2]i8{
    .{ 20, -15 }, .{ 2, 54 }, .{ 3, 74 }, .{ 20, -15 }, .{ 2, 54 }, .{ 3, 74 }, .{ -28, 127 }, .{ -23, 104 }, .{ -6, 53 }, .{ -1, 54 },
    .{ 7, 51 }, .{ 23, 33 }, .{ 23, 2 }, .{ 21, 0 }, .{ 1, 9 }, .{ 0, 49 }, .{ -37, 118 }, .{ 5, 57 }, .{ -13, 78 }, .{ -11, 65 },
    .{ 1, 62 }, .{ 12, 49 }, .{ -4, 73 }, .{ 17, 50 }, .{ 18, 64 }, .{ 9, 43 }, .{ 29, 0 }, .{ 26, 67 }, .{ 16, 90 }, .{ 9, 104 },
    .{ -46, 127 }, .{ -20, 104 }, .{ 1, 67 }, .{ -13, 78 }, .{ -11, 65 }, .{ 1, 62 }, .{ -6, 86 }, .{ -17, 95 }, .{ -6, 61 }, .{ 9, 45 },
    .{ -3, 69 }, .{ -6, 81 }, .{ -11, 96 }, .{ 6, 55 }, .{ 7, 67 }, .{ -5, 86 }, .{ 2, 88 }, .{ 0, 58 }, .{ -3, 76 }, .{ -10, 94 },
    .{ 5, 54 }, .{ 4, 69 }, .{ -3, 81 }, .{ 0, 88 }, .{ -7, 67 }, .{ -5, 74 }, .{ -4, 74 }, .{ -5, 80 }, .{ -7, 72 }, .{ 1, 58 },
    .{ 0, 41 }, .{ 0, 63 }, .{ 0, 63 }, .{ 0, 63 }, .{ -9, 83 }, .{ 4, 86 }, .{ 0, 97 }, .{ -7, 72 }, .{ 13, 41 }, .{ 3, 62 },
    .{ 0, 45 }, .{ -4, 78 }, .{ -3, 96 }, .{ -27, 126 }, .{ -28, 98 }, .{ -25, 101 }, .{ -23, 67 }, .{ -28, 82 }, .{ -20, 94 }, .{ -16, 83 },
    .{ -22, 110 }, .{ -21, 91 }, .{ -18, 102 }, .{ -13, 93 }, .{ -29, 127 }, .{ -7, 92 }, .{ -5, 89 }, .{ -7, 96 }, .{ -13, 108 }, .{ -3, 46 },
    .{ -1, 65 }, .{ -1, 57 }, .{ -9, 93 }, .{ -3, 74 }, .{ -9, 92 }, .{ -8, 87 }, .{ -23, 126 }, .{ 5, 54 }, .{ 6, 60 }, .{ 6, 59 },
    .{ 6, 69 }, .{ -1, 48 }, .{ 0, 68 }, .{ -4, 69 }, .{ -8, 88 }, .{ -2, 85 }, .{ -6, 78 }, .{ -1, 75 }, .{ -7, 77 }, .{ 2, 54 },
    .{ 5, 50 }, .{ -3, 68 }, .{ 1, 50 }, .{ 6, 42 }, .{ -4, 81 }, .{ 1, 63 }, .{ -4, 70 }, .{ 0, 67 }, .{ 2, 57 }, .{ -2, 76 },
    .{ 11, 35 }, .{ 4, 64 }, .{ 1, 61 }, .{ 11, 35 }, .{ 18, 25 }, .{ 12, 24 }, .{ 13, 29 }, .{ 13, 36 }, .{ -10, 93 }, .{ -7, 73 },
    .{ -2, 73 }, .{ 13, 46 }, .{ 9, 49 }, .{ -7, 100 }, .{ 9, 53 }, .{ 2, 53 }, .{ 5, 53 }, .{ -2, 61 }, .{ 0, 56 }, .{ 0, 56 },
    .{ -13, 63 }, .{ -5, 60 }, .{ -1, 62 }, .{ 4, 57 }, .{ -6, 69 }, .{ 4, 57 }, .{ 14, 39 }, .{ 4, 51 }, .{ 13, 68 }, .{ 3, 64 },
    .{ 1, 61 }, .{ 9, 63 }, .{ 7, 50 }, .{ 16, 39 }, .{ 5, 44 }, .{ 4, 52 }, .{ 11, 48 }, .{ -5, 60 }, .{ -1, 59 }, .{ 0, 59 },
    .{ 22, 33 }, .{ 5, 44 }, .{ 14, 43 }, .{ -1, 78 }, .{ 0, 60 }, .{ 9, 69 }, .{ 11, 28 }, .{ 2, 40 }, .{ 3, 44 }, .{ 0, 49 },
    .{ 0, 46 }, .{ 2, 44 }, .{ 2, 51 }, .{ 0, 47 }, .{ 4, 39 }, .{ 2, 62 }, .{ 6, 46 }, .{ 0, 54 }, .{ 3, 54 }, .{ 2, 58 },
    .{ 4, 63 }, .{ 6, 51 }, .{ 6, 57 }, .{ 7, 53 }, .{ 6, 52 }, .{ 6, 55 }, .{ 11, 45 }, .{ 14, 36 }, .{ 8, 53 }, .{ -1, 82 },
    .{ 7, 55 }, .{ -3, 78 }, .{ 15, 46 }, .{ 22, 31 }, .{ -1, 84 }, .{ 25, 7 }, .{ 30, -7 }, .{ 28, 3 }, .{ 28, 4 }, .{ 32, 0 },
    .{ 34, -1 }, .{ 30, 6 }, .{ 30, 6 }, .{ 32, 9 }, .{ 31, 19 }, .{ 26, 27 }, .{ 26, 30 }, .{ 37, 20 }, .{ 28, 34 }, .{ 17, 70 },
    .{ 1, 67 }, .{ 5, 59 }, .{ 9, 67 }, .{ 16, 30 }, .{ 18, 32 }, .{ 18, 35 }, .{ 22, 29 }, .{ 24, 31 }, .{ 23, 38 }, .{ 18, 43 },
    .{ 20, 41 }, .{ 11, 63 }, .{ 9, 59 }, .{ 9, 64 }, .{ -1, 94 }, .{ -2, 89 }, .{ -9, 108 }, .{ -6, 76 }, .{ -2, 44 }, .{ 0, 45 },
    .{ 0, 52 }, .{ -3, 64 }, .{ -2, 59 }, .{ -4, 70 }, .{ -4, 75 }, .{ -8, 82 }, .{ -17, 102 }, .{ -9, 77 }, .{ 3, 24 }, .{ 0, 42 },
    .{ 0, 48 }, .{ 0, 55 }, .{ -6, 59 }, .{ -7, 71 }, .{ -12, 83 }, .{ -11, 87 }, .{ -30, 119 }, .{ 1, 58 }, .{ -3, 29 }, .{ -1, 36 },
    .{ 1, 38 }, .{ 2, 43 }, .{ -6, 55 }, .{ 0, 58 }, .{ 0, 64 }, .{ -3, 74 }, .{ -10, 90 }, .{ 0, 70 }, .{ -4, 29 }, .{ 5, 31 },
    .{ 7, 42 }, .{ 1, 59 }, .{ -2, 58 }, .{ -3, 72 }, .{ -3, 81 }, .{ -11, 97 }, .{ 0, 58 }, .{ 8, 5 }, .{ 10, 14 }, .{ 14, 18 },
    .{ 13, 27 }, .{ 2, 40 }, .{ 0, 58 }, .{ -3, 70 }, .{ -6, 79 }, .{ -8, 85 }, .{ 0, 0 }, .{ -13, 106 }, .{ -16, 106 }, .{ -10, 87 },
    .{ -21, 114 }, .{ -18, 110 }, .{ -14, 98 }, .{ -22, 110 }, .{ -21, 106 }, .{ -18, 103 }, .{ -21, 107 }, .{ -23, 108 }, .{ -26, 112 }, .{ -10, 96 },
    .{ -12, 95 }, .{ -5, 91 }, .{ -9, 93 }, .{ -22, 94 }, .{ -5, 86 }, .{ 9, 67 }, .{ -4, 80 }, .{ -10, 85 }, .{ -1, 70 }, .{ 7, 60 },
    .{ 9, 58 }, .{ 5, 61 }, .{ 12, 50 }, .{ 15, 50 }, .{ 18, 49 }, .{ 17, 54 }, .{ 10, 41 }, .{ 7, 46 }, .{ -1, 51 }, .{ 7, 49 },
    .{ 8, 52 }, .{ 9, 41 }, .{ 6, 47 }, .{ 2, 55 }, .{ 13, 41 }, .{ 10, 44 }, .{ 6, 50 }, .{ 5, 53 }, .{ 13, 49 }, .{ 4, 63 },
    .{ 6, 64 }, .{ -2, 69 }, .{ -2, 59 }, .{ 6, 70 }, .{ 10, 44 }, .{ 9, 31 }, .{ 12, 43 }, .{ 3, 53 }, .{ 14, 34 }, .{ 10, 38 },
    .{ -3, 52 }, .{ 13, 40 }, .{ 17, 32 }, .{ 7, 44 }, .{ 7, 38 }, .{ 13, 50 }, .{ 10, 57 }, .{ 26, 43 }, .{ 14, 11 }, .{ 11, 14 },
    .{ 9, 11 }, .{ 18, 11 }, .{ 21, 9 }, .{ 23, -2 }, .{ 32, -15 }, .{ 32, -15 }, .{ 34, -21 }, .{ 39, -23 }, .{ 42, -33 }, .{ 41, -31 },
    .{ 46, -28 }, .{ 38, -12 }, .{ 21, 29 }, .{ 45, -24 }, .{ 53, -45 }, .{ 48, -26 }, .{ 65, -43 }, .{ 43, -19 }, .{ 39, -10 }, .{ 30, 9 },
    .{ 18, 26 }, .{ 20, 27 }, .{ 0, 57 }, .{ -14, 82 }, .{ -5, 75 }, .{ -19, 97 }, .{ -35, 125 }, .{ 27, 0 }, .{ 28, 0 }, .{ 31, -4 },
    .{ 27, 6 }, .{ 34, 8 }, .{ 30, 10 }, .{ 24, 22 }, .{ 33, 19 }, .{ 22, 32 }, .{ 26, 31 }, .{ 21, 41 }, .{ 26, 44 }, .{ 23, 47 },
    .{ 16, 65 }, .{ 14, 71 }, .{ 8, 60 }, .{ 6, 63 }, .{ 17, 65 }, .{ 21, 24 }, .{ 23, 20 }, .{ 26, 23 }, .{ 27, 32 }, .{ 28, 23 },
    .{ 28, 24 }, .{ 23, 40 }, .{ 24, 32 }, .{ 28, 29 }, .{ 23, 42 }, .{ 19, 57 }, .{ 22, 53 }, .{ 22, 61 }, .{ 11, 86 }, .{ 12, 40 },
    .{ 11, 51 }, .{ 14, 59 }, .{ -4, 79 }, .{ -7, 71 }, .{ -5, 69 }, .{ -9, 70 }, .{ -8, 66 }, .{ -10, 68 }, .{ -19, 73 }, .{ -12, 69 },
    .{ -16, 70 }, .{ -15, 67 }, .{ -20, 62 }, .{ -19, 70 }, .{ -16, 66 }, .{ -22, 65 }, .{ -20, 63 }, .{ 9, -2 }, .{ 26, -9 }, .{ 33, -9 },
    .{ 39, -7 }, .{ 41, -2 }, .{ 45, 3 }, .{ 49, 9 }, .{ 45, 27 }, .{ 36, 59 }, .{ -6, 66 }, .{ -7, 35 }, .{ -7, 42 }, .{ -8, 45 },
    .{ -5, 48 }, .{ -12, 56 }, .{ -6, 60 }, .{ -5, 62 }, .{ -8, 66 }, .{ -8, 76 }, .{ -5, 85 }, .{ -6, 81 }, .{ -10, 77 }, .{ -7, 81 },
    .{ -17, 80 }, .{ -18, 73 }, .{ -4, 74 }, .{ -10, 83 }, .{ -9, 71 }, .{ -9, 67 }, .{ -1, 61 }, .{ -8, 66 }, .{ -14, 66 }, .{ 0, 59 },
    .{ 2, 59 }, .{ 21, -13 }, .{ 33, -14 }, .{ 39, -7 }, .{ 46, -2 }, .{ 51, 2 }, .{ 60, 6 }, .{ 61, 17 }, .{ 55, 34 }, .{ 42, 62 },
};
const cabac_init_PB1 = [460][2]i8{
    .{ 20, -15 }, .{ 2, 54 }, .{ 3, 74 }, .{ 20, -15 }, .{ 2, 54 }, .{ 3, 74 }, .{ -28, 127 }, .{ -23, 104 }, .{ -6, 53 }, .{ -1, 54 },
    .{ 7, 51 }, .{ 22, 25 }, .{ 34, 0 }, .{ 16, 0 }, .{ -2, 9 }, .{ 4, 41 }, .{ -29, 118 }, .{ 2, 65 }, .{ -6, 71 }, .{ -13, 79 },
    .{ 5, 52 }, .{ 9, 50 }, .{ -3, 70 }, .{ 10, 54 }, .{ 26, 34 }, .{ 19, 22 }, .{ 40, 0 }, .{ 57, 2 }, .{ 41, 36 }, .{ 26, 69 },
    .{ -45, 127 }, .{ -15, 101 }, .{ -4, 76 }, .{ -6, 71 }, .{ -13, 79 }, .{ 5, 52 }, .{ 6, 69 }, .{ -13, 90 }, .{ 0, 52 }, .{ 8, 43 },
    .{ -2, 69 }, .{ -5, 82 }, .{ -10, 96 }, .{ 2, 59 }, .{ 2, 75 }, .{ -3, 87 }, .{ -3, 100 }, .{ 1, 56 }, .{ -3, 74 }, .{ -6, 85 },
    .{ 0, 59 }, .{ -3, 81 }, .{ -7, 86 }, .{ -5, 95 }, .{ -1, 66 }, .{ -1, 77 }, .{ 1, 70 }, .{ -2, 86 }, .{ -5, 72 }, .{ 0, 61 },
    .{ 0, 41 }, .{ 0, 63 }, .{ 0, 63 }, .{ 0, 63 }, .{ -9, 83 }, .{ 4, 86 }, .{ 0, 97 }, .{ -7, 72 }, .{ 13, 41 }, .{ 3, 62 },
    .{ 13, 15 }, .{ 7, 51 }, .{ 2, 80 }, .{ -39, 127 }, .{ -18, 91 }, .{ -17, 96 }, .{ -26, 81 }, .{ -35, 98 }, .{ -24, 102 }, .{ -23, 97 },
    .{ -27, 119 }, .{ -24, 99 }, .{ -21, 110 }, .{ -18, 102 }, .{ -36, 127 }, .{ 0, 80 }, .{ -5, 89 }, .{ -7, 94 }, .{ -4, 92 }, .{ 0, 39 },
    .{ 0, 65 }, .{ -15, 84 }, .{ -35, 127 }, .{ -2, 73 }, .{ -12, 104 }, .{ -9, 91 }, .{ -31, 127 }, .{ 3, 55 }, .{ 7, 56 }, .{ 7, 55 },
    .{ 8, 61 }, .{ -3, 53 }, .{ 0, 68 }, .{ -7, 74 }, .{ -9, 88 }, .{ -13, 103 }, .{ -13, 91 }, .{ -9, 89 }, .{ -14, 92 }, .{ -8, 76 },
    .{ -12, 87 }, .{ -23, 110 }, .{ -24, 105 }, .{ -10, 78 }, .{ -20, 112 }, .{ -17, 99 }, .{ -78, 127 }, .{ -70, 127 }, .{ -50, 127 }, .{ -46, 127 },
    .{ -4, 66 }, .{ -5, 78 }, .{ -4, 71 }, .{ -8, 72 }, .{ 2, 59 }, .{ -1, 55 }, .{ -7, 70 }, .{ -6, 75 }, .{ -8, 89 }, .{ -34, 119 },
    .{ -3, 75 }, .{ 32, 20 }, .{ 30, 22 }, .{ -44, 127 }, .{ 0, 54 }, .{ -5, 61 }, .{ 0, 58 }, .{ -1, 60 }, .{ -3, 61 }, .{ -8, 67 },
    .{ -25, 84 }, .{ -14, 74 }, .{ -5, 65 }, .{ 5, 52 }, .{ 2, 57 }, .{ 0, 61 }, .{ -9, 69 }, .{ -11, 70 }, .{ 18, 55 }, .{ -4, 71 },
    .{ 0, 58 }, .{ 7, 61 }, .{ 9, 41 }, .{ 18, 25 }, .{ 9, 32 }, .{ 5, 43 }, .{ 9, 47 }, .{ 0, 44 }, .{ 0, 51 }, .{ 2, 46 },
    .{ 19, 38 }, .{ -4, 66 }, .{ 15, 38 }, .{ 12, 42 }, .{ 9, 34 }, .{ 0, 89 }, .{ 4, 45 }, .{ 10, 28 }, .{ 10, 31 }, .{ 33, -11 },
    .{ 52, -43 }, .{ 18, 15 }, .{ 28, 0 }, .{ 35, -22 }, .{ 38, -25 }, .{ 34, 0 }, .{ 39, -18 }, .{ 32, -12 }, .{ 102, -94 }, .{ 0, 0 },
    .{ 56, -15 }, .{ 33, -4 }, .{ 29, 10 }, .{ 37, -5 }, .{ 51, -29 }, .{ 39, -9 }, .{ 52, -34 }, .{ 69, -58 }, .{ 67, -63 }, .{ 44, -5 },
    .{ 32, 7 }, .{ 55, -29 }, .{ 32, 1 }, .{ 0, 0 }, .{ 27, 36 }, .{ 33, -25 }, .{ 34, -30 }, .{ 36, -28 }, .{ 38, -28 }, .{ 38, -27 },
    .{ 34, -18 }, .{ 35, -16 }, .{ 34, -14 }, .{ 32, -8 }, .{ 37, -6 }, .{ 35, 0 }, .{ 30, 10 }, .{ 28, 18 }, .{ 26, 25 }, .{ 29, 41 },
    .{ 0, 75 }, .{ 2, 72 }, .{ 8, 77 }, .{ 14, 35 }, .{ 18, 31 }, .{ 17, 35 }, .{ 21, 30 }, .{ 17, 45 }, .{ 20, 42 }, .{ 18, 45 },
    .{ 27, 26 }, .{ 16, 54 }, .{ 7, 66 }, .{ 16, 56 }, .{ 11, 73 }, .{ 10, 67 }, .{ -10, 116 }, .{ -23, 112 }, .{ -15, 71 }, .{ -7, 61 },
    .{ 0, 53 }, .{ -5, 66 }, .{ -11, 77 }, .{ -9, 80 }, .{ -9, 84 }, .{ -10, 87 }, .{ -34, 127 }, .{ -21, 101 }, .{ -3, 39 }, .{ -5, 53 },
    .{ -7, 61 }, .{ -11, 75 }, .{ -15, 77 }, .{ -17, 91 }, .{ -25, 107 }, .{ -25, 111 }, .{ -28, 122 }, .{ -11, 76 }, .{ -10, 44 }, .{ -10, 52 },
    .{ -10, 57 }, .{ -9, 58 }, .{ -16, 72 }, .{ -7, 69 }, .{ -4, 69 }, .{ -5, 74 }, .{ -9, 86 }, .{ 2, 66 }, .{ -9, 34 }, .{ 1, 32 },
    .{ 11, 31 }, .{ 5, 52 }, .{ -2, 55 }, .{ -2, 67 }, .{ 0, 73 }, .{ -8, 89 }, .{ 3, 52 }, .{ 7, 4 }, .{ 10, 8 }, .{ 17, 8 },
    .{ 16, 19 }, .{ 3, 37 }, .{ -1, 61 }, .{ -5, 73 }, .{ -1, 70 }, .{ -4, 78 }, .{ 0, 0 }, .{ -21, 126 }, .{ -23, 124 }, .{ -20, 110 },
    .{ -26, 126 }, .{ -25, 124 }, .{ -17, 105 }, .{ -27, 121 }, .{ -27, 117 }, .{ -17, 102 }, .{ -26, 117 }, .{ -27, 116 }, .{ -33, 122 }, .{ -10, 95 },
    .{ -14, 100 }, .{ -8, 95 }, .{ -17, 111 }, .{ -28, 114 }, .{ -6, 89 }, .{ -2, 80 }, .{ -4, 82 }, .{ -9, 85 }, .{ -8, 81 }, .{ -1, 72 },
    .{ 5, 64 }, .{ 1, 67 }, .{ 9, 56 }, .{ 0, 69 }, .{ 1, 69 }, .{ 7, 69 }, .{ -7, 69 }, .{ -6, 67 }, .{ -16, 77 }, .{ -2, 64 },
    .{ 2, 61 }, .{ -6, 67 }, .{ -3, 64 }, .{ 2, 57 }, .{ -3, 65 }, .{ -3, 66 }, .{ 0, 62 }, .{ 9, 51 }, .{ -1, 66 }, .{ -2, 71 },
    .{ -2, 75 }, .{ -1, 70 }, .{ -9, 72 }, .{ 14, 60 }, .{ 16, 37 }, .{ 0, 47 }, .{ 18, 35 }, .{ 11, 37 }, .{ 12, 41 }, .{ 10, 41 },
    .{ 2, 48 }, .{ 12, 41 }, .{ 13, 41 }, .{ 0, 59 }, .{ 3, 50 }, .{ 19, 40 }, .{ 3, 66 }, .{ 18, 50 }, .{ 19, -6 }, .{ 18, -6 },
    .{ 14, 0 }, .{ 26, -12 }, .{ 31, -16 }, .{ 33, -25 }, .{ 33, -22 }, .{ 37, -28 }, .{ 39, -30 }, .{ 42, -30 }, .{ 47, -42 }, .{ 45, -36 },
    .{ 49, -34 }, .{ 41, -17 }, .{ 32, 9 }, .{ 69, -71 }, .{ 63, -63 }, .{ 66, -64 }, .{ 77, -74 }, .{ 54, -39 }, .{ 52, -35 }, .{ 41, -10 },
    .{ 36, 0 }, .{ 40, -1 }, .{ 30, 14 }, .{ 28, 26 }, .{ 23, 37 }, .{ 12, 55 }, .{ 11, 65 }, .{ 37, -33 }, .{ 39, -36 }, .{ 40, -37 },
    .{ 38, -30 }, .{ 46, -33 }, .{ 42, -30 }, .{ 40, -24 }, .{ 49, -29 }, .{ 38, -12 }, .{ 40, -10 }, .{ 38, -3 }, .{ 46, -5 }, .{ 31, 20 },
    .{ 29, 30 }, .{ 25, 44 }, .{ 12, 48 }, .{ 11, 49 }, .{ 26, 45 }, .{ 22, 22 }, .{ 23, 22 }, .{ 27, 21 }, .{ 33, 20 }, .{ 26, 28 },
    .{ 30, 24 }, .{ 27, 34 }, .{ 18, 42 }, .{ 25, 39 }, .{ 18, 50 }, .{ 12, 70 }, .{ 21, 54 }, .{ 14, 71 }, .{ 11, 83 }, .{ 25, 32 },
    .{ 21, 49 }, .{ 21, 54 }, .{ -5, 85 }, .{ -6, 81 }, .{ -10, 77 }, .{ -7, 81 }, .{ -17, 80 }, .{ -18, 73 }, .{ -4, 74 }, .{ -10, 83 },
    .{ -9, 71 }, .{ -9, 67 }, .{ -1, 61 }, .{ -8, 66 }, .{ -14, 66 }, .{ 0, 59 }, .{ 2, 59 }, .{ 17, -10 }, .{ 32, -13 }, .{ 42, -9 },
    .{ 49, -5 }, .{ 53, 0 }, .{ 64, 3 }, .{ 68, 10 }, .{ 66, 27 }, .{ 47, 57 }, .{ -5, 71 }, .{ 0, 24 }, .{ -1, 36 }, .{ -2, 42 },
    .{ -2, 52 }, .{ -9, 57 }, .{ -6, 63 }, .{ -4, 65 }, .{ -4, 67 }, .{ -7, 82 }, .{ -3, 81 }, .{ -3, 76 }, .{ -7, 72 }, .{ -6, 78 },
    .{ -12, 72 }, .{ -14, 68 }, .{ -3, 70 }, .{ -6, 76 }, .{ -5, 66 }, .{ -5, 62 }, .{ 0, 57 }, .{ -4, 61 }, .{ -9, 60 }, .{ 1, 54 },
    .{ 2, 58 }, .{ 17, -10 }, .{ 32, -13 }, .{ 42, -9 }, .{ 49, -5 }, .{ 53, 0 }, .{ 64, 3 }, .{ 68, 10 }, .{ 66, 27 }, .{ 47, 57 },
};
const cabac_init_PB2 = [460][2]i8{
    .{ 20, -15 }, .{ 2, 54 }, .{ 3, 74 }, .{ 20, -15 }, .{ 2, 54 }, .{ 3, 74 }, .{ -28, 127 }, .{ -23, 104 }, .{ -6, 53 }, .{ -1, 54 },
    .{ 7, 51 }, .{ 29, 16 }, .{ 25, 0 }, .{ 14, 0 }, .{ -10, 51 }, .{ -3, 62 }, .{ -27, 99 }, .{ 26, 16 }, .{ -4, 85 }, .{ -24, 102 },
    .{ 5, 57 }, .{ 6, 57 }, .{ -17, 73 }, .{ 14, 57 }, .{ 20, 40 }, .{ 20, 10 }, .{ 29, 0 }, .{ 54, 0 }, .{ 37, 42 }, .{ 12, 97 },
    .{ -32, 127 }, .{ -22, 117 }, .{ -2, 74 }, .{ -4, 85 }, .{ -24, 102 }, .{ 5, 57 }, .{ -6, 93 }, .{ -14, 88 }, .{ -6, 44 }, .{ 4, 55 },
    .{ -11, 89 }, .{ -15, 103 }, .{ -21, 116 }, .{ 19, 57 }, .{ 20, 58 }, .{ 4, 84 }, .{ 6, 96 }, .{ 1, 63 }, .{ -5, 85 }, .{ -13, 106 },
    .{ 5, 63 }, .{ 6, 75 }, .{ -3, 90 }, .{ -1, 101 }, .{ 3, 55 }, .{ -4, 79 }, .{ -2, 75 }, .{ -12, 97 }, .{ -7, 50 }, .{ 1, 60 },
    .{ 0, 41 }, .{ 0, 63 }, .{ 0, 63 }, .{ 0, 63 }, .{ -9, 83 }, .{ 4, 86 }, .{ 0, 97 }, .{ -7, 72 }, .{ 13, 41 }, .{ 3, 62 },
    .{ 7, 34 }, .{ -9, 88 }, .{ -20, 127 }, .{ -36, 127 }, .{ -17, 91 }, .{ -14, 95 }, .{ -25, 84 }, .{ -25, 86 }, .{ -12, 89 }, .{ -17, 91 },
    .{ -31, 127 }, .{ -14, 76 }, .{ -18, 103 }, .{ -13, 90 }, .{ -37, 127 }, .{ 11, 80 }, .{ 5, 76 }, .{ 2, 84 }, .{ 5, 78 }, .{ -6, 55 },
    .{ 4, 61 }, .{ -14, 83 }, .{ -37, 127 }, .{ -5, 79 }, .{ -11, 104 }, .{ -11, 91 }, .{ -30, 127 }, .{ 0, 65 }, .{ -2, 79 }, .{ 0, 72 },
    .{ -4, 92 }, .{ -6, 56 }, .{ 3, 68 }, .{ -8, 71 }, .{ -13, 98 }, .{ -4, 86 }, .{ -12, 88 }, .{ -5, 82 }, .{ -3, 72 }, .{ -4, 67 },
    .{ -8, 72 }, .{ -16, 89 }, .{ -9, 69 }, .{ -1, 59 }, .{ 5, 66 }, .{ 4, 57 }, .{ -4, 71 }, .{ -2, 71 }, .{ 2, 58 }, .{ -1, 74 },
    .{ -4, 44 }, .{ -1, 69 }, .{ 0, 62 }, .{ -7, 51 }, .{ -4, 47 }, .{ -6, 42 }, .{ -3, 41 }, .{ -6, 53 }, .{ 8, 76 }, .{ -9, 78 },
    .{ -11, 83 }, .{ 9, 52 }, .{ 0, 67 }, .{ -5, 90 }, .{ 1, 67 }, .{ -15, 72 }, .{ -5, 75 }, .{ -8, 80 }, .{ -21, 83 }, .{ -21, 64 },
    .{ -13, 31 }, .{ -25, 64 }, .{ -29, 94 }, .{ 9, 75 }, .{ 17, 63 }, .{ -8, 74 }, .{ -5, 35 }, .{ -2, 27 }, .{ 13, 91 }, .{ 3, 65 },
    .{ -7, 69 }, .{ 8, 77 }, .{ -10, 66 }, .{ 3, 62 }, .{ -3, 68 }, .{ -20, 81 }, .{ 0, 30 }, .{ 1, 7 }, .{ -3, 23 }, .{ -21, 74 },
    .{ 16, 66 }, .{ -23, 124 }, .{ 17, 37 }, .{ 44, -18 }, .{ 50, -34 }, .{ -22, 127 }, .{ 4, 39 }, .{ 0, 42 }, .{ 7, 34 }, .{ 11, 29 },
    .{ 8, 31 }, .{ 6, 37 }, .{ 7, 42 }, .{ 3, 40 }, .{ 8, 33 }, .{ 13, 43 }, .{ 13, 36 }, .{ 4, 47 }, .{ 3, 55 }, .{ 2, 58 },
    .{ 6, 60 }, .{ 8, 44 }, .{ 11, 44 }, .{ 14, 42 }, .{ 7, 48 }, .{ 4, 56 }, .{ 4, 52 }, .{ 13, 37 }, .{ 9, 49 }, .{ 19, 58 },
    .{ 10, 48 }, .{ 12, 45 }, .{ 0, 69 }, .{ 20, 33 }, .{ 8, 63 }, .{ 35, -18 }, .{ 33, -25 }, .{ 28, -3 }, .{ 24, 10 }, .{ 27, 0 },
    .{ 34, -14 }, .{ 52, -44 }, .{ 39, -24 }, .{ 19, 17 }, .{ 31, 25 }, .{ 36, 29 }, .{ 24, 33 }, .{ 34, 15 }, .{ 30, 20 }, .{ 22, 73 },
    .{ 20, 34 }, .{ 19, 31 }, .{ 27, 44 }, .{ 19, 16 }, .{ 15, 36 }, .{ 15, 36 }, .{ 21, 28 }, .{ 25, 21 }, .{ 30, 20 }, .{ 31, 12 },
    .{ 27, 16 }, .{ 24, 42 }, .{ 0, 93 }, .{ 14, 56 }, .{ 15, 57 }, .{ 26, 38 }, .{ -24, 127 }, .{ -24, 115 }, .{ -22, 82 }, .{ -9, 62 },
    .{ 0, 53 }, .{ 0, 59 }, .{ -14, 85 }, .{ -13, 89 }, .{ -13, 94 }, .{ -11, 92 }, .{ -29, 127 }, .{ -21, 100 }, .{ -14, 57 }, .{ -12, 67 },
    .{ -11, 71 }, .{ -10, 77 }, .{ -21, 85 }, .{ -16, 88 }, .{ -23, 104 }, .{ -15, 98 }, .{ -37, 127 }, .{ -10, 82 }, .{ -8, 48 }, .{ -8, 61 },
    .{ -8, 66 }, .{ -7, 70 }, .{ -14, 75 }, .{ -10, 79 }, .{ -9, 83 }, .{ -12, 92 }, .{ -18, 108 }, .{ -4, 79 }, .{ -22, 69 }, .{ -16, 75 },
    .{ -2, 58 }, .{ 1, 58 }, .{ -13, 78 }, .{ -9, 83 }, .{ -4, 81 }, .{ -13, 99 }, .{ -13, 81 }, .{ -6, 38 }, .{ -13, 62 }, .{ -6, 58 },
    .{ -2, 59 }, .{ -16, 73 }, .{ -10, 76 }, .{ -13, 86 }, .{ -9, 83 }, .{ -10, 87 }, .{ 0, 0 }, .{ -22, 127 }, .{ -25, 127 }, .{ -25, 120 },
    .{ -27, 127 }, .{ -19, 114 }, .{ -23, 117 }, .{ -25, 118 }, .{ -26, 117 }, .{ -24, 113 }, .{ -28, 118 }, .{ -31, 120 }, .{ -37, 124 }, .{ -10, 94 },
    .{ -15, 102 }, .{ -10, 99 }, .{ -13, 106 }, .{ -50, 127 }, .{ -5, 92 }, .{ 17, 57 }, .{ -5, 86 }, .{ -13, 94 }, .{ -12, 91 }, .{ -2, 77 },
    .{ 0, 71 }, .{ -1, 73 }, .{ 4, 64 }, .{ -7, 81 }, .{ 5, 64 }, .{ 15, 57 }, .{ 1, 67 }, .{ 0, 68 }, .{ -10, 67 }, .{ 1, 68 },
    .{ 0, 77 }, .{ 2, 64 }, .{ 0, 68 }, .{ -5, 78 }, .{ 7, 55 }, .{ 5, 59 }, .{ 2, 65 }, .{ 14, 54 }, .{ 15, 44 }, .{ 5, 60 },
    .{ 2, 70 }, .{ -2, 76 }, .{ -18, 86 }, .{ 12, 70 }, .{ 5, 64 }, .{ -12, 70 }, .{ 11, 55 }, .{ 5, 56 }, .{ 0, 69 }, .{ 2, 65 },
    .{ -6, 74 }, .{ 5, 54 }, .{ 7, 54 }, .{ -6, 76 }, .{ -11, 82 }, .{ -2, 77 }, .{ -2, 77 }, .{ 25, 42 }, .{ 17, -13 }, .{ 16, -9 },
    .{ 17, -12 }, .{ 27, -21 }, .{ 37, -30 }, .{ 41, -40 }, .{ 42, -41 }, .{ 48, -47 }, .{ 39, -32 }, .{ 46, -40 }, .{ 52, -51 }, .{ 46, -41 },
    .{ 52, -39 }, .{ 43, -19 }, .{ 32, 11 }, .{ 61, -55 }, .{ 56, -46 }, .{ 62, -50 }, .{ 81, -67 }, .{ 45, -20 }, .{ 35, -2 }, .{ 28, 15 },
    .{ 34, 1 }, .{ 39, 1 }, .{ 30, 17 }, .{ 20, 38 }, .{ 18, 45 }, .{ 15, 54 }, .{ 0, 79 }, .{ 36, -16 }, .{ 37, -14 }, .{ 37, -17 },
    .{ 32, 1 }, .{ 34, 15 }, .{ 29, 15 }, .{ 24, 25 }, .{ 34, 22 }, .{ 31, 16 }, .{ 35, 18 }, .{ 31, 28 }, .{ 33, 41 }, .{ 36, 28 },
    .{ 27, 47 }, .{ 21, 62 }, .{ 18, 31 }, .{ 19, 26 }, .{ 36, 24 }, .{ 24, 23 }, .{ 27, 16 }, .{ 24, 30 }, .{ 31, 29 }, .{ 22, 41 },
    .{ 22, 42 }, .{ 16, 60 }, .{ 15, 52 }, .{ 14, 60 }, .{ 3, 78 }, .{ -16, 123 }, .{ 21, 53 }, .{ 22, 56 }, .{ 25, 61 }, .{ 21, 33 },
    .{ 19, 50 }, .{ 17, 61 }, .{ -3, 78 }, .{ -8, 74 }, .{ -9, 72 }, .{ -10, 72 }, .{ -18, 75 }, .{ -12, 71 }, .{ -11, 63 }, .{ -5, 70 },
    .{ -17, 75 }, .{ -14, 72 }, .{ -16, 67 }, .{ -8, 53 }, .{ -14, 59 }, .{ -9, 52 }, .{ -11, 68 }, .{ 9, -2 }, .{ 30, -10 }, .{ 31, -4 },
    .{ 33, -1 }, .{ 33, 7 }, .{ 31, 12 }, .{ 37, 23 }, .{ 31, 38 }, .{ 20, 64 }, .{ -9, 71 }, .{ -7, 37 }, .{ -8, 44 }, .{ -11, 49 },
    .{ -10, 56 }, .{ -12, 59 }, .{ -8, 63 }, .{ -9, 67 }, .{ -6, 68 }, .{ -10, 79 }, .{ -3, 78 }, .{ -8, 74 }, .{ -9, 72 }, .{ -10, 72 },
    .{ -18, 75 }, .{ -12, 71 }, .{ -11, 63 }, .{ -5, 70 }, .{ -17, 75 }, .{ -14, 72 }, .{ -16, 67 }, .{ -8, 53 }, .{ -14, 59 }, .{ -9, 52 },
    .{ -11, 68 }, .{ 9, -2 }, .{ 30, -10 }, .{ 31, -4 }, .{ 33, -1 }, .{ 33, 7 }, .{ 31, 12 }, .{ 37, 23 }, .{ 31, 38 }, .{ 20, 64 },
};
const range_lps = [64][4]u8{
    .{ 128, 176, 208, 240 },
    .{ 128, 167, 197, 227 },
    .{ 128, 158, 187, 216 },
    .{ 123, 150, 178, 205 },
    .{ 116, 142, 169, 195 },
    .{ 111, 135, 160, 185 },
    .{ 105, 128, 152, 175 },
    .{ 100, 122, 144, 166 },
    .{ 95, 116, 137, 158 },
    .{ 90, 110, 130, 150 },
    .{ 85, 104, 123, 142 },
    .{ 81, 99, 117, 135 },
    .{ 77, 94, 111, 128 },
    .{ 73, 89, 105, 122 },
    .{ 69, 85, 100, 116 },
    .{ 66, 80, 95, 110 },
    .{ 62, 76, 90, 104 },
    .{ 59, 72, 86, 99 },
    .{ 56, 69, 81, 94 },
    .{ 53, 65, 77, 89 },
    .{ 51, 62, 73, 85 },
    .{ 48, 59, 69, 80 },
    .{ 46, 56, 66, 76 },
    .{ 43, 53, 63, 72 },
    .{ 41, 50, 59, 69 },
    .{ 39, 48, 56, 65 },
    .{ 37, 45, 54, 62 },
    .{ 35, 43, 51, 59 },
    .{ 33, 41, 48, 56 },
    .{ 32, 39, 46, 53 },
    .{ 30, 37, 43, 50 },
    .{ 29, 35, 41, 48 },
    .{ 27, 33, 39, 45 },
    .{ 26, 31, 37, 43 },
    .{ 24, 30, 35, 41 },
    .{ 23, 28, 33, 39 },
    .{ 22, 27, 32, 37 },
    .{ 21, 26, 30, 35 },
    .{ 20, 24, 29, 33 },
    .{ 19, 23, 27, 31 },
    .{ 18, 22, 26, 30 },
    .{ 17, 21, 25, 28 },
    .{ 16, 20, 23, 27 },
    .{ 15, 19, 22, 25 },
    .{ 14, 18, 21, 24 },
    .{ 14, 17, 20, 23 },
    .{ 13, 16, 19, 22 },
    .{ 12, 15, 18, 21 },
    .{ 12, 14, 17, 20 },
    .{ 11, 14, 16, 19 },
    .{ 11, 13, 15, 18 },
    .{ 10, 12, 15, 17 },
    .{ 10, 12, 14, 16 },
    .{ 9, 11, 13, 15 },
    .{ 9, 11, 12, 14 },
    .{ 8, 10, 12, 14 },
    .{ 8, 9, 11, 13 },
    .{ 7, 9, 11, 12 },
    .{ 7, 9, 10, 12 },
    .{ 7, 8, 10, 11 },
    .{ 6, 8, 9, 11 },
    .{ 6, 7, 9, 10 },
    .{ 6, 7, 8, 9 },
    .{ 2, 2, 2, 2 },
};
const trans_lps = [64]u8{ 0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63 };
const alpha_tab = [52]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226, 255, 255 };
const beta_tab = [52]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18 };
const tc0_tab = [52][3]u8{ .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,0}, .{0,0,1}, .{0,0,1}, .{0,0,1}, .{0,0,1}, .{0,1,1}, .{0,1,1}, .{1,1,1}, .{1,1,1}, .{1,1,1}, .{1,1,1}, .{1,1,2}, .{1,1,2}, .{1,1,2}, .{1,1,2}, .{1,2,3}, .{1,2,3}, .{2,2,3}, .{2,2,4}, .{2,3,4}, .{2,3,4}, .{3,3,5}, .{3,4,6}, .{3,4,6}, .{4,5,7}, .{4,5,8}, .{4,6,9}, .{5,7,10}, .{6,8,11}, .{6,8,13}, .{7,10,14}, .{8,11,16}, .{9,12,18}, .{10,13,20}, .{11,15,23}, .{13,17,25} };

// ---------------------------------------------------------------------------------------------
// CAVLC variable length codes (two-level lookup tables built at comptime)
// ---------------------------------------------------------------------------------------------

const VlcCode = struct { len: u8, code: u16, sym: u8 };

fn Vlc(comptime codes: []const VlcCode) type {
    return struct {
        const maxlen: comptime_int = blk: {
            var m: comptime_int = 0;
            for (codes) |c| {
                if (c.len > m) m = c.len;
            }
            break :blk m;
        };
        const l1: comptime_int = @min(maxlen, 8);
        const l2: comptime_int = if (maxlen > 8) maxlen - 8 else 0;
        const nsub: comptime_int = blk: {
            var used: [256]bool = @splat(false);
            var n: comptime_int = 0;
            for (codes) |c| {
                const len: comptime_int = c.len;
                const code: comptime_int = c.code;
                if (len > l1) {
                    const p = code >> (len - l1);
                    if (!used[p]) {
                        used[p] = true;
                        n += 1;
                    }
                }
            }
            break :blk n;
        };
        const size: comptime_int = (1 << l1) + nsub * (1 << l2);
        const table: [size]u32 = blk: {
            @setEvalBranchQuota(10_000_000);
            var t: [size]u32 = @splat(0);
            var subbase: [256]u32 = @splat(0);
            var next: u32 = 1 << l1;
            for (codes) |c| {
                const len: comptime_int = c.len;
                const code: comptime_int = c.code;
                const sym: u32 = c.sym;
                if (len <= l1) {
                    const shift = l1 - len;
                    const base = code << shift;
                    for (0..(1 << shift)) |k| t[base + k] = sym | (@as(u32, len) << 8);
                } else {
                    const p = code >> (len - l1);
                    if (subbase[p] == 0) {
                        subbase[p] = next;
                        t[p] = 0x8000_0000 | next;
                        next += 1 << l2;
                    }
                    const rem_len = len - l1;
                    const rem = code & ((1 << rem_len) - 1);
                    const shift = l2 - rem_len;
                    const base = subbase[p] + (rem << shift);
                    for (0..(1 << shift)) |k| t[base + k] = sym | (@as(u32, len) << 8);
                }
            }
            break :blk t;
        };

        inline fn decode(br: *BitReader) Error!u32 {
            const p = br.peek32();
            var e = table[p >> (32 - l1)];
            if (l2 > 0) {
                if (e & 0x8000_0000 != 0) e = table[(e & 0xffff) + ((p << l1) >> (32 - l2))];
            }
            const len = (e >> 8) & 0xff;
            if (len == 0) return error.InvalidData;
            br.pos += len;
            return e & 0xff;
        }
    };
}

const ct_codes0 = [_]VlcCode{ .{ .len = 1, .code = 1, .sym = 0 }, .{ .len = 6, .code = 5, .sym = 4 }, .{ .len = 2, .code = 1, .sym = 5 }, .{ .len = 8, .code = 7, .sym = 8 }, .{ .len = 6, .code = 4, .sym = 9 }, .{ .len = 3, .code = 1, .sym = 10 }, .{ .len = 9, .code = 7, .sym = 12 }, .{ .len = 8, .code = 6, .sym = 13 }, .{ .len = 7, .code = 5, .sym = 14 }, .{ .len = 5, .code = 3, .sym = 15 }, .{ .len = 10, .code = 7, .sym = 16 }, .{ .len = 9, .code = 6, .sym = 17 }, .{ .len = 8, .code = 5, .sym = 18 }, .{ .len = 6, .code = 3, .sym = 19 }, .{ .len = 11, .code = 7, .sym = 20 }, .{ .len = 10, .code = 6, .sym = 21 }, .{ .len = 9, .code = 5, .sym = 22 }, .{ .len = 7, .code = 4, .sym = 23 }, .{ .len = 13, .code = 15, .sym = 24 }, .{ .len = 11, .code = 6, .sym = 25 }, .{ .len = 10, .code = 5, .sym = 26 }, .{ .len = 8, .code = 4, .sym = 27 }, .{ .len = 13, .code = 11, .sym = 28 }, .{ .len = 13, .code = 14, .sym = 29 }, .{ .len = 11, .code = 5, .sym = 30 }, .{ .len = 9, .code = 4, .sym = 31 }, .{ .len = 13, .code = 8, .sym = 32 }, .{ .len = 13, .code = 10, .sym = 33 }, .{ .len = 13, .code = 13, .sym = 34 }, .{ .len = 10, .code = 4, .sym = 35 }, .{ .len = 14, .code = 15, .sym = 36 }, .{ .len = 14, .code = 14, .sym = 37 }, .{ .len = 13, .code = 9, .sym = 38 }, .{ .len = 11, .code = 4, .sym = 39 }, .{ .len = 14, .code = 11, .sym = 40 }, .{ .len = 14, .code = 10, .sym = 41 }, .{ .len = 14, .code = 13, .sym = 42 }, .{ .len = 13, .code = 12, .sym = 43 }, .{ .len = 15, .code = 15, .sym = 44 }, .{ .len = 15, .code = 14, .sym = 45 }, .{ .len = 14, .code = 9, .sym = 46 }, .{ .len = 14, .code = 12, .sym = 47 }, .{ .len = 15, .code = 11, .sym = 48 }, .{ .len = 15, .code = 10, .sym = 49 }, .{ .len = 15, .code = 13, .sym = 50 }, .{ .len = 14, .code = 8, .sym = 51 }, .{ .len = 16, .code = 15, .sym = 52 }, .{ .len = 15, .code = 1, .sym = 53 }, .{ .len = 15, .code = 9, .sym = 54 }, .{ .len = 15, .code = 12, .sym = 55 }, .{ .len = 16, .code = 11, .sym = 56 }, .{ .len = 16, .code = 14, .sym = 57 }, .{ .len = 16, .code = 13, .sym = 58 }, .{ .len = 15, .code = 8, .sym = 59 }, .{ .len = 16, .code = 7, .sym = 60 }, .{ .len = 16, .code = 10, .sym = 61 }, .{ .len = 16, .code = 9, .sym = 62 }, .{ .len = 16, .code = 12, .sym = 63 }, .{ .len = 16, .code = 4, .sym = 64 }, .{ .len = 16, .code = 6, .sym = 65 }, .{ .len = 16, .code = 5, .sym = 66 }, .{ .len = 16, .code = 8, .sym = 67 } };
const ct_codes1 = [_]VlcCode{ .{ .len = 2, .code = 3, .sym = 0 }, .{ .len = 6, .code = 11, .sym = 4 }, .{ .len = 2, .code = 2, .sym = 5 }, .{ .len = 6, .code = 7, .sym = 8 }, .{ .len = 5, .code = 7, .sym = 9 }, .{ .len = 3, .code = 3, .sym = 10 }, .{ .len = 7, .code = 7, .sym = 12 }, .{ .len = 6, .code = 10, .sym = 13 }, .{ .len = 6, .code = 9, .sym = 14 }, .{ .len = 4, .code = 5, .sym = 15 }, .{ .len = 8, .code = 7, .sym = 16 }, .{ .len = 6, .code = 6, .sym = 17 }, .{ .len = 6, .code = 5, .sym = 18 }, .{ .len = 4, .code = 4, .sym = 19 }, .{ .len = 8, .code = 4, .sym = 20 }, .{ .len = 7, .code = 6, .sym = 21 }, .{ .len = 7, .code = 5, .sym = 22 }, .{ .len = 5, .code = 6, .sym = 23 }, .{ .len = 9, .code = 7, .sym = 24 }, .{ .len = 8, .code = 6, .sym = 25 }, .{ .len = 8, .code = 5, .sym = 26 }, .{ .len = 6, .code = 8, .sym = 27 }, .{ .len = 11, .code = 15, .sym = 28 }, .{ .len = 9, .code = 6, .sym = 29 }, .{ .len = 9, .code = 5, .sym = 30 }, .{ .len = 6, .code = 4, .sym = 31 }, .{ .len = 11, .code = 11, .sym = 32 }, .{ .len = 11, .code = 14, .sym = 33 }, .{ .len = 11, .code = 13, .sym = 34 }, .{ .len = 7, .code = 4, .sym = 35 }, .{ .len = 12, .code = 15, .sym = 36 }, .{ .len = 11, .code = 10, .sym = 37 }, .{ .len = 11, .code = 9, .sym = 38 }, .{ .len = 9, .code = 4, .sym = 39 }, .{ .len = 12, .code = 11, .sym = 40 }, .{ .len = 12, .code = 14, .sym = 41 }, .{ .len = 12, .code = 13, .sym = 42 }, .{ .len = 11, .code = 12, .sym = 43 }, .{ .len = 12, .code = 8, .sym = 44 }, .{ .len = 12, .code = 10, .sym = 45 }, .{ .len = 12, .code = 9, .sym = 46 }, .{ .len = 11, .code = 8, .sym = 47 }, .{ .len = 13, .code = 15, .sym = 48 }, .{ .len = 13, .code = 14, .sym = 49 }, .{ .len = 13, .code = 13, .sym = 50 }, .{ .len = 12, .code = 12, .sym = 51 }, .{ .len = 13, .code = 11, .sym = 52 }, .{ .len = 13, .code = 10, .sym = 53 }, .{ .len = 13, .code = 9, .sym = 54 }, .{ .len = 13, .code = 12, .sym = 55 }, .{ .len = 13, .code = 7, .sym = 56 }, .{ .len = 14, .code = 11, .sym = 57 }, .{ .len = 13, .code = 6, .sym = 58 }, .{ .len = 13, .code = 8, .sym = 59 }, .{ .len = 14, .code = 9, .sym = 60 }, .{ .len = 14, .code = 8, .sym = 61 }, .{ .len = 14, .code = 10, .sym = 62 }, .{ .len = 13, .code = 1, .sym = 63 }, .{ .len = 14, .code = 7, .sym = 64 }, .{ .len = 14, .code = 6, .sym = 65 }, .{ .len = 14, .code = 5, .sym = 66 }, .{ .len = 14, .code = 4, .sym = 67 } };
const ct_codes2 = [_]VlcCode{ .{ .len = 4, .code = 15, .sym = 0 }, .{ .len = 6, .code = 15, .sym = 4 }, .{ .len = 4, .code = 14, .sym = 5 }, .{ .len = 6, .code = 11, .sym = 8 }, .{ .len = 5, .code = 15, .sym = 9 }, .{ .len = 4, .code = 13, .sym = 10 }, .{ .len = 6, .code = 8, .sym = 12 }, .{ .len = 5, .code = 12, .sym = 13 }, .{ .len = 5, .code = 14, .sym = 14 }, .{ .len = 4, .code = 12, .sym = 15 }, .{ .len = 7, .code = 15, .sym = 16 }, .{ .len = 5, .code = 10, .sym = 17 }, .{ .len = 5, .code = 11, .sym = 18 }, .{ .len = 4, .code = 11, .sym = 19 }, .{ .len = 7, .code = 11, .sym = 20 }, .{ .len = 5, .code = 8, .sym = 21 }, .{ .len = 5, .code = 9, .sym = 22 }, .{ .len = 4, .code = 10, .sym = 23 }, .{ .len = 7, .code = 9, .sym = 24 }, .{ .len = 6, .code = 14, .sym = 25 }, .{ .len = 6, .code = 13, .sym = 26 }, .{ .len = 4, .code = 9, .sym = 27 }, .{ .len = 7, .code = 8, .sym = 28 }, .{ .len = 6, .code = 10, .sym = 29 }, .{ .len = 6, .code = 9, .sym = 30 }, .{ .len = 4, .code = 8, .sym = 31 }, .{ .len = 8, .code = 15, .sym = 32 }, .{ .len = 7, .code = 14, .sym = 33 }, .{ .len = 7, .code = 13, .sym = 34 }, .{ .len = 5, .code = 13, .sym = 35 }, .{ .len = 8, .code = 11, .sym = 36 }, .{ .len = 8, .code = 14, .sym = 37 }, .{ .len = 7, .code = 10, .sym = 38 }, .{ .len = 6, .code = 12, .sym = 39 }, .{ .len = 9, .code = 15, .sym = 40 }, .{ .len = 8, .code = 10, .sym = 41 }, .{ .len = 8, .code = 13, .sym = 42 }, .{ .len = 7, .code = 12, .sym = 43 }, .{ .len = 9, .code = 11, .sym = 44 }, .{ .len = 9, .code = 14, .sym = 45 }, .{ .len = 8, .code = 9, .sym = 46 }, .{ .len = 8, .code = 12, .sym = 47 }, .{ .len = 9, .code = 8, .sym = 48 }, .{ .len = 9, .code = 10, .sym = 49 }, .{ .len = 9, .code = 13, .sym = 50 }, .{ .len = 8, .code = 8, .sym = 51 }, .{ .len = 10, .code = 13, .sym = 52 }, .{ .len = 9, .code = 7, .sym = 53 }, .{ .len = 9, .code = 9, .sym = 54 }, .{ .len = 9, .code = 12, .sym = 55 }, .{ .len = 10, .code = 9, .sym = 56 }, .{ .len = 10, .code = 12, .sym = 57 }, .{ .len = 10, .code = 11, .sym = 58 }, .{ .len = 10, .code = 10, .sym = 59 }, .{ .len = 10, .code = 5, .sym = 60 }, .{ .len = 10, .code = 8, .sym = 61 }, .{ .len = 10, .code = 7, .sym = 62 }, .{ .len = 10, .code = 6, .sym = 63 }, .{ .len = 10, .code = 1, .sym = 64 }, .{ .len = 10, .code = 4, .sym = 65 }, .{ .len = 10, .code = 3, .sym = 66 }, .{ .len = 10, .code = 2, .sym = 67 } };
const ct_codes3 = [_]VlcCode{ .{ .len = 6, .code = 3, .sym = 0 }, .{ .len = 6, .code = 0, .sym = 4 }, .{ .len = 6, .code = 1, .sym = 5 }, .{ .len = 6, .code = 4, .sym = 8 }, .{ .len = 6, .code = 5, .sym = 9 }, .{ .len = 6, .code = 6, .sym = 10 }, .{ .len = 6, .code = 8, .sym = 12 }, .{ .len = 6, .code = 9, .sym = 13 }, .{ .len = 6, .code = 10, .sym = 14 }, .{ .len = 6, .code = 11, .sym = 15 }, .{ .len = 6, .code = 12, .sym = 16 }, .{ .len = 6, .code = 13, .sym = 17 }, .{ .len = 6, .code = 14, .sym = 18 }, .{ .len = 6, .code = 15, .sym = 19 }, .{ .len = 6, .code = 16, .sym = 20 }, .{ .len = 6, .code = 17, .sym = 21 }, .{ .len = 6, .code = 18, .sym = 22 }, .{ .len = 6, .code = 19, .sym = 23 }, .{ .len = 6, .code = 20, .sym = 24 }, .{ .len = 6, .code = 21, .sym = 25 }, .{ .len = 6, .code = 22, .sym = 26 }, .{ .len = 6, .code = 23, .sym = 27 }, .{ .len = 6, .code = 24, .sym = 28 }, .{ .len = 6, .code = 25, .sym = 29 }, .{ .len = 6, .code = 26, .sym = 30 }, .{ .len = 6, .code = 27, .sym = 31 }, .{ .len = 6, .code = 28, .sym = 32 }, .{ .len = 6, .code = 29, .sym = 33 }, .{ .len = 6, .code = 30, .sym = 34 }, .{ .len = 6, .code = 31, .sym = 35 }, .{ .len = 6, .code = 32, .sym = 36 }, .{ .len = 6, .code = 33, .sym = 37 }, .{ .len = 6, .code = 34, .sym = 38 }, .{ .len = 6, .code = 35, .sym = 39 }, .{ .len = 6, .code = 36, .sym = 40 }, .{ .len = 6, .code = 37, .sym = 41 }, .{ .len = 6, .code = 38, .sym = 42 }, .{ .len = 6, .code = 39, .sym = 43 }, .{ .len = 6, .code = 40, .sym = 44 }, .{ .len = 6, .code = 41, .sym = 45 }, .{ .len = 6, .code = 42, .sym = 46 }, .{ .len = 6, .code = 43, .sym = 47 }, .{ .len = 6, .code = 44, .sym = 48 }, .{ .len = 6, .code = 45, .sym = 49 }, .{ .len = 6, .code = 46, .sym = 50 }, .{ .len = 6, .code = 47, .sym = 51 }, .{ .len = 6, .code = 48, .sym = 52 }, .{ .len = 6, .code = 49, .sym = 53 }, .{ .len = 6, .code = 50, .sym = 54 }, .{ .len = 6, .code = 51, .sym = 55 }, .{ .len = 6, .code = 52, .sym = 56 }, .{ .len = 6, .code = 53, .sym = 57 }, .{ .len = 6, .code = 54, .sym = 58 }, .{ .len = 6, .code = 55, .sym = 59 }, .{ .len = 6, .code = 56, .sym = 60 }, .{ .len = 6, .code = 57, .sym = 61 }, .{ .len = 6, .code = 58, .sym = 62 }, .{ .len = 6, .code = 59, .sym = 63 }, .{ .len = 6, .code = 60, .sym = 64 }, .{ .len = 6, .code = 61, .sym = 65 }, .{ .len = 6, .code = 62, .sym = 66 }, .{ .len = 6, .code = 63, .sym = 67 } };
const ct_codes_cdc = [_]VlcCode{ .{ .len = 2, .code = 1, .sym = 0 }, .{ .len = 6, .code = 7, .sym = 4 }, .{ .len = 1, .code = 1, .sym = 5 }, .{ .len = 6, .code = 4, .sym = 8 }, .{ .len = 6, .code = 6, .sym = 9 }, .{ .len = 3, .code = 1, .sym = 10 }, .{ .len = 6, .code = 3, .sym = 12 }, .{ .len = 7, .code = 3, .sym = 13 }, .{ .len = 7, .code = 2, .sym = 14 }, .{ .len = 6, .code = 5, .sym = 15 }, .{ .len = 6, .code = 2, .sym = 16 }, .{ .len = 8, .code = 3, .sym = 17 }, .{ .len = 8, .code = 2, .sym = 18 }, .{ .len = 7, .code = 0, .sym = 19 } };
const tz_codes1 = [_]VlcCode{ .{ .len = 1, .code = 1, .sym = 0 }, .{ .len = 3, .code = 3, .sym = 1 }, .{ .len = 3, .code = 2, .sym = 2 }, .{ .len = 4, .code = 3, .sym = 3 }, .{ .len = 4, .code = 2, .sym = 4 }, .{ .len = 5, .code = 3, .sym = 5 }, .{ .len = 5, .code = 2, .sym = 6 }, .{ .len = 6, .code = 3, .sym = 7 }, .{ .len = 6, .code = 2, .sym = 8 }, .{ .len = 7, .code = 3, .sym = 9 }, .{ .len = 7, .code = 2, .sym = 10 }, .{ .len = 8, .code = 3, .sym = 11 }, .{ .len = 8, .code = 2, .sym = 12 }, .{ .len = 9, .code = 3, .sym = 13 }, .{ .len = 9, .code = 2, .sym = 14 }, .{ .len = 9, .code = 1, .sym = 15 } };
const tz_codes2 = [_]VlcCode{ .{ .len = 3, .code = 7, .sym = 0 }, .{ .len = 3, .code = 6, .sym = 1 }, .{ .len = 3, .code = 5, .sym = 2 }, .{ .len = 3, .code = 4, .sym = 3 }, .{ .len = 3, .code = 3, .sym = 4 }, .{ .len = 4, .code = 5, .sym = 5 }, .{ .len = 4, .code = 4, .sym = 6 }, .{ .len = 4, .code = 3, .sym = 7 }, .{ .len = 4, .code = 2, .sym = 8 }, .{ .len = 5, .code = 3, .sym = 9 }, .{ .len = 5, .code = 2, .sym = 10 }, .{ .len = 6, .code = 3, .sym = 11 }, .{ .len = 6, .code = 2, .sym = 12 }, .{ .len = 6, .code = 1, .sym = 13 }, .{ .len = 6, .code = 0, .sym = 14 } };
const tz_codes3 = [_]VlcCode{ .{ .len = 4, .code = 5, .sym = 0 }, .{ .len = 3, .code = 7, .sym = 1 }, .{ .len = 3, .code = 6, .sym = 2 }, .{ .len = 3, .code = 5, .sym = 3 }, .{ .len = 4, .code = 4, .sym = 4 }, .{ .len = 4, .code = 3, .sym = 5 }, .{ .len = 3, .code = 4, .sym = 6 }, .{ .len = 3, .code = 3, .sym = 7 }, .{ .len = 4, .code = 2, .sym = 8 }, .{ .len = 5, .code = 3, .sym = 9 }, .{ .len = 5, .code = 2, .sym = 10 }, .{ .len = 6, .code = 1, .sym = 11 }, .{ .len = 5, .code = 1, .sym = 12 }, .{ .len = 6, .code = 0, .sym = 13 } };
const tz_codes4 = [_]VlcCode{ .{ .len = 5, .code = 3, .sym = 0 }, .{ .len = 3, .code = 7, .sym = 1 }, .{ .len = 4, .code = 5, .sym = 2 }, .{ .len = 4, .code = 4, .sym = 3 }, .{ .len = 3, .code = 6, .sym = 4 }, .{ .len = 3, .code = 5, .sym = 5 }, .{ .len = 3, .code = 4, .sym = 6 }, .{ .len = 4, .code = 3, .sym = 7 }, .{ .len = 3, .code = 3, .sym = 8 }, .{ .len = 4, .code = 2, .sym = 9 }, .{ .len = 5, .code = 2, .sym = 10 }, .{ .len = 5, .code = 1, .sym = 11 }, .{ .len = 5, .code = 0, .sym = 12 } };
const tz_codes5 = [_]VlcCode{ .{ .len = 4, .code = 5, .sym = 0 }, .{ .len = 4, .code = 4, .sym = 1 }, .{ .len = 4, .code = 3, .sym = 2 }, .{ .len = 3, .code = 7, .sym = 3 }, .{ .len = 3, .code = 6, .sym = 4 }, .{ .len = 3, .code = 5, .sym = 5 }, .{ .len = 3, .code = 4, .sym = 6 }, .{ .len = 3, .code = 3, .sym = 7 }, .{ .len = 4, .code = 2, .sym = 8 }, .{ .len = 5, .code = 1, .sym = 9 }, .{ .len = 4, .code = 1, .sym = 10 }, .{ .len = 5, .code = 0, .sym = 11 } };
const tz_codes6 = [_]VlcCode{ .{ .len = 6, .code = 1, .sym = 0 }, .{ .len = 5, .code = 1, .sym = 1 }, .{ .len = 3, .code = 7, .sym = 2 }, .{ .len = 3, .code = 6, .sym = 3 }, .{ .len = 3, .code = 5, .sym = 4 }, .{ .len = 3, .code = 4, .sym = 5 }, .{ .len = 3, .code = 3, .sym = 6 }, .{ .len = 3, .code = 2, .sym = 7 }, .{ .len = 4, .code = 1, .sym = 8 }, .{ .len = 3, .code = 1, .sym = 9 }, .{ .len = 6, .code = 0, .sym = 10 } };
const tz_codes7 = [_]VlcCode{ .{ .len = 6, .code = 1, .sym = 0 }, .{ .len = 5, .code = 1, .sym = 1 }, .{ .len = 3, .code = 5, .sym = 2 }, .{ .len = 3, .code = 4, .sym = 3 }, .{ .len = 3, .code = 3, .sym = 4 }, .{ .len = 2, .code = 3, .sym = 5 }, .{ .len = 3, .code = 2, .sym = 6 }, .{ .len = 4, .code = 1, .sym = 7 }, .{ .len = 3, .code = 1, .sym = 8 }, .{ .len = 6, .code = 0, .sym = 9 } };
const tz_codes8 = [_]VlcCode{ .{ .len = 6, .code = 1, .sym = 0 }, .{ .len = 4, .code = 1, .sym = 1 }, .{ .len = 5, .code = 1, .sym = 2 }, .{ .len = 3, .code = 3, .sym = 3 }, .{ .len = 2, .code = 3, .sym = 4 }, .{ .len = 2, .code = 2, .sym = 5 }, .{ .len = 3, .code = 2, .sym = 6 }, .{ .len = 3, .code = 1, .sym = 7 }, .{ .len = 6, .code = 0, .sym = 8 } };
const tz_codes9 = [_]VlcCode{ .{ .len = 6, .code = 1, .sym = 0 }, .{ .len = 6, .code = 0, .sym = 1 }, .{ .len = 4, .code = 1, .sym = 2 }, .{ .len = 2, .code = 3, .sym = 3 }, .{ .len = 2, .code = 2, .sym = 4 }, .{ .len = 3, .code = 1, .sym = 5 }, .{ .len = 2, .code = 1, .sym = 6 }, .{ .len = 5, .code = 1, .sym = 7 } };
const tz_codes10 = [_]VlcCode{ .{ .len = 5, .code = 1, .sym = 0 }, .{ .len = 5, .code = 0, .sym = 1 }, .{ .len = 3, .code = 1, .sym = 2 }, .{ .len = 2, .code = 3, .sym = 3 }, .{ .len = 2, .code = 2, .sym = 4 }, .{ .len = 2, .code = 1, .sym = 5 }, .{ .len = 4, .code = 1, .sym = 6 } };
const tz_codes11 = [_]VlcCode{ .{ .len = 4, .code = 0, .sym = 0 }, .{ .len = 4, .code = 1, .sym = 1 }, .{ .len = 3, .code = 1, .sym = 2 }, .{ .len = 3, .code = 2, .sym = 3 }, .{ .len = 1, .code = 1, .sym = 4 }, .{ .len = 3, .code = 3, .sym = 5 } };
const tz_codes12 = [_]VlcCode{ .{ .len = 4, .code = 0, .sym = 0 }, .{ .len = 4, .code = 1, .sym = 1 }, .{ .len = 2, .code = 1, .sym = 2 }, .{ .len = 1, .code = 1, .sym = 3 }, .{ .len = 3, .code = 1, .sym = 4 } };
const tz_codes13 = [_]VlcCode{ .{ .len = 3, .code = 0, .sym = 0 }, .{ .len = 3, .code = 1, .sym = 1 }, .{ .len = 1, .code = 1, .sym = 2 }, .{ .len = 2, .code = 1, .sym = 3 } };
const tz_codes14 = [_]VlcCode{ .{ .len = 2, .code = 0, .sym = 0 }, .{ .len = 2, .code = 1, .sym = 1 }, .{ .len = 1, .code = 1, .sym = 2 } };
const tz_codes15 = [_]VlcCode{ .{ .len = 1, .code = 0, .sym = 0 }, .{ .len = 1, .code = 1, .sym = 1 } };
const tzc_codes1 = [_]VlcCode{ .{ .len = 1, .code = 1, .sym = 0 }, .{ .len = 2, .code = 1, .sym = 1 }, .{ .len = 3, .code = 1, .sym = 2 }, .{ .len = 3, .code = 0, .sym = 3 } };
const tzc_codes2 = [_]VlcCode{ .{ .len = 1, .code = 1, .sym = 0 }, .{ .len = 2, .code = 1, .sym = 1 }, .{ .len = 2, .code = 0, .sym = 2 } };
const tzc_codes3 = [_]VlcCode{ .{ .len = 1, .code = 1, .sym = 0 }, .{ .len = 1, .code = 0, .sym = 1 } };
const run_codes1 = [_]VlcCode{ .{ .len = 1, .code = 1, .sym = 0 }, .{ .len = 1, .code = 0, .sym = 1 } };
const run_codes2 = [_]VlcCode{ .{ .len = 1, .code = 1, .sym = 0 }, .{ .len = 2, .code = 1, .sym = 1 }, .{ .len = 2, .code = 0, .sym = 2 } };
const run_codes3 = [_]VlcCode{ .{ .len = 2, .code = 3, .sym = 0 }, .{ .len = 2, .code = 2, .sym = 1 }, .{ .len = 2, .code = 1, .sym = 2 }, .{ .len = 2, .code = 0, .sym = 3 } };
const run_codes4 = [_]VlcCode{ .{ .len = 2, .code = 3, .sym = 0 }, .{ .len = 2, .code = 2, .sym = 1 }, .{ .len = 2, .code = 1, .sym = 2 }, .{ .len = 3, .code = 1, .sym = 3 }, .{ .len = 3, .code = 0, .sym = 4 } };
const run_codes5 = [_]VlcCode{ .{ .len = 2, .code = 3, .sym = 0 }, .{ .len = 2, .code = 2, .sym = 1 }, .{ .len = 3, .code = 3, .sym = 2 }, .{ .len = 3, .code = 2, .sym = 3 }, .{ .len = 3, .code = 1, .sym = 4 }, .{ .len = 3, .code = 0, .sym = 5 } };
const run_codes6 = [_]VlcCode{ .{ .len = 2, .code = 3, .sym = 0 }, .{ .len = 3, .code = 0, .sym = 1 }, .{ .len = 3, .code = 1, .sym = 2 }, .{ .len = 3, .code = 3, .sym = 3 }, .{ .len = 3, .code = 2, .sym = 4 }, .{ .len = 3, .code = 5, .sym = 5 }, .{ .len = 3, .code = 4, .sym = 6 } };
const run_codes7 = [_]VlcCode{ .{ .len = 3, .code = 7, .sym = 0 }, .{ .len = 3, .code = 6, .sym = 1 }, .{ .len = 3, .code = 5, .sym = 2 }, .{ .len = 3, .code = 4, .sym = 3 }, .{ .len = 3, .code = 3, .sym = 4 }, .{ .len = 3, .code = 2, .sym = 5 }, .{ .len = 3, .code = 1, .sym = 6 }, .{ .len = 4, .code = 1, .sym = 7 }, .{ .len = 5, .code = 1, .sym = 8 }, .{ .len = 6, .code = 1, .sym = 9 }, .{ .len = 7, .code = 1, .sym = 10 }, .{ .len = 8, .code = 1, .sym = 11 }, .{ .len = 9, .code = 1, .sym = 12 }, .{ .len = 10, .code = 1, .sym = 13 }, .{ .len = 11, .code = 1, .sym = 14 } };

const ct_vlc = .{ Vlc(&ct_codes0), Vlc(&ct_codes1), Vlc(&ct_codes2), Vlc(&ct_codes3) };
const ct_cdc_vlc = Vlc(&ct_codes_cdc);
const tz_vlc = .{
    Vlc(&tz_codes1),  Vlc(&tz_codes2),  Vlc(&tz_codes3),  Vlc(&tz_codes4),  Vlc(&tz_codes5),
    Vlc(&tz_codes6),  Vlc(&tz_codes7),  Vlc(&tz_codes8),  Vlc(&tz_codes9),  Vlc(&tz_codes10),
    Vlc(&tz_codes11), Vlc(&tz_codes12), Vlc(&tz_codes13), Vlc(&tz_codes14), Vlc(&tz_codes15),
};
const tzc_vlc = .{ Vlc(&tzc_codes1), Vlc(&tzc_codes2), Vlc(&tzc_codes3) };
const run_vlc = .{ Vlc(&run_codes1), Vlc(&run_codes2), Vlc(&run_codes3), Vlc(&run_codes4), Vlc(&run_codes5), Vlc(&run_codes6), Vlc(&run_codes7) };

fn decodeTotalZeros(br: *BitReader, total: u32, chroma_dc: bool) Error!u32 {
    if (chroma_dc) {
        return switch (total) {
            1 => tzc_vlc[0].decode(br),
            2 => tzc_vlc[1].decode(br),
            else => tzc_vlc[2].decode(br),
        };
    }
    inline for (0..15) |i| {
        if (total == i + 1) return tz_vlc[i].decode(br);
    }
    return error.InvalidData;
}

fn decodeRun(br: *BitReader, zeros_left: u32) Error!u32 {
    inline for (0..6) |i| {
        if (zeros_left == i + 1) return run_vlc[i].decode(br);
    }
    return run_vlc[6].decode(br);
}

/// residual_block_cavlc: writes coefficient levels in scan order into out[0..max_coeff].
/// Returns TotalCoeff. `nc` == -1 selects the chroma DC table.
fn cavlcResidual(br: *BitReader, out: []i32, nc: i32, max_coeff: u32) Error!u32 {
    const tok: u32 = if (nc == -1) try ct_cdc_vlc.decode(br) else if (nc < 2) try ct_vlc[0].decode(br) else if (nc < 4) try ct_vlc[1].decode(br) else if (nc < 8) try ct_vlc[2].decode(br) else try ct_vlc[3].decode(br);
    const total = tok >> 2;
    const t1 = tok & 3;
    if (total == 0) return 0;
    if (total > max_coeff) return error.InvalidData;
    var levels: [16]i32 = undefined;
    var suffix_len: u32 = if (total > 10 and t1 < 3) 1 else 0;
    var i: u32 = 0;
    while (i < total) : (i += 1) {
        if (i < t1) {
            levels[i] = if (br.bit() == 1) -1 else 1;
            continue;
        }
        const p = br.peek32();
        if (p == 0) return error.InvalidData;
        const prefix: u32 = @clz(p);
        br.pos += prefix + 1;
        var level_code: i64 = @as(i64, @min(15, prefix)) << @as(u6, @intCast(suffix_len));
        const size: u32 = if (prefix == 14 and suffix_len == 0) 4 else if (prefix >= 15) prefix - 3 else suffix_len;
        if (size > 0) level_code += br.bits(size);
        if (prefix >= 15 and suffix_len == 0) level_code += 15;
        if (prefix >= 16) level_code += (@as(i64, 1) << @as(u6, @intCast(prefix - 3))) - 4096;
        if (i == t1 and t1 < 3) level_code += 2;
        const level: i64 = if (level_code & 1 == 0) (level_code + 2) >> 1 else (-level_code - 1) >> 1;
        if (suffix_len == 0) suffix_len = 1;
        const abs_level: i64 = if (level < 0) -level else level;
        if (abs_level > (@as(i64, 3) << @as(u6, @intCast(suffix_len - 1))) and suffix_len < 6) suffix_len += 1;
        levels[i] = @truncate(level);
    }
    var zeros_left: u32 = 0;
    if (total < max_coeff) {
        zeros_left = try decodeTotalZeros(br, total, nc == -1);
        if (zeros_left > max_coeff - total) return error.InvalidData;
    }
    var runs: [16]u32 = undefined;
    i = 0;
    while (i + 1 < total) : (i += 1) {
        if (zeros_left > 0) {
            const run = try decodeRun(br, zeros_left);
            if (run > zeros_left) return error.InvalidData;
            runs[i] = run;
            zeros_left -= run;
        } else runs[i] = 0;
    }
    runs[total - 1] = zeros_left;
    var coeff_num: u32 = 0;
    i = total;
    var first = true;
    while (i > 0) {
        i -= 1;
        if (first) {
            coeff_num = runs[i];
            first = false;
        } else coeff_num += runs[i] + 1;
        if (coeff_num >= max_coeff) return error.InvalidData;
        out[coeff_num] = levels[i];
    }
    return total;
}

// ---------------------------------------------------------------------------------------------
// Pictures, decoded picture buffer
// ---------------------------------------------------------------------------------------------

const RefState = enum(u8) { none, short, long };

const Picture = struct {
    buf: []u8 = &.{},
    y: []u8 = &.{},
    u: []u8 = &.{},
    v: []u8 = &.{},
    mb_w: u32 = 0,
    mb_h: u32 = 0,
    // motion, picture-wide 4x4 grid (index (mby*4+y) * mb_w*4 + mbx*4+x)
    mv: [2][][2]i16 = .{ &.{}, &.{} },
    ref: [2][]i8 = .{ &.{}, &.{} },
    refid: [2][]i32 = .{ &.{}, &.{} },
    intra: []bool = &.{}, // per macroblock
    id: i32 = 0,
    poc: i32 = 0,
    frame_num: u32 = 0,
    frame_num_wrap: i32 = 0,
    long_idx: u32 = 0,
    ref_state: RefState = .none,
    output_needed: bool = false,
    in_ready: bool = false,
    decoding: bool = false,
    // output description, captured from the SPS
    crop: [4]u32 = .{ 0, 0, 0, 0 }, // left, right, top, bottom
    full_range: bool = false,
    matrix: u8 = 2,

    fn alloc(allocator: Allocator, mb_w: u32, mb_h: u32) Error!*Picture {
        const p = try allocator.create(Picture);
        errdefer allocator.destroy(p);
        p.* = .{};
        p.mb_w = mb_w;
        p.mb_h = mb_h;
        const luma = @as(usize, mb_w) * mb_h * 256;
        p.buf = try allocator.alloc(u8, luma + luma / 2);
        errdefer allocator.free(p.buf);
        p.y = p.buf[0..luma];
        p.u = p.buf[luma .. luma + luma / 4];
        p.v = p.buf[luma + luma / 4 ..];
        const n4 = @as(usize, mb_w) * mb_h * 16;
        for (0..2) |l| {
            p.mv[l] = try allocator.alloc([2]i16, n4);
            p.ref[l] = try allocator.alloc(i8, n4);
            p.refid[l] = try allocator.alloc(i32, n4);
        }
        p.intra = try allocator.alloc(bool, @as(usize, mb_w) * mb_h);
        return p;
    }

    fn free(self: *Picture, allocator: Allocator) void {
        allocator.free(self.buf);
        for (0..2) |l| {
            allocator.free(self.mv[l]);
            allocator.free(self.ref[l]);
            allocator.free(self.refid[l]);
        }
        allocator.free(self.intra);
        allocator.destroy(self);
    }

    fn isFree(self: *const Picture) bool {
        return self.ref_state == .none and !self.output_needed and !self.in_ready and !self.decoding;
    }
};

/// Output frame: cropped planar 8-bit YUV 4:2:0. The slices stay valid until the next call into the decoder.
pub const Frame = struct {
    width: u32,
    height: u32,
    y: []const u8, // width * height
    u: []const u8, // (width/2) * (height/2)
    v: []const u8,
    poc: i32,
    /// VUI video_full_range_flag
    full_range: bool,
    /// VUI matrix_coefficients (1 = BT.709, 5/6 = BT.601, 2 = unspecified)
    matrix_coefficients: u8,

    /// Converts to packed RGB24 (out.len >= width*height*3). BT.601 limited range unless the VUI
    /// signals BT.709 (matrix_coefficients 1) and/or full range.
    pub fn toRgb(self: *const Frame, out: []u8) Error!void {
        return frameToRgb(self.*, out);
    }
};

// Macroblock flags
const MB_I4 = 1;
const MB_I8 = 2;
const MB_I16 = 4;
const MB_PCM = 8;
const MB_SKIP = 16;
const MB_DIRECT = 32; // B_Skip / B_Direct_16x16
const MB_INTER = 64;
const MB_T8 = 128; // transform_size_8x8_flag
const MB_INTRA = MB_I4 | MB_I8 | MB_I16 | MB_PCM;

const MbState = struct {
    slice: u32 = 0, // global slice counter (0 = never decoded)
    flags: u16 = 0,
    /// bits 0-3 luma cbp, 4-5 chroma cbp, 6/7 Cb/Cr DC coded, 8 luma DC coded
    cbp: u16 = 0,
    qp: u8 = 0,
    qpc: [2]u8 = .{ 0, 0 },
    chroma_pred: u8 = 0,
    direct8: u8 = 0, // bit per 8x8 predicted in direct mode
    nzc: [8]u8 = @splat(0), // chroma AC total coeff, Cb 0..3 then Cr 0..3
    nzmask: u16 = 0, // deblocking: luma 4x4 (raster) containing non-zero coefficients
    dbp: u16 = 0, // index into the per-picture deblocking parameter list
};

const DbParam = struct { idc: u8, alpha: i8, beta: i8, slice: u32 };

const SliceType = enum(u8) { P = 0, B = 1, I = 2 };

const Mmco = struct { op: u8, a: u32 = 0, b: u32 = 0 };

const SliceHeader = struct {
    nal_type: u8 = 0,
    nal_ref_idc: u8 = 0,
    first_mb: u32 = 0,
    slice_type: SliceType = .I,
    pps_id: u32 = 0,
    frame_num: u32 = 0,
    idr: bool = false,
    idr_pic_id: u32 = 0,
    poc_lsb: u32 = 0,
    delta_poc_bottom: i32 = 0,
    delta_poc: [2]i32 = .{ 0, 0 },
    direct_spatial: bool = false,
    num_ref: [2]u32 = .{ 0, 0 },
    cabac_init_idc: u32 = 0,
    qp: i32 = 26,
    db_idc: u32 = 0,
    db_alpha: i32 = 0,
    db_beta: i32 = 0,
    // reference marking
    no_output_prior: bool = false,
    long_term_ref: bool = false,
    adaptive_marking: bool = false,
    mmco: [72]Mmco = undefined,
    n_mmco: u32 = 0,
    // weighted prediction (explicit)
    luma_denom: u32 = 0,
    chroma_denom: u32 = 0,
    luma_w: [2][32]i32 = undefined,
    luma_o: [2][32]i32 = undefined,
    chroma_w: [2][32][2]i32 = undefined,
    chroma_o: [2][32][2]i32 = undefined,
    luma_wflag: [2][32]bool = undefined,
    chroma_wflag: [2][32]bool = undefined,
    // reference list modification
    rplm: [2][33][2]u32 = undefined, // (idc, value)
    n_rplm: [2]u32 = .{ 0, 0 },
    data_bit: usize = 0, // bit position of slice_data in the RBSP
};

// ---------------------------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------------------------

pub const Decoder = struct {
    allocator: Allocator,
    sps: [32]?*Sps = @splat(null),
    pps: [256]?*Pps = @splat(null),
    nal_length_size: u32 = 4,
    rbsp: std.ArrayList(u8) = .empty,

    pool: std.ArrayList(*Picture) = .empty,
    ready: std.ArrayList(*Picture) = .empty,
    out_buf: []u8 = &.{},

    // active sequence
    act_sps: Sps = .{},
    have_act: bool = false,
    mb_w: u32 = 0,
    mb_h: u32 = 0,
    dpb_size: u32 = 16,
    max_reorder: u32 = 16,

    // current picture
    cur: ?*Picture = null,
    cur_hdr: SliceHeader = .{},
    cur_mbs_decoded: u32 = 0,
    cur_mmco5: bool = false,
    cur_top_poc: i32 = 0,
    cur_bottom_poc: i32 = 0,
    cur_poc_msb: i32 = 0,
    cur_frame_num_offset: i32 = 0,
    mbs: []MbState = &.{},
    nz4: []u8 = &.{},
    ipm: []i8 = &.{},
    mvd: [2][][2]u8 = .{ &.{}, &.{} },
    dbp: std.ArrayList(DbParam) = .empty,

    // POC / frame_num state of the previous pictures
    prev_poc_msb: i32 = 0,
    prev_poc_lsb: i32 = 0,
    prev_frame_num_offset: i32 = 0,
    prev_frame_num: u32 = 0,
    prev_ref_frame_num: u32 = 0,
    max_long_idx: ?u32 = null,
    seen_idr: bool = false,

    next_id: i32 = 1,
    slice_counter: u32 = 0,
    pic_first_slice: u32 = 1,
    prev_first_mb: u32 = 0,
    /// Skips the in-loop deblocking filter (non-conforming output; debugging and fast previews only).
    skip_deblock: bool = false,

    // per-slice / per-macroblock working state
    sl: SliceState = undefined,
    mb: MbCtx = undefined,
    cabac: Cabac = undefined,
    br: BitReader = .{ .data = &.{}, .end = 0 },

    pub fn init(allocator: Allocator) Decoder {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Decoder) void {
        const a = self.allocator;
        for (self.sps) |p| if (p) |x| a.destroy(x);
        for (self.pps) |p| if (p) |x| a.destroy(x);
        for (self.pool.items) |p| p.free(a);
        self.pool.deinit(a);
        self.ready.deinit(a);
        self.rbsp.deinit(a);
        self.dbp.deinit(a);
        a.free(self.out_buf);
        self.freePicArrays();
        self.* = undefined;
    }

    fn freePicArrays(self: *Decoder) void {
        const a = self.allocator;
        a.free(self.mbs);
        a.free(self.nz4);
        a.free(self.ipm);
        a.free(self.mvd[0]);
        a.free(self.mvd[1]);
        self.mbs = &.{};
        self.nz4 = &.{};
        self.ipm = &.{};
        self.mvd = .{ &.{}, &.{} };
    }

    /// Reads an avcC (AVCDecoderConfigurationRecord) and feeds its SPS/PPS.
    pub fn initFromAvcC(self: *Decoder, extradata: []const u8) Error!void {
        if (extradata.len < 7 or extradata[0] != 1) return error.InvalidData;
        self.nal_length_size = @as(u32, extradata[4] & 3) + 1;
        if (self.nal_length_size == 3) return error.InvalidData;
        var pos: usize = 5;
        var nsets: u32 = extradata[pos] & 31;
        pos += 1;
        var pass: u32 = 0;
        while (pass < 2) : (pass += 1) {
            var i: u32 = 0;
            while (i < nsets) : (i += 1) {
                if (pos + 2 > extradata.len) return error.InvalidData;
                const len = std.mem.readInt(u16, extradata[pos..][0..2], .big);
                pos += 2;
                if (pos + len > extradata.len) return error.InvalidData;
                try self.feed(extradata[pos .. pos + len]);
                pos += len;
            }
            if (pass == 0) {
                if (pos >= extradata.len) return error.InvalidData;
                nsets = extradata[pos];
                pos += 1;
            }
        }
    }

    /// Decodes one length-prefixed access unit/sample (MP4 'avc1' samples), using the NAL length size from avcC.
    pub fn decodeAvcSample(self: *Decoder, sample: []const u8) Error!void {
        var pos: usize = 0;
        const n = self.nal_length_size;
        while (pos + n <= sample.len) {
            var len: usize = 0;
            for (0..n) |k| len = (len << 8) | sample[pos + k];
            pos += n;
            if (len > sample.len - pos) return error.InvalidData;
            if (len > 0) try self.feed(sample[pos .. pos + len]);
            pos += len;
        }
    }

    /// Decodes an Annex-B byte stream buffer (start-code delimited, complete NAL units).
    /// Decoding continues after a NAL unit that fails; the first error is returned at the end.
    /// Every output frame keeps its picture buffer until nextFrame() returns it, so feeding a long
    /// stream in one call holds all of its frames in memory; call nextFrame() often to avoid that.
    pub fn decodeAnnexB(self: *Decoder, data: []const u8) Error!void {
        var first_err: ?Error = null;
        var i: usize = 0;
        // find first start code
        var start: ?usize = null;
        while (i + 2 < data.len) {
            if (data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 1) {
                const nal_start = i + 3;
                if (start) |s| {
                    var e = i;
                    while (e > s and data[e - 1] == 0) e -= 1;
                    if (e > s) self.feed(data[s..e]) catch |err| {
                        if (err == error.OutOfMemory) return err;
                        if (first_err == null) first_err = err;
                    };
                }
                start = nal_start;
                i = nal_start;
            } else i += 1;
        }
        if (start) |s| {
            var e = data.len;
            while (e > s and data[e - 1] == 0) e -= 1;
            if (e > s) self.feed(data[s..e]) catch |err| {
                if (err == error.OutOfMemory) return err;
                if (first_err == null) first_err = err;
            };
        }
        if (first_err) |e| return e;
    }

    pub fn decodeNal(self: *Decoder, nal: []const u8) Error!void {
        return self.feed(nal);
    }

    /// Decodes one NAL unit (without start code / length prefix).
    pub fn feed(self: *Decoder, nal: []const u8) Error!void {
        if (nal.len < 1) return;
        const hdr = nal[0];
        if (hdr & 0x80 != 0) return error.InvalidData;
        const nal_type = hdr & 31;
        const nal_ref_idc = (hdr >> 5) & 3;
        switch (nal_type) {
            1, 5, 7, 8 => {},
            9, 10, 11 => {
                try self.finishPicture();
                return;
            },
            2, 3, 4, 14, 15, 20, 21 => return error.Unsupported,
            else => return,
        }
        // unescape
        self.rbsp.clearRetainingCapacity();
        try self.rbsp.ensureTotalCapacity(self.allocator, nal.len + 16);
        var zeros: u32 = 0;
        for (nal[1..]) |b| {
            if (zeros >= 2 and b == 3) {
                zeros = 0;
                continue;
            }
            self.rbsp.appendAssumeCapacity(b);
            zeros = if (b == 0) zeros + 1 else 0;
        }
        const payload_len = self.rbsp.items.len;
        for (0..16) |_| self.rbsp.appendAssumeCapacity(0);
        const data = self.rbsp.items[0..payload_len];
        var br = BitReader.init(self.rbsp.items);
        br.end = payload_len * 8;
        switch (nal_type) {
            7 => {
                var tmp: Sps = undefined;
                const id = try parseSps(&br, &tmp);
                if (self.sps[id] == null) self.sps[id] = try self.allocator.create(Sps);
                self.sps[id].?.* = tmp;
            },
            8 => {
                var tmp: Pps = undefined;
                const id = try parsePps(&br, &tmp, &self.sps, rbspStopBit(data));
                if (self.pps[id] == null) self.pps[id] = try self.allocator.create(Pps);
                self.pps[id].?.* = tmp;
            },
            else => try self.decodeSlice(&br, data, nal_type, nal_ref_idc),
        }
    }

    /// Next frame in display order, or null. The returned slices stay valid until the next decoder call.
    pub fn nextFrame(self: *Decoder) ?Frame {
        if (self.ready.items.len == 0) return null;
        const p = self.ready.orderedRemove(0);
        p.in_ready = false;
        const W = p.mb_w * 16;
        const H = p.mb_h * 16;
        const w = W - p.crop[0] - p.crop[1];
        const h = H - p.crop[2] - p.crop[3];
        const need = @as(usize, w) * h * 3 / 2;
        if (self.out_buf.len < need) {
            const nb = self.allocator.alloc(u8, need) catch return null;
            self.allocator.free(self.out_buf);
            self.out_buf = nb;
        }
        const oy = self.out_buf[0 .. w * h];
        const ou = self.out_buf[w * h .. w * h + (w / 2) * (h / 2)];
        const ov = self.out_buf[w * h + (w / 2) * (h / 2) .. w * h + 2 * ((w / 2) * (h / 2))];
        for (0..h) |r| @memcpy(oy[r * w .. r * w + w], p.y[(r + p.crop[2]) * W + p.crop[0] ..][0..w]);
        const cw = w / 2;
        const CW = W / 2;
        for (0..h / 2) |r| {
            const src_off = (r + p.crop[2] / 2) * CW + p.crop[0] / 2;
            @memcpy(ou[r * cw .. r * cw + cw], p.u[src_off..][0..cw]);
            @memcpy(ov[r * cw .. r * cw + cw], p.v[src_off..][0..cw]);
        }
        return .{ .width = w, .height = h, .y = oy, .u = ou, .v = ov, .poc = p.poc, .full_range = p.full_range, .matrix_coefficients = p.matrix };
    }

    /// End of stream: finishes the current picture and releases every frame held for reordering.
    pub fn flush(self: *Decoder) Error!void {
        try self.finishPicture();
        try self.bumpAll();
    }

    // ---------------------------------------------------------------- picture management

    fn getPicture(self: *Decoder) Error!*Picture {
        for (self.pool.items) |p| {
            if (p.isFree() and p.mb_w == self.mb_w and p.mb_h == self.mb_h) return p;
        }
        // drop free pictures of another size
        var i: usize = 0;
        while (i < self.pool.items.len) {
            const p = self.pool.items[i];
            if (p.isFree() and (p.mb_w != self.mb_w or p.mb_h != self.mb_h)) {
                p.free(self.allocator);
                _ = self.pool.swapRemove(i);
            } else i += 1;
        }
        // DPB (<= 16) + pictures waiting for bumping (<= 16) + current: a valid stream never needs
        // more. Frames already in the ready queue are not counted: they wait for nextFrame().
        var busy: usize = 0;
        for (self.pool.items) |p| busy += @intFromBool(!p.in_ready);
        if (busy > 40) return error.InvalidData;
        const p = try Picture.alloc(self.allocator, self.mb_w, self.mb_h);
        errdefer p.free(self.allocator);
        try self.pool.append(self.allocator, p);
        return p;
    }

    fn outputPic(self: *Decoder, p: *Picture) Error!void {
        p.output_needed = false;
        p.in_ready = true;
        try self.ready.append(self.allocator, p);
    }

    fn bumpOne(self: *Decoder) Error!bool {
        var best: ?*Picture = null;
        for (self.pool.items) |p| {
            if (p.output_needed and (best == null or p.poc < best.?.poc)) best = p;
        }
        if (best) |b| {
            try self.outputPic(b);
            return true;
        }
        return false;
    }

    fn bumpAll(self: *Decoder) Error!void {
        while (try self.bumpOne()) {}
    }

    fn numWaiting(self: *Decoder) u32 {
        var n: u32 = 0;
        for (self.pool.items) |p| {
            if (p.output_needed) n += 1;
        }
        return n;
    }

    /// Activates the SPS of a new picture; a change of resolution flushes the DPB.
    fn activateSps(self: *Decoder, sps: *const Sps) Error!void {
        const changed = !self.have_act or sps.mb_width != self.mb_w or sps.mb_height != self.mb_h or
            sps.max_num_ref_frames != self.act_sps.max_num_ref_frames;
        self.act_sps = sps.*;
        if (!changed) return;
        if (self.have_act) {
            try self.bumpAll();
            for (self.pool.items) |p| p.ref_state = .none;
        }
        self.have_act = true;
        self.mb_w = sps.mb_width;
        self.mb_h = sps.mb_height;
        self.freePicArrays();
        const n = @as(usize, self.mb_w) * self.mb_h;
        const a = self.allocator;
        self.mbs = try a.alloc(MbState, n);
        @memset(self.mbs, .{});
        self.nz4 = try a.alloc(u8, n * 16);
        self.ipm = try a.alloc(i8, n * 16);
        self.mvd[0] = try a.alloc([2]u8, n * 16);
        self.mvd[1] = try a.alloc([2]u8, n * 16);
        // DPB size from the level limits
        const max_dpb_mbs: u32 = switch (sps.level_idc) {
            9, 10 => 396,
            11 => 900,
            12, 13, 20 => 2376,
            21 => 4752,
            22, 30 => 8100,
            31 => 18000,
            32 => 20480,
            40, 41 => 32768,
            42 => 34816,
            50 => 110400,
            51, 52 => 184320,
            else => 696320,
        };
        var dpb: u32 = @intCast(@min(16, max_dpb_mbs / @max(1, n)));
        dpb = @max(dpb, sps.max_num_ref_frames);
        if (sps.has_reorder_info and sps.max_dec_frame_buffering > 0) dpb = @max(@min(16, sps.max_dec_frame_buffering), sps.max_num_ref_frames);
        self.dpb_size = @max(dpb, 1);
        self.max_reorder = if (sps.has_reorder_info) sps.max_num_reorder_frames else self.dpb_size;
    }

    // ---------------------------------------------------------------- slice header

    fn parseSliceHeader(self: *Decoder, br: *BitReader, h: *SliceHeader, nal_type: u8, nal_ref_idc: u8) Error!void {
        h.* = .{};
        h.nal_type = nal_type;
        h.nal_ref_idc = nal_ref_idc;
        h.idr = nal_type == 5;
        h.first_mb = try br.ue();
        const st = try br.ueMax(9);
        h.slice_type = switch (st % 5) {
            0 => .P,
            1 => .B,
            2 => .I,
            else => return error.Unsupported, // SP / SI
        };
        h.pps_id = try br.ueMax(255);
        const pps = self.pps[h.pps_id] orelse return error.InvalidData;
        const sps = self.sps[pps.sps_id] orelse return error.InvalidData;
        if (sps.mbaff) return error.Unsupported;
        h.frame_num = br.bits(sps.log2_max_frame_num);
        if (!sps.frame_mbs_only) {
            if (br.flag()) return error.Unsupported; // field picture
        }
        if (h.idr) h.idr_pic_id = try br.ueMax(65535);
        if (sps.poc_type == 0) {
            h.poc_lsb = br.bits(sps.log2_max_poc_lsb);
            if (pps.bottom_field_pic_order_present) h.delta_poc_bottom = try br.se();
        } else if (sps.poc_type == 1 and !sps.delta_pic_order_always_zero) {
            h.delta_poc[0] = try br.se();
            if (pps.bottom_field_pic_order_present) h.delta_poc[1] = try br.se();
        }
        if (pps.redundant_pic_cnt_present) {
            if ((try br.ue()) != 0) return error.Unsupported; // redundant slice
        }
        if (h.slice_type == .B) h.direct_spatial = br.flag();
        if (h.slice_type != .I) {
            h.num_ref = pps.num_ref_idx_default;
            if (br.flag()) {
                h.num_ref[0] = (try br.ueMax(31)) + 1;
                if (h.slice_type == .B) h.num_ref[1] = (try br.ueMax(31)) + 1;
            }
            if (h.num_ref[0] > 16 or h.num_ref[1] > 16) return error.InvalidData; // frames: at most 16
            if (h.slice_type == .P) h.num_ref[1] = 0;
            // ref_pic_list_modification
            const nl: u32 = if (h.slice_type == .B) 2 else 1;
            for (0..nl) |l| {
                if (br.flag()) {
                    while (true) {
                        const idc = try br.ueMax(5);
                        if (idc == 3) break;
                        if (idc > 2) return error.InvalidData;
                        if (h.n_rplm[l] >= 33) return error.InvalidData;
                        const v = try br.ue();
                        h.rplm[l][h.n_rplm[l]] = .{ idc, v };
                        h.n_rplm[l] += 1;
                        if (br.overrun()) return error.InvalidData;
                    }
                }
            }
            if ((pps.weighted_pred and h.slice_type == .P) or (pps.weighted_bipred_idc == 1 and h.slice_type == .B)) {
                h.luma_denom = try br.ueMax(7);
                h.chroma_denom = try br.ueMax(7);
                for (0..nl) |l| {
                    for (0..h.num_ref[l]) |i| {
                        h.luma_wflag[l][i] = br.flag();
                        if (h.luma_wflag[l][i]) {
                            h.luma_w[l][i] = try br.seRange(-128, 127);
                            h.luma_o[l][i] = try br.seRange(-128, 127);
                        } else {
                            h.luma_w[l][i] = @as(i32, 1) << @intCast(h.luma_denom);
                            h.luma_o[l][i] = 0;
                        }
                        h.chroma_wflag[l][i] = br.flag();
                        for (0..2) |c| {
                            if (h.chroma_wflag[l][i]) {
                                h.chroma_w[l][i][c] = try br.seRange(-128, 127);
                                h.chroma_o[l][i][c] = try br.seRange(-128, 127);
                            } else {
                                h.chroma_w[l][i][c] = @as(i32, 1) << @intCast(h.chroma_denom);
                                h.chroma_o[l][i][c] = 0;
                            }
                        }
                    }
                }
            }
        }
        if (nal_ref_idc != 0) {
            if (h.idr) {
                h.no_output_prior = br.flag();
                h.long_term_ref = br.flag();
            } else {
                h.adaptive_marking = br.flag();
                if (h.adaptive_marking) {
                    while (true) {
                        const op = try br.ueMax(6);
                        if (op == 0) break;
                        if (h.n_mmco >= h.mmco.len) return error.InvalidData;
                        var m = Mmco{ .op = @intCast(op) };
                        if (op == 1 or op == 3) m.a = try br.ue();
                        if (op == 2) m.a = try br.ue();
                        if (op == 3 or op == 6) m.b = try br.ueMax(31);
                        if (op == 4) m.a = try br.ueMax(32);
                        h.mmco[h.n_mmco] = m;
                        h.n_mmco += 1;
                        if (br.overrun()) return error.InvalidData;
                    }
                }
            }
        }
        if (pps.cabac and h.slice_type != .I) h.cabac_init_idc = try br.ueMax(2);
        h.qp = pps.pic_init_qp + try br.seRange(-87, 77);
        if (h.qp < 0 or h.qp > 51) return error.InvalidData;
        if (pps.deblocking_control) {
            h.db_idc = try br.ueMax(2);
            if (h.db_idc != 1) {
                h.db_alpha = 2 * try br.seRange(-6, 6);
                h.db_beta = 2 * try br.seRange(-6, 6);
            }
        }
        if (br.overrun()) return error.InvalidData;
        h.data_bit = br.pos;
    }

    fn isNewPicture(self: *Decoder, h: *const SliceHeader) bool {
        if (self.cur == null) return true;
        const c = &self.cur_hdr;
        if (h.first_mb == 0) return true;
        if (h.frame_num != c.frame_num or h.pps_id != c.pps_id or (h.nal_ref_idc == 0) != (c.nal_ref_idc == 0) or
            h.idr != c.idr or h.poc_lsb != c.poc_lsb or h.delta_poc_bottom != c.delta_poc_bottom or
            h.delta_poc[0] != c.delta_poc[0] or h.delta_poc[1] != c.delta_poc[1]) return true;
        if (h.idr and h.idr_pic_id != c.idr_pic_id) return true;
        return false;
    }

    // ---------------------------------------------------------------- POC (8.2.1)

    fn computePoc(self: *Decoder, h: *const SliceHeader, sps: *const Sps) void {
        const max_frame_num: i32 = @as(i32, 1) << sps.log2_max_frame_num;
        switch (sps.poc_type) {
            0 => {
                if (h.idr) {
                    self.prev_poc_msb = 0;
                    self.prev_poc_lsb = 0;
                }
                const max_lsb: i32 = @as(i32, 1) << sps.log2_max_poc_lsb;
                const lsb: i32 = @intCast(h.poc_lsb);
                var msb: i32 = self.prev_poc_msb;
                if (lsb < self.prev_poc_lsb and self.prev_poc_lsb - lsb >= @divTrunc(max_lsb, 2)) {
                    msb = self.prev_poc_msb +% max_lsb;
                } else if (lsb > self.prev_poc_lsb and lsb - self.prev_poc_lsb > @divTrunc(max_lsb, 2)) {
                    msb = self.prev_poc_msb -% max_lsb;
                }
                self.cur_poc_msb = msb;
                self.cur_top_poc = msb +% lsb;
                self.cur_bottom_poc = self.cur_top_poc +% h.delta_poc_bottom;
            },
            1 => {
                var fno: i32 = 0;
                if (!h.idr) {
                    fno = if (self.prev_frame_num > h.frame_num) self.prev_frame_num_offset +% max_frame_num else self.prev_frame_num_offset;
                }
                self.cur_frame_num_offset = fno;
                const cycle = sps.num_ref_frames_in_poc_cycle;
                var abs_fn: i64 = if (cycle != 0) @as(i64, fno) + h.frame_num else 0;
                if (h.nal_ref_idc == 0 and abs_fn > 0) abs_fn -= 1;
                var expected: i64 = 0;
                if (abs_fn > 0) {
                    var delta_cycle: i64 = 0;
                    for (0..cycle) |i| delta_cycle += sps.offset_for_ref_frame[i];
                    const cnt = @divTrunc(abs_fn - 1, cycle);
                    const in_cycle: usize = @intCast(@mod(abs_fn - 1, cycle));
                    expected = cnt * delta_cycle;
                    for (0..in_cycle + 1) |i| expected += sps.offset_for_ref_frame[i];
                }
                if (h.nal_ref_idc == 0) expected += sps.offset_for_non_ref_pic;
                const top: i64 = expected + h.delta_poc[0];
                const bottom: i64 = top + sps.offset_for_top_to_bottom + h.delta_poc[1];
                self.cur_top_poc = @truncate(top);
                self.cur_bottom_poc = @truncate(bottom);
            },
            else => {
                var fno: i32 = 0;
                if (!h.idr) {
                    fno = if (self.prev_frame_num > h.frame_num) self.prev_frame_num_offset +% max_frame_num else self.prev_frame_num_offset;
                }
                self.cur_frame_num_offset = fno;
                var t: i32 = 0;
                if (!h.idr) {
                    t = 2 *% (fno +% @as(i32, @intCast(h.frame_num)));
                    if (h.nal_ref_idc == 0) t -%= 1;
                }
                self.cur_top_poc = t;
                self.cur_bottom_poc = t;
            },
        }
    }

    // ---------------------------------------------------------------- picture start / end

    fn startPicture(self: *Decoder, h: *const SliceHeader) Error!void {
        const pps = self.pps[h.pps_id].?;
        const sps = self.sps[pps.sps_id].?;
        try self.activateSps(sps);
        if (h.idr) self.seen_idr = true;
        const max_frame_num: u32 = @as(u32, 1) << sps.log2_max_frame_num;
        // frame_num gaps (8.2.5.2): insert "non-existing" short-term frames for the sliding window
        if (!h.idr and self.seen_idr and h.frame_num != self.prev_ref_frame_num and
            h.frame_num != (self.prev_ref_frame_num + 1) % max_frame_num)
        {
            var missing = (h.frame_num + max_frame_num - self.prev_ref_frame_num - 1) % max_frame_num;
            var fnum = (self.prev_ref_frame_num + 1) % max_frame_num;
            if (missing > sps.max_num_ref_frames) {
                fnum = (fnum + missing - sps.max_num_ref_frames) % max_frame_num;
                missing = sps.max_num_ref_frames;
            }
            var prev_pic: ?*Picture = null;
            for (self.pool.items) |p| {
                if (p.ref_state == .short and (prev_pic == null or p.id > prev_pic.?.id)) prev_pic = p;
            }
            var k: u32 = 0;
            while (k < missing) : (k += 1) {
                const p = try self.getPicture();
                p.decoding = true;
                if (prev_pic) |pp| {
                    @memcpy(p.buf, pp.buf);
                } else @memset(p.buf, 128);
                for (0..2) |l| {
                    @memset(p.mv[l], .{ 0, 0 });
                    @memset(p.ref[l], -1);
                    @memset(p.refid[l], -1);
                }
                @memset(p.intra, true);
                p.id = self.next_id;
                self.next_id +%= 1;
                p.frame_num = fnum;
                p.poc = if (prev_pic) |pp| pp.poc else 0;
                self.slidingWindow(fnum, max_frame_num);
                p.ref_state = .short;
                p.decoding = false;
                self.prev_ref_frame_num = fnum;
                self.prev_frame_num = fnum;
                if (sps.poc_type != 0) {
                    self.prev_frame_num_offset = if (self.prev_frame_num > fnum) self.prev_frame_num_offset +% @as(i32, @intCast(max_frame_num)) else self.prev_frame_num_offset;
                }
                fnum = (fnum + 1) % max_frame_num;
            }
        }
        const p = try self.getPicture();
        p.decoding = true;
        p.id = self.next_id;
        self.next_id +%= 1;
        p.frame_num = h.frame_num;
        p.ref_state = .none;
        p.output_needed = false;
        p.crop = .{ sps.crop_left, sps.crop_right, sps.crop_top, sps.crop_bottom };
        p.full_range = sps.full_range;
        p.matrix = sps.matrix_coefficients;
        self.computePoc(h, sps);
        p.poc = @min(self.cur_top_poc, self.cur_bottom_poc);
        self.cur = p;
        self.cur_hdr = h.*;
        self.cur_mbs_decoded = 0;
        self.cur_mmco5 = false;
        self.dbp.clearRetainingCapacity();
        // undecoded macroblocks must look intra / unavailable for later pictures
        @memset(p.intra, true);
        for (0..2) |l| {
            @memset(p.ref[l], -1);
            @memset(p.refid[l], -1);
            @memset(p.mv[l], .{ 0, 0 });
        }
    }

    fn slidingWindow(self: *Decoder, cur_frame_num: u32, max_frame_num: u32) void {
        var n: u32 = 0;
        var oldest: ?*Picture = null;
        var oldest_wrap: i64 = 0;
        for (self.pool.items) |p| {
            if (p.ref_state == .none) continue;
            n += 1;
            if (p.ref_state == .short) {
                const wrap: i64 = if (p.frame_num > cur_frame_num) @as(i64, p.frame_num) - max_frame_num else p.frame_num;
                if (oldest == null or wrap < oldest_wrap) {
                    oldest = p;
                    oldest_wrap = wrap;
                }
            }
        }
        if (n >= @max(self.act_sps.max_num_ref_frames, 1)) {
            if (oldest) |o| o.ref_state = .none;
        }
    }

    fn findShort(self: *Decoder, pic_num: i64, cur_frame_num: u32, max_frame_num: u32) ?*Picture {
        for (self.pool.items) |p| {
            if (p.ref_state != .short or p.decoding) continue;
            const wrap: i64 = if (p.frame_num > cur_frame_num) @as(i64, p.frame_num) - max_frame_num else p.frame_num;
            if (wrap == pic_num) return p;
        }
        return null;
    }

    fn findLong(self: *Decoder, idx: u32) ?*Picture {
        for (self.pool.items) |p| {
            if (p.ref_state == .long and !p.decoding and p.long_idx == idx) return p;
        }
        return null;
    }

    /// Reference marking (8.2.5), output (C.4) and bookkeeping for a completely decoded picture.
    fn finishPicture(self: *Decoder) Error!void {
        const p = self.cur orelse return;
        self.cur = null;
        defer p.decoding = false;
        const h = &self.cur_hdr;
        const sps = &self.act_sps;
        const max_frame_num: u32 = @as(u32, 1) << sps.log2_max_frame_num;

        if (!self.skip_deblock) self.deblockPicture(p);

        var mmco5 = false;
        if (h.nal_ref_idc != 0) {
            if (h.idr) {
                for (self.pool.items) |q| {
                    if (q != p) q.ref_state = .none;
                }
                if (h.long_term_ref) {
                    p.ref_state = .long;
                    p.long_idx = 0;
                    self.max_long_idx = 0;
                } else {
                    p.ref_state = .short;
                    self.max_long_idx = null;
                }
            } else {
                var marked_long = false;
                if (h.adaptive_marking) {
                    for (h.mmco[0..h.n_mmco]) |m| {
                        switch (m.op) {
                            1 => {
                                const pn = @as(i64, h.frame_num) - (@as(i64, m.a) + 1);
                                if (self.findShort(pn, h.frame_num, max_frame_num)) |q| q.ref_state = .none;
                            },
                            2 => {
                                if (self.findLong(m.a)) |q| q.ref_state = .none;
                            },
                            3 => {
                                const pn = @as(i64, h.frame_num) - (@as(i64, m.a) + 1);
                                if (self.findShort(pn, h.frame_num, max_frame_num)) |q| {
                                    if (self.findLong(m.b)) |o| {
                                        if (o != q) o.ref_state = .none;
                                    }
                                    q.ref_state = .long;
                                    q.long_idx = m.b;
                                }
                            },
                            4 => {
                                self.max_long_idx = if (m.a == 0) null else m.a - 1;
                                for (self.pool.items) |q| {
                                    if (q.ref_state == .long and q != p and (self.max_long_idx == null or q.long_idx > self.max_long_idx.?)) q.ref_state = .none;
                                }
                            },
                            5 => {
                                for (self.pool.items) |q| {
                                    if (q != p) q.ref_state = .none;
                                }
                                self.max_long_idx = null;
                                mmco5 = true;
                            },
                            6 => {
                                if (self.findLong(m.b)) |o| {
                                    if (o != p) o.ref_state = .none;
                                }
                                p.ref_state = .long;
                                p.long_idx = m.b;
                                marked_long = true;
                            },
                            else => {},
                        }
                    }
                } else {
                    self.slidingWindow(h.frame_num, max_frame_num);
                }
                if (!marked_long) p.ref_state = .short;
                // keep the DPB bounded on non-conforming streams
                var guard: u32 = 0;
                while (guard < 32) : (guard += 1) {
                    var n: u32 = 0;
                    for (self.pool.items) |q| {
                        if (q.ref_state != .none) n += 1;
                    }
                    if (n <= @max(sps.max_num_ref_frames, 1)) break;
                    var victim: ?*Picture = null;
                    for (self.pool.items) |q| {
                        if (q == p or q.ref_state == .none) continue;
                        if (victim == null or q.id < victim.?.id) victim = q;
                    }
                    if (victim) |v| v.ref_state = .none else break;
                }
            }
        }

        // POC bookkeeping for the next picture
        if (mmco5) {
            const tmp = @min(self.cur_top_poc, self.cur_bottom_poc);
            self.cur_top_poc -%= tmp;
            self.cur_bottom_poc -%= tmp;
            p.poc = 0;
        }
        if (h.nal_ref_idc != 0) {
            if (mmco5) {
                self.prev_poc_msb = 0;
                self.prev_poc_lsb = self.cur_top_poc;
            } else {
                self.prev_poc_msb = self.cur_poc_msb;
                self.prev_poc_lsb = @intCast(h.poc_lsb);
            }
            self.prev_ref_frame_num = if (mmco5) 0 else h.frame_num;
        }
        self.prev_frame_num_offset = if (mmco5) 0 else self.cur_frame_num_offset;
        self.prev_frame_num = if (mmco5) 0 else h.frame_num;

        // output (bumping)
        if (h.idr or mmco5) try self.bumpAll();
        p.output_needed = true;
        while (self.numWaiting() > self.max_reorder) {
            if (!try self.bumpOne()) break;
        }
        // DPB fullness
        while (true) {
            var n: u32 = 0;
            for (self.pool.items) |q| {
                if (q.ref_state != .none or q.output_needed) n += 1;
            }
            if (n <= self.dpb_size) break;
            if (!try self.bumpOne()) break;
        }
    }

    // ---------------------------------------------------------------- reference lists (8.2.4)

    fn buildRefLists(self: *Decoder, h: *const SliceHeader, cur: *Picture) Error!void {
        const s = &self.sl;
        const max_frame_num: u32 = @as(u32, 1) << self.act_sps.log2_max_frame_num;
        var shorts: [32]*Picture = undefined;
        var longs: [32]*Picture = undefined;
        var ns: usize = 0;
        var nl: usize = 0;
        for (self.pool.items) |p| {
            if (p == cur or p.decoding) continue;
            switch (p.ref_state) {
                .short => {
                    p.frame_num_wrap = if (p.frame_num > h.frame_num) @as(i32, @intCast(p.frame_num)) - @as(i32, @intCast(max_frame_num)) else @intCast(p.frame_num);
                    if (ns < 32) {
                        shorts[ns] = p;
                        ns += 1;
                    }
                },
                .long => if (nl < 32) {
                    longs[nl] = p;
                    nl += 1;
                },
                .none => {},
            }
        }
        // sort long-term by LongTermPicNum ascending
        std.mem.sort(*Picture, longs[0..nl], {}, struct {
            fn lt(_: void, a: *Picture, b: *Picture) bool {
                return a.long_idx < b.long_idx;
            }
        }.lt);
        var cand: [2][64]?*Picture = @splat(@splat(null));
        var ninit: [2]usize = .{ 0, 0 };
        if (h.slice_type == .P) {
            std.mem.sort(*Picture, shorts[0..ns], {}, struct {
                fn lt(_: void, a: *Picture, b: *Picture) bool {
                    return a.frame_num_wrap > b.frame_num_wrap;
                }
            }.lt);
            for (shorts[0..ns]) |p| {
                cand[0][ninit[0]] = p;
                ninit[0] += 1;
            }
            for (longs[0..nl]) |p| {
                cand[0][ninit[0]] = p;
                ninit[0] += 1;
            }
        } else if (h.slice_type == .B) {
            std.mem.sort(*Picture, shorts[0..ns], {}, struct {
                fn lt(_: void, a: *Picture, b: *Picture) bool {
                    return a.poc < b.poc;
                }
            }.lt);
            const cpoc = cur.poc;
            for (0..2) |l| {
                var n: usize = 0;
                if (l == 0) {
                    // POC < cur descending, then POC > cur ascending
                    var i = ns;
                    while (i > 0) {
                        i -= 1;
                        if (shorts[i].poc <= cpoc) {
                            cand[0][n] = shorts[i];
                            n += 1;
                        }
                    }
                    for (shorts[0..ns]) |p| if (p.poc > cpoc) {
                        cand[0][n] = p;
                        n += 1;
                    };
                } else {
                    for (shorts[0..ns]) |p| if (p.poc > cpoc) {
                        cand[1][n] = p;
                        n += 1;
                    };
                    var i = ns;
                    while (i > 0) {
                        i -= 1;
                        if (shorts[i].poc <= cpoc) {
                            cand[1][n] = shorts[i];
                            n += 1;
                        }
                    }
                }
                for (longs[0..nl]) |p| {
                    cand[l][n] = p;
                    n += 1;
                }
                ninit[l] = n;
            }
            if (ninit[1] > 1 and ninit[0] == ninit[1]) {
                var same = true;
                for (0..ninit[0]) |i| {
                    if (cand[0][i] != cand[1][i]) same = false;
                }
                if (same) std.mem.swap(?*Picture, &cand[1][0], &cand[1][1]);
            }
        }
        const nlists: usize = if (h.slice_type == .B) 2 else if (h.slice_type == .P) 1 else 0;
        for (0..nlists) |l| {
            const num = h.num_ref[l];
            var list: [33]?*Picture = @splat(null);
            for (0..@min(num, ninit[l])) |i| list[i] = cand[l][i];
            // modification (8.2.4.3)
            var pred: i64 = h.frame_num;
            var ref_idx: usize = 0;
            const max_pic_num: i64 = max_frame_num;
            for (h.rplm[l][0..h.n_rplm[l]]) |op| {
                if (ref_idx >= num) return error.InvalidData;
                var pic: *Picture = undefined;
                if (op[0] < 2) {
                    const abs_diff: i64 = @as(i64, op[1]) + 1;
                    if (abs_diff > max_pic_num) return error.InvalidData;
                    var no_wrap: i64 = undefined;
                    if (op[0] == 0) {
                        no_wrap = pred - abs_diff;
                        if (no_wrap < 0) no_wrap += max_pic_num;
                    } else {
                        no_wrap = pred + abs_diff;
                        if (no_wrap >= max_pic_num) no_wrap -= max_pic_num;
                    }
                    pred = no_wrap;
                    const pic_num = if (no_wrap > h.frame_num) no_wrap - max_pic_num else no_wrap;
                    pic = self.findShort(pic_num, h.frame_num, max_frame_num) orelse return error.InvalidData;
                } else {
                    pic = self.findLong(op[1]) orelse return error.InvalidData;
                }
                var c = num;
                while (c > ref_idx) : (c -= 1) list[c] = list[c - 1];
                list[ref_idx] = pic;
                ref_idx += 1;
                var n = ref_idx;
                for (ref_idx..num + 1) |ci| {
                    if (list[ci] != pic) {
                        list[n] = list[ci];
                        n += 1;
                    }
                }
            }
            // fill holes (non-conforming streams) with the first available entry
            var first: ?*Picture = null;
            for (0..num) |i| {
                if (list[i]) |p| {
                    first = p;
                    break;
                }
            }
            if (first == null) {
                // no reference at all: use any decoded picture, else fail
                for (self.pool.items) |p| {
                    if (p != cur and !p.decoding and p.mb_w == cur.mb_w and p.mb_h == cur.mb_h and (p.ref_state != .none or p.output_needed or p.in_ready)) {
                        first = p;
                        break;
                    }
                }
            }
            const f = first orelse return error.InvalidData;
            for (0..num) |i| s.list[l][i] = list[i] orelse f;
        }
    }

    // ---------------------------------------------------------------- slices

    fn decodeSlice(self: *Decoder, br: *BitReader, data: []const u8, nal_type: u8, nal_ref_idc: u8) Error!void {
        var h: SliceHeader = undefined;
        try self.parseSliceHeader(br, &h, nal_type, nal_ref_idc);
        if (!h.idr and !self.seen_idr and h.slice_type != .I) {
            // stream does not start with an IDR: skip until something decodable arrives
            if (self.cur == null) {
                var any_ref = false;
                for (self.pool.items) |p| {
                    if (p.ref_state != .none) any_ref = true;
                }
                if (!any_ref) return error.InvalidData;
            }
        }
        if (self.isNewPicture(&h)) {
            try self.finishPicture();
            try self.startPicture(&h);
            self.pic_first_slice = self.slice_counter + 1;
        } else if (h.first_mb <= self.prev_first_mb) {
            // slices of a picture arrive in increasing first_mb_in_slice order unless the stream
            // uses arbitrary slice order (Baseline ASO), which is not supported
            return error.Unsupported;
        }
        self.prev_first_mb = h.first_mb;
        const cur = self.cur.?;
        const pps = self.pps[h.pps_id].?;
        const sps = &self.act_sps;
        if (pps.sps_id >= 32 or self.sps[pps.sps_id] == null or self.sps[pps.sps_id].?.mb_width != self.mb_w or self.sps[pps.sps_id].?.mb_height != self.mb_h)
            return error.InvalidData;
        const total = self.mb_w * self.mb_h;
        if (h.first_mb >= total) return error.InvalidData;

        self.slice_counter +%= 1;
        if (self.slice_counter == 0) self.slice_counter = 1;
        const s = &self.sl;
        s.hdr = h;
        s.pps = pps.*;
        s.id = self.slice_counter;
        s.stype = h.slice_type;
        s.num_ref = h.num_ref;
        s.qp = h.qp;
        s.last_dqp = 0;
        s.direct_8x8 = sps.direct_8x8_inference;
        if (self.dbp.items.len >= 65535) return error.InvalidData;
        try self.dbp.append(self.allocator, .{ .idc = @intCast(h.db_idc), .alpha = @intCast(h.db_alpha), .beta = @intCast(h.db_beta), .slice = s.id });
        s.dbp_idx = @intCast(self.dbp.items.len - 1);
        try self.buildRefLists(&h, cur);
        // weighted prediction mode
        s.weight_mode = 0;
        if (h.slice_type == .P and pps.weighted_pred) s.weight_mode = 1;
        if (h.slice_type == .B and pps.weighted_bipred_idc == 1) s.weight_mode = 1;
        if (h.slice_type == .B and pps.weighted_bipred_idc == 2) {
            s.weight_mode = 2;
            for (0..s.num_ref[0]) |i| {
                for (0..s.num_ref[1]) |j| {
                    const p0 = s.list[0][i];
                    const p1 = s.list[1][j];
                    var w0: i32 = 32;
                    const td = std.math.clamp(p1.poc -% p0.poc, -128, 127);
                    if (td != 0 and p0.ref_state != .long and p1.ref_state != .long) {
                        const tb = std.math.clamp(cur.poc -% p0.poc, -128, 127);
                        const tx = @divTrunc(16384 + @divTrunc(@as(i32, @intCast(@abs(td))), 2), td);
                        const dsf = std.math.clamp((tb * tx + 32) >> 6, -1024, 1023);
                        if ((dsf >> 2) >= -64 and (dsf >> 2) <= 128) w0 = 64 - (dsf >> 2);
                    }
                    s.implicit_w[i][j] = @intCast(w0);
                }
            }
        }
        if (h.slice_type == .B) {
            s.col = s.list[1][0];
            // temporal direct: distance scale factors per list-0 reference
            for (0..s.num_ref[0]) |i| {
                const p0 = s.list[0][i];
                const td = std.math.clamp(s.col.poc -% p0.poc, -128, 127);
                if (td == 0 or p0.ref_state == .long) {
                    s.dsf[i] = 256;
                } else {
                    const tb = std.math.clamp(cur.poc -% p0.poc, -128, 127);
                    const tx = @divTrunc(16384 + @divTrunc(@as(i32, @intCast(@abs(td))), 2), td);
                    s.dsf[i] = std.math.clamp((tb * tx + 32) >> 6, -1024, 1023);
                }
            }
        }
        self.computeDequant(pps);

        const start_bit = h.data_bit;
        if (pps.cabac) {
            const byte = (start_bit + 7) / 8;
            if (byte > data.len) return error.InvalidData;
            self.cabac.initEngine(data, byte);
            self.cabac.initContexts(h.slice_type, h.cabac_init_idc, h.qp);
        }
        s.cabac = pps.cabac;
        s.stop_bit = rbspStopBit(data);

        var addr: u32 = h.first_mb;
        if (pps.cabac) {
            while (true) {
                if (addr >= total) return error.InvalidData;
                var skip = false;
                if (s.stype != .I) {
                    self.setupMb(addr);
                    skip = self.cabacSkipFlag();
                }
                if (skip) {
                    try self.decodeSkip(addr);
                } else {
                    try self.decodeMb(addr, true);
                }
                if (self.cabac.overrun()) return error.InvalidData;
                if (self.cabac.terminate() == 1) break;
                addr += 1;
            }
        } else {
            var b = br.*;
            b.pos = start_bit;
            self.br = b;
            const stop = s.stop_bit;
            while (true) {
                if (s.stype != .I) {
                    var run = try self.br.ue();
                    while (run > 0) : (run -= 1) {
                        if (addr >= total) return error.InvalidData;
                        try self.decodeSkip(addr);
                        addr += 1;
                    }
                    if (self.br.pos >= stop) break;
                }
                if (addr >= total) return error.InvalidData;
                try self.decodeMb(addr, false);
                if (self.br.overrun()) return error.InvalidData;
                addr += 1;
                if (self.br.pos >= stop) break;
            }
        }
        if (self.cur_mbs_decoded >= total) try self.finishPicture();
    }

    fn computeDequant(self: *Decoder, pps: *const Pps) void {
        const s = &self.sl;
        for (0..6) |list| {
            for (0..6) |m| {
                for (0..16) |k| {
                    const i = k / 4;
                    const j = k % 4;
                    s.ls4[list][m][k] = @as(i32, pps.scaling4[list][k]) * norm4[m][norm4Idx(i, j)];
                }
            }
        }
        for (0..2) |list| {
            for (0..6) |m| {
                for (0..64) |k| {
                    const i = k / 8;
                    const j = k % 8;
                    s.ls8[list][m][k] = @as(i32, pps.scaling8[list][k]) * norm8[m][norm8Idx(i, j)];
                }
            }
        }
    }

    // ---------------------------------------------------------------- macroblock layer

    fn setupMb(self: *Decoder, addr: u32) void {
        const c = &self.mb;
        const W = self.mb_w;
        const sid = self.sl.id;
        c.addr = addr;
        c.mbx = addr % W;
        c.mby = addr / W;
        c.al = c.mbx > 0 and self.mbs[addr - 1].slice == sid;
        c.at = c.mby > 0 and self.mbs[addr - W].slice == sid;
        c.atr = c.mby > 0 and c.mbx + 1 < W and self.mbs[addr - W + 1].slice == sid;
        c.atl = c.mby > 0 and c.mbx > 0 and self.mbs[addr - W - 1].slice == sid;
    }

    inline fn leftAddr(self: *const Decoder) u32 {
        return self.mb.addr - 1;
    }
    inline fn topAddr(self: *const Decoder) u32 {
        return self.mb.addr - self.mb_w;
    }

    fn cabacSkipFlag(self: *Decoder) bool {
        const c = &self.mb;
        var ctx: usize = 0;
        if (c.al and self.mbs[self.leftAddr()].flags & MB_SKIP == 0) ctx += 1;
        if (c.at and self.mbs[self.topAddr()].flags & MB_SKIP == 0) ctx += 1;
        const base: usize = if (self.sl.stype == .B) 24 else 11;
        return self.cabac.decision(base + ctx) == 1;
    }

    /// Intra availability of a neighbouring macroblock (constrained_intra_pred aware).
    inline fn intraAvail(self: *const Decoder, avail: bool, addr: u32) bool {
        if (!avail) return false;
        if (!self.sl.pps.constrained_intra) return true;
        return self.mbs[addr].flags & MB_INTRA != 0;
    }

    fn gridBase(self: *const Decoder) usize {
        const c = &self.mb;
        return @as(usize, c.mby) * 4 * self.mb_w * 4 + @as(usize, c.mbx) * 4;
    }

    /// Fills the prediction caches with the neighbouring macroblocks' motion data.
    fn fillMotionCache(self: *Decoder) void {
        const c = &self.mb;
        const pic = self.cur.?;
        const w4: usize = self.mb_w * 4;
        const g0 = self.gridBase();
        const nl: usize = if (self.sl.stype == .B) 2 else 1;
        for (0..nl) |l| {
            @memset(&c.ref_cache[l], -2);
            @memset(&c.mv_cache[l], .{ 0, 0 });
            @memset(&c.mvd_cache[l], .{ 0, 0 });
        }
        @memset(&c.direct_cache, false);
        const W = self.mb_w;
        for (0..nl) |l| {
            if (c.at) {
                const tdir = self.mbs[c.addr - W].direct8;
                for (0..4) |x| {
                    const gi = g0 - w4 + x;
                    const ci = cidx(@intCast(x), -1);
                    c.ref_cache[l][ci] = pic.ref[l][gi];
                    c.mv_cache[l][ci] = pic.mv[l][gi];
                    c.mvd_cache[l][ci] = self.mvd[l][gi];
                    c.direct_cache[ci] = (tdir >> @intCast(2 + x / 2)) & 1 != 0;
                }
            }
            if (c.atr) {
                const gi = g0 - w4 + 4;
                const ci = cidx(4, -1);
                c.ref_cache[l][ci] = pic.ref[l][gi];
                c.mv_cache[l][ci] = pic.mv[l][gi];
            }
            if (c.atl) {
                const gi = g0 - w4 - 1;
                const ci = cidx(-1, -1);
                c.ref_cache[l][ci] = pic.ref[l][gi];
                c.mv_cache[l][ci] = pic.mv[l][gi];
            }
            if (c.al) {
                const ldir = self.mbs[c.addr - 1].direct8;
                for (0..4) |y| {
                    const gi = g0 + y * w4 - 1;
                    const ci = cidx(-1, @intCast(y));
                    c.ref_cache[l][ci] = pic.ref[l][gi];
                    c.mv_cache[l][ci] = pic.mv[l][gi];
                    c.mvd_cache[l][ci] = self.mvd[l][gi];
                    c.direct_cache[ci] = (ldir >> @intCast(1 + (y / 2) * 2)) & 1 != 0;
                }
            }
        }
    }

    /// Median / directional motion vector prediction (8.4.1.3). `ci` = cache index of the partition's
    /// top-left 4x4 block, `w` = partition width in 4x4 blocks.
    fn predMv(self: *Decoder, l: usize, ci: usize, w: usize, ref: i8) [2]i32 {
        const c = &self.mb;
        const ra: i32 = c.ref_cache[l][ci - 1];
        var rb: i32 = c.ref_cache[l][ci - 8];
        var ic = ci - 8 + w;
        var rc: i32 = c.ref_cache[l][ic];
        if (rc == -2) {
            ic = ci - 9;
            rc = c.ref_cache[l][ic];
        }
        var ma = mvOf(c.mv_cache[l][ci - 1]);
        var mb = mvOf(c.mv_cache[l][ci - 8]);
        var mc = mvOf(c.mv_cache[l][ic]);
        if (ra == -2) ma = .{ 0, 0 };
        if (rb == -2) mb = .{ 0, 0 };
        if (rc == -2) mc = .{ 0, 0 };
        if (rb == -2 and rc == -2 and ra != -2) {
            rb = ra;
            rc = ra;
            mb = ma;
            mc = ma;
        }
        const r: i32 = ref;
        const n = @as(u32, @intFromBool(ra == r)) + @intFromBool(rb == r) + @intFromBool(rc == r);
        if (n == 1) {
            if (ra == r) return ma;
            if (rb == r) return mb;
            return mc;
        }
        return .{ median3(ma[0], mb[0], mc[0]), median3(ma[1], mb[1], mc[1]) };
    }

    fn setPartition(self: *Decoder, l: usize, x: usize, y: usize, w: usize, hh: usize, ref: i8, mv: [2]i32) void {
        const c = &self.mb;
        const m: [2]i16 = .{ @truncate(mv[0]), @truncate(mv[1]) };
        for (y..y + hh) |yy| {
            for (x..x + w) |xx| {
                const ci = cidx(@intCast(xx), @intCast(yy));
                c.ref_cache[l][ci] = ref;
                c.mv_cache[l][ci] = m;
                c.ref[l][yy * 4 + xx] = ref;
                c.mv[l][yy * 4 + xx] = m;
            }
        }
    }

    fn pSkipMv(self: *Decoder) [2]i32 {
        const c = &self.mb;
        const a = cidx(0, 0) - 1;
        const b = cidx(0, 0) - 8;
        if (c.ref_cache[0][a] == -2 or c.ref_cache[0][b] == -2) return .{ 0, 0 };
        if (c.ref_cache[0][a] == 0 and c.mv_cache[0][a][0] == 0 and c.mv_cache[0][a][1] == 0) return .{ 0, 0 };
        if (c.ref_cache[0][b] == 0 and c.mv_cache[0][b][0] == 0 and c.mv_cache[0][b][1] == 0) return .{ 0, 0 };
        return self.predMv(0, cidx(0, 0), 4, 0);
    }

    /// Direct prediction for the whole macroblock into mb.dref / mb.dmv (8.4.1.2).
    fn predDirect(self: *Decoder) void {
        const c = &self.mb;
        const s = &self.sl;
        const col = s.col;
        const w4: usize = self.mb_w * 4;
        const g0 = self.gridBase();
        const col_intra = col.intra[c.addr];
        if (s.hdr.direct_spatial) {
            var refs: [2]i8 = undefined;
            for (0..2) |l| {
                const ra = posRef(c.ref_cache[l][cidx(-1, 0)]);
                const rb = posRef(c.ref_cache[l][cidx(0, -1)]);
                var rc = c.ref_cache[l][cidx(4, -1)];
                if (rc == -2) rc = c.ref_cache[l][cidx(-1, -1)];
                refs[l] = minPositive(ra, minPositive(rb, posRef(rc)));
            }
            var zero = false;
            if (refs[0] < 0 and refs[1] < 0) {
                refs = .{ 0, 0 };
                zero = true;
            }
            var mvp: [2][2]i32 = .{ .{ 0, 0 }, .{ 0, 0 } };
            if (!zero) {
                for (0..2) |l| {
                    if (refs[l] >= 0) mvp[l] = self.predMv(l, cidx(0, 0), 4, refs[l]);
                }
            }
            const col_short = col.ref_state == .short;
            for (0..16) |r| {
                const x = r % 4;
                const y = r / 4;
                var colzero = false;
                if (col_short and !col_intra) {
                    const xc = if (s.direct_8x8) (x >> 1) * 3 else x;
                    const yc = if (s.direct_8x8) (y >> 1) * 3 else y;
                    const gi = g0 + yc * w4 + xc;
                    var rcol: i32 = col.ref[0][gi];
                    var mcol = col.mv[0][gi];
                    if (rcol < 0) {
                        rcol = col.ref[1][gi];
                        mcol = col.mv[1][gi];
                    }
                    colzero = rcol == 0 and mcol[0] >= -1 and mcol[0] <= 1 and mcol[1] >= -1 and mcol[1] <= 1;
                }
                for (0..2) |l| {
                    c.dref[l][r] = refs[l];
                    if (refs[l] < 0 or zero or (refs[l] == 0 and colzero)) {
                        c.dmv[l][r] = .{ 0, 0 };
                    } else {
                        c.dmv[l][r] = .{ @truncate(mvp[l][0]), @truncate(mvp[l][1]) };
                    }
                }
            }
        } else {
            for (0..16) |r| {
                const x = r % 4;
                const y = r / 4;
                var ref0: i8 = 0;
                var mcol: [2]i16 = .{ 0, 0 };
                if (!col_intra) {
                    const xc = if (s.direct_8x8) (x >> 1) * 3 else x;
                    const yc = if (s.direct_8x8) (y >> 1) * 3 else y;
                    const gi = g0 + yc * w4 + xc;
                    var rid = col.refid[0][gi];
                    mcol = col.mv[0][gi];
                    if (col.ref[0][gi] < 0) {
                        rid = col.refid[1][gi];
                        mcol = col.mv[1][gi];
                    }
                    for (0..s.num_ref[0]) |i| {
                        if (s.list[0][i].id == rid) {
                            ref0 = @intCast(i);
                            break;
                        }
                    }
                }
                const dsf = s.dsf[@intCast(ref0)];
                const m0x = (dsf * @as(i32, mcol[0]) + 128) >> 8;
                const m0y = (dsf * @as(i32, mcol[1]) + 128) >> 8;
                c.dref[0][r] = ref0;
                c.dref[1][r] = 0;
                c.dmv[0][r] = .{ @truncate(m0x), @truncate(m0y) };
                c.dmv[1][r] = .{ @truncate(m0x - mcol[0]), @truncate(m0y - mcol[1]) };
            }
        }
    }

    fn applyDirect8x8(self: *Decoder, l: usize, b8: usize) void {
        const c = &self.mb;
        const x0 = (b8 & 1) * 2;
        const y0 = (b8 >> 1) * 2;
        for (y0..y0 + 2) |y| {
            for (x0..x0 + 2) |x| {
                const r = y * 4 + x;
                const ci = cidx(@intCast(x), @intCast(y));
                c.ref[l][r] = c.dref[l][r];
                c.mv[l][r] = c.dmv[l][r];
                c.ref_cache[l][ci] = c.dref[l][r];
                c.mv_cache[l][ci] = c.dmv[l][r];
            }
        }
    }

    fn decodeSkip(self: *Decoder, addr: u32) Error!void {
        self.setupMb(addr);
        const c = &self.mb;
        const s = &self.sl;
        c.flags = MB_SKIP | MB_INTER;
        c.cbp = 0;
        c.t8 = false;
        c.direct8 = 0;
        for (0..2) |l| {
            @memset(&c.ref[l], -1);
            @memset(&c.mv[l], .{ 0, 0 });
            @memset(&c.mvd[l], .{ 0, 0 });
        }
        self.fillMotionCache();
        if (s.stype == .P) {
            const mv = self.pSkipMv();
            self.setPartition(0, 0, 0, 4, 4, 0, mv);
        } else {
            c.flags |= MB_DIRECT;
            c.direct8 = 15;
            self.predDirect();
            for (0..2) |l| {
                c.ref[l] = c.dref[l];
                c.mv[l] = c.dmv[l];
            }
        }
        c.lmask = 0;
        c.l8mask = 0;
        c.cmask = 0;
        c.dc_coded = false;
        c.cdc_coded = .{ false, false };
        @memset(&c.nz, 0);
        @memset(&c.nzc, 0);
        s.last_dqp = 0;
        c.qp = s.qp;
        self.interPred();
        self.writeBack();
    }

    // -------- entropy-coded syntax elements (CABAC variants)

    fn cabacMbTypeI(self: *Decoder, base: usize, intra_slice: bool) Error!u32 {
        const cb = &self.cabac;
        const c = &self.mb;
        var st = base;
        if (intra_slice) {
            var ctx: usize = 0;
            if (c.al and self.mbs[c.addr - 1].flags & (MB_I16 | MB_PCM) != 0) ctx += 1;
            if (c.at and self.mbs[c.addr - self.mb_w].flags & (MB_I16 | MB_PCM) != 0) ctx += 1;
            if (cb.decision(st + ctx) == 0) return 0;
            st += 2;
        } else {
            if (cb.decision(st) == 0) return 0;
        }
        if (cb.terminate() == 1) return 25;
        const is: usize = @intFromBool(intra_slice);
        var t: u32 = 1;
        t += 12 * cb.decision(st + 1);
        if (cb.decision(st + 2) == 1) t += 4 + 4 * cb.decision(st + 2 + is);
        t += 2 * cb.decision(st + 3 + is);
        t += cb.decision(st + 3 + 2 * is);
        return t;
    }

    fn cabacMbTypeB(self: *Decoder) Error!u32 {
        const cb = &self.cabac;
        const c = &self.mb;
        var ctx: usize = 0;
        if (c.al and self.mbs[c.addr - 1].flags & MB_DIRECT == 0) ctx += 1;
        if (c.at and self.mbs[c.addr - self.mb_w].flags & MB_DIRECT == 0) ctx += 1;
        if (cb.decision(27 + ctx) == 0) return 0;
        if (cb.decision(27 + 3) == 0) return 1 + cb.decision(27 + 5);
        var bits: u32 = cb.decision(27 + 4) << 3;
        bits |= cb.decision(27 + 5) << 2;
        bits |= cb.decision(27 + 5) << 1;
        bits |= cb.decision(27 + 5);
        if (bits < 8) return bits + 3;
        if (bits == 13) return 23 + try self.cabacMbTypeI(32, false);
        if (bits == 14) return 11;
        if (bits == 15) return 22;
        bits = (bits << 1) | cb.decision(27 + 5);
        return bits - 4;
    }

    fn cabacMbTypeP(self: *Decoder) Error!u32 {
        const cb = &self.cabac;
        if (cb.decision(14) == 0) {
            if (cb.decision(15) == 0) return 3 * cb.decision(16);
            return 2 - cb.decision(17);
        }
        return 5 + try self.cabacMbTypeI(17, false);
    }

    fn cabacSubP(self: *Decoder) u32 {
        const cb = &self.cabac;
        if (cb.decision(21) == 1) return 0;
        if (cb.decision(22) == 0) return 1;
        if (cb.decision(23) == 1) return 2;
        return 3;
    }

    fn cabacSubB(self: *Decoder) u32 {
        const cb = &self.cabac;
        if (cb.decision(36) == 0) return 0;
        if (cb.decision(37) == 0) return 1 + cb.decision(39);
        var t: u32 = 3;
        if (cb.decision(38) == 1) {
            if (cb.decision(39) == 1) return 11 + cb.decision(39);
            t += 4;
        }
        t += 2 * cb.decision(39);
        t += cb.decision(39);
        return t;
    }

    /// refIdxZeroFlag-based condition for the ref_idx context at 4x4 position (x, y) relative to the MB.
    fn refCond(self: *Decoder, l: usize, x: i32, y: i32) bool {
        const c = &self.mb;
        if (x >= 0 and y >= 0) {
            const r: usize = @intCast(y * 4 + x);
            if (c.direct8 & (@as(u8, 1) << @intCast((y >> 1) * 2 + (x >> 1))) != 0) return false;
            return c.ref[l][r] > 0;
        }
        const ci = cidx(x, y);
        if (self.sl.stype == .B and c.direct_cache[ci]) return false;
        return c.ref_cache[l][ci] > 0;
    }

    fn readRef(self: *Decoder, comptime cabac: bool, l: usize, x: i32, y: i32) Error!i8 {
        const n = self.sl.num_ref[l];
        if (n <= 1) return 0;
        var v: u32 = 0;
        if (cabac) {
            var ctx: usize = 0;
            if (self.refCond(l, x - 1, y)) ctx += 1;
            if (self.refCond(l, x, y - 1)) ctx += 2;
            while (self.cabac.decision(54 + ctx) == 1) {
                v += 1;
                ctx = if (ctx < 4) 4 else 5;
                if (v >= 32) return error.InvalidData;
            }
        } else {
            if (n == 2) v = 1 - self.br.bit() else v = try self.br.ue();
        }
        if (v >= n) return error.InvalidData;
        return @intCast(v);
    }

    fn mvdAbs(self: *Decoder, l: usize, x: i32, y: i32, comp: usize) u32 {
        const c = &self.mb;
        if (x >= 0 and y >= 0) return c.mvd[l][@intCast(y * 4 + x)][comp];
        return c.mvd_cache[l][cidx(x, y)][comp];
    }

    fn cabacMvdComp(self: *Decoder, base: usize, amvd: u32) Error!i32 {
        const cb = &self.cabac;
        const inc: usize = if (amvd < 3) 0 else if (amvd > 32) 2 else 1;
        if (cb.decision(base + inc) == 0) return 0;
        var mvd: i32 = 1;
        var ctx = base + 3;
        while (mvd < 9 and cb.decision(ctx) == 1) {
            if (mvd < 4) ctx += 1;
            mvd += 1;
        }
        if (mvd >= 9) {
            var k: u5 = 3;
            while (cb.bypass() == 1) {
                mvd += @as(i32, 1) << k;
                k += 1;
                if (k > 24) return error.InvalidData;
            }
            while (k > 0) {
                k -= 1;
                mvd += @as(i32, @intCast(cb.bypass())) << k;
            }
        }
        return if (cb.bypass() == 1) -mvd else mvd;
    }

    /// Reads the mvd of a partition, predicts the motion vector, stores the partition's motion.
    fn readMvPart(self: *Decoder, comptime cabac: bool, l: usize, x: usize, y: usize, w: usize, hh: usize, mvp: [2]i32) Error!void {
        const c = &self.mb;
        var d: [2]i32 = undefined;
        if (cabac) {
            const xi: i32 = @intCast(x);
            const yi: i32 = @intCast(y);
            const a0 = self.mvdAbs(l, xi - 1, yi, 0) + self.mvdAbs(l, xi, yi - 1, 0);
            const a1 = self.mvdAbs(l, xi - 1, yi, 1) + self.mvdAbs(l, xi, yi - 1, 1);
            d[0] = try self.cabacMvdComp(40, a0);
            d[1] = try self.cabacMvdComp(47, a1);
        } else {
            d[0] = try self.br.se();
            d[1] = try self.br.se();
        }
        const ad: [2]u8 = .{ @intCast(@min(@abs(d[0]), 127)), @intCast(@min(@abs(d[1]), 127)) };
        for (y..y + hh) |yy| {
            for (x..x + w) |xx| c.mvd[l][yy * 4 + xx] = ad;
        }
        const ref = c.ref[l][y * 4 + x];
        self.setPartition(l, x, y, w, hh, ref, .{ mvp[0] +% d[0], mvp[1] +% d[1] });
    }

    fn decodeMb(self: *Decoder, addr: u32, comptime cabac: bool) Error!void {
        self.setupMb(addr);
        const c = &self.mb;
        const s = &self.sl;
        const pps = &s.pps;
        c.flags = 0;
        c.cbp = 0;
        c.t8 = false;
        c.direct8 = 0;
        c.lmask = 0;
        c.l8mask = 0;
        c.cmask = 0;
        c.dc_coded = false;
        c.cdc_coded = .{ false, false };
        @memset(&c.nz, 0);
        @memset(&c.nzc, 0);
        for (0..2) |l| {
            @memset(&c.ref[l], -1);
            @memset(&c.mv[l], .{ 0, 0 });
            @memset(&c.mvd[l], .{ 0, 0 });
        }

        // mb_type
        var mbt: u32 = undefined;
        if (cabac) {
            mbt = switch (s.stype) {
                .I => try self.cabacMbTypeI(3, true),
                .P => try self.cabacMbTypeP(),
                .B => try self.cabacMbTypeB(),
            };
        } else {
            mbt = try self.br.ueMax(48);
        }
        var intra_type: ?u32 = null;
        switch (s.stype) {
            .I => intra_type = mbt,
            .P => if (mbt >= 5) {
                intra_type = mbt - 5;
            },
            .B => if (mbt >= 23) {
                intra_type = mbt - 23;
            },
        }
        if (intra_type) |it| {
            if (it > 25) return error.InvalidData;
            if (it == 25) return self.decodePcm(cabac);
            if (it == 0) {
                c.flags = MB_I4;
                if (pps.transform_8x8) {
                    if (cabac) {
                        c.t8 = self.cabac.decision(399 + self.t8Ctx()) == 1;
                    } else c.t8 = self.br.flag();
                }
                if (c.t8) c.flags = MB_I8 | MB_T8;
                try self.readIntraModes(cabac);
            } else {
                c.flags = MB_I16;
                c.i16_mode = @intCast((it - 1) % 4);
                c.cbp = (((it - 1) / 4) % 3) << 4;
                if (it >= 13) c.cbp |= 15;
            }
            // intra_chroma_pred_mode
            if (cabac) {
                var ctx: usize = 0;
                if (c.al and self.mbs[c.addr - 1].chroma_pred != 0) ctx += 1;
                if (c.at and self.mbs[c.addr - self.mb_w].chroma_pred != 0) ctx += 1;
                var m: u8 = 0;
                if (self.cabac.decision(64 + ctx) == 1) {
                    m = 1;
                    if (self.cabac.decision(67) == 1) {
                        m = 2;
                        if (self.cabac.decision(67) == 1) m = 3;
                    }
                }
                c.chroma_mode = m;
            } else {
                c.chroma_mode = @intCast(try self.br.ueMax(3));
            }
        } else {
            c.flags = MB_INTER;
            c.chroma_mode = 0;
            self.fillMotionCache();
            if (s.stype == .B and mbt == 0) {
                c.flags |= MB_DIRECT;
                c.direct8 = 15;
                self.predDirect();
                for (0..2) |l| {
                    c.ref[l] = c.dref[l];
                    c.mv[l] = c.dmv[l];
                }
            } else {
                try self.readInterPred(cabac, mbt);
            }
        }

        // coded_block_pattern
        if (c.flags & MB_I16 == 0) {
            if (cabac) {
                c.cbp = self.cabacCbp();
            } else {
                const v = try self.br.ueMax(47);
                c.cbp = if (c.flags & (MB_I4 | MB_I8) != 0) golomb_to_intra_cbp[v] else golomb_to_inter_cbp[v];
            }
            // transform_size_8x8_flag for inter macroblocks
            if (c.flags & MB_INTER != 0 and c.cbp & 15 != 0 and pps.transform_8x8 and self.noSubLt8x8()) {
                if (cabac) {
                    c.t8 = self.cabac.decision(399 + self.t8Ctx()) == 1;
                } else c.t8 = self.br.flag();
                if (c.t8) c.flags |= MB_T8;
            }
        }
        c.qp = s.qp;
        if (c.cbp != 0 or c.flags & MB_I16 != 0) {
            var dqp: i32 = 0;
            if (cabac) {
                if (self.cabac.decision(60 + @as(usize, @intFromBool(s.last_dqp != 0))) == 1) {
                    var val: i32 = 1;
                    var ctx: usize = 62;
                    while (self.cabac.decision(ctx) == 1) {
                        ctx = 63;
                        val += 1;
                        if (val > 104) return error.InvalidData;
                    }
                    dqp = if (val & 1 == 1) (val + 1) >> 1 else -((val + 1) >> 1);
                }
            } else {
                dqp = try self.br.se();
            }
            if (dqp < -26 or dqp > 25) return error.InvalidData;
            s.last_dqp = dqp;
            s.qp = @mod(s.qp + dqp + 52, 52);
            c.qp = s.qp;
            if (cabac) try self.residualCabac() else try self.residualCavlc();
        } else {
            s.last_dqp = 0;
        }

        if (c.flags & MB_INTER != 0) {
            self.interPred();
            self.addLumaResidual();
            self.addChromaResidual();
        } else {
            self.reconIntra();
        }
        self.writeBack();
    }

    fn t8Ctx(self: *Decoder) usize {
        const c = &self.mb;
        var ctx: usize = 0;
        if (c.al and self.mbs[c.addr - 1].flags & MB_T8 != 0) ctx += 1;
        if (c.at and self.mbs[c.addr - self.mb_w].flags & MB_T8 != 0) ctx += 1;
        return ctx;
    }

    fn noSubLt8x8(self: *Decoder) bool {
        const c = &self.mb;
        if (c.flags & MB_DIRECT != 0) return self.sl.direct_8x8;
        if (c.shape != .p8x8) return true;
        for (c.sub) |st| {
            if (st.direct) {
                if (!self.sl.direct_8x8) return false;
            } else if (st.part != 0) return false;
        }
        return true;
    }

    fn cabacCbp(self: *Decoder) u32 {
        const c = &self.mb;
        const cb = &self.cabac;
        // neighbour cbp: unavailable -> luma bits set, chroma 0
        const left: u32 = if (c.al) self.mbs[c.addr - 1].cbp else 0x0F;
        const top: u32 = if (c.at) self.mbs[c.addr - self.mb_w].cbp else 0x0F;
        var cbp: u32 = 0;
        var ctx: usize = @as(usize, @intFromBool(left & 2 == 0)) + 2 * @as(usize, @intFromBool(top & 4 == 0));
        cbp |= cb.decision(73 + ctx);
        ctx = @as(usize, @intFromBool(cbp & 1 == 0)) + 2 * @as(usize, @intFromBool(top & 8 == 0));
        cbp |= cb.decision(73 + ctx) << 1;
        ctx = @as(usize, @intFromBool(left & 8 == 0)) + 2 * @as(usize, @intFromBool(cbp & 1 == 0));
        cbp |= cb.decision(73 + ctx) << 2;
        ctx = @as(usize, @intFromBool(cbp & 4 == 0)) + 2 * @as(usize, @intFromBool(cbp & 2 == 0));
        cbp |= cb.decision(73 + ctx) << 3;
        const ca = (left >> 4) & 3;
        const cbt = (top >> 4) & 3;
        ctx = @as(usize, @intFromBool(ca > 0)) + 2 * @as(usize, @intFromBool(cbt > 0));
        if (cb.decision(77 + ctx) == 1) {
            ctx = 4 + @as(usize, @intFromBool(ca == 2)) + 2 * @as(usize, @intFromBool(cbt == 2));
            cbp |= (1 + cb.decision(77 + ctx)) << 4;
        }
        return cbp;
    }

    fn predIntraMode(self: *Decoder, x: usize, y: usize) i8 {
        const c = &self.mb;
        const w4: usize = self.mb_w * 4;
        const g0 = self.gridBase();
        var a: i8 = -1;
        var b: i8 = -1;
        if (x > 0) {
            a = c.ipred[y * 4 + x - 1];
        } else if (self.intraAvail(c.al, c.addr -% 1)) {
            a = self.ipm[g0 + y * w4 - 1];
        }
        if (y > 0) {
            b = c.ipred[(y - 1) * 4 + x];
        } else if (self.intraAvail(c.at, c.addr -% self.mb_w)) {
            b = self.ipm[g0 - w4 + x];
        }
        if (a < 0 or b < 0) return 2;
        return @min(a, b);
    }

    fn readIntraModes(self: *Decoder, comptime cabac: bool) Error!void {
        const c = &self.mb;
        const n: usize = if (c.t8) 4 else 16;
        for (0..n) |i| {
            var x: usize = undefined;
            var y: usize = undefined;
            if (c.t8) {
                x = (i & 1) * 2;
                y = (i >> 1) * 2;
            } else {
                x = blk_x[i];
                y = blk_y[i];
            }
            const pred = self.predIntraMode(x, y);
            var mode: i8 = pred;
            if (cabac) {
                if (self.cabac.decision(68) == 0) {
                    var rem: i8 = @intCast(self.cabac.decision(69));
                    rem |= @as(i8, @intCast(self.cabac.decision(69))) << 1;
                    rem |= @as(i8, @intCast(self.cabac.decision(69))) << 2;
                    mode = if (rem < pred) rem else rem + 1;
                }
            } else {
                if (!self.br.flag()) {
                    const rem: i8 = @intCast(self.br.bits(3));
                    mode = if (rem < pred) rem else rem + 1;
                }
            }
            if (c.t8) {
                c.ipred[y * 4 + x] = mode;
                c.ipred[y * 4 + x + 1] = mode;
                c.ipred[(y + 1) * 4 + x] = mode;
                c.ipred[(y + 1) * 4 + x + 1] = mode;
            } else c.ipred[y * 4 + x] = mode;
        }
    }

    fn readInterPred(self: *Decoder, comptime cabac: bool, mbt: u32) Error!void {
        const c = &self.mb;
        const s = &self.sl;
        if (s.stype == .P) {
            if (mbt > 4) return error.InvalidData;
            c.shape = switch (mbt) {
                0 => .p16x16,
                1 => .p16x8,
                2 => .p8x16,
                else => .p8x8,
            };
            c.part_pred = .{ 1, 1 };
        } else {
            const bt = b_mb_types[mbt];
            c.shape = bt.shape;
            c.part_pred = .{ bt.p0, bt.p1 };
        }
        const nl: usize = if (s.stype == .B) 2 else 1;
        if (c.shape == .p8x8) {
            // sub_mb_pred
            for (0..4) |i| {
                if (s.stype == .P) {
                    const v = if (cabac) self.cabacSubP() else try self.br.ueMax(3);
                    c.sub[i] = .{ .part = @intCast(v), .pred = 1 };
                } else {
                    const v = if (cabac) self.cabacSubB() else try self.br.ueMax(12);
                    c.sub[i] = b_sub_types[v];
                    if (c.sub[i].direct) c.direct8 |= @as(u8, 1) << @intCast(i);
                }
            }
            if (c.direct8 != 0) self.predDirect();
            const ref0 = s.stype == .P and mbt == 4;
            for (0..nl) |l| {
                for (0..4) |i| {
                    const x: usize = (i & 1) * 2;
                    const y: usize = (i >> 1) * 2;
                    var ref: i8 = -1;
                    if (c.sub[i].direct) {
                        ref = c.dref[l][y * 4 + x];
                    } else if (c.sub[i].pred & (@as(u8, 1) << @intCast(l)) != 0) {
                        ref = if (ref0) 0 else try self.readRef(cabac, l, @intCast(x), @intCast(y));
                    }
                    for (y..y + 2) |yy| {
                        for (x..x + 2) |xx| c.ref[l][yy * 4 + xx] = ref;
                    }
                }
            }
            for (0..nl) |l| {
                for (0..4) |i| {
                    const x0: usize = (i & 1) * 2;
                    const y0: usize = (i >> 1) * 2;
                    const st = c.sub[i];
                    if (st.direct) {
                        self.applyDirect8x8(l, i);
                        continue;
                    }
                    if (st.pred & (@as(u8, 1) << @intCast(l)) == 0) {
                        self.setPartition(l, x0, y0, 2, 2, -1, .{ 0, 0 });
                        continue;
                    }
                    const ref = c.ref[l][y0 * 4 + x0];
                    const np = sub_part_count[st.part];
                    for (0..np) |j| {
                        var x = x0;
                        var y = y0;
                        var w: usize = 2;
                        var hh: usize = 2;
                        switch (st.part) {
                            1 => {
                                y += j;
                                hh = 1;
                            },
                            2 => {
                                x += j;
                                w = 1;
                            },
                            3 => {
                                x += j & 1;
                                y += j >> 1;
                                w = 1;
                                hh = 1;
                            },
                            else => {},
                        }
                        const mvp = self.predMv(l, cidx(@intCast(x), @intCast(y)), w, ref);
                        try self.readMvPart(cabac, l, x, y, w, hh, mvp);
                    }
                }
            }
            return;
        }
        const np: usize = if (c.shape == .p16x16) 1 else 2;
        for (0..nl) |l| {
            for (0..np) |i| {
                const g = partGeom(c.shape, i);
                var ref: i8 = -1;
                if (c.part_pred[i] & (@as(u8, 1) << @intCast(l)) != 0) ref = try self.readRef(cabac, l, @intCast(g[0]), @intCast(g[1]));
                for (g[1]..g[1] + g[3]) |yy| {
                    for (g[0]..g[0] + g[2]) |xx| c.ref[l][yy * 4 + xx] = ref;
                }
            }
        }
        for (0..nl) |l| {
            for (0..np) |i| {
                const g = partGeom(c.shape, i);
                if (c.part_pred[i] & (@as(u8, 1) << @intCast(l)) == 0) {
                    self.setPartition(l, g[0], g[1], g[2], g[3], -1, .{ 0, 0 });
                    continue;
                }
                const ref = c.ref[l][g[1] * 4 + g[0]];
                const ci = cidx(@intCast(g[0]), @intCast(g[1]));
                var mvp: [2]i32 = undefined;
                var done = false;
                if (c.shape == .p16x8) {
                    const ni = if (i == 0) ci - 8 else ci - 1;
                    if (c.ref_cache[l][ni] == ref) {
                        mvp = mvOf(c.mv_cache[l][ni]);
                        done = true;
                    }
                } else if (c.shape == .p8x16) {
                    if (i == 0) {
                        if (c.ref_cache[l][ci - 1] == ref) {
                            mvp = mvOf(c.mv_cache[l][ci - 1]);
                            done = true;
                        }
                    } else {
                        var nc = ci - 8 + 2;
                        if (c.ref_cache[l][nc] == -2) nc = ci - 9;
                        if (c.ref_cache[l][nc] == ref) {
                            mvp = mvOf(c.mv_cache[l][nc]);
                            done = true;
                        }
                    }
                }
                if (!done) mvp = self.predMv(l, ci, g[2], ref);
                try self.readMvPart(cabac, l, g[0], g[1], g[2], g[3], mvp);
            }
        }
    }

    fn decodePcm(self: *Decoder, comptime cabac: bool) Error!void {
        const c = &self.mb;
        if (cabac) {
            const start = self.cabac.pcmStart();
            const data = self.cabac.data;
            if (start + 384 > data.len) return error.InvalidData;
            @memcpy(&c.pcm, data[start .. start + 384]);
            self.cabac.initEngine(data, start + 384);
        } else {
            self.br.pos = (self.br.pos + 7) & ~@as(usize, 7);
            for (0..384) |i| c.pcm[i] = @intCast(self.br.bits(8));
            if (self.br.overrun()) return error.InvalidData;
        }
        c.flags = MB_PCM;
        c.cbp = 0x1EF;
        c.chroma_mode = 0;
        c.t8 = false;
        @memset(&c.nz, 16);
        @memset(&c.nzc, 16);
        self.sl.last_dqp = 0;
        c.qp = self.sl.qp;
        // samples
        const pic = self.cur.?;
        const W: usize = self.mb_w * 16;
        const x0: usize = c.mbx * 16;
        const y0: usize = c.mby * 16;
        for (0..16) |y| @memcpy(pic.y[(y0 + y) * W + x0 ..][0..16], c.pcm[y * 16 ..][0..16]);
        const CW = W / 2;
        for (0..8) |y| {
            @memcpy(pic.u[(y0 / 2 + y) * CW + x0 / 2 ..][0..8], c.pcm[256 + y * 8 ..][0..8]);
            @memcpy(pic.v[(y0 / 2 + y) * CW + x0 / 2 ..][0..8], c.pcm[320 + y * 8 ..][0..8]);
        }
        self.writeBack();
    }

    /// Stores the decoded macroblock into the picture-wide state.
    fn writeBack(self: *Decoder) void {
        const c = &self.mb;
        const s = &self.sl;
        const pic = self.cur.?;
        const ms = &self.mbs[c.addr];
        if (ms.slice < self.pic_first_slice) self.cur_mbs_decoded += 1;
        ms.slice = s.id;
        ms.flags = c.flags;
        if (c.t8) ms.flags |= MB_T8;
        var cbp: u16 = @intCast(c.cbp & 0x3F);
        if (c.dc_coded) cbp |= 0x100;
        if (c.cdc_coded[0]) cbp |= 0x40;
        if (c.cdc_coded[1]) cbp |= 0x80;
        if (c.flags & MB_PCM != 0) cbp = 0x1EF;
        if (c.flags & MB_SKIP != 0) cbp = 0;
        ms.cbp = cbp;
        const dqp: i32 = if (c.flags & MB_PCM != 0) 0 else c.qp;
        ms.qp = @intCast(dqp);
        for (0..2) |k| ms.qpc[k] = chroma_qp_tab[@intCast(std.math.clamp(dqp + s.pps.chroma_qp_offset[k], 0, 51))];
        ms.chroma_pred = if (c.flags & (MB_I4 | MB_I8 | MB_I16) != 0) c.chroma_mode else 0;
        ms.direct8 = c.direct8;
        ms.nzc = c.nzc;
        ms.dbp = s.dbp_idx;
        // deblocking non-zero mask
        var nzm: u16 = 0;
        if (c.t8) {
            for (0..4) |b8| {
                const x0 = (b8 & 1) * 2;
                const y0 = (b8 >> 1) * 2;
                const any = c.nz[y0 * 4 + x0] | c.nz[y0 * 4 + x0 + 1] | c.nz[(y0 + 1) * 4 + x0] | c.nz[(y0 + 1) * 4 + x0 + 1];
                if (any != 0) nzm |= @as(u16, 0x33) << @intCast(y0 * 4 + x0);
            }
        } else {
            for (0..16) |r| {
                if (c.nz[r] != 0) nzm |= @as(u16, 1) << @intCast(r);
            }
        }
        ms.nzmask = nzm;
        const w4: usize = self.mb_w * 4;
        const g0 = self.gridBase();
        const intra = c.flags & MB_INTRA != 0;
        pic.intra[c.addr] = intra;
        for (0..4) |y| {
            const gi = g0 + y * w4;
            @memcpy(self.nz4[gi .. gi + 4], c.nz[y * 4 .. y * 4 + 4]);
            if (c.flags & (MB_I4 | MB_I8) != 0) {
                @memcpy(self.ipm[gi .. gi + 4], c.ipred[y * 4 .. y * 4 + 4]);
            } else @memset(self.ipm[gi .. gi + 4], 2);
            for (0..2) |l| {
                for (0..4) |x| {
                    const r = y * 4 + x;
                    if (intra) {
                        pic.ref[l][gi + x] = -1;
                        pic.mv[l][gi + x] = .{ 0, 0 };
                        pic.refid[l][gi + x] = -1;
                        self.mvd[l][gi + x] = .{ 0, 0 };
                    } else {
                        const ref = c.ref[l][r];
                        pic.ref[l][gi + x] = ref;
                        pic.mv[l][gi + x] = c.mv[l][r];
                        pic.refid[l][gi + x] = if (ref >= 0 and @as(u32, @intCast(ref)) < s.num_ref[l]) s.list[l][@intCast(ref)].id else -1;
                        self.mvd[l][gi + x] = c.mvd[l][r];
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- residual parsing

    /// Total-coeff / coded flag of the luma 4x4 block at (x, y) relative to the MB, -1 if unavailable.
    fn nzLuma(self: *Decoder, x: i32, y: i32) i32 {
        const c = &self.mb;
        if (x >= 0 and y >= 0) return c.nz[@intCast(y * 4 + x)];
        const w4: usize = self.mb_w * 4;
        const g0 = self.gridBase();
        if (x < 0) {
            if (!c.al) return -1;
            return self.nz4[g0 + @as(usize, @intCast(y)) * w4 - 1];
        }
        if (!c.at) return -1;
        return self.nz4[g0 - w4 + @as(usize, @intCast(x))];
    }

    fn nzChroma(self: *Decoder, comp: usize, x: i32, y: i32) i32 {
        const c = &self.mb;
        if (x >= 0 and y >= 0) return c.nzc[comp * 4 + @as(usize, @intCast(y * 2 + x))];
        if (x < 0) {
            if (!c.al) return -1;
            return self.mbs[c.addr - 1].nzc[comp * 4 + @as(usize, @intCast(y)) * 2 + 1];
        }
        if (!c.at) return -1;
        return self.mbs[c.addr - self.mb_w].nzc[comp * 4 + 2 + @as(usize, @intCast(x))];
    }

    fn cavlcNc(a: i32, b: i32) i32 {
        if (a >= 0 and b >= 0) return (a + b + 1) >> 1;
        if (a >= 0) return a;
        if (b >= 0) return b;
        return 0;
    }

    fn residualCavlc(self: *Decoder) Error!void {
        const c = &self.mb;
        const br = &self.br;
        var tmp: [16]i32 = undefined;
        if (c.flags & MB_I16 != 0) {
            @memset(&tmp, 0);
            const nc = cavlcNc(self.nzLuma(-1, 0), self.nzLuma(0, -1));
            const total = try cavlcResidual(br, &tmp, nc, 16);
            for (0..16) |k| c.dc[zigzag4[k]] = tmp[k];
            c.dc_coded = total > 0;
            for (0..16) |blk| {
                const x = blk_x[blk];
                const y = blk_y[blk];
                const r = y * 4 + x;
                if (c.cbp & 15 != 0) {
                    @memset(&tmp, 0);
                    const n = cavlcNc(self.nzLuma(@as(i32, x) - 1, y), self.nzLuma(x, @as(i32, y) - 1));
                    const t = try cavlcResidual(br, tmp[0..15], n, 15);
                    @memset(&c.coef[r], 0);
                    for (0..15) |k| c.coef[r][zigzag4[k + 1]] = tmp[k];
                    c.nz[r] = @intCast(t);
                    if (t > 0) c.lmask |= @as(u16, 1) << @intCast(r);
                }
            }
        } else {
            for (0..4) |b8| {
                if (c.cbp & (@as(u32, 1) << @intCast(b8)) == 0) continue;
                if (c.t8) @memset(&c.coef8[b8], 0);
                for (0..4) |i| {
                    const blk = b8 * 4 + i;
                    const x = blk_x[blk];
                    const y = blk_y[blk];
                    const r = y * 4 + x;
                    @memset(&tmp, 0);
                    const n = cavlcNc(self.nzLuma(@as(i32, x) - 1, y), self.nzLuma(x, @as(i32, y) - 1));
                    const t = try cavlcResidual(br, &tmp, n, 16);
                    c.nz[r] = @intCast(t);
                    if (c.t8) {
                        for (0..16) |k| c.coef8[b8][zigzag8[4 * k + i]] = tmp[k];
                        if (t > 0) c.l8mask |= @as(u8, 1) << @intCast(b8);
                    } else {
                        @memset(&c.coef[r], 0);
                        for (0..16) |k| c.coef[r][zigzag4[k]] = tmp[k];
                        if (t > 0) c.lmask |= @as(u16, 1) << @intCast(r);
                    }
                }
            }
        }
        if (c.cbp >> 4 != 0) {
            for (0..2) |comp| {
                @memset(&tmp, 0);
                const t = try cavlcResidual(br, tmp[0..4], -1, 4);
                for (0..4) |k| c.cdc[comp][k] = tmp[k];
                c.cdc_coded[comp] = t > 0;
            }
        }
        if (c.cbp >> 4 == 2) {
            for (0..2) |comp| {
                for (0..4) |b| {
                    const x: i32 = @intCast(b & 1);
                    const y: i32 = @intCast(b >> 1);
                    @memset(&tmp, 0);
                    const n = cavlcNc(self.nzChroma(comp, x - 1, y), self.nzChroma(comp, x, y - 1));
                    const t = try cavlcResidual(br, tmp[0..15], n, 15);
                    const bi = comp * 4 + b;
                    @memset(&c.cac[bi], 0);
                    for (0..15) |k| c.cac[bi][zigzag4[k + 1]] = tmp[k];
                    c.nzc[bi] = @intCast(t);
                    if (t > 0) c.cmask |= @as(u8, 1) << @intCast(bi);
                }
            }
        }
    }

    /// residual_block_cabac. `cbf_ctx` = null for 8x8 luma blocks (coded_block_flag inferred).
    fn cabacBlock(self: *Decoder, out: []i32, cat: u32, max: u32, cbf_ctx: ?usize) Error!u32 {
        const cb = &self.cabac;
        if (cbf_ctx) |ctx| {
            if (cb.decision(ctx) == 0) return 0;
        }
        const sig_off = [6]usize{ 105, 120, 134, 149, 152, 402 };
        const last_off = [6]usize{ 166, 181, 195, 210, 213, 417 };
        const abs_off = [6]usize{ 227, 237, 247, 257, 266, 426 };
        const sig_base = sig_off[cat];
        const last_base = last_off[cat];
        const abs_base = abs_off[cat];
        var idx: [64]u8 = undefined;
        var n: u32 = 0;
        var i: u32 = 0;
        var ended = false;
        while (i < max - 1) : (i += 1) {
            const si: usize = if (cat == 5) sig8x8_frame[i] else if (cat == 3) @min(i, 2) else i;
            if (cb.decision(sig_base + si) == 1) {
                idx[n] = @intCast(i);
                n += 1;
                const li: usize = if (cat == 5) last8x8[i] else if (cat == 3) @min(i, 2) else i;
                if (cb.decision(last_base + li) == 1) {
                    ended = true;
                    break;
                }
            }
        }
        if (!ended) {
            idx[n] = @intCast(max - 1);
            n += 1;
        }
        var eq1: u32 = 0;
        var gt1: u32 = 0;
        const gt_max: u32 = if (cat == 3) 3 else 4;
        var k = n;
        while (k > 0) {
            k -= 1;
            const inc0: usize = if (gt1 != 0) 0 else @min(4, 1 + eq1);
            var abs: i32 = 1;
            if (cb.decision(abs_base + inc0) == 1) {
                const inc1: usize = 5 + @min(gt_max, gt1);
                abs = 2;
                while (abs < 15 and cb.decision(abs_base + inc1) == 1) abs += 1;
                if (abs >= 15) {
                    var j: u5 = 0;
                    while (cb.bypass() == 1) {
                        j += 1;
                        if (j > 22) return error.InvalidData;
                    }
                    var v: i32 = 1;
                    while (j > 0) : (j -= 1) v = 2 * v + @as(i32, @intCast(cb.bypass()));
                    abs = v + 14;
                }
                gt1 += 1;
            } else eq1 += 1;
            out[idx[k]] = if (cb.bypass() == 1) -abs else abs;
        }
        return n;
    }

    fn cbfCond(self: *Decoder, v: i32) bool {
        if (v < 0) return self.mb.flags & MB_INTRA != 0; // unavailable: intra -> 1
        return v > 0;
    }

    fn cbfLumaCtx(self: *Decoder, base: usize, x: i32, y: i32) usize {
        const a = self.cbfCond(self.nzLuma(x - 1, y));
        const b = self.cbfCond(self.nzLuma(x, y - 1));
        return base + @as(usize, @intFromBool(a)) + 2 * @as(usize, @intFromBool(b));
    }

    fn cbfDcCtx(self: *Decoder, base: usize, bit: u4) usize {
        const c = &self.mb;
        const intra = c.flags & MB_INTRA != 0;
        const a = if (c.al) (self.mbs[c.addr - 1].cbp >> bit) & 1 != 0 else intra;
        const b = if (c.at) (self.mbs[c.addr - self.mb_w].cbp >> bit) & 1 != 0 else intra;
        return base + @as(usize, @intFromBool(a)) + 2 * @as(usize, @intFromBool(b));
    }

    fn residualCabac(self: *Decoder) Error!void {
        const c = &self.mb;
        var tmp: [64]i32 = undefined;
        if (c.flags & MB_I16 != 0) {
            @memset(tmp[0..16], 0);
            const t = try self.cabacBlock(tmp[0..16], 0, 16, self.cbfDcCtx(85, 8));
            for (0..16) |k| c.dc[zigzag4[k]] = tmp[k];
            c.dc_coded = t > 0;
            if (c.cbp & 15 != 0) {
                for (0..16) |blk| {
                    const x = blk_x[blk];
                    const y = blk_y[blk];
                    const r = y * 4 + x;
                    @memset(tmp[0..15], 0);
                    const t2 = try self.cabacBlock(tmp[0..15], 1, 15, self.cbfLumaCtx(85 + 4, x, y));
                    c.nz[r] = @intCast(t2);
                    if (t2 > 0) {
                        @memset(&c.coef[r], 0);
                        for (0..15) |k| c.coef[r][zigzag4[k + 1]] = tmp[k];
                        c.lmask |= @as(u16, 1) << @intCast(r);
                    }
                }
            }
        } else {
            for (0..4) |b8| {
                if (c.cbp & (@as(u32, 1) << @intCast(b8)) == 0) continue;
                if (c.t8) {
                    @memset(&tmp, 0);
                    const t = try self.cabacBlock(&tmp, 5, 64, null);
                    for (0..64) |k| c.coef8[b8][zigzag8[k]] = tmp[k];
                    const x0 = (b8 & 1) * 2;
                    const y0 = (b8 >> 1) * 2;
                    const v: u8 = @intCast(@min(t, 255));
                    c.nz[y0 * 4 + x0] = v;
                    c.nz[y0 * 4 + x0 + 1] = v;
                    c.nz[(y0 + 1) * 4 + x0] = v;
                    c.nz[(y0 + 1) * 4 + x0 + 1] = v;
                    if (t > 0) c.l8mask |= @as(u8, 1) << @intCast(b8);
                } else {
                    for (0..4) |i| {
                        const blk = b8 * 4 + i;
                        const x = blk_x[blk];
                        const y = blk_y[blk];
                        const r = y * 4 + x;
                        @memset(tmp[0..16], 0);
                        const t = try self.cabacBlock(tmp[0..16], 2, 16, self.cbfLumaCtx(85 + 8, x, y));
                        c.nz[r] = @intCast(t);
                        if (t > 0) {
                            @memset(&c.coef[r], 0);
                            for (0..16) |k| c.coef[r][zigzag4[k]] = tmp[k];
                            c.lmask |= @as(u16, 1) << @intCast(r);
                        }
                    }
                }
            }
        }
        if (c.cbp >> 4 != 0) {
            for (0..2) |comp| {
                @memset(tmp[0..4], 0);
                const t = try self.cabacBlock(tmp[0..4], 3, 4, self.cbfDcCtx(85 + 12, @intCast(6 + comp)));
                for (0..4) |k| c.cdc[comp][k] = tmp[k];
                c.cdc_coded[comp] = t > 0;
            }
        }
        if (c.cbp >> 4 == 2) {
            for (0..2) |comp| {
                for (0..4) |b| {
                    const x: i32 = @intCast(b & 1);
                    const y: i32 = @intCast(b >> 1);
                    const a = self.cbfCond(self.nzChroma(comp, x - 1, y));
                    const bb = self.cbfCond(self.nzChroma(comp, x, y - 1));
                    const ctx = 85 + 16 + @as(usize, @intFromBool(a)) + 2 * @as(usize, @intFromBool(bb));
                    @memset(tmp[0..15], 0);
                    const t = try self.cabacBlock(tmp[0..15], 4, 15, ctx);
                    const bi = comp * 4 + b;
                    c.nzc[bi] = @intCast(t);
                    if (t > 0) {
                        @memset(&c.cac[bi], 0);
                        for (0..15) |k| c.cac[bi][zigzag4[k + 1]] = tmp[k];
                        c.cmask |= @as(u8, 1) << @intCast(bi);
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- reconstruction

    fn addLumaResidual(self: *Decoder) void {
        const c = &self.mb;
        const s = &self.sl;
        const pic = self.cur.?;
        const W: usize = self.mb_w * 16;
        const base = @as(usize, c.mby) * 16 * W + @as(usize, c.mbx) * 16;
        const intra = c.flags & MB_INTRA != 0;
        const qp = c.qp;
        if (c.t8) {
            const ls = &s.ls8[if (intra) 0 else 1][@intCast(@mod(qp, 6))];
            for (0..4) |b8| {
                if (c.l8mask & (@as(u8, 1) << @intCast(b8)) == 0) continue;
                const off = base + (b8 >> 1) * 8 * W + (b8 & 1) * 8;
                idct8Add(pic.y[off..], W, &c.coef8[b8], ls, qp);
            }
            return;
        }
        const ls = &s.ls4[if (intra) 0 else 3][@intCast(@mod(qp, 6))];
        var m = c.lmask;
        while (m != 0) {
            const r: usize = @ctz(m);
            m &= m - 1;
            const off = base + (r / 4) * 4 * W + (r % 4) * 4;
            idct4Add(pic.y[off..], W, &c.coef[r], ls, qp, null);
        }
    }

    fn addChromaResidual(self: *Decoder) void {
        const c = &self.mb;
        const s = &self.sl;
        const pic = self.cur.?;
        if (c.cbp >> 4 == 0) return;
        const CW: usize = self.mb_w * 8;
        const base = @as(usize, c.mby) * 8 * CW + @as(usize, c.mbx) * 8;
        const intra = c.flags & MB_INTRA != 0;
        for (0..2) |comp| {
            const qpc: i32 = chroma_qp_tab[@intCast(std.math.clamp(c.qp + s.pps.chroma_qp_offset[comp], 0, 51))];
            const list: usize = (if (intra) @as(usize, 1) else 4) + comp;
            const ls = &s.ls4[list][@intCast(@mod(qpc, 6))];
            var dc: [4]i32 = .{ 0, 0, 0, 0 };
            if (c.cdc_coded[comp]) {
                const x = c.cdc[comp];
                const f = [4]i32{ x[0] +% x[1] +% x[2] +% x[3], x[0] -% x[1] +% x[2] -% x[3], x[0] +% x[1] -% x[2] -% x[3], x[0] -% x[1] -% x[2] +% x[3] };
                const scale = ls[0];
                for (0..4) |k| dc[k] = ((f[k] *% scale) << @intCast(@divTrunc(qpc, 6))) >> 5;
            }
            const plane = if (comp == 0) pic.u else pic.v;
            for (0..4) |b| {
                const bi = comp * 4 + b;
                const has_ac = c.cmask & (@as(u8, 1) << @intCast(bi)) != 0;
                if (!has_ac and dc[b] == 0) continue;
                const off = base + (b >> 1) * 4 * CW + (b & 1) * 4;
                if (!has_ac) {
                    addDc4(plane[off..], CW, dc[b]);
                } else {
                    idct4Add(plane[off..], CW, &c.cac[bi], ls, qpc, dc[b]);
                }
            }
        }
    }

    fn reconIntra(self: *Decoder) void {
        const c = &self.mb;
        const s = &self.sl;
        const pic = self.cur.?;
        const W: usize = self.mb_w * 16;
        const base = @as(usize, c.mby) * 16 * W + @as(usize, c.mbx) * 16;
        const al = self.intraAvail(c.al, c.addr -% 1);
        const at = self.intraAvail(c.at, c.addr -% self.mb_w);
        const atl = self.intraAvail(c.atl, c.addr -% self.mb_w -% 1);
        const atr = self.intraAvail(c.atr, c.addr -% self.mb_w +% 1);
        const qp = c.qp;
        if (c.flags & MB_I16 != 0) {
            pred16x16(pic.y, base, W, c.i16_mode, al, at, atl);
            var dc: [16]i32 = @splat(0);
            const ls = &s.ls4[0][@intCast(@mod(qp, 6))];
            if (c.dc_coded) {
                // f = H * c * H
                var t: [16]i32 = undefined;
                for (0..4) |i| {
                    const r = c.dc[i * 4 ..][0..4];
                    const a0 = r[0] +% r[1];
                    const a1 = r[0] -% r[1];
                    const a2 = r[2] +% r[3];
                    const a3 = r[2] -% r[3];
                    t[i * 4 + 0] = a0 +% a2;
                    t[i * 4 + 1] = a0 -% a2;
                    t[i * 4 + 2] = a1 -% a3;
                    t[i * 4 + 3] = a1 +% a3;
                }
                for (0..4) |j| {
                    const a0 = t[j] +% t[4 + j];
                    const a1 = t[j] -% t[4 + j];
                    const a2 = t[8 + j] +% t[12 + j];
                    const a3 = t[8 + j] -% t[12 + j];
                    const f = [4]i32{ a0 +% a2, a0 -% a2, a1 -% a3, a1 +% a3 };
                    for (0..4) |i| {
                        const v = f[i] *% ls[0];
                        const q6 = @divTrunc(qp, 6);
                        dc[i * 4 + j] = if (qp >= 36) v << @intCast(q6 - 6) else (v +% (@as(i32, 1) << @intCast(5 - q6))) >> @intCast(6 - q6);
                    }
                }
            }
            for (0..16) |r| {
                const off = base + (r / 4) * 4 * W + (r % 4) * 4;
                if (c.lmask & (@as(u16, 1) << @intCast(r)) != 0) {
                    idct4Add(pic.y[off..], W, &c.coef[r], ls, qp, dc[r]);
                } else if (dc[r] != 0) addDc4(pic.y[off..], W, dc[r]);
            }
        } else if (c.t8) {
            const ls = &s.ls8[0][@intCast(@mod(qp, 6))];
            for (0..4) |b8| {
                const bx = b8 & 1;
                const by = b8 >> 1;
                const off = base + by * 8 * W + bx * 8;
                const l = bx > 0 or al;
                const t = by > 0 or at;
                const tl = if (bx > 0 and by > 0) true else if (bx > 0) at else if (by > 0) al else atl;
                const tr = if (by == 0) (if (bx == 0) at else atr) else bx == 0;
                pred8x8l(pic.y, off, W, @intCast(c.ipred[by * 8 + bx * 2]), l, t, tl, tr);
                if (c.l8mask & (@as(u8, 1) << @intCast(b8)) != 0) idct8Add(pic.y[off..], W, &c.coef8[b8], ls, qp);
            }
        } else {
            const ls = &s.ls4[0][@intCast(@mod(qp, 6))];
            for (0..16) |blk| {
                const x = blk_x[blk];
                const y = blk_y[blk];
                const r = y * 4 + x;
                const off = base + y * 4 * W + x * 4;
                const l = x > 0 or al;
                const t = y > 0 or at;
                const tl = if (x > 0 and y > 0) true else if (x > 0) at else if (y > 0) al else atl;
                var tr: bool = undefined;
                if (y == 0) {
                    tr = if (x < 3) at else atr;
                } else {
                    tr = x < 3 and raster_to_blk[(y - 1) * 4 + x + 1] < blk;
                }
                pred4x4(pic.y, off, W, @intCast(c.ipred[r]), l, t, tl, tr);
                if (c.lmask & (@as(u16, 1) << @intCast(r)) != 0) idct4Add(pic.y[off..], W, &c.coef[r], ls, qp, null);
            }
        }
        // chroma
        const CW: usize = self.mb_w * 8;
        const cbase = @as(usize, c.mby) * 8 * CW + @as(usize, c.mbx) * 8;
        predChroma(pic.u, cbase, CW, c.chroma_mode, al, at, atl);
        predChroma(pic.v, cbase, CW, c.chroma_mode, al, at, atl);
        self.addChromaResidual();
    }

    fn interPred(self: *Decoder) void {
        const c = &self.mb;
        // whole macroblock with uniform motion
        if (sameMotion(c, 0, 15) and allSame(c)) {
            self.predictBlock(0, 0, 16, 16);
            return;
        }
        for (0..4) |b8| {
            const x0 = (b8 & 1) * 2;
            const y0 = (b8 >> 1) * 2;
            const r0 = y0 * 4 + x0;
            if (sameMotion(c, r0, r0 + 1) and sameMotion(c, r0, r0 + 4) and sameMotion(c, r0, r0 + 5)) {
                self.predictBlock(x0, y0, 8, 8);
            } else {
                for (0..4) |k| self.predictBlock(x0 + (k & 1), y0 + (k >> 1), 4, 4);
            }
        }
    }

    fn predictBlock(self: *Decoder, bx: usize, by: usize, w: usize, h: usize) void {
        const c = &self.mb;
        const s = &self.sl;
        const pic = self.cur.?;
        const r = by * 4 + bx;
        var refs: [2]i32 = .{ c.ref[0][r], c.ref[1][r] };
        for (0..2) |l| {
            if (refs[l] >= 0 and @as(u32, @intCast(refs[l])) >= s.num_ref[l]) refs[l] = if (s.num_ref[l] > 0) 0 else -1;
        }
        const W: usize = self.mb_w * 16;
        const CW = W / 2;
        const px: i32 = @intCast(c.mbx * 16 + bx * 4);
        const py: i32 = @intCast(c.mby * 16 + by * 4);
        var tl: [2][256]u8 = undefined;
        var tc: [2][2][64]u8 = undefined;
        var used: [2]bool = .{ false, false };
        for (0..2) |l| {
            if (refs[l] < 0) continue;
            used[l] = true;
            const rp = s.list[l][@intCast(refs[l])];
            const mv = c.mv[l][r];
            mcLuma(&tl[l], rp, px, py, mv[0], mv[1], w, h);
            mcChroma(&tc[l][0], rp.u, rp.mb_w * 8, rp.mb_h * 8, @divTrunc(px, 2), @divTrunc(py, 2), mv[0], mv[1], w / 2, h / 2);
            mcChroma(&tc[l][1], rp.v, rp.mb_w * 8, rp.mb_h * 8, @divTrunc(px, 2), @divTrunc(py, 2), mv[0], mv[1], w / 2, h / 2);
        }
        if (!used[0] and !used[1]) return; // cannot happen for valid motion
        const loff = @as(usize, @intCast(py)) * W + @as(usize, @intCast(px));
        const coff = @as(usize, @intCast(py >> 1)) * CW + @as(usize, @intCast(px >> 1));
        const dsts = [3][]u8{ pic.y[loff..], pic.u[coff..], pic.v[coff..] };
        for (0..3) |plane| {
            const bw = if (plane == 0) w else w / 2;
            const bh = if (plane == 0) h else h / 2;
            const stride = if (plane == 0) W else CW;
            const sstride: usize = if (plane == 0) 16 else 8;
            const a: []const u8 = if (plane == 0) &tl[0] else &tc[0][plane - 1];
            const b: []const u8 = if (plane == 0) &tl[1] else &tc[1][plane - 1];
            const dst = dsts[plane];
            if (used[0] and used[1]) {
                const r0: usize = @intCast(refs[0]);
                const r1: usize = @intCast(refs[1]);
                if (s.weight_mode == 0) {
                    for (0..bh) |y| for (0..bw) |x| {
                        dst[y * stride + x] = @intCast((@as(u32, a[y * sstride + x]) + b[y * sstride + x] + 1) >> 1);
                    };
                } else {
                    var w0: i32 = undefined;
                    var w1: i32 = undefined;
                    var o: i32 = 0;
                    var log_wd: u5 = undefined;
                    if (s.weight_mode == 2) {
                        w0 = s.implicit_w[r0][r1];
                        w1 = 64 - w0;
                        log_wd = 5;
                    } else if (plane == 0) {
                        w0 = s.hdr.luma_w[0][r0];
                        w1 = s.hdr.luma_w[1][r1];
                        o = (s.hdr.luma_o[0][r0] + s.hdr.luma_o[1][r1] + 1) >> 1;
                        log_wd = @intCast(s.hdr.luma_denom);
                    } else {
                        w0 = s.hdr.chroma_w[0][r0][plane - 1];
                        w1 = s.hdr.chroma_w[1][r1][plane - 1];
                        o = (s.hdr.chroma_o[0][r0][plane - 1] + s.hdr.chroma_o[1][r1][plane - 1] + 1) >> 1;
                        log_wd = @intCast(s.hdr.chroma_denom);
                    }
                    const rnd: i32 = @as(i32, 1) << log_wd;
                    for (0..bh) |y| for (0..bw) |x| {
                        const v = ((@as(i32, a[y * sstride + x]) * w0 + @as(i32, b[y * sstride + x]) * w1 + rnd) >> (log_wd + 1)) + o;
                        dst[y * stride + x] = clip1(v);
                    };
                }
            } else {
                const l: usize = if (used[0]) 0 else 1;
                const src: []const u8 = if (l == 0) a else b;
                const ri: usize = @intCast(refs[l]);
                if (s.weight_mode == 1) {
                    var wt: i32 = undefined;
                    var o: i32 = undefined;
                    var log_wd: u5 = undefined;
                    if (plane == 0) {
                        wt = s.hdr.luma_w[l][ri];
                        o = s.hdr.luma_o[l][ri];
                        log_wd = @intCast(s.hdr.luma_denom);
                    } else {
                        wt = s.hdr.chroma_w[l][ri][plane - 1];
                        o = s.hdr.chroma_o[l][ri][plane - 1];
                        log_wd = @intCast(s.hdr.chroma_denom);
                    }
                    for (0..bh) |y| for (0..bw) |x| {
                        const p: i32 = src[y * sstride + x];
                        const v = if (log_wd >= 1) ((p * wt + (@as(i32, 1) << (log_wd - 1))) >> log_wd) + o else p * wt + o;
                        dst[y * stride + x] = clip1(v);
                    };
                } else {
                    for (0..bh) |y| @memcpy(dst[y * stride ..][0..bw], src[y * sstride ..][0..bw]);
                }
            }
        }
    }

    // ---------------------------------------------------------------- deblocking filter (8.7)

    fn deblockPicture(self: *Decoder, p: *Picture) void {
        if (self.mbs.len == 0 or p.mb_w != self.mb_w or p.mb_h != self.mb_h) return;
        const W = self.mb_w;
        const first = self.pic_first_slice;
        for (0..self.mb_h) |mby| {
            for (0..W) |mbx| {
                const addr = mby * W + mbx;
                const ms = &self.mbs[addr];
                if (ms.slice < first or ms.dbp >= self.dbp.items.len) continue;
                const dp = self.dbp.items[ms.dbp];
                if (dp.idc == 1) continue;
                const left_ok = mbx > 0 and self.mbs[addr - 1].slice >= first and (dp.idc == 0 or self.mbs[addr - 1].slice == ms.slice);
                const top_ok = mby > 0 and self.mbs[addr - W].slice >= first and (dp.idc == 0 or self.mbs[addr - W].slice == ms.slice);
                self.deblockMb(p, mbx, mby, dp, left_ok, top_ok);
            }
        }
    }

    fn deblockMb(self: *Decoder, p: *Picture, mbx: usize, mby: usize, dp: DbParam, left_ok: bool, top_ok: bool) void {
        const W = self.mb_w;
        const addr = mby * W + mbx;
        const mq = &self.mbs[addr];
        const t8 = mq.flags & MB_T8 != 0;
        const LW: usize = W * 16;
        const CW: usize = W * 8;
        const w4: usize = W * 4;
        const g0 = mby * 4 * w4 + mbx * 4;
        for (0..2) |dir| {
            for (0..4) |e| {
                if (e == 0 and !(if (dir == 0) left_ok else top_ok)) continue;
                if (t8 and e & 1 == 1) continue;
                const mp = if (e != 0) mq else if (dir == 0) &self.mbs[addr - 1] else &self.mbs[addr - W];
                var bs: [4]u8 = undefined;
                var any = false;
                for (0..4) |k| {
                    const qx = if (dir == 0) e else k;
                    const qy = if (dir == 0) k else e;
                    const gq = g0 + qy * w4 + qx;
                    const gp = if (dir == 0) gq - 1 else gq - w4;
                    const rq: u4 = @intCast(qy * 4 + qx);
                    const rp: u4 = if (e != 0) (if (dir == 0) rq - 1 else rq - 4) else (if (dir == 0) rq + 3 else rq + 12);
                    bs[k] = bsValue(p, mq, mp, gq, gp, rq, rp, e == 0);
                    if (bs[k] != 0) any = true;
                }
                if (!any) continue;
                const qpav: i32 = (@as(i32, mp.qp) + mq.qp + 1) >> 1;
                const ia: usize = @intCast(std.math.clamp(qpav + dp.alpha, 0, 51));
                const ib: usize = @intCast(std.math.clamp(qpav + dp.beta, 0, 51));
                const across: usize = if (dir == 0) 1 else LW;
                const along: usize = if (dir == 0) LW else 1;
                const pos = (mby * 16 + (if (dir == 1) e * 4 else 0)) * LW + mbx * 16 + (if (dir == 0) e * 4 else 0);
                filterLuma(p.y, pos, across, along, bs, alpha_tab[ia], beta_tab[ib], ia);
                if (e & 1 == 0) {
                    const cacross: usize = if (dir == 0) 1 else CW;
                    const calong: usize = if (dir == 0) CW else 1;
                    const cpos = (mby * 8 + (if (dir == 1) e * 2 else 0)) * CW + mbx * 8 + (if (dir == 0) e * 2 else 0);
                    for (0..2) |comp| {
                        const qc: i32 = (@as(i32, mp.qpc[comp]) + mq.qpc[comp] + 1) >> 1;
                        const ca: usize = @intCast(std.math.clamp(qc + dp.alpha, 0, 51));
                        const cb: usize = @intCast(std.math.clamp(qc + dp.beta, 0, 51));
                        filterChroma(if (comp == 0) p.u else p.v, cpos, cacross, calong, bs, alpha_tab[ca], beta_tab[cb], ca);
                    }
                }
            }
        }
    }
};

fn bsValue(p: *const Picture, mq: *const MbState, mp: *const MbState, gq: usize, gp: usize, rq: u4, rp: u4, mb_edge: bool) u8 {
    if (mq.flags & MB_INTRA != 0 or mp.flags & MB_INTRA != 0) return if (mb_edge) 4 else 3;
    if ((mq.nzmask >> rq) & 1 != 0 or (mp.nzmask >> rp) & 1 != 0) return 2;
    const r0q = p.refid[0][gq];
    const r0p = p.refid[0][gp];
    const r1q = p.refid[1][gq];
    const r1p = p.refid[1][gp];
    const m0q = p.mv[0][gq];
    const m0p = p.mv[0][gp];
    const m1q = p.mv[1][gq];
    const m1p = p.mv[1][gp];
    var v = r0q != r0p;
    if (!v and r0q != -1) v = mvFar(m0q, m0p);
    if (!v) v = r1q != r1p or mvFar(m1q, m1p);
    if (v) {
        if (r0q != r1p or r1q != r0p) return 1;
        return @intFromBool(mvFar(m0q, m1p) or mvFar(m1q, m0p));
    }
    return 0;
}

inline fn mvFar(a: [2]i16, b: [2]i16) bool {
    const dx = @as(i32, a[0]) - b[0];
    const dy = @as(i32, a[1]) - b[1];
    return dx >= 4 or dx <= -4 or dy >= 4 or dy <= -4;
}

inline fn absi(x: i32) i32 {
    return if (x < 0) -x else x;
}

inline fn clip1(x: i32) u8 {
    return @intCast(std.math.clamp(x, 0, 255));
}

fn filterLuma(pl: []u8, pos0: usize, a: usize, along: usize, bs: [4]u8, alpha_u: u8, beta_u: u8, ia: usize) void {
    const alpha: i32 = alpha_u;
    const beta: i32 = beta_u;
    for (0..16) |k| {
        const b = bs[k >> 2];
        if (b == 0) continue;
        const pos = pos0 + k * along;
        const p0: i32 = pl[pos - a];
        const p1: i32 = pl[pos - 2 * a];
        const q0: i32 = pl[pos];
        const q1: i32 = pl[pos + a];
        if (!(absi(p0 - q0) < alpha and absi(p1 - p0) < beta and absi(q1 - q0) < beta)) continue;
        const p2: i32 = pl[pos - 3 * a];
        const q2: i32 = pl[pos + 2 * a];
        const ap = absi(p2 - p0);
        const aq = absi(q2 - q0);
        if (b < 4) {
            const tc0: i32 = tc0_tab[ia][b - 1];
            const tc = tc0 + @intFromBool(ap < beta) + @intFromBool(aq < beta);
            const delta = std.math.clamp((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
            pl[pos - a] = clip1(p0 + delta);
            pl[pos] = clip1(q0 - delta);
            if (ap < beta) pl[pos - 2 * a] = clip1(p1 + std.math.clamp((p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1, -tc0, tc0));
            if (aq < beta) pl[pos + a] = clip1(q1 + std.math.clamp((q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1, -tc0, tc0));
        } else {
            const p3: i32 = pl[pos - 4 * a];
            const q3: i32 = pl[pos + 3 * a];
            const small = absi(p0 - q0) < ((alpha >> 2) + 2);
            if (ap < beta and small) {
                pl[pos - a] = @intCast((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
                pl[pos - 2 * a] = @intCast((p2 + p1 + p0 + q0 + 2) >> 2);
                pl[pos - 3 * a] = @intCast((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
            } else pl[pos - a] = @intCast((2 * p1 + p0 + q1 + 2) >> 2);
            if (aq < beta and small) {
                pl[pos] = @intCast((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
                pl[pos + a] = @intCast((p0 + q0 + q1 + q2 + 2) >> 2);
                pl[pos + 2 * a] = @intCast((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
            } else pl[pos] = @intCast((2 * q1 + q0 + p1 + 2) >> 2);
        }
    }
}

fn filterChroma(pl: []u8, pos0: usize, a: usize, along: usize, bs: [4]u8, alpha_u: u8, beta_u: u8, ia: usize) void {
    const alpha: i32 = alpha_u;
    const beta: i32 = beta_u;
    for (0..8) |k| {
        const b = bs[k >> 1];
        if (b == 0) continue;
        const pos = pos0 + k * along;
        const p0: i32 = pl[pos - a];
        const p1: i32 = pl[pos - 2 * a];
        const q0: i32 = pl[pos];
        const q1: i32 = pl[pos + a];
        if (!(absi(p0 - q0) < alpha and absi(p1 - p0) < beta and absi(q1 - q0) < beta)) continue;
        if (b < 4) {
            const tc: i32 = @as(i32, tc0_tab[ia][b - 1]) + 1;
            const delta = std.math.clamp((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3, -tc, tc);
            pl[pos - a] = clip1(p0 + delta);
            pl[pos] = clip1(q0 - delta);
        } else {
            pl[pos - a] = @intCast((2 * p1 + p0 + q1 + 2) >> 2);
            pl[pos] = @intCast((2 * q1 + q0 + p1 + 2) >> 2);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Per-slice and per-macroblock working state
// ---------------------------------------------------------------------------------------------

const SliceState = struct {
    hdr: SliceHeader,
    pps: Pps,
    id: u32,
    stype: SliceType,
    num_ref: [2]u32,
    qp: i32,
    last_dqp: i32,
    direct_8x8: bool,
    dbp_idx: u16,
    list: [2][32]*Picture,
    weight_mode: u8, // 0 default, 1 explicit, 2 implicit
    implicit_w: [32][32]i16,
    col: *Picture,
    dsf: [32]i32,
    ls4: [6][6][16]i32, // LevelScale4x4 per list / qp%6, raster order
    ls8: [2][6][64]i32,
    cabac: bool,
    stop_bit: usize,
};

/// Cache index of 4x4 block (x, y) relative to the macroblock; x, y in -1..4.
inline fn cidx(x: i32, y: i32) usize {
    return @intCast(12 + x + 8 * y);
}

const MbCtx = struct {
    addr: u32,
    mbx: u32,
    mby: u32,
    al: bool,
    at: bool,
    atr: bool,
    atl: bool,
    flags: u16,
    cbp: u32,
    t8: bool,
    direct8: u8,
    shape: Shape,
    part_pred: [2]u8,
    sub: [4]SubType,
    ref: [2][16]i8,
    mv: [2][16][2]i16,
    mvd: [2][16][2]u8,
    ref_cache: [2][48]i8,
    mv_cache: [2][48][2]i16,
    mvd_cache: [2][48][2]u8,
    direct_cache: [48]bool,
    dref: [2][16]i8,
    dmv: [2][16][2]i16,
    ipred: [16]i8,
    i16_mode: u8,
    chroma_mode: u8,
    qp: i32,
    lmask: u16,
    l8mask: u8,
    cmask: u8,
    dc_coded: bool,
    cdc_coded: [2]bool,
    nz: [16]u8,
    nzc: [8]u8,
    coef: [16][16]i32,
    coef8: [4][64]i32,
    dc: [16]i32,
    cdc: [2][4]i32,
    cac: [8][16]i32,
    pcm: [384]u8,
};

inline fn mvOf(m: [2]i16) [2]i32 {
    return .{ m[0], m[1] };
}

inline fn median3(a: i32, b: i32, c: i32) i32 {
    return @max(@min(a, b), @min(@max(a, b), c));
}

inline fn posRef(r: i8) i8 {
    return if (r < 0) -1 else r;
}

inline fn minPositive(a: i8, b: i8) i8 {
    if (a >= 0 and b >= 0) return @min(a, b);
    return @max(a, b);
}

fn partGeom(shape: Shape, i: usize) [4]usize {
    return switch (shape) {
        .p16x8 => .{ 0, 2 * i, 4, 2 },
        .p8x16 => .{ 2 * i, 0, 2, 4 },
        else => .{ 0, 0, 4, 4 },
    };
}

inline fn sameMotion(c: *const MbCtx, a: usize, b: usize) bool {
    return c.ref[0][a] == c.ref[0][b] and c.ref[1][a] == c.ref[1][b] and
        c.mv[0][a][0] == c.mv[0][b][0] and c.mv[0][a][1] == c.mv[0][b][1] and
        c.mv[1][a][0] == c.mv[1][b][0] and c.mv[1][a][1] == c.mv[1][b][1];
}

fn allSame(c: *const MbCtx) bool {
    for (1..16) |r| {
        if (!sameMotion(c, 0, r)) return false;
    }
    return true;
}

const sig8x8_frame = [63]u8{
    0,  1,  2,  3,  4,  5,  5,  4,  4,  3,  3,  4,  4,  4,  5,  5,
    4,  4,  4,  4,  3,  3,  6,  7,  7,  7,  8,  9,  10, 9,  8,  7,
    7,  6,  11, 12, 13, 11, 6,  7,  8,  9,  14, 10, 9,  8,  6,  11,
    12, 13, 11, 6,  9,  14, 10, 9,  11, 12, 13, 11, 14, 10, 12,
};
const last8x8 = [63]u8{
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
};

// ---------------------------------------------------------------------------------------------
// Inverse transforms (8.5.12)
// ---------------------------------------------------------------------------------------------

inline fn dq4(v: i32, qp: i32) i32 {
    const q6 = @divTrunc(qp, 6);
    if (qp >= 24) return v *% (@as(i32, 1) << @intCast(q6 - 4));
    return (v +% (@as(i32, 1) << @intCast(3 - q6))) >> @intCast(4 - q6);
}

fn idct4Add(dst: []u8, stride: usize, coef: *const [16]i32, ls: *const [16]i32, qp: i32, dc: ?i32) void {
    var d: [16]i32 = undefined;
    for (0..16) |k| d[k] = dq4(coef[k] *% ls[k], qp);
    if (dc) |v| d[0] = v;
    for (0..4) |i| {
        const r = d[i * 4 ..][0..4];
        const e = r[0] +% r[2];
        const f = r[0] -% r[2];
        const g = (r[1] >> 1) -% r[3];
        const h = r[1] +% (r[3] >> 1);
        r[0] = e +% h;
        r[1] = f +% g;
        r[2] = f -% g;
        r[3] = e -% h;
    }
    for (0..4) |j| {
        const e = d[j] +% d[8 + j];
        const f = d[j] -% d[8 + j];
        const g = (d[4 + j] >> 1) -% d[12 + j];
        const h = d[4 + j] +% (d[12 + j] >> 1);
        const o = [4]i32{ e +% h, f +% g, f -% g, e -% h };
        for (0..4) |i| {
            const p = i * stride + j;
            dst[p] = clip1(@as(i32, dst[p]) +% ((o[i] +% 32) >> 6));
        }
    }
}

fn addDc4(dst: []u8, stride: usize, dc: i32) void {
    const r = (dc +% 32) >> 6;
    for (0..4) |i| {
        for (0..4) |j| dst[i * stride + j] = clip1(@as(i32, dst[i * stride + j]) +% r);
    }
}

inline fn idct8Row(d: *[8]i32) void {
    const a0 = d[0] +% d[4];
    const a4 = d[0] -% d[4];
    const a2 = (d[2] >> 1) -% d[6];
    const a6 = d[2] +% (d[6] >> 1);
    const b0 = a0 +% a6;
    const b2 = a4 +% a2;
    const b4 = a4 -% a2;
    const b6 = a0 -% a6;
    const a1 = -%d[3] +% d[5] -% d[7] -% (d[7] >> 1);
    const a3 = d[1] +% d[7] -% d[3] -% (d[3] >> 1);
    const a5 = -%d[1] +% d[7] +% d[5] +% (d[5] >> 1);
    const a7 = d[3] +% d[5] +% d[1] +% (d[1] >> 1);
    const b1 = a1 +% (a7 >> 2);
    const b7 = a7 -% (a1 >> 2);
    const b3 = a3 +% (a5 >> 2);
    const b5 = (a3 >> 2) -% a5;
    d[0] = b0 +% b7;
    d[1] = b2 +% b5;
    d[2] = b4 +% b3;
    d[3] = b6 +% b1;
    d[4] = b6 -% b1;
    d[5] = b4 -% b3;
    d[6] = b2 -% b5;
    d[7] = b0 -% b7;
}

fn idct8Add(dst: []u8, stride: usize, coef: *const [64]i32, ls: *const [64]i32, qp: i32) void {
    var d: [64]i32 = undefined;
    const q6 = @divTrunc(qp, 6);
    for (0..64) |k| {
        const v = coef[k] *% ls[k];
        d[k] = if (qp >= 36) v *% (@as(i32, 1) << @intCast(q6 - 6)) else (v +% (@as(i32, 1) << @intCast(5 - q6))) >> @intCast(6 - q6);
    }
    for (0..8) |i| idct8Row(d[i * 8 ..][0..8]);
    for (0..8) |j| {
        var col: [8]i32 = undefined;
        for (0..8) |i| col[i] = d[i * 8 + j];
        idct8Row(&col);
        for (0..8) |i| {
            const p = i * stride + j;
            dst[p] = clip1(@as(i32, dst[p]) +% ((col[i] +% 32) >> 6));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Intra prediction (8.3)
// ---------------------------------------------------------------------------------------------

/// Directional NxN prediction (N = 4 or 8). `t[0]` = p[-1,-1], `t[1 + x]` = p[x,-1] (x < 2N);
/// `l[0]` = p[-1,-1], `l[1 + y]` = p[-1,y].
fn predNxN(comptime N: usize, plane: []u8, off: usize, stride: usize, mode: u8, t: *const [2 * N + 1]i32, l: *const [N + 1]i32, have_t: bool, have_l: bool) void {
    const n: i32 = @intCast(N);
    for (0..N) |yu| {
        for (0..N) |xu| {
            const x: i32 = @intCast(xu);
            const y: i32 = @intCast(yu);
            const T = struct {
                inline fn at(tt: *const [2 * N + 1]i32, i: i32) i32 {
                    return tt[@intCast(i + 1)];
                }
            }.at;
            const L = struct {
                inline fn at(ll: *const [N + 1]i32, i: i32) i32 {
                    return ll[@intCast(i + 1)];
                }
            }.at;
            var v: i32 = 128;
            switch (mode) {
                0 => v = T(t, x),
                1 => v = L(l, y),
                2 => {
                    var st: i32 = 0;
                    var sl: i32 = 0;
                    for (0..N) |k| {
                        st += t[1 + k];
                        sl += l[1 + k];
                    }
                    const sh: u5 = if (N == 4) 2 else 3;
                    if (have_t and have_l) {
                        v = (st + sl + n) >> (sh + 1);
                    } else if (have_l) {
                        v = (sl + (n >> 1)) >> sh;
                    } else if (have_t) {
                        v = (st + (n >> 1)) >> sh;
                    } else v = 128;
                },
                3 => {
                    if (x == n - 1 and y == n - 1) {
                        v = (T(t, 2 * n - 2) + 3 * T(t, 2 * n - 1) + 2) >> 2;
                    } else v = (T(t, x + y) + 2 * T(t, x + y + 1) + T(t, x + y + 2) + 2) >> 2;
                },
                4 => {
                    if (x > y) {
                        v = (T(t, x - y - 2) + 2 * T(t, x - y - 1) + T(t, x - y) + 2) >> 2;
                    } else if (x < y) {
                        v = (L(l, y - x - 2) + 2 * L(l, y - x - 1) + L(l, y - x) + 2) >> 2;
                    } else v = (T(t, 0) + 2 * t[0] + L(l, 0) + 2) >> 2;
                },
                5 => {
                    const z = 2 * x - y;
                    if (z >= 0 and z & 1 == 0) {
                        v = (T(t, x - (y >> 1) - 1) + T(t, x - (y >> 1)) + 1) >> 1;
                    } else if (z >= 0) {
                        v = (T(t, x - (y >> 1) - 2) + 2 * T(t, x - (y >> 1) - 1) + T(t, x - (y >> 1)) + 2) >> 2;
                    } else if (z == -1) {
                        v = (L(l, 0) + 2 * t[0] + T(t, 0) + 2) >> 2;
                    } else v = (L(l, y - 2 * x - 1) + 2 * L(l, y - 2 * x - 2) + L(l, y - 2 * x - 3) + 2) >> 2;
                },
                6 => {
                    const z = 2 * y - x;
                    if (z >= 0 and z & 1 == 0) {
                        v = (L(l, y - (x >> 1) - 1) + L(l, y - (x >> 1)) + 1) >> 1;
                    } else if (z >= 0) {
                        v = (L(l, y - (x >> 1) - 2) + 2 * L(l, y - (x >> 1) - 1) + L(l, y - (x >> 1)) + 2) >> 2;
                    } else if (z == -1) {
                        v = (L(l, 0) + 2 * t[0] + T(t, 0) + 2) >> 2;
                    } else v = (T(t, x - 2 * y - 1) + 2 * T(t, x - 2 * y - 2) + T(t, x - 2 * y - 3) + 2) >> 2;
                },
                7 => {
                    if (y & 1 == 0) {
                        v = (T(t, x + (y >> 1)) + T(t, x + (y >> 1) + 1) + 1) >> 1;
                    } else v = (T(t, x + (y >> 1)) + 2 * T(t, x + (y >> 1) + 1) + T(t, x + (y >> 1) + 2) + 2) >> 2;
                },
                8 => {
                    const z = x + 2 * y;
                    const lim = 2 * n - 3;
                    if (z < lim and z & 1 == 0) {
                        v = (L(l, y + (x >> 1)) + L(l, y + (x >> 1) + 1) + 1) >> 1;
                    } else if (z < lim) {
                        v = (L(l, y + (x >> 1)) + 2 * L(l, y + (x >> 1) + 1) + L(l, y + (x >> 1) + 2) + 2) >> 2;
                    } else if (z == lim) {
                        v = (L(l, n - 2) + 3 * L(l, n - 1) + 2) >> 2;
                    } else v = L(l, n - 1);
                },
                else => {},
            }
            plane[off + yu * stride + xu] = clip1(v);
        }
    }
}

fn pred4x4(plane: []u8, off: usize, stride: usize, mode: u8, have_l: bool, have_t: bool, have_tl: bool, have_tr: bool) void {
    var t: [9]i32 = @splat(128);
    var l: [5]i32 = @splat(128);
    if (have_tl) {
        t[0] = plane[off - stride - 1];
        l[0] = t[0];
    }
    if (have_t) {
        for (0..4) |x| t[1 + x] = plane[off - stride + x];
        for (4..8) |x| t[1 + x] = if (have_tr) plane[off - stride + x] else t[4];
    }
    if (have_l) {
        for (0..4) |y| l[1 + y] = plane[off + y * stride - 1];
    }
    predNxN(4, plane, off, stride, mode, &t, &l, have_t, have_l);
}

fn pred8x8l(plane: []u8, off: usize, stride: usize, mode: u8, have_l: bool, have_t: bool, have_tl: bool, have_tr: bool) void {
    // raw neighbours
    var rt: [16]i32 = @splat(128);
    var rl: [8]i32 = @splat(128);
    var rtl: i32 = 128;
    if (have_tl) rtl = plane[off - stride - 1];
    if (have_t) {
        for (0..8) |x| rt[x] = plane[off - stride + x];
        for (8..16) |x| rt[x] = if (have_tr) plane[off - stride + x] else rt[7];
    }
    if (have_l) {
        for (0..8) |y| rl[y] = plane[off + y * stride - 1];
    }
    // reference sample filtering (8.3.2.2.1)
    var t: [17]i32 = @splat(128);
    var l: [9]i32 = @splat(128);
    if (have_t) {
        t[1] = if (have_tl) (rtl + 2 * rt[0] + rt[1] + 2) >> 2 else (3 * rt[0] + rt[1] + 2) >> 2;
        for (1..15) |x| t[1 + x] = (rt[x - 1] + 2 * rt[x] + rt[x + 1] + 2) >> 2;
        t[16] = (rt[14] + 3 * rt[15] + 2) >> 2;
    }
    if (have_tl) {
        var v = rtl;
        if (!have_t and have_l) {
            v = (3 * rtl + rl[0] + 2) >> 2;
        } else if (have_t and !have_l) {
            v = (3 * rtl + rt[0] + 2) >> 2;
        } else if (have_t and have_l) {
            v = (rt[0] + 2 * rtl + rl[0] + 2) >> 2;
        }
        t[0] = v;
    }
    if (have_l) {
        l[1] = if (have_tl) (rtl + 2 * rl[0] + rl[1] + 2) >> 2 else (3 * rl[0] + rl[1] + 2) >> 2;
        for (1..7) |y| l[1 + y] = (rl[y - 1] + 2 * rl[y] + rl[y + 1] + 2) >> 2;
        l[8] = (rl[6] + 3 * rl[7] + 2) >> 2;
    }
    l[0] = t[0];
    predNxN(8, plane, off, stride, mode, &t, &l, have_t, have_l);
}

fn pred16x16(plane: []u8, off: usize, stride: usize, mode: u8, have_l: bool, have_t: bool, have_tl: bool) void {
    var t: [16]i32 = @splat(128);
    var l: [16]i32 = @splat(128);
    var tl: i32 = 128;
    if (have_t) for (0..16) |x| {
        t[x] = plane[off - stride + x];
    };
    if (have_l) for (0..16) |y| {
        l[y] = plane[off + y * stride - 1];
    };
    if (have_tl) tl = plane[off - stride - 1];
    switch (mode) {
        0 => for (0..16) |y| for (0..16) |x| {
            plane[off + y * stride + x] = @intCast(t[x]);
        },
        1 => for (0..16) |y| @memset(plane[off + y * stride ..][0..16], @intCast(l[y])),
        2 => {
            var st: i32 = 0;
            var sl: i32 = 0;
            for (0..16) |k| {
                st += t[k];
                sl += l[k];
            }
            const v: i32 = if (have_t and have_l) (st + sl + 16) >> 5 else if (have_l) (sl + 8) >> 4 else if (have_t) (st + 8) >> 4 else 128;
            for (0..16) |y| @memset(plane[off + y * stride ..][0..16], @intCast(v));
        },
        else => {
            var hh: i32 = 0;
            var vv: i32 = 0;
            for (0..8) |k| {
                const ki: i32 = @intCast(k);
                const tp = if (k == 7) tl else t[6 - k];
                const lp = if (k == 7) tl else l[6 - k];
                hh += (ki + 1) * (t[8 + k] - tp);
                vv += (ki + 1) * (l[8 + k] - lp);
            }
            const a = 16 * (l[15] + t[15]);
            const b = (5 * hh + 32) >> 6;
            const c = (5 * vv + 32) >> 6;
            for (0..16) |y| for (0..16) |x| {
                const xi: i32 = @intCast(x);
                const yi: i32 = @intCast(y);
                plane[off + y * stride + x] = clip1((a + b * (xi - 7) + c * (yi - 7) + 16) >> 5);
            };
        },
    }
}

fn predChroma(plane: []u8, off: usize, stride: usize, mode: u8, have_l: bool, have_t: bool, have_tl: bool) void {
    var t: [8]i32 = @splat(128);
    var l: [8]i32 = @splat(128);
    var tl: i32 = 128;
    if (have_t) for (0..8) |x| {
        t[x] = plane[off - stride + x];
    };
    if (have_l) for (0..8) |y| {
        l[y] = plane[off + y * stride - 1];
    };
    if (have_tl) tl = plane[off - stride - 1];
    switch (mode) {
        0 => {
            for (0..4) |blk| {
                const bx = (blk & 1) * 4;
                const by = (blk >> 1) * 4;
                var st: i32 = 0;
                var sl: i32 = 0;
                for (0..4) |k| {
                    st += t[bx + k];
                    sl += l[by + k];
                }
                var v: i32 = 128;
                if (blk == 0 or blk == 3) {
                    if (have_t and have_l) {
                        v = (st + sl + 4) >> 3;
                    } else if (have_l) {
                        v = (sl + 2) >> 2;
                    } else if (have_t) v = (st + 2) >> 2;
                } else if (blk == 1) {
                    if (have_t) {
                        v = (st + 2) >> 2;
                    } else if (have_l) v = (sl + 2) >> 2;
                } else {
                    if (have_l) {
                        v = (sl + 2) >> 2;
                    } else if (have_t) v = (st + 2) >> 2;
                }
                for (0..4) |y| @memset(plane[off + (by + y) * stride + bx ..][0..4], @intCast(v));
            }
        },
        1 => for (0..8) |y| @memset(plane[off + y * stride ..][0..8], @intCast(l[y])),
        2 => for (0..8) |y| for (0..8) |x| {
            plane[off + y * stride + x] = @intCast(t[x]);
        },
        else => {
            var hh: i32 = 0;
            var vv: i32 = 0;
            for (0..4) |k| {
                const ki: i32 = @intCast(k);
                const tp = if (k == 3) tl else t[2 - k];
                const lp = if (k == 3) tl else l[2 - k];
                hh += (ki + 1) * (t[4 + k] - tp);
                vv += (ki + 1) * (l[4 + k] - lp);
            }
            const a = 16 * (l[7] + t[7]);
            const b = (34 * hh + 32) >> 6;
            const c = (34 * vv + 32) >> 6;
            for (0..8) |y| for (0..8) |x| {
                const xi: i32 = @intCast(x);
                const yi: i32 = @intCast(y);
                plane[off + y * stride + x] = clip1((a + b * (xi - 3) + c * (yi - 3) + 16) >> 5);
            };
        },
    }
}

// ---------------------------------------------------------------------------------------------
// Motion compensation (8.4.2.2)
// ---------------------------------------------------------------------------------------------

inline fn tap6(a: i32, b: i32, c: i32, d: i32, e: i32, f: i32) i32 {
    return a - 5 * b + 20 * c + 20 * d - 5 * e + f;
}

/// Luma sample interpolation of a w x h block (w, h <= 16) into dst (stride 16).
fn mcLuma(dst: *[256]u8, rp: *const Picture, px: i32, py: i32, mvx: i16, mvy: i16, w: usize, h: usize) void {
    const PW: i32 = @intCast(rp.mb_w * 16);
    const PH: i32 = @intCast(rp.mb_h * 16);
    const stride: usize = rp.mb_w * 16;
    const fx: u32 = @intCast(mvx & 3);
    const fy: u32 = @intCast(mvy & 3);
    const x0 = px + (mvx >> 2);
    const y0 = py + (mvy >> 2);
    // source window with 2 samples of margin before and 3 after, edge-clamped
    const S = 21;
    var src: [S * S]u8 = undefined;
    const ww = w + 5;
    const wh = h + 5;
    const inside = x0 - 2 >= 0 and y0 - 2 >= 0 and x0 + @as(i32, @intCast(w)) + 3 <= PW and y0 + @as(i32, @intCast(h)) + 3 <= PH;
    for (0..wh) |r| {
        const sy: i32 = std.math.clamp(y0 - 2 + @as(i32, @intCast(r)), 0, PH - 1);
        const row = rp.y[@as(usize, @intCast(sy)) * stride ..];
        if (inside) {
            @memcpy(src[r * S ..][0..ww], row[@intCast(x0 - 2)..][0..ww]);
        } else {
            for (0..ww) |cc| {
                const sx: i32 = std.math.clamp(x0 - 2 + @as(i32, @intCast(cc)), 0, PW - 1);
                src[r * S + cc] = row[@intCast(sx)];
            }
        }
    }
    const G = struct {
        inline fn g(s: *const [S * S]u8, x: usize, y: usize) i32 {
            return s[(y + 2) * S + x + 2];
        }
        inline fn b1(s: *const [S * S]u8, x: usize, y: usize) i32 {
            const o = (y + 2) * S + x;
            return tap6(s[o], s[o + 1], s[o + 2], s[o + 3], s[o + 4], s[o + 5]);
        }
        inline fn h1(s: *const [S * S]u8, x: usize, y: usize) i32 {
            const o = y * S + x + 2;
            return tap6(s[o], s[o + S], s[o + 2 * S], s[o + 3 * S], s[o + 4 * S], s[o + 5 * S]);
        }
        inline fn hb(s: *const [S * S]u8, x: usize, y: usize) i32 {
            return clip1((b1(s, x, y) + 16) >> 5);
        }
        inline fn hv(s: *const [S * S]u8, x: usize, y: usize) i32 {
            return clip1((h1(s, x, y) + 16) >> 5);
        }
    };
    if (fx == 0 and fy == 0) {
        for (0..h) |y| @memcpy(dst[y * 16 ..][0..w], src[(y + 2) * S + 2 ..][0..w]);
        return;
    }
    // centre samples j (needed when either fraction is 2 and the other is non-zero, or both 2)
    var jbuf: [16 * 16]i32 = undefined;
    const need_j = (fx == 2 and fy != 0) or (fy == 2 and fx != 0);
    if (need_j) {
        var tmp: [21 * 16]i32 = undefined; // horizontal intermediates for rows -2..h+2
        for (0..wh) |r| {
            for (0..w) |x| {
                const o = r * S + x;
                tmp[r * 16 + x] = tap6(src[o], src[o + 1], src[o + 2], src[o + 3], src[o + 4], src[o + 5]);
            }
        }
        for (0..h) |y| {
            for (0..w) |x| {
                const o = y * 16 + x;
                const v = tap6(tmp[o], tmp[o + 16], tmp[o + 32], tmp[o + 48], tmp[o + 64], tmp[o + 80]);
                jbuf[y * 16 + x] = clip1((v + 512) >> 10);
            }
        }
    }
    const s = &src;
    for (0..h) |y| {
        for (0..w) |x| {
            const v: i32 = switch (fy * 4 + fx) {
                1 => (G.g(s, x, y) + G.hb(s, x, y) + 1) >> 1,
                2 => G.hb(s, x, y),
                3 => (G.g(s, x + 1, y) + G.hb(s, x, y) + 1) >> 1,
                4 => (G.g(s, x, y) + G.hv(s, x, y) + 1) >> 1,
                5 => (G.hb(s, x, y) + G.hv(s, x, y) + 1) >> 1,
                6 => (G.hb(s, x, y) + jbuf[y * 16 + x] + 1) >> 1,
                7 => (G.hb(s, x, y) + G.hv(s, x + 1, y) + 1) >> 1,
                8 => G.hv(s, x, y),
                9 => (G.hv(s, x, y) + jbuf[y * 16 + x] + 1) >> 1,
                10 => jbuf[y * 16 + x],
                11 => (G.hv(s, x + 1, y) + jbuf[y * 16 + x] + 1) >> 1,
                12 => (G.g(s, x, y + 1) + G.hv(s, x, y) + 1) >> 1,
                13 => (G.hb(s, x, y + 1) + G.hv(s, x, y) + 1) >> 1,
                14 => (G.hb(s, x, y + 1) + jbuf[y * 16 + x] + 1) >> 1,
                else => (G.hb(s, x, y + 1) + G.hv(s, x + 1, y) + 1) >> 1,
            };
            dst[y * 16 + x] = @intCast(v);
        }
    }
}

/// Chroma sample interpolation of a w x h block (w, h <= 8) into dst (stride 8).
fn mcChroma(dst: *[64]u8, plane: []const u8, pw_u: u32, ph_u: u32, cx: i32, cy: i32, mvx: i16, mvy: i16, w: usize, h: usize) void {
    const PW: i32 = @intCast(pw_u);
    const PH: i32 = @intCast(ph_u);
    const stride: usize = pw_u;
    const fx: i32 = mvx & 7;
    const fy: i32 = mvy & 7;
    const x0 = cx + (mvx >> 3);
    const y0 = cy + (mvy >> 3);
    var src: [9 * 9]i32 = undefined;
    for (0..h + 1) |r| {
        const sy: usize = @intCast(std.math.clamp(y0 + @as(i32, @intCast(r)), 0, PH - 1));
        for (0..w + 1) |cc| {
            const sx: usize = @intCast(std.math.clamp(x0 + @as(i32, @intCast(cc)), 0, PW - 1));
            src[r * 9 + cc] = plane[sy * stride + sx];
        }
    }
    const wa = (8 - fx) * (8 - fy);
    const wb = fx * (8 - fy);
    const wc = (8 - fx) * fy;
    const wd = fx * fy;
    for (0..h) |y| {
        for (0..w) |x| {
            const o = y * 9 + x;
            dst[y * 8 + x] = @intCast((wa * src[o] + wb * src[o + 1] + wc * src[o + 9] + wd * src[o + 10] + 32) >> 6);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Colour conversion
// ---------------------------------------------------------------------------------------------

/// Converts a frame to packed RGB24 (out.len >= width * height * 3). Uses BT.601 coefficients unless
/// the VUI signals BT.709 (matrix_coefficients 1); limited range unless video_full_range_flag is set.
/// Chroma is upsampled by sample replication.
pub fn frameToRgb(frame: Frame, out: []u8) Error!void {
    const w: usize = frame.width;
    const h: usize = frame.height;
    if (out.len < w * h * 3) return error.InvalidData;
    const cw = w / 2;
    if (frame.y.len < w * h or frame.u.len < cw * (h / 2) or frame.v.len < cw * (h / 2)) return error.InvalidData;
    // coefficients in 1/65536 units: [luma scale, rv, gu, gv, bu]
    const bt709 = frame.matrix_coefficients == 1;
    const full = frame.full_range;
    const k: [5]i64 = if (full)
        (if (bt709) .{ 65536, 103206, 12276, 30679, 121609 } else .{ 65536, 91881, 22553, 46802, 116130 })
    else
        (if (bt709) .{ 76309, 117489, 13975, 34925, 138438 } else .{ 76309, 104597, 25675, 53279, 132201 });
    const yoff: i64 = if (full) 0 else 16;
    for (0..h) |y| {
        const cy = @min(y / 2, (h / 2) -| 1);
        for (0..w) |x| {
            const cx = @min(x / 2, cw -| 1);
            const Y: i64 = (@as(i64, frame.y[y * w + x]) - yoff) * k[0];
            var U: i64 = 0;
            var V: i64 = 0;
            if (cw > 0 and h / 2 > 0) {
                U = @as(i64, frame.u[cy * cw + cx]) - 128;
                V = @as(i64, frame.v[cy * cw + cx]) - 128;
            }
            const r = (Y + k[1] * V + 32768) >> 16;
            const g = (Y - k[2] * U - k[3] * V + 32768) >> 16;
            const b = (Y + k[4] * U + 32768) >> 16;
            const o = (y * w + x) * 3;
            out[o] = @intCast(std.math.clamp(r, 0, 255));
            out[o + 1] = @intCast(std.math.clamp(g, 0, 255));
            out[o + 2] = @intCast(std.math.clamp(b, 0, 255));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tests. Reference MD5s (per frame and plane, display order) come from FFmpeg/libavcodec:
//   ffmpeg -i clip.264 -fps_mode passthrough -f rawvideo -pix_fmt yuv420p ref.yuv
// The clips were made with libx264 (see testdata/h264/README) or crafted (I_PCM, POC type 1).
// ---------------------------------------------------------------------------------------------

const testing = std.testing;

const RefChecker = struct {
    name: []const u8,
    lines: std.mem.TokenIterator(u8, .scalar),
    width: u32,
    height: u32,
    count: u32,
    seen: u32 = 0,

    fn init(name: []const u8, md5: []const u8) !RefChecker {
        var it = std.mem.tokenizeScalar(u8, md5, '\n');
        const head = it.next() orelse return error.TestUnexpectedResult;
        var f = std.mem.tokenizeScalar(u8, head, ' ');
        const w = try std.fmt.parseInt(u32, f.next().?, 10);
        const h = try std.fmt.parseInt(u32, f.next().?, 10);
        const n = try std.fmt.parseInt(u32, f.next().?, 10);
        return .{ .name = name, .lines = it, .width = w, .height = h, .count = n };
    }

    fn check(self: *RefChecker, fr: Frame) !void {
        const idx = self.seen;
        self.seen += 1;
        const line = self.lines.next() orelse {
            std.debug.print("{s}: decoder produced more frames than the reference ({d})\n", .{ self.name, self.count });
            return error.TestUnexpectedResult;
        };
        if (fr.width != self.width or fr.height != self.height) {
            std.debug.print("{s}: frame {d}: size {d}x{d}, expected {d}x{d}\n", .{ self.name, idx, fr.width, fr.height, self.width, self.height });
            return error.TestUnexpectedResult;
        }
        var f = std.mem.tokenizeScalar(u8, line, ' ');
        const planes = [3][]const u8{ fr.y, fr.u, fr.v };
        const pname = [3][]const u8{ "Y", "U", "V" };
        for (0..3) |p| {
            var d: [16]u8 = undefined;
            std.crypto.hash.Md5.hash(planes[p], &d, .{});
            const hex = std.fmt.bytesToHex(d, .lower);
            const want = f.next() orelse return error.TestUnexpectedResult;
            if (!std.mem.eql(u8, &hex, want)) {
                std.debug.print("{s}: first mismatch at frame {d} (display order), plane {s}: md5 {s}, expected {s}\n", .{ self.name, idx, pname[p], &hex, want });
                return error.TestUnexpectedResult;
            }
        }
    }

    fn finish(self: *RefChecker) !void {
        if (self.seen != self.count) {
            std.debug.print("{s}: decoder produced {d} frames, reference has {d}\n", .{ self.name, self.seen, self.count });
            return error.TestUnexpectedResult;
        }
    }
};

fn drain(dec: *Decoder, rc: *RefChecker) !void {
    while (dec.nextFrame()) |fr| try rc.check(fr);
}

fn checkClip(comptime name: []const u8) !void {
    const stream = @embedFile("testdata/h264/" ++ name ++ ".264");
    const md5 = @embedFile("testdata/h264/" ++ name ++ ".md5");
    var rc = try RefChecker.init(name, md5);
    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();
    // feed NAL by NAL to exercise incremental output as well
    var nals = AnnexBIterator{ .data = stream };
    while (nals.next()) |n| {
        try dec.feed(n);
        try drain(&dec, &rc);
    }
    try dec.flush();
    try drain(&dec, &rc);
    try rc.finish();
}

/// Splits an Annex-B byte stream into NAL units (test helper).
const AnnexBIterator = struct {
    data: []const u8,
    pos: usize = 0,

    fn next(self: *AnnexBIterator) ?[]const u8 {
        const d = self.data;
        var i = self.pos;
        // find start code
        while (i + 2 < d.len and !(d[i] == 0 and d[i + 1] == 0 and d[i + 2] == 1)) i += 1;
        if (i + 2 >= d.len) return null;
        const s = i + 3;
        var e = s;
        while (e + 2 < d.len and !(d[e] == 0 and d[e + 1] == 0 and d[e + 2] == 1)) e += 1;
        if (e + 2 >= d.len) e = d.len;
        self.pos = e;
        var end = e;
        while (end > s and d[end - 1] == 0) end -= 1;
        return d[s..end];
    }
};

test "h264 baseline CAVLC (POC type 2)" {
    try checkClip("baseline_cavlc");
}
test "h264 main CABAC B-pyramid, weighted P (weightp 2) and weighted B" {
    try checkClip("main_cabac_b");
}
test "h264 high JVT scaling matrices + 8x8 transform" {
    try checkClip("high_cqm_jvt");
}
test "h264 high custom scaling matrices (all lists)" {
    try checkClip("high_cqm_custom");
}
test "h264 four slices per picture, periodic IDR" {
    try checkClip("slices4");
}
test "h264 5 reference frames" {
    try checkClip("refs5");
}
test "h264 SPS cropping 322x242" {
    try checkClip("odd_crop");
}
test "h264 constrained intra prediction" {
    try checkClip("constrained_intra");
}
test "h264 deblocking disabled (idc 1)" {
    try checkClip("deblock_off");
}
test "h264 deblocking offsets" {
    try checkClip("deblock_offsets");
}
test "h264 temporal direct, strict B-pyramid" {
    try checkClip("temporal_direct");
}
test "h264 CAVLC B-frames with 8x8 transform, spatial direct" {
    try checkClip("cavlc_b_8x8");
}
test "h264 explicit weighted P prediction, multiple refs" {
    try checkClip("weightp_refs");
}
test "h264 fade with weighted bi-prediction" {
    try checkClip("fade_bi");
}
test "h264 intra only, 8x8 intra" {
    try checkClip("intra_only");
}
test "h264 I_PCM CAVLC (crafted)" {
    try checkClip("pcm_cavlc");
}
test "h264 I_PCM CABAC (crafted)" {
    try checkClip("pcm_cabac");
}
test "h264 POC type 1 (crafted SPS rewrite)" {
    try checkClip("poc1");
}

test "h264 avcC + length-prefixed samples (MP4)" {
    const blob = @embedFile("testdata/h264/avcc.bin");
    const md5 = @embedFile("testdata/h264/avcc.md5");
    var rc = try RefChecker.init("avcc", md5);
    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();
    const ex_len = std.mem.readInt(u32, blob[0..4], .big);
    try dec.initFromAvcC(blob[4 .. 4 + ex_len]);
    var pos: usize = 4 + ex_len;
    const n = std.mem.readInt(u32, blob[pos..][0..4], .big);
    pos += 4;
    for (0..n) |_| {
        const len = std.mem.readInt(u32, blob[pos..][0..4], .big);
        pos += 4;
        try dec.decodeAvcSample(blob[pos .. pos + len]);
        pos += len;
        try drain(&dec, &rc);
    }
    try dec.flush();
    try drain(&dec, &rc);
    try rc.finish();
}

test "h264 interlaced stream is rejected with error.Unsupported" {
    const stream = @embedFile("testdata/h264/interlaced.264");
    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();
    try testing.expectError(error.Unsupported, dec.decodeAnnexB(stream));
    try dec.flush();
    try testing.expect(dec.nextFrame() == null);
}

test "h264 other unsupported NAL units" {
    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();
    try testing.expectError(error.Unsupported, dec.feed(&.{ 0x02, 0x80 })); // data partition A
    try testing.expectError(error.Unsupported, dec.feed(&.{ 0x14, 0x80 })); // SVC slice extension
    try dec.feed(&.{ 0x06, 0x05, 0x80 }); // SEI is ignored
}

test "h264 arbitrary slice order is rejected with error.Unsupported" {
    // slices4: the first picture is an IDR coded as 4 slices; feed slices 0, 2, 1.
    var nals = AnnexBIterator{ .data = @embedFile("testdata/h264/slices4.264") };
    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();
    var idr: [4][]const u8 = undefined;
    var n_idr: usize = 0;
    while (nals.next()) |n| {
        switch (n[0] & 31) {
            7, 8 => try dec.feed(n),
            5 => {
                idr[n_idr] = n;
                n_idr += 1;
                if (n_idr == 4) break;
            },
            else => {},
        }
    }
    try testing.expectEqual(@as(usize, 4), n_idr);
    try dec.feed(idr[0]);
    try dec.feed(idr[2]);
    try testing.expectError(error.Unsupported, dec.feed(idr[1]));
}

fn fuzzOne(stream: []const u8, rgb: []u8) !void {
    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();
    var nals = AnnexBIterator{ .data = stream };
    while (nals.next()) |n| {
        dec.feed(n) catch |e| if (e == error.OutOfMemory) return e;
        while (dec.nextFrame()) |fr| {
            if (fr.width * fr.height * 3 <= rgb.len) try fr.toRgb(rgb[0 .. fr.width * fr.height * 3]);
        }
    }
    dec.flush() catch |e| if (e == error.OutOfMemory) return e;
    while (dec.nextFrame()) |_| {}
}

test "h264 corrupt and truncated streams never crash" {
    const streams = [_][]const u8{
        @embedFile("testdata/h264/baseline_cavlc.264"),
        @embedFile("testdata/h264/main_cabac_b.264"),
        @embedFile("testdata/h264/high_cqm_custom.264"),
        @embedFile("testdata/h264/cavlc_b_8x8.264"),
        @embedFile("testdata/h264/pcm_cabac.264"),
        @embedFile("testdata/h264/temporal_direct.264"),
    };
    const rgb = try testing.allocator.alloc(u8, 322 * 242 * 3);
    defer testing.allocator.free(rgb);
    var prng = std.Random.DefaultPrng.init(0x264);
    const r = prng.random();
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);
    for (streams) |s| {
        // truncations
        var cut: usize = 7;
        while (cut < s.len) : (cut += s.len / 23 + 1) try fuzzOne(s[0..cut], rgb);
        // random byte corruption
        for (0..24) |_| {
            buf.clearRetainingCapacity();
            try buf.appendSlice(testing.allocator, s);
            const flips = 1 + r.uintLessThan(usize, 12);
            for (0..flips) |_| {
                const p = r.uintLessThan(usize, buf.items.len);
                buf.items[p] ^= @as(u8, 1) << r.int(u3);
            }
            if (r.boolean()) {
                const p = r.uintLessThan(usize, buf.items.len);
                buf.items[p] = r.int(u8);
            }
            try fuzzOne(buf.items, rgb);
        }
        // garbage payloads behind valid headers
        for (0..16) |_| {
            buf.clearRetainingCapacity();
            try buf.appendSlice(testing.allocator, s[0..@min(s.len, 64)]);
            const extra = r.uintLessThan(usize, 2000);
            for (0..extra) |_| try buf.append(testing.allocator, r.int(u8));
            try fuzzOne(buf.items, rgb);
        }
    }
}

test "h264 long stream decoded in one call before any frame is read" {
    // 5 copies of a 20-frame stream (each starts with an IDR): 100 output frames stay queued.
    const stream = @embedFile("testdata/h264/main_cabac_b.264");
    const md5 = @embedFile("testdata/h264/main_cabac_b.md5");
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(testing.allocator);
    for (0..5) |_| try buf.appendSlice(testing.allocator, stream);
    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();
    try dec.decodeAnnexB(buf.items);
    try dec.flush();
    for (0..5) |_| {
        var rc = try RefChecker.init("main_cabac_b/x5", md5);
        for (0..rc.count) |_| try rc.check(dec.nextFrame() orelse return error.TestUnexpectedResult);
        try rc.finish();
    }
    try testing.expect(dec.nextFrame() == null);
}

test "h264 decoder recovers after an error" {
    const stream = @embedFile("testdata/h264/baseline_cavlc.264");
    const md5 = @embedFile("testdata/h264/baseline_cavlc.md5");
    var dec = Decoder.init(testing.allocator);
    defer dec.deinit();
    // feed garbage first
    _ = dec.decodeAnnexB(&.{ 0, 0, 1, 0x65, 0xff, 0x12, 0x00, 0x00, 1, 0x67, 0x42 }) catch {};
    try dec.flush();
    while (dec.nextFrame()) |_| {}
    var rc = try RefChecker.init("baseline_cavlc/recover", md5);
    try dec.decodeAnnexB(stream);
    try dec.flush();
    try drain(&dec, &rc);
    try rc.finish();
}

test "h264 toRgb conversion" {
    var y = [_]u8{ 16, 235, 128, 128 };
    var u = [_]u8{128};
    var v = [_]u8{128};
    var out: [12]u8 = undefined;
    const fr = Frame{ .width = 2, .height = 2, .y = &y, .u = &u, .v = &v, .poc = 0, .full_range = false, .matrix_coefficients = 2 };
    try fr.toRgb(&out);
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 255, 255, 255, 130, 130, 130, 130, 130, 130 }, &out);
    // limited-range BT.601 red (Y 81, Cb 90, Cr 240)
    y = .{ 81, 81, 81, 81 };
    u = .{90};
    v = .{240};
    try fr.toRgb(&out);
    try testing.expect(out[0] >= 253 and out[1] <= 2 and out[2] <= 2);
    // full range BT.709 grey
    y = .{ 200, 200, 200, 200 };
    u = .{128};
    v = .{128};
    const fr2 = Frame{ .width = 2, .height = 2, .y = &y, .u = &u, .v = &v, .poc = 0, .full_range = true, .matrix_coefficients = 1 };
    try frameToRgb(fr2, &out);
    try testing.expectEqualSlices(u8, &.{ 200, 200, 200 }, out[0..3]);
    try testing.expectError(error.InvalidData, fr.toRgb(out[0..5]));
}
