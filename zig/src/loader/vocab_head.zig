// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Vocab-weighted variable-bitwidth LM head layout, partitioner, serializer,
//! TP slicer, and 16-bit hi+lo reference evaluator for HIX2-KIR.
//!
//! Layout (`HIX2VHB1` binary container, all payload sections 64-byte aligned):
//!   - Header (`VocabBlobHeader`, 64 bytes)
//!   - Class table (`VocabClassHeader[n_classes]`, 48 bytes each, widest bpw first)
//!   - Global row map (`row_ids[total_padded]`: global `vocab_id` or `ROW_SENTINEL`)
//!   - Per-class contiguous sections:
//!       * `codes`: non-SoA HI2v6 tiles `[n_rt_c, n_kt, n_words] u32`
//!       * `scales`: per-row FP32 scales `[n_rows_padded] f32`
//!       * optional `blk_scale`: per-block FP16 scales `[n_rows_padded, k_cols / blk_k] u16`
//!
//! Within every class, valid `vocab_id`s are strictly ascending, making TP
//! rank-sharding exact on 16-row tile boundaries while marking out-of-rank
//! boundary rows with `ROW_SENTINEL`.

const std = @import("std");
const hi2_v6 = @import("hi2_v6");

pub const MAGIC: [8]u8 = "HIX2VHB1".*;
pub const VERSION: u32 = 1;
pub const MAX_CLASSES: usize = 8;
pub const STAGE_MAX_M: u32 = 32;
pub const PASS_MAX_M: u32 = 64;
pub const ROW_SENTINEL: u32 = 0xFFFF_FFFF;
pub const K_BLOCK: u32 = 128;
pub const Q16_MAX: f64 = 16256.0; // 127 * 128: exact two-byte hi+lo split without overflow

pub const FLAG_ROT_IN: u32 = 1 << 0;
pub const FLAG_HAS_BLK_SCALE: u32 = 1 << 1;

pub const VocabBlobHeader = extern struct {
    magic: [8]u8,
    version: u32,
    flags: u32,
    vocab_total: u32,
    k_cols: u32,
    rot_in: u16,
    rot_out: u16,
    col_seed: u32,
    row_seed: u32,
    n_classes: u32,
    total_padded: u32,
    row_ids_off: u64,
    _reserved: [8]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0 },
};

pub const VocabClassHeader = extern struct {
    code_id: u32,
    n_rows_valid: u32,
    n_rows_padded: u32,
    n_words: u32,
    blk_k: u32,
    stage_off: u32,
    codes_off: u64,
    scales_off: u64,
    blk_scale_off: u64,
};

comptime {
    if (@sizeOf(VocabBlobHeader) != 64) @compileError("VocabBlobHeader must be 64 bytes");
    if (@sizeOf(VocabClassHeader) != 48) @compileError("VocabClassHeader must be 48 bytes");
}

pub const VocabBucketSpec = struct {
    code_id: u8,
    fraction_milli: u16, // shares out of 1000 across all buckets; last bucket absorbs remainder
};

/// Default frequency-bucketed schedule:
///   4.0% @ plain8 (8.00 bpw) — top ~10K most frequent tokens
///  10.0% @ plain6 (6.00 bpw) — next ~25K mid-high frequency tokens
///  32.0% @ u24_tri_f2_k4_d2 (4.00 bpw) — mid-frequency tail
///  54.0% @ u24_tri_f1_k3_d3 (3.00 bpw) — rare/long-tail tokens
/// Weighted mean ~ 3.82 bpw (~52% smaller than uniform plain8, >280 MB saved on 248320x2560).
pub fn defaultVocabBuckets() [4]VocabBucketSpec {
    return .{
        .{ .code_id = hi2_v6.PLAIN8_CODE_ID, .fraction_milli = 40 },
        .{ .code_id = hi2_v6.PLAIN6_CODE_ID, .fraction_milli = 100 },
        .{ .code_id = 9, .fraction_milli = 320 },
        .{ .code_id = 6, .fraction_milli = 540 },
    };
}

/// Pure uniform-quantizer-compatible bucket schedule (using plain8/plain7/plain6 codecs)
/// for direct host encoding without trellis Viterbi search.
pub fn defaultPlainVocabBuckets() [3]VocabBucketSpec {
    return .{
        .{ .code_id = hi2_v6.PLAIN8_CODE_ID, .fraction_milli = 50 },
        .{ .code_id = hi2_v6.PLAIN7_CODE_ID, .fraction_milli = 200 },
        .{ .code_id = hi2_v6.PLAIN6_CODE_ID, .fraction_milli = 750 },
    };
}

pub const PartitionClass = struct {
    code_id: u8,
    stage_off: u32,
    n_rows_valid: u32,
    n_rows_padded: u32,
};

pub const VocabPartition = struct {
    allocator: std.mem.Allocator,
    vocab_total: u32,
    total_padded: u32,
    classes: []PartitionClass,
    row_ids: []u32,        // [total_padded] -> global vocab_id or ROW_SENTINEL
    vocab_to_stage: []u32, // [vocab_total] -> packed row index in 0..total_padded-1
    row_to_class: []u8,    // [vocab_total] -> class index in 0..classes.len-1

    pub fn deinit(self: *VocabPartition) void {
        self.allocator.free(self.classes);
        self.allocator.free(self.row_ids);
        self.allocator.free(self.vocab_to_stage);
        self.allocator.free(self.row_to_class);
    }
};

fn alignUp(v: usize, a: usize) usize {
    return (v + a - 1) & ~(a - 1);
}

fn f32ToF16Bits(v: f32) u16 {
    const h: f16 = @floatCast(v);
    return @bitCast(h);
}

const ScoreItem = struct {
    id: u32,
    score: f32,
};

fn scoreItemDesc(_: void, a: ScoreItem, b: ScoreItem) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.id < b.id;
}

/// Partitions `0..vocab_total-1` by descending importance/frequency `scores` into
/// bucket specifications (ordered widest `bpw` -> narrowest), then sorts `vocab_id`
/// ascending within each bucket and pads each bucket to a multiple of 16 rows.
pub fn partitionVocabByFrequency(
    allocator: std.mem.Allocator,
    vocab_total: u32,
    scores: []const f32,
    buckets_in: []const VocabBucketSpec,
) !VocabPartition {
    if (vocab_total == 0 or scores.len != vocab_total) return error.InvalidVocabPartition;
    if (buckets_in.len == 0 or buckets_in.len > MAX_CLASSES) return error.InvalidVocabPartition;

    var total_milli: u32 = 0;
    for (buckets_in) |b| {
        _ = try hi2_v6.codeSpec(b.code_id);
        total_milli += b.fraction_milli;
    }
    if (total_milli == 0) return error.InvalidVocabPartition;

    // Normalize bucket specifications sorted widest bpw first, merging duplicates.
    var sorted_specs: [MAX_CLASSES]VocabBucketSpec = undefined;
    @memcpy(sorted_specs[0..buckets_in.len], buckets_in);
    const spec_slice = sorted_specs[0..buckets_in.len];
    std.mem.sort(VocabBucketSpec, spec_slice, {}, struct {
        fn cmp(_: void, a: VocabBucketSpec, b: VocabBucketSpec) bool {
            const sa = hi2_v6.CODES_V6[a.code_id];
            const sb = hi2_v6.CODES_V6[b.code_id];
            if (sa.bpw_x100 != sb.bpw_x100) return sa.bpw_x100 > sb.bpw_x100;
            return a.code_id < b.code_id;
        }
    }.cmp);

    const items = try allocator.alloc(ScoreItem, vocab_total);
    defer allocator.free(items);
    for (0..vocab_total) |i| {
        const sc = scores[i];
        items[i] = .{ .id = @intCast(i), .score = if (std.math.isNan(sc)) -std.math.inf(f32) else sc };
    }
    std.mem.sort(ScoreItem, items, {}, scoreItemDesc);

    var counts: [MAX_CLASSES]u32 = @splat(0);
    var assigned: u32 = 0;
    var last_nonzero: usize = spec_slice.len - 1;
    for (spec_slice, 0..) |b, bi| {
        if (b.fraction_milli > 0) last_nonzero = bi;
    }
    for (spec_slice, 0..) |b, bi| {
        if (bi == last_nonzero) {
            counts[bi] = vocab_total - assigned;
            assigned = vocab_total;
            break;
        }
        const raw = (@as(u64, vocab_total) * b.fraction_milli + total_milli / 2) / total_milli;
        const c: u32 = @intCast(@min(raw, @as(u64, vocab_total - assigned)));
        counts[bi] = c;
        assigned += c;
    }

    var n_active: usize = 0;
    var total_padded: u32 = 0;
    for (spec_slice, 0..) |_, bi| {
        if (counts[bi] > 0) {
            n_active += 1;
            total_padded += @intCast(alignUp(counts[bi], hi2_v6.TILE_H_V6));
        }
    }

    const classes = try allocator.alloc(PartitionClass, n_active);
    errdefer allocator.free(classes);
    const row_ids = try allocator.alloc(u32, total_padded);
    errdefer allocator.free(row_ids);
    @memset(row_ids, ROW_SENTINEL);
    const vocab_to_stage = try allocator.alloc(u32, vocab_total);
    errdefer allocator.free(vocab_to_stage);
    const row_to_class = try allocator.alloc(u8, vocab_total);
    errdefer allocator.free(row_to_class);

    var item_cursor: usize = 0;
    var stage_cursor: u32 = 0;
    var ci: usize = 0;
    for (spec_slice, 0..) |b, bi| {
        const cnt = counts[bi];
        if (cnt == 0) continue;
        const padded: u32 = @intCast(alignUp(cnt, hi2_v6.TILE_H_V6));
        classes[ci] = .{
            .code_id = b.code_id,
            .stage_off = stage_cursor,
            .n_rows_valid = cnt,
            .n_rows_padded = padded,
        };
        const dst_ids = row_ids[stage_cursor .. stage_cursor + cnt];
        for (0..cnt) |j| {
            dst_ids[j] = items[item_cursor + j].id;
        }
        std.mem.sort(u32, dst_ids, {}, std.sort.asc(u32));
        for (dst_ids, 0..) |vid, j| {
            const st = stage_cursor + @as(u32, @intCast(j));
            vocab_to_stage[vid] = st;
            row_to_class[vid] = @intCast(ci);
        }
        item_cursor += cnt;
        stage_cursor += padded;
        ci += 1;
    }
    std.debug.assert(stage_cursor == total_padded);
    std.debug.assert(item_cursor == vocab_total);

    return .{
        .allocator = allocator,
        .vocab_total = vocab_total,
        .total_padded = total_padded,
        .classes = classes,
        .row_ids = row_ids,
        .vocab_to_stage = vocab_to_stage,
        .row_to_class = row_to_class,
    };
}

pub const ClassBuildInput = struct {
    code_id: u8,
    n_rows_valid: u32,
    n_rows_padded: u32,
    blk_k: u32 = 0,
    codes: []const u32,      // [n_rt * n_kt * n_words] non-SoA
    scales: []const f32,     // [n_rows_padded]
    blk_scale: ?[]const u16 = null, // [n_rows_padded * (k_cols / blk_k)]
};

pub const VocabBlobBuildInput = struct {
    vocab_total: u32,
    k_cols: u32,
    rot_in: u16 = K_BLOCK,
    rot_out: u16 = 0,
    col_seed: u32 = hi2_v6.SEED_COL,
    row_seed: u32 = hi2_v6.SEED_ROW_V6,
    row_ids: []const u32,    // [total_padded]
    classes: []const ClassBuildInput,
};

pub fn buildVocabHeadBlob(
    allocator: std.mem.Allocator,
    in: VocabBlobBuildInput,
) ![]align(64) u8 {
    if (in.vocab_total == 0 or in.k_cols == 0 or (in.k_cols % K_BLOCK) != 0) {
        return error.InvalidVocabHeadShape;
    }
    if (in.rot_in != 0 and in.rot_in != K_BLOCK) return error.InvalidVocabHeadShape;
    if (in.classes.len == 0 or in.classes.len > MAX_CLASSES) return error.InvalidVocabHeadShape;

    const n_kt: usize = in.k_cols / hi2_v6.TILE_W_V6;
    var total_padded: u32 = 0;
    var has_blk_scale = false;
    for (in.classes) |cl| {
        const spec = try hi2_v6.codeSpec(cl.code_id);
        if (cl.n_rows_padded == 0 or (cl.n_rows_padded % hi2_v6.TILE_H_V6) != 0) return error.InvalidVocabHeadShape;
        if (cl.n_rows_valid > cl.n_rows_padded) return error.InvalidVocabHeadShape;
        const n_rt: usize = cl.n_rows_padded / hi2_v6.TILE_H_V6;
        if (cl.codes.len != n_rt * n_kt * spec.n_words) return error.LengthMismatch;
        if (cl.scales.len != cl.n_rows_padded) return error.LengthMismatch;
        if (cl.blk_k > 0) {
            if ((cl.blk_k % K_BLOCK) != 0 or (in.k_cols % cl.blk_k) != 0) return error.InvalidVocabHeadShape;
            const bs = cl.blk_scale orelse return error.InvalidVocabHeadShape;
            if (bs.len != @as(usize, cl.n_rows_padded) * (in.k_cols / cl.blk_k)) return error.LengthMismatch;
            has_blk_scale = true;
        } else if (cl.blk_scale != null) {
            return error.InvalidVocabHeadShape;
        }
        total_padded += cl.n_rows_padded;
    }
    if (in.row_ids.len != total_padded) return error.LengthMismatch;

    const hdr_bytes = @sizeOf(VocabBlobHeader);
    const tbl_bytes = in.classes.len * @sizeOf(VocabClassHeader);
    const row_ids_off = alignUp(hdr_bytes + tbl_bytes, 64);
    var cursor = alignUp(row_ids_off + @as(usize, total_padded) * @sizeOf(u32), 64);

    var class_hdrs: [MAX_CLASSES]VocabClassHeader = undefined;
    var stage_cursor: u32 = 0;
    for (in.classes, 0..) |cl, ci| {
        const spec = try hi2_v6.codeSpec(cl.code_id);
        const codes_off = cursor;
        cursor = alignUp(cursor + cl.codes.len * @sizeOf(u32), 64);
        const scales_off = cursor;
        cursor = alignUp(cursor + cl.scales.len * @sizeOf(f32), 64);
        var blk_off: usize = 0;
        if (cl.blk_scale) |bs| {
            blk_off = cursor;
            cursor = alignUp(cursor + bs.len * @sizeOf(u16), 64);
        }
        class_hdrs[ci] = .{
            .code_id = cl.code_id,
            .n_rows_valid = cl.n_rows_valid,
            .n_rows_padded = cl.n_rows_padded,
            .n_words = spec.n_words,
            .blk_k = cl.blk_k,
            .stage_off = stage_cursor,
            .codes_off = @intCast(codes_off),
            .scales_off = @intCast(scales_off),
            .blk_scale_off = @intCast(blk_off),
        };
        stage_cursor += cl.n_rows_padded;
    }

    const buf = try allocator.alignedAlloc(u8, .@"64", cursor);
    @memset(buf, 0);

    var flags: u32 = 0;
    if (in.rot_in != 0) flags |= FLAG_ROT_IN;
    if (has_blk_scale) flags |= FLAG_HAS_BLK_SCALE;

    const hdr: *VocabBlobHeader = @ptrCast(@alignCast(buf.ptr));
    hdr.* = .{
        .magic = MAGIC,
        .version = VERSION,
        .flags = flags,
        .vocab_total = in.vocab_total,
        .k_cols = in.k_cols,
        .rot_in = in.rot_in,
        .rot_out = in.rot_out,
        .col_seed = in.col_seed,
        .row_seed = in.row_seed,
        .n_classes = @intCast(in.classes.len),
        .total_padded = total_padded,
        .row_ids_off = @intCast(row_ids_off),
    };

    const dst_tbl: [*]VocabClassHeader = @ptrCast(@alignCast(buf.ptr + hdr_bytes));
    @memcpy(dst_tbl[0..in.classes.len], class_hdrs[0..in.classes.len]);

    const dst_ids: [*]u32 = @ptrCast(@alignCast(buf.ptr + row_ids_off));
    @memcpy(dst_ids[0..total_padded], in.row_ids);

    for (in.classes, 0..) |cl, ci| {
        const ch = class_hdrs[ci];
        const dst_c: [*]u32 = @ptrCast(@alignCast(buf.ptr + ch.codes_off));
        @memcpy(dst_c[0..cl.codes.len], cl.codes);
        const dst_s: [*]f32 = @ptrCast(@alignCast(buf.ptr + ch.scales_off));
        @memcpy(dst_s[0..cl.scales.len], cl.scales);
        if (cl.blk_scale) |bs| {
            const dst_b: [*]u16 = @ptrCast(@alignCast(buf.ptr + ch.blk_scale_off));
            @memcpy(dst_b[0..bs.len], bs);
        }
    }

    return buf;
}

pub const ParsedVocabBlob = struct {
    header: *const VocabBlobHeader,
    classes: []const VocabClassHeader,
    row_ids: []const u32,
    raw: []const u8,

    pub fn classCodes(self: ParsedVocabBlob, ci: usize) []const u32 {
        const ch = self.classes[ci];
        const n_rt: usize = ch.n_rows_padded / hi2_v6.TILE_H_V6;
        const n_kt: usize = self.header.k_cols / hi2_v6.TILE_W_V6;
        const len = n_rt * n_kt * ch.n_words;
        const p: [*]const u32 = @ptrCast(@alignCast(self.raw.ptr + ch.codes_off));
        return p[0..len];
    }

    pub fn classScales(self: ParsedVocabBlob, ci: usize) []const f32 {
        const ch = self.classes[ci];
        const p: [*]const f32 = @ptrCast(@alignCast(self.raw.ptr + ch.scales_off));
        return p[0..ch.n_rows_padded];
    }

    pub fn classBlkScales(self: ParsedVocabBlob, ci: usize) ?[]const u16 {
        const ch = self.classes[ci];
        if (ch.blk_k == 0 or ch.blk_scale_off == 0) return null;
        const len = @as(usize, ch.n_rows_padded) * (self.header.k_cols / ch.blk_k);
        const p: [*]const u16 = @ptrCast(@alignCast(self.raw.ptr + ch.blk_scale_off));
        return p[0..len];
    }
};

pub fn parseVocabHeadHeader(blob: []const u8) !ParsedVocabBlob {
    if (blob.len < @sizeOf(VocabBlobHeader)) return error.InvalidVocabBlob;
    if (!std.mem.eql(u8, blob[0..8], &MAGIC)) return error.InvalidVocabBlob;
    const hdr: *const VocabBlobHeader = @ptrCast(@alignCast(blob.ptr));
    if (hdr.version != VERSION) return error.UnsupportedVocabBlobVersion;
    if (hdr.n_classes == 0 or hdr.n_classes > MAX_CLASSES) return error.InvalidVocabBlob;
    if (hdr.k_cols == 0 or (hdr.k_cols % K_BLOCK) != 0) return error.InvalidVocabBlob;

    const tbl_end = @sizeOf(VocabBlobHeader) + @as(usize, hdr.n_classes) * @sizeOf(VocabClassHeader);
    if (tbl_end > blob.len) return error.InvalidVocabBlob;
    if (hdr.row_ids_off < tbl_end or hdr.row_ids_off + @as(usize, hdr.total_padded) * 4 > blob.len) {
        return error.InvalidVocabBlob;
    }

    const classes_ptr: [*]const VocabClassHeader = @ptrCast(@alignCast(blob.ptr + @sizeOf(VocabBlobHeader)));
    const classes = classes_ptr[0..hdr.n_classes];
    const ids_ptr: [*]const u32 = @ptrCast(@alignCast(blob.ptr + hdr.row_ids_off));
    const row_ids = ids_ptr[0..hdr.total_padded];

    const n_kt: usize = hdr.k_cols / hi2_v6.TILE_W_V6;
    var expected_stage: u32 = 0;
    for (classes) |ch| {
        const spec = try hi2_v6.codeSpec(@intCast(ch.code_id));
        if (ch.n_words != spec.n_words or ch.stage_off != expected_stage) return error.InvalidVocabBlob;
        if (ch.n_rows_padded == 0 or (ch.n_rows_padded % hi2_v6.TILE_H_V6) != 0) return error.InvalidVocabBlob;
        const n_rt: usize = ch.n_rows_padded / hi2_v6.TILE_H_V6;
        const codes_end = ch.codes_off + n_rt * n_kt * ch.n_words * 4;
        const scales_end = ch.scales_off + @as(usize, ch.n_rows_padded) * 4;
        if (codes_end > blob.len or scales_end > blob.len) return error.InvalidVocabBlob;
        if (ch.blk_k > 0) {
            if ((ch.blk_k % K_BLOCK) != 0 or (hdr.k_cols % ch.blk_k) != 0 or ch.blk_scale_off == 0) {
                return error.InvalidVocabBlob;
            }
            const bs_end = ch.blk_scale_off + @as(usize, ch.n_rows_padded) * (hdr.k_cols / ch.blk_k) * 2;
            if (bs_end > blob.len) return error.InvalidVocabBlob;
        }
        expected_stage += ch.n_rows_padded;
    }
    if (expected_stage != hdr.total_padded) return error.InvalidVocabBlob;

    return .{
        .header = hdr,
        .classes = classes,
        .row_ids = row_ids,
        .raw = blob,
    };
}

pub const ShardedVocabRank = struct {
    allocator: std.mem.Allocator,
    blob: []align(64) u8,      // local HIX2VHB1 blob (vocab_total = row_count, local row_ids in 0..row_count-1)
    vrow_to_stage: []u32,     // [row_count] -> packed row in local blob
    row_lo: u32,
    row_count: u32,

    pub fn deinit(self: *ShardedVocabRank) void {
        self.allocator.free(self.blob);
        self.allocator.free(self.vrow_to_stage);
    }
};

/// Slices a global `HIX2VHB1` blob to a rank's vocab range `[row_lo, row_lo + row_count)` on
/// 16-row tile boundaries so multi-row trellis/plain tiles never need cross-tile re-encoding.
/// Rows inside boundary tiles that belong to other ranks are marked `ROW_SENTINEL`.
pub fn sliceVocabHeadBlobRowRange(
    allocator: std.mem.Allocator,
    src_blob: []const u8,
    row_lo: u32,
    row_count: u32,
) !ShardedVocabRank {
    const parsed = try parseVocabHeadHeader(src_blob);
    const hdr = parsed.header;
    if (row_count == 0 or @as(u64, row_lo) + row_count > hdr.vocab_total) {
        return error.InvalidVocabRowRange;
    }
    const row_hi: u32 = row_lo + row_count;
    const n_kt: usize = hdr.k_cols / hi2_v6.TILE_W_V6;

    var local_classes = try allocator.alloc(ClassBuildInput, parsed.classes.len);
    defer allocator.free(local_classes);
    var owned_codes = try allocator.alloc([]u32, parsed.classes.len);
    defer {
        for (owned_codes) |s| if (s.len > 0) allocator.free(s);
        allocator.free(owned_codes);
    }
    var owned_scales = try allocator.alloc([]f32, parsed.classes.len);
    defer {
        for (owned_scales) |s| if (s.len > 0) allocator.free(s);
        allocator.free(owned_scales);
    }
    var owned_blk = try allocator.alloc(?[]u16, parsed.classes.len);
    defer {
        for (owned_blk) |s| if (s) |b| allocator.free(b);
        allocator.free(owned_blk);
    }
    @memset(owned_codes, &.{});
    @memset(owned_scales, &.{});
    @memset(owned_blk, null);

    var n_active: usize = 0;
    var local_row_ids = std.ArrayList(u32).empty;
    defer local_row_ids.deinit(allocator);

    const vrow_to_stage = try allocator.alloc(u32, row_count);
    errdefer allocator.free(vrow_to_stage);
    @memset(vrow_to_stage, ROW_SENTINEL);

    var stage_cursor: u32 = 0;
    for (parsed.classes, 0..) |ch, ci| {
        const n_rt: usize = ch.n_rows_padded / hi2_v6.TILE_H_V6;
        var rt_lo: usize = n_rt;
        var rt_hi: usize = 0;
        var valid_in_class: u32 = 0;

        for (0..n_rt) |rt| {
            var hit = false;
            const base = ch.stage_off + @as(u32, @intCast(rt * hi2_v6.TILE_H_V6));
            for (0..hi2_v6.TILE_H_V6) |r| {
                const gid = parsed.row_ids[base + r];
                if (gid != ROW_SENTINEL and gid >= row_lo and gid < row_hi) {
                    hit = true;
                    valid_in_class += 1;
                }
            }
            if (hit) {
                if (rt < rt_lo) rt_lo = rt;
                if (rt + 1 > rt_hi) rt_hi = rt + 1;
            }
        }
        if (valid_in_class == 0) continue;

        const rt_cnt = rt_hi - rt_lo;
        const rows_padded: u32 = @intCast(rt_cnt * hi2_v6.TILE_H_V6);
        const tile_words = n_kt * ch.n_words;

        const src_codes = parsed.classCodes(ci);
        const dst_codes = try allocator.alloc(u32, rt_cnt * tile_words);
        @memcpy(dst_codes, src_codes[rt_lo * tile_words .. rt_hi * tile_words]);
        owned_codes[n_active] = dst_codes;

        const r_lo_off = rt_lo * hi2_v6.TILE_H_V6;
        const r_hi_off = rt_hi * hi2_v6.TILE_H_V6;
        const src_scales = parsed.classScales(ci);
        const dst_scales = try allocator.alloc(f32, rows_padded);
        @memcpy(dst_scales, src_scales[r_lo_off..r_hi_off]);
        owned_scales[n_active] = dst_scales;

        var dst_blk_opt: ?[]u16 = null;
        if (parsed.classBlkScales(ci)) |src_bs| {
            const n_blk = hdr.k_cols / ch.blk_k;
            const dst_bs = try allocator.alloc(u16, @as(usize, rows_padded) * n_blk);
            @memcpy(dst_bs, src_bs[r_lo_off * n_blk .. r_hi_off * n_blk]);
            dst_blk_opt = dst_bs;
            owned_blk[n_active] = dst_bs;
        }

        for (r_lo_off..r_hi_off) |r| {
            const gid = parsed.row_ids[ch.stage_off + r];
            if (gid != ROW_SENTINEL and gid >= row_lo and gid < row_hi) {
                const lvid = gid - row_lo;
                try local_row_ids.append(allocator, lvid);
                vrow_to_stage[lvid] = stage_cursor;
            } else {
                try local_row_ids.append(allocator, ROW_SENTINEL);
            }
            stage_cursor += 1;
        }

        local_classes[n_active] = .{
            .code_id = @intCast(ch.code_id),
            .n_rows_valid = valid_in_class,
            .n_rows_padded = rows_padded,
            .blk_k = ch.blk_k,
            .codes = dst_codes,
            .scales = dst_scales,
            .blk_scale = dst_blk_opt,
        };
        n_active += 1;
    }

    for (vrow_to_stage) |st| {
        if (st == ROW_SENTINEL) return error.IncompleteVocabRowCoverage;
    }

    const blob = try buildVocabHeadBlob(allocator, .{
        .vocab_total = row_count,
        .k_cols = hdr.k_cols,
        .rot_in = hdr.rot_in,
        .rot_out = hdr.rot_out,
        .col_seed = hdr.col_seed,
        .row_seed = hdr.row_seed,
        .row_ids = local_row_ids.items,
        .classes = local_classes[0..n_active],
    });

    return .{
        .allocator = allocator,
        .blob = blob,
        .vrow_to_stage = vrow_to_stage,
        .row_lo = row_lo,
        .row_count = row_count,
    };
}

/// Encodes a single `16x16` `i8` tile into non-SoA `u32` words for uniform `plain8`/`plain7`/`plain6`.
pub fn encodePlainTileV6(cid: u8, tile_i8: *const [hi2_v6.TILE_ELEMS_V6]i8, out_words: []u32) !void {
    const spec = try hi2_v6.codeSpec(cid);
    if (out_words.len != spec.n_words) return error.InvalidHi2V6TileWords;
    switch (spec.fam) {
        hi2_v6.FAM_PLAIN8 => {
            for (0..64) |w| {
                const p = tile_i8[w * 4 ..][0..4];
                out_words[w] = @as(u32, @as(u8, @bitCast(p[0]))) |
                    (@as(u32, @as(u8, @bitCast(p[1]))) << 8) |
                    (@as(u32, @as(u8, @bitCast(p[2]))) << 16) |
                    (@as(u32, @as(u8, @bitCast(p[3]))) << 24);
            }
        },
        hi2_v6.FAM_PLAIN6 => {
            for (0..16) |g| {
                var u: [4]u32 = undefined;
                for (0..4) |p| {
                    var word: u32 = 0;
                    for (0..4) |lane| {
                        const q = std.math.clamp(@as(i32, tile_i8[(g * 4 + p) * 4 + lane]), -31, 31);
                        const enc: u32 = @intCast(q + 32);
                        word |= (enc & 0x3F) << @intCast(8 * lane);
                    }
                    u[p] = word;
                }
                out_words[3 * g] = (u[0] & 0x3F3F3F3F) | ((u[1] & 0x03030303) << 6);
                out_words[3 * g + 1] = ((u[1] >> 2) & 0x0F0F0F0F) | ((u[2] & 0x0F0F0F0F) << 4);
                out_words[3 * g + 2] = ((u[2] >> 4) & 0x03030303) | ((u[3] & 0x3F3F3F3F) << 2);
            }
        },
        hi2_v6.FAM_PLAIN7 => {
            for (0..8) |g| {
                var u: [8]u32 = undefined;
                for (0..8) |p| {
                    var word: u32 = 0;
                    for (0..4) |lane| {
                        const q = std.math.clamp(@as(i32, tile_i8[(g * 8 + p) * 4 + lane]), -63, 63);
                        const enc: u32 = @intCast(q + 64);
                        word |= (enc & 0x7F) << @intCast(8 * lane);
                    }
                    u[p] = word;
                }
                out_words[7 * g + 0] = (u[0] & 0x7F7F7F7F) | ((u[1] & 0x01010101) << 7);
                out_words[7 * g + 1] = ((u[1] >> 1) & 0x3F3F3F3F) | ((u[2] & 0x03030303) << 6);
                out_words[7 * g + 2] = ((u[2] >> 2) & 0x1F1F1F1F) | ((u[3] & 0x07070707) << 5);
                out_words[7 * g + 3] = ((u[3] >> 3) & 0x0F0F0F0F) | ((u[4] & 0x0F0F0F0F) << 4);
                out_words[7 * g + 4] = ((u[4] >> 4) & 0x07070707) | ((u[5] & 0x1F1F1F1F) << 3);
                out_words[7 * g + 5] = ((u[5] >> 5) & 0x03030303) | ((u[6] & 0x3F3F3F3F) << 2);
                out_words[7 * g + 6] = ((u[6] >> 6) & 0x01010101) | ((u[7] & 0x7F7F7F7F) << 1);
            }
        },
        else => return error.UnsupportedPlainEncodeCodec,
    }
}

fn codecMaxAbsI8(cid: u8) !f64 {
    const spec = try hi2_v6.codeSpec(cid);
    return switch (spec.fam) {
        hi2_v6.FAM_PLAIN8 => 127.0,
        hi2_v6.FAM_PLAIN7 => 63.0,
        hi2_v6.FAM_PLAIN6 => 31.0,
        else => return error.UnsupportedPlainEncodeCodec,
    };
}

/// Quantizes a dense `[vocab_total, k_cols]` row-major `f32` matrix according to a
/// frequency `VocabPartition` into a ready-to-serve `HIX2VHB1` blob (`plain8`/`plain7`/`plain6`).
pub fn quantizePlainVocabHeadF32(
    allocator: std.mem.Allocator,
    weights: []const f32,
    vocab_total: u32,
    k_cols: u32,
    partition: VocabPartition,
    rot_in: u16,
    blk_k: u32,
) ![]align(64) u8 {
    if (weights.len != @as(usize, vocab_total) * k_cols) return error.LengthMismatch;
    if ((k_cols % K_BLOCK) != 0) return error.InvalidVocabHeadShape;
    if (rot_in != 0 and rot_in != K_BLOCK) return error.InvalidVocabHeadShape;
    if (blk_k > 0 and ((blk_k % K_BLOCK) != 0 or (k_cols % blk_k) != 0)) return error.InvalidVocabHeadShape;

    const n_kt: usize = k_cols / hi2_v6.TILE_W_V6;
    const n_blk: usize = if (blk_k > 0) k_cols / blk_k else 0;

    var class_inputs = try allocator.alloc(ClassBuildInput, partition.classes.len);
    defer allocator.free(class_inputs);
    var owned_codes = try allocator.alloc([]u32, partition.classes.len);
    defer {
        for (owned_codes) |s| allocator.free(s);
        allocator.free(owned_codes);
    }
    var owned_scales = try allocator.alloc([]f32, partition.classes.len);
    defer {
        for (owned_scales) |s| allocator.free(s);
        allocator.free(owned_scales);
    }
    var owned_blk = try allocator.alloc(?[]u16, partition.classes.len);
    defer {
        for (owned_blk) |s| if (s) |b| allocator.free(b);
        allocator.free(owned_blk);
    }

    const row_buf = try allocator.alloc(f64, k_cols);
    defer allocator.free(row_buf);

    for (partition.classes, 0..) |pc, ci| {
        const spec = try hi2_v6.codeSpec(pc.code_id);
        const q_cap = try codecMaxAbsI8(pc.code_id);
        const n_rt: usize = pc.n_rows_padded / hi2_v6.TILE_H_V6;

        const codes = try allocator.alloc(u32, n_rt * n_kt * spec.n_words);
        @memset(codes, 0);
        owned_codes[ci] = codes;

        const scales = try allocator.alloc(f32, pc.n_rows_padded);
        @memset(scales, 1.0);
        owned_scales[ci] = scales;

        var blk_scales_opt: ?[]u16 = null;
        if (blk_k > 0) {
            const bs = try allocator.alloc(u16, @as(usize, pc.n_rows_padded) * n_blk);
            @memset(bs, f32ToF16Bits(1.0));
            blk_scales_opt = bs;
        }
        owned_blk[ci] = blk_scales_opt;

        const row_q = try allocator.alloc(i8, @as(usize, pc.n_rows_padded) * k_cols);
        defer allocator.free(row_q);
        @memset(row_q, 0);

        for (0..pc.n_rows_valid) |r| {
            const vid = partition.row_ids[pc.stage_off + r];
            const src_row = weights[@as(usize, vid) * k_cols ..][0..k_cols];
            for (0..k_cols) |k| {
                const sgn = if (rot_in != 0) hi2_v6.pwSgnF64(@intCast(k), hi2_v6.SEED_COL) else 1.0;
                row_buf[k] = @as(f64, src_row[k]) * sgn;
            }
            if (rot_in != 0) {
                hi2_v6.fwhtTileInplaceF64(row_buf, rot_in);
            }

            if (blk_scales_opt) |bs| {
                var row_rms: f64 = 0.0;
                var b_scales: [64]f64 = undefined;
                for (0..n_blk) |b| {
                    var amax: f64 = 0.0;
                    for (0..blk_k) |kk| {
                        amax = @max(amax, @abs(row_buf[b * blk_k + kk]));
                    }
                    b_scales[b] = if (amax > 0.0) amax / q_cap else 1.0;
                    row_rms += b_scales[b];
                }
                const mean_s: f64 = if (row_rms > 0.0) row_rms / @as(f64, @floatFromInt(n_blk)) else 1.0;
                scales[r] = @floatCast(mean_s);
                for (0..n_blk) |b| {
                    const rel = @max(b_scales[b] / mean_s, 1e-4);
                    const rel16_bits = f32ToF16Bits(@floatCast(rel));
                    bs[r * n_blk + b] = rel16_bits;
                    const eff_s = mean_s * hi2_v6.f16BitsToF64(rel16_bits);
                    const inv_s = if (eff_s > 0.0) 1.0 / eff_s else 0.0;
                    for (0..blk_k) |kk| {
                        const qv = @round(row_buf[b * blk_k + kk] * inv_s);
                        row_q[r * k_cols + b * blk_k + kk] = @intFromFloat(std.math.clamp(qv, -q_cap, q_cap));
                    }
                }
            } else {
                var amax: f64 = 0.0;
                for (row_buf) |v| amax = @max(amax, @abs(v));
                const s: f64 = if (amax > 0.0) amax / q_cap else 1.0;
                scales[r] = @floatCast(s);
                const inv_s = if (amax > 0.0) 1.0 / s else 0.0;
                for (0..k_cols) |k| {
                    const qv = @round(row_buf[k] * inv_s);
                    row_q[r * k_cols + k] = @intFromFloat(std.math.clamp(qv, -q_cap, q_cap));
                }
            }
        }

        for (0..n_rt) |rt| {
            for (0..n_kt) |kt| {
                var tile_i8: [hi2_v6.TILE_ELEMS_V6]i8 = undefined;
                for (0..hi2_v6.TILE_H_V6) |tr| {
                    const gr = rt * hi2_v6.TILE_H_V6 + tr;
                    @memcpy(
                        tile_i8[tr * hi2_v6.TILE_W_V6 ..][0..hi2_v6.TILE_W_V6],
                        row_q[gr * k_cols + kt * hi2_v6.TILE_W_V6 ..][0..hi2_v6.TILE_W_V6],
                    );
                }
                const w_off = (rt * n_kt + kt) * spec.n_words;
                try encodePlainTileV6(pc.code_id, &tile_i8, codes[w_off..][0..spec.n_words]);
            }
        }

        class_inputs[ci] = .{
            .code_id = pc.code_id,
            .n_rows_valid = pc.n_rows_valid,
            .n_rows_padded = pc.n_rows_padded,
            .blk_k = blk_k,
            .codes = codes,
            .scales = scales,
            .blk_scale = blk_scales_opt,
        };
    }

    return try buildVocabHeadBlob(allocator, .{
        .vocab_total = vocab_total,
        .k_cols = k_cols,
        .rot_in = rot_in,
        .rot_out = 0,
        .col_seed = hi2_v6.SEED_COL,
        .row_seed = hi2_v6.SEED_ROW_V6,
        .row_ids = partition.row_ids,
        .classes = class_inputs,
    });
}

/// Converts a mixed or uniform `HI2v6` tensor matrix (plus `row_ids`) into a
/// frequency-bucketed `HIX2VHB1` blob. Rows are grouped into class runs by each
/// 16-row tile's `code_id` (requires uniform `code_id` across K per 16-row tile,
/// matching vocab-bucket quantization output), ordered widest `bpw` first and
/// ascending `vocab_id` inside each class.
pub fn packVocabHeadFromHi2V6(
    allocator: std.mem.Allocator,
    r_total: u32,
    k_cols: u32,
    codes: []const u32,
    tile_off_opt: ?[]const u32,
    tile_code_id: []const u8,
    row_scale: []const f32,
    blk_scale_opt: ?[]const u16,
    blk_k: u32,
    row_ids_in: []const u32,
    rot_in: u16,
) ![]align(64) u8 {
    return packVocabHeadFromHi2V6WithSeeds(
        allocator,
        r_total,
        k_cols,
        codes,
        tile_off_opt,
        tile_code_id,
        row_scale,
        blk_scale_opt,
        blk_k,
        row_ids_in,
        rot_in,
        hi2_v6.SEED_COL,
        hi2_v6.SEED_ROW_V6,
    );
}

pub fn packVocabHeadFromHi2V6WithSeeds(
    allocator: std.mem.Allocator,
    r_total: u32,
    k_cols: u32,
    codes: []const u32,
    tile_off_opt: ?[]const u32,
    tile_code_id: []const u8,
    row_scale: []const f32,
    blk_scale_opt: ?[]const u16,
    blk_k: u32,
    row_ids_in: []const u32,
    rot_in: u16,
    col_seed: u32,
    row_seed: u32,
) ![]align(64) u8 {
    if (r_total == 0 or (r_total % hi2_v6.TILE_H_V6) != 0) return error.InvalidVocabHeadShape;
    if (k_cols == 0 or (k_cols % K_BLOCK) != 0) return error.InvalidVocabHeadShape;
    if (row_scale.len != r_total or row_ids_in.len != r_total) return error.LengthMismatch;

    const n_rt: usize = r_total / hi2_v6.TILE_H_V6;
    const n_kt: usize = k_cols / hi2_v6.TILE_W_V6;
    const total_tiles = n_rt * n_kt;
    if (tile_code_id.len != total_tiles) return error.LengthMismatch;

    const TileGroup = struct {
        rt: usize,
        cid: u8,
        min_vid: u32,
    };
    const groups = try allocator.alloc(TileGroup, n_rt);
    defer allocator.free(groups);

    var n_vocab_valid: u32 = 0;
    for (0..n_rt) |rt| {
        const cid = tile_code_id[rt * n_kt];
        _ = try hi2_v6.codeSpec(cid);
        for (1..n_kt) |kt| {
            if (tile_code_id[rt * n_kt + kt] != cid) return error.NonUniformVocabRowTileCodec;
        }
        var min_vid: u32 = ROW_SENTINEL;
        for (0..hi2_v6.TILE_H_V6) |r| {
            const vid = row_ids_in[rt * hi2_v6.TILE_H_V6 + r];
            if (vid != ROW_SENTINEL) {
                n_vocab_valid += 1;
                if (vid < min_vid) min_vid = vid;
            }
        }
        groups[rt] = .{ .rt = rt, .cid = cid, .min_vid = min_vid };
    }
    if (n_vocab_valid == 0) return error.InvalidVocabHeadShape;

    std.mem.sort(TileGroup, groups, {}, struct {
        fn cmp(_: void, a: TileGroup, b: TileGroup) bool {
            const sa = hi2_v6.CODES_V6[a.cid];
            const sb = hi2_v6.CODES_V6[b.cid];
            if (sa.bpw_x100 != sb.bpw_x100) return sa.bpw_x100 > sb.bpw_x100;
            if (a.cid != b.cid) return a.cid < b.cid;
            if (a.min_vid != b.min_vid) return a.min_vid < b.min_vid;
            return a.rt < b.rt;
        }
    }.cmp);

    // Count distinct classes.
    var n_classes: usize = 0;
    var prev_cid: ?u8 = null;
    for (groups) |g| {
        if (prev_cid == null or prev_cid.? != g.cid) {
            n_classes += 1;
            prev_cid = g.cid;
        }
    }
    if (n_classes > MAX_CLASSES) return error.TooManyVocabClasses;

    var class_inputs = try allocator.alloc(ClassBuildInput, n_classes);
    defer allocator.free(class_inputs);
    var owned_codes = try allocator.alloc([]u32, n_classes);
    defer {
        for (owned_codes) |s| allocator.free(s);
        allocator.free(owned_codes);
    }
    var owned_scales = try allocator.alloc([]f32, n_classes);
    defer {
        for (owned_scales) |s| allocator.free(s);
        allocator.free(owned_scales);
    }
    var owned_blk = try allocator.alloc(?[]u16, n_classes);
    defer {
        for (owned_blk) |s| if (s) |b| allocator.free(b);
        allocator.free(owned_blk);
    }

    const row_ids_out = try allocator.alloc(u32, r_total);
    defer allocator.free(row_ids_out);

    const n_blk: usize = if (blk_k > 0) k_cols / blk_k else 0;
    var g_idx: usize = 0;
    var ci: usize = 0;
    var out_row_cursor: usize = 0;

    while (g_idx < n_rt) {
        const cid = groups[g_idx].cid;
        const spec = try hi2_v6.codeSpec(cid);
        var end = g_idx + 1;
        while (end < n_rt and groups[end].cid == cid) : (end += 1) {}

        const class_rt = end - g_idx;
        const rows_padded: u32 = @intCast(class_rt * hi2_v6.TILE_H_V6);
        const dst_codes = try allocator.alloc(u32, class_rt * n_kt * spec.n_words);
        owned_codes[ci] = dst_codes;
        const dst_scales = try allocator.alloc(f32, rows_padded);
        owned_scales[ci] = dst_scales;
        var dst_blk_opt: ?[]u16 = null;
        if (blk_scale_opt != null) {
            dst_blk_opt = try allocator.alloc(u16, @as(usize, rows_padded) * n_blk);
        }
        owned_blk[ci] = dst_blk_opt;

        var valid_rows: u32 = 0;
        for (0..class_rt) |local_rt| {
            const src_rt = groups[g_idx + local_rt].rt;
            for (0..n_kt) |kt| {
                const t_src = src_rt * n_kt + kt;
                const w_off: usize = if (tile_off_opt) |to| to[t_src] else t_src * spec.n_words;
                const dst_off = (local_rt * n_kt + kt) * spec.n_words;
                @memcpy(dst_codes[dst_off..][0..spec.n_words], codes[w_off..][0..spec.n_words]);
            }
            for (0..hi2_v6.TILE_H_V6) |r| {
                const src_row = src_rt * hi2_v6.TILE_H_V6 + r;
                const dst_row = local_rt * hi2_v6.TILE_H_V6 + r;
                const vid = row_ids_in[src_row];
                row_ids_out[out_row_cursor] = vid;
                out_row_cursor += 1;
                if (vid != ROW_SENTINEL) valid_rows += 1;
                dst_scales[dst_row] = row_scale[src_row];
                if (dst_blk_opt) |dbs| {
                    const sbs = blk_scale_opt.?;
                    @memcpy(dbs[dst_row * n_blk ..][0..n_blk], sbs[src_row * n_blk ..][0..n_blk]);
                }
            }
        }

        class_inputs[ci] = .{
            .code_id = cid,
            .n_rows_valid = valid_rows,
            .n_rows_padded = rows_padded,
            .blk_k = blk_k,
            .codes = dst_codes,
            .scales = dst_scales,
            .blk_scale = dst_blk_opt,
        };
        ci += 1;
        g_idx = end;
    }

    return try buildVocabHeadBlob(allocator, .{
        .vocab_total = n_vocab_valid,
        .k_cols = k_cols,
        .rot_in = rot_in,
        .rot_out = 0,
        .col_seed = col_seed,
        .row_seed = row_seed,
        .row_ids = row_ids_out,
        .classes = class_inputs,
    });
}

/// Exact host simulator mirroring the HIX2-KIR GPU kernel:
///   1) per-(token, 128-K) FWHT rotation (when `FLAG_ROT_IN`) + 16-bit `hi+lo` int8 split (`Q16_MAX = 16256.0`)
///   2) tile decode via `hi2_v6.decodeTileV6` -> `(w . x_hi)*128 + (w . x_lo)` per 128-K block
///   3) scatter into dense `[m_tokens, vocab_total] f64` logits (matching both stage+gather and direct scatter).
pub fn evalVocabHeadA16F64(
    allocator: std.mem.Allocator,
    blob: []const u8,
    x_in: []const f32, // [m_tokens, k_cols]
    m_tokens: usize,
    out_logits: []f64, // [m_tokens, vocab_total]
) !void {
    const parsed = try parseVocabHeadHeader(blob);
    const hdr = parsed.header;
    const k_cols: usize = hdr.k_cols;
    const vocab_total: usize = hdr.vocab_total;
    if (x_in.len != m_tokens * k_cols or out_logits.len != m_tokens * vocab_total) {
        return error.LengthMismatch;
    }

    const n_kb = k_cols / K_BLOCK;
    const n_kt = k_cols / hi2_v6.TILE_W_V6;
    const rot = (hdr.flags & FLAG_ROT_IN) != 0;

    const x_hi = try allocator.alloc(i8, m_tokens * k_cols);
    defer allocator.free(x_hi);
    const x_lo = try allocator.alloc(i8, m_tokens * k_cols);
    defer allocator.free(x_lo);
    const x_sc = try allocator.alloc(f64, m_tokens * n_kb);
    defer allocator.free(x_sc);

    var blk_f64: [K_BLOCK]f64 = undefined;
    for (0..m_tokens) |t| {
        for (0..n_kb) |kb| {
            const base = kb * K_BLOCK;
            for (0..K_BLOCK) |i| {
                const sgn = if (rot) hi2_v6.pwSgnF64(@intCast(base + i), hdr.col_seed) else 1.0;
                blk_f64[i] = @as(f64, x_in[t * k_cols + base + i]) * sgn;
            }
            if (rot) {
                hi2_v6.fwhtTileInplaceF64(&blk_f64, K_BLOCK);
            }
            var amax: f64 = 0.0;
            for (blk_f64) |v| amax = @max(amax, @abs(v));
            const sc: f64 = if (amax > 0.0) amax / Q16_MAX else 0.0;
            const inv_sc: f64 = if (amax > 0.0) Q16_MAX / amax else 0.0;
            x_sc[t * n_kb + kb] = sc;

            for (0..K_BLOCK) |i| {
                const q: i32 = @intFromFloat(std.math.clamp(@round(blk_f64[i] * inv_sc), -Q16_MAX, Q16_MAX));
                const hi: i32 = (q + 64) >> 7;
                const lo: i32 = q - (hi << 7);
                x_hi[t * k_cols + base + i] = @intCast(hi);
                x_lo[t * k_cols + base + i] = @intCast(lo);
            }
        }
    }

    @memset(out_logits, 0.0);
    var tile_i8: [hi2_v6.TILE_ELEMS_V6]i8 = undefined;

    for (parsed.classes, 0..) |ch, ci| {
        const codes = parsed.classCodes(ci);
        const scales = parsed.classScales(ci);
        const blk_scales = parsed.classBlkScales(ci);
        const n_rt: usize = ch.n_rows_padded / hi2_v6.TILE_H_V6;
        const n_blk: usize = if (ch.blk_k > 0) k_cols / ch.blk_k else 0;

        for (0..n_rt) |rt| {
            var acc = try allocator.alloc(f64, m_tokens * hi2_v6.TILE_H_V6);
            defer allocator.free(acc);
            @memset(acc, 0.0);

            for (0..n_kb) |kb| {
                var raw_hi: [16 * 64]i32 = undefined; // up to 64 tokens per pass check or dynamic? Wait: use alloc if m_tokens > 64.
                _ = &raw_hi;
                const raw = try allocator.alloc(i64, m_tokens * hi2_v6.TILE_H_V6);
                defer allocator.free(raw);
                @memset(raw, 0);

                for (0..8) |ks| {
                    const kt = kb * 8 + ks;
                    const t_off = (rt * n_kt + kt) * ch.n_words;
                    try hi2_v6.decodeTileV6(@intCast(ch.code_id), codes[t_off..][0..ch.n_words], null, null, false, &tile_i8);
                    for (0..hi2_v6.TILE_H_V6) |tr| {
                        for (0..m_tokens) |t| {
                            var s_hi: i64 = 0;
                            var s_lo: i64 = 0;
                            for (0..hi2_v6.TILE_W_V6) |c| {
                                const w: i64 = tile_i8[tr * hi2_v6.TILE_W_V6 + c];
                                const col = kt * hi2_v6.TILE_W_V6 + c;
                                s_hi += w * x_hi[t * k_cols + col];
                                s_lo += w * x_lo[t * k_cols + col];
                            }
                            raw[t * hi2_v6.TILE_H_V6 + tr] += (s_hi << 7) + s_lo;
                        }
                    }
                }

                for (0..hi2_v6.TILE_H_V6) |tr| {
                    const bs_f: f64 = if (blk_scales) |bs| blk_val: {
                        const row = rt * hi2_v6.TILE_H_V6 + tr;
                        const bi = (kb * K_BLOCK) / ch.blk_k;
                        break :blk_val hi2_v6.f16BitsToF64(bs[row * n_blk + bi]);
                    } else 1.0;
                    for (0..m_tokens) |t| {
                        const xs = x_sc[t * n_kb + kb];
                        acc[t * hi2_v6.TILE_H_V6 + tr] += @as(f64, @floatFromInt(raw[t * hi2_v6.TILE_H_V6 + tr])) * xs * bs_f;
                    }
                }
            }

            for (0..hi2_v6.TILE_H_V6) |tr| {
                const st = ch.stage_off + @as(u32, @intCast(rt * hi2_v6.TILE_H_V6 + tr));
                const vid = parsed.row_ids[st];
                if (vid == ROW_SENTINEL or vid >= vocab_total) continue;
                const rs: f64 = scales[rt * hi2_v6.TILE_H_V6 + tr];
                for (0..m_tokens) |t| {
                    out_logits[t * vocab_total + vid] = acc[t * hi2_v6.TILE_H_V6 + tr] * rs;
                }
            }
        }
    }
}

pub fn estimateDensePlain8Bytes(vocab_total: u32, k_cols: u32) u64 {
    const r_pad = alignUp(vocab_total, hi2_v6.TILE_H_V6);
    const n_rt = r_pad / hi2_v6.TILE_H_V6;
    const n_kt = @as(usize, k_cols) / hi2_v6.TILE_W_V6;
    return @intCast(n_rt * n_kt * 64 * 4 + r_pad * 4);
}

pub fn estimateVocabBlobVramBytes(blob: []const u8) !u64 {
    const parsed = try parseVocabHeadHeader(blob);
    var total: u64 = @as(u64, parsed.classes.len) * 64; // class descriptors
    total += @as(u64, parsed.header.total_padded) * 4; // row_map
    total += @as(u64, parsed.header.vocab_total) * 4; // vrow_to_stage
    for (parsed.classes, 0..) |_, ci| {
        total += parsed.classCodes(ci).len * 4;
        total += parsed.classScales(ci).len * 4;
        if (parsed.classBlkScales(ci)) |bs| total += bs.len * 2;
    }
    return total;
}

// ============================================================================
// Host Unit Tests
// ============================================================================

test "vocab_head frequency partition invariants & bijective inverse" {
    const alloc = std.testing.allocator;
    const vocab_total: u32 = 1003; // deliberately non-multiple of 16
    var scores: [vocab_total]f32 = undefined;
    for (0..vocab_total) |i| {
        // Non-monotonic frequency curve (peaks scattered across vocab ids)
        const v: f32 = @floatFromInt((i * 73 + 19) % vocab_total);
        scores[i] = v;
    }

    const buckets = defaultVocabBuckets();
    var part = try partitionVocabByFrequency(alloc, vocab_total, &scores, &buckets);
    defer part.deinit();

    // Check total valid rows and widest-first ordering.
    var sum_valid: u32 = 0;
    var prev_bpw: u16 = std.math.maxInt(u16);
    for (part.classes) |pc| {
        sum_valid += pc.n_rows_valid;
        try std.testing.expectEqual(@as(u32, 0), pc.n_rows_padded % 16);
        const spec = try hi2_v6.codeSpec(pc.code_id);
        try std.testing.expect(spec.bpw_x100 <= prev_bpw);
        prev_bpw = spec.bpw_x100;

        // Strictly ascending vocab_id inside each class, SENTINEL in padding tail.
        var prev_vid: i64 = -1;
        for (0..pc.n_rows_valid) |j| {
            const vid = part.row_ids[pc.stage_off + j];
            try std.testing.expect(vid < vocab_total);
            try std.testing.expect(@as(i64, vid) > prev_vid);
            prev_vid = vid;
            try std.testing.expectEqual(pc.stage_off + @as(u32, @intCast(j)), part.vocab_to_stage[vid]);
        }
        for (pc.n_rows_valid..pc.n_rows_padded) |j| {
            try std.testing.expectEqual(ROW_SENTINEL, part.row_ids[pc.stage_off + j]);
        }
    }
    try std.testing.expectEqual(vocab_total, sum_valid);

    // Every vocab_id mapped exactly once.
    const seen = try alloc.alloc(bool, vocab_total);
    defer alloc.free(seen);
    @memset(seen, false);
    for (part.vocab_to_stage, 0..) |st, vid| {
        try std.testing.expectEqual(@as(u32, @intCast(vid)), part.row_ids[st]);
        try std.testing.expect(!seen[vid]);
        seen[vid] = true;
    }
    for (seen) |ok| try std.testing.expect(ok);
}

test "vocab_head quantize + HIX2VHB1 roundtrip + 16-bit hi+lo logit parity (stage & scatter M)" {
    const alloc = std.testing.allocator;
    const vocab_total: u32 = 173; // mixed remainder tiles across classes
    const k_cols: u32 = 256;
    const m_tokens: usize = 36; // exercises > 32 scatter batch as well as <= 32 stage range

    const w = try alloc.alloc(f32, vocab_total * k_cols);
    defer alloc.free(w);
    const x = try alloc.alloc(f32, m_tokens * k_cols);
    defer alloc.free(x);
    var scores: [vocab_total]f32 = undefined;

    var prng = std.Random.DefaultPrng.init(0x5EED_CAFE);
    const rng = prng.random();
    for (0..vocab_total) |r| {
        scores[r] = rng.float(f32) * 1000.0;
        // Inject some outlier dynamic range across rows to test scale stability.
        const amp: f32 = if ((r % 17) == 0) 3.5 else 0.7;
        for (0..k_cols) |k| {
            w[r * k_cols + k] = (rng.float(f32) * 2.0 - 1.0) * amp;
        }
    }
    for (0..m_tokens * k_cols) |i| {
        // Large outliers in activation verify the 16-bit hi+lo split (unavailable in plain int8).
        x[i] = if ((i % 61) == 0) 24.0 * (rng.float(f32) - 0.5) else (rng.float(f32) * 2.0 - 1.0);
    }

    const buckets = defaultPlainVocabBuckets();
    var part = try partitionVocabByFrequency(alloc, vocab_total, &scores, &buckets);
    defer part.deinit();

    // Test both v6.0 (blk_k = 0) and v6.1 (blk_k = 128) with FWHT-128 rotation.
    for ([_]u32{ 0, 128 }) |blk_k| {
        const blob = try quantizePlainVocabHeadF32(alloc, w, vocab_total, k_cols, part, K_BLOCK, blk_k);
        defer alloc.free(blob);

        const parsed = try parseVocabHeadHeader(blob);
        try std.testing.expectEqual(@as(usize, 3), parsed.classes.len);
        try std.testing.expectEqual(vocab_total, parsed.header.vocab_total);

        const ref_logits = try alloc.alloc(f64, m_tokens * vocab_total);
        defer alloc.free(ref_logits);
        const sim_logits = try alloc.alloc(f64, m_tokens * vocab_total);
        defer alloc.free(sim_logits);

        for (0..m_tokens) |t| {
            for (0..vocab_total) |r| {
                var sum: f64 = 0.0;
                for (0..k_cols) |k| {
                    sum += @as(f64, w[r * k_cols + k]) * @as(f64, x[t * k_cols + k]);
                }
                ref_logits[t * vocab_total + r] = sum;
            }
        }
        try evalVocabHeadA16F64(alloc, blob, x, m_tokens, sim_logits);

        // Verify cosine similarity > 0.999 per token and 8-bit SNR (< 2% pooled RMS) on plain8 rows.
        var p8_err_sq: f64 = 0.0;
        var p8_ref_sq: f64 = 0.0;
        for (0..m_tokens) |t| {
            var dot: f64 = 0.0;
            var n_ref: f64 = 0.0;
            var n_sim: f64 = 0.0;
            for (0..vocab_total) |r| {
                const a = ref_logits[t * vocab_total + r];
                const b = sim_logits[t * vocab_total + r];
                dot += a * b;
                n_ref += a * a;
                n_sim += b * b;
                if (part.row_to_class[r] == 0) {
                    const d = a - b;
                    p8_err_sq += d * d;
                    p8_ref_sq += a * a;
                }
            }
            const cos = dot / (@sqrt(n_ref) * @sqrt(n_sim));
            try std.testing.expect(cos > 0.999);
        }
        const p8_rel_rms = @sqrt(p8_err_sq / @max(p8_ref_sq, 1e-12));
        try std.testing.expect(p8_rel_rms < 0.02);
    }
}

test "vocab_head TP rank sharding parity & sentinel boundary safety" {
    const alloc = std.testing.allocator;
    const vocab_total: u32 = 180;
    const k_cols: u32 = 128;
    const m_tokens: usize = 4;

    const w = try alloc.alloc(f32, vocab_total * k_cols);
    defer alloc.free(w);
    const x = try alloc.alloc(f32, m_tokens * k_cols);
    defer alloc.free(x);
    var scores: [vocab_total]f32 = undefined;

    var prng = std.Random.DefaultPrng.init(0xABCD_1234);
    const rng = prng.random();
    for (0..vocab_total) |r| {
        scores[r] = rng.float(f32);
        for (0..k_cols) |k| w[r * k_cols + k] = rng.float(f32) * 2.0 - 1.0;
    }
    for (0..m_tokens * k_cols) |i| x[i] = rng.float(f32) * 2.0 - 1.0;

    const buckets = defaultPlainVocabBuckets();
    var part = try partitionVocabByFrequency(alloc, vocab_total, &scores, &buckets);
    defer part.deinit();

    const full_blob = try quantizePlainVocabHeadF32(alloc, w, vocab_total, k_cols, part, K_BLOCK, 128);
    defer alloc.free(full_blob);

    const full_logits = try alloc.alloc(f64, m_tokens * vocab_total);
    defer alloc.free(full_logits);
    try evalVocabHeadA16F64(alloc, full_blob, x, m_tokens, full_logits);

    // Shard across TP=4 (45 rows/rank -> crosses 16-row tile boundaries in all 3 classes).
    const tp_world: u32 = 4;
    const per_rank = vocab_total / tp_world;
    for (0..tp_world) |r| {
        const row_lo: u32 = @intCast(r * per_rank);
        var shard = try sliceVocabHeadBlobRowRange(alloc, full_blob, row_lo, per_rank);
        defer shard.deinit();

        const shard_logits = try alloc.alloc(f64, m_tokens * per_rank);
        defer alloc.free(shard_logits);
        try evalVocabHeadA16F64(alloc, shard.blob, x, m_tokens, shard_logits);

        for (0..m_tokens) |t| {
            for (0..per_rank) |lv| {
                const a = full_logits[t * vocab_total + row_lo + lv];
                const b = shard_logits[t * per_rank + lv];
                try std.testing.expectApproxEqAbs(a, b, 1e-9);
            }
        }
    }
}

test "vocab_head packVocabHeadFromHi2V6 mixed-class grouping + VRAM reduction" {
    const alloc = std.testing.allocator;
    const n_rt: usize = 16; // 256 rows
    const k_cols: u32 = 256;
    const n_kt: usize = k_cols / 16;
    const r_total: u32 = n_rt * 16;

    // Assign heterogeneous per-tile codecs out of order (cid 22, cid 23, cid 6, cid 9).
    const tile_cids = try alloc.alloc(u8, n_rt * n_kt);
    defer alloc.free(tile_cids);
    const tile_off = try alloc.alloc(u32, n_rt * n_kt + 1);
    defer alloc.free(tile_off);
    const row_scale = try alloc.alloc(f32, r_total);
    defer alloc.free(row_scale);
    const row_ids = try alloc.alloc(u32, r_total);
    defer alloc.free(row_ids);

    const row_cids = [_]u8{ 22, 23, 6, 9, 6, 22, 9, 6, 6, 9, 22, 23, 6, 6, 9, 6 };
    var words_total: usize = 0;
    for (0..n_rt) |rt| {
        const spec = try hi2_v6.codeSpec(row_cids[rt]);
        for (0..n_kt) |kt| {
            const t = rt * n_kt + kt;
            tile_cids[t] = row_cids[rt];
            tile_off[t] = @intCast(words_total);
            words_total += spec.n_words;
        }
        for (0..16) |r| {
            const row = rt * 16 + r;
            row_scale[row] = 0.05;
            row_ids[row] = @intCast(row);
        }
    }
    tile_off[n_rt * n_kt] = @intCast(words_total);

    const codes = try alloc.alloc(u32, words_total);
    defer alloc.free(codes);
    for (codes, 0..) |*c, idx| c.* = @truncate(idx *% 0x9E37_79B9);

    const blob = try packVocabHeadFromHi2V6(
        alloc,
        r_total,
        k_cols,
        codes,
        tile_off,
        tile_cids,
        row_scale,
        null,
        0,
        row_ids,
        K_BLOCK,
    );
    defer alloc.free(blob);

    const parsed = try parseVocabHeadHeader(blob);
    try std.testing.expectEqual(@as(usize, 4), parsed.classes.len);
    // Widest first: plain8(23, 8.0) -> plain6(22, 6.0) -> u24_tri_k4(9, 4.0) -> u24_tri_k3(6, 3.0)
    try std.testing.expectEqual(@as(u32, 23), parsed.classes[0].code_id);
    try std.testing.expectEqual(@as(u32, 22), parsed.classes[1].code_id);
    try std.testing.expectEqual(@as(u32, 9), parsed.classes[2].code_id);
    try std.testing.expectEqual(@as(u32, 6), parsed.classes[3].code_id);

    const v_bytes = try estimateVocabBlobVramBytes(blob);
    const p8_bytes = estimateDensePlain8Bytes(r_total, k_cols);
    try std.testing.expect(v_bytes < p8_bytes);
}
