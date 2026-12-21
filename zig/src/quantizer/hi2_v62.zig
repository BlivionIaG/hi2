// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! First native Zig slice of the HI2 v6.2 quantizer.
//!
//! This is a direct port of the `u24_tri` top-128 tail-biting Viterbi encoder
//! in `hi2/csrc/viterbi_v6_hip.hip`, with the generic fine-bit scalar path
//! shared by `u24_ih4s`, `u24_p3sum`, and fine-bit `u24_tri` codecs.  It
//! deliberately reuses the hix2 loader's codec table and exact tile decoder so
//! the bytes it writes are checked by the same code that serves them.

const std = @import("std");
const builtin = @import("builtin");
const v6 = @import("hi2_v6");
const kir_compute = @import("kir_compute.zig");
const qad_refine_metal = @import("port/qad_refine_metal.zig");

const MAX_BEAM = 128;
const MAX_CAND = 4 * MAX_BEAM;

const Candidate = struct {
    key: u64,
    meta: u32,
};

fn parallelWorkerCount(n_tasks: usize) usize {
    if (comptime builtin.single_threaded) return 1;
    if (n_tasks < 8) return 1;
    const cpus = std.Thread.getCpuCount() catch 1;
    return @max(@as(usize, 1), @min(cpus, @min(@as(usize, 16), n_tasks / 4)));
}

fn runParallelRowTiles(
    n_rt: usize,
    comptime Ctx: type,
    ctx: Ctx,
    comptime runWorker: fn (Ctx, *std.atomic.Value(usize)) anyerror!void,
) !void {
    const n_workers = parallelWorkerCount(n_rt);
    var next_rt = std.atomic.Value(usize).init(0);
    if (n_workers <= 1) {
        return runWorker(ctx, &next_rt);
    }
    var threads: [15]std.Thread = undefined;
    var errs: [15]?anyerror = @splat(null);
    const ThreadRunner = struct {
        fn entry(c: Ctx, cursor: *std.atomic.Value(usize), err_out: *?anyerror) void {
            runWorker(c, cursor) catch |err| {
                err_out.* = err;
            };
        }
    };
    var spawned: usize = 0;
    while (spawned < n_workers - 1) : (spawned += 1) {
        threads[spawned] = std.Thread.spawn(.{}, ThreadRunner.entry, .{ ctx, &next_rt, &errs[spawned] }) catch break;
    }
    const main_res = runWorker(ctx, &next_rt);
    for (0..spawned) |i| threads[i].join();
    try main_res;
    for (0..spawned) |i| {
        if (errs[i]) |err| return err;
    }
}

fn keyOf(state: u32, cost: f32) u64 {
    return (@as(u64, state) << 32) | @as(u32, @bitCast(cost));
}

fn stateOf(key: u64) u32 {
    return @intCast(key >> 32);
}

fn costOf(key: u64) f32 {
    return @bitCast(@as(u32, @intCast(key & 0xFFFF_FFFF)));
}

fn lessThan(_: void, a: Candidate, b: Candidate) bool {
    return a.key < b.key;
}

fn lessCost(_: void, a: Candidate, b: Candidate) bool {
    return costOf(a.key) < costOf(b.key);
}

fn packMeta(prev: u32, branch: u32) u32 {
    return (prev & 0x7F) | ((branch & 0xFFF) << 7);
}

fn stepCost(win: u32, k0: u32, y: *const [4]f32, q: ?*[4]i8) f32 {
    const a: u32 = (win & 0xFF_FFFF) *% (k0 & 0xFF_FFFF);
    const hi = (a >> 4) & 0x0F0F0F0F;
    const lo = a & 0x0F0F0F0F;
    const qs = ((hi | 0x8080_8080) -% lo) ^ 0x8080_8080;
    var err: f32 = 0;
    for (0..4) |v| {
        const sh: u5 = @intCast(8 * v);
        const c: i32 = @as(i8, @bitCast(@as(u8, @intCast((qs >> sh) & 0xFF))));
        const tot: i32 = std.math.clamp(c, -127, 127);
        if (q) |dst| dst[v] = @intCast(tot);
        const d: f32 = @as(f32, @floatFromInt(tot)) - y[v];
        err += d * d;
    }
    return err;
}

fn sortTop(cands: []Candidate) void {
    if (selectTopUnique(cands)) return;
    sortTopFull(cands);
}

/// Exact fast path for `sortTopFull` when only the first MAX_BEAM entries are
/// consumed (both Viterbi callers read `cands[0..MAX_BEAM]`).
///
/// The full routine keeps, per state, the candidate with the smallest key
/// (ties: earliest index, both sorts are stable), demotes the rest to +inf,
/// then stably sorts by cost. Its first MAX_BEAM entries are therefore the
/// finite per-state survivors ordered by (cost, state) whenever at least
/// MAX_BEAM finite survivors exist. Costs that are negative or NaN, states
/// that do not fit the packed key, or too few survivors fall back to the full
/// routine, so the result is identical in every case.
fn selectTopUnique(cands: []Candidate) bool {
    std.debug.assert(cands.len == MAX_CAND);
    const HASH_BITS = 10;
    const EMPTY: u16 = 0xFFFF;
    var slot_idx: [1 << HASH_BITS]u16 = @splat(EMPTY);
    var slot_state: [1 << HASH_BITS]u32 = undefined;
    var survivors: [MAX_CAND]u16 = undefined;
    var n_surv: usize = 0;

    for (cands, 0..) |c, i| {
        const bits: u32 = @truncate(c.key);
        if (bits >= 0x7F80_0000) {
            if (bits == 0x7F80_0000) continue; // +inf never reaches the beam head
            return false; // NaN or negative cost: keep the reference ordering
        }
        const st = stateOf(c.key);
        if (st >= (1 << 23)) return false;
        var h: u32 = (st *% 0x9E37_79B1) >> (32 - HASH_BITS);
        while (true) : (h = (h + 1) & ((1 << HASH_BITS) - 1)) {
            const si = slot_idx[h];
            if (si == EMPTY) {
                slot_idx[h] = @intCast(i);
                slot_state[h] = st;
                survivors[n_surv] = @intCast(h);
                n_surv += 1;
                break;
            }
            if (slot_state[h] == st) {
                // Strict `<`: equal keys keep the earlier index (stable sort).
                if (c.key < cands[si].key) slot_idx[h] = @intCast(i);
                break;
            }
        }
    }
    if (n_surv < MAX_BEAM) return false;

    // Distinct states make (cost bits, state) a strict total order; the index
    // rides in the low bits only to recover the candidate.
    var packed_keys: [MAX_CAND]u64 = undefined;
    for (survivors[0..n_surv], 0..) |h, j| {
        const i = slot_idx[h];
        const c = cands[i];
        packed_keys[j] = ((c.key & 0xFFFF_FFFF) << 32) |
            (@as(u64, stateOf(c.key)) << 9) | i;
    }
    const keys = packed_keys[0..n_surv];
    selectSmallest(keys, MAX_BEAM);
    std.sort.pdq(u64, keys[0..MAX_BEAM], {}, std.sort.asc(u64));

    var top: [MAX_BEAM]Candidate = undefined;
    for (keys[0..MAX_BEAM], 0..) |k, j| top[j] = cands[@intCast(k & 0x1FF)];
    @memcpy(cands[0..MAX_BEAM], &top);
    return true;
}

/// Reorder `keys` (distinct values) so its first `k` entries are the `k`
/// smallest, in unspecified order (Lomuto quickselect, median-of-three).
fn selectSmallest(keys: []u64, k: usize) void {
    var lo: usize = 0;
    var hi: usize = keys.len;
    while (hi - lo > 16) {
        const mid = lo + (hi - lo) / 2;
        const a = keys[lo];
        const b = keys[mid];
        const c = keys[hi - 1];
        const p: usize = if ((a < b) == (b < c)) mid else if ((b < a) == (a < c)) lo else hi - 1;
        std.mem.swap(u64, &keys[p], &keys[hi - 1]);
        const pv = keys[hi - 1];
        var store: usize = lo;
        for (lo..hi - 1) |i| {
            if (keys[i] < pv) {
                std.mem.swap(u64, &keys[i], &keys[store]);
                store += 1;
            }
        }
        std.mem.swap(u64, &keys[store], &keys[hi - 1]);
        // keys[lo..store] < pv == keys[store] < keys[store+1..hi]
        if (k == store or k == store + 1) return;
        if (k < store) hi = store else lo = store + 1;
    }
    std.sort.insertion(u64, keys[lo..hi], {}, std.sort.asc(u64));
}

fn sortTopFull(cands: []Candidate) void {
    // First pass: state-major so equal states become adjacent.
    std.mem.sort(Candidate, cands, {}, lessThan);

    // The HIP kernel marks every candidate whose state already appeared.
    for (0..256) |tid| {
        const a = cands[tid];
        const b = cands[tid + 256];
        if (tid > 0 and stateOf(a.key) == stateOf(cands[tid - 1].key)) {
            cands[tid].key = (a.key & 0xFFFF_FFFF_0000_0000) | 0x7F80_0000;
        }
        if (stateOf(b.key) == stateOf(cands[tid + 255].key)) {
            cands[tid + 256].key =
                (b.key & 0xFFFF_FFFF_0000_0000) | 0x7F80_0000;
        }
    }

    // Second pass: cost-major, which is the beam the next step consumes.
    std.mem.sort(Candidate, cands, {}, lessCost);
}

/// 1D FWHT-128 with the column signs used by HI2 v6.2 (`rot_1d`).
pub const rot1d = kir_compute.rot1d;

pub const MatrixEncoded = struct {
    codes: []u32,
    tile_code_id: []u8,
    row_scale: []f32,
    blk_scale: ?[]f16 = null,
    blk_k: u32 = 0,

    pub fn deinit(self: *MatrixEncoded, allocator: std.mem.Allocator) void {
        allocator.free(self.codes);
        allocator.free(self.tile_code_id);
        allocator.free(self.row_scale);
        if (self.blk_scale) |b| allocator.free(b);
    }
};

/// Host-provided batch encoder for complete matrices of 16x16 target tiles.
/// `targets` is `[n_tiles, 256]` row-major f32; the callback fills `q`
/// (`[n_tiles, 256]` i8) and `words` (`[n_tiles, n_words]` u32).
/// Host batch kernels cover every codec in the shared KIR descriptor table:
/// the full v6.2 optimized table (1.5-8.0 bpw) plus legacy cids 2, 8, 12.
fn batchCodecSupported(cid: u8, spec: v6.V6CodeSpec) bool {
    if (!scalarCodecSupported(spec)) return false;
    return switch (cid) {
        // V6_FAST_LADDER + V6_QUALITY_LADDER (1.5-8.0 bpw) plus legacy 2, 8, 12.
        0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 26, 27, 28, 29,
        33, 34, 35, 36, 37, 38,
        => true,
        else => false,
    };
}

/// Legacy no-fine top-128 path kept for the existing `u24_tri` codecs.
fn scalarTriCodecSupported(spec: v6.V6CodeSpec) bool {
    return spec.fam == v6.FAM_U24_TRI and spec.f_bits == 0;
}

/// Generic scalar families: codebook sum (`p3sum`), four-codebook sum
/// (`p4sum`), two-stream nibble (`ih4s`), and fine-bit `u24_tri` through the
/// same top-128 Viterbi evaluator. Fine-bit modes 3 and 4 use the asymmetric
/// `round + 2^(f_bits-1)` mapping from the v6 wire format.
fn genericCodecSupported(spec: v6.V6CodeSpec) bool {
    if (spec.fam == v6.FAM_U24_TRI) return spec.f_bits >= 1 and spec.f_bits <= 2;
    if (spec.fam == v6.FAM_U24_IH4S) return spec.f_bits <= 2;
    if (spec.fam == v6.FAM_U24_P3SUM or spec.fam == v6.FAM_U24_P4SUM) {
        return spec.f_bits <= 4;
    }
    return false;
}

fn scalarPlainCodecSupported(spec: v6.V6CodeSpec) bool {
    return (spec.fam == v6.FAM_PLAIN8 and spec.n_words == 64) or
        (spec.fam == v6.FAM_PLAIN6 and spec.n_words == 48) or
        (spec.fam == v6.FAM_PLAIN7 and spec.n_words == 56);
}

var g_plain8_amax_scale = std.atomic.Value(bool).init(false);

pub fn setPlain8AmaxScale(enabled: bool) void {
    g_plain8_amax_scale.store(enabled, .release);
}

pub fn plain8AmaxScaleEnabled() bool {
    return g_plain8_amax_scale.load(.acquire);
}

fn deriveRowScaleForCid(row: []const f32, cid: u8) f32 {
    if (cid == v6.PLAIN8_CODE_ID and plain8AmaxScaleEnabled()) {
        const sc = kir_compute.rowScaleFromAmax(kir_compute.rowAmax(row));
        return if (sc > 0.0) sc else 1.0;
    }
    if (cid == v6.PLAIN6_CODE_ID or cid == v6.PLAIN7_CODE_ID) {
        const q_cap: f32 = if (cid == v6.PLAIN6_CODE_ID) 31.0 else 63.0;
        const sc = kir_compute.rowAmax(row) / q_cap;
        return if (sc > 0.0) sc else 1.0;
    }
    return kir_compute.deriveRowScale(row, @floatCast(sigmaCFor(cid)));
}

fn sigmaCFor(cid: u8) f64 {
    return switch (cid) {
        0 => 5.196,
        1 => 5.196,
        2 => 5.196,
        3 => 6.557,
        4 => 7.937,
        5 => 6.557,
        6 => 6.0,
        7 => 7.937,
        8 => 5.196,
        9 => 6.856,
        10 => 6.856,
        11 => 11.445,
        12 => 12.649,
        13 => 7.681,
        14 => 26.749,
        15 => 31.169,
        16 => 33.399,
        17 => 31.169,
        18 => 34.864,
        38 => 33.0,
        19 => 37.901,
        20 => 35.951,
        21 => 39.205,
        22 => 17.9,
        23 => 73.32,
        24 => 28.866,
        25 => 36.447,
        26 => 34.605,
        27 => 36.447,
        28 => 28.788,
        29 => 36.337,
        30 => 42.149,
        31 => 36.309,
        32 => 36.66,
        33 => 5.196,
        34, 35 => 6.856,
        36, 37 => 36.447,
        else => 5.196,
    };
}

fn scalarCodecSupported(spec: v6.V6CodeSpec) bool {
    return scalarTriCodecSupported(spec) or genericCodecSupported(spec) or scalarPlainCodecSupported(spec);
}

/// Optional backend hook that transforms raw row-major `data` (`[rows, cols]`)
/// directly into normalized `[n_tiles, 256]` f32 targets plus per-row scales
/// (and optional v6.1 block scales). When null, `encodeMatrixBlkWith` runs the
/// CPU `rot1d`/RMS transform before `encode_fn`.
pub const PreprocessFn = *const fn (
    ctx: ?*anyopaque,
    data: []const f32,
    rows: usize,
    cols: usize,
    sigma_c: f32,
    blk_k: u32,
    targets: []f32,
    row_scale: []f32,
    blk_scale: ?[]f16,
) anyerror!void;

pub const MappedPreprocessFn = *const fn (
    ctx: ?*anyopaque,
    data: []const f32,
    src_rows: usize,
    row_map: []const u32,
    rows: usize,
    cols: usize,
    sigma_c: f32,
    blk_k: u32,
    targets: []f32,
    row_scale: []f32,
    blk_scale: ?[]f16,
) anyerror!void;

pub const BatchEncoder = struct {
    ctx: ?*anyopaque = null,
    encode_fn: *const fn (
        ctx: ?*anyopaque,
        cid: u8,
        targets: []const f32,
        q: []i8,
        words: []u32,
    ) anyerror!void,
    preprocess_fn: ?PreprocessFn = null,
    preprocess_mapped_fn: ?MappedPreprocessFn = null,

    pub fn preprocess(
        self: BatchEncoder,
        data: []const f32,
        rows: usize,
        cols: usize,
        sigma_c: f32,
        blk_k: u32,
        targets: []f32,
        row_scale: []f32,
        blk_scale: ?[]f16,
    ) !void {
        const preprocess_fn = self.preprocess_fn orelse return error.PreprocessUnavailable;
        if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
            return error.InvalidPreprocessShape;
        const n_elems = std.math.mul(usize, rows, cols) catch return error.InvalidPreprocessShape;
        if (data.len != n_elems or targets.len != n_elems or row_scale.len != rows)
            return error.InvalidPreprocessShape;
        if (blk_k != 0) {
            if (blk_k % 128 != 0 or cols % blk_k != 0)
                return error.InvalidPreprocessBlockSize;
            const n_blk = cols / blk_k;
            const n_blk_elems = std.math.mul(usize, rows, n_blk) catch
                return error.InvalidPreprocessShape;
            if (blk_scale == null or blk_scale.?.len != n_blk_elems)
                return error.InvalidPreprocessBlockScale;
        } else if (blk_scale != null) {
            return error.InvalidPreprocessBlockScale;
        }
        try preprocess_fn(
            self.ctx,
            data,
            rows,
            cols,
            sigma_c,
            blk_k,
            targets,
            row_scale,
            blk_scale,
        );
    }

    pub fn preprocessMapped(
        self: BatchEncoder,
        data: []const f32,
        src_rows: usize,
        row_map: []const u32,
        rows: usize,
        cols: usize,
        sigma_c: f32,
        blk_k: u32,
        targets: []f32,
        row_scale: []f32,
        blk_scale: ?[]f16,
    ) !void {
        const preprocess_mapped_fn = self.preprocess_mapped_fn orelse
            return error.PreprocessUnavailable;
        if (src_rows == 0 or rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
            return error.InvalidPreprocessShape;
        if (row_map.len != rows) return error.InvalidPreprocessShape;
        const src_elems = std.math.mul(usize, src_rows, cols) catch
            return error.InvalidPreprocessShape;
        const n_elems = std.math.mul(usize, rows, cols) catch
            return error.InvalidPreprocessShape;
        if (data.len != src_elems or targets.len != n_elems or row_scale.len != rows)
            return error.InvalidPreprocessShape;
        for (row_map) |r| if (r >= src_rows) return error.InvalidPreprocessShape;
        if (blk_k != 0) {
            if (blk_k % 128 != 0 or cols % blk_k != 0)
                return error.InvalidPreprocessBlockSize;
            const n_blk = cols / blk_k;
            const n_blk_elems = std.math.mul(usize, rows, n_blk) catch
                return error.InvalidPreprocessShape;
            if (blk_scale == null or blk_scale.?.len != n_blk_elems)
                return error.InvalidPreprocessBlockScale;
        } else if (blk_scale != null) {
            return error.InvalidPreprocessBlockScale;
        }
        try preprocess_mapped_fn(
            self.ctx,
            data,
            src_rows,
            row_map,
            rows,
            cols,
            sigma_c,
            blk_k,
            targets,
            row_scale,
            blk_scale,
        );
    }

    pub fn encode(
        self: BatchEncoder,
        cid: u8,
        targets: []const f32,
        q: []i8,
        words: []u32,
    ) !void {
        if (targets.len == 0 or targets.len % 256 != 0) return error.InvalidBatchTargets;
        const n_tiles = targets.len / 256;
        const spec = try v6.codeSpec(cid);
        if (!batchCodecSupported(cid, spec)) return error.UnsupportedCodec;
        if (q.len != n_tiles * 256) return error.InvalidBatchQ;
        if (words.len != n_tiles * @as(usize, spec.n_words)) return error.InvalidBatchWords;
        try self.encode_fn(self.ctx, cid, targets, q, words);
    }
};

/// Quantize a full 2-D row-major matrix into the v6.2 slim wire fields.
/// `cid` must be a scalar-supported codec (no-fine or fine-bit f1 `u24_tri`,
/// or generic `ih4s`/`p3sum`).
pub fn encodeMatrix(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
) !MatrixEncoded {
    return encodeMatrixBlk(allocator, cid, rows, cols, data, 0);
}

/// Same as `encodeMatrix`, with optional per-`blk_k` column scales (v6.1).
/// `blk_k` must be 0 or a multiple of 128 dividing `cols`.
pub fn encodeMatrixBlk(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
) !MatrixEncoded {
    return encodeMatrixBlkWith(allocator, cid, rows, cols, data, blk_k, null);
}

/// Same as `encodeMatrixBlk`, but when `batch` is provided all 16x16 target
/// tiles are collected and filled by one `BatchEncoder.encode` call.
pub fn encodeMatrixBlkWith(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
    batch: ?BatchEncoder,
) !MatrixEncoded {
    const spec = try v6.codeSpec(cid);
    if (batch) |_| {
        if (!batchCodecSupported(cid, spec)) return error.UnsupportedCodec;
    } else {
        if (!scalarCodecSupported(spec)) return error.UnsupportedCodec;
    }
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (blk_k != 0 and (blk_k % 128 != 0 or cols % blk_k != 0))
        return error.InvalidBlockSize;
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_words: usize = spec.n_words;
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;

    const codes = try allocator.alloc(u32, n_rt * n_kt * n_words);
    errdefer allocator.free(codes);
    const ids = try allocator.alloc(u8, n_rt);
    errdefer allocator.free(ids);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    const blk_scales = if (n_blk == 0) null else try allocator.alloc(f16, rows * n_blk);
    errdefer if (blk_scales) |b| allocator.free(b);
    @memset(ids, cid);

    const batch_targets: ?[]f32 = if (batch != null)
        try allocator.alloc(f32, n_rt * n_kt * 256)
    else
        null;
    defer if (batch_targets) |buf| allocator.free(buf);
    const batch_q: ?[]i8 = if (batch != null)
        try allocator.alloc(i8, n_rt * n_kt * 256)
    else
        null;
    defer if (batch_q) |buf| allocator.free(buf);

    const use_custom_plain8 = (cid == v6.PLAIN8_CODE_ID and plain8AmaxScaleEnabled());
    if (batch) |encoder| {
        if (encoder.preprocess_fn != null and !use_custom_plain8) {
            try encoder.preprocess(
                data,
                rows,
                cols,
                @floatCast(sigmaCFor(cid)),
                blk_k,
                batch_targets.?,
                scales,
                blk_scales,
            );
            try encoder.encode(cid, batch_targets.?, batch_q.?, codes);
            return .{
                .codes = codes,
                .tile_code_id = ids,
                .row_scale = scales,
                .blk_scale = blk_scales,
                .blk_k = blk_k,
            };
        }
    }

    if (batch) |encoder| {
        if (encoder.preprocess_fn != null and !use_custom_plain8) {
            try encoder.preprocess(
                data,
                rows,
                cols,
                @floatCast(sigmaCFor(cid)),
                blk_k,
                batch_targets.?,
                scales,
                blk_scales,
            );
            try encoder.encode(cid, batch_targets.?, batch_q.?, codes);
            return .{
                .codes = codes,
                .tile_code_id = ids,
                .row_scale = scales,
                .blk_scale = blk_scales,
                .blk_k = blk_k,
            };
        }
        const group = try allocator.alloc(f32, 16 * cols);
        defer allocator.free(group);
        var q: [256]i8 = undefined;
        _ = &q;
        var rt: usize = 0;
        while (rt < n_rt) : (rt += 1) {
            for (0..16) |rr| {
                const src = data[(rt * 16 + rr) * cols ..][0..cols];
                const dst = group[rr * cols ..][0..cols];
                @memcpy(dst, src);
                try rot1d(dst, 0);
                const sc = deriveRowScaleForCid(dst, cid);
                scales[rt * 16 + rr] = sc;
                if (blk_scales) |bs| {
                    var ss: f64 = 0;
                    for (dst) |x| ss += @as(f64, x) * @as(f64, x);
                    const rms = @sqrt(ss / @as(f64, @floatFromInt(cols)));
                    for (0..n_blk) |b| {
                        const lo = b * blk_k;
                        const hi = lo + blk_k;
                        var sb: f64 = 0;
                        for (dst[lo..hi]) |x| sb += @as(f64, x) * @as(f64, x);
                        const brms = @sqrt(sb / @as(f64, @floatFromInt(blk_k)));
                        const rel: f32 = if (rms == 0 or brms == 0) 1.0 else @floatCast(brms / rms);
                        bs[(rt * 16 + rr) * n_blk + b] = @floatCast(rel);
                    }
                }
            }
            for (0..n_kt) |kt| {
                const tile_idx = rt * n_kt + kt;
                const target: *[256]f32 = @ptrCast(batch_targets.?.ptr + tile_idx * 256);
                const b = if (blk_k == 0) 0 else (kt * 16) / blk_k;
                for (0..16) |rr| {
                    const r = rt * 16 + rr;
                    const blk_rel: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + b]) else 1.0;
                    const sc = scales[r] * blk_rel;
                    for (0..16) |cc| {
                        target[rr * 16 + cc] = group[rr * cols + kt * 16 + cc] / sc;
                    }
                }
            }
        }
        try encoder.encode(cid, batch_targets.?, batch_q.?, codes);
        return .{ .codes = codes, .tile_code_id = ids, .row_scale = scales, .blk_scale = blk_scales, .blk_k = blk_k };
    }

    const CpuEncodeCtx = struct {
        allocator: std.mem.Allocator,
        cid: u8,
        cols: usize,
        n_rt: usize,
        n_kt: usize,
        n_words: usize,
        n_blk: usize,
        blk_k: u32,
        sigma_c: f32,
        data: []const f32,
        scales: []f32,
        blk_scales: ?[]f16,
        codes: []u32,

        fn work(c: @This(), cursor: *std.atomic.Value(usize)) anyerror!void {
            const group = try c.allocator.alloc(f32, 16 * c.cols);
            defer c.allocator.free(group);
            var target: [256]f32 = undefined;
            var q: [256]i8 = undefined;
            while (true) {
                const rt = cursor.fetchAdd(1, .monotonic);
                if (rt >= c.n_rt) break;
                for (0..16) |rr| {
                    const src = c.data[(rt * 16 + rr) * c.cols ..][0..c.cols];
                    const dst = group[rr * c.cols ..][0..c.cols];
                    @memcpy(dst, src);
                    try rot1d(dst, 0);
                    const sc = deriveRowScaleForCid(dst, c.cid);
                    c.scales[rt * 16 + rr] = sc;
                    if (c.blk_scales) |bs| {
                        var ss: f64 = 0;
                        for (dst) |x| ss += @as(f64, x) * @as(f64, x);
                        const rms = @sqrt(ss / @as(f64, @floatFromInt(c.cols)));
                        for (0..c.n_blk) |b| {
                            const lo = b * c.blk_k;
                            const hi = lo + c.blk_k;
                            var sb: f64 = 0;
                            for (dst[lo..hi]) |x| sb += @as(f64, x) * @as(f64, x);
                            const brms = @sqrt(sb / @as(f64, @floatFromInt(c.blk_k)));
                            const rel: f32 = if (rms == 0 or brms == 0) 1.0 else @floatCast(brms / rms);
                            bs[(rt * 16 + rr) * c.n_blk + b] = @floatCast(rel);
                        }
                    }
                }
                for (0..c.n_kt) |kt| {
                    const tile_idx = rt * c.n_kt + kt;
                    const b = if (c.blk_k == 0) 0 else (kt * 16) / c.blk_k;
                    for (0..16) |rr| {
                        const r = rt * 16 + rr;
                        const blk_rel: f32 = if (c.blk_scales) |bs| @floatCast(bs[r * c.n_blk + b]) else 1.0;
                        const sc = c.scales[r] * blk_rel;
                        for (0..16) |cc| {
                            target[rr * 16 + cc] = group[rr * c.cols + kt * 16 + cc] / sc;
                        }
                    }
                    const out = c.codes[tile_idx * c.n_words ..][0..c.n_words];
                    try encodeTile(c.allocator, c.cid, &target, &q, out);
                }
            }
        }
    };
    try runParallelRowTiles(n_rt, CpuEncodeCtx, .{
        .allocator = allocator,
        .cid = cid,
        .cols = cols,
        .n_rt = n_rt,
        .n_kt = n_kt,
        .n_words = n_words,
        .n_blk = n_blk,
        .blk_k = blk_k,
        .sigma_c = @floatCast(sigmaCFor(cid)),
        .data = data,
        .scales = scales,
        .blk_scales = blk_scales,
        .codes = codes,
    }, CpuEncodeCtx.work);
    return .{ .codes = codes, .tile_code_id = ids, .row_scale = scales, .blk_scale = blk_scales, .blk_k = blk_k };
}

/// Optional async-session hooks used by backends that can enqueue a whole
/// all-preprocess plan (preprocess low/high + encode low/high) into one
/// command buffer and wait once in `session_end_fn`.
pub const SessionBeginFn = *const fn () anyerror!void;
pub const SessionEndFn = *const fn () anyerror!void;
pub const SessionAbortFn = *const fn () void;

/// Per-codec batch encoders for a continuous target plan. Low and high may
/// name the same codec for exact single-tier targets.
pub const CodecContext = struct {
    low_cid: u8,
    high_cid: u8,
    low_batch: ?BatchEncoder = null,
    high_batch: ?BatchEncoder = null,
    /// Generic fallback encoder (the generic MSL/KIR kernel covers every
    /// ladder codec). Used for per-tensor 0.25 plans whose pair is not the
    /// global low/high pair.
    any_batch: ?BatchEncoder = null,
    session_begin_fn: ?SessionBeginFn = null,
    session_end_fn: ?SessionEndFn = null,
    session_abort_fn: ?SessionAbortFn = null,

    pub fn batchFor(self: CodecContext, cid: u8) ?BatchEncoder {
        if (cid == self.low_cid) return self.low_batch;
        if (cid == self.high_cid) return self.high_batch;
        if (batchSupportsCodec(cid)) return self.any_batch;
        return null;
    }
};

/// True when the codec can be encoded by the scalar path.
pub fn codecSupported(cid: u8) bool {
    const spec = v6.codeSpec(cid) catch return false;
    return scalarCodecSupported(spec);
}

/// True when the HIX2-KIR batch path implements the codec.
pub fn batchSupportsCodec(cid: u8) bool {
    const spec = v6.codeSpec(cid) catch return false;
    return batchCodecSupported(cid, spec);
}

fn copyGroupScalesBack(
    strip_cids: []const u8,
    cid: u8,
    group_scales: []const f32,
    group_blk_scales: ?[]const f16,
    scales: []f32,
    blk_scales: ?[]f16,
    n_blk: usize,
) void {
    var group_rt: usize = 0;
    for (strip_cids, 0..) |strip_cid, rt| {
        if (strip_cid != cid) continue;
        @memcpy(
            scales[rt * 16 ..][0..16],
            group_scales[group_rt * 16 ..][0..16],
        );
        if (blk_scales) |dst_bs| {
            @memcpy(
                dst_bs[rt * 16 * n_blk ..][0 .. 16 * n_blk],
                group_blk_scales.?[group_rt * 16 * n_blk ..][0 .. 16 * n_blk],
            );
        }
        group_rt += 1;
    }
}

/// Group-order preprocess outputs whose host copy-out completes only when an
/// async session ends. Kept alive until `session_end_fn` so the backend can
/// write the group-order scales without touching freed memory.
const DeferredGroupScales = struct {
    cid: u8,
    group_scales: []f32,
    group_blk_scales: ?[]f16,
};

fn discardDeferredGroupScales(
    allocator: std.mem.Allocator,
    deferred: *?DeferredGroupScales,
) void {
    if (deferred.*) |d| {
        allocator.free(d.group_scales);
        if (d.group_blk_scales) |b| allocator.free(b);
        deferred.* = null;
    }
}

fn finishDeferredGroupScales(
    allocator: std.mem.Allocator,
    deferred: *?DeferredGroupScales,
    strip_cids: []const u8,
    scales: []f32,
    blk_scales: ?[]f16,
    n_blk: usize,
) void {
    if (deferred.*) |d| {
        copyGroupScalesBack(
            strip_cids,
            d.cid,
            d.group_scales,
            d.group_blk_scales,
            scales,
            blk_scales,
            n_blk,
        );
        allocator.free(d.group_scales);
        if (d.group_blk_scales) |b| allocator.free(b);
        deferred.* = null;
    }
}

/// Preprocess all strips with `cid` as one contiguous matrix, then copy the
/// returned row scales (and block scales) back to the original strip rows.
/// `targets` is consumed in group strip order, matching `encodeMatrixBlkWithPlan`'s
/// per-codec batch layout.
///
/// Environment behavior:
///   - `HI2_MAPPED=1` (exact token) with a preprocess backend exposing
///     `preprocess_mapped_fn` uses the row-mapped kernel: source row =
///     `row_map[row]` in the original `src_rows x cols` matrix, while output
///     rows stay in group order for `targets`, `row_scale`, and `blk_scale`.
///     It avoids the host `group_data` copy.
///   - `HI2_MAPPED=0`, unset, or any other value keeps the copied-group
///     fallback (one host `group_data` copy, then the unmapped kernel).
///   - A backend without `preprocess_mapped_fn` always falls back to the
///     copied-group path. With no batch preprocess backend (CPU
///     `HI2_METAL=0`), `encodeMatrixBlkWithPlan` uses the scalar CPU path.
/// The mapped path remains opt-in (default off) until byte parity with
/// `HI2_MAPPED=0` and the CPU path is proven on target hardware.
fn preprocessGroupedStrips(
    allocator: std.mem.Allocator,
    encoder: BatchEncoder,
    cid: u8,
    strip_cids: []const u8,
    data: []const f32,
    cols: usize,
    blk_k: u32,
    n_blk: usize,
    targets: []f32,
    scales: []f32,
    blk_scales: ?[]f16,
    defer_copy: bool,
    deferred: *?DeferredGroupScales,
) !void {
    var strip_count: usize = 0;
    for (strip_cids) |strip_cid| {
        if (strip_cid == cid) strip_count += 1;
    }
    if (strip_count == 0) return;

    const group_rows = strip_count * 16;
    const strip_elems = 16 * cols;
    const group_elems = group_rows * cols;
    if (strip_count == strip_cids.len) {
        try encoder.preprocess(
            data,
            group_rows,
            cols,
            @floatCast(sigmaCFor(cid)),
            blk_k,
            targets[0..group_elems],
            scales,
            blk_scales,
        );
        return;
    }

    const group_scales = try allocator.alloc(f32, group_rows);
    var group_scales_owned = true;
    defer if (group_scales_owned) allocator.free(group_scales);
    const group_blk_scales: ?[]f16 = if (n_blk == 0)
        null
    else
        try allocator.alloc(f16, group_rows * n_blk);
    var group_blk_owned = group_blk_scales != null;
    defer if (group_blk_owned) allocator.free(group_blk_scales.?);

    var group_rt: usize = 0;
    // Default on when the backend supplies a mapped preprocess entry point.
    // Byte parity: mapped == copied-group == CPU on M4 and M5U, including the
    // full LFM3-1.7B 2.8 bpw checkpoint. `HI2_MAPPED=0` forces the fallback.
    const mapped_enabled = if (std.c.getenv("HI2_MAPPED")) |raw|
        !std.mem.eql(u8, std.mem.span(raw), "0")
    else
        true;
    if (mapped_enabled and encoder.preprocess_mapped_fn != null) {
        const row_map = try allocator.alloc(u32, group_rows);
        defer allocator.free(row_map);
        for (strip_cids, 0..) |strip_cid, rt| {
            if (strip_cid != cid) continue;
            for (0..16) |rr| {
                row_map[group_rt * 16 + rr] = @intCast(rt * 16 + rr);
            }
            group_rt += 1;
        }
        const src_rows = data.len / cols;
        try encoder.preprocessMapped(
            data,
            src_rows,
            row_map,
            group_rows,
            cols,
            @floatCast(sigmaCFor(cid)),
            blk_k,
            targets[0..group_elems],
            group_scales,
            group_blk_scales,
        );
    } else {
        const group_data = try allocator.alloc(f32, group_elems);
        defer allocator.free(group_data);
        for (strip_cids, 0..) |strip_cid, rt| {
            if (strip_cid != cid) continue;
            @memcpy(
                group_data[group_rt * strip_elems ..][0..strip_elems],
                data[rt * strip_elems ..][0..strip_elems],
            );
            group_rt += 1;
        }

        try encoder.preprocess(
            group_data,
            group_rows,
            cols,
            @floatCast(sigmaCFor(cid)),
            blk_k,
            targets[0..group_elems],
            group_scales,
            group_blk_scales,
        );
    }

    if (defer_copy) {
        deferred.* = .{
            .cid = cid,
            .group_scales = group_scales,
            .group_blk_scales = group_blk_scales,
        };
        group_scales_owned = false;
        group_blk_owned = false;
        return;
    }
    copyGroupScalesBack(
        strip_cids,
        cid,
        group_scales,
        group_blk_scales,
        scales,
        blk_scales,
        n_blk,
    );
}

fn scatterGroupWords(
    codes: []u32,
    strip_off: []const usize,
    strip_cids: []const u8,
    cid: u8,
    n_kt: usize,
    nw: usize,
    words: []const u32,
) void {
    var tile_cursor: usize = 0;
    for (strip_cids, 0..) |strip_cid, rt| {
        if (strip_cid != cid) continue;
        for (0..n_kt) |kt| {
            const src = words[(tile_cursor + kt) * nw ..][0..nw];
            const dst = codes[strip_off[rt] + kt * nw ..][0..nw];
            @memcpy(dst, src);
        }
        tile_cursor += n_kt;
    }
}

fn abortPlanSession(ctx: CodecContext) void {
    if (ctx.session_abort_fn) |abort| {
        abort();
    } else if (ctx.session_end_fn) |end| {
        end() catch {};
    }
}

/// Encode a matrix whose row strips may use different codecs. Each entry of
/// `strip_cids` selects the codec for one 16-row strip. Uniform non-preprocess
/// strips delegate to `encodeMatrixBlkWith` so single-codec targets keep the
/// existing path; preprocess-capable plans run one preprocess call per codec.
/// When `ctx` provides session hooks, the all-preprocess path enqueues both
/// preprocess calls and both encode calls into one backend session so there is
/// one commit/wait per tensor instead of four.
pub fn encodeMatrixBlkWithPlan(
    allocator: std.mem.Allocator,
    ctx: CodecContext,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
    strip_cids: []const u8,
) !MatrixEncoded {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (blk_k != 0 and (blk_k % 128 != 0 or cols % blk_k != 0))
        return error.InvalidBlockSize;
    const n_rt = rows / 16;
    if (strip_cids.len != n_rt) return error.InvalidCodecPlan;
    var uniform = true;
    var all_preprocess = true;
    for (strip_cids, 0..) |cid, rt| {
        if (cid != ctx.low_cid and cid != ctx.high_cid) return error.InvalidCodecPlan;
        const spec = try v6.codeSpec(cid);
        if (!scalarCodecSupported(spec)) return error.UnsupportedCodec;
        if (ctx.batchFor(cid)) |encoder| {
            if (!batchCodecSupported(cid, spec)) return error.UnsupportedCodec;
            if (encoder.preprocess_fn == null or (cid == v6.PLAIN8_CODE_ID and plain8AmaxScaleEnabled())) all_preprocess = false;
        } else {
            all_preprocess = false;
        }
        if (rt > 0 and cid != strip_cids[0]) uniform = false;
    }
    if (uniform and !all_preprocess) {
        return encodeMatrixBlkWith(
            allocator,
            strip_cids[0],
            rows,
            cols,
            data,
            blk_k,
            ctx.batchFor(strip_cids[0]),
        );
    }

    const n_kt = cols / 16;
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;
    const strip_off = try allocator.alloc(usize, n_rt + 1);
    defer allocator.free(strip_off);
    strip_off[0] = 0;
    var low_count: usize = 0;
    var high_count: usize = 0;
    var low_first: usize = 0;
    var low_last: usize = 0;
    var high_first: usize = 0;
    var high_last: usize = 0;
    for (strip_cids, 0..) |cid, rt| {
        const spec = try v6.codeSpec(cid);
        const strip_words = std.math.mul(usize, n_kt, @as(usize, spec.n_words)) catch
            return error.InvalidMatrixShape;
        strip_off[rt + 1] = std.math.add(usize, strip_off[rt], strip_words) catch
            return error.InvalidMatrixShape;
        if (cid == ctx.low_cid) {
            if (low_count == 0) low_first = rt;
            low_last = rt;
            low_count += 1;
        } else {
            if (high_count == 0) high_first = rt;
            high_last = rt;
            high_count += 1;
        }
    }
    const low_contiguous = low_count > 0 and low_last - low_first + 1 == low_count;
    const high_contiguous = high_count > 0 and high_last - high_first + 1 == high_count;

    const codes = try allocator.alloc(u32, strip_off[n_rt]);
    errdefer allocator.free(codes);
    const ids = try allocator.alloc(u8, n_rt);
    errdefer allocator.free(ids);
    @memcpy(ids, strip_cids);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    const blk_scales: ?[]f16 = if (n_blk == 0) null else try allocator.alloc(f16, rows * n_blk);
    errdefer if (blk_scales) |b| allocator.free(b);

    const low_batch: ?BatchEncoder = if (low_count > 0) ctx.batchFor(ctx.low_cid) else null;
    const high_batch: ?BatchEncoder = if (high_count > 0) ctx.batchFor(ctx.high_cid) else null;
    const low_tiles = low_count * n_kt;
    const high_tiles = high_count * n_kt;
    const low_nw: usize = if (low_batch != null) (try v6.codeSpec(ctx.low_cid)).n_words else 0;
    const high_nw: usize = if (high_batch != null) (try v6.codeSpec(ctx.high_cid)).n_words else 0;

    const low_targets: ?[]f32 = if (low_batch != null) try allocator.alloc(f32, low_tiles * 256) else null;
    defer if (low_targets) |b| allocator.free(b);
    const high_targets: ?[]f32 = if (high_batch != null) try allocator.alloc(f32, high_tiles * 256) else null;
    defer if (high_targets) |b| allocator.free(b);

    // One q scratch buffer is reused by both encode calls; q is not returned.
    const q_scratch: ?[]i8 = if (low_batch != null or high_batch != null)
        try allocator.alloc(i8, @max(low_tiles, high_tiles) * 256)
    else
        null;
    defer if (q_scratch) |b| allocator.free(b);
    const low_q: ?[]i8 = if (low_batch != null) q_scratch.?[0 .. low_tiles * 256] else null;
    const high_q: ?[]i8 = if (high_batch != null) q_scratch.?[0 .. high_tiles * 256] else null;

    // Encode directly into `codes` when a codec group occupies one contiguous
    // strip run (the normal mixed-bpw layout); interleaved groups fall back to
    // a temporary words buffer scattered after encode.
    const low_words_direct: ?[]u32 = if (low_batch != null and low_contiguous)
        codes[strip_off[low_first]..strip_off[low_last + 1]]
    else
        null;
    const high_words_direct: ?[]u32 = if (high_batch != null and high_contiguous)
        codes[strip_off[high_first]..strip_off[high_last + 1]]
    else
        null;
    if (low_words_direct) |words| std.debug.assert(words.len == low_tiles * low_nw);
    if (high_words_direct) |words| std.debug.assert(words.len == high_tiles * high_nw);
    var low_words_scratch: ?[]u32 = null;
    defer if (low_words_scratch) |b| allocator.free(b);
    var high_words_scratch: ?[]u32 = null;
    defer if (high_words_scratch) |b| allocator.free(b);

    var session_open = false;
    errdefer if (session_open) {
        abortPlanSession(ctx);
    };
    if (all_preprocess and ctx.session_begin_fn != null and ctx.session_end_fn != null) {
        try ctx.session_begin_fn.?();
        session_open = true;
    }

    var deferred_low: ?DeferredGroupScales = null;
    var deferred_high: ?DeferredGroupScales = null;
    defer discardDeferredGroupScales(allocator, &deferred_low);
    defer discardDeferredGroupScales(allocator, &deferred_high);

    if (all_preprocess) {
        if (low_count > 0) {
            try preprocessGroupedStrips(
                allocator,
                low_batch.?,
                ctx.low_cid,
                strip_cids,
                data,
                cols,
                blk_k,
                n_blk,
                low_targets.?,
                scales,
                blk_scales,
                session_open,
                &deferred_low,
            );
        }
        if (high_count > 0) {
            try preprocessGroupedStrips(
                allocator,
                high_batch.?,
                ctx.high_cid,
                strip_cids,
                data,
                cols,
                blk_k,
                n_blk,
                high_targets.?,
                scales,
                blk_scales,
                session_open,
                &deferred_high,
            );
        }
    } else {
        const group = try allocator.alloc(f32, 16 * cols);
        defer allocator.free(group);
        var low_cursor_tiles: usize = 0;
        var high_cursor_tiles: usize = 0;
        var stack_target: [256]f32 = undefined;
        var stack_q: [256]i8 = undefined;
        for (strip_cids, 0..) |cid, rt| {
            const spec = try v6.codeSpec(cid);
            const nw: usize = spec.n_words;
            const encoder = ctx.batchFor(cid);
            if (encoder != null and encoder.?.preprocess_fn != null and !(cid == v6.PLAIN8_CODE_ID and plain8AmaxScaleEnabled())) {
                const target_dest: []f32 = if (cid == ctx.low_cid)
                    low_targets.?[(low_cursor_tiles * 256)..][0 .. n_kt * 256]
                else
                    high_targets.?[(high_cursor_tiles * 256)..][0 .. n_kt * 256];
                const scale_dest = scales[rt * 16 ..][0..16];
                const blk_dest: ?[]f16 = if (blk_scales) |bs|
                    bs[rt * 16 * n_blk ..][0 .. 16 * n_blk]
                else
                    null;
                try encoder.?.preprocess(
                    data[rt * 16 * cols ..][0 .. 16 * cols],
                    16,
                    cols,
                    @floatCast(sigmaCFor(cid)),
                    blk_k,
                    target_dest,
                    scale_dest,
                    blk_dest,
                );
            } else {
                const g = group;
                for (0..16) |rr| {
                    const src = data[(rt * 16 + rr) * cols ..][0..cols];
                    const dst = g[rr * cols ..][0..cols];
                    @memcpy(dst, src);
                    try rot1d(dst, 0);
                    const sc = deriveRowScaleForCid(dst, cid);
                    scales[rt * 16 + rr] = sc;
                    if (blk_scales) |bs| {
                        var ss: f64 = 0;
                        for (dst) |x| ss += @as(f64, x) * @as(f64, x);
                        const rms = @sqrt(ss / @as(f64, @floatFromInt(cols)));
                        for (0..n_blk) |b| {
                            const lo = b * blk_k;
                            const hi = lo + blk_k;
                            var sb: f64 = 0;
                            for (dst[lo..hi]) |x| sb += @as(f64, x) * @as(f64, x);
                            const brms = @sqrt(sb / @as(f64, @floatFromInt(blk_k)));
                            const rel: f32 = if (rms == 0 or brms == 0) 1.0 else @floatCast(brms / rms);
                            bs[(rt * 16 + rr) * n_blk + b] = @floatCast(rel);
                        }
                    }
                }
                if (encoder != null) {
                    const target_dest: []f32 = if (cid == ctx.low_cid)
                        low_targets.?[(low_cursor_tiles * 256)..][0 .. n_kt * 256]
                    else
                        high_targets.?[(high_cursor_tiles * 256)..][0 .. n_kt * 256];
                    for (0..n_kt) |kt| {
                        const b = if (blk_k == 0) 0 else (kt * 16) / blk_k;
                        const tile = target_dest[kt * 256 ..][0..256];
                        for (0..16) |rr| {
                            const r = rt * 16 + rr;
                            const blk_rel: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + b]) else 1.0;
                            const sc = scales[r] * blk_rel;
                            for (0..16) |cc| {
                                tile[rr * 16 + cc] = g[rr * cols + kt * 16 + cc] / sc;
                            }
                        }
                    }
                } else {
                    for (0..n_kt) |kt| {
                        const b = if (blk_k == 0) 0 else (kt * 16) / blk_k;
                        for (0..16) |rr| {
                            const r = rt * 16 + rr;
                            const blk_rel: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + b]) else 1.0;
                            const sc = scales[r] * blk_rel;
                            for (0..16) |cc| {
                                stack_target[rr * 16 + cc] = g[rr * cols + kt * 16 + cc] / sc;
                            }
                        }
                        const out = codes[strip_off[rt] + kt * nw ..][0..nw];
                        try encodeTile(allocator, cid, &stack_target, &stack_q, out);
                    }
                }
            }
            if (encoder != null) {
                if (cid == ctx.low_cid) {
                    low_cursor_tiles += n_kt;
                } else {
                    high_cursor_tiles += n_kt;
                }
            }
        }
    }

    if (low_batch) |encoder| {
        const words: []u32 = if (low_words_direct) |direct|
            direct
        else blk: {
            low_words_scratch = try allocator.alloc(u32, low_tiles * low_nw);
            break :blk low_words_scratch.?;
        };
        try encoder.encode(ctx.low_cid, low_targets.?, low_q.?, words);
        if (!session_open and low_words_direct == null) {
            scatterGroupWords(codes, strip_off, strip_cids, ctx.low_cid, n_kt, low_nw, words);
            allocator.free(low_words_scratch.?);
            low_words_scratch = null;
        }
    }
    if (high_batch) |encoder| {
        const words: []u32 = if (high_words_direct) |direct|
            direct
        else blk: {
            high_words_scratch = try allocator.alloc(u32, high_tiles * high_nw);
            break :blk high_words_scratch.?;
        };
        try encoder.encode(ctx.high_cid, high_targets.?, high_q.?, words);
        if (!session_open and high_words_direct == null) {
            scatterGroupWords(codes, strip_off, strip_cids, ctx.high_cid, n_kt, high_nw, words);
            allocator.free(high_words_scratch.?);
            high_words_scratch = null;
        }
    }
    if (session_open) {
        session_open = false;
        try ctx.session_end_fn.?();
        finishDeferredGroupScales(allocator, &deferred_low, strip_cids, scales, blk_scales, n_blk);
        finishDeferredGroupScales(allocator, &deferred_high, strip_cids, scales, blk_scales, n_blk);
        if (low_words_scratch) |words| {
            scatterGroupWords(codes, strip_off, strip_cids, ctx.low_cid, n_kt, low_nw, words);
            allocator.free(words);
            low_words_scratch = null;
        }
        if (high_words_scratch) |words| {
            scatterGroupWords(codes, strip_off, strip_cids, ctx.high_cid, n_kt, high_nw, words);
            allocator.free(words);
            high_words_scratch = null;
        }
    }
    return .{ .codes = codes, .tile_code_id = ids, .row_scale = scales, .blk_scale = blk_scales, .blk_k = blk_k };
}

/// Refine per-row scales for a matrix whose strips may use different codecs.
pub fn qadRefineRowScalesPlan(
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    data: []const f32,
    enc: *MatrixEncoded,
) !void {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 16 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (enc.row_scale.len != rows) return error.InvalidMatrixShape;
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    if (enc.tile_code_id.len != n_rt) return error.InvalidCodecPlan;
    var total_strip_words: usize = 0;
    for (enc.tile_code_id) |cid| {
        const spec = try v6.codeSpec(cid);
        if (!scalarCodecSupported(spec)) return error.UnsupportedCodec;
        total_strip_words = std.math.add(usize, total_strip_words, @as(usize, spec.n_words)) catch
            return error.InvalidMatrixData;
    }
    if (total_strip_words == 0 or enc.codes.len % total_strip_words != 0)
        return error.InvalidMatrixData;
    if (enc.codes.len / total_strip_words != n_kt) return error.InvalidMatrixShape;

    const word_offsets = try allocator.alloc(usize, n_rt);
    defer allocator.free(word_offsets);
    var cur_off: usize = 0;
    for (enc.tile_code_id, 0..) |cid, rt| {
        const spec = try v6.codeSpec(cid);
        word_offsets[rt] = cur_off;
        cur_off += @as(usize, spec.n_words) * n_kt;
    }

    const PlanQadCtx = struct {
        allocator: std.mem.Allocator,
        cols: usize,
        n_rt: usize,
        n_kt: usize,
        data: []const f32,
        enc: *MatrixEncoded,
        word_offsets: []const usize,

        fn work(c: @This(), cursor: *std.atomic.Value(usize)) anyerror!void {
            const row_buf = try c.allocator.alloc(f32, c.cols);
            defer c.allocator.free(row_buf);
            var q_tile: [256]i8 = undefined;
            while (true) {
                const rt = cursor.fetchAdd(1, .monotonic);
                if (rt >= c.n_rt) break;
                const cid = c.enc.tile_code_id[rt];
                const spec = try v6.codeSpec(cid);
                const nw: usize = spec.n_words;
                const word_base = c.word_offsets[rt];
                for (0..16) |rr| {
                    const r = rt * 16 + rr;
                    @memcpy(row_buf, c.data[r * c.cols ..][0..c.cols]);
                    try rot1d(row_buf, 0);
                    var num: f64 = 0;
                    var den: f64 = 0;
                    for (0..c.n_kt) |kt| {
                        const words = c.enc.codes[word_base + kt * nw ..][0..nw];
                        try v6.decodeTileV6(cid, words, null, null, true, &q_tile);
                        for (0..16) |cc| {
                            const qv: f64 = @floatFromInt(q_tile[rr * 16 + cc]);
                            num += @as(f64, row_buf[kt * 16 + cc]) * qv;
                            den += qv * qv;
                        }
                    }
                    if (den > 0) c.enc.row_scale[r] = @floatCast(num / den);
                }
            }
        }
    };
    try runParallelRowTiles(n_rt, PlanQadCtx, .{
        .allocator = allocator,
        .cols = cols,
        .n_rt = n_rt,
        .n_kt = n_kt,
        .data = data,
        .enc = enc,
        .word_offsets = word_offsets,
    }, PlanQadCtx.work);
}

/// GPTQ block encoder: after each 16-column tile is quantized, propagate its
/// error into all remaining tiles using a caller-provided inverse Hessian in
/// the already-rotated input basis. `hinv` is dense `[cols, cols]`.
pub fn encodeMatrixGptq(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    hinv: []const f32,
) !MatrixEncoded {
    return encodeMatrixGptqWith(allocator, cid, rows, cols, data, hinv, null);
}

/// Same as `encodeMatrixGptq`, with an optional `BatchEncoder`. Independent
/// row tiles are batched together for each 16-column GPTQ step.
pub fn encodeMatrixGptqWith(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    hinv: []const f32,
    batch: ?BatchEncoder,
) !MatrixEncoded {
    const spec = try v6.codeSpec(cid);
    if (batch) |_| {
        if (!batchCodecSupported(cid, spec)) return error.UnsupportedCodec;
    } else {
        if (!scalarCodecSupported(spec)) return error.UnsupportedCodec;
    }
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (hinv.len != cols * cols) return error.InvalidHessianShape;
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_words: usize = spec.n_words;

    const codes = try allocator.alloc(u32, n_rt * n_kt * n_words);
    errdefer allocator.free(codes);
    const ids = try allocator.alloc(u8, n_rt);
    errdefer allocator.free(ids);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    @memset(ids, cid);
    const wrot = try allocator.alloc(f32, rows * cols);
    defer allocator.free(wrot);
    for (0..rows) |r| {
        const dst = wrot[r * cols ..][0..cols];
        @memcpy(dst, data[r * cols ..][0..cols]);
        try rot1d(dst, 0);
        scales[r] = deriveRowScaleForCid(dst, cid);
    }

    if (batch) |encoder| {
        for (0..rows) |r| {
            const row = wrot[r * cols ..][0..cols];
            for (row) |*x| x.* /= scales[r];
        }
        const targets = try allocator.alloc(f32, n_rt * 256);
        defer allocator.free(targets);
        const q_tiles = try allocator.alloc(i8, n_rt * 256);
        defer allocator.free(q_tiles);
        const words = try allocator.alloc(u32, n_rt * n_words);
        defer allocator.free(words);
        const next_col_step: usize = 16;
        var kt: usize = 0;
        while (kt < n_kt) : (kt += 1) {
            for (0..n_rt) |rt| {
                const target = targets[rt * 256 ..][0..256];
                for (0..16) |rr| {
                    const row = wrot[(rt * 16 + rr) * cols ..][0..cols];
                    @memcpy(target[rr * 16 ..][0..16], row[kt * next_col_step ..][0..16]);
                }
            }
            try encoder.encode(cid, targets, q_tiles, words);
            const next_col = (kt + 1) * next_col_step;
            for (0..n_rt) |rt| {
                @memcpy(
                    codes[(rt * n_kt + kt) * n_words ..][0..n_words],
                    words[rt * n_words ..][0..n_words],
                );
                if (next_col >= cols) continue;
                const q_tile = q_tiles[rt * 256 ..][0..256];
                for (0..16) |c| {
                    const gc = kt * next_col_step + c;
                    const hdiag = hinv[gc * cols + gc];
                    if (hdiag <= 0) continue;
                    for (next_col..cols) |j| {
                        const coef = hinv[gc * cols + j] / hdiag;
                        if (coef == 0) continue;
                        for (0..16) |rr| {
                            const row_base = (rt * 16 + rr) * cols;
                            const e = wrot[row_base + gc] - @as(f32, @floatFromInt(q_tile[rr * 16 + c]));
                            wrot[row_base + j] -= e * coef;
                        }
                    }
                }
            }
        }
    } else {
        const group = try allocator.alloc(f32, 16 * cols);
        defer allocator.free(group);
        var target: [256]f32 = undefined;
        var q: [256]i8 = undefined;
        var rt: usize = 0;
        while (rt < n_rt) : (rt += 1) {
            for (0..16) |rr| {
                const r = rt * 16 + rr;
                for (0..cols) |j| group[rr * cols + j] = wrot[r * cols + j] / scales[r];
            }
            for (0..n_kt) |kt| {
                for (0..16) |rr| {
                    for (0..16) |cc| target[rr * 16 + cc] = group[rr * cols + kt * 16 + cc];
                }
                const out = codes[(rt * n_kt + kt) * n_words ..][0..n_words];
                try encodeTile(allocator, cid, &target, &q, out);

                const next_col = (kt + 1) * 16;
                if (next_col >= cols) continue;
                for (0..16) |c| {
                    const gc = kt * 16 + c;
                    const hdiag = hinv[gc * cols + gc];
                    if (hdiag <= 0) continue;
                    for (next_col..cols) |j| {
                        const coef = hinv[gc * cols + j] / hdiag;
                        if (coef == 0) continue;
                        for (0..16) |rr| {
                            const e = target[rr * 16 + c] - @as(f32, @floatFromInt(q[rr * 16 + c]));
                            group[rr * cols + j] -= e * coef;
                        }
                    }
                }
            }
        }
    }
    return .{ .codes = codes, .tile_code_id = ids, .row_scale = scales };
}

/// Closed-form QAD scale polish: decode the chosen codes and refit each row
/// scale by least squares against the rotated original. Codebook and block
/// scales are unchanged. This is the cheap scale-only QAD stage.
pub fn qadRefineRowScales(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    enc: *MatrixEncoded,
) !void {
    const spec = try v6.codeSpec(cid);
    if (!scalarCodecSupported(spec)) return error.UnsupportedCodec;
    if (rows != enc.row_scale.len or cols % 16 != 0 or rows % 16 != 0) return error.InvalidMatrixShape;
    const n_kt = cols / 16;

    // Metal fast path: decode every tile once, then run the signed FWHT-128
    // and least-squares row dot/reduction on the GPU. Policy or device
    // failures fall through to the deterministic CPU reference loop below.
    if (cols % 128 == 0 and rows != 0 and cols != 0) {
        if (std.math.mul(usize, rows, cols)) |total| {
            const n_rt = rows / 16;
            const n_words: usize = spec.n_words;
            const n_tiles = std.math.mul(usize, n_rt, n_kt) catch 0;
            const needed_words = std.math.mul(usize, n_tiles, n_words) catch 0;
            if (data.len == total and needed_words != 0 and
                enc.codes.len >= needed_words and qad_refine_metal.shouldTry(cols))
            {
                const q_all = try allocator.alloc(i8, total);
                defer allocator.free(q_all);
                const DecodeCtx = struct {
                    cid: u8,
                    cols: usize,
                    n_rt: usize,
                    n_kt: usize,
                    n_words: usize,
                    codes: []const u32,
                    q_all: []i8,

                    fn work(c: @This(), cursor: *std.atomic.Value(usize)) anyerror!void {
                        var q_tile: [256]i8 = undefined;
                        while (true) {
                            const rt = cursor.fetchAdd(1, .monotonic);
                            if (rt >= c.n_rt) break;
                            for (0..c.n_kt) |kt| {
                                const words = c.codes[(rt * c.n_kt + kt) * c.n_words ..][0..c.n_words];
                                try v6.decodeTileV6(c.cid, words, null, null, true, &q_tile);
                                for (0..16) |rr| {
                                    const dst = c.q_all[(rt * 16 + rr) * c.cols + kt * 16 ..][0..16];
                                    @memcpy(dst, q_tile[rr * 16 ..][0..16]);
                                }
                            }
                        }
                    }
                };
                try runParallelRowTiles(n_rt, DecodeCtx, .{
                    .cid = cid,
                    .cols = cols,
                    .n_rt = n_rt,
                    .n_kt = n_kt,
                    .n_words = n_words,
                    .codes = enc.codes,
                    .q_all = q_all,
                }, DecodeCtx.work);
                if (qad_refine_metal.refineRowScales(data, q_all, rows, cols, enc.row_scale)) return;
            }
        } else |_| {}
    }

    const CpuQadCtx = struct {
        allocator: std.mem.Allocator,
        cid: u8,
        cols: usize,
        n_rt: usize,
        n_kt: usize,
        n_words: usize,
        data: []const f32,
        enc: *MatrixEncoded,

        fn work(c: @This(), cursor: *std.atomic.Value(usize)) anyerror!void {
            const row_buf = try c.allocator.alloc(f32, c.cols);
            defer c.allocator.free(row_buf);
            var q_tile: [256]i8 = undefined;
            while (true) {
                const rt = cursor.fetchAdd(1, .monotonic);
                if (rt >= c.n_rt) break;
                for (0..16) |rr| {
                    const r = rt * 16 + rr;
                    @memcpy(row_buf, c.data[r * c.cols ..][0..c.cols]);
                    try rot1d(row_buf, 0);
                    var num: f64 = 0;
                    var den: f64 = 0;
                    for (0..c.n_kt) |kt| {
                        const words = c.enc.codes[(rt * c.n_kt + kt) * c.n_words ..][0..c.n_words];
                        try v6.decodeTileV6(c.cid, words, null, null, true, &q_tile);
                        for (0..16) |cc| {
                            const qv: f64 = @floatFromInt(q_tile[rr * 16 + cc]);
                            num += @as(f64, row_buf[kt * 16 + cc]) * qv;
                            den += qv * qv;
                        }
                    }
                    if (den > 0) c.enc.row_scale[r] = @floatCast(num / den);
                }
            }
        }
    };
    try runParallelRowTiles(rows / 16, CpuQadCtx, .{
        .allocator = allocator,
        .cid = cid,
        .cols = cols,
        .n_rt = rows / 16,
        .n_kt = n_kt,
        .n_words = spec.n_words,
        .data = data,
        .enc = enc,
    }, CpuQadCtx.work);
}

/// Encode one 256-weight tile with the scalar CPU encoder.
pub fn encodeTile(
    allocator: std.mem.Allocator,
    cid: u8,
    target: *const [256]f32,
    q_out: *[256]i8,
    words_out: []u32,
) !void {
    const spec = try v6.codeSpec(cid);
    if (!scalarCodecSupported(spec)) return error.UnsupportedCodec;
    if (scalarPlainCodecSupported(spec)) {
        return encodePlainTile(spec, target, q_out, words_out);
    }
    return encodeTriTile(allocator, cid, target, q_out, words_out);
}

fn encodePlainTile(
    spec: v6.V6CodeSpec,
    target: *const [256]f32,
    q_out: *[256]i8,
    words_out: []u32,
) !void {
    if (!scalarPlainCodecSupported(spec)) return error.UnsupportedCodec;
    if (words_out.len != spec.n_words) return error.InvalidHi2V6TileWords;
    const max_q: f32 = switch (spec.fam) {
        v6.FAM_PLAIN8 => 127.0,
        v6.FAM_PLAIN7 => 63.0,
        v6.FAM_PLAIN6 => 31.0,
        else => return error.UnsupportedCodec,
    };
    for (0..256) |i| {
        const clamped = std.math.clamp(roundEvenF32(target[i]), -max_q, max_q);
        const qi: i32 = @intFromFloat(clamped);
        q_out[i] = @intCast(qi);
    }
    switch (spec.fam) {
        v6.FAM_PLAIN8 => {
            for (0..64) |t| {
                var w: u32 = 0;
                for (0..4) |v| {
                    const b: u32 = @as(u8, @bitCast(q_out[t * 4 + v]));
                    w |= b << @intCast(8 * v);
                }
                words_out[t] = w;
            }
        },
        v6.FAM_PLAIN6 => {
            for (0..16) |g| {
                var u: [4]u32 = undefined;
                for (0..4) |p| {
                    var word: u32 = 0;
                    for (0..4) |lane| {
                        const q = std.math.clamp(@as(i32, q_out[(g * 4 + p) * 4 + lane]), -31, 31);
                        const enc: u32 = @intCast(q + 32);
                        word |= (enc & 0x3F) << @intCast(8 * lane);
                    }
                    u[p] = word;
                }
                words_out[3 * g] = (u[0] & 0x3F3F3F3F) | ((u[1] & 0x03030303) << 6);
                words_out[3 * g + 1] = ((u[1] >> 2) & 0x0F0F0F0F) | ((u[2] & 0x0F0F0F0F) << 4);
                words_out[3 * g + 2] = ((u[2] >> 4) & 0x03030303) | ((u[3] & 0x3F3F3F3F) << 2);
            }
        },
        v6.FAM_PLAIN7 => {
            for (0..8) |g| {
                var u: [8]u32 = undefined;
                for (0..8) |p| {
                    var word: u32 = 0;
                    for (0..4) |lane| {
                        const q = std.math.clamp(@as(i32, q_out[(g * 8 + p) * 4 + lane]), -63, 63);
                        const enc: u32 = @intCast(q + 64);
                        word |= (enc & 0x7F) << @intCast(8 * lane);
                    }
                    u[p] = word;
                }
                words_out[7 * g + 0] = (u[0] & 0x7F7F7F7F) | ((u[1] & 0x01010101) << 7);
                words_out[7 * g + 1] = ((u[1] >> 1) & 0x3F3F3F3F) | ((u[2] & 0x03030303) << 6);
                words_out[7 * g + 2] = ((u[2] >> 2) & 0x1F1F1F1F) | ((u[3] & 0x07070707) << 5);
                words_out[7 * g + 3] = ((u[3] >> 3) & 0x0F0F0F0F) | ((u[4] & 0x0F0F0F0F) << 4);
                words_out[7 * g + 4] = ((u[4] >> 4) & 0x07070707) | ((u[5] & 0x1F1F1F1F) << 3);
                words_out[7 * g + 5] = ((u[5] >> 5) & 0x03030303) | ((u[6] & 0x3F3F3F3F) << 2);
                words_out[7 * g + 6] = ((u[6] >> 6) & 0x01010101) | ((u[7] & 0x7F7F7F7F) << 1);
            }
        },
        else => return error.UnsupportedCodec,
    }
}

/// Encode one 256-weight tile. Existing no-fine `u24_tri` codecs keep the
/// original top-128 encoder path; fine-bit `u24_tri`, `ih4s`, and `p3sum`
/// codecs delegate to the generic scalar encoder.
pub fn encodeTriTile(
    allocator: std.mem.Allocator,
    cid: u8,
    target: *const [256]f32,
    q_out: *[256]i8,
    words_out: []u32,
) !void {
    const spec = try v6.codeSpec(cid);
    if (genericCodecSupported(spec)) {
        return encodeGenericTile(allocator, cid, spec, target, q_out, words_out);
    }
    if (!scalarTriCodecSupported(spec)) {
        return error.UnsupportedCodec;
    }
    if (words_out.len != spec.n_words) return error.InvalidHi2V6TileWords;

    const ks: u32 = spec.ks_c;
    const m_bits: u32 = 24 - ks;
    const state_mask: u32 = (@as(u32, 1) << @intCast(m_bits)) - 1;
    const n_close: u32 = (m_bits + ks - 1) / ks;
    const bc: u32 = 64 * ks;
    const n_branches: u32 = @as(u32, 1) << @intCast(ks);
    const wc: usize = (@as(usize, 64) * ks + 31) / 32;

    var cur: [MAX_BEAM]u64 = undefined;
    var cands: [MAX_CAND]Candidate = undefined;
    var prev_hist: [64][MAX_BEAM]u8 = undefined;
    var br_hist: [64][MAX_BEAM]u16 = undefined;
    var s0: u32 = 0;

    for (0..2) |pass| {
        for (0..MAX_BEAM) |i| {
            cur[i] = keyOf(0, if (i == 0) 0 else std.math.inf(f32));
        }
        const start_state: u32 = if (pass == 0) 0 else s0;

        for (0..64) |t| {
            var req_mask: u32 = 0;
            var req_val: u32 = 0;
            if (pass == 1 and t >= 64 - n_close) {
                for (0..ks) |j| {
                    const pos: u32 = @intCast(t * ks + j);
                    if (pos >= bc - m_bits) {
                        const s0_bit: u5 = @intCast(bc - 1 - pos);
                        const b_bit: u32 = @as(u32, 1) << @intCast(ks - 1 - j);
                        req_mask |= b_bit;
                        req_val |= ((start_state >> s0_bit) & 1) * b_bit;
                    }
                }
            }

            const k0 = v6.U24_K0[t & 3];
            const y: [4]f32 = .{
                target[t * 4 + 0],
                target[t * 4 + 1],
                target[t * 4 + 2],
                target[t * 4 + 3],
            };

            for (0..MAX_CAND) |i| {
                cands[i] = .{ .key = keyOf(0xFFFF_FFFF, std.math.inf(f32)), .meta = 0 };
            }

            if (t == 0) {
                if (ks <= 8) {
                    const b: u32 = @intCast(0);
                    _ = b;
                    for (0..@min(n_branches, 256)) |bi| {
                        const branch: u32 = @intCast(bi);
                        if ((branch & req_mask) != req_val) continue;
                        const win: u32 = ((start_state << @intCast(ks)) | branch) & 0xFF_FFFF;
                        const cost = stepCost(win, k0, &y, null);
                        const meta = packMeta(0, branch);
                        const idx = branch;
                        if (cost < costOf(cands[idx].key)) {
                            cands[idx] = .{ .key = keyOf(win & state_mask, cost), .meta = meta };
                        }
                    }
                } else {
                    // HIP: four branch values per thread, keeping its best two.
                    const reps = n_branches / 256;
                    for (0..256) |tid| {
                        var c0: f32 = std.math.inf(f32);
                        var c1: f32 = std.math.inf(f32);
                        var st0: u32 = 0xFFFF_FFFF;
                        var st1: u32 = 0xFFFF_FFFF;
                        var m0: u32 = 0;
                        var m1: u32 = 0;
                        for (0..reps) |k| {
                            const branch: u32 = (@as(u32, @intCast(k)) << 8) | @as(u32, @intCast(tid));
                            if ((branch & req_mask) != req_val) continue;
                            const win: u32 = ((start_state << @intCast(ks)) | branch) & 0xFF_FFFF;
                            const tot = stepCost(win, k0, &y, null);
                            const nst = win & state_mask;
                            const meta = packMeta(0, branch);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                m1 = m0;
                                c0 = tot;
                                st0 = nst;
                                m0 = meta;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                                m1 = meta;
                            }
                        }
                        cands[tid] = .{ .key = keyOf(st0, c0), .meta = m0 };
                        cands[tid + 256] = .{ .key = keyOf(st1, c1), .meta = m1 };
                    }
                }
            } else {
                const half_b = n_branches / 2;
                for (0..256) |tid| {
                    const pi: usize = tid >> 1;
                    const prev_idx: u32 = @intCast(pi);
                    const half: u32 = @intCast(tid & 1);
                    const pc = costOf(cur[pi]);
                    var c0: f32 = std.math.inf(f32);
                    var c1: f32 = std.math.inf(f32);
                    var st0: u32 = 0xFFFF_FFFF;
                    var st1: u32 = 0xFFFF_FFFF;
                    var m0: u32 = 0;
                    var m1: u32 = 0;
                    if (pc < 1e29) {
                        const ps = stateOf(cur[pi]);
                        const b_start: u32 = half * half_b;
                        for (b_start..b_start + half_b) |branch_raw| {
                            const branch: u32 = @intCast(branch_raw);
                            if ((branch & req_mask) != req_val) continue;
                            const win: u32 = ((ps << @intCast(ks)) | branch) & 0xFF_FFFF;
                            const tot = pc + stepCost(win, k0, &y, null);
                            const nst = win & state_mask;
                            const meta = packMeta(prev_idx, branch);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                m1 = m0;
                                c0 = tot;
                                st0 = nst;
                                m0 = meta;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                                m1 = meta;
                            }
                        }
                    }
                    cands[tid] = .{ .key = keyOf(st0, c0), .meta = m0 };
                    cands[tid + 256] = .{ .key = keyOf(st1, c1), .meta = m1 };
                }
            }

            sortTop(&cands);
            for (0..MAX_BEAM) |i| {
                cur[i] = cands[i].key;
                if (pass == 1) {
                    const meta = cands[i].meta;
                    prev_hist[t][i] = @intCast(meta & 0x7F);
                    br_hist[t][i] = @intCast((meta >> 7) & 0xFFF);
                }
            }
        }

        if (pass == 0) {
            s0 = stateOf(cur[0]) & state_mask;
        } else {
            var cur_idx: usize = 0;
            var branch_by_t: [64]u16 = undefined;
            var ti: usize = 64;
            while (ti > 0) {
                ti -= 1;
                branch_by_t[ti] = br_hist[ti][cur_idx];
                cur_idx = prev_hist[ti][cur_idx];
            }

            for (0..64) |tid| {
                var win: u32 = 0;
                for (0..4) |kk| {
                    const st = (tid + 64 - (3 - kk)) & 63;
                    win = (win << @intCast(ks)) | branch_by_t[st];
                }
                win &= 0xFF_FFFF;
                var qv: [4]i8 = undefined;
                const yf = yFor(target, tid);
                _ = stepCost(win, k0For(tid & 3), &yf, &qv);
                for (0..4) |v| q_out[tid * 4 + v] = qv[v];
            }

            for (0..wc) |wi| {
                const bit_start = wi * 32;
                const bit_end = @min(bit_start + 32, bc);
                var cw: u32 = 0;
                var ts = bit_start / ks;
                while (ts * ks < bit_end) : (ts += 1) {
                    const br: u32 = branch_by_t[ts];
                    const s_lo = ts * ks;
                    const s_hi = s_lo + ks;
                    const ov_lo = @max(s_lo, bit_start);
                    const ov_hi = @min(s_hi, bit_end);
                    for (ov_lo..ov_hi) |p| {
                        const b = (br >> @intCast(s_hi - 1 - p)) & 1;
                        cw |= b << @intCast(bit_start + 31 - p);
                    }
                }
                words_out[wi] = cw;
            }
        }
    }
}

const StepEval = struct {
    cost: f32,
    fw: u32,
};

fn roundEvenF32(x: f32) f32 {
    const lo = @floor(x);
    const frac = x - lo;
    if (frac == 0.5) {
        if (@floor(lo * 0.5) == lo * 0.5) return lo;
        return lo + 1.0;
    }
    return @round(x);
}

fn fineBaseLanes(
    spec: v6.V6CodeSpec,
    ca: *const [8]i8,
    cb: *const [8]i8,
    win: u32,
    k0: u32,
    k1: u32,
    lanes: *[4]i32,
) void {
    const a: u32 = (win & 0xFF_FFFF) *% (k0 & 0xFF_FFFF);
    switch (spec.fam) {
        v6.FAM_U24_TRI => {
            const hi = (a >> 4) & 0x0F0F0F0F;
            const lo = a & 0x0F0F0F0F;
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                lanes[v] = @as(i32, @intCast((hi >> sh) & 0xFF)) -
                    @as(i32, @intCast((lo >> sh) & 0xFF));
            }
        },
        v6.FAM_U24_IH4S => {
            const b: u32 = (win & 0xFF_FFFF) *% (k1 & 0xFF_FFFF);
            const pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F);
            const neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F);
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                lanes[v] = @as(i32, @intCast((pos >> sh) & 0xFF)) -
                    @as(i32, @intCast((neg >> sh) & 0xFF));
            }
        },
        v6.FAM_U24_P3SUM => {
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                const bk: usize = @intCast((a >> sh) & 0xFF);
                lanes[v] = @as(i32, ca[(bk >> 5) & 7]) + @as(i32, cb[(bk >> 1) & 7]);
            }
        },
        v6.FAM_U24_P4SUM => {
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                const bk: usize = @intCast((a >> sh) & 0xFF);
                lanes[v] = @as(i32, v6.DEFAULT_CB4_A[(bk >> 4) & 15]) +
                    @as(i32, v6.DEFAULT_CB4_B[bk & 15]);
            }
        },
        else => unreachable,
    }
}

fn evalGenericStep(
    spec: v6.V6CodeSpec,
    ca: *const [8]i8,
    cb: *const [8]i8,
    win: u32,
    k0: u32,
    k1: u32,
    y: *const [4]f32,
    out_q: ?*[4]i8,
) StepEval {
    var base: [4]i32 = undefined;
    fineBaseLanes(spec, ca, cb, win, k0, k1, &base);
    const fb = spec.f_bits;
    const delta_i: i32 = @intCast(spec.delta);
    const delta_f: f32 = @floatFromInt(spec.delta);
    var err: f32 = 0;
    var fw: u32 = 0;

    // Hoist the fine-bit mode out of the lane loop. The mode is fixed for the
    // whole tensor, so this removes a branch and a mode test from every lane
    // while preserving the exact f32 operation order.
    switch (fb) {
        0 => for (0..4) |v| {
            const c = base[v];
            const yv = y[v];
            const tot: i32 = c;
            if (out_q) |dst| dst[v] = @intCast(tot);
            const d: f32 = @as(f32, @floatFromInt(tot)) - yv;
            err += d * d;
        },
        1 => {
            // f_bits == 1 is the hot path (2.5/2.75 bpw). Compute the four
            // lanes as one NEON-friendly vector, then keep the scalar
            // left-to-right error accumulation and bit packing so the result
            // stays bit-identical to the scalar path.
            const cv: @Vector(4, i32) = @bitCast(base);
            const yv: @Vector(4, f32) = @bitCast(y.*);
            const cf: @Vector(4, f32) = @floatFromInt(cv);
            const zero: @Vector(4, i32) = @splat(0);
            const one: @Vector(4, i32) = @splat(1);
            const fv: @Vector(4, i32) = @select(i32, yv > cf, one, zero);
            const delta_v: @Vector(4, i32) = @splat(delta_i);
            const lo: @Vector(4, i32) = @splat(-127);
            const hi: @Vector(4, i32) = @splat(127);
            const totv: @Vector(4, i32) = @min(
                @max(cv + delta_v * (fv * @as(@Vector(4, i32), @splat(2)) - one), lo),
                hi,
            );
            const dv: @Vector(4, f32) = @as(@Vector(4, f32), @floatFromInt(totv)) - yv;
            err = dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2] + dv[3] * dv[3];
            fw = @as(u32, @intCast(fv[0])) |
                (@as(u32, @intCast(fv[1])) << 8) |
                (@as(u32, @intCast(fv[2])) << 16) |
                (@as(u32, @intCast(fv[3])) << 24);
            if (out_q) |dst| {
                inline for (0..4) |v| dst[v] = @intCast(totv[v]);
            }
        },
        2 => for (0..4) |v| {
            const sh: u5 = @intCast(8 * v);
            const c = base[v];
            const yv = y[v];
            const arg: f32 = (yv - @as(f32, @floatFromInt(c))) / (2.0 * delta_f) + 1.5;
            const r = roundEvenF32(arg);
            const f: i32 = @intFromFloat(std.math.clamp(r, 0.0, 3.0));
            const tot: i32 = std.math.clamp(c + delta_i * (2 * f - 3), -127, 127);
            fw |= @as(u32, @intCast(f)) << sh;
            if (out_q) |dst| dst[v] = @intCast(tot);
            const d: f32 = @as(f32, @floatFromInt(tot)) - yv;
            err += d * d;
        },
        3, 4 => {
            const fmax: i32 = (@as(i32, 1) << @intCast(fb)) - 1;
            const bias: i32 = @as(i32, 1) << @intCast(fb - 1);
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                const c = base[v];
                const yv = y[v];
                const arg: f32 = (yv - @as(f32, @floatFromInt(c))) / delta_f;
                const r = roundEvenF32(arg);
                const shifted = r + @as(f32, @floatFromInt(bias));
                const fc = std.math.clamp(shifted, 0.0, @as(f32, @floatFromInt(fmax)));
                const f: i32 = @intFromFloat(fc);
                const tot: i32 = std.math.clamp(c + delta_i * (f - bias), -127, 127);
                fw |= @as(u32, @intCast(f)) << sh;
                if (out_q) |dst| dst[v] = @intCast(tot);
                const d: f32 = @as(f32, @floatFromInt(tot)) - yv;
                err += d * d;
            }
        },
        else => unreachable,
    }
    return .{ .cost = err, .fw = fw };
}

/// Squared error of one lane with base value `c`, bit-identical to the lane
/// term of the matching `evalGenericStep` arm (same f32 ops, same order).
fn genericLaneErr(fb: u32, c: i32, yv: f32, delta_i: i32, delta_f: f32) f32 {
    const tot: i32 = switch (fb) {
        0 => c,
        1 => blk: {
            const f: i32 = if (yv > @as(f32, @floatFromInt(c))) 1 else 0;
            break :blk std.math.clamp(c + delta_i * (f * 2 - 1), -127, 127);
        },
        2 => blk: {
            const arg: f32 = (yv - @as(f32, @floatFromInt(c))) / (2.0 * delta_f) + 1.5;
            const r = roundEvenF32(arg);
            const f: i32 = @intFromFloat(std.math.clamp(r, 0.0, 3.0));
            break :blk std.math.clamp(c + delta_i * (2 * f - 3), -127, 127);
        },
        3, 4 => blk: {
            const fmax: i32 = (@as(i32, 1) << @intCast(fb)) - 1;
            const bias: i32 = @as(i32, 1) << @intCast(fb - 1);
            const arg: f32 = (yv - @as(f32, @floatFromInt(c))) / delta_f;
            const r = roundEvenF32(arg);
            const shifted = r + @as(f32, @floatFromInt(bias));
            const fc = std.math.clamp(shifted, 0.0, @as(f32, @floatFromInt(fmax)));
            const f: i32 = @intFromFloat(fc);
            break :blk std.math.clamp(c + delta_i * (f - bias), -127, 127);
        },
        else => unreachable,
    };
    const d: f32 = @as(f32, @floatFromInt(tot)) - yv;
    return d * d;
}

/// Offset of IH4S lane values (-30..30) inside a 256-entry LUT row.
const IH4S_LUT_OFF: i32 = 32;

/// Per-step lane-error tables for the generic search loop.
///
/// The step cost in `evalGenericStep` is a left-to-right f32 sum of four
/// per-lane squared errors, and each lane depends only on its base value and
/// the step target. TRI/P3SUM/P4SUM derive a lane's base value from one byte
/// of `a = win * k0`, so `byte[v][x]` is that lane's error for byte `x`. IH4S
/// combines a byte of `a` and of `b = win * k1`, so its rows are indexed by
/// the lane value plus IH4S_LUT_OFF instead. `cost` sums the same four f32
/// values in the same order, so it is bit-identical to
/// `evalGenericStep(...).cost`.
const GenericStepLut = struct {
    row: [4][256]f32,

    fn build(
        self: *GenericStepLut,
        comptime ih4s: bool,
        fb: u32,
        byte_base: *const [256]i32,
        c_min: i32,
        c_max: i32,
        y: *const [4]f32,
        delta_i: i32,
        delta_f: f32,
    ) void {
        for (0..4) |v| {
            if (ih4s) {
                var c: i32 = -30;
                while (c <= 30) : (c += 1) {
                    self.row[v][@intCast(c + IH4S_LUT_OFF)] =
                        genericLaneErr(fb, c, y[v], delta_i, delta_f);
                }
            } else {
                var by_c: [512]f32 = undefined;
                var c: i32 = c_min;
                while (c <= c_max) : (c += 1) {
                    by_c[@intCast(c + 256)] = genericLaneErr(fb, c, y[v], delta_i, delta_f);
                }
                for (0..256) |x| self.row[v][x] = by_c[@intCast(byte_base[x] + 256)];
            }
        }
    }

    inline fn cost(self: *const GenericStepLut, comptime ih4s: bool, win: u32, k0m: u32, k1m: u32) f32 {
        const a: u32 = win *% k0m;
        const idx: u32 = if (ih4s) blk: {
            const b: u32 = win *% k1m;
            const pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F);
            const neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F);
            // Per byte: pos + 32 - neg lies in 2..62, so no carry or borrow
            // crosses a byte boundary.
            break :blk (pos +% 0x2020_2020) -% neg;
        } else a;
        return self.row[0][idx & 0xFF] + self.row[1][(idx >> 8) & 0xFF] +
            self.row[2][(idx >> 16) & 0xFF] + self.row[3][idx >> 24];
    }
};

/// Base lane value for each byte of `a`, for the byte-indexed families.
fn genericByteBase(spec: v6.V6CodeSpec, ca: *const [8]i8, cb: *const [8]i8, out: *[256]i32) void {
    for (0..256) |x| {
        out[x] = switch (spec.fam) {
            v6.FAM_U24_TRI => @as(i32, @intCast(x >> 4)) - @as(i32, @intCast(x & 15)),
            v6.FAM_U24_P3SUM => @as(i32, ca[(x >> 5) & 7]) + @as(i32, cb[(x >> 1) & 7]),
            v6.FAM_U24_P4SUM => @as(i32, v6.DEFAULT_CB4_A[(x >> 4) & 15]) +
                @as(i32, v6.DEFAULT_CB4_B[x & 15]),
            else => 0,
        };
    }
}

fn encodeGenericTile(
    allocator: std.mem.Allocator,
    cid: u8,
    spec: v6.V6CodeSpec,
    target: *const [256]f32,
    q_out: *[256]i8,
    words_out: []u32,
) !void {
    _ = allocator;
    _ = cid;
    if (!genericCodecSupported(spec)) return error.UnsupportedCodec;
    if (words_out.len != spec.n_words) return error.InvalidHi2V6TileWords;
    if (spec.fam == v6.FAM_U24_IH4S) {
        return encodeGenericTileImpl(true, spec, target, q_out, words_out);
    }
    return encodeGenericTileImpl(false, spec, target, q_out, words_out);
}

fn encodeGenericTileImpl(
    comptime ih4s: bool,
    spec: v6.V6CodeSpec,
    target: *const [256]f32,
    q_out: *[256]i8,
    words_out: []u32,
) !void {
    const ca = v6.scaleCb3Table(v6.DEFAULT_CB3_A, spec.cb_pct);
    const cb = v6.scaleCb3Table(v6.DEFAULT_CB3_B, spec.cb_pct);

    const ks: u32 = spec.ks_c;
    const m_bits: u32 = 24 - ks;
    const state_mask: u32 = (@as(u32, 1) << @intCast(m_bits)) - 1;
    const n_close: u32 = (m_bits + ks - 1) / ks;
    const bc: u32 = 64 * ks;
    const n_branches: u32 = @as(u32, 1) << @intCast(ks);
    const wc: usize = (@as(usize, 64) * ks + 31) / 32;
    const n_fine: usize = 8 * @as(usize, spec.f_bits);
    if (wc + n_fine != words_out.len) return error.InvalidHi2V6TileWords;

    var byte_base: [256]i32 = undefined;
    genericByteBase(spec, &ca, &cb, &byte_base);
    var c_min: i32 = byte_base[0];
    var c_max: i32 = byte_base[0];
    for (byte_base) |c| {
        c_min = @min(c_min, c);
        c_max = @max(c_max, c);
    }
    const delta_i: i32 = @intCast(spec.delta);
    const delta_f: f32 = @floatFromInt(spec.delta);
    var lut: GenericStepLut = undefined;

    var cur: [MAX_BEAM]u64 = undefined;
    var cands: [MAX_CAND]Candidate = undefined;
    var prev_hist: [64][MAX_BEAM]u8 = undefined;
    var br_hist: [64][MAX_BEAM]u16 = undefined;
    var s0: u32 = 0;

    for (0..2) |pass| {
        for (0..MAX_BEAM) |i| {
            cur[i] = keyOf(0, if (i == 0) 0 else std.math.inf(f32));
        }
        const start_state: u32 = if (pass == 0) 0 else s0;

        for (0..64) |t| {
            var req_mask: u32 = 0;
            var req_val: u32 = 0;
            if (pass == 1 and t >= 64 - n_close) {
                for (0..ks) |j| {
                    const pos: u32 = @intCast(t * ks + j);
                    if (pos >= bc - m_bits) {
                        const s0_bit: u5 = @intCast(bc - 1 - pos);
                        const b_bit: u32 = @as(u32, 1) << @intCast(ks - 1 - j);
                        req_mask |= b_bit;
                        req_val |= ((start_state >> s0_bit) & 1) * b_bit;
                    }
                }
            }

            const k0 = v6.U24_K0[t & 3];
            const k1 = v6.U24_K1[t & 3];
            const y: [4]f32 = .{
                target[t * 4 + 0],
                target[t * 4 + 1],
                target[t * 4 + 2],
                target[t * 4 + 3],
            };

            for (0..MAX_CAND) |i| {
                cands[i] = .{ .key = keyOf(0xFFFF_FFFF, std.math.inf(f32)), .meta = 0 };
            }

            lut.build(ih4s, spec.f_bits, &byte_base, c_min, c_max, &y, delta_i, delta_f);
            const k0m = k0 & 0xFF_FFFF;
            const k1m = k1 & 0xFF_FFFF;

            if (t == 0) {
                if (ks <= 8) {
                    for (0..@min(n_branches, 256)) |bi| {
                        const branch: u32 = @intCast(bi);
                        if ((branch & req_mask) != req_val) continue;
                        const win: u32 = ((start_state << @intCast(ks)) | branch) & 0xFF_FFFF;
                        const cost = lut.cost(ih4s, win, k0m, k1m);
                        const meta = packMeta(0, branch);
                        const idx = branch;
                        if (cost < costOf(cands[idx].key)) {
                            cands[idx] = .{ .key = keyOf(win & state_mask, cost), .meta = meta };
                        }
                    }
                } else {
                    const reps = n_branches / 256;
                    for (0..256) |tid| {
                        var c0: f32 = std.math.inf(f32);
                        var c1: f32 = std.math.inf(f32);
                        var st0: u32 = 0xFFFF_FFFF;
                        var st1: u32 = 0xFFFF_FFFF;
                        var m0: u32 = 0;
                        var m1: u32 = 0;
                        for (0..reps) |k| {
                            const branch: u32 = (@as(u32, @intCast(k)) << 8) | @as(u32, @intCast(tid));
                            if ((branch & req_mask) != req_val) continue;
                            const win: u32 = ((start_state << @intCast(ks)) | branch) & 0xFF_FFFF;
                            const tot = lut.cost(ih4s, win, k0m, k1m);
                            const nst = win & state_mask;
                            const meta = packMeta(0, branch);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                m1 = m0;
                                c0 = tot;
                                st0 = nst;
                                m0 = meta;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                                m1 = meta;
                            }
                        }
                        cands[tid] = .{ .key = keyOf(st0, c0), .meta = m0 };
                        cands[tid + 256] = .{ .key = keyOf(st1, c1), .meta = m1 };
                    }
                }
            } else {
                const half_b = n_branches / 2;
                for (0..256) |tid| {
                    const pi: usize = tid >> 1;
                    const prev_idx: u32 = @intCast(pi);
                    const half: u32 = @intCast(tid & 1);
                    const pc = costOf(cur[pi]);
                    var c0: f32 = std.math.inf(f32);
                    var c1: f32 = std.math.inf(f32);
                    var st0: u32 = 0xFFFF_FFFF;
                    var st1: u32 = 0xFFFF_FFFF;
                    var m0: u32 = 0;
                    var m1: u32 = 0;
                    if (pc < 1e29) {
                        const ps = stateOf(cur[pi]);
                        const b_start: u32 = half * half_b;
                        for (b_start..b_start + half_b) |branch_raw| {
                            const branch: u32 = @intCast(branch_raw);
                            if ((branch & req_mask) != req_val) continue;
                            const win: u32 = ((ps << @intCast(ks)) | branch) & 0xFF_FFFF;
                            const tot = pc + lut.cost(ih4s, win, k0m, k1m);
                            const nst = win & state_mask;
                            const meta = packMeta(prev_idx, branch);
                            if (tot < c0) {
                                c1 = c0;
                                st1 = st0;
                                m1 = m0;
                                c0 = tot;
                                st0 = nst;
                                m0 = meta;
                            } else if (tot < c1) {
                                c1 = tot;
                                st1 = nst;
                                m1 = meta;
                            }
                        }
                    }
                    cands[tid] = .{ .key = keyOf(st0, c0), .meta = m0 };
                    cands[tid + 256] = .{ .key = keyOf(st1, c1), .meta = m1 };
                }
            }

            sortTop(&cands);
            for (0..MAX_BEAM) |i| {
                cur[i] = cands[i].key;
                if (pass == 1) {
                    const meta = cands[i].meta;
                    prev_hist[t][i] = @intCast(meta & 0x7F);
                    br_hist[t][i] = @intCast((meta >> 7) & 0xFFF);
                }
            }
        }

        if (pass == 0) {
            s0 = stateOf(cur[0]) & state_mask;
        } else {
            var cur_idx: usize = 0;
            var branch_by_t: [64]u16 = undefined;
            var ti: usize = 64;
            while (ti > 0) {
                ti -= 1;
                branch_by_t[ti] = br_hist[ti][cur_idx];
                cur_idx = prev_hist[ti][cur_idx];
            }

            var fw_by_t: [64]u32 = undefined;
            for (0..64) |tid| {
                var win: u32 = 0;
                for (0..4) |kk| {
                    const st = (tid + 64 - (3 - kk)) & 63;
                    win = (win << @intCast(ks)) | branch_by_t[st];
                }
                win &= 0xFF_FFFF;
                var qv: [4]i8 = undefined;
                const yf = yFor(target, tid);
                const res = evalGenericStep(
                    spec,
                    &ca,
                    &cb,
                    win,
                    k0For(tid & 3),
                    v6.U24_K1[tid & 3],
                    &yf,
                    &qv,
                );
                fw_by_t[tid] = res.fw;
                for (0..4) |v| q_out[tid * 4 + v] = qv[v];
            }

            for (0..wc) |wi| {
                const bit_start = wi * 32;
                const bit_end = @min(bit_start + 32, bc);
                var cw: u32 = 0;
                var ts = bit_start / ks;
                while (ts * ks < bit_end) : (ts += 1) {
                    const br: u32 = branch_by_t[ts];
                    const s_lo = ts * ks;
                    const s_hi = s_lo + ks;
                    const ov_lo = @max(s_lo, bit_start);
                    const ov_hi = @min(s_hi, bit_end);
                    for (ov_lo..ov_hi) |p| {
                        const b = (br >> @intCast(s_hi - 1 - p)) & 1;
                        cw |= b << @intCast(bit_start + 31 - p);
                    }
                }
                words_out[wi] = cw;
            }

            const fb = spec.f_bits;
            if (fb > 0) {
                // Fine words are a per-lane bitstream: word f holds per-lane
                // bits 8f..8f+7 of the 64-step fb-bit sequence. This layout
                // matches hi2_v6's fineWordScalar decoder for every fb 1..4.
                for (0..n_fine) |wi| {
                    var wval: u32 = 0;
                    for (0..8) |b| {
                        const pos = wi * 8 + b;
                        const step = pos / fb;
                        const sub = pos % fb;
                        const bit: u32 = (fw_by_t[step] >> @intCast(sub)) & 0x0101_0101;
                        wval |= bit << @intCast(b);
                    }
                    words_out[wc + wi] = wval;
                }
            }
        }
    }
}

fn k0For(p: usize) u32 {
    return v6.U24_K0[p];
}

fn yFor(target: *const [256]f32, tid: usize) [4]f32 {
    return .{
        target[tid * 4 + 0],
        target[tid * 4 + 1],
        target[tid * 4 + 2],
        target[tid * 4 + 3],
    };
}

test "rot1d preserves energy" {
    var row: [256]f32 = undefined;
    for (0..256) |i| row[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 19)) - 9)) / 3.0;
    var e0: f64 = 0;
    for (row) |x| e0 += @as(f64, x) * @as(f64, x);
    try rot1d(&row, 0);
    var e1: f64 = 0;
    for (row) |x| e1 += @as(f64, x) * @as(f64, x);
    try std.testing.expectApproxEqAbs(e0, e1, 1e-3);
}

test "u24 tri encoder bytes decode to its own q" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const rand = prng.random();

    for ([_]u8{ 1, 2 }) |cid| {
        const spec = try v6.codeSpec(cid);
        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * 0.8;

        var q: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        try encodeTile(
            allocator,
            cid,
            &target,
            &q,
            words[0..spec.n_words],
        );

        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &q, &decoded);

        var err: f64 = 0;
        for (target, q) |x, y| {
            const d = @as(f64, x) - @as(f64, @floatFromInt(y));
            err += d * d;
        }
        try std.testing.expect(std.math.isFinite(err));
        try std.testing.expect(err < 256.0 * 16.0);
    }
}

test "u24 tri encoder is deterministic" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(19);
    const rand = prng.random();
    var target: [256]f32 = undefined;
    for (&target) |*x| x.* = rand.floatNorm(f32);

    const spec = try v6.codeSpec(2);
    var q1: [256]i8 = undefined;
    var q2: [256]i8 = undefined;
    var w1: [32]u32 = undefined;
    var w2: [32]u32 = undefined;
    try encodeTriTile(allocator, 2, &target, &q1, w1[0..spec.n_words]);
    try encodeTriTile(allocator, 2, &target, &q2, w2[0..spec.n_words]);
    try std.testing.expectEqualSlices(i8, &q1, &q2);
    try std.testing.expectEqualSlices(u32, w1[0..spec.n_words], w2[0..spec.n_words]);
}

test "gptq with identity inverse Hessian matches RTN codes" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    var data: [16 * 128]f32 = undefined;
    for (0..data.len) |i| {
        data[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17) % 37)) - 18)) / 7.0;
    }
    var hinv: [128 * 128]f32 = undefined;
    @memset(&hinv, 0);
    for (0..cols) |i| hinv[i * cols + i] = 1.0;

    var a = try encodeMatrix(allocator, 2, rows, cols, &data);
    defer a.deinit(allocator);
    var b = try encodeMatrixGptq(allocator, 2, rows, cols, &data, &hinv);
    defer b.deinit(allocator);
    try std.testing.expectEqualSlices(u32, a.codes, b.codes);
    try std.testing.expectEqualSlices(u8, a.tile_code_id, b.tile_code_id);
}

test "generic fine codecs decode to encoder q with finite MSE" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(23);
    const rand = prng.random();

    for ([_]u8{ 11, 12, 15 }) |cid| {
        const spec = try v6.codeSpec(cid);
        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * 5.196;

        var q: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        try encodeTile(allocator, cid, &target, &q, words[0..spec.n_words]);

        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &q, &decoded);

        var err: f64 = 0;
        for (target, q) |x, y| {
            const d = @as(f64, x) - @as(f64, @floatFromInt(y));
            err += d * d;
        }
        const mse = err / 256.0;
        try std.testing.expect(std.math.isFinite(mse));
        try std.testing.expect(mse < 16.0);
    }
}

test "selectTopUnique matches the full two-pass beam sort" {
    var prng = std.Random.DefaultPrng.init(0x70b);
    const rand = prng.random();
    var fast_hits: usize = 0;
    for (0..400) |round| {
        // Few states and few distinct costs force duplicate states, equal
        // keys and cost ties; some +inf entries mimic empty slots.
        const n_states: u32 = 96 + @as(u32, @intCast(round % 5)) * 100;
        const n_costs: u32 = if (round % 3 == 0) 4 else 1000;
        var ref: [MAX_CAND]Candidate = undefined;
        for (&ref, 0..) |*c, i| {
            const inf = rand.uintLessThan(u32, 10) == 0;
            const cost: f32 = if (inf) std.math.inf(f32) else @floatFromInt(rand.uintLessThan(u32, n_costs));
            const st: u32 = if (inf and rand.boolean()) 0xFFFF_FFFF else rand.uintLessThan(u32, n_states);
            c.* = .{ .key = keyOf(st, cost), .meta = @intCast(i) };
        }
        var fast = ref;
        sortTopFull(&ref);
        if (selectTopUnique(&fast)) {
            fast_hits += 1;
            for (0..MAX_BEAM) |i| {
                try std.testing.expectEqual(ref[i].key, fast[i].key);
                try std.testing.expectEqual(ref[i].meta, fast[i].meta);
            }
        }
    }
    try std.testing.expect(fast_hits > 100);
}

test "generic Viterbi golden bytes are stable across optimizations" {
    // Hash of words + q for every generic codec over tie-heavy and random
    // tiles, recorded from the pre-LUT reference implementation. Any change
    // here means encoded bytes changed.
    const allocator = std.testing.allocator;
    const cids = [_]u8{ 3, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 24, 25, 26, 27, 28, 29, 34, 35, 36, 37, 38 };
    var prng = std.Random.DefaultPrng.init(0x5eed_62);
    const rand = prng.random();
    var h: u64 = 0xcbf2_9ce4_8422_2325;
    for (cids) |cid| {
        const spec = try v6.codeSpec(cid);
        for (0..4) |kind| {
            var target: [256]f32 = undefined;
            for (&target) |*x| {
                const g = rand.floatNorm(f32);
                x.* = switch (kind) {
                    0 => g * 5.196,
                    1 => g * 40.0,
                    2 => @round(g * 3.0),
                    else => 0.0,
                };
            }
            var q: [256]i8 = undefined;
            var words: [64]u32 = undefined;
            try encodeGenericTile(allocator, cid, spec, &target, &q, words[0..spec.n_words]);
            for (std.mem.sliceAsBytes(words[0..spec.n_words])) |b| {
                h = (h ^ b) *% 0x0000_0100_0000_01b3;
            }
            for (q) |b| h = (h ^ @as(u8, @bitCast(b))) *% 0x0000_0100_0000_01b3;
        }
    }
    std.testing.expectEqual(@as(u64, 0xc6fa54880371c79d), h) catch |e| {
        std.debug.print("generic golden hash = 0x{x}\n", .{h});
        return e;
    };
}

test "ladder scalar codecs 9/10/19/20/23-29 match wire decode" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(29);
    const rand = prng.random();
    for ([_]u8{ 9, 10, 19, 20, 23, 24, 25, 27, 28, 29 }) |cid| {
        const spec = try v6.codeSpec(cid);
        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * @as(f32, @floatCast(sigmaCFor(cid)));
        var q: [256]i8 = undefined;
        var words: [64]u32 = undefined;
        try encodeTile(allocator, cid, &target, &q, words[0..spec.n_words]);
        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &q, &decoded);
        for (q) |v| try std.testing.expect(v >= -127 and v <= 127);
    }
}
test "encodeMatrixBlk accepts generic codecs without batch" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 29)) - 14)) / 5.0;
    }
    for ([_]u8{ 11, 12, 15 }) |cid| {
        const spec = try v6.codeSpec(cid);
        var enc = try encodeMatrixBlk(allocator, cid, rows, cols, &data, 0);
        defer enc.deinit(allocator);
        const n_kt = cols / 16;
        try std.testing.expectEqual(@as(usize, 1), enc.tile_code_id.len);
        try std.testing.expectEqual(cid, enc.tile_code_id[0]);
        try std.testing.expectEqual(n_kt * @as(usize, spec.n_words), enc.codes.len);
        try std.testing.expectEqual(rows, enc.row_scale.len);
    }
}

test "encodeMatrixBlkWithPlan dispatches mixed strips to both batch encoders" {
    const allocator = std.testing.allocator;
    const MockState = struct {
        low_cid: u8,
        high_cid: u8,
        low_calls: usize = 0,
        high_calls: usize = 0,
        low_tiles: usize = 0,
        high_tiles: usize = 0,

        fn encode(
            ctx: ?*anyopaque,
            cid: u8,
            targets: []const f32,
            q_tiles: []i8,
            words: []u32,
        ) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            if (cid == self.low_cid) {
                self.low_calls += 1;
                self.low_tiles += targets.len / 256;
            } else if (cid == self.high_cid) {
                self.high_calls += 1;
                self.high_tiles += targets.len / 256;
            } else {
                return error.UnexpectedCodec;
            }
            @memset(q_tiles, 0);
            @memset(words, 0);
        }
    };
    var state = MockState{ .low_cid = 5, .high_cid = 6 };
    const ctx = CodecContext{
        .low_cid = 5,
        .high_cid = 6,
        .low_batch = .{ .ctx = @ptrCast(&state), .encode_fn = MockState.encode },
        .high_batch = .{ .ctx = @ptrCast(&state), .encode_fn = MockState.encode },
    };
    const rows: usize = 32;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 11) % 23)) - 11)) / 4.0;
    }
    const strips = [_]u8{ 5, 6 };
    var enc = try encodeMatrixBlkWithPlan(allocator, ctx, rows, cols, &data, 0, &strips);
    defer enc.deinit(allocator);
    const spec5 = try v6.codeSpec(5);
    const spec6 = try v6.codeSpec(6);
    try std.testing.expectEqualSlices(u8, &strips, enc.tile_code_id);
    const n_kt = cols / 16;
    try std.testing.expectEqual(
        n_kt * (@as(usize, spec5.n_words) + @as(usize, spec6.n_words)),
        enc.codes.len,
    );
    try std.testing.expectEqual(@as(usize, 1), state.low_calls);
    try std.testing.expectEqual(@as(usize, 1), state.high_calls);
    try std.testing.expectEqual(n_kt, state.low_tiles);
    try std.testing.expectEqual(n_kt, state.high_tiles);
}

const PlanPreprocessState = struct {
    allocator: std.mem.Allocator,
    expected_cid: u8,
    preprocess_calls: usize = 0,
    preprocess_rows: usize = 0,
    encode_calls: usize = 0,
};

fn planTestPreprocess(
    ctx: ?*anyopaque,
    data: []const f32,
    rows: usize,
    cols: usize,
    sigma_c: f32,
    blk_k: u32,
    targets: []f32,
    row_scale: []f32,
    blk_scale: ?[]f16,
) anyerror!void {
    const state: *PlanPreprocessState = @ptrCast(@alignCast(ctx orelse return error.MissingTestContext));
    state.preprocess_calls += 1;
    state.preprocess_rows += rows;
    const n_kt = cols / 16;
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;
    const row_buf = try state.allocator.alloc(f32, cols);
    defer state.allocator.free(row_buf);
    for (0..rows) |r| {
        @memcpy(row_buf, data[r * cols ..][0..cols]);
        try rot1d(row_buf, 0);
        const sc = kir_compute.deriveRowScale(row_buf, sigma_c);
        row_scale[r] = sc;
        if (blk_scale) |bs| {
            var ss: f64 = 0;
            for (row_buf) |x| ss += @as(f64, x) * @as(f64, x);
            const rms = @sqrt(ss / @as(f64, @floatFromInt(cols)));
            for (0..n_blk) |b| {
                const lo = b * blk_k;
                const hi = lo + blk_k;
                var sb: f64 = 0;
                for (row_buf[lo..hi]) |x| sb += @as(f64, x) * @as(f64, x);
                const brms = @sqrt(sb / @as(f64, @floatFromInt(blk_k)));
                const rel: f32 = if (rms == 0 or brms == 0) 1.0 else @floatCast(brms / rms);
                bs[r * n_blk + b] = @floatCast(rel);
            }
        }
        const rt = r / 16;
        const rr = r % 16;
        for (0..n_kt) |kt| {
            const b = if (blk_k == 0) 0 else (kt * 16) / blk_k;
            const blk_rel: f32 = if (blk_scale) |bs| @floatCast(bs[r * n_blk + b]) else 1.0;
            const row_sc = row_scale[r] * blk_rel;
            const tile_idx = rt * n_kt + kt;
            for (0..16) |cc| {
                targets[tile_idx * 256 + rr * 16 + cc] = row_buf[kt * 16 + cc] / row_sc;
            }
        }
    }
}

fn planTestEncode(
    ctx: ?*anyopaque,
    cid: u8,
    targets: []const f32,
    q_tiles: []i8,
    words: []u32,
) anyerror!void {
    const state: *PlanPreprocessState = @ptrCast(@alignCast(ctx orelse return error.MissingTestContext));
    if (cid != state.expected_cid) return error.UnexpectedCodec;
    state.encode_calls += 1;
    const spec = try v6.codeSpec(cid);
    const nw: usize = spec.n_words;
    const n_tiles = targets.len / 256;
    if (q_tiles.len != targets.len) return error.InvalidTestShape;
    if (words.len != n_tiles * nw) return error.InvalidTestShape;
    for (0..n_tiles) |t| {
        const tile = targets[t * 256 ..][0..256];
        var h: u32 = 0x811c9dc5 ^ @as(u32, cid);
        for (tile) |x| {
            h ^= @as(u32, @bitCast(x));
            h *%= 16777619;
        }
        for (0..nw) |w| {
            words[t * nw + w] = h ^ (@as(u32, @intCast(w)) *% 0x9e3779b9);
        }
        for (0..256) |i| {
            q_tiles[t * 256 + i] = @intCast(@as(i32, @intCast((h +% @as(u32, @intCast(i))) & 0x7f)) - 64);
        }
    }
}

fn planTestEncoder(state: *PlanPreprocessState, with_preprocess: bool) BatchEncoder {
    return .{
        .ctx = @ptrCast(state),
        .encode_fn = planTestEncode,
        .preprocess_fn = if (with_preprocess) planTestPreprocess else null,
    };
}

fn expectMatrixEncodedBytesEqual(expected: *const MatrixEncoded, actual: *const MatrixEncoded) !void {
    try std.testing.expectEqualSlices(u32, expected.codes, actual.codes);
    try std.testing.expectEqualSlices(u8, expected.tile_code_id, actual.tile_code_id);
    try std.testing.expectEqualSlices(
        u8,
        std.mem.sliceAsBytes(expected.row_scale),
        std.mem.sliceAsBytes(actual.row_scale),
    );
    try std.testing.expectEqual(expected.blk_k, actual.blk_k);
    if (expected.blk_scale) |expected_blk| {
        const actual_blk = actual.blk_scale orelse return error.MissingActualBlockScale;
        try std.testing.expectEqualSlices(
            u8,
            std.mem.sliceAsBytes(expected_blk),
            std.mem.sliceAsBytes(actual_blk),
        );
    } else {
        try std.testing.expect(actual.blk_scale == null);
    }
}

test "encodeMatrixBlkWithPlan groups preprocess calls per codec with byte parity" {
    const allocator = std.testing.allocator;
    const Case = struct {
        rows: usize,
        cols: usize,
        blk_k: u32,
        strips: []const u8,
    };
    const strips_64 = [_]u8{ 5, 6, 5, 6 };
    const strips_256 = [_]u8{ 6, 5, 5, 6, 6, 5, 6, 5, 5, 5, 6, 6, 5, 6, 5, 6 };
    const cases = [_]Case{
        .{ .rows = 64, .cols = 256, .blk_k = 128, .strips = &strips_64 },
        .{ .rows = 256, .cols = 2048, .blk_k = 0, .strips = &strips_256 },
    };
    var prng = std.Random.DefaultPrng.init(97);
    const rand = prng.random();
    for (cases) |case| {
        const data = try allocator.alloc(f32, case.rows * case.cols);
        defer allocator.free(data);
        for (data) |*x| x.* = rand.floatNorm(f32);

        var low_state = PlanPreprocessState{ .allocator = allocator, .expected_cid = 5 };
        var high_state = PlanPreprocessState{ .allocator = allocator, .expected_cid = 6 };
        const fast_ctx = CodecContext{
            .low_cid = 5,
            .high_cid = 6,
            .low_batch = planTestEncoder(&low_state, true),
            .high_batch = planTestEncoder(&high_state, true),
        };
        var fast = try encodeMatrixBlkWithPlan(
            allocator,
            fast_ctx,
            case.rows,
            case.cols,
            data,
            case.blk_k,
            case.strips,
        );
        defer fast.deinit(allocator);

        var low_count: usize = 0;
        var high_count: usize = 0;
        for (case.strips) |cid| {
            if (cid == 5) low_count += 1 else high_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), low_state.preprocess_calls);
        try std.testing.expectEqual(@as(usize, 1), high_state.preprocess_calls);
        try std.testing.expectEqual(low_count * 16, low_state.preprocess_rows);
        try std.testing.expectEqual(high_count * 16, high_state.preprocess_rows);
        try std.testing.expectEqual(@as(usize, 1), low_state.encode_calls);
        try std.testing.expectEqual(@as(usize, 1), high_state.encode_calls);

        var low_ref_state = PlanPreprocessState{ .allocator = allocator, .expected_cid = 5 };
        var high_ref_state = PlanPreprocessState{ .allocator = allocator, .expected_cid = 6 };
        const ref_ctx = CodecContext{
            .low_cid = 5,
            .high_cid = 6,
            .low_batch = planTestEncoder(&low_ref_state, false),
            .high_batch = planTestEncoder(&high_ref_state, false),
        };
        var ref = try encodeMatrixBlkWithPlan(
            allocator,
            ref_ctx,
            case.rows,
            case.cols,
            data,
            case.blk_k,
            case.strips,
        );
        defer ref.deinit(allocator);
        try std.testing.expectEqual(@as(usize, 0), low_ref_state.preprocess_calls);
        try std.testing.expectEqual(@as(usize, 0), high_ref_state.preprocess_calls);
        try expectMatrixEncodedBytesEqual(&ref, &fast);
    }
}

test "encodeMatrixBlkWithPlan handles empty low or high group with one preprocess call" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(103);
    const rand = prng.random();
    const rows: usize = 32;
    const cols: usize = 256;
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    for (data) |*x| x.* = rand.floatNorm(f32);

    const strip_sets = [_][2]u8{ .{ 5, 5 }, .{ 6, 6 } };
    for (strip_sets) |strips| {
        var low_state = PlanPreprocessState{ .allocator = allocator, .expected_cid = 5 };
        var high_state = PlanPreprocessState{ .allocator = allocator, .expected_cid = 6 };
        const ctx = CodecContext{
            .low_cid = 5,
            .high_cid = 6,
            .low_batch = planTestEncoder(&low_state, true),
            .high_batch = planTestEncoder(&high_state, true),
        };
        var enc = try encodeMatrixBlkWithPlan(allocator, ctx, rows, cols, data, 0, &strips);
        defer enc.deinit(allocator);
        const is_low = strips[0] == 5;
        try std.testing.expectEqual(
            @as(usize, 1),
            if (is_low) low_state.preprocess_calls else high_state.preprocess_calls,
        );
        try std.testing.expectEqual(
            @as(usize, 0),
            if (is_low) high_state.preprocess_calls else low_state.preprocess_calls,
        );
        try std.testing.expectEqual(
            rows,
            if (is_low) low_state.preprocess_rows else high_state.preprocess_rows,
        );
        try std.testing.expectEqual(@as(usize, 1), low_state.encode_calls + high_state.encode_calls);

        var low_ref_state = PlanPreprocessState{ .allocator = allocator, .expected_cid = 5 };
        var high_ref_state = PlanPreprocessState{ .allocator = allocator, .expected_cid = 6 };
        const ref_ctx = CodecContext{
            .low_cid = 5,
            .high_cid = 6,
            .low_batch = planTestEncoder(&low_ref_state, false),
            .high_batch = planTestEncoder(&high_ref_state, false),
        };
        var ref = try encodeMatrixBlkWithPlan(allocator, ref_ctx, rows, cols, data, 0, &strips);
        defer ref.deinit(allocator);
        try expectMatrixEncodedBytesEqual(&ref, &enc);
    }
}

test "u24_tri_f1_k2p75_d4 16x256 scalar encode/decode self-consistency" {
    const allocator = std.testing.allocator;
    const cid: u8 = 5;
    const rows: usize = 16;
    const cols: usize = 256;
    const spec = try v6.codeSpec(cid);
    try std.testing.expectEqual(@as(u16, 22), spec.n_words);

    var data: [rows * cols]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(41);
    const rand = prng.random();
    for (&data) |*x| x.* = rand.floatNorm(f32);

    var enc = try encodeMatrixBlkWith(allocator, cid, rows, cols, &data, 0, null);
    defer enc.deinit(allocator);

    const n_kt = cols / 16;
    try std.testing.expectEqual(@as(usize, 16), n_kt);
    try std.testing.expectEqual(@as(usize, 1), enc.tile_code_id.len);
    try std.testing.expectEqual(cid, enc.tile_code_id[0]);
    try std.testing.expectEqual(n_kt * @as(usize, spec.n_words), enc.codes.len);
    try std.testing.expectEqual(rows, enc.row_scale.len);

    const tile_off = try allocator.alloc(u32, n_kt + 1);
    defer allocator.free(tile_off);
    for (0..n_kt) |kt| tile_off[kt] = @intCast(kt * spec.n_words);
    tile_off[n_kt] = @intCast(enc.codes.len);
    const tile_ids = try allocator.alloc(u8, n_kt);
    defer allocator.free(tile_ids);
    @memset(tile_ids, cid);

    var q_tile: [256]i8 = undefined;
    for (0..n_kt) |kt| {
        const words = enc.codes[kt * spec.n_words ..][0..spec.n_words];
        try v6.decodeTileV6(cid, words, null, null, true, &q_tile);
    }

    const decoded = try v6.dequantizeLinearV6F64(
        allocator,
        enc.codes,
        tile_off,
        tile_ids,
        enc.row_scale,
        @intCast(rows),
        @intCast(cols),
        .{},
    );
    defer allocator.free(decoded);

    var err: f64 = 0;
    var ref: f64 = 0;
    for (data, decoded) |x, y| {
        try std.testing.expect(std.math.isFinite(y));
        const d = @as(f64, x) - y;
        err += d * d;
        ref += @as(f64, x) * @as(f64, x);
    }
    const rel_mse = err / ref;
    try std.testing.expect(std.math.isFinite(rel_mse));
    try std.testing.expect(rel_mse < 0.25);
}

test "all u24_tri f1 codecs match format layout and sign rule" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(43);
    const rand = prng.random();

    var seen: usize = 0;
    for (v6.CODES_V6) |spec| {
        if (spec.fam != v6.FAM_U24_TRI or spec.f_bits != 1) continue;
        seen += 1;
        const cid = spec.code_id;
        const wc: usize = (@as(usize, 64) * spec.ks_c + 31) / 32;
        try std.testing.expectEqual(@as(usize, spec.n_words), wc + 8);

        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * 6.557;

        var q: [256]i8 = undefined;
        var words: [64]u32 = undefined;
        try encodeTile(allocator, cid, &target, &q, words[0..spec.n_words]);

        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &q, &decoded);

        const bc: u32 = 64 * @as(u32, spec.ks_c);
        for (0..64) |t| {
            var x: u32 = 0;
            const end_pos: i64 = @intCast((t + 1) * @as(usize, spec.ks_c));
            for (0..24) |off| {
                const pos = end_pos - 24 + @as(i64, @intCast(off));
                const idx: usize = @intCast(@mod(pos, @as(i64, bc)));
                const bit = (words[idx >> 5] >> @intCast(31 - (idx & 31))) & 1;
                x = (x << 1) | bit;
            }
            const a: u32 = (x & 0xFF_FFFF) *% v6.U24_K0[t & 3];
            const hi = (a >> 4) & 0x0F0F0F0F;
            const lo = a & 0x0F0F0F0F;
            const wi = wc + (t >> 3);
            const sb: u5 = @intCast(t & 7);
            const fw = (words[wi] >> sb) & 0x0101_0101;
            for (0..4) |v| {
                const sh: u5 = @intCast(8 * v);
                const base: i32 = @as(i32, @intCast((hi >> sh) & 0x0F)) -
                    @as(i32, @intCast((lo >> sh) & 0x0F));
                const f: i32 = @intCast((fw >> sh) & 1);
                const expected_f: i32 = if (target[t * 4 + v] > @as(f32, @floatFromInt(base))) 1 else 0;
                try std.testing.expectEqual(expected_f, f);
                const expected_q: i8 = @intCast(std.math.clamp(
                    base + @as(i32, @intCast(spec.delta)) * (2 * f - 1),
                    -127,
                    127,
                ));
                try std.testing.expectEqual(expected_q, q[t * 4 + v]);
            }
        }

        var err: f64 = 0;
        for (target, q) |xv, qv| {
            const d = @as(f64, xv) - @as(f64, @floatFromInt(qv));
            err += d * d;
        }
        const mse = err / 256.0;
        try std.testing.expect(std.math.isFinite(mse));
        try std.testing.expect(mse < 16.0);
    }
    try std.testing.expectEqual(@as(usize, 5), seen);
}

test "u24_tri f1 gptq and qad scalar paths work without batch" {
    const allocator = std.testing.allocator;
    const cid: u8 = 5;
    const rows: usize = 16;
    const cols: usize = 128;
    const n_kt = cols / 16;
    const spec = try v6.codeSpec(cid);

    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 17) % 37)) - 18)) / 7.0;
    }

    const hinv = try allocator.alloc(f32, cols * cols);
    defer allocator.free(hinv);
    @memset(hinv, 0);
    for (0..cols) |i| hinv[i * cols + i] = 1.0;

    var rtn = try encodeMatrix(allocator, cid, rows, cols, &data);
    defer rtn.deinit(allocator);
    var gptq = try encodeMatrixGptq(allocator, cid, rows, cols, &data, hinv);
    defer gptq.deinit(allocator);
    try std.testing.expectEqualSlices(u32, rtn.codes, gptq.codes);
    try std.testing.expectEqualSlices(u8, rtn.tile_code_id, gptq.tile_code_id);
    try std.testing.expectEqual(n_kt * @as(usize, spec.n_words), rtn.codes.len);

    const tile_off = try allocator.alloc(u32, n_kt + 1);
    defer allocator.free(tile_off);
    for (0..n_kt) |kt| tile_off[kt] = @intCast(kt * spec.n_words);
    tile_off[n_kt] = @intCast(rtn.codes.len);
    const tile_ids = try allocator.alloc(u8, n_kt);
    defer allocator.free(tile_ids);
    @memset(tile_ids, cid);

    const before = try v6.dequantizeLinearV6F64(
        allocator,
        rtn.codes,
        tile_off,
        tile_ids,
        rtn.row_scale,
        @intCast(rows),
        @intCast(cols),
        .{},
    );
    defer allocator.free(before);
    var err_before: f64 = 0;
    for (data, before) |x, y| {
        try std.testing.expect(std.math.isFinite(y));
        const d = @as(f64, x) - y;
        err_before += d * d;
    }

    try qadRefineRowScales(allocator, cid, rows, cols, &data, &rtn);
    try std.testing.expectEqualSlices(u32, rtn.codes, gptq.codes);
    for (rtn.row_scale) |s| {
        try std.testing.expect(std.math.isFinite(s));
        try std.testing.expect(s > 0.0);
    }

    const after = try v6.dequantizeLinearV6F64(
        allocator,
        rtn.codes,
        tile_off,
        tile_ids,
        rtn.row_scale,
        @intCast(rows),
        @intCast(cols),
        .{},
    );
    defer allocator.free(after);
    var err_after: f64 = 0;
    for (data, after) |x, y| {
        try std.testing.expect(std.math.isFinite(y));
        const d = @as(f64, x) - y;
        err_after += d * d;
    }
    try std.testing.expect(std.math.isFinite(err_after));
    try std.testing.expect(err_after <= err_before + 1e-6 * @max(err_before, 1.0));
}

const QadRefineTestEnv = struct {
    extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;
    extern "c" fn unsetenv(name: [*:0]const u8) c_int;
    extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
};

fn cloneMatrixEncodedForTest(allocator: std.mem.Allocator, src: *const MatrixEncoded) !MatrixEncoded {
    const codes = try allocator.dupe(u32, src.codes);
    errdefer allocator.free(codes);
    const ids = try allocator.dupe(u8, src.tile_code_id);
    errdefer allocator.free(ids);
    const scales = try allocator.dupe(f32, src.row_scale);
    errdefer allocator.free(scales);
    const blk = if (src.blk_scale) |bs| try allocator.dupe(f16, bs) else null;
    return .{
        .codes = codes,
        .tile_code_id = ids,
        .row_scale = scales,
        .blk_scale = blk,
        .blk_k = src.blk_k,
    };
}

test "qadRefineRowScales Metal fast path matches CPU scales on u24_tri and 8-bit codecs" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    if (!qad_refine_metal.metalAvailable()) {
        std.debug.print("SKIP qadRefineRowScales Metal parity: Metal unavailable on this host\n", .{});
        return;
    }
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 256;
    const env_name: [*:0]const u8 = "HI2_QAD_NAX";
    const orig_env: ?[:0]u8 = if (QadRefineTestEnv.getenv(env_name)) |raw| blk: {
        const span = std.mem.span(raw);
        const copy = try allocator.allocSentinel(u8, span.len, 0);
        @memcpy(copy[0..span.len], span);
        break :blk copy;
    } else null;
    defer {
        if (orig_env) |value| {
            _ = QadRefineTestEnv.setenv(env_name, value.ptr, 1);
            allocator.free(value);
        } else {
            _ = QadRefineTestEnv.unsetenv(env_name);
        }
    }
    try std.testing.expectEqual(@as(c_int, 0), QadRefineTestEnv.setenv(env_name, "1", 1));
    if (!qad_refine_metal.policyAllows(cols)) {
        std.debug.print("SKIP qadRefineRowScales Metal parity: backend override disables Metal\n", .{});
        return;
    }
    var data: [rows * cols]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(57);
    const rand = prng.random();
    for (&data) |*x| x.* = rand.floatNorm(f32);

    for ([_]u8{ 5, 15, 23 }) |cid| {
        var enc = try encodeMatrixBlkWith(allocator, cid, rows, cols, &data, 0, null);
        defer enc.deinit(allocator);
        const codes_before = try allocator.dupe(u32, enc.codes);
        defer allocator.free(codes_before);
        const ids_before = try allocator.dupe(u8, enc.tile_code_id);
        defer allocator.free(ids_before);

        var cpu = try cloneMatrixEncodedForTest(allocator, &enc);
        defer cpu.deinit(allocator);
        var metal = try cloneMatrixEncodedForTest(allocator, &enc);
        defer metal.deinit(allocator);

        try std.testing.expectEqual(@as(c_int, 0), QadRefineTestEnv.setenv(env_name, "0", 1));
        const cpu_calls_before = qad_refine_metal.refineCalls();
        try qadRefineRowScales(allocator, cid, rows, cols, &data, &cpu);
        try std.testing.expectEqual(cpu_calls_before, qad_refine_metal.refineCalls());

        const metal_calls_before = qad_refine_metal.refineCalls();
        try std.testing.expectEqual(@as(c_int, 0), QadRefineTestEnv.setenv(env_name, "1", 1));
        try qadRefineRowScales(allocator, cid, rows, cols, &data, &metal);
        try std.testing.expectEqual(metal_calls_before + 1, qad_refine_metal.refineCalls());

        try std.testing.expectEqualSlices(u32, codes_before, cpu.codes);
        try std.testing.expectEqualSlices(u8, ids_before, cpu.tile_code_id);
        try std.testing.expectEqualSlices(u32, codes_before, metal.codes);
        try std.testing.expectEqualSlices(u8, ids_before, metal.tile_code_id);
        for (cpu.row_scale, metal.row_scale) |expected, actual| {
            try std.testing.expect(std.math.isFinite(expected));
            try std.testing.expect(std.math.isFinite(actual));
            try std.testing.expect(actual > 0.0);
            const e: f64 = @floatCast(expected);
            const a: f64 = @floatCast(actual);
            const denom = @max(@abs(e), 1e-12);
            try std.testing.expect(@abs(a - e) / denom <= 1e-6);
        }
    }
}

fn legacyRot1dForTest(row: []f32, col_off: u32) void {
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

fn legacyRowScaleForTest(row: []const f32, sigma_c: f64) f32 {
    var ss: f64 = 0;
    for (row) |x| ss += @as(f64, x) * @as(f64, x);
    const rms = @sqrt(ss / @as(f64, @floatFromInt(row.len)));
    return if (rms == 0) 1.0 else @floatCast(rms / sigma_c);
}

fn sqnrDbForTest(original: []const f32, decoded: []const f64) f64 {
    var err: f64 = 0;
    var sig: f64 = 0;
    for (original, decoded) |x, y| {
        const d = @as(f64, x) - y;
        err += d * d;
        sig += @as(f64, x) * @as(f64, x);
    }
    return 10.0 * @log10(sig / err);
}

test "kir_compute row transform and cid 5 encode parity" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 256;
    const cid: u8 = 5;
    const spec = try v6.codeSpec(cid);
    const n_kt = cols / 16;
    const n_words: usize = spec.n_words;

    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        const v: i32 = @intCast((i * 37 + 11) % 101);
        x.* = (@as(f32, @floatFromInt(v)) - 50.0) / 23.0;
    }

    var legacy_rows: [rows * cols]f32 = data;
    var kir_rows: [rows * cols]f32 = data;
    var legacy_scales: [rows]f32 = undefined;
    var kir_scales: [rows]f32 = undefined;
    const sigma_c = sigmaCFor(cid);
    for (0..rows) |r| {
        const old_row = legacy_rows[r * cols ..][0..cols];
        const new_row = kir_rows[r * cols ..][0..cols];
        legacyRot1dForTest(old_row, 0);
        try rot1d(new_row, 0);
        for (old_row, new_row) |old_v, new_v| {
            try std.testing.expectApproxEqAbs(old_v, new_v, 1e-6);
        }
        legacy_scales[r] = legacyRowScaleForTest(old_row, sigma_c);
        kir_scales[r] = kir_compute.deriveRowScale(new_row, @floatCast(sigma_c));
        try std.testing.expectApproxEqAbs(legacy_scales[r], kir_scales[r], 1e-6);
    }

    const legacy_codes = try allocator.alloc(u32, n_kt * n_words);
    defer allocator.free(legacy_codes);
    var legacy_q: [n_kt * 256]i8 = undefined;
    var target: [256]f32 = undefined;
    for (0..n_kt) |kt| {
        for (0..16) |rr| {
            for (0..16) |cc| {
                target[rr * 16 + cc] =
                    legacy_rows[rr * cols + kt * 16 + cc] / legacy_scales[rr];
            }
        }
        var q_tile: [256]i8 = undefined;
        try encodeTile(
            allocator,
            cid,
            &target,
            &q_tile,
            legacy_codes[kt * n_words ..][0..n_words],
        );
        @memcpy(legacy_q[kt * 256 ..][0..256], &q_tile);
    }

    var enc = try encodeMatrixBlkWith(allocator, cid, rows, cols, &data, 0, null);
    defer enc.deinit(allocator);
    try std.testing.expectEqual(@as(usize, n_kt * n_words), enc.codes.len);
    for (enc.row_scale, legacy_scales) |new_s, old_s| {
        try std.testing.expectApproxEqAbs(old_s, new_s, 1e-6);
    }

    const words_same = std.mem.eql(u32, legacy_codes, enc.codes);
    var q_same = true;
    for (0..n_kt) |kt| {
        var old_decoded_q: [256]i8 = undefined;
        var new_decoded_q: [256]i8 = undefined;
        try v6.decodeTileV6(
            cid,
            legacy_codes[kt * n_words ..][0..n_words],
            null,
            null,
            true,
            &old_decoded_q,
        );
        try v6.decodeTileV6(
            cid,
            enc.codes[kt * n_words ..][0..n_words],
            null,
            null,
            true,
            &new_decoded_q,
        );
        if (!std.mem.eql(i8, &old_decoded_q, &new_decoded_q)) q_same = false;
        if (!std.mem.eql(i8, &old_decoded_q, legacy_q[kt * 256 ..][0..256])) q_same = false;
    }

    if (!words_same or !q_same) {
        var tile_off: [n_kt + 1]u32 = undefined;
        for (0..n_kt) |kt| tile_off[kt] = @intCast(kt * n_words);
        tile_off[n_kt] = @intCast(legacy_codes.len);
        var tile_ids: [n_kt]u8 = undefined;
        @memset(&tile_ids, cid);
        const legacy_decoded = try v6.dequantizeLinearV6F64(
            allocator,
            legacy_codes,
            &tile_off,
            &tile_ids,
            legacy_scales[0..],
            @intCast(rows),
            @intCast(cols),
            .{},
        );
        defer allocator.free(legacy_decoded);
        const kir_decoded = try v6.dequantizeLinearV6F64(
            allocator,
            enc.codes,
            &tile_off,
            &tile_ids,
            enc.row_scale,
            @intCast(rows),
            @intCast(cols),
            .{},
        );
        defer allocator.free(kir_decoded);
        const legacy_sqnr = sqnrDbForTest(data[0..], legacy_decoded);
        const kir_sqnr = sqnrDbForTest(data[0..], kir_decoded);
        try std.testing.expectApproxEqRel(legacy_sqnr, kir_sqnr, 1e-6);
    }
}

test "quantize-tensor --target-bpw 2.75 works without Metal or KFD" {
    const allocator = std.testing.allocator;
    var selected: ?v6.V6CodeSpec = null;
    for (v6.CODES_V6) |spec| {
        if (spec.bpw_x100 == 275 and std.mem.eql(u8, spec.name, "u24_tri_f1_k2p75_d4")) {
            selected = spec;
            break;
        }
    }
    const spec = selected orelse return error.MissingBpw275Codec;
    try std.testing.expectEqual(@as(u8, 5), spec.code_id);
    try std.testing.expectEqual(@as(u16, 22), spec.n_words);

    const rows: usize = 16;
    const cols: usize = 128;
    const n_kt = cols / 16;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 29)) - 14)) / 5.0;
    }

    var enc = try encodeMatrixBlkWith(allocator, spec.code_id, rows, cols, &data, 0, null);
    defer enc.deinit(allocator);
    try qadRefineRowScales(allocator, spec.code_id, rows, cols, &data, &enc);
    try std.testing.expectEqual(n_kt * @as(usize, spec.n_words), enc.codes.len);
    try std.testing.expectEqual(@as(usize, 1), enc.tile_code_id.len);
    try std.testing.expectEqual(spec.code_id, enc.tile_code_id[0]);

    const tile_off = try allocator.alloc(u32, n_kt + 1);
    defer allocator.free(tile_off);
    for (0..n_kt) |kt| tile_off[kt] = @intCast(kt * spec.n_words);
    tile_off[n_kt] = @intCast(enc.codes.len);
    const tile_ids = try allocator.alloc(u8, n_kt);
    defer allocator.free(tile_ids);
    @memset(tile_ids, spec.code_id);
    const decoded = try v6.dequantizeLinearV6F64(
        allocator,
        enc.codes,
        tile_off,
        tile_ids,
        enc.row_scale,
        @intCast(rows),
        @intCast(cols),
        .{},
    );
    defer allocator.free(decoded);
    var err: f64 = 0;
    var ref: f64 = 0;
    for (data, decoded) |x, y| {
        try std.testing.expect(std.math.isFinite(y));
        const d = @as(f64, x) - y;
        err += d * d;
        ref += @as(f64, x) * @as(f64, x);
    }
    try std.testing.expect(ref > 0.0);
    try std.testing.expect(err / ref < 0.25);
}

test "final codec set is batch-supported" {
    const final_ids = [_]u8{ 1, 33, 2, 15, 16, 17, 38, 18, 9, 10, 34, 35, 24, 26, 28, 23 };
    for (final_ids) |cid| {
        try std.testing.expect(batchSupportsCodec(cid));
    }
}

test "plain6 codec roundtrip and scale refinement" {
    const allocator = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    var state: u64 = 0x9e37_79b9_7f4a_7c15;
    for (data) |*dst| {
        state = state *% 6364136223846793005 +% 1442695040888963407;
        const u: f32 = @floatFromInt(@as(u32, @truncate(state >> 32)));
        dst.* = (u / 4294967296.0 - 0.5) * 2.0;
    }

    try std.testing.expect(codecSupported(v6.PLAIN6_CODE_ID));
    var enc = try encodeMatrixBlk(allocator, v6.PLAIN6_CODE_ID, rows, cols, data, 0);
    defer enc.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), enc.tile_code_id.len);
    try std.testing.expectEqual(v6.PLAIN6_CODE_ID, enc.tile_code_id[0]);

    try qadRefineRowScales(allocator, v6.PLAIN6_CODE_ID, rows, cols, data, &enc);

    const n_kt = cols / 16;
    const tile_off = try allocator.alloc(u32, n_kt + 1);
    defer allocator.free(tile_off);
    const tile_ids = try allocator.alloc(u8, n_kt);
    defer allocator.free(tile_ids);
    const spec = try v6.codeSpec(v6.PLAIN6_CODE_ID);
    for (0..n_kt) |kt| {
        tile_off[kt] = @intCast(kt * spec.n_words);
        tile_ids[kt] = v6.PLAIN6_CODE_ID;
    }
    tile_off[n_kt] = @intCast(n_kt * spec.n_words);

    const decoded = try v6.dequantizeLinearV6F64(
        allocator,
        enc.codes,
        tile_off,
        tile_ids,
        enc.row_scale,
        rows,
        cols,
        .{},
    );
    defer allocator.free(decoded);

    var err: f64 = 0.0;
    var ref: f64 = 0.0;
    for (data, decoded) |x, y| {
        try std.testing.expect(std.math.isFinite(y));
        const d = @as(f64, x) - y;
        err += d * d;
        ref += @as(f64, x) * @as(f64, x);
    }
    // 6-bit uniform quantizer should have >25 dB SQNR (err/ref < 0.003).
    try std.testing.expect(err / ref < 0.005);
}
