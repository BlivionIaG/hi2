const std = @import("std");
const linux = std.os.linux;
const util = @import("util");

pub const PleStorageMode = enum {
    auto,
    ram,
    disk,
};

pub fn readHostMemAvailableBytes() ?u64 {
    const fd_rc = linux.open("/proc/meminfo", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    var buf: [4096]u8 = undefined;
    var used: usize = 0;
    while (used < buf.len) {
        const rc = linux.read(fd, buf[used..].ptr, buf.len - used);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) break;
        const n: usize = rc;
        if (n == 0) break;
        used += n;
    }
    var lines = std.mem.splitScalar(u8, buf[0..used], '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var rest = std.mem.trim(u8, line["MemAvailable:".len..], " \t\r");
        if (std.mem.endsWith(u8, rest, "kB")) {
            rest = std.mem.trim(u8, rest[0 .. rest.len - 2], " \t\r");
        }
        const kb = std.fmt.parseInt(u64, rest, 10) catch return null;
        return kb * 1024;
    }
    return null;
}

pub fn resolvePleStorageMode(requested: PleStorageMode, total_ple_bytes: u64) PleStorageMode {
    switch (requested) {
        .ram => return .ram,
        .disk => return .disk,
        .auto => {
            if (total_ple_bytes <= 64 * 1024 * 1024) return .ram;
            if (readHostMemAvailableBytes()) |avail| {
                const headroom: u64 = 4 * 1024 * 1024 * 1024;
                if (avail >= total_ple_bytes +| headroom) return .ram;
            }
            return .disk;
        },
    }
}

pub const SPLITMIX_GAMMA: u64 = util.common.SPLITMIX_GAMMA;
pub const PLE_LAYER_PRIME: u64 = 10007;

pub const splitmix64 = util.common.splitmix64;

pub fn isPrimeU64(n: u64) bool {
    if (n < 2) return false;
    if (n == 2 or n == 3) return true;
    if ((n & 1) == 0 or (n % 3) == 0) return false;
    var d: u64 = 5;
    while (d <= n / d) : (d += 6) {
        if ((n % d) == 0 or (n % (d + 2)) == 0) return false;
    }
    return true;
}

pub fn computeLayerMultipliers(
    allocator: std.mem.Allocator,
    ngram_size: u32,
    vocab_size: u32,
    seed: u64,
    ple_dense_layer_id: u32,
) ![]i64 {
    const out = try allocator.alloc(i64, ngram_size);
    const max_mult: u64 = (@as(u64, std.math.maxInt(i64))) / @max(@as(u64, 1), @as(u64, vocab_size));
    const half_bound: u64 = @max(@as(u64, 1), max_mult / 2);
    const base_seed: u64 = seed +% PLE_LAYER_PRIME *% @as(u64, ple_dense_layer_id);
    for (0..ngram_size) |i| {
        const s = splitmix64(base_seed +% SPLITMIX_GAMMA *% @as(u64, i + 1));
        out[i] = @intCast(2 * (s % half_bound) + 1);
    }
    return out;
}

pub fn computeNgramVocabSizes(
    allocator: std.mem.Allocator,
    total_heads: usize,
    base_vocab_size: u64,
    ple_dense_layer_id: u32,
) ![]i64 {
    const start_rank = @as(usize, ple_dense_layer_id) * total_heads;
    const out = try allocator.alloc(i64, total_heads);
    var cand: u64 = if (base_vocab_size < 2) 2 else base_vocab_size;
    var rank: usize = 0;
    var filled: usize = 0;
    while (filled < total_heads) : (cand += 1) {
        if (isPrimeU64(cand)) {
            if (rank >= start_rank) {
                out[filled] = @intCast(cand);
                filled += 1;
            }
            rank += 1;
        }
    }
    return out;
}

pub fn computeNgramOffsets(allocator: std.mem.Allocator, sizes: []const i64) !struct {
    offsets: []i64,
    total_vocab: u64,
} {
    const offsets = try allocator.alloc(i64, sizes.len);
    var acc: i64 = 0;
    for (sizes, 0..) |sz, i| {
        offsets[i] = acc;
        acc += sz;
    }
    return .{
        .offsets = offsets,
        .total_vocab = @intCast(acc),
    };
}

/// Computes `total_heads = (ngram_size - 1) * heads_per_ngram` row IDs per token
/// for `history[start_pos .. start_pos + count]` into `out_row_ids` (`[count * total_heads]`),
/// matching Qwen4Exp exact hash & EOS rules across chunk boundaries.
pub fn computeNgramRowIdsFromHistory(
    history: []const u32,
    start_pos: usize,
    count: usize,
    eos_token_id: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
    multipliers: []const i64,
    head_vocab_sizes: []const i64,
    head_offsets: []const i64,
    out_row_ids: []u64,
) !void {
    if (ngram_size < 2 or heads_per_ngram == 0) return error.UnsupportedDimensions;
    if (start_pos > history.len or count > history.len - start_pos) return error.OutOfBounds;
    const total_heads: usize = @as(usize, ngram_size - 1) * @as(usize, heads_per_ngram);
    if (multipliers.len != ngram_size or head_vocab_sizes.len != total_heads or head_offsets.len != total_heads) {
        return error.LengthMismatch;
    }
    if (out_row_ids.len != count * total_heads) return error.LengthMismatch;

    var ctx_toks: [16]i64 = undefined;
    if (ngram_size > ctx_toks.len) return error.UnsupportedDimensions;

    for (0..count) |rel_t| {
        const abs_t = start_pos + rel_t;
        ctx_toks[0] = @intCast(history[abs_t]);
        var crossed = false;
        var shift: usize = 1;
        while (shift < ngram_size) : (shift += 1) {
            if (crossed or abs_t < shift) {
                ctx_toks[shift] = @intCast(eos_token_id);
                if (abs_t < shift) crossed = true;
            } else {
                const prev_tok = history[abs_t - shift];
                if (prev_tok == eos_token_id) crossed = true;
                ctx_toks[shift] = @intCast(prev_tok);
            }
        }

        const base = rel_t * total_heads;
        for (0..total_heads) |g| {
            const order: usize = (g / @as(usize, heads_per_ngram)) + 2;
            var mixed: i64 = ctx_toks[0] *% multipliers[0];
            var k: usize = 1;
            while (k < order) : (k += 1) {
                mixed ^= ctx_toks[k] *% multipliers[k];
            }
            const sz = head_vocab_sizes[g];
            var rem = @rem(mixed, sz);
            if (rem < 0) rem += sz;
            out_row_ids[base + g] = @intCast(rem + head_offsets[g]);
        }
    }
}

/// Computes `total_heads = (ngram_size - 1) * heads_per_ngram` row IDs per token
/// into `out_row_ids` (`[tokens.len * total_heads]`), matching Qwen4Exp exact hash & EOS rules.
pub fn computeTokenNgramRowIds(
    tokens: []const u32,
    eos_token_id: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
    multipliers: []const i64,
    head_vocab_sizes: []const i64,
    head_offsets: []const i64,
    out_row_ids: []u64,
) !void {
    return computeNgramRowIdsFromHistory(
        tokens,
        0,
        tokens.len,
        eos_token_id,
        ngram_size,
        heads_per_ngram,
        multipliers,
        head_vocab_sizes,
        head_offsets,
        out_row_ids,
    );
}

pub fn shardIndexAndLocalRow(row_id: u64, shard_rows: u64) struct { shard_idx: usize, local_row: usize } {
    return .{
        .shard_idx = @intCast(row_id / shard_rows),
        .local_row = @intCast(row_id % shard_rows),
    };
}

pub const NgramTableSpec = struct {
    total_vocab: u64,
    padded_vocab: u64,
    shard_rows: u64,
    split_parts: u32,
    head_dim: u32,
};

pub fn computeTableSpec(
    head_vocab_sizes: []const i64,
    split_parts: u32,
    divisible_by: u32,
    head_dim: u32,
) NgramTableSpec {
    var total_vocab: u64 = 0;
    for (head_vocab_sizes) |s| total_vocab += @intCast(s);
    const div: u64 = @max(@as(u64, 1), @as(u64, divisible_by));
    const padded_vocab = ((total_vocab + div - 1) / div) * div;
    const parts: u64 = @max(@as(u64, 1), @as(u64, split_parts));
    const shard_rows = (padded_vocab + parts - 1) / parts;
    return .{
        .total_vocab = total_vocab,
        .padded_vocab = padded_vocab,
        .shard_rows = shard_rows,
        .split_parts = split_parts,
        .head_dim = head_dim,
    };
}

pub const ShardInt8View = struct {
    rows: usize,
    row_i8: []const i8,
    row_scale_f16: []const u16,
};

pub const ShardDiskDesc = struct {
    rows: usize,
    i8_file_off: u64,
    scale_file_off: u64,
};

const preadExact = util.common.preadExactFd;

pub const DiskPleReader = struct {
    /// 2 SQEs per row (int8 row + f16 scale) fill the 256-entry ring exactly.
    pub const BATCH_CAP: usize = 128;

    allocator: std.mem.Allocator,
    fd: linux.fd_t,
    ring: ?linux.IoUring,
    head_dim: usize,
    i8_buf: []u8,
    sc_buf: []u8,

    pub fn init(allocator: std.mem.Allocator, fd: linux.fd_t, head_dim: usize) !DiskPleReader {
        if (head_dim == 0) return error.UnsupportedDimensions;
        const i8_buf = try allocator.alloc(u8, BATCH_CAP * head_dim);
        errdefer allocator.free(i8_buf);
        const sc_buf = try allocator.alloc(u8, BATCH_CAP * 2);
        errdefer allocator.free(sc_buf);
        const ring = linux.IoUring.init(256, 0) catch null;
        return .{
            .allocator = allocator,
            .fd = fd,
            .ring = ring,
            .head_dim = head_dim,
            .i8_buf = i8_buf,
            .sc_buf = sc_buf,
        };
    }

    pub fn deinit(self: *DiskPleReader) void {
        if (self.ring) |*r| r.deinit();
        self.allocator.free(self.i8_buf);
        self.allocator.free(self.sc_buf);
    }

    /// One PLE layer's lookup: `row_ids` rows of `spec.head_dim` int8 from `shards`, dequantized into `out_f16`.
    pub const GatherJob = struct {
        row_ids: []const u64,
        shards: []const ShardDiskDesc,
        spec: NgramTableSpec,
        out_f16: []u16,
    };

    pub fn gatherToF16(
        self: *DiskPleReader,
        row_ids: []const u64,
        shards: []const ShardDiskDesc,
        spec: NgramTableSpec,
        out_f16: []u16,
    ) !void {
        const jobs = [_]GatherJob{.{ .row_ids = row_ids, .shards = shards, .spec = spec, .out_f16 = out_f16 }};
        return self.gatherManyToF16(&jobs);
    }

    /// Gathers several PLE layers in one pass: rows from all jobs are flattened into
    /// `BATCH_CAP`-row io_uring batches, so a decode step costs `ceil(sum(rows) / BATCH_CAP)`
    /// submit+wait round-trips instead of one or more per PLE layer. Bitwise identical to
    /// calling `gatherToF16` per job.
    pub fn gatherManyToF16(self: *DiskPleReader, jobs: []const GatherJob) !void {
        for (jobs) |j| {
            const hd: usize = @intCast(j.spec.head_dim);
            if (hd == 0 or hd > self.head_dim) return error.UnsupportedDimensions;
            if (j.out_f16.len != j.row_ids.len * hd) return error.LengthMismatch;
        }
        const slot_stride: usize = self.head_dim;

        var i8_offs: [BATCH_CAP]u64 = undefined;
        var sc_offs: [BATCH_CAP]u64 = undefined;
        var b_job: [BATCH_CAP]u32 = undefined;
        var b_row: [BATCH_CAP]usize = undefined;

        var ji: usize = 0;
        var ri: usize = 0;
        while (true) {
            var batch: usize = 0;
            while (batch < BATCH_CAP and ji < jobs.len) {
                const j = jobs[ji];
                if (ri >= j.row_ids.len) {
                    ji += 1;
                    ri = 0;
                    continue;
                }
                const hd: usize = @intCast(j.spec.head_dim);
                const loc = shardIndexAndLocalRow(j.row_ids[ri], j.spec.shard_rows);
                if (loc.shard_idx >= j.shards.len) return error.InvalidShardIndex;
                const sh = j.shards[loc.shard_idx];
                if (loc.local_row >= sh.rows) return error.InvalidRowIndex;
                i8_offs[batch] = sh.i8_file_off + @as(u64, loc.local_row) * @as(u64, hd);
                sc_offs[batch] = sh.scale_file_off + @as(u64, loc.local_row) * 2;
                b_job[batch] = @intCast(ji);
                b_row[batch] = ri;
                batch += 1;
                ri += 1;
            }
            if (batch == 0) return;

            if (self.ring) |*ring| {
                for (0..batch) |bi| {
                    const hd: usize = @intCast(jobs[b_job[bi]].spec.head_dim);
                    _ = try ring.read(@intCast(bi * 2), self.fd, .{ .buffer = self.i8_buf[bi * slot_stride ..][0..hd] }, i8_offs[bi]);
                    _ = try ring.read(@intCast(bi * 2 + 1), self.fd, .{ .buffer = self.sc_buf[bi * 2 ..][0..2] }, sc_offs[bi]);
                }
                const total_ops: usize = batch * 2;
                _ = try ring.submit_and_wait(@intCast(total_ops));
                var done_ops: usize = 0;
                var cqes: [2 * BATCH_CAP]linux.io_uring_cqe = undefined;
                while (done_ops < total_ops) {
                    const got = try ring.copy_cqes(&cqes, 1);
                    for (cqes[0..got]) |cqe| {
                        const tag: usize = @intCast(cqe.user_data);
                        const bi = tag >> 1;
                        const is_sc = (tag & 1) != 0;
                        const hd: usize = @intCast(jobs[b_job[bi]].spec.head_dim);
                        const dst = if (is_sc) self.sc_buf[bi * 2 ..][0..2] else self.i8_buf[bi * slot_stride ..][0..hd];
                        const foff = if (is_sc) sc_offs[bi] else i8_offs[bi];
                        if (cqe.res < 0) {
                            const err_no = -cqe.res;
                            if (err_no == @backingInt(linux.E.INTR)) {
                                try preadExact(self.fd, dst, foff);
                            } else {
                                return error.ReadFailed;
                            }
                        } else {
                            const got_bytes: usize = @intCast(cqe.res);
                            if (got_bytes < dst.len) {
                                try preadExact(self.fd, dst[got_bytes..], foff + got_bytes);
                            }
                        }
                        done_ops += 1;
                    }
                }
            } else {
                for (0..batch) |bi| {
                    const hd: usize = @intCast(jobs[b_job[bi]].spec.head_dim);
                    try preadExact(self.fd, self.i8_buf[bi * slot_stride ..][0..hd], i8_offs[bi]);
                    try preadExact(self.fd, self.sc_buf[bi * 2 ..][0..2], sc_offs[bi]);
                }
            }

            for (0..batch) |bi| {
                const j = jobs[b_job[bi]];
                const hd: usize = @intCast(j.spec.head_dim);
                const sc_bits = std.mem.readInt(u16, self.sc_buf[bi * 2 ..][0..2], .little);
                const sc: f32 = @floatCast(@as(f16, @bitCast(sc_bits)));
                const src_row: []const i8 = @as([*]const i8, @ptrCast(self.i8_buf[bi * slot_stride ..].ptr))[0..hd];
                const dst_row = j.out_f16[b_row[bi] * hd ..][0..hd];
                for (src_row, dst_row) |qv, *dst| {
                    dst.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(qv)) * sc)));
                }
            }
        }
    }
};

/// Gathers `E[t, 0..total_heads * head_dim]` in f16 from unrotated `int8row` shards.
pub fn gatherInt8ShardsToF16(
    row_ids: []const u64,
    shards: []const ShardInt8View,
    spec: NgramTableSpec,
    out_f16: []u16,
) !void {
    const hd: usize = @intCast(spec.head_dim);
    if (out_f16.len != row_ids.len * hd) return error.LengthMismatch;
    for (row_ids, 0..) |rid, idx| {
        const loc = shardIndexAndLocalRow(rid, spec.shard_rows);
        if (loc.shard_idx >= shards.len) return error.InvalidShardIndex;
        const sh = shards[loc.shard_idx];
        if (loc.local_row >= sh.rows) return error.InvalidRowIndex;
        const sc: f32 = @floatCast(@as(f16, @bitCast(sh.row_scale_f16[loc.local_row])));
        const src_row = sh.row_i8[loc.local_row * hd .. (loc.local_row + 1) * hd];
        const dst_row = out_f16[idx * hd .. (idx + 1) * hd];
        var i: usize = 0;
        if (hd >= 16) {
            const sc_vec: @Vector(16, f32) = @splat(sc);
            while (i + 16 <= hd) : (i += 16) {
                const qv: @Vector(16, i8) = src_row[i..][0..16].*;
                const fv: @Vector(16, f32) = @floatFromInt(qv);
                const hv: @Vector(16, f16) = @floatCast(fv * sc_vec);
                dst_row[i..][0..16].* = @as([16]u16, @bitCast(hv));
            }
        }
        while (i < hd) : (i += 1) {
            dst_row[i] = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(src_row[i])) * sc)));
        }
    }
}

test "splitmix64 multipliers, prime sizes, EOS masking, and int8row gather" {
    const mults = try computeLayerMultipliers(std.testing.allocator, 3, 248_320, 1234, 0);
    defer std.testing.allocator.free(mults);
    try std.testing.expectEqual(@as(usize, 3), mults.len);
    for (mults) |m| try std.testing.expect((m & 1) == 1);

    const sizes = try computeNgramVocabSizes(std.testing.allocator, 16, 10_000_000, 0);
    defer std.testing.allocator.free(sizes);
    // First prime >= 10_000_000 is 10_000_019.
    try std.testing.expectEqual(@as(i64, 10_000_019), sizes[0]);
    try std.testing.expectEqual(@as(i64, 10_000_079), sizes[1]);

    const off_res = try computeNgramOffsets(std.testing.allocator, sizes);
    defer std.testing.allocator.free(off_res.offsets);

    // Check EOS predecessor masking: in [100, eos, 200], t=2 sees tok_1 = eos AND tok_2 = eos
    // identically to [999, eos, 200] at t=2!
    const eos: u32 = 248_044;
    const seq_a = [_]u32{ 100, eos, 200 };
    const seq_b = [_]u32{ 999, eos, 200 };
    var ids_a: [3 * 16]u64 = undefined;
    var ids_b: [3 * 16]u64 = undefined;
    try computeTokenNgramRowIds(&seq_a, eos, 3, 8, mults, sizes, off_res.offsets, &ids_a);
    try computeTokenNgramRowIds(&seq_b, eos, 3, 8, mults, sizes, off_res.offsets, &ids_b);
    try std.testing.expectEqualSlices(u64, ids_a[32..48], ids_b[32..48]);

    // Incremental history lookup [0..2], [2..3], [3..4] must match full [0..4] across EOS.
    const seq_full = [_]u32{ 100, eos, 200, 300 };
    var ids_full: [4 * 16]u64 = undefined;
    try computeTokenNgramRowIds(&seq_full, eos, 3, 8, mults, sizes, off_res.offsets, &ids_full);
    var ids_chunked: [4 * 16]u64 = undefined;
    try computeNgramRowIdsFromHistory(&seq_full, 0, 2, eos, 3, 8, mults, sizes, off_res.offsets, ids_chunked[0 .. 2 * 16]);
    try computeNgramRowIdsFromHistory(&seq_full, 2, 1, eos, 3, 8, mults, sizes, off_res.offsets, ids_chunked[2 * 16 .. 3 * 16]);
    try computeNgramRowIdsFromHistory(&seq_full, 3, 1, eos, 3, 8, mults, sizes, off_res.offsets, ids_chunked[3 * 16 .. 4 * 16]);
    try std.testing.expectEqualSlices(u64, &ids_full, &ids_chunked);

    // Check synthetic int8row shard lookup
    const tiny_sizes = [_]i64{ 7, 11 };
    const tiny_offs = try computeNgramOffsets(std.testing.allocator, &tiny_sizes);
    defer std.testing.allocator.free(tiny_offs.offsets);
    const spec = computeTableSpec(&tiny_sizes, 2, 4, 4);
    try std.testing.expectEqual(@as(u64, 20), spec.padded_vocab);
    try std.testing.expectEqual(@as(u64, 10), spec.shard_rows);

    var s0_i8: [10 * 4]i8 = @splat(0);
    var s0_sc: [10]u16 = @splat(@bitCast(@as(f16, 1.0)));
    var s1_i8: [10 * 4]i8 = @splat(0);
    var s1_sc: [10]u16 = @splat(@bitCast(@as(f16, 1.0)));
    s0_i8[3 * 4 ..][0..4].* = .{ 2, -4, 6, -8 };
    s0_sc[3] = @bitCast(@as(f16, 0.25));
    s1_i8[2 * 4 ..][0..4].* = .{ 1, 2, 3, 4 };
    s1_sc[2] = @bitCast(@as(f16, 0.5));

    const views = [_]ShardInt8View{
        .{ .rows = 10, .row_i8 = &s0_i8, .row_scale_f16 = &s0_sc },
        .{ .rows = 10, .row_i8 = &s1_i8, .row_scale_f16 = &s1_sc },
    };
    const q_rids = [_]u64{ 3, 12 };
    var gathered: [2 * 4]u16 = undefined;
    try gatherInt8ShardsToF16(&q_rids, &views, spec, &gathered);
    try std.testing.expectEqual(@as(f16, 0.5), @as(f16, @bitCast(gathered[0])));
    try std.testing.expectEqual(@as(f16, -2.0), @as(f16, @bitCast(gathered[3])));
    try std.testing.expectEqual(@as(f16, 0.5), @as(f16, @bitCast(gathered[4])));
    try std.testing.expectEqual(@as(f16, 2.0), @as(f16, @bitCast(gathered[7])));

    // Verify PleStorageMode auto resolution
    try std.testing.expectEqual(PleStorageMode.ram, resolvePleStorageMode(.ram, 100 * 1024 * 1024 * 1024));
    try std.testing.expectEqual(PleStorageMode.disk, resolvePleStorageMode(.disk, 1024));
    try std.testing.expectEqual(PleStorageMode.ram, resolvePleStorageMode(.auto, 16 * 1024 * 1024));

    // Verify DiskPleReader (both io_uring & pread fallback) bitwise matches gatherInt8ShardsToF16
    const tmp_path = "/tmp/hix2_ngram_disk_test.bin";
    const tmp_path_z: [*:0]const u8 = tmp_path;
    const w_rc = linux.open(tmp_path_z, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    try std.testing.expect(linux.errno(w_rc) == .SUCCESS);
    const w_fd: linux.fd_t = @intCast(w_rc);
    errdefer _ = linux.unlink(tmp_path_z);
    {
        defer _ = linux.close(w_fd);
        const parts = [_][]const u8{
            std.mem.sliceAsBytes(&s0_i8),
            std.mem.sliceAsBytes(&s0_sc),
            std.mem.sliceAsBytes(&s1_i8),
            std.mem.sliceAsBytes(&s1_sc),
        };
        for (parts) |p| {
            var pos: usize = 0;
            while (pos < p.len) {
                const rc = linux.write(w_fd, p[pos..].ptr, p.len - pos);
                try std.testing.expect(linux.errno(rc) == .SUCCESS);
                pos += rc;
            }
        }
    }
    defer _ = linux.unlink(tmp_path_z);

    const r_rc = linux.open(tmp_path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    try std.testing.expect(linux.errno(r_rc) == .SUCCESS);
    const r_fd: linux.fd_t = @intCast(r_rc);
    defer _ = linux.close(r_fd);

    const s0_i8_len: u64 = s0_i8.len;
    const s0_sc_len: u64 = s0_sc.len * 2;
    const s1_i8_len: u64 = s1_i8.len;
    const disk_descs = [_]ShardDiskDesc{
        .{ .rows = 10, .i8_file_off = 0, .scale_file_off = s0_i8_len },
        .{ .rows = 10, .i8_file_off = s0_i8_len + s0_sc_len, .scale_file_off = s0_i8_len + s0_sc_len + s1_i8_len },
    };

    var reader = try DiskPleReader.init(std.testing.allocator, r_fd, 4);
    defer reader.deinit();
    var disk_gathered: [2 * 4]u16 = undefined;
    try reader.gatherToF16(&q_rids, &disk_descs, spec, &disk_gathered);
    try std.testing.expectEqualSlices(u16, &gathered, &disk_gathered);
    try expectMultiLayerGatherMatchesRam(&reader, &views, &disk_descs, spec);

    if (reader.ring) |*ring| {
        ring.deinit();
        reader.ring = null;
    }
    @memset(&disk_gathered, 0);
    try reader.gatherToF16(&q_rids, &disk_descs, spec, &disk_gathered);
    try std.testing.expectEqualSlices(u16, &gathered, &disk_gathered);
    try expectMultiLayerGatherMatchesRam(&reader, &views, &disk_descs, spec);
}

/// Cross-layer batched disk gather (job boundaries straddling `BATCH_CAP`) must be
/// bitwise identical to the per-layer RAM gather.
fn expectMultiLayerGatherMatchesRam(
    reader: *DiskPleReader,
    views: []const ShardInt8View,
    descs: []const ShardDiskDesc,
    spec: NgramTableSpec,
) !void {
    const lens = [_]usize{ 70, 0, 1, DiskPleReader.BATCH_CAP + 3 };
    var rids_store: [lens.len][DiskPleReader.BATCH_CAP + 3]u64 = undefined;
    var ram_out: [lens.len][(DiskPleReader.BATCH_CAP + 3) * 4]u16 = undefined;
    var disk_out: [lens.len][(DiskPleReader.BATCH_CAP + 3) * 4]u16 = undefined;
    var jobs: [lens.len]DiskPleReader.GatherJob = undefined;
    var x: u64 = 0x9e37_79b9;
    for (lens, 0..) |n, li| {
        for (0..n) |i| {
            x = splitmix64(x);
            // valid rows: 0..9 (shard 0) and 10..19 (shard 1)
            rids_store[li][i] = x % 20;
        }
        try gatherInt8ShardsToF16(rids_store[li][0..n], views, spec, ram_out[li][0 .. n * 4]);
        @memset(&disk_out[li], 0xFFFF);
        jobs[li] = .{ .row_ids = rids_store[li][0..n], .shards = descs, .spec = spec, .out_f16 = disk_out[li][0 .. n * 4] };
    }
    try reader.gatherManyToF16(&jobs);
    for (lens, 0..) |n, li| {
        try std.testing.expectEqualSlices(u16, ram_out[li][0 .. n * 4], disk_out[li][0 .. n * 4]);
    }
}

test "gatherInt8ShardsToF16 SIMD path matches scalar for head_dim=133" {
    const hd: usize = 133; // exercises 16-wide SIMD loop + scalar tail
    const tiny_sizes = [_]i64{ 4, 4 };
    const spec = computeTableSpec(&tiny_sizes, 1, 1, hd);
    var s0_i8: [8 * hd]i8 = undefined;
    for (&s0_i8, 0..) |*v, i| v.* = @intCast(@as(isize, @intCast(i % 251)) - 125);
    var s0_sc: [8]u16 = undefined;
    for (&s0_sc, 0..) |*s, r| s.* = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(r + 1)) * 0.125)));

    const views = [_]ShardInt8View{.{ .rows = 8, .row_i8 = &s0_i8, .row_scale_f16 = &s0_sc }};
    const rids = [_]u64{ 0, 3, 7 };
    var out: [3 * hd]u16 = undefined;
    try gatherInt8ShardsToF16(&rids, &views, spec, &out);

    for (rids, 0..) |rid, ri| {
        const sc: f32 = @floatCast(@as(f16, @bitCast(s0_sc[rid])));
        for (0..hd) |c| {
            const exp: u16 = @bitCast(@as(f16, @floatCast(@as(f32, @floatFromInt(s0_i8[rid * hd + c])) * sc)));
            try std.testing.expectEqual(exp, out[ri * hd + c]);
        }
    }
}
