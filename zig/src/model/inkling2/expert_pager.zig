const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const hi2 = @import("../../loader/hi2_repack.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const expert_pager = @import("../../mem/expert_pager.zig");

pub const Inkling2OffloadConfig = expert_pager.MoeOffloadConfig;
pub const Inkling2OffloadStats = expert_pager.MoeOffloadStats;

const SliceRelMeta = struct {
    w_i3_copy_len: usize,
    w_i4_copy_len: usize,
    w_i2_copy_len: usize,
    row_scale_copy_len: usize,
    row_id_copy_len: usize,
    inv_col_scale_copy_len: usize,
    cb2_copy_len: usize,
    cb4_copy_len: usize,
    row_scale_i8_copy_len: usize,

    w_i3_rel: u64,
    w_i4_rel: u64,
    w_i2_rel: u64,
    row_scale_rel: u64,
    row_id_rel: u64,
    inv_col_scale_rel: u64,
    cb2_rel: u64,
    cb4_rel: u64,
    row_scale_i8_rel: u64,
    total_bytes: usize,

    w_i3_src_off: usize,
    w_i4_src_off: usize,
    w_i2_src_off: usize,
    row_scale_src_off: usize,
    row_id_src_off: usize,
    inv_col_scale_src_off: usize,
    cb2_src_off: usize,
    cb4_src_off: usize,
    row_scale_i8_src_off: usize,

    cb3_pack: [4]u32,
    cb2_i8: u32,
    cb3_i8: [2]u32,
    cb4_i8: [4]u32,
    r_total: u32,
    c3: u32,
    c4: u32,
    c2: u32,
    k_pad: u32,

    fn checkSlice(blob_len: usize, off: u64, len: usize) !usize {
        if (len == 0) return 0;
        if (off == 0) return error.InvalidBlob;
        const off_u: usize = std.math.cast(usize, off) orelse return error.InvalidBlob;
        if (off_u + len > blob_len) return error.InvalidBlob;
        return off_u;
    }

    fn parse(blob_bytes: []const u8, rec: hi2_blob.Hi2BlobExpertRecord, base_rel: u64) !SliceRelMeta {
        if (rec.k_pad == 0 or (rec.k_pad % abi.HIX2_TILE) != 0) return error.InvalidKAlignment;
        const k_pad: usize = rec.k_pad;
        const c3_p: usize = (rec.c3 + 3) & ~@as(usize, 3);
        const c4_p: usize = (rec.c4 + 3) & ~@as(usize, 3);
        const c2_p: usize = (rec.c2 + 3) & ~@as(usize, 3);

        const w3_len: usize = if (rec.w_i3_off != 0 and rec.c3 > 0) (k_pad / 32) * 3 * c3_p * 4 else 0;
        const w4_len: usize = if (rec.w_i4_off != 0 and rec.c4 > 0) (k_pad / 8) * c4_p * 4 else 0;
        const w2_len: usize = if (rec.w_i2_off != 0 and rec.c2 > 0) (k_pad / 16) * c2_p * 4 else 0;
        const rs_len: usize = if (rec.row_scale_off != 0 and rec.r_total > 0) @as(usize, rec.r_total) * @sizeOf(u16) else 0;
        const rid_len: usize = if (rec.row_id_off != 0 and rec.r_total > 0) @as(usize, rec.r_total) * @sizeOf(u16) else 0;
        const ics_len: usize = if (rec.has_inv_col_scale != 0 and rec.inv_col_scale_off != 0) k_pad * @sizeOf(u16) else 0;
        const cb2_len: usize = if (rec.cb2_off != 0) 4 * @sizeOf(u16) else 0;
        const cb4_len: usize = if (rec.cb4_off != 0) 16 * @sizeOf(u16) else 0;
        const rsi8_len: usize = if (rec.row_scale_i8_off != 0 and rec.r_total > 0) @as(usize, rec.r_total) * @sizeOf(f32) else 0;

        const w3_src = try checkSlice(blob_bytes.len, rec.w_i3_off, w3_len);
        const w4_src = try checkSlice(blob_bytes.len, rec.w_i4_off, w4_len);
        const w2_src = try checkSlice(blob_bytes.len, rec.w_i2_off, w2_len);
        const rs_src = try checkSlice(blob_bytes.len, rec.row_scale_off, rs_len);
        const rid_src = try checkSlice(blob_bytes.len, rec.row_id_off, rid_len);
        const ics_src = try checkSlice(blob_bytes.len, rec.inv_col_scale_off, ics_len);
        const cb2_src = try checkSlice(blob_bytes.len, rec.cb2_off, cb2_len);
        const cb4_src = try checkSlice(blob_bytes.len, rec.cb4_off, cb4_len);
        const rsi8_src = try checkSlice(blob_bytes.len, rec.row_scale_i8_off, rsi8_len);

        var cur: u64 = 0;
        const allocRel = struct {
            fn go(base: u64, c: *u64, len: usize) u64 {
                if (len == 0) return 0;
                const rel = base + c.*;
                c.* += std.mem.alignForward(u64, @intCast(len), 64);
                return rel;
            }
        }.go;

        const w3_rel = allocRel(base_rel, &cur, w3_len);
        const w4_rel = allocRel(base_rel, &cur, w4_len);
        const w2_rel = allocRel(base_rel, &cur, w2_len);
        const rs_rel = allocRel(base_rel, &cur, rs_len);
        const rid_rel = allocRel(base_rel, &cur, rid_len);
        const ics_rel = allocRel(base_rel, &cur, ics_len);
        const cb2_rel = allocRel(base_rel, &cur, cb2_len);
        const cb4_rel = allocRel(base_rel, &cur, cb4_len);
        const rsi8_rel = allocRel(base_rel, &cur, rsi8_len);

        return .{
            .w_i3_copy_len = w3_len,
            .w_i4_copy_len = w4_len,
            .w_i2_copy_len = w2_len,
            .row_scale_copy_len = rs_len,
            .row_id_copy_len = rid_len,
            .inv_col_scale_copy_len = ics_len,
            .cb2_copy_len = cb2_len,
            .cb4_copy_len = cb4_len,
            .row_scale_i8_copy_len = rsi8_len,
            .w_i3_rel = w3_rel,
            .w_i4_rel = w4_rel,
            .w_i2_rel = w2_rel,
            .row_scale_rel = rs_rel,
            .row_id_rel = rid_rel,
            .inv_col_scale_rel = ics_rel,
            .cb2_rel = cb2_rel,
            .cb4_rel = cb4_rel,
            .row_scale_i8_rel = rsi8_rel,
            .total_bytes = @intCast(cur),
            .w_i3_src_off = w3_src,
            .w_i4_src_off = w4_src,
            .w_i2_src_off = w2_src,
            .row_scale_src_off = rs_src,
            .row_id_src_off = rid_src,
            .inv_col_scale_src_off = ics_src,
            .cb2_src_off = cb2_src,
            .cb4_src_off = cb4_src,
            .row_scale_i8_src_off = rsi8_src,
            .cb3_pack = rec.cb3_pack,
            .cb2_i8 = rec.cb2_i8,
            .cb3_i8 = rec.cb3_i8,
            .cb4_i8 = rec.cb4_i8,
            .r_total = rec.r_total,
            .c3 = rec.c3,
            .c4 = rec.c4,
            .c2 = rec.c2,
            .k_pad = rec.k_pad,
        };
    }

    fn copyIntoSlab(self: *const SliceRelMeta, dst_slab: []u8, blob_bytes: []const u8) void {
        const cp = struct {
            fn go(dst: []u8, rel: u64, src: []const u8, src_off: usize, len: usize) void {
                if (len == 0) return;
                @memcpy(dst[@intCast(rel)..][0..len], src[src_off..][0..len]);
            }
        }.go;
        cp(dst_slab, self.w_i3_rel, blob_bytes, self.w_i3_src_off, self.w_i3_copy_len);
        cp(dst_slab, self.w_i4_rel, blob_bytes, self.w_i4_src_off, self.w_i4_copy_len);
        cp(dst_slab, self.w_i2_rel, blob_bytes, self.w_i2_src_off, self.w_i2_copy_len);
        cp(dst_slab, self.row_scale_rel, blob_bytes, self.row_scale_src_off, self.row_scale_copy_len);
        cp(dst_slab, self.row_id_rel, blob_bytes, self.row_id_src_off, self.row_id_copy_len);
        cp(dst_slab, self.inv_col_scale_rel, blob_bytes, self.inv_col_scale_src_off, self.inv_col_scale_copy_len);
        cp(dst_slab, self.cb2_rel, blob_bytes, self.cb2_src_off, self.cb2_copy_len);
        cp(dst_slab, self.cb4_rel, blob_bytes, self.cb4_src_off, self.cb4_copy_len);
        cp(dst_slab, self.row_scale_i8_rel, blob_bytes, self.row_scale_i8_src_off, self.row_scale_i8_copy_len);
    }

    fn toDesc(self: *const SliceRelMeta, slot_va: u64) abi.Hix2Hi2ExpertDesc {
        return .{
            .w_i3_va = if (self.w_i3_copy_len > 0) slot_va + self.w_i3_rel else 0,
            .w_i4_va = if (self.w_i4_copy_len > 0) slot_va + self.w_i4_rel else 0,
            .w_i2_va = if (self.w_i2_copy_len > 0) slot_va + self.w_i2_rel else 0,
            .row_scale_va = if (self.row_scale_copy_len > 0) slot_va + self.row_scale_rel else 0,
            .row_id_va = if (self.row_id_copy_len > 0) slot_va + self.row_id_rel else 0,
            .inv_col_scale_va = if (self.inv_col_scale_copy_len > 0) slot_va + self.inv_col_scale_rel else 0,
            .cb2_va = if (self.cb2_copy_len > 0) slot_va + self.cb2_rel else 0,
            .cb4_va = if (self.cb4_copy_len > 0) slot_va + self.cb4_rel else 0,
            .w_i3_i8_va = 0,
            .w_i4_i8_va = 0,
            .w_i2_i8_va = 0,
            .row_scale_i8_va = if (self.row_scale_i8_copy_len > 0) slot_va + self.row_scale_i8_rel else 0,
            .cb3_pack = self.cb3_pack,
            .cb2_i8 = self.cb2_i8,
            .cb3_i8 = self.cb3_i8,
            .cb4_i8 = self.cb4_i8,
            .r_total = self.r_total,
            .c3 = self.c3,
            .c4 = self.c4,
            .c2 = self.c2,
            .k_pad = self.k_pad,
        };
    }
};

pub const ExpertRelMeta = struct {
    w13: SliceRelMeta,
    w3: ?SliceRelMeta,
    w2: SliceRelMeta,

    pub fn makeDescW13(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2ExpertDesc {
        return self.w13.toDesc(slot_va);
    }

    pub fn makeDescW3(self: *const ExpertRelMeta, slot_va: u64) ?abi.Hix2Hi2ExpertDesc {
        return if (self.w3) |*m3| m3.toDesc(slot_va) else null;
    }

    pub fn makeDescW2(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2ExpertDesc {
        return self.w2.toDesc(slot_va);
    }
};

const Inkling2Format = struct {
    pub const tmp_fmt = "/tmp/hix2_i2_moe_spill_{d}_{d}.bin";
    pub const ExpertMeta = ExpertRelMeta;
    pub const DescTables = struct {
        descs_w13_buf: ?hal.GpuBuf = null,
        descs_w13_offset: usize = 0,
        descs_w3_buf: ?hal.GpuBuf = null,
        descs_w3_offset: usize = 0,
        descs_w2_buf: ?hal.GpuBuf = null,
        descs_w2_offset: usize = 0,
        emu_descs_w13: ?[]abi.Hix2Hi2ExpertDesc = null,
        emu_descs_w3: ?[]abi.Hix2Hi2ExpertDesc = null,
        emu_descs_w2: ?[]abi.Hix2Hi2ExpertDesc = null,
    };
    pub const BlobSet = struct {
        w13_blobs: []const []const u8,
        w3_blobs: ?[]const []const u8,
        w2_blobs: []const []const u8,
    };

    fn validateBlobHeader(blob_bytes: []const u8) !*const hi2_blob.Hi2BlobHeader {
        if (blob_bytes.len < @sizeOf(hi2_blob.Hi2BlobHeader)) return error.InvalidBlob;
        const hdr: *const hi2_blob.Hi2BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &hi2_blob.HI2_BLOB_MAGIC) or hdr.num_experts == 0) {
            return error.InvalidBlobMagic;
        }
        const recs_end = @sizeOf(hi2_blob.Hi2BlobHeader) + @as(usize, hdr.num_experts) * @sizeOf(hi2_blob.Hi2BlobExpertRecord);
        if (blob_bytes.len < recs_end) return error.InvalidBlob;
        return hdr;
    }

    pub fn validateAndCount(blobs: BlobSet) !struct { n_layers: usize, n_exp: usize } {
        if (blobs.w13_blobs.len == 0 or blobs.w13_blobs.len != blobs.w2_blobs.len) return error.InvalidArgs;
        if (blobs.w3_blobs) |b3s| {
            if (b3s.len != blobs.w13_blobs.len) return error.LengthMismatch;
        }
        const h0 = try validateBlobHeader(blobs.w13_blobs[0]);
        return .{ .n_layers = blobs.w13_blobs.len, .n_exp = h0.num_experts };
    }

    pub fn parseLayerMetas(allocator: std.mem.Allocator, blobs: BlobSet, l: usize, n_exp: usize) !struct { metas: []ExpertRelMeta, page_bytes: usize } {
        const b13 = blobs.w13_blobs[l];
        const b2 = blobs.w2_blobs[l];
        const h13 = try validateBlobHeader(b13);
        const h2 = try validateBlobHeader(b2);
        if (h13.num_experts != h2.num_experts) return error.InvalidBlobMagic;
        if (blobs.w3_blobs) |b3s| {
            const h3 = try validateBlobHeader(b3s[l]);
            if (h3.num_experts != h13.num_experts) return error.InvalidBlobMagic;
        }
        if (h13.num_experts != n_exp) return error.LengthMismatch;

        const recs13: [*]const hi2_blob.Hi2BlobExpertRecord = @ptrCast(@alignCast(b13.ptr + @sizeOf(hi2_blob.Hi2BlobHeader)));
        const recs2: [*]const hi2_blob.Hi2BlobExpertRecord = @ptrCast(@alignCast(b2.ptr + @sizeOf(hi2_blob.Hi2BlobHeader)));
        const recs3_opt: ?[*]const hi2_blob.Hi2BlobExpertRecord = if (blobs.w3_blobs) |b3s|
            @ptrCast(@alignCast(b3s[l].ptr + @sizeOf(hi2_blob.Hi2BlobHeader)))
        else
            null;

        const metas_l = try allocator.alloc(ExpertRelMeta, n_exp);
        errdefer allocator.free(metas_l);

        var max_slab_l: usize = 256;
        for (0..n_exp) |e| {
            const m13 = try SliceRelMeta.parse(b13, recs13[e], 0);
            var cursor: u64 = std.mem.alignForward(u64, m13.total_bytes, 64);
            var m3_opt: ?SliceRelMeta = null;
            if (recs3_opt) |recs3| {
                const m3 = try SliceRelMeta.parse(blobs.w3_blobs.?[l], recs3[e], cursor);
                m3_opt = m3;
                cursor = std.mem.alignForward(u64, cursor + m3.total_bytes, 64);
            }
            const m2 = try SliceRelMeta.parse(b2, recs2[e], cursor);
            metas_l[e] = .{ .w13 = m13, .w3 = m3_opt, .w2 = m2 };
            max_slab_l = @max(max_slab_l, @as(usize, @intCast(cursor)) + m2.total_bytes);
        }
        return .{ .metas = metas_l, .page_bytes = std.mem.alignForward(usize, max_slab_l, 256) };
    }

    pub fn stageExpertSlab(em: *const ExpertRelMeta, dst: []u8, blobs: BlobSet, l: usize) void {
        em.w13.copyIntoSlab(dst, blobs.w13_blobs[l]);
        if (em.w3) |*m3| m3.copyIntoSlab(dst, blobs.w3_blobs.?[l]);
        em.w2.copyIntoSlab(dst, blobs.w2_blobs[l]);
    }

    pub fn writeExpertDescs(
        dev_opt: ?hal.DeviceHAL,
        t: *const DescTables,
        em: *const ExpertRelMeta,
        eid: u32,
        slot_va: u64,
        last_write: *?expert_pager.LastDescWrite,
    ) !void {
        const desc_sz = @sizeOf(abi.Hix2Hi2ExpertDesc);
        const d13 = em.makeDescW13(slot_va);
        const d3_opt = em.makeDescW3(slot_va);
        const d2 = em.makeDescW2(slot_va);
        if (dev_opt) |dev| {
            if (t.descs_w13_buf) |b13| {
                const off = t.descs_w13_offset + @as(usize, eid) * desc_sz;
                try expert_pager.writeDescTable(dev, b13, off, std.mem.asBytes(&d13), last_write);
            }
            if (d3_opt) |d3| {
                if (t.descs_w3_buf) |b3| {
                    const off = t.descs_w3_offset + @as(usize, eid) * desc_sz;
                    try expert_pager.writeDescTable(dev, b3, off, std.mem.asBytes(&d3), last_write);
                }
            }
            if (t.descs_w2_buf) |b2| {
                const off = t.descs_w2_offset + @as(usize, eid) * desc_sz;
                try expert_pager.writeDescTable(dev, b2, off, std.mem.asBytes(&d2), last_write);
            }
        } else {
            if (t.emu_descs_w13) |e13| e13[eid] = d13;
            if (d3_opt) |d3| {
                if (t.emu_descs_w3) |e3| e3[eid] = d3;
            }
            if (t.emu_descs_w2) |e2| e2[eid] = d2;
        }
    }
};

/// 3-tier MoE Expert Weight Pager for Inkling-2-Mini HI2 v4.1 experts (`HI2BLOB1`),
/// patching device `Hix2Hi2ExpertDesc` descriptor tables (`w1/w13`, optional `w3`, `w2`).
pub const Inkling2ExpertPager = struct {
    core: expert_pager.ExpertPager(Inkling2Format),

    pub fn initFromBlobs(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        w13_blobs: []const []const u8,
        w3_blobs: ?[]const []const u8,
        w2_blobs: []const []const u8,
        cfg: Inkling2OffloadConfig,
    ) !Inkling2ExpertPager {
        return .{ .core = try expert_pager.ExpertPager(Inkling2Format).init(allocator, device, q_copy, .{
            .w13_blobs = w13_blobs,
            .w3_blobs = w3_blobs,
            .w2_blobs = w2_blobs,
        }, cfg) };
    }

    pub fn deinit(self: *Inkling2ExpertPager) void {
        self.core.deinit();
    }

    pub fn attachLayerDescTables(
        self: *Inkling2ExpertPager,
        layer_idx: usize,
        w13_buf: hal.GpuBuf,
        w13_off: usize,
        w3_buf: ?hal.GpuBuf,
        w3_off: usize,
        w2_buf: hal.GpuBuf,
        w2_off: usize,
    ) void {
        self.core.layers[layer_idx].tables.descs_w13_buf = w13_buf;
        self.core.layers[layer_idx].tables.descs_w13_offset = w13_off;
        self.core.layers[layer_idx].tables.descs_w3_buf = w3_buf;
        self.core.layers[layer_idx].tables.descs_w3_offset = w3_off;
        self.core.layers[layer_idx].tables.descs_w2_buf = w2_buf;
        self.core.layers[layer_idx].tables.descs_w2_offset = w2_off;
    }

    pub fn attachHostEmuDescs(
        self: *Inkling2ExpertPager,
        layer_idx: usize,
        w13_descs: []abi.Hix2Hi2ExpertDesc,
        w3_descs: ?[]abi.Hix2Hi2ExpertDesc,
        w2_descs: []abi.Hix2Hi2ExpertDesc,
    ) void {
        self.core.layers[layer_idx].tables.emu_descs_w13 = w13_descs;
        self.core.layers[layer_idx].tables.emu_descs_w3 = w3_descs;
        self.core.layers[layer_idx].tables.emu_descs_w2 = w2_descs;
    }

    pub fn layerVramSlots(self: *const Inkling2ExpertPager, layer_idx: usize) usize {
        return self.core.layerVramSlots(layer_idx);
    }

    pub fn unpinLayer(self: *Inkling2ExpertPager, layer_idx: usize) void {
        self.core.unpinLayer(layer_idx);
    }

    pub fn unpinAllLayers(self: *Inkling2ExpertPager) void {
        self.core.unpinAllLayers();
    }

    pub fn prepareLayerExperts(self: *Inkling2ExpertPager, layer_idx: usize, expert_ids: []const u32, q_compute: ?hal.QueueHandle) !void {
        return self.core.prepareLayerExperts(layer_idx, expert_ids, q_compute);
    }

    pub fn prefetchLayerExperts(self: *Inkling2ExpertPager, layer_idx: usize, pred_ids: []const u32) !void {
        return self.core.prefetchLayerExperts(layer_idx, pred_ids);
    }

    pub fn snapshotStats(self: *const Inkling2ExpertPager) Inkling2OffloadStats {
        return self.core.snapshotStats();
    }
};

fn buildTestHi2Blob(
    allocator: std.mem.Allocator,
    n_exp: usize,
    r_total: u32,
    k_pad: u32,
    tag: u32,
    with_legacy_i8: bool,
) ![]align(64) u8 {
    const reps = try allocator.alloc(hi2.RepackedSlice, n_exp);
    var inited: usize = 0;
    defer {
        for (reps[0..inited]) |*rp| rp.deinit();
        allocator.free(reps);
    }

    const row_nbits = try allocator.alloc(u8, r_total);
    defer allocator.free(row_nbits);
    for (row_nbits, 0..) |*nb, r| {
        nb.* = switch (r % 3) {
            0 => 3,
            1 => 4,
            else => 2,
        };
    }

    const co = try allocator.alloc(u32, r_total + 1);
    defer allocator.free(co);
    var tot_w: usize = 0;
    for (row_nbits, 0..) |nb, r| {
        co[r] = @intCast(tot_w);
        tot_w += try hi2.rowWordsV4(k_pad, nb);
    }
    co[r_total] = @intCast(tot_w);

    const codes = try allocator.alloc(u32, tot_w);
    defer allocator.free(codes);
    const rs = try allocator.alloc(u16, r_total);
    defer allocator.free(rs);
    const cs = try allocator.alloc(u16, k_pad);
    defer allocator.free(cs);
    for (cs) |*v| v.* = @bitCast(@as(f16, 1.0));

    for (0..n_exp) |e| {
        for (codes, 0..) |*cw, i| {
            const x = (@as(u32, @intCast(i)) +% @as(u32, @intCast(e * 41)) +% tag) *% 0x9E37_79B9;
            cw.* = x & 0x7777_7777;
        }
        for (rs, 0..) |*rv, r| {
            const val: f32 = @as(f32, @floatFromInt(r + e * 3 + 1)) * 0.01;
            rv.* = @bitCast(@as(f16, @floatCast(val)));
        }
        reps[e] = try hi2.repackHi2Slice(allocator, .{
            .r_total = r_total,
            .k_pad = k_pad,
            .codes = codes,
            .code_off = co,
            .row_scale = rs,
            .row_nbits = row_nbits,
            .col_scale = cs,
        });
        inited = e + 1;
    }

    const hdr_total = std.mem.alignForward(usize, @sizeOf(hi2_blob.Hi2BlobHeader) + n_exp * @sizeOf(hi2_blob.Hi2BlobExpertRecord), 128);
    var total_bytes: usize = hdr_total;
    for (0..n_exp) |e| {
        const rep = &reps[e];
        const lens = [_]usize{
            std.mem.sliceAsBytes(rep.w_i3).len,
            std.mem.sliceAsBytes(rep.w_i4).len,
            std.mem.sliceAsBytes(rep.w_i2).len,
            std.mem.sliceAsBytes(rep.row_scale_sorted).len,
            std.mem.sliceAsBytes(rep.row_id).len,
            if (rep.inv_col_scale) |ics| std.mem.sliceAsBytes(ics).len else 0,
            std.mem.sliceAsBytes(&rep.cb2).len,
            std.mem.sliceAsBytes(&rep.cb4).len,
            std.mem.sliceAsBytes(rep.row_scale_i8).len,
            if (with_legacy_i8) std.mem.sliceAsBytes(rep.w_i4).len else 0,
        };
        for (lens) |ln| {
            if (ln > 0) total_bytes += std.mem.alignForward(usize, ln, 64);
        }
    }
    total_bytes = std.mem.alignForward(usize, total_bytes, 128);

    const blob = try allocator.alignedAlloc(u8, .fromByteUnits(64), total_bytes);
    errdefer allocator.free(blob);
    @memset(blob, 0);

    const hp: *hi2_blob.Hi2BlobHeader = @ptrCast(blob.ptr);
    hp.* = .{ .num_experts = @intCast(n_exp) };
    const recs: [*]hi2_blob.Hi2BlobExpertRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(hi2_blob.Hi2BlobHeader)));
    var cursor: u64 = hdr_total;

    const append64 = struct {
        fn go(dst: []u8, cur: *u64, src: []const u8) u64 {
            if (src.len == 0) return 0;
            const off = cur.*;
            @memcpy(dst[@intCast(off)..][0..src.len], src);
            cur.* += std.mem.alignForward(u64, @intCast(src.len), 64);
            return off;
        }
    }.go;

    for (0..n_exp) |e| {
        const rep = &reps[e];
        const fake_i8 = if (with_legacy_i8 and rep.w_i4.len > 0)
            append64(blob, &cursor, std.mem.sliceAsBytes(rep.w_i4))
        else
            0;
        recs[e] = .{
            .w_i3_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.w_i3)),
            .w_i4_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.w_i4)),
            .w_i2_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.w_i2)),
            .row_scale_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.row_scale_sorted)),
            .row_id_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.row_id)),
            .inv_col_scale_off = if (rep.inv_col_scale) |ics| append64(blob, &cursor, std.mem.sliceAsBytes(ics)) else 0,
            .cb2_off = append64(blob, &cursor, std.mem.sliceAsBytes(&rep.cb2)),
            .cb4_off = append64(blob, &cursor, std.mem.sliceAsBytes(&rep.cb4)),
            .w_i3_i8_off = 0,
            .w_i4_i8_off = fake_i8,
            .w_i2_i8_off = 0,
            .row_scale_i8_off = append64(blob, &cursor, std.mem.sliceAsBytes(rep.row_scale_i8)),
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
    return blob;
}

test "Inkling2ExpertPager 4-layer HI2BLOB1 knapsack slots + split w1/w3/w2 descriptor patching" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 16;

    var w1_raw: [n_layers][]align(64) u8 = undefined;
    var w3_raw: [n_layers][]align(64) u8 = undefined;
    var w2_raw: [n_layers][]align(64) u8 = undefined;
    var w1_blobs: [n_layers][]const u8 = undefined;
    var w3_blobs: [n_layers][]const u8 = undefined;
    var w2_blobs: [n_layers][]const u8 = undefined;
    for (0..n_layers) |l| {
        w1_raw[l] = try buildTestHi2Blob(allocator, n_exp, 16, 128, @intCast(0x100 + l * 31), l == 0);
        w3_raw[l] = try buildTestHi2Blob(allocator, n_exp, 16, 128, @intCast(0x300 + l * 31), false);
        w2_raw[l] = try buildTestHi2Blob(allocator, n_exp, 16, 128, @intCast(0x500 + l * 31), false);
        w1_blobs[l] = w1_raw[l];
        w3_blobs[l] = w3_raw[l];
        w2_blobs[l] = w2_raw[l];
    }
    defer for (0..n_layers) |l| {
        allocator.free(w1_raw[l]);
        allocator.free(w3_raw[l]);
        allocator.free(w2_raw[l]);
    };

    const layer_wts = [_]f32{ 4.0, 2.0, 1.0, 1.0 };
    var pager = try Inkling2ExpertPager.initFromBlobs(allocator, null, null, &w1_blobs, &w3_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 0,
        .vram_budget_mb = 0,
        .min_slots_per_layer = 4,
        .layer_weights = &layer_wts,
    });
    defer pager.deinit();

    for (0..n_layers) |l| {
        try std.testing.expectEqual(@as(usize, 4), pager.layerVramSlots(l));
    }

    var d1_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    var d3_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    for (0..n_layers) |l| {
        pager.attachHostEmuDescs(l, &d1_emu[l], &d3_emu[l], &d2_emu[l]);
    }

    const active0 = [_]u32{ 0, 3, 7, 15 };
    try pager.prepareLayerExperts(0, &active0, null);
    for (active0) |eid| {
        const exp_va = pager.core.layers[0].pool.vramSlotVa(pager.core.layers[0].pool.entries[eid].vram_slot);
        try std.testing.expectEqual(exp_va, d1_emu[0][eid].w_i3_va);
        try std.testing.expect(d3_emu[0][eid].w_i3_va > d1_emu[0][eid].w_i3_va);
        try std.testing.expect(d2_emu[0][eid].w_i3_va > d3_emu[0][eid].w_i3_va);
        try std.testing.expectEqual(@as(u64, 0), d1_emu[0][eid].w_i4_i8_va);
        try std.testing.expect(d1_emu[0][eid].row_scale_i8_va != 0);
    }

    // SLRU pin guard check: trying to prepare >4 distinct experts in 4-slot layer returns TooManyActiveExperts
    try std.testing.expectError(error.TooManyActiveExperts, pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3, 4 }, null));

    const active1 = [_]u32{ 1, 2, 4, 5 };
    try pager.prepareLayerExperts(0, &active1, null);
    const st = pager.snapshotStats();
    try std.testing.expect(st.misses_h2d >= 8);
    try std.testing.expect(st.evictions_clean >= 4);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
    pager.unpinAllLayers();
}

test "Inkling2ExpertPager 3-tier oversubscribed RAM + disk reload + lookahead hit + SLRU eviction" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 16;

    var w13_raw: [n_layers][]align(64) u8 = undefined;
    var w2_raw: [n_layers][]align(64) u8 = undefined;
    var w13_blobs: [n_layers][]const u8 = undefined;
    var w2_blobs: [n_layers][]const u8 = undefined;
    for (0..n_layers) |l| {
        w13_raw[l] = try buildTestHi2Blob(allocator, n_exp, 32, 128, @intCast(0x900 + l * 19), false);
        w2_raw[l] = try buildTestHi2Blob(allocator, n_exp, 16, 128, @intCast(0xC00 + l * 19), false);
        w13_blobs[l] = w13_raw[l];
        w2_blobs[l] = w2_raw[l];
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_raw[l]);
        allocator.free(w2_raw[l]);
    };

    var pager = try Inkling2ExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, null, &w2_blobs, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 6,
        .min_slots_per_layer = 4,
    });
    defer pager.deinit();

    var d13_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2ExpertDesc = undefined;
    for (0..n_layers) |l| pager.attachHostEmuDescs(l, &d13_emu[l], null, &d2_emu[l]);

    // Lookahead prefetch on layer 1 -> 100% hit on prepareLayerExperts(1, ...)
    try pager.prefetchLayerExperts(1, &.{ 12, 13, 14, 15 });
    try pager.prepareLayerExperts(1, &.{ 12, 13, 14, 15 }, null);

    // Touch {0,1,2,3} twice so SLRU promotes them to protected, then scan all remaining experts on layer 0
    try pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 4, 5, 6, 7 }, null);
    try pager.prepareLayerExperts(0, &.{ 8, 9, 10, 11 }, null);
    try pager.prepareLayerExperts(0, &.{ 12, 13, 14, 15 }, null);

    // Verify patched descriptor points to exact packed row_scale + positive row_scale_i8 for layer 0 expert 15!
    const rs_ptr: [*]const u16 = @ptrFromInt(d13_emu[0][15].row_scale_va);
    const rsi8_ptr: [*]const f32 = @ptrFromInt(d13_emu[0][15].row_scale_i8_va);
    const rid_ptr: [*]const u16 = @ptrFromInt(d13_emu[0][15].row_id_va);
    const row0: usize = rid_ptr[0];
    const expected_f16: f16 = @floatCast(@as(f32, @floatFromInt(row0 + 15 * 3 + 1)) * 0.01);
    try std.testing.expectEqual(@as(u16, @bitCast(expected_f16)), rs_ptr[0]);
    try std.testing.expect(rsi8_ptr[row0] > 0.0 and std.math.isFinite(rsi8_ptr[row0]));

    const st = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 4), st.lookahead_hits);
    try std.testing.expectEqual(@as(u64, 8), st.hits_vram); // 4 from lookahead prefetch + 4 from repeated layer-0 touch
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
    try std.testing.expect(st.bytes_disk_read > 0);
    pager.unpinAllLayers();
}
