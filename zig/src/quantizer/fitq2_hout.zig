// SPDX-License-Identifier: Apache-2.0
// Attribution: FITQ 2.0 (Morrowmake/fitq, https://github.com/Morrowmake/fitq)
//! Streaming `H_out` reader supporting BOTH:
//!   1. Upstream `Morrowmake/fitq` `manifest.json` + PyTorch ZIP `layerNNN.pt`
//!      (uncompressed ZIP `STORED` entries + minimal pickle protocol 2/4/5 reader
//!      for `{"dense": {name: FloatTensor(triu)}, "dense_triu": {name: dim}}`).
//!   2. Raw binary `manifest.json` + `layerNNN.bin` (`H2HT` framed or JSON-indexed
//!      raw FP32/FP64 upper-triangle or full square matrices).
//! Streams one layer at a time so multi-tens-of-GiB `q35_hout` stays RAM-bounded.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const HoutError = error{
    InvalidManifest,
    InvalidLayerFile,
    UnsupportedZipMethod,
    UnsupportedPickleOp,
    UnsupportedDType,
    DimensionMismatch,
    NonFiniteValue,
};

pub const HoutMatrix = struct {
    dim: usize,
    /// Row-major symmetric IEEE FP64 `[dim, dim]`.
    data: []f64,
};

pub const LayerHout = struct {
    arena: std.heap.ArenaAllocator,
    matrices: std.StringHashMapUnmanaged(HoutMatrix) = .empty,

    pub fn deinit(self: *LayerHout) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn get(self: *const LayerHout, local_name: []const u8) ?HoutMatrix {
        return self.matrices.get(local_name);
    }
};

pub const Format = enum {
    pytorch_pt,
    raw_bin,
};

pub const HoutReader = struct {
    allocator: Allocator,
    dir: []u8,
    format: Format,
    files: std.StringHashMapUnmanaged([]u8) = .empty, // "layer000.pt" -> sha256 or ""
    raw_index_json: ?[]u8 = null,

    pub fn open(allocator: Allocator, io: Io, dir_path: []const u8) !HoutReader {
        const man_path = try std.fs.path.join(allocator, &.{ dir_path, "manifest.json" });
        defer allocator.free(man_path);
        const man_bytes = try Io.Dir.cwd().readFileAlloc(io, man_path, allocator, .limited(64 << 20));
        errdefer allocator.free(man_bytes);
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, man_bytes, .{}) catch return error.InvalidManifest;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidManifest;
        const root = parsed.value.object;

        var self: HoutReader = .{
            .allocator = allocator,
            .dir = try allocator.dupe(u8, dir_path),
            .format = .pytorch_pt,
            .raw_index_json = null,
        };
        errdefer self.deinit();

        if (root.get("format")) |fv| {
            if (fv == .string and (std.mem.eql(u8, fv.string, "raw_bin") or std.mem.eql(u8, fv.string, "fitq2_hout_bin"))) {
                self.format = .raw_bin;
                self.raw_index_json = man_bytes;
                return self;
            }
        }
        allocator.free(man_bytes);

        const files_obj = (root.get("files") orelse return error.InvalidManifest);
        if (files_obj != .object) return error.InvalidManifest;
        var has_bin = false;
        var has_pt = false;
        var it = files_obj.object.iterator();
        while (it.next()) |e| {
            const name = e.key_ptr.*;
            if (std.mem.endsWith(u8, name, ".bin")) has_bin = true;
            if (std.mem.endsWith(u8, name, ".pt")) has_pt = true;
            const sha = if (e.value_ptr.* == .string) e.value_ptr.string else "";
            try self.files.put(allocator, try allocator.dupe(u8, name), try allocator.dupe(u8, sha));
        }
        self.format = if (has_bin and !has_pt) .raw_bin else .pytorch_pt;
        return self;
    }

    pub fn deinit(self: *HoutReader) void {
        var it = self.files.iterator();
        while (it.next()) |e| {
            self.allocator.free(e.key_ptr.*);
            self.allocator.free(e.value_ptr.*);
        }
        self.files.deinit(self.allocator);
        if (self.raw_index_json) |buf| self.allocator.free(buf);
        self.allocator.free(self.dir);
        self.* = undefined;
    }

    pub fn loadLayer(self: *const HoutReader, io: Io, layer_idx: usize) !?LayerHout {
        switch (self.format) {
            .pytorch_pt => {
                var fname_buf: [64]u8 = undefined;
                const fname = try std.fmt.bufPrint(&fname_buf, "layer{d:0>3}.pt", .{layer_idx});
                if (!self.files.contains(fname)) return null;
                const full = try std.fs.path.join(self.allocator, &.{ self.dir, fname });
                defer self.allocator.free(full);
                return try loadLayerPt(self.allocator, io, full);
            },
            .raw_bin => {
                if (self.raw_index_json) |idx_bytes| {
                    return try loadLayerRawIndexed(self.allocator, io, self.dir, idx_bytes, layer_idx);
                }
                var fname_buf: [64]u8 = undefined;
                const fname = try std.fmt.bufPrint(&fname_buf, "layer{d:0>3}.bin", .{layer_idx});
                if (!self.files.contains(fname)) return null;
                const full = try std.fs.path.join(self.allocator, &.{ self.dir, fname });
                defer self.allocator.free(full);
                return try loadLayerH2ht(self.allocator, io, full);
            },
        }
    }
};

/// Unpacks row-major upper-triangle `[d * (d + 1) / 2]` FP32/FP64 into symmetric FP64 `[d, d]`.
pub fn unpackSymTriuF64(allocator: Allocator, src_bytes: []const u8, dim: usize, is_f64: bool) ![]f64 {
    const triu_len = (dim * (dim + 1)) / 2;
    const elem_bytes: usize = if (is_f64) 8 else 4;
    if (src_bytes.len < triu_len * elem_bytes) return error.DimensionMismatch;
    const out = try allocator.alloc(f64, dim * dim);
    errdefer allocator.free(out);
    var off: usize = 0;
    for (0..dim) |i| {
        for (i..dim) |j| {
            const v: f64 = if (is_f64)
                @bitCast(std.mem.readInt(u64, src_bytes[off * 8 ..][0..8], .little))
            else
                @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, src_bytes[off * 4 ..][0..4], .little))));
            if (!std.math.isFinite(v)) return error.NonFiniteValue;
            out[i * dim + j] = v;
            out[j * dim + i] = v;
            off += 1;
        }
    }
    return out;
}

/// Reads a framed `H2HT` raw binary layer file:
///   header: magic="H2HT" (4B), version=1 (u32), n_tensors (u32)
///   repeated n_tensors times:
///     name_len (u32), dim (u32), flags (u32: bit0=triu, bit1=f64), name[name_len], data[...]
pub fn loadLayerH2ht(allocator: Allocator, io: Io, path: []const u8) !LayerHout {
    const raw = try Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(8 << 30));
    defer allocator.free(raw);
    if (raw.len < 12 or !std.mem.eql(u8, raw[0..4], "H2HT")) return error.InvalidLayerFile;
    const ver = std.mem.readInt(u32, raw[4..8], .little);
    const n_t = std.mem.readInt(u32, raw[8..12], .little);
    if (ver != 1) return error.InvalidLayerFile;

    var layer: LayerHout = .{ .arena = .init(allocator) };
    errdefer layer.deinit();
    const aa = layer.arena.allocator();

    var pos: usize = 12;
    for (0..n_t) |_| {
        if (pos + 12 > raw.len) return error.InvalidLayerFile;
        const name_len = std.mem.readInt(u32, raw[pos..][0..4], .little);
        const dim = std.mem.readInt(u32, raw[pos + 4 ..][0..4], .little);
        const flags = std.mem.readInt(u32, raw[pos + 8 ..][0..4], .little);
        pos += 12;
        if (pos + name_len > raw.len) return error.InvalidLayerFile;
        const name = try aa.dupe(u8, raw[pos .. pos + name_len]);
        pos += name_len;
        const is_triu = (flags & 1) != 0;
        const is_f64 = (flags & 2) != 0;
        const n_elem: usize = if (is_triu) (@as(usize, dim) * (@as(usize, dim) + 1)) / 2 else @as(usize, dim) * @as(usize, dim);
        const n_bytes = n_elem * (if (is_f64) @as(usize, 8) else 4);
        if (pos + n_bytes > raw.len) return error.InvalidLayerFile;
        const payload = raw[pos .. pos + n_bytes];
        pos += n_bytes;
        const mat = if (is_triu)
            try unpackSymTriuF64(aa, payload, dim, is_f64)
        else blk: {
            const out = try aa.alloc(f64, dim * dim);
            for (0..dim * dim) |i| {
                const v: f64 = if (is_f64)
                    @bitCast(std.mem.readInt(u64, payload[i * 8 ..][0..8], .little))
                else
                    @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, payload[i * 4 ..][0..4], .little))));
                if (!std.math.isFinite(v)) return error.NonFiniteValue;
                out[i] = v;
            }
            break :blk out;
        };
        try layer.matrices.put(aa, name, .{ .dim = dim, .data = mat });
    }
    return layer;
}

fn loadLayerRawIndexed(allocator: Allocator, io: Io, dir: []const u8, idx_bytes: []const u8, layer_idx: usize) !?LayerHout {
    const parsed = std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{}) catch return error.InvalidManifest;
    defer parsed.deinit();
    const layers = (parsed.value.object.get("tensors") orelse return error.InvalidManifest).object;
    var key_buf: [32]u8 = undefined;
    const key = try std.fmt.bufPrint(&key_buf, "{d}", .{layer_idx});
    const lobj = layers.get(key) orelse return null;
    if (lobj != .object) return error.InvalidManifest;

    var layer: LayerHout = .{ .arena = .init(allocator) };
    errdefer layer.deinit();
    const aa = layer.arena.allocator();

    var it = lobj.object.iterator();
    while (it.next()) |e| {
        const desc = e.value_ptr.*.object;
        const fname = desc.get("file").?.string;
        const off: usize = @intCast(if (desc.get("offset")) |o| o.integer else 0);
        const dim: usize = @intCast(desc.get("dim").?.integer);
        const is_triu = if (desc.get("triu")) |t| t.bool else false;
        const is_f64 = if (desc.get("dtype")) |d| std.mem.eql(u8, d.string, "F64") else false;
        const full = try std.fs.path.join(allocator, &.{ dir, fname });
        defer allocator.free(full);
        const file = try Io.Dir.cwd().openFile(io, full, .{});
        defer file.close(io);
        const n_elem: usize = if (is_triu) (dim * (dim + 1)) / 2 else dim * dim;
        const n_bytes = n_elem * (if (is_f64) @as(usize, 8) else 4);
        const buf = try allocator.alloc(u8, n_bytes);
        defer allocator.free(buf);
        try preadAll(file.handle, buf, off);
        const mat = if (is_triu)
            try unpackSymTriuF64(aa, buf, dim, is_f64)
        else blk: {
            const out = try aa.alloc(f64, dim * dim);
            for (0..dim * dim) |i| {
                const v: f64 = if (is_f64)
                    @bitCast(std.mem.readInt(u64, buf[i * 8 ..][0..8], .little))
                else
                    @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, buf[i * 4 ..][0..4], .little))));
                if (!std.math.isFinite(v)) return error.NonFiniteValue;
                out[i] = v;
            }
            break :blk out;
        };
        try layer.matrices.put(aa, try aa.dupe(u8, e.key_ptr.*), .{ .dim = dim, .data = mat });
    }
    return layer;
}

// ---------------------------------------------------------------------------
// Minimal Zero-Python PyTorch `.pt` ZIP + Pickle Protocol 2/4/5 Reader
// ---------------------------------------------------------------------------

const ZipEntry = struct {
    name: []u8,
    data_offset: u64,
    size: u64,
};

fn preadAll(fd: std.posix.fd_t, dst: []u8, off: u64) !void {
    var done: usize = 0;
    while (done < dst.len) {
        const rc = std.posix.system.pread(fd, dst[done..].ptr, dst.len - done, @intCast(off + done));
        if (rc < 0) {
            if (std.posix.errno(rc) == .INTR) continue;
            return error.InvalidLayerFile;
        }
        if (rc == 0) return error.InvalidLayerFile;
        done += @intCast(rc);
    }
}

fn readZipEntries(allocator: Allocator, fd: std.posix.fd_t, file_size: u64) ![]ZipEntry {
    // Scan End-of-Central-Directory signature (PK\x05\x06) from tail (up to 64 KiB + 22 B).
    const tail_len: usize = @intCast(@min(file_size, 65558));
    const tail = try allocator.alloc(u8, tail_len);
    defer allocator.free(tail);
    try preadAll(fd, tail, file_size - tail_len);

    var eocd_off: ?usize = null;
    var si: usize = tail_len -| 22;
    while (true) {
        if (tail[si] == 0x50 and tail[si + 1] == 0x4b and tail[si + 2] == 0x05 and tail[si + 3] == 0x06) {
            eocd_off = si;
            break;
        }
        if (si == 0) break;
        si -= 1;
    }
    const eo = eocd_off orelse return error.InvalidLayerFile;
    var cd_off: u64 = std.mem.readInt(u32, tail[eo + 16 ..][0..4], .little);
    var cd_size: u64 = std.mem.readInt(u32, tail[eo + 12 ..][0..4], .little);
    var n_entries: u64 = std.mem.readInt(u16, tail[eo + 10 ..][0..2], .little);

    // Handle ZIP64 EOCD locator (PK\x06\x07) for > 4 GiB layer files.
    if ((cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF or n_entries == 0xFFFF) and eo >= 20) {
        if (std.mem.eql(u8, tail[eo - 20 .. eo - 16], "PK\x06\x07")) {
            const z64_off = std.mem.readInt(u64, tail[eo - 12 ..][0..8], .little);
            var z64: [56]u8 = undefined;
            try preadAll(fd, &z64, z64_off);
            if (!std.mem.eql(u8, z64[0..4], "PK\x06\x06")) return error.InvalidLayerFile;
            n_entries = std.mem.readInt(u64, z64[32..40], .little);
            cd_size = std.mem.readInt(u64, z64[40..48], .little);
            cd_off = std.mem.readInt(u64, z64[48..56], .little);
        }
    }

    const cd = try allocator.alloc(u8, @intCast(cd_size));
    defer allocator.free(cd);
    try preadAll(fd, cd, cd_off);

    var out: std.ArrayList(ZipEntry) = .empty;
    errdefer {
        for (out.items) |ze| allocator.free(ze.name);
        out.deinit(allocator);
    }
    var pos: usize = 0;
    for (0..@intCast(n_entries)) |_| {
        if (pos + 46 > cd.len or !std.mem.eql(u8, cd[pos .. pos + 4], "PK\x01\x02")) return error.InvalidLayerFile;
        const method = std.mem.readInt(u16, cd[pos + 10 ..][0..2], .little);
        if (method != 0) return error.UnsupportedZipMethod;
        var comp_size: u64 = std.mem.readInt(u32, cd[pos + 20 ..][0..4], .little);
        var uncomp_size: u64 = std.mem.readInt(u32, cd[pos + 24 ..][0..4], .little);
        const name_len = std.mem.readInt(u16, cd[pos + 28 ..][0..2], .little);
        const extra_len = std.mem.readInt(u16, cd[pos + 30 ..][0..2], .little);
        const comment_len = std.mem.readInt(u16, cd[pos + 32 ..][0..2], .little);
        var lfh_off: u64 = std.mem.readInt(u32, cd[pos + 42 ..][0..4], .little);
        const name = cd[pos + 46 .. pos + 46 + name_len];
        const extra = cd[pos + 46 + name_len .. pos + 46 + name_len + extra_len];
        // Parse ZIP64 extra field (header id 0x0001).
        var ep: usize = 0;
        while (ep + 4 <= extra.len) {
            const eid = std.mem.readInt(u16, extra[ep..][0..2], .little);
            const esz = std.mem.readInt(u16, extra[ep + 2 ..][0..2], .little);
            ep += 4;
            if (eid == 0x0001 and ep + esz <= extra.len) {
                var vp: usize = ep;
                if (uncomp_size == 0xFFFFFFFF and vp + 8 <= ep + esz) {
                    uncomp_size = std.mem.readInt(u64, extra[vp..][0..8], .little);
                    vp += 8;
                }
                if (comp_size == 0xFFFFFFFF and vp + 8 <= ep + esz) {
                    comp_size = std.mem.readInt(u64, extra[vp..][0..8], .little);
                    vp += 8;
                }
                if (lfh_off == 0xFFFFFFFF and vp + 8 <= ep + esz) {
                    lfh_off = std.mem.readInt(u64, extra[vp..][0..8], .little);
                }
            }
            ep += esz;
        }
        var lfh: [30]u8 = undefined;
        try preadAll(fd, &lfh, lfh_off);
        if (!std.mem.eql(u8, lfh[0..4], "PK\x03\x04")) return error.InvalidLayerFile;
        const lfh_nlen = std.mem.readInt(u16, lfh[26..28], .little);
        const lfh_elen = std.mem.readInt(u16, lfh[28..30], .little);
        try out.append(allocator, .{
            .name = try allocator.dupe(u8, name),
            .data_offset = lfh_off + 30 + lfh_nlen + lfh_elen,
            .size = uncomp_size,
        });
        pos += 46 + name_len + extra_len + comment_len;
    }
    return out.toOwnedSlice(allocator);
}

const PkVal = union(enum) {
    none,
    bool: bool,
    int: i64,
    str: []const u8,
    global: []const u8,
    storage: struct { key: []const u8, is_f64: bool, numel: usize },
    tensor: struct { key: []const u8, is_f64: bool, offset: usize, shape: []const usize },
    tuple: []const PkVal,
    dict: *std.StringHashMapUnmanaged(PkVal),
    mark,
};

fn parseTorchPkl(allocator: Allocator, pkl: []const u8) !PkVal {
    var stack: std.ArrayList(PkVal) = .empty;
    var memo: std.AutoHashMapUnmanaged(u64, PkVal) = .empty;
    var pos: usize = 0;

    const pop = struct {
        fn call(st: *std.ArrayList(PkVal)) !PkVal {
            if (st.items.len == 0) return error.InvalidLayerFile;
            return st.pop().?;
        }
    }.call;

    while (pos < pkl.len) {
        const op = pkl[pos];
        pos += 1;
        switch (op) {
            0x80 => pos += 1, // PROTO
            0x95 => pos += 8, // FRAME
            0x28 => try stack.append(allocator, .mark), // MARK
            0x4e => try stack.append(allocator, .none), // NONE
            0x88 => try stack.append(allocator, .{ .bool = true }), // NEWTRUE
            0x89 => try stack.append(allocator, .{ .bool = false }), // NEWFALSE
            0x4b => { // BININT1
                try stack.append(allocator, .{ .int = pkl[pos] });
                pos += 1;
            },
            0x4d => { // BININT2
                try stack.append(allocator, .{ .int = std.mem.readInt(u16, pkl[pos..][0..2], .little) });
                pos += 2;
            },
            0x4a => { // BININT
                try stack.append(allocator, .{ .int = std.mem.readInt(i32, pkl[pos..][0..4], .little) });
                pos += 4;
            },
            0x8a => { // LONG1
                const n = pkl[pos];
                pos += 1;
                var v: i64 = 0;
                for (0..@min(n, 8)) |i| v |= @as(i64, pkl[pos + i]) << @intCast(8 * i);
                pos += n;
                try stack.append(allocator, .{ .int = v });
            },
            0x8c => { // SHORT_BINUNICODE
                const n = pkl[pos];
                pos += 1;
                try stack.append(allocator, .{ .str = pkl[pos .. pos + n] });
                pos += n;
            },
            0x58 => { // BINUNICODE
                const n = std.mem.readInt(u32, pkl[pos..][0..4], .little);
                pos += 4;
                try stack.append(allocator, .{ .str = pkl[pos .. pos + n] });
                pos += n;
            },
            0x63 => { // GLOBAL (mod\nname\n)
                const nl1 = std.mem.indexOfScalarPos(u8, pkl, pos, '\n') orelse return error.InvalidLayerFile;
                const nl2 = std.mem.indexOfScalarPos(u8, pkl, nl1 + 1, '\n') orelse return error.InvalidLayerFile;
                const gname = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ pkl[pos..nl1], pkl[nl1 + 1 .. nl2] });
                pos = nl2 + 1;
                try stack.append(allocator, .{ .global = gname });
            },
            0x93 => { // STACK_GLOBAL
                const attr = try pop(&stack);
                const mod = try pop(&stack);
                const gname = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ mod.str, attr.str });
                try stack.append(allocator, .{ .global = gname });
            },
            0x7d => { // EMPTY_DICT
                const d = try allocator.create(std.StringHashMapUnmanaged(PkVal));
                d.* = .empty;
                try stack.append(allocator, .{ .dict = d });
            },
            0x29 => try stack.append(allocator, .{ .tuple = &.{} }), // EMPTY_TUPLE
            0x85 => { // TUPLE1
                const a = try pop(&stack);
                const t = try allocator.alloc(PkVal, 1);
                t[0] = a;
                try stack.append(allocator, .{ .tuple = t });
            },
            0x86 => { // TUPLE2
                const b = try pop(&stack);
                const a = try pop(&stack);
                const t = try allocator.alloc(PkVal, 2);
                t[0] = a;
                t[1] = b;
                try stack.append(allocator, .{ .tuple = t });
            },
            0x87 => { // TUPLE3
                const c = try pop(&stack);
                const b = try pop(&stack);
                const a = try pop(&stack);
                const t = try allocator.alloc(PkVal, 3);
                t[0] = a;
                t[1] = b;
                t[2] = c;
                try stack.append(allocator, .{ .tuple = t });
            },
            0x74 => { // TUPLE
                var mi = stack.items.len;
                while (mi > 0) {
                    mi -= 1;
                    if (stack.items[mi] == .mark) break;
                }
                const items = try allocator.dupe(PkVal, stack.items[mi + 1 ..]);
                stack.items.len = mi;
                try stack.append(allocator, .{ .tuple = items });
            },
            0x73 => { // SETITEM
                const v = try pop(&stack);
                const k = try pop(&stack);
                const d = stack.items[stack.items.len - 1].dict;
                try d.put(allocator, k.str, v);
            },
            0x75 => { // SETITEMS
                var mi = stack.items.len;
                while (mi > 0) {
                    mi -= 1;
                    if (stack.items[mi] == .mark) break;
                }
                const d = stack.items[mi - 1].dict;
                var i = mi + 1;
                while (i + 1 < stack.items.len) : (i += 2) {
                    try d.put(allocator, stack.items[i].str, stack.items[i + 1]);
                }
                stack.items.len = mi;
            },
            0x51 => { // BINPERSID -> torch persistent_load tuple('storage', FloatStorage/DoubleStorage, key, dev, numel)
                const pid = try pop(&stack);
                if (pid == .tuple and pid.tuple.len >= 5 and pid.tuple[0] == .str and std.mem.eql(u8, pid.tuple[0].str, "storage")) {
                    const cls = if (pid.tuple[1] == .global) pid.tuple[1].global else "";
                    const is_f64 = std.mem.indexOf(u8, cls, "DoubleStorage") != null;
                    if (!is_f64 and std.mem.indexOf(u8, cls, "FloatStorage") == null) return error.UnsupportedDType;
                    try stack.append(allocator, .{ .storage = .{
                        .key = pid.tuple[2].str,
                        .is_f64 = is_f64,
                        .numel = @intCast(pid.tuple[4].int),
                    } });
                } else {
                    return error.UnsupportedPickleOp;
                }
            },
            0x52 => { // REDUCE
                const args = try pop(&stack);
                const fnv = try pop(&stack);
                if (fnv == .global and std.mem.indexOf(u8, fnv.global, "_rebuild_tensor_v2") != null and args == .tuple and args.tuple.len >= 3) {
                    const st = args.tuple[0].storage;
                    const off: usize = @intCast(args.tuple[1].int);
                    const sh_t = args.tuple[2].tuple;
                    const sh = try allocator.alloc(usize, sh_t.len);
                    for (sh_t, 0..) |sv, i| sh[i] = @intCast(sv.int);
                    try stack.append(allocator, .{ .tensor = .{
                        .key = st.key,
                        .is_f64 = st.is_f64,
                        .offset = off,
                        .shape = sh,
                    } });
                } else {
                    try stack.append(allocator, .none);
                }
            },
            0x62 => { // BUILD (no-op for tensor state)
                _ = try pop(&stack);
            },
            0x94 => { // MEMOIZE
                const idx = memo.count();
                try memo.put(allocator, idx, stack.items[stack.items.len - 1]);
            },
            0x71 => { // BINPUT
                const idx: u64 = pkl[pos];
                pos += 1;
                try memo.put(allocator, idx, stack.items[stack.items.len - 1]);
            },
            0x72 => { // LONG_BINPUT
                const idx: u64 = std.mem.readInt(u32, pkl[pos..][0..4], .little);
                pos += 4;
                try memo.put(allocator, idx, stack.items[stack.items.len - 1]);
            },
            0x68 => { // BINGET
                const idx: u64 = pkl[pos];
                pos += 1;
                try stack.append(allocator, memo.get(idx) orelse return error.InvalidLayerFile);
            },
            0x6a => { // LONG_BINGET
                const idx: u64 = std.mem.readInt(u32, pkl[pos..][0..4], .little);
                pos += 4;
                try stack.append(allocator, memo.get(idx) orelse return error.InvalidLayerFile);
            },
            0x2e => break, // STOP
            else => return error.UnsupportedPickleOp,
        }
    }
    return if (stack.items.len > 0) stack.items[stack.items.len - 1] else error.InvalidLayerFile;
}

pub fn loadLayerPt(allocator: Allocator, io: Io, path: []const u8) !LayerHout {
    const file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    const fst = try file.stat(io);
    const entries = try readZipEntries(allocator, file.handle, fst.size);
    defer {
        for (entries) |ze| allocator.free(ze.name);
        allocator.free(entries);
    }

    var pkl_entry: ?ZipEntry = null;
    for (entries) |ze| {
        if (std.mem.endsWith(u8, ze.name, "/data.pkl") or std.mem.eql(u8, ze.name, "data.pkl")) {
            pkl_entry = ze;
            break;
        }
    }
    const pe = pkl_entry orelse return error.InvalidLayerFile;
    const pkl_bytes = try allocator.alloc(u8, @intCast(pe.size));
    defer allocator.free(pkl_bytes);
    try preadAll(file.handle, pkl_bytes, pe.data_offset);

    var layer: LayerHout = .{ .arena = .init(allocator) };
    errdefer layer.deinit();
    const aa = layer.arena.allocator();

    var parse_arena: std.heap.ArenaAllocator = .init(allocator);
    defer parse_arena.deinit();
    const root = try parseTorchPkl(parse_arena.allocator(), pkl_bytes);
    if (root != .dict) return error.InvalidLayerFile;
    const dense_val = root.dict.get("dense") orelse return error.InvalidLayerFile;
    if (dense_val != .dict) return error.InvalidLayerFile;
    const triu_dict = if (root.dict.get("dense_triu")) |tv| (if (tv == .dict) tv.dict else null) else null;

    var it = dense_val.dict.iterator();
    while (it.next()) |e| {
        if (e.value_ptr.* != .tensor) continue;
        const tv = e.value_ptr.tensor;
        const name = e.key_ptr.*;
        var z_match: ?ZipEntry = null;
        var suffix_buf: [128]u8 = undefined;
        const suffix = try std.fmt.bufPrint(&suffix_buf, "/data/{s}", .{tv.key});
        for (entries) |ze| {
            if (std.mem.endsWith(u8, ze.name, suffix)) {
                z_match = ze;
                break;
            }
        }
        const ze = z_match orelse return error.InvalidLayerFile;
        const elem_b: usize = if (tv.is_f64) 8 else 4;
        const start_b = tv.offset * elem_b;
        const is_triu = (triu_dict != null and triu_dict.?.get(name) != null);
        const dim: usize = if (is_triu)
            @intCast(triu_dict.?.get(name).?.int)
        else if (tv.shape.len == 2 and tv.shape[0] == tv.shape[1])
            tv.shape[0]
        else
            continue;
        const n_elem: usize = if (is_triu) (dim * (dim + 1)) / 2 else dim * dim;
        const n_bytes = n_elem * elem_b;
        if (start_b + n_bytes > ze.size) return error.DimensionMismatch;
        const blob = try allocator.alloc(u8, n_bytes);
        defer allocator.free(blob);
        try preadAll(file.handle, blob, ze.data_offset + start_b);

        const mat = if (is_triu)
            try unpackSymTriuF64(aa, blob, dim, tv.is_f64)
        else blk: {
            const out = try aa.alloc(f64, dim * dim);
            for (0..dim * dim) |i| {
                const v: f64 = if (tv.is_f64)
                    @bitCast(std.mem.readInt(u64, blob[i * 8 ..][0..8], .little))
                else
                    @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, blob[i * 4 ..][0..4], .little))));
                if (!std.math.isFinite(v)) return error.NonFiniteValue;
                out[i] = v;
            }
            break :blk out;
        };
        try layer.matrices.put(aa, try aa.dupe(u8, name), .{ .dim = dim, .data = mat });
    }
    return layer;
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "H2HT raw .bin layer reader unpacks upper-triangle FP32 symmetrically" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const name = "self_attn.q_proj";
    // Symmetric 3x3: [[1, 2, 3], [2, 4, 5], [3, 5, 6]] -> triu = [1, 2, 3, 4, 5, 6]
    const triu = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    try aw.writer.writeAll("H2HT");
    try aw.writer.writeInt(u32, 1, .little);
    try aw.writer.writeInt(u32, 1, .little);
    try aw.writer.writeInt(u32, name.len, .little);
    try aw.writer.writeInt(u32, 3, .little);
    try aw.writer.writeInt(u32, 1, .little); // triu FP32
    try aw.writer.writeAll(name);
    try aw.writer.writeAll(std.mem.sliceAsBytes(&triu));

    try tmp.dir.writeFile(io, .{ .sub_path = "layer000.bin", .data = aw.written() });
    try tmp.dir.writeFile(io, .{ .sub_path = "manifest.json", .data = "{\"files\":{\"layer000.bin\":\"\"}}" });

    var pbuf: [std.fs.max_path_bytes]u8 = undefined;
    const rlen = try tmp.dir.realPath(io, &pbuf);
    var reader = try HoutReader.open(alloc, io, pbuf[0..rlen]);
    defer reader.deinit();
    var layer = (try reader.loadLayer(io, 0)).?;
    defer layer.deinit();
    const m = layer.get(name).?;
    try std.testing.expectEqual(@as(usize, 3), m.dim);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), m.data[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), m.data[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), m.data[3], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), m.data[5], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 5.0), m.data[7], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 6.0), m.data[8], 1e-12);
}
