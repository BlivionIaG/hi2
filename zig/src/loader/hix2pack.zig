const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const st = @import("safetensors.zig");
const model_config = @import("model_config.zig");

pub const PACK_MAGIC: [8]u8 = "HIX2PACK".*;
pub const PACK_VERSION: u32 = 1;
pub const PACK_FLAG_SINGLE_COPY_MOE: u32 = 8;
pub const PACK_FLAG_ARCH_QWEN4: u32 = 16;
pub const PACK_FLAG_HI2_V5: u32 = 32;
pub const PACK_FLAG_ARCH_LFM3: u32 = 64;
pub const PACK_FLAG_HI2_V6: u32 = 128;
pub const PACK_FLAG_HI2_V6_1: u32 = 256;
pub const HEADER_SIZE: usize = 104;
pub const TOC_FIXED_SIZE: usize = 88;
pub const PAYLOAD_START_ALIGN: usize = 4096;
pub const ENTRY_PAYLOAD_ALIGN: usize = 128;

pub const ModelMeta = struct {
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    hidden_size: u32 = 2304,
    num_layers: u32 = 24,
    vocab_size: u32 = 200_058,
    n_experts: u32 = 128,
    intermediate_size: u32 = 1152,
    flags: u32 = 0,
};

pub const Hix2PackHeader = struct {
    magic: [8]u8,
    version: u32,
    meta: ModelMeta,
    num_entries: u32,
    toc_offset: u64,
    payload_offset: u64,
    payload_bytes: u64,
    sha256: [32]u8,

    pub fn encode(self: *const Hix2PackHeader, out: *[HEADER_SIZE]u8) void {
        @memcpy(out[0..8], &self.magic);
        std.mem.writeInt(u32, out[8..12], self.version, .little);
        std.mem.writeInt(u32, out[12..16], self.meta.tp_world, .little);
        std.mem.writeInt(u32, out[16..20], self.meta.tp_rank, .little);
        std.mem.writeInt(u32, out[20..24], self.meta.hidden_size, .little);
        std.mem.writeInt(u32, out[24..28], self.meta.num_layers, .little);
        std.mem.writeInt(u32, out[28..32], self.meta.vocab_size, .little);
        std.mem.writeInt(u32, out[32..36], self.meta.n_experts, .little);
        std.mem.writeInt(u32, out[36..40], self.meta.intermediate_size, .little);
        std.mem.writeInt(u32, out[40..44], self.num_entries, .little);
        std.mem.writeInt(u32, out[44..48], self.meta.flags, .little);
        std.mem.writeInt(u64, out[48..56], self.toc_offset, .little);
        std.mem.writeInt(u64, out[56..64], self.payload_offset, .little);
        std.mem.writeInt(u64, out[64..72], self.payload_bytes, .little);
        @memcpy(out[72..104], &self.sha256);
    }

    pub fn decode(raw: *const [HEADER_SIZE]u8) !Hix2PackHeader {
        if (!std.mem.eql(u8, raw[0..8], &PACK_MAGIC)) return error.InvalidPackMagic;
        const ver = std.mem.readInt(u32, raw[8..12], .little);
        if (ver != PACK_VERSION) return error.UnsupportedPackVersion;
        var sha: [32]u8 = undefined;
        @memcpy(&sha, raw[72..104]);
        return .{
            .magic = PACK_MAGIC,
            .version = ver,
            .meta = .{
                .tp_world = std.mem.readInt(u32, raw[12..16], .little),
                .tp_rank = std.mem.readInt(u32, raw[16..20], .little),
                .hidden_size = std.mem.readInt(u32, raw[20..24], .little),
                .num_layers = std.mem.readInt(u32, raw[24..28], .little),
                .vocab_size = std.mem.readInt(u32, raw[28..32], .little),
                .n_experts = std.mem.readInt(u32, raw[32..36], .little),
                .intermediate_size = std.mem.readInt(u32, raw[36..40], .little),
                .flags = std.mem.readInt(u32, raw[44..48], .little),
            },
            .num_entries = std.mem.readInt(u32, raw[40..44], .little),
            .toc_offset = std.mem.readInt(u64, raw[48..56], .little),
            .payload_offset = std.mem.readInt(u64, raw[56..64], .little),
            .payload_bytes = std.mem.readInt(u64, raw[64..72], .little),
            .sha256 = sha,
        };
    }
};

pub const Hix2PackEntry = struct {
    name: []u8,
    dtype: st.DType,
    ndim: u8,
    shape: [8]usize,
    data_offset: u64,
    byte_len: u64,

    pub fn shapeSlice(self: *const Hix2PackEntry) []const usize {
        return self.shape[0..self.ndim];
    }
};

pub const PackWriteItem = struct {
    name: []const u8,
    dtype: st.DType,
    shape: []const usize,
    data: []const u8,
};

const alignUp = util.common.alignUp;

fn dtypeToU8(dt: st.DType) u8 {
    return @backingInt(dt);
}

fn u8ToDtype(v: u8) !st.DType {
    return switch (v) {
        0 => .f16,
        1 => .bf16,
        2 => .f32,
        3 => .f64,
        4 => .i8,
        5 => .u8,
        6 => .i16,
        7 => .u16,
        8 => .i32,
        9 => .u32,
        10 => .i64,
        11 => .u64,
        12 => .bool_t,
        13 => .f8_e4m3,
        else => error.UnsupportedDType,
    };
}

const writeAllFd = util.common.writeAllFd;
const preadExactFd = util.common.preadExactFd;

/// Writes an aligned `.hix2pack` file with SHA256 verification over TOC + aligned payload.
pub fn writePackFile(
    allocator: std.mem.Allocator,
    path: []const u8,
    meta: ModelMeta,
    items: []const PackWriteItem,
) !Hix2PackHeader {
    var toc_len: usize = 0;
    var payload_cursor: usize = 0;
    for (items) |it| {
        if (it.shape.len > 8) return error.UnsupportedShapeRank;
        toc_len += TOC_FIXED_SIZE + it.name.len;
        payload_cursor = alignUp(payload_cursor, ENTRY_PAYLOAD_ALIGN);
        payload_cursor += it.data.len;
    }
    const total_payload_bytes = alignUp(payload_cursor, ENTRY_PAYLOAD_ALIGN);
    const toc_offset: usize = HEADER_SIZE;
    const payload_offset: usize = alignUp(toc_offset + toc_len, PAYLOAD_START_ALIGN);
    const pad_between: usize = payload_offset - (toc_offset + toc_len);

    const toc_buf = try allocator.alloc(u8, toc_len);
    defer allocator.free(toc_buf);

    var toc_pos: usize = 0;
    payload_cursor = 0;
    for (items) |it| {
        payload_cursor = alignUp(payload_cursor, ENTRY_PAYLOAD_ALIGN);
        const rec = toc_buf[toc_pos..][0..TOC_FIXED_SIZE];
        @memset(rec, 0);
        std.mem.writeInt(u32, rec[0..4], @intCast(it.name.len), .little);
        rec[4] = dtypeToU8(it.dtype);
        rec[5] = @intCast(it.shape.len);
        for (it.shape, 0..) |d, si| {
            std.mem.writeInt(u64, rec[8 + si * 8 ..][0..8], @intCast(d), .little);
        }
        std.mem.writeInt(u64, rec[72..80], @intCast(payload_cursor), .little);
        std.mem.writeInt(u64, rec[80..88], @intCast(it.data.len), .little);
        toc_pos += TOC_FIXED_SIZE;
        @memcpy(toc_buf[toc_pos..][0..it.name.len], it.name);
        toc_pos += it.name.len;
        payload_cursor += it.data.len;
    }

    var zeros: [4096]u8 = @splat(0);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update(toc_buf);
    var rem_pad = pad_between;
    while (rem_pad > 0) {
        const chunk = @min(rem_pad, zeros.len);
        hasher.update(zeros[0..chunk]);
        rem_pad -= chunk;
    }

    var hash_cursor: usize = 0;
    for (items) |it| {
        const next_off = alignUp(hash_cursor, ENTRY_PAYLOAD_ALIGN);
        if (next_off > hash_cursor) {
            hasher.update(zeros[0..(next_off - hash_cursor)]);
        }
        hasher.update(it.data);
        hash_cursor = next_off + it.data.len;
    }
    if (total_payload_bytes > hash_cursor) {
        hasher.update(zeros[0..(total_payload_bytes - hash_cursor)]);
    }

    var digest: [32]u8 = undefined;
    hasher.final(&digest);

    const hdr = Hix2PackHeader{
        .magic = PACK_MAGIC,
        .version = PACK_VERSION,
        .meta = meta,
        .num_entries = @intCast(items.len),
        .toc_offset = toc_offset,
        .payload_offset = payload_offset,
        .payload_bytes = total_payload_bytes,
        .sha256 = digest,
    };

    var hdr_bytes: [HEADER_SIZE]u8 = undefined;
    hdr.encode(&hdr_bytes);

    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);

    const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(open_rc);
    defer _ = linux.close(fd);

    try writeAllFd(fd, &hdr_bytes);
    try writeAllFd(fd, toc_buf);
    rem_pad = pad_between;
    while (rem_pad > 0) {
        const chunk = @min(rem_pad, zeros.len);
        try writeAllFd(fd, zeros[0..chunk]);
        rem_pad -= chunk;
    }

    var w_cursor: usize = 0;
    for (items) |it| {
        const next_off = alignUp(w_cursor, ENTRY_PAYLOAD_ALIGN);
        if (next_off > w_cursor) {
            try writeAllFd(fd, zeros[0..(next_off - w_cursor)]);
        }
        try writeAllFd(fd, it.data);
        w_cursor = next_off + it.data.len;
    }
    if (total_payload_bytes > w_cursor) {
        try writeAllFd(fd, zeros[0..(total_payload_bytes - w_cursor)]);
    }

    return hdr;
}

pub const PackPlanItem = struct {
    name: []const u8,
    dtype: st.DType,
    shape: []const usize,
    byte_len: u64,
};

pub const PackStreamWriter = struct {
    allocator: std.mem.Allocator,
    fd: linux.fd_t,
    meta: ModelMeta,
    items: []PackPlanItem,
    names_owned: [][]u8,
    shapes_owned: [][8]usize,
    toc_offset: u64,
    payload_offset: u64,
    total_payload_bytes: u64,
    w_cursor: u64 = 0,
    next_idx: usize = 0,
    hasher: std.crypto.hash.sha2.Sha256,

    pub fn begin(
        allocator: std.mem.Allocator,
        path: []const u8,
        meta: ModelMeta,
        plan: []const PackPlanItem,
    ) !PackStreamWriter {
        return beginWithFlags(allocator, path, meta, plan, false);
    }

    pub fn beginExclusive(
        allocator: std.mem.Allocator,
        path: []const u8,
        meta: ModelMeta,
        plan: []const PackPlanItem,
    ) !PackStreamWriter {
        return beginWithFlags(allocator, path, meta, plan, true);
    }

    fn beginWithFlags(
        allocator: std.mem.Allocator,
        path: []const u8,
        meta: ModelMeta,
        plan: []const PackPlanItem,
        exclusive: bool,
    ) !PackStreamWriter {
        var toc_len: usize = 0;
        var payload_cursor: u64 = 0;
        const items = try allocator.alloc(PackPlanItem, plan.len);
        errdefer allocator.free(items);
        const names_owned = try allocator.alloc([]u8, plan.len);
        var inited_n: usize = 0;
        errdefer {
            for (0..inited_n) |i| allocator.free(names_owned[i]);
            allocator.free(names_owned);
        }
        const shapes_owned = try allocator.alloc([8]usize, plan.len);
        errdefer allocator.free(shapes_owned);

        for (plan, 0..) |it, i| {
            if (it.shape.len > 8) return error.UnsupportedShapeRank;
            names_owned[i] = try allocator.dupe(u8, it.name);
            inited_n = i + 1;
            @memset(&shapes_owned[i], 0);
            @memcpy(shapes_owned[i][0..it.shape.len], it.shape);
            const blen: u64 = it.byte_len;
            toc_len += TOC_FIXED_SIZE + it.name.len;
            payload_cursor = alignUpU64(payload_cursor, ENTRY_PAYLOAD_ALIGN);
            payload_cursor += blen;
            items[i] = .{
                .name = names_owned[i],
                .dtype = it.dtype,
                .shape = shapes_owned[i][0..it.shape.len],
                .byte_len = blen,
            };
        }
        const total_payload_bytes = alignUpU64(payload_cursor, ENTRY_PAYLOAD_ALIGN);
        const toc_offset: u64 = HEADER_SIZE;
        const payload_offset: u64 = alignUpU64(toc_offset + toc_len, PAYLOAD_START_ALIGN);
        const pad_between: usize = @intCast(payload_offset - (toc_offset + toc_len));

        const toc_buf = try allocator.alloc(u8, toc_len);
        defer allocator.free(toc_buf);

        var toc_pos: usize = 0;
        payload_cursor = 0;
        for (items) |it| {
            payload_cursor = alignUpU64(payload_cursor, ENTRY_PAYLOAD_ALIGN);
            const rec = toc_buf[toc_pos..][0..TOC_FIXED_SIZE];
            @memset(rec, 0);
            std.mem.writeInt(u32, rec[0..4], @intCast(it.name.len), .little);
            rec[4] = dtypeToU8(it.dtype);
            rec[5] = @intCast(it.shape.len);
            for (it.shape, 0..) |d, si| {
                std.mem.writeInt(u64, rec[8 + si * 8 ..][0..8], @intCast(d), .little);
            }
            std.mem.writeInt(u64, rec[72..80], payload_cursor, .little);
            std.mem.writeInt(u64, rec[80..88], it.byte_len, .little);
            toc_pos += TOC_FIXED_SIZE;
            @memcpy(toc_buf[toc_pos..][0..it.name.len], it.name);
            toc_pos += it.name.len;
            payload_cursor += it.byte_len;
        }

        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        const open_flags: linux.O = if (exclusive)
            .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true }
        else
            .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true };
        const open_rc = linux.open(path_z.ptr, open_flags, 0o644);
        if (linux.errno(open_rc) != .SUCCESS) {
            if (exclusive and linux.errno(open_rc) == .EXIST) return error.PathAlreadyExists;
            return error.OpenFailed;
        }
        const fd: linux.fd_t = @intCast(open_rc);
        errdefer _ = linux.close(fd);
        errdefer if (exclusive) {
            _ = linux.unlink(path_z.ptr);
        };

        var zeros: [4096]u8 = @splat(0);
        try writeAllFd(fd, zeros[0..HEADER_SIZE]);
        try writeAllFd(fd, toc_buf);

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(toc_buf);
        var rem_pad = pad_between;
        while (rem_pad > 0) {
            const chunk = @min(rem_pad, zeros.len);
            try writeAllFd(fd, zeros[0..chunk]);
            hasher.update(zeros[0..chunk]);
            rem_pad -= chunk;
        }

        return .{
            .allocator = allocator,
            .fd = fd,
            .meta = meta,
            .items = items,
            .names_owned = names_owned,
            .shapes_owned = shapes_owned,
            .toc_offset = toc_offset,
            .payload_offset = payload_offset,
            .total_payload_bytes = total_payload_bytes,
            .hasher = hasher,
        };
    }

    pub fn writeNextEntry(self: *PackStreamWriter, name: []const u8, data: []const u8) !void {
        if (self.next_idx >= self.items.len) return error.TooManyEntries;
        const expected = &self.items[self.next_idx];
        if (!std.mem.eql(u8, expected.name, name) or data.len != expected.byte_len) {
            return error.StreamPlanMismatch;
        }
        const next_off = alignUpU64(self.w_cursor, ENTRY_PAYLOAD_ALIGN);
        if (next_off > self.w_cursor) {
            var zeros: [ENTRY_PAYLOAD_ALIGN]u8 = @splat(0);
            const pad_n: usize = @intCast(next_off - self.w_cursor);
            try writeAllFd(self.fd, zeros[0..pad_n]);
            self.hasher.update(zeros[0..pad_n]);
        }
        try writeAllFd(self.fd, data);
        self.hasher.update(data);
        self.w_cursor = next_off + data.len;
        self.next_idx += 1;
    }

    pub fn finish(self: *PackStreamWriter) !Hix2PackHeader {
        if (self.next_idx != self.items.len) return error.IncompleteStreamPack;
        if (self.total_payload_bytes > self.w_cursor) {
            var zeros: [ENTRY_PAYLOAD_ALIGN]u8 = @splat(0);
            const pad_n: usize = @intCast(self.total_payload_bytes - self.w_cursor);
            try writeAllFd(self.fd, zeros[0..pad_n]);
            self.hasher.update(zeros[0..pad_n]);
        }
        var digest: [32]u8 = undefined;
        self.hasher.final(&digest);
        const hdr = Hix2PackHeader{
            .magic = PACK_MAGIC,
            .version = PACK_VERSION,
            .meta = self.meta,
            .num_entries = @intCast(self.items.len),
            .toc_offset = self.toc_offset,
            .payload_offset = self.payload_offset,
            .payload_bytes = self.total_payload_bytes,
            .sha256 = digest,
        };
        var hdr_bytes: [HEADER_SIZE]u8 = undefined;
        hdr.encode(&hdr_bytes);
        if (linux.errno(linux.lseek(self.fd, 0, linux.SEEK.SET)) != .SUCCESS) return error.SeekFailed;
        try writeAllFd(self.fd, &hdr_bytes);
        return hdr;
    }

    pub fn deinit(self: *PackStreamWriter) void {
        _ = linux.close(self.fd);
        for (self.names_owned) |n| self.allocator.free(n);
        self.allocator.free(self.names_owned);
        self.allocator.free(self.shapes_owned);
        self.allocator.free(self.items);
    }
};

const alignUpU64 = util.common.alignUpU64;

pub const Hix2PackFile = struct {
    allocator: std.mem.Allocator,
    header: Hix2PackHeader,
    entries: []Hix2PackEntry,
    payload: []align(ENTRY_PAYLOAD_ALIGN) u8,
    used_io_uring: bool,

    pub fn open(allocator: std.mem.Allocator, path: []const u8, use_io_uring: bool) !Hix2PackFile {
        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(open_rc);
        defer _ = linux.close(fd);

        var hdr_bytes: [HEADER_SIZE]u8 = undefined;
        try preadExactFd(fd, &hdr_bytes, 0);
        const hdr = try Hix2PackHeader.decode(&hdr_bytes);

        if (hdr.payload_offset < hdr.toc_offset) return error.InvalidPackLayout;
        const meta_region_len: usize = @intCast(hdr.payload_offset - hdr.toc_offset);
        if (meta_region_len > 256 * 1024 * 1024) return error.InvalidPackLayout;

        const meta_region = try allocator.alloc(u8, meta_region_len);
        defer allocator.free(meta_region);
        try preadExactFd(fd, meta_region, hdr.toc_offset);

        var entries = try allocator.alloc(Hix2PackEntry, hdr.num_entries);
        var inited_entries: usize = 0;
        errdefer {
            for (0..inited_entries) |i| allocator.free(entries[i].name);
            allocator.free(entries);
        }

        var pos: usize = 0;
        for (0..hdr.num_entries) |i| {
            if (pos + TOC_FIXED_SIZE > meta_region_len) return error.InvalidPackLayout;
            const rec = meta_region[pos..][0..TOC_FIXED_SIZE];
            const name_len: usize = std.mem.readInt(u32, rec[0..4], .little);
            const dtype = try u8ToDtype(rec[4]);
            const ndim = rec[5];
            if (ndim > 8) return error.UnsupportedShapeRank;
            var shape: [8]usize = @splat(0);
            for (0..ndim) |si| {
                shape[si] = @intCast(std.mem.readInt(u64, rec[8 + si * 8 ..][0..8], .little));
            }
            const data_off = std.mem.readInt(u64, rec[72..80], .little);
            const byte_len = std.mem.readInt(u64, rec[80..88], .little);
            pos += TOC_FIXED_SIZE;
            if (pos + name_len > meta_region_len) return error.InvalidPackLayout;
            if (data_off > hdr.payload_bytes or byte_len > hdr.payload_bytes - data_off) {
                return error.InvalidPackLayout;
            }
            const name_dup = try allocator.dupe(u8, meta_region[pos..][0..name_len]);
            entries[i] = .{
                .name = name_dup,
                .dtype = dtype,
                .ndim = ndim,
                .shape = shape,
                .data_offset = data_off,
                .byte_len = byte_len,
            };
            pos += name_len;
            inited_entries += 1;
        }

        const payload_len: usize = @intCast(hdr.payload_bytes);
        const payload = try allocator.alignedAlloc(u8, .fromByteUnits(ENTRY_PAYLOAD_ALIGN), payload_len);
        errdefer allocator.free(payload);

        var io_uring_used = false;
        if (use_io_uring and payload_len > 0) {
            io_uring_used = try readPayloadViaIoUring(fd, payload, hdr.payload_offset);
        }
        if (!io_uring_used and payload_len > 0) {
            try preadExactFd(fd, payload, hdr.payload_offset);
        }

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(meta_region);
        hasher.update(payload);
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        if (!std.mem.eql(u8, &digest, &hdr.sha256)) {
            return error.ChecksumMismatch;
        }

        return .{
            .allocator = allocator,
            .header = hdr,
            .entries = entries,
            .payload = payload,
            .used_io_uring = io_uring_used,
        };
    }

    pub fn deinit(self: *Hix2PackFile) void {
        for (self.entries) |e| self.allocator.free(e.name);
        self.allocator.free(self.entries);
        self.allocator.free(self.payload);
    }

    pub fn getEntry(self: *const Hix2PackFile, name: []const u8) ?*const Hix2PackEntry {
        for (self.entries) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn entryBytes(self: *const Hix2PackFile, e: *const Hix2PackEntry) []const u8 {
        const s: usize = @intCast(e.data_offset);
        const n: usize = @intCast(e.byte_len);
        return self.payload[s..][0..n];
    }
};

const LazyIoRing = struct {
    ring: ?linux.IoUring = null,
    init_attempted: bool = false,
};

pub fn parseMemAvailableBytes(meminfo: []const u8) ?u64 {
    var lines = std.mem.splitScalar(u8, meminfo, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (!std.mem.startsWith(u8, line, "MemAvailable:")) continue;
        var rest = std.mem.trimStart(u8, line["MemAvailable:".len..], " \t");
        if (rest.len == 0) return null;
        var end: usize = 0;
        while (end < rest.len and rest[end] >= '0' and rest[end] <= '9') : (end += 1) {}
        if (end == 0) return null;
        const val = std.fmt.parseInt(u64, rest[0..end], 10) catch return null;
        const unit = std.mem.trim(u8, rest[end..], " \t");
        if (unit.len == 0 or std.mem.eql(u8, unit, "kB") or std.mem.eql(u8, unit, "KB")) {
            return val *| 1024;
        }
        if (std.mem.eql(u8, unit, "MB")) return val *| (1024 * 1024);
        if (std.mem.eql(u8, unit, "B")) return val;
        return val *| 1024;
    }
    return null;
}

fn readLinuxMemAvailableBytes() ?u64 {
    const rc = linux.open("/proc/meminfo", .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);

    var buf: [4096]u8 = undefined;
    var filled: usize = 0;
    while (filled < buf.len) {
        const rrc = linux.read(fd, buf[filled..].ptr, buf.len - filled);
        const err = linux.errno(rrc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) break;
        const n: usize = @intCast(rrc);
        if (n == 0) break;
        filled += n;
    }
    return parseMemAvailableBytes(buf[0..filled]);
}

pub fn shouldDropPageCacheForMem(pack_bytes: u64, mem_avail: ?u64) bool {
    const headroom_bytes: u64 = 64 * 1024 * 1024 * 1024;
    const avail = mem_avail orelse return true;
    return avail < pack_bytes +| headroom_bytes;
}

pub fn shouldDropPageCache(pack_bytes: u64) bool {
    if (util.env.getDropPageCacheOverride()) |override| return override;
    return shouldDropPageCacheForMem(pack_bytes, readLinuxMemAvailableBytes());
}

/// Streaming reader keeping `< 350 MiB` host RAM by reading individual `.hix2pack`
/// entries via `io_uring` directly on demand instead of buffering all payload in RAM.
pub const Hix2PackStream = struct {
    allocator: std.mem.Allocator,
    fd: linux.fd_t,
    header: Hix2PackHeader,
    entries: []Hix2PackEntry,
    name_map: std.StringHashMap(usize),
    use_io_uring: bool,
    drop_page_cache: bool = true,
    lazy_ring: ?*LazyIoRing = null,

    pub fn open(allocator: std.mem.Allocator, path: []const u8, use_io_uring: bool, verify_sha256: bool) !Hix2PackStream {
        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(open_rc);
        errdefer _ = linux.close(fd);

        var hdr_bytes: [HEADER_SIZE]u8 = undefined;
        try preadExactFd(fd, &hdr_bytes, 0);
        const hdr = try Hix2PackHeader.decode(&hdr_bytes);

        if (hdr.payload_offset < hdr.toc_offset) return error.InvalidPackLayout;
        const meta_region_len: usize = @intCast(hdr.payload_offset - hdr.toc_offset);
        if (meta_region_len > 256 * 1024 * 1024) return error.InvalidPackLayout;

        const meta_region = try allocator.alloc(u8, meta_region_len);
        defer allocator.free(meta_region);
        try preadExactFd(fd, meta_region, hdr.toc_offset);

        if (verify_sha256) {
            var hasher = std.crypto.hash.sha2.Sha256.init(.{});
            hasher.update(meta_region);
            const chunk_sz: usize = 16 * 1024 * 1024;
            const buf = try allocator.alloc(u8, chunk_sz);
            defer allocator.free(buf);
            var rem: u64 = hdr.payload_bytes;
            var off: u64 = hdr.payload_offset;
            while (rem > 0) {
                const take: usize = @intCast(@min(rem, @as(u64, chunk_sz)));
                try preadExactFd(fd, buf[0..take], off);
                hasher.update(buf[0..take]);
                off += take;
                rem -= take;
            }
            var digest: [32]u8 = undefined;
            hasher.final(&digest);
            if (!std.mem.eql(u8, &digest, &hdr.sha256)) return error.ChecksumMismatch;
        }

        var entries = try allocator.alloc(Hix2PackEntry, hdr.num_entries);
        var inited_entries: usize = 0;
        errdefer {
            for (0..inited_entries) |i| allocator.free(entries[i].name);
            allocator.free(entries);
        }
        var name_map = std.StringHashMap(usize).init(allocator);
        errdefer name_map.deinit();

        var pos: usize = 0;
        for (0..hdr.num_entries) |i| {
            if (pos + TOC_FIXED_SIZE > meta_region_len) return error.InvalidPackLayout;
            const rec = meta_region[pos..][0..TOC_FIXED_SIZE];
            const name_len: usize = std.mem.readInt(u32, rec[0..4], .little);
            const dtype = try u8ToDtype(rec[4]);
            const ndim = rec[5];
            if (ndim > 8) return error.UnsupportedShapeRank;
            var shape: [8]usize = @splat(0);
            for (0..ndim) |si| {
                shape[si] = @intCast(std.mem.readInt(u64, rec[8 + si * 8 ..][0..8], .little));
            }
            const data_off = std.mem.readInt(u64, rec[72..80], .little);
            const byte_len = std.mem.readInt(u64, rec[80..88], .little);
            pos += TOC_FIXED_SIZE;
            if (pos + name_len > meta_region_len) return error.InvalidPackLayout;
            if (data_off > hdr.payload_bytes or byte_len > hdr.payload_bytes - data_off) {
                return error.InvalidPackLayout;
            }
            const name_dup = try allocator.dupe(u8, meta_region[pos..][0..name_len]);
            entries[i] = .{
                .name = name_dup,
                .dtype = dtype,
                .ndim = ndim,
                .shape = shape,
                .data_offset = data_off,
                .byte_len = byte_len,
            };
            try name_map.put(name_dup, i);
            pos += name_len;
            inited_entries += 1;
        }

        const lazy_ring: ?*LazyIoRing = if (use_io_uring) blk_lr: {
            const lr = try allocator.create(LazyIoRing);
            lr.* = .{};
            break :blk_lr lr;
        } else null;

        return .{
            .allocator = allocator,
            .fd = fd,
            .header = hdr,
            .entries = entries,
            .name_map = name_map,
            .use_io_uring = use_io_uring,
            .drop_page_cache = shouldDropPageCache(hdr.payload_offset +| hdr.payload_bytes),
            .lazy_ring = lazy_ring,
        };
    }

    pub fn deinit(self: *Hix2PackStream) void {
        if (self.lazy_ring) |lr| {
            if (lr.ring) |*ring| ring.deinit();
            self.allocator.destroy(lr);
        }
        _ = linux.close(self.fd);
        self.name_map.deinit();
        for (self.entries) |e| self.allocator.free(e.name);
        self.allocator.free(self.entries);
    }

    pub fn getEntry(self: *const Hix2PackStream, name: []const u8) ?*const Hix2PackEntry {
        const idx = self.name_map.get(name) orelse return null;
        return &self.entries[idx];
    }

    pub fn readEntryInto(self: *const Hix2PackStream, e: *const Hix2PackEntry, dst: []u8) !void {
        if (dst.len != e.byte_len) return error.LengthMismatch;
        if (dst.len == 0) return;
        const abs_off = self.header.payload_offset + e.data_offset;
        if (self.use_io_uring and dst.len >= 64 * 1024) {
            if (self.lazy_ring) |lr| {
                if (!lr.init_attempted) {
                    lr.init_attempted = true;
                    lr.ring = linux.IoUring.init(64, 0) catch null;
                }
                if (lr.ring) |*ring| {
                    try readPayloadViaRing(ring, self.fd, dst, abs_off);
                    return;
                }
            }
        }
        try preadExactFd(self.fd, dst, abs_off);
    }

    /// Thread-safe pread entry read bypassing the single shared `IoUring` instance.
    pub fn readEntryIntoPread(self: *const Hix2PackStream, e: *const Hix2PackEntry, dst: []u8) !void {
        if (dst.len != e.byte_len) return error.LengthMismatch;
        if (dst.len == 0) return;
        const abs_off = self.header.payload_offset + e.data_offset;
        try preadExactFd(self.fd, dst, abs_off);
    }

    pub fn readEntryAlloc(self: *const Hix2PackStream, allocator: std.mem.Allocator, name: []const u8) ![]align(64) u8 {
        const e = self.getEntry(name) orelse return error.MissingEntry;
        const len: usize = @intCast(e.byte_len);
        const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), len);
        errdefer allocator.free(buf);
        try self.readEntryInto(e, buf);
        return buf;
    }

    pub fn dropEntryPageCache(self: *const Hix2PackStream, e: *const Hix2PackEntry) void {
        if (e.byte_len == 0) return;
        const abs_off: u64 = self.header.payload_offset + e.data_offset;
        if (comptime @hasField(linux.SYS, "fadvise64")) {
            const POSIX_FADV_DONTNEED: usize = 4;
            _ = linux.syscall4(
                .fadvise64,
                @as(usize, @bitCast(@as(isize, self.fd))),
                @intCast(abs_off),
                @intCast(e.byte_len),
                POSIX_FADV_DONTNEED,
            );
        }
    }

    pub fn readEntryAllocDropCache(self: *const Hix2PackStream, allocator: std.mem.Allocator, name: []const u8) ![]align(64) u8 {
        const e = self.getEntry(name) orelse return error.MissingEntry;
        const len: usize = @intCast(e.byte_len);
        const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), len);
        errdefer allocator.free(buf);
        try self.readEntryInto(e, buf);
        if (self.drop_page_cache) {
            self.dropEntryPageCache(e);
        }
        return buf;
    }

    pub fn readEntryOptAlloc(self: *const Hix2PackStream, allocator: std.mem.Allocator, name: []const u8) !?[]align(64) u8 {
        const e = self.getEntry(name) orelse return null;
        const len: usize = @intCast(e.byte_len);
        const buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), len);
        errdefer allocator.free(buf);
        try self.readEntryInto(e, buf);
        return buf;
    }

    pub fn mmapReadOnly(self: *const Hix2PackStream) ![]align(4096) const u8 {
        const sz_rc = linux.lseek(self.fd, 0, linux.SEEK.END);
        if (linux.errno(sz_rc) != .SUCCESS) return error.SeekFailed;
        const file_size: usize = @intCast(sz_rc);
        if (file_size == 0) return error.InvalidPackLayout;
        const map_rc = linux.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .SHARED },
            self.fd,
            0,
        );
        if (linux.errno(map_rc) != .SUCCESS) return error.MmapFailed;
        const ptr: [*]align(4096) const u8 = @ptrFromInt(map_rc);
        return ptr[0..file_size];
    }

    pub fn munmapReadOnly(buf: []align(4096) const u8) void {
        if (buf.len == 0) return;
        _ = linux.munmap(@constCast(buf.ptr), buf.len);
    }
};

fn readPayloadViaIoUring(fd: linux.fd_t, dst: []u8, base_offset: u64) !bool {
    var ring = linux.IoUring.init(64, 0) catch return false;
    defer ring.deinit();
    try readPayloadViaRing(&ring, fd, dst, base_offset);
    return true;
}

fn readPayloadViaRing(ring: *linux.IoUring, fd: linux.fd_t, dst: []u8, base_offset: u64) !void {
    const chunk_size: usize = 2 * 1024 * 1024;
    const max_inflight: usize = 32;
    var next_off: usize = 0;

    while (next_off < dst.len) {
        var submitted_chunks: usize = 0;
        var chunk_offs: [max_inflight]usize = undefined;
        var chunk_lens: [max_inflight]usize = undefined;

        while (submitted_chunks < max_inflight and next_off < dst.len) {
            const take = @min(chunk_size, dst.len - next_off);
            chunk_offs[submitted_chunks] = next_off;
            chunk_lens[submitted_chunks] = take;
            _ = try ring.read(@intCast(submitted_chunks), fd, .{ .buffer = dst[next_off..][0..take] }, base_offset + next_off);
            next_off += take;
            submitted_chunks += 1;
        }

        _ = try ring.submit_and_wait(@intCast(submitted_chunks));
        var done_count: usize = 0;
        var cqes: [64]linux.io_uring_cqe = undefined;
        var first_err: ?anyerror = null;
        while (done_count < submitted_chunks) {
            const got = ring.copy_cqes(&cqes, 1) catch |err| {
                if (first_err == null) first_err = err;
                break;
            };
            for (cqes[0..got]) |cqe| {
                done_count += 1;
                if (cqe.res < 0) {
                    if (first_err == null) first_err = error.ReadFailed;
                    continue;
                }
                const idx: usize = @intCast(cqe.user_data);
                const got_bytes: usize = @intCast(cqe.res);
                if (got_bytes < chunk_lens[idx]) {
                    preadExactFd(
                        fd,
                        dst[chunk_offs[idx] + got_bytes .. chunk_offs[idx] + chunk_lens[idx]],
                        base_offset + chunk_offs[idx] + got_bytes,
                    ) catch |err| {
                        if (first_err == null) first_err = err;
                    };
                }
            }
        }
        if (first_err) |err| return err;
    }
}

/// Reads `meta.config_json` (and optional `meta.generation_config_json`) embedded inside `.hix2pack`.
pub fn loadModelConfigFromPack(allocator: std.mem.Allocator, pack: *const Hix2PackStream) !?model_config.ModelConfig {
    const cfg_bytes = (try pack.readEntryOptAlloc(allocator, "meta.config_json")) orelse return null;
    defer allocator.free(cfg_bytes);
    var mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    if (try pack.readEntryOptAlloc(allocator, "meta.generation_config_json")) |gen_bytes| {
        defer allocator.free(gen_bytes);
        mc.applyGenerationConfigJson(allocator, gen_bytes);
    }
    return mc;
}

pub fn unlinkPath(allocator: std.mem.Allocator, path: []const u8) void {
    const z = allocator.allocSentinel(u8, path.len, 0) catch return;
    defer allocator.free(z);
    @memcpy(z, path);
    _ = linux.unlink(z.ptr);
}

test "hix2pack write, read, and SHA256 tamper detection" {
    const allocator = std.testing.allocator;
    const pid: u32 = @intCast(linux.getpid());
    const p = try std.fmt.allocPrint(allocator, "/tmp/hix2_unit_{d}.hix2pack", .{pid});
    defer allocator.free(p);
    defer unlinkPath(allocator, p);

    var a_data = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    var b_data = [_]u8{ 0xAA, 0xBB, 0xCC, 0xDD };
    const hdr = try writePackFile(allocator, p, .{}, &.{
        .{ .name = "embed_tokens.weight", .dtype = .f16, .shape = &.{ 2, 2 }, .data = &a_data },
        .{ .name = "norm.weight", .dtype = .u8, .shape = &.{4}, .data = &b_data },
    });
    try std.testing.expectEqual(@as(u32, 2), hdr.num_entries);

    var pf = try Hix2PackFile.open(allocator, p, false);
    defer pf.deinit();
    const ea = pf.getEntry("embed_tokens.weight").?;
    try std.testing.expectEqualSlices(u8, &a_data, pf.entryBytes(ea));
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(pf.entryBytes(ea).ptr) % ENTRY_PAYLOAD_ALIGN);

    const eb = pf.getEntry("norm.weight").?;
    try std.testing.expectEqualSlices(u8, &b_data, pf.entryBytes(eb));
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(pf.entryBytes(eb).ptr) % ENTRY_PAYLOAD_ALIGN);

    // Corrupt one payload byte on disk and verify ChecksumMismatch.
    const pz = try allocator.allocSentinel(u8, p.len, 0);
    defer allocator.free(pz);
    @memcpy(pz, p);
    const rc = linux.open(pz.ptr, .{ .ACCMODE = .RDWR }, 0);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(rc));
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);
    _ = linux.lseek(fd, @intCast(hdr.payload_offset), linux.SEEK.SET);
    var bad = [_]u8{0xFF};
    try writeAllFd(fd, &bad);

    try std.testing.expectError(error.ChecksumMismatch, Hix2PackFile.open(allocator, p, false));
}

test "PackStreamWriter and Hix2PackStream round-trip with SHA256 verify" {
    const allocator = std.testing.allocator;
    const pid: u32 = @intCast(linux.getpid());
    const p = try std.fmt.allocPrint(allocator, "/tmp/hix2_stream_{d}.hix2pack", .{pid});
    defer allocator.free(p);
    defer unlinkPath(allocator, p);

    const buf_a = [_]u8{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80 };
    const buf_b = [_]u8{ 0xFE, 0xED, 0xFA, 0xCE, 0xCA, 0xFE };
    const plan = [_]PackPlanItem{
        .{ .name = "first.tensor", .dtype = .f16, .shape = &.{ 2, 2 }, .byte_len = buf_a.len },
        .{ .name = "second.tensor", .dtype = .u8, .shape = &.{buf_b.len}, .byte_len = buf_b.len },
    };
    var sw = try PackStreamWriter.begin(allocator, p, .{ .hidden_size = 2304, .flags = 7 }, &plan);
    defer sw.deinit();
    try sw.writeNextEntry("first.tensor", &buf_a);
    try sw.writeNextEntry("second.tensor", &buf_b);
    const hdr = try sw.finish();
    try std.testing.expectEqual(@as(u32, 2), hdr.num_entries);
    try std.testing.expectEqual(@as(u32, 7), hdr.meta.flags);

    var ps = try Hix2PackStream.open(allocator, p, false, true);
    defer ps.deinit();
    const got_a = try ps.readEntryAlloc(allocator, "first.tensor");
    defer allocator.free(got_a);
    const got_b = try ps.readEntryAlloc(allocator, "second.tensor");
    defer allocator.free(got_b);
    try std.testing.expectEqualSlices(u8, &buf_a, got_a);
    try std.testing.expectEqualSlices(u8, &buf_b, got_b);
    const got_a_drop = try ps.readEntryAllocDropCache(allocator, "first.tensor");
    defer allocator.free(got_a_drop);
    try std.testing.expectEqualSlices(u8, &buf_a, got_a_drop);
    try std.testing.expect((try ps.readEntryOptAlloc(allocator, "missing.tensor")) == null);
}

test "parseMemAvailableBytes and shouldDropPageCache policy" {
    const sample =
        \\MemTotal:       527490304 kB
        \\MemFree:        142000000 kB
        \\MemAvailable:   425924948 kB
        \\Buffers:           102400 kB
    ;
    try std.testing.expectEqual(@as(?u64, 425_924_948 * 1024), parseMemAvailableBytes(sample));
    try std.testing.expectEqual(@as(?u64, null), parseMemAvailableBytes("MemTotal: 100 kB\n"));

    const gib: u64 = 1024 * 1024 * 1024;
    try std.testing.expect(shouldDropPageCacheForMem(1, null));
    try std.testing.expect(shouldDropPageCacheForMem(1, 16 * gib));
    try std.testing.expect(shouldDropPageCacheForMem(1, 64 * gib));
    try std.testing.expect(!shouldDropPageCacheForMem(1, 65 * gib));
    try std.testing.expect(!shouldDropPageCacheForMem(121 * gib, 500 * gib));
    try std.testing.expect(shouldDropPageCacheForMem(std.math.maxInt(u64), 500 * gib));

    if (readLinuxMemAvailableBytes()) |avail| {
        if (!util.env.isPresent(util.env.Names.drop_page_cache)) {
            if (avail > 64 * gib) {
                try std.testing.expect(!shouldDropPageCache(1));
            } else {
                try std.testing.expect(shouldDropPageCache(1));
            }
            try std.testing.expect(shouldDropPageCache(avail));
        }
    }
}
