const std = @import("std");
const hal = @import("hal.zig");

pub const PT_LOAD: u32 = 1;
pub const PT_NOTE: u32 = 4;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_DYNSYM: u32 = 11;
pub const NT_AMDGPU_METADATA: u32 = 32;

pub const LoadSegment = struct {
    file_off: usize,
    vaddr: u64,
    filesz: usize,
    memsz: u64,
};

pub const ParsedKernel = struct {
    name: []const u8,
    symbol_off: u64, // offset from min_vaddr
    kernarg_segment_size: u32,
    group_segment_fixed_size: u32,
    private_segment_fixed_size: u32,
    hidden_offset: ?u32,
    vgpr_count: u32 = 0,
    kd_vgprs: u32 = 0,
    sgpr_count: u32 = 0,
    wavefront_size: u32 = 32,
};

pub const ParsedElf = struct {
    min_vaddr: u64,
    total_size: u64,
    segments: []LoadSegment,
    kernels: []ParsedKernel,

    pub fn deinit(self: *ParsedElf, allocator: std.mem.Allocator) void {
        for (self.kernels) |k| allocator.free(k.name);
        allocator.free(self.segments);
        allocator.free(self.kernels);
    }
};

fn readU16(b: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, b[off..][0..2], .little);
}

fn readU32(b: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, b[off..][0..4], .little);
}

fn readU64(b: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, b[off..][0..8], .little);
}

const MpVal = union(enum) {
    int: i64,
    uint: u64,
    str: []const u8,
    arr: []MpVal,
    map: []MpEntry,
    other: void,

    const MpEntry = struct {
        key: []const u8,
        val: MpVal,
    };

    fn asU32(self: MpVal) ?u32 {
        return switch (self) {
            .uint => |u| if (u <= std.math.maxInt(u32)) @intCast(u) else null,
            .int => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
            else => null,
        };
    }

    fn asStr(self: MpVal) ?[]const u8 {
        return switch (self) {
            .str => |s| s,
            else => null,
        };
    }

    fn get(self: MpVal, key: []const u8) ?MpVal {
        return switch (self) {
            .map => |entries| {
                for (entries) |e| {
                    if (std.mem.eql(u8, e.key, key)) return e.val;
                }
                return null;
            },
            else => null,
        };
    }
};

fn mpReadStr(b: []const u8, pos: *usize, n: usize) !MpVal {
    if (pos.* + n > b.len) return error.InvalidElf;
    const s = b[pos.* .. pos.* + n];
    pos.* += n;
    return .{ .str = s };
}

fn mpReadArr(alloc: std.mem.Allocator, b: []const u8, pos: *usize, n: usize) !MpVal {
    const arr = try alloc.alloc(MpVal, n);
    for (arr) |*slot| {
        slot.* = try mpDecode(alloc, b, pos);
    }
    return .{ .arr = arr };
}

fn mpReadMap(alloc: std.mem.Allocator, b: []const u8, pos: *usize, n: usize) !MpVal {
    const entries = try alloc.alloc(MpVal.MpEntry, n);
    for (entries) |*e| {
        const k = try mpDecode(alloc, b, pos);
        const ks = k.asStr() orelse "";
        const v = try mpDecode(alloc, b, pos);
        e.* = .{ .key = ks, .val = v };
    }
    return .{ .map = entries };
}

fn mpDecode(alloc: std.mem.Allocator, b: []const u8, pos: *usize) anyerror!MpVal {
    if (pos.* >= b.len) return error.InvalidElf;
    const tag = b[pos.*];
    pos.* += 1;
    return switch (tag) {
        0x00...0x7f => .{ .uint = tag },
        0xe0...0xff => .{ .int = @as(i8, @bitCast(tag)) },
        0x80...0x8f => mpReadMap(alloc, b, pos, tag & 0x0f),
        0x90...0x9f => mpReadArr(alloc, b, pos, tag & 0x0f),
        0xa0...0xbf => mpReadStr(b, pos, tag & 0x1f),
        0xc0, 0xc2, 0xc3 => .{ .other = {} },
        0xc4 => {
            if (pos.* >= b.len) return error.InvalidElf;
            const n = b[pos.*];
            pos.* += 1;
            if (pos.* + n > b.len) return error.InvalidElf;
            pos.* += n;
            return .{ .other = {} };
        },
        0xc5 => {
            if (pos.* + 2 > b.len) return error.InvalidElf;
            const n = std.mem.readInt(u16, b[pos.*..][0..2], .big);
            pos.* += 2;
            if (pos.* + n > b.len) return error.InvalidElf;
            pos.* += n;
            return .{ .other = {} };
        },
        0xc6 => {
            if (pos.* + 4 > b.len) return error.InvalidElf;
            const n = std.mem.readInt(u32, b[pos.*..][0..4], .big);
            pos.* += 4;
            if (pos.* + n > b.len) return error.InvalidElf;
            pos.* += n;
            return .{ .other = {} };
        },
        0xcc => {
            if (pos.* >= b.len) return error.InvalidElf;
            const v = b[pos.*];
            pos.* += 1;
            return .{ .uint = v };
        },
        0xcd => {
            if (pos.* + 2 > b.len) return error.InvalidElf;
            const v = std.mem.readInt(u16, b[pos.*..][0..2], .big);
            pos.* += 2;
            return .{ .uint = v };
        },
        0xce => {
            if (pos.* + 4 > b.len) return error.InvalidElf;
            const v = std.mem.readInt(u32, b[pos.*..][0..4], .big);
            pos.* += 4;
            return .{ .uint = v };
        },
        0xcf => {
            if (pos.* + 8 > b.len) return error.InvalidElf;
            const v = std.mem.readInt(u64, b[pos.*..][0..8], .big);
            pos.* += 8;
            return .{ .uint = v };
        },
        0xd0 => {
            if (pos.* >= b.len) return error.InvalidElf;
            const v: i8 = @bitCast(b[pos.*]);
            pos.* += 1;
            return .{ .int = v };
        },
        0xd1 => {
            if (pos.* + 2 > b.len) return error.InvalidElf;
            const v = std.mem.readInt(i16, b[pos.*..][0..2], .big);
            pos.* += 2;
            return .{ .int = v };
        },
        0xd2 => {
            if (pos.* + 4 > b.len) return error.InvalidElf;
            const v = std.mem.readInt(i32, b[pos.*..][0..4], .big);
            pos.* += 4;
            return .{ .int = v };
        },
        0xd3 => {
            if (pos.* + 8 > b.len) return error.InvalidElf;
            const v = std.mem.readInt(i64, b[pos.*..][0..8], .big);
            pos.* += 8;
            return .{ .int = v };
        },
        0xd9 => {
            if (pos.* >= b.len) return error.InvalidElf;
            const n = b[pos.*];
            pos.* += 1;
            return mpReadStr(b, pos, n);
        },
        0xda => {
            if (pos.* + 2 > b.len) return error.InvalidElf;
            const n = std.mem.readInt(u16, b[pos.*..][0..2], .big);
            pos.* += 2;
            return mpReadStr(b, pos, n);
        },
        0xdb => {
            if (pos.* + 4 > b.len) return error.InvalidElf;
            const n = std.mem.readInt(u32, b[pos.*..][0..4], .big);
            pos.* += 4;
            return mpReadStr(b, pos, n);
        },
        0xdc => {
            if (pos.* + 2 > b.len) return error.InvalidElf;
            const n = std.mem.readInt(u16, b[pos.*..][0..2], .big);
            pos.* += 2;
            return mpReadArr(alloc, b, pos, n);
        },
        0xdd => {
            if (pos.* + 4 > b.len) return error.InvalidElf;
            const n = std.mem.readInt(u32, b[pos.*..][0..4], .big);
            pos.* += 4;
            return mpReadArr(alloc, b, pos, n);
        },
        0xde => {
            if (pos.* + 2 > b.len) return error.InvalidElf;
            const n = std.mem.readInt(u16, b[pos.*..][0..2], .big);
            pos.* += 2;
            return mpReadMap(alloc, b, pos, n);
        },
        0xdf => {
            if (pos.* + 4 > b.len) return error.InvalidElf;
            const n = std.mem.readInt(u32, b[pos.*..][0..4], .big);
            pos.* += 4;
            return mpReadMap(alloc, b, pos, n);
        },
        else => error.InvalidElf,
    };
}

fn readKdVgprs(
    elf_bytes: []const u8,
    min_vaddr: u64,
    segs: []const LoadSegment,
    kd_sym_off: u64,
    wavefront_size: u32,
) u32 {
    const vaddr = min_vaddr + kd_sym_off;
    for (segs) |seg| {
        if (vaddr >= seg.vaddr and (vaddr - seg.vaddr) + 0x34 <= seg.filesz) {
            const off = seg.file_off + @as(usize, @intCast(vaddr - seg.vaddr));
            if (off + 0x34 <= elf_bytes.len) {
                const rsrc1 = readU32(elf_bytes, off + 0x30);
                const gran_vgpr = rsrc1 & 0x3F;
                const step: u32 = if (wavefront_size == 64) 4 else 8;
                return (gran_vgpr + 1) * step;
            }
        }
    }
    return 0;
}

/// Parses an ELF64 AMDGCN `.hsaco` byte slice; owns kernel name strings freed by `deinit`.
pub fn parseHsaco(allocator: std.mem.Allocator, elf_bytes: []const u8) !ParsedElf {
    if (elf_bytes.len < 64) return error.InvalidElf;
    if (!std.mem.eql(u8, elf_bytes[0..4], "\x7fELF") or elf_bytes[4] != 2) {
        return error.InvalidElf;
    }

    const e_phoff: usize = @intCast(readU64(elf_bytes, 32));
    const e_shoff: usize = @intCast(readU64(elf_bytes, 40));
    const e_phentsize: usize = readU16(elf_bytes, 54);
    const e_phnum: usize = readU16(elf_bytes, 56);
    const e_shentsize: usize = readU16(elf_bytes, 58);
    const e_shnum: usize = readU16(elf_bytes, 60);

    if (e_phoff + e_phnum * e_phentsize > elf_bytes.len) return error.InvalidElf;
    if (e_shoff + e_shnum * e_shentsize > elf_bytes.len) return error.InvalidElf;

    var min_vaddr: u64 = std.math.maxInt(u64);
    var max_vaddr: u64 = 0;
    var segs = std.ArrayList(LoadSegment).empty;
    errdefer segs.deinit(allocator);

    var meta_bytes: ?[]const u8 = null;

    for (0..e_phnum) |i| {
        const off = e_phoff + i * e_phentsize;
        const p_type = readU32(elf_bytes, off);
        const p_offset: usize = @intCast(readU64(elf_bytes, off + 8));
        const p_vaddr = readU64(elf_bytes, off + 16);
        const p_filesz: usize = @intCast(readU64(elf_bytes, off + 32));
        const p_memsz = readU64(elf_bytes, off + 40);
        if (p_offset + p_filesz > elf_bytes.len) return error.InvalidElf;

        if (p_type == PT_LOAD and p_memsz > 0) {
            min_vaddr = @min(min_vaddr, p_vaddr);
            max_vaddr = @max(max_vaddr, p_vaddr + p_memsz);
            try segs.append(allocator, .{
                .file_off = p_offset,
                .vaddr = p_vaddr,
                .filesz = p_filesz,
                .memsz = p_memsz,
            });
        } else if (p_type == PT_NOTE and p_filesz > 0) {
            var npos = p_offset;
            const nend = p_offset + p_filesz;
            while (npos + 12 <= nend) {
                const namesz = readU32(elf_bytes, npos);
                const descsz = readU32(elf_bytes, npos + 4);
                const ntype = readU32(elf_bytes, npos + 8);
                const name_off = npos + 12;
                const desc_off = (name_off + namesz + 3) & ~@as(usize, 3);
                if (ntype == NT_AMDGPU_METADATA and
                    desc_off + descsz <= nend and
                    namesz >= 6 and
                    std.mem.eql(u8, elf_bytes[name_off .. name_off + 6], "AMDGPU"))
                {
                    meta_bytes = elf_bytes[desc_off .. desc_off + descsz];
                }
                npos = (desc_off + descsz + 3) & ~@as(usize, 3);
            }
        }
    }

    if (segs.items.len == 0 or max_vaddr <= min_vaddr) return error.InvalidElf;

    var sym_map = std.StringHashMap(u64).init(allocator);
    defer sym_map.deinit();

    for (0..e_shnum) |i| {
        const off = e_shoff + i * e_shentsize;
        const sh_type = readU32(elf_bytes, off + 4);
        if (sh_type != SHT_SYMTAB and sh_type != SHT_DYNSYM) continue;
        const sh_offset: usize = @intCast(readU64(elf_bytes, off + 24));
        const sh_size: usize = @intCast(readU64(elf_bytes, off + 32));
        const sh_link: usize = readU32(elf_bytes, off + 40);
        const sh_entsize: usize = @max(@as(usize, @intCast(readU64(elf_bytes, off + 56))), 24);
        if (sh_link >= e_shnum or sh_offset + sh_size > elf_bytes.len) continue;

        const str_hdr = e_shoff + sh_link * e_shentsize;
        const str_off: usize = @intCast(readU64(elf_bytes, str_hdr + 24));
        const str_sz: usize = @intCast(readU64(elf_bytes, str_hdr + 32));
        if (str_off + str_sz > elf_bytes.len) continue;
        const strtab = elf_bytes[str_off .. str_off + str_sz];

        var spos = sh_offset;
        while (spos + sh_entsize <= sh_offset + sh_size) : (spos += sh_entsize) {
            const st_name = readU32(elf_bytes, spos);
            const st_value = readU64(elf_bytes, spos + 8);
            if (st_name < strtab.len and st_value >= min_vaddr) {
                const tail = strtab[st_name..];
                const end = std.mem.indexOfScalar(u8, tail, 0) orelse tail.len;
                const name = tail[0..end];
                if (name.len > 0) {
                    try sym_map.put(name, st_value - min_vaddr);
                }
            }
        }
    }

    var kernels = std.ArrayList(ParsedKernel).empty;
    errdefer {
        for (kernels.items) |k| allocator.free(k.name);
        kernels.deinit(allocator);
    }

    if (meta_bytes) |mb| {
        var mp_arena = std.heap.ArenaAllocator.init(allocator);
        defer mp_arena.deinit();
        var pos: usize = 0;
        const root = try mpDecode(mp_arena.allocator(), mb, &pos);
        if (root.get("amdhsa.kernels")) |klist| {
            switch (klist) {
                .arr => |items| {
                    for (items) |item| {
                        const kname = (item.get(".name") orelse continue).asStr() orelse continue;
                        const sym_name = if (item.get(".symbol")) |sv|
                            sv.asStr() orelse continue
                        else
                            kname;
                        const sym_off = sym_map.get(sym_name) orelse sym_map.get(kname) orelse continue;

                        const ka_sz = if (item.get(".kernarg_segment_size")) |v| v.asU32() orelse 256 else 256;
                        const grp_sz = if (item.get(".group_segment_fixed_size")) |v| v.asU32() orelse 0 else 0;
                        const prv_sz = if (item.get(".private_segment_fixed_size")) |v| v.asU32() orelse 0 else 0;
                        const vgpr_cnt = if (item.get(".vgpr_count")) |v| v.asU32() orelse 0 else 0;
                        const sgpr_cnt = if (item.get(".sgpr_count")) |v| v.asU32() orelse 0 else 0;
                        const wave_sz = if (item.get(".wavefront_size")) |v| v.asU32() orelse 32 else 32;
                        const kd_vgprs = if (std.mem.endsWith(u8, sym_name, ".kd"))
                            readKdVgprs(elf_bytes, min_vaddr, segs.items, sym_off, wave_sz)
                        else
                            vgpr_cnt;

                        var hid_off: ?u32 = null;
                        if (item.get(".args")) |args_val| {
                            switch (args_val) {
                                .arr => |alist| {
                                    for (alist) |a| {
                                        const vk = (a.get(".value_kind") orelse continue).asStr() orelse continue;
                                        if (std.mem.eql(u8, vk, "hidden_block_count_x")) {
                                            hid_off = if (a.get(".offset")) |ov| ov.asU32() else null;
                                            break;
                                        }
                                    }
                                },
                                else => {},
                            }
                        }

                        const owned_name = try allocator.dupe(u8, kname);
                        errdefer allocator.free(owned_name);
                        try kernels.append(allocator, .{
                            .name = owned_name,
                            .symbol_off = sym_off,
                            .kernarg_segment_size = ka_sz,
                            .group_segment_fixed_size = grp_sz,
                            .private_segment_fixed_size = prv_sz,
                            .hidden_offset = hid_off,
                            .vgpr_count = vgpr_cnt,
                            .kd_vgprs = kd_vgprs,
                            .sgpr_count = sgpr_cnt,
                            .wavefront_size = wave_sz,
                        });
                    }
                },
                else => {},
            }
        }
    }

    return .{
        .min_vaddr = min_vaddr,
        .total_size = max_vaddr - min_vaddr,
        .segments = try segs.toOwnedSlice(allocator),
        .kernels = try kernels.toOwnedSlice(allocator),
    };
}

test "msgpack map/array decode" {
    // {"amdhsa.kernels": [{"name": "k", "sz": 16}]}
    const bytes = [_]u8{
        0x81, // map(1)
        0xa1, 'k', // key "k"
        0x91, // arr(1)
        0x82, // map(2)
        0xa4, 'n', 'a', 'm', 'e',
        0xa1, 'x',
        0xa2, 's', 'z',
        0x10, // uint 16
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var pos: usize = 0;
    const v = try mpDecode(arena.allocator(), &bytes, &pos);
    const arr = v.get("k").?.arr;
    try std.testing.expectEqual(@as(usize, 1), arr.len);
    try std.testing.expectEqualStrings("x", arr[0].get("name").?.asStr().?);
    try std.testing.expectEqual(@as(u32, 16), arr[0].get("sz").?.asU32().?);
}

test "readKdVgprs wave32 and wave64 granules" {
    var kd_bytes: [64]u8 = @splat(0);
    // gran_vgpr = 15 (bits [5:0] of rsrc1 at +0x30): wave32 -> 128, wave64 -> 64
    std.mem.writeInt(u32, kd_bytes[0x30..0x34], 15, .little);
    const segs = [_]LoadSegment{.{
        .file_off = 0,
        .vaddr = 0x1000,
        .filesz = kd_bytes.len,
        .memsz = kd_bytes.len,
    }};
    try std.testing.expectEqual(@as(u32, 128), readKdVgprs(&kd_bytes, 0x1000, &segs, 0, 32));
    try std.testing.expectEqual(@as(u32, 64), readKdVgprs(&kd_bytes, 0x1000, &segs, 0, 64));
}
