//! AMDGPU ELF64 `.hsaco` `.kd` & NT_AMDGPU_METADATA parser, ISA audit gate (`check-isa`),
//! and Tier-1 static AMDGCN CFG / barrier / LDS / P2P verifier (`verify-isa`).

const std = @import("std");
const planner = @import("planner.zig");

pub const SCHEMA_VERSION = "hix2_isa_verify_v1";

pub const PT_LOAD: u32 = 1;
pub const PT_NOTE: u32 = 4;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_DYNSYM: u32 = 11;
pub const NT_AMDGPU_METADATA: u32 = 32;

pub const DEFAULT_FORBID_INSNS = planner.DEFAULT_FORBID_INSNS;

fn readU16(b: []const u8, off: usize) u16 {
    return std.mem.readInt(u16, b[off..][0..2], .little);
}

fn readU32(b: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, b[off..][0..4], .little);
}

fn readU64(b: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, b[off..][0..8], .little);
}

pub fn defaultLlvmBin(allocator: std.mem.Allocator, io: std.Io) ![]u8 {
    const ci_vers = [_][]const u8{ "7.2.4", "7.2.3", "7.2.2", "7.2.1" };
    for (ci_vers) |ver| {
        const cand = try std.fmt.allocPrint(allocator, "/opt/rocm-{s}/llvm/bin/llvm-objdump", .{ver});
        defer allocator.free(cand);
        if (pathExists(io, cand)) {
            return std.fmt.allocPrint(allocator, "/opt/rocm-{s}/llvm/bin", .{ver});
        }
    }
    if (std.Io.Dir.cwd().readFileAlloc(io, "/opt/rocm/.info/version", allocator, .limited(64))) |ver_txt| {
        defer allocator.free(ver_txt);
        const trimmed = std.mem.trim(u8, ver_txt, " \t\r\n");
        if (std.mem.startsWith(u8, trimmed, "7.2.") and pathExists(io, "/opt/rocm/llvm/bin/llvm-objdump")) {
            return allocator.dupe(u8, "/opt/rocm/llvm/bin");
        }
    } else |_| {}
    if (pathExists(io, "/opt/rocm/core-7.14/llvm/bin/llvm-objdump")) {
        return allocator.dupe(u8, "/opt/rocm/core-7.14/llvm/bin");
    }
    if (pathExists(io, "/opt/rocm/llvm/bin/llvm-objdump")) {
        return allocator.dupe(u8, "/opt/rocm/llvm/bin");
    }
    return allocator.dupe(u8, "/opt/rocm/core-7.14/llvm/bin");
}

fn pathExists(io: std.Io, path: []const u8) bool {
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

// ---------------------------------------------------------------------------
// MsgPack decoder for NT_AMDGPU_METADATA
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// ELF64 `.hsaco` `.kd` & metadata parser
// ---------------------------------------------------------------------------

pub const KernelMetadata = struct {
    private_segment_fixed_size: u32,
    vgpr_count: u32,
    sgpr_count: u32,
    vgpr_spill_count: u32,
    sgpr_spill_count: u32,
    wavefront_size: u32,
    group_segment_fixed_size: u32,
};

pub fn decodeKdVgprsFromRsrc1(rsrc1: u32, wave_sz: u32) u32 {
    const gran_vgpr = rsrc1 & 0x3F;
    const step: u32 = if (wave_sz == 64) 4 else 8;
    return (gran_vgpr + 1) * step;
}

/// Decode hardware `COMPUTE_PGM_RSRC1.VGPRS` from `<kernel>.kd` in an AMDGPU ELF64 `.hsaco`.
pub fn readKdAllocatedVgprs(elf_bytes: []const u8, kernel_name: []const u8, wave_sz: u32) !u32 {
    if (elf_bytes.len < 64 or !std.mem.eql(u8, elf_bytes[0..4], "\x7fELF") or elf_bytes[4] != 2 or elf_bytes[5] != 1) {
        return error.InvalidElf;
    }
    const e_shoff: usize = @intCast(readU64(elf_bytes, 40));
    const e_shentsize: usize = readU16(elf_bytes, 58);
    const e_shnum: usize = readU16(elf_bytes, 60);
    if (e_shentsize < 64 or e_shoff + e_shnum * e_shentsize > elf_bytes.len) return error.InvalidElf;

    var kd_buf: [512]u8 = undefined;
    if (kernel_name.len + 3 > kd_buf.len) return error.NameTooLong;
    @memcpy(kd_buf[0..kernel_name.len], kernel_name);
    @memcpy(kd_buf[kernel_name.len..][0..3], ".kd");
    const kd_sym = kd_buf[0 .. kernel_name.len + 3];

    for (0..e_shnum) |i| {
        const sh = e_shoff + i * e_shentsize;
        const sh_type = readU32(elf_bytes, sh + 4);
        if (sh_type != SHT_SYMTAB and sh_type != SHT_DYNSYM) continue;
        const sh_off: usize = @intCast(readU64(elf_bytes, sh + 24));
        const sh_size: usize = @intCast(readU64(elf_bytes, sh + 32));
        const sh_link: usize = readU32(elf_bytes, sh + 40);
        const sh_entsize: usize = @intCast(readU64(elf_bytes, sh + 56));
        if (sh_entsize < 24 or sh_link >= e_shnum or sh_off + sh_size > elf_bytes.len) continue;

        const str_hdr = e_shoff + sh_link * e_shentsize;
        const str_off: usize = @intCast(readU64(elf_bytes, str_hdr + 24));
        const str_sz: usize = @intCast(readU64(elf_bytes, str_hdr + 32));
        if (str_off + str_sz > elf_bytes.len) continue;
        const strs = elf_bytes[str_off .. str_off + str_sz];

        var off = sh_off;
        while (off + sh_entsize <= sh_off + sh_size) : (off += sh_entsize) {
            const st_name = readU32(elf_bytes, off);
            const st_shndx = readU16(elf_bytes, off + 6);
            const st_value = readU64(elf_bytes, off + 8);
            if (st_name >= strs.len) continue;
            const tail = strs[st_name..];
            const end = std.mem.indexOfScalar(u8, tail, 0) orelse tail.len;
            const sym_name = tail[0..end];
            if (std.mem.eql(u8, sym_name, kd_sym)) {
                if (st_shndx >= e_shnum) return error.InvalidSectionIndex;
                const sec_hdr = e_shoff + @as(usize, st_shndx) * e_shentsize;
                const sec_addr = readU64(elf_bytes, sec_hdr + 16);
                const sec_off: usize = @intCast(readU64(elf_bytes, sec_hdr + 24));
                if (st_value < sec_addr) return error.InvalidElf;
                const kd_off = sec_off + @as(usize, @intCast(st_value - sec_addr));
                if (kd_off + 0x34 > elf_bytes.len) return error.TruncatedKd;
                const rsrc1 = readU32(elf_bytes, kd_off + 0x30);
                return decodeKdVgprsFromRsrc1(rsrc1, wave_sz);
            }
        }
    }
    return error.KernelDescriptorNotFound;
}

pub fn parseElfKernelMetadata(
    allocator: std.mem.Allocator,
    elf_bytes: []const u8,
    kernel_name: []const u8,
) !KernelMetadata {
    if (elf_bytes.len < 64 or !std.mem.eql(u8, elf_bytes[0..4], "\x7fELF") or elf_bytes[4] != 2 or elf_bytes[5] != 1) {
        return error.InvalidElf;
    }
    const e_phoff: usize = @intCast(readU64(elf_bytes, 32));
    const e_phentsize: usize = readU16(elf_bytes, 54);
    const e_phnum: usize = readU16(elf_bytes, 56);
    if (e_phentsize < 56 or e_phoff + e_phnum * e_phentsize > elf_bytes.len) return error.InvalidElf;

    var meta_bytes: ?[]const u8 = null;
    for (0..e_phnum) |i| {
        const off = e_phoff + i * e_phentsize;
        const p_type = readU32(elf_bytes, off);
        if (p_type != PT_NOTE) continue;
        const p_offset: usize = @intCast(readU64(elf_bytes, off + 8));
        const p_filesz: usize = @intCast(readU64(elf_bytes, off + 32));
        if (p_offset + p_filesz > elf_bytes.len) return error.InvalidElf;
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
    const mb = meta_bytes orelse return error.MissingAmdgpuMetadata;

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var pos: usize = 0;
    const root = try mpDecode(arena.allocator(), mb, &pos);
    const klist = root.get("amdhsa.kernels") orelse return error.MissingAmdgpuMetadata;
    switch (klist) {
        .arr => |items| {
            for (items) |item| {
                const kname = (item.get(".name") orelse continue).asStr() orelse continue;
                if (!std.mem.eql(u8, kname, kernel_name)) continue;
                return .{
                    .private_segment_fixed_size = (item.get(".private_segment_fixed_size") orelse return error.MissingMetadataField).asU32() orelse return error.InvalidMetadataField,
                    .vgpr_count = (item.get(".vgpr_count") orelse return error.MissingMetadataField).asU32() orelse return error.InvalidMetadataField,
                    .sgpr_count = (item.get(".sgpr_count") orelse return error.MissingMetadataField).asU32() orelse return error.InvalidMetadataField,
                    .vgpr_spill_count = if (item.get(".vgpr_spill_count")) |v| v.asU32() orelse 0 else 0,
                    .sgpr_spill_count = if (item.get(".sgpr_spill_count")) |v| v.asU32() orelse 0 else 0,
                    .wavefront_size = (item.get(".wavefront_size") orelse return error.MissingMetadataField).asU32() orelse return error.InvalidMetadataField,
                    .group_segment_fixed_size = (item.get(".group_segment_fixed_size") orelse return error.MissingMetadataField).asU32() orelse return error.InvalidMetadataField,
                };
            }
        },
        else => {},
    }
    return error.KernelNotFoundInMetadata;
}

/// Fallback YAML parser for `llvm-readelf --notes` text output (also used in unit tests).
pub fn parseNotesKernelMetadata(notes: []const u8, kernel_name: []const u8) !KernelMetadata {
    var it = std.mem.splitScalar(u8, notes, '\n');
    var in_block = false;
    var found_block = false;
    var block_start: usize = 0;
    var block_end: usize = notes.len;
    var offset: usize = 0;

    // Scan `- .agpr_count:` or `- .` entries to isolate the block matching `.name: <kernel_name>`.
    while (it.next()) |line| {
        const line_start = offset;
        offset += line.len + 1;
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (std.mem.startsWith(u8, trimmed, "- .") or std.mem.startsWith(u8, trimmed, "amdhsa.target:")) {
            if (in_block and found_block) {
                block_end = line_start;
                break;
            }
            if (std.mem.startsWith(u8, trimmed, "- .")) {
                in_block = true;
                block_start = line_start;
                found_block = false;
            } else {
                in_block = false;
            }
        }
        if (in_block and std.mem.startsWith(u8, trimmed, ".name:")) {
            const val = std.mem.trim(u8, trimmed[".name:".len..], " \t\r");
            if (std.mem.eql(u8, val, kernel_name)) {
                found_block = true;
            }
        }
    }
    if (!found_block) return error.KernelNotFoundInMetadata;
    const block = notes[block_start..@min(block_end, notes.len)];

    return .{
        .private_segment_fixed_size = try extractNotesInt(block, "private_segment_fixed_size"),
        .vgpr_count = try extractNotesInt(block, "vgpr_count"),
        .sgpr_count = try extractNotesInt(block, "sgpr_count"),
        .vgpr_spill_count = try extractNotesInt(block, "vgpr_spill_count"),
        .sgpr_spill_count = try extractNotesInt(block, "sgpr_spill_count"),
        .wavefront_size = try extractNotesInt(block, "wavefront_size"),
        .group_segment_fixed_size = try extractNotesInt(block, "group_segment_fixed_size"),
    };
}

fn extractNotesInt(block: []const u8, key: []const u8) !u32 {
    var it = std.mem.splitScalar(u8, block, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        const clean = if (std.mem.startsWith(u8, trimmed, "- ")) std.mem.trim(u8, trimmed[2..], " \t") else trimmed;
        if (clean.len > key.len + 2 and clean[0] == '.' and std.mem.startsWith(u8, clean[1..], key) and clean[1 + key.len] == ':') {
            const val = std.mem.trim(u8, clean[2 + key.len ..], " \t\r");
            return std.fmt.parseInt(u32, val, 10) catch return error.InvalidMetadataField;
        }
    }
    return error.MissingMetadataField;
}

// ---------------------------------------------------------------------------
// Disassembly slicing & regex-subset matcher (`|`, `\b`, `.*`)
// ---------------------------------------------------------------------------

pub fn extractKernelDisasm(disasm: []const u8, kernel_name: []const u8) []const u8 {
    var needle_buf: [512]u8 = undefined;
    if (kernel_name.len + 3 > needle_buf.len) return disasm;
    needle_buf[0] = '<';
    @memcpy(needle_buf[1..][0..kernel_name.len], kernel_name);
    needle_buf[1 + kernel_name.len] = '>';
    needle_buf[2 + kernel_name.len] = ':';
    const needle = needle_buf[0 .. kernel_name.len + 3];

    const pos = std.mem.indexOf(u8, disasm, needle) orelse return disasm;
    const after = pos + needle.len;
    var line_pos = after;
    while (std.mem.indexOfScalarPos(u8, disasm, line_pos, '\n')) |nl| {
        const next_start = nl + 1;
        if (next_start >= disasm.len) break;
        const next_end = std.mem.indexOfScalarPos(u8, disasm, next_start, '\n') orelse disasm.len;
        const line = disasm[next_start..next_end];
        if (isObjdumpSymbolHeader(line)) {
            return disasm[pos..nl];
        }
        line_pos = next_start;
    }
    return disasm[pos..];
}

fn isHexDigitLower(c: u8) bool {
    return (c >= '0' and c <= '9') or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn isObjdumpSymbolHeader(line: []const u8) bool {
    const t = std.mem.trim(u8, line, " \t\r");
    if (t.len < 4) return false;
    var i: usize = 0;
    while (i < t.len and isHexDigitLower(t[i])) : (i += 1) {}
    if (i == 0 or i >= t.len or (t[i] != ' ' and t[i] != '\t')) return false;
    while (i < t.len and (t[i] == ' ' or t[i] == '\t')) : (i += 1) {}
    if (i >= t.len or t[i] != '<') return false;
    const close = std.mem.indexOfScalarPos(u8, t, i + 1, '>') orelse return false;
    return close + 1 < t.len and t[close + 1] == ':';
}

fn isWordChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn matchBranchAt(line: []const u8, li: usize, pat: []const u8, pi: usize) bool {
    if (pi == pat.len) return true;
    if (pi + 1 < pat.len and pat[pi] == '\\' and pat[pi + 1] == 'b') {
        const left_word = li > 0 and isWordChar(line[li - 1]);
        const right_word = li < line.len and isWordChar(line[li]);
        if (left_word == right_word) return false;
        return matchBranchAt(line, li, pat, pi + 2);
    }
    if (pi + 1 < pat.len and pat[pi] == '.' and pat[pi + 1] == '*') {
        var k = li;
        while (k <= line.len) : (k += 1) {
            if (matchBranchAt(line, k, pat, pi + 2)) return true;
        }
        return false;
    }
    if (li >= line.len) return false;
    if (pat[pi] == '\\' and pi + 1 < pat.len) {
        const esc = pat[pi + 1];
        if (esc == 's') {
            if (!std.ascii.isWhitespace(line[li])) return false;
            return matchBranchAt(line, li + 1, pat, pi + 2);
        }
        if (line[li] != esc) return false;
        return matchBranchAt(line, li + 1, pat, pi + 2);
    }
    if (pat[pi] == '.') {
        return matchBranchAt(line, li + 1, pat, pi + 1);
    }
    if (line[li] != pat[pi]) return false;
    return matchBranchAt(line, li + 1, pat, pi + 1);
}

fn matchBranchInLine(line: []const u8, branch: []const u8) bool {
    var i: usize = 0;
    while (i <= line.len) : (i += 1) {
        if (matchBranchAt(line, i, branch, 0)) return true;
    }
    return false;
}

pub fn matchDisasmPattern(text: []const u8, pattern: []const u8) bool {
    var branches = std.mem.splitScalar(u8, pattern, '|');
    while (branches.next()) |branch| {
        if (branch.len == 0) continue;
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |raw_line| {
            const line = std.mem.trimEnd(u8, raw_line, "\r");
            if (matchBranchInLine(line, branch)) return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// `check-isa` audit engine
// ---------------------------------------------------------------------------

pub const AuditOptions = struct {
    kernel_name: []const u8,
    mcpu: []const u8 = "gfx1030",
    meta: KernelMetadata,
    kd_vgprs: u32,
    max_vgprs: u32,
    k_dis: []const u8,
    require_insns: []const []const u8 = &.{},
    forbid_insns: []const []const u8 = &.{},
    threads_per_wg: ?u32 = null,
    min_waves_per_simd: ?u32 = null,
    expected_waves_per_simd: ?u32 = null,
    max_occupancy_delta: ?i32 = null,
};

pub const AuditReport = struct {
    kernel: []const u8,
    mcpu: []const u8,
    vgpr: u32,
    kd_vgpr: u32,
    sgpr: u32,
    lds_bytes: u32,
    scratch_bytes: u32,
    vgpr_spill: u32,
    sgpr_spill: u32,
    wavefront_size: u32,
    vgpr_waves_per_simd: u32,
    lds_waves_per_simd: ?u32,
    effective_waves_per_simd: u32,
    vgpr_headroom_to_cliff: u32,
    expected_waves_per_simd: ?u32,
    occupancy_delta: ?i32,
    passed: bool,
    errors: [][]u8,

    pub fn deinit(self: *AuditReport, allocator: std.mem.Allocator) void {
        for (self.errors) |e| allocator.free(e);
        allocator.free(self.errors);
    }
};

pub fn buildAuditReport(allocator: std.mem.Allocator, opts: AuditOptions) !AuditReport {
    var errors: std.ArrayList([]u8) = .empty;
    errdefer {
        for (errors.items) |e| allocator.free(e);
        errors.deinit(allocator);
    }

    const m = opts.meta;
    if (m.private_segment_fixed_size != 0) {
        try errors.append(allocator, try std.fmt.allocPrint(
            allocator,
            "{s}: scratch spill detected (private_segment_fixed_size={d})",
            .{ opts.kernel_name, m.private_segment_fixed_size },
        ));
    }
    if (m.vgpr_spill_count != 0) {
        try errors.append(allocator, try std.fmt.allocPrint(
            allocator,
            "{s}: VGPR spill detected (vgpr_spill_count={d})",
            .{ opts.kernel_name, m.vgpr_spill_count },
        ));
    }
    if (m.sgpr_spill_count != 0) {
        try errors.append(allocator, try std.fmt.allocPrint(
            allocator,
            "{s}: SGPR spill detected (sgpr_spill_count={d})",
            .{ opts.kernel_name, m.sgpr_spill_count },
        ));
    }
    if (m.wavefront_size != 32) {
        try errors.append(allocator, try std.fmt.allocPrint(
            allocator,
            "{s}: expected wave32, got wavefront_size={d}",
            .{ opts.kernel_name, m.wavefront_size },
        ));
    }
    if (m.vgpr_count > opts.max_vgprs) {
        try errors.append(allocator, try std.fmt.allocPrint(
            allocator,
            "{s}: vgpr_count={d} exceeds max {d}",
            .{ opts.kernel_name, m.vgpr_count, opts.max_vgprs },
        ));
    }

    for (opts.require_insns) |pat| {
        if (!matchDisasmPattern(opts.k_dis, pat)) {
            try errors.append(allocator, try std.fmt.allocPrint(
                allocator,
                "{s}: required ISA pattern '{s}' not found",
                .{ opts.kernel_name, pat },
            ));
        }
    }
    for (opts.forbid_insns) |pat| {
        if (matchDisasmPattern(opts.k_dis, pat)) {
            try errors.append(allocator, try std.fmt.allocPrint(
                allocator,
                "{s}: forbidden ISA pattern '{s}' found",
                .{ opts.kernel_name, pat },
            ));
        }
    }
    for (DEFAULT_FORBID_INSNS) |pat| {
        if (matchDisasmPattern(opts.k_dis, pat)) {
            try errors.append(allocator, try std.fmt.allocPrint(
                allocator,
                "{s}: forbidden ISA pattern '{s}' found",
                .{ opts.kernel_name, pat },
            ));
        }
    }

    const eff_vgprs = @max(m.vgpr_count, opts.kd_vgprs);
    const vgpr_occ = planner.calcWave32OccupancyForMcpu(opts.mcpu, eff_vgprs);
    const lds_waves: ?u32 = if (opts.threads_per_wg) |tpw|
        try planner.calcLdsOccupancyForMcpu(opts.mcpu, m.group_segment_fixed_size, tpw)
    else
        null;
    const eff_waves: u32 = if (lds_waves) |lw| @min(vgpr_occ.waves_per_simd, lw) else vgpr_occ.waves_per_simd;
    const headroom = planner.calcVgprHeadroomToCliffForMcpu(opts.mcpu, eff_vgprs);

    if (opts.min_waves_per_simd) |min_w| {
        if (eff_waves < min_w) {
            try errors.append(allocator, try std.fmt.allocPrint(
                allocator,
                "{s}: effective_waves_per_simd={d} below min {d} (vgpr={d}w/simd, lds={?d}w/simd)",
                .{ opts.kernel_name, eff_waves, min_w, vgpr_occ.waves_per_simd, lds_waves },
            ));
        }
    }

    var occ_delta: ?i32 = null;
    if (opts.expected_waves_per_simd) |exp_w| {
        const delta: i32 = @as(i32, @intCast(exp_w)) - @as(i32, @intCast(eff_waves));
        occ_delta = delta;
        const delta_cap: i32 = opts.max_occupancy_delta orelse 0;
        if (delta > delta_cap) {
            try errors.append(allocator, try std.fmt.allocPrint(
                allocator,
                "{s}: occupancy regression delta={d} > max {d} (expected={d}w/simd, effective={d}w/simd, vgpr={d}w/simd, lds={?d}w/simd)",
                .{ opts.kernel_name, delta, delta_cap, exp_w, eff_waves, vgpr_occ.waves_per_simd, lds_waves },
            ));
        }
    }

    return .{
        .kernel = opts.kernel_name,
        .mcpu = opts.mcpu,
        .vgpr = m.vgpr_count,
        .kd_vgpr = opts.kd_vgprs,
        .sgpr = m.sgpr_count,
        .lds_bytes = m.group_segment_fixed_size,
        .scratch_bytes = m.private_segment_fixed_size,
        .vgpr_spill = m.vgpr_spill_count,
        .sgpr_spill = m.sgpr_spill_count,
        .wavefront_size = m.wavefront_size,
        .vgpr_waves_per_simd = vgpr_occ.waves_per_simd,
        .lds_waves_per_simd = lds_waves,
        .effective_waves_per_simd = eff_waves,
        .vgpr_headroom_to_cliff = headroom,
        .expected_waves_per_simd = opts.expected_waves_per_simd,
        .occupancy_delta = occ_delta,
        .passed = errors.items.len == 0,
        .errors = try errors.toOwnedSlice(allocator),
    };
}

// ---------------------------------------------------------------------------
// Tier 1 static AMDGCN CFG & happens-before verifier (`verify-isa`)
// ---------------------------------------------------------------------------

pub const ParsedInsn = struct {
    line: usize,
    mnemonic: []const u8,
    operands: []const []const u8,
    modifiers: []const []const u8,
    offset: ?i64,
    raw: []const u8,
    pc: ?u64 = null,
    label: ?[]const u8 = null,

    pub fn hasModifier(self: ParsedInsn, mod: []const u8) bool {
        for (self.modifiers) |m| {
            if (std.mem.eql(u8, m, mod)) return true;
        }
        return false;
    }

    pub fn hasCacheBypass(self: ParsedInsn) bool {
        return self.hasModifier("glc") or
            self.hasModifier("dlc") or
            self.hasModifier("sc0") or
            self.hasModifier("sc1") or
            self.hasModifier("nt");
    }
};

pub const ParsedKernel = struct {
    name: []const u8,
    insns: []ParsedInsn,
    labels: std.StringHashMapUnmanaged(usize),
    pc_to_idx: std.AutoHashMapUnmanaged(u64, usize),
    start_line: usize,
};

pub const BasicBlock = struct {
    bid: usize,
    label: []const u8,
    start_idx: usize,
    end_idx: usize,
    insns: []const ParsedInsn,
    succs: []usize,
    preds: []usize,
};

pub const LoopInfo = struct {
    header: usize,
    body: []usize,
};

pub const BackEdge = struct {
    tail: usize,
    header: usize,
};

pub const KernelCfg = struct {
    kernel: ParsedKernel,
    blocks: []BasicBlock,
    insn_to_block: []usize,
    back_edges: []BackEdge,
    loops: []LoopInfo,
};

pub const Diagnostic = struct {
    severity: []const u8,
    rule: []const u8,
    kernel: []const u8,
    block: []const u8,
    line: usize,
    instruction: []const u8,
    message: []const u8,
};

pub const VerifyStats = struct {
    blocks: usize,
    edges: usize,
    back_edges: usize,
    instructions: usize,
    max_exec_depth: u32,
    barriers: usize,
    ds_writes: usize,
    ds_reads: usize,
    ds_shuffles: usize,
    global_atomics: usize,
    sleeps: usize,
};

pub const KernelVerifyReport = struct {
    kernel: []const u8,
    mcpu: []const u8,
    passed: bool,
    p2p_checked: bool,
    p2p_auto_triggered: bool,
    stats: VerifyStats,
    diagnostics: []Diagnostic,
    errors: [][]u8,
};

pub const VerifyReport = struct {
    arena: std.heap.ArenaAllocator,
    schema_version: []const u8,
    mcpu: []const u8,
    source: []const u8,
    passed: bool,
    kernels: []KernelVerifyReport,
    errors: [][]u8,

    pub fn deinit(self: *VerifyReport) void {
        self.arena.deinit();
    }
};

fn isSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r';
}

fn lowerDup(alloc: std.mem.Allocator, s: []const u8) ![]u8 {
    const out = try alloc.dupe(u8, s);
    for (out) |*c| c.* = std.ascii.toLower(c.*);
    return out;
}

fn parseObjdumpHeader(line: []const u8) ?struct { addr: u64, name: []const u8 } {
    const t = std.mem.trim(u8, line, " \t\r");
    if (t.len < 4) return null;
    var i: usize = 0;
    while (i < t.len and isHexDigitLower(t[i])) : (i += 1) {}
    if (i == 0 or i >= t.len or (t[i] != ' ' and t[i] != '\t')) return null;
    const addr = std.fmt.parseInt(u64, t[0..i], 16) catch return null;
    while (i < t.len and (t[i] == ' ' or t[i] == '\t')) : (i += 1) {}
    if (i >= t.len or t[i] != '<') return null;
    const close = std.mem.indexOfScalarPos(u8, t, i + 1, '>') orelse return null;
    if (close + 1 != t.len - 1 or t[close + 1] != ':') return null;
    const name = t[i + 1 .. close];
    if (name.len == 0) return null;
    return .{ .addr = addr, .name = name };
}

fn stripCommentAndExtractPc(line: []const u8) struct { code: []const u8, pc: ?u64 } {
    var pc: ?u64 = null;
    if (std.mem.indexOf(u8, line, "//")) |cpos| {
        const after = std.mem.trimStart(u8, line[cpos + 2 ..], " \t");
        var j: usize = 0;
        while (j < after.len and isHexDigitLower(after[j])) : (j += 1) {}
        if (j > 0) {
            const rest = std.mem.trimStart(u8, after[j..], " \t");
            if (rest.len > 0 and rest[0] == ':') {
                pc = std.fmt.parseInt(u64, after[0..j], 16) catch null;
            }
        }
    }

    var cut = line.len;
    for ([_][]const u8{ "//", ";", "#" }) |marker| {
        if (std.mem.indexOf(u8, line, marker)) |idx| {
            if (idx < cut) cut = idx;
        }
    }
    return .{ .code = std.mem.trim(u8, line[0..cut], " \t\r"), .pc = pc };
}

fn parseObjdumpPrefixAddr(code: []const u8) ?struct { addr: u64, rest: []const u8 } {
    const t = std.mem.trimStart(u8, code, " \t");
    var i: usize = 0;
    while (i < t.len and isHexDigitLower(t[i])) : (i += 1) {}
    if (i == 0 or i >= t.len or t[i] != ':') return null;
    const addr = std.fmt.parseInt(u64, t[0..i], 16) catch return null;
    const rest = std.mem.trimStart(u8, t[i + 1 ..], " \t");
    return .{ .addr = addr, .rest = rest };
}

fn isLabelIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_' or c == '.' or c == '$';
}

fn parseLabelOnly(code: []const u8) ?[]const u8 {
    const t = std.mem.trim(u8, code, " \t\r");
    if (t.len < 2 or t[t.len - 1] != ':') return null;
    const name = t[0 .. t.len - 1];
    if (std.ascii.isDigit(name[0]) or !isLabelIdentChar(name[0])) return null;
    for (name) |c| {
        if (!isLabelIdentChar(c)) return null;
    }
    return name;
}

fn parseOffsetMod(part: []const u8, offset_out: *?i64, cleaned_buf: []u8) []const u8 {
    if (std.mem.indexOf(u8, part, "offset:")) |idx| {
        const prefix_ok = idx == 0 or isSpace(part[idx - 1]);
        if (prefix_ok) {
            const val_start = idx + "offset:".len;
            var val_end = val_start;
            if (val_end < part.len and part[val_end] == '-') val_end += 1;
            if (val_end + 2 <= part.len and part[val_end] == '0' and (part[val_end + 1] == 'x' or part[val_end + 1] == 'X')) {
                val_end += 2;
                while (val_end < part.len and isHexDigitLower(part[val_end])) : (val_end += 1) {}
            } else {
                while (val_end < part.len and std.ascii.isDigit(part[val_end])) : (val_end += 1) {}
            }
            if (val_end > val_start) {
                offset_out.* = std.fmt.parseInt(i64, part[val_start..val_end], 0) catch null;
                const before = part[0..idx];
                const after = part[val_end..];
                if (before.len + after.len <= cleaned_buf.len) {
                    @memcpy(cleaned_buf[0..before.len], before);
                    @memcpy(cleaned_buf[before.len..][0..after.len], after);
                    return std.mem.trim(u8, cleaned_buf[0 .. before.len + after.len], " \t");
                }
            }
        }
    }
    return part;
}

fn splitOperands(
    alloc: std.mem.Allocator,
    rest: []const u8,
) !struct { operands: []const []const u8, modifiers: []const []const u8, offset: ?i64 } {
    if (rest.len == 0) {
        return .{ .operands = &.{}, .modifiers = &.{}, .offset = null };
    }

    var parts: std.ArrayList([]const u8) = .empty;
    var depth: usize = 0;
    var start: usize = 0;
    for (rest, 0..) |ch, i| {
        if (ch == '(' or ch == '[') {
            depth += 1;
        } else if (ch == ')' or ch == ']') {
            if (depth > 0) depth -= 1;
        } else if (ch == ',' and depth == 0) {
            try parts.append(alloc, std.mem.trim(u8, rest[start..i], " \t"));
            start = i + 1;
        }
    }
    try parts.append(alloc, std.mem.trim(u8, rest[start..], " \t"));

    var ops: std.ArrayList([]const u8) = .empty;
    var mods: std.ArrayList([]const u8) = .empty;
    var offset_val: ?i64 = null;

    for (parts.items, 0..) |raw_part, idx| {
        if (raw_part.len == 0) continue;
        const cbuf = try alloc.alloc(u8, raw_part.len);
        const part = parseOffsetMod(raw_part, &offset_val, cbuf);
        if (part.len == 0) continue;

        var toks: std.ArrayList([]const u8) = .empty;
        var it = std.mem.tokenizeAny(u8, part, " \t");
        while (it.next()) |tok| try toks.append(alloc, tok);
        if (toks.items.len == 0) continue;

        if (idx == parts.items.len - 1 and toks.items.len > 1) {
            try ops.append(alloc, try alloc.dupe(u8, toks.items[0]));
            for (toks.items[1..]) |m| {
                try mods.append(alloc, try lowerDup(alloc, m));
            }
        } else {
            const joined = try std.mem.join(alloc, " ", toks.items);
            try ops.append(alloc, joined);
        }
    }

    return .{
        .operands = try ops.toOwnedSlice(alloc),
        .modifiers = try mods.toOwnedSlice(alloc),
        .offset = offset_val,
    };
}

fn parseInsn(
    alloc: std.mem.Allocator,
    line_no: usize,
    code: []const u8,
    pc: ?u64,
    pending_label: ?[]const u8,
) !?ParsedInsn {
    if (code.len == 0) return null;
    var i: usize = 0;
    while (i < code.len and !isSpace(code[i])) : (i += 1) {}
    if (i == 0) return null;
    if (code[0] == '.') return null;

    const mnem = try lowerDup(alloc, code[0..i]);
    const rest = if (i < code.len) std.mem.trim(u8, code[i..], " \t") else "";
    const split = try splitOperands(alloc, rest);
    return .{
        .line = line_no,
        .mnemonic = mnem,
        .operands = split.operands,
        .modifiers = split.modifiers,
        .offset = split.offset,
        .raw = try alloc.dupe(u8, code),
        .pc = pc,
        .label = if (pending_label) |lbl| try alloc.dupe(u8, lbl) else null,
    };
}

fn isBranchMnemonic(mnem: []const u8) bool {
    return std.mem.eql(u8, mnem, "s_branch") or std.mem.startsWith(u8, mnem, "s_cbranch_");
}

fn isConditionalBranch(mnem: []const u8) bool {
    return std.mem.startsWith(u8, mnem, "s_cbranch_");
}

fn isTerminator(mnem: []const u8) bool {
    return std.mem.eql(u8, mnem, "s_endpgm") or
        std.mem.eql(u8, mnem, "s_endpgm_saved") or
        std.mem.eql(u8, mnem, "s_trap");
}

fn parseObjdumpKernels(alloc: std.mem.Allocator, text: []const u8) ![]ParsedKernel {
    const KernelBuilder = struct {
        name: []const u8,
        insns: std.ArrayList(ParsedInsn) = .empty,
        labels: std.StringHashMapUnmanaged(usize) = .empty,
        pc_to_idx: std.AutoHashMapUnmanaged(u64, usize) = .empty,
        start_line: usize,
    };

    var builders: std.ArrayList(KernelBuilder) = .empty;
    var cur: ?*KernelBuilder = null;
    var pending_label: ?[]const u8 = null;
    var base_pc: ?u64 = null;

    var line_no: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        line_no += 1;
        const stripped = std.mem.trim(u8, raw_line, " \t\r");
        if (stripped.len == 0) continue;

        if (parseObjdumpHeader(stripped)) |hdr| {
            const sym_name = try alloc.dupe(u8, hdr.name);
            if (std.mem.startsWith(u8, sym_name, ".L") and cur != null) {
                pending_label = sym_name;
                continue;
            }
            try builders.append(alloc, .{
                .name = sym_name,
                .start_line = line_no,
            });
            cur = &builders.items[builders.items.len - 1];
            pending_label = sym_name;
            base_pc = hdr.addr;
            continue;
        }

        if (std.mem.startsWith(u8, stripped, "Disassembly of section")) continue;
        const kb = cur orelse continue;

        const sc = stripCommentAndExtractPc(raw_line);
        var code = sc.code;
        var pc = sc.pc;
        if (parseObjdumpPrefixAddr(code)) |pref| {
            pc = pref.addr;
            code = pref.rest;
        }

        if (parseLabelOnly(code)) |lbl| {
            const ldup = try alloc.dupe(u8, lbl);
            try kb.labels.put(alloc, ldup, kb.insns.items.len);
            pending_label = ldup;
            continue;
        }

        const insn = (try parseInsn(alloc, line_no, code, pc, pending_label)) orelse continue;
        if (pending_label) |pl| {
            if (!kb.labels.contains(pl)) {
                try kb.labels.put(alloc, pl, kb.insns.items.len);
            }
        }
        if (pc) |p| {
            try kb.pc_to_idx.put(alloc, p, kb.insns.items.len);
            if (base_pc) |bp| {
                if (p >= bp) {
                    const gop = try kb.pc_to_idx.getOrPut(alloc, p - bp);
                    if (!gop.found_existing) gop.value_ptr.* = kb.insns.items.len;
                }
            }
        }
        try kb.insns.append(alloc, insn);
        pending_label = null;
    }

    var out: std.ArrayList(ParsedKernel) = .empty;
    for (builders.items) |*kb| {
        if (kb.insns.items.len == 0) continue;
        try out.append(alloc, .{
            .name = kb.name,
            .insns = try kb.insns.toOwnedSlice(alloc),
            .labels = kb.labels,
            .pc_to_idx = kb.pc_to_idx,
            .start_line = kb.start_line,
        });
    }
    return out.toOwnedSlice(alloc);
}

fn matchDirectiveIdent(code: []const u8, prefix: []const u8) ?[]const u8 {
    const t = std.mem.trimStart(u8, code, " \t");
    if (!std.mem.startsWith(u8, t, prefix)) return null;
    if (t.len <= prefix.len or !isSpace(t[prefix.len])) return null;
    const rest = std.mem.trimStart(u8, t[prefix.len..], " \t");
    var i: usize = 0;
    while (i < rest.len and isLabelIdentChar(rest[i])) : (i += 1) {}
    if (i == 0) return null;
    return rest[0..i];
}

fn parseAsmTextKernels(alloc: std.mem.Allocator, text: []const u8) ![]ParsedKernel {
    var declared_funcs: std.StringHashMapUnmanaged(void) = .empty;
    var branch_targets: std.StringHashMapUnmanaged(void) = .empty;

    var in_ignored = false;
    var in_text = true;
    var scan_lines = std.mem.splitScalar(u8, text, '\n');
    while (scan_lines.next()) |raw_line| {
        const sc = stripCommentAndExtractPc(raw_line);
        const code = sc.code;
        if (code.len == 0) continue;
        const low = try lowerDup(alloc, code);
        if (std.mem.startsWith(u8, low, ".amdgpu_metadata") or std.mem.startsWith(u8, low, ".amdhsa_kernel")) {
            if (matchDirectiveIdent(code, ".amdhsa_kernel")) |ident| {
                try declared_funcs.put(alloc, try alloc.dupe(u8, ident), {});
            }
            in_ignored = true;
            continue;
        }
        if (std.mem.startsWith(u8, low, ".end_amdgpu_metadata") or std.mem.startsWith(u8, low, ".end_amdhsa_kernel")) {
            in_ignored = false;
            continue;
        }
        if (in_ignored) continue;

        for ([_][]const u8{ ".globl", ".global", ".amdhsa_kernel" }) |dir| {
            if (matchDirectiveIdent(code, dir)) |ident| {
                try declared_funcs.put(alloc, try alloc.dupe(u8, ident), {});
            }
        }
        if (matchDirectiveIdent(code, ".type")) |ident| {
            if (std.mem.indexOf(u8, low, "@function") != null or std.mem.indexOf(u8, low, "%function") != null) {
                try declared_funcs.put(alloc, try alloc.dupe(u8, ident), {});
            }
        }
        if (std.mem.startsWith(u8, low, ".section")) {
            in_text = std.mem.indexOf(u8, low, ".text") != null;
            continue;
        }
        if (std.mem.eql(u8, low, ".text")) {
            in_text = true;
            continue;
        }
        if (!in_text) continue;

        var i: usize = 0;
        while (i < low.len and !isSpace(low[i])) : (i += 1) {}
        if (i > 0 and isBranchMnemonic(low[0..i]) and i < code.len) {
            const rest = std.mem.trim(u8, code[i..], " \t");
            const comma = std.mem.indexOfScalar(u8, rest, ',') orelse rest.len;
            const tgt = std.mem.trim(u8, rest[0..comma], " \t");
            if (tgt.len > 0) try branch_targets.put(alloc, try alloc.dupe(u8, tgt), {});
        }
    }

    const KernelBuilder = struct {
        name: []const u8,
        insns: std.ArrayList(ParsedInsn) = .empty,
        labels: std.StringHashMapUnmanaged(usize) = .empty,
        pc_to_idx: std.AutoHashMapUnmanaged(u64, usize) = .empty,
        start_line: usize,
    };

    var builders: std.ArrayList(KernelBuilder) = .empty;
    var cur: ?*KernelBuilder = null;
    var pending_label: ?[]const u8 = null;
    in_ignored = false;
    in_text = true;
    var ended = false;

    var line_no: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        line_no += 1;
        const sc = stripCommentAndExtractPc(raw_line);
        const code = sc.code;
        if (code.len == 0) continue;
        const low = try lowerDup(alloc, code);
        if (std.mem.startsWith(u8, low, ".amdgpu_metadata") or std.mem.startsWith(u8, low, ".amdhsa_kernel")) {
            in_ignored = true;
            continue;
        }
        if (std.mem.startsWith(u8, low, ".end_amdgpu_metadata") or std.mem.startsWith(u8, low, ".end_amdhsa_kernel")) {
            in_ignored = false;
            continue;
        }
        if (in_ignored) continue;
        if (std.mem.startsWith(u8, low, ".section")) {
            in_text = std.mem.indexOf(u8, low, ".text") != null;
            continue;
        }
        if (std.mem.eql(u8, low, ".text")) {
            in_text = true;
            continue;
        }
        if (!in_text) continue;

        if (parseLabelOnly(code)) |lbl| {
            const is_local_dot = std.mem.startsWith(u8, lbl, ".L") or
                std.mem.startsWith(u8, lbl, "LBB") or
                std.mem.startsWith(u8, lbl, "BB");
            const starts_new = cur == null or
                declared_funcs.contains(lbl) or
                (!is_local_dot and !branch_targets.contains(lbl) and (ended or !std.mem.startsWith(u8, lbl, ".")));
            const ldup = try alloc.dupe(u8, lbl);
            if (starts_new and !std.mem.startsWith(u8, lbl, ".Lfunc_end")) {
                try builders.append(alloc, .{
                    .name = ldup,
                    .start_line = line_no,
                });
                cur = &builders.items[builders.items.len - 1];
                pending_label = ldup;
                ended = false;
            } else if (cur) |kb| {
                try kb.labels.put(alloc, ldup, kb.insns.items.len);
                pending_label = ldup;
            }
            continue;
        }

        if (code[0] == '.') continue;

        if (cur == null) {
            try builders.append(alloc, .{
                .name = "<anonymous>",
                .start_line = line_no,
            });
            cur = &builders.items[builders.items.len - 1];
        }
        const kb = cur.?;

        const insn = (try parseInsn(alloc, line_no, code, sc.pc, pending_label)) orelse continue;
        if (pending_label) |pl| {
            if (!kb.labels.contains(pl)) {
                try kb.labels.put(alloc, pl, kb.insns.items.len);
            }
        }
        if (sc.pc) |p| {
            try kb.pc_to_idx.put(alloc, p, kb.insns.items.len);
        }
        try kb.insns.append(alloc, insn);
        pending_label = null;
        if (isTerminator(insn.mnemonic)) ended = true;
    }

    var out: std.ArrayList(ParsedKernel) = .empty;
    for (builders.items) |*kb| {
        if (kb.insns.items.len == 0) continue;
        try out.append(alloc, .{
            .name = kb.name,
            .insns = try kb.insns.toOwnedSlice(alloc),
            .labels = kb.labels,
            .pc_to_idx = kb.pc_to_idx,
            .start_line = kb.start_line,
        });
    }
    return out.toOwnedSlice(alloc);
}

pub fn parseAsmKernels(alloc: std.mem.Allocator, text: []const u8, is_objdump: bool) ![]ParsedKernel {
    var has_objdump = is_objdump;
    if (!has_objdump) {
        var lines = std.mem.splitScalar(u8, text, '\n');
        while (lines.next()) |ln| {
            if (parseObjdumpHeader(ln) != null) {
                has_objdump = true;
                break;
            }
        }
    }
    if (has_objdump) return parseObjdumpKernels(alloc, text);
    return parseAsmTextKernels(alloc, text);
}

fn resolveTargetIdx(kernel: ParsedKernel, insn: ParsedInsn) ?usize {
    if (insn.operands.len == 0) return null;
    const tgt = std.mem.trim(u8, insn.operands[0], " \t");
    if (tgt.len == 0) return null;

    if (kernel.labels.get(tgt)) |idx| return idx;

    // `<sym+0xOFF>` or `<sym>`
    if (std.mem.indexOfScalar(u8, tgt, '<')) |lbr| {
        if (std.mem.indexOfScalarPos(u8, tgt, lbr + 1, '>')) |rbr| {
            const inside = tgt[lbr + 1 .. rbr];
            if (std.mem.indexOf(u8, inside, "+0x")) |plus| {
                const off = std.fmt.parseInt(u64, inside[plus + 3 ..], 16) catch null;
                if (off) |ov| {
                    if (kernel.pc_to_idx.get(ov)) |idx| return idx;
                }
            } else {
                if (kernel.labels.get(inside)) |idx| return idx;
            }
        }
    }

    // Hex address
    if (std.mem.startsWith(u8, tgt, "0x") or std.mem.startsWith(u8, tgt, "0X")) {
        if (std.fmt.parseInt(u64, tgt[2..], 16)) |addr| {
            if (kernel.pc_to_idx.get(addr)) |idx| return idx;
        } else |_| {}
    }

    // Signed 16-bit dword immediate relative to PC+4 in raw llvm-objdump output.
    if (insn.pc) |pc| {
        if (std.fmt.parseInt(i64, tgt, 0)) |simm16| {
            if (simm16 >= -32768 and simm16 <= 32767) {
                const rel_signed: i64 = @as(i64, @intCast(pc)) + 4 + simm16 * 4;
                if (rel_signed >= 0) {
                    if (kernel.pc_to_idx.get(@intCast(rel_signed))) |idx| return idx;
                }
            }
        } else |_| {}
    }

    return null;
}

fn appendUnique(alloc: std.mem.Allocator, list: *std.ArrayList(usize), val: usize) !void {
    for (list.items) |existing| {
        if (existing == val) return;
    }
    try list.append(alloc, val);
}

pub fn buildCfg(alloc: std.mem.Allocator, kernel: ParsedKernel) !KernelCfg {
    const n = kernel.insns.len;
    if (n == 0) {
        return .{
            .kernel = kernel,
            .blocks = &.{},
            .insn_to_block = &.{},
            .back_edges = &.{},
            .loops = &.{},
        };
    }

    var is_leader = try alloc.alloc(bool, n);
    @memset(is_leader, false);
    is_leader[0] = true;

    const idx_to_label = try alloc.alloc(?[]const u8, n);
    @memset(idx_to_label, null);

    var lit = kernel.labels.iterator();
    while (lit.next()) |entry| {
        const idx = entry.value_ptr.*;
        if (idx < n) {
            is_leader[idx] = true;
            if (idx_to_label[idx] == null) idx_to_label[idx] = entry.key_ptr.*;
        }
    }

    const branch_targets = try alloc.alloc(?usize, n);
    @memset(branch_targets, null);

    for (kernel.insns, 0..) |insn, i| {
        if (isBranchMnemonic(insn.mnemonic)) {
            if (resolveTargetIdx(kernel, insn)) |tgt_idx| {
                if (tgt_idx < n) {
                    is_leader[tgt_idx] = true;
                    branch_targets[i] = tgt_idx;
                }
            }
            if (i + 1 < n) is_leader[i + 1] = true;
        } else if (isTerminator(insn.mnemonic)) {
            if (i + 1 < n) is_leader[i + 1] = true;
        }
    }

    var leaders: std.ArrayList(usize) = .empty;
    for (is_leader, 0..) |flag, idx| {
        if (flag) try leaders.append(alloc, idx);
    }

    const num_blocks = leaders.items.len;
    const blocks = try alloc.alloc(BasicBlock, num_blocks);
    const insn_to_block = try alloc.alloc(usize, n);
    const succ_lists = try alloc.alloc(std.ArrayList(usize), num_blocks);
    const pred_lists = try alloc.alloc(std.ArrayList(usize), num_blocks);
    for (0..num_blocks) |i| {
        succ_lists[i] = .empty;
        pred_lists[i] = .empty;
    }

    for (leaders.items, 0..) |start, bid| {
        const end = if (bid + 1 < num_blocks) leaders.items[bid + 1] - 1 else n - 1;
        const lbl = idx_to_label[start] orelse kernel.insns[start].label;
        const blk_name = if (lbl) |l|
            if (std.mem.startsWith(u8, l, "BB"))
                l
            else
                try std.fmt.allocPrint(alloc, "BB{d} ({s})", .{ bid, l })
        else
            try std.fmt.allocPrint(alloc, "BB{d}", .{bid});

        blocks[bid] = .{
            .bid = bid,
            .label = blk_name,
            .start_idx = start,
            .end_idx = end,
            .insns = kernel.insns[start .. end + 1],
            .succs = &.{},
            .preds = &.{},
        };
        for (start..end + 1) |ii| insn_to_block[ii] = bid;
    }

    for (blocks) |blk| {
        const last_idx = blk.end_idx;
        const last_insn = kernel.insns[last_idx];
        if (isTerminator(last_insn.mnemonic)) continue;
        if (isBranchMnemonic(last_insn.mnemonic)) {
            if (branch_targets[last_idx]) |tgt_idx| {
                const tgt_bid = insn_to_block[tgt_idx];
                try appendUnique(alloc, &succ_lists[blk.bid], tgt_bid);
            }
            if (isConditionalBranch(last_insn.mnemonic) and blk.bid + 1 < num_blocks) {
                try appendUnique(alloc, &succ_lists[blk.bid], blk.bid + 1);
            }
        } else {
            if (blk.bid + 1 < num_blocks) {
                try appendUnique(alloc, &succ_lists[blk.bid], blk.bid + 1);
            }
        }
    }

    for (0..num_blocks) |bid| {
        blocks[bid].succs = try succ_lists[bid].toOwnedSlice(alloc);
        for (blocks[bid].succs) |s| {
            try appendUnique(alloc, &pred_lists[s], bid);
        }
    }
    for (0..num_blocks) |bid| {
        blocks[bid].preds = try pred_lists[bid].toOwnedSlice(alloc);
    }

    // DFS back-edges
    const state = try alloc.alloc(u8, num_blocks);
    @memset(state, 0);
    var back_edges: std.ArrayList(BackEdge) = .empty;
    const Dfs = struct {
        fn visit(
            a: std.mem.Allocator,
            blks: []const BasicBlock,
            st: []u8,
            be: *std.ArrayList(BackEdge),
            u: usize,
        ) !void {
            st[u] = 1;
            for (blks[u].succs) |v| {
                if (st[v] == 0) {
                    try visit(a, blks, st, be, v);
                } else if (st[v] == 1) {
                    try be.append(a, .{ .tail = u, .header = v });
                }
            }
            st[u] = 2;
        }
    };
    try Dfs.visit(alloc, blocks, state, &back_edges, 0);

    // Natural loop bodies per header
    var loops: std.ArrayList(LoopInfo) = .empty;
    for (0..num_blocks) |hdr| {
        var any = false;
        const in_body = try alloc.alloc(bool, num_blocks);
        @memset(in_body, false);
        for (back_edges.items) |be| {
            if (be.header != hdr) continue;
            any = true;
            in_body[hdr] = true;
            in_body[be.tail] = true;
            if (be.tail != hdr) {
                var stack: std.ArrayList(usize) = .empty;
                try stack.append(alloc, be.tail);
                while (stack.items.len > 0) {
                    const cur = stack.pop().?;
                    for (blocks[cur].preds) |p| {
                        if (!in_body[p]) {
                            in_body[p] = true;
                            try stack.append(alloc, p);
                        }
                    }
                }
            }
        }
        if (any) {
            var body_list: std.ArrayList(usize) = .empty;
            for (in_body, 0..) |flag, bid| {
                if (flag) try body_list.append(alloc, bid);
            }
            try loops.append(alloc, .{
                .header = hdr,
                .body = try body_list.toOwnedSlice(alloc),
            });
        }
    }

    return .{
        .kernel = kernel,
        .blocks = blocks,
        .insn_to_block = insn_to_block,
        .back_edges = try back_edges.toOwnedSlice(alloc),
        .loops = try loops.toOwnedSlice(alloc),
    };
}

// ---------------------------------------------------------------------------
// Check 1: Divergent EXEC / s_barrier detector
// ---------------------------------------------------------------------------

fn isSaveexec(mnem: []const u8) bool {
    if (!std.mem.startsWith(u8, mnem, "s_")) return false;
    const ops = [_][]const u8{
        "and_saveexec_", "or_saveexec_", "xor_saveexec_",
        "andn2_saveexec_", "orn2_saveexec_", "nand_saveexec_",
        "nor_saveexec_", "xnor_saveexec_",
    };
    for (ops) |op| {
        const prefix = mnem[2..];
        if (std.mem.startsWith(u8, prefix, op)) {
            const suf = prefix[op.len..];
            return std.mem.eql(u8, suf, "b32") or std.mem.eql(u8, suf, "b64");
        }
    }
    return false;
}

fn isExecNarrow(mnem: []const u8) bool {
    return std.mem.eql(u8, mnem, "s_and_b32") or
        std.mem.eql(u8, mnem, "s_and_b64") or
        std.mem.eql(u8, mnem, "s_andn2_b32") or
        std.mem.eql(u8, mnem, "s_andn2_b64");
}

fn isExecRestore(mnem: []const u8) bool {
    return std.mem.eql(u8, mnem, "s_mov_b32") or
        std.mem.eql(u8, mnem, "s_mov_b64") or
        std.mem.eql(u8, mnem, "s_or_b32") or
        std.mem.eql(u8, mnem, "s_or_b64") or
        std.mem.eql(u8, mnem, "s_xor_b32") or
        std.mem.eql(u8, mnem, "s_xor_b64");
}

fn isExecReg(op: []const u8) bool {
    const t = std.mem.trim(u8, op, " \t");
    return std.ascii.eqlIgnoreCase(t, "exec") or
        std.ascii.eqlIgnoreCase(t, "exec_lo") or
        std.ascii.eqlIgnoreCase(t, "exec_hi");
}

fn isFullExecLiteral(op: []const u8) bool {
    const t = std.mem.trim(u8, op, " \t");
    return std.mem.eql(u8, t, "-1") or
        std.ascii.eqlIgnoreCase(t, "0xffffffff") or
        std.ascii.eqlIgnoreCase(t, "0xffffffffffffffff");
}

const SavedEntry = struct {
    reg: []const u8,
    depth: u32,
};

const ExecState = struct {
    depth: u32,
    saved: []const SavedEntry,

    fn getSaved(self: ExecState, reg: []const u8) ?u32 {
        for (self.saved) |e| {
            if (std.mem.eql(u8, e.reg, reg)) return e.depth;
        }
        return null;
    }

    fn eql(a: ExecState, b: ExecState) bool {
        if (a.depth != b.depth or a.saved.len != b.saved.len) return false;
        for (a.saved) |ea| {
            const db = b.getSaved(ea.reg) orelse return false;
            if (db != ea.depth) return false;
        }
        return true;
    }
};

fn putSaved(alloc: std.mem.Allocator, saved: []const SavedEntry, reg: []const u8, depth: u32) ![]const SavedEntry {
    var list: std.ArrayList(SavedEntry) = .empty;
    var updated = false;
    for (saved) |e| {
        if (std.mem.eql(u8, e.reg, reg)) {
            try list.append(alloc, .{ .reg = e.reg, .depth = depth });
            updated = true;
        } else {
            try list.append(alloc, e);
        }
    }
    if (!updated) {
        try list.append(alloc, .{ .reg = reg, .depth = depth });
    }
    return list.toOwnedSlice(alloc);
}

fn stepExecState(
    alloc: std.mem.Allocator,
    insn: ParsedInsn,
    state: ExecState,
) !struct { next: ExecState, is_barrier: bool } {
    const mnem = insn.mnemonic;
    const ops = insn.operands;
    const is_bar = std.mem.eql(u8, mnem, "s_barrier") or std.mem.eql(u8, mnem, "s_barrier_wait");

    if (isSaveexec(mnem) and ops.len > 0) {
        const dst = try lowerDup(alloc, ops[0]);
        const new_saved = try putSaved(alloc, state.saved, dst, state.depth);
        return .{
            .next = .{ .depth = @min(@as(u32, 16), state.depth + 1), .saved = new_saved },
            .is_barrier = is_bar,
        };
    }

    if (isExecNarrow(mnem) and ops.len > 0 and isExecReg(ops[0])) {
        return .{
            .next = .{ .depth = @min(@as(u32, 16), state.depth + 1), .saved = state.saved },
            .is_barrier = is_bar,
        };
    }

    if (isExecRestore(mnem) and ops.len >= 2 and isExecReg(ops[0])) {
        if (std.mem.startsWith(u8, mnem, "s_mov_")) {
            const src = try lowerDup(alloc, ops[1]);
            if (isFullExecLiteral(src)) {
                return .{ .next = .{ .depth = 0, .saved = state.saved }, .is_barrier = is_bar };
            }
            if (state.getSaved(src)) |sd| {
                return .{ .next = .{ .depth = sd, .saved = state.saved }, .is_barrier = is_bar };
            }
            return .{
                .next = .{ .depth = if (state.depth > 0) state.depth - 1 else 0, .saved = state.saved },
                .is_barrier = is_bar,
            };
        }
        for (ops[1..]) |op| {
            if (isExecReg(op)) continue;
            const src = try lowerDup(alloc, op);
            if (state.getSaved(src)) |sd| {
                return .{ .next = .{ .depth = sd, .saved = state.saved }, .is_barrier = is_bar };
            }
        }
        return .{
            .next = .{ .depth = if (state.depth > 0) state.depth - 1 else 0, .saved = state.saved },
            .is_barrier = is_bar,
        };
    }

    return .{ .next = state, .is_barrier = is_bar };
}

fn joinExecStates(alloc: std.mem.Allocator, states: []const ExecState) !ExecState {
    var max_d: u32 = 0;
    for (states) |s| max_d = @max(max_d, s.depth);

    var common: std.ArrayList(SavedEntry) = .empty;
    for (states[0].saved) |e| {
        var md = e.depth;
        var in_all = true;
        for (states[1..]) |other| {
            if (other.getSaved(e.reg)) |od| {
                md = @max(md, od);
            } else {
                in_all = false;
                break;
            }
        }
        if (in_all) {
            try common.append(alloc, .{ .reg = e.reg, .depth = md });
        }
    }

    return .{
        .depth = max_d,
        .saved = try common.toOwnedSlice(alloc),
    };
}

fn checkDivergentBarriers(
    alloc: std.mem.Allocator,
    cfg: KernelCfg,
) !struct { diags: []Diagnostic, max_depth: u32, barrier_count: usize } {
    const nb = cfg.blocks.len;
    if (nb == 0) return .{ .diags = &.{}, .max_depth = 0, .barrier_count = 0 };

    const entry = try alloc.alloc(?ExecState, nb);
    const exit = try alloc.alloc(?ExecState, nb);
    @memset(entry, null);
    @memset(exit, null);
    entry[0] = .{ .depth = 0, .saved = &.{} };

    var worklist: std.ArrayList(usize) = .empty;
    try worklist.append(alloc, 0);
    var head: usize = 0;

    while (head < worklist.items.len) : (head += 1) {
        const bid = worklist.items[head];
        var cur = entry[bid] orelse continue;
        for (cfg.blocks[bid].insns) |insn| {
            cur = (try stepExecState(alloc, insn, cur)).next;
        }
        exit[bid] = cur;

        for (cfg.blocks[bid].succs) |succ| {
            var incoming: std.ArrayList(ExecState) = .empty;
            for (cfg.blocks[succ].preds) |p| {
                if (exit[p]) |ps| try incoming.append(alloc, ps);
            }
            if (incoming.items.len == 0) continue;
            const joined = try joinExecStates(alloc, incoming.items);
            const changed = if (entry[succ]) |prev| !prev.eql(joined) else true;
            if (changed) {
                entry[succ] = joined;
                try worklist.append(alloc, succ);
            }
        }
    }

    var diags: std.ArrayList(Diagnostic) = .empty;
    var max_depth: u32 = 0;
    var barrier_count: usize = 0;

    for (cfg.blocks) |blk| {
        var cur = entry[blk.bid] orelse continue;
        max_depth = @max(max_depth, cur.depth);
        for (blk.insns) |insn| {
            const step = try stepExecState(alloc, insn, cur);
            cur = step.next;
            max_depth = @max(max_depth, cur.depth);
            if (step.is_barrier) {
                barrier_count += 1;
                if (cur.depth > 0) {
                    try diags.append(alloc, .{
                        .severity = "error",
                        .rule = "divergent_barrier",
                        .kernel = cfg.kernel.name,
                        .block = blk.label,
                        .line = insn.line,
                        .instruction = insn.raw,
                        .message = try std.fmt.allocPrint(
                            alloc,
                            "`{s}` reachable with EXEC divergence depth={d} (Wave32 deadlock/hang risk)",
                            .{ insn.mnemonic, cur.depth },
                        ),
                    });
                }
            }
        }
    }

    return .{
        .diags = try diags.toOwnedSlice(alloc),
        .max_depth = max_depth,
        .barrier_count = barrier_count,
    };
}

// ---------------------------------------------------------------------------
// Check 2: LDS race & double-buffer ordering
// ---------------------------------------------------------------------------

fn isDsShuffle(mnem: []const u8) bool {
    return std.mem.startsWith(u8, mnem, "ds_bpermute") or
        std.mem.startsWith(u8, mnem, "ds_permute") or
        std.mem.startsWith(u8, mnem, "ds_swizzle");
}

fn isDsWrite(mnem: []const u8) bool {
    if (isDsShuffle(mnem)) return false;
    if (std.mem.startsWith(u8, mnem, "ds_write")) return true;
    const atomics = [_][]const u8{
        "ds_add", "ds_sub", "ds_rsub", "ds_inc", "ds_dec", "ds_min", "ds_max",
        "ds_and", "ds_or", "ds_xor", "ds_cmpswap", "ds_wrxchg", "ds_mskor", "ds_condxchg",
    };
    for (atomics) |p| {
        if (std.mem.startsWith(u8, mnem, p)) return true;
    }
    return false;
}

fn isDsRead(mnem: []const u8) bool {
    if (isDsShuffle(mnem)) return false;
    return std.mem.startsWith(u8, mnem, "ds_read");
}

fn parseWaitParenZero(raw: []const u8, prefix: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, raw, pos, prefix)) |idx| {
        const left_ok = idx == 0 or !isWordChar(raw[idx - 1]);
        const vstart = idx + prefix.len;
        if (left_ok) {
            if (std.mem.indexOfScalarPos(u8, raw, vstart, ')')) |rp| {
                const num_s = raw[vstart..rp];
                if (std.fmt.parseInt(u32, num_s, 10)) |v| {
                    if (v == 0) return true;
                } else |_| {}
            }
        }
        pos = idx + 1;
    }
    return false;
}

fn waitsLgkmcnt0(alloc: std.mem.Allocator, insn: ParsedInsn) !bool {
    if (std.mem.eql(u8, insn.mnemonic, "s_waitcnt")) {
        const low = try lowerDup(alloc, insn.raw);
        return parseWaitParenZero(low, "lgkmcnt(");
    }
    if (std.mem.eql(u8, insn.mnemonic, "s_wait_dscnt") or std.mem.eql(u8, insn.mnemonic, "s_wait_kmcnt")) {
        if (insn.operands.len > 0) {
            const v = std.fmt.parseInt(i64, insn.operands[0], 0) catch return false;
            return v == 0;
        }
    }
    return false;
}

fn waitsVmcnt0(alloc: std.mem.Allocator, insn: ParsedInsn) !bool {
    if (std.mem.eql(u8, insn.mnemonic, "s_waitcnt")) {
        const low = try lowerDup(alloc, insn.raw);
        return parseWaitParenZero(low, "vmcnt(");
    }
    if (std.mem.eql(u8, insn.mnemonic, "s_wait_loadcnt")) {
        if (insn.operands.len > 0) {
            const v = std.fmt.parseInt(i64, insn.operands[0], 0) catch return false;
            return v == 0;
        }
    }
    return false;
}

fn waitsVscnt0(alloc: std.mem.Allocator, insn: ParsedInsn) !bool {
    if (std.mem.eql(u8, insn.mnemonic, "s_waitcnt_vscnt")) {
        var i = insn.operands.len;
        while (i > 0) {
            i -= 1;
            const v = std.fmt.parseInt(i64, insn.operands[i], 0) catch continue;
            return v == 0;
        }
        return false;
    }
    if (std.mem.eql(u8, insn.mnemonic, "s_waitcnt")) {
        const low = try lowerDup(alloc, insn.raw);
        return parseWaitParenZero(low, "vscnt(");
    }
    if (std.mem.eql(u8, insn.mnemonic, "s_wait_storecnt")) {
        if (insn.operands.len > 0) {
            const v = std.fmt.parseInt(i64, insn.operands[0], 0) catch return false;
            return v == 0;
        }
    }
    return false;
}

const DsKey = struct {
    addr: []const u8,
    offset: ?i64,

    fn eql(a: DsKey, b: DsKey) bool {
        return std.mem.eql(u8, a.addr, b.addr) and a.offset == b.offset;
    }
};

fn dsAddrKey(alloc: std.mem.Allocator, insn: ParsedInsn, is_read: bool) !DsKey {
    const ops = insn.operands;
    const raw_addr: []const u8 = if (is_read)
        (if (ops.len >= 2) ops[1] else if (ops.len > 0) ops[0] else "*")
    else
        (if (ops.len > 0) ops[0] else "*");
    return .{
        .addr = try lowerDup(alloc, raw_addr),
        .offset = insn.offset,
    };
}

fn keysDisjointDoubleBuffer(wkey: DsKey, rkey: DsKey) bool {
    const woff = wkey.offset orelse return false;
    const roff = rkey.offset orelse return false;
    const diff = if (woff >= roff) woff - roff else roff - woff;
    return diff >= 1024;
}

fn containsDsKey(list: []const DsKey, key: DsKey) bool {
    for (list) |k| {
        if (k.eql(key)) return true;
    }
    return false;
}

fn unionDsKeys(alloc: std.mem.Allocator, a: []const DsKey, b: []const DsKey) ![]const DsKey {
    var out: std.ArrayList(DsKey) = .empty;
    for (a) |k| {
        if (!containsDsKey(out.items, k)) try out.append(alloc, k);
    }
    for (b) |k| {
        if (!containsDsKey(out.items, k)) try out.append(alloc, k);
    }
    return out.toOwnedSlice(alloc);
}

fn addDsKey(alloc: std.mem.Allocator, list: []const DsKey, key: DsKey) ![]const DsKey {
    if (containsDsKey(list, key)) return list;
    var out: std.ArrayList(DsKey) = .empty;
    try out.appendSlice(alloc, list);
    try out.append(alloc, key);
    return out.toOwnedSlice(alloc);
}

fn eqDsKeySets(a: []const DsKey, b: []const DsKey) bool {
    if (a.len != b.len) return false;
    for (a) |k| {
        if (!containsDsKey(b, k)) return false;
    }
    return true;
}

const LdsState = struct {
    unwaited_writes: []const DsKey = &.{},
    unbarriered_writes: []const DsKey = &.{},
    active_reads: []const DsKey = &.{},
    read_before_write: bool = false,
    backedge_reads: []const DsKey = &.{},

    fn eql(a: LdsState, b: LdsState) bool {
        return a.read_before_write == b.read_before_write and
            eqDsKeySets(a.unwaited_writes, b.unwaited_writes) and
            eqDsKeySets(a.unbarriered_writes, b.unbarriered_writes) and
            eqDsKeySets(a.active_reads, b.active_reads) and
            eqDsKeySets(a.backedge_reads, b.backedge_reads);
    }
};

fn stepLdsState(
    alloc: std.mem.Allocator,
    insn: ParsedInsn,
    state: LdsState,
    kernel_name: []const u8,
    block_label: []const u8,
    emit_diags: ?*std.ArrayList(Diagnostic),
) !LdsState {
    const mnem = insn.mnemonic;
    if (isDsShuffle(mnem)) return state;

    if (try waitsLgkmcnt0(alloc, insn)) {
        return .{
            .unwaited_writes = &.{},
            .unbarriered_writes = state.unbarriered_writes,
            .active_reads = state.active_reads,
            .read_before_write = state.read_before_write,
            .backedge_reads = state.backedge_reads,
        };
    }

    if (std.mem.eql(u8, mnem, "s_barrier") or std.mem.eql(u8, mnem, "s_barrier_wait")) {
        if (emit_diags) |diags| {
            if (state.unwaited_writes.len > 0) {
                try diags.append(alloc, .{
                    .severity = "error",
                    .rule = "lds_unwaited_barrier",
                    .kernel = kernel_name,
                    .block = block_label,
                    .line = insn.line,
                    .instruction = insn.raw,
                    .message = try std.fmt.allocPrint(
                        alloc,
                        "`{s}` reached with unwaited `ds_write*`; insert `s_waitcnt lgkmcnt(0)` before `s_barrier`",
                        .{mnem},
                    ),
                });
            }
        }
        return .{};
    }

    if (isDsWrite(mnem)) {
        const wkey = try dsAddrKey(alloc, insn, false);
        if (emit_diags) |diags| {
            if (containsDsKey(state.active_reads, wkey) or state.backedge_reads.len > 0) {
                const msg = if (state.backedge_reads.len > 0)
                    try std.fmt.allocPrint(
                        alloc,
                        "`{s}` overwrites LDS across loop back-edge without trailing `s_barrier`; insert `s_barrier` after consumer reads",
                        .{mnem},
                    )
                else
                    try std.fmt.allocPrint(
                        alloc,
                        "`{s}` overwrites LDS same LDS slot `({s}, {?d})` while active `ds_read*` not retired by `s_barrier`; insert `s_barrier` after consumer reads",
                        .{ mnem, wkey.addr, wkey.offset },
                    );
                try diags.append(alloc, .{
                    .severity = "error",
                    .rule = "lds_war_overwrite",
                    .kernel = kernel_name,
                    .block = block_label,
                    .line = insn.line,
                    .instruction = insn.raw,
                    .message = msg,
                });
            }
        }
        return .{
            .unwaited_writes = try addDsKey(alloc, state.unwaited_writes, wkey),
            .unbarriered_writes = try addDsKey(alloc, state.unbarriered_writes, wkey),
            .active_reads = state.active_reads,
            .read_before_write = state.read_before_write,
            .backedge_reads = &.{},
        };
    }

    if (isDsRead(mnem)) {
        const rkey = try dsAddrKey(alloc, insn, true);
        const pending = try unionDsKeys(alloc, state.unwaited_writes, state.unbarriered_writes);
        if (emit_diags) |diags| {
            if (pending.len > 0) {
                const exact_hit = containsDsKey(pending, rkey);
                const disjoint_dbuf = state.read_before_write and !exact_hit;
                var all_offset_disjoint = true;
                for (pending) |wk| {
                    if (!keysDisjointDoubleBuffer(wk, rkey)) {
                        all_offset_disjoint = false;
                        break;
                    }
                }
                if (exact_hit or (!disjoint_dbuf and !all_offset_disjoint)) {
                    const missing = if (state.unwaited_writes.len > 0)
                        "`s_waitcnt lgkmcnt(0)` + `s_barrier`"
                    else
                        "`s_barrier`";
                    try diags.append(alloc, .{
                        .severity = "error",
                        .rule = "lds_raw_hazard",
                        .kernel = kernel_name,
                        .block = block_label,
                        .line = insn.line,
                        .instruction = insn.raw,
                        .message = try std.fmt.allocPrint(
                            alloc,
                            "`{s}` follows unsynchronized `ds_write*` without intervening {s}",
                            .{ mnem, missing },
                        ),
                    });
                }
            }
        }
        const rbw = state.read_before_write or (state.unbarriered_writes.len == 0);
        return .{
            .unwaited_writes = state.unwaited_writes,
            .unbarriered_writes = state.unbarriered_writes,
            .active_reads = try addDsKey(alloc, state.active_reads, rkey),
            .read_before_write = rbw,
            .backedge_reads = state.backedge_reads,
        };
    }

    return state;
}

fn joinLdsStates(alloc: std.mem.Allocator, states: []const LdsState) !LdsState {
    var unwaited: []const DsKey = &.{};
    var unbar: []const DsKey = &.{};
    var reads: []const DsKey = &.{};
    var back_reads: []const DsKey = &.{};
    var rbw = true;
    for (states) |st| {
        unwaited = try unionDsKeys(alloc, unwaited, st.unwaited_writes);
        unbar = try unionDsKeys(alloc, unbar, st.unbarriered_writes);
        reads = try unionDsKeys(alloc, reads, st.active_reads);
        back_reads = try unionDsKeys(alloc, back_reads, st.backedge_reads);
        rbw = rbw and st.read_before_write;
    }
    return .{
        .unwaited_writes = unwaited,
        .unbarriered_writes = unbar,
        .active_reads = reads,
        .read_before_write = rbw,
        .backedge_reads = back_reads,
    };
}

fn hasBackEdge(cfg: KernelCfg, tail: usize, header: usize) bool {
    for (cfg.back_edges) |be| {
        if (be.tail == tail and be.header == header) return true;
    }
    return false;
}

fn appendDedupDiag(
    alloc: std.mem.Allocator,
    diags: *std.ArrayList(Diagnostic),
    cand: Diagnostic,
) !void {
    for (diags.items) |d| {
        if (d.line == cand.line and std.mem.eql(u8, d.rule, cand.rule) and std.mem.eql(u8, d.block, cand.block)) {
            return;
        }
    }
    try diags.append(alloc, cand);
}

fn checkLdsOrdering(
    alloc: std.mem.Allocator,
    cfg: KernelCfg,
) !struct { diags: []Diagnostic, ds_writes: usize, ds_reads: usize, ds_shuffles: usize } {
    const nb = cfg.blocks.len;
    if (nb == 0) return .{ .diags = &.{}, .ds_writes = 0, .ds_reads = 0, .ds_shuffles = 0 };

    const entry = try alloc.alloc(?LdsState, nb);
    const exit = try alloc.alloc(?LdsState, nb);
    @memset(entry, null);
    @memset(exit, null);
    entry[0] = LdsState{};

    var worklist: std.ArrayList(usize) = .empty;
    try worklist.append(alloc, 0);
    var head: usize = 0;

    while (head < worklist.items.len) : (head += 1) {
        const bid = worklist.items[head];
        var cur = entry[bid] orelse continue;
        for (cfg.blocks[bid].insns) |insn| {
            cur = try stepLdsState(alloc, insn, cur, cfg.kernel.name, cfg.blocks[bid].label, null);
        }
        exit[bid] = cur;

        for (cfg.blocks[bid].succs) |succ| {
            var incoming: std.ArrayList(LdsState) = .empty;
            for (cfg.blocks[succ].preds) |p| {
                var pst = exit[p] orelse continue;
                if (hasBackEdge(cfg, p, succ) and pst.active_reads.len > 0) {
                    pst.backedge_reads = try unionDsKeys(alloc, pst.backedge_reads, pst.active_reads);
                }
                try incoming.append(alloc, pst);
            }
            if (incoming.items.len == 0) continue;
            const joined = try joinLdsStates(alloc, incoming.items);
            const changed = if (entry[succ]) |prev| !prev.eql(joined) else true;
            if (changed) {
                entry[succ] = joined;
                try worklist.append(alloc, succ);
            }
        }
    }

    var diags: std.ArrayList(Diagnostic) = .empty;
    var ds_writes: usize = 0;
    var ds_reads: usize = 0;
    var ds_shuffles: usize = 0;

    for (cfg.blocks) |blk| {
        var cur = entry[blk.bid] orelse continue;
        for (blk.insns) |insn| {
            if (isDsShuffle(insn.mnemonic)) {
                ds_shuffles += 1;
            } else if (isDsWrite(insn.mnemonic)) {
                ds_writes += 1;
            } else if (isDsRead(insn.mnemonic)) {
                ds_reads += 1;
            }
            var blk_diags: std.ArrayList(Diagnostic) = .empty;
            cur = try stepLdsState(alloc, insn, cur, cfg.kernel.name, blk.label, &blk_diags);
            for (blk_diags.items) |d| {
                try appendDedupDiag(alloc, &diags, d);
            }
        }
    }

    return .{
        .diags = try diags.toOwnedSlice(alloc),
        .ds_writes = ds_writes,
        .ds_reads = ds_reads,
        .ds_shuffles = ds_shuffles,
    };
}

// ---------------------------------------------------------------------------
// Check 3: Cross-WG / P2P memory ordering
// ---------------------------------------------------------------------------

fn isGlobalOrBufferStore(mnem: []const u8) bool {
    return std.mem.startsWith(u8, mnem, "global_store") or
        std.mem.startsWith(u8, mnem, "buffer_store") or
        std.mem.startsWith(u8, mnem, "flat_store");
}

fn isGlobalOrBufferLoad(mnem: []const u8) bool {
    return std.mem.startsWith(u8, mnem, "global_load") or
        std.mem.startsWith(u8, mnem, "buffer_load") or
        std.mem.startsWith(u8, mnem, "flat_load");
}

fn isGlobalAtomic(mnem: []const u8) bool {
    return std.mem.startsWith(u8, mnem, "global_atomic") or
        std.mem.startsWith(u8, mnem, "buffer_atomic") or
        std.mem.startsWith(u8, mnem, "flat_atomic");
}

fn isComputePayload(mnem: []const u8) bool {
    return std.mem.startsWith(u8, mnem, "ds_write") or
        std.mem.startsWith(u8, mnem, "ds_read") or
        std.mem.startsWith(u8, mnem, "v_dot") or
        std.mem.startsWith(u8, mnem, "v_wmma") or
        std.mem.startsWith(u8, mnem, "v_mfma");
}

fn isBufferCacheInv(mnem: []const u8) bool {
    return std.mem.eql(u8, mnem, "buffer_gl0_inv") or
        std.mem.eql(u8, mnem, "buffer_gl1_inv") or
        std.mem.eql(u8, mnem, "buffer_inv");
}

const P2pState = struct {
    unwaited_payload_vstore: bool = false,
    unwaited_release_vstore: bool = false,
    unwaited_vload: bool = false,
    needs_acquire_inv: bool = false,

    fn eql(a: P2pState, b: P2pState) bool {
        return a.unwaited_payload_vstore == b.unwaited_payload_vstore and
            a.unwaited_release_vstore == b.unwaited_release_vstore and
            a.unwaited_vload == b.unwaited_vload and
            a.needs_acquire_inv == b.needs_acquire_inv;
    }
};

fn stepP2pState(
    alloc: std.mem.Allocator,
    insn: ParsedInsn,
    state: P2pState,
    kernel_name: []const u8,
    block_label: []const u8,
    in_spin_loop: bool,
    emit_diags: ?*std.ArrayList(Diagnostic),
) !P2pState {
    const mnem = insn.mnemonic;
    var payload_vs = state.unwaited_payload_vstore;
    var release_vs = state.unwaited_release_vstore;
    var vload = state.unwaited_vload;
    var need_inv = state.needs_acquire_inv;

    if (try waitsVscnt0(alloc, insn)) {
        payload_vs = false;
        release_vs = false;
    }
    if (try waitsVmcnt0(alloc, insn)) {
        vload = false;
    }
    if (isBufferCacheInv(mnem)) {
        need_inv = false;
    }

    if (std.mem.eql(u8, mnem, "s_barrier") or std.mem.eql(u8, mnem, "s_barrier_wait")) {
        if (emit_diags) |diags| {
            if (payload_vs or release_vs) {
                try diags.append(alloc, .{
                    .severity = "error",
                    .rule = "p2p_missing_wait_vscnt",
                    .kernel = kernel_name,
                    .block = block_label,
                    .line = insn.line,
                    .instruction = insn.raw,
                    .message = try std.fmt.allocPrint(
                        alloc,
                        "`{s}` reached with unwaited vector store; insert `s_waitcnt_vscnt null, 0`",
                        .{mnem},
                    ),
                });
            }
        }
        return .{ .unwaited_payload_vstore = false, .unwaited_release_vstore = false, .unwaited_vload = vload, .needs_acquire_inv = need_inv };
    }

    if (isGlobalAtomic(mnem)) {
        if (emit_diags) |diags| {
            if (payload_vs) {
                try diags.append(alloc, .{
                    .severity = "error",
                    .rule = "p2p_missing_wait_vscnt",
                    .kernel = kernel_name,
                    .block = block_label,
                    .line = insn.line,
                    .instruction = insn.raw,
                    .message = try std.fmt.allocPrint(
                        alloc,
                        "Cross-WG/P2P atomic `{s}` issued after unwaited store without `s_waitcnt_vscnt null, 0`",
                        .{mnem},
                    ),
                });
            }
            if (vload) {
                try diags.append(alloc, .{
                    .severity = "error",
                    .rule = "p2p_missing_wait_vmcnt",
                    .kernel = kernel_name,
                    .block = block_label,
                    .line = insn.line,
                    .instruction = insn.raw,
                    .message = try std.fmt.allocPrint(
                        alloc,
                        "Cross-WG/P2P atomic `{s}` issued with unwaited load without `s_waitcnt vmcnt(0)`",
                        .{mnem},
                    ),
                });
            }
        }
        return .{ .unwaited_payload_vstore = false, .unwaited_release_vstore = false, .unwaited_vload = false, .needs_acquire_inv = true };
    }

    if (isGlobalOrBufferStore(mnem)) {
        const is_release = std.mem.startsWith(u8, mnem, "global_store") and insn.hasCacheBypass();
        if (is_release) {
            if (emit_diags) |diags| {
                if (payload_vs) {
                    try diags.append(alloc, .{
                        .severity = "error",
                        .rule = "p2p_missing_wait_vscnt",
                        .kernel = kernel_name,
                        .block = block_label,
                        .line = insn.line,
                        .instruction = insn.raw,
                        .message = try std.fmt.allocPrint(
                            alloc,
                            "P2P release store `{s}` issued after unwaited payload store without `s_waitcnt_vscnt null, 0`",
                            .{mnem},
                        ),
                    });
                }
                if (vload) {
                    try diags.append(alloc, .{
                        .severity = "error",
                        .rule = "p2p_missing_wait_vmcnt",
                        .kernel = kernel_name,
                        .block = block_label,
                        .line = insn.line,
                        .instruction = insn.raw,
                        .message = try std.fmt.allocPrint(
                            alloc,
                            "P2P release store `{s}` issued with unwaited load without `s_waitcnt vmcnt(0)`",
                            .{mnem},
                        ),
                    });
                }
            }
            return .{ .unwaited_payload_vstore = payload_vs, .unwaited_release_vstore = true, .unwaited_vload = vload, .needs_acquire_inv = need_inv };
        }
        return .{ .unwaited_payload_vstore = true, .unwaited_release_vstore = release_vs, .unwaited_vload = vload, .needs_acquire_inv = need_inv };
    }

    if (isGlobalOrBufferLoad(mnem)) {
        const has_bypass = insn.hasCacheBypass();
        if (emit_diags) |diags| {
            if (!has_bypass and (in_spin_loop or need_inv)) {
                try diags.append(alloc, .{
                    .severity = "error",
                    .rule = "p2p_missing_acquire_inv",
                    .kernel = kernel_name,
                    .block = block_label,
                    .line = insn.line,
                    .instruction = insn.raw,
                    .message = try std.fmt.allocPrint(
                        alloc,
                        "P2P/cross-WG acquire load `{s}` lacks cache bypass (`glc`/`dlc`/`sc0`/`sc1`) or prior `buffer_gl0_inv`/`buffer_gl1_inv`",
                        .{mnem},
                    ),
                });
            }
        }
        return .{ .unwaited_payload_vstore = payload_vs, .unwaited_release_vstore = release_vs, .unwaited_vload = true, .needs_acquire_inv = need_inv };
    }

    return .{ .unwaited_payload_vstore = payload_vs, .unwaited_release_vstore = release_vs, .unwaited_vload = vload, .needs_acquire_inv = need_inv };
}

fn joinP2pStates(states: []const P2pState) P2pState {
    var out = P2pState{};
    for (states) |s| {
        out.unwaited_payload_vstore = out.unwaited_payload_vstore or s.unwaited_payload_vstore;
        out.unwaited_release_vstore = out.unwaited_release_vstore or s.unwaited_release_vstore;
        out.unwaited_vload = out.unwaited_vload or s.unwaited_vload;
        out.needs_acquire_inv = out.needs_acquire_inv or s.needs_acquire_inv;
    }
    return out;
}

fn detectSpinWaitLoops(
    alloc: std.mem.Allocator,
    cfg: KernelCfg,
) !struct { spin_blocks: []bool, loop_inv_blocks: []bool, diags: []Diagnostic } {
    const nb = cfg.blocks.len;
    const spin_blocks = try alloc.alloc(bool, nb);
    const loop_inv_blocks = try alloc.alloc(bool, nb);
    @memset(spin_blocks, false);
    @memset(loop_inv_blocks, false);
    var diags: std.ArrayList(Diagnostic) = .empty;

    for (cfg.loops) |lp| {
        var has_vec_load = false;
        var has_scalar_load = false;
        var has_compute = false;
        var has_store = false;
        var has_bypass = false;
        var has_sleep = false;
        var has_inv_in_loop = false;
        var has_s_inv = false;

        for (lp.body) |b| {
            for (cfg.blocks[b].insns) |i| {
                if (isGlobalOrBufferLoad(i.mnemonic) or isGlobalAtomic(i.mnemonic)) has_vec_load = true;
                if (std.mem.startsWith(u8, i.mnemonic, "s_load")) has_scalar_load = true;
                if (isComputePayload(i.mnemonic)) has_compute = true;
                if (isGlobalOrBufferStore(i.mnemonic)) has_store = true;
                if (i.hasCacheBypass() or isBufferCacheInv(i.mnemonic) or std.mem.eql(u8, i.mnemonic, "s_dcache_inv")) has_bypass = true;
                if (std.mem.eql(u8, i.mnemonic, "s_sleep")) has_sleep = true;
                if (std.mem.eql(u8, i.mnemonic, "buffer_gl0_inv") or std.mem.eql(u8, i.mnemonic, "buffer_gl1_inv")) has_inv_in_loop = true;
                if (std.mem.eql(u8, i.mnemonic, "s_dcache_inv")) has_s_inv = true;
            }
        }

        if (has_inv_in_loop) {
            for (lp.body) |b| loop_inv_blocks[b] = true;
        }
        if (has_compute) continue;
        if (!(has_vec_load or (has_scalar_load and !has_store))) continue;
        if (has_store and !has_bypass and !has_sleep) continue;

        for (lp.body) |b| spin_blocks[b] = true;

        if (!has_vec_load and has_scalar_load) {
            for (lp.body) |b| {
                for (cfg.blocks[b].insns) |insn| {
                    if (std.mem.startsWith(u8, insn.mnemonic, "s_load") and !insn.hasCacheBypass() and !has_s_inv) {
                        try diags.append(alloc, .{
                            .severity = "error",
                            .rule = "p2p_missing_acquire_inv",
                            .kernel = cfg.kernel.name,
                            .block = cfg.blocks[b].label,
                            .line = insn.line,
                            .instruction = insn.raw,
                            .message = try std.fmt.allocPrint(
                                alloc,
                                "Scalar spin-wait load `{s}` lacks `glc` or `s_dcache_inv`",
                                .{insn.mnemonic},
                            ),
                        });
                    }
                }
            }
        }

        if (!has_sleep) {
            const hdr_blk = cfg.blocks[lp.header];
            const first_insn = hdr_blk.insns[0];
            try diags.append(alloc, .{
                .severity = "error",
                .rule = "p2p_spin_missing_sleep",
                .kernel = cfg.kernel.name,
                .block = hdr_blk.label,
                .line = first_insn.line,
                .instruction = first_insn.raw,
                .message = try std.fmt.allocPrint(
                    alloc,
                    "P2P/cross-WG spin-wait loop at {s} lacks `s_sleep` (risks starving co-scheduled Wave32 waves)",
                    .{hdr_blk.label},
                ),
            });
        }
    }

    return .{
        .spin_blocks = spin_blocks,
        .loop_inv_blocks = loop_inv_blocks,
        .diags = try diags.toOwnedSlice(alloc),
    };
}

fn checkP2pOrdering(alloc: std.mem.Allocator, cfg: KernelCfg) ![]Diagnostic {
    const nb = cfg.blocks.len;
    if (nb == 0) return &.{};

    const spin_info = try detectSpinWaitLoops(alloc, cfg);

    const entry = try alloc.alloc(?P2pState, nb);
    const exit = try alloc.alloc(?P2pState, nb);
    @memset(entry, null);
    @memset(exit, null);
    entry[0] = P2pState{};

    var worklist: std.ArrayList(usize) = .empty;
    try worklist.append(alloc, 0);
    var head: usize = 0;

    while (head < worklist.items.len) : (head += 1) {
        const bid = worklist.items[head];
        var cur = entry[bid] orelse continue;
        const in_spin = spin_info.spin_blocks[bid] and !spin_info.loop_inv_blocks[bid];
        for (cfg.blocks[bid].insns) |insn| {
            cur = try stepP2pState(alloc, insn, cur, cfg.kernel.name, cfg.blocks[bid].label, in_spin, null);
        }
        if (in_spin) cur.needs_acquire_inv = true;
        exit[bid] = cur;

        for (cfg.blocks[bid].succs) |succ| {
            var incoming: std.ArrayList(P2pState) = .empty;
            for (cfg.blocks[succ].preds) |p| {
                if (exit[p]) |ps| try incoming.append(alloc, ps);
            }
            if (incoming.items.len == 0) continue;
            const joined = joinP2pStates(incoming.items);
            const changed = if (entry[succ]) |prev| !prev.eql(joined) else true;
            if (changed) {
                entry[succ] = joined;
                try worklist.append(alloc, succ);
            }
        }
    }

    var diags: std.ArrayList(Diagnostic) = .empty;
    for (spin_info.diags) |d| try appendDedupDiag(alloc, &diags, d);

    for (cfg.blocks) |blk| {
        var cur = entry[blk.bid] orelse continue;
        const in_spin = spin_info.spin_blocks[blk.bid] and !spin_info.loop_inv_blocks[blk.bid];
        for (blk.insns) |insn| {
            var blk_diags: std.ArrayList(Diagnostic) = .empty;
            cur = try stepP2pState(alloc, insn, cur, cfg.kernel.name, blk.label, in_spin, &blk_diags);
            for (blk_diags.items) |d| {
                try appendDedupDiag(alloc, &diags, d);
            }
        }
    }

    return diags.toOwnedSlice(alloc);
}

fn diagLessThan(_: void, a: Diagnostic, b: Diagnostic) bool {
    if (a.line != b.line) return a.line < b.line;
    return std.mem.lessThan(u8, a.rule, b.rule);
}

pub fn verifyKernel(
    alloc: std.mem.Allocator,
    kernel: ParsedKernel,
    mcpu: []const u8,
    check_p2p: bool,
) !KernelVerifyReport {
    const cfg = try buildCfg(alloc, kernel);
    const bar_res = try checkDivergentBarriers(alloc, cfg);
    const lds_res = try checkLdsOrdering(alloc, cfg);

    var global_atomics: usize = 0;
    var sleeps: usize = 0;
    for (kernel.insns) |i| {
        if (isGlobalAtomic(i.mnemonic)) global_atomics += 1;
        if (std.mem.eql(u8, i.mnemonic, "s_sleep")) sleeps += 1;
    }
    const auto_p2p = (global_atomics > 0) or (sleeps > 0);
    const run_p2p = check_p2p or auto_p2p;
    const p2p_diags = if (run_p2p) try checkP2pOrdering(alloc, cfg) else &[_]Diagnostic{};

    var all_diags: std.ArrayList(Diagnostic) = .empty;
    try all_diags.appendSlice(alloc, bar_res.diags);
    try all_diags.appendSlice(alloc, lds_res.diags);
    try all_diags.appendSlice(alloc, p2p_diags);
    std.mem.sort(Diagnostic, all_diags.items, {}, diagLessThan);

    var errs: std.ArrayList([]u8) = .empty;
    for (all_diags.items) |d| {
        var upper_buf: [32]u8 = undefined;
        const n = @min(d.severity.len, upper_buf.len);
        for (0..n) |i| upper_buf[i] = std.ascii.toUpper(d.severity[i]);
        try errs.append(alloc, try std.fmt.allocPrint(
            alloc,
            "[{s}] {s} ({s}, line {d}) [{s}] `{s}`: {s}",
            .{ upper_buf[0..n], d.kernel, d.block, d.line, d.rule, d.instruction, d.message },
        ));
    }

    var edge_count: usize = 0;
    for (cfg.blocks) |b| edge_count += b.succs.len;

    return .{
        .kernel = kernel.name,
        .mcpu = mcpu,
        .passed = all_diags.items.len == 0,
        .p2p_checked = run_p2p,
        .p2p_auto_triggered = !check_p2p and auto_p2p,
        .stats = .{
            .blocks = cfg.blocks.len,
            .edges = edge_count,
            .back_edges = cfg.back_edges.len,
            .instructions = kernel.insns.len,
            .max_exec_depth = bar_res.max_depth,
            .barriers = bar_res.barrier_count,
            .ds_writes = lds_res.ds_writes,
            .ds_reads = lds_res.ds_reads,
            .ds_shuffles = lds_res.ds_shuffles,
            .global_atomics = global_atomics,
            .sleeps = sleeps,
        },
        .diagnostics = try all_diags.toOwnedSlice(alloc),
        .errors = try errs.toOwnedSlice(alloc),
    };
}

pub const VerifyAsmOptions = struct {
    kernel: ?[]const u8 = null,
    mcpu: []const u8 = "gfx1030",
    check_p2p: bool = false,
    is_objdump: bool = false,
    source: []const u8 = "<memory>",
};

pub fn verifyAsmText(
    backing_allocator: std.mem.Allocator,
    text: []const u8,
    opts: VerifyAsmOptions,
) !VerifyReport {
    var arena = std.heap.ArenaAllocator.init(backing_allocator);
    errdefer arena.deinit();
    const alloc = arena.allocator();

    var parsed = try parseAsmKernels(alloc, text, opts.is_objdump);
    if (opts.kernel) |kname| {
        var matched: std.ArrayList(ParsedKernel) = .empty;
        for (parsed) |pk| {
            if (std.mem.eql(u8, pk.name, kname)) try matched.append(alloc, pk);
        }
        if (matched.items.len == 0) {
            var errs = try alloc.alloc([]u8, 1);
            errs[0] = try std.fmt.allocPrint(alloc, "Kernel '{s}' not found in {s}", .{ kname, opts.source });
            return .{
                .arena = arena,
                .schema_version = SCHEMA_VERSION,
                .mcpu = try alloc.dupe(u8, opts.mcpu),
                .source = try alloc.dupe(u8, opts.source),
                .passed = false,
                .kernels = &.{},
                .errors = errs,
            };
        }
        parsed = try matched.toOwnedSlice(alloc);
    } else if (parsed.len == 0) {
        var errs = try alloc.alloc([]u8, 1);
        errs[0] = try std.fmt.allocPrint(alloc, "No AMDGCN instructions/kernels parsed from {s}", .{opts.source});
        return .{
            .arena = arena,
            .schema_version = SCHEMA_VERSION,
            .mcpu = try alloc.dupe(u8, opts.mcpu),
            .source = try alloc.dupe(u8, opts.source),
            .passed = false,
            .kernels = &.{},
            .errors = errs,
        };
    }

    const mcpu_dup = try alloc.dupe(u8, opts.mcpu);
    const src_dup = try alloc.dupe(u8, opts.source);
    var k_reports = try alloc.alloc(KernelVerifyReport, parsed.len);
    var all_errors: std.ArrayList([]u8) = .empty;

    for (parsed, 0..) |pk, idx| {
        k_reports[idx] = try verifyKernel(alloc, pk, mcpu_dup, opts.check_p2p);
        for (k_reports[idx].errors) |e| try all_errors.append(alloc, e);
    }

    return .{
        .arena = arena,
        .schema_version = SCHEMA_VERSION,
        .mcpu = mcpu_dup,
        .source = src_dup,
        .passed = all_errors.items.len == 0,
        .kernels = k_reports,
        .errors = try all_errors.toOwnedSlice(alloc),
    };
}

pub fn runLlvmObjdump(
    allocator: std.mem.Allocator,
    io: std.Io,
    llvm_bin: []const u8,
    mcpu: []const u8,
    hsaco_path: []const u8,
) ![]u8 {
    const objdump = try std.fmt.allocPrint(allocator, "{s}/llvm-objdump", .{std.mem.trimEnd(u8, llvm_bin, "/")});
    defer allocator.free(objdump);
    if (!pathExists(io, objdump)) return error.LlvmObjdumpNotFound;

    const mcpu_arg = try std.fmt.allocPrint(allocator, "--mcpu={s}", .{mcpu});
    defer allocator.free(mcpu_arg);

    const res = try std.process.run(allocator, io, .{
        .argv = &.{ objdump, mcpu_arg, "-d", hsaco_path },
        .stdout_limit = .limited(256 * 1024 * 1024),
        .stderr_limit = .limited(4 * 1024 * 1024),
    });
    defer allocator.free(res.stderr);
    if (!res.term.success()) {
        allocator.free(res.stdout);
        return error.LlvmObjdumpFailed;
    }
    return res.stdout;
}
