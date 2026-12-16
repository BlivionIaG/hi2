// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Shared HIX2-KIR Viterbi batch codec descriptor table.
//!
//! The table lives in `kir_viterbi_codecs.inc` so the Metal Objective-C host
//! (`tools/kir-metal/metal_batch.m`) and the Zig KIR/KFD paths consume the
//! same codec descriptors: kS, fine bits, delta, words, and the per-backend
//! kernel file/symbol names.

const std = @import("std");

pub const Family = struct {
    pub const u24_tri: u8 = 0;
    pub const u24_ih4s: u8 = 1;
    pub const u24_p3sum: u8 = 3;
    pub const u24_p4sum: u8 = 4;
    pub const plain8: u8 = 6;
};

pub const ViterbiCodec = struct {
    cid: u8,
    fam: u8,
    ks: u8,
    f_bits: u8,
    delta: u8,
    n_words: u16,
    metal_msl_file: []const u8,
    metal_kernel: []const u8,
    hip_hsaco_file: []const u8,
    hip_kernel: []const u8,
    /// Null-terminated copy of `hip_kernel` for `DeviceHAL.getKernel`.
    hip_kernel_z: [:0]const u8,

    pub fn isPlain8(self: ViterbiCodec) bool {
        return self.fam == Family.plain8;
    }
};

fn sentinelString(comptime s: []const u8) [:0]const u8 {
    const buf = comptime blk: {
        var bytes: [s.len + 1]u8 = undefined;
        @memcpy(bytes[0..s.len], s);
        bytes[s.len] = 0;
        break :blk bytes;
    };
    return buf[0..s.len :0];
}

const raw_table = @embedFile("kir_viterbi_codecs.inc");
const max_codecs: usize = 32;

fn parseUint(comptime T: type, comptime field: []const u8) T {
    const trimmed = std.mem.trim(u8, field, " \t\r\n");
    return std.fmt.parseInt(T, trimmed, 10) catch
        @compileError("invalid integer in kir_viterbi_codecs.inc: '" ++ trimmed ++ "'");
}

fn parseString(comptime field: []const u8) []const u8 {
    const trimmed = std.mem.trim(u8, field, " \t\r\n");
    if (trimmed.len < 2 or trimmed[0] != '"' or trimmed[trimmed.len - 1] != '"') {
        @compileError("invalid string in kir_viterbi_codecs.inc: '" ++ trimmed ++ "'");
    }
    return trimmed[1 .. trimmed.len - 1];
}

pub const descriptors: []const ViterbiCodec = blk: {
    @setEvalBranchQuota(200_000);
    var parsed: [max_codecs]ViterbiCodec = undefined;
    var count: usize = 0;
    var lines = std.mem.splitScalar(u8, raw_table, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (!std.mem.startsWith(u8, line, "HIX2_KIR_CODEC(")) continue;
        if (line.len < "HIX2_KIR_CODEC()".len or line[line.len - 1] != ')') {
            @compileError("malformed HIX2_KIR_CODEC line in kir_viterbi_codecs.inc");
        }
        const body = line["HIX2_KIR_CODEC(".len .. line.len - 1];
        var fields: [10][]const u8 = undefined;
        var field_count: usize = 0;
        var parts = std.mem.splitScalar(u8, body, ',');
        while (parts.next()) |part| {
            if (field_count >= fields.len) {
                @compileError("too many fields in kir_viterbi_codecs.inc");
            }
            fields[field_count] = part;
            field_count += 1;
        }
        if (field_count != fields.len) {
            @compileError("expected 10 fields in kir_viterbi_codecs.inc");
        }
        if (count >= max_codecs) @compileError("kir_viterbi_codecs.inc has too many codecs");
        const hip_kernel = parseString(fields[9]);
        parsed[count] = .{
            .cid = parseUint(u8, fields[0]),
            .fam = parseUint(u8, fields[1]),
            .ks = parseUint(u8, fields[2]),
            .f_bits = parseUint(u8, fields[3]),
            .delta = parseUint(u8, fields[4]),
            .n_words = parseUint(u16, fields[5]),
            .metal_msl_file = parseString(fields[6]),
            .metal_kernel = parseString(fields[7]),
            .hip_hsaco_file = parseString(fields[8]),
            .hip_kernel = hip_kernel,
            .hip_kernel_z = sentinelString(hip_kernel),
        };
        count += 1;
    }
    const out: [count]ViterbiCodec = parsed[0..count].*;
    break :blk &out;
};

pub fn findIndex(cid: u8) ?usize {
    inline for (descriptors, 0..) |desc, i| {
        if (desc.cid == cid) return i;
    }
    return null;
}

pub fn find(cid: u8) ?ViterbiCodec {
    inline for (descriptors) |desc| {
        if (desc.cid == cid) return desc;
    }
    return null;
}

test "descriptor table is sorted, unique, and layout-consistent" {
    try std.testing.expect(descriptors.len >= 20);
    var prev_cid: i32 = -1;
    for (descriptors) |desc| {
        try std.testing.expect(@as(i32, desc.cid) > prev_cid);
        prev_cid = desc.cid;
        if (desc.isPlain8()) {
            try std.testing.expectEqual(@as(u16, 64), desc.n_words);
            try std.testing.expectEqual(@as(u8, 0), desc.ks);
            try std.testing.expectEqual(@as(u8, 0), desc.f_bits);
            continue;
        }
        try std.testing.expect(desc.ks >= 6 and desc.ks <= 12);
        try std.testing.expect(desc.f_bits <= 4);
        const wc: u16 = @intCast((@as(usize, 64) * desc.ks + 31) / 32);
        try std.testing.expectEqual(desc.n_words, wc + 8 * @as(u16, desc.f_bits));
    }
}
