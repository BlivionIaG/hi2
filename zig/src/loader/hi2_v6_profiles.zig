// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Single HI2 v6 codec registry and wire-profile capability layer.
//!
//! Codec lookup and bpw selection read `hi2_v6.CODES_V6` directly so there is
//! no second codec table. Wire profiles describe the capabilities of the
//! v6.0/v6.1/v6.2 containers, treat v6.3 as an alias of v6.2, and keep the
//! legacy v6.0/v6.1 wire formats read-only.

const std = @import("std");
const v6 = @import("hi2_v6");

pub const CodecSpec = v6.V6CodeSpec;
pub const CODEC_COUNT: usize = v6.CODES_V6.len;

pub const BpwTier = struct {
    bpw_x100: u16,
    codec_id: u8,
};

/// Canonical quantizer target points and their codecs:
/// 2.5 -> u24_tri_k2p5, 2.75 -> u24_tri_f1_k2p75_d4,
/// 3.0 -> u24_tri_f1_k3_d3.
pub const BPW_TIERS = [_]BpwTier{
    .{ .bpw_x100 = 200, .codec_id = 1 },
    .{ .bpw_x100 = 225, .codec_id = 33 },
    .{ .bpw_x100 = 250, .codec_id = 2 },
    .{ .bpw_x100 = 275, .codec_id = 5 },
    .{ .bpw_x100 = 300, .codec_id = 6 },
    .{ .bpw_x100 = 325, .codec_id = 17 },
    .{ .bpw_x100 = 350, .codec_id = 38 },
    .{ .bpw_x100 = 375, .codec_id = 18 },
    .{ .bpw_x100 = 400, .codec_id = 9 },
    .{ .bpw_x100 = 425, .codec_id = 10 },
    .{ .bpw_x100 = 450, .codec_id = 34 },
    .{ .bpw_x100 = 475, .codec_id = 35 },
    .{ .bpw_x100 = 500, .codec_id = 24 },
    .{ .bpw_x100 = 525, .codec_id = 26 },
    .{ .bpw_x100 = 600, .codec_id = 28 },
    .{ .bpw_x100 = 800, .codec_id = 23 },
};

pub fn codecById(code_id: u8) !CodecSpec {
    return codecByIdOrNull(code_id) orelse error.UnknownHi2V6CodeId;
}

pub fn codecByIdOrNull(code_id: u8) ?CodecSpec {
    if (code_id >= v6.CODES_V6.len) return null;
    return v6.CODES_V6[code_id];
}

pub fn codecByName(name: []const u8) !CodecSpec {
    return codecByNameOrNull(name) orelse error.UnknownHi2V6CodecName;
}

pub fn codecByNameOrNull(name: []const u8) ?CodecSpec {
    for (v6.CODES_V6) |spec| {
        if (std.mem.eql(u8, spec.name, name)) return spec;
    }
    return null;
}

pub fn codecIdByName(name: []const u8) ?u8 {
    return (codecByNameOrNull(name) orelse return null).code_id;
}

fn validateTargetBpw(target_bpw: f64) !void {
    if (!std.math.isFinite(target_bpw) or target_bpw <= 0.0) return error.InvalidTargetBpw;
}

/// Exact canonical target selection: only 2.5, 2.75, and 3.0 are accepted.
pub fn codecIdForBpwExact(target_bpw: f64) !u8 {
    try validateTargetBpw(target_bpw);
    for (BPW_TIERS) |tier| {
        const tier_bpw = @as(f64, @floatFromInt(tier.bpw_x100)) / 100.0;
        if (@abs(target_bpw - tier_bpw) <= 1e-9) return tier.codec_id;
    }
    return error.UnsupportedTargetBpw;
}

/// Select the canonical target codec, snapping non-tier targets to the nearest
/// supported bpw tier. Ties prefer the lower bpw.
pub fn codecIdForBpw(target_bpw: f64) !u8 {
    try validateTargetBpw(target_bpw);
    const target_x100 = target_bpw * 100.0;
    var best = BPW_TIERS[0];
    var best_dist = @abs(target_x100 - @as(f64, @floatFromInt(best.bpw_x100)));
    for (BPW_TIERS[1..]) |tier| {
        const dist = @abs(target_x100 - @as(f64, @floatFromInt(tier.bpw_x100)));
        if (dist < best_dist) {
            best = tier;
            best_dist = dist;
        }
    }
    return best.codec_id;
}

pub fn codecForBpwExact(target_bpw: f64) !CodecSpec {
    return codecById(try codecIdForBpwExact(target_bpw));
}

pub fn codecForBpw(target_bpw: f64) !CodecSpec {
    return codecById(try codecIdForBpw(target_bpw));
}

fn absDiff(a: u16, b: u16) u16 {
    return if (a > b) a - b else b - a;
}

/// Nearest codec across all 33 normative `CODES_V6` entries, not only the
/// canonical quantizer target tiers. Ties prefer the lower `code_id`.
pub fn nearestCodecForBpwX100(bpw_x100: u16) CodecSpec {
    var best = v6.CODES_V6[0];
    var best_dist = absDiff(best.bpw_x100, bpw_x100);
    for (v6.CODES_V6[1..]) |spec| {
        const dist = absDiff(spec.bpw_x100, bpw_x100);
        if (dist < best_dist) {
            best = spec;
            best_dist = dist;
        }
    }
    return best;
}

pub fn nearestCodecForBpw(target_bpw: f64) !CodecSpec {
    try validateTargetBpw(target_bpw);
    const target_x100 = target_bpw * 100.0;
    var best = v6.CODES_V6[0];
    var best_dist = @abs(target_x100 - @as(f64, @floatFromInt(best.bpw_x100)));
    for (v6.CODES_V6[1..]) |spec| {
        const dist = @abs(target_x100 - @as(f64, @floatFromInt(spec.bpw_x100)));
        if (dist < best_dist) {
            best = spec;
            best_dist = dist;
        }
    }
    return best;
}

pub const FormatVersion = enum {
    v6_0,
    v6_1,
    v6_2,

    pub fn canonicalString(self: FormatVersion) []const u8 {
        return switch (self) {
            .v6_0 => "6.0",
            .v6_1 => "6.1",
            .v6_2 => "6.2",
        };
    }

    pub fn isLegacyReadOnly(self: FormatVersion) bool {
        return self != .v6_2;
    }
};

pub const WritePolicy = enum {
    read_only,
    writable,
};

pub const Profile = struct {
    version: FormatVersion,
    blk_scale: bool,
    slim_container: bool,
    per_strip_alloc: bool,
    write_policy: WritePolicy,

    pub fn canonicalVersion(self: Profile) []const u8 {
        return self.version.canonicalString();
    }

    pub fn isReadOnly(self: Profile) bool {
        return self.write_policy == .read_only;
    }

    pub fn canWrite(self: Profile) bool {
        return self.write_policy == .writable;
    }

    pub fn requireWritable(self: Profile) !void {
        if (self.write_policy == .read_only) return error.LegacyReadOnly;
    }
};

pub const PROFILE_V6_0: Profile = .{
    .version = .v6_0,
    .blk_scale = false,
    .slim_container = false,
    .per_strip_alloc = false,
    .write_policy = .read_only,
};

pub const PROFILE_V6_1: Profile = .{
    .version = .v6_1,
    .blk_scale = true,
    .slim_container = false,
    .per_strip_alloc = false,
    .write_policy = .read_only,
};

pub const PROFILE_V6_2: Profile = .{
    .version = .v6_2,
    .blk_scale = true,
    .slim_container = true,
    .per_strip_alloc = true,
    .write_policy = .writable,
};

pub const PROFILES = [_]Profile{
    PROFILE_V6_0,
    PROFILE_V6_1,
    PROFILE_V6_2,
};

fn versionTextCore(text: []const u8) []const u8 {
    var s = std.mem.trim(u8, text, " \t\r\n");
    if (s.len >= 3 and std.ascii.eqlIgnoreCase(s[0..3], "hi2")) {
        s = s[3..];
    }
    if (s.len > 0 and (s[0] == 'v' or s[0] == 'V')) {
        s = s[1..];
    }
    return s;
}

/// Parse a v6 format version string. Accepts `6`, `v6.1`, `hi2v6.2`, etc.
/// `6.3` is normalized to the canonical v6.2 wire profile.
pub fn parseVersion(text: []const u8) !FormatVersion {
    const s = versionTextCore(text);
    if (std.mem.eql(u8, s, "6") or std.mem.eql(u8, s, "6.0")) return .v6_0;
    if (std.mem.eql(u8, s, "6.1")) return .v6_1;
    if (std.mem.eql(u8, s, "6.2") or std.mem.eql(u8, s, "6.3")) return .v6_2;
    return error.UnsupportedHi2V6Version;
}

/// Parse a numeric v6 format version. Integer `6` is v6.0; `6.3` is the
/// canonical v6.2 wire profile.
pub fn parseVersionNumber(value: f64) !FormatVersion {
    if (!std.math.isFinite(value)) return error.UnsupportedHi2V6Version;
    if (value == 6.0) return .v6_0;
    if (value == 6.1) return .v6_1;
    if (value == 6.2 or value == 6.3) return .v6_2;
    return error.UnsupportedHi2V6Version;
}

pub fn parseVersionInteger(value: i64) !FormatVersion {
    return switch (value) {
        6 => .v6_0,
        else => error.UnsupportedHi2V6Version,
    };
}

pub fn profileForVersion(version: FormatVersion) Profile {
    return switch (version) {
        .v6_0 => PROFILE_V6_0,
        .v6_1 => PROFILE_V6_1,
        .v6_2 => PROFILE_V6_2,
    };
}

pub fn profileForVersionText(text: []const u8) !Profile {
    return profileForVersion(try parseVersion(text));
}

pub fn profileForVersionNumber(value: f64) !Profile {
    return profileForVersion(try parseVersionNumber(value));
}

pub fn isLegacyReadOnly(version: FormatVersion) bool {
    return profileForVersion(version).write_policy == .read_only;
}

pub fn canWriteVersion(version: FormatVersion) bool {
    return profileForVersion(version).write_policy == .writable;
}

pub fn requireWritableVersion(version: FormatVersion) !Profile {
    const profile = profileForVersion(version);
    try profile.requireWritable();
    return profile;
}

pub fn requireWritableText(text: []const u8) !Profile {
    const profile = try profileForVersionText(text);
    try profile.requireWritable();
    return profile;
}

test "codec lookup and bpw selection" {
    try std.testing.expectEqual(@as(usize, 39), CODEC_COUNT);
    for (v6.CODES_V6, 0..) |spec, i| {
        try std.testing.expectEqual(@as(u8, @intCast(i)), spec.code_id);
        try std.testing.expectEqual(spec, try codecById(spec.code_id));
        try std.testing.expectEqual(spec, try codecByName(spec.name));
        try std.testing.expectEqual(@as(?u8, spec.code_id), codecIdByName(spec.name));
    }
    try std.testing.expectEqualStrings("u24_p3sum_k3p5", (try codecById(38)).name);
    try std.testing.expectEqual(@as(?CodecSpec, null), codecByIdOrNull(255));
    try std.testing.expectError(error.UnknownHi2V6CodecName, codecByName("nope_codec"));
    try std.testing.expectEqual(@as(?CodecSpec, null), codecByNameOrNull("nope_codec"));

    try std.testing.expectEqual(@as(u8, 9), (try codecByName("u24_tri_f2_k4_d2")).code_id);
    try std.testing.expectEqualStrings("plain8", (try codecById(23)).name);

    try std.testing.expectEqual(@as(u8, 2), try codecIdForBpwExact(2.5));
    try std.testing.expectEqual(@as(u8, 5), try codecIdForBpwExact(2.75));
    try std.testing.expectEqual(@as(u8, 6), try codecIdForBpwExact(3.0));
    try std.testing.expectError(error.UnsupportedTargetBpw, codecIdForBpwExact(2.6));
    try std.testing.expectError(error.InvalidTargetBpw, codecIdForBpwExact(0.0));
    try std.testing.expectError(error.InvalidTargetBpw, codecIdForBpwExact(std.math.nan(f64)));

    // Non-tier targets snap to the nearest supported tier (ties to lower bpw).
    try std.testing.expectEqual(@as(u8, 2), try codecIdForBpw(2.4));
    try std.testing.expectEqual(@as(u8, 2), try codecIdForBpw(2.6));
    try std.testing.expectEqual(@as(u8, 2), try codecIdForBpw(2.625));
    try std.testing.expectEqual(@as(u8, 5), try codecIdForBpw(2.65));
    try std.testing.expectEqual(@as(u8, 6), try codecIdForBpw(2.9));
    try std.testing.expectEqualStrings("u24_tri_k2p5", (try codecForBpw(2.5)).name);
    try std.testing.expectEqualStrings("u24_tri_f1_k2p75_d4", (try codecForBpwExact(2.75)).name);
    try std.testing.expectEqualStrings("u24_tri_f1_k3_d3", (try codecForBpw(3.0)).name);
    try std.testing.expectError(error.InvalidTargetBpw, codecForBpw(-1.0));

    // Nearest over the full registry tie-breaks to the lowest code_id.
    try std.testing.expectEqual(@as(u8, 2), nearestCodecForBpwX100(250).code_id);
    try std.testing.expectEqual(@as(u8, 5), nearestCodecForBpwX100(275).code_id);
    try std.testing.expectEqual(@as(u8, 11), (try nearestCodecForBpw(3.5)).code_id);
    try std.testing.expectEqual(@as(u8, 22), nearestCodecForBpwX100(600).code_id);
    try std.testing.expectEqual(@as(u8, 0), nearestCodecForBpwX100(0).code_id);
    try std.testing.expectError(error.InvalidTargetBpw, nearestCodecForBpw(std.math.inf(f64)));
}

test "profile capability matrix and version aliases" {
    try std.testing.expectEqualStrings("6.0", PROFILE_V6_0.canonicalVersion());
    try std.testing.expectEqualStrings("6.1", PROFILE_V6_1.canonicalVersion());
    try std.testing.expectEqualStrings("6.2", PROFILE_V6_2.canonicalVersion());

    try std.testing.expect(!PROFILE_V6_0.blk_scale);
    try std.testing.expect(!PROFILE_V6_0.slim_container);
    try std.testing.expect(!PROFILE_V6_0.per_strip_alloc);
    try std.testing.expect(PROFILE_V6_0.isReadOnly());
    try std.testing.expect(!PROFILE_V6_0.canWrite());

    try std.testing.expect(PROFILE_V6_1.blk_scale);
    try std.testing.expect(!PROFILE_V6_1.slim_container);
    try std.testing.expect(!PROFILE_V6_1.per_strip_alloc);
    try std.testing.expect(PROFILE_V6_1.isReadOnly());
    try std.testing.expect(!PROFILE_V6_1.canWrite());

    try std.testing.expect(PROFILE_V6_2.blk_scale);
    try std.testing.expect(PROFILE_V6_2.slim_container);
    try std.testing.expect(PROFILE_V6_2.per_strip_alloc);
    try std.testing.expect(!PROFILE_V6_2.isReadOnly());
    try std.testing.expect(PROFILE_V6_2.canWrite());

    for (PROFILES, 0..) |profile, i| {
        try std.testing.expectEqual(@as(usize, 3), PROFILES.len);
        try std.testing.expectEqual(profile, profileForVersion(profile.version));
        try std.testing.expectEqual(profile, try profileForVersionText(profile.canonicalVersion()));
        try std.testing.expectEqual(@as(usize, @intCast(i)), @backingInt(profile.version));
    }

    for ([_][]const u8{ "6", "6.0", "v6", "v6.0", "hi2v6", "hi2v6.0", " V6.0 " }) |text| {
        try std.testing.expectEqual(FormatVersion.v6_0, try parseVersion(text));
    }
    for ([_][]const u8{ "6.1", "v6.1", "hi2v6.1" }) |text| {
        try std.testing.expectEqual(FormatVersion.v6_1, try parseVersion(text));
    }
    // 6.3 aliases canonical 6.2.
    for ([_][]const u8{ "6.2", "v6.2", "hi2v6.2", "6.3", "v6.3", "hi2v6.3" }) |text| {
        try std.testing.expectEqual(FormatVersion.v6_2, try parseVersion(text));
        try std.testing.expectEqual(PROFILE_V6_2, try profileForVersionText(text));
        try std.testing.expectEqual(PROFILE_V6_2, try requireWritableText(text));
    }
    try std.testing.expectEqual(FormatVersion.v6_0, try parseVersionNumber(6.0));
    try std.testing.expectEqual(FormatVersion.v6_1, try parseVersionNumber(6.1));
    try std.testing.expectEqual(FormatVersion.v6_2, try parseVersionNumber(6.2));
    try std.testing.expectEqual(FormatVersion.v6_2, try parseVersionNumber(6.3));
    try std.testing.expectEqual(FormatVersion.v6_0, try parseVersionInteger(6));
    try std.testing.expectError(error.UnsupportedHi2V6Version, parseVersion(""));
    try std.testing.expectError(error.UnsupportedHi2V6Version, parseVersion("7.0"));
    try std.testing.expectError(error.UnsupportedHi2V6Version, parseVersion("6.4"));
    try std.testing.expectError(error.UnsupportedHi2V6Version, parseVersionNumber(6.4));
    try std.testing.expectError(error.UnsupportedHi2V6Version, parseVersionInteger(7));
    try std.testing.expectError(error.UnsupportedHi2V6Version, parseVersionNumber(std.math.nan(f64)));
}

test "legacy 6.0 and 6.1 writes are rejected" {
    try std.testing.expect(isLegacyReadOnly(.v6_0));
    try std.testing.expect(isLegacyReadOnly(.v6_1));
    try std.testing.expect(!isLegacyReadOnly(.v6_2));
    try std.testing.expect(!canWriteVersion(.v6_0));
    try std.testing.expect(!canWriteVersion(.v6_1));
    try std.testing.expect(canWriteVersion(.v6_2));

    try std.testing.expectError(error.LegacyReadOnly, PROFILE_V6_0.requireWritable());
    try std.testing.expectError(error.LegacyReadOnly, PROFILE_V6_1.requireWritable());
    try std.testing.expectError(error.LegacyReadOnly, requireWritableVersion(.v6_0));
    try std.testing.expectError(error.LegacyReadOnly, requireWritableVersion(.v6_1));
    try std.testing.expectError(error.LegacyReadOnly, requireWritableText("6.0"));
    try std.testing.expectError(error.LegacyReadOnly, requireWritableText("6.1"));
    try PROFILE_V6_2.requireWritable();
    try std.testing.expectEqual(PROFILE_V6_2, try requireWritableVersion(.v6_2));
    try std.testing.expectEqual(PROFILE_V6_2, try requireWritableText("6.2"));
}
