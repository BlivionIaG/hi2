//! ISO-BMFF / QuickTime demuxer (whole file in memory): tracks, codec config and the sample table of each track.
//! Progressive files only (`moov` with sample tables, `moov` before or after `mdat`); fragmented files (`moof`) are
//! rejected with error.Unsupported. Everything is bounds-checked: malformed input returns an error, never crashes.
const std = @import("std");

pub const Kind = enum { video, audio, other };

pub fn fourcc(s: *const [4]u8) u32 {
    return std.mem.readInt(u32, s, .big);
}

pub const Sample = struct {
    offset: u64,
    size: u32,
    /// Decode timestamp in track timescale units.
    dts: u64,
    /// Composition offset (pts - dts), 0 without a `ctts` box.
    cts_offset: i32 = 0,
    sync: bool = true,
};

pub const Track = struct {
    id: u32 = 0,
    kind: Kind = .other,
    /// Sample entry type, e.g. 'avc1', 'mp4a', 'jpeg', 'mjpa', 'sowt', 'twos', 'lpcm'.
    codec: u32 = 0,
    timescale: u32 = 0,
    duration: u64 = 0,
    width: u32 = 0,
    height: u32 = 0,
    sample_rate: u32 = 0,
    channels: u32 = 0,
    bits: u32 = 0,
    /// `avcC` payload (video) or the AudioSpecificConfig out of `esds` (audio).
    extradata: []const u8 = &.{},
    /// Audio sample entry flags for raw PCM ('twos' big-endian signed, 'sowt' little-endian signed, 'lpcm' flags below).
    pcm_big_endian: bool = false,
    pcm_float: bool = false,
    samples: []Sample = &.{},

    pub fn is(self: *const Track, tag: *const [4]u8) bool {
        return self.codec == fourcc(tag);
    }

    /// Average frames per second of a video track.
    pub fn fps(self: *const Track) f64 {
        if (self.samples.len == 0 or self.timescale == 0 or self.duration == 0) return 0;
        return @as(f64, @floatFromInt(self.samples.len)) * @as(f64, @floatFromInt(self.timescale)) / @as(f64, @floatFromInt(self.duration));
    }

    pub fn seconds(self: *const Track) f64 {
        if (self.timescale == 0) return 0;
        return @as(f64, @floatFromInt(self.duration)) / @as(f64, @floatFromInt(self.timescale));
    }
};

pub const Movie = struct {
    allocator: std.mem.Allocator,
    data: []const u8,
    tracks: []Track,

    pub fn deinit(self: *Movie) void {
        for (self.tracks) |*t| {
            self.allocator.free(t.samples);
        }
        self.allocator.free(self.tracks);
    }

    pub fn firstOf(self: *const Movie, kind: Kind) ?*const Track {
        for (self.tracks) |*t| if (t.kind == kind and t.samples.len > 0) return t;
        return null;
    }

    pub fn sampleBytes(self: *const Movie, s: Sample) ![]const u8 {
        const end = std.math.add(u64, s.offset, s.size) catch return error.InvalidMp4;
        if (end > self.data.len) return error.InvalidMp4;
        return self.data[@intCast(s.offset)..@intCast(end)];
    }
};

pub fn looksLikeMp4(data: []const u8) bool {
    if (data.len < 12) return false;
    const t = data[4..8];
    return std.mem.eql(u8, t, "ftyp") or std.mem.eql(u8, t, "moov") or std.mem.eql(u8, t, "mdat") or std.mem.eql(u8, t, "free") or std.mem.eql(u8, t, "wide");
}

const Box = struct { tag: u32, body: []const u8 };

const BoxIter = struct {
    data: []const u8,
    pos: usize = 0,

    fn next(self: *BoxIter) !?Box {
        if (self.pos >= self.data.len) return null;
        if (self.data.len - self.pos < 8) return error.InvalidMp4;
        var size: u64 = std.mem.readInt(u32, self.data[self.pos..][0..4], .big);
        const tag = std.mem.readInt(u32, self.data[self.pos + 4 ..][0..4], .big);
        var hdr: usize = 8;
        if (size == 1) {
            if (self.data.len - self.pos < 16) return error.InvalidMp4;
            size = std.mem.readInt(u64, self.data[self.pos + 8 ..][0..8], .big);
            hdr = 16;
        } else if (size == 0) {
            size = self.data.len - self.pos;
        }
        if (size < hdr or size > self.data.len - self.pos) return error.InvalidMp4;
        const body = self.data[self.pos + hdr .. self.pos + @as(usize, @intCast(size))];
        self.pos += @intCast(size);
        return .{ .tag = tag, .body = body };
    }
};

fn rd32(b: []const u8, off: usize) !u32 {
    if (off + 4 > b.len) return error.InvalidMp4;
    return std.mem.readInt(u32, b[off..][0..4], .big);
}
fn rd16(b: []const u8, off: usize) !u16 {
    if (off + 2 > b.len) return error.InvalidMp4;
    return std.mem.readInt(u16, b[off..][0..2], .big);
}
fn rd64(b: []const u8, off: usize) !u64 {
    if (off + 8 > b.len) return error.InvalidMp4;
    return std.mem.readInt(u64, b[off..][0..8], .big);
}

const max_samples: u64 = 4_000_000;

pub fn parse(allocator: std.mem.Allocator, data: []const u8) !Movie {
    var tracks = std.ArrayList(Track).empty;
    errdefer {
        for (tracks.items) |*t| allocator.free(t.samples);
        tracks.deinit(allocator);
    }
    var found_moov = false;
    var top = BoxIter{ .data = data };
    while (try top.next()) |b| {
        if (b.tag == fourcc("moof")) return error.Unsupported;
        if (b.tag != fourcc("moov")) continue;
        found_moov = true;
        var it = BoxIter{ .data = b.body };
        while (try it.next()) |c| {
            if (c.tag == fourcc("mvex")) return error.Unsupported; // fragmented
            if (c.tag != fourcc("trak")) continue;
            if (try parseTrak(allocator, c.body)) |t| {
                var tt = t;
                tracks.append(allocator, tt) catch |e| {
                    allocator.free(tt.samples);
                    tt.samples = &.{};
                    return e;
                };
            }
        }
    }
    if (!found_moov) return error.InvalidMp4;
    return .{ .allocator = allocator, .data = data, .tracks = try tracks.toOwnedSlice(allocator) };
}

fn parseTrak(allocator: std.mem.Allocator, body: []const u8) !?Track {
    var t = Track{};
    var stbl: ?[]const u8 = null;
    var it = BoxIter{ .data = body };
    while (try it.next()) |b| {
        switch (b.tag) {
            fourcc("tkhd") => {
                if (b.body.len < 4) return error.InvalidMp4;
                const ver = b.body[0];
                t.id = try rd32(b.body, if (ver == 1) 20 else 12);
            },
            fourcc("mdia") => {
                var mi = BoxIter{ .data = b.body };
                while (try mi.next()) |m| {
                    switch (m.tag) {
                        fourcc("mdhd") => {
                            if (m.body.len < 4) return error.InvalidMp4;
                            if (m.body[0] == 1) {
                                t.timescale = try rd32(m.body, 20);
                                t.duration = try rd64(m.body, 24);
                            } else {
                                t.timescale = try rd32(m.body, 12);
                                t.duration = try rd32(m.body, 16);
                            }
                        },
                        fourcc("hdlr") => {
                            const h = try rd32(m.body, 8);
                            t.kind = if (h == fourcc("vide")) .video else if (h == fourcc("soun")) .audio else .other;
                        },
                        fourcc("minf") => {
                            var fi = BoxIter{ .data = m.body };
                            while (try fi.next()) |f| if (f.tag == fourcc("stbl")) {
                                stbl = f.body;
                            };
                        },
                        else => {},
                    }
                }
            },
            else => {},
        }
    }
    if (t.kind == .other or stbl == null) return null;
    try parseStbl(allocator, &t, stbl.?);
    return t;
}

fn parseStbl(allocator: std.mem.Allocator, t: *Track, stbl: []const u8) !void {
    var stsd: ?[]const u8 = null;
    var stts: ?[]const u8 = null;
    var ctts: ?[]const u8 = null;
    var stsc: ?[]const u8 = null;
    var stsz: ?[]const u8 = null;
    var stco: ?[]const u8 = null;
    var co64: ?[]const u8 = null;
    var stss: ?[]const u8 = null;
    var it = BoxIter{ .data = stbl };
    while (try it.next()) |b| switch (b.tag) {
        fourcc("stsd") => stsd = b.body,
        fourcc("stts") => stts = b.body,
        fourcc("ctts") => ctts = b.body,
        fourcc("stsc") => stsc = b.body,
        fourcc("stsz") => stsz = b.body,
        fourcc("stco") => stco = b.body,
        fourcc("co64") => co64 = b.body,
        fourcc("stss") => stss = b.body,
        else => {},
    };
    if (stsd == null or stts == null or stsc == null or stsz == null or (stco == null and co64 == null)) return error.InvalidMp4;
    try parseStsd(t, stsd.?);

    // sample sizes
    const sz = stsz.?;
    const uniform = try rd32(sz, 4);
    const count: u64 = try rd32(sz, 8);
    if (count > max_samples) return error.Unsupported;
    const n: usize = @intCast(count);
    const samples = try allocator.alloc(Sample, n);
    errdefer allocator.free(samples);
    for (samples, 0..) |*s, i| {
        s.* = .{ .offset = 0, .size = if (uniform != 0) uniform else try rd32(sz, 12 + 4 * i), .dts = 0 };
    }

    // chunk offsets -> sample offsets through stsc
    const co = stco orelse co64.?;
    const n_chunks: usize = @intCast(try rd32(co, 4));
    const sc = stsc.?;
    const n_sc: usize = @intCast(try rd32(sc, 4));
    var si: usize = 0;
    var e: usize = 0;
    while (e < n_sc and si < n) : (e += 1) {
        const first_chunk: usize = @intCast(try rd32(sc, 8 + 12 * e));
        const per: usize = @intCast(try rd32(sc, 12 + 12 * e));
        const next_first: usize = if (e + 1 < n_sc) @intCast(try rd32(sc, 8 + 12 * (e + 1))) else n_chunks + 1;
        if (first_chunk == 0 or next_first < first_chunk or per == 0) return error.InvalidMp4;
        var ch = first_chunk;
        while (ch < next_first and si < n) : (ch += 1) {
            if (ch > n_chunks) return error.InvalidMp4;
            var off: u64 = if (stco != null) try rd32(co, 8 + 4 * (ch - 1)) else try rd64(co, 8 + 8 * (ch - 1));
            var k: usize = 0;
            while (k < per and si < n) : (k += 1) {
                samples[si].offset = off;
                off += samples[si].size;
                si += 1;
            }
        }
    }
    if (si != n) return error.InvalidMp4;

    // decode timestamps
    const ts = stts.?;
    const n_ts: usize = @intCast(try rd32(ts, 4));
    var idx: usize = 0;
    var dts: u64 = 0;
    var r: usize = 0;
    while (r < n_ts and idx < n) : (r += 1) {
        const cnt: usize = @intCast(try rd32(ts, 8 + 8 * r));
        const delta = try rd32(ts, 12 + 8 * r);
        var k: usize = 0;
        while (k < cnt and idx < n) : (k += 1) {
            samples[idx].dts = dts;
            dts += delta;
            idx += 1;
        }
    }
    if (t.duration == 0) t.duration = dts;

    if (ctts) |c| {
        const n_c: usize = @intCast(try rd32(c, 4));
        var ci: usize = 0;
        var q: usize = 0;
        while (q < n_c and ci < n) : (q += 1) {
            const cnt: usize = @intCast(try rd32(c, 8 + 8 * q));
            const off: i32 = @bitCast(try rd32(c, 12 + 8 * q));
            var k: usize = 0;
            while (k < cnt and ci < n) : (k += 1) {
                samples[ci].cts_offset = off;
                ci += 1;
            }
        }
    }
    if (stss) |s| {
        for (samples) |*x| x.sync = false;
        const n_s: usize = @intCast(try rd32(s, 4));
        var q: usize = 0;
        while (q < n_s) : (q += 1) {
            const sn: usize = @intCast(try rd32(s, 8 + 4 * q));
            if (sn >= 1 and sn <= n) samples[sn - 1].sync = true;
        }
    }
    t.samples = samples;
}

fn parseStsd(t: *Track, stsd: []const u8) !void {
    if ((try rd32(stsd, 4)) < 1) return error.InvalidMp4;
    var it = BoxIter{ .data = stsd[8..] };
    const e = (try it.next()) orelse return error.InvalidMp4;
    t.codec = e.tag;
    const b = e.body; // 6 reserved, u16 data_ref, then format specific
    if (t.kind == .video) {
        t.width = try rd16(b, 24);
        t.height = try rd16(b, 26);
        if (b.len < 78) return error.InvalidMp4;
        var ci = BoxIter{ .data = b[78..] };
        while (try ci.next()) |c| if (c.tag == fourcc("avcC")) {
            t.extradata = c.body;
        };
    } else if (t.kind == .audio) {
        const version = try rd16(b, 8);
        t.channels = try rd16(b, 16);
        t.bits = try rd16(b, 18);
        t.sample_rate = (try rd32(b, 24)) >> 16;
        var skip: usize = 28;
        if (version == 1) skip += 16 else if (version == 2) {
            skip += 36;
            t.sample_rate = @intFromFloat(@as(f64, @bitCast(try rd64(b, 32))));
            t.channels = try rd32(b, 40);
            t.bits = try rd32(b, 48);
            const flags = try rd32(b, 52);
            t.pcm_float = flags & 1 != 0;
            t.pcm_big_endian = flags & 2 != 0;
        }
        if (t.codec == fourcc("twos")) t.pcm_big_endian = true;
        if (b.len < skip) return error.InvalidMp4;
        try findEsds(t, b[skip..], 0);
    }
}

/// `esds` sits directly in the sample entry (MP4) or inside a `wave` box (QuickTime).
fn findEsds(t: *Track, data: []const u8, depth: u32) !void {
    var ci = BoxIter{ .data = data };
    while (ci.next() catch null) |c| {
        if (c.tag == fourcc("esds")) {
            t.extradata = try ascFromEsds(c.body);
        } else if (c.tag == fourcc("wave") and depth < 2) {
            try findEsds(t, c.body, depth + 1);
        }
    }
}

/// AudioSpecificConfig bytes inside an `esds` box (descriptor 0x05 within 0x04 within 0x03).
fn ascFromEsds(body: []const u8) ![]const u8 {
    var p: usize = 4; // version + flags
    while (p < body.len) {
        const tag = body[p];
        p += 1;
        var len: usize = 0;
        var k: usize = 0;
        while (k < 4) : (k += 1) {
            if (p >= body.len) return error.InvalidMp4;
            const c = body[p];
            p += 1;
            len = (len << 7) | (c & 0x7f);
            if (c & 0x80 == 0) break;
        }
        if (tag == 0x03) {
            p += 3; // ES_ID + flags (no dependsOn/URL/OCR handled: flags checked below)
            if (p - 1 < body.len and body[p - 1] & 0x80 != 0) p += 2;
        } else if (tag == 0x04) {
            p += 13;
        } else if (tag == 0x05) {
            if (p + len > body.len) return error.InvalidMp4;
            return body[p .. p + len];
        } else {
            p += len;
        }
    }
    return error.InvalidMp4;
}

/// Frames of every video sample (decode order) - helper for callers that sample by index.
pub fn videoFrameCount(m: *const Movie) usize {
    return if (m.firstOf(.video)) |t| t.samples.len else 0;
}

test "reject garbage and truncation without crashing" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidMp4, parse(a, "\x00\x00\x00\x10moovxxxxxxxxxxxx"));
    try std.testing.expectError(error.InvalidMp4, parse(a, "\x00\x00"));
    var buf: [64]u8 = undefined;
    @memset(&buf, 0xff);
    try std.testing.expect(parse(a, &buf) == error.InvalidMp4 or parse(a, &buf) == error.Unsupported);
}

test "h264+aac mp4 (faststart)" {
    const a = std.testing.allocator;
    const data = @embedFile("testdata/mp4_h264_aac.mp4");
    try std.testing.expect(looksLikeMp4(data));
    var m = try parse(a, data);
    defer m.deinit();
    const v = m.firstOf(.video).?;
    try std.testing.expect(v.is("avc1"));
    try std.testing.expectEqual(@as(u32, 160), v.width);
    try std.testing.expectEqual(@as(u32, 120), v.height);
    try std.testing.expectEqual(@as(usize, 30), v.samples.len);
    try std.testing.expect(v.samples[0].sync);
    try std.testing.expect(@abs(v.fps() - 10.0) < 0.2);
    try std.testing.expect(v.extradata.len > 8 and v.extradata[0] == 1);
    // first sample is length-prefixed NAL units that stay inside the file
    const s0 = try m.sampleBytes(v.samples[0]);
    try std.testing.expectEqual(@as(usize, std.mem.readInt(u32, s0[0..4], .big) + 4) <= s0.len, true);
    const au = m.firstOf(.audio).?;
    try std.testing.expect(au.is("mp4a"));
    try std.testing.expectEqual(@as(u32, 16000), au.sample_rate);
    try std.testing.expectEqual(@as(u32, 1), au.channels);
    try std.testing.expect(au.extradata.len >= 2);
    try std.testing.expectEqual(@as(u8, 0x14), au.extradata[0]); // AAC-LC, 16 kHz
    try std.testing.expect(au.samples.len >= 45);
    for (au.samples) |s| _ = try m.sampleBytes(s);
}

test "mjpeg + pcm mov" {
    const a = std.testing.allocator;
    var m = try parse(a, @embedFile("testdata/mp4_mjpeg_pcm.mov"));
    defer m.deinit();
    const v = m.firstOf(.video).?;
    try std.testing.expectEqual(@as(usize, 20), v.samples.len);
    const f0 = try m.sampleBytes(v.samples[0]);
    try std.testing.expect(f0[0] == 0xff and f0[1] == 0xd8);
    const au = m.firstOf(.audio).?;
    try std.testing.expect(au.is("sowt"));
    try std.testing.expectEqual(@as(u32, 16000), au.sample_rate);
    var bytes: usize = 0;
    for (au.samples) |s| bytes += s.size;
    try std.testing.expectEqual(@as(usize, 2 * 16000 * 2), bytes);
}

test "fragmented mp4 is rejected" {
    try std.testing.expectError(error.Unsupported, parse(std.testing.allocator, @embedFile("testdata/mp4_frag.mp4")));
}
