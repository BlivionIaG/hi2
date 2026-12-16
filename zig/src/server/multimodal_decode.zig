const std = @import("std");
const abi = @import("abi");
const vcn = @import("../hal/vcn.zig");

pub const DecodedImage = struct {
    allocator: std.mem.Allocator,
    width: u32,
    height: u32,
    rgb: []u8, // [height * width * 3], empty when `jpeg_bytes != null` (decoded on VCN hardware)
    jpeg_bytes: ?[]u8 = null,
    /// Audio clip (16 kHz mono f32) instead of an image; `width`/`height` are 0. Items keep the order of their
    /// `<|content_image|>` / `<|content_audio|>` markers in the prompt.
    audio_f32: ?[]f32 = null,
    /// Video frame group: the frame after this one (temporal slot 1). Owned.
    second: ?*DecodedImage = null,
    /// Frame of a video clip (before grouping): clip id (0 = plain image) and the clip's source fps (0 = unknown).
    clip: u32 = 0,
    clip_fps: f32 = 0,
    /// Frame already chosen by the sampler (container path): index in the source clip, -1 = every frame is present.
    src_index: i32 = -1,
    /// Soundtrack segment of a video (bare audio tokens between frame groups): token count of this segment, its token
    /// offset inside the whole soundtrack encode, and the index (in the request's image list) of the item that owns the
    /// PCM (`audio_f32` is set on the owner only).
    is_seg: bool = false,
    audio_tokens: u32 = 0,
    audio_start: u32 = 0,
    audio_owner: u32 = 0,

    pub fn deinit(self: *DecodedImage) void {
        if (self.second) |sec| {
            sec.deinit();
            self.allocator.destroy(sec);
        }
        if (self.rgb.len > 0) self.allocator.free(self.rgb);
        if (self.jpeg_bytes) |jb| self.allocator.free(jb);
        if (self.audio_f32) |a| self.allocator.free(a);
    }

    pub fn cellCount(self: *const DecodedImage) usize {
        const cell_sz: usize = abi.HIX2_VIT_CELL;
        const rows: usize = (self.height + cell_sz - 1) / cell_sz;
        const cols: usize = (self.width + cell_sz - 1) / cell_sz;
        return rows * cols;
    }
};

pub const PreprocessedVision = struct {
    allocator: std.mem.Allocator,
    pixels_f16: []u16, // [total_cells * 40 * 40 * 3]
    grid_thw: [][3]i32, // [n_images][3] = {1, rows, cols}

    pub fn deinit(self: *PreprocessedVision) void {
        self.allocator.free(self.pixels_f16);
        self.allocator.free(self.grid_thw);
    }
};

pub const audio_sample_rate: u32 = 16000;

fn sinc(x: f64) f64 {
    if (@abs(x) < 1e-9) return 1.0;
    return @sin(std.math.pi * x) / (std.math.pi * x);
}

fn fillSincPhaseTaps(dst: []f64, frac: f64, fc: f64, half_w: f64, k_half: i64) void {
    var k: i64 = -k_half;
    var idx: usize = 0;
    while (k <= k_half) : ({
        k += 1;
        idx += 1;
    }) {
        const x = @as(f64, @floatFromInt(k)) - frac;
        if (@abs(x) >= half_w) {
            dst[idx] = 0.0;
        } else {
            const win = 0.5 + 0.5 * @cos(std.math.pi * x / half_w);
            dst[idx] = fc * sinc(x * fc) * win;
        }
    }
}

/// Windowed-sinc resample of mono f32 samples from `rate` to 16 kHz using a precomputed polyphase filter table.
pub fn resampleTo16k(allocator: std.mem.Allocator, in: []const f32, rate: u32) ![]f32 {
    if (rate == audio_sample_rate) return allocator.dupe(f32, in);
    const ratio = @as(f64, @floatFromInt(rate)) / @as(f64, audio_sample_rate);
    const n_out: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(in.len)) / ratio));
    const out = try allocator.alloc(f32, n_out);
    if (n_out == 0 or in.len == 0) {
        @memset(out, 0);
        return out;
    }
    errdefer allocator.free(out);

    const fc: f64 = @min(1.0, 1.0 / ratio); // low-pass at the lower Nyquist
    const half_w: f64 = 16.0 / fc;
    const k_half: i64 = @intFromFloat(@ceil(half_w));
    const n_taps: usize = @intCast(2 * k_half + 1);
    const in_len_i64: i64 = @intCast(in.len);

    const g = std.math.gcd(rate, audio_sample_rate);
    const p_rat: usize = rate / g;
    const q_rat: usize = audio_sample_rate / g;

    if (q_rat <= 512) {
        const table = try allocator.alloc(f64, q_rat * n_taps);
        defer allocator.free(table);
        for (0..q_rat) |ph| {
            const frac = @as(f64, @floatFromInt(ph)) / @as(f64, @floatFromInt(q_rat));
            fillSincPhaseTaps(table[ph * n_taps ..][0..n_taps], frac, fc, half_w, k_half);
        }
        for (out, 0..) |*o, i| {
            const num = i * p_rat;
            const base: i64 = @intCast(num / q_rat);
            const ph = num % q_rat;
            const taps = table[ph * n_taps ..][0..n_taps];
            const j_lo = @max(@as(i64, 0), base - k_half);
            const j_hi = @min(in_len_i64 - 1, base + k_half);
            var acc: f64 = 0;
            var wsum: f64 = 0;
            var j = j_lo;
            while (j <= j_hi) : (j += 1) {
                const w = taps[@intCast(j - base + k_half)];
                acc += w * in[@intCast(j)];
                wsum += w;
            }
            o.* = if (wsum != 0) @floatCast(acc / wsum) else 0;
        }
        return out;
    }

    const n_phases: usize = 1024;
    const table = try allocator.alloc(f64, (n_phases + 1) * n_taps);
    defer allocator.free(table);
    for (0..n_phases + 1) |ph| {
        const frac = @as(f64, @floatFromInt(ph)) / @as(f64, @floatFromInt(n_phases));
        fillSincPhaseTaps(table[ph * n_taps ..][0..n_taps], frac, fc, half_w, k_half);
    }
    const n_phases_f: f64 = @floatFromInt(n_phases);
    for (out, 0..) |*o, i| {
        const pos = @as(f64, @floatFromInt(i)) * ratio;
        const base_f = @floor(pos);
        const base: i64 = @intFromFloat(base_f);
        const frac = pos - base_f;
        const scaled = frac * n_phases_f;
        const ph0: usize = @min(n_phases - 1, @as(usize, @intFromFloat(@floor(scaled))));
        const alpha = scaled - @as(f64, @floatFromInt(ph0));
        const t0 = table[ph0 * n_taps ..][0..n_taps];
        const t1 = table[(ph0 + 1) * n_taps ..][0..n_taps];
        const j_lo = @max(@as(i64, 0), base - k_half);
        const j_hi = @min(in_len_i64 - 1, base + k_half);
        var acc: f64 = 0;
        var wsum: f64 = 0;
        var j = j_lo;
        while (j <= j_hi) : (j += 1) {
            const k_idx: usize = @intCast(j - base + k_half);
            const w = t0[k_idx] + alpha * (t1[k_idx] - t0[k_idx]);
            acc += w * in[@intCast(j)];
            wsum += w;
        }
        o.* = if (wsum != 0) @floatCast(acc / wsum) else 0;
    }
    return out;
}

/// RIFF/WAVE (PCM 8/16/24/32-bit or float32/64, any channel count) -> 16 kHz mono f32 in [-1, 1].
pub fn decodeWav(allocator: std.mem.Allocator, data: []const u8) ![]f32 {
    if (data.len < 44 or !std.mem.eql(u8, data[0..4], "RIFF") or !std.mem.eql(u8, data[8..12], "WAVE")) return error.UnsupportedAudio;
    var pos: usize = 12;
    var tag: u16 = 0;
    var channels: u16 = 0;
    var rate: u32 = 0;
    var bits: u16 = 0;
    var pcm: ?[]const u8 = null;
    while (pos + 8 <= data.len) {
        const id = data[pos..][0..4];
        var sz: usize = std.mem.readInt(u32, data[pos + 4 ..][0..4], .little);
        const body = pos + 8;
        if (body + sz > data.len) sz = data.len - body; // streamed WAVs may carry a bogus data size
        if (std.mem.eql(u8, id, "fmt ") and sz >= 16) {
            tag = std.mem.readInt(u16, data[body..][0..2], .little);
            channels = std.mem.readInt(u16, data[body + 2 ..][0..2], .little);
            rate = std.mem.readInt(u32, data[body + 4 ..][0..4], .little);
            bits = std.mem.readInt(u16, data[body + 14 ..][0..2], .little);
            if (tag == 0xFFFE and sz >= 26) tag = std.mem.readInt(u16, data[body + 24 ..][0..2], .little);
        } else if (std.mem.eql(u8, id, "data")) {
            pcm = data[body .. body + sz];
            break;
        }
        pos = body + sz + (sz & 1);
    }
    const bytes = pcm orelse return error.UnsupportedAudio;
    if (tag != 1 and tag != 3) return error.UnsupportedAudio;
    return pcmToMono16k(allocator, bytes, tag == 3, bits, channels, rate, false);
}

/// Interleaved integer (8 unsigned / 16 / 24 / 32 signed) or float (32/64) PCM -> 16 kHz mono f32 in [-1, 1].
pub fn pcmToMono16k(allocator: std.mem.Allocator, bytes: []const u8, is_float: bool, bits: u32, channels: u32, rate: u32, big_endian: bool) ![]f32 {
    const endian: std.builtin.Endian = if (big_endian) .big else .little;
    if (channels == 0 or rate == 0 or rate > 384000) return error.UnsupportedAudio;
    const bps: usize = bits / 8;
    if (bps == 0 or !((!is_float and (bits == 8 or bits == 16 or bits == 24 or bits == 32)) or (is_float and (bits == 32 or bits == 64)))) return error.UnsupportedAudio;
    const frames = bytes.len / (bps * channels);
    if (frames == 0) return error.UnsupportedAudio;
    const mono = try allocator.alloc(f32, frames);
    defer allocator.free(mono);
    for (0..frames) |f| {
        var acc: f64 = 0;
        for (0..channels) |c| {
            const o = (f * channels + c) * bps;
            const v: f64 = if (!is_float) switch (bits) {
                8 => (@as(f64, @floatFromInt(bytes[o])) - 128.0) / 128.0,
                16 => @as(f64, @floatFromInt(std.mem.readInt(i16, bytes[o..][0..2], endian))) / 32768.0,
                24 => @as(f64, @floatFromInt(std.mem.readInt(i24, bytes[o..][0..3], endian))) / 8388608.0,
                else => @as(f64, @floatFromInt(std.mem.readInt(i32, bytes[o..][0..4], endian))) / 2147483648.0,
            } else if (bits == 32) @as(f64, @as(f32, @bitCast(std.mem.readInt(u32, bytes[o..][0..4], endian)))) else @as(f64, @bitCast(std.mem.readInt(u64, bytes[o..][0..8], endian)));
            acc += v;
        }
        mono[f] = @floatCast(acc / @as(f64, @floatFromInt(channels)));
    }
    return resampleTo16k(allocator, mono, rate);
}

pub fn decodeBase64(allocator: std.mem.Allocator, input: []const u8) ![]u8 {
    if (std.mem.indexOfAny(u8, input, " \t\r\n") == null) {
        const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(input);
        const out = try allocator.alloc(u8, dec_len);
        errdefer allocator.free(out);
        try std.base64.standard.Decoder.decode(out, input);
        return out;
    }
    var clean = std.ArrayList(u8).empty;
    defer clean.deinit(allocator);
    try clean.ensureTotalCapacity(allocator, input.len);
    for (input) |c| {
        if (c == ' ' or c == '\r' or c == '\n' or c == '\t') continue;
        clean.appendAssumeCapacity(c);
    }
    const dec_len = try std.base64.standard.Decoder.calcSizeForSlice(clean.items);
    const out = try allocator.alloc(u8, dec_len);
    errdefer allocator.free(out);
    try std.base64.standard.Decoder.decode(out, clean.items);
    return out;
}

pub fn parseDataUri(allocator: std.mem.Allocator, uri: []const u8) ![]u8 {
    const comma = std.mem.indexOfScalar(u8, uri, ',') orelse return error.InvalidDataUri;
    const header = uri[0..comma];
    if (!std.mem.startsWith(u8, header, "data:")) return error.InvalidDataUri;
    if (std.mem.indexOf(u8, header, ";base64") != null) {
        return try decodeBase64(allocator, uri[comma + 1 ..]);
    }
    return try allocator.dupe(u8, uri[comma + 1 ..]);
}

/// Exact 8x8 checkerboard composite matching `vllm/models/inkling2_loop/amd/processing.py`.
pub fn compositeRgbaCheckerboard(allocator: std.mem.Allocator, rgba: []const u8, width: u32, height: u32) ![]u8 {
    const w: usize = width;
    const h: usize = height;
    if (rgba.len != w * h * 4) return error.InvalidImageDimensions;
    const out = try allocator.alloc(u8, w * h * 3);
    for (0..h) |y| {
        const y_blk = y / 8;
        for (0..w) |x| {
            const bg: u16 = if (((x / 8 + y_blk) & 1) == 0) 204 else 153;
            const si = (y * w + x) * 4;
            const di = (y * w + x) * 3;
            const a: u16 = rgba[si + 3];
            const inv_a: u16 = 255 - a;
            for (0..3) |c| {
                const blended = (@as(u16, rgba[si + c]) * a + bg * inv_a + 127) / 255;
                out[di + c] = @intCast(blended);
            }
        }
    }
    return out;
}

pub fn decodeImageBytes(allocator: std.mem.Allocator, data: []const u8) !DecodedImage {
    return decodeImageBytesOpts(allocator, data, true);
}

pub fn decodeImageBytesOpts(allocator: std.mem.Allocator, data: []const u8, allow_vcn_defer: bool) !DecodedImage {
    if (data.len >= 4 and data[0] == 0xFF and data[1] == 0xD8) {
        const jinfo = try vcn.parseJpegHeader(data);
        if (allow_vcn_defer and (jinfo.is_baseline_yuv420 or jinfo.is_baseline_gray)) {
            return .{
                .allocator = allocator,
                .width = jinfo.width,
                .height = jinfo.height,
                .rgb = &.{},
                .jpeg_bytes = try allocator.dupe(u8, data),
            };
        }
        return try decodeBaselineJpegRgb(allocator, data);
    }
    if (data.len >= 8 and std.mem.eql(u8, data[0..8], "\x89PNG\r\n\x1a\n")) {
        return try decodePng(allocator, data);
    }
    if (data.len >= 2 and data[0] == 'P' and data[1] == '6') {
        return try decodePpm(allocator, data);
    }
    if (data.len >= 54 and data[0] == 'B' and data[1] == 'M') {
        return try decodeBmp(allocator, data);
    }
    return error.UnsupportedImageFormat;
}

const JPEG_ZIGZAG = [64]u8{
    0,  1,  8,  16, 9,  2,  3,  10,
    17, 24, 32, 25, 18, 11, 4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13, 6,  7,  14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

const JpegHuffTable = struct {
    defined: bool = false,
    min_code: [17]i32 = @splat(0),
    max_code: [17]i32 = @splat(-1),
    val_off: [17]usize = @splat(0),
    syms: [256]u8 = @splat(0),
    fast: [256]u16 = @splat(0), // non-zero: (len << 8) | sym for codes <= 8 bits

    fn build(bits: []const u8, syms_in: []const u8) JpegHuffTable {
        var t = JpegHuffTable{ .defined = true };
        @memcpy(t.syms[0..syms_in.len], syms_in);
        var code: i32 = 0;
        var si: usize = 0;
        for (1..17) |l| {
            const cnt: usize = bits[l - 1];
            t.val_off[l] = si;
            if (cnt > 0) {
                t.min_code[l] = code;
                t.max_code[l] = code + @as(i32, @intCast(cnt)) - 1;
                if (l <= 8) {
                    const shift: u3 = @intCast(8 - l);
                    for (0..cnt) |j| {
                        const c = @as(usize, @intCast(code + @as(i32, @intCast(j)))) << shift;
                        const rep = @as(usize, 1) << shift;
                        const packed_v: u16 = (@as(u16, @intCast(l)) << 8) | t.syms[si + j];
                        for (0..rep) |r| t.fast[c + r] = packed_v;
                    }
                }
                si += cnt;
                code += @intCast(cnt);
            } else {
                t.max_code[l] = -1;
            }
            code <<= 1;
        }
        return t;
    }
};

const JpegBitReader = struct {
    data: []const u8,
    pos: usize,
    buf: u32 = 0,
    bits: u5 = 0,
    hit_marker: u8 = 0,

    fn fill(self: *JpegBitReader, need: u5) !void {
        while (self.bits < need) {
            var b: u8 = 0;
            if (self.hit_marker == 0 and self.pos < self.data.len) {
                b = self.data[self.pos];
                self.pos += 1;
                if (b == 0xFF) {
                    while (self.pos < self.data.len and self.data[self.pos] == 0xFF) {
                        self.pos += 1;
                    }
                    if (self.pos < self.data.len) {
                        const nm = self.data[self.pos];
                        self.pos += 1;
                        if (nm != 0x00) {
                            self.hit_marker = nm;
                            b = 0;
                        }
                    } else {
                        self.hit_marker = 0xD9;
                        b = 0;
                    }
                }
            }
            self.buf = (self.buf << 8) | b;
            self.bits += 8;
        }
    }

    fn readBits(self: *JpegBitReader, n: u5) !i32 {
        if (n == 0) return 0;
        if (self.bits < n) try self.fill(n);
        self.bits -= n;
        const mask: u32 = (@as(u32, 1) << n) - 1;
        return @intCast((self.buf >> self.bits) & mask);
    }

    fn receiveExtend(self: *JpegBitReader, s: u5) !i32 {
        if (s == 0) return 0;
        var v = try self.readBits(s);
        const half: i32 = @as(i32, 1) << (@as(u5, s) - 1);
        if (v < half) v -= (@as(i32, 1) << s) - 1;
        return v;
    }

    fn decodeHuff(self: *JpegBitReader, t: *const JpegHuffTable) !u8 {
        if (!t.defined) return error.InvalidJpeg;
        if (self.bits < 8) try self.fill(8);
        const top8: usize = @intCast((self.buf >> (self.bits - 8)) & 0xFF);
        const fv = t.fast[top8];
        if (fv != 0) {
            const len: u5 = @intCast(fv >> 8);
            self.bits -= len;
            return @intCast(fv & 0xFF);
        }
        var code: i32 = 0;
        for (1..17) |l| {
            code = (code << 1) | try self.readBits(1);
            if (code <= t.max_code[l]) {
                const idx = t.val_off[l] + @as(usize, @intCast(code - t.min_code[l]));
                if (idx >= t.syms.len) return error.InvalidJpeg;
                return t.syms[idx];
            }
        }
        return error.InvalidJpeg;
    }

    fn consumeRestart(self: *JpegBitReader) !void {
        self.bits = 0;
        self.buf = 0;
        if (self.hit_marker >= 0xD0 and self.hit_marker <= 0xD7) {
            self.hit_marker = 0;
            return;
        }
        if (self.hit_marker != 0) return error.InvalidJpeg;
        while (self.pos + 1 < self.data.len) {
            if (self.data[self.pos] == 0xFF) {
                const m = self.data[self.pos + 1];
                if (m == 0xFF) {
                    self.pos += 1;
                    continue;
                }
                if (m >= 0xD0 and m <= 0xD7) {
                    self.pos += 2;
                    return;
                }
                break;
            }
            self.pos += 1;
        }
    }
};

fn idct1d(
    s0: f32,
    s1: f32,
    s2: f32,
    s3: f32,
    s4: f32,
    s5: f32,
    s6: f32,
    s7: f32,
    out: *[8]f32,
) void {
    const c_tab = [8][8]f32{
        .{ 0.35355338, 0.49039264, 0.46193977, 0.41573481, 0.35355338, 0.27778512, 0.19134172, 0.09754516 },
        .{ 0.35355338, 0.41573481, 0.19134172, -0.09754516, -0.35355338, -0.49039264, -0.46193977, -0.27778512 },
        .{ 0.35355338, 0.27778512, -0.19134172, -0.49039264, -0.35355338, 0.09754516, 0.46193977, 0.41573481 },
        .{ 0.35355338, 0.09754516, -0.46193977, -0.27778512, 0.35355338, 0.41573481, -0.19134172, -0.49039264 },
        .{ 0.35355338, -0.09754516, -0.46193977, 0.27778512, 0.35355338, -0.41573481, -0.19134172, 0.49039264 },
        .{ 0.35355338, -0.27778512, -0.19134172, 0.49039264, -0.35355338, -0.09754516, 0.46193977, -0.41573481 },
        .{ 0.35355338, -0.41573481, 0.19134172, 0.09754516, -0.35355338, 0.49039264, -0.46193977, 0.27778512 },
        .{ 0.35355338, -0.49039264, 0.46193977, -0.41573481, 0.35355338, -0.27778512, 0.19134172, -0.09754516 },
    };
    for (0..8) |x| {
        const r = c_tab[x];
        out[x] = s0 * r[0] + s1 * r[1] + s2 * r[2] + s3 * r[3] +
            s4 * r[4] + s5 * r[5] + s6 * r[6] + s7 * r[7];
    }
}

fn clampByte(v: f32) u8 {
    return @intFromFloat(@round(std.math.clamp(v, 0.0, 255.0)));
}

/// Pure-Zig baseline SOF0 8-bit JPEG decoder (YCbCr 4:2:0 / 4:2:2 / 4:4:4 / 4:4:0 and grayscale).
/// Used as CPU fallback when hardware VCN is unavailable (`--vcn off` / `--backend hip`) or for 4:4:4 / 4:2:2.
pub fn decodeBaselineJpegRgb(allocator: std.mem.Allocator, data: []const u8) !DecodedImage {
    if (data.len < 4 or data[0] != 0xFF or data[1] != 0xD8) return error.InvalidJpeg;

    var qts: [4][64]f32 = @splat(@splat(1.0));
    var qt_defined: [4]bool = @splat(false);
    var dc_huff: [4]JpegHuffTable = @splat(.{});
    var ac_huff: [4]JpegHuffTable = @splat(.{});

    var width: u32 = 0;
    var height: u32 = 0;
    var nf: usize = 0;
    var comp_id: [3]u8 = @splat(0);
    var h_samp: [3]u32 = @splat(1);
    var v_samp: [3]u32 = @splat(1);
    var qt_sel: [3]usize = @splat(0);
    var max_h: u32 = 1;
    var max_v: u32 = 1;
    var restart_interval: u32 = 0;

    var i: usize = 2;
    while (i < data.len) {
        if (data[i] != 0xFF) {
            i += 1;
            continue;
        }
        while (i < data.len and data[i] == 0xFF) i += 1;
        if (i >= data.len) return error.TruncatedImage;
        const marker = data[i];
        i += 1;
        if (marker == 0x00 or marker == 0x01 or marker == 0xD8 or (marker >= 0xD0 and marker <= 0xD7)) continue;
        if (marker == 0xD9) break;
        if (i + 2 > data.len) return error.TruncatedImage;
        const seg_len: usize = (@as(usize, data[i]) << 8) | @as(usize, data[i + 1]);
        if (seg_len < 2 or i + seg_len > data.len) return error.TruncatedImage;
        const seg = data[i + 2 .. i + seg_len];
        i += seg_len;

        switch (marker) {
            0xDB => { // DQT
                var sp: usize = 0;
                while (sp < seg.len) {
                    const pq_tq = seg[sp];
                    sp += 1;
                    const pq = pq_tq >> 4;
                    const tq = pq_tq & 0x0F;
                    if (tq >= 4 or pq > 1) return error.UnsupportedJpeg;
                    const elem_sz: usize = if (pq == 0) 1 else 2;
                    if (sp + 64 * elem_sz > seg.len) return error.InvalidJpeg;
                    for (0..64) |k| {
                        const qv: f32 = if (pq == 0)
                            @floatFromInt(seg[sp + k])
                        else
                            @floatFromInt((@as(u16, seg[sp + k * 2]) << 8) | seg[sp + k * 2 + 1]);
                        qts[tq][JPEG_ZIGZAG[k]] = qv;
                    }
                    qt_defined[tq] = true;
                    sp += 64 * elem_sz;
                }
            },
            0xC4 => { // DHT
                var sp: usize = 0;
                while (sp < seg.len) {
                    if (sp + 17 > seg.len) return error.InvalidJpeg;
                    const tc_th = seg[sp];
                    const tc = tc_th >> 4;
                    const th = tc_th & 0x0F;
                    if (tc > 1 or th >= 4) return error.InvalidJpeg;
                    const bits = seg[sp + 1 .. sp + 17];
                    var total_syms: usize = 0;
                    for (bits) |b| total_syms += b;
                    sp += 17;
                    if (total_syms > 256 or sp + total_syms > seg.len) return error.InvalidJpeg;
                    const tbl = JpegHuffTable.build(bits, seg[sp .. sp + total_syms]);
                    if (tc == 0) dc_huff[th] = tbl else ac_huff[th] = tbl;
                    sp += total_syms;
                }
            },
            0xDD => { // DRI
                if (seg.len != 2) return error.InvalidJpeg;
                restart_interval = (@as(u32, seg[0]) << 8) | seg[1];
            },
            0xC0 => { // SOF0
                if (seg.len < 6) return error.InvalidJpeg;
                const precision = seg[0];
                height = (@as(u32, seg[1]) << 8) | seg[2];
                width = (@as(u32, seg[3]) << 8) | seg[4];
                nf = seg[5];
                if (precision != 8 or (nf != 1 and nf != 3)) return error.UnsupportedJpeg;
                if (width == 0 or height == 0 or width > 16384 or height > 16384) return error.UnsupportedJpeg;
                if (@as(u64, width) * @as(u64, height) > 64 * 1024 * 1024) return error.UnsupportedJpeg;
                if (seg.len < 6 + nf * 3) return error.InvalidJpeg;
                max_h = 1;
                max_v = 1;
                for (0..nf) |c| {
                    comp_id[c] = seg[6 + c * 3];
                    const samp = seg[6 + c * 3 + 1];
                    h_samp[c] = samp >> 4;
                    v_samp[c] = samp & 0x0F;
                    qt_sel[c] = seg[6 + c * 3 + 2];
                    if (h_samp[c] == 0 or h_samp[c] > 4 or v_samp[c] == 0 or v_samp[c] > 4 or qt_sel[c] >= 4) {
                        return error.UnsupportedJpeg;
                    }
                    max_h = @max(max_h, h_samp[c]);
                    max_v = @max(max_v, v_samp[c]);
                }
            },
            0xC1...0xC3, 0xC5...0xC7, 0xC9...0xCB, 0xCD...0xCF => return error.UnsupportedJpeg,
            0xDA => { // SOS
                if (nf == 0 or width == 0 or height == 0) return error.InvalidJpeg;
                if (seg.len < 1) return error.InvalidJpeg;
                const ns: usize = seg[0];
                if (ns != nf or seg.len < 4 + ns * 2) return error.UnsupportedJpeg;
                var scan_comp: [3]usize = @splat(0);
                var td_sel: [3]usize = @splat(0);
                var ta_sel: [3]usize = @splat(0);
                for (0..ns) |s| {
                    const cs = seg[1 + s * 2];
                    const td_ta = seg[2 + s * 2];
                    var found = false;
                    for (0..nf) |c| {
                        if (comp_id[c] == cs) {
                            scan_comp[s] = c;
                            found = true;
                            break;
                        }
                    }
                    if (!found) return error.InvalidJpeg;
                    td_sel[s] = td_ta >> 4;
                    ta_sel[s] = td_ta & 0x0F;
                    if (td_sel[s] >= 4 or ta_sel[s] >= 4) return error.InvalidJpeg;
                }
                for (0..nf) |c| {
                    if (!qt_defined[qt_sel[c]]) return error.InvalidJpeg;
                }

                const mcu_w: usize = max_h * 8;
                const mcu_h: usize = max_v * 8;
                const mcu_cols: usize = (width + mcu_w - 1) / mcu_w;
                const mcu_rows: usize = (height + mcu_h - 1) / mcu_h;

                var planes: [3][]u8 = @splat(&.{});
                var plane_w: [3]usize = @splat(0);
                var plane_h: [3]usize = @splat(0);
                defer for (planes) |pl| if (pl.len > 0) allocator.free(pl);
                for (0..nf) |c| {
                    plane_w[c] = mcu_cols * h_samp[c] * 8;
                    plane_h[c] = mcu_rows * v_samp[c] * 8;
                    planes[c] = try allocator.alloc(u8, plane_w[c] * plane_h[c]);
                }

                var br = JpegBitReader{ .data = data, .pos = i };
                var dc_pred: [3]i32 = @splat(0);
                var coeff: [64]f32 = undefined;
                var tmp: [64]f32 = undefined;
                var mcu_idx: u32 = 0;

                for (0..mcu_rows) |mr| {
                    for (0..mcu_cols) |mc| {
                        if (restart_interval > 0 and mcu_idx > 0 and (mcu_idx % restart_interval) == 0) {
                            try br.consumeRestart();
                            dc_pred = @splat(0);
                        }
                        for (0..ns) |s| {
                            const c = scan_comp[s];
                            const qt = &qts[qt_sel[c]];
                            const dc_t = &dc_huff[td_sel[s]];
                            const ac_t = &ac_huff[ta_sel[s]];
                            for (0..v_samp[c]) |bv| {
                                for (0..h_samp[c]) |bh| {
                                    @memset(&coeff, 0.0);
                                    const s_cat = try br.decodeHuff(dc_t);
                                    if (s_cat > 11) return error.InvalidJpeg;
                                    dc_pred[c] += try br.receiveExtend(@intCast(s_cat));
                                    coeff[0] = @as(f32, @floatFromInt(dc_pred[c])) * qt[0];

                                    var k: usize = 1;
                                    while (k < 64) {
                                        const rs = try br.decodeHuff(ac_t);
                                        if (rs == 0) break;
                                        const run: usize = rs >> 4;
                                        const sz: u5 = @intCast(rs & 0x0F);
                                        if (sz == 0) {
                                            if (run == 15) {
                                                k += 16;
                                                continue;
                                            }
                                            break;
                                        }
                                        if (sz > 10) return error.InvalidJpeg;
                                        k += run;
                                        if (k >= 64) return error.InvalidJpeg;
                                        const zz = JPEG_ZIGZAG[k];
                                        coeff[zz] = @as(f32, @floatFromInt(try br.receiveExtend(sz))) * qt[zz];
                                        k += 1;
                                    }

                                    for (0..8) |r| {
                                        var row_out: [8]f32 = undefined;
                                        const ro = r * 8;
                                        idct1d(
                                            coeff[ro],
                                            coeff[ro + 1],
                                            coeff[ro + 2],
                                            coeff[ro + 3],
                                            coeff[ro + 4],
                                            coeff[ro + 5],
                                            coeff[ro + 6],
                                            coeff[ro + 7],
                                            &row_out,
                                        );
                                        @memcpy(tmp[ro .. ro + 8], &row_out);
                                    }
                                    const px_base = mc * h_samp[c] * 8 + bh * 8;
                                    const py_base = mr * v_samp[c] * 8 + bv * 8;
                                    for (0..8) |col| {
                                        var col_out: [8]f32 = undefined;
                                        idct1d(
                                            tmp[col],
                                            tmp[8 + col],
                                            tmp[16 + col],
                                            tmp[24 + col],
                                            tmp[32 + col],
                                            tmp[40 + col],
                                            tmp[48 + col],
                                            tmp[56 + col],
                                            &col_out,
                                        );
                                        for (0..8) |r| {
                                            planes[c][(py_base + r) * plane_w[c] + (px_base + col)] = clampByte(col_out[r] + 128.0);
                                        }
                                    }
                                }
                            }
                        }
                        mcu_idx += 1;
                    }
                }

                const rgb = try allocator.alloc(u8, @as(usize, width) * @as(usize, height) * 3);
                errdefer allocator.free(rgb);
                if (nf == 1) {
                    for (0..height) |y| {
                        const row_src = planes[0][y * plane_w[0] ..];
                        for (0..width) |x| {
                            const lum = row_src[x];
                            const dst = (y * width + x) * 3;
                            rgb[dst + 0] = lum;
                            rgb[dst + 1] = lum;
                            rgb[dst + 2] = lum;
                        }
                    }
                } else {
                    for (0..height) |y| {
                        const y0 = (y * v_samp[0]) / max_v;
                        const y1 = (y * v_samp[1]) / max_v;
                        const y2 = (y * v_samp[2]) / max_v;
                        for (0..width) |x| {
                            const x0 = (x * h_samp[0]) / max_h;
                            const x1 = (x * h_samp[1]) / max_h;
                            const x2 = (x * h_samp[2]) / max_h;
                            const yf: f32 = @floatFromInt(planes[0][y0 * plane_w[0] + x0]);
                            const cb: f32 = @as(f32, @floatFromInt(planes[1][y1 * plane_w[1] + x1])) - 128.0;
                            const cr: f32 = @as(f32, @floatFromInt(planes[2][y2 * plane_w[2] + x2])) - 128.0;
                            const dst = (y * width + x) * 3;
                            rgb[dst + 0] = clampByte(yf + 1.40200 * cr);
                            rgb[dst + 1] = clampByte(yf - 0.344136 * cb - 0.714136 * cr);
                            rgb[dst + 2] = clampByte(yf + 1.77200 * cb);
                        }
                    }
                }
                return .{
                    .allocator = allocator,
                    .width = width,
                    .height = height,
                    .rgb = rgb,
                    .jpeg_bytes = null,
                };
            },
            else => {},
        }
    }
    return error.InvalidJpeg;
}

fn decodePpm(allocator: std.mem.Allocator, data: []const u8) !DecodedImage {
    var pos: usize = 2;
    const w = try nextPpmInt(data, &pos);
    const h = try nextPpmInt(data, &pos);
    const maxv = try nextPpmInt(data, &pos);
    if (maxv != 255 or w == 0 or h == 0) return error.UnsupportedPpm;
    if (pos >= data.len) return error.TruncatedImage;
    pos += 1; // single whitespace separator after maxval
    const need = @as(usize, w) * @as(usize, h) * 3;
    if (pos + need > data.len) return error.TruncatedImage;
    return .{
        .allocator = allocator,
        .width = w,
        .height = h,
        .rgb = try allocator.dupe(u8, data[pos..][0..need]),
    };
}

fn nextPpmInt(data: []const u8, pos: *usize) !u32 {
    while (pos.* < data.len) {
        const c = data[pos.*];
        if (c == '#') {
            while (pos.* < data.len and data[pos.*] != '\n') pos.* += 1;
        } else if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            pos.* += 1;
        } else break;
    }
    const s = pos.*;
    while (pos.* < data.len and data[pos.*] >= '0' and data[pos.*] <= '9') pos.* += 1;
    if (pos.* == s) return error.InvalidPpmHeader;
    return try std.fmt.parseInt(u32, data[s..pos.*], 10);
}

fn decodeBmp(allocator: std.mem.Allocator, data: []const u8) !DecodedImage {
    const pixel_off = std.mem.readInt(u32, data[10..14], .little);
    const hdr_size = std.mem.readInt(u32, data[14..18], .little);
    if (hdr_size < 40 or pixel_off > data.len) return error.InvalidBmp;
    const w_i = std.mem.readInt(i32, data[18..22], .little);
    const h_i = std.mem.readInt(i32, data[22..26], .little);
    const bpp = std.mem.readInt(u16, data[28..30], .little);
    const comp = std.mem.readInt(u32, data[30..34], .little);
    if (w_i <= 0 or h_i == 0 or comp != 0 or (bpp != 24 and bpp != 32)) return error.UnsupportedBmp;
    const w: usize = @intCast(w_i);
    const top_down = h_i < 0;
    const h: usize = @intCast(if (top_down) -h_i else h_i);
    const row_bytes_raw = w * (bpp / 8);
    const row_stride = (row_bytes_raw + 3) & ~@as(usize, 3);
    if (@as(usize, pixel_off) + row_stride * h > data.len) return error.TruncatedImage;

    if (bpp == 24) {
        const rgb = try allocator.alloc(u8, w * h * 3);
        for (0..h) |y| {
            const sy = if (top_down) y else (h - 1 - y);
            const src_row = data[pixel_off + sy * row_stride ..][0..row_stride];
            for (0..w) |x| {
                const di = (y * w + x) * 3;
                rgb[di + 0] = src_row[x * 3 + 2];
                rgb[di + 1] = src_row[x * 3 + 1];
                rgb[di + 2] = src_row[x * 3 + 0];
            }
        }
        return .{ .allocator = allocator, .width = @intCast(w), .height = @intCast(h), .rgb = rgb };
    }

    const rgba = try allocator.alloc(u8, w * h * 4);
    defer allocator.free(rgba);
    for (0..h) |y| {
        const sy = if (top_down) y else (h - 1 - y);
        const src_row = data[pixel_off + sy * row_stride ..][0..row_stride];
        for (0..w) |x| {
            const di = (y * w + x) * 4;
            rgba[di + 0] = src_row[x * 4 + 2];
            rgba[di + 1] = src_row[x * 4 + 1];
            rgba[di + 2] = src_row[x * 4 + 0];
            rgba[di + 3] = src_row[x * 4 + 3];
        }
    }
    return .{
        .allocator = allocator,
        .width = @intCast(w),
        .height = @intCast(h),
        .rgb = try compositeRgbaCheckerboard(allocator, rgba, @intCast(w), @intCast(h)),
    };
}

fn paethPredictor(a: u8, b: u8, c: u8) u8 {
    const ai: i32 = a;
    const bi: i32 = b;
    const ci: i32 = c;
    const p = ai + bi - ci;
    const pa = @abs(p - ai);
    const pb = @abs(p - bi);
    const pc = @abs(p - ci);
    if (pa <= pb and pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

fn decodePng(allocator: std.mem.Allocator, data: []const u8) !DecodedImage {
    var pos: usize = 8;
    var w: u32 = 0;
    var h: u32 = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var idat = std.ArrayList(u8).empty;
    defer idat.deinit(allocator);
    var palette: [256 * 3]u8 = @splat(0);
    var palette_len: usize = 0;
    var trns: [256]u8 = @splat(255);
    var has_trns = false;

    while (pos + 12 <= data.len) {
        const len = std.mem.readInt(u32, data[pos..][0..4], .big);
        const ctype = data[pos + 4 ..][0..4];
        const body_start = pos + 8;
        if (body_start + len + 4 > data.len) return error.TruncatedImage;
        const body = data[body_start..][0..len];

        if (std.mem.eql(u8, ctype, "IHDR")) {
            if (len < 13) return error.InvalidPng;
            w = std.mem.readInt(u32, body[0..4], .big);
            h = std.mem.readInt(u32, body[4..8], .big);
            bit_depth = body[8];
            color_type = body[9];
            if (body[10] != 0 or body[11] != 0 or body[12] != 0 or bit_depth != 8) return error.UnsupportedPng;
        } else if (std.mem.eql(u8, ctype, "PLTE")) {
            palette_len = @min(body.len, palette.len);
            @memcpy(palette[0..palette_len], body[0..palette_len]);
        } else if (std.mem.eql(u8, ctype, "tRNS")) {
            const n = @min(body.len, trns.len);
            @memcpy(trns[0..n], body[0..n]);
            has_trns = true;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            try idat.appendSlice(allocator, body);
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            break;
        }
        pos = body_start + len + 4;
    }

    if (w == 0 or h == 0 or idat.items.len == 0) return error.InvalidPng;
    const channels: usize = switch (color_type) {
        0, 3 => 1,
        2 => 3,
        4 => 2,
        6 => 4,
        else => return error.UnsupportedPng,
    };

    const win_buf = try allocator.alloc(u8, std.compress.flate.max_window_len);
    defer allocator.free(win_buf);
    var in_r = std.Io.Reader.fixed(idat.items);
    var decomp = std.compress.flate.Decompress.init(&in_r, .zlib, win_buf);
    const raw_scan = try decomp.reader.allocRemaining(allocator, .limited(128 * 1024 * 1024));
    defer allocator.free(raw_scan);

    const row_bytes = @as(usize, w) * channels;
    const stride = 1 + row_bytes;
    if (raw_scan.len < stride * @as(usize, h)) return error.InvalidPng;

    const recon = try allocator.alloc(u8, row_bytes * @as(usize, h));
    errdefer allocator.free(recon);

    for (0..h) |y| {
        const ftype = raw_scan[y * stride];
        const src = raw_scan[y * stride + 1 ..][0..row_bytes];
        const dst = recon[y * row_bytes ..][0..row_bytes];
        const prev = if (y > 0) recon[(y - 1) * row_bytes ..][0..row_bytes] else dst;

        switch (ftype) {
            0 => @memcpy(dst, src),
            1 => {
                const c0 = @min(channels, row_bytes);
                @memcpy(dst[0..c0], src[0..c0]);
                for (c0..row_bytes) |x| {
                    dst[x] = src[x] +% dst[x - channels];
                }
            },
            2 => {
                if (y == 0) {
                    @memcpy(dst, src);
                } else {
                    for (0..row_bytes) |x| dst[x] = src[x] +% prev[x];
                }
            },
            3 => {
                const c0 = @min(channels, row_bytes);
                if (y == 0) {
                    @memcpy(dst[0..c0], src[0..c0]);
                    for (c0..row_bytes) |x| {
                        dst[x] = src[x] +% (dst[x - channels] >> 1);
                    }
                } else {
                    for (0..c0) |x| {
                        dst[x] = src[x] +% (prev[x] >> 1);
                    }
                    for (c0..row_bytes) |x| {
                        dst[x] = src[x] +% @as(u8, @intCast((@as(u16, dst[x - channels]) + @as(u16, prev[x])) >> 1));
                    }
                }
            },
            4 => {
                const c0 = @min(channels, row_bytes);
                if (y == 0) {
                    @memcpy(dst[0..c0], src[0..c0]);
                    for (c0..row_bytes) |x| {
                        dst[x] = src[x] +% dst[x - channels];
                    }
                } else {
                    for (0..c0) |x| {
                        dst[x] = src[x] +% prev[x];
                    }
                    for (c0..row_bytes) |x| {
                        dst[x] = src[x] +% paethPredictor(dst[x - channels], prev[x], prev[x - channels]);
                    }
                }
            },
            else => return error.UnsupportedPng,
        }
    }

    const pixels = @as(usize, w) * @as(usize, h);
    if (color_type == 2) {
        return .{ .allocator = allocator, .width = w, .height = h, .rgb = recon };
    }
    if (color_type == 0) {
        defer allocator.free(recon);
        const rgb = try allocator.alloc(u8, pixels * 3);
        for (0..pixels) |i| {
            rgb[i * 3 + 0] = recon[i];
            rgb[i * 3 + 1] = recon[i];
            rgb[i * 3 + 2] = recon[i];
        }
        return .{ .allocator = allocator, .width = w, .height = h, .rgb = rgb };
    }
    if (color_type == 6) {
        defer allocator.free(recon);
        return .{
            .allocator = allocator,
            .width = w,
            .height = h,
            .rgb = try compositeRgbaCheckerboard(allocator, recon, w, h),
        };
    }

    // Color types 3 (palette) or 4 (gray+alpha) -> expand to RGBA and checkerboard composite if alpha present
    defer allocator.free(recon);
    const rgba = try allocator.alloc(u8, pixels * 4);
    defer allocator.free(rgba);
    if (color_type == 4) {
        for (0..pixels) |i| {
            rgba[i * 4 + 0] = recon[i * 2];
            rgba[i * 4 + 1] = recon[i * 2];
            rgba[i * 4 + 2] = recon[i * 2];
            rgba[i * 4 + 3] = recon[i * 2 + 1];
        }
    } else {
        for (0..pixels) |i| {
            const idx: usize = recon[i];
            rgba[i * 4 + 0] = palette[idx * 3 + 0];
            rgba[i * 4 + 1] = palette[idx * 3 + 1];
            rgba[i * 4 + 2] = palette[idx * 3 + 2];
            rgba[i * 4 + 3] = if (has_trns) trns[idx] else 255;
        }
    }
    return .{
        .allocator = allocator,
        .width = w,
        .height = h,
        .rgb = try compositeRgbaCheckerboard(allocator, rgba, w, h),
    };
}

/// Tiles decoded RGB images into Inkling-2-Mini `[sum(rows * cols), 40, 40, 3]` fp16 cells
/// padded with `-1.0` (`0xBC00`), matching `Inkling2ImageProcessor`.
pub fn preprocessImages(allocator: std.mem.Allocator, images: []const DecodedImage) !PreprocessedVision {
    const cell_sz: usize = abi.HIX2_VIT_CELL;
    const grid_thw = try allocator.alloc([3]i32, images.len);
    errdefer allocator.free(grid_thw);

    var total_cells: usize = 0;
    for (images, 0..) |img, i| {
        const rows: usize = (img.height + cell_sz - 1) / cell_sz;
        const cols: usize = (img.width + cell_sz - 1) / cell_sz;
        grid_thw[i] = .{ 1, @intCast(rows), @intCast(cols) };
        total_cells += rows * cols;
    }

    const neg_one_f16: u16 = @bitCast(@as(f16, -1.0));
    const pixels_f16 = try allocator.alloc(u16, total_cells * cell_sz * cell_sz * 3);
    @memset(pixels_f16, neg_one_f16);

    var u8_to_f16: [256]u16 = undefined;
    for (0..256) |v| {
        u8_to_f16[v] = @bitCast(@as(f16, @floatFromInt(v)));
    }

    var cell_base: usize = 0;
    for (images, 0..) |img, i| {
        const rows: usize = @intCast(grid_thw[i][1]);
        const cols: usize = @intCast(grid_thw[i][2]);
        var owned_rgb: ?[]u8 = null;
        defer if (owned_rgb) |r| allocator.free(r);
        const rgb_slice: []const u8 = if (img.rgb.len > 0)
            img.rgb
        else if (img.jpeg_bytes) |jb| blk: {
            var dec = try decodeBaselineJpegRgb(allocator, jb);
            errdefer dec.deinit();
            if (dec.width != img.width or dec.height != img.height) {
                dec.deinit();
                return error.InvalidImageDimensions;
            }
            owned_rgb = dec.rgb;
            break :blk dec.rgb;
        } else return error.InvalidImageDimensions;
        for (0..img.height) |py| {
            const cr = py / cell_sz;
            const ly = py % cell_sz;
            for (0..img.width) |px| {
                const cc = px / cell_sz;
                const lx = px % cell_sz;
                const cidx = cell_base + cr * cols + cc;
                const dst = ((cidx * cell_sz + ly) * cell_sz + lx) * 3;
                const src = (py * img.width + px) * 3;
                pixels_f16[dst + 0] = u8_to_f16[rgb_slice[src + 0]];
                pixels_f16[dst + 1] = u8_to_f16[rgb_slice[src + 1]];
                pixels_f16[dst + 2] = u8_to_f16[rgb_slice[src + 2]];
            }
        }
        cell_base += rows * cols;
    }

    return .{
        .allocator = allocator,
        .pixels_f16 = pixels_f16,
        .grid_thw = grid_thw,
    };
}

fn writePngChunk(out: *std.ArrayList(u8), allocator: std.mem.Allocator, tag: *const [4]u8, body: []const u8) !void {
    var len_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &len_be, @intCast(body.len), .big);
    try out.appendSlice(allocator, &len_be);
    const crc_start = out.items.len;
    try out.appendSlice(allocator, tag);
    try out.appendSlice(allocator, body);
    var crc = std.hash.Crc32.init();
    crc.update(out.items[crc_start..]);
    var crc_be: [4]u8 = undefined;
    std.mem.writeInt(u32, &crc_be, crc.final(), .big);
    try out.appendSlice(allocator, &crc_be);
}

/// Encodes an RGB24 buffer as a standard compliant 8-bit PNG (zlib stored blocks).
pub fn encodeStoredRgbPng(allocator: std.mem.Allocator, rgb: []const u8, width: u32, height: u32) ![]u8 {
    if (width == 0 or height == 0) return error.InvalidImageDimensions;
    const row_bytes = @as(usize, width) * 3;
    if (rgb.len != row_bytes * @as(usize, height)) return error.InvalidImageDimensions;

    const stride = 1 + row_bytes;
    const raw = try allocator.alloc(u8, stride * @as(usize, height));
    defer allocator.free(raw);
    for (0..height) |y| {
        raw[y * stride] = 0;
        @memcpy(raw[y * stride + 1 ..][0..row_bytes], rgb[y * row_bytes ..][0..row_bytes]);
    }

    var s1: u32 = 1;
    var s2: u32 = 0;
    var ai: usize = 0;
    while (ai < raw.len) {
        const chunk_end = @min(raw.len, ai + 5552);
        for (raw[ai..chunk_end]) |b| {
            s1 += b;
            s2 += s1;
        }
        s1 %= 65521;
        s2 %= 65521;
        ai = chunk_end;
    }
    const adler = (s2 << 16) | s1;

    const num_blocks = @max((raw.len + 65534) / 65535, 1);
    const idat_len = 2 + raw.len + num_blocks * 5 + 4;
    const idat = try allocator.alloc(u8, idat_len);
    defer allocator.free(idat);
    idat[0] = 0x78;
    idat[1] = 0x01;
    var pos: usize = 2;
    var off: usize = 0;
    while (off < raw.len or pos == 2) {
        const rem = raw.len - off;
        const blk_len: u16 = @intCast(@min(rem, 65535));
        const is_final: u8 = if (off + blk_len >= raw.len) 1 else 0;
        idat[pos] = is_final;
        std.mem.writeInt(u16, idat[pos + 1 ..][0..2], blk_len, .little);
        std.mem.writeInt(u16, idat[pos + 3 ..][0..2], ~blk_len, .little);
        pos += 5;
        if (blk_len > 0) {
            @memcpy(idat[pos..][0..blk_len], raw[off..][0..blk_len]);
            pos += blk_len;
            off += blk_len;
        } else break;
    }
    std.mem.writeInt(u32, idat[pos..][0..4], adler, .big);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "\x89PNG\r\n\x1a\n");

    var ihdr: [13]u8 = @splat(0);
    std.mem.writeInt(u32, ihdr[0..4], width, .big);
    std.mem.writeInt(u32, ihdr[4..8], height, .big);
    ihdr[8] = 8;
    ihdr[9] = 2; // RGB24
    try writePngChunk(&out, allocator, "IHDR", &ihdr);
    try writePngChunk(&out, allocator, "IDAT", idat);
    try writePngChunk(&out, allocator, "IEND", &.{});
    return try out.toOwnedSlice(allocator);
}

test "base64, checkerboard alpha, PPM decode, and 40x40 -1 cell padding" {
    const allocator = std.testing.allocator;
    const dec = try parseDataUri(allocator, "data:image/png;base64,SGVsbG8=");
    defer allocator.free(dec);
    try std.testing.expectEqualStrings("Hello", dec);

    // 1x1 transparent white pixel at (0,0) -> over checkerboard 204
    const rgba = [_]u8{ 255, 255, 255, 0 };
    const comp = try compositeRgbaCheckerboard(allocator, &rgba, 1, 1);
    defer allocator.free(comp);
    try std.testing.expectEqualSlices(u8, &.{ 204, 204, 204 }, comp);

    // 2x1 PPM image -> padded to 1 cell (40x40x3) with -1.0 outside [0..2, 0..1]
    const ppm = "P6\n2 1\n255\n" ++ [_]u8{ 10, 20, 30, 40, 50, 60 };
    var img = try decodeImageBytes(allocator, ppm);
    defer img.deinit();
    var prep = try preprocessImages(allocator, &.{img});
    defer prep.deinit();
    try std.testing.expectEqual([3]i32{ 1, 1, 1 }, prep.grid_thw[0]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 10.0))), prep.pixels_f16[0]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, 60.0))), prep.pixels_f16[5]);
    try std.testing.expectEqual(@as(u16, @bitCast(@as(f16, -1.0))), prep.pixels_f16[6]);

    // Hardware-deferred baseline JPEG detection + pure-Zig CPU fallback parity
    var jimg = try decodeImageBytes(allocator, &vcn.TEST_JPEG_64X64);
    defer jimg.deinit();
    try std.testing.expectEqual(@as(u32, 64), jimg.width);
    try std.testing.expectEqual(@as(u32, 64), jimg.height);
    try std.testing.expectEqual(@as(usize, 4), jimg.cellCount());
    try std.testing.expect(jimg.jpeg_bytes != null);

    var jimg_cpu = try decodeImageBytesOpts(allocator, &vcn.TEST_JPEG_64X64, false);
    defer jimg_cpu.deinit();
    try std.testing.expectEqual(@as(u32, 64), jimg_cpu.width);
    try std.testing.expectEqual(@as(u32, 64), jimg_cpu.height);
    try std.testing.expect(jimg_cpu.jpeg_bytes == null);
    try std.testing.expectEqual(@as(usize, 64 * 64 * 3), jimg_cpu.rgb.len);
    const exp_rgb = try vcn.generateTestRgbQuadrants(allocator, 64, 64, 0);
    defer allocator.free(exp_rgb);
    var max_diff: i32 = 0;
    for (exp_rgb, jimg_cpu.rgb) |e, a| {
        const d: i32 = @intCast(@abs(@as(i32, e) - @as(i32, a)));
        if (d > max_diff) max_diff = d;
    }
    try std.testing.expect(max_diff <= 8);

    // Grayscale baseline JPEG via pure-Zig CPU fallback
    const gray_hdr_end: usize = 2;
    const gray_app1 = [_]u8{ 0xFF, 0xE1, 0x00, 0x06, 0xFF, 0xD8, 0xFF, 0xD9 };
    const exif_jpeg = try std.mem.concat(allocator, u8, &.{
        vcn.TEST_JPEG_64X64[0..gray_hdr_end],
        &gray_app1,
        vcn.TEST_JPEG_64X64[gray_hdr_end..],
    });
    defer allocator.free(exif_jpeg);
    var ex_img = try decodeImageBytesOpts(allocator, exif_jpeg, false);
    defer ex_img.deinit();
    try std.testing.expectEqualSlices(u8, jimg_cpu.rgb, ex_img.rgb);

    // Minimal valid 8x8 1-component DC-only grayscale baseline JPEG (value 200 across all pixels)
    const min_gray_jpeg = [_]u8{
        0xFF, 0xD8,
        0xFF, 0xDB,
        0x00, 0x43,
        0x00,
    } ++ @as([64]u8, @splat(1)) ++ [_]u8{
        0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        0xFF, 0xC4, 0x00, 0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x0A, // code 0 -> cat 0, code 10 -> cat 10 (576 = 72*8)
        0xFF, 0xC4,
        0x00, 0x14,
        0x10, 0x01,
        0x00, 0x00,
        0x00, 0x00,
        0x00, 0x00,
        0x00, 0x00,
        0x00, 0x00,
        0x00, 0x00,
        0x00, 0x00,
        0x00,
        0x00, // code 0 -> EOB
        0xFF,
        0xDA,
        0x00,
        0x08,
        0x01,
        0x01,
        0x00,
        0x00,
        0x3F,
        0x00,
        // DC = 576 = 72 * 8 => +72 => 128 + 72 = 200: bits 1,0 (cat=10), then 1001000000 (10 bits), then 0 (EOB):
        // bits: 1 0 1 0 0 1 0 0 | 0 0 0 0 0 0 0 0 = 0xA4 0x00
        0xA4,
        0x00,
        0xFF,
        0xD9,
    };
    var gimg = try decodeImageBytesOpts(allocator, &min_gray_jpeg, false);
    defer gimg.deinit();
    try std.testing.expectEqual(@as(u32, 8), gimg.width);
    try std.testing.expectEqual(@as(u32, 8), gimg.height);
    try std.testing.expectEqual(@as(u8, 200), gimg.rgb[0]);
    try std.testing.expectEqual(@as(u8, 200), gimg.rgb[8 * 8 * 3 - 1]);

    // Multi-block PNG round-trip (RGB24 -> stored PNG -> decodeImageBytes)
    const src_rgb = try vcn.generateTestRgbQuadrants(allocator, 320, 240, 2);
    defer allocator.free(src_rgb);
    const png = try encodeStoredRgbPng(allocator, src_rgb, 320, 240);
    defer allocator.free(png);
    var pimg = try decodeImageBytes(allocator, png);
    defer pimg.deinit();
    try std.testing.expectEqual(@as(u32, 320), pimg.width);
    try std.testing.expectEqual(@as(u32, 240), pimg.height);
    try std.testing.expectEqualSlices(u8, src_rgb, pimg.rgb);
}

fn resampleTo16kDirectRef(allocator: std.mem.Allocator, in: []const f32, rate: u32) ![]f32 {
    if (rate == audio_sample_rate) return allocator.dupe(f32, in);
    const ratio = @as(f64, @floatFromInt(rate)) / @as(f64, audio_sample_rate);
    const n_out: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(in.len)) / ratio));
    const out = try allocator.alloc(f32, n_out);
    errdefer allocator.free(out);
    const fc: f64 = @min(1.0, 1.0 / ratio);
    const half_w: f64 = 16.0 / fc;
    for (out, 0..) |*o, i| {
        const pos = @as(f64, @floatFromInt(i)) * ratio;
        const lo: i64 = @intFromFloat(@ceil(pos - half_w));
        const hi: i64 = @intFromFloat(@floor(pos + half_w));
        var acc: f64 = 0;
        var wsum: f64 = 0;
        var j = lo;
        while (j <= hi) : (j += 1) {
            if (j < 0 or j >= @as(i64, @intCast(in.len))) continue;
            const x = (@as(f64, @floatFromInt(j)) - pos);
            const win = 0.5 + 0.5 * @cos(std.math.pi * x / half_w);
            const w = fc * sinc(x * fc) * win;
            acc += w * in[@intCast(j)];
            wsum += w;
        }
        o.* = if (wsum != 0) @floatCast(acc / wsum) else 0;
    }
    return out;
}

test "resampleTo16k polyphase sinc table matches direct sinc formula (rel_l2 < 1e-5)" {
    const allocator = std.testing.allocator;
    const rates = [_]u32{ 48000, 44100, 24000, 22050, 44101 };
    for (rates) |rate| {
        const n_in: usize = rate / 10; // 100 ms
        const in_buf = try allocator.alloc(f32, n_in);
        defer allocator.free(in_buf);
        const rf: f64 = @floatFromInt(rate);
        for (in_buf, 0..) |*s, idx| {
            const t = @as(f64, @floatFromInt(idx)) / rf;
            s.* = @floatCast(0.6 * @sin(2.0 * std.math.pi * 440.0 * t) + 0.3 * @cos(2.0 * std.math.pi * 1230.0 * t));
        }

        const got = try resampleTo16k(allocator, in_buf, rate);
        defer allocator.free(got);
        const ref = try resampleTo16kDirectRef(allocator, in_buf, rate);
        defer allocator.free(ref);
        try std.testing.expectEqual(ref.len, got.len);

        var diff_sq: f64 = 0.0;
        var ref_sq: f64 = 0.0;
        for (got, ref) |g, r| {
            const d = @as(f64, g) - @as(f64, r);
            diff_sq += d * d;
            ref_sq += @as(f64, r) * @as(f64, r);
        }
        const rel_l2 = @sqrt(diff_sq / ref_sq);
        try std.testing.expect(rel_l2 < 1e-5);
    }
}
