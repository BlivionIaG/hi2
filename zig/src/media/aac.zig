//! Software AAC-LC decoder (ISO/IEC 14496-3 subpart 4), std only.
//!
//! Decodes raw AAC-LC access units (as stored in MP4 `mp4a`/`esds`, configured
//! from an AudioSpecificConfig) and ADTS frames into interleaved f32 PCM.
//! The numerical pipeline follows libavcodec's native floating point `aac`
//! decoder so that output matches `ffmpeg -c:a aac` to float rounding:
//! the same scalefactor tables, PNS noise generator (LCG seeded 0x1f2e3d4c),
//! TNS lattice-to-LPC conversion, IMDCT scaling (1/32768) and windowing.
//!
//! Supported: AOT 2 (AAC-LC), 1024-sample frames, all 13 sampling-frequency
//! indices (and explicit rates), channel configurations 1..6 (mono, stereo,
//! 3.0, 4.0, 5.0, 5.1; output in FFmpeg channel order), channel configuration
//! 0 with a program_config_element describing one SCE (mono) or one CPE
//! (stereo); ONLY_LONG/LONG_START/EIGHT_SHORT/LONG_STOP windows with sine and
//! KBD shapes; section data; scalefactors; all 11 spectral codebooks plus
//! escape; noise (PNS) and intensity codebooks 13/14/15; pulse data; TNS;
//! M/S and intensity stereo; SCE/CPE/LFE elements; DSE/FIL/PCE skipped.
//! HE-AAC (SBR, also PS): only the AAC-LC core is decoded, at the core sample
//! rate, and `sbr_ignored` (and `ps_ignored`) is set.
//!
//! Unsupported (error.Unsupported): AAC Main (prediction), SSR (gain control),
//! LTP, ER and other object types, 960-sample frames, coupling channel
//! elements, channel configurations >= 7, ADTS frames with more than one raw
//! data block.
//!
//! Corrupt input returns error.InvalidData; the bit reader is bounds checked
//! and every table index is validated, so no input can cause a crash.

const std = @import("std");

pub const Error = error{
    /// The bitstream is malformed or truncated inside an access unit.
    InvalidData,
    /// A valid but unsupported feature (see module doc).
    Unsupported,
    /// `readAdtsFrame`: the buffer ends in the middle of an ADTS frame.
    Truncated,
    /// The output buffer cannot hold one frame.
    OutputTooSmall,
    OutOfMemory,
};

/// Samples per channel produced by one access unit.
pub const frame_len = 1024;
pub const max_channels = 6;

pub const sample_rates = [13]u32{ 96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350 };

/// Maps an explicit sampling rate to the sampling-frequency index whose
/// tables are used (ISO/IEC 14496-3 table 4.82).
pub fn sampleRateIndex(rate: u32) u4 {
    if (rate >= 92017) return 0;
    if (rate >= 75132) return 1;
    if (rate >= 55426) return 2;
    if (rate >= 46009) return 3;
    if (rate >= 37566) return 4;
    if (rate >= 27713) return 5;
    if (rate >= 23004) return 6;
    if (rate >= 18783) return 7;
    if (rate >= 13856) return 8;
    if (rate >= 11502) return 9;
    if (rate >= 9391) return 10;
    return 11;
}

// ---------------------------------------------------------------------------
// Bit reader (MSB first, bounds checked: reads past the end yield zeros and
// set the position past `end`, which callers turn into error.InvalidData).
// ---------------------------------------------------------------------------

const BitReader = struct {
    data: []const u8,
    pos: usize = 0,
    end: usize,

    fn init(d: []const u8) BitReader {
        return .{ .data = d, .end = d.len * 8 };
    }

    /// Next 32 bits, zero padded past the end of the data.
    inline fn peek32(self: *const BitReader) u32 {
        const byte = self.pos >> 3;
        var w: u64 = 0;
        if (byte + 8 <= self.data.len) {
            w = std.mem.readInt(u64, self.data[byte..][0..8], .big);
        } else {
            var i: usize = 0;
            while (i < 8) : (i += 1) {
                w <<= 8;
                if (byte + i < self.data.len) w |= self.data[byte + i];
            }
        }
        return @truncate((w << @as(u6, @intCast(self.pos & 7))) >> 32);
    }

    /// Next `n` bits (0..32) without consuming them.
    inline fn peek(self: *const BitReader, n: u6) u32 {
        return @truncate(@as(u64, self.peek32()) >> @intCast(32 - @as(u7, n)));
    }

    inline fn bits(self: *BitReader, n: u6) Error!u32 {
        const v = self.peek(n);
        self.pos += n;
        if (self.pos > self.end) return error.InvalidData;
        return v;
    }

    inline fn bit(self: *BitReader) Error!bool {
        return (try self.bits(1)) != 0;
    }

    fn skip(self: *BitReader, n: usize) Error!void {
        if (n > self.end -| self.pos) {
            self.pos = self.end + 1;
            return error.InvalidData;
        }
        self.pos += n;
    }

    inline fn check(self: *const BitReader) Error!void {
        if (self.pos > self.end) return error.InvalidData;
    }

    fn left(self: *const BitReader) isize {
        return @as(isize, @intCast(self.end)) - @as(isize, @intCast(self.pos));
    }

    fn alignByte(self: *BitReader) void {
        self.pos = (self.pos + 7) & ~@as(usize, 7);
    }
};

// ---------------------------------------------------------------------------
// Huffman tables: two-level lookup built at compile time from the
// (codeword, length) tables at the end of this file.
// ---------------------------------------------------------------------------

const vlc_primary = 8;

const VlcEntry = packed struct(u32) {
    /// Symbol index (leaf) or subtable offset (sub != 0).
    sym: u16,
    /// Bits consumed at this level (leaf); 0 for a subtable link or invalid.
    len: u8,
    /// Index width of the subtable this entry links to; 0 for a leaf.
    sub: u8,
};

fn vlcMaxLen(comptime codes: []const u32, comptime lens: []const u8) [1 << vlc_primary]u8 {
    var maxlen = @as([1 << vlc_primary]u8, @splat(0));
    for (codes, lens) |c, l| {
        if (l > vlc_primary) {
            const p = c >> @intCast(l - vlc_primary);
            maxlen[p] = @max(maxlen[p], l);
        }
    }
    return maxlen;
}

fn vlcTableSize(comptime codes: []const u32, comptime lens: []const u8) usize {
    @setEvalBranchQuota(100_000);
    const maxlen = vlcMaxLen(codes, lens);
    var size: usize = 1 << vlc_primary;
    for (maxlen) |m| {
        if (m != 0) size += @as(usize, 1) << @intCast(m - vlc_primary);
    }
    return size;
}

fn buildVlc(comptime codes: []const u32, comptime lens: []const u8) [vlcTableSize(codes, lens)]VlcEntry {
    @setEvalBranchQuota(4_000_000);
    const size = vlcTableSize(codes, lens);
    var t = @as([size]VlcEntry, @splat(.{ .sym = 0, .len = 0, .sub = 0 }));
    const maxlen = vlcMaxLen(codes, lens);
    var next: usize = 1 << vlc_primary;
    for (maxlen, 0..) |m, p| {
        if (m != 0) {
            t[p] = .{ .sym = @intCast(next), .len = 0, .sub = m - vlc_primary };
            next += @as(usize, 1) << @intCast(m - vlc_primary);
        }
    }
    for (codes, lens, 0..) |c, l, s| {
        if (l <= vlc_primary) {
            const fill = @as(usize, 1) << @intCast(vlc_primary - l);
            const base = @as(usize, c) << @intCast(vlc_primary - l);
            for (0..fill) |k| t[base + k] = .{ .sym = @intCast(s), .len = l, .sub = 0 };
        } else {
            const p = c >> @intCast(l - vlc_primary);
            const link = t[p];
            const rem_len = l - vlc_primary;
            const rem = c & ((@as(u32, 1) << @intCast(rem_len)) - 1);
            const fill = @as(usize, 1) << @intCast(link.sub - rem_len);
            const base = @as(usize, link.sym) + (@as(usize, rem) << @intCast(link.sub - rem_len));
            for (0..fill) |k| t[base + k] = .{ .sym = @intCast(s), .len = rem_len, .sub = 0 };
        }
    }
    return t;
}

fn widen(comptime a: anytype) [a.len]u32 {
    var r: [a.len]u32 = undefined;
    for (a, 0..) |v, i| r[i] = v;
    return r;
}

const sf_vlc = buildVlc(&sf_codes, &sf_bits);
const spec_vlc1 = buildVlc(&widen(spec_codes1), &spec_bits1);
const spec_vlc2 = buildVlc(&widen(spec_codes2), &spec_bits2);
const spec_vlc3 = buildVlc(&widen(spec_codes3), &spec_bits3);
const spec_vlc4 = buildVlc(&widen(spec_codes4), &spec_bits4);
const spec_vlc5 = buildVlc(&widen(spec_codes5), &spec_bits5);
const spec_vlc6 = buildVlc(&widen(spec_codes6), &spec_bits6);
const spec_vlc7 = buildVlc(&widen(spec_codes7), &spec_bits7);
const spec_vlc8 = buildVlc(&widen(spec_codes8), &spec_bits8);
const spec_vlc9 = buildVlc(&widen(spec_codes9), &spec_bits9);
const spec_vlc10 = buildVlc(&widen(spec_codes10), &spec_bits10);
const spec_vlc11 = buildVlc(&widen(spec_codes11), &spec_bits11);

const spec_vlcs = [11][]const VlcEntry{ &spec_vlc1, &spec_vlc2, &spec_vlc3, &spec_vlc4, &spec_vlc5, &spec_vlc6, &spec_vlc7, &spec_vlc8, &spec_vlc9, &spec_vlc10, &spec_vlc11 };

inline fn readVlc(br: *BitReader, table: []const VlcEntry) Error!u16 {
    var e = table[br.peek(vlc_primary)];
    if (e.len == 0) {
        if (e.sub == 0) return error.InvalidData;
        br.pos += vlc_primary;
        const idx = @as(usize, e.sym) + br.peek(@intCast(e.sub));
        if (idx >= table.len) return error.InvalidData;
        e = table[idx];
        if (e.len == 0) return error.InvalidData;
    }
    br.pos += e.len;
    return e.sym;
}

// ---------------------------------------------------------------------------
// Band tables (per sampling-frequency index).
// ---------------------------------------------------------------------------

const swb_offset_long = [13][]const u16{
    &swb_offset_1024_96, &swb_offset_1024_96, &swb_offset_1024_64,
    &swb_offset_1024_48, &swb_offset_1024_48, &swb_offset_1024_32,
    &swb_offset_1024_24, &swb_offset_1024_24, &swb_offset_1024_16,
    &swb_offset_1024_16, &swb_offset_1024_16, &swb_offset_1024_8,
    &swb_offset_1024_8,
};

const swb_offset_short = [13][]const u16{
    &swb_offset_128_96, &swb_offset_128_96, &swb_offset_128_96,
    &swb_offset_128_48, &swb_offset_128_48, &swb_offset_128_48,
    &swb_offset_128_24, &swb_offset_128_24, &swb_offset_128_16,
    &swb_offset_128_16, &swb_offset_128_16, &swb_offset_128_8,
    &swb_offset_128_8,
};

const tns_tmp2_maps = [4][]const f32{ &tns_tmp2_map_0_3, &tns_tmp2_map_0_4, &tns_tmp2_map_1_3, &tns_tmp2_map_1_4 };

// ---------------------------------------------------------------------------
// Runtime-computed numeric tables (windows, x^(4/3), 2^(x/4), IMDCT).
// ---------------------------------------------------------------------------

const Complex = struct { re: f32, im: f32 };

/// IMDCT of M coefficients producing the middle half (M samples) of the
/// 2M-sample output, through a DCT-IV computed with an M/2-point complex FFT.
fn Imdct(comptime M: usize) type {
    const L = M / 2;
    const log2l = std.math.log2_int(usize, L);
    return struct {
        pre: [L]Complex,
        post: [L]Complex,
        tw: [L / 2]Complex,
        rev: [L]u16,

        const Self = @This();

        fn init(self: *Self, scale: f64) void {
            const m: f64 = @floatFromInt(M);
            const l: f64 = @floatFromInt(L);
            for (0..L) |k| {
                const kf: f64 = @floatFromInt(k);
                const a = -std.math.pi * (kf + 0.25) / m;
                self.pre[k] = .{ .re = @floatCast(@cos(a) * scale), .im = @floatCast(@sin(a) * scale) };
                const b = -std.math.pi * kf / m;
                self.post[k] = .{ .re = @floatCast(@cos(b)), .im = @floatCast(@sin(b)) };
                var r: usize = 0;
                var x = k;
                for (0..log2l) |_| {
                    r = (r << 1) | (x & 1);
                    x >>= 1;
                }
                self.rev[k] = @intCast(r);
            }
            for (0..L / 2) |k| {
                const a = -2.0 * std.math.pi * @as(f64, @floatFromInt(k)) / l;
                self.tw[k] = .{ .re = @floatCast(@cos(a)), .im = @floatCast(@sin(a)) };
            }
        }

        /// out[k] = scale * sum_j in[j] cos(2pi/(2M) (k + M/2 + (M/2+1)/2)(j + 1/2)),
        /// i.e. samples M/2 .. 3M/2-1 of the spec's IMDCT (without its 2/N).
        fn run(self: *const Self, in: *const [M]f32, out: *[M]f32) void {
            var z: [L]Complex = undefined;
            for (0..L) |k| {
                const xr = in[2 * k];
                const xi = in[M - 1 - 2 * k];
                const p = self.pre[k];
                z[self.rev[k]] = .{ .re = xr * p.re - xi * p.im, .im = xr * p.im + xi * p.re };
            }
            var size: usize = 2;
            while (size <= L) : (size *= 2) {
                const half = size / 2;
                const step = L / size;
                var start: usize = 0;
                while (start < L) : (start += size) {
                    for (0..half) |j| {
                        const w = self.tw[j * step];
                        const a = z[start + j];
                        const bz = z[start + j + half];
                        const b = Complex{ .re = bz.re * w.re - bz.im * w.im, .im = bz.re * w.im + bz.im * w.re };
                        z[start + j] = .{ .re = a.re + b.re, .im = a.im + b.im };
                        z[start + j + half] = .{ .re = a.re - b.re, .im = a.im - b.im };
                    }
                }
            }
            for (0..L) |n| {
                const p = self.post[n];
                const yr = z[n].re * p.re - z[n].im * p.im;
                const yi = z[n].re * p.im + z[n].im * p.re;
                out[2 * n] = yi;
                out[M - 1 - 2 * n] = -yr;
            }
        }
    };
}

fn besselI0(x: f64) f64 {
    var sum: f64 = 1.0;
    var term: f64 = 1.0;
    const q = x * x / 4.0;
    var k: f64 = 1.0;
    while (k < 500.0) : (k += 1.0) {
        term *= q / (k * k);
        sum += term;
        if (term < sum * 1e-18) break;
    }
    return sum;
}

/// Rising half (n samples) of the KBD window of length 2n (FFmpeg ff_kbd_window_init).
fn kbdInit(w: []f32, alpha: f64) void {
    const n = w.len;
    var temp: [1024 / 2 + 1]f64 = undefined;
    const nf: f64 = @floatFromInt(n);
    const alpha2 = 4.0 * (alpha * std.math.pi / nf) * (alpha * std.math.pi / nf);
    var scale: f64 = 0.0;
    for (0..n / 2 + 1) |i| {
        const fi: f64 = @floatFromInt(i);
        temp[i] = besselI0(@sqrt(fi * (nf - fi) * alpha2));
        scale += temp[i] * @as(f64, if (i != 0 and i < n / 2) 2.0 else 1.0);
    }
    scale = 1.0 / (scale + 1.0);
    var sum: f64 = 0.0;
    var i: usize = 0;
    while (i <= n / 2) : (i += 1) {
        sum += temp[i];
        w[i] = @floatCast(@sqrt(sum * scale));
    }
    while (i < n) : (i += 1) {
        sum += temp[n - i];
        w[i] = @floatCast(@sqrt(sum * scale));
    }
}

fn sineInit(w: []f32) void {
    const n: f64 = @floatFromInt(w.len);
    for (w, 0..) |*v, i| v.* = @floatCast(@sin((@as(f64, @floatFromInt(i)) + 0.5) * (std.math.pi / (2.0 * n))));
}

const pow43_len = 8192 + 16;

const Tables = struct {
    pow43: [pow43_len]f32,
    pow2sf: [428]f32,
    sine_long: [1024]f32,
    sine_short: [128]f32,
    kbd_long: [1024]f32,
    kbd_short: [128]f32,
    imdct_long: Imdct(1024),
    imdct_short: Imdct(128),

    fn init(t: *Tables) void {
        for (&t.pow43, 0..) |*v, i| {
            const x: f64 = @floatFromInt(i);
            v.* = @floatCast(x * std.math.cbrt(x));
        }
        // Same float recurrence as FFmpeg aac_tableinit(): 2^((i-200)/4).
        const exp2_lut = [16]f32{
            1.00000000000000000000, 1.04427378242741384032, 1.09050773266525765921, 1.13878863475669165370,
            1.18920711500272106672, 1.24185781207348404859, 1.29683955465100966593, 1.35425554693689272830,
            1.41421356237309504880, 1.47682614593949931139, 1.54221082540794082361, 1.61049033194925430818,
            1.68179283050742908606, 1.75625216037329948311, 1.83400808640934246349, 1.91520656139714729387,
        };
        var t1: f32 = 8.8817841970012523233890533447265625e-16; // 2^-50
        var t1_prev: usize = 0;
        for (0..428) |i| {
            const cur = 4 * (i % 4);
            if (cur < t1_prev) t1 *= 2;
            t.pow2sf[i] = t1 * exp2_lut[cur];
            t1_prev = cur;
        }
        sineInit(&t.sine_long);
        sineInit(&t.sine_short);
        kbdInit(&t.kbd_long, 4.0);
        kbdInit(&t.kbd_short, 6.0);
        t.imdct_long.init(1.0 / 1024.0 / 32768.0);
        t.imdct_short.init(1.0 / 128.0 / 32768.0);
    }
};

// ---------------------------------------------------------------------------
// Bitstream state.
// ---------------------------------------------------------------------------

const only_long = 0;
const long_start = 1;
const eight_short = 2;
const long_stop = 3;

const zero_bt = 0;
const noise_bt = 13;
const intensity_bt2 = 14;
const intensity_bt = 15;

const Ics = struct {
    window_sequence: [2]u2 = .{ only_long, only_long },
    use_kb_window: [2]bool = .{ false, false },
    max_sfb: u8 = 0,
    num_window_groups: u8 = 1,
    group_len: [8]u8 = .{ 1, 0, 0, 0, 0, 0, 0, 0 },
    num_windows: u8 = 1,
    num_swb: u8 = 0,
    tns_max_bands: u8 = 0,
    swb_offset: []const u16 = &swb_offset_1024_48,
};

const Tns = struct {
    present: bool = false,
    n_filt: [8]u8 = @splat(0),
    length: [8][4]u8 = @splat(@splat(0)),
    order: [8][4]u8 = @splat(@splat(0)),
    direction: [8][4]bool = @splat(@splat(false)),
    coef: [8][4][12]f32 = @splat(@splat(@splat(0))),
};

const Pulse = struct {
    num: u8 = 0,
    pos: [4]u16 = @splat(0),
    amp: [4]u8 = @splat(0),
};

const Channel = struct {
    ics: Ics = .{},
    band_type: [128]u8 = @splat(0),
    sf: [128]f32 = @splat(0),
    tns: Tns = .{},
    coef: [1024]f32 = @splat(0),
    saved: [512]f32 = @splat(0),
    out: [1024]f32 = @splat(0),
};

const ElemKind = enum(u3) { sce = 0, cpe = 1, cce = 2, lfe = 3, dse = 4, pce = 5, fil = 6, end = 7 };

const Layout = struct {
    elems: []const ElemKind,
    /// Output position -> decoded channel index (FFmpeg channel order).
    order: []const u8,
};

const layouts = [7]?Layout{
    null,
    .{ .elems = &.{.sce}, .order = &.{0} },
    .{ .elems = &.{.cpe}, .order = &.{ 0, 1 } },
    .{ .elems = &.{ .sce, .cpe }, .order = &.{ 1, 2, 0 } },
    .{ .elems = &.{ .sce, .cpe, .sce }, .order = &.{ 1, 2, 0, 3 } },
    .{ .elems = &.{ .sce, .cpe, .cpe }, .order = &.{ 1, 2, 0, 3, 4 } },
    .{ .elems = &.{ .sce, .cpe, .cpe, .lfe }, .order = &.{ 1, 2, 0, 5, 3, 4 } },
};

/// Counters of coding tools seen while decoding (diagnostics / tests).
pub const Stats = struct {
    frames: u64 = 0,
    /// Bands coded with each band type (0..15).
    band_types: [16]u64 = @splat(0),
    short_frames: u64 = 0,
    start_stop_frames: u64 = 0,
    kbd_frames: u64 = 0,
    ms_bands: u64 = 0,
    is_bands: u64 = 0,
    pns_bands: u64 = 0,
    tns_filters: u64 = 0,
    pulses: u64 = 0,
    escapes: u64 = 0,
    fill_elements: u64 = 0,
    pce_elements: u64 = 0,
    dse_elements: u64 = 0,
};

pub const AdtsHeader = struct {
    object_type: u8,
    sf_index: u4,
    sample_rate: u32,
    chan_config: u4,
    /// Total frame length in bytes, header included.
    frame_length: usize,
    /// 7, or 9 with CRC.
    header_length: usize,
    /// number_of_raw_data_blocks_in_frame + 1.
    raw_blocks: u8,
};

pub const AdtsFrame = struct {
    header: AdtsHeader,
    /// The raw_data_block (access unit) of the frame.
    payload: []const u8,
    /// Bytes consumed from the input (= header.frame_length).
    len: usize,
};

/// Parses a 7-byte (or more) ADTS header.
pub fn parseAdtsHeader(h: []const u8) Error!AdtsHeader {
    if (h.len < 7) return error.Truncated;
    if (h[0] != 0xff or (h[1] & 0xf0) != 0xf0) return error.InvalidData;
    if ((h[1] >> 1) & 3 != 0) return error.InvalidData; // layer
    const protection_absent = h[1] & 1;
    const sfi: u4 = @intCast((h[2] >> 2) & 0xf);
    if (sfi >= 13) return error.InvalidData;
    const frame_length = (@as(usize, h[3] & 3) << 11) | (@as(usize, h[4]) << 3) | (h[5] >> 5);
    const header_length: usize = if (protection_absent != 0) 7 else 9;
    if (frame_length < header_length) return error.InvalidData;
    return .{
        .object_type = (h[2] >> 6) + 1,
        .sf_index = sfi,
        .sample_rate = sample_rates[sfi],
        .chan_config = @intCast(((h[2] & 1) << 2) | (h[3] >> 6)),
        .frame_length = frame_length,
        .header_length = header_length,
        .raw_blocks = (h[6] & 3) + 1,
    };
}

/// Splits the next ADTS frame off `data`. Returns null when `data` is empty,
/// error.Truncated when the frame is incomplete, error.InvalidData when no
/// sync word is at the start of `data` (no resync is attempted).
pub fn readAdtsFrame(data: []const u8) Error!?AdtsFrame {
    if (data.len == 0) return null;
    const h = try parseAdtsHeader(data);
    if (data.len < h.frame_length or data.len < h.header_length) return error.Truncated;
    return .{ .header = h, .payload = data[h.header_length..h.frame_length], .len = h.frame_length };
}

const PceLayout = struct { sce: u8 = 0, cpe: u8 = 0, lfe: u8 = 0, cce: u8 = 0 };

/// program_config_element() after element_instance_tag (ISO 14496-3 table 4.2).
/// `align_base` is the bit position that byte_alignment() is relative to.
fn parsePce(br: *BitReader, align_base: usize) Error!PceLayout {
    var r = PceLayout{};
    _ = try br.bits(2); // object_type
    _ = try br.bits(4); // sampling_frequency_index
    const nf = try br.bits(4);
    const ns = try br.bits(4);
    const nb = try br.bits(4);
    const nl = try br.bits(2);
    const na = try br.bits(3);
    const ncc = try br.bits(4);
    if (try br.bit()) _ = try br.bits(4); // mono_mixdown
    if (try br.bit()) _ = try br.bits(4); // stereo_mixdown
    if (try br.bit()) _ = try br.bits(3); // matrix_mixdown idx + pseudo_surround
    for (0..nf + ns + nb) |_| {
        if (try br.bit()) r.cpe += 1 else r.sce += 1;
        _ = try br.bits(4);
    }
    for (0..nl) |_| _ = try br.bits(4);
    r.lfe = @intCast(nl);
    for (0..na) |_| _ = try br.bits(4);
    for (0..ncc) |_| _ = try br.bits(5);
    r.cce = @intCast(ncc);
    const rel = br.pos - align_base;
    if (rel & 7 != 0) br.pos += 8 - (rel & 7);
    const comment = try br.bits(8);
    try br.skip(comment * 8);
    return r;
}

// ---------------------------------------------------------------------------
// Decoder.
// ---------------------------------------------------------------------------

pub const Decoder = struct {
    sample_rate: u32 = 0,
    sf_index: u4 = 0,
    /// 0 while waiting for a program_config_element (ADTS channel config 0).
    num_channels: u8 = 0,
    chan_config: u4 = 0,
    layout: ?Layout = null,
    /// Set once an SBR payload (implicit) or an explicit SBR signal (AOT 5/29,
    /// sync extension) is seen: only the AAC-LC core is decoded, at
    /// `sample_rate` (the core rate).
    sbr_ignored: bool = false,
    /// Set when PS is signalled (AOT 29 / sync extension): the core is mono.
    ps_ignored: bool = false,
    random_state: u32 = 0x1f2e3d4c,
    stats: Stats = .{},
    /// Bit offset of the ID_END element in the last access unit.
    last_end_bit: usize = 0,

    ch: [max_channels]Channel = @splat(.{}),
    present: [max_channels]bool = @splat(false),
    ms_mask: [128]bool = @splat(false),
    buf: [1024]f32 = @splat(0),
    tables: Tables = undefined,

    /// Configures from an AudioSpecificConfig (MP4 esds DecoderSpecificInfo).
    pub fn initFromAsc(asc: []const u8) Error!Decoder {
        var d = Decoder{};
        try d.parseAsc(asc);
        d.tables.init();
        return d;
    }

    /// Configures from the header of the first ADTS frame (7+ bytes).
    pub fn initFromAdts(header: []const u8) Error!Decoder {
        const h = try parseAdtsHeader(header);
        var d = Decoder{};
        try d.configureAdts(h);
        d.tables.init();
        return d;
    }

    pub fn sampleRate(self: *const Decoder) u32 {
        return self.sample_rate;
    }

    /// Output channel count (0 until a PCE configured an ADTS stream whose
    /// header has channel configuration 0).
    pub fn channels(self: *const Decoder) u8 {
        return self.num_channels;
    }

    /// Clears the overlap/PNS state (e.g. after a seek).
    pub fn reset(self: *Decoder) void {
        for (&self.ch) |*c| c.* = .{};
        self.random_state = 0x1f2e3d4c;
    }

    fn configure(self: *Decoder, sfi: u4, rate: u32, cc: u4) Error!void {
        if (sfi >= 13) return error.InvalidData;
        self.sf_index = sfi;
        self.sample_rate = rate;
        self.chan_config = cc;
        if (cc == 0) {
            self.layout = null;
            self.num_channels = 0;
        } else if (cc <= 6) {
            self.layout = layouts[cc];
            self.num_channels = @intCast(layouts[cc].?.order.len);
        } else return error.Unsupported;
    }

    fn adoptPce(self: *Decoder, p: PceLayout) Error!void {
        if (p.cce != 0 or p.lfe != 0) return error.Unsupported;
        if (p.sce == 1 and p.cpe == 0) {
            self.layout = layouts[1];
            self.num_channels = 1;
        } else if (p.sce == 0 and p.cpe == 1) {
            self.layout = layouts[2];
            self.num_channels = 2;
        } else return error.Unsupported;
    }

    fn configureAdts(self: *Decoder, h: AdtsHeader) Error!void {
        if (h.object_type != 2) return error.Unsupported;
        if (h.raw_blocks != 1) return error.Unsupported;
        try self.configure(h.sf_index, h.sample_rate, h.chan_config);
    }

    fn readAot(br: *BitReader) Error!u32 {
        const aot = try br.bits(5);
        return if (aot == 31) 32 + try br.bits(6) else aot;
    }

    fn readRate(br: *BitReader, sfi: *u4) Error!u32 {
        const idx = try br.bits(4);
        if (idx == 15) {
            const rate = try br.bits(24);
            if (rate == 0) return error.InvalidData;
            sfi.* = sampleRateIndex(rate);
            return rate;
        }
        if (idx >= 13) return error.InvalidData;
        sfi.* = @intCast(idx);
        return sample_rates[idx];
    }

    fn parseAsc(self: *Decoder, asc: []const u8) Error!void {
        var br = BitReader.init(asc);
        var aot = try readAot(&br);
        var sfi: u4 = 0;
        const rate = try readRate(&br, &sfi);
        const cc = try br.bits(4);
        if (aot == 5 or aot == 29) {
            self.sbr_ignored = true;
            self.ps_ignored = aot == 29;
            var ext_sfi: u4 = 0;
            _ = try readRate(&br, &ext_sfi);
            aot = try readAot(&br);
        }
        if (aot != 2) return error.Unsupported;
        // GASpecificConfig
        if (try br.bit()) return error.Unsupported; // frameLengthFlag: 960
        if (try br.bit()) _ = try br.bits(14); // dependsOnCoreCoder
        _ = try br.bit(); // extensionFlag (no extension fields for AOT 2)
        if (cc >= 7) return error.Unsupported;
        try self.configure(sfi, rate, @intCast(cc));
        if (cc == 0) {
            _ = try br.bits(4); // element_instance_tag
            try self.adoptPce(try parsePce(&br, 0));
        }
        // Backward compatible SBR/PS signalling (sync extension).
        if (br.left() >= 16 and br.peek(11) == 0x2b7) {
            br.pos += 11;
            const ext = readAot(&br) catch return;
            if (ext == 5) {
                const sbr = br.bit() catch return;
                if (sbr) {
                    self.sbr_ignored = true;
                    var e: u4 = 0;
                    _ = readRate(&br, &e) catch return;
                    if (br.left() >= 12 and br.peek(11) == 0x548) {
                        br.pos += 11;
                        self.ps_ignored = br.bit() catch return;
                    }
                }
            }
        }
    }

    /// Decodes one ADTS frame (header included, as returned by
    /// `readAdtsFrame(...).len` bytes), appending to `out` like `decodeFrame`.
    /// A change of sampling rate / channel configuration resets the decoder.
    pub fn decodeAdtsFrame(self: *Decoder, gpa: std.mem.Allocator, frame: []const u8, out: *std.ArrayList(f32)) Error!usize {
        const f = (try readAdtsFrame(frame)) orelse return error.Truncated;
        const h = f.header;
        if (h.object_type != 2 or h.raw_blocks != 1) return error.Unsupported;
        if (h.sf_index != self.sf_index or h.chan_config != self.chan_config) {
            try self.configure(h.sf_index, h.sample_rate, h.chan_config);
            self.reset();
        }
        return self.decodeFrame(gpa, f.payload, out);
    }

    /// Decodes one access unit and appends interleaved f32 samples to `out`.
    /// Returns the number of samples per channel appended (1024, or 0 for an
    /// access unit without audio elements). On error nothing is appended.
    pub fn decodeFrame(self: *Decoder, gpa: std.mem.Allocator, au: []const u8, out: *std.ArrayList(f32)) Error!usize {
        try out.ensureUnusedCapacity(gpa, frame_len * max_channels);
        const dst = out.unusedCapacitySlice();
        const n = try self.decodeFrameInto(au, dst);
        out.items.len += n * self.num_channels;
        return n;
    }

    /// Decodes one access unit into `out` (interleaved, at least
    /// 1024 * max_channels floats, or 1024 * channels() when configured).
    /// Returns samples per channel written (1024 or 0).
    pub fn decodeFrameInto(self: *Decoder, au: []const u8, out: []f32) Error!usize {
        const need = frame_len * @as(usize, if (self.num_channels == 0) max_channels else self.num_channels);
        if (out.len < need) return error.OutputTooSmall;
        var br = BitReader.init(au);
        self.present = @splat(false);
        var seen = [4]u8{ 0, 0, 0, 0 };
        var any_audio = false;
        var prev_audio = false;
        while (true) {
            const kind: ElemKind = @fromBackingInt(@intCast(try br.bits(3)));
            if (kind == .end) {
                self.last_end_bit = br.pos - 3;
                break;
            }
            const id = try br.bits(4);
            switch (kind) {
                .sce, .cpe, .lfe => {
                    const layout = self.layout orelse return error.InvalidData;
                    // n-th element of this kind maps to the n-th slot of this kind.
                    var nth = seen[@backingInt(kind)];
                    seen[@backingInt(kind)] += 1;
                    var chan: usize = 0;
                    var found = false;
                    for (layout.elems) |e| {
                        if (e == kind) {
                            if (nth == 0) {
                                found = true;
                                break;
                            }
                            nth -= 1;
                        }
                        chan += if (e == .cpe) 2 else 1;
                    }
                    if (!found) return error.InvalidData;
                    if (kind == .cpe) {
                        try self.decodeCpe(&br, chan);
                        self.present[chan + 1] = true;
                    } else {
                        try self.decodeIcs(&br, &self.ch[chan], false);
                    }
                    self.present[chan] = true;
                    any_audio = true;
                    prev_audio = true;
                },
                .cce => return error.Unsupported,
                .dse => {
                    self.stats.dse_elements += 1;
                    const byte_align = try br.bit();
                    var count = try br.bits(8);
                    if (count == 255) count += try br.bits(8);
                    if (byte_align) br.alignByte();
                    try br.skip(count * 8);
                },
                .pce => {
                    self.stats.pce_elements += 1;
                    const p = try parsePce(&br, 0);
                    if (self.layout == null) try self.adoptPce(p);
                },
                .fil => {
                    self.stats.fill_elements += 1;
                    var count: usize = id;
                    if (count == 15) count += @as(usize, try br.bits(8)) - 1;
                    if (br.left() < @as(isize, @intCast(count * 8))) return error.InvalidData;
                    const fil_end = br.pos + count * 8;
                    try self.decodeFill(&br, count, prev_audio);
                    br.pos = fil_end;
                },
                .end => unreachable,
            }
            if (br.left() < 3) return error.InvalidData;
        }
        if (!any_audio) return 0;
        const layout = self.layout.?;
        const nch = layout.order.len;
        for (0..nch) |c| {
            const ch = &self.ch[c];
            if (!self.present[c]) {
                ch.out = @splat(0);
                continue;
            }
            if (ch.tns.present) applyTns(ch);
            self.imdctAndWindow(ch);
        }
        self.stats.frames += 1;
        for (layout.order, 0..) |src, pos| {
            const s = &self.ch[src].out;
            var i: usize = 0;
            while (i < frame_len) : (i += 1) out[i * nch + pos] = s[i];
        }
        return frame_len;
    }

    fn decodeFill(self: *Decoder, br: *BitReader, count_in: usize, prev_audio: bool) Error!void {
        var count = count_in;
        while (count > 0) {
            const typ = try br.bits(4);
            switch (typ) {
                13, 14 => { // EXT_SBR_DATA(_CRC)
                    if (prev_audio) self.sbr_ignored = true;
                    return;
                },
                11 => { // EXT_DYNAMIC_RANGE: parsed only to find its length
                    const n = try skipDynamicRange(br);
                    if (n >= count) return;
                    count -= n;
                },
                else => return, // fill / fill data / data element: rest skipped
            }
        }
    }

    fn skipDynamicRange(br: *BitReader) Error!usize {
        var n: usize = 1;
        var num_bands: usize = 1;
        if (try br.bit()) { // pce_tag_present
            _ = try br.bits(8);
            n += 1;
        }
        if (try br.bit()) { // excluded_chns_present
            var k: usize = 0;
            while (true) {
                _ = try br.bits(7);
                n += 1;
                k += 7;
                if (k >= 64 - 7 or !(try br.bit())) break;
            }
        }
        if (try br.bit()) { // drc_bands_present
            num_bands += try br.bits(4);
            _ = try br.bits(4);
            n += 1;
            for (0..num_bands) |_| {
                _ = try br.bits(8);
                n += 1;
            }
        }
        if (try br.bit()) { // prog_ref_level_present
            _ = try br.bits(8);
            n += 1;
        }
        for (0..num_bands) |_| {
            _ = try br.bits(8);
            n += 1;
        }
        return n;
    }

    // -- ICS ----------------------------------------------------------------

    fn decodeIcsInfo(self: *Decoder, ics: *Ics, br: *BitReader) Error!void {
        _ = try br.bit(); // ics_reserved_bit (ignored, as FFmpeg does by default)
        ics.window_sequence[1] = ics.window_sequence[0];
        ics.window_sequence[0] = @intCast(try br.bits(2));
        ics.use_kb_window[1] = ics.use_kb_window[0];
        ics.use_kb_window[0] = try br.bit();
        ics.num_window_groups = 1;
        ics.group_len = .{ 1, 0, 0, 0, 0, 0, 0, 0 };
        const sfi = self.sf_index;
        if (ics.window_sequence[0] == eight_short) {
            ics.max_sfb = @intCast(try br.bits(4));
            const grouping = try br.bits(7);
            for (0..7) |i| {
                if ((grouping >> @intCast(6 - i)) & 1 != 0) {
                    ics.group_len[ics.num_window_groups - 1] += 1;
                } else {
                    ics.num_window_groups += 1;
                    ics.group_len[ics.num_window_groups - 1] = 1;
                }
            }
            ics.num_windows = 8;
            ics.swb_offset = swb_offset_short[sfi];
            ics.num_swb = num_swb_128[sfi];
            ics.tns_max_bands = tns_max_bands_128[sfi];
        } else {
            ics.max_sfb = @intCast(try br.bits(6));
            ics.num_windows = 1;
            ics.swb_offset = swb_offset_long[sfi];
            ics.num_swb = num_swb_1024[sfi];
            ics.tns_max_bands = tns_max_bands_1024[sfi];
            if (try br.bit()) { // predictor_data_present: not allowed in LC
                ics.max_sfb = 0;
                return error.InvalidData;
            }
        }
        if (ics.max_sfb > ics.num_swb) {
            ics.max_sfb = 0;
            return error.InvalidData;
        }
    }

    fn decodeIcs(self: *Decoder, br: *BitReader, ch: *Channel, common_window: bool) Error!void {
        const global_gain = try br.bits(8);
        if (!common_window) try self.decodeIcsInfo(&ch.ics, br);
        try self.decodeBandTypes(br, ch);
        try self.decodeScalefactors(br, ch, @intCast(global_gain));
        var pulse = Pulse{};
        if (try br.bit()) {
            if (ch.ics.window_sequence[0] == eight_short) return error.InvalidData;
            try decodePulses(br, &pulse, &ch.ics);
        }
        ch.tns.present = try br.bit();
        if (ch.tns.present) {
            try decodeTns(br, &ch.tns, &ch.ics);
            for (0..ch.ics.num_windows) |w| {
                for (0..ch.tns.n_filt[w]) |f| {
                    if (ch.tns.order[w][f] != 0) self.stats.tns_filters += 1;
                }
            }
        }
        if (try br.bit()) return error.Unsupported; // gain_control_data (SSR)
        try self.decodeSpectrum(br, ch, &pulse);
        const ics = &ch.ics;
        if (ics.window_sequence[0] == eight_short) self.stats.short_frames += 1;
        if (ics.window_sequence[0] == long_start or ics.window_sequence[0] == long_stop) self.stats.start_stop_frames += 1;
        if (ics.use_kb_window[0]) self.stats.kbd_frames += 1;
    }

    fn decodeBandTypes(self: *Decoder, br: *BitReader, ch: *Channel) Error!void {
        const ics = &ch.ics;
        const nbits: u6 = if (ics.window_sequence[0] == eight_short) 3 else 5;
        const esc: u32 = (@as(u32, 1) << @intCast(nbits)) - 1;
        for (0..ics.num_window_groups) |g| {
            var k: usize = 0;
            while (k < ics.max_sfb) {
                const bt = try br.bits(4);
                if (bt == 12) return error.InvalidData;
                var sect_end = k;
                while (true) {
                    const incr = try br.bits(nbits);
                    sect_end += incr;
                    if (sect_end > ics.max_sfb) return error.InvalidData;
                    if (incr != esc) break;
                }
                // An empty section (incr 0) still consumed bits; the reader
                // check above terminates loops on truncated data.
                while (k < sect_end) : (k += 1) {
                    ch.band_type[g * ics.max_sfb + k] = @intCast(bt);
                    self.stats.band_types[bt] += 1;
                }
            }
        }
    }

    fn decodeScalefactors(self: *Decoder, br: *BitReader, ch: *Channel, global_gain: i32) Error!void {
        const ics = &ch.ics;
        const t = &self.tables;
        var offset = [3]i32{ global_gain, global_gain - 90, 0 };
        var noise_flag = true;
        var idx: usize = 0;
        for (0..ics.num_window_groups) |_| {
            for (0..ics.max_sfb) |_| {
                switch (ch.band_type[idx]) {
                    zero_bt => ch.sf[idx] = 0,
                    intensity_bt, intensity_bt2 => {
                        offset[2] += @as(i32, try readVlc(br, &sf_vlc)) - 60;
                        const c = std.math.clamp(offset[2], -155, 100);
                        ch.sf[idx] = t.pow2sf[@intCast(200 - c)];
                    },
                    noise_bt => {
                        if (noise_flag) {
                            noise_flag = false;
                            offset[1] += @as(i32, @intCast(try br.bits(9))) - 256;
                        } else {
                            offset[1] += @as(i32, try readVlc(br, &sf_vlc)) - 60;
                        }
                        const c = std.math.clamp(offset[1], -100, 155);
                        ch.sf[idx] = t.pow2sf[@intCast(c + 200)];
                    },
                    else => {
                        offset[0] += @as(i32, try readVlc(br, &sf_vlc)) - 60;
                        if (offset[0] < 0 or offset[0] > 255) return error.InvalidData;
                        ch.sf[idx] = t.pow2sf[@intCast(offset[0] - 100 + 200)];
                    },
                }
                idx += 1;
            }
            try br.check();
        }
    }

    fn decodePulses(br: *BitReader, p: *Pulse, ics: *const Ics) Error!void {
        p.num = @intCast(try br.bits(2) + 1);
        const swb = try br.bits(6);
        if (swb >= ics.num_swb) return error.InvalidData;
        const limit = ics.swb_offset[ics.num_swb];
        var pos: u32 = ics.swb_offset[swb] + try br.bits(5);
        for (0..p.num) |i| {
            if (i > 0) pos += try br.bits(5);
            if (pos >= limit) return error.InvalidData;
            p.pos[i] = @intCast(pos);
            p.amp[i] = @intCast(try br.bits(4));
        }
    }

    fn decodeTns(br: *BitReader, tns: *Tns, ics: *const Ics) Error!void {
        const is8 = ics.window_sequence[0] == eight_short;
        const max_order: u32 = if (is8) 7 else 12;
        for (0..ics.num_windows) |w| {
            tns.n_filt[w] = @intCast(try br.bits(if (is8) 1 else 2));
            if (tns.n_filt[w] == 0) continue;
            const coef_res: u32 = @intFromBool(try br.bit());
            for (0..tns.n_filt[w]) |f| {
                tns.length[w][f] = @intCast(try br.bits(if (is8) 4 else 6));
                const order = try br.bits(if (is8) 3 else 5);
                if (order > max_order) {
                    tns.order[w][f] = 0;
                    return error.InvalidData;
                }
                tns.order[w][f] = @intCast(order);
                if (order == 0) continue;
                tns.direction[w][f] = try br.bit();
                const compress: u32 = @intFromBool(try br.bit());
                const coef_len: u6 = @intCast(coef_res + 3 - compress);
                const map = tns_tmp2_maps[2 * compress + coef_res];
                for (0..order) |i| {
                    const v = try br.bits(coef_len);
                    tns.coef[w][f][i] = map[v];
                }
            }
        }
    }

    fn decodeSpectrum(self: *Decoder, br: *BitReader, ch: *Channel, pulse: *const Pulse) Error!void {
        const ics = &ch.ics;
        const off = ics.swb_offset;
        var q: [1024]i32 = @splat(0);
        ch.coef = @splat(0);
        var idx: usize = 0;
        var win: usize = 0;
        for (0..ics.num_window_groups) |g| {
            const glen = ics.group_len[g];
            for (0..ics.max_sfb) |sfb| {
                const bt = ch.band_type[idx];
                const start = off[sfb];
                const len = off[sfb + 1] - start;
                switch (bt) {
                    zero_bt, intensity_bt, intensity_bt2 => {},
                    noise_bt => {
                        self.stats.pns_bands += 1;
                        for (0..glen) |w| {
                            const base = (win + w) * 128 + start;
                            const dst = ch.coef[base .. base + len];
                            var e: f32 = 0;
                            for (dst) |*v| {
                                self.random_state = self.random_state *% 1664525 +% 1013904223;
                                const r: f32 = @floatFromInt(@as(i32, @bitCast(self.random_state)));
                                v.* = r;
                                e += r * r;
                            }
                            const scale = if (e > 0) ch.sf[idx] / @sqrt(e) else 0;
                            for (dst) |*v| v.* *= scale;
                        }
                    },
                    1...11 => {
                        for (0..glen) |w| {
                            const base = (win + w) * 128 + start;
                            try self.decodeBand(br, bt, q[base .. base + len]);
                        }
                    },
                    else => return error.InvalidData,
                }
                idx += 1;
            }
            try br.check();
            win += glen;
        }
        // Pulses (long windows only) modify the quantized values.
        if (pulse.num > 0) {
            var band: usize = 0;
            for (0..pulse.num) |i| {
                const pos = pulse.pos[i];
                while (off[band + 1] <= pos) band += 1;
                if (band < ics.max_sfb and ch.band_type[band] >= 1 and ch.band_type[band] <= 11) {
                    const v = q[pos];
                    const a: i32 = pulse.amp[i];
                    q[pos] = if (v > 0) v + a else v - a;
                    self.stats.pulses += 1;
                }
            }
        }
        // Inverse quantization: sign(q) |q|^(4/3) 2^((sf-100)/4).
        const pow43 = &self.tables.pow43;
        idx = 0;
        win = 0;
        for (0..ics.num_window_groups) |g| {
            const glen = ics.group_len[g];
            for (0..ics.max_sfb) |sfb| {
                const bt = ch.band_type[idx];
                if (bt >= 1 and bt <= 11) {
                    const start = off[sfb];
                    const len = off[sfb + 1] - start;
                    const s = ch.sf[idx];
                    for (0..glen) |w| {
                        const base = (win + w) * 128 + start;
                        for (q[base .. base + len], ch.coef[base .. base + len]) |qv, *c| {
                            if (qv == 0) continue;
                            const a: u32 = @abs(qv);
                            const m = pow43[@min(a, pow43_len - 1)] * s;
                            c.* = if (qv < 0) -m else m;
                        }
                    }
                }
                idx += 1;
            }
            win += glen;
        }
    }

    fn decodeBand(self: *Decoder, br: *BitReader, bt: u8, q: []i32) Error!void {
        switch (bt) {
            inline 1...11 => |b| try self.decodeBandBook(b, br, q),
            else => unreachable,
        }
        try br.check();
    }

    inline fn signBit(br: *BitReader, v: i32) i32 {
        if (v == 0) return 0;
        const s = br.peek(1);
        br.pos += 1;
        return if (s != 0) -v else v;
    }

    fn readEscape(self: *Decoder, br: *BitReader) Error!i32 {
        const w = br.peek32();
        const ones: u32 = @clz(~w);
        if (ones > 8) return error.InvalidData;
        br.pos += ones + 1;
        const n: u6 = @intCast(ones + 4);
        const v = br.peek(n);
        br.pos += n;
        self.stats.escapes += 1;
        return @intCast((@as(u32, 1) << @intCast(n)) + v);
    }

    fn decodeBandBook(self: *Decoder, comptime book: u8, br: *BitReader, q: []i32) Error!void {
        const tab = spec_vlcs[book - 1];
        var i: usize = 0;
        switch (book) {
            1, 2 => while (i < q.len) : (i += 4) {
                const s: i32 = try readVlc(br, tab);
                q[i] = @divTrunc(s, 27) - 1;
                q[i + 1] = @mod(@divTrunc(s, 9), 3) - 1;
                q[i + 2] = @mod(@divTrunc(s, 3), 3) - 1;
                q[i + 3] = @mod(s, 3) - 1;
            },
            3, 4 => while (i < q.len) : (i += 4) {
                const s: i32 = try readVlc(br, tab);
                q[i] = signBit(br, @divTrunc(s, 27));
                q[i + 1] = signBit(br, @mod(@divTrunc(s, 9), 3));
                q[i + 2] = signBit(br, @mod(@divTrunc(s, 3), 3));
                q[i + 3] = signBit(br, @mod(s, 3));
            },
            5, 6 => while (i < q.len) : (i += 2) {
                const s: i32 = try readVlc(br, tab);
                q[i] = @divTrunc(s, 9) - 4;
                q[i + 1] = @mod(s, 9) - 4;
            },
            7, 8, 9, 10 => while (i < q.len) : (i += 2) {
                const mod: i32 = if (book <= 8) 8 else 13;
                const s: i32 = try readVlc(br, tab);
                q[i] = signBit(br, @divTrunc(s, mod));
                q[i + 1] = signBit(br, @mod(s, mod));
            },
            11 => while (i < q.len) : (i += 2) {
                const s: i32 = try readVlc(br, tab);
                var y = signBit(br, @divTrunc(s, 17));
                var z = signBit(br, @mod(s, 17));
                if (y == 16 or y == -16) {
                    const e = try self.readEscape(br);
                    y = if (y < 0) -e else e;
                }
                if (z == 16 or z == -16) {
                    const e = try self.readEscape(br);
                    z = if (z < 0) -e else e;
                }
                q[i] = y;
                q[i + 1] = z;
            },
            else => unreachable,
        }
    }

    // -- CPE ------------------------------------------------------------------

    fn decodeCpe(self: *Decoder, br: *BitReader, chan: usize) Error!void {
        const c0 = &self.ch[chan];
        const c1 = &self.ch[chan + 1];
        const common = try br.bit();
        var ms_present: u32 = 0;
        if (common) {
            try self.decodeIcsInfo(&c0.ics, br);
            const kb = c1.ics.use_kb_window[0];
            c1.ics = c0.ics;
            c1.ics.use_kb_window[1] = kb;
            ms_present = try br.bits(2);
            if (ms_present == 3) return error.InvalidData;
            const n = @as(usize, c0.ics.num_window_groups) * c0.ics.max_sfb;
            if (ms_present == 1) {
                for (0..n) |i| self.ms_mask[i] = try br.bit();
            } else if (ms_present == 2) {
                @memset(self.ms_mask[0..n], true);
            }
        }
        try self.decodeIcs(br, c0, common);
        try self.decodeIcs(br, c1, common);
        if (common and ms_present != 0) {
            // Mid/side: L = M + S, R = M - S (FFmpeg butterflies_float).
            const ics = &c0.ics;
            const off = ics.swb_offset;
            var idx: usize = 0;
            var win: usize = 0;
            for (0..ics.num_window_groups) |g| {
                const glen = ics.group_len[g];
                for (0..ics.max_sfb) |sfb| {
                    if (self.ms_mask[idx] and c0.band_type[idx] < noise_bt and c1.band_type[idx] < noise_bt) {
                        self.stats.ms_bands += 1;
                        for (0..glen) |w| {
                            const base = (win + w) * 128;
                            for (off[sfb]..off[sfb + 1]) |k| {
                                const a = c0.coef[base + k];
                                const b = c1.coef[base + k];
                                c0.coef[base + k] = a + b;
                                c1.coef[base + k] = a - b;
                            }
                        }
                    }
                    idx += 1;
                }
                win += glen;
            }
        }
        // Intensity stereo (applied whether or not the window is common).
        {
            const ics = &c1.ics;
            const off = ics.swb_offset;
            var idx: usize = 0;
            var win: usize = 0;
            for (0..ics.num_window_groups) |g| {
                const glen = ics.group_len[g];
                for (0..ics.max_sfb) |sfb| {
                    const bt = c1.band_type[idx];
                    if (bt == intensity_bt or bt == intensity_bt2) {
                        self.stats.is_bands += 1;
                        var c: f32 = if (bt == intensity_bt) 1 else -1;
                        if (ms_present != 0 and self.ms_mask[idx]) c = -c;
                        const scale = c * c1.sf[idx];
                        for (0..glen) |w| {
                            const base = (win + w) * 128;
                            for (off[sfb]..off[sfb + 1]) |k| c1.coef[base + k] = c0.coef[base + k] * scale;
                        }
                    }
                    idx += 1;
                }
                win += glen;
            }
        }
    }

    // -- TNS ------------------------------------------------------------------

    fn applyTns(ch: *Channel) void {
        const ics = &ch.ics;
        const tns = &ch.tns;
        const mmm = @min(ics.tns_max_bands, ics.max_sfb);
        if (mmm == 0) return;
        for (0..ics.num_windows) |w| {
            var bottom: i32 = ics.num_swb;
            for (0..tns.n_filt[w]) |f| {
                const top = bottom;
                bottom = @max(0, top - @as(i32, tns.length[w][f]));
                const order: usize = tns.order[w][f];
                if (order == 0) continue;
                // Reflection coefficients -> LPC (FFmpeg compute_lpc_coefs).
                var lpc: [12]f32 = undefined;
                for (0..order) |i| {
                    const r = -tns.coef[w][f][i];
                    lpc[i] = r;
                    for (0..(i + 1) >> 1) |j| {
                        const fv = lpc[j];
                        const bv = lpc[i - 1 - j];
                        lpc[j] = fv + r * bv;
                        lpc[i - 1 - j] = bv + r * fv;
                    }
                }
                const lo: usize = @intCast(@min(bottom, @as(i32, mmm)));
                const hi: usize = @intCast(@min(top, @as(i32, mmm)));
                if (hi <= lo) continue;
                const start_band = ics.swb_offset[lo];
                const end_band = ics.swb_offset[hi];
                if (end_band <= start_band) continue;
                const size = end_band - start_band;
                const base = w * 128;
                const coef = &ch.coef;
                if (tns.direction[w][f]) {
                    var pos: usize = base + end_band - 1;
                    for (0..size) |m| {
                        var acc = coef[pos];
                        for (1..@min(m, order) + 1) |i| acc -= coef[pos + i] * lpc[i - 1];
                        coef[pos] = acc;
                        if (pos > 0) pos -= 1;
                    }
                } else {
                    var pos: usize = base + start_band;
                    for (0..size) |m| {
                        var acc = coef[pos];
                        for (1..@min(m, order) + 1) |i| acc -= coef[pos - i] * lpc[i - 1];
                        coef[pos] = acc;
                        pos += 1;
                    }
                }
            }
        }
    }

    // -- Filterbank -------------------------------------------------------------

    fn fmulWindow(dst: []f32, src0: []const f32, src1: []const f32, win: []const f32, len: usize) void {
        for (0..len) |p| {
            const s0 = src0[p];
            const s1 = src1[len - 1 - p];
            const wi = win[p];
            const wj = win[2 * len - 1 - p];
            dst[p] = s0 * wj - s1 * wi;
            dst[2 * len - 1 - p] = s0 * wi + s1 * wj;
        }
    }

    /// Port of FFmpeg imdct_and_windowing() (1024-sample frames).
    fn imdctAndWindow(self: *Decoder, ch: *Channel) void {
        const ics = &ch.ics;
        const t = &self.tables;
        const buf = &self.buf;
        const out = &ch.out;
        const saved = &ch.saved;
        const swindow: []const f32 = if (ics.use_kb_window[0]) &t.kbd_short else &t.sine_short;
        const lwindow_prev: []const f32 = if (ics.use_kb_window[1]) &t.kbd_long else &t.sine_long;
        const swindow_prev: []const f32 = if (ics.use_kb_window[1]) &t.kbd_short else &t.sine_short;
        const ws0 = ics.window_sequence[0];
        const ws1 = ics.window_sequence[1];
        var temp: [128]f32 = undefined;

        if (ws0 == eight_short) {
            for (0..8) |w| t.imdct_short.run(ch.coef[w * 128 ..][0..128], buf[w * 128 ..][0..128]);
        } else {
            t.imdct_long.run(&ch.coef, buf);
        }

        if ((ws1 == only_long or ws1 == long_stop) and (ws0 == only_long or ws0 == long_start)) {
            fmulWindow(out[0..], saved[0..], buf[0..], lwindow_prev, 512);
        } else {
            @memcpy(out[0..448], saved[0..448]);
            if (ws0 == eight_short) {
                fmulWindow(out[448 + 0 * 128 ..], saved[448..], buf[0 * 128 ..], swindow_prev, 64);
                fmulWindow(out[448 + 1 * 128 ..], buf[0 * 128 + 64 ..], buf[1 * 128 ..], swindow, 64);
                fmulWindow(out[448 + 2 * 128 ..], buf[1 * 128 + 64 ..], buf[2 * 128 ..], swindow, 64);
                fmulWindow(out[448 + 3 * 128 ..], buf[2 * 128 + 64 ..], buf[3 * 128 ..], swindow, 64);
                fmulWindow(temp[0..], buf[3 * 128 + 64 ..], buf[4 * 128 ..], swindow, 64);
                @memcpy(out[448 + 4 * 128 ..][0..64], temp[0..64]);
            } else {
                fmulWindow(out[448..], saved[448..], buf[0..], swindow_prev, 64);
                @memcpy(out[576..][0..448], buf[64..][0..448]);
            }
        }

        if (ws0 == eight_short) {
            @memcpy(saved[0..64], temp[64..128]);
            fmulWindow(saved[64..], buf[4 * 128 + 64 ..], buf[5 * 128 ..], swindow, 64);
            fmulWindow(saved[192..], buf[5 * 128 + 64 ..], buf[6 * 128 ..], swindow, 64);
            fmulWindow(saved[320..], buf[6 * 128 + 64 ..], buf[7 * 128 ..], swindow, 64);
            @memcpy(saved[448..512], buf[7 * 128 + 64 ..][0..64]);
        } else if (ws0 == long_start) {
            @memcpy(saved[0..448], buf[512..][0..448]);
            @memcpy(saved[448..512], buf[7 * 128 + 64 ..][0..64]);
        } else {
            @memcpy(saved[0..512], buf[512..1024]);
        }
    }
};
// ---- generated by gen_tables.py from FFmpeg libavcodec/aactab.c (master) ----
const spec_codes1 = [_]u16{
    0x7f8, 0x1f1, 0x7fd, 0x3f5, 0x68, 0x3f0, 0x7f7, 0x1ec, 0x7f5, 0x3f1, 0x72, 0x3f4,
    0x74,  0x11,  0x76,  0x1eb, 0x6c, 0x3f6, 0x7fc, 0x1e1, 0x7f1, 0x1f0, 0x61, 0x1f6,
    0x7f2, 0x1ea, 0x7fb, 0x1f2, 0x69, 0x1ed, 0x77,  0x17,  0x6f,  0x1e6, 0x64, 0x1e5,
    0x67,  0x15,  0x62,  0x12,  0x0,  0x14,  0x65,  0x16,  0x6d,  0x1e9, 0x63, 0x1e4,
    0x6b,  0x13,  0x71,  0x1e3, 0x70, 0x1f3, 0x7fe, 0x1e7, 0x7f3, 0x1ef, 0x60, 0x1ee,
    0x7f0, 0x1e2, 0x7fa, 0x3f3, 0x6a, 0x1e8, 0x75,  0x10,  0x73,  0x1f4, 0x6e, 0x3f7,
    0x7f6, 0x1e0, 0x7f9, 0x3f2, 0x66, 0x1f5, 0x7ff, 0x1f7, 0x7f4,
};
const spec_bits1 = [_]u8{
    11, 9, 11, 10, 7, 10, 11, 9, 11, 10, 7, 10, 7,  5, 7,  9,  7, 10, 11, 9, 11, 9, 7, 9,
    11, 9, 11, 9,  7, 9,  7,  5, 7,  9,  7, 9,  7,  5, 7,  5,  1, 5,  7,  5, 7,  9, 7, 9,
    7,  5, 7,  9,  7, 9,  11, 9, 11, 9,  7, 9,  11, 9, 11, 10, 7, 9,  7,  5, 7,  9, 7, 10,
    11, 9, 11, 10, 7, 9,  11, 9, 11,
};
const spec_codes2 = [_]u16{
    0x1f3, 0x6f, 0x1fd, 0xeb, 0x23, 0xea, 0x1f7, 0xe8, 0x1fa, 0xf2, 0x2d, 0x70,
    0x20,  0x6,  0x2b,  0x6e, 0x28, 0xe9, 0x1f9, 0x66, 0xf8,  0xe7, 0x1b, 0xf1,
    0x1f4, 0x6b, 0x1f5, 0xec, 0x2a, 0x6c, 0x2c,  0xa,  0x27,  0x67, 0x1a, 0xf5,
    0x24,  0x8,  0x1f,  0x9,  0x0,  0x7,  0x1d,  0xb,  0x30,  0xef, 0x1c, 0x64,
    0x1e,  0xc,  0x29,  0xf3, 0x2f, 0xf0, 0x1fc, 0x71, 0x1f2, 0xf4, 0x21, 0xe6,
    0xf7,  0x68, 0x1f8, 0xee, 0x22, 0x65, 0x31,  0x2,  0x26,  0xed, 0x25, 0x6a,
    0x1fb, 0x72, 0x1fe, 0x69, 0x2e, 0xf6, 0x1ff, 0x6d, 0x1f6,
};
const spec_bits2 = [_]u8{
    9, 7, 9, 8, 6, 8, 9, 8, 9, 8, 6, 7, 6, 5, 6, 7, 6, 8, 9, 7, 8, 8, 6, 8,
    9, 7, 9, 8, 6, 7, 6, 5, 6, 7, 6, 8, 6, 5, 6, 5, 3, 5, 6, 5, 6, 8, 6, 7,
    6, 5, 6, 8, 6, 8, 9, 7, 9, 8, 6, 8, 8, 7, 9, 8, 6, 7, 6, 4, 6, 8, 6, 7,
    9, 7, 9, 7, 6, 8, 9, 7, 9,
};
const spec_codes3 = [_]u16{
    0x0,    0x9,    0xef,   0xb,   0x19,  0xf0,   0x1eb, 0x1e6, 0x3f2,  0xa,   0x35,  0x1ef,
    0x34,   0x37,   0x1e9,  0x1ed, 0x1e7, 0x3f3,  0x1ee, 0x3ed, 0x1ffa, 0x1ec, 0x1f2, 0x7f9,
    0x7f8,  0x3f8,  0xff8,  0x8,   0x38,  0x3f6,  0x36,  0x75,  0x3f1,  0x3eb, 0x3ec, 0xff4,
    0x18,   0x76,   0x7f4,  0x39,  0x74,  0x3ef,  0x1f3, 0x1f4, 0x7f6,  0x1e8, 0x3ea, 0x1ffc,
    0xf2,   0x1f1,  0xffb,  0x3f5, 0x7f3, 0xffc,  0xee,  0x3f7, 0x7ffe, 0x1f0, 0x7f5, 0x7ffd,
    0x1ffb, 0x3ffa, 0xffff, 0xf1,  0x3f0, 0x3ffc, 0x1ea, 0x3ee, 0x3ffb, 0xff6, 0xffa, 0x7ffc,
    0x7f2,  0xff5,  0xfffe, 0x3f4, 0x7f7, 0x7ffb, 0xff7, 0xff9, 0x7ffa,
};
const spec_bits3 = [_]u8{
    1,  4,  8,  4,  5,  8,  9,  9,  10, 4,  6,  9,  6,  6,  9,  9, 9,  10, 9, 10, 13, 9,  9,  11,
    11, 10, 12, 4,  6,  10, 6,  7,  10, 10, 10, 12, 5,  7,  11, 6, 7,  10, 9, 9,  11, 9,  10, 13,
    8,  9,  12, 10, 11, 12, 8,  10, 15, 9,  11, 15, 13, 14, 16, 8, 10, 14, 9, 10, 14, 12, 12, 15,
    11, 12, 16, 10, 11, 15, 12, 12, 15,
};
const spec_codes4 = [_]u16{
    0x7,   0x16,  0xf6,  0x18,  0x8,   0xef,  0x1ef, 0xf3,  0x7f8, 0x19,  0x17,  0xed,
    0x15,  0x1,   0xe2,  0xf0,  0x70,  0x3f0, 0x1ee, 0xf1,  0x7fa, 0xee,  0xe4,  0x3f2,
    0x7f6, 0x3ef, 0x7fd, 0x5,   0x14,  0xf2,  0x9,   0x4,   0xe5,  0xf4,  0xe8,  0x3f4,
    0x6,   0x2,   0xe7,  0x3,   0x0,   0x6b,  0xe3,  0x69,  0x1f3, 0xeb,  0xe6,  0x3f6,
    0x6e,  0x6a,  0x1f4, 0x3ec, 0x1f0, 0x3f9, 0xf5,  0xec,  0x7fb, 0xea,  0x6f,  0x3f7,
    0x7f9, 0x3f3, 0xfff, 0xe9,  0x6d,  0x3f8, 0x6c,  0x68,  0x1f5, 0x3ee, 0x1f2, 0x7f4,
    0x7f7, 0x3f1, 0xffe, 0x3ed, 0x1f1, 0x7f5, 0x7fe, 0x3f5, 0x7fc,
};
const spec_bits4 = [_]u8{
    4,  5,  8,  5,  4, 8,  9,  8,  11, 5, 5, 8,  5,  4,  8,  8, 7, 10, 9, 8, 11, 8,  8, 10,
    11, 10, 11, 4,  5, 8,  4,  4,  8,  8, 8, 10, 4,  4,  8,  4, 4, 7,  8, 7, 9,  8,  8, 10,
    7,  7,  9,  10, 9, 10, 8,  8,  11, 8, 7, 10, 11, 10, 12, 8, 7, 10, 7, 7, 9,  10, 9, 11,
    11, 10, 12, 10, 9, 11, 11, 10, 11,
};
const spec_codes5 = [_]u16{
    0x1fff, 0xff7, 0x7f4, 0x7e8, 0x3f1, 0x7ee, 0x7f9, 0xff8, 0x1ffd, 0xffd, 0x7f1, 0x3e8,
    0x1e8,  0xf0,  0x1ec, 0x3ee, 0x7f2, 0xffa, 0xff4, 0x3ef, 0x1f2,  0xe8,  0x70,  0xec,
    0x1f0,  0x3ea, 0x7f3, 0x7eb, 0x1eb, 0xea,  0x1a,  0x8,   0x19,   0xee,  0x1ef, 0x7ed,
    0x3f0,  0xf2,  0x73,  0xb,   0x0,   0xa,   0x71,  0xf3,  0x7e9,  0x7ef, 0x1ee, 0xef,
    0x18,   0x9,   0x1b,  0xeb,  0x1e9, 0x7ec, 0x7f6, 0x3eb, 0x1f3,  0xed,  0x72,  0xe9,
    0x1f1,  0x3ed, 0x7f7, 0xff6, 0x7f0, 0x3e9, 0x1ed, 0xf1,  0x1ea,  0x3ec, 0x7f8, 0xff9,
    0x1ffc, 0xffc, 0xff5, 0x7ea, 0x3f3, 0x3f2, 0x7f5, 0xffb, 0x1ffe,
};
const spec_bits5 = [_]u8{
    13, 12, 11, 11, 10, 11, 11, 12, 13, 12, 11, 10, 9,  8,  9,  10, 11, 12, 12, 10, 9,  8,  7,  8,
    9,  10, 11, 11, 9,  8,  5,  4,  5,  8,  9,  11, 10, 8,  7,  4,  1,  4,  7,  8,  11, 11, 9,  8,
    5,  4,  5,  8,  9,  11, 11, 10, 9,  8,  7,  8,  9,  10, 11, 12, 11, 10, 9,  8,  9,  10, 11, 12,
    13, 12, 12, 11, 10, 10, 11, 12, 13,
};
const spec_codes6 = [_]u16{
    0x7fe, 0x3fd, 0x1f1, 0x1eb, 0x1f4, 0x1ea, 0x1f0, 0x3fc, 0x7fd, 0x3f6, 0x1e5, 0xea,
    0x6c,  0x71,  0x68,  0xf0,  0x1e6, 0x3f7, 0x1f3, 0xef,  0x32,  0x27,  0x28,  0x26,
    0x31,  0xeb,  0x1f7, 0x1e8, 0x6f,  0x2e,  0x8,   0x4,   0x6,   0x29,  0x6b,  0x1ee,
    0x1ef, 0x72,  0x2d,  0x2,   0x0,   0x3,   0x2f,  0x73,  0x1fa, 0x1e7, 0x6e,  0x2b,
    0x7,   0x1,   0x5,   0x2c,  0x6d,  0x1ec, 0x1f9, 0xee,  0x30,  0x24,  0x2a,  0x25,
    0x33,  0xec,  0x1f2, 0x3f8, 0x1e4, 0xed,  0x6a,  0x70,  0x69,  0x74,  0xf1,  0x3fa,
    0x7ff, 0x3f9, 0x1f6, 0x1ed, 0x1f8, 0x1e9, 0x1f5, 0x3fb, 0x7fc,
};
const spec_bits6 = [_]u8{
    11, 10, 9, 9, 9, 9, 9, 10, 11, 10, 9, 8, 7, 7, 7, 8,  9, 10, 9, 8, 6, 6, 6, 6,
    6,  8,  9, 9, 7, 6, 4, 4,  4,  6,  7, 9, 9, 7, 6, 4,  4, 4,  6, 7, 9, 9, 7, 6,
    4,  4,  4, 6, 7, 9, 9, 8,  6,  6,  6, 6, 6, 8, 9, 10, 9, 8,  7, 7, 7, 7, 8, 10,
    11, 10, 9, 9, 9, 9, 9, 10, 11,
};
const spec_codes7 = [_]u16{
    0x0,   0x5,   0x37,  0x74,  0xf2,  0x1eb, 0x3ed, 0x7f7, 0x4,   0xc,   0x35,  0x71,
    0xec,  0xee,  0x1ee, 0x1f5, 0x36,  0x34,  0x72,  0xea,  0xf1,  0x1e9, 0x1f3, 0x3f5,
    0x73,  0x70,  0xeb,  0xf0,  0x1f1, 0x1f0, 0x3ec, 0x3fa, 0xf3,  0xed,  0x1e8, 0x1ef,
    0x3ef, 0x3f1, 0x3f9, 0x7fb, 0x1ed, 0xef,  0x1ea, 0x1f2, 0x3f3, 0x3f8, 0x7f9, 0x7fc,
    0x3ee, 0x1ec, 0x1f4, 0x3f4, 0x3f7, 0x7f8, 0xffd, 0xffe, 0x7f6, 0x3f0, 0x3f2, 0x3f6,
    0x7fa, 0x7fd, 0xffc, 0xfff,
};
const spec_bits7 = [_]u8{
    1,  3, 6, 7,  8,  9,  10, 11, 3,  4,  6,  7,  8,  8,  9,  9,  6, 6, 7, 8, 8,  9,  9,  10,
    7,  7, 8, 8,  9,  9,  10, 10, 8,  8,  9,  9,  10, 10, 10, 11, 9, 8, 9, 9, 10, 10, 11, 11,
    10, 9, 9, 10, 10, 11, 12, 12, 11, 10, 10, 10, 11, 11, 12, 12,
};
const spec_codes8 = [_]u16{
    0xe,   0x5,   0x10,  0x30,  0x6f, 0xf1, 0x1fa, 0x3fe, 0x3,   0x0,  0x4,  0x12,
    0x2c,  0x6a,  0x75,  0xf8,  0xf,  0x2,  0x6,   0x14,  0x2e,  0x69, 0x72, 0xf5,
    0x2f,  0x11,  0x13,  0x2a,  0x32, 0x6c, 0xec,  0xfa,  0x71,  0x2b, 0x2d, 0x31,
    0x6d,  0x70,  0xf2,  0x1f9, 0xef, 0x68, 0x33,  0x6b,  0x6e,  0xee, 0xf9, 0x3fc,
    0x1f8, 0x74,  0x73,  0xed,  0xf0, 0xf6, 0x1f6, 0x1fd, 0x3fd, 0xf3, 0xf4, 0xf7,
    0x1f7, 0x1fb, 0x1fc, 0x3ff,
};
const spec_bits8 = [_]u8{
    5, 4, 5, 6, 7, 8, 9, 10, 4,  3, 4, 5, 6, 7, 7, 8,  5, 4, 4, 5, 6, 7, 7, 8,
    6, 5, 5, 6, 6, 7, 8, 8,  7,  6, 6, 6, 7, 7, 8, 9,  8, 7, 6, 7, 7, 8, 8, 10,
    9, 7, 7, 8, 8, 8, 9, 9,  10, 8, 8, 8, 9, 9, 9, 10,
};
const spec_codes9 = [_]u16{
    0x0,    0x5,   0x37,   0xe7,   0x1de,  0x3ce,  0x3d9,  0x7c8,  0x7cd,  0xfc8,  0xfdd,  0x1fe4,
    0x1fec, 0x4,   0xc,    0x35,   0x72,   0xea,   0xed,   0x1e2,  0x3d1,  0x3d3,  0x3e0,  0x7d8,
    0xfcf,  0xfd5, 0x36,   0x34,   0x71,   0xe8,   0xec,   0x1e1,  0x3cf,  0x3dd,  0x3db,  0x7d0,
    0xfc7,  0xfd4, 0xfe4,  0xe6,   0x70,   0xe9,   0x1dd,  0x1e3,  0x3d2,  0x3dc,  0x7cc,  0x7ca,
    0x7de,  0xfd8, 0xfea,  0x1fdb, 0x1df,  0xeb,   0x1dc,  0x1e6,  0x3d5,  0x3de,  0x7cb,  0x7dd,
    0x7dc,  0xfcd, 0xfe2,  0xfe7,  0x1fe1, 0x3d0,  0x1e0,  0x1e4,  0x3d6,  0x7c5,  0x7d1,  0x7db,
    0xfd2,  0x7e0, 0xfd9,  0xfeb,  0x1fe3, 0x1fe9, 0x7c4,  0x1e5,  0x3d7,  0x7c6,  0x7cf,  0x7da,
    0xfcb,  0xfda, 0xfe3,  0xfe9,  0x1fe6, 0x1ff3, 0x1ff7, 0x7d3,  0x3d8,  0x3e1,  0x7d4,  0x7d9,
    0xfd3,  0xfde, 0x1fdd, 0x1fd9, 0x1fe2, 0x1fea, 0x1ff1, 0x1ff6, 0x7d2,  0x3d4,  0x3da,  0x7c7,
    0x7d7,  0x7e2, 0xfce,  0xfdb,  0x1fd8, 0x1fee, 0x3ff0, 0x1ff4, 0x3ff2, 0x7e1,  0x3df,  0x7c9,
    0x7d6,  0xfca, 0xfd0,  0xfe5,  0xfe6,  0x1feb, 0x1fef, 0x3ff3, 0x3ff4, 0x3ff5, 0xfe0,  0x7ce,
    0x7d5,  0xfc6, 0xfd1,  0xfe1,  0x1fe0, 0x1fe8, 0x1ff0, 0x3ff1, 0x3ff8, 0x3ff6, 0x7ffc, 0xfe8,
    0x7df,  0xfc9, 0xfd7,  0xfdc,  0x1fdc, 0x1fdf, 0x1fed, 0x1ff5, 0x3ff9, 0x3ffb, 0x7ffd, 0x7ffe,
    0x1fe7, 0xfcc, 0xfd6,  0xfdf,  0x1fde, 0x1fda, 0x1fe5, 0x1ff2, 0x3ffa, 0x3ff7, 0x3ffc, 0x3ffd,
    0x7fff,
};
const spec_bits9 = [_]u8{
    1,  3,  6,  8,  9,  10, 10, 11, 11, 12, 12, 13, 13, 3,  4,  6,  7,  8,  8,  9,  10, 10, 10, 11,
    12, 12, 6,  6,  7,  8,  8,  9,  10, 10, 10, 11, 12, 12, 12, 8,  7,  8,  9,  9,  10, 10, 11, 11,
    11, 12, 12, 13, 9,  8,  9,  9,  10, 10, 11, 11, 11, 12, 12, 12, 13, 10, 9,  9,  10, 11, 11, 11,
    12, 11, 12, 12, 13, 13, 11, 9,  10, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 11, 10, 10, 11, 11,
    12, 12, 13, 13, 13, 13, 13, 13, 11, 10, 10, 11, 11, 11, 12, 12, 13, 13, 14, 13, 14, 11, 10, 11,
    11, 12, 12, 12, 12, 13, 13, 14, 14, 14, 12, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 12,
    11, 12, 12, 12, 13, 13, 13, 13, 14, 14, 15, 15, 13, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14,
    15,
};
const spec_codes10 = [_]u16{
    0x22,  0x8,   0x1d,  0x26,  0x5f,  0xd3,  0x1cf, 0x3d0, 0x3d7, 0x3ed, 0x7f0, 0x7f6,
    0xffd, 0x7,   0x0,   0x1,   0x9,   0x20,  0x54,  0x60,  0xd5,  0xdc,  0x1d4, 0x3cd,
    0x3de, 0x7e7, 0x1c,  0x2,   0x6,   0xc,   0x1e,  0x28,  0x5b,  0xcd,  0xd9,  0x1ce,
    0x1dc, 0x3d9, 0x3f1, 0x25,  0xb,   0xa,   0xd,   0x24,  0x57,  0x61,  0xcc,  0xdd,
    0x1cc, 0x1de, 0x3d3, 0x3e7, 0x5d,  0x21,  0x1f,  0x23,  0x27,  0x59,  0x64,  0xd8,
    0xdf,  0x1d2, 0x1e2, 0x3dd, 0x3ee, 0xd1,  0x55,  0x29,  0x56,  0x58,  0x62,  0xce,
    0xe0,  0xe2,  0x1da, 0x3d4, 0x3e3, 0x7eb, 0x1c9, 0x5e,  0x5a,  0x5c,  0x63,  0xca,
    0xda,  0x1c7, 0x1ca, 0x1e0, 0x3db, 0x3e8, 0x7ec, 0x1e3, 0xd2,  0xcb,  0xd0,  0xd7,
    0xdb,  0x1c6, 0x1d5, 0x1d8, 0x3ca, 0x3da, 0x7ea, 0x7f1, 0x1e1, 0xd4,  0xcf,  0xd6,
    0xde,  0xe1,  0x1d0, 0x1d6, 0x3d1, 0x3d5, 0x3f2, 0x7ee, 0x7fb, 0x3e9, 0x1cd, 0x1c8,
    0x1cb, 0x1d1, 0x1d7, 0x1df, 0x3cf, 0x3e0, 0x3ef, 0x7e6, 0x7f8, 0xffa, 0x3eb, 0x1dd,
    0x1d3, 0x1d9, 0x1db, 0x3d2, 0x3cc, 0x3dc, 0x3ea, 0x7ed, 0x7f3, 0x7f9, 0xff9, 0x7f2,
    0x3ce, 0x1e4, 0x3cb, 0x3d8, 0x3d6, 0x3e2, 0x3e5, 0x7e8, 0x7f4, 0x7f5, 0x7f7, 0xffb,
    0x7fa, 0x3ec, 0x3df, 0x3e1, 0x3e4, 0x3e6, 0x3f0, 0x7e9, 0x7ef, 0xff8, 0xffe, 0xffc,
    0xfff,
};
const spec_bits10 = [_]u8{
    6,  5,  6,  6,  7,  8,  9,  10, 10, 10, 11, 11, 12, 5,  4,  4,  5,  6,  7,  7,  8,  8,  9,  10,
    10, 11, 6,  4,  5,  5,  6,  6,  7,  8,  8,  9,  9,  10, 10, 6,  5,  5,  5,  6,  7,  7,  8,  8,
    9,  9,  10, 10, 7,  6,  6,  6,  6,  7,  7,  8,  8,  9,  9,  10, 10, 8,  7,  6,  7,  7,  7,  8,
    8,  8,  9,  10, 10, 11, 9,  7,  7,  7,  7,  8,  8,  9,  9,  9,  10, 10, 11, 9,  8,  8,  8,  8,
    8,  9,  9,  9,  10, 10, 11, 11, 9,  8,  8,  8,  8,  8,  9,  9,  10, 10, 10, 11, 11, 10, 9,  9,
    9,  9,  9,  9,  10, 10, 10, 11, 11, 12, 10, 9,  9,  9,  9,  10, 10, 10, 10, 11, 11, 11, 12, 11,
    10, 9,  10, 10, 10, 10, 10, 11, 11, 11, 11, 12, 11, 10, 10, 10, 10, 10, 10, 11, 11, 12, 12, 12,
    12,
};
const spec_codes11 = [_]u16{
    0x0,   0x6,   0x19,  0x3d,  0x9c,  0xc6,  0x1a7, 0x390, 0x3c2, 0x3df, 0x7e6, 0x7f3,
    0xffb, 0x7ec, 0xffa, 0xffe, 0x38e, 0x5,   0x1,   0x8,   0x14,  0x37,  0x42,  0x92,
    0xaf,  0x191, 0x1a5, 0x1b5, 0x39e, 0x3c0, 0x3a2, 0x3cd, 0x7d6, 0xae,  0x17,  0x7,
    0x9,   0x18,  0x39,  0x40,  0x8e,  0xa3,  0xb8,  0x199, 0x1ac, 0x1c1, 0x3b1, 0x396,
    0x3be, 0x3ca, 0x9d,  0x3c,  0x15,  0x16,  0x1a,  0x3b,  0x44,  0x91,  0xa5,  0xbe,
    0x196, 0x1ae, 0x1b9, 0x3a1, 0x391, 0x3a5, 0x3d5, 0x94,  0x9a,  0x36,  0x38,  0x3a,
    0x41,  0x8c,  0x9b,  0xb0,  0xc3,  0x19e, 0x1ab, 0x1bc, 0x39f, 0x38f, 0x3a9, 0x3cf,
    0x93,  0xbf,  0x3e,  0x3f,  0x43,  0x45,  0x9e,  0xa7,  0xb9,  0x194, 0x1a2, 0x1ba,
    0x1c3, 0x3a6, 0x3a7, 0x3bb, 0x3d4, 0x9f,  0x1a0, 0x8f,  0x8d,  0x90,  0x98,  0xa6,
    0xb6,  0xc4,  0x19f, 0x1af, 0x1bf, 0x399, 0x3bf, 0x3b4, 0x3c9, 0x3e7, 0xa8,  0x1b6,
    0xab,  0xa4,  0xaa,  0xb2,  0xc2,  0xc5,  0x198, 0x1a4, 0x1b8, 0x38c, 0x3a4, 0x3c4,
    0x3c6, 0x3dd, 0x3e8, 0xad,  0x3af, 0x192, 0xbd,  0xbc,  0x18e, 0x197, 0x19a, 0x1a3,
    0x1b1, 0x38d, 0x398, 0x3b7, 0x3d3, 0x3d1, 0x3db, 0x7dd, 0xb4,  0x3de, 0x1a9, 0x19b,
    0x19c, 0x1a1, 0x1aa, 0x1ad, 0x1b3, 0x38b, 0x3b2, 0x3b8, 0x3ce, 0x3e1, 0x3e0, 0x7d2,
    0x7e5, 0xb7,  0x7e3, 0x1bb, 0x1a8, 0x1a6, 0x1b0, 0x1b2, 0x1b7, 0x39b, 0x39a, 0x3ba,
    0x3b5, 0x3d6, 0x7d7, 0x3e4, 0x7d8, 0x7ea, 0xba,  0x7e8, 0x3a0, 0x1bd, 0x1b4, 0x38a,
    0x1c4, 0x392, 0x3aa, 0x3b0, 0x3bc, 0x3d7, 0x7d4, 0x7dc, 0x7db, 0x7d5, 0x7f0, 0xc1,
    0x7fb, 0x3c8, 0x3a3, 0x395, 0x39d, 0x3ac, 0x3ae, 0x3c5, 0x3d8, 0x3e2, 0x3e6, 0x7e4,
    0x7e7, 0x7e0, 0x7e9, 0x7f7, 0x190, 0x7f2, 0x393, 0x1be, 0x1c0, 0x394, 0x397, 0x3ad,
    0x3c3, 0x3c1, 0x3d2, 0x7da, 0x7d9, 0x7df, 0x7eb, 0x7f4, 0x7fa, 0x195, 0x7f8, 0x3bd,
    0x39c, 0x3ab, 0x3a8, 0x3b3, 0x3b9, 0x3d0, 0x3e3, 0x3e5, 0x7e2, 0x7de, 0x7ed, 0x7f1,
    0x7f9, 0x7fc, 0x193, 0xffd, 0x3dc, 0x3b6, 0x3c7, 0x3cc, 0x3cb, 0x3d9, 0x3da, 0x7d3,
    0x7e1, 0x7ee, 0x7ef, 0x7f5, 0x7f6, 0xffc, 0xfff, 0x19d, 0x1c2, 0xb5,  0xa1,  0x96,
    0x97,  0x95,  0x99,  0xa0,  0xa2,  0xac,  0xa9,  0xb1,  0xb3,  0xbb,  0xc0,  0x18f,
    0x4,
};
const spec_bits11 = [_]u8{
    4,  5,  6,  7,  8,  8,  9,  10, 10, 10, 11, 11, 12, 11, 12, 12, 10, 5,  4,  5,  6,  7,  7,  8,
    8,  9,  9,  9,  10, 10, 10, 10, 11, 8,  6,  5,  5,  6,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10,
    10, 10, 8,  7,  6,  6,  6,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10, 10, 10, 8,  8,  7,  7,  7,
    7,  8,  8,  8,  8,  9,  9,  9,  10, 10, 10, 10, 8,  8,  7,  7,  7,  7,  8,  8,  8,  9,  9,  9,
    9,  10, 10, 10, 10, 8,  9,  8,  8,  8,  8,  8,  8,  8,  9,  9,  9,  10, 10, 10, 10, 10, 8,  9,
    8,  8,  8,  8,  8,  8,  9,  9,  9,  10, 10, 10, 10, 10, 10, 8,  10, 9,  8,  8,  9,  9,  9,  9,
    9,  10, 10, 10, 10, 10, 10, 11, 8,  10, 9,  9,  9,  9,  9,  9,  9,  10, 10, 10, 10, 10, 10, 11,
    11, 8,  11, 9,  9,  9,  9,  9,  9,  10, 10, 10, 10, 10, 11, 10, 11, 11, 8,  11, 10, 9,  9,  10,
    9,  10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 8,  11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11,
    11, 11, 11, 11, 9,  11, 10, 9,  9,  10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 9,  11, 10,
    10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 9,  12, 10, 10, 10, 10, 10, 10, 10, 11,
    11, 11, 11, 11, 11, 12, 12, 9,  9,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  8,  9,
    5,
};
const sf_codes = [_]u32{
    0x3ffe8, 0x3ffe6, 0x3ffe7, 0x3ffe5, 0x7fff5, 0x7fff1, 0x7ffed, 0x7fff6,
    0x7ffee, 0x7ffef, 0x7fff0, 0x7fffc, 0x7fffd, 0x7ffff, 0x7fffe, 0x7fff7,
    0x7fff8, 0x7fffb, 0x7fff9, 0x3ffe4, 0x7fffa, 0x3ffe3, 0x1ffef, 0x1fff0,
    0xfff5,  0x1ffee, 0xfff2,  0xfff3,  0xfff4,  0xfff1,  0x7ff6,  0x7ff7,
    0x3ff9,  0x3ff5,  0x3ff7,  0x3ff3,  0x3ff6,  0x3ff2,  0x1ff7,  0x1ff5,
    0xff9,   0xff7,   0xff6,   0x7f9,   0xff4,   0x7f8,   0x3f9,   0x3f7,
    0x3f5,   0x1f8,   0x1f7,   0xfa,    0xf8,    0xf6,    0x79,    0x3a,
    0x38,    0x1a,    0xb,     0x4,     0x0,     0xa,     0xc,     0x1b,
    0x39,    0x3b,    0x78,    0x7a,    0xf7,    0xf9,    0x1f6,   0x1f9,
    0x3f4,   0x3f6,   0x3f8,   0x7f5,   0x7f4,   0x7f6,   0x7f7,   0xff5,
    0xff8,   0x1ff4,  0x1ff6,  0x1ff8,  0x3ff8,  0x3ff4,  0xfff0,  0x7ff4,
    0xfff6,  0x7ff5,  0x3ffe2, 0x7ffd9, 0x7ffda, 0x7ffdb, 0x7ffdc, 0x7ffdd,
    0x7ffde, 0x7ffd8, 0x7ffd2, 0x7ffd3, 0x7ffd4, 0x7ffd5, 0x7ffd6, 0x7fff2,
    0x7ffdf, 0x7ffe7, 0x7ffe8, 0x7ffe9, 0x7ffea, 0x7ffeb, 0x7ffe6, 0x7ffe0,
    0x7ffe1, 0x7ffe2, 0x7ffe3, 0x7ffe4, 0x7ffe5, 0x7ffd7, 0x7ffec, 0x7fff4,
    0x7fff3,
};
const sf_bits = [_]u8{
    18, 18, 18, 18, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 18, 19, 18, 17, 17,
    16, 17, 16, 16, 16, 16, 15, 15, 14, 14, 14, 14, 14, 14, 13, 13, 12, 12, 12, 11, 12, 11, 10, 10,
    10, 9,  9,  8,  8,  8,  7,  6,  6,  5,  4,  3,  1,  4,  4,  5,  6,  6,  7,  7,  8,  8,  9,  9,
    10, 10, 10, 11, 11, 11, 11, 12, 12, 13, 13, 13, 14, 14, 16, 15, 16, 15, 18, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19,
};
const num_swb_1024 = [_]u8{
    41, 41, 47, 49, 49, 51, 47, 47, 43, 43, 43, 40, 40,
};
const num_swb_128 = [_]u8{
    12, 12, 12, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15,
};
const tns_max_bands_1024 = [_]u8{
    31, 31, 34, 40, 42, 51, 46, 46, 42, 42, 42, 39, 39,
};
const tns_max_bands_128 = [_]u8{
    9, 9, 10, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14,
};
const swb_offset_1024_96 = [_]u16{
    0,   4,   8,   12,  16,  20,  24,  28,  32,  36,   40,  44,  48,  52,  56,  64,
    72,  80,  88,  96,  108, 120, 132, 144, 156, 172,  188, 212, 240, 276, 320, 384,
    448, 512, 576, 640, 704, 768, 832, 896, 960, 1024,
};
const swb_offset_1024_64 = [_]u16{
    0,   4,   8,   12,  16,  20,  24,  28,  32,  36,  40,  44,  48,  52,  56,  64,
    72,  80,  88,  100, 112, 124, 140, 156, 172, 192, 216, 240, 268, 304, 344, 384,
    424, 464, 504, 544, 584, 624, 664, 704, 744, 784, 824, 864, 904, 944, 984, 1024,
};
const swb_offset_1024_48 = [_]u16{
    0,   4,    8,   12,  16,  20,  24,  28,  32,  36,  40,  48,  56,  64,  72,  80,
    88,  96,   108, 120, 132, 144, 160, 176, 196, 216, 240, 264, 292, 320, 352, 384,
    416, 448,  480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896,
    928, 1024,
};
const swb_offset_1024_32 = [_]u16{
    0,   4,   8,   12,   16,  20,  24,  28,  32,  36,  40,  48,  56,  64,  72,  80,
    88,  96,  108, 120,  132, 144, 160, 176, 196, 216, 240, 264, 292, 320, 352, 384,
    416, 448, 480, 512,  544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896,
    928, 960, 992, 1024,
};
const swb_offset_1024_24 = [_]u16{
    0,   4,   8,   12,  16,  20,  24,  28,  32,  36,  40,  44,  52,  60,  68,  76,
    84,  92,  100, 108, 116, 124, 136, 148, 160, 172, 188, 204, 220, 240, 260, 284,
    308, 336, 364, 396, 432, 468, 508, 552, 600, 652, 704, 768, 832, 896, 960, 1024,
};
const swb_offset_1024_16 = [_]u16{
    0,   8,   16,  24,  32,  40,  48,  56,  64,  72,  80,  88,   100, 112, 124, 136,
    148, 160, 172, 184, 196, 212, 228, 244, 260, 280, 300, 320,  344, 368, 396, 424,
    456, 492, 532, 572, 616, 664, 716, 772, 832, 896, 960, 1024,
};
const swb_offset_1024_8 = [_]u16{
    0,   12,  24,  36,  48,  60,  72,  84,  96,   108, 120, 132, 144, 156, 172, 188,
    204, 220, 236, 252, 268, 288, 308, 328, 348,  372, 396, 420, 448, 476, 508, 544,
    580, 620, 664, 712, 764, 820, 880, 944, 1024,
};
const swb_offset_128_96 = [_]u16{
    0, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64, 92, 128,
};
const swb_offset_128_48 = [_]u16{
    0, 4, 8, 12, 16, 20, 28, 36, 44, 56, 68, 80, 96, 112, 128,
};
const swb_offset_128_24 = [_]u16{
    0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 64, 76, 92, 108, 128,
};
const swb_offset_128_16 = [_]u16{
    0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 60, 72, 88, 108, 128,
};
const swb_offset_128_8 = [_]u16{
    0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 60, 72, 88, 108, 128,
};
const tns_tmp2_map_0_3 = [_]f32{
    0.00000000, -0.43388373, -0.78183150, -0.97492790, 0.98480773, 0.86602539, 0.64278758, 0.34202015,
};
const tns_tmp2_map_0_4 = [_]f32{
    0.00000000, -0.20791170, -0.40673664, -0.58778524, -0.74314481, -0.86602539, -0.95105654, -0.99452192,
    0.99573416, 0.96182561,  0.89516330,  0.79801720,  0.67369562,  0.52643216,  0.36124167,  0.18374951,
};
const tns_tmp2_map_1_3 = [_]f32{
    0.00000000, -0.43388373, 0.64278758, 0.34202015,
};
const tns_tmp2_map_1_4 = [_]f32{
    0.00000000, -0.20791170, -0.40673664, -0.58778524, 0.67369562, 0.52643216, 0.36124167, 0.18374951,
};

// ---------------------------------------------------------------------------
// Tests. Reference PCM: libavcodec native `aac` decoder (ffmpeg 9.0.1,
// `ffmpeg -c:a aac -i clip -f f32le`), stored as int16 (x * 32768, every
// `stride`-th sample frame, header "AR16" u32 stride, u32 channels,
// u32 samples-per-channel) under testdata/aac/.
// ---------------------------------------------------------------------------

const testing = std.testing;

const TestClip = struct {
    name: []const u8,
    stream: []const u8,
    ref: []const u8,
    rate: u32,
    channels: u8,
};

fn clip(comptime name: []const u8, rate: u32, channels: u8) TestClip {
    return .{
        .name = name,
        .stream = @embedFile("testdata/aac/" ++ name ++ ".aac"),
        .ref = @embedFile("testdata/aac/" ++ name ++ ".r16"),
        .rate = rate,
        .channels = channels,
    };
}

const test_clips = [_]TestClip{
    clip("m44_speech_64k", 44100, 1),
    clip("s48_sweep_ms_128k", 48000, 2),
    clip("s48_noise_pns_is_48k", 48000, 2),
    clip("m32_clicks_tns_fast", 32000, 1),
    clip("m16_speech_32k", 16000, 1),
    clip("s22_clicks_noise_64k", 22050, 2),
    clip("m8_speech_16k", 8000, 1),
    clip("m11_clicks_24k", 11025, 1),
    clip("s24_sweep_64k", 24000, 2),
    clip("c51_mix_192k", 48000, 6),
    clip("s96_sweep_128k", 96000, 2),
    clip("m64_clicks_64k", 64000, 1),
    clip("s44_pce_96k", 44100, 2),
};

const tolerance: f32 = 1e-4;

const Cmp = struct { max_err: f32, snr_db: f64, compared: usize };

fn compareRef(ref: []const u8, pcm: []const f32, channels: usize) !Cmp {
    try testing.expectEqualSlices(u8, "AR16", ref[0..4]);
    const stride = std.mem.readInt(u32, ref[4..8], .little);
    const ch = std.mem.readInt(u32, ref[8..12], .little);
    const n = std.mem.readInt(u32, ref[12..16], .little);
    try testing.expectEqual(channels, ch);
    try testing.expectEqual(@as(usize, n) * ch, pcm.len);
    var max_err: f32 = 0;
    var sig: f64 = 0;
    var noise: f64 = 0;
    var p: usize = 16;
    var compared: usize = 0;
    var i: usize = 0;
    while (i < n) : (i += stride) {
        for (0..ch) |c| {
            const r = std.mem.readInt(i16, ref[p..][0..2], .little);
            p += 2;
            const mine = pcm[i * ch + c];
            const rf = @as(f32, @floatFromInt(r)) / 32768.0;
            // Saturated reference samples only bound the true value.
            if (r == 32767 and mine >= rf - tolerance) continue;
            if (r == -32768 and mine <= rf + tolerance) continue;
            const err = @abs(mine - rf);
            max_err = @max(max_err, err);
            sig += @as(f64, rf) * rf;
            noise += @as(f64, err) * err;
            compared += 1;
        }
    }
    try testing.expectEqual(ref.len, p);
    const snr = if (noise == 0) 999.0 else 10.0 * std.math.log10(sig / noise);
    return .{ .max_err = max_err, .snr_db = snr, .compared = compared };
}

fn decodeAdtsStream(gpa: std.mem.Allocator, d: *Decoder, data: []const u8, out: *std.ArrayList(f32)) !usize {
    var rest = data;
    var frames: usize = 0;
    while (try readAdtsFrame(rest)) |f| {
        _ = try d.decodeAdtsFrame(gpa, rest[0..f.len], out);
        rest = rest[f.len..];
        frames += 1;
    }
    return frames;
}

test "spectral and scalefactor codebooks are prefix-free with Kraft sum <= 1" {
    const Book = struct { codes: []const u32, lens: []const u8, size: usize };
    const books = [_]Book{
        .{ .codes = &widen(spec_codes1), .lens = &spec_bits1, .size = 81 },
        .{ .codes = &widen(spec_codes2), .lens = &spec_bits2, .size = 81 },
        .{ .codes = &widen(spec_codes3), .lens = &spec_bits3, .size = 81 },
        .{ .codes = &widen(spec_codes4), .lens = &spec_bits4, .size = 81 },
        .{ .codes = &widen(spec_codes5), .lens = &spec_bits5, .size = 81 },
        .{ .codes = &widen(spec_codes6), .lens = &spec_bits6, .size = 81 },
        .{ .codes = &widen(spec_codes7), .lens = &spec_bits7, .size = 64 },
        .{ .codes = &widen(spec_codes8), .lens = &spec_bits8, .size = 64 },
        .{ .codes = &widen(spec_codes9), .lens = &spec_bits9, .size = 169 },
        .{ .codes = &widen(spec_codes10), .lens = &spec_bits10, .size = 169 },
        .{ .codes = &widen(spec_codes11), .lens = &spec_bits11, .size = 289 },
        .{ .codes = &sf_codes, .lens = &sf_bits, .size = 121 },
    };
    for (books, 0..) |b, bi| {
        try testing.expectEqual(b.size, b.codes.len);
        try testing.expectEqual(b.size, b.lens.len);
        var kraft: u64 = 0; // in units of 2^-19
        for (b.codes, b.lens, 0..) |c, l, i| {
            try testing.expect(l >= 1 and l <= 19);
            try testing.expect(c < (@as(u32, 1) << @intCast(l)));
            kraft += @as(u64, 1) << @intCast(19 - l);
            for (b.codes, b.lens, 0..) |c2, l2, j| {
                if (i == j or l2 < l) continue;
                try testing.expect((c2 >> @intCast(l2 - l)) != c);
            }
        }
        try testing.expect(kraft <= (1 << 19));
        std.debug.print("codebook {s}{d}: {d} codes, Kraft sum = {d}/{d}\n", .{ if (bi == 11) "sf" else "", if (bi == 11) 0 else bi + 1, b.size, kraft, @as(u64, 1 << 19) });
        // Every codeword decodes to its own index through the lookup tables.
        const tab: []const VlcEntry = if (bi == 11) &sf_vlc else spec_vlcs[bi];
        for (b.codes, b.lens, 0..) |c, l, i| {
            var bytes = @as([8]u8, @splat(0));
            const v: u64 = @as(u64, c) << @intCast(64 - l);
            std.mem.writeInt(u64, &bytes, v, .big);
            var br = BitReader.init(&bytes);
            try testing.expectEqual(@as(u16, @intCast(i)), try readVlc(&br, tab));
            try testing.expectEqual(@as(usize, l), br.pos);
        }
    }
}

test "band tables are consistent" {
    for (0..13) |i| {
        const l = swb_offset_long[i];
        const s = swb_offset_short[i];
        try testing.expectEqual(@as(usize, num_swb_1024[i]) + 1, l.len);
        try testing.expectEqual(@as(usize, num_swb_128[i]) + 1, s.len);
        try testing.expectEqual(@as(u16, 1024), l[l.len - 1]);
        try testing.expectEqual(@as(u16, 128), s[s.len - 1]);
        for (1..l.len) |k| try testing.expect(l[k] > l[k - 1] and (l[k] - l[k - 1]) % 4 == 0);
        for (1..s.len) |k| try testing.expect(s[k] > s[k - 1] and (s[k] - s[k - 1]) % 4 == 0);
        try testing.expect(tns_max_bands_1024[i] <= num_swb_1024[i]);
        try testing.expect(tns_max_bands_128[i] <= num_swb_128[i]);
    }
}

test "FFT-based IMDCT matches the O(n^2) definition" {
    const gpa = testing.allocator;
    const t = try gpa.create(Tables);
    defer gpa.destroy(t);
    t.init();
    var prng = std.Random.DefaultPrng.init(1234);
    const rnd = prng.random();
    inline for (.{ 128, 1024 }) |M| {
        var x: [M]f32 = undefined;
        for (&x) |*v| v.* = rnd.float(f32) * 2 - 1;
        var y: [M]f32 = undefined;
        const scale: f64 = 1.0 / @as(f64, M) / 32768.0;
        if (M == 128) t.imdct_short.run(&x, &y) else t.imdct_long.run(&x, &y);
        var max_err: f64 = 0;
        var max_ref: f64 = 0;
        const n2: f64 = 2.0 * M;
        const n0: f64 = (@as(f64, M) + 1.0) / 2.0;
        for (0..M) |k| {
            var s: f64 = 0;
            const n: f64 = @as(f64, @floatFromInt(k)) + M / 2;
            for (0..M) |j| s += @as(f64, x[j]) * @cos(2.0 * std.math.pi / n2 * (n + n0) * (@as(f64, @floatFromInt(j)) + 0.5));
            s *= scale;
            max_err = @max(max_err, @abs(s - y[k]));
            max_ref = @max(max_ref, @abs(s));
        }
        std.debug.print("IMDCT M={d}: max rel err {e}\n", .{ M, max_err / max_ref });
        try testing.expect(max_err / max_ref < 1e-5);
    }
}

test "ADTS clips match ffmpeg's native aac decoder" {
    const gpa = testing.allocator;
    var total = Stats{};
    for (test_clips) |c| {
        const d = try gpa.create(Decoder);
        defer gpa.destroy(d);
        d.* = try Decoder.initFromAdts(c.stream);
        var out: std.ArrayList(f32) = .empty;
        defer out.deinit(gpa);
        const frames = try decodeAdtsStream(gpa, d, c.stream, &out);
        try testing.expectEqual(c.rate, d.sampleRate());
        try testing.expectEqual(c.channels, d.channels());
        try testing.expectEqual(frames * frame_len * c.channels, out.items.len);
        const r = try compareRef(c.ref, out.items, c.channels);
        std.debug.print("{s:<22} {d:>5} Hz {d} ch {d:>3} frames: max err {e:.3} SNR {d:.1} dB ({d} samples)\n", .{ c.name, c.rate, c.channels, frames, r.max_err, r.snr_db, r.compared });
        try testing.expect(r.max_err <= tolerance + 0.5 / 32768.0);
        const s = d.stats;
        for (0..16) |i| total.band_types[i] += s.band_types[i];
        total.short_frames += s.short_frames;
        total.start_stop_frames += s.start_stop_frames;
        total.kbd_frames += s.kbd_frames;
        total.ms_bands += s.ms_bands;
        total.is_bands += s.is_bands;
        total.pns_bands += s.pns_bands;
        total.tns_filters += s.tns_filters;
        total.pulses += s.pulses;
        total.escapes += s.escapes;
        total.pce_elements += s.pce_elements;
        total.fill_elements += s.fill_elements;
    }
    std.debug.print("coverage: band types {any}\n  short {d} start/stop {d} kbd {d} ms {d} is {d} pns {d} tns {d} pulses {d} escapes {d} pce {d} fil {d}\n", .{ total.band_types, total.short_frames, total.start_stop_frames, total.kbd_frames, total.ms_bands, total.is_bands, total.pns_bands, total.tns_filters, total.pulses, total.escapes, total.pce_elements, total.fill_elements });
    for (1..12) |b| try testing.expect(total.band_types[b] > 0);
    try testing.expect(total.band_types[noise_bt] > 0);
    try testing.expect(total.band_types[intensity_bt] + total.band_types[intensity_bt2] > 0);
    try testing.expect(total.short_frames > 0 and total.start_stop_frames > 0);
    try testing.expect(total.ms_bands > 0 and total.is_bands > 0 and total.pns_bands > 0);
    try testing.expect(total.tns_filters > 0 and total.escapes > 0 and total.pce_elements > 0);
}

/// Minimal MP4 walk for the test: AudioSpecificConfig + access units of the
/// first track.
const TestMp4 = struct {
    asc: []const u8 = &.{},
    sizes: []const u8 = &.{}, // stsz payload
    stco: []const u8 = &.{},
    co64: bool = false,
    stsc: []const u8 = &.{},

    fn walk(self: *TestMp4, data: []const u8) !void {
        var p: usize = 0;
        while (p + 8 <= data.len) {
            const size = std.mem.readInt(u32, data[p..][0..4], .big);
            const typ = data[p + 4 .. p + 8];
            if (size < 8 or p + size > data.len) return error.InvalidData;
            const body = data[p + 8 .. p + size];
            if (std.mem.eql(u8, typ, "moov") or std.mem.eql(u8, typ, "trak") or std.mem.eql(u8, typ, "mdia") or
                std.mem.eql(u8, typ, "minf") or std.mem.eql(u8, typ, "stbl"))
            {
                try self.walk(body);
            } else if (std.mem.eql(u8, typ, "stsd")) {
                try self.walk(body[8..]);
            } else if (std.mem.eql(u8, typ, "mp4a")) {
                try self.walk(body[28..]);
            } else if (std.mem.eql(u8, typ, "esds")) {
                self.asc = try findAsc(body[4..]);
            } else if (std.mem.eql(u8, typ, "stsz")) {
                self.sizes = body;
            } else if (std.mem.eql(u8, typ, "stco") or std.mem.eql(u8, typ, "co64")) {
                self.stco = body;
                self.co64 = typ[0] == 'c' and typ[1] == 'o';
            } else if (std.mem.eql(u8, typ, "stsc")) {
                self.stsc = body;
            }
            p += size;
        }
    }

    fn findAsc(d: []const u8) ![]const u8 {
        var p: usize = 0;
        while (p < d.len) {
            const tag = d[p];
            p += 1;
            var len: usize = 0;
            for (0..4) |_| {
                const b = d[p];
                p += 1;
                len = (len << 7) | (b & 0x7f);
                if (b & 0x80 == 0) break;
            }
            switch (tag) {
                3 => { // ES_Descriptor
                    const flags = d[p + 2];
                    p += 3;
                    if (flags & 0x80 != 0) p += 2;
                    if (flags & 0x40 != 0) p += 1 + d[p];
                    if (flags & 0x20 != 0) p += 2;
                },
                4 => p += 13, // DecoderConfigDescriptor header
                5 => return d[p .. p + len],
                else => p += len,
            }
        }
        return error.InvalidData;
    }
};

test "MP4 esds AudioSpecificConfig + raw access units" {
    const gpa = testing.allocator;
    const file = @embedFile("testdata/aac/s24_mp4.m4a");
    var m = TestMp4{};
    try m.walk(file);
    try testing.expect(m.asc.len >= 2);
    const d = try gpa.create(Decoder);
    defer gpa.destroy(d);
    d.* = try Decoder.initFromAsc(m.asc);
    try testing.expectEqual(@as(u32, 24000), d.sampleRate());
    try testing.expectEqual(@as(u8, 2), d.channels());
    const count = std.mem.readInt(u32, m.sizes[8..12], .big);
    const nchunks = std.mem.readInt(u32, m.stco[4..8], .big);
    const nstsc = std.mem.readInt(u32, m.stsc[4..8], .big);
    var out: std.ArrayList(f32) = .empty;
    defer out.deinit(gpa);
    var sample: usize = 0;
    for (0..nchunks) |chunk| {
        var off: usize = if (m.co64)
            @intCast(std.mem.readInt(u64, m.stco[8 + chunk * 8 ..][0..8], .big))
        else
            std.mem.readInt(u32, m.stco[8 + chunk * 4 ..][0..4], .big);
        var per: u32 = 0;
        for (0..nstsc) |e| {
            const first = std.mem.readInt(u32, m.stsc[8 + e * 12 ..][0..4], .big);
            if (first <= chunk + 1) per = std.mem.readInt(u32, m.stsc[8 + e * 12 + 4 ..][0..4], .big);
        }
        for (0..per) |_| {
            const sz = std.mem.readInt(u32, m.sizes[12 + sample * 4 ..][0..4], .big);
            _ = try d.decodeFrame(gpa, file[off .. off + sz], &out);
            off += sz;
            sample += 1;
        }
    }
    try testing.expectEqual(@as(usize, count), sample);
    const r = try compareRef(@embedFile("testdata/aac/s24_mp4.r16"), out.items, 2);
    std.debug.print("mp4 esds s24_mp4: {d} AUs, max err {e:.3} SNR {d:.1} dB\n", .{ sample, r.max_err, r.snr_db });
    try testing.expect(r.max_err <= tolerance + 0.5 / 32768.0);
}

const BitWriter = struct {
    buf: []u8,
    pos: usize = 0,
    fn put(self: *BitWriter, v: u32, n: usize) void {
        var i: usize = n;
        while (i > 0) {
            i -= 1;
            const b: u8 = @intCast((v >> @intCast(i)) & 1);
            self.buf[self.pos >> 3] |= b << @intCast(7 - (self.pos & 7));
            self.pos += 1;
        }
    }
};

test "implicit SBR fill payload: AAC-LC core decoded, sbr_ignored set" {
    const gpa = testing.allocator;
    const c = test_clips[0];
    const f = (try readAdtsFrame(c.stream)).?;
    const au = f.payload;
    // Locate the END element by decoding up to it.
    var br = BitReader.init(au);
    const ref_dec = try gpa.create(Decoder);
    defer gpa.destroy(ref_dec);
    ref_dec.* = try Decoder.initFromAdts(c.stream);
    var ref_out: std.ArrayList(f32) = .empty;
    defer ref_out.deinit(gpa);
    _ = try ref_dec.decodeFrame(gpa, au, &ref_out);
    const end_bit = ref_dec.last_end_bit;
    try testing.expect(end_bit + 3 <= au.len * 8);
    // Rebuild: original elements + FIL(EXT_SBR_DATA, 2 bytes) + END.
    var buf = @as([4096]u8, @splat(0));
    var w = BitWriter{ .buf = &buf };
    br.pos = 0;
    while (br.pos < end_bit) {
        const n: u6 = @intCast(@min(16, end_bit - br.pos));
        w.put(br.peek(n), n);
        br.pos += n;
    }
    w.put(6, 3); // ID_FIL
    w.put(2, 4); // count = 2 bytes
    w.put(13, 4); // EXT_SBR_DATA
    w.put(0xabc, 12);
    w.put(7, 3); // ID_END
    const new_au = buf[0 .. (w.pos + 7) / 8];
    const d = try gpa.create(Decoder);
    defer gpa.destroy(d);
    d.* = try Decoder.initFromAdts(c.stream);
    var out: std.ArrayList(f32) = .empty;
    defer out.deinit(gpa);
    try testing.expectEqual(@as(usize, 1024), try d.decodeFrame(gpa, new_au, &out));
    try testing.expect(d.sbr_ignored);
    try testing.expect(!ref_dec.sbr_ignored);
    try testing.expectEqualSlices(f32, ref_out.items, out.items);
}

test "AudioSpecificConfig parsing and unsupported features" {
    // AAC-LC 44.1 kHz stereo: 00010 0100 0010 0 0 0
    const lc = [_]u8{ 0x12, 0x10 };
    var d = try Decoder.initFromAsc(&lc);
    try testing.expectEqual(@as(u32, 44100), d.sampleRate());
    try testing.expectEqual(@as(u8, 2), d.channels());
    // Explicit rate 22000 Hz mono (sf index 15): 00010 1111 <24 bits> 0001 000
    var w_buf = @as([8]u8, @splat(0));
    var w = BitWriter{ .buf = &w_buf };
    w.put(2, 5);
    w.put(15, 4);
    w.put(22000, 24);
    w.put(1, 4);
    w.put(0, 3);
    d = try Decoder.initFromAsc(w_buf[0..5]);
    try testing.expectEqual(@as(u32, 22000), d.sampleRate());
    try testing.expectEqual(@as(u4, 7), d.sf_index);
    try testing.expectEqual(@as(u8, 1), d.channels());
    // Explicit HE-AAC (AOT 5) over an LC core 24 kHz stereo, ext rate 48 kHz.
    @memset(&w_buf, 0);
    w = .{ .buf = &w_buf };
    w.put(5, 5);
    w.put(6, 4);
    w.put(2, 4);
    w.put(3, 4);
    w.put(2, 5);
    w.put(0, 3);
    d = try Decoder.initFromAsc(w_buf[0..4]);
    try testing.expect(d.sbr_ignored and !d.ps_ignored);
    try testing.expectEqual(@as(u32, 24000), d.sampleRate());
    // LC with backward-compatible SBR+PS sync extension.
    @memset(&w_buf, 0);
    w = .{ .buf = &w_buf };
    w.put(2, 5);
    w.put(6, 4);
    w.put(1, 4);
    w.put(0, 3);
    w.put(0x2b7, 11);
    w.put(5, 5);
    w.put(1, 1);
    w.put(3, 4);
    w.put(0x548, 11);
    w.put(1, 1);
    d = try Decoder.initFromAsc(w_buf[0..7]);
    try testing.expect(d.sbr_ignored and d.ps_ignored);
    try testing.expectEqual(@as(u8, 1), d.channels());

    const Case = struct { aot: u32, cc: u32, flags: u32 };
    const cases = [_]Case{
        .{ .aot = 1, .cc = 2, .flags = 0 }, // Main
        .{ .aot = 3, .cc = 2, .flags = 0 }, // SSR
        .{ .aot = 4, .cc = 2, .flags = 0 }, // LTP
        .{ .aot = 17, .cc = 2, .flags = 0 }, // ER AAC-LC
        .{ .aot = 42, .cc = 2, .flags = 0 }, // USAC (escaped AOT)
        .{ .aot = 2, .cc = 2, .flags = 4 }, // 960-sample frames
        .{ .aot = 2, .cc = 7, .flags = 0 }, // 7.1
        .{ .aot = 2, .cc = 12, .flags = 0 },
    };
    for (cases) |cs| {
        @memset(&w_buf, 0);
        w = .{ .buf = &w_buf };
        if (cs.aot >= 32) {
            w.put(31, 5);
            w.put(cs.aot - 32, 6);
        } else w.put(cs.aot, 5);
        w.put(4, 4);
        w.put(cs.cc, 4);
        w.put(cs.flags, 3);
        try testing.expectError(error.Unsupported, Decoder.initFromAsc(w_buf[0..4]));
    }
    // ADTS headers with Main / SSR / LTP profiles or multiple raw blocks.
    const base = test_clips[0].stream[0..7].*;
    for ([_]u8{ 0, 2, 3 }) |prof| {
        var h = base;
        h[2] = (h[2] & 0x3f) | (prof << 6);
        try testing.expectError(error.Unsupported, Decoder.initFromAdts(&h));
    }
    var h2 = base;
    h2[6] |= 1;
    try testing.expectError(error.Unsupported, Decoder.initFromAdts(&h2));
    try testing.expectError(error.Truncated, readAdtsFrame(test_clips[0].stream[0..20]));
    try testing.expectError(error.InvalidData, readAdtsFrame("not adts"));
    // Output buffer too small.
    var small: [100]f32 = undefined;
    var dd = try Decoder.initFromAdts(test_clips[0].stream);
    const f = (try readAdtsFrame(test_clips[0].stream)).?;
    try testing.expectError(error.OutputTooSmall, dd.decodeFrameInto(f.payload, &small));
}

test "corrupt, truncated and random data never crash" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5eed);
    const rnd = prng.random();
    const d = try gpa.create(Decoder);
    defer gpa.destroy(d);
    var buf: [8192]f32 = undefined;
    var scratch: [4096]u8 = undefined;
    var errors: usize = 0;
    var ok: usize = 0;
    for (test_clips) |c| {
        for (0..9) |round_i| {
            const round = round_i % 3;
            d.* = try Decoder.initFromAdts(c.stream);
            var rest = c.stream;
            while (readAdtsFrame(rest) catch null) |f| {
                rest = rest[f.len..];
                const au = scratch[0..f.payload.len];
                @memcpy(au, f.payload);
                switch (round) {
                    0 => { // bit flips
                        const flips = 1 + rnd.uintLessThan(usize, 8);
                        for (0..flips) |_| {
                            const b = rnd.uintLessThan(usize, au.len * 8);
                            au[b >> 3] ^= @as(u8, 1) << @intCast(b & 7);
                        }
                    },
                    1 => {}, // truncation below
                    else => rnd.bytes(au), // garbage
                }
                const len = if (round == 1) rnd.uintLessThan(usize, au.len + 1) else au.len;
                if (d.decodeFrameInto(au[0..len], &buf)) |_| ok += 1 else |_| errors += 1;
            }
        }
    }
    // Every truncation point of one frame.
    const f = (try readAdtsFrame(test_clips[1].stream)).?;
    for (0..f.payload.len) |len| {
        d.* = try Decoder.initFromAdts(test_clips[1].stream);
        if (d.decodeFrameInto(f.payload[0..len], &buf)) |_| ok += 1 else |_| errors += 1;
    }
    // Random AudioSpecificConfigs and ADTS headers.
    for (0..20000) |_| {
        var asc: [8]u8 = undefined;
        rnd.bytes(&asc);
        const n = rnd.uintLessThan(usize, 9);
        if (Decoder.initFromAsc(asc[0..n])) |dec| {
            d.* = dec;
            var au: [64]u8 = undefined;
            rnd.bytes(&au);
            _ = d.decodeFrameInto(&au, &buf) catch {};
        } else |_| {}
        asc[0] = 0xff;
        asc[1] |= 0xf0;
        _ = readAdtsFrame(asc[0..n]) catch {};
    }
    std.debug.print("fuzz: {d} frames rejected, {d} decoded without error\n", .{ errors, ok });
}
