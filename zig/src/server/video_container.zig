//! Video files (MP4 / MOV) -> the clip representation of `video_group`: sampled frames as images, soundtrack as one
//! 16 kHz mono audio item. Frames of Motion-JPEG tracks stay JPEG (decoded on VCN); H.264 tracks are decoded in software.
const std = @import("std");
const mm = @import("multimodal_decode.zig");
const mp4 = @import("../media/mp4.zig");
const vg = @import("video_group.zig");
const aac = @import("../media/aac.zig");
const h264 = @import("../media/h264.zig");

pub const Options = struct {
    /// Source frame rate override for sources without a usable one (0 = use the container's).
    fps: f32 = 0,
    /// Interleave the soundtrack (HF `use_audio_in_video`).
    audio: bool = true,
    /// Allow VCN hardware JPEG defer for MJPEG tracks; false decodes to CPU RGB.
    allow_vcn_defer: bool = true,
};

pub fn isContainer(data: []const u8) bool {
    return mp4.looksLikeMp4(data);
}

fn isMjpeg(t: *const mp4.Track) bool {
    return t.is("jpeg") or t.is("mjpa") or t.is("mjpb") or t.is("MJPG");
}

/// Appends the clip's frames (and soundtrack) to `imgs_out`, with their markers to `prompt_out`.
pub fn append(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    opts: Options,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
) !void {
    var movie = mp4.parse(allocator, bytes) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.Unsupported => return error.UnsupportedMediaType,
        else => return error.InvalidMediaPayload,
    };
    defer movie.deinit();
    const v = movie.firstOf(.video) orelse return error.InvalidMediaPayload;
    const n = v.samples.len;
    var fps: f64 = v.fps();
    if (opts.fps > 0) fps = opts.fps;
    if (!(fps > 0 and std.math.isFinite(fps))) fps = vg.default_src_fps;

    const plan = try vg.planClip(allocator, n, fps, v.width, v.height);
    defer allocator.free(plan);

    const start = imgs_out.items.len;
    const clip_id: u32 = @intCast(start + 1);
    errdefer {
        for (imgs_out.items[start..]) |*im| im.deinit();
        imgs_out.shrinkRetainingCapacity(start);
    }
    if (isMjpeg(v)) {
        for (plan) |fi| {
            var img = mm.decodeImageBytesOpts(allocator, try movie.sampleBytes(v.samples[fi]), opts.allow_vcn_defer) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidMediaPayload,
            };
            img.clip = clip_id;
            img.clip_fps = @floatCast(fps);
            img.src_index = @intCast(fi);
            imgs_out.append(allocator, img) catch |e| {
                img.deinit();
                return e;
            };
            try prompt_out.appendSlice(allocator, "<|content_image|>");
        }
    } else if (try decodeCodecFrames(allocator, &movie, v, plan, fps, clip_id, imgs_out)) {
        for (plan) |_| try prompt_out.appendSlice(allocator, "<|content_image|>");
    } else return error.UnsupportedMediaType;

    if (opts.audio) {
        if (movie.firstOf(.audio)) |a| {
            if (try decodeSoundtrack(allocator, &movie, a)) |pcm| {
                imgs_out.append(allocator, .{ .allocator = allocator, .width = 0, .height = 0, .rgb = &.{}, .audio_f32 = pcm, .clip = clip_id }) catch |e| {
                    allocator.free(pcm);
                    return e;
                };
                try prompt_out.appendSlice(allocator, "<|content_audio|>");
            }
        }
    }
}

/// H.264 (and other software-decoded) tracks. Returns false when the codec has no decoder.
fn decodeCodecFrames(
    allocator: std.mem.Allocator,
    movie: *const mp4.Movie,
    v: *const mp4.Track,
    plan: []const usize,
    fps: f64,
    clip_id: u32,
    imgs_out: *std.ArrayList(mm.DecodedImage),
) !bool {
    if (!v.is("avc1") and !v.is("avc3")) return false;
    const dec = try allocator.create(h264.Decoder);
    defer allocator.destroy(dec);
    dec.* = h264.Decoder.init(allocator);
    defer dec.deinit();
    dec.initFromAvcC(v.extradata) catch return false;

    var st = Sampler{ .allocator = allocator, .plan = plan, .fps = fps, .clip_id = clip_id, .out = imgs_out };
    // Frames come out in display order; keep the ones the sampler picked (the plan is ascending).
    for (v.samples) |smp| {
        dec.decodeAvcSample(try movie.sampleBytes(smp)) catch |err| return codecErr(err);
        try st.drain(dec);
        if (st.done()) return true;
    }
    dec.flush() catch |err| return codecErr(err);
    try st.drain(dec);
    // A stream that ended early: repeat the last kept frame so the group count matches the plan.
    if (st.pi < plan.len) return error.InvalidMediaPayload;
    return true;
}

fn codecErr(err: anyerror) anyerror {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.Unsupported => error.UnsupportedMediaType,
        else => error.InvalidMediaPayload,
    };
}

const Sampler = struct {
    allocator: std.mem.Allocator,
    plan: []const usize,
    fps: f64,
    clip_id: u32,
    out: *std.ArrayList(mm.DecodedImage),
    k: usize = 0, // display index of the next frame
    pi: usize = 0, // next plan entry

    fn done(self: *const Sampler) bool {
        return self.pi >= self.plan.len;
    }

    fn drain(self: *Sampler, dec: *h264.Decoder) !void {
        while (dec.nextFrame()) |f| {
            defer self.k += 1;
            while (self.pi < self.plan.len and self.plan[self.pi] == self.k) : (self.pi += 1) {
                const rgb = try self.allocator.alloc(u8, @as(usize, f.width) * f.height * 3);
                errdefer self.allocator.free(rgb);
                f.toRgb(rgb) catch return error.InvalidMediaPayload;
                try self.out.append(self.allocator, .{
                    .allocator = self.allocator,
                    .width = f.width,
                    .height = f.height,
                    .rgb = rgb,
                    .clip = self.clip_id,
                    .clip_fps = @floatCast(self.fps),
                    .src_index = @intCast(self.plan[self.pi]),
                });
            }
        }
    }
};

/// Soundtrack as 16 kHz mono f32 (PCM or AAC-LC); error.UnsupportedMediaType for any other codec - the caller can
/// pass `use_audio_in_video: false` to serve the frames alone.
fn decodeSoundtrack(allocator: std.mem.Allocator, movie: *const mp4.Movie, a: *const mp4.Track) !?[]f32 {
    if (a.is("mp4a")) return try decodeAac(allocator, movie, a);
    var total: usize = 0;
    for (a.samples) |s| total += s.size;
    const raw = try allocator.alloc(u8, total);
    defer allocator.free(raw);
    var off: usize = 0;
    for (a.samples) |s| {
        const b = try movie.sampleBytes(s);
        @memcpy(raw[off .. off + b.len], b);
        off += b.len;
    }
    const pcm_codec = a.is("sowt") or a.is("twos") or a.is("in24") or a.is("in32") or a.is("fl32") or a.is("fl64") or a.is("lpcm") or a.is("raw ");
    if (!pcm_codec) return error.UnsupportedMediaType;
    var bits: u32 = if (a.bits != 0) a.bits else 16;
    var is_float = a.pcm_float;
    var big = a.pcm_big_endian;
    if (a.is("in24")) bits = 24 else if (a.is("in32")) bits = 32 else if (a.is("fl32")) {
        bits = 32;
        is_float = true;
    } else if (a.is("fl64")) {
        bits = 64;
        is_float = true;
    }
    if (a.is("in24") or a.is("in32")) big = true; // QuickTime 'in24'/'in32' are big-endian
    if (a.is("fl32") or a.is("fl64")) big = true;
    if (a.is("raw ")) bits = 8;
    return mm.pcmToMono16k(allocator, raw, is_float, bits, a.channels, a.sample_rate, big) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMediaPayload,
    };
}

fn decodeAac(allocator: std.mem.Allocator, movie: *const mp4.Movie, a: *const mp4.Track) !?[]f32 {
    const dec = try allocator.create(aac.Decoder); // ~150 KB of state
    defer allocator.destroy(dec);
    dec.* = aac.Decoder.initFromAsc(a.extradata) catch |e| {
        std.debug.print("[video] aac init error {s} asc_len={d}\n", .{ @errorName(e), a.extradata.len });
        return error.UnsupportedMediaType;
    };
    var pcm = std.ArrayList(f32).empty;
    defer pcm.deinit(allocator);
    for (a.samples) |s| {
        _ = dec.decodeFrame(allocator, try movie.sampleBytes(s), &pcm) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Unsupported => return error.UnsupportedMediaType,
            else => |e| {
                std.debug.print("[video] aac decode error {s}\n", .{@errorName(e)});
                return error.InvalidMediaPayload;
            },
        };
    }
    if (pcm.items.len == 0) return null;
    return mm.pcmToMono16k(allocator, std.mem.sliceAsBytes(pcm.items), true, 32, dec.channels(), dec.sampleRate(), false) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMediaPayload,
    };
}
