//! LFM3-Omni video prompts: frames of a clip are sampled like the HF `Lfm3VlVideoProcessor` (fps 2, 4..384 frames),
//! paired into temporal patches (two frames per vision sequence) and announced with `<t seconds>` tags:
//!   <|vision_start|> ( <t seconds> <|vision_start|> N x <|image|> <|vision_end|> )* <|vision_end|>
//! The per-group span tokens and N image tokens are added by the server's marker expansion; this module rewrites the
//! prompt text and turns the clip's frame images into group images (`second` = the clip's next sampled frame).
const std = @import("std");
const mm = @import("multimodal_decode.zig");
const prep = @import("../model/lfm3/image_prep.zig");
const audio = @import("../model/lfm3/audio.zig");

const image_marker = "<|content_image|>";
pub const audio_seg_marker = "<|content_audio_seg|>";
const audio_marker = "<|content_audio|>";
pub const target_fps: f64 = 2.0;
pub const default_src_fps: f64 = 24.0;
pub const min_frames: usize = 4;
pub const max_frames: usize = 384;
/// Image-token budget of one request (the engine's per-slot media buffer).
pub const max_media_tokens: usize = 4096;

/// Indices of the sampled frames: `num = clamp(int(n / fps * 2), 4, 384)` capped at n, evenly spaced and rounded.
pub fn sampleIndices(allocator: std.mem.Allocator, n: usize, src_fps: f64, cap_frames: usize) ![]usize {
    const raw: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(n)) / src_fps * target_fps));
    var num = @min(@min(@max(raw, min_frames), max_frames), n);
    num = @max(@min(num, cap_frames), 1);
    const out = try allocator.alloc(usize, num);
    for (out, 0..) |*o, i| {
        const t: f64 = if (num == 1) 0 else @as(f64, @floatFromInt(i)) * @as(f64, @floatFromInt(n - 1)) / @as(f64, @floatFromInt(num - 1));
        o.* = @intFromFloat(roundEven(t));
    }
    return out;
}

/// `<{ts:.1f} seconds>` as Python formats it: exact ties (x.25, x.75) round to even, everything else is correctly rounded.
fn fmtSeconds(buf: []u8, ts: f64) ![]const u8 {
    const q = ts * 4.0;
    if (q == @floor(q) and @mod(q, 2.0) == 1.0) {
        var t10: u64 = @intFromFloat(@floor(ts * 10.0));
        if (t10 % 2 == 1) t10 += 1;
        return std.fmt.bufPrint(buf, "<{d}.{d} seconds>", .{ t10 / 10, t10 % 10 });
    }
    return std.fmt.bufPrint(buf, "<{d:.1} seconds>", .{ts});
}

/// Source frame indices a clip of `n` frames at `fps` contributes (HF sampler, capped to the media token budget).
pub fn planClip(allocator: std.mem.Allocator, n: usize, fps: f64, width: u32, height: u32) ![]usize {
    const tpg = @max(prep.tokenCount(width, height), 1);
    return sampleIndices(allocator, n, if (fps > 0) fps else default_src_fps, @max(max_media_tokens / tpg, 1) * 2);
}

/// Audio tokens per second of the soundtrack encoder output (16 kHz, hop 160, stride 8).
fn audio_token_count(samples: usize) usize {
    return audio.tokenCount(samples);
}

pub const audio_tokens_per_second: f64 = 12.5;

/// Round half to even (numpy `round`, Python `round`).
pub fn roundEven(x: f64) f64 {
    const f = @floor(x);
    const d = x - f;
    if (d < 0.5) return f;
    if (d > 0.5) return f + 1.0;
    return if (@mod(f, 2.0) == 0.0) f else f + 1.0;
}

const Marker = struct { pos: usize, len: usize };

pub fn group(allocator: std.mem.Allocator, prompt: *std.ArrayList(u8), images: *std.ArrayList(mm.DecodedImage)) !void {
    var any = false;
    for (images.items) |im| if (im.clip != 0) {
        any = true;
        break;
    };
    if (!any) return;

    var markers = std.ArrayList(Marker).empty;
    defer markers.deinit(allocator);
    var at: usize = 0;
    while (at < prompt.items.len) {
        const a = std.mem.indexOfPos(u8, prompt.items, at, image_marker);
        const b = std.mem.indexOfPos(u8, prompt.items, at, audio_marker);
        const next: Marker = if (a != null and (b == null or a.? < b.?)) .{ .pos = a.?, .len = image_marker.len } else if (b) |bb| .{ .pos = bb, .len = audio_marker.len } else break;
        try markers.append(allocator, next);
        at = next.pos + next.len;
    }
    if (markers.items.len != images.items.len) return error.InvalidMediaPayload;

    var out_text = std.ArrayList(u8).empty;
    errdefer out_text.deinit(allocator);
    var out_imgs = std.ArrayList(mm.DecodedImage).empty;
    errdefer {
        for (out_imgs.items) |*im| im.deinit();
        out_imgs.deinit(allocator);
    }
    var copied: usize = 0;
    var k: usize = 0;
    while (k < images.items.len) {
        const clip = images.items[k].clip;
        if (clip == 0) {
            try out_imgs.append(allocator, images.items[k]);
            const o = &images.items[k]; // ownership moved: blank the original so an error path cannot free it twice
            o.rgb = &.{};
            o.jpeg_bytes = null;
            o.audio_f32 = null;
            o.second = null;
            k += 1;
            continue;
        }
        // the clip's frames: consecutive items of one clip whose markers touch, then optionally its soundtrack
        var e = k + 1;
        while (e < images.items.len and images.items[e].clip == clip and images.items[e].audio_f32 == null and markers.items[e].pos == markers.items[e - 1].pos + markers.items[e - 1].len) e += 1;
        const has_sound = e < images.items.len and images.items[e].clip == clip and images.items[e].audio_f32 != null and markers.items[e].pos == markers.items[e - 1].pos + markers.items[e - 1].len;
        const frames = images.items[k..e];
        const src_fps: f64 = if (frames[0].clip_fps > 0) frames[0].clip_fps else default_src_fps;
        const presampled = frames[0].src_index >= 0;
        var idx: []usize = undefined;
        if (presampled) {
            idx = try allocator.alloc(usize, frames.len);
            for (idx, 0..) |*o, i| o.* = i;
        } else {
            const tpg = @max(prep.tokenCount(frames[0].width, frames[0].height), 1);
            const cap_groups = @max(max_media_tokens / tpg, 1);
            idx = try sampleIndices(allocator, frames.len, src_fps, cap_groups * 2);
        }
        defer allocator.free(idx);
        // timestamps use the source frame numbers (a presampled clip carries them)
        const src_of = struct {
            fn srcOf(fr: []mm.DecodedImage, pre: bool, i: usize) f64 {
                return if (pre) @floatFromInt(fr[i].src_index) else @floatFromInt(i);
            }
        }.srcOf;
        // soundtrack token boundaries at each group's first frame (HF `_video_expansion`)
        var bounds: []usize = &.{};
        defer if (bounds.len > 0) allocator.free(bounds);
        var sound_item: ?mm.DecodedImage = null;
        var total_audio: usize = 0;
        if (has_sound) {
            sound_item = images.items[e];
            total_audio = audio_token_count(sound_item.?.audio_f32.?.len);
        }
        try out_text.appendSlice(allocator, prompt.items[copied..markers.items[k].pos]);
        try out_text.appendSlice(allocator, "<|vision_start|>");
        const groups = (idx.len + 1) / 2;
        if (has_sound) {
            bounds = try allocator.alloc(usize, groups + 1);
            bounds[0] = 0;
            bounds[groups] = total_audio;
            var gi: usize = 1;
            while (gi < groups) : (gi += 1) {
                const start = src_of(frames, presampled, idx[2 * gi]) / src_fps;
                bounds[gi] = @min(total_audio, @as(usize, @intFromFloat(roundEven(start / (1.0 / audio_tokens_per_second)))));
            }
            for (1..bounds.len) |bi| bounds[bi] = @max(bounds[bi], bounds[bi - 1]);
        }
        var owner_index: usize = std.math.maxInt(usize);
        var g: usize = 0;
        while (g < groups) : (g += 1) {
            const ia = idx[2 * g];
            const has_b = 2 * g + 1 < idx.len;
            const ib = if (has_b) idx[2 * g + 1] else ia;
            const ts = (src_of(frames, presampled, ia) + src_of(frames, presampled, ib)) / 2.0 / src_fps;
            var tag: [48]u8 = undefined;
            try out_text.appendSlice(allocator, try fmtSeconds(&tag, ts));
            try out_text.appendSlice(allocator, image_marker);
            var first = frames[ia];
            first.clip = 0;
            if (has_b) {
                const sec = try allocator.create(mm.DecodedImage);
                sec.* = frames[ib];
                sec.clip = 0;
                first.second = sec;
                frames[ib].rgb = &.{};
                frames[ib].jpeg_bytes = null;
                frames[ib].second = null;
            }
            frames[ia].rgb = &.{};
            frames[ia].jpeg_bytes = null;
            try out_imgs.append(allocator, first);
            if (has_sound and bounds[g + 1] > bounds[g]) {
                try out_text.appendSlice(allocator, audio_seg_marker);
                var seg = mm.DecodedImage{ .allocator = allocator, .width = 0, .height = 0, .rgb = &.{}, .is_seg = true, .audio_tokens = @intCast(bounds[g + 1] - bounds[g]), .audio_start = @intCast(bounds[g]) };
                if (owner_index == std.math.maxInt(usize)) {
                    owner_index = out_imgs.items.len;
                    seg.audio_f32 = sound_item.?.audio_f32; // ownership moves to the first segment
                    images.items[e].audio_f32 = null;
                }
                seg.audio_owner = @intCast(owner_index);
                try out_imgs.append(allocator, seg);
            }
        }
        try out_text.appendSlice(allocator, "<|vision_end|>");
        copied = markers.items[if (has_sound) e else e - 1].pos + markers.items[if (has_sound) e else e - 1].len;
        for (frames) |*f| f.deinit(); // unsampled frames (moved ones were blanked above)
        if (has_sound) images.items[e].deinit(); // a soundtrack without any segment is dropped here
        k = if (has_sound) e + 1 else e;
    }
    try out_text.appendSlice(allocator, prompt.items[copied..]);

    images.clearRetainingCapacity();
    images.deinit(allocator);
    prompt.deinit(allocator);
    prompt.* = out_text;
    images.* = out_imgs;
}

test "sampleIndices follows the HF sampler" {
    const a = std.testing.allocator;
    // 10 s at 30 fps -> 300 frames -> 20 samples, first and last kept
    const idx = try sampleIndices(a, 300, 30, 100);
    defer a.free(idx);
    try std.testing.expectEqual(@as(usize, 20), idx.len);
    try std.testing.expectEqual(@as(usize, 0), idx[0]);
    try std.testing.expectEqual(@as(usize, 299), idx[19]);
    // short clip: at least 4 frames, at most n
    const s = try sampleIndices(a, 6, 24, 100);
    defer a.free(s);
    try std.testing.expectEqual(@as(usize, 4), s.len);
    const t = try sampleIndices(a, 2, 24, 100);
    defer a.free(t);
    try std.testing.expectEqual(@as(usize, 2), t.len);
}

test "group pairs sampled frames and tags timestamps" {
    const a = std.testing.allocator;
    var prompt = std.ArrayList(u8).empty;
    try prompt.appendSlice(a, "hi ");
    var imgs = std.ArrayList(mm.DecodedImage).empty;
    for (0..8) |i| {
        const rgb = try a.alloc(u8, 64 * 64 * 3);
        @memset(rgb, @intCast(i));
        try imgs.append(a, .{ .allocator = a, .width = 64, .height = 64, .rgb = rgb, .clip = 1, .clip_fps = 4 });
        try prompt.appendSlice(a, image_marker);
    }
    try prompt.appendSlice(a, " what?");
    try group(a, &prompt, &imgs);
    defer {
        for (imgs.items) |*im| im.deinit();
        imgs.deinit(a);
        prompt.deinit(a);
    }
    // 8 frames at 4 fps = 2 s -> 4 samples (min) -> 2 groups of 2 frames, timestamps are pair midpoints
    try std.testing.expectEqual(@as(usize, 2), imgs.items.len);
    try std.testing.expect(imgs.items[0].second != null);
    try std.testing.expectEqualStrings("hi <|vision_start|><0.2 seconds><|content_image|><1.5 seconds><|content_image|><|vision_end|> what?", prompt.items);
}
