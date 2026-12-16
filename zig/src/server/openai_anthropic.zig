const std = @import("std");
const util = @import("util");
const model_config = @import("../loader/model_config.zig");
const mm = @import("multimodal_decode.zig");
const video_group = @import("video_group.zig");
const video_container = @import("video_container.zig");
const vcn = @import("../hal/vcn.zig");
const telemetry = @import("../gpu/telemetry.zig");

pub const SamplingParams = util.sampling.SamplingParams;
pub const ChatTemplate = model_config.ChatTemplateKind;

pub const RouteKind = enum {
    health,
    models,
    metrics,
    debug_profile,
    completions,
    chat_completions,
    anthropic_messages,
    not_found,
};

pub const EngineMetricsSnapshot = struct {
    active_requests: usize = 0,
    waiting_requests: usize = 0,
    max_active_seqs: usize = 8,
    tp_world: u32 = 1,
    kv_blocks_free: usize = 0,
    kv_blocks_total: usize = 0,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_megakernel_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_vision_calls: u64 = 0,
    total_vcn_decodes: u64 = 0,
    total_preemptions: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_ragged_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
};

pub const ServerMetricsSnapshot = struct {
    engine: EngineMetricsSnapshot = .{},
    active_connections: usize = 0,
    http_err_400: u64 = 0,
    http_err_413: u64 = 0,
    http_err_422: u64 = 0,
    http_err_500: u64 = 0,
    gpu_telemetry: ?telemetry.TelemetrySnapshot = null,
};

pub const ParsedApiRequest = struct {
    allocator: std.mem.Allocator,
    route: RouteKind,
    model_name: []u8,
    prompt_text: []u8,
    images: []mm.DecodedImage,
    sampling: SamplingParams,
    include_usage: bool = false,

    pub fn deinit(self: *ParsedApiRequest) void {
        self.allocator.free(self.model_name);
        self.allocator.free(self.prompt_text);
        for (self.images) |*img| img.deinit();
        self.allocator.free(self.images);
    }
};

pub fn matchRoute(method: []const u8, target: []const u8) RouteKind {
    const q = std.mem.indexOfScalar(u8, target, '?') orelse target.len;
    const path = target[0..q];
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/health")) return .health;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/v1/models")) return .models;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/metrics")) return .metrics;
    if (std.mem.eql(u8, method, "GET") and std.mem.eql(u8, path, "/debug/profile")) return .debug_profile;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/completions")) return .completions;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/chat/completions")) return .chat_completions;
    if (std.mem.eql(u8, method, "POST") and std.mem.eql(u8, path, "/v1/messages")) return .anthropic_messages;
    return .not_found;
}

fn jsonFloat(v: std.json.Value) ?f32 {
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

/// Decode a base64 WAV clip into an audio item and add its `<|content_audio|>` marker.
fn appendAudioBase64(
    allocator: std.mem.Allocator,
    b64: []const u8,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
) !void {
    const raw = mm.decodeBase64(allocator, b64) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMediaPayload,
    };
    defer allocator.free(raw);
    const pcm = mm.decodeWav(allocator, raw) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMediaPayload,
    };
    errdefer allocator.free(pcm);
    try imgs_out.append(allocator, .{ .allocator = allocator, .width = 0, .height = 0, .rgb = &.{}, .audio_f32 = pcm });
    try prompt_out.appendSlice(allocator, "<|content_audio|>");
}

/// Options of a `video` / `video_url` content part.
const VideoOpts = struct { fps: f32 = 0, audio: bool = true, container: bool = false };

/// `container`: video files are only understood by templates that group frames (LFM3); `audio` follows the soundtrack flag.
fn videoOpts(template: ChatTemplate, obj: std.json.ObjectMap) VideoOpts {
    var o = VideoOpts{ .fps = jsonFps(obj.get("fps")), .container = template == .lfm3 };
    if (obj.get("use_audio_in_video")) |v| if (v == .bool) {
        o.audio = v.bool;
    };
    return o;
}

/// Marks the images appended since `start` as frames of one video clip (grouped later for models that pair frames).
fn tagClip(imgs_out: *std.ArrayList(mm.DecodedImage), start: usize, fps: f32) void {
    for (imgs_out.items[start..]) |*im| {
        im.clip = @intCast(start + 1);
        im.clip_fps = fps;
    }
}

fn jsonFps(v: ?std.json.Value) f32 {
    const x = v orelse return 0;
    return if (jsonFloat(x)) |f| @floatCast(@max(f, 0)) else 0;
}

fn appendImageDataUri(
    allocator: std.mem.Allocator,
    uri: []const u8,
    vopts: VideoOpts,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    if (uri.len == 0) return error.InvalidDataUri;
    if (!opts.supports_vision) return error.VisionNotSupportedYet;
    if (std.mem.startsWith(u8, uri, "data:video/x-motion-jpeg") or std.mem.startsWith(u8, uri, "data:video/mjpeg")) {
        const raw = mm.parseDataUri(allocator, uri) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidMediaPayload,
        };
        defer allocator.free(raw);
        // `data:video/x-motion-jpeg;fps=30;base64,...`: the clip's source frame rate (enables long clips + timestamps)
        const header = uri[0 .. std.mem.indexOfScalar(u8, uri, ',') orelse uri.len];
        var fps: f32 = 0;
        if (std.mem.indexOf(u8, header, "fps=")) |p| {
            const tail = header[p + 4 ..];
            const e = std.mem.indexOfScalar(u8, tail, ';') orelse tail.len;
            fps = std.fmt.parseFloat(f32, tail[0..e]) catch 0;
        }
        if (vopts.fps > 0) fps = vopts.fps;
        const frames = try vcn.splitMjpegFrames(allocator, raw, if (fps > 0) 1200 else 32);
        defer allocator.free(frames);
        if (frames.len == 0) return error.InvalidMediaPayload;
        const start = imgs_out.items.len;
        defer tagClip(imgs_out, start, fps);
        if (vopts.container) {
            // Subsample MJPEG frame slices before JPEG decoding so clipped frames are skipped.
            const jinfo = vcn.parseJpegHeader(frames[0]) catch return error.InvalidMediaPayload;
            const plan = try video_group.planClip(allocator, frames.len, fps, jinfo.width, jinfo.height);
            defer allocator.free(plan);
            for (plan) |fi| {
                var img = mm.decodeImageBytesOpts(allocator, frames[fi], opts.allow_vcn_defer) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidMediaPayload,
                };
                img.src_index = @intCast(fi);
                try imgs_out.append(allocator, img);
                try prompt_out.appendSlice(allocator, "<|content_image|>");
            }
        } else {
            for (frames) |frame| {
                const img = mm.decodeImageBytesOpts(allocator, frame, opts.allow_vcn_defer) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidMediaPayload,
                };
                try imgs_out.append(allocator, img);
                try prompt_out.appendSlice(allocator, "<|content_image|>");
            }
        }
        return;
    }
    const is_video_uri = std.mem.startsWith(u8, uri, "data:video/");
    if (is_video_uri and !(std.mem.startsWith(u8, uri, "data:video/mp4") or std.mem.startsWith(u8, uri, "data:video/quicktime") or std.mem.startsWith(u8, uri, "data:video/x-m4v"))) return error.UnsupportedMediaType;
    const raw = mm.parseDataUri(allocator, uri) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidMediaPayload,
    };
    defer allocator.free(raw);
    if (is_video_uri) {
        if (!vopts.container or !video_container.isContainer(raw)) return error.UnsupportedMediaType;
        try video_container.append(allocator, raw, .{ .fps = vopts.fps, .audio = vopts.audio, .allow_vcn_defer = opts.allow_vcn_defer }, prompt_out, imgs_out);
        return;
    }
    const img = mm.decodeImageBytesOpts(allocator, raw, opts.allow_vcn_defer) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.UnsupportedImageFormat,
        error.UnsupportedPpm,
        error.UnsupportedBmp,
        error.UnsupportedPng,
        => return error.InvalidMediaPayload,
        else => return error.InvalidMediaPayload,
    };
    try imgs_out.append(allocator, img);
    try prompt_out.appendSlice(allocator, "<|content_image|>");
}

fn appendMediaFramesFromArray(
    allocator: std.mem.Allocator,
    items: []const std.json.Value,
    fps: f32,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    const start = imgs_out.items.len;
    defer tagClip(imgs_out, start, fps);
    for (items) |fv| {
        const uri: []const u8 = switch (fv) {
            .string => |s| s,
            .object => |fo| if (fo.get("url")) |uv| (if (uv == .string) uv.string else "") else "",
            else => "",
        };
        try appendImageDataUri(allocator, uri, .{}, prompt_out, imgs_out, opts);
    }
}

fn appendContentValue(
    allocator: std.mem.Allocator,
    val: std.json.Value,
    prompt_out: *std.ArrayList(u8),
    imgs_out: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    switch (val) {
        .string => |s| try prompt_out.appendSlice(allocator, s),
        .array => |arr| {
            for (arr.items) |part| {
                const obj = switch (part) {
                    .object => |o| o,
                    else => continue,
                };
                const ptype = if (obj.get("type")) |tv| switch (tv) {
                    .string => |s| s,
                    else => "",
                } else "";

                if (std.mem.eql(u8, ptype, "text")) {
                    if (obj.get("text")) |tx| {
                        if (tx == .string) try prompt_out.appendSlice(allocator, tx.string);
                    }
                } else if (std.mem.eql(u8, ptype, "image_url")) {
                    const iu = obj.get("image_url") orelse return error.InvalidDataUri;
                    const url = switch (iu) {
                        .object => |io| if (io.get("url")) |uv| (if (uv == .string) uv.string else "") else "",
                        .string => |s| s,
                        else => "",
                    };
                    try appendImageDataUri(allocator, url, .{}, prompt_out, imgs_out, opts);
                } else if (std.mem.eql(u8, ptype, "input_audio")) {
                    // OpenAI: {"type":"input_audio","input_audio":{"data":"<base64>","format":"wav"}}
                    if (obj.get("input_audio")) |ia| {
                        if (ia == .object) {
                            if (ia.object.get("data")) |dv| {
                                if (dv == .string) try appendAudioBase64(allocator, dv.string, prompt_out, imgs_out);
                            }
                        }
                    }
                } else if (std.mem.eql(u8, ptype, "audio_url")) {
                    if (obj.get("audio_url")) |au| {
                        const url = switch (au) {
                            .object => |ao| if (ao.get("url")) |uv| (if (uv == .string) uv.string else "") else "",
                            .string => |s| s,
                            else => "",
                        };
                        const comma = std.mem.indexOfScalar(u8, url, ',') orelse return error.InvalidMediaPayload;
                        if (!std.mem.startsWith(u8, url, "data:audio/")) return error.UnsupportedMediaType;
                        try appendAudioBase64(allocator, url[comma + 1 ..], prompt_out, imgs_out);
                    }
                } else if (std.mem.eql(u8, ptype, "video_url")) {
                    if (!opts.supports_vision) return error.VisionNotSupportedYet;
                    if (obj.get("video_url")) |vu| {
                        switch (vu) {
                            .string => |s| try appendImageDataUri(allocator, s, videoOpts(opts.template, obj), prompt_out, imgs_out, opts),
                            .object => |vo| {
                                if (vo.get("frames")) |fv| {
                                    if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                                    try appendMediaFramesFromArray(allocator, fv.array.items, jsonFps(vo.get("fps")), prompt_out, imgs_out, opts);
                                } else if (vo.get("url")) |uv| {
                                    if (uv != .string) return error.InvalidDataUri;
                                    try appendImageDataUri(allocator, uv.string, videoOpts(opts.template, vo), prompt_out, imgs_out, opts);
                                } else return error.InvalidDataUri;
                            },
                            else => return error.InvalidDataUri,
                        }
                    } else if (obj.get("frames")) |fv| {
                        if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                        try appendMediaFramesFromArray(allocator, fv.array.items, jsonFps(obj.get("fps")), prompt_out, imgs_out, opts);
                    } else return error.InvalidDataUri;
                } else if (std.mem.eql(u8, ptype, "video")) {
                    if (!opts.supports_vision) return error.VisionNotSupportedYet;
                    if (obj.get("frames")) |fv| {
                        if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                        try appendMediaFramesFromArray(allocator, fv.array.items, jsonFps(obj.get("fps")), prompt_out, imgs_out, opts);
                    } else if (obj.get("video")) |vv| {
                        switch (vv) {
                            .string => |s| try appendImageDataUri(allocator, s, videoOpts(opts.template, obj), prompt_out, imgs_out, opts),
                            .array => |va| try appendMediaFramesFromArray(allocator, va.items, jsonFps(obj.get("fps")), prompt_out, imgs_out, opts),
                            .object => |vo| {
                                if (vo.get("frames")) |fv| {
                                    if (fv != .array or fv.array.items.len == 0) return error.InvalidDataUri;
                                    try appendMediaFramesFromArray(allocator, fv.array.items, jsonFps(vo.get("fps")), prompt_out, imgs_out, opts);
                                } else if (vo.get("url")) |uv| {
                                    if (uv != .string) return error.InvalidDataUri;
                                    try appendImageDataUri(allocator, uv.string, videoOpts(opts.template, vo), prompt_out, imgs_out, opts);
                                } else return error.InvalidDataUri;
                            },
                            else => return error.InvalidDataUri,
                        }
                    } else return error.InvalidDataUri;
                } else if (std.mem.eql(u8, ptype, "image")) {
                    if (!opts.supports_vision) return error.VisionNotSupportedYet;
                    const src_v = obj.get("source") orelse return error.InvalidDataUri;
                    const src_obj = switch (src_v) {
                        .object => |o| o,
                        else => return error.InvalidDataUri,
                    };
                    if (src_obj.get("type")) |stv| {
                        if (stv != .string or !std.mem.eql(u8, stv.string, "base64")) return error.InvalidDataUri;
                    }
                    const dv = src_obj.get("data") orelse return error.InvalidDataUri;
                    if (dv != .string or dv.string.len == 0) return error.InvalidDataUri;
                    const raw = mm.decodeBase64(allocator, dv.string) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    defer allocator.free(raw);
                    const img = mm.decodeImageBytesOpts(allocator, raw, opts.allow_vcn_defer) catch |err| switch (err) {
                        error.OutOfMemory => return error.OutOfMemory,
                        else => return error.InvalidMediaPayload,
                    };
                    try imgs_out.append(allocator, img);
                    try prompt_out.appendSlice(allocator, "<|content_image|>");
                }
            }
        },
        else => {},
    }
}

fn appendChatTurn(
    allocator: std.mem.Allocator,
    prompt: *std.ArrayList(u8),
    role: []const u8,
    content_val: ?std.json.Value,
    images: *std.ArrayList(mm.DecodedImage),
    opts: ParseOpts,
) !void {
    const start_tag = switch (opts.template) {
        .inkling2 => "<|start|>",
        .chatml, .lfm3 => "<|im_start|>",
    };
    const end_tag = switch (opts.template) {
        .inkling2 => "<|end|>\n",
        .chatml, .lfm3 => "<|im_end|>\n",
    };
    try prompt.appendSlice(allocator, start_tag);
    try prompt.appendSlice(allocator, role);
    try prompt.append(allocator, '\n');
    if (content_val) |cv| {
        try appendContentValue(allocator, cv, prompt, images, opts);
    }
    try prompt.appendSlice(allocator, end_tag);
}

fn appendChatAssistantPrefix(allocator: std.mem.Allocator, prompt: *std.ArrayList(u8), template: ChatTemplate) !void {
    try prompt.appendSlice(allocator, switch (template) {
        .inkling2 => "<|start|>assistant\n",
        .chatml => "<|im_start|>assistant\n",
        // LFM3 is non-reasoning: every assistant turn opens with an empty think block.
        .lfm3 => "<|im_start|>assistant\n<think></think>",
    });
}

/// Text emitted once before the first turn (LFM3's template starts with the BOS token).
fn appendChatPromptPrefix(allocator: std.mem.Allocator, prompt: *std.ArrayList(u8), template: ChatTemplate) !void {
    if (template == .lfm3) try prompt.appendSlice(allocator, "<|startoftext|>");
}

pub const ParseOpts = struct {
    template: ChatTemplate = .inkling2,
    allow_vcn_defer: bool = true,
    supports_vision: bool = true,
};

pub fn parseApiRequest(allocator: std.mem.Allocator, method: []const u8, target: []const u8, body: []const u8) !ParsedApiRequest {
    return parseApiRequestWithOpts(allocator, method, target, body, "inkling-2-mini", .{});
}

pub fn parseApiRequestWithDefault(
    allocator: std.mem.Allocator,
    method: []const u8,
    target: []const u8,
    body: []const u8,
    default_model_name: []const u8,
) !ParsedApiRequest {
    return parseApiRequestWithOpts(allocator, method, target, body, default_model_name, .{});
}

pub fn parseApiRequestWithTemplate(
    allocator: std.mem.Allocator,
    method: []const u8,
    target: []const u8,
    body: []const u8,
    default_model_name: []const u8,
    template: ChatTemplate,
) !ParsedApiRequest {
    return parseApiRequestWithOpts(allocator, method, target, body, default_model_name, .{ .template = template });
}

pub fn parseApiRequestWithOpts(
    allocator: std.mem.Allocator,
    method: []const u8,
    target: []const u8,
    body: []const u8,
    default_model_name: []const u8,
    opts: ParseOpts,
) !ParsedApiRequest {
    const template = opts.template;
    const route = matchRoute(method, target);
    var model_name: []u8 = try allocator.dupe(u8, default_model_name);
    errdefer allocator.free(model_name);

    var prompt = std.ArrayList(u8).empty;
    errdefer prompt.deinit(allocator);
    var images = std.ArrayList(mm.DecodedImage).empty;
    errdefer {
        for (images.items) |*im| im.deinit();
        images.deinit(allocator);
    }

    var sampling = SamplingParams{ .seed = 0x1234_5678_9ABC_DEF0 };
    var include_usage = false;
    if (route == .health or route == .models or route == .metrics or route == .debug_profile or route == .not_found or body.len == 0) {
        return .{
            .allocator = allocator,
            .route = route,
            .model_name = model_name,
            .prompt_text = try prompt.toOwnedSlice(allocator),
            .images = try images.toOwnedSlice(allocator),
            .sampling = sampling,
            .include_usage = include_usage,
        };
    }

    var parse_arena = std.heap.ArenaAllocator.init(allocator);
    defer parse_arena.deinit();
    const parsed = std.json.parseFromSlice(std.json.Value, parse_arena.allocator(), body, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidJsonBody,
    };
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidJsonBody,
    };

    if (root.get("model")) |mv| {
        if (mv == .string) {
            allocator.free(model_name);
            model_name = try allocator.dupe(u8, mv.string);
        }
    }
    if (root.get("max_tokens")) |mt| {
        if (mt == .integer and mt.integer > 0) sampling.max_tokens = @intCast(mt.integer);
    } else if (root.get("max_completion_tokens")) |mt2| {
        if (mt2 == .integer and mt2.integer > 0) sampling.max_tokens = @intCast(mt2.integer);
    }
    if (root.get("temperature")) |tv| {
        if (jsonFloat(tv)) |f| sampling.temperature = @max(f, 0.0);
    }
    if (root.get("top_p")) |pv| {
        if (jsonFloat(pv)) |f| sampling.top_p = std.math.clamp(f, 0.0, 1.0);
    }
    if (root.get("top_k")) |kv| {
        if (kv == .integer and kv.integer >= 0) sampling.top_k = @intCast(kv.integer);
    }
    if (root.get("seed")) |sv| {
        if (sv == .integer) sampling.seed = @bitCast(sv.integer);
    }
    if (root.get("stream")) |stv| {
        if (stv == .bool) sampling.stream = stv.bool;
    }
    if (root.get("stream_options")) |sov| {
        if (sov == .object) {
            if (sov.object.get("include_usage")) |iuv| {
                if (iuv == .bool) include_usage = iuv.bool;
            }
        }
    }

    switch (route) {
        .completions => {
            if (root.get("prompt")) |pv| {
                if (pv == .string) {
                    try prompt.appendSlice(allocator, pv.string);
                } else if (pv == .array and pv.array.items.len > 0) {
                    if (pv.array.items[0] == .string) try prompt.appendSlice(allocator, pv.array.items[0].string);
                }
            }
        },
        .chat_completions => {
            try appendChatPromptPrefix(allocator, &prompt, template);
            // Speech output (LFM3-Omni): `modalities` ["text","audio"] = interleaved, ["audio"] = TTS; the system prompt
            // and an opening marker token select the mode (modeling_lfm3_omni `generate`).
            var speech_sys: []const u8 = "";
            var speech_marker: []const u8 = "";
            if (template == .lfm3) {
                if (root.get("modalities")) |mv| if (mv == .array) {
                    var has_audio = false;
                    var has_text = false;
                    for (mv.array.items) |it| if (it == .string) {
                        if (std.mem.eql(u8, it.string, "audio")) has_audio = true;
                        if (std.mem.eql(u8, it.string, "text")) has_text = true;
                    };
                    if (has_audio) {
                        sampling.speech = if (has_text) 1 else 2;
                        var male = false;
                        if (root.get("audio")) |av| if (av == .object) if (av.object.get("voice")) |vv| if (vv == .string) {
                            male = std.mem.indexOf(u8, vv.string, "male") != null and std.mem.indexOf(u8, vv.string, "female") == null;
                        };
                        speech_sys = if (has_text) "Respond with interleaved text and audio." else if (male) "Perform TTS in American English using a male voice." else "Perform TTS in American English using a female voice.";
                        speech_marker = if (has_text) "<|mixed_start|>" else "<|audio_start|>";
                    }
                };
            }
            if (root.get("messages")) |msgs_v| {
                if (msgs_v == .array) {
                    var first = true;
                    for (msgs_v.array.items) |msg_v| {
                        const m_obj = switch (msg_v) {
                            .object => |o| o,
                            else => continue,
                        };
                        const role = if (m_obj.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                        if (first and speech_sys.len > 0) {
                            if (std.mem.eql(u8, role, "system") and m_obj.get("content") != null and m_obj.get("content").? == .string) {
                                try prompt.appendSlice(allocator, "<|im_start|>system\n");
                                try prompt.appendSlice(allocator, m_obj.get("content").?.string);
                                try prompt.append(allocator, '\n');
                                try prompt.appendSlice(allocator, speech_sys);
                                try prompt.appendSlice(allocator, "<|im_end|>\n");
                                first = false;
                                continue;
                            }
                            try prompt.appendSlice(allocator, "<|im_start|>system\n");
                            try prompt.appendSlice(allocator, speech_sys);
                            try prompt.appendSlice(allocator, "<|im_end|>\n");
                        }
                        first = false;
                        try appendChatTurn(allocator, &prompt, role, m_obj.get("content"), &images, opts);
                    }
                    try appendChatAssistantPrefix(allocator, &prompt, template);
                    try prompt.appendSlice(allocator, speech_marker);
                }
            }
        },
        .anthropic_messages => {
            try appendChatPromptPrefix(allocator, &prompt, template);
            if (root.get("system")) |sys_v| {
                try appendChatTurn(allocator, &prompt, "system", sys_v, &images, opts);
            }
            if (root.get("messages")) |msgs_v| {
                if (msgs_v == .array) {
                    for (msgs_v.array.items) |msg_v| {
                        const m_obj = switch (msg_v) {
                            .object => |o| o,
                            else => continue,
                        };
                        const role = if (m_obj.get("role")) |rv| (if (rv == .string) rv.string else "user") else "user";
                        try appendChatTurn(allocator, &prompt, role, m_obj.get("content"), &images, opts);
                    }
                    try appendChatAssistantPrefix(allocator, &prompt, template);
                }
            }
        },
        else => {},
    }

    if (template == .lfm3) try video_group.group(allocator, &prompt, &images);
    return .{
        .allocator = allocator,
        .route = route,
        .model_name = model_name,
        .prompt_text = try prompt.toOwnedSlice(allocator),
        .images = try images.toOwnedSlice(allocator),
        .sampling = sampling,
        .include_usage = include_usage,
    };
}

pub fn appendJsonEscaped(allocator: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(allocator, "\\\""),
            '\\' => try out.appendSlice(allocator, "\\\\"),
            '\n' => try out.appendSlice(allocator, "\\n"),
            '\r' => try out.appendSlice(allocator, "\\r"),
            '\t' => try out.appendSlice(allocator, "\\t"),
            0x08 => try out.appendSlice(allocator, "\\b"),
            0x0c => try out.appendSlice(allocator, "\\f"),
            else => {
                if (c < 0x20) {
                    var buf: [6]u8 = undefined;
                    const esc = try std.fmt.bufPrint(&buf, "\\u{x:0>4}", .{c});
                    try out.appendSlice(allocator, esc);
                } else {
                    try out.append(allocator, c);
                }
            },
        }
    }
    try out.append(allocator, '"');
}

pub fn formatHealthJson(allocator: std.mem.Allocator) ![]u8 {
    return try allocator.dupe(u8, "{\"status\":\"ok\",\"engine\":\"hix2\",\"backend\":\"kfd_aql\",\"zero_rocm\":true}\n");
}

pub fn formatModelsJson(allocator: std.mem.Allocator, model_id: []const u8, max_model_len: usize) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"object\":\"list\",\"data\":[{\"id\":");
    try appendJsonEscaped(allocator, &out, model_id);
    const suffix = try std.fmt.allocPrint(allocator, ",\"object\":\"model\",\"owned_by\":\"hix2\",\"max_model_len\":{d}}}]}}\n", .{max_model_len});
    defer allocator.free(suffix);
    try out.appendSlice(allocator, suffix);
    return try out.toOwnedSlice(allocator);
}

pub fn formatApiErrorJson(allocator: std.mem.Allocator, err_type: []const u8, message: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "{\"error\":{\"type\":");
    try appendJsonEscaped(allocator, &out, err_type);
    try out.appendSlice(allocator, ",\"message\":");
    try appendJsonEscaped(allocator, &out, message);
    try out.appendSlice(allocator, "}}\n");
    return try out.toOwnedSlice(allocator);
}

fn appendScalarGpuGauge(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    metric_name: []const u8,
    gpus: []const telemetry.GpuTelemetrySample,
    comptime field_name: []const u8,
    comptime val_fmt: []const u8,
) !void {
    var any = false;
    for (gpus) |g| {
        if (g.valid and @field(g, field_name) != null) {
            any = true;
            break;
        }
    }
    if (!any) return;

    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "# TYPE {s} gauge\n", .{metric_name}));
    for (gpus) |g| {
        if (!g.valid) continue;
        if (@field(g, field_name)) |val| {
            try out.appendSlice(allocator, try std.fmt.bufPrint(
                &buf,
                "{s}{{gpu=\"{d}\",render=\"renderD{d}\"}} " ++ val_fmt ++ "\n",
                .{ metric_name, g.gpu_index, g.drm_render_minor, val },
            ));
        }
    }
}

fn appendGpuTelemetryPrometheus(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    gt: telemetry.TelemetrySnapshot,
) !void {
    const n = @min(gt.num_gpus, gt.gpus.len);
    const gpus = gt.gpus[0..n];
    var buf: [256]u8 = undefined;

    var any_temp = false;
    var any_clock = false;
    for (gpus) |g| {
        if (!g.valid) continue;
        if (g.temp_edge_c != null or g.temp_junction_c != null or g.temp_mem_c != null) any_temp = true;
        if (g.clock_sclk_mhz != null or g.clock_mclk_mhz != null) any_clock = true;
    }

    if (any_temp) {
        try out.appendSlice(allocator, "# TYPE hix2_gpu_temp_celsius gauge\n");
        for (gpus) |g| {
            if (!g.valid) continue;
            const sensors = [_]struct { name: []const u8, val: ?f64 }{
                .{ .name = "edge", .val = g.temp_edge_c },
                .{ .name = "junction", .val = g.temp_junction_c },
                .{ .name = "mem", .val = g.temp_mem_c },
            };
            for (sensors) |s| {
                if (s.val) |v| {
                    try out.appendSlice(allocator, try std.fmt.bufPrint(
                        &buf,
                        "hix2_gpu_temp_celsius{{gpu=\"{d}\",render=\"renderD{d}\",sensor=\"{s}\"}} {d:.3}\n",
                        .{ g.gpu_index, g.drm_render_minor, s.name, v },
                    ));
                }
            }
        }
    }

    try appendScalarGpuGauge(allocator, out, "hix2_gpu_power_watts", gpus, "power_watts", "{d:.3}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_power_cap_watts", gpus, "power_cap_watts", "{d:.3}");

    if (any_clock) {
        try out.appendSlice(allocator, "# TYPE hix2_gpu_clock_mhz gauge\n");
        for (gpus) |g| {
            if (!g.valid) continue;
            const domains = [_]struct { name: []const u8, val: ?f64 }{
                .{ .name = "sclk", .val = g.clock_sclk_mhz },
                .{ .name = "mclk", .val = g.clock_mclk_mhz },
            };
            for (domains) |d| {
                if (d.val) |v| {
                    try out.appendSlice(allocator, try std.fmt.bufPrint(
                        &buf,
                        "hix2_gpu_clock_mhz{{gpu=\"{d}\",render=\"renderD{d}\",domain=\"{s}\"}} {d:.1}\n",
                        .{ g.gpu_index, g.drm_render_minor, d.name, v },
                    ));
                }
            }
        }
    }

    try appendScalarGpuGauge(allocator, out, "hix2_gpu_voltage_volts", gpus, "voltage_vddgfx_v", "{d:.3}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_fan_rpm", gpus, "fan_rpm", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_vram_used_bytes", gpus, "vram_used_bytes", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_vram_total_bytes", gpus, "vram_total_bytes", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_gtt_used_bytes", gpus, "gtt_used_bytes", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_gtt_total_bytes", gpus, "gtt_total_bytes", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_utilization_percent", gpus, "gpu_busy_percent", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_mem_busy_percent", gpus, "mem_busy_percent", "{d}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_pcie_link_speed_gts", gpus, "pcie_link_speed_gts", "{d:.1}");
    try appendScalarGpuGauge(allocator, out, "hix2_gpu_pcie_link_width", gpus, "pcie_link_width", "{d}");

    if (gt.kfd_evicted_ms) |ev_ms| {
        try out.appendSlice(allocator, try std.fmt.bufPrint(
            &buf,
            "# TYPE hix2_kfd_evicted_ms gauge\nhix2_kfd_evicted_ms {d}\n",
            .{ev_ms},
        ));
    }
}

pub fn formatPrometheusMetrics(allocator: std.mem.Allocator, m: ServerMetricsSnapshot) ![]u8 {
    const e = m.engine;
    const spec_accept_rate: f64 = if (e.total_spec_proposed > 0)
        @as(f64, @floatFromInt(e.total_spec_accepted)) / @as(f64, @floatFromInt(e.total_spec_proposed))
    else
        0.0;
    const spec_tokens_per_step: f64 = if (e.total_spec_steps > 0)
        @as(f64, @floatFromInt(e.total_spec_steps + e.total_spec_accepted)) / @as(f64, @floatFromInt(e.total_spec_steps))
    else
        0.0;
    const kv_usage_perc: f64 = if (e.kv_blocks_total > 0)
        @as(f64, @floatFromInt(e.kv_blocks_total -| e.kv_blocks_free)) / @as(f64, @floatFromInt(e.kv_blocks_total))
    else
        0.0;
    const prompt_tokens_total: u64 = e.total_prefill_tokens_computed + e.total_prefill_tokens_saved;
    // Only expose the acceptance-rate gauge once spec decoding has proposed tokens;
    // external harvesters such as `lmx` infer specDecoding=true if this gauge is present.
    const vllm_rate_suffix: []const u8 = if (e.total_spec_proposed > 0)
        try std.fmt.allocPrint(
            allocator,
            "# TYPE vllm:spec_decode_draft_acceptance_rate gauge\nvllm:spec_decode_draft_acceptance_rate {d:.6}\n",
            .{spec_accept_rate},
        )
    else
        "";
    defer if (e.total_spec_proposed > 0) allocator.free(vllm_rate_suffix);

    const vllm_compat = try std.fmt.allocPrint(
        allocator,
        \\# TYPE vllm:num_requests_running gauge
        \\vllm:num_requests_running {d}
        \\# TYPE vllm:num_requests_waiting gauge
        \\vllm:num_requests_waiting {d}
        \\# TYPE vllm:kv_cache_usage_perc gauge
        \\vllm:kv_cache_usage_perc {d:.6}
        \\# TYPE vllm:prompt_tokens_total counter
        \\vllm:prompt_tokens_total {d}
        \\# TYPE vllm:prompt_tokens_cached_total counter
        \\vllm:prompt_tokens_cached_total {d}
        \\# TYPE vllm:request_success_total counter
        \\vllm:request_success_total {d}
        \\# TYPE vllm:cache_config_info gauge
        \\vllm:cache_config_info{{block_size="16",num_gpu_blocks="{d}"}} 1
        \\# TYPE vllm:spec_decode_num_drafts_total counter
        \\vllm:spec_decode_num_drafts_total {d}
        \\# TYPE vllm:spec_decode_num_draft_tokens_total counter
        \\vllm:spec_decode_num_draft_tokens_total {d}
        \\# TYPE vllm:spec_decode_num_accepted_tokens_total counter
        \\vllm:spec_decode_num_accepted_tokens_total {d}
        \\{s}
    ,
        .{
            e.active_requests,
            e.waiting_requests,
            kv_usage_perc,
            prompt_tokens_total,
            e.total_prefill_tokens_saved,
            e.total_requests_completed,
            e.kv_blocks_total,
            e.total_spec_steps,
            e.total_spec_proposed,
            e.total_spec_accepted,
            vllm_rate_suffix,
        },
    );
    defer allocator.free(vllm_compat);

    const gpu_suffix: []const u8 = if (m.gpu_telemetry) |gt| blk_gpu: {
        var gpu_out = std.ArrayList(u8).empty;
        errdefer gpu_out.deinit(allocator);
        try appendGpuTelemetryPrometheus(allocator, &gpu_out, gt);
        break :blk_gpu try gpu_out.toOwnedSlice(allocator);
    } else "";
    defer if (m.gpu_telemetry != null) allocator.free(gpu_suffix);

    return try std.fmt.allocPrint(
        allocator,
        \\# TYPE hix2_requests_active gauge
        \\hix2_requests_active {d}
        \\# TYPE hix2_requests_waiting gauge
        \\hix2_requests_waiting {d}
        \\# TYPE hix2_connections_active gauge
        \\hix2_connections_active {d}
        \\# TYPE hix2_tp_world_size gauge
        \\hix2_tp_world_size {d}
        \\# TYPE hix2_kv_blocks_free gauge
        \\hix2_kv_blocks_free {d}
        \\# TYPE hix2_kv_blocks_total gauge
        \\hix2_kv_blocks_total {d}
        \\# TYPE hix2_requests_completed_total counter
        \\hix2_requests_completed_total {d}
        \\# TYPE hix2_requests_cancelled_total counter
        \\hix2_requests_cancelled_total {d}
        \\# TYPE hix2_http_errors_total counter
        \\hix2_http_errors_total{{code="400"}} {d}
        \\hix2_http_errors_total{{code="413"}} {d}
        \\hix2_http_errors_total{{code="422"}} {d}
        \\hix2_http_errors_total{{code="500"}} {d}
        \\# TYPE hix2_radix_hits_total counter
        \\hix2_radix_hits_total {d}
        \\# TYPE hix2_prefill_tokens_saved_total counter
        \\hix2_prefill_tokens_saved_total {d}
        \\# TYPE hix2_prefill_tokens_computed_total counter
        \\hix2_prefill_tokens_computed_total {d}
        \\# TYPE hix2_decode_steps_total counter
        \\hix2_decode_steps_total {d}
        \\# TYPE hix2_megakernel_steps_total counter
        \\hix2_megakernel_steps_total {d}
        \\# TYPE hix2_spec_steps_total counter
        \\hix2_spec_steps_total {d}
        \\# TYPE hix2_spec_proposed_total counter
        \\hix2_spec_proposed_total {d}
        \\# TYPE hix2_spec_accepted_total counter
        \\hix2_spec_accepted_total {d}
        \\# TYPE hix2_spec_accept_rate gauge
        \\hix2_spec_accept_rate {d:.6}
        \\# TYPE hix2_spec_tokens_per_step gauge
        \\hix2_spec_tokens_per_step {d:.6}
        \\# TYPE hix2_vision_calls_total counter
        \\hix2_vision_calls_total {d}
        \\# TYPE hix2_vcn_decodes_total counter
        \\hix2_vcn_decodes_total {d}
        \\# TYPE hix2_requests_preempted_total counter
        \\hix2_requests_preempted_total {d}
        \\# TYPE hix2_radix_blocks_evicted_total counter
        \\hix2_radix_blocks_evicted_total {d}
        \\# TYPE hix2_ragged_steps_total counter
        \\hix2_ragged_steps_total {d}
        \\{s}{s}
    ,
        .{
            e.active_requests,
            e.waiting_requests,
            m.active_connections,
            e.tp_world,
            e.kv_blocks_free,
            e.kv_blocks_total,
            e.total_requests_completed,
            e.total_requests_cancelled,
            m.http_err_400,
            m.http_err_413,
            m.http_err_422,
            m.http_err_500,
            e.total_radix_hits,
            e.total_prefill_tokens_saved,
            e.total_prefill_tokens_computed,
            e.total_decode_steps,
            e.total_megakernel_steps,
            e.total_spec_steps,
            e.total_spec_proposed,
            e.total_spec_accepted,
            spec_accept_rate,
            spec_tokens_per_step,
            e.total_vision_calls,
            e.total_vcn_decodes,
            e.total_preemptions,
            e.total_radix_evictions,
            e.total_ragged_steps,
            vllm_compat,
            gpu_suffix,
        },
    );
}

fn appendUsageJson(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "{{\"prompt_tokens\":{d},\"completion_tokens\":{d},\"total_tokens\":{d},\"prompt_tokens_details\":{{\"cached_tokens\":{d}}}}}",
        .{ prompt_tokens, completion_tokens, prompt_tokens + completion_tokens, cached_prompt_tokens },
    ));
}

pub fn formatCompletionJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"text\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"finish_reason\":\"{s}\"}}],\"usage\":", .{finish_reason}));
    try appendUsageJson(allocator, &out, prompt_tokens, completion_tokens, cached_prompt_tokens);
    try out.appendSlice(allocator, "}\n");
    return try out.toOwnedSlice(allocator);
}

/// 24 kHz mono 16-bit RIFF/WAVE header for `n_samples` samples.
pub fn wavHeader(n_samples: usize, rate: u32) [44]u8 {
    var h: [44]u8 = undefined;
    const data: u32 = @intCast(n_samples * 2);
    @memcpy(h[0..4], "RIFF");
    std.mem.writeInt(u32, h[4..8], 36 + data, .little);
    @memcpy(h[8..16], "WAVEfmt ");
    std.mem.writeInt(u32, h[16..20], 16, .little);
    std.mem.writeInt(u16, h[20..22], 1, .little);
    std.mem.writeInt(u16, h[22..24], 1, .little);
    std.mem.writeInt(u32, h[24..28], rate, .little);
    std.mem.writeInt(u32, h[28..32], rate * 2, .little);
    std.mem.writeInt(u16, h[32..34], 2, .little);
    std.mem.writeInt(u16, h[34..36], 16, .little);
    @memcpy(h[36..40], "data");
    std.mem.writeInt(u32, h[40..44], data, .little);
    return h;
}

fn appendBase64(allocator: std.mem.Allocator, out: *std.ArrayList(u8), bytes: []const u8) !void {
    const n = std.base64.standard.Encoder.calcSize(bytes.len);
    const start = out.items.len;
    try out.resize(allocator, start + n);
    _ = std.base64.standard.Encoder.encode(out.items[start..], bytes);
}

/// Chat completion with spoken output: `message.audio` carries the transcript and the base64 WAV (24 kHz mono).
pub fn formatChatCompletionAudioJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    pcm16: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, ",\"audio\":{\"format\":\"wav\",\"sample_rate\":24000,\"transcript\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, ",\"data\":\"");
    const hdr = wavHeader(pcm16.len / 2, 24000);
    var wav = std.ArrayList(u8).empty;
    defer wav.deinit(allocator);
    try wav.appendSlice(allocator, &hdr);
    try wav.appendSlice(allocator, pcm16);
    try appendBase64(allocator, &out, wav.items);
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "\"}}}},\"finish_reason\":\"{s}\"}}],\"usage\":", .{finish_reason}));
    try appendUsageJson(allocator, &out, prompt_tokens, completion_tokens, cached_prompt_tokens);
    try out.appendSlice(allocator, "}\n");
    return try out.toOwnedSlice(allocator);
}

/// Returns `s` formatted as a JSON string literal (including outer quotes); caller owns the slice.
pub fn jsonEscapedAlloc(allocator: std.mem.Allocator, s: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try appendJsonEscaped(allocator, &out, s);
    return try out.toOwnedSlice(allocator);
}

/// Appends an SSE chunk carrying a PCM16 (24 kHz mono, little endian) audio piece using a pre-escaped `model` JSON literal.
pub fn appendOpenAiSseAudioEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    pcm16: []const u8,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id}));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{\"audio\":{\"format\":\"pcm16\",\"sample_rate\":24000,\"data\":\"");
    try appendBase64(allocator, out, pcm16);
    try out.appendSlice(allocator, "\"}},\"finish_reason\":null}]}\n\n");
}

/// SSE chunk carrying a PCM16 (24 kHz mono, little endian) audio piece, base64 in `delta.audio.data`.
pub fn formatOpenAiSseAudio(allocator: std.mem.Allocator, req_id: u64, model_name: []const u8, pcm16: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const esc_model = try jsonEscapedAlloc(allocator, model_name);
    defer allocator.free(esc_model);
    try appendOpenAiSseAudioEscaped(allocator, &out, req_id, esc_model, pcm16);
    return try out.toOwnedSlice(allocator);
}

pub fn formatChatCompletionJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
    finish_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "}},\"finish_reason\":\"{s}\"}}],\"usage\":", .{finish_reason}));
    try appendUsageJson(allocator, &out, prompt_tokens, completion_tokens, cached_prompt_tokens);
    try out.appendSlice(allocator, "}\n");
    return try out.toOwnedSlice(allocator);
}

/// Appends the final OpenAI SSE usage chunk (`choices: []`, `usage` + `prompt_tokens_details.cached_tokens`).
pub fn appendOpenAiSseUsageEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    is_chat: bool,
    req_id: u64,
    escaped_model: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize,
) !void {
    var buf: [256]u8 = undefined;
    const prefix = if (is_chat)
        try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id})
    else
        try std.fmt.bufPrint(&buf, "data: {{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id});
    try out.appendSlice(allocator, prefix);
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, ",\"choices\":[],\"usage\":");
    try appendUsageJson(allocator, out, prompt_tokens, completion_tokens, cached_prompt_tokens);
    try out.appendSlice(allocator, "}\n\n");
}

pub fn formatAnthropicMessageJson(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    text: []const u8,
    input_tokens: usize,
    output_tokens: usize,
    stop_reason: []const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "{{\"id\":\"msg_hix2_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", .{req_id}));
    try appendJsonEscaped(allocator, &out, model_name);
    try out.appendSlice(allocator, ",\"content\":[{\"type\":\"text\",\"text\":");
    try appendJsonEscaped(allocator, &out, text);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "}}],\"stop_reason\":\"{s}\",\"usage\":{{\"input_tokens\":{d},\"output_tokens\":{d}}}}}\n",
        .{ stop_reason, input_tokens, output_tokens },
    ));
    return try out.toOwnedSlice(allocator);
}

/// Appends an OpenAI SSE delta directly into `out` using a pre-escaped `model` JSON literal.
pub fn appendOpenAiSseDeltaEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    is_chat: bool,
    req_id: u64,
    escaped_model: []const u8,
    delta_text: []const u8,
    finish_reason: ?[]const u8,
) !void {
    var buf: [256]u8 = undefined;
    if (is_chat) {
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"chatcmpl-hix2-{d}\",\"object\":\"chat.completion.chunk\",\"model\":", .{req_id}));
        try out.appendSlice(allocator, escaped_model);
        try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"delta\":{");
        if (delta_text.len > 0) {
            try out.appendSlice(allocator, "\"content\":");
            try appendJsonEscaped(allocator, out, delta_text);
        }
        if (finish_reason) |fr| {
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "}},\"finish_reason\":\"{s}\"}}]}}\n\n", .{fr}));
        } else {
            try out.appendSlice(allocator, "},\"finish_reason\":null}]}\n\n");
        }
    } else {
        try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, "data: {{\"id\":\"cmpl-hix2-{d}\",\"object\":\"text_completion\",\"model\":", .{req_id}));
        try out.appendSlice(allocator, escaped_model);
        try out.appendSlice(allocator, ",\"choices\":[{\"index\":0,\"text\":");
        try appendJsonEscaped(allocator, out, delta_text);
        if (finish_reason) |fr| {
            try out.appendSlice(allocator, try std.fmt.bufPrint(&buf, ",\"finish_reason\":\"{s}\"}}]}}\n\n", .{fr}));
        } else {
            try out.appendSlice(allocator, ",\"finish_reason\":null}]}\n\n");
        }
    }
}

pub fn formatOpenAiSseDelta(
    allocator: std.mem.Allocator,
    is_chat: bool,
    req_id: u64,
    model_name: []const u8,
    delta_text: []const u8,
    finish_reason: ?[]const u8,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const esc_model = try jsonEscapedAlloc(allocator, model_name);
    defer allocator.free(esc_model);
    try appendOpenAiSseDeltaEscaped(allocator, &out, is_chat, req_id, esc_model, delta_text, finish_reason);
    return try out.toOwnedSlice(allocator);
}

/// Appends an Anthropic `message_start` + `content_block_start` SSE event pair directly into `out`.
pub fn appendAnthropicSseStartEscaped(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    req_id: u64,
    escaped_model: []const u8,
    input_tokens: usize,
) !void {
    var buf: [256]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"msg_hix2_{d}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":",
        .{req_id},
    ));
    try out.appendSlice(allocator, escaped_model);
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        ",\"content\":[],\"usage\":{{\"input_tokens\":{d},\"output_tokens\":0}}}}}}\n\nevent: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":0,\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n",
        .{input_tokens},
    ));
}

pub fn formatAnthropicSseStart(
    allocator: std.mem.Allocator,
    req_id: u64,
    model_name: []const u8,
    input_tokens: usize,
) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    const esc_model = try jsonEscapedAlloc(allocator, model_name);
    defer allocator.free(esc_model);
    try appendAnthropicSseStartEscaped(allocator, &out, req_id, esc_model, input_tokens);
    return try out.toOwnedSlice(allocator);
}

/// Appends an Anthropic `content_block_delta` SSE event directly into `out`.
pub fn appendAnthropicSseDelta(allocator: std.mem.Allocator, out: *std.ArrayList(u8), delta_text: []const u8) !void {
    try out.appendSlice(allocator, "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":");
    try appendJsonEscaped(allocator, out, delta_text);
    try out.appendSlice(allocator, "}}\n\n");
}

pub fn formatAnthropicSseDelta(allocator: std.mem.Allocator, delta_text: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try appendAnthropicSseDelta(allocator, &out, delta_text);
    return try out.toOwnedSlice(allocator);
}

/// Appends the closing Anthropic SSE events directly into `out`.
pub fn appendAnthropicSseStop(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    output_tokens: usize,
    stop_reason: []const u8,
) !void {
    var buf: [512]u8 = undefined;
    try out.appendSlice(allocator, try std.fmt.bufPrint(
        &buf,
        "event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":0}}\n\nevent: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{s}\"}},\"usage\":{{\"output_tokens\":{d}}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
        .{ stop_reason, output_tokens },
    ));
}

pub fn formatAnthropicSseStop(allocator: std.mem.Allocator, output_tokens: usize, stop_reason: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    try appendAnthropicSseStop(allocator, &out, output_tokens, stop_reason);
    return try out.toOwnedSlice(allocator);
}

test "OpenAI chat/completions + multimodal + Anthropic messages parsing & SSE formatting" {
    const allocator = std.testing.allocator;

    // 1x1 PPM base64: "P6\n1 1\n255\n" + {1,2,3}
    const ppm_raw = "P6\n1 1\n255\n\x01\x02\x03";
    const b64_len = std.base64.standard.Encoder.calcSize(ppm_raw.len);
    const b64 = try allocator.alloc(u8, b64_len);
    defer allocator.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, ppm_raw);

    const chat_body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"inkling-2-mini\",\"stream\":true,\"max_tokens\":8,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"text\",\"text\":\"Describe \"}},{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/x-portable-pixmap;base64,{s}\"}}}}]}}]}}",
        .{b64},
    );
    defer allocator.free(chat_body);

    var req = try parseApiRequest(allocator, "POST", "/v1/chat/completions", chat_body);
    defer req.deinit();
    try std.testing.expectEqual(RouteKind.chat_completions, req.route);
    try std.testing.expect(req.sampling.stream);
    try std.testing.expectEqual(@as(u32, 8), req.sampling.max_tokens);
    try std.testing.expectEqual(@as(usize, 1), req.images.len);
    try std.testing.expect(std.mem.indexOf(u8, req.prompt_text, "<|content_image|>") != null);

    const sse = try formatOpenAiSseDelta(allocator, true, 7, req.model_name, "hi\n\"you\"", null);
    defer allocator.free(sse);
    try std.testing.expect(std.mem.indexOf(u8, sse, "\"content\":\"hi\\n\\\"you\\\"\"") != null);

    const ant_start = try formatAnthropicSseStart(allocator, 3, "inkling-2-mini", 12);
    defer allocator.free(ant_start);
    try std.testing.expect(std.mem.indexOf(u8, ant_start, "event: message_start") != null);
    const ant_delta = try formatAnthropicSseDelta(allocator, "ok");
    defer allocator.free(ant_delta);
    try std.testing.expect(std.mem.indexOf(u8, ant_delta, "event: content_block_delta") != null);
}

test "Prometheus /metrics, error JSON formatting, and video_url frame-list parsing" {
    const allocator = std.testing.allocator;

    try std.testing.expectEqual(RouteKind.metrics, matchRoute("GET", "/metrics"));
    try std.testing.expectEqual(RouteKind.metrics, matchRoute("GET", "/metrics?format=prom"));
    try std.testing.expectEqual(RouteKind.debug_profile, matchRoute("GET", "/debug/profile"));
    try std.testing.expectEqual(RouteKind.not_found, matchRoute("POST", "/debug/profile"));

    const prom = try formatPrometheusMetrics(allocator, .{
        .engine = .{
            .active_requests = 2,
            .waiting_requests = 1,
            .tp_world = 4,
            .kv_blocks_free = 100,
            .kv_blocks_total = 128,
            .total_prefill_tokens_saved = 50,
            .total_prefill_tokens_computed = 150,
            .total_requests_completed = 7,
            .total_requests_cancelled = 1,
            .total_vision_calls = 3,
        },
        .active_connections = 3,
        .http_err_400 = 1,
        .http_err_413 = 2,
        .http_err_422 = 3,
        .http_err_500 = 0,
    });
    defer allocator.free(prom);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_requests_active 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_http_errors_total{code=\"413\"} 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_requests_cancelled_total 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:num_requests_running 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:num_requests_waiting 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:kv_cache_usage_perc 0.218750") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:prompt_tokens_total 200") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:prompt_tokens_cached_total 50") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:request_success_total 7") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:cache_config_info{block_size=\"16\",num_gpu_blocks=\"128\"} 1") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:spec_decode_num_drafts_total 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:spec_decode_num_draft_tokens_total 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:spec_decode_num_accepted_tokens_total 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "vllm:spec_decode_draft_acceptance_rate") == null);

    const prom_spec = try formatPrometheusMetrics(allocator, .{
        .engine = .{
            .total_spec_steps = 10,
            .total_spec_proposed = 20,
            .total_spec_accepted = 15,
        },
    });
    defer allocator.free(prom_spec);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_steps_total 10") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_proposed_total 20") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_accepted_total 15") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_accept_rate 0.750000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "hix2_spec_tokens_per_step 2.500000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "vllm:spec_decode_num_drafts_total 10") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "vllm:spec_decode_num_draft_tokens_total 20") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "vllm:spec_decode_num_accepted_tokens_total 15") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom_spec, "vllm:spec_decode_draft_acceptance_rate 0.750000") != null);

    const err_json = try formatApiErrorJson(allocator, "invalid_request_error", "bad \"json\"\nline");
    defer allocator.free(err_json);
    try std.testing.expect(std.mem.indexOf(u8, err_json, "\"type\":\"invalid_request_error\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, err_json, "\"message\":\"bad \\\"json\\\"\\nline\"") != null);

    // 2-frame video_url list
    const ppm_raw = "P6\n1 1\n255\n\x10\x20\x30";
    const b64_len = std.base64.standard.Encoder.calcSize(ppm_raw.len);
    const b64 = try allocator.alloc(u8, b64_len);
    defer allocator.free(b64);
    _ = std.base64.standard.Encoder.encode(b64, ppm_raw);

    const vid_body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"inkling-2-mini\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"video_url\",\"video_url\":{{\"frames\":[\"data:image/x-portable-pixmap;base64,{s}\",\"data:image/x-portable-pixmap;base64,{s}\"]}}}},{{\"type\":\"text\",\"text\":\"Describe clip\"}}]}}]}}",
        .{ b64, b64 },
    );
    defer allocator.free(vid_body);

    var vid_req = try parseApiRequest(allocator, "POST", "/v1/chat/completions", vid_body);
    defer vid_req.deinit();
    try std.testing.expectEqual(@as(usize, 2), vid_req.images.len);
    const first_m = std.mem.indexOf(u8, vid_req.prompt_text, "<|content_image|>") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOfPos(u8, vid_req.prompt_text, first_m + "<|content_image|>".len, "<|content_image|>") != null);

    // Raw video container URI cleanly returns error.UnsupportedMediaType (mapped to HTTP 422)
    const raw_vid_body = "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"video_url\",\"video_url\":{\"url\":\"data:video/mp4;base64,AAAA\"}}]}]}";
    try std.testing.expectError(error.UnsupportedMediaType, parseApiRequest(allocator, "POST", "/v1/chat/completions", raw_vid_body));
}

test "formatModelsJson escapes custom served model ids and parseApiRequestWithDefault uses default" {
    const allocator = std.testing.allocator;
    const j = try formatModelsJson(allocator, "BlivionIaG/Inkling-2-Mini-HI2-3.5bpw", 131_072);
    defer allocator.free(j);
    try std.testing.expect(std.mem.indexOf(u8, j, "\"id\":\"BlivionIaG/Inkling-2-Mini-HI2-3.5bpw\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j, ",\"object\":\"model\",\"owned_by\":\"hix2\",\"max_model_len\":131072}]}\n") != null);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, j, .{});
    defer parsed.deinit();

    const no_model = "{\"prompt\":\"hello\"}";
    var req = try parseApiRequestWithDefault(allocator, "POST", "/v1/completions", no_model, "custom/model-1");
    defer req.deinit();
    try std.testing.expectEqualStrings("custom/model-1", req.model_name);
}

test "parseApiRequestWithTemplate formats ChatML for OpenAI and Anthropic routes" {
    const allocator = std.testing.allocator;
    const oai_body = "{\"model\":\"qwen4-35b\",\"messages\":[{\"role\":\"system\",\"content\":\"Be concise.\"},{\"role\":\"user\",\"content\":\"Hi\"}]}";
    var oai_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", oai_body, "qwen4-35b", .chatml);
    defer oai_req.deinit();
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
        oai_req.prompt_text,
    );

    const ant_body = "{\"model\":\"qwen4-35b\",\"system\":\"Sys\",\"messages\":[{\"role\":\"user\",\"content\":\"Ping\"}]}";
    var lfm_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", oai_body, "lfm3", .lfm3);
    defer lfm_req.deinit();
    try std.testing.expectEqualStrings(
        "<|startoftext|><|im_start|>system\nBe concise.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>",
        lfm_req.prompt_text,
    );
    var ant_req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/messages", ant_body, "qwen4-35b", .chatml);
    defer ant_req.deinit();
    try std.testing.expectEqualStrings(
        "<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\nPing<|im_end|>\n<|im_start|>assistant\n",
        ant_req.prompt_text,
    );
}

test "parseApiRequestWithOpts rejects vision when unsupported and decodes JPEG CPU fallback when VCN disabled" {
    const allocator = std.testing.allocator;
    const vcn_mod = @import("../hal/vcn.zig");
    const b64_len = std.base64.standard.Encoder.calcSize(vcn_mod.TEST_JPEG_64X64.len);
    const b64_buf = try allocator.alloc(u8, b64_len);
    defer allocator.free(b64_buf);
    _ = std.base64.standard.Encoder.encode(b64_buf, &vcn_mod.TEST_JPEG_64X64);

    const body = try std.fmt.allocPrint(
        allocator,
        "{{\"model\":\"test\",\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/jpeg;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"describe\"}}]}}]}}",
        .{b64_buf},
    );
    defer allocator.free(body);

    try std.testing.expectError(
        error.VisionNotSupportedYet,
        parseApiRequestWithOpts(allocator, "POST", "/v1/chat/completions", body, "test", .{
            .template = .chatml,
            .allow_vcn_defer = false,
            .supports_vision = false,
        }),
    );

    var cpu_req = try parseApiRequestWithOpts(allocator, "POST", "/v1/chat/completions", body, "test", .{
        .template = .chatml,
        .allow_vcn_defer = false,
        .supports_vision = true,
    });
    defer cpu_req.deinit();
    try std.testing.expectEqual(@as(usize, 1), cpu_req.images.len);
    try std.testing.expect(cpu_req.images[0].jpeg_bytes == null);
    try std.testing.expectEqual(@as(usize, 64 * 64 * 3), cpu_req.images[0].rgb.len);
}

test "stream_options include_usage and prompt_tokens_details cached_tokens" {
    const allocator = std.testing.allocator;
    const body = "{\"model\":\"qwen4\",\"stream\":true,\"stream_options\":{\"include_usage\":true},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    var req = try parseApiRequestWithTemplate(allocator, "POST", "/v1/chat/completions", body, "qwen4", .chatml);
    defer req.deinit();
    try std.testing.expect(req.include_usage);

    var sse_buf = std.ArrayList(u8).empty;
    defer sse_buf.deinit(allocator);
    try appendOpenAiSseUsageEscaped(allocator, &sse_buf, true, 9, "\"qwen4\"", 128, 16, 96);
    try std.testing.expect(std.mem.indexOf(u8, sse_buf.items, "\"choices\":[]") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_buf.items, "\"prompt_tokens\":128") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_buf.items, "\"completion_tokens\":16") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_buf.items, "\"cached_tokens\":96") != null);

    const rest_chat = try formatChatCompletionJson(allocator, 9, "qwen4", "ok", 128, 16, 64, "stop");
    defer allocator.free(rest_chat);
    try std.testing.expect(std.mem.indexOf(u8, rest_chat, "\"prompt_tokens_details\":{\"cached_tokens\":64}") != null);
}

test "formatPrometheusMetrics emits GPU telemetry gauges and omits null attributes" {
    const allocator = std.testing.allocator;

    var gt = telemetry.TelemetrySnapshot{
        .num_gpus = 2,
        .kfd_evicted_ms = 42,
    };
    gt.gpus[0] = .{
        .valid = true,
        .gpu_index = 0,
        .drm_render_minor = 128,
        .temp_edge_c = 44.0,
        .temp_junction_c = 51.0,
        .temp_mem_c = 58.0,
        .power_watts = 142.5,
        .power_cap_watts = 175.0,
        .clock_sclk_mhz = 2100.0,
        .clock_mclk_mhz = 1000.0,
        .voltage_vddgfx_v = 0.912,
        .fan_rpm = null,
        .vram_used_bytes = 1073741824,
        .vram_total_bytes = 32195477504,
        .gtt_used_bytes = 268435456,
        .gtt_total_bytes = 270329966592,
        .gpu_busy_percent = 73,
        .mem_busy_percent = 41,
        .pcie_link_speed_gts = 16.0,
        .pcie_link_width = 16,
    };
    gt.gpus[1] = .{
        .valid = true,
        .gpu_index = 1,
        .drm_render_minor = 129,
        .temp_edge_c = 40.0,
        .fan_rpm = 1234,
    };

    const prom = try formatPrometheusMetrics(allocator, .{
        .gpu_telemetry = gt,
    });
    defer allocator.free(prom);

    // # TYPE header appears once per metric family
    const first_temp_hdr = std.mem.indexOf(u8, prom, "# TYPE hix2_gpu_temp_celsius gauge") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOfPos(u8, prom, first_temp_hdr + 1, "# TYPE hix2_gpu_temp_celsius gauge") == null);

    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"edge\"} 44.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"junction\"} 51.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_temp_celsius{gpu=\"0\",render=\"renderD128\",sensor=\"mem\"} 58.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_temp_celsius{gpu=\"1\",render=\"renderD129\",sensor=\"edge\"} 40.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_power_watts{gpu=\"0\",render=\"renderD128\"} 142.500") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_power_cap_watts{gpu=\"0\",render=\"renderD128\"} 175.000") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_clock_mhz{gpu=\"0\",render=\"renderD128\",domain=\"sclk\"} 2100.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_clock_mhz{gpu=\"0\",render=\"renderD128\",domain=\"mclk\"} 1000.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_voltage_volts{gpu=\"0\",render=\"renderD128\"} 0.912") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_fan_rpm{gpu=\"0\",render=\"renderD128\"}") == null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_fan_rpm{gpu=\"1\",render=\"renderD129\"} 1234") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_vram_used_bytes{gpu=\"0\",render=\"renderD128\"} 1073741824") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_vram_total_bytes{gpu=\"0\",render=\"renderD128\"} 32195477504") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_gtt_used_bytes{gpu=\"0\",render=\"renderD128\"} 268435456") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_gtt_total_bytes{gpu=\"0\",render=\"renderD128\"} 270329966592") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_utilization_percent{gpu=\"0\",render=\"renderD128\"} 73") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_mem_busy_percent{gpu=\"0\",render=\"renderD128\"} 41") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_pcie_link_speed_gts{gpu=\"0\",render=\"renderD128\"} 16.0") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_gpu_pcie_link_width{gpu=\"0\",render=\"renderD128\"} 16") != null);
    try std.testing.expect(std.mem.indexOf(u8, prom, "hix2_kfd_evicted_ms 42") != null);

    // Null attributes across all GPUs omit the metric family completely
    var empty_gt = telemetry.TelemetrySnapshot{ .num_gpus = 1 };
    empty_gt.gpus[0] = .{ .valid = true, .gpu_index = 0, .drm_render_minor = 128 };
    const prom_empty = try formatPrometheusMetrics(allocator, .{ .gpu_telemetry = empty_gt });
    defer allocator.free(prom_empty);
    try std.testing.expect(std.mem.indexOf(u8, prom_empty, "hix2_gpu_") == null);
    try std.testing.expect(std.mem.indexOf(u8, prom_empty, "hix2_kfd_evicted_ms") == null);
}
