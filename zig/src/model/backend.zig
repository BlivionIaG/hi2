const std = @import("std");
const model_config = @import("../loader/model_config.zig");
const api = @import("../server/openai_anthropic.zig");
const mm = @import("../server/multimodal_decode.zig");

pub const ModelInfo = struct {
    arch: model_config.ModelArch = .inkling2_loop,
    quant_format: model_config.QuantFormat = .hi2_v4_1,
    chat_template: model_config.ChatTemplateKind = .inkling2,
    vocab_size: u32 = 200_058,
    max_seq_len: usize = 1_048_576,
    is_real_weights: bool = false,
    eos_token_ids: [4]u32 = .{ 0, 0, 0, 0 },
    eos_token_count: u8 = 0,
    image_token_id: u32 = 200_054,
    supports_vision: bool = false,
    vision_max_cells: usize = 0,
    vision_max_images: usize = 0,
    has_vcn: bool = false,
    /// When set, the server expands each image to `vision_start`, N image tokens, `vision_end` with N from this hook
    /// (width, height in pixels) instead of the ViT cell count.
    image_token_count: ?*const fn (width: u32, height: u32) u32 = null,
    /// Audio input: `<|content_audio|>` expands to `vision_start`, N `audio_token_id`s (N from this hook, in 16 kHz
    /// samples), `vision_end`. Null = the model takes no audio.
    audio_token_count: ?*const fn (n_samples: usize) u32 = null,
    audio_token_id: u32 = 0,
    vision_start_id: u32 = 0,
    vision_end_id: u32 = 0,
};

pub const TokenDelta = struct {
    req_id: u64,
    token_id: u32,
    /// False for slots that carry no text (speech frames, control tokens).
    emit_text: bool = true,
    /// 24 kHz mono PCM16 chunk produced by this slot; owned by the receiver (allocated with the allocator passed to
    /// `takeDeltas`).
    audio: ?[]i16 = null,
    finished: bool,
    finish_reason: []const u8,
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_prompt_tokens: usize = 0,
};

pub const EngineBackend = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    pub const VTable = struct {
        enqueue: *const fn (
            ptr: *anyopaque,
            prompt_tokens: []const u32,
            images: []mm.DecodedImage,
            sampling: api.SamplingParams,
            eos_token_id: ?u32,
        ) anyerror!u64,
        cancelRequest: *const fn (ptr: *anyopaque, req_id: u64) bool,
        step: *const fn (ptr: *anyopaque) anyerror!bool,
        takeDeltas: *const fn (ptr: *anyopaque, allocator: std.mem.Allocator) anyerror![]TokenDelta,
        hasActiveWork: *const fn (ptr: *const anyopaque) bool,
        snapshotMetrics: *const fn (ptr: *const anyopaque) api.EngineMetricsSnapshot,
        modelInfo: *const fn (ptr: *const anyopaque) ModelInfo,
        clearRadixCache: *const fn (ptr: *anyopaque) void,
        formatProfileJson: ?*const fn (ptr: *const anyopaque, allocator: std.mem.Allocator) anyerror!?[]u8 = null,
        profSessionOpaque: ?*const fn (ptr: *const anyopaque) ?*anyopaque = null,
    };

    pub fn enqueue(
        self: EngineBackend,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        return self.vtable.enqueue(self.ptr, prompt_tokens, images, sampling, eos_token_id);
    }

    pub fn cancelRequest(self: EngineBackend, req_id: u64) bool {
        return self.vtable.cancelRequest(self.ptr, req_id);
    }

    pub fn step(self: EngineBackend) !bool {
        return self.vtable.step(self.ptr);
    }

    pub fn takeDeltas(self: EngineBackend, allocator: std.mem.Allocator) ![]TokenDelta {
        return self.vtable.takeDeltas(self.ptr, allocator);
    }

    pub fn hasActiveWork(self: EngineBackend) bool {
        return self.vtable.hasActiveWork(self.ptr);
    }

    pub fn snapshotMetrics(self: EngineBackend) api.EngineMetricsSnapshot {
        return self.vtable.snapshotMetrics(self.ptr);
    }

    pub fn modelInfo(self: EngineBackend) ModelInfo {
        return self.vtable.modelInfo(self.ptr);
    }

    pub fn clearRadixCache(self: EngineBackend) void {
        self.vtable.clearRadixCache(self.ptr);
    }

    pub fn formatProfileJson(self: EngineBackend, allocator: std.mem.Allocator) !?[]u8 {
        if (self.vtable.formatProfileJson) |f| return f(self.ptr, allocator);
        return null;
    }

    pub fn profSessionOpaque(self: EngineBackend) ?*anyopaque {
        if (self.vtable.profSessionOpaque) |f| return f(self.ptr);
        return null;
    }

    /// Generates an `EngineBackend` vtable shim for any engine type `T` implementing
    /// `enqueue`, `cancelRequest`, `step`, `takeDeltas`, `hasActiveWork`,
    /// `snapshotMetrics`, `modelInfo`, and `clearRadixCache` (plus optional profiling hooks).
    pub fn from(comptime T: type, ptr: *T) EngineBackend {
        const Shim = struct {
            fn sEnqueue(p: *anyopaque, prompt_tokens: []const u32, images: []mm.DecodedImage, sampling: api.SamplingParams, eos_token_id: ?u32) anyerror!u64 {
                return @as(*T, @ptrCast(@alignCast(p))).enqueue(prompt_tokens, images, sampling, eos_token_id);
            }
            fn sCancelRequest(p: *anyopaque, req_id: u64) bool {
                return @as(*T, @ptrCast(@alignCast(p))).cancelRequest(req_id);
            }
            fn sStep(p: *anyopaque) anyerror!bool {
                return @as(*T, @ptrCast(@alignCast(p))).step();
            }
            fn sTakeDeltas(p: *anyopaque, allocator: std.mem.Allocator) anyerror![]TokenDelta {
                return @as(*T, @ptrCast(@alignCast(p))).takeDeltas(allocator);
            }
            fn sHasActiveWork(p: *const anyopaque) bool {
                return @as(*const T, @ptrCast(@alignCast(p))).hasActiveWork();
            }
            fn sSnapshotMetrics(p: *const anyopaque) api.EngineMetricsSnapshot {
                return @as(*const T, @ptrCast(@alignCast(p))).snapshotMetrics();
            }
            fn sModelInfo(p: *const anyopaque) ModelInfo {
                return @as(*const T, @ptrCast(@alignCast(p))).modelInfo();
            }
            fn sClearRadixCache(p: *anyopaque) void {
                @as(*T, @ptrCast(@alignCast(p))).clearRadixCache();
            }
            fn sFormatProfileJson(p: *const anyopaque, allocator: std.mem.Allocator) anyerror!?[]u8 {
                if (comptime @hasDecl(T, "formatProfileJson")) {
                    return @as(*const T, @ptrCast(@alignCast(p))).formatProfileJson(allocator);
                }
                return null;
            }
            fn sProfSessionOpaque(p: *const anyopaque) ?*anyopaque {
                if (comptime @hasDecl(T, "profSessionOpaque")) {
                    return @as(*const T, @ptrCast(@alignCast(p))).profSessionOpaque();
                }
                return null;
            }
            const vtable = VTable{
                .enqueue = sEnqueue,
                .cancelRequest = sCancelRequest,
                .step = sStep,
                .takeDeltas = sTakeDeltas,
                .hasActiveWork = sHasActiveWork,
                .snapshotMetrics = sSnapshotMetrics,
                .modelInfo = sModelInfo,
                .clearRadixCache = sClearRadixCache,
                .formatProfileJson = sFormatProfileJson,
                .profSessionOpaque = sProfSessionOpaque,
            };
        };
        return .{ .ptr = ptr, .vtable = &Shim.vtable };
    }
};

pub const EosSet = struct {
    ids: [4]u32 = .{ 0, 0, 0, 0 },
    count: u8 = 0,

    pub fn set(self: *EosSet, ids: []const u32) void {
        self.count = 0;
        for (ids) |id| {
            var dup = false;
            for (self.ids[0..self.count]) |ex| {
                if (ex == id) {
                    dup = true;
                    break;
                }
            }
            if (!dup and self.count < self.ids.len) {
                self.ids[self.count] = id;
                self.count += 1;
            }
        }
    }

    pub fn contains(self: *const EosSet, req_eos: ?u32, tok: u32) bool {
        if (req_eos) |eid| {
            if (tok == eid) return true;
        }
        for (self.ids[0..self.count]) |eid| {
            if (tok == eid) return true;
        }
        return false;
    }

    pub fn slice(self: *const EosSet) []const u32 {
        return self.ids[0..self.count];
    }
};

test "EosSet deduplicates and matches per-request and default EOS tokens" {
    var eos = EosSet{};
    eos.set(&.{ 1, 2, 1, 3, 4, 5 });
    try std.testing.expectEqual(@as(u8, 4), eos.count);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, eos.slice());
    try std.testing.expect(eos.contains(null, 2));
    try std.testing.expect(eos.contains(99, 99));
    try std.testing.expect(!eos.contains(99, 5));
}

test "EngineBackend.from dispatches through type-erased vtable" {
    const Dummy = struct {
        active: bool = true,
        cleared: bool = false,
        cancelled: u64 = 0,

        pub fn enqueue(_: *@This(), _: []const u32, _: []mm.DecodedImage, _: api.SamplingParams, _: ?u32) anyerror!u64 {
            return 42;
        }
        pub fn cancelRequest(self: *@This(), req_id: u64) bool {
            self.cancelled = req_id;
            return true;
        }
        pub fn step(_: *@This()) anyerror!bool {
            return false;
        }
        pub fn takeDeltas(_: *@This(), _: std.mem.Allocator) anyerror![]TokenDelta {
            return &.{};
        }
        pub fn hasActiveWork(self: *const @This()) bool {
            return self.active;
        }
        pub fn snapshotMetrics(_: *const @This()) api.EngineMetricsSnapshot {
            return .{};
        }
        pub fn modelInfo(_: *const @This()) ModelInfo {
            return .{ .vocab_size = 777 };
        }
        pub fn clearRadixCache(self: *@This()) void {
            self.cleared = true;
        }
    };
    var d = Dummy{};
    const b = EngineBackend.from(Dummy, &d);
    try std.testing.expectEqual(@as(u64, 42), try b.enqueue(&.{1}, &.{}, .{}, null));
    try std.testing.expect(b.cancelRequest(7));
    try std.testing.expectEqual(@as(u64, 7), d.cancelled);
    try std.testing.expect(!(try b.step()));
    try std.testing.expect(b.hasActiveWork());
    try std.testing.expectEqual(@as(u32, 777), b.modelInfo().vocab_size);
    b.clearRadixCache();
    try std.testing.expect(d.cleared);
}
