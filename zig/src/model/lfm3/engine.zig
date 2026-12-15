//! LFM3-Omni text engine behind `EngineBackend`: request slots (one `SeqState` each) stepped round-robin on the
//! shared `Runner`. Prefill runs in `max_chunk`-token chunks on the tiled path; decode is one token per slot per step.
//! Prefix cache: a slot keeps its KV and a conv-ring snapshot at every prefill chunk end and at request end, so an
//! idle slot is a cache entry. A new prompt reuses the longest snapshot position inside its common prefix with any
//! slot (KV copied device-to-device into a free slot, or the source slot adopted when it is the only idle one).
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const mm = @import("../../server/multimodal_decode.zig");
const runner = @import("runner.zig");
const cfgm = @import("config.zig");
const vision_mod = @import("vision.zig");
const audio_mod = @import("audio.zig");
const speech_mod = @import("speech.zig");
const depth_mod = @import("depth.zig");
const prep = @import("image_prep.zig");
const vcn = @import("../../hal/vcn.zig");
const vcn_pool_mod = @import("../vcn_vision_pool.zig");
const chunk_policy = @import("../../sched/chunk_policy.zig");
const prof_mod = @import("../../sched/prof.zig");

const C = cfgm.Lfm3Config;

/// Upper bound of the VRAM `loadWeights` consumes (measured 3.2 GiB for the text backbone).
/// Largest decode batch per step (rows of the batched GEMV head are limited by `Runner.max_batch`).
pub const max_batch_slots = 16;

/// Conv-ring snapshots one slot can hold: one per chunk end plus the prompt end, hit boundary and request end.
fn snapCap(cfg: EngineConfig) usize {
    return cfg.max_seq_len / cfg.max_chunk + 4;
}

const weights_budget: usize = 3584 * 1024 * 1024;

pub const EngineConfig = struct {
    max_seq_len: u32 = 32768,
    max_chunk: u32 = 512,
    max_active_seqs: usize = 4,
    served_model_name: []const u8 = "lfm3",
    /// Load the vision tower when the pack has one.
    vision: bool = true,
    max_image_patches: u32 = 8192,
    /// Load the audio encoder when the pack has one.
    audio: bool = true,
    /// Load the speech decoder (depthformer + LiquidCodec) when the pack has one.
    speech: bool = true,
};

pub const image_token_id: u32 = 125030;
pub const vision_start_id: u32 = 125009;
pub const vision_end_id: u32 = 125010;
pub const audio_token_id: u32 = 125031;
const text_end_id: u32 = 125014;
const im_end_id: u32 = 124900;
const audio_start_id: u32 = 125012;
const mixed_start_id: u32 = 125015;
/// Image tokens one request may carry (embeddings stay on the device until its chunks are prefilled).
const max_image_tokens: u32 = 4096;
const img_emb_bytes: usize = @as(usize, max_image_tokens) * vision_mod.out_dim * 2;

/// VRAM the engine will take: weights + activations + one `SeqState` per slot.
pub fn estimateVramBytes(cfg: EngineConfig) usize {
    const vis: usize = (if (cfg.vision) vision_mod.Vision.weights_bytes + vision_mod.Vision.bytes(cfg.max_image_patches) else 0) + (if (cfg.audio) audio_mod.Audio.weights_bytes + audio_mod.Audio.bytes() else 0) + (if (cfg.vision or cfg.audio) cfg.max_active_seqs * (img_emb_bytes + 256) else 0) + (if (cfg.speech) speech_mod.Speech.weights_bytes + speech_mod.Speech.bytes() + 8192 + cfg.max_active_seqs * 4352 else 0);
    return vis + weights_budget + runner.Runner.bytes(cfg.max_chunk, @intCast(cfg.max_active_seqs)) + @as(usize, cfg.max_chunk) * C.hidden * 2 +
        cfg.max_active_seqs * (runner.SeqState.bytes(cfg.max_seq_len) + snapCap(cfg) * runner.SeqState.conv_bytes + 1280) + 4 * 1024 * 1024;
}

/// A run of image placeholder tokens in the prompt and the image behind it.
const Run = struct { start: u32, len: u32, img: u32, emb_off: u32, audio: bool = false, encoded: bool = false };

const Waiting = struct {
    req_id: u64,
    prompt_tokens: []u32,
    /// Cache keys: the prompt, with image tokens replaced by content hashes.
    keys: []u32,
    images: []mm.DecodedImage,
    runs: []Run,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
};

const SpeechMode = enum { text, audio, inter };

/// Per-request speech state machine (modeling_lfm3_omni `_generate`): 6 text slots, 12 audio frames, repeating until
/// the text slot that emits `<|text_end|>`, then frames until an end-of-audio frame.
const SpeechState = struct {
    mode: SpeechMode = .text,
    speaking: bool = false,
    text_done: bool = false,
    slots_left: u32 = 6,
    hist: depth_mod.History = .{},
    rng: std.Random.DefaultPrng = std.Random.DefaultPrng.init(0),
    frames: std.ArrayList(speech_mod.Frame) = .empty,
    emitted: usize = 0,
};

const Slot = struct {
    state: runner.SeqState,
    sp: SpeechState = .{},
    /// Codebook-sum embedding of the frame just produced; fed as the next decode input.
    fb: arena_mod.VramSlice = undefined,
    fb_pending: bool = false,
    in_use: bool = false,
    req_id: u64 = 0,
    history: std.ArrayList(u32) = .empty,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: usize = 0,
    cached_prompt_tokens: usize = 0,
    keys: std.ArrayList(u32) = .empty,
    images: []mm.DecodedImage = &.{},
    runs: []Run = &.{},
    img_emb: arena_mod.VramSlice = undefined,
    /// Conv-ring snapshots (ascending token positions); snap `i` lives at `snap.va + i * conv_bytes`.
    snap: arena_mod.VramSlice = undefined,
    snap_pos: std.ArrayList(u32) = .empty,
    kv_copy_descs: arena_mod.VramSlice = undefined,
    last_used: u64 = 0,
};

pub const Lfm3Engine = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: EngineConfig,
    arena: arena_mod.VramArena,
    rn: runner.Runner,
    vision: ?vision_mod.Vision = null,
    audio: ?audio_mod.Audio = null,
    speech: ?speech_mod.Speech = null,
    speech_h: arena_mod.VramSlice = undefined,
    vcn_ctx: ?vcn.VcnContext = null,
    vcn_pool: ?vcn_pool_mod.VcnVisionPool = null,
    h: arena_mod.VramSlice,
    ids_scratch: []u32,
    slots: []Slot,
    waiting: std.ArrayList(Waiting) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos: backend_mod.EosSet = .{},
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    total_prefix_hits: u64 = 0,
    total_prefix_hit_tokens: u64 = 0,
    tick: u64 = 0,
    mixed_policy: chunk_policy.MixedBatchPolicy,
    prof: ?*prof_mod.ProfSession = null,

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: EngineConfig,
    ) !*Lfm3Engine {
        const eng = try allocator.create(Lfm3Engine);
        errdefer allocator.destroy(eng);
        eng.* = undefined;
        eng.allocator = allocator;
        eng.device = device;
        eng.cfg = cfg;
        eng.vision = null;
        eng.audio = null;
        eng.speech = null;
        eng.speech_h = undefined;
        eng.vcn_ctx = null;
        eng.vcn_pool = null;
        eng.prof = null;
        eng.waiting = .empty;
        eng.deltas = .empty;
        eng.next_req_id = 1;
        eng.eos = .{};
        eng.total_prefill_tokens_computed = 0;
        eng.total_decode_steps = 0;
        eng.total_requests_completed = 0;
        eng.total_requests_cancelled = 0;
        eng.total_prefix_hits = 0;
        eng.total_prefix_hit_tokens = 0;
        eng.tick = 0;
        const simd_cnt = device.simdCount(0);
        const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
        eng.mixed_policy = chunk_policy.MixedBatchPolicy.init(.{
            .cu_count = cu_count,
            .tp_world = 1,
            .tile_bm = 64,
            .min_fast_m = 192,
            .init_fast_m = 192,
            .fast_path_max_m = cfg.max_chunk,
            .max_chunk = cfg.max_chunk,
            .target_mixed_itl_ms = 15.0,
        });

        const k = try runner.loadKernels(allocator, io, device, hsaco_dir);
        eng.arena = try arena_mod.VramArena.init(device, 0, estimateVramBytes(cfg), mem_kind);
        errdefer eng.arena.deinit(device);
        {
            var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer pack.deinit();
            const w = try runner.loadWeights(allocator, device, &eng.arena, &pack);
            eng.rn = try runner.Runner.init(allocator, device, q, sig, k, w, &eng.arena, cfg.max_chunk, @intCast(cfg.max_active_seqs));
        }
        eng.vision = null;
        eng.audio = null;
        if (cfg.vision or cfg.audio) {
            var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer pack.deinit();
            if (cfg.vision and pack.getEntry("model.vision_tower.patchifier.weight") != null) {
                eng.vision = try vision_mod.Vision.init(allocator, io, device, q, sig, hsaco_dir, &eng.arena, &pack, cfg.max_image_patches);
            }
            if (cfg.audio and pack.getEntry("model.audio_encoder.downsample.conv_in.weight") != null) {
                eng.audio = try audio_mod.Audio.init(allocator, io, device, q, sig, hsaco_dir, &eng.arena, &pack);
            }
        }
        eng.speech = null;
        if (cfg.speech) {
            var pack = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer pack.deinit();
            if (pack.getEntry("model.depth_decoder.depth_linear.weight") != null and pack.getEntry("audio_tokenizer.decoder.lin.weight") != null) {
                eng.speech = try speech_mod.Speech.init(allocator, io, device, q, sig, hsaco_dir, &eng.arena, &pack);
                eng.speech_h = try eng.arena.alloc(C.hidden * 2, 256);
            }
        }
        eng.h = try eng.arena.alloc(@as(usize, cfg.max_chunk) * C.hidden * 2, 256);
        eng.ids_scratch = try allocator.alloc(u32, cfg.max_chunk);
        errdefer allocator.free(eng.ids_scratch);
        eng.slots = try allocator.alloc(Slot, cfg.max_active_seqs);
        errdefer allocator.free(eng.slots);
        for (eng.slots) |*sl| {
            sl.* = .{ .state = try runner.SeqState.init(allocator, device, &eng.arena, cfg.max_seq_len) };
            if (eng.speech != null) sl.fb = try eng.arena.alloc(C.hidden * 2, 256);
            if (eng.vision != null or eng.audio != null) sl.img_emb = try eng.arena.alloc(img_emb_bytes, 256);
            sl.snap = try eng.arena.alloc(snapCap(cfg) * runner.SeqState.conv_bytes, 256);
            sl.kv_copy_descs = try eng.arena.alloc(32 * @sizeOf(abi.Hix2BlitDesc), 64);
            try sl.snap_pos.ensureTotalCapacity(allocator, snapCap(cfg));
        }
        const prof_mode = prof_mod.parseProfModeEnv();
        if (prof_mode != .off) {
            if (prof_mod.ProfSession.init(allocator, device, q, prof_mode)) |p| {
                eng.prof = p;
                eng.syncProfMem();
            } else |_| {}
        }
        return eng;
    }

    pub fn deinit(self: *Lfm3Engine) void {
        if (self.prof) |p| {
            self.syncProfMem();
            p.printSummaryDebug();
            p.deinit(true);
            self.prof = null;
        }
        self.rn.deinit();
        if (self.audio) |*a| a.deinit();
        for (self.waiting.items) |wr| {
            self.allocator.free(wr.prompt_tokens);
            self.freeWaitingMedia(wr);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        if (self.vcn_pool) |*p| p.deinit(if (self.vcn_ctx) |*c| c else null, null);
        if (self.vcn_ctx) |*c| c.deinit();
        for (self.slots) |*sl| {
            self.releaseImages(sl);
            sl.keys.deinit(self.allocator);
            sl.history.deinit(self.allocator);
            sl.snap_pos.deinit(self.allocator);
            sl.sp.frames.deinit(self.allocator);
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.ids_scratch);
        self.arena.deinit(self.device);
        self.allocator.destroy(self);
    }

    fn freeWaitingMedia(self: *Lfm3Engine, wr: Waiting) void {
        for (wr.images) |*im| @constCast(im).deinit();
        self.allocator.free(wr.images);
        self.allocator.free(wr.keys);
        self.allocator.free(wr.runs);
    }

    fn releaseImages(self: *Lfm3Engine, sl: *Slot) void {
        for (sl.images) |*im| im.deinit();
        if (sl.images.len > 0) self.allocator.free(sl.images);
        if (sl.runs.len > 0) self.allocator.free(sl.runs);
        sl.images = &.{};
        sl.runs = &.{};
    }

    /// Hardware JPEG decode (VCN) is attached for this device.
    fn jpegAvailable(self: *const Lfm3Engine) bool {
        return if (self.vcn_ctx) |*vc| vc.probe.hasHardwareJpeg() else false;
    }

    /// Attach the VCN JPEG decoder of the DRM render node `drm_render_minor` (no-op without a vision tower).
    pub fn attachVcn(self: *Lfm3Engine, drm_render_minor: u32) !void {
        if (self.vision == null or drm_render_minor == 0) return; // JPEG decode only feeds the vision tower
        self.vcn_ctx = try vcn.VcnContext.openForRenderMinor(self.allocator, drm_render_minor);
        self.vcn_pool = try vcn_pool_mod.VcnVisionPool.init(self.device, 0);
    }

    const VcnJob = vcn_pool_mod.VcnJob;

    fn submitVcn(self: *Lfm3Engine, slot_idx: usize, jb: []const u8) !VcnJob {
        const vc = if (self.vcn_ctx) |*c| c else return error.UnsupportedImageFormat;
        return self.vcn_pool.?.submitJpeg(vc, self.rn.q, slot_idx, jb);
    }

    fn finishVcn(self: *Lfm3Engine, job: VcnJob) !vision_mod.Vision.Frame {
        const f = try self.vcn_pool.?.finishJpeg(&self.vcn_ctx.?, job);
        return .{ .src = .{ .nv12 = .{ .y_va = f.y_va, .uv_va = f.uv_va, .y_pitch = f.y_pitch, .uv_pitch = f.uv_pitch, .is_gray = f.is_gray } }, .width = f.width, .height = f.height };
    }

    fn markVcnSlotGpuBusy(self: *Lfm3Engine, slot_idx: usize) !void {
        try self.vcn_pool.?.markSlotGpuBusy(self.rn.q, slot_idx);
    }

    /// Encode image `run.img` into the slot's embedding buffer (once).
    fn encodeRun(self: *Lfm3Engine, sl: *Slot, run: *Run) !void {
        const img = &sl.images[run.img];
        if (run.audio and img.is_seg) {
            // soundtrack of a video: one encode of the whole clip, then every segment run takes its slice
            const owner = img.audio_owner;
            const out_va = try self.audio.?.encodeAsync(self.allocator, sl.images[owner].audio_f32.?);
            for (sl.runs) |*r| {
                const ri = &sl.images[r.img];
                if (!r.audio or !ri.is_seg or ri.audio_owner != owner or r.encoded) continue;
                try self.copyBytes(sl.img_emb.va + @as(u64, r.emb_off) * audio_mod.out_dim * 2, out_va + @as(u64, ri.audio_start) * audio_mod.out_dim * 2, @as(usize, r.len) * audio_mod.out_dim * 2);
                r.encoded = true;
            }
            return;
        }
        if (run.audio) {
            const out_va = try self.audio.?.encodeAsync(self.allocator, img.audio_f32.?);
            try self.copyBytes(sl.img_emb.va + @as(u64, run.emb_off) * audio_mod.out_dim * 2, out_va, @as(usize, run.len) * audio_mod.out_dim * 2);
            run.encoded = true;
            return;
        }
        const grid = try prep.smartResize(img.height, img.width);
        const vis = &self.vision.?;
        const out_va = if (img.second) |sec| blk: {
            const ja: ?VcnJob = if (img.jpeg_bytes) |jb| try self.submitVcn(0, jb) else null;
            const jb_job: ?VcnJob = if (sec.jpeg_bytes) |jb2| try self.submitVcn(1, jb2) else null;
            const fa: vision_mod.Vision.Frame = if (ja) |j| try self.finishVcn(j) else .{ .src = .{ .rgb = img.rgb }, .width = img.width, .height = img.height };
            const fb: vision_mod.Vision.Frame = if (jb_job) |j| try self.finishVcn(j) else .{ .src = .{ .rgb = sec.rgb }, .width = sec.width, .height = sec.height };
            const va = try vis.encodePairDualAsync(fa, fb, grid);
            if (ja != null) try self.markVcnSlotGpuBusy(0);
            if (jb_job != null) try self.markVcnSlotGpuBusy(1);
            break :blk va;
        } else if (img.jpeg_bytes) |jb| blk: {
            const j = try self.submitVcn(0, jb);
            const fa = try self.finishVcn(j);
            const va = try vis.encodeImageAsync(fa.src, fa.width, fa.height, grid);
            try self.markVcnSlotGpuBusy(0);
            break :blk va;
        } else try vis.encodeImageAsync(.{ .rgb = img.rgb }, img.width, img.height, grid);
        try self.copyBytes(sl.img_emb.va + @as(u64, run.emb_off) * vision_mod.out_dim * 2, out_va, @as(usize, run.len) * vision_mod.out_dim * 2);
        run.encoded = true;
    }

    /// Overwrite the rows of `h_base_va` (positions `start_pos..start_pos+m`) that are image placeholders with embeddings.
    fn spliceImages(self: *Lfm3Engine, sl: *Slot, start_pos: u32, m: u32, h_base_va: u64) !void {
        const row_bytes: u64 = vision_mod.out_dim * 2;
        for (sl.runs) |*run| {
            const lo = @max(run.start, start_pos);
            const hi = @min(run.start + run.len, start_pos + m);
            if (lo >= hi) continue;
            if (!run.encoded) try self.encodeRun(sl, run);
            try self.copyBytes(h_base_va + @as(u64, lo - start_pos) * row_bytes, sl.img_emb.va + (@as(u64, run.emb_off) + (lo - run.start)) * row_bytes, @as(usize, hi - lo) * row_bytes);
        }
    }

    pub fn setEosTokens(self: *Lfm3Engine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn enqueue(
        self: *Lfm3Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        // io_uring_http frees `images` ONLY on enqueue error; on success this engine owns them.
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.InvalidPromptLength;
        if (sampling.speech != 0 and self.speech == null) return error.UnsupportedMediaType;
        for (prompt_tokens) |t| if (t >= C.vocab_size) return error.InvalidToken;
        const keys = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(keys);
        var runs = std.ArrayList(Run).empty;
        errdefer runs.deinit(self.allocator);
        var total_img_tokens: u32 = 0;
        var i: usize = 0;
        while (i < prompt_tokens.len) {
            const tid = prompt_tokens[i];
            if (tid != image_token_id and tid != audio_token_id) {
                i += 1;
                continue;
            }
            const is_audio = tid == audio_token_id;
            var j = i;
            while (j < prompt_tokens.len and prompt_tokens[j] == tid) j += 1;
            const k = runs.items.len;
            if (k >= images.len) return error.ImageCountMismatch;
            const img = &images[k];
            if (is_audio and img.is_seg) {
                if (self.audio == null) return error.VisionNotAvailable;
                if (img.audio_owner >= images.len or images[img.audio_owner].audio_f32 == null) return error.ImageCountMismatch;
            } else if (is_audio != (img.audio_f32 != null)) return error.ImageCountMismatch;
            var h0: u64 = undefined;
            if (is_audio and img.is_seg) {
                const pcm = images[img.audio_owner].audio_f32.?;
                if (pcm.len > audio_mod.max_samples) return error.AudioTooLong;
                if (img.audio_tokens != j - i or img.audio_start + img.audio_tokens > audio_mod.tokenCount(pcm.len)) return error.ImageTokenCountMismatch;
                h0 = std.hash.Wyhash.hash(0xA0D10 ^ @as(u64, img.audio_start), std.mem.sliceAsBytes(pcm));
            } else if (is_audio) {
                if (self.audio == null) return error.VisionNotAvailable;
                const pcm = img.audio_f32.?;
                if (pcm.len > audio_mod.max_samples) return error.AudioTooLong;
                if (audio_mod.tokenCount(pcm.len) != j - i) return error.ImageTokenCountMismatch;
                h0 = std.hash.Wyhash.hash(0xA0D10, std.mem.sliceAsBytes(pcm));
            } else {
                if (self.vision == null) return error.VisionNotAvailable;
                if (img.rgb.len == 0 and !(img.jpeg_bytes != null and self.jpegAvailable())) return error.UnsupportedImageFormat;
                if (prep.tokenCount(img.width, img.height) != j - i) return error.ImageTokenCountMismatch;
                if (prep.smartResize(img.height, img.width) catch null == null) return error.InvalidImageAspect;
                h0 = std.hash.Wyhash.hash(@as(u64, img.width) << 32 | img.height, if (img.jpeg_bytes) |jb| jb else img.rgb);
                if (img.second) |sec| {
                    if (sec.rgb.len == 0 and !(sec.jpeg_bytes != null and self.jpegAvailable())) return error.UnsupportedImageFormat;
                    h0 = std.hash.Wyhash.hash(h0 ^ 0x71DE0, if (sec.jpeg_bytes) |jb| jb else sec.rgb);
                }
            }
            if (total_img_tokens + (j - i) > max_image_tokens) return error.TooManyImageTokens;
            for (0..j - i) |t| keys[i + t] = 0x8000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(h0, std.mem.asBytes(&@as(u64, t))) & 0x7fff_ffff));
            try runs.append(self.allocator, .{ .start = @intCast(i), .len = @intCast(j - i), .img = @intCast(k), .emb_off = total_img_tokens, .audio = is_audio });
            total_img_tokens += @intCast(j - i);
            i = j;
        }
        if (runs.items.len != images.len) return error.ImageCountMismatch;
        const copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(copy);
        const run_slice = try runs.toOwnedSlice(self.allocator);
        errdefer self.allocator.free(run_slice);
        const req_id = self.next_req_id;
        self.next_req_id += 1;
        try self.waiting.append(self.allocator, .{ .req_id = req_id, .prompt_tokens = copy, .keys = keys, .images = images, .runs = run_slice, .sampling = sampling, .eos_token_id = eos_token_id });
        prof_mod.usdtProbe2("hix2", "req_enqueue", req_id, copy.len);
        if (self.prof) |p| p.onEnqueue(req_id, copy.len);
        return req_id;
    }

    pub fn cancelRequest(self: *Lfm3Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |wr, i| {
            if (wr.req_id == req_id) {
                self.allocator.free(wr.prompt_tokens);
                self.freeWaitingMedia(wr);
                _ = self.waiting.orderedRemove(i);
                self.total_requests_cancelled += 1;
                prof_mod.usdtProbe2("hix2", "req_cancel", req_id, 0);
                if (self.prof) |p| p.onCancel(req_id);
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                self.deltas.append(self.allocator, .{
                    .req_id = req_id,
                    .token_id = 0,
                    .finished = true,
                    .finish_reason = "cancelled",
                    .prompt_tokens = sl.prompt_len,
                    .completion_tokens = sl.generated_count,
                    .cached_prompt_tokens = sl.cached_prompt_tokens,
                }) catch {};
                sl.in_use = false;
                self.releaseImages(sl);
                self.total_requests_cancelled += 1;
                prof_mod.usdtProbe2("hix2", "req_cancel", req_id, 0);
                if (self.prof) |p| p.onCancel(req_id);
                return true;
            }
        }
        return false;
    }

    fn commonPrefix(a: []const u32, b: []const u32) usize {
        const n = @min(a.len, b.len);
        var i: usize = 0;
        while (i < n and a[i] == b[i]) i += 1;
        return i;
    }

    const Hit = struct { src: ?*Slot = null, pos: u32 = 0, snap_idx: usize = 0 };

    /// Longest snapshot position, over all slots, inside the prompt's common prefix with that slot's tokens. Never
    /// the whole prompt: at least one token must be prefilled to get logits.
    fn findHit(self: *Lfm3Engine, prompt: []const u32) Hit {
        var best = Hit{};
        for (self.slots) |*s| {
            if (s.snap_pos.items.len == 0) continue;
            const n = commonPrefix(s.keys.items, prompt);
            for (s.snap_pos.items, 0..) |sp, i| {
                if (sp <= n and sp < prompt.len and sp > best.pos) best = .{ .src = s, .pos = sp, .snap_idx = i };
            }
        }
        return best;
    }

    /// Idle slot to evict: never-used first, then least recently used. `skip` is kept unless it is the only one.
    fn pickIdle(self: *Lfm3Engine, skip: ?*Slot) ?*Slot {
        var best: ?*Slot = null;
        var best_key: u64 = std.math.maxInt(u64);
        for (self.slots) |*s| {
            if (s.in_use or s == skip) continue;
            const key: u64 = if (s.snap_pos.items.len == 0) 0 else s.last_used;
            if (key < best_key) {
                best = s;
                best_key = key;
            }
        }
        return best;
    }

    fn copyBytes(self: *Lfm3Engine, dst: u64, src: u64, n: usize) !void {
        try self.device.submitCopyAsync(self.rn.q, dst, src, n, null);
    }

    /// Copy K/V of the first `tokens` positions from `src` into `dst` (every attention layer) + optional conv snap/restore
    /// in a single batched blit without syncing.
    fn copyKvPrefix(self: *Lfm3Engine, dst_sl: *const Slot, src_sl: *const Slot, tokens: u32, snap_k: usize, snap_idx: usize) !void {
        const dst = &dst_sl.state;
        const src = &src_sl.state;
        const n = runner.SeqState.kvPrefixBytes(tokens);
        var descs: [32]abi.Hix2BlitDesc = undefined;
        var nd: usize = 0;
        for (0..C.layers) |li| {
            if (src.k_cache[li] == 0) continue;
            descs[nd] = .{ .dst_va = dst.k_cache[li], .src_va = src.k_cache[li], .nbytes = n, .flags = 0 };
            nd += 1;
            descs[nd] = .{ .dst_va = dst.v_cache[li], .src_va = src.v_cache[li], .nbytes = n, .flags = 0 };
            nd += 1;
        }
        if (snap_k > 0) {
            descs[nd] = .{ .dst_va = dst_sl.snap.va, .src_va = src_sl.snap.va, .nbytes = snap_k * runner.SeqState.conv_bytes, .flags = 0 };
            nd += 1;
        }
        descs[nd] = .{
            .dst_va = dst.conv_all.va,
            .src_va = src_sl.snap.va + snap_idx * runner.SeqState.conv_bytes,
            .nbytes = runner.SeqState.conv_bytes,
            .flags = 0,
        };
        nd += 1;
        try self.device.copyH2D(self.arena.buf, dst_sl.kv_copy_descs.offset, std.mem.sliceAsBytes(descs[0..nd]));
        try self.device.submitCopyBatchAsync(self.rn.q, dst_sl.kv_copy_descs.va, 0, @intCast(nd), null);
    }

    /// Record the slot's current conv rings as the snapshot for token position `pos`.
    fn snapshot(self: *Lfm3Engine, sl: *Slot, pos: usize) !void {
        const last: ?u32 = if (sl.snap_pos.items.len > 0) sl.snap_pos.items[sl.snap_pos.items.len - 1] else null;
        if (last != null and last.? >= pos) return;
        if (sl.snap_pos.items.len >= snapCap(self.cfg)) return;
        try self.copyBytes(sl.snap.va + sl.snap_pos.items.len * runner.SeqState.conv_bytes, sl.state.conv_all.va, runner.SeqState.conv_bytes);
        sl.snap_pos.appendAssumeCapacity(@intCast(pos));
    }

    fn admitWaiting(self: *Lfm3Engine) !void {
        while (self.waiting.items.len > 0) {
            const wr0 = self.waiting.items[0];
            const hit = self.findHit(wr0.keys);
            var tgt: ?*Slot = self.pickIdle(hit.src);
            if (tgt == null and hit.src != null and !hit.src.?.in_use) tgt = hit.src;
            const sl = tgt orelse break;
            const wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);
            defer self.allocator.free(wr.keys);
            self.releaseImages(sl);
            sl.images = wr.images;
            sl.runs = wr.runs;
            if (hit.src) |src| {
                if (src != sl) {
                    const k = hit.snap_idx + 1;
                    try self.copyKvPrefix(sl, src, hit.pos, k, hit.snap_idx);
                    sl.snap_pos.clearRetainingCapacity();
                    sl.snap_pos.appendSliceAssumeCapacity(src.snap_pos.items[0..k]);
                } else {
                    sl.snap_pos.shrinkRetainingCapacity(hit.snap_idx + 1);
                    try self.copyBytes(sl.state.conv_all.va, sl.snap.va + hit.snap_idx * runner.SeqState.conv_bytes, runner.SeqState.conv_bytes);
                }
                self.total_prefix_hits += 1;
                self.total_prefix_hit_tokens += hit.pos;
            } else {
                try sl.state.reset(self.allocator, self.device, &self.arena);
                sl.snap_pos.clearRetainingCapacity();
            }
            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
            sl.keys.clearRetainingCapacity();
            try sl.keys.appendSlice(self.allocator, wr.keys);
            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.prompt_len = wr.prompt_tokens.len;
            sl.processed_pos = hit.pos;
            sl.cached_prompt_tokens = if (hit.src != null) hit.pos else 0;
            sl.generated_count = 0;
            sl.fb_pending = false;
            sl.sp.frames.clearRetainingCapacity();
            sl.sp = .{ .frames = sl.sp.frames, .rng = std.Random.DefaultPrng.init(wr.sampling.seed ^ 0x5EEC_4A11) };
            if (wr.sampling.speech != 0) {
                const marker = wr.prompt_tokens[wr.prompt_tokens.len - 1];
                if (marker == audio_start_id) sl.sp.mode = .audio else if (marker == mixed_start_id) sl.sp.mode = .inter;
            }
            self.tick += 1;
            sl.last_used = self.tick;
            prof_mod.usdtProbe2("hix2", "req_admit", sl.req_id, sl.cached_prompt_tokens);
            if (self.prof) |p| {
                p.onAdmit(sl.req_id, sl.cached_prompt_tokens);
                p.onReqContext(sl.req_id, sl.prompt_len, sl.snap_pos.items.len);
            }
        }
    }

    fn slotIsSpeaking(sl: *const Slot) bool {
        return sl.sampling.speech != 0 and (sl.sp.mode == .audio or (sl.sp.mode == .inter and sl.sp.speaking));
    }

    fn uniform(sl: *const Slot) f32 {
        return if (sl.sampling.temperature > 0.0) util.sampling.randU01FromSeed(sl.sampling.seed, sl.generated_count) else 0.0;
    }

    /// Prefill `toks` of `sl` at `start_pos`; returns the sampled next token when `want_tok`.
    fn prefillChunk(self: *Lfm3Engine, sl: *Slot, toks: []const u32, start_pos: u32, want_tok: bool) !u32 {
        const m: u32 = @intCast(toks.len);
        try self.rn.embed(&self.arena, toks, self.h.va);
        if (sl.runs.len > 0) try self.spliceImages(sl, start_pos, m, self.h.va);
        const ref = [_]runner.SeqRef{.{ .st = &sl.state, .start_pos = start_pos, .rows = m }};
        if (!want_tok) {
            try self.rn.forwardBatch(&ref, self.h.va, null);
            return 0;
        }
        try self.rn.forwardBatchAsync(&ref, self.h.va, null);
        if (slotIsSpeaking(sl)) return 0;
        var out: [1]u32 = undefined;
        try self.rn.sampleRows(self.h.va + @as(u64, m - 1) * C.hidden * 2, &.{sl.sampling}, &.{uniform(sl)}, &out);
        return out[0];
    }

    fn computePrefillChunkLen(sl: *const Slot, max_tokens_cap: usize) usize {
        var chunk_len = @min(max_tokens_cap, sl.prompt_len - sl.processed_pos);
        // End a chunk at the end of an image so a snapshot exists right after it: a later prompt that shares the
        // image can then skip both its prefill and its vision encode.
        for (sl.runs) |run| {
            const end: usize = run.start + run.len;
            if (end > sl.processed_pos and end < sl.processed_pos + chunk_len) chunk_len = end - sl.processed_pos;
        }
        return chunk_len;
    }

    fn finishPrefillChunk(self: *Lfm3Engine, sl: *Slot, chunk_len: usize, is_last: bool, tok: u32, last_row_va: u64) !void {
        sl.processed_pos += chunk_len;
        self.total_prefill_tokens_computed += chunk_len;
        try self.snapshot(sl, sl.processed_pos);
        if (!is_last) return;
        if (sl.sampling.max_tokens == 0) {
            try self.deltas.append(self.allocator, .{
                .req_id = sl.req_id,
                .token_id = 0,
                .finished = true,
                .finish_reason = "length",
                .prompt_tokens = sl.prompt_len,
                .completion_tokens = 0,
                .cached_prompt_tokens = sl.cached_prompt_tokens,
            });
            sl.in_use = false;
            self.releaseImages(sl);
            self.total_requests_completed += 1;
        } else if (sl.sampling.speech != 0) {
            try self.advance(sl, tok, last_row_va);
        } else {
            try self.record(sl, tok);
        }
    }

    /// One decode token for every slot in `batch`, optionally fused with one prefill slot chunk `pf_opt`.
    fn runDecodeAndOptionalPrefill(self: *Lfm3Engine, batch: []const *Slot, pf_opt: ?*Slot, need_sync_after: bool) !void {
        const n = batch.len;
        var refs: [max_batch_slots + 1]runner.SeqRef = undefined;
        var sps: [max_batch_slots + 1]api.SamplingParams = undefined;
        var us: [max_batch_slots + 1]f32 = undefined;
        var out: [max_batch_slots + 1]u32 = @splat(0);
        var all_speaking = true;

        for (batch, 0..) |sl, i| {
            self.ids_scratch[i] = sl.history.items[sl.history.items.len - 1];
            refs[i] = .{ .st = &sl.state, .start_pos = @intCast(sl.processed_pos), .rows = 1 };
            sps[i] = sl.sampling;
            us[i] = uniform(sl);
            if (!slotIsSpeaking(sl)) all_speaking = false;
        }

        var pf_chunk: usize = 0;
        var pf_is_last = false;
        var pf_want_tok = false;
        var pf_tok: u32 = 0;
        var total_rows: usize = n;
        var n_refs: usize = n;

        var ts0: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts0);
        if (pf_opt == null and !all_speaking and self.rn.mega_enabled and n >= 1 and n <= 16) {
            var embed_mask: u32 = 0;
            for (batch, 0..) |sl, i| {
                if (sl.fb_pending) {
                    try self.copyBytes(self.h.va + @as(u64, i) * C.hidden * 2, sl.fb.va, C.hidden * 2);
                    sl.fb_pending = false;
                } else {
                    embed_mask |= (@as(u32, 1) << @intCast(i));
                }
            }
            try self.rn.decodeMegaStep(refs[0..n], self.h.va, self.ids_scratch[0..n], embed_mask, sps[0..n], us[0..n], out[0..n]);
        } else {
            if (pf_opt) |pf| {
                const avail: usize = self.mixed_policy.prefillBudget(n);
                pf_chunk = computePrefillChunkLen(pf, avail);
                pf_is_last = pf.processed_pos + pf_chunk == pf.prompt_len;
                pf_want_tok = pf_is_last and pf.sampling.max_tokens > 0;
                const pf_toks = pf.history.items[pf.processed_pos..][0..pf_chunk];
                @memcpy(self.ids_scratch[n .. n + pf_chunk], pf_toks);
                refs[n] = .{ .st = &pf.state, .start_pos = @intCast(pf.processed_pos), .rows = @intCast(pf_chunk) };
                sps[n] = pf.sampling;
                us[n] = uniform(pf);
                total_rows += pf_chunk;
                n_refs += 1;
            }

            try self.rn.embed(&self.arena, self.ids_scratch[0..total_rows], self.h.va);
            for (batch, 0..) |sl, i| {
                if (!sl.fb_pending) continue;
                try self.copyBytes(self.h.va + @as(u64, i) * C.hidden * 2, sl.fb.va, C.hidden * 2);
                sl.fb_pending = false;
            }
            if (pf_opt) |pf| {
                if (pf.runs.len > 0) {
                    try self.spliceImages(pf, @intCast(pf.processed_pos), @intCast(pf_chunk), self.h.va + @as(u64, n) * C.hidden * 2);
                }
            }

            try self.rn.forwardBatchAsync(refs[0..n_refs], self.h.va, null);

            var synced = false;
            const pf_sample_cpu = if (pf_opt) |pf| pf_want_tok and !slotIsSpeaking(pf) else false;
            const fuse_pf_sample = !all_speaking and pf_sample_cpu and pf_chunk == 1 and (n + 1 <= self.rn.max_batch);
            if (!all_speaking) {
                if (fuse_pf_sample) {
                    try self.rn.sampleRows(self.h.va, sps[0 .. n + 1], us[0 .. n + 1], out[0 .. n + 1]);
                    pf_tok = out[n];
                    synced = true;
                } else {
                    try self.rn.sampleRows(self.h.va, sps[0..n], us[0..n], out[0..n]);
                    synced = true;
                }
            }
            if (pf_sample_cpu and !fuse_pf_sample) {
                var pf_out: [1]u32 = undefined;
                const pf_last_va = self.h.va + @as(u64, n + pf_chunk - 1) * C.hidden * 2;
                try self.rn.sampleRows(pf_last_va, &.{pf_opt.?.sampling}, &.{uniform(pf_opt.?)}, &pf_out);
                pf_tok = pf_out[0];
                synced = true;
            }
            if (need_sync_after and !synced) {
                try self.rn.sync();
            }
        }
        var ts1: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts1);
        const step_ns: i128 = (@as(i128, ts1.sec) - @as(i128, ts0.sec)) * 1_000_000_000 +
            (@as(i128, ts1.nsec) - @as(i128, ts0.nsec));
        if (step_ns > 0) {
            self.mixed_policy.observeStep(n, pf_chunk, @as(f64, @floatFromInt(step_ns)) / 1.0e6);
        }

        if (pf_opt) |pf| {
            const pf_last_va = self.h.va + @as(u64, n + pf_chunk - 1) * C.hidden * 2;
            try self.finishPrefillChunk(pf, pf_chunk, pf_is_last, pf_tok, pf_last_va);
        }
        for (batch, 0..) |sl, i| {
            sl.processed_pos += 1;
            self.total_decode_steps += 1;
            if (sl.sampling.speech != 0) {
                try self.advance(sl, out[i], self.h.va + @as(u64, i) * C.hidden * 2);
            } else try self.record(sl, out[i]);
        }
    }

    pub fn step(self: *Lfm3Engine) !bool {
        try self.admitWaiting();
        // Slots already decoding at the start of the step join one batched decode; the rest prefill a chunk.
        var batch: [max_batch_slots]*Slot = undefined;
        var nb: usize = 0;
        var pf_slots: [max_batch_slots]*Slot = undefined;
        var npf: usize = 0;
        for (self.slots) |*sl| {
            if (!sl.in_use) continue;
            if (sl.processed_pos >= sl.prompt_len) {
                if (nb < max_batch_slots) {
                    batch[nb] = sl;
                    nb += 1;
                }
            } else if (npf < pf_slots.len) {
                pf_slots[npf] = sl;
                npf += 1;
            }
        }
        if (nb == 0 and npf == 0) return false;

        const t0_ns: u64 = if (self.prof != null) prof_mod.nowMonotonicNs() else 0;
        const dec_before = self.total_decode_steps;
        const pf_tok_before = self.total_prefill_tokens_computed;
        const had_decode = (nb > 0);
        const pf_budget = self.mixed_policy.prefillBudget(nb);
        var pf_idx: usize = 0;
        if (nb > 0 and npf > 0 and pf_budget > 0) {
            // Fuse the decode batch with the first prefill slot's chunk in one backbone pass.
            try self.runDecodeAndOptionalPrefill(batch[0..nb], pf_slots[0], false);
            pf_idx = 1;
            nb = 0;
        }
        if (!had_decode) {
            while (pf_idx < npf) : (pf_idx += 1) {
                const sl = pf_slots[pf_idx];
                const chunk_len = computePrefillChunkLen(sl, self.cfg.max_chunk);
                const is_last = sl.processed_pos + chunk_len == sl.prompt_len;
                const tok = try self.prefillChunk(sl, sl.history.items[sl.processed_pos..][0..chunk_len], @intCast(sl.processed_pos), is_last and sl.sampling.max_tokens > 0);
                try self.finishPrefillChunk(sl, chunk_len, is_last, tok, self.h.va + @as(u64, chunk_len - 1) * C.hidden * 2);
            }
        }
        if (nb > 0) try self.runDecodeAndOptionalPrefill(batch[0..nb], null, false);
        prof_mod.usdtProbe2("hix2", "lfm3_step", nb + npf, self.total_prefill_tokens_computed -| pf_tok_before);
        if (self.prof) |p| {
            const sig_ts = self.device.readSignalTs(self.rn.sig);
            const gpu_ticks = sig_ts.end_ts -| sig_ts.start_ts;
            const dec_n: usize = @intCast(self.total_decode_steps -| dec_before);
            const pf_toks: usize = @intCast(self.total_prefill_tokens_computed -| pf_tok_before);
            p.recordStepEx(prof_mod.nowMonotonicNs() -| t0_ns, gpu_ticks, dec_n, npf, pf_toks, false, self.rn.batched, false, 0);
            for (self.slots) |sl| {
                if (sl.in_use) p.onReqContext(sl.req_id, sl.prompt_len + sl.generated_count, sl.snap_pos.items.len);
            }
            self.syncProfMem();
        }
        return true;
    }

    fn record(self: *Lfm3Engine, sl: *Slot, tok: u32) !void {
        return self.emit(sl, tok, tok, if (self.eos.contains(sl.eos_token_id, tok)) "stop" else null, true, null);
    }

    /// Publish one generated slot. `key` is its prefix-cache key; `stop` ends the request with that reason.
    fn emit(self: *Lfm3Engine, sl: *Slot, tok: u32, key: u32, stop: ?[]const u8, emit_text: bool, audio: ?[]i16) !void {
        sl.generated_count += 1;
        const hit_len = sl.generated_count >= sl.sampling.max_tokens or sl.history.items.len + 1 >= self.cfg.max_seq_len;
        const finished = stop != null or hit_len;
        if (!finished) {
            try sl.history.append(self.allocator, tok);
            try sl.keys.append(self.allocator, key);
        }
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .emit_text = emit_text,
            .audio = audio,
            .finished = finished,
            .finish_reason = if (stop) |r| r else if (hit_len) "length" else "",
            .prompt_tokens = sl.prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
        if (finished) {
            // Finished before the last sampled token entered the rings: history.len == tokens consumed.
            if (sl.processed_pos == sl.history.items.len) try self.snapshot(sl, sl.processed_pos);
            self.tick += 1;
            sl.last_used = self.tick;
            sl.in_use = false;
            self.releaseImages(sl);
            self.total_requests_completed += 1;
        }
        prof_mod.usdtProbe2("hix2", "req_token", sl.req_id, tok);
        if (self.prof) |p| p.onToken(sl.req_id, tok, finished);
    }

    /// Speech request: decide what the slot just computed (hidden row at `row_va`, text token `tok` sampled from it)
    /// is, per the generation state machine, and publish it.
    fn advance(self: *Lfm3Engine, sl: *Slot, tok: u32, row_va: u64) !void {
        const sp = &sl.sp;
        const spc = &self.speech.?;
        const inter = sp.mode == .inter;
        const will_len = sl.generated_count + 1 >= sl.sampling.max_tokens or sl.history.items.len + 1 >= self.cfg.max_seq_len;
        if (sp.mode == .audio or (inter and sp.speaking)) {
            try self.rn.finalNormAsync(row_va, self.speech_h.va, 1);
            var perm: [depth_mod.num_codebooks]u8 = undefined;
            for (&perm, 0..) |*p, i| p.* = @intCast(i);
            sp.rng.random().shuffle(u8, &perm);
            var codes: speech_mod.Frame = undefined;
            try spc.depth.frame(self.speech_h.va, &perm, .{}, &sp.hist, sp.rng.random(), &codes);
            var is_eos = false;
            for (codes) |c| is_eos = is_eos or c == depth_mod.eos_code;
            if (is_eos) {
                codes = @splat(depth_mod.eos_code);
                sp.mode = .text;
            } else {
                sp.hist.push(&codes);
                try sp.frames.append(self.allocator, codes);
            }
            const pcm = try spc.pcmAfter(self.allocator, sp.frames.items, &sp.emitted, is_eos or will_len);
            errdefer self.allocator.free(pcm);
            try spc.feedback(&codes, sl.fb.va);
            sl.fb_pending = true;
            if (inter and !sp.text_done) self.blockStep(sp);
            const key: u32 = 0x8000_0000 | @as(u32, @truncate(std.hash.Wyhash.hash(0xF2A3E, std.mem.asBytes(&codes)) & 0x7fff_ffff));
            return self.emit(sl, speech_mod.audio_out_token_id, key, null, false, if (pcm.len > 0) pcm else null);
        }
        var stop: ?[]const u8 = null;
        var text = true;
        if (tok == text_end_id) {
            text = false;
            if (inter) {
                sp.text_done = true;
                sp.speaking = true;
            } else stop = "stop";
        } else if (tok == im_end_id) {
            text = false;
            stop = "stop";
        } else if (!inter) {
            if (tok == audio_start_id) {
                sp.mode = .audio;
                text = false;
            } else if (tok == mixed_start_id) {
                sp.mode = .inter;
                sp.slots_left = 6;
                sp.speaking = false;
                sp.text_done = false;
                text = false;
            }
        }
        if (inter and !sp.text_done) self.blockStep(sp);
        // A request ending on a text slot still owes the audio tail that was held back.
        var tail: ?[]i16 = null;
        if ((stop != null or will_len) and sp.frames.items.len > 0) {
            const t = try spc.pcmAfter(self.allocator, sp.frames.items, &sp.emitted, true);
            if (t.len > 0) tail = t else self.allocator.free(t);
        }
        return self.emit(sl, tok, tok, stop, text, tail);
    }

    /// Interleaved cadence: 6 text slots, then 12 audio frames, repeating.
    fn blockStep(self: *Lfm3Engine, sp: *SpeechState) void {
        _ = self;
        sp.slots_left -= 1;
        if (sp.slots_left == 0) {
            sp.speaking = !sp.speaking;
            sp.slots_left = if (sp.speaking) 12 else 6;
        }
    }

    pub fn takeDeltas(self: *Lfm3Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const slice = try allocator.dupe(backend_mod.TokenDelta, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return slice;
    }

    pub fn hasActiveWork(self: *const Lfm3Engine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| if (sl.in_use) return true;
        return false;
    }

    pub fn snapshotMetrics(self: *const Lfm3Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| active += @intFromBool(sl.in_use);
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = 1,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
            .total_radix_hits = self.total_prefix_hits,
        };
    }

    pub fn modelInfo(self: *const Lfm3Engine) backend_mod.ModelInfo {
        return .{
            .arch = .lfm3_omni,
            .quant_format = .none,
            .chat_template = .lfm3,
            .vocab_size = C.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = true,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .image_token_id = image_token_id,
            .supports_vision = self.vision != null,
            .has_vcn = self.jpegAvailable(),
            .audio_token_count = if (self.audio != null) audio_mod.tokenCount else null,
            .audio_token_id = audio_token_id,
            .image_token_count = if (self.vision != null) prep.tokenCount else null,
            .vision_start_id = if (self.vision != null or self.audio != null) vision_start_id else 0,
            .vision_end_id = if (self.vision != null or self.audio != null) vision_end_id else 0,
        };
    }

    pub fn clearRadixCache(self: *Lfm3Engine) void {
        for (self.slots) |*sl| {
            if (!sl.in_use) sl.snap_pos.clearRetainingCapacity();
        }
    }

    pub fn backend(self: *Lfm3Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(Lfm3Engine, self);
    }

    pub fn syncProfMem(self: *Lfm3Engine) void {
        const p = self.prof orelse return;
        const kv_tot: u64 = self.slots.len * runner.SeqState.bytes(self.cfg.max_seq_len);
        const scratch_tot: u64 = runner.Runner.bytes(self.cfg.max_chunk, @intCast(self.cfg.max_active_seqs));
        var kv_used_bytes: u64 = 0;
        for (self.slots) |sl| {
            if (sl.in_use) kv_used_bytes += runner.SeqState.bytes(self.cfg.max_seq_len);
        }
        p.updateMem(.{
            .vram_weights_bytes = self.arena.offset -| kv_tot -| scratch_tot,
            .vram_kv_bytes = kv_tot,
            .vram_kv_active_bytes = kv_used_bytes,
            .vram_kv_free_bytes = kv_tot -| kv_used_bytes,
            .vram_scratch_bytes = scratch_tot,
            .vram_aql_graph_bytes = self.rn.graph_cache.totalVramBytes(),
        });
    }

    pub fn formatProfileJson(self: *const Lfm3Engine, allocator: std.mem.Allocator) !?[]u8 {
        const p = self.prof orelse return null;
        return try p.formatJsonAlloc(allocator);
    }

    pub fn profSessionOpaque(self: *const Lfm3Engine) ?*anyopaque {
        return if (self.prof) |p| @ptrCast(p) else null;
    }
};

test "Lfm3 MixedBatchPolicy caps total decode+prefill tokens to dense tile_bm=64" {
    var mp = chunk_policy.MixedBatchPolicy.init(.{
        .cu_count = 72,
        .tp_world = 1,
        .tile_bm = 64,
        .fast_path_max_m = 576,
        .max_chunk = 576,
    });
    const cap_c2 = mp.mixedTotalCap(2);
    try std.testing.expectEqual(@as(usize, 64), cap_c2);
    try std.testing.expectEqual(@as(usize, 62), cap_c2 -| 2);
    try std.testing.expectEqual(@as(usize, 0), mp.prefillBudget(64));
}
