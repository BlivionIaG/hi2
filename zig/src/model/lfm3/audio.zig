//! LFM3 audio encoder: mel front end -> conv2d downsampler (8x in time) -> 17-layer LFM2 trunk (10 gated k=3 convs,
//! 7 sliding-window-32 attention layers, head_dim 96) -> RMSNorm -> LayerNorm/Linear/GELU/Linear projector.
//! 16 kHz mono f32 samples in, `[ceil(F/8), 2048]` f16 embeddings out (12.5 tokens per second).
const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const block_ops = @import("block_ops.zig");
const BlockOps = block_ops.BlockOps;

pub const sample_rate: u32 = 16000;
pub const win: u32 = 400;
pub const hop: u32 = 160;
pub const n_bins: u32 = 201;
pub const n_mels: u32 = 128;
pub const hidden: u32 = 768;
pub const layers: u32 = 17;
pub const inter: u32 = 1792;
pub const n_q: u32 = 8;
pub const n_kv: u32 = 4;
pub const head_dim: u32 = 96;
pub const window: u32 = 32;
pub const ds_c: u32 = 256;
pub const out_dim: u32 = 2048;
const eps: f32 = 1e-5;
const theta: f32 = 1e6;
const is_attn = [layers]bool{ false, false, true, false, false, true, false, false, true, false, false, true, false, false, true, true, true };

/// Longest clip the device buffers hold.
pub const max_seconds: u32 = 60;
pub const max_samples: usize = @as(usize, sample_rate) * max_seconds;

pub fn frameCount(n_samples: usize) u32 {
    const n: usize = @max(n_samples, win);
    const pad = (hop - (n - win) % hop) % hop;
    return @intCast(1 + (n + pad - win) / hop);
}
/// LLM tokens for a clip of `n_samples` samples.
pub fn tokenCount(n_samples: usize) u32 {
    return (frameCount(n_samples) + 7) / 8;
}
fn half(n: u32) u32 {
    return (n + 1) / 2;
}

// ---- host tables --------------------------------------------------------------------------------------------------

/// f32 [win][2*n_bins]: hann(i) * cos(2 pi i b / win) for b < n_bins, then hann(i) * sin(..).
pub fn buildDft(out: []f32) void {
    std.debug.assert(out.len == @as(usize, win) * 2 * n_bins);
    for (0..win) |i| {
        const w = 0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, win));
        for (0..n_bins) |b| {
            const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt(i * b)) / @as(f64, win);
            out[i * 2 * n_bins + b] = @floatCast(w * @cos(ang));
            out[i * 2 * n_bins + n_bins + b] = @floatCast(w * @sin(ang));
        }
    }
}

fn hzToMel(f: f64) f64 {
    const logstep = @log(6.4) / 27.0;
    return if (f < 1000.0) 3.0 * f / 200.0 else 15.0 + @log(f / 1000.0) / logstep;
}
fn melToHz(m: f64) f64 {
    const logstep = @log(6.4) / 27.0;
    return if (m < 15.0) 200.0 * m / 3.0 else 1000.0 * @exp(logstep * (m - 15.0));
}

/// f32 [n_mels][n_bins] slaney-scale, slaney-normalised triangular filterbank (transformers `mel_filter_bank`).
pub fn buildMelFb(out: []f32) void {
    std.debug.assert(out.len == @as(usize, n_mels) * n_bins);
    var freqs: [n_mels + 2]f64 = undefined;
    const lo = hzToMel(0.0);
    const hi = hzToMel(8000.0);
    for (0..n_mels + 2) |i| freqs[i] = melToHz(lo + (hi - lo) * @as(f64, @floatFromInt(i)) / @as(f64, n_mels + 1));
    for (0..n_mels) |m| {
        const enorm = 2.0 / (freqs[m + 2] - freqs[m]);
        for (0..n_bins) |b| {
            const f = 8000.0 * @as(f64, @floatFromInt(b)) / @as(f64, n_bins - 1);
            const down = -(freqs[m] - f) / (freqs[m + 1] - freqs[m]);
            const up = (freqs[m + 2] - f) / (freqs[m + 2] - freqs[m + 1]);
            out[m * n_bins + b] = @floatCast(@max(0.0, @min(down, up)) * enorm);
        }
    }
}

// ---- model ---------------------------------------------------------------------------------------------------------

const LayerW = struct {
    op_norm: u64 = 0,
    ffn_norm: u64 = 0,
    w1: u64 = 0,
    w2: u64 = 0,
    w3: u64 = 0,
    in_proj: u64 = 0, // conv layers
    conv_w: u64 = 0,
    out_proj: u64 = 0,
    q_proj: u64 = 0, // attention layers
    k_proj: u64 = 0,
    v_proj: u64 = 0,
    q_ln: u64 = 0,
    k_ln: u64 = 0,
};

pub const Observer = struct {
    ctx: *anyopaque,
    /// stage 0 = downsampler output, 1..17 = after each layer, 18 = after the final norm; queue drained; `h_va` [n, 768].
    on_stage: *const fn (ctx: *anyopaque, stage: u32, h_va: u64, n: u32) anyerror!void,
    on_mel: ?*const fn (ctx: *anyopaque, mel_va: u64, frames: u32) anyerror!void = null,
};

pub const Audio = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ops: BlockOps,
    arena_buf: hal.GpuBuf,
    pcm_scratch: []f32,
    k_mel: hal.KernelDesc,
    k_ds_in: hal.KernelDesc,
    k_ds_dw: hal.KernelDesc,
    k_ds_flat: hal.KernelDesc,
    k_qk: hal.KernelDesc,
    k_attn: hal.KernelDesc,
    k_conv: hal.KernelDesc,
    // weights
    ds_in_w: u64,
    ds_in_b: u64,
    ds_mid_w: u64,
    ds_mid_b: u64,
    ds_mid_lw: u64,
    ds_mid_lb: u64,
    ds_end_w: u64,
    ds_end_b: u64,
    ds_end_lw: u64,
    ds_end_lb: u64,
    lin_out_w: u64,
    lin_out_b: u64,
    embed_norm: u64,
    lw: [layers]LayerW,
    ln_w: u64,
    ln_b: u64,
    l1_w: u64,
    l1_b: u64,
    l2_w: u64,
    l2_b: u64,
    dft: u64,
    fb: u64,
    zeros: u64, // conv ring state (all zero, never updated)
    // activations
    pcm: u64,
    mel: u64,
    dsa: u64,
    dsb: u64,
    h: u64,
    n: u64,
    t1: u64,
    t2: u64,
    bcx: u64,
    qb: u64,
    kb: u64,
    vb: u64,
    ma: u64,
    mb: u64,
    ms: u64,
    p1: u64,
    out: u64,

    const max_frames: usize = (max_samples - win) / hop + 2;
    const max_tokens: usize = (max_frames + 7) / 8;
    const max_pcm_padded: usize = (max_frames - 1) * hop + win;

    pub const weights_bytes: usize = 300 * 1024 * 1024;
    pub fn bytes() usize {
        const f: usize = max_frames;
        const ds = 2 * (64 * half(@intCast(f)) * ds_c + 32 * half(half(@intCast(f))) * ds_c);
        const t = max_tokens;
        const act = 2 * t * (5 * hidden + 3 * hidden + 2 * (hidden / 2) + 3 * inter + 2 * out_dim + hidden);
        return ds + act + max_samples * 4 + 2 * f * n_mels + 4 * (win * 2 * n_bins + n_mels * n_bins) + 64 * 1024;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        arena: *arena_mod.VramArena,
        pack: *const hix2pack.Hix2PackStream,
    ) !Audio {
        var a: Audio = undefined;
        a.allocator = allocator;
        a.device = device;
        a.q = q;
        a.arena_buf = arena.buf;
        a.pcm_scratch = try allocator.alloc(f32, max_pcm_padded);
        errdefer allocator.free(a.pcm_scratch);
        a.ops = try BlockOps.load(allocator, io, device, q, sig, hsaco_dir);
        const aud = try runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_audio");
        a.k_mel = try device.getKernel(aud, "hix2_lfm3_mel_f16");
        a.k_ds_in = try device.getKernel(aud, "hix2_lfm3_ds_in_f16");
        a.k_ds_dw = try device.getKernel(aud, "hix2_lfm3_ds_dw_f16");
        a.k_ds_flat = try device.getKernel(aud, "hix2_lfm3_ds_flatten_f16");
        a.k_qk = try device.getKernel(aud, "hix2_lfm3_aqk_prep_f16");
        a.k_attn = try device.getKernel(aud, "hix2_lfm3_aattn_f16");
        const blk = try runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_block");
        a.k_conv = try device.getKernel(blk, "hix2_lfm3_short_conv_f16");

        const up = struct {
            fn f(al: std.mem.Allocator, d: hal.DeviceHAL, ar: *arena_mod.VramArena, p: *const hix2pack.Hix2PackStream, comptime fmt: []const u8, args: anytype, n: usize) !u64 {
                var nb: [160]u8 = undefined;
                const name = try std.fmt.bufPrint(&nb, fmt, args);
                return (try runner.upload(al, d, ar, p, name, n)).va;
            }
        }.f;
        const D = "model.audio_encoder.downsample.";
        const C: usize = ds_c;
        a.ds_in_w = try up(allocator, device, arena, pack, D ++ "conv_in.weight", .{}, C * 9);
        a.ds_in_b = try up(allocator, device, arena, pack, D ++ "conv_in.bias", .{}, C);
        a.ds_mid_w = try up(allocator, device, arena, pack, D ++ "conv_mid.weight", .{}, C * 9);
        a.ds_mid_b = try up(allocator, device, arena, pack, D ++ "conv_mid.bias", .{}, C);
        a.ds_mid_lw = try up(allocator, device, arena, pack, D ++ "lin_mid.weight", .{}, C * C);
        a.ds_mid_lb = try up(allocator, device, arena, pack, D ++ "lin_mid.bias", .{}, C);
        a.ds_end_w = try up(allocator, device, arena, pack, D ++ "conv_end.weight", .{}, C * 9);
        a.ds_end_b = try up(allocator, device, arena, pack, D ++ "conv_end.bias", .{}, C);
        a.ds_end_lw = try up(allocator, device, arena, pack, D ++ "lin_end.weight", .{}, C * C);
        a.ds_end_lb = try up(allocator, device, arena, pack, D ++ "lin_end.bias", .{}, C);
        a.lin_out_w = try up(allocator, device, arena, pack, D ++ "lin_out.weight", .{}, @as(usize, hidden) * C * 16);
        a.lin_out_b = try up(allocator, device, arena, pack, D ++ "lin_out.bias", .{}, hidden);
        a.embed_norm = try up(allocator, device, arena, pack, "model.audio_encoder.lfm.embedding_norm.weight", .{}, hidden);
        const H: usize = hidden;
        for (0..layers) |i| {
            var l = LayerW{};
            const P = "model.audio_encoder.lfm.layers.{d}.";
            l.op_norm = try up(allocator, device, arena, pack, P ++ "operator_norm.weight", .{i}, H);
            l.ffn_norm = try up(allocator, device, arena, pack, P ++ "ffn_norm.weight", .{i}, H);
            l.w1 = try up(allocator, device, arena, pack, P ++ "feed_forward.w1.weight", .{i}, @as(usize, inter) * H);
            l.w3 = try up(allocator, device, arena, pack, P ++ "feed_forward.w3.weight", .{i}, @as(usize, inter) * H);
            l.w2 = try up(allocator, device, arena, pack, P ++ "feed_forward.w2.weight", .{i}, H * @as(usize, inter));
            if (is_attn[i]) {
                l.q_proj = try up(allocator, device, arena, pack, P ++ "self_attn.q_proj.weight", .{i}, H * H);
                l.k_proj = try up(allocator, device, arena, pack, P ++ "self_attn.k_proj.weight", .{i}, H * H / 2);
                l.v_proj = try up(allocator, device, arena, pack, P ++ "self_attn.v_proj.weight", .{i}, H * H / 2);
                l.out_proj = try up(allocator, device, arena, pack, P ++ "self_attn.out_proj.weight", .{i}, H * H);
                l.q_ln = try up(allocator, device, arena, pack, P ++ "self_attn.q_layernorm.weight", .{i}, head_dim);
                l.k_ln = try up(allocator, device, arena, pack, P ++ "self_attn.k_layernorm.weight", .{i}, head_dim);
            } else {
                l.in_proj = try up(allocator, device, arena, pack, P ++ "conv.in_proj.weight", .{i}, 3 * H * H);
                l.conv_w = try up(allocator, device, arena, pack, P ++ "conv.conv.weight", .{i}, H * 3);
                l.out_proj = try up(allocator, device, arena, pack, P ++ "conv.out_proj.weight", .{i}, H * H);
            }
            a.lw[i] = l;
        }
        const PR = "model.audio_projector.";
        a.ln_w = try up(allocator, device, arena, pack, PR ++ "layer_norm.weight", .{}, H);
        a.ln_b = try up(allocator, device, arena, pack, PR ++ "layer_norm.bias", .{}, H);
        a.l1_w = try up(allocator, device, arena, pack, PR ++ "linear_1.weight", .{}, @as(usize, out_dim) * H);
        a.l1_b = try up(allocator, device, arena, pack, PR ++ "linear_1.bias", .{}, out_dim);
        a.l2_w = try up(allocator, device, arena, pack, PR ++ "linear_2.weight", .{}, @as(usize, out_dim) * out_dim);
        a.l2_b = try up(allocator, device, arena, pack, PR ++ "linear_2.bias", .{}, out_dim);

        // host-built tables
        const dft = try allocator.alloc(f32, @as(usize, win) * 2 * n_bins);
        defer allocator.free(dft);
        buildDft(dft);
        const fbt = try allocator.alloc(f32, @as(usize, n_mels) * n_bins);
        defer allocator.free(fbt);
        buildMelFb(fbt);
        const t_dft = try arena.alloc(dft.len * 4, 256);
        const t_fb = try arena.alloc(fbt.len * 4, 256);
        try device.copyH2D(arena.buf, @intCast(t_dft.va - arena.buf.va), std.mem.sliceAsBytes(dft));
        try device.copyH2D(arena.buf, @intCast(t_fb.va - arena.buf.va), std.mem.sliceAsBytes(fbt));
        a.dft = t_dft.va;
        a.fb = t_fb.va;
        const zero = try allocator.alloc(u8, @as(usize, hidden) * 2 * 2);
        defer allocator.free(zero);
        @memset(zero, 0);
        const t_zero = try arena.alloc(zero.len, 256);
        try device.copyH2D(arena.buf, @intCast(t_zero.va - arena.buf.va), zero);
        a.zeros = t_zero.va;

        const F: u32 = @intCast(max_frames);
        const N: usize = max_tokens;
        a.pcm = (try arena.alloc(max_samples * 4 + win * 4 + hop * 4, 256)).va;
        a.mel = (try arena.alloc(@as(usize, F) * n_mels * 2, 256)).va;
        a.dsa = (try arena.alloc(@as(usize, 64) * half(F) * ds_c * 2, 256)).va;
        a.dsb = (try arena.alloc(@as(usize, 32) * half(half(F)) * ds_c * 2, 256)).va;
        a.h = (try arena.alloc(N * H * 2, 256)).va;
        a.n = (try arena.alloc(N * H * 2, 256)).va;
        a.t1 = (try arena.alloc(N * H * 2, 256)).va;
        a.t2 = (try arena.alloc(N * H * 2, 256)).va;
        a.bcx = (try arena.alloc(N * 3 * H * 2, 256)).va;
        a.qb = (try arena.alloc(N * H * 2, 256)).va;
        a.kb = (try arena.alloc(N * H / 2 * 2, 256)).va;
        a.vb = (try arena.alloc(N * H / 2 * 2, 256)).va;
        a.ma = (try arena.alloc(N * inter * 2, 256)).va;
        a.mb = (try arena.alloc(N * inter * 2, 256)).va;
        a.ms = (try arena.alloc(N * inter * 2, 256)).va;
        a.p1 = (try arena.alloc(N * out_dim * 2, 256)).va;
        a.out = (try arena.alloc(N * out_dim * 2, 256)).va;
        return a;
    }

    pub fn deinit(self: *Audio) void {
        self.allocator.free(self.pcm_scratch);
    }

    fn submit(self: *Audio, k: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernel(self.q, k, grid, block, 0, std.mem.asBytes(args), null);
    }

    /// Embeddings [tokenCount(pcm.len), 2048] f16 for 16 kHz mono f32 samples (device VA, valid until the next call).
    pub fn encode(self: *Audio, allocator: std.mem.Allocator, pcm: []const f32, obs: ?Observer) !u64 {
        _ = allocator;
        return self.encodeImpl(pcm, obs, true);
    }

    /// Async audio encode on the shared AQL queue (caller continues queueing on `self.q`).
    pub fn encodeAsync(self: *Audio, allocator: std.mem.Allocator, pcm: []const f32) !u64 {
        _ = allocator;
        return self.encodeImpl(pcm, null, false);
    }

    fn encodeImpl(self: *Audio, pcm: []const f32, obs: ?Observer, sync_end: bool) !u64 {
        if (pcm.len == 0 or pcm.len > max_samples) return error.AudioTooLong;
        const F = frameCount(pcm.len);
        const W1 = half(F);
        const W2 = half(W1);
        const N = half(W2);
        std.debug.assert(N == tokenCount(pcm.len));
        const padded: usize = (@as(usize, F) - 1) * hop + win;
        const buf = self.pcm_scratch[0..padded];
        @memcpy(buf[0..pcm.len], pcm);
        if (padded > pcm.len) @memset(buf[pcm.len..padded], 0);
        try self.device.copyH2D(self.arena_buf, @intCast(self.pcm - self.arena_buf.va), std.mem.sliceAsBytes(buf));

        const ops = &self.ops;
        const ma = abi.Hix2Lfm3MelArgs{ .pcm_va = self.pcm, .dft_va = self.dft, .fb_va = self.fb, .out_va = self.mel, .n_frames = F, .hop = hop, .win = win, .n_bins = n_bins, .n_mels = n_mels, .pad = 0 };
        try self.submit(self.k_mel, .{ F, 1, 1 }, .{ 256, 1, 1 }, &ma);
        if (obs) |o| if (o.on_mel) |f| {
            try ops.sync();
            try f(o.ctx, self.mel, F);
        };
        // downsampler: A = conv_in, B = dw(mid), A = lin_mid, B = dw(end), A = lin_end, B = flatten
        const di = abi.Hix2Lfm3DsInArgs{ .in_va = self.mel, .w_va = self.ds_in_w, .b_va = self.ds_in_b, .out_va = self.dsa, .in_h = n_mels, .in_w = F, .out_h = 64, .out_w = W1, .channels = ds_c, .pad = 0 };
        try self.submit(self.k_ds_in, .{ 64 * W1, 1, 1 }, .{ 256, 1, 1 }, &di);
        const d1 = abi.Hix2Lfm3DsDwArgs{ .in_va = self.dsa, .w_va = self.ds_mid_w, .b_va = self.ds_mid_b, .out_va = self.dsb, .in_h = 64, .in_w = W1, .out_h = 32, .out_w = W2, .channels = ds_c, .pad = 0 };
        try self.submit(self.k_ds_dw, .{ 32 * W2, 1, 1 }, .{ 256, 1, 1 }, &d1);
        try ops.gemm(self.dsb, 32 * W2, ds_c, &.{.{ .w = self.ds_mid_lw, .out = self.dsa, .n = ds_c }});
        try ops.biasAct(self.dsa, self.ds_mid_lb, 32 * W2, ds_c, .silu);
        const d2 = abi.Hix2Lfm3DsDwArgs{ .in_va = self.dsa, .w_va = self.ds_end_w, .b_va = self.ds_end_b, .out_va = self.dsb, .in_h = 32, .in_w = W2, .out_h = 16, .out_w = N, .channels = ds_c, .pad = 0 };
        try self.submit(self.k_ds_dw, .{ 16 * N, 1, 1 }, .{ 256, 1, 1 }, &d2);
        try ops.gemm(self.dsb, 16 * N, ds_c, &.{.{ .w = self.ds_end_lw, .out = self.dsa, .n = ds_c }});
        try ops.biasAct(self.dsa, self.ds_end_lb, 16 * N, ds_c, .silu);
        const fl = abi.Hix2Lfm3DsFlattenArgs{ .in_va = self.dsa, .out_va = self.dsb, .h = 16, .w = N, .channels = ds_c, .pad = 0 };
        try self.submit(self.k_ds_flat, .{ @intCast((@as(u64, N) * ds_c * 16 + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, &fl);
        try ops.gemm(self.dsb, N, ds_c * 16, &.{.{ .w = self.lin_out_w, .out = self.h, .n = hidden }});
        try ops.biasAct(self.h, self.lin_out_b, N, hidden, .none);
        if (obs) |o| {
            try ops.sync();
            try o.on_stage(o.ctx, 0, self.h, N);
        }
        for (0..layers) |li| {
            const l = &self.lw[li];
            try ops.rms(self.h, l.op_norm, self.n, N, hidden, eps);
            if (is_attn[li]) {
                try ops.gemm(self.n, N, hidden, &.{
                    .{ .w = l.q_proj, .out = self.qb, .n = hidden },
                    .{ .w = l.k_proj, .out = self.kb, .n = hidden / 2 },
                    .{ .w = l.v_proj, .out = self.vb, .n = hidden / 2 },
                });
                const qa = abi.Hix2Lfm3AQkPrepArgs{ .q_va = self.qb, .k_va = self.kb, .q_norm_w_va = l.q_ln, .k_norm_w_va = l.k_ln, .n_q = n_q, .n_kv = n_kv, .head_dim = head_dim, .tokens = N, .rope_theta = theta, .eps = eps };
                try self.submit(self.k_qk, .{ N, n_q + n_kv, 1 }, .{ 32, 1, 1 }, &qa);
                const aa = abi.Hix2Lfm3AAttnArgs{ .q_va = self.qb, .k_va = self.kb, .v_va = self.vb, .out_va = self.t1, .n_q = n_q, .n_kv = n_kv, .head_dim = head_dim, .tokens = N, .window = window, .causal = 1, .gate_va = 0 };
                try self.submit(self.k_attn, .{ N, n_q, 1 }, .{ 32, 1, 1 }, &aa);
            } else {
                try ops.gemm(self.n, N, hidden, &.{.{ .w = l.in_proj, .out = self.bcx, .n = 3 * hidden }});
                const ca = abi.Hix2Lfm3ShortConvArgs{ .bcx_va = self.bcx, .w_va = l.conv_w, .state_va = self.zeros, .out_va = self.t1, .hidden = hidden, .m_tokens = N, .ksize = 3, .update_state = 0 };
                try self.submit(self.k_conv, .{ (hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, &ca);
            }
            try ops.gemm(self.t1, N, hidden, &.{.{ .w = l.out_proj, .out = self.t2, .n = hidden }});
            try ops.add(self.h, self.t2, @as(u64, N) * hidden);
            try ops.mlp(self.h, .{ .ffn_norm = l.ffn_norm, .w1 = l.w1, .w3 = l.w3, .w2 = l.w2 }, .{ .n = self.n, .ma = self.ma, .mb = self.mb, .ms = self.ms, .t = self.t2 }, N, hidden, inter, eps);
            if (obs) |o| {
                try ops.sync();
                try o.on_stage(o.ctx, @intCast(li + 1), self.h, N);
            }
        }
        try ops.rms(self.h, self.embed_norm, self.n, N, hidden, eps);
        if (obs) |o| {
            try ops.sync();
            try o.on_stage(o.ctx, layers + 1, self.n, N);
        }
        try ops.layerNorm(self.n, self.ln_w, self.ln_b, self.t1, N, hidden, eps);
        try ops.gemm(self.t1, N, hidden, &.{.{ .w = self.l1_w, .out = self.p1, .n = out_dim }});
        try ops.biasAct(self.p1, self.l1_b, N, out_dim, .gelu);
        try ops.gemm(self.p1, N, out_dim, &.{.{ .w = self.l2_w, .out = self.out, .n = out_dim }});
        try ops.biasAct(self.out, self.l2_b, N, out_dim, .none);
        if (sync_end) try ops.sync();
        return self.out;
    }
};
