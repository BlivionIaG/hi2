//! LiquidCodec decoder: 12 FSQ codebook ids per frame (75 Hz tokens, 6 per 80 ms frame) -> 24 kHz audio.
//! GPU: FSQ projections, x6 upsample, 8-layer sandwich-norm LFM trunk (5 gated k=7 convs, 3 gated window-30 attention
//! layers) and the 1282-channel spectrum head. Host: iSTFT overlap-add (hop 320). The trunk is causal with a 117-token
//! receptive field, so streaming re-decodes a sliding window instead of carrying state.
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const block_ops = @import("block_ops.zig");
const BlockOps = block_ops.BlockOps;

pub const num_codebooks: u32 = 12;
pub const frame_samples: u32 = 1920;
pub const sample_rate: u32 = 24000;
pub const tokens_per_frame: u32 = 6;
pub const hidden: u32 = 512;
pub const layers: u32 = 8;
pub const inter: u32 = 2304;
pub const n_q: u32 = 8;
pub const n_kv: u32 = 2;
pub const head_dim: u32 = 64;
pub const window: u32 = 30;
pub const spec_dim: u32 = 1282;
pub const n_fft: u32 = 1280;
pub const hop: u32 = 320;
pub const max_frames: u32 = 128;
/// Frames of left context that make a window re-decode match the full decode to ~1e-9.
pub const context_frames: u32 = 20;
const eps: f32 = 1e-5;
const theta: f32 = 1e6;
const is_attn = [layers]bool{ false, false, true, false, true, false, true, false };
const fsq_levels = [4]u32{ 8, 7, 6, 6 };
const fsq_basis = [4]u32{ 1, 8, 56, 336 };

/// FSQ digits of `code` -> 4 values in [-1, 1].
pub fn fsqValues(code: u32, out: *[4]f32) void {
    for (0..4) |d| {
        const half = fsq_levels[d] / 2;
        const digit = (code / fsq_basis[d]) % fsq_levels[d];
        out[d] = (@as(f32, @floatFromInt(digit)) - @as(f32, @floatFromInt(half))) / @as(f32, @floatFromInt(half));
    }
}

const LayerW = struct {
    op_norm: u64 = 0,
    post_op_norm: u64 = 0,
    ffn_norm: u64 = 0,
    post_ffn_norm: u64 = 0,
    w1: u64 = 0,
    w2: u64 = 0,
    w3: u64 = 0,
    in_proj: u64 = 0,
    conv_w: u64 = 0,
    out_proj: u64 = 0,
    q_proj: u64 = 0,
    k_proj: u64 = 0,
    v_proj: u64 = 0,
    gate_proj: u64 = 0,
    q_ln: u64 = 0,
    k_ln: u64 = 0,
};

pub const Observer = struct {
    ctx: *anyopaque,
    /// stage 0 = upsampled input, 1..8 = after each layer, 9 = after the final norm, 10 = spectrum; `va` [tokens, width].
    on_stage: *const fn (ctx: *anyopaque, stage: u32, va: u64, tokens: u32) anyerror!void,
};

pub const Codec = struct {
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ops: BlockOps,
    base: hal.GpuBuf,
    k_qk: hal.KernelDesc,
    k_attn: hal.KernelDesc,
    k_conv: hal.KernelDesc,
    k_rep: hal.KernelDesc,
    proj_out_w: u64,
    proj_out_b: u64,
    from_q_w: u64,
    from_q_b: u64,
    lin_w: u64,
    lin_b: u64,
    embed_norm: u64,
    lw: [layers]LayerW,
    zeros: u64,
    fsq: u64,
    z1: u64,
    z2: u64,
    h: u64,
    n: u64,
    t1: u64,
    t2: u64,
    bcx: u64,
    qb: u64,
    kb: u64,
    vb: u64,
    gb: u64,
    ma: u64,
    mb: u64,
    ms: u64,
    spec: u64,
    cos_tab: [n_fft]f32,
    hann: [n_fft]f32,

    const max_tokens: usize = @as(usize, max_frames) * tokens_per_frame;
    pub const weights_bytes: usize = 96 * 1024 * 1024;
    pub fn bytes() usize {
        const t = max_tokens;
        return 2 * t * (hidden * 5 + 3 * hidden + hidden / 4 + 3 * inter + spec_dim + 16) + 2 * max_frames * (48 + 256 + 512) + 64 * 1024;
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
    ) !Codec {
        var c: Codec = undefined;
        c.device = device;
        c.q = q;
        c.base = arena.buf;
        c.ops = try BlockOps.load(allocator, io, device, q, sig, hsaco_dir);
        const aud = try runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_audio");
        c.k_qk = try device.getKernel(aud, "hix2_lfm3_aqk_prep_f16");
        c.k_attn = try device.getKernel(aud, "hix2_lfm3_aattn_f16");
        c.k_rep = try device.getKernel(aud, "hix2_lfm3_repeat_rows_f16");
        const blk = try runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_block");
        c.k_conv = try device.getKernel(blk, "hix2_lfm3_short_conv_f16");
        const up = struct {
            fn f(al: std.mem.Allocator, d: hal.DeviceHAL, ar: *arena_mod.VramArena, p: *const hix2pack.Hix2PackStream, comptime fmt: []const u8, args: anytype, n: usize) !u64 {
                var nb: [160]u8 = undefined;
                const name = try std.fmt.bufPrint(&nb, fmt, args);
                return (try runner.upload(al, d, ar, p, name, n)).va;
            }
        }.f;
        const T = "audio_tokenizer.";
        c.proj_out_w = try up(allocator, device, arena, pack, T ++ "quantizer.project_out.weight", .{}, 256 * 48);
        c.proj_out_b = try up(allocator, device, arena, pack, T ++ "quantizer.project_out.bias", .{}, 256);
        c.from_q_w = try up(allocator, device, arena, pack, T ++ "from_quantizer.weight", .{}, 512 * 256);
        c.from_q_b = try up(allocator, device, arena, pack, T ++ "from_quantizer.bias", .{}, 512);
        c.lin_w = try up(allocator, device, arena, pack, T ++ "decoder.lin.weight", .{}, @as(usize, spec_dim) * hidden);
        c.lin_b = try up(allocator, device, arena, pack, T ++ "decoder.lin.bias", .{}, spec_dim);
        c.embed_norm = try up(allocator, device, arena, pack, T ++ "decoder.lfm.embedding_norm.weight", .{}, hidden);
        const H: usize = hidden;
        for (0..layers) |i| {
            var l = LayerW{};
            const P = T ++ "decoder.lfm.layers.{d}.";
            l.op_norm = try up(allocator, device, arena, pack, P ++ "operator_norm.weight", .{i}, H);
            l.post_op_norm = try up(allocator, device, arena, pack, P ++ "post_operator_norm.weight", .{i}, H);
            l.ffn_norm = try up(allocator, device, arena, pack, P ++ "ffn_norm.weight", .{i}, H);
            l.post_ffn_norm = try up(allocator, device, arena, pack, P ++ "post_ffn_norm.weight", .{i}, H);
            l.w1 = try up(allocator, device, arena, pack, P ++ "feed_forward.w1.weight", .{i}, @as(usize, inter) * H);
            l.w3 = try up(allocator, device, arena, pack, P ++ "feed_forward.w3.weight", .{i}, @as(usize, inter) * H);
            l.w2 = try up(allocator, device, arena, pack, P ++ "feed_forward.w2.weight", .{i}, H * @as(usize, inter));
            if (is_attn[i]) {
                l.q_proj = try up(allocator, device, arena, pack, P ++ "self_attn.q_proj.weight", .{i}, H * H);
                l.k_proj = try up(allocator, device, arena, pack, P ++ "self_attn.k_proj.weight", .{i}, @as(usize, n_kv * head_dim) * H);
                l.v_proj = try up(allocator, device, arena, pack, P ++ "self_attn.v_proj.weight", .{i}, @as(usize, n_kv * head_dim) * H);
                l.gate_proj = try up(allocator, device, arena, pack, P ++ "self_attn.gate_proj.weight", .{i}, @as(usize, n_q) * H);
                l.out_proj = try up(allocator, device, arena, pack, P ++ "self_attn.o_proj.weight", .{i}, H * H);
                l.q_ln = try up(allocator, device, arena, pack, P ++ "self_attn.q_norm.weight", .{i}, head_dim);
                l.k_ln = try up(allocator, device, arena, pack, P ++ "self_attn.k_norm.weight", .{i}, head_dim);
            } else {
                l.in_proj = try up(allocator, device, arena, pack, P ++ "conv.in_proj.weight", .{i}, 3 * H * H);
                l.conv_w = try up(allocator, device, arena, pack, P ++ "conv.conv.weight", .{i}, H * 7);
                l.out_proj = try up(allocator, device, arena, pack, P ++ "conv.out_proj.weight", .{i}, H * H);
            }
            c.lw[i] = l;
        }
        const zero = try allocator.alloc(u8, H * 6 * 2);
        defer allocator.free(zero);
        @memset(zero, 0);
        const tz = try arena.alloc(zero.len, 256);
        try device.copyH2D(arena.buf, @intCast(tz.va - arena.buf.va), zero);
        c.zeros = tz.va;
        const T_: usize = max_tokens;
        const F: usize = max_frames;
        c.fsq = (try arena.alloc(F * 48 * 2, 256)).va;
        c.z1 = (try arena.alloc(F * 256 * 2, 256)).va;
        c.z2 = (try arena.alloc(F * 512 * 2, 256)).va;
        c.h = (try arena.alloc(T_ * H * 2, 256)).va;
        c.n = (try arena.alloc(T_ * H * 2, 256)).va;
        c.t1 = (try arena.alloc(T_ * H * 2, 256)).va;
        c.t2 = (try arena.alloc(T_ * H * 2, 256)).va;
        c.bcx = (try arena.alloc(T_ * 3 * H * 2, 256)).va;
        c.qb = (try arena.alloc(T_ * H * 2, 256)).va;
        c.kb = (try arena.alloc(T_ * n_kv * head_dim * 2, 256)).va;
        c.vb = (try arena.alloc(T_ * n_kv * head_dim * 2, 256)).va;
        c.gb = (try arena.alloc(T_ * n_q * 2 + 64, 256)).va;
        c.ma = (try arena.alloc(T_ * inter * 2, 256)).va;
        c.mb = (try arena.alloc(T_ * inter * 2, 256)).va;
        c.ms = (try arena.alloc(T_ * inter * 2, 256)).va;
        c.spec = (try arena.alloc(T_ * spec_dim * 2, 256)).va;
        for (0..n_fft) |i| {
            c.cos_tab[i] = @floatCast(@cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, n_fft)));
            c.hann[i] = @floatCast(0.5 - 0.5 * @cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, n_fft)));
        }
        return c;
    }

    fn submit(self: *Codec, k: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernel(self.q, k, grid, block, 0, std.mem.asBytes(args), null);
    }

    /// Spectrum [6*frames, 1282] f16 (channels 0..640 log-magnitude, 641..1281 phase) for `codes` ([12][frames], codebook-major).
    /// Device VA valid until the next call.
    pub fn decodeSpectrum(self: *Codec, allocator: std.mem.Allocator, codes: []const i32, frames: u32, obs: ?Observer) !u64 {
        if (frames == 0 or frames > max_frames or codes.len != @as(usize, num_codebooks) * frames) return error.BadCodes;
        const T: u32 = frames * tokens_per_frame;
        const fsq = try allocator.alloc(u16, @as(usize, frames) * 48);
        defer allocator.free(fsq);
        for (0..frames) |f| for (0..num_codebooks) |k| {
            const code: i32 = codes[k * frames + f];
            if (code < 0 or code > 2015) return error.BadCodes;
            var v: [4]f32 = undefined;
            fsqValues(@intCast(code), &v);
            for (0..4) |d| fsq[f * 48 + k * 4 + d] = f32ToF16Bits(v[d]);
        };
        try self.device.copyH2D(self.base, @intCast(self.fsq - self.base.va), std.mem.sliceAsBytes(fsq));
        const ops = &self.ops;
        try ops.gemm(self.fsq, frames, 48, &.{.{ .w = self.proj_out_w, .out = self.z1, .n = 256 }});
        try ops.biasAct(self.z1, self.proj_out_b, frames, 256, .none);
        try ops.gemm(self.z1, frames, 256, &.{.{ .w = self.from_q_w, .out = self.z2, .n = 512 }});
        try ops.biasAct(self.z2, self.from_q_b, frames, 512, .none);
        const ra = abi.Hix2Lfm3RepeatRowsArgs{ .in_va = self.z2, .out_va = self.h, .rows = frames, .cols = hidden, .rep = tokens_per_frame, .pad = 0 };
        try self.submit(self.k_rep, .{ @intCast((@as(u64, T) * hidden + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, &ra);
        if (obs) |o| {
            try ops.sync();
            try o.on_stage(o.ctx, 0, self.h, T);
        }
        for (0..layers) |li| {
            const l = &self.lw[li];
            try ops.rms(self.h, l.op_norm, self.n, T, hidden, eps);
            if (is_attn[li]) {
                try ops.gemm(self.n, T, hidden, &.{
                    .{ .w = l.q_proj, .out = self.qb, .n = hidden },
                    .{ .w = l.k_proj, .out = self.kb, .n = n_kv * head_dim },
                    .{ .w = l.v_proj, .out = self.vb, .n = n_kv * head_dim },
                    .{ .w = l.gate_proj, .out = self.gb, .n = n_q },
                });
                const qa = abi.Hix2Lfm3AQkPrepArgs{ .q_va = self.qb, .k_va = self.kb, .q_norm_w_va = l.q_ln, .k_norm_w_va = l.k_ln, .n_q = n_q, .n_kv = n_kv, .head_dim = head_dim, .tokens = T, .rope_theta = theta, .eps = eps };
                try self.submit(self.k_qk, .{ T, n_q + n_kv, 1 }, .{ 32, 1, 1 }, &qa);
                const aa = abi.Hix2Lfm3AAttnArgs{ .q_va = self.qb, .k_va = self.kb, .v_va = self.vb, .out_va = self.t1, .n_q = n_q, .n_kv = n_kv, .head_dim = head_dim, .tokens = T, .window = window, .causal = 1, .gate_va = self.gb };
                try self.submit(self.k_attn, .{ T, n_q, 1 }, .{ 32, 1, 1 }, &aa);
            } else {
                try ops.gemm(self.n, T, hidden, &.{.{ .w = l.in_proj, .out = self.bcx, .n = 3 * hidden }});
                const ca = abi.Hix2Lfm3ShortConvArgs{ .bcx_va = self.bcx, .w_va = l.conv_w, .state_va = self.zeros, .out_va = self.t1, .hidden = hidden, .m_tokens = T, .ksize = 7, .update_state = 0 };
                try self.submit(self.k_conv, .{ (hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, &ca);
            }
            try ops.gemm(self.t1, T, hidden, &.{.{ .w = l.out_proj, .out = self.t2, .n = hidden }});
            try ops.rmsResid(self.t2, l.post_op_norm, self.h, self.h, T, hidden, eps);
            try ops.mlpPost(self.h, .{ .ffn_norm = l.ffn_norm, .w1 = l.w1, .w3 = l.w3, .w2 = l.w2 }, l.post_ffn_norm, .{ .n = self.n, .ma = self.ma, .mb = self.mb, .ms = self.ms, .t = self.t2 }, T, hidden, inter, eps);
            if (obs) |o| {
                try ops.sync();
                try o.on_stage(o.ctx, @intCast(li + 1), self.h, T);
            }
        }
        try ops.rms(self.h, self.embed_norm, self.n, T, hidden, eps);
        try ops.gemm(self.n, T, hidden, &.{.{ .w = self.lin_w, .out = self.spec, .n = spec_dim }});
        try ops.biasAct(self.spec, self.lin_b, T, spec_dim, .none);
        try ops.sync();
        if (obs) |o| {
            try o.on_stage(o.ctx, layers + 1, self.n, T);
            try o.on_stage(o.ctx, layers + 2, self.spec, T);
        }
        return self.spec;
    }

    fn ifft256(cos_tab: *const [n_fft]f32, re: *[256]f32, im: *[256]f32) void {
        var j: usize = 0;
        for (0..256) |i| {
            if (i < j) {
                std.mem.swap(f32, &re[i], &re[j]);
                std.mem.swap(f32, &im[i], &im[j]);
            }
            var bit: usize = 128;
            while (bit > 0 and (j & bit) != 0) : (bit >>= 1) j &= ~bit;
            j |= bit;
        }
        var len: usize = 2;
        while (len <= 256) : (len <<= 1) {
            const half = len >> 1;
            const step = n_fft / len; // 1280 / len: exact integer since 256 | 1280
            var base: usize = 0;
            while (base < 256) : (base += len) {
                for (0..half) |k| {
                    const idx = k * step;
                    const wr = cos_tab[idx];
                    const wi = cos_tab[(idx + n_fft - n_fft / 4) % n_fft]; // +sin(2*pi*idx/N)
                    const ur = re[base + k];
                    const ui = im[base + k];
                    const pr = re[base + k + half];
                    const pi = im[base + k + half];
                    const tr = pr * wr - pi * wi;
                    const ti = pr * wi + pi * wr;
                    re[base + k] = ur + tr;
                    im[base + k] = ui + ti;
                    re[base + k + half] = ur - tr;
                    im[base + k + half] = ui - ti;
                }
            }
        }
    }

    /// 1280-point mixed-radix (5 x 256) real IDFT matching Re(sum_k X[k] * exp(+i*2*pi*k*n/1280)) / 1280.
    fn idft1280(cos_tab: *const [n_fft]f32, re_half: *const [641]f32, im_half: *const [641]f32, out_time: *[n_fft]f32) void {
        var yr: [5][256]f32 = undefined;
        var yi: [5][256]f32 = undefined;
        for (0..5) |k0| {
            for (0..256) |k1| {
                const k = 5 * k1 + k0;
                if (k <= 640) {
                    yr[k0][k1] = re_half[k];
                    yi[k0][k1] = if (k == 0 or k == 640) 0.0 else im_half[k];
                } else {
                    const kc = n_fft - k;
                    yr[k0][k1] = re_half[kc];
                    yi[k0][k1] = -im_half[kc];
                }
            }
            ifft256(cos_tab, &yr[k0], &yi[k0]);
        }
        const a1: f32 = comptime @floatCast(@cos(2.0 * std.math.pi / 5.0));
        const b1: f32 = comptime @floatCast(@sin(2.0 * std.math.pi / 5.0));
        const a2: f32 = comptime @floatCast(@cos(4.0 * std.math.pi / 5.0));
        const b2: f32 = comptime @floatCast(@sin(4.0 * std.math.pi / 5.0));
        const inv_n: f32 = 1.0 / @as(f32, n_fft);
        for (0..256) |n1| {
            var tr: [5]f32 = undefined;
            var ti: [5]f32 = undefined;
            tr[0] = yr[0][n1];
            ti[0] = yi[0][n1];
            inline for (1..5) |k0| {
                const idx = k0 * n1;
                const wr = cos_tab[idx];
                const wi = cos_tab[(idx + n_fft - n_fft / 4) % n_fft];
                tr[k0] = yr[k0][n1] * wr - yi[k0][n1] * wi;
                ti[k0] = yr[k0][n1] * wi + yi[k0][n1] * wr;
            }
            const rp1 = tr[1] + tr[4];
            const ip1 = ti[1] - ti[4];
            const rp2 = tr[2] + tr[3];
            const ip2 = ti[2] - ti[3];
            out_time[n1] = (tr[0] + rp1 + rp2) * inv_n;
            out_time[256 + n1] = (tr[0] + a1 * rp1 - b1 * ip1 + a2 * rp2 - b2 * ip2) * inv_n;
            out_time[512 + n1] = (tr[0] + a2 * rp1 - b2 * ip1 + a1 * rp2 + b1 * ip2) * inv_n;
            out_time[768 + n1] = (tr[0] + a2 * rp1 + b2 * ip1 + a1 * rp2 - b1 * ip2) * inv_n;
            out_time[1024 + n1] = (tr[0] + a1 * rp1 + b1 * ip1 + a2 * rp2 + b2 * ip2) * inv_n;
        }
    }

    /// Host iSTFT over tokens `tok_lo..tokens` only. Returns normalised samples for untrimmed indices
    /// [320*(tok_lo+3), 320*tokens) (all four overlapping windows present), as `out[0..]` starting at that index;
    /// `first_u` receives the start index. With `tok_lo == 0` and `full == true` the whole signal is returned with the
    /// 480-sample edge trim of the reference decoder.
    pub fn istftRange(self: *const Codec, allocator: std.mem.Allocator, spec_bits: []const u16, tokens: u32, tok_lo: u32, first_u: *usize) ![]f32 {
        const base_u: usize = @as(usize, tok_lo) * hop;
        const total: usize = (@as(usize, tokens) - 1) * hop + n_fft - base_u;
        const audio = try allocator.alloc(f32, total);
        defer allocator.free(audio);
        const env = try allocator.alloc(f32, total);
        defer allocator.free(env);
        @memset(audio, 0);
        @memset(env, 0);
        var re: [641]f32 = undefined;
        var im: [641]f32 = undefined;
        var time_buf: [n_fft]f32 = undefined;
        for (tok_lo..tokens) |t| {
            const row = spec_bits[t * spec_dim ..][0..spec_dim];
            for (0..641) |k| {
                const mag = @exp(f16BitsToF32(row[k]));
                const ang = f16BitsToF32(row[641 + k]);
                re[k] = mag * @cos(ang);
                im[k] = mag * @sin(ang);
            }
            im[0] = 0;
            im[640] = 0;
            idft1280(&self.cos_tab, &re, &im, &time_buf);
            const o: usize = (t - tok_lo) * hop;
            for (0..n_fft) |n| {
                const w = self.hann[n];
                audio[o + n] += time_buf[n] * w;
                env[o + n] += w * w;
            }
        }
        // Samples before the 4-window overlap are incomplete unless this range starts the signal.
        const skip: usize = if (tok_lo == 0) 0 else 3 * hop;
        const out = try allocator.alloc(f32, total - skip);
        for (out, 0..) |*o, i| o.* = audio[skip + i] / env[skip + i];
        first_u.* = base_u + skip;
        return out;
    }

    /// Whole-clip iSTFT with the reference decoder's 480-sample edge trim: 320 * tokens samples.
    pub fn istft(self: *const Codec, allocator: std.mem.Allocator, spec_bits: []const u16, tokens: u32) ![]f32 {
        var first: usize = 0;
        const all = try self.istftRange(allocator, spec_bits, tokens, 0, &first);
        defer allocator.free(all);
        return allocator.dupe(f32, all[480 .. all.len - 480]);
    }
};

pub inline fn f32ToF16Bits(x: f32) u16 {
    return util.common.f64ToF16Bits(x);
}
pub const f16BitsToF32 = util.common.f16BitsToF32;

test "codec idft1280 matches naive DFT reference" {
    var cos_tab: [n_fft]f32 = undefined;
    for (0..n_fft) |i| {
        cos_tab[i] = @floatCast(@cos(2.0 * std.math.pi * @as(f64, @floatFromInt(i)) / @as(f64, n_fft)));
    }
    var prng = std.Random.DefaultPrng.init(0xC0DEC1280);
    const rng = prng.random();
    var re: [641]f32 = undefined;
    var im: [641]f32 = undefined;
    for (0..641) |k| {
        re[k] = rng.float(f32) * 2.0 - 1.0;
        im[k] = if (k == 0 or k == 640) 0.0 else rng.float(f32) * 2.0 - 1.0;
    }
    var got: [n_fft]f32 = undefined;
    Codec.idft1280(&cos_tab, &re, &im, &got);
    var max_abs: f64 = 0.0;
    for (0..n_fft) |n| {
        var acc: f64 = @as(f64, re[0]) + (if (n & 1 == 0) @as(f64, re[640]) else -@as(f64, re[640]));
        for (1..640) |k| {
            const ang = 2.0 * std.math.pi * @as(f64, @floatFromInt((k * n) % n_fft)) / @as(f64, n_fft);
            acc += 2.0 * (@as(f64, re[k]) * @cos(ang) - @as(f64, im[k]) * @sin(ang));
        }
        const ref = acc / @as(f64, n_fft);
        max_abs = @max(max_abs, @abs(@as(f64, got[n]) - ref));
    }
    try std.testing.expect(max_abs < 1e-5);
}
