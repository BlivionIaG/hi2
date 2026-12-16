//! LFM3 depthformer: one backbone hidden state -> 12 codec codes through 3 MaskGIT passes (4 codebooks revealed per pass,
//! random order) of a 3-layer bidirectional trunk over the 12 codebook positions, then per-codebook tied logits.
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
pub const vocab: u32 = 2017; // 2016 codes + end-of-audio
pub const eos_code: u32 = 2016;
pub const width: u32 = 1024;
pub const layers: u32 = 3;
pub const inter: u32 = 2816;
pub const n_q: u32 = 32;
pub const n_kv: u32 = 8;
pub const head_dim: u32 = 32;
pub const backbone_dim: u32 = 2048;
pub const passes: u32 = 3;
pub const history_frames: usize = 64;
const eps: f32 = 1e-5;
const theta: f32 = 1e6;

const LayerW = struct { op_norm: u64, ffn_norm: u64, w1: u64, w2: u64, w3: u64, q_proj: u64, k_proj: u64, v_proj: u64, o_proj: u64, gate_proj: u64, q_ln: u64, k_ln: u64 };

pub const Sampling = struct {
    temperature: f32 = 0.4,
    repetition_penalty: f32 = 1.2,
};

pub const Depth = struct {
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ops: BlockOps,
    base: hal.GpuBuf,
    k_z: hal.KernelDesc,
    k_qk: hal.KernelDesc,
    k_attn: hal.KernelDesc,
    lin_w: u64,
    lin_b: u64,
    mask: u64,
    final_norm: u64,
    emb: [num_codebooks]u64,
    emb_norm: [num_codebooks]u64,
    lw: [layers]LayerW,
    // activations
    h_in: u64,
    s: u64,
    codes: u64,
    x: u64,
    n: u64,
    t1: u64,
    t2: u64,
    qb: u64,
    kb: u64,
    vb: u64,
    gb: u64,
    ma: u64,
    mb: u64,
    ms: u64,
    cn: u64,
    logits: u64,

    pub const weights_bytes: usize = 192 * 1024 * 1024;
    pub fn bytes() usize {
        return 2 * (backbone_dim + 12 * width * 12 + 12 * inter * 3 + 12 * vocab) + 64 * 1024;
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
    ) !Depth {
        var d: Depth = undefined;
        d.device = device;
        d.q = q;
        d.base = arena.buf;
        d.ops = try BlockOps.load(allocator, io, device, q, sig, hsaco_dir);
        const aud = try runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_audio");
        d.k_z = try device.getKernel(aud, "hix2_lfm3_depth_z_f16");
        d.k_qk = try device.getKernel(aud, "hix2_lfm3_aqk_prep_f16");
        d.k_attn = try device.getKernel(aud, "hix2_lfm3_aattn_f16");
        const up = struct {
            fn f(al: std.mem.Allocator, dv: hal.DeviceHAL, ar: *arena_mod.VramArena, p: *const hix2pack.Hix2PackStream, comptime fmt: []const u8, args: anytype, n: usize) !u64 {
                var nb: [160]u8 = undefined;
                const name = try std.fmt.bufPrint(&nb, fmt, args);
                return (try runner.upload(al, dv, ar, p, name, n)).va;
            }
        }.f;
        const D = "model.depth_decoder.";
        d.lin_w = try up(allocator, device, arena, pack, D ++ "depth_linear.weight", .{}, @as(usize, num_codebooks) * width * backbone_dim);
        d.lin_b = try up(allocator, device, arena, pack, D ++ "depth_linear.bias", .{}, @as(usize, num_codebooks) * width);
        d.mask = try up(allocator, device, arena, pack, D ++ "mask_embedding", .{}, width);
        d.final_norm = try up(allocator, device, arena, pack, D ++ "model.embedding_norm.weight", .{}, width);
        for (0..num_codebooks) |k| {
            d.emb[k] = try up(allocator, device, arena, pack, D ++ "depth_embeddings.{d}.embedding.weight", .{k}, @as(usize, vocab) * width);
            d.emb_norm[k] = try up(allocator, device, arena, pack, D ++ "depth_embeddings.{d}.embedding_norm.weight", .{k}, width);
        }
        const W: usize = width;
        for (0..layers) |i| {
            const P = D ++ "model.layers.{d}.";
            d.lw[i] = .{
                .op_norm = try up(allocator, device, arena, pack, P ++ "operator_norm.weight", .{i}, W),
                .ffn_norm = try up(allocator, device, arena, pack, P ++ "ffn_norm.weight", .{i}, W),
                .w1 = try up(allocator, device, arena, pack, P ++ "feed_forward.w1.weight", .{i}, @as(usize, inter) * W),
                .w3 = try up(allocator, device, arena, pack, P ++ "feed_forward.w3.weight", .{i}, @as(usize, inter) * W),
                .w2 = try up(allocator, device, arena, pack, P ++ "feed_forward.w2.weight", .{i}, W * @as(usize, inter)),
                .q_proj = try up(allocator, device, arena, pack, P ++ "self_attn.q_proj.weight", .{i}, W * W),
                .k_proj = try up(allocator, device, arena, pack, P ++ "self_attn.k_proj.weight", .{i}, @as(usize, n_kv * head_dim) * W),
                .v_proj = try up(allocator, device, arena, pack, P ++ "self_attn.v_proj.weight", .{i}, @as(usize, n_kv * head_dim) * W),
                .o_proj = try up(allocator, device, arena, pack, P ++ "self_attn.o_proj.weight", .{i}, W * W),
                .gate_proj = try up(allocator, device, arena, pack, P ++ "self_attn.gate_proj.weight", .{i}, @as(usize, n_q) * W),
                .q_ln = try up(allocator, device, arena, pack, P ++ "self_attn.q_norm.weight", .{i}, head_dim),
                .k_ln = try up(allocator, device, arena, pack, P ++ "self_attn.k_norm.weight", .{i}, head_dim),
            };
        }
        const A = struct {
            fn f(ar: *arena_mod.VramArena, n: usize) !u64 {
                return (try ar.alloc(n, 256)).va;
            }
        }.f;
        const C: usize = num_codebooks;
        d.h_in = try A(arena, backbone_dim * 2);
        d.s = try A(arena, C * W * 2);
        d.codes = try A(arena, 64);
        d.x = try A(arena, C * W * 2);
        d.n = try A(arena, C * W * 2);
        d.t1 = try A(arena, C * W * 2);
        d.t2 = try A(arena, C * W * 2);
        d.qb = try A(arena, C * W * 2);
        d.kb = try A(arena, C * n_kv * head_dim * 2);
        d.vb = try A(arena, C * n_kv * head_dim * 2);
        d.gb = try A(arena, C * n_q * 2 + 64);
        d.ma = try A(arena, C * inter * 2);
        d.mb = try A(arena, C * inter * 2);
        d.ms = try A(arena, C * inter * 2);
        d.cn = try A(arena, C * W * 2);
        d.logits = try A(arena, C * vocab * 2 + 64);
        return d;
    }

    fn submit(self: *Depth, k: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernel(self.q, k, grid, block, 0, std.mem.asBytes(args), null);
    }

    /// s = depth_linear(h) reshaped [12][1024]. `h_va` = backbone final hidden [2048] f16 (device). Returns VA of s.
    pub fn prepare(self: *Depth, h_va: u64) !u64 {
        const ops = &self.ops;
        try ops.gemm(h_va, 1, backbone_dim, &.{.{ .w = self.lin_w, .out = self.s, .n = num_codebooks * width }});
        try ops.biasAct(self.s, self.lin_b, 1, num_codebooks * width, .none);
        return self.s;
    }

    /// One MaskGIT pass over all 12 codebooks. Returns VA of logits [12][2017] f16 (after `ops.sync`).
    pub fn pass(self: *Depth, codes_in: *const [num_codebooks]i32) !u64 {
        return self.passMasked(codes_in, 0x0FFF);
    }

    /// MaskGIT pass evaluating final emb_norm + tied-head GEMV only for codebooks set in `active_mask`.
    pub fn passMasked(self: *Depth, codes_in: *const [num_codebooks]i32, active_mask: u16) !u64 {
        const ops = &self.ops;
        try self.device.copyH2D(self.base, @intCast(self.codes - self.base.va), std.mem.sliceAsBytes(codes_in));
        var za = abi.Hix2Lfm3DepthZArgs{ .s_va = self.s, .mask_va = self.mask, .codes_va = self.codes, .out_va = self.x, .emb_va = undefined, .width = width, .pad = 0 };
        za.emb_va = self.emb;
        try self.submit(self.k_z, .{ num_codebooks, 1, 1 }, .{ 256, 1, 1 }, &za);
        const T = num_codebooks;
        for (0..layers) |li| {
            const l = &self.lw[li];
            try ops.rms(self.x, l.op_norm, self.n, T, width, eps);
            try ops.gemm(self.n, T, width, &.{
                .{ .w = l.q_proj, .out = self.qb, .n = width },
                .{ .w = l.k_proj, .out = self.kb, .n = n_kv * head_dim },
                .{ .w = l.v_proj, .out = self.vb, .n = n_kv * head_dim },
                .{ .w = l.gate_proj, .out = self.gb, .n = n_q },
            });
            const qa = abi.Hix2Lfm3AQkPrepArgs{ .q_va = self.qb, .k_va = self.kb, .q_norm_w_va = l.q_ln, .k_norm_w_va = l.k_ln, .n_q = n_q, .n_kv = n_kv, .head_dim = head_dim, .tokens = T, .rope_theta = theta, .eps = eps };
            try self.submit(self.k_qk, .{ T, n_q + n_kv, 1 }, .{ 32, 1, 1 }, &qa);
            const aa = abi.Hix2Lfm3AAttnArgs{ .q_va = self.qb, .k_va = self.kb, .v_va = self.vb, .out_va = self.t1, .n_q = n_q, .n_kv = n_kv, .head_dim = head_dim, .tokens = T, .window = 32, .causal = 0, .gate_va = self.gb };
            try self.submit(self.k_attn, .{ T, n_q, 1 }, .{ 32, 1, 1 }, &aa);
            try ops.gemm(self.t1, T, width, &.{.{ .w = l.o_proj, .out = self.t2, .n = width }});
            try ops.add(self.x, self.t2, @as(u64, T) * width);
            try ops.mlp(self.x, .{ .ffn_norm = l.ffn_norm, .w1 = l.w1, .w3 = l.w3, .w2 = l.w2 }, .{ .n = self.n, .ma = self.ma, .mb = self.mb, .ms = self.ms, .t = self.t2 }, T, width, inter, eps);
        }
        try ops.rms(self.x, self.final_norm, self.n, T, width, eps);
        var segs: [num_codebooks]abi.Hix2BatchedDenseSeg = undefined;
        var n_segs: usize = 0;
        for (0..num_codebooks) |k| {
            if ((active_mask & (@as(u16, 1) << @intCast(k))) == 0) continue;
            const row = self.n + @as(u64, k) * width * 2;
            const cn_k = self.cn + @as(u64, k) * width * 2;
            try ops.rms(row, self.emb_norm[k], cn_k, 1, width, eps);
            segs[n_segs] = .{
                .x_va = cn_k,
                .w_va = self.emb[k],
                .w_scale_va = 0,
                .out_va = self.logits + @as(u64, k) * vocab * 2,
                .n_rows = vocab,
                .ldx = width,
                .ldo = vocab,
                .out_f32 = 0,
            };
            n_segs += 1;
        }
        var off: usize = 0;
        while (off < n_segs) {
            const take = @min(abi.HIX2_BATCHED_DENSE_MAX_SEGS, n_segs - off);
            try ops.multiGemv(1, width, segs[off..][0..take]);
            off += take;
        }
        try ops.sync();
        return self.logits;
    }

    /// One frame from the backbone hidden `h_va`: 3 passes over `perm` (4 codebooks each). `host` is scratch for
    /// the logits readback. The caller handles the end-of-audio check and the history push.
    pub fn frame(self: *Depth, h_va: u64, perm: *const [num_codebooks]u8, samp: Sampling, hist: *const History, rng: std.Random, out: *[num_codebooks]u16) !void {
        _ = try self.prepare(h_va);
        var codes: [num_codebooks]i32 = @splat(-1);
        var host: [num_codebooks * vocab]u16 = undefined;
        for (0..passes) |p| {
            var mask: u16 = 0;
            for (perm[p * 4 ..][0..4]) |k| mask |= @as(u16, 1) << @intCast(k);
            const lg = try self.passMasked(&codes, mask);
            try self.device.copyD2H(std.mem.sliceAsBytes(&host), self.base, @intCast(lg - self.base.va));
            for (perm[p * 4 ..][0..4]) |k| {
                out[k] = sampleCodebook(host[@as(usize, k) * vocab ..][0..vocab], k, hist, samp, rng);
            }
            for (perm[p * 4 ..][0..4]) |k| codes[k] = out[k];
        }
    }
};

/// Frame state kept on the host: per-codebook history of the last 64 non-EOS frames for the repetition penalty.
pub const History = struct {
    codes: [history_frames][num_codebooks]u16 = undefined,
    len: usize = 0,
    head: usize = 0,

    pub fn push(self: *History, frame: *const [num_codebooks]u16) void {
        self.codes[self.head] = frame.*;
        self.head = (self.head + 1) % history_frames;
        if (self.len < history_frames) self.len += 1;
    }
};

/// Sample one codebook (`_sample` of the HF model): repetition penalty over this codebook's recent codes, then argmax
/// (temperature 0) or temperature softmax sampling.
pub fn sampleCodebook(logits_bits: []const u16, k: usize, hist: *const History, s: Sampling, rng: std.Random) u16 {
    var sc: [vocab]f32 = undefined;
    for (&sc, logits_bits) |*o, b| o.* = util.common.f16BitsToF32(b);
    var seen: [vocab]bool = @splat(false);
    for (0..hist.len) |i| seen[hist.codes[i][k]] = true;
    if (s.repetition_penalty != 1.0) {
        for (&sc, seen) |*v, sn| {
            if (sn) v.* = if (v.* < 0) v.* * s.repetition_penalty else v.* / s.repetition_penalty;
        }
    }
    return @intCast(util.sampling.sampleFromLogits(&sc, .{ .temperature = s.temperature }, 0.0, rng.float(f64)));
}
