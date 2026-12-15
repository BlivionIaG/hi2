//! LFM3-VL vision tower + projector on the shared LFM block kernels: patchifier -> 14 layers (8 gated 3x3 conv,
//! 6 bidirectional GQA attention, SwiGLU MLP, pre-norm residuals) -> LayerNorm -> 2x2 merge -> Linear/GELU/Linear.
//! Tokens are in 2x2 merge-block order; frames of equal grid size are processed in one launch.
const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const runner = @import("runner.zig");
const block_ops = @import("block_ops.zig");
const BlockOps = block_ops.BlockOps;
const image_prep = @import("image_prep.zig");
const patch: u32 = image_prep.patch;

pub const hidden: u32 = 1024;
pub const layers: u32 = 14;
pub const inter: u32 = 2560;
pub const n_q: u32 = 16;
pub const n_kv: u32 = 8;
pub const head_dim: u32 = 64;
pub const patch_dim: u32 = 1536;
pub const merge: u32 = 2;
/// Largest decoded source image the device scratch holds.
pub const max_src_pixels: usize = 16 * 1024 * 1024;
pub const proj_hidden: u32 = 4096;
pub const out_dim: u32 = 2048;
const eps: f32 = 1e-5;
const theta: f32 = 1e6;
const is_attn = [layers]bool{ false, false, true, false, true, false, true, false, true, false, true, false, true, false };

const LayerW = struct {
    op_norm: u64 = 0,
    ffn_norm: u64 = 0,
    w1: u64 = 0,
    w2: u64 = 0,
    w3: u64 = 0,
    in_proj: u64 = 0, // conv
    spatial: u64 = 0,
    out_proj: u64 = 0, // conv out_proj / attn out_proj
    q_proj: u64 = 0,
    k_proj: u64 = 0,
    v_proj: u64 = 0,
    q_ln: u64 = 0,
    k_ln: u64 = 0,
};

pub const Kernels = struct {
    vconv: hal.KernelDesc,
    vqk: hal.KernelDesc,
    vattn: hal.KernelDesc,
    nv12: hal.KernelDesc,
    resize_h: hal.KernelDesc,
    resize_v: hal.KernelDesc,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !Kernels {
        const vis = try runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_vision");
        return .{
            .vconv = try device.getKernel(vis, "hix2_lfm3_vconv_f16"),
            .vqk = try device.getKernel(vis, "hix2_lfm3_vqk_prep_f16"),
            .vattn = try device.getKernel(vis, "hix2_lfm3_vattn_f16"),
            .nv12 = try device.getKernel(vis, "hix2_lfm3_nv12_to_rgb"),
            .resize_h = try device.getKernel(vis, "hix2_lfm3_resize_h"),
            .resize_v = try device.getKernel(vis, "hix2_lfm3_resize_v_patchify"),
        };
    }
};

pub const Observer = struct {
    ctx: *anyopaque,
    /// After the embedding (`layer` = 0) and after each layer (`layer` = i + 1); queue drained; `h_va` is [n, hidden] f16.
    on_layer: *const fn (ctx: *anyopaque, layer: u32, h_va: u64, n: u32) anyerror!void,
};

pub const Vision = struct {
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    ops: BlockOps,
    k: Kernels,
    arena_buf: hal.GpuBuf,
    max_patches: u32,
    patchifier: u64,
    embed_norm: u64,
    lw: [layers]LayerW,
    ln_w: u64,
    ln_b: u64,
    l1_w: u64,
    l1_b: u64,
    l2_w: u64,
    l2_b: u64,
    // activations
    rgb: u64, // decoded source image [h, w, 3] u8 (VCN NV12 -> RGB, or an uploaded PNG/PPM/BMP)
    mid: u64, // horizontally resized [h, out_w, 3] u8
    px: u64,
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

    /// Activation bytes for up to `max_patches` patches per call (weights are accounted separately).
    pub fn bytes(max_patches: u32) usize {
        const n: usize = max_patches;
        const scratch: usize = 2 * max_src_pixels * 3;
        const per: usize = 2 * (patch_dim + 4 * hidden + 3 * hidden + hidden + 2 * (hidden / 2) + 3 * inter + (proj_hidden + out_dim) / 4);
        return per * n + scratch + 40 * 256;
    }
    pub const weights_bytes: usize = 480 * 1024 * 1024;

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        arena: *arena_mod.VramArena,
        pack: *const hix2pack.Hix2PackStream,
        max_patches: u32,
    ) !Vision {
        var v: Vision = undefined;
        v.device = device;
        v.q = q;
        v.sig = sig;
        v.ops = try BlockOps.load(allocator, io, device, q, sig, hsaco_dir);
        v.k = try Kernels.load(allocator, io, device, hsaco_dir);
        v.arena_buf = arena.buf;
        v.max_patches = max_patches;
        const H: usize = hidden;
        const up = struct {
            fn f(a: std.mem.Allocator, d: hal.DeviceHAL, ar: *arena_mod.VramArena, p: *const hix2pack.Hix2PackStream, comptime fmt: []const u8, args: anytype, n: usize) !u64 {
                var nb: [160]u8 = undefined;
                const name = try std.fmt.bufPrint(&nb, fmt, args);
                return (try runner.upload(a, d, ar, p, name, n)).va;
            }
        }.f;
        v.patchifier = try up(allocator, device, arena, pack, "model.vision_tower.patchifier.weight", .{}, H * patch_dim);
        v.embed_norm = try up(allocator, device, arena, pack, "model.vision_tower.embedding_norm.weight", .{}, H);
        for (0..layers) |i| {
            var l = LayerW{};
            const P = "model.vision_tower.layers.{d}.";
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
                l.spatial = try up(allocator, device, arena, pack, P ++ "conv.spatial_conv.weight", .{i}, H * 9);
                l.out_proj = try up(allocator, device, arena, pack, P ++ "conv.out_proj.weight", .{i}, H * H);
            }
            v.lw[i] = l;
        }
        v.ln_w = try up(allocator, device, arena, pack, "model.multi_modal_projector.layer_norm.weight", .{}, H);
        v.ln_b = try up(allocator, device, arena, pack, "model.multi_modal_projector.layer_norm.bias", .{}, H);
        v.l1_w = try up(allocator, device, arena, pack, "model.multi_modal_projector.linear_1.weight", .{}, @as(usize, proj_hidden) * proj_hidden);
        v.l1_b = try up(allocator, device, arena, pack, "model.multi_modal_projector.linear_1.bias", .{}, proj_hidden);
        v.l2_w = try up(allocator, device, arena, pack, "model.multi_modal_projector.linear_2.weight", .{}, @as(usize, out_dim) * proj_hidden);
        v.l2_b = try up(allocator, device, arena, pack, "model.multi_modal_projector.linear_2.bias", .{}, out_dim);

        const N: usize = max_patches;
        v.rgb = (try arena.alloc(max_src_pixels * 3, 256)).va;
        v.mid = (try arena.alloc(max_src_pixels * 3, 256)).va;
        v.px = (try arena.alloc(N * patch_dim * 2, 256)).va;
        v.h = (try arena.alloc(N * H * 2, 256)).va;
        v.n = (try arena.alloc(N * H * 2, 256)).va;
        v.t1 = (try arena.alloc(N * H * 2, 256)).va;
        v.t2 = (try arena.alloc(N * H * 2, 256)).va;
        v.bcx = (try arena.alloc(N * 3 * H * 2, 256)).va;
        v.qb = (try arena.alloc(N * H * 2, 256)).va;
        v.kb = (try arena.alloc(N * H / 2 * 2, 256)).va;
        v.vb = (try arena.alloc(N * H / 2 * 2, 256)).va;
        v.ma = (try arena.alloc(N * inter * 2, 256)).va;
        v.mb = (try arena.alloc(N * inter * 2, 256)).va;
        v.ms = (try arena.alloc(N * inter * 2, 256)).va;
        v.p1 = (try arena.alloc(N / 4 * proj_hidden * 2, 256)).va;
        v.out = (try arena.alloc(N / 4 * out_dim * 2, 256)).va;
        return v;
    }

    /// Embeddings [frames * grid_h * grid_w / 4, 2048] f16 for `pixels` ([frames * grid_h * grid_w, 1536] f16, merge-block
    /// order). Returns the device VA of the result (valid until the next call).
    pub fn encode(self: *Vision, pixels: []const u16, grid_h: u32, grid_w: u32, frames: u32, obs: ?Observer) !u64 {
        std.debug.assert(pixels.len == @as(usize, grid_h) * grid_w * frames * patch_dim);
        try self.device.copyH2D(self.arena_buf, @intCast(self.px - self.arena_buf.va), std.mem.sliceAsBytes(pixels));
        return self.encodeStaged(grid_h, grid_w, frames, obs);
    }

    pub const Source = union(enum) {
        /// Interleaved RGB u8 on the host.
        rgb: []const u8,
        /// VCN-decoded NV12 surface (device addresses).
        nv12: struct { y_va: u64, uv_va: u64, y_pitch: u32, uv_pitch: u32, is_gray: bool },
    };

    /// Source frame of a stage: pixels plus their size.
    pub const Frame = struct { src: Source, width: u32, height: u32 };

    /// GPU preprocessing of one frame (NV12/RGB -> antialiased bicubic resize -> normalise -> patchify into `px`) into
    /// temporal slot(s) `t_mode` (0 both, 1 first, 2 second). Waits for the GPU so the caller may reuse its source surface.
    fn stageFrame(self: *Vision, f: Frame, grid: image_prep.Size, t_mode: u32) !void {
        const out_w = grid.w;
        const out_h = grid.h;
        const width = f.width;
        const height = f.height;
        if (@as(usize, width) * height > max_src_pixels or @as(usize, out_w) * height > max_src_pixels) return error.ImageTooLarge;
        if ((out_w / patch) * (out_h / patch) > self.max_patches) return error.ImageTooLarge;
        switch (f.src) {
            .rgb => |b| try self.device.copyH2D(self.arena_buf, @intCast(self.rgb - self.arena_buf.va), b),
            .nv12 => |n| {
                const a = abi.Hix2Lfm3Nv12ToRgbArgs{ .y_va = n.y_va, .uv_va = n.uv_va, .rgb_va = self.rgb, .width = width, .height = height, .y_pitch = n.y_pitch, .uv_pitch = n.uv_pitch, .is_gray = @intFromBool(n.is_gray), .pad = 0 };
                try self.device.submitKernel(self.q, self.k.nv12, .{ (width * height + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a), null);
            },
        }
        const h = abi.Hix2Lfm3ResizeArgs{ .src_va = self.rgb, .dst_va = self.mid, .in_w = width, .in_h = height, .out_w = out_w, .out_h = out_h, .t_mode = 0, .pad = 0 };
        try self.device.submitKernel(self.q, self.k.resize_h, .{ (out_w * height + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&h), null);
        const vv = abi.Hix2Lfm3ResizeArgs{ .src_va = self.mid, .dst_va = self.px, .in_w = out_w, .in_h = height, .out_w = out_w, .out_h = out_h, .t_mode = t_mode, .pad = 0 };
        // the vertical pass reads `mid` with in_h rows resized to out_h rows
        try self.device.submitKernel(self.q, self.k.resize_v, .{ (out_w * out_h + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&vv), null);
    }

    /// One image: the frame fills both temporal slots.
    pub fn encodeImage(self: *Vision, src: Source, width: u32, height: u32, grid: image_prep.Size) !u64 {
        try self.stageFrame(.{ .src = src, .width = width, .height = height }, grid, 0);
        return self.encodeStagedImpl(grid.h / patch, grid.w / patch, 1, null, true);
    }

    /// Async image encode on the shared AQL queue (caller continues queueing on `self.q`).
    pub fn encodeImageAsync(self: *Vision, src: Source, width: u32, height: u32, grid: image_prep.Size) !u64 {
        try self.stageFrame(.{ .src = src, .width = width, .height = height }, grid, 0);
        return self.encodeStagedImpl(grid.h / patch, grid.w / patch, 1, null, false);
    }

    /// One video frame group: `a` and `b` (any source size) fill temporal slot 0 and 1 of a single `grid`.
    /// `next` runs once the first frame is consumed, so a single decode surface can be refilled for `b`.
    pub fn encodePair(self: *Vision, a: Frame, grid: image_prep.Size, ctx: *anyopaque, next: *const fn (*anyopaque) anyerror!Frame) !u64 {
        try self.stageFrame(a, grid, 1);
        try self.ops.sync();
        const b = try next(ctx);
        try self.stageFrame(b, grid, 2);
        return self.encodeStagedImpl(grid.h / patch, grid.w / patch, 1, null, true);
    }

    /// Async pair encode when `a` and `b` live in distinct buffers (no inter-frame sync needed on `self.q`).
    pub fn encodePairDualAsync(self: *Vision, a: Frame, b: Frame, grid: image_prep.Size) !u64 {
        try self.stageFrame(a, grid, 1);
        try self.stageFrame(b, grid, 2);
        return self.encodeStagedImpl(grid.h / patch, grid.w / patch, 1, null, false);
    }

    fn encodeStaged(self: *Vision, grid_h: u32, grid_w: u32, frames: u32, obs: ?Observer) !u64 {
        return self.encodeStagedImpl(grid_h, grid_w, frames, obs, true);
    }

    /// Runs the tower on the patches already in `px`.
    fn encodeStagedImpl(self: *Vision, grid_h: u32, grid_w: u32, frames: u32, obs: ?Observer, sync_end: bool) !u64 {
        const T = grid_h * grid_w;
        const N = T * frames;
        std.debug.assert(N <= self.max_patches and grid_h % merge == 0 and grid_w % merge == 0);
        const ops = &self.ops;
        try ops.gemm(self.px, N, patch_dim, &.{.{ .w = self.patchifier, .out = self.h, .n = hidden }});
        try ops.rms(self.h, self.embed_norm, self.h, N, hidden, eps);
        if (obs) |o| {
            try self.ops.sync();
            try o.on_layer(o.ctx, 0, self.h, N);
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
                const qa = abi.Hix2Lfm3VQkPrepArgs{ .q_va = self.qb, .k_va = self.kb, .q_norm_w_va = l.q_ln, .k_norm_w_va = l.k_ln, .n_q = n_q, .n_kv = n_kv, .head_dim = head_dim, .grid_h = grid_h, .grid_w = grid_w, .tokens_per_frame = T, .rope_theta = theta, .eps = eps };
                try self.device.submitKernel(self.q, self.k.vqk, .{ N, n_q + n_kv, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&qa), null);
                const aa = abi.Hix2Lfm3VAttnArgs{ .q_va = self.qb, .k_va = self.kb, .v_va = self.vb, .out_va = self.t1, .n_q = n_q, .n_kv = n_kv, .head_dim = head_dim, .tokens_per_frame = T };
                try self.device.submitKernel(self.q, self.k.vattn, .{ (T + 127) / 128, n_q, frames }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&aa), null);
            } else {
                try ops.gemm(self.n, N, hidden, &.{.{ .w = l.in_proj, .out = self.bcx, .n = 3 * hidden }});
                const ca = abi.Hix2Lfm3VConvArgs{ .bcx_va = self.bcx, .w_va = l.spatial, .out_va = self.t1, .channels = hidden, .grid_h = grid_h, .grid_w = grid_w, .tokens_per_frame = T };
                try self.device.submitKernel(self.q, self.k.vconv, .{ N, 1, 1 }, .{ hidden / 8, 1, 1 }, 0, std.mem.asBytes(&ca), null);
            }
            try ops.gemm(self.t1, N, hidden, &.{.{ .w = l.out_proj, .out = self.t2, .n = hidden }});
            try ops.add(self.h, self.t2, @as(u64, N) * hidden);
            try ops.mlp(self.h, .{ .ffn_norm = l.ffn_norm, .w1 = l.w1, .w3 = l.w3, .w2 = l.w2 }, .{ .n = self.n, .ma = self.ma, .mb = self.mb, .ms = self.ms, .t = self.t2 }, N, hidden, inter, eps);
            if (obs) |o| {
                try self.ops.sync();
                try o.on_layer(o.ctx, @intCast(li + 1), self.h, N);
            }
        }
        // Projector: LayerNorm(1024) -> [N/4, 4096] (merge block = 4 consecutive tokens) -> Linear+GELU -> Linear.
        try ops.layerNorm(self.h, self.ln_w, self.ln_b, self.n, N, hidden, 1e-6);
        const M = N / 4;
        try ops.gemm(self.n, M, proj_hidden, &.{.{ .w = self.l1_w, .out = self.p1, .n = proj_hidden }});
        try ops.biasAct(self.p1, self.l1_b, M, proj_hidden, .gelu);
        try ops.gemm(self.p1, M, proj_hidden, &.{.{ .w = self.l2_w, .out = self.out, .n = out_dim }});
        try ops.biasAct(self.out, self.l2_b, M, out_dim, .none);
        if (sync_end) try self.ops.sync();
        return self.out;
    }
};
