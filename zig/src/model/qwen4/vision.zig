//! Qwen4 Vision Encoder + M-RoPE position builder.
//!
//! Matches HF `Qwen3_5VisionModel` & `Qwen3_5Model.get_rope_index`:
//! - Antialiased bicubic resize + [C=3, T=2, P=16, P=16] patchify in 2x2 merge-block order
//!   (reusing `hix2_lfm3_nv12_to_rgb`, `hix2_lfm3_resize_h`, `hix2_lfm3_resize_v_patchify`).
//! - Bilinearly interpolated `pos_embed` (`align_corners=true`) + patch projection (`1536 -> H`).
//! - `depth` bidirectional ViT blocks (`LayerNorm` eps=1e-6 -> interleaved QKV -> 2D axial RoPE
//!   -> Wave32 `vit_attn_f16` (`head_dim=72`) -> Proj+Bias+Resid -> `LayerNorm` -> GELU_TANH MLP+Bias+Resid).
//! - Pre-shuffle `LayerNorm` -> spatial 2x2 merge reshape `[N/4, 4*H]` -> `GELU_EXACT` FC1 -> FC2.
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const image_prep = @import("../lfm3/image_prep.zig");
const lfm3_runner = @import("../lfm3/runner.zig");

const pipe: hal.DispatchOpts = .{ .flush_doorbell = false };

pub const Qwen4VisionConfig = struct {
    hidden_size: u32 = 1152,
    depth: u32 = 27,
    num_heads: u32 = 16,
    head_dim: u32 = 72,
    intermediate_size: u32 = 4304,
    out_hidden_size: u32 = 2048,
    patch_size: u32 = 16,
    temporal_patch_size: u32 = 2,
    spatial_merge_size: u32 = 2,
    num_position_embeddings: u32 = 2304,
    layer_norm_eps: f32 = 1.0e-6,
    rope_theta: f32 = 10000.0,
    min_pixels: u64 = 65536,
    max_pixels: u64 = 16777216,

    pub fn fromModelConfig(mc: model_config.ModelConfig) Qwen4VisionConfig {
        const heads = @max(mc.vis_num_heads, 1);
        return .{
            .hidden_size = mc.vis_hidden_size,
            .depth = mc.vis_depth,
            .num_heads = heads,
            .head_dim = mc.vis_hidden_size / heads,
            .intermediate_size = mc.vis_intermediate_size,
            .out_hidden_size = mc.vis_out_hidden_size,
            .patch_size = mc.vis_patch_size,
            .temporal_patch_size = mc.vis_temporal_patch_size,
            .spatial_merge_size = mc.vis_spatial_merge_size,
            .num_position_embeddings = mc.vis_num_position_embeddings,
            .layer_norm_eps = mc.vis_layer_norm_eps,
        };
    }

    pub fn gridSide(self: Qwen4VisionConfig) u32 {
        return std.math.sqrt(self.num_position_embeddings);
    }

    pub fn patchK(self: Qwen4VisionConfig) u32 {
        return 3 * self.temporal_patch_size * self.patch_size * self.patch_size;
    }

    pub fn mergerInDim(self: Qwen4VisionConfig) u32 {
        return self.hidden_size * self.spatial_merge_size * self.spatial_merge_size;
    }

    pub fn imageTokenCount(self: Qwen4VisionConfig, width: u32, height: u32) u32 {
        return image_prep.tokenCountWithBounds(width, height, self.min_pixels, self.max_pixels);
    }

    pub fn smartResize(self: Qwen4VisionConfig, width: u32, height: u32) !image_prep.Size {
        return image_prep.smartResizeWithBounds(height, width, self.min_pixels, self.max_pixels);
    }
};

pub fn imageTokenCountStatic(width: u32, height: u32) u32 {
    return image_prep.tokenCountWithBounds(width, height, 65536, 16777216);
}

pub const Qwen4VisionKernels = struct {
    vit_gemm: hal.KernelDesc,
    vit_pos_add: hal.KernelDesc,
    vit_qkv_rope: hal.KernelDesc,
    vit_attn: hal.KernelDesc,
    embed_inject: hal.KernelDesc,
    layernorm: hal.KernelDesc,
    nv12: hal.KernelDesc,
    resize_h: hal.KernelDesc,
    resize_v: hal.KernelDesc,

    pub fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !Qwen4VisionKernels {
        const qv = try lfm3_runner.loadModule(allocator, io, device, hsaco_dir, "qwen4_vision");
        const lv = try lfm3_runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_vision");
        const lb = try lfm3_runner.loadModule(allocator, io, device, hsaco_dir, "lfm3_block");
        return .{
            .vit_gemm = try device.getKernel(qv, "hix2_qwen4_vit_gemm_f16"),
            .vit_pos_add = try device.getKernel(qv, "hix2_qwen4_vit_pos_add_f16"),
            .vit_qkv_rope = try device.getKernel(qv, "hix2_qwen4_vit_qkv_rope_f16"),
            .vit_attn = try device.getKernel(qv, "hix2_qwen4_vit_attn_f16"),
            .embed_inject = try device.getKernel(qv, "hix2_qwen4_embed_inject_f16"),
            .layernorm = try device.getKernel(lb, "hix2_lfm3_layernorm_f16"),
            .nv12 = try device.getKernel(lv, "hix2_lfm3_nv12_to_rgb"),
            .resize_h = try device.getKernel(lv, "hix2_lfm3_resize_h"),
            .resize_v = try device.getKernel(lv, "hix2_lfm3_resize_v_patchify"),
        };
    }
};

pub const BlockWeights = struct {
    ln1_w: u64,
    ln1_b: u64,
    qkv_w: u64,
    qkv_b: u64,
    proj_w: u64,
    proj_b: u64,
    ln2_w: u64,
    ln2_b: u64,
    fc1_w: u64,
    fc1_b: u64,
    fc2_w: u64,
    fc2_b: u64,
};

pub const Observer = struct {
    ctx: ?*anyopaque = null,
    after_patch_embed: ?*const fn (?*anyopaque, u64, u32) anyerror!void = null,
    after_block0: ?*const fn (?*anyopaque, u64, u32) anyerror!void = null,
    after_blocks: ?*const fn (?*anyopaque, u64, u32) anyerror!void = null,
    after_merger: ?*const fn (?*anyopaque, u64, u32) anyerror!void = null,
};

pub const Source = union(enum) {
    rgb_u8: []const u8,
    nv12_va: struct { y: u64, uv: u64, y_pitch: u32, uv_pitch: u32, is_gray: bool = false },
};

pub const Qwen4Vision = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    cfg: Qwen4VisionConfig,
    k: Qwen4VisionKernels,
    max_patches: u32,
    arena: arena_mod.VramArena,

    // Weight device VAs
    patch_w: u64,
    patch_b: u64,
    pos_embed: u64,
    blocks: []BlockWeights,
    merger_ln_w: u64,
    merger_ln_b: u64,
    merger_fc1_w: u64,
    merger_fc1_b: u64,
    merger_fc2_w: u64,
    merger_fc2_b: u64,

    // Activation scratch VAs inside arena
    px: u64,
    h: u64,
    norm: u64,
    qkv: u64,
    attn_out: u64,
    mlp: u64,
    out_emb: u64,
    out_slice: arena_mod.VramSlice,

    // Lazy growable staging buffers for raw RGB & intermediate resized RGB
    raw_buf: ?hal.GpuBuf = null,
    mid_buf: ?hal.GpuBuf = null,

    pub fn weightBytes(cfg: Qwen4VisionConfig) usize {
        const d: usize = cfg.hidden_size;
        const pk: usize = cfg.patchK();
        const pe: usize = cfg.num_position_embeddings;
        const m_in: usize = cfg.mergerInDim();
        const mlp_d: usize = cfg.intermediate_size;
        const od: usize = cfg.out_hidden_size;
        const per_blk_elems = 2 * d * 2 + 3 * d * d + 3 * d + d * d + d + 2 * mlp_d * d + mlp_d + d;
        return (d * pk + d + pe * d + cfg.depth * per_blk_elems + 2 * d + m_in * m_in + m_in + od * m_in + od) * 2 +
            cfg.depth * 4096 + 256 * 1024;
    }

    pub fn actBytes(cfg: Qwen4VisionConfig, max_patches: u32) usize {
        const n: usize = max_patches;
        const d: usize = cfg.hidden_size;
        const pk: usize = cfg.patchK();
        const mlp_d: usize = cfg.intermediate_size;
        const merge_u: usize = @as(usize, cfg.spatial_merge_size) * cfg.spatial_merge_size;
        const n_merged: usize = (n + merge_u - 1) / merge_u;
        const m_in: usize = cfg.mergerInDim();
        const od: usize = cfg.out_hidden_size;
        const work_d: usize = @max(d, @max(mlp_d, m_in));
        return (n * pk + n * d * 2 + n * 3 * d + n * d + n * work_d + n_merged * @max(od, m_in)) * 2 + 256 * 1024;
    }

    fn allocState(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: Qwen4VisionKernels,
        cfg: Qwen4VisionConfig,
        max_patches: u32,
        arena: *arena_mod.VramArena,
    ) !struct {
        blocks: []BlockWeights,
        px: u64,
        h: u64,
        norm: u64,
        qkv: u64,
        attn_out: u64,
        mlp: u64,
        out_emb: u64,
        out_slice: arena_mod.VramSlice,
    } {
        _ = device;
        _ = dev_idx;
        _ = mem_kind;
        _ = q;
        _ = sig;
        _ = k;
        const blocks = try allocator.alloc(BlockWeights, cfg.depth);
        errdefer allocator.free(blocks);
        const n: usize = max_patches;
        const d: usize = cfg.hidden_size;
        const pk: usize = cfg.patchK();
        const mlp_d: usize = cfg.intermediate_size;
        const merge_u: usize = @as(usize, cfg.spatial_merge_size) * cfg.spatial_merge_size;
        const n_merged: usize = (n + merge_u - 1) / merge_u;
        const px_sl = try arena.alloc(n * pk * 2, 128);
        const h_sl = try arena.alloc(@max(n * d, n_merged * cfg.mergerInDim()) * 2, 128);
        const norm_sl = try arena.alloc(n * d * 2, 128);
        const qkv_sl = try arena.alloc(n * 3 * d * 2, 128);
        const attn_sl = try arena.alloc(n * d * 2, 128);
        const mlp_sl = try arena.alloc(@max(n * mlp_d, n_merged * cfg.mergerInDim()) * 2, 128);
        const out_sl = try arena.alloc(n_merged * cfg.out_hidden_size * 2, 128);
        return .{
            .blocks = blocks,
            .px = px_sl.va,
            .h = h_sl.va,
            .norm = norm_sl.va,
            .qkv = qkv_sl.va,
            .attn_out = attn_sl.va,
            .mlp = mlp_sl.va,
            .out_emb = out_sl.va,
            .out_slice = out_sl,
        };
    }

    fn uploadF16FromSt(dir: *st_dir.SafetensorsDir, arena: *arena_mod.VramArena, allocator: std.mem.Allocator, device: hal.DeviceHAL, name: []const u8) !u64 {
        const res = try st_dir.getTensorReq(dir, name);
        const bytes = try st_dir.tensorBytesConverted(allocator, res, .f16);
        defer allocator.free(bytes);
        return (try arena.allocUpload(device, bytes, 128)).va;
    }

    fn uploadF16FromPack(pf: anytype, arena: *arena_mod.VramArena, allocator: std.mem.Allocator, device: hal.DeviceHAL, name: []const u8) !u64 {
        const entry = pf.getEntry(name) orelse return error.MissingRequiredTensor;
        const PType = @TypeOf(pf.*);
        if (comptime @hasDecl(PType, "readEntryAllocDropCache")) {
            const buf = try pf.readEntryAllocDropCache(allocator, name);
            defer allocator.free(buf);
            if (entry.dtype == .f16) return (try arena.allocUpload(device, buf, 128)).va;
            if (entry.dtype == .bf16) {
                const f16_u16 = try util.common.bf16BytesToF16(allocator, buf);
                defer allocator.free(f16_u16);
                return (try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 128)).va;
            }
            return error.UnsupportedDType;
        } else {
            const raw = pf.entryBytes(entry);
            if (entry.dtype == .f16) return (try arena.allocUpload(device, raw, 128)).va;
            if (entry.dtype == .bf16) {
                const f16_u16 = try util.common.bf16BytesToF16(allocator, raw);
                defer allocator.free(f16_u16);
                return (try arena.allocUpload(device, std.mem.sliceAsBytes(f16_u16), 128)).va;
            }
            return error.UnsupportedDType;
        }
    }

    pub fn initFromSafetensors(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        dir: *st_dir.SafetensorsDir,
        cfg: Qwen4VisionConfig,
        max_patches: u32,
    ) !Qwen4Vision {
        const k = try Qwen4VisionKernels.load(allocator, io, device, hsaco_dir);
        var arena = try arena_mod.VramArena.init(device, dev_idx, weightBytes(cfg) + actBytes(cfg, max_patches), mem_kind);
        errdefer arena.deinit(device);

        const patch_w = try uploadF16FromSt(dir, &arena, allocator, device, "model.visual.patch_embed.proj.weight");
        const patch_b = try uploadF16FromSt(dir, &arena, allocator, device, "model.visual.patch_embed.proj.bias");
        const pos_embed = try uploadF16FromSt(dir, &arena, allocator, device, "model.visual.pos_embed.weight");
        const merger_ln_w = try uploadF16FromSt(dir, &arena, allocator, device, "model.visual.merger.norm.weight");
        const merger_ln_b = try uploadF16FromSt(dir, &arena, allocator, device, "model.visual.merger.norm.bias");
        const merger_fc1_w = try uploadF16FromSt(dir, &arena, allocator, device, "model.visual.merger.linear_fc1.weight");
        const merger_fc1_b = try uploadF16FromSt(dir, &arena, allocator, device, "model.visual.merger.linear_fc1.bias");
        const merger_fc2_w = try uploadF16FromSt(dir, &arena, allocator, device, "model.visual.merger.linear_fc2.weight");
        const merger_fc2_b = try uploadF16FromSt(dir, &arena, allocator, device, "model.visual.merger.linear_fc2.bias");

        const st = try allocState(allocator, device, dev_idx, mem_kind, q, sig, k, cfg, max_patches, &arena);
        errdefer allocator.free(st.blocks);

        var buf: [128]u8 = undefined;
        for (st.blocks, 0..) |*blk, i| {
            blk.* = .{
                .ln1_w = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm1.weight", .{i})),
                .ln1_b = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm1.bias", .{i})),
                .qkv_w = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.qkv.weight", .{i})),
                .qkv_b = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.qkv.bias", .{i})),
                .proj_w = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.proj.weight", .{i})),
                .proj_b = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.attn.proj.bias", .{i})),
                .ln2_w = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm2.weight", .{i})),
                .ln2_b = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.norm2.bias", .{i})),
                .fc1_w = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{i})),
                .fc1_b = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{i})),
                .fc2_w = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{i})),
                .fc2_b = try uploadF16FromSt(dir, &arena, allocator, device, try std.fmt.bufPrint(&buf, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{i})),
            };
        }

        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .mem_kind = mem_kind,
            .q = q,
            .sig = sig,
            .cfg = cfg,
            .k = k,
            .max_patches = max_patches,
            .arena = arena,
            .patch_w = patch_w,
            .patch_b = patch_b,
            .pos_embed = pos_embed,
            .blocks = st.blocks,
            .merger_ln_w = merger_ln_w,
            .merger_ln_b = merger_ln_b,
            .merger_fc1_w = merger_fc1_w,
            .merger_fc1_b = merger_fc1_b,
            .merger_fc2_w = merger_fc2_w,
            .merger_fc2_b = merger_fc2_b,
            .px = st.px,
            .h = st.h,
            .norm = st.norm,
            .qkv = st.qkv,
            .attn_out = st.attn_out,
            .mlp = st.mlp,
            .out_emb = st.out_emb,
            .out_slice = st.out_slice,
        };
    }

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        pf: anytype,
        cfg: Qwen4VisionConfig,
        max_patches: u32,
    ) !Qwen4Vision {
        const k = try Qwen4VisionKernels.load(allocator, io, device, hsaco_dir);
        var arena = try arena_mod.VramArena.init(device, dev_idx, weightBytes(cfg) + actBytes(cfg, max_patches), mem_kind);
        errdefer arena.deinit(device);

        const patch_w = try uploadF16FromPack(pf, &arena, allocator, device, "vis.patch_w");
        const patch_b = try uploadF16FromPack(pf, &arena, allocator, device, "vis.patch_b");
        const pos_embed = try uploadF16FromPack(pf, &arena, allocator, device, "vis.pos_embed");
        const merger_ln_w = try uploadF16FromPack(pf, &arena, allocator, device, "vis.merger.ln_w");
        const merger_ln_b = try uploadF16FromPack(pf, &arena, allocator, device, "vis.merger.ln_b");
        const merger_fc1_w = try uploadF16FromPack(pf, &arena, allocator, device, "vis.merger.fc1_w");
        const merger_fc1_b = try uploadF16FromPack(pf, &arena, allocator, device, "vis.merger.fc1_b");
        const merger_fc2_w = try uploadF16FromPack(pf, &arena, allocator, device, "vis.merger.fc2_w");
        const merger_fc2_b = try uploadF16FromPack(pf, &arena, allocator, device, "vis.merger.fc2_b");

        const st = try allocState(allocator, device, dev_idx, mem_kind, q, sig, k, cfg, max_patches, &arena);
        errdefer allocator.free(st.blocks);

        var buf: [64]u8 = undefined;
        for (st.blocks, 0..) |*blk, i| {
            blk.* = .{
                .ln1_w = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.ln1_w", .{i})),
                .ln1_b = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.ln1_b", .{i})),
                .qkv_w = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.qkv_w", .{i})),
                .qkv_b = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.qkv_b", .{i})),
                .proj_w = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.proj_w", .{i})),
                .proj_b = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.proj_b", .{i})),
                .ln2_w = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.ln2_w", .{i})),
                .ln2_b = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.ln2_b", .{i})),
                .fc1_w = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.fc1_w", .{i})),
                .fc1_b = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.fc1_b", .{i})),
                .fc2_w = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.fc2_w", .{i})),
                .fc2_b = try uploadF16FromPack(pf, &arena, allocator, device, try std.fmt.bufPrint(&buf, "vis.blk.{d}.fc2_b", .{i})),
            };
        }

        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .mem_kind = mem_kind,
            .q = q,
            .sig = sig,
            .cfg = cfg,
            .k = k,
            .max_patches = max_patches,
            .arena = arena,
            .patch_w = patch_w,
            .patch_b = patch_b,
            .pos_embed = pos_embed,
            .blocks = st.blocks,
            .merger_ln_w = merger_ln_w,
            .merger_ln_b = merger_ln_b,
            .merger_fc1_w = merger_fc1_w,
            .merger_fc1_b = merger_fc1_b,
            .merger_fc2_w = merger_fc2_w,
            .merger_fc2_b = merger_fc2_b,
            .px = st.px,
            .h = st.h,
            .norm = st.norm,
            .qkv = st.qkv,
            .attn_out = st.attn_out,
            .mlp = st.mlp,
            .out_emb = st.out_emb,
            .out_slice = st.out_slice,
        };
    }

    fn uploadSynthF16(arena: *arena_mod.VramArena, allocator: std.mem.Allocator, device: hal.DeviceHAL, count: usize, seed: usize, amp: f64, ones: bool) !u64 {
        const tmp = try allocator.alloc(u16, count);
        defer allocator.free(tmp);
        for (tmp, 0..) |*dst, i| {
            const v = if (ones)
                1.0 + @sin(@as(f64, @floatFromInt((seed + i) % 4099)) * 0.019) * amp
            else
                @sin(@as(f64, @floatFromInt((seed + i * 7) % 8191)) * 0.017) * amp;
            dst.* = util.common.f64ToF16Bits(v);
        }
        return (try arena.allocUpload(device, std.mem.sliceAsBytes(tmp), 128)).va;
    }

    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        cfg: Qwen4VisionConfig,
        max_patches: u32,
    ) !Qwen4Vision {
        const k = try Qwen4VisionKernels.load(allocator, io, device, hsaco_dir);
        var arena = try arena_mod.VramArena.init(device, dev_idx, weightBytes(cfg) + actBytes(cfg, max_patches), mem_kind);
        errdefer arena.deinit(device);

        const d: usize = cfg.hidden_size;
        const pk: usize = cfg.patchK();
        const m_in: usize = cfg.mergerInDim();
        const mlp_d: usize = cfg.intermediate_size;
        const od: usize = cfg.out_hidden_size;

        const patch_w = try uploadSynthF16(&arena, allocator, device, d * pk, 11, 0.03, false);
        const patch_b = try uploadSynthF16(&arena, allocator, device, d, 29, 0.02, false);
        const pos_embed = try uploadSynthF16(&arena, allocator, device, cfg.num_position_embeddings * d, 47, 0.04, false);
        const merger_ln_w = try uploadSynthF16(&arena, allocator, device, d, 61, 0.05, true);
        const merger_ln_b = try uploadSynthF16(&arena, allocator, device, d, 73, 0.01, false);
        const merger_fc1_w = try uploadSynthF16(&arena, allocator, device, m_in * m_in, 89, 0.02, false);
        const merger_fc1_b = try uploadSynthF16(&arena, allocator, device, m_in, 101, 0.01, false);
        const merger_fc2_w = try uploadSynthF16(&arena, allocator, device, od * m_in, 113, 0.02, false);
        const merger_fc2_b = try uploadSynthF16(&arena, allocator, device, od, 127, 0.01, false);

        const st = try allocState(allocator, device, dev_idx, mem_kind, q, sig, k, cfg, max_patches, &arena);
        errdefer allocator.free(st.blocks);

        for (st.blocks, 0..) |*blk, i| {
            const s = (i + 1) * 1000;
            blk.* = .{
                .ln1_w = try uploadSynthF16(&arena, allocator, device, d, s + 1, 0.05, true),
                .ln1_b = try uploadSynthF16(&arena, allocator, device, d, s + 2, 0.01, false),
                .qkv_w = try uploadSynthF16(&arena, allocator, device, 3 * d * d, s + 3, 0.025, false),
                .qkv_b = try uploadSynthF16(&arena, allocator, device, 3 * d, s + 4, 0.01, false),
                .proj_w = try uploadSynthF16(&arena, allocator, device, d * d, s + 5, 0.025, false),
                .proj_b = try uploadSynthF16(&arena, allocator, device, d, s + 6, 0.01, false),
                .ln2_w = try uploadSynthF16(&arena, allocator, device, d, s + 7, 0.05, true),
                .ln2_b = try uploadSynthF16(&arena, allocator, device, d, s + 8, 0.01, false),
                .fc1_w = try uploadSynthF16(&arena, allocator, device, mlp_d * d, s + 9, 0.025, false),
                .fc1_b = try uploadSynthF16(&arena, allocator, device, mlp_d, s + 10, 0.01, false),
                .fc2_w = try uploadSynthF16(&arena, allocator, device, d * mlp_d, s + 11, 0.025, false),
                .fc2_b = try uploadSynthF16(&arena, allocator, device, d, s + 12, 0.01, false),
            };
        }

        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .mem_kind = mem_kind,
            .q = q,
            .sig = sig,
            .cfg = cfg,
            .k = k,
            .max_patches = max_patches,
            .arena = arena,
            .patch_w = patch_w,
            .patch_b = patch_b,
            .pos_embed = pos_embed,
            .blocks = st.blocks,
            .merger_ln_w = merger_ln_w,
            .merger_ln_b = merger_ln_b,
            .merger_fc1_w = merger_fc1_w,
            .merger_fc1_b = merger_fc1_b,
            .merger_fc2_w = merger_fc2_w,
            .merger_fc2_b = merger_fc2_b,
            .px = st.px,
            .h = st.h,
            .norm = st.norm,
            .qkv = st.qkv,
            .attn_out = st.attn_out,
            .mlp = st.mlp,
            .out_emb = st.out_emb,
            .out_slice = st.out_slice,
        };
    }

    pub fn deinit(self: *Qwen4Vision) void {
        if (self.raw_buf) |b| self.device.freeMem(b);
        if (self.mid_buf) |b| self.device.freeMem(b);
        self.allocator.free(self.blocks);
        self.arena.deinit(self.device);
    }

    fn ensureBuf(self: *Qwen4Vision, buf_opt: *?hal.GpuBuf, need_bytes: usize) !u64 {
        const bytes = @max(need_bytes, 64);
        if (buf_opt.*) |b| {
            if (b.size >= bytes) return b.va;
            self.device.freeMem(b);
            buf_opt.* = null;
        }
        const nb = try self.device.allocMem(self.dev_idx, bytes, self.mem_kind);
        buf_opt.* = nb;
        return nb.va;
    }

    fn sync(self: *const Qwen4Vision) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 30_000_000_000);
    }

    fn submitGemm(
        self: *const Qwen4Vision,
        x_va: u64,
        w_va: u64,
        bias_va: u64,
        out_va: u64,
        resid_va: u64,
        m: u32,
        n: u32,
        k: u32,
        epi: u32,
    ) !void {
        const args = abi.Hix2Qwen4VitGemmArgs{
            .x_va = x_va,
            .w_va = w_va,
            .bias_va = bias_va,
            .out_va = out_va,
            .resid_va = resid_va,
            .m_rows = m,
            .n_cols = n,
            .k_cols = k,
            .epi = epi,
            .ldx = k,
            .ldo = n,
        };
        const ntm = (m + 63) / 64;
        const ntn = (n + 127) / 128;
        try self.device.submitKernelEx(self.q, self.k.vit_gemm, .{ ntm * ntn, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, pipe);
    }

    fn submitLayerNorm(self: *const Qwen4Vision, x_va: u64, w_va: u64, b_va: u64, out_va: u64, rows: u32, width: u32) !void {
        const args = abi.Hix2Lfm3LayerNormArgs{
            .x_va = x_va,
            .w_va = w_va,
            .b_va = b_va,
            .out_va = out_va,
            .width = width,
            .eps = self.cfg.layer_norm_eps,
        };
        try self.device.submitKernelEx(self.q, self.k.layernorm, .{ rows, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, pipe);
    }

    /// Stage RGB or NV12 image into `self.px` in merge-block patch order (`[grid_h * grid_w, 1536]`).
    pub fn stageImage(self: *Qwen4Vision, src: Source, width: u32, height: u32, grid: image_prep.Size) !void {
        const grid_h = grid.h / self.cfg.patch_size;
        const grid_w = grid.w / self.cfg.patch_size;
        const n_patches = grid_h * grid_w;
        if (n_patches > self.max_patches) return error.TooManyVisionPatches;

        const raw_bytes = @as(usize, width) * height * 3;
        const mid_bytes = @as(usize, grid.w) * height * 3;
        const raw_va = try self.ensureBuf(&self.raw_buf, raw_bytes);
        const mid_va = try self.ensureBuf(&self.mid_buf, mid_bytes);

        switch (src) {
            .rgb_u8 => |rgb| {
                if (rgb.len != raw_bytes) return error.LengthMismatch;
                try self.device.copyH2D(self.raw_buf.?, 0, rgb);
            },
            .nv12_va => |nv| {
                const args = abi.Hix2Lfm3Nv12ToRgbArgs{
                    .y_va = nv.y,
                    .uv_va = nv.uv,
                    .rgb_va = raw_va,
                    .width = width,
                    .height = height,
                    .y_pitch = nv.y_pitch,
                    .uv_pitch = nv.uv_pitch,
                    .is_gray = if (nv.is_gray) 1 else 0,
                    .pad = 0,
                };
                try self.device.submitKernelEx(self.q, self.k.nv12, .{ (width * height + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, pipe);
            },
        }

        const rh = abi.Hix2Lfm3ResizeArgs{
            .src_va = raw_va,
            .dst_va = mid_va,
            .in_w = width,
            .in_h = height,
            .out_w = grid.w,
            .out_h = height,
            .t_mode = 0,
            .pad = 0,
        };
        try self.device.submitKernelEx(self.q, self.k.resize_h, .{ (grid.w * height + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rh), null, pipe);

        const rv = abi.Hix2Lfm3ResizeArgs{
            .src_va = mid_va,
            .dst_va = self.px,
            .in_w = grid.w,
            .in_h = height,
            .out_w = grid.w,
            .out_h = grid.h,
            .t_mode = 0,
            .pad = 0,
        };
        try self.device.submitKernelEx(self.q, self.k.resize_v, .{ (grid.w * grid.h + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rv), null, pipe);
    }

    /// Run ViT + merger asynchronously on pre-staged `px_va` (defaults to `self.px`), returning device VA `self.out_emb`.
    pub fn encodePatchesAsync(
        self: *const Qwen4Vision,
        px_va_opt: ?u64,
        grid_h: u32,
        grid_w: u32,
        obs: Observer,
    ) !u64 {
        const n_patches = grid_h * grid_w;
        if (n_patches == 0 or n_patches > self.max_patches) return error.TooManyVisionPatches;
        const merge = self.cfg.spatial_merge_size;
        const unit = merge * merge;
        if ((grid_h % merge) != 0 or (grid_w % merge) != 0 or (n_patches % unit) != 0) {
            return error.InvalidVisionGrid;
        }
        const n_merged = n_patches / unit;
        const H = self.cfg.hidden_size;
        const px_va = px_va_opt orelse self.px;

        // 1. patch_embed.proj (GEMM without bias, then fused patch bias + align_corners bilinear pos_embed add)
        try self.submitGemm(px_va, self.patch_w, 0, self.h, 0, n_patches, H, self.cfg.patchK(), abi.HIX2_QWEN4_VIT_EPI_F16);
        const pos_args = abi.Hix2Qwen4VitPosAddArgs{
            .h_io_va = self.h,
            .pos_embed_va = self.pos_embed,
            .bias_va = self.patch_b,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .grid_side = self.cfg.gridSide(),
            .hidden_size = H,
            .merge_size = merge,
            .frames = 1,
        };
        try self.device.submitKernelEx(self.q, self.k.vit_pos_add, .{ n_patches, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pos_args), null, pipe);
        if (obs.after_patch_embed) |cb| {
            try self.sync();
            try cb(obs.ctx, self.h, n_patches);
        }

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(self.cfg.head_dim)));
        for (self.blocks, 0..) |blk, li| {
            try self.submitLayerNorm(self.h, blk.ln1_w, blk.ln1_b, self.norm, n_patches, H);
            try self.submitGemm(self.norm, blk.qkv_w, blk.qkv_b, self.qkv, 0, n_patches, 3 * H, H, abi.HIX2_QWEN4_VIT_EPI_F16_BIAS);
            const rope_args = abi.Hix2Qwen4VitQkvRopeArgs{
                .qkv_io_va = self.qkv,
                .grid_h = grid_h,
                .grid_w = grid_w,
                .tokens_per_frame = n_patches,
                .num_heads = self.cfg.num_heads,
                .head_dim = self.cfg.head_dim,
                .frames = 1,
                .rope_theta = self.cfg.rope_theta,
                .pad = 0,
            };
            try self.device.submitKernelEx(self.q, self.k.vit_qkv_rope, .{ n_patches, self.cfg.num_heads * 2, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&rope_args), null, pipe);
            const attn_args = abi.Hix2Qwen4VitAttnArgs{
                .qkv_va = self.qkv,
                .out_va = self.attn_out,
                .cu_seqlens_va = 0,
                .total_tokens = n_patches,
                .num_segs = 1,
                .num_heads = self.cfg.num_heads,
                .head_dim = self.cfg.head_dim,
                .scale = scale,
                .pad = 0,
            };
            try self.device.submitKernelEx(self.q, self.k.vit_attn, .{ (n_patches + 63) / 64, self.cfg.num_heads, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&attn_args), null, pipe);
            try self.submitGemm(self.attn_out, blk.proj_w, blk.proj_b, self.h, self.h, n_patches, H, H, abi.HIX2_QWEN4_VIT_EPI_F16_BIAS_RESID);

            try self.submitLayerNorm(self.h, blk.ln2_w, blk.ln2_b, self.norm, n_patches, H);
            try self.submitGemm(self.norm, blk.fc1_w, blk.fc1_b, self.mlp, 0, n_patches, self.cfg.intermediate_size, H, abi.HIX2_QWEN4_VIT_EPI_F16_GELU_TANH);
            try self.submitGemm(self.mlp, blk.fc2_w, blk.fc2_b, self.h, self.h, n_patches, H, self.cfg.intermediate_size, abi.HIX2_QWEN4_VIT_EPI_F16_BIAS_RESID);

            if (li == 0) {
                if (obs.after_block0) |cb| {
                    try self.sync();
                    try cb(obs.ctx, self.h, n_patches);
                }
            }
        }
        if (obs.after_blocks) |cb| {
            try self.sync();
            try cb(obs.ctx, self.h, n_patches);
        }

        // Pre-shuffle LayerNorm -> [n_merged, 4*H] -> exact GELU FC1 -> FC2 [n_merged, out_hidden_size]
        const m_in = self.cfg.mergerInDim();
        try self.submitLayerNorm(self.h, self.merger_ln_w, self.merger_ln_b, self.norm, n_patches, H);
        try self.submitGemm(self.norm, self.merger_fc1_w, self.merger_fc1_b, self.mlp, 0, n_merged, m_in, m_in, abi.HIX2_QWEN4_VIT_EPI_F16_GELU_EXACT);
        try self.submitGemm(self.mlp, self.merger_fc2_w, self.merger_fc2_b, self.out_emb, 0, n_merged, self.cfg.out_hidden_size, m_in, abi.HIX2_QWEN4_VIT_EPI_F16_BIAS);
        if (obs.after_merger) |cb| {
            try self.sync();
            try cb(obs.ctx, self.out_emb, n_merged);
        }
        return self.out_emb;
    }

    pub fn encodeImageAsync(self: *Qwen4Vision, src: Source, width: u32, height: u32, grid: image_prep.Size) !u64 {
        try self.stageImage(src, width, height, grid);
        return self.encodePatchesAsync(null, grid.h / self.cfg.patch_size, grid.w / self.cfg.patch_size, .{});
    }

    pub fn encodeImage(self: *Qwen4Vision, src: Source, width: u32, height: u32, grid: image_prep.Size) !u64 {
        const va = try self.encodeImageAsync(src, width, height, grid);
        try self.sync();
        return va;
    }
};

pub const ImageGrid = struct {
    grid_h_merged: u32,
    grid_w_merged: u32,
};

pub const MropePlan = struct {
    allocator: std.mem.Allocator,
    /// Flat `(t, h, w)` triples: length = `seq_len * 3`.
    pos_triples: []u32,
    rope_delta: i32,

    pub fn deinit(self: *MropePlan) void {
        self.allocator.free(self.pos_triples);
    }
};

/// Build interleaved M-RoPE `(t, h, w)` triples matching HF `Qwen3_5Model.get_rope_index`.
pub fn buildMropePositions(
    allocator: std.mem.Allocator,
    token_ids: []const u32,
    image_token_id: u32,
    grids: []const ImageGrid,
) !MropePlan {
    const pos = try allocator.alloc(u32, token_ids.len * 3);
    errdefer allocator.free(pos);

    var cur_pos: u32 = 0;
    var img_idx: usize = 0;
    var i: usize = 0;
    while (i < token_ids.len) {
        if (token_ids[i] != image_token_id) {
            pos[i * 3 + 0] = cur_pos;
            pos[i * 3 + 1] = cur_pos;
            pos[i * 3 + 2] = cur_pos;
            cur_pos += 1;
            i += 1;
            continue;
        }
        if (img_idx >= grids.len) return error.InvalidVisionGrid;
        const g = grids[img_idx];
        img_idx += 1;
        const n_tok: usize = @as(usize, g.grid_h_merged) * g.grid_w_merged;
        if (i + n_tok > token_ids.len) return error.InvalidVisionGrid;
        for (0..n_tok) |k| {
            if (token_ids[i + k] != image_token_id) return error.InvalidVisionGrid;
            const r: u32 = @intCast(k / g.grid_w_merged);
            const c: u32 = @intCast(k % g.grid_w_merged);
            pos[(i + k) * 3 + 0] = cur_pos;
            pos[(i + k) * 3 + 1] = cur_pos + r;
            pos[(i + k) * 3 + 2] = cur_pos + c;
        }
        cur_pos += @max(g.grid_h_merged, g.grid_w_merged);
        i += n_tok;
    }
    if (img_idx != grids.len) return error.InvalidVisionGrid;

    const delta: i32 = @as(i32, @intCast(cur_pos)) - @as(i32, @intCast(token_ids.len));
    return .{
        .allocator = allocator,
        .pos_triples = pos,
        .rope_delta = delta,
    };
}

test "buildMropePositions matches text-only and single/multi-image HF Qwen3_5 semantics" {
    const alloc = std.testing.allocator;
    const img_tok: u32 = 248_056;

    // Text-only -> identity positions, rope_delta = 0
    var p_txt = try buildMropePositions(alloc, &.{ 10, 20, 30, 40 }, img_tok, &.{});
    defer p_txt.deinit();
    try std.testing.expectEqual(@as(i32, 0), p_txt.rope_delta);
    try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3 }, p_txt.pos_triples);

    // Single 2x3 image surrounded by text -> rope_delta = (1 + 3 + 1) - 8 = -3
    const ids1 = [_]u32{ 10, img_tok, img_tok, img_tok, img_tok, img_tok, img_tok, 99 };
    var p_img1 = try buildMropePositions(alloc, &ids1, img_tok, &.{.{ .grid_h_merged = 2, .grid_w_merged = 3 }});
    defer p_img1.deinit();
    try std.testing.expectEqual(@as(i32, -3), p_img1.rope_delta);
    try std.testing.expectEqualSlices(u32, &.{
        0, 0, 0,
        1, 1, 1,
        1, 1, 2,
        1, 1, 3,
        1, 2, 1,
        1, 2, 2,
        1, 2, 3,
        4, 4, 4,
    }, p_img1.pos_triples);

    // Multi-image interleaved with text
    const ids2 = [_]u32{ img_tok, img_tok, img_tok, img_tok, 5, img_tok, img_tok, 6 };
    var p_img2 = try buildMropePositions(alloc, &ids2, img_tok, &.{
        .{ .grid_h_merged = 2, .grid_w_merged = 2 },
        .{ .grid_h_merged = 1, .grid_w_merged = 2 },
    });
    defer p_img2.deinit();
    try std.testing.expectEqual(@as(i32, (2 + 1 + 2 + 1) - 8), p_img2.rope_delta);
    try std.testing.expectEqual(@as(u32, 5), p_img2.pos_triples[7 * 3]);
}
