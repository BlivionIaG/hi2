const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const vcn = @import("../../hal/vcn.zig");
const vcn_pool = @import("../vcn_vision_pool.zig");
const ArenaMod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const mm = @import("../../server/multimodal_decode.zig");

comptime {
    if (@sizeOf(abi.Hix2VitGatherArgs) != 32) @compileError("Hix2VitGatherArgs size mismatch");
    if (@sizeOf(abi.Hix2VitGemmArgs) != 80) @compileError("Hix2VitGemmArgs size mismatch");
    if (@sizeOf(abi.Hix2VitEmbedArgs) != 80) @compileError("Hix2VitEmbedArgs size mismatch");
    if (@sizeOf(abi.Hix2VitLayerNormArgs) != 48) @compileError("Hix2VitLayerNormArgs size mismatch");
    if (@sizeOf(abi.Hix2VitRopeTablesArgs) != 32) @compileError("Hix2VitRopeTablesArgs size mismatch");
    if (@sizeOf(abi.Hix2VitRopeQkArgs) != 24) @compileError("Hix2VitRopeQkArgs size mismatch");
    if (@sizeOf(abi.Hix2VitAttnArgs) != 48) @compileError("Hix2VitAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2VitPoolArgs) != 40) @compileError("Hix2VitPoolArgs size mismatch");
    if (@sizeOf(abi.Hix2VitInjectArgs) != 40) @compileError("Hix2VitInjectArgs size mismatch");
    if (@sizeOf(abi.Hix2VitRgbToCellsArgs) != 40) @compileError("Hix2VitRgbToCellsArgs size mismatch");
    if (@sizeOf(abi.Hix2VitNv12ToCellsArgs) != 64) @compileError("Hix2VitNv12ToCellsArgs size mismatch");
}

pub const VisionKernels = struct {
    gather_patches: hal.KernelDesc,
    gemm: hal.KernelDesc,
    embed: hal.KernelDesc,
    layernorm: hal.KernelDesc,
    rope_tables: hal.KernelDesc,
    rope_qk: hal.KernelDesc,
    pool: hal.KernelDesc,
    attention: hal.KernelDesc,
    inject_embeds: hal.KernelDesc,
    rgb_to_cells: ?hal.KernelDesc = null,
    nv12_to_cells: ?hal.KernelDesc = null,
};

pub fn loadVisionKernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
) !VisionKernels {
    const vit_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "inkling2_vit.hsaco");
    return .{
        .gather_patches = try device.getKernel(vit_mod, "hix2_vit_gather_patches"),
        .gemm = try device.getKernel(vit_mod, "hix2_vit_gemm"),
        .embed = try device.getKernel(vit_mod, "hix2_vit_embed"),
        .layernorm = try device.getKernel(vit_mod, "hix2_vit_layernorm"),
        .rope_tables = try device.getKernel(vit_mod, "hix2_vit_rope_tables"),
        .rope_qk = try device.getKernel(vit_mod, "hix2_vit_rope_qk"),
        .pool = try device.getKernel(vit_mod, "hix2_vit_pool"),
        .attention = try device.getKernel(vit_mod, "hix2_vit_attention"),
        .inject_embeds = try device.getKernel(vit_mod, "hix2_vit_inject_embeds"),
        .rgb_to_cells = try device.getKernel(vit_mod, "hix2_vit_rgb_to_cells"),
        .nv12_to_cells = try device.getKernel(vit_mod, "hix2_vit_nv12_to_cells"),
    };
}

pub const VisionConfig = struct {
    dim: u32 = abi.HIX2_VIT_WIDTH,
    mlp_dim: u32 = abi.HIX2_VIT_MLP_DIM,
    proj_dim: u32 = abi.HIX2_VIT_PROJ_DIM,
    out_dim: u32 = 2304,
    num_layers: u32 = abi.HIX2_VIT_LAYERS,
    pos_grid: u32 = abi.HIX2_VIT_POS_GRID,
    eps: f32 = 1.0e-6,
    pixel_norm: u32 = abi.HIX2_VIT_PIXEL_CLIP_BF16,
};

pub const VisionPlan = struct {
    allocator: std.mem.Allocator,
    meta: [][4]i32,
    blk_prefix: []i32,
    num_tokens: u32,
    num_patches: u32,
    num_cells: u32,

    pub fn build(allocator: std.mem.Allocator, grids: []const [2]u32) !VisionPlan {
        const meta = try allocator.alloc([4]i32, grids.len);
        errdefer allocator.free(meta);
        const blk = try allocator.alloc(i32, grids.len + 1);
        errdefer allocator.free(blk);
        blk[0] = 0;

        var tok: u32 = 0;
        var patch: u32 = 0;
        for (grids, 0..) |g, i| {
            const rows = g[0];
            const cols = g[1];
            if (rows == 0 or cols == 0) return error.InvalidVisionGrid;
            meta[i] = .{ @intCast(rows), @intCast(cols), @intCast(tok), @intCast(patch) };
            const n_tok = 4 * rows * cols + 1;
            blk[i + 1] = blk[i] + @as(i32, @intCast((n_tok + 63) / 64));
            tok += n_tok;
            patch += 4 * rows * cols;
        }
        return .{
            .allocator = allocator,
            .meta = meta,
            .blk_prefix = blk,
            .num_tokens = tok,
            .num_patches = patch,
            .num_cells = patch / 4,
        };
    }

    pub fn deinit(self: *VisionPlan) void {
        self.allocator.free(self.meta);
        self.allocator.free(self.blk_prefix);
    }
};

const VitLayerHost = struct {
    ln1_w: []f32,
    ln1_b: []f32,
    qkv_w: []u16,
    qkv_b: []f32,
    o_w: []u16,
    o_b: []f32,
    ls1_gamma: []f32,
    ln2_w: []f32,
    ln2_b: []f32,
    fc_w: []u16,
    fc_b: []f32,
    proj_w: []u16,
    proj_b: []f32,
    ls2_gamma: []f32,
};

const VitLayerDevice = struct {
    ln1_w: u64,
    ln1_b: u64,
    qkv_w: u64,
    qkv_b: u64,
    o_w: u64,
    o_b: u64,
    ls1_gamma: u64,
    ln2_w: u64,
    ln2_b: u64,
    fc_w: u64,
    fc_b: u64,
    proj_w: u64,
    proj_b: u64,
    ls2_gamma: u64,
};

pub const VisionModel = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    cfg: VisionConfig,
    arena: ArenaMod.VramArena,
    layers_host: []VitLayerHost,
    layers_dev: []VitLayerDevice,

    patch_w_host: []u16,
    pos_emb_host: []f32,
    cls_host: []f32,
    ln_pre_w_host: []f32,
    ln_pre_b_host: []f32,
    proj_in_w_host: []u16,
    proj_out_w_host: []u16,
    inv_freq_host: [16]f32,

    patch_w_va: u64,
    pos_emb_va: u64,
    cls_va: u64,
    ln_pre_w_va: u64,
    ln_pre_b_va: u64,
    proj_in_w_va: u64,
    proj_out_w_va: u64,
    inv_freq_va: u64,

    // Scratch workspace resized for max_tokens
    max_cells: u32,
    max_images: u32,
    max_tokens: u32,
    cells_va: u64,
    patches_va: u64,
    emb_va: u64,
    h_va: u64,
    cs_va: u64,
    a_va: u64,
    qkv_va: u64,
    pooled_va: u64,
    z_va: u64,
    out_va: u64,
    meta_va: u64,
    blk_va: u64,

    pub fn initSynthetic(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        vcfg: VisionConfig,
        max_cells: u32,
        max_images: u32,
    ) !VisionModel {
        const d: usize = vcfg.dim;
        const m: usize = vcfg.mlp_dim;
        const pr: usize = vcfg.proj_dim;
        const od: usize = vcfg.out_dim;
        const g: usize = vcfg.pos_grid;
        const max_patches: usize = 4 * @as(usize, max_cells);
        const max_tok: usize = max_patches + max_images;

        const w_bytes: usize = d * abi.HIX2_VIT_PATCH_K_PAD * 2 +
            g * g * d * 4 + d * 4 * 3 +
            vcfg.num_layers * (3 * d * d * 2 + d * d * 2 + m * d * 2 * 2 + (7 * d + 3 * d + m) * 4) +
            pr * (4 * d) * 2 + od * pr * 2 + 128 * 1024;
        const act_bytes: usize =
            @as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2 +
            max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2 +
            max_patches * d * 4 +
            max_tok * d * 4 +
            max_tok * 32 * 2 * 4 +
            max_tok * d * 2 +
            max_tok * @max(m, 3 * d) * 2 +
            max_patches * d * 2 +
            @as(usize, max_cells) * pr * 2 +
            @as(usize, max_cells) * od * 2 +
            16 * 1024 * 1024;

        var arena = try ArenaMod.VramArena.init(device, 0, w_bytes + act_bytes, mem_kind);
        errdefer arena.deinit(device);

        const patch_w_host = try allocator.alloc(u16, d * abi.HIX2_VIT_PATCH_K_PAD);
        errdefer allocator.free(patch_w_host);
        @memset(patch_w_host, 0);
        for (0..d) |r| {
            for (0..abi.HIX2_VIT_PATCH_K) |k| {
                const v = @sin(@as(f64, @floatFromInt(r * 13 + k * 7)) * 0.017) * 0.03;
                patch_w_host[r * abi.HIX2_VIT_PATCH_K_PAD + k] = util.common.f64ToF16Bits(v);
            }
        }
        const pos_emb_host = try allocator.alloc(f32, g * g * d);
        errdefer allocator.free(pos_emb_host);
        for (pos_emb_host, 0..) |*dst, idx| dst.* = @floatCast(@cos(@as(f64, @floatFromInt(idx)) * 0.011) * 0.05);

        const cls_host = try allocator.alloc(f32, d);
        errdefer allocator.free(cls_host);
        const ln_pre_w_host = try allocator.alloc(f32, d);
        errdefer allocator.free(ln_pre_w_host);
        const ln_pre_b_host = try allocator.alloc(f32, d);
        errdefer allocator.free(ln_pre_b_host);
        for (0..d) |i| {
            cls_host[i] = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.13) * 0.05);
            ln_pre_w_host[i] = 1.0 + @as(f32, @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.07) * 0.04));
            ln_pre_b_host[i] = @floatCast(@cos(@as(f64, @floatFromInt(i)) * 0.09) * 0.01);
        }

        const proj_in_w_host = try allocator.alloc(u16, pr * (4 * d));
        errdefer allocator.free(proj_in_w_host);
        for (proj_in_w_host, 0..) |*dst, i| dst.* = util.common.f64ToF16Bits(@sin(@as(f64, @floatFromInt(i % 4099)) * 0.013) * 0.025);

        const proj_out_w_host = try allocator.alloc(u16, od * pr);
        errdefer allocator.free(proj_out_w_host);
        for (proj_out_w_host, 0..) |*dst, i| dst.* = util.common.f64ToF16Bits(@cos(@as(f64, @floatFromInt(i % 4099)) * 0.017) * 0.025);

        var inv_freq_host: [16]f32 = undefined;
        for (0..16) |q| {
            inv_freq_host[q] = @floatCast(std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(q)) / 16.0));
        }

        const patch_w_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(patch_w_host), 128);
        const pos_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(pos_emb_host), 128);
        const cls_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(cls_host), 128);
        const lnp_w_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(ln_pre_w_host), 128);
        const lnp_b_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(ln_pre_b_host), 128);
        const pin_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(proj_in_w_host), 128);
        const pout_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(proj_out_w_host), 128);
        const inv_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(&inv_freq_host), 128);

        const layers_host = try allocator.alloc(VitLayerHost, vcfg.num_layers);
        errdefer allocator.free(layers_host);
        const layers_dev = try allocator.alloc(VitLayerDevice, vcfg.num_layers);
        errdefer allocator.free(layers_dev);

        for (0..vcfg.num_layers) |l| {
            const mix = @as(f64, @floatFromInt(l + 1)) * 0.031;
            const lh = VitLayerHost{
                .ln1_w = try allocator.alloc(f32, d),
                .ln1_b = try allocator.alloc(f32, d),
                .qkv_w = try allocator.alloc(u16, 3 * d * d),
                .qkv_b = try allocator.alloc(f32, 3 * d),
                .o_w = try allocator.alloc(u16, d * d),
                .o_b = try allocator.alloc(f32, d),
                .ls1_gamma = try allocator.alloc(f32, d),
                .ln2_w = try allocator.alloc(f32, d),
                .ln2_b = try allocator.alloc(f32, d),
                .fc_w = try allocator.alloc(u16, m * d),
                .fc_b = try allocator.alloc(f32, m),
                .proj_w = try allocator.alloc(u16, d * m),
                .proj_b = try allocator.alloc(f32, d),
                .ls2_gamma = try allocator.alloc(f32, d),
            };
            for (0..d) |i| {
                const fi: f64 = @floatFromInt(i);
                lh.ln1_w[i] = 1.0 + @as(f32, @floatCast(@sin(fi * 0.03 + mix) * 0.03));
                lh.ln1_b[i] = @floatCast(@cos(fi * 0.05 + mix) * 0.01);
                lh.o_b[i] = @floatCast(@sin(fi * 0.07 + mix) * 0.01);
                lh.ls1_gamma[i] = 0.2;
                lh.ln2_w[i] = 1.0 + @as(f32, @floatCast(@cos(fi * 0.04 + mix) * 0.03));
                lh.ln2_b[i] = @floatCast(@sin(fi * 0.06 + mix) * 0.01);
                lh.proj_b[i] = @floatCast(@cos(fi * 0.08 + mix) * 0.01);
                lh.ls2_gamma[i] = 0.2;
            }
            for (lh.qkv_b, 0..) |*dst, i| dst.* = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.02 + mix) * 0.01);
            for (lh.fc_b, 0..) |*dst, i| dst.* = @floatCast(@cos(@as(f64, @floatFromInt(i)) * 0.02 + mix) * 0.01);
            for (lh.qkv_w, 0..) |*dst, i| dst.* = util.common.f64ToF16Bits(@sin(@as(f64, @floatFromInt(i % 2049)) * 0.019 + mix) * 0.03);
            for (lh.o_w, 0..) |*dst, i| dst.* = util.common.f64ToF16Bits(@cos(@as(f64, @floatFromInt(i % 2049)) * 0.023 + mix) * 0.03);
            for (lh.fc_w, 0..) |*dst, i| dst.* = util.common.f64ToF16Bits(@sin(@as(f64, @floatFromInt(i % 3071)) * 0.017 + mix) * 0.025);
            for (lh.proj_w, 0..) |*dst, i| dst.* = util.common.f64ToF16Bits(@cos(@as(f64, @floatFromInt(i % 3071)) * 0.021 + mix) * 0.025);

            layers_host[l] = lh;
            layers_dev[l] = .{
                .ln1_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ln1_w), 128)).va,
                .ln1_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ln1_b), 128)).va,
                .qkv_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.qkv_w), 128)).va,
                .qkv_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.qkv_b), 128)).va,
                .o_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.o_w), 128)).va,
                .o_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.o_b), 128)).va,
                .ls1_gamma = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ls1_gamma), 128)).va,
                .ln2_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ln2_w), 128)).va,
                .ln2_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ln2_b), 128)).va,
                .fc_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.fc_w), 128)).va,
                .fc_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.fc_b), 128)).va,
                .proj_w = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.proj_w), 128)).va,
                .proj_b = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.proj_b), 128)).va,
                .ls2_gamma = (try arena.allocUpload(device, std.mem.sliceAsBytes(lh.ls2_gamma), 128)).va,
            };
        }

        const cells_sl = try arena.alloc(@as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2, 128);
        const patches_sl = try arena.alloc(max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2, 128);
        const emb_sl = try arena.alloc(max_patches * d * 4, 128);
        const h_sl = try arena.alloc(max_tok * d * 4, 128);
        const cs_sl = try arena.alloc(max_tok * 32 * 2 * 4, 128);
        const a_sl = try arena.alloc(max_tok * d * 2, 128);
        const qkv_sl = try arena.alloc(max_tok * @max(m, 3 * d) * 2, 128);
        const pooled_sl = try arena.alloc(max_patches * d * 2, 128);
        const z_sl = try arena.alloc(@as(usize, max_cells) * pr * 2, 128);
        const out_sl = try arena.alloc(@as(usize, max_cells) * od * 2, 128);
        const meta_sl = try arena.alloc(@as(usize, max_images) * 4 * 4, 128);
        const blk_sl = try arena.alloc((@as(usize, max_images) + 1) * 4, 128);

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = vcfg,
            .arena = arena,
            .layers_host = layers_host,
            .layers_dev = layers_dev,
            .patch_w_host = patch_w_host,
            .pos_emb_host = pos_emb_host,
            .cls_host = cls_host,
            .ln_pre_w_host = ln_pre_w_host,
            .ln_pre_b_host = ln_pre_b_host,
            .proj_in_w_host = proj_in_w_host,
            .proj_out_w_host = proj_out_w_host,
            .inv_freq_host = inv_freq_host,
            .patch_w_va = patch_w_sl.va,
            .pos_emb_va = pos_sl.va,
            .cls_va = cls_sl.va,
            .ln_pre_w_va = lnp_w_sl.va,
            .ln_pre_b_va = lnp_b_sl.va,
            .proj_in_w_va = pin_sl.va,
            .proj_out_w_va = pout_sl.va,
            .inv_freq_va = inv_sl.va,
            .max_cells = max_cells,
            .max_images = max_images,
            .max_tokens = @intCast(max_tok),
            .cells_va = cells_sl.va,
            .patches_va = patches_sl.va,
            .emb_va = emb_sl.va,
            .h_va = h_sl.va,
            .cs_va = cs_sl.va,
            .a_va = a_sl.va,
            .qkv_va = qkv_sl.va,
            .pooled_va = pooled_sl.va,
            .z_va = z_sl.va,
            .out_va = out_sl.va,
            .meta_va = meta_sl.va,
            .blk_va = blk_sl.va,
        };
    }

    /// Loads real 23-layer Inkling-2-Mini ViT weights from `.hix2pack` (`pos_grid = 32`, `eps = 1e-5`)
    /// and frees host staging buffers immediately after upload.
    pub fn initFromPack(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        stream: *hix2pack.Hix2PackStream,
        max_cells: u32,
        max_images: u32,
    ) !VisionModel {
        const vcfg = VisionConfig{
            .dim = 1024,
            .mlp_dim = 4096,
            .proj_dim = 4096,
            .out_dim = 2304,
            .num_layers = 23,
            .pos_grid = 32,
            .eps = 1.0e-5,
            .pixel_norm = abi.HIX2_VIT_PIXEL_EXACT,
        };
        const d: usize = vcfg.dim;
        const m: usize = vcfg.mlp_dim;
        const pr: usize = vcfg.proj_dim;
        const od: usize = vcfg.out_dim;
        if (d == 0 or (d % 128) != 0 or d > 1024 or (m % 32) != 0 or (pr % 32) != 0) {
            return error.InvalidArgs;
        }
        const max_patches: usize = 4 * @as(usize, max_cells);
        const max_tok: usize = max_patches + max_images;

        var w_bytes: usize = 128 * 1024;
        for (stream.entries) |e| {
            if (std.mem.startsWith(u8, e.name, "vis.")) {
                w_bytes += std.mem.alignForward(usize, @intCast(e.byte_len), 128) + 256;
            }
        }
        const act_bytes: usize =
            @as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2 +
            max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2 +
            max_patches * d * 4 +
            max_tok * d * 4 +
            max_tok * 32 * 2 * 4 +
            max_tok * d * 2 +
            max_tok * @max(m, 3 * d) * 2 +
            max_patches * d * 2 +
            @as(usize, max_cells) * pr * 2 +
            @as(usize, max_cells) * od * 2 +
            16 * 1024 * 1024;

        var arena = try ArenaMod.VramArena.init(device, 0, w_bytes + act_bytes, mem_kind);
        errdefer arena.deinit(device);

        const uploadVisEntry = struct {
            fn go(al: std.mem.Allocator, dev: hal.DeviceHAL, ar: *ArenaMod.VramArena, strm: *hix2pack.Hix2PackStream, name: []const u8) !u64 {
                const b = try strm.readEntryAlloc(al, name);
                defer al.free(b);
                return (try ar.allocUpload(dev, b, 128)).va;
            }
        }.go;

        var inv_freq_host: [16]f32 = undefined;
        for (0..16) |q| {
            inv_freq_host[q] = @floatCast(std.math.pow(f64, 10000.0, -@as(f64, @floatFromInt(q)) / 16.0));
        }

        const patch_w_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.patch_w");
        const pos_emb_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.pos_emb");
        const cls_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.cls");
        const ln_pre_w_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.ln_pre_w");
        const ln_pre_b_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.ln_pre_b");
        const proj_in_w_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.proj_in_w");
        const proj_out_w_va = try uploadVisEntry(allocator, device, &arena, stream, "vis.proj_out_w");
        const inv_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(&inv_freq_host), 128);

        const layers_dev = try allocator.alloc(VitLayerDevice, vcfg.num_layers);
        errdefer allocator.free(layers_dev);
        var kbuf: [96]u8 = undefined;
        for (0..vcfg.num_layers) |l| {
            layers_dev[l] = .{
                .ln1_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ln1_w", .{l})),
                .ln1_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ln1_b", .{l})),
                .qkv_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.qkv_w", .{l})),
                .qkv_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.qkv_b", .{l})),
                .o_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.o_w", .{l})),
                .o_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.o_b", .{l})),
                .ls1_gamma = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ls1_gamma", .{l})),
                .ln2_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ln2_w", .{l})),
                .ln2_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ln2_b", .{l})),
                .fc_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.fc_w", .{l})),
                .fc_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.fc_b", .{l})),
                .proj_w = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.proj_w", .{l})),
                .proj_b = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.proj_b", .{l})),
                .ls2_gamma = try uploadVisEntry(allocator, device, &arena, stream, try std.fmt.bufPrint(&kbuf, "vis.L{d}.ls2_gamma", .{l})),
            };
        }

        const cells_sl = try arena.alloc(@as(usize, max_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3 * 2, 128);
        const patches_sl = try arena.alloc(max_patches * abi.HIX2_VIT_PATCH_K_PAD * 2, 128);
        const emb_sl = try arena.alloc(max_patches * d * 4, 128);
        const h_sl = try arena.alloc(max_tok * d * 4, 128);
        const cs_sl = try arena.alloc(max_tok * 32 * 2 * 4, 128);
        const a_sl = try arena.alloc(max_tok * d * 2, 128);
        const qkv_sl = try arena.alloc(max_tok * @max(m, 3 * d) * 2, 128);
        const pooled_sl = try arena.alloc(max_patches * d * 2, 128);
        const z_sl = try arena.alloc(@as(usize, max_cells) * pr * 2, 128);
        const out_sl = try arena.alloc(@as(usize, max_cells) * od * 2, 128);
        const meta_sl = try arena.alloc(@as(usize, max_images) * 4 * 4, 128);
        const blk_sl = try arena.alloc((@as(usize, max_images) + 1) * 4, 128);

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = vcfg,
            .arena = arena,
            .layers_host = &.{},
            .layers_dev = layers_dev,
            .patch_w_host = &.{},
            .pos_emb_host = &.{},
            .cls_host = &.{},
            .ln_pre_w_host = &.{},
            .ln_pre_b_host = &.{},
            .proj_in_w_host = &.{},
            .proj_out_w_host = &.{},
            .inv_freq_host = inv_freq_host,
            .patch_w_va = patch_w_va,
            .pos_emb_va = pos_emb_va,
            .cls_va = cls_va,
            .ln_pre_w_va = ln_pre_w_va,
            .ln_pre_b_va = ln_pre_b_va,
            .proj_in_w_va = proj_in_w_va,
            .proj_out_w_va = proj_out_w_va,
            .inv_freq_va = inv_sl.va,
            .max_cells = max_cells,
            .max_images = max_images,
            .max_tokens = @intCast(max_tok),
            .cells_va = cells_sl.va,
            .patches_va = patches_sl.va,
            .emb_va = emb_sl.va,
            .h_va = h_sl.va,
            .cs_va = cs_sl.va,
            .a_va = a_sl.va,
            .qkv_va = qkv_sl.va,
            .pooled_va = pooled_sl.va,
            .z_va = z_sl.va,
            .out_va = out_sl.va,
            .meta_va = meta_sl.va,
            .blk_va = blk_sl.va,
        };
    }

    pub fn deinit(self: *VisionModel) void {
        for (self.layers_host) |lh| {
            self.allocator.free(lh.ln1_w);
            self.allocator.free(lh.ln1_b);
            self.allocator.free(lh.qkv_w);
            self.allocator.free(lh.qkv_b);
            self.allocator.free(lh.o_w);
            self.allocator.free(lh.o_b);
            self.allocator.free(lh.ls1_gamma);
            self.allocator.free(lh.ln2_w);
            self.allocator.free(lh.ln2_b);
            self.allocator.free(lh.fc_w);
            self.allocator.free(lh.fc_b);
            self.allocator.free(lh.proj_w);
            self.allocator.free(lh.proj_b);
            self.allocator.free(lh.ls2_gamma);
        }
        if (self.layers_host.len > 0) self.allocator.free(self.layers_host);
        if (self.layers_dev.len > 0) self.allocator.free(self.layers_dev);
        if (self.patch_w_host.len > 0) self.allocator.free(self.patch_w_host);
        if (self.pos_emb_host.len > 0) self.allocator.free(self.pos_emb_host);
        if (self.cls_host.len > 0) self.allocator.free(self.cls_host);
        if (self.ln_pre_w_host.len > 0) self.allocator.free(self.ln_pre_w_host);
        if (self.ln_pre_b_host.len > 0) self.allocator.free(self.ln_pre_b_host);
        if (self.proj_in_w_host.len > 0) self.allocator.free(self.proj_in_w_host);
        if (self.proj_out_w_host.len > 0) self.allocator.free(self.proj_out_w_host);
        self.arena.deinit(self.device);
    }

    pub fn uploadSliceAt(self: *const VisionModel, va: u64, bytes: []const u8) !void {
        const off: usize = @intCast(va - self.arena.buf.va);
        try self.device.copyH2D(self.arena.buf, off, bytes);
    }

    pub fn downloadSliceAt(self: *const VisionModel, dst: []u8, va: u64) !void {
        const off: usize = @intCast(va - self.arena.buf.va);
        try self.device.copyD2H(dst, self.arena.buf, off);
    }

    fn launchGemm(
        self: *const VisionModel,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        a_va: u64,
        w_va: u64,
        c_va: u64,
        bias_va: u64,
        gamma_va: u64,
        res_va: u64,
        m_rows: u32,
        n_cols: u32,
        k_cols: u32,
        epi: u32,
    ) !void {
        const ntm = (m_rows + 63) / 64;
        const ntn = (n_cols + 127) / 128;
        const args = abi.Hix2VitGemmArgs{
            .a_va = a_va,
            .w_va = w_va,
            .c_va = c_va,
            .bias_va = bias_va,
            .gamma_va = gamma_va,
            .res_va = res_va,
            .m = m_rows,
            .n = n_cols,
            .k = k_cols,
            .lda = k_cols,
            .ldw = k_cols,
            .ldc = n_cols,
            .epilogue = epi,
            .pad = 0,
        };
        try self.device.submitKernel(q, k, .{ ntm * ntn, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null);
    }

    pub fn uploadPlanTables(self: *const VisionModel, plan: *const VisionPlan) !void {
        try self.uploadSliceAt(self.meta_va, std.mem.sliceAsBytes(plan.meta));
        try self.uploadSliceAt(self.blk_va, std.mem.sliceAsBytes(plan.blk_prefix));
    }

    pub fn uploadInputs(
        self: *const VisionModel,
        pixels_f16: []const u16,
        plan: *const VisionPlan,
    ) !void {
        try self.uploadSliceAt(self.cells_va, std.mem.sliceAsBytes(pixels_f16));
        try self.uploadPlanTables(plan);
    }

    pub fn packRgbToCellsAsync(
        self: *const VisionModel,
        vit_q: hal.QueueHandle,
        k: VisionKernels,
        rgb_va: u64,
        width: u32,
        height: u32,
        stride_px: u32,
        cell_base: u32,
        rows: u32,
        cols: u32,
        done_sig: ?*hal.Signal,
    ) !void {
        const kern = k.rgb_to_cells orelse return error.KernelNotFound;
        const args = abi.Hix2VitRgbToCellsArgs{
            .rgb_va = rgb_va,
            .cells_va = self.cells_va,
            .width = width,
            .height = height,
            .stride_px = stride_px,
            .cell_base = cell_base,
            .rows = rows,
            .cols = cols,
        };
        try self.device.submitKernelEx(vit_q, kern, .{ rows * cols, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), done_sig, .{ .acquire = .system });
    }

    pub fn packNv12ToCellsAsync(
        self: *const VisionModel,
        vit_q: hal.QueueHandle,
        k: VisionKernels,
        y_va: u64,
        uv_va: u64,
        width: u32,
        height: u32,
        y_pitch: u32,
        uv_pitch: u32,
        is_gray: bool,
        cell_base: u32,
        rows: u32,
        cols: u32,
        done_sig: ?*hal.Signal,
    ) !void {
        const kern = k.nv12_to_cells orelse return error.KernelNotFound;
        const args = abi.Hix2VitNv12ToCellsArgs{
            .y_va = y_va,
            .uv_va = uv_va,
            .cells_va = self.cells_va,
            .width = width,
            .height = height,
            .y_pitch = y_pitch,
            .uv_pitch = uv_pitch,
            .cell_base = cell_base,
            .rows = rows,
            .cols = cols,
            .is_gray = if (is_gray) 1 else 0,
            .pad = 0,
        };
        try self.device.submitKernelEx(vit_q, kern, .{ rows * cols, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), done_sig, .{ .acquire = .system });
    }

    /// Launches the entire 23-block ViT pipeline on `vit_q` (Async MEC Queue 1),
    /// assuming inputs were already uploaded via `uploadInputs`.
    pub fn encodeDeviceAsync(
        self: *const VisionModel,
        vit_q: hal.QueueHandle,
        k: VisionKernels,
        plan: *const VisionPlan,
        done_sig: ?*hal.Signal,
    ) !void {
        const t_tok = plan.num_tokens;
        const p_patches = plan.num_patches;
        const c_cells = plan.num_cells;
        const d = self.cfg.dim;
        if (d == 0 or (d % 128) != 0 or d > 1024 or (self.cfg.mlp_dim % 32) != 0 or (self.cfg.proj_dim % 32) != 0) {
            return error.InvalidArgs;
        }
        const heads = d / abi.HIX2_VIT_HEAD_DIM;
        const kLog2e: f32 = 1.4426950408889634;
        const attn_scale: f32 = kLog2e / 8.0;

        // 1. Gather patches
        const n_vec: u64 = @as(u64, p_patches) * (abi.HIX2_VIT_PATCH_K_PAD / 4);
        const g_args = abi.Hix2VitGatherArgs{
            .raw_va = self.cells_va,
            .out_va = self.patches_va,
            .n_vec = n_vec,
            .kpad = abi.HIX2_VIT_PATCH_K_PAD,
            .mode = self.cfg.pixel_norm,
        };
        try self.device.submitKernel(vit_q, k.gather_patches, .{ @intCast((n_vec + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&g_args), null);

        // 2. Patch embedding GEMM (EP=F32)
        try self.launchGemm(vit_q, k.gemm, self.patches_va, self.patch_w_va, self.emb_va, 0, 0, 0, p_patches, d, abi.HIX2_VIT_PATCH_K_PAD, abi.HIX2_VIT_EPI_F32);

        // 3. Bilinear pos emb + CLS + ln_pre
        const e_args = abi.Hix2VitEmbedArgs{
            .emb_va = self.emb_va,
            .pos_va = self.pos_emb_va,
            .cls_va = self.cls_va,
            .ln_w_va = self.ln_pre_w_va,
            .ln_b_va = self.ln_pre_b_va,
            .meta_va = self.meta_va,
            .h_va = self.h_va,
            .n_img = @intCast(plan.meta.len),
            .t_tokens = t_tok,
            .dim = d,
            .grid = self.cfg.pos_grid,
            .eps = self.cfg.eps,
            .pad = 0,
        };
        try self.device.submitKernel(vit_q, k.embed, .{ (t_tok + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&e_args), null);

        // 4. Axial 2-D RoPE tables
        const r_args = abi.Hix2VitRopeTablesArgs{
            .meta_va = self.meta_va,
            .inv_freq_va = self.inv_freq_va,
            .cs_va = self.cs_va,
            .n_img = @intCast(plan.meta.len),
            .t_tokens = t_tok,
        };
        try self.device.submitKernel(vit_q, k.rope_tables, .{ (t_tok * 32 + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&r_args), null);

        const nq_total: u32 = @intCast(plan.blk_prefix[plan.meta.len]);
        const rope_pairs: u32 = t_tok * (d / 2);

        // 5. Transformer blocks
        for (self.layers_dev) |ld| {
            const ln1_args = abi.Hix2VitLayerNormArgs{
                .h_va = self.h_va,
                .w_va = ld.ln1_w,
                .b_va = ld.ln1_b,
                .out_va = self.a_va,
                .rows = t_tok,
                .dim = d,
                .eps = self.cfg.eps,
                .pad = 0,
            };
            try self.device.submitKernel(vit_q, k.layernorm, .{ (t_tok + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ln1_args), null);

            try self.launchGemm(vit_q, k.gemm, self.a_va, ld.qkv_w, self.qkv_va, ld.qkv_b, 0, 0, t_tok, 3 * d, d, abi.HIX2_VIT_EPI_F16_BIAS);

            const rq_args = abi.Hix2VitRopeQkArgs{
                .qkv_va = self.qkv_va,
                .cs_va = self.cs_va,
                .t_tokens = t_tok,
                .dim = d,
            };
            try self.device.submitKernel(vit_q, k.rope_qk, .{ (rope_pairs + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rq_args), null);

            const attn_args = abi.Hix2VitAttnArgs{
                .qkv_va = self.qkv_va,
                .out_va = self.a_va,
                .meta_va = self.meta_va,
                .blk_prefix_va = self.blk_va,
                .n_img = @intCast(plan.meta.len),
                .nq_total = nq_total,
                .dim = d,
                .scale = attn_scale,
            };
            try self.device.submitKernel(vit_q, k.attention, .{ heads * nq_total, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&attn_args), null);

            try self.launchGemm(vit_q, k.gemm, self.a_va, ld.o_w, self.h_va, ld.o_b, ld.ls1_gamma, self.h_va, t_tok, d, d, abi.HIX2_VIT_EPI_RESIDUAL);

            const ln2_args = abi.Hix2VitLayerNormArgs{
                .h_va = self.h_va,
                .w_va = ld.ln2_w,
                .b_va = ld.ln2_b,
                .out_va = self.a_va,
                .rows = t_tok,
                .dim = d,
                .eps = self.cfg.eps,
                .pad = 0,
            };
            try self.device.submitKernel(vit_q, k.layernorm, .{ (t_tok + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ln2_args), null);

            try self.launchGemm(vit_q, k.gemm, self.a_va, ld.fc_w, self.qkv_va, ld.fc_b, 0, 0, t_tok, self.cfg.mlp_dim, d, abi.HIX2_VIT_EPI_F16_BIAS_GELU);
            try self.launchGemm(vit_q, k.gemm, self.qkv_va, ld.proj_w, self.h_va, ld.proj_b, ld.ls2_gamma, self.h_va, t_tok, d, self.cfg.mlp_dim, abi.HIX2_VIT_EPI_RESIDUAL);
        }

        // 6. Pool (strip CLS) -> 2x2 merger -> projector
        const p_args = abi.Hix2VitPoolArgs{
            .h_va = self.h_va,
            .meta_va = self.meta_va,
            .out_va = self.pooled_va,
            .n_img = @intCast(plan.meta.len),
            .t_tokens = t_tok,
            .dim = d,
            .pad = 0,
        };
        try self.device.submitKernel(vit_q, k.pool, .{ (t_tok + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null);

        try self.launchGemm(vit_q, k.gemm, self.pooled_va, self.proj_in_w_va, self.z_va, 0, 0, 0, c_cells, self.cfg.proj_dim, 4 * d, abi.HIX2_VIT_EPI_F16_GELU);

        // Final kernel signals done_sig on vit_q!
        const ntm = (c_cells + 63) / 64;
        const ntn = (self.cfg.out_dim + 127) / 128;
        const final_args = abi.Hix2VitGemmArgs{
            .a_va = self.z_va,
            .w_va = self.proj_out_w_va,
            .c_va = self.out_va,
            .bias_va = 0,
            .gamma_va = 0,
            .res_va = 0,
            .m = c_cells,
            .n = self.cfg.out_dim,
            .k = self.cfg.proj_dim,
            .lda = self.cfg.proj_dim,
            .ldw = self.cfg.proj_dim,
            .ldc = self.cfg.out_dim,
            .epilogue = abi.HIX2_VIT_EPI_F16,
            .pad = 0,
        };
        try self.device.submitKernel(vit_q, k.gemm, .{ ntm * ntn, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&final_args), done_sig);
    }

    pub fn encodeAsync(
        self: *const VisionModel,
        vit_q: hal.QueueHandle,
        k: VisionKernels,
        pixels_f16: []const u16,
        plan: *const VisionPlan,
        done_sig: ?*hal.Signal,
    ) !void {
        try self.uploadInputs(pixels_f16, plan);
        try self.encodeDeviceAsync(vit_q, k, plan, done_sig);
    }
};

// ---------------------------------------------------------------------------
// CPU FP64 Reference Oracle (exact pixel norms + ViT blocks + merger + projector)
// ---------------------------------------------------------------------------

pub const VcnVisionPool = struct {
    pub const NUM_SLOTS: usize = vcn_pool.VcnVisionPool.NUM_SLOTS;

    base: vcn_pool.VcnVisionPool,

    pub fn init(device: hal.DeviceHAL, dev_idx: u32) !VcnVisionPool {
        return .{ .base = try vcn_pool.VcnVisionPool.init(device, dev_idx) };
    }

    pub fn waitPending(self: *VcnVisionPool, q1: hal.QueueHandle) !void {
        return self.base.waitPending(q1);
    }

    pub fn deinit(self: *VcnVisionPool, vctx: ?*vcn.VcnContext, q1: ?hal.QueueHandle) void {
        self.base.deinit(vctx, q1);
    }

    pub fn ensureKfdImport(self: *VcnVisionPool, s: usize, view: vcn.DecodedFrameView) !hal.GpuBuf {
        return self.base.ensureKfdImport(s, view);
    }

    /// Double-buffered VCN JPEG -> PRIME dma-buf -> KFD NV12 cell packing + pooled RGB ingest.
    /// Leaves final Queue 1 dispatches asynchronous so callers can chain `vm.encodeDeviceAsync`.
    pub fn ingestImagesAsync(
        self: *VcnVisionPool,
        vctx_opt: ?*vcn.VcnContext,
        vm: *const VisionModel,
        q1: hal.QueueHandle,
        vk: VisionKernels,
        images: []const mm.DecodedImage,
        grids: []const [2]u32,
    ) !usize {
        var cell_base: u32 = 0;
        var vcn_count: usize = 0;
        var i: usize = 0;
        while (i < images.len) {
            if (images[i].jpeg_bytes != null) {
                const vctx = vctx_opt orelse return error.Unsupported;
                if (!vctx.hasHardwareJpeg()) return error.Unsupported;

                var run_end: usize = i + 1;
                while (run_end < images.len and images[run_end].jpeg_bytes != null) : (run_end += 1) {}
                const run_len = run_end - i;

                try self.base.waitSlotGpu(q1, 0);
                var cur_view = try vctx.submitJpegToSlot(&self.base.vcn_slots[0], images[i].jpeg_bytes.?);

                for (0..run_len) |k| {
                    const cur = k & 1;
                    const img_idx = i + k;
                    const rows = grids[img_idx][0];
                    const cols = grids[img_idx][1];

                    var next_view: vcn.DecodedFrameView = undefined;
                    if (k + 1 < run_len) {
                        const nxt = (k + 1) & 1;
                        try self.base.waitSlotGpu(q1, nxt);
                        next_view = try vctx.submitJpegToSlot(&self.base.vcn_slots[nxt], images[img_idx + 1].jpeg_bytes.?);
                    }

                    try vctx.waitSlot(&self.base.vcn_slots[cur]);
                    const kfd_buf = try self.base.ensureKfdImport(cur, cur_view);
                    try vm.packNv12ToCellsAsync(
                        q1,
                        vk,
                        kfd_buf.va,
                        kfd_buf.va + cur_view.uv_offset,
                        cur_view.width,
                        cur_view.height,
                        cur_view.y_pitch,
                        cur_view.uv_pitch,
                        cur_view.is_gray,
                        cell_base,
                        rows,
                        cols,
                        &self.base.q1_sigs[cur],
                    );
                    self.base.q1_pending[cur] = true;
                    vcn_count += 1;
                    cell_base += rows * cols;
                    if (k + 1 < run_len) cur_view = next_view;
                }
                i = run_end;
            } else {
                const img = images[i];
                const rows = grids[i][0];
                const cols = grids[i][1];
                if (img.rgb.len > 0) {
                    if (self.base.rgb_pending) {
                        try self.base.device.waitSignal(q1, &self.base.rgb_sig, 5_000_000_000);
                        self.base.rgb_pending = false;
                    }
                    const stage = try self.base.ensureRgbStage(img.rgb.len);
                    try self.base.device.copyH2D(stage, 0, img.rgb);
                    try vm.packRgbToCellsAsync(q1, vk, stage.va, img.width, img.height, img.width, cell_base, rows, cols, &self.base.rgb_sig);
                    self.base.rgb_pending = true;
                }
                cell_base += rows * cols;
                i += 1;
            }
        }
        return vcn_count;
    }
};

test "VisionPlan geometry calculation" {
    const allocator = std.testing.allocator;
    var plan = try VisionPlan.build(allocator, &.{ .{ 2, 2 }, .{ 1, 3 } });
    defer plan.deinit();
    try std.testing.expectEqual(@as(u32, 7), plan.num_cells);
    try std.testing.expectEqual(@as(u32, 28), plan.num_patches);
    try std.testing.expectEqual(@as(u32, 30), plan.num_tokens);
    try std.testing.expectEqual([4]i32{ 1, 3, 17, 16 }, plan.meta[1]);
    try std.testing.expectEqualSlices(i32, &.{ 0, 1, 2 }, plan.blk_prefix);
}
