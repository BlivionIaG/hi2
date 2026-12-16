//! LFM3-Omni-2B text backbone: weights upload + layer forward on the shared LFM block kernels.
//!
//! One layer = `h += post_norm(op(op_norm(h)))` then `h += post_norm(mlp(ffn_norm(h)))`, where `op` is
//! the gated short conv (13 layers) or gated GQA attention (6 full + 5 sliding-window layers).
//! Projections: batched GEMV for decode-sized batches, the shared tiled `dense_gemm` (fused per input) for prefill.
//! Attention: split-K kernel pair for decode-sized batches, the tiled GQA kernel for prefill (see `launchAttn`).
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const dense_gemm = @import("../dense_gemm.zig");
const cfgm = @import("config.zig");
const a8_sim = @import("a8_sim.zig");

const C = cfgm.Lfm3Config;
const lfm3_pipe: hal.DispatchOpts = .{ .flush_doorbell = false };

/// True when this build carries the env-gated A8 activation simulation hook.
pub fn a8SimAvailable() bool {
    return true;
}

fn a8SimEnabled() bool {
    return a8_sim.enabled();
}

// HI4 v0 kernel argument layouts (kernels/hip/common/hix2_kir_quant.h).
const Hi4GemmArgs = extern struct {
    wq_va: u64,
    s1_va: u64,
    s2_va: u64,
    sumq_va: u64,
    aq_va: u64,
    sa_va: u64,
    zp_va: u64,
    out_va: u64,
    esc_x_va: u64,
    esc_w8_va: u64,
    esc_scale_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    ldo: u32,
    out_f32: u32,
    group: u32,
    n_esc_cols: u32,
    pad: u32,
};
const Hi4ActQuantArgs = extern struct {
    x_va: u64,
    signs_va: u64,
    aq_va: u64,
    sa_va: u64,
    zp_va: u64,
    m_tokens: u32,
    k_cols: u32,
    n_blocks: u32,
    group: u32,
    qad: u32,
    n_esc_cols: u32,
    pad0: u32,
    pad1: u32,
    esc_cols_va: u64,
    esc_x_va: u64,
};
const Hi4GemvArgs = extern struct {
    wq_va: u64,
    s1_va: u64,
    s2_va: u64,
    sumq_va: u64,
    aq_va: u64,
    sa_va: u64,
    zp_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
    ldo: u32,
    group: u32,
    out_f32: u32,
    pad0: u32,
    pad1: u32,
};

const Hi4EscRowsGemmArgs = extern struct {
    esc_rows_va: u64,
    esc_w8_va: u64,
    esc_sumq_va: u64,
    s1_va: u64,
    s2_va: u64,
    aq_va: u64,
    sa_va: u64,
    zp_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_esc_rows: u32,
    n_rows: u32,
    k_cols: u32,
    ldo: u32,
    out_f32: u32,
    group: u32,
    pad: u32,
};
comptime {
    if (@sizeOf(Hi4GemmArgs) != 120) @compileError("Hi4GemmArgs size");
    if (@sizeOf(Hi4ActQuantArgs) != 88) @compileError("Hi4ActQuantArgs size");
    if (@sizeOf(Hi4EscRowsGemmArgs) != 104) @compileError("Hi4EscRowsGemmArgs size");
}

pub const Hi4Mat = struct {
    wq: u64,
    s1: u64,
    s2: u64,
    sumq: u64,
    signs: u64,
    rows: u32,
    k: u32,
    group: u32,
    esc_rows: u64 = 0,
    esc_w8: u64 = 0,
    esc_sumq: u64 = 0,
    esc_cols: u64 = 0,
    esc_col_w8: u64 = 0,
    esc_scale: u64 = 0,
    n_esc_rows: u32 = 0,
    n_esc_cols: u32 = 0,
};

pub const Mat = struct {
    f16: u64 = 0,
    hi4: ?Hi4Mat = null,
};

const hi4_max_k: u32 = @max(C.hidden, @max(C.inter, @max(C.n_q * C.head_dim, C.n_kv * C.head_dim)));
const hi4_max_group: u32 = 16;
const hi4_max_esc_cols: u32 = 2048;
fn hi4ScratchBytes(max_m: u32) usize {
    const m: usize = max_m;
    return m * (hi4_max_k / 8) * 4 + 2 * m * (hi4_max_k / hi4_max_group) * 4 + m * hi4_max_esc_cols * 2 + 3 * 256;
}

pub const Kernels = struct {
    embed_gather: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    post_add_rmsnorm: hal.KernelDesc,
    swiglu: hal.KernelDesc,
    short_conv: hal.KernelDesc,
    qk_prep: hal.KernelDesc,
    attn_split: hal.KernelDesc,
    attn_combine: hal.KernelDesc,
    attn_tiled: hal.KernelDesc,
    mlp_swiglu_gemm: ?hal.KernelDesc,
    decode_mega_b1: ?hal.KernelDesc,
    decode_mega_b4: ?hal.KernelDesc,
    decode_mega_batch: ?hal.KernelDesc,
    dense_multi: hal.KernelDesc,
    gemv_f16_multi: hal.KernelDesc,
    hi4_gemm: ?hal.KernelDesc = null,
    hi4_gemv: ?hal.KernelDesc = null,
    hi4_gemm_rows: ?hal.KernelDesc = null,
    hi4_gemm_kir: ?hal.KernelDesc = null,
    hi4_act_quant: ?hal.KernelDesc = null,
    hi4_esc_rows_gemm: ?hal.KernelDesc = null,
    argmax_rows: hal.KernelDesc,
    sample: hal.KernelDesc,
    gemm: dense_gemm.Kernels,
};

pub fn loadModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    name: []const u8,
) !hal.ModuleHandle {
    var file_buf: [128]u8 = undefined;
    const filename = try std.fmt.bufPrint(&file_buf, "{s}.hsaco", .{name});
    return device.loadHsacoFile(allocator, io, 0, hsaco_dir, filename);
}

fn loadOptionalGpuKernel(device: hal.DeviceHAL, mod: hal.ModuleHandle, name: [:0]const u8) !?hal.KernelDesc {
    return device.getKernel(mod, name) catch |err| {
        if (err == error.KernelNotFound and device.vtable.gpuInfo == null) return null;
        return err;
    };
}

fn loadOptionalModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    name: []const u8,
) ?hal.ModuleHandle {
    return loadModule(allocator, io, device, hsaco_dir, name) catch null;
}

pub fn loadKernels(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !Kernels {
    const blk = try loadModule(allocator, io, device, hsaco_dir, "lfm3_block");
    const common = try loadModule(allocator, io, device, hsaco_dir, "common_ops");
    const gemm = try loadModule(allocator, io, device, hsaco_dir, "dense_gemm");
    const hi4 = loadOptionalModule(allocator, io, device, hsaco_dir, "hi4_gemm");
    return .{
        .embed_gather = try device.getKernel(blk, "hix2_lfm3_embed_gather_f16"),
        .rmsnorm = try device.getKernel(blk, "hix2_lfm3_rmsnorm_f16"),
        .post_add_rmsnorm = try device.getKernel(blk, "hix2_lfm3_post_add_rmsnorm_f16"),
        .swiglu = try device.getKernel(blk, "hix2_lfm3_swiglu_f16"),
        .short_conv = try device.getKernel(blk, "hix2_lfm3_short_conv_f16"),
        .qk_prep = try device.getKernel(blk, "hix2_lfm3_qk_prep_f16"),
        .attn_split = try device.getKernel(blk, "hix2_lfm3_attn_split_f16"),
        .attn_combine = try device.getKernel(blk, "hix2_lfm3_attn_combine_f16"),
        .attn_tiled = try device.getKernel(blk, "hix2_lfm3_attn_tiled_f16"),
        .mlp_swiglu_gemm = try loadOptionalGpuKernel(device, blk, "hix2_lfm3_mlp_swiglu_gemm_64x64"),
        .decode_mega_b1 = try loadOptionalGpuKernel(device, blk, "hix2_lfm3_decode_mega_b1_f16"),
        .decode_mega_b4 = try loadOptionalGpuKernel(device, blk, "hix2_lfm3_decode_mega_b4_f16"),
        .decode_mega_batch = try loadOptionalGpuKernel(device, blk, "hix2_lfm3_decode_mega_batch_f16"),
        .dense_multi = try device.getKernel(common, "hix2_batched_dense_multi"),
        .gemv_f16_multi = try device.getKernel(common, "hix2_gemv_f16_multi"),
        .hi4_gemm = if (hi4) |m| try loadOptionalGpuKernel(device, m, "hix2_hi4_gemm") else null,
        .hi4_gemv = if (hi4) |m| try loadOptionalGpuKernel(device, m, "hix2_hi4_gemv") else null,
        .hi4_gemm_rows = if (hi4) |m| try loadOptionalGpuKernel(device, m, "hix2_hi4_gemm_rows") else null,
        .hi4_gemm_kir = if (hi4) |m| try loadOptionalGpuKernel(device, m, "hix2_hi4_gemm_kir") else null,
        .hi4_act_quant = if (hi4) |m| try loadOptionalGpuKernel(device, m, "hix2_hi4_act_quant") else null,
        .hi4_esc_rows_gemm = if (hi4) |m| try loadOptionalGpuKernel(device, m, "hix2_hi4_esc_rows_gemm") else null,
        .argmax_rows = try device.getKernel(common, "hix2_batched_softcap_argmax"),
        .sample = try device.getKernel(common, "hix2_sample_logits_f32"),
        .gemm = try dense_gemm.Kernels.load(device, gemm),
    };
}

/// Batches at or above this use tiled attention; GEMMs switch at `gemm_min_m`.
pub const prefill_min_m: u32 = 8;
pub const gemm_min_m: u32 = 17;

pub const max_attn_splits: u32 = 16;
const attn_split_keys: u32 = 256;
const gemm_partial_bytes: usize = 8 * 1024 * 1024;
const mega_max_ctas: u32 = 512;

/// Bytes of split-K scratch `launchAttn` may use for a call with `m` tokens.
pub fn attnPartialBytes(m: u32, n_q: u32, head_dim: u32) usize {
    return @as(usize, m) * n_q * max_attn_splits * (head_dim + 2) * 4;
}

fn megaAttnPartialBytes(max_batch: u32) usize {
    return @max(attnPartialBytes(@max(prefill_min_m, max_batch), C.n_q, C.head_dim), @as(usize, 128) * C.n_q * (C.head_dim + 2) * 4);
}

/// Attention launch. Prefill-sized batches of head_dim 128 GQA (32 % group == 0) run the tiled kernel; everything
/// else (decode, speculative batches, other head dims) runs split-K + combine on `a.partial_va`
/// (>= `attnPartialBytes`). `a.n_splits` is chosen here from the context length.
pub fn launchAttn(device: hal.DeviceHAL, q: hal.QueueHandle, k: Kernels, args: abi.Hix2Lfm3AttnArgs, sig: ?*hal.Signal) !void {
    const opts: hal.DispatchOpts = .{ .flush_doorbell = (sig != null) };
    return launchAttnImpl(device, q, k, args, sig, opts, null);
}

fn launchAttnImpl(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Kernels,
    args: abi.Hix2Lfm3AttnArgs,
    sig: ?*hal.Signal,
    opts: hal.DispatchOpts,
    graph_opt: ?*aql_graph.AqlGraph,
) !void {
    var a = args;
    const group = a.n_q / a.n_kv;
    if (a.m_tokens >= prefill_min_m and a.head_dim == 128 and group != 0 and 32 % group == 0) {
        const bq = 32 / group;
        try device.submitKernelEx(q, k.attn_tiled, .{ (a.m_tokens + bq - 1) / bq, a.n_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
        return;
    }
    const ctx = a.start_pos + a.m_tokens;
    const span = if (a.window != 0) @min(ctx, a.window) else ctx;
    a.n_splits = std.math.clamp((span + attn_split_keys - 1) / attn_split_keys, 1, max_attn_splits);
    if (a.n_splits == 1) {
        a.partial_va = 0;
        try device.submitKernelEx(q, k.attn_split, .{ 1, a.n_kv, a.m_tokens }, .{ 32 * group, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
        if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
        return;
    }
    try device.submitKernelEx(q, k.attn_split, .{ a.n_splits, a.n_kv, a.m_tokens }, .{ 32 * group, 1, 1 }, 0, std.mem.asBytes(&a), null, lfm3_pipe);
    if (graph_opt) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3AttnArgs, "start_pos"), .pos_u32);
    try device.submitKernelEx(q, k.attn_combine, .{ a.m_tokens, a.n_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&a), sig, opts);
}

pub const LayerW = struct {
    op_norm: u64 = 0,
    post_op_norm: u64 = 0,
    ffn_norm: u64 = 0,
    post_ffn_norm: u64 = 0,
    w1: Mat = .{},
    w2: Mat = .{},
    w3: Mat = .{},
    // conv layers
    in_proj: Mat = .{},
    conv_w: u64 = 0,
    out_proj: Mat = .{},
    // attention layers
    q_proj: Mat = .{},
    k_proj: Mat = .{},
    v_proj: Mat = .{},
    o_proj: Mat = .{},
    gate_proj: Mat = .{},
    q_norm: u64 = 0,
    k_norm: u64 = 0,
};

pub const Weights = struct {
    layers: [C.layers]LayerW,
    embed: arena_mod.VramSlice,
    embed_norm: u64,
    has_hi4: bool = false,
};

pub fn upload(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    name: []const u8,
    expect_elems: usize,
) !arena_mod.VramSlice {
    const e = pack.getEntry(name) orelse {
        std.debug.print("lfm3: missing tensor {s}\n", .{name});
        return error.MissingTensor;
    };
    if (e.dtype != .f16) return error.UnexpectedDType;
    var n: usize = 1;
    for (e.shapeSlice()) |d| n *= d;
    if (n != expect_elems) {
        std.debug.print("lfm3: {s} has {d} elements, expected {d}\n", .{ name, n, expect_elems });
        return error.UnexpectedShape;
    }
    const buf = try pack.readEntryAlloc(allocator, name);
    defer allocator.free(buf);
    return arena.allocUpload(device, buf, 256);
}

fn uploadEntry(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    name: []const u8,
) !u64 {
    if (pack.getEntry(name) == null) return error.MissingTensor;
    const buf = try pack.readEntryAlloc(allocator, name);
    defer allocator.free(buf);
    return (try arena.allocUpload(device, buf, 256)).va;
}

fn loadHi4Mat(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
    base: []const u8,
    rows: usize,
    cols: usize,
) !Hi4Mat {
    var nbuf: [320]u8 = undefined;
    var out: Hi4Mat = .{
        .wq = 0,
        .s1 = 0,
        .s2 = 0,
        .sumq = 0,
        .signs = 0,
        .rows = @intCast(rows),
        .k = @intCast(cols),
        .group = 0,
    };
    const wname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_weight", .{base});
    const we = pack.getEntry(wname) orelse return error.MissingHi4Weight;
    const wshape = we.shapeSlice();
    if (wshape.len != 2 or wshape[0] != rows or wshape[1] * 8 != cols) return error.InvalidHi4Shape;
    out.wq = try uploadEntry(allocator, device, arena, pack, wname);

    const gsname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_group_scale", .{base});
    const ge = pack.getEntry(gsname) orelse return error.MissingHi4GroupScale;
    const gshape = ge.shapeSlice();
    if (gshape.len != 2 or gshape[0] != rows or gshape[1] == 0) return error.InvalidHi4Shape;
    const group: u32 = @intCast(cols / gshape[1]);
    if (group != 16 and group != 32) return error.UnsupportedHi4Group;
    out.group = group;
    out.s2 = try uploadEntry(allocator, device, arena, pack, gsname);

    const s1name = try std.fmt.bufPrint(&nbuf, "{s}.hi4_row_scale", .{base});
    out.s1 = try uploadEntry(allocator, device, arena, pack, s1name);

    const sqname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_sumq", .{base});
    out.sumq = try uploadEntry(allocator, device, arena, pack, sqname);

    const signsname = try std.fmt.bufPrint(&nbuf, "{s}.hi4_rot_signs", .{base});
    if (pack.getEntry(signsname) != null) out.signs = try uploadEntry(allocator, device, arena, pack, signsname);

    var b2: [320]u8 = undefined;
    const ern = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_rows", .{base});
    if (pack.getEntry(ern) != null) {
        const er = pack.getEntry(ern).?;
        out.esc_rows = try uploadEntry(allocator, device, arena, pack, ern);
        const ers = er.shapeSlice();
        var n_esc: usize = 1;
        for (ers) |d| n_esc *= d;
        out.n_esc_rows = @intCast(n_esc);
        const ewn = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_weight8", .{base});
        out.esc_w8 = try uploadEntry(allocator, device, arena, pack, ewn);
        const esqn = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_sumq", .{base});
        out.esc_sumq = try uploadEntry(allocator, device, arena, pack, esqn);
    }
    const ecn = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_cols", .{base});
    if (pack.getEntry(ecn) != null) {
        const ece = pack.getEntry(ecn).?;
        out.esc_cols = try uploadEntry(allocator, device, arena, pack, ecn);
        const ecs_shape = ece.shapeSlice();
        var n_ec: usize = 1;
        for (ecs_shape) |d| n_ec *= d;
        out.n_esc_cols = @intCast(n_ec);
        const ecw = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_col_weight8", .{base});
        const ecs = try std.fmt.bufPrint(&b2, "{s}.hi4_esc_col_scale", .{base});
        out.esc_col_w8 = try uploadEntry(allocator, device, arena, pack, ecw);
        out.esc_scale = try uploadEntry(allocator, device, arena, pack, ecs);
        if (out.n_esc_cols > hi4_max_esc_cols) return error.TooManyHi4EscCols;
    }
    return out;
}

pub fn loadWeights(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    arena: *arena_mod.VramArena,
    pack: *const hix2pack.Hix2PackStream,
) !Weights {
    const H: usize = C.hidden;
    var w: Weights = undefined;
    w.embed = try upload(allocator, device, arena, pack, "model.language_model.embed_tokens.weight", @as(usize, C.vocab_size) * H);
    w.embed_norm = (try upload(allocator, device, arena, pack, "model.language_model.embedding_norm.weight", H)).va;
    var nb: [160]u8 = undefined;
    for (0..C.layers) |i| {
        var l = LayerW{};
        const T = struct {
            fn get(a: std.mem.Allocator, d: hal.DeviceHAL, ar: *arena_mod.VramArena, p: *const hix2pack.Hix2PackStream, buf: []u8, idx: usize, suffix: []const u8, n: usize) !u64 {
                const name = try std.fmt.bufPrint(buf, "model.language_model.layers.{d}.{s}", .{ idx, suffix });
                return (try upload(a, d, ar, p, name, n)).va;
            }
            fn mat(a: std.mem.Allocator, d: hal.DeviceHAL, ar: *arena_mod.VramArena, p: *const hix2pack.Hix2PackStream, buf: []u8, idx: usize, suffix: []const u8, rows: usize, cols: usize) !Mat {
                const base = try std.fmt.bufPrint(buf, "model.language_model.layers.{d}.{s}", .{ idx, suffix });
                var nbuf: [320]u8 = undefined;
                const wname = try std.fmt.bufPrint(&nbuf, "{s}.weight", .{base});
                if (p.getEntry(wname) != null) return .{ .f16 = (try upload(a, d, ar, p, wname, rows * cols)).va };
                return .{ .hi4 = try loadHi4Mat(a, d, ar, p, base, rows, cols) };
            }
        };
        l.op_norm = try T.get(allocator, device, arena, pack, &nb, i, "operator_norm.weight", H);
        l.post_op_norm = try T.get(allocator, device, arena, pack, &nb, i, "post_operator_norm.weight", H);
        l.ffn_norm = try T.get(allocator, device, arena, pack, &nb, i, "ffn_norm.weight", H);
        l.post_ffn_norm = try T.get(allocator, device, arena, pack, &nb, i, "post_ffn_norm.weight", H);
        l.w1 = try T.mat(allocator, device, arena, pack, &nb, i, "feed_forward.w1", C.inter, H);
        l.w3 = try T.mat(allocator, device, arena, pack, &nb, i, "feed_forward.w3", C.inter, H);
        l.w2 = try T.mat(allocator, device, arena, pack, &nb, i, "feed_forward.w2", H, C.inter);
        switch (C.kinds[i]) {
            .conv => {
                l.in_proj = try T.mat(allocator, device, arena, pack, &nb, i, "conv.in_proj", 3 * H, H);
                l.conv_w = try T.get(allocator, device, arena, pack, &nb, i, "conv.conv.weight", H * C.conv_k);
                l.out_proj = try T.mat(allocator, device, arena, pack, &nb, i, "conv.out_proj", H, H);
            },
            .full_attn, .sliding_attn => {
                const qd: usize = @as(usize, C.n_q) * C.head_dim;
                const kd: usize = @as(usize, C.n_kv) * C.head_dim;
                l.q_proj = try T.mat(allocator, device, arena, pack, &nb, i, "self_attn.q_proj", qd, H);
                l.k_proj = try T.mat(allocator, device, arena, pack, &nb, i, "self_attn.k_proj", kd, H);
                l.v_proj = try T.mat(allocator, device, arena, pack, &nb, i, "self_attn.v_proj", kd, H);
                l.o_proj = try T.mat(allocator, device, arena, pack, &nb, i, "self_attn.o_proj", H, qd);
                l.gate_proj = try T.mat(allocator, device, arena, pack, &nb, i, "self_attn.gate_proj", C.n_q, H);
                l.q_norm = try T.get(allocator, device, arena, pack, &nb, i, "self_attn.q_norm.weight", C.head_dim);
                l.k_norm = try T.get(allocator, device, arena, pack, &nb, i, "self_attn.k_norm.weight", C.head_dim);
            },
        }
        if (l.w1.hi4 != null or l.w2.hi4 != null or l.w3.hi4 != null or
            l.in_proj.hi4 != null or l.out_proj.hi4 != null or l.q_proj.hi4 != null or
            l.k_proj.hi4 != null or l.v_proj.hi4 != null or l.o_proj.hi4 != null or
            l.gate_proj.hi4 != null) w.has_hi4 = true;
        w.layers[i] = l;
    }
    return w;
}

pub const Observer = struct {
    ctx: *anyopaque,
    /// Called after every layer (the queue is drained first); `h_va` is [m, hidden] f16.
    on_layer: *const fn (ctx: *anyopaque, layer: u32, h_va: u64, m: u32) anyerror!void,
};

pub const page_size: u32 = 256;

/// Per-sequence state: conv ring buffers and paged K/V (identity block table) for one sequence of up to `max_ctx` tokens.
pub const SeqState = struct {
    /// All conv rings, contiguous (`conv_bytes`), so one copy snapshots/restores the whole recurrent state.
    conv_all: arena_mod.VramSlice,
    conv: [C.layers]arena_mod.VramSlice,
    k_cache: [C.layers]u64,
    v_cache: [C.layers]u64,
    block_table: u64,

    pub const conv_ring_bytes: usize = @as(usize, C.hidden) * (C.conv_k - 1) * 2;
    pub const conv_bytes: usize = blk: {
        var n: usize = 0;
        for (C.kinds) |kd| n += @intFromBool(kd == .conv);
        break :blk n * conv_ring_bytes;
    };
    comptime {
        std.debug.assert(conv_ring_bytes % 256 == 0);
    }

    /// K/V bytes of the first `tokens` positions of one attention layer (identity block table => contiguous).
    pub fn kvPrefixBytes(tokens: u32) usize {
        return @as(usize, tokens) * C.n_kv * C.head_dim * 2;
    }

    pub fn bytes(max_ctx: u32) usize {
        const n_pages: usize = (max_ctx + page_size - 1) / page_size;
        const kv = n_pages * page_size * @as(usize, C.n_kv) * C.head_dim * 2;
        var total: usize = n_pages * 4 + 256 + conv_bytes + 256;
        for (C.kinds) |kd| total += switch (kd) {
            .conv => 0,
            .full_attn, .sliding_attn => 2 * (kv + 256),
        };
        return total;
    }

    pub fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *arena_mod.VramArena, max_ctx: u32) !SeqState {
        var st: SeqState = undefined;
        const n_pages: usize = (max_ctx + page_size - 1) / page_size;
        const kv_bytes = n_pages * page_size * @as(usize, C.n_kv) * C.head_dim * 2;
        st.conv_all = try arena.alloc(conv_bytes, 256);
        var conv_off: usize = 0;
        for (0..C.layers) |i| {
            st.k_cache[i] = 0;
            st.v_cache[i] = 0;
            st.conv[i] = .{ .va = 0, .offset = 0, .size = 0 };
            switch (C.kinds[i]) {
                .conv => {
                    st.conv[i] = .{ .va = st.conv_all.va + conv_off, .offset = st.conv_all.offset + conv_off, .size = conv_ring_bytes };
                    conv_off += conv_ring_bytes;
                },
                .full_attn, .sliding_attn => {
                    st.k_cache[i] = (try arena.alloc(kv_bytes, 256)).va;
                    st.v_cache[i] = (try arena.alloc(kv_bytes, 256)).va;
                },
            }
        }
        const bt = try allocator.alloc(i32, n_pages);
        defer allocator.free(bt);
        for (bt, 0..) |*v, i| v.* = @intCast(i);
        st.block_table = (try arena.allocUpload(device, std.mem.sliceAsBytes(bt), 256)).va;
        try st.reset(allocator, device, arena);
        return st;
    }

    /// Start a new sequence: zero the conv rings (K/V need no clearing; they are written before being read).
    pub fn reset(self: *const SeqState, allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *arena_mod.VramArena) !void {
        try arena.zeroSlice(allocator, device, self.conv_all);
    }
};

/// A run of `rows` consecutive hidden-state rows belonging to one sequence, at positions start_pos...
pub const SeqRef = struct { st: *const SeqState, start_pos: u32, rows: u32 };

pub inline fn nowNs() u64 {
    return @intCast(util.common.nowNs());
}

const Lfm3GraphKey = struct {
    block_table: u64,
    conv_all_va: u64,
    h_va: u64,
    full_splits: u32,
    sliding_splits: u32,
};
const Lfm3GraphCache = aql_graph.AqlGraphCache(Lfm3GraphKey, 8, 512 * 1024);

pub const Runner = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Kernels,
    w: Weights,
    max_m: u32,
    max_batch: u32,
    attn_partial: u64,
    gemm_partial: u64,
    /// Per-sequence descriptors of the current decode batch (batched conv / QK / attention launches).
    desc_va: u64,
    batched: bool,
    bat_conv: bool,
    bat_attn: bool,
    graph_cache: Lfm3GraphCache = .{},
    active_graph: ?*aql_graph.AqlGraph = null,
    batch_n: u32,
    batch_max_ctx: u32,
    is_rdna3: bool = false,
    mega_enabled: bool = false,
    mega_ctas_b1: u32 = 0,
    mega_ctas_batch: u32 = 0,
    mega_state_b1_va: u64 = 0,
    mega_state_batch_va: u64 = 0,
    mega_io_buf: ?hal.GpuBuf = null,
    mega_step: u32 = 0,
    /// Host scratch for the env-gated A8 activation simulation (`HIX2_A8_SIM=1`).
    a8_scratch: []f16 = &.{},
    cached_desc_n: usize = 0,
    cached_desc_conv: [abi.HIX2_LFM3_MEGA_MAX_B]u64 = @splat(0),
    cached_desc_bt: [abi.HIX2_LFM3_MEGA_MAX_B]u64 = @splat(0),
    // activations
    n: u64,
    t1: u64,
    bcx: u64,
    qb: u64,
    kb: u64,
    vb: u64,
    gate: u64,
    qo: u64,
    ao: u64,
    ma: u64,
    mb: u64,
    ms: u64,
    ids: u64,
    buf: hal.GpuBuf,
    logits: u64,
    out_tok: u64,
    hi4_enabled: bool,
    hi4_aq: u64,
    hi4_sa: u64,
    hi4_zp: u64,
    hi4_esc_x: u64,
    /// Arena bytes `init` consumes for chunks of up to `max_m` tokens.
    pub fn bytes(max_m: u32, max_batch: u32) usize {
        const per_tok: usize = 2 * (C.hidden * 6 + 3 * C.hidden + 2 * C.n_kv * C.head_dim + C.n_q + 3 * C.inter) + 4;
        const mega_bytes: usize = gemm_partial_bytes +
            C.layers * @sizeOf(abi.Hix2Lfm3MegaLayerDesc) +
            2 * @sizeOf(abi.Hix2Lfm3MegaState) +
            4096 +
            @as(usize, mega_max_ctas) * @max(@as(usize, 1), max_batch) * 8 +
            4096;
        return per_tok * max_m + megaAttnPartialBytes(max_batch) + @as(usize, @max(@as(u32, 1), max_batch)) * @sizeOf(abi.Hix2Lfm3SeqDesc) + @as(usize, @max(@as(u32, 1), max_batch)) * C.vocab_size * 4 + 24 * 256 + mega_bytes + hi4ScratchBytes(max_m);
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        k: Kernels,
        w: Weights,
        arena: *arena_mod.VramArena,
        max_m: u32,
        max_batch: u32,
    ) !Runner {
        const H: usize = C.hidden;
        const M: usize = max_m;
        var r: Runner = undefined;
        r.allocator = allocator;
        r.device = device;
        r.q = q;
        r.sig = sig;
        r.k = k;
        r.w = w;
        r.max_m = max_m;
        r.attn_partial = (try arena.alloc(megaAttnPartialBytes(max_batch), 256)).va;
        r.gemm_partial = (try arena.alloc(gemm_partial_bytes, 256)).va;
        r.desc_va = (try arena.alloc(@as(usize, @max(@as(u32, 1), max_batch)) * @sizeOf(abi.Hix2Lfm3SeqDesc), 256)).va;
        r.batched = false;
        r.bat_conv = false;
        r.bat_attn = false;
        r.graph_cache = .{};
        r.active_graph = null;
        r.batch_n = 0;
        r.batch_max_ctx = 0;
        r.mega_enabled = false;
        r.mega_ctas_b1 = 0;
        r.mega_ctas_batch = 0;
        r.mega_state_b1_va = 0;
        r.mega_state_batch_va = 0;
        r.mega_io_buf = null;
        r.mega_step = 0;
        r.a8_scratch = &.{};
        r.cached_desc_n = 0;
        r.cached_desc_conv = @splat(0);
        r.cached_desc_bt = @splat(0);
        r.n = (try arena.alloc(M * H * 2, 256)).va;
        r.t1 = (try arena.alloc(M * H * 2, 256)).va;
        r.bcx = (try arena.alloc(M * 3 * H * 2, 256)).va;
        r.qb = (try arena.alloc(M * H * 2, 256)).va;
        r.kb = (try arena.alloc(M * @as(usize, C.n_kv) * C.head_dim * 2, 256)).va;
        r.vb = (try arena.alloc(M * @as(usize, C.n_kv) * C.head_dim * 2, 256)).va;
        r.gate = (try arena.alloc(M * C.n_q * 2, 256)).va;
        r.qo = (try arena.alloc(M * H * 2, 256)).va;
        r.ao = (try arena.alloc(M * H * 2, 256)).va;
        r.ma = (try arena.alloc(M * C.inter * 2, 256)).va;
        r.mb = (try arena.alloc(M * C.inter * 2, 256)).va;
        r.ms = (try arena.alloc(M * C.inter * 2, 256)).va;
        r.ids = (try arena.alloc(M * 4, 256)).va;
        r.buf = arena.buf;
        r.max_batch = max_batch;
        r.logits = (try arena.alloc(@as(usize, @max(@as(u32, 1), max_batch)) * C.vocab_size * 4, 256)).va;
        r.out_tok = (try arena.alloc(@as(usize, @max(@as(u32, 1), max_batch)) * 4 + 256, 256)).va;
        r.hi4_enabled = w.has_hi4;
        r.hi4_aq = (try arena.alloc(M * (hi4_max_k / 8) * 4 + 256, 256)).va;
        r.hi4_sa = (try arena.alloc(M * (hi4_max_k / hi4_max_group) * 4 + 256, 256)).va;
        r.hi4_zp = (try arena.alloc(M * (hi4_max_k / hi4_max_group) * 4 + 256, 256)).va;
        r.hi4_esc_x = (try arena.alloc(M * hi4_max_esc_cols * 2 + 256, 256)).va;

        if (!w.has_hi4 and device.vtable.gpuInfo != null and max_batch <= abi.HIX2_LFM3_MEGA_MAX_B and
            k.decode_mega_b1 != null and k.decode_mega_b4 != null and k.decode_mega_batch != null and !a8SimEnabled())
        {
            const gpu = device.gpuInfo(q.dev_idx);
            r.is_rdna3 = gpu.gfx_target >= 110000 and gpu.gfx_target != hal.CPU_GFX_TARGET;
            const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
            const cu_count = @max(@as(u32, 1), gpu.simd_count / simd_per_cu);
            const res_b1 = hal.maxResidentCtasForKernel(gpu, 256, 0, k.decode_mega_b1.?);
            const res_b4 = hal.maxResidentCtasForKernel(gpu, 256, 0, k.decode_mega_b4.?);
            const res_batch = hal.maxResidentCtasForKernel(gpu, 256, 0, k.decode_mega_batch.?);
            var ctas_b1 = @min(@min(cu_count * 2, res_b1), mega_max_ctas);
            if (ctas_b1 >= 4) ctas_b1 = (ctas_b1 / 4) * 4;
            const ctas_batch = @min(@min(cu_count * 2, @min(res_b4, res_batch)), mega_max_ctas);
            if (ctas_b1 >= cu_count and ctas_batch >= cu_count) {
                var m_layers: [C.layers]abi.Hix2Lfm3MegaLayerDesc = undefined;
                for (0..C.layers) |li| {
                    const lw = w.layers[li];
                    const kd = C.kinds[li];
                    m_layers[li] = .{
                        .op_norm = lw.op_norm,
                        .post_op_norm = lw.post_op_norm,
                        .ffn_norm = lw.ffn_norm,
                        .post_ffn_norm = lw.post_ffn_norm,
                        .w1 = lw.w1.f16,
                        .w3 = lw.w3.f16,
                        .w2 = lw.w2.f16,
                        .in_proj = lw.in_proj.f16,
                        .conv_w = lw.conv_w,
                        .out_proj = lw.out_proj.f16,
                        .q_proj = lw.q_proj.f16,
                        .k_proj = lw.k_proj.f16,
                        .v_proj = lw.v_proj.f16,
                        .o_proj = lw.o_proj.f16,
                        .gate_proj = lw.gate_proj.f16,
                        .q_norm = lw.q_norm,
                        .k_norm = lw.k_norm,
                        .kind = switch (kd) {
                            .conv => 0,
                            .full_attn => 1,
                            .sliding_attn => 2,
                        },
                        .window = if (kd == .sliding_attn) C.sliding_window else 0,
                        .rope_angles = if (kd == .sliding_attn) C.sliding_rope_angles else C.full_rope_angles,
                        .rope_theta = if (kd == .sliding_attn) C.sliding_theta else C.full_theta,
                    };
                }
                const layers_sl = try arena.allocUpload(device, std.mem.sliceAsBytes(&m_layers), 256);
                const bctr_sl = try arena.alloc(2 * 1024, 256);
                const bgen_sl = try arena.alloc(2 * 1024, 256);
                try arena.zeroSlice(allocator, device, bctr_sl);
                try arena.zeroSlice(allocator, device, bgen_sl);
                const max_ctas_used = @max(ctas_b1, ctas_batch);
                const aval_sl = try arena.alloc(@as(usize, max_ctas_used) * @max(@as(usize, 1), max_batch) * 4, 256);
                const aidx_sl = try arena.alloc(@as(usize, max_ctas_used) * @max(@as(usize, 1), max_batch) * 4, 256);
                const io_buf = try device.allocMem(q.dev_idx, 4096, .host_pinned);
                errdefer device.freeMem(io_buf);

                const makeState = struct {
                    fn f(
                        rw: Weights,
                        rn: Runner,
                        layers_va: u64,
                        aval_va: u64,
                        aidx_va: u64,
                        out_tok_va: u64,
                        bctr_va: u64,
                        bgen_va: u64,
                        ctas: u32,
                        max_sp: u32,
                    ) abi.Hix2Lfm3MegaState {
                        return .{
                            .layers_va = layers_va,
                            .embed_va = rw.embed.va,
                            .embed_norm_va = rw.embed_norm,
                            .n_va = rn.n,
                            .t1_va = rn.t1,
                            .bcx_va = rn.bcx,
                            .qb_va = rn.qb,
                            .kb_va = rn.kb,
                            .vb_va = rn.vb,
                            .gate_va = rn.gate,
                            .qo_va = rn.qo,
                            .ao_va = rn.ao,
                            .ms_va = rn.ms,
                            .attn_partial_va = rn.attn_partial,
                            .argmax_val_va = aval_va,
                            .argmax_idx_va = aidx_va,
                            .logits_va = rn.logits,
                            .out_tok_va = out_tok_va,
                            .barrier_ctr_va = bctr_va,
                            .barrier_gen_va = bgen_va,
                            .mega_ctas = ctas,
                            .hidden = C.hidden,
                            .inter = C.inter,
                            .vocab_size = C.vocab_size,
                            .n_q = C.n_q,
                            .n_kv = C.n_kv,
                            .head_dim = C.head_dim,
                            .conv_k = C.conv_k,
                            .page_size = page_size,
                            .max_attn_splits = max_sp,
                            .eps = C.eps,
                            .pad = 0,
                        };
                    }
                }.f;

                const st_b1 = makeState(w, r, layers_sl.va, aval_sl.va, aidx_sl.va, io_buf.va, bctr_sl.va, bgen_sl.va, ctas_b1, 96);
                const st_batch = makeState(w, r, layers_sl.va, aval_sl.va, aidx_sl.va, io_buf.va, bctr_sl.va, bgen_sl.va, ctas_batch, 48);
                r.mega_state_b1_va = (try arena.allocUpload(device, std.mem.asBytes(&st_b1), 256)).va;
                r.mega_state_batch_va = (try arena.allocUpload(device, std.mem.asBytes(&st_batch), 256)).va;
                r.mega_io_buf = io_buf;
                r.mega_ctas_b1 = ctas_b1;
                r.mega_ctas_batch = ctas_batch;
                r.mega_enabled = true;
            }
        }
        return r;
    }

    pub fn deinit(self: *Runner) void {
        if (self.mega_io_buf) |b| {
            self.device.freeMem(b);
            self.mega_io_buf = null;
        }
        if (self.a8_scratch.len > 0) {
            self.allocator.free(self.a8_scratch);
            self.a8_scratch = &.{};
        }
        self.graph_cache.deinit();
    }

    pub fn sync(self: *Runner) !void {
        try self.device.submitBarrier(self.q, &.{}, self.sig);
        try self.device.waitSignal(self.q, self.sig, 30_000_000_000);
    }

    fn submit(self: *Runner, k: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
        try self.device.submitKernelEx(self.q, k, grid, block, 0, std.mem.asBytes(args), null, lfm3_pipe);
    }

    const Proj = struct { w: Mat, out: u64, n: u32 };

    /// Env-gated A8 activation simulation: round-trip `x` [m, k_cols] f16 through per-token
    /// symmetric int8 quantization in place so the existing matmul consumes dequantized values.
    fn a8SimAct(self: *Runner, x: u64, m: u32, k_cols: u32) !void {
        const elems: usize = @as(usize, m) * @as(usize, k_cols);
        if (elems == 0) return;
        if (x < self.buf.va) return error.InvalidActivation;
        const off_u64 = x - self.buf.va;
        const bytes_u64: u64 = @as(u64, @intCast(elems)) * 2;
        if (off_u64 > self.buf.size or bytes_u64 > self.buf.size - off_u64) return error.InvalidActivation;
        const off: usize = @intCast(off_u64);
        if (self.a8_scratch.len < elems) {
            const fresh = try self.allocator.alloc(f16, elems);
            if (self.a8_scratch.len > 0) self.allocator.free(self.a8_scratch);
            self.a8_scratch = fresh;
        }
        const host = self.a8_scratch[0..elems];
        try self.sync();
        try self.device.copyD2H(std.mem.sliceAsBytes(host), self.buf, off);
        a8_sim.quantizeDequantizeInPlace(f16, host, @as(usize, m), @as(usize, k_cols));
        try self.device.copyH2D(self.buf, off, std.mem.sliceAsBytes(host));
    }

    /// out_i = x * w_i^T for every projection sharing the input `x` [m, k_cols] (f16 out): one fused tiled GEMM
    /// launch for prefill-sized batches, one fused multi-segment batched GEMV below `gemm_min_m`.
    fn proj(self: *Runner, x: u64, m: u32, k_cols: u32, ps: []const Proj) !void {
        if (a8SimEnabled()) try self.a8SimAct(x, m, k_cols);
        var all_hi4 = ps.len != 0;
        var any_hi4 = false;
        for (ps) |p| {
            if (p.w.hi4 != null) any_hi4 = true else all_hi4 = false;
        }
        if (any_hi4) {
            if (!all_hi4) return error.MixedHi4F16Projection;
            return self.projHi4(x, m, k_cols, ps);
        }
        if (m < gemm_min_m) {
            var segs: [abi.HIX2_BATCHED_DENSE_MAX_SEGS]abi.Hix2BatchedDenseSeg = undefined;
            for (ps, 0..) |p, i| segs[i] = .{ .x_va = x, .w_va = p.w.f16, .w_scale_va = 0, .out_va = p.out, .n_rows = p.n, .ldx = k_cols, .ldo = p.n, .out_f32 = 0 };
            return self.multi(m, k_cols, segs[0..ps.len]);
        }
        var segs: [abi.HIX2_PREFILL_MAX_GEMM_SEG]abi.Hix2DenseGemmSeg = undefined;
        for (ps, 0..) |p, i| segs[i] = .{ .x_va = x, .w_va = p.w.f16, .out_va = p.out, .g_begin = 0, .g_end = 0, .n_rows = p.n, .ldx = k_cols, .ldo = p.n, .out_f32 = 0 };
        _ = try dense_gemm.submitExWithSplitK(
            self.device,
            self.q,
            self.q.dev_idx,
            self.k.gemm,
            m,
            k_cols,
            segs[0..ps.len],
            false,
            .{ .va = self.gemm_partial, .bytes = gemm_partial_bytes },
            null,
            lfm3_pipe,
        );
    }

    fn projHi4(self: *Runner, x: u64, m: u32, k_cols: u32, ps: []const Proj) !void {
        const first = ps[0].w.hi4.?;
        var shared = first.n_esc_cols == 0 and first.n_esc_rows == 0;
        for (ps) |p| {
            const h = p.w.hi4.?;
            if (h.k != k_cols or h.k != first.k or h.group != first.group or h.signs != first.signs or
                h.n_esc_cols != 0 or h.n_esc_rows != 0) shared = false;
        }
        if (shared) {
            try self.hi4ActQuant(x, m, k_cols, first, 0);
            for (ps) |p| try self.hi4Matmul(p.w.hi4.?, p.out, m, p.n, k_cols, 0);
            return;
        }
        for (ps) |p| {
            const h = p.w.hi4.?;
            if (h.k != k_cols or h.rows != p.n) return error.InvalidHi4Shape;
            const esc_x = if (h.n_esc_cols != 0) self.hi4_esc_x else 0;
            try self.hi4ActQuant(x, m, k_cols, h, esc_x);
            try self.hi4Matmul(h, p.out, m, p.n, k_cols, esc_x);
            if (h.n_esc_rows != 0) try self.hi4EscRows(h, p.out, m, p.n, k_cols);
        }
    }

    fn hi4ActQuant(self: *Runner, x: u64, m: u32, k_cols: u32, h: Hi4Mat, esc_x: u64) !void {
        const act = self.k.hi4_act_quant orelse return error.MissingHi4Kernels;
        if (m == 0 or k_cols == 0 or k_cols % 128 != 0 or h.k != k_cols) return error.InvalidHi4Shape;
        if (h.n_esc_cols != 0 and esc_x == 0) return error.InvalidHi4Shape;
        const args = Hi4ActQuantArgs{
            .x_va = x,
            .signs_va = h.signs,
            .aq_va = self.hi4_aq,
            .sa_va = self.hi4_sa,
            .zp_va = self.hi4_zp,
            .m_tokens = m,
            .k_cols = k_cols,
            .n_blocks = k_cols / 128,
            .group = h.group,
            .qad = 0,
            .n_esc_cols = h.n_esc_cols,
            .pad0 = 0,
            .pad1 = 0,
            .esc_cols_va = h.esc_cols,
            .esc_x_va = esc_x,
        };
        try self.submit(act, .{ k_cols / 128, m, 1 }, .{ 32, 1, 1 }, &args);
    }

    fn hi4Matmul(self: *Runner, h: Hi4Mat, out: u64, m: u32, n_rows: u32, k_cols: u32, esc_x: u64) !void {
        if (h.n_esc_cols == 0 and h.n_esc_rows == 0) {
            if (m <= 8 and self.k.hi4_gemv != null)
                return self.hi4Gemv(h, out, m, n_rows, k_cols);
            if (m >= 64 and h.group == 32 and self.k.hi4_gemm_kir != null)
                return self.hi4GemmKir(h, out, m, n_rows, k_cols);
            if (m > 8 and self.k.hi4_gemm_rows != null)
                return self.hi4GemmRows(h, out, m, n_rows, k_cols);
        }
        return self.hi4Gemm(h, out, m, n_rows, k_cols, esc_x);
    }

    fn hi4GemmKir(self: *Runner, h: Hi4Mat, out: u64, m: u32, n_rows: u32, k_cols: u32) !void {
        const kern = self.k.hi4_gemm_kir orelse return error.MissingHi4Kernels;
        if (h.rows != n_rows or h.k != k_cols) return error.InvalidHi4Shape;
        const args = Hi4GemvArgs{
            .wq_va = h.wq,
            .s1_va = h.s1,
            .s2_va = h.s2,
            .sumq_va = h.sumq,
            .aq_va = self.hi4_aq,
            .sa_va = self.hi4_sa,
            .zp_va = self.hi4_zp,
            .out_va = out,
            .m_tokens = m,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .ldo = n_rows,
            .group = h.group,
            .out_f32 = 0,
            .pad0 = 0,
            .pad1 = 0,
        };
        try self.submit(kern, .{ (n_rows + 127) / 128, (m + 63) / 64, 1 }, .{ 256, 1, 1 }, &args);
    }

    fn hi4GemmRows(self: *Runner, h: Hi4Mat, out: u64, m: u32, n_rows: u32, k_cols: u32) !void {
        const kern = self.k.hi4_gemm_rows orelse return error.MissingHi4Kernels;
        if (h.rows != n_rows or h.k != k_cols) return error.InvalidHi4Shape;
        const args = Hi4GemvArgs{
            .wq_va = h.wq,
            .s1_va = h.s1,
            .s2_va = h.s2,
            .sumq_va = h.sumq,
            .aq_va = self.hi4_aq,
            .sa_va = self.hi4_sa,
            .zp_va = self.hi4_zp,
            .out_va = out,
            .m_tokens = m,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .ldo = n_rows,
            .group = h.group,
            .out_f32 = 0,
            .pad0 = 0,
            .pad1 = 0,
        };
        try self.submit(kern, .{ (n_rows + 7) / 8, (m + 31) / 32, 1 }, .{ 256, 1, 1 }, &args);
    }

    fn hi4Gemv(self: *Runner, h: Hi4Mat, out: u64, m: u32, n_rows: u32, k_cols: u32) !void {
        const kern = self.k.hi4_gemv orelse return error.MissingHi4Kernels;
        if (h.rows != n_rows or h.k != k_cols) return error.InvalidHi4Shape;
        const args = Hi4GemvArgs{
            .wq_va = h.wq,
            .s1_va = h.s1,
            .s2_va = h.s2,
            .sumq_va = h.sumq,
            .aq_va = self.hi4_aq,
            .sa_va = self.hi4_sa,
            .zp_va = self.hi4_zp,
            .out_va = out,
            .m_tokens = m,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .ldo = n_rows,
            .group = h.group,
            .out_f32 = 0,
            .pad0 = 0,
            .pad1 = 0,
        };
        try self.submit(kern, .{ (n_rows + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, &args);
    }

    fn hi4Gemm(self: *Runner, h: Hi4Mat, out: u64, m: u32, n_rows: u32, k_cols: u32, esc_x: u64) !void {
        const kern = self.k.hi4_gemm orelse return error.MissingHi4Kernels;
        if (h.rows != n_rows or h.k != k_cols) return error.InvalidHi4Shape;
        const args = Hi4GemmArgs{
            .wq_va = h.wq,
            .s1_va = h.s1,
            .s2_va = h.s2,
            .sumq_va = h.sumq,
            .aq_va = self.hi4_aq,
            .sa_va = self.hi4_sa,
            .zp_va = self.hi4_zp,
            .out_va = out,
            .esc_x_va = esc_x,
            .esc_w8_va = if (h.n_esc_cols != 0) h.esc_col_w8 else 0,
            .esc_scale_va = if (h.n_esc_cols != 0) h.esc_scale else 0,
            .m_tokens = m,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .ldo = n_rows,
            .out_f32 = 0,
            .group = h.group,
            .n_esc_cols = h.n_esc_cols,
            .pad = 0,
        };
        try self.submit(kern, .{ (n_rows + 31) / 32, (m + 31) / 32, 1 }, .{ 256, 1, 1 }, &args);
    }

    fn hi4EscRows(self: *Runner, h: Hi4Mat, out: u64, m: u32, n_rows: u32, k_cols: u32) !void {
        const kern = self.k.hi4_esc_rows_gemm orelse return error.MissingHi4Kernels;
        const args = Hi4EscRowsGemmArgs{
            .esc_rows_va = h.esc_rows,
            .esc_w8_va = h.esc_w8,
            .esc_sumq_va = h.esc_sumq,
            .s1_va = h.s1,
            .s2_va = h.s2,
            .aq_va = self.hi4_aq,
            .sa_va = self.hi4_sa,
            .zp_va = self.hi4_zp,
            .out_va = out,
            .m_tokens = m,
            .n_esc_rows = h.n_esc_rows,
            .n_rows = n_rows,
            .k_cols = k_cols,
            .ldo = n_rows,
            .out_f32 = 0,
            .group = h.group,
            .pad = 0,
        };
        try self.submit(kern, .{ (h.n_esc_rows + 31) / 32, (m + 31) / 32, 1 }, .{ 256, 1, 1 }, &args);
    }

    fn multi(self: *Runner, m: u32, k_cols: u32, segs: []const abi.Hix2BatchedDenseSeg) !void {
        var args: abi.Hix2BatchedDenseMultiArgs = std.mem.zeroes(abi.Hix2BatchedDenseMultiArgs);
        args.num_segs = @intCast(segs.len);
        args.m_batch = m;
        args.k_cols = k_cols;
        args.use_slc = 1;
        var tiles: u32 = 0;
        var fp16_only = true;
        for (segs, 0..) |sg, i| {
            args.segs[i] = sg;
            tiles += (sg.n_rows + 3) / 4;
            if (sg.w_scale_va != 0) fp16_only = false;
        }
        if (m == 1 and fp16_only) {
            try self.submit(self.k.gemv_f16_multi, .{ tiles, 1, 1 }, .{ 128, 1, 1 }, &args);
            return;
        }
        const batch_tiles = (m + abi.HIX2_MAX_BATCH_DECODE - 1) / abi.HIX2_MAX_BATCH_DECODE;
        try self.submit(self.k.dense_multi, .{ tiles, batch_tiles, 1 }, .{ 128, 1, 1 }, &args);
    }

    /// out = (resid ? resid : 0) + rmsnorm(x) * w ; resid may equal out.
    fn rms(self: *Runner, x: u64, w: u64, resid: u64, out: u64, m: u32) !void {
        const args = abi.Hix2Lfm3RmsNormArgs{ .x_va = x, .w_va = w, .resid_va = resid, .out_va = out, .hidden = C.hidden, .eps = C.eps };
        try self.submit(self.k.rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, &args);
    }

    /// resid += rmsnorm(x) * w_post; out_next = rmsnorm(resid) * w_next.
    fn postAddRms(self: *Runner, x: u64, w_post: u64, resid: u64, w_next: u64, out_next: u64, m: u32) !void {
        const args = abi.Hix2Lfm3PostAddRmsNormArgs{
            .x_va = x,
            .w_post_va = w_post,
            .resid_va = resid,
            .w_next_va = w_next,
            .out_next_va = out_next,
            .hidden = C.hidden,
            .eps = C.eps,
        };
        try self.submit(self.k.post_add_rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, &args);
    }

    fn convLayer(self: *Runner, refs: []const SeqRef, li: usize, h: u64, m: u32, normed_in: bool, next_norm: u64) !void {
        const l = &self.w.layers[li];
        if (!normed_in) try self.rms(h, l.op_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{.{ .w = l.in_proj, .out = self.bcx, .n = 3 * C.hidden }});
        if (self.bat_conv) {
            const ca = abi.Hix2Lfm3ShortConvArgs{ .bcx_va = self.bcx, .w_va = l.conv_w, .state_va = 0, .out_va = self.t1, .hidden = C.hidden, .m_tokens = 1, .ksize = C.conv_k, .update_state = 1, .desc_va = self.desc_va, .layer = @intCast(li), .pad = 0 };
            try self.submit(self.k.short_conv, .{ (C.hidden + 127) / 128, self.batch_n, 1 }, .{ 128, 1, 1 }, &ca);
        }
        var row: u64 = 0;
        for (if (self.bat_conv) refs[0..0] else refs) |r| {
            const ca = abi.Hix2Lfm3ShortConvArgs{
                .bcx_va = self.bcx + row * 3 * C.hidden * 2,
                .w_va = l.conv_w,
                .state_va = r.st.conv[li].va,
                .out_va = self.t1 + row * C.hidden * 2,
                .hidden = C.hidden,
                .m_tokens = r.rows,
                .ksize = C.conv_k,
                .update_state = 1,
                .desc_va = 0,
                .layer = 0,
                .pad = 0,
            };
            const tile_y: u32 = if (r.rows > 1) (r.rows + 63) / 64 else 1;
            try self.submit(self.k.short_conv, .{ (C.hidden + 127) / 128, tile_y, 1 }, .{ 128, 1, 1 }, &ca);
            row += r.rows;
        }
        try self.proj(self.t1, m, C.hidden, &.{.{ .w = l.out_proj, .out = self.ao, .n = C.hidden }});
        if (next_norm != 0) {
            try self.postAddRms(self.ao, l.post_op_norm, h, next_norm, self.n, m);
        } else {
            try self.rms(self.ao, l.post_op_norm, h, h, m);
        }
    }

    fn attnLayer(self: *Runner, refs: []const SeqRef, li: usize, h: u64, m: u32, normed_in: bool, next_norm: u64) !void {
        const l = &self.w.layers[li];
        const sliding = C.kinds[li] == .sliding_attn;
        const qd: u32 = C.n_q * C.head_dim;
        const kd: u32 = C.n_kv * C.head_dim;
        if (!normed_in) try self.rms(h, l.op_norm, 0, self.n, m);
        try self.proj(self.n, m, C.hidden, &.{
            .{ .w = l.q_proj, .out = self.qb, .n = qd },
            .{ .w = l.k_proj, .out = self.kb, .n = kd },
            .{ .w = l.v_proj, .out = self.vb, .n = kd },
            .{ .w = l.gate_proj, .out = self.gate, .n = C.n_q },
        });
        if (self.bat_attn) {
            const n = self.batch_n;
            const pa = abi.Hix2Lfm3QkPrepArgs{
                .q_va = self.qb,
                .k_va = self.kb,
                .v_va = self.vb,
                .q_norm_w_va = l.q_norm,
                .k_norm_w_va = l.k_norm,
                .q_out_va = self.qo,
                .k_cache_va = 0,
                .v_cache_va = 0,
                .block_table_va = 0,
                .page_size = page_size,
                .start_pos = 0,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
                .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
                .eps = C.eps,
                .desc_va = self.desc_va,
                .layer = @intCast(li),
                .pad = 0,
            };
            try self.submit(self.k.qk_prep, .{ n, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, &pa);
            const span = if (sliding) @min(self.batch_max_ctx, C.sliding_window) else self.batch_max_ctx;
            const n_splits = std.math.clamp((span + attn_split_keys - 1) / attn_split_keys, 1, max_attn_splits);
            const aa = abi.Hix2Lfm3AttnArgs{
                .q_va = self.qo,
                .k_cache_va = 0,
                .v_cache_va = 0,
                .gate_va = self.gate,
                .out_va = self.ao,
                .block_table_va = 0,
                .page_size = page_size,
                .start_pos = 0,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .window = if (sliding) C.sliding_window else 0,
                .m_tokens = n,
                .n_splits = n_splits,
                .partial_va = if (n_splits == 1) 0 else self.attn_partial,
                .desc_va = self.desc_va,
                .layer = @intCast(li),
                .pad = 0,
            };
            const group = C.n_q / C.n_kv;
            try self.submit(self.k.attn_split, .{ aa.n_splits, C.n_kv, n }, .{ 32 * group, 1, 1 }, &aa);
            if (n_splits > 1) {
                try self.submit(self.k.attn_combine, .{ n, C.n_q, 1 }, .{ 32, 1, 1 }, &aa);
            }
        }
        var row: u64 = 0;
        for (if (self.bat_attn) refs[0..0] else refs) |r| {
            const pa = abi.Hix2Lfm3QkPrepArgs{
                .q_va = self.qb + row * qd * 2,
                .k_va = self.kb + row * kd * 2,
                .v_va = self.vb + row * kd * 2,
                .q_norm_w_va = l.q_norm,
                .k_norm_w_va = l.k_norm,
                .q_out_va = self.qo + row * qd * 2,
                .k_cache_va = r.st.k_cache[li],
                .v_cache_va = r.st.v_cache[li],
                .block_table_va = r.st.block_table,
                .page_size = page_size,
                .start_pos = r.start_pos,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
                .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
                .eps = C.eps,
                .desc_va = 0,
                .layer = 0,
                .pad = 0,
            };
            try self.submit(self.k.qk_prep, .{ r.rows, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, &pa);
            if (self.active_graph) |g| try g.recordPatch(0, @offsetOf(abi.Hix2Lfm3QkPrepArgs, "start_pos"), .pos_u32);
            const aa = abi.Hix2Lfm3AttnArgs{
                .q_va = self.qo + row * qd * 2,
                .k_cache_va = r.st.k_cache[li],
                .v_cache_va = r.st.v_cache[li],
                .gate_va = self.gate + row * C.n_q * 2,
                .out_va = self.ao + row * qd * 2,
                .block_table_va = r.st.block_table,
                .page_size = page_size,
                .start_pos = r.start_pos,
                .n_q = C.n_q,
                .n_kv = C.n_kv,
                .head_dim = C.head_dim,
                .window = if (sliding) C.sliding_window else 0,
                .m_tokens = r.rows,
                .n_splits = 0,
                .partial_va = self.attn_partial,
                .desc_va = 0,
                .layer = 0,
                .pad = 0,
            };
            try launchAttnImpl(self.device, self.q, self.k, aa, null, lfm3_pipe, self.active_graph);
            row += r.rows;
        }
        try self.proj(self.ao, m, qd, &.{.{ .w = l.o_proj, .out = self.t1, .n = C.hidden }});
        if (next_norm != 0) {
            try self.postAddRms(self.t1, l.post_op_norm, h, next_norm, self.n, m);
        } else {
            try self.rms(self.t1, l.post_op_norm, h, h, m);
        }
    }

    fn mlp(self: *Runner, li: usize, h: u64, m: u32, normed_in: bool, next_norm: u64) !void {
        const l = &self.w.layers[li];
        if (!normed_in) try self.rms(h, l.ffn_norm, 0, self.n, m);
        if (!self.w.has_hi4 and self.k.mlp_swiglu_gemm != null and m >= gemm_min_m and m <= 512 and !a8SimEnabled()) {
            const ntm = (m + 63) / 64;
            const ntn = (C.inter + 63) / 64;
            const ga = abi.Hix2Lfm3MlpSwigluGemmArgs{
                .x_va = self.n,
                .w1_va = l.w1.f16,
                .w3_va = l.w3.f16,
                .out_va = self.ms,
                .m_tokens = m,
                .n_rows = C.inter,
                .k_cols = C.hidden,
                .pad = 0,
            };
            try self.submit(self.k.mlp_swiglu_gemm.?, .{ ntm * ntn, 1, 1 }, .{ 128, 1, 1 }, &ga);
        } else {
            try self.proj(self.n, m, C.hidden, &.{
                .{ .w = l.w1, .out = self.ma, .n = C.inter },
                .{ .w = l.w3, .out = self.mb, .n = C.inter },
            });
            const total: u64 = @as(u64, m) * C.inter;
            const sa = abi.Hix2Lfm3SwigluArgs{ .a_va = self.ma, .b_va = self.mb, .out_va = self.ms, .n = total };
            try self.submit(self.k.swiglu, .{ @intCast((total + 255) / 256), 1, 1 }, .{ 256, 1, 1 }, &sa);
        }
        try self.proj(self.ms, m, C.inter, &.{.{ .w = l.w2, .out = self.t1, .n = C.hidden }});
        if (next_norm != 0) {
            try self.postAddRms(self.t1, l.post_ffn_norm, h, next_norm, self.n, m);
        } else {
            try self.rms(self.t1, l.post_ffn_norm, h, h, m);
        }
    }

    fn ensureSeqDescs(self: *Runner, refs: []const SeqRef) !void {
        var dirty = (self.cached_desc_n != refs.len);
        if (!dirty) {
            for (refs, 0..) |r, i| {
                if (self.cached_desc_conv[i] != r.st.conv_all.va or self.cached_desc_bt[i] != r.st.block_table) {
                    dirty = true;
                    break;
                }
            }
        }
        if (!dirty) return;
        var descs: [abi.HIX2_LFM3_MEGA_MAX_B]abi.Hix2Lfm3SeqDesc = undefined;
        for (refs, 0..) |r, i| {
            var d: abi.Hix2Lfm3SeqDesc = std.mem.zeroes(abi.Hix2Lfm3SeqDesc);
            for (0..C.layers) |li| {
                d.conv_state[li] = if (C.kinds[li] == .conv) r.st.conv[li].va else 0;
                d.k_cache[li] = r.st.k_cache[li];
                d.v_cache[li] = r.st.v_cache[li];
            }
            d.block_table = r.st.block_table;
            d.start_pos = r.start_pos;
            descs[i] = d;
            self.cached_desc_conv[i] = r.st.conv_all.va;
            self.cached_desc_bt[i] = r.st.block_table;
        }
        self.cached_desc_n = refs.len;
        try self.device.copyH2D(self.buf, @intCast(self.desc_va - self.buf.va), std.mem.sliceAsBytes(descs[0..refs.len]));
    }

    fn submitMegaDecode(
        self: *Runner,
        refs: []const SeqRef,
        h: u64,
        in_toks: []const u32,
        embed_mask: u32,
        do_head: u32,
        update_state: u32,
    ) !void {
        try self.ensureSeqDescs(refs);
        const slot = self.mega_step & 1;
        self.mega_step +%= 1;
        var args = abi.Hix2Lfm3DecodeMegaArgs{
            .state_va = if (refs.len == 1) self.mega_state_b1_va else self.mega_state_batch_va,
            .seq_desc_va = self.desc_va,
            .h_va = h,
            .batch_n = @intCast(refs.len),
            .embed_mask = embed_mask,
            .do_head = do_head,
            .update_state = update_state,
            .barrier_slot = slot,
            .pad = 0,
            .in_tok = @splat(0),
            .start_pos = @splat(0),
        };
        for (refs, 0..) |r, i| {
            args.start_pos[i] = r.start_pos;
            if (i < in_toks.len) args.in_tok[i] = in_toks[i];
        }
        const kern = (if (refs.len == 1) self.k.decode_mega_b1 else if (refs.len <= 4) self.k.decode_mega_b4 else self.k.decode_mega_batch).?;
        const ctas = if (refs.len == 1) self.mega_ctas_b1 else self.mega_ctas_batch;
        try self.submit(kern, .{ ctas, 1, 1 }, .{ 256, 1, 1 }, &args);
    }

    /// Runs a complete decode step (optional embed + 24L + final_norm + lm_head + sampling) in the megakernel.
    pub fn decodeMegaStep(
        self: *Runner,
        refs: []const SeqRef,
        h: u64,
        in_toks: []const u32,
        embed_mask: u32,
        sps: []const util.sampling.SamplingParams,
        rand_u01: []const f32,
        out_toks: []u32,
    ) !void {
        const n = refs.len;
        std.debug.assert(self.mega_enabled and n >= 1 and n <= abi.HIX2_LFM3_MEGA_MAX_B and sps.len == n and rand_u01.len == n and out_toks.len == n);
        var all_greedy = true;
        for (sps) |sp| {
            if (sp.temperature > 0.0) {
                all_greedy = false;
                break;
            }
        }
        const do_head: u32 = if (all_greedy) 1 else 2;
        try self.submitMegaDecode(refs, h, in_toks, embed_mask, do_head, 1);
        if (all_greedy) {
            try self.sync();
            const io_buf = self.mega_io_buf.?;
            if (io_buf.host_ptr) |hp| {
                asm volatile ("lfence" ::: .{ .memory = true });
                @memcpy(std.mem.sliceAsBytes(out_toks), hp[0 .. n * 4]);
            } else {
                try self.device.copyD2H(std.mem.sliceAsBytes(out_toks), io_buf, 0);
            }
            return;
        }
        const ba = abi.Hix2BatchedSoftcapArgmaxArgs{ .logits_va = self.logits, .out_tok_va = self.out_tok, .m_batch = @intCast(n), .vocab_size = C.vocab_size, .softcap = 0.0, .pad = 0 };
        try self.submit(self.k.argmax_rows, .{ @intCast(n), 1, 1 }, .{ 256, 1, 1 }, &ba);
        for (sps, 0..) |sp, i| {
            if (sp.temperature <= 0.0) continue;
            const a = abi.Hix2SampleLogitsArgs{
                .logits_va = self.logits + @as(u64, i) * C.vocab_size * 4,
                .out_tok_va = self.out_tok + @as(u64, i) * 4,
                .vocab_size = C.vocab_size,
                .top_k = sp.top_k,
                .softcap = 0.0,
                .temperature = sp.temperature,
                .top_p = sp.top_p,
                .rand_u01 = rand_u01[i],
            };
            try self.submit(self.k.sample, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &a);
        }
        try self.sync();
        try self.device.copyD2H(std.mem.sliceAsBytes(out_toks), self.buf, @intCast(self.out_tok - self.buf.va));
    }

    /// Queues all layers over the rows of `h` without trailing sync (unless `obs != null`).
    /// Call `sync()` or `sampleRows()` afterward before reading results on host.
    pub fn forwardBatchAsync(self: *Runner, refs: []const SeqRef, h: u64, obs: ?Observer) !void {
        var m: u32 = 0;
        var all_decode = refs.len >= 2 and refs.len <= @min(self.max_batch, 16);
        var all_rows_one = refs.len >= 1 and refs.len <= @min(self.max_batch, abi.HIX2_LFM3_MEGA_MAX_B);
        for (refs) |r| {
            m += r.rows;
            if (r.rows != 1) {
                all_decode = false;
                all_rows_one = false;
            }
        }
        std.debug.assert(m <= self.max_m);
        self.batched = all_decode;
        self.bat_conv = all_decode;
        self.bat_attn = all_decode;

        const a8_on = a8SimEnabled();
        if (obs == null and self.mega_enabled and all_rows_one and !a8_on) {
            try self.submitMegaDecode(refs, h, &.{}, 0, 0, 1);
            return;
        }

        const use_graph = (obs == null) and (refs.len == 1 and refs[0].rows == 1) and !a8_on;
        var graph_entry: ?*Lfm3GraphCache.Entry = null;
        var capturing = false;
        if (use_graph) {
            const r0 = refs[0];
            const ctx = r0.start_pos + 1;
            const full_splits = std.math.clamp((ctx + attn_split_keys - 1) / attn_split_keys, 1, max_attn_splits);
            const sl_span = @min(ctx, C.sliding_window);
            const sliding_splits = std.math.clamp((sl_span + attn_split_keys - 1) / attn_split_keys, 1, max_attn_splits);
            const gkey = Lfm3GraphKey{
                .block_table = r0.st.block_table,
                .conv_all_va = r0.st.conv_all.va,
                .h_va = h,
                .full_splits = full_splits,
                .sliding_splits = sliding_splits,
            };
            var hit = false;
            const ent = try self.graph_cache.acquire(self.allocator, self.device, self.q.dev_idx, gkey, &hit);
            graph_entry = ent;
            if (hit) {
                const pos_arr = [_]u32{r0.start_pos};
                ent.graph.applyPatches(&pos_arr, &.{0.0});
                try self.device.replayGraph(self.q, &ent.graph, null);
                return;
            }
            try self.device.beginGraphCapture(self.q, &ent.graph);
            capturing = true;
            self.active_graph = &ent.graph;
        }
        errdefer if (capturing) {
            self.active_graph = null;
            self.device.endGraphCapture(self.q) catch {};
            if (graph_entry) |ent| self.graph_cache.invalidate(ent);
        };

        if (self.batched) {
            var descs: [16]abi.Hix2Lfm3SeqDesc = undefined;
            var max_ctx: u32 = 0;
            for (refs, 0..) |r, i| {
                var d: abi.Hix2Lfm3SeqDesc = std.mem.zeroes(abi.Hix2Lfm3SeqDesc);
                for (0..C.layers) |li| {
                    d.conv_state[li] = if (C.kinds[li] == .conv) r.st.conv[li].va else 0;
                    d.k_cache[li] = r.st.k_cache[li];
                    d.v_cache[li] = r.st.v_cache[li];
                }
                d.block_table = r.st.block_table;
                d.start_pos = r.start_pos;
                descs[i] = d;
                max_ctx = @max(max_ctx, r.start_pos + 1);
            }
            self.batch_n = @intCast(refs.len);
            self.batch_max_ctx = max_ctx;
            try self.device.copyH2D(self.buf, @intCast(self.desc_va - self.buf.va), std.mem.sliceAsBytes(descs[0..refs.len]));
        }
        const fuse_norms = (obs == null);
        if (fuse_norms) {
            try self.rms(h, self.w.layers[0].op_norm, 0, self.n, m);
        }
        for (0..C.layers) |li| {
            const ffn_w = if (fuse_norms) self.w.layers[li].ffn_norm else 0;
            const next_op_w = if (fuse_norms and li + 1 < C.layers) self.w.layers[li + 1].op_norm else 0;
            switch (C.kinds[li]) {
                .conv => try self.convLayer(refs, li, h, m, fuse_norms, ffn_w),
                .full_attn, .sliding_attn => try self.attnLayer(refs, li, h, m, fuse_norms, ffn_w),
            }
            try self.mlp(li, h, m, fuse_norms, next_op_w);
            if (obs) |o| {
                try self.sync();
                try o.on_layer(o.ctx, @intCast(li), h, m);
            }
        }
        if (capturing) {
            self.active_graph = null;
            try self.device.endGraphCapture(self.q);
            capturing = false;
            try self.device.replayGraph(self.q, &graph_entry.?.graph, null);
        }
    }

    /// Runs all layers over the rows of `h` ([sum(rows), hidden] f16, updated in place). Row blocks follow `refs`
    /// in order: a prefill chunk of one sequence, or one decode row per sequence.
    pub fn forwardBatch(self: *Runner, refs: []const SeqRef, h: u64, obs: ?Observer) !void {
        try self.forwardBatchAsync(refs, h, obs);
        if (obs == null) try self.sync();
    }

    pub fn layerWeightBytes() usize {
        var total: usize = 0;
        const h: usize = C.hidden;
        const it: usize = C.inter;
        const qd: usize = @as(usize, C.n_q) * C.head_dim;
        const kd: usize = @as(usize, C.n_kv) * C.head_dim;
        for (C.kinds) |kd_kind| {
            total += (3 * it * h + 4 * h) * 2;
            total += switch (kd_kind) {
                .conv => (3 * h * h + h * C.conv_k + h * h) * 2,
                .full_attn, .sliding_attn => (qd * h + 2 * kd * h + h * qd + @as(usize, C.n_q) * h + 2 * C.head_dim) * 2,
            };
        }
        return total;
    }

    /// Synced per-op breakdown of 1 decode step at `pos` + `lm_head` (`hix2 bench lfm3 --profile`).
    pub fn profileDecode(self: *Runner, st: *const SeqState, h: u64, pos: u32, out: *std.Io.Writer) !void {
        const ref = [_]SeqRef{.{ .st = st, .start_pos = pos, .rows = 1 }};
        const dt = struct {
            fn f(r: *Runner, t0: u64) !f64 {
                try r.sync();
                return @as(f64, @floatFromInt(nowNs() - t0)) / 1.0e6;
            }
        }.f;
        var rms_ms: f64 = 0;
        var op_gemv_ms: f64 = 0;
        var mlp_gemv_ms: f64 = 0;
        var conv_ms: f64 = 0;
        var qk_ms: f64 = 0;
        var attn_ms: f64 = 0;
        var swiglu_ms: f64 = 0;
        for (0..C.layers) |li| {
            const l = &self.w.layers[li];
            var t0 = nowNs();
            try self.rms(h, l.op_norm, 0, self.n, 1);
            rms_ms += try dt(self, t0);
            switch (C.kinds[li]) {
                .conv => {
                    t0 = nowNs();
                    try self.proj(self.n, 1, C.hidden, &.{.{ .w = l.in_proj, .out = self.bcx, .n = 3 * C.hidden }});
                    op_gemv_ms += try dt(self, t0);
                    t0 = nowNs();
                    const ca = abi.Hix2Lfm3ShortConvArgs{ .bcx_va = self.bcx, .w_va = l.conv_w, .state_va = st.conv[li].va, .out_va = self.t1, .hidden = C.hidden, .m_tokens = 1, .ksize = C.conv_k, .update_state = 0, .desc_va = 0, .layer = 0, .pad = 0 };
                    try self.device.submitKernel(self.q, self.k.short_conv, .{ (C.hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ca), null);
                    conv_ms += try dt(self, t0);
                    t0 = nowNs();
                    try self.proj(self.t1, 1, C.hidden, &.{.{ .w = l.out_proj, .out = self.ao, .n = C.hidden }});
                    op_gemv_ms += try dt(self, t0);
                },
                .full_attn, .sliding_attn => {
                    const sliding = C.kinds[li] == .sliding_attn;
                    const qd: u32 = C.n_q * C.head_dim;
                    const kd: u32 = C.n_kv * C.head_dim;
                    t0 = nowNs();
                    try self.proj(self.n, 1, C.hidden, &.{
                        .{ .w = l.q_proj, .out = self.qb, .n = qd },
                        .{ .w = l.k_proj, .out = self.kb, .n = kd },
                        .{ .w = l.v_proj, .out = self.vb, .n = kd },
                        .{ .w = l.gate_proj, .out = self.gate, .n = C.n_q },
                    });
                    op_gemv_ms += try dt(self, t0);
                    t0 = nowNs();
                    const pa = abi.Hix2Lfm3QkPrepArgs{
                        .q_va = self.qb,
                        .k_va = self.kb,
                        .v_va = self.vb,
                        .q_norm_w_va = l.q_norm,
                        .k_norm_w_va = l.k_norm,
                        .q_out_va = self.qo,
                        .k_cache_va = st.k_cache[li],
                        .v_cache_va = st.v_cache[li],
                        .block_table_va = st.block_table,
                        .page_size = page_size,
                        .start_pos = pos,
                        .n_q = C.n_q,
                        .n_kv = C.n_kv,
                        .head_dim = C.head_dim,
                        .rope_angles = if (sliding) C.sliding_rope_angles else C.full_rope_angles,
                        .rope_theta = if (sliding) C.sliding_theta else C.full_theta,
                        .eps = C.eps,
                        .desc_va = 0,
                        .layer = 0,
                        .pad = 0,
                    };
                    try self.device.submitKernel(self.q, self.k.qk_prep, .{ 1, C.n_q + 2 * C.n_kv, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&pa), null);
                    qk_ms += try dt(self, t0);
                    t0 = nowNs();
                    const aa = abi.Hix2Lfm3AttnArgs{
                        .q_va = self.qo,
                        .k_cache_va = st.k_cache[li],
                        .v_cache_va = st.v_cache[li],
                        .gate_va = self.gate,
                        .out_va = self.ao,
                        .block_table_va = st.block_table,
                        .page_size = page_size,
                        .start_pos = pos,
                        .n_q = C.n_q,
                        .n_kv = C.n_kv,
                        .head_dim = C.head_dim,
                        .window = if (sliding) C.sliding_window else 0,
                        .m_tokens = 1,
                        .n_splits = 0,
                        .partial_va = self.attn_partial,
                        .desc_va = 0,
                        .layer = 0,
                        .pad = 0,
                    };
                    try launchAttn(self.device, self.q, self.k, aa, null);
                    attn_ms += try dt(self, t0);
                    t0 = nowNs();
                    try self.proj(self.ao, 1, qd, &.{.{ .w = l.o_proj, .out = self.t1, .n = C.hidden }});
                    op_gemv_ms += try dt(self, t0);
                },
            }
            const op_out = if (C.kinds[li] == .conv) self.ao else self.t1;
            t0 = nowNs();
            try self.rms(op_out, l.post_op_norm, h, h, 1);
            rms_ms += try dt(self, t0);
            t0 = nowNs();
            try self.rms(h, l.ffn_norm, 0, self.n, 1);
            rms_ms += try dt(self, t0);
            t0 = nowNs();
            try self.proj(self.n, 1, C.hidden, &.{ .{ .w = l.w1, .out = self.ma, .n = C.inter }, .{ .w = l.w3, .out = self.mb, .n = C.inter } });
            mlp_gemv_ms += try dt(self, t0);
            t0 = nowNs();
            const sa = abi.Hix2Lfm3SwigluArgs{ .a_va = self.ma, .b_va = self.mb, .out_va = self.ms, .n = C.inter };
            try self.device.submitKernel(self.q, self.k.swiglu, .{ (C.inter + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), null);
            swiglu_ms += try dt(self, t0);
            t0 = nowNs();
            try self.proj(self.ms, 1, C.inter, &.{.{ .w = l.w2, .out = self.t1, .n = C.hidden }});
            mlp_gemv_ms += try dt(self, t0);
            t0 = nowNs();
            try self.rms(self.t1, l.post_ffn_norm, h, h, 1);
            rms_ms += try dt(self, t0);
        }
        const t_lm0 = nowNs();
        var sp_tok: [1]u32 = undefined;
        try self.sampleRows(h, &.{.{}}, &.{0.0}, &sp_tok);
        const lm_ms = @as(f64, @floatFromInt(nowNs() - t_lm0)) / 1.0e6;
        _ = ref;
        try out.print("  [prof ctx {d}] rms={d:.2}ms op_gemv={d:.2}ms conv={d:.2}ms qk={d:.2}ms attn={d:.2}ms mlp_gemv={d:.2}ms swiglu={d:.2}ms lm+argmax={d:.2}ms\n", .{ pos, rms_ms, op_gemv_ms, conv_ms, qk_ms, attn_ms, mlp_gemv_ms, swiglu_ms, lm_ms });
    }

    /// One sequence: tokens at `start_pos..start_pos+m`.
    pub fn forward(self: *Runner, st: *const SeqState, h: u64, m: u32, start_pos: u32, obs: ?Observer) !void {
        try self.forwardBatch(&.{.{ .st = st, .start_pos = start_pos, .rows = m }}, h, obs);
    }

    /// h[t,:] = embed[ids[t],:] for host token ids (device gather; `h` is [ids.len, hidden] f16).
    pub fn embed(self: *Runner, arena: *arena_mod.VramArena, ids: []const u32, h: u64) !void {
        std.debug.assert(ids.len <= self.max_m);
        try self.device.copyH2D(arena.buf, @intCast(self.ids - arena.buf.va), std.mem.sliceAsBytes(ids));
        const a = abi.Hix2Lfm3EmbedArgs{ .embed_va = self.w.embed.va, .ids_va = self.ids, .out_va = h, .hidden = C.hidden, .m_tokens = @intCast(ids.len) };
        try self.submit(self.k.embed_gather, .{ @intCast(ids.len), 1, 1 }, .{ 256, 1, 1 }, &a);
    }

    /// Queued `out = embedding_norm(h)` without trailing sync.
    pub fn finalNormAsync(self: *Runner, h: u64, out: u64, m: u32) !void {
        try self.rms(h, self.w.embed_norm, 0, out, m);
    }

    /// `out = embedding_norm(h)` for [m, hidden] rows (HF reports the last hidden state in this form).
    pub fn finalNorm(self: *Runner, h: u64, out: u64, m: u32) !void {
        try self.finalNormAsync(h, out, m);
        try self.sync();
    }

    /// Final norm + tied head for `n` rows starting at `rows_va`: f32 logits [n, vocab] into `out_f32_va` (queued).
    fn rowsLogits(self: *Runner, rows_va: u64, n: u32, out_f32_va: u64) !void {
        try self.rms(rows_va, self.w.embed_norm, 0, self.n, n);
        if (a8SimEnabled()) try self.a8SimAct(self.n, n, C.hidden);
        const seg = [_]abi.Hix2BatchedDenseSeg{.{ .x_va = self.n, .w_va = self.w.embed.va, .w_scale_va = 0, .out_va = out_f32_va, .n_rows = C.vocab_size, .ldx = C.hidden, .ldo = C.vocab_size, .out_f32 = 1 }};
        try self.multi(n, C.hidden, &seg);
    }
    pub fn allLogits(self: *Runner, rows_va: u64, n: u32, out_f32_va: u64) !void { try self.rowsLogits(rows_va, n, out_f32_va); }

    /// Logits of the last row, synced (golden test).
    pub fn logitsLast(self: *Runner, h: u64, m: u32, out_f32_va: u64) !void {
        try self.rowsLogits(h + @as(u64, m - 1) * C.hidden * 2, 1, out_f32_va);
        try self.sync();
    }

    /// Next token for each of `n` rows at `rows_va` (n <= max_batch), sampled on the device: greedy rows by one
    /// batched argmax, temperature rows by the sampling kernel (`rand_u01[i]` is the per-step draw). Only 4 bytes
    /// per row cross PCIe.
    pub fn sampleRows(self: *Runner, rows_va: u64, sps: []const util.sampling.SamplingParams, rand_u01: []const f32, out: []u32) !void {
        const n: u32 = @intCast(sps.len);
        std.debug.assert(n <= self.max_batch and out.len == n and rand_u01.len == n);
        try self.rowsLogits(rows_va, n, self.logits);
        const ba = abi.Hix2BatchedSoftcapArgmaxArgs{ .logits_va = self.logits, .out_tok_va = self.out_tok, .m_batch = n, .vocab_size = C.vocab_size, .softcap = 0.0, .pad = 0 };
        try self.submit(self.k.argmax_rows, .{ n, 1, 1 }, .{ 256, 1, 1 }, &ba);
        for (sps, 0..) |sp, i| {
            if (sp.temperature <= 0.0) continue;
            const a = abi.Hix2SampleLogitsArgs{
                .logits_va = self.logits + @as(u64, i) * C.vocab_size * 4,
                .out_tok_va = self.out_tok + @as(u64, i) * 4,
                .vocab_size = C.vocab_size,
                .top_k = sp.top_k,
                .softcap = 0.0,
                .temperature = sp.temperature,
                .top_p = sp.top_p,
                .rand_u01 = rand_u01[i],
            };
            try self.submit(self.k.sample, .{ 1, 1, 1 }, .{ 256, 1, 1 }, &a);
        }
        try self.sync();
        try self.device.copyD2H(std.mem.sliceAsBytes(out), self.buf, @intCast(self.out_tok - self.buf.va));
    }
};
