// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! KFD/AQL accelerator backend for HI4 calibration (Linux V620 / gfx1030).
//!
//! Loads `hi4_calib_accel.hsaco` (compiled offline from
//! `kernels/hip/quant/hi4_calib_accel.hip`) through hix2's native `kfd_aql`
//! device HAL and exposes the calibration primitives used by
//! `hi4_calib_accel.zig`. No ROCm/HIP runtime is used. When the KFD device or
//! HSACO is unavailable the caller falls back deterministically to the CPU
//! reference path (`acquire(.auto)` returns null).
//!
//! ABI: the kernel argument structs below are byte-for-byte identical to the
//! structs at the top of `kernels/hip/quant/hi4_calib_accel.hip`.

const std = @import("std");
const builtin = @import("builtin");

const kfd_aql = if (builtin.os.tag == .linux) @import("kfd_aql") else struct {};

fn fnReturn(comptime f: anytype) type {
    return @typeInfo(@TypeOf(f)).@"fn".return_type.?;
}

fn fnParam(comptime f: anytype, comptime idx: usize) type {
    return @typeInfo(@TypeOf(f)).@"fn".param_types[idx].?;
}

fn errorPayload(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .error_union => |eu| eu.payload,
        else => T,
    };
}

const HalDevice = fnReturn(kfd_aql.KfdAql.halHandle);
const GpuBuf = errorPayload(fnReturn(HalDevice.allocMem));
const ModuleHandle = errorPayload(fnReturn(HalDevice.loadHsaco));
const KernelDesc = errorPayload(fnReturn(HalDevice.getKernel));
const QueueHandle = errorPayload(fnReturn(HalDevice.createQueue));
const Signal = errorPayload(fnReturn(HalDevice.allocSignal));
const TopologyInfo = errorPayload(fnReturn(HalDevice.initDevices));
const MemKind = fnParam(HalDevice.allocMem, 3);
const QueuePriority = fnParam(HalDevice.createQueue, 2);

pub const AcquireMode = enum { auto, required };

pub const HSACO_FILE: []const u8 = "hi4_calib_accel.hsaco";
const KERNEL_ROTATE_HESSIAN: [:0]const u8 = "kir_hip_hi4_rotate_hessian";
const KERNEL_TRANSPOSE_F64: [:0]const u8 = "kir_hip_hi4_transpose_hessian_f64";
const KERNEL_ROTATE_WEIGHTS: [:0]const u8 = "kir_hip_hi4_rotate_weights";
const KERNEL_GEMM_F32: [:0]const u8 = "kir_hip_hi4_gemm_f32";
const KERNEL_GROUP_SEARCH: [:0]const u8 = "kir_hip_hi4_group_search";
const KERNEL_GPTQ_UPDATE: [:0]const u8 = "kir_hip_hi4_gptq_update";

const DISPATCH_TIMEOUT_NS: u64 = 30_000_000_000;

const RotateHessianArgs = extern struct {
    in_va: u64,
    out_va: u64,
    rows: u32,
    cols: u32,
    seed: u32,
    col_off: u32,
};

const TransposeF64Args = extern struct {
    src_va: u64,
    dst_va: u64,
    rows: u32,
    cols: u32,
};

const RotateWeightsArgs = extern struct {
    src_va: u64,
    row_scale_va: u64,
    dst_va: u64,
    rows: u32,
    cols: u32,
    seed: u32,
    col_off: u32,
};

const GemmF32Args = extern struct {
    a_va: u64,
    b_va: u64,
    c_va: u64,
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
};

const GroupSearchArgs = extern struct {
    work_va: u64,
    hgg_va: u64,
    q_va: u64,
    e_va: u64,
    scale_va: u64,
    rows: u32,
    cols: u32,
    group: u32,
    ng: u32,
    g0: u32,
    group_index: u32,
    qmin: i32,
    qmax: i32,
    clips: [3]f32,
    nclips: u32,
    qad: u32,
    has_h: u32,
};

const GptqUpdateArgs = extern struct {
    work_va: u64,
    e_va: u64,
    p_va: u64,
    rows: u32,
    cols: u32,
    k: u32,
    group: u32,
    g0: u32,
    start_col: u32,
    width: u32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(RotateHessianArgs) != 32) @compileError("RotateHessianArgs size");
    if (@sizeOf(TransposeF64Args) != 24) @compileError("TransposeF64Args size");
    if (@sizeOf(RotateWeightsArgs) != 40) @compileError("RotateWeightsArgs size");
    if (@sizeOf(GemmF32Args) != 40) @compileError("GemmF32Args size");
    if (@sizeOf(GroupSearchArgs) != 96) @compileError("GroupSearchArgs size");
    if (@sizeOf(GptqUpdateArgs) != 56) @compileError("GptqUpdateArgs size");
}

const KernelSet = struct {
    rotate_hessian: KernelDesc,
    transpose_f64: KernelDesc,
    rotate_weights: KernelDesc,
    gemm_f32: KernelDesc,
    group_search: KernelDesc,
    gptq_update: KernelDesc,
};

const KfdCtx = struct {
    aql: *kfd_aql.KfdAql,
    device: HalDevice,
    queue: QueueHandle,
    signal: Signal,
    kernels: KernelSet,
    buf_a: ?GpuBuf = null,
    buf_b: ?GpuBuf = null,
    buf_c: ?GpuBuf = null,
};

var g_ctx: ?*KfdCtx = null;

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    const s = std.mem.span(raw);
    return if (s.len == 0) null else s;
}

fn checkKernel(desc: KernelDesc) !KernelDesc {
    if (desc.wavefront_size != 32) return error.UnsupportedWavefront;
    if (desc.private_segment_size != 0) return error.ScratchNotZero;
    return desc;
}

fn loadModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: HalDevice,
) !ModuleHandle {
    const env_path = envSlice("HI2_HI4_KFD_HSACO") orelse envSlice("HIX2_HI4_KFD_HSACO");
    if (env_path) |path| {
        if (std.mem.endsWith(u8, path, ".hsaco")) {
            const elf = try std.Io.Dir.cwd().readFileAlloc(
                io,
                path,
                allocator,
                .limited(64 * 1024 * 1024),
            );
            defer allocator.free(elf);
            return try device.loadHsaco(0, elf);
        }
        return try device.loadHsacoFile(allocator, io, 0, path, HSACO_FILE);
    }

    var path_buf: [512]u8 = undefined;
    const cwd_dirs = [_][]const u8{
        "kernels/hip/quant",
        "zig-out/hsaco",
        "../zig-out/hsaco",
        "../../zig-out/hsaco",
        "hi2-zig-migration/zig/zig-out/hsaco",
    };
    var last_err: ?anyerror = null;
    for (cwd_dirs) |dir| {
        if (device.loadHsacoFile(allocator, io, 0, dir, HSACO_FILE)) |mod| {
            return mod;
        } else |err| {
            last_err = err;
        }
    }
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (std.process.executableDirPath(io, &dir_buf)) |dir_len| {
        const exe_dir = dir_buf[0..dir_len];
        const rel_dirs = [_][]const u8{
            "../hsaco",
            "../../hsaco",
            "../../../hsaco",
            "../../../../hsaco",
            "../../../../../hsaco",
        };
        for (rel_dirs) |rel| {
            const joined = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ exe_dir, rel }) catch continue;
            if (device.loadHsacoFile(allocator, io, 0, joined, HSACO_FILE)) |mod| {
                return mod;
            } else |err| {
                last_err = err;
            }
        }
    } else |_| {}
    return last_err orelse error.GpuUnavailable;
}

fn initCtx() !*KfdCtx {
    const allocator = std.heap.page_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const aql = try kfd_aql.KfdAql.createWithArch(allocator, "gfx1030");
    const device = aql.halHandle();
    errdefer device.deinit();

    const gpu_list = [_]u32{0};
    const topo: TopologyInfo = try device.initDevices(&gpu_list);
    if (topo.num_gpus != 1) return error.InvalidGpu;

    const queue = try device.createQueue(0, @as(QueuePriority, .high));
    errdefer device.destroyQueue(queue);
    const signal = try device.allocSignal(0);
    errdefer device.freeSignal(0, signal);

    const module = try loadModule(allocator, io, device);
    const kernels = KernelSet{
        .rotate_hessian = try checkKernel(try device.getKernel(module, KERNEL_ROTATE_HESSIAN)),
        .transpose_f64 = try checkKernel(try device.getKernel(module, KERNEL_TRANSPOSE_F64)),
        .rotate_weights = try checkKernel(try device.getKernel(module, KERNEL_ROTATE_WEIGHTS)),
        .gemm_f32 = try checkKernel(try device.getKernel(module, KERNEL_GEMM_F32)),
        .group_search = try checkKernel(try device.getKernel(module, KERNEL_GROUP_SEARCH)),
        .gptq_update = try checkKernel(try device.getKernel(module, KERNEL_GPTQ_UPDATE)),
    };

    const ctx = try allocator.create(KfdCtx);
    ctx.* = .{
        .aql = aql,
        .device = device,
        .queue = queue,
        .signal = signal,
        .kernels = kernels,
    };
    return ctx;
}

pub fn acquire(mode: AcquireMode) !?*anyopaque {
    if (g_ctx) |ctx| return @ptrCast(ctx);
    const ctx = initCtx() catch |err| {
        if (mode == .required) return err;
        return null;
    };
    g_ctx = ctx;
    return @ptrCast(ctx);
}

fn ctxFromHandle(handle: *anyopaque) *KfdCtx {
    return @ptrCast(@alignCast(handle));
}

fn dispatch(
    ctx: *KfdCtx,
    kernel: KernelDesc,
    grid: [3]u32,
    block: [3]u32,
    args: anytype,
) !void {
    try ctx.device.submitKernel(
        ctx.queue,
        kernel,
        grid,
        block,
        0,
        std.mem.asBytes(&args),
        &ctx.signal,
    );
    try ctx.device.waitSignal(ctx.queue, &ctx.signal, DISPATCH_TIMEOUT_NS);
}

fn ensureBuf(ctx: *KfdCtx, slot: *?GpuBuf, bytes: usize) !GpuBuf {
    if (slot.*) |buf| {
        if (buf.size >= bytes) return buf;
        ctx.device.freeMem(buf);
        slot.* = null;
    }
    const buf = try ctx.device.allocMem(0, @max(bytes, 4096), @as(MemKind, .host_pinned));
    slot.* = buf;
    return buf;
}

fn bytesOfConstF32(ptr: [*]const f32, len: usize) []const u8 {
    return std.mem.sliceAsBytes(ptr[0..len]);
}

fn bytesOfF32(ptr: [*]f32, len: usize) []u8 {
    return std.mem.sliceAsBytes(ptr[0..len]);
}

fn bytesOfConstF64(ptr: [*]const f64, len: usize) []const u8 {
    return std.mem.sliceAsBytes(ptr[0..len]);
}

fn bytesOfF64(ptr: [*]f64, len: usize) []u8 {
    return std.mem.sliceAsBytes(ptr[0..len]);
}

pub fn gemmF32(
    handle: *anyopaque,
    a: []const f32,
    b: []const f32,
    c: []f32,
    m: usize,
    n: usize,
    k: usize,
    accumulate: bool,
    transpose_left: bool,
) !void {
    const ctx = ctxFromHandle(handle);
    if (m == 0 or n == 0 or k == 0) return error.InvalidShape;
    const ea = std.math.mul(usize, m, k) catch return error.InvalidShape;
    const eb = std.math.mul(usize, k, n) catch return error.InvalidShape;
    const ec = std.math.mul(usize, m, n) catch return error.InvalidShape;
    const ba = try ensureBuf(ctx, &ctx.buf_a, ea * @sizeOf(f32));
    const bb = try ensureBuf(ctx, &ctx.buf_b, eb * @sizeOf(f32));
    const bc = try ensureBuf(ctx, &ctx.buf_c, ec * @sizeOf(f32));
    try ctx.device.copyH2D(ba, 0, bytesOfConstF32(a.ptr, ea));
    try ctx.device.copyH2D(bb, 0, bytesOfConstF32(b.ptr, eb));
    if (accumulate) {
        try ctx.device.copyH2D(bc, 0, bytesOfF32(c.ptr, ec));
    }
    const flags: u32 = (if (accumulate) @as(u32, 1) else 0) |
        (if (transpose_left) @as(u32, 2) else 0);
    const args = GemmF32Args{
        .a_va = ba.va,
        .b_va = bb.va,
        .c_va = bc.va,
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .flags = flags,
    };
    const grid_x = (@as(u32, @intCast(n)) + 31) / 32;
    const grid_y = (@as(u32, @intCast(m)) + 31) / 32;
    try dispatch(ctx, ctx.kernels.gemm_f32, .{ grid_x, grid_y, 1 }, .{ 256, 1, 1 }, args);
    try ctx.device.copyD2H(bytesOfF32(c.ptr, ec), bc, 0);
}

pub fn rotateHessianF64(
    handle: *anyopaque,
    in: []const f64,
    cols: usize,
    seed: u32,
    col_off: u32,
    out: []f64,
) !void {
    const ctx = ctxFromHandle(handle);
    if (cols == 0 or cols % 128 != 0) return error.InvalidShape;
    const elems = std.math.mul(usize, cols, cols) catch return error.InvalidShape;
    const bytes = elems * @sizeOf(f64);
    const ba = try ensureBuf(ctx, &ctx.buf_a, bytes);
    const bb = try ensureBuf(ctx, &ctx.buf_b, bytes);
    try ctx.device.copyH2D(ba, 0, bytesOfConstF64(in.ptr, elems));

    const rot_args = RotateHessianArgs{
        .in_va = 0,
        .out_va = 0,
        .rows = @intCast(cols),
        .cols = @intCast(cols),
        .seed = seed,
        .col_off = col_off,
    };
    const trans_args = TransposeF64Args{
        .src_va = 0,
        .dst_va = 0,
        .rows = @intCast(cols),
        .cols = @intCast(cols),
    };
    const rot_grid: [3]u32 = .{ @intCast((cols / 128) * cols), 1, 1 };
    const tiles = (cols + 15) / 16;
    const trans_grid: [3]u32 = .{ @intCast(tiles * tiles), 1, 1 };

    var ra = rot_args;
    ra.in_va = ba.va;
    ra.out_va = bb.va;
    try dispatch(ctx, ctx.kernels.rotate_hessian, rot_grid, .{ 128, 1, 1 }, ra);
    var ta = trans_args;
    ta.src_va = bb.va;
    ta.dst_va = ba.va;
    try dispatch(ctx, ctx.kernels.transpose_f64, trans_grid, .{ 256, 1, 1 }, ta);
    ra.in_va = ba.va;
    ra.out_va = bb.va;
    try dispatch(ctx, ctx.kernels.rotate_hessian, rot_grid, .{ 128, 1, 1 }, ra);
    ta.src_va = bb.va;
    ta.dst_va = ba.va;
    try dispatch(ctx, ctx.kernels.transpose_f64, trans_grid, .{ 256, 1, 1 }, ta);
    try ctx.device.copyD2H(bytesOfF64(out.ptr, elems), ba, 0);

    // Match the reference symmetric average 0.5 * (M + M^T).
    for (0..cols) |i| {
        for (i + 1..cols) |j| {
            const ij = i * cols + j;
            const ji = j * cols + i;
            const avg = 0.5 * (out[ij] + out[ji]);
            out[ij] = avg;
            out[ji] = avg;
        }
    }
}

pub fn rotateWeightsF32(
    handle: *anyopaque,
    src: []const f32,
    row_scale: []const f32,
    dst: []f32,
    rows: usize,
    cols: usize,
    seed: u32,
    col_off: u32,
) !void {
    const ctx = ctxFromHandle(handle);
    if (rows == 0 or cols == 0 or cols % 128 != 0) return error.InvalidShape;
    const elems = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    const bsrc = try ensureBuf(ctx, &ctx.buf_a, elems * @sizeOf(f32));
    const bscale = try ensureBuf(ctx, &ctx.buf_b, rows * @sizeOf(f32));
    const bdst = try ensureBuf(ctx, &ctx.buf_c, elems * @sizeOf(f32));
    try ctx.device.copyH2D(bsrc, 0, bytesOfConstF32(src.ptr, elems));
    try ctx.device.copyH2D(bscale, 0, bytesOfConstF32(row_scale.ptr, rows));
    const args = RotateWeightsArgs{
        .src_va = bsrc.va,
        .row_scale_va = bscale.va,
        .dst_va = bdst.va,
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .seed = seed,
        .col_off = col_off,
    };
    const grid_x: u32 = @intCast((cols / 128) * rows);
    try dispatch(ctx, ctx.kernels.rotate_weights, .{ grid_x, 1, 1 }, .{ 128, 1, 1 }, args);
    try ctx.device.copyD2H(bytesOfF32(dst.ptr, elems), bdst, 0);
}

const GptqCtx = struct {
    ctx: *KfdCtx,
    rows: usize,
    cols: usize,
    group: usize,
    ng: usize,
    work: ?GpuBuf = null,
    hgg: ?GpuBuf = null,
    q_buf: ?GpuBuf = null,
    e_buf: ?GpuBuf = null,
    scale_buf: ?GpuBuf = null,
    p_buf: ?GpuBuf = null,
};

fn freeGptqCtx(g: *GptqCtx) void {
    if (g.work) |b| g.ctx.device.freeMem(b);
    if (g.hgg) |b| g.ctx.device.freeMem(b);
    if (g.q_buf) |b| g.ctx.device.freeMem(b);
    if (g.e_buf) |b| g.ctx.device.freeMem(b);
    if (g.scale_buf) |b| g.ctx.device.freeMem(b);
    if (g.p_buf) |b| g.ctx.device.freeMem(b);
    std.heap.page_allocator.destroy(g);
}

pub fn gptqCreate(
    rows: usize,
    cols: usize,
    group: usize,
    work: []const f32,
    hgg: []const f32,
) !*anyopaque {
    const ctx = g_ctx orelse return error.GpuUnavailable;
    if (rows == 0 or cols == 0 or group == 0 or group > 32 or cols % group != 0)
        return error.InvalidShape;
    const allocator = std.heap.page_allocator;
    const g = try allocator.create(GptqCtx);
    g.* = .{
        .ctx = ctx,
        .rows = rows,
        .cols = cols,
        .group = group,
        .ng = cols / group,
    };
    errdefer freeGptqCtx(g);

    const work_elems = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    const ng = cols / group;
    const hgg_elems = std.math.mul(usize, std.math.mul(usize, ng, group) catch return error.InvalidShape, group) catch return error.InvalidShape;
    if (work.len < work_elems or hgg.len < hgg_elems) return error.InvalidShape;

    g.work = try ctx.device.allocMem(0, work_elems * @sizeOf(f32), @as(MemKind, .host_pinned));
    try ctx.device.copyH2D(g.work.?, 0, bytesOfConstF32(work.ptr, work_elems));
    g.hgg = try ctx.device.allocMem(0, hgg_elems * @sizeOf(f32), @as(MemKind, .host_pinned));
    try ctx.device.copyH2D(g.hgg.?, 0, bytesOfConstF32(hgg.ptr, hgg_elems));
    const q_bytes = rows * group;
    g.q_buf = try ctx.device.allocMem(0, q_bytes, @as(MemKind, .host_pinned));
    g.e_buf = try ctx.device.allocMem(0, q_bytes * @sizeOf(f32), @as(MemKind, .host_pinned));
    g.scale_buf = try ctx.device.allocMem(0, rows * @sizeOf(f32), @as(MemKind, .host_pinned));
    return @ptrCast(g);
}

pub fn gptqDestroy(handle: *anyopaque) void {
    const g: *GptqCtx = @ptrCast(@alignCast(handle));
    freeGptqCtx(g);
}

pub fn gptqSearch(
    handle: *anyopaque,
    group_idx: usize,
    g0: usize,
    qmin: i32,
    qmax: i32,
    clips: []const f32,
    qad: bool,
    out_q: []i8,
    out_scale: []f32,
) !void {
    const g: *GptqCtx = @ptrCast(@alignCast(handle));
    if (clips.len == 0 or clips.len > 3) return error.InvalidShape;
    if (out_q.len != g.rows * g.group or out_scale.len != g.rows)
        return error.InvalidShape;
    var clip_buf = [3]f32{ 0, 0, 0 };
    for (clips, 0..) |v, i| clip_buf[i] = v;
    const args = GroupSearchArgs{
        .work_va = g.work.?.va,
        .hgg_va = g.hgg.?.va,
        .q_va = g.q_buf.?.va,
        .e_va = g.e_buf.?.va,
        .scale_va = g.scale_buf.?.va,
        .rows = @intCast(g.rows),
        .cols = @intCast(g.cols),
        .group = @intCast(g.group),
        .ng = @intCast(g.ng),
        .g0 = @intCast(g0),
        .group_index = @intCast(group_idx),
        .qmin = qmin,
        .qmax = qmax,
        .clips = clip_buf,
        .nclips = @intCast(clips.len),
        .qad = @intFromBool(qad),
        .has_h = 1,
    };
    const blocks: u32 = @intCast((g.rows + 7) / 8);
    try dispatch(g.ctx, g.ctx.kernels.group_search, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, args);
    try g.ctx.device.copyD2H(std.mem.sliceAsBytes(out_q), g.q_buf.?, 0);
    try g.ctx.device.copyD2H(std.mem.sliceAsBytes(out_scale), g.scale_buf.?, 0);
}

pub fn gptqUpdate(
    handle: *anyopaque,
    group_idx: usize,
    start_col: usize,
    width: usize,
    p_cols: []const f32,
) !void {
    const g: *GptqCtx = @ptrCast(@alignCast(handle));
    if (width == 0) return;
    const elems = std.math.mul(usize, width, g.group) catch return error.InvalidShape;
    if (p_cols.len < elems) return error.InvalidShape;
    const bp = try ensureBuf(g.ctx, &g.p_buf, elems * @sizeOf(f32));
    try g.ctx.device.copyH2D(bp, 0, bytesOfConstF32(p_cols.ptr, elems));
    const args = GptqUpdateArgs{
        .work_va = g.work.?.va,
        .e_va = g.e_buf.?.va,
        .p_va = bp.va,
        .rows = @intCast(g.rows),
        .cols = @intCast(g.cols),
        .k = @intCast(g.cols),
        .group = @intCast(g.group),
        .g0 = @intCast(group_idx * g.group),
        .start_col = @intCast(start_col),
        .width = @intCast(width),
    };
    const tiles_x: u32 = @intCast((width + 15) / 16);
    const tiles_y: u32 = @intCast((g.rows + 15) / 16);
    try dispatch(
        g.ctx,
        g.ctx.kernels.gptq_update,
        .{ tiles_x * tiles_y, 1, 1 },
        .{ 256, 1, 1 },
        args,
    );
}

pub fn deinit() void {
    if (g_ctx) |ctx| {
        if (ctx.buf_a) |b| ctx.device.freeMem(b);
        if (ctx.buf_b) |b| ctx.device.freeMem(b);
        if (ctx.buf_c) |b| ctx.device.freeMem(b);
        ctx.device.freeSignal(0, ctx.signal);
        ctx.device.destroyQueue(ctx.queue);
        ctx.device.deinit();
        g_ctx = null;
    }
}

test "kfd backend compiles and exposes calibration surface" {
    if (builtin.os.tag != .linux) return;
    _ = &acquire;
    _ = &gemmF32;
    _ = &rotateHessianF64;
    _ = &rotateWeightsF32;
    _ = &gptqCreate;
    _ = &gptqDestroy;
    _ = &gptqSearch;
    _ = &gptqUpdate;
    _ = &deinit;
}
