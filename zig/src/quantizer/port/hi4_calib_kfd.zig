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
const DispatchOpts = fnParam(HalDevice.submitKernelEx, 8);

pub const AcquireMode = enum { auto, required };

pub const HSACO_FILE: []const u8 = "hi4_calib_accel.hsaco";
const KERNEL_ROTATE_HESSIAN: [:0]const u8 = "kir_hip_hi4_rotate_hessian";
const KERNEL_TRANSPOSE_F64: [:0]const u8 = "kir_hip_hi4_transpose_hessian_f64";
const KERNEL_ROTATE_WEIGHTS: [:0]const u8 = "kir_hip_hi4_rotate_weights";
const KERNEL_GEMM_F32: [:0]const u8 = "kir_hip_hi4_gemm_f32";
const KERNEL_GROUP_SEARCH: [:0]const u8 = "kir_hip_hi4_group_search";
const KERNEL_GPTQ_UPDATE: [:0]const u8 = "kir_hip_hi4_gptq_update";
const KERNEL_QAD_FWHT128_RFS: [:0]const u8 = "kir_hip_qad_fwht128_rfs_f32";
const KERNEL_QAD_SCALE_ACT: [:0]const u8 = "kir_hip_qad_scale_act_f32";
const KERNEL_QAD_ACCUM_SCALE: [:0]const u8 = "kir_hip_qad_accum_scale_grad_raw_f32";
const KERNEL_QAD_RFS_UNROT_BWD: [:0]const u8 = "kir_hip_qad_rfs_unrot128_bwd_f32";
const KERNEL_QAD_CLAMPED_RELU2_BWD: [:0]const u8 = "kir_hip_qad_clamped_relu2_bwd_f32";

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

const QadFwhtRfsArgs = extern struct {
    src_va: u64,
    out_q_va: u64,
    out_aux_va: u64,
    rows: u32,
    cols: u32,
    seed: u32,
    col_off: u32,
    rfs_a: f32,
    want_grad: u32,
};

const QadScaleActArgs = extern struct {
    y_pre_va: u64,
    dx_va: u64,
    eff_table_va: u64,
    row_expert_va: u64,
    out_pre_va: u64,
    out_act_va: u64,
    rows: u32,
    cols: u32,
    clamp_scale: f32,
    flags: u32,
};

const QadAccumScaleArgs = extern struct {
    grad_out_va: u64,
    y_pre_va: u64,
    eff_table_va: u64,
    row_offsets_va: u64,
    grad_eff_va: u64,
    grad_raw_va: u64,
    cols: u32,
    num_experts: u32,
};

const QadRfsUnrotBwdArgs = extern struct {
    grad_rot_va: u64,
    g_saved_va: u64,
    out_va: u64,
    rows: u32,
    cols: u32,
    seed: u32,
    col_off: u32,
};

const QadActBwdArgs = extern struct {
    x_va: u64,
    grad_act_va: u64,
    grad_x_va: u64,
    total_elems: u32,
    clamp_scale: f32,
};

comptime {
    if (@sizeOf(RotateHessianArgs) != 32) @compileError("RotateHessianArgs size");
    if (@sizeOf(TransposeF64Args) != 24) @compileError("TransposeF64Args size");
    if (@sizeOf(RotateWeightsArgs) != 40) @compileError("RotateWeightsArgs size");
    if (@sizeOf(GemmF32Args) != 40) @compileError("GemmF32Args size");
    if (@sizeOf(GroupSearchArgs) != 96) @compileError("GroupSearchArgs size");
    if (@sizeOf(GptqUpdateArgs) != 56) @compileError("GptqUpdateArgs size");
    if (@sizeOf(QadFwhtRfsArgs) != 48) @compileError("QadFwhtRfsArgs size");
    if (@sizeOf(QadScaleActArgs) != 64) @compileError("QadScaleActArgs size");
    if (@sizeOf(QadAccumScaleArgs) != 56) @compileError("QadAccumScaleArgs size");
    if (@sizeOf(QadRfsUnrotBwdArgs) != 40) @compileError("QadRfsUnrotBwdArgs size");
    if (@sizeOf(QadActBwdArgs) != 32) @compileError("QadActBwdArgs size");
}

const KernelSet = struct {
    rotate_hessian: KernelDesc,
    transpose_f64: KernelDesc,
    rotate_weights: KernelDesc,
    gemm_f32: KernelDesc,
    group_search: KernelDesc,
    gptq_update: KernelDesc,
};

const QadMoeKernels = struct {
    fwht128_rfs: KernelDesc,
    scale_act: KernelDesc,
    accum_scale: KernelDesc,
    rfs_unrot_bwd: KernelDesc,
    clamped_relu2_bwd: KernelDesc,
};

const MoeWorkspace = struct {
    x1_in: ?GpuBuf = null,
    y2_out: ?GpuBuf = null,
    eff1: ?GpuBuf = null,
    eff2: ?GpuBuf = null,
    row_expert: ?GpuBuf = null,
    row_offsets: ?GpuBuf = null,
    grad_eff1: ?GpuBuf = null,
    grad_eff2: ?GpuBuf = null,
    x1_q: ?GpuBuf = null,
    aux1: ?GpuBuf = null,
    w1_y_pre: ?GpuBuf = null,
    w1_out_pre: ?GpuBuf = null,
    x2_in: ?GpuBuf = null,
    x2_q: ?GpuBuf = null,
    aux2: ?GpuBuf = null,
    w2_y_pre: ?GpuBuf = null,
    grad_raw2: ?GpuBuf = null,
    valid_for_bwd: bool = false,
    generation: u64 = 0,
    total_rows: usize = 0,
    num_experts: usize = 0,
    lat_d: usize = 0,
    hid_d: usize = 0,
    clamp_scale: f32 = 1.0,

    fn freeAll(self: *MoeWorkspace, device: HalDevice) void {
        inline for (.{
            &self.x1_in,
            &self.y2_out,
            &self.eff1,
            &self.eff2,
            &self.row_expert,
            &self.row_offsets,
            &self.grad_eff1,
            &self.grad_eff2,
            &self.x1_q,
            &self.aux1,
            &self.w1_y_pre,
            &self.w1_out_pre,
            &self.x2_in,
            &self.x2_q,
            &self.aux2,
            &self.w2_y_pre,
            &self.grad_raw2,
        }) |slot_buf| {
            if (slot_buf.*) |b| {
                device.freeMem(b);
                slot_buf.* = null;
            }
        }
        self.valid_for_bwd = false;
    }
};

pub const MoeExpertGpuDesc = struct {
    w1_va: u64,
    w2_va: u64,
    row_start: u32,
    row_count: u32,
    w1_col_seed: u32,
    w1_col_off: u32,
    w2_col_seed: u32,
    w2_col_off: u32,
    w1_rfs_a: f32,
    w2_rfs_a: f32,
};

pub const MoeBatchToken = struct {
    slot_idx: usize = 0,
    generation: u64 = 0,
    total_rows: usize = 0,
    num_experts: usize = 0,
    lat_d: usize = 0,
    hid_d: usize = 0,
};

const MAX_POOL_GPUS: usize = 8;
const GFX1030_TARGET: u32 = 100300;

const GpuSlot = struct {
    gpu_idx: u32 = 0,
    queue: QueueHandle = undefined,
    signal: Signal = undefined,
    kernels: KernelSet = undefined,
    qad_moe_kernels: ?QadMoeKernels = null,
    buf_a: ?GpuBuf = null,
    buf_b: ?GpuBuf = null,
    buf_c: ?GpuBuf = null,
    moe_ws: MoeWorkspace = .{},
    lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0),
    active: bool = false,

    fn acquireLock(self: *GpuSlot) void {
        while (self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn tryLock(self: *GpuSlot) bool {
        return self.lock.cmpxchgWeak(0, 1, .acquire, .monotonic) == null;
    }

    fn releaseLock(self: *GpuSlot) void {
        self.lock.store(0, .release);
    }
};

const KfdPool = struct {
    aql: *kfd_aql.KfdAql,
    device: HalDevice,
    num_gpus: usize,
    slots: [MAX_POOL_GPUS]GpuSlot = @splat(.{}),
    rr_cursor: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
};

var g_pool: ?*KfdPool = null;
var g_init_failed: std.atomic.Value(bool) = std.atomic.Value(bool).init(false);
var g_init_err: anyerror = error.GpuUnavailable;
var g_init_lock: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);

fn lockInit() void {
    while (g_init_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
        std.atomic.spinLoopHint();
    }
}

fn unlockInit() void {
    g_init_lock.store(0, .release);
}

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

fn loadOptionalQadMoeKernels(device: HalDevice, module: ModuleHandle) ?QadMoeKernels {
    return .{
        .fwht128_rfs = checkKernel(device.getKernel(module, KERNEL_QAD_FWHT128_RFS) catch return null) catch return null,
        .scale_act = checkKernel(device.getKernel(module, KERNEL_QAD_SCALE_ACT) catch return null) catch return null,
        .accum_scale = checkKernel(device.getKernel(module, KERNEL_QAD_ACCUM_SCALE) catch return null) catch return null,
        .rfs_unrot_bwd = checkKernel(device.getKernel(module, KERNEL_QAD_RFS_UNROT_BWD) catch return null) catch return null,
        .clamped_relu2_bwd = checkKernel(device.getKernel(module, KERNEL_QAD_CLAMPED_RELU2_BWD) catch return null) catch return null,
    };
}

const EXE_REL_HSACO_DIRS = [_][]const u8{
    "../hsaco",
    "../../hsaco",
    "../../../hsaco",
    "../../../../hsaco",
    "../../../../../hsaco",
    "../zig-out/hsaco",
    "../../zig-out/hsaco",
    "../../../zig-out/hsaco",
    "../../../../zig-out/hsaco",
    "../../../../kernels/hip/quant",
};

fn loadModule(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: HalDevice,
    dev_idx: u32,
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
            return try device.loadHsaco(dev_idx, elf);
        }
        return try device.loadHsacoFile(allocator, io, dev_idx, path, HSACO_FILE);
    }

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cwd_dirs = [_][]const u8{
        "kernels/hip/quant",
        "zig-out/hsaco",
        "../zig-out/hsaco",
        "../../zig-out/hsaco",
        "hi2-zig-migration/zig/zig-out/hsaco",
    };
    var last_err: ?anyerror = null;
    for (cwd_dirs) |dir| {
        if (device.loadHsacoFile(allocator, io, dev_idx, dir, HSACO_FILE)) |mod| {
            return mod;
        } else |err| {
            last_err = err;
        }
    }
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (std.process.executableDirPath(io, &dir_buf)) |dir_len| {
        const exe_dir = dir_buf[0..dir_len];
        for (EXE_REL_HSACO_DIRS) |rel| {
            const joined = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ exe_dir, rel }) catch continue;
            if (device.loadHsacoFile(allocator, io, dev_idx, joined, HSACO_FILE)) |mod| {
                return mod;
            } else |err| {
                last_err = err;
            }
        }
    } else |_| {}
    return last_err orelse error.GpuUnavailable;
}

fn readSysfsSmallZ(path_z: [*:0]const u8, buf: []u8) ?[]const u8 {
    if (comptime builtin.os.tag != .linux) return null;
    const linux = std.os.linux;
    const rc = linux.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    const fd: i32 = @intCast(rc);
    defer _ = linux.close(fd);
    const rrc = linux.read(fd, buf.ptr, buf.len);
    if (linux.errno(rrc) != .SUCCESS) return null;
    return buf[0..@intCast(rrc)];
}

fn parsePropU32(text: []const u8, key: []const u8) ?u32 {
    var it = std.mem.tokenizeAny(u8, text, "\n\r");
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t");
        if (!std.mem.startsWith(u8, trimmed, key)) continue;
        const rest = trimmed[key.len..];
        if (rest.len == 0 or (rest[0] != ' ' and rest[0] != '\t')) continue;
        const val_str = std.mem.trim(u8, rest, " \t");
        return std.fmt.parseInt(u32, val_str, 10) catch null;
    }
    return null;
}

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]u8 {
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn countMatchingGfx1030Nodes() usize {
    var count: usize = 0;
    var path_buf: [128]u8 = undefined;
    var id_buf: [64]u8 = undefined;
    var prop_buf: [4096]u8 = undefined;
    for (0..32) |node| {
        const gp = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/gpu_id", .{node}) catch continue;
        const gid_raw = readSysfsSmallZ(gp.ptr, &id_buf) orelse continue;
        const gid = std.fmt.parseInt(u32, std.mem.trim(u8, gid_raw, " \t\r\n"), 10) catch continue;
        if (gid == 0) continue;

        const pp = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/properties", .{node}) catch continue;
        const props = readSysfsSmallZ(pp.ptr, &prop_buf) orelse continue;
        const gfx = parsePropU32(props, "gfx_target_version") orelse continue;
        if (gfx == GFX1030_TARGET) {
            count += 1;
            if (count == MAX_POOL_GPUS) break;
        }
    }
    return count;
}

fn discoverGpuList(out: *[MAX_POOL_GPUS]u32) !usize {
    if (envSlice("HI2_KFD_GPUS")) |csv| {
        var count: usize = 0;
        var it = std.mem.tokenizeScalar(u8, csv, ',');
        while (it.next()) |tok| {
            const trimmed = std.mem.trim(u8, tok, " \t");
            if (trimmed.len == 0) continue;
            if (count >= MAX_POOL_GPUS) return error.InvalidGpu;
            out[count] = std.fmt.parseInt(u32, trimmed, 10) catch return error.InvalidGpu;
            count += 1;
        }
        if (count == 0) return error.InvalidGpu;
        return count;
    }
    const n = countMatchingGfx1030Nodes();
    if (n == 0) return error.GpuUnavailable;
    for (0..n) |i| out[i] = @intCast(i);
    return n;
}

fn initPool() !*KfdPool {
    const allocator = std.heap.page_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var gpu_buf: [MAX_POOL_GPUS]u32 = undefined;
    const n_gpus = try discoverGpuList(&gpu_buf);
    const gpu_slice = gpu_buf[0..n_gpus];

    const aql = try kfd_aql.KfdAql.createWithArch(allocator, "gfx1030");
    const device = aql.halHandle();
    errdefer device.deinit();

    const topo: TopologyInfo = try device.initDevices(gpu_slice);
    if (topo.num_gpus != n_gpus) return error.InvalidGpu;

    const pool = try allocator.create(KfdPool);
    errdefer allocator.destroy(pool);
    pool.* = .{
        .aql = aql,
        .device = device,
        .num_gpus = n_gpus,
    };
    errdefer {
        for (0..n_gpus) |si| {
            const slot = &pool.slots[si];
            if (!slot.active) continue;
            if (slot.buf_a) |b| pool.device.freeMem(b);
            if (slot.buf_b) |b| pool.device.freeMem(b);
            if (slot.buf_c) |b| pool.device.freeMem(b);
            slot.moe_ws.freeAll(pool.device);
            pool.device.freeSignal(slot.gpu_idx, slot.signal);
            pool.device.destroyQueue(slot.queue);
            slot.active = false;
        }
    }

    for (0..n_gpus) |si| {
        const dev_idx: u32 = @intCast(si);
        const queue = try device.createQueue(dev_idx, @as(QueuePriority, .high));
        errdefer device.destroyQueue(queue);
        const signal = try device.allocSignal(dev_idx);
        errdefer device.freeSignal(dev_idx, signal);

        const module = try loadModule(allocator, io, device, dev_idx);
        const kernels = KernelSet{
            .rotate_hessian = try checkKernel(try device.getKernel(module, KERNEL_ROTATE_HESSIAN)),
            .transpose_f64 = try checkKernel(try device.getKernel(module, KERNEL_TRANSPOSE_F64)),
            .rotate_weights = try checkKernel(try device.getKernel(module, KERNEL_ROTATE_WEIGHTS)),
            .gemm_f32 = try checkKernel(try device.getKernel(module, KERNEL_GEMM_F32)),
            .group_search = try checkKernel(try device.getKernel(module, KERNEL_GROUP_SEARCH)),
            .gptq_update = try checkKernel(try device.getKernel(module, KERNEL_GPTQ_UPDATE)),
        };
        const qad_moe_kernels = loadOptionalQadMoeKernels(device, module);

        pool.slots[si] = .{
            .gpu_idx = dev_idx,
            .queue = queue,
            .signal = signal,
            .kernels = kernels,
            .qad_moe_kernels = qad_moe_kernels,
            .active = true,
        };
    }

    return pool;
}

pub fn acquire(mode: AcquireMode) !?*anyopaque {
    if (@atomicLoad(?*KfdPool, &g_pool, .acquire)) |pool| return @ptrCast(pool);
    if (g_init_failed.load(.acquire)) return if (mode == .required) g_init_err else null;
    lockInit();
    defer unlockInit();
    if (@atomicLoad(?*KfdPool, &g_pool, .acquire)) |pool| return @ptrCast(pool);
    if (g_init_failed.load(.acquire)) return if (mode == .required) g_init_err else null;
    const pool = initPool() catch |err| {
        g_init_err = err;
        g_init_failed.store(true, .release);
        std.debug.print(
            "[hi4_calib_kfd] KFD init failed ({s}); falling back to CPU (set HI2_HI4_KFD_HSACO if {s} is in a custom path)\n",
            .{ @errorName(err), HSACO_FILE },
        );
        if (mode == .required) return err;
        return null;
    };
    @atomicStore(?*KfdPool, &g_pool, pool, .release);
    return @ptrCast(pool);
}

fn poolFromHandle(handle: *anyopaque) *KfdPool {
    return @ptrCast(@alignCast(handle));
}

pub fn activeGpuCount() usize {
    const pool = @atomicLoad(?*KfdPool, &g_pool, .acquire) orelse return 0;
    return pool.num_gpus;
}

pub fn hasQadMoeKernels() bool {
    const raw = (acquire(.auto) catch return false) orelse return false;
    const pool = poolFromHandle(raw);
    if (pool.num_gpus == 0) return false;
    for (0..pool.num_gpus) |si| {
        const slot = &pool.slots[si];
        if (!slot.active or slot.qad_moe_kernels == null) return false;
    }
    return true;
}

fn dispatchAsync(
    pool: *KfdPool,
    slot: *GpuSlot,
    kernel: KernelDesc,
    grid: [3]u32,
    block: [3]u32,
    args: anytype,
    signal: ?*Signal,
    opts: DispatchOpts,
) !void {
    try pool.device.submitKernelEx(
        slot.queue,
        kernel,
        grid,
        block,
        0,
        std.mem.asBytes(&args),
        signal,
        opts,
    );
}

fn acquireSlot(pool: *KfdPool) *GpuSlot {
    const n = pool.num_gpus;
    const start = pool.rr_cursor.fetchAdd(1, .monotonic) % n;
    for (0..n) |off| {
        const idx = (start + off) % n;
        if (pool.slots[idx].tryLock()) return &pool.slots[idx];
    }
    const slot = &pool.slots[start];
    slot.acquireLock();
    return slot;
}

fn dispatch(
    pool: *KfdPool,
    slot: *GpuSlot,
    kernel: KernelDesc,
    grid: [3]u32,
    block: [3]u32,
    args: anytype,
) !void {
    try pool.device.submitKernel(
        slot.queue,
        kernel,
        grid,
        block,
        0,
        std.mem.asBytes(&args),
        &slot.signal,
    );
    try pool.device.waitSignal(slot.queue, &slot.signal, DISPATCH_TIMEOUT_NS);
}

fn ensureBuf(pool: *KfdPool, slot: *GpuSlot, buf_slot: *?GpuBuf, bytes: usize, kind: MemKind) !GpuBuf {
    if (buf_slot.*) |buf| {
        if (buf.size >= bytes and (buf.kind == kind or (kind == .host_vram_bar and buf.kind == .host_pinned))) {
            return buf;
        }
        pool.device.freeMem(buf);
        buf_slot.* = null;
    }
    const alloc_bytes = @max(bytes, 4096);
    const buf = if (kind == .host_vram_bar)
        pool.device.allocMem(slot.gpu_idx, alloc_bytes, kind) catch
            try pool.device.allocMem(slot.gpu_idx, alloc_bytes, @as(MemKind, .host_pinned))
    else
        try pool.device.allocMem(slot.gpu_idx, alloc_bytes, kind);
    buf_slot.* = buf;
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

pub const ResidentWeight = struct {
    slot_idx: usize,
    buf: GpuBuf,
    rows: usize,
    cols: usize,
};

pub fn uploadWeight(
    w: []const f32,
    rows: usize,
    cols: usize,
    gpu_hint: usize,
) !?ResidentWeight {
    if (rows == 0 or cols == 0) return null;
    const elems = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (w.len < elems) return error.InvalidShape;
    const raw = (acquire(.auto) catch return null) orelse return null;
    const pool = poolFromHandle(raw);
    if (pool.num_gpus == 0) return null;
    const slot_idx = gpu_hint % pool.num_gpus;
    const slot = &pool.slots[slot_idx];
    if (!slot.active) return null;
    slot.acquireLock();
    defer slot.releaseLock();

    const bytes = std.math.mul(usize, elems, @sizeOf(f32)) catch return error.InvalidShape;
    const alloc_bytes = @max(bytes, 4096);
    const buf = pool.device.allocMem(slot.gpu_idx, alloc_bytes, @as(MemKind, .host_vram_bar)) catch return null;
    pool.device.copyH2D(buf, 0, bytesOfConstF32(w.ptr, elems)) catch {
        pool.device.freeMem(buf);
        return null;
    };
    return ResidentWeight{
        .slot_idx = slot_idx,
        .buf = buf,
        .rows = rows,
        .cols = cols,
    };
}

pub fn freeWeight(rw: ResidentWeight) void {
    const pool = @atomicLoad(?*KfdPool, &g_pool, .acquire) orelse return;
    if (rw.slot_idx >= pool.num_gpus) return;
    const slot = &pool.slots[rw.slot_idx];
    if (!slot.active) return;
    slot.acquireLock();
    defer slot.releaseLock();
    pool.device.freeMem(rw.buf);
}

fn gemmF32SlotWithVAs(
    pool: *KfdPool,
    slot: *GpuSlot,
    a_va: u64,
    b_va: u64,
    bc: GpuBuf,
    c: []f32,
    m: usize,
    n: usize,
    k: usize,
    ec: usize,
    accumulate: bool,
    transpose_left: bool,
    transpose_right: bool,
) !void {
    if (accumulate) {
        try pool.device.copyH2D(bc, 0, bytesOfF32(c.ptr, ec));
    }
    const flags: u32 = (if (accumulate) @as(u32, 1) else 0) |
        (if (transpose_left) @as(u32, 2) else 0) |
        (if (transpose_right) @as(u32, 4) else 0);
    const args = GemmF32Args{
        .a_va = a_va,
        .b_va = b_va,
        .c_va = bc.va,
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .flags = flags,
    };
    const grid_x = (@as(u32, @intCast(n)) + 63) / 64;
    const grid_y = (@as(u32, @intCast(m)) + 63) / 64;
    try dispatch(pool, slot, slot.kernels.gemm_f32, .{ grid_x, grid_y, 1 }, .{ 256, 1, 1 }, args);
    try pool.device.copyD2H(bytesOfF32(c.ptr, ec), bc, 0);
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
    transpose_right: bool,
) !void {
    const pool = poolFromHandle(handle);
    if (m == 0 or n == 0 or k == 0) return error.InvalidShape;
    const ea = std.math.mul(usize, m, k) catch return error.InvalidShape;
    const eb = std.math.mul(usize, k, n) catch return error.InvalidShape;
    const ec = std.math.mul(usize, m, n) catch return error.InvalidShape;

    const slot = acquireSlot(pool);
    defer slot.releaseLock();

    const ba = try ensureBuf(pool, slot, &slot.buf_a, ea * @sizeOf(f32), .host_vram_bar);
    const bb = try ensureBuf(pool, slot, &slot.buf_b, eb * @sizeOf(f32), .host_vram_bar);
    const bc = try ensureBuf(pool, slot, &slot.buf_c, ec * @sizeOf(f32), .host_pinned);
    try pool.device.copyH2D(ba, 0, bytesOfConstF32(a.ptr, ea));
    try pool.device.copyH2D(bb, 0, bytesOfConstF32(b.ptr, eb));
    try gemmF32SlotWithVAs(pool, slot, ba.va, bb.va, bc, c, m, n, k, ec, accumulate, transpose_left, transpose_right);
}

pub fn gemmF32ResidentB(
    a: []const f32,
    b_res: ResidentWeight,
    c: []f32,
    m: usize,
    n: usize,
    k: usize,
    accumulate: bool,
    transpose_left: bool,
    transpose_right: bool,
) !void {
    if (m == 0 or n == 0 or k == 0) return error.InvalidShape;
    const ea = std.math.mul(usize, m, k) catch return error.InvalidShape;
    const eb = std.math.mul(usize, k, n) catch return error.InvalidShape;
    const ec = std.math.mul(usize, m, n) catch return error.InvalidShape;
    const b_elems = std.math.mul(usize, b_res.rows, b_res.cols) catch return error.InvalidShape;
    if (b_elems != eb or a.len < ea or c.len < ec) return error.InvalidShape;

    const pool = @atomicLoad(?*KfdPool, &g_pool, .acquire) orelse return error.GpuUnavailable;
    if (b_res.slot_idx >= pool.num_gpus) return error.InvalidGpu;
    const slot = &pool.slots[b_res.slot_idx];
    if (!slot.active) return error.GpuUnavailable;
    slot.acquireLock();
    defer slot.releaseLock();

    const ba = try ensureBuf(pool, slot, &slot.buf_a, ea * @sizeOf(f32), .host_vram_bar);
    const bc = try ensureBuf(pool, slot, &slot.buf_c, ec * @sizeOf(f32), .host_pinned);
    try pool.device.copyH2D(ba, 0, bytesOfConstF32(a.ptr, ea));
    try gemmF32SlotWithVAs(pool, slot, ba.va, b_res.buf.va, bc, c, m, n, k, ec, accumulate, transpose_left, transpose_right);
}

pub fn rotateHessianF64(
    handle: *anyopaque,
    in: []const f64,
    cols: usize,
    seed: u32,
    col_off: u32,
    out: []f64,
) !void {
    const pool = poolFromHandle(handle);
    if (cols == 0 or cols % 128 != 0) return error.InvalidShape;
    const elems = std.math.mul(usize, cols, cols) catch return error.InvalidShape;
    const bytes = elems * @sizeOf(f64);
    const slot = &pool.slots[0];
    slot.acquireLock();
    defer slot.releaseLock();

    const ba = try ensureBuf(pool, slot, &slot.buf_a, bytes, .host_vram_bar);
    const bb = try ensureBuf(pool, slot, &slot.buf_b, bytes, .host_vram_bar);
    const bc = try ensureBuf(pool, slot, &slot.buf_c, bytes, .host_pinned);
    try pool.device.copyH2D(ba, 0, bytesOfConstF64(in.ptr, elems));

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
    try dispatch(pool, slot, slot.kernels.rotate_hessian, rot_grid, .{ 128, 1, 1 }, ra);
    var ta = trans_args;
    ta.src_va = bb.va;
    ta.dst_va = ba.va;
    try dispatch(pool, slot, slot.kernels.transpose_f64, trans_grid, .{ 256, 1, 1 }, ta);
    ra.in_va = ba.va;
    ra.out_va = bb.va;
    try dispatch(pool, slot, slot.kernels.rotate_hessian, rot_grid, .{ 128, 1, 1 }, ra);
    ta.src_va = bb.va;
    ta.dst_va = bc.va;
    try dispatch(pool, slot, slot.kernels.transpose_f64, trans_grid, .{ 256, 1, 1 }, ta);
    try pool.device.copyD2H(bytesOfF64(out.ptr, elems), bc, 0);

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
    const pool = poolFromHandle(handle);
    if (rows == 0 or cols == 0 or cols % 128 != 0) return error.InvalidShape;
    const elems = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    const slot = &pool.slots[0];
    slot.acquireLock();
    defer slot.releaseLock();

    const bsrc = try ensureBuf(pool, slot, &slot.buf_a, elems * @sizeOf(f32), .host_vram_bar);
    const bscale = try ensureBuf(pool, slot, &slot.buf_b, rows * @sizeOf(f32), .host_vram_bar);
    const bdst = try ensureBuf(pool, slot, &slot.buf_c, elems * @sizeOf(f32), .host_pinned);
    try pool.device.copyH2D(bsrc, 0, bytesOfConstF32(src.ptr, elems));
    try pool.device.copyH2D(bscale, 0, bytesOfConstF32(row_scale.ptr, rows));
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
    try dispatch(pool, slot, slot.kernels.rotate_weights, .{ grid_x, 1, 1 }, .{ 128, 1, 1 }, args);
    try pool.device.copyD2H(bytesOfF32(dst.ptr, elems), bdst, 0);
}

const GptqCtx = struct {
    pool: *KfdPool,
    slot: *GpuSlot,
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
    if (g.work) |b| g.pool.device.freeMem(b);
    if (g.hgg) |b| g.pool.device.freeMem(b);
    if (g.q_buf) |b| g.pool.device.freeMem(b);
    if (g.e_buf) |b| g.pool.device.freeMem(b);
    if (g.scale_buf) |b| g.pool.device.freeMem(b);
    if (g.p_buf) |b| g.pool.device.freeMem(b);
    std.heap.page_allocator.destroy(g);
}

pub fn gptqCreate(
    rows: usize,
    cols: usize,
    group: usize,
    work: []const f32,
    hgg: []const f32,
) !*anyopaque {
    const pool = @atomicLoad(?*KfdPool, &g_pool, .acquire) orelse return error.GpuUnavailable;
    const slot = &pool.slots[0];
    if (rows == 0 or cols == 0 or group == 0 or group > 32 or cols % group != 0)
        return error.InvalidShape;
    const allocator = std.heap.page_allocator;
    const g = try allocator.create(GptqCtx);
    g.* = .{
        .pool = pool,
        .slot = slot,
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

    slot.acquireLock();
    defer slot.releaseLock();

    g.work = try pool.device.allocMem(slot.gpu_idx, work_elems * @sizeOf(f32), @as(MemKind, .host_pinned));
    try pool.device.copyH2D(g.work.?, 0, bytesOfConstF32(work.ptr, work_elems));
    g.hgg = try pool.device.allocMem(slot.gpu_idx, hgg_elems * @sizeOf(f32), @as(MemKind, .host_pinned));
    try pool.device.copyH2D(g.hgg.?, 0, bytesOfConstF32(hgg.ptr, hgg_elems));
    const q_bytes = rows * group;
    g.q_buf = try pool.device.allocMem(slot.gpu_idx, q_bytes, @as(MemKind, .host_pinned));
    g.e_buf = try pool.device.allocMem(slot.gpu_idx, q_bytes * @sizeOf(f32), @as(MemKind, .host_pinned));
    g.scale_buf = try pool.device.allocMem(slot.gpu_idx, rows * @sizeOf(f32), @as(MemKind, .host_pinned));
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
    g.slot.acquireLock();
    defer g.slot.releaseLock();
    try dispatch(g.pool, g.slot, g.slot.kernels.group_search, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, args);
    try g.pool.device.copyD2H(std.mem.sliceAsBytes(out_q), g.q_buf.?, 0);
    try g.pool.device.copyD2H(std.mem.sliceAsBytes(out_scale), g.scale_buf.?, 0);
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
    g.slot.acquireLock();
    defer g.slot.releaseLock();
    const bp = try ensureBuf(g.pool, g.slot, &g.p_buf, elems * @sizeOf(f32), .host_pinned);
    try g.pool.device.copyH2D(bp, 0, bytesOfConstF32(p_cols.ptr, elems));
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
        g.pool,
        g.slot,
        g.slot.kernels.gptq_update,
        .{ tiles_x * tiles_y, 1, 1 },
        .{ 256, 1, 1 },
        args,
    );
}

pub fn moeGpuForwardBatch(
    slot_idx: usize,
    x1_in: []const f32,
    eff1_table: []const f32,
    eff2_table: []const f32,
    row_expert: []const u32,
    row_offsets: []const u32,
    experts: []const MoeExpertGpuDesc,
    total_rows: usize,
    lat_d: usize,
    hid_d: usize,
    clamp_scale: f32,
    want_grad: bool,
    y2_out: []f32,
) !MoeBatchToken {
    if (lat_d == 0 or hid_d == 0 or lat_d % 128 != 0 or hid_d % 128 != 0) return error.InvalidShape;
    if (experts.len == 0 or row_offsets.len != experts.len + 1) return error.InvalidShape;
    if (row_expert.len != total_rows or x1_in.len != total_rows * lat_d or y2_out.len != total_rows * lat_d) {
        return error.InvalidShape;
    }
    if (eff1_table.len != experts.len * hid_d or eff2_table.len != experts.len * lat_d) {
        return error.InvalidShape;
    }

    const pool = @atomicLoad(?*KfdPool, &g_pool, .acquire) orelse return error.GpuUnavailable;
    if (slot_idx >= pool.num_gpus) return error.InvalidGpu;
    const slot = &pool.slots[slot_idx];
    if (!slot.active) return error.InvalidGpu;
    const qk = slot.qad_moe_kernels orelse return error.Unsupported;

    slot.acquireLock();
    defer slot.releaseLock();
    const ws = &slot.moe_ws;
    ws.valid_for_bwd = false;

    if (total_rows == 0) {
        ws.generation +%= 1;
        ws.total_rows = 0;
        ws.num_experts = experts.len;
        ws.lat_d = lat_d;
        ws.hid_d = hid_d;
        ws.clamp_scale = clamp_scale;
        ws.valid_for_bwd = want_grad;
        return .{
            .slot_idx = slot_idx,
            .generation = ws.generation,
            .total_rows = 0,
            .num_experts = experts.len,
            .lat_d = lat_d,
            .hid_d = hid_d,
        };
    }

    const rows_lat_bytes = std.math.mul(usize, total_rows * lat_d, @sizeOf(f32)) catch return error.InvalidShape;
    const rows_hid_bytes = std.math.mul(usize, total_rows * hid_d, @sizeOf(f32)) catch return error.InvalidShape;
    const aux1_bytes = if (want_grad) rows_lat_bytes else total_rows * @sizeOf(f32);
    const aux2_bytes = if (want_grad) rows_hid_bytes else total_rows * @sizeOf(f32);

    const b_x1_in = try ensureBuf(pool, slot, &ws.x1_in, rows_lat_bytes, .host_vram_bar);
    const b_y2_out = try ensureBuf(pool, slot, &ws.y2_out, rows_lat_bytes, .host_pinned);
    const b_eff1 = try ensureBuf(pool, slot, &ws.eff1, eff1_table.len * @sizeOf(f32), .host_vram_bar);
    const b_eff2 = try ensureBuf(pool, slot, &ws.eff2, eff2_table.len * @sizeOf(f32), .host_vram_bar);
    const b_row_expert = try ensureBuf(pool, slot, &ws.row_expert, row_expert.len * @sizeOf(u32), .host_vram_bar);
    const b_row_offsets = try ensureBuf(pool, slot, &ws.row_offsets, row_offsets.len * @sizeOf(u32), .host_vram_bar);

    const b_x1_q = try ensureBuf(pool, slot, &ws.x1_q, rows_lat_bytes, .device_cached);
    const b_aux1 = try ensureBuf(pool, slot, &ws.aux1, aux1_bytes, .device_cached);
    const b_w1_y_pre = try ensureBuf(pool, slot, &ws.w1_y_pre, rows_hid_bytes, .device_cached);
    const b_w1_out_pre = if (want_grad)
        try ensureBuf(pool, slot, &ws.w1_out_pre, rows_hid_bytes, .device_cached)
    else
        null;
    const b_x2_in = try ensureBuf(pool, slot, &ws.x2_in, rows_hid_bytes, .device_cached);
    const b_x2_q = try ensureBuf(pool, slot, &ws.x2_q, rows_hid_bytes, .device_cached);
    const b_aux2 = try ensureBuf(pool, slot, &ws.aux2, aux2_bytes, .device_cached);
    const b_w2_y_pre = try ensureBuf(pool, slot, &ws.w2_y_pre, rows_lat_bytes, .device_cached);

    try pool.device.copyH2D(b_x1_in, 0, std.mem.sliceAsBytes(x1_in));
    try pool.device.copyH2D(b_eff1, 0, std.mem.sliceAsBytes(eff1_table));
    try pool.device.copyH2D(b_eff2, 0, std.mem.sliceAsBytes(eff2_table));
    try pool.device.copyH2D(b_row_expert, 0, std.mem.sliceAsBytes(row_expert));
    try pool.device.copyH2D(b_row_offsets, 0, std.mem.sliceAsBytes(row_offsets));

    // Stage 1: w1 FWHT-128 + RFS/quant (uniform single launch when all experts match)
    const uniform_w1 = blk: {
        const s0 = experts[0].w1_col_seed;
        const o0 = experts[0].w1_col_off;
        const a0 = experts[0].w1_rfs_a;
        for (experts[1..]) |e| {
            if (e.w1_col_seed != s0 or e.w1_col_off != o0 or e.w1_rfs_a != a0) break :blk false;
        }
        break :blk true;
    };
    const want_grad_u32: u32 = if (want_grad) 1 else 0;
    const aux1_stride: usize = if (want_grad) lat_d else 1;
    if (uniform_w1) {
        try dispatchAsync(
            pool,
            slot,
            qk.fwht128_rfs,
            .{ @intCast(total_rows), 1, 1 },
            .{ 128, 1, 1 },
            QadFwhtRfsArgs{
                .src_va = b_x1_in.va,
                .out_q_va = b_x1_q.va,
                .out_aux_va = b_aux1.va,
                .rows = @intCast(total_rows),
                .cols = @intCast(lat_d),
                .seed = experts[0].w1_col_seed,
                .col_off = experts[0].w1_col_off,
                .rfs_a = experts[0].w1_rfs_a,
                .want_grad = want_grad_u32,
            },
            null,
            .{ .barrier = true },
        );
    } else {
        var first_w1_fwht = true;
        for (experts) |e| {
            if (e.row_count == 0) continue;
            const r0: u64 = e.row_start;
            try dispatchAsync(
                pool,
                slot,
                qk.fwht128_rfs,
                .{ e.row_count, 1, 1 },
                .{ 128, 1, 1 },
                QadFwhtRfsArgs{
                    .src_va = b_x1_in.va + r0 * lat_d * @sizeOf(f32),
                    .out_q_va = b_x1_q.va + r0 * lat_d * @sizeOf(f32),
                    .out_aux_va = b_aux1.va + r0 * aux1_stride * @sizeOf(f32),
                    .rows = e.row_count,
                    .cols = @intCast(lat_d),
                    .seed = e.w1_col_seed,
                    .col_off = e.w1_col_off,
                    .rfs_a = e.w1_rfs_a,
                    .want_grad = want_grad_u32,
                },
                null,
                .{ .barrier = first_w1_fwht },
            );
            first_w1_fwht = false;
        }
    }

    // Stage 2: w1 GEMMs across CUs (barrier only on first non-empty expert)
    var first_w1_gemm = true;
    const grid_x_w1: u32 = @intCast((hid_d + 63) / 64);
    for (experts) |e| {
        if (e.row_count == 0) continue;
        const r0: u64 = e.row_start;
        const grid_y_w1: u32 = (e.row_count + 63) / 64;
        try dispatchAsync(
            pool,
            slot,
            slot.kernels.gemm_f32,
            .{ grid_x_w1, grid_y_w1, 1 },
            .{ 256, 1, 1 },
            GemmF32Args{
                .a_va = b_x1_q.va + r0 * lat_d * @sizeOf(f32),
                .b_va = e.w1_va,
                .c_va = b_w1_y_pre.va + r0 * hid_d * @sizeOf(f32),
                .m = e.row_count,
                .n = @intCast(hid_d),
                .k = @intCast(lat_d),
                .flags = 4, // transpose_right = true
            },
            null,
            .{ .barrier = first_w1_gemm },
        );
        first_w1_gemm = false;
    }

    // Stage 3: w1 scale_mult + clamped_relu2
    try dispatchAsync(
        pool,
        slot,
        qk.scale_act,
        .{ @intCast((total_rows * hid_d + 255) / 256), 1, 1 },
        .{ 256, 1, 1 },
        QadScaleActArgs{
            .y_pre_va = b_w1_y_pre.va,
            .dx_va = if (want_grad) 0 else b_aux1.va,
            .eff_table_va = b_eff1.va,
            .row_expert_va = b_row_expert.va,
            .out_pre_va = if (b_w1_out_pre) |b| b.va else 0,
            .out_act_va = b_x2_in.va,
            .rows = @intCast(total_rows),
            .cols = @intCast(hid_d),
            .clamp_scale = clamp_scale,
            .flags = if (want_grad) @as(u32, 2 | 4) else @as(u32, 1 | 2),
        },
        null,
        .{ .barrier = true },
    );

    // Stage 4: w2 FWHT-128 + RFS/quant
    const uniform_w2 = blk: {
        const s0 = experts[0].w2_col_seed;
        const o0 = experts[0].w2_col_off;
        const a0 = experts[0].w2_rfs_a;
        for (experts[1..]) |e| {
            if (e.w2_col_seed != s0 or e.w2_col_off != o0 or e.w2_rfs_a != a0) break :blk false;
        }
        break :blk true;
    };
    const aux2_stride: usize = if (want_grad) hid_d else 1;
    if (uniform_w2) {
        try dispatchAsync(
            pool,
            slot,
            qk.fwht128_rfs,
            .{ @intCast(total_rows), 1, 1 },
            .{ 128, 1, 1 },
            QadFwhtRfsArgs{
                .src_va = b_x2_in.va,
                .out_q_va = b_x2_q.va,
                .out_aux_va = b_aux2.va,
                .rows = @intCast(total_rows),
                .cols = @intCast(hid_d),
                .seed = experts[0].w2_col_seed,
                .col_off = experts[0].w2_col_off,
                .rfs_a = experts[0].w2_rfs_a,
                .want_grad = want_grad_u32,
            },
            null,
            .{ .barrier = true },
        );
    } else {
        var first_w2_fwht = true;
        for (experts) |e| {
            if (e.row_count == 0) continue;
            const r0: u64 = e.row_start;
            try dispatchAsync(
                pool,
                slot,
                qk.fwht128_rfs,
                .{ e.row_count, 1, 1 },
                .{ 128, 1, 1 },
                QadFwhtRfsArgs{
                    .src_va = b_x2_in.va + r0 * hid_d * @sizeOf(f32),
                    .out_q_va = b_x2_q.va + r0 * hid_d * @sizeOf(f32),
                    .out_aux_va = b_aux2.va + r0 * aux2_stride * @sizeOf(f32),
                    .rows = e.row_count,
                    .cols = @intCast(hid_d),
                    .seed = e.w2_col_seed,
                    .col_off = e.w2_col_off,
                    .rfs_a = e.w2_rfs_a,
                    .want_grad = want_grad_u32,
                },
                null,
                .{ .barrier = first_w2_fwht },
            );
            first_w2_fwht = false;
        }
    }

    // Stage 5: w2 GEMMs across CUs
    var first_w2_gemm = true;
    const grid_x_w2: u32 = @intCast((lat_d + 63) / 64);
    for (experts) |e| {
        if (e.row_count == 0) continue;
        const r0: u64 = e.row_start;
        const grid_y_w2: u32 = (e.row_count + 63) / 64;
        try dispatchAsync(
            pool,
            slot,
            slot.kernels.gemm_f32,
            .{ grid_x_w2, grid_y_w2, 1 },
            .{ 256, 1, 1 },
            GemmF32Args{
                .a_va = b_x2_q.va + r0 * hid_d * @sizeOf(f32),
                .b_va = e.w2_va,
                .c_va = b_w2_y_pre.va + r0 * lat_d * @sizeOf(f32),
                .m = e.row_count,
                .n = @intCast(lat_d),
                .k = @intCast(hid_d),
                .flags = 4, // transpose_right = true
            },
            null,
            .{ .barrier = first_w2_gemm },
        );
        first_w2_gemm = false;
    }

    // Stage 6: w2 scale -> y2_out, single final signal + doorbell flush
    try dispatchAsync(
        pool,
        slot,
        qk.scale_act,
        .{ @intCast((total_rows * lat_d + 255) / 256), 1, 1 },
        .{ 256, 1, 1 },
        QadScaleActArgs{
            .y_pre_va = b_w2_y_pre.va,
            .dx_va = if (want_grad) 0 else b_aux2.va,
            .eff_table_va = b_eff2.va,
            .row_expert_va = b_row_expert.va,
            .out_pre_va = b_y2_out.va,
            .out_act_va = 0,
            .rows = @intCast(total_rows),
            .cols = @intCast(lat_d),
            .clamp_scale = clamp_scale,
            .flags = if (want_grad) @as(u32, 4) else @as(u32, 1 | 4),
        },
        &slot.signal,
        .{ .barrier = true, .flush_doorbell = true },
    );
    try pool.device.waitSignal(slot.queue, &slot.signal, DISPATCH_TIMEOUT_NS);
    try pool.device.copyD2H(std.mem.sliceAsBytes(y2_out), b_y2_out, 0);

    ws.generation +%= 1;
    ws.total_rows = total_rows;
    ws.num_experts = experts.len;
    ws.lat_d = lat_d;
    ws.hid_d = hid_d;
    ws.clamp_scale = clamp_scale;
    ws.valid_for_bwd = want_grad;
    return .{
        .slot_idx = slot_idx,
        .generation = ws.generation,
        .total_rows = total_rows,
        .num_experts = experts.len,
        .lat_d = lat_d,
        .hid_d = hid_d,
    };
}

pub fn moeGpuBackwardBatch(
    token: MoeBatchToken,
    experts: []const MoeExpertGpuDesc,
    grad_y2: []const f32,
    grad_eff1_out: []f32,
    grad_eff2_out: []f32,
) !void {
    const total_rows = token.total_rows;
    const lat_d = token.lat_d;
    const hid_d = token.hid_d;
    if (experts.len != token.num_experts) return error.InvalidShape;
    if (grad_y2.len != total_rows * lat_d or
        grad_eff1_out.len != experts.len * hid_d or
        grad_eff2_out.len != experts.len * lat_d)
    {
        return error.InvalidShape;
    }

    const pool = @atomicLoad(?*KfdPool, &g_pool, .acquire) orelse return error.GpuUnavailable;
    if (token.slot_idx >= pool.num_gpus) return error.InvalidGpu;
    const slot = &pool.slots[token.slot_idx];
    if (!slot.active) return error.InvalidGpu;
    const qk = slot.qad_moe_kernels orelse return error.Unsupported;

    slot.acquireLock();
    defer slot.releaseLock();
    const ws = &slot.moe_ws;
    if (!ws.valid_for_bwd or
        ws.generation != token.generation or
        ws.total_rows != total_rows or
        ws.num_experts != experts.len or
        ws.lat_d != lat_d or
        ws.hid_d != hid_d)
    {
        return error.InvalidState;
    }
    ws.valid_for_bwd = false;

    if (total_rows == 0) {
        @memset(grad_eff1_out, 0.0);
        @memset(grad_eff2_out, 0.0);
        return;
    }

    const total_hid_u32 = std.math.cast(u32, total_rows * hid_d) orelse return error.InvalidShape;
    const rows_lat_bytes = total_rows * lat_d * @sizeOf(f32);
    const b_y2 = ws.y2_out orelse return error.InvalidState;
    const b_w2_y_pre = ws.w2_y_pre orelse return error.InvalidState;
    const b_eff2 = ws.eff2 orelse return error.InvalidState;
    const b_eff1 = ws.eff1 orelse return error.InvalidState;
    const b_row_offsets = ws.row_offsets orelse return error.InvalidState;
    const b_aux2 = ws.aux2 orelse return error.InvalidState;
    const b_w1_out_pre = ws.w1_out_pre orelse return error.InvalidState;
    const b_w1_y_pre = ws.w1_y_pre orelse return error.InvalidState;
    const b_x2_q = ws.x2_q orelse return error.InvalidState;
    const b_x2_in = ws.x2_in orelse return error.InvalidState;

    const b_grad_raw2 = try ensureBuf(pool, slot, &ws.grad_raw2, rows_lat_bytes, .device_cached);
    const b_grad_eff1 = try ensureBuf(pool, slot, &ws.grad_eff1, experts.len * hid_d * @sizeOf(f32), .host_pinned);
    const b_grad_eff2 = try ensureBuf(pool, slot, &ws.grad_eff2, experts.len * lat_d * @sizeOf(f32), .host_pinned);

    try pool.device.copyH2D(b_y2, 0, std.mem.sliceAsBytes(grad_y2));

    // Stage 1: w2 accum_scale + grad_raw2
    try dispatchAsync(
        pool,
        slot,
        qk.accum_scale,
        .{ @intCast((lat_d + 255) / 256), @intCast(experts.len), 1 },
        .{ 256, 1, 1 },
        QadAccumScaleArgs{
            .grad_out_va = b_y2.va,
            .y_pre_va = b_w2_y_pre.va,
            .eff_table_va = b_eff2.va,
            .row_offsets_va = b_row_offsets.va,
            .grad_eff_va = b_grad_eff2.va,
            .grad_raw_va = b_grad_raw2.va,
            .cols = @intCast(lat_d),
            .num_experts = @intCast(experts.len),
        },
        null,
        .{ .barrier = true },
    );

    // Stage 2: w2 dX GEMMs (reuse x2_q buffer as grad_rot2)
    var first_w2_dx = true;
    const grid_x_dx: u32 = @intCast((hid_d + 63) / 64);
    for (experts) |e| {
        if (e.row_count == 0) continue;
        const r0: u64 = e.row_start;
        const grid_y_dx: u32 = (e.row_count + 63) / 64;
        try dispatchAsync(
            pool,
            slot,
            slot.kernels.gemm_f32,
            .{ grid_x_dx, grid_y_dx, 1 },
            .{ 256, 1, 1 },
            GemmF32Args{
                .a_va = b_grad_raw2.va + r0 * lat_d * @sizeOf(f32),
                .b_va = e.w2_va,
                .c_va = b_x2_q.va + r0 * hid_d * @sizeOf(f32),
                .m = e.row_count,
                .n = @intCast(hid_d),
                .k = @intCast(lat_d),
                .flags = 0, // grad_raw2 * W2 (no transpose)
            },
            null,
            .{ .barrier = first_w2_dx },
        );
        first_w2_dx = false;
    }

    // Stage 3: w2 RFS unrot128 bwd -> reuse x2_in as grad_act1
    const uniform_w2 = blk: {
        const s0 = experts[0].w2_col_seed;
        const o0 = experts[0].w2_col_off;
        for (experts[1..]) |e| {
            if (e.w2_col_seed != s0 or e.w2_col_off != o0) break :blk false;
        }
        break :blk true;
    };
    if (uniform_w2) {
        try dispatchAsync(
            pool,
            slot,
            qk.rfs_unrot_bwd,
            .{ @intCast(total_rows), 1, 1 },
            .{ 128, 1, 1 },
            QadRfsUnrotBwdArgs{
                .grad_rot_va = b_x2_q.va,
                .g_saved_va = b_aux2.va,
                .out_va = b_x2_in.va,
                .rows = @intCast(total_rows),
                .cols = @intCast(hid_d),
                .seed = experts[0].w2_col_seed,
                .col_off = experts[0].w2_col_off,
            },
            null,
            .{ .barrier = true },
        );
    } else {
        var first_unrot = true;
        for (experts) |e| {
            if (e.row_count == 0) continue;
            const r0: u64 = e.row_start;
            try dispatchAsync(
                pool,
                slot,
                qk.rfs_unrot_bwd,
                .{ e.row_count, 1, 1 },
                .{ 128, 1, 1 },
                QadRfsUnrotBwdArgs{
                    .grad_rot_va = b_x2_q.va + r0 * hid_d * @sizeOf(f32),
                    .g_saved_va = b_aux2.va + r0 * hid_d * @sizeOf(f32),
                    .out_va = b_x2_in.va + r0 * hid_d * @sizeOf(f32),
                    .rows = e.row_count,
                    .cols = @intCast(hid_d),
                    .seed = e.w2_col_seed,
                    .col_off = e.w2_col_off,
                },
                null,
                .{ .barrier = first_unrot },
            );
            first_unrot = false;
        }
    }

    // Stage 4: clamped_relu2_bwd -> reuse x2_q as grad_pre1
    try dispatchAsync(
        pool,
        slot,
        qk.clamped_relu2_bwd,
        .{ (total_hid_u32 + 255) / 256, 1, 1 },
        .{ 256, 1, 1 },
        QadActBwdArgs{
            .x_va = b_w1_out_pre.va,
            .grad_act_va = b_x2_in.va,
            .grad_x_va = b_x2_q.va,
            .total_elems = total_hid_u32,
            .clamp_scale = ws.clamp_scale,
        },
        null,
        .{ .barrier = true },
    );

    // Stage 5: w1 accum_scale (grad_raw_va = 0), single final signal + doorbell flush
    try dispatchAsync(
        pool,
        slot,
        qk.accum_scale,
        .{ @intCast((hid_d + 255) / 256), @intCast(experts.len), 1 },
        .{ 256, 1, 1 },
        QadAccumScaleArgs{
            .grad_out_va = b_x2_q.va,
            .y_pre_va = b_w1_y_pre.va,
            .eff_table_va = b_eff1.va,
            .row_offsets_va = b_row_offsets.va,
            .grad_eff_va = b_grad_eff1.va,
            .grad_raw_va = 0,
            .cols = @intCast(hid_d),
            .num_experts = @intCast(experts.len),
        },
        &slot.signal,
        .{ .barrier = true, .flush_doorbell = true },
    );
    try pool.device.waitSignal(slot.queue, &slot.signal, DISPATCH_TIMEOUT_NS);
    try pool.device.copyD2H(std.mem.sliceAsBytes(grad_eff1_out), b_grad_eff1, 0);
    try pool.device.copyD2H(std.mem.sliceAsBytes(grad_eff2_out), b_grad_eff2, 0);
}

pub fn deinit() void {
    lockInit();
    defer unlockInit();
    if (@atomicLoad(?*KfdPool, &g_pool, .acquire)) |pool| {
        for (0..pool.num_gpus) |si| {
            const slot = &pool.slots[si];
            if (!slot.active) continue;
            if (slot.buf_a) |b| pool.device.freeMem(b);
            if (slot.buf_b) |b| pool.device.freeMem(b);
            if (slot.buf_c) |b| pool.device.freeMem(b);
            slot.moe_ws.freeAll(pool.device);
            pool.device.freeSignal(slot.gpu_idx, slot.signal);
            pool.device.destroyQueue(slot.queue);
            slot.active = false;
        }
        pool.device.deinit();
        std.heap.page_allocator.destroy(pool);
        @atomicStore(?*KfdPool, &g_pool, null, .release);
    }
    g_init_failed.store(false, .release);
}

test "kfd backend compiles and exposes calibration surface" {
    if (builtin.os.tag != .linux) return;
    _ = &acquire;
    _ = &activeGpuCount;
    _ = &hasQadMoeKernels;
    _ = &gemmF32;
    _ = &uploadWeight;
    _ = &freeWeight;
    _ = &gemmF32ResidentB;
    _ = &moeGpuForwardBatch;
    _ = &moeGpuBackwardBatch;
    _ = &rotateHessianF64;
    _ = &rotateWeightsF32;
    _ = &gptqCreate;
    _ = &gptqDestroy;
    _ = &gptqSearch;
    _ = &gptqUpdate;
    _ = &deinit;
}

test "kfd resident weight forward and backward GEMM parity" {
    if (builtin.os.tag != .linux) return;
    const alloc = std.testing.allocator;
    const rows: usize = 71;
    const cols: usize = 67;
    const m: usize = 19;

    const w = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w);
    for (w, 0..) |*v, i| v.* = 0.04 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.19);

    const rw = (try uploadWeight(w, rows, cols, 0)) orelse return;
    defer freeWeight(rw);

    // Forward: C[m, rows] = X[m, cols] * W[rows, cols]^T (transpose_right = true)
    const x = try alloc.alloc(f32, m * cols);
    defer alloc.free(x);
    for (x, 0..) |*v, i| v.* = 0.05 * @cos(@as(f32, @floatFromInt(i + 2)) * 0.11);
    const y_gpu = try alloc.alloc(f32, m * rows);
    defer alloc.free(y_gpu);
    @memset(y_gpu, 0.0);
    try gemmF32ResidentB(x, rw, y_gpu, m, rows, cols, false, false, true);
    for (0..m) |ri| {
        for (0..rows) |ci| {
            var acc: f64 = 0.0;
            for (0..cols) |kk| acc += @as(f64, x[ri * cols + kk]) * @as(f64, w[ci * cols + kk]);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), y_gpu[ri * rows + ci], 1e-4);
        }
    }

    // Backward grad_x: dX[m, cols] = G[m, rows] * W[rows, cols] (transpose_right = false)
    const g = try alloc.alloc(f32, m * rows);
    defer alloc.free(g);
    for (g, 0..) |*v, i| v.* = 0.03 * @sin(@as(f32, @floatFromInt(i + 7)) * 0.23);
    const gx_gpu = try alloc.alloc(f32, m * cols);
    defer alloc.free(gx_gpu);
    @memset(gx_gpu, 0.0);
    try gemmF32ResidentB(g, rw, gx_gpu, m, cols, rows, false, false, false);
    for (0..m) |ri| {
        for (0..cols) |ci| {
            var acc: f64 = 0.0;
            for (0..rows) |kk| acc += @as(f64, g[ri * rows + kk]) * @as(f64, w[kk * cols + ci]);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc)), gx_gpu[ri * cols + ci], 1e-4);
        }
    }
}

test "kfd hsaco search paths include quantizer zig-out layout" {
    var has_quantizer_zig_out = false;
    var has_parent_hsaco = false;
    for (EXE_REL_HSACO_DIRS) |rel| {
        if (std.mem.eql(u8, rel, "../../../../zig-out/hsaco")) has_quantizer_zig_out = true;
        if (std.mem.eql(u8, rel, "../hsaco")) has_parent_hsaco = true;
    }
    try std.testing.expect(has_quantizer_zig_out);
    try std.testing.expect(has_parent_hsaco);
}
