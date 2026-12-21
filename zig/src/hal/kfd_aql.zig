const std = @import("std");
const linux = std.os.linux;
const build_options = @import("build_options");
const BLIT_COPY_RDNA2_HSACO: []const u8 = @embedFile("blit_copy_rdna2_hsaco");
const BLIT_COPY_RDNA3_HSACO: []const u8 = @embedFile("blit_copy_rdna3_hsaco");
const BLIT_HALF_BYTES: usize = 16 * 1024 * 1024;
const BLIT_STAGE_BYTES: usize = 2 * BLIT_HALF_BYTES;
const BlitCopyArgs = extern struct {
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
};
const BlitBatchArgs = extern struct {
    descs_va: u64,
    count_va: u64,
    max_descs: u32,
    pad: u32 = 0,
};
comptime {
    if (@sizeOf(BlitBatchArgs) != 24) @compileError("BlitBatchArgs must be 24 bytes");
}
const hal = @import("hal.zig");
pub const elf_hsaco = @import("elf_hsaco.zig");

const HSA_PACKET_TYPE_KERNEL_DISPATCH: u16 = 2;
const HSA_PACKET_TYPE_BARRIER_AND: u16 = 3;
const HSA_PACKET_HEADER_BARRIER_SHIFT: u4 = 8;
const HSA_PACKET_HEADER_SCACQUIRE_SHIFT: u4 = 9;
const HSA_PACKET_HEADER_SCRELEASE_SHIFT: u4 = 11;
const HSA_FENCE_SCOPE_AGENT: u16 = 1;
const HSA_FENCE_SCOPE_SYSTEM: u16 = 2;

fn buildPacketHeader(pkt_type: u16, opts: hal.DispatchOpts, acq: hal.FenceScope, rel: hal.FenceScope) u16 {
    var header: u16 = pkt_type;
    if (opts.barrier) header |= @as(u16, 1) << HSA_PACKET_HEADER_BARRIER_SHIFT;
    header |= @as(u16, @backingInt(acq)) << HSA_PACKET_HEADER_SCACQUIRE_SHIFT;
    header |= @as(u16, @backingInt(rel)) << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
    return header;
}

fn buildDispatchHeader(opts: hal.DispatchOpts, acq: hal.FenceScope, rel: hal.FenceScope) u16 {
    return buildPacketHeader(HSA_PACKET_TYPE_KERNEL_DISPATCH, opts, acq, rel);
}

fn buildBarrierHeader(opts: hal.DispatchOpts, acq: hal.FenceScope, rel: hal.FenceScope) u16 {
    return buildPacketHeader(HSA_PACKET_TYPE_BARRIER_AND, opts, acq, rel);
}

const QUEUE_PACKETS: u32 = 65536;
const RING_BYTES: usize = @as(usize, QUEUE_PACKETS) * 64;
const KERNARG_RING_BYTES: usize = 64 * 1024 * 1024;
const DEFAULT_CWSR_SIZE: u32 = 0x17ef000;
const DEFAULT_CTL_STACK_SIZE: u32 = 0x7000;

const KFD_IOC_QUEUE_TYPE_COMPUTE_AQL: u32 = 0x2;
const KFD_MAX_QUEUE_PERCENTAGE: u32 = 100;

const KFD_IOC_ALLOC_MEM_FLAGS_VRAM: u32 = 1 << 0;
const KFD_IOC_ALLOC_MEM_FLAGS_GTT: u32 = 1 << 1;
const KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP: u32 = 1 << 4;
const KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE: u32 = 1 << 31;
const KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE: u32 = 1 << 30;
const KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC: u32 = 1 << 29;
const KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE: u32 = 1 << 28;
const KFD_IOC_ALLOC_MEM_FLAGS_COHERENT: u32 = 1 << 26;
const KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED: u32 = 1 << 25;

fn kfdIoc(comptime dir: u32, comptime nr: u8, comptime T: type) u32 {
    return (dir << 30) | (@as(u32, @sizeOf(T)) << 16) | (@as(u32, 'K') << 8) | nr;
}
fn kfdIor(comptime nr: u8, comptime T: type) u32 {
    return kfdIoc(2, nr, T);
}
fn kfdIow(comptime nr: u8, comptime T: type) u32 {
    return kfdIoc(1, nr, T);
}
fn kfdIowr(comptime nr: u8, comptime T: type) u32 {
    return kfdIoc(3, nr, T);
}
const drmIow = hal.drmIow;
const drmIowr = hal.drmIowr;

const KfdGetVersionArgs = extern struct {
    major_version: u32 = 0,
    minor_version: u32 = 0,
};

const KfdCreateQueueArgs = extern struct {
    ring_base_address: u64,
    write_pointer_address: u64,
    read_pointer_address: u64,
    doorbell_offset: u64 = 0,
    ring_size: u32,
    gpu_id: u32,
    queue_type: u32,
    queue_percentage: u32,
    queue_priority: u32,
    queue_id: u32 = 0,
    eop_buffer_address: u64,
    eop_buffer_size: u64,
    ctx_save_restore_address: u64,
    ctx_save_restore_size: u32,
    ctl_stack_size: u32,
    sdma_engine_id: u32 = 0,
    metadata_ring_size: u32 = 0,
};

const KfdDestroyQueueArgs = extern struct {
    queue_id: u32,
    pad: u32 = 0,
};

const KfdSetMemoryPolicyArgs = extern struct {
    alternate_aperture_base: u64,
    alternate_aperture_size: u64,
    gpu_id: u32,
    default_policy: u32,
    alternate_policy: u32,
    misc_process_flag: u32 = 0,
};

const KfdProcessDeviceApertures = extern struct {
    lds_base: u64 = 0,
    lds_limit: u64 = 0,
    scratch_base: u64 = 0,
    scratch_limit: u64 = 0,
    gpuvm_base: u64 = 0,
    gpuvm_limit: u64 = 0,
    gpu_id: u32 = 0,
    pad: u32 = 0,
};

const KfdGetProcessAperturesNewArgs = extern struct {
    kfd_process_device_apertures_ptr: u64,
    num_of_nodes: u32,
    pad: u32 = 0,
};

const KfdAcquireVmArgs = extern struct {
    drm_fd: u32,
    gpu_id: u32,
};

const KfdAllocMemoryOfGpuArgs = extern struct {
    va_addr: u64,
    size: u64,
    handle: u64 = 0,
    mmap_offset: u64 = 0,
    gpu_id: u32,
    flags: u32,
};

const KfdFreeMemoryOfGpuArgs = extern struct {
    handle: u64,
};

const KfdMapMemoryToGpuArgs = extern struct {
    handle: u64,
    device_ids_array_ptr: u64,
    n_devices: u32,
    n_success: u32 = 0,
};

const KfdImportDmabufArgs = extern struct {
    va_addr: u64,
    handle: u64 = 0,
    gpu_id: u32,
    dmabuf_fd: u32,
};

const KfdSvmAttr = extern struct {
    type: u32,
    value: u32,
};

const KfdSvmArgs6 = extern struct {
    start_addr: u64,
    size: u64,
    op: u32,
    nattr: u32,
    attrs: [6]KfdSvmAttr,
};

const KfdSetScratchBackingVaArgs = extern struct {
    va_addr: u64,
    gpu_id: u32,
    pad: u32 = 0,
};

const KfdSetTrapHandlerArgs = extern struct {
    tba_addr: u64,
    tma_addr: u64,
    gpu_id: u32,
    pad: u32 = 0,
};

const KfdClockCountersArgs = extern struct {
    gpu_clock_counter: u64 = 0,
    cpu_clock_counter: u64 = 0,
    system_clock_counter: u64 = 0,
    system_clock_freq: u64 = 0,
    gpu_id: u32 = 0,
    pad: u32 = 0,
};

const KfdSmiEventsArgs = extern struct {
    gpuid: u32 = 0,
    anon_fd: u32 = 0,
};

const DrmAmdgpuGemCreateIn = extern struct {
    bo_size: u64,
    alignment: u64,
    domains: u64,
    domain_flags: u64,
};

const DrmAmdgpuGemCreateOut = extern struct {
    handle: u32,
    pad: u32 = 0,
};

const DrmAmdgpuGemCreate = extern union {
    in: DrmAmdgpuGemCreateIn,
    out: DrmAmdgpuGemCreateOut,
};

const DrmAmdgpuGemWaitIdle = extern struct {
    handle: u32,
    flags: u32,
    timeout: u64,
};

const DrmGemClose = extern struct {
    handle: u32,
    pad: u32 = 0,
};

const AMDGPU_GEM_DOMAIN_VRAM: u64 = 0x4;
const AMDGPU_GEM_CREATE_VRAM_CLEARED: u64 = 0x8;
const DRM_IOCTL_AMDGPU_GEM_CREATE = drmIowr(0x40 + 0x00, DrmAmdgpuGemCreate);
const DRM_IOCTL_AMDGPU_GEM_WAIT_IDLE = drmIowr(0x40 + 0x07, DrmAmdgpuGemWaitIdle);
const DRM_IOCTL_GEM_CLOSE = drmIow(0x09, DrmGemClose);

const IOC_GET_VERSION = kfdIor(0x01, KfdGetVersionArgs);
const IOC_CREATE_QUEUE = kfdIowr(0x02, KfdCreateQueueArgs);
const IOC_DESTROY_QUEUE = kfdIowr(0x03, KfdDestroyQueueArgs);
const IOC_SET_MEMORY_POLICY = kfdIow(0x04, KfdSetMemoryPolicyArgs);
const IOC_GET_CLOCK_COUNTERS = kfdIowr(0x05, KfdClockCountersArgs);
const IOC_SET_SCRATCH_BACKING_VA = kfdIowr(0x11, KfdSetScratchBackingVaArgs);
const IOC_SET_TRAP_HANDLER = kfdIow(0x13, KfdSetTrapHandlerArgs);
const IOC_GET_PROCESS_APERTURES_NEW = kfdIowr(0x14, KfdGetProcessAperturesNewArgs);
const IOC_ACQUIRE_VM = kfdIow(0x15, KfdAcquireVmArgs);
const IOC_ALLOC_MEMORY_OF_GPU = kfdIowr(0x16, KfdAllocMemoryOfGpuArgs);
const IOC_FREE_MEMORY_OF_GPU = kfdIow(0x17, KfdFreeMemoryOfGpuArgs);
const IOC_MAP_MEMORY_TO_GPU = kfdIowr(0x18, KfdMapMemoryToGpuArgs);
const IOC_UNMAP_MEMORY_FROM_GPU = kfdIowr(0x19, KfdMapMemoryToGpuArgs);
const IOC_IMPORT_DMABUF = kfdIowr(0x1D, KfdImportDmabufArgs);
const IOC_SMI_EVENTS = kfdIowr(0x1F, KfdSmiEventsArgs);
const IOC_SVM_6 = kfdIowr(0x20, KfdSvmArgs6); // 0xc048_4b20

pub const AqlDispatchPacket = extern struct {
    header: u16,
    setup: u16,
    workgroup_size_x: u16,
    workgroup_size_y: u16,
    workgroup_size_z: u16,
    reserved0: u16,
    grid_size_x: u32,
    grid_size_y: u32,
    grid_size_z: u32,
    private_segment_size: u32,
    group_segment_size: u32,
    kernel_object: u64,
    kernarg_address: u64,
    reserved2: u64,
    completion_signal: u64,
};

pub const AqlBarrierPacket = extern struct {
    header: u16,
    reserved0: u16,
    reserved1: u32,
    dep_signal: [5]u64,
    reserved2: u64,
    completion_signal: u64,
};

pub const AmdSignal = extern struct {
    kind: i64,
    value: i64,
    event_mailbox_ptr: u64,
    event_id: u32,
    reserved1: u32,
    start_ts: u64,
    end_ts: u64,
    queue_ptr: u64,
    reserved3: [2]u32,
};

comptime {
    if (@sizeOf(AqlDispatchPacket) != 64) @compileError("AqlDispatchPacket must be 64 bytes");
    if (@sizeOf(AqlBarrierPacket) != 64) @compileError("AqlBarrierPacket must be 64 bytes");
    if (@sizeOf(AmdSignal) != 64) @compileError("AmdSignal must be 64 bytes");
    if (@offsetOf(AmdSignal, "value") != 8) @compileError("AmdSignal.value must be at offset 8");
    if (@sizeOf(KfdSvmArgs6) != 72) @compileError("KfdSvmArgs6 must be 72 bytes");
    if (@sizeOf(KfdSetScratchBackingVaArgs) != 16) @compileError("KfdSetScratchBackingVaArgs must be 16 bytes");
    if (@sizeOf(KfdSetTrapHandlerArgs) != 24) @compileError("KfdSetTrapHandlerArgs must be 24 bytes");
    if (@sizeOf(KfdImportDmabufArgs) != 24) @compileError("KfdImportDmabufArgs must be 24 bytes");
    if (@sizeOf(DrmAmdgpuGemCreate) != 32) @compileError("DrmAmdgpuGemCreate must be 32 bytes");
    if (@sizeOf(DrmAmdgpuGemWaitIdle) != 16) @compileError("DrmAmdgpuGemWaitIdle must be 16 bytes");
    if (@sizeOf(DrmGemClose) != 8) @compileError("DrmGemClose must be 8 bytes");
}

fn drainVmInitSdma(drm_fd: i32) void {
    var gc = DrmAmdgpuGemCreate{
        .in = .{
            .bo_size = 4096,
            .alignment = 4096,
            .domains = AMDGPU_GEM_DOMAIN_VRAM,
            .domain_flags = AMDGPU_GEM_CREATE_VRAM_CLEARED,
        },
    };
    if (kfdIoctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_CREATE, &gc)) |_| {
        const handle = gc.out.handle;
        var wi = DrmAmdgpuGemWaitIdle{
            .handle = handle,
            .flags = 0,
            .timeout = 5_000_000_000,
        };
        kfdIoctl(drm_fd, DRM_IOCTL_AMDGPU_GEM_WAIT_IDLE, &wi) catch {};
        var cl = DrmGemClose{ .handle = handle };
        kfdIoctl(drm_fd, DRM_IOCTL_GEM_CLOSE, &cl) catch {};
    } else |_| {}

    // Drain any in-flight VM root/PD SDMA clear jobs across Navi21 SDMA rings
    // before AMDKFD_IOC_ACQUIRE_VM switches the VM to CPU updates and maps CWSR TBA.
    const req = linux.timespec{ .sec = 0, .nsec = 5_000_000 };
    _ = linux.nanosleep(&req, null);
}

fn kfdIoctl(fd: i32, req: u32, arg: anytype) hal.Error!void {
    while (true) {
        const rc = linux.ioctl(fd, req, @intFromPtr(arg));
        switch (linux.errno(rc)) {
            .SUCCESS => return,
            .INTR, .AGAIN => continue,
            else => return error.IoctlFailed,
        }
    }
}

fn readSmallSysfs(path: [*:0]const u8, buf: []u8) ?[]const u8 {
    const fd_rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: i32 = @intCast(fd_rc);
    defer _ = linux.close(fd);
    const n_rc = linux.read(fd, buf.ptr, buf.len);
    if (linux.errno(n_rc) != .SUCCESS) return null;
    const n: usize = @intCast(n_rc);
    return buf[0..n];
}

fn parsePropU32(props: []const u8, key: []const u8) ?u32 {
    var it = std.mem.tokenizeAny(u8, props, "\n");
    while (it.next()) |line| {
        var cols = std.mem.tokenizeAny(u8, line, " \t");
        const k = cols.next() orelse continue;
        if (std.mem.eql(u8, k, key)) {
            const v = cols.next() orelse return null;
            return std.fmt.parseInt(u32, v, 10) catch null;
        }
    }
    return null;
}

fn parsePropU64(props: []const u8, key: []const u8) ?u64 {
    var it = std.mem.tokenizeAny(u8, props, "\n");
    while (it.next()) |line| {
        var cols = std.mem.tokenizeAny(u8, line, " \t");
        const k = cols.next() orelse continue;
        if (std.mem.eql(u8, k, key)) {
            const v = cols.next() orelse return null;
            return std.fmt.parseInt(u64, v, 10) catch null;
        }
    }
    return null;
}

const TopoGpu = struct {
    gpu_id: u32,
    drm_render_minor: u32,
    simd_count: u32,
    gfx_target: u32,
    cwsr_size: u32,
    ctl_stack_size: u32,
    location_id: u32,
    vram_bytes: u64 = 0,
    simd_per_cu: u32 = 2,
    max_waves_per_simd: u32 = 16,
    lds_size_bytes: u32 = 64 * 1024,
    wave_size: u32 = 32,
};

fn bufPrintZ(buf: []u8, comptime fmt: []const u8, args: anytype) ![:0]u8 {
    const s = try std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args);
    buf[s.len] = 0;
    return buf[0..s.len :0];
}

fn isCompiledGfxTarget(gfx: u32) bool {
    for (build_options.gpu_arches) |arch| {
        if (hal.parseGfxTarget(arch) == gfx) return true;
    }
    return false;
}

fn discoverRdnaGpus(out: *[16]TopoGpu, arch_filter_gfx: ?u32) usize {
    var count: usize = 0;
    var path_buf: [128]u8 = undefined;
    var text_buf: [4096]u8 = undefined;
    var id_buf: [64]u8 = undefined;

    for (0..32) |node| {
        const gp_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/gpu_id", .{node}) catch continue;
        const gid_raw = readSmallSysfs(gp_path.ptr, &id_buf) orelse continue;
        const gid_trim = std.mem.trim(u8, gid_raw, " \t\r\n");
        const gpu_id = std.fmt.parseInt(u32, gid_trim, 10) catch continue;
        if (gpu_id == 0) continue;

        const prop_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/properties", .{node}) catch continue;
        const props = readSmallSysfs(prop_path.ptr, &text_buf) orelse continue;
        const gfx = parsePropU32(props, "gfx_target_version") orelse continue;
        if (!isCompiledGfxTarget(gfx)) continue;
        if (arch_filter_gfx) |expected_gfx| {
            if (gfx != expected_gfx) continue;
        }

        const drm = parsePropU32(props, "drm_render_minor") orelse continue;
        const simd = parsePropU32(props, "simd_count") orelse 144;
        const simd_per_cu = parsePropU32(props, "simd_per_cu") orelse 2;
        const max_waves_per_simd = parsePropU32(props, "max_waves_per_simd") orelse 16;
        const lds_kb = parsePropU32(props, "lds_size_in_kb") orelse 64;
        const wave_sz = parsePropU32(props, "wave_front_size") orelse 32;
        const cwsr = parsePropU32(props, "cwsr_size") orelse DEFAULT_CWSR_SIZE;
        const ctl = parsePropU32(props, "ctl_stack_size") orelse DEFAULT_CTL_STACK_SIZE;
        const loc = parsePropU32(props, "location_id") orelse 0;
        const mb_path = bufPrintZ(&path_buf, "/sys/class/kfd/kfd/topology/nodes/{d}/mem_banks/0/properties", .{node}) catch null;
        const vram_bytes: u64 = if (mb_path) |mp| blk_v: {
            const mb_props = readSmallSysfs(mp.ptr, &text_buf) orelse break :blk_v 0;
            break :blk_v parsePropU64(mb_props, "size_in_bytes") orelse 0;
        } else 0;

        if (count < out.len) {
            out[count] = .{
                .gpu_id = gpu_id,
                .drm_render_minor = drm,
                .simd_count = simd,
                .gfx_target = gfx,
                .cwsr_size = cwsr,
                .ctl_stack_size = ctl,
                .location_id = loc,
                .vram_bytes = vram_bytes,
                .simd_per_cu = simd_per_cu,
                .max_waves_per_simd = max_waves_per_simd,
                .lds_size_bytes = lds_kb * 1024,
                .wave_size = wave_sz,
            };
            count += 1;
        }
    }
    return count;
}

const SIG_POOL_CAP: usize = 4096;

const DeviceCtx = struct {
    dev_idx: u32,
    topo: TopoGpu,
    drm_fd: i32,
    ap: KfdProcessDeviceApertures,
    hdp_buf: ?hal.GpuBuf = null,
    trap_buf: ?hal.GpuBuf = null,
    sig_pool_buf: ?hal.GpuBuf = null,
    sig_next: usize = 0,
    sig_free_stack: [SIG_POOL_CAP]u16 = @splat(0),
    sig_free_len: usize = 0,
    small_bar: bool = false,
    blit_poisoned: bool = false,
    blit_queue: ?hal.QueueHandle = null,
    blit_sigs: [2]?hal.Signal = .{ null, null },
    blit_stage: ?hal.GpuBuf = null,
    blit_kernel: ?hal.KernelDesc = null,
    blit_batch_kernel: ?hal.KernelDesc = null,
};

const QueueCtx = struct {
    dev_idx: u32,
    queue_id: u32,
    ring_buf: hal.GpuBuf,
    ctrl_buf: hal.GpuBuf,
    eop_buf: hal.GpuBuf,
    cwsr_buf: hal.GpuBuf,
    kernarg_buf: hal.GpuBuf,
    doorbell_page: [*]align(4096) u8,
    doorbell_ptr: *volatile u64,
    write_idx: u64 = 0,
    last_flushed_idx: u64 = 0,
    seen_host_gen: u64 = 0,
    kernarg_pos: usize = 0,
    capture_graph: ?*hal.AqlGraph = null,
    kernel_trace: ?*hal.KernelTraceBuf = null,
};

const LoadedModule = struct {
    dev_idx: u32,
    host_code: bool,
    elf_len: usize,
    sha256: [32]u8,
    vram_buf: hal.GpuBuf,
    parsed: elf_hsaco.ParsedElf,
};

const FutexMutex = struct {
    state: std.atomic.Value(u32) = .init(0),

    fn lock(self: *FutexMutex) void {
        if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
        while (true) {
            if (self.state.swap(2, .acquire) == 0) return;
            _ = linux.futex_4arg(&self.state.raw, .{ .cmd = .WAIT, .private = true }, 2, null);
        }
    }

    fn unlock(self: *FutexMutex) void {
        if (self.state.swap(0, .release) == 2) {
            _ = linux.futex_3arg(&self.state.raw, .{ .cmd = .WAKE, .private = true }, 1);
        }
    }
};

pub const KfdAql = struct {
    allocator: std.mem.Allocator,
    mu: FutexMutex = .{},
    kfd_fd: i32 = -1,
    num_devs: u32 = 0,
    devs: [8]DeviceCtx = undefined,
    queues: std.ArrayList(?QueueCtx) = .empty,
    modules: std.ArrayList(LoadedModule) = .empty,
    peer_maps: std.AutoHashMapUnmanaged(u64, u8) = .empty,
    host_write_gen: std.atomic.Value(u64) = .init(1),
    arch_filter_gfx: ?u32 = null,

    pub fn create(allocator: std.mem.Allocator) hal.Error!*KfdAql {
        return createWithArch(allocator, null);
    }

    pub fn createWithArch(allocator: std.mem.Allocator, arch_filter: ?[]const u8) hal.Error!*KfdAql {
        const self = allocator.create(KfdAql) catch return error.OutOfMemory;
        self.* = .{
            .allocator = allocator,
            .arch_filter_gfx = if (arch_filter) |a| hal.parseGfxTarget(a) else null,
        };
        return self;
    }

    pub fn halHandle(self: *KfdAql) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &vtable };
    }

    const vtable = hal.DeviceHAL.VTable{
        .initDevices = initDevices,
        .deinit = deinit,
        .allocMem = allocMem,
        .importDmabuf = importDmabuf,
        .freeMem = freeMem,
        .enablePeerAccess = enablePeerAccess,
        .loadHsaco = loadHsaco,
        .getKernel = getKernel,
        .createQueue = createQueue,
        .destroyQueue = destroyQueue,
        .submitKernel = submitKernel,
        .submitKernelEx = submitKernelEx,
        .flushQueue = flushQueue,
        .submitBarrier = submitBarrier,
        .submitBarrierEx = submitBarrierEx,
        .waitSignal = waitSignal,
        .pollSignal = pollSignal,
        .submitCopyAsync = submitCopyAsync,
        .submitCopyBatchAsync = submitCopyBatchAsync,
        .copyH2D = copyH2D,
        .copyD2H = copyD2H,
        .allocSignal = allocSignal,
        .freeSignal = freeSignal,
        .simdCount = simdCount,
        .gfxTarget = gfxTarget,
        .gpuInfo = gpuInfo,
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
        .replayGraph = replayGraph,
        .replayGraphPhases = replayGraphPhases,
        .setQueueProfiling = setQueueProfiling,
        .setQueueKernelTrace = setQueueKernelTrace,
        .resolveKernelName = resolveKernelName,
        .getClockCounters = getClockCounters,
        .readSignalTs = readSignalTs,
        .openSmiEvents = openSmiEvents,
    };

    fn simdCount(ctx: *anyopaque, dev: u32) u32 {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return 0;
        return self.devs[dev].topo.simd_count;
    }

    fn gfxTarget(ctx: *anyopaque, dev: u32) u32 {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return 0;
        return self.devs[dev].topo.gfx_target;
    }

    fn gpuInfo(ctx: *anyopaque, dev: u32) hal.GpuInfo {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) {
            return .{
                .dev_idx = dev,
                .gpu_id = 0,
                .drm_render_minor = 0,
                .simd_count = 0,
                .gfx_target = 0,
            };
        }
        const topo = self.devs[dev].topo;
        return .{
            .dev_idx = dev,
            .gpu_id = topo.gpu_id,
            .drm_render_minor = topo.drm_render_minor,
            .simd_count = topo.simd_count,
            .gfx_target = topo.gfx_target,
            .location_id = topo.location_id,
            .vram_bytes = topo.vram_bytes,
            .simd_per_cu = topo.simd_per_cu,
            .max_waves_per_simd = topo.max_waves_per_simd,
            .lds_size_bytes = topo.lds_size_bytes,
            .wave_size = topo.wave_size,
        };
    }

    fn fromCtx(ctx: *anyopaque) *KfdAql {
        return @ptrCast(@alignCast(ctx));
    }

    fn initDevices(ctx: *anyopaque, gpu_indices: []const u32) hal.Error!hal.TopologyInfo {
        const self = fromCtx(ctx);
        if (gpu_indices.len == 0 or gpu_indices.len > 8) return error.InvalidGpu;

        var discovered: [16]TopoGpu = undefined;
        const n_found = discoverRdnaGpus(&discovered, self.arch_filter_gfx);
        if (n_found == 0) return error.InvalidGpu;

        const first_idx = gpu_indices[0];
        if (first_idx >= n_found) return error.InvalidGpu;
        const expected_tp_gfx = discovered[first_idx].gfx_target;
        for (gpu_indices) |gidx| {
            if (gidx >= n_found) return error.InvalidGpu;
            if (discovered[gidx].gfx_target != expected_tp_gfx) return error.Unsupported;
        }

        const kfd_rc = linux.open("/dev/kfd", .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        if (linux.errno(kfd_rc) != .SUCCESS) return error.OpenFailed;
        self.kfd_fd = @intCast(kfd_rc);

        var ver: KfdGetVersionArgs = .{};
        try kfdIoctl(self.kfd_fd, IOC_GET_VERSION, &ver);

        var ap_q = KfdGetProcessAperturesNewArgs{
            .kfd_process_device_apertures_ptr = 0,
            .num_of_nodes = 0,
        };
        try kfdIoctl(self.kfd_fd, IOC_GET_PROCESS_APERTURES_NEW, &ap_q);
        if (ap_q.num_of_nodes == 0) return error.IoctlFailed;

        const apertures = self.allocator.alloc(KfdProcessDeviceApertures, ap_q.num_of_nodes) catch return error.OutOfMemory;
        defer self.allocator.free(apertures);
        @memset(apertures, .{});

        var ap_args = KfdGetProcessAperturesNewArgs{
            .kfd_process_device_apertures_ptr = @intFromPtr(apertures.ptr),
            .num_of_nodes = ap_q.num_of_nodes,
        };
        try kfdIoctl(self.kfd_fd, IOC_GET_PROCESS_APERTURES_NEW, &ap_args);

        var info = hal.TopologyInfo{
            .backend = .kfd_aql,
            .num_gpus = @intCast(gpu_indices.len),
            .gpus = undefined,
        };

        var drm_path_buf: [64]u8 = undefined;
        for (gpu_indices, 0..) |gidx, i| {
            if (gidx >= n_found) return error.InvalidGpu;
            const topo = discovered[gidx];

            const drm_path = bufPrintZ(&drm_path_buf, "/dev/dri/renderD{d}", .{topo.drm_render_minor}) catch return error.OpenFailed;
            const drm_rc = linux.open(drm_path.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
            if (linux.errno(drm_rc) != .SUCCESS) return error.OpenFailed;
            const drm_fd: i32 = @intCast(drm_rc);
            var owns_drm_fd = true;
            errdefer if (owns_drm_fd) {
                _ = linux.close(drm_fd);
            };
            drainVmInitSdma(drm_fd);

            var acq = KfdAcquireVmArgs{ .drm_fd = @intCast(drm_fd), .gpu_id = topo.gpu_id };
            try kfdIoctl(self.kfd_fd, IOC_ACQUIRE_VM, &acq);

            // Wake Navi21 out of S: 0Mhz * GFXOFF before SET_MEMORY_POLICY / BO mappings.
            const wake_rc = linux.mmap(
                null,
                4096,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .PRIVATE, .ANONYMOUS = true },
                -1,
                0,
            );
            if (linux.errno(wake_rc) == .SUCCESS) {
                defer _ = linux.munmap(@ptrFromInt(wake_rc), 4096);
                @as(*volatile u8, @ptrFromInt(wake_rc)).* = 0;
                var svm = KfdSvmArgs6{
                    .start_addr = @intCast(wake_rc),
                    .size = 4096,
                    .op = 0, // KFD_IOCTL_SVM_OP_SET_ATTR
                    .nattr = 6,
                    .attrs = .{
                        .{ .type = 1, .value = topo.gpu_id }, // PREFETCH_LOC
                        .{ .type = 0, .value = 0 }, // PREFERRED_LOC (SYSMEM)
                        .{ .type = 6, .value = 0xffff_ffae }, // CLR_FLAGS
                        .{ .type = 5, .value = 0x51 }, // SET_FLAGS (HOST_ACCESS | GPU_EXEC | GPU_ALWAYS_MAPPED)
                        .{ .type = 2, .value = topo.gpu_id }, // ACCESS
                        .{ .type = 7, .value = 0xff }, // GRANULARITY
                    },
                };
                _ = linux.ioctl(self.kfd_fd, IOC_SVM_6, @intFromPtr(&svm));
            }

            var mempol = KfdSetMemoryPolicyArgs{
                .alternate_aperture_base = 0x20_0000,
                .alternate_aperture_size = 0x7fff_ffe0_0000,
                .gpu_id = topo.gpu_id,
                .default_policy = 1, // COHERENT
                .alternate_policy = 0,
            };
            try kfdIoctl(self.kfd_fd, IOC_SET_MEMORY_POLICY, &mempol);

            var found_ap: ?KfdProcessDeviceApertures = null;
            for (apertures[0..ap_args.num_of_nodes]) |a| {
                if (a.gpu_id == topo.gpu_id) {
                    found_ap = a;
                    break;
                }
            }
            const ap = found_ap orelse return error.InvalidGpu;

            self.devs[i] = .{
                .dev_idx = @intCast(i),
                .topo = topo,
                .drm_fd = drm_fd,
                .ap = ap,
                .hdp_buf = null,
                .trap_buf = null,
                .sig_pool_buf = null,
            };
            self.num_devs = @intCast(i + 1);
            owns_drm_fd = false;

            // Map MMIO_REMAP (HDP flush page) required for GFX10 MEC doorbell/HDP coherency.
            const hdp_va = try reserveVa(ap, 4096);
            var hdp_args = KfdAllocMemoryOfGpuArgs{
                .va_addr = hdp_va,
                .size = 4096,
                .gpu_id = topo.gpu_id,
                .flags = KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP |
                    KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                    KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                    KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
            };
            if (linux.errno(linux.ioctl(self.kfd_fd, IOC_ALLOC_MEMORY_OF_GPU, @intFromPtr(&hdp_args))) == .SUCCESS) {
                var hdp_devs = [_]u32{topo.gpu_id};
                var hdp_map = KfdMapMemoryToGpuArgs{
                    .handle = hdp_args.handle,
                    .device_ids_array_ptr = @intFromPtr(&hdp_devs),
                    .n_devices = 1,
                };
                try kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &hdp_map);
                const hdp_m = linux.mmap(
                    @ptrFromInt(hdp_va),
                    4096,
                    .{ .READ = true, .WRITE = true },
                    .{ .TYPE = .SHARED, .FIXED = true },
                    self.kfd_fd,
                    @bitCast(hdp_args.mmap_offset),
                );
                if (linux.errno(hdp_m) != .SUCCESS) return error.MmapFailed;
                self.devs[i].hdp_buf = .{
                    .va = hdp_va,
                    .size = 4096,
                    .handle = hdp_args.handle,
                    .host_ptr = @ptrFromInt(hdp_m),
                    .kind = .device_uncached,
                    .dev_idx = @intCast(i),
                };
            } else {
                _ = linux.munmap(@ptrFromInt(hdp_va), 4096);
            }

            self.devs[i].sig_pool_buf = try self.allocMemInternal(@intCast(i), SIG_POOL_CAP * 64, .host_pinned);

            var sb_args = KfdSetScratchBackingVaArgs{
                .va_addr = ap.scratch_base,
                .gpu_id = topo.gpu_id,
            };
            kfdIoctl(self.kfd_fd, IOC_SET_SCRATCH_BACKING_VA, &sb_args) catch {};

            const trap_buf = try self.allocMemInternal(@intCast(i), 4096, .host_pinned);
            const trap_words: [*]u32 = @ptrCast(@alignCast(trap_buf.host_ptr.?));
            trap_words[0] = if (topo.gfx_target >= 110000) 0xbfb0_0000 else 0xbf81_0000; // s_endpgm
            asm volatile ("mfence" ::: .{ .memory = true });
            self.devs[i].trap_buf = trap_buf;
            var th_args = KfdSetTrapHandlerArgs{
                .tba_addr = trap_buf.va,
                .tma_addr = trap_buf.va + 2048,
                .gpu_id = topo.gpu_id,
            };
            try kfdIoctl(self.kfd_fd, IOC_SET_TRAP_HANDLER, &th_args);

            info.gpus[i] = .{
                .dev_idx = @intCast(i),
                .gpu_id = topo.gpu_id,
                .drm_render_minor = topo.drm_render_minor,
                .simd_count = topo.simd_count,
                .gfx_target = topo.gfx_target,
                .location_id = topo.location_id,
                .vram_bytes = topo.vram_bytes,
                .simd_per_cu = topo.simd_per_cu,
                .max_waves_per_simd = topo.max_waves_per_simd,
                .lds_size_bytes = topo.lds_size_bytes,
                .wave_size = topo.wave_size,
            };
        }
        return info;
    }

    fn deinit(ctx: *anyopaque) void {
        const self = fromCtx(ctx);
        for (self.queues.items, 0..) |maybe_q, idx| {
            if (maybe_q != null) {
                self.destroyQueueInternal(idx);
            }
        }
        self.queues.deinit(self.allocator);
        for (self.modules.items) |*m| {
            self.freeMemInternal(m.vram_buf);
            m.parsed.deinit(self.allocator);
        }
        self.modules.deinit(self.allocator);
        for (self.devs[0..self.num_devs]) |d| {
            if (d.blit_stage) |bs| self.freeMemInternal(bs);
            if (d.sig_pool_buf) |sp| self.freeMemInternal(sp);
            if (d.trap_buf) |tb| self.freeMemInternal(tb);
            if (d.hdp_buf) |hb| self.freeMemInternal(hb);
            _ = linux.close(d.drm_fd);
        }
        self.peer_maps.deinit(self.allocator);
        if (self.kfd_fd >= 0) _ = linux.close(self.kfd_fd);
        self.allocator.destroy(self);
    }

    fn reserveVa(ap: KfdProcessDeviceApertures, aligned_size: usize) hal.Error!u64 {
        const rc = linux.mmap(
            null,
            aligned_size,
            .{},
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true },
            -1,
            0,
        );
        if (linux.errno(rc) != .SUCCESS) return error.MmapFailed;
        const va: u64 = @intCast(rc);
        if (va < ap.gpuvm_base or va + aligned_size > ap.gpuvm_limit) {
            std.debug.print("[kfd] reserveVa OOM: va=0x{x} size={d} range=[0x{x}, 0x{x}]\n", .{ va, aligned_size, ap.gpuvm_base, ap.gpuvm_limit });
            _ = linux.munmap(@ptrFromInt(va), aligned_size);
            return error.OutOfMemory;
        }
        return va;
    }

    fn reserveAlignedVa2M(ap: KfdProcessDeviceApertures, aligned: usize) hal.Error!u64 {
        const reserve_sz = aligned + 0x20_0000;
        const raw_rc = linux.mmap(
            null,
            reserve_sz,
            .{},
            .{ .TYPE = .PRIVATE, .ANONYMOUS = true, .NORESERVE = true },
            -1,
            0,
        );
        if (linux.errno(raw_rc) != .SUCCESS) return error.MmapFailed;
        const raw_va: u64 = @intCast(raw_rc);
        const va = (raw_va + 0x1f_ffff) & ~@as(u64, 0x1f_ffff);
        const tail = (raw_va + reserve_sz) - (va + aligned);
        if (va > raw_va) _ = linux.munmap(@ptrFromInt(raw_va), @intCast(va - raw_va));
        if (tail > 0) _ = linux.munmap(@ptrFromInt(va + aligned), @intCast(tail));
        if (va < ap.gpuvm_base or va + aligned > ap.gpuvm_limit) {
            std.debug.print("[kfd] reserveAlignedVa2M OOM: va=0x{x} size={d} range=[0x{x}, 0x{x}]\n", .{ va, aligned, ap.gpuvm_base, ap.gpuvm_limit });
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return error.OutOfMemory;
        }
        return va;
    }

    fn allocSvmCwsr(self: *KfdAql, dev: u32, size: usize) hal.Error!hal.GpuBuf {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const d = self.devs[dev];
        const aligned = (@max(size, 4096) + 0xfff) & ~@as(usize, 0xfff);
        const va = try reserveAlignedVa2M(d.ap, aligned);

        const p_rc = linux.mmap(
            @ptrFromInt(va),
            aligned,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .PRIVATE, .FIXED = true, .ANONYMOUS = true },
            -1,
            0,
        );
        if (linux.errno(p_rc) != .SUCCESS) {
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return error.MmapFailed;
        }
        // Fault all CWSR pages before IOC_SVM prefetch so svm_range_prefetch maps the full save area.
        var p_off: usize = 0;
        while (p_off < aligned) : (p_off += 4096) {
            @as(*volatile u8, @ptrFromInt(p_rc + p_off)).* = 0;
        }

        // PREFETCH_LOC = gpu_id wakes Navi21 from S: 0Mhz * GFXOFF prior to CREATE_QUEUE.
        var svm = KfdSvmArgs6{
            .start_addr = va,
            .size = aligned,
            .op = 0, // KFD_IOCTL_SVM_OP_SET_ATTR
            .nattr = 6,
            .attrs = .{
                .{ .type = 1, .value = d.topo.gpu_id }, // PREFETCH_LOC
                .{ .type = 0, .value = 0 }, // PREFERRED_LOC (SYSMEM)
                .{ .type = 6, .value = 0xffff_ffae }, // CLR_FLAGS
                .{ .type = 5, .value = 0x51 }, // SET_FLAGS (HOST_ACCESS | GPU_EXEC | GPU_ALWAYS_MAPPED)
                .{ .type = 2, .value = d.topo.gpu_id }, // ACCESS
                .{ .type = 7, .value = 0xff }, // GRANULARITY
            },
        };
        kfdIoctl(self.kfd_fd, IOC_SVM_6, &svm) catch |err| {
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return err;
        };

        return .{
            .va = va,
            .size = aligned,
            .handle = 0,
            .host_ptr = @ptrFromInt(p_rc),
            .kind = .host_pinned,
            .dev_idx = dev,
        };
    }

    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.allocMemInternal(dev, bytes, kind);
    }

    fn importDmabuf(ctx: *anyopaque, dev: u32, dmabuf_fd: i32, size: usize) hal.Error!hal.GpuBuf {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.importDmabufInternal(dev, dmabuf_fd, size);
    }

    fn importDmabufInternal(self: *KfdAql, dev: u32, dmabuf_fd: i32, size: usize) hal.Error!hal.GpuBuf {
        if (dev >= self.num_devs) return error.InvalidGpu;
        if (dmabuf_fd < 0) return error.IoctlFailed;
        const d = self.devs[dev];
        const aligned = (@max(size, 4096) + 0xfff) & ~@as(usize, 0xfff);
        const va = try reserveVa(d.ap, aligned);

        var args = KfdImportDmabufArgs{
            .va_addr = va,
            .gpu_id = d.topo.gpu_id,
            .dmabuf_fd = @intCast(dmabuf_fd),
        };
        kfdIoctl(self.kfd_fd, IOC_IMPORT_DMABUF, &args) catch |err| {
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return err;
        };

        var dev_ids = [_]u32{d.topo.gpu_id};
        var map_args = KfdMapMemoryToGpuArgs{
            .handle = args.handle,
            .device_ids_array_ptr = @intFromPtr(&dev_ids),
            .n_devices = 1,
        };
        kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &map_args) catch |err| {
            var free_args = KfdFreeMemoryOfGpuArgs{ .handle = args.handle };
            _ = linux.ioctl(self.kfd_fd, IOC_FREE_MEMORY_OF_GPU, @intFromPtr(&free_args));
            _ = linux.munmap(@ptrFromInt(va), aligned);
            return err;
        };

        return .{
            .va = va,
            .size = aligned,
            .handle = args.handle,
            .host_ptr = null,
            .kind = .device_cached,
            .dev_idx = dev,
        };
    }

    fn freeKfdHandle(kfd_fd: linux.fd_t, handle: u64, gpu_id: u32, do_unmap: bool) void {
        if (do_unmap) {
            var dev_ids = [_]u32{gpu_id};
            var unmap = KfdMapMemoryToGpuArgs{
                .handle = handle,
                .device_ids_array_ptr = @intFromPtr(&dev_ids),
                .n_devices = 1,
            };
            _ = linux.ioctl(kfd_fd, IOC_UNMAP_MEMORY_FROM_GPU, @intFromPtr(&unmap));
        }
        var free_args = KfdFreeMemoryOfGpuArgs{ .handle = handle };
        _ = linux.ioctl(kfd_fd, IOC_FREE_MEMORY_OF_GPU, @intFromPtr(&free_args));
    }

    fn allocKfdGpuBuf(
        self: *KfdAql,
        dev: u32,
        va: u64,
        aligned: usize,
        flags_in: u32,
        mmap_off_in: u64,
        map_drm: bool,
        zero_host: bool,
        kind: hal.MemKind,
        allow_small_bar_fallback: bool,
    ) hal.Error!hal.GpuBuf {
        const d = self.devs[dev];
        var do_mmap = map_drm;
        errdefer _ = linux.munmap(@ptrFromInt(va), aligned);

        var args = KfdAllocMemoryOfGpuArgs{
            .va_addr = va,
            .size = aligned,
            .mmap_offset = mmap_off_in,
            .gpu_id = d.topo.gpu_id,
            .flags = flags_in,
        };
        kfdIoctl(self.kfd_fd, IOC_ALLOC_MEMORY_OF_GPU, &args) catch |err| {
            if (allow_small_bar_fallback and err == error.IoctlFailed) {
                do_mmap = false;
                args = KfdAllocMemoryOfGpuArgs{
                    .va_addr = va,
                    .size = aligned,
                    .mmap_offset = mmap_off_in,
                    .gpu_id = d.topo.gpu_id,
                    .flags = flags_in & ~KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC,
                };
                try kfdIoctl(self.kfd_fd, IOC_ALLOC_MEMORY_OF_GPU, &args);
                if (!self.devs[dev].small_bar) {
                    self.devs[dev].small_bar = true;
                    std.debug.print(
                        "[hix2] WARN: GPU {d} (gpu_id={d}) has a small PCIe BAR (Resizable BAR disabled); falling back to GPU blit staging for H2D/D2H. Enable Above 4G Decoding + Resizable BAR in BIOS for direct BAR VRAM access and multi-GPU P2P.\n",
                        .{ dev, d.topo.gpu_id },
                    );
                }
            } else {
                return err;
            }
        };
        var mapped = false;
        errdefer freeKfdHandle(self.kfd_fd, args.handle, d.topo.gpu_id, mapped);

        var dev_ids = [_]u32{d.topo.gpu_id};
        var map_args = KfdMapMemoryToGpuArgs{
            .handle = args.handle,
            .device_ids_array_ptr = @intFromPtr(&dev_ids),
            .n_devices = 1,
        };
        try kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &map_args);
        mapped = true;

        var host_ptr: ?[*]u8 = if (mmap_off_in != 0) @ptrFromInt(va) else null;
        if (do_mmap) {
            const m_rc = linux.mmap(
                @ptrFromInt(va),
                aligned,
                .{ .READ = true, .WRITE = true },
                .{ .TYPE = .SHARED, .FIXED = true },
                d.drm_fd,
                @bitCast(args.mmap_offset),
            );
            if (linux.errno(m_rc) != .SUCCESS) return error.MmapFailed;
            host_ptr = @ptrFromInt(m_rc);
            if (zero_host) @memset(host_ptr.?[0..aligned], 0);
        }

        return .{
            .va = va,
            .size = aligned,
            .handle = args.handle,
            .host_ptr = host_ptr,
            .kind = kind,
            .dev_idx = dev,
        };
    }

    fn allocGttBuf(self: *KfdAql, dev: u32, bytes: usize, gpu_cached: bool) hal.Error!hal.GpuBuf {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const aligned = (@max(bytes, 4096) + 0xfff) & ~@as(usize, 0xfff);
        const va = try reserveAlignedVa2M(self.devs[dev].ap, aligned);
        const flags: u32 = KFD_IOC_ALLOC_MEM_FLAGS_GTT |
            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
            (if (!gpu_cached) (KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED) else 0);
        const kind: hal.MemKind = if (gpu_cached) .host_gpu_cached else .host_pinned;
        return self.allocKfdGpuBuf(dev, va, aligned, flags, 0, !gpu_cached, !gpu_cached, kind, false);
    }

    fn allocMemInternal(self: *KfdAql, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const d = self.devs[dev];
        const aligned = (@max(bytes, 4096) + 0xfff) & ~@as(usize, 0xfff);

        if (kind == .host_pinned or kind == .host_gpu_cached) {
            return self.allocGttBuf(dev, bytes, kind == .host_gpu_cached);
        }

        // VRAM allocation (device_cached, device_uncached, or host_vram_bar)
        const va = try reserveVa(d.ap, aligned);
        var flags: u32 = KFD_IOC_ALLOC_MEM_FLAGS_VRAM |
            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        var want_bar = false;
        if (kind == .device_uncached) {
            flags |= KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        } else if (kind == .host_vram_bar and !d.small_bar) {
            flags |= KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
            want_bar = true;
        }
        return self.allocKfdGpuBuf(dev, va, aligned, flags, 0, want_bar, false, kind, want_bar);
    }

    fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        self.freeMemInternal(buf);
    }

    fn freeMemInternal(self: *KfdAql, buf: hal.GpuBuf) void {
        if (buf.dev_idx >= self.num_devs) return;
        if (self.peer_maps.fetchRemove(buf.handle)) |kv| {
            const peer_mask = kv.value;
            for (0..self.num_devs) |pidx| {
                const bit = @as(u8, 1) << @intCast(pidx);
                if ((peer_mask & bit) != 0 and pidx != buf.dev_idx) {
                    const pgid = self.devs[pidx].topo.gpu_id;
                    var p_ids = [_]u32{pgid};
                    var p_unmap = KfdMapMemoryToGpuArgs{
                        .handle = buf.handle,
                        .device_ids_array_ptr = @intFromPtr(&p_ids),
                        .n_devices = 1,
                    };
                    _ = linux.ioctl(self.kfd_fd, IOC_UNMAP_MEMORY_FROM_GPU, @intFromPtr(&p_unmap));
                }
            }
        }
        _ = linux.munmap(@ptrFromInt(buf.va), buf.size);
        freeKfdHandle(self.kfd_fd, buf.handle, self.devs[buf.dev_idx].topo.gpu_id, true);
    }

    fn enablePeerAccess(ctx: *anyopaque, src_dev: u32, dst_dev: u32, buf: hal.GpuBuf) hal.Error!u64 {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        if (src_dev >= self.num_devs or dst_dev >= self.num_devs) return error.InvalidGpu;
        if (src_dev != dst_dev) {
            const bit = @as(u8, 1) << @intCast(dst_dev);
            const cur_mask = self.peer_maps.get(buf.handle) orelse 0;
            if ((cur_mask & bit) == 0) {
                const dst_ap = self.devs[dst_dev].ap;
                if (buf.va < dst_ap.gpuvm_base or buf.va + buf.size > dst_ap.gpuvm_limit) {
                    return error.OutOfMemory;
                }
                var dev_ids = [_]u32{self.devs[dst_dev].topo.gpu_id};
                var map_args = KfdMapMemoryToGpuArgs{
                    .handle = buf.handle,
                    .device_ids_array_ptr = @intFromPtr(&dev_ids),
                    .n_devices = 1,
                };
                try kfdIoctl(self.kfd_fd, IOC_MAP_MEMORY_TO_GPU, &map_args);
                self.peer_maps.put(self.allocator, buf.handle, cur_mask | bit) catch return error.OutOfMemory;
            }
        }
        return buf.va;
    }

    fn copyElfSegments(dst: []u8, parsed: elf_hsaco.ParsedElf, elf_bytes: []const u8) void {
        @memset(dst, 0);
        for (parsed.segments) |seg| {
            const dst_off: usize = @intCast(seg.vaddr - parsed.min_vaddr);
            @memcpy(dst[dst_off .. dst_off + seg.filesz], elf_bytes[seg.file_off .. seg.file_off + seg.filesz]);
        }
    }

    fn loadModuleInternal(self: *KfdAql, dev: u32, elf_bytes: []const u8, host_code: bool) hal.Error!hal.ModuleHandle {
        if (dev >= self.num_devs) return error.InvalidGpu;
        var digest: [32]u8 = undefined;
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update(elf_bytes);
        hasher.final(&digest);
        for (self.modules.items, 0..) |m, idx| {
            if (m.dev_idx == dev and m.host_code == host_code and m.elf_len == elf_bytes.len and std.mem.eql(u8, &m.sha256, &digest)) {
                return .{ .dev_idx = dev, .idx = idx };
            }
        }

        var parsed = elf_hsaco.parseHsaco(self.allocator, elf_bytes) catch return error.InvalidElf;
        errdefer parsed.deinit(self.allocator);

        const code_buf = if (host_code)
            try self.allocMemInternal(dev, @intCast(parsed.total_size), .host_pinned)
        else
            try self.allocMemInternal(dev, @intCast(parsed.total_size), .host_vram_bar);
        errdefer self.freeMemInternal(code_buf);

        if (code_buf.host_ptr) |dst| {
            copyElfSegments(dst[0..code_buf.size], parsed, elf_bytes);
            asm volatile ("sfence" ::: .{ .memory = true });
            const flush_probe: *const volatile u8 = @ptrCast(dst);
            _ = flush_probe.*;
        } else {
            const flat = self.allocator.alloc(u8, @intCast(code_buf.size)) catch return error.OutOfMemory;
            defer self.allocator.free(flat);
            copyElfSegments(flat, parsed, elf_bytes);
            try self.copyH2DInternal(code_buf, 0, flat);
        }

        const mod_idx = self.modules.items.len;
        self.modules.append(self.allocator, .{
            .dev_idx = dev,
            .host_code = host_code,
            .elf_len = elf_bytes.len,
            .sha256 = digest,
            .vram_buf = code_buf,
            .parsed = parsed,
        }) catch return error.OutOfMemory;
        return .{ .dev_idx = dev, .idx = mod_idx };
    }

    fn loadHsaco(ctx: *anyopaque, dev: u32, elf_bytes: []const u8) hal.Error!hal.ModuleHandle {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.loadModuleInternal(dev, elf_bytes, false);
    }

    fn getKernelInternal(self: *KfdAql, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        if (mod.idx >= self.modules.items.len) return error.KernelNotFound;
        const m = self.modules.items[mod.idx];
        for (m.parsed.kernels) |k| {
            if (std.mem.eql(u8, k.name, symbol)) {
                return .{
                    .module_idx = mod.idx,
                    .symbol_ptr = m.vram_buf.va + k.symbol_off,
                    .kernarg_size = k.kernarg_segment_size,
                    .group_segment_size = k.group_segment_fixed_size,
                    .private_segment_size = k.private_segment_fixed_size,
                    .hidden_offset = k.hidden_offset,
                    .vgpr_count = k.vgpr_count,
                    .kd_vgprs = k.kd_vgprs,
                    .sgpr_count = k.sgpr_count,
                    .wavefront_size = k.wavefront_size,
                };
            }
        }
        return error.KernelNotFound;
    }

    fn getKernel(ctx: *anyopaque, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.getKernelInternal(mod, symbol);
    }

    fn createQueue(ctx: *anyopaque, dev: u32, priority: hal.QueuePriority) hal.Error!hal.QueueHandle {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.createQueueInternal(dev, priority);
    }

    fn createQueueInternal(self: *KfdAql, dev: u32, priority: hal.QueuePriority) hal.Error!hal.QueueHandle {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const d = self.devs[dev];

        const ring_buf = try self.allocMemInternal(dev, RING_BYTES, .host_pinned);
        errdefer self.freeMemInternal(ring_buf);
        const ctrl_buf = try self.allocMemInternal(dev, 4096, .host_pinned);
        errdefer self.freeMemInternal(ctrl_buf);
        const eop_buf = try self.allocMemInternal(dev, 4096, .device_cached);
        errdefer self.freeMemInternal(eop_buf);
        const cwsr_needed = std.mem.alignForward(usize, @as(usize, d.topo.cwsr_size) + @as(usize, d.topo.ctl_stack_size) + 0x12000, 4096);
        const cwsr_alloc_sz: usize = @max(@as(usize, 0x1801000), cwsr_needed);
        const cwsr_buf = try self.allocSvmCwsr(dev, cwsr_alloc_sz);
        errdefer _ = linux.munmap(@ptrFromInt(cwsr_buf.va), cwsr_buf.size);
        const kernarg_buf = try self.allocMemInternal(dev, KERNARG_RING_BYTES, .host_pinned);
        errdefer self.freeMemInternal(kernarg_buf);

        const base = ctrl_buf.host_ptr.?;
        const writeU32 = struct {
            fn f(p: [*]u8, off: usize, v: u32) void {
                const ptr: *volatile u32 = @ptrCast(@alignCast(p + off));
                ptr.* = v;
            }
        }.f;
        const writeU64 = struct {
            fn f(p: [*]u8, off: usize, v: u64) void {
                const ptr: *volatile u64 = @ptrCast(@alignCast(p + off));
                ptr.* = v;
            }
        }.f;

        // Populate amd_queue_t fields before CREATE_QUEUE.
        writeU64(base, 0x00, 0x0000_0001_0000_0000); // MULTI + KERNEL_DISPATCH
        writeU64(base, 0x08, ring_buf.va);
        writeU64(base, 0x10, 0);
        writeU32(base, 0x18, QUEUE_PACKETS);
        writeU64(base, 0x20, 1);
        writeU64(base, 0x38, 0); // write_dispatch_id
        writeU32(base, 0x40, @intCast(d.ap.lds_base >> 32));
        writeU32(base, 0x44, @intCast(d.ap.scratch_base >> 32));
        const cu_count: u32 = @max(@as(u32, 1), d.topo.simd_count / 2);
        writeU32(base, 0x48, cu_count - 1); // max_cu_id
        writeU32(base, 0x4c, 31); // max_wave_id
        writeU64(base, 0x80, 0); // read_dispatch_id
        writeU32(base, 0x88, 0x80); // read_dispatch_id_field_base_byte_offset
        writeU32(base, 0x8c, 0);
        writeU32(base, 0xb4, 2); // AMD_QUEUE_PROPERTIES_IS_PTR64
        writeU64(base, 0xc0, 0);
        asm volatile ("mfence" ::: .{ .memory = true });

        var cq = KfdCreateQueueArgs{
            .ring_base_address = ring_buf.va,
            .write_pointer_address = ctrl_buf.va + 0x38,
            .read_pointer_address = ctrl_buf.va + 0x80,
            .ring_size = @intCast(RING_BYTES),
            .gpu_id = d.topo.gpu_id,
            .queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL,
            .queue_percentage = KFD_MAX_QUEUE_PERCENTAGE,
            .queue_priority = if (priority == .high) 11 else 3,
            .eop_buffer_address = eop_buf.va,
            .eop_buffer_size = 4096,
            .ctx_save_restore_address = cwsr_buf.va,
            .ctx_save_restore_size = d.topo.cwsr_size,
            .ctl_stack_size = d.topo.ctl_stack_size,
        };
        kfdIoctl(self.kfd_fd, IOC_CREATE_QUEUE, &cq) catch |err| {
            if (cq.queue_priority != 7) {
                cq.queue_priority = 7;
                try kfdIoctl(self.kfd_fd, IOC_CREATE_QUEUE, &cq);
            } else return err;
        };
        errdefer {
            var dq = KfdDestroyQueueArgs{ .queue_id = cq.queue_id };
            _ = linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq));
        }

        const db_page_off = cq.doorbell_offset & ~@as(u64, 0x1fff);
        const db_byte_off: usize = @intCast(cq.doorbell_offset & 0x1fff);
        const db_rc = linux.mmap(
            null,
            8192,
            .{ .READ = true, .WRITE = true },
            .{ .TYPE = .SHARED },
            self.kfd_fd,
            @bitCast(db_page_off),
        );
        if (linux.errno(db_rc) != .SUCCESS) return error.MmapFailed;
        const db_page: [*]align(4096) u8 = @ptrFromInt(db_rc);
        errdefer _ = linux.munmap(db_page, 8192);
        const db_ptr: *volatile u64 = @ptrCast(@alignCast(db_page + db_byte_off));

        const q_idx = self.queues.items.len;
        self.queues.append(self.allocator, QueueCtx{
            .dev_idx = dev,
            .queue_id = cq.queue_id,
            .ring_buf = ring_buf,
            .ctrl_buf = ctrl_buf,
            .eop_buf = eop_buf,
            .cwsr_buf = cwsr_buf,
            .kernarg_buf = kernarg_buf,
            .doorbell_page = db_page,
            .doorbell_ptr = db_ptr,
        }) catch return error.OutOfMemory;

        return .{ .dev_idx = dev, .idx = q_idx };
    }

    fn destroyQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        self.destroyQueueInternal(q.idx);
    }

    fn destroyQueueInternal(self: *KfdAql, q_idx: usize) void {
        if (q_idx >= self.queues.items.len) return;
        if (self.queues.items[q_idx]) |q| {
            var dq = KfdDestroyQueueArgs{ .queue_id = q.queue_id };
            _ = linux.ioctl(self.kfd_fd, IOC_DESTROY_QUEUE, @intFromPtr(&dq));
            _ = linux.munmap(q.doorbell_page, 8192);
            self.freeMemInternal(q.kernarg_buf);
            _ = linux.munmap(@ptrFromInt(q.cwsr_buf.va), q.cwsr_buf.size);
            self.freeMemInternal(q.eop_buf);
            self.freeMemInternal(q.ctrl_buf);
            self.freeMemInternal(q.ring_buf);
            self.queues.items[q_idx] = null;
        }
    }

    fn waitRingSpace(q: *QueueCtx) hal.Error!void {
        return waitRingSpaceN(q, 1);
    }

    fn waitRingSpaceN(q: *QueueCtx, needed_pkts: usize) hal.Error!void {
        const need: u64 = @intCast(needed_pkts);
        if (need >= QUEUE_PACKETS - 2) return error.OutOfMemory;
        const rptr_ptr: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x80));
        if ((q.write_idx -% rptr_ptr.*) + need < QUEUE_PACKETS - 2) return;

        // Flush any deferred doorbells before waiting for ring space so CP actually consumes queued packets.
        flushQueuePtr(q);

        const wptr_ptr: *u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x38));
        var ts0: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts0);
        const t0_ns: i128 = @as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec;
        var last_poke_ns: i128 = t0_ns;
        var spin_i: u32 = 0;
        while ((q.write_idx -% rptr_ptr.*) + need >= QUEUE_PACKETS - 2) {
            if ((spin_i & 255) == 0) {
                var ts1: linux.timespec = undefined;
                _ = linux.clock_gettime(.MONOTONIC, &ts1);
                const t1_ns: i128 = @as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec;
                if (t1_ns - t0_ns >= 60_000_000_000) {
                    std.debug.print("KFD ring-full timeout: wptr={d} rptr={d} cap={d} need={d}\n", .{
                        q.write_idx, rptr_ptr.*, QUEUE_PACKETS, needed_pkts,
                    });
                    return error.Timeout;
                }
                if (t1_ns - last_poke_ns >= 1_000_000 and q.write_idx > 0) {
                    @atomicStore(u64, wptr_ptr, q.write_idx, .release);
                    asm volatile ("mfence" ::: .{ .memory = true });
                    q.doorbell_ptr.* = q.write_idx - 1;
                    last_poke_ns = t1_ns;
                }
            }
            spin_i +%= 1;
            std.atomic.spinLoopHint();
        }
    }

    fn flushQueuePtr(q: *QueueCtx) void {
        if (q.last_flushed_idx >= q.write_idx) return;
        const wptr_ptr: *u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x38));
        @atomicStore(u64, wptr_ptr, q.write_idx, .release);
        asm volatile ("mfence" ::: .{ .memory = true });
        q.doorbell_ptr.* = q.write_idx - 1;
        q.last_flushed_idx = q.write_idx;
    }

    fn flushQueue(ctx: *anyopaque, q_handle: hal.QueueHandle) void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return;
        if (self.queues.items[q_handle.idx]) |*q| {
            flushQueuePtr(q);
        }
    }

    fn submitKernel(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        return submitKernelEx(ctx, q_handle, k, grid, block, lds_bytes, kernarg_bytes, signal, .{});
    }

    fn beginGraphCapture(ctx: *anyopaque, q_handle: hal.QueueHandle, graph: *hal.AqlGraph) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);
        std.debug.assert(q.capture_graph == null);
        graph.reset();
        q.capture_graph = graph;
    }

    fn endGraphCapture(ctx: *anyopaque, q_handle: hal.QueueHandle) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);
        q.capture_graph = null;
    }

    fn replayGraph(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        graph: *const hal.AqlGraph,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        return replayGraphPhases(ctx, q_handle, graph, signal, &.{});
    }

    fn replayGraphPhases(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        graph: *const hal.AqlGraph,
        signal: ?*hal.Signal,
        phase_patches: []const hal.PhaseSignalPatch,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);

        const n_pkts = graph.packets.items.len;
        if (n_pkts == 0) {
            if (signal != null) try submitBarrier(ctx, q_handle, &.{}, signal);
            return;
        }

        const need_trailing_barrier = (signal != null) and !graph.last_is_barrier_safe;
        const total_pkts = n_pkts + @as(usize, if (need_trailing_barrier) 1 else 0);
        try waitRingSpaceN(q, total_pkts);

        const hgen = self.host_write_gen.load(.acquire);
        const need_sys_acq = (q.seen_host_gen != hgen) or (graph.patches.items.len > 0) or (graph.bank_va_patches.items.len > 0);
        if (need_sys_acq) q.seen_host_gen = hgen;

        if (signal) |sig| {
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
        }

        const ring_pkts: [*]AqlDispatchPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
        const base_idx = q.write_idx;
        const kt_opt = q.kernel_trace;
        var patch_i: usize = 0;
        for (graph.packets.items, 0..) |raw_pkt, i| {
            const slot: usize = @intCast((base_idx + i) & (QUEUE_PACKETS - 1));
            const dst_bytes: [*]u8 = @ptrCast(&ring_pkts[slot]);
            @memcpy(dst_bytes[2..64], raw_pkt[2..64]);

            var hdr: u16 = std.mem.readInt(u16, raw_pkt[0..2], .little);
            const pkt_type: u8 = @truncate(hdr & 0xFF);
            if (i == 0 and need_sys_acq) {
                hdr &= ~(@as(u16, 3) << HSA_PACKET_HEADER_SCACQUIRE_SHIFT);
                hdr |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_SHIFT;
            }
            const is_end_sig_pkt = (i + 1 == n_pkts and signal != null and !need_trailing_barrier);
            var patch_matched = false;
            if (phase_patches.len > 0) {
                while (patch_i < phase_patches.len and phase_patches[patch_i].pkt_idx < i) : (patch_i += 1) {}
                if (patch_i < phase_patches.len and phase_patches[patch_i].pkt_idx == i) {
                    patch_matched = true;
                }
            }
            if (is_end_sig_pkt) {
                hdr &= ~(@as(u16, 3) << HSA_PACKET_HEADER_SCRELEASE_SHIFT);
                hdr |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
                ring_pkts[slot].completion_signal = signal.?.handle_va;
                if (kt_opt) |kt| {
                    if (pkt_type == HSA_PACKET_TYPE_KERNEL_DISPATCH and kt.len < kt.entries.len) {
                        kt.entries[kt.len] = .{ .symbol_ptr = ring_pkts[slot].kernel_object, .sig = signal.?.* };
                        kt.len += 1;
                    }
                }
            } else if (patch_matched) {
                const p_sig = phase_patches[patch_i].signal;
                if (p_sig.host_ptr) |hp| {
                    @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 1, .release);
                }
                hdr &= ~(@as(u16, 3) << HSA_PACKET_HEADER_SCRELEASE_SHIFT);
                hdr |= HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
                ring_pkts[slot].completion_signal = p_sig.handle_va;
                if (kt_opt) |kt| {
                    if (pkt_type == HSA_PACKET_TYPE_KERNEL_DISPATCH and kt.len < kt.entries.len) {
                        kt.entries[kt.len] = .{ .symbol_ptr = ring_pkts[slot].kernel_object, .sig = p_sig.* };
                        kt.len += 1;
                    }
                }
                patch_i += 1;
            } else if (kt_opt) |kt| {
                if (pkt_type == HSA_PACKET_TYPE_KERNEL_DISPATCH and kt.len < kt.sigs.len and kt.len < kt.entries.len) {
                    const tsig = &kt.sigs[kt.len];
                    if (tsig.host_ptr) |hp| {
                        @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 1, .release);
                    }
                    hdr &= ~(@as(u16, 3) << HSA_PACKET_HEADER_SCRELEASE_SHIFT);
                    hdr |= HSA_FENCE_SCOPE_AGENT << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
                    ring_pkts[slot].completion_signal = tsig.handle_va;
                    kt.entries[kt.len] = .{ .symbol_ptr = ring_pkts[slot].kernel_object, .sig = tsig.* };
                    kt.len += 1;
                }
            }
            @atomicStore(u16, &ring_pkts[slot].header, hdr, .release);
        }

        if (need_trailing_barrier) {
            const b_slot: usize = @intCast((base_idx + n_pkts) & (QUEUE_PACKETS - 1));
            const barrier_ring: [*]AqlBarrierPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
            const bpkt = &barrier_ring[b_slot];
            bpkt.reserved0 = 0;
            bpkt.reserved1 = 0;
            bpkt.reserved2 = 0;
            for (0..5) |d_i| bpkt.dep_signal[d_i] = 0;
            bpkt.completion_signal = signal.?.handle_va;
            var b_hdr: u16 = HSA_PACKET_TYPE_BARRIER_AND;
            b_hdr |= @as(u16, 1) << HSA_PACKET_HEADER_BARRIER_SHIFT;
            b_hdr |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_SHIFT;
            b_hdr |= HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_SHIFT;
            @atomicStore(u16, &bpkt.header, b_hdr, .release);
        }

        q.write_idx += @intCast(total_pkts);
        flushQueuePtr(q);
    }

    fn submitKernelEx(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
        opts: hal.DispatchOpts,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);

        const alloc_sz = @max(@max(@as(usize, k.kernarg_size), kernarg_bytes.len), 256);
        const aligned_sz = (alloc_sz + 63) & ~@as(usize, 63);

        const dims: u16 = if (grid[2] > 1 or block[2] > 1)
            3
        else if (grid[1] > 1 or block[1] > 1)
            2
        else
            1;

        if (q.capture_graph) |g| {
            const ka_off = try g.allocKernarg(aligned_sz);
            const ka_va = g.kernarg_buf.va + ka_off;
            const ka_ptr = g.kernarg_buf.host_ptr.? + ka_off;
            if (kernarg_bytes.len > 0) {
                @memcpy(ka_ptr[0..kernarg_bytes.len], kernarg_bytes);
            }
            if (aligned_sz > kernarg_bytes.len) {
                @memset(ka_ptr[kernarg_bytes.len..aligned_sz], 0);
            }
            if (k.hidden_offset) |hid| {
                const h: usize = hid;
                if (h + 66 <= aligned_sz) {
                    std.mem.writeInt(u32, ka_ptr[h + 0 ..][0..4], grid[0], .little);
                    std.mem.writeInt(u32, ka_ptr[h + 4 ..][0..4], grid[1], .little);
                    std.mem.writeInt(u32, ka_ptr[h + 8 ..][0..4], grid[2], .little);
                    std.mem.writeInt(u16, ka_ptr[h + 12 ..][0..2], @intCast(block[0]), .little);
                    std.mem.writeInt(u16, ka_ptr[h + 14 ..][0..2], @intCast(block[1]), .little);
                    std.mem.writeInt(u16, ka_ptr[h + 16 ..][0..2], @intCast(block[2]), .little);
                    std.mem.writeInt(u16, ka_ptr[h + 64 ..][0..2], dims, .little);
                }
            }
            g.last_ka_off = @intCast(ka_off);
            var raw: hal.RawAqlPacket = undefined;
            const pkt: *AqlDispatchPacket = @ptrCast(@alignCast(&raw));
            pkt.setup = dims;
            pkt.workgroup_size_x = @intCast(block[0]);
            pkt.workgroup_size_y = @intCast(block[1]);
            pkt.workgroup_size_z = @intCast(block[2]);
            pkt.reserved0 = 0;
            pkt.grid_size_x = grid[0] * block[0];
            pkt.grid_size_y = grid[1] * block[1];
            pkt.grid_size_z = grid[2] * block[2];
            pkt.private_segment_size = k.private_segment_size;
            pkt.group_segment_size = k.group_segment_size + lds_bytes;
            pkt.kernel_object = k.symbol_ptr;
            pkt.kernarg_address = ka_va;
            pkt.reserved2 = 0;
            pkt.completion_signal = 0;
            const acq: hal.FenceScope = opts.acquire orelse .agent;
            const rel: hal.FenceScope = opts.release orelse .agent;
            pkt.header = buildDispatchHeader(opts, acq, rel);
            g.packets.append(g.allocator, raw) catch return error.OutOfMemory;
            g.last_is_barrier_safe = opts.barrier;
            return;
        }

        if (q.kernarg_pos + aligned_sz > KERNARG_RING_BYTES) {
            q.kernarg_pos = 0;
        }
        const ka_off = q.kernarg_pos;
        q.kernarg_pos += aligned_sz;
        const ka_va = q.kernarg_buf.va + ka_off;
        const ka_ptr = q.kernarg_buf.host_ptr.? + ka_off;

        if (kernarg_bytes.len > 0) {
            @memcpy(ka_ptr[0..kernarg_bytes.len], kernarg_bytes);
        }
        if (aligned_sz > kernarg_bytes.len) {
            @memset(ka_ptr[kernarg_bytes.len..aligned_sz], 0);
        }

        if (k.hidden_offset) |hid| {
            const h: usize = hid;
            if (h + 66 <= aligned_sz) {
                std.mem.writeInt(u32, ka_ptr[h + 0 ..][0..4], grid[0], .little);
                std.mem.writeInt(u32, ka_ptr[h + 4 ..][0..4], grid[1], .little);
                std.mem.writeInt(u32, ka_ptr[h + 8 ..][0..4], grid[2], .little);
                std.mem.writeInt(u16, ka_ptr[h + 12 ..][0..2], @intCast(block[0]), .little);
                std.mem.writeInt(u16, ka_ptr[h + 14 ..][0..2], @intCast(block[1]), .little);
                std.mem.writeInt(u16, ka_ptr[h + 16 ..][0..2], @intCast(block[2]), .little);
                std.mem.writeInt(u16, ka_ptr[h + 64 ..][0..2], dims, .little);
            }
        }

        try waitRingSpace(q);

        const idx = q.write_idx;
        q.write_idx += 1;
        const slot: usize = @intCast(idx & (QUEUE_PACKETS - 1));
        const ring_pkts: [*]AqlDispatchPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
        const pkt = &ring_pkts[slot];

        pkt.setup = dims;
        pkt.workgroup_size_x = @intCast(block[0]);
        pkt.workgroup_size_y = @intCast(block[1]);
        pkt.workgroup_size_z = @intCast(block[2]);
        pkt.reserved0 = 0;
        pkt.grid_size_x = grid[0] * block[0];
        pkt.grid_size_y = grid[1] * block[1];
        pkt.grid_size_z = grid[2] * block[2];
        pkt.private_segment_size = k.private_segment_size;
        pkt.group_segment_size = k.group_segment_size + lds_bytes;
        pkt.kernel_object = k.symbol_ptr;
        pkt.kernarg_address = ka_va;
        pkt.reserved2 = 0;

        if (signal) |sig| {
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
            pkt.completion_signal = sig.handle_va;
            if (q.kernel_trace) |kt| {
                if (kt.len < kt.entries.len) {
                    kt.entries[kt.len] = .{ .symbol_ptr = k.symbol_ptr, .sig = sig.* };
                    kt.len += 1;
                }
            }
        } else if (q.kernel_trace) |kt| {
            if (kt.len < kt.sigs.len and kt.len < kt.entries.len) {
                const tsig = &kt.sigs[kt.len];
                if (tsig.host_ptr) |hp| {
                    @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(hp))), 1, .release);
                }
                pkt.completion_signal = tsig.handle_va;
                kt.entries[kt.len] = .{ .symbol_ptr = k.symbol_ptr, .sig = tsig.* };
                kt.len += 1;
            } else {
                pkt.completion_signal = 0;
            }
        } else {
            pkt.completion_signal = 0;
        }

        const hgen = self.host_write_gen.load(.acquire);
        const acq: hal.FenceScope = opts.acquire orelse if (q.seen_host_gen != hgen) .system else .agent;
        if (acq == .system) q.seen_host_gen = hgen;
        const rel: hal.FenceScope = opts.release orelse if (signal != null) .system else .agent;
        const header = buildDispatchHeader(opts, acq, rel);
        @atomicStore(u16, &pkt.header, header, .release);

        if (opts.flush_doorbell or (signal != null and !opts.suppress_doorbell) or (q.write_idx - q.last_flushed_idx) >= 16) {
            flushQueuePtr(q);
        }
    }

    fn submitBarrierEx(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        deps: []const hal.Signal,
        signal: ?*hal.Signal,
        opts: hal.DispatchOpts,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return error.InvalidGpu;
        const q = &(self.queues.items[q_handle.idx] orelse return error.InvalidGpu);

        const acq: hal.FenceScope = opts.acquire orelse .system;
        if (q.capture_graph) |g| {
            const rel: hal.FenceScope = opts.release orelse .none;
            var raw: hal.RawAqlPacket = undefined;
            const pkt: *AqlBarrierPacket = @ptrCast(@alignCast(&raw));
            pkt.reserved0 = 0;
            pkt.reserved1 = 0;
            pkt.reserved2 = 0;
            for (0..5) |i| {
                pkt.dep_signal[i] = if (i < deps.len) deps[i].handle_va else 0;
            }
            pkt.completion_signal = 0;
            pkt.header = buildBarrierHeader(opts, acq, rel);
            g.packets.append(g.allocator, raw) catch return error.OutOfMemory;
            g.last_is_barrier_safe = opts.barrier;
            return;
        }

        try waitRingSpace(q);

        const idx = q.write_idx;
        q.write_idx += 1;
        const slot: usize = @intCast(idx & (QUEUE_PACKETS - 1));
        const ring_pkts: [*]AqlBarrierPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
        const pkt = &ring_pkts[slot];
        pkt.reserved0 = 0;
        pkt.reserved1 = 0;
        pkt.reserved2 = 0;
        for (0..5) |i| {
            pkt.dep_signal[i] = if (i < deps.len) deps[i].handle_va else 0;
        }
        if (signal) |sig| {
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
            pkt.completion_signal = sig.handle_va;
        } else {
            pkt.completion_signal = 0;
        }
        const rel: hal.FenceScope = opts.release orelse if (signal != null) .system else .none;
        const header = buildBarrierHeader(opts, acq, rel);
        @atomicStore(u16, &pkt.header, header, .release);

        if (acq == .system) {
            q.seen_host_gen = self.host_write_gen.load(.acquire);
        }
        if (opts.flush_doorbell or (signal != null and !opts.suppress_doorbell) or (q.write_idx - q.last_flushed_idx) >= 16) {
            flushQueuePtr(q);
        }
    }

    fn submitBarrier(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        deps: []const hal.Signal,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        return submitBarrierEx(ctx, q_handle, deps, signal, .{
            .barrier = true,
            .acquire = .system,
            .release = if (signal != null) .system else .none,
            .flush_doorbell = true,
        });
    }

    fn waitSignal(ctx: *anyopaque, q_handle: hal.QueueHandle, sig: *hal.Signal, timeout_ns: u64) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.idx < self.queues.items.len) {
            if (self.queues.items[q_handle.idx]) |*q| {
                flushQueuePtr(q);
            }
        }
        const val_ptr: *const i64 = @ptrCast(@volatileCast(sig.host_ptr orelse return error.InvalidGpu));
        var ts0: linux.timespec = undefined;
        _ = linux.clock_gettime(.MONOTONIC, &ts0);
        const t0_ns: i128 = @as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec;
        var last_poke_ns: i128 = t0_ns;
        var elapsed_ns: i128 = 0;
        var spin_i: u32 = 0;

        while (true) {
            if (@atomicLoad(i64, val_ptr, .acquire) == 0) return;
            if (elapsed_ns >= 64_000 or (spin_i & 255) == 0) {
                var ts1: linux.timespec = undefined;
                _ = linux.clock_gettime(.MONOTONIC, &ts1);
                const t1_ns: i128 = @as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec;
                elapsed_ns = t1_ns - t0_ns;
                if (elapsed_ns >= @as(i128, timeout_ns)) {
                    if (q_handle.idx < self.queues.items.len) {
                        if (self.queues.items[q_handle.idx]) |q| {
                            const rp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x80));
                            const wp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x38));
                            const hdp_ok = self.devs[q.dev_idx].hdp_buf != null;
                            const rptr_val = rp.*;
                            const slot: usize = @intCast(rptr_val & (QUEUE_PACKETS - 1));
                            const ring_pkts: [*]const AqlDispatchPacket = @ptrCast(@alignCast(q.ring_buf.host_ptr.?));
                            const pkt = ring_pkts[slot];
                            std.debug.print(
                                "KFD waitSignal timeout: wptr={d} rptr={d} sig={d} hdp={} lds_hi=0x{x} scr_hi=0x{x} pkt(hdr=0x{x} wg=({d},{d},{d}) grid=({d},{d},{d}) kobj=0x{x} ka=0x{x})\n",
                                .{
                                    wp.*,
                                    rptr_val,
                                    @atomicLoad(i64, val_ptr, .monotonic),
                                    hdp_ok,
                                    self.devs[q.dev_idx].ap.lds_base >> 32,
                                    self.devs[q.dev_idx].ap.scratch_base >> 32,
                                    pkt.header,
                                    pkt.workgroup_size_x,
                                    pkt.workgroup_size_y,
                                    pkt.workgroup_size_z,
                                    pkt.grid_size_x,
                                    pkt.grid_size_y,
                                    pkt.grid_size_z,
                                    pkt.kernel_object,
                                    pkt.kernarg_address,
                                },
                            );
                        }
                    }
                    return error.Timeout;
                }
                // Idempotent re-ring handles async MEC MAP_QUEUES / Navi21 GFXOFF exit race cleanly.
                if (t1_ns - last_poke_ns >= 1_000_000) {
                    if (q_handle.idx < self.queues.items.len) {
                        if (self.queues.items[q_handle.idx]) |q| {
                            const rp: *const volatile u64 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0x80));
                            if (q.write_idx > 0 and rp.* < q.write_idx) {
                                asm volatile ("mfence" ::: .{ .memory = true });
                                q.doorbell_ptr.* = q.write_idx - 1;
                            }
                        }
                    }
                    last_poke_ns = t1_ns;
                }
            }
            if (elapsed_ns < 64_000) {
                spin_i +%= 1;
                std.atomic.spinLoopHint();
            } else if (elapsed_ns < 500_000) {
                std.Thread.yield() catch {};
            } else {
                const req = linux.timespec{ .sec = 0, .nsec = 50_000 };
                _ = linux.nanosleep(&req, null);
            }
        }
    }

    fn ensureBlitReady(self: *KfdAql, dev: u32) hal.Error!void {
        self.mu.lock();
        defer self.mu.unlock();
        if (dev >= self.num_devs) return error.InvalidGpu;
        if (self.devs[dev].blit_kernel != null and self.devs[dev].blit_batch_kernel != null) return;
        const blit_bytes = if (self.devs[dev].topo.gfx_target >= 110000)
            BLIT_COPY_RDNA3_HSACO
        else
            BLIT_COPY_RDNA2_HSACO;
        if (blit_bytes.len == 0) return error.Unsupported;

        const stage = try self.allocMemInternal(dev, BLIT_STAGE_BYTES, .host_pinned);
        errdefer self.freeMemInternal(stage);
        const q = try self.createQueueInternal(dev, .normal);
        errdefer self.destroyQueueInternal(q.idx);
        const sig0 = try self.allocSignalInternal(dev);
        errdefer self.freeSignalInternal(dev, sig0);
        const sig1 = try self.allocSignalInternal(dev);
        errdefer self.freeSignalInternal(dev, sig1);
        const mod = try self.loadModuleInternal(dev, blit_bytes, true);
        const kernel = try self.getKernelInternal(mod, "hix2_blit_copy");
        const batch_kernel = try self.getKernelInternal(mod, "hix2_blit_batch");

        self.devs[dev].blit_kernel = kernel;
        self.devs[dev].blit_batch_kernel = batch_kernel;
        self.devs[dev].blit_stage = stage;
        self.devs[dev].blit_queue = q;
        self.devs[dev].blit_sigs = .{ sig0, sig1 };
    }

    fn launchBlit(self: *KfdAql, dev: u32, dst_va: u64, src_va: u64, nbytes: usize, sig_ptr: *hal.Signal) hal.Error!void {
        if (nbytes == 0) return;
        const d = &self.devs[dev];
        if (d.blit_poisoned) return error.Timeout;
        const q = d.blit_queue orelse return error.InvalidGpu;
        const k = d.blit_kernel orelse return error.KernelNotFound;
        const args = BlitCopyArgs{
            .dst_va = dst_va,
            .src_va = src_va,
            .nbytes = @intCast(nbytes),
        };
        const n_work: usize = if (((dst_va | src_va) & 15) == 0) (nbytes + 15) / 16 else nbytes;
        const blocks: u32 = @intCast(@min(@max((n_work + 255) / 256, 1), 1024));
        try submitKernelEx(self, q, k, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig_ptr, .{ .acquire = .system, .release = .system, .flush_doorbell = true });
    }

    fn waitBlit(self: *KfdAql, dev: u32, sig_ptr: *hal.Signal) hal.Error!void {
        const d = &self.devs[dev];
        const q = d.blit_queue orelse return error.InvalidGpu;
        waitSignal(self, q, sig_ptr, 30_000_000_000) catch |err| {
            d.blit_poisoned = true;
            self.destroyQueueInternal(q.idx);
            d.blit_queue = null;
            return err;
        };
    }

    fn blitTransfer(self: *KfdAql, buf: hal.GpuBuf, offset: usize, src: ?[]const u8, dst: ?[]u8) hal.Error!void {
        if (buf.dev_idx >= self.num_devs) return error.InvalidGpu;
        const d = &self.devs[buf.dev_idx];
        if (d.blit_poisoned) return error.Timeout;
        const len = if (src) |s| s.len else dst.?.len;
        if (len == 0) return;
        try self.ensureBlitReady(buf.dev_idx);
        const stage = d.blit_stage orelse return error.OutOfMemory;
        const stage_ptr = stage.host_ptr orelse return error.Unsupported;
        const sig0_ptr = &(d.blit_sigs[0] orelse return error.InvalidGpu);

        // Single-chunk fast path (<= 16 MiB)
        if (len <= BLIT_HALF_BYTES) {
            if (src) |s| {
                @memcpy(stage_ptr[0..len], s);
                asm volatile ("mfence" ::: .{ .memory = true });
                try self.launchBlit(buf.dev_idx, buf.va + offset, stage.va, len, sig0_ptr);
                try self.waitBlit(buf.dev_idx, sig0_ptr);
            } else {
                try self.launchBlit(buf.dev_idx, stage.va, buf.va + offset, len, sig0_ptr);
                try self.waitBlit(buf.dev_idx, sig0_ptr);
                asm volatile ("lfence" ::: .{ .memory = true });
                @memcpy(dst.?, stage_ptr[0..len]);
            }
            return;
        }

        // Double-buffered pipeline (> 16 MiB): overlap host @memcpy with GPU blit across 2x 16 MiB halves.
        const sig1_ptr = &(d.blit_sigs[1] orelse return error.InvalidGpu);
        const sigs = [2]*hal.Signal{ sig0_ptr, sig1_ptr };
        var in_flight: [2]bool = .{ false, false };
        errdefer for (0..2) |h| {
            if (in_flight[h]) self.waitBlit(buf.dev_idx, sigs[h]) catch {};
        };

        if (src) |s| {
            var pos: usize = 0;
            var half: usize = 0;
            while (pos < len) {
                if (in_flight[half]) {
                    try self.waitBlit(buf.dev_idx, sigs[half]);
                    in_flight[half] = false;
                }
                const chunk = @min(len - pos, BLIT_HALF_BYTES);
                const half_off = half * BLIT_HALF_BYTES;
                @memcpy(stage_ptr[half_off .. half_off + chunk], s[pos .. pos + chunk]);
                asm volatile ("mfence" ::: .{ .memory = true });
                try self.launchBlit(buf.dev_idx, buf.va + offset + pos, stage.va + half_off, chunk, sigs[half]);
                in_flight[half] = true;
                pos += chunk;
                half ^= 1;
            }
            for (0..2) |h| {
                if (in_flight[h]) {
                    try self.waitBlit(buf.dev_idx, sigs[h]);
                    in_flight[h] = false;
                }
            }
        } else {
            const out_dst = dst.?;
            const first_chunk = @min(len, BLIT_HALF_BYTES);
            try self.launchBlit(buf.dev_idx, stage.va, buf.va + offset, first_chunk, sigs[0]);
            var pending_pos: [2]usize = .{ 0, 0 };
            var pending_len: [2]usize = .{ first_chunk, 0 };
            in_flight[0] = true;
            var pos: usize = first_chunk;
            var cur_half: usize = 0;
            while (pos < len) {
                const next_half = cur_half ^ 1;
                const next_chunk = @min(len - pos, BLIT_HALF_BYTES);
                const next_off = next_half * BLIT_HALF_BYTES;
                try self.launchBlit(buf.dev_idx, stage.va + next_off, buf.va + offset + pos, next_chunk, sigs[next_half]);
                pending_pos[next_half] = pos;
                pending_len[next_half] = next_chunk;
                in_flight[next_half] = true;
                pos += next_chunk;

                try self.waitBlit(buf.dev_idx, sigs[cur_half]);
                in_flight[cur_half] = false;
                asm volatile ("lfence" ::: .{ .memory = true });
                const cur_off = cur_half * BLIT_HALF_BYTES;
                @memcpy(
                    out_dst[pending_pos[cur_half] .. pending_pos[cur_half] + pending_len[cur_half]],
                    stage_ptr[cur_off .. cur_off + pending_len[cur_half]],
                );
                cur_half = next_half;
            }
            if (in_flight[cur_half]) {
                try self.waitBlit(buf.dev_idx, sigs[cur_half]);
                in_flight[cur_half] = false;
                asm volatile ("lfence" ::: .{ .memory = true });
                const cur_off = cur_half * BLIT_HALF_BYTES;
                @memcpy(
                    out_dst[pending_pos[cur_half] .. pending_pos[cur_half] + pending_len[cur_half]],
                    stage_ptr[cur_off .. cur_off + pending_len[cur_half]],
                );
            }
        }
    }

    fn copyH2DInternal(self: *KfdAql, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        if (offset + src.len > buf.size) return error.OutOfMemory;
        if (src.len == 0) return;
        _ = self.host_write_gen.fetchAdd(1, .release);
        if (buf.host_ptr) |hp| {
            @memcpy(hp[offset .. offset + src.len], src);
            asm volatile ("sfence" ::: .{ .memory = true });
            const p: *const volatile u8 = @ptrCast(hp + offset);
            _ = p.*;
            return;
        }
        return self.blitTransfer(buf, offset, src, null);
    }

    fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        return fromCtx(ctx).copyH2DInternal(buf, offset, src);
    }

    fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
        const self = fromCtx(ctx);
        if (offset + dst.len > buf.size) return error.OutOfMemory;
        if (dst.len == 0) return;
        if (shouldUseBlitForD2H(buf.kind, buf.host_ptr != null, dst.len)) {
            return self.blitTransfer(buf, offset, null, dst) catch |err| {
                if (buf.host_ptr) |hp| {
                    if (err == error.Unsupported or err == error.KernelNotFound) {
                        asm volatile ("lfence" ::: .{ .memory = true });
                        @memcpy(dst, hp[offset .. offset + dst.len]);
                        return;
                    }
                }
                return err;
            };
        }
        if (buf.host_ptr) |hp| {
            asm volatile ("lfence" ::: .{ .memory = true });
            @memcpy(dst, hp[offset .. offset + dst.len]);
            return;
        }
        return self.blitTransfer(buf, offset, null, dst);
    }

    fn pollSignal(_: *anyopaque, sig: *const hal.Signal) bool {
        const val_ptr: *const i64 = @ptrCast(@volatileCast(sig.host_ptr orelse return true));
        return @atomicLoad(i64, val_ptr, .acquire) == 0;
    }

    fn submitCopyAsync(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        dst_va: u64,
        src_va: u64,
        nbytes: usize,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.dev_idx >= self.num_devs) return error.InvalidGpu;
        if (nbytes == 0) {
            if (signal != null) try submitBarrier(ctx, q_handle, &.{}, signal);
            return;
        }
        try self.ensureBlitReady(q_handle.dev_idx);
        const k = self.devs[q_handle.dev_idx].blit_kernel orelse return error.KernelNotFound;
        const args = BlitCopyArgs{
            .dst_va = dst_va,
            .src_va = src_va,
            .nbytes = @intCast(nbytes),
        };
        const n_work: usize = if (((dst_va | src_va) & 15) == 0) (nbytes + 15) / 16 else nbytes;
        const blocks: u32 = @intCast(@min(@max((n_work + 255) / 256, 1), 1024));
        try submitKernelEx(ctx, q_handle, k, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), signal, .{
            .acquire = .system,
            .release = .system,
            .flush_doorbell = (signal != null),
        });
    }

    fn submitCopyBatchAsync(
        ctx: *anyopaque,
        q_handle: hal.QueueHandle,
        descs_va: u64,
        count_va: u64,
        max_descs: u32,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q_handle.dev_idx >= self.num_devs) return error.InvalidGpu;
        if (max_descs == 0 or descs_va == 0) {
            if (signal != null) try submitBarrier(ctx, q_handle, &.{}, signal);
            return;
        }
        try self.ensureBlitReady(q_handle.dev_idx);
        const k = self.devs[q_handle.dev_idx].blit_batch_kernel orelse return error.KernelNotFound;
        const args = BlitBatchArgs{
            .descs_va = descs_va,
            .count_va = count_va,
            .max_descs = max_descs,
            .pad = 0,
        };
        const blocks_x: u32 = @min(max_descs, 256);
        const blocks_y: u32 = if (blocks_x < 64) @min(@as(u32, 64) / blocks_x, 16) else 1;
        try submitKernelEx(ctx, q_handle, k, .{ blocks_x, blocks_y, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), signal, .{
            .acquire = .system,
            .release = .system,
            .flush_doorbell = (signal != null),
        });
    }

    fn allocSignal(ctx: *anyopaque, dev: u32) hal.Error!hal.Signal {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        return self.allocSignalInternal(dev);
    }

    fn allocSignalInternal(self: *KfdAql, dev: u32) hal.Error!hal.Signal {
        if (dev >= self.num_devs) return error.InvalidGpu;
        const d = &self.devs[dev];
        const sp = d.sig_pool_buf orelse return error.InvalidGpu;
        const idx: usize = if (d.sig_free_len > 0) blk: {
            d.sig_free_len -= 1;
            break :blk d.sig_free_stack[d.sig_free_len];
        } else blk: {
            if (d.sig_next >= SIG_POOL_CAP) return error.OutOfMemory;
            const i = d.sig_next;
            d.sig_next += 1;
            break :blk i;
        };
        const off = idx * 64;
        const sig: *AmdSignal = @ptrCast(@alignCast(sp.host_ptr.? + off));
        sig.* = .{
            .kind = 1, // AMD_SIGNAL_KIND_USER
            .value = 1,
            .event_mailbox_ptr = 0,
            .event_id = 0,
            .reserved1 = 0,
            .start_ts = 0,
            .end_ts = 0,
            .queue_ptr = 0,
            .reserved3 = .{ 0, 0 },
        };
        return .{
            .handle_va = sp.va + off,
            .host_ptr = @ptrCast(&sig.value),
        };
    }

    fn freeSignal(ctx: *anyopaque, dev: u32, sig: hal.Signal) void {
        const self = fromCtx(ctx);
        self.mu.lock();
        defer self.mu.unlock();
        self.freeSignalInternal(dev, sig);
    }

    fn freeSignalInternal(self: *KfdAql, dev: u32, sig: hal.Signal) void {
        if (dev >= self.num_devs) return;
        const d = &self.devs[dev];
        const sp = d.sig_pool_buf orelse return;
        if (sig.handle_va < sp.va) return;
        const off = sig.handle_va - sp.va;
        if (off >= SIG_POOL_CAP * 64 or (off & 63) != 0) return;
        if (d.sig_free_len < SIG_POOL_CAP) {
            d.sig_free_stack[d.sig_free_len] = @intCast(off / 64);
            d.sig_free_len += 1;
        }
    }

    fn setQueueProfiling(ctx: *anyopaque, q_handle: hal.QueueHandle, enable: bool) void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return;
        const q = &(self.queues.items[q_handle.idx] orelse return);
        const props_ptr: *volatile u32 = @ptrCast(@alignCast(q.ctrl_buf.host_ptr.? + 0xb4));
        const bit: u32 = 1 << 3; // AMD_QUEUE_PROPERTIES_ENABLE_PROFILING
        props_ptr.* = if (enable) (props_ptr.* | bit) else (props_ptr.* & ~bit);
        asm volatile ("mfence" ::: .{ .memory = true });
    }

    fn setQueueKernelTrace(ctx: *anyopaque, q_handle: hal.QueueHandle, trace: ?*hal.KernelTraceBuf) void {
        const self = fromCtx(ctx);
        if (q_handle.idx >= self.queues.items.len) return;
        const q = &(self.queues.items[q_handle.idx] orelse return);
        q.kernel_trace = trace;
    }

    fn resolveKernelName(ctx: *anyopaque, dev: u32, symbol_ptr: u64) []const u8 {
        const self = fromCtx(ctx);
        for (self.modules.items) |m| {
            if (m.dev_idx != dev) continue;
            if (symbol_ptr < m.vram_buf.va or symbol_ptr >= m.vram_buf.va + m.vram_buf.size) continue;
            const off = symbol_ptr - m.vram_buf.va;
            for (m.parsed.kernels) |k| {
                if (k.symbol_off == off) return k.name;
            }
        }
        return "";
    }

    fn getClockCounters(ctx: *anyopaque, dev: u32) hal.Error!hal.ClockCounters {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or self.kfd_fd < 0) return error.InvalidGpu;
        var args = KfdClockCountersArgs{ .gpu_id = self.devs[dev].topo.gpu_id };
        try kfdIoctl(self.kfd_fd, IOC_GET_CLOCK_COUNTERS, &args);
        return .{
            .gpu_clock = args.gpu_clock_counter,
            .cpu_clock = args.cpu_clock_counter,
            .system_clock = args.system_clock_counter,
            .system_freq = args.system_clock_freq,
        };
    }

    fn readSignalTs(_: *anyopaque, sig: *const hal.Signal) hal.SignalTimestamps {
        const val_ptr = sig.host_ptr orelse return .{};
        const base_addr = @intFromPtr(val_ptr) - @offsetOf(AmdSignal, "value");
        const full: *const volatile AmdSignal = @ptrFromInt(base_addr);
        asm volatile ("lfence" ::: .{ .memory = true });
        return .{
            .start_ts = full.start_ts,
            .end_ts = full.end_ts,
        };
    }

    fn openSmiEvents(ctx: *anyopaque, dev: u32, mask: u64) hal.Error!i32 {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs or self.kfd_fd < 0) return error.InvalidGpu;
        var args = KfdSmiEventsArgs{ .gpuid = self.devs[dev].topo.gpu_id };
        try kfdIoctl(self.kfd_fd, IOC_SMI_EVENTS, &args);
        const fd: linux.fd_t = @intCast(args.anon_fd);
        errdefer _ = linux.close(fd);
        var m = mask;
        const w_rc = linux.write(fd, std.mem.asBytes(&m).ptr, @sizeOf(u64));
        if (linux.errno(w_rc) != .SUCCESS) return error.IoctlFailed;
        const get_rc = linux.fcntl(fd, linux.F.GETFL, 0);
        if (linux.errno(get_rc) == .SUCCESS) {
            const nb: u32 = @bitCast(linux.O{ .NONBLOCK = true });
            _ = linux.fcntl(fd, linux.F.SETFL, get_rc | @as(usize, nb));
        }
        return fd;
    }
};

pub const D2H_BLIT_THRESHOLD: usize = 4096;

/// Routes large reads from WC/VRAM-mapped buffers (> D2H_BLIT_THRESHOLD bytes) through
/// the GPU blit DMA engine so ReBAR host reads do not stall on uncached PCIe loads.
pub fn shouldUseBlitForD2H(kind: hal.MemKind, has_host_ptr: bool, len: usize) bool {
    if (len == 0) return false;
    if (!has_host_ptr) return true;
    if (kind == .host_pinned) return false;
    return len > D2H_BLIT_THRESHOLD;
}

test "shouldUseBlitForD2H routes large VRAM reads through GPU blit" {
    try std.testing.expect(!shouldUseBlitForD2H(.device_cached, true, 0));
    try std.testing.expect(!shouldUseBlitForD2H(.device_cached, false, 0));
    try std.testing.expect(!shouldUseBlitForD2H(.host_pinned, true, 4));
    try std.testing.expect(!shouldUseBlitForD2H(.host_pinned, true, 130_000_000));
    try std.testing.expect(shouldUseBlitForD2H(.host_gpu_cached, false, 4));
    try std.testing.expect(shouldUseBlitForD2H(.host_gpu_cached, false, 130_000_000));
    try std.testing.expect(shouldUseBlitForD2H(.device_cached, false, 4));
    try std.testing.expect(shouldUseBlitForD2H(.device_cached, false, D2H_BLIT_THRESHOLD));
    for ([_]hal.MemKind{ .device_cached, .device_uncached, .host_vram_bar }) |kind| {
        try std.testing.expect(!shouldUseBlitForD2H(kind, true, 4));
        try std.testing.expect(!shouldUseBlitForD2H(kind, true, D2H_BLIT_THRESHOLD));
        try std.testing.expect(shouldUseBlitForD2H(kind, true, D2H_BLIT_THRESHOLD + 1));
        try std.testing.expect(shouldUseBlitForD2H(kind, true, 130_000_000));
    }
}

test "buildDispatchHeader encodes barrier and fence scopes" {
    const h_agent = buildDispatchHeader(.{ .barrier = true }, .agent, .agent);
    try std.testing.expectEqual(@as(u16, 2 | (1 << 8) | (1 << 9) | (1 << 11)), h_agent);
    const h_nobar = buildDispatchHeader(.{ .barrier = false }, .none, .system);
    try std.testing.expectEqual(@as(u16, 2 | (0 << 8) | (0 << 9) | (2 << 11)), h_nobar);
}

test "buildBarrierHeader encodes barrier and fence scopes" {
    const h_none = buildBarrierHeader(.{ .barrier = false }, .none, .none);
    try std.testing.expectEqual(@as(u16, 3), h_none);
    const h_sys_acq = buildBarrierHeader(.{ .barrier = true }, .system, .none);
    try std.testing.expectEqual(@as(u16, 3 | (1 << 8) | (2 << 9)), h_sys_acq);
}
