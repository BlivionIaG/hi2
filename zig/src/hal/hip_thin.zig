const std = @import("std");
const build_options = @import("build_options");
const hal = @import("hal.zig");
const BLIT_COPY_RDNA2_HSACO: []const u8 = @embedFile("blit_copy_rdna2_hsaco");
const BLIT_COPY_RDNA3_HSACO: []const u8 = @embedFile("blit_copy_rdna3_hsaco");
const BlitDesc = extern struct {
    dst_va: u64,
    src_va: u64,
    nbytes: u64,
    flags: u64,
};
const BlitBatchArgs = extern struct {
    descs_va: u64,
    count_va: u64,
    max_descs: u32,
    pad: u32 = 0,
};

const hipError_t = c_int;
const hipSuccess: hipError_t = 0;

const HipModule = ?*anyopaque;
const HipFunction = ?*anyopaque;
const HipStream = ?*anyopaque;
const HipEvent = ?*anyopaque;

const FnHipInit = *const fn (flags: c_uint) callconv(.c) hipError_t;
const FnHipSetDevice = *const fn (deviceId: c_int) callconv(.c) hipError_t;
const FnHipGetDeviceCount = *const fn (count: *c_int) callconv(.c) hipError_t;
const FnHipMalloc = *const fn (ptr: *?*anyopaque, size: usize) callconv(.c) hipError_t;
const FnHipFree = *const fn (ptr: ?*anyopaque) callconv(.c) hipError_t;
const FnHipHostMalloc = *const fn (ptr: *?*anyopaque, size: usize, flags: c_uint) callconv(.c) hipError_t;
const FnHipHostFree = *const fn (ptr: ?*anyopaque) callconv(.c) hipError_t;
const FnHipMemcpyHtoD = *const fn (dst: ?*anyopaque, src: *const anyopaque, sizeBytes: usize, kind: c_int) callconv(.c) hipError_t;
const FnHipMemcpyDtoH = *const fn (dst: *anyopaque, src: ?*const anyopaque, sizeBytes: usize, kind: c_int) callconv(.c) hipError_t;
const FnHipModuleLoadData = *const fn (mod: *HipModule, image: *const anyopaque) callconv(.c) hipError_t;
const FnHipModuleUnload = *const fn (mod: HipModule) callconv(.c) hipError_t;
const FnHipModuleGetFunction = *const fn (func: *HipFunction, mod: HipModule, kname: [*:0]const u8) callconv(.c) hipError_t;
const FnHipModuleLaunchKernel = *const fn (
    f: HipFunction,
    gridDimX: c_uint,
    gridDimY: c_uint,
    gridDimZ: c_uint,
    blockDimX: c_uint,
    blockDimY: c_uint,
    blockDimZ: c_uint,
    sharedMemBytes: c_uint,
    stream: HipStream,
    kernelParams: ?[*]?*anyopaque,
    extra: ?[*]?*anyopaque,
) callconv(.c) hipError_t;
const FnHipStreamCreateWithFlags = *const fn (stream: *HipStream, flags: c_uint) callconv(.c) hipError_t;
const FnHipStreamDestroy = *const fn (stream: HipStream) callconv(.c) hipError_t;
const FnHipStreamSynchronize = *const fn (stream: HipStream) callconv(.c) hipError_t;
const FnHipEventCreate = *const fn (event: *HipEvent) callconv(.c) hipError_t;
const FnHipEventDestroy = *const fn (event: HipEvent) callconv(.c) hipError_t;
const FnHipEventRecord = *const fn (event: HipEvent, stream: HipStream) callconv(.c) hipError_t;
const FnHipEventSynchronize = *const fn (event: HipEvent) callconv(.c) hipError_t;
const FnHipMemcpyAsync = *const fn (dst: ?*anyopaque, src: ?*const anyopaque, sizeBytes: usize, kind: c_int, stream: HipStream) callconv(.c) hipError_t;
const FnHipEventQuery = *const fn (event: HipEvent) callconv(.c) hipError_t;
const FnHipStreamWaitEvent = *const fn (stream: HipStream, event: HipEvent, flags: c_uint) callconv(.c) hipError_t;
const FnHipDeviceEnablePeerAccess = *const fn (peerDevice: c_int, flags: c_uint) callconv(.c) hipError_t;
const FnHipDeviceGetAttribute = *const fn (pi: *c_int, attr: c_int, deviceId: c_int) callconv(.c) hipError_t;
const hipDeviceAttributeMaxThreadsPerMultiProcessor: c_int = 57;
const hipDeviceAttributeMultiprocessorCount: c_int = 63;

pub fn simdsFromHipAttrs(mp_count: c_int, max_threads_per_mp: c_int) u32 {
    if (mp_count <= 0) return 144;
    // RDNA in WGP mode exposes WGPs as MPs (4 SIMD32s, 2048 max threads/MP @ 16 waves/SIMD);
    // CU mode exposes single CUs (2 SIMD32s, 1024 max threads/MP).
    const simds_per_mp: u32 = if (max_threads_per_mp >= 2048) 4 else 2;
    return @as(u32, @intCast(mp_count)) * simds_per_mp;
}

const hipMemcpyHostToDevice: c_int = 1;
const hipMemcpyDeviceToHost: c_int = 2;
const hipMemcpyDefault: c_int = 4;

const HIP_LAUNCH_PARAM_BUFFER_POINTER: ?*anyopaque = @ptrFromInt(1);
const HIP_LAUNCH_PARAM_BUFFER_SIZE: ?*anyopaque = @ptrFromInt(2);
const HIP_LAUNCH_PARAM_END: ?*anyopaque = @ptrFromInt(3);

const HipApi = struct {
    lib: std.DynLib,
    hipInit: FnHipInit,
    hipSetDevice: FnHipSetDevice,
    hipGetDeviceCount: FnHipGetDeviceCount,
    hipMalloc: FnHipMalloc,
    hipFree: FnHipFree,
    hipHostMalloc: FnHipHostMalloc,
    hipHostFree: FnHipHostFree,
    hipMemcpy: FnHipMemcpyHtoD,
    hipMemcpyDtoH: FnHipMemcpyDtoH,
    hipModuleLoadData: FnHipModuleLoadData,
    hipModuleUnload: FnHipModuleUnload,
    hipModuleGetFunction: FnHipModuleGetFunction,
    hipModuleLaunchKernel: FnHipModuleLaunchKernel,
    hipStreamCreateWithFlags: FnHipStreamCreateWithFlags,
    hipStreamDestroy: FnHipStreamDestroy,
    hipStreamSynchronize: FnHipStreamSynchronize,
    hipEventCreate: FnHipEventCreate,
    hipEventDestroy: FnHipEventDestroy,
    hipEventRecord: FnHipEventRecord,
    hipEventSynchronize: FnHipEventSynchronize,
    hipMemcpyAsync: ?FnHipMemcpyAsync,
    hipEventQuery: ?FnHipEventQuery,
    hipStreamWaitEvent: ?FnHipStreamWaitEvent,
    hipDeviceEnablePeerAccess: FnHipDeviceEnablePeerAccess,
    hipDeviceGetAttribute: ?FnHipDeviceGetAttribute,
};

fn loadSym(comptime T: type, lib: *std.DynLib, name: [:0]const u8) hal.Error!T {
    return lib.lookup(T, name) orelse return error.DynLibFailed;
}

pub const HipThin = struct {
    allocator: std.mem.Allocator,
    api: HipApi,
    arch_filter_gfx: ?u32 = null,
    devs: [8]c_int = @splat(0),
    simd_counts: [8]u32 = @splat(144),
    gfx_targets: [8]u32 = @splat(0),
    num_devs: u32 = 0,
    modules: std.ArrayList(HipModule) = .empty,
    functions: std.ArrayList(HipFunction) = .empty,
    streams: std.ArrayList(HipStream) = .empty,
    capture_graphs: std.ArrayList(?*hal.AqlGraph) = .empty,
    blit_batch_kernels: [8]?hal.KernelDesc = @splat(null),

    pub fn create(allocator: std.mem.Allocator) hal.Error!*HipThin {
        return createWithArch(allocator, null);
    }

    pub fn createWithArch(allocator: std.mem.Allocator, arch_filter: ?[]const u8) hal.Error!*HipThin {
        if (comptime @import("builtin").abi == .musl) {
            return error.DynLibFailed;
        }
        var lib = std.DynLib.open("/opt/rocm/core-7.14/lib/libamdhip64.so") catch
            std.DynLib.open("libamdhip64.so") catch return error.DynLibFailed;
        errdefer lib.close();

        const api = HipApi{
            .lib = lib,
            .hipInit = try loadSym(FnHipInit, &lib, "hipInit"),
            .hipSetDevice = try loadSym(FnHipSetDevice, &lib, "hipSetDevice"),
            .hipGetDeviceCount = try loadSym(FnHipGetDeviceCount, &lib, "hipGetDeviceCount"),
            .hipMalloc = try loadSym(FnHipMalloc, &lib, "hipMalloc"),
            .hipFree = try loadSym(FnHipFree, &lib, "hipFree"),
            .hipHostMalloc = try loadSym(FnHipHostMalloc, &lib, "hipHostMalloc"),
            .hipHostFree = try loadSym(FnHipHostFree, &lib, "hipHostFree"),
            .hipMemcpy = try loadSym(FnHipMemcpyHtoD, &lib, "hipMemcpy"),
            .hipMemcpyDtoH = try loadSym(FnHipMemcpyDtoH, &lib, "hipMemcpy"),
            .hipModuleLoadData = try loadSym(FnHipModuleLoadData, &lib, "hipModuleLoadData"),
            .hipModuleUnload = try loadSym(FnHipModuleUnload, &lib, "hipModuleUnload"),
            .hipModuleGetFunction = try loadSym(FnHipModuleGetFunction, &lib, "hipModuleGetFunction"),
            .hipModuleLaunchKernel = try loadSym(FnHipModuleLaunchKernel, &lib, "hipModuleLaunchKernel"),
            .hipStreamCreateWithFlags = try loadSym(FnHipStreamCreateWithFlags, &lib, "hipStreamCreateWithFlags"),
            .hipStreamDestroy = try loadSym(FnHipStreamDestroy, &lib, "hipStreamDestroy"),
            .hipStreamSynchronize = try loadSym(FnHipStreamSynchronize, &lib, "hipStreamSynchronize"),
            .hipEventCreate = try loadSym(FnHipEventCreate, &lib, "hipEventCreate"),
            .hipEventDestroy = try loadSym(FnHipEventDestroy, &lib, "hipEventDestroy"),
            .hipEventRecord = try loadSym(FnHipEventRecord, &lib, "hipEventRecord"),
            .hipEventSynchronize = try loadSym(FnHipEventSynchronize, &lib, "hipEventSynchronize"),
            .hipMemcpyAsync = lib.lookup(FnHipMemcpyAsync, "hipMemcpyAsync"),
            .hipEventQuery = lib.lookup(FnHipEventQuery, "hipEventQuery"),
            .hipStreamWaitEvent = lib.lookup(FnHipStreamWaitEvent, "hipStreamWaitEvent"),
            .hipDeviceEnablePeerAccess = try loadSym(FnHipDeviceEnablePeerAccess, &lib, "hipDeviceEnablePeerAccess"),
            .hipDeviceGetAttribute = lib.lookup(FnHipDeviceGetAttribute, "hipDeviceGetAttribute"),
        };

        const self = allocator.create(HipThin) catch return error.OutOfMemory;
        self.* = .{
            .allocator = allocator,
            .api = api,
            .arch_filter_gfx = if (arch_filter) |a| hal.parseGfxTarget(a) else null,
        };
        return self;
    }

    pub fn halHandle(self: *HipThin) hal.DeviceHAL {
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
        .beginGraphCapture = beginGraphCapture,
        .endGraphCapture = endGraphCapture,
        .replayGraph = replayGraph,
    };

    fn simdCount(ctx: *anyopaque, dev: u32) u32 {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return 0;
        return self.simd_counts[dev];
    }

    fn gfxTarget(ctx: *anyopaque, dev: u32) u32 {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return 0;
        return self.gfx_targets[dev];
    }

    fn fromCtx(ctx: *anyopaque) *HipThin {
        return @ptrCast(@alignCast(ctx));
    }

    fn initDevices(ctx: *anyopaque, gpu_indices: []const u32) hal.Error!hal.TopologyInfo {
        const self = fromCtx(ctx);
        if (gpu_indices.len == 0 or gpu_indices.len > 8) return error.InvalidGpu;
        if (self.api.hipInit(0) != hipSuccess) return error.HipError;
        var count: c_int = 0;
        if (self.api.hipGetDeviceCount(&count) != hipSuccess) return error.HipError;

        var info = hal.TopologyInfo{
            .backend = .hip_thin,
            .num_gpus = @intCast(gpu_indices.len),
            .gpus = undefined,
        };
        for (gpu_indices, 0..) |idx, i| {
            if (idx >= @as(u32, @intCast(count))) return error.InvalidGpu;
            self.devs[i] = @intCast(idx);
            var mp_count: c_int = 0;
            const simd: u32 = if (self.api.hipDeviceGetAttribute) |getAttr| blk_cu: {
                if (getAttr(&mp_count, hipDeviceAttributeMultiprocessorCount, @intCast(idx)) == hipSuccess and mp_count > 0) {
                    var max_threads: c_int = 2048;
                    if (getAttr(&max_threads, hipDeviceAttributeMaxThreadsPerMultiProcessor, @intCast(idx)) != hipSuccess or max_threads <= 0) {
                        max_threads = 2048;
                    }
                    break :blk_cu simdsFromHipAttrs(mp_count, max_threads);
                }
                break :blk_cu 144;
            } else 144;
            self.simd_counts[i] = simd;
            const gfx = self.arch_filter_gfx orelse hal.parseGfxTarget(build_options.gpu_arches[0]);
            self.gfx_targets[i] = gfx;
            info.gpus[i] = .{
                .dev_idx = @intCast(i),
                .gpu_id = idx,
                .drm_render_minor = 0,
                .simd_count = simd,
                .gfx_target = gfx,
                .location_id = 0,
            };
        }
        self.num_devs = @intCast(gpu_indices.len);
        return info;
    }

    fn deinit(ctx: *anyopaque) void {
        const self = fromCtx(ctx);
        for (self.streams.items) |s| {
            _ = self.api.hipStreamDestroy(s);
        }
        self.streams.deinit(self.allocator);
        self.capture_graphs.deinit(self.allocator);
        self.functions.deinit(self.allocator);
        for (self.modules.items) |m| {
            _ = self.api.hipModuleUnload(m);
        }
        self.modules.deinit(self.allocator);
        self.api.lib.close();
        self.allocator.destroy(self);
    }

    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return error.InvalidGpu;
        if (self.api.hipSetDevice(self.devs[dev]) != hipSuccess) return error.HipError;
        const sz = @max(bytes, 64);
        var ptr: ?*anyopaque = null;
        if (kind == .host_pinned or kind == .host_gpu_cached) {
            if (self.api.hipHostMalloc(&ptr, sz, 0x40000002) != hipSuccess) return error.OutOfMemory;
        } else {
            if (self.api.hipMalloc(&ptr, sz) != hipSuccess) return error.OutOfMemory;
        }
        const va = @intFromPtr(ptr);
        return .{
            .va = va,
            .size = sz,
            .handle = va,
            .host_ptr = if (kind == .host_pinned) @ptrCast(ptr) else null,
            .kind = kind,
            .dev_idx = dev,
        };
    }

    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        return error.Unsupported;
    }

    fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
        const self = fromCtx(ctx);
        const ptr: ?*anyopaque = @ptrFromInt(buf.va);
        if (buf.kind == .host_pinned or buf.kind == .host_gpu_cached) {
            _ = self.api.hipHostFree(ptr);
        } else {
            _ = self.api.hipFree(ptr);
        }
    }

    fn enablePeerAccess(ctx: *anyopaque, src_dev: u32, dst_dev: u32, buf: hal.GpuBuf) hal.Error!u64 {
        const self = fromCtx(ctx);
        if (src_dev >= self.num_devs or dst_dev >= self.num_devs) return error.InvalidGpu;
        if (src_dev != dst_dev) {
            if (self.api.hipSetDevice(self.devs[dst_dev]) != hipSuccess) return error.HipError;
            _ = self.api.hipDeviceEnablePeerAccess(self.devs[src_dev], 0);
        }
        return buf.va;
    }

    fn loadHsaco(ctx: *anyopaque, dev: u32, elf_bytes: []const u8) hal.Error!hal.ModuleHandle {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return error.InvalidGpu;
        if (self.api.hipSetDevice(self.devs[dev]) != hipSuccess) return error.HipError;
        var mod: HipModule = null;
        if (self.api.hipModuleLoadData(&mod, elf_bytes.ptr) != hipSuccess) return error.InvalidElf;
        const idx = self.modules.items.len;
        self.modules.append(self.allocator, mod) catch return error.OutOfMemory;
        return .{ .dev_idx = dev, .idx = idx };
    }

    fn getKernel(ctx: *anyopaque, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        const self = fromCtx(ctx);
        if (mod.idx >= self.modules.items.len) return error.KernelNotFound;
        if (self.api.hipSetDevice(self.devs[mod.dev_idx]) != hipSuccess) return error.HipError;
        var func: HipFunction = null;
        if (self.api.hipModuleGetFunction(&func, self.modules.items[mod.idx], symbol.ptr) != hipSuccess) {
            return error.KernelNotFound;
        }
        const fidx = self.functions.items.len;
        self.functions.append(self.allocator, func) catch return error.OutOfMemory;
        return .{
            .module_idx = mod.idx,
            .symbol_ptr = fidx,
            .kernarg_size = 0,
            .group_segment_size = 0,
            .private_segment_size = 0,
            .hidden_offset = null,
        };
    }

    fn createQueue(ctx: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return error.InvalidGpu;
        if (self.api.hipSetDevice(self.devs[dev]) != hipSuccess) return error.HipError;
        var st: HipStream = null;
        if (self.api.hipStreamCreateWithFlags(&st, 1) != hipSuccess) return error.HipError;
        const idx = self.streams.items.len;
        self.streams.append(self.allocator, st) catch return error.OutOfMemory;
        self.capture_graphs.append(self.allocator, null) catch return error.OutOfMemory;
        return .{ .dev_idx = dev, .idx = idx };
    }

    fn destroyQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        const self = fromCtx(ctx);
        if (q.idx < self.streams.items.len) {
            if (self.streams.items[q.idx]) |st| {
                _ = self.api.hipStreamDestroy(st);
                self.streams.items[q.idx] = null;
            }
            if (q.idx < self.capture_graphs.items.len) {
                self.capture_graphs.items[q.idx] = null;
            }
        }
    }

    fn beginGraphCapture(ctx: *anyopaque, q: hal.QueueHandle, graph: *hal.AqlGraph) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.streams.items.len or self.streams.items[q.idx] == null) return error.InvalidGpu;
        graph.reset();
        self.capture_graphs.items[q.idx] = graph;
    }

    fn endGraphCapture(ctx: *anyopaque, q: hal.QueueHandle) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.capture_graphs.items.len) return error.InvalidGpu;
        self.capture_graphs.items[q.idx] = null;
    }

    fn replayGraph(ctx: *anyopaque, q: hal.QueueHandle, graph: *const hal.AqlGraph, signal: ?*hal.Signal) hal.Error!void {
        const hp = graph.kernarg_buf.host_ptr orelse return error.InvalidGpu;
        const ops = graph.fallback_ops.items;
        if (ops.len == 0) {
            if (signal != null) try submitBarrier(ctx, q, &.{}, signal);
            return;
        }
        for (ops, 0..) |op, i| {
            const sig: ?*hal.Signal = if (i + 1 == ops.len) signal else null;
            switch (op) {
                .kernel => |ko| try submitKernelEx(ctx, q, ko.k, ko.grid, ko.block, ko.lds_bytes, hp[ko.ka_off..][0..ko.ka_len], sig, ko.opts),
                .barrier => |bo| try submitBarrier(ctx, q, bo.deps[0..bo.dep_count], sig),
            }
        }
    }

    fn submitKernel(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        return submitKernelEx(ctx, q, k, grid, block, lds_bytes, kernarg_bytes, signal, .{});
    }

    fn submitKernelEx(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        kernarg_bytes: []const u8,
        signal: ?*hal.Signal,
        opts: hal.DispatchOpts,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.streams.items.len or k.symbol_ptr >= self.functions.items.len) return error.HipError;
        if (q.idx < self.capture_graphs.items.len) {
            if (self.capture_graphs.items[q.idx]) |g| {
                const ka_len = kernarg_bytes.len;
                const ka_off = try g.allocKernarg(@max(ka_len, 64));
                const hp = g.kernarg_buf.host_ptr orelse return error.OutOfMemory;
                if (ka_len > 0) @memcpy(hp[ka_off..][0..ka_len], kernarg_bytes);
                g.last_ka_off = @intCast(ka_off);
                g.fallback_ops.append(g.allocator, .{ .kernel = .{
                    .k = k,
                    .grid = grid,
                    .block = block,
                    .lds_bytes = lds_bytes,
                    .ka_off = @intCast(ka_off),
                    .ka_len = @intCast(ka_len),
                    .opts = opts,
                } }) catch return error.OutOfMemory;
                return;
            }
        }
        if (self.api.hipSetDevice(self.devs[q.dev_idx]) != hipSuccess) return error.HipError;

        var ka_size: usize = kernarg_bytes.len;
        var extra = [_]?*anyopaque{
            HIP_LAUNCH_PARAM_BUFFER_POINTER,
            @constCast(@ptrCast(kernarg_bytes.ptr)),
            HIP_LAUNCH_PARAM_BUFFER_SIZE,
            @ptrCast(&ka_size),
            HIP_LAUNCH_PARAM_END,
        };
        const st = self.streams.items[q.idx];
        const func = self.functions.items[k.symbol_ptr];
        if (self.api.hipModuleLaunchKernel(
            func,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            lds_bytes,
            st,
            null,
            &extra,
        ) != hipSuccess) {
            return error.HipError;
        }
        if (signal) |sig| {
            if (sig.hip_event) |ev| {
                if (self.api.hipEventRecord(ev, st) != hipSuccess) return error.HipError;
            }
        }
    }

    fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}

    fn submitBarrier(ctx: *anyopaque, q: hal.QueueHandle, deps: []const hal.Signal, signal: ?*hal.Signal) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.streams.items.len) return error.HipError;
        if (q.idx < self.capture_graphs.items.len) {
            if (self.capture_graphs.items[q.idx]) |g| {
                var deps_arr: [5]hal.Signal = undefined;
                const dc = @min(deps.len, 5);
                for (0..dc) |i| deps_arr[i] = deps[i];
                g.fallback_ops.append(g.allocator, .{ .barrier = .{
                    .dep_count = @intCast(dc),
                    .deps = deps_arr,
                } }) catch return error.OutOfMemory;
                return;
            }
        }
        const st = self.streams.items[q.idx];
        if (deps.len > 0) {
            if (self.api.hipStreamWaitEvent) |wait_ev| {
                for (deps) |dep| {
                    if (dep.hip_event) |ev| {
                        if (wait_ev(st, ev, 0) != hipSuccess) return error.HipError;
                    }
                }
            } else {
                for (deps) |dep| {
                    if (dep.hip_event) |ev| {
                        if (self.api.hipEventSynchronize(ev) != hipSuccess) return error.HipError;
                    }
                }
            }
        }
        if (signal) |sig| {
            if (sig.hip_event) |ev| {
                if (self.api.hipSetDevice(self.devs[q.dev_idx]) != hipSuccess) return error.HipError;
                if (self.api.hipEventRecord(ev, st) != hipSuccess) return error.HipError;
            }
        }
    }

    fn waitSignal(ctx: *anyopaque, q: hal.QueueHandle, sig: *hal.Signal, _: u64) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.streams.items.len) return error.HipError;
        if (sig.hip_event) |ev| {
            if (self.api.hipEventSynchronize(ev) != hipSuccess) return error.HipError;
        } else {
            if (self.api.hipStreamSynchronize(self.streams.items[q.idx]) != hipSuccess) return error.HipError;
        }
    }

    fn pollSignal(ctx: *anyopaque, sig: *const hal.Signal) bool {
        const self = fromCtx(ctx);
        if (sig.hip_event) |ev| {
            if (self.api.hipEventQuery) |eq| return eq(ev) == hipSuccess;
        }
        return true;
    }

    fn submitCopyAsync(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        dst_va: u64,
        src_va: u64,
        nbytes: usize,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.streams.items.len) return error.HipError;
        if (self.api.hipSetDevice(self.devs[q.dev_idx]) != hipSuccess) return error.HipError;
        const st = self.streams.items[q.idx];
        if (nbytes > 0) {
            const dst: ?*anyopaque = @ptrFromInt(dst_va);
            const src: ?*const anyopaque = @ptrFromInt(src_va);
            if (self.api.hipMemcpyAsync) |mc_async| {
                if (mc_async(dst, src, nbytes, hipMemcpyDefault, st) != hipSuccess) return error.HipError;
            } else {
                if (self.api.hipMemcpy(dst, src.?, nbytes, hipMemcpyDefault) != hipSuccess) return error.HipError;
            }
        }
        if (signal) |sig| {
            if (sig.hip_event) |ev| {
                if (self.api.hipEventRecord(ev, st) != hipSuccess) return error.HipError;
            }
        }
    }

    fn submitCopyBatchAsync(
        ctx: *anyopaque,
        q: hal.QueueHandle,
        descs_va: u64,
        count_va: u64,
        max_descs: u32,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.streams.items.len or q.dev_idx >= self.num_devs) return error.HipError;
        if (self.api.hipSetDevice(self.devs[q.dev_idx]) != hipSuccess) return error.HipError;
        const st = self.streams.items[q.idx];
        if (max_descs == 0 or descs_va == 0) {
            if (signal) |sig| {
                if (sig.hip_event) |ev| {
                    if (self.api.hipEventRecord(ev, st) != hipSuccess) return error.HipError;
                }
            }
            return;
        }
        const blit_bytes = if (self.gfx_targets[q.dev_idx] >= 110000)
            BLIT_COPY_RDNA3_HSACO
        else
            BLIT_COPY_RDNA2_HSACO;
        if (blit_bytes.len > 0) {
            const k = self.blit_batch_kernels[q.dev_idx] orelse blk: {
                const mod = try loadHsaco(ctx, q.dev_idx, blit_bytes);
                const kern = try getKernel(ctx, mod, "hix2_blit_batch");
                self.blit_batch_kernels[q.dev_idx] = kern;
                break :blk kern;
            };
            const args = BlitBatchArgs{
                .descs_va = descs_va,
                .count_va = count_va,
                .max_descs = max_descs,
                .pad = 0,
            };
            const blocks: u32 = @min(max_descs, 256);
            try submitKernel(ctx, q, k, .{ blocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), signal);
            return;
        }

        var count: u32 = max_descs;
        if (count_va != 0) {
            var dev_cnt: u32 = 0;
            if (self.api.hipMemcpyDtoH(&dev_cnt, @ptrFromInt(count_va), @sizeOf(u32), hipMemcpyDefault) != hipSuccess) {
                return error.HipError;
            }
            if (dev_cnt < count) count = dev_cnt;
        }
        for (0..count) |i| {
            var d: BlitDesc = undefined;
            const d_ptr: ?*anyopaque = @ptrFromInt(descs_va + @as(u64, i) * @sizeOf(BlitDesc));
            if (self.api.hipMemcpyDtoH(&d, d_ptr, @sizeOf(BlitDesc), hipMemcpyDefault) != hipSuccess) {
                return error.HipError;
            }
            if (d.nbytes > 0) {
                const dst: ?*anyopaque = @ptrFromInt(d.dst_va);
                const src: ?*const anyopaque = @ptrFromInt(d.src_va);
                if (self.api.hipMemcpyAsync) |mc_async| {
                    if (mc_async(dst, src, @intCast(d.nbytes), hipMemcpyDefault, st) != hipSuccess) return error.HipError;
                } else {
                    if (self.api.hipMemcpy(dst, src.?, @intCast(d.nbytes), hipMemcpyDefault) != hipSuccess) return error.HipError;
                }
            }
        }
        if (signal) |sig| {
            if (sig.hip_event) |ev| {
                if (self.api.hipEventRecord(ev, st) != hipSuccess) return error.HipError;
            }
        }
    }

    fn copyH2D(ctx: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        const self = fromCtx(ctx);
        if (offset + src.len > buf.size) return error.OutOfMemory;
        if (self.api.hipSetDevice(self.devs[buf.dev_idx]) != hipSuccess) return error.HipError;
        const dst: ?*anyopaque = @ptrFromInt(buf.va + offset);
        if (self.api.hipMemcpy(dst, src.ptr, src.len, hipMemcpyHostToDevice) != hipSuccess) {
            return error.HipError;
        }
    }

    fn copyD2H(ctx: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
        const self = fromCtx(ctx);
        if (offset + dst.len > buf.size) return error.OutOfMemory;
        if (self.api.hipSetDevice(self.devs[buf.dev_idx]) != hipSuccess) return error.HipError;
        const src: ?*anyopaque = @ptrFromInt(buf.va + offset);
        if (self.api.hipMemcpyDtoH(dst.ptr, src, dst.len, hipMemcpyDeviceToHost) != hipSuccess) {
            return error.HipError;
        }
    }

    fn allocSignal(ctx: *anyopaque, dev: u32) hal.Error!hal.Signal {
        const self = fromCtx(ctx);
        if (dev >= self.num_devs) return error.InvalidGpu;
        if (self.api.hipSetDevice(self.devs[dev]) != hipSuccess) return error.HipError;
        var ev: HipEvent = null;
        if (self.api.hipEventCreate(&ev) != hipSuccess) return error.HipError;
        return .{ .handle_va = 0, .host_ptr = null, .hip_event = ev };
    }

    fn freeSignal(ctx: *anyopaque, _: u32, sig: hal.Signal) void {
        const self = fromCtx(ctx);
        if (sig.hip_event) |ev| {
            _ = self.api.hipEventDestroy(ev);
        }
    }
};

test "simdsFromHipAttrs handles WGP and CU modes" {
    try std.testing.expectEqual(@as(u32, 144), simdsFromHipAttrs(36, 2048));
    try std.testing.expectEqual(@as(u32, 192), simdsFromHipAttrs(48, 2048));
    try std.testing.expectEqual(@as(u32, 144), simdsFromHipAttrs(72, 1024));
    try std.testing.expectEqual(@as(u32, 192), simdsFromHipAttrs(96, 1024));
    try std.testing.expectEqual(@as(u32, 144), simdsFromHipAttrs(0, 2048));
}
