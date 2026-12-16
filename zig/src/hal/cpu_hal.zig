//! CPU SIMD HAL backend (`hal.DeviceHAL`) backed by `cpu_isa.KernelVTable` and `cpu_pool.ThreadPool`.
//! Executes HIX2 compute kernels directly on host memory with zero GPU/ROCm dependencies.
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("hal.zig");
const cpu_isa = @import("../cpu/isa.zig");
const cpu_pool = @import("../cpu/pool.zig");

pub const CPU_GFX_TARGET: u32 = 0xFFFF_FFFF;

comptime {
    if (@sizeOf(abi.Hix2PingArgs) != 16) @compileError("Hix2PingArgs size mismatch");
    if (@sizeOf(abi.Hix2Fwht128Args) != 32) @compileError("Hix2Fwht128Args size mismatch");
    if (@sizeOf(abi.Hix2FwhtScaleArgs) != 48) @compileError("Hix2FwhtScaleArgs size mismatch");
    if (@sizeOf(abi.Hix2GemvArgs) != 112) @compileError("Hix2GemvArgs size mismatch");
    if (@sizeOf(abi.Hix2BlitCopyArgs) != 24) @compileError("Hix2BlitCopyArgs size mismatch");
    if (@offsetOf(abi.Hix2BlitCopyArgs, "dst_va") != 0 or
        @offsetOf(abi.Hix2BlitCopyArgs, "src_va") != 8 or
        @offsetOf(abi.Hix2BlitCopyArgs, "nbytes") != 16) @compileError("Hix2BlitCopyArgs layout mismatch");
    if (@sizeOf(abi.Hix2BlitDesc) != 32) @compileError("Hix2BlitDesc size mismatch");
    if (@sizeOf(abi.Hix2BlitBatchArgs) != 24) @compileError("Hix2BlitBatchArgs size mismatch");
    if (@sizeOf(abi.Hix2DenseGemmSeg) != 48) @compileError("Hix2DenseGemmSeg size mismatch");
    if (@sizeOf(abi.Hix2DenseGemmArgs) != 304) @compileError("Hix2DenseGemmArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedDenseMultiArgs) != 400) @compileError("Hix2BatchedDenseMultiArgs size mismatch");
    if (@sizeOf(abi.Hix2Lfm3SeqDesc) != 592) @compileError("Hix2Lfm3SeqDesc size mismatch");
    if (@sizeOf(abi.Hix2Lfm3AAttnArgs) != 64) @compileError("Hix2Lfm3AAttnArgs size mismatch");
}

// ---------------------------------------------------------------------------
// Kernel registry
// ---------------------------------------------------------------------------

pub const CpuKernelId = enum(u64) {
    // --smoke
    doorbell_ping,
    fwht128_f16,
    fwht128_scale_f16,
    hi2_gemv_f16,
    // blit_copy
    blit_copy,
    blit_batch,
    // common_ops
    rms_norm_f32_to_f16,
    dense_gemv_f16,
    batched_dense_multi,
    moe_weighted_accum_f32,
    moe_weighted_sum_f32,
    copy_f32,
    copy_bytes_u32,
    batch_copy_u32,
    softcap_argmax_f32,
    softcap_argmax_val_f32,
    batched_softcap_argmax,
    softcap_argmax_part_f32,
    softcap_argmax_final_f32,
    sample_logits_f32,
    // dense_gemm
    dense_gemm_128x128,
    dense_gemm_64x128,
    // lfm3_block
    lfm3_embed_gather_f16,
    lfm3_rmsnorm_f16,
    lfm3_post_add_rmsnorm_f16,
    lfm3_add_f16,
    lfm3_layernorm_f16,
    lfm3_bias_act_f16,
    lfm3_swiglu_f16,
    lfm3_short_conv_f16,
    lfm3_qk_prep_f16,
    lfm3_attn_split_f16,
    lfm3_attn_combine_f16,
    lfm3_attn_tiled_f16,
    // lfm3_vision
    lfm3_vconv_f16,
    lfm3_vqk_prep_f16,
    lfm3_vattn_f16,
    lfm3_nv12_to_rgb,
    lfm3_resize_h,
    lfm3_resize_v_patchify,
    // lfm3_audio
    lfm3_mel_f16,
    lfm3_ds_in_f16,
    lfm3_ds_dw_f16,
    lfm3_ds_flatten_f16,
    lfm3_aqk_prep_f16,
    lfm3_aattn_f16,
    lfm3_depth_z_f16,
    lfm3_codebook_sum_f16,
    lfm3_repeat_rows_f16,
    // qwen4_vision
    qwen4_vit_gemm_f16,
    qwen4_vit_pos_add_f16,
    qwen4_vit_qkv_rope_f16,
    qwen4_vit_attn_f16,
    qwen4_embed_inject_f16,
};

const kernel_map = std.StaticStringMap(CpuKernelId).initComptime(.{
    .{ "hix2_doorbell_ping", .doorbell_ping },
    .{ "hix2_fwht128_f16", .fwht128_f16 },
    .{ "hix2_fwht128_scale_f16", .fwht128_scale_f16 },
    .{ "hix2_hi2_gemv_f16", .hi2_gemv_f16 },
    .{ "hix2_blit_copy", .blit_copy },
    .{ "hix2_blit_batch", .blit_batch },
    .{ "hix2_rms_norm_f32_to_f16", .rms_norm_f32_to_f16 },
    .{ "hix2_dense_gemv_f16", .dense_gemv_f16 },
    .{ "hix2_gemv_f16_multi", .batched_dense_multi },
    .{ "hix2_batched_dense_multi", .batched_dense_multi },
    .{ "hix2_moe_weighted_accum_f32", .moe_weighted_accum_f32 },
    .{ "hix2_moe_weighted_sum_f32", .moe_weighted_sum_f32 },
    .{ "hix2_copy_f32", .copy_f32 },
    .{ "hix2_copy_bytes_u32", .copy_bytes_u32 },
    .{ "hix2_batch_copy_u32", .batch_copy_u32 },
    .{ "hix2_softcap_argmax_f32", .softcap_argmax_f32 },
    .{ "hix2_softcap_argmax_val_f32", .softcap_argmax_val_f32 },
    .{ "hix2_batched_softcap_argmax", .batched_softcap_argmax },
    .{ "hix2_softcap_argmax_part_f32", .softcap_argmax_part_f32 },
    .{ "hix2_softcap_argmax_final_f32", .softcap_argmax_final_f32 },
    .{ "hix2_sample_logits_f32", .sample_logits_f32 },
    .{ "hix2_dense_gemm_128x128", .dense_gemm_128x128 },
    .{ "hix2_dense_gemm_64x128", .dense_gemm_64x128 },
    .{ "hix2_lfm3_embed_gather_f16", .lfm3_embed_gather_f16 },
    .{ "hix2_lfm3_rmsnorm_f16", .lfm3_rmsnorm_f16 },
    .{ "hix2_lfm3_post_add_rmsnorm_f16", .lfm3_post_add_rmsnorm_f16 },
    .{ "hix2_lfm3_add_f16", .lfm3_add_f16 },
    .{ "hix2_lfm3_layernorm_f16", .lfm3_layernorm_f16 },
    .{ "hix2_lfm3_bias_act_f16", .lfm3_bias_act_f16 },
    .{ "hix2_lfm3_swiglu_f16", .lfm3_swiglu_f16 },
    .{ "hix2_lfm3_short_conv_f16", .lfm3_short_conv_f16 },
    .{ "hix2_lfm3_qk_prep_f16", .lfm3_qk_prep_f16 },
    .{ "hix2_lfm3_attn_split_f16", .lfm3_attn_split_f16 },
    .{ "hix2_lfm3_attn_combine_f16", .lfm3_attn_combine_f16 },
    .{ "hix2_lfm3_attn_tiled_f16", .lfm3_attn_tiled_f16 },
    .{ "hix2_lfm3_vconv_f16", .lfm3_vconv_f16 },
    .{ "hix2_lfm3_vqk_prep_f16", .lfm3_vqk_prep_f16 },
    .{ "hix2_lfm3_vattn_f16", .lfm3_vattn_f16 },
    .{ "hix2_lfm3_nv12_to_rgb", .lfm3_nv12_to_rgb },
    .{ "hix2_lfm3_resize_h", .lfm3_resize_h },
    .{ "hix2_lfm3_resize_v_patchify", .lfm3_resize_v_patchify },
    .{ "hix2_lfm3_mel_f16", .lfm3_mel_f16 },
    .{ "hix2_lfm3_ds_in_f16", .lfm3_ds_in_f16 },
    .{ "hix2_lfm3_ds_dw_f16", .lfm3_ds_dw_f16 },
    .{ "hix2_lfm3_ds_flatten_f16", .lfm3_ds_flatten_f16 },
    .{ "hix2_lfm3_aqk_prep_f16", .lfm3_aqk_prep_f16 },
    .{ "hix2_lfm3_aattn_f16", .lfm3_aattn_f16 },
    .{ "hix2_lfm3_depth_z_f16", .lfm3_depth_z_f16 },
    .{ "hix2_lfm3_codebook_sum_f16", .lfm3_codebook_sum_f16 },
    .{ "hix2_lfm3_repeat_rows_f16", .lfm3_repeat_rows_f16 },
    // qwen4_vision
    .{ "hix2_qwen4_vit_gemm_f16", .qwen4_vit_gemm_f16 },
    .{ "hix2_qwen4_vit_pos_add_f16", .qwen4_vit_pos_add_f16 },
    .{ "hix2_qwen4_vit_qkv_rope_f16", .qwen4_vit_qkv_rope_f16 },
    .{ "hix2_qwen4_vit_attn_f16", .qwen4_vit_attn_f16 },
    .{ "hix2_qwen4_embed_inject_f16", .qwen4_embed_inject_f16 },
});

// ---------------------------------------------------------------------------
// Small numeric & pointer helpers
// ---------------------------------------------------------------------------

const SpinLock = struct {
    locked: std.atomic.Value(u32) = .init(0),

    fn lock(self: *SpinLock) void {
        while (self.locked.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *SpinLock) void {
        self.locked.store(0, .release);
    }
};

const f16ToF32 = util.common.f16BitsToF32;
const f32ToF16Bits = util.common.f32ToF16Bits;
const roundF16 = util.common.roundF16F32;

inline fn sigmoidF16(x: f32) f32 {
    return roundF16(1.0 / (1.0 + @exp(-x)));
}

fn erfF32(x: f32) f32 {
    const ax: f64 = @abs(@as(f64, x));
    if (ax >= 6.0) return if (x >= 0.0) 1.0 else -1.0;
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const res = 1.0 - poly * @exp(-ax * ax);
    return @floatCast(if (x >= 0.0) res else -res);
}

inline fn ptrFromVa(comptime Ptr: type, va: u64) Ptr {
    return @ptrFromInt(va);
}

inline fn optPtrFromVa(comptime Ptr: type, va: u64) ?Ptr {
    return if (va == 0) null else @ptrFromInt(va);
}

fn readArgs(comptime T: type, bytes: []const u8) hal.Error!T {
    if (bytes.len < @sizeOf(T)) return error.Unsupported;
    var out: T = undefined;
    @memcpy(std.mem.asBytes(&out), bytes[0..@sizeOf(T)]);
    return out;
}

fn readArgsMin(comptime T: type, min_bytes: usize, bytes: []const u8) hal.Error!T {
    if (bytes.len < min_bytes) return error.Unsupported;
    var out: T = std.mem.zeroes(T);
    const n = @min(bytes.len, @sizeOf(T));
    @memcpy(std.mem.asBytes(&out)[0..n], bytes[0..n]);
    return out;
}

inline fn pwSbit(seed: u32, idx: u32) u32 {
    return ((seed ^ idx) *% abi.HIX2_HASH_MUL) & 0x8000_0000;
}

inline fn xorSign(v: f32, sbit: u32) f32 {
    const bits: u32 = @bitCast(v);
    return @bitCast(bits ^ sbit);
}

fn resolvePoolThreads(pool: *const cpu_pool.ThreadPool, requested: usize) u32 {
    if (@hasDecl(cpu_pool.ThreadPool, "threadCount")) return @intCast(pool.threadCount());
    if (@hasField(cpu_pool.ThreadPool, "active_threads")) return @intCast(pool.active_threads);
    if (@hasField(cpu_pool.ThreadPool, "num_threads")) return @intCast(pool.num_threads);
    return if (requested > 0) @intCast(requested) else @intCast(@max(1, std.Thread.getCpuCount() catch 1));
}

// ---------------------------------------------------------------------------
// CpuHal
// ---------------------------------------------------------------------------

pub const CpuHal = struct {
    allocator: std.mem.Allocator,
    isa: cpu_isa.CpuIsa,
    vt: *const cpu_isa.KernelVTable,
    pool: *cpu_pool.ThreadPool,
    active_threads: u32,
    alloc_mu: SpinLock = .{},
    allocs: std.AutoHashMapUnmanaged(u64, []align(64) u8) = .empty,
    queues: std.ArrayListUnmanaged(QueueSlot) = .empty,
    num_devs: u32 = 0,

    const QueueSlot = struct {
        alive: bool = true,
        capture_graph: ?*hal.AqlGraph = null,
    };

    /// Create a CPU SIMD HAL instance with the requested ISA and worker thread count (`0` = auto).
    pub fn create(
        allocator: std.mem.Allocator,
        requested_isa: ?cpu_isa.CpuIsa,
        num_threads: usize,
    ) hal.Error!*CpuHal {
        const isa = cpu_isa.resolveIsa(requested_isa) catch return error.Unsupported;
        const vt = cpu_isa.vtableFor(isa);
        const pool = cpu_pool.ThreadPool.init(allocator, num_threads) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.OpenFailed,
        };
        errdefer pool.deinit();

        const self = allocator.create(CpuHal) catch return error.OutOfMemory;
        self.* = .{
            .allocator = allocator,
            .isa = isa,
            .vt = vt,
            .pool = pool,
            .active_threads = resolvePoolThreads(pool, num_threads),
        };
        return self;
    }

    pub fn halHandle(self: *CpuHal) hal.DeviceHAL {
        return .{ .ctx = self, .vtable = &vtable };
    }

    const vtable: hal.DeviceHAL.VTable = blk: {
        var vt: hal.DeviceHAL.VTable = undefined;
        vt.initDevices = initDevices;
        vt.deinit = deinit;
        vt.allocMem = allocMem;
        vt.importDmabuf = importDmabuf;
        vt.freeMem = freeMem;
        vt.enablePeerAccess = enablePeerAccess;
        vt.loadHsaco = loadHsaco;
        vt.getKernel = getKernel;
        vt.createQueue = createQueue;
        vt.destroyQueue = destroyQueue;
        vt.submitKernel = submitKernel;
        vt.submitKernelEx = submitKernelEx;
        vt.flushQueue = flushQueue;
        vt.submitBarrier = submitBarrier;
        vt.waitSignal = waitSignal;
        vt.pollSignal = pollSignal;
        vt.submitCopyAsync = submitCopyAsync;
        vt.submitCopyBatchAsync = submitCopyBatchAsync;
        vt.copyH2D = copyH2D;
        vt.copyD2H = copyD2H;
        vt.allocSignal = allocSignal;
        vt.freeSignal = freeSignal;
        vt.simdCount = simdCount;
        if (@hasField(hal.DeviceHAL.VTable, "gfxTarget")) {
            vt.gfxTarget = gfxTarget;
        }
        vt.gpuInfo = null;
        vt.beginGraphCapture = beginGraphCapture;
        vt.endGraphCapture = endGraphCapture;
        vt.replayGraph = replayGraph;
        break :blk vt;
    };

    inline fn fromCtx(ctx: *anyopaque) *CpuHal {
        return @ptrCast(@alignCast(ctx));
    }

    fn initDevices(ctx: *anyopaque, gpu_indices: []const u32) hal.Error!hal.TopologyInfo {
        const self = fromCtx(ctx);
        if (gpu_indices.len == 0 or gpu_indices.len > 8) return error.InvalidGpu;
        self.num_devs = 1;
        var gpus: [8]hal.GpuInfo = @splat(.{
            .dev_idx = 0,
            .gpu_id = 0,
            .drm_render_minor = 0,
            .simd_count = self.active_threads,
            .gfx_target = CPU_GFX_TARGET,
            .location_id = 0,
            .vram_bytes = 0,
        });
        gpus[0] = .{
            .dev_idx = 0,
            .gpu_id = 0,
            .drm_render_minor = 0,
            .simd_count = self.active_threads,
            .gfx_target = CPU_GFX_TARGET,
            .location_id = 0,
            .vram_bytes = 0,
        };
        return .{
            .backend = if (@hasField(hal.BackendKind, "cpu")) .cpu else .hip_thin,
            .num_gpus = 1,
            .gpus = gpus,
        };
    }

    fn deinit(ctx: *anyopaque) void {
        const self = fromCtx(ctx);
        self.alloc_mu.lock();
        var it = self.allocs.valueIterator();
        while (it.next()) |slice_ptr| {
            self.allocator.free(slice_ptr.*);
        }
        self.allocs.deinit(self.allocator);
        self.alloc_mu.unlock();
        self.queues.deinit(self.allocator);
        self.pool.deinit();
        self.allocator.destroy(self);
    }

    fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
        const self = fromCtx(ctx);
        if (dev != 0) return error.InvalidGpu;
        const sz = @max(bytes, 64);
        const slice = self.allocator.alignedAlloc(u8, .fromByteUnits(64), sz) catch return error.OutOfMemory;
        if (sz <= 4096) @memset(slice, 0);
        const va: u64 = @intFromPtr(slice.ptr);

        self.alloc_mu.lock();
        defer self.alloc_mu.unlock();
        self.allocs.put(self.allocator, va, slice) catch {
            self.allocator.free(slice);
            return error.OutOfMemory;
        };
        return .{
            .va = va,
            .size = sz,
            .handle = va,
            .host_ptr = slice.ptr,
            .kind = kind,
            .dev_idx = dev,
        };
    }

    fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
        return error.Unsupported;
    }

    fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
        const self = fromCtx(ctx);
        if (buf.va == 0) return;
        self.alloc_mu.lock();
        const removed = self.allocs.fetchRemove(buf.va);
        self.alloc_mu.unlock();
        if (removed) |kv| {
            self.allocator.free(kv.value);
        }
    }

    fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, buf: hal.GpuBuf) hal.Error!u64 {
        return buf.va;
    }

    fn loadHsaco(_: *anyopaque, dev: u32, _: []const u8) hal.Error!hal.ModuleHandle {
        if (dev != 0) return error.InvalidGpu;
        return .{ .dev_idx = dev, .idx = 0 };
    }

    fn getKernel(_: *anyopaque, mod: hal.ModuleHandle, symbol: [:0]const u8) hal.Error!hal.KernelDesc {
        const id = kernel_map.get(symbol) orelse return error.KernelNotFound;
        return .{
            .module_idx = mod.idx,
            .symbol_ptr = @backingInt(id),
            .kernarg_size = 0,
            .group_segment_size = 0,
            .private_segment_size = 0,
            .hidden_offset = null,
        };
    }

    fn createQueue(ctx: *anyopaque, dev: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
        const self = fromCtx(ctx);
        if (dev != 0) return error.InvalidGpu;
        const idx = self.queues.items.len;
        self.queues.append(self.allocator, .{}) catch return error.OutOfMemory;
        return .{ .dev_idx = dev, .idx = idx };
    }

    fn destroyQueue(ctx: *anyopaque, q: hal.QueueHandle) void {
        const self = fromCtx(ctx);
        if (q.idx < self.queues.items.len) {
            self.queues.items[q.idx].alive = false;
            self.queues.items[q.idx].capture_graph = null;
        }
    }

    fn completeSignal(signal: ?*hal.Signal) void {
        if (signal) |sig| {
            if (sig.host_ptr) |hp| {
                const p: *i64 = @ptrCast(@volatileCast(hp));
                @atomicStore(i64, p, 0, .release);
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
        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].alive) return error.InvalidGpu;
        if (self.queues.items[q.idx].capture_graph) |g| {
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
        const kid: CpuKernelId = std.enums.fromInt(CpuKernelId, k.symbol_ptr) orelse return error.KernelNotFound;
        try self.dispatchKernel(kid, grid, kernarg_bytes);
        completeSignal(signal);
    }

    fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}

    fn submitBarrier(ctx: *anyopaque, q: hal.QueueHandle, deps: []const hal.Signal, signal: ?*hal.Signal) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].alive) return error.InvalidGpu;
        if (self.queues.items[q.idx].capture_graph) |g| {
            var deps_arr: [5]hal.Signal = undefined;
            const dc = @min(deps.len, 5);
            for (0..dc) |i| deps_arr[i] = deps[i];
            g.fallback_ops.append(g.allocator, .{ .barrier = .{
                .dep_count = @intCast(dc),
                .deps = deps_arr,
            } }) catch return error.OutOfMemory;
            return;
        }
        completeSignal(signal);
    }

    fn waitSignal(_: *anyopaque, _: hal.QueueHandle, sig: *hal.Signal, _: u64) hal.Error!void {
        completeSignal(sig);
    }

    fn pollSignal(_: *anyopaque, sig: *const hal.Signal) bool {
        if (sig.host_ptr) |hp| {
            const p: *const i64 = @ptrCast(@volatileCast(hp));
            return @atomicLoad(i64, p, .acquire) == 0;
        }
        return true;
    }

    fn submitCopyAsync(
        _: *anyopaque,
        _: hal.QueueHandle,
        dst_va: u64,
        src_va: u64,
        nbytes: usize,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        if (nbytes > 0) {
            const dst = ptrFromVa([*]u8, dst_va)[0..nbytes];
            const src = ptrFromVa([*]const u8, src_va)[0..nbytes];
            std.mem.copyForwards(u8, dst, src);
        }
        completeSignal(signal);
    }

    fn submitCopyBatchAsync(
        _: *anyopaque,
        _: hal.QueueHandle,
        descs_va: u64,
        count_va: u64,
        max_descs: u32,
        signal: ?*hal.Signal,
    ) hal.Error!void {
        var count: u32 = max_descs;
        if (count_va != 0) {
            const dev_cnt = ptrFromVa(*const u32, count_va).*;
            count = @min(count, dev_cnt);
        }
        if (count > 0 and descs_va != 0) {
            const descs = ptrFromVa([*]const abi.Hix2BlitDesc, descs_va)[0..count];
            for (descs) |d| {
                if (d.nbytes == 0) continue;
                const n: usize = @intCast(d.nbytes);
                const dst = ptrFromVa([*]u8, d.dst_va)[0..n];
                const src = ptrFromVa([*]const u8, d.src_va)[0..n];
                std.mem.copyForwards(u8, dst, src);
            }
        }
        completeSignal(signal);
    }

    fn copyH2D(_: *anyopaque, buf: hal.GpuBuf, offset: usize, src: []const u8) hal.Error!void {
        if (offset + src.len > buf.size) return error.OutOfMemory;
        if (src.len > 0) {
            const dst = ptrFromVa([*]u8, buf.va + offset)[0..src.len];
            std.mem.copyForwards(u8, dst, src);
        }
    }

    fn copyD2H(_: *anyopaque, dst: []u8, buf: hal.GpuBuf, offset: usize) hal.Error!void {
        if (offset + dst.len > buf.size) return error.OutOfMemory;
        if (dst.len > 0) {
            const src = ptrFromVa([*]const u8, buf.va + offset)[0..dst.len];
            std.mem.copyForwards(u8, dst, src);
        }
    }

    fn allocSignal(ctx: *anyopaque, dev: u32) hal.Error!hal.Signal {
        const self = fromCtx(ctx);
        if (dev != 0) return error.InvalidGpu;
        const words = self.allocator.alignedAlloc(i64, .fromByteUnits(64), 2) catch return error.OutOfMemory;
        words[0] = 0;
        words[1] = 0;
        return .{
            .handle_va = @intFromPtr(words.ptr),
            .host_ptr = @ptrCast(&words[1]),
        };
    }

    fn freeSignal(ctx: *anyopaque, _: u32, sig: hal.Signal) void {
        const self = fromCtx(ctx);
        if (sig.handle_va != 0) {
            const words: [*]align(64) i64 = @ptrFromInt(sig.handle_va);
            self.allocator.free(words[0..2]);
        }
    }

    fn simdCount(ctx: *anyopaque, dev: u32) u32 {
        const self = fromCtx(ctx);
        return if (dev == 0) self.active_threads else 0;
    }

    fn gfxTarget(_: *anyopaque, dev: u32) u32 {
        return if (dev == 0) CPU_GFX_TARGET else 0;
    }

    fn beginGraphCapture(ctx: *anyopaque, q: hal.QueueHandle, graph: *hal.AqlGraph) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.queues.items.len or !self.queues.items[q.idx].alive) return error.InvalidGpu;
        graph.reset();
        self.queues.items[q.idx].capture_graph = graph;
    }

    fn endGraphCapture(ctx: *anyopaque, q: hal.QueueHandle) hal.Error!void {
        const self = fromCtx(ctx);
        if (q.idx >= self.queues.items.len) return error.InvalidGpu;
        self.queues.items[q.idx].capture_graph = null;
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

    // -----------------------------------------------------------------------
    // Kernel dispatch
    // -----------------------------------------------------------------------

    fn dispatchKernel(self: *CpuHal, id: CpuKernelId, grid: [3]u32, ka: []const u8) hal.Error!void {
        switch (id) {
            .doorbell_ping => {
                const a = try readArgs(abi.Hix2PingArgs, ka);
                ptrFromVa(*volatile u64, a.out_va).* = a.val + 1;
            },
            .fwht128_f16 => {
                const a = try readArgs(abi.Hix2Fwht128Args, ka);
                self.opFwht128(a);
            },
            .fwht128_scale_f16 => {
                const a = try readArgs(abi.Hix2FwhtScaleArgs, ka);
                self.opFwht128Scale(a);
            },
            .hi2_gemv_f16 => {
                const a = try readArgs(abi.Hix2GemvArgs, ka);
                try self.opHi2Gemv(a);
            },
            .blit_copy => {
                const a = try readArgs(abi.Hix2BlitCopyArgs, ka);
                if (a.nbytes > 0) {
                    const n: usize = @intCast(a.nbytes);
                    std.mem.copyForwards(u8, ptrFromVa([*]u8, a.dst_va)[0..n], ptrFromVa([*]const u8, a.src_va)[0..n]);
                }
            },
            .blit_batch => {
                const a = try readArgs(abi.Hix2BlitBatchArgs, ka);
                try submitCopyBatchAsync(self, .{ .dev_idx = 0, .idx = 0 }, a.descs_va, a.count_va, a.max_descs, null);
            },
            .rms_norm_f32_to_f16 => {
                const a = try readArgs(abi.Hix2RmsNormArgs, ka);
                self.opRmsNormF32(a);
            },
            .dense_gemv_f16 => {
                const a = try readArgs(abi.Hix2DenseGemvArgs, ka);
                if (a.m_tokens > 0 and a.n_rows > 0) {
                    self.gemmRowRangeParallel(
                        ptrFromVa([*]const u16, a.x_va),
                        ptrFromVa([*]const u16, a.w_va),
                        optPtrFromVa([*]u16, a.out_f16_va),
                        optPtrFromVa([*]f32, a.out_f32_va),
                        a.m_tokens,
                        a.k_cols,
                        a.k_cols,
                        a.n_rows,
                        a.n_rows,
                    );
                }
            },
            .batched_dense_multi => {
                const a = try readArgs(abi.Hix2BatchedDenseMultiArgs, ka);
                self.opBatchedDenseMulti(a);
            },
            .dense_gemm_128x128, .dense_gemm_64x128 => {
                const a = try readArgs(abi.Hix2DenseGemmArgs, ka);
                self.opDenseGemm(a);
            },
            .moe_weighted_accum_f32, .moe_weighted_sum_f32 => {
                const a = try readArgsMin(abi.Hix2MoeAccumArgs, 36, ka);
                self.opMoeWeightedAccum(a);
            },
            .copy_f32 => {
                const a = try readArgsMin(abi.Hix2CopyF32Args, 20, ka);
                if (a.count > 0) {
                    const n: usize = @as(usize, a.count) * @sizeOf(f32);
                    std.mem.copyForwards(u8, ptrFromVa([*]u8, a.dst_va)[0..n], ptrFromVa([*]const u8, a.src_va)[0..n]);
                }
            },
            .copy_bytes_u32 => {
                const a = try readArgsMin(abi.Hix2CopyBytesU32Args, 20, ka);
                if (a.count_u32 > 0) {
                    const n: usize = @as(usize, a.count_u32) * @sizeOf(u32);
                    std.mem.copyForwards(u8, ptrFromVa([*]u8, a.dst_va)[0..n], ptrFromVa([*]const u8, a.src_va)[0..n]);
                }
            },
            .batch_copy_u32 => {
                const a = try readArgsMin(abi.Hix2BatchCopyArgs, 12, ka);
                if (a.num_descs > 0 and a.descs_va != 0) {
                    const descs = ptrFromVa([*]const abi.Hix2BatchCopyDesc, a.descs_va)[0..a.num_descs];
                    for (descs) |d| {
                        const n: usize = @as(usize, d.count_u32) * @sizeOf(u32);
                        if (n == 0) continue;
                        const dst = ptrFromVa([*]u8, d.dst_va)[0..n];
                        if (d.src_va == 0) {
                            @memset(dst, 0);
                        } else {
                            std.mem.copyForwards(u8, dst, ptrFromVa([*]const u8, d.src_va)[0..n]);
                        }
                    }
                }
            },
            .softcap_argmax_f32 => {
                const a = try readArgs(abi.Hix2SoftcapArgmaxArgs, ka);
                if (a.vocab_size > 0) {
                    const res = softcapArgmaxSlice(ptrFromVa([*]const f32, a.logits_va)[0..a.vocab_size], a.softcap);
                    ptrFromVa(*u32, a.out_tok_va).* = res.idx;
                }
            },
            .softcap_argmax_val_f32 => {
                const a = try readArgs(abi.Hix2SoftcapArgmaxValArgs, ka);
                if (a.vocab_size > 0) {
                    const res = softcapArgmaxSlice(ptrFromVa([*]const f32, a.logits_va)[0..a.vocab_size], a.softcap);
                    if (a.out_val_va != 0) ptrFromVa(*f32, a.out_val_va).* = res.val;
                    if (a.out_idx_va != 0) ptrFromVa(*u32, a.out_idx_va).* = res.idx;
                }
            },
            .batched_softcap_argmax => {
                const a = try readArgs(abi.Hix2BatchedSoftcapArgmaxArgs, ka);
                self.opBatchedSoftcapArgmax(a);
            },
            .softcap_argmax_part_f32 => {
                const a = try readArgs(abi.Hix2SoftcapArgmaxPartArgs, ka);
                self.opSoftcapArgmaxPart(a, grid[0]);
            },
            .softcap_argmax_final_f32 => {
                const a = try readArgs(abi.Hix2SoftcapArgmaxFinalArgs, ka);
                opSoftcapArgmaxFinal(a);
            },
            .sample_logits_f32 => {
                const a = try readArgs(abi.Hix2SampleLogitsArgs, ka);
                opSampleLogits(a);
            },
            .lfm3_embed_gather_f16 => {
                const a = try readArgs(abi.Hix2Lfm3EmbedArgs, ka);
                self.opLfm3EmbedGather(a);
            },
            .lfm3_rmsnorm_f16 => {
                const a = try readArgs(abi.Hix2Lfm3RmsNormArgs, ka);
                self.opLfm3RmsNorm(a, grid[0]);
            },
            .lfm3_post_add_rmsnorm_f16 => {
                const a = try readArgs(abi.Hix2Lfm3PostAddRmsNormArgs, ka);
                self.opLfm3PostAddRmsNorm(a, grid[0]);
            },
            .lfm3_add_f16 => {
                const a = try readArgs(abi.Hix2Lfm3AddArgs, ka);
                self.opLfm3Add(a);
            },
            .lfm3_layernorm_f16 => {
                const a = try readArgs(abi.Hix2Lfm3LayerNormArgs, ka);
                self.opLfm3LayerNorm(a, grid[0]);
            },
            .lfm3_bias_act_f16 => {
                const a = try readArgs(abi.Hix2Lfm3BiasActArgs, ka);
                self.opLfm3BiasAct(a);
            },
            .lfm3_swiglu_f16 => {
                const a = try readArgs(abi.Hix2Lfm3SwigluArgs, ka);
                self.opLfm3Swiglu(a);
            },
            .lfm3_short_conv_f16 => {
                const a = try readArgs(abi.Hix2Lfm3ShortConvArgs, ka);
                self.opLfm3ShortConv(a, grid[1]);
            },
            .lfm3_qk_prep_f16 => {
                const a = try readArgs(abi.Hix2Lfm3QkPrepArgs, ka);
                try self.opLfm3QkPrep(a, grid[0]);
            },
            .lfm3_attn_split_f16 => {
                const a = try readArgs(abi.Hix2Lfm3AttnArgs, ka);
                try self.opLfm3AttnSplit(a);
            },
            .lfm3_attn_combine_f16 => {
                const a = try readArgs(abi.Hix2Lfm3AttnArgs, ka);
                try self.opLfm3AttnCombine(a);
            },
            .lfm3_attn_tiled_f16 => {
                const a = try readArgs(abi.Hix2Lfm3AttnArgs, ka);
                try self.opLfm3AttnTiled(a);
            },
            .lfm3_vconv_f16 => {
                const a = try readArgs(abi.Hix2Lfm3VConvArgs, ka);
                try self.opLfm3VConv(a, grid[0]);
            },
            .lfm3_vqk_prep_f16 => {
                const a = try readArgs(abi.Hix2Lfm3VQkPrepArgs, ka);
                try self.opLfm3VQkPrep(a, grid[0]);
            },
            .lfm3_vattn_f16 => {
                const a = try readArgs(abi.Hix2Lfm3VAttnArgs, ka);
                try self.opLfm3VAttn(a, grid[2]);
            },
            .lfm3_nv12_to_rgb => {
                const a = try readArgs(abi.Hix2Lfm3Nv12ToRgbArgs, ka);
                self.opLfm3Nv12ToRgb(a);
            },
            .lfm3_resize_h => {
                const a = try readArgs(abi.Hix2Lfm3ResizeArgs, ka);
                try self.opLfm3ResizeH(a);
            },
            .lfm3_resize_v_patchify => {
                const a = try readArgs(abi.Hix2Lfm3ResizeArgs, ka);
                try self.opLfm3ResizeVPatchify(a);
            },
            .lfm3_mel_f16 => {
                const a = try readArgs(abi.Hix2Lfm3MelArgs, ka);
                try self.opLfm3Mel(a);
            },
            .lfm3_ds_in_f16 => {
                const a = try readArgs(abi.Hix2Lfm3DsInArgs, ka);
                self.opLfm3DsIn(a);
            },
            .lfm3_ds_dw_f16 => {
                const a = try readArgs(abi.Hix2Lfm3DsDwArgs, ka);
                self.opLfm3DsDw(a);
            },
            .lfm3_ds_flatten_f16 => {
                const a = try readArgs(abi.Hix2Lfm3DsFlattenArgs, ka);
                self.opLfm3DsFlatten(a);
            },
            .lfm3_aqk_prep_f16 => {
                const a = try readArgs(abi.Hix2Lfm3AQkPrepArgs, ka);
                try self.opLfm3AQkPrep(a);
            },
            .lfm3_aattn_f16 => {
                const a = try readArgs(abi.Hix2Lfm3AAttnArgs, ka);
                try self.opLfm3AAttn(a);
            },
            .lfm3_depth_z_f16 => {
                const a = try readArgs(abi.Hix2Lfm3DepthZArgs, ka);
                self.opLfm3DepthZ(a);
            },
            .lfm3_codebook_sum_f16 => {
                const a = try readArgs(abi.Hix2Lfm3CodebookSumArgs, ka);
                try self.opLfm3CodebookSum(a);
            },
            .lfm3_repeat_rows_f16 => {
                const a = try readArgs(abi.Hix2Lfm3RepeatRowsArgs, ka);
                self.opLfm3RepeatRows(a);
            },
            .qwen4_vit_gemm_f16 => {
                const a = try readArgs(abi.Hix2Qwen4VitGemmArgs, ka);
                try self.opQwen4VitGemm(a);
            },
            .qwen4_vit_pos_add_f16 => {
                const a = try readArgs(abi.Hix2Qwen4VitPosAddArgs, ka);
                self.opQwen4VitPosAdd(a);
            },
            .qwen4_vit_qkv_rope_f16 => {
                const a = try readArgs(abi.Hix2Qwen4VitQkvRopeArgs, ka);
                try self.opQwen4VitQkvRope(a);
            },
            .qwen4_vit_attn_f16 => {
                const a = try readArgs(abi.Hix2Qwen4VitAttnArgs, ka);
                try self.opQwen4VitAttn(a);
            },
            .qwen4_embed_inject_f16 => {
                const a = try readArgs(abi.Hix2Qwen4EmbedInjectArgs, ka);
                self.opQwen4EmbedInject(a);
            },
        }
    }

    // -----------------------------------------------------------------------
    // FWHT + HI2 GEMV
    // -----------------------------------------------------------------------

    fn runFwht128Tile(self: *CpuHal, x_row: [*]const u16, inv_cs: ?[*]const u16, y_tile: [*]u16, act_offset: u32, act_end: u32, tile_col: u32, col_off: u32, seed: u32) void {
        var buf: [abi.HIX2_TILE]f32 align(64) = undefined;
        for (0..abi.HIX2_TILE) |j| {
            const c = tile_col + @as(u32, @intCast(j));
            if (c >= act_offset and c < act_end) {
                var fv = f16ToF32(x_row[c - act_offset]);
                if (inv_cs) |ics| fv *= f16ToF32(ics[c]);
                buf[j] = xorSign(fv, pwSbit(seed, col_off + c));
            } else {
                buf[j] = 0.0;
            }
        }
        self.vt.fwht128_f32(&buf, 1.0);
        for (0..abi.HIX2_TILE) |j| {
            y_tile[j] = f32ToF16Bits(buf[j]);
        }
    }

    fn opFwht128(self: *CpuHal, a: abi.Hix2Fwht128Args) void {
        if (a.num_tiles == 0) return;
        const x = ptrFromVa([*]const u16, a.x_va);
        const y = ptrFromVa([*]u16, a.y_va);
        const Ctx = struct {
            hal: *CpuHal,
            x: [*]const u16,
            y: [*]u16,
            col_off: u32,
            seed: u32,
        };
        const ctx = Ctx{ .hal = self, .x = x, .y = y, .col_off = a.col_off, .seed = a.seed };
        self.pool.parallelFor(a.num_tiles, 4, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |t| {
                    const base = t * abi.HIX2_TILE;
                    c.hal.runFwht128Tile(c.x + base, null, c.y + base, 0, abi.HIX2_TILE, 0, c.col_off + @as(u32, @intCast(base)), c.seed);
                }
            }
        }.work);
    }

    fn opFwht128Scale(self: *CpuHal, a: abi.Hix2FwhtScaleArgs) void {
        const tiles_per_tok = a.k_pad / abi.HIX2_TILE;
        const total = @as(usize, a.m_tokens) * tiles_per_tok;
        if (total == 0) return;
        const x = ptrFromVa([*]const u16, a.x_va);
        const ics = optPtrFromVa([*]const u16, a.inv_col_scale_va);
        const y = ptrFromVa([*]u16, a.y_va);
        const Ctx = struct {
            hal: *CpuHal,
            x: [*]const u16,
            ics: ?[*]const u16,
            y: [*]u16,
            a: abi.Hix2FwhtScaleArgs,
            tiles_per_tok: usize,
        };
        const ctx = Ctx{ .hal = self, .x = x, .ics = ics, .y = y, .a = a, .tiles_per_tok = tiles_per_tok };
        self.pool.parallelFor(total, 4, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const act_end = c.a.act_offset + c.a.k_local;
                for (start..end) |idx| {
                    const m = idx / c.tiles_per_tok;
                    const t = idx % c.tiles_per_tok;
                    const tile_col: u32 = @intCast(t * abi.HIX2_TILE);
                    c.hal.runFwht128Tile(
                        c.x + m * c.a.k_local,
                        c.ics,
                        c.y + m * c.a.k_pad + tile_col,
                        c.a.act_offset,
                        act_end,
                        tile_col,
                        c.a.col_off,
                        c.a.seed,
                    );
                }
            }
        }.work);
    }

    fn unpackCb3FromPack(cb3_pack: [4]u32) [8]u16 {
        var cb3: [8]u16 = undefined;
        for (0..4) |m| {
            const sh: u5 = @intCast(m * 8);
            const p_lo: u16 = @intCast((cb3_pack[0] >> sh) & 0xFF);
            const p_hi: u16 = @intCast((cb3_pack[1] >> sh) & 0xFF);
            const n_lo: u16 = @intCast((cb3_pack[2] >> sh) & 0xFF);
            const n_hi: u16 = @intCast((cb3_pack[3] >> sh) & 0xFF);
            cb3[4 + m] = p_lo | (p_hi << 8);
            cb3[3 - m] = n_lo | (n_hi << 8);
        }
        return cb3;
    }

    fn dequantHi2RowChunk(
        br: usize,
        k_off: usize,
        k_len: usize,
        c3: u32,
        c4: u32,
        c3_p: u32,
        c4_p: u32,
        c2_p: u32,
        w_i3: ?[*]const u32,
        w_i4: ?[*]const u32,
        w_i2: ?[*]const u32,
        cb2: [4]u16,
        cb3: [8]u16,
        cb4: [16]u16,
        w_out: []u16,
    ) void {
        if (br < c3) {
            const w3 = w_i3.?;
            const g0 = k_off / 32;
            const ng = k_len / 32;
            for (0..ng) |gi| {
                const g = g0 + gi;
                const w0 = w3[(g * 3 + 0) * c3_p + br];
                const w1 = w3[(g * 3 + 1) * c3_p + br];
                const s32 = w3[(g * 3 + 2) * c3_p + br];
                for (0..32) |i| {
                    const mag: u32 = if (i < 16) (w0 >> @intCast(2 * i)) & 3 else (w1 >> @intCast(2 * (i - 16))) & 3;
                    const sign = ((s32 >> @intCast(i)) & 1) != 0;
                    const code: usize = if (sign) (3 - mag) else (4 + mag);
                    w_out[gi * 32 + i] = cb3[code];
                }
            }
        } else if (br < c3 + c4) {
            const r = br - c3;
            const w4 = w_i4.?;
            const wi0 = k_off / 8;
            const nw = k_len / 8;
            for (0..nw) |wi| {
                const w = w4[(wi0 + wi) * c4_p + r];
                for (0..8) |j| {
                    w_out[wi * 8 + j] = cb4[@intCast((w >> @intCast(4 * j)) & 0xF)];
                }
            }
        } else {
            const r = br - c3 - c4;
            const w2 = w_i2.?;
            const wi0 = k_off / 16;
            const nw = k_len / 16;
            for (0..nw) |wi| {
                const w = w2[(wi0 + wi) * c2_p + r];
                for (0..16) |j| {
                    w_out[wi * 16 + j] = cb2[@intCast((w >> @intCast(2 * j)) & 3)];
                }
            }
        }
    }

    fn opHi2Gemv(self: *CpuHal, a: abi.Hix2GemvArgs) hal.Error!void {
        if (a.m_tokens == 0 or a.r_total == 0 or a.k_pad == 0) return;
        if ((a.k_pad % 32) != 0) return error.Unsupported;
        const cb3 = unpackCb3FromPack(a.cb3_pack);
        const cb2 = ptrFromVa(*const [4]u16, a.cb2_va).*;
        const cb4 = ptrFromVa(*const [16]u16, a.cb4_va).*;
        const x_rot = ptrFromVa([*]const u16, a.x_rot_va);
        const row_scale = ptrFromVa([*]const u16, a.row_scale_va);
        const row_id = ptrFromVa([*]const u16, a.row_id_va);
        const out = ptrFromVa([*]u16, a.out_va);
        const w_i3 = optPtrFromVa([*]const u32, a.w_i3_va);
        const w_i4 = optPtrFromVa([*]const u32, a.w_i4_va);
        const w_i2 = optPtrFromVa([*]const u32, a.w_i2_va);

        const c3_p = (a.c3 + 3) & ~@as(u32, 3);
        const c4_p = (a.c4 + 3) & ~@as(u32, 3);
        const c2_p = (a.c2 + 3) & ~@as(u32, 3);

        const Ctx = struct {
            hal: *CpuHal,
            a: abi.Hix2GemvArgs,
            cb2: [4]u16,
            cb3: [8]u16,
            cb4: [16]u16,
            x_rot: [*]const u16,
            row_scale: [*]const u16,
            row_id: [*]const u16,
            out: [*]u16,
            w_i3: ?[*]const u32,
            w_i4: ?[*]const u32,
            w_i2: ?[*]const u32,
            c3_p: u32,
            c4_p: u32,
            c2_p: u32,
        };
        const ctx = Ctx{
            .hal = self,
            .a = a,
            .cb2 = cb2,
            .cb3 = cb3,
            .cb4 = cb4,
            .x_rot = x_rot,
            .row_scale = row_scale,
            .row_id = row_id,
            .out = out,
            .w_i3 = w_i3,
            .w_i4 = w_i4,
            .w_i2 = w_i2,
            .c3_p = c3_p,
            .c4_p = c4_p,
            .c2_p = c2_p,
        };
        self.pool.parallelFor(a.r_total, 32, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const k_pad: usize = c.a.k_pad;
                var w_stack: [8192]u16 align(64) = undefined;
                for (start..end) |br| {
                    const sc = f16ToF32(c.row_scale[br]);
                    const dst_row: usize = c.row_id[br];
                    if (k_pad <= w_stack.len) {
                        dequantHi2RowChunk(br, 0, k_pad, c.a.c3, c.a.c4, c.c3_p, c.c4_p, c.c2_p, c.w_i3, c.w_i4, c.w_i2, c.cb2, c.cb3, c.cb4, w_stack[0..k_pad]);
                        for (0..c.a.m_tokens) |m| {
                            const acc = c.hal.vt.dot_f16_f32(&w_stack, c.x_rot + m * k_pad, k_pad);
                            c.out[m * c.a.r_total + dst_row] = f32ToF16Bits(acc * sc);
                        }
                    } else {
                        const CHUNK_K: usize = 2048;
                        for (0..c.a.m_tokens) |m| {
                            var acc: f32 = 0.0;
                            var k_off: usize = 0;
                            while (k_off < k_pad) : (k_off += CHUNK_K) {
                                const ck = @min(CHUNK_K, k_pad - k_off);
                                dequantHi2RowChunk(br, k_off, ck, c.a.c3, c.a.c4, c.c3_p, c.c4_p, c.c2_p, c.w_i3, c.w_i4, c.w_i2, c.cb2, c.cb3, c.cb4, w_stack[0..ck]);
                                acc += c.hal.vt.dot_f16_f32(&w_stack, c.x_rot + m * k_pad + k_off, ck);
                            }
                            c.out[m * c.a.r_total + dst_row] = f32ToF16Bits(acc * sc);
                        }
                    }
                }
            }
        }.work);
    }

    // -----------------------------------------------------------------------
    // Dense GEMM / GEMV & Common Ops
    // -----------------------------------------------------------------------

    fn gemmRowRangeParallel(
        self: *CpuHal,
        x: [*]const u16,
        w: [*]const u16,
        out_f16: ?[*]u16,
        out_f32: ?[*]f32,
        m: usize,
        k: usize,
        ldx: usize,
        ldo: usize,
        n_rows: usize,
    ) void {
        if (m == 0 or n_rows == 0) return;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            x: [*]const u16,
            w: [*]const u16,
            out_f16: ?[*]u16,
            out_f32: ?[*]f32,
            m: usize,
            k: usize,
            ldx: usize,
            ldo: usize,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .x = x,
            .w = w,
            .out_f16 = out_f16,
            .out_f32 = out_f32,
            .m = m,
            .k = k,
            .ldx = ldx,
            .ldo = ldo,
        };
        self.pool.parallelFor(n_rows, 32, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                c.vt.gemm_f16_row_range(c.x, c.w, c.out_f16, c.out_f32, c.m, c.k, c.ldx, c.ldo, start, end);
            }
        }.work);
    }

    fn opBatchedDenseMulti(self: *CpuHal, a: abi.Hix2BatchedDenseMultiArgs) void {
        if (a.m_batch == 0 or a.num_segs == 0 or a.k_cols == 0) return;
        const n_segs = @min(@as(usize, a.num_segs), abi.HIX2_BATCHED_DENSE_MAX_SEGS);
        var total_rows: usize = 0;
        for (a.segs[0..n_segs]) |seg| total_rows += seg.n_rows;
        if (total_rows == 0) return;

        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            segs: [abi.HIX2_BATCHED_DENSE_MAX_SEGS]abi.Hix2BatchedDenseSeg,
            n_segs: usize,
            m: usize,
            k: usize,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .segs = a.segs,
            .n_segs = n_segs,
            .m = a.m_batch,
            .k = a.k_cols,
        };
        self.pool.parallelFor(total_rows, 32, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                var off: usize = 0;
                for (c.segs[0..c.n_segs]) |seg| {
                    const seg_end = off + seg.n_rows;
                    if (end > off and start < seg_end) {
                        const local_start = start -| off;
                        const local_end = @min(end, seg_end) - off;
                        const out_f16 = if (seg.out_f32 == 0) ptrFromVa([*]u16, seg.out_va) else null;
                        const out_f32 = if (seg.out_f32 != 0) ptrFromVa([*]f32, seg.out_va) else null;
                        if (seg.w_scale_va == 0) {
                            c.vt.gemm_f16_row_range(
                                ptrFromVa([*]const u16, seg.x_va),
                                ptrFromVa([*]const u16, seg.w_va),
                                out_f16,
                                out_f32,
                                c.m,
                                c.k,
                                seg.ldx,
                                seg.ldo,
                                local_start,
                                local_end,
                            );
                        } else {
                            c.vt.w8a16_gemm_row_range(
                                ptrFromVa([*]const u16, seg.x_va),
                                ptrFromVa([*]const u8, seg.w_va),
                                ptrFromVa([*]const f32, seg.w_scale_va),
                                out_f16,
                                out_f32,
                                c.m,
                                c.k,
                                seg.ldx,
                                seg.ldo,
                                local_start,
                                local_end,
                            );
                        }
                    }
                    off = seg_end;
                }
            }
        }.work);
    }

    fn opDenseGemm(self: *CpuHal, a: abi.Hix2DenseGemmArgs) void {
        if (a.m_tokens == 0 or a.k_cols == 0 or a.n_seg == 0) return;
        const n_segs = @min(@as(usize, a.n_seg), abi.HIX2_PREFILL_MAX_GEMM_SEG);
        var total_rows: usize = 0;
        for (a.seg[0..n_segs]) |sg| total_rows += sg.n_rows;
        if (total_rows == 0) return;

        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            segs: [abi.HIX2_PREFILL_MAX_GEMM_SEG]abi.Hix2DenseGemmSeg,
            n_segs: usize,
            m: usize,
            k: usize,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .segs = a.seg,
            .n_segs = n_segs,
            .m = a.m_tokens,
            .k = a.k_cols,
        };
        self.pool.parallelFor(total_rows, 32, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                var off: usize = 0;
                for (c.segs[0..c.n_segs]) |sg| {
                    const seg_end = off + sg.n_rows;
                    if (end > off and start < seg_end) {
                        const local_start = start -| off;
                        const local_end = @min(end, seg_end) - off;
                        c.vt.gemm_f16_row_range(
                            ptrFromVa([*]const u16, sg.x_va),
                            ptrFromVa([*]const u16, sg.w_va),
                            if (sg.out_f32 == 0) ptrFromVa([*]u16, sg.out_va) else null,
                            if (sg.out_f32 != 0) ptrFromVa([*]f32, sg.out_va) else null,
                            c.m,
                            c.k,
                            sg.ldx,
                            sg.ldo,
                            local_start,
                            local_end,
                        );
                    }
                    off = seg_end;
                }
            }
        }.work);
    }

    fn opRmsNormF32(self: *CpuHal, a: abi.Hix2RmsNormArgs) void {
        if (a.m_tokens == 0 or a.hidden_size == 0) return;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            x0: [*]const f32,
            x1: ?[*]const f32,
            w: ?[*]const f32,
            out_f16: ?[*]u16,
            out_f32: ?[*]f32,
            hidden: usize,
            eps: f32,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .x0 = ptrFromVa([*]const f32, a.x0_va),
            .x1 = optPtrFromVa([*]const f32, a.x1_va),
            .w = optPtrFromVa([*]const f32, a.weight_va),
            .out_f16 = optPtrFromVa([*]u16, a.out_f16_va),
            .out_f32 = optPtrFromVa([*]f32, a.out_f32_va),
            .hidden = a.hidden_size,
            .eps = a.eps,
        };
        self.pool.parallelForStatic(a.m_tokens, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |t| {
                    const off = t * c.hidden;
                    var sq: f32 = 0.0;
                    if (c.x1) |x1| {
                        for (0..c.hidden) |h| {
                            const v = c.x0[off + h] + x1[off + h];
                            sq += v * v;
                        }
                    } else {
                        sq = c.vt.dot_f32_f32(c.x0 + off, c.x0 + off, c.hidden);
                    }
                    const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(c.hidden)) + c.eps);
                    for (0..c.hidden) |h| {
                        var v = c.x0[off + h];
                        if (c.x1) |x1| v += x1[off + h];
                        var y = v * inv;
                        if (c.w) |w| y *= w[h];
                        if (c.out_f32) |of32| of32[off + h] = y;
                        if (c.out_f16) |of16| of16[off + h] = f32ToF16Bits(y);
                    }
                }
            }
        }.work);
    }

    fn opMoeWeightedAccum(self: *CpuHal, a: abi.Hix2MoeAccumArgs) void {
        if (a.m_tokens == 0 or a.hidden_size == 0) return;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            expert_outs: [*]const u16,
            wts: [*]const f32,
            out_f32: [*]f32,
            hidden: usize,
            top_k: usize,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .expert_outs = ptrFromVa([*]const u16, a.expert_outs_va),
            .wts = ptrFromVa([*]const f32, a.topk_weights_va),
            .out_f32 = ptrFromVa([*]f32, a.out_f32_va),
            .hidden = a.hidden_size,
            .top_k = a.top_k,
        };
        self.pool.parallelForStatic(a.m_tokens, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |t| {
                    const out_row = c.out_f32 + t * c.hidden;
                    @memset(out_row[0..c.hidden], 0.0);
                    for (0..c.top_k) |k| {
                        const w = c.wts[t * c.top_k + k];
                        const src = c.expert_outs + (t * c.top_k + k) * c.hidden;
                        c.vt.axpy_f16_to_f32(out_row, src, w, c.hidden);
                    }
                }
            }
        }.work);
    }

    // -----------------------------------------------------------------------
    // Argmax & Sampling
    // -----------------------------------------------------------------------

    const ArgmaxRes = struct { val: f32, idx: u32 };

    fn softcapArgmaxSlice(logits: []const f32, softcap: f32) ArgmaxRes {
        const raw = util.sampling.argmaxRawLogits(logits);
        return .{ .val = util.sampling.applySoftcap(raw.val, softcap), .idx = raw.idx };
    }

    fn opBatchedSoftcapArgmax(self: *CpuHal, a: abi.Hix2BatchedSoftcapArgmaxArgs) void {
        if (a.m_batch == 0 or a.vocab_size == 0) return;
        const Ctx = struct {
            logits: [*]const f32,
            out_tok: [*]u32,
            vocab: usize,
            softcap: f32,
        };
        const ctx = Ctx{
            .logits = ptrFromVa([*]const f32, a.logits_va),
            .out_tok = ptrFromVa([*]u32, a.out_tok_va),
            .vocab = a.vocab_size,
            .softcap = a.softcap,
        };
        self.pool.parallelForStatic(a.m_batch, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |b| {
                    c.out_tok[b] = util.sampling.argmaxRawLogits(c.logits[b * c.vocab ..][0..c.vocab]).idx;
                }
            }
        }.work);
    }

    fn opSoftcapArgmaxPart(self: *CpuHal, a: abi.Hix2SoftcapArgmaxPartArgs, grid_x: u32) void {
        const parts = @max(grid_x, 1);
        if (a.vocab_size == 0) return;
        const logits = ptrFromVa([*]const f32, a.logits_va)[0..a.vocab_size];
        const part_val = ptrFromVa([*]f32, a.part_val_va);
        const part_idx = ptrFromVa([*]u32, a.part_idx_va);
        const Ctx = struct {
            logits: []const f32,
            part_val: [*]f32,
            part_idx: [*]u32,
            parts: usize,
            softcap: f32,
        };
        const ctx = Ctx{ .logits = logits, .part_val = part_val, .part_idx = part_idx, .parts = parts, .softcap = a.softcap };
        self.pool.parallelForStatic(parts, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const n = c.logits.len;
                for (start..end) |bid| {
                    const lo = (bid * n) / c.parts;
                    const hi = ((bid + 1) * n) / c.parts;
                    const raw = util.sampling.argmaxRawLogits(c.logits[lo..hi]);
                    c.part_val[bid] = util.sampling.applySoftcap(raw.val, c.softcap);
                    c.part_idx[bid] = @as(u32, @intCast(lo)) + raw.idx;
                }
            }
        }.work);
    }

    fn opSoftcapArgmaxFinal(a: abi.Hix2SoftcapArgmaxFinalArgs) void {
        const pv = ptrFromVa([*]const f32, a.part_val_va)[0..a.num_parts];
        const pi = ptrFromVa([*]const u32, a.part_idx_va)[0..a.num_parts];
        var bv: f32 = -1.0e30;
        var bi: u32 = 0xFFFF_FFFF;
        for (pv, pi) |v, idx| {
            if (v > bv or (v == bv and idx < bi)) {
                bv = v;
                bi = idx;
            }
        }
        ptrFromVa(*u32, a.out_tok_va).* = bi;
        if (a.out_val_va != 0) ptrFromVa(*f32, a.out_val_va).* = bv;
    }

    fn opSampleLogits(a: abi.Hix2SampleLogitsArgs) void {
        if (a.vocab_size == 0) return;
        const logits = ptrFromVa([*]const f32, a.logits_va)[0..a.vocab_size];
        const out_tok = ptrFromVa(*u32, a.out_tok_va);
        const u: f64 = std.math.clamp(a.rand_u01, @as(f32, 0.0), @as(f32, 0.99999994));
        out_tok.* = util.sampling.sampleFromLogits(logits, .{
            .temperature = a.temperature,
            .top_k = a.top_k,
            .top_p = a.top_p,
        }, a.softcap, u);
    }

    // -----------------------------------------------------------------------
    // Shared LFM3 Block Kernels
    // -----------------------------------------------------------------------

    fn opLfm3EmbedGather(self: *CpuHal, a: abi.Hix2Lfm3EmbedArgs) void {
        if (a.m_tokens == 0 or a.hidden == 0) return;
        const Ctx = struct {
            embed: [*]const u16,
            ids: [*]const u32,
            out: [*]u16,
            hidden: usize,
        };
        const ctx = Ctx{
            .embed = ptrFromVa([*]const u16, a.embed_va),
            .ids = ptrFromVa([*]const u32, a.ids_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .hidden = a.hidden,
        };
        self.pool.parallelForStatic(a.m_tokens, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |t| {
                    const src_row = @as(usize, c.ids[t]) * c.hidden;
                    @memcpy(c.out[t * c.hidden ..][0..c.hidden], c.embed[src_row..][0..c.hidden]);
                }
            }
        }.work);
    }

    fn opLfm3RmsNorm(self: *CpuHal, a: abi.Hix2Lfm3RmsNormArgs, rows: u32) void {
        if (rows == 0 or a.hidden == 0) return;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            x: [*]const u16,
            w: [*]const u16,
            resid: ?[*]const u16,
            out: [*]u16,
            hidden: usize,
            eps: f32,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .x = ptrFromVa([*]const u16, a.x_va),
            .w = ptrFromVa([*]const u16, a.w_va),
            .resid = optPtrFromVa([*]const u16, a.resid_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .hidden = a.hidden,
            .eps = a.eps,
        };
        self.pool.parallelForStatic(rows, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |t| {
                    const off = t * c.hidden;
                    const res_row: ?[*]const u16 = if (c.resid) |r| r + off else null;
                    c.vt.rmsnorm_f16_row(c.x + off, c.w, res_row, c.out + off, c.hidden, c.eps);
                }
            }
        }.work);
    }

    fn opLfm3PostAddRmsNorm(self: *CpuHal, a: abi.Hix2Lfm3PostAddRmsNormArgs, rows: u32) void {
        if (rows == 0 or a.hidden == 0) return;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            x: [*]const u16,
            wp: [*]const u16,
            resid: [*]u16,
            wn: [*]const u16,
            out_next: [*]u16,
            hidden: usize,
            eps: f32,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .x = ptrFromVa([*]const u16, a.x_va),
            .wp = ptrFromVa([*]const u16, a.w_post_va),
            .resid = ptrFromVa([*]u16, a.resid_va),
            .wn = ptrFromVa([*]const u16, a.w_next_va),
            .out_next = ptrFromVa([*]u16, a.out_next_va),
            .hidden = a.hidden,
            .eps = a.eps,
        };
        self.pool.parallelForStatic(rows, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |t| {
                    const off = t * c.hidden;
                    c.vt.rmsnorm_f16_row(c.x + off, c.wp, c.resid + off, c.resid + off, c.hidden, c.eps);
                    c.vt.rmsnorm_f16_row(c.resid + off, c.wn, null, c.out_next + off, c.hidden, c.eps);
                }
            }
        }.work);
    }

    fn opLfm3Add(self: *CpuHal, a: abi.Hix2Lfm3AddArgs) void {
        if (a.n == 0) return;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: [*]const u16,
            b: [*]const u16,
            out: [*]u16,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = ptrFromVa([*]const u16, a.a_va),
            .b = ptrFromVa([*]const u16, a.b_va),
            .out = ptrFromVa([*]u16, a.out_va),
        };
        self.pool.parallelForStatic(@intCast(a.n), ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                c.vt.add_f16(c.a + start, c.b + start, c.out + start, end - start);
            }
        }.work);
    }

    fn opLfm3LayerNorm(self: *CpuHal, a: abi.Hix2Lfm3LayerNormArgs, rows: u32) void {
        if (rows == 0 or a.width == 0) return;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            x: [*]const u16,
            w: [*]const u16,
            b: ?[*]const u16,
            out: [*]u16,
            width: usize,
            eps: f32,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .x = ptrFromVa([*]const u16, a.x_va),
            .w = ptrFromVa([*]const u16, a.w_va),
            .b = optPtrFromVa([*]const u16, a.b_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .width = a.width,
            .eps = a.eps,
        };
        self.pool.parallelForStatic(rows, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |r| {
                    const off = r * c.width;
                    c.vt.layernorm_f16_row(c.x + off, c.w, c.b, c.out + off, c.width, c.eps);
                }
            }
        }.work);
    }

    fn opLfm3BiasAct(self: *CpuHal, a: abi.Hix2Lfm3BiasActArgs) void {
        if (a.n == 0 or a.width == 0) return;
        const Ctx = struct {
            x: [*]const u16,
            bias: [*]const u16,
            out: [*]u16,
            width: usize,
            act: u32,
        };
        const ctx = Ctx{
            .x = ptrFromVa([*]const u16, a.x_va),
            .bias = ptrFromVa([*]const u16, a.bias_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .width = a.width,
            .act = a.act,
        };
        self.pool.parallelForStatic(@intCast(a.n), ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |i| {
                    var v = roundF16(f16ToF32(c.x[i]) + f16ToF32(c.bias[i % c.width]));
                    if (c.act == 1) {
                        v = 0.5 * v * (1.0 + erfF32(v * 0.70710678118654752));
                    } else if (c.act == 2) {
                        v = v / (1.0 + @exp(-v));
                    }
                    c.out[i] = f32ToF16Bits(v);
                }
            }
        }.work);
    }

    fn opLfm3Swiglu(self: *CpuHal, a: abi.Hix2Lfm3SwigluArgs) void {
        if (a.n == 0) return;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: [*]const u16,
            b: [*]const u16,
            out: [*]u16,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = ptrFromVa([*]const u16, a.a_va),
            .b = ptrFromVa([*]const u16, a.b_va),
            .out = ptrFromVa([*]u16, a.out_va),
        };
        self.pool.parallelForStatic(@intCast(a.n), ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                c.vt.swiglu_f16(c.a + start, c.b + start, c.out + start, end - start);
            }
        }.work);
    }

    fn opLfm3ShortConv(self: *CpuHal, a: abi.Hix2Lfm3ShortConvArgs, grid_y: u32) void {
        if (a.hidden == 0 or a.m_tokens == 0 or a.ksize < 2 or a.ksize > 8) return;
        const n_seqs: usize = if (a.desc_va != 0) @max(grid_y, 1) else 1;
        const total = n_seqs * a.hidden;
        const Ctx = struct {
            a: abi.Hix2Lfm3ShortConvArgs,
            bcx: [*]const u16,
            w: [*]const u16,
            out: [*]u16,
            descs: ?[*]const abi.Hix2Lfm3SeqDesc,
        };
        const ctx = Ctx{
            .a = a,
            .bcx = ptrFromVa([*]const u16, a.bcx_va),
            .w = ptrFromVa([*]const u16, a.w_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .descs = optPtrFromVa([*]const abi.Hix2Lfm3SeqDesc, a.desc_va),
        };
        self.pool.parallelFor(total, 64, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hidden: usize = c.a.hidden;
                const ksize: usize = c.a.ksize;
                const hist: usize = ksize - 1;
                const row_stride: usize = 3 * hidden;
                for (start..end) |idx| {
                    const sq = idx / hidden;
                    const ch = idx % hidden;
                    const bcx_seq = c.bcx + sq * 3 * hidden;
                    const out_seq = c.out + sq * hidden;
                    const state: [*]u16 = if (c.descs) |ds|
                        ptrFromVa([*]u16, ds[sq].conv_state[c.a.layer])
                    else
                        ptrFromVa([*]u16, c.a.state_va);

                    var wk: [8]f32 = @splat(0.0);
                    var h: [7]f32 = @splat(0.0);
                    for (0..ksize) |k| wk[k] = f16ToF32(c.w[ch * ksize + k]);
                    for (0..hist) |k| h[k] = f16ToF32(state[ch * hist + k]);

                    for (0..c.a.m_tokens) |t| {
                        const base = t * row_stride;
                        const bv = f16ToF32(bcx_seq[base + ch]);
                        const cv = f16ToF32(bcx_seq[base + hidden + ch]);
                        const xv = f16ToF32(bcx_seq[base + 2 * hidden + ch]);
                        const u = roundF16(bv * xv);
                        var acc = wk[hist] * u;
                        for (0..hist) |k| acc += wk[k] * h[k];
                        for (0..hist - 1) |k| h[k] = h[k + 1];
                        h[hist - 1] = u;
                        out_seq[t * hidden + ch] = f32ToF16Bits(cv * roundF16(acc));
                    }
                    if (c.a.update_state != 0) {
                        for (0..hist) |k| state[ch * hist + k] = f32ToF16Bits(h[k]);
                    }
                }
            }
        }.work);
    }

    fn rmsNormHeadF16(vt: *const cpu_isa.KernelVTable, src: [*]const u16, nw: [*]const u16, hd: usize, eps: f32, out_nv: []f32) void {
        const sq = vt.dot_f16_f32(src, src, hd);
        const inv = 1.0 / @sqrt(sq / @as(f32, @floatFromInt(hd)) + eps);
        for (0..hd) |d| {
            out_nv[d] = roundF16(roundF16(f16ToF32(src[d]) * inv) * f16ToF32(nw[d]));
        }
    }

    inline fn pagedSlot(bt: [*]const i32, pos: u32, page_size: u32) usize {
        return @as(usize, @intCast(bt[pos / page_size])) * page_size + (pos % page_size);
    }

    fn opLfm3QkPrep(self: *CpuHal, a: abi.Hix2Lfm3QkPrepArgs, m_tokens: u32) hal.Error!void {
        if (m_tokens == 0 or a.head_dim == 0) return;
        if (a.head_dim > 256) return error.Unsupported;
        const total_heads = a.n_q + 2 * a.n_kv;
        const total = @as(usize, m_tokens) * total_heads;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: abi.Hix2Lfm3QkPrepArgs,
            q: [*]const u16,
            k: [*]const u16,
            v: [*]const u16,
            qw: [*]const u16,
            kw: [*]const u16,
            q_out: [*]u16,
            descs: ?[*]const abi.Hix2Lfm3SeqDesc,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = a,
            .q = ptrFromVa([*]const u16, a.q_va),
            .k = ptrFromVa([*]const u16, a.k_va),
            .v = ptrFromVa([*]const u16, a.v_va),
            .qw = ptrFromVa([*]const u16, a.q_norm_w_va),
            .kw = ptrFromVa([*]const u16, a.k_norm_w_va),
            .q_out = ptrFromVa([*]u16, a.q_out_va),
            .descs = optPtrFromVa([*]const abi.Hix2Lfm3SeqDesc, a.desc_va),
        };
        self.pool.parallelFor(total, 8, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hd: usize = c.a.head_dim;
                const half = hd / 2;
                const n_angles = @min(half, @as(usize, c.a.rope_angles));
                const tot_h: usize = c.a.n_q + 2 * c.a.n_kv;

                var freqs: [128]f32 = undefined;
                for (0..n_angles) |i| {
                    freqs[i] = std.math.pow(f32, c.a.rope_theta, -2.0 * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(hd)));
                }
                var cos_t: [128]f32 = @splat(1.0);
                var sin_t: [128]f32 = @splat(0.0);
                var cached_pos: u32 = std.math.maxInt(u32);
                var sx: [256]f32 = undefined;

                for (start..end) |idx| {
                    const t: u32 = @intCast(idx / tot_h);
                    const h: u32 = @intCast(idx % tot_h);
                    const pos = if (c.descs) |ds| ds[t].start_pos else c.a.start_pos + t;
                    const kc_ptr: [*]u16 = if (c.descs) |ds| ptrFromVa([*]u16, ds[t].k_cache[c.a.layer]) else ptrFromVa([*]u16, c.a.k_cache_va);
                    const vc_ptr: [*]u16 = if (c.descs) |ds| ptrFromVa([*]u16, ds[t].v_cache[c.a.layer]) else ptrFromVa([*]u16, c.a.v_cache_va);
                    const bt: [*]const i32 = if (c.descs) |ds| ptrFromVa([*]const i32, ds[t].block_table) else ptrFromVa([*]const i32, c.a.block_table_va);

                    const kind: u32 = if (h < c.a.n_q) 0 else if (h < c.a.n_q + c.a.n_kv) 1 else 2;
                    const hh: usize = if (kind == 0) h else if (kind == 1) h - c.a.n_q else h - c.a.n_q - c.a.n_kv;
                    const nh: usize = if (kind == 0) c.a.n_q else c.a.n_kv;
                    const src = (if (kind == 0) c.q else if (kind == 1) c.k else c.v) + (@as(usize, t) * nh + hh) * hd;
                    const slot = (pagedSlot(bt, pos, c.a.page_size) * c.a.n_kv + hh) * hd;

                    if (kind == 2) {
                        @memcpy(vc_ptr[slot..][0..hd], src[0..hd]);
                        continue;
                    }
                    if (pos != cached_pos) {
                        const pf: f32 = @floatFromInt(pos);
                        for (0..n_angles) |i| {
                            const ang = pf * freqs[i];
                            cos_t[i] = roundF16(@cos(ang));
                            sin_t[i] = roundF16(@sin(ang));
                        }
                        cached_pos = pos;
                    }
                    const nw = if (kind == 0) c.qw else c.kw;
                    rmsNormHeadF16(c.vt, src, nw, hd, c.a.eps, sx[0..hd]);
                    const dst = if (kind == 0) c.q_out + (@as(usize, t) * c.a.n_q + hh) * hd else kc_ptr + slot;
                    for (0..half) |i| {
                        const cs = cos_t[i];
                        const sn = sin_t[i];
                        dst[i] = f32ToF16Bits(sx[i] * cs - sx[i + half] * sn);
                        dst[i + half] = f32ToF16Bits(sx[i + half] * cs + sx[i] * sn);
                    }
                }
            }
        }.work);
    }

    const GqaChunkStats = struct { m: f32, l: f32 };

    fn evalPagedGqaChunk(
        vt: *const cpu_isa.KernelVTable,
        q_ptr: [*]const u16,
        k_cache: [*]const u16,
        v_cache: [*]const u16,
        bt: [*]const i32,
        page_size: u32,
        n_kv: usize,
        kvh: usize,
        hd: usize,
        c0: u32,
        c1: u32,
        out_acc: []f32,
    ) GqaChunkStats {
        @memset(out_acc, 0.0);
        if (c0 >= c1) return .{ .m = -std.math.inf(f32), .l = 0.0 };
        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
        var scores: [4096]f32 = undefined;
        var m_max: f32 = -std.math.inf(f32);
        var l_sum: f32 = 0.0;
        var tile_start: u32 = c0;
        while (tile_start < c1) {
            const tile_n: usize = @min(@as(usize, c1 - tile_start), scores.len);
            var tile_max: f32 = -std.math.inf(f32);
            for (0..tile_n) |ki| {
                const p: u32 = tile_start + @as(u32, @intCast(ki));
                const base = (pagedSlot(bt, p, page_size) * n_kv + kvh) * hd;
                const sc = vt.dot_f16_f32(q_ptr, k_cache + base, hd) * scale;
                scores[ki] = sc;
                tile_max = @max(tile_max, sc);
            }
            const m_new = @max(m_max, tile_max);
            if (l_sum > 0.0 and m_new > m_max) {
                const alpha = @exp(m_max - m_new);
                l_sum *= alpha;
                for (out_acc) |*ov| ov.* *= alpha;
            }
            for (0..tile_n) |ki| {
                const p: u32 = tile_start + @as(u32, @intCast(ki));
                const wt = @exp(scores[ki] - m_new);
                l_sum += wt;
                const base = (pagedSlot(bt, p, page_size) * n_kv + kvh) * hd;
                vt.axpy_f16_to_f32(out_acc.ptr, v_cache + base, wt, hd);
            }
            m_max = m_new;
            tile_start += @intCast(tile_n);
        }
        return .{ .m = m_max, .l = l_sum };
    }

    fn opLfm3AttnSplit(self: *CpuHal, a: abi.Hix2Lfm3AttnArgs) hal.Error!void {
        if (a.m_tokens == 0 or a.n_q == 0 or a.n_splits == 0) return;
        if (a.head_dim > 256) return error.Unsupported;
        const total = @as(usize, a.m_tokens) * a.n_q * a.n_splits;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: abi.Hix2Lfm3AttnArgs,
            q: [*]const u16,
            partial: ?[*]f32,
            gate: ?[*]const u16,
            out: ?[*]u16,
            descs: ?[*]const abi.Hix2Lfm3SeqDesc,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = a,
            .q = ptrFromVa([*]const u16, a.q_va),
            .partial = optPtrFromVa([*]f32, a.partial_va),
            .gate = optPtrFromVa([*]const u16, a.gate_va),
            .out = optPtrFromVa([*]u16, a.out_va),
            .descs = optPtrFromVa([*]const abi.Hix2Lfm3SeqDesc, a.desc_va),
        };
        self.pool.parallelFor(total, 1, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hd: usize = c.a.head_dim;
                const n_q: usize = c.a.n_q;
                const n_kv: usize = c.a.n_kv;
                const ns: usize = c.a.n_splits;
                const group = n_q / n_kv;
                const direct_out = (ns == 1 and c.partial == null);
                var acc: [256]f32 = undefined;

                for (start..end) |idx| {
                    const split: u32 = @intCast(idx % ns);
                    const th = idx / ns;
                    const h: usize = th % n_q;
                    const t: u32 = @intCast(th / n_q);
                    const kvh = h / group;
                    const pos = if (c.descs) |ds| ds[t].start_pos else c.a.start_pos + t;
                    const lo: u32 = if (c.a.window != 0 and pos + 1 > c.a.window) pos + 1 - c.a.window else 0;
                    const len = pos + 1 - lo;
                    var chunk = (len + c.a.n_splits - 1) / c.a.n_splits;
                    chunk = (chunk + 31) & ~@as(u32, 31);
                    const c0 = lo + split * chunk;
                    const c1 = @min(pos + 1, c0 + chunk);

                    if (!direct_out and c0 >= c1) {
                        const po = c.partial.? + ((@as(usize, t) * n_q + h) * ns + split) * (hd + 2);
                        po[0] = -std.math.inf(f32);
                        po[1] = 0.0;
                        @memset(po[2 .. 2 + hd], 0.0);
                        continue;
                    }
                    const kc: [*]const u16 = if (c.descs) |ds| ptrFromVa([*]const u16, ds[t].k_cache[c.a.layer]) else ptrFromVa([*]const u16, c.a.k_cache_va);
                    const vc: [*]const u16 = if (c.descs) |ds| ptrFromVa([*]const u16, ds[t].v_cache[c.a.layer]) else ptrFromVa([*]const u16, c.a.v_cache_va);
                    const bt: [*]const i32 = if (c.descs) |ds| ptrFromVa([*]const i32, ds[t].block_table) else ptrFromVa([*]const i32, c.a.block_table_va);
                    const stats = evalPagedGqaChunk(
                        c.vt,
                        c.q + (@as(usize, t) * n_q + h) * hd,
                        kc,
                        vc,
                        bt,
                        c.a.page_size,
                        n_kv,
                        kvh,
                        hd,
                        c0,
                        c1,
                        acc[0..hd],
                    );
                    if (direct_out) {
                        const sg = sigmoidF16(f16ToF32(c.gate.?[th]));
                        const op = c.out.? + th * hd;
                        for (0..hd) |d| {
                            op[d] = f32ToF16Bits(roundF16(acc[d] / stats.l) * sg);
                        }
                    } else {
                        const po = c.partial.? + ((@as(usize, t) * n_q + h) * ns + split) * (hd + 2);
                        po[0] = stats.m;
                        po[1] = stats.l;
                        @memcpy(po[2 .. 2 + hd], acc[0..hd]);
                    }
                }
            }
        }.work);
    }

    fn opLfm3AttnCombine(self: *CpuHal, a: abi.Hix2Lfm3AttnArgs) hal.Error!void {
        if (a.m_tokens == 0 or a.n_q == 0 or a.n_splits == 0) return;
        if (a.head_dim > 256) return error.Unsupported;
        const total = @as(usize, a.m_tokens) * a.n_q;
        const Ctx = struct {
            a: abi.Hix2Lfm3AttnArgs,
            partial: [*]const f32,
            gate: [*]const u16,
            out: [*]u16,
        };
        const ctx = Ctx{
            .a = a,
            .partial = ptrFromVa([*]const f32, a.partial_va),
            .gate = ptrFromVa([*]const u16, a.gate_va),
            .out = ptrFromVa([*]u16, a.out_va),
        };
        self.pool.parallelForStatic(total, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hd: usize = c.a.head_dim;
                const ns: usize = c.a.n_splits;
                const stride = hd + 2;
                var acc: [256]f32 = undefined;
                for (start..end) |th| {
                    const ps = c.partial + th * ns * stride;
                    var mx: f32 = -std.math.inf(f32);
                    for (0..ns) |s| mx = @max(mx, ps[s * stride]);
                    var l: f32 = 0.0;
                    @memset(acc[0..hd], 0.0);
                    for (0..ns) |s| {
                        const ms = ps[s * stride];
                        if (ms == -std.math.inf(f32)) continue;
                        const w = @exp(ms - mx);
                        l += w * ps[s * stride + 1];
                        for (0..hd) |d| acc[d] += w * ps[s * stride + 2 + d];
                    }
                    const sg = sigmoidF16(f16ToF32(c.gate[th]));
                    const op = c.out + th * hd;
                    for (0..hd) |d| {
                        op[d] = f32ToF16Bits(roundF16(acc[d] / l) * sg);
                    }
                }
            }
        }.work);
    }

    fn opLfm3AttnTiled(self: *CpuHal, a: abi.Hix2Lfm3AttnArgs) hal.Error!void {
        if (a.m_tokens == 0 or a.n_q == 0) return;
        if (a.head_dim > 256) return error.Unsupported;
        const total = @as(usize, a.m_tokens) * a.n_q;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: abi.Hix2Lfm3AttnArgs,
            q: [*]const u16,
            kc: [*]const u16,
            vc: [*]const u16,
            gate: [*]const u16,
            out: [*]u16,
            bt: [*]const i32,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = a,
            .q = ptrFromVa([*]const u16, a.q_va),
            .kc = ptrFromVa([*]const u16, a.k_cache_va),
            .vc = ptrFromVa([*]const u16, a.v_cache_va),
            .gate = ptrFromVa([*]const u16, a.gate_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .bt = ptrFromVa([*]const i32, a.block_table_va),
        };
        self.pool.parallelFor(total, 1, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hd: usize = c.a.head_dim;
                const n_q: usize = c.a.n_q;
                const n_kv: usize = c.a.n_kv;
                const group = n_q / n_kv;
                var acc: [256]f32 = undefined;

                for (start..end) |th| {
                    const h = th % n_q;
                    const t: u32 = @intCast(th / n_q);
                    const kvh = h / group;
                    const pos = c.a.start_pos + t;
                    const lo: u32 = if (c.a.window != 0 and pos + 1 > c.a.window) pos + 1 - c.a.window else 0;
                    const stats = evalPagedGqaChunk(
                        c.vt,
                        c.q + th * hd,
                        c.kc,
                        c.vc,
                        c.bt,
                        c.a.page_size,
                        n_kv,
                        kvh,
                        hd,
                        lo,
                        pos + 1,
                        acc[0..hd],
                    );
                    const sg = sigmoidF16(f16ToF32(c.gate[th]));
                    const op = c.out + th * hd;
                    for (0..hd) |d| {
                        op[d] = f32ToF16Bits(roundF16(acc[d] / stats.l) * sg);
                    }
                }
            }
        }.work);
    }

    // -----------------------------------------------------------------------
    // LFM3 Vision Tower & Image Preprocessing
    // -----------------------------------------------------------------------

    inline fn lfm3vYx(t: u32, grid_w: u32) struct { y: u32, x: u32 } {
        const blk = t >> 2;
        const r = t & 3;
        const bw = grid_w >> 1;
        return .{ .y = ((blk / bw) << 1) + (r >> 1), .x = ((blk % bw) << 1) + (r & 1) };
    }

    inline fn lfm3vToken(y: u32, x: u32, grid_w: u32) u32 {
        return ((((y >> 1) * (grid_w >> 1)) + (x >> 1)) << 2) + ((y & 1) << 1) + (x & 1);
    }

    fn opLfm3VConv(self: *CpuHal, a: abi.Hix2Lfm3VConvArgs, total_tokens: u32) hal.Error!void {
        if (total_tokens == 0 or a.channels == 0 or a.tokens_per_frame == 0) return;
        if (a.channels > 2048) return error.Unsupported;
        const Ctx = struct {
            a: abi.Hix2Lfm3VConvArgs,
            bcx: [*]const u16,
            w: [*]const u16,
            out: [*]u16,
        };
        const ctx = Ctx{
            .a = a,
            .bcx = ptrFromVa([*]const u16, a.bcx_va),
            .w = ptrFromVa([*]const u16, a.w_va),
            .out = ptrFromVa([*]u16, a.out_va),
        };
        self.pool.parallelFor(total_tokens, 1, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const ch: usize = c.a.channels;
                const tpf: usize = c.a.tokens_per_frame;
                var acc: [2048]f32 = undefined;
                for (start..end) |tok| {
                    const frame = tok / tpf;
                    const tf: u32 = @intCast(tok % tpf);
                    const fbase = frame * tpf;
                    const yx = lfm3vYx(tf, c.a.grid_w);
                    @memset(acc[0..ch], 0.0);
                    for ([_]i32{ -1, 0, 1 }) |dy| {
                        for ([_]i32{ -1, 0, 1 }) |dx| {
                            const yy = @as(i32, @intCast(yx.y)) + dy;
                            const xx = @as(i32, @intCast(yx.x)) + dx;
                            if (yy < 0 or xx < 0 or yy >= @as(i32, @intCast(c.a.grid_h)) or xx >= @as(i32, @intCast(c.a.grid_w))) continue;
                            const nt = fbase + lfm3vToken(@intCast(yy), @intCast(xx), c.a.grid_w);
                            const row = nt * 3 * ch;
                            const tap: usize = @intCast((dy + 1) * 3 + (dx + 1));
                            for (0..ch) |ci| {
                                const bx = roundF16(f16ToF32(c.bcx[row + ci]) * f16ToF32(c.bcx[row + 2 * ch + ci]));
                                acc[ci] += f16ToF32(c.w[ci * 9 + tap]) * bx;
                            }
                        }
                    }
                    const crow = tok * 3 * ch + ch;
                    const orow = tok * ch;
                    for (0..ch) |ci| {
                        c.out[orow + ci] = f32ToF16Bits(f16ToF32(c.bcx[crow + ci]) * roundF16(acc[ci]));
                    }
                }
            }
        }.work);
    }

    fn opLfm3VQkPrep(self: *CpuHal, a: abi.Hix2Lfm3VQkPrepArgs, total_tokens: u32) hal.Error!void {
        if (total_tokens == 0 or a.tokens_per_frame == 0) return;
        if (a.head_dim > 128) return error.Unsupported;
        const total = @as(usize, total_tokens) * (a.n_q + a.n_kv);
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: abi.Hix2Lfm3VQkPrepArgs,
            q: [*]u16,
            k: [*]u16,
            qw: [*]const u16,
            kw: [*]const u16,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = a,
            .q = ptrFromVa([*]u16, a.q_va),
            .k = ptrFromVa([*]u16, a.k_va),
            .qw = ptrFromVa([*]const u16, a.q_norm_w_va),
            .kw = ptrFromVa([*]const u16, a.k_norm_w_va),
        };
        self.pool.parallelFor(total, 8, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hd: usize = c.a.head_dim;
                const half = hd / 2;
                const qtr = half / 2;
                const tot_h: usize = c.a.n_q + c.a.n_kv;

                var inv_freqs: [32]f32 = undefined;
                for (0..qtr) |l| {
                    inv_freqs[l] = 1.0 / std.math.pow(f32, c.a.rope_theta, @as(f32, @floatFromInt(2 * l)) / @as(f32, @floatFromInt(half)));
                }
                var cos_t: [64]f32 = undefined;
                var sin_t: [64]f32 = undefined;
                var cached_tf: u32 = std.math.maxInt(u32);
                var nv: [128]f32 = undefined;

                for (start..end) |idx| {
                    const tok: u32 = @intCast(idx / tot_h);
                    const hh: u32 = @intCast(idx % tot_h);
                    const is_q = hh < c.a.n_q;
                    const nh: usize = if (is_q) c.a.n_q else c.a.n_kv;
                    const h: usize = if (is_q) hh else hh - c.a.n_q;
                    const p = (if (is_q) c.q else c.k) + (@as(usize, tok) * nh + h) * hd;
                    const nw = if (is_q) c.qw else c.kw;
                    rmsNormHeadF16(c.vt, p, nw, hd, c.a.eps, nv[0..hd]);
                    const tf = tok % c.a.tokens_per_frame;
                    if (tf != cached_tf) {
                        const yx = lfm3vYx(tf, c.a.grid_w);
                        const py: f32 = @floatFromInt(yx.y);
                        const px: f32 = @floatFromInt(yx.x);
                        for (0..qtr) |l| {
                            const ay = py * inv_freqs[l];
                            cos_t[l] = @cos(ay);
                            sin_t[l] = @sin(ay);
                            const ax = px * inv_freqs[l];
                            cos_t[qtr + l] = @cos(ax);
                            sin_t[qtr + l] = @sin(ax);
                        }
                        cached_tf = tf;
                    }
                    for (0..half) |l| {
                        const cs = cos_t[l];
                        const sn = sin_t[l];
                        p[l] = f32ToF16Bits(nv[l] * cs - nv[l + half] * sn);
                        p[l + half] = f32ToF16Bits(nv[l + half] * cs + nv[l] * sn);
                    }
                }
            }
        }.work);
    }

    fn evalDenseHeadAttn(
        vt: *const cpu_isa.KernelVTable,
        q_ptr: [*]const u16,
        k_base: [*]const u16,
        v_base: [*]const u16,
        k_stride: usize,
        v_stride: usize,
        lo: usize,
        hi: usize,
        hd: usize,
        scale: f32,
        normalize_p_before_v: bool,
        gate_val: ?f32,
        out_ptr: [*]u16,
        acc_buf: []f32,
    ) void {
        const n_keys = hi - lo;
        var scores: [4096]f32 = undefined;
        @memset(acc_buf, 0.0);

        if (normalize_p_before_v) {
            var mx: f32 = -std.math.inf(f32);
            for (0..n_keys) |ki| {
                const sc = vt.dot_f16_f32(q_ptr, k_base + (lo + ki) * k_stride, hd) * scale;
                scores[ki] = sc;
                mx = @max(mx, sc);
            }
            var lsum: f32 = 0.0;
            for (0..n_keys) |ki| {
                const e = @exp(scores[ki] - mx);
                scores[ki] = e;
                lsum += e;
            }
            for (0..n_keys) |ki| {
                const wt = roundF16(scores[ki] / lsum);
                vt.axpy_f16_to_f32(acc_buf.ptr, v_base + (lo + ki) * v_stride, wt, hd);
            }
            const mult: f32 = if (gate_val) |g| sigmoidF16(g) else 1.0;
            for (0..hd) |d| out_ptr[d] = f32ToF16Bits(acc_buf[d] * mult);
            return;
        }

        var mx: f32 = -std.math.inf(f32);
        var lsum: f32 = 0.0;
        var off: usize = 0;
        while (off < n_keys) {
            const tile_n = @min(n_keys - off, scores.len);
            var tile_max: f32 = -std.math.inf(f32);
            for (0..tile_n) |ki| {
                const sc = vt.dot_f16_f32(q_ptr, k_base + (lo + off + ki) * k_stride, hd) * scale;
                scores[ki] = sc;
                tile_max = @max(tile_max, sc);
            }
            const m_new = @max(mx, tile_max);
            if (lsum > 0.0 and m_new > mx) {
                const alpha = @exp(mx - m_new);
                lsum *= alpha;
                for (acc_buf) |*ov| ov.* *= alpha;
            }
            for (0..tile_n) |ki| {
                const e = roundF16(@exp(scores[ki] - m_new));
                lsum += e;
                vt.axpy_f16_to_f32(acc_buf.ptr, v_base + (lo + off + ki) * v_stride, e, hd);
            }
            mx = m_new;
            off += tile_n;
        }
        const mult: f32 = (1.0 / lsum) * (if (gate_val) |g| sigmoidF16(g) else @as(f32, 1.0));
        for (0..hd) |d| out_ptr[d] = f32ToF16Bits(acc_buf[d] * mult);
    }

    fn opLfm3VAttn(self: *CpuHal, a: abi.Hix2Lfm3VAttnArgs, frames_in: u32) hal.Error!void {
        const frames = @max(frames_in, 1);
        const tpf = a.tokens_per_frame;
        if (tpf == 0 or a.n_q == 0) return;
        if (a.head_dim > 128) return error.Unsupported;
        const total = @as(usize, frames) * a.n_q * tpf;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: abi.Hix2Lfm3VAttnArgs,
            q: [*]const u16,
            k: [*]const u16,
            v: [*]const u16,
            out: [*]u16,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = a,
            .q = ptrFromVa([*]const u16, a.q_va),
            .k = ptrFromVa([*]const u16, a.k_va),
            .v = ptrFromVa([*]const u16, a.v_va),
            .out = ptrFromVa([*]u16, a.out_va),
        };
        self.pool.parallelFor(total, 8, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hd: usize = c.a.head_dim;
                const T: usize = c.a.tokens_per_frame;
                const n_q: usize = c.a.n_q;
                const n_kv: usize = c.a.n_kv;
                const group = n_q / n_kv;
                const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
                var acc: [128]f32 = undefined;
                for (start..end) |idx| {
                    const qi = idx % T;
                    const fh = idx / T;
                    const h = fh % n_q;
                    const frame = fh / n_q;
                    const kvh = h / group;
                    const fbase = frame * T;
                    const q_ptr = c.q + ((fbase + qi) * n_q + h) * hd;
                    const k_base = c.k + (fbase * n_kv + kvh) * hd;
                    const v_base = c.v + (fbase * n_kv + kvh) * hd;
                    const out_ptr = c.out + ((fbase + qi) * n_q + h) * hd;
                    evalDenseHeadAttn(c.vt, q_ptr, k_base, v_base, n_kv * hd, n_kv * hd, 0, T, hd, scale, false, null, out_ptr, acc[0..hd]);
                }
            }
        }.work);
    }

    inline fn clampU8F32(v: f32) u8 {
        return @intFromFloat(@min(@max(@round(v), 0.0), 255.0));
    }

    inline fn clampU8F64(v: f64) u8 {
        return @intFromFloat(@min(@max(@round(v), 0.0), 255.0));
    }

    fn opLfm3Nv12ToRgb(self: *CpuHal, a: abi.Hix2Lfm3Nv12ToRgbArgs) void {
        if (a.width == 0 or a.height == 0) return;
        const Ctx = struct {
            a: abi.Hix2Lfm3Nv12ToRgbArgs,
            yp: [*]const u8,
            uvp: ?[*]const u8,
            rgb: [*]u8,
        };
        const ctx = Ctx{
            .a = a,
            .yp = ptrFromVa([*]const u8, a.y_va),
            .uvp = optPtrFromVa([*]const u8, a.uv_va),
            .rgb = ptrFromVa([*]u8, a.rgb_va),
        };
        self.pool.parallelFor(a.height, 8, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const w: usize = c.a.width;
                for (start..end) |y| {
                    const y_row = c.yp + y * c.a.y_pitch;
                    const out_row = c.rgb + y * w * 3;
                    if (c.a.is_gray != 0) {
                        for (0..w) |x| {
                            const g = y_row[x];
                            out_row[x * 3 + 0] = g;
                            out_row[x * 3 + 1] = g;
                            out_row[x * 3 + 2] = g;
                        }
                    } else {
                        const uv_row = c.uvp.? + (y >> 1) * c.a.uv_pitch;
                        for (0..w) |x| {
                            const yy: f32 = @floatFromInt(y_row[x]);
                            const uv_off = x & ~@as(usize, 1);
                            const cb: f32 = @as(f32, @floatFromInt(uv_row[uv_off])) - 128.0;
                            const cr: f32 = @as(f32, @floatFromInt(uv_row[uv_off + 1])) - 128.0;
                            out_row[x * 3 + 0] = clampU8F32(yy + 1.402 * cr);
                            out_row[x * 3 + 1] = clampU8F32(yy - 0.344136 * cb - 0.714136 * cr);
                            out_row[x * 3 + 2] = clampU8F32(yy + 1.772 * cb);
                        }
                    }
                }
            }
        }.work);
    }

    inline fn cubicF64(x: f64) f64 {
        const t = @abs(x);
        if (t < 1.0) return ((1.5 * t - 2.5) * t) * t + 1.0;
        if (t < 2.0) return (((-0.5 * t + 2.5) * t) - 4.0) * t + 2.0;
        return 0.0;
    }

    const ResizeTapTable = struct {
        max_taps: usize,
        starts: []usize,
        counts: []usize,
        weights: []f64,

        fn init(allocator: std.mem.Allocator, in_n: u32, out_n: u32) hal.Error!ResizeTapTable {
            const scale: f64 = @as(f64, @floatFromInt(in_n)) / @as(f64, @floatFromInt(out_n));
            const fscale = @max(scale, 1.0);
            const support = 2.0 * fscale;
            const max_taps: usize = @intFromFloat(@ceil(2.0 * support) + 4.0);
            const starts = allocator.alloc(usize, out_n) catch return error.OutOfMemory;
            errdefer allocator.free(starts);
            const counts = allocator.alloc(usize, out_n) catch return error.OutOfMemory;
            errdefer allocator.free(counts);
            const weights = allocator.alloc(f64, @as(usize, out_n) * max_taps) catch return error.OutOfMemory;
            for (0..out_n) |i| {
                const center = (@as(f64, @floatFromInt(i)) + 0.5) * scale;
                const x0: usize = @intCast(@max(@as(i64, @intFromFloat(center - support + 0.5)), 0));
                const x1: usize = @intCast(@min(@as(i64, @intFromFloat(center + support + 0.5)), @as(i64, in_n)));
                const n = x1 - x0;
                starts[i] = x0;
                counts[i] = n;
                var sum: f64 = 0.0;
                const wrow = weights[i * max_taps ..][0..max_taps];
                for (0..n) |j| {
                    const w = cubicF64((@as(f64, @floatFromInt(x0 + j)) + 0.5 - center) / fscale);
                    wrow[j] = w;
                    sum += w;
                }
                const inv_sum = 1.0 / sum;
                for (0..n) |j| wrow[j] *= inv_sum;
            }
            return .{ .max_taps = max_taps, .starts = starts, .counts = counts, .weights = weights };
        }

        fn deinit(self: *ResizeTapTable, allocator: std.mem.Allocator) void {
            allocator.free(self.starts);
            allocator.free(self.counts);
            allocator.free(self.weights);
        }
    };

    fn opLfm3ResizeH(self: *CpuHal, a: abi.Hix2Lfm3ResizeArgs) hal.Error!void {
        if (a.in_h == 0 or a.out_w == 0) return;
        var taps = try ResizeTapTable.init(self.allocator, a.in_w, a.out_w);
        defer taps.deinit(self.allocator);
        const Ctx = struct {
            a: abi.Hix2Lfm3ResizeArgs,
            src: [*]const u8,
            dst: [*]u8,
            taps: ResizeTapTable,
        };
        const ctx = Ctx{
            .a = a,
            .src = ptrFromVa([*]const u8, a.src_va),
            .dst = ptrFromVa([*]u8, a.dst_va),
            .taps = taps,
        };
        self.pool.parallelFor(a.in_h, 4, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |y| {
                    const row = c.src + y * c.a.in_w * 3;
                    const out_row = c.dst + y * c.a.out_w * 3;
                    for (0..c.a.out_w) |ox| {
                        const x0 = c.taps.starts[ox];
                        const n = c.taps.counts[ox];
                        const wrow = c.taps.weights[ox * c.taps.max_taps ..];
                        var acc0: f64 = 0.0;
                        var acc1: f64 = 0.0;
                        var acc2: f64 = 0.0;
                        for (0..n) |j| {
                            const w = wrow[j];
                            const p = row + (x0 + j) * 3;
                            acc0 += w * @as(f64, @floatFromInt(p[0]));
                            acc1 += w * @as(f64, @floatFromInt(p[1]));
                            acc2 += w * @as(f64, @floatFromInt(p[2]));
                        }
                        out_row[ox * 3 + 0] = clampU8F64(acc0);
                        out_row[ox * 3 + 1] = clampU8F64(acc1);
                        out_row[ox * 3 + 2] = clampU8F64(acc2);
                    }
                }
            }
        }.work);
    }

    fn opLfm3ResizeVPatchify(self: *CpuHal, a: abi.Hix2Lfm3ResizeArgs) hal.Error!void {
        if (a.out_h == 0 or a.out_w == 0) return;
        var taps = try ResizeTapTable.init(self.allocator, a.in_h, a.out_h);
        defer taps.deinit(self.allocator);
        const Ctx = struct {
            a: abi.Hix2Lfm3ResizeArgs,
            src: [*]const u8,
            dst: [*]u16,
            taps: ResizeTapTable,
        };
        const ctx = Ctx{
            .a = a,
            .src = ptrFromVa([*]const u8, a.src_va),
            .dst = ptrFromVa([*]u16, a.dst_va),
            .taps = taps,
        };
        self.pool.parallelFor(a.out_h, 4, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const gw = c.a.out_w >> 4;
                const scale: f32 = 1.0 / 127.5;
                for (start..end) |oy| {
                    const y0 = c.taps.starts[oy];
                    const n = c.taps.counts[oy];
                    const wrow = c.taps.weights[oy * c.taps.max_taps ..];
                    const py = oy & 15;
                    const ty: u32 = @intCast(oy >> 4);
                    for (0..c.a.out_w) |ox| {
                        var acc0: f64 = 0.0;
                        var acc1: f64 = 0.0;
                        var acc2: f64 = 0.0;
                        for (0..n) |j| {
                            const w = wrow[j];
                            const p = c.src + ((y0 + j) * c.a.out_w + ox) * 3;
                            acc0 += w * @as(f64, @floatFromInt(p[0]));
                            acc1 += w * @as(f64, @floatFromInt(p[1]));
                            acc2 += w * @as(f64, @floatFromInt(p[2]));
                        }
                        const tok = lfm3vToken(ty, @intCast(ox >> 4), gw);
                        const row = c.dst + @as(usize, tok) * 1536 + (py << 4) + (ox & 15);
                        const h0 = f32ToF16Bits(@as(f32, @floatFromInt(clampU8F64(acc0))) * scale - 1.0);
                        const h1 = f32ToF16Bits(@as(f32, @floatFromInt(clampU8F64(acc1))) * scale - 1.0);
                        const h2 = f32ToF16Bits(@as(f32, @floatFromInt(clampU8F64(acc2))) * scale - 1.0);
                        if (c.a.t_mode != 2) {
                            row[0] = h0;
                            row[512] = h1;
                            row[1024] = h2;
                        }
                        if (c.a.t_mode != 1) {
                            row[256] = h0;
                            row[768] = h1;
                            row[1280] = h2;
                        }
                    }
                }
            }
        }.work);
    }

    // -----------------------------------------------------------------------
    // LFM3 Audio Encoder, Depthformer & Codec
    // -----------------------------------------------------------------------

    fn opLfm3Mel(self: *CpuHal, a: abi.Hix2Lfm3MelArgs) hal.Error!void {
        if (a.n_frames == 0 or a.n_bins == 0 or a.n_mels == 0) return;
        const nb: usize = a.n_bins;
        const ncol: usize = 2 * nb;
        const per_frame = ncol + nb;
        const heap_scratch: ?[]f32 = if (nb > 512)
            self.allocator.alloc(f32, @as(usize, a.n_frames) * per_frame) catch return error.OutOfMemory
        else
            null;
        defer if (heap_scratch) |hs| self.allocator.free(hs);

        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: abi.Hix2Lfm3MelArgs,
            pcm: [*]const f32,
            dft: [*]const f32,
            fb: [*]const f32,
            out: [*]u16,
            heap_scratch: ?[]f32,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = a,
            .pcm = ptrFromVa([*]const f32, a.pcm_va),
            .dft = ptrFromVa([*]const f32, a.dft_va),
            .fb = ptrFromVa([*]const f32, a.fb_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .heap_scratch = heap_scratch,
        };
        self.pool.parallelFor(a.n_frames, 4, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const nb_l: usize = c.a.n_bins;
                const ncol_l: usize = 2 * nb_l;
                const nm: usize = c.a.n_mels;
                var stack_colv: [1024]f32 = undefined;
                var stack_pw: [512]f32 = undefined;

                for (start..end) |f| {
                    const colv = if (c.heap_scratch) |hs|
                        hs[f * (ncol_l + nb_l) ..][0..ncol_l]
                    else
                        stack_colv[0..ncol_l];
                    const pw = if (c.heap_scratch) |hs|
                        hs[f * (ncol_l + nb_l) + ncol_l ..][0..nb_l]
                    else
                        stack_pw[0..nb_l];

                    const pcm_f = c.pcm + f * c.a.hop;
                    @memset(colv, 0.0);
                    for (0..c.a.win) |i| {
                        c.vt.axpy_f32(colv.ptr, c.dft + i * ncol_l, pcm_f[i], ncol_l);
                    }
                    for (0..nb_l) |b| {
                        const cr = colv[b];
                        const ci = colv[nb_l + b];
                        pw[b] = cr * cr + ci * ci;
                    }
                    const out_row = c.out + f * nm;
                    for (0..nm) |m| {
                        const acc = c.vt.dot_f32_f32(c.fb + m * nb_l, pw.ptr, nb_l);
                        const v = (@log10(@max(acc, 1e-12)) + 4.0) * 0.25;
                        out_row[m] = f32ToF16Bits(v);
                    }
                }
            }
        }.work);
    }

    fn opLfm3DsConv(
        self: *CpuHal,
        in_va: u64,
        w_va: u64,
        b_va: u64,
        out_va: u64,
        in_h: u32,
        in_w: u32,
        out_h: u32,
        out_w: u32,
        channels: u32,
        comptime is_ds_in: bool,
    ) void {
        const total = @as(usize, out_h) * out_w;
        if (total == 0 or channels == 0) return;
        const Ctx = struct {
            in: [*]const u16,
            w: [*]const u16,
            b: [*]const u16,
            out: [*]u16,
            in_h: u32,
            in_w: u32,
            out_w: u32,
            ch: usize,
        };
        const ctx = Ctx{
            .in = ptrFromVa([*]const u16, in_va),
            .w = ptrFromVa([*]const u16, w_va),
            .b = ptrFromVa([*]const u16, b_va),
            .out = ptrFromVa([*]u16, out_va),
            .in_h = in_h,
            .in_w = in_w,
            .out_w = out_w,
            .ch = channels,
        };
        self.pool.parallelFor(total, 16, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |pix| {
                    const oh = pix / c.out_w;
                    const ow = pix % c.out_w;
                    const out_row = c.out + pix * c.ch;
                    for (0..c.ch) |ch| {
                        var acc = f16ToF32(c.b[ch]);
                        for (0..3) |kh| {
                            const ih: i32 = @as(i32, @intCast(oh)) * 2 - 1 + @as(i32, @intCast(kh));
                            if (ih < 0 or ih >= @as(i32, @intCast(c.in_h))) continue;
                            for (0..3) |kw| {
                                const iw: i32 = @as(i32, @intCast(ow)) * 2 - 1 + @as(i32, @intCast(kw));
                                if (iw < 0 or iw >= @as(i32, @intCast(c.in_w))) continue;
                                const in_idx: usize = if (is_ds_in)
                                    @as(usize, @intCast(iw)) * c.in_h + @as(usize, @intCast(ih))
                                else
                                    (@as(usize, @intCast(ih)) * c.in_w + @as(usize, @intCast(iw))) * c.ch + ch;
                                acc += f16ToF32(c.w[ch * 9 + kh * 3 + kw]) * f16ToF32(c.in[in_idx]);
                            }
                        }
                        if (is_ds_in) {
                            const r = roundF16(acc);
                            out_row[ch] = f32ToF16Bits(r / (1.0 + @exp(-r)));
                        } else {
                            out_row[ch] = f32ToF16Bits(acc);
                        }
                    }
                }
            }
        }.work);
    }

    fn opLfm3DsIn(self: *CpuHal, a: abi.Hix2Lfm3DsInArgs) void {
        self.opLfm3DsConv(a.in_va, a.w_va, a.b_va, a.out_va, a.in_h, a.in_w, a.out_h, a.out_w, a.channels, true);
    }

    fn opLfm3DsDw(self: *CpuHal, a: abi.Hix2Lfm3DsDwArgs) void {
        self.opLfm3DsConv(a.in_va, a.w_va, a.b_va, a.out_va, a.in_h, a.in_w, a.out_h, a.out_w, a.channels, false);
    }

    fn opLfm3DsFlatten(self: *CpuHal, a: abi.Hix2Lfm3DsFlattenArgs) void {
        if (a.w == 0 or a.h == 0 or a.channels == 0) return;
        const Ctx = struct {
            in: [*]const u16,
            out: [*]u16,
            h: usize,
            w: usize,
            ch: usize,
        };
        const ctx = Ctx{
            .in = ptrFromVa([*]const u16, a.in_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .h = a.h,
            .w = a.w,
            .ch = a.channels,
        };
        self.pool.parallelFor(a.w, 4, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const row = c.ch * c.h;
                for (start..end) |t| {
                    for (0..c.ch) |ch| {
                        for (0..c.h) |m| {
                            c.out[t * row + ch * c.h + m] = c.in[(m * c.w + t) * c.ch + ch];
                        }
                    }
                }
            }
        }.work);
    }

    fn opLfm3AQkPrep(self: *CpuHal, a: abi.Hix2Lfm3AQkPrepArgs) hal.Error!void {
        if (a.tokens == 0 or a.head_dim == 0) return;
        if (a.head_dim > 128) return error.Unsupported;
        const total = @as(usize, a.tokens) * (a.n_q + a.n_kv);
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: abi.Hix2Lfm3AQkPrepArgs,
            q: [*]u16,
            k: [*]u16,
            qw: [*]const u16,
            kw: [*]const u16,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = a,
            .q = ptrFromVa([*]u16, a.q_va),
            .k = ptrFromVa([*]u16, a.k_va),
            .qw = ptrFromVa([*]const u16, a.q_norm_w_va),
            .kw = ptrFromVa([*]const u16, a.k_norm_w_va),
        };
        self.pool.parallelFor(total, 8, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hd: usize = c.a.head_dim;
                const hhd = hd / 2;
                const tot_h: usize = c.a.n_q + c.a.n_kv;

                var inv_freqs: [64]f32 = undefined;
                for (0..hhd) |fi| {
                    inv_freqs[fi] = 1.0 / std.math.pow(f32, c.a.rope_theta, @as(f32, @floatFromInt(2 * fi)) / @as(f32, @floatFromInt(hd)));
                }
                var cos_t: [64]f32 = undefined;
                var sin_t: [64]f32 = undefined;
                var cached_tok: usize = std.math.maxInt(usize);
                var nv: [128]f32 = undefined;

                for (start..end) |idx| {
                    const tok: usize = idx / tot_h;
                    const hh: usize = idx % tot_h;
                    const is_q = hh < c.a.n_q;
                    const nh: usize = if (is_q) c.a.n_q else c.a.n_kv;
                    const h: usize = if (is_q) hh else hh - c.a.n_q;
                    const p = (if (is_q) c.q else c.k) + (tok * nh + h) * hd;
                    const nw = if (is_q) c.qw else c.kw;
                    rmsNormHeadF16(c.vt, p, nw, hd, c.a.eps, nv[0..hd]);
                    if (tok != cached_tok) {
                        const tf: f32 = @floatFromInt(tok);
                        for (0..hhd) |fi| {
                            const ang = tf * inv_freqs[fi];
                            cos_t[fi] = @cos(ang);
                            sin_t[fi] = @sin(ang);
                        }
                        cached_tok = tok;
                    }
                    for (0..hhd) |fi| {
                        const cs = cos_t[fi];
                        const sn = sin_t[fi];
                        p[fi] = f32ToF16Bits(nv[fi] * cs - nv[fi + hhd] * sn);
                        p[fi + hhd] = f32ToF16Bits(nv[fi + hhd] * cs + nv[fi] * sn);
                    }
                }
            }
        }.work);
    }

    fn opLfm3AAttn(self: *CpuHal, a: abi.Hix2Lfm3AAttnArgs) hal.Error!void {
        if (a.tokens == 0 or a.n_q == 0 or a.head_dim == 0) return;
        if (a.head_dim > 128) return error.Unsupported;
        const total = @as(usize, a.tokens) * a.n_q;
        const Ctx = struct {
            vt: *const cpu_isa.KernelVTable,
            a: abi.Hix2Lfm3AAttnArgs,
            q: [*]const u16,
            k: [*]const u16,
            v: [*]const u16,
            out: [*]u16,
            gate: ?[*]const u16,
        };
        const ctx = Ctx{
            .vt = self.vt,
            .a = a,
            .q = ptrFromVa([*]const u16, a.q_va),
            .k = ptrFromVa([*]const u16, a.k_va),
            .v = ptrFromVa([*]const u16, a.v_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .gate = optPtrFromVa([*]const u16, a.gate_va),
        };
        self.pool.parallelFor(total, 8, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hd: usize = c.a.head_dim;
                const n_q: usize = c.a.n_q;
                const n_kv: usize = c.a.n_kv;
                const group = n_q / n_kv;
                const causal = c.a.causal != 0;
                const span: u32 = @min(if (causal) c.a.window else c.a.tokens, 32);
                const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
                var acc: [128]f32 = undefined;
                for (start..end) |th| {
                    const t: i32 = @intCast(th / n_q);
                    const h = th % n_q;
                    const kvh = h / group;
                    const base: i32 = if (causal) t - @as(i32, @intCast(c.a.window)) + 1 else 0;
                    const lo_i: i32 = @max(base, 0);
                    const hi_i: i32 = @min(base + @as(i32, @intCast(span)), @as(i32, @intCast(c.a.tokens)));
                    const out_ptr = c.out + th * hd;
                    if (lo_i >= hi_i) {
                        @memset(out_ptr[0..hd], 0);
                        continue;
                    }
                    const lo: usize = @intCast(lo_i);
                    const hi: usize = @intCast(hi_i);
                    const gv: ?f32 = if (c.gate) |gp| f16ToF32(gp[th]) else null;
                    evalDenseHeadAttn(
                        c.vt,
                        c.q + th * hd,
                        c.k + kvh * hd,
                        c.v + kvh * hd,
                        n_kv * hd,
                        n_kv * hd,
                        lo,
                        hi,
                        hd,
                        scale,
                        true,
                        gv,
                        out_ptr,
                        acc[0..hd],
                    );
                }
            }
        }.work);
    }

    fn opLfm3DepthZ(self: *CpuHal, a: abi.Hix2Lfm3DepthZArgs) void {
        if (a.width == 0) return;
        const s = ptrFromVa([*]const u16, a.s_va);
        const mask = ptrFromVa([*]const u16, a.mask_va);
        const codes = ptrFromVa([*]const i32, a.codes_va);
        const out = ptrFromVa([*]u16, a.out_va);
        for (0..12) |k| {
            const code = codes[k];
            const src: [*]const u16 = if (code < 0) mask else ptrFromVa([*]const u16, a.emb_va[k]) + @as(usize, @intCast(code)) * a.width;
            self.vt.add_f16(s + k * a.width, src, out + k * a.width, a.width);
        }
    }

    fn opLfm3CodebookSum(self: *CpuHal, a: abi.Hix2Lfm3CodebookSumArgs) hal.Error!void {
        if (a.hidden == 0) return;
        const codes = ptrFromVa([*]const i32, a.codes_va);
        const tab = ptrFromVa([*]const u16, a.table_va);
        const out = ptrFromVa([*]u16, a.out_va);
        var stack_acc: [2048]f32 = undefined;
        const acc = if (a.hidden <= stack_acc.len) stack_acc[0..a.hidden] else self.allocator.alloc(f32, a.hidden) catch return error.OutOfMemory;
        defer if (a.hidden > stack_acc.len) self.allocator.free(acc);
        @memset(acc, 0.0);
        for (0..a.n) |k| {
            const row = (@as(usize, @intCast(codes[k])) + @as(usize, a.vocab) * k) * a.hidden;
            self.vt.axpy_f16_to_f32(acc.ptr, tab + row, 1.0, a.hidden);
        }
        for (0..a.hidden) |i| out[i] = f32ToF16Bits(acc[i]);
    }

    fn opLfm3RepeatRows(self: *CpuHal, a: abi.Hix2Lfm3RepeatRowsArgs) void {
        if (a.rows == 0 or a.cols == 0 or a.rep == 0) return;
        const Ctx = struct {
            in: [*]const u16,
            out: [*]u16,
            cols: usize,
            rep: usize,
        };
        const ctx = Ctx{
            .in = ptrFromVa([*]const u16, a.in_va),
            .out = ptrFromVa([*]u16, a.out_va),
            .cols = a.cols,
            .rep = a.rep,
        };
        self.pool.parallelFor(a.rows, 4, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |r| {
                    const src = c.in[r * c.cols ..][0..c.cols];
                    for (0..c.rep) |j| {
                        @memcpy(c.out[(r * c.rep + j) * c.cols ..][0..c.cols], src);
                    }
                }
            }
        }.work);
    }

    inline fn q4vYx(t: u32, grid_w: u32, merge: u32) struct { y: u32, x: u32 } {
        if (merge == 2) {
            const blk = t >> 2;
            const r = t & 3;
            const bw = grid_w >> 1;
            return .{ .y = ((blk / bw) << 1) + (r >> 1), .x = ((blk % bw) << 1) + (r & 1) };
        }
        const unit = merge * merge;
        const blk = t / unit;
        const r = t - blk * unit;
        const bw = grid_w / merge;
        return .{ .y = (blk / bw) * merge + (r / merge), .x = (blk % bw) * merge + (r % merge) };
    }

    inline fn q4vGeluTanh(x: f32) f32 {
        const t = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        const at = @abs(t);
        if (at >= 10.0) return if (t >= 0.0) x else 0.0;
        const e = @exp(-2.0 * at);
        const th = (1.0 - e) / (1.0 + e);
        return 0.5 * x * (1.0 + if (t >= 0.0) th else -th);
    }

    inline fn q4vGeluExact(x: f32) f32 {
        return 0.5 * x * (1.0 + erfF32(x * 0.7071067811865475));
    }

    fn opQwen4VitGemm(self: *CpuHal, a: abi.Hix2Qwen4VitGemmArgs) hal.Error!void {
        if (a.m_rows == 0 or a.n_cols == 0 or a.k_cols == 0) return;
        const x = ptrFromVa([*]const u16, a.x_va);
        const w = ptrFromVa([*]const u16, a.w_va);
        const out = ptrFromVa([*]u16, a.out_va);
        if (a.epi == abi.HIX2_QWEN4_VIT_EPI_F16 and a.bias_va == 0) {
            const Ctx = struct {
                vt: *const cpu_isa.KernelVTable,
                x: [*]const u16,
                w: [*]const u16,
                out: [*]u16,
                a: abi.Hix2Qwen4VitGemmArgs,
            };
            const ctx = Ctx{ .vt = self.vt, .x = x, .w = w, .out = out, .a = a };
            self.pool.parallelFor(a.n_cols, 32, ctx, struct {
                fn work(c: Ctx, start: usize, end: usize) void {
                    c.vt.gemm_f16_row_range(c.x, c.w, c.out, null, c.a.m_rows, c.a.k_cols, c.a.ldx, c.a.ldo, start, end);
                }
            }.work);
            return;
        }
        const tmp_f32 = self.allocator.alloc(f32, @as(usize, a.m_rows) * a.n_cols) catch return error.OutOfMemory;
        defer self.allocator.free(tmp_f32);
        {
            const Ctx = struct {
                vt: *const cpu_isa.KernelVTable,
                x: [*]const u16,
                w: [*]const u16,
                tmp: [*]f32,
                a: abi.Hix2Qwen4VitGemmArgs,
            };
            const ctx = Ctx{ .vt = self.vt, .x = x, .w = w, .tmp = tmp_f32.ptr, .a = a };
            self.pool.parallelFor(a.n_cols, 32, ctx, struct {
                fn work(c: Ctx, start: usize, end: usize) void {
                    c.vt.gemm_f16_row_range(c.x, c.w, null, c.tmp, c.a.m_rows, c.a.k_cols, c.a.ldx, c.a.n_cols, start, end);
                }
            }.work);
        }
        const ECtx = struct {
            tmp: [*]const f32,
            out: [*]u16,
            resid: [*]const u16,
            bias: ?[*]const u16,
            a: abi.Hix2Qwen4VitGemmArgs,
        };
        const resid_va = if (a.resid_va != 0) a.resid_va else a.out_va;
        const ectx = ECtx{
            .tmp = tmp_f32.ptr,
            .out = out,
            .resid = ptrFromVa([*]const u16, resid_va),
            .bias = optPtrFromVa([*]const u16, a.bias_va),
            .a = a,
        };
        self.pool.parallelFor(a.m_rows, 4, ectx, struct {
            fn work(c: ECtx, start: usize, end: usize) void {
                const n: usize = c.a.n_cols;
                const ldo: usize = c.a.ldo;
                for (start..end) |r| {
                    const src = c.tmp + r * n;
                    const dst = c.out + r * ldo;
                    const res = c.resid + r * ldo;
                    for (0..n) |col| {
                        const v = src[col];
                        const vb = v + if (c.bias) |b| f16ToF32(b[col]) else 0.0;
                        const y: f32 = switch (c.a.epi) {
                            abi.HIX2_QWEN4_VIT_EPI_F16 => v,
                            abi.HIX2_QWEN4_VIT_EPI_F16_BIAS => vb,
                            abi.HIX2_QWEN4_VIT_EPI_F16_GELU_TANH => q4vGeluTanh(vb),
                            abi.HIX2_QWEN4_VIT_EPI_F16_GELU_EXACT => q4vGeluExact(vb),
                            else => f16ToF32(res[col]) + vb,
                        };
                        dst[col] = f32ToF16Bits(y);
                    }
                }
            }
        }.work);
    }

    fn opQwen4VitPosAdd(self: *CpuHal, a: abi.Hix2Qwen4VitPosAddArgs) void {
        const t_pf = a.grid_h * a.grid_w;
        const total = @as(usize, t_pf) * a.frames;
        if (total == 0 or a.grid_side == 0 or a.hidden_size == 0) return;
        const Ctx = struct {
            h: [*]u16,
            pe: [*]const u16,
            bias: ?[*]const u16,
            a: abi.Hix2Qwen4VitPosAddArgs,
            t_pf: u32,
        };
        const ctx = Ctx{
            .h = ptrFromVa([*]u16, a.h_io_va),
            .pe = ptrFromVa([*]const u16, a.pos_embed_va),
            .bias = optPtrFromVa([*]const u16, a.bias_va),
            .a = a,
            .t_pf = t_pf,
        };
        self.pool.parallelFor(total, 8, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const s: u32 = c.a.grid_side;
                const H: usize = c.a.hidden_size;
                for (start..end) |t_us| {
                    const t: u32 = @intCast(t_us);
                    const yx = q4vYx(t % c.t_pf, c.a.grid_w, c.a.merge_size);
                    const fy: f32 = if (c.a.grid_h > 1)
                        @as(f32, @floatFromInt(yx.y)) * @as(f32, @floatFromInt(s - 1)) / @as(f32, @floatFromInt(c.a.grid_h - 1))
                    else
                        0.0;
                    const fx: f32 = if (c.a.grid_w > 1)
                        @as(f32, @floatFromInt(yx.x)) * @as(f32, @floatFromInt(s - 1)) / @as(f32, @floatFromInt(c.a.grid_w - 1))
                    else
                        0.0;
                    const y0: u32 = @intFromFloat(fy);
                    const x0: u32 = @intFromFloat(fx);
                    const y1: u32 = if (y0 + 1 < s) y0 + 1 else s - 1;
                    const x1: u32 = if (x0 + 1 < s) x0 + 1 else s - 1;
                    const dy = fy - @as(f32, @floatFromInt(y0));
                    const dx = fx - @as(f32, @floatFromInt(x0));
                    const w00 = (1.0 - dy) * (1.0 - dx);
                    const w01 = (1.0 - dy) * dx;
                    const w10 = dy * (1.0 - dx);
                    const w11 = dy * dx;

                    const row = c.h + t_us * H;
                    const p00 = c.pe + (@as(usize, y0) * s + x0) * H;
                    const p01 = c.pe + (@as(usize, y0) * s + x1) * H;
                    const p10 = c.pe + (@as(usize, y1) * s + x0) * H;
                    const p11 = c.pe + (@as(usize, y1) * s + x1) * H;
                    for (0..H) |col| {
                        const pv = roundF16(w00 * f16ToF32(p00[col]) + w01 * f16ToF32(p01[col]) + w10 * f16ToF32(p10[col]) + w11 * f16ToF32(p11[col]));
                        const bv: f32 = if (c.bias) |b| f16ToF32(b[col]) else 0.0;
                        const patch_v = roundF16(f16ToF32(row[col]) + bv);
                        row[col] = f32ToF16Bits(patch_v + pv);
                    }
                }
            }
        }.work);
    }

    fn opQwen4VitQkvRope(self: *CpuHal, a: abi.Hix2Qwen4VitQkvRopeArgs) hal.Error!void {
        const total = @as(usize, a.tokens_per_frame) * a.frames;
        if (total == 0 or a.num_heads == 0 or a.head_dim == 0) return;
        if (a.head_dim > 128) return error.Unsupported;
        const Ctx = struct {
            qkv: [*]u16,
            a: abi.Hix2Qwen4VitQkvRopeArgs,
        };
        const ctx = Ctx{ .qkv = ptrFromVa([*]u16, a.qkv_io_va), .a = a };
        self.pool.parallelFor(total, 8, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                const hd: usize = c.a.head_dim;
                const half = hd / 2;
                const qtr = half / 2;
                var inv_freqs: [32]f32 = undefined;
                for (0..qtr) |k| {
                    inv_freqs[k] = 1.0 / std.math.pow(f32, c.a.rope_theta, @as(f32, @floatFromInt(2 * k)) / @as(f32, @floatFromInt(half)));
                }
                var cos_t: [64]f32 = undefined;
                var sin_t: [64]f32 = undefined;
                for (start..end) |tok_us| {
                    const tok: u32 = @intCast(tok_us);
                    const yx = q4vYx(tok % c.a.tokens_per_frame, c.a.grid_w, 2);
                    const py: f32 = @floatFromInt(yx.y);
                    const px: f32 = @floatFromInt(yx.x);
                    for (0..qtr) |k| {
                        const ay = py * inv_freqs[k];
                        cos_t[k] = @cos(ay);
                        sin_t[k] = @sin(ay);
                        const ax = px * inv_freqs[k];
                        cos_t[qtr + k] = @cos(ax);
                        sin_t[qtr + k] = @sin(ax);
                    }
                    const nh: usize = c.a.num_heads;
                    for (0..2) |qk| {
                        for (0..nh) |h| {
                            const p = c.qkv + ((tok_us * 3 + qk) * nh + h) * hd;
                            for (0..half) |d| {
                                const v0 = f16ToF32(p[d]);
                                const v1 = f16ToF32(p[d + half]);
                                p[d] = f32ToF16Bits(v0 * cos_t[d] - v1 * sin_t[d]);
                                p[d + half] = f32ToF16Bits(v1 * cos_t[d] + v0 * sin_t[d]);
                            }
                        }
                    }
                }
            }
        }.work);
    }

    fn opQwen4VitAttn(self: *CpuHal, a: abi.Hix2Qwen4VitAttnArgs) hal.Error!void {
        if (a.total_tokens == 0 or a.num_heads == 0 or a.head_dim == 0) return;
        if (a.head_dim > 128) return error.Unsupported;
        const cu_opt = optPtrFromVa([*]const u32, a.cu_seqlens_va);
        const n_segs: usize = if (cu_opt != null) a.num_segs else 1;
        if (n_segs == 0) return;
        const qkv = ptrFromVa([*]const u16, a.qkv_va);
        const out = ptrFromVa([*]u16, a.out_va);
        for (0..n_segs) |seg| {
            const seg_start: usize = if (cu_opt) |cu| cu[seg] else 0;
            const seg_end: usize = if (cu_opt) |cu| cu[seg + 1] else a.total_tokens;
            if (seg_end <= seg_start) continue;
            const T = seg_end - seg_start;
            const total = T * a.num_heads;
            const Ctx = struct {
                vt: *const cpu_isa.KernelVTable,
                qkv: [*]const u16,
                out: [*]u16,
                a: abi.Hix2Qwen4VitAttnArgs,
                seg_start: usize,
                T: usize,
            };
            const ctx = Ctx{ .vt = self.vt, .qkv = qkv, .out = out, .a = a, .seg_start = seg_start, .T = T };
            self.pool.parallelFor(total, 8, ctx, struct {
                fn work(c: Ctx, start: usize, end: usize) void {
                    const nh: usize = c.a.num_heads;
                    const hd: usize = c.a.head_dim;
                    const kv_stride = 3 * nh * hd;
                    var acc: [128]f32 = undefined;
                    for (start..end) |idx| {
                        const qi = idx / nh;
                        const h = idx % nh;
                        const q_ptr = c.qkv + ((c.seg_start + qi) * 3 * nh + h) * hd;
                        const k_base = c.qkv + ((c.seg_start * 3 + 1) * nh + h) * hd;
                        const v_base = c.qkv + ((c.seg_start * 3 + 2) * nh + h) * hd;
                        const out_ptr = c.out + ((c.seg_start + qi) * nh + h) * hd;
                        evalDenseHeadAttn(c.vt, q_ptr, k_base, v_base, kv_stride, kv_stride, 0, c.T, hd, c.a.scale, false, null, out_ptr, acc[0..hd]);
                    }
                }
            }.work);
        }
    }

    fn opQwen4EmbedInject(self: *CpuHal, a: abi.Hix2Qwen4EmbedInjectArgs) void {
        if (a.n_vis == 0 or a.hidden_size == 0) return;
        const Ctx = struct {
            x: [*]u16,
            vis: [*]const u16,
            pos: [*]const u32,
            h: usize,
        };
        const ctx = Ctx{
            .x = ptrFromVa([*]u16, a.x_io_va),
            .vis = ptrFromVa([*]const u16, a.vis_emb_va),
            .pos = ptrFromVa([*]const u32, a.dst_pos_va),
            .h = a.hidden_size,
        };
        self.pool.parallelFor(a.n_vis, 8, ctx, struct {
            fn work(c: Ctx, start: usize, end: usize) void {
                for (start..end) |i| {
                    const dst_row: usize = c.pos[i];
                    @memcpy(c.x[dst_row * c.h ..][0..c.h], c.vis[i * c.h ..][0..c.h]);
                }
            }
        }.work);
    }
};

// ---------------------------------------------------------------------------
// Host unit tests
// ---------------------------------------------------------------------------

test "CpuHal kernel registry covers all 53 symbols" {
    const required = [_][]const u8{
        "hix2_doorbell_ping",
        "hix2_fwht128_f16",
        "hix2_fwht128_scale_f16",
        "hix2_hi2_gemv_f16",
        "hix2_blit_copy",
        "hix2_blit_batch",
        "hix2_rms_norm_f32_to_f16",
        "hix2_dense_gemv_f16",
        "hix2_batched_dense_multi",
        "hix2_moe_weighted_accum_f32",
        "hix2_moe_weighted_sum_f32",
        "hix2_copy_f32",
        "hix2_copy_bytes_u32",
        "hix2_batch_copy_u32",
        "hix2_softcap_argmax_f32",
        "hix2_softcap_argmax_val_f32",
        "hix2_batched_softcap_argmax",
        "hix2_softcap_argmax_part_f32",
        "hix2_softcap_argmax_final_f32",
        "hix2_sample_logits_f32",
        "hix2_dense_gemm_128x128",
        "hix2_dense_gemm_64x128",
        "hix2_lfm3_embed_gather_f16",
        "hix2_lfm3_rmsnorm_f16",
        "hix2_lfm3_add_f16",
        "hix2_lfm3_layernorm_f16",
        "hix2_lfm3_bias_act_f16",
        "hix2_lfm3_swiglu_f16",
        "hix2_lfm3_short_conv_f16",
        "hix2_lfm3_qk_prep_f16",
        "hix2_lfm3_attn_split_f16",
        "hix2_lfm3_attn_combine_f16",
        "hix2_lfm3_attn_tiled_f16",
        "hix2_lfm3_vconv_f16",
        "hix2_lfm3_vqk_prep_f16",
        "hix2_lfm3_vattn_f16",
        "hix2_lfm3_nv12_to_rgb",
        "hix2_lfm3_resize_h",
        "hix2_lfm3_resize_v_patchify",
        "hix2_lfm3_mel_f16",
        "hix2_lfm3_ds_in_f16",
        "hix2_lfm3_ds_dw_f16",
        "hix2_lfm3_ds_flatten_f16",
        "hix2_lfm3_aqk_prep_f16",
        "hix2_lfm3_aattn_f16",
        "hix2_lfm3_depth_z_f16",
        "hix2_lfm3_codebook_sum_f16",
        "hix2_lfm3_repeat_rows_f16",
        "hix2_qwen4_vit_gemm_f16",
        "hix2_qwen4_vit_pos_add_f16",
        "hix2_qwen4_vit_qkv_rope_f16",
        "hix2_qwen4_vit_attn_f16",
        "hix2_qwen4_embed_inject_f16",
    };
    for (required) |sym| {
        try std.testing.expect(kernel_map.get(sym) != null);
    }
    try std.testing.expectEqual(@as(usize, 53), required.len);
}

test "CpuHal lifecycle, ping, fwht128, and lfm3 ops" {
    const allocator = std.testing.allocator;
    const cpu_hal = try CpuHal.create(allocator, .scalar, 2);
    const dev = cpu_hal.halHandle();
    defer dev.deinit();

    const topo = try dev.initDevices(&.{0});
    try std.testing.expectEqual(@as(u32, 1), topo.num_gpus);
    try std.testing.expectEqual(@as(u32, 0), topo.gpus[0].drm_render_minor);
    try std.testing.expectEqual(CPU_GFX_TARGET, topo.gpus[0].gfx_target);

    const mod = try dev.loadHsaco(0, &.{});
    const ping_k = try dev.getKernel(mod, "hix2_doorbell_ping");
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    const buf = try dev.allocMem(0, 4096, .host_pinned);
    defer dev.freeMem(buf);

    try dev.launchAndWait(q, ping_k, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, abi.Hix2PingArgs{ .out_va = buf.va, .val = 0xCAFE }, &sig, 1_000_000);
    var got_ping: u64 = 0;
    try dev.copyD2H(std.mem.asBytes(&got_ping), buf, 0);
    try std.testing.expectEqual(@as(u64, 0xCAFF), got_ping);
    try std.testing.expectError(error.KernelNotFound, dev.getKernel(mod, "nonexistent_kernel"));

    // Test add_f16 and bias_act_f16 (GELU)
    const add_k = try dev.getKernel(mod, "hix2_lfm3_add_f16");
    const bias_k = try dev.getKernel(mod, "hix2_lfm3_bias_act_f16");
    const a_buf = try dev.allocMem(0, 64, .device_cached);
    defer dev.freeMem(a_buf);
    const b_buf = try dev.allocMem(0, 64, .device_cached);
    defer dev.freeMem(b_buf);
    const o_buf = try dev.allocMem(0, 64, .device_cached);
    defer dev.freeMem(o_buf);

    const a_vals = [_]u16{ f32ToF16Bits(1.5), f32ToF16Bits(-2.0), f32ToF16Bits(0.25), f32ToF16Bits(3.0) };
    const b_vals = [_]u16{ f32ToF16Bits(0.5), f32ToF16Bits(1.0), f32ToF16Bits(0.75), f32ToF16Bits(-1.0) };
    try dev.copyH2D(a_buf, 0, std.mem.sliceAsBytes(&a_vals));
    try dev.copyH2D(b_buf, 0, std.mem.sliceAsBytes(&b_vals));

    try dev.launchAndWait(q, add_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, abi.Hix2Lfm3AddArgs{
        .a_va = a_buf.va,
        .b_va = b_buf.va,
        .out_va = o_buf.va,
        .n = 4,
    }, &sig, 1_000_000);
    var got_add: [4]u16 = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&got_add), o_buf, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), f16ToF32(got_add[0]), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), f16ToF32(got_add[1]), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), f16ToF32(got_add[2]), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), f16ToF32(got_add[3]), 1e-3);

    try dev.launchAndWait(q, bias_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, abi.Hix2Lfm3BiasActArgs{
        .x_va = o_buf.va,
        .bias_va = b_buf.va,
        .out_va = o_buf.va,
        .n = 4,
        .width = 4,
        .act = 1,
    }, &sig, 1_000_000);
    var got_gelu: [4]u16 = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&got_gelu), o_buf, 0);
    // (2.0 + 0.5) = 2.5 -> GELU(2.5) ~ 2.484
    try std.testing.expectApproxEqAbs(@as(f32, 2.484), f16ToF32(got_gelu[0]), 5e-3);
}

test "CpuHal fwht128, hi2_gemv, dense_gemm, and graph replay" {
    const allocator = std.testing.allocator;
    const cpu_hal = try CpuHal.create(allocator, .scalar, 2);
    const dev = cpu_hal.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const mod = try dev.loadHsaco(0, &.{});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    // 1. FWHT128 vs f64 reference
    {
        const fwht_k = try dev.getKernel(mod, "hix2_fwht128_f16");
        const n: usize = 256;
        const col_off: u32 = 384;
        var x_h: [n]u16 = undefined;
        var y_ref: [n]f64 = undefined;
        for (0..n) |i| {
            const v = @sin(@as(f64, @floatFromInt(i)) * 0.137) * 1.5;
            x_h[i] = f32ToF16Bits(@floatCast(v));
        }
        const x_b = try dev.allocMem(0, n * 2, .device_cached);
        defer dev.freeMem(x_b);
        const y_b = try dev.allocMem(0, n * 2, .device_cached);
        defer dev.freeMem(y_b);
        try dev.copyH2D(x_b, 0, std.mem.sliceAsBytes(&x_h));
        try dev.launchAndWait(q, fwht_k, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, abi.Hix2Fwht128Args{
            .x_va = x_b.va,
            .y_va = y_b.va,
            .num_tiles = 2,
            .col_off = col_off,
            .seed = 0x12345678,
            .pad = 0,
        }, &sig, 1_000_000);
        var y_got: [n]u16 = undefined;
        try dev.copyD2H(std.mem.sliceAsBytes(&y_got), y_b, 0);

        for (0..2) |t| {
            var buf: [128]f64 = undefined;
            for (0..128) |j| {
                const s: f64 = if ((pwSbit(0x12345678, col_off + @as(u32, @intCast(t * 128 + j)))) != 0) -1.0 else 1.0;
                buf[j] = @as(f64, @floatCast(@as(f16, @bitCast(x_h[t * 128 + j])))) * s;
            }
            var step: usize = 1;
            while (step < 128) : (step <<= 1) {
                var i: usize = 0;
                while (i < 128) : (i += step * 2) {
                    for (0..step) |k| {
                        const a = buf[i + k];
                        const b = buf[i + k + step];
                        buf[i + k] = a + b;
                        buf[i + k + step] = a - b;
                    }
                }
            }
            for (0..128) |j| y_ref[t * 128 + j] = buf[j] / @sqrt(128.0);
        }
        for (0..n) |i| {
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(y_ref[i])), f16ToF32(y_got[i]), 2e-3);
        }
    }

    // 2. Dense GEMM + Batched Dense Multi (FP16 + W8A16) + Graph Capture/Replay
    {
        const gemm_k = try dev.getKernel(mod, "hix2_dense_gemm_128x128");
        const multi_k = try dev.getKernel(mod, "hix2_batched_dense_multi");
        const M: usize = 3;
        const K: usize = 16;
        const N: usize = 4;
        var x_h: [M * K]u16 = undefined;
        var w_h: [N * K]u16 = undefined;
        for (0..x_h.len) |i| x_h[i] = f32ToF16Bits(@as(f32, @floatFromInt((i % 5) + 1)) * 0.25);
        for (0..w_h.len) |i| w_h[i] = f32ToF16Bits(@as(f32, @floatFromInt((i % 7) + 1)) * 0.125);

        const xb = try dev.allocMem(0, M * K * 2, .device_cached);
        defer dev.freeMem(xb);
        const wb = try dev.allocMem(0, N * K * 2, .device_cached);
        defer dev.freeMem(wb);
        const ob = try dev.allocMem(0, M * N * 4, .device_cached);
        defer dev.freeMem(ob);
        try dev.copyH2D(xb, 0, std.mem.sliceAsBytes(&x_h));
        try dev.copyH2D(wb, 0, std.mem.sliceAsBytes(&w_h));

        var g_args = std.mem.zeroes(abi.Hix2DenseGemmArgs);
        g_args.m_tokens = M;
        g_args.k_cols = K;
        g_args.n_seg = 1;
        g_args.seg[0] = .{ .x_va = xb.va, .w_va = wb.va, .out_va = ob.va, .g_begin = 0, .g_end = 1, .n_rows = N, .ldx = K, .ldo = N, .out_f32 = 1 };

        var graph = try hal.AqlGraph.init(allocator, dev, 0, 4096);
        defer graph.deinit();
        try dev.beginGraphCapture(q, &graph);
        try dev.launch(q, gemm_k, 1, 128, g_args, null);
        try dev.endGraphCapture(q);
        try dev.replayGraph(q, &graph, &sig);
        try dev.waitSignal(q, &sig, 1_000_000);

        var out_f32: [M * N]f32 = undefined;
        try dev.copyD2H(std.mem.sliceAsBytes(&out_f32), ob, 0);
        for (0..M) |m| {
            for (0..N) |n| {
                var ref: f32 = 0.0;
                for (0..K) |k| ref += f16ToF32(x_h[m * K + k]) * f16ToF32(w_h[n * K + k]);
                try std.testing.expectApproxEqAbs(ref, out_f32[m * N + n], 1e-4);
            }
        }

        // W8A16 path on batched_dense_multi
        var w_u8: [N * K]u8 = undefined;
        var w_sc: [N]f32 = .{ 0.5, 0.25, 1.0, -0.5 };
        for (0..w_u8.len) |i| w_u8[i] = @intCast(128 + @as(i32, @intCast(i % 9)) - 4);
        const wu8_b = try dev.allocMem(0, N * K, .device_cached);
        defer dev.freeMem(wu8_b);
        const wsc_b = try dev.allocMem(0, N * 4, .device_cached);
        defer dev.freeMem(wsc_b);
        try dev.copyH2D(wu8_b, 0, &w_u8);
        try dev.copyH2D(wsc_b, 0, std.mem.sliceAsBytes(&w_sc));

        var m_args = std.mem.zeroes(abi.Hix2BatchedDenseMultiArgs);
        m_args.num_segs = 1;
        m_args.m_batch = M;
        m_args.k_cols = K;
        m_args.segs[0] = .{ .x_va = xb.va, .w_va = wu8_b.va, .w_scale_va = wsc_b.va, .out_va = ob.va, .n_rows = N, .ldx = K, .ldo = N, .out_f32 = 1 };
        try dev.launchAndWait(q, multi_k, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, m_args, &sig, 1_000_000);
        try dev.copyD2H(std.mem.sliceAsBytes(&out_f32), ob, 0);
        for (0..M) |m| {
            for (0..N) |n| {
                var ref: f32 = 0.0;
                for (0..K) |k| ref += f16ToF32(x_h[m * K + k]) * (@as(f32, @floatFromInt(w_u8[n * K + k])) - 128.0);
                try std.testing.expectApproxEqAbs(ref * w_sc[n], out_f32[m * N + n], 1e-4);
            }
        }
    }
}

test "CpuHal lfm3 attention (qk_prep, split/combine, tiled) and short_conv" {
    const allocator = std.testing.allocator;
    const cpu_hal = try CpuHal.create(allocator, .scalar, 2);
    const dev = cpu_hal.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const mod = try dev.loadHsaco(0, &.{});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    const k_qk = try dev.getKernel(mod, "hix2_lfm3_qk_prep_f16");
    const k_split = try dev.getKernel(mod, "hix2_lfm3_attn_split_f16");
    const k_comb = try dev.getKernel(mod, "hix2_lfm3_attn_combine_f16");
    const k_tiled = try dev.getKernel(mod, "hix2_lfm3_attn_tiled_f16");
    const k_conv = try dev.getKernel(mod, "hix2_lfm3_short_conv_f16");

    // Verify split+combine == tiled for M=4, n_q=4, n_kv=2, hd=32
    const M: usize = 4;
    const n_q: usize = 4;
    const n_kv: usize = 2;
    const hd: usize = 32;
    const page: usize = 4;
    const bt_host = [_]i32{ 1, 0 }; // scrambled page table
    const q_b = try dev.allocMem(0, M * n_q * hd * 2, .device_cached);
    defer dev.freeMem(q_b);
    const k_b = try dev.allocMem(0, M * n_kv * hd * 2, .device_cached);
    defer dev.freeMem(k_b);
    const v_b = try dev.allocMem(0, M * n_kv * hd * 2, .device_cached);
    defer dev.freeMem(v_b);
    const qo_b = try dev.allocMem(0, M * n_q * hd * 2, .device_cached);
    defer dev.freeMem(qo_b);
    const kc_b = try dev.allocMem(0, 2 * page * n_kv * hd * 2, .device_cached);
    defer dev.freeMem(kc_b);
    const vc_b = try dev.allocMem(0, 2 * page * n_kv * hd * 2, .device_cached);
    defer dev.freeMem(vc_b);
    const qw_b = try dev.allocMem(0, hd * 2, .device_cached);
    defer dev.freeMem(qw_b);
    const kw_b = try dev.allocMem(0, hd * 2, .device_cached);
    defer dev.freeMem(kw_b);
    const gate_b = try dev.allocMem(0, M * n_q * 2, .device_cached);
    defer dev.freeMem(gate_b);
    const bt_b = try dev.allocMem(0, 64, .device_cached);
    defer dev.freeMem(bt_b);
    const part_b = try dev.allocMem(0, M * n_q * 2 * (hd + 2) * 4, .device_cached);
    defer dev.freeMem(part_b);
    const out1_b = try dev.allocMem(0, M * n_q * hd * 2, .device_cached);
    defer dev.freeMem(out1_b);
    const out2_b = try dev.allocMem(0, M * n_q * hd * 2, .device_cached);
    defer dev.freeMem(out2_b);

    var qh: [M * n_q * hd]u16 = undefined;
    var kh: [M * n_kv * hd]u16 = undefined;
    var vh: [M * n_kv * hd]u16 = undefined;
    var gh: [M * n_q]u16 = undefined;
    var wh: [hd]u16 = undefined;
    for (0..qh.len) |i| qh[i] = f32ToF16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.13) * 0.5);
    for (0..kh.len) |i| kh[i] = f32ToF16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.17) * 0.5);
    for (0..vh.len) |i| vh[i] = f32ToF16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.07) * 0.5);
    for (0..gh.len) |i| gh[i] = f32ToF16Bits(@as(f32, @floatFromInt(i)) * 0.1 - 0.5);
    for (0..wh.len) |i| wh[i] = f32ToF16Bits(1.0);
    try dev.copyH2D(q_b, 0, std.mem.sliceAsBytes(&qh));
    try dev.copyH2D(k_b, 0, std.mem.sliceAsBytes(&kh));
    try dev.copyH2D(v_b, 0, std.mem.sliceAsBytes(&vh));
    try dev.copyH2D(gate_b, 0, std.mem.sliceAsBytes(&gh));
    try dev.copyH2D(qw_b, 0, std.mem.sliceAsBytes(&wh));
    try dev.copyH2D(kw_b, 0, std.mem.sliceAsBytes(&wh));
    try dev.copyH2D(bt_b, 0, std.mem.sliceAsBytes(&bt_host));

    try dev.launchAndWait(q, k_qk, .{ M, n_q + 2 * n_kv, 1 }, .{ 32, 1, 1 }, 0, abi.Hix2Lfm3QkPrepArgs{
        .q_va = q_b.va,
        .k_va = k_b.va,
        .v_va = v_b.va,
        .q_norm_w_va = qw_b.va,
        .k_norm_w_va = kw_b.va,
        .q_out_va = qo_b.va,
        .k_cache_va = kc_b.va,
        .v_cache_va = vc_b.va,
        .block_table_va = bt_b.va,
        .page_size = page,
        .start_pos = 0,
        .n_q = n_q,
        .n_kv = n_kv,
        .head_dim = hd,
        .rope_angles = 8,
        .rope_theta = 10000.0,
        .eps = 1e-5,
        .desc_va = 0,
        .layer = 0,
        .pad = 0,
    }, &sig, 1_000_000);

    const attn_args = abi.Hix2Lfm3AttnArgs{
        .q_va = qo_b.va,
        .k_cache_va = kc_b.va,
        .v_cache_va = vc_b.va,
        .gate_va = gate_b.va,
        .out_va = out1_b.va,
        .block_table_va = bt_b.va,
        .partial_va = part_b.va,
        .page_size = page,
        .start_pos = 0,
        .n_q = n_q,
        .n_kv = n_kv,
        .head_dim = hd,
        .window = 0,
        .m_tokens = M,
        .n_splits = 2,
        .desc_va = 0,
        .layer = 0,
        .pad = 0,
    };
    try dev.submitKernel(q, k_split, .{ 2, n_kv, M }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&attn_args), null);
    try dev.submitKernel(q, k_comb, .{ M, n_q, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&attn_args), &sig);
    try dev.waitSignal(q, &sig, 1_000_000);

    var tiled_args = attn_args;
    tiled_args.out_va = out2_b.va;
    try dev.launchAndWait(q, k_tiled, .{ 1, n_kv, 1 }, .{ 128, 1, 1 }, 0, tiled_args, &sig, 1_000_000);

    var o1: [M * n_q * hd]u16 = undefined;
    var o2: [M * n_q * hd]u16 = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&o1), out1_b, 0);
    try dev.copyD2H(std.mem.sliceAsBytes(&o2), out2_b, 0);
    for (o1, o2) |a, b| {
        try std.testing.expectApproxEqAbs(f16ToF32(a), f16ToF32(b), 2e-3);
    }

    // ShortConv: verify prefill vs step-by-step decode match
    const H_c: usize = 8;
    const K_c: usize = 3;
    const M_c: usize = 3;
    var bcx_h: [M_c * 3 * H_c]u16 = undefined;
    var cw_h: [H_c * K_c]u16 = undefined;
    for (0..bcx_h.len) |i| bcx_h[i] = f32ToF16Bits(@sin(@as(f32, @floatFromInt(i)) * 0.21) * 0.5);
    for (0..cw_h.len) |i| cw_h[i] = f32ToF16Bits(@cos(@as(f32, @floatFromInt(i)) * 0.11) * 0.4);
    const bcx_b = try dev.allocMem(0, bcx_h.len * 2, .device_cached);
    defer dev.freeMem(bcx_b);
    const cw_b = try dev.allocMem(0, cw_h.len * 2, .device_cached);
    defer dev.freeMem(cw_b);
    const st1_b = try dev.allocMem(0, H_c * (K_c - 1) * 2, .device_cached);
    defer dev.freeMem(st1_b);
    const st2_b = try dev.allocMem(0, H_c * (K_c - 1) * 2, .device_cached);
    defer dev.freeMem(st2_b);
    const co1_b = try dev.allocMem(0, M_c * H_c * 2, .device_cached);
    defer dev.freeMem(co1_b);
    const co2_b = try dev.allocMem(0, M_c * H_c * 2, .device_cached);
    defer dev.freeMem(co2_b);
    try dev.copyH2D(bcx_b, 0, std.mem.sliceAsBytes(&bcx_h));
    try dev.copyH2D(cw_b, 0, std.mem.sliceAsBytes(&cw_h));

    try dev.launchAndWait(q, k_conv, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, abi.Hix2Lfm3ShortConvArgs{
        .bcx_va = bcx_b.va,
        .w_va = cw_b.va,
        .state_va = st1_b.va,
        .out_va = co1_b.va,
        .hidden = H_c,
        .m_tokens = M_c,
        .ksize = K_c,
        .update_state = 1,
        .desc_va = 0,
        .layer = 0,
        .pad = 0,
    }, &sig, 1_000_000);

    for (0..M_c) |t| {
        try dev.launchAndWait(q, k_conv, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, abi.Hix2Lfm3ShortConvArgs{
            .bcx_va = bcx_b.va + t * 3 * H_c * 2,
            .w_va = cw_b.va,
            .state_va = st2_b.va,
            .out_va = co2_b.va + t * H_c * 2,
            .hidden = H_c,
            .m_tokens = 1,
            .ksize = K_c,
            .update_state = 1,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        }, &sig, 1_000_000);
    }
    var co1: [M_c * H_c]u16 = undefined;
    var co2: [M_c * H_c]u16 = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&co1), co1_b, 0);
    try dev.copyD2H(std.mem.sliceAsBytes(&co2), co2_b, 0);
    try std.testing.expectEqualSlices(u16, &co1, &co2);
}

test "CpuHal sampling, argmax, blit, and audio/vision smoke" {
    const allocator = std.testing.allocator;
    const cpu_hal = try CpuHal.create(allocator, .scalar, 2);
    const dev = cpu_hal.halHandle();
    defer dev.deinit();
    _ = try dev.initDevices(&.{0});
    const mod = try dev.loadHsaco(0, &.{});
    const q = try dev.createQueue(0, .high);
    defer dev.destroyQueue(q);
    var sig = try dev.allocSignal(0);
    defer dev.freeSignal(0, sig);

    // Argmax + sampling
    const k_arg = try dev.getKernel(mod, "hix2_softcap_argmax_f32");
    const k_samp = try dev.getKernel(mod, "hix2_sample_logits_f32");
    const lg_b = try dev.allocMem(0, 64, .device_cached);
    defer dev.freeMem(lg_b);
    const tok_b = try dev.allocMem(0, 64, .device_cached);
    defer dev.freeMem(tok_b);

    const lg_vals = [_]f32{ 1.0, 4.0, 2.5, 4.0, -1.0, 0.0, 3.0, 2.0 };
    try dev.copyH2D(lg_b, 0, std.mem.sliceAsBytes(&lg_vals));
    try dev.launchAndWait(q, k_arg, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, abi.Hix2SoftcapArgmaxArgs{
        .logits_va = lg_b.va,
        .out_tok_va = tok_b.va,
        .vocab_size = lg_vals.len,
        .softcap = 0.0,
    }, &sig, 1_000_000);
    var tok: u32 = 999;
    try dev.copyD2H(std.mem.asBytes(&tok), tok_b, 0);
    try std.testing.expectEqual(@as(u32, 1), tok); // smallest-index tie-break

    try dev.launchAndWait(q, k_samp, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, abi.Hix2SampleLogitsArgs{
        .logits_va = lg_b.va,
        .out_tok_va = tok_b.va,
        .vocab_size = lg_vals.len,
        .top_k = 3,
        .softcap = 10.0,
        .temperature = 0.8,
        .top_p = 0.9,
        .rand_u01 = 0.1,
    }, &sig, 1_000_000);
    try dev.copyD2H(std.mem.asBytes(&tok), tok_b, 0);
    try std.testing.expect(tok == 1 or tok == 3 or tok == 6);

    // Repeat rows + codebook sum
    const k_rep = try dev.getKernel(mod, "hix2_lfm3_repeat_rows_f16");
    const k_cbs = try dev.getKernel(mod, "hix2_lfm3_codebook_sum_f16");
    const in_b = try dev.allocMem(0, 128, .device_cached);
    defer dev.freeMem(in_b);
    const out_b = try dev.allocMem(0, 128, .device_cached);
    defer dev.freeMem(out_b);
    const codes_b = try dev.allocMem(0, 64, .device_cached);
    defer dev.freeMem(codes_b);
    const in_h = [_]u16{ f32ToF16Bits(1.0), f32ToF16Bits(2.0), f32ToF16Bits(3.0), f32ToF16Bits(4.0) };
    try dev.copyH2D(in_b, 0, std.mem.sliceAsBytes(&in_h));
    try dev.launchAndWait(q, k_rep, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, abi.Hix2Lfm3RepeatRowsArgs{
        .in_va = in_b.va,
        .out_va = out_b.va,
        .rows = 2,
        .cols = 2,
        .rep = 2,
        .pad = 0,
    }, &sig, 1_000_000);
    var rep_out: [8]u16 = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&rep_out), out_b, 0);
    try std.testing.expectEqualSlices(u16, &.{ in_h[0], in_h[1], in_h[0], in_h[1], in_h[2], in_h[3], in_h[2], in_h[3] }, &rep_out);

    const codes_h = [_]i32{ 1, 0 };
    try dev.copyH2D(codes_b, 0, std.mem.sliceAsBytes(&codes_h));
    // table [n=2][vocab=2][hidden=1]: cb0=[10, 1], cb1=[2, 20] -> codes[1, 0] => 1 + 2 = 3
    const tab_h = [_]u16{ f32ToF16Bits(10.0), f32ToF16Bits(1.0), f32ToF16Bits(2.0), f32ToF16Bits(20.0) };
    try dev.copyH2D(in_b, 0, std.mem.sliceAsBytes(&tab_h));
    try dev.launchAndWait(q, k_cbs, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, abi.Hix2Lfm3CodebookSumArgs{
        .table_va = in_b.va,
        .codes_va = codes_b.va,
        .out_va = out_b.va,
        .hidden = 1,
        .n = 2,
        .vocab = 2,
        .pad = 0,
    }, &sig, 1_000_000);
    var sum_out: u16 = 0;
    try dev.copyD2H(std.mem.asBytes(&sum_out), out_b, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), f16ToF32(sum_out), 1e-3);

    // NV12 gray -> RGB + ResizeH + ResizeVPatchify smoke
    const k_nv12 = try dev.getKernel(mod, "hix2_lfm3_nv12_to_rgb");
    const k_rh = try dev.getKernel(mod, "hix2_lfm3_resize_h");
    const k_rv = try dev.getKernel(mod, "hix2_lfm3_resize_v_patchify");
    const y_b = try dev.allocMem(0, 32 * 32, .device_cached);
    defer dev.freeMem(y_b);
    const rgb_b = try dev.allocMem(0, 32 * 32 * 3, .device_cached);
    defer dev.freeMem(rgb_b);
    const mid_b = try dev.allocMem(0, 32 * 32 * 3, .device_cached);
    defer dev.freeMem(mid_b);
    const px_b = try dev.allocMem(0, 4 * 1536 * 2, .device_cached);
    defer dev.freeMem(px_b);
    const y_host: [32 * 32]u8 = @splat(255);
    try dev.copyH2D(y_b, 0, &y_host);
    try dev.launchAndWait(q, k_nv12, .{ 4, 1, 1 }, .{ 256, 1, 1 }, 0, abi.Hix2Lfm3Nv12ToRgbArgs{
        .y_va = y_b.va,
        .uv_va = 0,
        .rgb_va = rgb_b.va,
        .width = 32,
        .height = 32,
        .y_pitch = 32,
        .uv_pitch = 32,
        .is_gray = 1,
        .pad = 0,
    }, &sig, 1_000_000);
    try dev.launchAndWait(q, k_rh, .{ 8, 1, 1 }, .{ 128, 1, 1 }, 0, abi.Hix2Lfm3ResizeArgs{
        .src_va = rgb_b.va,
        .dst_va = mid_b.va,
        .in_w = 32,
        .in_h = 32,
        .out_w = 32,
        .out_h = 32,
        .t_mode = 0,
        .pad = 0,
    }, &sig, 1_000_000);
    try dev.launchAndWait(q, k_rv, .{ 8, 1, 1 }, .{ 128, 1, 1 }, 0, abi.Hix2Lfm3ResizeArgs{
        .src_va = mid_b.va,
        .dst_va = px_b.va,
        .in_w = 32,
        .in_h = 32,
        .out_w = 32,
        .out_h = 32,
        .t_mode = 0,
        .pad = 0,
    }, &sig, 1_000_000);
    var px_out: [4 * 1536]u16 = undefined;
    try dev.copyD2H(std.mem.sliceAsBytes(&px_out), px_b, 0);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), f16ToF32(px_out[0]), 2e-3);
}
