// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! V620 (gfx1030) rocmless quantizer backend.
//!
//! Device setup, HSACO loading, and kernel submission go through hix2's direct
//! KFD/AQL HAL (`src/hal/kfd_aql.zig`) and HSACO ELF parser/loader
//! (`src/hal/elf_hsaco.zig`). There is no ROCm runtime, no HIP runtime, no
//! PyTorch, and no rocBLAS. The quantizer kernels are compiled offline to
//! `.hsaco` files and launched with raw AQL packets.
//!
//! Build wiring expected by the containing module (module names match the
//! repository file stems used by the other quantizer modules):
//!   `kfd_aql`  -> `src/hal/kfd_aql.zig`
//!                 (needs the same `build_options.gpu_arches` and anonymous
//!                  `blit_copy_rdna2_hsaco` / `blit_copy_rdna3_hsaco` imports
//!                  that the root `build.zig` provides for `KfdAql`)
//!   `elf_hsaco` -> `src/hal/elf_hsaco.zig`
//!
//! `KfdAql.halHandle()` returns `hal.DeviceHAL` from the `hal.zig` instance
//! that lives inside the `kfd_aql` module, so this file derives its HAL type
//! aliases from that return type instead of importing a second `hal.zig`
//! module copy (which would produce nominal type mismatches).

const std = @import("std");
const kfd_aql = @import("kfd_aql");
const elf_hsaco = kfd_aql.elf_hsaco;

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

/// `hal.DeviceHAL` from hix2's KFD/AQL HAL module instance.
pub const HalDevice = fnReturn(kfd_aql.KfdAql.halHandle);
pub const GpuBuf = errorPayload(fnReturn(HalDevice.allocMem));
pub const ModuleHandle = errorPayload(fnReturn(HalDevice.loadHsaco));
pub const KernelDesc = errorPayload(fnReturn(HalDevice.getKernel));
pub const QueueHandle = errorPayload(fnReturn(HalDevice.createQueue));
pub const Signal = errorPayload(fnReturn(HalDevice.allocSignal));
pub const TopologyInfo = errorPayload(fnReturn(HalDevice.initDevices));
pub const MemKind = fnParam(HalDevice.allocMem, 3);
pub const QueuePriority = fnParam(HalDevice.createQueue, 2);

pub const FWHT_KERNEL_NAME: [:0]const u8 = "kir_hip_fwht128";
pub const VITERBI_KERNEL_NAME: [:0]const u8 = "kir_hip_viterbi_u24_k2p5";
pub const FWHT_HSACO_FILE: []const u8 = "fwht128.hsaco";
pub const VITERBI_HSACO_FILE: []const u8 = "viterbi_u24_k2p5.hsaco";

pub const FWHT_TILE_ELEMS: u32 = 128;
pub const FWHT_THREADS: u32 = 128;
pub const VITERBI_TILE_ELEMS: u32 = 256;
pub const VITERBI_WORDS_PER_TILE: u32 = 20;
pub const VITERBI_THREADS: u32 = 256;

pub const FWHT_F32_BYTES_PER_TILE: usize = @as(usize, FWHT_TILE_ELEMS) * @sizeOf(f32);
pub const VITERBI_SRC_BYTES_PER_TILE: usize = @as(usize, VITERBI_TILE_ELEMS) * @sizeOf(f32);
pub const VITERBI_QOUT_BYTES_PER_TILE: usize = @as(usize, VITERBI_TILE_ELEMS) * @sizeOf(i8);
pub const VITERBI_WORDS_BYTES_PER_TILE: usize = @as(usize, VITERBI_WORDS_PER_TILE) * @sizeOf(u32);

/// HI2 column sign-flip constants from `abi/common/hix2_quant_abi.h`.
pub const HIX2_SEED_COL: u32 = 0x12345678;
pub const HIX2_HASH_MUL: u32 = 2654435761;

/// Default completion wait used by synchronous dispatches.
pub const DEFAULT_TIMEOUT_NS: u64 = 10_000_000_000;
pub const MAX_HSACO_BYTES: usize = 64 * 1024 * 1024;

// Kernel argument layouts must stay byte-for-byte identical to the structs at
// the top of `kernels/hip/quant/fwht128.hip` and
// `kernels/hip/quant/viterbi_u24_k2p5.hip`.
const FwhtKernelArgs = extern struct {
    src_va: u64,
    dst_va: u64,
    num_tiles: u32,
    col_off: u32,
    seed: u32,
    pad: u32 = 0,
};

const ViterbiKernelArgs = extern struct {
    src_va: u64,
    qout_va: u64,
    words_va: u64,
    num_tiles: u32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(FwhtKernelArgs) != 32) @compileError("FwhtKernelArgs must be 32 bytes");
    if (@offsetOf(FwhtKernelArgs, "src_va") != 0) @compileError("FwhtKernelArgs.src_va offset");
    if (@offsetOf(FwhtKernelArgs, "dst_va") != 8) @compileError("FwhtKernelArgs.dst_va offset");
    if (@offsetOf(FwhtKernelArgs, "num_tiles") != 16) @compileError("FwhtKernelArgs.num_tiles offset");
    if (@offsetOf(FwhtKernelArgs, "col_off") != 20) @compileError("FwhtKernelArgs.col_off offset");
    if (@offsetOf(FwhtKernelArgs, "seed") != 24) @compileError("FwhtKernelArgs.seed offset");
    if (@sizeOf(ViterbiKernelArgs) != 32) @compileError("ViterbiKernelArgs must be 32 bytes");
    if (@offsetOf(ViterbiKernelArgs, "src_va") != 0) @compileError("ViterbiKernelArgs.src_va offset");
    if (@offsetOf(ViterbiKernelArgs, "qout_va") != 8) @compileError("ViterbiKernelArgs.qout_va offset");
    if (@offsetOf(ViterbiKernelArgs, "words_va") != 16) @compileError("ViterbiKernelArgs.words_va offset");
    if (@offsetOf(ViterbiKernelArgs, "num_tiles") != 24) @compileError("ViterbiKernelArgs.num_tiles offset");
}

pub const InitOptions = struct {
    /// Physical discovered GPU index passed to `initDevices`.
    gpu_index: u32 = 0,
    /// Optional gfx target filter, defaulting to `"gfx1030"` for V620 so
    /// non-V620 nodes (e.g. W7800 gfx1100) are never enumerated or touched.
    arch_filter: ?[]const u8 = "gfx1030",
    priority: QueuePriority = .high,
};

/// Result of loading one HSACO ELF through hix2's loader.
/// Known quantizer kernels found in the ELF are resolved and bound to the
/// backend for subsequent `dispatchFwht` / `dispatchViterbi` calls.
pub const LoadedModule = struct {
    module: ModuleHandle,
    fwht: ?KernelDesc = null,
    viterbi: ?KernelDesc = null,
};

/// Options for `dispatchFwht`.
///
/// Buffer layout (matches `kernels/metal/quant/fwht128.metal` and
/// `kernels/hip/quant/fwht128.hip`):
///   `src_va`: contiguous F32 `[num_tiles * 128]` (row-major, 128-wide tiles).
///   `dst_va`: contiguous F32 `[num_tiles * 128]`; may alias `src_va`.
/// Each tile applies column signs
/// `h = (seed ^ (col_off + index)) * 2654435761`, sign = `(h >> 31) ? -1 : 1`,
/// then an unnormalized FWHT-128 scaled by `1/sqrt(128)`.
/// Metal constants correspond to `col_off = 0`, `seed = 0x12345678`.
pub const FwhtDispatch = struct {
    src_va: u64,
    dst_va: u64,
    num_tiles: u32,
    col_off: u32 = 0,
    seed: u32 = HIX2_SEED_COL,
    timeout_ns: u64 = DEFAULT_TIMEOUT_NS,
};

/// Options for `dispatchViterbi`.
///
/// Buffer layout (matches `kernels/metal/quant/viterbi_u24_k2p5.metal` and
/// `kernels/hip/quant/viterbi_u24_k2p5.hip`):
///   `src_va`:   contiguous F32 `[num_tiles * 256]` (one 16x16 tile each).
///   `qout_va`:  contiguous i8 `[num_tiles * 256]`, clipped to [-127, 127].
///   `words_va`: contiguous u32 `[num_tiles * 20]`, 10-bit steps MSB-first;
///               `words[t][0]` bit 31 is the first stream bit of tile `t`.
/// One 256-thread workgroup per tile runs the top-64 tail-biting u24 Viterbi.
pub const ViterbiDispatch = struct {
    src_va: u64,
    qout_va: u64,
    words_va: u64,
    num_tiles: u32,
    timeout_ns: u64 = DEFAULT_TIMEOUT_NS,
};

/// Options for `dispatchViterbiKernel`, used when a caller has already loaded
/// a specific ladder codec kernel (k2p5/k3/f1/generic HSACOs). The kernel ABI
/// and buffer layout are identical to `ViterbiDispatch`.
pub const ViterbiKernelDispatch = struct {
    kernel: KernelDesc,
    threads_per_block: u32 = VITERBI_THREADS,
    src_va: u64,
    qout_va: u64,
    words_va: u64,
    num_tiles: u32,
    timeout_ns: u64 = DEFAULT_TIMEOUT_NS,
};

/// Shared KFD/AQL HAL handle managing 1..8 GPUs in a single process
/// (`/dev/kfd` is a singleton per process).
pub const DeviceGroup = struct {
    allocator: std.mem.Allocator,
    aql: *kfd_aql.KfdAql,
    device: HalDevice,
    topo: TopologyInfo,
    gpu_count: u32,

    pub fn init(
        allocator: std.mem.Allocator,
        gpu_indices: []const u32,
        arch_filter: ?[]const u8,
    ) !DeviceGroup {
        if (gpu_indices.len == 0 or gpu_indices.len > 8) return error.InvalidGpu;
        const aql = try kfd_aql.KfdAql.createWithArch(allocator, arch_filter orelse "gfx1030");
        const device = aql.halHandle();
        errdefer device.deinit();

        const topo = try device.initDevices(gpu_indices);
        if (topo.num_gpus != gpu_indices.len) return error.InvalidGpu;
        return .{
            .allocator = allocator,
            .aql = aql,
            .device = device,
            .topo = topo,
            .gpu_count = @intCast(gpu_indices.len),
        };
    }

    pub fn deinit(self: *DeviceGroup) void {
        self.device.deinit();
        self.* = undefined;
    }
};

/// KFD/AQL backed quantizer on a single V620-class GPU.
///
/// The backend owns one AQL dispatch queue and one completion signal.
/// When created via `init`, it also owns the underlying `KfdAql` device handle;
/// when created via `initOnGroup`, it borrows the shared `DeviceGroup`.
/// Dispatch methods are synchronous (submit + wait) and therefore serialize on
/// that signal; callers must not invoke two dispatches concurrently on the same
/// backend instance.
pub const Backend = struct {
    allocator: std.mem.Allocator,
    aql: *kfd_aql.KfdAql,
    device: HalDevice,
    topo: TopologyInfo,
    dev_idx: u32,
    queue: QueueHandle,
    signal: Signal,
    owns_device: bool = true,
    fwht_kernel: ?KernelDesc = null,
    viterbi_kernel: ?KernelDesc = null,

    /// Opens `/dev/kfd` + render node through `KfdAql`, initializes the
    /// selected GPU, creates the dispatch queue, and allocates its completion
    /// signal. No HSACO is loaded here; call `loadHsaco` / `loadKernelsFromDir`.
    pub fn init(allocator: std.mem.Allocator, opts: InitOptions) !Backend {
        const aql = try kfd_aql.KfdAql.createWithArch(allocator, opts.arch_filter orelse "gfx1030");
        const device = aql.halHandle();
        errdefer device.deinit();

        const gpu_list = [_]u32{opts.gpu_index};
        const topo = try device.initDevices(&gpu_list);
        if (topo.num_gpus != 1) return error.InvalidGpu;

        const queue = try device.createQueue(0, opts.priority);
        errdefer device.destroyQueue(queue);

        const signal = try device.allocSignal(0);
        errdefer device.freeSignal(0, signal);

        return .{
            .allocator = allocator,
            .aql = aql,
            .device = device,
            .topo = topo,
            .dev_idx = 0,
            .queue = queue,
            .signal = signal,
            .owns_device = true,
        };
    }

    /// Creates an independent AQL queue and completion signal on GPU `dev_idx`
    /// of an already-initialized shared `DeviceGroup`.
    pub fn initOnGroup(
        group: *const DeviceGroup,
        dev_idx: u32,
        priority: QueuePriority,
    ) !Backend {
        if (dev_idx >= group.gpu_count) return error.InvalidGpu;

        const queue = try group.device.createQueue(dev_idx, priority);
        errdefer group.device.destroyQueue(queue);

        const signal = try group.device.allocSignal(dev_idx);
        errdefer group.device.freeSignal(dev_idx, signal);

        return .{
            .allocator = group.allocator,
            .aql = group.aql,
            .device = group.device,
            .topo = group.topo,
            .dev_idx = dev_idx,
            .queue = queue,
            .signal = signal,
            .owns_device = false,
        };
    }

    /// Releases the signal, queue, and (if owned) loaded modules and KFD device.
    pub fn deinit(self: *Backend) void {
        self.device.freeSignal(self.dev_idx, self.signal);
        self.device.destroyQueue(self.queue);
        if (self.owns_device) self.device.deinit();
    }

    /// Underlying hix2 HAL device handle (for advanced callers that need
    /// additional `DeviceHAL` operations such as peer mappings).
    pub fn halDevice(self: *const Backend) HalDevice {
        return self.device;
    }

    pub fn allocMem(self: *Backend, bytes: usize, kind: MemKind) !GpuBuf {
        return self.device.allocMem(self.dev_idx, bytes, kind);
    }

    pub fn freeMem(self: *Backend, buf: GpuBuf) void {
        self.device.freeMem(buf);
    }

    pub fn copyH2D(self: *Backend, buf: GpuBuf, offset: usize, src: []const u8) !void {
        return self.device.copyH2D(buf, offset, src);
    }

    pub fn copyD2H(self: *Backend, buf: GpuBuf, offset: usize, dst: []u8) !void {
        return self.device.copyD2H(dst, buf, offset);
    }

    /// Validates an HSACO ELF with hix2's `elf_hsaco.parseHsaco`, uploads it
    /// through `KfdAql.loadHsaco`, and binds any known quantizer kernels:
    /// `kir_hip_fwht128` and/or `kir_hip_viterbi_u24_k2p5`.
    ///
    /// Known kernels must be wave32 and use zero scratch
    /// (`private_segment_fixed_size == 0`) per the repository kernel invariant.
    pub fn loadHsaco(self: *Backend, elf_bytes: []const u8) !LoadedModule {
        var parsed = elf_hsaco.parseHsaco(self.allocator, elf_bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidElf,
        };
        defer parsed.deinit(self.allocator);

        var has_fwht = false;
        var has_viterbi = false;
        for (parsed.kernels) |k| {
            const is_fwht = std.mem.eql(u8, k.name, FWHT_KERNEL_NAME);
            const is_viterbi = std.mem.eql(u8, k.name, VITERBI_KERNEL_NAME);
            if (!is_fwht and !is_viterbi) continue;
            if (k.wavefront_size != 32) return error.UnsupportedWavefront;
            if (k.private_segment_fixed_size != 0) return error.ScratchNotZero;
            if (is_fwht) has_fwht = true;
            if (is_viterbi) has_viterbi = true;
        }

        const module = try self.device.loadHsaco(self.dev_idx, elf_bytes);
        const fwht_desc: ?KernelDesc = if (has_fwht)
            try self.device.getKernel(module, FWHT_KERNEL_NAME)
        else
            null;
        const viterbi_desc: ?KernelDesc = if (has_viterbi)
            try self.device.getKernel(module, VITERBI_KERNEL_NAME)
        else
            null;

        if (fwht_desc) |k| self.fwht_kernel = k;
        if (viterbi_desc) |k| self.viterbi_kernel = k;

        return .{
            .module = module,
            .fwht = fwht_desc,
            .viterbi = viterbi_desc,
        };
    }

    /// Reads an explicit HSACO path and delegates to `loadHsaco`.
    pub fn loadHsacoFile(
        self: *Backend,
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
    ) !LoadedModule {
        const elf = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(MAX_HSACO_BYTES));
        defer allocator.free(elf);
        return self.loadHsaco(elf);
    }

    /// Loads the standard quantizer HSACO pair from `hsaco_dir` using
    /// `DeviceHAL.loadHsacoFile` (which resolves `<dir>/<gfx_arch>/<file>` and
    /// falls back to `<dir>/<file>`) and binds both kernels.
    pub fn loadKernelsFromDir(
        self: *Backend,
        allocator: std.mem.Allocator,
        io: std.Io,
        hsaco_dir: []const u8,
    ) !void {
        const fwht_mod = try self.device.loadHsacoFile(allocator, io, self.dev_idx, hsaco_dir, FWHT_HSACO_FILE);
        const viterbi_mod = try self.device.loadHsacoFile(allocator, io, self.dev_idx, hsaco_dir, VITERBI_HSACO_FILE);
        const fwht = try self.device.getKernel(fwht_mod, FWHT_KERNEL_NAME);
        const viterbi = try self.device.getKernel(viterbi_mod, VITERBI_KERNEL_NAME);
        self.fwht_kernel = fwht;
        self.viterbi_kernel = viterbi;
    }

    /// Dispatches the FWHT-128 kernel and waits for completion.
    /// `num_tiles == 0` is a no-op.
    pub fn dispatchFwht(self: *Backend, opts: FwhtDispatch) !void {
        if (opts.num_tiles == 0) return;
        const kernel = self.fwht_kernel orelse return error.KernelNotLoaded;
        const args = FwhtKernelArgs{
            .src_va = opts.src_va,
            .dst_va = opts.dst_va,
            .num_tiles = opts.num_tiles,
            .col_off = opts.col_off,
            .seed = opts.seed,
        };
        try self.device.submitKernel(
            self.queue,
            kernel,
            .{ opts.num_tiles, 1, 1 },
            .{ FWHT_THREADS, 1, 1 },
            0,
            std.mem.asBytes(&args),
            &self.signal,
        );
        try self.device.waitSignal(self.queue, &self.signal, opts.timeout_ns);
    }

    /// Dispatches a specific loaded Viterbi-layout kernel and waits for
    /// completion. `num_tiles == 0` is a no-op.
    pub fn dispatchViterbiKernel(self: *Backend, opts: ViterbiKernelDispatch) !void {
        if (opts.num_tiles == 0) return;
        if (opts.threads_per_block == 0) return error.LaunchBoundsMismatch;
        const args = ViterbiKernelArgs{
            .src_va = opts.src_va,
            .qout_va = opts.qout_va,
            .words_va = opts.words_va,
            .num_tiles = opts.num_tiles,
        };
        try self.device.submitKernel(
            self.queue,
            opts.kernel,
            .{ opts.num_tiles, 1, 1 },
            .{ opts.threads_per_block, 1, 1 },
            0,
            std.mem.asBytes(&args),
            &self.signal,
        );
        try self.device.waitSignal(self.queue, &self.signal, opts.timeout_ns);
    }

    /// Dispatches the u24_tri_k2p5 Viterbi kernel and waits for completion.
    /// `num_tiles == 0` is a no-op.
    pub fn dispatchViterbi(self: *Backend, opts: ViterbiDispatch) !void {
        if (opts.num_tiles == 0) return;
        const kernel = self.viterbi_kernel orelse return error.KernelNotLoaded;
        return self.dispatchViterbiKernel(.{
            .kernel = kernel,
            .threads_per_block = VITERBI_THREADS,
            .src_va = opts.src_va,
            .qout_va = opts.qout_va,
            .words_va = opts.words_va,
            .num_tiles = opts.num_tiles,
            .timeout_ns = opts.timeout_ns,
        });
    }
};
