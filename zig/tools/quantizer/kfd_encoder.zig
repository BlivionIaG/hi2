// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! KFD/AQL-backed `BatchEncoder` for the V620 (gfx1030) quantizer path.
//!
//! `KfdBatchRuntime` opens the GPU through the existing `kfd_backend.Backend`,
//! loads the offline-compiled `fwht128.hsaco` and Viterbi HSACOs with
//! `Backend.loadKernelsFromDir` plus `DeviceHAL.loadHsacoFile`, and keeps
//! reusable device buffers for one batch of 16x16 (256-float) target tiles.
//!
//! `hi2_v62` applies the FWHT-128 input rotation and row scaling on the CPU
//! before filling `BatchEncoder` targets (the same prepared-target contract the
//! Metal batch path uses). The batch callback therefore dispatches only the
//! Viterbi kernel; re-running FWHT-128 over the 16x16 tiles would double-rotate
//! and mix rows, changing the HI2 format semantics. Both `fwht128.hsaco` and
//! `viterbi_u24_k2p5.hsaco` are still loaded by `Backend.loadKernelsFromDir` so
//! the backend verifies the complete quantizer kernel pair. The runtime also
//! loads `preprocess_rows.hsaco` and exposes `preprocessRows` to run that
//! raw-row transform on the GPU; product wiring lives in `hi2_v62`.
//!
//! `kir_plan` supplies each codec's `(ks, nw, fine-bit)` geometry, dispatch
//! chunking (`tiles_per_dispatch`), and launch bounds; this file maps cid to the
//! matching compiled KFD kernel through the shared
//! `src/quantizer/kir_viterbi_codecs.inc` descriptor table. Every v6.2
//! fast/quality ladder codec 1.5-8.0 bpw is covered, plus legacy cids 2, 8,
//! 12; unknown cids are explicitly rejected.

const std = @import("std");
const kfd_backend = @import("kfd_backend");
const hi2_v62 = @import("hi2_v62");
const kir_plan = @import("kir_plan");

/// HI2 codec 2 (`u24_tri_k2p5`, ks=10, nw=20) keeps the original backend
/// kernel `kir_hip_viterbi_u24_k2p5`.
pub const KFD_CODEC_ID: u8 = 2;

const TARGET_ARCH_SPEC = kir_plan.specFor(.gfx1030);
const TILE_ELEMS: usize = @intCast(kir_plan.TILE_ELEMS);

const codecs = kir_plan.viterbi_codecs;
const PREPROCESS_HSACO_FILE: []const u8 = "preprocess_rows.hsaco";
const PREPROCESS_KERNEL_NAME: [:0]const u8 = "kir_hip_preprocess_rows";
/// Match kernels/hip/quant/preprocess_rows.hip and the gfx1030 KIR plan:
/// 256 threads = 8 waves; each wave handles one row.
const PREPROCESS_TILE_ELEMS: u32 = 128;
const PREPROCESS_THREADS: u32 = 256;
const PREPROCESS_ROWS_PER_BLOCK: u32 = 8;
const PREPROCESS_MIN_WAVES_PER_SIMD: u32 = 8;
const PREPROCESS_LDS_BYTES: u32 = 0;

const PreprocessRowsArgs = extern struct {
    src_va: u64 = 0,
    targets_va: u64 = 0,
    row_scale_va: u64 = 0,
    blk_scale_va: u64 = 0,
    rows: u32 = 0,
    cols: u32 = 0,
    blk_k: u32 = 0,
    sigma_c: f32 = 0,
};

comptime {
    if (@sizeOf(PreprocessRowsArgs) != 48) @compileError("PreprocessRowsArgs must be 48 bytes");
    if (@offsetOf(PreprocessRowsArgs, "src_va") != 0) @compileError("PreprocessRowsArgs.src_va offset");
    if (@offsetOf(PreprocessRowsArgs, "targets_va") != 8) @compileError("PreprocessRowsArgs.targets_va offset");
    if (@offsetOf(PreprocessRowsArgs, "row_scale_va") != 16) @compileError("PreprocessRowsArgs.row_scale_va offset");
    if (@offsetOf(PreprocessRowsArgs, "blk_scale_va") != 24) @compileError("PreprocessRowsArgs.blk_scale_va offset");
    if (@offsetOf(PreprocessRowsArgs, "rows") != 32) @compileError("PreprocessRowsArgs.rows offset");
    if (@offsetOf(PreprocessRowsArgs, "cols") != 36) @compileError("PreprocessRowsArgs.cols offset");
    if (@offsetOf(PreprocessRowsArgs, "blk_k") != 40) @compileError("PreprocessRowsArgs.blk_k offset");
    if (@offsetOf(PreprocessRowsArgs, "sigma_c") != 44) @compileError("PreprocessRowsArgs.sigma_c offset");

    if (TARGET_ARCH_SPEC.wave_size != 32) @compileError("preprocess_rows requires wave32");
    if (PREPROCESS_THREADS % TARGET_ARCH_SPEC.wave_size != 0)
        @compileError("preprocess_rows block must be whole waves");
    if (PREPROCESS_THREADS / TARGET_ARCH_SPEC.wave_size != PREPROCESS_ROWS_PER_BLOCK)
        @compileError("preprocess_rows wave/row mapping mismatch");
    if (PREPROCESS_LDS_BYTES > TARGET_ARCH_SPEC.lds_per_cu_bytes)
        @compileError("preprocess_rows LDS exceeds target budget");
    const preprocess_probe = kir_plan.planEncode(
        TARGET_ARCH_SPEC,
        KFD_CODEC_ID,
        kir_plan.TILE_H,
        kir_plan.TILE_W * 8,
    ) catch @compileError("preprocess_rows planner probe failed");
    if (preprocess_probe.launch_bounds.threads_per_block != PREPROCESS_THREADS)
        @compileError("preprocess_rows threads drift from KIR planner");
    if (preprocess_probe.launch_bounds.min_waves_per_simd != PREPROCESS_MIN_WAVES_PER_SIMD)
        @compileError("preprocess_rows occupancy drift from KIR planner");
}

fn checkKernelDescriptor(kernel: kfd_backend.KernelDesc) !kfd_backend.KernelDesc {
    if (kernel.wavefront_size != TARGET_ARCH_SPEC.wave_size) return error.UnsupportedWavefront;
    if (kernel.private_segment_size != 0) return error.ScratchNotZero;
    if (kernel.group_segment_size > TARGET_ARCH_SPEC.lds_per_cu_bytes) return error.LdsBudgetExceeded;
    return kernel;
}

fn checkPreprocessKernelDescriptor(kernel: kfd_backend.KernelDesc) !kfd_backend.KernelDesc {
    const checked = try checkKernelDescriptor(kernel);
    if (checked.group_segment_size > PREPROCESS_LDS_BYTES) return error.LdsBudgetExceeded;
    return checked;
}

fn loadCheckedKernel(
    backend: *kfd_backend.Backend,
    allocator: std.mem.Allocator,
    io: std.Io,
    hsaco_dir: []const u8,
    filename: []const u8,
    symbol: [:0]const u8,
) !kfd_backend.KernelDesc {
    const module = try backend.device.loadHsacoFile(
        allocator,
        io,
        backend.dev_idx,
        hsaco_dir,
        filename,
    );
    return checkKernelDescriptor(try backend.device.getKernel(module, symbol));
}

/// Owns the KFD backend, loaded kernels, and reusable device buffers for
/// batched Viterbi encoding. Dispatches are synchronous on the backend queue.
pub const KfdBatchRuntime = struct {
    backend: kfd_backend.Backend,
    src_buf: ?kfd_backend.GpuBuf = null,
    q_buf: ?kfd_backend.GpuBuf = null,
    words_buf: ?kfd_backend.GpuBuf = null,
    preprocess_target_buf: ?kfd_backend.GpuBuf = null,
    preprocess_scale_buf: ?kfd_backend.GpuBuf = null,
    preprocess_blk_buf: ?kfd_backend.GpuBuf = null,
    /// Codec whose `kir_plan` geometry drives `preprocessRows` chunking/bounds.
    codec_id: u8 = KFD_CODEC_ID,
    live_num_cus: u32,
    /// KFD kernels indexed parallel to `kir_plan.viterbi_codecs.descriptors`.
    kernels: [codecs.descriptors.len]kfd_backend.KernelDesc,
    preprocess_kernel: kfd_backend.KernelDesc,

    /// Initializes the KFD device/queue and loads the quantizer HSACOs from
    /// `hsaco_dir` (`<dir>/<gfx>/<file>` or `<dir>/<file>`).
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        hsaco_dir: []const u8,
    ) !KfdBatchRuntime {
        var backend = try kfd_backend.Backend.init(allocator, .{
            .arch_filter = "gfx1030",
        });
        errdefer backend.deinit();
        return initFromBackend(allocator, io, hsaco_dir, backend);
    }

    pub fn initFromBackend(
        allocator: std.mem.Allocator,
        io: std.Io,
        hsaco_dir: []const u8,
        backend_in: kfd_backend.Backend,
    ) !KfdBatchRuntime {
        var backend = backend_in;
        try backend.loadKernelsFromDir(allocator, io, hsaco_dir);
        const k2p5_kernel = try checkKernelDescriptor(
            backend.viterbi_kernel orelse return error.KernelNotLoaded,
        );
        const ModuleEntry = struct {
            file: []const u8,
            handle: kfd_backend.ModuleHandle,
        };
        var modules: [8]ModuleEntry = undefined;
        var module_count: usize = 0;
        var kernels: [codecs.descriptors.len]kfd_backend.KernelDesc = undefined;
        for (codecs.descriptors, 0..) |desc, idx| {
            if (std.mem.eql(u8, desc.hip_hsaco_file, kfd_backend.VITERBI_HSACO_FILE) and
                std.mem.eql(u8, desc.hip_kernel, kfd_backend.VITERBI_KERNEL_NAME))
            {
                kernels[idx] = k2p5_kernel;
                continue;
            }
            var module_handle: ?kfd_backend.ModuleHandle = null;
            for (modules[0..module_count]) |entry| {
                if (std.mem.eql(u8, entry.file, desc.hip_hsaco_file)) {
                    module_handle = entry.handle;
                    break;
                }
            }
            if (module_handle == null) {
                if (module_count >= modules.len) return error.TooManyKernelModules;
                const handle = try backend.device.loadHsacoFile(
                    allocator,
                    io,
                    backend.dev_idx,
                    hsaco_dir,
                    desc.hip_hsaco_file,
                );
                modules[module_count] = .{ .file = desc.hip_hsaco_file, .handle = handle };
                module_count += 1;
                module_handle = handle;
            }
            kernels[idx] = try checkKernelDescriptor(
                try backend.device.getKernel(module_handle.?, desc.hip_kernel_z),
            );
        }
        const preprocess_kernel = try checkPreprocessKernelDescriptor(try loadCheckedKernel(
            &backend,
            allocator,
            io,
            hsaco_dir,
            PREPROCESS_HSACO_FILE,
            PREPROCESS_KERNEL_NAME,
        ));
        const gpu = backend.topo.gpus[backend.dev_idx];
        const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
        const live_num_cus = @max(@as(u32, 1), gpu.simd_count / simd_per_cu);
        return .{
            .backend = backend,
            .live_num_cus = live_num_cus,
            .kernels = kernels,
            .preprocess_kernel = preprocess_kernel,
        };
    }

    pub fn deinit(self: *KfdBatchRuntime) void {
        if (self.src_buf) |buf| self.backend.freeMem(buf);
        if (self.q_buf) |buf| self.backend.freeMem(buf);
        if (self.words_buf) |buf| self.backend.freeMem(buf);
        if (self.preprocess_target_buf) |buf| self.backend.freeMem(buf);
        if (self.preprocess_scale_buf) |buf| self.backend.freeMem(buf);
        if (self.preprocess_blk_buf) |buf| self.backend.freeMem(buf);
        self.src_buf = null;
        self.q_buf = null;
        self.words_buf = null;
        self.preprocess_target_buf = null;
        self.preprocess_scale_buf = null;
        self.preprocess_blk_buf = null;
        self.backend.deinit();
        self.* = undefined;
    }

    pub fn encoder(self: *KfdBatchRuntime) hi2_v62.BatchEncoder {
        return .{
            .ctx = @ptrCast(self),
            .encode_fn = encodeBatch,
            .preprocess_fn = preprocessRowsCb,
        };
    }

    /// Pre-allocates reusable KFD device buffers for up to `(max_tiles, max_rows)`
    /// so repeated matrix encodes avoid KFD memory reallocation churn.
    pub fn prewarmBuffers(
        self: *KfdBatchRuntime,
        max_tiles: usize,
        max_rows: usize,
        max_nw: usize,
        max_blk_elems: usize,
    ) !void {
        if (max_tiles > 0) {
            const target_bytes = try std.math.mul(usize, max_tiles, TILE_ELEMS * @sizeOf(f32));
            const q_bytes = try std.math.mul(usize, max_tiles, TILE_ELEMS * @sizeOf(i8));
            _ = try self.ensureBuffer(&self.src_buf, target_bytes);
            _ = try self.ensureBuffer(&self.preprocess_target_buf, target_bytes);
            _ = try self.ensureBuffer(&self.q_buf, q_bytes);
            if (max_nw > 0) {
                const words_bytes = try std.math.mul(usize, max_tiles, max_nw * @sizeOf(u32));
                _ = try self.ensureBuffer(&self.words_buf, words_bytes);
            }
        }
        if (max_rows > 0) {
            _ = try self.ensureBuffer(&self.preprocess_scale_buf, max_rows * @sizeOf(f32));
        }
        if (max_blk_elems > 0) {
            _ = try self.ensureBuffer(&self.preprocess_blk_buf, max_blk_elems * @sizeOf(f16));
        }
    }

    fn kernelFor(self: *const KfdBatchRuntime, cid: u8) ?kfd_backend.KernelDesc {
        const idx = codecs.findIndex(cid) orelse return null;
        return self.kernels[idx];
    }

    /// BatchEncoder only exposes the flattened tile count; encode it as a
    /// 16-row x (16 * n_tiles)-column matrix so `kir_plan` applies the same
    /// 16x16 tile geometry and LLC/occupancy dispatch plan.
    fn planFor(self: *const KfdBatchRuntime, cid: u8, n_tiles: u32) !kir_plan.EncodePlan {
        if (n_tiles == 0 or n_tiles > std.math.maxInt(u32) / kir_plan.TILE_W) {
            return error.InvalidKfdBatchShape;
        }
        return kir_plan.planEncodeLive(
            TARGET_ARCH_SPEC,
            self.live_num_cus,
            cid,
            kir_plan.TILE_H,
            n_tiles * kir_plan.TILE_W,
        );
    }

    /// Returns a device buffer of at least `bytes` bytes, growing the cached
    /// slot geometrically when a larger batch needs it. `host_pinned` (GTT,
    /// host-mapped) avoids the blit kernel dependency that the quantizer
    /// module does not embed.
    fn ensureBuffer(
        self: *KfdBatchRuntime,
        slot: *?kfd_backend.GpuBuf,
        bytes: usize,
    ) !kfd_backend.GpuBuf {
        var alloc_bytes = bytes;
        if (slot.*) |buf| {
            if (buf.size >= bytes) return buf;
            alloc_bytes = @max(bytes, buf.size *| 2);
        }
        const new_buf = try self.backend.allocMem(alloc_bytes, .host_pinned);
        if (slot.*) |old| self.backend.freeMem(old);
        slot.* = new_buf;
        return new_buf;
    }

    fn dispatchViterbi(
        self: *KfdBatchRuntime,
        kernel: kfd_backend.KernelDesc,
        threads_per_block: u32,
        src_va: u64,
        qout_va: u64,
        words_va: u64,
        num_tiles: u32,
    ) !void {
        if (num_tiles == 0) return;
        if (threads_per_block != kfd_backend.VITERBI_THREADS) return error.LaunchBoundsMismatch;
        try self.backend.dispatchViterbiKernel(.{
            .kernel = kernel,
            .threads_per_block = threads_per_block,
            .src_va = src_va,
            .qout_va = qout_va,
            .words_va = words_va,
            .num_tiles = num_tiles,
        });
    }

    fn dispatchPreprocess(
        self: *KfdBatchRuntime,
        kernel: kfd_backend.KernelDesc,
        threads_per_block: u32,
        src_va: u64,
        targets_va: u64,
        row_scale_va: u64,
        blk_scale_va: u64,
        rows: u32,
        cols: u32,
        blk_k: u32,
        sigma_c: f32,
    ) !void {
        if (rows == 0) return;
        if (threads_per_block != PREPROCESS_THREADS) return error.LaunchBoundsMismatch;
        const blocks = (rows - 1) / PREPROCESS_ROWS_PER_BLOCK + 1;
        const args = PreprocessRowsArgs{
            .src_va = src_va,
            .targets_va = targets_va,
            .row_scale_va = row_scale_va,
            .blk_scale_va = blk_scale_va,
            .rows = rows,
            .cols = cols,
            .blk_k = blk_k,
            .sigma_c = sigma_c,
        };
        try self.backend.device.submitKernel(
            self.backend.queue,
            kernel,
            .{ blocks, 1, 1 },
            .{ threads_per_block, 1, 1 },
            0,
            std.mem.asBytes(&args),
            &self.backend.signal,
        );
        try self.backend.device.waitSignal(
            self.backend.queue,
            &self.backend.signal,
            kfd_backend.DEFAULT_TIMEOUT_NS,
        );
    }

    /// GPU raw-row preprocessing for the HI2 v6.2 encoder transform.
    ///
    /// Matches `hi2_v62.PreprocessFn`: `data` is raw row-major `[rows, cols]`
    /// f32 (`rows % 16 == 0`, `cols % 128 == 0`); `targets` receives normalized
    /// f32 `[n_tiles, 256]` in the 16x16 tile layout consumed by `encodeBatch`;
    /// `row_scale` receives `rms / sigma_c` per row (`1.0` for zero rows); and
    /// when `blk_k != 0`, `blk_scale` receives the f16 relative block scales
    /// (`[rows, cols / blk_k]`). Each row is column-signed with `HIX2_SEED_COL`,
    /// transformed by normalized FWHT-128 per 128-wide block, then divided by
    /// its (block) scale, the exact transform `hi2_v62.encodeMatrixBlkWith`
    /// performs on the CPU.
    ///
    /// Chunking and launch bounds come from the same `kir_plan.planEncodeLive`
    /// plan as `encodeBatch` (using `self.codec_id`, default `KFD_CODEC_ID`):
    /// dispatches cover whole 16-row strips sized to fit
    /// `plan.tiles_per_dispatch` 16x16 tiles, and the kernel must match the
    /// plan's wave size, VGPR, LDS, and launch bounds.
    pub fn preprocessRows(
        self: *KfdBatchRuntime,
        data: []const f32,
        rows: usize,
        cols: usize,
        sigma_c: f32,
        blk_k: u32,
        targets: []f32,
        row_scale: []f32,
        blk_scale: ?[]f16,
    ) !void {
        if (rows == 0 or cols == 0 or rows % kir_plan.TILE_H != 0 or
            cols % PREPROCESS_TILE_ELEMS != 0 or
            rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32))
        {
            return error.InvalidKfdBatchShape;
        }
        const rows_u32: u32 = @intCast(rows);
        const cols_u32: u32 = @intCast(cols);
        const elems = std.math.mul(usize, rows, cols) catch return error.InvalidKfdBatchShape;
        if (data.len != elems or targets.len != elems or row_scale.len != rows) {
            return error.InvalidKfdBatchShape;
        }
        var n_blk: u32 = 0;
        if (blk_k != 0) {
            if (blk_k % PREPROCESS_TILE_ELEMS != 0 or cols_u32 % blk_k != 0) {
                return error.InvalidKfdBatchShape;
            }
            n_blk = cols_u32 / blk_k;
            const bs = blk_scale orelse return error.InvalidKfdBatchShape;
            const n_blk_elems = std.math.mul(usize, rows, @as(usize, n_blk)) catch
                return error.InvalidKfdBatchShape;
            if (bs.len != n_blk_elems) return error.InvalidKfdBatchShape;
        } else if (blk_scale != null) {
            return error.InvalidKfdBatchShape;
        }

        const plan = kir_plan.planEncodeLive(
            TARGET_ARCH_SPEC,
            self.live_num_cus,
            self.codec_id,
            rows_u32,
            cols_u32,
        ) catch |err| switch (err) {
            error.UnsupportedCodec => return error.UnsupportedKfdCodec,
            error.InvalidShape => return error.InvalidKfdBatchShape,
            else => return err,
        };
        if (plan.tiles_per_dispatch == 0) return error.PlanDispatchMismatch;

        const kernel = self.preprocess_kernel;
        if (kernel.wavefront_size != plan.launch_bounds.wave_size) return error.UnsupportedWavefront;
        if (kernel.vgpr_count > plan.launch_bounds.max_vgprs) return error.VgprBudgetExceeded;
        if (kernel.group_segment_size > plan.launch_bounds.lds_bytes) return error.LdsBudgetExceeded;
        if (plan.launch_bounds.threads_per_block != PREPROCESS_THREADS) return error.LaunchBoundsMismatch;
        if (plan.launch_bounds.min_waves_per_simd < PREPROCESS_MIN_WAVES_PER_SIMD) {
            return error.LaunchBoundsMismatch;
        }

        const bytes = elems * @sizeOf(f32);
        const scale_bytes = @as(usize, rows) * @sizeOf(f32);
        const blk_bytes: usize = if (blk_k != 0) @as(usize, rows) * @as(usize, n_blk) * @sizeOf(f16) else 0;
        const src_buf = try self.ensureBuffer(&self.src_buf, bytes);
        const target_buf = try self.ensureBuffer(&self.preprocess_target_buf, bytes);
        const scale_buf = try self.ensureBuffer(&self.preprocess_scale_buf, scale_bytes);
        const blk_buf: ?kfd_backend.GpuBuf = if (blk_k != 0)
            try self.ensureBuffer(&self.preprocess_blk_buf, blk_bytes)
        else
            null;
        try self.backend.copyH2D(src_buf, 0, std.mem.sliceAsBytes(data));

        // Same planned 16x16-tile budget as Viterbi, in whole 16-row strips so
        // per-row RMS and tile-major strip offsets stay contiguous per dispatch.
        const tiles_per_strip: u64 = @as(u64, cols_u32) / @as(u64, kir_plan.TILE_W);
        const strips_per_dispatch = @max(
            @as(u64, 1),
            @as(u64, plan.tiles_per_dispatch) / tiles_per_strip,
        );
        const rows_per_dispatch: u32 = @intCast(@min(
            @as(u64, rows_u32),
            strips_per_dispatch * @as(u64, kir_plan.TILE_H),
        ));

        const row_bytes: u64 = @as(u64, cols_u32) * @sizeOf(f32);
        const blk_row_bytes: u64 = if (blk_k != 0) @as(u64, n_blk) * @sizeOf(f16) else 0;
        var row_base: u32 = 0;
        while (row_base < rows_u32) {
            const remaining = rows_u32 - row_base;
            const chunk_rows = @min(rows_per_dispatch, remaining);
            const row_offset: u64 = @as(u64, row_base) * row_bytes;
            const blk_va: u64 = if (blk_buf) |buf| buf.va + @as(u64, row_base) * blk_row_bytes else 0;
            try self.dispatchPreprocess(
                kernel,
                plan.launch_bounds.threads_per_block,
                src_buf.va + row_offset,
                target_buf.va + row_offset,
                scale_buf.va + @as(u64, row_base) * @sizeOf(f32),
                blk_va,
                chunk_rows,
                cols_u32,
                blk_k,
                sigma_c,
            );
            row_base += chunk_rows;
        }
        try self.backend.copyD2H(target_buf, 0, std.mem.sliceAsBytes(targets));
        try self.backend.copyD2H(scale_buf, 0, std.mem.sliceAsBytes(row_scale));
        if (blk_buf) |buf| {
            try self.backend.copyD2H(buf, 0, std.mem.sliceAsBytes(blk_scale.?));
        }
    }

    /// `BatchEncoder.encode_fn`: encodes `targets` (`[n_tiles, 256]` f32,
    /// already FWHT-rotated and row-scaled by `hi2_v62`) into `q_tiles`
    /// (`[n_tiles, 256]` i8) and `words` (`[n_tiles, nw]` u32).
    pub fn encodeBatch(
        ctx: ?*anyopaque,
        cid: u8,
        targets: []const f32,
        q_tiles: []i8,
        words: []u32,
    ) anyerror!void {
        const self: *KfdBatchRuntime = @ptrCast(@alignCast(ctx orelse return error.MissingKfdContext));
        const desc = codecs.find(cid) orelse return error.UnsupportedKfdCodec;
        const kernel = self.kernelFor(cid) orelse return error.UnsupportedKfdCodec;
        if (targets.len == 0 or targets.len % TILE_ELEMS != 0) return error.InvalidKfdBatchShape;
        const n_tiles_usize = targets.len / TILE_ELEMS;
        if (n_tiles_usize > std.math.maxInt(u32)) return error.InvalidKfdBatchShape;
        const n_tiles: u32 = @intCast(n_tiles_usize);
        const plan = self.planFor(cid, n_tiles) catch |err| switch (err) {
            error.UnsupportedCodec => return error.UnsupportedKfdCodec,
            error.InvalidShape => return error.InvalidKfdBatchShape,
            else => return err,
        };
        if (q_tiles.len != targets.len) return error.InvalidKfdBatchShape;
        if (words.len != n_tiles_usize * @as(usize, plan.nw)) return error.InvalidKfdBatchShape;
        if (plan.cid != cid or plan.nw != desc.n_words) return error.PlanDispatchMismatch;
        if (!desc.isPlain8() and plan.ks == 0) return error.PlanDispatchMismatch;
        if (kernel.wavefront_size != plan.launch_bounds.wave_size) return error.UnsupportedWavefront;
        if (kernel.vgpr_count > plan.launch_bounds.max_vgprs) return error.VgprBudgetExceeded;
        if (kernel.group_segment_size > plan.launch_bounds.lds_bytes) return error.LdsBudgetExceeded;
        if (plan.tiles_per_dispatch == 0) return error.PlanDispatchMismatch;

        const src_bytes = targets.len * @sizeOf(f32);
        const q_bytes = q_tiles.len * @sizeOf(i8);
        const words_bytes = words.len * @sizeOf(u32);

        const src_buf = try self.ensureBuffer(&self.src_buf, src_bytes);
        const q_buf = try self.ensureBuffer(&self.q_buf, q_bytes);
        const words_buf = try self.ensureBuffer(&self.words_buf, words_bytes);

        try self.backend.copyH2D(src_buf, 0, std.mem.sliceAsBytes(targets));
        const src_tile_bytes: u64 = @as(u64, @intCast(TILE_ELEMS)) * @sizeOf(f32);
        const q_tile_bytes: u64 = @as(u64, @intCast(TILE_ELEMS)) * @sizeOf(i8);
        const words_tile_bytes: u64 = @as(u64, plan.nw) * @sizeOf(u32);
        var tile_base: u32 = 0;
        var dispatch_count: u32 = 0;
        while (tile_base < n_tiles) {
            const remaining = n_tiles - tile_base;
            const tile_count = @min(plan.tiles_per_dispatch, remaining);
            try self.dispatchViterbi(
                kernel,
                plan.launch_bounds.threads_per_block,
                src_buf.va + @as(u64, tile_base) * src_tile_bytes,
                q_buf.va + @as(u64, tile_base) * q_tile_bytes,
                words_buf.va + @as(u64, tile_base) * words_tile_bytes,
                tile_count,
            );
            tile_base += tile_count;
            dispatch_count += 1;
        }
        if (dispatch_count != plan.num_dispatches) return error.PlanDispatchMismatch;
        try self.backend.copyD2H(q_buf, 0, std.mem.sliceAsBytes(q_tiles));
        try self.backend.copyD2H(words_buf, 0, std.mem.sliceAsBytes(words));
    }
};

/// Multi-GPU KFD worker pool over one shared `kfd_backend.DeviceGroup`
/// (`/dev/kfd` is a singleton per process). Each worker owns an independent
/// AQL queue, completion signal, loaded kernel descriptors, and reusable
/// host-pinned buffers on its assigned GPU.
pub const KfdMultiRuntime = struct {
    allocator: std.mem.Allocator,
    group: kfd_backend.DeviceGroup,
    workers: []KfdBatchRuntime,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        hsaco_dir: []const u8,
        gpu_indices: []const u32,
    ) !KfdMultiRuntime {
        var group = try kfd_backend.DeviceGroup.init(allocator, gpu_indices, "gfx1030");
        errdefer group.deinit();

        const workers = try allocator.alloc(KfdBatchRuntime, gpu_indices.len);
        errdefer allocator.free(workers);

        var initialized: usize = 0;
        errdefer for (workers[0..initialized]) |*w| w.deinit();

        for (0..gpu_indices.len) |i| {
            var backend = try kfd_backend.Backend.initOnGroup(&group, @intCast(i), .high);
            errdefer backend.deinit();
            workers[i] = try KfdBatchRuntime.initFromBackend(allocator, io, hsaco_dir, backend);
            initialized += 1;
        }

        return .{
            .allocator = allocator,
            .group = group,
            .workers = workers,
        };
    }

    pub fn deinit(self: *KfdMultiRuntime) void {
        for (self.workers) |*w| w.deinit();
        self.allocator.free(self.workers);
        self.group.deinit();
        self.* = undefined;
    }

    pub fn prewarmAll(
        self: *KfdMultiRuntime,
        max_tiles: usize,
        max_rows: usize,
        max_nw: usize,
        max_blk_elems: usize,
    ) !void {
        for (self.workers) |*w| {
            try w.prewarmBuffers(max_tiles, max_rows, max_nw, max_blk_elems);
        }
    }

    pub fn encodeBatchParallel(
        self: *KfdMultiRuntime,
        cid: u8,
        targets: []const f32,
        q_tiles: []i8,
        words: []u32,
    ) !void {
        const desc = codecs.find(cid) orelse return error.UnsupportedKfdCodec;
        if (targets.len == 0 or targets.len % TILE_ELEMS != 0) return error.InvalidKfdBatchShape;
        const n_tiles = targets.len / TILE_ELEMS;
        if (q_tiles.len != targets.len) return error.InvalidKfdBatchShape;
        const nw: usize = desc.n_words;
        if (words.len != n_tiles * nw) return error.InvalidKfdBatchShape;

        const active = @min(self.workers.len, n_tiles);
        if (active <= 1) {
            return KfdBatchRuntime.encodeBatch(@ptrCast(&self.workers[0]), cid, targets, q_tiles, words);
        }

        const WorkerArg = struct {
            rt: *KfdBatchRuntime,
            cid: u8,
            targets: []const f32,
            q_tiles: []i8,
            words: []u32,
            err: ?anyerror = null,

            fn run(a: *@This()) void {
                KfdBatchRuntime.encodeBatch(@ptrCast(a.rt), a.cid, a.targets, a.q_tiles, a.words) catch |e| {
                    a.err = e;
                };
            }
        };

        var args_buf: [8]WorkerArg = undefined;
        var threads_buf: [7]std.Thread = undefined;
        const base = n_tiles / active;
        const rem = n_tiles % active;
        var tile_off: usize = 0;
        for (0..active) |w| {
            const cnt = base + @as(usize, if (w < rem) 1 else 0);
            const t_lo = tile_off;
            const t_hi = t_lo + cnt;
            args_buf[w] = .{
                .rt = &self.workers[w],
                .cid = cid,
                .targets = targets[t_lo * TILE_ELEMS .. t_hi * TILE_ELEMS],
                .q_tiles = q_tiles[t_lo * TILE_ELEMS .. t_hi * TILE_ELEMS],
                .words = words[t_lo * nw .. t_hi * nw],
            };
            tile_off = t_hi;
        }

        var spawned: usize = 0;
        errdefer for (threads_buf[0..spawned]) |th| th.join();
        for (1..active) |w| {
            threads_buf[w - 1] = try std.Thread.spawn(.{}, WorkerArg.run, .{&args_buf[w]});
            spawned += 1;
        }
        WorkerArg.run(&args_buf[0]);
        for (threads_buf[0..spawned]) |th| th.join();

        for (0..active) |w| {
            if (args_buf[w].err) |e| return e;
        }
    }
};

/// `hi2_v62.PreprocessFn`-compatible callback over a `KfdBatchRuntime` ctx.
/// Set `runtime.codec_id` to the active quantizer codec for exact per-codec
/// `kir_plan` chunking/bounds; it defaults to `KFD_CODEC_ID`.
pub fn preprocessRowsCb(
    ctx: ?*anyopaque,
    data: []const f32,
    rows: usize,
    cols: usize,
    sigma_c: f32,
    blk_k: u32,
    targets: []f32,
    row_scale: []f32,
    blk_scale: ?[]f16,
) anyerror!void {
    const self: *KfdBatchRuntime = @ptrCast(@alignCast(ctx orelse return error.MissingKfdContext));
    return self.preprocessRows(data, rows, cols, sigma_c, blk_k, targets, row_scale, blk_scale);
}

comptime {
    const preprocess_cb: hi2_v62.PreprocessFn = preprocessRowsCb;
    _ = preprocess_cb;
}
