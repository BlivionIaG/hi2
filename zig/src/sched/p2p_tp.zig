const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");

const nowNs = util.common.nowNs;

comptime {
    if (@sizeOf(abi.Hix2P2pState) != 200) @compileError("Hix2P2pState size mismatch");
    if (@sizeOf(abi.Hix2P2pAllReduceArgs) != 40) @compileError("Hix2P2pAllReduceArgs size mismatch");
    if (@sizeOf(abi.Hix2P2pArgmaxArgs) != 48) @compileError("Hix2P2pArgmaxArgs size mismatch");
}

pub fn pickBlocks(staged_bytes: usize, world: u32) u32 {
    _ = world;
    if (staged_bytes <= 16384) return 4;
    if (staged_bytes <= 65536) return 8;
    if (staged_bytes <= 262144) return 16;
    if (staged_bytes <= 524288) return 32;
    return 72;
}

pub fn pickArgmaxBlocks(rows: usize) u32 {
    if (rows <= 256) return 1;
    if (rows <= 4096) return 4;
    return 16;
}

pub const TpGroup = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    world: u32,
    max_bytes: usize,
    mem_kind: hal.MemKind,
    gpu_indices: [abi.HIX2_TP_MAX_WORLD]u32,
    queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle,
    sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal,
    ar_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_ti8_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    ar_f32: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    use_ti8: bool,
    ag_f16: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    argmax_f32: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    zero_u32: [abi.HIX2_TP_MAX_WORLD]hal.KernelDesc,
    stage_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    arrive_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    seq_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    timeout_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    report_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    state_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf,
    state_vas: [abi.HIX2_TP_MAX_WORLD]u64,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        hsaco_dir: []const u8,
        topo: hal.TopologyInfo,
        mem_kind: hal.MemKind,
        gpu_list: []const u32,
        max_bytes_in: usize,
    ) !TpGroup {
        const w: u32 = @intCast(gpu_list.len);
        if (w == 0 or w > abi.HIX2_TP_MAX_WORLD) return error.InvalidGpu;
        if (topo.num_gpus != w) return error.InvalidGpu;
        const max_bytes = (@max(max_bytes_in, 4096) + 255) & ~@as(usize, 255);

        const use_ti8 = util.env.getP2pUseTi8();

        var self = TpGroup{
            .allocator = allocator,
            .device = device,
            .world = w,
            .max_bytes = max_bytes,
            .mem_kind = mem_kind,
            .gpu_indices = @splat(0),
            .queues = undefined,
            .sigs = undefined,
            .ar_f16 = undefined,
            .ar_ti8_f16 = undefined,
            .ar_f32 = undefined,
            .use_ti8 = use_ti8,
            .ag_f16 = undefined,
            .argmax_f32 = undefined,
            .zero_u32 = undefined,
            .stage_bufs = undefined,
            .arrive_bufs = undefined,
            .seq_bufs = undefined,
            .timeout_bufs = undefined,
            .report_bufs = undefined,
            .state_bufs = undefined,
            .state_vas = @splat(0),
        };
        for (gpu_list, 0..) |gi, r| {
            self.gpu_indices[r] = gi;
        }

        const uncached_kind: hal.MemKind = if (topo.backend == .kfd_aql) .device_uncached else .device_cached;
        const stage_bytes = 2 * @as(usize, w) * max_bytes;
        const total_stage_bytes = stage_bytes + abi.HIX2_AR_FLAG_PAGE;

        var peer_stage_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var peer_flags_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);

        for (0..w) |r| {
            const dev: u32 = @intCast(r);
            self.queues[r] = try device.createQueue(dev, .high);
            self.sigs[r] = try device.allocSignal(dev);
            const mod = try device.loadHsacoFile(allocator, io, dev, hsaco_dir, "p2p_allreduce.hsaco");
            self.ar_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_f16");
            self.ar_ti8_f16[r] = try device.getKernel(mod, "hix2_p2p_allreduce_ti8_f16");
            self.ar_f32[r] = try device.getKernel(mod, "hix2_p2p_allreduce_f32");
            self.ag_f16[r] = try device.getKernel(mod, "hix2_p2p_allgather_f16");
            self.argmax_f32[r] = try device.getKernel(mod, "hix2_p2p_argmax_f32");
            self.zero_u32[r] = try device.getKernel(mod, "hix2_p2p_zero_u32");

            self.stage_bufs[r] = try device.allocMem(dev, total_stage_bytes, uncached_kind);
            self.arrive_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.seq_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.timeout_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.report_bufs[r] = try device.allocMem(dev, 4096, .host_pinned);
            self.state_bufs[r] = try device.allocMem(dev, 4096, mem_kind);
            self.state_vas[r] = if (w > 1) self.state_bufs[r].va else 0;

            peer_stage_vas[r] = self.stage_bufs[r].va;
            peer_flags_vas[r] = self.stage_bufs[r].va + stage_bytes;
        }

        // Cross-map every rank's uncached stage+flags buffer onto every peer rank.
        if (w > 1) {
            for (0..w) |src| {
                for (0..w) |dst| {
                    if (src == dst) continue;
                    const va = try device.enablePeerAccess(@intCast(src), @intCast(dst), self.stage_bufs[src]);
                    if (va != self.stage_bufs[src].va) return error.InvalidGpu;
                }
            }
        }

        // Initialize Hix2P2pState + zero all control & flag pages on each rank.
        const zeros: [4096]u8 = @splat(0);
        for (0..w) |r| {
            try device.copyH2D(self.arrive_bufs[r], 0, &zeros);
            try device.copyH2D(self.seq_bufs[r], 0, &zeros);
            try device.copyH2D(self.timeout_bufs[r], 0, &zeros);
            @memset(self.report_bufs[r].host_ptr.?[0..64], 0);

            const st = abi.Hix2P2pState{
                .peer_stage_va = peer_stage_vas,
                .peer_flags_va = peer_flags_vas,
                .arrive_va = self.arrive_bufs[r].va,
                .seq_va = self.seq_bufs[r].va,
                .timeout_va = self.timeout_bufs[r].va,
                .report_va = self.report_bufs[r].va,
                .max_bytes = max_bytes,
                .wait_ticks = abi.HIX2_AR_WAIT_MS * 100_000,
                .ticks_per_ms = 100_000,
                .rank = @intCast(r),
                .world = w,
                .pace = 0,
                .pad = 0,
            };
            try device.copyH2D(self.state_bufs[r], 0, std.mem.asBytes(&st));

            const z_flag = abi.Hix2ZeroU32Args{
                .va = self.stage_bufs[r].va + stage_bytes,
                .n_words = abi.HIX2_AR_FLAG_PAGE / 4,
                .pad = 0,
            };
            try device.submitKernel(self.queues[r], self.zero_u32[r], .{ 4, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&z_flag), &self.sigs[r]);
        }
        for (0..w) |r| {
            try device.waitSignal(self.queues[r], &self.sigs[r], 5_000_000_000);
        }
        return self;
    }

    pub fn deinit(self: *TpGroup) void {
        for (0..self.world) |r| {
            self.device.destroyQueue(self.queues[r]);
            self.device.freeSignal(@intCast(r), self.sigs[r]);
        }
        // Free peer-mapped stage_bufs while all devices remain initialized.
        for (0..self.world) |r| {
            self.device.freeMem(self.state_bufs[r]);
            self.device.freeMem(self.report_bufs[r]);
            self.device.freeMem(self.timeout_bufs[r]);
            self.device.freeMem(self.seq_bufs[r]);
            self.device.freeMem(self.arrive_bufs[r]);
            self.device.freeMem(self.stage_bufs[r]);
        }
    }

    pub fn checkAbort(self: *const TpGroup) !void {
        for (0..self.world) |r| {
            const p: *const u64 = @ptrCast(@alignCast(self.report_bufs[r].host_ptr.?));
            const code = @atomicLoad(u64, p, .monotonic);
            if ((code & 1) != 0) {
                const phase: u32 = @truncate((code >> 8) & 0xF);
                const peer: u32 = @truncate((code >> 12) & 0xF);
                const ms: u64 = ((code >> 16) & 0xFFFF) * 16;
                const seq: u32 = @truncate(code >> 32);
                std.debug.print("[P2P ABORT] rank={d} phase={d} peer={d} seq={d} wait~={d}ms code=0x{x}\n", .{
                    r, phase, peer, seq, ms, code,
                });
                return error.P2pTimeoutAbort;
            }
        }
    }

    /// Submits FP16/FP32 P2P all-reduce on all `W` queues BEFORE waiting on any rank!
    fn submitAllReduceTyped(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        elem_bytes: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
    ) !void {
        if (self.world <= 1) return;
        if (in_vas.len < self.world or out_vas.len < self.world) return error.InvalidArgs;
        const max_chunk_elems = self.max_bytes / elem_bytes;
        var off: usize = 0;
        while (off < n_elems) {
            const chunk = @min(max_chunk_elems, n_elems - off);
            const nblocks = pickBlocks(chunk * elem_bytes, self.world);
            for (0..self.world) |r| {
                const q = if (ext_queues) |qs| qs[r] else self.queues[r];
                const sig: ?*hal.Signal = if (sync_host) (if (ext_sigs) |ss| &ss[r] else &self.sigs[r]) else null;
                const kern = if (elem_bytes == 2)
                    (if (!sync_host and self.use_ti8 and self.world > 2 and chunk >= 32768) self.ar_ti8_f16[r] else self.ar_f16[r])
                else
                    self.ar_f32[r];
                const args = abi.Hix2P2pAllReduceArgs{
                    .p2p_state_va = self.state_vas[r],
                    .in_va = in_vas[r] + off * elem_bytes,
                    .out_va = out_vas[r] + off * elem_bytes,
                    .n_elems = @intCast(chunk),
                    .n_blocks = nblocks,
                    .dtype = if (elem_bytes == 2) 0 else 1,
                    .pad = 0,
                };
                const need_sys_rel = sync_host or (ext_sigs != null);
                const opts: hal.DispatchOpts = .{
                    .acquire = if (sync_host) .system else .agent,
                    .release = if (need_sys_rel) .system else .agent,
                    .flush_doorbell = true,
                };
                try self.device.submitKernelEx(q, kern, .{ nblocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig, opts);
            }
            if (sync_host) {
                for (0..self.world) |r| {
                    const q = if (ext_queues) |qs| qs[r] else self.queues[r];
                    const sig = if (ext_sigs) |ss| &ss[r] else &self.sigs[r];
                    try self.device.waitSignal(q, sig, 65_000_000_000);
                }
                try self.checkAbort();
            }
            off += chunk;
        }
    }

    pub fn allReduceF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, 2, ext_queues, ext_sigs, true);
    }

    pub fn allReduceF32(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, 4, ext_queues, ext_sigs, true);
    }

    pub fn allReduceF16Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, 2, ext_queues, null, false);
    }

    pub fn allReduceF32Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllReduceTyped(in_vas, out_vas, n_elems, 4, ext_queues, null, false);
    }

    fn dispatchAllGatherChunk(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        in_byte_off: usize,
        out_byte_off: usize,
        chunk_elems: usize,
        row_arg: u32,
        stride_arg: u32,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
    ) !void {
        const nblocks = pickBlocks(chunk_elems * 2, self.world);
        for (0..self.world) |r| {
            const q = if (ext_queues) |qs| qs[r] else self.queues[r];
            const sig: ?*hal.Signal = if (sync_host) (if (ext_sigs) |ss| &ss[r] else &self.sigs[r]) else null;
            const args = abi.Hix2P2pAllReduceArgs{
                .p2p_state_va = self.state_vas[r],
                .in_va = in_vas[r] + in_byte_off,
                .out_va = out_vas[r] + out_byte_off,
                .n_elems = @intCast(chunk_elems),
                .n_blocks = nblocks,
                .dtype = row_arg,
                .pad = stride_arg,
            };
            const need_sys_rel = sync_host or (ext_sigs != null);
            const opts: hal.DispatchOpts = .{
                .acquire = if (sync_host) .system else .agent,
                .release = if (need_sys_rel) .system else .agent,
                .flush_doorbell = true,
            };
            try self.device.submitKernelEx(q, self.ag_f16[r], .{ nblocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig, opts);
        }
        if (sync_host) {
            for (0..self.world) |r| {
                const q = if (ext_queues) |qs| qs[r] else self.queues[r];
                const sig = if (ext_sigs) |ss| &ss[r] else &self.sigs[r];
                try self.device.waitSignal(q, sig, 65_000_000_000);
            }
            try self.checkAbort();
        }
    }

    /// Submits FP16 P2P all-gather on all `W` queues BEFORE waiting on any rank.
    /// Gathers `[m_rows, row_elems_per_rank]` from each rank into `[m_rows, world * row_elems_per_rank]`
    /// in `out_vas[r]` (`in_vas[r]` and `out_vas[r]` must not alias).
    fn submitAllGatherF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        m_rows: usize,
        row_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
    ) !void {
        if (self.world <= 1) return;
        if (in_vas.len < self.world or out_vas.len < self.world) return error.InvalidArgs;
        if (m_rows == 0 or row_elems_per_rank == 0) return;

        const max_chunk_elems = self.max_bytes / 2;
        if (row_elems_per_rank <= max_chunk_elems) {
            const rows_per_chunk = @max(@as(usize, 1), max_chunk_elems / row_elems_per_rank);
            var row_off: usize = 0;
            while (row_off < m_rows) {
                const chunk_rows = @min(rows_per_chunk, m_rows - row_off);
                const chunk_elems = chunk_rows * row_elems_per_rank;
                const row_arg: u32 = if (chunk_rows == 1) 0 else @intCast(row_elems_per_rank);
                try self.dispatchAllGatherChunk(
                    in_vas,
                    out_vas,
                    row_off * row_elems_per_rank * 2,
                    row_off * (@as(usize, self.world) * row_elems_per_rank) * 2,
                    chunk_elems,
                    row_arg,
                    0,
                    ext_queues,
                    ext_sigs,
                    sync_host,
                );
                row_off += chunk_rows;
            }
            return;
        }

        for (0..m_rows) |row| {
            var col_off: usize = 0;
            while (col_off < row_elems_per_rank) {
                const chunk = @min(max_chunk_elems, row_elems_per_rank - col_off);
                try self.dispatchAllGatherChunk(
                    in_vas,
                    out_vas,
                    (row * row_elems_per_rank + col_off) * 2,
                    (row * @as(usize, self.world) * row_elems_per_rank + col_off) * 2,
                    chunk,
                    0,
                    @intCast(row_elems_per_rank),
                    ext_queues,
                    ext_sigs,
                    sync_host,
                );
                col_off += chunk;
            }
        }
    }

    pub fn allGatherF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllGatherF16(in_vas, out_vas, 1, n_elems_per_rank, ext_queues, ext_sigs, true);
    }

    pub fn allGatherF16Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        n_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllGatherF16(in_vas, out_vas, 1, n_elems_per_rank, ext_queues, null, false);
    }

    pub fn allGatherRowsF16(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        m_rows: usize,
        row_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitAllGatherF16(in_vas, out_vas, m_rows, row_elems_per_rank, ext_queues, ext_sigs, true);
    }

    pub fn allGatherRowsF16Async(
        self: *TpGroup,
        in_vas: []const u64,
        out_vas: []const u64,
        m_rows: usize,
        row_elems_per_rank: usize,
        ext_queues: ?[]const hal.QueueHandle,
    ) !void {
        try self.submitAllGatherF16(in_vas, out_vas, m_rows, row_elems_per_rank, ext_queues, null, false);
    }

    fn submitArgmaxF32(
        self: *TpGroup,
        in_val_vas: []const u64,
        in_idx_vas: []const u64,
        out_idx_vas: []const u64,
        vocab_offsets: []const u32,
        n_rows: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
        sync_host: bool,
    ) !void {
        if (self.world <= 1) return;
        const nblocks = pickArgmaxBlocks(n_rows);
        for (0..self.world) |r| {
            const q = if (ext_queues) |qs| qs[r] else self.queues[r];
            const sig: ?*hal.Signal = if (ext_sigs) |ss| &ss[r] else if (sync_host) &self.sigs[r] else null;
            const args = abi.Hix2P2pArgmaxArgs{
                .p2p_state_va = self.state_vas[r],
                .in_val_va = in_val_vas[r],
                .in_idx_va = in_idx_vas[r],
                .out_idx_va = out_idx_vas[r],
                .n_rows = @intCast(n_rows),
                .n_blocks = nblocks,
                .vocab_offset = vocab_offsets[r],
                .pad = 0,
            };
            const need_sys_rel = sync_host or (ext_sigs != null);
            const opts: hal.DispatchOpts = .{
                .acquire = if (sync_host) .system else .agent,
                .release = if (need_sys_rel) .system else .agent,
                .flush_doorbell = true,
            };
            try self.device.submitKernelEx(q, self.argmax_f32[r], .{ nblocks, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig, opts);
        }
        if (sync_host) {
            for (0..self.world) |r| {
                const q = if (ext_queues) |qs| qs[r] else self.queues[r];
                const sig = if (ext_sigs) |ss| &ss[r] else &self.sigs[r];
                try self.device.waitSignal(q, sig, 65_000_000_000);
            }
            try self.checkAbort();
        }
    }

    pub fn argmaxF32(
        self: *TpGroup,
        in_val_vas: []const u64,
        in_idx_vas: []const u64,
        out_idx_vas: []const u64,
        vocab_offsets: []const u32,
        n_rows: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitArgmaxF32(in_val_vas, in_idx_vas, out_idx_vas, vocab_offsets, n_rows, ext_queues, ext_sigs, true);
    }

    pub fn argmaxF32Async(
        self: *TpGroup,
        in_val_vas: []const u64,
        in_idx_vas: []const u64,
        out_idx_vas: []const u64,
        vocab_offsets: []const u32,
        n_rows: usize,
        ext_queues: ?[]const hal.QueueHandle,
        ext_sigs: ?[]hal.Signal,
    ) !void {
        try self.submitArgmaxF32(in_val_vas, in_idx_vas, out_idx_vas, vocab_offsets, n_rows, ext_queues, ext_sigs, false);
    }
};

fn detPatternF64(rank: usize, elem: usize) f64 {
    const x: f64 = @floatFromInt(((rank + 1) * 131 +% elem * 17) & 255);
    return (x - 128.0) * 0.015625;
}

pub fn runP2pSelfTest(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_list: []const u32,
    out: anytype,
) !void {
    const w = gpu_list.len;
    if (w < 2) {
        try out.print("Error: --test-p2p requires --gpus with >= 2 GPUs (e.g. --gpus 4,5 or --gpus 4,5,6,7)\n", .{});
        return error.InvalidArgs;
    }

    var same_switch = true;
    const bus0: u32 = (topo.gpus[0].location_id >> 8) & 0xFF;
    const bus_min_slot_a: u32 = 0xCF;
    const bus_max_slot_a: u32 = 0xD8;
    const is_slot_a0 = (bus0 >= bus_min_slot_a and bus0 <= bus_max_slot_a);
    for (1..w) |r| {
        const b = (topo.gpus[r].location_id >> 8) & 0xFF;
        const is_a = (b >= bus_min_slot_a and b <= bus_max_slot_a);
        if (is_a != is_slot_a0) same_switch = false;
    }
    try out.print("[P2P] world={d} same_pex_switch={} buses=", .{ w, same_switch });
    for (0..w) |r| {
        try out.print("0x{x}{s}", .{ (topo.gpus[r].location_id >> 8) & 0xFF, if (r + 1 < w) "," else "\n" });
    }
    try out.flush();

    var grp = try TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, 8 * 1024 * 1024);
    defer grp.deinit();

    // 1. Parity across representative sizes (FP16 & FP32) + rank bit-exactness
    const sizes_bytes = [_]usize{ 4608, 9216, 65536, 524288, 2 * 1024 * 1024 };
    const max_test_bytes: usize = 2 * 1024 * 1024;

    var in_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
    var out_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
    var in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
    var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
    for (0..w) |r| {
        in_bufs[r] = try device.allocMem(@intCast(r), max_test_bytes, mem_kind);
        out_bufs[r] = try device.allocMem(@intCast(r), max_test_bytes, mem_kind);
        in_vas[r] = in_bufs[r].va;
        out_vas[r] = out_bufs[r].va;
    }
    defer for (0..w) |r| {
        device.freeMem(in_bufs[r]);
        device.freeMem(out_bufs[r]);
    };

    const host_in = try allocator.alloc(u8, max_test_bytes);
    defer allocator.free(host_in);
    const host_out0 = try allocator.alloc(u8, max_test_bytes);
    defer allocator.free(host_out0);
    const host_out_r = try allocator.alloc(u8, max_test_bytes);
    defer allocator.free(host_out_r);

    // FP16 tests
    for (sizes_bytes) |sz| {
        const n_f16 = sz / 2;
        const h16 = std.mem.bytesAsSlice(u16, host_in[0..sz]);
        for (0..w) |r| {
            for (0..n_f16) |i| {
                h16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
            }
            try device.copyH2D(in_bufs[r], 0, host_in[0..sz]);
        }

        try grp.allReduceF16(in_vas[0..w], out_vas[0..w], n_f16, null, null);
        try device.copyD2H(host_out0[0..sz], out_bufs[0], 0);
        const got0 = std.mem.bytesAsSlice(u16, host_out0[0..sz]);

        var max_abs: f64 = 0.0;
        for (0..n_f16) |i| {
            var ref_sum: f64 = 0.0;
            for (0..w) |r| {
                const hf: f16 = @floatCast(detPatternF64(r, i));
                ref_sum += @as(f64, @floatCast(hf));
            }
            const ref_h: f16 = @floatCast(ref_sum);
            const g_f: f64 = @floatCast(@as(f16, @bitCast(got0[i])));
            const r_f: f64 = @floatCast(ref_h);
            max_abs = @max(max_abs, @abs(g_f - r_f));
        }
        for (1..w) |r| {
            try device.copyD2H(host_out_r[0..sz], out_bufs[r], 0);
            if (!std.mem.eql(u8, host_out0[0..sz], host_out_r[0..sz])) {
                try out.print("FAIL p2p_ar_f16 rank {d} mismatch size={d}\n", .{ r, sz });
                return error.VerificationFailed;
            }
        }
        try out.print("[PASS] p2p_ar_f16 (W={d}, bytes={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{
            w, sz, n_f16, max_abs,
        });
        if (max_abs > 1.0e-2) return error.VerificationFailed;
    }

    // FP16 TI8 async RS+AG tests (W > 2, aligned + unaligned tail elements, cross-rank bit-exactness)
    if (w > 2 and grp.use_ti8) {
        const ti8_elems = [_]usize{ 32768, 262144, 262144 + 19, 1048576, 1048576 - 13 };
        for (ti8_elems) |n_f16| {
            const sz = n_f16 * 2;
            if (sz > max_test_bytes) continue;
            const h16 = std.mem.bytesAsSlice(u16, host_in[0..sz]);
            for (0..w) |r| {
                for (0..n_f16) |i| {
                    h16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
                }
                try device.copyH2D(in_bufs[r], 0, host_in[0..sz]);
            }
            try grp.allReduceF16Async(in_vas[0..w], out_vas[0..w], n_f16, null);
            for (0..w) |r| {
                try device.submitBarrier(grp.queues[r], &.{}, &grp.sigs[r]);
            }
            for (0..w) |r| {
                try device.waitSignal(grp.queues[r], &grp.sigs[r], 65_000_000_000);
            }
            try grp.checkAbort();
            try device.copyD2H(host_out0[0..sz], out_bufs[0], 0);
            const got0 = std.mem.bytesAsSlice(u16, host_out0[0..sz]);

            var max_abs: f64 = 0.0;
            for (0..n_f16) |i| {
                var ref_sum: f64 = 0.0;
                for (0..w) |r| {
                    const hf: f16 = @floatCast(detPatternF64(r, i));
                    ref_sum += @as(f64, @floatCast(hf));
                }
                const ref_h: f16 = @floatCast(ref_sum);
                const g_f: f64 = @floatCast(@as(f16, @bitCast(got0[i])));
                const r_f: f64 = @floatCast(ref_h);
                max_abs = @max(max_abs, @abs(g_f - r_f));
            }
            for (1..w) |r| {
                try device.copyD2H(host_out_r[0..sz], out_bufs[r], 0);
                if (!std.mem.eql(u8, host_out0[0..sz], host_out_r[0..sz])) {
                    try out.print("FAIL p2p_ar_ti8_f16 rank {d} mismatch n={d}\n", .{ r, n_f16 });
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] p2p_ar_ti8_f16 (W={d}, bytes={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{
                w, sz, n_f16, max_abs,
            });
            if (max_abs > 0.25) return error.VerificationFailed;
        }
    }

    // FP32 tests (exact fixed rank 0..W-1 reduction)
    for (sizes_bytes) |sz| {
        const n_f32 = sz / 4;
        const h32 = std.mem.bytesAsSlice(f32, host_in[0..sz]);
        for (0..w) |r| {
            for (0..n_f32) |i| {
                h32[i] = @floatCast(detPatternF64(r, i));
            }
            try device.copyH2D(in_bufs[r], 0, host_in[0..sz]);
        }
        try grp.allReduceF32(in_vas[0..w], out_vas[0..w], n_f32, null, null);
        try device.copyD2H(host_out0[0..sz], out_bufs[0], 0);
        const got0 = std.mem.bytesAsSlice(f32, host_out0[0..sz]);
        var max_abs: f64 = 0.0;
        for (0..n_f32) |i| {
            var ref_sum: f32 = 0.0;
            for (0..w) |r| ref_sum += @floatCast(detPatternF64(r, i));
            max_abs = @max(max_abs, @abs(@as(f64, got0[i]) - @as(f64, ref_sum)));
        }
        for (1..w) |r| {
            try device.copyD2H(host_out_r[0..sz], out_bufs[r], 0);
            if (!std.mem.eql(u8, host_out0[0..sz], host_out_r[0..sz])) {
                return error.VerificationFailed;
            }
        }
        try out.print("[PASS] p2p_ar_f32 (W={d}, bytes={d}, n={d}): max_abs={e:.3} rank_diff_bytes=0\n", .{
            w, sz, n_f32, max_abs,
        });
        if (max_abs > 1.0e-5) return error.VerificationFailed;
    }

    // 1b. FP16 AllGather (1D flat & 2D row-strided) + rank bit-exactness
    {
        const ag_cases = [_]struct { m_rows: usize, row_elems: usize }{
            .{ .m_rows = 1, .row_elems = 80 },
            .{ .m_rows = 1, .row_elems = 640 },
            .{ .m_rows = 1, .row_elems = 8192 },
            .{ .m_rows = 1, .row_elems = 65536 },
            .{ .m_rows = 4, .row_elems = 80 },
            .{ .m_rows = 16, .row_elems = 512 },
            .{ .m_rows = 32, .row_elems = 640 },
        };
        for (ag_cases) |ac| {
            const per_rank_elems = ac.m_rows * ac.row_elems;
            const per_rank_bytes = per_rank_elems * 2;
            const out_bytes = w * per_rank_bytes;
            if (out_bytes > max_test_bytes) continue;

            const h16 = std.mem.bytesAsSlice(u16, host_in[0..per_rank_bytes]);
            for (0..w) |r| {
                for (0..per_rank_elems) |i| {
                    h16[i] = @bitCast(@as(f16, @floatCast(detPatternF64(r, i))));
                }
                try device.copyH2D(in_bufs[r], 0, host_in[0..per_rank_bytes]);
            }
            try grp.allGatherRowsF16(in_vas[0..w], out_vas[0..w], ac.m_rows, ac.row_elems, null, null);
            try device.copyD2H(host_out0[0..out_bytes], out_bufs[0], 0);
            const got0 = std.mem.bytesAsSlice(u16, host_out0[0..out_bytes]);
            for (0..ac.m_rows) |t| {
                for (0..w) |r| {
                    for (0..ac.row_elems) |c| {
                        const idx = t * ac.row_elems + c;
                        const exp: u16 = @bitCast(@as(f16, @floatCast(detPatternF64(r, idx))));
                        const got = got0[(t * w + r) * ac.row_elems + c];
                        if (got != exp) return error.VerificationFailed;
                    }
                }
            }
            for (1..w) |r| {
                try device.copyD2H(host_out_r[0..out_bytes], out_bufs[r], 0);
                if (!std.mem.eql(u8, host_out0[0..out_bytes], host_out_r[0..out_bytes])) {
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] p2p_ag_f16 (W={d}, m={d}, row_elems={d}): bit_exact=true rank_diff_bytes=0\n", .{
                w, ac.m_rows, ac.row_elems,
            });
        }
    }

    // 2. Distributed 8-byte Argmax Parity + Tie-Breaking
    {
        const n_rows: usize = 64;
        var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var oidx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;
        var voff: [abi.HIX2_TP_MAX_WORLD]u32 = undefined;
        const vals_h = try allocator.alloc(f32, n_rows);
        defer allocator.free(vals_h);
        const idxs_h = try allocator.alloc(u32, n_rows);
        defer allocator.free(idxs_h);
        const oidx_h = try allocator.alloc(u32, n_rows);
        defer allocator.free(oidx_h);
        const exp_h = try allocator.alloc(u32, n_rows);
        defer allocator.free(exp_h);

        for (0..n_rows) |row| {
            var best_v: f32 = -1.0e30;
            var best_g: u32 = 0;
            for (0..w) |r| {
                const lv: f32 = if (row % 7 == 0) 3.5 else @floatFromInt((row * 13 +% r * 5) % 97);
                const li: u32 = @intCast((row * 11 +% r) % 1000);
                const gi: u32 = @as(u32, @intCast(r)) * 50000 + li;
                if (r == 0 or lv > best_v or (lv == best_v and gi < best_g)) {
                    best_v = lv;
                    best_g = gi;
                }
            }
            exp_h[row] = best_g;
        }
        for (0..w) |r| {
            val_vas[r] = in_bufs[r].va;
            idx_vas[r] = in_bufs[r].va + 4096;
            oidx_vas[r] = out_bufs[r].va;
            voff[r] = @intCast(r * 50000);
            for (0..n_rows) |row| {
                vals_h[row] = if (row % 7 == 0) 3.5 else @floatFromInt((row * 13 +% r * 5) % 97);
                idxs_h[row] = @intCast((row * 11 +% r) % 1000);
            }
            try device.copyH2D(in_bufs[r], 0, std.mem.sliceAsBytes(vals_h));
            try device.copyH2D(in_bufs[r], 4096, std.mem.sliceAsBytes(idxs_h));
        }
        try grp.argmaxF32(val_vas[0..w], idx_vas[0..w], oidx_vas[0..w], voff[0..w], n_rows, null, null);
        for (0..w) |r| {
            try device.copyD2H(std.mem.sliceAsBytes(oidx_h), out_bufs[r], 0);
            if (!std.mem.eql(u32, oidx_h, exp_h)) return error.VerificationFailed;
        }
        try out.print("[PASS] p2p_argmax_f32 (W={d}, rows={d}): rank_exact=true tie_break=exact\n", .{ w, n_rows });
    }

    // 3. Latency Microbenchmark + 1000-iter Stress Test (H=2304 FP16=4608B, H=2304 FP32=9216B, 64KiB)
    const bench_cases = [_]struct { label: []const u8, elems: usize, elem_b: usize, iters: usize }{
        .{ .label = "ar_4608B_f16", .elems = 2304, .elem_b = 2, .iters = 200 },
        .{ .label = "ar_9216B_f32", .elems = 2304, .elem_b = 4, .iters = 200 },
        .{ .label = "ar_64KB_f16", .elems = 32768, .elem_b = 2, .iters = 100 },
        .{ .label = "stress_1000x_f32", .elems = 2304, .elem_b = 4, .iters = 1000 },
    };
    const lats = try allocator.alloc(i64, 1000);
    defer allocator.free(lats);
    for (bench_cases) |bc| {
        for (0..5) |_| {
            if (bc.elem_b == 2) {
                try grp.allReduceF16(in_vas[0..w], out_vas[0..w], bc.elems, null, null);
            } else {
                try grp.allReduceF32(in_vas[0..w], out_vas[0..w], bc.elems, null, null);
            }
        }
        for (0..bc.iters) |it| {
            const t0 = nowNs();
            if (bc.elem_b == 2) {
                try grp.allReduceF16(in_vas[0..w], out_vas[0..w], bc.elems, null, null);
            } else {
                try grp.allReduceF32(in_vas[0..w], out_vas[0..w], bc.elems, null, null);
            }
            lats[it] = @intCast(nowNs() - t0);
        }
        std.mem.sort(i64, lats[0..bc.iters], {}, std.sort.asc(i64));
        const p50_us = @as(f64, @floatFromInt(lats[bc.iters / 2])) / 1000.0;
        const p99_us = @as(f64, @floatFromInt(lats[(bc.iters * 99) / 100])) / 1000.0;
        const min_us = @as(f64, @floatFromInt(lats[0])) / 1000.0;
        const bytes_pushed: f64 = @floatFromInt(bc.elems * bc.elem_b * (w - 1));
        const eff_gbps = bytes_pushed / (p50_us * 1000.0);
        try out.print("[P2P_BENCH] {s} (W={d}, {d} iters): min={d:.2} us p50={d:.2} us p99={d:.2} us peer_push_bw={d:.2} GB/s aborts=0\n", .{
            bc.label, w, bc.iters, min_us, p50_us, p99_us, eff_gbps,
        });
    }
    try out.flush();
}

test "pickBlocks covers small 4-CTA and large 64-CTA ranges" {
    try std.testing.expectEqual(@as(u32, 4), pickBlocks(4608, 4));
    try std.testing.expectEqual(@as(u32, 4), pickBlocks(16384, 4));
    try std.testing.expectEqual(@as(u32, 8), pickBlocks(65536, 4));
    try std.testing.expectEqual(@as(u32, 16), pickBlocks(262144, 4));
    try std.testing.expectEqual(@as(u32, 32), pickBlocks(524288, 4));
    try std.testing.expectEqual(@as(u32, 72), pickBlocks(20 * 1024 * 1024, 4));
}
