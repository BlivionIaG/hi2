const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("../hal/hal.zig");
const ebpf_monitor = @import("ebpf_monitor.zig");

/// Retained `.stapsdt.base` marker for ASLR-safe USDT ELF notes (`libbpf` / `bpftrace`).
export const hix2_stapsdt_base: u8 linksection(".stapsdt.base") = 0;

/// Zero-overhead USDT probe (2 × u64 args). Emits a single `nop` (`0x90`) on x86_64 Linux
/// and a `.note.stapsdt` descriptor so eBPF `uprobe`/USDT consumers can attach dynamically.
/// When no eBPF probe is attached, runtime cost is a single `nop` (0 extra branches/syscalls).
pub inline fn usdtProbe2(
    comptime provider: []const u8,
    comptime name: []const u8,
    a0: u64,
    a1: u64,
) void {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return;
    _ = &hix2_stapsdt_base;
    asm volatile (
        \\990:
        \\  nop
        \\  .pushsection .note.stapsdt,"","note"
        \\  .balign 4
        \\  .4byte 992f-991f, 994f-993f, 3
        \\991:
        \\  .asciz "stapsdt"
        \\992:
        \\  .balign 4
        \\993:
        \\  .8byte 990b
        \\  .8byte hix2_stapsdt_base
        \\  .8byte 0
        \\  .asciz "
        ++ provider ++
        \\"
        \\  .asciz "
        ++ name ++
        \\"
        \\  .asciz "8@%rdi 8@%rsi"
        \\994:
        \\  .balign 4
        \\  .popsection
        :
        : [a0] "{rdi}" (a0),
          [a1] "{rsi}" (a1),
    );
}

/// Zero-overhead USDT probe (4 × u64 args) emitting a single `nop` (`0x90`) + `.note.stapsdt`.
pub inline fn usdtProbe4(
    comptime provider: []const u8,
    comptime name: []const u8,
    a0: u64,
    a1: u64,
    a2: u64,
    a3: u64,
) void {
    if (comptime builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return;
    _ = &hix2_stapsdt_base;
    asm volatile (
        \\990:
        \\  nop
        \\  .pushsection .note.stapsdt,"","note"
        \\  .balign 4
        \\  .4byte 992f-991f, 994f-993f, 3
        \\991:
        \\  .asciz "stapsdt"
        \\992:
        \\  .balign 4
        \\993:
        \\  .8byte 990b
        \\  .8byte hix2_stapsdt_base
        \\  .8byte 0
        \\  .asciz "
        ++ provider ++
        \\"
        \\  .asciz "
        ++ name ++
        \\"
        \\  .asciz "8@%rdi 8@%rsi 8@%rdx 8@%rcx"
        \\994:
        \\  .balign 4
        \\  .popsection
        :
        : [a0] "{rdi}" (a0),
          [a1] "{rsi}" (a1),
          [a2] "{rdx}" (a2),
          [a3] "{rcx}" (a3),
    );
}

pub const ProfMode = enum(u8) {
    off = 0,
    step = 1,
    phase = 2,
    full = 3,
};

var g_cli_prof_mode: std.atomic.Value(u8) = .init(0);

pub fn setCliProfMode(mode: ProfMode) void {
    g_cli_prof_mode.store(@intFromEnum(mode), .release);
}

pub fn parseProfModeStr(s: []const u8) ?ProfMode {
    if (std.mem.eql(u8, s, "full") or std.mem.eql(u8, s, "3")) return .full;
    if (std.mem.eql(u8, s, "phase") or std.mem.eql(u8, s, "2")) return .phase;
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "step") or std.mem.eql(u8, s, "true")) return .step;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "off") or std.mem.eql(u8, s, "false")) return .off;
    return null;
}

pub fn parseProfModeEnv() ProfMode {
    const cli_v = g_cli_prof_mode.load(.acquire);
    if (cli_v != 0) return @enumFromInt(@min(cli_v, @intFromEnum(ProfMode.full)));
    const s = util.env.getProfRaw() orelse return .off;
    return parseProfModeStr(s) orelse .off;
}

pub const PhaseId = enum(u8) {
    embed_hc = 0,
    ple = 1,
    hc_in = 2,
    gdn = 3,
    qsa = 4,
    moe = 5,
    lm_head = 6,
    step_total = 7,
    attn = 8,
    all_reduce = 9,
    sample = 10,

    pub const COUNT: usize = 11;

    pub fn label(self: PhaseId) []const u8 {
        return switch (self) {
            .embed_hc => "embed_hc",
            .ple => "ple",
            .hc_in => "hc_in",
            .gdn => "gdn",
            .qsa => "qsa",
            .moe => "moe",
            .lm_head => "lm_head",
            .step_total => "step_total",
            .attn => "attn",
            .all_reduce => "all_reduce",
            .sample => "sample",
        };
    }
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

pub const EventKind = enum(u8) {
    req_enqueue = 1,
    req_admit = 2,
    req_first_tok = 3,
    req_finish = 4,
    req_cancel = 5,
    step_begin = 6,
    step_end = 7,
    gpu_phase = 8,
    ple_overlap = 9,
    smi_event = 10,
    req_preempt = 11,
    io_uring_flush = 12,
    spec_step = 13,
};

/// 64-byte cache-line-aligned profiler event stored in the lock-free `ProfRing`.
pub const ProfEvent = extern struct {
    ts_ns: u64 = 0,
    dur_ns: u64 = 0,
    req_id: u64 = 0,
    arg0: u64 = 0,
    arg1: u64 = 0,
    arg2: u64 = 0,
    kind: u8 = 0,
    phase_id: u8 = 0,
    flags: u16 = 0,
    tid: u32 = 0,
    reserved: [8]u8 = @splat(0),
};

comptime {
    if (@sizeOf(ProfEvent) != 64) @compileError("ProfEvent must be 64 bytes");
}

pub const RING_CAP: usize = 4096;

/// Lock-free fixed-capacity ring buffer for in-process telemetry.
pub const ProfRing = struct {
    buf: [RING_CAP]ProfEvent = undefined,
    write_seq: std.atomic.Value(u64) = .init(0),
    dropped: std.atomic.Value(u64) = .init(0),

    pub fn push(self: *ProfRing, ev: ProfEvent) void {
        const seq = self.write_seq.fetchAdd(1, .monotonic);
        self.buf[@intCast(seq & (RING_CAP - 1))] = ev;
    }

    pub fn countRecorded(self: *const ProfRing) usize {
        const n = self.write_seq.load(.acquire);
        return @intCast(@min(n, RING_CAP));
    }
};

pub const ReqTimeline = struct {
    req_id: u64 = 0,
    active: bool = false,
    cancelled: bool = false,
    preempted: bool = false,
    enqueue_ns: u64 = 0,
    admit_ns: u64 = 0,
    prefill_done_ns: u64 = 0,
    first_tok_ns: u64 = 0,
    last_tok_ns: u64 = 0,
    end_ns: u64 = 0,
    prompt_tokens: u32 = 0,
    cached_tokens: u32 = 0,
    output_tokens: u32 = 0,
    decode_steps: u32 = 0,
    spec_steps: u32 = 0,
    spec_proposed: u32 = 0,
    spec_accepted: u32 = 0,
    preempt_count: u32 = 0,
    context_len: u32 = 0,
    radix_blocks: u32 = 0,
    itl_sum_ns: u64 = 0,
    itl_min_ns: u64 = std.math.maxInt(u64),
    itl_max_ns: u64 = 0,
};

pub const SubsystemMem = struct {
    vram_weights_bytes: u64 = 0,
    vram_state_bytes: u64 = 0,
    vram_scratch_bytes: u64 = 0,
    vram_kv_bytes: u64 = 0,
    vram_kv_active_bytes: u64 = 0,
    vram_kv_free_bytes: u64 = 0,
    vram_kv_radix_bytes: u64 = 0,
    vram_qsa_ws_bytes: u64 = 0,
    vram_qsa_stream_bytes: u64 = 0,
    vram_moe_offload_bytes: u64 = 0,
    vram_aql_graph_bytes: u64 = 0,
    gtt_ple_stage_bytes: u64 = 0,
    gtt_step_io_bytes: u64 = 0,
    gtt_kv_offload_bytes: u64 = 0,
    ram_ple_bytes: u64 = 0,
    ram_kv_offload_bytes: u64 = 0,
    ram_qsa_mirror_bytes: u64 = 0,
    ram_radix_snap_bytes: u64 = 0,
    ram_moe_offload_bytes: u64 = 0,
    disk_spill_bytes: u64 = 0,
};

pub const PhaseSignalSlot = struct {
    sig: hal.Signal,
    phase: PhaseId,
};

pub const MAX_PHASE_SIGNALS: usize = 512;
pub const MAX_KTRACE_SIGNALS: usize = 2560;

pub const KernelStat = struct {
    symbol_ptr: u64,
    name: []u8,
    count: u64 = 0,
    gpu_ticks: u64 = 0,
};

/// KFD SMI bitmask constants matching `<linux/kfd_ioctl.h>`.
pub const KFD_SMI_EVENT_MASK_ALL_SELF: u64 =
    (1 << 0) | // VMFAULT
    (1 << 1) | // THERMAL_THROTTLE
    (1 << 4) | // MIGRATE_START
    (1 << 5) | // MIGRATE_END
    (1 << 6) | // PAGE_FAULT_START
    (1 << 7) | // PAGE_FAULT_END
    (1 << 8) | // QUEUE_EVICTION
    (1 << 9) | // QUEUE_RESTORE
    (1 << 10); // UNMAP_FROM_GPU

pub fn nowMonotonicNs() u64 {
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * 1_000_000_000 + @as(u64, @intCast(ts.nsec));
}

pub const ProfSession = struct {
    allocator: std.mem.Allocator,
    mode: ProfMode,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ring: ProfRing = .{},

    // Clock calibration from AMDKFD_IOC_GET_CLOCK_COUNTERS
    clock_ok: bool = false,
    gpu_clock0: u64 = 0,
    sys_clock0: u64 = 0,
    sys_freq: u64 = 1_000_000_000,
    gpu_tick_hz: u64 = 100_000_000,

    // Unprivileged KFD SMI event fd
    smi_fd: i32 = -1,
    smi_events_read: u64 = 0,
    smi_queue_evictions: u64 = 0,
    smi_migrations: u64 = 0,
    smi_page_faults: u64 = 0,
    smi_thermals: u64 = 0,

    // Phase-level non-stalling signal pool (allocated only in `.phase` mode)
    phase_sigs: []hal.Signal = &.{},
    phase_marks: [MAX_PHASE_SIGNALS]PhaseSignalSlot = undefined,
    phase_mark_len: usize = 0,
    phase_gpu_ticks: [PhaseId.COUNT]u64 = @splat(0),
    phase_gpu_counts: [PhaseId.COUNT]u64 = @splat(0),

    // Per-kernel GPU timing trace (allocated only in `.full` mode)
    ktrace_sigs: []hal.Signal = &.{},
    ktrace_entries: []hal.KernelTraceEntry = &.{},
    ktrace_buf: ?hal.KernelTraceBuf = null,
    kernel_stats: std.ArrayList(KernelStat) = .empty,

    // Step & concurrency accumulators
    steps_eager_graph: u64 = 0,
    steps_graph_hits: u64 = 0,
    steps_mega: u64 = 0,
    steps_dspark: u64 = 0,
    steps_ragged_mixed: u64 = 0,
    steps_host_ns: u64 = 0,
    steps_gpu_ticks: u64 = 0,
    ple_overlap_ns: u64 = 0,
    ple_overlap_steps: u64 = 0,
    active_c_last: usize = 0,
    active_decode_last: usize = 0,
    active_prefill_last: usize = 0,
    max_concurrent_c: usize = 0,
    concurrent_step_sum: u64 = 0,
    concurrent_decode_sum: u64 = 0,
    concurrent_prefill_sum: u64 = 0,

    // io_uring & TP overlap telemetry
    io_uring_enqueues: u64 = 0,
    io_uring_flushes: u64 = 0,
    io_uring_flush_ns: u64 = 0,
    io_uring_flush_bytes: u64 = 0,
    tp_skew_samples: u64 = 0,
    tp_skew_sum_ns: u64 = 0,
    tp_skew_max_ns: u64 = 0,

    // Speculative decoding acceptance telemetry
    spec_steps_total: u64 = 0,
    spec_proposed_total: u64 = 0,
    spec_accepted_total: u64 = 0,

    mu: FutexMutex = .{},

    // Request timeline ring (recent/active requests)
    reqs: std.ArrayList(ReqTimeline) = .empty,
    mem: SubsystemMem = .{},
    mem_peak: SubsystemMem = .{},

    pub fn wantPhases(self: *const ProfSession) bool {
        return self.mode == .phase or self.mode == .full;
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mode: ProfMode,
    ) !*ProfSession {
        const self = try allocator.create(ProfSession);
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .mode = mode,
            .device = device,
            .q = q,
        };

        device.setQueueProfiling(q, true);
        if (device.getClockCounters(0)) |ck| {
            self.clock_ok = true;
            self.gpu_clock0 = ck.gpu_clock;
            self.sys_clock0 = ck.system_clock;
            if (ck.system_freq > 0) self.sys_freq = ck.system_freq;
        } else |_| {}

        if (device.openSmiEvents(0, KFD_SMI_EVENT_MASK_ALL_SELF)) |fd| {
            self.smi_fd = fd;
        } else |_| {}

        if (mode != .off) {
            const n_sigs: usize = if (mode == .phase or mode == .full) MAX_PHASE_SIGNALS else 2;
            const sigs = try allocator.alloc(hal.Signal, n_sigs);
            var inited: usize = 0;
            errdefer {
                for (0..inited) |i| device.freeSignal(0, sigs[i]);
                allocator.free(sigs);
            }
            for (0..n_sigs) |i| {
                sigs[i] = try device.allocSignal(0);
                inited += 1;
            }
            self.phase_sigs = sigs;
        }
        if (mode == .full) {
            const ksigs = try allocator.alloc(hal.Signal, MAX_KTRACE_SIGNALS);
            var kinited: usize = 0;
            errdefer {
                for (0..kinited) |i| device.freeSignal(0, ksigs[i]);
                allocator.free(ksigs);
            }
            for (0..MAX_KTRACE_SIGNALS) |i| {
                ksigs[i] = try device.allocSignal(0);
                kinited += 1;
            }
            errdefer allocator.free(ksigs);
            const kents = try allocator.alloc(hal.KernelTraceEntry, MAX_KTRACE_SIGNALS);
            self.ktrace_sigs = ksigs;
            self.ktrace_entries = kents;
            self.ktrace_buf = .{ .sigs = ksigs, .entries = kents, .len = 0 };
        }
        return self;
    }

    pub fn deinit(self: *ProfSession, gpu_idle: bool) void {
        self.drainSmiEvents();
        self.device.setQueueKernelTrace(self.q, null);
        self.device.setQueueProfiling(self.q, false);
        if (self.smi_fd >= 0) {
            _ = linux.close(self.smi_fd);
            self.smi_fd = -1;
        }
        if (gpu_idle and self.phase_sigs.len > 0) {
            for (self.phase_sigs) |s| self.device.freeSignal(0, s);
        }
        if (gpu_idle and self.ktrace_sigs.len > 0) {
            for (self.ktrace_sigs) |s| self.device.freeSignal(0, s);
        }
        if (self.phase_sigs.len > 0) self.allocator.free(self.phase_sigs);
        if (self.ktrace_sigs.len > 0) self.allocator.free(self.ktrace_sigs);
        if (self.ktrace_entries.len > 0) self.allocator.free(self.ktrace_entries);
        for (self.kernel_stats.items) |ks| self.allocator.free(ks.name);
        self.kernel_stats.deinit(self.allocator);
        self.reqs.deinit(self.allocator);
        self.allocator.destroy(self);
    }

    fn findOrCreateReq(self: *ProfSession, req_id: u64) *ReqTimeline {
        var i = self.reqs.items.len;
        while (i > 0) {
            i -= 1;
            if (self.reqs.items[i].req_id == req_id) return &self.reqs.items[i];
        }
        if (self.reqs.items.len >= 512) {
            _ = self.reqs.orderedRemove(0);
        }
        self.reqs.append(self.allocator, .{ .req_id = req_id, .active = true }) catch {
            return &self.reqs.items[0];
        };
        return &self.reqs.items[self.reqs.items.len - 1];
    }

    pub fn updateMem(self: *ProfSession, cur: SubsystemMem) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.mem = cur;
        inline for (@typeInfo(SubsystemMem).@"struct".field_names) |fname| {
            @field(self.mem_peak, fname) = @max(@field(self.mem_peak, fname), @field(cur, fname));
        }
    }

    pub fn onEnqueue(self: *ProfSession, req_id: u64, prompt_tokens: usize) void {
        const now = nowMonotonicNs();
        self.mu.lock();
        defer self.mu.unlock();
        const r = self.findOrCreateReq(req_id);
        r.enqueue_ns = now;
        r.prompt_tokens = @intCast(prompt_tokens);
        r.context_len = @intCast(prompt_tokens);
        self.ring.push(.{
            .ts_ns = now,
            .req_id = req_id,
            .arg0 = prompt_tokens,
            .kind = @intFromEnum(EventKind.req_enqueue),
        });
    }

    pub fn onAdmit(self: *ProfSession, req_id: u64, cached_tokens: usize) void {
        const now = nowMonotonicNs();
        self.mu.lock();
        defer self.mu.unlock();
        const r = self.findOrCreateReq(req_id);
        r.admit_ns = now;
        r.cached_tokens = @intCast(cached_tokens);
        self.ring.push(.{
            .ts_ns = now,
            .req_id = req_id,
            .arg0 = cached_tokens,
            .kind = @intFromEnum(EventKind.req_admit),
        });
    }

    pub fn onReqContext(self: *ProfSession, req_id: u64, context_len: usize, radix_blocks: usize) void {
        self.mu.lock();
        defer self.mu.unlock();
        const r = self.findOrCreateReq(req_id);
        r.context_len = @intCast(context_len);
        r.radix_blocks = @intCast(radix_blocks);
    }

    pub fn onPrefillDone(self: *ProfSession, req_id: u64) void {
        const now = nowMonotonicNs();
        self.mu.lock();
        defer self.mu.unlock();
        const r = self.findOrCreateReq(req_id);
        if (r.prefill_done_ns == 0) r.prefill_done_ns = now;
    }

    pub fn onToken(self: *ProfSession, req_id: u64, token_id: u32, finished: bool) void {
        const now = nowMonotonicNs();
        self.mu.lock();
        defer self.mu.unlock();
        const r = self.findOrCreateReq(req_id);
        if (r.first_tok_ns == 0) {
            r.first_tok_ns = now;
            if (r.prefill_done_ns == 0) r.prefill_done_ns = now;
            self.ring.push(.{
                .ts_ns = now,
                .dur_ns = if (r.enqueue_ns > 0) now -| r.enqueue_ns else 0,
                .req_id = req_id,
                .arg0 = token_id,
                .kind = @intFromEnum(EventKind.req_first_tok),
            });
        } else if (r.last_tok_ns > 0) {
            const itl = now -| r.last_tok_ns;
            r.itl_sum_ns += itl;
            if (itl < r.itl_min_ns) r.itl_min_ns = itl;
            if (itl > r.itl_max_ns) r.itl_max_ns = itl;
            r.decode_steps += 1;
        }
        r.last_tok_ns = now;
        r.output_tokens += 1;
        r.context_len = r.prompt_tokens + r.output_tokens;
        if (finished) {
            r.end_ns = now;
            r.active = false;
            self.ring.push(.{
                .ts_ns = now,
                .dur_ns = if (r.enqueue_ns > 0) now -| r.enqueue_ns else 0,
                .req_id = req_id,
                .arg0 = r.output_tokens,
                .kind = @intFromEnum(EventKind.req_finish),
            });
        }
    }

    pub fn onPreempt(self: *ProfSession, req_id: u64) void {
        const now = nowMonotonicNs();
        self.mu.lock();
        defer self.mu.unlock();
        const r = self.findOrCreateReq(req_id);
        r.preempted = true;
        r.preempt_count += 1;
        self.ring.push(.{
            .ts_ns = now,
            .req_id = req_id,
            .arg0 = r.preempt_count,
            .kind = @intFromEnum(EventKind.req_preempt),
        });
    }

    pub fn onCancel(self: *ProfSession, req_id: u64) void {
        const now = nowMonotonicNs();
        self.mu.lock();
        defer self.mu.unlock();
        const r = self.findOrCreateReq(req_id);
        r.cancelled = true;
        r.end_ns = now;
        r.active = false;
        self.ring.push(.{
            .ts_ns = now,
            .req_id = req_id,
            .kind = @intFromEnum(EventKind.req_cancel),
        });
    }

    pub fn onSseEnqueue(self: *ProfSession, req_id: u64, bytes: usize) void {
        usdtProbe2("hix2", "sse_enqueue", req_id, bytes);
        self.mu.lock();
        defer self.mu.unlock();
        self.io_uring_enqueues += 1;
    }

    pub fn onIoUringFlush(self: *ProfSession, bytes: usize, dur_ns: u64) void {
        usdtProbe2("hix2", "io_uring_flush", bytes, dur_ns);
        self.mu.lock();
        defer self.mu.unlock();
        self.io_uring_flushes += 1;
        self.io_uring_flush_bytes += bytes;
        self.io_uring_flush_ns += dur_ns;
        if (self.mode == .full) {
            self.ring.push(.{
                .ts_ns = nowMonotonicNs(),
                .dur_ns = dur_ns,
                .arg0 = bytes,
                .kind = @intFromEnum(EventKind.io_uring_flush),
            });
        }
    }

    pub fn onTpSkew(self: *ProfSession, skew_ns: u64) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.tp_skew_samples += 1;
        self.tp_skew_sum_ns += skew_ns;
        if (skew_ns > self.tp_skew_max_ns) self.tp_skew_max_ns = skew_ns;
    }

    pub fn onSpecStep(self: *ProfSession, req_id: u64, proposed: usize, accepted: usize) void {
        usdtProbe4("hix2", "spec_step", req_id, proposed, accepted, 0);
        self.mu.lock();
        defer self.mu.unlock();
        self.spec_steps_total += 1;
        self.spec_proposed_total += proposed;
        self.spec_accepted_total += accepted;
        const r = self.findOrCreateReq(req_id);
        r.spec_steps += 1;
        r.spec_proposed += @intCast(proposed);
        r.spec_accepted += @intCast(accepted);
        if (self.mode == .full) {
            self.ring.push(.{
                .ts_ns = nowMonotonicNs(),
                .req_id = req_id,
                .arg0 = proposed,
                .arg1 = accepted,
                .kind = @intFromEnum(EventKind.spec_step),
            });
        }
    }

    pub fn allocPhaseSignal(self: *ProfSession, phase: PhaseId) ?*hal.Signal {
        if (self.mode == .off or self.phase_mark_len >= self.phase_sigs.len) return null;
        if (self.mode == .step and phase != .step_total) return null;
        const idx = self.phase_mark_len;
        self.phase_marks[idx] = .{ .sig = self.phase_sigs[idx], .phase = phase };
        self.phase_mark_len += 1;
        return &self.phase_marks[idx].sig;
    }

    pub fn buildGraphPhasePatches(
        self: *ProfSession,
        marks: []const hal.AqlGraph.PhaseMark,
        out_buf: []hal.PhaseSignalPatch,
    ) []hal.PhaseSignalPatch {
        if (!self.wantPhases() or marks.len == 0 or out_buf.len == 0) return &.{};
        var n: usize = 0;
        for (marks) |m| {
            if (n >= out_buf.len) break;
            const p: PhaseId = @enumFromInt(@min(m.phase_id, PhaseId.COUNT - 1));
            const sig = self.allocPhaseSignal(p) orelse break;
            out_buf[n] = .{ .pkt_idx = m.pkt_idx, .signal = sig };
            n += 1;
        }
        return out_buf[0..n];
    }

    pub fn resetStepPhaseMarks(self: *ProfSession) void {
        self.phase_mark_len = 0;
    }

    pub fn beginKernelTraceStep(self: *ProfSession) void {
        if (self.mode != .full) return;
        if (self.ktrace_buf) |*kt| {
            kt.len = 0;
            self.device.setQueueKernelTrace(self.q, kt);
        }
    }

    pub fn endKernelTraceStep(self: *ProfSession, dev_idx: u32, harvest: bool) void {
        if (self.mode != .full) return;
        self.device.setQueueKernelTrace(self.q, null);
        const kt = if (self.ktrace_buf) |*b| b else return;
        const n = kt.len;
        kt.len = 0;
        if (!harvest or n == 0) return;

        self.mu.lock();
        defer self.mu.unlock();
        for (kt.entries[0..n]) |ent| {
            const ts = self.device.readSignalTs(&ent.sig);
            const dt: u64 = if (ts.start_ts != 0 and ts.end_ts >= ts.start_ts) ts.end_ts - ts.start_ts else 0;
            var found: ?*KernelStat = null;
            for (self.kernel_stats.items) |*ks| {
                if (ks.symbol_ptr == ent.symbol_ptr) {
                    found = ks;
                    break;
                }
            }
            if (found) |ks| {
                ks.count += 1;
                ks.gpu_ticks += dt;
            } else {
                const raw = self.device.resolveKernelName(dev_idx, ent.symbol_ptr);
                const dup_name = if (raw.len > 0)
                    (self.allocator.dupe(u8, raw) catch continue)
                else
                    (std.fmt.allocPrint(self.allocator, "kobj_0x{x}", .{ent.symbol_ptr}) catch continue);
                self.kernel_stats.append(self.allocator, .{
                    .symbol_ptr = ent.symbol_ptr,
                    .name = dup_name,
                    .count = 1,
                    .gpu_ticks = dt,
                }) catch {
                    self.allocator.free(dup_name);
                };
            }
        }
    }

    /// Harvest completed phase `AmdSignal.end_ts` deltas AFTER the step's `waitSignal`.
    /// Adds zero extra GPU barriers; measures elapsed GPU ticks between consecutive phase boundaries.
    pub fn harvestPhaseSignals(self: *ProfSession, step_end_ts: u64) u64 {
        self.mu.lock();
        defer self.mu.unlock();
        return self.harvestPhaseSignalsUnlocked(step_end_ts);
    }

    fn harvestPhaseSignalsUnlocked(self: *ProfSession, step_end_ts: u64) u64 {
        var prev_ts: u64 = 0;
        var first_ts: u64 = 0;
        for (self.phase_marks[0..self.phase_mark_len]) |pm| {
            const ts = self.device.readSignalTs(&pm.sig);
            const cur_end = if (ts.end_ts != 0) ts.end_ts else ts.start_ts;
            if (cur_end == 0) continue;
            if (first_ts == 0) {
                first_ts = if (ts.start_ts != 0) ts.start_ts else cur_end;
                if (pm.phase != .step_total) {
                    const p_idx: usize = @intFromEnum(pm.phase);
                    self.phase_gpu_ticks[p_idx] += cur_end -| first_ts;
                    self.phase_gpu_counts[p_idx] += 1;
                }
                prev_ts = cur_end;
                continue;
            }
            if (cur_end >= prev_ts) {
                const p_idx: usize = @intFromEnum(pm.phase);
                self.phase_gpu_ticks[p_idx] += cur_end - prev_ts;
                self.phase_gpu_counts[p_idx] += 1;
                prev_ts = cur_end;
            }
        }
        if (self.wantPhases() and prev_ts != 0 and step_end_ts >= prev_ts) {
            const lm_idx: usize = @intFromEnum(PhaseId.lm_head);
            self.phase_gpu_ticks[lm_idx] += step_end_ts - prev_ts;
            self.phase_gpu_counts[lm_idx] += 1;
        }
        self.phase_mark_len = 0;
        if (first_ts != 0 and step_end_ts >= first_ts) {
            return step_end_ts - first_ts;
        }
        return 0;
    }

    pub fn recordStep(
        self: *ProfSession,
        host_ns: u64,
        gpu_ticks: u64,
        n_decode: usize,
        pf_toks: usize,
        is_mega: bool,
        graph_hit: bool,
        ple_ns: u64,
    ) void {
        self.recordStepEx(host_ns, gpu_ticks, n_decode, if (pf_toks > 0) 1 else 0, pf_toks, is_mega, graph_hit, false, ple_ns);
    }

    pub fn recordStepEx(
        self: *ProfSession,
        host_ns: u64,
        gpu_ticks: u64,
        n_decode: usize,
        n_prefill_slots: usize,
        pf_toks: usize,
        is_mega: bool,
        graph_hit: bool,
        is_dspark: bool,
        ple_ns: u64,
    ) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.steps_host_ns += host_ns;
        self.steps_gpu_ticks += gpu_ticks;
        self.ple_overlap_ns += ple_ns;
        if (ple_ns > 0) self.ple_overlap_steps += 1;
        const c = n_decode + n_prefill_slots;
        self.active_c_last = c;
        self.active_decode_last = n_decode;
        self.active_prefill_last = n_prefill_slots;
        if (c > self.max_concurrent_c) self.max_concurrent_c = c;
        self.concurrent_step_sum += c;
        self.concurrent_decode_sum += n_decode;
        self.concurrent_prefill_sum += n_prefill_slots;
        if (is_dspark) {
            self.steps_dspark += 1;
        } else if (is_mega) {
            self.steps_mega += 1;
        } else {
            self.steps_eager_graph += 1;
            if (graph_hit) self.steps_graph_hits += 1;
        }
        if (n_decode > 0 and pf_toks > 0) {
            self.steps_ragged_mixed += 1;
        }
        self.ring.push(.{
            .ts_ns = nowMonotonicNs(),
            .dur_ns = host_ns,
            .arg0 = gpu_ticks,
            .arg1 = (@as(u64, n_decode) << 32) | @as(u64, pf_toks),
            .arg2 = ple_ns,
            .kind = @intFromEnum(EventKind.step_end),
            .flags = (@as(u16, @intFromBool(is_mega)) << 0) |
                (@as(u16, @intFromBool(graph_hit)) << 1) |
                (@as(u16, @intFromBool(is_dspark)) << 2),
        });
    }

    pub fn drainSmiEvents(self: *ProfSession) void {
        if (self.smi_fd < 0) return;
        var buf: [2048]u8 = undefined;
        while (true) {
            const rc = linux.read(self.smi_fd, &buf, buf.len);
            const err = linux.errno(rc);
            if (err == .AGAIN or err == .INTR) break;
            if (err != .SUCCESS) break;
            const n: usize = @intCast(rc);
            if (n == 0) break;
            var it = std.mem.tokenizeScalar(u8, buf[0..n], '\n');
            while (it.next()) |line| {
                self.smi_events_read += 1;
                var sp = std.mem.tokenizeAny(u8, line, " \t");
                const eid_str = sp.next() orelse continue;
                const eid = std.fmt.parseInt(u32, eid_str, 10) catch continue;
                switch (eid) {
                    2 => self.smi_thermals += 1,
                    5, 6 => self.smi_migrations += 1,
                    7, 8 => self.smi_page_faults += 1,
                    9, 10 => self.smi_queue_evictions += 1,
                    else => {},
                }
            }
        }
    }

    pub fn printSummary(self: *ProfSession, out: anytype) void {
        self.mu.lock();
        defer self.mu.unlock();
        self.drainSmiEvents();
        const total_steps = self.steps_mega + self.steps_eager_graph + self.steps_dspark;
        const mean_step_ms: f64 = if (total_steps > 0)
            (@as(f64, @floatFromInt(self.steps_host_ns)) / 1.0e6) / @as(f64, @floatFromInt(total_steps))
        else
            0.0;
        const mean_gpu_ms: f64 = if (total_steps > 0)
            (@as(f64, @floatFromInt(self.steps_gpu_ticks)) / 100_000.0) / @as(f64, @floatFromInt(total_steps))
        else
            0.0;
        const mean_c: f64 = if (total_steps > 0)
            @as(f64, @floatFromInt(self.concurrent_step_sum)) / @as(f64, @floatFromInt(total_steps))
        else
            0.0;
        out.print(
            "[PROF] mode={s} clock_ok={} smi_fd={d} smi_events={d} (evict={d} mig={d} pf={d} therm={d}) ring_events={d}\n",
            .{
                @tagName(self.mode),
                self.clock_ok,
                self.smi_fd,
                self.smi_events_read,
                self.smi_queue_evictions,
                self.smi_migrations,
                self.smi_page_faults,
                self.smi_thermals,
                self.ring.countRecorded(),
            },
        ) catch {};
        out.print(
            "[PROF] steps={d} (mega={d} dspark={d} eager_graph={d} graph_hits={d} ragged={d}) max_c={d} mean_c={d:.2} mean_host_step={d:.3}ms mean_gpu_step={d:.3}ms ple_overlap_total={d:.2}ms io_uring_flushes={d}\n",
            .{
                total_steps,
                self.steps_mega,
                self.steps_dspark,
                self.steps_eager_graph,
                self.steps_graph_hits,
                self.steps_ragged_mixed,
                self.max_concurrent_c,
                mean_c,
                mean_step_ms,
                mean_gpu_ms,
                @as(f64, @floatFromInt(self.ple_overlap_ns)) / 1.0e6,
                self.io_uring_flushes,
            },
        ) catch {};
        out.print(
            "[PROF-MEM-LIVE] vram(weights={d}MiB state={d}MiB scratch={d}MiB kv={d}MiB [act={d} free={d} radix={d}] qsa_ws={d}MiB qsa_stream={d}MiB moe_off={d}MiB aql={d}MiB) gtt(ple={d}MiB io={d}MiB kv={d}MiB) ram(ple={d}MiB kv={d}MiB qsa_mirror={d}MiB radix={d}MiB moe={d}MiB) disk={d}MiB\n",
            .{
                self.mem.vram_weights_bytes / (1024 * 1024),
                self.mem.vram_state_bytes / (1024 * 1024),
                self.mem.vram_scratch_bytes / (1024 * 1024),
                self.mem.vram_kv_bytes / (1024 * 1024),
                self.mem.vram_kv_active_bytes / (1024 * 1024),
                self.mem.vram_kv_free_bytes / (1024 * 1024),
                self.mem.vram_kv_radix_bytes / (1024 * 1024),
                self.mem.vram_qsa_ws_bytes / (1024 * 1024),
                self.mem.vram_qsa_stream_bytes / (1024 * 1024),
                self.mem.vram_moe_offload_bytes / (1024 * 1024),
                self.mem.vram_aql_graph_bytes / (1024 * 1024),
                self.mem.gtt_ple_stage_bytes / (1024 * 1024),
                self.mem.gtt_step_io_bytes / (1024 * 1024),
                self.mem.gtt_kv_offload_bytes / (1024 * 1024),
                self.mem.ram_ple_bytes / (1024 * 1024),
                self.mem.ram_kv_offload_bytes / (1024 * 1024),
                self.mem.ram_qsa_mirror_bytes / (1024 * 1024),
                self.mem.ram_radix_snap_bytes / (1024 * 1024),
                self.mem.ram_moe_offload_bytes / (1024 * 1024),
                self.mem.disk_spill_bytes / (1024 * 1024),
            },
        ) catch {};
        out.print(
            "[PROF-MEM-PEAK] vram(weights={d}MiB state={d}MiB scratch={d}MiB kv={d}MiB qsa_ws={d}MiB qsa_stream={d}MiB moe_off={d}MiB aql={d}MiB) gtt={d}MiB ram={d}MiB disk={d}MiB\n",
            .{
                self.mem_peak.vram_weights_bytes / (1024 * 1024),
                self.mem_peak.vram_state_bytes / (1024 * 1024),
                self.mem_peak.vram_scratch_bytes / (1024 * 1024),
                self.mem_peak.vram_kv_bytes / (1024 * 1024),
                self.mem_peak.vram_qsa_ws_bytes / (1024 * 1024),
                self.mem_peak.vram_qsa_stream_bytes / (1024 * 1024),
                self.mem_peak.vram_moe_offload_bytes / (1024 * 1024),
                self.mem_peak.vram_aql_graph_bytes / (1024 * 1024),
                (self.mem_peak.gtt_ple_stage_bytes + self.mem_peak.gtt_step_io_bytes + self.mem_peak.gtt_kv_offload_bytes) / (1024 * 1024),
                (self.mem_peak.ram_ple_bytes + self.mem_peak.ram_kv_offload_bytes + self.mem_peak.ram_qsa_mirror_bytes + self.mem_peak.ram_radix_snap_bytes + self.mem_peak.ram_moe_offload_bytes) / (1024 * 1024),
                self.mem_peak.disk_spill_bytes / (1024 * 1024),
            },
        ) catch {};
        if (self.wantPhases()) {
            var any_phase = false;
            for (0..PhaseId.COUNT) |pi| {
                if (self.phase_gpu_counts[pi] > 0) {
                    any_phase = true;
                    break;
                }
            }
            if (any_phase) {
                out.print("[PROF-PHASES] (non-stalling AmdSignal GPU timestamps @100MHz):\n", .{}) catch {};
                for (0..PhaseId.COUNT) |pi| {
                    const cnt = self.phase_gpu_counts[pi];
                    if (cnt == 0) continue;
                    const p_id: PhaseId = @enumFromInt(pi);
                    const tot_ms = @as(f64, @floatFromInt(self.phase_gpu_ticks[pi])) / 100_000.0;
                    const avg_us = (tot_ms * 1000.0) / @as(f64, @floatFromInt(cnt));
                    out.print("  {s:10}: count={d:6} total={d:8.3}ms avg={d:8.2}us\n", .{ p_id.label(), cnt, tot_ms, avg_us }) catch {};
                }
            }
        }
        if (self.reqs.items.len > 0) {
            var completed: usize = 0;
            var cancelled: usize = 0;
            var preempted: usize = 0;
            var sum_wait_ms: f64 = 0;
            var sum_ttft_ms: f64 = 0;
            var sum_itl_ms: f64 = 0;
            var itl_cnt: usize = 0;
            for (self.reqs.items) |r| {
                if (r.enqueue_ns > 0 and r.admit_ns >= r.enqueue_ns) {
                    sum_wait_ms += @as(f64, @floatFromInt(r.admit_ns - r.enqueue_ns)) / 1.0e6;
                }
                if (r.first_tok_ns > r.enqueue_ns and r.enqueue_ns > 0) {
                    sum_ttft_ms += @as(f64, @floatFromInt(r.first_tok_ns - r.enqueue_ns)) / 1.0e6;
                }
                if (r.decode_steps > 0) {
                    sum_itl_ms += (@as(f64, @floatFromInt(r.itl_sum_ns)) / 1.0e6) / @as(f64, @floatFromInt(r.decode_steps));
                    itl_cnt += 1;
                }
                if (!r.active and !r.cancelled) completed += 1;
                if (r.cancelled) cancelled += 1;
                if (r.preempted) preempted += 1;
            }
            const n_req_f: f64 = @floatFromInt(self.reqs.items.len);
            out.print(
                "[PROF-REQS] tracked={d} completed={d} cancelled={d} preempted={d} avg_queue_wait={d:.3}ms avg_ttft={d:.2}ms avg_itl={d:.2}ms\n",
                .{
                    self.reqs.items.len,
                    completed,
                    cancelled,
                    preempted,
                    sum_wait_ms / n_req_f,
                    sum_ttft_ms / n_req_f,
                    if (itl_cnt > 0) sum_itl_ms / @as(f64, @floatFromInt(itl_cnt)) else 0.0,
                },
            ) catch {};
        }
        if (self.spec_steps_total > 0) {
            const spec_alpha: f64 = if (self.spec_proposed_total > 0)
                @as(f64, @floatFromInt(self.spec_accepted_total)) / @as(f64, @floatFromInt(self.spec_proposed_total))
            else
                0.0;
            const avg_tps: f64 = @as(f64, @floatFromInt(self.spec_accepted_total + self.spec_steps_total)) /
                @as(f64, @floatFromInt(self.spec_steps_total));
            out.print(
                "[PROF-SPEC] steps={d} proposed={d} accepted={d} alpha={d:.3} avg_tok_per_step={d:.2}\n",
                .{ self.spec_steps_total, self.spec_proposed_total, self.spec_accepted_total, spec_alpha, avg_tps },
            ) catch {};
        }
        out.flush() catch {};
    }

    fn appendJsonEscaped(alloc: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
        for (s) |ch| {
            switch (ch) {
                '"' => try out.appendSlice(alloc, "\\\""),
                '\\' => try out.appendSlice(alloc, "\\\\"),
                else => try out.append(alloc, ch),
            }
        }
    }

    fn appendMemJson(alloc: std.mem.Allocator, out: *std.ArrayList(u8), m: SubsystemMem) !void {
        try out.appendSlice(alloc, "{");
        inline for (@typeInfo(SubsystemMem).@"struct".field_names, 0..) |fname, i| {
            if (i > 0) try out.appendSlice(alloc, ",");
            const s = try std.fmt.allocPrint(alloc, "\"{s}\":{d}", .{ fname, @field(m, fname) });
            defer alloc.free(s);
            try out.appendSlice(alloc, s);
        }
        try out.appendSlice(alloc, "}");
    }

    pub fn formatJsonAlloc(self: *ProfSession, allocator: std.mem.Allocator) ![]u8 {
        self.mu.lock();
        defer self.mu.unlock();
        self.drainSmiEvents();

        const kfd_evicted_ms = ebpf_monitor.readKfdEvictedMs();
        const total_steps = self.steps_mega + self.steps_eager_graph + self.steps_dspark;
        const mean_step_ms: f64 = if (total_steps > 0)
            (@as(f64, @floatFromInt(self.steps_host_ns)) / 1.0e6) / @as(f64, @floatFromInt(total_steps))
        else
            0.0;
        const mean_gpu_ms: f64 = if (total_steps > 0)
            (@as(f64, @floatFromInt(self.steps_gpu_ticks)) / 100_000.0) / @as(f64, @floatFromInt(total_steps))
        else
            0.0;
        const mean_c: f64 = if (total_steps > 0)
            @as(f64, @floatFromInt(self.concurrent_step_sum)) / @as(f64, @floatFromInt(total_steps))
        else
            0.0;
        const skew_mean_us: f64 = if (self.tp_skew_samples > 0)
            (@as(f64, @floatFromInt(self.tp_skew_sum_ns)) / 1.0e3) / @as(f64, @floatFromInt(self.tp_skew_samples))
        else
            0.0;
        const now = nowMonotonicNs();

        var out = std.ArrayList(u8).empty;
        errdefer out.deinit(allocator);

        const hdr1 = try std.fmt.allocPrint(
            allocator,
            "{{\"mode\":\"{s}\",\"clock_ok\":{},\"gpu_tick_hz\":{d},\"ring_events\":{d},\"kfd_evicted_ms\":{d}," ++
                "\"smi\":{{\"fd\":{d},\"events_read\":{d},\"queue_evictions\":{d},\"migrations\":{d},\"page_faults\":{d},\"thermals\":{d}}}," ++
                "\"steps\":{{\"total\":{d},\"megakernel\":{d},\"dspark\":{d},\"eager_graph\":{d},\"graph_hits\":{d},\"ragged_mixed\":{d},\"mean_host_ms\":{d:.4},\"mean_gpu_ms\":{d:.4},\"ple_overlap_total_ms\":{d:.3},\"ple_overlap_steps\":{d}}},",
            .{
                @tagName(self.mode),
                self.clock_ok,
                self.gpu_tick_hz,
                self.ring.countRecorded(),
                kfd_evicted_ms,
                self.smi_fd,
                self.smi_events_read,
                self.smi_queue_evictions,
                self.smi_migrations,
                self.smi_page_faults,
                self.smi_thermals,
                total_steps,
                self.steps_mega,
                self.steps_dspark,
                self.steps_eager_graph,
                self.steps_graph_hits,
                self.steps_ragged_mixed,
                mean_step_ms,
                mean_gpu_ms,
                @as(f64, @floatFromInt(self.ple_overlap_ns)) / 1.0e6,
                self.ple_overlap_steps,
            },
        );
        defer allocator.free(hdr1);
        try out.appendSlice(allocator, hdr1);

        const spec_alpha: f64 = if (self.spec_proposed_total > 0)
            @as(f64, @floatFromInt(self.spec_accepted_total)) / @as(f64, @floatFromInt(self.spec_proposed_total))
        else
            0.0;
        const spec_avg_tok_per_step: f64 = if (self.spec_steps_total > 0)
            @as(f64, @floatFromInt(self.spec_accepted_total + self.spec_steps_total)) / @as(f64, @floatFromInt(self.spec_steps_total))
        else
            1.0;

        const hdr2 = try std.fmt.allocPrint(
            allocator,
            "\"concurrency\":{{\"active_c\":{d},\"active_decode\":{d},\"active_prefill\":{d},\"max_c\":{d},\"mean_c\":{d:.3}}}," ++
                "\"io_uring\":{{\"sse_enqueues\":{d},\"flushes\":{d},\"flush_total_ms\":{d:.3},\"flush_bytes\":{d}}}," ++
                "\"tp\":{{\"skew_samples\":{d},\"skew_mean_us\":{d:.2},\"skew_max_us\":{d:.2}}}," ++
                "\"spec\":{{\"steps\":{d},\"proposed\":{d},\"accepted\":{d},\"alpha\":{d:.3},\"avg_tok_per_step\":{d:.3}}}," ++
                "\"phases\":[",
            .{
                self.active_c_last,
                self.active_decode_last,
                self.active_prefill_last,
                self.max_concurrent_c,
                mean_c,
                self.io_uring_enqueues,
                self.io_uring_flushes,
                @as(f64, @floatFromInt(self.io_uring_flush_ns)) / 1.0e6,
                self.io_uring_flush_bytes,
                self.tp_skew_samples,
                skew_mean_us,
                @as(f64, @floatFromInt(self.tp_skew_max_ns)) / 1.0e3,
                self.spec_steps_total,
                self.spec_proposed_total,
                self.spec_accepted_total,
                spec_alpha,
                spec_avg_tok_per_step,
            },
        );
        defer allocator.free(hdr2);
        try out.appendSlice(allocator, hdr2);

        var first_phase = true;
        for (0..PhaseId.COUNT) |pi| {
            const cnt = self.phase_gpu_counts[pi];
            if (cnt == 0) continue;
            if (!first_phase) try out.appendSlice(allocator, ",");
            first_phase = false;
            const p_id: PhaseId = @enumFromInt(pi);
            const tot_ms = @as(f64, @floatFromInt(self.phase_gpu_ticks[pi])) / 100_000.0;
            const avg_us = (tot_ms * 1000.0) / @as(f64, @floatFromInt(cnt));
            const ps = try std.fmt.allocPrint(allocator, "{{\"name\":\"{s}\",\"count\":{d},\"total_ms\":{d:.4},\"avg_us\":{d:.2}}}", .{
                p_id.label(), cnt, tot_ms, avg_us,
            });
            defer allocator.free(ps);
            try out.appendSlice(allocator, ps);
        }

        try out.appendSlice(allocator, "],\"kernels\":[");
        for (self.kernel_stats.items, 0..) |ks, ki| {
            if (ki > 0) try out.appendSlice(allocator, ",");
            const tot_ms = @as(f64, @floatFromInt(ks.gpu_ticks)) / 100_000.0;
            try out.appendSlice(allocator, "{\"name\":\"");
            try appendJsonEscaped(allocator, &out, ks.name);
            const kstr = try std.fmt.allocPrint(allocator, "\",\"count\":{d},\"total_ms\":{d:.4}}}", .{
                ks.count, tot_ms,
            });
            defer allocator.free(kstr);
            try out.appendSlice(allocator, kstr);
        }

        try out.appendSlice(allocator, "],\"memory\":{\"live\":");
        try appendMemJson(allocator, &out, self.mem);
        try out.appendSlice(allocator, ",\"peak\":");
        try appendMemJson(allocator, &out, self.mem_peak);
        try out.appendSlice(allocator, "},\"requests\":[");

        const max_emit: usize = 64;
        const start_idx = self.reqs.items.len -| max_emit;
        for (self.reqs.items[start_idx..], 0..) |r, idx| {
            if (idx > 0) try out.appendSlice(allocator, ",");
            const end_ref = if (r.end_ns > 0) r.end_ns else if (r.last_tok_ns > 0) r.last_tok_ns else now;
            const total_ms: f64 = if (r.enqueue_ns > 0 and end_ref >= r.enqueue_ns) @as(f64, @floatFromInt(end_ref - r.enqueue_ns)) / 1.0e6 else 0.0;
            const queue_wait_ms: f64 = if (r.enqueue_ns > 0 and r.admit_ns >= r.enqueue_ns) @as(f64, @floatFromInt(r.admit_ns - r.enqueue_ns)) / 1.0e6 else 0.0;
            const ttft_ms: f64 = if (r.enqueue_ns > 0 and r.first_tok_ns >= r.enqueue_ns) @as(f64, @floatFromInt(r.first_tok_ns - r.enqueue_ns)) / 1.0e6 else 0.0;
            const pf_done = if (r.prefill_done_ns > 0) r.prefill_done_ns else r.first_tok_ns;
            const prefill_ms: f64 = if (r.admit_ns > 0 and pf_done >= r.admit_ns) @as(f64, @floatFromInt(pf_done - r.admit_ns)) / 1.0e6 else 0.0;
            const decode_ms: f64 = if (r.first_tok_ns > 0 and end_ref >= r.first_tok_ns) @as(f64, @floatFromInt(end_ref - r.first_tok_ns)) / 1.0e6 else 0.0;
            const itl_mean_ms: f64 = if (r.decode_steps > 0) (@as(f64, @floatFromInt(r.itl_sum_ns)) / 1.0e6) / @as(f64, @floatFromInt(r.decode_steps)) else 0.0;
            const itl_min_ms: f64 = if (r.decode_steps > 0 and r.itl_min_ns != std.math.maxInt(u64)) @as(f64, @floatFromInt(r.itl_min_ns)) / 1.0e6 else 0.0;
            const itl_max_ms: f64 = if (r.decode_steps > 0) @as(f64, @floatFromInt(r.itl_max_ns)) / 1.0e6 else 0.0;
            const uncached = r.prompt_tokens -| r.cached_tokens;
            const r_spec_alpha: f64 = if (r.spec_proposed > 0)
                @as(f64, @floatFromInt(r.spec_accepted)) / @as(f64, @floatFromInt(r.spec_proposed))
            else
                0.0;
            const r_spec_tps: f64 = if (r.spec_steps > 0)
                @as(f64, @floatFromInt(r.spec_accepted + r.spec_steps)) / @as(f64, @floatFromInt(r.spec_steps))
            else
                1.0;
            const rs = try std.fmt.allocPrint(
                allocator,
                "{{\"req_id\":{d},\"active\":{},\"cancelled\":{},\"preempted\":{},\"preempt_count\":{d}," ++
                    "\"queue_wait_ms\":{d:.3},\"ttft_ms\":{d:.3},\"prefill_ms\":{d:.3},\"decode_ms\":{d:.3},\"total_ms\":{d:.3}," ++
                    "\"itl_mean_ms\":{d:.3},\"itl_min_ms\":{d:.3},\"itl_max_ms\":{d:.3}," ++
                    "\"prompt_tokens\":{d},\"cached_tokens\":{d},\"uncached_tokens\":{d},\"output_tokens\":{d},\"context_len\":{d},\"radix_blocks\":{d}," ++
                    "\"spec_steps\":{d},\"spec_proposed\":{d},\"spec_accepted\":{d},\"spec_alpha\":{d:.3},\"spec_tok_per_step\":{d:.3}}}",
                .{
                    r.req_id,
                    r.active,
                    r.cancelled,
                    r.preempted,
                    r.preempt_count,
                    queue_wait_ms,
                    ttft_ms,
                    prefill_ms,
                    decode_ms,
                    total_ms,
                    itl_mean_ms,
                    itl_min_ms,
                    itl_max_ms,
                    r.prompt_tokens,
                    r.cached_tokens,
                    uncached,
                    r.output_tokens,
                    r.context_len,
                    r.radix_blocks,
                    r.spec_steps,
                    r.spec_proposed,
                    r.spec_accepted,
                    r_spec_alpha,
                    r_spec_tps,
                },
            );
            defer allocator.free(rs);
            try out.appendSlice(allocator, rs);
        }
        try out.appendSlice(allocator, "]}");
        return out.toOwnedSlice(allocator);
    }

    pub fn printSummaryDebug(self: *ProfSession) void {
        const DebugOut = struct {
            pub fn print(_: @This(), comptime fmt: []const u8, args: anytype) !void {
                std.debug.print(fmt, args);
            }
            pub fn flush(_: @This()) !void {}
        };
        self.printSummary(DebugOut{});
    }
};

test "ProfRing push wraps cleanly and USDT probe emits without error" {
    var ring = ProfRing{};
    usdtProbe2("hix2", "unit_test_2", 1, 2);
    usdtProbe4("hix2", "unit_test_4", 1, 2, 3, 4);
    for (0..RING_CAP + 37) |i| {
        ring.push(.{
            .ts_ns = @intCast(i),
            .req_id = @intCast(i),
            .kind = @intFromEnum(EventKind.step_end),
        });
    }
    try std.testing.expectEqual(@as(usize, RING_CAP), ring.countRecorded());
    try std.testing.expectEqual(@as(u64, RING_CAP + 36), ring.buf[36].req_id);
}

test "ProfMode parsing, peak memory tracking, and JSON telemetry snapshot" {
    try std.testing.expectEqual(ProfMode.off, parseProfModeStr("off").?);
    try std.testing.expectEqual(ProfMode.step, parseProfModeStr("step").?);
    try std.testing.expectEqual(ProfMode.phase, parseProfModeStr("phase").?);
    try std.testing.expectEqual(ProfMode.full, parseProfModeStr("full").?);
    try std.testing.expect(parseProfModeStr("bogus") == null);

    setCliProfMode(.full);
    defer setCliProfMode(.off);
    try std.testing.expectEqual(ProfMode.full, parseProfModeEnv());

    const DummyDev = struct {
        fn noopSetProf(_: *anyopaque, _: hal.QueueHandle, _: bool) void {}
        fn dummyReadTs(_: *anyopaque, sig: *const hal.Signal) hal.SignalTimestamps {
            return .{ .start_ts = sig.handle_va * 1000, .end_ts = sig.handle_va * 1000 + 250 };
        }
    };
    const vtable = hal.DeviceHAL.VTable{
        .initDevices = undefined,
        .deinit = undefined,
        .allocMem = undefined,
        .importDmabuf = undefined,
        .freeMem = undefined,
        .enablePeerAccess = undefined,
        .loadHsaco = undefined,
        .getKernel = undefined,
        .createQueue = undefined,
        .destroyQueue = undefined,
        .submitKernel = undefined,
        .submitKernelEx = undefined,
        .flushQueue = undefined,
        .submitBarrier = undefined,
        .waitSignal = undefined,
        .pollSignal = undefined,
        .submitCopyAsync = undefined,
        .submitCopyBatchAsync = undefined,
        .copyH2D = undefined,
        .copyD2H = undefined,
        .allocSignal = struct {
            var next_id: u64 = 1;
            fn f(_: *anyopaque, _: u32) hal.Error!hal.Signal {
                const id = next_id;
                next_id += 1;
                return .{ .handle_va = id, .host_ptr = null };
            }
        }.f,
        .freeSignal = struct {
            fn f(_: *anyopaque, _: u32, _: hal.Signal) void {}
        }.f,
        .simdCount = undefined,
        .gfxTarget = undefined,
        .beginGraphCapture = undefined,
        .endGraphCapture = undefined,
        .replayGraph = undefined,
        .setQueueProfiling = DummyDev.noopSetProf,
        .readSignalTs = DummyDev.dummyReadTs,
    };
    var dummy_ctx: u8 = 0;
    const dev = hal.DeviceHAL{ .ctx = @ptrCast(&dummy_ctx), .vtable = &vtable };
    const sess = try ProfSession.init(std.testing.allocator, dev, .{ .dev_idx = 0, .idx = 0 }, .full);
    defer sess.deinit(true);

    sess.onEnqueue(42, 128);
    sess.onAdmit(42, 64);
    sess.onReqContext(42, 129, 9);
    sess.onPreempt(42);
    sess.onToken(42, 100, false);
    sess.onSpecStep(42, 3, 2);
    sess.onToken(42, 101, true);
    sess.onIoUringFlush(512, 15_000);
    sess.onTpSkew(4_500);
    sess.recordStepEx(1_200_000, 90_000, 1, 1, 16, false, true, false, 80_000);
    sess.updateMem(.{ .vram_weights_bytes = 200, .vram_scratch_bytes = 500, .disk_spill_bytes = 128 });
    sess.updateMem(.{ .vram_weights_bytes = 200, .vram_scratch_bytes = 100, .disk_spill_bytes = 64 });

    try std.testing.expectEqual(@as(u64, 500), sess.mem_peak.vram_scratch_bytes);
    try std.testing.expectEqual(@as(u64, 100), sess.mem.vram_scratch_bytes);
    try std.testing.expectEqual(@as(u64, 128), sess.mem_peak.disk_spill_bytes);

    const json = try sess.formatJsonAlloc(std.testing.allocator);
    defer std.testing.allocator.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"mode\":\"full\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"ragged_mixed\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"preempt_count\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"radix_blocks\":9") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"vram_scratch_bytes\":500") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"spec_steps\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"spec_proposed\":3") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"spec_accepted\":2") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"spec_alpha\":0.667") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"spec_tok_per_step\":3.000") != null);
}
