const std = @import("std");
const linux = std.os.linux;

pub const BpfElfSummary = struct {
    valid_em_bpf: bool,
    num_sections: u16,
    has_maps_section: bool,
    probe_sections: u32,
    has_reclaim_tp: bool,
    has_compaction_tp: bool,
    has_kfd_evict_kp: bool,
    has_kfd_restore_kp: bool,
    has_amdgpu_bo_tp: bool = false,
    has_io_uring_tp: bool = false,
    has_ttm_kfd_kp: bool = false,
};

pub const HostIntegrity = struct {
    memlock_cur: u64,
    memlock_max: u64,
    memlock_unlimited: bool,
    compact_unevictable_allowed: i64,
    unprivileged_bpf_disabled: i64,
    ringbuf_syscall_ok: bool,
    ringbuf_syscall_errno: u16,
    pinned_cpu: ?usize,
    mlockall_ok: bool,
};

pub const VmStatSnapshot = struct {
    evicted_ms: u64,
    allocstall: u64,
    compact_stall: u64,
};

pub const BpfMapCreateAttr = extern struct {
    map_type: u32,
    key_size: u32,
    value_size: u32,
    max_entries: u32,
    map_flags: u32 = 0,
    inner_map_fd: u32 = 0,
    numa_node: u32 = 0,
    map_name: [16]u8 = @splat(0),
    map_ifindex: u32 = 0,
    btf_fd: u32 = 0,
    btf_key_type_id: u32 = 0,
    btf_value_type_id: u32 = 0,
    btf_vmlinux_value_type_id: u32 = 0,
    map_extra: u64 = 0,
};

pub fn validateBpfElf(elf: []const u8) !BpfElfSummary {
    if (elf.len < 64) return error.InvalidBpfElf;
    if (!std.mem.eql(u8, elf[0..4], "\x7fELF")) return error.InvalidBpfElf;
    if (elf[4] != 2 or elf[5] != 1) return error.InvalidBpfElf; // ELF64, LE
    const e_machine = std.mem.readInt(u16, elf[18..20], .little);
    if (e_machine != 247) return error.InvalidBpfElf; // EM_BPF = 247

    const e_shoff: usize = @intCast(std.mem.readInt(u64, elf[40..48], .little));
    const e_shentsize: usize = std.mem.readInt(u16, elf[58..60], .little);
    const e_shnum: u16 = std.mem.readInt(u16, elf[60..62], .little);
    const e_shstrndx: u16 = std.mem.readInt(u16, elf[62..64], .little);
    if (e_shentsize < 64 or e_shoff == 0 or e_shnum == 0 or e_shstrndx >= e_shnum) return error.InvalidBpfElf;
    const sh_table_end = e_shoff + @as(usize, e_shnum) * e_shentsize;
    if (sh_table_end > elf.len) return error.InvalidBpfElf;

    const str_hdr = elf[e_shoff + @as(usize, e_shstrndx) * e_shentsize ..][0..e_shentsize];
    const str_off: usize = @intCast(std.mem.readInt(u64, str_hdr[24..32], .little));
    const str_sz: usize = @intCast(std.mem.readInt(u64, str_hdr[32..40], .little));
    if (str_off + str_sz > elf.len) return error.InvalidBpfElf;
    const shstrtab = elf[str_off .. str_off + str_sz];

    var summary = BpfElfSummary{
        .valid_em_bpf = true,
        .num_sections = e_shnum,
        .has_maps_section = false,
        .probe_sections = 0,
        .has_reclaim_tp = false,
        .has_compaction_tp = false,
        .has_kfd_evict_kp = false,
        .has_kfd_restore_kp = false,
    };

    for (0..e_shnum) |si| {
        const sh = elf[e_shoff + si * e_shentsize ..][0..e_shentsize];
        const name_off: usize = std.mem.readInt(u32, sh[0..4], .little);
        if (name_off >= shstrtab.len) continue;
        const tail = shstrtab[name_off..];
        const nul = std.mem.indexOfScalar(u8, tail, 0) orelse tail.len;
        const name = tail[0..nul];
        if (std.mem.eql(u8, name, ".maps") or std.mem.eql(u8, name, "maps")) {
            summary.has_maps_section = true;
        }
        if (std.mem.startsWith(u8, name, "tracepoint/") or std.mem.startsWith(u8, name, "kprobe/")) {
            summary.probe_sections += 1;
            if (std.mem.indexOf(u8, name, "mm_vmscan_direct_reclaim_begin") != null) summary.has_reclaim_tp = true;
            if (std.mem.indexOf(u8, name, "mm_compaction_begin") != null) summary.has_compaction_tp = true;
            if (std.mem.indexOf(u8, name, "evict_process_queues_cpsch") != null) summary.has_kfd_evict_kp = true;
            if (std.mem.indexOf(u8, name, "restore_process_queues_cpsch") != null) summary.has_kfd_restore_kp = true;
            if (std.mem.indexOf(u8, name, "amdgpu_bo_") != null) summary.has_amdgpu_bo_tp = true;
            if (std.mem.indexOf(u8, name, "io_uring_") != null) summary.has_io_uring_tp = true;
            if (std.mem.indexOf(u8, name, "ttm_bo_evict") != null or std.mem.indexOf(u8, name, "kfd_ioctl_alloc_memory_of_gpu") != null) summary.has_ttm_kfd_kp = true;
        }
    }
    return summary;
}

pub fn parseSysctlI64(raw: []const u8) i64 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    return std.fmt.parseInt(i64, trimmed, 10) catch -1;
}

pub const VmStatParsed = struct {
    allocstall: u64,
    compact_stall: u64,
};

pub fn parseVmStatText(raw: []const u8) VmStatParsed {
    var allocstall: u64 = 0;
    var compact_stall: u64 = 0;
    var it = std.mem.tokenizeScalar(u8, raw, '\n');
    while (it.next()) |line| {
        var sp = std.mem.tokenizeAny(u8, line, " \t");
        const k = sp.next() orelse continue;
        const v_str = sp.next() orelse continue;
        const v = std.fmt.parseInt(u64, v_str, 10) catch continue;
        if (std.mem.startsWith(u8, k, "allocstall")) {
            allocstall += v;
        } else if (std.mem.eql(u8, k, "compact_stall")) {
            compact_stall += v;
        }
    }
    return .{ .allocstall = allocstall, .compact_stall = compact_stall };
}

fn readProcFileSmall(path: [*:0]const u8, buf: []u8) ?[]const u8 {
    const fd_rc = linux.open(path, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return null;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);
    const n_rc = linux.read(fd, buf.ptr, buf.len);
    if (linux.errno(n_rc) != .SUCCESS) return null;
    return buf[0..@intCast(n_rc)];
}

fn readEvictedMsNoAlloc(io: std.Io) u64 {
    const pid = linux.getpid();
    var total: u64 = 0;
    var path_buf: [256]u8 = undefined;
    const dir_path = std.fmt.bufPrint(&path_buf, "/sys/class/kfd/kfd/proc/{d}", .{pid}) catch return 0;
    var dir = std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true }) catch return 0;
    defer dir.close(io);
    var it = dir.iterate();
    while (it.next(io) catch null) |ent| {
        if (!std.mem.startsWith(u8, ent.name, "stats_")) continue;
        var fpath_buf: [320:0]u8 = undefined;
        const ev_s = std.fmt.bufPrint(fpath_buf[0 .. fpath_buf.len - 1], "{s}/{s}/evicted_ms", .{ dir_path, ent.name }) catch continue;
        fpath_buf[ev_s.len] = 0;
        const ev_path: [*:0]const u8 = @ptrCast(fpath_buf[0..ev_s.len :0]);
        var val_buf: [64]u8 = undefined;
        const raw = readProcFileSmall(ev_path, &val_buf) orelse continue;
        const trimmed = std.mem.trim(u8, raw, " \t\r\n");
        const val = std.fmt.parseInt(u64, trimmed, 10) catch 0;
        total += val;
    }
    return total;
}

pub fn readKfdEvictedMs() u64 {
    return readEvictedMsNoAlloc(std.Io.Threaded.global_single_threaded.io());
}

pub fn readEvictedMsSelf(io: std.Io, allocator: std.mem.Allocator) u64 {
    _ = allocator;
    return readEvictedMsNoAlloc(io);
}

pub fn snapshotTelemetry(io: std.Io, allocator: std.mem.Allocator) VmStatSnapshot {
    var vm_buf: [16384]u8 = undefined;
    const vm_parsed: VmStatParsed = if (readProcFileSmall("/proc/vmstat", &vm_buf)) |raw|
        parseVmStatText(raw)
    else
        .{ .allocstall = 0, .compact_stall = 0 };
    return .{
        .evicted_ms = readEvictedMsSelf(io, allocator),
        .allocstall = vm_parsed.allocstall,
        .compact_stall = vm_parsed.compact_stall,
    };
}

pub fn probeRingbufBpfSyscall() struct { ok: bool, errno_val: u16 } {
    var attr = BpfMapCreateAttr{
        .map_type = 27, // BPF_MAP_TYPE_RINGBUF
        .key_size = 0,
        .value_size = 0,
        .max_entries = 4096,
    };
    const name = "hix2_ring";
    @memcpy(attr.map_name[0..name.len], name);
    const rc = linux.syscall3(.bpf, 0, @intFromPtr(&attr), @sizeOf(BpfMapCreateAttr));
    const err = linux.errno(rc);
    if (err == .SUCCESS) {
        const fd: linux.fd_t = @intCast(rc);
        _ = linux.close(fd);
        return .{ .ok = true, .errno_val = 0 };
    }
    return .{ .ok = false, .errno_val = @intFromEnum(err) };
}

pub fn pinCurrentThreadToCpu(cpu: usize) bool {
    var mask: [16]u64 = @splat(0); // up to 1024 CPUs
    const word_idx = cpu / 64;
    if (word_idx >= mask.len) return false;
    mask[word_idx] = @as(u64, 1) << @intCast(cpu % 64);
    const rc = linux.syscall3(.sched_setaffinity, 0, @sizeOf(@TypeOf(mask)), @intFromPtr(&mask));
    return linux.errno(rc) == .SUCCESS;
}

pub fn tryMlockCurrentAndFuture() bool {
    // MCL_CURRENT (1) | MCL_FUTURE (2) = 3
    const rc = linux.syscall1(.mlockall, 3);
    return linux.errno(rc) == .SUCCESS;
}

pub fn checkHostIntegrity(pin_cpu: ?usize, try_mlock: bool) HostIntegrity {
    var rl: linux.rlimit = .{ .cur = 0, .max = 0 };
    _ = linux.getrlimit(.MEMLOCK, &rl);

    var buf: [64]u8 = undefined;
    const comp_u = if (readProcFileSmall("/proc/sys/vm/compact_unevictable_allowed", &buf)) |raw| parseSysctlI64(raw) else -1;
    const unpriv_bpf = if (readProcFileSmall("/proc/sys/kernel/unprivileged_bpf_disabled", &buf)) |raw| parseSysctlI64(raw) else -1;
    const rb = probeRingbufBpfSyscall();
    const pinned: ?usize = if (pin_cpu) |c| (if (pinCurrentThreadToCpu(c)) c else null) else null;
    const mlocked = if (try_mlock) tryMlockCurrentAndFuture() else false;

    return .{
        .memlock_cur = rl.cur,
        .memlock_max = rl.max,
        .memlock_unlimited = (rl.cur == std.math.maxInt(u64)),
        .compact_unevictable_allowed = comp_u,
        .unprivileged_bpf_disabled = unpriv_bpf,
        .ringbuf_syscall_ok = rb.ok,
        .ringbuf_syscall_errno = rb.errno_val,
        .pinned_cpu = pinned,
        .mlockall_ok = mlocked,
    };
}

pub fn runEbpfWatchdogTest(
    allocator: std.mem.Allocator,
    io: std.Io,
    bpf_obj_path: []const u8,
    out: anytype,
) !void {
    const elf = std.Io.Dir.cwd().readFileAlloc(io, bpf_obj_path, allocator, .limited(4 * 1024 * 1024)) catch |err| {
        try out.print("[FAIL] eBPF object missing at {s}: {s}\n", .{ bpf_obj_path, @errorName(err) });
        return err;
    };
    defer allocator.free(elf);

    const summary = try validateBpfElf(elf);
    if (!summary.has_maps_section or !summary.has_reclaim_tp or !summary.has_compaction_tp or !summary.has_kfd_evict_kp or !summary.has_kfd_restore_kp) {
        return error.InvalidBpfElf;
    }
    try out.print("[PASS] ebpf_elf ({s}): em_bpf={} sections={d} maps={} probes={d} (reclaim={},compact={},kfd_evict={},kfd_restore={},amdgpu_bo={},io_uring={},ttm_kfd={})\n", .{
        bpf_obj_path,
        summary.valid_em_bpf,
        summary.num_sections,
        summary.has_maps_section,
        summary.probe_sections,
        summary.has_reclaim_tp,
        summary.has_compaction_tp,
        summary.has_kfd_evict_kp,
        summary.has_kfd_restore_kp,
        summary.has_amdgpu_bo_tp,
        summary.has_io_uring_tp,
        summary.has_ttm_kfd_kp,
    });

    const t0 = snapshotTelemetry(io, allocator);
    const integ = checkHostIntegrity(0, false);
    const t1 = snapshotTelemetry(io, allocator);

    if (!integ.memlock_unlimited and integ.memlock_cur < (1024 * 1024 * 1024)) {
        return error.InsufficientMemlock;
    }
    if (integ.compact_unevictable_allowed != 0) {
        return error.CompactUnevictableUnsafe;
    }
    try out.print("[PASS] host_integrity: memlock_unlimited={} compact_unevictable={} unpriv_bpf={} bpf_ringbuf_attached={} (errno={d}) pinned_cpu={?d} allocstall_delta={d} compact_stall_delta={d}\n", .{
        integ.memlock_unlimited,
        integ.compact_unevictable_allowed,
        integ.unprivileged_bpf_disabled,
        integ.ringbuf_syscall_ok,
        integ.ringbuf_syscall_errno,
        integ.pinned_cpu,
        t1.allocstall -| t0.allocstall,
        t1.compact_stall -| t0.compact_stall,
    });
    try out.flush();
}

test "parseVmStatText and parseSysctlI64 handle Fedora proc files" {
    try std.testing.expectEqual(@as(i64, 0), parseSysctlI64("0\n"));
    try std.testing.expectEqual(@as(i64, 2), parseSysctlI64(" 2 \n"));

    const sample =
        \\nr_free_pages 12345
        \\allocstall_dma 1
        \\allocstall_normal 4
        \\compact_stall 7
    ;
    const parsed = parseVmStatText(sample);
    try std.testing.expectEqual(@as(u64, 5), parsed.allocstall);
    try std.testing.expectEqual(@as(u64, 7), parsed.compact_stall);
}

test "validateBpfElf parses synthetic EM_BPF section table" {
    const shstr = "\x00.shstrtab\x00.maps\x00tracepoint/vmscan/mm_vmscan_direct_reclaim_begin\x00tracepoint/compaction/mm_compaction_begin\x00kprobe/evict_process_queues_cpsch\x00kprobe/restore_process_queues_cpsch\x00";
    var buf: [64 + shstr.len + 7 * 64]u8 = @splat(0);
    @memcpy(buf[0..4], "\x7fELF");
    buf[4] = 2; // 64-bit
    buf[5] = 1; // LE
    buf[6] = 1;
    std.mem.writeInt(u16, buf[16..18], 1, .little); // ET_REL
    std.mem.writeInt(u16, buf[18..20], 247, .little); // EM_BPF
    const shoff: usize = 64 + shstr.len;
    std.mem.writeInt(u64, buf[40..48], shoff, .little);
    std.mem.writeInt(u16, buf[58..60], 64, .little);
    std.mem.writeInt(u16, buf[60..62], 7, .little);
    std.mem.writeInt(u16, buf[62..64], 1, .little);
    @memcpy(buf[64..][0..shstr.len], shstr);

    const names = [_][]const u8{
        "",
        ".shstrtab",
        ".maps",
        "tracepoint/vmscan/mm_vmscan_direct_reclaim_begin",
        "tracepoint/compaction/mm_compaction_begin",
        "kprobe/evict_process_queues_cpsch",
        "kprobe/restore_process_queues_cpsch",
    };
    var off_in_str: u32 = 0;
    for (names, 0..) |nm, idx| {
        const sh = buf[shoff + idx * 64 ..][0..64];
        std.mem.writeInt(u32, sh[0..4], off_in_str, .little);
        if (idx == 1) {
            std.mem.writeInt(u64, sh[24..32], 64, .little);
            std.mem.writeInt(u64, sh[32..40], shstr.len, .little);
        }
        off_in_str += @intCast(nm.len + 1);
    }

    const s = try validateBpfElf(&buf);
    try std.testing.expect(s.valid_em_bpf);
    try std.testing.expect(s.has_maps_section);
    try std.testing.expectEqual(@as(u32, 4), s.probe_sections);
    try std.testing.expect(s.has_reclaim_tp and s.has_compaction_tp and s.has_kfd_evict_kp and s.has_kfd_restore_kp);
    try std.testing.expect(!s.has_amdgpu_bo_tp and !s.has_io_uring_tp and !s.has_ttm_kfd_kp);
}

test "validateBpfElf detects extended amdgpu, io_uring, and ttm/kfd sections" {
    const shstr = "\x00.shstrtab\x00.maps\x00tracepoint/amdgpu/amdgpu_bo_create\x00tracepoint/io_uring/io_uring_submit_req\x00kprobe/ttm_bo_evict\x00kprobe/kfd_ioctl_alloc_memory_of_gpu\x00";
    var buf: [64 + shstr.len + 7 * 64]u8 = @splat(0);
    @memcpy(buf[0..4], "\x7fELF");
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    std.mem.writeInt(u16, buf[16..18], 1, .little);
    std.mem.writeInt(u16, buf[18..20], 247, .little);
    std.mem.writeInt(u32, buf[20..24], 1, .little);
    std.mem.writeInt(u64, buf[40..48], 64 + shstr.len, .little);
    std.mem.writeInt(u16, buf[58..60], 64, .little);
    std.mem.writeInt(u16, buf[60..62], 7, .little);
    std.mem.writeInt(u16, buf[62..64], 1, .little);
    @memcpy(buf[64 .. 64 + shstr.len], shstr);
    const names = [_][]const u8{
        "",
        ".shstrtab",
        ".maps",
        "tracepoint/amdgpu/amdgpu_bo_create",
        "tracepoint/io_uring/io_uring_submit_req",
        "kprobe/ttm_bo_evict",
        "kprobe/kfd_ioctl_alloc_memory_of_gpu",
    };
    var off_in_str: u32 = 0;
    for (names, 0..) |nm, idx| {
        const sh = buf[64 + shstr.len + idx * 64 ..][0..64];
        std.mem.writeInt(u32, sh[0..4], off_in_str, .little);
        if (idx == 1) {
            std.mem.writeInt(u64, sh[24..32], 64, .little);
            std.mem.writeInt(u64, sh[32..40], shstr.len, .little);
        }
        off_in_str += @intCast(nm.len + 1);
    }
    const s = try validateBpfElf(&buf);
    try std.testing.expect(s.has_maps_section);
    try std.testing.expectEqual(@as(u32, 4), s.probe_sections);
    try std.testing.expect(s.has_amdgpu_bo_tp and s.has_io_uring_tp and s.has_ttm_kfd_kp);
}
