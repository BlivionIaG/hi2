const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const ebpf_monitor = @import("../sched/ebpf_monitor.zig");

/// Maximum GPUs tracked in a fixed-size telemetry snapshot (matches `abi.HIX2_TP_MAX_WORLD`).
pub const MAX_GPUS: usize = 8;

/// Minimum interval between consecutive sysfs samples while scrapes are active.
pub const SAMPLE_INTERVAL_NS: i64 = 500_000_000; // 500 ms

/// Duration after the most recent `GET /metrics` scrape during which background polling remains active.
pub const ACTIVE_WINDOW_NS: i64 = 10_000_000_000; // 10 s

const DEFAULT_SYSFS_DRM_ROOT = "/sys/class/drm";
const Fd = if (builtin.os.tag == .linux) linux.fd_t else i32;

pub const GpuTarget = struct {
    gpu_index: u32,
    drm_render_minor: u32,
};

pub const GpuTelemetrySample = struct {
    valid: bool = false,
    gpu_index: u32 = 0,
    drm_render_minor: u32 = 0,
    temp_edge_c: ?f64 = null,
    temp_junction_c: ?f64 = null,
    temp_mem_c: ?f64 = null,
    power_watts: ?f64 = null,
    power_cap_watts: ?f64 = null,
    clock_sclk_mhz: ?f64 = null,
    clock_mclk_mhz: ?f64 = null,
    voltage_vddgfx_v: ?f64 = null,
    fan_rpm: ?u64 = null,
    vram_used_bytes: ?u64 = null,
    vram_total_bytes: ?u64 = null,
    gtt_used_bytes: ?u64 = null,
    gtt_total_bytes: ?u64 = null,
    gpu_busy_percent: ?u64 = null,
    mem_busy_percent: ?u64 = null,
    pcie_link_speed_gts: ?f64 = null,
    pcie_link_width: ?u32 = null,
};

pub const TelemetrySnapshot = struct {
    num_gpus: usize = 0,
    gpus: [MAX_GPUS]GpuTelemetrySample = @splat(.{}),
    kfd_evicted_ms: ?u64 = null,
    sample_ts_ns: i64 = 0,
};

const FutexMutex = struct {
    state: std.atomic.Value(u32) = .init(0),

    fn lock(self: *FutexMutex) void {
        if (comptime builtin.os.tag != .linux) return;
        if (self.state.cmpxchgWeak(0, 1, .acquire, .monotonic) == null) return;
        while (true) {
            if (self.state.swap(2, .acquire) == 0) return;
            _ = linux.futex_4arg(&self.state.raw, .{ .cmd = .WAIT, .private = true }, 2, null);
        }
    }

    fn unlock(self: *FutexMutex) void {
        if (comptime builtin.os.tag != .linux) return;
        if (self.state.swap(0, .release) == 2) {
            _ = linux.futex_3arg(&self.state.raw, .{ .cmd = .WAKE, .private = true }, 1);
        }
    }
};

fn monotonicNs() i64 {
    if (comptime builtin.os.tag != .linux) return 0;
    var ts: linux.timespec = undefined;
    _ = linux.clock_gettime(.MONOTONIC, &ts);
    return @as(i64, @intCast(ts.sec)) * 1_000_000_000 + @as(i64, @intCast(ts.nsec));
}

fn openReadOnly(path_z: [*:0]const u8) ?Fd {
    if (comptime builtin.os.tag != .linux) return null;
    const rc = linux.open(path_z, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    return @intCast(rc);
}

fn closeFdOpt(fd_opt: *?Fd) void {
    if (fd_opt.*) |fd| {
        if (comptime builtin.os.tag == .linux) {
            _ = linux.close(fd);
        }
        fd_opt.* = null;
    }
}

fn preadSmall(fd: Fd, buf: []u8) ?[]const u8 {
    if (comptime builtin.os.tag != .linux) return null;
    while (true) {
        const rc = linux.pread(fd, buf.ptr, buf.len, 0);
        const err = linux.errno(rc);
        if (err == .INTR) continue;
        if (err != .SUCCESS) return null;
        const n: usize = @intCast(rc);
        if (n == 0) return null;
        return buf[0..n];
    }
}

fn readSmallOnce(path_z: [*:0]const u8, buf: []u8) ?[]const u8 {
    var fd_opt = openReadOnly(path_z);
    const fd = fd_opt orelse return null;
    defer closeFdOpt(&fd_opt);
    return preadSmall(fd, buf);
}

pub fn parseSysfsU64(raw: []const u8) ?u64 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    return std.fmt.parseInt(u64, trimmed, 10) catch null;
}

pub fn parseSysfsI64(raw: []const u8) ?i64 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    return std.fmt.parseInt(i64, trimmed, 10) catch null;
}

pub fn parseSysfsF64Scaled(raw: []const u8, scale: f64) ?f64 {
    if (scale == 0.0) return null;
    const v = parseSysfsI64(raw) orelse return null;
    return @as(f64, @floatFromInt(v)) / scale;
}

/// Parses the active (`*`-marked) frequency in MHz from amdgpu `pp_dpm_sclk` / `pp_dpm_mclk`.
/// Example inputs: `"S: 0Mhz *\n1: 500Mhz \n"` or `"0: 96Mhz *\n1: 456Mhz \n"`.
pub fn parsePpDpmActiveMhz(raw: []const u8) ?f64 {
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;
        if (std.mem.indexOfScalar(u8, trimmed, '*') == null) continue;

        const after_colon = if (std.mem.indexOfScalar(u8, trimmed, ':')) |c_idx|
            trimmed[c_idx + 1 ..]
        else
            trimmed;

        var toks = std.mem.tokenizeAny(u8, after_colon, " \t");
        while (toks.next()) |tok| {
            if (std.mem.eql(u8, tok, "*")) continue;
            const clean_tok = std.mem.trimEnd(u8, tok, "*");
            var num_end: usize = 0;
            var has_digit = false;
            while (num_end < clean_tok.len) : (num_end += 1) {
                const ch = clean_tok[num_end];
                if (ch >= '0' and ch <= '9') {
                    has_digit = true;
                } else if (ch == '.') {
                    // allow decimal MHz
                } else {
                    break;
                }
            }
            if (!has_digit) continue;
            const unit = clean_tok[num_end..];
            if (unit.len > 0 and !std.ascii.eqlIgnoreCase(unit, "mhz")) continue;
            const val = std.fmt.parseFloat(f64, clean_tok[0..num_end]) catch continue;
            if (std.math.isFinite(val)) return val;
        }
    }
    return null;
}

/// Parses PCIe link speed in GT/s from sysfs `current_link_speed` (e.g. `"16.0 GT/s PCIe"` -> `16.0`).
pub fn parsePcieLinkSpeedGts(raw: []const u8) ?f64 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    var num_end: usize = 0;
    var has_digit = false;
    while (num_end < trimmed.len) : (num_end += 1) {
        const ch = trimmed[num_end];
        if (ch >= '0' and ch <= '9') {
            has_digit = true;
        } else if (ch == '.') {
            // decimal separator
        } else {
            break;
        }
    }
    if (!has_digit) return null;
    const val = std.fmt.parseFloat(f64, trimmed[0..num_end]) catch return null;
    if (!std.math.isFinite(val) or val < 0.0) return null;
    return val;
}

const GpuFdReader = struct {
    valid: bool = false,
    gpu_index: u32 = 0,
    drm_render_minor: u32 = 0,

    // hwmon fds
    temp_edge_fd: ?Fd = null,
    temp_junction_fd: ?Fd = null,
    temp_mem_fd: ?Fd = null,
    power_avg_fd: ?Fd = null,
    power_input_fd: ?Fd = null,
    power_cap_fd: ?Fd = null,
    freq_sclk_fd: ?Fd = null,
    freq_mclk_fd: ?Fd = null,
    vddgfx_fd: ?Fd = null,
    fan_fd: ?Fd = null,

    // drm device fds
    vram_used_fd: ?Fd = null,
    vram_total_fd: ?Fd = null,
    gtt_used_fd: ?Fd = null,
    gtt_total_fd: ?Fd = null,
    gpu_busy_fd: ?Fd = null,
    mem_busy_fd: ?Fd = null,
    pcie_speed_fd: ?Fd = null,
    pcie_width_fd: ?Fd = null,
    pp_dpm_sclk_fd: ?Fd = null,
    pp_dpm_mclk_fd: ?Fd = null,

    fn openAttrZ(dir_path: []const u8, attr_name: []const u8) ?Fd {
        var path_buf: [512:0]u8 = undefined;
        const p = std.fmt.bufPrint(path_buf[0..path_buf.len], "{s}/{s}", .{ dir_path, attr_name }) catch return null;
        if (p.len >= path_buf.len) return null;
        path_buf[p.len] = 0;
        return openReadOnly(@ptrCast(path_buf[0..p.len :0]));
    }

    fn readAttrZ(dir_path: []const u8, attr_name: []const u8, buf: []u8) ?[]const u8 {
        var path_buf: [512:0]u8 = undefined;
        const p = std.fmt.bufPrint(path_buf[0..path_buf.len], "{s}/{s}", .{ dir_path, attr_name }) catch return null;
        if (p.len >= path_buf.len) return null;
        path_buf[p.len] = 0;
        return readSmallOnce(@ptrCast(path_buf[0..p.len :0]), buf);
    }

    fn resolveHwmonDir(dev_path: []const u8, out_buf: []u8) ?[]const u8 {
        if (comptime builtin.os.tag != .linux) return null;
        var parent_buf: [384]u8 = undefined;
        const hwmon_parent = std.fmt.bufPrint(&parent_buf, "{s}/hwmon", .{dev_path}) catch return null;
        const io = std.Io.Threaded.global_single_threaded.io();
        var dir = std.Io.Dir.openDirAbsolute(io, hwmon_parent, .{ .iterate = true }) catch return null;
        defer dir.close(io);
        var it = dir.iterate();
        while (it.next(io) catch null) |ent| {
            if (!std.mem.startsWith(u8, ent.name, "hwmon")) continue;
            return std.fmt.bufPrint(out_buf, "{s}/{s}", .{ hwmon_parent, ent.name }) catch return null;
        }
        return null;
    }

    fn openForGpu(target: GpuTarget, sysfs_drm_root: []const u8) GpuFdReader {
        var r = GpuFdReader{
            .valid = (target.drm_render_minor > 0),
            .gpu_index = target.gpu_index,
            .drm_render_minor = target.drm_render_minor,
        };
        if (comptime builtin.os.tag != .linux) return r;
        if (target.drm_render_minor == 0) return r;

        var dev_buf: [384]u8 = undefined;
        const dev_path = std.fmt.bufPrint(&dev_buf, "{s}/renderD{d}/device", .{ sysfs_drm_root, target.drm_render_minor }) catch return r;

        r.vram_used_fd = openAttrZ(dev_path, "mem_info_vram_used");
        r.vram_total_fd = openAttrZ(dev_path, "mem_info_vram_total");
        r.gtt_used_fd = openAttrZ(dev_path, "mem_info_gtt_used");
        r.gtt_total_fd = openAttrZ(dev_path, "mem_info_gtt_total");
        r.gpu_busy_fd = openAttrZ(dev_path, "gpu_busy_percent");
        r.mem_busy_fd = openAttrZ(dev_path, "mem_busy_percent");
        r.pcie_speed_fd = openAttrZ(dev_path, "current_link_speed");
        r.pcie_width_fd = openAttrZ(dev_path, "current_link_width");
        r.pp_dpm_sclk_fd = openAttrZ(dev_path, "pp_dpm_sclk");
        r.pp_dpm_mclk_fd = openAttrZ(dev_path, "pp_dpm_mclk");

        var hwmon_buf: [512]u8 = undefined;
        if (resolveHwmonDir(dev_path, &hwmon_buf)) |hwmon_path| {
            var lbl_buf: [64]u8 = undefined;
            var attr_buf: [32]u8 = undefined;

            // Match temp*_label -> edge / junction / mem; fall back to indices 1 / 2 / 3.
            var temp_claimed: [9]bool = @splat(false);
            for (1..9) |ti| {
                const lbl_name = std.fmt.bufPrint(&attr_buf, "temp{d}_label", .{ti}) catch continue;
                const raw_lbl = readAttrZ(hwmon_path, lbl_name, &lbl_buf) orelse continue;
                const lbl = std.mem.trim(u8, raw_lbl, " \t\r\n");
                const inp_name = std.fmt.bufPrint(&attr_buf, "temp{d}_input", .{ti}) catch continue;
                if (std.mem.eql(u8, lbl, "edge") and r.temp_edge_fd == null) {
                    r.temp_edge_fd = openAttrZ(hwmon_path, inp_name);
                    temp_claimed[ti] = true;
                } else if (std.mem.eql(u8, lbl, "junction") and r.temp_junction_fd == null) {
                    r.temp_junction_fd = openAttrZ(hwmon_path, inp_name);
                    temp_claimed[ti] = true;
                } else if (std.mem.eql(u8, lbl, "mem") and r.temp_mem_fd == null) {
                    r.temp_mem_fd = openAttrZ(hwmon_path, inp_name);
                    temp_claimed[ti] = true;
                }
            }
            if (r.temp_edge_fd == null and !temp_claimed[1]) r.temp_edge_fd = openAttrZ(hwmon_path, "temp1_input");
            if (r.temp_junction_fd == null and !temp_claimed[2]) r.temp_junction_fd = openAttrZ(hwmon_path, "temp2_input");
            if (r.temp_mem_fd == null and !temp_claimed[3]) r.temp_mem_fd = openAttrZ(hwmon_path, "temp3_input");

            // Power: prefer power1_average, fall back to power1_input (e.g. RDNA3).
            r.power_avg_fd = openAttrZ(hwmon_path, "power1_average");
            if (r.power_avg_fd == null) {
                r.power_input_fd = openAttrZ(hwmon_path, "power1_input");
            }
            r.power_cap_fd = openAttrZ(hwmon_path, "power1_cap");

            // Match freq*_label -> sclk / mclk; fall back to indices 1 / 2.
            var freq_claimed: [9]bool = @splat(false);
            for (1..9) |fi| {
                const lbl_name = std.fmt.bufPrint(&attr_buf, "freq{d}_label", .{fi}) catch continue;
                const raw_lbl = readAttrZ(hwmon_path, lbl_name, &lbl_buf) orelse continue;
                const lbl = std.mem.trim(u8, raw_lbl, " \t\r\n");
                const inp_name = std.fmt.bufPrint(&attr_buf, "freq{d}_input", .{fi}) catch continue;
                if (std.mem.eql(u8, lbl, "sclk") and r.freq_sclk_fd == null) {
                    r.freq_sclk_fd = openAttrZ(hwmon_path, inp_name);
                    freq_claimed[fi] = true;
                } else if (std.mem.eql(u8, lbl, "mclk") and r.freq_mclk_fd == null) {
                    r.freq_mclk_fd = openAttrZ(hwmon_path, inp_name);
                    freq_claimed[fi] = true;
                }
            }
            if (r.freq_sclk_fd == null and !freq_claimed[1]) r.freq_sclk_fd = openAttrZ(hwmon_path, "freq1_input");
            if (r.freq_mclk_fd == null and !freq_claimed[2]) r.freq_mclk_fd = openAttrZ(hwmon_path, "freq2_input");

            r.vddgfx_fd = openAttrZ(hwmon_path, "in0_input");
            r.fan_fd = openAttrZ(hwmon_path, "fan1_input");
        }

        return r;
    }

    fn deinit(self: *GpuFdReader) void {
        closeFdOpt(&self.temp_edge_fd);
        closeFdOpt(&self.temp_junction_fd);
        closeFdOpt(&self.temp_mem_fd);
        closeFdOpt(&self.power_avg_fd);
        closeFdOpt(&self.power_input_fd);
        closeFdOpt(&self.power_cap_fd);
        closeFdOpt(&self.freq_sclk_fd);
        closeFdOpt(&self.freq_mclk_fd);
        closeFdOpt(&self.vddgfx_fd);
        closeFdOpt(&self.fan_fd);
        closeFdOpt(&self.vram_used_fd);
        closeFdOpt(&self.vram_total_fd);
        closeFdOpt(&self.gtt_used_fd);
        closeFdOpt(&self.gtt_total_fd);
        closeFdOpt(&self.gpu_busy_fd);
        closeFdOpt(&self.mem_busy_fd);
        closeFdOpt(&self.pcie_speed_fd);
        closeFdOpt(&self.pcie_width_fd);
        closeFdOpt(&self.pp_dpm_sclk_fd);
        closeFdOpt(&self.pp_dpm_mclk_fd);
    }

    fn readU64(fd_opt: ?Fd) ?u64 {
        const fd = fd_opt orelse return null;
        var buf: [128]u8 = undefined;
        const raw = preadSmall(fd, &buf) orelse return null;
        return parseSysfsU64(raw);
    }

    fn readF64Scaled(fd_opt: ?Fd, scale: f64) ?f64 {
        const fd = fd_opt orelse return null;
        var buf: [128]u8 = undefined;
        const raw = preadSmall(fd, &buf) orelse return null;
        return parseSysfsF64Scaled(raw, scale);
    }

    fn readClockMhz(freq_fd: ?Fd, pp_dpm_fd: ?Fd) ?f64 {
        var dpm_buf: [2048]u8 = undefined;
        if (freq_fd) |fd| {
            var buf: [128]u8 = undefined;
            if (preadSmall(fd, &buf)) |raw| {
                if (parseSysfsU64(raw)) |hz| {
                    if (hz > 0) return @as(f64, @floatFromInt(hz)) / 1_000_000.0;
                    if (pp_dpm_fd) |pfd| {
                        if (preadSmall(pfd, &dpm_buf)) |dpm_raw| {
                            if (parsePpDpmActiveMhz(dpm_raw)) |mhz| return mhz;
                        }
                    }
                    return 0.0;
                }
            }
        }
        if (pp_dpm_fd) |pfd| {
            if (preadSmall(pfd, &dpm_buf)) |dpm_raw| {
                return parsePpDpmActiveMhz(dpm_raw);
            }
        }
        return null;
    }

    fn sample(self: *const GpuFdReader) GpuTelemetrySample {
        if (!self.valid) {
            return .{
                .valid = false,
                .gpu_index = self.gpu_index,
                .drm_render_minor = self.drm_render_minor,
            };
        }

        const power_watts = readF64Scaled(self.power_avg_fd, 1_000_000.0) orelse
            readF64Scaled(self.power_input_fd, 1_000_000.0);

        const pcie_speed: ?f64 = if (self.pcie_speed_fd) |fd| blk: {
            var buf: [128]u8 = undefined;
            const raw = preadSmall(fd, &buf) orelse break :blk null;
            break :blk parsePcieLinkSpeedGts(raw);
        } else null;

        const pcie_width: ?u32 = if (readU64(self.pcie_width_fd)) |w|
            std.math.cast(u32, w)
        else
            null;

        return .{
            .valid = true,
            .gpu_index = self.gpu_index,
            .drm_render_minor = self.drm_render_minor,
            .temp_edge_c = readF64Scaled(self.temp_edge_fd, 1000.0),
            .temp_junction_c = readF64Scaled(self.temp_junction_fd, 1000.0),
            .temp_mem_c = readF64Scaled(self.temp_mem_fd, 1000.0),
            .power_watts = power_watts,
            .power_cap_watts = readF64Scaled(self.power_cap_fd, 1_000_000.0),
            .clock_sclk_mhz = readClockMhz(self.freq_sclk_fd, self.pp_dpm_sclk_fd),
            .clock_mclk_mhz = readClockMhz(self.freq_mclk_fd, self.pp_dpm_mclk_fd),
            .voltage_vddgfx_v = readF64Scaled(self.vddgfx_fd, 1000.0),
            .fan_rpm = readU64(self.fan_fd),
            .vram_used_bytes = readU64(self.vram_used_fd),
            .vram_total_bytes = readU64(self.vram_total_fd),
            .gtt_used_bytes = readU64(self.gtt_used_fd),
            .gtt_total_bytes = readU64(self.gtt_total_fd),
            .gpu_busy_percent = readU64(self.gpu_busy_fd),
            .mem_busy_percent = readU64(self.mem_busy_fd),
            .pcie_link_speed_gts = pcie_speed,
            .pcie_link_width = pcie_width,
        };
    }
};

fn kfdProcExists() bool {
    if (comptime builtin.os.tag != .linux) return false;
    const pid = linux.getpid();
    var path_buf: [128:0]u8 = undefined;
    const p = std.fmt.bufPrint(path_buf[0..path_buf.len], "/sys/class/kfd/kfd/proc/{d}", .{pid}) catch return false;
    if (p.len >= path_buf.len) return false;
    path_buf[p.len] = 0;
    const rc = linux.access(@ptrCast(path_buf[0..p.len :0]), 0);
    return linux.errno(rc) == .SUCCESS;
}

const SamplerState = struct {
    allocator: std.mem.Allocator,
    stop: std.atomic.Value(bool) = .init(false),
    wake_seq: std.atomic.Value(u32) = .init(0),
    last_scrape_ns: std.atomic.Value(i64) = .init(-1),
    last_sample_ns: std.atomic.Value(i64) = .init(0),
    snap_mu: FutexMutex = .{},
    snapshot: TelemetrySnapshot = .{},
    readers: [MAX_GPUS]GpuFdReader = @splat(.{}),
    num_gpus: usize = 0,
    thread: ?std.Thread = null,

    fn sampleOnce(self: *SamplerState) void {
        var next = TelemetrySnapshot{
            .num_gpus = self.num_gpus,
            .sample_ts_ns = monotonicNs(),
        };
        for (0..self.num_gpus) |i| {
            next.gpus[i] = self.readers[i].sample();
        }
        if (kfdProcExists()) {
            next.kfd_evicted_ms = ebpf_monitor.readKfdEvictedMs();
        }
        self.last_sample_ns.store(next.sample_ts_ns, .release);

        self.snap_mu.lock();
        self.snapshot = next;
        self.snap_mu.unlock();
    }

    fn workerLoop(self: *SamplerState) void {
        if (comptime builtin.os.tag != .linux) return;

        while (true) {
            const seq = self.wake_seq.load(.acquire);
            if (self.stop.load(.acquire)) break;

            const last_scrape = self.last_scrape_ns.load(.acquire);
            const now = monotonicNs();
            const is_active = (last_scrape >= 0) and (now - last_scrape < ACTIVE_WINDOW_NS);

            if (!is_active) {
                // Idle / unscraped: sleep indefinitely until `notifyScrape()` or `deinit()`.
                _ = linux.futex_4arg(&self.wake_seq.raw, .{ .cmd = .WAIT, .private = true }, seq, null);
                continue;
            }

            const since_last = now - self.last_sample_ns.load(.acquire);
            if (since_last >= SAMPLE_INTERVAL_NS) {
                self.sampleOnce();
                continue;
            }

            const wait_ns = SAMPLE_INTERVAL_NS - since_last;
            var ts = linux.timespec{
                .sec = @intCast(@divTrunc(wait_ns, 1_000_000_000)),
                .nsec = @intCast(@mod(wait_ns, 1_000_000_000)),
            };
            _ = linux.futex_4arg(&self.wake_seq.raw, .{ .cmd = .WAIT, .private = true }, seq, &ts);
        }
    }
};

/// Demand-gated background sysfs GPU telemetry sampler.
/// - Zero work on inference/worker threads.
/// - Performs one initial sample at `init()`, then sleeps indefinitely until `notifyScrape()`.
/// - While scrapes occur within the last `10s`, samples at most once every `500ms`.
/// - Exposes a non-blocking `snapshot()` protected only by a dedicated telemetry-only mutex.
pub const GpuTelemetrySampler = struct {
    state: *SamplerState,

    pub fn init(allocator: std.mem.Allocator, gpus: []const GpuTarget) !GpuTelemetrySampler {
        return initWithSysfsRoot(allocator, gpus, DEFAULT_SYSFS_DRM_ROOT);
    }

    pub fn initWithSysfsRoot(
        allocator: std.mem.Allocator,
        gpus: []const GpuTarget,
        sysfs_drm_root: []const u8,
    ) !GpuTelemetrySampler {
        const st = try allocator.create(SamplerState);
        errdefer allocator.destroy(st);
        st.* = .{ .allocator = allocator };

        const n = @min(gpus.len, MAX_GPUS);
        st.num_gpus = n;
        for (0..n) |i| {
            st.readers[i] = GpuFdReader.openForGpu(gpus[i], sysfs_drm_root);
        }
        errdefer {
            for (0..n) |i| st.readers[i].deinit();
        }

        st.sampleOnce();
        if (comptime builtin.os.tag == .linux) {
            st.thread = try std.Thread.spawn(.{}, SamplerState.workerLoop, .{st});
        }
        return .{ .state = st };
    }

    pub fn deinit(self: *GpuTelemetrySampler) void {
        const st = self.state;
        st.stop.store(true, .release);
        if (comptime builtin.os.tag == .linux) {
            _ = st.wake_seq.fetchAdd(1, .acq_rel);
            _ = linux.futex_3arg(&st.wake_seq.raw, .{ .cmd = .WAKE, .private = true }, 1);
        }
        if (st.thread) |thr| {
            thr.join();
            st.thread = null;
        }
        for (0..st.num_gpus) |i| {
            st.readers[i].deinit();
        }
        st.allocator.destroy(st);
    }

    /// Signals from `GET /metrics` that a scrape is active. Never called by inference threads.
    pub fn notifyScrape(self: *GpuTelemetrySampler) void {
        const st = self.state;
        st.last_scrape_ns.store(monotonicNs(), .release);
        if (comptime builtin.os.tag == .linux) {
            _ = st.wake_seq.fetchAdd(1, .acq_rel);
            _ = linux.futex_3arg(&st.wake_seq.raw, .{ .cmd = .WAKE, .private = true }, 1);
        }
    }

    /// Non-blocking snapshot copy using only the dedicated telemetry mutex (~50 ns).
    pub fn snapshot(self: *GpuTelemetrySampler) TelemetrySnapshot {
        const st = self.state;
        st.snap_mu.lock();
        const s = st.snapshot;
        st.snap_mu.unlock();
        return s;
    }
};

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "sysfs integer and scaled float parsing" {
    try std.testing.expectEqual(@as(?u64, 32195477504), parseSysfsU64("32195477504\n"));
    try std.testing.expectEqual(@as(?u64, 0), parseSysfsU64("  0 \r\n"));
    try std.testing.expectEqual(@as(?u64, null), parseSysfsU64(""));
    try std.testing.expectEqual(@as(?u64, null), parseSysfsU64("N/A\n"));

    const t = parseSysfsF64Scaled("34500\n", 1000.0) orelse return error.TestUnexpectedResult;
    try std.testing.expectApproxEqAbs(@as(f64, 34.5), t, 1e-6);

    const p = parseSysfsF64Scaled("12345000\n", 1_000_000.0) orelse return error.TestUnexpectedResult;
    try std.testing.expectApproxEqAbs(@as(f64, 12.345), p, 1e-6);

    const v = parseSysfsF64Scaled("6\n", 1000.0) orelse return error.TestUnexpectedResult;
    try std.testing.expectApproxEqAbs(@as(f64, 0.006), v, 1e-6);
}

test "pp_dpm active star clock parsing" {
    const sclk_idle =
        \\S: 0Mhz *
        \\1: 500Mhz 
        \\2: 2570Mhz 
    ;
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), parsePpDpmActiveMhz(sclk_idle).?, 1e-6);

    const sclk_active =
        \\S: 0Mhz 
        \\1: 500Mhz 
        \\2: 2570MHz *
    ;
    try std.testing.expectApproxEqAbs(@as(f64, 2570.0), parsePpDpmActiveMhz(sclk_active).?, 1e-6);

    const mclk_active =
        \\0: 96Mhz 
        \\1: 456Mhz *
        \\2: 673Mhz 
        \\3: 1000Mhz 
    ;
    try std.testing.expectApproxEqAbs(@as(f64, 456.0), parsePpDpmActiveMhz(mclk_active).?, 1e-6);

    try std.testing.expectEqual(@as(?f64, null), parsePpDpmActiveMhz("0: 500Mhz\n1: 1000Mhz\n"));
    try std.testing.expectEqual(@as(?f64, null), parsePpDpmActiveMhz(""));
}

test "PCIe current_link_speed parsing" {
    try std.testing.expectApproxEqAbs(@as(f64, 16.0), parsePcieLinkSpeedGts("16.0 GT/s PCIe\n").?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), parsePcieLinkSpeedGts("8.0 GT/s PCIe").?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), parsePcieLinkSpeedGts("2.5 GT/s PCIe\n").?, 1e-6);
    try std.testing.expectEqual(@as(?f64, null), parsePcieLinkSpeedGts("Unknown\n"));
    try std.testing.expectEqual(@as(?f64, null), parsePcieLinkSpeedGts(""));
}

fn writeTestFile(allocator: std.mem.Allocator, path: []const u8, content: []const u8) !void {
    if (comptime builtin.os.tag != .linux) return;
    const pz = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(pz);
    @memcpy(pz, path);
    const rc = linux.open(pz.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);
    var off: usize = 0;
    while (off < content.len) {
        const wrc = linux.write(fd, content[off..].ptr, content.len - off);
        if (linux.errno(wrc) != .SUCCESS) return error.WriteFailed;
        off += @intCast(wrc);
    }
}

test "GpuTelemetrySampler reads synthetic sysfs, falls back cleanly, and refreshes on notifyScrape" {
    if (comptime builtin.os.tag != .linux) return;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const pid = linux.getpid();
    const root_path = try std.fmt.allocPrint(allocator, "/tmp/hix2_telemetry_ut_{d}", .{pid});
    defer allocator.free(root_path);
    std.Io.Dir.cwd().deleteTree(io, root_path) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, root_path) catch {};

    // GPU 0: renderD128 (V620-like: no fan1_input, out-of-order temp labels, freq1=0 -> pp_dpm fallback)
    const dev0 = try std.fmt.allocPrint(allocator, "{s}/renderD128/device", .{root_path});
    defer allocator.free(dev0);
    const hw0 = try std.fmt.allocPrint(allocator, "{s}/hwmon/hwmon10", .{dev0});
    defer allocator.free(hw0);
    try std.Io.Dir.cwd().createDirPath(io, hw0);

    const files0 = [_]struct { dir: []const u8, name: []const u8, body: []const u8 }{
        .{ .dir = hw0, .name = "temp1_label", .body = "junction\n" },
        .{ .dir = hw0, .name = "temp1_input", .body = "51000\n" },
        .{ .dir = hw0, .name = "temp2_label", .body = "edge\n" },
        .{ .dir = hw0, .name = "temp2_input", .body = "44000\n" },
        .{ .dir = hw0, .name = "temp3_label", .body = "mem\n" },
        .{ .dir = hw0, .name = "temp3_input", .body = "58000\n" },
        .{ .dir = hw0, .name = "power1_average", .body = "142500000\n" },
        .{ .dir = hw0, .name = "power1_cap", .body = "175000000\n" },
        .{ .dir = hw0, .name = "freq1_label", .body = "sclk\n" },
        .{ .dir = hw0, .name = "freq1_input", .body = "0\n" },
        .{ .dir = hw0, .name = "freq2_label", .body = "mclk\n" },
        .{ .dir = hw0, .name = "freq2_input", .body = "1000000000\n" },
        .{ .dir = hw0, .name = "in0_input", .body = "912\n" },
        .{ .dir = dev0, .name = "pp_dpm_sclk", .body = "S: 0Mhz \n1: 500Mhz \n2: 2100Mhz *\n" },
        .{ .dir = dev0, .name = "pp_dpm_mclk", .body = "0: 96Mhz \n3: 1000Mhz *\n" },
        .{ .dir = dev0, .name = "mem_info_vram_used", .body = "1073741824\n" },
        .{ .dir = dev0, .name = "mem_info_vram_total", .body = "32195477504\n" },
        .{ .dir = dev0, .name = "mem_info_gtt_used", .body = "268435456\n" },
        .{ .dir = dev0, .name = "mem_info_gtt_total", .body = "270329966592\n" },
        .{ .dir = dev0, .name = "gpu_busy_percent", .body = "73\n" },
        .{ .dir = dev0, .name = "mem_busy_percent", .body = "41\n" },
        .{ .dir = dev0, .name = "current_link_speed", .body = "16.0 GT/s PCIe\n" },
        .{ .dir = dev0, .name = "current_link_width", .body = "16\n" },
    };
    for (files0) |f| {
        const p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ f.dir, f.name });
        defer allocator.free(p);
        try writeTestFile(allocator, p, f.body);
    }

    // GPU 1: renderD129 (RDNA3-like: power1_input instead of power1_average, fan1_input present, unlabeled temps)
    const dev1 = try std.fmt.allocPrint(allocator, "{s}/renderD129/device", .{root_path});
    defer allocator.free(dev1);
    const hw1 = try std.fmt.allocPrint(allocator, "{s}/hwmon/hwmon3", .{dev1});
    defer allocator.free(hw1);
    try std.Io.Dir.cwd().createDirPath(io, hw1);

    const files1 = [_]struct { dir: []const u8, name: []const u8, body: []const u8 }{
        .{ .dir = hw1, .name = "temp1_input", .body = "40000\n" },
        .{ .dir = hw1, .name = "temp2_input", .body = "47000\n" },
        .{ .dir = hw1, .name = "power1_input", .body = "35000000\n" },
        .{ .dir = hw1, .name = "fan1_input", .body = "1234\n" },
    };
    for (files1) |f| {
        const p = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ f.dir, f.name });
        defer allocator.free(p);
        try writeTestFile(allocator, p, f.body);
    }

    const targets = [_]GpuTarget{
        .{ .gpu_index = 0, .drm_render_minor = 128 },
        .{ .gpu_index = 1, .drm_render_minor = 129 },
        .{ .gpu_index = 2, .drm_render_minor = 0 }, // CPU/disabled GPU -> valid = false, no crash
    };

    var sampler = try GpuTelemetrySampler.initWithSysfsRoot(allocator, &targets, root_path);
    defer sampler.deinit();

    // Initial sample was collected synchronously in init()
    const s0 = sampler.snapshot();
    try std.testing.expectEqual(@as(usize, 3), s0.num_gpus);

    const g0 = s0.gpus[0];
    try std.testing.expect(g0.valid);
    try std.testing.expectApproxEqAbs(@as(f64, 44.0), g0.temp_edge_c.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 51.0), g0.temp_junction_c.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 58.0), g0.temp_mem_c.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 142.5), g0.power_watts.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 175.0), g0.power_cap_watts.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 2100.0), g0.clock_sclk_mhz.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 1000.0), g0.clock_mclk_mhz.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 0.912), g0.voltage_vddgfx_v.?, 1e-6);
    try std.testing.expectEqual(@as(?u64, null), g0.fan_rpm);
    try std.testing.expectEqual(@as(?u64, 1073741824), g0.vram_used_bytes);
    try std.testing.expectEqual(@as(?u64, 32195477504), g0.vram_total_bytes);
    try std.testing.expectEqual(@as(?u64, 268435456), g0.gtt_used_bytes);
    try std.testing.expectEqual(@as(?u64, 270329966592), g0.gtt_total_bytes);
    try std.testing.expectEqual(@as(?u64, 73), g0.gpu_busy_percent);
    try std.testing.expectEqual(@as(?u64, 41), g0.mem_busy_percent);
    try std.testing.expectApproxEqAbs(@as(f64, 16.0), g0.pcie_link_speed_gts.?, 1e-6);
    try std.testing.expectEqual(@as(?u32, 16), g0.pcie_link_width);

    const g1 = s0.gpus[1];
    try std.testing.expect(g1.valid);
    try std.testing.expectApproxEqAbs(@as(f64, 40.0), g1.temp_edge_c.?, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 47.0), g1.temp_junction_c.?, 1e-6);
    try std.testing.expectEqual(@as(?f64, null), g1.temp_mem_c);
    try std.testing.expectApproxEqAbs(@as(f64, 35.0), g1.power_watts.?, 1e-6);
    try std.testing.expectEqual(@as(?u64, 1234), g1.fan_rpm);
    try std.testing.expectEqual(@as(?f64, null), g1.clock_sclk_mhz);

    try std.testing.expect(!s0.gpus[2].valid);

    // Update gpu_busy_percent and force sample rate window elapsed by advancing last_sample_ns
    // via a short sleep > 500ms only if needed? Better: rewrite file and verify notifyScrape wakes worker!
    const busy_path = try std.fmt.allocPrint(allocator, "{s}/gpu_busy_percent", .{dev0});
    defer allocator.free(busy_path);
    try writeTestFile(allocator, busy_path, "91\n");

    // Backdate last_sample_ns in test so notifyScrape triggers immediate resample without waiting 500ms
    sampler.state.last_sample_ns.store(monotonicNs() - SAMPLE_INTERVAL_NS - 1_000_000, .release);
    sampler.notifyScrape();

    var observed_91 = false;
    for (0..100) |_| {
        const snap = sampler.snapshot();
        if (snap.gpus[0].gpu_busy_percent == 91) {
            observed_91 = true;
            break;
        }
        var ts = linux.timespec{ .sec = 0, .nsec = 2_000_000 };
        _ = linux.nanosleep(&ts, null);
    }
    try std.testing.expect(observed_91);
}
