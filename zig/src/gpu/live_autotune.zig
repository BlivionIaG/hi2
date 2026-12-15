//! Opt-in pure-Zig live autotuner selecting among pre-compiled, ISA-audited `.hsaco` variants
//! using real silicon SKU identity from KFD topology (`arch_id`, `cu_count`, `l2_kb`, `l3_kb`, `power_cap_w`).
//! Zero Python, zero runtime JIT, and zero overhead when `mode == .off`.
const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const util = @import("util");
const arch_spec = @import("arch_spec.zig");

pub const CACHE_SCHEMA_VERSION: []const u8 = "hix2_live_autotune_v1";
pub const MAX_CANDIDATES: usize = 8;

const DEFAULT_KFD_NODES_ROOT: []const u8 = "/sys/class/kfd/kfd/topology/nodes";
const DEFAULT_DRM_SYSFS_ROOT: []const u8 = "/sys/class/drm";

pub const AutotuneMode = enum {
    off,
    calibrate,
    bandit,
};

pub fn parseMode(raw: []const u8) ?AutotuneMode {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(trimmed, "off")) return .off;
    if (std.ascii.eqlIgnoreCase(trimmed, "calibrate")) return .calibrate;
    if (std.ascii.eqlIgnoreCase(trimmed, "bandit")) return .bandit;
    return null;
}

pub const OpKind = enum(u8) {
    dense_gemm = 0,
    hi2_v6_gemm = 1,
    hi2_v6_gemv = 2,
    qsa_prefill = 3,

    pub const COUNT: usize = 4;

    pub fn name(self: OpKind) []const u8 {
        return @tagName(self);
    }

    pub fn parse(raw: []const u8) ?OpKind {
        if (std.mem.eql(u8, raw, "dense_gemm")) return .dense_gemm;
        if (std.mem.eql(u8, raw, "hi2_v6_gemm")) return .hi2_v6_gemm;
        if (std.mem.eql(u8, raw, "hi2_v6_gemv")) return .hi2_v6_gemv;
        if (std.mem.eql(u8, raw, "qsa_prefill")) return .qsa_prefill;
        return null;
    }
};

pub const MBucket = enum(u8) {
    m1 = 0,
    m2_4 = 1,
    m5_8 = 2,
    m9_16 = 3,
    m17_32 = 4,
    m33_64 = 5,
    m65_256 = 6,
    m257_plus = 7,

    pub const COUNT: usize = 8;

    pub fn name(self: MBucket) []const u8 {
        return @tagName(self);
    }

    pub fn fromM(m: u32) MBucket {
        if (m <= 1) return .m1;
        if (m <= 4) return .m2_4;
        if (m <= 8) return .m5_8;
        if (m <= 16) return .m9_16;
        if (m <= 32) return .m17_32;
        if (m <= 64) return .m33_64;
        if (m <= 256) return .m65_256;
        return .m257_plus;
    }

    pub fn parse(raw: []const u8) ?MBucket {
        if (std.mem.eql(u8, raw, "m1")) return .m1;
        if (std.mem.eql(u8, raw, "m2_4")) return .m2_4;
        if (std.mem.eql(u8, raw, "m5_8")) return .m5_8;
        if (std.mem.eql(u8, raw, "m9_16")) return .m9_16;
        if (std.mem.eql(u8, raw, "m17_32")) return .m17_32;
        if (std.mem.eql(u8, raw, "m33_64")) return .m33_64;
        if (std.mem.eql(u8, raw, "m65_256")) return .m65_256;
        if (std.mem.eql(u8, raw, "m257_plus")) return .m257_plus;
        return null;
    }
};

/// Real silicon SKU identity used to partition autotune cache entries.
pub const SkuKey = struct {
    arch_id: arch_spec.ArchId,
    cu_count: u32,
    l2_kb: u32,
    l3_kb: u32,
    power_cap_w: u32,

    pub fn eql(self: SkuKey, other: SkuKey) bool {
        return self.arch_id == other.arch_id and
            self.cu_count == other.cu_count and
            self.l2_kb == other.l2_kb and
            self.l3_kb == other.l3_kb and
            self.power_cap_w == other.power_cap_w;
    }

    pub fn fromArchSpecDefault(arch_id: arch_spec.ArchId) SkuKey {
        const spec = arch_spec.specFor(arch_id);
        return .{
            .arch_id = arch_id,
            .cu_count = spec.default_cus,
            .l2_kb = spec.l2_mb * 1024,
            .l3_kb = spec.l3_infinity_cache_mb * 1024,
            .power_cap_w = 0,
        };
    }

    pub fn cacheFileName(self: SkuKey, buf: []u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "tune_{s}_cu{d}_l2{d}_l3{d}_p{d}.json", .{
            @tagName(self.arch_id),
            self.cu_count,
            self.l2_kb,
            self.l3_kb,
            self.power_cap_w,
        });
    }
};

pub const KfdNodeProps = struct {
    drm_render_minor: ?u32 = null,
    simd_count: ?u32 = null,
    simd_per_cu: ?u32 = null,
    gfx_target_version: ?u32 = null,
};

pub const KfdCacheSummary = struct {
    l1_kb: u32 = 0,
    l2_kb: u32 = 0,
    l3_kb: u32 = 0,
    data_entries: u32 = 0,
};

/// Parse `/sys/class/kfd/kfd/topology/nodes/<n>/properties` key-value lines.
pub fn parseKfdNodeProperties(raw: []const u8) KfdNodeProps {
    var out = KfdNodeProps{};
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;
        var toks = std.mem.tokenizeAny(u8, trimmed, " \t");
        const key = toks.next() orelse continue;
        const val_str = toks.next() orelse continue;
        const val = std.fmt.parseInt(u32, val_str, 10) catch continue;
        if (std.mem.eql(u8, key, "drm_render_minor")) {
            out.drm_render_minor = val;
        } else if (std.mem.eql(u8, key, "simd_count")) {
            out.simd_count = val;
        } else if (std.mem.eql(u8, key, "simd_per_cu")) {
            out.simd_per_cu = val;
        } else if (std.mem.eql(u8, key, "gfx_target_version")) {
            out.gfx_target_version = val;
        }
    }
    return out;
}

/// Pure parser for KFD `caches/*/properties` content (`level`, `size`, `type`).
/// Supports either a single cache `properties` file or multiple concatenated entries
/// (delimited by blank lines, `processor_id_low`, or repeated keys).
/// Counts data-bearing caches (`(type & 1) != 0`, defaulting `type = 1` if omitted).
pub fn parseKfdCacheProperties(raw: []const u8) KfdCacheSummary {
    var summary = KfdCacheSummary{};

    const Entry = struct {
        level: ?u32 = null,
        size_kb: ?u32 = null,
        cache_type: ?u32 = null,

        fn flush(self: *@This(), dst: *KfdCacheSummary) void {
            const lvl = self.level orelse {
                self.* = .{};
                return;
            };
            const sz = self.size_kb orelse {
                self.* = .{};
                return;
            };
            const ctype = self.cache_type orelse 1; // Default to DATA if fixture omits `type`.
            if ((ctype & 0x1) != 0) {
                dst.data_entries +|= 1;
                switch (lvl) {
                    1 => dst.l1_kb +|= sz,
                    2 => dst.l2_kb +|= sz,
                    3 => dst.l3_kb +|= sz,
                    else => {},
                }
            }
            self.* = .{};
        }
    };

    var cur = Entry{};
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) {
            cur.flush(&summary);
            continue;
        }
        var toks = std.mem.tokenizeAny(u8, trimmed, " \t");
        const key = toks.next() orelse continue;
        const val_str = toks.next() orelse continue;
        if (std.mem.eql(u8, key, "processor_id_low")) {
            if (cur.level != null or cur.size_kb != null) {
                cur.flush(&summary);
            }
            continue;
        }
        const val = std.fmt.parseInt(u32, val_str, 10) catch continue;
        if (std.mem.eql(u8, key, "level")) {
            if (cur.level != null) cur.flush(&summary);
            cur.level = val;
        } else if (std.mem.eql(u8, key, "size")) {
            if (cur.size_kb != null) cur.flush(&summary);
            cur.size_kb = val;
        } else if (std.mem.eql(u8, key, "type")) {
            if (cur.cache_type != null) cur.flush(&summary);
            cur.cache_type = val;
        }
    }
    cur.flush(&summary);
    return summary;
}

/// Parse hwmon `power1_cap` (microwatts, e.g. `"175000000\n"` -> `175` W).
pub fn parseSysfsPowerCapWatts(raw: []const u8) ?u32 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return null;
    const uw = std.fmt.parseInt(u64, trimmed, 10) catch return null;
    const w = uw / 1_000_000;
    return @intCast(@min(@as(u64, std.math.maxInt(u32)), w));
}

fn archIdFromGfxTarget(gfx_target_version: u32) ?arch_spec.ArchId {
    if (gfx_target_version == 0 or gfx_target_version == 0xFFFF_FFFF) return null;
    var buf: [24]u8 = undefined;
    const major = gfx_target_version / 10000;
    const minor = (gfx_target_version / 100) % 100;
    const step = gfx_target_version % 100;
    const name = std.fmt.bufPrint(&buf, "gfx{d}{x}{x}", .{ major, minor, step }) catch return null;
    return arch_spec.parseArchName(name);
}

fn openDirFlex(io: std.Io, path: []const u8, opts: std.Io.Dir.OpenOptions) !std.Io.Dir {
    if (std.fs.path.isAbsolute(path)) {
        return std.Io.Dir.openDirAbsolute(io, path, opts);
    }
    return std.Io.Dir.cwd().openDir(io, path, opts);
}

fn readSmallFileFlex(io: std.Io, path: []const u8, buf: []u8) ?[]const u8 {
    var f = if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{}) catch return null
    else
        std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer f.close(io);
    var reader = f.reader(io, &.{});
    const n = reader.interface.readSliceShort(buf) catch return null;
    return buf[0..n];
}

fn readPowerCapFromDrmRoot(io: std.Io, drm_sysfs_root: []const u8, drm_render_minor: u32) ?u32 {
    if (drm_render_minor == 0) return null;
    var hwmon_parent_buf: [512]u8 = undefined;
    const hwmon_parent = std.fmt.bufPrint(&hwmon_parent_buf, "{s}/renderD{d}/device/hwmon", .{
        drm_sysfs_root,
        drm_render_minor,
    }) catch return null;
    var dir = openDirFlex(io, hwmon_parent, .{ .iterate = true }) catch return null;
    defer dir.close(io);

    var it = dir.iterate();
    while (it.next(io) catch null) |ent| {
        if (!std.mem.startsWith(u8, ent.name, "hwmon")) continue;
        var cap_path_buf: [640]u8 = undefined;
        const cap_path = std.fmt.bufPrint(&cap_path_buf, "{s}/{s}/power1_cap", .{ hwmon_parent, ent.name }) catch continue;
        var text_buf: [64]u8 = undefined;
        const raw = readSmallFileFlex(io, cap_path, &text_buf) orelse continue;
        if (parseSysfsPowerCapWatts(raw)) |w| return w;
    }
    return null;
}

/// Query KFD topology and DRM hwmon power cap for `drm_render_minor`.
/// Falls back cleanly to `arch_spec.specFor(fallback_arch)` on non-Linux, CPU HAL, or containers.
pub fn queryKfdCacheTopology(drm_render_minor: u32) SkuKey {
    const def = arch_spec.specFor(.gfx1030);
    return queryKfdCacheTopologyWithFallback(drm_render_minor, .gfx1030, def.default_cus);
}

pub fn queryKfdCacheTopologyWithFallback(
    drm_render_minor: u32,
    fallback_arch: arch_spec.ArchId,
    fallback_cus: u32,
) SkuKey {
    if (comptime builtin.os.tag != .linux) {
        var sku = SkuKey.fromArchSpecDefault(fallback_arch);
        if (fallback_cus > 0) sku.cu_count = fallback_cus;
        return sku;
    }
    return queryKfdCacheTopologyFromRoots(
        DEFAULT_KFD_NODES_ROOT,
        DEFAULT_DRM_SYSFS_ROOT,
        drm_render_minor,
        fallback_arch,
        fallback_cus,
    );
}

pub fn queryKfdCacheTopologyFromRoots(
    kfd_nodes_root: []const u8,
    drm_sysfs_root: []const u8,
    drm_render_minor: u32,
    fallback_arch: arch_spec.ArchId,
    fallback_cus: u32,
) SkuKey {
    const fallback_spec = arch_spec.specFor(fallback_arch);
    var result = SkuKey{
        .arch_id = fallback_arch,
        .cu_count = if (fallback_cus > 0) fallback_cus else fallback_spec.default_cus,
        .l2_kb = fallback_spec.l2_mb * 1024,
        .l3_kb = fallback_spec.l3_infinity_cache_mb * 1024,
        .power_cap_w = 0,
    };
    if (drm_render_minor == 0) return result;

    const io = std.Io.Threaded.global_single_threaded.io();
    result.power_cap_w = readPowerCapFromDrmRoot(io, drm_sysfs_root, drm_render_minor) orelse 0;

    var nodes_dir = openDirFlex(io, kfd_nodes_root, .{ .iterate = true }) catch return result;
    defer nodes_dir.close(io);

    var it = nodes_dir.iterate();
    while (it.next(io) catch null) |ent| {
        if (ent.kind != .directory and ent.kind != .sym_link) continue;
        var prop_path_buf: [512]u8 = undefined;
        const prop_path = std.fmt.bufPrint(&prop_path_buf, "{s}/{s}/properties", .{ kfd_nodes_root, ent.name }) catch continue;
        var prop_buf: [4096]u8 = undefined;
        const raw_props = readSmallFileFlex(io, prop_path, &prop_buf) orelse continue;
        const nprops = parseKfdNodeProperties(raw_props);
        if ((nprops.drm_render_minor orelse 0) != drm_render_minor) continue;
        const simd_cnt = nprops.simd_count orelse 0;
        if (simd_cnt == 0) continue;

        const arch_id = if (nprops.gfx_target_version) |gfx|
            (archIdFromGfxTarget(gfx) orelse fallback_arch)
        else
            fallback_arch;
        const spec = arch_spec.specFor(arch_id);
        const spc = @max(@as(u32, 1), nprops.simd_per_cu orelse spec.simds_per_cu);
        const cu_count = @max(@as(u32, 1), simd_cnt / spc);

        result.arch_id = arch_id;
        result.cu_count = cu_count;
        result.l2_kb = spec.l2_mb * 1024;
        result.l3_kb = spec.l3_infinity_cache_mb * 1024;

        var caches_path_buf: [512]u8 = undefined;
        const caches_path = std.fmt.bufPrint(&caches_path_buf, "{s}/{s}/caches", .{ kfd_nodes_root, ent.name }) catch break;
        var caches_dir = openDirFlex(io, caches_path, .{ .iterate = true }) catch break;
        defer caches_dir.close(io);

        var summary = KfdCacheSummary{};
        var cit = caches_dir.iterate();
        while (cit.next(io) catch null) |cent| {
            if (cent.kind != .directory and cent.kind != .sym_link) continue;
            var cprop_path_buf: [640]u8 = undefined;
            const cprop_path = std.fmt.bufPrint(&cprop_path_buf, "{s}/{s}/properties", .{ caches_path, cent.name }) catch continue;
            var cprop_buf: [1024]u8 = undefined;
            const craw = readSmallFileFlex(io, cprop_path, &cprop_buf) orelse continue;
            const part = parseKfdCacheProperties(craw);
            summary.l1_kb +|= part.l1_kb;
            summary.l2_kb +|= part.l2_kb;
            summary.l3_kb +|= part.l3_kb;
            summary.data_entries +|= part.data_entries;
        }
        if (summary.data_entries > 0) {
            if (summary.l2_kb > 0) result.l2_kb = summary.l2_kb;
            result.l3_kb = summary.l3_kb;
        }
        break;
    }
    return result;
}

pub fn defaultCandidateCounts() [OpKind.COUNT][MBucket.COUNT]u8 {
    return @splat(@splat(4));
}

/// Deterministic `arch_spec.zig`-driven static default candidate ID (`0..3`) when autotuning is off
/// or before calibration/bandit learning overrides a bucket.
pub fn analyticalDefaultCandidate(sku: SkuKey, op: OpKind, m_bucket: MBucket) u8 {
    const spec = arch_spec.specFor(sku.arch_id);
    const has_wmma = spec.has_wmma_f16;
    const small_llc = (sku.l3_kb <= 65_536);

    return switch (op) {
        .dense_gemm => switch (m_bucket) {
            .m1, .m2_4 => if (sku.cu_count >= 70) 0 else 1,
            .m5_8, .m9_16 => if (small_llc) 1 else 2,
            .m17_32, .m33_64 => if (has_wmma) 2 else 1,
            .m65_256, .m257_plus => if (has_wmma and !small_llc) 3 else 2,
        },
        .hi2_v6_gemm => switch (m_bucket) {
            .m1, .m2_4 => 0,
            .m5_8, .m9_16 => if (sku.cu_count >= 60) 1 else 0,
            .m17_32, .m33_64 => if (small_llc) 1 else 2,
            .m65_256, .m257_plus => if (has_wmma) 3 else 2,
        },
        .hi2_v6_gemv => switch (m_bucket) {
            .m1 => if (sku.l3_kb >= 98_304) 0 else 1,
            .m2_4, .m5_8 => 1,
            .m9_16, .m17_32 => 2,
            .m33_64, .m65_256, .m257_plus => 3,
        },
        .qsa_prefill => switch (m_bucket) {
            .m1, .m2_4, .m5_8 => 0,
            .m9_16, .m17_32 => if (spec.l2_mb >= 6) 2 else 1,
            .m33_64, .m65_256 => if (has_wmma) 2 else 1,
            .m257_plus => if (has_wmma and !small_llc) 3 else 2,
        },
    };
}

/// Caller-provided micro-probe callback returning median GPU/AQL latency in nanoseconds.
pub const ProbeFn = *const fn (ctx: *anyopaque, op: OpKind, m_bucket: MBucket, cand_id: u8) ?u64;

pub const InitOptions = struct {
    mode: AutotuneMode = .off,
    sku: SkuKey,
    cache_dir: ?[]const u8 = null,
    candidate_counts: [OpKind.COUNT][MBucket.COUNT]u8 = defaultCandidateCounts(),
    min_samples_per_cand: u32 = 4,
    convergence_window: u32 = 12,
    ucb_c: f64 = 1.41421356237,
    probe_fn: ?ProbeFn = null,
    probe_ctx: ?*anyopaque = null,
};

const BucketBandit = struct {
    samples: [MAX_CANDIDATES]u32 = @splat(0),
    total_ns: [MAX_CANDIDATES]u128 = @splat(0),
    min_ns: [MAX_CANDIDATES]u64 = @splat(0),
    total_pulls: u32 = 0,
    winner: u8 = 0,
    stable_winner_pulls: u32 = 0,
    locked: bool = false,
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

pub const LiveAutotuner = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    mode: AutotuneMode,
    sku: SkuKey,
    candidate_counts: [OpKind.COUNT][MBucket.COUNT]u8,
    min_samples_per_cand: u32,
    convergence_window: u32,
    ucb_c: f64,

    cache_dir: ?[]u8 = null,
    cache_path: ?[]u8 = null,

    selected: [OpKind.COUNT][MBucket.COUNT]u8,
    selected_atomic: [OpKind.COUNT][MBucket.COUNT]std.atomic.Value(u8),
    locked_flags: [OpKind.COUNT][MBucket.COUNT]std.atomic.Value(bool),
    best_latency_ns: [OpKind.COUNT][MBucket.COUNT]u64,
    bandits: [OpKind.COUNT][MBucket.COUNT]BucketBandit,

    cache_hit: bool = false,
    calibrated: bool = false,
    probe_calls: u64 = 0,
    dirty: bool = false,
    mu: FutexMutex = .{},

    pub fn init(allocator: std.mem.Allocator, io: std.Io, opts: InitOptions) LiveAutotuner {
        var counts = opts.candidate_counts;
        var sel: [OpKind.COUNT][MBucket.COUNT]u8 = undefined;
        var sel_atom: [OpKind.COUNT][MBucket.COUNT]std.atomic.Value(u8) = undefined;
        var locked: [OpKind.COUNT][MBucket.COUNT]std.atomic.Value(bool) = undefined;
        var bandits: [OpKind.COUNT][MBucket.COUNT]BucketBandit = undefined;

        for (0..OpKind.COUNT) |oi| {
            const op: OpKind = @enumFromInt(oi);
            for (0..MBucket.COUNT) |bi| {
                const mb: MBucket = @enumFromInt(bi);
                const cnt: u8 = @intCast(std.math.clamp(counts[oi][bi], 1, MAX_CANDIDATES));
                counts[oi][bi] = cnt;
                const def_c = analyticalDefaultCandidate(opts.sku, op, mb) % cnt;
                sel[oi][bi] = def_c;
                sel_atom[oi][bi] = .init(def_c);
                locked[oi][bi] = .init(false);
                bandits[oi][bi] = .{ .winner = def_c };
            }
        }

        var self = LiveAutotuner{
            .allocator = allocator,
            .io = io,
            .mode = opts.mode,
            .sku = opts.sku,
            .candidate_counts = counts,
            .min_samples_per_cand = @max(@as(u32, 1), opts.min_samples_per_cand),
            .convergence_window = @max(@as(u32, 1), opts.convergence_window),
            .ucb_c = if (std.math.isFinite(opts.ucb_c) and opts.ucb_c >= 0.0) opts.ucb_c else 1.41421356237,
            .selected = sel,
            .selected_atomic = sel_atom,
            .locked_flags = locked,
            .best_latency_ns = @splat(@splat(0)),
            .bandits = bandits,
        };

        // Zero disk I/O and zero allocations when autotuning is disabled.
        if (self.mode == .off) return self;

        self.cache_dir = resolveCacheDirAlloc(allocator, opts.cache_dir) catch null;
        if (self.cache_dir != null) {
            self.cache_path = buildCachePathAlloc(allocator, self.cache_dir.?, self.sku) catch null;
        }

        if (self.loadCache() catch false) {
            self.cache_hit = true;
            if (self.mode == .calibrate) self.calibrated = true;
            return self;
        }

        if (self.mode == .calibrate) {
            if (opts.probe_fn) |pfn| {
                if (opts.probe_ctx) |pctx| {
                    self.runCalibration(pfn, pctx) catch {};
                }
            }
        }
        return self;
    }

    pub fn deinit(self: *LiveAutotuner) void {
        if (self.mode == .bandit and self.dirty) {
            self.saveCache() catch {};
        }
        if (self.cache_path) |p| self.allocator.free(p);
        if (self.cache_dir) |d| self.allocator.free(d);
        self.cache_path = null;
        self.cache_dir = null;
    }

    pub fn cacheFilePath(self: *const LiveAutotuner) ?[]const u8 {
        return self.cache_path;
    }

    /// Select a pre-compiled variant ID for `(op, m_bucket)`.
    /// `.off` and `.calibrate` (plus converged `.bandit` cells) execute in O(1) with zero locks and zero probes.
    pub fn selectVariant(self: *LiveAutotuner, op: OpKind, m_bucket: MBucket) u8 {
        const oi = @intFromEnum(op);
        const bi = @intFromEnum(m_bucket);
        if (self.mode != .bandit) {
            return self.selected[oi][bi];
        }
        if (self.locked_flags[oi][bi].load(.acquire)) {
            return self.selected_atomic[oi][bi].load(.monotonic);
        }
        return self.selectBanditLocked(oi, bi);
    }

    pub fn selectVariantForM(self: *LiveAutotuner, op: OpKind, m: u32) u8 {
        return self.selectVariant(op, MBucket.fromM(m));
    }

    fn selectBanditLocked(self: *LiveAutotuner, oi: usize, bi: usize) u8 {
        self.mu.lock();
        defer self.mu.unlock();

        const cell = &self.bandits[oi][bi];
        if (cell.locked) return cell.winner;

        const cnt: usize = self.candidate_counts[oi][bi];
        for (0..cnt) |ci| {
            if (cell.samples[ci] < self.min_samples_per_cand) {
                return @intCast(ci);
            }
        }

        // All candidates have >= min_samples_per_cand: UCB1-minimization (Lower Confidence Bound).
        var min_mean: f64 = std.math.inf(f64);
        for (0..cnt) |ci| {
            const mean = @as(f64, @floatFromInt(cell.total_ns[ci])) / @as(f64, @floatFromInt(cell.samples[ci]));
            if (mean < min_mean) min_mean = mean;
        }
        const scale = @max(@as(f64, 1.0), min_mean);
        const ln_n = @log(@as(f64, @floatFromInt(@max(@as(u32, 1), cell.total_pulls))));

        var best_idx: usize = 0;
        var best_lcb: f64 = std.math.inf(f64);
        for (0..cnt) |ci| {
            const n_f: f64 = @floatFromInt(cell.samples[ci]);
            const mean = @as(f64, @floatFromInt(cell.total_ns[ci])) / n_f;
            const lcb = (mean / scale) - self.ucb_c * @sqrt(ln_n / n_f);
            if (lcb < best_lcb) {
                best_lcb = lcb;
                best_idx = ci;
            }
        }
        return @intCast(best_idx);
    }

    /// Record an observed kernel latency sample for online `.bandit` exploration/convergence.
    pub fn recordLatencyNs(self: *LiveAutotuner, op: OpKind, m_bucket: MBucket, cand_id: u8, latency_ns: u64) void {
        if (self.mode != .bandit or latency_ns == 0) return;
        const oi = @intFromEnum(op);
        const bi = @intFromEnum(m_bucket);
        if (cand_id >= self.candidate_counts[oi][bi]) return;
        if (self.locked_flags[oi][bi].load(.acquire)) return;

        self.mu.lock();
        defer self.mu.unlock();

        const cell = &self.bandits[oi][bi];
        if (cell.locked) return;

        const ci: usize = cand_id;
        cell.samples[ci] +|= 1;
        cell.total_ns[ci] +|= latency_ns;
        if (cell.min_ns[ci] == 0 or latency_ns < cell.min_ns[ci]) {
            cell.min_ns[ci] = latency_ns;
        }
        cell.total_pulls +|= 1;
        self.dirty = true;

        const cnt: usize = self.candidate_counts[oi][bi];
        var all_sampled = true;
        for (0..cnt) |j| {
            if (cell.samples[j] < self.min_samples_per_cand) {
                all_sampled = false;
                break;
            }
        }
        if (!all_sampled) return;

        var best_c: u8 = 0;
        var best_mean: f64 = std.math.inf(f64);
        for (0..cnt) |j| {
            const m_f = @as(f64, @floatFromInt(cell.total_ns[j])) / @as(f64, @floatFromInt(cell.samples[j]));
            if (m_f < best_mean) {
                best_mean = m_f;
                best_c = @intCast(j);
            }
        }

        const prev_winner = cell.winner;
        cell.winner = best_c;
        self.selected[oi][bi] = best_c;
        self.selected_atomic[oi][bi].store(best_c, .release);
        self.best_latency_ns[oi][bi] = @intFromFloat(@max(@as(f64, 1.0), best_mean));

        if (best_c == prev_winner) {
            cell.stable_winner_pulls +|= 1;
        } else {
            cell.stable_winner_pulls = 1;
        }

        if (cell.stable_winner_pulls >= self.convergence_window) {
            cell.locked = true;
            self.locked_flags[oi][bi].store(true, .release);
        }
    }

    pub fn isLocked(self: *const LiveAutotuner, op: OpKind, m_bucket: MBucket) bool {
        return self.locked_flags[@intFromEnum(op)][@intFromEnum(m_bucket)].load(.acquire);
    }

    /// Re-open converged bandit buckets when thermal/power cap changes at runtime.
    pub fn reopenOnThermalShift(self: *LiveAutotuner, new_power_cap_w: u32) bool {
        if (self.mode != .bandit or new_power_cap_w == self.sku.power_cap_w) return false;

        self.mu.lock();
        defer self.mu.unlock();

        self.sku.power_cap_w = new_power_cap_w;
        if (self.cache_dir) |dir| {
            if (buildCachePathAlloc(self.allocator, dir, self.sku)) |new_path| {
                if (self.cache_path) |old| self.allocator.free(old);
                self.cache_path = new_path;
            } else |_| {}
        }

        for (0..OpKind.COUNT) |oi| {
            for (0..MBucket.COUNT) |bi| {
                const keep_winner = self.bandits[oi][bi].winner;
                self.bandits[oi][bi] = .{ .winner = keep_winner };
                self.locked_flags[oi][bi].store(false, .release);
            }
        }
        self.dirty = true;
        return true;
    }

    /// Probe all Pareto candidates in `.calibrate` mode and atomically persist the SKU JSON cache.
    pub fn runCalibration(self: *LiveAutotuner, probe_fn: ProbeFn, probe_ctx: *anyopaque) !void {
        if (self.mode != .calibrate) return;

        for (0..OpKind.COUNT) |oi| {
            const op: OpKind = @enumFromInt(oi);
            for (0..MBucket.COUNT) |bi| {
                const mb: MBucket = @enumFromInt(bi);
                const cnt: usize = self.candidate_counts[oi][bi];
                var best_cand: u8 = self.selected[oi][bi];
                var best_ns: u64 = 0;

                for (0..cnt) |ci| {
                    const cand: u8 = @intCast(ci);
                    self.probe_calls += 1;
                    if (probe_fn(probe_ctx, op, mb, cand)) |ns| {
                        if (ns > 0 and (best_ns == 0 or ns < best_ns)) {
                            best_ns = ns;
                            best_cand = cand;
                        }
                    }
                }

                self.selected[oi][bi] = best_cand;
                self.selected_atomic[oi][bi].store(best_cand, .release);
                self.best_latency_ns[oi][bi] = best_ns;
                self.bandits[oi][bi].winner = best_cand;
                self.bandits[oi][bi].locked = true;
                self.locked_flags[oi][bi].store(true, .release);
            }
        }
        self.calibrated = true;
        self.dirty = true;
        try self.saveCache();
    }

    pub fn saveCache(self: *LiveAutotuner) !void {
        if (self.mode == .off) return;
        const dir = self.cache_dir orelse return;
        const path = self.cache_path orelse return;

        self.mu.lock();
        defer self.mu.unlock();

        try std.Io.Dir.cwd().createDirPath(self.io, dir);

        var json_buf: std.ArrayList(u8) = .empty;
        defer json_buf.deinit(self.allocator);
        try self.appendCacheJson(&json_buf);

        try writeFileAtomic(self.allocator, self.io, path, json_buf.items);
        self.dirty = false;
    }

    fn appendCacheJson(self: *const LiveAutotuner, buf: *std.ArrayList(u8)) !void {
        const a = self.allocator;
        try buf.appendSlice(a, "{\n");
        try appendFmt(buf, a, "  \"schema_version\": \"{s}\",\n", .{CACHE_SCHEMA_VERSION});
        try appendFmt(buf, a, "  \"mode\": \"{s}\",\n", .{@tagName(self.mode)});
        try buf.appendSlice(a, "  \"sku\": {\n");
        try appendFmt(buf, a, "    \"arch_id\": \"{s}\",\n", .{@tagName(self.sku.arch_id)});
        try appendFmt(buf, a, "    \"cu_count\": {d},\n", .{self.sku.cu_count});
        try appendFmt(buf, a, "    \"l2_kb\": {d},\n", .{self.sku.l2_kb});
        try appendFmt(buf, a, "    \"l3_kb\": {d},\n", .{self.sku.l3_kb});
        try appendFmt(buf, a, "    \"power_cap_w\": {d}\n", .{self.sku.power_cap_w});
        try buf.appendSlice(a, "  },\n");
        try buf.appendSlice(a, "  \"entries\": [\n");

        var first = true;
        for (0..OpKind.COUNT) |oi| {
            const op: OpKind = @enumFromInt(oi);
            for (0..MBucket.COUNT) |bi| {
                const mb: MBucket = @enumFromInt(bi);
                if (!first) try buf.appendSlice(a, ",\n");
                first = false;
                const cell = self.bandits[oi][bi];
                const sel = self.selected[oi][bi];
                const total_samples: u32 = cell.total_pulls;
                const locked_val = if (self.mode == .calibrate) self.calibrated else cell.locked;
                try appendFmt(
                    buf,
                    a,
                    "    {{\"op\": \"{s}\", \"m_bucket\": \"{s}\", \"selected\": {d}, \"best_ns\": {d}, \"locked\": {}, \"samples\": {d}}}",
                    .{ op.name(), mb.name(), sel, self.best_latency_ns[oi][bi], locked_val, total_samples },
                );
            }
        }
        try buf.appendSlice(a, "\n  ]\n}\n");
    }

    fn loadCache(self: *LiveAutotuner) !bool {
        const path = self.cache_path orelse return false;
        const raw = readFileAllocFlex(self.io, path, self.allocator, 1024 * 1024) catch return false;
        defer self.allocator.free(raw);

        var parsed = std.json.parseFromSlice(std.json.Value, self.allocator, raw, .{}) catch return false;
        defer parsed.deinit();
        if (parsed.value != .object) return false;
        const root = parsed.value.object;

        const ver = jsonStr(root, "schema_version") orelse return false;
        if (!std.mem.eql(u8, ver, CACHE_SCHEMA_VERSION)) return false;

        const sku_val = root.get("sku") orelse return false;
        if (sku_val != .object) return false;
        const sobj = sku_val.object;

        const arch_str = jsonStr(sobj, "arch_id") orelse return false;
        const arch_id = arch_spec.parseArchName(arch_str) orelse return false;
        const file_sku = SkuKey{
            .arch_id = arch_id,
            .cu_count = jsonU32(sobj, "cu_count") orelse return false,
            .l2_kb = jsonU32(sobj, "l2_kb") orelse return false,
            .l3_kb = jsonU32(sobj, "l3_kb") orelse return false,
            .power_cap_w = jsonU32(sobj, "power_cap_w") orelse return false,
        };
        if (!file_sku.eql(self.sku)) return false;

        const entries_val = root.get("entries") orelse return false;
        if (entries_val != .array) return false;

        var loaded_any = false;
        for (entries_val.array.items) |item| {
            if (item != .object) continue;
            const eobj = item.object;
            const op_s = jsonStr(eobj, "op") orelse continue;
            const mb_s = jsonStr(eobj, "m_bucket") orelse continue;
            const op = OpKind.parse(op_s) orelse continue;
            const mb = MBucket.parse(mb_s) orelse continue;
            const oi = @intFromEnum(op);
            const bi = @intFromEnum(mb);

            const sel_raw = jsonU32(eobj, "selected") orelse continue;
            if (sel_raw >= self.candidate_counts[oi][bi]) continue;
            const sel: u8 = @intCast(sel_raw);
            const best_ns = jsonU64(eobj, "best_ns") orelse 0;
            const locked = jsonBool(eobj, "locked") orelse false;
            const samples = jsonU32(eobj, "samples") orelse 0;

            self.selected[oi][bi] = sel;
            self.selected_atomic[oi][bi].store(sel, .release);
            self.best_latency_ns[oi][bi] = best_ns;
            self.bandits[oi][bi].winner = sel;
            if (self.mode == .bandit and locked and samples > 0) {
                self.bandits[oi][bi].samples[sel] = self.min_samples_per_cand;
                self.bandits[oi][bi].total_ns[sel] = @as(u128, best_ns) * self.min_samples_per_cand;
                self.bandits[oi][bi].total_pulls = samples;
                self.bandits[oi][bi].locked = true;
                self.locked_flags[oi][bi].store(true, .release);
            }
            loaded_any = true;
        }
        return loaded_any;
    }
};

fn appendFmt(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, comptime fmt: []const u8, args: anytype) !void {
    const line = try std.fmt.allocPrint(allocator, fmt, args);
    defer allocator.free(line);
    try buf.appendSlice(allocator, line);
}

fn jsonStr(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return if (v == .string) v.string else null;
}

fn jsonU32(obj: std.json.ObjectMap, key: []const u8) ?u32 {
    const v = obj.get(key) orelse return null;
    if (v != .integer or v.integer < 0 or v.integer > std.math.maxInt(u32)) return null;
    return @intCast(v.integer);
}

fn jsonU64(obj: std.json.ObjectMap, key: []const u8) ?u64 {
    const v = obj.get(key) orelse return null;
    if (v != .integer or v.integer < 0) return null;
    return @intCast(v.integer);
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return if (v == .bool) v.bool else null;
}

fn resolveCacheDirAlloc(allocator: std.mem.Allocator, override: ?[]const u8) !?[]u8 {
    if (override) |dir| {
        const trimmed = std.mem.trimEnd(u8, dir, "/");
        if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
    }
    if (util.env.getTuneCacheDir()) |env_dir| {
        const trimmed = std.mem.trimEnd(u8, env_dir, "/");
        if (trimmed.len > 0) return try allocator.dupe(u8, trimmed);
    }
    if (util.env.getHomeDir()) |home| {
        const trimmed = std.mem.trimEnd(u8, home, "/");
        if (trimmed.len > 0) return try std.fmt.allocPrint(allocator, "{s}/.cache/hix2", .{trimmed});
    }
    return null;
}

fn buildCachePathAlloc(allocator: std.mem.Allocator, dir: []const u8, sku: SkuKey) ![]u8 {
    var fname_buf: [128]u8 = undefined;
    const fname = try sku.cacheFileName(&fname_buf);
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, fname });
}

fn readFileAllocFlex(io: std.Io, path: []const u8, allocator: std.mem.Allocator, max_bytes: usize) ![]u8 {
    if (std.fs.path.isAbsolute(path)) {
        var f = try std.Io.Dir.openFileAbsolute(io, path, .{});
        defer f.close(io);
        var reader = f.reader(io, &.{});
        return reader.interface.allocRemaining(allocator, .limited(max_bytes));
    }
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(max_bytes));
}

var tmp_seq: std.atomic.Value(u32) = .init(0);

fn writeFileAtomic(allocator: std.mem.Allocator, io: std.Io, path: []const u8, bytes: []const u8) !void {
    if (comptime builtin.os.tag == .linux) {
        const pid: u32 = @intCast(linux.getpid());
        const seq = tmp_seq.fetchAdd(1, .monotonic);
        const tmp_z = try std.fmt.allocPrintSentinel(allocator, "{s}.tmp.{d}.{d}", .{ path, pid, seq }, 0);
        defer allocator.free(tmp_z);
        const dst_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(dst_z);
        @memcpy(dst_z, path);

        const rc = linux.open(tmp_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(rc);
        errdefer _ = linux.unlink(tmp_z.ptr);

        var off: usize = 0;
        while (off < bytes.len) {
            const wrc = linux.write(fd, bytes[off..].ptr, bytes.len - off);
            const err = linux.errno(wrc);
            if (err == .INTR) continue;
            if (err != .SUCCESS) {
                _ = linux.close(fd);
                return error.WriteFailed;
            }
            off += @intCast(wrc);
        }
        _ = linux.close(fd);

        if (linux.errno(linux.rename(tmp_z.ptr, dst_z.ptr)) != .SUCCESS) return error.RenameFailed;
    } else {
        try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = bytes });
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

test "parseMode validates off|calibrate|bandit" {
    try std.testing.expectEqual(AutotuneMode.off, parseMode("off").?);
    try std.testing.expectEqual(AutotuneMode.calibrate, parseMode("calibrate").?);
    try std.testing.expectEqual(AutotuneMode.bandit, parseMode("BANDIT").?);
    try std.testing.expectEqual(@as(?AutotuneMode, null), parseMode("jit"));
    try std.testing.expectEqual(@as(?AutotuneMode, null), parseMode(""));
}

test "off mode returns static arch_spec default and never writes cache or mutates state" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const sku = SkuKey.fromArchSpecDefault(.gfx1030);

    const ProbeSpy = struct {
        calls: u32 = 0,
        fn probe(ctx: *anyopaque, _: OpKind, _: MBucket, _: u8) ?u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            return 1000;
        }
    };
    var spy = ProbeSpy{};

    const non_existent_dir = "/tmp/hix2_autotune_off_should_not_exist";
    std.Io.Dir.cwd().deleteTree(io, non_existent_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, non_existent_dir) catch {};

    var at = LiveAutotuner.init(allocator, io, .{
        .mode = .off,
        .sku = sku,
        .cache_dir = non_existent_dir,
        .probe_fn = ProbeSpy.probe,
        .probe_ctx = &spy,
    });
    defer at.deinit();

    try std.testing.expectEqual(@as(?[]const u8, null), at.cacheFilePath());
    try std.testing.expectEqual(@as(u32, 0), spy.calls);
    try std.testing.expectEqual(@as(u64, 0), at.probe_calls);
    try std.testing.expect(!at.dirty);

    const expected = analyticalDefaultCandidate(sku, .dense_gemm, .m17_32);
    try std.testing.expectEqual(expected, at.selectVariant(.dense_gemm, .m17_32));
    at.recordLatencyNs(.dense_gemm, .m17_32, 3, 500);
    try std.testing.expectEqual(expected, at.selectVariant(.dense_gemm, .m17_32));
    try at.saveCache();

    // Ensure directory was never created.
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().openDir(io, non_existent_dir, .{}));
}

test "parseKfdCacheProperties distinguishes V620 vs 48GB W7800 vs 32GB W7800 topologies" {
    // V620 (gfx1030): 4 MiB L2 (4096 KB), 128 MiB L3 (131072 KB), plus L1 data/inst caches.
    const v620_fixture =
        \\processor_id_low 2147487744
        \\level 1
        \\size 16
        \\type 9
        \\processor_id_low 2147487744
        \\level 1
        \\size 32
        \\type 10
        \\processor_id_low 2147487744
        \\level 2
        \\size 4096
        \\type 9
        \\processor_id_low 2147487744
        \\level 3
        \\size 131072
        \\type 9
    ;
    const v620 = parseKfdCacheProperties(v620_fixture);
    try std.testing.expectEqual(@as(u32, 4096), v620.l2_kb);
    try std.testing.expectEqual(@as(u32, 131072), v620.l3_kb);
    try std.testing.expectEqual(@as(u32, 16), v620.l1_kb); // inst-only type=10 excluded

    // 48GB W7800 (gfx1100, 70 CUs): 6 MiB L2 (6144 KB), 96 MiB L3 (98304 KB).
    const w7800_48g_fixture =
        \\level 2
        \\size 6144
        \\type 9
        \\
        \\level 3
        \\size 98304
        \\type 9
    ;
    const w7800_48 = parseKfdCacheProperties(w7800_48g_fixture);
    try std.testing.expectEqual(@as(u32, 6144), w7800_48.l2_kb);
    try std.testing.expectEqual(@as(u32, 98304), w7800_48.l3_kb);

    // 32GB W7800 (gfx1100): 6 MiB L2 (6144 KB), 64 MiB L3 (65536 KB).
    const w7800_32g_fixture =
        \\level 2
        \\size 6144
        \\type 9
        \\
        \\level 3
        \\size 65536
        \\type 9
    ;
    const w7800_32 = parseKfdCacheProperties(w7800_32g_fixture);
    try std.testing.expectEqual(@as(u32, 6144), w7800_32.l2_kb);
    try std.testing.expectEqual(@as(u32, 65536), w7800_32.l3_kb);

    // Synthetic KFD + DRM sysfs tree end-to-end check for 70-CU W7800.
    if (comptime builtin.os.tag == .linux) {
        const allocator = std.testing.allocator;
        const io = std.testing.io;
        const pid = linux.getpid();
        const tmp_root = try std.fmt.allocPrint(allocator, "/tmp/hix2_kfd_topo_ut_{d}", .{pid});
        defer allocator.free(tmp_root);
        std.Io.Dir.cwd().deleteTree(io, tmp_root) catch {};
        defer std.Io.Dir.cwd().deleteTree(io, tmp_root) catch {};

        const kfd_node = try std.fmt.allocPrint(allocator, "{s}/kfd/nodes/9", .{tmp_root});
        defer allocator.free(kfd_node);
        const kfd_c2 = try std.fmt.allocPrint(allocator, "{s}/caches/0", .{kfd_node});
        defer allocator.free(kfd_c2);
        const kfd_c3 = try std.fmt.allocPrint(allocator, "{s}/caches/1", .{kfd_node});
        defer allocator.free(kfd_c3);
        const hwmon = try std.fmt.allocPrint(allocator, "{s}/drm/renderD136/device/hwmon/hwmon7", .{tmp_root});
        defer allocator.free(hwmon);
        try std.Io.Dir.cwd().createDirPath(io, kfd_c2);
        try std.Io.Dir.cwd().createDirPath(io, kfd_c3);
        try std.Io.Dir.cwd().createDirPath(io, hwmon);

        const p_node = try std.fmt.allocPrint(allocator, "{s}/properties", .{kfd_node});
        defer allocator.free(p_node);
        try writeFileAtomic(allocator, io, p_node, "drm_render_minor 136\nsimd_count 140\nsimd_per_cu 2\ngfx_target_version 110000\n");
        const p_c2 = try std.fmt.allocPrint(allocator, "{s}/properties", .{kfd_c2});
        defer allocator.free(p_c2);
        try writeFileAtomic(allocator, io, p_c2, "level 2\nsize 6144\ntype 9\n");
        const p_c3 = try std.fmt.allocPrint(allocator, "{s}/properties", .{kfd_c3});
        defer allocator.free(p_c3);
        try writeFileAtomic(allocator, io, p_c3, "level 3\nsize 98304\ntype 9\n");
        const p_pow = try std.fmt.allocPrint(allocator, "{s}/power1_cap", .{hwmon});
        defer allocator.free(p_pow);
        try writeFileAtomic(allocator, io, p_pow, "180000000\n");

        const kfd_root = try std.fmt.allocPrint(allocator, "{s}/kfd/nodes", .{tmp_root});
        defer allocator.free(kfd_root);
        const drm_root = try std.fmt.allocPrint(allocator, "{s}/drm", .{tmp_root});
        defer allocator.free(drm_root);

        const sku = queryKfdCacheTopologyFromRoots(kfd_root, drm_root, 136, .gfx1030, 72);
        try std.testing.expectEqual(arch_spec.ArchId.gfx1100, sku.arch_id);
        try std.testing.expectEqual(@as(u32, 70), sku.cu_count);
        try std.testing.expectEqual(@as(u32, 6144), sku.l2_kb);
        try std.testing.expectEqual(@as(u32, 98304), sku.l3_kb);
        try std.testing.expectEqual(@as(u32, 180), sku.power_cap_w);
    }
}

test "calibrate mode probes once, hits JSON cache on reload, and misses on L3 or power_cap change" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const pid = if (comptime builtin.os.tag == .linux) linux.getpid() else 1;
    const cache_dir = try std.fmt.allocPrint(allocator, "/tmp/hix2_autotune_cal_ut_{d}", .{pid});
    defer allocator.free(cache_dir);
    std.Io.Dir.cwd().deleteTree(io, cache_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, cache_dir) catch {};

    const ProbeCtx = struct {
        calls: u64 = 0,
        fn probe(ctx: *anyopaque, op: OpKind, mb: MBucket, cand: u8) ?u64 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.calls += 1;
            const target: u8 = @intCast((@intFromEnum(op) + @intFromEnum(mb)) % 4);
            return if (cand == target) 10_000 else 50_000 + @as(u64, cand) * 1000;
        }
    };

    const sku_v620 = SkuKey{
        .arch_id = .gfx1030,
        .cu_count = 72,
        .l2_kb = 4096,
        .l3_kb = 131072,
        .power_cap_w = 175,
    };

    // First init: cache miss -> probes all 4*8*4 = 128 candidates, saves JSON.
    var p1 = ProbeCtx{};
    {
        var at1 = LiveAutotuner.init(allocator, io, .{
            .mode = .calibrate,
            .sku = sku_v620,
            .cache_dir = cache_dir,
            .probe_fn = ProbeCtx.probe,
            .probe_ctx = &p1,
        });
        defer at1.deinit();

        try std.testing.expect(!at1.cache_hit);
        try std.testing.expect(at1.calibrated);
        try std.testing.expectEqual(@as(u64, OpKind.COUNT * MBucket.COUNT * 4), p1.calls);
        try std.testing.expect(std.mem.endsWith(u8, at1.cacheFilePath().?, "tune_gfx1030_cu72_l24096_l3131072_p175.json"));
        try std.testing.expectEqual(@as(u8, 2), at1.selectVariant(.hi2_v6_gemm, .m2_4));
    }

    // Second init with same SKU: cache hit -> 0 probes!
    var p2 = ProbeCtx{};
    {
        var at2 = LiveAutotuner.init(allocator, io, .{
            .mode = .calibrate,
            .sku = sku_v620,
            .cache_dir = cache_dir,
            .probe_fn = ProbeCtx.probe,
            .probe_ctx = &p2,
        });
        defer at2.deinit();

        try std.testing.expect(at2.cache_hit);
        try std.testing.expectEqual(@as(u64, 0), p2.calls);
        try std.testing.expectEqual(@as(u8, 2), at2.selectVariant(.hi2_v6_gemm, .m2_4));
    }

    // Different L3 cache size -> clean cache miss.
    var sku_small_l3 = sku_v620;
    sku_small_l3.l3_kb = 65536;
    var p3 = ProbeCtx{};
    {
        var at3 = LiveAutotuner.init(allocator, io, .{
            .mode = .calibrate,
            .sku = sku_small_l3,
            .cache_dir = cache_dir,
            .probe_fn = ProbeCtx.probe,
            .probe_ctx = &p3,
        });
        defer at3.deinit();
        try std.testing.expect(!at3.cache_hit);
        try std.testing.expectEqual(@as(u64, OpKind.COUNT * MBucket.COUNT * 4), p3.calls);
    }

    // Different power cap -> clean cache miss.
    var sku_low_pow = sku_v620;
    sku_low_pow.power_cap_w = 150;
    var p4 = ProbeCtx{};
    {
        var at4 = LiveAutotuner.init(allocator, io, .{
            .mode = .calibrate,
            .sku = sku_low_pow,
            .cache_dir = cache_dir,
            .probe_fn = ProbeCtx.probe,
            .probe_ctx = &p4,
        });
        defer at4.deinit();
        try std.testing.expect(!at4.cache_hit);
        try std.testing.expectEqual(@as(u64, OpKind.COUNT * MBucket.COUNT * 4), p4.calls);
    }
}

test "bandit mode explores, converges to fastest candidate, locks, reopens on thermal shift, and round-trips cache" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const pid = if (comptime builtin.os.tag == .linux) linux.getpid() else 1;
    const cache_dir = try std.fmt.allocPrint(allocator, "/tmp/hix2_autotune_bandit_ut_{d}", .{pid});
    defer allocator.free(cache_dir);
    std.Io.Dir.cwd().deleteTree(io, cache_dir) catch {};
    defer std.Io.Dir.cwd().deleteTree(io, cache_dir) catch {};

    const sku = SkuKey{
        .arch_id = .gfx1100,
        .cu_count = 70,
        .l2_kb = 6144,
        .l3_kb = 98304,
        .power_cap_w = 180,
    };
    const sim_lat = [4]u64{ 92_000, 74_000, 31_000, 68_000 }; // cand 2 is fastest

    {
        var at = LiveAutotuner.init(allocator, io, .{
            .mode = .bandit,
            .sku = sku,
            .cache_dir = cache_dir,
            .min_samples_per_cand = 3,
            .convergence_window = 6,
        });
        defer at.deinit();

        try std.testing.expect(!at.isLocked(.dense_gemm, .m33_64));
        var steps: usize = 0;
        while (!at.isLocked(.dense_gemm, .m33_64) and steps < 64) : (steps += 1) {
            const c = at.selectVariant(.dense_gemm, .m33_64);
            at.recordLatencyNs(.dense_gemm, .m33_64, c, sim_lat[c]);
        }

        try std.testing.expect(at.isLocked(.dense_gemm, .m33_64));
        try std.testing.expectEqual(@as(u8, 2), at.selectVariant(.dense_gemm, .m33_64));

        // Thermal shift re-opens unlocked exploration under updated power cap.
        try std.testing.expect(!at.reopenOnThermalShift(180));
        try std.testing.expect(at.reopenOnThermalShift(150));
        try std.testing.expect(!at.isLocked(.dense_gemm, .m33_64));

        // Re-converge on candidate 1 under the 150W cap.
        const shifted_lat = [4]u64{ 90_000, 28_000, 55_000, 72_000 };
        steps = 0;
        while (!at.isLocked(.dense_gemm, .m33_64) and steps < 64) : (steps += 1) {
            const c = at.selectVariant(.dense_gemm, .m33_64);
            at.recordLatencyNs(.dense_gemm, .m33_64, c, shifted_lat[c]);
        }
        try std.testing.expect(at.isLocked(.dense_gemm, .m33_64));
        try std.testing.expectEqual(@as(u8, 1), at.selectVariant(.dense_gemm, .m33_64));
    } // deinit() persists learned winners for power_cap_w=150

    // Reload from JSON cache and verify warm-started locked winner.
    var shifted_sku = sku;
    shifted_sku.power_cap_w = 150;
    var at_reload = LiveAutotuner.init(allocator, io, .{
        .mode = .bandit,
        .sku = shifted_sku,
        .cache_dir = cache_dir,
    });
    defer at_reload.deinit();
    try std.testing.expect(at_reload.cache_hit);
    try std.testing.expect(at_reload.isLocked(.dense_gemm, .m33_64));
    try std.testing.expectEqual(@as(u8, 1), at_reload.selectVariant(.dense_gemm, .m33_64));
}
