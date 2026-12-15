const std = @import("std");
const linux = std.os.linux;
const st = @import("../loader/safetensors.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const model_config = @import("../loader/model_config.zig");
const inkling2_pack = @import("inkling2/pack.zig");
const qwen4_pack = @import("qwen4/pack.zig");
const lfm3_pack = @import("lfm3/pack.zig");

pub const ModelConfigs = struct {
    cfg_json: ?[]u8,
    gen_json: ?[]u8,
    mc: model_config.ModelConfig,

    pub fn deinit(self: *ModelConfigs, allocator: std.mem.Allocator) void {
        if (self.cfg_json) |b| allocator.free(b);
        if (self.gen_json) |b| allocator.free(b);
    }
};

pub fn loadModelConfigs(allocator: std.mem.Allocator, model_dir: []const u8, require_config: bool) !ModelConfigs {
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_path);
    const cfg_bytes = try model_config.readSmallFilePosix(allocator, cfg_path, 4 * 1024 * 1024);
    errdefer if (cfg_bytes) |b| allocator.free(b);
    if (require_config and cfg_bytes == null) return error.MissingConfigJson;

    const gen_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{model_dir});
    defer allocator.free(gen_path);
    const gen_bytes = try model_config.readSmallFilePosix(allocator, gen_path, 1024 * 1024);
    errdefer if (gen_bytes) |b| allocator.free(b);

    var mc: model_config.ModelConfig = if (cfg_bytes) |b| try model_config.parseConfigJson(allocator, b) else .{};
    if (gen_bytes) |gb| mc.applyGenerationConfigJson(allocator, gb);
    return .{ .cfg_json = cfg_bytes, .gen_json = gen_bytes, .mc = mc };
}

pub const PackLock = struct {
    fd: linux.fd_t,

    pub fn acquire(allocator: std.mem.Allocator, out_pack_path: []const u8) !PackLock {
        const lock_path_z = try std.fmt.allocPrintSentinel(allocator, "{s}.lock", .{out_pack_path}, 0);
        defer allocator.free(lock_path_z);

        const lock_rc = linux.open(lock_path_z.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .CLOEXEC = true }, 0o644);
        if (linux.errno(lock_rc) != .SUCCESS) return error.OpenFailed;
        const lock_fd: linux.fd_t = @intCast(lock_rc);
        errdefer _ = linux.close(lock_fd);

        const LOCK_EX: usize = 2;
        while (true) {
            const frc = linux.syscall2(.flock, @as(usize, @bitCast(@as(isize, lock_fd))), LOCK_EX);
            const ferr = linux.errno(frc);
            if (ferr == .SUCCESS) break;
            if (ferr == .INTR) continue;
            return error.LockFailed;
        }
        return .{ .fd = lock_fd };
    }

    pub fn release(self: PackLock) void {
        const LOCK_UN: usize = 8;
        _ = linux.syscall2(.flock, @as(usize, @bitCast(@as(isize, self.fd))), LOCK_UN);
        _ = linux.close(self.fd);
    }
};

var tmp_seq_counter: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

pub fn allocTmpPathZ(allocator: std.mem.Allocator, out_pack_path: []const u8) ![:0]u8 {
    const pid: u32 = @intCast(linux.getpid());
    const seq = tmp_seq_counter.fetchAdd(1, .monotonic);
    return std.fmt.allocPrintSentinel(allocator, "{s}.tmp.{d}.{d}", .{ out_pack_path, pid, seq }, 0);
}

pub fn renameTmpOver(allocator: std.mem.Allocator, tmp_path_z: [:0]const u8, out_pack_path: []const u8) !void {
    const out_path_z = try allocator.allocSentinel(u8, out_pack_path.len, 0);
    defer allocator.free(out_path_z);
    @memcpy(out_path_z, out_pack_path);
    if (linux.errno(linux.rename(tmp_path_z.ptr, out_path_z.ptr)) != .SUCCESS) return error.RenameFailed;
}

pub fn checkExistingPack(
    allocator: std.mem.Allocator,
    path: []const u8,
    required_flags: u32,
    expected_src_id: ?*const [32]u8,
) ?hix2pack.Hix2PackHeader {
    var pf = hix2pack.Hix2PackStream.open(allocator, path, false, expected_src_id != null) catch return null;
    defer pf.deinit();
    if ((pf.header.meta.flags & required_flags) != required_flags) return null;
    if (expected_src_id) |exp_id| {
        const got_id = pf.readEntryOptAlloc(allocator, "meta.source_id") catch return null;
        defer if (got_id) |b| allocator.free(b);
        const id_bytes = got_id orelse return null;
        if (!std.mem.eql(u8, id_bytes, exp_id)) return null;
    }
    return pf.header;
}

pub const PlanSpec = struct {
    name: []u8,
    dtype: st.DType,
    shape: [4]usize,
    ndim: u8,
    byte_len: u64,
};

pub fn deinitPlanSpecs(allocator: std.mem.Allocator, specs: *std.ArrayList(PlanSpec)) void {
    for (specs.items) |sp| allocator.free(sp.name);
    specs.deinit(allocator);
}

pub fn pushPlanSpec(allocator: std.mem.Allocator, list: *std.ArrayList(PlanSpec), name: []const u8, dt: st.DType, shp: []const usize) !void {
    var el: u64 = 1;
    var s_arr: [4]usize = .{ 0, 0, 0, 0 };
    for (shp, 0..) |d, i| {
        el *= @intCast(d);
        s_arr[i] = d;
    }
    try list.append(allocator, .{
        .name = try allocator.dupe(u8, name),
        .dtype = dt,
        .shape = s_arr,
        .ndim = @intCast(shp.len),
        .byte_len = el * dt.byteSize(),
    });
}

pub fn allocPlanItems(allocator: std.mem.Allocator, specs: []const PlanSpec) ![]hix2pack.PackPlanItem {
    const items = try allocator.alloc(hix2pack.PackPlanItem, specs.len);
    for (specs, 0..) |*sp, i| {
        items[i] = .{
            .name = sp.name,
            .dtype = sp.dtype,
            .shape = sp.shape[0..sp.ndim],
            .byte_len = sp.byte_len,
        };
    }
    return items;
}

/// Parses `<model_dir>/config.json` and streams an aligned, SHA256-verified
/// `.hix2pack` atomically via architecture-specific packer dispatch.
pub fn packCheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var cfgs = try loadModelConfigs(allocator, model_dir, false);
    defer cfgs.deinit(allocator);

    return switch (cfgs.mc.arch) {
        .inkling2_loop => inkling2_pack.packInkling2CheckpointAtomic(allocator, model_dir, out_pack_path, out),
        .qwen4_moe => qwen4_pack.packQwen4CheckpointAtomic(allocator, model_dir, out_pack_path, out),
        .lfm3_omni, .lfm3 => lfm3_pack.packLfm3CheckpointAtomic(allocator, model_dir, out_pack_path, out),
    };
}
