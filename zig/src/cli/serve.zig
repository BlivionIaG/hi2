const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util_mod = @import("util");
const cli_args = @import("args.zig");
const hal = @import("../hal/hal.zig");
const hix2pack = @import("../loader/hix2pack.zig");
const model_config = @import("../loader/model_config.zig");
const tokenizer = @import("../loader/tokenizer.zig");
const kv_conv_pager = @import("../model/inkling2/kv_conv_pager.zig");
const cfg = @import("../model/inkling2/config.zig").Inkling2Config;
const prefill = @import("../model/inkling2/prefill.zig");
const batched_decode = @import("../model/inkling2/batched_decode.zig");
const dspark = @import("../model/inkling2/dspark.zig");
const vision = @import("../model/inkling2/vision.zig");
const lfm3_engine = @import("../model/lfm3/engine.zig");
const qwen4_runner = @import("../model/qwen4/runner.zig");
const qwen4_e2e_test = @import("../model/qwen4/e2e_test.zig");
const backend_mod = @import("../model/backend.zig");
const spec = @import("../spec/spec.zig");
const io_uring_http = @import("../server/io_uring_http.zig");
const continuous_batch = @import("../model/inkling2/engine.zig");
const inkling2_engine_bench = @import("../model/inkling2/engine_bench.zig");
const ebpf_monitor = @import("../sched/ebpf_monitor.zig");
const chunk_policy = @import("../sched/chunk_policy.zig");
const telemetry = @import("../gpu/telemetry.zig");
const arch_spec = @import("../gpu/arch_spec.zig");
const live_autotune = @import("../gpu/live_autotune.zig");

comptime {
    if (telemetry.MAX_GPUS != abi.HIX2_TP_MAX_WORLD) {
        @compileError("telemetry.MAX_GPUS must match abi.HIX2_TP_MAX_WORLD");
    }
}

pub fn readDrmVramUsedBytes(io: std.Io, allocator: std.mem.Allocator, drm_render_minor: u32) ?u64 {
    var path_buf: [128]u8 = undefined;
    const path = std.fmt.bufPrint(&path_buf, "/sys/class/drm/renderD{d}/device/mem_info_vram_used", .{drm_render_minor}) catch return null;
    const data = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64)) catch return null;
    defer allocator.free(data);
    const trimmed = std.mem.trim(u8, data, " \t\r\n");
    return std.fmt.parseInt(u64, trimmed, 10) catch null;
}

pub fn waitForVramDrain(
    io: std.Io,
    allocator: std.mem.Allocator,
    drm_render_minor: u32,
    vram_total: u64,
    needed_bytes: u64,
    reserve_bytes: u64,
) ?u64 {
    var used = readDrmVramUsedBytes(io, allocator, drm_render_minor) orelse return null;
    var attempts: usize = 0;
    while ((vram_total -| used) < (needed_bytes +| reserve_bytes) and attempts < 40) : (attempts += 1) {
        var ts = linux.timespec{ .sec = 0, .nsec = 50 * 1000 * 1000 };
        _ = linux.nanosleep(&ts, null);
        used = readDrmVramUsedBytes(io, allocator, drm_render_minor) orelse continue;
    }
    return used;
}

pub fn parseIpv4Host(host: []const u8) ![4]u8 {
    var ip_bytes = [4]u8{ 0, 0, 0, 0 };
    var it_ip = std.mem.splitScalar(u8, host, '.');
    var oct: usize = 0;
    while (it_ip.next()) |seg| : (oct += 1) {
        if (oct >= 4 or seg.len == 0) return error.InvalidServeHost;
        ip_bytes[oct] = std.fmt.parseInt(u8, seg, 10) catch return error.InvalidServeHost;
    }
    if (oct != 4) return error.InvalidServeHost;
    return ip_bytes;
}

pub const ServingSizingInput = struct {
    has_pack: bool,
    pack_payload_bytes: u64 = 0,
    pack_hi2_bytes: u64 = 0,
    pack_dense_i8_bytes: u64 = 0,
    pack_has_dspark: bool = false,
    pack_is_single_copy: bool = false,
    tp_world: u32 = 1,
    rank0_vram_bytes: u64 = 0,
    gpu_mem_utilization: f64 = 0.90,
    kv_mode: kv_conv_pager.KvCacheMode = .int8_per32,
    speculator_mode: continuous_batch.SpeculatorMode = .auto,
    max_active_seqs: usize = continuous_batch.DEFAULT_MAX_ACTIVE_SEQS,
    vision_max_cells: ?usize = null,
    explicit_max_seq_len: ?usize = null,
    explicit_kv_blocks: ?usize = null,
    moe_offload_vram_mb: usize = 0,
    model_cfg: model_config.ModelConfig = .{},
};

pub const ServingSizingResult = struct {
    max_seq_len: usize,
    blocks_per_visit: usize,
};

pub fn resolveServingSeqAndKvBlocks(in: ServingSizingInput) ServingSizingResult {
    const fallback_vram: u64 = 32 * @as(u64, 1024 * 1024 * 1024);
    const vram_bytes: u64 = if (in.rank0_vram_bytes > 0) in.rank0_vram_bytes else fallback_vram;
    const util = std.math.clamp(in.gpu_mem_utilization, 0.10, 0.98);
    const budget_bytes: u64 = @intFromFloat(@as(f64, @floatFromInt(vram_bytes)) * util);

    const w: u64 = @max(@as(u64, 1), in.tp_world);
    const mc = in.model_cfg;
    const nkv_local: usize = @max(@as(usize, 1), @as(usize, mc.num_key_value_heads) / @as(usize, @intCast(w)));
    const full_visits: usize = @max(@as(usize, 1), @as(usize, mc.fullAttnVisits()));
    const full_blk_bytes_total: u64 = @intCast(full_visits * kv_conv_pager.bytesPerBlock(in.kv_mode, nkv_local, mc.head_dim, kv_conv_pager.BLOCK_SIZE));

    if (!in.has_pack) {
        const seq_len = in.explicit_max_seq_len orelse 4096;
        const default_blks = @max(@as(usize, 512), (seq_len + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE + 16);
        return .{
            .max_seq_len = seq_len,
            .blocks_per_visit = in.explicit_kv_blocks orelse default_blks,
        };
    }

    const effective_pack: u64 = if (in.moe_offload_vram_mb > 0)
        (in.pack_payload_bytes -| in.pack_hi2_bytes)
    else blk: {
        const saved_hi2: u64 = if (!in.pack_is_single_copy)
            (if (in.pack_hi2_bytes > 0) (in.pack_hi2_bytes * 46) / 100 else (in.pack_payload_bytes * 38) / 100)
        else
            0;
        break :blk in.pack_payload_bytes -| saved_hi2;
    };
    const pack_per_rank: u64 = (effective_pack + w - 1) / w;
    const moe_pool_vram: u64 = if (in.moe_offload_vram_mb > 0) @as(u64, in.moe_offload_vram_mb) * 1024 * 1024 else 0;
    const dense_i8_est: u64 = if (in.pack_dense_i8_bytes > 0)
        in.pack_dense_i8_bytes
    else
        ((2_000 * @as(u64, 1024 * 1024)) / w + 200 * @as(u64, 1024 * 1024));
    const runtime_headroom: u64 = computeInkling2RuntimeHeadroom(mc, in.kv_mode, in.tp_world, in.max_active_seqs, in.vision_max_cells);
    const static_est = pack_per_rank + moe_pool_vram + dense_i8_est + runtime_headroom;
    const avail_kv_bytes: u64 = if (budget_bytes > static_est) budget_bytes - static_est else 256 * @as(u64, 1024 * 1024);

    const use_dspark = in.pack_has_dspark and (in.speculator_mode != .none);
    const mtp_nkv_local: usize = @max(@as(usize, 1), @as(usize, mc.mtp_num_key_value_heads));
    const dspark_reqs: u64 = @intCast(@min(in.max_active_seqs, 8));
    const dspark_blk_bytes: u64 = if (use_dspark)
        dspark_reqs * @as(u64, mtp_nkv_local) * 2 * kv_conv_pager.BLOCK_SIZE * @as(u64, mc.mtp_head_dim) * @sizeOf(u16)
    else
        0;

    if (in.explicit_max_seq_len) |exp_seq| {
        const needed_seq_blks = (exp_seq + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE + 16;
        if (in.explicit_kv_blocks) |exp_blks| {
            return .{ .max_seq_len = exp_seq, .blocks_per_visit = exp_blks };
        }
        const dspark_reserve: u64 = @as(u64, @intCast(needed_seq_blks)) * dspark_blk_bytes;
        const kv_pool_avail: u64 = if (avail_kv_bytes > dspark_reserve) avail_kv_bytes - dspark_reserve else 0;
        const max_fit_blks: usize = @intCast(kv_pool_avail / @max(@as(u64, 1), full_blk_bytes_total));
        const blocks = @max(needed_seq_blks, @min(max_fit_blks, needed_seq_blks * in.max_active_seqs));
        return .{ .max_seq_len = exp_seq, .blocks_per_visit = blocks };
    }

    const per_seq_blk_total: u64 = full_blk_bytes_total + dspark_blk_bytes;
    const fit_blks_u64: u64 = avail_kv_bytes / @max(@as(u64, 1), per_seq_blk_total);
    const model_max_blks: u64 = (mc.max_position_embeddings + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE;
    const clamped_blks: usize = @intCast(std.math.clamp(fit_blks_u64, 32, model_max_blks + 16));
    const max_pos_fit: usize = @min(mc.max_position_embeddings, (clamped_blks -| 16) * kv_conv_pager.BLOCK_SIZE);
    const aligned_seq_len = @max(@as(usize, 128), (max_pos_fit / kv_conv_pager.BLOCK_SIZE) * kv_conv_pager.BLOCK_SIZE);

    if (in.explicit_kv_blocks) |exp_blks| {
        return .{ .max_seq_len = aligned_seq_len, .blocks_per_visit = exp_blks };
    }
    const dspark_reserve: u64 = @as(u64, @intCast(aligned_seq_len / kv_conv_pager.BLOCK_SIZE + 16)) * dspark_blk_bytes;
    const kv_pool_avail: u64 = if (avail_kv_bytes > dspark_reserve) avail_kv_bytes - dspark_reserve else 0;
    const pool_blks: usize = @intCast(@max(@as(u64, clamped_blks), kv_pool_avail / @max(@as(u64, 1), full_blk_bytes_total)));
    return .{
        .max_seq_len = aligned_seq_len,
        .blocks_per_visit = @min(pool_blks, (aligned_seq_len / kv_conv_pager.BLOCK_SIZE + 16) * in.max_active_seqs),
    };
}

fn applyEosTokens(
    eng: anytype,
    active_model_cfg: *const model_config.ModelConfig,
    tok_ptr: ?*const tokenizer.BpeTokenizer,
    default_eos_id: ?u32,
) void {
    if (active_model_cfg.eosTokenSlice().len > 0) {
        eng.setEosTokens(active_model_cfg.eosTokenSlice());
    } else if (tok_ptr) |t| {
        eng.setEosTokens(t.eosSlice());
    } else if (default_eos_id) |deid| {
        eng.setEosTokens(&.{deid});
    }
}

fn serveHttpLoop(
    allocator: std.mem.Allocator,
    serve_host: []const u8,
    serve_port: u16,
    engine_backend: backend_mod.EngineBackend,
    tok_ptr: ?*const tokenizer.BpeTokenizer,
    srv_cfg: io_uring_http.ServerConfig,
    out: anytype,
) !void {
    const ip_bytes = try parseIpv4Host(serve_host);
    var srv = try io_uring_http.IoUringHttpServer.initWithConfig(allocator, ip_bytes, serve_port, engine_backend, tok_ptr, srv_cfg);
    defer srv.deinit();
    try out.print("[hix2-serve] OpenAI + Anthropic io_uring HTTP/SSE listening on {s}:{d}\n", .{ serve_host, srv.bound_port });
    try out.flush();
    var stop_flag = std.atomic.Value(bool).init(false);
    const StopSig = struct {
        var flag: ?*std.atomic.Value(bool) = null;
        fn handle(_: linux.SIG) callconv(.c) void {
            if (flag) |f| f.store(true, .release);
        }
    };
    StopSig.flag = &stop_flag;
    defer StopSig.flag = null;
    const sa = linux.Sigaction{
        .handler = .{ .handler = StopSig.handle },
        .mask = linux.sigemptyset(),
        .flags = 0,
    };
    const sa_dfl = linux.Sigaction{
        .handler = .{ .handler = linux.SIG.DFL },
        .mask = linux.sigemptyset(),
        .flags = 0,
    };
    _ = linux.sigaction(.INT, &sa, null);
    _ = linux.sigaction(.TERM, &sa, null);
    defer {
        _ = linux.sigaction(.INT, &sa_dfl, null);
        _ = linux.sigaction(.TERM, &sa_dfl, null);
    }
    try srv.run(&stop_flag);
}

fn makeServerConfig(c: CommonServeOpts, image_token_id: u32) io_uring_http.ServerConfig {
    return .{
        .max_conns = io_uring_http.MAX_CONNS,
        .max_header_bytes = io_uring_http.MAX_HEADER_BYTES,
        .max_body_bytes = io_uring_http.MAX_BODY_BYTES,
        .served_model_name = c.served_model_name,
        .chat_template = c.active_model_cfg.chat_template,
        .default_eos_id = c.default_eos_id,
        .image_token_id = image_token_id,
    };
}

fn serveHttpWithModel(
    c: CommonServeOpts,
    eng: anytype,
    tok_override: ?*const tokenizer.BpeTokenizer,
    image_token_id: u32,
    loopback_fn: anytype,
    banner_fn: anytype,
    out: anytype,
) !void {
    var owned_tok: ?tokenizer.BpeTokenizer = if (tok_override == null and c.tokenizer_path != null)
        try tokenizer.BpeTokenizer.loadFromFile(c.allocator, c.tokenizer_path.?)
    else
        null;
    defer if (owned_tok) |*t| t.deinit();
    const tok_ptr: ?*const tokenizer.BpeTokenizer = tok_override orelse (if (owned_tok) |*t| t else null);

    applyEosTokens(eng, &c.active_model_cfg, tok_ptr, c.default_eos_id);
    const at_opts = resolveAutotuneOptsWithEnv(c);
    const active_sku = resolveServeSkuKey(c.topo, at_opts.autotune_mode != .off);
    var autotuner = live_autotune.LiveAutotuner.init(c.allocator, c.io, .{
        .mode = at_opts.autotune_mode,
        .sku = active_sku,
        .cache_dir = at_opts.tune_cache_dir,
    });
    defer autotuner.deinit();

    var srv_cfg = makeServerConfig(c, image_token_id);
    var opt_sampler: ?telemetry.GpuTelemetrySampler = null;
    defer if (opt_sampler) |*s| s.deinit();
    if (c.run_test_server or c.run_serve) {
        const active_gpus = @min(@as(usize, c.topo.num_gpus), c.topo.gpus.len);
        var targets_buf: [telemetry.MAX_GPUS]telemetry.GpuTarget = undefined;
        for (0..active_gpus) |gi| {
            targets_buf[gi] = .{
                .gpu_index = c.topo.gpus[gi].dev_idx,
                .drm_render_minor = c.topo.gpus[gi].drm_render_minor,
            };
        }
        opt_sampler = try telemetry.GpuTelemetrySampler.init(c.allocator, targets_buf[0..active_gpus]);
        srv_cfg.telemetry_sampler = &opt_sampler.?;
    }

    if (c.run_test_server) {
        if (@TypeOf(loopback_fn) != @TypeOf(null)) {
            try loopback_fn(c.allocator, eng, tok_ptr, srv_cfg, out);
        }
    }
    if (c.run_serve) {
        try banner_fn(c, eng, &autotuner, out);
        serveHttpLoop(c.allocator, c.serve_host, c.serve_port, eng.backend(), tok_ptr, srv_cfg, out) catch |err| {
            std.debug.print("[hix2-serve] fatal error from serveHttpLoop: {s}\n", .{@errorName(err)});
            return err;
        };
    }
}

pub fn computeInkling2RuntimeHeadroom(
    mc: model_config.ModelConfig,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    max_active_seqs: usize,
    vision_max_cells: ?usize,
) u64 {
    const w: u64 = @max(@as(u64, 1), tp_world);
    const nkv_local: usize = @max(@as(usize, 1), @as(usize, mc.num_key_value_heads) / @as(usize, @intCast(w)));
    const swa_visits: usize = @intCast(mc.swaVisits());
    const vis_cells: u64 = @intCast(vision_max_cells orelse 2048);
    const swa_blk_bytes = kv_conv_pager.bytesPerBlock(kv_mode, nkv_local, mc.head_dim, kv_conv_pager.BLOCK_SIZE);
    const swa_per_seq = ((mc.sliding_window_size + kv_conv_pager.BLOCK_SIZE - 1) / kv_conv_pager.BLOCK_SIZE) * swa_visits * swa_blk_bytes;
    const conv_and_ws_per_seq: usize = 6 * 1024 * 1024;
    return 896 * @as(u64, 1024 * 1024) +
        vis_cells * 128 * 1024 +
        @as(u64, @intCast(max_active_seqs * (swa_per_seq + conv_and_ws_per_seq)));
}

pub fn perRankRamBudgetMb(total_ram_budget_mb: usize, tp_world: u32) usize {
    if (total_ram_budget_mb == 0) return 0;
    if (tp_world <= 1) return total_ram_budget_mb;
    return @max(@as(usize, 1), total_ram_budget_mb / @as(usize, tp_world));
}

pub fn computeMinAvailVram(
    io: std.Io,
    allocator: std.mem.Allocator,
    topo: hal.TopologyInfo,
    active_gpus: usize,
    gpu_mem_util: f64,
    min_needed_bytes: u64,
) u64 {
    var min_avail: u64 = std.math.maxInt(u64);
    for (0..active_gpus) |r| {
        const g = topo.gpus[r];
        const util_budget: u64 = @intFromFloat(@as(f64, @floatFromInt(g.vram_bytes)) * gpu_mem_util);
        const avail_r: u64 = if (waitForVramDrain(
            io,
            allocator,
            g.drm_render_minor,
            g.vram_bytes,
            min_needed_bytes,
            512 * 1024 * 1024,
        )) |used|
            @min(util_budget, (g.vram_bytes -| used) -| (512 * 1024 * 1024))
        else
            util_budget;
        min_avail = @min(min_avail, avail_r);
    }
    return min_avail;
}

pub const AutoOffloadPlan = struct {
    can_fit: bool = true,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    kv_offload_ram_mb: usize = 0,
};

pub fn resolveAutoOffload(
    avail_vram_bytes: u64,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    fixed_overhead_bytes: u64,
    ram_budget_mb: usize,
) AutoOffloadPlan {
    if (full_weights_bytes +| fixed_overhead_bytes <= avail_vram_bytes) {
        return .{
            .can_fit = true,
            .moe_offload_vram_mb = 0,
            .moe_offload_ram_mb = 0,
            .kv_offload_ram_mb = ram_budget_mb,
        };
    }
    const min_moe_pool: u64 = 512 * 1024 * 1024;
    if (offloaded_weights_bytes < full_weights_bytes and
        offloaded_weights_bytes +| fixed_overhead_bytes +| min_moe_pool <= avail_vram_bytes)
    {
        const leftover = avail_vram_bytes - (offloaded_weights_bytes + fixed_overhead_bytes);
        const max_experts = full_weights_bytes - offloaded_weights_bytes;
        const pool_bytes = @min(max_experts, @max(min_moe_pool, (leftover * 60) / 100));
        const moe_ram: usize = if (ram_budget_mb > 0) @max(@as(usize, 1), (ram_budget_mb * 3) / 4) else 0;
        return .{
            .can_fit = true,
            .moe_offload_vram_mb = @intCast(@max(@as(u64, 1), pool_bytes / (1024 * 1024))),
            .moe_offload_ram_mb = moe_ram,
            .kv_offload_ram_mb = ram_budget_mb -| moe_ram,
        };
    }
    return .{ .can_fit = false };
}

const SpillPaths = struct {
    allocator: std.mem.Allocator,
    instance_dir: ?[]u8 = null,
    kv_path: ?[]u8 = null,
    moe_path: ?[]u8 = null,

    fn deinit(self: *SpillPaths) void {
        if (self.kv_path) |p| self.allocator.free(p);
        if (self.moe_path) |p| self.allocator.free(p);
        if (self.instance_dir) |d| {
            if (self.allocator.allocSentinel(u8, d.len, 0)) |dz| {
                @memcpy(dz, d);
                _ = linux.rmdir(dz.ptr);
                self.allocator.free(dz);
            } else |_| {}
            self.allocator.free(d);
        }
    }
};

fn resolveSpillPaths(allocator: std.mem.Allocator, io: std.Io, spill_dir: ?[]const u8) !SpillPaths {
    const dir = spill_dir orelse return .{ .allocator = allocator };
    if (dir.len == 0) return error.InvalidArgs;
    const clean = std.mem.trimEnd(u8, dir, "/");
    const base = if (clean.len > 0) clean else "/";
    try std.Io.Dir.cwd().createDirPath(io, base);
    const prefix = if (std.mem.eql(u8, base, "/"))
        try allocator.dupe(u8, "/hix2_spill")
    else
        try std.fmt.allocPrint(allocator, "{s}/hix2_spill", .{base});
    defer allocator.free(prefix);
    const inst_dir = try util_mod.common.createPrivateTmpDir(allocator, prefix);
    errdefer {
        if (allocator.allocSentinel(u8, inst_dir.len, 0)) |dz| {
            @memcpy(dz, inst_dir);
            _ = linux.rmdir(dz.ptr);
            allocator.free(dz);
        } else |_| {}
        allocator.free(inst_dir);
    }
    const kv_p = try std.fmt.allocPrint(allocator, "{s}/kv_spill.bin", .{inst_dir});
    errdefer allocator.free(kv_p);
    const moe_p = try std.fmt.allocPrint(allocator, "{s}/moe_spill.bin", .{inst_dir});
    return .{ .allocator = allocator, .instance_dir = inst_dir, .kv_path = kv_p, .moe_path = moe_p };
}

fn attachVcnAuto(
    eng: anytype,
    backend_kind: hal.BackendKind,
    topo: hal.TopologyInfo,
    label: []const u8,
    out: anytype,
) void {
    if (backend_kind != .kfd_aql or topo.num_gpus == 0 or topo.gpus[0].drm_render_minor == 0) return;
    eng.attachVcn(topo.gpus[0].drm_render_minor) catch |err| {
        out.print("[hix2-serve] {s} VCN unavailable on renderD{d} ({s}); using CPU fallback\n", .{
            label, topo.gpus[0].drm_render_minor, @errorName(err),
        }) catch {};
    };
}

pub const CommonServeOpts = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    backend_kind: hal.BackendKind = .kfd_aql,
    pack_file_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
    served_model_name: []const u8,
    active_model_cfg: model_config.ModelConfig,
    default_eos_id: ?u32,
    tp_world: u32,
    gpu_ids: []const u32 = &.{0},
    gpu_mem_util: f64,
    max_seq_len_opt: ?usize,
    max_active_seqs: usize,
    ram_budget_mb: usize = 0,
    kv_resident_tokens: u32 = 0,
    kv_host_tokens: usize = 0,
    spill_dir: ?[]const u8 = null,
    speculator_mode: spec.SpeculatorMode = .auto,
    mtp_model_spec: ?[]const u8 = null,
    dflash2_model_spec: ?[]const u8 = null,
    serve_host: []const u8,
    serve_port: u16,
    run_test_server: bool,
    run_serve: bool,
    autotune_mode: live_autotune.AutotuneMode = .off,
    tune_cache_dir: ?[]const u8 = null,
};

pub const AutotuneCliOpts = cli_args.AutotuneCliOpts;
pub const AUTOTUNE_HELP_LINES = cli_args.AUTOTUNE_HELP_LINES;
pub const parseAutotuneServeFlag = cli_args.parseAutotuneServeFlag;
pub const parseAutotuneServeArgs = cli_args.parseAutotuneServeArgs;

pub fn resolveAutotuneOptsWithEnv(c: CommonServeOpts) AutotuneCliOpts {
    var mode = c.autotune_mode;
    if (mode == .off) {
        if (util_mod.env.getAutotuneRaw()) |s| {
            if (live_autotune.parseMode(s)) |parsed| mode = parsed;
        }
    }
    var dir = c.tune_cache_dir;
    if (dir == null) {
        if (util_mod.env.getTuneCacheDir()) |s| dir = s;
    }
    return .{ .autotune_mode = mode, .tune_cache_dir = dir };
}

pub fn resolveServeArchId(topo: hal.TopologyInfo) arch_spec.ArchId {
    if (topo.num_gpus == 0 or topo.backend == .cpu) return .gfx1030;
    const g = topo.gpus[0];
    if (g.gfx_target == 0 or g.gfx_target == hal.CPU_GFX_TARGET) return .gfx1030;
    var arch_buf: [16]u8 = undefined;
    const arch_name = hal.formatGfxArch(g.gfx_target, &arch_buf);
    return arch_spec.parseArchName(arch_name) orelse .gfx1030;
}

pub fn resolveServeSkuKey(topo: hal.TopologyInfo, query_kfd: bool) live_autotune.SkuKey {
    const arch_id = resolveServeArchId(topo);
    if (!query_kfd or topo.num_gpus == 0 or topo.backend == .cpu) {
        var sku = live_autotune.SkuKey.fromArchSpecDefault(arch_id);
        if (topo.num_gpus > 0 and topo.gpus[0].simd_count > 0) {
            const spc = @max(@as(u32, 1), topo.gpus[0].simd_per_cu);
            sku.cu_count = @max(@as(u32, 1), topo.gpus[0].simd_count / spc);
        }
        return sku;
    }
    const g = topo.gpus[0];
    const spc = @max(@as(u32, 1), g.simd_per_cu);
    const cus: u32 = if (g.simd_count > 0) @max(@as(u32, 1), g.simd_count / spc) else arch_spec.specFor(arch_id).default_cus;
    return live_autotune.queryKfdCacheTopologyWithFallback(g.drm_render_minor, arch_id, cus);
}

pub fn writeAutotuneBannerInfo(autotuner: *const live_autotune.LiveAutotuner, w: anytype) !void {
    if (autotuner.mode == .off) {
        try w.writeAll(" autotune=off");
    } else {
        try w.print(" autotune={s} l2_kb={d} l3_kb={d} power_cap_w={d}", .{
            @tagName(autotuner.mode),
            autotuner.sku.l2_kb,
            autotuner.sku.l3_kb,
            autotuner.sku.power_cap_w,
        });
    }
}

pub const Qwen4ServeOpts = struct {
    common: CommonServeOpts,
    sig: *hal.Signal,
    kv_cache_mode: kv_conv_pager.KvCacheMode = .fp16,
    auto_kv_mode: bool = false,
};

pub fn computeQwen4VramSnapshots(
    avail_vram: u64,
    used_vram: u64,
    snapshot_slot_bytes: u64,
    max_cap: usize,
) usize {
    if (snapshot_slot_bytes == 0 or max_cap == 0 or avail_vram <= used_vram) return 0;
    return @min(max_cap, @as(usize, @intCast((avail_vram - used_vram) / snapshot_slot_bytes)));
}

pub const Qwen4StreamSizing = struct {
    main: qwen4_runner.qsa_kvstream.StreamPlan,
    mtp: ?qwen4_runner.qsa_kvstream.StreamPlan,
    vram_bytes: u64,
    host_mirror_bytes: u64,
};

pub fn computeQwen4StreamSizing(
    mc: *const model_config.ModelConfig,
    max_seq: u32,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
    kv_resident_tokens: u32,
    kv_host_tokens: usize,
    max_active_seqs: usize,
) ?Qwen4StreamSizing {
    if (kv_resident_tokens == 0) return null;
    const counts = qwen4_runner.weights.countLayerKinds(mc);
    if (counts.qsa == 0) return null;
    const total_qsa = counts.qsa + @as(usize, if (want_mtp) 1 else 0);
    const tot_blk = qwen4_runner.weights.computeKvBytesPerBlockTp(mc, kv_mode, tp_world, want_mtp);
    const per_layer_blk_bytes: usize = @intCast(tot_blk / @max(total_qsa, 1));
    const main_plan = qwen4_runner.qsa_kvstream.planFromParams(
        counts.qsa,
        total_qsa,
        max_seq,
        kv_resident_tokens,
        kv_host_tokens,
        max_active_seqs,
        mc.indexer_budget,
        mc.indexer_compress_ratio,
        16,
        per_layer_blk_bytes,
        tp_world,
    );
    const mtp_plan = if (want_mtp) qwen4_runner.qsa_kvstream.planFromParams(
        1,
        total_qsa,
        max_seq,
        kv_resident_tokens,
        kv_host_tokens,
        max_active_seqs,
        mc.indexer_budget,
        mc.indexer_compress_ratio,
        16,
        per_layer_blk_bytes,
        tp_world,
    ) else null;
    return .{
        .main = main_plan,
        .mtp = mtp_plan,
        .vram_bytes = main_plan.vram_bytes + (if (mtp_plan) |mp| mp.vram_bytes else 0),
        .host_mirror_bytes = main_plan.host_mirror_bytes + (if (mtp_plan) |mp| mp.host_mirror_bytes else 0),
    };
}

pub fn computeQwen4MaxSlots(
    mc: *const model_config.ModelConfig,
    est_per_slot_bytes: u64,
    avail_state_vram: u64,
    max_seq: u32,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
    kv_resident_tokens: u32,
    kv_host_tokens: usize,
    user_max_active_seqs: usize,
) usize {
    const q4_max_slots_cap: usize = if (kv_resident_tokens > 0)
        @max(@as(usize, 1), user_max_active_seqs)
    else if (tp_world >= 2)
        8
    else
        4;
    const num_blocks_per_seq: usize = (@as(usize, max_seq) + 15) / 16 + 2;
    const kv_blk_bytes = qwen4_runner.weights.computeKvBytesPerBlockTp(mc, kv_mode, tp_world, want_mtp);
    const full_kv_per_slot: u64 = @as(u64, num_blocks_per_seq) * kv_blk_bytes;
    const non_kv_per_slot: u64 = est_per_slot_bytes -| full_kv_per_slot;
    const fitting_slots: usize = if (computeQwen4StreamSizing(mc, max_seq, kv_mode, tp_world, want_mtp, kv_resident_tokens, kv_host_tokens, user_max_active_seqs)) |ss| blk: {
        if (non_kv_per_slot > 0 and avail_state_vram >= ss.vram_bytes) {
            break :blk @intCast((avail_state_vram -| ss.vram_bytes) / non_kv_per_slot);
        }
        break :blk q4_max_slots_cap;
    } else if (est_per_slot_bytes > 0) blk: {
        if (tp_world >= 2 and non_kv_per_slot > 0 and avail_state_vram >= full_kv_per_slot) {
            break :blk @intCast((avail_state_vram -| full_kv_per_slot) / non_kv_per_slot);
        }
        break :blk @intCast(avail_state_vram / est_per_slot_bytes);
    } else q4_max_slots_cap;
    return @max(@as(usize, 1), @min(@min(user_max_active_seqs, q4_max_slots_cap), fitting_slots));
}

pub fn resolveQwen4AutoMaxSeq(
    mc: *const model_config.ModelConfig,
    full_weights_bytes: u64,
    avail_vram: u64,
    target_chunk: u32,
    user_max_active_seqs: usize,
    kv_mode: kv_conv_pager.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
    extra_weights_bytes: u64,
    extra_per_slot_bytes: u64,
    extra_scratch_bytes: u64,
) u32 {
    const model_max: u32 = @intCast(@max(@as(usize, 4096), mc.max_position_embeddings));
    const default_multi_seq: u32 = if (tp_world >= 2)
        @min(@as(u32, 262_144), model_max)
    else
        @min(@as(u32, 131_072), model_max);
    const user_max_slots: usize = @max(@as(usize, 1), @min(user_max_active_seqs, 4));
    const Helper = struct {
        fn fits(
            m: *const model_config.ModelConfig,
            fw: u64,
            avail: u64,
            seq: u32,
            chunk: u32,
            slots: usize,
            km: kv_conv_pager.KvCacheMode,
            tw: u32,
            mtp: bool,
            ew: u64,
            ep: u64,
            es: u64,
        ) bool {
            const est = qwen4_runner.weights.estimateServingVramFromConfig(m, fw, seq, chunk, km, tw, mtp) catch return false;
            const snap_reserve: u64 = if (seq >= 16_384) est.snapshot_slot_bytes else 0;
            const slots_state: u64 = if (tw >= 2) blk_pool: {
                const kv_blk_bytes = qwen4_runner.weights.computeKvBytesPerBlockTp(m, km, tw, mtp);
                const full_kv_per_slot: u64 = ((@as(u64, seq) + 15) / 16 + 2) * kv_blk_bytes;
                const non_kv_per_slot: u64 = est.per_slot_bytes -| full_kv_per_slot;
                if (kv_blk_bytes > 0 and non_kv_per_slot > 0) {
                    break :blk_pool (@as(u64, slots) * (non_kv_per_slot +| ep)) +| full_kv_per_slot;
                }
                break :blk_pool @as(u64, slots) * (est.per_slot_bytes +| ep);
            } else @as(u64, slots) * (est.per_slot_bytes +| ep);
            const total = est.weights_bytes +| ew +| est.scratch_bytes +| es +| slots_state +| snap_reserve;
            return total <= avail;
        }
    };

    if (user_max_slots > 1 and
        Helper.fits(mc, full_weights_bytes, avail_vram, default_multi_seq, target_chunk, 2, kv_mode, tp_world, want_mtp, extra_weights_bytes, extra_per_slot_bytes, extra_scratch_bytes))
    {
        return default_multi_seq;
    }

    const search_chunks = [_]u32{ target_chunk, 256 };
    for (search_chunks) |chunk| {
        if (!Helper.fits(mc, full_weights_bytes, avail_vram, 4096, chunk, 1, kv_mode, tp_world, want_mtp, extra_weights_bytes, extra_per_slot_bytes, extra_scratch_bytes)) {
            continue;
        }
        var lo: u32 = 4;
        var hi: u32 = @max(@as(u32, 4), model_max / 1024);
        var best: u32 = 4096;
        while (lo <= hi) {
            const mid = lo + (hi - lo) / 2;
            const seq = @min(model_max, mid * 1024);
            if (Helper.fits(mc, full_weights_bytes, avail_vram, seq, chunk, 1, kv_mode, tp_world, want_mtp, extra_weights_bytes, extra_per_slot_bytes, extra_scratch_bytes)) {
                best = seq;
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        return best;
    }

    return @min(@as(u32, 32_768), model_max);
}

pub fn resolveQwen4AutoKvMode(
    mc: *const model_config.ModelConfig,
    full_weights_bytes: u64,
    avail_vram: u64,
    target_chunk: u32,
    user_max_active_seqs: usize,
    explicit_max_seq_len: ?usize,
    kv_resident_tokens: u32,
    tp_world: u32,
    want_mtp: bool,
    extra_weights_bytes: u64,
    extra_per_slot_bytes: u64,
    extra_scratch_bytes: u64,
) kv_conv_pager.KvCacheMode {
    if (kv_resident_tokens > 0) return .int8_per32;

    const seq_fp16: u32 = if (explicit_max_seq_len) |exp|
        @intCast(exp)
    else
        resolveQwen4AutoMaxSeq(
            mc,
            full_weights_bytes,
            avail_vram,
            target_chunk,
            user_max_active_seqs,
            .fp16,
            tp_world,
            want_mtp,
            extra_weights_bytes,
            extra_per_slot_bytes,
            extra_scratch_bytes,
        );
    const seq_i8: u32 = if (explicit_max_seq_len) |exp|
        @intCast(exp)
    else
        resolveQwen4AutoMaxSeq(
            mc,
            full_weights_bytes,
            avail_vram,
            target_chunk,
            user_max_active_seqs,
            .int8_per32,
            tp_world,
            want_mtp,
            extra_weights_bytes,
            extra_per_slot_bytes,
            extra_scratch_bytes,
        );
    if (seq_i8 > seq_fp16) return .int8_per32;

    const est_fp16 = qwen4_runner.weights.estimateServingVramFromConfig(
        mc,
        full_weights_bytes,
        seq_fp16,
        target_chunk,
        .fp16,
        tp_world,
        want_mtp,
    ) catch return .int8_per32;
    const est_i8 = qwen4_runner.weights.estimateServingVramFromConfig(
        mc,
        full_weights_bytes,
        seq_i8,
        target_chunk,
        .int8_per32,
        tp_world,
        want_mtp,
    ) catch return .fp16;

    const fixed_fp16 = est_fp16.weights_bytes +| extra_weights_bytes +| est_fp16.scratch_bytes +| extra_scratch_bytes;
    const fixed_i8 = est_i8.weights_bytes +| extra_weights_bytes +| est_i8.scratch_bytes +| extra_scratch_bytes;
    const slot_fp16 = est_fp16.per_slot_bytes +| extra_per_slot_bytes;
    const slot_i8 = est_i8.per_slot_bytes +| extra_per_slot_bytes;
    if (fixed_fp16 +| slot_fp16 > avail_vram) return .int8_per32;

    const avail_state_fp16 = avail_vram -| fixed_fp16;
    const avail_state_i8 = avail_vram -| fixed_i8;
    const slots_fp16 = computeQwen4MaxSlots(
        mc,
        slot_fp16,
        avail_state_fp16,
        seq_fp16,
        .fp16,
        tp_world,
        want_mtp,
        0,
        0,
        user_max_active_seqs,
    );
    const slots_i8 = computeQwen4MaxSlots(
        mc,
        slot_i8,
        avail_state_i8,
        seq_i8,
        .int8_per32,
        tp_world,
        want_mtp,
        0,
        0,
        user_max_active_seqs,
    );
    if (slots_i8 > slots_fp16) return .int8_per32;

    if (seq_fp16 >= 16_384) {
        const used_fp16 = fixed_fp16 +| (@as(u64, slots_fp16) * slot_fp16);
        const used_i8 = fixed_i8 +| (@as(u64, slots_i8) * slot_i8);
        const snaps_fp16 = computeQwen4VramSnapshots(avail_vram, used_fp16, est_fp16.snapshot_slot_bytes, 16);
        const snaps_i8 = computeQwen4VramSnapshots(avail_vram, used_i8, est_i8.snapshot_slot_bytes, 16);
        if (snaps_fp16 == 0 and snaps_i8 >= 1) return .int8_per32;
    }

    return .fp16;
}

pub fn resolveQwen4TestKvMode(
    allocator: std.mem.Allocator,
    io: std.Io,
    topo: hal.TopologyInfo,
    tp_world: u32,
    gpu_mem_util: f64,
    pack_path: []const u8,
    max_seq: u32,
    target_chunk: u32,
    want_mtp: bool,
    want_df2: bool,
    df2_spec_path: ?[]const u8,
) !kv_conv_pager.KvCacheMode {
    const pack_info = try qwen4_runner.weights.readPackVramInfo(allocator, pack_path, tp_world);
    var df2_extra = qwen4_runner.Qwen4VramEstimate{
        .weights_bytes = 0,
        .per_slot_bytes = 0,
        .scratch_bytes = 0,
    };
    if (want_df2) {
        try qwen4_runner.weights.addDFlash2VramEstimate(allocator, &df2_extra, pack_path, max_seq, target_chunk, tp_world, df2_spec_path);
    }
    const min_est = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        max_seq,
        target_chunk,
        .int8_per32,
        tp_world,
        want_mtp,
    );
    const min_wait = min_est.weights_bytes +| df2_extra.weights_bytes +|
        min_est.scratch_bytes +| df2_extra.scratch_bytes +|
        min_est.per_slot_bytes +| df2_extra.per_slot_bytes;
    const pre_avail = computeMinAvailVram(io, allocator, topo, @intCast(tp_world), gpu_mem_util, min_wait);
    return resolveQwen4AutoKvMode(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        pre_avail,
        target_chunk,
        2,
        max_seq,
        0,
        tp_world,
        want_mtp,
        df2_extra.weights_bytes,
        df2_extra.per_slot_bytes,
        df2_extra.scratch_bytes,
    );
}

pub fn runQwen4ServeOrLoopback(opts: Qwen4ServeOpts, out: anytype) !void {
    const c = opts.common;
    const pfp = c.pack_file_path orelse {
        try out.print("Error: qwen4_moe serving requires --model <dir|repo|pack>\n", .{});
        return error.InvalidArgs;
    };
    if (c.tp_world != 1 and c.tp_world != 2 and c.tp_world != 4) {
        try out.print("Error: qwen4_moe supports TP=1, 2, or 4 via --gpus (got {d})\n", .{c.tp_world});
        return error.InvalidArgs;
    }
    if (c.topo.num_gpus < c.tp_world or c.gpu_ids.len < c.tp_world) {
        try out.print("Error: qwen4_moe --gpus count {d} requires {d} initialized GPUs (got topo={d}, ids={d})\n", .{
            c.tp_world,
            c.tp_world,
            c.topo.num_gpus,
            c.gpu_ids.len,
        });
        return error.InvalidArgs;
    }
    if (c.ram_budget_mb > 0 and c.ram_budget_mb < c.tp_world) {
        try out.print("Error: --ram-budget-mb ({d}) must be >= TP world size ({d})\n", .{ c.ram_budget_mb, c.tp_world });
        return error.InvalidArgs;
    }
    const q4_probe_chunk: u32 = 256;
    const q4_cu_count: u32 = if (c.topo.num_gpus > 0 and c.topo.gpus[0].simd_count > 0)
        @max(@as(u32, 1), c.topo.gpus[0].simd_count / 2)
    else
        72;
    const q4_target_chunk: u32 = selectQwen4PrefillChunk(q4_cu_count, c.tp_world, 0, 0, 0);
    const want_q4_df2: bool = (c.speculator_mode == .dflash2);
    const df2_spec_path: ?[]const u8 = c.dflash2_model_spec orelse c.mtp_model_spec;
    const pack_info = try qwen4_runner.weights.readPackVramInfo(c.allocator, pfp, c.tp_world);
    const want_q4_mtp: bool = (c.speculator_mode == .auto or c.speculator_mode == .mtp) and
        (c.mtp_model_spec != null or pack_info.has_mtp);
    if (want_q4_df2 and df2_spec_path == null) {
        try out.print("Error: --speculator dflash2 requires --dflash2-model <dir|file>\n", .{});
        return error.MissingDFlash2Weights;
    }
    if (c.speculator_mode == .dspark) {
        try out.print("Error: --speculator dspark is only supported on Inkling-2-Mini (use auto, mtp, dflash2, or none on qwen4_moe)\n", .{});
        return error.UnsupportedSpeculator;
    }
    if (c.speculator_mode == .mtp and !want_q4_mtp) {
        try out.print("Error: --speculator mtp requested but pack has no mtp.* entries and --mtp-model was not supplied\n", .{});
        return error.MissingMtpWeights;
    }
    var df2_extra = qwen4_runner.Qwen4VramEstimate{
        .weights_bytes = 0,
        .per_slot_bytes = 0,
        .scratch_bytes = 0,
    };
    if (want_q4_df2) {
        try qwen4_runner.weights.addDFlash2VramEstimate(c.allocator, &df2_extra, pfp, 4096, q4_target_chunk, c.tp_world, df2_spec_path);
    }
    const need_pre_avail = opts.auto_kv_mode or (c.max_seq_len_opt == null);
    const pre_avail: u64 = if (need_pre_avail) blk_pa: {
        const probe_kv: kv_conv_pager.KvCacheMode = if (opts.auto_kv_mode) .int8_per32 else opts.kv_cache_mode;
        const min_est = try qwen4_runner.weights.estimateServingVramFromConfig(
            &pack_info.mc,
            pack_info.full_weights_bytes,
            4096,
            q4_probe_chunk,
            probe_kv,
            c.tp_world,
            want_q4_mtp,
        );
        const min_fixed = min_est.scratch_bytes +| df2_extra.scratch_bytes +| min_est.per_slot_bytes +| df2_extra.per_slot_bytes;
        const min_full = min_est.weights_bytes +| df2_extra.weights_bytes +| min_fixed;
        const min_off_w = pack_info.offloaded_weights_bytes +|
            (min_est.weights_bytes -| pack_info.full_weights_bytes) +|
            df2_extra.weights_bytes;
        const min_wait = if (pack_info.offloaded_weights_bytes < pack_info.full_weights_bytes)
            @min(min_full, min_off_w +| min_fixed +| (512 * 1024 * 1024))
        else
            min_full;
        break :blk_pa computeMinAvailVram(c.io, c.allocator, c.topo, @intCast(c.tp_world), c.gpu_mem_util, min_wait);
    } else 0;
    const eff_kv_mode: kv_conv_pager.KvCacheMode = if (opts.auto_kv_mode)
        resolveQwen4AutoKvMode(
            &pack_info.mc,
            pack_info.full_weights_bytes,
            pre_avail,
            q4_target_chunk,
            c.max_active_seqs,
            c.max_seq_len_opt,
            c.kv_resident_tokens,
            c.tp_world,
            want_q4_mtp,
            df2_extra.weights_bytes,
            df2_extra.per_slot_bytes,
            df2_extra.scratch_bytes,
        )
    else
        opts.kv_cache_mode;
    const q4_max_seq: u32 = if (c.max_seq_len_opt) |exp_seq|
        @intCast(exp_seq)
    else
        resolveQwen4AutoMaxSeq(
            &pack_info.mc,
            pack_info.full_weights_bytes,
            pre_avail,
            q4_target_chunk,
            c.max_active_seqs,
            eff_kv_mode,
            c.tp_world,
            want_q4_mtp,
            df2_extra.weights_bytes,
            df2_extra.per_slot_bytes,
            df2_extra.scratch_bytes,
        );
    var q4_est_full = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        q4_max_seq,
        q4_probe_chunk,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
    );
    var q4_est_512 = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.full_weights_bytes,
        q4_max_seq,
        512,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
    );
    var q4_est_off = try qwen4_runner.weights.estimateServingVramFromConfig(
        &pack_info.mc,
        pack_info.offloaded_weights_bytes,
        q4_max_seq,
        q4_probe_chunk,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
    );
    if (want_q4_df2) {
        try qwen4_runner.weights.addDFlash2VramEstimate(c.allocator, &q4_est_full, pfp, q4_max_seq, q4_probe_chunk, c.tp_world, df2_spec_path);
        try qwen4_runner.weights.addDFlash2VramEstimate(c.allocator, &q4_est_512, pfp, q4_max_seq, 512, c.tp_world, df2_spec_path);
        try qwen4_runner.weights.addDFlash2VramEstimate(c.allocator, &q4_est_off, pfp, q4_max_seq, q4_probe_chunk, c.tp_world, df2_spec_path);
    }
    const q4_per_tok_scratch: u64 = (q4_est_512.scratch_bytes -| q4_est_full.scratch_bytes) / 256;
    const q4_base_scratch: u64 = q4_est_full.scratch_bytes -| (256 * q4_per_tok_scratch);
    const off_weights = q4_est_off.weights_bytes;
    const q4_stream_sizing = computeQwen4StreamSizing(
        &pack_info.mc,
        q4_max_seq,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
        c.kv_resident_tokens,
        c.kv_host_tokens,
        c.max_active_seqs,
    );
    const q4_num_blocks_per_seq_est: usize = (q4_max_seq + 15) / 16 + 2;
    const q4_kv_blk_bytes_est: u64 = qwen4_runner.weights.computeKvBytesPerBlockTp(&pack_info.mc, eff_kv_mode, c.tp_world, want_q4_mtp);
    const q4_full_kv_est: u64 = @as(u64, q4_num_blocks_per_seq_est) * q4_kv_blk_bytes_est;
    const q4_non_kv_est: u64 = q4_est_full.per_slot_bytes -| q4_full_kv_est;
    const fixed_overflow_state: u64 = if (q4_stream_sizing) |ss| ss.vram_bytes +| q4_non_kv_est else q4_est_full.per_slot_bytes;
    const fixed_overhead = q4_est_full.scratch_bytes +| fixed_overflow_state;
    const min_moe_pool: u64 = 512 * 1024 * 1024;
    const full_threshold = q4_est_full.weights_bytes +| fixed_overhead;
    const moe_threshold = off_weights +| fixed_overhead +| min_moe_pool;
    const wait_target = if (off_weights < q4_est_full.weights_bytes)
        @min(full_threshold, moe_threshold)
    else
        full_threshold;
    const q4_avail_vram = computeMinAvailVram(c.io, c.allocator, c.topo, @intCast(c.tp_world), c.gpu_mem_util, wait_target);
    const per_rank_ram_mb = perRankRamBudgetMb(c.ram_budget_mb, c.tp_world);
    const offload_plan = resolveAutoOffload(q4_avail_vram, q4_est_full.weights_bytes, off_weights, fixed_overhead, per_rank_ram_mb);
    if (!offload_plan.can_fit) {
        try out.print(
            "Error: insufficient VRAM for Qwen4 context={d} tp={d} (need >= {d} MiB/GPU, budget={d} MiB at util={d:.2}); pass --max-seq-len <n>\n",
            .{
                q4_max_seq,
                c.tp_world,
                wait_target / (1024 * 1024),
                q4_avail_vram / (1024 * 1024),
                c.gpu_mem_util,
            },
        );
        return error.OutOfMemory;
    }
    if (offload_plan.moe_offload_vram_mb > 0 and offload_plan.moe_offload_ram_mb > 0 and c.spill_dir == null) {
        const offloaded_experts = q4_est_full.weights_bytes -| off_weights;
        if (@as(u64, offload_plan.moe_offload_ram_mb) * 1024 * 1024 < offloaded_experts) {
            try out.print(
                "Error: MoE offload RAM share ({d} MiB/rank) is smaller than offloaded experts ({d} MiB/rank) and --spill-dir is unset; increase --ram-budget-mb or pass --spill-dir <dir>\n",
                .{ offload_plan.moe_offload_ram_mb, offloaded_experts / (1024 * 1024) },
            );
            return error.InvalidArgs;
        }
    }
    const eff_kv_offload_ram_mb: usize = if (c.kv_resident_tokens > 0) 0 else offload_plan.kv_offload_ram_mb;
    var spill = if (c.spill_dir != null and (eff_kv_offload_ram_mb > 0 or offload_plan.moe_offload_vram_mb > 0))
        try resolveSpillPaths(c.allocator, c.io, c.spill_dir)
    else
        SpillPaths{ .allocator = c.allocator };
    defer spill.deinit();

    const q4_weights_active = if (offload_plan.moe_offload_vram_mb > 0)
        off_weights + @as(u64, offload_plan.moe_offload_vram_mb) * 1024 * 1024
    else
        q4_est_full.weights_bytes;
    const q4_target_scratch: u64 = q4_base_scratch + @as(u64, q4_target_chunk) * q4_per_tok_scratch;
    const q4_fixed = q4_weights_active + q4_target_scratch;
    const q4_num_blocks_per_seq: usize = q4_num_blocks_per_seq_est;
    const q4_kv_blk_bytes: u64 = q4_kv_blk_bytes_est;
    const q4_full_kv_per_slot: u64 = q4_full_kv_est;
    const q4_non_kv_per_slot: u64 = q4_non_kv_est;
    const q4_avail_state: u64 = q4_avail_vram -| q4_fixed;
    const q4_max_seqs: usize = computeQwen4MaxSlots(
        &pack_info.mc,
        q4_est_full.per_slot_bytes,
        q4_avail_state,
        q4_max_seq,
        eff_kv_mode,
        c.tp_world,
        want_q4_mtp,
        c.kv_resident_tokens,
        c.kv_host_tokens,
        c.max_active_seqs,
    );
    const q4_min_state_est: u64 = if (q4_stream_sizing) |ss|
        (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| ss.vram_bytes
    else if (c.tp_world >= 2)
        (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| q4_full_kv_per_slot
    else
        @as(u64, q4_max_seqs) * q4_est_full.per_slot_bytes;
    const q4_rem_vram: u64 = q4_avail_vram -| (q4_weights_active + q4_min_state_est);
    const q4_chunk: u32 = selectQwen4PrefillChunk(
        q4_cu_count,
        c.tp_world,
        q4_rem_vram,
        q4_base_scratch,
        q4_per_tok_scratch,
    );
    const q4_actual_scratch: u64 = q4_base_scratch + @as(u64, q4_chunk) * q4_per_tok_scratch;
    const q4_snap_reserve: u64 = if (q4_max_seq >= 16_384) q4_est_full.snapshot_slot_bytes else 0;
    const q4_kv_blocks_per_layer: usize = if (q4_stream_sizing) |ss|
        ss.main.n_host_blocks
    else if (c.tp_world >= 2 and q4_kv_blk_bytes > 0) blk: {
        const kv_budget = q4_avail_vram -| (q4_weights_active +| q4_actual_scratch +| (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| q4_snap_reserve);
        const fit_blocks: usize = @intCast(kv_budget / q4_kv_blk_bytes);
        break :blk @max(q4_num_blocks_per_seq, @min(q4_max_seqs * q4_num_blocks_per_seq, fit_blocks));
    } else 0;
    const q4_state_vram_used: u64 = if (q4_stream_sizing) |ss|
        (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| ss.vram_bytes
    else if (q4_kv_blocks_per_layer > 0)
        (@as(u64, q4_max_seqs) * q4_non_kv_per_slot) +| (@as(u64, q4_kv_blocks_per_layer) * q4_kv_blk_bytes)
    else
        @as(u64, q4_max_seqs) * q4_est_full.per_slot_bytes;
    if (q4_stream_sizing) |ss| {
        try out.print(
            "info: qwen4 qsa kv-stream: resident_slots={d} ({d} tok) host_blocks={d} ({d} tok) stage_cap={d} vram={d}MiB/rank host_mirror={d}MiB/rank\n",
            .{
                ss.main.n_ring_slots,
                ss.main.n_ring_slots * 16,
                ss.main.n_host_blocks,
                ss.main.n_host_blocks * 16,
                ss.main.stage_cap_blocks,
                ss.vram_bytes / (1024 * 1024),
                ss.host_mirror_bytes / (1024 * 1024),
            },
        );
    }
    const q4_vram_snaps: usize = computeQwen4VramSnapshots(
        q4_avail_vram,
        q4_weights_active +| q4_state_vram_used +| q4_actual_scratch,
        q4_est_full.snapshot_slot_bytes,
        16,
    );
    var q4_eng = try qwen4_runner.Qwen4Engine.initFromPackTp(c.allocator, c.io, c.device, c.q, opts.sig, c.hsaco_dir, c.mem_kind, pfp, .{
        .max_seq_len = q4_max_seq,
        .max_chunk = q4_chunk,
        .max_active_seqs = q4_max_seqs,
        .kv_blocks_per_layer = q4_kv_blocks_per_layer,
        .max_vram_snapshots = q4_vram_snaps,
        .served_model_name = c.served_model_name,
        .ple_storage = .auto,
        .kv_mode = eff_kv_mode,
        .kv_offload_ram_mb = eff_kv_offload_ram_mb,
        .kv_offload_disk_path = if (eff_kv_offload_ram_mb > 0) spill.kv_path else null,
        .kv_resident_tokens = c.kv_resident_tokens,
        .kv_host_tokens = c.kv_host_tokens,
        .moe_offload_vram_mb = offload_plan.moe_offload_vram_mb,
        .moe_offload_ram_mb = offload_plan.moe_offload_ram_mb,
        .moe_offload_disk_path = if (offload_plan.moe_offload_vram_mb > 0) spill.moe_path else null,
        .moe_lookahead = true,
        .enable_graphs = true,
        .enable_megakernel = true,
        .speculator_mode = c.speculator_mode,
        .mtp_model_path = c.mtp_model_spec,
        .dflash2_model_path = df2_spec_path,
    }, c.tp_world, c.topo, c.gpu_ids, null);
    defer q4_eng.deinit();
    if (q4_eng.vision != null) {
        attachVcnAuto(q4_eng, c.backend_kind, c.topo, "Qwen4", out);
    }

    try serveHttpWithModel(
        c,
        q4_eng,
        null,
        q4_eng.modelInfo().image_token_id,
        qwen4_e2e_test.runQwen4ServerLoopbackCheck,
        struct {
            fn log(cmn: CommonServeOpts, eng_ptr: *qwen4_runner.Qwen4Engine, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const integ = ebpf_monitor.checkHostIntegrity(null, false);
                const vm_t = ebpf_monitor.snapshotTelemetry(cmn.io, cmn.allocator);
                const vram_snaps_cnt: usize = if (eng_ptr.vram_snap) |vs| vs.num_slots else 0;
                const mtp_max_draft: u32 = if (eng_ptr.mtp) |*mt| mt.max_draft_cap else 0;
                try w.print(
                    "[hix2-serve] arch=qwen4_moe model={s} tp={d} layers={d} max_seq_len={d} chunk={d} max_seqs={d} vram_snaps={d} kv={s} ple_storage={s} moe_offload_vram_mb={d} megakernel={} verify_mega={} speculator={s} mtp_max_draft={d} memlock_unlimited={} compact_unevictable={} evicted_ms={d}",
                    .{
                        cmn.served_model_name,
                        cmn.tp_world,
                        eng_ptr.w.layers.len,
                        eng_ptr.cfg.max_seq_len,
                        eng_ptr.cfg.max_chunk,
                        eng_ptr.slots.len,
                        vram_snaps_cnt,
                        @tagName(eng_ptr.cfg.kv_mode),
                        @tagName(eng_ptr.w.ple_storage),
                        eng_ptr.cfg.moe_offload_vram_mb,
                        eng_ptr.mega_worker != null,
                        eng_ptr.verify_mega_worker != null,
                        if (eng_ptr.dflash2 != null) "dflash2" else if (eng_ptr.mtp != null) "mtp" else "none",
                        mtp_max_draft,
                        integ.memlock_unlimited,
                        integ.compact_unevictable_allowed,
                        vm_t.evicted_ms,
                    },
                );
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

pub const Lfm3ServeOpts = struct {
    common: CommonServeOpts,
    sig: *hal.Signal,
};

pub fn runLfm3Serve(opts: Lfm3ServeOpts, out: anytype) !void {
    const c = opts.common;
    const pfp = c.pack_file_path orelse {
        try out.print("Error: lfm3_omni serving requires --model <dir|repo|pack>\n", .{});
        return error.InvalidArgs;
    };
    if (c.tp_world > 1) {
        try out.print("Error: lfm3_omni currently supports 1 GPU only\n", .{});
        return error.InvalidArgs;
    }
    if (c.ram_budget_mb > 0 or c.spill_dir != null) {
        try out.print("Error: lfm3_omni does not support --ram-budget-mb or --spill-dir\n", .{});
        return error.InvalidArgs;
    }
    const lfm3_max_seq: u32 = @intCast(c.max_seq_len_opt orelse @min(@as(usize, 32768), c.active_model_cfg.max_position_embeddings));
    const lfm3_cu_count: u32 = if (c.topo.num_gpus > 0 and c.topo.gpus[0].simd_count > 0)
        @max(@as(u32, 1), c.topo.gpus[0].simd_count / 2)
    else
        72;
    var ecfg = lfm3_engine.EngineConfig{
        .max_seq_len = lfm3_max_seq,
        .max_chunk = 256,
        .max_active_seqs = std.math.clamp(c.max_active_seqs, 1, lfm3_engine.max_batch_slots),
        .served_model_name = c.served_model_name,
    };
    const budget: u64 = @intFromFloat(@as(f64, @floatFromInt(c.topo.gpus[0].vram_bytes)) * c.gpu_mem_util);
    while (ecfg.max_active_seqs > 1 and lfm3_engine.estimateVramBytes(ecfg) > budget) ecfg.max_active_seqs -= 1;
    if (lfm3_engine.estimateVramBytes(ecfg) > budget) {
        try out.print("Error: insufficient VRAM for lfm3_omni context={d} (need {d} MiB, budget {d} MiB); pass --max-seq-len <n>\n", .{
            ecfg.max_seq_len,
            lfm3_engine.estimateVramBytes(ecfg) / (1024 * 1024),
            budget / (1024 * 1024),
        });
        return error.OutOfMemory;
    }
    const lfm3_est_256 = lfm3_engine.estimateVramBytes(ecfg);
    var lfm3_cfg_512 = ecfg;
    lfm3_cfg_512.max_chunk = 512;
    const lfm3_est_512 = lfm3_engine.estimateVramBytes(lfm3_cfg_512);
    const lfm3_per_tok: u64 = (lfm3_est_512 -| lfm3_est_256) / 256;
    const lfm3_rem: u64 = budget -| (lfm3_est_256 -| (256 * lfm3_per_tok));
    ecfg.max_chunk = chunk_policy.selectPrefillChunk(.{
        .cu_count = lfm3_cu_count,
        .tp_world = 1,
        .avail_scratch_vram = lfm3_rem,
        .scratch_bytes_per_tok = lfm3_per_tok,
    });
    const eng = try lfm3_engine.Lfm3Engine.initFromPack(c.allocator, c.io, c.device, c.q, opts.sig, c.hsaco_dir, c.mem_kind, pfp, ecfg);
    defer eng.deinit();
    attachVcnAuto(eng, c.backend_kind, c.topo, "LFM3", out);

    try serveHttpWithModel(
        c,
        eng,
        null,
        lfm3_engine.image_token_id,
        null,
        struct {
            fn log(cmn: CommonServeOpts, eng_ptr: *lfm3_engine.Lfm3Engine, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const mc = eng_ptr.cfg;
                try w.print("[hix2-serve] arch=lfm3_omni model={s} max_seq_len={d} chunk={d} max_seqs={d} vram_est={d}MiB", .{
                    cmn.served_model_name,
                    mc.max_seq_len,
                    mc.max_chunk,
                    mc.max_active_seqs,
                    lfm3_engine.estimateVramBytes(mc) / (1024 * 1024),
                });
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
            }
        }.log,
        out,
    );
}

pub const Inkling2ServeOpts = struct {
    common: CommonServeOpts,
    kv_cache_mode: kv_conv_pager.KvCacheMode,
    moe_prefill_act: continuous_batch.MoePrefillAct = .int8,
    p3_k: prefill.Phase3Kernels,
    bk_s: batched_decode.BatchedDecodeKernels,
    vk_s: vision.VisionKernels,
    dk_s: dspark.DsparkKernels,
};

pub fn runInkling2ServeOrLoopback(opts: Inkling2ServeOpts, out: anytype) !void {
    const c = opts.common;
    var pack_payload_bytes: u64 = 0;
    var pack_hi2_bytes: u64 = 0;
    var pack_dense_i8_bytes: u64 = 0;
    var pack_has_dspark = false;
    var pack_is_single_copy = false;
    if (c.pack_file_path) |pfp| {
        var stream = try hix2pack.Hix2PackStream.open(c.allocator, pfp, true, false);
        defer stream.deinit();
        pack_payload_bytes = stream.header.payload_bytes;
        pack_has_dspark = (stream.header.meta.flags & 2) != 0;
        pack_is_single_copy = (stream.header.meta.flags & hix2pack.PACK_FLAG_SINGLE_COPY_MOE) != 0;
        for (stream.entries) |ent| {
            if (std.mem.endsWith(u8, ent.name, ".hi2blob")) {
                pack_hi2_bytes += ent.byte_len;
            } else if (!std.mem.startsWith(u8, ent.name, "vis.") and !std.mem.startsWith(u8, ent.name, "mtp.")) {
                const is_sharded_dense =
                    std.mem.endsWith(u8, ent.name, ".w_q") or
                    std.mem.endsWith(u8, ent.name, ".w_k") or
                    std.mem.endsWith(u8, ent.name, ".w_v") or
                    std.mem.endsWith(u8, ent.name, ".w_gate") or
                    std.mem.endsWith(u8, ent.name, ".w_rel") or
                    std.mem.endsWith(u8, ent.name, ".w_sink") or
                    std.mem.endsWith(u8, ent.name, ".w_o") or
                    std.mem.endsWith(u8, ent.name, ".w_dyn_k") or
                    std.mem.endsWith(u8, ent.name, ".w_dyn_v");
                const is_msg_dense =
                    std.mem.endsWith(u8, ent.name, "_msg_wd") or
                    std.mem.endsWith(u8, ent.name, "_msg_wf") or
                    std.mem.endsWith(u8, ent.name, "_msg_wg");
                if (is_sharded_dense or is_msg_dense) {
                    const rows: u64 = if (ent.ndim >= 2)
                        (if (ent.ndim == 3) ent.shape[0] * ent.shape[1] else ent.shape[0])
                    else
                        1;
                    const cols: u64 = if (ent.ndim >= 2) ent.shape[ent.ndim - 1] else 1;
                    const tot_i8 = std.mem.alignForward(u64, rows * cols, 64) + std.mem.alignForward(u64, rows * @sizeOf(f32), 64) + 128;
                    pack_dense_i8_bytes += if (is_sharded_dense) ((tot_i8 + c.tp_world - 1) / c.tp_world + 4096) else tot_i8;
                } else if (std.mem.endsWith(u8, ent.name, ".w_router")) {
                    pack_dense_i8_bytes += std.mem.alignForward(u64, ent.byte_len / 2, 64) + 64;
                }
            }
        }
    }
    const active_gpus = @min(@as(usize, c.topo.num_gpus), c.topo.gpus.len);
    var min_vram_bytes: u64 = if (active_gpus > 0) c.topo.gpus[0].vram_bytes else 0;
    for (c.topo.gpus[0..active_gpus]) |g| {
        if (g.vram_bytes > 0 and (min_vram_bytes == 0 or g.vram_bytes < min_vram_bytes)) {
            min_vram_bytes = g.vram_bytes;
        }
    }

    const avail_budget: u64 = @intFromFloat(@as(f64, @floatFromInt(if (min_vram_bytes > 0) min_vram_bytes else 32 * @as(u64, 1024 * 1024 * 1024))) * std.math.clamp(c.gpu_mem_util, 0.10, 0.98));
    const w64: u64 = @max(@as(u64, 1), c.tp_world);
    const saved_hi2: u64 = if (c.pack_file_path != null and !pack_is_single_copy)
        (if (pack_hi2_bytes > 0) (pack_hi2_bytes * 46) / 100 else (pack_payload_bytes * 38) / 100)
    else
        0;
    const effective_full_pack = pack_payload_bytes -| saved_hi2;
    const dense_est: u64 = if (c.pack_file_path != null and pack_dense_i8_bytes > 0)
        pack_dense_i8_bytes
    else if (c.pack_file_path != null)
        ((2_000 * @as(u64, 1024 * 1024)) / w64 + 200 * @as(u64, 1024 * 1024))
    else
        0;
    const full_weights_per_rank = (effective_full_pack + w64 - 1) / w64 + dense_est;
    const offloaded_per_rank = ((pack_payload_bytes -| pack_hi2_bytes) + w64 - 1) / w64 + dense_est;
    const min_runtime_and_kv: u64 = computeInkling2RuntimeHeadroom(c.active_model_cfg, opts.kv_cache_mode, c.tp_world, c.max_active_seqs, null) + 256 * 1024 * 1024;
    if (c.ram_budget_mb > 0 and c.ram_budget_mb < c.tp_world) {
        try out.print("Error: --ram-budget-mb ({d}) must be >= TP world size ({d})\n", .{ c.ram_budget_mb, c.tp_world });
        return error.InvalidArgs;
    }
    const per_rank_ram_mb = perRankRamBudgetMb(c.ram_budget_mb, c.tp_world);
    const offload_plan: AutoOffloadPlan = if (c.pack_file_path != null and pack_hi2_bytes > 0)
        resolveAutoOffload(avail_budget, full_weights_per_rank, offloaded_per_rank, min_runtime_and_kv, per_rank_ram_mb)
    else
        .{ .can_fit = true, .kv_offload_ram_mb = per_rank_ram_mb };
    if (!offload_plan.can_fit) {
        try out.print(
            "Error: insufficient VRAM for Inkling2 (need >= {d} MiB/GPU, budget={d} MiB at util={d:.2}); reduce --max-active-seqs or increase --gpu-memory-utilization\n",
            .{ (offloaded_per_rank +| min_runtime_and_kv +| (512 * 1024 * 1024)) / (1024 * 1024), avail_budget / (1024 * 1024), c.gpu_mem_util },
        );
        return error.OutOfMemory;
    }
    if (offload_plan.moe_offload_vram_mb > 0 and offload_plan.moe_offload_ram_mb > 0 and c.spill_dir == null) {
        const offloaded_experts = full_weights_per_rank -| offloaded_per_rank;
        if (@as(u64, offload_plan.moe_offload_ram_mb) * 1024 * 1024 < offloaded_experts) {
            try out.print(
                "Error: MoE offload RAM share ({d} MiB/rank) is smaller than offloaded experts ({d} MiB/rank) and --spill-dir is unset; increase --ram-budget-mb or pass --spill-dir <dir>\n",
                .{ offload_plan.moe_offload_ram_mb, offloaded_experts / (1024 * 1024) },
            );
            return error.InvalidArgs;
        }
    }
    var spill = if (c.spill_dir != null and (offload_plan.kv_offload_ram_mb > 0 or offload_plan.moe_offload_vram_mb > 0))
        try resolveSpillPaths(c.allocator, c.io, c.spill_dir)
    else
        SpillPaths{ .allocator = c.allocator };
    defer spill.deinit();

    const sizing = resolveServingSeqAndKvBlocks(.{
        .has_pack = (c.pack_file_path != null),
        .pack_payload_bytes = pack_payload_bytes,
        .pack_hi2_bytes = pack_hi2_bytes,
        .pack_dense_i8_bytes = pack_dense_i8_bytes,
        .pack_has_dspark = pack_has_dspark,
        .pack_is_single_copy = pack_is_single_copy,
        .tp_world = c.tp_world,
        .rank0_vram_bytes = min_vram_bytes,
        .gpu_mem_utilization = c.gpu_mem_util,
        .kv_mode = opts.kv_cache_mode,
        .speculator_mode = c.speculator_mode,
        .max_active_seqs = c.max_active_seqs,
        .explicit_max_seq_len = c.max_seq_len_opt,
        .moe_offload_vram_mb = offload_plan.moe_offload_vram_mb,
        .model_cfg = c.active_model_cfg,
    });
    var opt_tok: ?tokenizer.BpeTokenizer = if (c.tokenizer_path) |tp| try tokenizer.BpeTokenizer.loadFromFile(c.allocator, tp) else null;
    defer if (opt_tok) |*t| t.deinit();
    const tok_ptr: ?*const tokenizer.BpeTokenizer = if (opt_tok) |*t| t else null;
    const resolved_image_tok_id: u32 = (if (tok_ptr) |t| t.image_token_id else null) orelse c.active_model_cfg.image_token_id orelse cfg.image_token_id;

    const ink_cu_count: u32 = if (active_gpus > 0 and c.topo.gpus[0].simd_count > 0)
        @max(@as(u32, 1), c.topo.gpus[0].simd_count / 2)
    else
        72;
    const ink_weights_active = if (offload_plan.moe_offload_vram_mb > 0)
        offloaded_per_rank + @as(u64, offload_plan.moe_offload_vram_mb) * 1024 * 1024
    else
        full_weights_per_rank;
    const ink_mc = c.active_model_cfg;
    const ink_nkv_loc: u64 = @max(@as(u64, 1), @as(u64, ink_mc.num_key_value_heads) / w64);
    const ink_full_visits: u64 = @max(@as(u64, 1), @as(u64, ink_mc.fullAttnVisits()));
    const ink_kv_bytes: u64 = @as(u64, sizing.blocks_per_visit) * ink_full_visits *
        @as(u64, kv_conv_pager.bytesPerBlock(opts.kv_cache_mode, @intCast(ink_nkv_loc), ink_mc.head_dim, kv_conv_pager.BLOCK_SIZE));
    const ink_rem_vram: u64 = avail_budget -| (ink_weights_active + ink_kv_bytes + computeInkling2RuntimeHeadroom(ink_mc, opts.kv_cache_mode, c.tp_world, c.max_active_seqs, null));
    const ink_inter_loc: u64 = @max(@as(u64, 1), @as(u64, ink_mc.intermediate_size) / w64);
    const ink_per_tok_scratch: u64 = @as(u64, ink_mc.hidden_size) * 16 +
        @as(u64, ink_mc.num_experts_per_tok) * (ink_inter_loc * 4 + @as(u64, ink_mc.hidden_size) * 4) +
        @as(u64, ink_mc.num_attention_heads) * @as(u64, ink_mc.head_dim) * 16;
    const ink_prefill_chunk: usize = chunk_policy.selectPrefillChunk(.{
        .cu_count = ink_cu_count,
        .tp_world = c.tp_world,
        .avail_scratch_vram = ink_rem_vram,
        .scratch_base_bytes = 32 * 1024 * 1024,
        .scratch_bytes_per_tok = ink_per_tok_scratch,
        .max_chunk_cap = 768,
        .cu_tok_mult = 11,
    });

    const eng_cfg = continuous_batch.EngineConfig{
        .kv_mode = opts.kv_cache_mode,
        .dense_mode = .auto,
        .moe_prefill_act = opts.moe_prefill_act,
        .speculator_mode = c.speculator_mode,
        .vcn_mode = .auto,
        .enable_megakernel = true,
        .enable_graphs = true,
        .max_active_seqs = c.max_active_seqs,
        .prefill_chunk = ink_prefill_chunk,
        .blocks_per_visit = sizing.blocks_per_visit,
        .max_seq_len = sizing.max_seq_len,
        .kv_offload_ram_mb = offload_plan.kv_offload_ram_mb,
        .kv_offload_disk_path = if (offload_plan.kv_offload_ram_mb > 0) spill.kv_path else null,
        .moe_offload_vram_mb = offload_plan.moe_offload_vram_mb,
        .moe_offload_ram_mb = offload_plan.moe_offload_ram_mb,
        .moe_offload_disk_path = if (offload_plan.moe_offload_vram_mb > 0) spill.moe_path else null,
        .moe_lookahead = true,
        .image_token_id = resolved_image_tok_id,
    };
    var eng = if (c.tp_world > 1)
        try continuous_batch.ContinuousBatchEngine.initTpWithConfig(
            c.allocator,
            c.io,
            c.device,
            c.q,
            c.hsaco_dir,
            c.topo,
            c.mem_kind,
            c.pack_file_path,
            null,
            eng_cfg,
            c.gpu_ids,
            opts.p3_k,
            opts.bk_s,
            opts.vk_s,
            opts.dk_s,
        )
    else if (c.pack_file_path) |pfp|
        try continuous_batch.ContinuousBatchEngine.initFromPackWithConfig(
            c.allocator,
            c.io,
            c.device,
            c.q,
            c.mem_kind,
            pfp,
            null,
            eng_cfg,
            opts.p3_k,
            opts.bk_s,
            opts.vk_s,
            opts.dk_s,
        )
    else
        try continuous_batch.ContinuousBatchEngine.initWithConfig(c.allocator, c.device, c.q, c.mem_kind, eng_cfg, opts.p3_k, opts.bk_s, opts.vk_s);
    defer eng.deinit();
    attachVcnAuto(&eng, c.backend_kind, c.topo, "Inkling2", out);

    try serveHttpWithModel(
        c,
        &eng,
        tok_ptr,
        resolved_image_tok_id,
        inkling2_engine_bench.runServerLoopbackSelfTest,
        struct {
            fn log(cmn: CommonServeOpts, eng_ptr: *continuous_batch.ContinuousBatchEngine, at: *const live_autotune.LiveAutotuner, w: anytype) !void {
                const integ = ebpf_monitor.checkHostIntegrity(null, false);
                const vm_t = ebpf_monitor.snapshotTelemetry(cmn.io, cmn.allocator);
                const active_spec: []const u8 = if (eng_ptr.enable_dspark and eng_ptr.dm != null) "dspark" else "none";
                const active_draft_vocab: usize = if (eng_ptr.dm) |*dm| (if (dm.hot_vocab_len > 0) dm.hot_vocab_len else eng_ptr.m.vocab_size) else 0;
                const active_dense: []const u8 = if (eng_ptr.dense_mode == abi.HIX2_DENSE_MODE_FP16) "fp16" else "w8a16";
                const active_moe_act: []const u8 = if (eng_ptr.m.moe_prefill_fp16) "a16" else "a8";
                const vcn_active = if (eng_ptr.vcn_ctx) |vc| vc.hasHardwareJpeg() else false;
                try w.print(
                    "[hix2-serve] model={s} tp={d} max_seq_len={d} kv_blocks={d} kv={s} dense={s} moe_act={s} max_seqs={d} chunk={d} megakernel={} mega_ctas={d} speculator={s} draft_vocab={d} vcn={} memlock_unlimited={} compact_unevictable={} evicted_ms={d}",
                    .{
                        cmn.served_model_name,
                        cmn.tp_world,
                        eng_ptr.m.pager.max_seq_len,
                        eng_ptr.m.pager.blocks_per_visit,
                        @tagName(eng_ptr.kv_mode),
                        active_dense,
                        active_moe_act,
                        cmn.max_active_seqs,
                        eng_ptr.prefill_chunk,
                        eng_ptr.enable_megakernel,
                        eng_ptr.m.mega_ctas,
                        active_spec,
                        active_draft_vocab,
                        vcn_active,
                        integ.memlock_unlimited,
                        integ.compact_unevictable_allowed,
                        vm_t.evicted_ms,
                    },
                );
                try writeAutotuneBannerInfo(at, w);
                try w.writeAll("\n");
                if (!integ.memlock_unlimited or integ.compact_unevictable_allowed != 0) {
                    try w.print("[WARN] host KFD memory integrity suboptimal (memlock_unlimited={} compact_unevictable={})\n", .{
                        integ.memlock_unlimited, integ.compact_unevictable_allowed,
                    });
                }
            }
        }.log,
        out,
    );
}

test "resolveServingSeqAndKvBlocks auto-fits model max to VRAM budget" {
    const no_pack = resolveServingSeqAndKvBlocks(.{ .has_pack = false });
    try std.testing.expectEqual(@as(usize, 4096), no_pack.max_seq_len);
    try std.testing.expectEqual(@as(usize, 512), no_pack.blocks_per_visit);

    const tp2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 2,
        .max_active_seqs = 2,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expectEqual(cfg.max_position_embeddings, tp2.max_seq_len);
    try std.testing.expect(tp2.blocks_per_visit >= cfg.max_position_embeddings / kv_conv_pager.BLOCK_SIZE);

    const tp2_b8 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 2,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expect(tp2_b8.max_seq_len >= 262_144 and tp2_b8.max_seq_len <= cfg.max_position_embeddings);

    const tp1 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expect(tp1.max_seq_len >= 65_536 and tp1.max_seq_len < cfg.max_position_embeddings);

    const tp1_solo = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
        .max_active_seqs = 1,
        .gpu_mem_utilization = 0.95,
    });
    try std.testing.expect(tp1_solo.max_seq_len >= 131_072 and tp1_solo.max_seq_len < cfg.max_position_embeddings);

    const exp = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .explicit_max_seq_len = 65536,
        .explicit_kv_blocks = 8192,
    });
    try std.testing.expectEqual(@as(usize, 65536), exp.max_seq_len);
    try std.testing.expectEqual(@as(usize, 8192), exp.blocks_per_visit);

    // Legacy dual-copy pack (~26 GB) strips duplicate _i8 weights on load (~9.2-9.9 GB reclaimed),
    // unlocking much larger KV capacity than an unstripped 26 GB layout.
    const tp1_legacy_with_hi2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_hi2_bytes = 20_000_000_000,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    const tp1_unstripped_26g = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 26_041_279_360,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expect(tp1_legacy_with_hi2.blocks_per_visit > tp1_unstripped_26g.blocks_per_visit);
    try std.testing.expect(tp1_legacy_with_hi2.max_seq_len >= tp1_unstripped_26g.max_seq_len);

    // Pre-packed single-copy .hix2pack already stores ~15.5 GB instead of ~26 GB: must not double-subtract.
    const tp1_prepacked_no_hi2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 15_500_000_000,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    const tp1_prepacked_with_hi2 = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 15_500_000_000,
        .pack_hi2_bytes = 10_000_000_000,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 32_195_477_504,
    });
    try std.testing.expectEqual(tp1_prepacked_no_hi2.blocks_per_visit, tp1_prepacked_with_hi2.blocks_per_visit);

    const tp1_moe_offload = resolveServingSeqAndKvBlocks(.{
        .has_pack = true,
        .pack_payload_bytes = 15_500_000_000,
        .pack_hi2_bytes = 10_000_000_000,
        .pack_is_single_copy = true,
        .pack_has_dspark = true,
        .tp_world = 1,
        .rank0_vram_bytes = 16 * @as(u64, 1024 * 1024 * 1024),
        .moe_offload_vram_mb = 2048,
    });
    try std.testing.expect(tp1_moe_offload.max_seq_len >= 16_384);
}

test "parseIpv4Host validates dotted IPv4 addresses" {
    try std.testing.expectEqual([4]u8{ 0, 0, 0, 0 }, try parseIpv4Host("0.0.0.0"));
    try std.testing.expectEqual([4]u8{ 127, 0, 0, 1 }, try parseIpv4Host("127.0.0.1"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("localhost"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("127.0.0"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("127.0.0.1.2"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("256.0.0.1"));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host(""));
    try std.testing.expectError(error.InvalidServeHost, parseIpv4Host("127..0.1"));
}

test "Qwen4ServeOpts defaults kv_cache_mode to fp16 and resolveAutoOffload adapts to VRAM" {
    const o = Qwen4ServeOpts{
        .common = .{
            .allocator = std.testing.allocator,
            .io = undefined,
            .device = undefined,
            .q = undefined,
            .hsaco_dir = "",
            .topo = undefined,
            .mem_kind = .host_vram_bar,
            .pack_file_path = null,
            .tokenizer_path = null,
            .served_model_name = "qwen4",
            .active_model_cfg = .{},
            .default_eos_id = null,
            .tp_world = 1,
            .gpu_mem_util = 0.9,
            .max_seq_len_opt = null,
            .max_active_seqs = 1,
            .serve_host = "127.0.0.1",
            .serve_port = 0,
            .run_test_server = false,
            .run_serve = false,
        },
        .sig = undefined,
    };
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.fp16, o.kv_cache_mode);
    try std.testing.expect(!o.auto_kv_mode);

    // Auto KV selection picks int8_per32 under tight VRAM / streaming / multi-slot pressure,
    // and fp16 when context + requested concurrency + snapshots all fit cleanly.
    const mc_q4 = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .full_attn_layer_mask = 0x88_8888_8888,
        .ple_layer_id = 2,
        .ple_embed_dim = 2048,
        .ple_conv_kernel_size = 4,
        .ngram_size = 3,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .hc_count = 4,
        .hc_lowrank = 256,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .vocab_size = 248320,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .max_position_embeddings = 1_048_576,
    };
    const w_q4_base: u64 = 19_488_564_096;
    const giB_q4: u64 = 1024 * 1024 * 1024;
    const avail_q4_24: u64 = @intFromFloat(@as(f64, @floatFromInt(24 * giB_q4)) * 0.90);
    const avail_q4_32: u64 = @intFromFloat(@as(f64, @floatFromInt(32 * giB_q4)) * 0.90);
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.int8_per32, resolveQwen4AutoKvMode(&mc_q4, w_q4_base, avail_q4_24, 768, 8, null, 0, 1, true, 0, 0, 0));
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.int8_per32, resolveQwen4AutoKvMode(&mc_q4, w_q4_base, avail_q4_32, 768, 8, null, 0, 1, true, 0, 0, 0));
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.int8_per32, resolveQwen4AutoKvMode(&mc_q4, w_q4_base, avail_q4_32, 768, 2, 8192, 16384, 1, true, 0, 0, 0));
    try std.testing.expectEqual(kv_conv_pager.KvCacheMode.fp16, resolveQwen4AutoKvMode(&mc_q4, w_q4_base, avail_q4_32, 256, 2, 8192, 0, 1, true, 0, 0, 0));

    const giB: u64 = 1024 * 1024 * 1024;
    // Fits resident in VRAM -> moe offload disabled, full ram budget assigned to KV
    const res = resolveAutoOffload(28 * giB, 16 * giB, 4 * giB, 2 * giB, 2048);
    try std.testing.expect(res.can_fit);
    try std.testing.expectEqual(@as(usize, 0), res.moe_offload_vram_mb);
    try std.testing.expectEqual(@as(usize, 2048), res.kv_offload_ram_mb);

    // Exceeds VRAM when resident -> auto-enables MoE offload and splits RAM budget 75/25
    const off = resolveAutoOffload(14 * giB, 18 * giB, 4 * giB, 2 * giB, 4096);
    try std.testing.expect(off.can_fit);
    try std.testing.expect(off.moe_offload_vram_mb >= 512);
    try std.testing.expectEqual(@as(usize, 3072), off.moe_offload_ram_mb);
    try std.testing.expectEqual(@as(usize, 1024), off.kv_offload_ram_mb);

    // Tiny positive RAM budget (1 MiB) must clamp moe_offload_ram_mb >= 1 (never 0 = unlimited)
    const tiny_off = resolveAutoOffload(14 * giB, 18 * giB, 4 * giB, 2 * giB, 1);
    try std.testing.expect(tiny_off.can_fit);
    try std.testing.expectEqual(@as(usize, 1), tiny_off.moe_offload_ram_mb);
    try std.testing.expectEqual(@as(usize, 0), tiny_off.kv_offload_ram_mb);

    // Insufficient even with MoE offloaded -> cannot fit
    const oom = resolveAutoOffload(5 * giB, 18 * giB, 4 * giB, 2 * giB, 0);
    try std.testing.expect(!oom.can_fit);
}

test "serve review fixes: perRankRamBudgetMb, runtime headroom SWA scaling, legacy offloaded weight, private spill dir" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expectEqual(@as(usize, 0), perRankRamBudgetMb(0, 2));
    try std.testing.expectEqual(@as(usize, 4096), perRankRamBudgetMb(4096, 1));
    try std.testing.expectEqual(@as(usize, 2048), perRankRamBudgetMb(4096, 2));
    try std.testing.expectEqual(@as(usize, 1024), perRankRamBudgetMb(4096, 4));

    const hr_8 = computeInkling2RuntimeHeadroom(.{}, .int8_per32, 1, 8, null);
    const hr_64 = computeInkling2RuntimeHeadroom(.{}, .int8_per32, 1, 64, null);
    try std.testing.expect(hr_64 > hr_8);

    // Legacy dual-copy pack offloaded weight must not deduct saved_hi2 twice
    const payload: u64 = 26_000_000_000;
    const hi2_bytes: u64 = 20_000_000_000;
    const offloaded_once = payload -| hi2_bytes; // 6 GB (not ~ -3.2 GB from double deduction)
    try std.testing.expectEqual(@as(u64, 6_000_000_000), offloaded_once);

    const parent_tmp = try util_mod.common.createPrivateTmpDir(allocator, "/tmp/hix2_spill_parent_ut");
    defer {
        if (allocator.allocSentinel(u8, parent_tmp.len, 0)) |dz| {
            @memcpy(dz, parent_tmp);
            _ = linux.rmdir(dz.ptr);
            allocator.free(dz);
        } else |_| {}
        allocator.free(parent_tmp);
    }
    try std.testing.expectError(error.InvalidArgs, resolveSpillPaths(allocator, io, ""));
    var sp = try resolveSpillPaths(allocator, io, parent_tmp);
    try std.testing.expect(sp.instance_dir != null);
    try std.testing.expect(std.mem.endsWith(u8, sp.kv_path.?, "/kv_spill.bin"));
    try std.testing.expect(std.mem.endsWith(u8, sp.moe_path.?, "/moe_spill.bin"));
    sp.deinit();
}

test "resolveQwen4AutoMaxSeq and computeQwen4VramSnapshots fit 24GiB and 32GiB GPUs cleanly" {
    const mc = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .hidden_size = 2048,
        .num_hidden_layers = 40,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .full_attn_layer_mask = 0x88_8888_8888,
        .ple_layer_id = 2,
        .ple_embed_dim = 2048,
        .ple_conv_kernel_size = 4,
        .ngram_size = 3,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 32,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .hc_count = 4,
        .hc_lowrank = 256,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .intermediate_size = 512,
        .shared_expert_intermediate_size = 512,
        .vocab_size = 248320,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .max_position_embeddings = 1_048_576,
    };
    const w_base: u64 = 19_488_564_096;
    const giB: u64 = 1024 * 1024 * 1024;

    const avail_24_090: u64 = @intFromFloat(@as(f64, @floatFromInt(24 * giB)) * 0.90);
    const avail_24_095: u64 = @intFromFloat(@as(f64, @floatFromInt(24 * giB)) * 0.95);
    const avail_32_090: u64 = @intFromFloat(@as(f64, @floatFromInt(32 * giB)) * 0.90);

    const seq_24_mtp_090 = resolveQwen4AutoMaxSeq(&mc, w_base, avail_24_090, 768, 8, .int8_per32, 1, true, 0, 0, 0);
    const seq_24_mtp_095 = resolveQwen4AutoMaxSeq(&mc, w_base, avail_24_095, 768, 1, .int8_per32, 1, true, 0, 0, 0);
    const seq_24_none_095 = resolveQwen4AutoMaxSeq(&mc, w_base, avail_24_095, 768, 1, .int8_per32, 1, false, 0, 0, 0);
    try std.testing.expect(seq_24_mtp_090 >= 112 * 1024);
    try std.testing.expect(seq_24_mtp_095 >= 192 * 1024);
    try std.testing.expect(seq_24_none_095 >= 328 * 1024);

    // 32 GiB preserves 128K multi-slot by default on TP=1, or scales > 650K when --max-active-seqs 1
    const seq_32_multi = resolveQwen4AutoMaxSeq(&mc, w_base, avail_32_090, 768, 8, .int8_per32, 1, true, 0, 0, 0);
    const seq_32_single = resolveQwen4AutoMaxSeq(&mc, w_base, avail_32_090, 768, 1, .int8_per32, 1, true, 0, 0, 0);
    try std.testing.expectEqual(@as(u32, 131_072), seq_32_multi);
    try std.testing.expect(seq_32_single >= 650 * 1024);

    // TP=4 Flash-Next (48L, H=2560, h_kv=2, D=256, int8_per32, ~30 GiB avail) auto-selects 262,144 via pooled KV
    const mc_fn = model_config.ModelConfig{
        .arch = .qwen4_moe,
        .hidden_size = 2560,
        .num_hidden_layers = 48,
        .num_attention_heads = 24,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .full_attention_interval = 4,
        .full_attn_layer_mask = 0x8888_8888_8888,
        .ple_layer_id = 2,
        .ple_embed_dim = 2560,
        .ple_conv_kernel_size = 4,
        .ngram_size = 3,
        .linear_num_key_heads = 16,
        .linear_num_value_heads = 48,
        .linear_key_head_dim = 128,
        .linear_value_head_dim = 128,
        .linear_conv_kernel_dim = 4,
        .hc_count = 4,
        .hc_lowrank = 320,
        .n_routed_experts = 512,
        .num_experts_per_tok = 10,
        .intermediate_size = 640,
        .shared_expert_intermediate_size = 640,
        .vocab_size = 248320,
        .indexer_n_heads = 4,
        .indexer_head_dim = 128,
        .indexer_compress_ratio = 4,
        .indexer_budget = 2048,
        .max_position_embeddings = 262_144,
    };
    const w_fn_tp4_rank: u64 = 18_700_000_000;
    const avail_fn_32_092: u64 = @intFromFloat(@as(f64, @floatFromInt(30 * giB)) * 0.98);
    const seq_fn_tp4 = resolveQwen4AutoMaxSeq(&mc_fn, w_fn_tp4_rank, avail_fn_32_092, 2048, 8, .int8_per32, 4, true, 0, 0, 0);
    try std.testing.expectEqual(@as(u32, 262_144), seq_fn_tp4);

    // With QSA RAM offloading (--kv-resident 16384 --kv-host-tokens 1048576), 8 concurrent slots @ 262k fit easily on 32 GiB VRAM.
    const est_fn_262k = try qwen4_runner.weights.estimateServingVramFromConfig(&mc_fn, w_fn_tp4_rank, 262_144, 4096, .int8_per32, 4, true);
    const avail_fn_state_32_090 = avail_32_090 -| (est_fn_262k.weights_bytes +| est_fn_262k.scratch_bytes);
    const slots_fn_stream = computeQwen4MaxSlots(&mc_fn, est_fn_262k.per_slot_bytes, avail_fn_state_32_090, 262_144, .int8_per32, 4, true, 16384, 1_048_576, 8);
    try std.testing.expectEqual(@as(usize, 8), slots_fn_stream);

    // Reserving 1 VRAM prefix snapshot slot keeps vram_snaps >= 1 on 24 GiB tight budgets.
    const est_24_mtp = try qwen4_runner.weights.estimateServingVramFromConfig(&mc, w_base, seq_24_mtp_095, 768, .int8_per32, 1, true);
    const used_24_mtp = est_24_mtp.weights_bytes +| est_24_mtp.per_slot_bytes +| est_24_mtp.scratch_bytes;
    try std.testing.expect(computeQwen4VramSnapshots(avail_24_095, used_24_mtp, est_24_mtp.snapshot_slot_bytes, 16) >= 1);

    const est_24_none = try qwen4_runner.weights.estimateServingVramFromConfig(&mc, w_base, seq_24_none_095, 768, .int8_per32, 1, false);
    const used_24_none = est_24_none.weights_bytes +| est_24_none.per_slot_bytes +| est_24_none.scratch_bytes;
    try std.testing.expect(computeQwen4VramSnapshots(avail_24_095, used_24_none, est_24_none.snapshot_slot_bytes, 16) >= 1);

    // Snapshot count is 0 when tight and scales up to cap with spare VRAM
    try std.testing.expectEqual(@as(usize, 0), computeQwen4VramSnapshots(avail_24_095, avail_24_095 - 1024, 100 * 1024 * 1024, 16));
    try std.testing.expectEqual(@as(usize, 3), computeQwen4VramSnapshots(avail_24_095, avail_24_095 - 350 * 1024 * 1024, 100 * 1024 * 1024, 16));
    try std.testing.expectEqual(@as(usize, 16), computeQwen4VramSnapshots(avail_32_090, avail_32_090 - 4 * giB, 100 * 1024 * 1024, 16));
}

pub fn selectQwen4PrefillChunk(
    cu_count: u32,
    tp_world: u32,
    avail_scratch_vram: u64,
    scratch_base_bytes: u64,
    scratch_bytes_per_tok: u64,
) u32 {
    const tp = @max(@as(u32, 1), tp_world);
    const cap: u32 = if (tp >= 4) 4096 else @min(@as(u32, 1024), 768 +| (tp - 1) * 128);
    const mult: u32 = if (tp >= 4) 57 else @min(@as(u32, 16), 11 +| (tp - 1) * 2);
    return chunk_policy.selectPrefillChunk(.{
        .cu_count = cu_count,
        .tp_world = tp_world,
        .avail_scratch_vram = avail_scratch_vram,
        .scratch_base_bytes = scratch_base_bytes,
        .scratch_bytes_per_tok = scratch_bytes_per_tok,
        .max_chunk_cap = cap,
        .cu_tok_mult = mult,
    });
}

test "selectQwen4PrefillChunk scales TP=4 cap cleanly while keeping TP=1 at 768" {
    const c_tp1 = selectQwen4PrefillChunk(72, 1, 0, 0, 0);
    const c_tp4 = selectQwen4PrefillChunk(72, 4, 0, 0, 0);
    try std.testing.expectEqual(@as(u32, 768), c_tp1);
    try std.testing.expectEqual(@as(u32, 4096), c_tp4);

    // Bounded scratch VRAM shrinks chunk safely below cap
    const c_tight = selectQwen4PrefillChunk(72, 4, 512 * 1024 * 1024, 128 * 1024 * 1024, 1024 * 1024);
    try std.testing.expect(c_tight <= 512);
}

test "parseAutotuneServeArgs parses --autotune and --tune-cache-dir and rejects invalid values" {
    var err_buf: [512]u8 = undefined;
    var ew = std.Io.Writer.fixed(&err_buf);

    const def = try parseAutotuneServeArgs(&.{}, &ew);
    try std.testing.expectEqual(live_autotune.AutotuneMode.off, def.autotune_mode);
    try std.testing.expectEqual(@as(?[]const u8, null), def.tune_cache_dir);

    const cal = try parseAutotuneServeArgs(&.{ "--autotune", "calibrate", "--tune-cache-dir", "/tmp/hix2_tune" }, &ew);
    try std.testing.expectEqual(live_autotune.AutotuneMode.calibrate, cal.autotune_mode);
    try std.testing.expectEqualStrings("/tmp/hix2_tune", cal.tune_cache_dir.?);

    const ban = try parseAutotuneServeArgs(&.{ "--autotune=bandit", "--tune-cache-dir=/var/cache/hix2" }, &ew);
    try std.testing.expectEqual(live_autotune.AutotuneMode.bandit, ban.autotune_mode);
    try std.testing.expectEqualStrings("/var/cache/hix2", ban.tune_cache_dir.?);

    try std.testing.expectError(error.InvalidArgs, parseAutotuneServeArgs(&.{ "--autotune", "bogus" }, &ew));
    try std.testing.expectError(error.InvalidArgs, parseAutotuneServeArgs(&.{"--autotune"}, &ew));
    try std.testing.expectError(error.InvalidArgs, parseAutotuneServeArgs(&.{ "--tune-cache-dir", "" }, &ew));
    try std.testing.expectError(error.InvalidArgs, parseAutotuneServeArgs(&.{ "--autotune", "--tune-cache-dir", "/tmp" }, &ew));
}

test "writeAutotuneBannerInfo and resolveServeSkuKey handle off vs active autotune modes" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const cpu_topo: hal.TopologyInfo = .{
        .backend = .cpu,
        .num_gpus = 1,
        .gpus = @splat(.{
            .dev_idx = 0,
            .gpu_id = 0,
            .drm_render_minor = 0,
            .simd_count = 144,
            .gfx_target = hal.CPU_GFX_TARGET,
        }),
    };
    const cpu_sku = resolveServeSkuKey(cpu_topo, true);
    try std.testing.expectEqual(arch_spec.ArchId.gfx1030, cpu_sku.arch_id);
    try std.testing.expectEqual(@as(u32, 72), cpu_sku.cu_count);
    try std.testing.expectEqual(@as(u32, 4096), cpu_sku.l2_kb);
    try std.testing.expectEqual(@as(u32, 131072), cpu_sku.l3_kb);

    // Off mode logs only autotune=off
    var at_off = live_autotune.LiveAutotuner.init(allocator, io, .{
        .mode = .off,
        .sku = cpu_sku,
    });
    defer at_off.deinit();
    var buf_off: [128]u8 = undefined;
    var w_off = std.Io.Writer.fixed(&buf_off);
    try writeAutotuneBannerInfo(&at_off, &w_off);
    try std.testing.expectEqualStrings(" autotune=off", w_off.buffered());

    // Bandit/calibrate logs autotune=<mode> l2_kb=... l3_kb=... power_cap_w=...
    var at_ban = live_autotune.LiveAutotuner.init(allocator, io, .{
        .mode = .bandit,
        .sku = .{ .arch_id = .gfx1100, .cu_count = 70, .l2_kb = 6144, .l3_kb = 98304, .power_cap_w = 180 },
        .cache_dir = "/tmp/hix2_banner_ut_unused",
    });
    defer at_ban.deinit();
    var buf_ban: [160]u8 = undefined;
    var w_ban = std.Io.Writer.fixed(&buf_ban);
    try writeAutotuneBannerInfo(&at_ban, &w_ban);
    try std.testing.expectEqualStrings(" autotune=bandit l2_kb=6144 l3_kb=98304 power_cap_w=180", w_ban.buffered());
}

test {
    std.testing.refAllDecls(chunk_policy);
    std.testing.refAllDecls(continuous_batch);
    std.testing.refAllDecls(lfm3_engine);
    std.testing.refAllDecls(qwen4_runner.Qwen4Engine);
    std.testing.refAllDecls(@import("../model/qwen4/mtp.zig"));
    std.testing.refAllDecls(live_autotune);
}
