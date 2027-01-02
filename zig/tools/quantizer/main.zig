// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
const std = @import("std");
const q = @import("hi2_v62");
const kir_plan = @import("kir_plan");
const sfp = @import("safetensors_portable");
const sw = @import("safetensors_write");
const shards = @import("safetensors_shards");
const mx_decode = @import("mx_source_decode");
const v6 = @import("hi2_v6");
const profiles = @import("hi2_v6_profiles");
const vocab_head = @import("vocab_head");
const hq = @import("hi2_hessian");
const verify = @import("verify");
const dequant = @import("dequant");
const eval_v7 = @import("eval_v7");
const fitq2_convert = @import("fitq2_convert");
const glimmer_eval = @import("glimmer_eval");
const qwen35_eval = @import("qwen35_eval");
const qwen4_eval = @import("qwen4_eval");
const port = @import("port_mod");
const service = port.service;
const port_pipeline = port.pipeline;
const engram_source = port_pipeline.engram_source;
const engram_quant = port_pipeline.engram_quant;
const extra_codecs = port.codecs_extra;
const hi4 = port.hi4;
const hi4_calib = port.hi4_calib;
const hi4_act_qad = port.hi4_act_qad;
const lfm3_feed = @import("lfm3_activation_feed");
const expert_plan = @import("expert_plan.zig");
const hi4_export = @import("hi4_export.zig");
const build_options = @import("build_options");
const kfd_encoder = if (build_options.kfd_available) @import("kfd_encoder") else struct {
    const StubBatchRuntime = struct {
        codec_id: u8 = 2,
        fn init(_: std.mem.Allocator, _: std.Io, _: []const u8) !@This() {
            unreachable;
        }

        fn deinit(_: *@This()) void {}

        fn encoder(_: *@This()) q.BatchEncoder {
            unreachable;
        }

        fn prewarmBuffers(_: *@This(), _: usize, _: usize, _: usize, _: usize) !void {
            unreachable;
        }
    };
    pub const KfdBatchRuntime = StubBatchRuntime;

    pub const KfdMultiRuntime = struct {
        workers: []StubBatchRuntime = &.{},

        pub fn init(_: std.mem.Allocator, _: std.Io, _: []const u8, _: []const u32) !@This() {
            unreachable;
        }

        pub fn deinit(_: *@This()) void {}

        pub fn prewarmAll(_: *@This(), _: usize, _: usize, _: usize, _: usize) !void {
            unreachable;
        }

        pub fn encodeBatchParallel(_: *@This(), _: u8, _: []const f32, _: []i8, _: []u32) !void {
            unreachable;
        }
    };

    pub fn preprocessRowsCb(
        _: ?*anyopaque,
        _: []const f32,
        _: usize,
        _: usize,
        _: f32,
        _: u32,
        _: []f32,
        _: []f32,
        _: ?[]f16,
    ) anyerror!void {
        unreachable;
    }
};
const KfdBatchRuntime = kfd_encoder.KfdBatchRuntime;
const KfdMultiRuntime = kfd_encoder.KfdMultiRuntime;
test {
    _ = hq;
}

extern fn kir_metal_encode_batch_codec(
    msl_path: [*:0]const u8,
    src: [*]const f32,
    n_tiles: u32,
    cid: u32,
    q: [*]i8,
    words: [*]u32,
    err: [*]u8,
    err_cap: usize,
) c_int;

extern fn kir_metal_preprocess_rows(
    msl_path: [*:0]const u8,
    src: [*]const f32,
    rows: u32,
    cols: u32,
    sigma_c: f32,
    blk_k: u32,
    targets: [*]f32,
    row_scale: [*]f32,
    blk_scale: [*]f16,
    err: [*]u8,
    err_cap: usize,
) c_int;

extern fn kir_metal_preprocess_rows_mapped(
    msl_path: [*:0]const u8,
    src: [*]const f32,
    src_rows: u32,
    row_map: [*]const u32,
    rows: u32,
    cols: u32,
    sigma_c: f32,
    blk_k: u32,
    targets: [*]f32,
    row_scale: [*]f32,
    blk_scale: [*]f16,
    err: [*]u8,
    err_cap: usize,
) c_int;

extern fn kir_metal_session_begin(err: [*]u8, err_cap: usize) c_int;
extern fn kir_metal_session_end(err: [*]u8, err_cap: usize) c_int;
extern fn kir_metal_session_abort() void;
extern fn kir_metal_wait_count() u64;
extern fn kir_metal_wait_count_reset() void;
extern fn kir_metal_set_beam_mode(beam_cands: u32, exact_legacy: bool) void;

const KIR_HESSIAN_ACCUM_PATH_NAX: c_int = 2;

extern fn kir_metal_hessian_accum_nax_status(
    msl_path: [*:0]const u8,
    available: *c_int,
    detail: [*]u8,
    detail_cap: usize,
) c_int;

extern fn kir_metal_hessian_accum_with_path(
    msl_path: [*:0]const u8,
    x: [*]const f32,
    h: [*]f32,
    m: u32,
    k: u32,
    flags: u32,
    path: c_int,
    used_path: *c_int,
    err: [*]u8,
    err_cap: usize,
) c_int;

const MetalBatchState = struct {
    msl_path: [:0]const u8,
    preprocess_msl_path: ?[:0]const u8 = null,
};

const MetalCodecCfg = struct {
    ks: u32,
    nw: u32,
};

fn metalCodecCfg(cid: u8) ?MetalCodecCfg {
    if (!q.batchSupportsCodec(cid)) return null;
    const spec = v6.codeSpec(cid) catch return null;
    return .{ .ks = spec.ks_c, .nw = spec.n_words };
}

fn metalTableSupports(cid: u8) bool {
    return metalCodecCfg(cid) != null;
}

fn kfdKernelSupports(cid: u8) bool {
    return q.batchSupportsCodec(cid);
}

const MetalBatchRuntime = struct {
    state: MetalBatchState,
    path: [:0]u8,
    preprocess_path: ?[:0]u8 = null,

    fn deinit(self: *MetalBatchRuntime, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        if (self.preprocess_path) |p| allocator.free(p);
        self.* = undefined;
    }

    fn encoder(self: *MetalBatchRuntime) q.BatchEncoder {
        return .{
            .ctx = @ptrCast(&self.state),
            .encode_fn = metalEncodeBatch,
            .preprocess_fn = if (self.preprocess_path != null) metalPreprocessRows else null,
            .preprocess_mapped_fn = if (self.preprocess_path != null) metalPreprocessRowsMapped else null,
        };
    }
};

fn metalEncodeBatch(
    ctx: ?*anyopaque,
    cid: u8,
    targets: []const f32,
    q_tiles: []i8,
    words: []u32,
) anyerror!void {
    if (comptime build_options.metal_available) {
        const state: *const MetalBatchState = @ptrCast(@alignCast(ctx orelse return error.MissingMetalContext));
        const cfg: MetalCodecCfg = metalCodecCfg(cid) orelse return error.UnsupportedMetalCodec;
        if (targets.len == 0 or targets.len % 256 != 0) return error.InvalidMetalBatchShape;
        const n_tiles = targets.len / 256;
        if (n_tiles == 0 or n_tiles > std.math.maxInt(u32)) return error.InvalidMetalBatchShape;
        if (q_tiles.len != targets.len) return error.InvalidMetalBatchShape;
        if (words.len != n_tiles * @as(usize, cfg.nw)) return error.InvalidMetalBatchShape;

        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_encode_batch_codec(
            state.msl_path.ptr,
            targets.ptr,
            @intCast(n_tiles),
            cid,
            q_tiles.ptr,
            words.ptr,
            err_buf[0..].ptr,
            err_buf.len,
        );
        if (rc != 0) {
            const msg = std.mem.sliceTo(&err_buf, 0);
            std.debug.print("metal batch error {d}: {s}\n", .{
                rc,
                if (msg.len != 0) msg else "unknown Metal error",
            });
            return error.MetalBatchEncodeFailed;
        }
        return;
    }
    return error.MetalUnavailable;
}

fn metalPreprocessRows(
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
    if (comptime build_options.metal_available) {
        const state: *const MetalBatchState = @ptrCast(@alignCast(ctx orelse return error.MissingMetalContext));
        const pre_path = state.preprocess_msl_path orelse return error.MetalPreprocessUnavailable;
        if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
            return error.InvalidMetalPreprocessShape;
        if (rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32))
            return error.InvalidMetalPreprocessShape;
        const n_elems = std.math.mul(usize, rows, cols) catch
            return error.InvalidMetalPreprocessShape;
        if (data.len != n_elems or targets.len != n_elems or row_scale.len != rows)
            return error.InvalidMetalPreprocessShape;
        var dummy_blk = [_]f16{0};
        var blk_ptr: [*]f16 = dummy_blk[0..].ptr;
        if (blk_k != 0) {
            if (blk_k % 128 != 0 or cols % blk_k != 0)
                return error.InvalidMetalPreprocessShape;
            const bs = blk_scale orelse return error.InvalidMetalPreprocessShape;
            const n_blk = cols / blk_k;
            const n_blk_elems = std.math.mul(usize, rows, n_blk) catch
                return error.InvalidMetalPreprocessShape;
            if (bs.len != n_blk_elems) return error.InvalidMetalPreprocessShape;
            blk_ptr = bs.ptr;
        }

        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_preprocess_rows(
            pre_path.ptr,
            data.ptr,
            @intCast(rows),
            @intCast(cols),
            sigma_c,
            blk_k,
            targets.ptr,
            row_scale.ptr,
            blk_ptr,
            err_buf[0..].ptr,
            err_buf.len,
        );
        if (rc != 0) {
            const msg = std.mem.sliceTo(&err_buf, 0);
            std.debug.print("metal preprocess error {d}: {s}\n", .{
                rc,
                if (msg.len != 0) msg else "unknown Metal error",
            });
            return error.MetalBatchPreprocessFailed;
        }
        return;
    }
    return error.MetalUnavailable;
}

fn metalPreprocessRowsMapped(
    ctx: ?*anyopaque,
    data: []const f32,
    src_rows: usize,
    row_map: []const u32,
    rows: usize,
    cols: usize,
    sigma_c: f32,
    blk_k: u32,
    targets: []f32,
    row_scale: []f32,
    blk_scale: ?[]f16,
) anyerror!void {
    if (comptime build_options.metal_available) {
        const state: *const MetalBatchState = @ptrCast(@alignCast(ctx orelse return error.MissingMetalContext));
        const pre_path = state.preprocess_msl_path orelse return error.MetalPreprocessUnavailable;
        if (src_rows == 0 or rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
            return error.InvalidMetalPreprocessShape;
        if (src_rows > std.math.maxInt(u32) or rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32))
            return error.InvalidMetalPreprocessShape;
        if (row_map.len != rows) return error.InvalidMetalPreprocessShape;
        for (row_map) |r| if (r >= src_rows) return error.InvalidMetalPreprocessShape;
        const src_elems = std.math.mul(usize, src_rows, cols) catch
            return error.InvalidMetalPreprocessShape;
        const n_elems = std.math.mul(usize, rows, cols) catch
            return error.InvalidMetalPreprocessShape;
        if (data.len != src_elems or targets.len != n_elems or row_scale.len != rows)
            return error.InvalidMetalPreprocessShape;
        var dummy_blk = [_]f16{0};
        var blk_ptr: [*]f16 = dummy_blk[0..].ptr;
        if (blk_k != 0) {
            if (blk_k % 128 != 0 or cols % blk_k != 0)
                return error.InvalidMetalPreprocessShape;
            const bs = blk_scale orelse return error.InvalidMetalPreprocessShape;
            const n_blk = cols / blk_k;
            const n_blk_elems = std.math.mul(usize, rows, n_blk) catch
                return error.InvalidMetalPreprocessShape;
            if (bs.len != n_blk_elems) return error.InvalidMetalPreprocessShape;
            blk_ptr = bs.ptr;
        }

        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_preprocess_rows_mapped(
            pre_path.ptr,
            data.ptr,
            @intCast(src_rows),
            row_map.ptr,
            @intCast(rows),
            @intCast(cols),
            sigma_c,
            blk_k,
            targets.ptr,
            row_scale.ptr,
            blk_ptr,
            err_buf[0..].ptr,
            err_buf.len,
        );
        if (rc != 0) {
            const msg = std.mem.sliceTo(&err_buf, 0);
            std.debug.print("metal mapped preprocess error {d}: {s}\n", .{
                rc,
                if (msg.len != 0) msg else "unknown Metal error",
            });
            return error.MetalBatchPreprocessFailed;
        }
        return;
    }
    return error.MetalUnavailable;
}

fn metalSessionBegin() anyerror!void {
    if (comptime build_options.metal_available) {
        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_session_begin(err_buf[0..].ptr, err_buf.len);
        if (rc != 0) {
            const msg = std.mem.sliceTo(&err_buf, 0);
            std.debug.print("metal session begin error {d}: {s}\n", .{
                rc,
                if (msg.len != 0) msg else "unknown Metal error",
            });
            return error.MetalSessionBeginFailed;
        }
        return;
    }
    return error.MetalUnavailable;
}

fn metalSessionEnd() anyerror!void {
    if (comptime build_options.metal_available) {
        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_session_end(err_buf[0..].ptr, err_buf.len);
        if (rc != 0) {
            const msg = std.mem.sliceTo(&err_buf, 0);
            std.debug.print("metal session end error {d}: {s}\n", .{
                rc,
                if (msg.len != 0) msg else "unknown Metal error",
            });
            return error.MetalSessionEndFailed;
        }
        return;
    }
    return error.MetalUnavailable;
}

fn metalSessionAbort() void {
    if (comptime build_options.metal_available) {
        kir_metal_session_abort();
    }
}

fn metalRequested() bool {
    if (comptime build_options.metal_available) {
        if (std.c.getenv("HI2_METAL")) |raw| {
            const value = std.mem.span(raw);
            if (std.mem.eql(u8, value, "1")) return true;
            if (value.len == 0) return build_options.metal_default;
            return false;
        }
        return build_options.metal_default;
    }
    return false;
}

fn metalPathExists(io: std.Io, path: []const u8) bool {
    const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    file.close(io);
    return true;
}

fn existingMetalPathZ(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !?[:0]u8 {
    if (!metalPathExists(io, path)) return null;
    return try allocator.dupeSentinel(u8, path, 0);
}

fn resolveMetalShaderPath(
    allocator: std.mem.Allocator,
    io: std.Io,
    msl_file: []const u8,
) ![:0]u8 {
    return eval_v7.resolveMetalShaderPath(allocator, io, msl_file) orelse error.MetalMslPathNotFound;
}

fn resolveMetalMslPath(allocator: std.mem.Allocator, io: std.Io, cid: u8) ![:0]u8 {
    if (comptime build_options.metal_available) {
        if (!metalTableSupports(cid)) return error.UnsupportedMetalCodec;
        const desc = kir_plan.viterbi_codecs.find(cid) orelse
            return error.UnsupportedMetalCodec;
        const msl_file = desc.metal_msl_file;
        if (std.c.getenv("HI2_METAL_MSL")) |raw| {
            const path = std.mem.span(raw);
            if (path.len != 0) {
                const base = std.fs.path.basename(path);
                const known = [_][]const u8{
                    "viterbi_u24_f1_k2p75.metal",
                    "viterbi_u24_k2p5.metal",
                    "viterbi_u24_generic.metal",
                };
                var known_match = false;
                for (known) |name| {
                    if (std.mem.eql(u8, base, name)) {
                        known_match = true;
                        break;
                    }
                }
                if (!known_match or std.mem.eql(u8, base, msl_file)) {
                    return allocator.dupeSentinel(u8, path, 0);
                }
            }
        }
        return resolveMetalShaderPath(allocator, io, msl_file);
    }
    return error.MetalMslPathNotFound;
}

fn resolveMetalPreprocessMslPath(allocator: std.mem.Allocator, io: std.Io) ![:0]u8 {
    if (comptime build_options.metal_available) {
        if (std.c.getenv("HI2_METAL_PREPROCESS_MSL")) |raw| {
            const path = std.mem.span(raw);
            if (path.len != 0) return allocator.dupeSentinel(u8, path, 0);
        }
        if (std.c.getenv("HI2_METAL_MSL")) |raw| {
            const path = std.mem.span(raw);
            if (path.len != 0 and
                std.mem.indexOf(u8, std.fs.path.basename(path), "preprocess") != null)
            {
                return allocator.dupeSentinel(u8, path, 0);
            }
            if (path.len != 0) {
                if (std.fs.path.dirname(path)) |dir| {
                    const sibling = try std.fmt.allocPrint(
                        allocator,
                        "{s}/preprocess_rows.metal",
                        .{dir},
                    );
                    defer allocator.free(sibling);
                    if (try existingMetalPathZ(allocator, io, sibling)) |found| return found;
                }
            }
        }
        return resolveMetalShaderPath(allocator, io, "preprocess_rows.metal");
    }
    return error.MetalMslPathNotFound;
}

fn resolveHessianMslPath(allocator: std.mem.Allocator, io: std.Io) ![:0]u8 {
    if (comptime build_options.metal_available) {
        const env_names = [_][*:0]const u8{
            "HI2_METAL_HESSIAN_MSL",
            "HI2_HESSIAN_MSL",
            "KIR_HESSIAN_ACCUM_MSL",
        };
        for (env_names) |name| {
            if (std.c.getenv(name)) |raw| {
                const path = std.mem.span(raw);
                if (path.len != 0) return allocator.dupeSentinel(u8, path, 0);
            }
        }
        if (std.c.getenv("HI2_METAL_MSL")) |raw| {
            const path = std.mem.span(raw);
            if (path.len != 0 and
                std.mem.indexOf(u8, std.fs.path.basename(path), "hessian") != null)
            {
                return allocator.dupeSentinel(u8, path, 0);
            }
        }
        return resolveMetalShaderPath(allocator, io, "hessian_accum.metal");
    }
    return error.MetalMslPathNotFound;
}

fn maybeMetalBatch(
    allocator: std.mem.Allocator,
    io: std.Io,
    cid: u8,
) !?MetalBatchRuntime {
    if (comptime !build_options.metal_available) return null;
    if (!metalRequested()) return null;
    if (!metalTableSupports(cid)) return null;
    const path = try resolveMetalMslPath(allocator, io, cid);
    errdefer allocator.free(path);
    const pre_path = resolveMetalPreprocessMslPath(allocator, io) catch |err| switch (err) {
        error.MetalMslPathNotFound => null,
        else => return err,
    };
    return .{
        .state = .{
            .msl_path = path,
            .preprocess_msl_path = if (pre_path) |p| p else null,
        },
        .path = path,
        .preprocess_path = pre_path,
    };
}

fn parseGpuCsv(allocator: std.mem.Allocator, csv: []const u8) ![]u32 {
    const trimmed_all = std.mem.trim(u8, csv, " \t\r\n");
    if (trimmed_all.len == 0) return error.InvalidGpuList;
    var list = std.ArrayList(u32).empty;
    errdefer list.deinit(allocator);
    var it = std.mem.splitScalar(u8, trimmed_all, ',');
    while (it.next()) |tok_raw| {
        const tok = std.mem.trim(u8, tok_raw, " \t\r\n");
        if (tok.len == 0) return error.InvalidGpuList;
        const idx = std.fmt.parseInt(u32, tok, 10) catch return error.InvalidGpuList;
        for (list.items) |prev| {
            if (prev == idx) return error.DuplicateGpuIndex;
        }
        if (list.items.len >= 8) return error.TooManyGpus;
        try list.append(allocator, idx);
    }
    if (list.items.len == 0) return error.InvalidGpuList;
    return list.toOwnedSlice(allocator);
}

fn resolveKfdGpus(allocator: std.mem.Allocator, cli_gpus: ?[]const u8) ![]u32 {
    if (cli_gpus) |csv| {
        return parseGpuCsv(allocator, csv);
    }
    if (std.c.getenv("HI2_KFD_GPUS")) |raw| {
        const env_csv = std.mem.span(raw);
        if (env_csv.len != 0) {
            return parseGpuCsv(allocator, env_csv);
        }
    }
    return parseGpuCsv(allocator, "0");
}

fn maybeKfdBatch(
    allocator: std.mem.Allocator,
    io: std.Io,
    cid: u8,
    hsaco_dir: ?[]const u8,
) !?KfdBatchRuntime {
    if (!kfdKernelSupports(cid)) return null;
    if (comptime build_options.kfd_available) {
        const dir = hsaco_dir orelse return null;
        return try KfdBatchRuntime.init(allocator, io, dir);
    }
    if (hsaco_dir != null) {
        std.debug.print("quantizer error: --kfd-hsaco requires a Linux build\n", .{});
        return error.KfdHsacoRequiresLinuxBuild;
    }
    return null;
}

const KfdEncoderCtx = struct {
    runtime: *KfdBatchRuntime,
    cid: u8,
    base: q.BatchEncoder,
};

fn kfdEncodeWithCodec(
    ctx: ?*anyopaque,
    cid: u8,
    targets: []const f32,
    q_tiles: []i8,
    words: []u32,
) anyerror!void {
    const self: *KfdEncoderCtx = @ptrCast(@alignCast(ctx orelse return error.MissingKfdContext));
    self.runtime.codec_id = cid;
    return self.base.encode_fn(self.base.ctx, cid, targets, q_tiles, words);
}

fn kfdPreprocessWithCodec(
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
    const self: *KfdEncoderCtx = @ptrCast(@alignCast(ctx orelse return error.MissingKfdContext));
    self.runtime.codec_id = self.cid;
    return kfd_encoder.preprocessRowsCb(
        @ptrCast(self.runtime),
        data,
        rows,
        cols,
        sigma_c,
        blk_k,
        targets,
        row_scale,
        blk_scale,
    );
}

/// Owns the low/high batch runtimes for one target plan and exposes a
/// `q.CodecContext` pointing at stable encoder callbacks.
const QuantBatchSet = struct {
    metal_low: ?MetalBatchRuntime = null,
    metal_high: ?MetalBatchRuntime = null,
    metal_any: ?MetalBatchRuntime = null,
    kfd_pool: ?KfdMultiRuntime = null,
    kfd_low_ctx: ?KfdEncoderCtx = null,
    kfd_high_ctx: ?KfdEncoderCtx = null,
    kfd_any_ctx: ?KfdEncoderCtx = null,
    low: ?q.BatchEncoder = null,
    high: ?q.BatchEncoder = null,
    any: ?q.BatchEncoder = null,

    fn init(
        self: *QuantBatchSet,
        allocator: std.mem.Allocator,
        io: std.Io,
        low_id: u8,
        high_id: u8,
        kfd_hsaco: ?[]const u8,
        kfd_gpus_csv: ?[]const u8,
    ) !void {
        if (try maybeMetalBatch(allocator, io, low_id)) |rt| {
            self.metal_low = rt;
        }
        if (high_id != low_id) {
            if (try maybeMetalBatch(allocator, io, high_id)) |rt| {
                self.metal_high = rt;
            }
        }
        // Generic MSL covers 14/15/19/...; create it for per-tensor map codecs
        // that are not the global low/high pair.
        if (try maybeMetalBatch(allocator, io, 14)) |rt| {
            self.metal_any = rt;
        }
        if (self.metal_low) |*rt| self.low = rt.encoder();
        if (self.metal_any) |*rt| self.any = rt.encoder();
        if (high_id == low_id) {
            self.high = self.low;
        } else if (self.metal_high) |*rt| {
            self.high = rt.encoder();
        }

        if (kfd_hsaco) |dir| {
            if (comptime !build_options.kfd_available) {
                std.debug.print("quantizer error: --kfd-hsaco requires a Linux build\n", .{});
                return error.KfdHsacoRequiresLinuxBuild;
            }
            const gpu_indices = try resolveKfdGpus(allocator, kfd_gpus_csv);
            defer allocator.free(gpu_indices);

            self.kfd_pool = try KfdMultiRuntime.init(allocator, io, dir, gpu_indices);
            const runtime = &self.kfd_pool.?.workers[0];
            const base = runtime.encoder();
            const need_low = kfdKernelSupports(low_id);
            const need_high = kfdKernelSupports(high_id);
            if (need_low) {
                self.kfd_low_ctx = .{ .runtime = runtime, .cid = low_id, .base = base };
                self.low = .{
                    .ctx = @ptrCast(&self.kfd_low_ctx.?),
                    .encode_fn = kfdEncodeWithCodec,
                    .preprocess_fn = kfdPreprocessWithCodec,
                };
            }
            if (need_high) {
                if (high_id == low_id) {
                    self.high = self.low;
                } else {
                    self.kfd_high_ctx = .{ .runtime = runtime, .cid = high_id, .base = base };
                    self.high = .{
                        .ctx = @ptrCast(&self.kfd_high_ctx.?),
                        .encode_fn = kfdEncodeWithCodec,
                        .preprocess_fn = kfdPreprocessWithCodec,
                    };
                }
            }
            self.kfd_any_ctx = .{
                .runtime = runtime,
                .cid = if (need_low) low_id else if (need_high) high_id else 23,
                .base = base,
            };
            self.any = .{
                .ctx = @ptrCast(&self.kfd_any_ctx.?),
                .encode_fn = kfdEncodeWithCodec,
                .preprocess_fn = kfdPreprocessWithCodec,
            };
        }
    }

    fn prewarmKfd(
        self: *QuantBatchSet,
        max_tiles: usize,
        max_rows: usize,
        max_nw: usize,
        max_blk_elems: usize,
    ) !void {
        if (self.kfd_pool) |*pool| {
            try pool.prewarmAll(max_tiles, max_rows, max_nw, max_blk_elems);
        }
    }

    fn deinit(self: *QuantBatchSet, allocator: std.mem.Allocator) void {
        if (self.metal_any) |*rt| rt.deinit(allocator);
        if (self.metal_high) |*rt| rt.deinit(allocator);
        if (self.metal_low) |*rt| rt.deinit(allocator);
        if (self.kfd_pool) |*pool| pool.deinit();
        self.* = undefined;
    }

    fn codecContext(self: *const QuantBatchSet, low_id: u8, high_id: u8) q.CodecContext {
        var ctx = q.CodecContext{
            .low_cid = low_id,
            .high_cid = high_id,
            .low_batch = self.low,
            .high_batch = self.high,
            .any_batch = self.any,
        };
        if (comptime build_options.metal_available) {
            // The generic Metal kernel covers every ladder codec. A mixed
            // plan may therefore use any planned pair, not only low/high.
            const metal_ready = (self.metal_low != null and self.low != null) or
                (self.metal_any != null and self.any != null);
            if (metal_ready) {
                ctx.session_begin_fn = metalSessionBegin;
                ctx.session_end_fn = metalSessionEnd;
                ctx.session_abort_fn = metalSessionAbort;
            }
        }
        return ctx;
    }
};

const BlkKSpec = struct {
    is_auto: bool = false,
    value: u32 = 0,
};

const QuantFormat = enum {
    v6_2,
    hi4,
};

fn parseHi4VersionToken(s: []const u8) ![]const u8 {
    if (std.ascii.eqlIgnoreCase(s, "hi4")) return hi4.HI4_VERSION;
    if (std.ascii.eqlIgnoreCase(s, "hi4-v2") or std.ascii.eqlIgnoreCase(s, "v2")) return hi4.HI4_VERSION;
    return error.UnsupportedHi4Version;
}

fn parseHi4GroupSizeToken(s: []const u8) !usize {
    const v = std.fmt.parseInt(usize, s, 10) catch return error.InvalidHi4Group;
    if (!hi4.groupSupportedV2(v)) return error.InvalidHi4Group;
    return v;
}

fn parseHi4HadBlockToken(s: []const u8) !usize {
    const v = std.fmt.parseInt(usize, s, 10) catch return error.InvalidHi4HadBlock;
    if (!hi4.hadBlockSupported(v)) return error.InvalidHi4HadBlock;
    return v;
}

fn parseHi4KOutToken(s: []const u8) !u16 {
    const v = std.fmt.parseInt(u16, s, 10) catch return error.InvalidHi4KOut;
    if (!hi4_export.isValidKOut(v)) return error.InvalidHi4KOut;
    return v;
}

fn parseHi4CdPassesToken(s: []const u8) !u8 {
    const v = std.fmt.parseInt(u8, s, 10) catch return error.InvalidHi4CdPasses;
    if (v > hi4.HI4_V2_MAX_CD_PASSES) return error.InvalidHi4CdPasses;
    return v;
}

fn parseHi4DampToken(s: []const u8) !f64 {
    const v = std.fmt.parseFloat(f64, s) catch return error.InvalidHi4Damp;
    if (!std.math.isFinite(v) or !(v > 0.0)) return error.InvalidHi4Damp;
    return v;
}

fn parseHi4QadStepsToken(s: []const u8) !usize {
    return std.fmt.parseInt(usize, s, 10) catch return error.InvalidValueForQadStepsOption;
}

fn parseQuantFormatToken(s: []const u8) !QuantFormat {
    if (std.ascii.eqlIgnoreCase(s, "hi4")) return .hi4;
    if (std.mem.eql(u8, s, "v6.2") or
        std.mem.eql(u8, s, "v6_2") or
        std.mem.eql(u8, s, "v62") or
        std.mem.eql(u8, s, "6.2") or
        std.mem.eql(u8, s, "hi2") or
        std.mem.eql(u8, s, "hi2v6"))
    {
        return .v6_2;
    }
    return error.InvalidValueForFormatOption;
}

const QuantCli = struct {
    positional: std.ArrayList([]const u8) = .empty,
    allow_nonproduction: bool = false,
    qad_set: bool = false,
    qad: bool = true,
    blk_set: bool = false,
    blk_auto: bool = false,
    blk_k: u32 = 0,
    hessian_set: bool = false,
    hessian: ?[]const u8 = null,
    hessian_accumulate: bool = false,
    calib: ?[]const u8 = null,
    target_bpw_set: bool = false,
    target_bpw: f64 = 2.5,
    target_bpw_text: []const u8 = "2.5",
    bpw_map_file: ?[]const u8 = null,
    shard_bytes: ?usize = null,
    kfd_hsaco: ?[]const u8 = null,
    gpus: ?[]const u8 = null,
    codec: ?[]const u8 = null,
    format: QuantFormat = .v6_2,
    text_only: bool = false,
    exclude_tensors: ?[]const u8 = null,
    eight_bit_roles: bool = false,
    beam_set: bool = false,
    metal_beam: u32 = 512,
    exact_beam_set: bool = false,
    exact_beam: bool = false,
    plain8_amax_scale: bool = false,
    mistral5_profile: ?port.mistral5_config.PlanProfile = null,
    embed_row_i8_set: bool = false,
    embed_row_i8: bool = false,
    vocab_head_set: bool = false,
    vocab_head: bool = false,
    vocab_freq_path: ?[]const u8 = null,
    quant_mtp_set: bool = false,
    quant_mtp: bool = false,
    hi4_version_set: bool = false,
    hi4_midrise16_set: bool = false,
    hi4_midrise16: bool = true,
    hi4_group_size_set: bool = false,
    hi4_group_size: usize = hi4.HI4_GROUP,
    hi4_had_block_set: bool = false,
    hi4_had_block: usize = hi4.HI4_ROT,
    hi4_k_out: ?u16 = null,
    hi4_use_asym_zp: bool = false,
    hi4_signrot_set: bool = false,
    hi4_signrot: bool = true,
    hi4_qronos_set: bool = false,
    hi4_qronos: bool = true,
    hi4_cd_passes: u8 = hi4_export.HI4_V2_DEFAULT_CD_PASSES,
    hi4_damp: f64 = hi4.HI4_V1_DEFAULT_DENSE_DAMP,
    hi4_qad_steps: usize = hi4_export.HI4_V2_DEFAULT_QAD_STEPS,
    hi4_manifest_sha256: ?[]const u8 = null,

    fn deinit(self: *QuantCli, allocator: std.mem.Allocator) void {
        self.positional.deinit(allocator);
    }
};

/// Selected HI2 v6 codec plan for the model quantizer target. Exact legacy
/// tiers stay single-codec; continuous targets use the fast ladder pair.
const ModelCodecPlan = struct {
    low_id: u8,
    high_id: u8,
    low_code: []const u8,
    high_code: []const u8,
    high_frac: f64,
};

/// A per-tensor width can be fractional (0.25 grid). It expands to the two
/// neighbouring codecs; the tile strip carries the requested high fraction.
const MapCodecPlan = struct {
    low_id: u8,
    high_id: u8,
    high_frac: f64,
};

fn buildBpwPlanMap(allocator: std.mem.Allocator, raw: []const u8) !std.StringHashMap(MapCodecPlan) {
    var map = std.StringHashMap(MapCodecPlan).init(allocator);
    errdefer map.deinit();
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
        const key = std.mem.trim(u8, line[0..eq], " \t");
        const value = std.mem.trim(u8, line[eq + 1 ..], " \t");
        const bpw = std.fmt.parseFloat(f64, value) catch return error.InvalidBpwMap;
        if (!(bpw >= 1.5 and bpw <= 8.0)) return error.InvalidBpwMap;
        const plan = port_pipeline.selectV6CodePlan(bpw) catch return error.InvalidBpwMap;
        if (plan.low_id != plan.high_id) return error.UnsupportedFractionalBpw;
        const gop = try map.getOrPut(key);
        if (!gop.found_existing) {
            gop.value_ptr.* = .{
                .low_id = plan.low_id,
                .high_id = plan.high_id,
                .high_frac = 0.0,
            };
        }
    }
    return map;
}

fn bpwMapCid(map: ?[]const u8, name: []const u8) !?u8 {
    const raw = map orelse return null;
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
        const key = std.mem.trim(u8, line[0..eq], " \t");
        if (!std.mem.eql(u8, key, name)) continue;
        const value = std.mem.trim(u8, line[eq + 1 ..], " \t");
        const bpw = std.fmt.parseFloat(f64, value) catch return error.InvalidBpwMap;
        if (!(bpw >= 1.5 and bpw <= 8.0)) return error.InvalidBpwMap;
        if (profiles.codecIdForBpwExact(bpw) catch null) |cid| return cid;
        return profiles.nearestCodecForBpwX100(@intFromFloat(@round(bpw * 100.0))).code_id;
    }
    return null;
}

fn selectModelCodecPlan(target_bpw: f64) !ModelCodecPlan {
    if (profiles.codecIdForBpwExact(target_bpw)) |cid| {
        const spec = try profiles.codecById(cid);
        return .{
            .low_id = cid,
            .high_id = cid,
            .low_code = spec.name,
            .high_code = spec.name,
            .high_frac = 0.0,
        };
    } else |_| {}
    const plan = port_pipeline.selectV6CodePlan(target_bpw) catch |err| switch (err) {
        error.InvalidConfig => return error.UnsupportedTargetBpw,
    };
    return .{
        .low_id = plan.low_id,
        .high_id = plan.high_id,
        .low_code = plan.low_code,
        .high_code = plan.high_code,
        .high_frac = plan.high_frac,
    };
}

const QuantOptions = struct {
    allow_nonproduction: bool = false,
    blk_k_auto: bool = true,
    blk_k: u32 = 0,
    qad: bool = true,
    hessian: ?[]const u8 = null,
    hessian_accumulate: bool = false,
    calib: ?[]const u8 = null,
    target_bpw: f64 = 2.5,
    target_bpw_text: []const u8 = "2.5",
    bpw_map: ?[]const u8 = null,
    codec_id: u8 = 2,
    codec_plan: ?ModelCodecPlan = null,
    shard_bytes: ?usize = null,
    kfd_hsaco: ?[]const u8 = null,
    gpus: ?[]const u8 = null,
    format: QuantFormat = .v6_2,
    text_only: bool = false,
    exclude_tensors: ?[]const u8 = null,
    eight_bit_roles: bool = false,
    beam_set: bool = false,
    metal_beam: u32 = 512,
    exact_beam_set: bool = false,
    exact_beam: bool = false,
    plain8_amax_scale: bool = false,
    mistral5_profile: ?port.mistral5_config.PlanProfile = null,
    embed_row_i8: bool = false,
    vocab_head: bool = false,
    vocab_freq_path: ?[]const u8 = null,
    quant_mtp: bool = false,
    hi4_midrise16: bool = true,
    hi4_group_size: usize = hi4.HI4_GROUP,
    hi4_had_block: usize = hi4.HI4_ROT,
    hi4_k_out: ?u16 = null,
    hi4_use_asym_zp: bool = false,
    hi4_signrot: bool = true,
    hi4_qronos: bool = true,
    hi4_cd_passes: u8 = hi4_export.HI4_V2_DEFAULT_CD_PASSES,
    hi4_damp: f64 = hi4.HI4_V1_DEFAULT_DENSE_DAMP,
    hi4_qad_steps: usize = hi4_export.HI4_V2_DEFAULT_QAD_STEPS,
    hi4_manifest_sha256: ?[]const u8 = null,
};

fn parseMistral5ProfileToken(s: []const u8) !port.mistral5_config.PlanProfile {
    if (std.ascii.eqlIgnoreCase(s, "c4") or
        std.ascii.eqlIgnoreCase(s, "option_c4") or
        std.ascii.eqlIgnoreCase(s, "option-c4") or
        std.ascii.eqlIgnoreCase(s, "mistral5-c4") or
        std.ascii.eqlIgnoreCase(s, "mistral5_c4"))
    {
        return .option_c4;
    }
    if (std.ascii.eqlIgnoreCase(s, "3.90") or
        std.ascii.eqlIgnoreCase(s, "v390") or
        std.ascii.eqlIgnoreCase(s, "v390_baseline") or
        std.ascii.eqlIgnoreCase(s, "mistral5-390") or
        std.ascii.eqlIgnoreCase(s, "baseline"))
    {
        return .v390_baseline;
    }
    return error.InvalidValueForMistral5ProfileOption;
}

fn parseBeamToken(s: []const u8) !u32 {
    const v = std.fmt.parseInt(u32, s, 10) catch return error.InvalidBeamWidthOption;
    if (v != 128 and v != 256 and v != 512) return error.InvalidBeamWidthOption;
    return v;
}

fn parseQadToken(s: []const u8) !bool {
    if (std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true") or
        std.mem.eql(u8, s, "yes") or std.mem.eql(u8, s, "on")) return true;
    if (std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false") or
        std.mem.eql(u8, s, "no") or std.mem.eql(u8, s, "off")) return false;
    return error.InvalidValueForQadOption;
}

fn parseBlkKToken(s: []const u8) !BlkKSpec {
    if (std.mem.eql(u8, s, "auto")) return .{ .is_auto = true };
    const value = std.fmt.parseInt(u32, s, 10) catch
        return error.InvalidValueForBlkKOption;
    return .{ .value = value };
}

fn parseTargetBpwToken(s: []const u8) !f64 {
    const value = std.fmt.parseFloat(f64, s) catch
        return error.InvalidValueForTargetBpwOption;
    if (!std.math.isFinite(value) or value <= 0)
        return error.InvalidValueForTargetBpwOption;
    return value;
}

fn parseShardBytesToken(s: []const u8) !usize {
    const value = std.fmt.parseInt(usize, s, 10) catch
        return error.InvalidValueForShardBytesOption;
    if (value == 0) return error.InvalidValueForShardBytesOption;
    return value;
}

fn parseQuantCli(allocator: std.mem.Allocator, raw: []const []const u8) !QuantCli {
    var cli = QuantCli{ .positional = .empty };
    errdefer cli.deinit(allocator);
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const a = raw[i];
        if (std.mem.eql(u8, a, "--allow-nonproduction") or
            std.mem.eql(u8, a, "--allow_nonproduction"))
        {
            cli.allow_nonproduction = true;
        } else if (std.mem.eql(u8, a, "--hessian") or
            std.mem.eql(u8, a, "--hess") or
            std.mem.eql(u8, a, "--hessian-file"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForHessianOption;
            i += 1;
            cli.hessian_set = true;
            if (std.mem.eql(u8, raw[i], "none")) {
                cli.hessian = null;
            } else {
                cli.hessian = raw[i];
            }
        } else if (std.mem.startsWith(u8, a, "--hessian=") or
            std.mem.startsWith(u8, a, "--hess=") or
            std.mem.startsWith(u8, a, "--hessian-file="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const v = a[eq + 1 ..];
            cli.hessian_set = true;
            if (std.mem.eql(u8, v, "none")) {
                cli.hessian = null;
            } else {
                cli.hessian = v;
            }
        } else if (std.mem.eql(u8, a, "--hessian-accumulate") or
            std.mem.eql(u8, a, "--hessian_accumulate"))
        {
            cli.hessian_accumulate = true;
        } else if (std.mem.startsWith(u8, a, "--hessian-accumulate=") or
            std.mem.startsWith(u8, a, "--hessian_accumulate="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.hessian_accumulate = try parseQadToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--bpw-map") or
            std.mem.eql(u8, a, "--bpw_map") or
            std.mem.eql(u8, a, "--expert-plan"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForBpwMapOption;
            i += 1;
            cli.bpw_map_file = raw[i];
        } else if (std.mem.startsWith(u8, a, "--bpw-map=") or
            std.mem.startsWith(u8, a, "--bpw_map=") or
            std.mem.startsWith(u8, a, "--expert-plan="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.bpw_map_file = a[eq + 1 ..];
        } else if (std.mem.eql(u8, a, "--eight-bit-roles") or
            std.mem.eql(u8, a, "--eight_bit_roles"))
        {
            cli.eight_bit_roles = true;
        } else if (std.mem.startsWith(u8, a, "--eight-bit-roles=") or
            std.mem.startsWith(u8, a, "--eight_bit_roles="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.eight_bit_roles = try parseQadToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--calib") or
            std.mem.eql(u8, a, "--calibration"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForCalibrationOption;
            i += 1;
            if (std.mem.eql(u8, raw[i], "none")) {
                cli.calib = null;
            } else {
                cli.calib = raw[i];
            }
        } else if (std.mem.startsWith(u8, a, "--calib=") or
            std.mem.startsWith(u8, a, "--calibration="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const v = a[eq + 1 ..];
            cli.calib = if (std.mem.eql(u8, v, "none")) null else v;
        } else if (std.mem.eql(u8, a, "--blk-k") or
            std.mem.eql(u8, a, "--blk_k") or
            std.mem.eql(u8, a, "--blk"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForBlkKOption;
            i += 1;
            const spec = try parseBlkKToken(raw[i]);
            cli.blk_set = true;
            cli.blk_auto = spec.is_auto;
            cli.blk_k = spec.value;
        } else if (std.mem.startsWith(u8, a, "--blk-k=") or
            std.mem.startsWith(u8, a, "--blk_k=") or
            std.mem.startsWith(u8, a, "--blk="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const spec = try parseBlkKToken(a[eq + 1 ..]);
            cli.blk_set = true;
            cli.blk_auto = spec.is_auto;
            cli.blk_k = spec.value;
        } else if (std.mem.eql(u8, a, "--qad")) {
            if (i + 1 >= raw.len) return error.MissingValueForQadOption;
            i += 1;
            cli.qad_set = true;
            cli.qad = try parseQadToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--qad=")) {
            cli.qad_set = true;
            cli.qad = try parseQadToken(a["--qad=".len..]);
        } else if (std.mem.eql(u8, a, "--target-bpw") or
            std.mem.eql(u8, a, "--target_bpw") or
            std.mem.eql(u8, a, "--bpw"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForTargetBpwOption;
            i += 1;
            cli.target_bpw = try parseTargetBpwToken(raw[i]);
            cli.target_bpw_set = true;
            cli.target_bpw_text = raw[i];
        } else if (std.mem.startsWith(u8, a, "--target-bpw=") or
            std.mem.startsWith(u8, a, "--target_bpw=") or
            std.mem.startsWith(u8, a, "--bpw="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const v = a[eq + 1 ..];
            cli.target_bpw = try parseTargetBpwToken(v);
            cli.target_bpw_set = true;
            cli.target_bpw_text = v;
        } else if (std.mem.eql(u8, a, "--shard-bytes") or
            std.mem.eql(u8, a, "--shard_bytes"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForShardBytesOption;
            i += 1;
            cli.shard_bytes = try parseShardBytesToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--shard-bytes=") or
            std.mem.startsWith(u8, a, "--shard_bytes="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.shard_bytes = try parseShardBytesToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--kfd-hsaco") or
            std.mem.eql(u8, a, "--kfd_hsaco"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForKfdHsacoOption;
            i += 1;
            if (raw[i].len == 0) return error.InvalidValueForKfdHsacoOption;
            cli.kfd_hsaco = raw[i];
        } else if (std.mem.startsWith(u8, a, "--kfd-hsaco=") or
            std.mem.startsWith(u8, a, "--kfd_hsaco="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const v = a[eq + 1 ..];
            if (v.len == 0) return error.InvalidValueForKfdHsacoOption;
            cli.kfd_hsaco = v;
        } else if (std.mem.eql(u8, a, "--gpus")) {
            if (i + 1 >= raw.len) return error.MissingValueForGpusOption;
            i += 1;
            if (raw[i].len == 0) return error.InvalidValueForGpusOption;
            cli.gpus = raw[i];
        } else if (std.mem.startsWith(u8, a, "--gpus=")) {
            const v = a["--gpus=".len..];
            if (v.len == 0) return error.InvalidValueForGpusOption;
            cli.gpus = v;
        } else if (std.mem.eql(u8, a, "--codec")) {
            if (i + 1 >= raw.len) return error.MissingValueForCodecOption;
            i += 1;
            cli.codec = raw[i];
        } else if (std.mem.startsWith(u8, a, "--codec=")) {
            cli.codec = a["--codec=".len..];
        } else if (std.mem.eql(u8, a, "--format")) {
            if (i + 1 >= raw.len) return error.MissingValueForFormatOption;
            i += 1;
            cli.format = try parseQuantFormatToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--format=")) {
            cli.format = try parseQuantFormatToken(a["--format=".len..]);
        } else if (std.mem.eql(u8, a, "--text-only") or
            std.mem.eql(u8, a, "--text_only"))
        {
            cli.text_only = true;
        } else if (std.mem.startsWith(u8, a, "--text-only=") or
            std.mem.startsWith(u8, a, "--text_only="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.text_only = parseQadToken(a[eq + 1 ..]) catch return error.InvalidValueForTextOnlyOption;
        } else if (std.mem.eql(u8, a, "--exclude-tensors") or
            std.mem.eql(u8, a, "--exclude_tensors"))
        {
            if (cli.exclude_tensors != null) return error.DuplicateExcludeTensorsOption;
            if (i + 1 >= raw.len) return error.MissingValueForExcludeTensorsOption;
            i += 1;
            if (raw[i].len == 0) return error.InvalidValueForExcludeTensorsOption;
            cli.exclude_tensors = raw[i];
        } else if (std.mem.startsWith(u8, a, "--exclude-tensors=") or
            std.mem.startsWith(u8, a, "--exclude_tensors="))
        {
            if (cli.exclude_tensors != null) return error.DuplicateExcludeTensorsOption;
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const v = a[eq + 1 ..];
            if (v.len == 0) return error.InvalidValueForExcludeTensorsOption;
            cli.exclude_tensors = v;
        } else if (std.mem.eql(u8, a, "--exact-beam") or
            std.mem.eql(u8, a, "--exact_beam"))
        {
            cli.exact_beam_set = true;
            cli.exact_beam = true;
        } else if (std.mem.startsWith(u8, a, "--exact-beam=") or
            std.mem.startsWith(u8, a, "--exact_beam="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.exact_beam_set = true;
            cli.exact_beam = try parseQadToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--beam")) {
            if (i + 1 >= raw.len) return error.MissingValueForBeamOption;
            i += 1;
            cli.beam_set = true;
            cli.metal_beam = try parseBeamToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--beam=")) {
            cli.beam_set = true;
            cli.metal_beam = try parseBeamToken(a["--beam=".len..]);
        } else if (std.mem.eql(u8, a, "--plain8-amax-scale") or
            std.mem.eql(u8, a, "--plain8_amax_scale"))
        {
            cli.plain8_amax_scale = true;
        } else if (std.mem.startsWith(u8, a, "--plain8-amax-scale=") or
            std.mem.startsWith(u8, a, "--plain8_amax_scale="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.plain8_amax_scale = try parseQadToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--mistral5-c4") or
            std.mem.eql(u8, a, "--mistral5_c4"))
        {
            cli.mistral5_profile = .option_c4;
        } else if (std.mem.eql(u8, a, "--mistral5-profile") or
            std.mem.eql(u8, a, "--mistral5_profile") or
            std.mem.eql(u8, a, "--preset"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForMistral5ProfileOption;
            i += 1;
            cli.mistral5_profile = try parseMistral5ProfileToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--mistral5-profile=") or
            std.mem.startsWith(u8, a, "--mistral5_profile=") or
            std.mem.startsWith(u8, a, "--preset="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.mistral5_profile = try parseMistral5ProfileToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--embed-row-i8") or
            std.mem.eql(u8, a, "--embed_row_i8"))
        {
            cli.embed_row_i8_set = true;
            cli.embed_row_i8 = true;
        } else if (std.mem.startsWith(u8, a, "--embed-row-i8=") or
            std.mem.startsWith(u8, a, "--embed_row_i8="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.embed_row_i8_set = true;
            cli.embed_row_i8 = try parseQadToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--vocab-head") or
            std.mem.eql(u8, a, "--vocab_head") or
            std.mem.eql(u8, a, "--lm-head-vocab") or
            std.mem.eql(u8, a, "--lm_head_vocab"))
        {
            cli.vocab_head_set = true;
            cli.vocab_head = true;
        } else if (std.mem.startsWith(u8, a, "--vocab-head=") or
            std.mem.startsWith(u8, a, "--vocab_head=") or
            std.mem.startsWith(u8, a, "--lm-head-vocab=") or
            std.mem.startsWith(u8, a, "--lm_head_vocab="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.vocab_head_set = true;
            cli.vocab_head = try parseQadToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--vocab-freq") or
            std.mem.eql(u8, a, "--vocab_freq"))
        {
            if (i + 1 >= raw.len) return error.MissingValueForVocabFreqOption;
            i += 1;
            cli.vocab_freq_path = raw[i];
        } else if (std.mem.startsWith(u8, a, "--vocab-freq=") or
            std.mem.startsWith(u8, a, "--vocab_freq="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.vocab_freq_path = a[eq + 1 ..];
        } else if (std.mem.eql(u8, a, "--quant-mtp") or
            std.mem.eql(u8, a, "--quant_mtp"))
        {
            cli.quant_mtp_set = true;
            cli.quant_mtp = true;
        } else if (std.mem.startsWith(u8, a, "--quant-mtp=") or
            std.mem.startsWith(u8, a, "--quant_mtp="))
        {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.quant_mtp_set = true;
            cli.quant_mtp = try parseQadToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--version")) {
            if (i + 1 >= raw.len) return error.MissingValueForVersionOption;
            i += 1;
            cli.hi4_version_set = true;
            _ = try parseHi4VersionToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--version=")) {
            cli.hi4_version_set = true;
            _ = try parseHi4VersionToken(a["--version=".len..]);
        } else if (std.mem.eql(u8, a, "--midrise16")) {
            cli.hi4_midrise16_set = true;
            cli.hi4_midrise16 = true;
        } else if (std.mem.startsWith(u8, a, "--midrise16=")) {
            cli.hi4_midrise16_set = true;
            cli.hi4_midrise16 = try parseQadToken(a["--midrise16=".len..]);
            if (!cli.hi4_midrise16) return error.UnsupportedHi4Config;
        } else if (std.mem.eql(u8, a, "--group-size") or std.mem.eql(u8, a, "--group_size")) {
            if (i + 1 >= raw.len) return error.MissingValueForGroupSizeOption;
            i += 1;
            cli.hi4_group_size_set = true;
            cli.hi4_group_size = try parseHi4GroupSizeToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--group-size=") or std.mem.startsWith(u8, a, "--group_size=")) {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.hi4_group_size_set = true;
            cli.hi4_group_size = try parseHi4GroupSizeToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--had-block") or std.mem.eql(u8, a, "--had_block")) {
            if (i + 1 >= raw.len) return error.MissingValueForHadBlockOption;
            i += 1;
            cli.hi4_had_block_set = true;
            cli.hi4_had_block = try parseHi4HadBlockToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--had-block=") or std.mem.startsWith(u8, a, "--had_block=")) {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.hi4_had_block_set = true;
            cli.hi4_had_block = try parseHi4HadBlockToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--k-out") or std.mem.eql(u8, a, "--k_out")) {
            if (i + 1 >= raw.len) return error.MissingValueForKOutOption;
            i += 1;
            cli.hi4_k_out = try parseHi4KOutToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--k-out=") or std.mem.startsWith(u8, a, "--k_out=")) {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.hi4_k_out = try parseHi4KOutToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--use-asym-zp") or std.mem.eql(u8, a, "--use_asym_zp")) {
            cli.hi4_use_asym_zp = true;
        } else if (std.mem.startsWith(u8, a, "--use-asym-zp=") or std.mem.startsWith(u8, a, "--use_asym_zp=")) {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.hi4_use_asym_zp = try parseQadToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--signrot")) {
            cli.hi4_signrot_set = true;
            cli.hi4_signrot = true;
        } else if (std.mem.startsWith(u8, a, "--signrot=")) {
            cli.hi4_signrot_set = true;
            cli.hi4_signrot = try parseQadToken(a["--signrot=".len..]);
        } else if (std.mem.eql(u8, a, "--qronos")) {
            cli.hi4_qronos_set = true;
            cli.hi4_qronos = true;
        } else if (std.mem.startsWith(u8, a, "--qronos=")) {
            cli.hi4_qronos_set = true;
            cli.hi4_qronos = try parseQadToken(a["--qronos=".len..]);
        } else if (std.mem.eql(u8, a, "--cd-passes") or std.mem.eql(u8, a, "--cd_passes")) {
            if (i + 1 >= raw.len) return error.MissingValueForCdPassesOption;
            i += 1;
            cli.hi4_cd_passes = try parseHi4CdPassesToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--cd-passes=") or std.mem.startsWith(u8, a, "--cd_passes=")) {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.hi4_cd_passes = try parseHi4CdPassesToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--damp")) {
            if (i + 1 >= raw.len) return error.MissingValueForDampOption;
            i += 1;
            cli.hi4_damp = try parseHi4DampToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--damp=")) {
            cli.hi4_damp = try parseHi4DampToken(a["--damp=".len..]);
        } else if (std.mem.eql(u8, a, "--qad-steps") or std.mem.eql(u8, a, "--qad_steps")) {
            if (i + 1 >= raw.len) return error.MissingValueForQadStepsOption;
            i += 1;
            cli.hi4_qad_steps = try parseHi4QadStepsToken(raw[i]);
        } else if (std.mem.startsWith(u8, a, "--qad-steps=") or std.mem.startsWith(u8, a, "--qad_steps=")) {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.hi4_qad_steps = try parseHi4QadStepsToken(a[eq + 1 ..]);
        } else if (std.mem.eql(u8, a, "--manifest-sha256") or std.mem.eql(u8, a, "--manifest_sha256")) {
            if (i + 1 >= raw.len) return error.MissingValueForManifestShaOption;
            i += 1;
            cli.hi4_manifest_sha256 = raw[i];
        } else if (std.mem.startsWith(u8, a, "--manifest-sha256=") or std.mem.startsWith(u8, a, "--manifest_sha256=")) {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            cli.hi4_manifest_sha256 = a[eq + 1 ..];
        } else if (std.mem.startsWith(u8, a, "--")) {
            std.debug.print("quantizer error: unknown option {s}\n", .{a});
            return error.UnknownOptionForQuantizerCli;
        } else {
            try cli.positional.append(allocator, a);
        }
    }
    return cli;
}

const OUTPUT_FORMAT_VERSION: profiles.FormatVersion = .v6_2;

fn resolveAutoBlkK(target_bpw: f64) !u32 {
    if (target_bpw < 3.0) return 0;
    return 128;
}

fn resolveQuantOptions(cli: *const QuantCli, required: usize) !QuantOptions {
    const optional = cli.positional.items[required..];
    if (optional.len > 4) return error.TooManyPositionalArgumentsForQuantizerCli;
    var opts = QuantOptions{
        .allow_nonproduction = cli.allow_nonproduction,
        .bpw_map = cli.bpw_map_file,
        .shard_bytes = cli.shard_bytes,
        .kfd_hsaco = cli.kfd_hsaco,
        .gpus = cli.gpus,
        .hessian_accumulate = cli.hessian_accumulate,
        .calib = cli.calib,
        .format = cli.format,
        .text_only = cli.text_only,
        .exclude_tensors = cli.exclude_tensors,
        .eight_bit_roles = cli.eight_bit_roles,
        .beam_set = cli.beam_set,
        .metal_beam = cli.metal_beam,
        .exact_beam_set = cli.exact_beam_set,
        .exact_beam = cli.exact_beam,
        .plain8_amax_scale = cli.plain8_amax_scale,
        .mistral5_profile = cli.mistral5_profile,
        .embed_row_i8 = if (cli.embed_row_i8_set) cli.embed_row_i8 else (cli.mistral5_profile == .option_c4),
        .vocab_head = if (cli.vocab_head_set) cli.vocab_head else (cli.mistral5_profile == .option_c4),
        .vocab_freq_path = cli.vocab_freq_path,
        .quant_mtp = if (cli.quant_mtp_set) cli.quant_mtp else (cli.mistral5_profile == .option_c4),
        .hi4_midrise16 = if (cli.hi4_midrise16_set) cli.hi4_midrise16 else true,
        .hi4_group_size = if (cli.hi4_group_size_set) cli.hi4_group_size else hi4.HI4_GROUP,
        .hi4_had_block = if (cli.hi4_had_block_set) cli.hi4_had_block else hi4.HI4_ROT,
        .hi4_k_out = cli.hi4_k_out,
        .hi4_use_asym_zp = cli.hi4_use_asym_zp,
        .hi4_signrot = if (cli.hi4_signrot_set) cli.hi4_signrot else true,
        .hi4_qronos = if (cli.hi4_qronos_set) cli.hi4_qronos else true,
        .hi4_cd_passes = cli.hi4_cd_passes,
        .hi4_damp = cli.hi4_damp,
        .hi4_qad_steps = cli.hi4_qad_steps,
        .hi4_manifest_sha256 = cli.hi4_manifest_sha256,
    };
    if (optional.len > 0) {
        const spec = try parseBlkKToken(optional[0]);
        opts.blk_k_auto = spec.is_auto;
        opts.blk_k = spec.value;
    }
    if (optional.len > 1) opts.qad = try parseQadToken(optional[1]);
    if (optional.len > 2) {
        if (std.mem.eql(u8, optional[2], "none")) {
            opts.hessian = null;
        } else {
            opts.hessian = optional[2];
        }
    }
    if (optional.len > 3) {
        opts.target_bpw = try parseTargetBpwToken(optional[3]);
        opts.target_bpw_text = optional[3];
    }
    if (cli.blk_set) {
        opts.blk_k_auto = cli.blk_auto;
        opts.blk_k = cli.blk_k;
    }
    if (cli.qad_set) opts.qad = cli.qad;
    if (cli.hessian_set) opts.hessian = cli.hessian;
    if (opts.hessian_accumulate and opts.hessian == null)
        return error.HessianAccumulateRequiresHessianOption;
    if (cli.target_bpw_set) {
        opts.target_bpw = cli.target_bpw;
        opts.target_bpw_text = cli.target_bpw_text;
    } else if (optional.len <= 3 and cli.mistral5_profile == .option_c4) {
        opts.target_bpw = 2.625;
        opts.target_bpw_text = "2.625";
    }
    if (opts.format == .v6_2) {
        const plan = try selectModelCodecPlan(opts.target_bpw);
        opts.codec_plan = plan;
        opts.codec_id = plan.low_id;
    } else {
        if (cli.target_bpw_set or optional.len > 3) return error.UnsupportedTargetBpw;
        opts.codec_id = try profiles.codecIdForBpw(opts.target_bpw);
    }
    if (opts.blk_k_auto) opts.blk_k = try resolveAutoBlkK(opts.target_bpw);
    if (cli.codec) |name| {
        const spec = try profiles.codecByName(name);
        opts.codec_id = spec.code_id;
        opts.codec_plan = .{
            .low_id = spec.code_id,
            .high_id = spec.code_id,
            .low_code = spec.name,
            .high_code = spec.name,
            .high_frac = 0.0,
        };
    }
    return opts;
}

fn enforceProductionPolicy(opts: *const QuantOptions) !void {
    if (!opts.qad and !opts.allow_nonproduction) {
        std.debug.print("production policy error: qad=0 requires --allow-nonproduction\n", .{});
        return error.ProductionQadOptionRequiresAllowNonproduction;
    }
}

fn shardOutputDir(allocator: std.mem.Allocator, out_path: []const u8) ![]u8 {
    if (std.mem.endsWith(u8, out_path, ".safetensors")) {
        const parent = std.fs.path.dirname(out_path) orelse ".";
        return allocator.dupe(u8, if (parent.len == 0) "." else parent);
    }
    return allocator.dupe(u8, out_path);
}

const RawF32Bytes = []align(@alignOf(f32)) u8;
const RawF32BytesConst = []align(@alignOf(f32)) const u8;

fn readRawF32Bytes(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    limit: usize,
) !RawF32Bytes {
    return std.Io.Dir.cwd().readFileAllocOptions(
        io,
        path,
        allocator,
        .limited(limit),
        .of(f32),
        null,
    );
}

fn writeRawF32File(io: std.Io, path: []const u8, values: []const f32) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, std.mem.sliceAsBytes(values));
}

fn hessianMetalRequested() bool {
    if (comptime build_options.metal_available) {
        if (std.c.getenv("HI2_METAL")) |raw| {
            const value = std.mem.span(raw);
            if (std.mem.eql(u8, value, "1") or
                std.mem.eql(u8, value, "true") or
                std.mem.eql(u8, value, "yes") or
                std.mem.eql(u8, value, "on")) return true;
            if (std.mem.eql(u8, value, "0") or
                std.mem.eql(u8, value, "false") or
                std.mem.eql(u8, value, "no") or
                std.mem.eql(u8, value, "off")) return false;
            if (value.len == 0) return true;
            return false;
        }
        return true;
    }
    return false;
}

fn accumulateHessianCpu(h: []f32, x: []const f32, m: usize, k: usize) void {
    std.debug.assert(h.len == k * k and x.len == m * k);
    for (0..k) |i| {
        for (i..k) |j| {
            var acc: f64 = 0;
            for (0..m) |s| {
                acc += @as(f64, x[s * k + i]) * @as(f64, x[s * k + j]);
            }
            const value: f32 = @floatCast(acc);
            h[i * k + j] = value;
            h[j * k + i] = value;
        }
    }
}

/// Accumulate `H = X^T X` for row-major `X [m, k]`. Returns true when the
/// Metal NAX path produced H; otherwise computes on CPU.
fn accumulateHessian(
    allocator: std.mem.Allocator,
    io: std.Io,
    x: []const f32,
    h: []f32,
    m: usize,
    k: usize,
) !bool {
    const x_count = std.math.mul(usize, m, k) catch return error.InvalidHessianShape;
    const h_count = std.math.mul(usize, k, k) catch return error.InvalidHessianShape;
    if (x.len != x_count or h.len != h_count) return error.InvalidHessianShape;
    if (m == 0 or k == 0) return error.InvalidHessianShape;
    if (m > std.math.maxInt(u32) or k > std.math.maxInt(u32))
        return error.InvalidHessianShape;
    if (comptime build_options.metal_available) {
        if (hessianMetalRequested()) {
            if (resolveHessianMslPath(allocator, io)) |msl_path| {
                defer allocator.free(msl_path);
                var available: c_int = 0;
                var status_detail: [256]u8 = undefined;
                status_detail[0] = 0;
                const status_rc = kir_metal_hessian_accum_nax_status(
                    msl_path.ptr,
                    &available,
                    status_detail[0..].ptr,
                    status_detail.len,
                );
                if (status_rc == 0 and available != 0) {
                    var used_path: c_int = -1;
                    var err_buf: [1024]u8 = undefined;
                    err_buf[0] = 0;
                    const rc = kir_metal_hessian_accum_with_path(
                        msl_path.ptr,
                        x.ptr,
                        h.ptr,
                        @intCast(m),
                        @intCast(k),
                        0,
                        KIR_HESSIAN_ACCUM_PATH_NAX,
                        &used_path,
                        err_buf[0..].ptr,
                        err_buf.len,
                    );
                    if (rc == 0 and used_path == KIR_HESSIAN_ACCUM_PATH_NAX) {
                        return true;
                    }
                    if (rc != 0) {
                        const msg = std.mem.sliceTo(&err_buf, 0);
                        std.debug.print(
                            "hessian-accumulate: Metal NAX failed ({d}): {s}; using CPU\n",
                            .{ rc, if (msg.len != 0) msg else "unknown Metal error" },
                        );
                    }
                }
            } else |_| {}
        }
    }
    accumulateHessianCpu(h, x, m, k);
    return false;
}

fn computeHessianInverseFromH64(
    allocator: std.mem.Allocator,
    h64: []const f64,
    cols: usize,
) ![]f32 {
    var fac = try hq.inverseFactor(allocator, h64, cols, 0.01);
    defer fac.deinit(allocator);
    const hinv = try allocator.alloc(f32, cols * cols);
    errdefer allocator.free(hinv);
    for (0..cols) |i| for (0..cols) |j| {
        var sum: f64 = 0;
        for (0..cols) |t| sum += fac.u[t * cols + i] * fac.u[t * cols + j];
        hinv[i * cols + j] = @floatCast(sum);
    };
    return hinv;
}

fn computeHessianInverse(
    allocator: std.mem.Allocator,
    hessian_bytes: []const u8,
    cols: usize,
) ![]f32 {
    if (hessian_bytes.len != cols * cols * 4) return error.InvalidHessianShape;
    const h64 = try allocator.alloc(f64, cols * cols);
    defer allocator.free(h64);
    for (0..cols * cols) |i| {
        h64[i] = @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, hessian_bytes[i * 4 ..][0..4], .little))));
    }
    return computeHessianInverseFromH64(allocator, h64, cols);
}

fn computeHessianInverseFromF32(
    allocator: std.mem.Allocator,
    h32: []const f32,
    cols: usize,
) ![]f32 {
    if (h32.len != cols * cols) return error.InvalidHessianShape;
    const h64 = try allocator.alloc(f64, cols * cols);
    defer allocator.free(h64);
    for (h32, 0..) |value, i| h64[i] = @floatCast(value);
    return computeHessianInverseFromH64(allocator, h64, cols);
}

fn extraCodecFor(cid: u8) ?extra_codecs.Codec {
    for (extra_codecs.CODECS) |codec| {
        if (codec.code_id == cid) return codec;
    }
    return null;
}

/// Row scale matching the v6.2 encoder: `rms(row) / sigma_c`, zero rows map to 1.
fn extraRowScale(row: []const f32, sigma_c: f32) f32 {
    if (row.len == 0) return 1.0;
    var sum_sq: f64 = 0;
    for (row) |x| {
        const v: f64 = @floatCast(x);
        sum_sq += v * v;
    }
    const rms: f32 = @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(row.len))));
    if (!(rms > 0.0) or !(sigma_c > 0.0)) return 1.0;
    return rms / sigma_c;
}

/// Encode one normalized 16x16 tile through the ported codec surface.
fn encodeExtraTile(
    codec: extra_codecs.Codec,
    target: *const [256]f32,
    words: []u32,
    q_out: *[256]i8,
) !void {
    if (codec.isPlain()) {
        const ones: [16]f32 = @splat(1.0);
        return extra_codecs.encodePlainSlab(codec, target, 16, null, &ones, q_out, words);
    }
    return extra_codecs.encodeU24Tile(codec, target, words, q_out);
}

fn encodeMatrixBlkExtra(
    allocator: std.mem.Allocator,
    codec: extra_codecs.Codec,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
) !q.MatrixEncoded {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (blk_k != 0 and (blk_k % 128 != 0 or cols % blk_k != 0))
        return error.InvalidBlockSize;

    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_words: usize = @intCast(codec.n_words);
    const n_blk: usize = if (blk_k == 0) 0 else cols / blk_k;

    const codes = try allocator.alloc(u32, n_rt * n_kt * n_words);
    errdefer allocator.free(codes);
    const ids = try allocator.alloc(u8, n_rt);
    errdefer allocator.free(ids);
    @memset(ids, codec.code_id);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    const blk_scales: ?[]f16 = if (n_blk == 0) null else try allocator.alloc(f16, rows * n_blk);
    errdefer if (blk_scales) |bs| allocator.free(bs);

    const group = try allocator.alloc(f32, 16 * cols);
    defer allocator.free(group);
    var target: [256]f32 = undefined;
    var q_tile: [256]i8 = undefined;

    var rt: usize = 0;
    while (rt < n_rt) : (rt += 1) {
        for (0..16) |rr| {
            const r = rt * 16 + rr;
            const dst = group[rr * cols ..][0..cols];
            @memcpy(dst, data[r * cols ..][0..cols]);
            try q.rot1d(dst, 0);
            scales[r] = extraRowScale(dst, codec.sigma_c);
            if (blk_scales) |bs| {
                var ss: f64 = 0;
                for (dst) |x| ss += @as(f64, x) * @as(f64, x);
                const rms = @sqrt(ss / @as(f64, @floatFromInt(cols)));
                for (0..n_blk) |b| {
                    const lo = b * blk_k;
                    const hi = lo + blk_k;
                    var sb: f64 = 0;
                    for (dst[lo..hi]) |x| sb += @as(f64, x) * @as(f64, x);
                    const brms = @sqrt(sb / @as(f64, @floatFromInt(blk_k)));
                    const rel: f32 = if (rms == 0 or brms == 0) 1.0 else @floatCast(brms / rms);
                    bs[r * n_blk + b] = @floatCast(rel);
                }
            }
        }
        for (0..n_kt) |kt| {
            const b = if (blk_k == 0) 0 else (kt * 16) / blk_k;
            for (0..16) |rr| {
                const r = rt * 16 + rr;
                const blk_rel: f32 = if (blk_scales) |bs| @floatCast(bs[r * n_blk + b]) else 1.0;
                const sc = scales[r] * blk_rel;
                for (0..16) |cc| {
                    target[rr * 16 + cc] = group[rr * cols + kt * 16 + cc] / sc;
                }
            }
            const tile_idx = rt * n_kt + kt;
            const words = codes[tile_idx * n_words ..][0..n_words];
            try encodeExtraTile(codec, &target, words, &q_tile);
        }
    }
    return .{
        .codes = codes,
        .tile_code_id = ids,
        .row_scale = scales,
        .blk_scale = blk_scales,
        .blk_k = blk_k,
    };
}

fn encodeMatrixGptqExtra(
    allocator: std.mem.Allocator,
    codec: extra_codecs.Codec,
    rows: usize,
    cols: usize,
    data: []const f32,
    hinv: []const f32,
) !q.MatrixEncoded {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    if (hinv.len != cols * cols) return error.InvalidHessianShape;

    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_words: usize = @intCast(codec.n_words);

    const codes = try allocator.alloc(u32, n_rt * n_kt * n_words);
    errdefer allocator.free(codes);
    const ids = try allocator.alloc(u8, n_rt);
    errdefer allocator.free(ids);
    @memset(ids, codec.code_id);
    const scales = try allocator.alloc(f32, rows);
    errdefer allocator.free(scales);
    const wrot = try allocator.alloc(f32, rows * cols);
    defer allocator.free(wrot);
    for (0..rows) |r| {
        const dst = wrot[r * cols ..][0..cols];
        @memcpy(dst, data[r * cols ..][0..cols]);
        try q.rot1d(dst, 0);
        scales[r] = extraRowScale(dst, codec.sigma_c);
    }

    const group = try allocator.alloc(f32, 16 * cols);
    defer allocator.free(group);
    var target: [256]f32 = undefined;
    var q_tile: [256]i8 = undefined;
    var rt: usize = 0;
    while (rt < n_rt) : (rt += 1) {
        for (0..16) |rr| {
            const r = rt * 16 + rr;
            const sc = scales[r];
            for (0..cols) |j| group[rr * cols + j] = wrot[r * cols + j] / sc;
        }
        for (0..n_kt) |kt| {
            for (0..16) |rr| {
                for (0..16) |cc| {
                    target[rr * 16 + cc] = group[rr * cols + kt * 16 + cc];
                }
            }
            const tile_idx = rt * n_kt + kt;
            const words = codes[tile_idx * n_words ..][0..n_words];
            try encodeExtraTile(codec, &target, words, &q_tile);

            const next_col = (kt + 1) * 16;
            if (next_col >= cols) continue;
            for (0..16) |c| {
                const gc = kt * 16 + c;
                const hdiag = hinv[gc * cols + gc];
                if (hdiag <= 0) continue;
                for (next_col..cols) |j| {
                    const coef = hinv[gc * cols + j] / hdiag;
                    if (coef == 0) continue;
                    for (0..16) |rr| {
                        const e = target[rr * 16 + c] - @as(f32, @floatFromInt(q_tile[rr * 16 + c]));
                        group[rr * cols + j] -= e * coef;
                    }
                }
            }
        }
    }
    return .{ .codes = codes, .tile_code_id = ids, .row_scale = scales };
}

fn encodeMatrixBlkForCodec(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
    batch: ?q.BatchEncoder,
) !q.MatrixEncoded {
    if (cid == v6.PLAIN8_CODE_ID and q.plain8AmaxScaleEnabled()) {
        return q.encodeMatrixBlkWith(allocator, cid, rows, cols, data, blk_k, null);
    }
    if (batch != null and q.batchSupportsCodec(cid)) {
        if (isMetalPreprocessBatch(batch.?)) {
            return encodeMatrixBlkMetalSession(allocator, cid, rows, cols, data, blk_k, batch.?);
        }
        return q.encodeMatrixBlkWith(allocator, cid, rows, cols, data, blk_k, batch);
    }
    if (q.codecSupported(cid)) {
        return q.encodeMatrixBlkWith(allocator, cid, rows, cols, data, blk_k, null);
    }
    if (extraCodecFor(cid)) |codec| {
        return encodeMatrixBlkExtra(allocator, codec, rows, cols, data, blk_k);
    }
    return q.encodeMatrixBlkWith(allocator, cid, rows, cols, data, blk_k, batch);
}

fn isMetalPreprocessBatch(batch: q.BatchEncoder) bool {
    if (comptime !build_options.metal_available) return false;
    return batch.encode_fn == metalEncodeBatch and batch.preprocess_fn != null;
}

/// Single-codec Metal encode in one session: preprocess and Viterbi share one
/// command buffer and one wait, and the preprocessed targets never leave the
/// device. The encoded fields are identical to the two-wait path.
fn encodeMatrixBlkMetalSession(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    blk_k: u32,
    batch: q.BatchEncoder,
) !q.MatrixEncoded {
    try metalSessionBegin();
    var enc = q.encodeMatrixBlkWith(allocator, cid, rows, cols, data, blk_k, batch) catch |err| {
        metalSessionAbort();
        return err;
    };
    metalSessionEnd() catch |err| {
        enc.deinit(allocator);
        return err;
    };
    return enc;
}

fn encodeMatrixGptqForCodec(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    hinv: []const f32,
    batch: ?q.BatchEncoder,
) !q.MatrixEncoded {
    if (cid == v6.PLAIN8_CODE_ID and q.plain8AmaxScaleEnabled()) {
        return q.encodeMatrixGptqWith(allocator, cid, rows, cols, data, hinv, null);
    }
    if (batch != null and q.batchSupportsCodec(cid)) {
        return q.encodeMatrixGptqWith(allocator, cid, rows, cols, data, hinv, batch);
    }
    if (extraCodecFor(cid)) |codec| {
        return encodeMatrixGptqExtra(allocator, codec, rows, cols, data, hinv);
    }
    return q.encodeMatrixGptqWith(allocator, cid, rows, cols, data, hinv, batch);
}

fn qadRefineExtraRowScales(
    allocator: std.mem.Allocator,
    codec: extra_codecs.Codec,
    rows: usize,
    cols: usize,
    data: []const f32,
    enc: *q.MatrixEncoded,
) !void {
    if (rows != enc.row_scale.len or cols % 16 != 0 or rows % 16 != 0)
        return error.InvalidMatrixShape;
    if (data.len != rows * cols) return error.InvalidMatrixData;
    const n_kt = cols / 16;
    const n_words: usize = @intCast(codec.n_words);
    const row_buf = try allocator.alloc(f32, cols);
    defer allocator.free(row_buf);
    var q_tile: [256]i8 = undefined;
    for (0..rows) |r| {
        @memcpy(row_buf, data[r * cols ..][0..cols]);
        try q.rot1d(row_buf, 0);
        const rt = r / 16;
        const rr = r % 16;
        var num: f64 = 0;
        var den: f64 = 0;
        for (0..n_kt) |kt| {
            const words = enc.codes[(rt * n_kt + kt) * n_words ..][0..n_words];
            try extra_codecs.decodeTile(codec, extra_codecs.Words.init(words), .{ .strict = true }, &q_tile);
            for (0..16) |cc| {
                const qv: f64 = @floatFromInt(q_tile[rr * 16 + cc]);
                num += @as(f64, row_buf[kt * 16 + cc]) * qv;
                den += qv * qv;
            }
        }
        if (den > 0) enc.row_scale[r] = @floatCast(num / den);
    }
}

fn qadRefineRowScalesForCodec(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    enc: *q.MatrixEncoded,
) !void {
    if (q.codecSupported(cid)) {
        return q.qadRefineRowScales(allocator, cid, rows, cols, data, enc);
    }
    if (extraCodecFor(cid)) |codec| {
        return qadRefineExtraRowScales(allocator, codec, rows, cols, data, enc);
    }
    return q.qadRefineRowScales(allocator, cid, rows, cols, data, enc);
}

fn readTensorF32(
    allocator: std.mem.Allocator,
    sf: *const sfp.SafetensorsFile,
    meta: *const sfp.TensorMeta,
    n: usize,
) ![]f32 {
    const data = try allocator.alloc(f32, n);
    errdefer allocator.free(data);
    const bytes = sf.data(meta);
    switch (meta.dtype) {
        .f32 => {
            const expected = std.math.mul(usize, n, 4) catch return error.InvalidTensorBytes;
            if (bytes.len != expected) return error.InvalidTensorBytes;
            @memcpy(std.mem.sliceAsBytes(data), bytes[0..expected]);
        },
        .f16 => {
            const expected = std.math.mul(usize, n, 2) catch return error.InvalidTensorBytes;
            if (bytes.len != expected) return error.InvalidTensorBytes;
            for (0..n) |i| {
                data[i] = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little))));
            }
        },
        .bf16 => {
            const expected = std.math.mul(usize, n, 2) catch return error.InvalidTensorBytes;
            if (bytes.len != expected) return error.InvalidTensorBytes;
            for (0..n) |i| {
                data[i] = @bitCast(@as(u32, std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little)) << 16);
            }
        },
        else => return error.UnsupportedDType,
    }
    return data;
}

fn computeHi4HessianFromSamples(
    allocator: std.mem.Allocator,
    io: std.Io,
    sample_bytes: RawF32BytesConst,
    cols: usize,
) ![]f32 {
    if (cols == 0) return error.InvalidHessianShape;
    const row_bytes = std.math.mul(usize, cols, 4) catch return error.InvalidHessianShape;
    if (sample_bytes.len == 0 or sample_bytes.len % row_bytes != 0)
        return error.InvalidHessianSampleShape;
    const m = sample_bytes.len / row_bytes;
    if (m > std.math.maxInt(u32) or cols > std.math.maxInt(u32))
        return error.InvalidHessianShape;
    const h_count = std.math.mul(usize, cols, cols) catch return error.InvalidHessianShape;
    const x: []const f32 = std.mem.bytesAsSlice(f32, sample_bytes);
    const h = try allocator.alloc(f32, h_count);
    errdefer allocator.free(h);
    _ = try accumulateHessian(allocator, io, x, h, m, cols);
    return h;
}

fn writeFileBytes(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

const McpUsage =
    \\usage: hi2-zig mcp [options]
    \\  --model-root DIR        Add a readable model root (repeatable; default: cwd)
    \\  --calibration-root DIR  Add a readable calibration root (repeatable)
    \\  --output-root DIR       Add a writable output/artifact root (repeatable)
    \\  --state-dir DIR         Private 0700 state root (repeatable override; default: $HI2_MCP_STATE_DIR or $HOME/.local/state/hi2-mcp)
    \\Speaks newline-delimited JSON-RPC 2.0 MCP over stdin/stdout.
    \\
;

const McpCli = struct {
    model_roots: std.ArrayList([]const u8) = .empty,
    calibration_roots: std.ArrayList([]const u8) = .empty,
    output_roots: std.ArrayList([]const u8) = .empty,
    state_dir: ?[]const u8 = null,
    help: bool = false,

    fn deinit(self: *McpCli, allocator: std.mem.Allocator) void {
        for (self.model_roots.items) |p| allocator.free(p);
        self.model_roots.deinit(allocator);
        for (self.calibration_roots.items) |p| allocator.free(p);
        self.calibration_roots.deinit(allocator);
        for (self.output_roots.items) |p| allocator.free(p);
        self.output_roots.deinit(allocator);
        if (self.state_dir) |p| allocator.free(p);
    }
};

fn appendMcpRoot(
    allocator: std.mem.Allocator,
    list: *std.ArrayList([]const u8),
    args: *std.process.Args.Iterator,
) !void {
    const raw = args.next() orelse return error.MissingMcpArgumentValue;
    const value = try allocator.dupe(u8, raw);
    errdefer allocator.free(value);
    try list.append(allocator, value);
}

fn parseMcpArgs(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: *std.process.Args.Iterator,
) !McpCli {
    var cli = McpCli{};
    errdefer cli.deinit(allocator);
    while (args.next()) |raw| {
        const arg: []const u8 = raw;
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            cli.help = true;
            return cli;
        }
        if (std.mem.eql(u8, arg, "--model-root")) {
            try appendMcpRoot(allocator, &cli.model_roots, args);
            continue;
        }
        if (std.mem.eql(u8, arg, "--calibration-root")) {
            try appendMcpRoot(allocator, &cli.calibration_roots, args);
            continue;
        }
        if (std.mem.eql(u8, arg, "--output-root")) {
            try appendMcpRoot(allocator, &cli.output_roots, args);
            continue;
        }
        if (std.mem.eql(u8, arg, "--state-dir")) {
            const raw_value = args.next() orelse return error.MissingMcpArgumentValue;
            const value = try allocator.dupe(u8, raw_value);
            if (cli.state_dir) |old| allocator.free(old);
            cli.state_dir = value;
            continue;
        }
        return error.UnknownMcpArgument;
    }
    if (cli.model_roots.items.len == 0) {
        const cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", allocator);
        defer allocator.free(cwd);
        try cli.model_roots.append(allocator, try allocator.dupe(u8, cwd));
    }
    if (cli.state_dir == null) {
        if (std.c.getenv("HI2_MCP_STATE_DIR")) |env| {
            const value = std.mem.span(env);
            if (value.len != 0) cli.state_dir = try allocator.dupe(u8, value);
        }
    }
    if (cli.state_dir == null) {
        if (std.c.getenv("HOME")) |env| {
            const home = std.mem.span(env);
            if (home.len != 0) {
                cli.state_dir = try std.fs.path.join(allocator, &.{ home, ".local", "state", "hi2-mcp" });
            }
        }
    }
    if (cli.state_dir == null) {
        const cwd = try std.Io.Dir.cwd().realPathFileAlloc(io, ".", allocator);
        defer allocator.free(cwd);
        cli.state_dir = try std.fs.path.join(allocator, &.{ cwd, ".hi2-mcp-state" });
    }
    return cli;
}

fn runMcpStdio(
    allocator: std.mem.Allocator,
    io: std.Io,
    args: *std.process.Args.Iterator,
) !void {
    var cli = try parseMcpArgs(allocator, io, args);
    defer cli.deinit(allocator);
    if (cli.help) {
        std.debug.print("{s}", .{McpUsage});
        return;
    }
    var policy = try service.WorkspacePolicy.init(
        allocator,
        io,
        cli.model_roots.items,
        cli.calibration_roots.items,
        cli.output_roots.items,
        cli.state_dir.?,
    );
    defer policy.deinit();
    const jobs_root = try port_pipeline.pathJoin(allocator, policy.state_root, "jobs");
    defer allocator.free(jobs_root);
    var store = try service.JobStore.init(allocator, io, jobs_root);
    defer store.deinit();
    var server = try service.McpServer.init(allocator, io, &policy, &store, .{});
    var session = service.JsonRpcSession.init(&server);

    const read_buf = try allocator.alloc(u8, 4 * 1024 * 1024);
    defer allocator.free(read_buf);
    var reader = std.Io.File.stdin().readerStreaming(io, read_buf);
    var write_buf: [4096]u8 = undefined;
    var writer = std.Io.File.stdout().writerStreaming(io, &write_buf);
    defer writer.interface.flush() catch {};

    while (!session.shutdown_requested) {
        const line = try reader.interface.takeDelimiter('\n') orelse break;
        const response = try session.handleLine(allocator, line);
        if (response) |owned| {
            defer allocator.free(owned);
            try writer.interface.writeAll(owned);
            try writer.interface.writeByte('\n');
            try writer.interface.flush();
        }
    }
}

const Hi4LayerHessianStat = struct {
    name: []const u8,
    samples: usize,
    cols: usize,
    trace: f64,
    mean_diag: f64,
    frobenius: f64,
};

fn hi4PathEndsWith(path: []const u8, suffix: []const u8) bool {
    if (path.len < suffix.len) return false;
    return std.ascii.eqlIgnoreCase(path[path.len - suffix.len ..], suffix);
}

fn hi4IsRawActivationPath(path: []const u8) bool {
    return hi4PathEndsWith(path, ".f32") or
        hi4PathEndsWith(path, ".bin") or
        hi4PathEndsWith(path, ".raw") or
        hi4PathEndsWith(path, ".acts") or
        hi4PathEndsWith(path, ".act") or
        hi4PathEndsWith(path, ".dat");
}

fn hi4ByteTokenizer(
    _: ?*anyopaque,
    allocator: std.mem.Allocator,
    text: []const u8,
) anyerror![]u32 {
    const out = try allocator.alloc(u32, text.len);
    errdefer allocator.free(out);
    for (text, 0..) |ch, i| out[i] = ch;
    return out;
}

const Hi4CalibrationData = struct {
    allocator: std.mem.Allocator,
    activation_bytes: RawF32Bytes,
    corpus_hash: [64]u8,
    calibration_windows: usize = 0,

    pub fn deinit(self: *Hi4CalibrationData) void {
        self.allocator.free(self.activation_bytes);
        self.* = undefined;
    }
};

fn loadHi4RawCalibration(
    allocator: std.mem.Allocator,
    io: std.Io,
    opts: *const QuantOptions,
) !Hi4CalibrationData {
    const activation_from_hessian = opts.hessian != null and opts.hessian_accumulate;
    const calib_is_raw = if (opts.calib) |p| hi4IsRawActivationPath(p) else false;
    const activation_path: ?[]const u8 = if (activation_from_hessian)
        opts.hessian.?
    else if (calib_is_raw)
        opts.calib.?
    else
        null;
    if (activation_path == null) {
        if (opts.calib != null or opts.hessian != null) {
            return error.Hi4CalibrationActivationsRequired;
        }
        return error.Hi4CalibrationRequired;
    }
    const activation_bytes = try readRawF32Bytes(allocator, io, activation_path.?, 1 << 34);
    errdefer allocator.free(activation_bytes);
    if (activation_bytes.len == 0) return error.EmptyCalibrationActivations;

    var corpus_hash: [64]u8 = undefined;
    var calibration_windows: usize = 0;
    if (opts.calib) |calib_path| {
        if (hi4IsRawActivationPath(calib_path)) {
            if (std.mem.eql(u8, calib_path, activation_path.?)) {
                corpus_hash = hi4_act_qad.sha256Hex(activation_bytes);
            } else {
                const bytes = try std.Io.Dir.cwd().readFileAlloc(
                    io,
                    calib_path,
                    allocator,
                    .limited(1 << 34),
                );
                defer allocator.free(bytes);
                corpus_hash = hi4_act_qad.sha256Hex(bytes);
            }
        } else {
            const bytes = try std.Io.Dir.cwd().readFileAlloc(
                io,
                calib_path,
                allocator,
                .limited(1 << 34),
            );
            defer allocator.free(bytes);
            corpus_hash = hi4_act_qad.sha256Hex(bytes);
            const json_doc = hi4PathEndsWith(calib_path, ".jsonl") or
                hi4PathEndsWith(calib_path, ".json");
            const seq_len: usize = if (json_doc or bytes.len == 0)
                1
            else
                @min(bytes.len, 4096);
            var windows = try hi4_calib.loadCalibrationWindowsFromFiles(
                allocator,
                io,
                &.{calib_path},
                .{ .func = &hi4ByteTokenizer },
                1,
                seq_len,
            );
            defer windows.deinit();
            calibration_windows = windows.tokenCount();
        }
    } else {
        corpus_hash = hi4_act_qad.sha256Hex(activation_bytes);
    }
    return .{
        .allocator = allocator,
        .activation_bytes = activation_bytes,
        .corpus_hash = corpus_hash,
        .calibration_windows = calibration_windows,
    };
}

const Hi4ActivationRows = struct {
    data: []const f32,
    rows: usize,
};

fn hi4ActivationRows(
    activation_bytes: RawF32BytesConst,
    cols: usize,
) !Hi4ActivationRows {
    if (cols == 0) return error.InvalidHi4CalibrationActivations;
    const row_bytes = std.math.mul(usize, cols, 4) catch
        return error.InvalidHi4CalibrationActivations;
    if (activation_bytes.len == 0 or activation_bytes.len % row_bytes != 0) {
        return error.InvalidHi4CalibrationActivations;
    }
    const rows = activation_bytes.len / row_bytes;
    const acts: []const f32 = std.mem.bytesAsSlice(f32, activation_bytes);
    return .{ .data = acts[0 .. rows * cols], .rows = rows };
}

const Hi4CalibratedLayer = struct {
    tensor: hi4.Hi4Tensor,
    stat: Hi4LayerHessianStat,
};

fn quantizeHi4CalibratedLayerRaw(
    allocator: std.mem.Allocator,
    tensor_allocator: std.mem.Allocator,
    name: []const u8,
    data: []const f32,
    rows: usize,
    cols: usize,
    activation_bytes: RawF32BytesConst,
    group_size: usize,
    had_block: usize,
    k_out: u16,
    use_asym_zp: bool,
    use_signrot: bool,
    use_qronos: bool,
    cd_passes: u8,
    do_qad: bool,
    damp: f64,
) !Hi4CalibratedLayer {
    const act = try hi4ActivationRows(activation_bytes, cols);
    var hessian = try hi4_calib.LayerHessian.init(allocator, cols);
    defer hessian.deinit();
    try hessian.accumulate(act.data, act.rows);
    const mean = try hessian.meanHessianAlloc(allocator);
    defer allocator.free(mean);
    var trace: f64 = 0.0;
    var frob_sq: f64 = 0.0;
    const act_rms = try allocator.alloc(f64, cols);
    defer allocator.free(act_rms);
    for (0..cols) |r| {
        const d = mean[r * cols + r];
        trace += d;
        act_rms[r] = @sqrt(@max(0.0, d));
        for (0..cols) |c| {
            const v = mean[r * cols + c];
            frob_sq += v * v;
        }
    }
    if (!std.math.isFinite(trace) or !std.math.isFinite(frob_sq)) {
        return error.InvalidCalibrationHessian;
    }

    const use_block_path = use_signrot or had_block != hi4.HI4_ROT;
    var h_blocks: []f64 = &.{};
    defer if (h_blocks.len != 0) allocator.free(h_blocks);
    var h_rot: []f64 = &.{};
    defer if (h_rot.len != 0) allocator.free(h_rot);
    if (use_block_path) {
        h_blocks = try hi4_export.buildHessianBlocks(allocator, mean, cols, had_block);
    } else {
        h_rot = try hi4_calib.rotateHessianF64(allocator, mean, cols, hi4.HI4_SEED_COL, 0);
    }

    const rot_signs_q: []i8 = if (use_signrot)
        try hi4_act_qad.computeSignRotSigns(allocator, act.data, act.rows, cols, had_block, hi4.HI4_SEED_COL)
    else blk: {
        const s = try allocator.alloc(i8, cols);
        try hi4_act_qad.fillRotationSigns(cols, hi4.HI4_SEED_COL, s);
        break :blk s;
    };
    defer allocator.free(rot_signs_q);

    var qronos_fp: []f32 = &.{};
    defer if (qronos_fp.len != 0) allocator.free(qronos_fp);
    var qronos_q: []f32 = &.{};
    defer if (qronos_q.len != 0) allocator.free(qronos_q);
    if (use_qronos) {
        const qr = try hi4_export.prepareRotatedQronosActivations(
            allocator,
            act.data,
            act.rows,
            cols,
            group_size,
            had_block,
            rot_signs_q,
            use_asym_zp,
        );
        qronos_fp = qr.x_fp;
        qronos_q = qr.x_q;
    }

    // Canonical single-version HI4 encoder (`midrise16 = true`, pre-FWHT `esc_cols`).
    const res = try hi4.quantizeMatrixHi4V2(
        tensor_allocator,
        try hi4.F32View.init(data, rows, cols),
        .{
            .group = group_size,
            .had_block = had_block,
            .k_out = k_out,
            .midrise16 = true,
            .use_asym_zp = use_asym_zp,
            .dense_damp = damp,
            .cd_passes = cd_passes,
            .qad = do_qad,
            .h_rot = if (!use_block_path) .{ .f64 = try hi4.F64View.init(h_rot, cols, cols) } else null,
            .h_in_blocks = if (use_block_path) h_blocks else null,
            .act_rms = if (use_block_path) act_rms else null,
            .qronos_x_fp = if (use_qronos) qronos_fp else null,
            .qronos_x_q = if (use_qronos) qronos_q else null,
            .signrot_calib_x = if (use_signrot) act.data else null,
        },
    );
    if (res.packed_input_major.len != 0) tensor_allocator.free(res.packed_input_major);
    const tensor = res.tensor;
    return .{
        .tensor = tensor,
        .stat = .{
            .name = name,
            .samples = hessian.sampleCount(),
            .cols = cols,
            .trace = trace,
            .mean_diag = trace / @as(f64, @floatFromInt(cols)),
            .frobenius = @sqrt(frob_sq),
        },
    };
}

const Hi4ModelCalibrationData = struct {
    corpus_hash: [64]u8,
    token_count: usize = 0,
    calibration_windows: usize = 0,
};

fn hi4IsCorpusTextPath(path: []const u8) bool {
    return hi4PathEndsWith(path, ".txt") or
        hi4PathEndsWith(path, ".jsonl") or
        hi4PathEndsWith(path, ".json");
}

fn loadHi4ModelCalibration(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_st: []const u8,
    src_cfg: []const u8,
    opts: *const QuantOptions,
    collector: *lfm3_feed.ActivationCollector,
) !Hi4ModelCalibrationData {
    if (opts.hessian != null or opts.hessian_accumulate) {
        return error.Hi4RawActivationFeedRejected;
    }
    const calib_path = opts.calib orelse return error.Hi4CalibrationRequired;
    if (!hi4IsCorpusTextPath(calib_path)) return error.Hi4CalibrationCorpusRequired;

    var model = try lfm3_feed.loadCheckpointFiles(allocator, io, src_st, src_cfg);
    defer model.deinit();
    var corpus = try lfm3_feed.tokenizeCorpusFiles(
        allocator,
        io,
        model.tokenizer_path,
        &.{calib_path},
        0,
    );
    defer corpus.deinit();
    if (corpus.tokens.len == 0) return error.EmptyCalibrationCorpus;
    const window_len = @min(corpus.tokens.len, 128);
    const windows = (corpus.tokens.len + window_len - 1) / window_len;
    try model.runCalibration(collector, corpus.tokens, window_len);
    try collector.validate();
    return .{
        .corpus_hash = corpus.hash,
        .token_count = corpus.tokens.len,
        .calibration_windows = windows,
    };
}

fn quantizeHi4CalibratedLayerModel(
    allocator: std.mem.Allocator,
    tensor_allocator: std.mem.Allocator,
    name: []const u8,
    data: []const f32,
    rows: usize,
    cols: usize,
    collector: *const lfm3_feed.ActivationCollector,
    do_qad: bool,
    act_order: bool,
    damp: f64,
) !Hi4CalibratedLayer {
    const summary = try collector.summary(name);
    if (summary.cols != cols) return error.Hi4ActivationWidthMismatch;
    const mean = try collector.meanHessianAlloc(allocator, name);
    defer allocator.free(mean);
    const trace = summary.trace;
    const frob_sq = summary.frobenius * summary.frobenius;
    if (!std.math.isFinite(trace) or !std.math.isFinite(frob_sq)) {
        return error.InvalidCalibrationHessian;
    }
    const h_rot = try hi4_calib.rotateHessianF64(
        allocator,
        mean,
        cols,
        hi4.HI4_SEED_COL,
        0,
    );
    defer allocator.free(h_rot);

    const act = try collector.sample(name);
    if (act.cols != cols) return error.Hi4ActivationWidthMismatch;
    var act_q = try hi4_act_qad.quantizeActivationsHi4(
        allocator,
        act.data,
        act.rows,
        cols,
        hi4.HI4_GROUP,
        true,
    );
    defer act_q.deinit();

    const qopts = hi4_calib.QuantizeOptions{
        .group = hi4.HI4_GROUP,
        .gptq = true,
        .lwc = true,
        .qad = do_qad,
        .qad_refine_scales = do_qad,
        .damp = damp,
        .col_seed = hi4.HI4_SEED_COL,
        .col_off = 0,
        .act_order = act_order,
        .escape_cols = 0,
    };
    var tensor = try hi4_calib.quantizeMatrixWithHessian(
        tensor_allocator,
        data,
        rows,
        cols,
        h_rot,
        qopts,
    );
    errdefer tensor.deinit(tensor_allocator);
    return .{
        .tensor = tensor,
        .stat = .{
            .name = name,
            .samples = summary.samples,
            .cols = cols,
            .trace = trace,
            .mean_diag = summary.mean_diag,
            .frobenius = summary.frobenius,
        },
    };
}

fn hi4ExportOptions(
    qad: bool,
    calibrated: bool,
    corpus_hash: []const u8,
) hi4_act_qad.ExportOptions {
    return .{
        .group = hi4.HI4_GROUP,
        .gptq = true,
        .qad = qad,
        .act_order = true,
        .escape_rows_frac = 0.0,
        .escape_cols_frac = 0.0,
        .activation_qad = true,
        .activation_bits = .int4,
        .activation_symmetric = false,
        .calibrated = calibrated,
        .corpus_hash = corpus_hash,
        .damp = 0.01,
        .verify = true,
    };
}

fn hi4ActQadFields(
    allocator: std.mem.Allocator,
    fields: []const hi4.TensorField,
) ![]hi4_act_qad.TensorField {
    const out = try allocator.alloc(hi4_act_qad.TensorField, fields.len);
    errdefer allocator.free(out);
    for (fields, 0..) |field, i| {
        const dtype = try hi4_act_qad.FieldDType.fromSafetensorsName(
            field.dtype.safetensorsName(),
        );
        out[i] = .{
            .name = field.name,
            .dtype = dtype,
            .shape = field.shape,
            .data = field.data,
        };
    }
    return out;
}

fn hi4BoolText(value: bool) []const u8 {
    return if (value) "true" else "false";
}

fn hi4SafetensorsMetadata(
    corpus_hash: []const u8,
    group_str: []const u8,
    calibrated: bool,
    gptq: bool,
    act_order: bool,
    qad: bool,
    activation_qad: bool,
) [9]hi4_act_qad.SafetensorsMetadataEntry {
    return .{
        .{ .key = "format", .value = "pt" },
        .{ .key = "hi4_version", .value = hi4.HI4_VERSION },
        .{ .key = "calibrated", .value = hi4BoolText(calibrated) },
        .{ .key = "gptq", .value = hi4BoolText(gptq) },
        .{ .key = "act_order", .value = hi4BoolText(act_order) },
        .{ .key = "qad", .value = hi4BoolText(qad) },
        .{ .key = "activation_qad", .value = hi4BoolText(activation_qad) },
        .{ .key = "corpus_hash", .value = corpus_hash },
        .{ .key = "group_size", .value = group_str },
    };
}

fn hessianStatsJsonValue(
    allocator: std.mem.Allocator,
    stats: []const Hi4LayerHessianStat,
) !std.json.Value {
    var arr = std.json.Array.init(allocator);
    errdefer arr.deinit();
    for (stats) |stat| {
        var obj: std.json.ObjectMap = .empty;
        try obj.put(allocator, "name", .{ .string = stat.name });
        try obj.put(allocator, "samples", .{ .integer = @intCast(stat.samples) });
        try obj.put(allocator, "cols", .{ .integer = @intCast(stat.cols) });
        try obj.put(allocator, "trace", .{ .float = stat.trace });
        try obj.put(allocator, "mean_diag", .{ .float = stat.mean_diag });
        try obj.put(allocator, "frobenius", .{ .float = stat.frobenius });
        try obj.put(allocator, "damped_cholesky", .{ .bool = true });
        try arr.append(.{ .object = obj });
    }
    return .{ .array = arr };
}

fn enrichHi4Json(
    allocator: std.mem.Allocator,
    base_json: []const u8,
    act_order: bool,
    stats: []const Hi4LayerHessianStat,
    nest_in_quant_config: bool,
) ![]u8 {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var parsed = std.json.parseFromSlice(std.json.Value, a, base_json, .{}) catch
        return error.InvalidJson;
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidJson;
    const stats_val = try hessianStatsJsonValue(a, stats);
    if (nest_in_quant_config) {
        const qc = parsed.value.object.getPtr("quantization_config") orelse
            return error.InvalidJson;
        if (qc.* != .object) return error.InvalidJson;
        try qc.object.put(a, "act_order", .{ .bool = act_order });
        try qc.object.put(a, "hessian_stats", stats_val);
    } else {
        try parsed.value.object.put(a, "act_order", .{ .bool = act_order });
        try parsed.value.object.put(a, "hessian_stats", stats_val);
    }
    const body = try std.json.Stringify.valueAlloc(
        allocator,
        parsed.value,
        .{ .whitespace = .indent_2 },
    );
    errdefer allocator.free(body);
    const out = try allocator.alloc(u8, body.len + 1);
    @memcpy(out[0..body.len], body);
    out[body.len] = '\n';
    allocator.free(body);
    return out;
}

fn quantizeTensorHi4(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    tensor_name: []const u8,
    out_path: []const u8,
    opts: *const QuantOptions,
) !void {
    var calib = try loadHi4RawCalibration(allocator, io, opts);
    defer calib.deinit();

    var sf = try sfp.SafetensorsFile.open(allocator, io, path);
    defer sf.deinit();
    const meta = sf.get(tensor_name) orelse return error.TensorNotFound;
    if (meta.ndim != 2) return error.Expected2D;
    const rows = meta.shape[0];
    const cols = meta.shape[1];
    if (rows == 0 or cols == 0 or cols % hi4.HI4_ROT != 0)
        return error.InvalidMatrixShape;
    const n = std.math.mul(usize, rows, cols) catch return error.InvalidMatrixShape;
    const data = try readTensorF32(allocator, &sf, meta, n);
    defer allocator.free(data);

    const layer = try quantizeHi4CalibratedLayerRaw(
        allocator,
        allocator,
        tensor_name,
        data,
        rows,
        cols,
        calib.activation_bytes,
        opts.hi4_group_size,
        opts.hi4_had_block,
        opts.hi4_k_out orelse hi4.recommendedKOutForLayer(tensor_name),
        opts.hi4_use_asym_zp,
        opts.hi4_signrot,
        opts.hi4_qronos,
        opts.hi4_cd_passes,
        opts.qad,
        opts.hi4_damp,
    );
    var tensor = layer.tensor;
    defer tensor.deinit(allocator);
    var base: []const u8 = tensor_name;
    if (std.mem.endsWith(u8, base, ".weight")) base = base[0 .. base.len - ".weight".len];
    var field_set = try hi4.toTensorsHi4(allocator, &tensor, base);
    defer field_set.deinit();
    const act_fields = try hi4ActQadFields(allocator, field_set.fields);
    defer allocator.free(act_fields);
    var group_buf: [32]u8 = undefined;
    const group_str = try std.fmt.bufPrint(&group_buf, "{d}", .{opts.hi4_group_size});
    const metadata = hi4SafetensorsMetadata(
        calib.corpus_hash[0..],
        group_str,
        true,
        true,
        true,
        opts.qad,
        true,
    );
    try hi4_act_qad.writeTensorFieldsSafetensors(
        allocator,
        io,
        out_path,
        act_fields,
        &metadata,
    );
    std.debug.print("{s}: {d}x{d} -> {s} (hi4 calibrated midrise16, {d} fields, group {d})\n", .{
        tensor_name, rows, cols, out_path, field_set.fields.len, opts.hi4_group_size,
    });
}

fn quantizeModelHi4(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_st: []const u8,
    src_cfg: []const u8,
    out_st: []const u8,
    out_cfg: []const u8,
    opts: *const QuantOptions,
) !void {
    const start_ns = std.Io.Clock.awake.now(io).nanoseconds;
    var sf = try sfp.SafetensorsFile.open(allocator, io, src_st);
    defer sf.deinit();
    var collector = lfm3_feed.ActivationCollector.init(allocator);
    defer collector.deinit();
    for (sf.tensors) |*meta| {
        const floating = meta.dtype == .f32 or meta.dtype == .f16 or meta.dtype == .bf16;
        const hi4_meta = hi4.TensorMeta{
            .name = meta.name,
            .rank = meta.ndim,
            .rows = if (meta.ndim >= 1) meta.shape[0] else 0,
            .cols = if (meta.ndim >= 2) meta.shape[1] else 0,
            .is_floating = floating,
        };
        const skip = std.mem.indexOf(u8, meta.name, "embed_tokens") != null or
            std.mem.indexOf(u8, meta.name, "lm_head") != null or
            std.mem.indexOf(u8, meta.name, "norm") != null;
        if (skip or !hi4.isEligibleHi4Tensor(hi4_meta, null, null)) continue;
        if (meta.ndim < 2) return error.InvalidTensorShape;
        try collector.expectLayer(meta.name, meta.shape[1]);
    }
    if (collector.expectedCount() == 0) return error.NoEligibleWeights;
    const calib = try loadHi4ModelCalibration(allocator, io, src_st, src_cfg, opts, &collector);

    var all_fields = std.ArrayList(hi4.TensorField).empty;
    defer all_fields.deinit(allocator);
    var field_sets = std.ArrayList(hi4.TensorFieldSet).empty;
    defer {
        for (field_sets.items) |*fs| fs.deinit();
        field_sets.deinit(allocator);
    }
    var tensors = std.ArrayList(hi4.Hi4Tensor).empty;
    defer {
        for (tensors.items) |*t| t.deinit(allocator);
        tensors.deinit(allocator);
    }
    var hessian_stats = std.ArrayList(Hi4LayerHessianStat).empty;
    defer hessian_stats.deinit(allocator);
    var sqnr_samples = std.ArrayList(hi4_act_qad.SqnrSample).empty;
    defer sqnr_samples.deinit(allocator);

    const export_opts = hi4ExportOptions(opts.qad, true, calib.corpus_hash[0..]);
    const act_order_applied = export_opts.act_order and export_opts.gptq and export_opts.calibrated;
    var nq: usize = 0;
    var ncopy: usize = 0;
    var weights: u64 = 0;
    var qbytes: u64 = 0;

    for (sf.tensors) |*meta| {
        const floating = meta.dtype == .f32 or meta.dtype == .f16 or meta.dtype == .bf16;
        const hi4_meta = hi4.TensorMeta{
            .name = meta.name,
            .rank = meta.ndim,
            .rows = if (meta.ndim >= 1) meta.shape[0] else 0,
            .cols = if (meta.ndim >= 2) meta.shape[1] else 0,
            .is_floating = floating,
        };
        const skip = std.mem.indexOf(u8, meta.name, "embed_tokens") != null or
            std.mem.indexOf(u8, meta.name, "lm_head") != null or
            std.mem.indexOf(u8, meta.name, "norm") != null;
        if (skip or !hi4.isEligibleHi4Tensor(hi4_meta, null, null)) {
            const dtype = try hi4.FieldDType.fromSafetensorsName(meta.dtype.name());
            try all_fields.append(allocator, .{
                .name = meta.name,
                .dtype = dtype,
                .shape = meta.shapeSlice(),
                .data = sf.data(meta),
            });
            ncopy += 1;
            continue;
        }
        const rows = meta.shape[0];
        const cols = meta.shape[1];
        const n = std.math.mul(usize, rows, cols) catch return error.InvalidMatrixShape;
        const data = try readTensorF32(allocator, &sf, meta, n);
        defer allocator.free(data);

        const layer = try quantizeHi4CalibratedLayerModel(
            allocator,
            allocator,
            meta.name,
            data,
            rows,
            cols,
            &collector,
            opts.qad,
            true,
            0.01,
        );
        var tensor = layer.tensor;
        tensors.append(allocator, tensor) catch |err| {
            tensor.deinit(allocator);
            return err;
        };
        try hessian_stats.append(allocator, layer.stat);
        const tptr = &tensors.items[tensors.items.len - 1];

        if (sqnr_samples.items.len < 4) {
            const decoded = try hi4.dequantizeHi4Unrotated(allocator, tptr, true);
            defer allocator.free(decoded);
            try sqnr_samples.append(allocator, .{
                .name = meta.name,
                .db = try hi4_act_qad.sqnrDb(data, decoded),
            });
        }

        var base: []const u8 = meta.name;
        if (std.mem.endsWith(u8, base, ".weight")) base = base[0 .. base.len - ".weight".len];
        var field_set = try hi4.toTensorsHi4(allocator, tptr, base);
        field_sets.append(allocator, field_set) catch |err| {
            field_set.deinit();
            return err;
        };
        const stored = &field_sets.items[field_sets.items.len - 1];
        try all_fields.appendSlice(allocator, stored.fields);

        qbytes = try std.math.add(u64, qbytes, try hi4.tensorSetPayloadBytes(tptr));
        const tensor_weights = try std.math.mul(u64, @intCast(rows), @intCast(cols));
        weights = try std.math.add(u64, weights, tensor_weights);
        nq += 1;
        std.debug.print("quantized {s} [{d},{d}] (hi4 calibrated, {d} activation rows)\n", .{
            meta.name, rows, cols, hessian_stats.items[hessian_stats.items.len - 1].samples,
        });
    }

    const act_fields = try hi4ActQadFields(allocator, all_fields.items);
    defer allocator.free(act_fields);
    var group_buf: [32]u8 = undefined;
    const group_str = try std.fmt.bufPrint(&group_buf, "{d}", .{hi4.HI4_GROUP});
    const metadata = hi4SafetensorsMetadata(
        calib.corpus_hash[0..],
        group_str,
        export_opts.calibrated,
        export_opts.gptq,
        act_order_applied,
        export_opts.qad,
        export_opts.activation_qad,
    );
    var shard_plan: ?hi4_act_qad.ShardPlan = null;
    defer if (shard_plan) |*p| p.deinit();
    var shard_dir_owned: ?[]u8 = null;
    defer if (shard_dir_owned) |d| allocator.free(d);
    if (opts.shard_bytes) |budget_bytes| {
        const shard_dir = try shardOutputDir(allocator, out_st);
        shard_dir_owned = shard_dir;
        try std.Io.Dir.cwd().createDirPath(io, shard_dir);
        shard_plan = try hi4_act_qad.writeTensorFieldsSafetensorsSharded(
            allocator,
            io,
            shard_dir,
            act_fields,
            &metadata,
            budget_bytes,
        );
    } else {
        try hi4_act_qad.writeTensorFieldsSafetensors(
            allocator,
            io,
            out_st,
            act_fields,
            &metadata,
        );
    }

    const actual_bpw = hi4.actualBpw(qbytes, weights);
    var qcfg = try hi4_act_qad.buildQuantizationConfig(export_opts, actual_bpw);
    defer qcfg.deinit(allocator);
    const cfg_data = try std.Io.Dir.cwd().readFileAlloc(io, src_cfg, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(cfg_data);
    const merged_cfg_base = try hi4_act_qad.applyQuantizationConfigToConfigJson(
        allocator,
        cfg_data,
        qcfg,
    );
    defer allocator.free(merged_cfg_base);
    const merged_cfg = try enrichHi4Json(
        allocator,
        merged_cfg_base,
        act_order_applied,
        hessian_stats.items,
        true,
    );
    defer allocator.free(merged_cfg);
    try writeFileBytes(io, out_cfg, merged_cfg);

    const elapsed_s = @as(f64, @floatFromInt(std.Io.Clock.awake.now(io).nanoseconds - start_ns)) / 1_000_000_000.0;
    const samples: ?[]const hi4_act_qad.SqnrSample = if (sqnr_samples.items.len > 0)
        sqnr_samples.items
    else
        null;
    var report = try hi4_act_qad.buildExportReportWithOptions(
        allocator,
        export_opts,
        nq,
        ncopy,
        weights,
        qbytes,
        elapsed_s,
        samples,
    );
    defer report.deinit(allocator);
    const report_base = try hi4_act_qad.exportReportToJson(allocator, report);
    defer allocator.free(report_base);
    const report_json = try enrichHi4Json(
        allocator,
        report_base,
        act_order_applied,
        hessian_stats.items,
        false,
    );
    defer allocator.free(report_json);
    const cfg_dir = std.fs.path.dirname(out_cfg) orelse ".";
    const report_path = try std.fs.path.join(allocator, &.{ cfg_dir, hi4_act_qad.HI4_REPORT_FILENAME });
    defer allocator.free(report_path);
    try writeFileBytes(io, report_path, report_json);
    if (shard_plan) |plan| {
        std.debug.print("wrote {s} ({d} shards), {s}, and {s}: {d} quantized, {d} copied (hi4 calibrated)\n", .{
            shard_dir_owned.?, plan.shardCount(), out_cfg, report_path, nq, ncopy,
        });
    } else {
        std.debug.print("wrote {s}, {s}, and {s}: {d} quantized, {d} copied (hi4 calibrated)\n", .{
            out_st, out_cfg, report_path, nq, ncopy,
        });
    }
}

fn computeHessianInverseFromSamples(
    allocator: std.mem.Allocator,
    io: std.Io,
    sample_bytes: RawF32BytesConst,
    cols: usize,
) ![]f32 {
    if (cols == 0) return error.InvalidHessianShape;
    const row_bytes = std.math.mul(usize, cols, 4) catch return error.InvalidHessianShape;
    if (sample_bytes.len == 0 or sample_bytes.len % row_bytes != 0)
        return error.InvalidHessianSampleShape;
    const m = sample_bytes.len / row_bytes;
    if (m > std.math.maxInt(u32) or cols > std.math.maxInt(u32))
        return error.InvalidHessianShape;
    const h_count = std.math.mul(usize, cols, cols) catch return error.InvalidHessianShape;
    const x: []const f32 = std.mem.bytesAsSlice(f32, sample_bytes);
    const h = try allocator.alloc(f32, h_count);
    defer allocator.free(h);
    _ = try accumulateHessian(allocator, io, x, h, m, cols);
    return computeHessianInverseFromF32(allocator, h, cols);
}

const qadModelUsage =
    \\usage: hi2-zig qad-model <hi2v6_checkpoint_dir> <calibration_corpus> <out_dir> [options]
    \\  --steps N | --qad-steps N     QAD optimizer steps (default: 4)
    \\  --seq-len N                    calibration window length (default: 64)
    \\  --eval-seqs N                  held-out eval windows (default: 1)
    \\  --target-bpw F                 target bpw for LR selection (default: 2.75)
    \\  --lr-scale F                   explicit row-scale LR override
    \\  --lr-cb F                      LUT learning rate (default: 0.01)
    \\  --seed N                       deterministic seed (default: 0)
    \\  --bootstrap-samples N          gate bootstrap samples (default: 1000)
    \\  --bootstrap-block-tokens N     gate bootstrap block size (default: 64)
    \\  --bootstrap-seed N             gate bootstrap seed
    \\  --calib PATH                   additional/replacement calibration corpus path
    \\  --src DIR --dst DIR            explicit paths instead of positional arguments
    \\  --report PATH                  optional copy of the combined report
    \\  --help                         show this help
    \\
;

fn qadOptionValue(raw_args: []const []const u8, index: *usize, inline_value: ?[]const u8) ![]const u8 {
    if (inline_value) |v| {
        if (v.len == 0) return error.MissingOptionValue;
        return v;
    }
    if (index.* + 1 >= raw_args.len) return error.MissingOptionValue;
    index.* += 1;
    return raw_args[index.*];
}

fn runQadModelCli(allocator: std.mem.Allocator, io: std.Io, raw_args: []const []const u8) !void {
    var positionals = std.ArrayList([]const u8).empty;
    defer positionals.deinit(allocator);
    var calib_opts = std.ArrayList([]const u8).empty;
    defer calib_opts.deinit(allocator);
    var src_opt: ?[]const u8 = null;
    var dst_opt: ?[]const u8 = null;
    var report_opt: ?[]const u8 = null;
    var opts = port_pipeline.QadModelOptions{ .src = "", .dst = "", .calib = &.{} };

    var i: usize = 0;
    while (i < raw_args.len) : (i += 1) {
        const arg = raw_args[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            std.debug.print("{s}", .{qadModelUsage});
            return;
        }
        if (!std.mem.startsWith(u8, arg, "--")) {
            if (std.mem.eql(u8, arg, "-")) {
                try positionals.append(allocator, arg);
                continue;
            }
            try positionals.append(allocator, arg);
            continue;
        }
        var name = arg[2..];
        var inline_value: ?[]const u8 = null;
        if (std.mem.indexOfScalar(u8, name, '=')) |eq| {
            inline_value = name[eq + 1 ..];
            name = name[0..eq];
        }
        if (std.mem.eql(u8, name, "help")) {
            std.debug.print("{s}", .{qadModelUsage});
            return;
        } else if (std.mem.eql(u8, name, "steps") or
            std.mem.eql(u8, name, "qad-steps") or
            std.mem.eql(u8, name, "qad_steps"))
        {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.steps = std.fmt.parseInt(usize, v, 10) catch return error.InvalidQadSteps;
            if (opts.steps == 0) return error.InvalidQadSteps;
        } else if (std.mem.eql(u8, name, "seq-len") or
            std.mem.eql(u8, name, "seq_len") or
            std.mem.eql(u8, name, "qad-seq-len") or
            std.mem.eql(u8, name, "qad_seq_len") or
            std.mem.eql(u8, name, "window"))
        {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.seq_len = std.fmt.parseInt(usize, v, 10) catch return error.InvalidQadSeqLen;
            if (opts.seq_len < 2) return error.InvalidQadSeqLen;
        } else if (std.mem.eql(u8, name, "eval-seqs") or std.mem.eql(u8, name, "eval_seqs")) {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.eval_seqs = std.fmt.parseInt(usize, v, 10) catch return error.InvalidQadEvalSeqs;
            if (opts.eval_seqs == 0) return error.InvalidQadEvalSeqs;
        } else if (std.mem.eql(u8, name, "target-bpw") or
            std.mem.eql(u8, name, "target_bpw") or
            std.mem.eql(u8, name, "bpw"))
        {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.target_bpw = std.fmt.parseFloat(f64, v) catch return error.InvalidConfig;
        } else if (std.mem.eql(u8, name, "lr-scale") or
            std.mem.eql(u8, name, "lr_scale") or
            std.mem.eql(u8, name, "qad-lr-scale") or
            std.mem.eql(u8, name, "qad_lr_scale"))
        {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.lr_scale = std.fmt.parseFloat(f64, v) catch return error.InvalidConfig;
        } else if (std.mem.eql(u8, name, "lr-cb") or
            std.mem.eql(u8, name, "lr_cb") or
            std.mem.eql(u8, name, "qad-lr-cb") or
            std.mem.eql(u8, name, "qad_lr_cb"))
        {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.lr_cb = std.fmt.parseFloat(f64, v) catch return error.InvalidConfig;
        } else if (std.mem.eql(u8, name, "seed")) {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.seed = std.fmt.parseInt(u64, v, 10) catch return error.InvalidConfig;
        } else if (std.mem.eql(u8, name, "bootstrap-samples") or std.mem.eql(u8, name, "bootstrap_samples")) {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.bootstrap_samples = std.fmt.parseInt(usize, v, 10) catch return error.InvalidBootstrapOptions;
        } else if (std.mem.eql(u8, name, "bootstrap-block-tokens") or std.mem.eql(u8, name, "bootstrap_block_tokens")) {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.bootstrap_block_tokens = std.fmt.parseInt(usize, v, 10) catch return error.InvalidBootstrapOptions;
        } else if (std.mem.eql(u8, name, "bootstrap-seed") or std.mem.eql(u8, name, "bootstrap_seed")) {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            opts.bootstrap_seed = std.fmt.parseInt(u64, v, 10) catch return error.InvalidBootstrapOptions;
        } else if (std.mem.eql(u8, name, "calib") or std.mem.eql(u8, name, "calibration")) {
            const v = try qadOptionValue(raw_args, &i, inline_value);
            try calib_opts.append(allocator, v);
        } else if (std.mem.eql(u8, name, "src") or std.mem.eql(u8, name, "checkpoint")) {
            src_opt = try qadOptionValue(raw_args, &i, inline_value);
        } else if (std.mem.eql(u8, name, "dst") or std.mem.eql(u8, name, "out") or std.mem.eql(u8, name, "output")) {
            dst_opt = try qadOptionValue(raw_args, &i, inline_value);
        } else if (std.mem.eql(u8, name, "report")) {
            report_opt = try qadOptionValue(raw_args, &i, inline_value);
        } else {
            std.debug.print("qad-model error: unknown option --{s}\n{s}", .{ name, qadModelUsage });
            return error.UnknownQadModelOption;
        }
    }

    var pi: usize = 0;
    var src = src_opt;
    if (src == null and pi < positionals.items.len) {
        src = positionals.items[pi];
        pi += 1;
    }
    if (calib_opts.items.len == 0 and pi < positionals.items.len) {
        try calib_opts.append(allocator, positionals.items[pi]);
        pi += 1;
    }
    var dst = dst_opt;
    if (dst == null and pi < positionals.items.len) {
        dst = positionals.items[pi];
        pi += 1;
    }
    if (pi < positionals.items.len) return error.TooManyArgumentsForQadModel;
    if (src == null or dst == null) {
        std.debug.print("qad-model error: missing checkpoint/calibration/output paths\n{s}", .{qadModelUsage});
        return error.MissingQadModelArguments;
    }
    if (calib_opts.items.len == 0) {
        std.debug.print("qad-model error: calibration corpus is required\n{s}", .{qadModelUsage});
        return error.QadCalibrationRequired;
    }
    opts.src = src.?;
    opts.dst = dst.?;
    opts.calib = calib_opts.items;
    opts.report_path = report_opt;
    var report = try port_pipeline.runQadModel(allocator, io, &opts, null);
    defer report.deinit(allocator);
    const gate_pass = report.getBool("pass") orelse report.getBool("qad_gate_passed") orelse false;
    const layer_count = report.getInteger("layer_count") orelse 0;
    const calib_tokens = report.getInteger("calibration_tokens") orelse 0;
    std.debug.print("qad-model: wrote {s} (layers={d}, calibration_tokens={d}, gate_pass={})\n", .{
        opts.dst, layer_count, calib_tokens, gate_pass,
    });
}

fn nonTextConfigKey(key: []const u8) bool {
    const tokens = [_][]const u8{
        "engram",  "ngram",       "mtp",       "vision",       "visual",      "audio", "speech",
        "aligner", "image",       "projector", "multimodal",   "multi_modal", "dfly",  "dflash",
        "dspark",  "depthformer", "nextn",     "liquid_codec",
    };
    for (tokens) |token| {
        if (std.mem.indexOf(u8, key, token) != null) return true;
    }
    if (std.mem.indexOf(u8, key, "vit") != null) return true;
    return false;
}

fn sourceFieldIndicatesPackedSource(field: *const shards.SourceField) bool {
    if (std.mem.eql(u8, field.dtype, "F8_E4M3") or std.mem.eql(u8, field.dtype, "F8_E8M0")) return true;
    if (std.mem.eql(u8, field.dtype, "I8") or std.mem.eql(u8, field.dtype, "U8")) {
        return std.mem.endsWith(u8, field.name, ".weight") or std.mem.endsWith(u8, field.name, "_weight");
    }
    return false;
}

fn sourceFieldPacked(field: *const shards.SourceField) bool {
    const weight = std.mem.endsWith(u8, field.name, ".weight") or
        std.mem.endsWith(u8, field.name, "_weight");
    if (!weight) return false;
    return std.mem.eql(u8, field.dtype, "F8_E4M3") or
        std.mem.eql(u8, field.dtype, "I8") or
        std.mem.eql(u8, field.dtype, "U8");
}

fn probeSourceScale(
    reader: *const shards.SourceReader,
    candidate: []const u8,
    matches: *usize,
    found: *?*const shards.SourceField,
) void {
    const field = reader.getField(candidate) orelse return;
    matches.* += 1;
    if (found.* == null) found.* = field;
}

fn findSourceScaleCompanion(
    reader: *const shards.SourceReader,
    weight_name: []const u8,
    matches: *usize,
) !?*const shards.SourceField {
    matches.* = 0;
    var found: ?*const shards.SourceField = null;
    var buf: [512]u8 = undefined;
    if (std.mem.endsWith(u8, weight_name, ".weight")) {
        const base = weight_name[0 .. weight_name.len - ".weight".len];
        const suffixes = [_][]const u8{
            ".scale", ".weight_scale", ".weight_scale_inv", ".scale_inv", ".scales",
        };
        for (suffixes) |suffix| {
            const cand = std.fmt.bufPrint(&buf, "{s}{s}", .{ base, suffix }) catch return error.NameTooLong;
            probeSourceScale(reader, cand, matches, &found);
        }
    } else if (std.mem.endsWith(u8, weight_name, "_weight")) {
        const base = weight_name[0 .. weight_name.len - "_weight".len];
        const cand1 = std.fmt.bufPrint(&buf, "{s}_scale", .{weight_name}) catch return error.NameTooLong;
        probeSourceScale(reader, cand1, matches, &found);
        const cand2 = std.fmt.bufPrint(&buf, "{s}.scale", .{base}) catch return error.NameTooLong;
        probeSourceScale(reader, cand2, matches, &found);
        const cand3 = std.fmt.bufPrint(&buf, "{s}.weight_scale", .{base}) catch return error.NameTooLong;
        probeSourceScale(reader, cand3, matches, &found);
        const cand4 = std.fmt.bufPrint(&buf, "{s}_scale_inv", .{weight_name}) catch return error.NameTooLong;
        probeSourceScale(reader, cand4, matches, &found);
        const cand5 = std.fmt.bufPrint(&buf, "{s}.weight_scale_inv", .{base}) catch return error.NameTooLong;
        probeSourceScale(reader, cand5, matches, &found);
    }
    return found;
}

const DecodedSourceMatrix = struct {
    rows: usize,
    cols: usize,
    data: []f32,
};

fn decodeMxSourceFields(
    allocator: std.mem.Allocator,
    weight: *const shards.SourceField,
    weight_data: []const u8,
    scale: *const shards.SourceField,
    scale_data: []const u8,
) !DecodedSourceMatrix {
    if (weight.shape.len != 2) return error.InvalidMatrixShape;
    const scale_ok = std.mem.eql(u8, scale.dtype, "U8") or
        std.mem.eql(u8, scale.dtype, "I8") or
        std.mem.eql(u8, scale.dtype, "F8_E8M0");
    if (!scale_ok) return error.UnsupportedSourceDType;
    if (std.mem.eql(u8, weight.dtype, "F8_E4M3")) {
        const rows = weight.shape[0];
        const cols = weight.shape[1];
        const total = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
        const out = try allocator.alloc(f32, total);
        errdefer allocator.free(out);
        mx_decode.decodeMxfp8(out, weight_data, scale_data, weight.shape, scale.shape) catch |err| switch (err) {
            error.InvalidShape => return error.MxInvalidShape,
            error.InvalidScale => return error.MxInvalidScale,
            error.NaNScale => return error.MxNaNScale,
        };
        return .{ .rows = rows, .cols = cols, .data = out };
    }
    if (std.mem.eql(u8, weight.dtype, "I8") or std.mem.eql(u8, weight.dtype, "U8")) {
        const rows = weight.shape[0];
        const packed_cols = weight.shape[1];
        const cols = std.math.mul(usize, packed_cols, 2) catch return error.ShapeOverflow;
        const total = std.math.mul(usize, rows, cols) catch return error.ShapeOverflow;
        const out = try allocator.alloc(f32, total);
        errdefer allocator.free(out);
        mx_decode.decodeMxfp4(out, weight_data, scale_data, weight.shape, scale.shape) catch |err| switch (err) {
            error.InvalidShape => return error.MxInvalidShape,
            error.InvalidScale => return error.MxInvalidScale,
            error.NaNScale => return error.MxNaNScale,
        };
        return .{ .rows = rows, .cols = cols, .data = out };
    }
    return error.UnsupportedSourceDType;
}

fn sourceFieldToF32(
    allocator: std.mem.Allocator,
    field: *const shards.SourceField,
    data: []const u8,
) ![]f32 {
    if (field.shape.len != 2) return error.InvalidMatrixShape;
    const total = std.math.mul(usize, field.shape[0], field.shape[1]) catch return error.ShapeOverflow;
    const out = try allocator.alloc(f32, total);
    errdefer allocator.free(out);
    if (std.mem.eql(u8, field.dtype, "F32")) {
        if (data.len != total * 4) return error.InvalidTensorSize;
        for (0..total) |i| {
            out[i] = @bitCast(std.mem.readInt(u32, data[i * 4 ..][0..4], .little));
        }
    } else if (std.mem.eql(u8, field.dtype, "F16")) {
        if (data.len != total * 2) return error.InvalidTensorSize;
        for (0..total) |i| {
            const bits = std.mem.readInt(u16, data[i * 2 ..][0..2], .little);
            out[i] = @floatCast(@as(f16, @bitCast(bits)));
        }
    } else if (std.mem.eql(u8, field.dtype, "BF16")) {
        if (data.len != total * 2) return error.InvalidTensorSize;
        for (0..total) |i| {
            const bits = std.mem.readInt(u16, data[i * 2 ..][0..2], .little);
            out[i] = @bitCast(@as(u32, bits) << 16);
        }
    } else {
        return error.UnsupportedSourceDType;
    }
    return out;
}

fn isEightBitRole(name: []const u8) bool {
    if (port.mistral5_config.classifyTensor(name).role == .quant_plain8) return true;
    // Non-expert linear work stays at plain8: attention/MLA/indexer/compressor
    // and the always-active shared expert. Static tensors are already skipped.
    const needles = [_][]const u8{
        ".attn.",        ".attention.", "self_attn",
        "q_lora",        "kv_lora",     "q_proj",
        "k_proj",        "v_proj",      "o_proj",
        "kv_b_proj",     "q_a_proj",    "q_b_proj",
        "compressor",    "indexer",     "mla",
        "shared_expert", ".shared",
    };
    for (needles) |needle| {
        if (std.mem.indexOf(u8, name, needle) != null) return true;
    }
    return false;
}

fn cliMXSkipName(name: []const u8) bool {
    const m5 = port.mistral5_config;
    if (m5.shouldDropTensor(name) or m5.isMtpTensor(name) or m5.isVisionTensor(name)) return true;
    if (m5.classifyTensor(name).role == .static_bf16) return true;
    return std.mem.indexOf(u8, name, "embed_tokens") != null or
        std.mem.startsWith(u8, name, "tok_embeddings.") or
        std.mem.indexOf(u8, name, "lm_head") != null or
        std.mem.startsWith(u8, name, "output.") or
        std.mem.indexOf(u8, name, "norm") != null or
        std.mem.startsWith(u8, name, "embed.") or
        std.mem.startsWith(u8, name, "head.") or
        std.mem.startsWith(u8, name, "hc_") or
        std.mem.startsWith(u8, name, "image_") or
        std.mem.indexOf(u8, name, "engram") != null or
        std.mem.indexOf(u8, name, "vision.") != null or
        std.mem.indexOf(u8, name, "vit.") != null or
        std.mem.indexOf(u8, name, "aligner.") != null or
        std.mem.indexOf(u8, name, "mtp.") != null or
        std.mem.indexOf(u8, name, "router") != null or
        std.mem.endsWith(u8, name, ".gate.weight") or
        std.mem.indexOf(u8, name, ".ffn.gate.") != null or
        std.mem.indexOf(u8, name, "shared_expert_gate") != null or
        std.mem.indexOf(u8, name, "visual.") != null or
        std.mem.indexOf(u8, name, "vision_tower.") != null or
        std.mem.indexOf(u8, name, "dfly_layers.") != null or
        std.mem.indexOf(u8, name, "conv1d") != null or
        std.mem.indexOf(u8, name, ".w_beta.") != null or
        std.mem.indexOf(u8, name, ".w_decay.") != null or
        std.mem.indexOf(u8, name, ".decay.") != null or
        std.mem.indexOf(u8, name, "wide_residual_readout") != null or
        std.mem.indexOf(u8, name, "attention_connection.") != null or
        std.mem.indexOf(u8, name, "ffn_connection.") != null or
        std.mem.indexOf(u8, name, "shortcut_moe_") != null or
        std.mem.indexOf(u8, name, "weights_proj") != null or
        std.mem.indexOf(u8, name, "hyper_connection") != null or
        std.mem.indexOf(u8, name, "hc_head") != null or
        std.mem.indexOf(u8, name, ".ple.") != null or
        std.mem.endsWith(u8, name, ".bias");
}

const V62ConfigInfo = struct {
    format_version: []const u8,
    low_code: []const u8,
    high_code: []const u8,
    high_frac: f64,
    target_bpw: f64,
    actual_encoded_bpw: f64,
    encoded_high_fraction: f64,
    bpw_map: ?[]const u8 = null,
    extra_requires: []const []const u8 = &.{},
    quantized_tensors: usize,
    total_weights: u64,
    qad: bool,
    blk_k: u32,
    drop_active: bool = false,
    text_only: bool = false,
    exclude_tensors: ?[]const u8 = null,
    source_bytes_read: u64 = 0,
    source_metadata_bytes_read: u64 = 0,
    source_total_bytes_read: u64 = 0,
    output_bytes_written: u64 = 0,
    skipped_bytes: u64 = 0,
    skipped_tensors: u64 = 0,
    skipped_shards: u64 = 0,
};

fn jsonFloatNumber(a: std.mem.Allocator, value: f64) !std.json.Value {
    if (!std.math.isFinite(value)) return error.InvalidConfig;
    const text = try std.fmt.allocPrint(a, "{d:.9}", .{value});
    return .{ .number_string = text };
}

fn buildV62QuantConfig(a: std.mem.Allocator, info: V62ConfigInfo) !std.json.Value {
    var qcfg: std.json.ObjectMap = .empty;
    try qcfg.put(a, "quant_method", .{ .string = "hi2" });
    try qcfg.put(a, "format_version", .{ .string = info.format_version });
    try qcfg.put(a, "codebook", .{ .string = "u24_trellis" });
    try qcfg.put(a, "transform", .{ .string = "fwht_1d" });
    try qcfg.put(a, "activation_quant", .{ .string = "pertok_sym_int8" });
    try qcfg.put(a, "outer_svh", .{ .bool = true });
    try qcfg.put(a, "rot_in", .{ .integer = 128 });
    try qcfg.put(a, "rot_out", .{ .integer = 1 });
    try qcfg.put(a, "col_seed", .{ .integer = 305419896 });
    try qcfg.put(a, "row_seed", .{ .integer = 2654435769 });
    var tile_arr = std.json.Array.init(a);
    try tile_arr.append(.{ .integer = 16 });
    try tile_arr.append(.{ .integer = 16 });
    try qcfg.put(a, "tile", .{ .array = tile_arr });
    var req_names = std.ArrayList([]const u8).empty;
    try req_names.append(a, info.low_code);
    if (!std.mem.eql(u8, info.low_code, info.high_code)) try req_names.append(a, info.high_code);
    if (info.bpw_map) |map| {
        var lines = std.mem.splitScalar(u8, map, '\n');
        while (lines.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            const eq = std.mem.indexOfScalar(u8, line, '=') orelse continue;
            const bpw = std.fmt.parseFloat(f64, std.mem.trim(u8, line[eq + 1 ..], " \t")) catch continue;
            const plan = port_pipeline.selectV6CodePlan(bpw) catch return error.InvalidBpwMap;
            if (plan.low_id != plan.high_id) return error.UnsupportedFractionalBpw;
            for ([_][]const u8{ plan.low_code, plan.high_code }) |req_name| {
                var seen = false;
                for (req_names.items) |existing| {
                    if (std.mem.eql(u8, existing, req_name)) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) try req_names.append(a, req_name);
            }
        }
    }
    for (info.extra_requires) |req_name| {
        var seen = false;
        for (req_names.items) |existing| {
            if (std.mem.eql(u8, existing, req_name)) {
                seen = true;
                break;
            }
        }
        if (!seen) try req_names.append(a, req_name);
    }
    var req_arr = std.json.Array.init(a);
    for (req_names.items) |req_name| try req_arr.append(.{ .string = req_name });
    try qcfg.put(a, "requires", .{ .array = req_arr });
    try qcfg.put(a, "low_code", .{ .string = info.low_code });
    try qcfg.put(a, "high_code", .{ .string = info.high_code });
    try qcfg.put(a, "high_frac", try jsonFloatNumber(a, info.high_frac));
    if (info.bpw_map) |map| try qcfg.put(a, "bpw_map", .{ .string = map });
    try qcfg.put(a, "target_bpw", try jsonFloatNumber(a, info.target_bpw));
    try qcfg.put(a, "actual_encoded_bpw", try jsonFloatNumber(a, info.actual_encoded_bpw));
    try qcfg.put(a, "actual_bpw", try jsonFloatNumber(a, info.actual_encoded_bpw));
    try qcfg.put(a, "encoded_high_fraction", try jsonFloatNumber(a, info.encoded_high_fraction));
    try qcfg.put(a, "quantized_tensors", .{ .integer = @intCast(info.quantized_tensors) });
    try qcfg.put(a, "tensor_count", .{ .integer = @intCast(info.quantized_tensors) });
    try qcfg.put(a, "weights", .{ .integer = @intCast(info.total_weights) });
    try qcfg.put(a, "rounding", .{ .string = "nearest" });
    try qcfg.put(a, "qad", .{ .bool = info.qad });
    try qcfg.put(a, "tile_alloc", .{ .string = "error_v1" });
    if (info.blk_k != 0) try qcfg.put(a, "blk_k", .{ .integer = @intCast(info.blk_k) });
    if (info.drop_active) {
        try qcfg.put(a, "text_only", .{ .bool = info.text_only });
        if (info.exclude_tensors) |pat| {
            try qcfg.put(a, "exclude_tensors", .{ .string = pat });
        }
        try qcfg.put(a, "source_bytes_read", .{ .integer = @intCast(info.source_bytes_read) });
        try qcfg.put(a, "source_metadata_bytes_read", .{ .integer = @intCast(info.source_metadata_bytes_read) });
        try qcfg.put(a, "source_total_bytes_read", .{ .integer = @intCast(info.source_total_bytes_read) });
        try qcfg.put(a, "output_bytes_written", .{ .integer = @intCast(info.output_bytes_written) });
        try qcfg.put(a, "skipped_bytes", .{ .integer = @intCast(info.skipped_bytes) });
        try qcfg.put(a, "skipped_tensors", .{ .integer = @intCast(info.skipped_tensors) });
        try qcfg.put(a, "skipped_shards", .{ .integer = @intCast(info.skipped_shards) });
    }
    return .{ .object = qcfg };
}

fn packedDecodedShape(field: *const shards.SourceField) ?struct { rows: usize, cols: usize } {
    if (field.shape.len != 2) return null;
    if (std.mem.eql(u8, field.dtype, "F8_E4M3")) {
        return .{ .rows = field.shape[0], .cols = field.shape[1] };
    }
    if (std.mem.eql(u8, field.dtype, "I8") or std.mem.eql(u8, field.dtype, "U8")) {
        const cols = std.math.mul(usize, field.shape[1], 2) catch return null;
        return .{ .rows = field.shape[0], .cols = cols };
    }
    return null;
}

fn measureModelQuantWeights(reader: *const shards.SourceReader, use_source_packed: bool) !u64 {
    var total: u64 = 0;
    if (use_source_packed) {
        for (reader.names()) |name| {
            const field = reader.getField(name) orelse continue;
            const weight_suffix = std.mem.endsWith(u8, name, ".weight") or std.mem.endsWith(u8, name, "_weight");
            if (weight_suffix and sourceFieldPacked(field)) {
                if (cliMXSkipName(name) or std.mem.endsWith(u8, name, "_weight")) continue;
                if (!std.mem.endsWith(u8, name, ".weight")) continue;
                const shape = packedDecodedShape(field) orelse continue;
                if (shape.rows % 16 == 0 and shape.cols % 128 == 0) {
                    const elems = std.math.mul(u64, @intCast(shape.rows), @intCast(shape.cols)) catch
                        return error.ShapeOverflow;
                    total = std.math.add(u64, total, elems) catch return error.TotalSizeOverflow;
                }
                continue;
            }
            if (weight_suffix and
                (std.mem.eql(u8, field.dtype, "F32") or
                    std.mem.eql(u8, field.dtype, "F16") or
                    std.mem.eql(u8, field.dtype, "BF16")))
            {
                if (std.mem.endsWith(u8, name, ".weight") and !cliMXSkipName(name) and
                    field.shape.len == 2 and
                    field.shape[0] % 16 == 0 and field.shape[1] % 128 == 0)
                {
                    const elems = std.math.mul(u64, @intCast(field.shape[0]), @intCast(field.shape[1])) catch
                        return error.ShapeOverflow;
                    total = std.math.add(u64, total, elems) catch return error.TotalSizeOverflow;
                }
            }
        }
    } else {
        for (reader.fields) |*field| {
            const name = field.name;
            const is_weight = std.mem.endsWith(u8, name, ".weight");
            const skip = cliMXSkipName(name);
            const can = is_weight and !skip and field.shape.len == 2 and
                field.shape[0] % 16 == 0 and field.shape[1] % 128 == 0 and
                (std.mem.eql(u8, field.dtype, "F32") or
                    std.mem.eql(u8, field.dtype, "F16") or
                    std.mem.eql(u8, field.dtype, "BF16"));
            if (!can) continue;
            const elems = std.math.mul(u64, @intCast(field.shape[0]), @intCast(field.shape[1])) catch
                return error.ShapeOverflow;
            total = std.math.add(u64, total, elems) catch return error.TotalSizeOverflow;
        }
    }
    return total;
}

const Mutex = struct {
    locked: std.atomic.Value(bool) = .init(false),

    fn lock(self: *Mutex) void {
        while (self.locked.swap(true, .acquire)) {
            while (self.locked.load(.monotonic)) {
                std.Thread.yield() catch {};
            }
        }
    }

    fn unlock(self: *Mutex) void {
        self.locked.store(false, .release);
    }
};

const MatrixEncodePlan = struct {
    single_cid: ?u8,
    low_cid: u8,
    high_cid: u8,
    strip_ids: ?[]u8 = null,

    fn deinit(self: *MatrixEncodePlan, alloc: std.mem.Allocator) void {
        if (self.strip_ids) |s| alloc.free(s);
        self.* = undefined;
    }
};

fn workerCodecContext(worker: *KfdBatchRuntime, low_cid: u8, high_cid: u8) q.CodecContext {
    const enc = worker.encoder();
    return .{
        .low_cid = low_cid,
        .high_cid = high_cid,
        .low_batch = if (kfdKernelSupports(low_cid)) enc else null,
        .high_batch = if (kfdKernelSupports(high_cid)) enc else null,
        .any_batch = enc,
    };
}

fn encodeMatrixWithPlan(
    alloc: std.mem.Allocator,
    io: std.Io,
    rows: usize,
    cols: usize,
    data: []const f32,
    plan: *const MatrixEncodePlan,
    base_codec_ctx: q.CodecContext,
    blk_k: u32,
    do_qad: bool,
    hessian_accumulate: bool,
    hess_bytes: ?RawF32BytesConst,
    hess_hinv: *?[]f32,
    hess_hinv_cols: *usize,
    hess_mu: ?*Mutex,
) !q.MatrixEncoded {
    var codec_ctx = base_codec_ctx;
    codec_ctx.low_cid = plan.low_cid;
    codec_ctx.high_cid = plan.high_cid;
    codec_ctx.low_batch = base_codec_ctx.batchFor(plan.low_cid);
    codec_ctx.high_batch = base_codec_ctx.batchFor(plan.high_cid);

    var enc_owned = true;
    var enc = if (plan.single_cid) |cid| blk: {
        if (hess_bytes) |hb| {
            var local_hinv: ?[]f32 = null;
            defer if (local_hinv) |lh| alloc.free(lh);
            const hinv_slice: []const f32 = if (hess_mu) |mu| h_blk: {
                mu.lock();
                defer mu.unlock();
                if (hess_hinv.* == null or hess_hinv_cols.* != cols) {
                    if (hess_hinv.*) |old| {
                        alloc.free(old);
                        hess_hinv.* = null;
                    }
                    if (!hessian_accumulate and hb.len != cols * cols * 4) {
                        return error.InvalidModelHessianShapeForHessianOption;
                    }
                    hess_hinv.* = if (hessian_accumulate)
                        try computeHessianInverseFromSamples(alloc, io, hb, cols)
                    else
                        try computeHessianInverse(alloc, hb, cols);
                    hess_hinv_cols.* = cols;
                }
                local_hinv = try alloc.dupe(f32, hess_hinv.*.?);
                break :h_blk local_hinv.?;
            } else h_blk: {
                if (!hessian_accumulate and hb.len != cols * cols * 4) {
                    return error.InvalidModelHessianShapeForHessianOption;
                }
                if (hess_hinv.* == null or hess_hinv_cols.* != cols) {
                    if (hess_hinv.*) |old| {
                        alloc.free(old);
                        hess_hinv.* = null;
                    }
                    hess_hinv.* = if (hessian_accumulate)
                        try computeHessianInverseFromSamples(alloc, io, hb, cols)
                    else
                        try computeHessianInverse(alloc, hb, cols);
                    hess_hinv_cols.* = cols;
                }
                break :h_blk hess_hinv.*.?;
            };
            break :blk try encodeMatrixGptqForCodec(
                alloc,
                cid,
                rows,
                cols,
                data,
                hinv_slice,
                codec_ctx.batchFor(cid),
            );
        }
        break :blk try encodeMatrixBlkForCodec(
            alloc,
            cid,
            rows,
            cols,
            data,
            blk_k,
            codec_ctx.batchFor(cid),
        );
    } else blk: {
        if (hess_bytes != null) return error.MixedCodePlanUnsupportedWithHessian;
        break :blk try q.encodeMatrixBlkWithPlan(
            alloc,
            codec_ctx,
            rows,
            cols,
            data,
            blk_k,
            plan.strip_ids.?,
        );
    };
    errdefer if (enc_owned) enc.deinit(alloc);
    if (do_qad) {
        if (plan.single_cid) |cid| {
            try qadRefineRowScalesForCodec(alloc, cid, rows, cols, data, &enc);
        } else {
            try q.qadRefineRowScalesPlan(alloc, rows, cols, data, &enc);
        }
    }
    enc_owned = false;
    return enc;
}

fn isFloatSourceDType(dtype_name: []const u8) bool {
    return std.mem.eql(u8, dtype_name, "F32") or
        std.mem.eql(u8, dtype_name, "F16") or
        std.mem.eql(u8, dtype_name, "BF16");
}

fn isEmbedWeightName(name: []const u8) bool {
    return std.mem.eql(u8, name, "tok_embeddings.weight") or
        std.mem.eql(u8, name, "model.embed_tokens.weight") or
        std.mem.endsWith(u8, name, ".embed_tokens.weight");
}

fn isVocabHeadWeightName(name: []const u8) bool {
    return std.mem.eql(u8, name, "output.weight") or
        std.mem.eql(u8, name, "lm_head.weight") or
        std.mem.endsWith(u8, name, ".lm_head.weight");
}

fn stripWeightSuffix(name: []const u8) []const u8 {
    if (std.mem.endsWith(u8, name, ".weight")) return name[0 .. name.len - ".weight".len];
    return name;
}

fn loadOrDefaultVocabScores(
    allocator: std.mem.Allocator,
    io: std.Io,
    freq_path_opt: ?[]const u8,
    vocab_size: usize,
) ![]f32 {
    const scores = try allocator.alloc(f32, vocab_size);
    errdefer allocator.free(scores);

    if (freq_path_opt) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024));
        defer allocator.free(bytes);
        if (bytes.len == vocab_size * 4) {
            for (0..vocab_size) |vid| {
                const bits = std.mem.readInt(u32, bytes[vid * 4 ..][0..4], .little);
                scores[vid] = @bitCast(bits);
            }
            return scores;
        }
        const trimmed = std.mem.trim(u8, bytes, " \t\r\n");
        if (trimmed.len > 0 and trimmed[0] == '[') {
            var arena = std.heap.ArenaAllocator.init(allocator);
            defer arena.deinit();
            const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena.allocator(), trimmed, .{}) catch
                return error.InvalidVocabFreqFile;
            if (parsed != .array or parsed.array.items.len != vocab_size) return error.InvalidVocabFreqFile;
            for (parsed.array.items, 0..) |item, vid| {
                scores[vid] = switch (item) {
                    .float => |v| @floatCast(v),
                    .integer => |v| @floatFromInt(v),
                    else => return error.InvalidVocabFreqFile,
                };
            }
            return scores;
        }
        @memset(scores, 0.0);
        var line_idx: usize = 0;
        var lines = std.mem.splitScalar(u8, trimmed, '\n');
        while (lines.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            var toks = std.mem.tokenizeAny(u8, line, " \t,");
            const first = toks.next() orelse continue;
            if (toks.next()) |second| {
                const vid = std.fmt.parseInt(usize, first, 10) catch return error.InvalidVocabFreqFile;
                const sc = std.fmt.parseFloat(f32, second) catch return error.InvalidVocabFreqFile;
                if (vid >= vocab_size) return error.InvalidVocabFreqFile;
                scores[vid] = sc;
            } else {
                if (line_idx >= vocab_size) return error.InvalidVocabFreqFile;
                scores[line_idx] = std.fmt.parseFloat(f32, first) catch return error.InvalidVocabFreqFile;
                line_idx += 1;
            }
        }
        return scores;
    }

    // Tekken / BPE fallback: special tokens (< 1000) stay in top plain8 bucket,
    // remaining token IDs ordered monotonically by descending priority (lower ID = higher rank).
    for (0..vocab_size) |vid| {
        if (vocab_size > 2000 and vid < 1000) {
            scores[vid] = @as(f32, @floatFromInt(vocab_size)) + @as(f32, @floatFromInt(1000 - vid));
        } else {
            scores[vid] = @as(f32, @floatFromInt(vocab_size - vid));
        }
    }
    return scores;
}

const QuantModelBuildCtx = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    low_cid: u8,
    high_cid: u8,
    high_frac: f64,
    profile: bool = false,
    bpw_plan_map: ?*const std.StringHashMap(MapCodecPlan) = null,
    eight_cid: ?u8 = null,
    eight_bit_roles: bool = false,
    m5_cfg: ?*const port.mistral5_config.Config = null,
    m5_profile: port.mistral5_config.PlanProfile = .v390_baseline,
    embed_row_i8: bool = false,
    vocab_head: bool = false,
    vocab_freq_path: ?[]const u8 = null,
    quant_mtp: bool = false,
    used_cids: [256]bool = @splat(false),
    codec_ctx: q.CodecContext,
    blk_k: u32,
    do_qad: bool,
    hessian_accumulate: bool,
    hess_bytes: ?RawF32BytesConst,
    remaining_high_weight: f64 = 0.0,
    total_quant_weights: u64 = 0,
    total_code_words: u64 = 0,
    high_weight: u64 = 0,
    hess_hinv: *?[]f32,
    hess_hinv_cols: *usize,
    fields: *std.ArrayList(sw.Field),
    mtp_fields: *std.ArrayList(sw.Field),
    encoded: *std.ArrayList(q.MatrixEncoded),
    owned_names: *std.ArrayList([]u8),
    owned_raw_data: *std.ArrayList([]u8),
    shape_ptrs: *std.ArrayList(*[3]usize),
    nq: usize = 0,
    ncopy: usize = 0,

    fn isSpecialExportWeight(self: *const QuantModelBuildCtx, name: []const u8) bool {
        return (self.embed_row_i8 and isEmbedWeightName(name)) or
            (self.vocab_head and isVocabHeadWeightName(name));
    }

    fn shouldQuantizeMtpWeight(self: *const QuantModelBuildCtx, name: []const u8) bool {
        return self.quant_mtp and port.mistral5_config.codecForMtpTensor(name, true) != null;
    }

    fn shouldSkipMatrixName(self: *const QuantModelBuildCtx, name: []const u8) bool {
        if (self.isSpecialExportWeight(name)) return true;
        if (self.shouldQuantizeMtpWeight(name)) return false;
        return cliMXSkipName(name);
    }

    fn planMatrixEncode(self: *QuantModelBuildCtx, name: []const u8, rows: usize, cols: usize) !MatrixEncodePlan {
        const n_rt = rows / 16;
        const mapped_plan: ?MapCodecPlan = if (self.bpw_plan_map) |m| m.get(name) else null;
        const m5_mtp_cid: ?u8 = if (mapped_plan == null and self.quant_mtp)
            port.mistral5_config.codecForMtpTensor(name, true)
        else
            null;
        const m5_role_cid: ?u8 = if (mapped_plan == null and m5_mtp_cid == null and self.m5_profile == .option_c4) blk: {
            if (self.m5_cfg) |cfg| {
                break :blk port.mistral5_config.codecForTensorWithConfig(cfg, name, .option_c4);
            }
            break :blk null;
        } else null;
        const role_cid: ?u8 = if (mapped_plan == null and m5_mtp_cid == null and m5_role_cid == null and
            self.eight_bit_roles and isEightBitRole(name))
            self.eight_cid
        else
            null;
        const fixed_cid: ?u8 = m5_mtp_cid orelse m5_role_cid orelse role_cid;
        const plan_low_cid: u8 = if (mapped_plan) |p| p.low_id else if (fixed_cid) |fc| fc else self.low_cid;
        const plan_high_cid: u8 = if (mapped_plan) |p| p.high_id else if (fixed_cid) |fc| fc else self.high_cid;
        const map_mixed = mapped_plan != null and mapped_plan.?.low_id != mapped_plan.?.high_id and
            mapped_plan.?.high_frac > 0.0 and mapped_plan.?.high_frac < 1.0;
        const allow_global_mixed = !(self.m5_cfg != null and self.m5_profile == .option_c4);
        const global_mixed = allow_global_mixed and fixed_cid == null and mapped_plan == null and
            self.low_cid != self.high_cid and self.high_frac > 0.0 and self.high_frac < 1.0;

        var strip_ids: ?[]u8 = null;
        errdefer if (strip_ids) |s| self.alloc.free(s);
        var single_cid: ?u8 = null;
        if (map_mixed) {
            const ids = try self.alloc.alloc(u8, n_rt);
            strip_ids = ids;
            @memset(ids, mapped_plan.?.low_id);
            var n_high: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(n_rt)) * mapped_plan.?.high_frac + 0.5));
            if (n_high > n_rt) n_high = n_rt;
            for (0..n_high) |i| ids[i] = mapped_plan.?.high_id;
            if (n_high == 0) single_cid = mapped_plan.?.low_id;
            if (n_high == n_rt) single_cid = mapped_plan.?.high_id;
        } else if (global_mixed) {
            const ids = try self.alloc.alloc(u8, n_rt);
            strip_ids = ids;
            @memset(ids, self.low_cid);
            const tensor_weight: f64 = @floatFromInt(rows * cols);
            const strip_weight: f64 = @floatFromInt(16 * cols);
            const weight_eps = @max(1e-6, tensor_weight * 1e-9);
            if (self.remaining_high_weight + weight_eps >= tensor_weight) {
                @memset(ids, self.high_cid);
                self.remaining_high_weight -= tensor_weight;
                if (self.remaining_high_weight < 0.0) self.remaining_high_weight = 0.0;
            } else if (self.remaining_high_weight > 0.0) {
                const raw = self.remaining_high_weight / strip_weight;
                if (raw >= 0.5) {
                    var n_high: usize = @intFromFloat(@floor(raw + 0.5));
                    if (n_high > n_rt) n_high = n_rt;
                    for (0..n_high) |i| ids[i] = self.high_cid;
                    self.remaining_high_weight -= @as(f64, @floatFromInt(n_high)) * strip_weight;
                    if (self.remaining_high_weight < 0.0) self.remaining_high_weight = 0.0;
                }
            }
            var uniform = true;
            for (ids[1..]) |cid| {
                if (cid != ids[0]) {
                    uniform = false;
                    break;
                }
            }
            if (uniform) single_cid = ids[0];
        } else {
            single_cid = if (mapped_plan) |p| p.low_id else fixed_cid orelse
                if (self.high_frac >= 1.0) self.high_cid else self.low_cid;
        }
        if (single_cid != null and strip_ids != null) {
            self.alloc.free(strip_ids.?);
            strip_ids = null;
        }
        return .{
            .single_cid = single_cid,
            .low_cid = plan_low_cid,
            .high_cid = plan_high_cid,
            .strip_ids = strip_ids,
        };
    }

    fn commitEncodedMatrix(
        self: *QuantModelBuildCtx,
        name: []const u8,
        rows: usize,
        cols: usize,
        enc_in: q.MatrixEncoded,
        profile_t0: i128,
    ) !void {
        var enc = enc_in;
        var enc_owned = true;
        errdefer if (enc_owned) enc.deinit(self.alloc);

        self.total_quant_weights += @intCast(rows * cols);
        self.total_code_words += @intCast(enc.codes.len);
        for (enc.tile_code_id) |cid| self.used_cids[cid] = true;
        if (self.low_cid != self.high_cid) {
            const strip_w: u64 = @intCast(16 * cols);
            for (enc.tile_code_id) |cid| {
                if (cid == self.high_cid) self.high_weight += strip_w;
            }
        }
        try self.encoded.append(self.alloc, enc);
        enc_owned = false;
        const base = stripWeightSuffix(name);
        const names = [3][]u8{
            try std.fmt.allocPrint(self.alloc, "{s}.hi2v6_codes", .{base}),
            try std.fmt.allocPrint(self.alloc, "{s}.hi2v6_tile_code_id", .{base}),
            try std.fmt.allocPrint(self.alloc, "{s}.hi2v6_row_scale", .{base}),
        };
        for (names) |nm| try self.owned_names.append(self.alloc, nm);
        const dims = try self.alloc.create([3]usize);
        dims.* = .{ enc.codes.len, enc.tile_code_id.len, enc.row_scale.len };
        try self.shape_ptrs.append(self.alloc, dims);
        const target_fields = if (port.mistral5_config.isMtpTensor(name)) self.mtp_fields else self.fields;
        try target_fields.append(self.alloc, .{ .name = names[0], .dtype = "I32", .shape = dims[0..1], .data = std.mem.sliceAsBytes(enc.codes) });
        try target_fields.append(self.alloc, .{ .name = names[1], .dtype = "U8", .shape = dims[1..2], .data = enc.tile_code_id });
        try target_fields.append(self.alloc, .{ .name = names[2], .dtype = "F32", .shape = dims[2..3], .data = std.mem.sliceAsBytes(enc.row_scale) });
        if (enc.blk_scale) |bs| {
            const bn = try std.fmt.allocPrint(self.alloc, "{s}.hi2v6_blk_scale", .{base});
            try self.owned_names.append(self.alloc, bn);
            const bshape = try self.alloc.create([3]usize);
            bshape.* = .{ rows, bs.len / rows, 0 };
            try self.shape_ptrs.append(self.alloc, bshape);
            try target_fields.append(self.alloc, .{ .name = bn, .dtype = "F16", .shape = bshape[0..2], .data = std.mem.sliceAsBytes(bs) });
        }
        self.nq += 1;
        std.debug.print("quantized {s} [{d},{d}]\n", .{ name, rows, cols });
        if (self.profile) {
            const elapsed_ns = std.Io.Timestamp.now(self.io, .awake).nanoseconds - profile_t0;
            std.debug.print("ptq-profile encode {s} ns={d} rows={d} cols={d}\n", .{ name, elapsed_ns, rows, cols });
        }
    }

    fn exportEmbedRowI8(
        self: *QuantModelBuildCtx,
        name: []const u8,
        field: *const shards.SourceField,
        weight_bytes: []const u8,
    ) !void {
        const rows = field.shape[0];
        const cols = field.shape[1];
        const f32_data = try sourceFieldToF32(self.alloc, field, weight_bytes);
        defer self.alloc.free(f32_data);

        var table = try port.v5.quantizeRowTableInt8(self.alloc, f32_data, rows, cols);
        defer table.deinit(self.alloc);

        const base = if (!port.mistral5_config.isMtpTensor(name) and isEmbedWeightName(name))
            "tok_embeddings"
        else
            stripWeightSuffix(name);
        const i8_name = try std.fmt.allocPrint(self.alloc, "{s}.hi2v5_row_i8", .{base});
        try self.owned_names.append(self.alloc, i8_name);
        const sc_name = try std.fmt.allocPrint(self.alloc, "{s}.hi2v5_row_scale", .{base});
        try self.owned_names.append(self.alloc, sc_name);

        const i8_bytes = try self.alloc.dupe(u8, std.mem.sliceAsBytes(table.row_i8.?));
        try self.owned_raw_data.append(self.alloc, i8_bytes);
        const sc_bytes = try self.alloc.dupe(u8, std.mem.sliceAsBytes(table.row_scale_f16.?));
        try self.owned_raw_data.append(self.alloc, sc_bytes);

        const dims = try self.alloc.create([3]usize);
        dims.* = .{ rows, cols, rows };
        try self.shape_ptrs.append(self.alloc, dims);

        const target_fields = if (port.mistral5_config.isMtpTensor(name)) self.mtp_fields else self.fields;
        try target_fields.append(self.alloc, .{ .name = i8_name, .dtype = "I8", .shape = dims[0..2], .data = i8_bytes });
        try target_fields.append(self.alloc, .{ .name = sc_name, .dtype = "F16", .shape = dims[2..3], .data = sc_bytes });
        if (!port.mistral5_config.isMtpTensor(name)) self.ncopy += 2;
        std.debug.print("quantized {s} [{d},{d}] (hi2v5_row_i8)\n", .{ name, rows, cols });
    }

    fn exportVocabHead(
        self: *QuantModelBuildCtx,
        name: []const u8,
        field: *const shards.SourceField,
        weight_bytes: []const u8,
    ) !void {
        const rows = field.shape[0];
        const cols = field.shape[1];
        if (rows == 0 or cols == 0 or cols % 128 != 0) return error.InvalidMatrixShape;
        const vocab_u32 = std.math.cast(u32, rows) orelse return error.InvalidMatrixShape;

        const f32_data = try sourceFieldToF32(self.alloc, field, weight_bytes);
        defer self.alloc.free(f32_data);

        const scores = try loadOrDefaultVocabScores(self.alloc, self.io, self.vocab_freq_path, rows);
        defer self.alloc.free(scores);

        const buckets = vocab_head.defaultVocabBuckets();
        var part = try vocab_head.partitionVocabByFrequency(self.alloc, vocab_u32, scores, &buckets);
        defer part.deinit();

        const r_total: usize = part.total_padded;
        const n_rt_total: usize = r_total / 16;

        var codes_all = std.ArrayList(u32).empty;
        defer codes_all.deinit(self.alloc);
        const tile_ids_all = try self.alloc.alloc(u8, n_rt_total);
        defer self.alloc.free(tile_ids_all);
        const row_scale_all = try self.alloc.alloc(f32, r_total);
        defer self.alloc.free(row_scale_all);
        var rt_cursor: usize = 0;

        for (part.classes) |pc| {
            const r_pad: usize = pc.n_rows_padded;
            const r_valid: usize = pc.n_rows_valid;
            const class_f32 = try self.alloc.alloc(f32, r_pad * cols);
            defer self.alloc.free(class_f32);
            @memset(class_f32, 0.0);
            for (0..r_valid) |r| {
                const vid: usize = part.row_ids[pc.stage_off + r];
                @memcpy(class_f32[r * cols ..][0..cols], f32_data[vid * cols ..][0..cols]);
            }

            const max_chunk_rows: usize = 4096;
            const batch = self.codec_ctx.batchFor(pc.code_id);
            self.used_cids[pc.code_id] = true;
            var row_off: usize = 0;
            while (row_off < r_pad) {
                const r_chunk = @min(max_chunk_rows, r_pad - row_off);
                const chunk_data = class_f32[row_off * cols ..][0 .. r_chunk * cols];
                var enc = try encodeMatrixBlkForCodec(
                    self.alloc,
                    pc.code_id,
                    r_chunk,
                    cols,
                    chunk_data,
                    0,
                    batch,
                );
                defer enc.deinit(self.alloc);
                if (self.do_qad) {
                    try qadRefineRowScalesForCodec(self.alloc, pc.code_id, r_chunk, cols, chunk_data, &enc);
                }

                try codes_all.appendSlice(self.alloc, enc.codes);
                const chunk_rt = r_chunk / 16;
                @memcpy(tile_ids_all[rt_cursor .. rt_cursor + chunk_rt], enc.tile_code_id);
                rt_cursor += chunk_rt;
                for (0..r_chunk) |r| {
                    const sc = enc.row_scale[r];
                    row_scale_all[pc.stage_off + row_off + r] = if (sc > 0.0 and std.math.isFinite(sc)) sc else 1.0;
                }
                row_off += r_chunk;
            }
        }
        std.debug.assert(rt_cursor == n_rt_total);

        const base = if (!port.mistral5_config.isMtpTensor(name) and isVocabHeadWeightName(name))
            "output"
        else
            stripWeightSuffix(name);
        const n_kt: usize = cols / v6.TILE_W_V6;
        const n_tiles = n_rt_total * n_kt;
        const expanded_tids = try self.alloc.alloc(u8, n_tiles);
        defer self.alloc.free(expanded_tids);
        const tile_off = try self.alloc.alloc(u32, n_tiles + 1);
        defer self.alloc.free(tile_off);
        tile_off[0] = 0;
        for (0..n_rt_total) |rt| {
            const cid_rt = tile_ids_all[rt];
            const sp_rt = try v6.codeSpec(cid_rt);
            for (0..n_kt) |kt| {
                const tid = rt * n_kt + kt;
                expanded_tids[tid] = cid_rt;
                tile_off[tid + 1] = tile_off[tid] + sp_rt.n_words;
            }
        }
        const vhb_blob_aligned = try vocab_head.packVocabHeadFromHi2V6(
            self.alloc,
            @intCast(r_total),
            @intCast(cols),
            codes_all.items,
            tile_off,
            expanded_tids,
            row_scale_all,
            null,
            0,
            part.row_ids,
            128,
        );
        defer self.alloc.free(vhb_blob_aligned);
        try self.owned_raw_data.ensureUnusedCapacity(self.alloc, 1);
        const vhb_blob_bytes = try self.alloc.dupe(u8, vhb_blob_aligned);
        self.owned_raw_data.appendAssumeCapacity(vhb_blob_bytes);

        const blob_name = try std.fmt.allocPrint(self.alloc, "{s}.vocab_v6blob", .{base});
        try self.owned_names.append(self.alloc, blob_name);

        const blob_dims = try self.alloc.create([3]usize);
        blob_dims.* = .{ vhb_blob_bytes.len, 0, 0 };
        try self.shape_ptrs.append(self.alloc, blob_dims);

        try self.fields.append(self.alloc, .{ .name = blob_name, .dtype = "U8", .shape = blob_dims[0..1], .data = vhb_blob_bytes });

        self.total_quant_weights += @intCast(rows * cols);
        self.total_code_words += @intCast(codes_all.items.len);
        self.nq += 1;
        std.debug.print("quantized {s} [{d},{d}] (hix2vhb1 rows_padded={d}, blob={d}B)\n", .{ name, rows, cols, r_total, vhb_blob_bytes.len });
    }

    fn encodeMatrix(self: *QuantModelBuildCtx, name: []const u8, rows: usize, cols: usize, data: []const f32) !void {
        const profile_t0: i128 = if (self.profile) std.Io.Timestamp.now(self.io, .awake).nanoseconds else 0;
        var plan = try self.planMatrixEncode(name, rows, cols);
        defer plan.deinit(self.alloc);
        const enc = try encodeMatrixWithPlan(
            self.alloc,
            self.io,
            rows,
            cols,
            data,
            &plan,
            self.codec_ctx,
            self.blk_k,
            self.do_qad,
            self.hessian_accumulate,
            self.hess_bytes,
            self.hess_hinv,
            self.hess_hinv_cols,
            null,
        );
        try self.commitEncodedMatrix(name, rows, cols, enc, profile_t0);
    }

    fn copyRaw(self: *QuantModelBuildCtx, name: []const u8, dtype_name: []const u8, shape: []const usize, data: []u8) !void {
        // Source fake-quant `.qscale_weight` metadata describes already-unscaled
        // BF16 weights and must not be emitted into HI2 v6.2 checkpoints.
        if (port.mistral5_config.shouldDropTensor(name)) {
            self.alloc.free(data);
            return;
        }
        if (!sw.supportsDType(dtype_name)) {
            self.alloc.free(data);
            return error.UnsupportedSourceDType;
        }
        self.owned_raw_data.append(self.alloc, data) catch |err| {
            self.alloc.free(data);
            return err;
        };
        const field = sw.Field{
            .name = name,
            .dtype = dtype_name,
            .shape = shape,
            .data = data,
        };
        // Keep MTP weights out of the main body shards (Rule 12); quantizeModelV62
        // writes them to a companion `mtp.safetensors` alongside the output.
        if (port.mistral5_config.isMtpTensor(name)) {
            try self.mtp_fields.append(self.alloc, field);
            return;
        }
        try self.fields.append(self.alloc, field);
        self.ncopy += 1;
    }
};

fn quantizeModelV62FromSourcePacked(ctx: *QuantModelBuildCtx, reader: *shards.SourceReader) !void {
    const names = reader.names();
    var consumed = std.StringHashMap(void).init(ctx.alloc);
    defer consumed.deinit();

    for (names) |name| {
        const field = reader.getField(name) orelse continue;
        const weight_suffix = std.mem.endsWith(u8, name, ".weight") or std.mem.endsWith(u8, name, "_weight");
        if (weight_suffix and sourceFieldPacked(field)) {
            const skip = ctx.shouldSkipMatrixName(name) or std.mem.endsWith(u8, name, "_weight");
            if (skip) continue;
            var matches: usize = 0;
            const scale_name_opt = try findSourceScaleCompanion(reader, name, &matches);
            if (matches == 0) return error.MissingScalePair;
            if (matches > 1) return error.DuplicateScalePair;
            const scale = scale_name_opt orelse return error.MissingScalePair;
            const p_read0: i128 = if (ctx.profile) std.Io.Timestamp.now(ctx.io, .awake).nanoseconds else 0;
            const weight_data = try reader.readField(ctx.alloc, field);
            defer ctx.alloc.free(weight_data);
            const scale_data = try reader.readField(ctx.alloc, scale);
            defer ctx.alloc.free(scale_data);
            const p_decode0: i128 = if (ctx.profile) std.Io.Timestamp.now(ctx.io, .awake).nanoseconds else 0;
            const decoded = try decodeMxSourceFields(ctx.alloc, field, weight_data, scale, scale_data);
            if (ctx.profile) {
                const now = std.Io.Timestamp.now(ctx.io, .awake).nanoseconds;
                std.debug.print("ptq-profile source {s} read_ns={d} decode_ns={d}\n", .{ name, p_decode0 - p_read0, now - p_decode0 });
            }
            defer ctx.alloc.free(decoded.data);
            if (std.mem.endsWith(u8, name, ".weight") and
                decoded.rows % 16 == 0 and decoded.cols % 128 == 0)
            {
                try ctx.encodeMatrix(name, decoded.rows, decoded.cols, decoded.data);
                try consumed.put(name, {});
                try consumed.put(scale.name, {});
            } else {
                return error.PackedSourceMatrixNotQuantizable;
            }
            continue;
        }
        if (weight_suffix and std.mem.eql(u8, field.dtype, "F8_E8M0")) return error.UnsupportedSourceDType;
        if (weight_suffix and isFloatSourceDType(field.dtype)) {
            if (ctx.embed_row_i8 and isEmbedWeightName(name) and field.shape.len == 2) {
                const weight_data = try reader.readField(ctx.alloc, field);
                defer ctx.alloc.free(weight_data);
                try ctx.exportEmbedRowI8(name, field, weight_data);
                try consumed.put(name, {});
            } else if (ctx.vocab_head and isVocabHeadWeightName(name) and field.shape.len == 2 and
                field.shape[0] > 0 and field.shape[1] > 0 and field.shape[1] % 128 == 0)
            {
                const weight_data = try reader.readField(ctx.alloc, field);
                defer ctx.alloc.free(weight_data);
                try ctx.exportVocabHead(name, field, weight_data);
                try consumed.put(name, {});
            } else if (std.mem.endsWith(u8, name, ".weight") and !ctx.shouldSkipMatrixName(name) and
                field.shape.len == 2 and
                field.shape[0] % 16 == 0 and field.shape[1] % 128 == 0)
            {
                const weight_data = try reader.readField(ctx.alloc, field);
                defer ctx.alloc.free(weight_data);
                const data = try sourceFieldToF32(ctx.alloc, field, weight_data);
                defer ctx.alloc.free(data);
                try ctx.encodeMatrix(name, field.shape[0], field.shape[1], data);
                try consumed.put(name, {});
            }
        }
    }

    for (names) |name| {
        if (consumed.contains(name)) continue;
        const field = reader.getField(name) orelse continue;
        if (std.mem.eql(u8, field.dtype, "F8_E5M2")) return error.UnsupportedSourceDType;
        const data = try reader.readField(ctx.alloc, field);
        try ctx.copyRaw(field.name, field.dtype, field.shape, data);
    }
    if (ctx.nq == 0) return error.NoEligibleWeights;
}

fn quantizeModelV62FromSourcePlain(ctx: *QuantModelBuildCtx, reader: *shards.SourceReader) !void {
    for (reader.fields) |*field| {
        const name = field.name;
        const data = try reader.readField(ctx.alloc, field);
        if (ctx.embed_row_i8 and isEmbedWeightName(name) and field.shape.len == 2 and isFloatSourceDType(field.dtype)) {
            defer ctx.alloc.free(data);
            try ctx.exportEmbedRowI8(name, field, data);
            continue;
        }
        if (ctx.vocab_head and isVocabHeadWeightName(name) and field.shape.len == 2 and
            field.shape[0] > 0 and field.shape[1] > 0 and field.shape[1] % 128 == 0 and
            isFloatSourceDType(field.dtype))
        {
            defer ctx.alloc.free(data);
            try ctx.exportVocabHead(name, field, data);
            continue;
        }
        const is_weight = std.mem.endsWith(u8, name, ".weight");
        const skip = ctx.shouldSkipMatrixName(name);
        const can = is_weight and !skip and field.shape.len == 2 and
            field.shape[0] % 16 == 0 and field.shape[1] % 128 == 0 and
            isFloatSourceDType(field.dtype);
        if (!can) {
            if (std.mem.eql(u8, field.dtype, "F8_E5M2")) return error.UnsupportedSourceDType;
            try ctx.copyRaw(name, field.dtype, field.shape, data);
            continue;
        }
        defer ctx.alloc.free(data);
        const f32_data = try sourceFieldToF32(ctx.alloc, field, data);
        defer ctx.alloc.free(f32_data);
        try ctx.encodeMatrix(name, field.shape[0], field.shape[1], f32_data);
    }
}

const ModelMatrixJob = struct {
    name: []const u8,
    field: *const shards.SourceField,
    scale_field: ?*const shards.SourceField = null,
    is_packed: bool = false,
    rows: usize,
    cols: usize,
    plan: MatrixEncodePlan,
};

fn computeMaxKfdPrewarmFromReader(
    reader: *const shards.SourceReader,
    use_source_packed: bool,
    blk_k: u32,
) struct { max_tiles: usize, max_rows: usize, max_blk_elems: usize } {
    var max_tiles: usize = 0;
    var max_rows: usize = 0;
    var max_blk_elems: usize = 0;
    if (use_source_packed) {
        for (reader.names()) |name| {
            const field = reader.getField(name) orelse continue;
            const weight_suffix = std.mem.endsWith(u8, name, ".weight") or std.mem.endsWith(u8, name, "_weight");
            if (weight_suffix and sourceFieldPacked(field)) {
                if (cliMXSkipName(name) or std.mem.endsWith(u8, name, "_weight")) continue;
                if (!std.mem.endsWith(u8, name, ".weight")) continue;
                const shape = packedDecodedShape(field) orelse continue;
                if (shape.rows % 16 == 0 and shape.cols % 128 == 0) {
                    const tiles = (shape.rows / 16) * (shape.cols / 16);
                    if (tiles > max_tiles) max_tiles = tiles;
                    if (shape.rows > max_rows) max_rows = shape.rows;
                    if (blk_k != 0) {
                        const be = shape.rows * (shape.cols / blk_k);
                        if (be > max_blk_elems) max_blk_elems = be;
                    }
                }
            } else if (weight_suffix and
                (std.mem.eql(u8, field.dtype, "F32") or
                    std.mem.eql(u8, field.dtype, "F16") or
                    std.mem.eql(u8, field.dtype, "BF16")))
            {
                if (std.mem.endsWith(u8, name, ".weight") and !cliMXSkipName(name) and
                    field.shape.len == 2 and
                    field.shape[0] % 16 == 0 and field.shape[1] % 128 == 0)
                {
                    const tiles = (field.shape[0] / 16) * (field.shape[1] / 16);
                    if (tiles > max_tiles) max_tiles = tiles;
                    if (field.shape[0] > max_rows) max_rows = field.shape[0];
                    if (blk_k != 0) {
                        const be = field.shape[0] * (field.shape[1] / blk_k);
                        if (be > max_blk_elems) max_blk_elems = be;
                    }
                }
            }
        }
    } else {
        for (reader.fields) |*field| {
            const name = field.name;
            const is_weight = std.mem.endsWith(u8, name, ".weight");
            const skip = cliMXSkipName(name);
            const can = is_weight and !skip and field.shape.len == 2 and
                field.shape[0] % 16 == 0 and field.shape[1] % 128 == 0 and
                (std.mem.eql(u8, field.dtype, "F32") or
                    std.mem.eql(u8, field.dtype, "F16") or
                    std.mem.eql(u8, field.dtype, "BF16"));
            if (!can) continue;
            const tiles = (field.shape[0] / 16) * (field.shape[1] / 16);
            if (tiles > max_tiles) max_tiles = tiles;
            if (field.shape[0] > max_rows) max_rows = field.shape[0];
            if (blk_k != 0) {
                const be = field.shape[0] * (field.shape[1] / blk_k);
                if (be > max_blk_elems) max_blk_elems = be;
            }
        }
    }
    return .{ .max_tiles = max_tiles, .max_rows = max_rows, .max_blk_elems = max_blk_elems };
}

fn quantizeModelV62Parallel(
    ctx: *QuantModelBuildCtx,
    reader: *shards.SourceReader,
    use_source_packed: bool,
    pool: *KfdMultiRuntime,
) !void {
    var jobs = std.ArrayList(ModelMatrixJob).empty;
    defer {
        for (jobs.items) |*j| j.plan.deinit(ctx.alloc);
        jobs.deinit(ctx.alloc);
    }

    var consumed = std.StringHashMap(void).init(ctx.alloc);
    defer consumed.deinit();

    var field_job_idx: ?[]?usize = null;
    defer if (field_job_idx) |fji| ctx.alloc.free(fji);

    if (use_source_packed) {
        for (reader.names()) |name| {
            const field = reader.getField(name) orelse continue;
            const weight_suffix = std.mem.endsWith(u8, name, ".weight") or std.mem.endsWith(u8, name, "_weight");
            if (weight_suffix and sourceFieldPacked(field)) {
                const skip = ctx.shouldSkipMatrixName(name) or std.mem.endsWith(u8, name, "_weight");
                if (skip) continue;
                var matches: usize = 0;
                const scale_name_opt = try findSourceScaleCompanion(reader, name, &matches);
                if (matches == 0) return error.MissingScalePair;
                if (matches > 1) return error.DuplicateScalePair;
                const scale = scale_name_opt orelse return error.MissingScalePair;
                const shape = packedDecodedShape(field) orelse return error.PackedSourceMatrixNotQuantizable;
                if (!std.mem.endsWith(u8, name, ".weight") or
                    shape.rows % 16 != 0 or shape.cols % 128 != 0)
                {
                    return error.PackedSourceMatrixNotQuantizable;
                }
                var plan = try ctx.planMatrixEncode(name, shape.rows, shape.cols);
                errdefer plan.deinit(ctx.alloc);
                try jobs.append(ctx.alloc, .{
                    .name = name,
                    .field = field,
                    .scale_field = scale,
                    .is_packed = true,
                    .rows = shape.rows,
                    .cols = shape.cols,
                    .plan = plan,
                });
                try consumed.put(name, {});
                try consumed.put(scale.name, {});
                continue;
            }
            if (weight_suffix and std.mem.eql(u8, field.dtype, "F8_E8M0")) return error.UnsupportedSourceDType;
            if (weight_suffix and isFloatSourceDType(field.dtype)) {
                if (ctx.embed_row_i8 and isEmbedWeightName(name) and field.shape.len == 2) {
                    const weight_data = try reader.readField(ctx.alloc, field);
                    defer ctx.alloc.free(weight_data);
                    try ctx.exportEmbedRowI8(name, field, weight_data);
                    try consumed.put(name, {});
                } else if (ctx.vocab_head and isVocabHeadWeightName(name) and field.shape.len == 2 and
                    field.shape[0] > 0 and field.shape[1] > 0 and field.shape[1] % 128 == 0)
                {
                    const weight_data = try reader.readField(ctx.alloc, field);
                    defer ctx.alloc.free(weight_data);
                    try ctx.exportVocabHead(name, field, weight_data);
                    try consumed.put(name, {});
                } else if (std.mem.endsWith(u8, name, ".weight") and !ctx.shouldSkipMatrixName(name) and
                    field.shape.len == 2 and
                    field.shape[0] % 16 == 0 and field.shape[1] % 128 == 0)
                {
                    var plan = try ctx.planMatrixEncode(name, field.shape[0], field.shape[1]);
                    errdefer plan.deinit(ctx.alloc);
                    try jobs.append(ctx.alloc, .{
                        .name = name,
                        .field = field,
                        .scale_field = null,
                        .is_packed = false,
                        .rows = field.shape[0],
                        .cols = field.shape[1],
                        .plan = plan,
                    });
                    try consumed.put(name, {});
                }
            }
        }
    } else {
        const fji = try ctx.alloc.alloc(?usize, reader.fields.len);
        field_job_idx = fji;
        @memset(fji, null);
        for (reader.fields, 0..) |*field, fi| {
            const name = field.name;
            if (ctx.embed_row_i8 and isEmbedWeightName(name) and field.shape.len == 2 and isFloatSourceDType(field.dtype)) {
                const weight_data = try reader.readField(ctx.alloc, field);
                defer ctx.alloc.free(weight_data);
                try ctx.exportEmbedRowI8(name, field, weight_data);
                try consumed.put(name, {});
                continue;
            }
            if (ctx.vocab_head and isVocabHeadWeightName(name) and field.shape.len == 2 and
                field.shape[0] > 0 and field.shape[1] > 0 and field.shape[1] % 128 == 0 and
                isFloatSourceDType(field.dtype))
            {
                const weight_data = try reader.readField(ctx.alloc, field);
                defer ctx.alloc.free(weight_data);
                try ctx.exportVocabHead(name, field, weight_data);
                try consumed.put(name, {});
                continue;
            }
            const is_weight = std.mem.endsWith(u8, name, ".weight");
            const skip = ctx.shouldSkipMatrixName(name);
            const can = is_weight and !skip and field.shape.len == 2 and
                field.shape[0] % 16 == 0 and field.shape[1] % 128 == 0 and
                isFloatSourceDType(field.dtype);
            if (!can) {
                if (std.mem.eql(u8, field.dtype, "F8_E5M2")) return error.UnsupportedSourceDType;
                continue;
            }
            var plan = try ctx.planMatrixEncode(name, field.shape[0], field.shape[1]);
            errdefer plan.deinit(ctx.alloc);
            const j_idx = jobs.items.len;
            try jobs.append(ctx.alloc, .{
                .name = name,
                .field = field,
                .scale_field = null,
                .is_packed = false,
                .rows = field.shape[0],
                .cols = field.shape[1],
                .plan = plan,
            });
            fji[fi] = j_idx;
        }
    }

    const n_jobs = jobs.items.len;
    const results = try ctx.alloc.alloc(?q.MatrixEncoded, n_jobs);
    defer {
        for (results) |*r| {
            if (r.*) |*enc| enc.deinit(ctx.alloc);
        }
        ctx.alloc.free(results);
    }
    @memset(results, null);

    const start_times = try ctx.alloc.alloc(i128, n_jobs);
    defer ctx.alloc.free(start_times);
    @memset(start_times, 0);

    if (n_jobs > 0) {
        const n_workers = @min(pool.workers.len, n_jobs);
        var next_job = std.atomic.Value(usize).init(0);
        var abort_flag = std.atomic.Value(bool).init(false);
        var reader_mu: Mutex = .{};
        var hess_mu: Mutex = .{};
        var err_mu: Mutex = .{};
        var first_err: ?anyerror = null;

        const WorkerCtx = struct {
            ctx: *QuantModelBuildCtx,
            reader: *shards.SourceReader,
            jobs: []const ModelMatrixJob,
            results: []?q.MatrixEncoded,
            start_times: []i128,
            worker: *KfdBatchRuntime,
            next_job: *std.atomic.Value(usize),
            abort_flag: *std.atomic.Value(bool),
            reader_mu: *Mutex,
            hess_mu: *Mutex,
            err_mu: *Mutex,
            first_err: *?anyerror,

            fn run(w: *@This()) void {
                while (!w.abort_flag.load(.acquire)) {
                    const idx = w.next_job.fetchAdd(1, .acq_rel);
                    if (idx >= w.jobs.len) break;
                    const job = w.jobs[idx];
                    w.processJob(idx, job) catch |e| {
                        w.abort_flag.store(true, .release);
                        w.err_mu.lock();
                        if (w.first_err.* == null) w.first_err.* = e;
                        w.err_mu.unlock();
                        break;
                    };
                }
            }

            fn processJob(w: *@This(), idx: usize, job: ModelMatrixJob) !void {
                const c = w.ctx;
                const data: []f32 = if (job.is_packed) blk: {
                    const p_read0: i128 = if (c.profile) std.Io.Timestamp.now(c.io, .awake).nanoseconds else 0;
                    const weight_data, const scale_data = r_blk: {
                        w.reader_mu.lock();
                        defer w.reader_mu.unlock();
                        const wd = try w.reader.readField(c.alloc, job.field);
                        errdefer c.alloc.free(wd);
                        const sd = try w.reader.readField(c.alloc, job.scale_field.?);
                        break :r_blk .{ wd, sd };
                    };
                    defer c.alloc.free(weight_data);
                    defer c.alloc.free(scale_data);
                    const p_decode0: i128 = if (c.profile) std.Io.Timestamp.now(c.io, .awake).nanoseconds else 0;
                    const decoded = try decodeMxSourceFields(c.alloc, job.field, weight_data, job.scale_field.?, scale_data);
                    if (c.profile) {
                        const now = std.Io.Timestamp.now(c.io, .awake).nanoseconds;
                        std.debug.print("ptq-profile source {s} read_ns={d} decode_ns={d}\n", .{ job.name, p_decode0 - p_read0, now - p_decode0 });
                    }
                    if (decoded.rows != job.rows or decoded.cols != job.cols) {
                        c.alloc.free(decoded.data);
                        return error.PackedSourceMatrixNotQuantizable;
                    }
                    break :blk decoded.data;
                } else blk: {
                    const weight_data = r_blk: {
                        w.reader_mu.lock();
                        defer w.reader_mu.unlock();
                        break :r_blk try w.reader.readField(c.alloc, job.field);
                    };
                    defer c.alloc.free(weight_data);
                    break :blk try sourceFieldToF32(c.alloc, job.field, weight_data);
                };
                defer c.alloc.free(data);

                const t0: i128 = if (c.profile) std.Io.Timestamp.now(c.io, .awake).nanoseconds else 0;
                w.start_times[idx] = t0;
                w.worker.codec_id = job.plan.single_cid orelse job.plan.low_cid;
                const w_codec_ctx = workerCodecContext(w.worker, job.plan.low_cid, job.plan.high_cid);
                const enc = try encodeMatrixWithPlan(
                    c.alloc,
                    c.io,
                    job.rows,
                    job.cols,
                    data,
                    &job.plan,
                    w_codec_ctx,
                    c.blk_k,
                    c.do_qad,
                    c.hessian_accumulate,
                    c.hess_bytes,
                    c.hess_hinv,
                    c.hess_hinv_cols,
                    &w.hess_mu.*,
                );
                w.results[idx] = enc;
            }
        };

        var worker_ctxs: [8]WorkerCtx = undefined;
        var threads: [7]std.Thread = undefined;
        for (0..n_workers) |wi| {
            worker_ctxs[wi] = .{
                .ctx = ctx,
                .reader = reader,
                .jobs = jobs.items,
                .results = results,
                .start_times = start_times,
                .worker = &pool.workers[wi],
                .next_job = &next_job,
                .abort_flag = &abort_flag,
                .reader_mu = &reader_mu,
                .hess_mu = &hess_mu,
                .err_mu = &err_mu,
                .first_err = &first_err,
            };
        }

        var spawned: usize = 0;
        defer for (threads[0..spawned]) |th| th.join();
        for (1..n_workers) |wi| {
            threads[wi - 1] = try std.Thread.spawn(.{}, WorkerCtx.run, .{&worker_ctxs[wi]});
            spawned += 1;
        }
        WorkerCtx.run(&worker_ctxs[0]);
        for (threads[0..spawned]) |th| th.join();
        spawned = 0;

        if (first_err) |e| return e;
    }

    if (use_source_packed) {
        for (jobs.items, 0..) |job, idx| {
            const enc = results[idx] orelse return error.MissingEncodedResult;
            results[idx] = null;
            try ctx.commitEncodedMatrix(job.name, job.rows, job.cols, enc, start_times[idx]);
        }
        for (reader.names()) |name| {
            if (consumed.contains(name)) continue;
            const field = reader.getField(name) orelse continue;
            if (std.mem.eql(u8, field.dtype, "F8_E5M2")) return error.UnsupportedSourceDType;
            const data = try reader.readField(ctx.alloc, field);
            try ctx.copyRaw(field.name, field.dtype, field.shape, data);
        }
        if (ctx.nq == 0) return error.NoEligibleWeights;
    } else {
        const fji = field_job_idx.?;
        for (reader.fields, 0..) |*field, fi| {
            if (fji[fi]) |idx| {
                const job = jobs.items[idx];
                const enc = results[idx] orelse return error.MissingEncodedResult;
                results[idx] = null;
                try ctx.commitEncodedMatrix(job.name, job.rows, job.cols, enc, start_times[idx]);
            } else if (!consumed.contains(field.name)) {
                const data = try reader.readField(ctx.alloc, field);
                try ctx.copyRaw(field.name, field.dtype, field.shape, data);
            }
        }
    }
}

fn copySupportFile(io: std.Io, src_p: []const u8, dst_p: []const u8) !void {
    if (std.fs.path.isAbsolute(src_p) and std.fs.path.isAbsolute(dst_p)) {
        try std.Io.Dir.copyFileAbsolute(src_p, dst_p, io, .{ .replace = true });
    } else {
        try std.Io.Dir.cwd().copyFile(src_p, std.Io.Dir.cwd(), dst_p, io, .{ .replace = true });
    }
}

fn copyMistralSupportFiles(allocator: std.mem.Allocator, io: std.Io, src_cfg: []const u8, out_cfg: []const u8) !void {
    const src_dir = std.fs.path.dirname(src_cfg) orelse return;
    const out_dir = std.fs.path.dirname(out_cfg) orelse ".";
    if (std.mem.eql(u8, src_dir, out_dir)) return;
    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    for ([_][]const u8{ "tekken.json", "params.json", "LICENSE.md", "README.md" }) |fname| {
        const src_p = try std.fs.path.join(allocator, &.{ src_dir, fname });
        defer allocator.free(src_p);
        const dst_p = try std.fs.path.join(allocator, &.{ out_dir, fname });
        defer allocator.free(dst_p);
        const required_tekken = std.mem.eql(u8, fname, "tekken.json");
        const is_required = required_tekken or std.mem.eql(u8, fname, "params.json");
        copySupportFile(io, src_p, dst_p) catch |err| {
            if (!is_required and err == error.FileNotFound) continue;
            if (required_tekken and err == error.FileNotFound) {
                const tok_p = try std.fs.path.join(allocator, &.{ src_dir, "tokenizer.json" });
                defer allocator.free(tok_p);
                if (std.Io.Dir.cwd().access(io, tok_p, .{})) |_| {
                    continue;
                } else |_| {}
            }
            return err;
        };
    }
}

fn quantizeModelV62(
    allocator: std.mem.Allocator,
    io: std.Io,
    src_st: []const u8,
    src_cfg: []const u8,
    out_st: []const u8,
    out_cfg: []const u8,
    opts: *const QuantOptions,
) !void {
    const out_profile = try profiles.requireWritableVersion(OUTPUT_FORMAT_VERSION);
    const low_id: u8 = if (opts.codec_plan) |p| p.low_id else opts.codec_id;
    // Plain8 is used for attention/MLA/compressor/shared and runs on GPU via any_batch when available.
    const eight_spec = try profiles.codecByName("plain8");
    const high_id: u8 = if (opts.codec_plan) |p| p.high_id else low_id;
    const high_frac: f64 = if (opts.codec_plan) |p| p.high_frac else 0.0;
    if (!std.math.isFinite(high_frac) or high_frac < 0.0 or high_frac > 1.0)
        return error.InvalidCodecPlan;
    const low_spec = try profiles.codecById(low_id);
    const high_spec = try profiles.codecById(high_id);
    const cfg_data = try std.Io.Dir.cwd().readFileAlloc(io, src_cfg, allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(cfg_data);
    const is_mistral_params = std.mem.indexOf(u8, cfg_data, "\"hybrid_layer_pattern\"") != null;
    var m5_cfg_opt: ?port.mistral5_config.Config = if (is_mistral_params)
        port.mistral5_config.parse(allocator, cfg_data) catch null
    else
        null;
    defer if (m5_cfg_opt) |*c| c.deinit();
    const active_m5_profile: port.mistral5_config.PlanProfile = opts.mistral5_profile orelse .v390_baseline;

    const mixed_plan = low_id != high_id and high_frac > 0.0 and high_frac < 1.0 and
        !(m5_cfg_opt != null and active_m5_profile == .option_c4);
    const blk_k = opts.blk_k;
    const do_qad = opts.qad;
    const hess_path = opts.hessian;
    if (mixed_plan and hess_path != null) {
        std.debug.print("quantizer error: GPTQ Hessian is not supported with a mixed target codec plan\n", .{});
        return error.MixedCodePlanUnsupportedWithHessian;
    }
    q.setPlain8AmaxScale(opts.plain8_amax_scale);
    defer q.setPlain8AmaxScale(false);
    if (opts.beam_set or opts.exact_beam_set) {
        if (comptime build_options.metal_available) {
            kir_metal_set_beam_mode(opts.metal_beam, opts.exact_beam);
        }
    }
    var batches = QuantBatchSet{};
    defer batches.deinit(allocator);
    try batches.init(allocator, io, low_id, high_id, opts.kfd_hsaco, opts.gpus);
    var drop_filter = try port_pipeline.DropFilter.compile(allocator, opts.text_only, opts.exclude_tensors);
    defer drop_filter.deinit();
    if (hess_path != null and blk_k != 0) {
        std.debug.print("production policy error: --hessian/positional HESS GPTQ requires blk_k=0 (got {d}); use --target-bpw <=2.5 or --blk-k 0\n", .{blk_k});
        return error.ProductionHessianOptionConflictsWithBlkKOption;
    }
    const hess_bytes: ?RawF32Bytes = if (hess_path) |hp|
        try readRawF32Bytes(allocator, io, hp, 1 << 34)
    else
        null;
    defer {
        if (hess_bytes) |hb| allocator.free(hb);
    }
    var hess_hinv: ?[]f32 = null;
    var hess_hinv_cols: usize = 0;
    defer {
        if (hess_hinv) |h| allocator.free(h);
    }

    var fields = std.ArrayList(sw.Field).empty;
    defer fields.deinit(allocator);
    var mtp_fields = std.ArrayList(sw.Field).empty;
    defer mtp_fields.deinit(allocator);
    var encoded = std.ArrayList(q.MatrixEncoded).empty;
    defer {
        for (encoded.items) |*enc| enc.deinit(allocator);
        encoded.deinit(allocator);
    }
    var owned_names = std.ArrayList([]u8).empty;
    defer {
        for (owned_names.items) |n| allocator.free(n);
        owned_names.deinit(allocator);
    }
    var owned_raw_data = std.ArrayList([]u8).empty;
    defer {
        for (owned_raw_data.items) |buf| allocator.free(buf);
        owned_raw_data.deinit(allocator);
    }
    var shape_ptrs = std.ArrayList(*[3]usize).empty;
    defer {
        for (shape_ptrs.items) |p3| allocator.destroy(p3);
        shape_ptrs.deinit(allocator);
    }

    var bpw_map_data: ?[]u8 = null;
    defer if (bpw_map_data) |m| allocator.free(m);
    var bpw_plan_map: ?std.StringHashMap(MapCodecPlan) = null;
    defer if (bpw_plan_map) |*m| m.deinit();
    if (opts.bpw_map) |map_path| {
        bpw_map_data = try std.Io.Dir.cwd().readFileAlloc(io, map_path, allocator, .limited(64 * 1024 * 1024));
        bpw_plan_map = try buildBpwPlanMap(allocator, bpw_map_data.?);
    }

    var ctx = QuantModelBuildCtx{
        .alloc = allocator,
        .io = io,
        .low_cid = low_id,
        .high_cid = high_id,
        .high_frac = high_frac,
        .profile = std.c.getenv("HI2_PTQ_PROFILE") != null,
        .bpw_plan_map = if (bpw_plan_map) |*m| m else null,
        .eight_cid = eight_spec.code_id,
        .eight_bit_roles = opts.eight_bit_roles,
        .m5_cfg = if (m5_cfg_opt) |*c| c else null,
        .m5_profile = active_m5_profile,
        .embed_row_i8 = opts.embed_row_i8,
        .vocab_head = opts.vocab_head,
        .vocab_freq_path = opts.vocab_freq_path,
        .quant_mtp = opts.quant_mtp,
        .codec_ctx = batches.codecContext(low_id, high_id),
        .blk_k = blk_k,
        .do_qad = do_qad,
        .hessian_accumulate = opts.hessian_accumulate,
        .hess_bytes = if (hess_bytes) |hb| hb else null,
        .hess_hinv = &hess_hinv,
        .hess_hinv_cols = &hess_hinv_cols,
        .fields = &fields,
        .mtp_fields = &mtp_fields,
        .encoded = &encoded,
        .owned_names = &owned_names,
        .owned_raw_data = &owned_raw_data,
        .shape_ptrs = &shape_ptrs,
    };

    const src_is_dir = try port_pipeline.pathIsDir(io, allocator, src_st);
    var reader = try shards.SourceReader.open(allocator, io, src_st, .{
        .filter = drop_filter.nameFilter(),
        .sort_fields = false,
    });
    defer reader.deinit();
    if (reader.count() == 0) return error.NoEligibleWeights;
    var use_source_packed = src_is_dir;
    if (!use_source_packed) {
        for (reader.fields) |*field| {
            if (sourceFieldIndicatesPackedSource(field)) {
                use_source_packed = true;
                break;
            }
        }
    }
    const total_plan_weights = try measureModelQuantWeights(&reader, use_source_packed);
    ctx.remaining_high_weight = if (ctx.m5_cfg != null and ctx.m5_profile == .option_c4)
        0.0
    else
        high_frac * @as(f64, @floatFromInt(total_plan_weights));
    if (batches.kfd_pool != null) {
        const pw = computeMaxKfdPrewarmFromReader(&reader, use_source_packed, blk_k);
        try batches.prewarmKfd(pw.max_tiles, pw.max_rows, 64, pw.max_blk_elems);
    }
    if (batches.kfd_pool) |*pool| {
        if (pool.workers.len > 1) {
            try quantizeModelV62Parallel(&ctx, &reader, use_source_packed, pool);
        } else if (use_source_packed) {
            try quantizeModelV62FromSourcePacked(&ctx, &reader);
        } else {
            try quantizeModelV62FromSourcePlain(&ctx, &reader);
        }
    } else if (use_source_packed) {
        try quantizeModelV62FromSourcePacked(&ctx, &reader);
    } else {
        try quantizeModelV62FromSourcePlain(&ctx, &reader);
    }

    var shard_plan: ?shards.Plan = null;
    defer if (shard_plan) |*p| p.deinit();
    var shard_dir_owned: ?[]u8 = null;
    defer if (shard_dir_owned) |d| allocator.free(d);
    if (opts.shard_bytes) |budget_bytes| {
        const shard_dir = try shardOutputDir(allocator, out_st);
        shard_dir_owned = shard_dir;
        try std.Io.Dir.cwd().createDirPath(io, shard_dir);
        shard_plan = try shards.writeShards(allocator, io, shard_dir, fields.items, budget_bytes);
    } else {
        try sw.write(allocator, io, out_st, fields.items);
    }
    if (mtp_fields.items.len > 0) {
        const out_dir = try shardOutputDir(allocator, out_st);
        defer allocator.free(out_dir);
        try std.Io.Dir.cwd().createDirPath(io, out_dir);
        const mtp_path = try std.fs.path.join(allocator, &.{ out_dir, "mtp.safetensors" });
        defer allocator.free(mtp_path);
        try sw.write(allocator, io, mtp_path, mtp_fields.items);
    }

    var out_cfg_data = std.ArrayList(u8).empty;
    defer out_cfg_data.deinit(allocator);
    var used_reqs = std.ArrayList([]const u8).empty;
    defer used_reqs.deinit(allocator);
    for (v6.CODES_V6, 0..) |spec, cid| {
        if (ctx.used_cids[cid]) {
            try used_reqs.append(allocator, spec.name);
        }
    }
    const actual_encoded_bpw: f64 = if (ctx.total_quant_weights > 0)
        @as(f64, @floatFromInt(ctx.total_code_words)) * 32.0 / @as(f64, @floatFromInt(ctx.total_quant_weights))
    else
        0.0;
    const encoded_high_fraction: f64 = if (ctx.total_quant_weights > 0 and low_id != high_id)
        @as(f64, @floatFromInt(ctx.high_weight)) / @as(f64, @floatFromInt(ctx.total_quant_weights))
    else
        0.0;
    const base_info = V62ConfigInfo{
        .format_version = out_profile.canonicalVersion(),
        .low_code = low_spec.name,
        .high_code = high_spec.name,
        .high_frac = high_frac,
        .target_bpw = opts.target_bpw,
        .actual_encoded_bpw = actual_encoded_bpw,
        .encoded_high_fraction = encoded_high_fraction,
        .bpw_map = if (bpw_map_data) |m| m else null,
        .extra_requires = if (opts.vocab_head or opts.quant_mtp or opts.mistral5_profile == .option_c4) used_reqs.items else &.{},
        .quantized_tensors = ctx.nq,
        .total_weights = ctx.total_quant_weights,
        .qad = do_qad,
        .blk_k = blk_k,
    };
    if (m5_cfg_opt) |*m5_cfg| {
        const use_dynamic = opts.mistral5_profile == .option_c4 or opts.vocab_head or opts.quant_mtp;
        const synth = try port.mistral5_config.synthesizeHfConfigJson(allocator, m5_cfg, .{
            .qad = do_qad,
            .actual_bpw = actual_encoded_bpw,
            .quantized_tensors = ctx.nq,
            .total_weights = ctx.total_quant_weights,
            .text_only = drop_filter.text_only,
            .profile = active_m5_profile,
            .target_bpw = if (opts.mistral5_profile == .option_c4) opts.target_bpw else null,
            .low_code = if (opts.mistral5_profile == .option_c4) low_spec.name else null,
            .high_code = if (opts.mistral5_profile == .option_c4) high_spec.name else null,
            .requires = if (use_dynamic and used_reqs.items.len > 0) used_reqs.items else &.{},
            .embed_format = if (opts.embed_row_i8) "hi2v5_row_i8" else null,
            .lm_head_format = if (opts.vocab_head) "hix2vhb1" else null,
            .mtp_quant = if (opts.quant_mtp) "u24_tri_k2p5" else null,
        });
        defer allocator.free(synth);
        try out_cfg_data.appendSlice(allocator, synth);
        try copyMistralSupportFiles(allocator, io, src_cfg, out_cfg);
    } else if (drop_filter.active()) {
        var cfg_arena = std.heap.ArenaAllocator.init(allocator);
        defer cfg_arena.deinit();
        const ac = cfg_arena.allocator();
        var parsed = std.json.parseFromSliceLeaky(std.json.Value, ac, cfg_data, .{
            .duplicate_field_behavior = .@"error",
        }) catch return error.InvalidConfig;
        if (parsed != .object) return error.InvalidConfig;
        if (drop_filter.text_only) {
            var key_index: usize = 0;
            while (key_index < parsed.object.count()) {
                const key = parsed.object.keys()[key_index];
                if (nonTextConfigKey(key)) {
                    _ = parsed.object.swapRemove(key);
                } else {
                    key_index += 1;
                }
            }
            try parsed.object.put(ac, "text_only", .{ .bool = true });
        }
        const effective_drop = try drop_filter.effectivePatternAlloc(allocator);
        defer if (effective_drop) |p| allocator.free(p);
        var output_bytes: u64 = 0;
        for (fields.items) |field| {
            output_bytes = std.math.add(u64, output_bytes, @intCast(field.data.len)) catch return error.TotalSizeOverflow;
        }
        var info = base_info;
        info.drop_active = true;
        info.text_only = drop_filter.text_only;
        info.exclude_tensors = effective_drop;
        info.source_bytes_read = @intCast(reader.stats.payload_bytes_read);
        info.source_metadata_bytes_read = @intCast(reader.stats.metadataBytesRead());
        info.source_total_bytes_read = @intCast(reader.stats.totalBytesRead());
        info.output_bytes_written = output_bytes;
        info.skipped_bytes = @intCast(reader.stats.skipped_bytes);
        info.skipped_tensors = @intCast(reader.stats.skipped_tensors);
        info.skipped_shards = @intCast(reader.stats.shards_skipped);
        const qcfg = try buildV62QuantConfig(ac, info);
        try parsed.object.put(ac, "quantization_config", qcfg);
        const body = try std.json.Stringify.valueAlloc(allocator, parsed, .{ .whitespace = .indent_2 });
        defer allocator.free(body);
        try out_cfg_data.appendSlice(allocator, body);
        try out_cfg_data.append(allocator, '\n');
    } else {
        var cfg_arena = std.heap.ArenaAllocator.init(allocator);
        defer cfg_arena.deinit();
        const ac = cfg_arena.allocator();
        const qcfg = try buildV62QuantConfig(ac, base_info);
        const qcfg_json = try std.json.Stringify.valueAlloc(allocator, qcfg, .{});
        defer allocator.free(qcfg_json);
        const close = std.mem.lastIndexOfScalar(u8, cfg_data, '}') orelse return error.InvalidConfig;
        try out_cfg_data.appendSlice(allocator, cfg_data[0..close]);
        try out_cfg_data.appendSlice(allocator, ",\"quantization_config\":");
        try out_cfg_data.appendSlice(allocator, qcfg_json);
        try out_cfg_data.append(allocator, '}');
    }
    const cf = if (std.fs.path.isAbsolute(out_cfg))
        try std.Io.Dir.createFileAbsolute(io, out_cfg, .{})
    else
        try std.Io.Dir.cwd().createFile(io, out_cfg, .{});
    defer cf.close(io);
    try cf.writeStreamingAll(io, out_cfg_data.items);
    if (shard_plan) |plan| {
        std.debug.print("wrote {s} ({d} shards) and {s}: {d} quantized, {d} copied\n", .{
            shard_dir_owned.?, plan.shardCount(), out_cfg, ctx.nq, ctx.ncopy,
        });
    } else {
        std.debug.print("wrote {s} and {s}: {d} quantized, {d} copied\n", .{ out_st, out_cfg, ctx.nq, ctx.ncopy });
    }
}

const EngramCli = struct {
    help: bool = false,
    positionals: std.ArrayList([]const u8) = .empty,
    shards: std.ArrayList([]const u8) = .empty,
    source_path: ?[]const u8 = null,
    config_path: ?[]const u8 = null,
    owned_config_path: ?[]u8 = null,
    out_dir: ?[]const u8 = null,
    chunk_rows: usize = 1 << 20,
    wkv_chunk_rows: usize = 512,
    embed_format: []const u8 = engram_quant.EMBED_FORMAT_NAME,
    wkv_codec: []const u8 = engram_quant.WKV_CODEC_NAME,
    report_path: ?[]const u8 = null,

    fn deinit(self: *EngramCli, allocator: std.mem.Allocator) void {
        self.positionals.deinit(allocator);
        self.shards.deinit(allocator);
        if (self.owned_config_path) |path| allocator.free(path);
    }
};

const EngramLayerResult = struct {
    layer: usize,
    shard_name: []const u8,
    shard_bytes: u64,
    payload_bytes: u64,
    embed_rows: usize,
    embed_cols: usize,
    wkv_rows: usize,
    wkv_cols: usize,
    embed_row_i8_bytes: u64,
    embed_row_scale_bytes: u64,
    wkv_codes_words: usize,
    wkv_codes_bytes: u64,
    wkv_tile_code_id_bytes: u64,
    wkv_row_scale_bytes: u64,
    q_weight_bytes: u64,
    k_weight_bytes: u64,
};

const engram_usage =
    \\usage: hi2-zig quantize-engram <src> <config.json> <out_dir> [options]
    \\       hi2-zig quantize-engram --shard SHARD [--shard SHARD...] <config.json> <out_dir> [options]
    \\
    \\  <src>                    checkpoint directory (model.safetensors.index.json or
    \\                           model.safetensors) or one Engram safetensors shard
    \\  <config.json>            model config.json (uses engram_layer_ids when present)
    \\  <out_dir>                output directory for shards, index, and manifest
    \\  <src> <out_dir>          shorthand: uses <src>/config.json as the config
    \\  --shard PATH             explicit input safetensors shard (repeatable; replaces <src>)
    \\  --config PATH            explicit config.json path
    \\  --out PATH               explicit output directory
    \\  --chunk-rows N           embed decode/quantize row chunk (default: 1048576)
    \\  --wkv-chunk-rows N       wkv decode/encode row strip, multiple of 16 (default: 512)
    \\  --embed-format F         embed format (only: int8row)
    \\  --wkv-codec C            wkv codec (only: plain8)
    \\  --report PATH            manifest JSON path (default: <out_dir>/engram_plain8_manifest.json)
    \\  --help                   show this help
    \\
;

fn engramOptionValue(
    raw: []const []const u8,
    index: *usize,
    inline_value: ?[]const u8,
) ![]const u8 {
    if (inline_value) |value| {
        if (value.len == 0) return error.MissingEngramOptionValue;
        return value;
    }
    if (index.* + 1 >= raw.len) return error.MissingEngramOptionValue;
    index.* += 1;
    return raw[index.*];
}

fn parseEngramCli(allocator: std.mem.Allocator, raw: []const []const u8) !EngramCli {
    var cli = EngramCli{};
    errdefer cli.deinit(allocator);
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const arg = raw[i];
        if (std.mem.eql(u8, arg, "--help") or std.mem.eql(u8, arg, "-h")) {
            cli.help = true;
            continue;
        }
        if (!std.mem.startsWith(u8, arg, "--")) {
            try cli.positionals.append(allocator, arg);
            continue;
        }
        var name = arg[2..];
        var inline_value: ?[]const u8 = null;
        if (std.mem.indexOfScalar(u8, name, '=')) |eq| {
            inline_value = name[eq + 1 ..];
            name = name[0..eq];
        }
        if (std.mem.eql(u8, name, "shard") or
            std.mem.eql(u8, name, "input-shard") or
            std.mem.eql(u8, name, "input_shard"))
        {
            const value = try engramOptionValue(raw, &i, inline_value);
            try cli.shards.append(allocator, value);
        } else if (std.mem.eql(u8, name, "config")) {
            cli.config_path = try engramOptionValue(raw, &i, inline_value);
        } else if (std.mem.eql(u8, name, "out") or
            std.mem.eql(u8, name, "output") or
            std.mem.eql(u8, name, "out-dir") or
            std.mem.eql(u8, name, "out_dir"))
        {
            cli.out_dir = try engramOptionValue(raw, &i, inline_value);
        } else if (std.mem.eql(u8, name, "src") or
            std.mem.eql(u8, name, "source") or
            std.mem.eql(u8, name, "input"))
        {
            cli.source_path = try engramOptionValue(raw, &i, inline_value);
        } else if (std.mem.eql(u8, name, "chunk-rows") or std.mem.eql(u8, name, "chunk_rows")) {
            const value = try engramOptionValue(raw, &i, inline_value);
            cli.chunk_rows = std.fmt.parseInt(usize, value, 10) catch return error.InvalidEngramChunkRows;
        } else if (std.mem.eql(u8, name, "wkv-chunk-rows") or std.mem.eql(u8, name, "wkv_chunk_rows")) {
            const value = try engramOptionValue(raw, &i, inline_value);
            cli.wkv_chunk_rows = std.fmt.parseInt(usize, value, 10) catch return error.InvalidEngramWkvChunkRows;
        } else if (std.mem.eql(u8, name, "embed-format") or std.mem.eql(u8, name, "embed_format")) {
            cli.embed_format = try engramOptionValue(raw, &i, inline_value);
        } else if (std.mem.eql(u8, name, "wkv-codec") or std.mem.eql(u8, name, "wkv_codec")) {
            cli.wkv_codec = try engramOptionValue(raw, &i, inline_value);
        } else if (std.mem.eql(u8, name, "report")) {
            cli.report_path = try engramOptionValue(raw, &i, inline_value);
        } else {
            return error.UnknownQuantizeEngramOption;
        }
    }
    if (cli.help) return cli;

    if (cli.shards.items.len == 0 and
        cli.source_path == null and
        cli.config_path == null and
        cli.out_dir == null and
        cli.positionals.items.len == 2)
    {
        cli.source_path = cli.positionals.items[0];
        cli.out_dir = cli.positionals.items[1];
        const default_config = try std.fs.path.join(allocator, &.{ cli.source_path.?, "config.json" });
        cli.owned_config_path = default_config;
        cli.config_path = default_config;
    } else {
        var missing: usize = 0;
        if (cli.shards.items.len == 0 and cli.source_path == null) missing += 1;
        if (cli.config_path == null) missing += 1;
        if (cli.out_dir == null) missing += 1;
        if (cli.positionals.items.len != missing) return error.InvalidQuantizeEngramArguments;
        var pi: usize = 0;
        if (cli.shards.items.len == 0 and cli.source_path == null) {
            cli.source_path = cli.positionals.items[pi];
            pi += 1;
        }
        if (cli.config_path == null) {
            cli.config_path = cli.positionals.items[pi];
            pi += 1;
        }
        if (cli.out_dir == null) {
            cli.out_dir = cli.positionals.items[pi];
            pi += 1;
        }
    }
    if (cli.source_path) |src| {
        if (src.len == 0) return error.InvalidQuantizeEngramArguments;
    }
    if (cli.config_path) |cfg| {
        if (cfg.len == 0) return error.InvalidQuantizeEngramArguments;
    }
    if (cli.out_dir) |out| {
        if (out.len == 0) return error.InvalidQuantizeEngramArguments;
    }
    if (cli.chunk_rows == 0) return error.InvalidEngramChunkRows;
    if (cli.wkv_chunk_rows == 0 or cli.wkv_chunk_rows % 16 != 0) return error.InvalidEngramWkvChunkRows;
    if (!std.mem.eql(u8, cli.embed_format, engram_quant.EMBED_FORMAT_NAME)) return error.UnsupportedEngramEmbedFormat;
    if (!std.mem.eql(u8, cli.wkv_codec, engram_quant.WKV_CODEC_NAME)) return error.UnsupportedEngramWkvCodec;
    return cli;
}

fn engramMulUsize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.ShapeOverflow;
}

fn engramToU64(value: usize) !u64 {
    return std.math.cast(u64, value) orelse error.ShapeOverflow;
}

fn engramMulU64(a: u64, b: u64) !u64 {
    return std.math.mul(u64, a, b) catch error.ShapeOverflow;
}

fn streamEngramEmbed(
    allocator: std.mem.Allocator,
    source: *engram_source.EngramSource,
    info: engram_source.LayerInfo,
    weight: engram_source.TensorRef,
    scale: engram_source.TensorRef,
    writer: *engram_quant.StreamWriter,
    row_i8_index: usize,
    row_scale_index: usize,
    chunk_rows_opt: usize,
) !void {
    const rows = info.embed_rows;
    const cols = info.embed_cols;
    const blocks = cols / engram_source.F8_BLOCK;
    const layout = info.embed_scale_layout;
    var chunk_rows = @min(chunk_rows_opt, rows);
    if (chunk_rows == 0) return error.InvalidEngramChunkRows;
    if (layout == .block_32x32) {
        if (rows % 32 != 0) return error.InvalidEngramShape;
        chunk_rows -= chunk_rows % 32;
        if (chunk_rows == 0) return error.InvalidEngramChunkRows;
    }

    const weight_chunk_bytes = try engramMulUsize(chunk_rows, cols);
    const scale_chunk_rows: usize = switch (layout) {
        .row => chunk_rows,
        .block_32x32 => chunk_rows / 32,
    };
    const scale_chunk_bytes = try engramMulUsize(scale_chunk_rows, blocks);
    const elems_chunk = try engramMulUsize(chunk_rows, cols);

    const weight_buf = try allocator.alloc(u8, weight_chunk_bytes);
    defer allocator.free(weight_buf);
    const scale_buf = try allocator.alloc(u8, scale_chunk_bytes);
    defer allocator.free(scale_buf);
    const decoded = try allocator.alloc(f32, elems_chunk);
    defer allocator.free(decoded);

    var row_start: usize = 0;
    while (row_start < rows) {
        const cur_rows = @min(chunk_rows, rows - row_start);
        const cur_elems = try engramMulUsize(cur_rows, cols);
        const cur_weight_bytes = cur_elems;
        const weight_offset = try engramMulU64(try engramToU64(row_start), try engramToU64(cols));
        try source.readRange(weight, weight_offset, weight_buf[0..cur_weight_bytes]);

        const cur_scale_rows: usize = switch (layout) {
            .row => cur_rows,
            .block_32x32 => cur_rows / 32,
        };
        const cur_scale_bytes = try engramMulUsize(cur_scale_rows, blocks);
        const scale_row_start: usize = switch (layout) {
            .row => row_start,
            .block_32x32 => row_start / 32,
        };
        const scale_offset = try engramMulU64(try engramToU64(scale_row_start), try engramToU64(blocks));
        try source.readRange(scale, scale_offset, scale_buf[0..cur_scale_bytes]);

        const weight_shape = [2]usize{ cur_rows, cols };
        const scale_shape: [2]usize = switch (layout) {
            .row => .{ cur_rows, blocks },
            .block_32x32 => .{ cur_rows / 32, blocks },
        };
        mx_decode.decodeMxfp8(
            decoded[0..cur_elems],
            weight_buf[0..cur_weight_bytes],
            scale_buf[0..cur_scale_bytes],
            weight_shape[0..],
            scale_shape[0..],
        ) catch |err| switch (err) {
            error.InvalidShape => return error.MxInvalidShape,
            error.InvalidScale => return error.MxInvalidScale,
            error.NaNScale => return error.MxNaNScale,
        };

        var table = try port.v5.quantizeRowTableInt8(allocator, decoded[0..cur_elems], cur_rows, cols);
        defer table.deinit(allocator);
        const row_i8 = table.row_i8 orelse return error.MissingRowTableField;
        const row_scale = table.row_scale_f16 orelse return error.MissingRowTableField;
        if (row_i8.len != cur_elems or row_scale.len != cur_rows) return error.InvalidEngramRowTable;

        const i8_offset = try engramMulU64(try engramToU64(row_start), try engramToU64(cols));
        try writer.writeSlice(row_i8_index, i8_offset, std.mem.sliceAsBytes(row_i8));
        const scale_offset_out = try engramMulU64(try engramToU64(row_start), 2);
        try writer.writeSlice(row_scale_index, scale_offset_out, std.mem.sliceAsBytes(row_scale));
        row_start += cur_rows;
    }
}

fn streamEngramWkv(
    allocator: std.mem.Allocator,
    source: *engram_source.EngramSource,
    info: engram_source.LayerInfo,
    weight: engram_source.TensorRef,
    scale: engram_source.TensorRef,
    writer: *engram_quant.StreamWriter,
    codes_index: usize,
    tile_id_index: usize,
    row_scale_index: usize,
    strip_rows_opt: usize,
) !void {
    const rows = info.wkv_rows;
    const cols = info.wkv_cols;
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0) return error.InvalidEngramShape;
    const blocks = cols / engram_source.F8_BLOCK;
    const layout = info.wkv_scale_layout;
    const strip_rows = @min(strip_rows_opt, rows);
    if (strip_rows < 16 or strip_rows % 16 != 0) return error.InvalidEngramWkvChunkRows;
    if (layout == .block_32x32) {
        if (rows % 32 != 0) return error.InvalidEngramShape;
        if (strip_rows % 32 != 0) return error.InvalidEngramWkvChunkRows;
    }
    const n_kt = cols / 16;
    const weight_chunk_bytes = try engramMulUsize(strip_rows, cols);
    const scale_chunk_rows: usize = switch (layout) {
        .row => strip_rows,
        .block_32x32 => strip_rows / 32,
    };
    const scale_chunk_bytes = try engramMulUsize(scale_chunk_rows, blocks);
    const elems_chunk = try engramMulUsize(strip_rows, cols);

    const weight_buf = try allocator.alloc(u8, weight_chunk_bytes);
    defer allocator.free(weight_buf);
    const scale_buf = try allocator.alloc(u8, scale_chunk_bytes);
    defer allocator.free(scale_buf);
    const decoded = try allocator.alloc(f32, elems_chunk);
    defer allocator.free(decoded);

    var row_start: usize = 0;
    while (row_start < rows) {
        const cur_rows = @min(strip_rows, rows - row_start);
        if (cur_rows == 0 or cur_rows % 16 != 0) return error.InvalidEngramShape;
        if (layout == .block_32x32 and cur_rows % 32 != 0) return error.InvalidEngramShape;
        const cur_elems = try engramMulUsize(cur_rows, cols);
        const cur_weight_bytes = cur_elems;
        const weight_offset = try engramMulU64(try engramToU64(row_start), try engramToU64(cols));
        try source.readRange(weight, weight_offset, weight_buf[0..cur_weight_bytes]);

        const cur_scale_rows: usize = switch (layout) {
            .row => cur_rows,
            .block_32x32 => cur_rows / 32,
        };
        const cur_scale_bytes = try engramMulUsize(cur_scale_rows, blocks);
        const scale_row_start: usize = switch (layout) {
            .row => row_start,
            .block_32x32 => row_start / 32,
        };
        const scale_offset = try engramMulU64(try engramToU64(scale_row_start), try engramToU64(blocks));
        try source.readRange(scale, scale_offset, scale_buf[0..cur_scale_bytes]);

        const weight_shape = [2]usize{ cur_rows, cols };
        const scale_shape: [2]usize = switch (layout) {
            .row => .{ cur_rows, blocks },
            .block_32x32 => .{ cur_rows / 32, blocks },
        };
        mx_decode.decodeMxfp8(
            decoded[0..cur_elems],
            weight_buf[0..cur_weight_bytes],
            scale_buf[0..cur_scale_bytes],
            weight_shape[0..],
            scale_shape[0..],
        ) catch |err| switch (err) {
            error.InvalidShape => return error.MxInvalidShape,
            error.InvalidScale => return error.MxInvalidScale,
            error.NaNScale => return error.MxNaNScale,
        };

        var enc = try q.encodeMatrixBlkWith(
            allocator,
            engram_quant.WKV_CODEC_ID,
            cur_rows,
            cols,
            decoded[0..cur_elems],
            0,
            null,
        );
        defer enc.deinit(allocator);
        if (enc.blk_scale != null) return error.UnexpectedEngramBlkScale;
        const expected_words = try engramMulUsize(
            try engramMulUsize(cur_rows / 16, n_kt),
            engram_quant.WKV_N_WORDS,
        );
        if (enc.codes.len != expected_words or
            enc.tile_code_id.len != cur_rows / 16 or
            enc.row_scale.len != cur_rows)
        {
            return error.InvalidPlain8Encoding;
        }
        for (enc.tile_code_id) |tile_code_id| {
            if (tile_code_id != engram_quant.WKV_CODEC_ID) return error.InvalidPlain8Encoding;
        }

        const row_tile_start = row_start / 16;
        const code_word_offset = try engramMulUsize(
            try engramMulUsize(row_tile_start, n_kt),
            engram_quant.WKV_N_WORDS,
        );
        const code_byte_offset = try engramMulU64(try engramToU64(code_word_offset), 4);
        try writer.writeSlice(codes_index, code_byte_offset, std.mem.sliceAsBytes(enc.codes));
        try writer.writeSlice(tile_id_index, try engramToU64(row_tile_start), enc.tile_code_id);
        const row_scale_offset = try engramMulU64(try engramToU64(row_start), 4);
        try writer.writeSlice(row_scale_index, row_scale_offset, std.mem.sliceAsBytes(enc.row_scale));
        row_start += cur_rows;
    }
}

fn quantizeEngram(
    allocator: std.mem.Allocator,
    io: std.Io,
    cli: *const EngramCli,
) !void {
    const config_path = cli.config_path.?;
    const out_dir = cli.out_dir.?;

    const wkv_spec = profiles.codecById(engram_quant.WKV_CODEC_ID) catch return error.InvalidEngramWkvCodec;
    if (!std.mem.eql(u8, wkv_spec.name, engram_quant.WKV_CODEC_NAME) or
        @as(usize, wkv_spec.n_words) != engram_quant.WKV_N_WORDS)
    {
        return error.InvalidEngramWkvCodec;
    }
    _ = profiles.requireWritableVersion(.v6_2) catch return error.EngramFormatNotWritable;

    const inputs_storage = [_][]const u8{cli.source_path orelse ""};
    const inputs: []const []const u8 = if (cli.shards.items.len != 0)
        cli.shards.items
    else blk: {
        if (cli.source_path == null) return error.InvalidQuantizeEngramArguments;
        break :blk inputs_storage[0..1];
    };

    var source = try engram_source.EngramSource.open(allocator, io, inputs, config_path);
    defer source.deinit();
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var meta_arena = std.heap.ArenaAllocator.init(allocator);
    defer meta_arena.deinit();
    const meta = meta_arena.allocator();

    var results: std.ArrayList(EngramLayerResult) = .empty;
    defer results.deinit(meta);
    var entries: std.ArrayList(engram_quant.IndexEntry) = .empty;
    defer entries.deinit(meta);

    const layer_count = source.layerCount();
    if (layer_count == 0) return error.MissingEngramTensors;

    var layer_index: usize = 0;
    while (layer_index < layer_count) : (layer_index += 1) {
        const info = source.layerAt(layer_index);
        const layer_id = info.layer;
        const embed_weight = source.tensorFor(layer_index, .embed_weight);
        const embed_scale = source.tensorFor(layer_index, .embed_scale);
        const wkv_weight = source.tensorFor(layer_index, .wkv_weight);
        const wkv_scale = source.tensorFor(layer_index, .wkv_scale);
        const q_weight = source.tensorFor(layer_index, .q_weight);
        const k_weight = source.tensorFor(layer_index, .k_weight);

        const embed_rows = info.embed_rows;
        const embed_cols = info.embed_cols;
        const wkv_rows = info.wkv_rows;
        const wkv_cols = info.wkv_cols;
        const embed_row_i8_len = try engramMulUsize(embed_rows, embed_cols);
        const embed_row_scale_len = try engramMulUsize(embed_rows, 2);
        const wkv_n_rt = wkv_rows / 16;
        const wkv_n_kt = wkv_cols / 16;
        const wkv_codes_words = try engramMulUsize(
            try engramMulUsize(wkv_n_rt, wkv_n_kt),
            engram_quant.WKV_N_WORDS,
        );
        const wkv_codes_len = try engramMulUsize(wkv_codes_words, 4);
        const wkv_tile_id_len = wkv_n_rt;
        const wkv_row_scale_len = try engramMulUsize(wkv_rows, 4);
        const q_len = q_weight.data_len;
        const k_len = k_weight.data_len;

        const embed_i8_shape = try meta.dupe(usize, &.{ embed_rows, embed_cols });
        const embed_scale_shape = try meta.dupe(usize, &.{embed_rows});
        const wkv_codes_shape = try meta.dupe(usize, &.{wkv_codes_words});
        const wkv_ids_shape = try meta.dupe(usize, &.{wkv_n_rt});
        const wkv_scale_shape = try meta.dupe(usize, &.{wkv_rows});
        const q_shape = try meta.dupe(usize, q_weight.shape);
        const k_shape = try meta.dupe(usize, k_weight.shape);

        const embed_i8_name = try engram_quant.embedRowI8TensorName(meta, layer_id);
        const embed_scale_name = try engram_quant.embedRowScaleTensorName(meta, layer_id);
        const wkv_codes_name = try engram_quant.wkvCodesTensorName(meta, layer_id);
        const wkv_ids_name = try engram_quant.wkvTileCodeIdTensorName(meta, layer_id);
        const wkv_scale_name = try engram_quant.wkvRowScaleTensorName(meta, layer_id);

        const embed_row_i8_bytes = try engramToU64(embed_row_i8_len);
        const embed_row_scale_bytes = try engramToU64(embed_row_scale_len);
        const wkv_codes_bytes = try engramToU64(wkv_codes_len);
        const wkv_tile_id_bytes = try engramToU64(wkv_tile_id_len);
        const wkv_row_scale_bytes = try engramToU64(wkv_row_scale_len);
        const q_bytes = try engramToU64(q_len);
        const k_bytes = try engramToU64(k_len);

        const out_tensors = [_]engram_quant.OutputTensor{
            .{ .name = embed_i8_name, .dtype = "I8", .shape = embed_i8_shape, .bytes = embed_row_i8_bytes },
            .{ .name = embed_scale_name, .dtype = "F16", .shape = embed_scale_shape, .bytes = embed_row_scale_bytes },
            .{ .name = wkv_codes_name, .dtype = "I32", .shape = wkv_codes_shape, .bytes = wkv_codes_bytes },
            .{ .name = wkv_ids_name, .dtype = "U8", .shape = wkv_ids_shape, .bytes = wkv_tile_id_bytes },
            .{ .name = wkv_scale_name, .dtype = "F32", .shape = wkv_scale_shape, .bytes = wkv_row_scale_bytes },
            .{ .name = q_weight.name, .dtype = "BF16", .shape = q_shape, .bytes = q_bytes },
            .{ .name = k_weight.name, .dtype = "BF16", .shape = k_shape, .bytes = k_bytes },
        };

        var shard_name_buf: [engram_quant.SHARD_NAME_BUF_LEN]u8 = undefined;
        const shard_name_raw = try engram_quant.shardFileName(&shard_name_buf, layer_index, layer_count);
        const shard_name = try meta.dupe(u8, shard_name_raw);
        const shard_path = try std.fs.path.join(meta, &.{ out_dir, shard_name });

        var writer = try engram_quant.StreamWriter.create(allocator, io, shard_path, out_tensors[0..]);
        errdefer writer.abort();
        defer writer.deinit();

        try streamEngramEmbed(
            allocator,
            &source,
            info,
            embed_weight,
            embed_scale,
            &writer,
            0,
            1,
            cli.chunk_rows,
        );
        try streamEngramWkv(
            allocator,
            &source,
            info,
            wkv_weight,
            wkv_scale,
            &writer,
            2,
            3,
            4,
            cli.wkv_chunk_rows,
        );
        {
            const q_data = try source.readTensorAlloc(allocator, q_weight);
            defer allocator.free(q_data);
            try writer.writeAll(5, q_data);
        }
        {
            const k_data = try source.readTensorAlloc(allocator, k_weight);
            defer allocator.free(k_data);
            try writer.writeAll(6, k_data);
        }
        try writer.finish();
        const shard_bytes = writer.totalBytes();
        const payload_bytes = writer.payloadBytes();

        try entries.append(meta, .{ .tensor_name = embed_i8_name, .shard_name = shard_name, .payload_bytes = embed_row_i8_bytes });
        try entries.append(meta, .{ .tensor_name = embed_scale_name, .shard_name = shard_name, .payload_bytes = embed_row_scale_bytes });
        try entries.append(meta, .{ .tensor_name = wkv_codes_name, .shard_name = shard_name, .payload_bytes = wkv_codes_bytes });
        try entries.append(meta, .{ .tensor_name = wkv_ids_name, .shard_name = shard_name, .payload_bytes = wkv_tile_id_bytes });
        try entries.append(meta, .{ .tensor_name = wkv_scale_name, .shard_name = shard_name, .payload_bytes = wkv_row_scale_bytes });
        try entries.append(meta, .{ .tensor_name = q_weight.name, .shard_name = shard_name, .payload_bytes = q_bytes });
        try entries.append(meta, .{ .tensor_name = k_weight.name, .shard_name = shard_name, .payload_bytes = k_bytes });

        try results.append(meta, .{
            .layer = layer_id,
            .shard_name = shard_name,
            .shard_bytes = shard_bytes,
            .payload_bytes = payload_bytes,
            .embed_rows = embed_rows,
            .embed_cols = embed_cols,
            .wkv_rows = wkv_rows,
            .wkv_cols = wkv_cols,
            .embed_row_i8_bytes = embed_row_i8_bytes,
            .embed_row_scale_bytes = embed_row_scale_bytes,
            .wkv_codes_words = wkv_codes_words,
            .wkv_codes_bytes = wkv_codes_bytes,
            .wkv_tile_code_id_bytes = wkv_tile_id_bytes,
            .wkv_row_scale_bytes = wkv_row_scale_bytes,
            .q_weight_bytes = q_bytes,
            .k_weight_bytes = k_bytes,
        });
        std.debug.print("quantize-engram: layer {d} -> {s} ({d} bytes, {d} payload bytes)\n", .{
            layer_id, shard_name, shard_bytes, payload_bytes,
        });
    }

    try engram_quant.writeIndexFile(allocator, io, out_dir, entries.items);
    const default_manifest_path = try std.fs.path.join(meta, &.{ out_dir, engram_quant.MANIFEST_FILE_NAME });
    const manifest_path = if (cli.report_path) |report| try meta.dupe(u8, report) else default_manifest_path;
    const manifest_bytes = try buildEngramManifest(meta, cli, &source, results.items, entries.items);
    try engram_quant.writeFileBytes(io, manifest_path, manifest_bytes);
    if (!std.mem.eql(u8, manifest_path, default_manifest_path)) {
        try engram_quant.writeFileBytes(io, default_manifest_path, manifest_bytes);
    }
    var total_payload: u64 = 0;
    for (results.items) |result| {
        total_payload = std.math.add(u64, total_payload, result.payload_bytes) catch return error.TotalSizeOverflow;
    }
    std.debug.print(
        "quantize-engram: wrote {d} shards, {d} output tensors, {d} payload bytes to {s}\n",
        .{ results.items.len, entries.items.len, total_payload, out_dir },
    );
}

fn engramWriteJsonString(w: *std.Io.Writer, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| {
        switch (c) {
            '"' => try w.writeAll("\\\""),
            '\\' => try w.writeAll("\\\\"),
            '\n' => try w.writeAll("\\n"),
            '\r' => try w.writeAll("\\r"),
            '\t' => try w.writeAll("\\t"),
            0...8, 11, 12, 14...31 => {
                const hex = "0123456789abcdef";
                try w.writeAll("\\u00");
                try w.writeByte(hex[c >> 4]);
                try w.writeByte(hex[c & 0x0f]);
            },
            else => try w.writeByte(c),
        }
    }
    try w.writeByte('"');
}

fn buildEngramManifest(
    allocator: std.mem.Allocator,
    cli: *const EngramCli,
    source: *const engram_source.EngramSource,
    results: []const EngramLayerResult,
    entries: []const engram_quant.IndexEntry,
) ![]const u8 {
    var out = std.Io.Writer.Allocating.init(allocator);
    const w = &out.writer;
    try w.writeAll("{\n");
    try w.writeAll("  \"schema\": \"engram_plain8_manifest_v1\",\n");
    try w.writeAll("  \"format_version\": \"6.2\",\n");
    try w.writeAll("  \"embed_format\": \"int8row\",\n");
    try w.writeAll("  \"embed_container\": \"hi2v5_row\",\n");
    try w.writeAll("  \"wkv_codec\": \"plain8\",\n");
    try w.print("  \"wkv_codec_id\": {d},\n", .{engram_quant.WKV_CODEC_ID});
    try w.writeAll("  \"counted_in_body_bpw\": false,\n");

    try w.writeAll("  \"source\": {\n");
    try w.writeAll("    \"config\": ");
    try engramWriteJsonString(w, cli.config_path.?);
    try w.writeAll(",\n");
    try w.print("    \"shard_count\": {d},\n", .{source.shardCount()});
    try w.writeAll("    \"shards\": [");
    for (0..source.shardCount()) |i| {
        if (i != 0) try w.writeAll(", ");
        try engramWriteJsonString(w, source.shardPath(i));
    }
    try w.writeAll("],\n");
    try w.print("    \"tensor_count\": {d},\n", .{source.tensorCount()});
    try w.print("    \"layer_count\": {d},\n", .{source.layerCount()});
    try w.print("    \"metadata_bytes_read\": {d},\n", .{source.stats.metadataBytesRead()});
    try w.print("    \"payload_bytes_read\": {d},\n", .{source.stats.payload_bytes_read});
    try w.print("    \"payload_reads\": {d}\n", .{source.stats.payload_reads});
    try w.writeAll("  },\n");

    try w.writeAll("  \"options\": {\n");
    try w.print("    \"chunk_rows\": {d},\n", .{cli.chunk_rows});
    try w.print("    \"wkv_chunk_rows\": {d},\n", .{cli.wkv_chunk_rows});
    try w.writeAll("    \"embed_format\": ");
    try engramWriteJsonString(w, cli.embed_format);
    try w.writeAll(",\n    \"wkv_codec\": ");
    try engramWriteJsonString(w, cli.wkv_codec);
    try w.writeAll("\n  },\n");

    try w.writeAll("  \"shards\": [\n");
    for (results, 0..) |result, i| {
        try w.writeAll("    {\"layer\": ");
        try w.print("{d}", .{result.layer});
        try w.writeAll(", \"name\": ");
        try engramWriteJsonString(w, result.shard_name);
        try w.print(
            ", \"bytes\": {d}, \"payload_bytes\": {d}, \"embed_rows\": {d}, \"embed_cols\": {d}, \"wkv_rows\": {d}, \"wkv_cols\": {d}, \"embed_row_i8_bytes\": {d}, \"embed_row_scale_bytes\": {d}, \"wkv_codes_words\": {d}, \"wkv_codes_bytes\": {d}, \"wkv_tile_code_id_bytes\": {d}, \"wkv_row_scale_bytes\": {d}, \"q_weight_bytes\": {d}, \"k_weight_bytes\": {d}",
            .{
                result.shard_bytes,
                result.payload_bytes,
                result.embed_rows,
                result.embed_cols,
                result.wkv_rows,
                result.wkv_cols,
                result.embed_row_i8_bytes,
                result.embed_row_scale_bytes,
                result.wkv_codes_words,
                result.wkv_codes_bytes,
                result.wkv_tile_code_id_bytes,
                result.wkv_row_scale_bytes,
                result.q_weight_bytes,
                result.k_weight_bytes,
            },
        );
        try w.writeByte('}');
        if (i + 1 < results.len) try w.writeByte(',');
        try w.writeByte('\n');
    }
    try w.writeAll("  ],\n");

    try w.writeAll("  \"output_tensors\": [\n");
    for (entries, 0..) |entry, i| {
        try w.writeAll("    {\"name\": ");
        try engramWriteJsonString(w, entry.tensor_name);
        try w.writeAll(", \"shard\": ");
        try engramWriteJsonString(w, entry.shard_name);
        try w.print(", \"payload_bytes\": {d}", .{entry.payload_bytes});
        try w.writeByte('}');
        if (i + 1 < entries.len) try w.writeByte(',');
        try w.writeByte('\n');
    }
    try w.writeAll("  ],\n");

    var total_payload: u64 = 0;
    var total_shard_bytes: u64 = 0;
    for (results) |result| {
        total_payload = std.math.add(u64, total_payload, result.payload_bytes) catch return error.TotalSizeOverflow;
        total_shard_bytes = std.math.add(u64, total_shard_bytes, result.shard_bytes) catch return error.TotalSizeOverflow;
    }
    try w.writeAll("  \"totals\": {\n");
    try w.print("    \"source_tensors\": {d},\n", .{source.tensorCount()});
    try w.print("    \"output_tensors\": {d},\n", .{entries.len});
    try w.print("    \"shard_count\": {d},\n", .{results.len});
    try w.print("    \"payload_bytes\": {d},\n", .{total_payload});
    try w.print("    \"shard_bytes\": {d}\n", .{total_shard_bytes});
    try w.writeAll("  }\n}\n");
    return out.written();
}

const BenchCli = struct {
    n_tiles: usize = 64,
    iters: usize = 1,
    cid: u8 = 2,
    kfd_hsaco: ?[]const u8 = null,
    gpus: ?[]const u8 = null,
    verify: bool = false,
};

fn parseBenchCli(raw: []const []const u8) !BenchCli {
    var cli = BenchCli{};
    var pos_count: usize = 0;
    var i: usize = 0;
    while (i < raw.len) : (i += 1) {
        const a = raw[i];
        if (std.mem.eql(u8, a, "--kfd-hsaco") or std.mem.eql(u8, a, "--kfd_hsaco")) {
            if (i + 1 >= raw.len) return error.MissingValueForKfdHsacoOption;
            i += 1;
            if (raw[i].len == 0) return error.InvalidValueForKfdHsacoOption;
            cli.kfd_hsaco = raw[i];
        } else if (std.mem.startsWith(u8, a, "--kfd-hsaco=") or std.mem.startsWith(u8, a, "--kfd_hsaco=")) {
            const eq = std.mem.indexOfScalar(u8, a, '=').?;
            const v = a[eq + 1 ..];
            if (v.len == 0) return error.InvalidValueForKfdHsacoOption;
            cli.kfd_hsaco = v;
        } else if (std.mem.eql(u8, a, "--gpus")) {
            if (i + 1 >= raw.len) return error.MissingValueForGpusOption;
            i += 1;
            if (raw[i].len == 0) return error.InvalidValueForGpusOption;
            cli.gpus = raw[i];
        } else if (std.mem.startsWith(u8, a, "--gpus=")) {
            const v = a["--gpus=".len..];
            if (v.len == 0) return error.InvalidValueForGpusOption;
            cli.gpus = v;
        } else if (std.mem.eql(u8, a, "--codec")) {
            if (i + 1 >= raw.len) return error.MissingValueForCodecOption;
            i += 1;
            cli.cid = (try profiles.codecByName(raw[i])).code_id;
        } else if (std.mem.startsWith(u8, a, "--codec=")) {
            cli.cid = (try profiles.codecByName(a["--codec=".len..])).code_id;
        } else if (std.mem.eql(u8, a, "--cid")) {
            if (i + 1 >= raw.len) return error.MissingValueForCodecOption;
            i += 1;
            cli.cid = try std.fmt.parseInt(u8, raw[i], 10);
        } else if (std.mem.startsWith(u8, a, "--cid=")) {
            cli.cid = try std.fmt.parseInt(u8, a["--cid=".len..], 10);
        } else if (std.mem.eql(u8, a, "--iters")) {
            if (i + 1 >= raw.len) return error.MissingValueForItersOption;
            i += 1;
            cli.iters = try std.fmt.parseInt(usize, raw[i], 10);
        } else if (std.mem.startsWith(u8, a, "--iters=")) {
            cli.iters = try std.fmt.parseInt(usize, a["--iters=".len..], 10);
        } else if (std.mem.eql(u8, a, "--verify")) {
            cli.verify = true;
        } else if (std.mem.startsWith(u8, a, "--")) {
            std.debug.print("bench error: unknown option {s}\n", .{a});
            return error.UnknownOptionForQuantizerCli;
        } else {
            if (pos_count > 0) return error.TooManyPositionalArgumentsForQuantizerCli;
            cli.n_tiles = try std.fmt.parseInt(usize, a, 10);
            pos_count += 1;
        }
    }
    if (cli.n_tiles == 0 or cli.iters == 0) return error.InvalidCount;
    return cli;
}

fn runBenchCli(allocator: std.mem.Allocator, io: std.Io, raw_args: []const []const u8) !void {
    const cli = try parseBenchCli(raw_args);
    const spec = try v6.codeSpec(cli.cid);
    const nw: usize = spec.n_words;

    if (cli.kfd_hsaco) |hsaco_dir| {
        if (comptime !build_options.kfd_available) {
            std.debug.print("quantizer error: --kfd-hsaco requires a Linux build\n", .{});
            return error.KfdHsacoRequiresLinuxBuild;
        }
        const gpu_indices = try resolveKfdGpus(allocator, cli.gpus);
        defer allocator.free(gpu_indices);

        var pool = try KfdMultiRuntime.init(allocator, io, hsaco_dir, gpu_indices);
        defer pool.deinit();

        const per_worker_tiles = (cli.n_tiles + pool.workers.len - 1) / pool.workers.len;
        try pool.prewarmAll(per_worker_tiles, per_worker_tiles * 16, nw, 0);

        const targets = try allocator.alloc(f32, cli.n_tiles * 256);
        defer allocator.free(targets);
        const qv = try allocator.alloc(i8, cli.n_tiles * 256);
        defer allocator.free(qv);
        const words = try allocator.alloc(u32, cli.n_tiles * nw);
        defer allocator.free(words);

        var prng = std.Random.DefaultPrng.init(0x7e11_2026);
        const rand = prng.random();
        for (targets) |*x| x.* = rand.floatNorm(f32) * 5.196;

        // Warmup dispatch before timing so queues/clocks are active.
        try pool.encodeBatchParallel(cli.cid, targets, qv, words);

        var ts0: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
        for (0..cli.iters) |_| {
            try pool.encodeBatchParallel(cli.cid, targets, qv, words);
        }
        var ts1: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);

        if (cli.verify) {
            var cpu_q: [256]i8 = undefined;
            const cpu_words = try allocator.alloc(u32, nw);
            defer allocator.free(cpu_words);
            for (0..cli.n_tiles) |t| {
                const tp: *const [256]f32 = @ptrCast(targets[t * 256 ..][0..256].ptr);
                try q.encodeTile(allocator, cli.cid, tp, &cpu_q, cpu_words);
                if (!std.mem.eql(i8, &cpu_q, qv[t * 256 ..][0..256]) or
                    !std.mem.eql(u32, cpu_words, words[t * nw ..][0..nw]))
                {
                    std.debug.print("bench verify mismatch at tile {d} cid {d}\n", .{ t, cli.cid });
                    return error.KfdVerifyMismatch;
                }
            }
        }

        const total_tiles = cli.n_tiles * cli.iters;
        const dt_ns: f64 = @floatFromInt((ts1.sec - ts0.sec) * 1_000_000_000 + (ts1.nsec - ts0.nsec));
        std.debug.print("{d} tiles in {d:.3} s ({d:.3} ms/tile, {d:.1} tiles/s) [kfd gpus={d} cid={d}{s}]\n", .{
            total_tiles,
            dt_ns / 1e9,
            dt_ns / (1e6 * @as(f64, @floatFromInt(total_tiles))),
            @as(f64, @floatFromInt(total_tiles)) / (dt_ns / 1e9),
            gpu_indices.len,
            cli.cid,
            if (cli.verify) " verified" else "",
        });
        return;
    }

    var target: [256]f32 = undefined;
    var qv: [256]i8 = undefined;
    var words: [64]u32 = undefined;
    for (0..256) |i| {
        target[i] = @as(f32, @floatFromInt(@as(i32, @intCast((i * 37) % 17)) - 8)) / 4.0;
    }
    const total_tiles = cli.n_tiles * cli.iters;
    var ts0: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts0);
    var i: usize = 0;
    while (i < total_tiles) : (i += 1) {
        try q.encodeTile(allocator, cli.cid, &target, &qv, words[0..nw]);
    }
    var ts1: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts1);
    const dt_ns: f64 = @floatFromInt((ts1.sec - ts0.sec) * 1_000_000_000 + (ts1.nsec - ts0.nsec));
    std.debug.print("{d} tiles in {d:.3} s ({d:.3} ms/tile, {d:.1} tiles/s)\n", .{
        total_tiles,
        dt_ns / 1e9,
        dt_ns / (1e6 * @as(f64, @floatFromInt(total_tiles))),
        @as(f64, @floatFromInt(total_tiles)) / (dt_ns / 1e9),
    });
}

fn runQuantizeEngramCli(
    allocator: std.mem.Allocator,
    io: std.Io,
    raw_args: []const []const u8,
) !void {
    var cli = parseEngramCli(allocator, raw_args) catch |err| {
        std.debug.print("quantize-engram error: {s}\n{s}", .{ @errorName(err), engram_usage });
        return err;
    };
    defer cli.deinit(allocator);
    if (cli.help) {
        std.debug.print("{s}", .{engram_usage});
        return;
    }
    quantizeEngram(allocator, io, &cli) catch |err| {
        std.debug.print("quantize-engram error: {s}\n", .{@errorName(err)});
        return err;
    };
}

pub fn main(init: std.process.Init) !void {
    const alloc = std.heap.c_allocator;
    var args = std.process.Args.iterate(init.minimal.args);
    _ = args.next();
    const cmd = args.next() orelse "selftest";
    if (std.mem.eql(u8, cmd, "mcp")) {
        try runMcpStdio(alloc, init.io, &args);
        return;
    }
    if (std.mem.eql(u8, cmd, "quantize-engram")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try runQuantizeEngramCli(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "bench")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try runBenchCli(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "inspect")) {
        const path = args.next() orelse return error.MissingPath;
        var sf = try sfp.SafetensorsFile.open(alloc, init.io, path);
        defer sf.deinit();
        for (sf.tensors) |tm| {
            std.debug.print("{s}\t{s}\t[", .{ tm.name, tm.dtype.name() });
            for (tm.shapeSlice(), 0..) |d, i| {
                if (i != 0) std.debug.print(",", .{});
                std.debug.print("{d}", .{d});
            }
            std.debug.print("]\t{d} bytes\n", .{tm.data_off_end - tm.data_off_start});
        }
        return;
    }
    if (std.mem.eql(u8, cmd, "verify-model")) {
        const src_path = args.next() orelse return error.MissingPath;
        const quant_path = args.next() orelse return error.MissingQuantPath;
        try verify.run(alloc, init.io, src_path, quant_path);
        return;
    }
    if (std.mem.eql(u8, cmd, "dequant-model")) {
        const usage = "usage: hi2-zig dequant-model <quant.safetensors> <out_dir>\n";
        const quant_path = args.next() orelse {
            std.debug.print("dequant-model error: missing <quant.safetensors> and <out_dir>\n{s}", .{usage});
            return error.MissingPath;
        };
        if (std.mem.eql(u8, quant_path, "--help") or
            std.mem.eql(u8, quant_path, "-h"))
        {
            std.debug.print("{s}", .{usage});
            return;
        }
        const out_dir = args.next() orelse {
            std.debug.print("dequant-model error: missing <out_dir>\n{s}", .{usage});
            return error.MissingOutput;
        };
        if (args.next() != null) {
            std.debug.print("dequant-model error: unexpected extra arguments\n{s}", .{usage});
            return error.TooManyArgumentsForDequantModel;
        }
        var stderr_buf: [4096]u8 = undefined;
        var stderr_writer = std.Io.File.stderr().writerStreaming(init.io, &stderr_buf);
        defer stderr_writer.interface.flush() catch {};
        _ = try dequant.dequantModel(alloc, quant_path, out_dir, &stderr_writer.interface);
        return;
    }
    if (std.mem.eql(u8, cmd, "hessian-accumulate")) {
        const x_path = args.next() orelse return error.MissingPath;
        const h_path = args.next() orelse return error.MissingOutput;
        const m_s = args.next() orelse return error.MissingHessianRows;
        const k_s = args.next() orelse return error.MissingHessianCols;
        if (args.next() != null) return error.TooManyArgumentsForHessianAccumulate;
        const m = std.fmt.parseInt(usize, m_s, 10) catch return error.InvalidHessianDimensions;
        const k = std.fmt.parseInt(usize, k_s, 10) catch return error.InvalidHessianDimensions;
        if (m == 0 or k == 0 or m > std.math.maxInt(u32) or k > std.math.maxInt(u32))
            return error.InvalidHessianShape;
        const x_elems = std.math.mul(usize, m, k) catch return error.InvalidHessianShape;
        const h_elems = std.math.mul(usize, k, k) catch return error.InvalidHessianShape;
        const x_bytes = std.math.mul(usize, x_elems, @sizeOf(f32)) catch return error.InvalidHessianShape;
        const read_limit = std.math.add(usize, x_bytes, 1) catch return error.InvalidHessianShape;
        const x_raw = readRawF32Bytes(alloc, init.io, x_path, read_limit) catch |err| switch (err) {
            error.StreamTooLong => return error.InvalidHessianInputSize,
            else => return err,
        };
        defer alloc.free(x_raw);
        if (x_raw.len != x_bytes) return error.InvalidHessianInputSize;
        const x: []const f32 = std.mem.bytesAsSlice(f32, x_raw);
        const h = try alloc.alloc(f32, h_elems);
        defer alloc.free(h);
        const used_metal = try accumulateHessian(alloc, init.io, x, h, m, k);
        try writeRawF32File(init.io, h_path, h);
        std.debug.print("hessian-accumulate: {d}x{d} -> {s} ({d}x{d}, {s})\n", .{
            m, k, h_path, k, k, if (used_metal) "metal-nax" else "cpu",
        });
        return;
    }
    if (std.mem.eql(u8, cmd, "qad-model")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try runQadModelCli(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "eval-v7")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try eval_v7.runCli(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "fitq2-convert")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try fitq2_convert.runCli(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "eval-glimmer")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try glimmer_eval.runCli(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "eval-qwen35")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try qwen35_eval.runCli(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "eval-qwen4")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try qwen4_eval.runCli(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "test-metal-v7")) {
        try eval_v7.runMetalParityCheck(alloc, init.io);
        return;
    }
    if (std.mem.eql(u8, cmd, "qad-dsv41")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try port.qad_dsv41_run.runCli(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "qad-mistral5")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        // Use libc malloc (per-thread arenas) for multi-threaded QAD to avoid SmpAllocator/mmap_lock contention.
        const qad_alloc = if (comptime build_options.kfd_available or build_options.metal_available)
            std.heap.c_allocator
        else
            alloc;
        try port.qad_mistral5_run.runCli(qad_alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "qad-qwen4")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        const qad_alloc = if (comptime build_options.kfd_available or build_options.metal_available)
            std.heap.c_allocator
        else
            alloc;
        if (comptime build_options.metal_available) {
            if (eval_v7.resolveGenericMetalMslPath(qad_alloc, init.io)) |msl| {
                defer qad_alloc.free(msl);
                std.debug.print("qad-qwen4: metal_viterbi=ON ({s})\n", .{msl});
                var mc = eval_v7.MetalV7Ctx{ .msl_path = msl };
                try port.qad_qwen4_run.runCliWithEncoder(
                    qad_alloc,
                    init.io,
                    raw_args.items,
                    eval_v7.metalWeightedBatchEncode,
                    @ptrCast(&mc),
                );
                return;
            }
            std.debug.print("qad-qwen4: WARNING metal_viterbi=OFF (viterbi_u24_generic.metal not found; falling back to CPU)\n", .{});
        }
        try port.qad_qwen4_run.runCli(qad_alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "qad-inkling2")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        const qad_alloc = if (comptime build_options.kfd_available or build_options.metal_available)
            std.heap.c_allocator
        else
            alloc;
        if (comptime build_options.metal_available) {
            if (eval_v7.resolveGenericMetalMslPath(qad_alloc, init.io)) |msl| {
                defer qad_alloc.free(msl);
                std.debug.print("qad-inkling2: metal_viterbi=ON ({s})\n", .{msl});
                var mc = eval_v7.MetalV7Ctx{ .msl_path = msl };
                try port.qad_inkling2_run.runCliWithEncoder(
                    qad_alloc,
                    init.io,
                    raw_args.items,
                    eval_v7.metalWeightedBatchEncode,
                    @ptrCast(&mc),
                );
                return;
            }
            std.debug.print("qad-inkling2: WARNING metal_viterbi=OFF (viterbi_u24_generic.metal not found; falling back to CPU)\n", .{});
        }
        try port.qad_inkling2_run.runCli(qad_alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "qad-mistral5-v7")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        const qad_alloc = if (comptime build_options.kfd_available or build_options.metal_available)
            std.heap.c_allocator
        else
            alloc;
        if (comptime build_options.metal_available) {
            if (eval_v7.resolveGenericMetalMslPath(qad_alloc, init.io)) |msl| {
                defer qad_alloc.free(msl);
                std.debug.print("qad-mistral5-v7: metal_viterbi=ON ({s})\n", .{msl});
                var mc = eval_v7.MetalV7Ctx{ .msl_path = msl };
                try port.qad_mistral5_v7_run.runCliWithEncoder(
                    qad_alloc,
                    init.io,
                    raw_args.items,
                    eval_v7.metalWeightedBatchEncode,
                    @ptrCast(&mc),
                );
                return;
            }
            std.debug.print("qad-mistral5-v7: WARNING metal_viterbi=OFF (viterbi_u24_generic.metal not found; falling back to CPU)\n", .{});
        }
        try port.qad_mistral5_v7_run.runCli(qad_alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "qad-glimmer")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        const qad_alloc = if (comptime build_options.kfd_available or build_options.metal_available)
            std.heap.c_allocator
        else
            alloc;
        if (comptime build_options.metal_available) {
            if (eval_v7.resolveGenericMetalMslPath(qad_alloc, init.io)) |msl| {
                defer qad_alloc.free(msl);
                std.debug.print("qad-glimmer: metal_viterbi=ON ({s})\n", .{msl});
                var mc = eval_v7.MetalV7Ctx{ .msl_path = msl };
                try port.qad_glimmer_run.runCliWithEncoder(
                    qad_alloc,
                    init.io,
                    raw_args.items,
                    eval_v7.metalWeightedBatchEncode,
                    @ptrCast(&mc),
                );
                return;
            }
            std.debug.print("qad-glimmer: WARNING metal_viterbi=OFF (viterbi_u24_generic.metal not found; falling back to CPU)\n", .{});
        }
        try port.qad_glimmer_run.runCli(qad_alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "expert-plan")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        try expert_plan.run(alloc, init.io, raw_args.items);
        return;
    }
    if (std.mem.eql(u8, cmd, "quantize-tensor")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        var cli = try parseQuantCli(alloc, raw_args.items);
        defer cli.deinit(alloc);
        if (cli.positional.items.len < 1) return error.MissingPath;
        const path = cli.positional.items[0];
        if (cli.positional.items.len < 2) return error.MissingTensor;
        const tensor_name = cli.positional.items[1];
        if (cli.positional.items.len < 3) return error.MissingOutput;
        const out_path = cli.positional.items[2];
        const opts = try resolveQuantOptions(&cli, 3);
        try enforceProductionPolicy(&opts);
        if (opts.shard_bytes != null) return error.ShardBytesOptionOnlySupportedForQuantizeModel;
        if (opts.text_only or opts.exclude_tensors != null) {
            return error.TextOnlyOptionsOnlySupportedForQuantizeModel;
        }
        _ = try profiles.requireWritableVersion(OUTPUT_FORMAT_VERSION);
        if (opts.format == .hi4) {
            try quantizeTensorHi4(alloc, init.io, path, tensor_name, out_path, &opts);
            return;
        }
        const low_id: u8 = if (opts.codec_plan) |p| p.low_id else opts.codec_id;
        const high_id: u8 = if (opts.codec_plan) |p| p.high_id else opts.codec_id;
        const high_frac: f64 = if (opts.codec_plan) |p| p.high_frac else 0.0;
        if (!std.math.isFinite(high_frac) or high_frac < 0.0 or high_frac > 1.0)
            return error.InvalidCodecPlan;
        _ = try profiles.codecById(low_id);
        _ = try profiles.codecById(high_id);
        const mixed_plan = low_id != high_id and high_frac > 0.0 and high_frac < 1.0;
        const blk_k = opts.blk_k;
        const do_qad = opts.qad;
        const hess_path = opts.hessian;
        if (mixed_plan and hess_path != null) return error.MixedCodePlanUnsupportedWithHessian;
        q.setPlain8AmaxScale(opts.plain8_amax_scale);
        defer q.setPlain8AmaxScale(false);
        if (opts.beam_set or opts.exact_beam_set) {
            if (comptime build_options.metal_available) {
                kir_metal_set_beam_mode(opts.metal_beam, opts.exact_beam);
            }
        }
        var batches = QuantBatchSet{};
        defer batches.deinit(alloc);
        try batches.init(alloc, init.io, low_id, high_id, opts.kfd_hsaco, opts.gpus);
        const codec_ctx = batches.codecContext(low_id, high_id);
        var sf = try sfp.SafetensorsFile.open(alloc, init.io, path);
        defer sf.deinit();
        const meta = sf.get(tensor_name) orelse return error.TensorNotFound;
        if (meta.ndim != 2) return error.Expected2D;
        const rows = meta.shape[0];
        const cols = meta.shape[1];
        if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 128 != 0)
            return error.InvalidMatrixShape;
        try batches.prewarmKfd(
            (rows / 16) * (cols / 16),
            rows,
            64,
            if (blk_k != 0) rows * (cols / blk_k) else 0,
        );
        const n: usize = rows * cols;
        const data = try alloc.alloc(f32, n);
        defer alloc.free(data);
        const bytes = sf.data(meta);
        switch (meta.dtype) {
            .f32 => {
                const src: [*]const f32 = @ptrCast(@alignCast(bytes.ptr));
                @memcpy(data, src[0..n]);
            },
            .f16 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
                    data[i] = @floatCast(@as(f16, @bitCast(bits)));
                }
            },
            .bf16 => {
                for (0..n) |i| {
                    const bits = std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little);
                    data[i] = @bitCast(@as(u32, bits) << 16);
                }
            },
            else => return error.UnsupportedDType,
        }
        var strip_ids_owned: ?[]u8 = null;
        defer if (strip_ids_owned) |s| alloc.free(s);
        var strip_ids: []const u8 = &[_]u8{};
        var single_cid: ?u8 = null;
        if (mixed_plan) {
            const n_rt = rows / 16;
            const ids = try alloc.alloc(u8, n_rt);
            strip_ids_owned = ids;
            @memset(ids, low_id);
            const target_high = high_frac * @as(f64, @floatFromInt(rows * cols));
            const strip_weight = @as(f64, @floatFromInt(16 * cols));
            var n_high: usize = if (target_high > 0.0)
                @intFromFloat(@floor(target_high / strip_weight + 0.5))
            else
                0;
            if (n_high > n_rt) n_high = n_rt;
            for (0..n_high) |i| ids[i] = high_id;
            strip_ids = ids;
            var uniform = true;
            for (ids[1..]) |id| {
                if (id != ids[0]) {
                    uniform = false;
                    break;
                }
            }
            if (uniform) single_cid = ids[0];
        } else {
            single_cid = if (high_frac >= 1.0) high_id else low_id;
        }
        var enc = if (single_cid) |cid| blk: {
            if (hess_path) |hp| {
                const hinv = if (opts.hessian_accumulate) blk_inv: {
                    const xb = try readRawF32Bytes(alloc, init.io, hp, 1 << 34);
                    defer alloc.free(xb);
                    break :blk_inv try computeHessianInverseFromSamples(alloc, init.io, xb, cols);
                } else blk_inv: {
                    const hb = try std.Io.Dir.cwd().readFileAlloc(init.io, hp, alloc, .limited(1 << 34));
                    defer alloc.free(hb);
                    break :blk_inv try computeHessianInverse(alloc, hb, cols);
                };
                defer alloc.free(hinv);
                break :blk try encodeMatrixGptqForCodec(alloc, cid, rows, cols, data, hinv, codec_ctx.batchFor(cid));
            }
            break :blk try encodeMatrixBlkForCodec(alloc, cid, rows, cols, data, blk_k, codec_ctx.batchFor(cid));
        } else blk: {
            if (hess_path != null) return error.MixedCodePlanUnsupportedWithHessian;
            break :blk try q.encodeMatrixBlkWithPlan(alloc, codec_ctx, rows, cols, data, blk_k, strip_ids);
        };
        defer enc.deinit(alloc);
        if (do_qad) {
            if (single_cid) |cid| {
                try qadRefineRowScalesForCodec(alloc, cid, rows, cols, data, &enc);
            } else {
                try q.qadRefineRowScalesPlan(alloc, rows, cols, data, &enc);
            }
        }
        var base: []const u8 = tensor_name;
        if (std.mem.endsWith(u8, base, ".weight")) base = base[0 .. base.len - ".weight".len];
        if (base.len + 32 > 512) return error.NameTooLong;
        var n_codes: [512]u8 = undefined;
        var n_ids: [512]u8 = undefined;
        var n_scale: [512]u8 = undefined;
        const codes_name = try std.fmt.bufPrint(&n_codes, "{s}.hi2v6_codes", .{base});
        const ids_name = try std.fmt.bufPrint(&n_ids, "{s}.hi2v6_tile_code_id", .{base});
        const scale_name = try std.fmt.bufPrint(&n_scale, "{s}.hi2v6_row_scale", .{base});
        var n_blk: [512]u8 = undefined;
        const blk_name = try std.fmt.bufPrint(&n_blk, "{s}.hi2v6_blk_scale", .{base});
        var fields: [4]sw.Field = undefined;
        const nf: usize = if (enc.blk_scale) |bs| blk: {
            fields[3] = .{ .name = blk_name, .dtype = "F16", .shape = &.{ rows, enc.blk_scale.?.len / rows }, .data = std.mem.sliceAsBytes(bs) };
            break :blk 4;
        } else 3;
        fields[0] = .{ .name = codes_name, .dtype = "I32", .shape = &.{enc.codes.len}, .data = std.mem.sliceAsBytes(enc.codes) };
        fields[1] = .{ .name = ids_name, .dtype = "U8", .shape = &.{enc.tile_code_id.len}, .data = enc.tile_code_id };
        fields[2] = .{ .name = scale_name, .dtype = "F32", .shape = &.{enc.row_scale.len}, .data = std.mem.sliceAsBytes(enc.row_scale) };
        try sw.write(alloc, init.io, out_path, fields[0..nf]);
        std.debug.print("{s}: {d}x{d} -> {s} ({d} codes, {d} row scales)\n", .{
            tensor_name, rows, cols, out_path, enc.codes.len, enc.row_scale.len,
        });
        return;
    }
    if (std.mem.eql(u8, cmd, "quantize-model")) {
        var raw_args = std.ArrayList([]const u8).empty;
        defer raw_args.deinit(alloc);
        while (args.next()) |a| try raw_args.append(alloc, a);
        var cli = try parseQuantCli(alloc, raw_args.items);
        defer cli.deinit(alloc);
        if (cli.positional.items.len < 1) return error.MissingPath;
        const src_st = cli.positional.items[0];
        if (cli.positional.items.len < 2) return error.MissingConfig;
        const src_cfg = cli.positional.items[1];
        if (cli.positional.items.len < 3) return error.MissingOutput;
        const out_st = cli.positional.items[2];
        if (cli.positional.items.len < 4) return error.MissingOutput;
        const out_cfg = cli.positional.items[3];
        const opts = try resolveQuantOptions(&cli, 4);
        try enforceProductionPolicy(&opts);
        if (opts.format == .hi4) {
            if (opts.text_only or opts.exclude_tensors != null) return error.TextOnlyRequiresHi2V62;
            const export_opts: hi4_export.Hi4V2ExportOptions = .{
                .allow_nonproduction = opts.allow_nonproduction,
                .calib_path = opts.calib,
                .manifest_sha256 = opts.hi4_manifest_sha256,
                .midrise16 = opts.hi4_midrise16,
                .group_size = opts.hi4_group_size,
                .had_block = opts.hi4_had_block,
                .k_out = opts.hi4_k_out,
                .use_asym_zp = opts.hi4_use_asym_zp,
                .signrot = opts.hi4_signrot,
                .qronos = opts.hi4_qronos,
                .cd_passes = opts.hi4_cd_passes,
                .damp = opts.hi4_damp,
                .qad = opts.qad,
                .qad_steps = opts.hi4_qad_steps,
                .shard_bytes = opts.shard_bytes,
            };
            _ = try hi4_export.quantizeModelHi4V2(alloc, init.io, src_st, src_cfg, out_st, out_cfg, &export_opts);
            return;
        }
        try quantizeModelV62(alloc, init.io, src_st, src_cfg, out_st, out_cfg, &opts);
        return;
    }
    if (std.mem.eql(u8, cmd, "encode-row")) {
        const path = args.next() orelse return error.MissingPath;
        const tensor_name = args.next() orelse return error.MissingTensor;
        const row_s = args.next() orelse "0";
        const col_s = args.next() orelse "0";
        const row = try std.fmt.parseInt(usize, row_s, 10);
        const col = try std.fmt.parseInt(usize, col_s, 10);
        var sf = try sfp.SafetensorsFile.open(alloc, init.io, path);
        defer sf.deinit();
        const meta = sf.get(tensor_name) orelse return error.TensorNotFound;
        if (meta.ndim != 2) return error.Expected2D;
        const rows = meta.shape[0];
        const cols = meta.shape[1];
        if (row >= rows or col + 256 > cols) return error.OutOfRange;
        const bytes = sf.data(meta);
        var target: [256]f32 = undefined;
        for (0..256) |j| {
            const idx = row * cols + col + j;
            target[j] = switch (meta.dtype) {
                .f32 => @as(*const f32, @ptrCast(@alignCast(bytes.ptr + idx * 4))).*,
                .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)))),
                .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[idx * 2 ..][0..2], .little)) << 16),
                else => return error.UnsupportedDType,
            };
        }
        try q.rot1d(&target, @intCast(col));
        var rms: f64 = 0;
        for (target) |x| rms += @as(f64, x) * @as(f64, x);
        rms = @sqrt(rms / 256.0);
        const sc: f32 = @floatCast(rms);
        for (&target) |*x| x.* /= sc;
        var qv: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        const spec = try v6.codeSpec(2);
        try q.encodeTriTile(alloc, 2, &target, &qv, words[0..spec.n_words]);
        var err: f64 = 0;
        for (target, qv) |a, b| {
            const d = @as(f64, a) - @as(f64, @floatFromInt(b));
            err += d * d;
        }
        std.debug.print("{s} row {d} col {d} scale {d:.6} mse {d:.6}\n", .{
            tensor_name, row, col, sc, err / 256.0,
        });
        for (0..8) |i| std.debug.print("{d} ", .{qv[i]});
        std.debug.print("\n", .{});
        return;
    }
    if (std.mem.eql(u8, cmd, "selftest")) {
        var prng = std.Random.DefaultPrng.init(7);
        const rand = prng.random();
        for ([_]u8{ 1, 2 }) |cid| {
            const spec = try @import("hi2_v6").codeSpec(cid);
            var target: [256]f32 = undefined;
            for (&target) |*x| x.* = rand.floatNorm(f32) * 0.8;
            var qv: [256]i8 = undefined;
            var words: [32]u32 = undefined;
            try q.encodeTriTile(alloc, cid, &target, &qv, words[0..spec.n_words]);
            var err: f64 = 0;
            for (target, qv) |x, y| {
                const d = @as(f64, x) - @as(f64, @floatFromInt(y));
                err += d * d;
            }
            std.debug.print("codec {s}: sqnr {d:.3} dB\n", .{
                spec.name,
                10.0 * std.math.log10(256.0 * 0.64 / @max(err, 1e-30)),
            });
            if (cid == 2) {
                std.debug.print("target: {d:.2} {d:.2} {d:.2} {d:.2} q: {d} {d} {d} {d}\n", .{ target[0], target[1], target[2], target[3], qv[0], qv[1], qv[2], qv[3] });
            }
        }
        return;
    }
    std.debug.print(
        "usage: hi2-zig <selftest|bench|inspect|verify-model|dequant-model|hessian-accumulate|quantize-tensor|quantize-model|quantize-engram|qad-model|qad-dsv41|qad-mistral5|qad-mistral5-v7|qad-qwen4|qad-inkling2|qad-glimmer|encode-row|mcp> ...\n",
        .{},
    );
}

test "batch backend capability lookup matches KIR descriptor table" {
    for ([_]u8{ 0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 26, 27, 28, 29, 33, 34, 35, 36, 37, 38 }) |cid| {
        try std.testing.expect(kfdKernelSupports(cid));
        try std.testing.expect(metalTableSupports(cid));
    }
    for ([_]u8{ 3, 7, 13, 21, 22, 30, 31, 32 }) |cid| {
        try std.testing.expect(!kfdKernelSupports(cid));
        try std.testing.expect(!metalTableSupports(cid));
    }
    // Scalar-only codecs must not select a KFD batch runtime even when a
    // HSACO directory was requested.
    for ([_]u8{3}) |cid| {
        if (try maybeKfdBatch(std.testing.allocator, std.testing.io, cid, "/nonexistent")) |runtime| {
            var owned = runtime;
            owned.deinit();
            return error.ScalarCodecSelectedKfdBatch;
        }
    }
}

test "parseQuantCli accepts hessian-accumulate option" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src.safetensors",
        "tensor",
        "out.safetensors",
        "--hessian",
        "samples.f32",
        "--hessian-accumulate",
    });
    defer cli.deinit(allocator);
    const opts = try resolveQuantOptions(&cli, 3);
    try std.testing.expect(opts.hessian_accumulate);
    try std.testing.expectEqualStrings("samples.f32", opts.hessian.?);

    var no_hessian = try parseQuantCli(allocator, &.{
        "src.safetensors",
        "tensor",
        "out.safetensors",
        "--hessian-accumulate",
    });
    defer no_hessian.deinit(allocator);
    try std.testing.expectError(
        error.HessianAccumulateRequiresHessianOption,
        resolveQuantOptions(&no_hessian, 3),
    );
}

test "hessian-accumulate CPU and Metal parity" {
    const allocator = std.testing.allocator;
    const shapes = [_]struct { m: usize, k: usize }{
        .{ .m = 16, .k = 16 },
        .{ .m = 33, .k = 65 },
        .{ .m = 65, .k = 33 },
        .{ .m = 2145, .k = 20 },
    };
    for (shapes) |shape| {
        const x = try allocator.alloc(f32, shape.m * shape.k);
        defer allocator.free(x);
        for (x, 0..) |*value, i| {
            const raw: i32 = @as(i32, @intCast((i * 13 + 3) % 17)) - 8;
            value.* = @as(f32, @floatFromInt(raw)) * 0.0625;
        }
        const expected = try allocator.alloc(f32, shape.k * shape.k);
        defer allocator.free(expected);
        accumulateHessianCpu(expected, x, shape.m, shape.k);
        const got = try allocator.alloc(f32, shape.k * shape.k);
        defer allocator.free(got);
        const used_metal = try accumulateHessian(allocator, std.testing.io, x, got, shape.m, shape.k);
        var max_err: f32 = 0;
        for (expected, got) |lhs, rhs| {
            const diff = @abs(lhs - rhs);
            if (diff > max_err) max_err = diff;
        }
        if (used_metal) {
            try std.testing.expect(max_err <= 1e-4);
        } else {
            try std.testing.expectEqual(@as(f32, 0), max_err);
        }
    }
}

test "accumulated Hessian keeps GPTQ inverse-Hessian semantics" {
    const allocator = std.testing.allocator;
    const m: usize = 12;
    const k: usize = 8;
    var x: [m * k]f32 = undefined;
    for (&x, 0..) |*value, i| {
        const raw: i32 = @as(i32, @intCast((i * 7 + 1) % 11)) - 5;
        value.* = @as(f32, @floatFromInt(raw)) * 0.125;
    }
    var h: [k * k]f32 = undefined;
    accumulateHessianCpu(&h, &x, m, k);
    const from_f32 = try computeHessianInverseFromF32(allocator, &h, k);
    defer allocator.free(from_f32);
    const from_bytes = try computeHessianInverse(allocator, std.mem.sliceAsBytes(&h), k);
    defer allocator.free(from_bytes);
    for (from_f32, from_bytes) |lhs, rhs| {
        try std.testing.expectApproxEqAbs(lhs, rhs, 1e-7);
    }
}

test "parseQuantCli accepts shard-bytes options" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "config.json", "out.safetensors", "out.json", "--shard-bytes", "4096",
    });
    defer cli.deinit(allocator);
    try std.testing.expectEqual(@as(?usize, 4096), cli.shard_bytes);
    const opts = try resolveQuantOptions(&cli, 4);
    try std.testing.expectEqual(@as(?usize, 4096), opts.shard_bytes);

    var cli_eq = try parseQuantCli(allocator, &.{
        "src.safetensors", "config.json", "out.safetensors", "out.json", "--shard-bytes=8192",
    });
    defer cli_eq.deinit(allocator);
    try std.testing.expectEqual(@as(?usize, 8192), cli_eq.shard_bytes);

    try std.testing.expectError(
        error.InvalidValueForShardBytesOption,
        parseQuantCli(allocator, &.{
            "src.safetensors", "config.json", "out.safetensors", "out.json", "--shard-bytes", "0",
        }),
    );
}

test "encodeMatrixBlkWith collects all tiles into one batch call" {
    const alloc = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13) % 29)) - 14)) / 5.0;
    }
    const spec = try v6.codeSpec(2);
    const Recorder = struct {
        calls: usize = 0,
        tiles: usize = 0,

        fn encode(
            ctx: ?*anyopaque,
            _: u8,
            targets: []const f32,
            q_tiles: []i8,
            words: []u32,
        ) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            self.calls += 1;
            const n_tiles = targets.len / 256;
            self.tiles += n_tiles;
            @memset(q_tiles, 0);
            const n_words = words.len / n_tiles;
            for (0..n_tiles) |t| {
                for (0..n_words) |w| words[t * n_words + w] = @intCast(t * 100 + w);
            }
        }
    };
    var recorder = Recorder{};
    var encoded = try q.encodeMatrixBlkWith(alloc, 2, rows, cols, &data, 0, .{
        .ctx = &recorder,
        .encode_fn = Recorder.encode,
    });
    defer encoded.deinit(alloc);

    const n_kt = cols / 16;
    try std.testing.expectEqual(@as(usize, 1), recorder.calls);
    try std.testing.expectEqual(n_kt, recorder.tiles);
    try std.testing.expectEqual(n_kt * spec.n_words, encoded.codes.len);
    for (0..n_kt) |t| {
        for (0..@as(usize, spec.n_words)) |w| {
            try std.testing.expectEqual(@as(u32, @intCast(t * 100 + w)), encoded.codes[t * spec.n_words + w]);
        }
    }
}

test "encodeMatrixGptqWith batches row tiles per column step" {
    const alloc = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        x.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 7) % 23)) - 11)) / 6.0;
    }
    var hinv: [cols * cols]f32 = undefined;
    @memset(&hinv, 0);
    for (0..cols) |i| hinv[i * cols + i] = 1.0;
    const spec = try v6.codeSpec(2);
    const Recorder = struct {
        calls: usize = 0,
        tiles: usize = 0,

        fn encode(
            ctx: ?*anyopaque,
            _: u8,
            targets: []const f32,
            q_tiles: []i8,
            words: []u32,
        ) anyerror!void {
            const self: *@This() = @ptrCast(@alignCast(ctx.?));
            const n_tiles = targets.len / 256;
            const n_words = words.len / n_tiles;
            self.tiles += n_tiles;
            @memset(q_tiles, 0);
            for (0..n_tiles) |t| {
                for (0..n_words) |w| {
                    words[t * n_words + w] = @intCast(self.calls * 1000 + t * 10 + w);
                }
            }
            self.calls += 1;
        }
    };
    var recorder = Recorder{};
    var encoded = try q.encodeMatrixGptqWith(alloc, 2, rows, cols, &data, &hinv, .{
        .ctx = &recorder,
        .encode_fn = Recorder.encode,
    });
    defer encoded.deinit(alloc);

    const n_rt = rows / 16;
    const n_kt = cols / 16;
    try std.testing.expectEqual(n_kt, recorder.calls);
    try std.testing.expectEqual(n_kt * n_rt, recorder.tiles);
    try std.testing.expectEqual(n_rt * n_kt * spec.n_words, encoded.codes.len);
    for (0..n_kt) |kt| {
        for (0..n_rt) |rt| {
            for (0..@as(usize, spec.n_words)) |w| {
                const expected: u32 = @intCast(kt * 1000 + rt * 10 + w);
                try std.testing.expectEqual(expected, encoded.codes[(rt * n_kt + kt) * spec.n_words + w]);
            }
        }
    }
}

test "parseQuantCli accepts forced codec names" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "tensor", "out.safetensors", "--codec", "u24_p3sum_k2p75",
    });
    defer cli.deinit(allocator);
    const opts = try resolveQuantOptions(&cli, 3);
    try std.testing.expectEqual(@as(u8, 15), opts.codec_id);

    var cli_eq = try parseQuantCli(allocator, &.{
        "src.safetensors", "tensor", "out.safetensors", "--codec=u24_ih4s_k3p5_d3",
    });
    defer cli_eq.deinit(allocator);
    const opts_eq = try resolveQuantOptions(&cli_eq, 3);
    try std.testing.expectEqual(@as(u8, 11), opts_eq.codec_id);
}

test "generic scalar codecs 11 12 15 decode to encoder q with finite MSE" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(29);
    const rand = prng.random();

    for ([_]u8{ 11, 12, 15 }) |cid| {
        const spec = try v6.codeSpec(cid);
        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * 5.196;

        var qv: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        try q.encodeTile(allocator, cid, &target, &qv, words[0..spec.n_words]);

        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &qv, &decoded);

        var err: f64 = 0;
        for (target, qv) |x, y| {
            const d = @as(f64, x) - @as(f64, @floatFromInt(y));
            err += d * d;
        }
        const mse = err / 256.0;
        try std.testing.expect(std.math.isFinite(mse));
        try std.testing.expect(mse < 16.0);
    }
}

fn initMetalTestRuntime(
    allocator: std.mem.Allocator,
    io: std.Io,
    cid: u8,
) !MetalBatchRuntime {
    const path = try resolveMetalMslPath(allocator, io, cid);
    errdefer allocator.free(path);
    const pre_path = try resolveMetalPreprocessMslPath(allocator, io);
    errdefer allocator.free(pre_path);
    return .{
        .state = .{ .msl_path = path, .preprocess_msl_path = pre_path },
        .path = path,
        .preprocess_path = pre_path,
    };
}

test "metal all-preprocess plan uses at most one command-buffer wait per tensor" {
    if (comptime !build_options.metal_available) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var low_rt = try initMetalTestRuntime(allocator, io, 5);
    defer low_rt.deinit(allocator);
    var high_rt = try initMetalTestRuntime(allocator, io, 6);
    defer high_rt.deinit(allocator);
    const codec_ctx = q.CodecContext{
        .low_cid = 5,
        .high_cid = 6,
        .low_batch = low_rt.encoder(),
        .high_batch = high_rt.encoder(),
        .session_begin_fn = metalSessionBegin,
        .session_end_fn = metalSessionEnd,
        .session_abort_fn = metalSessionAbort,
    };
    const rows: usize = 32;
    const cols: usize = 256;
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    var prng = std.Random.DefaultPrng.init(0x5eed);
    for (data) |*x| x.* = prng.random().floatNorm(f32) * 0.5;

    const strip_cids = [_]u8{ 6, 5 };
    {
        var warm = try q.encodeMatrixBlkWithPlan(allocator, codec_ctx, rows, cols, data, 0, &strip_cids);
        warm.deinit(allocator);
    }
    kir_metal_wait_count_reset();
    var encoded = try q.encodeMatrixBlkWithPlan(allocator, codec_ctx, rows, cols, data, 0, &strip_cids);
    defer encoded.deinit(allocator);
    try std.testing.expect(kir_metal_wait_count() <= 1);
    try std.testing.expectEqual(rows, encoded.row_scale.len);
}

test "metal single-codec session matches the two-wait path with one wait" {
    if (comptime !build_options.metal_available) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var prng = std.Random.DefaultPrng.init(0x51e5);
    // Two shapes per codec so pooled buffers are reused at a different size.
    const shapes = [_][2]usize{ .{ 64, 256 }, .{ 32, 512 } };
    for ([_]u8{ 5, 38 }) |cid| {
        var rt = try initMetalTestRuntime(allocator, io, cid);
        defer rt.deinit(allocator);
        const batch = rt.encoder();
        try std.testing.expect(isMetalPreprocessBatch(batch));
        for (shapes) |shape| {
            const rows = shape[0];
            const cols = shape[1];
            const data = try allocator.alloc(f32, rows * cols);
            defer allocator.free(data);
            for (data) |*x| x.* = prng.random().floatNorm(f32) * 0.02;

            var two_wait = try q.encodeMatrixBlkWith(allocator, cid, rows, cols, data, 0, batch);
            defer two_wait.deinit(allocator);
            kir_metal_wait_count_reset();
            var one_wait = try encodeMatrixBlkForCodec(allocator, cid, rows, cols, data, 0, batch);
            defer one_wait.deinit(allocator);
            try std.testing.expectEqual(@as(u64, 1), kir_metal_wait_count());
            try std.testing.expectEqualSlices(u32, two_wait.codes, one_wait.codes);
            try std.testing.expectEqualSlices(u8, two_wait.tile_code_id, one_wait.tile_code_id);
            try std.testing.expectEqualSlices(f32, two_wait.row_scale, one_wait.row_scale);
        }
    }
}

test "metal Viterbi words match the CPU scalar encoder" {
    if (comptime !build_options.metal_available) return error.SkipZigTest;
    kir_metal_set_beam_mode(512, true);
    defer kir_metal_set_beam_mode(512, false);
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7e11);
    const rand = prng.random();
    // Production ladder codecs: one per Metal kernel family and width.
    for ([_]u8{ 1, 2, 5, 6, 9, 24, 38 }) |cid| {
        const spec = try v6.codeSpec(cid);
        const path = try resolveMetalMslPath(allocator, std.testing.io, cid);
        defer allocator.free(path);
        const n_tiles = 2;
        var targets: [n_tiles * 256]f32 = undefined;
        for (&targets) |*x| x.* = rand.floatNorm(f32) * 5.196;
        var qv: [n_tiles * 256]i8 = undefined;
        var words: [n_tiles * 64]u32 = undefined;
        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_encode_batch_codec(
            path.ptr,
            &targets,
            n_tiles,
            cid,
            &qv,
            &words,
            err_buf[0..].ptr,
            err_buf.len,
        );
        try std.testing.expectEqual(@as(c_int, 0), rc);
        const nw: usize = spec.n_words;
        for (0..n_tiles) |t| {
            var cpu_q: [256]i8 = undefined;
            var cpu_words: [64]u32 = undefined;
            try q.encodeTile(allocator, cid, targets[t * 256 ..][0..256], &cpu_q, cpu_words[0..nw]);
            try std.testing.expectEqualSlices(u32, cpu_words[0..nw], words[t * nw ..][0..nw]);
            try std.testing.expectEqualSlices(i8, &cpu_q, qv[t * 256 ..][0..256]);
        }
    }
}

test "metal batch codecs decode to q" {
    if (comptime !build_options.metal_available) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(31);
    const rand = prng.random();

    for ([_]u8{ 2, 5, 6, 8, 11, 12, 15 }) |cid| {
        const spec = try v6.codeSpec(cid);
        const path = try resolveMetalMslPath(allocator, std.testing.io, cid);
        defer allocator.free(path);

        var target: [256]f32 = undefined;
        for (&target) |*x| x.* = rand.floatNorm(f32) * 5.196;

        var qv: [256]i8 = undefined;
        var words: [32]u32 = undefined;
        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_encode_batch_codec(
            path.ptr,
            &target,
            1,
            cid,
            &qv,
            &words,
            err_buf[0..].ptr,
            err_buf.len,
        );
        try std.testing.expectEqual(@as(c_int, 0), rc);

        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &qv, &decoded);
    }
}

test "metal simd32 codecs match wire decode and CPU SQNR parity" {
    if (comptime !build_options.metal_available) return error.SkipZigTest;
    kir_metal_set_beam_mode(512, false);
    defer kir_metal_set_beam_mode(512, false);
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5132);
    const rand = prng.random();

    for ([_]u8{ 1, 2, 5, 6, 9, 11, 15, 18, 23, 24, 38 }) |cid| {
        const spec = try v6.codeSpec(cid);
        const path = try resolveMetalMslPath(allocator, std.testing.io, cid);
        defer allocator.free(path);
        const n_tiles = 4;
        var targets: [n_tiles * 256]f32 = undefined;
        for (&targets) |*x| x.* = rand.floatNorm(f32) * 5.196;
        var qv: [n_tiles * 256]i8 = undefined;
        var words: [n_tiles * 64]u32 = undefined;
        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_encode_batch_codec(
            path.ptr,
            &targets,
            n_tiles,
            cid,
            &qv,
            &words,
            err_buf[0..].ptr,
            err_buf.len,
        );
        try std.testing.expectEqual(@as(c_int, 0), rc);

        const nw: usize = spec.n_words;
        var metal_sse: f64 = 0;
        var cpu_sse: f64 = 0;
        var sig_ss: f64 = 0;
        for (0..n_tiles) |t| {
            var decoded: [256]i8 = undefined;
            try v6.decodeTileV6(cid, words[t * nw ..][0..nw], null, null, true, &decoded);
            try std.testing.expectEqualSlices(i8, qv[t * 256 ..][0..256], &decoded);

            var cpu_q: [256]i8 = undefined;
            var cpu_words: [64]u32 = undefined;
            try q.encodeTile(allocator, cid, targets[t * 256 ..][0..256], &cpu_q, cpu_words[0..nw]);
            for (0..256) |i| {
                const y: f64 = targets[t * 256 + i];
                const dm = y - @as(f64, @floatFromInt(qv[t * 256 + i]));
                const dc = y - @as(f64, @floatFromInt(cpu_q[i]));
                sig_ss += y * y;
                metal_sse += dm * dm;
                cpu_sse += dc * dc;
            }
        }
        const sqnr_metal = 10.0 * @log10(sig_ss / @max(metal_sse, 1e-12));
        const sqnr_cpu = 10.0 * @log10(sig_ss / @max(cpu_sse, 1e-12));
        try std.testing.expect(sqnr_metal >= sqnr_cpu - 0.01);
    }

    kir_metal_set_beam_mode(256, false);
    for ([_]u8{ 2, 5, 8, 38 }) |cid| {
        const spec = try v6.codeSpec(cid);
        const path = try resolveMetalMslPath(allocator, std.testing.io, cid);
        defer allocator.free(path);
        var targets: [256]f32 = undefined;
        for (&targets) |*x| x.* = rand.floatNorm(f32) * 5.196;
        var qv: [256]i8 = undefined;
        var words: [64]u32 = undefined;
        var err_buf: [1024]u8 = undefined;
        err_buf[0] = 0;
        const rc = kir_metal_encode_batch_codec(
            path.ptr,
            &targets,
            1,
            cid,
            &qv,
            &words,
            err_buf[0..].ptr,
            err_buf.len,
        );
        try std.testing.expectEqual(@as(c_int, 0), rc);
        var decoded: [256]i8 = undefined;
        try v6.decodeTileV6(cid, words[0..spec.n_words], null, null, true, &decoded);
        try std.testing.expectEqualSlices(i8, &qv, &decoded);
    }
}

test "parseQuantCli accepts beam and exact-beam options" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src", "cfg", "out", "out.json", "--beam", "256", "--exact-beam",
    });
    defer cli.deinit(allocator);
    try std.testing.expect(cli.beam_set);
    try std.testing.expectEqual(@as(u32, 256), cli.metal_beam);
    try std.testing.expect(cli.exact_beam_set);
    try std.testing.expect(cli.exact_beam);

    var cli_eq = try parseQuantCli(allocator, &.{
        "src", "cfg", "out", "out.json", "--beam=128", "--exact-beam=0",
    });
    defer cli_eq.deinit(allocator);
    try std.testing.expectEqual(@as(u32, 128), cli_eq.metal_beam);
    try std.testing.expect(!cli_eq.exact_beam);

    try std.testing.expectError(
        error.InvalidBeamWidthOption,
        parseQuantCli(allocator, &.{ "src", "cfg", "out", "out.json", "--beam", "64" }),
    );
}

fn testEncodedSqnrDb(
    allocator: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    data: []const f32,
    enc: *const q.MatrixEncoded,
) !f64 {
    const spec = try v6.codeSpec(cid);
    const n_tiles = (rows / 16) * (cols / 16);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    defer allocator.free(tile_off);
    for (0..n_tiles) |t| tile_off[t] = @intCast(t * @as(usize, spec.n_words));
    tile_off[n_tiles] = @intCast(enc.codes.len);
    const tile_ids = try allocator.alloc(u8, n_tiles);
    defer allocator.free(tile_ids);
    @memset(tile_ids, cid);
    const decoded = try v6.dequantizeLinearV6F64(
        allocator,
        enc.codes,
        tile_off,
        tile_ids,
        enc.row_scale,
        @intCast(rows),
        @intCast(cols),
        .{},
    );
    defer allocator.free(decoded);
    var err: f64 = 0;
    var ref: f64 = 0;
    for (data, decoded) |x, y| {
        const d = @as(f64, x) - y;
        err += d * d;
        ref += @as(f64, x) * @as(f64, x);
    }
    return 10.0 * @log10(ref / @max(err, 1e-18));
}

test "plain8 amax scale eliminates outlier clipping and improves SQNR cleanly" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src", "cfg", "out", "out.json", "--plain8-amax-scale",
    });
    defer cli.deinit(allocator);
    try std.testing.expect(cli.plain8_amax_scale);

    const rows: usize = 16;
    const cols: usize = 256;
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    var prng = std.Random.DefaultPrng.init(0x7018);
    for (data) |*x| x.* = prng.random().floatNorm(f32) * 0.05;

    var base_enc = try q.encodeMatrixBlk(allocator, 23, rows, cols, data, 0);
    defer base_enc.deinit(allocator);

    q.setPlain8AmaxScale(true);
    defer q.setPlain8AmaxScale(false);
    var amax_enc = try q.encodeMatrixBlk(allocator, 23, rows, cols, data, 0);
    defer amax_enc.deinit(allocator);
    var amax_for_codec_enc = try encodeMatrixBlkForCodec(allocator, 23, rows, cols, data, 0, null);
    defer amax_for_codec_enc.deinit(allocator);

    const sqnr_base = try testEncodedSqnrDb(allocator, 23, rows, cols, data, &base_enc);
    const sqnr_amax = try testEncodedSqnrDb(allocator, 23, rows, cols, data, &amax_enc);
    const sqnr_for_codec = try testEncodedSqnrDb(allocator, 23, rows, cols, data, &amax_for_codec_enc);
    try std.testing.expect(sqnr_base < 20.0);
    try std.testing.expect(sqnr_amax > 35.0);
    try std.testing.expect(sqnr_for_codec > 35.0);
    try std.testing.expect(sqnr_amax - sqnr_base > 20.0);
}

const LoadedTestFields = struct {
    allocator: std.mem.Allocator,
    bytes: []u8,
    arena: std.heap.ArenaAllocator,
    fields: []hi4.TensorField,

    fn deinit(self: *LoadedTestFields) void {
        self.arena.deinit();
        self.allocator.free(self.bytes);
    }

    fn field(self: *const LoadedTestFields, name: []const u8) ?*const hi4.TensorField {
        for (self.fields) |*f| {
            if (std.mem.eql(u8, f.name, name)) return f;
        }
        return null;
    }
};

fn readSafetensorsFields(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !LoadedTestFields {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1 << 30));
    errdefer allocator.free(bytes);
    if (bytes.len < 8) return error.InvalidSafetensors;
    const header_len_u64 = std.mem.readInt(u64, bytes[0..8], .little);
    if (header_len_u64 > 256 * 1024 * 1024) return error.InvalidSafetensors;
    const header_len: usize = @intCast(header_len_u64);
    if (8 + header_len > bytes.len) return error.InvalidSafetensors;
    const payload_start = 8 + header_len;

    var arena = std.heap.ArenaAllocator.init(allocator);
    errdefer arena.deinit();
    const aa = arena.allocator();
    const parsed = try std.json.parseFromSlice(std.json.Value, aa, bytes[8..payload_start], .{});
    const root = switch (parsed.value) {
        .object => |obj| obj,
        else => return error.InvalidSafetensors,
    };
    var fields: std.ArrayList(hi4.TensorField) = .empty;
    var it = root.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        if (std.mem.eql(u8, name, "__metadata__")) continue;
        const obj = switch (entry.value_ptr.*) {
            .object => |o| o,
            else => return error.InvalidSafetensors,
        };
        const dtype_str = switch (obj.get("dtype") orelse return error.InvalidSafetensors) {
            .string => |s| s,
            else => return error.InvalidSafetensors,
        };
        const shape_arr = switch (obj.get("shape") orelse return error.InvalidSafetensors) {
            .array => |a| a,
            else => return error.InvalidSafetensors,
        };
        const shape = try aa.alloc(usize, shape_arr.items.len);
        for (shape_arr.items, 0..) |dim_v, i| {
            const dim_i = switch (dim_v) {
                .integer => |v| v,
                else => return error.InvalidSafetensors,
            };
            if (dim_i < 0) return error.InvalidSafetensors;
            shape[i] = @intCast(dim_i);
        }
        const off_arr = switch (obj.get("data_offsets") orelse return error.InvalidSafetensors) {
            .array => |a| a,
            else => return error.InvalidSafetensors,
        };
        if (off_arr.items.len != 2) return error.InvalidSafetensors;
        const off0_i = switch (off_arr.items[0]) {
            .integer => |v| v,
            else => return error.InvalidSafetensors,
        };
        const off1_i = switch (off_arr.items[1]) {
            .integer => |v| v,
            else => return error.InvalidSafetensors,
        };
        if (off0_i < 0 or off1_i < off0_i) return error.InvalidSafetensors;
        const off0: usize = @intCast(off0_i);
        const off1: usize = @intCast(off1_i);
        if (off1 > bytes.len - payload_start) return error.InvalidSafetensors;
        const data = try aa.alignedAlloc(u8, .fromByteUnits(8), off1 - off0);
        @memcpy(data, bytes[payload_start + off0 .. payload_start + off1]);
        const field = hi4.TensorField{
            .name = name,
            .dtype = try hi4.FieldDType.fromSafetensorsName(dtype_str),
            .shape = shape,
            .data = data,
        };
        try field.validateBytes();
        try fields.append(aa, field);
    }
    return .{
        .allocator = allocator,
        .bytes = bytes,
        .arena = arena,
        .fields = try fields.toOwnedSlice(aa),
    };
}

const LoadedShardedFields = struct {
    allocator: std.mem.Allocator,
    loads: []LoadedTestFields,
    fields: []hi4.TensorField,
    shard_count: usize,

    fn deinit(self: *LoadedShardedFields) void {
        self.allocator.free(self.fields);
        for (self.loads) |*load| load.deinit();
        self.allocator.free(self.loads);
        self.* = undefined;
    }

    fn field(self: *const LoadedShardedFields, name: []const u8) ?*const hi4.TensorField {
        for (self.fields) |*f| {
            if (std.mem.eql(u8, f.name, name)) return f;
        }
        return null;
    }
};

fn readShardedSafetensorsFields(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
) !LoadedShardedFields {
    const index_path = try std.fs.path.join(allocator, &.{ dir_path, shards.INDEX_FILE_NAME });
    defer allocator.free(index_path);
    const index_bytes = try std.Io.Dir.cwd().readFileAlloc(
        io,
        index_path,
        allocator,
        .limited(16 * 1024 * 1024),
    );
    defer allocator.free(index_bytes);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, index_bytes, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |obj| obj,
        else => return error.InvalidSafetensorsIndex,
    };
    const weight_map = switch (root.get("weight_map") orelse return error.InvalidSafetensorsIndex) {
        .object => |obj| obj,
        else => return error.InvalidSafetensorsIndex,
    };
    var names = std.ArrayList([]const u8).empty;
    defer names.deinit(allocator);
    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();
    var it = weight_map.iterator();
    while (it.next()) |entry| {
        const shard_name = switch (entry.value_ptr.*) {
            .string => |s| s,
            else => return error.InvalidSafetensorsIndex,
        };
        if (seen.contains(shard_name)) continue;
        try seen.put(shard_name, {});
        try names.append(allocator, shard_name);
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    if (names.items.len == 0) return error.InvalidSafetensorsIndex;

    const loads = try allocator.alloc(LoadedTestFields, names.items.len);
    errdefer allocator.free(loads);
    var built: usize = 0;
    var total_fields: usize = 0;
    errdefer {
        for (loads[0..built]) |*load| load.deinit();
    }
    for (names.items, 0..) |shard_name, i| {
        const shard_path = try std.fs.path.join(allocator, &.{ dir_path, shard_name });
        defer allocator.free(shard_path);
        loads[i] = try readSafetensorsFields(allocator, io, shard_path);
        built += 1;
        total_fields += loads[i].fields.len;
    }
    const fields = try allocator.alloc(hi4.TensorField, total_fields);
    errdefer allocator.free(fields);
    var pos: usize = 0;
    for (loads) |load| {
        @memcpy(fields[pos .. pos + load.fields.len], load.fields);
        pos += load.fields.len;
    }
    return .{
        .allocator = allocator,
        .loads = loads,
        .fields = fields,
        .shard_count = names.items.len,
    };
}

test "parseQuantCli selects hi4 format explicitly and keeps v6.2 default" {
    const allocator = std.testing.allocator;
    var default_cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "tensor", "out.safetensors",
    });
    defer default_cli.deinit(allocator);
    const default_opts = try resolveQuantOptions(&default_cli, 3);
    try std.testing.expectEqual(QuantFormat.v6_2, default_opts.format);

    var hi4_cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "config.json", "out.safetensors", "out.json", "--format", "hi4",
    });
    defer hi4_cli.deinit(allocator);
    const hi4_opts = try resolveQuantOptions(&hi4_cli, 4);
    try std.testing.expectEqual(QuantFormat.hi4, hi4_opts.format);

    var hi4_eq = try parseQuantCli(allocator, &.{
        "src.safetensors", "tensor", "out.safetensors", "--format=hi4",
    });
    defer hi4_eq.deinit(allocator);
    const hi4_eq_opts = try resolveQuantOptions(&hi4_eq, 3);
    try std.testing.expectEqual(QuantFormat.hi4, hi4_eq_opts.format);

    var hi4_calib_cli = try parseQuantCli(allocator, &.{
        "src.safetensors",
        "tensor",
        "out.safetensors",
        "--format=hi4",
        "--calib",
        "acts.f32",
    });
    defer hi4_calib_cli.deinit(allocator);
    const hi4_calib_opts = try resolveQuantOptions(&hi4_calib_cli, 3);
    try std.testing.expectEqualStrings("acts.f32", hi4_calib_opts.calib.?);

    var v6_cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "tensor", "out.safetensors", "--format", "v6.2",
    });
    defer v6_cli.deinit(allocator);
    const v6_opts = try resolveQuantOptions(&v6_cli, 3);
    try std.testing.expectEqual(QuantFormat.v6_2, v6_opts.format);

    try std.testing.expectError(
        error.InvalidValueForFormatOption,
        parseQuantCli(allocator, &.{
            "src.safetensors", "tensor", "out.safetensors", "--format", "nope",
        }),
    );
}

test "parseQuantCli handles unified hi4 flags, hi4-v2 alias, and rejects legacy versions" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src.safetensors",
        "config.json",
        "out.safetensors",
        "out.json",
        "--format",
        "hi4",
        "--version",
        "hi4",
        "--group-size",
        "128",
        "--had-block",
        "64",
        "--k-out",
        "16",
        "--cd-passes",
        "3",
        "--damp",
        "0.05",
        "--qad-steps",
        "8",
        "--use-asym-zp",
        "--signrot=false",
        "--qronos=false",
        "--midrise16=true",
        "--calib",
        "corpus.txt",
        "--manifest-sha256",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    });
    defer cli.deinit(allocator);
    const opts = try resolveQuantOptions(&cli, 4);
    try std.testing.expectEqual(QuantFormat.hi4, opts.format);
    try std.testing.expectEqual(@as(usize, 128), opts.hi4_group_size);
    try std.testing.expectEqual(@as(usize, 64), opts.hi4_had_block);
    try std.testing.expectEqual(@as(?u16, 16), opts.hi4_k_out);
    try std.testing.expectEqual(@as(u8, 3), opts.hi4_cd_passes);
    try std.testing.expectApproxEqAbs(@as(f64, 0.05), opts.hi4_damp, 1e-12);
    try std.testing.expectEqual(@as(usize, 8), opts.hi4_qad_steps);
    try std.testing.expect(opts.hi4_use_asym_zp);
    try std.testing.expect(!opts.hi4_signrot);
    try std.testing.expect(!opts.hi4_qronos);
    try std.testing.expect(opts.hi4_midrise16);
    try std.testing.expectEqualStrings("corpus.txt", opts.calib.?);
    try std.testing.expectEqualStrings(
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        opts.hi4_manifest_sha256.?,
    );

    // Omitted --version and read-only alias --version hi4-v2 both resolve to canonical HI4.
    var dcli = try parseQuantCli(allocator, &.{
        "src.safetensors", "config.json", "out.safetensors", "out.json", "--format=hi4",
    });
    defer dcli.deinit(allocator);
    const dopts = try resolveQuantOptions(&dcli, 4);
    try std.testing.expect(dopts.hi4_midrise16);
    try std.testing.expectEqual(@as(usize, 32), dopts.hi4_group_size);
    try std.testing.expectEqual(@as(usize, 128), dopts.hi4_had_block);
    try std.testing.expect(dopts.hi4_k_out == null);
    try std.testing.expect(!dopts.hi4_use_asym_zp);
    try std.testing.expect(dopts.hi4_signrot);
    try std.testing.expect(dopts.hi4_qronos);

    var acli = try parseQuantCli(allocator, &.{
        "src.safetensors", "config.json", "out.safetensors", "out.json", "--format=hi4", "--version=hi4-v2",
    });
    defer acli.deinit(allocator);
    const aopts = try resolveQuantOptions(&acli, 4);
    try std.testing.expect(aopts.hi4_midrise16);

    // Reject legacy versions and invalid values fail-closed.
    try std.testing.expectError(
        error.UnsupportedHi4Version,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--version", "hi4-v0" }),
    );
    try std.testing.expectError(
        error.UnsupportedHi4Version,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--version", "hi4-v1" }),
    );
    try std.testing.expectError(
        error.UnsupportedHi4Version,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--version", "hi4-v9" }),
    );
    try std.testing.expectError(
        error.UnsupportedHi4Config,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--midrise16=false" }),
    );
    try std.testing.expectError(
        error.InvalidHi4Group,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--group-size", "16" }),
    );
    try std.testing.expectError(
        error.InvalidHi4Group,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--group-size", "64" }),
    );
    try std.testing.expectError(
        error.InvalidHi4HadBlock,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--had-block", "16" }),
    );
    try std.testing.expectError(
        error.InvalidHi4KOut,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--k-out", "7" }),
    );
    try std.testing.expectError(
        error.InvalidHi4CdPasses,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--cd-passes", "12" }),
    );
    try std.testing.expectError(
        error.InvalidHi4Damp,
        parseQuantCli(allocator, &.{ "s", "c", "o", "j", "--format", "hi4", "--damp", "-1.0" }),
    );
}

test {
    std.testing.refAllDecls(hi4_export);
}

test "quantize-tensor hi4 output loads finite through loadDequantizedHi4" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const dir_path = path_buf[0..dir_len];
    const src_path = try std.fmt.allocPrint(allocator, "{s}/src.safetensors", .{dir_path});
    defer allocator.free(src_path);
    const out_path = try std.fmt.allocPrint(allocator, "{s}/out.safetensors", .{dir_path});
    defer allocator.free(out_path);

    const rows: usize = 16;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        const raw: i32 = @intCast((i * 17 + 5) % 23);
        x.* = @as(f32, @floatFromInt(raw - 11)) / 4.0;
    }
    const act_rows: usize = 8;
    var acts: [act_rows * cols]f32 = undefined;
    for (&acts, 0..) |*x, i| {
        const raw: i32 = @intCast((i * 13 + 7) % 29);
        x.* = @as(f32, @floatFromInt(raw - 14)) / 5.0;
    }
    const acts_path = try std.fmt.allocPrint(allocator, "{s}/acts.f32", .{dir_path});
    defer allocator.free(acts_path);
    try writeRawF32File(std.testing.io, acts_path, &acts);
    const shape = [_]usize{ rows, cols };
    try sw.write(allocator, std.testing.io, src_path, &.{
        .{
            .name = "layer.weight",
            .dtype = "F32",
            .shape = &shape,
            .data = std.mem.sliceAsBytes(&data),
        },
    });

    const uncalibrated = QuantOptions{ .format = .hi4 };
    try std.testing.expectError(
        error.Hi4CalibrationRequired,
        quantizeTensorHi4(allocator, std.testing.io, src_path, "layer.weight", out_path, &uncalibrated),
    );
    const opts = QuantOptions{
        .format = .hi4,
        .hessian = acts_path,
        .hessian_accumulate = true,
    };
    try quantizeTensorHi4(allocator, std.testing.io, src_path, "layer.weight", out_path, &opts);

    var loaded = try readSafetensorsFields(allocator, std.testing.io, out_path);
    defer loaded.deinit();
    try std.testing.expect(loaded.field("layer.hi4_weight") != null);
    try std.testing.expect(loaded.field("layer.hi4_row_scale") != null);
    const gs = loaded.field("layer.hi4_group_scale") orelse return error.MissingHi4GroupScale;
    try std.testing.expectEqual(hi4.FieldDType.f8_e4m3, gs.dtype);
    try std.testing.expect(loaded.field("layer.hi4_rot_signs") != null);

    const cfg = "{\"quantization_config\":{\"quant_method\":\"hi4\",\"version\":\"hi4\",\"rotation\":\"had\"}}";
    var state = try hi4.loadDequantizedHi4(allocator, cfg, loaded.fields);
    defer state.deinit();
    const weight = (try state.getF32("layer.weight")) orelse return error.MissingLoadedWeight;
    try std.testing.expectEqual(rows * cols, weight.len);
    for (weight) |v| try std.testing.expect(std.math.isFinite(v));

    // Verify canonical midrise16 encoding matches data closely and differs from twos16 decoding.
    const wf = loaded.field("layer.hi4_weight").?;
    const rsf = loaded.field("layer.hi4_row_scale").?;
    const gsf = loaded.field("layer.hi4_group_scale").?;
    const sgnf = loaded.field("layer.hi4_rot_signs").?;
    const ecf = loaded.field("layer.hi4_esc_cols").?;
    const ecwf = loaded.field("layer.hi4_esc_col_weight8").?;
    const ecsf = loaded.field("layer.hi4_esc_col_scale").?;
    const parts: hi4.Hi4ByteParts = .{
        .weight = wf.data,
        .row_scale = rsf.data,
        .group_scale = gsf.data,
        .esc_cols = ecf.data,
        .esc_col_weight8 = ecwf.data,
        .esc_col_scale = ecsf.data,
    };
    const twos_rot = try allocator.alloc(f32, rows * cols);
    defer allocator.free(twos_rot);
    try hi4.dequantizeHi4BytesIntoMode(parts, rows, cols, hi4.HI4_GROUP, false, false, try hi4.F32Mut.init(twos_rot, rows, cols));
    try hi4_act_qad.unrotateActivationHadInPlace(twos_rot, rows, cols, hi4.HI4_ROT, std.mem.bytesAsSlice(i8, sgnf.data));
    var mid_err: f64 = 0.0;
    var twos_err: f64 = 0.0;
    const esc_slice = std.mem.bytesAsSlice(i32, ecf.data);
    for (0..rows) |r| {
        for (0..cols) |c| {
            var is_esc = false;
            for (esc_slice) |ec| {
                if (@as(usize, @intCast(ec)) == c) {
                    is_esc = true;
                    break;
                }
            }
            if (is_esc) continue;
            const idx = r * cols + c;
            const dm: f64 = @as(f64, data[idx]) - @as(f64, weight[idx]);
            const dt: f64 = @as(f64, data[idx]) - @as(f64, twos_rot[idx]);
            mid_err += dm * dm;
            twos_err += dt * dt;
        }
    }
    try std.testing.expect(mid_err < twos_err);

    // Verify --had-block 32 with SignRot+Qronos routes through the block Hessian path
    // and differs from SignRot=false/Qronos=false.
    const out_b32_on = try std.fmt.allocPrint(allocator, "{s}/out_b32_on.safetensors", .{dir_path});
    defer allocator.free(out_b32_on);
    const out_b32_off = try std.fmt.allocPrint(allocator, "{s}/out_b32_off.safetensors", .{dir_path});
    defer allocator.free(out_b32_off);
    const opts_b32_on = QuantOptions{
        .format = .hi4,
        .hessian = acts_path,
        .hessian_accumulate = true,
        .hi4_had_block = 32,
        .hi4_group_size = 32,
        .hi4_signrot = true,
        .hi4_qronos = true,
    };
    const opts_b32_off = QuantOptions{
        .format = .hi4,
        .hessian = acts_path,
        .hessian_accumulate = true,
        .hi4_had_block = 32,
        .hi4_group_size = 32,
        .hi4_signrot = false,
        .hi4_qronos = false,
    };
    try quantizeTensorHi4(allocator, std.testing.io, src_path, "layer.weight", out_b32_on, &opts_b32_on);
    try quantizeTensorHi4(allocator, std.testing.io, src_path, "layer.weight", out_b32_off, &opts_b32_off);
    var loaded_on = try readSafetensorsFields(allocator, std.testing.io, out_b32_on);
    defer loaded_on.deinit();
    var loaded_off = try readSafetensorsFields(allocator, std.testing.io, out_b32_off);
    defer loaded_off.deinit();
    const cfg_b32 = "{\"quantization_config\":{\"quant_method\":\"hi4\",\"version\":\"hi4\",\"rotation\":\"had\",\"had_block\":32}}";
    var state_b32 = try hi4.loadDequantizedHi4(allocator, cfg_b32, loaded_on.fields);
    defer state_b32.deinit();
    const w_b32 = (try state_b32.getF32("layer.weight")) orelse return error.MissingLoadedWeight;
    for (w_b32) |v| try std.testing.expect(std.math.isFinite(v));
    try std.testing.expect(!std.mem.eql(u8, loaded_on.field("layer.hi4_weight").?.data, loaded_off.field("layer.hi4_weight").?.data));
}

test "quantize-model hi4 writes tensor layout, config, and report manifest" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const dir_path = path_buf[0..dir_len];
    const src_st = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
    defer allocator.free(src_st);
    const src_cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    defer allocator.free(src_cfg);
    const out_st = try std.fmt.allocPrint(allocator, "{s}/out.safetensors", .{dir_path});
    defer allocator.free(out_st);
    const out_cfg = try std.fmt.allocPrint(allocator, "{s}/out.json", .{dir_path});
    defer allocator.free(out_cfg);

    const rows: usize = 128;
    const cols: usize = 128;
    try port_pipeline.writeTestLfm3Checkpoint(
        allocator,
        std.testing.io,
        dir_path,
        &.{.full_attention},
    );
    const corpus_text = "hi4 calibration corpus for tiny lfm3 model\n";
    const corpus_path = try std.fmt.allocPrint(allocator, "{s}/calib.txt", .{dir_path});
    defer allocator.free(corpus_path);
    try writeFileBytes(std.testing.io, corpus_path, corpus_text);
    const acts = [_]f32{ 0.25, -0.5, 0.75, 1.0 };
    const acts_path = try std.fmt.allocPrint(allocator, "{s}/acts.f32", .{dir_path});
    defer allocator.free(acts_path);
    try writeRawF32File(std.testing.io, acts_path, &acts);

    const uncalibrated = QuantOptions{ .format = .hi4 };
    try std.testing.expectError(
        error.Hi4CalibrationRequired,
        quantizeModelHi4(
            allocator,
            std.testing.io,
            src_st,
            src_cfg,
            out_st,
            out_cfg,
            &uncalibrated,
        ),
    );
    const raw_feed_opts = QuantOptions{
        .format = .hi4,
        .calib = corpus_path,
        .hessian = acts_path,
        .hessian_accumulate = true,
    };
    try std.testing.expectError(
        error.Hi4RawActivationFeedRejected,
        quantizeModelHi4(
            allocator,
            std.testing.io,
            src_st,
            src_cfg,
            out_st,
            out_cfg,
            &raw_feed_opts,
        ),
    );
    const raw_calib_opts = QuantOptions{ .format = .hi4, .calib = acts_path };
    try std.testing.expectError(
        error.Hi4CalibrationCorpusRequired,
        quantizeModelHi4(
            allocator,
            std.testing.io,
            src_st,
            src_cfg,
            out_st,
            out_cfg,
            &raw_calib_opts,
        ),
    );
    const opts = QuantOptions{ .format = .hi4, .calib = corpus_path };
    try quantizeModelHi4(
        allocator,
        std.testing.io,
        src_st,
        src_cfg,
        out_st,
        out_cfg,
        &opts,
    );

    const out_cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        out_cfg,
        allocator,
        .limited(1 << 20),
    );
    defer allocator.free(out_cfg_bytes);
    var parsed_cfg = try std.json.parseFromSlice(std.json.Value, allocator, out_cfg_bytes, .{});
    defer parsed_cfg.deinit();
    try std.testing.expectEqualStrings(
        "lfm3",
        parsed_cfg.value.object.get("model_type").?.string,
    );
    const qc = parsed_cfg.value.object.get("quantization_config").?.object;
    try std.testing.expectEqualStrings("hi4", qc.get("quant_method").?.string);
    try std.testing.expectEqualStrings("hi4", qc.get("version").?.string);
    try std.testing.expectEqual(@as(i64, 32), qc.get("group_size").?.integer);
    try std.testing.expectEqualStrings("had", qc.get("rotation").?.string);
    try std.testing.expect(qc.get("bpw").?.float > 0.0);
    try std.testing.expectEqual(true, qc.get("calibrated").?.bool);
    try std.testing.expectEqual(true, qc.get("gptq").?.bool);
    try std.testing.expectEqual(true, qc.get("act_order").?.bool);
    try std.testing.expectEqual(true, qc.get("act_order_gptq").?.bool);
    try std.testing.expectEqual(true, qc.get("qad").?.bool);
    try std.testing.expectEqual(true, qc.get("activation_qad").?.bool);
    const expected_hash = hi4_act_qad.sha256Hex(corpus_text);
    try std.testing.expectEqualStrings(&expected_hash, qc.get("corpus_hash").?.string);
    const h_stats = qc.get("hessian_stats").?.array;
    try std.testing.expectEqual(@as(usize, 7), h_stats.items.len);
    var saw_q_stat = false;
    for (h_stats.items) |stat| {
        try std.testing.expectEqual(@as(i64, @intCast(corpus_text.len)), stat.object.get("samples").?.integer);
        try std.testing.expect(stat.object.get("trace").?.float > 0.0);
        if (std.mem.eql(u8, stat.object.get("name").?.string, "model.layers.0.self_attn.q_proj.weight")) {
            saw_q_stat = true;
        }
    }
    try std.testing.expect(saw_q_stat);

    var loaded = try readSafetensorsFields(allocator, std.testing.io, out_st);
    defer loaded.deinit();
    const base = "model.layers.0.self_attn.q_proj";
    const weight_field = try std.fmt.allocPrint(allocator, "{s}.hi4_weight", .{base});
    defer allocator.free(weight_field);
    const row_scale_field = try std.fmt.allocPrint(allocator, "{s}.hi4_row_scale", .{base});
    defer allocator.free(row_scale_field);
    const group_scale_field = try std.fmt.allocPrint(allocator, "{s}.hi4_group_scale", .{base});
    defer allocator.free(group_scale_field);
    const rot_signs_field = try std.fmt.allocPrint(allocator, "{s}.hi4_rot_signs", .{base});
    defer allocator.free(rot_signs_field);
    try std.testing.expect(loaded.field(weight_field) != null);
    try std.testing.expect(loaded.field(row_scale_field) != null);
    try std.testing.expect(loaded.field(group_scale_field) != null);
    try std.testing.expectEqual(
        hi4.FieldDType.f8_e4m3,
        loaded.field(group_scale_field).?.dtype,
    );
    try std.testing.expect(loaded.field(rot_signs_field) != null);
    try std.testing.expect(loaded.field("model.layers.0.self_attn.q_proj.weight") == null);

    const norm_field = loaded.field("model.norm.weight") orelse return error.MissingNormField;
    try std.testing.expectEqual(hi4.FieldDType.f32, norm_field.dtype);
    try std.testing.expectEqual(cols * 4, norm_field.data.len);
    const embed_field = loaded.field("model.embed_tokens.weight") orelse return error.MissingEmbedField;
    try std.testing.expectEqual(hi4.FieldDType.f32, embed_field.dtype);
    try std.testing.expectEqual(256 * cols * 4, embed_field.data.len);

    var state = try hi4.loadDequantizedHi4(allocator, out_cfg_bytes, loaded.fields);
    defer state.deinit();
    const loaded_weight = (try state.getF32("model.layers.0.self_attn.q_proj.weight")) orelse
        return error.MissingLoadedWeight;
    try std.testing.expectEqual(rows * cols, loaded_weight.len);
    for (loaded_weight) |v| try std.testing.expect(std.math.isFinite(v));
    const loaded_norm = (try state.getF32("model.norm.weight")) orelse return error.MissingLoadedNorm;
    try std.testing.expectEqual(cols, loaded_norm.len);
    for (loaded_norm) |v| try std.testing.expectEqual(@as(f32, 1.0), v);

    const report_path = try std.fs.path.join(allocator, &.{ dir_path, hi4.HI4_REPORT_FILENAME });
    defer allocator.free(report_path);
    const report_bytes = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        report_path,
        allocator,
        .limited(1 << 20),
    );
    defer allocator.free(report_bytes);
    var report = try hi4.exportReportFromJson(allocator, report_bytes);
    defer report.deinit(allocator);
    try std.testing.expectEqualStrings(hi4.HI4_QUANT_METHOD, report.quant_method);
    try std.testing.expectEqualStrings(hi4.HI4_VERSION, report.version);
    try std.testing.expectEqual(@as(usize, 7), report.quantized_layers);
    try std.testing.expectEqual(@as(usize, 10), report.non_quant_tensors);
    try std.testing.expectEqual(@as(u64, 10 * rows * cols), report.weights);
    try std.testing.expect(report.bpw > 0.0);
    try std.testing.expect(report.sqnr_min_db != null);
    try std.testing.expect(std.math.isFinite(report.sqnr_min_db.?));
    try std.testing.expect(report.calibrated);
    try std.testing.expect(report.gptq);
    try std.testing.expect(report.act_order);
    try std.testing.expect(report.qad);
    try std.testing.expect(report.activation_qad);
    try std.testing.expectEqual(@as(usize, 32), report.group_size);
    try std.testing.expectEqualStrings(&expected_hash, report.corpus_hash);
    var report_raw = try std.json.parseFromSlice(std.json.Value, allocator, report_bytes, .{});
    defer report_raw.deinit();
    try std.testing.expectEqual(true, report_raw.value.object.get("calibrated").?.bool);
    try std.testing.expectEqual(true, report_raw.value.object.get("gptq").?.bool);
    try std.testing.expectEqual(true, report_raw.value.object.get("act_order").?.bool);
    try std.testing.expectEqual(true, report_raw.value.object.get("qad").?.bool);
    try std.testing.expectEqual(true, report_raw.value.object.get("activation_qad").?.bool);
    try std.testing.expectEqualStrings(
        &expected_hash,
        report_raw.value.object.get("corpus_hash").?.string,
    );
    try std.testing.expectEqual(@as(usize, 7), report_raw.value.object.get("hessian_stats").?.array.items.len);
    try std.testing.expect(report_raw.value.object.get("sqnr_min_db") != null);
}

test "quantize-model hi4 sharded round-trip matches single file" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const dir_path = path_buf[0..dir_len];
    const src_st = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
    defer allocator.free(src_st);
    const src_cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    defer allocator.free(src_cfg);
    const single_st = try std.fmt.allocPrint(allocator, "{s}/single.safetensors", .{dir_path});
    defer allocator.free(single_st);
    const single_cfg = try std.fmt.allocPrint(allocator, "{s}/single.json", .{dir_path});
    defer allocator.free(single_cfg);
    const shard_dir = try std.fmt.allocPrint(allocator, "{s}/shards", .{dir_path});
    defer allocator.free(shard_dir);
    const shard_cfg = try std.fmt.allocPrint(allocator, "{s}/shards.json", .{dir_path});
    defer allocator.free(shard_cfg);

    const rows: usize = 128;
    const cols: usize = 128;
    try port_pipeline.writeTestLfm3Checkpoint(
        allocator,
        std.testing.io,
        dir_path,
        &.{ .full_attention, .sliding_attention },
    );
    const corpus_text = "hi4 sharded calibration corpus for tiny lfm3 model\n";
    const corpus_path = try std.fmt.allocPrint(allocator, "{s}/calib.txt", .{dir_path});
    defer allocator.free(corpus_path);
    try writeFileBytes(std.testing.io, corpus_path, corpus_text);

    const single_opts = QuantOptions{ .format = .hi4, .calib = corpus_path };
    try quantizeModelHi4(
        allocator,
        std.testing.io,
        src_st,
        src_cfg,
        single_st,
        single_cfg,
        &single_opts,
    );

    const sharded_opts = QuantOptions{
        .format = .hi4,
        .calib = corpus_path,
        .shard_bytes = 200000,
    };
    try quantizeModelHi4(
        allocator,
        std.testing.io,
        src_st,
        src_cfg,
        shard_dir,
        shard_cfg,
        &sharded_opts,
    );

    const cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(
        std.testing.io,
        single_cfg,
        allocator,
        .limited(1 << 20),
    );
    defer allocator.free(cfg_bytes);
    var single_fields = try readSafetensorsFields(allocator, std.testing.io, single_st);
    defer single_fields.deinit();
    var sharded_fields = try readShardedSafetensorsFields(allocator, std.testing.io, shard_dir);
    defer sharded_fields.deinit();
    try std.testing.expect(sharded_fields.shard_count >= 2);
    try std.testing.expect(sharded_fields.field("model.layers.0.self_attn.q_proj.weight") == null);
    try std.testing.expectEqual(single_fields.fields.len, sharded_fields.fields.len);
    for (single_fields.fields) |single_field| {
        const sharded_field = sharded_fields.field(single_field.name) orelse
            return error.MissingShardedField;
        try std.testing.expectEqual(single_field.dtype, sharded_field.dtype);
        try std.testing.expectEqualSlices(usize, single_field.shape, sharded_field.shape);
        try std.testing.expectEqualSlices(u8, single_field.data, sharded_field.data);
    }
    const group_scale_name = "model.layers.0.self_attn.q_proj.hi4_group_scale";
    const group_scale = sharded_fields.field(group_scale_name) orelse
        return error.MissingGroupScale;
    try std.testing.expectEqual(hi4.FieldDType.f8_e4m3, group_scale.dtype);
    try std.testing.expectEqual(rows * (cols / hi4.HI4_GROUP), group_scale.data.len);

    var single_state = try hi4.loadDequantizedHi4(allocator, cfg_bytes, single_fields.fields);
    defer single_state.deinit();
    var sharded_state = try hi4.loadDequantizedHi4(allocator, cfg_bytes, sharded_fields.fields);
    defer sharded_state.deinit();
    const names = [_][]const u8{
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.1.self_attn.k_proj.weight",
        "model.norm.weight",
    };
    for (names) |name| {
        const single_tensor = (try single_state.getF32(name)) orelse
            return error.MissingLoadedTensor;
        const sharded_tensor = (try sharded_state.getF32(name)) orelse
            return error.MissingLoadedTensor;
        try std.testing.expectEqual(single_tensor.len, sharded_tensor.len);
        for (single_tensor, sharded_tensor) |a, b| {
            try std.testing.expect(std.math.isFinite(a));
            try std.testing.expect(std.math.isFinite(b));
            try std.testing.expectEqual(a, b);
        }
    }
}

test "cli extra codec 9 encodes decodable tile words and verifies with finite SQNR" {
    const allocator = std.testing.allocator;
    const codec = try extra_codecs.codecById(9);
    try std.testing.expectEqual(@as(u8, 9), codec.code_id);
    try std.testing.expectEqual(@as(u16, 32), codec.n_words);

    var cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "layer.weight", "out.safetensors", "--codec", codec.name,
    });
    defer cli.deinit(allocator);
    const opts = try resolveQuantOptions(&cli, 3);
    try std.testing.expectEqual(@as(u8, 9), opts.codec_id);

    const rows: usize = 16;
    const cols: usize = 128;
    var data: [rows * cols]f32 = undefined;
    for (&data, 0..) |*x, i| {
        const raw: i32 = @intCast((i * 13 + 7) % 29);
        x.* = @as(f32, @floatFromInt(raw - 14)) / 5.0;
    }
    var enc = try encodeMatrixBlkForCodec(allocator, opts.codec_id, rows, cols, &data, 0, null);
    defer enc.deinit(allocator);

    try std.testing.expectEqual(@as(usize, 1), enc.tile_code_id.len);
    try std.testing.expectEqual(@as(u8, 9), enc.tile_code_id[0]);
    try std.testing.expectEqual(rows, enc.row_scale.len);
    const n_kt = cols / 16;
    const n_words: usize = codec.n_words;
    try std.testing.expectEqual(n_kt * n_words, enc.codes.len);

    var nonzero_words: usize = 0;
    var nonzero_q: usize = 0;
    for (0..n_kt) |kt| {
        const words = enc.codes[kt * n_words ..][0..n_words];
        var decoded_port: [256]i8 = undefined;
        try extra_codecs.decodeTile(codec, extra_codecs.Words.init(words), .{ .strict = true }, &decoded_port);
        var decoded_v6: [256]i8 = undefined;
        try v6.decodeTileV6(9, words, null, null, true, &decoded_v6);
        try std.testing.expectEqualSlices(i8, &decoded_port, &decoded_v6);
        for (words) |w| {
            if (w != 0) nonzero_words += 1;
        }
        for (decoded_port) |qv| {
            if (qv != 0) nonzero_q += 1;
        }
    }
    try std.testing.expect(nonzero_words > 0);
    try std.testing.expect(nonzero_q > 0);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const src_path = try std.fmt.allocPrint(allocator, "{s}/src.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(src_path);
    const quant_path = try std.fmt.allocPrint(allocator, "{s}/quant.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(quant_path);
    const src_shape = [_]usize{ rows, cols };
    try sw.write(allocator, std.testing.io, src_path, &.{
        .{ .name = "layer.weight", .dtype = "F32", .shape = &src_shape, .data = std.mem.sliceAsBytes(&data) },
    });
    const codes_shape = [_]usize{enc.codes.len};
    const ids_shape = [_]usize{enc.tile_code_id.len};
    const scales_shape = [_]usize{enc.row_scale.len};
    try sw.write(allocator, std.testing.io, quant_path, &.{
        .{ .name = "layer.hi2v6_codes", .dtype = "I32", .shape = &codes_shape, .data = std.mem.sliceAsBytes(enc.codes) },
        .{ .name = "layer.hi2v6_tile_code_id", .dtype = "U8", .shape = &ids_shape, .data = enc.tile_code_id },
        .{ .name = "layer.hi2v6_row_scale", .dtype = "F32", .shape = &scales_shape, .data = std.mem.sliceAsBytes(enc.row_scale) },
    });
    var report = try verify.verifyModel(allocator, std.testing.io, src_path, quant_path);
    defer report.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 1), report.tensors.len);
    try std.testing.expectEqual(@as(?u8, 9), report.tensors[0].cid);
    try std.testing.expect(std.math.isFinite(report.sqnr_db));
    try std.testing.expect(report.sqnr_db > 0.0);
}

test "qad-model CLI parses arguments runs full QAD and writes reports" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root);
    const model_dir = try std.fmt.allocPrint(allocator, "{s}/model", .{root});
    defer allocator.free(model_dir);
    const calib_path = try std.fmt.allocPrint(allocator, "{s}/calib.txt", .{root});
    defer allocator.free(calib_path);
    const out_dir = try std.fmt.allocPrint(allocator, "{s}/out", .{root});
    defer allocator.free(out_dir);

    try port_pipeline.writeTestLfm3Hi2V6Checkpoint(allocator, io, model_dir);
    const calib_text = try allocator.alloc(u8, 262_144);
    defer allocator.free(calib_text);
    @memset(calib_text, 'a');
    try writeFileBytes(io, calib_path, calib_text);

    try runQadModelCli(allocator, io, &.{
        model_dir,
        calib_path,
        out_dir,
        "--steps",
        "1",
        "--seq-len",
        "64",
        "--eval-seqs",
        "1",
        "--bootstrap-samples",
        "8",
        "--bootstrap-block-tokens",
        "4",
    });

    const report_path = try std.fmt.allocPrint(allocator, "{s}/qad_report.json", .{out_dir});
    defer allocator.free(report_path);
    var report = try port_pipeline.readJsonFile(allocator, io, report_path, 16 * 1024 * 1024);
    defer report.deinit(allocator);
    try std.testing.expectEqualStrings("qad", report.getString("format_version").?);
    try std.testing.expectEqual(@as(i64, 8), report.getInteger("layer_count").?);
    try std.testing.expect(report.getInteger("calibration_tokens").? >= 262_144);
    try std.testing.expect(report.getBool("bitstream_preserved").?);
    try std.testing.expect(report.get("checks").?.getBool("bitstream_invariant").?);
    try std.testing.expect(report.get("export").?.getBool("reloaded").?);
    const gate_path = try std.fmt.allocPrint(allocator, "{s}/qad_gate.json", .{out_dir});
    defer allocator.free(gate_path);
    try std.testing.expect(try port_pipeline.pathIsFile(io, allocator, gate_path));
}

test "quantize-model decodes sharded synthetic MXFP4 experts and MXFP8 dense end to end" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..dir_len];

    const model_dir = try std.fmt.allocPrint(allocator, "{s}/sharded_model", .{root});
    defer allocator.free(model_dir);
    const out_dir = try std.fmt.allocPrint(allocator, "{s}/out", .{root});
    defer allocator.free(out_dir);
    try std.Io.Dir.cwd().createDirPath(io, model_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    var shard1 = std.ArrayList(sw.Field).empty;
    var shard2 = std.ArrayList(sw.Field).empty;
    const q_bytes = try a.alloc(u8, 32 * 128);
    for (q_bytes, 0..) |*b, i| b.* = @intCast(0x38 + (i % 7));
    const q_scale = try a.alloc(u8, 32 * 4);
    @memset(q_scale, 127);
    try shard1.append(a, .{
        .name = "model.layers.0.self_attn.q_proj.weight",
        .dtype = "F8_E4M3",
        .shape = &[_]usize{ 32, 128 },
        .data = q_bytes,
    });
    try shard1.append(a, .{
        .name = "model.layers.0.self_attn.q_proj.weight_scale",
        .dtype = "F8_E8M0",
        .shape = &[_]usize{ 32, 4 },
        .data = q_scale,
    });
    var norm_vals: [128]f32 = undefined;
    for (&norm_vals, 0..) |*v, i| v.* = 1.0 + @as(f32, @floatFromInt(i % 5)) * 0.01;
    try shard1.append(a, .{
        .name = "model.norm.weight",
        .dtype = "F32",
        .shape = &[_]usize{128},
        .data = std.mem.sliceAsBytes(&norm_vals),
    });

    for (0..2) |expert| {
        for ([_][]const u8{ "w1", "w2" }) |proj| {
            const packed_data = try a.alloc(u8, 32 * 64);
            for (packed_data, 0..) |*b, i| {
                const lo: u8 = @intCast((i + expert + 1) % 16);
                const hi: u8 = @intCast((i * 3 + expert) % 16);
                b.* = lo | (hi << 4);
            }
            const scale = try a.alloc(u8, 32 * 4);
            @memset(scale, 127);
            const prefix = try std.fmt.allocPrint(a, "model.layers.0.ffn.experts.{d}.{s}", .{ expert, proj });
            const wname = try std.fmt.allocPrint(a, "{s}.weight", .{prefix});
            const sname = try std.fmt.allocPrint(a, "{s}.weight_scale", .{prefix});
            try shard2.append(a, .{
                .name = wname,
                .dtype = "I8",
                .shape = &[_]usize{ 32, 64 },
                .data = packed_data,
            });
            try shard2.append(a, .{
                .name = sname,
                .dtype = "F8_E8M0",
                .shape = &[_]usize{ 32, 4 },
                .data = scale,
            });
        }
    }

    const shard1_name = "model-00001-of-00002.safetensors";
    const shard2_name = "model-00002-of-00002.safetensors";
    const shard1_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, shard1_name });
    defer allocator.free(shard1_path);
    const shard2_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ model_dir, shard2_name });
    defer allocator.free(shard2_path);
    try sw.write(allocator, io, shard1_path, shard1.items);
    try sw.write(allocator, io, shard2_path, shard2.items);

    var index_buf = std.Io.Writer.Allocating.init(allocator);
    defer index_buf.deinit();
    var jw: std.json.Stringify = .{ .writer = &index_buf.writer, .options = .{} };
    try jw.beginObject();
    try jw.objectField("weight_map");
    try jw.beginObject();
    for (shard1.items) |field| {
        try jw.objectField(field.name);
        try jw.write(shard1_name);
    }
    for (shard2.items) |field| {
        try jw.objectField(field.name);
        try jw.write(shard2_name);
    }
    try jw.endObject();
    try jw.endObject();
    const index_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{model_dir});
    defer allocator.free(index_path);
    try writeFileBytes(io, index_path, index_buf.written());
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{model_dir});
    defer allocator.free(cfg_path);
    try writeFileBytes(io, cfg_path,
        \\{"model_type":"deepseek_v41","architectures":["DeepseekV41ForCausalLM"],"hidden_size":128,"num_hidden_layers":1}
    );

    const out_st = try std.fmt.allocPrint(allocator, "{s}/quant.safetensors", .{out_dir});
    defer allocator.free(out_st);
    const out_cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{out_dir});
    defer allocator.free(out_cfg);
    var opts = QuantOptions{
        .allow_nonproduction = true,
        .qad = false,
        .target_bpw = 2.5,
        .target_bpw_text = "2.5",
        .codec_id = 2,
    };
    try quantizeModelV62(allocator, io, model_dir, cfg_path, out_st, out_cfg, &opts);

    const deq_dir = try std.fmt.allocPrint(allocator, "{s}/deq", .{out_dir});
    defer allocator.free(deq_dir);
    var report_buf: [512]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&report_buf);
    const stats = try dequant.dequantModel(allocator, out_st, deq_dir, &disc.writer);
    try std.testing.expectEqual(@as(usize, 5), stats.quantized_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.unquantized_tensors);
    const deq_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{deq_dir});
    defer allocator.free(deq_path);
    var reloaded = try sfp.SafetensorsFile.open(allocator, io, deq_path);
    defer reloaded.deinit();
    for (reloaded.tensors) |*meta| {
        const bytes = reloaded.data(meta);
        const n = meta.numel();
        switch (meta.dtype) {
            .f16 => {
                for (0..n) |i| {
                    const v: f16 = @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little));
                    try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(v))));
                }
            },
            .f32 => {
                for (0..n) |i| {
                    const v: f32 = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
                    try std.testing.expect(std.math.isFinite(v));
                }
            },
            else => {},
        }
    }
}

test "quantize-model decodes synthetic MXFP4 experts and MXFP8 dense end to end" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..dir_len];

    const src_st = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
    defer allocator.free(src_st);
    const src_cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    defer allocator.free(src_cfg);
    const out_st = try std.fmt.allocPrint(allocator, "{s}/quant.safetensors", .{dir_path});
    defer allocator.free(out_st);
    const out_cfg = try std.fmt.allocPrint(allocator, "{s}/quant.json", .{dir_path});
    defer allocator.free(out_cfg);
    const dequant_dir = try std.fmt.allocPrint(allocator, "{s}/dequant", .{dir_path});
    defer allocator.free(dequant_dir);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var fields = std.ArrayList(sw.Field).empty;

    const dense_shape = [_]usize{ 32, 128 };
    const scale_shape = [_]usize{ 32, 4 };
    const dense_bytes = try a.alloc(u8, 32 * 128);
    for (dense_bytes, 0..) |*b, i| b.* = if ((i % 7) == 0) 0x30 else 0x38;
    const scale_bytes = try a.alloc(u8, 32 * 4);
    @memset(scale_bytes, 127);
    const dense_name = try a.dupe(u8, "model.layers.0.self_attn.q_proj.weight");
    const dense_scale_name = try a.dupe(u8, "model.layers.0.self_attn.q_proj.weight_scale");
    try fields.append(a, .{ .name = dense_name, .dtype = "F8_E4M3", .shape = &dense_shape, .data = dense_bytes });
    try fields.append(a, .{ .name = dense_scale_name, .dtype = "U8", .shape = &scale_shape, .data = scale_bytes });

    const packed_shape = [_]usize{ 32, 64 };
    for (0..2) |expert| {
        for ([_][]const u8{ "w1", "w2" }) |proj| {
            const packed_data = try a.alloc(u8, 32 * 64);
            for (packed_data, 0..) |*b, i| {
                const lo: u8 = @intCast((i + expert + 1) % 16);
                const hi: u8 = @intCast((i * 3 + expert) % 16);
                b.* = lo | (hi << 4);
            }
            const scale = try a.alloc(u8, 32 * 4);
            @memset(scale, 127);
            const prefix = try std.fmt.allocPrint(a, "model.layers.0.ffn.experts.{d}.{s}", .{ expert, proj });
            const wname = try std.fmt.allocPrint(a, "{s}.weight", .{prefix});
            const sname = try std.fmt.allocPrint(a, "{s}.weight_scale", .{prefix});
            try fields.append(a, .{ .name = wname, .dtype = "I8", .shape = &packed_shape, .data = packed_data });
            try fields.append(a, .{ .name = sname, .dtype = "U8", .shape = &scale_shape, .data = scale });
        }
    }

    var norm_values: [128]f32 = undefined;
    @memset(&norm_values, 1.0);
    const norm_shape = [_]usize{128};
    try fields.append(a, .{ .name = "model.norm.weight", .dtype = "F32", .shape = &norm_shape, .data = std.mem.sliceAsBytes(&norm_values) });

    try sw.write(allocator, io, src_st, fields.items);
    try writeFileBytes(io, src_cfg, "{\"model_type\":\"deepseek_v41\",\"architectures\":[\"DeepseekV41ForCausalLM\"],\"hidden_size\":128,\"num_hidden_layers\":1}");

    var opts = QuantOptions{
        .allow_nonproduction = true,
        .qad = false,
        .target_bpw = 2.5,
        .target_bpw_text = "2.5",
        .codec_id = 2,
    };
    try quantizeModelV62(allocator, io, src_st, src_cfg, out_st, out_cfg, &opts);

    var report_buf: [512]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&report_buf);
    const stats = try dequant.dequantModel(allocator, out_st, dequant_dir, &disc.writer);
    try std.testing.expectEqual(@as(usize, 5), stats.quantized_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.unquantized_tensors);

    const reloaded_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dequant_dir});
    defer allocator.free(reloaded_path);
    var reloaded = try sfp.SafetensorsFile.open(allocator, io, reloaded_path);
    defer reloaded.deinit();
    for (reloaded.tensors) |*meta| {
        const bytes = reloaded.data(meta);
        const n = meta.numel();
        switch (meta.dtype) {
            .f16 => {
                for (0..n) |i| {
                    const v: f16 = @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little));
                    try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(v))));
                }
            },
            .f32 => {
                for (0..n) |i| {
                    const v: f32 = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
                    try std.testing.expect(std.math.isFinite(v));
                }
            },
            else => {},
        }
    }
}

test "target-bpw 2.8 mixes optimized cid5/cid6 by weight; exact tiers stay single-codec" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..dir_len];

    const src_st = try std.fmt.allocPrint(allocator, "{s}/model.safetensors", .{dir_path});
    defer allocator.free(src_st);
    const src_cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    defer allocator.free(src_cfg);
    const single_st = try std.fmt.allocPrint(allocator, "{s}/single.safetensors", .{dir_path});
    defer allocator.free(single_st);
    const single_cfg = try std.fmt.allocPrint(allocator, "{s}/single.json", .{dir_path});
    defer allocator.free(single_cfg);
    const out28_st = try std.fmt.allocPrint(allocator, "{s}/out28.safetensors", .{dir_path});
    defer allocator.free(out28_st);
    const out28_cfg = try std.fmt.allocPrint(allocator, "{s}/out28.json", .{dir_path});
    defer allocator.free(out28_cfg);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const mixed_shapes = [_]struct { name: []const u8, rows: usize, cols: usize }{
        .{ .name = "model.layers.0.0.weight", .rows = 32, .cols = 128 },
        .{ .name = "model.layers.0.1.weight", .rows = 16, .cols = 128 },
        .{ .name = "model.layers.0.2.weight", .rows = 16, .cols = 128 },
        .{ .name = "model.layers.0.3.weight", .rows = 16, .cols = 128 },
    };
    var mixed_fields = std.ArrayList(sw.Field).empty;
    for (mixed_shapes) |shape_desc| {
        const shape = try a.alloc(usize, 2);
        shape[0] = shape_desc.rows;
        shape[1] = shape_desc.cols;
        const elems = shape_desc.rows * shape_desc.cols;
        const data = try a.alloc(f32, elems);
        for (data, 0..) |*x, i| {
            const raw: i32 = @as(i32, @intCast(i % 31)) - 15;
            x.* = @as(f32, @floatFromInt(raw)) / 8.0;
        }
        try mixed_fields.append(a, .{
            .name = shape_desc.name,
            .dtype = "F32",
            .shape = shape,
            .data = std.mem.sliceAsBytes(data),
        });
    }
    try sw.write(allocator, io, src_st, mixed_fields.items);
    try writeFileBytes(io, src_cfg, "{\"model_type\":\"qwen3\",\"hidden_size\":128}");

    const single_shape = [_]usize{ 16, 128 };
    const single_data = try a.alloc(f32, 16 * 128);
    for (single_data, 0..) |*x, i| {
        const raw: i32 = @as(i32, @intCast(i % 29)) - 14;
        x.* = @as(f32, @floatFromInt(raw)) / 7.0;
    }
    try sw.write(allocator, io, single_st, &.{
        .{
            .name = "model.layers.0.self_attn.q_proj.weight",
            .dtype = "F32",
            .shape = &single_shape,
            .data = std.mem.sliceAsBytes(single_data),
        },
    });
    try writeFileBytes(io, single_cfg, "{\"model_type\":\"qwen3\",\"hidden_size\":128}");

    var cli28 = try parseQuantCli(allocator, &.{
        "src.safetensors",       "config.json", "out.safetensors", "out.json",
        "--target-bpw",          "2.8",         "--qad",           "1",
        "--allow-nonproduction",
    });
    defer cli28.deinit(allocator);
    const opts28 = try resolveQuantOptions(&cli28, 4);
    const plan28 = opts28.codec_plan.?;
    try std.testing.expectEqual(@as(u8, 5), plan28.low_id);
    try std.testing.expectEqual(@as(u8, 6), plan28.high_id);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), plan28.high_frac, 1e-12);
    try std.testing.expectEqualStrings("u24_tri_f1_k2p75_d4", plan28.low_code);
    try std.testing.expectEqualStrings("u24_tri_f1_k3_d3", plan28.high_code);
    try quantizeModelV62(allocator, io, src_st, src_cfg, out28_st, out28_cfg, &opts28);

    const out28_cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, out28_cfg, allocator, .limited(1 << 20));
    defer allocator.free(out28_cfg_bytes);
    const parsed28 = try std.json.parseFromSlice(std.json.Value, allocator, out28_cfg_bytes, .{});
    defer parsed28.deinit();
    const qc28 = parsed28.value.object.get("quantization_config").?.object;
    try std.testing.expectEqualStrings("u24_tri_f1_k2p75_d4", qc28.get("low_code").?.string);
    try std.testing.expectEqualStrings("u24_tri_f1_k3_d3", qc28.get("high_code").?.string);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), qc28.get("high_frac").?.float, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.8), qc28.get("target_bpw").?.float, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), qc28.get("encoded_high_fraction").?.float, 1e-9);
    try std.testing.expectEqual(@as(i64, 4), qc28.get("quantized_tensors").?.integer);
    try std.testing.expectEqual(@as(i64, 4), qc28.get("tensor_count").?.integer);
    try std.testing.expectEqual(@as(i64, 10240), qc28.get("weights").?.integer);
    const recorded28_bpw = qc28.get("actual_encoded_bpw").?.float;
    try std.testing.expect(@abs(recorded28_bpw - 2.8) <= 2.8 * 0.01);
    try std.testing.expectApproxEqAbs(recorded28_bpw, qc28.get("actual_bpw").?.float, 1e-12);

    var out_sf = try sfp.SafetensorsFile.open(allocator, io, out28_st);
    defer out_sf.deinit();
    const ids_suffix = ".hi2v6_tile_code_id";
    var quantized_count: usize = 0;
    var total_bits: f64 = 0.0;
    var total_weights: f64 = 0.0;
    var high_weights: f64 = 0.0;
    var low_weights: f64 = 0.0;
    var saw_cid5 = false;
    var saw_cid6 = false;
    var mixed_strip_tensors: usize = 0;
    for (out_sf.tensors) |*tm| {
        if (!std.mem.endsWith(u8, tm.name, ids_suffix)) continue;
        quantized_count += 1;
        const ids_bytes = out_sf.data(tm);
        const prefix = tm.name[0 .. tm.name.len - ids_suffix.len];
        const codes_name = try std.fmt.allocPrint(allocator, "{s}.hi2v6_codes", .{prefix});
        defer allocator.free(codes_name);
        const codes_meta = out_sf.get(codes_name) orelse return error.MissingTensor;
        const codes_numel = codes_meta.numel();
        var strip_words: usize = 0;
        var tensor_has_low = false;
        var tensor_has_high = false;
        for (ids_bytes) |cid| {
            const spec = try v6.codeSpec(cid);
            strip_words += @as(usize, spec.n_words);
            if (cid == 5) {
                saw_cid5 = true;
                tensor_has_low = true;
            }
            if (cid == 6) {
                saw_cid6 = true;
                tensor_has_high = true;
            }
            try std.testing.expect(cid == 5 or cid == 6);
        }
        if (tensor_has_low and tensor_has_high) mixed_strip_tensors += 1;
        try std.testing.expect(strip_words > 0);
        try std.testing.expectEqual(@as(usize, 0), codes_numel % strip_words);
        const n_kt = codes_numel / strip_words;
        const rows = ids_bytes.len * 16;
        const cols = n_kt * 16;
        const strip_weights: f64 = @floatFromInt(16 * cols);
        const weights: f64 = @floatFromInt(rows * cols);
        total_weights += weights;
        for (ids_bytes) |cid| {
            const spec = try v6.codeSpec(cid);
            total_bits += @as(f64, @floatFromInt(n_kt)) * @as(f64, @floatFromInt(spec.n_words)) * 32.0;
            if (cid == 6) high_weights += strip_weights;
            if (cid == 5) low_weights += strip_weights;
        }
    }
    try std.testing.expectEqual(@as(usize, 4), quantized_count);
    try std.testing.expect(saw_cid5);
    try std.testing.expect(saw_cid6);
    try std.testing.expectEqual(@as(usize, 1), mixed_strip_tensors);
    try std.testing.expect(high_weights > 0.0);
    try std.testing.expect(low_weights > 0.0);
    const measured28_bpw = total_bits / total_weights;
    std.debug.print("target-bpw 2.8 measured encoded bpw = {d:.9}, high weight fraction = {d:.9}\n", .{
        measured28_bpw,
        high_weights / total_weights,
    });
    try std.testing.expect(@abs(measured28_bpw - 2.8) <= 2.8 * 0.01);
    try std.testing.expectApproxEqAbs(measured28_bpw, recorded28_bpw, 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.2), high_weights / total_weights, 1e-9);

    const TierCase = struct {
        text: []const u8,
        target: f64,
        cid: u8,
        code: []const u8,
    };
    for ([_]TierCase{
        .{ .text = "2.75", .target = 2.75, .cid = 5, .code = "u24_tri_f1_k2p75_d4" },
        .{ .text = "3.0", .target = 3.0, .cid = 6, .code = "u24_tri_f1_k3_d3" },
    }) |tc| {
        const tier_st = try std.fmt.allocPrint(allocator, "{s}/tier_{s}.safetensors", .{ dir_path, tc.text });
        defer allocator.free(tier_st);
        const tier_cfg = try std.fmt.allocPrint(allocator, "{s}/tier_{s}.json", .{ dir_path, tc.text });
        defer allocator.free(tier_cfg);
        var cli = try parseQuantCli(allocator, &.{
            "src.safetensors",       "config.json", "out.safetensors", "out.json",
            "--target-bpw",          tc.text,       "--qad",           "0",
            "--allow-nonproduction",
        });
        defer cli.deinit(allocator);
        const opts = try resolveQuantOptions(&cli, 4);
        const plan = opts.codec_plan.?;
        try std.testing.expectEqual(tc.cid, plan.low_id);
        try std.testing.expectEqual(tc.cid, plan.high_id);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), plan.high_frac, 1e-12);
        try quantizeModelV62(allocator, io, single_st, single_cfg, tier_st, tier_cfg, &opts);

        const tier_cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, tier_cfg, allocator, .limited(1 << 20));
        defer allocator.free(tier_cfg_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, tier_cfg_bytes, .{});
        defer parsed.deinit();
        const qc = parsed.value.object.get("quantization_config").?.object;
        try std.testing.expectEqualStrings(tc.code, qc.get("low_code").?.string);
        try std.testing.expectEqualStrings(tc.code, qc.get("high_code").?.string);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), qc.get("high_frac").?.float, 1e-12);
        try std.testing.expectApproxEqAbs(tc.target, qc.get("target_bpw").?.float, 1e-12);
        try std.testing.expectApproxEqAbs(tc.target, qc.get("actual_encoded_bpw").?.float, 1e-9);
        try std.testing.expectEqual(@as(i64, 1), qc.get("quantized_tensors").?.integer);
        const req = qc.get("requires").?;
        try std.testing.expectEqual(@as(usize, 1), req.array.items.len);
        try std.testing.expectEqualStrings(tc.code, req.array.items[0].string);

        var tier_sf = try sfp.SafetensorsFile.open(allocator, io, tier_st);
        defer tier_sf.deinit();
        var tier_strip_count: usize = 0;
        for (tier_sf.tensors) |*tm| {
            if (!std.mem.endsWith(u8, tm.name, ids_suffix)) continue;
            const ids_bytes = tier_sf.data(tm);
            for (ids_bytes) |cid| {
                try std.testing.expectEqual(tc.cid, cid);
                tier_strip_count += 1;
            }
        }
        try std.testing.expectEqual(@as(usize, 1), tier_strip_count);
    }

    var bad_cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "config.json", "out.safetensors", "out.json",
        "--target-bpw",    "9.0",
    });
    defer bad_cli.deinit(allocator);
    try std.testing.expectError(error.UnsupportedTargetBpw, resolveQuantOptions(&bad_cli, 4));
    var hi4_cli = try parseQuantCli(allocator, &.{
        "src.safetensors", "config.json", "out.safetensors", "out.json",
        "--format",        "hi4",         "--target-bpw",    "2.8",
    });
    defer hi4_cli.deinit(allocator);
    try std.testing.expectError(error.UnsupportedTargetBpw, resolveQuantOptions(&hi4_cli, 4));
}

test "parseQuantCli parses text-only and exclude-tensors options" {
    const allocator = std.testing.allocator;
    var cli = try parseQuantCli(allocator, &.{
        "src",
        "cfg",
        "out",
        "out.json",
        "--text-only",
        "--exclude-tensors",
        "^model\\.layers\\.0\\.ffn\\.",
    });
    defer cli.deinit(allocator);
    try std.testing.expect(cli.text_only);
    try std.testing.expectEqualStrings("^model\\.layers\\.0\\.ffn\\.", cli.exclude_tensors.?);
    const opts = try resolveQuantOptions(&cli, 4);
    try std.testing.expect(opts.text_only);
    try std.testing.expectEqualStrings("^model\\.layers\\.0\\.ffn\\.", opts.exclude_tensors.?);

    var cli_eq = try parseQuantCli(allocator, &.{
        "src", "cfg", "out", "out.json", "--text-only=false", "--exclude-tensors=vision\\.",
    });
    defer cli_eq.deinit(allocator);
    try std.testing.expect(!cli_eq.text_only);
    try std.testing.expectEqualStrings("vision\\.", cli_eq.exclude_tensors.?);
    try std.testing.expectError(
        error.DuplicateExcludeTensorsOption,
        parseQuantCli(allocator, &.{ "src", "cfg", "out", "out.json", "--exclude-tensors", "a", "--exclude-tensors=b" }),
    );
    try std.testing.expectError(
        error.InvalidValueForExcludeTensorsOption,
        parseQuantCli(allocator, &.{ "src", "cfg", "out", "out.json", "--exclude-tensors=" }),
    );
}

test "text-only preset drops non-text tensors and keeps text weights" {
    var drop = try port_pipeline.DropFilter.compile(std.testing.allocator, true, null);
    defer drop.deinit();
    const dropped = [_][]const u8{
        "model.layers.2.engram.embed.weight",
        "model.layers.2.engram.embed.weight_scale_inv",
        "engram.embed.weight",
        "model.layers.0.engram_layer.multi_head_embedding.embedding.weight",
        "model.layers.0.ple.ngram_embedding.shard_0.weight",
        "model.layers.0.ngram_embedding.shard_1.weight",
        "model.mtp.0.attn.q_proj.weight",
        "mtp.0.attn.q_proj.weight",
        "vision.patch_embed.weight",
        "vision_tower.blocks.0.weight",
        "model.visual.blocks.0.weight",
        "model.layers.0.vit.blocks.0.weight",
        "model.aligner.w1.weight",
        "model.image_start",
        "model.audio_encoder.weight",
        "lookup_table.weight",
    };
    for (dropped) |name| {
        try std.testing.expect(drop.excludes(name));
    }
    const kept = [_][]const u8{
        "model.embed_tokens.weight",
        "lm_head.weight",
        "model.norm.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.weight_scale",
        "model.layers.0.ffn.experts.0.w1.weight",
        "model.layers.0.router.weight",
    };
    for (kept) |name| {
        try std.testing.expect(!drop.excludes(name));
    }

    var custom = try port_pipeline.DropFilter.compile(std.testing.allocator, false, "^skip\\.");
    defer custom.deinit();
    try std.testing.expect(custom.active());
    try std.testing.expect(custom.excludes("skip.weight"));
    try std.testing.expect(!custom.excludes("model.layers.0.self_attn.q_proj.weight"));
    try std.testing.expectError(error.InvalidRegex, port_pipeline.DropFilter.compile(std.testing.allocator, false, "("));

    var unanchored = try port_pipeline.DropFilter.compile(std.testing.allocator, false, "engram");
    defer unanchored.deinit();
    try std.testing.expect(unanchored.excludes("model.layers.0.engram.embed.weight"));
    try std.testing.expect(!unanchored.excludes("model.layers.0.self_attn.q_proj.weight"));
}

test "quantize-model text-only skips engram shard and reloads finite" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root);
    const model_dir = try std.fs.path.join(allocator, &.{ root, "model" });
    defer allocator.free(model_dir);
    try std.Io.Dir.cwd().createDirPath(io, model_dir);
    const src_cfg = try std.fs.path.join(allocator, &.{ model_dir, "config.json" });
    defer allocator.free(src_cfg);
    try writeFileBytes(io, src_cfg,
        \\{"model_type":"deepseek_v41","architectures":["DeepseekV41ForCausalLM"],"hidden_size":128,"num_hidden_layers":1,"engram_layer_ids":[0],"vision_config":{"hidden_size":16},"vision_start_token_id":1}
    );

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const dense_shape = [_]usize{ 32, 128 };
    const scale_shape = [_]usize{ 32, 4 };
    const dense_bytes = try a.alloc(u8, 32 * 128);
    for (dense_bytes, 0..) |*b, i| b.* = if ((i % 7) == 0) 0x30 else 0x38;
    const dense_scale = try a.alloc(u8, 32 * 4);
    @memset(dense_scale, 127);
    const packed_shape = [_]usize{ 32, 64 };
    const packed_bytes = try a.alloc(u8, 32 * 64);
    for (packed_bytes, 0..) |*b, i| {
        const lo: u8 = @intCast(i % 16);
        const hi: u8 = @intCast((i * 3) % 16);
        b.* = lo | (hi << 4);
    }
    const packed_scale = try a.alloc(u8, 32 * 4);
    @memset(packed_scale, 127);
    var norm_values: [128]f32 = undefined;
    @memset(&norm_values, 1.0);
    const norm_shape = [_]usize{128};

    const dense_name = "model.layers.0.self_attn.q_proj.weight";
    const dense_scale_name = "model.layers.0.self_attn.q_proj.weight_scale";
    const packed_name = "model.layers.0.ffn.experts.0.w1.weight";
    const packed_scale_name = "model.layers.0.ffn.experts.0.w1.weight_scale";
    const norm_name = "model.norm.weight";

    const engram_shape = [_]usize{ 512, 512 };
    const engram_bytes = try a.alloc(u8, 512 * 512);
    @memset(engram_bytes, 0x38);
    const engram_scale_shape = [_]usize{ 512, 16 };
    const engram_scale = try a.alloc(u8, 512 * 16);
    @memset(engram_scale, 127);
    const engram_name = "model.layers.0.engram.embed.weight";
    const engram_scale_name = "model.layers.0.engram.embed.weight_scale";

    const shard1_name = "model-00001-of-00002.safetensors";
    const shard2_name = "model-00002-of-00002.safetensors";
    const shard1_path = try std.fs.path.join(a, &.{ model_dir, shard1_name });
    const shard2_path = try std.fs.path.join(a, &.{ model_dir, shard2_name });
    try sw.write(allocator, io, shard1_path, &.{
        .{ .name = dense_name, .dtype = "F8_E4M3", .shape = &dense_shape, .data = dense_bytes },
        .{ .name = dense_scale_name, .dtype = "U8", .shape = &scale_shape, .data = dense_scale },
        .{ .name = packed_name, .dtype = "I8", .shape = &packed_shape, .data = packed_bytes },
        .{ .name = packed_scale_name, .dtype = "U8", .shape = &scale_shape, .data = packed_scale },
        .{ .name = norm_name, .dtype = "F32", .shape = &norm_shape, .data = std.mem.sliceAsBytes(&norm_values) },
    });
    try sw.write(allocator, io, shard2_path, &.{
        .{ .name = engram_name, .dtype = "F8_E4M3", .shape = &engram_shape, .data = engram_bytes },
        .{ .name = engram_scale_name, .dtype = "U8", .shape = &engram_scale_shape, .data = engram_scale },
    });
    const index_path = try std.fs.path.join(a, &.{ model_dir, shards.INDEX_FILE_NAME });
    const index_json = try std.fmt.allocPrint(
        allocator,
        "{{\"metadata\":{{\"total_size\":{d}}},\"weight_map\":{{\"{s}\":\"{s}\",\"{s}\":\"{s}\",\"{s}\":\"{s}\",\"{s}\":\"{s}\",\"{s}\":\"{s}\",\"{s}\":\"{s}\",\"{s}\":\"{s}\"}}}}",
        .{
            dense_bytes.len + dense_scale.len + packed_bytes.len + packed_scale.len + 512 + engram_bytes.len + engram_scale.len,
            dense_name,
            shard1_name,
            dense_scale_name,
            shard1_name,
            packed_name,
            shard1_name,
            packed_scale_name,
            shard1_name,
            norm_name,
            shard1_name,
            engram_name,
            shard2_name,
            engram_scale_name,
            shard2_name,
        },
    );
    defer allocator.free(index_json);
    try writeFileBytes(io, index_path, index_json);

    const out_st = try std.fs.path.join(a, &.{ root, "quant.safetensors" });
    const out_cfg = try std.fs.path.join(a, &.{ root, "quant.json" });
    const dequant_dir = try std.fs.path.join(a, &.{ root, "dequant" });
    var opts = QuantOptions{
        .allow_nonproduction = true,
        .qad = false,
        .target_bpw = 2.5,
        .target_bpw_text = "2.5",
        .codec_id = 2,
        .text_only = true,
    };
    try quantizeModelV62(allocator, io, model_dir, src_cfg, out_st, out_cfg, &opts);

    const out_cfg_bytes = try std.Io.Dir.cwd().readFileAlloc(io, out_cfg, allocator, .limited(1 << 20));
    defer allocator.free(out_cfg_bytes);
    var parsed_cfg = try std.json.parseFromSlice(std.json.Value, allocator, out_cfg_bytes, .{});
    defer parsed_cfg.deinit();
    try std.testing.expect(switch (parsed_cfg.value.object.get("text_only") orelse return error.MissingConfigField) {
        .bool => |b| b,
        else => false,
    });
    try std.testing.expect(parsed_cfg.value.object.get("engram_layer_ids") == null);
    try std.testing.expect(parsed_cfg.value.object.get("vision_config") == null);
    try std.testing.expect(parsed_cfg.value.object.get("vision_start_token_id") == null);
    const qc_val = parsed_cfg.value.object.get("quantization_config") orelse return error.MissingConfigField;
    const qc = switch (qc_val) {
        .object => |o| o,
        else => return error.MissingConfigField,
    };
    try std.testing.expect(switch (qc.get("text_only") orelse return error.MissingConfigField) {
        .bool => |b| b,
        else => false,
    });
    try std.testing.expectEqualStrings("hi2", switch (qc.get("quant_method") orelse return error.MissingConfigField) {
        .string => |s| s,
        else => return error.MissingConfigField,
    });
    try std.testing.expect(qc.get("exclude_tensors") != null);
    const skipped_shards = switch (qc.get("skipped_shards") orelse return error.MissingConfigField) {
        .integer => |i| i,
        else => return error.MissingConfigField,
    };
    try std.testing.expectEqual(@as(i64, 1), skipped_shards);
    const skipped_tensors = switch (qc.get("skipped_tensors") orelse return error.MissingConfigField) {
        .integer => |i| i,
        else => return error.MissingConfigField,
    };
    try std.testing.expectEqual(@as(i64, 2), skipped_tensors);
    const skipped_bytes = switch (qc.get("skipped_bytes") orelse return error.MissingConfigField) {
        .integer => |i| i,
        else => return error.MissingConfigField,
    };
    try std.testing.expect(skipped_bytes >= @as(i64, @intCast(engram_bytes.len + engram_scale.len)));
    const source_bytes_read = switch (qc.get("source_bytes_read") orelse return error.MissingConfigField) {
        .integer => |i| i,
        else => return error.MissingConfigField,
    };
    try std.testing.expect(source_bytes_read > 0);
    try std.testing.expect(source_bytes_read < @as(i64, @intCast(engram_bytes.len)));
    const output_bytes_written = switch (qc.get("output_bytes_written") orelse return error.MissingConfigField) {
        .integer => |i| i,
        else => return error.MissingConfigField,
    };
    try std.testing.expect(output_bytes_written > 0);

    var out_sf = try port_pipeline.SafetensorsFile.open(allocator, io, out_st);
    defer out_sf.deinit();
    var entry_it = out_sf.entries.keyIterator();
    while (entry_it.next()) |name| {
        try std.testing.expect(std.mem.indexOf(u8, name.*, "engram") == null);
    }
    try std.testing.expect(out_sf.entries.contains("model.layers.0.self_attn.q_proj.hi2v6_codes"));
    try std.testing.expect(out_sf.entries.contains("model.layers.0.ffn.experts.0.w1.hi2v6_codes"));
    try std.testing.expect(out_sf.entries.contains("model.norm.weight"));

    var report_buf: [512]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&report_buf);
    const stats = try dequant.dequantModel(allocator, out_st, dequant_dir, &disc.writer);
    try std.testing.expectEqual(@as(usize, 2), stats.quantized_tensors);
    try std.testing.expectEqual(@as(usize, 1), stats.unquantized_tensors);
    const reloaded_path = try std.fs.path.join(a, &.{ dequant_dir, "model.safetensors" });
    var reloaded = try sfp.SafetensorsFile.open(allocator, io, reloaded_path);
    defer reloaded.deinit();
    for (reloaded.tensors) |*meta| {
        const bytes = reloaded.data(meta);
        const n = meta.numel();
        switch (meta.dtype) {
            .f16 => {
                for (0..n) |i| {
                    const v: f16 = @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little));
                    try std.testing.expect(std.math.isFinite(@as(f32, @floatCast(v))));
                }
            },
            .f32 => {
                for (0..n) |i| {
                    const v: f32 = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
                    try std.testing.expect(std.math.isFinite(v));
                }
            },
            else => {},
        }
    }
}

test "parseGpuCsv and parseBenchCli accept valid GPU lists and reject duplicates" {
    const allocator = std.testing.allocator;
    const gpus = try parseGpuCsv(allocator, "0, 1,2,7");
    defer allocator.free(gpus);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 7 }, gpus);

    try std.testing.expectError(error.InvalidGpuList, parseGpuCsv(allocator, ""));
    try std.testing.expectError(error.InvalidGpuList, parseGpuCsv(allocator, "0,,1"));
    try std.testing.expectError(error.DuplicateGpuIndex, parseGpuCsv(allocator, "0,1,0"));
    try std.testing.expectError(error.TooManyGpus, parseGpuCsv(allocator, "0,1,2,3,4,5,6,7,8"));

    const bcli = try parseBenchCli(&.{ "4096", "--kfd-hsaco", "zig-out/hsaco", "--gpus=0,1", "--cid", "38", "--iters", "3", "--verify" });
    try std.testing.expectEqual(@as(usize, 4096), bcli.n_tiles);
    try std.testing.expectEqualStrings("zig-out/hsaco", bcli.kfd_hsaco.?);
    try std.testing.expectEqualStrings("0,1", bcli.gpus.?);
    try std.testing.expectEqual(@as(u8, 38), bcli.cid);
    try std.testing.expectEqual(@as(usize, 3), bcli.iters);
    try std.testing.expect(bcli.verify);

    var qcli = try parseQuantCli(allocator, &.{ "in.st", "cfg.json", "out.st", "out.json", "--gpus", "0,1,2,3" });
    defer qcli.deinit(allocator);
    try std.testing.expectEqualStrings("0,1,2,3", qcli.gpus.?);
}

fn findKfdTestHsacoDir(allocator: std.mem.Allocator, io: std.Io) ?[]u8 {
    if (std.c.getenv("HI2_KFD_HSACO")) |raw| {
        const s = std.mem.span(raw);
        if (s.len != 0) return allocator.dupe(u8, s) catch null;
    }
    const candidates = [_][]const u8{
        "zig-out/hsaco",
        "../../zig-out/hsaco",
    };
    for (candidates) |cand| {
        const probe = std.fmt.allocPrint(allocator, "{s}/viterbi_u24_generic.hsaco", .{cand}) catch continue;
        defer allocator.free(probe);
        if (std.Io.Dir.cwd().openFile(io, probe, .{})) |f| {
            f.close(io);
            return allocator.dupe(u8, cand) catch null;
        } else |_| {}
    }
    return null;
}

fn runInIsolatedProcess(comptime func: anytype, ctx: anytype) !void {
    const pid = std.c.fork();
    if (pid < 0) return error.ForkFailed;
    if (pid == 0) {
        func(ctx) catch |err| {
            std.debug.print("kfd child test failed: {s}\n", .{@errorName(err)});
            std.c._exit(1);
        };
        std.c._exit(0);
    }
    var status: c_int = 0;
    const waited = std.c.waitpid(pid, &status, 0);
    if (waited != pid) return error.WaitPidFailed;
    try std.testing.expectEqual(@as(c_int, 0), status);
}

const KfdChildHsacoArgs = struct {
    hsaco_dir: []const u8,
    gpus_csv: ?[]const u8,
};

fn kfdViterbiPoolChild(args: KfdChildHsacoArgs) !void {
    const allocator = std.heap.c_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    const gpus = try resolveKfdGpus(allocator, args.gpus_csv);
    defer allocator.free(gpus);

    var pool = try KfdMultiRuntime.init(allocator, io, args.hsaco_dir, gpus);
    defer pool.deinit();

    // Verify all discovered KFD nodes match gfx1030 (V620) and never gfx1100.
    for (0..pool.group.gpu_count) |i| {
        const info = pool.group.topo.gpus[i];
        try std.testing.expectEqual(@as(u32, 100300), info.gfx_target);
    }

    var prng = std.Random.DefaultPrng.init(0x7e11_c0de);
    const rand = prng.random();
    const n_tiles: usize = 16;
    var targets: [n_tiles * 256]f32 = undefined;
    for (&targets) |*x| x.* = rand.floatNorm(f32) * 5.196;

    var qv: [n_tiles * 256]i8 = undefined;
    var words: [n_tiles * 64]u32 = undefined;
    for (kir_plan.viterbi_codecs.descriptors) |desc| {
        const nw: usize = desc.n_words;
        try pool.encodeBatchParallel(desc.cid, &targets, &qv, words[0 .. n_tiles * nw]);
        for (0..n_tiles) |t| {
            var cpu_q: [256]i8 = undefined;
            var cpu_words: [64]u32 = undefined;
            try q.encodeTile(allocator, desc.cid, targets[t * 256 ..][0..256], &cpu_q, cpu_words[0..nw]);
            try std.testing.expectEqualSlices(i8, &cpu_q, qv[t * 256 ..][0..256]);
            try std.testing.expectEqualSlices(u32, cpu_words[0..nw], words[t * nw ..][0..nw]);
        }
    }
}

fn kfdQuantBatchSetChild(args: KfdChildHsacoArgs) !void {
    const allocator = std.heap.c_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var batches = QuantBatchSet{};
    defer batches.deinit(allocator);
    try batches.init(allocator, io, 2, 5, args.hsaco_dir, args.gpus_csv);
    try std.testing.expect(batches.low != null);
    try std.testing.expect(batches.high != null);
    try std.testing.expect(batches.any != null);
    const cctx = batches.codecContext(2, 5);
    try std.testing.expect(cctx.batchFor(23) != null);
    try std.testing.expect(cctx.batchFor(38) != null);

    var prng = std.Random.DefaultPrng.init(0x7e11_beef);
    const rand = prng.random();
    const rows: usize = 32;
    const cols: usize = 256;
    const mat = try allocator.alloc(f32, rows * cols);
    defer allocator.free(mat);
    for (mat) |*x| x.* = rand.floatNorm(f32) * 0.05;
    for ([_]u8{ 2, 5, 23, 38 }) |cid| {
        var cpu_enc = try q.encodeMatrixBlkWith(allocator, cid, rows, cols, mat, 0, null);
        defer cpu_enc.deinit(allocator);
        // Disable GPU preprocess here so row_scale matches CPU bit-for-bit
        // while any_batch / encodeMatrixBlkForCodec exercise KFD Viterbi.
        var batch = cctx.batchFor(cid).?;
        batch.preprocess_fn = null;
        var gpu_enc = try encodeMatrixBlkForCodec(allocator, cid, rows, cols, mat, 0, batch);
        defer gpu_enc.deinit(allocator);
        try std.testing.expectEqualSlices(u32, cpu_enc.codes, gpu_enc.codes);
        try std.testing.expectEqualSlices(u8, cpu_enc.tile_code_id, gpu_enc.tile_code_id);
        try std.testing.expectEqualSlices(f32, cpu_enc.row_scale, gpu_enc.row_scale);
    }
}

test "kfd Viterbi words and preprocess match CPU reference across all KIR codecs" {
    if (comptime !build_options.kfd_available) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const hsaco_dir = findKfdTestHsacoDir(allocator, io) orelse return error.SkipZigTest;
    defer allocator.free(hsaco_dir);
    const gpus_csv: ?[]const u8 = if (std.c.getenv("HI2_KFD_GPUS")) |raw| blk: {
        const s = std.mem.span(raw);
        break :blk if (s.len != 0) s else null;
    } else null;

    // Each live KFD run gets its own child PID because Linux AMDKFD ties
    // IOC_ACQUIRE_VM to the process mm_struct until exit.
    try runInIsolatedProcess(kfdViterbiPoolChild, KfdChildHsacoArgs{ .hsaco_dir = hsaco_dir, .gpus_csv = gpus_csv });
    try runInIsolatedProcess(kfdQuantBatchSetChild, KfdChildHsacoArgs{ .hsaco_dir = hsaco_dir, .gpus_csv = gpus_csv });
}

const KfdQuantizeModelArgs = struct {
    src_st: []const u8,
    src_cfg: []const u8,
    gpu_st: []const u8,
    gpu_cfg: []const u8,
    opts: QuantOptions,
};

fn kfdQuantizeModelChild(args: KfdQuantizeModelArgs) !void {
    const allocator = std.heap.c_allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    try quantizeModelV62(allocator, io, args.src_st, args.src_cfg, args.gpu_st, args.gpu_cfg, &args.opts);
}

test "kfd multi-gpu quantizeModelV62 matches CPU with plain8 roles and bpw-map" {
    if (comptime !build_options.kfd_available) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const hsaco_dir = findKfdTestHsacoDir(allocator, io) orelse return error.SkipZigTest;
    defer allocator.free(hsaco_dir);
    const gpus_csv: ?[]const u8 = if (std.c.getenv("HI2_KFD_GPUS")) |raw| blk: {
        const s = std.mem.span(raw);
        break :blk if (s.len != 0) s else null;
    } else null;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", allocator);
    defer allocator.free(root);

    const src_st = try std.fmt.allocPrint(allocator, "{s}/src.safetensors", .{root});
    defer allocator.free(src_st);
    const src_cfg = try std.fmt.allocPrint(allocator, "{s}/config.json", .{root});
    defer allocator.free(src_cfg);
    const bpw_map_path = try std.fmt.allocPrint(allocator, "{s}/bpw.map", .{root});
    defer allocator.free(bpw_map_path);
    const cpu_st = try std.fmt.allocPrint(allocator, "{s}/cpu.safetensors", .{root});
    defer allocator.free(cpu_st);
    const cpu_cfg = try std.fmt.allocPrint(allocator, "{s}/cpu.json", .{root});
    defer allocator.free(cpu_cfg);
    const gpu_st = try std.fmt.allocPrint(allocator, "{s}/gpu.safetensors", .{root});
    defer allocator.free(gpu_st);
    const gpu_cfg = try std.fmt.allocPrint(allocator, "{s}/gpu.json", .{root});
    defer allocator.free(gpu_cfg);

    var prng = std.Random.DefaultPrng.init(0x5150_a11);
    const rand = prng.random();
    const rows: usize = 32;
    const cols: usize = 256;
    const w_q = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w_q);
    const w_e0 = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w_e0);
    const w_e1 = try allocator.alloc(f32, rows * cols);
    defer allocator.free(w_e1);
    for (w_q) |*x| x.* = rand.floatNorm(f32) * 0.05;
    for (w_e0) |*x| x.* = rand.floatNorm(f32) * 0.05;
    for (w_e1) |*x| x.* = rand.floatNorm(f32) * 0.05;
    var norm_w: [cols]f32 = undefined;
    for (&norm_w) |*x| x.* = 1.0;

    const w_shape = [_]usize{ rows, cols };
    const n_shape = [_]usize{cols};
    try sw.write(allocator, io, src_st, &.{
        .{ .name = "model.layers.0.self_attn.q_proj.weight", .dtype = "F32", .shape = &w_shape, .data = std.mem.sliceAsBytes(w_q) },
        .{ .name = "model.layers.0.ffn.experts.0.w1.weight", .dtype = "F32", .shape = &w_shape, .data = std.mem.sliceAsBytes(w_e0) },
        .{ .name = "model.layers.0.ffn.experts.1.w1.weight", .dtype = "F32", .shape = &w_shape, .data = std.mem.sliceAsBytes(w_e1) },
        .{ .name = "model.norm.weight", .dtype = "F32", .shape = &n_shape, .data = std.mem.sliceAsBytes(&norm_w) },
    });
    try writeFileBytes(io, src_cfg, "{\"model_type\":\"qwen3\"}");
    try writeFileBytes(
        io,
        bpw_map_path,
        "model.layers.0.ffn.experts.0.w1.weight=3.5\nmodel.layers.0.ffn.experts.1.w1.weight=4.5\n",
    );

    const plan = try selectModelCodecPlan(2.5);
    const cpu_opts = QuantOptions{
        .allow_nonproduction = true,
        .qad = false,
        .blk_k_auto = false,
        .blk_k = 0,
        .target_bpw = 2.5,
        .target_bpw_text = "2.5",
        .bpw_map = bpw_map_path,
        .codec_id = plan.low_id,
        .codec_plan = plan,
        .eight_bit_roles = true,
    };
    try quantizeModelV62(allocator, io, src_st, src_cfg, cpu_st, cpu_cfg, &cpu_opts);

    var gpu_opts = cpu_opts;
    gpu_opts.kfd_hsaco = hsaco_dir;
    gpu_opts.gpus = gpus_csv;
    try runInIsolatedProcess(kfdQuantizeModelChild, KfdQuantizeModelArgs{
        .src_st = src_st,
        .src_cfg = src_cfg,
        .gpu_st = gpu_st,
        .gpu_cfg = gpu_cfg,
        .opts = gpu_opts,
    });

    var cpu_sf = try sfp.SafetensorsFile.open(allocator, io, cpu_st);
    defer cpu_sf.deinit();
    var gpu_sf = try sfp.SafetensorsFile.open(allocator, io, gpu_st);
    defer gpu_sf.deinit();
    try std.testing.expectEqual(cpu_sf.tensors.len, gpu_sf.tensors.len);
    for (cpu_sf.tensors, gpu_sf.tensors) |*ct, *gt| {
        try std.testing.expectEqualStrings(ct.name, gt.name);
        try std.testing.expectEqual(ct.dtype, gt.dtype);
        try std.testing.expectEqualSlices(usize, ct.shapeSlice(), gt.shapeSlice());
        if (std.mem.endsWith(u8, ct.name, ".hi2v6_row_scale")) {
            const cb = cpu_sf.data(ct);
            const gb = gpu_sf.data(gt);
            try std.testing.expectEqual(cb.len, gb.len);
            var off: usize = 0;
            while (off + 4 <= cb.len) : (off += 4) {
                const cv: f32 = @bitCast(std.mem.readInt(u32, cb[off..][0..4], .little));
                const gv: f32 = @bitCast(std.mem.readInt(u32, gb[off..][0..4], .little));
                try std.testing.expectApproxEqAbs(cv, gv, 1e-5);
            }
        } else if (!std.mem.endsWith(u8, ct.name, ".hi2v6_codes")) {
            try std.testing.expectEqualSlices(u8, cpu_sf.data(ct), gpu_sf.data(gt));
        }
    }

    var cpu_rep = try verify.verifyModel(allocator, io, src_st, cpu_st);
    defer cpu_rep.deinit(allocator);
    var gpu_rep = try verify.verifyModel(allocator, io, src_st, gpu_st);
    defer gpu_rep.deinit(allocator);
    try std.testing.expectEqual(cpu_rep.tensors.len, gpu_rep.tensors.len);
    for (cpu_rep.tensors, gpu_rep.tensors) |cr, gr| {
        try std.testing.expectEqualStrings(cr.name, gr.name);
        try std.testing.expectApproxEqAbs(cr.sqnr_db, gr.sqnr_db, 0.25);
    }
}

test "mistral5 skip, 8-bit role, qscale drop, mtp split, and params synthesis" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    try std.testing.expect(isEightBitRole("layers.0.attention.wq.weight"));
    try std.testing.expect(isEightBitRole("layers.0.attention.wo_gate.weight"));
    try std.testing.expect(isEightBitRole("layers.1.ffn.ffn.w1.weight"));
    try std.testing.expect(isEightBitRole("layers.5.shared_experts.w2.weight"));
    try std.testing.expect(isEightBitRole("layers.5.routed_expert_down_proj.weight"));
    try std.testing.expect(isEightBitRole("layers.5.routed_expert_up_proj.weight"));
    try std.testing.expect(isEightBitRole("layers.5.attention.indexer.wk.weight"));
    try std.testing.expect(!isEightBitRole("layers.5.experts.0.w1.weight"));

    for ([_][]const u8{
        "tok_embeddings.weight",
        "output.weight",
        "wide_residual_readout.read_logit",
        "layers.0.attention.q_conv1d.weight",
        "layers.0.attention.w_beta.weight",
        "layers.0.attention.decay.A_log",
        "layers.0.attention_connection.writer.write_logit",
        "layers.5.gate.weight",
        "layers.5.router_biases",
        "layers.5.attention.indexer.weights_proj.weight",
        "layers.1.ffn.ffn.w1.qscale_weight",
        "mtp_layers.0.experts.0.w1.weight",
        "vision_encoder.transformer.layers.0.attention.wq.weight",
    }) |nm| {
        try std.testing.expect(cliMXSkipName(nm));
    }
    try std.testing.expect(!cliMXSkipName("layers.1.ffn.ffn.w1.weight"));
    try std.testing.expect(!cliMXSkipName("layers.5.experts.0.w1.weight"));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..dir_len];
    const src_dir = try std.fs.path.join(allocator, &.{ dir_path, "src" });
    defer allocator.free(src_dir);
    const out_dir = try std.fs.path.join(allocator, &.{ dir_path, "out" });
    defer allocator.free(out_dir);
    try std.Io.Dir.cwd().createDirPath(io, src_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    const src_st = try std.fs.path.join(allocator, &.{ src_dir, "consolidated.safetensors" });
    defer allocator.free(src_st);
    const src_cfg = try std.fs.path.join(allocator, &.{ src_dir, "params.json" });
    defer allocator.free(src_cfg);
    const out_st = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
    defer allocator.free(out_st);
    const out_cfg = try std.fs.path.join(allocator, &.{ out_dir, "config.json" });
    defer allocator.free(out_cfg);

    const params_json =
        \\{"dim":128,"n_layers":2,"head_dim":128,"hidden_dim":256,"n_heads":4,"n_kv_heads":1,"vocab_size":32,"hybrid_layer_pattern":"*E","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":64,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3},"dsa":{"topk":16,"n_heads":2,"head_dim":64},"moe":{"num_experts":2,"num_experts_per_tok":1,"routed_scale":3.16,"expert_hidden_dim":128,"expert_latent_dim":128,"num_shared_experts":1},"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "src/params.json", .data = params_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/tekken.json", .data = "{}" });

    const w_data = try allocator.alloc(u16, 16 * 128);
    defer allocator.free(w_data);
    for (w_data, 0..) |*v, idx| {
        const val: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((idx % 17))) - 8)) * 0.05;
        v.* = @truncate(@as(u32, @bitCast(val)) >> 16);
    }
    const qs_data: [64]f32 = @splat(0.001);
    const gate_data = try allocator.alloc(u16, 2 * 128);
    defer allocator.free(gate_data);
    @memset(gate_data, 0);
    const mtp_w: [16]u16 = @splat(0x3f80);

    const w_shape = [_]usize{ 16, 128 };
    const qs_shape = [_]usize{ 16, 4 };
    const g_shape = [_]usize{ 2, 128 };
    const m_shape = [_]usize{ 4, 4 };
    try sw.write(allocator, io, src_st, &.{
        .{ .name = "layers.0.ffn.ffn.w1.weight", .dtype = "BF16", .shape = &w_shape, .data = std.mem.sliceAsBytes(w_data) },
        .{ .name = "layers.0.ffn.ffn.w1.qscale_weight", .dtype = "F32", .shape = &qs_shape, .data = std.mem.sliceAsBytes(&qs_data) },
        .{ .name = "layers.0.gate.weight", .dtype = "BF16", .shape = &g_shape, .data = std.mem.sliceAsBytes(gate_data) },
        .{ .name = "mtp_linear.weight", .dtype = "BF16", .shape = &m_shape, .data = std.mem.sliceAsBytes(&mtp_w) },
    });

    const spec = try profiles.codecById(18);
    const opts = QuantOptions{
        .allow_nonproduction = true,
        .qad = false,
        .blk_k = 0,
        .blk_k_auto = false,
        .eight_bit_roles = true,
        .target_bpw = 3.75,
        .codec_id = spec.code_id,
        .codec_plan = .{
            .low_id = spec.code_id,
            .high_id = spec.code_id,
            .low_code = spec.name,
            .high_code = spec.name,
            .high_frac = 0.0,
        },
    };
    try quantizeModelV62(allocator, io, src_st, src_cfg, out_st, out_cfg, &opts);

    var out_sf = try sfp.SafetensorsFile.open(allocator, io, out_st);
    defer out_sf.deinit();
    try std.testing.expect(out_sf.get("layers.0.ffn.ffn.w1.hi2v6_codes") != null);
    try std.testing.expect(out_sf.get("layers.0.gate.weight") != null);
    try std.testing.expect(out_sf.get("layers.0.ffn.ffn.w1.qscale_weight") == null);
    try std.testing.expect(out_sf.get("mtp_linear.weight") == null);

    const mtp_path = try std.fs.path.join(allocator, &.{ out_dir, "mtp.safetensors" });
    defer allocator.free(mtp_path);
    var mtp_sf = try sfp.SafetensorsFile.open(allocator, io, mtp_path);
    defer mtp_sf.deinit();
    try std.testing.expect(mtp_sf.get("mtp_linear.weight") != null);

    const cfg_written = try std.Io.Dir.cwd().readFileAlloc(io, out_cfg, allocator, .limited(1 << 20));
    defer allocator.free(cfg_written);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"model_type\": \"mistral5_nano\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"qad\": false") != null);

    // Missing required tekken.json without tokenizer.json must fail copyMistralSupportFiles.
    const bad_out = try std.fs.path.join(allocator, &.{ dir_path, "out_missing_tok", "config.json" });
    defer allocator.free(bad_out);
    try tmp.dir.deleteFile(io, "src/tekken.json");
    try std.testing.expectError(error.FileNotFound, copyMistralSupportFiles(allocator, io, src_cfg, bad_out));
}

test "parseQuantCli handles mistral5-c4 preset and embed/vocab/mtp flags cleanly" {
    const allocator = std.testing.allocator;
    var cli_c4 = try parseQuantCli(allocator, &.{
        "src", "cfg.json", "out", "out.json", "--mistral5-c4", "--vocab-freq=/tmp/freq.bin",
    });
    defer cli_c4.deinit(allocator);
    const opts_c4 = try resolveQuantOptions(&cli_c4, 4);
    try std.testing.expectEqual(@as(?port.mistral5_config.PlanProfile, .option_c4), opts_c4.mistral5_profile);
    try std.testing.expectApproxEqAbs(@as(f64, 2.625), opts_c4.target_bpw, 1e-9);
    try std.testing.expectEqual(@as(u32, 0), opts_c4.blk_k);
    try std.testing.expect(opts_c4.embed_row_i8);
    try std.testing.expect(opts_c4.vocab_head);
    try std.testing.expectEqualStrings("/tmp/freq.bin", opts_c4.vocab_freq_path.?);
    try std.testing.expect(opts_c4.quant_mtp);

    // Explicit disable overrides preset defaults.
    var cli_override = try parseQuantCli(allocator, &.{
        "src", "cfg.json", "out", "out.json", "--preset=mistral5-c4", "--quant-mtp=false", "--embed-row-i8=0",
    });
    defer cli_override.deinit(allocator);
    const opts_ov = try resolveQuantOptions(&cli_override, 4);
    try std.testing.expect(!opts_ov.embed_row_i8);
    try std.testing.expect(opts_ov.vocab_head);
    try std.testing.expect(!opts_ov.quant_mtp);

    // Baseline defaults remain disabled when preset is omitted.
    var cli_base = try parseQuantCli(allocator, &.{ "src", "cfg.json", "out", "out.json" });
    defer cli_base.deinit(allocator);
    const opts_base = try resolveQuantOptions(&cli_base, 4);
    try std.testing.expectEqual(@as(?port.mistral5_config.PlanProfile, null), opts_base.mistral5_profile);
    try std.testing.expect(!opts_base.embed_row_i8);
    try std.testing.expect(!opts_base.vocab_head);
    try std.testing.expect(!opts_base.quant_mtp);
}

test "mistral5 Option C4 end-to-end PTQ emits mixed cid=5/2/9/23, embed_row_i8, HIX2VHB1 output, cid=2 mtp, and dynamic requires" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(io, &path_buf);
    const dir_path = path_buf[0..dir_len];
    const src_dir = try std.fs.path.join(allocator, &.{ dir_path, "src" });
    defer allocator.free(src_dir);
    const out_dir = try std.fs.path.join(allocator, &.{ dir_path, "out" });
    defer allocator.free(out_dir);
    try std.Io.Dir.cwd().createDirPath(io, src_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    const src_st = try std.fs.path.join(allocator, &.{ src_dir, "consolidated.safetensors" });
    defer allocator.free(src_st);
    const src_cfg = try std.fs.path.join(allocator, &.{ src_dir, "params.json" });
    defer allocator.free(src_cfg);
    const out_st = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
    defer allocator.free(out_st);
    const out_cfg = try std.fs.path.join(allocator, &.{ out_dir, "config.json" });
    defer allocator.free(out_cfg);

    // Build pattern matching block indices 5 (*E high sens) and 6 (ME trunk).
    // M(0) -(1) M(2) -(3) M(4) *E(5..6) ME(7..8) -> 7 blocks, blocks 5 and 6 are MoE!
    const params_json =
        \\{"dim":128,"n_layers":9,"head_dim":128,"hidden_dim":256,"n_heads":4,"n_kv_heads":1,"vocab_size":320,"hybrid_layer_pattern":"M-M-M*EME","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":64,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3},"dsa":{"topk":16,"n_heads":2,"head_dim":64},"moe":{"num_experts":2,"num_experts_per_tok":1,"routed_scale":3.16,"expert_hidden_dim":128,"expert_latent_dim":128,"num_shared_experts":1},"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "src/params.json", .data = params_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/tekken.json", .data = "{}" });

    // Synthetic deterministic F32 tensors.
    const vocab: usize = 320;
    const cols: usize = 128;
    const w_emb = try allocator.alloc(f32, vocab * cols);
    defer allocator.free(w_emb);
    const w_out = try allocator.alloc(f32, vocab * cols);
    defer allocator.free(w_out);
    for (0..vocab * cols) |i| {
        const r = i / cols;
        const c = i % cols;
        const s1: f32 = @sin(@as(f32, @floatFromInt((r * 7 + c * 13) % 97)) * 0.1) * 0.4;
        const s2: f32 = @cos(@as(f32, @floatFromInt((r * 11 + c * 5) % 89)) * 0.1) * 0.4;
        w_emb[i] = s1;
        w_out[i] = s2;
    }

    const w_mat = try allocator.alloc(f32, 16 * cols);
    defer allocator.free(w_mat);
    for (w_mat, 0..) |*v, idx| {
        v.* = @sin(@as(f32, @floatFromInt(idx % 61)) * 0.13) * 0.5;
    }
    // MXFP4 U8 packed expert (`[16, 64]`) + F8_E8M0 scale (`[16, 4]`) for layers.5 (blk 5 -> cid=5) and layers.7 (blk 6 -> cid=2).
    const mxfp4_w: [16 * 64]u8 = @splat(0x22);
    const mxfp4_sc: [16 * 4]u8 = @splat(127); // 2^(127-127) = 1.0
    const mtp_lin: [16]u16 = @splat(0x3c00); // F16 1.0

    const emb_shape = [_]usize{ vocab, cols };
    const mat_shape = [_]usize{ 16, cols };
    const mx_w_shape = [_]usize{ 16, 64 };
    const mx_sc_shape = [_]usize{ 16, 4 };
    const mtp_l_shape = [_]usize{ 4, 4 };
    try sw.write(allocator, io, src_st, &.{
        .{ .name = "tok_embeddings.weight", .dtype = "F32", .shape = &emb_shape, .data = std.mem.sliceAsBytes(w_emb) },
        .{ .name = "output.weight", .dtype = "F32", .shape = &emb_shape, .data = std.mem.sliceAsBytes(w_out) },
        .{ .name = "layers.0.attention.wq.weight", .dtype = "F32", .shape = &mat_shape, .data = std.mem.sliceAsBytes(w_mat) },
        .{ .name = "layers.1.ffn.ffn.w1.weight", .dtype = "F32", .shape = &mat_shape, .data = std.mem.sliceAsBytes(w_mat) },
        .{ .name = "layers.7.shared_experts.w1.weight", .dtype = "F32", .shape = &mat_shape, .data = std.mem.sliceAsBytes(w_mat) },
        .{ .name = "layers.7.routed_expert_down_proj.weight", .dtype = "F32", .shape = &mat_shape, .data = std.mem.sliceAsBytes(w_mat) },
        .{ .name = "layers.5.experts.0.w1.weight", .dtype = "U8", .shape = &mx_w_shape, .data = &mxfp4_w },
        .{ .name = "layers.5.experts.0.w1.weight_scale", .dtype = "F8_E8M0", .shape = &mx_sc_shape, .data = &mxfp4_sc },
        .{ .name = "layers.7.experts.0.w1.weight", .dtype = "U8", .shape = &mx_w_shape, .data = &mxfp4_w },
        .{ .name = "layers.7.experts.0.w1.weight_scale", .dtype = "F8_E8M0", .shape = &mx_sc_shape, .data = &mxfp4_sc },
        .{ .name = "mtp_layers.0.experts.0.w1.weight", .dtype = "U8", .shape = &mx_w_shape, .data = &mxfp4_w },
        .{ .name = "mtp_layers.0.experts.0.w1.weight_scale", .dtype = "F8_E8M0", .shape = &mx_sc_shape, .data = &mxfp4_sc },
        .{ .name = "mtp_linear.weight", .dtype = "F16", .shape = &mtp_l_shape, .data = std.mem.sliceAsBytes(&mtp_lin) },
    });

    var cli = try parseQuantCli(allocator, &.{ src_st, src_cfg, out_st, out_cfg, "--mistral5-c4", "--qad=false" });
    defer cli.deinit(allocator);
    var opts = try resolveQuantOptions(&cli, 4);
    opts.allow_nonproduction = true;
    try quantizeModelV62(allocator, io, src_st, src_cfg, out_st, out_cfg, &opts);

    var out_sf = try sfp.SafetensorsFile.open(allocator, io, out_st);
    defer out_sf.deinit();

    // Verify per-role & per-layer codec assignments (`tile_code_id`).
    try std.testing.expectEqual(@as(u8, 23), out_sf.data(out_sf.get("layers.0.attention.wq.hi2v6_tile_code_id").?)[0]);
    try std.testing.expectEqual(@as(u8, 23), out_sf.data(out_sf.get("layers.7.routed_expert_down_proj.hi2v6_tile_code_id").?)[0]);
    try std.testing.expectEqual(@as(u8, 9), out_sf.data(out_sf.get("layers.1.ffn.ffn.w1.hi2v6_tile_code_id").?)[0]);
    try std.testing.expectEqual(@as(u8, 9), out_sf.data(out_sf.get("layers.7.shared_experts.w1.hi2v6_tile_code_id").?)[0]);
    try std.testing.expectEqual(@as(u8, 5), out_sf.data(out_sf.get("layers.5.experts.0.w1.hi2v6_tile_code_id").?)[0]);
    try std.testing.expectEqual(@as(u8, 2), out_sf.data(out_sf.get("layers.7.experts.0.w1.hi2v6_tile_code_id").?)[0]);

    // Verify tok_embeddings.hi2v5_row_i8 / row_scale replaced raw weight.
    try std.testing.expect(out_sf.get("tok_embeddings.weight") == null);
    try std.testing.expect(out_sf.get("tok_embeddings.hi2v5_row_i8") != null);
    try std.testing.expect(out_sf.get("tok_embeddings.hi2v5_row_scale") != null);

    // Verify output.vocab_v6blob (HIX2VHB1 single-blob representation) & logit accuracy.
    try std.testing.expect(out_sf.get("output.weight") == null);
    try std.testing.expect(out_sf.get("output.hi2v6_codes") == null);
    try std.testing.expect(out_sf.get("output.hi2v6_tile_code_id") == null);
    try std.testing.expect(out_sf.get("output.hi2v6_row_scale") == null);
    try std.testing.expect(out_sf.get("output.hi2v6_row_ids") == null);

    const emitted_vhb_m = out_sf.get("output.vocab_v6blob").?;
    const emitted_vhb = out_sf.data(emitted_vhb_m);
    const emitted_vhb_aligned = try allocator.alignedAlloc(u8, .@"64", emitted_vhb.len);
    defer allocator.free(emitted_vhb_aligned);
    @memcpy(emitted_vhb_aligned, emitted_vhb);
    const parsed_vhb = try vocab_head.parseVocabHeadHeader(emitted_vhb_aligned);
    try std.testing.expectEqual(@as(u32, vocab), parsed_vhb.header.vocab_total);
    try std.testing.expectEqual(@as(u32, cols), parsed_vhb.header.k_cols);
    try std.testing.expectEqual(@as(u32, 4), parsed_vhb.header.n_classes);
    try std.testing.expectEqual(@as(u8, 23), parsed_vhb.classes[0].code_id);
    try std.testing.expectEqual(@as(u8, 22), parsed_vhb.classes[1].code_id);
    try std.testing.expectEqual(@as(u8, 9), parsed_vhb.classes[2].code_id);
    try std.testing.expectEqual(@as(u8, 6), parsed_vhb.classes[3].code_id);

    // Verify HIX2VHB1 forward logits parity against dense output.weight.
    var x_in: [cols]f32 = undefined;
    for (&x_in, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i + 1)) * 0.23) * 0.5;
    const logits_vhb = try allocator.alloc(f64, vocab);
    defer allocator.free(logits_vhb);
    try vocab_head.evalVocabHeadA16F64(allocator, emitted_vhb_aligned, &x_in, 1, logits_vhb);
    var ref_sq: f64 = 0.0;
    var err_sq: f64 = 0.0;
    for (0..vocab) |r| {
        var acc: f64 = 0.0;
        for (0..cols) |c| acc += @as(f64, w_out[r * cols + c]) * @as(f64, x_in[c]);
        const d = logits_vhb[r] - acc;
        ref_sq += acc * acc;
        err_sq += d * d;
    }
    try std.testing.expect(ref_sq > 0.0);

    var w_ref_sq: f64 = 0.0;
    var w_err_sq: f64 = 0.0;
    var dot_deq_err: f64 = 0.0;
    var seen_rows: [vocab]bool = @splat(false);
    const n_kt = cols / 16;
    for (parsed_vhb.classes, 0..) |ch, ci| {
        const r_c: usize = ch.n_rows_padded;
        const n_tiles_c = (r_c / 16) * n_kt;
        const cid_c: u8 = @intCast(ch.code_id);
        const sp_c = try v6.codeSpec(cid_c);
        const tile_code_id_c = try allocator.alloc(u8, n_tiles_c);
        defer allocator.free(tile_code_id_c);
        @memset(tile_code_id_c, cid_c);
        const tile_off_c = try allocator.alloc(u32, n_tiles_c + 1);
        defer allocator.free(tile_off_c);
        tile_off_c[0] = 0;
        for (0..n_tiles_c) |tid| tile_off_c[tid + 1] = tile_off_c[tid] + sp_c.n_words;

        const deq_f64 = try v6.dequantizeLinearV6F64(
            allocator,
            parsed_vhb.classCodes(ci),
            tile_off_c,
            tile_code_id_c,
            parsed_vhb.classScales(ci),
            @intCast(r_c),
            @intCast(cols),
            .{
                .rot_in = parsed_vhb.header.rot_in,
                .rot_out = parsed_vhb.header.rot_out,
                .col_seed = parsed_vhb.header.col_seed,
                .row_seed = parsed_vhb.header.row_seed,
            },
        );
        defer allocator.free(deq_f64);
        for (0..r_c) |r| {
            const gid = parsed_vhb.row_ids[ch.stage_off + r];
            if (gid == vocab_head.ROW_SENTINEL) continue;
            try std.testing.expect(gid < vocab and !seen_rows[gid]);
            seen_rows[gid] = true;
            var acc_ref: f64 = 0.0;
            var acc_deq: f64 = 0.0;
            for (0..cols) |c| {
                const rw: f64 = w_out[@as(usize, gid) * cols + c];
                const dw: f64 = deq_f64[r * cols + c];
                w_ref_sq += rw * rw;
                w_err_sq += (dw - rw) * (dw - rw);
                acc_ref += rw * @as(f64, x_in[c]);
                acc_deq += dw * @as(f64, x_in[c]);
            }
            dot_deq_err += (acc_deq - acc_ref) * (acc_deq - acc_ref);
        }
    }
    for (seen_rows) |ok| try std.testing.expect(ok);
    try std.testing.expect(w_ref_sq > 0.0 and w_err_sq / w_ref_sq < 0.025);
    try std.testing.expect(err_sq / ref_sq < 0.05);
    try std.testing.expect(@abs((err_sq / ref_sq) - (dot_deq_err / ref_sq)) < 0.001);

    // Verify tok_embeddings.hi2v5_row_i8 / row_scale parity against dense tok_embeddings.weight.
    const emb_i8_bytes = out_sf.data(out_sf.get("tok_embeddings.hi2v5_row_i8").?);
    const emb_sc_bytes = out_sf.data(out_sf.get("tok_embeddings.hi2v5_row_scale").?);
    var emb_ref_sq: f64 = 0.0;
    var emb_err_sq: f64 = 0.0;
    for (0..vocab) |r| {
        const sc_bits = std.mem.readInt(u16, emb_sc_bytes[r * 2 ..][0..2], .little);
        const sc: f64 = @floatCast(@as(f16, @bitCast(sc_bits)));
        for (0..cols) |c| {
            const qi: i8 = @bitCast(emb_i8_bytes[r * cols + c]);
            const recon = @as(f64, @floatFromInt(qi)) * sc;
            const ref: f64 = w_emb[r * cols + c];
            const d = recon - ref;
            emb_ref_sq += ref * ref;
            emb_err_sq += d * d;
        }
    }
    try std.testing.expect(emb_ref_sq > 0.0);
    try std.testing.expect(emb_err_sq / emb_ref_sq < 0.001);

    // Verify mtp.safetensors quantized experts at cid=2 while keeping mtp_linear F16 and dropping weight_scale.
    const mtp_path = try std.fs.path.join(allocator, &.{ out_dir, "mtp.safetensors" });
    defer allocator.free(mtp_path);
    var mtp_sf = try sfp.SafetensorsFile.open(allocator, io, mtp_path);
    defer mtp_sf.deinit();
    try std.testing.expect(mtp_sf.get("mtp_linear.weight") != null);
    try std.testing.expect(mtp_sf.get("mtp_layers.0.experts.0.w1.weight") == null);
    try std.testing.expect(mtp_sf.get("mtp_layers.0.experts.0.w1.weight_scale") == null);
    try std.testing.expectEqual(@as(u8, 2), mtp_sf.data(mtp_sf.get("mtp_layers.0.experts.0.w1.hi2v6_tile_code_id").?)[0]);

    // Verify dynamic requires & metadata in config.json.
    const cfg_written = try std.Io.Dir.cwd().readFileAlloc(io, out_cfg, allocator, .limited(1 << 20));
    defer allocator.free(cfg_written);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"u24_p3sum_k3p75\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"u24_tri_k2p5\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"u24_tri_f1_k2p75_d4\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"u24_tri_f2_k4_d2\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"u24_tri_f1_k3_d3\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"plain6\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"plain8\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"embed_format\": \"hi2v5_row_i8\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"lm_head_format\": \"hix2vhb1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, cfg_written, "\"mtp_quant\": \"u24_tri_k2p5\"") != null);
}

test "encodeMatrixBlkForCodec CPU fallback (batch=null) matches hi2_v62 native scaling on plain6 and cid=9" {
    const allocator = std.testing.allocator;
    const rows: usize = 32;
    const cols: usize = 128;
    const data = try allocator.alloc(f32, rows * cols);
    defer allocator.free(data);
    for (0..rows) |r| {
        for (0..cols) |c| {
            const base = @sin(@as(f32, @floatFromInt((r + 1) * (c + 3))) * 0.13) * 0.5;
            // Include an outlier spike per row to catch rms/17.9 clipping on plain6.
            data[r * cols + c] = if (c == (r * 3) % cols) 2.5 else base;
        }
    }
    for ([_]u8{ 22, 9 }) |cid| {
        var enc_cpu = try encodeMatrixBlkForCodec(allocator, cid, rows, cols, data, 0, null);
        defer enc_cpu.deinit(allocator);
        var enc_ref = try q.encodeMatrixBlk(allocator, cid, rows, cols, data, 0);
        defer enc_ref.deinit(allocator);
        try std.testing.expectEqualSlices(u32, enc_ref.codes, enc_cpu.codes);
        try std.testing.expectEqualSlices(f32, enc_ref.row_scale, enc_cpu.row_scale);
    }
}

test "mistral5 Option C4 normalizes model.embed_tokens and lm_head aliases to tok_embeddings and output" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..root_len];

    const src_dir = try std.fs.path.join(allocator, &.{ root, "src_alias" });
    defer allocator.free(src_dir);
    const out_dir = try std.fs.path.join(allocator, &.{ root, "out_alias" });
    defer allocator.free(out_dir);
    try std.Io.Dir.cwd().createDirPath(io, src_dir);
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    const src_st = try std.fs.path.join(allocator, &.{ src_dir, "consolidated.safetensors" });
    defer allocator.free(src_st);
    const src_cfg = try std.fs.path.join(allocator, &.{ src_dir, "params.json" });
    defer allocator.free(src_cfg);
    const out_st = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
    defer allocator.free(out_st);
    const out_cfg = try std.fs.path.join(allocator, &.{ out_dir, "config.json" });
    defer allocator.free(out_cfg);

    const params_json =
        \\{"dim":128,"n_layers":2,"head_dim":128,"hidden_dim":128,"n_heads":4,"n_kv_heads":1,"vocab_size":64,"hybrid_layer_pattern":"M-","gdp":{"n_qk_heads":2,"n_v_heads":2,"qk_head_dim":64,"v_head_dim":64,"conv_kernel_size":4,"num_householder":3},"residual":{"wide_residual":{"num_residuals":3,"retention":{"max_forget":0.1}}}}
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "src_alias/params.json", .data = params_json });
    try tmp.dir.writeFile(io, .{ .sub_path = "src_alias/tekken.json", .data = "{}" });

    const vocab: usize = 64;
    const cols: usize = 128;
    const w_emb = try allocator.alloc(f32, vocab * cols);
    defer allocator.free(w_emb);
    const w_out = try allocator.alloc(f32, vocab * cols);
    defer allocator.free(w_out);
    for (0..vocab * cols) |i| {
        w_emb[i] = @sin(@as(f32, @floatFromInt(i % 79)) * 0.1) * 0.4;
        w_out[i] = @cos(@as(f32, @floatFromInt(i % 71)) * 0.1) * 0.4;
    }
    const w_norm: [cols]f32 = @splat(1.0);
    const emb_shape = [_]usize{ vocab, cols };
    const n_shape = [_]usize{cols};
    try sw.write(allocator, io, src_st, &.{
        .{ .name = "model.embed_tokens.weight", .dtype = "F32", .shape = &emb_shape, .data = std.mem.sliceAsBytes(w_emb) },
        .{ .name = "lm_head.weight", .dtype = "F32", .shape = &emb_shape, .data = std.mem.sliceAsBytes(w_out) },
        .{ .name = "norm.weight", .dtype = "F32", .shape = &n_shape, .data = std.mem.sliceAsBytes(&w_norm) },
    });

    var cli = try parseQuantCli(allocator, &.{ src_st, src_cfg, out_st, out_cfg, "--mistral5-c4", "--qad=false" });
    defer cli.deinit(allocator);
    var opts = try resolveQuantOptions(&cli, 4);
    opts.allow_nonproduction = true;
    try quantizeModelV62(allocator, io, src_st, src_cfg, out_st, out_cfg, &opts);

    var out_sf = try sfp.SafetensorsFile.open(allocator, io, out_st);
    defer out_sf.deinit();
    try std.testing.expect(out_sf.get("tok_embeddings.hi2v5_row_i8") != null);
    try std.testing.expect(out_sf.get("tok_embeddings.hi2v5_row_scale") != null);
    try std.testing.expect(out_sf.get("model.embed_tokens.hi2v5_row_i8") == null);
    try std.testing.expect(out_sf.get("output.vocab_v6blob") != null);
    try std.testing.expect(out_sf.get("output.hi2v6_codes") == null);
    try std.testing.expect(out_sf.get("output.hi2v6_row_ids") == null);
    try std.testing.expect(out_sf.get("lm_head.vocab_v6blob") == null);
    try std.testing.expect(out_sf.get("lm_head.hi2v6_codes") == null);
}
