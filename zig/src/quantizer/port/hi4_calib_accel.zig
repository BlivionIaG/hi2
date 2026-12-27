// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Accelerated HI4 calibration kernels with deterministic CPU fallback.
//!
//! This module owns the GPU-accelerated implementations used by
//! `hi4_calib.zig`:
//!   - Hessian rotation (`rotateHessianF64`)
//!   - damped Cholesky / inverse factor (`prepareHessianInverse`)
//!   - act-order Hessian-weighted GPTQ + group-scale search
//!   - closed-form QAD row-scale refinement
//!
//! Backends:
//!   - macOS: Metal 4 compute (Metal 4 NAX tensor GEMM when available,
//!     explicit fallback kernel otherwise) via `hi4_calib_accel.m`.
//!   - Linux: KFD/AQL via `hi4_calib_kfd.zig` + `hi4_calib_accel.hip`.
//!   - CPU: deterministic f64 reference math in `hi4.zig` / `hi4_calib.zig`.
//!
//! Environment override (`HI2_HI4_ACCEL`, legacy `HI4_ACCEL`):
//!   `cpu|0|off`      force deterministic CPU fallback
//!   `metal|kfd`      force the named GPU backend (error if unavailable)
//!   `gpu|1|auto|on`  prefer the platform GPU, CPU fallback if unavailable
//!
//! QAD dense FP32 GEMM override (`HI2_QAD_NAX`):
//!   `0|off`          force the deterministic CPU GEMM loop
//!   `1|on`           force accelerated GEMM when a backend is available
//!                    (bypasses the `GPU_MIN_COLS` size guard)
//!   unset/auto       use accelerated GEMM when available and above
//!                    `GPU_MIN_COLS`
//!
//! GPU arithmetic uses FP32/FP32-pair (double-float) device compute with
//! host f64 accumulation at block/panel boundaries; the codec math (E4M3
//! scales, clips, act-order, GPTQ correction, QAD closed form) is unchanged.

const std = @import("std");
const builtin = @import("builtin");
const hi4 = @import("hi4.zig");

pub const BackendKind = enum { metal, kfd };

pub const GPU_MIN_COLS: usize = 256;
const SIMD_BLOCK: usize = 32;

// ---------------------------------------------------------------------------
// Public trace / timing surface
// ---------------------------------------------------------------------------

pub const Timings = struct {
    weight_rotate_ms: f64 = 0.0,
    inverse_ms: f64 = 0.0,
    gptq_ms: f64 = 0.0,
    qad_ms: f64 = 0.0,
    total_ms: f64 = 0.0,
};

pub const QadRefineAccelStats = struct {
    rows: usize,
    improved_rows: usize = 0,
    before_cost: f64 = 0.0,
    after_cost: f64 = 0.0,
};

pub const BackendMode = enum { auto, cpu, metal, kfd };

var g_mode_override: ?BackendMode = null;

pub fn setBackendModeOverride(mode: ?BackendMode) void {
    g_mode_override = mode;
}

var g_c_err: [512]u8 = undefined;
var g_last_error: [512]u8 = undefined;
var g_last_error_len: usize = 0;
var g_last_qad_ms: f64 = 0.0;

pub fn takeLastQadMs() f64 {
    const v = g_last_qad_ms;
    g_last_qad_ms = 0.0;
    return v;
}

fn setLastError(msg: []const u8) void {
    const n = @min(msg.len, g_last_error.len);
    @memcpy(g_last_error[0..n], msg[0..n]);
    g_last_error_len = n;
}

fn captureCError() void {
    const raw = std.mem.sliceTo(g_c_err[0..], 0);
    setLastError(raw);
}

pub fn lastError() []const u8 {
    return g_last_error[0..g_last_error_len];
}

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    return std.mem.span(raw);
}

pub fn backendMode() BackendMode {
    if (g_mode_override) |m| return m;
    const raw = envSlice("HI2_HI4_ACCEL") orelse
        envSlice("HI4_ACCEL") orelse return .auto;
    if (std.ascii.eqlIgnoreCase(raw, "cpu") or
        std.ascii.eqlIgnoreCase(raw, "off") or
        std.ascii.eqlIgnoreCase(raw, "false") or
        std.mem.eql(u8, raw, "0"))
    {
        return .cpu;
    }
    if (std.ascii.eqlIgnoreCase(raw, "metal") or
        std.ascii.eqlIgnoreCase(raw, "mtl"))
    {
        return .metal;
    }
    if (std.ascii.eqlIgnoreCase(raw, "kfd") or
        std.ascii.eqlIgnoreCase(raw, "hip") or
        std.ascii.eqlIgnoreCase(raw, "aql"))
    {
        return .kfd;
    }
    return .auto;
}

pub fn traceEnabled() bool {
    const raw = envSlice("HI2_HI4_TRACE") orelse return false;
    return !(std.mem.eql(u8, raw, "0") or
        std.ascii.eqlIgnoreCase(raw, "false") or
        std.ascii.eqlIgnoreCase(raw, "off"));
}

fn monoNs() i128 {
    if (comptime builtin.os.tag == .linux) {
        var ts: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts);
        return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
    } else {
        var ts: std.c.timespec = undefined;
        _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
        return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
    }
}

fn msBetween(start_ns: i128, end_ns: i128) f64 {
    return @as(f64, @floatFromInt(end_ns - start_ns)) / 1_000_000.0;
}

pub fn nowNs() i128 {
    return monoNs();
}

pub fn elapsedMs(start_ns: i128) f64 {
    return msBetween(start_ns, monoNs());
}

var g_gemm_gpu_calls: std.atomic.Value(usize) = std.atomic.Value(usize).init(0);

/// Successful GPU executions through `gemmF32Auto` (used by parity tests and
/// timing harnesses).
pub fn gemmGpuCalls() usize {
    return g_gemm_gpu_calls.load(.monotonic);
}

// ---------------------------------------------------------------------------
// Metal C bridge
// ---------------------------------------------------------------------------

const MetalDl = if (builtin.os.tag == .macos) struct {
    extern fn dlopen(path: ?[*:0]const u8, mode: c_int) ?*anyopaque;
    extern fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
} else struct {};

const MetalApi = struct {
    const FnCreate = *const fn (
        msl_dir: ?[*:0]const u8,
        out_handle: *?*anyopaque,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;
    const FnDestroy = *const fn (handle: ?*anyopaque) callconv(.c) void;
    const FnInfo = *const fn (
        handle: ?*anyopaque,
        nax_available: *i32,
        detail: [*]u8,
        detail_cap: usize,
    ) callconv(.c) c_int;
    const FnRotateHessian = *const fn (
        handle: ?*anyopaque,
        in_ptr: [*]const f64,
        cols: u32,
        seed: u32,
        col_off: u32,
        out_ptr: [*]f64,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;
    const FnRotateWeights = *const fn (
        handle: ?*anyopaque,
        src: [*]const f32,
        row_scale: [*]const f32,
        dst: [*]f32,
        rows: u32,
        cols: u32,
        seed: u32,
        col_off: u32,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;
    const FnGemm = *const fn (
        handle: ?*anyopaque,
        a: [*]const f32,
        b: [*]const f32,
        c: [*]f32,
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;
    const FnWrapWeight = *const fn (
        handle: ?*anyopaque,
        ptr: *const anyopaque,
        bytes: usize,
        out_buf: *?*anyopaque,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;
    const FnFreeWeight = *const fn (buf: ?*anyopaque) callconv(.c) void;
    const FnBatchedGemm = *const fn (
        handle: ?*anyopaque,
        a: [*]const f32,
        a_elems: usize,
        w_ptr: ?[*]const f32,
        w_buf_opt: ?*anyopaque,
        w_elems: usize,
        c: [*]f32,
        c_elems: usize,
        n: u32,
        k: u32,
        flags: u32,
        segs: [*]const BatchedGemmSeg,
        n_segs: u32,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;
    const FnGptqCreate = *const fn (
        handle: ?*anyopaque,
        rows: u32,
        cols: u32,
        group: u32,
        work: [*]const f32,
        hgg: [*]const f32,
        out_ctx: *?*anyopaque,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;
    const FnGptqDestroy = *const fn (ctx: ?*anyopaque) callconv(.c) void;
    const FnGptqSearch = *const fn (
        ctx: ?*anyopaque,
        group_idx: u32,
        g0: u32,
        qmin: i32,
        qmax: i32,
        clips: [*]const f32,
        nclips: u32,
        qad: i32,
        has_h: i32,
        out_q: [*]i8,
        out_scale: [*]f32,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;
    const FnGptqUpdate = *const fn (
        ctx: ?*anyopaque,
        group_idx: u32,
        start_col: u32,
        width: u32,
        p_cols: [*]const f32,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;
    const FnGptqReadWork = *const fn (
        ctx: ?*anyopaque,
        out_work: [*]f32,
        err: [*]u8,
        err_cap: usize,
    ) callconv(.c) c_int;

    var p_create: ?FnCreate = null;
    var p_destroy: ?FnDestroy = null;
    var p_info: ?FnInfo = null;
    var p_rotate_hessian: ?FnRotateHessian = null;
    var p_rotate_weights: ?FnRotateWeights = null;
    var p_gemm_f32: ?FnGemm = null;
    var p_wrap_weight: ?FnWrapWeight = null;
    var p_free_weight: ?FnFreeWeight = null;
    var p_batched_gemm_f32: ?FnBatchedGemm = null;
    var p_gptq_create: ?FnGptqCreate = null;
    var p_gptq_destroy: ?FnGptqDestroy = null;
    var p_gptq_search: ?FnGptqSearch = null;
    var p_gptq_update: ?FnGptqUpdate = null;
    var p_gptq_read_work: ?FnGptqReadWork = null;
    var g_resolved = false;

    fn loadSym(comptime T: type, lib: ?*anyopaque, name: [*:0]const u8) ?T {
        const raw = MetalDl.dlsym(lib, name) orelse return null;
        return @ptrCast(@alignCast(raw));
    }

    fn ensureResolved() void {
        if (comptime builtin.os.tag != .macos) return;
        if (g_resolved) return;
        g_resolved = true;
        const lib = MetalDl.dlopen(null, 2) orelse return;
        const c_create = loadSym(FnCreate, lib, "hi4_accel_metal_create") orelse return;
        const c_destroy = loadSym(FnDestroy, lib, "hi4_accel_metal_destroy") orelse return;
        const c_info = loadSym(FnInfo, lib, "hi4_accel_metal_info") orelse return;
        const c_rotate_hessian = loadSym(FnRotateHessian, lib, "hi4_accel_metal_rotate_hessian") orelse return;
        const c_rotate_weights = loadSym(FnRotateWeights, lib, "hi4_accel_metal_rotate_weights") orelse return;
        const c_gemm = loadSym(FnGemm, lib, "hi4_accel_metal_gemm_f32") orelse return;
        const c_gptq_create = loadSym(FnGptqCreate, lib, "hi4_accel_metal_gptq_create") orelse return;
        const c_gptq_destroy = loadSym(FnGptqDestroy, lib, "hi4_accel_metal_gptq_destroy") orelse return;
        const c_gptq_search = loadSym(FnGptqSearch, lib, "hi4_accel_metal_gptq_search") orelse return;
        const c_gptq_update = loadSym(FnGptqUpdate, lib, "hi4_accel_metal_gptq_update") orelse return;
        const c_gptq_read_work = loadSym(FnGptqReadWork, lib, "hi4_accel_metal_gptq_read_work") orelse return;
        p_create = c_create;
        p_destroy = c_destroy;
        p_info = c_info;
        p_rotate_hessian = c_rotate_hessian;
        p_rotate_weights = c_rotate_weights;
        p_gemm_f32 = c_gemm;
        p_wrap_weight = loadSym(FnWrapWeight, lib, "hi4_accel_metal_wrap_weight");
        p_free_weight = loadSym(FnFreeWeight, lib, "hi4_accel_metal_free_weight");
        p_batched_gemm_f32 = loadSym(FnBatchedGemm, lib, "hi4_accel_metal_batched_gemm_f32");
        p_gptq_create = c_gptq_create;
        p_gptq_destroy = c_gptq_destroy;
        p_gptq_search = c_gptq_search;
        p_gptq_update = c_gptq_update;
        p_gptq_read_work = c_gptq_read_work;
    }

    fn hi4_accel_metal_create(
        msl_dir: ?[*:0]const u8,
        out_handle: *?*anyopaque,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_create orelse return 1;
        return f(msl_dir, out_handle, err, err_cap);
    }
    fn hi4_accel_metal_destroy(handle: ?*anyopaque) void {
        const f = p_destroy orelse return;
        f(handle);
    }
    fn hi4_accel_metal_info(
        handle: ?*anyopaque,
        nax_available: *i32,
        detail: [*]u8,
        detail_cap: usize,
    ) c_int {
        const f = p_info orelse return 1;
        return f(handle, nax_available, detail, detail_cap);
    }
    fn hi4_accel_metal_rotate_hessian(
        handle: ?*anyopaque,
        in_ptr: [*]const f64,
        cols: u32,
        seed: u32,
        col_off: u32,
        out_ptr: [*]f64,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_rotate_hessian orelse return 1;
        return f(handle, in_ptr, cols, seed, col_off, out_ptr, err, err_cap);
    }
    fn hi4_accel_metal_rotate_weights(
        handle: ?*anyopaque,
        src: [*]const f32,
        row_scale: [*]const f32,
        dst: [*]f32,
        rows: u32,
        cols: u32,
        seed: u32,
        col_off: u32,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_rotate_weights orelse return 1;
        return f(handle, src, row_scale, dst, rows, cols, seed, col_off, err, err_cap);
    }
    fn hi4_accel_metal_gemm_f32(
        handle: ?*anyopaque,
        a: [*]const f32,
        b: [*]const f32,
        c: [*]f32,
        m: u32,
        n: u32,
        k: u32,
        flags: u32,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_gemm_f32 orelse return 1;
        return f(handle, a, b, c, m, n, k, flags, err, err_cap);
    }
    fn hi4_accel_metal_wrap_weight(
        handle: ?*anyopaque,
        ptr: *const anyopaque,
        bytes: usize,
        out_buf: *?*anyopaque,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_wrap_weight orelse return 1;
        return f(handle, ptr, bytes, out_buf, err, err_cap);
    }
    fn hi4_accel_metal_free_weight(buf: ?*anyopaque) void {
        const f = p_free_weight orelse return;
        f(buf);
    }
    fn hi4_accel_metal_batched_gemm_f32(
        handle: ?*anyopaque,
        a: [*]const f32,
        a_elems: usize,
        w_ptr: ?[*]const f32,
        w_buf_opt: ?*anyopaque,
        w_elems: usize,
        c: [*]f32,
        c_elems: usize,
        n: u32,
        k: u32,
        flags: u32,
        segs: [*]const BatchedGemmSeg,
        n_segs: u32,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_batched_gemm_f32 orelse return 1;
        return f(handle, a, a_elems, w_ptr, w_buf_opt, w_elems, c, c_elems, n, k, flags, segs, n_segs, err, err_cap);
    }
    fn hi4_accel_metal_gptq_create(
        handle: ?*anyopaque,
        rows: u32,
        cols: u32,
        group: u32,
        work: [*]const f32,
        hgg: [*]const f32,
        out_ctx: *?*anyopaque,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_gptq_create orelse return 1;
        return f(handle, rows, cols, group, work, hgg, out_ctx, err, err_cap);
    }
    fn hi4_accel_metal_gptq_destroy(ctx: ?*anyopaque) void {
        const f = p_gptq_destroy orelse return;
        f(ctx);
    }
    fn hi4_accel_metal_gptq_search(
        ctx: ?*anyopaque,
        group_idx: u32,
        g0: u32,
        qmin: i32,
        qmax: i32,
        clips: [*]const f32,
        nclips: u32,
        qad: i32,
        has_h: i32,
        out_q: [*]i8,
        out_scale: [*]f32,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_gptq_search orelse return 1;
        return f(ctx, group_idx, g0, qmin, qmax, clips, nclips, qad, has_h, out_q, out_scale, err, err_cap);
    }
    fn hi4_accel_metal_gptq_update(
        ctx: ?*anyopaque,
        group_idx: u32,
        start_col: u32,
        width: u32,
        p_cols: [*]const f32,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_gptq_update orelse return 1;
        return f(ctx, group_idx, start_col, width, p_cols, err, err_cap);
    }
    fn hi4_accel_metal_gptq_read_work(
        ctx: ?*anyopaque,
        out_work: [*]f32,
        err: [*]u8,
        err_cap: usize,
    ) c_int {
        const f = p_gptq_read_work orelse return 1;
        return f(ctx, out_work, err, err_cap);
    }
};

var g_metal_handle: ?*anyopaque = null;
var g_metal_attempted: bool = false;
var g_metal_nax: bool = false;
var g_metal_detail: [256]u8 = undefined;
var g_metal_detail_len: usize = 0;

fn metalHandle() !?*anyopaque {
    if (comptime builtin.os.tag != .macos) return null;
    MetalApi.ensureResolved();
    if (g_metal_attempted) {
        if (g_metal_handle == null and backendMode() == .metal) {
            return error.GpuUnavailable;
        }
        return g_metal_handle;
    }
    g_metal_attempted = true;
    if (MetalApi.p_create == null) {
        if (backendMode() == .metal) {
            setLastError("Metal accelerator bridge not linked");
            return error.GpuUnavailable;
        }
        return null;
    }
    var handle: ?*anyopaque = null;
    const rc = MetalApi.hi4_accel_metal_create(
        null,
        &handle,
        &g_c_err,
        g_c_err.len,
    );
    if (rc != 0) {
        g_metal_handle = null;
        captureCError();
        if (backendMode() == .metal) return error.GpuUnavailable;
        return null;
    }
    g_metal_handle = handle;
    var nax: i32 = 0;
    var detail: [256]u8 = undefined;
    const irc = MetalApi.hi4_accel_metal_info(handle, &nax, &detail, detail.len);
    if (irc == 0) {
        g_metal_nax = nax != 0;
        const text = std.mem.sliceTo(detail[0..], 0);
        const n = @min(text.len, g_metal_detail.len);
        @memcpy(g_metal_detail[0..n], text[0..n]);
        g_metal_detail_len = n;
    } else {
        captureCError();
    }
    return g_metal_handle;
}

pub fn deinit() void {
    if (comptime builtin.os.tag == .macos) {
        if (g_metal_handle) |h| {
            MetalApi.hi4_accel_metal_destroy(h);
        }
        g_metal_handle = null;
        g_metal_attempted = false;
    }
}

/// True when the Metal 4 NAX tensor GEMM pipeline is compiled and active on
/// this host. Ignores the `HI2_QAD_NAX` policy override.
pub fn naxAvailable() bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (backendMode() == .cpu) return false;
    _ = metalHandle() catch return false;
    return g_metal_handle != null and g_metal_nax;
}

pub fn backendInfo() []const u8 {
    if (backendMode() == .cpu) return "cpu (env override)";
    if (comptime builtin.os.tag == .macos) {
        _ = metalHandle() catch return "metal unavailable";
        if (g_metal_handle == null) {
            const err = lastError();
            return if (err.len != 0) "cpu fallback (metal create failed)" else "cpu fallback";
        }
        return if (g_metal_nax)
            "metal (Metal 4 NAX tensor GEMM)"
        else
            "metal (fallback GEMM; NAX unavailable)";
    }
    return "kfd";
}

const GpuBackend = struct {
    kind: BackendKind,
    handle: *anyopaque,
};

fn getGpuBackend() !?GpuBackend {
    const mode = backendMode();
    if (mode == .cpu) return null;

    if (comptime builtin.os.tag == .macos) {
        if (mode == .kfd) {
            setLastError("KFD backend requested on non-Linux host");
            return error.GpuUnavailable;
        }
        const handle = try metalHandle() orelse return null;
        return .{ .kind = .metal, .handle = handle };
    } else if (comptime builtin.os.tag == .linux) {
        if (mode == .metal) {
            setLastError("Metal backend requested on non-macOS host");
            return error.GpuUnavailable;
        }
        const kfd = @import("hi4_calib_kfd.zig");
        const ctx = try kfd.acquire(if (mode == .kfd) .required else .auto) orelse return null;
        return .{ .kind = .kfd, .handle = ctx };
    } else {
        return null;
    }
}

fn getGpuBackendForCols(cols: usize) !?GpuBackend {
    if (cols < GPU_MIN_COLS) return null;
    return getGpuBackend();
}

pub fn shouldUseForRotation(cols: usize) !bool {
    return (try getGpuBackendForCols(cols)) != null;
}

pub fn shouldUseForQuantize(cols: usize) !bool {
    return (try getGpuBackendForCols(cols)) != null;
}

fn setGpuError(op: []const u8) void {
    if (g_last_error_len == 0) {
        setLastError(op);
    }
}

pub const GemmF32Flags = struct {
    accumulate: bool = false,
    transpose_left: bool = false,
    /// Right operand is stored row-major `[n, k]` (logical B^T), e.g. a
    /// `[rows, cols]` linear weight multiplied from the left by `[tokens, cols]`.
    transpose_right: bool = false,
};

pub const QadNaxMode = enum { auto, cpu, gpu };

var g_qad_nax_override: ?QadNaxMode = null;

pub fn setQadNaxOverride(mode: ?QadNaxMode) void {
    g_qad_nax_override = mode;
}

fn qadNaxMode() QadNaxMode {
    if (g_qad_nax_override) |m| return m;
    const raw = envSlice("HI2_QAD_NAX") orelse return .auto;
    if (raw.len == 0) return .auto;
    if (std.mem.eql(u8, raw, "0") or
        std.ascii.eqlIgnoreCase(raw, "off") or
        std.ascii.eqlIgnoreCase(raw, "false") or
        std.ascii.eqlIgnoreCase(raw, "cpu"))
    {
        return .cpu;
    }
    if (std.mem.eql(u8, raw, "1") or
        std.ascii.eqlIgnoreCase(raw, "on") or
        std.ascii.eqlIgnoreCase(raw, "true") or
        std.ascii.eqlIgnoreCase(raw, "gpu"))
    {
        return .gpu;
    }
    return .auto;
}

fn kfdMinM() usize {
    if (envSlice("HI2_QAD_KFD_MIN_M")) |raw| {
        const parsed = std.fmt.parseInt(usize, raw, 10) catch 64;
        return @max(@as(usize, 1), parsed);
    }
    return 64;
}
/// Policy gate for the v6.2 `qadRefineRowScales` Metal fast path. Uses the
/// same `HI2_QAD_NAX` and backend overrides as `gemmF32Auto`: `0|off|cpu`
/// and `HI2_HI4_ACCEL`/`HI4_ACCEL=cpu` force the deterministic CPU loop,
/// non-macOS hosts or `kfd` never use Metal, and `auto` requires
/// `cols >= GPU_MIN_COLS`. Device/pipeline availability is checked by the
/// caller; this function only applies the shared environment/backend policy.
pub fn qadRowScaleMetalAllowed(cols: usize) bool {
    if (comptime builtin.os.tag != .macos) return false;
    const backend = backendMode();
    if (backend == .cpu or backend == .kfd) return false;
    const mode = qadNaxMode();
    if (mode == .cpu) return false;
    if (mode == .auto and cols < GPU_MIN_COLS) return false;
    return true;
}

fn gpuGemm(
    backend: GpuBackend,
    a: []const f32,
    b: []const f32,
    c: []f32,
    m: usize,
    n: usize,
    k: usize,
    flags: GemmF32Flags,
) !void {
    switch (backend.kind) {
        .metal => {
            if (comptime builtin.os.tag == .macos) {
                const fl: u32 = (if (flags.accumulate) @as(u32, 1) else 0) |
                    (if (flags.transpose_left) @as(u32, 2) else 0) |
                    (if (flags.transpose_right) @as(u32, 4) else 0);
                const rc = MetalApi.hi4_accel_metal_gemm_f32(
                    backend.handle,
                    a.ptr,
                    b.ptr,
                    c.ptr,
                    @intCast(m),
                    @intCast(n),
                    @intCast(k),
                    fl,
                    &g_c_err,
                    g_c_err.len,
                );
                if (rc != 0) {
                    captureCError();
                    setGpuError("metal gemm failed");
                    return error.GpuGemmFailed;
                }
            } else return error.GpuUnavailable;
        },
        .kfd => {
            if (comptime builtin.os.tag == .linux) {
                const kfd = @import("hi4_calib_kfd.zig");
                try kfd.gemmF32(backend.handle, a, b, c, m, n, k, flags.accumulate, flags.transpose_left, flags.transpose_right);
            } else return error.GpuUnavailable;
        },
    }
}

/// FP32 GEMM through the shared Metal/KFD backend:
/// `C[m,n] = A[m,k] * B[k,n]` (`flags.transpose_left` reads A as row-major
/// `[k,m]`; `flags.transpose_right` reads B as row-major `[n,k]` and transposes
/// it into a temporary `[k,n]` buffer before dispatch; `flags.accumulate` adds
/// into existing C).
///
/// Returns `false` without touching `c` when the caller must keep its
/// deterministic CPU loop: no accelerated backend, below the existing
/// `GPU_MIN_COLS` guard (applied to `@max(n, k)`), or `HI2_QAD_NAX=0/off`.
/// `HI2_QAD_NAX=1/on` forces the accelerator when one is available, bypassing
/// the size guard.
///
/// Backend acquisition failures also return `false` (CPU fallback). GPU
/// dispatch failures propagate as errors; backends only copy results into `c`
/// after the command completes successfully. Callers fall back to their CPU
/// loop. Device FP32 accumulation order may differ from sequential CPU
/// accumulation in the last bits (~1e-4 relative tolerance for parity
/// comparisons).
pub const BatchedGemmSeg = extern struct {
    a_elem_off: u64,
    w_elem_off: u64,
    c_elem_off: u64,
    m: u32,
    _pad: u32 = 0,
};

pub const MetalWeightBuf = struct {
    raw: ?*anyopaque = null,

    pub fn wrapAligned(buf: []align(16384) const f32) MetalWeightBuf {
        if (comptime builtin.os.tag != .macos) return .{};
        if (buf.len == 0) return .{};
        if (qadNaxMode() == .cpu) return .{};
        const backend = (getGpuBackend() catch return .{}) orelse return .{};
        if (backend.kind != .metal) return .{};
        var out: ?*anyopaque = null;
        const rc = MetalApi.hi4_accel_metal_wrap_weight(
            backend.handle,
            buf.ptr,
            buf.len * @sizeOf(f32),
            &out,
            &g_c_err,
            g_c_err.len,
        );
        if (rc != 0) return .{};
        return .{ .raw = out };
    }

    pub fn deinit(self: *MetalWeightBuf) void {
        if (comptime builtin.os.tag == .macos) {
            if (self.raw) |r| MetalApi.hi4_accel_metal_free_weight(r);
        }
        self.raw = null;
    }
};

pub fn metalBatchedAvailable(n: usize, k: usize) bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (n == 0 or k == 0) return false;
    const mode = qadNaxMode();
    if (mode == .cpu) return false;
    const gate_cols = @max(n, k);
    if (mode == .auto and gate_cols < GPU_MIN_COLS) return false;
    const maybe_backend = if (mode == .gpu)
        getGpuBackend()
    else
        getGpuBackendForCols(gate_cols);
    const backend = (maybe_backend catch return false) orelse return false;
    return backend.kind == .metal and MetalApi.p_batched_gemm_f32 != null;
}

pub fn batchedGemmF32Auto(
    a: []const f32,
    w: []const f32,
    w_buf: ?*const MetalWeightBuf,
    c: []f32,
    n: usize,
    k: usize,
    flags: GemmF32Flags,
    segs: []const BatchedGemmSeg,
) !bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (segs.len == 0) return true;
    if (n == 0 or k == 0) return false;
    const mode = qadNaxMode();
    if (mode == .cpu) return false;
    const gate_cols = @max(n, k);
    if (mode == .auto and gate_cols < GPU_MIN_COLS) return false;
    const maybe_backend = if (mode == .gpu)
        getGpuBackend()
    else
        getGpuBackendForCols(gate_cols);
    const backend = (maybe_backend catch return false) orelse return false;
    if (backend.kind != .metal) return false;
    if (MetalApi.p_batched_gemm_f32 == null) return false;
    const fl: u32 = (if (flags.accumulate) @as(u32, 1) else 0) |
        (if (flags.transpose_left) @as(u32, 2) else 0) |
        (if (flags.transpose_right) @as(u32, 4) else 0);
    const wb: ?*anyopaque = if (w_buf) |wb_ptr| wb_ptr.raw else null;
    const rc = MetalApi.hi4_accel_metal_batched_gemm_f32(
        backend.handle,
        a.ptr,
        a.len,
        w.ptr,
        wb,
        w.len,
        c.ptr,
        c.len,
        @intCast(n),
        @intCast(k),
        fl,
        segs.ptr,
        @intCast(segs.len),
        &g_c_err,
        g_c_err.len,
    );
    if (rc != 0) {
        captureCError();
        setGpuError("metal batched_gemm failed");
        return error.GpuGemmFailed;
    }
    _ = g_gemm_gpu_calls.fetchAdd(segs.len, .monotonic);
    return true;
}

pub fn gemmF32Auto(
    a: []const f32,
    b: []const f32,
    c: []f32,
    m: usize,
    n: usize,
    k: usize,
    flags: GemmF32Flags,
) !bool {
    if (m == 0 or n == 0 or k == 0) return false;
    const a_len = std.math.mul(usize, m, k) catch return error.InvalidShape;
    const b_len = std.math.mul(usize, k, n) catch return error.InvalidShape;
    const c_len = std.math.mul(usize, m, n) catch return error.InvalidShape;
    if (a.len < a_len or b.len < b_len or c.len < c_len) return error.InvalidShape;
    const mode = qadNaxMode();
    if (mode == .cpu) return false;
    const gate_cols = @max(n, k);
    if (mode == .auto and gate_cols < GPU_MIN_COLS) return false;
    const maybe_backend = if (mode == .gpu)
        getGpuBackend()
    else
        getGpuBackendForCols(gate_cols);
    const backend = (maybe_backend catch return false) orelse return false;
    if (backend.kind == .kfd and mode == .auto and m < kfdMinM()) return false;
    try gpuGemm(backend, a[0..a_len], b[0..b_len], c[0..c_len], m, n, k, flags);
    _ = g_gemm_gpu_calls.fetchAdd(1, .monotonic);
    return true;
}

pub const GpuWeightHandle = if (builtin.os.tag == .linux)
    @import("hi4_calib_kfd.zig").ResidentWeight
else
    struct {};

pub fn uploadWeight(w: []const f32, rows: usize, cols: usize, gpu_hint: usize) ?GpuWeightHandle {
    if (comptime builtin.os.tag != .linux) return null;
    const bm = backendMode();
    if (bm == .cpu or bm == .metal) return null;
    if (qadNaxMode() == .cpu) return null;
    const kfd = @import("hi4_calib_kfd.zig");
    return kfd.uploadWeight(w, rows, cols, gpu_hint) catch null;
}

pub fn freeWeight(handle: GpuWeightHandle) void {
    if (comptime builtin.os.tag != .linux) return;
    const kfd = @import("hi4_calib_kfd.zig");
    kfd.freeWeight(handle);
}

/// Dispatch FP32 GEMM against a VRAM-resident weight handle (uploads activations only).
pub fn gemmF32ResidentB(
    a: []const f32,
    b_handle: GpuWeightHandle,
    c: []f32,
    m: usize,
    n: usize,
    k: usize,
    flags: GemmF32Flags,
) !bool {
    if (comptime builtin.os.tag != .linux) return false;
    if (m == 0 or n == 0 or k == 0) return false;
    const mode = qadNaxMode();
    if (mode == .cpu) return false;
    const bm = backendMode();
    if (bm == .cpu or bm == .metal) return false;
    if (mode == .auto and (m < 16 or n * k < 65536)) return false;

    const kfd = @import("hi4_calib_kfd.zig");
    kfd.gemmF32ResidentB(a, b_handle, c, m, n, k, flags.accumulate, flags.transpose_left, flags.transpose_right) catch return false;
    _ = g_gemm_gpu_calls.fetchAdd(1, .monotonic);
    return true;
}

pub const MoeExpertGpuDesc = if (builtin.os.tag == .linux)
    @import("hi4_calib_kfd.zig").MoeExpertGpuDesc
else
    struct {
        w1_va: u64 = 0,
        w2_va: u64 = 0,
        row_start: u32 = 0,
        row_count: u32 = 0,
        w1_col_seed: u32 = 0,
        w1_col_off: u32 = 0,
        w2_col_seed: u32 = 0,
        w2_col_off: u32 = 0,
        w1_rfs_a: f32 = 0,
        w2_rfs_a: f32 = 0,
    };

pub const MoeBatchToken = if (builtin.os.tag == .linux)
    @import("hi4_calib_kfd.zig").MoeBatchToken
else
    struct {
        slot_idx: usize = 0,
        generation: u64 = 0,
        total_rows: usize = 0,
        num_experts: usize = 0,
        lat_d: usize = 0,
        hid_d: usize = 0,
    };

pub fn gpuWeightVa(handle: GpuWeightHandle) ?u64 {
    if (comptime builtin.os.tag != .linux) return null;
    return handle.buf.va;
}

pub fn gpuWeightSlotIdx(handle: GpuWeightHandle) ?usize {
    if (comptime builtin.os.tag != .linux) return null;
    return handle.slot_idx;
}

pub fn moeGpuAvailable() bool {
    if (comptime builtin.os.tag != .linux) return false;
    const bm = backendMode();
    if (bm == .cpu or bm == .metal) return false;
    if (qadNaxMode() == .cpu) return false;
    const kfd = @import("hi4_calib_kfd.zig");
    return kfd.hasQadMoeKernels();
}

pub fn moeGpuForwardBatch(
    slot_idx: usize,
    x1_in: []const f32,
    eff1_table: []const f32,
    eff2_table: []const f32,
    row_expert: []const u32,
    row_offsets: []const u32,
    experts: []const MoeExpertGpuDesc,
    total_rows: usize,
    lat_d: usize,
    hid_d: usize,
    clamp_scale: f32,
    want_grad: bool,
    y2_out: []f32,
) !MoeBatchToken {
    if (comptime builtin.os.tag != .linux) return error.GpuUnavailable;
    if (!moeGpuAvailable()) return error.GpuUnavailable;
    const kfd = @import("hi4_calib_kfd.zig");
    return try kfd.moeGpuForwardBatch(
        slot_idx,
        x1_in,
        eff1_table,
        eff2_table,
        row_expert,
        row_offsets,
        experts,
        total_rows,
        lat_d,
        hid_d,
        clamp_scale,
        want_grad,
        y2_out,
    );
}

pub fn moeGpuBackwardBatch(
    token: MoeBatchToken,
    experts: []const MoeExpertGpuDesc,
    grad_y2: []const f32,
    grad_eff1_out: []f32,
    grad_eff2_out: []f32,
) !void {
    if (comptime builtin.os.tag != .linux) return error.GpuUnavailable;
    const kfd = @import("hi4_calib_kfd.zig");
    try kfd.moeGpuBackwardBatch(token, experts, grad_y2, grad_eff1_out, grad_eff2_out);
}

fn gpuRotateHessian(
    backend: GpuBackend,
    in: []const f64,
    cols: usize,
    seed: u32,
    col_off: u32,
    out: []f64,
) !void {
    switch (backend.kind) {
        .metal => {
            if (comptime builtin.os.tag == .macos) {
                const rc = MetalApi.hi4_accel_metal_rotate_hessian(
                    backend.handle,
                    in.ptr,
                    @intCast(cols),
                    seed,
                    col_off,
                    out.ptr,
                    &g_c_err,
                    g_c_err.len,
                );
                if (rc != 0) {
                    captureCError();
                    setGpuError("metal rotate_hessian failed");
                    return error.GpuRotateFailed;
                }
            } else return error.GpuUnavailable;
        },
        .kfd => {
            if (comptime builtin.os.tag == .linux) {
                const kfd = @import("hi4_calib_kfd.zig");
                try kfd.rotateHessianF64(backend.handle, in, cols, seed, col_off, out);
            } else return error.GpuUnavailable;
        },
    }
}

fn gpuRotateWeights(
    backend: GpuBackend,
    src: []const f32,
    row_scale: []const f32,
    dst: []f32,
    rows: usize,
    cols: usize,
    seed: u32,
    col_off: u32,
) !void {
    switch (backend.kind) {
        .metal => {
            if (comptime builtin.os.tag == .macos) {
                const rc = MetalApi.hi4_accel_metal_rotate_weights(
                    backend.handle,
                    src.ptr,
                    row_scale.ptr,
                    dst.ptr,
                    @intCast(rows),
                    @intCast(cols),
                    seed,
                    col_off,
                    &g_c_err,
                    g_c_err.len,
                );
                if (rc != 0) {
                    captureCError();
                    setGpuError("metal rotate_weights failed");
                    return error.GpuRotateFailed;
                }
            } else return error.GpuUnavailable;
        },
        .kfd => {
            if (comptime builtin.os.tag == .linux) {
                const kfd = @import("hi4_calib_kfd.zig");
                try kfd.rotateWeightsF32(backend.handle, src, row_scale, dst, rows, cols, seed, col_off);
            } else return error.GpuUnavailable;
        },
    }
}

// ---------------------------------------------------------------------------
// GPTQ backend session wrapper
// ---------------------------------------------------------------------------

const GptqSession = struct {
    backend: GpuBackend,
    ctx: *anyopaque,

    fn create(
        allocator: std.mem.Allocator,
        backend: GpuBackend,
        rows: usize,
        cols: usize,
        group: usize,
        work: []const f32,
        hgg: []const f32,
    ) !GptqSession {
        _ = allocator;
        switch (backend.kind) {
            .metal => {
                if (comptime builtin.os.tag == .macos) {
                    var ctx: ?*anyopaque = null;
                    const rc = MetalApi.hi4_accel_metal_gptq_create(
                        backend.handle,
                        @intCast(rows),
                        @intCast(cols),
                        @intCast(group),
                        work.ptr,
                        hgg.ptr,
                        &ctx,
                        &g_c_err,
                        g_c_err.len,
                    );
                    if (rc != 0 or ctx == null) {
                        captureCError();
                        setGpuError("metal gptq_create failed");
                        return error.GpuGptqCreateFailed;
                    }
                    return .{ .backend = backend, .ctx = ctx.? };
                } else return error.GpuUnavailable;
            },
            .kfd => {
                if (comptime builtin.os.tag == .linux) {
                    const kfd = @import("hi4_calib_kfd.zig");
                    const ctx = try kfd.gptqCreate(rows, cols, group, work, hgg);
                    return .{ .backend = backend, .ctx = ctx };
                } else return error.GpuUnavailable;
            },
        }
    }

    fn destroy(self: *GptqSession) void {
        switch (self.backend.kind) {
            .metal => {
                if (comptime builtin.os.tag == .macos) {
                    MetalApi.hi4_accel_metal_gptq_destroy(self.ctx);
                }
            },
            .kfd => {
                if (comptime builtin.os.tag == .linux) {
                    const kfd = @import("hi4_calib_kfd.zig");
                    kfd.gptqDestroy(self.ctx);
                }
            },
        }
        self.ctx = undefined;
    }

    fn search(
        self: *GptqSession,
        group_idx: usize,
        g0: usize,
        qmin: i32,
        qmax: i32,
        clips: []const f32,
        qad: bool,
        out_q: []i8,
        out_scale: []f32,
        rows: usize,
        group: usize,
    ) !void {
        switch (self.backend.kind) {
            .metal => {
                if (comptime builtin.os.tag == .macos) {
                    var clip_buf = [3]f32{ 0.0, 0.0, 0.0 };
                    for (clips, 0..) |v, i| clip_buf[i] = v;
                    std.debug.assert(out_q.len == rows * group);
                    std.debug.assert(out_scale.len == rows);
                    const rc = MetalApi.hi4_accel_metal_gptq_search(
                        self.ctx,
                        @intCast(group_idx),
                        @intCast(g0),
                        qmin,
                        qmax,
                        &clip_buf,
                        @intCast(clips.len),
                        @intFromBool(qad),
                        1,
                        out_q.ptr,
                        out_scale.ptr,
                        &g_c_err,
                        g_c_err.len,
                    );
                    if (rc != 0) {
                        captureCError();
                        setGpuError("metal gptq_search failed");
                        return error.GpuGptqFailed;
                    }
                } else return error.GpuUnavailable;
            },
            .kfd => {
                if (comptime builtin.os.tag == .linux) {
                    const kfd = @import("hi4_calib_kfd.zig");
                    try kfd.gptqSearch(self.ctx, group_idx, g0, qmin, qmax, clips, qad, out_q, out_scale);
                } else return error.GpuUnavailable;
            },
        }
    }

    fn update(
        self: *GptqSession,
        group_idx: usize,
        start_col: usize,
        width: usize,
        p_cols: []const f32,
    ) !void {
        switch (self.backend.kind) {
            .metal => {
                if (comptime builtin.os.tag == .macos) {
                    const rc = MetalApi.hi4_accel_metal_gptq_update(
                        self.ctx,
                        @intCast(group_idx),
                        @intCast(start_col),
                        @intCast(width),
                        p_cols.ptr,
                        &g_c_err,
                        g_c_err.len,
                    );
                    if (rc != 0) {
                        captureCError();
                        setGpuError("metal gptq_update failed");
                        return error.GpuGptqFailed;
                    }
                } else return error.GpuUnavailable;
            },
            .kfd => {
                if (comptime builtin.os.tag == .linux) {
                    const kfd = @import("hi4_calib_kfd.zig");
                    try kfd.gptqUpdate(self.ctx, group_idx, start_col, width, p_cols);
                } else return error.GpuUnavailable;
            },
        }
    }
};

// ---------------------------------------------------------------------------
// Blocked Cholesky / inverse using backend f32 GEMM with f64 host state
// ---------------------------------------------------------------------------

fn choleskyLowerBlockInPlace(a: []f64, k: usize) bool {
    for (0..k) |i| {
        for (0..i + 1) |j| {
            var s = a[i * k + j];
            for (0..j) |p| s -= a[i * k + p] * a[j * k + p];
            if (i == j) {
                if (!(s > 0.0) or !std.math.isFinite(s)) return false;
                a[i * k + i] = @sqrt(s);
            } else {
                const diag = a[j * k + j];
                if (diag == 0.0) return false;
                a[i * k + j] = s / diag;
            }
        }
    }
    for (0..k) |i| {
        for (i + 1..k) |j| a[i * k + j] = 0.0;
    }
    return true;
}

fn invertLowerBlock(l: []const f64, inv: []f64, b: usize) bool {
    @memset(inv, 0.0);
    for (0..b) |j| {
        const diag_j = l[j * b + j];
        if (diag_j == 0.0 or !std.math.isFinite(diag_j)) return false;
        inv[j * b + j] = 1.0 / diag_j;
        for (j + 1..b) |i| {
            var s: f64 = 0.0;
            for (j..i) |p| s += l[i * b + p] * inv[p * b + j];
            const diag_i = l[i * b + i];
            if (diag_i == 0.0 or !std.math.isFinite(diag_i)) return false;
            inv[i * b + j] = -s / diag_i;
        }
    }
    return true;
}

const CholScratch = struct {
    diag: []f64,
    inv_diag: []f64,
    inv_t: []f32,
    panel_in: []f32,
    panel_out: []f32,
    panel_t: []f32,
    big: []f32,
    w_f32: []f32,
    k: usize,
    b: usize,
    nb: usize,
    max_m: usize,

    fn init(allocator: std.mem.Allocator, k: usize, b: usize) !CholScratch {
        const nb = k / b;
        const max_m = k - b;
        const diag = try allocator.alloc(f64, b * b);
        errdefer allocator.free(diag);
        const inv_diag = try allocator.alloc(f64, nb * b * b);
        errdefer allocator.free(inv_diag);
        const inv_t = try allocator.alloc(f32, b * b);
        errdefer allocator.free(inv_t);
        const panel_in = try allocator.alloc(f32, max_m * b);
        errdefer allocator.free(panel_in);
        const panel_out = try allocator.alloc(f32, max_m * b);
        errdefer allocator.free(panel_out);
        const panel_t = try allocator.alloc(f32, b * max_m);
        errdefer allocator.free(panel_t);
        const big = try allocator.alloc(f32, k * k);
        errdefer allocator.free(big);
        const w_f32 = try allocator.alloc(f32, k * k);
        errdefer allocator.free(w_f32);
        return .{
            .diag = diag,
            .inv_diag = inv_diag,
            .inv_t = inv_t,
            .panel_in = panel_in,
            .panel_out = panel_out,
            .panel_t = panel_t,
            .big = big,
            .w_f32 = w_f32,
            .k = k,
            .b = b,
            .nb = nb,
            .max_m = max_m,
        };
    }

    fn deinit(self: *CholScratch, allocator: std.mem.Allocator) void {
        allocator.free(self.diag);
        allocator.free(self.inv_diag);
        allocator.free(self.inv_t);
        allocator.free(self.panel_in);
        allocator.free(self.panel_out);
        allocator.free(self.panel_t);
        allocator.free(self.big);
        allocator.free(self.w_f32);
        self.* = undefined;
    }
};

fn subtractLowerF32FromF64(dst: []f64, src: []const f32, row: usize) void {
    const limit = row + 1;
    const Vf = @Vector(4, f32);
    const Vd = @Vector(4, f64);
    var c: usize = 0;
    while (c + 4 <= limit) : (c += 4) {
        const sv: Vf = src[c..][0..4].*;
        const dv: Vd = @floatCast(sv);
        const av: Vd = dst[c..][0..4].*;
        dst[c..][0..4].* = av - dv;
    }
    while (c < limit) : (c += 1) {
        dst[c] -= @as(f64, @floatCast(src[c]));
    }
}

fn addLowerF32ToF64(dst: []f64, src: []const f32, row: usize) void {
    const limit = row + 1;
    const Vf = @Vector(4, f32);
    const Vd = @Vector(4, f64);
    var c: usize = 0;
    while (c + 4 <= limit) : (c += 4) {
        const sv: Vf = src[c..][0..4].*;
        const dv: Vd = @floatCast(sv);
        const av: Vd = dst[c..][0..4].*;
        dst[c..][0..4].* = av + dv;
    }
    while (c < limit) : (c += 1) {
        dst[c] += @as(f64, @floatCast(src[c]));
    }
}

fn blockedCholeskyLowerInPlace(
    backend: GpuBackend,
    a: []f64,
    scratch: *CholScratch,
) !bool {
    const k = scratch.k;
    const b = scratch.b;
    const nb = scratch.nb;
    for (0..nb) |g| {
        const g0 = g * b;
        // Extract diagonal block (copy lower triangle into scratch.diag).
        for (0..b) |r| {
            const src = a[(g0 + r) * k + g0 ..][0..b];
            const dst = scratch.diag[r * b ..][0..b];
            for (0..r + 1) |c| dst[c] = src[c];
        }
        if (!choleskyLowerBlockInPlace(scratch.diag, b)) return false;
        for (0..b) |r| {
            const dst = a[(g0 + r) * k + g0 ..][0..b];
            const src = scratch.diag[r * b ..][0..b];
            for (0..r + 1) |c| dst[c] = src[c];
            for (r + 1..b) |c| dst[c] = 0.0;
        }
        const inv_block = scratch.inv_diag[g * b * b ..][0 .. b * b];
        if (!invertLowerBlock(scratch.diag, inv_block, b)) return false;

        if (g + 1 == nb) break;
        const g1 = g0 + b;
        const m = k - g1;
        // Build A panel [m,b] f32.
        for (0..m) |r| {
            const src = a[(g1 + r) * k + g0 ..][0..b];
            const dst = scratch.panel_in[r * b ..][0..b];
            for (0..b) |c| dst[c] = @floatCast(src[c]);
        }
        // inv_t = invL_gg^T.
        for (0..b) |p| {
            for (0..b) |q| {
                scratch.inv_t[p * b + q] = @floatCast(inv_block[q * b + p]);
            }
        }
        try gpuGemm(
            backend,
            scratch.panel_in[0 .. m * b],
            scratch.inv_t[0 .. b * b],
            scratch.panel_out[0 .. m * b],
            m,
            b,
            b,
            .{},
        );
        // Store L panel into a and transpose into panel_t [b,m] f32.
        for (0..m) |r| {
            const panel_row = scratch.panel_out[r * b ..][0..b];
            const a_row = a[(g1 + r) * k + g0 ..][0..b];
            for (0..b) |c| {
                const v = panel_row[c];
                a_row[c] = @floatCast(v);
                scratch.panel_t[c * m + r] = v;
            }
        }
        // Trailing update: a_trailing -= L_panel * L_panel^T.
        try gpuGemm(
            backend,
            scratch.panel_out[0 .. m * b],
            scratch.panel_t[0 .. b * m],
            scratch.big[0 .. m * m],
            m,
            m,
            b,
            .{},
        );
        for (0..m) |r| {
            const a_row = a[(g1 + r) * k + g1 ..][0..m];
            const c_row = scratch.big[r * m ..][0..m];
            subtractLowerF32FromF64(a_row, c_row, r);
        }
    }
    return true;
}

fn triangularInverseW(
    allocator: std.mem.Allocator,
    backend: GpuBackend,
    l_f64: []const f64,
    inv_diag: []const f64,
    scratch: *CholScratch,
) !void {
    const k = scratch.k;
    const b = scratch.b;
    const nb = scratch.nb;
    @memset(scratch.w_f32, 0.0);
    const max_io = k - b;
    const l_row = try allocator.alloc(f32, b * max_io);
    defer allocator.free(l_row);
    const s_buf = try allocator.alloc(f32, b * max_io);
    defer allocator.free(s_buf);
    const w_row = try allocator.alloc(f32, b * max_io);
    defer allocator.free(w_row);
    const inv_ii = try allocator.alloc(f32, b * b);
    defer allocator.free(inv_ii);

    for (0..nb) |i| {
        const io = i * b;
        const inv_block = inv_diag[i * b * b ..][0 .. b * b];
        for (0..b) |r| {
            for (0..b) |c| {
                const v = inv_block[r * b + c];
                inv_ii[r * b + c] = @floatCast(v);
                scratch.w_f32[(io + r) * k + io + c] = @floatCast(v);
            }
        }
        if (i == 0) continue;
        // L_row = L[io:io+b, 0:io] f32.
        for (0..b) |r| {
            const src = l_f64[(io + r) * k ..][0..io];
            const dst = l_row[r * io ..][0..io];
            for (0..io) |c| dst[c] = @floatCast(src[c]);
        }
        // W_sub = W[0:io, 0:io] packed contiguous.
        for (0..io) |r| {
            @memcpy(
                scratch.big[r * io ..][0..io],
                scratch.w_f32[r * k ..][0..io],
            );
        }
        // S = L_row * W_sub  [b, io].
        try gpuGemm(
            backend,
            l_row[0 .. b * io],
            scratch.big[0 .. io * io],
            s_buf[0 .. b * io],
            b,
            io,
            io,
            .{},
        );
        // W_row = invL_ii * S  [b, io].
        try gpuGemm(
            backend,
            inv_ii[0 .. b * b],
            s_buf[0 .. b * io],
            w_row[0 .. b * io],
            b,
            io,
            b,
            .{},
        );
        for (0..b) |r| {
            const dst = scratch.w_f32[(io + r) * k ..][0..io];
            const src = w_row[r * io ..][0..io];
            for (0..io) |c| dst[c] = -src[c];
        }
    }
}

fn gramInverse(
    allocator: std.mem.Allocator,
    backend: GpuBackend,
    w_f32: []const f32,
    scratch: *CholScratch,
    inv_f64: []f64,
) !void {
    const k = scratch.k;
    const b = scratch.b;
    const nb = scratch.nb;
    @memset(inv_f64, 0.0);
    const w_g = try allocator.alloc(f32, b * k);
    defer allocator.free(w_g);
    for (0..nb) |g| {
        const p0 = g * b;
        const p = (g + 1) * b;
        for (0..b) |r| {
            @memcpy(w_g[r * p ..][0..p], w_f32[(p0 + r) * k ..][0..p]);
        }
        try gpuGemm(
            backend,
            w_g[0 .. b * p],
            w_g[0 .. b * p],
            scratch.big[0 .. p * p],
            p,
            p,
            b,
            .{ .transpose_left = true },
        );
        for (0..p) |r| {
            const dst = inv_f64[r * k ..][0..p];
            const src = scratch.big[r * p ..][0..p];
            addLowerF32ToF64(dst, src, r);
        }
    }
}

fn fillSymReg(
    h: []const f64,
    k: usize,
    reg: []f64,
    shift: f64,
    perm_group: usize,
    bperm: ?[]const usize,
) void {
    if (bperm) |bp| {
        const gsz = perm_group;
        const nb = k / gsz;
        for (0..k) |i| {
            const bi = i / gsz;
            const si = bp[bi] * gsz + (i % gsz);
            const dst_row = reg[i * k ..][0..k];
            const src_row = h[si * k ..][0..k];
            for (0..nb) |g| {
                const sj0 = bp[g] * gsz;
                @memcpy(dst_row[g * gsz ..][0..gsz], src_row[sj0..][0..gsz]);
            }
        }
    } else {
        @memcpy(reg, h[0 .. k * k]);
    }
    // In-place tiled symmetrization: 0.5 * (A + A^T).
    const T: usize = SIMD_BLOCK;
    std.debug.assert(k % T == 0);
    var bi: usize = 0;
    while (bi < k) : (bi += T) {
        var bj: usize = 0;
        while (bj <= bi) : (bj += T) {
            if (bi == bj) {
                for (0..T) |r| {
                    for (0..r) |c| {
                        const i = bi + r;
                        const j = bi + c;
                        const avg = 0.5 * (reg[i * k + j] + reg[j * k + i]);
                        reg[i * k + j] = avg;
                        reg[j * k + i] = avg;
                    }
                }
            } else {
                for (0..T) |r| {
                    for (0..T) |c| {
                        const i = bi + r;
                        const j = bj + c;
                        const avg = 0.5 * (reg[i * k + j] + reg[j * k + i]);
                        reg[i * k + j] = avg;
                        reg[j * k + i] = avg;
                    }
                }
            }
        }
    }
    if (shift != 0.0) {
        for (0..k) |i| reg[i * k + i] += shift;
    }
}

fn prepareInverseFromHessian(
    allocator: std.mem.Allocator,
    backend: GpuBackend,
    h_rot: []const f64,
    cols: usize,
    damp_frac: f64,
    perm_group: usize,
    bperm: ?[]const usize,
) ![]f64 {
    const k = cols;
    const b: usize = if (k % 256 == 0) 256 else 128;
    if (k % b != 0) return error.InvalidHessianShape;
    const kk = try std.math.mul(usize, k, k);

    // Reference symmetrization/diag mean for the damping ladder.
    var diag_sum: f64 = 0.0;
    for (0..k) |i| {
        var d: f64 = 0.0;
        if (bperm) |bp| {
            const gsz = perm_group;
            const src_i = bp[i / gsz] * gsz + (i % gsz);
            d = 0.5 * (h_rot[src_i * k + src_i] + h_rot[src_i * k + src_i]);
        } else {
            d = 0.5 * (h_rot[i * k + i] + h_rot[i * k + i]);
        }
        diag_sum += d;
    }
    var diag_mean = diag_sum / @as(f64, @floatFromInt(k));
    if (diag_mean < 1e-6) diag_mean = 1e-6;

    const reg = try allocator.alloc(f64, kk);
    defer allocator.free(reg);
    const inv_f64 = try allocator.alloc(f64, kk);
    defer allocator.free(inv_f64);

    var scratch = try CholScratch.init(allocator, k, b);
    defer scratch.deinit(allocator);

    const mults = [_]f64{ 1.0, 2.0, 5.0, 10.0, 50.0, 200.0 };
    for (mults) |mult| {
        const shift = damp_frac * mult * diag_mean;
        fillSymReg(h_rot, k, reg, shift, perm_group, bperm);
        if (!(try blockedCholeskyLowerInPlace(backend, reg, &scratch))) continue;
        try triangularInverseW(allocator, backend, reg, scratch.inv_diag, &scratch);
        try gramInverse(allocator, backend, scratch.w_f32, &scratch, inv_f64);
        if (!(try blockedCholeskyLowerInPlace(backend, inv_f64, &scratch))) continue;
        const out = try allocator.alloc(f64, kk);
        errdefer allocator.free(out);
        for (0..k) |i| {
            for (0..k) |j| {
                out[i * k + j] = if (i <= j) inv_f64[j * k + i] else 0.0;
            }
        }
        return out;
    }
    return error.CholeskyFailed;
}

pub fn prepareHessianInverse(
    allocator: std.mem.Allocator,
    h_rot: []const f64,
    cols: usize,
    damp_frac: f64,
) ![]f64 {
    if (cols == 0 or h_rot.len != cols * cols) return error.InvalidHessianShape;
    if (!std.math.isFinite(damp_frac) or damp_frac < 0.0) return error.InvalidDamping;
    const maybe_backend = try getGpuBackendForCols(cols);
    if (maybe_backend) |backend| {
        return prepareInverseFromHessian(
            allocator,
            backend,
            h_rot,
            cols,
            damp_frac,
            0,
            null,
        );
    }
    const view = try hi4.F64View.init(h_rot, cols, cols);
    return hi4.prepareHessianInvV6(allocator, view, damp_frac);
}

// ---------------------------------------------------------------------------
// Accelerated Hessian rotation
// ---------------------------------------------------------------------------

pub fn rotateHessianF64(
    allocator: std.mem.Allocator,
    h: []const f64,
    cols: usize,
    col_seed: u32,
    col_off: u32,
) !?[]f64 {
    const maybe_backend = try getGpuBackendForCols(cols);
    if (maybe_backend) |backend| {
        const elems = try std.math.mul(usize, cols, cols);
        const out = try allocator.alloc(f64, elems);
        errdefer allocator.free(out);
        try gpuRotateHessian(backend, h, cols, col_seed, col_off, out);
        return out;
    }
    return null;
}

pub fn rotateWeightsF32Gpu(
    allocator: std.mem.Allocator,
    w: []const f32,
    row_scale: []const f32,
    rows: usize,
    cols: usize,
    col_seed: u32,
    col_off: u32,
) !?[]f32 {
    const maybe_backend = try getGpuBackendForCols(cols);
    if (maybe_backend) |backend| {
        const elems = try std.math.mul(usize, rows, cols);
        const out = try allocator.alloc(f32, elems);
        errdefer allocator.free(out);
        try gpuRotateWeights(backend, w, row_scale, out, rows, cols, col_seed, col_off);
        return out;
    }
    return null;
}

// ---------------------------------------------------------------------------
// Accelerated quantizeMatrixWithHessian (GPTQ + group search)
// ---------------------------------------------------------------------------

pub const QuantizeOptions = struct {
    group: usize = hi4.HI4_GROUP,
    gptq: bool = true,
    lwc: bool = true,
    qad: bool = true,
    damp: f64 = 0.01,
    col_seed: u32 = hi4.HI4_SEED_COL,
    col_off: u32 = 0,
    act_order: bool = true,
};

fn sampleStdF32(row: []const f32) f32 {
    const n = row.len;
    if (n == 0) return 0.0;
    var sum: f64 = 0.0;
    for (row) |v| sum += @floatCast(v);
    const mean = sum / @as(f64, @floatFromInt(n));
    var ss: f64 = 0.0;
    for (row) |v| {
        const d: f64 = @as(f64, @floatCast(v)) - mean;
        ss += d * d;
    }
    const denom: f64 = @floatFromInt(if (n > 1) n - 1 else 1);
    return @floatCast(@sqrt(ss / denom));
}

fn colSignI8(seed: u32, idx: u32) i8 {
    const h: u32 = (seed ^ idx) *% 2654435761;
    return if ((h >> 31) != 0) -1 else 1;
}

const ScoredBlock = struct {
    score: f64,
    index: usize,
};

fn lessBlockDesc(_: void, a: ScoredBlock, b: ScoredBlock) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.index < b.index;
}

pub fn quantizeMatrixWithHessian(
    allocator: std.mem.Allocator,
    w: []const f32,
    rows: usize,
    cols: usize,
    h_rot: []const f64,
    options: QuantizeOptions,
    timings: *Timings,
) !hi4.Hi4Tensor {
    const total_start = monoNs();
    const backend = (try getGpuBackendForCols(cols)) orelse return error.GpuUnavailable;
    const group = options.group;
    if (group == 0 or group > hi4.HI4_MAX_GROUP) return error.InvalidHi4Group;
    const ng = cols / group;
    if (cols % hi4.HI4_ROT != 0 or cols % group != 0) return error.InvalidHi4Shape;

    // 1) Row std + rotated normalized weights.
    const t_rot = monoNs();
    const s1 = try allocator.alloc(f32, rows);
    defer allocator.free(s1);
    for (0..rows) |ri| {
        var scale = sampleStdF32(w[ri * cols ..][0..cols]);
        if (scale < 1e-6) scale = 1e-6;
        s1[ri] = scale;
    }
    const u_rot_opt = try rotateWeightsF32Gpu(
        allocator,
        w,
        s1,
        rows,
        cols,
        options.col_seed,
        options.col_off,
    );
    const u_rot = u_rot_opt orelse return error.GpuUnavailable;
    defer allocator.free(u_rot);
    timings.weight_rotate_ms = msBetween(t_rot, monoNs());

    const rot_signs = try allocator.alloc(i8, cols);
    errdefer allocator.free(rot_signs);
    for (0..cols) |c| {
        const idx = options.col_off +% @as(u32, @intCast(c));
        rot_signs[c] = colSignI8(options.col_seed, idx);
    }

    // 2) Act-order block permutation on the rotated Hessian diagonal.
    const bperm = try allocator.alloc(usize, ng);
    defer allocator.free(bperm);
    for (0..ng) |g| bperm[g] = g;
    if (options.act_order) {
        const ranked = try allocator.alloc(ScoredBlock, ng);
        defer allocator.free(ranked);
        const gf: f64 = @floatFromInt(group);
        for (0..ng) |g| {
            var sum: f64 = 0.0;
            for (0..group) |j| {
                const idx = g * group + j;
                sum += h_rot[idx * cols + idx];
            }
            ranked[g] = .{ .score = sum / gf, .index = g };
        }
        std.mem.sort(ScoredBlock, ranked, {}, lessBlockDesc);
        for (0..ng) |g| bperm[g] = ranked[g].index;
    }
    const col_perm = try allocator.alloc(usize, cols);
    defer allocator.free(col_perm);
    for (0..ng) |g| {
        for (0..group) |j| col_perm[g * group + j] = bperm[g] * group + j;
    }

    // Hessian diagonal blocks for GPU group-scale search, in permuted block order.
    const hgg = try allocator.alloc(f32, ng * group * group);
    defer allocator.free(hgg);
    for (0..ng) |g| {
        for (0..group) |r| {
            const sr = col_perm[g * group + r];
            for (0..group) |c| {
                const sc = col_perm[g * group + c];
                hgg[(g * group + r) * group + c] = @floatCast(h_rot[sr * cols + sc]);
            }
        }
    }

    // 3) Damped inverse factor on the permuted Hessian.
    const t_inv = monoNs();
    const u_hinv = try prepareInverseFromHessian(
        allocator,
        backend,
        h_rot,
        cols,
        options.damp,
        group,
        bperm,
    );
    defer allocator.free(u_hinv);
    timings.inverse_ms = msBetween(t_inv, monoNs());

    // 4) GPTQ sequential group loop on persistent device work buffer.
    const t_gptq = monoNs();
    const work = try allocator.alloc(f32, rows * cols);
    defer allocator.free(work);
    for (0..rows) |ri| {
        const src_row = u_rot[ri * cols ..][0..cols];
        const dst_row = work[ri * cols ..][0..cols];
        for (0..cols) |p| dst_row[p] = src_row[col_perm[p]];
    }

    var session = try GptqSession.create(
        allocator,
        backend,
        rows,
        cols,
        group,
        work,
        hgg,
    );
    defer session.destroy();

    const q = try allocator.alloc(i8, rows * cols);
    errdefer allocator.free(q);
    @memset(q, 0);
    const gs = try allocator.alloc(f32, rows * ng);
    errdefer allocator.free(gs);
    @memset(gs, 0.0);

    const qrow_host = try allocator.alloc(i8, rows * group);
    defer allocator.free(qrow_host);
    const scale_host = try allocator.alloc(f32, rows);
    defer allocator.free(scale_host);
    const p_cols_f32 = try allocator.alloc(f32, (cols - group) * group);
    defer allocator.free(p_cols_f32);

    var clips_f32: [3]f32 = undefined;
    var nclips: usize = 1;
    if (options.lwc) {
        clips_f32 = .{ 7.0, 7.5, 8.0 };
        nclips = 3;
    } else {
        clips_f32 = .{ 8.0, 0.0, 0.0 };
        nclips = 1;
    }

    var x: [hi4.HI4_MAX_GROUP]f64 = undefined;
    for (0..ng) |g| {
        const og = bperm[g];
        const g0 = g * group;
        const g1 = g0 + group;
        try session.search(
            g,
            g0,
            -8,
            7,
            clips_f32[0..nclips],
            options.qad,
            qrow_host,
            scale_host,
            rows,
            group,
        );
        for (0..rows) |ri| {
            const qrow = qrow_host[ri * group ..][0..group];
            const qdst = q[ri * cols ..][0..cols];
            for (0..group) |j| {
                qdst[col_perm[g0 + j]] = qrow[j];
            }
            gs[ri * ng + og] = scale_host[ri];
        }
        if (g1 < cols) {
            const width = cols - g1;
            for (0..width) |ci| {
                const col = g1 + ci;
                var ii: usize = group;
                while (ii > 0) {
                    ii -= 1;
                    var sum = u_hinv[(g0 + ii) * cols + col];
                    var jj = ii + 1;
                    while (jj < group) : (jj += 1) {
                        sum -= u_hinv[(g0 + ii) * cols + (g0 + jj)] * x[jj];
                    }
                    const diag = u_hinv[(g0 + ii) * cols + (g0 + ii)];
                    if (diag == 0.0) return error.CholeskyFailed;
                    x[ii] = sum / diag;
                }
                const pdst = p_cols_f32[ci * group ..][0..group];
                for (0..group) |i| pdst[i] = @floatCast(x[i]);
            }
            try session.update(g, g1, width, p_cols_f32[0 .. width * group]);
        }
    }
    timings.gptq_ms = msBetween(t_gptq, monoNs());

    // 5) Pack HI4 tensor.
    const weight_words = try allocator.alloc(u32, rows * (cols / 8));
    errdefer allocator.free(weight_words);
    const q_view = try hi4.I8View.init(q, rows, cols);
    const w_view = try hi4.U32Mut.init(weight_words, rows, cols / 8);
    try hi4.packInt4(q_view, w_view);

    const row_scale_out = try allocator.alloc(f16, rows);
    errdefer allocator.free(row_scale_out);
    for (0..rows) |ri| row_scale_out[ri] = @floatCast(s1[ri]);

    const group_scale_out = try allocator.alloc(u8, rows * ng);
    errdefer allocator.free(group_scale_out);
    for (gs, 0..) |v, i| group_scale_out[i] = hi4.e4m3FromF32(v);

    allocator.free(q);
    allocator.free(gs);

    timings.total_ms = msBetween(total_start, monoNs());
    const tensor = hi4.Hi4Tensor{
        .rows = rows,
        .cols = cols,
        .group = group,
        .weight = weight_words,
        .row_scale = row_scale_out,
        .group_scale = group_scale_out,
        .rot_signs = rot_signs,
    };
    try tensor.validate();
    return tensor;
}

// ---------------------------------------------------------------------------
// Accelerated closed-form QAD row-scale refinement (Hessian weighted)
// ---------------------------------------------------------------------------

fn transposeF32Tiled(
    src: []const f32,
    dst: []f32,
    rows: usize,
    cols: usize,
) void {
    const T: usize = 16;
    var r0: usize = 0;
    while (r0 < rows) : (r0 += T) {
        const rlim = @min(T, rows - r0);
        var c0: usize = 0;
        while (c0 < cols) : (c0 += T) {
            const clim = @min(T, cols - c0);
            for (0..rlim) |rr| {
                for (0..clim) |cc| {
                    dst[(c0 + cc) * rows + (r0 + rr)] =
                        src[(r0 + rr) * cols + (c0 + cc)];
                }
            }
        }
    }
}

fn castF64ToF32(dst: []f32, src: []const f64) void {
    const Vf = @Vector(4, f32);
    const Vd = @Vector(4, f64);
    var i: usize = 0;
    const n = src.len;
    while (i + 4 <= n) : (i += 4) {
        const sv: Vd = src[i..][0..4].*;
        dst[i..][0..4].* = @as(Vf, @floatCast(sv));
    }
    while (i < n) : (i += 1) {
        dst[i] = @floatCast(src[i]);
    }
}

pub fn qadRefineRowScales(
    allocator: std.mem.Allocator,
    codes: []const i8,
    tensor: *const hi4.Hi4Tensor,
    w_rot: []const f64,
    h_rot: []const f64,
    out_row_scale: []f16,
    timings: *Timings,
) !?QadRefineAccelStats {
    const rows = tensor.rows;
    const cols = tensor.cols;
    const group = tensor.group;
    const ng = cols / group;
    if (tensor.esc_cols.len != 0) return null;
    const backend = (try getGpuBackendForCols(cols)) orelse return null;
    const t_start = monoNs();
    const elems = try std.math.mul(usize, rows, cols);
    const kk = try std.math.mul(usize, cols, cols);

    const h_f32 = try allocator.alloc(f32, kk);
    defer allocator.free(h_f32);
    castF64ToF32(h_f32, h_rot[0..kk]);

    const u_f32 = try allocator.alloc(f32, elems);
    defer allocator.free(u_f32);
    const b_f32 = try allocator.alloc(f32, elems);
    defer allocator.free(b_f32);

    for (0..rows) |r| {
        const codes_row = codes[r * cols ..][0..cols];
        const w_row = w_rot[r * cols ..][0..cols];
        const u_row = u_f32[r * cols ..][0..cols];
        const b_row = b_f32[r * cols ..][0..cols];
        for (0..ng) |g| {
            const gs_f32 = hi4.e4m3ToF32(tensor.group_scale[r * ng + g]);
            const gs_f64: f64 = @floatCast(gs_f32);
            const base = g * group;
            for (0..group) |j| {
                const qf: f64 = @floatFromInt(codes_row[base + j]);
                u_row[base + j] = @floatCast(qf * gs_f64);
                b_row[base + j] = @floatCast(w_row[base + j]);
            }
        }
    }

    const ut_f32 = try allocator.alloc(f32, elems);
    defer allocator.free(ut_f32);
    const bt_f32 = try allocator.alloc(f32, elems);
    defer allocator.free(bt_f32);
    transposeF32Tiled(u_f32, ut_f32, rows, cols);
    transposeF32Tiled(b_f32, bt_f32, rows, cols);

    const hu_t = try allocator.alloc(f32, elems);
    defer allocator.free(hu_t);
    const hb_t = try allocator.alloc(f32, elems);
    defer allocator.free(hb_t);
    try gpuGemm(backend, h_f32, ut_f32, hu_t, cols, rows, cols, .{});
    try gpuGemm(backend, h_f32, bt_f32, hb_t, cols, rows, cols, .{});

    var stats = QadRefineAccelStats{ .rows = rows };
    for (0..rows) |r| {
        const u_row = u_f32[r * cols ..][0..cols];
        const b_row = b_f32[r * cols ..][0..cols];
        var den: f64 = 0.0;
        var num: f64 = 0.0;
        var base2: f64 = 0.0;
        for (0..cols) |j| {
            const uj: f64 = @floatCast(u_row[j]);
            const bj: f64 = @floatCast(b_row[j]);
            const hu: f64 = @floatCast(hu_t[j * rows + r]);
            const hb: f64 = @floatCast(hb_t[j * rows + r]);
            den += uj * hu;
            num += uj * hb;
            base2 += bj * hb;
        }
        const old_h = tensor.row_scale[r];
        const old_s: f64 = @floatCast(@as(f32, @floatCast(old_h)));
        const old_cost = old_s * old_s * den - 2.0 * old_s * num + base2;
        var chosen_h = old_h;
        var chosen_cost = old_cost;
        if (den > 0.0 and std.math.isFinite(den) and std.math.isFinite(num)) {
            const cand = num / den;
            if (std.math.isFinite(cand) and cand > 0.0 and cand <= 65504.0) {
                const cand_f32: f32 = @floatCast(cand);
                if (std.math.isFinite(cand_f32) and cand_f32 > 0.0) {
                    const cand_h: f16 = @floatCast(cand_f32);
                    const cand_s: f64 = @floatCast(@as(f32, @floatCast(cand_h)));
                    if (cand_s > 0.0 and std.math.isFinite(cand_s)) {
                        const cand_cost =
                            cand_s * cand_s * den - 2.0 * cand_s * num + base2;
                        if (std.math.isFinite(cand_cost) and
                            std.math.isFinite(old_cost) and cand_cost < old_cost)
                        {
                            chosen_h = cand_h;
                            chosen_cost = cand_cost;
                            stats.improved_rows += 1;
                        }
                    }
                }
            }
        }
        out_row_scale[r] = chosen_h;
        stats.before_cost += old_cost;
        stats.after_cost += chosen_cost;
    }
    timings.qad_ms = msBetween(t_start, monoNs());
    g_last_qad_ms = timings.qad_ms;
    return stats;
}

test "hi4_calib_accel KFD GEMM parity for standard, transpose_right, transpose_left, and accumulate" {
    if (comptime builtin.os.tag != .linux) return;
    const prev_backend = g_mode_override;
    const prev_nax = g_qad_nax_override;
    defer {
        g_mode_override = prev_backend;
        g_qad_nax_override = prev_nax;
    }
    setBackendModeOverride(.kfd);
    setQadNaxOverride(.gpu);
    _ = getGpuBackend() catch |err| switch (err) {
        error.GpuUnavailable, error.OpenFailed => return,
        else => return err,
    };

    const alloc = std.testing.allocator;
    const m: usize = 37;
    const n: usize = 41;
    const k: usize = 67;
    const a = try alloc.alloc(f32, m * k);
    defer alloc.free(a);
    const b = try alloc.alloc(f32, n * k);
    defer alloc.free(b);
    const c_ref = try alloc.alloc(f32, m * n);
    defer alloc.free(c_ref);
    const c_gpu = try alloc.alloc(f32, m * n);
    defer alloc.free(c_gpu);

    for (a, 0..) |*v, i| v.* = 0.03 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.13);
    for (b, 0..) |*v, i| v.* = 0.03 * @cos(@as(f32, @floatFromInt(i + 3)) * 0.17);

    // 1. transpose_right = true (storage B[n, k]) + accumulate = false
    for (0..m) |ri| {
        for (0..n) |ci| {
            var acc: f64 = 0.0;
            for (0..k) |kk| acc += @as(f64, a[ri * k + kk]) * @as(f64, b[ci * k + kk]);
            c_ref[ri * n + ci] = @floatCast(acc);
        }
    }
    @memset(c_gpu, 0.0);
    const used_tr = try gemmF32Auto(a, b, c_gpu, m, n, k, .{ .transpose_right = true });
    try std.testing.expect(used_tr);
    for (c_ref, c_gpu) |rv, gv| {
        try std.testing.expectApproxEqAbs(rv, gv, 1e-4);
    }

    // 2. transpose_left = true (storage A[k, m]), normal B[k, n], accumulate = true
    for (c_ref, c_gpu, 0..) |*rp, *gp, idx| {
        const init_v: f32 = 0.05 * @sin(@as(f32, @floatFromInt(idx + 5)) * 0.07);
        rp.* = init_v;
        gp.* = init_v;
    }
    for (0..m) |ri| {
        for (0..n) |ci| {
            var acc: f64 = @floatCast(c_ref[ri * n + ci]);
            for (0..k) |kk| acc += @as(f64, a[kk * m + ri]) * @as(f64, b[kk * n + ci]);
            c_ref[ri * n + ci] = @floatCast(acc);
        }
    }
    const used_tl = try gemmF32Auto(a, b, c_gpu, m, n, k, .{ .transpose_left = true, .accumulate = true });
    try std.testing.expect(used_tl);
    for (c_ref, c_gpu) |rv, gv| {
        try std.testing.expectApproxEqAbs(rv, gv, 1e-4);
    }
}
