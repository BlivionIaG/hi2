// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Metal fast path for the closed-form QAD row-scale polish used by
//! `hi2_v62.qadRefineRowScales`.
//!
//! The kernel is embedded MSL compiled once through the Metal/Objective-C
//! runtime via `dlopen` (no link-time Metal/Foundation dependency), so the
//! path works in both the quantizer CLI and the standalone `hi2_v62` tests.
//! The device math matches the CPU reference:
//!   - signed normalized FWHT-128 per 128-column block in double-float
//!     (same column-sign hash and butterfly order as `kir_compute.rot1d`);
//!   - f32 rounding of each rotated value before the dot product;
//!   - least-squares `num = sum(w_rot * q)`, `den = sum(q * q)` accumulated
//!     in double-float, then `f32(num / den)` when `den > 0` (rows with
//!     `den == 0` keep their previous scale).
//!
//! Policy checks are kept local to this file so `hi2_v62.zig` does not pull
//! `hi4_calib_accel.zig` (owned by `port_mod`) into the `hi2_v62` module:
//! `HI2_QAD_NAX=0` or a CPU/KFD backend override skips Metal and callers run
//! the deterministic CPU loop. Any unavailable device/pipeline or dispatch
//! failure also returns `false` so the caller falls back without touching
//! bitstream fields.

const std = @import("std");
const builtin = @import("builtin");

const GPU_MIN_COLS: usize = 256;
const QadNaxMode = enum { auto, cpu, gpu };

const MSL_SOURCE =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\
    \\struct KirQadRefineArgs {
    \\    uint rows;
    \\    uint cols;
    \\    uint blocks;
    \\    uint reserved;
    \\};
    \\
    \\struct KirQadDd {
    \\    float hi;
    \\    float lo;
    \\};
    \\
    \\inline KirQadDd kir_qad_dd_add(KirQadDd a, KirQadDd b) {
    \\    float s = a.hi + b.hi;
    \\    float v = s - a.hi;
    \\    float e = (a.hi - (s - v)) + (b.hi - v);
    \\    e += a.lo + b.lo;
    \\    float hi = s + e;
    \\    float lo = e - (hi - s);
    \\    return {hi, lo};
    \\}
    \\
    \\inline KirQadDd kir_qad_dd_sub(KirQadDd a, KirQadDd b) {
    \\    return kir_qad_dd_add(a, {-b.hi, -b.lo});
    \\}
    \\
    \\inline KirQadDd kir_qad_dd_mul_f32(KirQadDd a, float b) {
    \\    float p = a.hi * b;
    \\    float e = fma(a.hi, b, -p) + a.lo * b;
    \\    float hi = p + e;
    \\    float lo = e - (hi - p);
    \\    return {hi, lo};
    \\}
    \\
    \\inline KirQadDd kir_qad_dd_mul(KirQadDd a, KirQadDd b) {
    \\    float p = a.hi * b.hi;
    \\    float e = fma(a.hi, b.hi, -p) + a.hi * b.lo + a.lo * b.hi;
    \\    float hi = p + e;
    \\    float lo = e - (hi - p);
    \\    return {hi, lo};
    \\}
    \\
    \\inline float kir_qad_dd_div_to_f32(KirQadDd num, KirQadDd den) {
    \\    float q0 = num.hi / den.hi;
    \\    KirQadDd prod = kir_qad_dd_mul(den, {q0, 0.0f});
    \\    KirQadDd rem = kir_qad_dd_sub(num, prod);
    \\    float q1 = (rem.hi + rem.lo) / den.hi;
    \\    return q0 + q1;
    \\}
    \\
    \\constant KirQadDd KIR_QAD_INV_SQRT128 = {0x1.6a09e6p-4f, 0x1.9fcef4p-30f};
    \\
    \\inline float kir_qad_col_sign(uint seed, uint idx) {
    \\    uint h = (seed ^ idx) * 2654435761u;
    \\    return ((h >> 31) != 0u) ? -1.0f : 1.0f;
    \\}
    \\
    \\kernel void kir_qad_refine_row_scales(
    \\    device const float* data [[buffer(0)]],
    \\    device const uchar* q [[buffer(1)]],
    \\    device float* scales [[buffer(2)]],
    \\    constant KirQadRefineArgs& args [[buffer(3)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_position_in_threadgroup]])
    \\{
    \\    threadgroup float sh_hi[128];
    \\    threadgroup float sh_lo[128];
    \\    threadgroup float red_hi[128];
    \\    threadgroup float red_lo[128];
    \\    threadgroup float red2_hi[128];
    \\    threadgroup float red2_lo[128];
    \\
    \\    if (row >= args.rows) return;
    \\    const uint cols = args.cols;
    \\    const uint blocks = args.blocks;
    \\    KirQadDd num = {0.0f, 0.0f};
    \\    KirQadDd den = {0.0f, 0.0f};
    \\    const uint base = row * cols;
    \\    for (uint block = 0u; block < blocks; block++) {
    \\        const uint idx = base + block * 128u + lid;
    \\        const float sign = kir_qad_col_sign(0x12345678u, block * 128u + lid);
    \\        const float v = data[idx] * sign;
    \\        sh_hi[lid] = v;
    \\        sh_lo[lid] = 0.0f;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        for (uint stride = 1u; stride < 128u; stride <<= 1u) {
    \\            KirQadDd a = {sh_hi[lid], sh_lo[lid]};
    \\            KirQadDd b = {sh_hi[lid ^ stride], sh_lo[lid ^ stride]};
    \\            KirQadDd c = ((lid & stride) == 0u) ? kir_qad_dd_add(a, b)
    \\                                                : kir_qad_dd_sub(b, a);
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\            sh_hi[lid] = c.hi;
    \\            sh_lo[lid] = c.lo;
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\        KirQadDd out = kir_qad_dd_mul({sh_hi[lid], sh_lo[lid]},
    \\                                      KIR_QAD_INV_SQRT128);
    \\        const float w = out.hi + out.lo;
    \\        const uint qu = (uint)q[idx];
    \\        const int qv = (qu >= 128u) ? ((int)qu - 256) : (int)qu;
    \\        const float qf = (float)qv;
    \\        num = kir_qad_dd_add(num, kir_qad_dd_mul_f32({w, 0.0f}, qf));
    \\        KirQadDd q2 = {qf * qf, 0.0f};
    \\        den = kir_qad_dd_add(den, q2);
    \\    }
    \\    red_hi[lid] = num.hi;
    \\    red_lo[lid] = num.lo;
    \\    red2_hi[lid] = den.hi;
    \\    red2_lo[lid] = den.lo;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
    \\        if (lid < stride) {
    \\            const uint j = lid + stride;
    \\            KirQadDd a = {red_hi[lid], red_lo[lid]};
    \\            KirQadDd b = {red_hi[j], red_lo[j]};
    \\            KirQadDd c = kir_qad_dd_add(a, b);
    \\            red_hi[lid] = c.hi;
    \\            red_lo[lid] = c.lo;
    \\            KirQadDd a2 = {red2_hi[lid], red2_lo[lid]};
    \\            KirQadDd b2 = {red2_hi[j], red2_lo[j]};
    \\            KirQadDd c2 = kir_qad_dd_add(a2, b2);
    \\            red2_hi[lid] = c2.hi;
    \\            red2_lo[lid] = c2.lo;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (lid == 0u) {
    \\        KirQadDd d = {red2_hi[0], red2_lo[0]};
    \\        if (d.hi + d.lo > 0.0f) {
    \\            KirQadDd n = {red_hi[0], red_lo[0]};
    \\            scales[row] = kir_qad_dd_div_to_f32(n, d);
    \\        }
    \\    }
    \\}
;

const MetalDl = if (builtin.os.tag == .macos) struct {
    extern fn dlopen(path: ?[*:0]const u8, mode: c_int) ?*anyopaque;
    extern fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
} else struct {
    pub fn dlopen(_: ?[*:0]const u8, _: c_int) ?*anyopaque {
        return null;
    }
    pub fn dlsym(_: ?*anyopaque, _: [*:0]const u8) ?*anyopaque {
        return null;
    }
};

const MtlSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

const QadRefineArgs = extern struct {
    rows: u32,
    cols: u32,
    blocks: u32,
    reserved: u32,
};

const RawApi = struct {
    msg_send: *anyopaque,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?*anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?*anyopaque,
};

const Selectors = struct {
    alloc: *anyopaque,
    init: *anyopaque,
    initWith_utf8: *anyopaque,
    release: *anyopaque,
    new_command_queue: *anyopaque,
    command_buffer: *anyopaque,
    compute_encoder: *anyopaque,
    set_pipeline: *anyopaque,
    set_buffer: *anyopaque,
    set_bytes: *anyopaque,
    dispatch: *anyopaque,
    end_encoding: *anyopaque,
    commit: *anyopaque,
    wait_completed: *anyopaque,
    status: *anyopaque,
    contents: *anyopaque,
    new_library: *anyopaque,
    new_function: *anyopaque,
    new_pipeline: *anyopaque,
    new_buffer: *anyopaque,
    set_math_mode: *anyopaque,
    set_math_fp: *anyopaque,
    set_fast_math: *anyopaque,
    responds: *anyopaque,
};

const Bridge = struct {
    device: *anyopaque,
    queue: *anyopaque,
    pipeline: *anyopaque,
    msg_send: *anyopaque,
    sels: Selectors,
    class_ns_string: *anyopaque,
    class_compile_options: *anyopaque,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
};

var g_bridge_attempted: bool = false;
var g_bridge: ?Bridge = null;
var g_metal_device_seen: bool = false;
var g_refine_calls: usize = 0;

fn castSym(comptime T: type, raw: *anyopaque) T {
    return @ptrCast(@alignCast(raw));
}

fn findSymbol(name: [*:0]const u8, handles: []const ?*anyopaque) ?*anyopaque {
    for (handles) |maybe_handle| {
        const handle = maybe_handle orelse continue;
        if (MetalDl.dlsym(handle, name)) |symbol| return symbol;
    }
    return null;
}

fn makeSelectors(raw: *const RawApi) ?Selectors {
    var s: Selectors = undefined;
    s.alloc = raw.sel_register("alloc") orelse return null;
    s.init = raw.sel_register("init") orelse return null;
    s.initWith_utf8 = raw.sel_register("initWithUTF8String:") orelse return null;
    s.release = raw.sel_register("release") orelse return null;
    s.new_command_queue = raw.sel_register("newCommandQueue") orelse return null;
    s.command_buffer = raw.sel_register("commandBuffer") orelse return null;
    s.compute_encoder = raw.sel_register("computeCommandEncoder") orelse return null;
    s.set_pipeline = raw.sel_register("setComputePipelineState:") orelse return null;
    s.set_buffer = raw.sel_register("setBuffer:offset:atIndex:") orelse return null;
    s.set_bytes = raw.sel_register("setBytes:length:atIndex:") orelse return null;
    s.dispatch = raw.sel_register("dispatchThreadgroups:threadsPerThreadgroup:") orelse return null;
    s.end_encoding = raw.sel_register("endEncoding") orelse return null;
    s.commit = raw.sel_register("commit") orelse return null;
    s.wait_completed = raw.sel_register("waitUntilCompleted") orelse return null;
    s.status = raw.sel_register("status") orelse return null;
    s.contents = raw.sel_register("contents") orelse return null;
    s.new_library = raw.sel_register("newLibraryWithSource:options:error:") orelse return null;
    s.new_function = raw.sel_register("newFunctionWithName:") orelse return null;
    s.new_pipeline = raw.sel_register("newComputePipelineStateWithFunction:error:") orelse return null;
    s.new_buffer = raw.sel_register("newBufferWithBytes:length:options:") orelse return null;
    s.set_math_mode = raw.sel_register("setMathMode:") orelse return null;
    s.set_math_fp = raw.sel_register("setMathFloatingPointFunctions:") orelse return null;
    s.set_fast_math = raw.sel_register("setFastMathEnabled:") orelse return null;
    s.responds = raw.sel_register("respondsToSelector:") orelse return null;
    return s;
}

fn sendId0(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) ?*anyopaque;
    return castSym(Fn, b.msg_send)(obj, sel);
}

fn sendVoid0(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) void;
    castSym(Fn, b.msg_send)(obj, sel);
}

fn sendIdObj(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, arg: ?*anyopaque) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) ?*anyopaque;
    return castSym(Fn, b.msg_send)(obj, sel, arg);
}

fn sendVoidObj(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, arg: ?*anyopaque) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) void;
    castSym(Fn, b.msg_send)(obj, sel, arg);
}

fn sendStr(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, text: [*:0]const u8) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, [*:0]const u8) callconv(.c) ?*anyopaque;
    return castSym(Fn, b.msg_send)(obj, sel, text);
}

fn sendSetBuffer(b: *const Bridge, enc: ?*anyopaque, sel: *anyopaque, buffer: ?*anyopaque, offset: usize, index: usize) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, usize, usize) callconv(.c) void;
    castSym(Fn, b.msg_send)(enc, sel, buffer, offset, index);
}

fn sendSetBytes(b: *const Bridge, enc: ?*anyopaque, sel: *anyopaque, bytes: *const anyopaque, len: usize, index: usize) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, *const anyopaque, usize, usize) callconv(.c) void;
    castSym(Fn, b.msg_send)(enc, sel, bytes, len, index);
}

fn sendDispatch(b: *const Bridge, enc: ?*anyopaque, sel: *anyopaque, grid: MtlSize, threads: MtlSize) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, MtlSize, MtlSize) callconv(.c) void;
    castSym(Fn, b.msg_send)(enc, sel, grid, threads);
}

fn sendSetInt(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, value: isize) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, isize) callconv(.c) void;
    castSym(Fn, b.msg_send)(obj, sel, value);
}

fn sendSetBool(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, value: u8) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, u8) callconv(.c) void;
    castSym(Fn, b.msg_send)(obj, sel, value);
}

fn sendStatus(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque) isize {
    const Fn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) isize;
    return castSym(Fn, b.msg_send)(obj, sel);
}

fn sendResponds(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, target: *anyopaque) bool {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) u8;
    return castSym(Fn, b.msg_send)(obj, sel, target) != 0;
}

fn sendNewLibrary(b: *const Bridge, device: ?*anyopaque, sel: *anyopaque, source: ?*anyopaque, options: ?*anyopaque) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, ?*anyopaque, ?*?*anyopaque) callconv(.c) ?*anyopaque;
    var err_obj: ?*anyopaque = null;
    return castSym(Fn, b.msg_send)(device, sel, source, options, &err_obj);
}

fn sendNewPipeline(b: *const Bridge, device: ?*anyopaque, sel: *anyopaque, function: ?*anyopaque) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, ?*?*anyopaque) callconv(.c) ?*anyopaque;
    var err_obj: ?*anyopaque = null;
    return castSym(Fn, b.msg_send)(device, sel, function, &err_obj);
}

fn sendNewBuffer(b: *const Bridge, device: ?*anyopaque, sel: *anyopaque, src: ?*const anyopaque, len: usize) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*const anyopaque, usize, usize) callconv(.c) ?*anyopaque;
    return castSym(Fn, b.msg_send)(device, sel, src, len, 0);
}

fn nsString(b: *const Bridge, text: [*:0]const u8) ?*anyopaque {
    const alloced = sendId0(b, b.class_ns_string, b.sels.alloc) orelse return null;
    const obj = sendStr(b, alloced, b.sels.initWith_utf8, text) orelse {
        sendVoid0(b, alloced, b.sels.release);
        return null;
    };
    return obj;
}

fn releaseObj(b: *const Bridge, obj: ?*anyopaque) void {
    if (obj) |value| sendVoid0(b, value, b.sels.release);
}

fn initBridge() ?Bridge {
    if (comptime builtin.os.tag != .macos) return null;
    const metal_lib = MetalDl.dlopen("/System/Library/Frameworks/Metal.framework/Metal", 2) orelse return null;
    const foundation_lib = MetalDl.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", 2);
    const objc_lib = MetalDl.dlopen("/usr/lib/libobjc.A.dylib", 2);
    const main_lib = MetalDl.dlopen(null, 2);
    const handles = [_]?*anyopaque{ objc_lib, foundation_lib, metal_lib, main_lib };

    const create_device_sym = MetalDl.dlsym(metal_lib, "MTLCreateSystemDefaultDevice") orelse return null;
    const CreateDevice = *const fn () callconv(.c) ?*anyopaque;
    const device = castSym(CreateDevice, create_device_sym)() orelse return null;
    g_metal_device_seen = true;

    const msg_send_sym = findSymbol("objc_msgSend", &handles) orelse return null;
    const get_class_sym = findSymbol("objc_getClass", &handles) orelse return null;
    const sel_register_sym = findSymbol("sel_registerName", &handles) orelse return null;
    const pool_push_sym = findSymbol("objc_autoreleasePoolPush", &handles) orelse return null;
    const pool_pop_sym = findSymbol("objc_autoreleasePoolPop", &handles) orelse return null;

    const GetClass = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
    const SelRegister = *const fn ([*:0]const u8) callconv(.c) ?*anyopaque;
    const PoolPush = *const fn () callconv(.c) ?*anyopaque;
    const PoolPop = *const fn (?*anyopaque) callconv(.c) void;
    const raw = RawApi{
        .msg_send = msg_send_sym,
        .get_class = castSym(GetClass, get_class_sym),
        .sel_register = castSym(SelRegister, sel_register_sym),
    };
    const sels = makeSelectors(&raw) orelse return null;
    const class_ns_string = raw.get_class("NSString") orelse return null;
    const class_compile_options = raw.get_class("MTLCompileOptions") orelse return null;

    var bridge = Bridge{
        .device = device,
        .queue = device,
        .pipeline = device,
        .msg_send = msg_send_sym,
        .sels = sels,
        .class_ns_string = class_ns_string,
        .class_compile_options = class_compile_options,
        .pool_push = castSym(PoolPush, pool_push_sym),
        .pool_pop = castSym(PoolPop, pool_pop_sym),
    };
    const pool = bridge.pool_push();
    defer bridge.pool_pop(pool);

    const options_alloc = sendId0(&bridge, bridge.class_compile_options, sels.alloc) orelse return null;
    const options = sendId0(&bridge, options_alloc, sels.init) orelse {
        releaseObj(&bridge, options_alloc);
        return null;
    };
    defer releaseObj(&bridge, options);
    if (sendResponds(&bridge, options, sels.responds, sels.set_math_mode)) {
        sendSetInt(&bridge, options, sels.set_math_mode, 0);
        if (sendResponds(&bridge, options, sels.responds, sels.set_math_fp)) {
            sendSetInt(&bridge, options, sels.set_math_fp, 1);
        }
    } else if (sendResponds(&bridge, options, sels.responds, sels.set_fast_math)) {
        sendSetBool(&bridge, options, sels.set_fast_math, 0);
    }

    const source = nsString(&bridge, MSL_SOURCE) orelse return null;
    defer releaseObj(&bridge, source);
    const library = sendNewLibrary(&bridge, device, sels.new_library, source, options) orelse return null;
    defer releaseObj(&bridge, library);
    const fn_name = nsString(&bridge, "kir_qad_refine_row_scales") orelse return null;
    defer releaseObj(&bridge, fn_name);
    const function = sendIdObj(&bridge, library, sels.new_function, fn_name) orelse return null;
    defer releaseObj(&bridge, function);
    const pipeline = sendNewPipeline(&bridge, device, sels.new_pipeline, function) orelse return null;
    const queue = sendId0(&bridge, device, sels.new_command_queue) orelse {
        releaseObj(&bridge, pipeline);
        return null;
    };
    bridge.pipeline = pipeline;
    bridge.queue = queue;
    return bridge;
}

fn ensureBridge() ?*const Bridge {
    if (comptime builtin.os.tag != .macos) return null;
    if (!g_bridge_attempted) {
        g_bridge_attempted = true;
        g_bridge = initBridge();
    }
    if (g_bridge) |*bridge| return bridge;
    return null;
}

/// True when a Metal device exists on this host, ignoring `HI2_QAD_NAX`
/// policy overrides. Tests use this to skip parity checks only when Metal
/// hardware/framework is unavailable; if a device exists but the embedded
/// kernel cannot be compiled or dispatched, the forced-Metal call falls back
/// to CPU and the parity test fails on its execution counter instead of
/// silently skipping.
pub fn metalAvailable() bool {
    if (comptime builtin.os.tag != .macos) return false;
    _ = ensureBridge();
    return g_metal_device_seen;
}

/// Number of successful Metal row-scale refinements in this process (used by
/// parity tests to prove the forced-Metal path actually executed).
pub fn refineCalls() usize {
    return g_refine_calls;
}

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    const raw = std.c.getenv(name) orelse return null;
    return std.mem.span(raw);
}

fn qadNaxMode() QadNaxMode {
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

fn backendAllowsMetal() bool {
    const raw = envSlice("HI2_HI4_ACCEL") orelse
        envSlice("HI4_ACCEL") orelse return true;
    if (raw.len == 0) return true;
    if (std.mem.eql(u8, raw, "0") or
        std.ascii.eqlIgnoreCase(raw, "off") or
        std.ascii.eqlIgnoreCase(raw, "false") or
        std.ascii.eqlIgnoreCase(raw, "cpu"))
    {
        return false;
    }
    if (std.ascii.eqlIgnoreCase(raw, "kfd") or
        std.ascii.eqlIgnoreCase(raw, "hip") or
        std.ascii.eqlIgnoreCase(raw, "aql"))
    {
        return false;
    }
    return true;
}

/// Environment/backend policy gate for a matrix with `cols` columns,
/// independent of device/pipeline availability. Mirrors
/// `hi4_calib_accel.qadRowScaleMetalAllowed` without importing that module.
pub fn policyAllows(cols: usize) bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (!backendAllowsMetal()) return false;
    const mode = qadNaxMode();
    if (mode == .cpu) return false;
    if (mode == .auto and cols < GPU_MIN_COLS) return false;
    return true;
}

/// True when the fast path should be attempted for a matrix with `cols`
/// columns: policy allows it and the Metal device/pipeline is ready.
pub fn shouldTry(cols: usize) bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (!policyAllows(cols)) return false;
    return ensureBridge() != null;
}

/// Refine `row_scale` from `data` (`[rows, cols]` raw weights) and already
/// decoded `q` (`[rows, cols]` i8). Returns `true` when the Metal kernel ran
/// and wrote every scale; `false` on policy/unavailability/dispatch failure
/// so the caller can run the deterministic CPU reference loop.
pub fn refineRowScales(
    data: []const f32,
    q: []const i8,
    rows: usize,
    cols: usize,
    row_scale: []f32,
) bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (rows == 0 or cols == 0 or cols % 128 != 0) return false;
    if (!policyAllows(cols)) return false;
    const bridge = ensureBridge() orelse return false;
    if (rows > std.math.maxInt(u32) or cols > std.math.maxInt(u32)) return false;
    const total = std.math.mul(usize, rows, cols) catch return false;
    if (total == 0 or total > std.math.maxInt(u32)) return false;
    if (data.len != total or q.len != total or row_scale.len != rows) return false;
    const data_bytes = std.math.mul(usize, total, @sizeOf(f32)) catch return false;
    const scale_bytes = std.math.mul(usize, rows, @sizeOf(f32)) catch return false;
    const blocks = cols / 128;

    const pool = bridge.pool_push();
    defer bridge.pool_pop(pool);

    const data_ptr: *const anyopaque = @ptrCast(&data[0]);
    const data_buf = sendNewBuffer(
        bridge,
        bridge.device,
        bridge.sels.new_buffer,
        data_ptr,
        data_bytes,
    ) orelse return false;
    defer releaseObj(bridge, data_buf);
    const q_ptr: *const anyopaque = @ptrCast(&q[0]);
    const q_buf = sendNewBuffer(
        bridge,
        bridge.device,
        bridge.sels.new_buffer,
        q_ptr,
        total,
    ) orelse return false;
    defer releaseObj(bridge, q_buf);
    const scale_ptr: *const anyopaque = @ptrCast(&row_scale[0]);
    const scale_buf = sendNewBuffer(
        bridge,
        bridge.device,
        bridge.sels.new_buffer,
        scale_ptr,
        scale_bytes,
    ) orelse return false;
    defer releaseObj(bridge, scale_buf);

    const cb = sendId0(bridge, bridge.queue, bridge.sels.command_buffer) orelse return false;
    const enc = sendId0(bridge, cb, bridge.sels.compute_encoder) orelse return false;
    sendVoidObj(bridge, enc, bridge.sels.set_pipeline, bridge.pipeline);
    sendSetBuffer(bridge, enc, bridge.sels.set_buffer, data_buf, 0, 0);
    sendSetBuffer(bridge, enc, bridge.sels.set_buffer, q_buf, 0, 1);
    sendSetBuffer(bridge, enc, bridge.sels.set_buffer, scale_buf, 0, 2);
    const args = QadRefineArgs{
        .rows = @intCast(rows),
        .cols = @intCast(cols),
        .blocks = @intCast(blocks),
        .reserved = 0,
    };
    const args_ptr: *const anyopaque = @ptrCast(&args);
    sendSetBytes(
        bridge,
        enc,
        bridge.sels.set_bytes,
        args_ptr,
        @sizeOf(QadRefineArgs),
        3,
    );
    sendDispatch(
        bridge,
        enc,
        bridge.sels.dispatch,
        .{ .width = rows, .height = 1, .depth = 1 },
        .{ .width = 128, .height = 1, .depth = 1 },
    );
    sendVoid0(bridge, enc, bridge.sels.end_encoding);
    sendVoid0(bridge, cb, bridge.sels.commit);
    sendVoid0(bridge, cb, bridge.sels.wait_completed);
    if (sendStatus(bridge, cb, bridge.sels.status) != 4) return false;

    const contents = sendId0(bridge, scale_buf, bridge.sels.contents) orelse return false;
    const out_bytes: [*]const u8 = @ptrCast(contents);
    @memcpy(std.mem.sliceAsBytes(row_scale[0..rows]), out_bytes[0..scale_bytes]);
    g_refine_calls += 1;
    return true;
}
