const std = @import("std");
const isa = @import("isa.zig");
const kernels_isa = @import("kernels_isa.zig");
const pool_mod = @import("pool.zig");

pub const ThreadPool = pool_mod.ThreadPool;
pub const KernelVTable = isa.KernelVTable;

const ROW_GRAIN: usize = 32;
const FWHT_PARALLEL_THRESH_ELEMS: usize = 32768;

inline fn f16BitsToF32(b: u16) f32 {
    return @floatCast(@as(f16, @bitCast(b)));
}

inline fn f32ToF16Bits(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn fwht128TilesF16(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    src_f16: [*]const u16,
    dst_f16: [*]u16,
    n: usize,
) void {
    std.debug.assert((n % 128) == 0);
    const n_tiles = n / 128;
    const Ctx = struct {
        vt: *const KernelVTable,
        src: [*]const u16,
        dst: [*]u16,
    };
    const work = struct {
        fn run(ctx: Ctx, t_start: usize, t_end: usize) void {
            var tile: [128]f32 = undefined;
            for (t_start..t_end) |t| {
                const off = t * 128;
                for (0..128) |j| tile[j] = f16BitsToF32(ctx.src[off + j]);
                ctx.vt.fwht128_f32(&tile, 1.0);
                for (0..128) |j| ctx.dst[off + j] = f32ToF16Bits(tile[j]);
            }
        }
    }.run;
    const ctx = Ctx{ .vt = vt, .src = src_f16, .dst = dst_f16 };
    if (n < FWHT_PARALLEL_THRESH_ELEMS) {
        work(ctx, 0, n_tiles);
    } else {
        pool.parallelFor(n_tiles, 16, ctx, work);
    }
}

fn fwht128QuantI8Tiles(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    src_f16: [*]const u16,
    dst_i8: [*]i8,
    dst_scales: [*]f32,
    n: usize,
) void {
    std.debug.assert((n % 128) == 0);
    const n_tiles = n / 128;
    const Ctx = struct {
        vt: *const KernelVTable,
        src: [*]const u16,
        dst_i8: [*]i8,
        dst_scales: [*]f32,
    };
    const work = struct {
        fn run(ctx: Ctx, t_start: usize, t_end: usize) void {
            var tile: [128]f32 = undefined;
            for (t_start..t_end) |t| {
                const off = t * 128;
                for (0..128) |j| tile[j] = f16BitsToF32(ctx.src[off + j]);
                ctx.vt.fwht128_f32(&tile, 1.0);
                var amax: f32 = 0.0;
                for (tile) |v| {
                    const av = @abs(v);
                    if (av > amax) amax = av;
                }
                ctx.dst_scales[t] = amax / 127.0;
                const inv: f32 = if (amax > 0.0) (127.0 / amax) else 0.0;
                for (0..128) |j| {
                    const qf = std.math.clamp(@round(tile[j] * inv), -127.0, 127.0);
                    ctx.dst_i8[off + j] = @intFromFloat(qf);
                }
            }
        }
    }.run;
    const ctx = Ctx{
        .vt = vt,
        .src = src_f16,
        .dst_i8 = dst_i8,
        .dst_scales = dst_scales,
    };
    if (n < FWHT_PARALLEL_THRESH_ELEMS) {
        work(ctx, 0, n_tiles);
    } else {
        pool.parallelFor(n_tiles, 16, ctx, work);
    }
}

/// Computes a RAM-resident dense FP16 cold MoE expert (`down(silu(gate(x)) * up(x))`).
/// `gate_up_w_f16` is `[2 * inter, hidden]`, `down_w_f16` is `[hidden, inter]`.
/// Requires `scratch_f16.len >= inter` and `scratch_f32.len >= 2 * inter`.
pub fn computeColdExpertDenseF16(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    x_f16: [*]const u16,
    gate_up_w_f16: [*]const u16,
    down_w_f16: [*]const u16,
    hidden: usize,
    inter: usize,
    out_f32: [*]f32,
    scratch_f16: []u16,
    scratch_f32: []f32,
) void {
    std.debug.assert(scratch_f16.len >= inter);
    std.debug.assert(scratch_f32.len >= 2 * inter);

    const GemmCtx = struct {
        vt: *const KernelVTable,
        x: [*]const u16,
        w: [*]const u16,
        out: [*]f32,
        k: usize,
        ldo: usize,
    };
    const gemm_work = struct {
        fn run(ctx: GemmCtx, n_start: usize, n_end: usize) void {
            ctx.vt.gemm_f16_row_range(ctx.x, ctx.w, null, ctx.out, 1, ctx.k, ctx.k, ctx.ldo, n_start, n_end);
        }
    }.run;

    pool.parallelFor(2 * inter, ROW_GRAIN, GemmCtx{
        .vt = vt,
        .x = x_f16,
        .w = gate_up_w_f16,
        .out = scratch_f32.ptr,
        .k = hidden,
        .ldo = 2 * inter,
    }, gemm_work);

    vt.swiglu_softcap_f16(scratch_f32.ptr, scratch_f32.ptr + inter, scratch_f16.ptr, inter, 0.0, 0.0);

    pool.parallelFor(hidden, ROW_GRAIN, GemmCtx{
        .vt = vt,
        .x = scratch_f16.ptr,
        .w = down_w_f16,
        .out = out_f32,
        .k = inter,
        .ldo = hidden,
    }, gemm_work);
}

/// Computes a RAM-resident HI2 v4.1 cold MoE expert using FWHT-128 + `hi2_v4_gemv_rows` + softcapped SwiGLU.
/// `hidden` and `inter` must be multiples of 128; `bpw` must be 2, 3, or 4.
/// Requires `scratch_f16.len >= @max(hidden, inter)` and `scratch_f32.len >= 2 * inter`.
pub fn computeColdExpertHi2V4(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    x_f16: [*]const u16,
    gate_up_packed_w: [*]const u8,
    gate_up_scales_f16: [*]const u16,
    gate_up_bpw: u32,
    down_packed_w: [*]const u8,
    down_scales_f16: [*]const u16,
    down_bpw: u32,
    hidden: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    out_f32: [*]f32,
    scratch_f16: []u16,
    scratch_f32: []f32,
) void {
    std.debug.assert((hidden % 128) == 0 and (inter % 128) == 0);
    std.debug.assert(scratch_f16.len >= @max(hidden, inter));
    std.debug.assert(scratch_f32.len >= 2 * inter);

    fwht128TilesF16(pool, vt, x_f16, scratch_f16.ptr, hidden);

    const Hi2V4Ctx = struct {
        vt: *const KernelVTable,
        x: [*]const u16,
        w: [*]const u8,
        scales: [*]const u16,
        out: [*]f32,
        k: usize,
        bpw: u32,
    };
    const v4_work = struct {
        fn run(ctx: Hi2V4Ctx, r_start: usize, r_end: usize) void {
            ctx.vt.hi2_v4_gemv_rows(ctx.x, ctx.w, ctx.scales, ctx.out, ctx.k, ctx.bpw, r_start, r_end);
        }
    }.run;

    pool.parallelFor(2 * inter, ROW_GRAIN, Hi2V4Ctx{
        .vt = vt,
        .x = scratch_f16.ptr,
        .w = gate_up_packed_w,
        .scales = gate_up_scales_f16,
        .out = scratch_f32.ptr,
        .k = hidden,
        .bpw = gate_up_bpw,
    }, v4_work);

    vt.swiglu_softcap_f16(scratch_f32.ptr, scratch_f32.ptr + inter, scratch_f16.ptr, inter, gate_cap, up_cap);
    fwht128TilesF16(pool, vt, scratch_f16.ptr, scratch_f16.ptr, inter);

    pool.parallelFor(hidden, ROW_GRAIN, Hi2V4Ctx{
        .vt = vt,
        .x = scratch_f16.ptr,
        .w = down_packed_w,
        .scales = down_scales_f16,
        .out = out_f32,
        .k = inter,
        .bpw = down_bpw,
    }, v4_work);
}

/// Computes a RAM-resident HI2 v5.0 cold MoE expert using FWHT-128 + per-128 symmetric int8
/// activation quantization + `hi2_v5_gemv_i8_rows` + softcapped SwiGLU.
/// `hidden` and `inter` must be multiples of 128; weights are 4-bit HI2 v5.0 byte-lane-interleaved.
/// Requires `scratch_f16.len >= inter`, `scratch_i8.len >= @max(hidden, inter)`,
/// and `scratch_f32.len >= 2 * inter + @max(hidden, inter) / 128`.
pub fn computeColdExpertHi2V5(
    pool: *ThreadPool,
    vt: *const KernelVTable,
    x_f16: [*]const u16,
    gate_up_packed_w: [*]const u8,
    gate_up_scales_f16: [*]const u16,
    down_packed_w: [*]const u8,
    down_scales_f16: [*]const u16,
    hidden: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
    out_f32: [*]f32,
    scratch_f16: []u16,
    scratch_f32: []f32,
    scratch_i8: []i8,
) void {
    std.debug.assert((hidden % 128) == 0 and (inter % 128) == 0);
    std.debug.assert(scratch_f16.len >= inter);
    std.debug.assert(scratch_i8.len >= @max(hidden, inter));
    std.debug.assert(scratch_f32.len >= 2 * inter + @max(hidden, inter) / 128);

    const x_scales = scratch_f32.ptr + 2 * inter;
    fwht128QuantI8Tiles(pool, vt, x_f16, scratch_i8.ptr, x_scales, hidden);

    const Hi2V5Ctx = struct {
        vt: *const KernelVTable,
        x_i8: [*]const i8,
        x_scales: [*]const f32,
        w: [*]const u8,
        w_scales: [*]const u16,
        out: [*]f32,
        k: usize,
    };
    const v5_work = struct {
        fn run(ctx: Hi2V5Ctx, r_start: usize, r_end: usize) void {
            ctx.vt.hi2_v5_gemv_i8_rows(ctx.x_i8, ctx.x_scales, ctx.w, ctx.w_scales, ctx.out, ctx.k, r_start, r_end);
        }
    }.run;

    pool.parallelFor(2 * inter, ROW_GRAIN, Hi2V5Ctx{
        .vt = vt,
        .x_i8 = scratch_i8.ptr,
        .x_scales = x_scales,
        .w = gate_up_packed_w,
        .w_scales = gate_up_scales_f16,
        .out = scratch_f32.ptr,
        .k = hidden,
    }, v5_work);

    vt.swiglu_softcap_f16(scratch_f32.ptr, scratch_f32.ptr + inter, scratch_f16.ptr, inter, gate_cap, up_cap);
    fwht128QuantI8Tiles(pool, vt, scratch_f16.ptr, scratch_i8.ptr, x_scales, inter);

    pool.parallelFor(hidden, ROW_GRAIN, Hi2V5Ctx{
        .vt = vt,
        .x_i8 = scratch_i8.ptr,
        .x_scales = x_scales,
        .w = down_packed_w,
        .w_scales = down_scales_f16,
        .out = out_f32,
        .k = inter,
    }, v5_work);
}

// ---------------------------------------------------------------------------
// Host Unit Tests (W=4 vs W=8 vs W=16 & FP64 Reference Oracle)
// ---------------------------------------------------------------------------

fn xs32(state: *u32) u32 {
    var s = state.*;
    if (s == 0) s = 1;
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    state.* = s;
    return s;
}

fn f16BitsToF64(b: u16) f64 {
    return @floatCast(@as(f16, @bitCast(b)));
}

fn f64ToF16Bits(v: f64) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn fwht128InplaceF64(tile: *[128]f64) void {
    const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
    var step: usize = 1;
    while (step < 128) : (step <<= 1) {
        var i: usize = 0;
        while (i < 128) : (i += step * 2) {
            for (0..step) |k| {
                const a = tile[i + k];
                const b = tile[i + k + step];
                tile[i + k] = a + b;
                tile[i + k + step] = a - b;
            }
        }
    }
    for (tile) |*v| v.* *= inv_sqrt128;
}

fn swigluSoftcapF64(g_in: f64, u_in: f64, gate_cap: f64, up_cap: f64) f64 {
    const g = if (gate_cap > 0.0) std.math.tanh(g_in / gate_cap) * gate_cap else g_in;
    const u = if (up_cap > 0.0) std.math.tanh(u_in / up_cap) * up_cap else u_in;
    return (g / (1.0 + @exp(-g))) * u;
}

fn packV4CodesToBytes(codes: []const u8, bpw: u32, out_bytes: []u8) void {
    @memset(out_bytes, 0);
    switch (bpw) {
        2 => {
            for (0..(codes.len / 16)) |wi| {
                var w: u32 = 0;
                for (0..16) |i| w |= @as(u32, codes[wi * 16 + i]) << @intCast(2 * i);
                std.mem.writeInt(u32, out_bytes[wi * 4 ..][0..4], w, .little);
            }
        },
        4 => {
            for (0..(codes.len / 8)) |wi| {
                var w: u32 = 0;
                for (0..8) |i| w |= @as(u32, codes[wi * 8 + i]) << @intCast(4 * i);
                std.mem.writeInt(u32, out_bytes[wi * 4 ..][0..4], w, .little);
            }
        },
        3 => {
            for (0..(codes.len / 32)) |g| {
                const base = g * 32;
                var w0: u32 = 0;
                var w1: u32 = 0;
                var w2: u32 = 0;
                for (0..32) |i| {
                    const c = codes[base + i];
                    const neg = c < 4;
                    const sign: u32 = if (neg) 1 else 0;
                    const mag: u32 = if (neg) @as(u32, 3 - c) else @as(u32, c - 4);
                    if (i < 16) {
                        w0 |= mag << @intCast(2 * i);
                    } else {
                        w1 |= mag << @intCast(2 * (i - 16));
                    }
                    w2 |= sign << @intCast(i);
                }
                std.mem.writeInt(u32, out_bytes[g * 12 + 0 ..][0..4], w0, .little);
                std.mem.writeInt(u32, out_bytes[g * 12 + 4 ..][0..4], w1, .little);
                std.mem.writeInt(u32, out_bytes[g * 12 + 8 ..][0..4], w2, .little);
            }
        },
        else => unreachable,
    }
}

fn packV5I4CodesToBytes(codes: []const u8, out_bytes: []u8) void {
    for (0..(codes.len / 8)) |g| {
        const base = g * 8;
        var w: u32 = 0;
        for (0..4) |b| {
            const c0 = codes[base + b];
            const c1 = codes[base + 4 + b];
            const byte_val: u32 = @as(u32, c0) | (@as(u32, c1) << 4);
            w |= byte_val << @intCast(b * 8);
        }
        std.mem.writeInt(u32, out_bytes[g * 4 ..][0..4], w, .little);
    }
}

fn relL2(got: []const f32, ref: []const f64) f64 {
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (got, ref) |g, r| {
        const d = @as(f64, g) - r;
        diff_sq += d * d;
        ref_sq += r * r;
    }
    return if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
}

test "kernels_isa parity across W=4, 8, 16 against FP64 reference" {
    const allocator = std.testing.allocator;
    const vts = [3]KernelVTable{
        kernels_isa.makeVtable(4),
        kernels_isa.makeVtable(8),
        kernels_isa.makeVtable(16),
    };

    var rng: u32 = 0x13579BDF;
    const n: usize = 139;
    const x16 = try allocator.alloc(u16, n);
    defer allocator.free(x16);
    const y16 = try allocator.alloc(u16, n);
    defer allocator.free(y16);
    const x32 = try allocator.alloc(f32, n);
    defer allocator.free(x32);
    const y32 = try allocator.alloc(f32, n);
    defer allocator.free(y32);
    const b32 = try allocator.alloc(f32, n);
    defer allocator.free(b32);
    const b16 = try allocator.alloc(u16, n);
    defer allocator.free(b16);

    for (0..n) |i| {
        const vx = (@as(f64, @floatFromInt(xs32(&rng) % 401)) - 200.0) * 0.01;
        const vy = (@as(f64, @floatFromInt(xs32(&rng) % 401)) - 200.0) * 0.01;
        const vb = (@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01;
        x32[i] = @floatCast(vx);
        y32[i] = @floatCast(vy);
        b32[i] = @floatCast(vb);
        x16[i] = f64ToF16Bits(vx);
        y16[i] = f64ToF16Bits(vy);
        b16[i] = f64ToF16Bits(vb);
    }

    var dot16_ref: f64 = 0.0;
    var dot32_16_ref: f64 = 0.0;
    var dot32_ref: f64 = 0.0;
    for (0..n) |i| {
        dot16_ref += f16BitsToF64(x16[i]) * f16BitsToF64(y16[i]);
        dot32_16_ref += @as(f64, x32[i]) * f16BitsToF64(y16[i]);
        dot32_ref += @as(f64, x32[i]) * @as(f64, y32[i]);
    }

    const out16 = try allocator.alloc(u16, n);
    defer allocator.free(out16);
    const out32 = try allocator.alloc(f32, n);
    defer allocator.free(out32);

    // RMSNorm & LayerNorm FP64 refs
    var sq_ref: f64 = 0.0;
    var mean16_ref: f64 = 0.0;
    var mean32_ref: f64 = 0.0;
    for (0..n) |i| {
        const vx16 = f16BitsToF64(x16[i]);
        sq_ref += vx16 * vx16;
        mean16_ref += vx16;
        mean32_ref += @as(f64, x32[i]);
    }
    const eps: f32 = 1e-5;
    const inv_rms = 1.0 / @sqrt(sq_ref / @as(f64, @floatFromInt(n)) + eps);
    mean16_ref /= @as(f64, @floatFromInt(n));
    mean32_ref /= @as(f64, @floatFromInt(n));
    var var16_ref: f64 = 0.0;
    var var32_ref: f64 = 0.0;
    for (0..n) |i| {
        const d16 = f16BitsToF64(x16[i]) - mean16_ref;
        const d32 = @as(f64, x32[i]) - mean32_ref;
        var16_ref += d16 * d16;
        var32_ref += d32 * d32;
    }
    const inv_ln16 = 1.0 / @sqrt(var16_ref / @as(f64, @floatFromInt(n)) + eps);
    const inv_ln32 = 1.0 / @sqrt(var32_ref / @as(f64, @floatFromInt(n)) + eps);

    // FWHT128 ref
    var fwht_ref: [128]f64 = undefined;
    for (0..128) |i| fwht_ref[i] = @as(f64, x32[i]);
    fwht128InplaceF64(&fwht_ref);
    for (&fwht_ref) |*v| v.* *= 1.5;

    for (vts) |vt| {
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(dot16_ref)), vt.dot_f16_f32(x16.ptr, y16.ptr, n), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(dot32_16_ref)), vt.dot_f32_f16(x32.ptr, y16.ptr, n), 1e-3);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(dot32_ref)), vt.dot_f32_f32(x32.ptr, y32.ptr, n), 1e-3);

        @memcpy(out32, x32);
        vt.axpy_f32(out32.ptr, y32.ptr, 0.25, n);
        for (0..n) |i| try std.testing.expectApproxEqAbs(x32[i] + 0.25 * y32[i], out32[i], 1e-5);

        @memcpy(out32, x32);
        vt.axpy_f16_to_f32(out32.ptr, y16.ptr, -0.5, n);
        for (0..n) |i| try std.testing.expectApproxEqAbs(x32[i] - 0.5 * f16BitsToF32(y16[i]), out32[i], 1e-5);

        vt.rmsnorm_f16_row(x16.ptr, y16.ptr, b16.ptr, out16.ptr, n, eps);
        for (0..n) |i| {
            const nr = f16BitsToF64(f64ToF16Bits(f16BitsToF64(x16[i]) * inv_rms));
            const yr = f16BitsToF64(f64ToF16Bits(nr * f16BitsToF64(y16[i]))) + f16BitsToF64(b16[i]);
            try std.testing.expectApproxEqAbs(f16BitsToF64(f64ToF16Bits(yr)), f16BitsToF64(out16[i]), 5e-3);
        }

        vt.layernorm_f16_row(x16.ptr, y16.ptr, b16.ptr, out16.ptr, n, eps);
        for (0..n) |i| {
            const ref_v = (f16BitsToF64(x16[i]) - mean16_ref) * inv_ln16 * f16BitsToF64(y16[i]) + f16BitsToF64(b16[i]);
            try std.testing.expectApproxEqAbs(ref_v, f16BitsToF64(out16[i]), 5e-3);
        }

        vt.layernorm_f32_row(x32.ptr, y32.ptr, b32.ptr, out32.ptr, n, eps);
        for (0..n) |i| {
            const ref_v = (@as(f64, x32[i]) - mean32_ref) * inv_ln32 * @as(f64, y32[i]) + @as(f64, b32[i]);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_v)), out32[i], 1e-4);
        }

        vt.swiglu_f16(x16.ptr, y16.ptr, out16.ptr, n);
        for (0..n) |i| {
            const ref_v = swigluSoftcapF64(f16BitsToF64(x16[i]), f16BitsToF64(y16[i]), 0.0, 0.0);
            try std.testing.expectApproxEqAbs(ref_v, f16BitsToF64(out16[i]), 5e-3);
        }

        vt.swiglu_f32(x32.ptr, y32.ptr, out32.ptr, n);
        for (0..n) |i| {
            const ref_v = swigluSoftcapF64(@as(f64, x32[i]), @as(f64, y32[i]), 0.0, 0.0);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_v)), out32[i], 1e-5);
        }

        vt.add_f16(x16.ptr, y16.ptr, out16.ptr, n);
        for (0..n) |i| {
            const ref_v = f16BitsToF64(x16[i]) + f16BitsToF64(y16[i]);
            try std.testing.expectApproxEqAbs(ref_v, f16BitsToF64(out16[i]), 5e-3);
        }

        var fwht_buf: [128]f32 = undefined;
        @memcpy(&fwht_buf, x32[0..128]);
        vt.fwht128_f32(&fwht_buf, 1.5);
        for (0..128) |i| {
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(fwht_ref[i])), fwht_buf[i], 1e-5);
        }
    }

    // gemm_f32_f16w_row_range with M=3, N=11, K=37 (non-multiples)
    const m_dim: usize = 3;
    const n_dim: usize = 11;
    const k_dim: usize = 37;
    const gx = try allocator.alloc(f32, m_dim * k_dim);
    defer allocator.free(gx);
    const gw = try allocator.alloc(u16, n_dim * k_dim);
    defer allocator.free(gw);
    const gbias = try allocator.alloc(f32, n_dim);
    defer allocator.free(gbias);
    const gout = try allocator.alloc(f32, m_dim * n_dim);
    defer allocator.free(gout);

    for (gx) |*v| v.* = @floatCast((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.02);
    for (gw) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.02);
    for (gbias) |*v| v.* = @floatCast((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.05);

    for (vts) |vt| {
        vt.gemm_f32_f16w_row_range(gx.ptr, gw.ptr, gbias.ptr, gout.ptr, m_dim, k_dim, k_dim, n_dim, 0, n_dim);
        for (0..m_dim) |t| {
            for (0..n_dim) |row| {
                var ref_acc: f64 = @floatCast(gbias[row]);
                for (0..k_dim) |j| {
                    ref_acc += @as(f64, gx[t * k_dim + j]) * f16BitsToF64(gw[row * k_dim + j]);
                }
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(ref_acc)), gout[t * n_dim + row], 1e-4);
            }
        }
    }

    // Verify swiglu_softcap_f16 SIMD polynomial expVec/tanhVec/siluVec parity against FP64 oracle
    const sc_gate = try allocator.alloc(f32, n);
    defer allocator.free(sc_gate);
    const sc_up = try allocator.alloc(f32, n);
    defer allocator.free(sc_up);
    for (0..n) |i| {
        sc_gate[i] = @floatCast((@as(f64, @floatFromInt(xs32(&rng) % 401)) - 200.0) * 0.08);
        sc_up[i] = @floatCast((@as(f64, @floatFromInt(xs32(&rng) % 401)) - 200.0) * 0.05);
    }
    for (vts) |vt| {
        vt.swiglu_softcap_f16(sc_gate.ptr, sc_up.ptr, out16.ptr, n, 7.0, 7.0);
        for (0..n) |i| {
            const ref_v = swigluSoftcapF64(sc_gate[i], sc_up[i], 7.0, 7.0);
            try std.testing.expectApproxEqAbs(f16BitsToF64(f64ToF16Bits(ref_v)), f16BitsToF64(out16[i]), 5e-3);
        }
    }

    // Verify MCxKC prefill blocking (m>=8), m=1 decode, and w8a16_gemm_row_range across W=4, 8, 16
    const pm: usize = 37;
    const pn: usize = 41;
    const pk: usize = 291;
    const px16 = try allocator.alloc(u16, pm * pk);
    defer allocator.free(px16);
    const px32 = try allocator.alloc(f32, pm * pk);
    defer allocator.free(px32);
    const pw16 = try allocator.alloc(u16, pn * pk);
    defer allocator.free(pw16);
    const pwu8 = try allocator.alloc(u8, pn * pk);
    defer allocator.free(pwu8);
    const pwsc = try allocator.alloc(f32, pn);
    defer allocator.free(pwsc);
    const pbias = try allocator.alloc(f32, pn);
    defer allocator.free(pbias);
    const po32 = try allocator.alloc(f32, pm * pn);
    defer allocator.free(po32);
    const po16 = try allocator.alloc(u16, pm * pn);
    defer allocator.free(po16);

    for (px16, 0..) |*v, i| {
        const fv = (@as(f64, @floatFromInt(xs32(&rng) % 101)) - 50.0) * 0.02;
        v.* = f64ToF16Bits(fv);
        px32[i] = @floatCast(fv);
    }
    for (pw16, 0..) |*v, i| {
        v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 101)) - 50.0) * 0.02);
        pwu8[i] = @intCast(128 + @as(i32, @intCast(xs32(&rng) % 31)) - 15);
    }
    for (0..pn) |r| {
        pwsc[r] = @floatCast(0.25 + @as(f64, @floatFromInt(r % 7)) * 0.1);
        pbias[r] = @floatCast((@as(f64, @floatFromInt(r % 11)) - 5.0) * 0.05);
    }

    for (vts) |vt| {
        vt.gemm_f16_row_range(px16.ptr, pw16.ptr, po16.ptr, po32.ptr, pm, pk, pk, pn, 0, pn);
        for (0..pm) |t| {
            for (0..pn) |r| {
                var acc_ref: f64 = 0.0;
                for (0..pk) |j| acc_ref += f16BitsToF64(px16[t * pk + j]) * f16BitsToF64(pw16[r * pk + j]);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc_ref)), po32[t * pn + r], 2e-3);
            }
        }
        vt.gemm_f32_f16w_row_range(px32.ptr, pw16.ptr, pbias.ptr, po32.ptr, pm, pk, pk, pn, 0, pn);
        for (0..pm) |t| {
            for (0..pn) |r| {
                var acc_ref: f64 = pbias[r];
                for (0..pk) |j| acc_ref += @as(f64, px32[t * pk + j]) * f16BitsToF64(pw16[r * pk + j]);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc_ref)), po32[t * pn + r], 2e-3);
            }
        }
        vt.w8a16_gemm_row_range(px16.ptr, pwu8.ptr, pwsc.ptr, null, po32.ptr, pm, pk, pk, pn, 0, pn);
        for (0..pm) |t| {
            for (0..pn) |r| {
                var acc_ref: f64 = 0.0;
                for (0..pk) |j| acc_ref += f16BitsToF64(px16[t * pk + j]) * (@as(f64, @floatFromInt(pwu8[r * pk + j])) - 128.0);
                try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc_ref * pwsc[r])), po32[t * pn + r], 2e-3);
            }
        }
        // m=1 decode for w8a16 and gemm_f16
        vt.w8a16_gemm_row_range(px16.ptr, pwu8.ptr, pwsc.ptr, null, po32.ptr, 1, pk, pk, pn, 0, pn);
        for (0..pn) |r| {
            var acc_ref: f64 = 0.0;
            for (0..pk) |j| acc_ref += f16BitsToF64(px16[j]) * (@as(f64, @floatFromInt(pwu8[r * pk + j])) - 128.0);
            try std.testing.expectApproxEqAbs(@as(f32, @floatCast(acc_ref * pwsc[r])), po32[r], 2e-3);
        }
    }
}

test "computeColdExpertDenseF16 matches across W=4, 8, 16 and FP64 reference" {
    const allocator = std.testing.allocator;
    const hidden: usize = 139;
    const inter: usize = 73;

    var rng: u32 = 0xCAFEBABE;
    const x_f16 = try allocator.alloc(u16, hidden);
    defer allocator.free(x_f16);
    const gate_up_w = try allocator.alloc(u16, 2 * inter * hidden);
    defer allocator.free(gate_up_w);
    const down_w = try allocator.alloc(u16, hidden * inter);
    defer allocator.free(down_w);

    for (x_f16) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);
    for (gate_up_w) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);
    for (down_w) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);

    // FP64 reference
    const gu_ref = try allocator.alloc(f64, 2 * inter);
    defer allocator.free(gu_ref);
    for (0..(2 * inter)) |r| {
        var acc: f64 = 0.0;
        for (0..hidden) |j| acc += f16BitsToF64(x_f16[j]) * f16BitsToF64(gate_up_w[r * hidden + j]);
        gu_ref[r] = acc;
    }
    const mid_ref = try allocator.alloc(f64, inter);
    defer allocator.free(mid_ref);
    for (0..inter) |i| {
        mid_ref[i] = f16BitsToF64(f64ToF16Bits(swigluSoftcapF64(gu_ref[i], gu_ref[inter + i], 0.0, 0.0)));
    }
    const out_ref = try allocator.alloc(f64, hidden);
    defer allocator.free(out_ref);
    for (0..hidden) |r| {
        var acc: f64 = 0.0;
        for (0..inter) |j| acc += mid_ref[j] * f16BitsToF64(down_w[r * inter + j]);
        out_ref[r] = acc;
    }

    const scratch_f16 = try allocator.alloc(u16, inter);
    defer allocator.free(scratch_f16);
    const scratch_f32 = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(scratch_f32);
    const out_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(out_f32);

    const p1 = try ThreadPool.init(allocator, 1);
    defer p1.deinit();
    const p4 = try ThreadPool.init(allocator, 4);
    defer p4.deinit();

    for ([_]*ThreadPool{ p1, p4 }) |pool| {
        inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
            const vt = kernels_isa.makeVtable(W);
            computeColdExpertDenseF16(pool, &vt, x_f16.ptr, gate_up_w.ptr, down_w.ptr, hidden, inter, out_f32.ptr, scratch_f16, scratch_f32);
            try std.testing.expect(relL2(out_f32, out_ref) < 2e-3);
        }
    }
}

test "computeColdExpertHi2V4 matches across W=4, 8, 16 and FP64 reference (bpw=2,3,4)" {
    const allocator = std.testing.allocator;
    const hidden: usize = 256;
    const inter: usize = 128;

    var rng: u32 = 0xA1B2C3D4;
    const x_f16 = try allocator.alloc(u16, hidden);
    defer allocator.free(x_f16);
    for (x_f16) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);

    const scratch_f16 = try allocator.alloc(u16, @max(hidden, inter));
    defer allocator.free(scratch_f16);
    const scratch_f32 = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(scratch_f32);
    const out_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(out_f32);

    const p1 = try ThreadPool.init(allocator, 1);
    defer p1.deinit();
    const p4 = try ThreadPool.init(allocator, 4);
    defer p4.deinit();

    for ([_]u32{ 2, 3, 4 }) |bpw| {
        const mod: u8 = @as(u8, 1) << @intCast(bpw);
        const gu_row_bytes = (hidden * bpw) / 8;
        const dn_row_bytes = (inter * bpw) / 8;

        const gu_packed = try allocator.alloc(u8, 2 * inter * gu_row_bytes);
        defer allocator.free(gu_packed);
        const gu_scales = try allocator.alloc(u16, 2 * inter);
        defer allocator.free(gu_scales);
        const dn_packed = try allocator.alloc(u8, hidden * dn_row_bytes);
        defer allocator.free(dn_packed);
        const dn_scales = try allocator.alloc(u16, hidden);
        defer allocator.free(dn_scales);

        const gu_codes = try allocator.alloc(u8, 2 * inter * hidden);
        defer allocator.free(gu_codes);
        const dn_codes = try allocator.alloc(u8, hidden * inter);
        defer allocator.free(dn_codes);

        for (0..(2 * inter)) |r| {
            const sign: f64 = if ((r % 2) == 0) 1.0 else -1.0;
            gu_scales[r] = f64ToF16Bits(sign * (0.04 + 0.002 * @as(f64, @floatFromInt(r % 17))));
            for (0..hidden) |j| gu_codes[r * hidden + j] = @intCast(xs32(&rng) % mod);
            packV4CodesToBytes(gu_codes[r * hidden ..][0..hidden], bpw, gu_packed[r * gu_row_bytes ..][0..gu_row_bytes]);
        }
        for (0..hidden) |r| {
            const sign: f64 = if ((r % 3) == 0) -1.0 else 1.0;
            dn_scales[r] = f64ToF16Bits(sign * (0.04 + 0.002 * @as(f64, @floatFromInt(r % 13))));
            for (0..inter) |j| dn_codes[r * inter + j] = @intCast(xs32(&rng) % mod);
            packV4CodesToBytes(dn_codes[r * inter ..][0..inter], bpw, dn_packed[r * dn_row_bytes ..][0..dn_row_bytes]);
        }

        // FP64 reference oracle
        const x_rot_ref = try allocator.alloc(f64, hidden);
        defer allocator.free(x_rot_ref);
        for (0..(hidden / 128)) |t| {
            var tile: [128]f64 = undefined;
            for (0..128) |j| tile[j] = f16BitsToF64(x_f16[t * 128 + j]);
            fwht128InplaceF64(&tile);
            for (0..128) |j| x_rot_ref[t * 128 + j] = f16BitsToF64(f64ToF16Bits(tile[j]));
        }

        const gu_ref = try allocator.alloc(f64, 2 * inter);
        defer allocator.free(gu_ref);
        for (0..(2 * inter)) |r| {
            var acc: f64 = 0.0;
            for (0..hidden) |j| {
                const c = gu_codes[r * hidden + j];
                const w_bits: u16 = switch (bpw) {
                    2 => kernels_isa.GAUSS_LM_2[c],
                    3 => kernels_isa.GAUSS_LM_3[c],
                    4 => kernels_isa.GAUSS_LM_4[c],
                    else => unreachable,
                };
                acc += f16BitsToF64(w_bits) * x_rot_ref[j];
            }
            gu_ref[r] = acc * f16BitsToF64(gu_scales[r]);
        }

        const mid_rot_ref = try allocator.alloc(f64, inter);
        defer allocator.free(mid_rot_ref);
        for (0..(inter / 128)) |t| {
            var tile: [128]f64 = undefined;
            for (0..128) |j| {
                const idx = t * 128 + j;
                tile[j] = f16BitsToF64(f64ToF16Bits(swigluSoftcapF64(gu_ref[idx], gu_ref[inter + idx], 7.0, 7.0)));
            }
            fwht128InplaceF64(&tile);
            for (0..128) |j| mid_rot_ref[t * 128 + j] = f16BitsToF64(f64ToF16Bits(tile[j]));
        }

        const out_ref = try allocator.alloc(f64, hidden);
        defer allocator.free(out_ref);
        for (0..hidden) |r| {
            var acc: f64 = 0.0;
            for (0..inter) |j| {
                const c = dn_codes[r * inter + j];
                const w_bits: u16 = switch (bpw) {
                    2 => kernels_isa.GAUSS_LM_2[c],
                    3 => kernels_isa.GAUSS_LM_3[c],
                    4 => kernels_isa.GAUSS_LM_4[c],
                    else => unreachable,
                };
                acc += f16BitsToF64(w_bits) * mid_rot_ref[j];
            }
            out_ref[r] = acc * f16BitsToF64(dn_scales[r]);
        }

        var baseline: ?[]f32 = null;
        defer if (baseline) |b| allocator.free(b);

        for ([_]*ThreadPool{ p1, p4 }) |pool| {
            inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
                const vt = kernels_isa.makeVtable(W);
                computeColdExpertHi2V4(
                    pool,
                    &vt,
                    x_f16.ptr,
                    gu_packed.ptr,
                    gu_scales.ptr,
                    bpw,
                    dn_packed.ptr,
                    dn_scales.ptr,
                    bpw,
                    hidden,
                    inter,
                    7.0,
                    7.0,
                    out_f32.ptr,
                    scratch_f16,
                    scratch_f32,
                );
                try std.testing.expect(relL2(out_f32, out_ref) < 2e-3);
                if (baseline == null) {
                    baseline = try allocator.dupe(f32, out_f32);
                } else {
                    for (baseline.?, out_f32) |bv, ov| {
                        try std.testing.expectApproxEqAbs(bv, ov, 1e-4);
                    }
                }
            }
        }
    }
}

test "computeColdExpertHi2V5 matches across W=4, 8, 16 and FP64 reference" {
    const allocator = std.testing.allocator;
    const hidden: usize = 256;
    const inter: usize = 128;

    var rng: u32 = 0x55AA33CC;
    const x_f16 = try allocator.alloc(u16, hidden);
    defer allocator.free(x_f16);
    for (x_f16) |*v| v.* = f64ToF16Bits((@as(f64, @floatFromInt(xs32(&rng) % 201)) - 100.0) * 0.01);

    const gu_row_bytes = hidden / 2;
    const dn_row_bytes = inter / 2;
    const gu_packed = try allocator.alloc(u8, 2 * inter * gu_row_bytes);
    defer allocator.free(gu_packed);
    const gu_scales = try allocator.alloc(u16, 2 * inter);
    defer allocator.free(gu_scales);
    const dn_packed = try allocator.alloc(u8, hidden * dn_row_bytes);
    defer allocator.free(dn_packed);
    const dn_scales = try allocator.alloc(u16, hidden);
    defer allocator.free(dn_scales);

    const gu_codes = try allocator.alloc(u8, 2 * inter * hidden);
    defer allocator.free(gu_codes);
    const dn_codes = try allocator.alloc(u8, hidden * inter);
    defer allocator.free(dn_codes);

    for (0..(2 * inter)) |r| {
        const sign: f64 = if ((r % 2) == 0) 1.0 else -1.0;
        gu_scales[r] = f64ToF16Bits(sign * (0.002 + 0.0002 * @as(f64, @floatFromInt(r % 19))));
        for (0..hidden) |j| gu_codes[r * hidden + j] = @intCast(xs32(&rng) % 16);
        packV5I4CodesToBytes(gu_codes[r * hidden ..][0..hidden], gu_packed[r * gu_row_bytes ..][0..gu_row_bytes]);
    }
    for (0..hidden) |r| {
        const sign: f64 = if ((r % 3) == 0) -1.0 else 1.0;
        dn_scales[r] = f64ToF16Bits(sign * (0.002 + 0.0002 * @as(f64, @floatFromInt(r % 15))));
        for (0..inter) |j| dn_codes[r * inter + j] = @intCast(xs32(&rng) % 16);
        packV5I4CodesToBytes(dn_codes[r * inter ..][0..inter], dn_packed[r * dn_row_bytes ..][0..dn_row_bytes]);
    }

    // FP64 reference oracle (with exact per-128 i8 quantization)
    const x_i8_ref = try allocator.alloc(i8, hidden);
    defer allocator.free(x_i8_ref);
    var x_sc_ref: [hidden / 128]f64 = undefined;
    for (0..(hidden / 128)) |t| {
        var tile: [128]f64 = undefined;
        for (0..128) |j| tile[j] = f16BitsToF64(x_f16[t * 128 + j]);
        fwht128InplaceF64(&tile);
        var amax: f64 = 0.0;
        for (tile) |v| amax = @max(amax, @abs(v));
        x_sc_ref[t] = amax / 127.0;
        const inv = if (amax > 0.0) (127.0 / amax) else 0.0;
        for (0..128) |j| {
            x_i8_ref[t * 128 + j] = @intFromFloat(std.math.clamp(@round(tile[j] * inv), -127.0, 127.0));
        }
    }

    const gu_ref = try allocator.alloc(f64, 2 * inter);
    defer allocator.free(gu_ref);
    for (0..(2 * inter)) |r| {
        var row_acc: f64 = 0.0;
        for (0..(hidden / 128)) |t| {
            var tile_i64: i64 = 0;
            for (0..128) |j| {
                const idx = t * 128 + j;
                const w_i8 = kernels_isa.GAUSS_LM_I8_4[gu_codes[r * hidden + idx]];
                tile_i64 += @as(i64, x_i8_ref[idx]) * @as(i64, w_i8);
            }
            row_acc += @as(f64, @floatFromInt(tile_i64)) * x_sc_ref[t];
        }
        gu_ref[r] = row_acc * f16BitsToF64(gu_scales[r]);
    }

    const mid_i8_ref = try allocator.alloc(i8, inter);
    defer allocator.free(mid_i8_ref);
    var mid_sc_ref: [inter / 128]f64 = undefined;
    for (0..(inter / 128)) |t| {
        var tile: [128]f64 = undefined;
        for (0..128) |j| {
            const idx = t * 128 + j;
            tile[j] = f16BitsToF64(f64ToF16Bits(swigluSoftcapF64(gu_ref[idx], gu_ref[inter + idx], 7.0, 7.0)));
        }
        fwht128InplaceF64(&tile);
        var amax: f64 = 0.0;
        for (tile) |v| amax = @max(amax, @abs(v));
        mid_sc_ref[t] = amax / 127.0;
        const inv = if (amax > 0.0) (127.0 / amax) else 0.0;
        for (0..128) |j| {
            mid_i8_ref[t * 128 + j] = @intFromFloat(std.math.clamp(@round(tile[j] * inv), -127.0, 127.0));
        }
    }

    const out_ref = try allocator.alloc(f64, hidden);
    defer allocator.free(out_ref);
    for (0..hidden) |r| {
        var row_acc: f64 = 0.0;
        for (0..(inter / 128)) |t| {
            var tile_i64: i64 = 0;
            for (0..128) |j| {
                const idx = t * 128 + j;
                const w_i8 = kernels_isa.GAUSS_LM_I8_4[dn_codes[r * inter + idx]];
                tile_i64 += @as(i64, mid_i8_ref[idx]) * @as(i64, w_i8);
            }
            row_acc += @as(f64, @floatFromInt(tile_i64)) * mid_sc_ref[t];
        }
        out_ref[r] = row_acc * f16BitsToF64(dn_scales[r]);
    }

    const scratch_f16 = try allocator.alloc(u16, inter);
    defer allocator.free(scratch_f16);
    const scratch_f32 = try allocator.alloc(f32, 2 * inter + @max(hidden, inter) / 128);
    defer allocator.free(scratch_f32);
    const scratch_i8 = try allocator.alloc(i8, @max(hidden, inter));
    defer allocator.free(scratch_i8);
    const out_f32 = try allocator.alloc(f32, hidden);
    defer allocator.free(out_f32);

    const p1 = try ThreadPool.init(allocator, 1);
    defer p1.deinit();
    const p4 = try ThreadPool.init(allocator, 4);
    defer p4.deinit();

    var baseline: ?[]f32 = null;
    defer if (baseline) |b| allocator.free(b);

    for ([_]*ThreadPool{ p1, p4 }) |pool| {
        inline for ([_]comptime_int{ 4, 8, 16 }) |W| {
            const vt = kernels_isa.makeVtable(W);
            computeColdExpertHi2V5(
                pool,
                &vt,
                x_f16.ptr,
                gu_packed.ptr,
                gu_scales.ptr,
                dn_packed.ptr,
                dn_scales.ptr,
                hidden,
                inter,
                7.0,
                7.0,
                out_f32.ptr,
                scratch_f16,
                scratch_f32,
                scratch_i8,
            );
            try std.testing.expect(relL2(out_f32, out_ref) < 2e-3);
            if (baseline == null) {
                baseline = try allocator.dupe(f32, out_f32);
            } else {
                for (baseline.?, out_f32) |bv, ov| {
                    try std.testing.expectApproxEqAbs(bv, ov, 1e-4);
                }
            }
        }
    }
}
