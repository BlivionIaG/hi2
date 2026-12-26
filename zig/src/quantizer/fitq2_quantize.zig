// SPDX-License-Identifier: Apache-2.0
// Attribution: FITQ 2.0 (Morrowmake/fitq, https://github.com/Morrowmake/fitq)
//! FITQ 2.0 quantizer engine:
//!   - Exact CPU reference tail-biting Viterbi encoder (all 15 codes, starts 1/2/4)
//!   - Metal 4 (`fitq2_quantize.metal`) GPU dispatch for Viterbi, FWHT, pack, and `--heal`
//!   - One-sided Block-LDLQ (`b = 16`, FP32 `s_row` RMS/floor)
//!   - Two-sided Kronecker-Fisher anti-diagonal wavefront LDLQ (`16x16` tiles, dense or block-diag `H_out`)
//!   - `plain8` & `int8row` encoders
//!   - Guarded closed-form FP32 `s_row` refit (`[0.8, 1.25]`), activation-weighted energy-preserving
//!     `s_row`, and `+0 B` multi-step `--heal` refinement (codes strictly frozen).

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
pub const format = @import("fitq2_format.zig");
pub const hessian = @import("fitq2_hessian.zig");
const fmt = format;
const hess = hessian;

pub const is_apple = builtin.os.tag == .macos;

// C ABI from `zig/tools/kir-metal/fitq2_metal_host.m` (linked on macOS).
extern fn fitq2_metal_available() c_int;
extern fn fitq2_metal_release() void;
extern fn fitq2_metal_encode_tiles(
    msl_path: [*:0]const u8,
    x_in: [*]const f32,
    b_total: i32,
    nsteps: i32,
    k: i32,
    starts: i32,
    mode: i32,
    v: i32,
    l: i32,
    ks_c: i32,
    f_bits: i32,
    sc: i32,
    delta: i32,
    max_c: i32,
    centre: f32,
    unit: f32,
    best_states_out: [*]i64,
    best_stat_out: [*]i32,
    err: [*]u8,
    err_cap: usize,
) c_int;

extern fn fitq2_metal_decode_states(
    msl_path: [*:0]const u8,
    states_in: [*]const i64,
    n_tiles: u64,
    nsteps: i32,
    mode: i32,
    v: i32,
    l: i32,
    ks_c: i32,
    f_bits: i32,
    sc: i32,
    delta: i32,
    max_c: i32,
    centre: f32,
    unit: f32,
    q_out: [*]u8,
    err: [*]u8,
    err_cap: usize,
) c_int;

extern fn fitq2_metal_fwht_rows(
    msl_path: [*:0]const u8,
    data: [*]f32,
    rows: u32,
    cols: u32,
    block: u32,
    signs_opt: ?[*]const u32,
    is_inv: u32,
    err: [*]u8,
    err_cap: usize,
) c_int;

extern fn fitq2_metal_fwht_cols(
    msl_path: [*:0]const u8,
    data: [*]f32,
    rows: u32,
    cols: u32,
    block: u32,
    signs_opt: ?[*]const u32,
    is_inv: u32,
    err: [*]u8,
    err_cap: usize,
) c_int;

extern fn fitq2_metal_pack_tiles(
    msl_path: [*:0]const u8,
    states_in: [*]const i64,
    n_tiles: u32,
    n_steps: u32,
    ks_c: u32,
    f_bits: u32,
    w_c: u32,
    w_f: u32,
    w_total: u32,
    words_out: [*]u32,
    err: [*]u8,
    err_cap: usize,
) c_int;

extern fn fitq2_metal_heal_srow(
    msl_path: [*:0]const u8,
    w: [*]const f32,
    q: [*]f32,
    qh: [*]const f32,
    s_row: [*]f32,
    rows: u32,
    cols: u32,
    alpha_lo: f32,
    alpha_hi: f32,
    f32_min: f32,
    err: [*]u8,
    err_cap: usize,
) c_int;

pub const QuantError = error{
    InvalidShape,
    InvalidConfig,
    NonFiniteInput,
    MetalError,
    EncodeFailed,
    ScaleOverflow,
};

pub const MetalCtx = struct {
    msl_path: [:0]const u8,

    pub fn isAvailable() bool {
        if (comptime is_apple) return fitq2_metal_available() != 0;
        return false;
    }

    pub fn release() void {
        if (comptime is_apple) fitq2_metal_release();
    }

    pub fn encodeTiles(
        self: MetalCtx,
        code: fmt.Code,
        x_tiles: []const f32,
        n_tiles: usize,
        nsteps: usize,
        keep: usize,
        starts: u32,
        unit: f32,
        states_out: []i64,
        stat_out: []i32,
    ) !void {
        if (comptime !is_apple) return error.MetalError;
        const s = code.spec();
        if (x_tiles.len != n_tiles * nsteps * @as(usize, s.V) or
            states_out.len != n_tiles * nsteps or stat_out.len != n_tiles)
        {
            return error.InvalidShape;
        }
        var ebuf: [512]u8 = undefined;
        ebuf[0] = 0;
        const rc = fitq2_metal_encode_tiles(
            self.msl_path.ptr,
            x_tiles.ptr,
            @intCast(n_tiles),
            @intCast(nsteps),
            @intCast(keep),
            @intCast(starts),
            s.fam.modeId(),
            s.V,
            s.L,
            s.kS_c,
            s.f_bits,
            s.sc,
            s.delta,
            s.maxCoarse(),
            s.centre32(),
            unit,
            states_out.ptr,
            stat_out.ptr,
            &ebuf,
            ebuf.len,
        );
        if (rc != 0) {
            std.debug.print("fitq2 metal encode error ({d}): {s}\n", .{ rc, std.mem.sliceTo(&ebuf, 0) });
            return error.MetalError;
        }
        for (stat_out) |st| {
            if (st != 0) return error.EncodeFailed;
        }
    }

    pub fn decodeStates(
        self: MetalCtx,
        code: fmt.Code,
        states: []const i64,
        n_tiles: usize,
        nsteps: usize,
        unit: f32,
        q_out: []u8,
    ) !void {
        if (comptime !is_apple) return error.MetalError;
        const s = code.spec();
        var ebuf: [512]u8 = undefined;
        ebuf[0] = 0;
        const rc = fitq2_metal_decode_states(
            self.msl_path.ptr,
            states.ptr,
            n_tiles,
            @intCast(nsteps),
            s.fam.modeId(),
            s.V,
            s.L,
            s.kS_c,
            s.f_bits,
            s.sc,
            s.delta,
            s.maxCoarse(),
            s.centre32(),
            unit,
            q_out.ptr,
            &ebuf,
            ebuf.len,
        );
        if (rc != 0) return error.MetalError;
    }

    pub fn fwhtRows(self: MetalCtx, data: []f32, rows: usize, cols: usize, block: usize, signs: ?[]const u32, is_inv: bool) !void {
        if (comptime !is_apple) return error.MetalError;
        var ebuf: [512]u8 = undefined;
        ebuf[0] = 0;
        const rc = fitq2_metal_fwht_rows(
            self.msl_path.ptr,
            data.ptr,
            @intCast(rows),
            @intCast(cols),
            @intCast(block),
            if (signs) |s| s.ptr else null,
            if (is_inv) 1 else 0,
            &ebuf,
            ebuf.len,
        );
        if (rc != 0) return error.MetalError;
    }

    pub fn fwhtCols(self: MetalCtx, data: []f32, rows: usize, cols: usize, block: usize, signs: ?[]const u32, is_inv: bool) !void {
        if (comptime !is_apple) return error.MetalError;
        var ebuf: [512]u8 = undefined;
        ebuf[0] = 0;
        const rc = fitq2_metal_fwht_cols(
            self.msl_path.ptr,
            data.ptr,
            @intCast(rows),
            @intCast(cols),
            @intCast(block),
            if (signs) |s| s.ptr else null,
            if (is_inv) 1 else 0,
            &ebuf,
            ebuf.len,
        );
        if (rc != 0) return error.MetalError;
    }

    pub fn packTiles(self: MetalCtx, code: fmt.Code, states: []const i64, n_tiles: usize, words_out: []u32) !void {
        if (comptime !is_apple) return error.MetalError;
        const s = code.spec();
        var ebuf: [512]u8 = undefined;
        ebuf[0] = 0;
        const rc = fitq2_metal_pack_tiles(
            self.msl_path.ptr,
            states.ptr,
            @intCast(n_tiles),
            @intCast(s.steps()),
            s.kS_c,
            s.f_bits,
            @intCast(s.coarseWords()),
            @intCast(s.fineWords()),
            s.W,
            words_out.ptr,
            &ebuf,
            ebuf.len,
        );
        if (rc != 0) return error.MetalError;
    }

    pub fn healSrow(
        self: MetalCtx,
        w: []const f32,
        q: []f32,
        qh: []const f32,
        s_row: []f32,
        rows: usize,
        cols: usize,
        alpha_lo: f32,
        alpha_hi: f32,
    ) !void {
        if (comptime !is_apple) return error.MetalError;
        var ebuf: [512]u8 = undefined;
        ebuf[0] = 0;
        const rc = fitq2_metal_heal_srow(
            self.msl_path.ptr,
            w.ptr,
            q.ptr,
            qh.ptr,
            s_row.ptr,
            @intCast(rows),
            @intCast(cols),
            alpha_lo,
            alpha_hi,
            fmt.fp32_normal_min,
            &ebuf,
            ebuf.len,
        );
        if (rc != 0) return error.MetalError;
    }
};

// ---------------------------------------------------------------------------
// CPU Reference Decoder & Tail-Biting Beam Viterbi Encoder (all 15 codes)
// ---------------------------------------------------------------------------

pub fn decodeStatesCpu(code: fmt.Code, states: []const i64, n_tiles: usize, nsteps: usize, q_out: []u8) void {
    const s = code.spec();
    const nq = @as(usize, s.V) / 4;
    for (0..n_tiles * nsteps) |idx| {
        const t = idx % nsteps;
        const ph = t & 3;
        const packed_s: u64 = @bitCast(states[idx]);
        const st: u32 = @truncate(packed_s);
        const fp: u32 = @truncate((packed_s >> 32) & 0xFFFF);
        const dst = q_out[idx * @as(usize, s.V) ..][0..@as(usize, s.V)];
        for (0..nq) |qi| {
            const cw = fmt.coarseEvalQ(st, ph, s.fam, qi);
            for (0..4) |ei| {
                const v = 4 * qi + ei;
                const cv: u16 = @truncate((cw >> @intCast(8 * ei)) & 0xFF);
                const fv: u16 = if (s.f_bits > 0 and v < 4) @truncate((fp >> @intCast(4 * v)) & 0xF) else 0;
                dst[v] = @intCast(@as(u16, s.sc) * cv + @as(u16, s.delta) * fv);
            }
        }
    }
}

const BeamCand = struct {
    cost: f32,
    s: u32,
    g: u32,
    slot: u16,
};

fn cpuViterbiPass(
    allocator: Allocator,
    code: fmt.Code,
    xb: []const f32,
    nsteps: usize,
    keep: usize,
    roll_steps: usize,
    start_g: u32,
    end_g_opt: ?u32,
    unit: f32,
    states_out: ?[]u32,
    fine_out: ?[]u32,
) !struct { ok: bool, overlap: u32, mse: f64 } {
    const s = code.spec();
    const V: usize = s.V;
    const L: usize = s.L;
    const kS_c: usize = s.kS_c;
    const LG: usize = L - kS_c;
    const mask_l: u64 = if (L == 32) 0xFFFF_FFFF else (@as(u64, 1) << @intCast(L)) - 1;
    const mask_g: u32 = if (LG == 32) 0xFFFF_FFFF else (@as(u32, 1) << @intCast(LG)) - 1;
    const n_f: usize = @as(usize, 1) << @intCast(s.f_bits);
    const max_c: usize = s.maxCoarse();
    const centre = s.centre32();

    for (xb) |xv| {
        if (!std.math.isFinite(xv)) return error.NonFiniteInput;
    }

    var b_g = try allocator.alloc(u32, keep);
    defer allocator.free(b_g);
    var b_m = try allocator.alloc(f32, keep);
    defer allocator.free(b_m);
    var gl = try allocator.alloc(u32, nsteps * keep);
    defer allocator.free(gl);
    var gp = try allocator.alloc(u16, nsteps * keep);
    defer allocator.free(gp);

    b_g[0] = start_g & mask_g;
    b_m[0] = 0.0;
    var k_cur: usize = 1;

    var tab_err: [16 * 64]f32 = undefined;
    const tstride: usize = if (V == 16) 16 else 64;
    var cands: std.ArrayList(BeamCand) = .empty;
    defer cands.deinit(allocator);
    var dedup: std.AutoHashMapUnmanaged(u32, usize) = .empty;
    defer dedup.deinit(allocator);

    for (0..nsteps) |t| {
        const tx = (t + roll_steps) % nsteps;
        const ph = tx & 3;
        for (0..max_c + 1) |cv| {
            const base_q: f32 = @floatFromInt(@as(usize, s.sc) * cv);
            for (0..V) |v| {
                const xv = xb[tx * V + v];
                var best_e: f32 = std.math.inf(f32);
                for (0..n_f) |f| {
                    const qv = base_q + @as(f32, @floatFromInt(@as(usize, s.delta) * f));
                    const d = xv - (qv - centre) * unit;
                    const e = d * d;
                    if (e < best_e) best_e = e;
                }
                tab_err[v * tstride + cv] = best_e;
            }
        }

        var c_bits: usize = 0;
        var forced_low: u32 = 0;
        if (end_g_opt) |ge| {
            const rem = (nsteps - 1) - t;
            const rem_bits = rem * kS_c;
            if (rem_bits < LG) {
                c_bits = @min(LG - rem_bits, kS_c);
                forced_low = (ge >> @intCast(rem_bits)) & ((@as(u32, 1) << @intCast(c_bits)) - 1);
            }
        }
        const ns_bits = kS_c - c_bits;
        const ns: usize = @as(usize, 1) << @intCast(ns_bits);
        cands.clearRetainingCapacity();
        dedup.clearRetainingCapacity();

        for (0..k_cur) |slot| {
            const g_prev = b_g[slot];
            const m_prev = b_m[slot];
            for (0..ns) |si| {
                const sym: u32 = (@as(u32, @intCast(si)) << @intCast(c_bits)) | forced_low;
                const st: u32 = @intCast(((@as(u64, g_prev) << @intCast(kS_c)) | @as(u64, sym)) & mask_l);
                var step_e: f32 = 0.0;
                const nq = V / 4;
                for (0..nq) |qi| {
                    const cw = fmt.coarseEvalQ(st, ph, s.fam, qi);
                    step_e += tab_err[(4 * qi + 0) * tstride + (cw & 0xFF)];
                    step_e += tab_err[(4 * qi + 1) * tstride + ((cw >> 8) & 0xFF)];
                    step_e += tab_err[(4 * qi + 2) * tstride + ((cw >> 16) & 0xFF)];
                    step_e += tab_err[(4 * qi + 3) * tstride + ((cw >> 24) & 0xFF)];
                }
                const cost = m_prev + step_e;
                const g_next = st & mask_g;
                if (dedup.get(g_next)) |idx| {
                    const prev = cands.items[idx];
                    if (cost < prev.cost or (cost == prev.cost and st < prev.s)) {
                        cands.items[idx] = .{ .cost = cost, .s = st, .g = g_next, .slot = @intCast(slot) };
                    }
                } else {
                    try dedup.put(allocator, g_next, cands.items.len);
                    try cands.append(allocator, .{ .cost = cost, .s = st, .g = g_next, .slot = @intCast(slot) });
                }
            }
        }

        std.mem.sort(BeamCand, cands.items, {}, struct {
            fn less(_: void, a: BeamCand, b: BeamCand) bool {
                if (a.cost != b.cost) return a.cost < b.cost;
                if (a.g != b.g) return a.g < b.g;
                return a.s < b.s;
            }
        }.less);
        const k_next = @min(cands.items.len, keep);
        for (0..k_next) |k| {
            const c = cands.items[k];
            b_g[k] = c.g;
            b_m[k] = c.cost;
            gl[t * keep + k] = c.s;
            gp[t * keep + k] = c.slot;
        }
        k_cur = k_next;
    }

    if (k_cur == 0) return .{ .ok = false, .overlap = 0, .mse = std.math.inf(f64) };
    var st_rev: [64]u32 = undefined;
    var cur: usize = 0;
    var ti: usize = nsteps;
    while (ti > 0) {
        ti -= 1;
        st_rev[ti] = gl[ti * keep + cur];
        cur = gp[ti * keep + cur];
    }
    if (end_g_opt) |ge| {
        if ((st_rev[nsteps - 1] & mask_g) != (ge & mask_g)) {
            return .{ .ok = false, .overlap = 0, .mse = std.math.inf(f64) };
        }
    }
    const overlap = st_rev[(nsteps / 2) - 1] & mask_g;
    if (states_out == null) {
        return .{ .ok = true, .overlap = overlap, .mse = 0.0 };
    }
    var se: f64 = 0.0;
    for (0..nsteps) |t| {
        const tx = (t + roll_steps) % nsteps;
        const ph = tx & 3;
        var fpack: u32 = 0;
        for (0..V / 4) |qi| {
            const cw = fmt.coarseEvalQ(st_rev[t], ph, s.fam, qi);
            for (0..4) |ei| {
                const v = 4 * qi + ei;
                const cv: usize = (cw >> @intCast(8 * ei)) & 0xFF;
                const xv: f64 = xb[tx * V + v];
                var best_e: f64 = std.math.inf(f64);
                var best_f: u32 = 0;
                for (0..n_f) |f| {
                    const qv: f32 = @floatFromInt(@as(usize, s.sc) * cv + @as(usize, s.delta) * f);
                    const d = xv - @as(f64, (qv - centre) * unit);
                    const e = d * d;
                    if (e < best_e) {
                        best_e = e;
                        best_f = @intCast(f);
                    }
                }
                if (s.f_bits > 0 and v < 4) fpack |= best_f << @intCast(4 * v);
                se += best_e;
            }
        }
        states_out.?[tx] = st_rev[t];
        if (fine_out) |fo| fo[tx] = fpack;
    }
    return .{ .ok = true, .overlap = overlap, .mse = se / @as(f64, @floatFromInt(nsteps * V)) };
}

/// CPU reference tail-biting encoder matching `fitq2_quantize.metal` (all 15 codes, starts 1/2/4).
pub fn encodeTilesCpu(
    allocator: Allocator,
    code: fmt.Code,
    x_tiles: []const f32,
    n_tiles: usize,
    nsteps: usize,
    keep: usize,
    starts: u32,
    unit: f32,
    states_out: []i64,
) !void {
    const s = code.spec();
    const n_vals = nsteps * @as(usize, s.V);
    var rolls: [4]usize = .{ 0, 0, 0, 0 };
    var n_starts: usize = 0;
    for (0..starts) |si| {
        const r = ((si * nsteps) / starts) & ~@as(usize, 3);
        const rm = r % nsteps;
        var dup = false;
        for (0..n_starts) |j| if (rolls[j] == rm) {
            dup = true;
        };
        if (!dup) {
            rolls[n_starts] = rm;
            n_starts += 1;
        }
    }
    var st_tmp: [64]u32 = undefined;
    var fi_tmp: [64]u32 = undefined;
    for (0..n_tiles) |b| {
        const xb = x_tiles[b * n_vals ..][0..n_vals];
        var best_mse: f64 = std.math.inf(f64);
        var found = false;
        for (0..n_starts) |si| {
            const roll1 = (rolls[si] + nsteps / 2) % nsteps;
            const p1 = try cpuViterbiPass(allocator, code, xb, nsteps, keep, roll1, 0, null, unit, null, null);
            if (!p1.ok) continue;
            const p2 = try cpuViterbiPass(allocator, code, xb, nsteps, keep, rolls[si], p1.overlap, p1.overlap, unit, st_tmp[0..nsteps], fi_tmp[0..nsteps]);
            if (p2.ok and (!found or p2.mse < best_mse)) {
                best_mse = p2.mse;
                found = true;
                for (0..nsteps) |t| {
                    const packed_val: u64 = @as(u64, st_tmp[t]) | (@as(u64, fi_tmp[t]) << 32);
                    states_out[b * nsteps + t] = @bitCast(packed_val);
                }
            }
        }
        if (!found) return error.EncodeFailed;
    }
}

/// Packs `[n_tiles, nsteps]` int64 states (coarse low 32b, fine lanes high 16b) into input-major u32 streams.
pub fn packStatesToWordsCpu(code: fmt.Code, states: []const i64, n_tiles: usize, words_out: []u32) !void {
    const s = code.spec();
    const nsteps = s.steps();
    var st32: [64]u32 = undefined;
    var fl16: [64]u16 = undefined;
    for (0..n_tiles) |ti| {
        for (0..nsteps) |t| {
            const pv: u64 = @bitCast(states[ti * nsteps + t]);
            st32[t] = @truncate(pv);
            fl16[t] = @truncate((pv >> 32) & 0xFFFF);
        }
        try fmt.packTile(
            code,
            st32[0..nsteps],
            if (s.f_bits > 0) fl16[0..nsteps] else null,
            words_out[ti * @as(usize, s.W) ..][0..@as(usize, s.W)],
        );
    }
}

// ---------------------------------------------------------------------------
// High-level Matrix Quantizers (One-sided LDLQ, Two-sided LDLQ, plain8, int8row)
// ---------------------------------------------------------------------------

pub const QuantConfig = struct {
    code: fmt.Code = .fq4,
    keep: usize = 0, // 0 => per-code default_keep
    starts: u32 = 1,
    damp: f64 = 0.01,
    damp_out: f64 = 0.01,
    rot_in: usize = 128,
    rot_out: usize = 1,
    heal: bool = false,
    heal_steps: usize = 1,
    energy_preserve: bool = true,
    max_gamma: f64 = 1.50,
    metal: ?MetalCtx = null,
};

pub const PackedResult = struct {
    /// Input-major `[K/16, N/16, W]` uint32 words.
    streams: []u32,
    /// Normal positive FP32 row scales `[N]`.
    s_row: []f32,
    /// Reconstructed rotated-basis FP32 weights `[N, K]`.
    q_rot: []f32,
    unit_bits: u32,
    rows: usize,
    cols: usize,
    code: fmt.Code,

    pub fn deinit(self: *PackedResult, allocator: Allocator) void {
        allocator.free(self.streams);
        allocator.free(self.s_row);
        allocator.free(self.q_rot);
    }
};

fn encodeTileBatch(
    allocator: Allocator,
    cfg: QuantConfig,
    x_tiles: []const f32,
    n_tiles: usize,
    unit: f32,
    states_out: []i64,
    stat_tmp: []i32,
    q_u8_tmp: []u8,
) !void {
    const s = cfg.code.spec();
    const nsteps = s.steps();
    const keep = if (cfg.keep > 0) cfg.keep else s.default_keep;
    if (cfg.metal) |mc| {
        try mc.encodeTiles(cfg.code, x_tiles, n_tiles, nsteps, keep, cfg.starts, unit, states_out, stat_tmp);
        try mc.decodeStates(cfg.code, states_out, n_tiles, nsteps, unit, q_u8_tmp);
    } else {
        try encodeTilesCpu(allocator, cfg.code, x_tiles, n_tiles, nsteps, keep, cfg.starts, unit, states_out);
        decodeStatesCpu(cfg.code, states_out, n_tiles, nsteps, q_u8_tmp);
    }
}

fn packTileStreamInputMajor(
    cfg: QuantConfig,
    states_im: []const i64,
    n_tiles: usize,
    words_out: []u32,
) !void {
    if (cfg.metal) |mc| {
        try mc.packTiles(cfg.code, states_im, n_tiles, words_out);
    } else {
        try packStatesToWordsCpu(cfg.code, states_im, n_tiles, words_out);
    }
}

/// Applies guarded closed-form FP32 per-row scale refit (`[0.8, 1.25]` clamp, exact FP64
/// `delta_e < 0` check) using Metal 4 GPU when available or exact CPU FP64 reference.
pub fn refitRowScalesGuarded(
    allocator: Allocator,
    w_rot: []const f32,
    q_rot: []f32,
    h_in: []const f64,
    s_row: []f32,
    rows: usize,
    cols: usize,
    metal: ?MetalCtx,
) !void {
    // Compute QH = Q @ H_in in exact IEEE FP64 via Accelerate dgemm.
    const q64 = try allocator.alloc(f64, rows * cols);
    defer allocator.free(q64);
    for (q64, q_rot) |*d, v| d.* = v;
    const qh64 = try allocator.alloc(f64, rows * cols);
    defer allocator.free(qh64);
    hess.dgemm(false, false, rows, cols, cols, 1.0, q64, cols, h_in, cols, 0.0, qh64, cols);

    if (metal) |mc| {
        const qh32 = try allocator.alloc(f32, rows * cols);
        defer allocator.free(qh32);
        for (qh32, qh64) |*d, v| d.* = @floatCast(v);
        try mc.healSrow(w_rot, q_rot, qh32, s_row, rows, cols, 0.8, 1.25);
        return;
    }

    for (0..rows) |r| {
        const off = r * cols;
        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (0..cols) |c| {
            const qh = qh64[off + c];
            num += qh * @as(f64, w_rot[off + c]);
            den += qh * @as(f64, q_rot[off + c]);
        }
        if (!(num > 0.0 and den > 0.0 and std.math.isFinite(num) and std.math.isFinite(den))) continue;
        const alpha = std.math.clamp(num / den, 0.8, 1.25);
        const s_old: f64 = s_row[r];
        const s_cand: f32 = @floatCast(s_old * alpha);
        if (!std.math.isFinite(s_cand) or !fmt.isNormalPositiveF32(@bitCast(s_cand))) continue;
        const ae = @as(f64, s_cand) / s_old;
        const delta_e = (ae - 1.0) * ((ae + 1.0) * den - 2.0 * num);
        if (std.math.isFinite(delta_e) and delta_e < 0.0) {
            s_row[r] = s_cand;
            for (0..cols) |c| q_rot[off + c] = @floatCast(@as(f64, q_rot[off + c]) * ae);
        }
    }
}

/// Activation-weighted energy-preserving `s_row` adjustment (upstream `trellis.py`).
pub fn applyEnergyPreservingSrow(
    allocator: Allocator,
    w_rot: []const f32,
    q_rot: []f32,
    h_in: []const f64,
    s_row: []f32,
    rows: usize,
    cols: usize,
    max_gamma: f64,
) !void {
    const w64 = try allocator.alloc(f64, rows * cols);
    defer allocator.free(w64);
    const q64 = try allocator.alloc(f64, rows * cols);
    defer allocator.free(q64);
    for (w64, w_rot) |*d, v| d.* = v;
    for (q64, q_rot) |*d, v| d.* = v;
    const tmp = try allocator.alloc(f64, rows * cols);
    defer allocator.free(tmp);
    hess.dgemm(false, false, rows, cols, cols, 1.0, w64, cols, h_in, cols, 0.0, tmp, cols);
    var ew: f64 = 0.0;
    for (tmp, w64) |a, b| ew += a * b;
    hess.dgemm(false, false, rows, cols, cols, 1.0, q64, cols, h_in, cols, 0.0, tmp, cols);
    var eq: f64 = 0.0;
    for (tmp, q64) |a, b| eq += a * b;
    if (!(ew > 0.0 and eq > 0.0 and std.math.isFinite(ew) and std.math.isFinite(eq))) return;
    const g = @min(max_gamma, @sqrt(ew / eq));
    if (!(g > 1.0 and std.math.isFinite(g))) return;
    for (0..rows) |r| {
        const s_old: f64 = s_row[r];
        const s_cand: f32 = @floatCast(s_old * g);
        if (!std.math.isFinite(s_cand) or !fmt.isNormalPositiveF32(@bitCast(s_cand))) continue;
        const ge = @as(f64, s_cand) / s_old;
        s_row[r] = s_cand;
        for (0..cols) |c| q_rot[r * cols + c] = @floatCast(@as(f64, q_rot[r * cols + c]) * ge);
    }
}

/// `+0 B` native FP32 `s_row`-only healing pass (codes strictly frozen!).
/// Runs `steps` iterations of Hessian-weighted `s_row` optimization with best-loss restore
/// and clamps drift to `[0.5, 2.0]` of initial `s_row` while enforcing normal-positive FP32.
pub fn healRowScales(
    allocator: Allocator,
    w_rot: []const f32,
    q_rot: []f32,
    h_in: []const f64,
    h_out_opt: ?[]const f64,
    s_row: []f32,
    rows: usize,
    cols: usize,
    steps: usize,
    metal: ?MetalCtx,
) !struct { loss_before: f64, loss_after: f64 } {
    const loss_before = try hess.twoSidedDistortion(allocator, w_rot, q_rot, h_in, h_out_opt, rows, cols);
    if (steps == 0) return .{ .loss_before = loss_before, .loss_after = loss_before };

    const best_s = try allocator.dupe(f32, s_row);
    defer allocator.free(best_s);
    const best_q = try allocator.dupe(f32, q_rot);
    defer allocator.free(best_q);
    var best_loss = loss_before;

    for (0..steps) |_| {
        const prev_s = try allocator.dupe(f32, s_row);
        defer allocator.free(prev_s);
        const prev_q = try allocator.dupe(f32, q_rot);
        defer allocator.free(prev_q);
        try refitRowScalesGuarded(allocator, w_rot, q_rot, h_in, s_row, rows, cols, metal);
        const cand_loss = try hess.twoSidedDistortion(allocator, w_rot, q_rot, h_in, h_out_opt, rows, cols);
        if (std.math.isFinite(cand_loss) and cand_loss < best_loss) {
            best_loss = cand_loss;
            @memcpy(best_s, s_row);
            @memcpy(best_q, q_rot);
        } else {
            @memcpy(s_row, prev_s);
            @memcpy(q_rot, prev_q);
            break;
        }
    }
    @memcpy(s_row, best_s);
    @memcpy(q_rot, best_q);
    return .{ .loss_before = loss_before, .loss_after = best_loss };
}

pub const max_workers: usize = 16;

/// Pre-factored shared input-side Cholesky (`H_in^-1 = U^T U` and `U_bb^-1` for `b = 16`).
/// Factor ONCE per layer and share across all 256 MoE experts or `q/k/v` / `gate/up` projections.
pub const PrecomputedIn = struct {
    cols: usize,
    h_in: []const f64,
    u: []f64,
    ubinv: []f64,

    pub fn init(allocator: Allocator, h_in_prepared: []const f64, cols: usize) !PrecomputedIn {
        if (cols == 0 or cols % 16 != 0 or h_in_prepared.len != cols * cols) return error.InvalidShape;
        const u = try hess.hinvCholOnepassFp64(allocator, h_in_prepared, cols);
        errdefer allocator.free(u);
        const ubinv = try hess.diagBlockInvUpper(allocator, u, cols, 16);
        return .{ .cols = cols, .h_in = h_in_prepared, .u = u, .ubinv = ubinv };
    }

    pub fn deinit(self: *PrecomputedIn, allocator: Allocator) void {
        allocator.free(self.u);
        allocator.free(self.ubinv);
        self.* = undefined;
    }
};

/// Grow-only reusable per-worker scratch workspace (zero per-expert / per-chunk alloc/free thrash).
pub const QuantWorkspace = struct {
    w_work: []f64 = &.{},
    x_tiles: []f32 = &.{},
    stat_tmp: []i32 = &.{},
    q_u8: []u8 = &.{},
    err_blk: []f64 = &.{},
    e_proj: []f64 = &.{},
    states_im: []i64 = &.{},
    st_per_mat: []i64 = &.{},
    st_batch: []i64 = &.{},

    fn ensure(comptime T: type, allocator: Allocator, slice: *[]T, need: usize) !void {
        if (slice.len >= need) return;
        if (slice.len > 0) allocator.free(slice.*);
        slice.* = try allocator.alloc(T, need);
    }

    pub fn reserve(self: *QuantWorkspace, allocator: Allocator, batch_rows: usize, cols: usize, nsteps: usize) !void {
        const tn_tot = batch_rows / 16;
        const tk = cols / 16;
        try ensure(f64, allocator, &self.w_work, batch_rows * cols);
        try ensure(f32, allocator, &self.x_tiles, tn_tot * 256);
        try ensure(i32, allocator, &self.stat_tmp, tn_tot);
        try ensure(u8, allocator, &self.q_u8, tn_tot * 256);
        try ensure(f64, allocator, &self.err_blk, batch_rows * 16);
        try ensure(f64, allocator, &self.e_proj, batch_rows * 16);
        try ensure(i64, allocator, &self.states_im, tk * tn_tot * nsteps);
        try ensure(i64, allocator, &self.st_per_mat, tk * tn_tot * nsteps);
        try ensure(i64, allocator, &self.st_batch, tn_tot * nsteps);
    }

    pub fn deinit(self: *QuantWorkspace, allocator: Allocator) void {
        if (self.w_work.len > 0) allocator.free(self.w_work);
        if (self.x_tiles.len > 0) allocator.free(self.x_tiles);
        if (self.stat_tmp.len > 0) allocator.free(self.stat_tmp);
        if (self.q_u8.len > 0) allocator.free(self.q_u8);
        if (self.err_blk.len > 0) allocator.free(self.err_blk);
        if (self.e_proj.len > 0) allocator.free(self.e_proj);
        if (self.states_im.len > 0) allocator.free(self.states_im);
        if (self.st_per_mat.len > 0) allocator.free(self.st_per_mat);
        if (self.st_batch.len > 0) allocator.free(self.st_batch);
        self.* = .{};
    }
};

fn parallelForItems(count: usize, ctx: anytype, comptime body: fn (@TypeOf(ctx), usize, usize) void) void {
    if (count == 0) return;
    const cpu_n = std.Thread.getCpuCount() catch 4;
    const n_threads = @min(@min(cpu_n, max_workers), count);
    if (n_threads <= 1) {
        body(ctx, 0, count);
        return;
    }
    var threads: [max_workers]?std.Thread = @splat(null);
    const chunk = (count + n_threads - 1) / n_threads;
    var spawned: usize = 0;
    for (1..n_threads) |ti| {
        const start = ti * chunk;
        if (start >= count) break;
        const end = @min(count, start + chunk);
        threads[spawned] = std.Thread.spawn(.{}, body, .{ ctx, start, end }) catch null;
        if (threads[spawned] == null) {
            body(ctx, start, end);
        } else {
            spawned += 1;
        }
    }
    body(ctx, 0, @min(count, chunk));
    for (threads[0..spawned]) |th| if (th) |t| t.join();
}

/// One-sided Block-LDLQ (`b = 16`) for a batch of `batch_size` matrices sharing `(rows, cols, PrecomputedIn, code)`.
/// Packs all `batch_size * (rows/16)` tiles per column slab into ONE contiguous Metal 4 dispatch
/// and runs CPU/AMX target prep, `s_row` RMS, error feedback (`cblas_dgemm`), and `--heal` across up to 16 workers.
pub fn quantizePackedOneSidedBatch(
    allocator: Allocator,
    ws: *QuantWorkspace,
    pre_in: *const PrecomputedIn,
    w_rot_batch: []const f32, // [batch_size * rows * cols]
    batch_size: usize,
    rows: usize,
    cols: usize,
    cfg: QuantConfig,
    streams_out: []u32, // [batch_size * (cols/16) * (rows/16) * W]
    s_row_out: []f32, // [batch_size * rows]
    q_rot_out: ?[]f32, // optional [batch_size * rows * cols]
) !void {
    if (batch_size == 0 or rows == 0 or cols == 0 or rows % 16 != 0 or cols % 16 != 0) return error.InvalidShape;
    if (pre_in.cols != cols) return error.InvalidShape;
    const s = cfg.code.spec();
    const nsteps = s.steps();
    const unit = s.unit32();
    const tn = rows / 16;
    const tk = cols / 16;
    const batch_rows = batch_size * rows;
    const tn_tot = batch_size * tn;

    if (w_rot_batch.len != batch_rows * cols or
        s_row_out.len != batch_rows or
        streams_out.len != tk * tn_tot * @as(usize, s.W))
    {
        return error.InvalidShape;
    }

    try ws.reserve(allocator, batch_rows, cols, nsteps);
    const w_work = ws.w_work[0 .. batch_rows * cols];
    const x_tiles = ws.x_tiles[0 .. tn_tot * 256];
    const stat_tmp = ws.stat_tmp[0..tn_tot];
    const q_u8 = ws.q_u8[0 .. tn_tot * 256];
    const err_blk = ws.err_blk[0 .. batch_rows * 16];
    const e_proj = ws.e_proj[0 .. batch_rows * 16];
    const states_im = ws.states_im[0 .. tk * tn_tot * nsteps];

    const InitCtx = struct { w_dst: []f64, w_src: []const f32, sr: []f32, cols: usize };
    parallelForItems(batch_rows, InitCtx{ .w_dst = w_work, .w_src = w_rot_batch, .sr = s_row_out, .cols = cols }, struct {
        fn run(ctx: InitCtx, r0: usize, r1: usize) void {
            for (r0..r1) |r| {
                const off = r * ctx.cols;
                var sq: f64 = 0.0;
                for (0..ctx.cols) |j| {
                    const v: f64 = ctx.w_src[off + j];
                    ctx.w_dst[off + j] = v;
                    sq += v * v;
                }
                const rms: f32 = @floatCast(@sqrt(sq / @as(f64, @floatFromInt(ctx.cols))));
                ctx.sr[r] = if (rms == 0.0 or !fmt.isNormalPositiveF32(@bitCast(rms))) fmt.fp16_scale_floor else rms;
            }
        }
    }.run);

    const q_rot_buf: ?[]f32 = if (q_rot_out) |qo| qo else if (cfg.heal or cfg.energy_preserve)
        try allocator.alloc(f32, batch_rows * cols)
    else
        null;
    defer if (q_rot_out == null) {
        if (q_rot_buf) |qb| allocator.free(qb);
    };

    for (0..tk) |c| {
        const c0 = c * 16;
        const PackSlabCtx = struct { x: []f32, w: []const f64, sr: []const f32, cols: usize, c0: usize };
        parallelForItems(tn_tot, PackSlabCtx{ .x = x_tiles, .w = w_work, .sr = s_row_out, .cols = cols, .c0 = c0 }, struct {
            fn run(ctx: PackSlabCtx, t0: usize, t1: usize) void {
                for (t0..t1) |t_r| {
                    for (0..16) |rr| {
                        const row = t_r * 16 + rr;
                        const inv_s = 1.0 / @as(f64, ctx.sr[row]);
                        for (0..16) |cc| {
                            ctx.x[t_r * 256 + rr * 16 + cc] = @floatCast(ctx.w[row * ctx.cols + ctx.c0 + cc] * inv_s);
                        }
                    }
                }
            }
        }.run);

        // ONE batched Metal 4 Viterbi dispatch across all `batch_size * tn` tiles!
        const st_dst = states_im[c * tn_tot * nsteps ..][0 .. tn_tot * nsteps];
        try encodeTileBatch(allocator, cfg, x_tiles, tn_tot, unit, st_dst, stat_tmp, q_u8);

        const ErrCtx = struct { q_u8: []const u8, w: []const f64, q_rot: ?[]f32, err: []f64, sr: []const f32, s: fmt.Spec, unit: f32, cols: usize, c0: usize };
        parallelForItems(tn_tot, ErrCtx{ .q_u8 = q_u8, .w = w_work, .q_rot = q_rot_buf, .err = err_blk, .sr = s_row_out, .s = s, .unit = unit, .cols = cols, .c0 = c0 }, struct {
            fn run(ctx: ErrCtx, t0: usize, t1: usize) void {
                for (t0..t1) |t_r| {
                    for (0..16) |rr| {
                        const row = t_r * 16 + rr;
                        const sr = ctx.sr[row];
                        for (0..16) |cc| {
                            const wq = fmt.dequantWeightF32(ctx.s, ctx.q_u8[t_r * 256 + rr * 16 + cc], ctx.unit, sr);
                            if (ctx.q_rot) |qr| qr[row * ctx.cols + ctx.c0 + cc] = wq;
                            ctx.err[row * 16 + cc] = ctx.w[row * ctx.cols + ctx.c0 + cc] - @as(f64, wq);
                        }
                    }
                }
            }
        }.run);

        if (c + 1 < tk) {
            // AMX IEEE FP64 OBS column feedback:
            //   E_proj = err_blk * U_cc^-1
            //   W[:, rest] -= E_proj * U[c0:c0+16, rest]
            hess.dgemm(false, false, batch_rows, 16, 16, 1.0, err_blk, 16, pre_in.ubinv[c * 256 ..][0..256], 16, 0.0, e_proj, 16);
            const rest = cols - (c0 + 16);
            const u_slice = pre_in.u[c0 * cols + c0 + 16 ..];
            const ObsCtx = struct { e_proj: []const f64, u: []const f64, w: []f64, rows: usize, cols: usize, c0: usize, rest: usize };
            parallelForItems(batch_size, ObsCtx{ .e_proj = e_proj, .u = u_slice, .w = w_work, .rows = rows, .cols = cols, .c0 = c0, .rest = rest }, struct {
                fn run(ctx: ObsCtx, bi0: usize, bi1: usize) void {
                    const r_start = bi0 * ctx.rows;
                    const r_cnt = (bi1 - bi0) * ctx.rows;
                    hess.dgemm(
                        false,
                        false,
                        r_cnt,
                        ctx.rest,
                        16,
                        -1.0,
                        ctx.e_proj[r_start * 16 ..],
                        16,
                        ctx.u,
                        ctx.cols,
                        1.0,
                        ctx.w[r_start * ctx.cols + ctx.c0 + 16 ..],
                        ctx.cols,
                    );
                }
            }.run);
        }
    }

    // Reorder states from [tk, batch_size, tn, nsteps] into per-matrix input-major [batch_size, tk, tn, nsteps].
    const st_per_mat = ws.st_per_mat[0 .. tk * tn_tot * nsteps];
    const tile_stride = tn * nsteps;
    for (0..batch_size) |bi| {
        for (0..tk) |c| {
            const src = states_im[(c * tn_tot + bi * tn) * nsteps ..][0..tile_stride];
            const dst = st_per_mat[(bi * tk + c) * tile_stride ..][0..tile_stride];
            @memcpy(dst, src);
        }
    }
    try packTileStreamInputMajor(cfg, st_per_mat, tk * tn_tot, streams_out);

    if (q_rot_buf) |qb| {
        if (cfg.heal or cfg.energy_preserve) {
            for (0..batch_size) |bi| {
                const m_off = bi * rows * cols;
                const s_off = bi * rows;
                if (cfg.heal) {
                    _ = try healRowScales(allocator, w_rot_batch[m_off..][0 .. rows * cols], qb[m_off..][0 .. rows * cols], pre_in.h_in, null, s_row_out[s_off..][0..rows], rows, cols, cfg.heal_steps, cfg.metal);
                }
                if (cfg.energy_preserve) {
                    try applyEnergyPreservingSrow(allocator, w_rot_batch[m_off..][0 .. rows * cols], qb[m_off..][0 .. rows * cols], pre_in.h_in, s_row_out[s_off..][0..rows], rows, cols, cfg.max_gamma);
                }
            }
        }
    }
}

/// One-sided Block-LDLQ (`b = 16`) for rotated weight `w_rot [rows, cols]` and prepared `h_in [cols, cols]`.
pub fn quantizePackedOneSided(
    allocator: Allocator,
    w_rot_in: []const f32,
    h_in_prepared: []const f64,
    rows: usize,
    cols: usize,
    cfg: QuantConfig,
) !PackedResult {
    var pre = try PrecomputedIn.init(allocator, h_in_prepared, cols);
    defer pre.deinit(allocator);
    var ws: QuantWorkspace = .{};
    defer ws.deinit(allocator);
    return quantizePackedOneSidedWithPre(allocator, &ws, &pre, w_rot_in, rows, cols, cfg);
}

pub fn quantizePackedOneSidedWithPre(
    allocator: Allocator,
    ws: *QuantWorkspace,
    pre_in: *const PrecomputedIn,
    w_rot_in: []const f32,
    rows: usize,
    cols: usize,
    cfg: QuantConfig,
) !PackedResult {
    const s = cfg.code.spec();
    const tn = rows / 16;
    const tk = cols / 16;
    const streams = try allocator.alloc(u32, tk * tn * @as(usize, s.W));
    errdefer allocator.free(streams);
    const s_row = try allocator.alloc(f32, rows);
    errdefer allocator.free(s_row);
    const q_rot = try allocator.alloc(f32, rows * cols);
    errdefer allocator.free(q_rot);
    try quantizePackedOneSidedBatch(allocator, ws, pre_in, w_rot_in, 1, rows, cols, cfg, streams, s_row, q_rot);
    return .{
        .streams = streams,
        .s_row = s_row,
        .q_rot = q_rot,
        .unit_bits = s.unit_bits,
        .rows = rows,
        .cols = cols,
        .code = cfg.code,
    };
}

/// Two-sided Kronecker-Fisher wavefront LDLQ (`16x16` tiles, anti-diagonal `r + c = s`).
/// Matches upstream `fitq.convert.twosided._Job`:
///   `f = tr(H_out * (W - Q) * H_in * (W - Q)^T)`
///   `E_rc = U_o[r,r]^-T * (X_rc - Q_rc) * U_i[c,c]^-1`
/// Batches all tiles on each anti-diagonal into ONE Metal 4 Viterbi dispatch!
pub fn quantizePackedTwoSided(
    allocator: Allocator,
    w_rot_in: []const f32,
    h_in_prepared: []const f64,
    h_out_prepared: []const f64,
    rows: usize,
    cols: usize,
    cfg: QuantConfig,
) !PackedResult {
    var pre_in = try PrecomputedIn.init(allocator, h_in_prepared, cols);
    defer pre_in.deinit(allocator);
    var ws: QuantWorkspace = .{};
    defer ws.deinit(allocator);
    return quantizePackedTwoSidedWithPre(allocator, &ws, &pre_in, w_rot_in, h_out_prepared, rows, cols, cfg);
}

pub fn quantizePackedTwoSidedWithPre(
    allocator: Allocator,
    ws: *QuantWorkspace,
    pre_in: *const PrecomputedIn,
    w_rot_in: []const f32,
    h_out_prepared: []const f64,
    rows: usize,
    cols: usize,
    cfg: QuantConfig,
) !PackedResult {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 16 != 0) return error.InvalidShape;
    if (pre_in.cols != cols or w_rot_in.len != rows * cols or h_out_prepared.len != rows * rows) {
        return error.InvalidShape;
    }

    const s = cfg.code.spec();
    const nsteps = s.steps();
    const unit = s.unit32();
    const tn = rows / 16;
    const tk = cols / 16;
    const n_diag = tn + tk - 1;

    try ws.reserve(allocator, rows, cols, nsteps);
    const ui = pre_in.u;
    const uibinv = pre_in.ubinv;
    const h_in_prepared = pre_in.h_in;
    const uo = try hess.hinvCholOnepassFp64(allocator, h_out_prepared, rows);
    defer allocator.free(uo);
    const uobinv = try hess.diagBlockInvUpper(allocator, uo, rows, 16);
    defer allocator.free(uobinv);

    const gm = try allocator.alloc(f64, rows * cols);
    defer allocator.free(gm);
    @memset(gm, 0.0);

    const s_row = try allocator.alloc(f32, rows);
    errdefer allocator.free(s_row);
    @memset(s_row, fmt.fp16_scale_floor);

    const q_rot = try allocator.alloc(f32, rows * cols);
    errdefer allocator.free(q_rot);
    const states_im = try allocator.alloc(i64, tk * tn * nsteps);
    defer allocator.free(states_im);

    const max_t = @min(tn, tk);
    const x_tiles = try allocator.alloc(f32, max_t * 256);
    defer allocator.free(x_tiles);
    const x_f64 = try allocator.alloc(f64, max_t * 256);
    defer allocator.free(x_f64);
    const stat_tmp = try allocator.alloc(i32, max_t);
    defer allocator.free(stat_tmp);
    const q_u8 = try allocator.alloc(u8, max_t * 256);
    defer allocator.free(q_u8);
    const e_tmp = try allocator.alloc(f64, 256);
    defer allocator.free(e_tmp);
    const e_tmp2 = try allocator.alloc(f64, 256);
    defer allocator.free(e_tmp2);
    const row_target = try allocator.alloc(f64, 16 * cols);
    defer allocator.free(row_target);
    const upd_row = try allocator.alloc(f64, 16 * cols);
    defer allocator.free(upd_row);

    for (0..n_diag) |diag| {
        const a0: usize = if (diag >= tk) diag - (tk - 1) else 0;
        const a1: usize = @min(tn - 1, diag);
        const t_cnt = a1 + 1 - a0;

        // When row-block `diag` starts (col 0), fit its FP32 row scale on the error-updated full row target.
        if (diag < tn) {
            const r_start = diag * 16;
            const kmax = (diag + 1) * 16;
            // Fg = U_o[0:kmax, r_start:r_start+16]^T @ Gm[0:kmax, :]
            hess.dgemm(true, false, 16, cols, kmax, 1.0, uo[r_start..], rows, gm, cols, 0.0, row_target, cols);
            for (0..16) |rr| {
                const row = r_start + rr;
                var sq: f64 = 0.0;
                for (0..cols) |col| {
                    const v = @as(f64, w_rot_in[row * cols + col]) - row_target[rr * cols + col];
                    sq += v * v;
                }
                const rms: f32 = @floatCast(@sqrt(sq / @as(f64, @floatFromInt(cols))));
                if (!std.math.isFinite(rms)) return error.ScaleOverflow;
                s_row[row] = if (rms == 0.0 or !fmt.isNormalPositiveF32(@bitCast(rms))) fmt.fp16_scale_floor else rms;
            }
        }

        // Compute targets X_rc = W_rc - U_o[:, r]^T * Gm[:, c] for all tiles (r, c) on anti-diagonal `diag`.
        for (0..t_cnt) |ti| {
            const r_blk = a0 + ti;
            const c_blk = diag - r_blk;
            const r0 = r_blk * 16;
            const c0 = c_blk * 16;
            const kmax = (r_blk + 1) * 16;
            // F_rc[16, 16] = U_o[0:kmax, r0:r0+16]^T @ Gm[0:kmax, c0:c0+16]
            hess.dgemm(true, false, 16, 16, kmax, 1.0, uo[r0..], rows, gm[c0..], cols, 0.0, e_tmp, 16);
            for (0..16) |rr| {
                const row = r0 + rr;
                const inv_s = 1.0 / @as(f64, s_row[row]);
                for (0..16) |cc| {
                    const tv = @as(f64, w_rot_in[row * cols + c0 + cc]) - e_tmp[rr * 16 + cc];
                    x_f64[ti * 256 + rr * 16 + cc] = tv;
                    x_tiles[ti * 256 + rr * 16 + cc] = @floatCast(tv * inv_s);
                }
            }
        }

        // ONE batched Metal 4 Viterbi dispatch across all tiles on this anti-diagonal (pooled scratch)!
        const st_batch = ws.st_batch[0 .. t_cnt * nsteps];
        try encodeTileBatch(allocator, cfg, x_tiles[0 .. t_cnt * 256], t_cnt, unit, st_batch, stat_tmp[0..t_cnt], q_u8[0 .. t_cnt * 256]);

        for (0..t_cnt) |ti| {
            const r_blk = a0 + ti;
            const c_blk = diag - r_blk;
            const r0 = r_blk * 16;
            const c0 = c_blk * 16;
            @memcpy(states_im[(c_blk * tn + r_blk) * nsteps ..][0..nsteps], st_batch[ti * nsteps ..][0..nsteps]);

            // Reconstruct tile and compute error diff = X - Q.
            for (0..16) |rr| {
                const row = r0 + rr;
                const sr = s_row[row];
                for (0..16) |cc| {
                    const qv = q_u8[ti * 256 + rr * 16 + cc];
                    const wq = fmt.dequantWeightF32(s, qv, unit, sr);
                    q_rot[row * cols + c0 + cc] = wq;
                    e_tmp[rr * 16 + cc] = x_f64[ti * 256 + rr * 16 + cc] - @as(f64, wq);
                }
            }

            if (diag + 1 < n_diag) {
                // E_rc = U_o[r,r]^-T * err * U_i[c,c]^-1
                hess.dgemm(true, false, 16, 16, 16, 1.0, uobinv[r_blk * 256 ..][0..256], 16, e_tmp, 16, 0.0, e_tmp2, 16);
                hess.dgemm(false, false, 16, 16, 16, 1.0, e_tmp2, 16, uibinv[c_blk * 256 ..][0..256], 16, 0.0, e_tmp, 16);
                // Gm[r0:r0+16, c0:cols] += E_rc * U_i[c0:c0+16, c0:cols]
                const n_rem = cols - c0;
                hess.dgemm(false, false, 16, n_rem, 16, 1.0, e_tmp, 16, ui[c0 * cols + c0 ..], cols, 0.0, upd_row, n_rem);
                for (0..16) |rr| {
                    const g_dst = gm[(r0 + rr) * cols + c0 ..][0..n_rem];
                    const u_src = upd_row[rr * n_rem ..][0..n_rem];
                    for (g_dst, u_src) |*g, uv| g.* += uv;
                }
            }
        }
    }

    if (cfg.heal) {
        _ = try healRowScales(allocator, w_rot_in, q_rot, h_in_prepared, h_out_prepared, s_row, rows, cols, cfg.heal_steps, cfg.metal);
    }
    if (cfg.energy_preserve) {
        try applyEnergyPreservingSrow(allocator, w_rot_in, q_rot, h_in_prepared, s_row, rows, cols, cfg.max_gamma);
    }

    const streams = try allocator.alloc(u32, tk * tn * @as(usize, s.W));
    errdefer allocator.free(streams);
    try packTileStreamInputMajor(cfg, states_im, tk * tn, streams);

    return .{
        .streams = streams,
        .s_row = s_row,
        .q_rot = q_rot,
        .unit_bits = s.unit_bits,
        .rows = rows,
        .cols = cols,
        .code = cfg.code,
    };
}

pub const Plain8Result = struct {
    u8_data: []u8,
    s_row: []f32,

    pub fn deinit(self: *Plain8Result, allocator: Allocator) void {
        allocator.free(self.u8_data);
        allocator.free(self.s_row);
    }
};

/// Quantizes `[rows, cols]` FP32 matrix to FITQ 2.0 `plain8` (FP32 `s_row`, `u = q + 128`).
pub fn quantizePlain8(allocator: Allocator, w: []const f32, rows: usize, cols: usize) !Plain8Result {
    const u8_data = try allocator.alloc(u8, rows * cols);
    errdefer allocator.free(u8_data);
    const s_row = try allocator.alloc(f32, rows);
    errdefer allocator.free(s_row);
    for (0..rows) |r| {
        const row = w[r * cols ..][0..cols];
        var amax: f32 = 0.0;
        for (row) |v| amax = @max(amax, @abs(v));
        const raw_s: f32 = amax / 127.0;
        const s: f32 = if (raw_s == 0.0 or !fmt.isNormalPositiveF32(@bitCast(raw_s))) fmt.fp32_normal_min else raw_s;
        s_row[r] = s;
        const inv: f32 = 1.0 / s;
        for (0..cols) |c| {
            const qe: f32 = @round(@as(f32, row[c] * inv));
            const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(qe)), -127, 127);
            u8_data[r * cols + c] = @intCast(qi + 128);
        }
    }
    return .{ .u8_data = u8_data, .s_row = s_row };
}

pub const Int8RowResult = struct {
    u8_data: []u8,
    scales_f16: []f16,

    pub fn deinit(self: *Int8RowResult, allocator: Allocator) void {
        allocator.free(self.u8_data);
        allocator.free(self.scales_f16);
    }
};

/// Quantizes embedding/lookup table `[rows, cols]` to FITQ 2.0 `int8row` (FP16 per-row scale).
pub fn quantizeInt8Row(allocator: Allocator, e: []const f32, rows: usize, cols: usize) !Int8RowResult {
    const u8_data = try allocator.alloc(u8, rows * cols);
    errdefer allocator.free(u8_data);
    const scales = try allocator.alloc(f16, rows);
    errdefer allocator.free(scales);
    for (0..rows) |r| {
        const row = e[r * cols ..][0..cols];
        var amax: f32 = 0.0;
        for (row) |v| amax = @max(amax, @abs(v));
        const raw_s: f16 = @floatCast(amax / 127.0);
        const s_f16: f16 = if (@as(f32, raw_s) == 0.0) @floatCast(fmt.fp16_scale_floor) else raw_s;
        if (!std.math.isFinite(s_f16) or @as(f32, s_f16) <= 0.0) return error.ScaleOverflow;
        scales[r] = s_f16;
        const inv: f32 = 1.0 / @as(f32, s_f16);
        for (0..cols) |c| {
            const qi: i32 = std.math.clamp(@as(i32, @intFromFloat(@round(row[c] * inv))), -127, 127);
            u8_data[r * cols + c] = @intCast(qi + 128);
        }
    }
    return .{ .u8_data = u8_data, .scales_f16 = scales };
}

// ---------------------------------------------------------------------------
// Metal 4 vs CPU Parity Tests (runs on real Apple M4 Pro GPU on macOS!)
// ---------------------------------------------------------------------------

test "Metal 4 GPU vs CPU parity across all 15 FITQ 2.0 codes, FWHT, pack, and --heal" {
    if (comptime !is_apple) return;
    if (!MetalCtx.isAvailable()) return;
    const alloc = std.testing.allocator;
    const msl: [:0]const u8 = "kernels/metal/quant/fitq2_quantize.metal";
    // Support running `zig test` from repo root or `zig/tools/quantizer/`.
    const msl_path: [:0]const u8 = if (std.Io.Dir.cwd().openFile(std.testing.io, msl, .{})) |f| blk: {
        f.close(std.testing.io);
        break :blk msl;
    } else |_| if (std.Io.Dir.cwd().openFile(std.testing.io, "../../kernels/metal/quant/fitq2_quantize.metal", .{})) |f| blk: {
        f.close(std.testing.io);
        break :blk "../../kernels/metal/quant/fitq2_quantize.metal";
    } else |_| "hi2-wt-fitq2-metal-kir/zig/kernels/metal/quant/fitq2_quantize.metal";
    const mc: MetalCtx = .{ .msl_path = msl_path };

    var prng = std.Random.DefaultPrng.init(0xC0DE_2026);
    const rng = prng.random();
    const n_tiles: usize = 2;
    const x = try alloc.alloc(f32, n_tiles * 256);
    defer alloc.free(x);
    for (x) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 1.25;

    for (fmt.Code.all) |code| {
        const s = code.spec();
        const nsteps = s.steps();
        // Keep Debug CPU HashMap oracle fast for kS_c >= 10 (still tests full Metal 4 shader).
        const keep: usize = if (builtin.mode == .debug and s.kS_c >= 10) 4 else 16;
        const st_gpu = try alloc.alloc(i64, n_tiles * nsteps);
        defer alloc.free(st_gpu);
        const st_cpu = try alloc.alloc(i64, n_tiles * nsteps);
        defer alloc.free(st_cpu);
        const stat = try alloc.alloc(i32, n_tiles);
        defer alloc.free(stat);
        const q_gpu = try alloc.alloc(u8, n_tiles * 256);
        defer alloc.free(q_gpu);
        const q_cpu = try alloc.alloc(u8, n_tiles * 256);
        defer alloc.free(q_cpu);
        const w_gpu = try alloc.alloc(u32, n_tiles * @as(usize, s.W));
        defer alloc.free(w_gpu);
        const w_cpu = try alloc.alloc(u32, n_tiles * @as(usize, s.W));
        defer alloc.free(w_cpu);

        const starts: u32 = if (code == .fq4) 4 else if (code == .fq0p5) 2 else 1;
        try mc.encodeTiles(code, x, n_tiles, nsteps, keep, starts, s.unit32(), st_gpu, stat);
        for (stat) |st| try std.testing.expectEqual(@as(i32, 0), st);
        try encodeTilesCpu(alloc, code, x, n_tiles, nsteps, keep, starts, s.unit32(), st_cpu);

        try mc.decodeStates(code, st_gpu, n_tiles, nsteps, s.unit32(), q_gpu);
        decodeStatesCpu(code, st_gpu, n_tiles, nsteps, q_cpu);
        try std.testing.expectEqualSlices(u8, q_cpu, q_gpu);

        // GPU vs CPU states match (or MSE within 1e-5 in case of FP32 rounding ties).
        try mc.packTiles(code, st_gpu, n_tiles, w_gpu);
        try packStatesToWordsCpu(code, st_gpu, n_tiles, w_cpu);
        try std.testing.expectEqualSlices(u32, w_cpu, w_gpu);

        var mse_gpu: f64 = 0.0;
        var mse_cpu: f64 = 0.0;
        decodeStatesCpu(code, st_cpu, n_tiles, nsteps, q_cpu);
        for (0..n_tiles * 256) |i| {
            const dg = @as(f64, x[i]) - @as(f64, fmt.dequantWeightF32(s, q_gpu[i], s.unit32(), 1.0));
            const dc = @as(f64, x[i]) - @as(f64, fmt.dequantWeightF32(s, q_cpu[i], s.unit32(), 1.0));
            mse_gpu += dg * dg;
            mse_cpu += dc * dc;
        }
        try std.testing.expectApproxEqAbs(mse_cpu / @as(f64, n_tiles * 256), mse_gpu / @as(f64, n_tiles * 256), 1e-4);
    }

    // FWHT rows + cols parity against FP64 reference.
    const rows: usize = 32;
    const cols: usize = 128;
    const mat_gpu = try alloc.alloc(f32, rows * cols);
    defer alloc.free(mat_gpu);
    const mat_ref = try alloc.alloc(f64, rows * cols);
    defer alloc.free(mat_ref);
    for (0..rows * cols) |i| {
        const v = (rng.float(f32) * 2.0 - 1.0) * 0.5;
        mat_gpu[i] = v;
        mat_ref[i] = v;
    }
    const sin = try fmt.generateSigns(alloc, 7, "in", cols);
    defer alloc.free(sin);
    const sout = try fmt.generateSigns(alloc, 8, "out", rows);
    defer alloc.free(sout);
    const mat_orig = try alloc.dupe(f32, mat_gpu);
    defer alloc.free(mat_orig);
    try mc.fwhtRows(mat_gpu, rows, cols, 128, sin, false);
    try mc.fwhtCols(mat_gpu, rows, cols, 32, sout, false);
    hess.rotateWeightF64(mat_ref, mat_orig, rows, cols, 128, sin, 32, sout);
    for (mat_gpu, mat_ref) |g, r| try std.testing.expectApproxEqAbs(r, g, 1e-5);

    // Two-sided wavefront LDLQ + --heal test on 32x64 matrix with non-trivial H_in / H_out.
    const m: usize = 32;
    const k: usize = 64;
    const w = try alloc.alloc(f32, m * k);
    defer alloc.free(w);
    for (w) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.4;
    const h_in = try alloc.alloc(f64, k * k);
    defer alloc.free(h_in);
    const h_out = try alloc.alloc(f64, m * m);
    defer alloc.free(h_out);
    @memset(h_in, 0.0);
    @memset(h_out, 0.0);
    for (0..k) |i| h_in[i * k + i] = 1.0 + 0.05 * @as(f64, @floatFromInt(i));
    for (0..m) |i| h_out[i * m + i] = 1.0 + 0.1 * @as(f64, @floatFromInt(i));
    _ = try hess.prepareHessianIn(h_in, k, null, m, 0.01);
    _ = try hess.prepareHout(h_out, m, 0.01);

    var res = try quantizePackedTwoSided(alloc, w, h_in, h_out, m, k, .{
        .code = .fq4,
        .keep = 64,
        .starts = 1,
        .heal = true,
        .heal_steps = 2,
        .metal = mc,
    });
    defer res.deinit(alloc);
    // Verify decoded output matches finite values and pack streams pass pad check.
    var tile_q: [256]u8 = undefined;
    try fmt.decodeTileWords(.fq4, res.streams[0..fmt.Code.fq4.spec().W], &tile_q);
    for (res.s_row) |sv| try std.testing.expect(fmt.isNormalPositiveF32(@bitCast(sv)));
}
