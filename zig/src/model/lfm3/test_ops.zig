//! GPU-vs-CPU(f64) self-tests for the shared LFM block kernels (`kernels/hip/lfm3/lfm3_block.hip`).
const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");

const runner = @import("runner.zig");
const vision_mod = @import("vision.zig");
const image_prep = @import("image_prep.zig");
const audio_mod = @import("audio.zig");
const vcn = @import("../../hal/vcn.zig");
const vcn_pool = @import("../vcn_vision_pool.zig");
const Kernels = runner.Kernels;

const Ctx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Kernels,
    arena: *arena_mod.VramArena,
};

fn launch(c: Ctx, kd: hal.KernelDesc, grid: [3]u32, block: [3]u32, args: anytype) !void {
    try c.device.submitKernel(c.q, kd, grid, block, 0, std.mem.asBytes(&args), c.sig);
    try c.device.waitSignal(c.q, c.sig, 5_000_000_000);
}

fn report(out: anytype, name: []const u8, st: util.common.ErrorStats, tol: f64) !void {
    if (st.exceedsRel(tol)) {
        try out.print("[FAIL] {s}: rel_l2={e:.3} max_abs={e:.3} (tol {e:.1})\n", .{ name, st.rel_l2, st.max_abs, tol });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s}: rel_l2={e:.3} max_abs={e:.3}\n", .{ name, st.rel_l2, st.max_abs });
}

fn testRmsNorm(c: Ctx, with_resid: bool, out: anytype) !void {
    const M = 3;
    const H = 2048;
    const eps: f32 = 1e-5;
    const x = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(x);
    const w = try c.allocator.alloc(u16, H);
    defer c.allocator.free(w);
    const r = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(r);
    util.common.fillDetF16(x, 11, 0.03);
    util.common.fillSmallF16(w, 12, 1.0, 0.01);
    util.common.fillDetF16(r, 13, 0.02);
    const m = c.arena.mark();
    defer c.arena.reset(m);
    const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x), 128);
    const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
    const r_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(r), 128);
    const o_d = try c.arena.alloc(M * H * 2, 128);
    try launch(c, c.k.rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3RmsNormArgs{
        .x_va = x_d.va,
        .w_va = w_d.va,
        .resid_va = if (with_resid) r_d.va else 0,
        .out_va = o_d.va,
        .hidden = H,
        .eps = eps,
    });
    const got = try c.allocator.alloc(u16, M * H);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
    const ref = try c.allocator.alloc(f64, M * H);
    defer c.allocator.free(ref);
    for (0..M) |t| {
        var sq: f64 = 0;
        for (0..H) |i| sq += util.common.f16BitsToF64(x[t * H + i]) * util.common.f16BitsToF64(x[t * H + i]);
        const inv = 1.0 / @sqrt(sq / H + @as(f64, eps));
        for (0..H) |i| {
            var y = util.common.f16BitsToF64(x[t * H + i]) * inv * util.common.f16BitsToF64(w[i]);
            if (with_resid) y += util.common.f16BitsToF64(r[t * H + i]);
            ref[t * H + i] = y;
        }
    }
    try report(out, if (with_resid) "lfm3_rmsnorm_resid" else "lfm3_rmsnorm", util.common.compareF16VsF64(got, ref), 2e-3);
}

fn testSwiglu(c: Ctx, out: anytype) !void {
    const n = 3 * 7680;
    const a = try c.allocator.alloc(u16, n);
    defer c.allocator.free(a);
    const b = try c.allocator.alloc(u16, n);
    defer c.allocator.free(b);
    util.common.fillDetF16(a, 21, 0.05);
    util.common.fillDetF16(b, 22, 0.04);
    const m = c.arena.mark();
    defer c.arena.reset(m);
    const a_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(a), 128);
    const b_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(b), 128);
    const o_d = try c.arena.alloc(n * 2, 128);
    try launch(c, c.k.swiglu, .{ (n + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3SwigluArgs{
        .a_va = a_d.va,
        .b_va = b_d.va,
        .out_va = o_d.va,
        .n = n,
    });
    const got = try c.allocator.alloc(u16, n);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
    const ref = try c.allocator.alloc(f64, n);
    defer c.allocator.free(ref);
    for (0..n) |i| {
        const g = util.common.f16BitsToF64(a[i]);
        ref[i] = g / (1.0 + @exp(-g)) * util.common.f16BitsToF64(b[i]);
    }
    try report(out, "lfm3_swiglu", util.common.compareF16VsF64(got, ref), 2e-3);
}

fn testShortConv(c: Ctx, ksize: u32, hidden: u32, out: anytype) !void {
    const M_pre = 5;
    const M = M_pre + 3;
    const hist = ksize - 1;
    const bcx = try c.allocator.alloc(u16, M * 3 * hidden);
    defer c.allocator.free(bcx);
    const w = try c.allocator.alloc(u16, hidden * ksize);
    defer c.allocator.free(w);
    util.common.fillDetF16(bcx, 31, 0.03);
    util.common.fillDetF16(w, 32, 0.02);
    const m = c.arena.mark();
    defer c.arena.reset(m);
    const bcx_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bcx), 128);
    const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
    const st_d = try c.arena.alloc(hidden * hist * 2, 128);
    try c.arena.zeroSlice(c.allocator, c.device, st_d);
    const o_d = try c.arena.alloc(M * hidden * 2, 128);
    const chunks = [_][2]u32{ .{ 0, M_pre }, .{ M_pre, 1 }, .{ M_pre + 1, 1 }, .{ M_pre + 2, 1 } };
    for (chunks) |ch| {
        try launch(c, c.k.short_conv, .{ (hidden + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ShortConvArgs{
            .bcx_va = bcx_d.va + @as(u64, ch[0]) * 3 * hidden * 2,
            .w_va = w_d.va,
            .state_va = st_d.va,
            .out_va = o_d.va + @as(u64, ch[0]) * hidden * 2,
            .hidden = hidden,
            .m_tokens = ch[1],
            .ksize = ksize,
            .update_state = 1,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        });
    }
    const got = try c.allocator.alloc(u16, M * hidden);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);
    const ref = try c.allocator.alloc(f64, M * hidden);
    defer c.allocator.free(ref);
    for (0..hidden) |ch| {
        for (0..M) |t| {
            var acc: f64 = 0;
            for (0..ksize) |kk| {
                // tap kk multiplies u[t - (ksize-1) + kk]; zero before the sequence start
                const src: i64 = @as(i64, @intCast(t)) - @as(i64, @intCast(hist)) + @as(i64, @intCast(kk));
                if (src < 0) continue;
                const s: usize = @intCast(src);
                const b = util.common.f16BitsToF64(bcx[s * 3 * hidden + ch]);
                const x = util.common.f16BitsToF64(bcx[s * 3 * hidden + 2 * hidden + ch]);
                acc += util.common.f16BitsToF64(w[ch * ksize + kk]) * b * x;
            }
            ref[t * hidden + ch] = util.common.f16BitsToF64(bcx[t * 3 * hidden + hidden + ch]) * acc;
        }
    }
    var nbuf: [64]u8 = undefined;
    const name = try std.fmt.bufPrint(&nbuf, "lfm3_short_conv k={d} H={d} (prefill 5 + 3 decode)", .{ ksize, hidden });
    try report(out, name, util.common.compareF16VsF64(got, ref), 4e-3);
}

fn testShortConvTiled(c: Ctx, ksize: u32, hidden: u32, out: anytype) !void {
    const M_pre: usize = 200;
    const M_dec: usize = 3;
    const M: usize = M_pre + M_dec;
    const hist: usize = ksize - 1;

    const bcx = try c.allocator.alloc(u16, M * 3 * hidden);
    defer c.allocator.free(bcx);
    const w = try c.allocator.alloc(u16, hidden * ksize);
    defer c.allocator.free(w);
    const st_init = try c.allocator.alloc(u16, hidden * hist);
    defer c.allocator.free(st_init);
    @memset(st_init, 0);
    util.common.fillDetF16(bcx, 73, 0.05);
    util.common.fillDetF16(w, 74, 0.25);

    const m = c.arena.mark();
    defer c.arena.reset(m);
    const bcx_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bcx), 128);
    const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
    const st_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(st_init), 128);
    const out_d = try c.arena.alloc(M * hidden * 2, 128);

    const gx: u32 = (hidden + 127) / 128;
    const gy: u32 = @intCast((M_pre + 63) / 64);
    try launch(c, c.k.short_conv, .{ gx, gy, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ShortConvArgs{
        .bcx_va = bcx_d.va,
        .w_va = w_d.va,
        .state_va = st_d.va,
        .out_va = out_d.va,
        .hidden = hidden,
        .m_tokens = M_pre,
        .ksize = ksize,
        .update_state = 1,
        .desc_va = 0,
        .layer = 0,
        .pad = 0,
    });
    for (0..M_dec) |di| {
        const t = M_pre + di;
        try launch(c, c.k.short_conv, .{ gx, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ShortConvArgs{
            .bcx_va = bcx_d.va + @as(u64, t) * 3 * hidden * 2,
            .w_va = w_d.va,
            .state_va = st_d.va,
            .out_va = out_d.va + @as(u64, t) * hidden * 2,
            .hidden = hidden,
            .m_tokens = 1,
            .ksize = ksize,
            .update_state = 1,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        });
    }

    const got = try c.allocator.alloc(u16, M * hidden);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), out_d);

    const ref = try c.allocator.alloc(f64, M * hidden);
    defer c.allocator.free(ref);
    for (0..hidden) |ch| {
        for (0..M) |t| {
            var acc: f64 = 0;
            for (0..ksize) |kk| {
                const src: i64 = @as(i64, @intCast(t)) - @as(i64, @intCast(hist)) + @as(i64, @intCast(kk));
                if (src < 0) continue;
                const s: usize = @intCast(src);
                const b = util.common.f16BitsToF64(bcx[s * 3 * hidden + ch]);
                const x = util.common.f16BitsToF64(bcx[s * 3 * hidden + 2 * hidden + ch]);
                acc += util.common.f16BitsToF64(w[ch * ksize + kk]) * b * x;
            }
            ref[t * hidden + ch] = util.common.f16BitsToF64(bcx[t * 3 * hidden + hidden + ch]) * acc;
        }
    }
    try report(out, "lfm3_short_conv_tiled k=7 H=2048 (prefill 200 + 3 decode)", util.common.compareF16VsF64(got, ref), 5e-3);
}

fn testMlpSwigluGemm(c: Ctx, out: anytype) !void {
    const mlp_k = c.k.mlp_swiglu_gemm orelse return;
    const M: usize = 135;
    const K: usize = 256;
    const N: usize = 192;
    const x = try c.allocator.alloc(u16, M * K);
    defer c.allocator.free(x);
    const w1 = try c.allocator.alloc(u16, N * K);
    defer c.allocator.free(w1);
    const w3 = try c.allocator.alloc(u16, N * K);
    defer c.allocator.free(w3);
    util.common.fillDetF16(x, 81, 0.005);
    util.common.fillDetF16(w1, 82, 0.004);
    util.common.fillDetF16(w3, 83, 0.004);

    const m = c.arena.mark();
    defer c.arena.reset(m);
    const x_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(x), 128);
    const w1_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w1), 128);
    const w3_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w3), 128);
    const out_d = try c.arena.alloc(M * N * 2, 128);

    const ntm: u32 = @intCast((M + 63) / 64);
    const ntn: u32 = @intCast((N + 63) / 64);
    try launch(c, mlp_k, .{ ntm * ntn, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3MlpSwigluGemmArgs{
        .x_va = x_d.va,
        .w1_va = w1_d.va,
        .w3_va = w3_d.va,
        .out_va = out_d.va,
        .m_tokens = @intCast(M),
        .n_rows = @intCast(N),
        .k_cols = @intCast(K),
        .pad = 0,
    });

    const got = try c.allocator.alloc(u16, M * N);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), out_d);

    const ref = try c.allocator.alloc(f64, M * N);
    defer c.allocator.free(ref);
    for (0..M) |r| {
        for (0..N) |col| {
            var a: f64 = 0;
            var b: f64 = 0;
            for (0..K) |k| {
                const xv = util.common.f16BitsToF64(x[r * K + k]);
                a += xv * util.common.f16BitsToF64(w1[col * K + k]);
                b += xv * util.common.f16BitsToF64(w3[col * K + k]);
            }
            ref[r * N + col] = (a / (1.0 + @exp(-a))) * b;
        }
    }
    try report(out, "lfm3_mlp_swiglu_gemm_64x64 (M=135 K=256 N=192)", util.common.compareF16VsF64(got, ref), 5e-3);
}

const AttnCfg = struct { n_q: u32, n_kv: u32, hd: u32, rope_angles: u32, window: u32, theta: f32 };

fn testAttention(c: Ctx, cfg: AttnCfg, out: anytype) !void {
    const M_pre = 300;
    const M = M_pre + 7;
    const page: u32 = 16;
    const n_pages: u32 = (M + page - 1) / page;
    const nq: usize = cfg.n_q;
    const nkv: usize = cfg.n_kv;
    const hd: usize = cfg.hd;
    const eps: f32 = 1e-5;

    const q = try c.allocator.alloc(u16, M * nq * hd);
    defer c.allocator.free(q);
    const k = try c.allocator.alloc(u16, M * nkv * hd);
    defer c.allocator.free(k);
    const v = try c.allocator.alloc(u16, M * nkv * hd);
    defer c.allocator.free(v);
    const gate = try c.allocator.alloc(u16, M * nq);
    defer c.allocator.free(gate);
    const qw = try c.allocator.alloc(u16, hd);
    defer c.allocator.free(qw);
    const kw = try c.allocator.alloc(u16, hd);
    defer c.allocator.free(kw);
    util.common.fillDetF16(q, 41, 0.04);
    util.common.fillDetF16(k, 42, 0.04);
    util.common.fillDetF16(v, 43, 0.03);
    util.common.fillDetF16(gate, 44, 0.03);
    util.common.fillSmallF16(qw, 45, 1.0, 0.01);
    util.common.fillSmallF16(kw, 46, 1.0, 0.01);
    // scrambled physical pages: logical page i -> table[i]
    const phys_pages: usize = 32;
    var table: [phys_pages]i32 = undefined;
    for (&table, 0..) |*e, i| e.* = @intCast((i * 13 + 5) % phys_pages);

    const m = c.arena.mark();
    defer c.arena.reset(m);
    const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(q), 128);
    const k_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(k), 128);
    const v_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(v), 128);
    const g_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(gate), 128);
    const qw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qw), 128);
    const kw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kw), 128);
    const bt_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(table[0..n_pages]), 128);
    const qo_d = try c.arena.alloc(M * nq * hd * 2, 128);
    const kc_d = try c.arena.alloc(phys_pages * page * nkv * hd * 2, 128);
    const vc_d = try c.arena.alloc(phys_pages * page * nkv * hd * 2, 128);
    const o_d = try c.arena.alloc(M * nq * hd * 2, 128);
    const part_d = try c.arena.alloc(runner.attnPartialBytes(M_pre, cfg.n_q, cfg.hd), 128);

    const chunks = [_][2]u32{ .{ 0, M_pre }, .{ M_pre, 1 }, .{ M_pre + 1, 1 }, .{ M_pre + 2, 5 } };
    for (chunks) |ch| {
        const t0: u64 = ch[0];
        try launch(c, c.k.qk_prep, .{ ch[1], cfg.n_q + 2 * cfg.n_kv, 1 }, .{ 32, 1, 1 }, abi.Hix2Lfm3QkPrepArgs{
            .q_va = q_d.va + t0 * nq * hd * 2,
            .k_va = k_d.va + t0 * nkv * hd * 2,
            .v_va = v_d.va + t0 * nkv * hd * 2,
            .q_norm_w_va = qw_d.va,
            .k_norm_w_va = kw_d.va,
            .q_out_va = qo_d.va + t0 * nq * hd * 2,
            .k_cache_va = kc_d.va,
            .v_cache_va = vc_d.va,
            .block_table_va = bt_d.va,
            .page_size = page,
            .start_pos = ch[0],
            .n_q = cfg.n_q,
            .n_kv = cfg.n_kv,
            .head_dim = cfg.hd,
            .rope_angles = cfg.rope_angles,
            .rope_theta = cfg.theta,
            .eps = eps,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        });
        try runner.launchAttn(c.device, c.q, c.k.*, abi.Hix2Lfm3AttnArgs{
            .q_va = qo_d.va + t0 * nq * hd * 2,
            .k_cache_va = kc_d.va,
            .v_cache_va = vc_d.va,
            .gate_va = g_d.va + t0 * nq * 2,
            .out_va = o_d.va + t0 * nq * hd * 2,
            .block_table_va = bt_d.va,
            .page_size = page,
            .start_pos = ch[0],
            .n_q = cfg.n_q,
            .n_kv = cfg.n_kv,
            .head_dim = cfg.hd,
            .window = cfg.window,
            .m_tokens = ch[1],
            .n_splits = 0,
            .partial_va = part_d.va,
            .desc_va = 0,
            .layer = 0,
            .pad = 0,
        }, c.sig);
        try c.device.waitSignal(c.q, c.sig, 5_000_000_000);
    }
    const got = try c.allocator.alloc(u16, M * nq * hd);
    defer c.allocator.free(got);
    try c.arena.copyOut(c.device, std.mem.sliceAsBytes(got), o_d);

    // CPU reference (f64): norm -> rope -> attention -> gate
    const qn = try c.allocator.alloc(f64, M * nq * hd);
    defer c.allocator.free(qn);
    const kn = try c.allocator.alloc(f64, M * nkv * hd);
    defer c.allocator.free(kn);
    const ref = try c.allocator.alloc(f64, M * nq * hd);
    defer c.allocator.free(ref);
    const half = hd / 2;
    for (0..M) |t| {
        for (0..nq + nkv) |hh| {
            const is_q = hh < nq;
            const src = if (is_q) q[(t * nq + hh) * hd ..][0..hd] else k[(t * nkv + (hh - nq)) * hd ..][0..hd];
            const nw = if (is_q) qw else kw;
            const dst = if (is_q) qn[(t * nq + hh) * hd ..][0..hd] else kn[(t * nkv + (hh - nq)) * hd ..][0..hd];
            var sq: f64 = 0;
            for (src) |s| sq += util.common.f16BitsToF64(s) * util.common.f16BitsToF64(s);
            const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(hd)) + @as(f64, eps));
            var tmp: [128]f64 = undefined;
            for (0..hd) |d| tmp[d] = util.common.f16BitsToF64(src[d]) * inv * util.common.f16BitsToF64(nw[d]);
            for (0..hd) |d| {
                const i = if (d < half) d else d - half;
                var cs: f64 = 1;
                var sn: f64 = 0;
                if (i < cfg.rope_angles) {
                    const freq = std.math.pow(f64, @as(f64, cfg.theta), -2.0 * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(hd)));
                    cs = @cos(@as(f64, @floatFromInt(t)) * freq);
                    sn = @sin(@as(f64, @floatFromInt(t)) * freq);
                }
                const rot = if (d < half) -tmp[d + half] else tmp[d - half];
                dst[d] = tmp[d] * cs + rot * sn;
            }
        }
    }
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
    for (0..M) |t| {
        const lo: usize = if (cfg.window != 0 and t + 1 > cfg.window) t + 1 - cfg.window else 0;
        for (0..nq) |h| {
            const kvh = h / (nq / nkv);
            var scores: [512]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            for (lo..t + 1) |p| {
                var s: f64 = 0;
                for (0..hd) |d| s += qn[(t * nq + h) * hd + d] * kn[(p * nkv + kvh) * hd + d];
                scores[p - lo] = s * scale;
                mx = @max(mx, scores[p - lo]);
            }
            var l: f64 = 0;
            for (lo..t + 1) |p| {
                scores[p - lo] = @exp(scores[p - lo] - mx);
                l += scores[p - lo];
            }
            const g = 1.0 / (1.0 + @exp(-util.common.f16BitsToF64(gate[t * nq + h])));
            for (0..hd) |d| {
                var acc: f64 = 0;
                for (lo..t + 1) |p| acc += scores[p - lo] * util.common.f16BitsToF64(v[(p * nkv + kvh) * hd + d]);
                ref[(t * nq + h) * hd + d] = acc / l * g;
            }
        }
    }
    var nbuf: [96]u8 = undefined;
    const name = try std.fmt.bufPrint(&nbuf, "lfm3_attention hq={d} hkv={d} hd={d} win={d} (paged, 300+1+1+5)", .{ cfg.n_q, cfg.n_kv, cfg.hd, cfg.window });
    try report(out, name, util.common.compareF16VsF64(got, ref), 6e-3);
}

fn lfm3vYx(t: u32, grid_w: u32) struct { y: u32, x: u32 } {
    const blk = t >> 2;
    const r = t & 3;
    const bw = grid_w >> 1;
    return .{ .y = ((blk / bw) << 1) + (r >> 1), .x = ((blk % bw) << 1) + (r & 1) };
}

fn lfm3vToken(y: u32, x: u32, grid_w: u32) u32 {
    return ((((y >> 1) * (grid_w >> 1)) + (x >> 1)) << 2) + ((y & 1) << 1) + (x & 1);
}

fn runNv12ResizeAndPatchifyCheck(
    c: Ctx,
    vk: vision_mod.Kernels,
    y_va: u64,
    uv_va: u64,
    width: u32,
    height: u32,
    y_pitch: u32,
    uv_pitch: u32,
    is_gray: bool,
    out: anytype,
) !void {
    const sz = try image_prep.smartResize(height, width);
    const grid_h = sz.h / image_prep.patch;
    const grid_w = sz.w / image_prep.patch;
    const n_patches = grid_h * grid_w;

    const rgb_d = try c.arena.alloc(@as(usize, width) * height * 3, 256);
    const mid_d = try c.arena.alloc(@as(usize, sz.w) * height * 3, 256);
    const px_d = try c.arena.alloc(@as(usize, n_patches) * image_prep.patch_dim * 2, 256);

    try launch(c, vk.nv12, .{ (width * height + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3Nv12ToRgbArgs{
        .y_va = y_va,
        .uv_va = uv_va,
        .rgb_va = rgb_d.va,
        .width = width,
        .height = height,
        .y_pitch = y_pitch,
        .uv_pitch = uv_pitch,
        .is_gray = @intFromBool(is_gray),
        .pad = 0,
    });
    const rgb_gpu = try c.allocator.alloc(u8, @as(usize, width) * height * 3);
    defer c.allocator.free(rgb_gpu);
    try c.device.copyD2H(rgb_gpu, c.arena.buf, @intCast(rgb_d.va - c.arena.buf.va));

    try launch(c, vk.resize_h, .{ (sz.w * height + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ResizeArgs{
        .src_va = rgb_d.va,
        .dst_va = mid_d.va,
        .in_w = width,
        .in_h = height,
        .out_w = sz.w,
        .out_h = sz.h,
        .t_mode = 0,
        .pad = 0,
    });
    try launch(c, vk.resize_v, .{ (sz.w * sz.h + 127) / 128, 1, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3ResizeArgs{
        .src_va = mid_d.va,
        .dst_va = px_d.va,
        .in_w = sz.w,
        .in_h = height,
        .out_w = sz.w,
        .out_h = sz.h,
        .t_mode = 0,
        .pad = 0,
    });
    const got_px = try c.allocator.alloc(u16, @as(usize, n_patches) * image_prep.patch_dim);
    defer c.allocator.free(got_px);
    try c.device.copyD2H(std.mem.sliceAsBytes(got_px), c.arena.buf, @intCast(px_d.va - c.arena.buf.va));

    const rs = try image_prep.resizeBicubic(c.allocator, rgb_gpu, width, height, sz.w, sz.h);
    defer c.allocator.free(rs);
    const ref_p = try image_prep.patchify(c.allocator, rs, sz.w, sz.h);
    defer c.allocator.free(ref_p.pixels);
    const ref64 = try c.allocator.alloc(f64, got_px.len);
    defer c.allocator.free(ref64);
    for (ref_p.pixels, ref64) |pv, *d| d.* = util.common.f16BitsToF64(pv);
    try report(out, "lfm3_vcn_420_nv12_resize_patchify (64x64 -> 256x256)", util.common.compareF16VsF64(got_px, ref64), 2e-3);
}

fn runGrayNv12Check(c: Ctx, vk: vision_mod.Kernels, y_va: u64, uv_va: u64, width: u32, height: u32, y_pitch: u32, uv_pitch: u32, out: anytype) !void {
    const rgb_d = try c.arena.alloc(@as(usize, width) * height * 3, 256);
    try launch(c, vk.nv12, .{ (width * height + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3Nv12ToRgbArgs{
        .y_va = y_va,
        .uv_va = uv_va,
        .rgb_va = rgb_d.va,
        .width = width,
        .height = height,
        .y_pitch = y_pitch,
        .uv_pitch = uv_pitch,
        .is_gray = 1,
        .pad = 0,
    });
    const gray_rgb = try c.allocator.alloc(u8, @as(usize, width) * height * 3);
    defer c.allocator.free(gray_rgb);
    try c.device.copyD2H(gray_rgb, c.arena.buf, @intCast(rgb_d.va - c.arena.buf.va));
    for (0..width * height) |px_i| {
        const r = gray_rgb[px_i * 3];
        if (r != gray_rgb[px_i * 3 + 1] or r != gray_rgb[px_i * 3 + 2] or @abs(@as(i32, r) - 200) > 15) {
            try out.print("[FAIL] lfm3_vcn_gray_nv12: px={d} rgb=({d},{d},{d})\n", .{ px_i, r, gray_rgb[px_i * 3 + 1], gray_rgb[px_i * 3 + 2] });
            return error.VerificationFailed;
        }
    }
    try out.print("[PASS] lfm3_vcn_gray_nv12 (64x64 is_gray=1): Y=200+-15 R=G=B\n", .{});
}

fn testLfm3VcnAndVisionPrep(c: Ctx, io: std.Io, hsaco_dir: []const u8, topo: hal.TopologyInfo, out: anytype) !void {
    const vk = try vision_mod.Kernels.load(c.allocator, io, c.device, hsaco_dir);
    if (topo.backend == .cpu) {
        const m = c.arena.mark();
        defer c.arena.reset(m);
        const w: u32 = 64;
        const h: u32 = 64;
        var y_plane: [w * h]u8 = undefined;
        var uv_plane: [(w * h) / 2]u8 = undefined;
        for (0..w * h) |i| y_plane[i] = @truncate((i * 7 + 32) & 0xFF);
        for (0..uv_plane.len) |i| uv_plane[i] = if ((i & 1) == 0) 96 else 160;
        const y_d = try c.arena.allocUpload(c.device, &y_plane, 256);
        const uv_d = try c.arena.allocUpload(c.device, &uv_plane, 256);
        try runNv12ResizeAndPatchifyCheck(c, vk, y_d.va, uv_d.va, w, h, w, w, false, out);

        var y_gray: [w * h]u8 = @splat(200);
        const y_gray_d = try c.arena.allocUpload(c.device, &y_gray, 256);
        try runGrayNv12Check(c, vk, y_gray_d.va, y_gray_d.va, w, h, w, w, out);
    } else {
        var vctx = try vcn.VcnContext.openForRenderMinor(c.allocator, topo.gpus[0].drm_render_minor);
        defer vctx.deinit();
        if (!vctx.hasHardwareJpeg()) {
            try out.print("[FAIL] lfm3_vcn_vision_prep: hardware JPEG decode unavailable on renderD{d}\n", .{topo.gpus[0].drm_render_minor});
            return error.VerificationFailed;
        }
        var pool = try vcn_pool.VcnVisionPool.init(c.device, 0);
        defer pool.deinit(&vctx, c.q);

        // 1. VCN 4:2:0 JPEG -> nv12_to_rgb (is_gray=0) -> resize_h -> resize_v_patchify vs CPU image_prep
        {
            const m = c.arena.mark();
            defer c.arena.reset(m);
            const view = try vctx.submitJpegToSlot(&pool.vcn_slots[0], &vcn.TEST_JPEG_64X64);
            try vctx.waitSlot(&pool.vcn_slots[0]);
            const kfd_buf = try pool.ensureKfdImport(0, view);
            try runNv12ResizeAndPatchifyCheck(c, vk, kfd_buf.va, kfd_buf.va + view.uv_offset, view.width, view.height, view.y_pitch, view.uv_pitch, view.is_gray, out);
        }

        // 2. VCN Grayscale JPEG -> nv12_to_rgb (is_gray=1)
        {
            const m = c.arena.mark();
            defer c.arena.reset(m);
            const view = try vctx.submitJpegToSlot(&pool.vcn_slots[1], &vcn.TEST_JPEG_GRAY_64X64);
            try vctx.waitSlot(&pool.vcn_slots[1]);
            if (!view.is_gray) return error.VerificationFailed;
            const kfd_buf = try pool.ensureKfdImport(1, view);
            try runGrayNv12Check(c, vk, kfd_buf.va, kfd_buf.va, view.width, view.height, view.y_pitch, view.uv_pitch, out);
        }
    }

    // 3. Vision tower kernels: vconv_f16 + vqk_prep_f16 + vattn_f16 on 4x4 grid
    {
        const m = c.arena.mark();
        defer c.arena.reset(m);
        const grid_h: u32 = 4;
        const grid_w: u32 = 4;
        const T: u32 = grid_h * grid_w;
        const ch: u32 = vision_mod.hidden;
        const bcx = try c.allocator.alloc(u16, T * 3 * ch);
        defer c.allocator.free(bcx);
        const w = try c.allocator.alloc(u16, ch * 9);
        defer c.allocator.free(w);
        util.common.fillDetF16(bcx, 701, 0.01);
        util.common.fillDetF16(w, 702, 0.02);
        const bcx_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(bcx), 128);
        const w_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(w), 128);
        const vo_d = try c.arena.alloc(T * ch * 2, 128);
        try launch(c, vk.vconv, .{ T, 1, 1 }, .{ ch / 8, 1, 1 }, abi.Hix2Lfm3VConvArgs{
            .bcx_va = bcx_d.va,
            .w_va = w_d.va,
            .out_va = vo_d.va,
            .channels = ch,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .tokens_per_frame = T,
        });
        const got_vconv = try c.allocator.alloc(u16, T * ch);
        defer c.allocator.free(got_vconv);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_vconv), c.arena.buf, @intCast(vo_d.va - c.arena.buf.va));
        const ref_vconv = try c.allocator.alloc(f64, T * ch);
        defer c.allocator.free(ref_vconv);
        for (0..T) |t| {
            const yx = lfm3vYx(@intCast(t), grid_w);
            for (0..ch) |ci| {
                var acc: f64 = 0;
                for ([_]i32{ -1, 0, 1 }) |dy| {
                    for ([_]i32{ -1, 0, 1 }) |dx| {
                        const ny = @as(i32, @intCast(yx.y)) + dy;
                        const nx = @as(i32, @intCast(yx.x)) + dx;
                        if (ny < 0 or nx < 0 or ny >= grid_h or nx >= grid_w) continue;
                        const nt = lfm3vToken(@intCast(ny), @intCast(nx), grid_w);
                        const tap: usize = @intCast((dy + 1) * 3 + (dx + 1));
                        const bv = util.common.f16BitsToF64(bcx[nt * 3 * ch + ci]);
                        const xv = util.common.f16BitsToF64(bcx[nt * 3 * ch + 2 * ch + ci]);
                        acc += util.common.f16BitsToF64(w[ci * 9 + tap]) * util.common.roundF16(bv * xv);
                    }
                }
                const cv = util.common.f16BitsToF64(bcx[t * 3 * ch + ch + ci]);
                ref_vconv[t * ch + ci] = cv * util.common.roundF16(acc);
            }
        }
        try report(out, "lfm3_vconv_f16 (4x4 grid, ch=1024)", util.common.compareF16VsF64(got_vconv, ref_vconv), 6e-3);

        const nq = vision_mod.n_q;
        const nkv = vision_mod.n_kv;
        const hd = vision_mod.head_dim;
        const eps_v: f32 = 1e-5;
        const theta_v: f32 = 1e6;
        const qh = try c.allocator.alloc(u16, T * nq * hd);
        defer c.allocator.free(qh);
        const kh = try c.allocator.alloc(u16, T * nkv * hd);
        defer c.allocator.free(kh);
        const vh = try c.allocator.alloc(u16, T * nkv * hd);
        defer c.allocator.free(vh);
        const qnw = try c.allocator.alloc(u16, hd);
        defer c.allocator.free(qnw);
        const knw = try c.allocator.alloc(u16, hd);
        defer c.allocator.free(knw);
        util.common.fillDetF16(qh, 703, 0.02);
        util.common.fillDetF16(kh, 704, 0.02);
        util.common.fillDetF16(vh, 705, 0.02);
        util.common.fillSmallF16(qnw, 706, 1.0, 0.01);
        util.common.fillSmallF16(knw, 707, 1.0, 0.01);

        const q_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qh), 128);
        const k_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(kh), 128);
        const v_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(vh), 128);
        const qnw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(qnw), 128);
        const knw_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(knw), 128);
        const ao_d = try c.arena.alloc(T * nq * hd * 2, 128);
        try launch(c, vk.vqk, .{ T, nq + nkv, 1 }, .{ 32, 1, 1 }, abi.Hix2Lfm3VQkPrepArgs{
            .q_va = q_d.va,
            .k_va = k_d.va,
            .q_norm_w_va = qnw_d.va,
            .k_norm_w_va = knw_d.va,
            .n_q = nq,
            .n_kv = nkv,
            .head_dim = hd,
            .grid_h = grid_h,
            .grid_w = grid_w,
            .tokens_per_frame = T,
            .rope_theta = theta_v,
            .eps = eps_v,
        });
        try launch(c, vk.vattn, .{ (T + 127) / 128, nq, 1 }, .{ 128, 1, 1 }, abi.Hix2Lfm3VAttnArgs{
            .q_va = q_d.va,
            .k_va = k_d.va,
            .v_va = v_d.va,
            .out_va = ao_d.va,
            .n_q = nq,
            .n_kv = nkv,
            .head_dim = hd,
            .tokens_per_frame = T,
        });
        const got_va = try c.allocator.alloc(u16, T * nq * hd);
        defer c.allocator.free(got_va);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_va), c.arena.buf, @intCast(ao_d.va - c.arena.buf.va));

        const qn = try c.allocator.alloc(f64, T * nq * hd);
        defer c.allocator.free(qn);
        const kn = try c.allocator.alloc(f64, T * nkv * hd);
        defer c.allocator.free(kn);
        const prep_head = struct {
            fn run(src: []const u16, nw: []const u16, dst: []f64, tok_n: u32, nh: u32, gw: u32, theta: f32, ep: f32) void {
                for (0..tok_n) |t| {
                    const yx = lfm3vYx(@intCast(t), gw);
                    for (0..nh) |h| {
                        const off = (t * nh + h) * 64;
                        var ss: f64 = 0;
                        for (0..64) |d| {
                            const v = util.common.f16BitsToF64(src[off + d]);
                            ss += v * v;
                        }
                        const inv = 1.0 / @sqrt(ss / 64.0 + ep);
                        var nv: [64]f64 = undefined;
                        for (0..64) |d| nv[d] = util.common.roundF16(util.common.roundF16(util.common.f16BitsToF64(src[off + d]) * inv) * util.common.f16BitsToF64(nw[d]));
                        for (0..32) |l| {
                            const pos: f64 = if (l < 16) @floatFromInt(yx.y) else @floatFromInt(yx.x);
                            const freq = 1.0 / std.math.pow(f64, @as(f64, theta), @as(f64, @floatFromInt(2 * (l & 15))) / 32.0);
                            const cs = @cos(pos * freq);
                            const sn = @sin(pos * freq);
                            dst[off + l] = nv[l] * cs - nv[l + 32] * sn;
                            dst[off + l + 32] = nv[l + 32] * cs + nv[l] * sn;
                        }
                    }
                }
            }
        }.run;
        prep_head(qh, qnw, qn, T, nq, grid_w, theta_v, eps_v);
        prep_head(kh, knw, kn, T, nkv, grid_w, theta_v, eps_v);

        const ref_va = try c.allocator.alloc(f64, T * nq * hd);
        defer c.allocator.free(ref_va);
        for (0..T) |t| {
            for (0..nq) |h| {
                const kvh = h / (nq / nkv);
                var scores: [16]f64 = undefined;
                var mx: f64 = -std.math.inf(f64);
                for (0..T) |j| {
                    var sc: f64 = 0;
                    for (0..hd) |d| sc += qn[(t * nq + h) * hd + d] * kn[(j * nkv + kvh) * hd + d];
                    scores[j] = sc * 0.125;
                    mx = @max(mx, scores[j]);
                }
                var lsum: f64 = 0;
                for (0..T) |j| {
                    scores[j] = @exp(scores[j] - mx);
                    lsum += scores[j];
                }
                for (0..hd) |d| {
                    var acc: f64 = 0;
                    for (0..T) |j| acc += scores[j] * util.common.f16BitsToF64(vh[(j * nkv + kvh) * hd + d]);
                    ref_va[(t * nq + h) * hd + d] = acc / lsum;
                }
            }
        }
        try report(out, "lfm3_vqk_vattn (4x4 grid, 16Q/8KV)", util.common.compareF16VsF64(got_va, ref_va), 6e-3);
    }
}

fn testLfm3AudioMel(c: Ctx, io: std.Io, hsaco_dir: []const u8, out: anytype) !void {
    const aud = try runner.loadModule(c.allocator, io, c.device, hsaco_dir, "lfm3_audio");
    const k_mel = try c.device.getKernel(aud, "hix2_lfm3_mel_f16");
    const k_repeat = try c.device.getKernel(aud, "hix2_lfm3_repeat_rows_f16");
    const k_cb_sum = try c.device.getKernel(aud, "hix2_lfm3_codebook_sum_f16");

    {
        const m = c.arena.mark();
        defer c.arena.reset(m);
        const pcm_len: usize = 1600;
        const F = audio_mod.frameCount(pcm_len);
        const padded: usize = (@as(usize, F) - 1) * audio_mod.hop + audio_mod.win;
        const pcm = try c.allocator.alloc(f32, padded);
        defer c.allocator.free(pcm);
        @memset(pcm, 0);
        for (0..pcm_len) |i| pcm[i] = @floatCast(0.5 * @sin(2.0 * std.math.pi * 440.0 * @as(f64, @floatFromInt(i)) / 16000.0));

        const dft = try c.allocator.alloc(f32, @as(usize, audio_mod.win) * 2 * audio_mod.n_bins);
        defer c.allocator.free(dft);
        audio_mod.buildDft(dft);
        const fb = try c.allocator.alloc(f32, @as(usize, audio_mod.n_mels) * audio_mod.n_bins);
        defer c.allocator.free(fb);
        audio_mod.buildMelFb(fb);

        const pcm_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(pcm), 128);
        const dft_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(dft), 128);
        const fb_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(fb), 128);
        const mel_d = try c.arena.alloc(@as(usize, F) * audio_mod.n_mels * 2, 128);

        try launch(c, k_mel, .{ F, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3MelArgs{
            .pcm_va = pcm_d.va,
            .dft_va = dft_d.va,
            .fb_va = fb_d.va,
            .out_va = mel_d.va,
            .n_frames = F,
            .hop = audio_mod.hop,
            .win = audio_mod.win,
            .n_bins = audio_mod.n_bins,
            .n_mels = audio_mod.n_mels,
            .pad = 0,
        });
        const got_mel = try c.allocator.alloc(u16, @as(usize, F) * audio_mod.n_mels);
        defer c.allocator.free(got_mel);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_mel), c.arena.buf, @intCast(mel_d.va - c.arena.buf.va));

        const ref_mel = try c.allocator.alloc(f64, @as(usize, F) * audio_mod.n_mels);
        defer c.allocator.free(ref_mel);
        var pw: [audio_mod.n_bins]f64 = undefined;
        for (0..F) |f| {
            const base = f * audio_mod.hop;
            for (0..audio_mod.n_bins) |b| {
                var re: f64 = 0;
                var im: f64 = 0;
                for (0..audio_mod.win) |i| {
                    const s: f64 = pcm[base + i];
                    re += s * dft[i * 2 * audio_mod.n_bins + b];
                    im += s * dft[i * 2 * audio_mod.n_bins + audio_mod.n_bins + b];
                }
                pw[b] = re * re + im * im;
            }
            for (0..audio_mod.n_mels) |mi| {
                var acc: f64 = 0;
                for (0..audio_mod.n_bins) |b| acc += fb[mi * audio_mod.n_bins + b] * pw[b];
                ref_mel[f * audio_mod.n_mels + mi] = (@log10(@max(acc, 1e-12)) + 4.0) * 0.25;
            }
        }
        try report(out, "lfm3_mel_f16 (440Hz, 1600 samples -> 9x128)", util.common.compareF16VsF64(got_mel, ref_mel), 5e-3);
    }

    // Smoke-verify repeat_rows_f16 & codebook_sum_f16
    {
        const m = c.arena.mark();
        defer c.arena.reset(m);
        const rows: u32 = 4;
        const cols: u32 = 64;
        const rep: u32 = 3;
        const in_h = try c.allocator.alloc(u16, rows * cols);
        defer c.allocator.free(in_h);
        util.common.fillDetF16(in_h, 710, 0.05);
        const in_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(in_h), 128);
        const rep_d = try c.arena.alloc(rows * rep * cols * 2, 128);
        try launch(c, k_repeat, .{ (rows * rep * cols + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3RepeatRowsArgs{
            .in_va = in_d.va,
            .out_va = rep_d.va,
            .rows = rows,
            .cols = cols,
            .rep = rep,
            .pad = 0,
        });
        const got_rep = try c.allocator.alloc(u16, rows * rep * cols);
        defer c.allocator.free(got_rep);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_rep), c.arena.buf, @intCast(rep_d.va - c.arena.buf.va));
        for (0..rows) |r| {
            for (0..rep) |j| {
                if (!std.mem.eql(u16, got_rep[(r * rep + j) * cols ..][0..cols], in_h[r * cols ..][0..cols])) return error.VerificationFailed;
            }
        }

        const n_cb: u32 = 8;
        const vocab: u32 = 16;
        const hidden: u32 = 256;
        const tab = try c.allocator.alloc(u16, n_cb * vocab * hidden);
        defer c.allocator.free(tab);
        util.common.fillDetF16(tab, 711, 0.02);
        const codes = [_]i32{ 1, 3, 5, 7, 2, 4, 6, 8 };
        const tab_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(tab), 128);
        const codes_d = try c.arena.allocUpload(c.device, std.mem.sliceAsBytes(&codes), 128);
        const sum_d = try c.arena.alloc(hidden * 2, 128);
        try launch(c, k_cb_sum, .{ (hidden + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, abi.Hix2Lfm3CodebookSumArgs{
            .table_va = tab_d.va,
            .codes_va = codes_d.va,
            .out_va = sum_d.va,
            .hidden = hidden,
            .n = n_cb,
            .vocab = vocab,
            .pad = 0,
        });
        const got_sum = try c.allocator.alloc(u16, hidden);
        defer c.allocator.free(got_sum);
        try c.device.copyD2H(std.mem.sliceAsBytes(got_sum), c.arena.buf, @intCast(sum_d.va - c.arena.buf.va));
        var ref_sum: [hidden]f64 = undefined;
        for (0..hidden) |i| {
            var acc: f64 = 0;
            for (0..n_cb) |cb| acc += util.common.f16BitsToF64(tab[(@as(usize, @intCast(codes[cb])) + vocab * cb) * hidden + i]);
            ref_sum[i] = acc;
        }
        try report(out, "lfm3_repeat_and_codebook_sum", util.common.compareF16VsF64(got_sum, &ref_sum), 2e-3);
    }
}

pub fn runTestLfm3Ops(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const k = try runner.loadKernels(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 64 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    const c = Ctx{ .allocator = allocator, .device = device, .q = q, .sig = sig, .k = &k, .arena = &arena };
    try testRmsNorm(c, false, out);
    try testRmsNorm(c, true, out);
    try testSwiglu(c, out);
    try testShortConv(c, 7, 2048, out);
    try testShortConv(c, 3, 768, out);
    try testShortConvTiled(c, 7, 2048, out);
    try testMlpSwigluGemm(c, out);
    // backbone full layer: hd 128, partial rope 0.5 -> 32 angles; SWA layer: window 8 (scaled down from 256)
    try testAttention(c, .{ .n_q = 16, .n_kv = 4, .hd = 128, .rope_angles = 32, .window = 0, .theta = 1.0e6 }, out);
    try testAttention(c, .{ .n_q = 16, .n_kv = 4, .hd = 128, .rope_angles = 64, .window = 8, .theta = 1.0e4 }, out);
    // depthformer: hd 32, 32Q/8KV
    try testAttention(c, .{ .n_q = 32, .n_kv = 8, .hd = 32, .rope_angles = 16, .window = 0, .theta = 1.0e6 }, out);
    try testLfm3VcnAndVisionPrep(c, io, hsaco_dir, topo, out);
    try testLfm3AudioMel(c, io, hsaco_dir, out);
    try out.flush();
}
