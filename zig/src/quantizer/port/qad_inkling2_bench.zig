// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! Standalone Inkling-2-Mini routed MoE QAD microbenchmark comparing:
//!   - Baseline single-threaded `evalSoftcapMoeMicrobatchRef`
//!   - Streaming CPU (`qad_pool` + orthogonal `w2` + SIMD + `fastCosPiNormPlusIntVec8`)
//!   - Cached CPU (frozen `w13` `gu_raw` + `out_term` cache)
//!   - Streaming Metal (`qad_pool` `w13` + Metal post-`w13`, exact production mode for 768x2048)
//!   - Cached Metal (frozen `w13` cache + single-command-buffer Metal)
//!
//! Default geometry matches `thinkingmachines/Inkling-2-Mini` (`128` experts,
//! `H=2304`, `I=1152`, `batch=4`, `seq_len=512`, `top_k=8`, `rfs_a=0.06`,
//! `gate_cap=4.0`, `up_cap=25.0`, `w13 k_out=4`, `w2 rot_out=128`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const q4_layer = @import("qad_qwen4_layer.zig");
const q4_metal = @import("qad_qwen4_metal.zig");
const i2_eng = @import("qad_inkling2_engine.zig");

fn vecNormF64(s: []const f32) f64 {
    var acc: f64 = 0.0;
    for (s) |v| acc += @as(f64, v) * @as(f64, v);
    return @sqrt(acc);
}

fn fillDummyExpert(alloc: Allocator, rows: usize, cols: usize, rot_in: u16, rot_out: u16, k_out: usize, rng: std.Random) !q4_layer.QuantExpertProj {
    const q_unit = try alloc.alloc(f32, rows * cols);
    errdefer alloc.free(q_unit);
    for (q_unit) |*v| v.* = @floatFromInt(rng.intRangeAtMost(i8, -12, 12));
    const row_scale = try alloc.alloc(f32, rows);
    errdefer alloc.free(row_scale);
    for (row_scale) |*v| v.* = 0.008 + rng.float(f32) * 0.006;
    const ptq_rs = try alloc.dupe(f32, row_scale);
    errdefer alloc.free(ptq_rs);
    const grad_rs = try alloc.alloc(f32, rows);
    errdefer alloc.free(grad_rs);
    @memset(grad_rs, 0.0);

    var out_idx: []u16 = &.{};
    var out_w: []i8 = &.{};
    var out_scale: []f32 = &.{};
    if (k_out > 0) {
        out_idx = try alloc.alloc(u16, k_out);
        out_w = try alloc.alloc(i8, rows * k_out);
        out_scale = try alloc.alloc(f32, rows);
        for (0..k_out) |k| out_idx[k] = @intCast((k * 17) % cols);
        for (out_w) |*v| v.* = rng.intRangeAtMost(i8, -15, 15);
        for (out_scale) |*v| v.* = 0.002 + rng.float(f32) * 0.003;
    }

    return .{
        .cid = 17,
        .bpw_x100 = 375,
        .rows = rows,
        .cols = cols,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .blk_k = 0,
        .q_unit = q_unit,
        .row_scale = row_scale,
        .ptq_row_scale = ptq_rs,
        .grad_row_scale = grad_rs,
        .out_idx = out_idx,
        .out_w = out_w,
        .out_scale = out_scale,
    };
}

fn clearGrads(pairs: []q4_layer.QuantExpertPair) void {
    for (pairs) |*ep| {
        @memset(ep.w13.grad_row_scale, 0.0);
        @memset(ep.w2.grad_row_scale, 0.0);
    }
}

fn gradNorms(pairs: []const q4_layer.QuantExpertPair) struct { g13: f64, g2: f64 } {
    var s13: f64 = 0.0;
    var s2: f64 = 0.0;
    for (pairs) |*ep| {
        const n13 = vecNormF64(ep.w13.grad_row_scale);
        const n2 = vecNormF64(ep.w2.grad_row_scale);
        s13 += n13 * n13;
        s2 += n2 * n2;
    }
    return .{ .g13 = @sqrt(s13), .g2 = @sqrt(s2) };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var n_exp: usize = 128;
    var h: usize = 2304;
    var inter: usize = 1152;
    var batch: usize = 4;
    var seq_len: usize = 512;
    var top_k: usize = 8;
    var steps: usize = 10;
    var rfs_a: f64 = 0.06;
    var gate_cap: f32 = 4.0;
    var up_cap: f32 = 25.0;
    var run_ref: bool = true;

    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);
    var ai: usize = 1;
    while (ai < args.len) : (ai += 1) {
        const a = args[ai];
        if (std.mem.eql(u8, a, "--experts") and ai + 1 < args.len) {
            ai += 1;
            n_exp = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--h") and ai + 1 < args.len) {
            ai += 1;
            h = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--i") and ai + 1 < args.len) {
            ai += 1;
            inter = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--batch") and ai + 1 < args.len) {
            ai += 1;
            batch = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--seq-len") and ai + 1 < args.len) {
            ai += 1;
            seq_len = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--top-k") and ai + 1 < args.len) {
            ai += 1;
            top_k = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--steps") and ai + 1 < args.len) {
            ai += 1;
            steps = try std.fmt.parseInt(usize, args[ai], 10);
        } else if (std.mem.eql(u8, a, "--rfs-a") and ai + 1 < args.len) {
            ai += 1;
            rfs_a = try std.fmt.parseFloat(f64, args[ai]);
        } else if (std.mem.eql(u8, a, "--no-ref")) {
            run_ref = false;
        }
    }
    _ = &gate_cap;
    _ = &up_cap;

    var prng = std.Random.DefaultPrng.init(0x12_B31C);
    const rng = prng.random();

    const pairs = try allocator.alloc(q4_layer.QuantExpertPair, n_exp);
    defer {
        for (pairs) |*ep| ep.deinit(allocator);
        allocator.free(pairs);
    }
    for (pairs) |*ep| {
        const w13 = try fillDummyExpert(allocator, 2 * inter, h, 128, 1, 4, rng);
        const w2 = try fillDummyExpert(allocator, h, inter, 128, 128, 0, rng);
        ep.* = .{ .w13 = w13, .w2 = w2 };
    }

    const xs = try allocator.alloc(f32, batch * seq_len * h);
    defer allocator.free(xs);
    const ys = try allocator.alloc(f32, batch * seq_len * h);
    defer allocator.free(ys);
    const rids = try allocator.alloc(u16, batch * seq_len * top_k);
    defer allocator.free(rids);
    const rwts = try allocator.alloc(f32, batch * seq_len * top_k);
    defer allocator.free(rwts);
    for (xs) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (ys) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (0..batch * seq_len) |t| {
        for (0..top_k) |k| {
            rids[t * top_k + k] = @intCast((t * 7 + k * 13) % n_exp);
            rwts[t * top_k + k] = 8.0 / @as(f32, @floatFromInt(top_k));
        }
    }

    const samples = try allocator.alloc(i2_eng.MoeVisitSample, batch);
    defer allocator.free(samples);
    const idxs = try allocator.alloc(usize, batch);
    defer allocator.free(idxs);
    for (0..batch) |bi| {
        samples[bi] = .{
            .seq_len = seq_len,
            .top_k = top_k,
            .x_in = xs[bi * seq_len * h ..][0 .. seq_len * h],
            .route_ids = rids[bi * seq_len * top_k ..][0 .. seq_len * top_k],
            .route_wts = rwts[bi * seq_len * top_k ..][0 .. seq_len * top_k],
            .y_target = ys[bi * seq_len * h ..][0 .. seq_len * h],
        };
        idxs[bi] = bi;
    }

    const MemCtx = struct {
        samples: []const i2_eng.MoeVisitSample,
        fn isTrain(_: ?*const anyopaque, _: usize) bool {
            return true;
        }
        fn readX(ptr: ?*const anyopaque, idx: usize, out: []f32) anyerror!void {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            @memcpy(out, c.samples[idx].x_in);
        }
        fn readRoute(ptr: ?*const anyopaque, idx: usize, r_o: []u16, w_o: []f32) anyerror!void {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            @memcpy(r_o, c.samples[idx].route_ids);
            @memcpy(w_o, c.samples[idx].route_wts);
        }
        fn readY(ptr: ?*const anyopaque, idx: usize, out: []f32) anyerror!void {
            const c: *const @This() = @ptrCast(@alignCast(ptr.?));
            @memcpy(out, c.samples[idx].y_target);
        }
    };
    const mctx = MemCtx{ .samples = samples };
    const src = i2_eng.PooledVisitSource{
        .n_samples = batch,
        .seq_len = seq_len,
        .top_k = top_k,
        .h = h,
        .ctx = @ptrCast(&mctx),
        .is_train_fn = MemCtx.isTrain,
        .read_x_fn = MemCtx.readX,
        .read_route_fn = MemCtx.readRoute,
        .read_y_fn = MemCtx.readY,
    };

    std.debug.print(
        "qad_inkling2_bench: experts={d} H={d} I={d} batch={d} seq_len={d} top_k={d} rfs_a={d:.2} gate_cap={d:.1} up_cap={d:.1} steps={d}\n",
        .{ n_exp, h, inter, batch, seq_len, top_k, rfs_a, gate_cap, up_cap, steps },
    );

    if (run_ref) {
        clearGrads(pairs);
        const t0 = std.Io.Timestamp.now(io, .awake);
        const ref_loss = try i2_eng.evalSoftcapMoeMicrobatchRef(allocator, pairs, samples, idxs, gate_cap, up_cap, rfs_a, 1.0, true);
        const ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
        const gn = gradNorms(pairs);
        clearGrads(pairs);
        const t1 = std.Io.Timestamp.now(io, .awake);
        const ref_ev = try i2_eng.evalSoftcapMoeMicrobatchRef(allocator, pairs, samples, idxs, gate_cap, up_cap, rfs_a, 1.0, false);
        const ev_ms = @as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6;
        std.debug.print(
            "  baseline_ref     train={d:.2} ms/step  eval={d:.2} ms/step  loss={d:.6}  ev={d:.6}  ||g13||={d:.6}  ||g2||={d:.6}\n",
            .{ ms, ev_ms, ref_loss, ref_ev, gn.g13, gn.g2 },
        );
    }

    const ModeCfg = struct { label: []const u8, cache_bytes: usize, use_metal: bool };
    const modes = [_]ModeCfg{
        .{ .label = "cpu_stream  ", .cache_bytes = 0, .use_metal = false },
        .{ .label = "cpu_cached  ", .cache_bytes = i2_eng.InklingQadWorkspace.DEFAULT_W13_CACHE_MAX_BYTES, .use_metal = false },
        .{ .label = "metal_stream", .cache_bytes = 0, .use_metal = true },
        .{ .label = "metal_cached", .cache_bytes = i2_eng.InklingQadWorkspace.DEFAULT_W13_CACHE_MAX_BYTES, .use_metal = true },
    };
    for (modes) |mc| {
        if (mc.use_metal and !q4_metal.metalAvailable()) continue;
        var ws = i2_eng.InklingQadWorkspace{
            .w13_cache_max_bytes = mc.cache_bytes,
            .allow_metal = mc.use_metal,
            .use_metal_override = mc.use_metal,
        };
        defer ws.deinit(allocator);
        if (mc.cache_bytes > 0) try ws.tryBuildFullW13Cache(allocator, pairs, src, idxs);

        // Warmup.
        clearGrads(pairs);
        _ = try i2_eng.evalSoftcapMoeMicrobatchWs(allocator, &ws, pairs, samples, idxs, idxs, gate_cap, up_cap, rfs_a, 1.0, true);
        _ = try i2_eng.evalSoftcapMoeMicrobatchWs(allocator, &ws, pairs, samples, idxs, idxs, gate_cap, up_cap, rfs_a, 1.0, false);

        var last_loss: f64 = 0.0;
        var last_gn: @TypeOf(gradNorms(pairs)) = .{ .g13 = 0.0, .g2 = 0.0 };
        const m0 = q4_metal.metalCalls();
        const t0 = std.Io.Timestamp.now(io, .awake);
        for (0..steps) |_| {
            clearGrads(pairs);
            last_loss = try i2_eng.evalSoftcapMoeMicrobatchWs(allocator, &ws, pairs, samples, idxs, idxs, gate_cap, up_cap, rfs_a, 1.0, true);
            last_gn = gradNorms(pairs);
        }
        const train_ms = (@as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6) / @as(f64, @floatFromInt(steps));
        const m_tr = q4_metal.metalCalls() - m0;

        var ev_loss: f64 = 0.0;
        const t1 = std.Io.Timestamp.now(io, .awake);
        for (0..steps) |_| {
            ev_loss = try i2_eng.evalSoftcapMoeMicrobatchWs(allocator, &ws, pairs, samples, idxs, idxs, gate_cap, up_cap, rfs_a, 1.0, false);
        }
        const eval_ms = (@as(f64, @floatFromInt(t1.durationTo(std.Io.Timestamp.now(io, .awake)).nanoseconds)) / 1e6) / @as(f64, @floatFromInt(steps));
        std.debug.print(
            "  {s}     train={d:.2} ms/step  eval={d:.2} ms/step  (metal={d})  loss={d:.6}  ev={d:.6}  ||g13||={d:.6}  ||g2||={d:.6}\n",
            .{ mc.label, train_ms, eval_ms, m_tr, last_loss, ev_loss, last_gn.g13, last_gn.g2 },
        );
    }
}
