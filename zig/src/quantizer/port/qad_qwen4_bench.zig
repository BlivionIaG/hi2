// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Synthetic Qwen4/Inkling-2 MoE QAD microbenchmark & per-substage profiler.
//! Shape defaults match Qwen4-35B-A3B: 256 experts, H=2048, I=512, top_k=8,
//! batch=4, seq_len=512. Run via:
//!   cd zig/tools/quantizer && zig build bench-qad -Doptimize=ReleaseFast

const std = @import("std");
const hi2_v6 = @import("hi2_v6");
const qad_v6 = @import("qad_v6.zig");
const q4_cfg = @import("qwen4_config.zig");
const q4_ops = @import("qad_qwen4_ops.zig");
const q4_layer = @import("qad_qwen4_layer.zig");
const q4_metal = @import("qad_qwen4_metal.zig");

fn nowNs(io: std.Io) i96 {
    return std.Io.Clock.Timestamp.now(io, .awake).raw.nanoseconds;
}

fn diffMs(t0: i96, t1: i96) f64 {
    return @as(f64, @floatFromInt(t1 - t0)) * 1e-6;
}

const ProfileStats = struct {
    csr_ns: u64 = 0,
    w13_gather_ns: u64 = 0,
    w13_fwht_ns: u64 = 0,
    w13_a8_ns: u64 = 0,
    w13_gemm_ns: u64 = 0,
    w13_scale_ns: u64 = 0,
    swiglu_fwd_ns: u64 = 0,
    w2_fwht_ns: u64 = 0,
    w2_a8_ns: u64 = 0,
    w2_gemm_ns: u64 = 0,
    w2_scale_ns: u64 = 0,
    scatter_ns: u64 = 0,
    mse_ns: u64 = 0,
    bwd_gather_ns: u64 = 0,
    w2_bwd_scale_ns: u64 = 0,
    w2_bwd_gemm_ns: u64 = 0,
    w2_bwd_inv_ns: u64 = 0,
    swiglu_bwd_ns: u64 = 0,
    w13_bwd_scale_ns: u64 = 0,
    alloc_ns: u64 = 0,
    total_ns: u64 = 0,
};

fn profileOneStepSerial(
    alloc: std.mem.Allocator,
    io: std.Io,
    experts: []q4_layer.QuantExpertPair,
    seqs: []const q4_layer.FrozenPrefixSeq,
    idxs: []const usize,
    rfs_a: f64,
    stats: *ProfileStats,
) !f64 {
    const t_step0 = nowNs(io);
    const n_exp = experts.len;
    const h = seqs[idxs[0]].hidden;
    const top_k = seqs[idxs[0]].top_k;
    const t_len = seqs[idxs[0]].seq_len;
    const inter = experts[0].w2.cols;
    const total_tok = idxs.len * t_len;
    const total_pairs = total_tok * top_k;

    const t_a0 = nowNs(io);
    const counts = try alloc.alloc(usize, n_exp);
    defer alloc.free(counts);
    const offsets = try alloc.alloc(usize, n_exp + 1);
    defer alloc.free(offsets);
    const cursors = try alloc.alloc(usize, n_exp);
    defer alloc.free(cursors);
    const tok_idx = try alloc.alloc(u32, total_pairs);
    defer alloc.free(tok_idx);
    const pair_rw = try alloc.alloc(f32, total_pairs);
    defer alloc.free(pair_rw);
    const r_sum = try alloc.alloc(f32, total_tok * h);
    defer alloc.free(r_sum);
    const g_rs = try alloc.alloc(f32, total_tok * h);
    defer alloc.free(g_rs);
    const gu_save = try alloc.alloc(f32, total_pairs * 2 * inter);
    defer alloc.free(gu_save);
    const gu_raw_save = try alloc.alloc(f32, total_pairs * 2 * inter);
    defer alloc.free(gu_raw_save);
    const y_raw_save = try alloc.alloc(f32, total_pairs * h);
    defer alloc.free(y_raw_save);
    const mid_g_save = try alloc.alloc(f32, total_pairs * inter);
    defer alloc.free(mid_g_save);
    stats.alloc_ns += @intCast(nowNs(io) - t_a0);

    const t_c0 = nowNs(io);
    @memset(counts, 0);
    for (idxs) |si| {
        for (seqs[si].route_ids) |eid| counts[eid] += 1;
    }
    offsets[0] = 0;
    for (0..n_exp) |e| offsets[e + 1] = offsets[e] + counts[e];
    @memcpy(cursors, offsets[0..n_exp]);
    for (idxs, 0..) |si, bi| {
        const s = &seqs[si];
        const base_tok = bi * t_len;
        for (0..t_len) |t| {
            const flat_t: u32 = @intCast(base_tok + t);
            for (0..top_k) |kk| {
                const p = t * top_k + kk;
                const e = s.route_ids[p];
                const dst = cursors[e];
                cursors[e] = dst + 1;
                tok_idx[dst] = flat_t;
                pair_rw[dst] = s.route_weights[p];
            }
        }
    }
    @memset(r_sum, 0.0);
    stats.csr_ns += @intCast(nowNs(io) - t_c0);

    var max_cnt: usize = 0;
    for (counts) |c| max_cnt = @max(max_cnt, c);
    const x_e = try alloc.alloc(f32, max_cnt * h);
    defer alloc.free(x_e);
    const x_q = try alloc.alloc(f32, max_cnt * h);
    defer alloc.free(x_q);
    const mid_e = try alloc.alloc(f32, max_cnt * inter);
    defer alloc.free(mid_e);
    const mid_q = try alloc.alloc(f32, max_cnt * inter);
    defer alloc.free(mid_q);
    const y_e = try alloc.alloc(f32, max_cnt * h);
    defer alloc.free(y_e);
    const g_ye = try alloc.alloc(f32, max_cnt * h);
    defer alloc.free(g_ye);
    const gy_sc = try alloc.alloc(f32, max_cnt * h);
    defer alloc.free(gy_sc);
    const g_mid = try alloc.alloc(f32, max_cnt * inter);
    defer alloc.free(g_mid);
    const g_gu = try alloc.alloc(f32, max_cnt * 2 * inter);
    defer alloc.free(g_gu);

    for (0..n_exp) |e| {
        const m = counts[e];
        if (m == 0) continue;
        const p0 = offsets[e];
        const ep = &experts[e];

        var t0 = nowNs(io);
        for (0..m) |i| {
            const flat_t = tok_idx[p0 + i];
            const bi = flat_t / t_len;
            const t = flat_t % t_len;
            @memcpy(x_e[i * h ..][0..h], seqs[idxs[bi]].blk_in[t * h ..][0..h]);
        }
        stats.w13_gather_ns += @intCast(nowNs(io) - t0);

        t0 = nowNs(io);
        try q4_layer.forwardFwhtRowsF32(alloc, x_e[0 .. m * h], m, h, ep.w13.rot_in, hi2_v6.SEED_COL, 0);
        stats.w13_fwht_ns += @intCast(nowNs(io) - t0);

        t0 = nowNs(io);
        try qad_v6.rfsActPertokForwardNoGrad(x_e[0 .. m * h], m, h, x_q[0 .. m * h]);
        stats.w13_a8_ns += @intCast(nowNs(io) - t0);

        const gu_raw = gu_raw_save[p0 * 2 * inter ..][0 .. m * 2 * inter];
        const gu_out = gu_save[p0 * 2 * inter ..][0 .. m * 2 * inter];
        t0 = nowNs(io);
        q4_ops.matmulNt(x_q[0 .. m * h], ep.w13.q_unit, gu_raw, m, 2 * inter, h);
        stats.w13_gemm_ns += @intCast(nowNs(io) - t0);

        t0 = nowNs(io);
        for (0..m) |t| {
            const yr = gu_raw[t * 2 * inter ..][0 .. 2 * inter];
            const yo = gu_out[t * 2 * inter ..][0 .. 2 * inter];
            for (0..2 * inter) |r| yo[r] = yr[r] * ep.w13.row_scale[r];
        }
        stats.w13_scale_ns += @intCast(nowNs(io) - t0);

        t0 = nowNs(io);
        for (0..m) |i| {
            const g = gu_out[i * 2 * inter ..][0..inter];
            const u = gu_out[i * 2 * inter + inter ..][0..inter];
            const md = mid_e[i * inter ..][0..inter];
            for (0..inter) |j| md[j] = q4_ops.siluF32(g[j]) * u[j];
        }
        stats.swiglu_fwd_ns += @intCast(nowNs(io) - t0);

        t0 = nowNs(io);
        try q4_layer.forwardFwhtRowsF32(alloc, mid_e[0 .. m * inter], m, inter, ep.w2.rot_in, hi2_v6.SEED_COL, 0);
        stats.w2_fwht_ns += @intCast(nowNs(io) - t0);

        const mid_g = mid_g_save[p0 * inter ..][0 .. m * inter];
        t0 = nowNs(io);
        try qad_v6.rfsActPertokForward(mid_e[0 .. m * inter], m, inter, rfs_a, mid_q[0 .. m * inter], mid_g);
        stats.w2_a8_ns += @intCast(nowNs(io) - t0);

        const y_raw = y_raw_save[p0 * h ..][0 .. m * h];
        t0 = nowNs(io);
        q4_ops.matmulNt(mid_q[0 .. m * inter], ep.w2.q_unit, y_raw, m, h, inter);
        stats.w2_gemm_ns += @intCast(nowNs(io) - t0);

        t0 = nowNs(io);
        for (0..m) |t| {
            const yr = y_raw[t * h ..][0..h];
            const yo = y_e[t * h ..][0..h];
            for (0..h) |r| yo[r] = yr[r] * ep.w2.row_scale[r];
        }
        stats.w2_scale_ns += @intCast(nowNs(io) - t0);

        t0 = nowNs(io);
        for (0..m) |i| {
            const flat_t = tok_idx[p0 + i];
            const rw = pair_rw[p0 + i];
            const src = y_e[i * h ..][0..h];
            const dst = r_sum[flat_t * h ..][0..h];
            for (0..h) |d| dst[d] += rw * src[d];
        }
        stats.scatter_ns += @intCast(nowNs(io) - t0);
    }

    const t_m0 = nowNs(io);
    var total_loss: f64 = 0.0;
    const inv_tok: f64 = 1.0 / @as(f64, @floatFromInt(t_len * h));
    for (idxs, 0..) |si, bi| {
        const s = &seqs[si];
        const base_tok = bi * t_len;
        for (0..t_len) |t| {
            const flat_t = base_tok + t;
            const asum: f64 = s.alpha_sum[t];
            const rs = r_sum[flat_t * h ..][0..h];
            const ys = s.y_star[t * h ..][0..h];
            const gr = g_rs[flat_t * h ..][0..h];
            for (0..h) |d| {
                const diff = @as(f64, rs[d]) - @as(f64, ys[d]);
                total_loss += asum * diff * diff * inv_tok;
                gr[d] = @floatCast(2.0 * asum * diff * inv_tok);
            }
        }
    }
    stats.mse_ns += @intCast(nowNs(io) - t_m0);

    for (0..n_exp) |e| {
        const m = counts[e];
        if (m == 0) continue;
        const p0 = offsets[e];
        const ep = &experts[e];

        var t0 = nowNs(io);
        for (0..m) |i| {
            const flat_t = tok_idx[p0 + i];
            const rw = pair_rw[p0 + i];
            const gr = g_rs[flat_t * h ..][0..h];
            const gy = g_ye[i * h ..][0..h];
            for (0..h) |d| gy[d] = rw * gr[d];
        }
        stats.bwd_gather_ns += @intCast(nowNs(io) - t0);

        const y_raw = y_raw_save[p0 * h ..][0 .. m * h];
        t0 = nowNs(io);
        for (0..m) |t| {
            const gy = g_ye[t * h ..][0..h];
            const yr = y_raw[t * h ..][0..h];
            const gs = gy_sc[t * h ..][0..h];
            for (0..h) |r| {
                const gyr: f64 = gy[r];
                ep.w2.grad_row_scale[r] = @floatCast(@as(f64, ep.w2.grad_row_scale[r]) + gyr * @as(f64, yr[r]));
                gs[r] = @floatCast(gyr * @as(f64, ep.w2.row_scale[r]));
            }
        }
        stats.w2_bwd_scale_ns += @intCast(nowNs(io) - t0);

        t0 = nowNs(io);
        q4_ops.matmulNn(gy_sc[0 .. m * h], ep.w2.q_unit, g_mid[0 .. m * inter], m, inter, h);
        stats.w2_bwd_gemm_ns += @intCast(nowNs(io) - t0);

        const mid_g = mid_g_save[p0 * inter ..][0 .. m * inter];
        t0 = nowNs(io);
        for (0..m) |t| {
            const gx = g_mid[t * inter ..][0..inter];
            const xg = mid_g[t * inter ..][0..inter];
            for (0..inter) |c| gx[c] = @floatCast(@as(f64, gx[c]) * @as(f64, xg[c]));
            q4_layer.inverseFwhtInplaceF32(gx, ep.w2.rot_in, hi2_v6.SEED_COL, 0);
        }
        stats.w2_bwd_inv_ns += @intCast(nowNs(io) - t0);

        const gu_e = gu_save[p0 * 2 * inter ..][0 .. m * 2 * inter];
        t0 = nowNs(io);
        for (0..m) |i| {
            const g = gu_e[i * 2 * inter ..][0..inter];
            const u = gu_e[i * 2 * inter + inter ..][0..inter];
            const gm = g_mid[i * inter ..][0..inter];
            const gg = g_gu[i * 2 * inter ..][0 .. 2 * inter];
            for (0..inter) |j| {
                gg[j] = gm[j] * u[j] * q4_ops.siluGradF32(g[j]);
                gg[inter + j] = gm[j] * q4_ops.siluF32(g[j]);
            }
        }
        stats.swiglu_bwd_ns += @intCast(nowNs(io) - t0);

        const gu_raw = gu_raw_save[p0 * 2 * inter ..][0 .. m * 2 * inter];
        t0 = nowNs(io);
        for (0..m) |t| {
            const gg = g_gu[t * 2 * inter ..][0 .. 2 * inter];
            const gr = gu_raw[t * 2 * inter ..][0 .. 2 * inter];
            for (0..2 * inter) |r| {
                ep.w13.grad_row_scale[r] = @floatCast(@as(f64, ep.w13.grad_row_scale[r]) + @as(f64, gg[r]) * @as(f64, gr[r]));
            }
        }
        stats.w13_bwd_scale_ns += @intCast(nowNs(io) - t0);
    }

    stats.total_ns += @intCast(nowNs(io) - t_step0);
    return total_loss;
}

fn l2Norm(xs: []const f32) f64 {
    var s: f64 = 0.0;
    for (xs) |v| {
        const vf: f64 = v;
        s += vf * vf;
    }
    return @sqrt(s);
}

fn makeSynthProj(alloc: std.mem.Allocator, rng: std.Random, cid: u8, rows: usize, cols: usize, rot_in: u16, rot_out: u16) !q4_layer.QuantExpertProj {
    const q_unit = try alloc.alloc(f32, rows * cols);
    errdefer alloc.free(q_unit);
    for (q_unit) |*v| v.* = @floatFromInt(rng.intRangeAtMost(i8, -7, 7));
    const rs = try alloc.alloc(f32, rows);
    errdefer alloc.free(rs);
    for (rs) |*v| v.* = 0.015 + 0.01 * rng.float(f32);
    const ptq_rs = try alloc.dupe(f32, rs);
    errdefer alloc.free(ptq_rs);
    const grs = try alloc.alloc(f32, rows);
    errdefer alloc.free(grs);
    @memset(grs, 0.0);
    return .{
        .cid = cid,
        .bpw_x100 = 350,
        .rows = rows,
        .cols = cols,
        .rot_in = rot_in,
        .rot_out = rot_out,
        .blk_k = 0,
        .q_unit = q_unit,
        .row_scale = rs,
        .ptq_row_scale = ptq_rs,
        .grad_row_scale = grs,
        .out_idx = try alloc.alloc(u16, 0),
        .out_w = try alloc.alloc(i8, 0),
        .out_scale = try alloc.alloc(f32, 0),
    };
}

pub fn main(init: std.process.Init) !void {
    const alloc = init.gpa;
    const io = init.io;

    const n_exp: usize = 256;
    const h: usize = 2048;
    const inter: usize = 512;
    const batch: usize = 4;
    const t_len: usize = 512;
    const top_k: usize = 8;
    const warmup: usize = 2;
    const steps: usize = 10;
    const n_seqs: usize = 4;
    const rfs_a: f64 = 0.06;

    std.debug.print(
        "qad_qwen4_bench: experts={d} H={d} I={d} batch={d} seq_len={d} top_k={d} rfs_a={d:.2} steps={d}\n",
        .{ n_exp, h, inter, batch, t_len, top_k, rfs_a, steps },
    );

    var prng = std.Random.DefaultPrng.init(0x51A4_2026);
    const rng = prng.random();

    const experts = try alloc.alloc(q4_layer.QuantExpertPair, n_exp);
    defer {
        for (experts) |*ep| ep.deinit(alloc);
        alloc.free(experts);
    }
    for (experts) |*ep| {
        ep.* = .{
            .w13 = try makeSynthProj(alloc, rng, q4_cfg.CID_U24_P3SUM_K3P5, 2 * inter, h, 128, 1),
            .w2 = try makeSynthProj(alloc, rng, q4_cfg.CID_U24_TRI_K4, h, inter, 128, 1),
        };
    }

    const seqs = try alloc.alloc(q4_layer.FrozenPrefixSeq, n_seqs);
    defer {
        for (seqs) |*s| s.deinit(alloc);
        alloc.free(seqs);
    }
    for (seqs) |*s| {
        const blk_in = try alloc.alloc(f32, t_len * h);
        for (blk_in) |*v| v.* = rng.floatNorm(f32) * 0.25;
        const y_star = try alloc.alloc(f32, t_len * h);
        for (y_star) |*v| v.* = rng.floatNorm(f32) * 0.5;
        const asum = try alloc.alloc(f32, t_len);
        for (asum) |*v| v.* = 0.8 + 0.4 * rng.float(f32);
        const rids = try alloc.alloc(u16, t_len * top_k);
        const rwts = try alloc.alloc(f32, t_len * top_k);
        for (0..t_len) |t| {
            var sum_w: f32 = 0.0;
            for (0..top_k) |kk| {
                // Distinct pseudo-random experts per token
                rids[t * top_k + kk] = @intCast((rng.int(usize) % n_exp));
                const w = 0.2 + rng.float(f32);
                rwts[t * top_k + kk] = w;
                sum_w += w;
            }
            for (0..top_k) |kk| rwts[t * top_k + kk] /= sum_w;
        }
        s.* = .{
            .seq_len = t_len,
            .hidden = h,
            .top_k = top_k,
            .blk_in = blk_in,
            .route_ids = rids,
            .route_weights = rwts,
            .y_star = y_star,
            .alpha_sum = asum,
            .c_const = 0.0,
        };
    }

    const idxs = [_]usize{ 0, 1, 2, 3 };
    var ws = q4_layer.QadWorkspace{};
    defer ws.deinit(alloc);

    // Warmup + measure evalRoutedMoeMicrobatch (compute_grad=true).
    for (0..warmup) |_| {
        for (experts) |*ep| {
            @memset(ep.w13.grad_row_scale, 0.0);
            @memset(ep.w2.grad_row_scale, 0.0);
        }
        _ = try q4_layer.evalRoutedMoeMicrobatch(alloc, &ws, experts, seqs, &idxs, rfs_a, 1.0, true);
    }

    var last_loss: f64 = 0.0;
    q4_metal.resetMetalCalls();
    const t_mb0 = nowNs(io);
    for (0..steps) |_| {
        for (experts) |*ep| {
            @memset(ep.w13.grad_row_scale, 0.0);
            @memset(ep.w2.grad_row_scale, 0.0);
        }
        last_loss = try q4_layer.evalRoutedMoeMicrobatch(alloc, &ws, experts, seqs, &idxs, rfs_a, 1.0, true);
    }
    const mb_ms = diffMs(t_mb0, nowNs(io)) / @as(f64, @floatFromInt(steps));
    const tr_metal_calls = q4_metal.metalCalls();

    var g13_sq: f64 = 0.0;
    var g2_sq: f64 = 0.0;
    for (experts) |*ep| {
        const n1 = l2Norm(ep.w13.grad_row_scale);
        const n2 = l2Norm(ep.w2.grad_row_scale);
        g13_sq += n1 * n1;
        g2_sq += n2 * n2;
    }

    // Measure eval-only (compute_grad=false).
    q4_metal.resetMetalCalls();
    const t_ev0 = nowNs(io);
    var ev_loss: f64 = 0.0;
    for (0..steps) |_| {
        ev_loss = try q4_layer.evalRoutedMoeMicrobatch(alloc, &ws, experts, seqs, &idxs, rfs_a, 1.0, false);
    }
    const ev_ms = diffMs(t_ev0, nowNs(io)) / @as(f64, @floatFromInt(steps));
    const ev_metal_calls = q4_metal.metalCalls();

    std.debug.print(
        "evalRoutedMoeMicrobatch: train={d:.2} ms/step (metal={d})  eval={d:.2} ms/step (metal={d})  loss={d:.6}  ev_loss={d:.6}  ||g13||={d:.6}  ||g2||={d:.6}\n",
        .{ mb_ms, tr_metal_calls, ev_ms, ev_metal_calls, last_loss, ev_loss, @sqrt(g13_sq), @sqrt(g2_sq) },
    );

    // Serial per-substage breakdown (3 steps).
    const p_steps: usize = 3;
    var st = ProfileStats{};
    for (0..p_steps) |_| {
        for (experts) |*ep| {
            @memset(ep.w13.grad_row_scale, 0.0);
            @memset(ep.w2.grad_row_scale, 0.0);
        }
        _ = try profileOneStepSerial(alloc, io, experts, seqs, &idxs, rfs_a, &st);
    }
    const inv_p = 1e-6 / @as(f64, @floatFromInt(p_steps));
    const tot = @as(f64, @floatFromInt(st.total_ns)) * inv_p;
    const rows = [_]struct { name: []const u8, ns: u64 }{
        .{ .name = "alloc/free", .ns = st.alloc_ns },
        .{ .name = "csr+memset", .ns = st.csr_ns },
        .{ .name = "w13_gather", .ns = st.w13_gather_ns },
        .{ .name = "w13_fwht", .ns = st.w13_fwht_ns },
        .{ .name = "w13_a8", .ns = st.w13_a8_ns },
        .{ .name = "w13_gemm", .ns = st.w13_gemm_ns },
        .{ .name = "w13_scale", .ns = st.w13_scale_ns },
        .{ .name = "swiglu_fwd", .ns = st.swiglu_fwd_ns },
        .{ .name = "w2_fwht", .ns = st.w2_fwht_ns },
        .{ .name = "w2_a8", .ns = st.w2_a8_ns },
        .{ .name = "w2_gemm", .ns = st.w2_gemm_ns },
        .{ .name = "w2_scale", .ns = st.w2_scale_ns },
        .{ .name = "r_sum_scatter", .ns = st.scatter_ns },
        .{ .name = "mse+g_rs", .ns = st.mse_ns },
        .{ .name = "bwd_gather", .ns = st.bwd_gather_ns },
        .{ .name = "w2_bwd_scale", .ns = st.w2_bwd_scale_ns },
        .{ .name = "w2_bwd_gemm", .ns = st.w2_bwd_gemm_ns },
        .{ .name = "w2_bwd_inv", .ns = st.w2_bwd_inv_ns },
        .{ .name = "swiglu_bwd", .ns = st.swiglu_bwd_ns },
        .{ .name = "w13_bwd_scale", .ns = st.w13_bwd_scale_ns },
    };
    std.debug.print("Serial per-substage breakdown (total={d:.2} ms/step):\n", .{tot});
    for (rows) |r| {
        const ms = @as(f64, @floatFromInt(r.ns)) * inv_p;
        std.debug.print("  {s:<16} {d:7.2} ms  ({d:5.1}%)\n", .{ r.name, ms, 100.0 * ms / tot });
    }
    const w13_saved = @as(f64, @floatFromInt(st.w13_gather_ns + st.w13_fwht_ns + st.w13_a8_ns + st.w13_gemm_ns)) * inv_p;
    std.debug.print("  -> frozen w13 (gather+fwht+a8+gemm) = {d:.2} ms ({d:.1}% of serial step)\n", .{ w13_saved, 100.0 * w13_saved / tot });
}
