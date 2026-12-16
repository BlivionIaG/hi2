const std = @import("std");
const builtin = @import("builtin");
const util = @import("util");
const cfg_mod = @import("config.zig");
const runner = @import("runner.zig");
const cpu_isa = @import("../../cpu/isa.zig");
const cpu_pool = @import("../../cpu/pool.zig");

const xs32 = util.common.xs32;
const compareF32 = util.common.compareF32;
const compareF32VsF64 = util.common.compareF32VsF64;

fn monotonicNs() i128 {
    if (builtin.os.tag == .linux) return util.common.nowNs();
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(std.c.CLOCK.MONOTONIC, &ts);
    return @as(i128, ts.sec) * 1_000_000_000 + ts.nsec;
}

fn fillDetF32(buf: []f32, seed: u32, scale: f64) void {
    var s = seed;
    for (buf) |*v| {
        const r = @as(i32, @intCast(xs32(&s) % 199)) - 99;
        v.* = @floatCast(@as(f64, @floatFromInt(r)) * scale);
    }
}

fn fillSmallF32(buf: []f32, seed: u32, bias: f64, scale: f64) void {
    var s = seed;
    for (buf) |*v| {
        const r = @as(i32, @intCast(xs32(&s) % 101)) - 50;
        v.* = @floatCast(bias + @as(f64, @floatFromInt(r)) * scale);
    }
}

fn report(out: anytype, name: []const u8, st: util.common.ErrorStats, tol: f64) !void {
    if (st.exceedsRel(tol)) {
        try out.print("[FAIL] {s}: rel_l2={e:.3} max_abs={e:.3} (tol {e:.1})\n", .{ name, st.rel_l2, st.max_abs, tol });
        return error.VerificationFailed;
    }
    try out.print("[PASS] {s}: rel_l2={e:.3} max_abs={e:.3}\n", .{ name, st.rel_l2, st.max_abs });
}

fn testLayerNormF32(allocator: std.mem.Allocator, vt: *const cpu_isa.KernelVTable, out: anytype) !void {
    const S: usize = 4;
    const C: usize = 768;
    const eps: f32 = 1e-5;

    const x = try allocator.alloc(f32, S * C);
    defer allocator.free(x);
    const w = try allocator.alloc(f32, C);
    defer allocator.free(w);
    const b = try allocator.alloc(f32, C);
    defer allocator.free(b);
    const got = try allocator.alloc(f32, S * C);
    defer allocator.free(got);
    const ref = try allocator.alloc(f64, S * C);
    defer allocator.free(ref);

    fillDetF32(x, 101, 0.05);
    fillSmallF32(w, 102, 1.0, 0.01);
    fillDetF32(b, 103, 0.01);

    for (0..S) |s| {
        const off = s * C;
        vt.layernorm_f32_row(x[off..].ptr, w.ptr, b.ptr, got[off..].ptr, C, eps);

        var sum: f64 = 0.0;
        for (0..C) |c| sum += x[off + c];
        const mean = sum / @as(f64, @floatFromInt(C));
        var vsum: f64 = 0.0;
        for (0..C) |c| {
            const d = @as(f64, x[off + c]) - mean;
            vsum += d * d;
        }
        const inv_std = 1.0 / @sqrt(vsum / @as(f64, @floatFromInt(C)) + @as(f64, eps));
        for (0..C) |c| {
            ref[off + c] = (@as(f64, x[off + c]) - mean) * inv_std * @as(f64, w[c]) + @as(f64, b[c]);
        }
    }
    try report(out, "vektor1_layernorm_f32", compareF32VsF64(got, ref), 1e-5);
}

fn testQkNorm(allocator: std.mem.Allocator, vt: *const cpu_isa.KernelVTable, out: anytype) !void {
    const H: usize = 12;
    const D: usize = 64;
    const eps: f32 = 1e-6;
    const scale: f32 = 0.25 * @sqrt(@as(f32, @floatFromInt(D)));

    const got = try allocator.alloc(f32, H * D);
    defer allocator.free(got);
    const ref = try allocator.alloc(f64, H * D);
    defer allocator.free(ref);
    fillDetF32(got, 201, 0.04);

    for (0..H) |h| {
        const row = got[h * D ..][0..D];
        var sq: f64 = 0.0;
        for (row) |v| sq += @as(f64, v) * @as(f64, v);
        const inv = @as(f64, scale) / @sqrt(sq / @as(f64, @floatFromInt(D)) + @as(f64, eps));
        for (0..D) |d| ref[h * D + d] = @as(f64, row[d]) * inv;

        runner.applyQkNormHead(vt, row, scale, eps);
    }
    try report(out, "vektor1_qk_norm", compareF32VsF64(got, ref), 1e-5);
}

fn testCanon4(allocator: std.mem.Allocator, pool: *cpu_pool.ThreadPool, out: anytype) !void {
    const S: usize = 6;
    const Ch: usize = 64;

    const u = try allocator.alloc(f32, S * Ch);
    defer allocator.free(u);
    const w = try allocator.alloc(f32, Ch * 4);
    defer allocator.free(w);
    const bias = try allocator.alloc(f32, Ch);
    defer allocator.free(bias);
    const y_prefill = try allocator.alloc(f32, S * Ch);
    defer allocator.free(y_prefill);
    const y_chunked = try allocator.alloc(f32, S * Ch);
    defer allocator.free(y_chunked);
    const tail_a = try allocator.alloc(f32, 3 * Ch);
    defer allocator.free(tail_a);
    const tail_b = try allocator.alloc(f32, 3 * Ch);
    defer allocator.free(tail_b);
    const ref = try allocator.alloc(f64, S * Ch);
    defer allocator.free(ref);

    fillDetF32(u, 301, 0.03);
    fillDetF32(w, 302, 0.02);
    fillDetF32(bias, 303, 0.01);
    @memset(tail_a, 0.0);
    @memset(tail_b, 0.0);

    // Full S=6 prefill
    runner.applyCanon4Bias(pool, u, w, bias, tail_a, y_prefill, S, Ch, 0, Ch, 0, Ch, 0, true);

    // Chunk [0..4] followed by token-by-token [4] and [5]
    runner.applyCanon4Bias(pool, u[0 .. 4 * Ch], w, bias, tail_b, y_chunked[0 .. 4 * Ch], 4, Ch, 0, Ch, 0, Ch, 0, true);
    runner.applyCanon4Bias(pool, u[4 * Ch .. 5 * Ch], w, bias, tail_b, y_chunked[4 * Ch .. 5 * Ch], 1, Ch, 0, Ch, 0, Ch, 0, true);
    runner.applyCanon4Bias(pool, u[5 * Ch .. 6 * Ch], w, bias, tail_b, y_chunked[5 * Ch .. 6 * Ch], 1, Ch, 0, Ch, 0, Ch, 0, true);

    // Independent FP64 reference
    for (0..Ch) |c| {
        var t3: f64 = 0.0;
        var t2: f64 = 0.0;
        var t1: f64 = 0.0;
        const w0: f64 = w[c * 4 + 0];
        const w1: f64 = w[c * 4 + 1];
        const w2: f64 = w[c * 4 + 2];
        const w3: f64 = w[c * 4 + 3];
        const bv: f64 = bias[c];
        for (0..S) |s| {
            const uv: f64 = u[s * Ch + c];
            ref[s * Ch + c] = uv + (w0 * uv + w1 * t1 + w2 * t2 + w3 * t3) + bv;
            t3 = t2;
            t2 = t1;
            t1 = uv;
        }
    }

    try report(out, "vektor1_canon4_prefill_vs_f64", compareF32VsF64(y_prefill, ref), 1e-6);
    try report(out, "vektor1_canon4_chunk_decode_vs_prefill", compareF32(y_chunked, y_prefill), 1e-6);
    try report(out, "vektor1_canon4_tail_state", compareF32(tail_b, tail_a), 1e-6);
}

fn testYarnRope(allocator: std.mem.Allocator, out: anytype) !void {
    const cases = [_]struct { pairs: u32, scale: f64, pos: u32, label: []const u8 }{
        .{ .pairs = 32, .scale = 32.0, .pos = 1500, .label = "vektor1_yarn_rope_full" },
        .{ .pairs = 16, .scale = 8.0, .pos = 17, .label = "vektor1_yarn_rope_partial" },
    };
    for (cases) |tc| {
        var cfg = cfg_mod.Vektor1Config.vektor1Defaults();
        cfg.rope_pairs = tc.pairs;
        cfg.rope_scale = tc.scale;
        const max_seq: u32 = tc.pos + 1;
        var rt = try runner.computeYarnRopeTables(allocator, &cfg, max_seq);
        defer rt.deinit();

        const D: usize = cfg.head_dim;
        const hf: usize = D / 2;
        var vec: [64]f32 = undefined;
        fillDetF32(&vec, 401 + tc.pos, 0.05);

        var ref: [64]f64 = undefined;
        const temp: f64 = if (tc.scale > 1.0) 0.1 * @log(tc.scale) + 1.0 else 1.0;
        const orig_ctx: f64 = @floatFromInt(cfg.rope_orig_context);
        const hf_f: f64 = @floatFromInt(hf);
        const pf: f64 = @floatFromInt(tc.pos);
        for (0..hf) |i| {
            var freq: f64 = 0.0;
            if (i < tc.pairs) {
                freq = std.math.pow(f64, cfg.rope_theta, -@as(f64, @floatFromInt(i)) / hf_f);
                if (tc.scale > 1.0) {
                    const r = orig_ctx * freq / (2.0 * std.math.pi);
                    const g: f64 = if (r <= 1.0) 0.0 else if (r >= 32.0) 1.0 else (r - 1.0) / 31.0;
                    freq = (1.0 - g) * (freq / tc.scale) + g * freq;
                }
            }
            const ang = pf * freq;
            const cs = temp * @cos(ang);
            const sn = temp * @sin(ang);
            const a: f64 = vec[i];
            const b: f64 = vec[i + hf];
            ref[i] = a * cs + b * sn;
            ref[i + hf] = b * cs - a * sn;
        }

        const row_off = @as(usize, tc.pos) * hf;
        runner.applyYarnRopeHead(&vec, rt.cos[row_off..][0..hf], rt.sin[row_off..][0..hf]);
        try report(out, tc.label, compareF32VsF64(&vec, &ref), 1e-5);
    }
}

fn testSwaVsGlobalAttnGate(allocator: std.mem.Allocator, vt: *const cpu_isa.KernelVTable, out: anytype) !void {
    const H: usize = 4;
    const KVH: usize = 2;
    const D: usize = 64;
    const S: usize = 7;
    const swa_win: u32 = 4;
    const gate_dims: usize = 12;
    const width: usize = H * D;
    const inv_sqrt_d: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));

    const q = try allocator.alloc(f32, H * D);
    defer allocator.free(q);
    const ln1_a = try allocator.alloc(f32, width);
    defer allocator.free(ln1_a);
    const gate_w = try allocator.alloc(f32, H * gate_dims);
    defer allocator.free(gate_w);
    const k_f16 = try allocator.alloc(u16, KVH * S * D);
    defer allocator.free(k_f16);
    const v_f16 = try allocator.alloc(u16, KVH * S * D);
    defer allocator.free(v_f16);
    const kpos = try allocator.alloc(i32, S);
    defer allocator.free(kpos);

    fillDetF32(q, 501, 0.05);
    fillDetF32(ln1_a, 502, 0.04);
    fillDetF32(gate_w, 503, 0.06);
    util.common.fillDetF16(k_f16, 504, 0.03);
    util.common.fillDetF16(v_f16, 505, 0.03);

    // Simulate a ring buffer after S=7 writes: slots [0..3] hold positions [4, 5, 6, 3] for cap_slots=4,
    // and linear slots [0..6] hold positions [0..6] for global layer.
    const got_swa = try allocator.alloc(f32, H * D);
    defer allocator.free(got_swa);
    const got_swa_perturbed = try allocator.alloc(f32, H * D);
    defer allocator.free(got_swa_perturbed);
    const got_glob = try allocator.alloc(f32, H * D);
    defer allocator.free(got_glob);
    const ref = try allocator.alloc(f64, H * D);
    defer allocator.free(ref);

    for (0..S) |pos_i| kpos[pos_i] = @intCast(pos_i);
    const qi: u32 = @intCast(S - 1); // position 6

    const modes = [_]struct { window: u32, label: []const u8, got: []f32 }{
        .{ .window = swa_win, .label = "vektor1_swa_attn_gate", .got = got_swa },
        .{ .window = 0, .label = "vektor1_global_attn_gate", .got = got_glob },
    };

    for (modes) |m| {
        for (0..H) |hi| {
            const khi = (hi * KVH) / H;
            const q_head = q[hi * D ..][0..D];
            const k_head = k_f16[khi * S * D ..][0 .. S * D];
            const v_head = v_f16[khi * S * D ..][0 .. S * D];
            const out_head = m.got[hi * D ..][0..D];
            const gw_head = gate_w[hi * gate_dims ..][0..gate_dims];

            runner.runAttentionHead(vt, q_head, k_head, v_head, kpos, ln1_a[0..gate_dims], gw_head, out_head, qi, S, m.window, D, inv_sqrt_d);

            // Independent FP64 reference
            var scores: [S]f64 = undefined;
            var max_s: f64 = -std.math.inf(f64);
            const min_k: i32 = if (m.window == 0) -1 else @as(i32, @intCast(qi)) - @as(i32, @intCast(m.window));
            for (0..S) |slot| {
                const kj = kpos[slot];
                if (kj >= 0 and kj <= @as(i32, @intCast(qi)) and (m.window == 0 or kj > min_k)) {
                    var dot: f64 = 0.0;
                    for (0..D) |d| dot += @as(f64, q_head[d]) * util.common.f16BitsToF64(k_head[slot * D + d]);
                    const sc = dot * @as(f64, inv_sqrt_d);
                    scores[slot] = sc;
                    if (sc > max_s) max_s = sc;
                } else {
                    scores[slot] = -std.math.inf(f64);
                }
            }
            var sum_p: f64 = 0.0;
            var probs: [S]f64 = @splat(0.0);
            for (0..S) |slot| {
                if (scores[slot] != -std.math.inf(f64)) {
                    probs[slot] = @exp(scores[slot] - max_s);
                    sum_p += probs[slot];
                }
            }
            var gd: f64 = 0.0;
            for (0..gate_dims) |d| gd += @as(f64, ln1_a[d]) * @as(f64, gw_head[d]);
            const gate = 2.0 / (1.0 + @exp(-gd));
            for (0..D) |d| {
                var acc: f64 = 0.0;
                for (0..S) |slot| acc += probs[slot] * util.common.f16BitsToF64(v_head[slot * D + d]);
                ref[hi * D + d] = (acc / sum_p) * gate;
            }
        }
        try report(out, m.label, compareF32VsF64(m.got, ref), 1e-4);
    }

    // Perturb out-of-window slot 0 (pos=0 <= 6-4=2) and verify SWA ignores it completely while global changes
    for (0..KVH) |khi| {
        for (0..D) |d| {
            v_f16[khi * S * D + d] = @bitCast(@as(f16, 12.0));
        }
    }
    for (0..H) |hi| {
        const khi = (hi * KVH) / H;
        runner.runAttentionHead(
            vt,
            q[hi * D ..][0..D],
            k_f16[khi * S * D ..][0 .. S * D],
            v_f16[khi * S * D ..][0 .. S * D],
            kpos,
            ln1_a[0..gate_dims],
            gate_w[hi * gate_dims ..][0..gate_dims],
            got_swa_perturbed[hi * D ..][0..D],
            qi,
            S,
            swa_win,
            D,
            inv_sqrt_d,
        );
    }
    const mask_diff = compareF32(got_swa_perturbed, got_swa);
    try report(out, "vektor1_swa_window_mask_isolation", mask_diff, 1e-7);

    const glob_vs_swa = compareF32(got_glob, got_swa);
    if (glob_vs_swa.rel_l2 < 1e-3) {
        try out.print("[FAIL] vektor1_swa_differs_from_global: rel_l2={e:.3} too small\n", .{glob_vs_swa.rel_l2});
        return error.VerificationFailed;
    }
    try out.print("[PASS] vektor1_swa_differs_from_global: rel_l2={e:.3}\n", .{glob_vs_swa.rel_l2});
}

fn testSwiglu(allocator: std.mem.Allocator, vt: *const cpu_isa.KernelVTable, out: anytype) !void {
    const S: usize = 4;
    const hid: usize = 2048;
    const n = S * hid;
    const a = try allocator.alloc(f32, n);
    defer allocator.free(a);
    const b = try allocator.alloc(f32, n);
    defer allocator.free(b);
    const got = try allocator.alloc(f32, n);
    defer allocator.free(got);
    const ref = try allocator.alloc(f64, n);
    defer allocator.free(ref);

    fillDetF32(a, 601, 0.05);
    fillDetF32(b, 602, 0.04);
    vt.swiglu_f32(a.ptr, b.ptr, got.ptr, n);
    for (0..n) |i| {
        const g: f64 = a[i];
        ref[i] = (g / (1.0 + @exp(-g))) * @as(f64, b[i]);
    }
    try report(out, "vektor1_swiglu_f32", compareF32VsF64(got, ref), 1e-5);
}

fn testSoftcapLogits(allocator: std.mem.Allocator, out: anytype) !void {
    const n: usize = 4096;
    const softcap: f32 = 15.0;
    const got = try allocator.alloc(f32, n);
    defer allocator.free(got);
    const ref = try allocator.alloc(f64, n);
    defer allocator.free(ref);

    fillDetF32(got, 701, 0.8); // reaches +/- ~80 to exercise tanh saturation
    for (0..n) |i| {
        ref[i] = @as(f64, softcap) * std.math.tanh(@as(f64, got[i]) / @as(f64, softcap));
    }
    runner.applySoftcap(got, softcap);
    try report(out, "vektor1_softcap_logits", compareF32VsF64(got, ref), 1e-5);
}

fn fillSyntheticWeights(w: *runner.Weights, seed_base: u32) void {
    var s = seed_base;
    util.common.fillDetF16(w.wte, seed_base + 1, 0.02);
    fillSmallF32(w.ln_f_w, seed_base + 2, 1.0, 0.005);
    fillDetF32(w.ln_f_b, seed_base + 3, 0.005);

    const L = w.cfg.layers;
    for (0..L) |li| {
        const rs_a: f64 = 0.85 + 0.02 * @as(f64, @floatFromInt(li % 3));
        const rs_b: f64 = 0.15 - 0.01 * @as(f64, @floatFromInt(li % 3));
        w.res_scalars[li] = @floatCast(rs_a);
        w.res_scalars[L + li] = @floatCast(rs_b);
    }
    for (2 * L..w.res_scalars.len) |gi| {
        w.res_scalars[gi] = @floatCast(0.25 + 0.05 * @as(f64, @floatFromInt(gi - 2 * L)));
    }

    for (w.layers, 0..) |*lw, li| {
        const lseed: u32 = seed_base + 100 + @as(u32, @intCast(li)) * 31;
        util.common.fillDetF16(lw.qkv_w, lseed + 1, 0.005);
        util.common.fillDetF16(lw.attn_out_w, lseed + 2, 0.005);
        util.common.fillDetF16(lw.fc_w, lseed + 3, 0.005);
        util.common.fillDetF16(lw.proj_w, lseed + 4, 0.004);
        fillSmallF32(lw.ln1_w, lseed + 5, 1.0, 0.005);
        fillDetF32(lw.ln1_b, lseed + 6, 0.004);
        fillSmallF32(lw.ln2_w, lseed + 7, 1.0, 0.005);
        fillDetF32(lw.ln2_b, lseed + 8, 0.004);
        fillDetF32(lw.qkv_b, lseed + 9, 0.004);
        fillDetF32(lw.attn_out_b, lseed + 10, 0.004);
        fillDetF32(lw.fc_b, lseed + 11, 0.004);
        if (lw.attn_gate_w.len > 0) fillDetF32(lw.attn_gate_w, lseed + 12, 0.02);
        if (lw.canon_q.len > 0) fillDetF32(lw.canon_q, lseed + 13, 0.01);
        if (lw.canon_k.len > 0) fillDetF32(lw.canon_k, lseed + 14, 0.01);
        if (lw.canon_v.len > 0) fillDetF32(lw.canon_v, lseed + 15, 0.01);
        if (lw.canon_o.len > 0) fillDetF32(lw.canon_o, lseed + 16, 0.01);
        if (lw.canon_m.len > 0) fillDetF32(lw.canon_m, lseed + 17, 0.01);
        _ = xs32(&s);
    }
}

fn testFullModelParity(
    allocator: std.mem.Allocator,
    active_isa: cpu_isa.CpuIsa,
    num_threads: usize,
    out: anytype,
) !void {
    const cfg = cfg_mod.Vektor1Config{
        .layers = 4,
        .heads = 4,
        .kv_heads = 2,
        .width = 256,
        .head_dim = 64,
        .vocab = 512,
        .context = 64,
        .mlp_fc = 512,
        .mlp_hidden = 256,
        .softcap = 15.0,
        .attn_scale = 0.125,
        .ln_eps = 1e-5,
        .qk_norm_eps = 1e-6,
        .rope_theta = 10000.0,
        .rope_scale = 32.0,
        .rope_pairs = 32,
        .rope_orig_context = 1024,
        .swa = 4,
        .swa_global_every = 4,
        .has_x0_mix = true,
        .has_unet = true,
        .has_skipv1 = true,
        .has_swiglu = true,
        .has_attn_gate = true,
        .canon = .{ true, true, true, true, true },
    };

    var w = try runner.Weights.initZeroed(allocator, cfg);
    defer w.deinit();
    fillSyntheticWeights(&w, 9000);

    const prompt = [_]u32{ 1, 17, 42, 7, 99, 200 }; // N=6 > swa=4
    const decode_steps: usize = 4;

    // 1. Prefill(0..N) + Decode(N..N+K) on active ISA
    var eng_pf = try runner.Vektor1Engine.init(allocator, cfg, &w, 64, active_isa, num_threads);
    defer eng_pf.deinit();
    const pf_logits = try eng_pf.forwardPrefill(&prompt, true);

    const pf_final = try allocator.alloc(f32, cfg.vocab);
    defer allocator.free(pf_final);
    const pf_prompt_tok = runner.Vektor1Engine.argmaxLogits(pf_logits);
    var cur_tok = pf_prompt_tok;
    var pf_toks: [decode_steps]u32 = undefined;
    for (0..decode_steps) |step| {
        const lg = try eng_pf.forwardDecode(cur_tok);
        cur_tok = runner.Vektor1Engine.argmaxLogits(lg);
        pf_toks[step] = cur_tok;
        if (step + 1 == decode_steps) @memcpy(pf_final, lg);
    }

    // 2. Token-by-token Decode(0..N+K) on active ISA
    var eng_dec = try runner.Vektor1Engine.init(allocator, cfg, &w, 64, active_isa, num_threads);
    defer eng_dec.deinit();
    var dec_tok: u32 = 0;
    for (prompt) |pt| {
        const lg = try eng_dec.forwardDecode(pt);
        dec_tok = runner.Vektor1Engine.argmaxLogits(lg);
    }
    if (dec_tok != pf_prompt_tok) {
        try out.print("[FAIL] vektor1_4L_prefill_vs_tok_decode prompt argmax mismatch ({d} vs {d})\n", .{
            pf_prompt_tok, dec_tok,
        });
        return error.VerificationFailed;
    }
    const dec_final = try allocator.alloc(f32, cfg.vocab);
    defer allocator.free(dec_final);
    for (0..decode_steps) |step| {
        const lg = try eng_dec.forwardDecode(dec_tok);
        dec_tok = runner.Vektor1Engine.argmaxLogits(lg);
        if (dec_tok != pf_toks[step]) {
            try out.print("[FAIL] vektor1_4L_prefill_vs_tok_decode step {d} argmax mismatch ({d} vs {d})\n", .{
                step, pf_toks[step], dec_tok,
            });
            return error.VerificationFailed;
        }
        if (step + 1 == decode_steps) @memcpy(dec_final, lg);
    }
    try report(out, "vektor1_4L_prefill_plus_decode_vs_token_decode", compareF32(pf_final, dec_final), 1e-4);

    // 3. Active ISA vs Scalar ISA parity
    var eng_sc = try runner.Vektor1Engine.init(allocator, cfg, &w, 64, .scalar, 1);
    defer eng_sc.deinit();
    const sc_pf = try eng_sc.forwardPrefill(&prompt, true);
    var sc_tok = runner.Vektor1Engine.argmaxLogits(sc_pf);
    const sc_final = try allocator.alloc(f32, cfg.vocab);
    defer allocator.free(sc_final);
    for (0..decode_steps) |step| {
        const lg = try eng_sc.forwardDecode(sc_tok);
        sc_tok = runner.Vektor1Engine.argmaxLogits(lg);
        if (sc_tok != pf_toks[step]) {
            try out.print("[FAIL] vektor1_4L_{s}_vs_scalar step {d} argmax mismatch ({d} vs {d})\n", .{
                @tagName(active_isa), step, pf_toks[step], sc_tok,
            });
            return error.VerificationFailed;
        }
        if (step + 1 == decode_steps) @memcpy(sc_final, lg);
    }
    var label_buf: [64]u8 = undefined;
    const isa_label = try std.fmt.bufPrint(&label_buf, "vektor1_4L_{s}_vs_scalar", .{@tagName(active_isa)});
    try report(out, isa_label, compareF32(pf_final, sc_final), 1e-4);
}

fn fillFastBenchWeights(w: *runner.Weights) void {
    // Fast deterministic repeating pattern so 12-layer 132M synthetic bench setup takes < 150 ms
    const f16_pat = [_]u16{
        @bitCast(@as(f16, 0.01)),
        @bitCast(@as(f16, -0.01)),
        @bitCast(@as(f16, 0.005)),
        @bitCast(@as(f16, -0.005)),
    };
    for (w.wte, 0..) |*v, i| v.* = f16_pat[i & 3];
    for (w.layers, 0..) |*lw, li| {
        const bias: f32 = 0.001 * @as(f32, @floatFromInt(li + 1));
        for (lw.qkv_w, 0..) |*v, i| v.* = f16_pat[(i + li) & 3];
        for (lw.attn_out_w, 0..) |*v, i| v.* = f16_pat[(i + li + 1) & 3];
        for (lw.fc_w, 0..) |*v, i| v.* = f16_pat[(i + li + 2) & 3];
        for (lw.proj_w, 0..) |*v, i| v.* = f16_pat[(i + li + 3) & 3];
        @memset(lw.qkv_b, bias);
        @memset(lw.attn_out_b, bias);
        @memset(lw.fc_b, bias);
        if (lw.attn_gate_w.len > 0) @memset(lw.attn_gate_w, 0.01);
        if (lw.canon_q.len > 0) @memset(lw.canon_q, 0.01);
        if (lw.canon_k.len > 0) @memset(lw.canon_k, 0.01);
        if (lw.canon_v.len > 0) @memset(lw.canon_v, 0.01);
        if (lw.canon_o.len > 0) @memset(lw.canon_o, 0.01);
        if (lw.canon_m.len > 0) @memset(lw.canon_m, 0.01);
    }
}

fn benchVektor1Decode(
    allocator: std.mem.Allocator,
    active_isa: cpu_isa.CpuIsa,
    num_threads: usize,
    out: anytype,
) !void {
    const cfg = cfg_mod.Vektor1Config.vektor1Defaults();
    var w = try runner.Weights.initZeroed(allocator, cfg);
    defer w.deinit();
    fillFastBenchWeights(&w);

    var eng = try runner.Vektor1Engine.init(allocator, cfg, &w, 128, active_isa, num_threads);
    defer eng.deinit();

    const prompt = [_]u32{ 1, 42, 100, 200, 300, 400, 500, 600 };
    _ = try eng.forwardPrefill(&prompt, true);

    var tok: u32 = 42;
    for (0..2) |_| {
        const lg = try eng.forwardDecode(tok);
        tok = runner.Vektor1Engine.argmaxLogits(lg);
    }

    const n_steps: usize = 16;
    const t0 = monotonicNs();
    for (0..n_steps) |_| {
        const lg = try eng.forwardDecode(tok);
        tok = runner.Vektor1Engine.argmaxLogits(lg);
    }
    const elapsed_ns = monotonicNs() - t0;
    const elapsed_ms = @as(f64, @floatFromInt(elapsed_ns)) / 1.0e6;
    const ms_per_tok = elapsed_ms / @as(f64, @floatFromInt(n_steps));
    const tps = if (elapsed_ms > 0.0) @as(f64, @floatFromInt(n_steps)) * 1000.0 / elapsed_ms else 0.0;
    try out.print("[BENCH] vektor1_132M_decode isa={s} threads={d}: {d} tok in {d:.1} ms ({d:.2} ms/tok, {d:.2} tok/s)\n", .{
        @tagName(active_isa), num_threads, n_steps, elapsed_ms, ms_per_tok, tps,
    });
}

pub fn runSelfTests(
    allocator: std.mem.Allocator,
    requested_isa: ?cpu_isa.CpuIsa,
    num_threads: usize,
    out: anytype,
) !void {
    const resolved = try cpu_isa.resolveIsa(requested_isa);
    const vt = cpu_isa.vtableFor(resolved);
    const pool = try cpu_pool.ThreadPool.init(allocator, num_threads);
    defer pool.deinit();

    try out.print("[vektor1-test] isa={s} threads={d}\n", .{ @tagName(resolved), num_threads });

    // 1. Per-op FP64 parity tests
    try testLayerNormF32(allocator, vt, out);
    try testQkNorm(allocator, vt, out);
    try testCanon4(allocator, pool, out);
    try testYarnRope(allocator, out);
    try testSwaVsGlobalAttnGate(allocator, vt, out);
    try testSwiglu(allocator, vt, out);
    try testSoftcapLogits(allocator, out);

    // 2. Full multi-layer synthetic Vektor-1 parity
    try testFullModelParity(allocator, resolved, num_threads, out);

    // 3. Synthetic Vektor-1-132M 12-layer decode throughput micro-benchmark
    try benchVektor1Decode(allocator, resolved, num_threads, out);

    try out.flush();
}
