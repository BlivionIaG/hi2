const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const ArenaMod = @import("../../mem/arena.zig");
const PagerMod = @import("kv_conv_pager.zig");
const cfg = @import("config.zig").Inkling2Config;
const test_utils = @import("test_utils.zig");
const decode = @import("decode.zig");
const prefill = @import("prefill.zig");
const dspark = @import("dspark.zig");

const SEED_BASE = dspark.SEED_BASE;
const VOCAB_SIZE = dspark.VOCAB_SIZE;
const NUM_TAPS = dspark.NUM_TAPS;
const BLOCK = dspark.BLOCK;
const LAYERS = dspark.LAYERS;
const DsparkKernels = dspark.DsparkKernels;
const DsparkModelConfig = dspark.DsparkModelConfig;
const DsparkModel = dspark.DsparkModel;
const fillDetF16 = dspark.fillDetF16;
const verifyGreedy = dspark.verifyGreedy;
const loadNpyInt32File = dspark.loadNpyInt32File;
const argmaxF32 = util.common.argmaxF32;

const bf16ToF64 = util.common.bf16BitsToF64;

fn evalMixRmsCpuF64(
    taps_bf16: []const u16,
    fuse_weight: []const f32,
    alpha_row: usize,
    norm_w: []const u16,
    H: usize,
    eps: f64,
    out_f64: []f64,
) void {
    var a: [4]f64 = undefined;
    var mx: f64 = -std.math.inf(f64);
    for (0..4) |t| {
        a[t] = fuse_weight[alpha_row * 4 + t];
        if (a[t] > mx) mx = a[t];
    }
    var sum: f64 = 0.0;
    for (0..4) |t| {
        a[t] = @exp(a[t] - mx);
        sum += a[t];
    }
    for (0..4) |t| a[t] /= sum;

    var ss: f64 = 0.0;
    for (0..H) |j| {
        var m: f64 = 0.0;
        for (0..4) |t| m += a[t] * bf16ToF64(taps_bf16[t * H + j]);
        out_f64[j] = m;
        ss += m * m;
    }
    const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + eps);
    for (0..H) |j| out_f64[j] *= inv * test_utils.f16BitsToF64(norm_w[j]);
}

fn evalQkvPrepCpuF64(
    qkv: []const f64,
    pos: u32,
    q_norm_w: []const u16,
    k_norm_w: []const u16,
    inv_freq: []const f64,
    qh: usize,
    kvh: usize,
    D: usize,
    eps: f64,
    q_out: ?[]f64,
    k_out: []f64,
    v_out: []f64,
) void {
    const two_pi: f64 = 2.0 * std.math.pi;
    for (0..kvh) |h| {
        const src = qkv[(qh + kvh + h) * D ..][0..D];
        @memcpy(v_out[h * D ..][0..D], src);
    }
    var h_i: usize = 0;
    while (h_i < qh + kvh) : (h_i += 1) {
        const is_q = h_i < qh;
        const src = qkv[h_i * D ..][0..D];
        const wt = if (is_q) q_norm_w else k_norm_w;
        var ss: f64 = 0.0;
        for (src) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(D)) + eps);
        const dst = if (is_q) q_out.?[h_i * D ..][0..D] else k_out[(h_i - qh) * D ..][0..D];
        for (0..(D / 2)) |d| {
            const ang = @as(f64, @floatFromInt(pos)) * inv_freq[d];
            const red = ang - @round(ang / two_pi) * two_pi;
            const cs = @cos(red);
            const sn = @sin(red);
            const y0 = src[d] * inv * test_utils.f16BitsToF64(wt[d]);
            const y1 = src[d + D / 2] * inv * test_utils.f16BitsToF64(wt[d + D / 2]);
            dst[d] = y0 * cs - y1 * sn;
            dst[d + D / 2] = y1 * cs + y0 * sn;
        }
    }
}

fn evalDsparkCpuF64(
    m: *const DsparkModel,
    ctx_taps_bf16: []const u16,
    ctx_pos: []const u32,
    anchor_tok: u32,
    anchor_pos: u32,
    last_tap_bf16: []const u16,
    n_steps: usize,
    vocab_ids: ?[]const u32,
    out_backbone_f32: []f32,
    out_logits_f32: []f32,
    out_toks: []u32,
) !void {
    const a = m.allocator;
    const H = m.cfg_m.hidden_size;
    const inter = m.cfg_m.intermediate_size;
    const nh = m.cfg_m.num_heads;
    const nkv = m.cfg_m.num_kv_heads;
    const D = m.cfg_m.head_dim;
    const R = m.cfg_m.markov_rank;
    const eps: f64 = m.cfg_m.rms_eps;
    const n_ctx = ctx_pos.len;
    const total_seq = n_ctx + BLOCK;
    std.debug.assert(anchor_pos == n_ctx);

    var kv_k: [LAYERS][]f64 = undefined;
    var kv_v: [LAYERS][]f64 = undefined;
    for (0..LAYERS) |li| {
        kv_k[li] = try a.alloc(f64, total_seq * nkv * D);
        kv_v[li] = try a.alloc(f64, total_seq * nkv * D);
    }
    defer for (0..LAYERS) |li| {
        a.free(kv_k[li]);
        a.free(kv_v[li]);
    };

    const tmp_mix = try a.alloc(f64, H);
    defer a.free(tmp_mix);
    const tmp_kv = try a.alloc(f64, 2 * nkv * D);
    defer a.free(tmp_kv);

    for (0..n_ctx) |ci| {
        const row_taps = ctx_taps_bf16[ci * NUM_TAPS * H ..][0 .. NUM_TAPS * H];
        for (0..LAYERS) |li| {
            evalMixRmsCpuF64(row_taps, m.fuse_weight, li, m.dflare_backbone_w[li * H ..][0..H], H, eps, tmp_mix);
            for (0..(2 * nkv * D)) |r| {
                var acc: f64 = 0.0;
                const wrow = m.layers[li].kvctx_w[r * H ..][0..H];
                for (0..H) |c| acc += tmp_mix[c] * test_utils.f16BitsToF64(wrow[c]);
                tmp_kv[r] = acc;
            }
            evalQkvPrepCpuF64(
                tmp_kv,
                ctx_pos[ci],
                m.layers[li].q_norm_w,
                m.layers[li].kctx_norm_w,
                m.inv_freq,
                0,
                nkv,
                D,
                eps,
                null,
                kv_k[li][ci * nkv * D ..][0 .. nkv * D],
                kv_v[li][ci * nkv * D ..][0 .. nkv * D],
            );
        }
    }

    const resid = try a.alloc(f64, BLOCK * H);
    defer a.free(resid);
    const xn = try a.alloc(f64, BLOCK * H);
    defer a.free(xn);
    const qkv = try a.alloc(f64, (nh + 2 * nkv) * D);
    defer a.free(qkv);
    const q_buf = try a.alloc(f64, BLOCK * nh * D);
    defer a.free(q_buf);
    const attn_out = try a.alloc(f64, BLOCK * nh * D);
    defer a.free(attn_out);
    const gu = try a.alloc(f64, 2 * inter);
    defer a.free(gu);
    const act = try a.alloc(f64, inter);
    defer a.free(act);

    for (0..BLOCK) |bi| {
        const rdst = resid[bi * H ..][0..H];
        if (bi == 0) {
            const erow = m.embed_table_host[@as(usize, anchor_tok) * H ..][0..H];
            var ss: f64 = 0.0;
            for (erow, 0..) |ev, j| {
                const fv = test_utils.f16BitsToF64(ev);
                rdst[j] = fv;
                ss += fv * fv;
            }
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + eps);
            for (0..H) |j| rdst[j] *= inv * @as(f64, m.embed_norm_w_host[j]);
        } else {
            for (0..H) |j| rdst[j] = test_utils.f16BitsToF64(m.mask_embed[j]);
        }
        var ss: f64 = 0.0;
        for (rdst) |v| ss += v * v;
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + eps);
        for (0..H) |j| xn[bi * H + j] = rdst[j] * inv * test_utils.f16BitsToF64(m.layers[0].input_ln_w[j]);
    }

    for (0..LAYERS) |li| {
        const L = &m.layers[li];
        const win: usize = if (li < 2) m.cfg_m.sliding_window else 0;
        for (0..BLOCK) |bi| {
            const xrow = xn[bi * H ..][0..H];
            for (0..((nh + 2 * nkv) * D)) |r| {
                var acc: f64 = 0.0;
                const wrow = L.qkv_w[r * H ..][0..H];
                for (0..H) |c| acc += xrow[c] * test_utils.f16BitsToF64(wrow[c]);
                qkv[r] = acc;
            }
            const k_pos = n_ctx + bi;
            evalQkvPrepCpuF64(
                qkv,
                @intCast(k_pos),
                L.q_norm_w,
                L.k_norm_w,
                m.inv_freq,
                nh,
                nkv,
                D,
                eps,
                q_buf[bi * nh * D ..][0 .. nh * D],
                kv_k[li][k_pos * nkv * D ..][0 .. nkv * D],
                kv_v[li][k_pos * nkv * D ..][0 .. nkv * D],
            );
        }
        const start_tok: usize = if (win > 0 and n_ctx > win) (n_ctx - win) else 0;
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));
        const groups = nh / nkv;
        for (0..BLOCK) |bi| {
            for (0..nh) |qh| {
                const kvh = qh / groups;
                const qvec = q_buf[(bi * nh + qh) * D ..][0..D];
                var mx: f64 = -std.math.inf(f64);
                var lsum: f64 = 0.0;
                const od = attn_out[(bi * nh + qh) * D ..][0..D];
                @memset(od, 0.0);
                for (start_tok..total_seq) |t| {
                    const kvec = kv_k[li][(t * nkv + kvh) * D ..][0..D];
                    const vvec = kv_v[li][(t * nkv + kvh) * D ..][0..D];
                    var s: f64 = 0.0;
                    for (0..D) |d| s += qvec[d] * kvec[d];
                    s *= scale;
                    const nm = @max(mx, s);
                    const al = if (lsum > 0.0) @exp(mx - nm) else 0.0;
                    const pv = @exp(s - nm);
                    lsum = lsum * al + pv;
                    for (0..D) |d| od[d] = od[d] * al + pv * vvec[d];
                    mx = nm;
                }
                for (0..D) |d| od[d] /= lsum;
            }
        }
        for (0..BLOCK) |bi| {
            const arow = attn_out[bi * nh * D ..][0 .. nh * D];
            const rrow = resid[bi * H ..][0..H];
            var ss: f64 = 0.0;
            for (0..H) |r| {
                var acc: f64 = 0.0;
                const wrow = L.o_w[r * nh * D ..][0 .. nh * D];
                for (0..(nh * D)) |c| acc += arow[c] * test_utils.f16BitsToF64(wrow[c]);
                rrow[r] += acc;
                ss += rrow[r] * rrow[r];
            }
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(H)) + eps);
            for (0..H) |r| xn[bi * H + r] = rrow[r] * inv * test_utils.f16BitsToF64(L.post_ln_w[r]);

            const xrow = xn[bi * H ..][0..H];
            for (0..(2 * inter)) |r| {
                var acc: f64 = 0.0;
                const wrow = L.gate_up_w[r * H ..][0..H];
                for (0..H) |c| acc += xrow[c] * test_utils.f16BitsToF64(wrow[c]);
                gu[r] = acc;
            }
            for (0..inter) |j| {
                const g = gu[2 * j];
                const u = gu[2 * j + 1];
                act[j] = (g / (1.0 + @exp(-g))) * u;
            }
            const nw = if (li + 1 == LAYERS) m.norm_w else m.layers[li + 1].input_ln_w;
            var ss2: f64 = 0.0;
            for (0..H) |r| {
                var acc: f64 = 0.0;
                const wrow = L.down_w[r * inter ..][0..inter];
                for (0..inter) |c| acc += act[c] * test_utils.f16BitsToF64(wrow[c]);
                rrow[r] += acc;
                ss2 += rrow[r] * rrow[r];
            }
            const inv2 = 1.0 / @sqrt(ss2 / @as(f64, @floatFromInt(H)) + eps);
            for (0..H) |r| xn[bi * H + r] = rrow[r] * inv2 * test_utils.f16BitsToF64(nw[r]);
        }
    }

    for (0..(BLOCK * H)) |i| out_backbone_f32[i] = @floatCast(xn[i]);

    // Markov head
    const act_v: usize = if (vocab_ids) |vi| vi.len else m.cfg_m.vocab_rows;
    evalMixRmsCpuF64(last_tap_bf16, m.fuse_weight, LAYERS, m.dflare_markov_w, H, eps, tmp_mix);
    const cf = try a.alloc(f64, 3 * R);
    defer a.free(cf);
    for (0..(3 * R)) |r| {
        var acc: f64 = 0.0;
        const wrow = m.rnn_wf[r * H ..][0..H];
        for (0..H) |c| acc += tmp_mix[c] * test_utils.f16BitsToF64(wrow[c]);
        cf[r] = acc;
    }

    const st = try a.alloc(f64, R);
    defer a.free(st);
    @memset(st, 0.0);
    const xs = try a.alloc(f64, 2 * R);
    defer a.free(xs);
    const lat = try a.alloc(f64, R);
    defer a.free(lat);
    const base = try a.alloc(f64, act_v);
    defer a.free(base);
    const ch = try a.alloc(f64, 3 * R);
    defer a.free(ch);

    var prev_tok = anchor_tok;
    for (0..n_steps) |si| {
        const hrow = xn[(1 + si) * H ..][0..H];
        for (0..act_v) |vi| {
            const gid: usize = if (vocab_ids) |ids| ids[vi] else vi;
            var acc: f64 = 0.0;
            const lrow = m.lm_head_w_host[gid * H ..][0..H];
            for (0..H) |c| acc += hrow[c] * test_utils.f16BitsToF64(lrow[c]);
            base[vi] = acc;
        }
        for (0..(3 * R)) |r| {
            var acc: f64 = 0.0;
            const wrow = m.rnn_wh[r * H ..][0..H];
            for (0..H) |c| acc += hrow[c] * test_utils.f16BitsToF64(wrow[c]);
            ch[r] = acc;
        }
        for (0..R) |k_i| {
            xs[k_i] = if (si == 0) 0.0 else st[k_i];
            xs[R + k_i] = test_utils.f16BitsToF64(m.w1[@as(usize, prev_tok) * R + k_i]);
        }
        for (0..R) |k_i| {
            var ag: f64 = 0.0;
            var ac: f64 = 0.0;
            var ao: f64 = 0.0;
            for (0..(2 * R)) |c| {
                const wr = m.rnn_wt[c * 3 * R ..];
                ag += test_utils.f16BitsToF64(wr[k_i]) * xs[c];
                ac += test_utils.f16BitsToF64(wr[R + k_i]) * xs[c];
                ao += test_utils.f16BitsToF64(wr[2 * R + k_i]) * xs[c];
            }
            ag += m.rnn_bias[k_i] + ch[k_i] + cf[k_i];
            ac += m.rnn_bias[R + k_i] + ch[R + k_i] + cf[R + k_i];
            ao += m.rnn_bias[2 * R + k_i] + ch[2 * R + k_i] + cf[2 * R + k_i];
            const gate = 1.0 / (1.0 + @exp(-ag));
            st[k_i] = gate * xs[k_i] + (1.0 - gate) * std.math.tanh(ac);
            lat[k_i] = std.math.tanh(ao);
        }
        var best_v: f64 = -std.math.inf(f64);
        var best_idx: usize = 0;
        for (0..act_v) |vi| {
            const gid: usize = if (vocab_ids) |ids| ids[vi] else vi;
            const fw_row = m.fold_w[gid * R ..][0..R];
            var dot_v: f64 = 0.0;
            for (0..R) |k_i| dot_v += test_utils.f16BitsToF64(fw_row[k_i]) * lat[k_i];
            var x = base[vi] + m.fold_b[gid] + dot_v;
            if (m.cfg_m.softcap > 0.0) {
                const cap: f64 = m.cfg_m.softcap;
                x = std.math.tanh(x / cap) * cap;
            }
            out_logits_f32[si * act_v + vi] = @floatCast(x);
            if (x > best_v) {
                best_v = x;
                best_idx = vi;
            }
        }
        prev_tok = if (vocab_ids) |ids| ids[best_idx] else @intCast(best_idx);
        out_toks[si] = prev_tok;
    }
}

// ---------------------------------------------------------------------------
// Phase 3B DSpark Verification & Benchmark Suite (--dspark)
// ---------------------------------------------------------------------------

pub fn runDsparkSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    dk: DsparkKernels,
    pk: prefill.Phase3Kernels,
    mem_kind: hal.MemKind,
    draft_vocab_path: ?[]const u8,
    out: anytype,
) !void {
    const H = cfg.hidden_size;

    // -----------------------------------------------------------------------
    // Gate 1: DSpark GPU vs CPU FP64 Oracle Parity (Full Vocab + Remapped Hot Vocab)
    // -----------------------------------------------------------------------
    {
        const g1_cfg = DsparkModelConfig{
            .hidden_size = H,
            .intermediate_size = 512,
            .vocab_rows = 4096,
            .max_seq_len = 256,
            .max_reqs = 1,
        };
        var dm1 = try DsparkModel.init(allocator, device, mem_kind, g1_cfg, null, 256);
        defer dm1.deinit();

        var hot_ids: [1024]u32 = undefined;
        for (0..1024) |i| hot_ids[i] = @intCast(i * 3 + 7);
        try dm1.attachHotVocab(&hot_ids);

        const n_ctx: usize = 16;
        const ctx_taps = try allocator.alloc(u16, n_ctx * NUM_TAPS * H);
        defer allocator.free(ctx_taps);
        for (ctx_taps, 0..) |*dst, i| {
            const s = (SEED_BASE + 9500) +% @as(u64, i) *% 0x9E3779B97F4A7C15;
            const m = @as(i64, @intCast((s >> 40) & 0x3FF)) - 512;
            const fv: f32 = @floatCast(@as(f64, @floatFromInt(m)) / 512.0 * 0.4);
            const bits: u32 = @bitCast(fv);
            dst.* = @intCast(bits >> 16);
        }
        var ctx_pos: [n_ctx]u32 = undefined;
        for (0..n_ctx) |ci| ctx_pos[ci] = @intCast(ci);
        try dm1.precomputeContextKv(q, sig, dk, ctx_taps, &ctx_pos, 0);

        const n_steps: usize = 7;
        const anchor_tok: u32 = 42;
        const last_tap = ctx_taps[(n_ctx - 1) * NUM_TAPS * H ..][0 .. NUM_TAPS * H];

        const gpu_bb_u16 = try allocator.alloc(u16, BLOCK * H);
        defer allocator.free(gpu_bb_u16);
        const gpu_bb_f32 = try allocator.alloc(f32, BLOCK * H);
        defer allocator.free(gpu_bb_f32);
        const ref_bb_f32 = try allocator.alloc(f32, BLOCK * H);
        defer allocator.free(ref_bb_f32);

        const gpu_log_full_u16 = try allocator.alloc(u16, n_steps * g1_cfg.vocab_rows);
        defer allocator.free(gpu_log_full_u16);
        const gpu_log_full_f32 = try allocator.alloc(f32, n_steps * g1_cfg.vocab_rows);
        defer allocator.free(gpu_log_full_f32);
        const ref_log_full_f32 = try allocator.alloc(f32, n_steps * g1_cfg.vocab_rows);
        defer allocator.free(ref_log_full_f32);

        var gpu_tok_full: [n_steps]u32 = undefined;
        var ref_tok_full: [n_steps]u32 = undefined;
        try dm1.runDraftStep(q, sig, dk, anchor_tok, n_ctx, last_tap, n_steps, false, &gpu_tok_full, gpu_bb_u16, gpu_log_full_u16, null, null);
        try evalDsparkCpuF64(&dm1, ctx_taps, &ctx_pos, anchor_tok, n_ctx, last_tap, n_steps, null, ref_bb_f32, ref_log_full_f32, &ref_tok_full);

        for (0..(BLOCK * H)) |i| gpu_bb_f32[i] = @floatCast(test_utils.f16BitsToF64(gpu_bb_u16[i]));
        for (0..(n_steps * g1_cfg.vocab_rows)) |i| gpu_log_full_f32[i] = @floatCast(test_utils.f16BitsToF64(gpu_log_full_u16[i]));
        const bb_st = test_utils.compareF32(gpu_bb_f32, ref_bb_f32);
        const lg_st_full = test_utils.compareF32(gpu_log_full_f32, ref_log_full_f32);

        var match_full: usize = 0;
        for (0..n_steps) |i| {
            if (gpu_tok_full[i] == ref_tok_full[i]) match_full += 1;
        }
        if (bb_st.rel_l2 > 5.0e-3 or lg_st_full.rel_l2 > 1.0e-2 or match_full != n_steps) {
            try out.print("FAIL dspark_cpu_parity (full V=4096): bb_rel={e:.3} log_rel={e:.3} match={d}/{d}\n", .{
                bb_st.rel_l2, lg_st_full.rel_l2, match_full, n_steps,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] dspark_cpu_parity (full V=4096, K=7): bb_rel_l2={e:.3} logits_rel_l2={e:.3} tok_match={d}/{d}\n", .{
            bb_st.rel_l2, lg_st_full.rel_l2, match_full, n_steps,
        });

        // Hot-vocab parity
        const gpu_log_hot_u16 = try allocator.alloc(u16, n_steps * hot_ids.len);
        defer allocator.free(gpu_log_hot_u16);
        const gpu_log_hot_f32 = try allocator.alloc(f32, n_steps * hot_ids.len);
        defer allocator.free(gpu_log_hot_f32);
        const ref_log_hot_f32 = try allocator.alloc(f32, n_steps * hot_ids.len);
        defer allocator.free(ref_log_hot_f32);
        var gpu_tok_hot: [n_steps]u32 = undefined;
        var ref_tok_hot: [n_steps]u32 = undefined;

        try dm1.precomputeContextKv(q, sig, dk, ctx_taps, &ctx_pos, 0);
        try dm1.runDraftStep(q, sig, dk, anchor_tok, n_ctx, last_tap, n_steps, true, &gpu_tok_hot, null, gpu_log_hot_u16, null, null);
        try evalDsparkCpuF64(&dm1, ctx_taps, &ctx_pos, anchor_tok, n_ctx, last_tap, n_steps, &hot_ids, ref_bb_f32, ref_log_hot_f32, &ref_tok_hot);
        for (0..(n_steps * hot_ids.len)) |i| gpu_log_hot_f32[i] = @floatCast(test_utils.f16BitsToF64(gpu_log_hot_u16[i]));
        const lg_st_hot = test_utils.compareF32(gpu_log_hot_f32, ref_log_hot_f32);
        var match_hot: usize = 0;
        for (0..n_steps) |i| {
            if (gpu_tok_hot[i] == ref_tok_hot[i]) match_hot += 1;
        }
        if (lg_st_hot.rel_l2 > 1.0e-2 or match_hot != n_steps) {
            try out.print("FAIL dspark_cpu_parity (hot V=1024): log_rel={e:.3} match={d}/{d}\n", .{
                lg_st_hot.rel_l2, match_hot, n_steps,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] dspark_cpu_parity (hot V=1024, K=7): logits_rel_l2={e:.3} tok_match={d}/{d}\n", .{
            lg_st_hot.rel_l2, match_hot, n_steps,
        });
        try out.flush();
    }

    // -----------------------------------------------------------------------
    // Gate 2: Closed-Loop Speculative Decode vs Unspeculated Target (48v target, V=4096)
    // -----------------------------------------------------------------------
    {
        var target = try decode.MegaModel.init(allocator, device, mem_kind, .fp16, 128, 2048);
        defer target.deinit();

        var p_ws = try prefill.PrefillWorkspace.init(device, mem_kind, 64, &target);
        defer p_ws.deinit(device);

        const g2_cfg = DsparkModelConfig{
            .vocab_rows = VOCAB_SIZE,
            .max_seq_len = 2048,
            .max_reqs = 1,
        };
        var dm = try DsparkModel.init(
            allocator,
            device,
            mem_kind,
            g2_cfg,
            .{
                .embed_table = target.embed_table,
                .embed_norm_w = target.embed_norm_w,
                .lm_head_w = target.lm_head_w,
                .embed_table_va = target.embed_table_va,
                .embed_norm_w_va = target.state_struct.embed_norm_w_va,
                .lm_head_w_va = target.lm_head_w_va,
            },
            768,
        );
        defer dm.deinit();

        var hot_sub: [1024]u32 = undefined;
        for (0..1024) |i| hot_sub[i] = @intCast(i * 4);
        try dm.attachHotVocab(&hot_sub);

        const prompt = [_]u32{ 42, 65, 3640, 101, 2045, 749, 1613, 2755 };
        const n_gen: usize = 16;
        const k_draft: usize = 4;

        var ref_toks: [n_gen]u32 = undefined;
        const single_logits = try allocator.alloc(f32, VOCAB_SIZE);
        defer allocator.free(single_logits);

        try target.resetForKvMode(.fp16);
        var cur_tok: u32 = undefined;
        try prefill.runPrefill48Visit(&target, &p_ws, q, sig, pk, .fp16, &prompt, 64, single_logits, null, &cur_tok);
        for (0..n_gen) |g| {
            ref_toks[g] = argmaxF32(single_logits);
            var step_tok = [_]u32{ref_toks[g]};
            try prefill.runVerifyRange48Visit(&target, &p_ws, q, sig, pk, .fp16, prompt.len + g, &step_tok, single_logits, null);
        }

        // Speculative run
        var spec_toks: [n_gen]u32 = undefined;
        var snap = try prefill.ConvStateSnapshot.init(allocator, &target);
        defer snap.deinit(allocator);

        const cand_toks = try allocator.alloc(u32, k_draft + 1);
        defer allocator.free(cand_toks);
        const ver_logits = try allocator.alloc(f32, (k_draft + 1) * VOCAB_SIZE);
        defer allocator.free(ver_logits);
        const ver_taps = try allocator.alloc(u16, (k_draft + 1) * NUM_TAPS * H);
        defer allocator.free(ver_taps);
        const prompt_taps = try allocator.alloc(u16, prompt.len * NUM_TAPS * H);
        defer allocator.free(prompt_taps);
        const prompt_logits = try allocator.alloc(f32, prompt.len * VOCAB_SIZE);
        defer allocator.free(prompt_logits);
        var prompt_pos: [prompt.len]u32 = undefined;
        for (0..prompt.len) |pi| prompt_pos[pi] = @intCast(pi);

        try target.resetForKvMode(.fp16);
        try prefill.runVerifyRange48Visit(&target, &p_ws, q, sig, pk, .fp16, 0, &prompt, prompt_logits, prompt_taps);
        try dm.precomputeContextKv(q, sig, dk, prompt_taps, &prompt_pos, 0);

        const last_tap_buf = try allocator.alloc(u16, NUM_TAPS * H);
        defer allocator.free(last_tap_buf);
        @memcpy(last_tap_buf, prompt_taps[(prompt.len - 1) * NUM_TAPS * H ..][0 .. NUM_TAPS * H]);

        var anchor_tok: u32 = argmaxF32(prompt_logits[(prompt.len - 1) * VOCAB_SIZE ..][0..VOCAB_SIZE]);
        var emitted: usize = 0;
        var d_buf: [k_draft]u32 = undefined;
        var c_pos_buf: [k_draft + 1]u32 = undefined;

        while (emitted < n_gen) {
            const cur_pos: usize = prompt.len + emitted;
            const k_cur: usize = @min(k_draft, n_gen - emitted);
            try dm.runDraftStep(q, sig, dk, anchor_tok, @intCast(cur_pos), last_tap_buf, @intCast(k_cur), true, d_buf[0..k_cur], null, null, null, null);

            cand_toks[0] = anchor_tok;
            for (0..k_cur) |ci| cand_toks[ci + 1] = d_buf[ci];

            try snap.save(&target);
            try prefill.runVerifyRange48Visit(&target, &p_ws, q, sig, pk, .fp16, cur_pos, cand_toks[0 .. k_cur + 1], ver_logits[0 .. (k_cur + 1) * VOCAB_SIZE], ver_taps[0 .. (k_cur + 1) * NUM_TAPS * H]);
            const vres = verifyGreedy(d_buf[0..k_cur], ver_logits[0 .. (k_cur + 1) * VOCAB_SIZE], VOCAB_SIZE);
            if (vres.n_accepted < k_cur) {
                try snap.restore(&target);
                try prefill.runVerifyRange48Visit(&target, &p_ws, q, sig, pk, .fp16, cur_pos, cand_toks[0 .. vres.n_accepted + 1], ver_logits[0 .. (vres.n_accepted + 1) * VOCAB_SIZE], ver_taps[0 .. (vres.n_accepted + 1) * NUM_TAPS * H]);
            }

            spec_toks[emitted] = anchor_tok;
            emitted += 1;
            for (0..vres.n_accepted) |ai| {
                if (emitted < n_gen) {
                    spec_toks[emitted] = d_buf[ai];
                    emitted += 1;
                }
            }
            if (emitted < n_gen) {
                for (0..vres.n_accepted + 1) |ci| c_pos_buf[ci] = @intCast(cur_pos + ci);
                try dm.precomputeContextKv(q, sig, dk, ver_taps[0 .. (vres.n_accepted + 1) * NUM_TAPS * H], c_pos_buf[0 .. vres.n_accepted + 1], 0);
                @memcpy(last_tap_buf, ver_taps[vres.n_accepted * NUM_TAPS * H ..][0 .. NUM_TAPS * H]);
                anchor_tok = vres.bonus_or_fix_tok;
            }
        }

        var exact: usize = 0;
        for (0..n_gen) |i| {
            if (spec_toks[i] == ref_toks[i]) exact += 1;
        }
        if (exact != n_gen) {
            try out.print("FAIL dspark_closed_loop_parity: {d}/{d} exact\n", .{ exact, n_gen });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] dspark_closed_loop_parity (lossless greedy, 48v target + DSpark K=4): {d}/{d} exact tokens (0 divergence)\n", .{
            exact, n_gen,
        });
        try out.flush();
    }

    // -----------------------------------------------------------------------
    // Gate 3: Real Inkling-2-Mini Shape DSpark Latency Benchmark (V=200058 & 32K Hot Vocab)
    // -----------------------------------------------------------------------
    {
        const real_vocab: u32 = 200_058;
        var hot_vocab_ids: []u32 = undefined;
        var hot_vocab_label: []const u8 = "synthetic_32768";
        if (draft_vocab_path) |dvp| {
            hot_vocab_ids = try loadNpyInt32File(allocator, io, dvp);
            hot_vocab_label = "npy_32768";
        } else {
            hot_vocab_ids = try allocator.alloc(u32, 32768);
            for (hot_vocab_ids, 0..) |*dst, i| dst.* = @intCast((i * 6) % real_vocab);
        }
        defer allocator.free(hot_vocab_ids);

        const real_cfg = DsparkModelConfig{
            .hidden_size = H,
            .intermediate_size = abi.HIX2_DSPARK_INTER,
            .vocab_rows = real_vocab,
            .max_seq_len = 131_200,
            .max_reqs = 1,
        };
        var dm_real = try DsparkModel.init(allocator, device, mem_kind, real_cfg, null, 3584);
        defer dm_real.deinit();
        try dm_real.attachHotVocab(hot_vocab_ids);

        const tap0 = try allocator.alloc(u16, NUM_TAPS * H);
        defer allocator.free(tap0);
        fillDetF16(tap0, SEED_BASE + 9700, 0.3);

        const Cases = [_]struct { ctx: u32, k: u32, hot: bool, vlabel: []const u8 }{
            .{ .ctx = 2048, .k = 2, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 2048, .k = 4, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 2048, .k = 7, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 16384, .k = 2, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 16384, .k = 7, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 131072, .k = 2, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 131072, .k = 7, .hot = true, .vlabel = hot_vocab_label },
            .{ .ctx = 2048, .k = 2, .hot = false, .vlabel = "full_200058" },
            .{ .ctx = 2048, .k = 7, .hot = false, .vlabel = "full_200058" },
        };

        const warmup: usize = 3;
        const iters: usize = 10;
        var out_toks: [8]u32 = undefined;
        var tot_ns: [10]i64 = undefined;
        var bb_ns: [10]i64 = undefined;
        var hd_ns: [10]i64 = undefined;

        for (Cases) |cs| {
            for (0..(warmup + iters)) |it| {
                var bn: i64 = 0;
                var hn: i64 = 0;
                const t0 = decode.nowNs();
                try dm_real.runDraftStep(q, sig, dk, 42, cs.ctx, tap0, cs.k, cs.hot, out_toks[0..cs.k], null, null, &bn, &hn);
                const dt: i64 = @intCast(decode.nowNs() - t0);
                if (it >= warmup) {
                    tot_ns[it - warmup] = dt;
                    bb_ns[it - warmup] = bn;
                    hd_ns[it - warmup] = hn;
                }
            }
            std.mem.sort(i64, &tot_ns, {}, std.sort.asc(i64));
            std.mem.sort(i64, &bb_ns, {}, std.sort.asc(i64));
            std.mem.sort(i64, &hd_ns, {}, std.sort.asc(i64));
            const min_ms = @as(f64, @floatFromInt(tot_ns[0])) / 1.0e6;
            const p50_ms = @as(f64, @floatFromInt(tot_ns[iters / 2])) / 1.0e6;
            const p99_ms = @as(f64, @floatFromInt(tot_ns[iters - 1])) / 1.0e6;
            const bb_p50 = @as(f64, @floatFromInt(bb_ns[iters / 2])) / 1.0e6;
            const hd_p50 = @as(f64, @floatFromInt(hd_ns[iters / 2])) / 1.0e6;
            try out.print("[DSPARK_BENCH] vocab={s} ctx={d} K={d} min_ms={d:.3} p50_ms={d:.3} p99_ms={d:.3} (backbone_p50={d:.3} ms, markov_head_p50={d:.3} ms)\n", .{
                cs.vlabel, cs.ctx, cs.k, min_ms, p50_ms, p99_ms, bb_p50, hd_p50,
            });
            try out.flush();
        }
    }
}

// ---------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------
