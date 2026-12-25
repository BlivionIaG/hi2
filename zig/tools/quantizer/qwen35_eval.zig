// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! 32-layer Qwen/Qwen3.5-9B BF16 -> unified HI2 v7 vs rate-matched HI2 v6.2
//! real-corpus evaluator (24 Gated DeltaNet `linear_attention` + 8 partial-RoPE
//! `full_attention` layers, Apple Accelerate AMX on macOS).
//!
//! Compact Option A evaluator reusing `glimmer_eval` helpers (`ShardStore`,
//! `loadStratifiedRealSplits`, `gemmMtF32`, `accumHessianBlocks`, `rmsNormRows`,
//! `swigluInplace`, `decodeV62MatrixF32`) and `eval_v7` tail/degeneration metrics.
//! Evaluates `bf16`, `v62_ptq`, and `v7_base_ptq` (`h_in_blocks` LDLQ,
//! `DEFAULT_DAMP=1.00`, `auto_smooth=false`, non-trellis `scale_grid_init`,
//! weighted Lloyd-Max LUT16 for `cid=40`).
//!
//! ZERO synthetic data: all activations, Hessians, PPL/KLD/flips, and Pillar 5
//! prompts come from real tokenized `corpus-curated-real.txt` windows.

const std = @import("std");
const builtin = @import("builtin");
const v6 = @import("hi2_v6");
const v62 = @import("hi2_v62");
const v7 = @import("hi2_v7");
const v7q = @import("hi2_v7_quant");
const tok_mod = @import("tokenizer");
const eval_v7 = @import("eval_v7");
const glimmer = @import("glimmer_eval");

pub const NUM_LAYERS: usize = 32;
pub const HIDDEN: usize = 4096;
pub const INTER: usize = 12288;
pub const FULL_INTERVAL: usize = 4;
pub const N_Q: usize = 16;
pub const N_KV: usize = 4;
pub const HEAD_DIM: usize = 256;
pub const ROT_DIM: usize = 64; // partial_rotary_factor = 0.25
pub const Q_DIM: usize = N_Q * HEAD_DIM; // 4096
pub const KV_DIM: usize = N_KV * HEAD_DIM; // 1024
pub const GDN_K_HEADS: usize = 16;
pub const GDN_V_HEADS: usize = 32;
pub const GDN_HD: usize = 128;
pub const GDN_K_DIM: usize = GDN_K_HEADS * GDN_HD; // 2048
pub const GDN_V_DIM: usize = GDN_V_HEADS * GDN_HD; // 4096
pub const GDN_QKV_DIM: usize = 2 * GDN_K_DIM + GDN_V_DIM; // 8192
pub const GDN_CONV_K: usize = 4;
pub const VOCAB: usize = 248320;
pub const ROPE_THETA: f32 = 10_000_000.0;
pub const RMS_EPS: f32 = 1.0e-6;
pub const EOS_TOKEN_ID: u32 = 248_044;

const ArmKind = enum { bf16, v62_ptq, v7_base_ptq };

const Config = struct {
    model_dir: []const u8 = "/Users/kletorch/models/Qwen3.5-9B",
    corpus_path: []const u8 = "/Users/kletorch/models/dsv41-calib/corpus-curated-real.txt",
    bf16_check_only: bool = false,
    v7_cid: u8 = 9, // default 4.0 bpw body codec: u24_tri_f2_k4_d2 (cid=40 opt-in)
    train_tokens_bin: ?[]const u8 = null,
    eval_tokens_bin: ?[]const u8 = null,
    skip_v62: bool = false,
    train_windows: usize = 8,
    eval_windows: usize = 4,
    seq_len: usize = 128,
    max_layers: usize = NUM_LAYERS,
    beam_width: u16 = 128,
    damp: f64 = v7q.DEFAULT_DAMP,
    scale_iters: u8 = 1,
    gen_prompts: usize = 4,
    gen_steps: usize = 32,
};

fn parseArgs(args: []const []const u8) !Config {
    var cfg = Config{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print(
                \\usage: hi2-zig eval-qwen35 [--bf16-check] [--model DIR] [--corpus PATH]
                \\                           [--train-tokens-bin PATH] [--eval-tokens-bin PATH] [--skip-v62]
                \\                           [--v7-cid N] [--train-windows N] [--eval-windows N]
                \\                           [--seq-len N] [--max-layers N] [--beam N]
                \\                           [--damp F] [--scale-iters N] [--gen-prompts N] [--gen-steps N]
                \\
            , .{});
            return error.HelpShown;
        }
        const need = struct {
            fn next(list: []const []const u8, idx: *usize) ![]const u8 {
                if (idx.* + 1 >= list.len) return error.MissingOptionValue;
                idx.* += 1;
                return list[idx.*];
            }
        }.next;
        if (std.mem.eql(u8, a, "--bf16-check")) {
            cfg.bf16_check_only = true;
        } else if (std.mem.eql(u8, a, "--model")) {
            cfg.model_dir = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--corpus")) {
            cfg.corpus_path = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--train-tokens-bin")) {
            cfg.train_tokens_bin = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--eval-tokens-bin")) {
            cfg.eval_tokens_bin = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--skip-v62")) {
            cfg.skip_v62 = true;
        } else if (std.mem.eql(u8, a, "--v7-cid")) {
            cfg.v7_cid = try std.fmt.parseInt(u8, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--train-windows")) {
            cfg.train_windows = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--eval-windows")) {
            cfg.eval_windows = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--seq-len")) {
            cfg.seq_len = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--max-layers")) {
            cfg.max_layers = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--beam")) {
            cfg.beam_width = try std.fmt.parseInt(u16, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--damp")) {
            cfg.damp = try std.fmt.parseFloat(f64, try need(args, &i));
        } else if (std.mem.eql(u8, a, "--scale-iters")) {
            cfg.scale_iters = try std.fmt.parseInt(u8, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--gen-prompts")) {
            cfg.gen_prompts = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--gen-steps")) {
            cfg.gen_steps = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else {
            return error.UnknownEvalOption;
        }
    }
    return cfg;
}

fn loadF32Raw(alloc: std.mem.Allocator, raw: []const u8, is_bf16: bool) ![]f32 {
    const n = if (is_bf16) raw.len / 2 else raw.len / 4;
    const out = try alloc.alloc(f32, n);
    if (is_bf16) {
        glimmer.decodeBf16ToF32Slice(raw, out);
    } else {
        for (0..n) |i| out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    }
    return out;
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn softplus(x: f32) f32 {
    return if (x > 20.0) x else @log(1.0 + @exp(x));
}

/// Causal depthwise conv1d (`k=4`) + SiLU + Gated DeltaNet recurrence + plain
/// `RMSNormGated(y, norm_w, eps) * silu(z)` (matches `qwen4_gdn.hip`).
fn gdnWindowForward(
    qkv_in: []const f32, // [T, GDN_QKV_DIM]
    z_in: []const f32, // [T, GDN_V_DIM]
    a_in: []const f32, // [T, GDN_V_HEADS]
    b_in: []const f32, // [T, GDN_V_HEADS]
    conv_w: []const f32, // [GDN_QKV_DIM, 4]
    a_log: []const f32, // [GDN_V_HEADS]
    dt_bias: []const f32, // [GDN_V_HEADS]
    norm_w: []const f32, // [GDN_HD] plain (NO +1)
    qkv_conv: []f32, // scratch [T, GDN_QKV_DIM]
    state: []f32, // [GDN_V_HEADS * GDN_HD * GDN_HD], zeroed on entry
    t_len: usize,
    k_heads: usize,
    v_heads: usize,
    hd: usize,
    out: []f32, // [T, v_heads * hd]
) void {
    const k_dim = k_heads * hd;
    const v_dim = v_heads * hd;
    const qkv_dim = 2 * k_dim + v_dim;
    const q_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));
    const rep = v_heads / k_heads;

    for (0..t_len) |t| {
        const dst = qkv_conv[t * qkv_dim ..][0..qkv_dim];
        for (0..qkv_dim) |c| {
            var acc: f32 = 0.0;
            inline for (0..GDN_CONV_K) |ki| {
                const src_t_i: isize = @as(isize, @intCast(t)) + @as(isize, ki) - (GDN_CONV_K - 1);
                if (src_t_i >= 0) {
                    acc += qkv_in[@as(usize, @intCast(src_t_i)) * qkv_dim + c] * conv_w[c * GDN_CONV_K + ki];
                }
            }
            dst[c] = silu(acc);
        }
    }

    @memset(state, 0.0);
    var q_buf: [GDN_HD]f32 = undefined;
    var k_buf: [GDN_HD]f32 = undefined;
    var y_buf: [GDN_HD]f32 = undefined;
    for (0..v_heads) |hv| {
        const hk = hv / rep;
        const neg_exp_a = -@exp(a_log[hv]);
        const dt_b = dt_bias[hv];
        const st = state[hv * hd * hd ..][0 .. hd * hd];
        for (0..t_len) |t| {
            const row = qkv_conv[t * qkv_dim ..][0..qkv_dim];
            var qss: f32 = 0.0;
            var kss: f32 = 0.0;
            for (0..hd) |d| {
                const qv = row[hk * hd + d];
                const kv = row[k_dim + hk * hd + d];
                qss += qv * qv;
                kss += kv * kv;
            }
            const inv_q = q_scale / @sqrt(qss + RMS_EPS);
            const inv_k = 1.0 / @sqrt(kss + RMS_EPS);
            for (0..hd) |d| {
                q_buf[d] = row[hk * hd + d] * inv_q;
                k_buf[d] = row[k_dim + hk * hd + d] * inv_k;
            }
            const decay = @exp(neg_exp_a * softplus(a_in[t * v_heads + hv] + dt_b));
            const beta = 1.0 / (1.0 + @exp(-b_in[t * v_heads + hv]));
            const v_row = row[2 * k_dim + hv * hd ..][0..hd];
            var yss: f32 = 0.0;
            for (0..hd) |j| {
                const sr = st[j * hd ..][0..hd];
                var v_pred: f32 = 0.0;
                for (0..hd) |d| {
                    const sd = sr[d] * decay;
                    sr[d] = sd;
                    v_pred += sd * k_buf[d];
                }
                const delta = beta * (v_row[j] - v_pred);
                var yj: f32 = 0.0;
                for (0..hd) |d| {
                    const sd = sr[d] + delta * k_buf[d];
                    sr[d] = sd;
                    yj += sd * q_buf[d];
                }
                y_buf[j] = yj;
                yss += yj * yj;
            }
            const inv_y = 1.0 / @sqrt(yss / @as(f32, @floatFromInt(hd)) + RMS_EPS);
            const z_row = z_in[t * v_dim + hv * hd ..][0..hd];
            const o_row = out[t * v_dim + hv * hd ..][0..hd];
            for (0..hd) |d| o_row[d] = (y_buf[d] * inv_y) * norm_w[d] * silu(z_row[d]);
        }
    }
}

/// Split interleaved `[n_q, 2*head_dim]` `q_proj` output, apply centered RMSNorm
/// (`1+w`), and apply NeoX partial RoPE on `[0..rot_dim]` only (`dims rot_dim..head_dim` untouched).
fn fullAttnGatedWindow(
    qg: []const f32, // [T, N_Q * 2 * HEAD_DIM]
    k_raw: []const f32, // [T, N_KV * HEAD_DIM]
    v_raw: []const f32, // [T, N_KV * HEAD_DIM]
    q_norm: []const f32, // [HEAD_DIM]
    k_norm: []const f32, // [HEAD_DIM]
    q_buf: []f32, // [T, N_Q * HEAD_DIM]
    k_buf: []f32, // [T, N_KV * HEAD_DIM]
    g_buf: []f32, // [T, N_Q * HEAD_DIM]
    t_len: usize,
    rot_dim: usize,
    rope_theta: f32,
    out: []f32, // [T, N_Q * HEAD_DIM]
) void {
    const half_r = rot_dim / 2;
    var freqs: [ROT_DIM / 2]f32 = undefined;
    for (0..half_r) |j| {
        freqs[j] = std.math.pow(f32, rope_theta, -2.0 * @as(f32, @floatFromInt(j)) / @as(f32, @floatFromInt(rot_dim)));
    }
    for (0..t_len) |t| {
        const pos: f32 = @floatFromInt(t);
        for (0..N_Q) |h| {
            const src_q = qg[(t * N_Q + h) * (2 * HEAD_DIM) ..][0..HEAD_DIM];
            const src_g = qg[(t * N_Q + h) * (2 * HEAD_DIM) + HEAD_DIM ..][0..HEAD_DIM];
            const dst_q = q_buf[(t * N_Q + h) * HEAD_DIM ..][0..HEAD_DIM];
            glimmer.rmsNormRows(src_q, q_norm, 1, HEAD_DIM, RMS_EPS, dst_q);
            @memcpy(g_buf[(t * N_Q + h) * HEAD_DIM ..][0..HEAD_DIM], src_g);
            for (0..half_r) |j| {
                const ang = pos * freqs[j];
                const ca = @cos(ang);
                const sa = @sin(ang);
                const x0 = dst_q[j];
                const x1 = dst_q[j + half_r];
                dst_q[j] = x0 * ca - x1 * sa;
                dst_q[j + half_r] = x0 * sa + x1 * ca;
            }
        }
        for (0..N_KV) |kh| {
            const src_k = k_raw[(t * N_KV + kh) * HEAD_DIM ..][0..HEAD_DIM];
            const dst_k = k_buf[(t * N_KV + kh) * HEAD_DIM ..][0..HEAD_DIM];
            glimmer.rmsNormRows(src_k, k_norm, 1, HEAD_DIM, RMS_EPS, dst_k);
            for (0..half_r) |j| {
                const ang = pos * freqs[j];
                const ca = @cos(ang);
                const sa = @sin(ang);
                const x0 = dst_k[j];
                const x1 = dst_k[j + half_r];
                dst_k[j] = x0 * ca - x1 * sa;
                dst_k[j + half_r] = x0 * sa + x1 * ca;
            }
        }
    }
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
    const rep = N_Q / N_KV;
    var probs: [512]f32 = undefined;
    for (0..t_len) |qt| {
        for (0..N_Q) |h| {
            const kvh = h / rep;
            const qv = q_buf[(qt * N_Q + h) * HEAD_DIM ..][0..HEAD_DIM];
            const gv = g_buf[(qt * N_Q + h) * HEAD_DIM ..][0..HEAD_DIM];
            const ov = out[(qt * N_Q + h) * HEAD_DIM ..][0..HEAD_DIM];
            var mx: f32 = -std.math.inf(f32);
            for (0..qt + 1) |kp| {
                const kv = k_buf[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                var dot: f32 = 0.0;
                for (0..HEAD_DIM) |d| dot += qv[d] * kv[d];
                const sc = dot * scale;
                probs[kp] = sc;
                mx = @max(mx, sc);
            }
            var se: f32 = 0.0;
            for (0..qt + 1) |kp| {
                const e = @exp(probs[kp] - mx);
                probs[kp] = e;
                se += e;
            }
            @memset(ov, 0.0);
            const inv_se = 1.0 / se;
            for (0..qt + 1) |kp| {
                const p = probs[kp] * inv_se;
                const vv = v_raw[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                for (0..HEAD_DIM) |d| ov[d] += p * vv[d];
            }
            for (0..HEAD_DIM) |d| ov[d] *= 1.0 / (1.0 + @exp(-gv[d]));
        }
    }
}

fn quantizeOneProj(
    alloc: std.mem.Allocator,
    io: std.Io,
    arm: ArmKind,
    cfg: Config,
    v62_cid: u8,
    metal_ctx_p: ?*eval_v7.MetalV7Ctx,
    w_f32: []const f32,
    w_out: []f32,
    rows: usize,
    cols: usize,
    x_tr_ref: []const f32,
    n_tr_tok: usize,
    bits_tot: *f64,
    elems_tot: *f64,
    q_sec_tot: *f64,
) !void {
    const elems_f: f64 = @floatFromInt(rows * cols);
    if (arm == .bf16) {
        @memcpy(w_out[0 .. rows * cols], w_f32[0 .. rows * cols]);
        bits_tot.* += 16.0 * elems_f;
        elems_tot.* += elems_f;
        return;
    }
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    if (arm == .v62_ptq) {
        const b: ?v62.BatchEncoder = if (metal_ctx_p != null and v62.batchSupportsCodec(v62_cid))
            .{ .ctx = @ptrCast(metal_ctx_p.?), .encode_fn = eval_v7.metalUnweightedBatchEncode }
        else
            null;
        var enc = try v62.encodeMatrixBlkWith(alloc, v62_cid, rows, cols, w_f32[0 .. rows * cols], 0, b);
        const t1 = std.Io.Clock.Timestamp.now(io, .awake);
        defer enc.deinit(alloc);
        q_sec_tot.* += @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) * 1e-9;
        bits_tot.* += @floatFromInt(enc.codes.len * 32 + enc.row_scale.len * 32 + enc.tile_code_id.len * 8);
        elems_tot.* += elems_f;
        try glimmer.decodeV62MatrixF32(alloc, v62_cid, rows, cols, enc, w_out[0 .. rows * cols]);
        return;
    }
    const h_blocks: ?[]f64 = if ((cols % 128) == 0) try glimmer.accumHessianBlocks(alloc, x_tr_ref, n_tr_tok, cols, 128) else null;
    defer if (h_blocks) |hb| alloc.free(hb);
    const use_grid = (cfg.v7_cid == v7.V7_W4NL_PERM_CODE_ID or cfg.v7_cid == v6.PLAIN8_CODE_ID);
    const use_metal = (metal_ctx_p != null and cfg.beam_width == 128 and eval_v7.metalSupportsV7Codec(cfg.v7_cid));
    var enc = try v7q.quantizeMatrixV7(alloc, .{
        .cid = cfg.v7_cid,
        .rot_in = 128,
        .h_in_blocks = h_blocks,
        .damp = cfg.damp,
        .beam_width = cfg.beam_width,
        .use_ldlq = true,
        .hessian_weighted = true,
        .scale_grid_init = use_grid,
        .scale_iters = cfg.scale_iters,
        .trellis_batch_fn = if (use_metal) eval_v7.metalWeightedBatchEncode else null,
        .trellis_batch_ctx = if (use_metal) @ptrCast(metal_ctx_p.?) else null,
    }, @intCast(rows), @intCast(cols), w_f32[0 .. rows * cols]);
    const t1 = std.Io.Clock.Timestamp.now(io, .awake);
    defer enc.deinit(alloc);
    q_sec_tot.* += @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) * 1e-9;
    bits_tot.* += (try enc.effectiveBpw()) * elems_f;
    elems_tot.* += elems_f;
    const dq = try v7q.dequantizeMatrixV7(alloc, enc);
    defer alloc.free(dq);
    for (dq, 0..) |v, i| w_out[i] = @floatCast(v);
}

fn runOneArm(
    alloc: std.mem.Allocator,
    io: std.Io,
    store: *glimmer.ShardStore,
    embed_raw: []const u8,
    final_norm: []const f32,
    lm_head_f32: []const f32,
    splits: glimmer.RealSplits,
    cfg: Config,
    v62_cid: u8,
    arm: ArmKind,
    bf16_ev_logits: ?[]const f32,
    metal_ctx_p: ?*eval_v7.MetalV7Ctx,
) ![]f32 {
    const t_start = std.Io.Clock.Timestamp.now(io, .awake);
    const T = cfg.seq_len;
    const n_tr = splits.train_windows.len;
    const n_ev = splits.eval_windows.len;
    const n_tr_tok = n_tr * T;
    const n_ev_tok = n_ev * T;
    const n_layers = @min(NUM_LAYERS, cfg.max_layers);
    const post_pos = @min(@as(usize, 256), T / 2);

    const w_bf16 = try alloc.alloc(f32, INTER * HIDDEN);
    defer alloc.free(w_bf16);
    const w_arm = try alloc.alloc(f32, INTER * HIDDEN);
    defer alloc.free(w_arm);

    const h_tr_ref = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(h_tr_ref);
    const h_tr_arm = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(h_tr_arm);
    const h_ev_arm = try alloc.alloc(f32, n_ev_tok * HIDDEN);
    defer alloc.free(h_ev_arm);
    for (splits.train_windows, 0..) |win, wi| {
        for (win, 0..) |id, t| {
            const dst = h_tr_ref[(wi * T + t) * HIDDEN ..][0..HIDDEN];
            for (0..HIDDEN) |c| dst[c] = glimmer.bf16ToF32(embed_raw, @as(usize, id) * HIDDEN + c);
        }
    }
    @memcpy(h_tr_arm, h_tr_ref);
    for (splits.eval_windows, 0..) |win, wi| {
        for (win, 0..) |id, t| {
            const dst = h_ev_arm[(wi * T + t) * HIDDEN ..][0..HIDDEN];
            for (0..HIDDEN) |c| dst[c] = glimmer.bf16ToF32(embed_raw, @as(usize, id) * HIDDEN + c);
        }
    }

    const hn_tr_ref = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(hn_tr_ref);
    const hn_tr_a = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(hn_tr_a);
    const hn_ev_a = try alloc.alloc(f32, n_ev_tok * HIDDEN);
    defer alloc.free(hn_ev_a);
    const is_ref = (arm == .bf16);

    const qkv_tr_a = try alloc.alloc(f32, n_tr_tok * GDN_QKV_DIM);
    defer alloc.free(qkv_tr_a);
    const qkv_ev_a = try alloc.alloc(f32, n_ev_tok * GDN_QKV_DIM);
    defer alloc.free(qkv_ev_a);
    const qkv_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * GDN_QKV_DIM) else null;
    defer if (qkv_tr_r) |p| alloc.free(p);
    const z_tr_a = try alloc.alloc(f32, n_tr_tok * GDN_V_DIM);
    defer alloc.free(z_tr_a);
    const z_ev_a = try alloc.alloc(f32, n_ev_tok * GDN_V_DIM);
    defer alloc.free(z_ev_a);
    const z_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * GDN_V_DIM) else null;
    defer if (z_tr_r) |p| alloc.free(p);
    const a_tr = try alloc.alloc(f32, n_tr_tok * GDN_V_HEADS);
    defer alloc.free(a_tr);
    const a_ev = try alloc.alloc(f32, n_ev_tok * GDN_V_HEADS);
    defer alloc.free(a_ev);
    const b_tr = try alloc.alloc(f32, n_tr_tok * GDN_V_HEADS);
    defer alloc.free(b_tr);
    const b_ev = try alloc.alloc(f32, n_ev_tok * GDN_V_HEADS);
    defer alloc.free(b_ev);
    const attn_tr_a = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(attn_tr_a);
    const attn_ev_a = try alloc.alloc(f32, n_ev_tok * HIDDEN);
    defer alloc.free(attn_ev_a);
    const attn_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * HIDDEN) else null;
    defer if (attn_tr_r) |p| alloc.free(p);
    const o_tr_a = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(o_tr_a);
    const o_ev_a = try alloc.alloc(f32, n_ev_tok * HIDDEN);
    defer alloc.free(o_ev_a);
    const o_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * HIDDEN) else null;
    defer if (o_tr_r) |p| alloc.free(p);
    const conv_scr = try alloc.alloc(f32, T * GDN_QKV_DIM);
    defer alloc.free(conv_scr);
    const gdn_state = try alloc.alloc(f32, GDN_V_HEADS * GDN_HD * GDN_HD);
    defer alloc.free(gdn_state);
    const k_tr_a = try alloc.alloc(f32, n_tr_tok * KV_DIM);
    defer alloc.free(k_tr_a);
    const k_ev_a = try alloc.alloc(f32, n_ev_tok * KV_DIM);
    defer alloc.free(k_ev_a);
    const k_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * KV_DIM) else null;
    defer if (k_tr_r) |p| alloc.free(p);
    const v_tr_a = try alloc.alloc(f32, n_tr_tok * KV_DIM);
    defer alloc.free(v_tr_a);
    const v_ev_a = try alloc.alloc(f32, n_ev_tok * KV_DIM);
    defer alloc.free(v_ev_a);
    const v_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * KV_DIM) else null;
    defer if (v_tr_r) |p| alloc.free(p);
    const qa_scr = try alloc.alloc(f32, T * Q_DIM);
    defer alloc.free(qa_scr);
    const ka_scr = try alloc.alloc(f32, T * KV_DIM);
    defer alloc.free(ka_scr);
    const ga_scr = try alloc.alloc(f32, T * Q_DIM);
    defer alloc.free(ga_scr);
    const mg_tr_a = try alloc.alloc(f32, n_tr_tok * INTER);
    defer alloc.free(mg_tr_a);
    const mg_ev_a = try alloc.alloc(f32, n_ev_tok * INTER);
    defer alloc.free(mg_ev_a);
    const mg_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * INTER) else null;
    defer if (mg_tr_r) |p| alloc.free(p);
    const mu_tr_a = try alloc.alloc(f32, n_tr_tok * INTER);
    defer alloc.free(mu_tr_a);
    const mu_ev_a = try alloc.alloc(f32, n_ev_tok * INTER);
    defer alloc.free(mu_ev_a);
    const mu_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * INTER) else null;
    defer if (mu_tr_r) |p| alloc.free(p);
    const mh_tr_a = try alloc.alloc(f32, n_tr_tok * INTER);
    defer alloc.free(mh_tr_a);
    const mh_ev_a = try alloc.alloc(f32, n_ev_tok * INTER);
    defer alloc.free(mh_ev_a);
    const mh_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * INTER) else null;
    defer if (mh_tr_r) |p| alloc.free(p);

    var bits_tot: f64 = 0.0;
    var elems_tot: f64 = 0.0;
    var q_sec_tot: f64 = 0.0;
    var nbuf: [160]u8 = undefined;

    const doProj = struct {
        fn go(
            al: std.mem.Allocator,
            io_p: std.Io,
            st_p: *glimmer.ShardStore,
            tname: []const u8,
            rows: usize,
            cols: usize,
            wb: []f32,
            wa: []f32,
            arm_p: ArmKind,
            cfg_p: Config,
            v62_c: u8,
            metal_p: ?*eval_v7.MetalV7Ctx,
            x_tr_ref: []const f32,
            x_tr_a: []const f32,
            x_ev_a: []const f32,
            y_tr_ref: ?[]f32,
            y_tr_a: []f32,
            y_ev_a: []f32,
            n_trt: usize,
            n_evt: usize,
            bt: *f64,
            et: *f64,
            qt: *f64,
        ) !void {
            glimmer.decodeBf16ToF32Slice(try st_p.getRaw(tname), wb[0 .. rows * cols]);
            if (y_tr_ref) |yr| glimmer.gemmMtF32(x_tr_ref, wb[0 .. rows * cols], n_trt, rows, cols, yr);
            try quantizeOneProj(al, io_p, arm_p, cfg_p, v62_c, metal_p, wb[0 .. rows * cols], wa[0 .. rows * cols], rows, cols, x_tr_ref, n_trt, bt, et, qt);
            glimmer.gemmMtF32(x_tr_a, wa[0 .. rows * cols], n_trt, rows, cols, y_tr_a);
            glimmer.gemmMtF32(x_ev_a, wa[0 .. rows * cols], n_evt, rows, cols, y_ev_a);
        }
    }.go;

    for (0..n_layers) |li| {
        const is_full = ((li % FULL_INTERVAL) == FULL_INTERVAL - 1);
        const in_nw = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.input_layernorm.weight", .{li}), true);
        defer alloc.free(in_nw);
        const post_nw = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}), true);
        defer alloc.free(post_nw);
        glimmer.rmsNormRows(h_tr_ref, in_nw, n_tr_tok, HIDDEN, RMS_EPS, hn_tr_ref);
        glimmer.rmsNormRows(if (is_ref) h_tr_ref else h_tr_arm, in_nw, n_tr_tok, HIDDEN, RMS_EPS, hn_tr_a);
        glimmer.rmsNormRows(h_ev_arm, in_nw, n_ev_tok, HIDDEN, RMS_EPS, hn_ev_a);

        if (!is_full) {
            try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv.weight", .{li}), GDN_QKV_DIM, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, qkv_tr_r, qkv_tr_a, qkv_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);
            try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z.weight", .{li}), GDN_V_DIM, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, z_tr_r, z_tr_a, z_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);
            // Tiny [32, 4096] scalar gate projections stay BF16.
            const wa = try loadF32Raw(alloc, try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{li})), true);
            defer alloc.free(wa);
            const wb = try loadF32Raw(alloc, try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{li})), true);
            defer alloc.free(wb);
            glimmer.gemmMtF32(hn_tr_a, wa, n_tr_tok, GDN_V_HEADS, HIDDEN, a_tr);
            glimmer.gemmMtF32(hn_ev_a, wa, n_ev_tok, GDN_V_HEADS, HIDDEN, a_ev);
            glimmer.gemmMtF32(hn_tr_a, wb, n_tr_tok, GDN_V_HEADS, HIDDEN, b_tr);
            glimmer.gemmMtF32(hn_ev_a, wb, n_ev_tok, GDN_V_HEADS, HIDDEN, b_ev);
            const conv_w = try loadF32Raw(alloc, try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{li})), true);
            defer alloc.free(conv_w);
            const a_log = try loadF32Raw(alloc, try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{li})), false);
            defer alloc.free(a_log);
            const dt_bias = try loadF32Raw(alloc, try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{li})), true);
            defer alloc.free(dt_bias);
            const gdn_nw = try loadF32Raw(alloc, try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{li})), false);
            defer alloc.free(gdn_nw);
            for (0..n_tr) |wi| {
                gdnWindowForward(qkv_tr_a[wi * T * GDN_QKV_DIM ..][0 .. T * GDN_QKV_DIM], z_tr_a[wi * T * GDN_V_DIM ..][0 .. T * GDN_V_DIM], a_tr[wi * T * GDN_V_HEADS ..][0 .. T * GDN_V_HEADS], b_tr[wi * T * GDN_V_HEADS ..][0 .. T * GDN_V_HEADS], conv_w, a_log, dt_bias, gdn_nw, conv_scr, gdn_state, T, GDN_K_HEADS, GDN_V_HEADS, GDN_HD, attn_tr_a[wi * T * HIDDEN ..][0 .. T * HIDDEN]);
                if (!is_ref) {
                    var a_r_buf: [512 * GDN_V_HEADS]f32 = undefined;
                    var b_r_buf: [512 * GDN_V_HEADS]f32 = undefined;
                    glimmer.gemmMtF32(hn_tr_ref[wi * T * HIDDEN ..][0 .. T * HIDDEN], wa, T, GDN_V_HEADS, HIDDEN, a_r_buf[0 .. T * GDN_V_HEADS]);
                    glimmer.gemmMtF32(hn_tr_ref[wi * T * HIDDEN ..][0 .. T * HIDDEN], wb, T, GDN_V_HEADS, HIDDEN, b_r_buf[0 .. T * GDN_V_HEADS]);
                    gdnWindowForward(qkv_tr_r.?[wi * T * GDN_QKV_DIM ..][0 .. T * GDN_QKV_DIM], z_tr_r.?[wi * T * GDN_V_DIM ..][0 .. T * GDN_V_DIM], a_r_buf[0 .. T * GDN_V_HEADS], b_r_buf[0 .. T * GDN_V_HEADS], conv_w, a_log, dt_bias, gdn_nw, conv_scr, gdn_state, T, GDN_K_HEADS, GDN_V_HEADS, GDN_HD, attn_tr_r.?[wi * T * HIDDEN ..][0 .. T * HIDDEN]);
                }
            }
            for (0..n_ev) |wi| {
                gdnWindowForward(qkv_ev_a[wi * T * GDN_QKV_DIM ..][0 .. T * GDN_QKV_DIM], z_ev_a[wi * T * GDN_V_DIM ..][0 .. T * GDN_V_DIM], a_ev[wi * T * GDN_V_HEADS ..][0 .. T * GDN_V_HEADS], b_ev[wi * T * GDN_V_HEADS ..][0 .. T * GDN_V_HEADS], conv_w, a_log, dt_bias, gdn_nw, conv_scr, gdn_state, T, GDN_K_HEADS, GDN_V_HEADS, GDN_HD, attn_ev_a[wi * T * HIDDEN ..][0 .. T * HIDDEN]);
            }
            try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.out_proj.weight", .{li}), HIDDEN, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, if (is_ref) attn_tr_a else attn_tr_r.?, attn_tr_a, attn_ev_a, o_tr_r, o_tr_a, o_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);
        } else {
            try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{li}), 2 * Q_DIM, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, qkv_tr_r, qkv_tr_a, qkv_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);
            try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{li}), KV_DIM, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, k_tr_r, k_tr_a, k_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);
            try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{li}), KV_DIM, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, v_tr_r, v_tr_a, v_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);
            const qn = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.q_norm.weight", .{li}), true);
            defer alloc.free(qn);
            const kn = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.k_norm.weight", .{li}), true);
            defer alloc.free(kn);
            for (0..n_tr) |wi| {
                fullAttnGatedWindow(qkv_tr_a[wi * T * 2 * Q_DIM ..][0 .. T * 2 * Q_DIM], k_tr_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], v_tr_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], qn, kn, qa_scr, ka_scr, ga_scr, T, ROT_DIM, ROPE_THETA, attn_tr_a[wi * T * Q_DIM ..][0 .. T * Q_DIM]);
                if (!is_ref) fullAttnGatedWindow(qkv_tr_r.?[wi * T * 2 * Q_DIM ..][0 .. T * 2 * Q_DIM], k_tr_r.?[wi * T * KV_DIM ..][0 .. T * KV_DIM], v_tr_r.?[wi * T * KV_DIM ..][0 .. T * KV_DIM], qn, kn, qa_scr, ka_scr, ga_scr, T, ROT_DIM, ROPE_THETA, attn_tr_r.?[wi * T * Q_DIM ..][0 .. T * Q_DIM]);
            }
            for (0..n_ev) |wi| {
                fullAttnGatedWindow(qkv_ev_a[wi * T * 2 * Q_DIM ..][0 .. T * 2 * Q_DIM], k_ev_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], v_ev_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], qn, kn, qa_scr, ka_scr, ga_scr, T, ROT_DIM, ROPE_THETA, attn_ev_a[wi * T * Q_DIM ..][0 .. T * Q_DIM]);
            }
            try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{li}), HIDDEN, Q_DIM, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, if (is_ref) attn_tr_a else attn_tr_r.?, attn_tr_a, attn_ev_a, o_tr_r, o_tr_a, o_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);
        }

        for (h_tr_ref, if (is_ref) o_tr_a else o_tr_r.?) |*r, o| r.* += o;
        if (!is_ref) {
            for (h_tr_arm, o_tr_a) |*r, o| r.* += o;
        }
        for (h_ev_arm, o_ev_a) |*r, o| r.* += o;

        glimmer.rmsNormRows(h_tr_ref, post_nw, n_tr_tok, HIDDEN, RMS_EPS, hn_tr_ref);
        glimmer.rmsNormRows(if (is_ref) h_tr_ref else h_tr_arm, post_nw, n_tr_tok, HIDDEN, RMS_EPS, hn_tr_a);
        glimmer.rmsNormRows(h_ev_arm, post_nw, n_ev_tok, HIDDEN, RMS_EPS, hn_ev_a);
        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.gate_proj.weight", .{li}), INTER, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, mg_tr_r, mg_tr_a, mg_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);
        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.up_proj.weight", .{li}), INTER, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, mu_tr_r, mu_tr_a, mu_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);
        glimmer.swigluInplace(mg_tr_a, mu_tr_a, mh_tr_a);
        glimmer.swigluInplace(mg_ev_a, mu_ev_a, mh_ev_a);
        if (!is_ref) glimmer.swigluInplace(mg_tr_r.?, mu_tr_r.?, mh_tr_r.?);
        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.down_proj.weight", .{li}), HIDDEN, INTER, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, if (is_ref) mh_tr_a else mh_tr_r.?, mh_tr_a, mh_ev_a, o_tr_r, o_tr_a, o_ev_a, n_tr_tok, n_ev_tok, &bits_tot, &elems_tot, &q_sec_tot);

        for (h_tr_ref, if (is_ref) o_tr_a else o_tr_r.?) |*r, o| r.* += o;
        if (!is_ref) {
            for (h_tr_arm, o_tr_a) |*r, o| r.* += o;
        }
        for (h_ev_arm, o_ev_a) |*r, o| r.* += o;

        if ((li + 1) % 8 == 0 or li == 0 or li + 1 == n_layers) {
            std.debug.print("  [{s}] layer {d:>2}/{d} done\n", .{ @tagName(arm), li + 1, n_layers });
        }
    }

    const hn_ev_final = try alloc.alloc(f32, n_ev_tok * HIDDEN);
    defer alloc.free(hn_ev_final);
    glimmer.rmsNormRows(h_ev_arm, final_norm, n_ev_tok, HIDDEN, RMS_EPS, hn_ev_final);
    const ev_logits = try alloc.alloc(f32, n_ev_tok * VOCAB);
    errdefer alloc.free(ev_logits);
    var ct0: usize = 0;
    while (ct0 < n_ev_tok) : (ct0 += 64) {
        const cn = @min(@as(usize, 64), n_ev_tok - ct0);
        glimmer.gemmMtF32(hn_ev_final[ct0 * HIDDEN ..][0 .. cn * HIDDEN], lm_head_f32, cn, VOCAB, HIDDEN, ev_logits[ct0 * VOCAB ..][0 .. cn * VOCAB]);
    }

    var nll_sum: f64 = 0.0;
    var nll_cnt: usize = 0;
    const stats_list = try alloc.alloc(eval_v7.TokenLogitStats, n_ev_tok);
    defer alloc.free(stats_list);
    const pos_list = try alloc.alloc(usize, n_ev_tok);
    defer alloc.free(pos_list);
    for (0..n_ev) |wi| {
        const win = splits.eval_windows[wi];
        for (0..T) |t| {
            const gi = wi * T + t;
            pos_list[gi] = t;
            const row_l = ev_logits[gi * VOCAB ..][0..VOCAB];
            const ref_l: []const f32 = if (bf16_ev_logits) |bl| bl[gi * VOCAB ..][0..VOCAB] else row_l;
            stats_list[gi] = eval_v7.computeTokenLogitTailStats(ref_l, row_l, 0);
            if (t + 1 < T) {
                var mx: f64 = -std.math.inf(f64);
                for (row_l) |lv| mx = @max(mx, @as(f64, lv));
                var se: f64 = 0.0;
                for (row_l) |lv| se += @exp(@as(f64, lv) - mx);
                nll_sum += mx + @log(se) - @as(f64, row_l[win[t + 1]]);
                nll_cnt += 1;
            }
        }
    }
    const tail = try eval_v7.summarizeLogitTailMetrics(alloc, stats_list, pos_list, post_pos);
    const nll = nll_sum / @as(f64, @floatFromInt(nll_cnt));
    const wall_s = @as(f64, @floatFromInt(t_start.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) * 1e-9;
    std.debug.print(
        "  [{s:<11}] bpw={d:.4} PPL={d:6.2} NLL={d:.4} MeanKLD={d:.5} MedKLD={d:.5} PostKLD={d:.5} Top1={d:6.2}% Top5={d:6.2}% ConfFlip={d:5.2}%({d}/{d}) HMFlip={d:5.2}%({d}/{d}) HPFlip={d:5.2}%({d}/{d}) qMw/s={d:.2} wall={d:.1}s\n",
        .{
            @tagName(arm),
            if (elems_tot > 0.0) bits_tot / elems_tot else 0.0,
            @exp(nll),
            nll,
            tail.mean_kl,
            tail.median_kl,
            tail.post_window_kl,
            tail.top1_pct,
            tail.top5_pct,
            tail.conf_flip_pct,
            tail.conf_flips,
            tail.conf_eligible,
            tail.hm_flip_pct,
            tail.hm_flips,
            tail.hm_eligible,
            tail.hp_flip_pct,
            tail.hp_flips,
            tail.hp_eligible,
            if (q_sec_tot > 0.0) (elems_tot * 1e-6) / q_sec_tot else 0.0,
            wall_s,
        },
    );
    return ev_logits;
}

fn loadTokenWindowsBin(alloc: std.mem.Allocator, io: std.Io, path: []const u8, n_windows: usize, seq_len: usize) ![][]u32 {
    const f = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const need_elems = n_windows * seq_len;
    const raw = try alloc.alloc(u8, need_elems * 4);
    defer alloc.free(raw);
    const n_read = try f.readPositionalAll(io, raw, 0);
    if (n_read != raw.len) return error.TruncatedTokenBin;
    const wins = try alloc.alloc([]u32, n_windows);
    var built: usize = 0;
    errdefer {
        for (wins[0..built]) |w| alloc.free(w);
        alloc.free(wins);
    }
    for (0..n_windows) |wi| {
        const w = try alloc.alloc(u32, seq_len);
        for (0..seq_len) |t| {
            const off = (wi * seq_len + t) * 4;
            w[t] = std.mem.readInt(u32, raw[off..][0..4], .little);
        }
        wins[wi] = w;
        built = wi + 1;
    }
    return wins;
}

pub fn runCli(alloc: std.mem.Allocator, io: std.Io, raw_args: []const []const u8) !void {
    const cfg = parseArgs(raw_args) catch |err| switch (err) {
        error.HelpShown => return,
        else => return err,
    };
    const v62_cid = try eval_v7.v62BaselineCidFor(cfg.v7_cid);
    var splits: glimmer.RealSplits = undefined;
    if (cfg.train_tokens_bin != null or cfg.eval_tokens_bin != null) {
        if (cfg.train_tokens_bin == null or cfg.eval_tokens_bin == null) return error.MissingPairedTokenBin;
        const tr = try loadTokenWindowsBin(alloc, io, cfg.train_tokens_bin.?, cfg.train_windows, cfg.seq_len);
        errdefer {
            for (tr) |w| alloc.free(w);
            alloc.free(tr);
        }
        const ev = try loadTokenWindowsBin(alloc, io, cfg.eval_tokens_bin.?, cfg.eval_windows, cfg.seq_len);
        splits = .{ .train_windows = tr, .eval_windows = ev };
        std.debug.print(
            "[CORPUS] tokens_bin train={s} ({d}x{d}) eval={s} ({d}x{d}) disjoint=external\n",
            .{ cfg.train_tokens_bin.?, cfg.train_windows, cfg.seq_len, cfg.eval_tokens_bin.?, cfg.eval_windows, cfg.seq_len },
        );
    } else {
        const tok_path = try std.fs.path.join(alloc, &.{ cfg.model_dir, "tokenizer.json" });
        defer alloc.free(tok_path);
        var tok = try tok_mod.BpeTokenizer.loadFromFile(alloc, tok_path);
        defer tok.deinit();
        splits = try glimmer.loadStratifiedRealSplits(alloc, io, cfg.corpus_path, &tok, cfg.train_windows, cfg.eval_windows, cfg.seq_len);
    }
    defer splits.deinit(alloc);
    var store = try glimmer.ShardStore.init(alloc, io, cfg.model_dir);
    defer store.deinit();
    const embed_raw = try store.getRaw("model.language_model.embed_tokens.weight");
    const final_norm = try store.loadNormF32(alloc, "model.language_model.norm.weight", true);
    defer alloc.free(final_norm);
    const lm_head_f32 = try loadF32Raw(alloc, try store.getRaw("lm_head.weight"), true);
    defer alloc.free(lm_head_f32);

    const metal_msl: ?[:0]u8 = if (builtin.os.tag == .macos) eval_v7.resolveGenericMetalMslPath(alloc, io) else null;
    defer if (metal_msl) |p| alloc.free(p);
    var metal_ctx_val = eval_v7.MetalV7Ctx{ .msl_path = if (metal_msl) |p| p else "" };
    const metal_ctx_ptr: ?*eval_v7.MetalV7Ctx = if (metal_msl != null) &metal_ctx_val else null;

    std.debug.print(
        "\n=== Qwen3.5-9B E2E EVAL (layers={d}/{d}, v7 cid={d} {s} vs v6.2 cid={d} {s}, damp={d}, H_in=blk128, accel_amx={}, metal={}) ===\n",
        .{ @min(NUM_LAYERS, cfg.max_layers), NUM_LAYERS, cfg.v7_cid, (try v7.codeSpecV7(cfg.v7_cid)).name, v62_cid, (try v6.codeSpec(v62_cid)).name, cfg.damp, builtin.os.tag == .macos, metal_msl != null },
    );

    const bf16_logits = try runOneArm(alloc, io, &store, embed_raw, final_norm, lm_head_f32, splits, cfg, v62_cid, .bf16, null, null);
    defer alloc.free(bf16_logits);
    if (cfg.bf16_check_only) return;

    if (!cfg.skip_v62) {
        const v62_logits = try runOneArm(alloc, io, &store, embed_raw, final_norm, lm_head_f32, splits, cfg, v62_cid, .v62_ptq, bf16_logits, metal_ctx_ptr);
        alloc.free(v62_logits);
    }
    const v7_logits = try runOneArm(alloc, io, &store, embed_raw, final_norm, lm_head_f32, splits, cfg, v62_cid, .v7_base_ptq, bf16_logits, metal_ctx_ptr);
    alloc.free(v7_logits);
}

test "gdnWindowForward matches 2-step hand-computed delta rule" {
    const t_len: usize = 2;
    const hd: usize = 2;
    // q_0=[0,1], k_0=[0,1], v_0=[2,-1] -> silu(1)=0.7310586, so k_0*q_0=1 -> y_0 = 0.5*silu(v_0).
    // At t=1: q_1=[0,1], k_1=[1,0], v_1=[1,3] -> S_1 keeps dim-1 memory and adds dim-0 update.
    const qkv = [_]f32{
        0.0, 1.0, 0.0, 1.0, 2.0, -1.0,
        0.0, 1.0, 1.0, 0.0, 1.0, 3.0,
    };
    const z = [_]f32{ 1.0, 1.0, 0.5, -0.5 };
    const a = [_]f32{ 0.0, 0.0 };
    const b = [_]f32{ 0.0, 0.0 };
    const conv_w = [_]f32{
        0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 1.0,
        0.0, 0.0, 0.0, 1.0,
    };
    const a_log = [_]f32{-100.0}; // exp(-exp(-100)*...) == 1.0
    const dt_bias = [_]f32{0.0};
    const norm_w = [_]f32{ 1.0, 1.0 };
    var scr: [t_len * 6]f32 = undefined;
    var state: [hd * hd]f32 = undefined;
    var out: [t_len * hd]f32 = undefined;
    gdnWindowForward(&qkv, &z, &a, &b, &conv_w, &a_log, &dt_bias, &norm_w, &scr, &state, t_len, 1, 1, hd, &out);
    for (out) |v| try std.testing.expect(std.math.isFinite(v));
    const v00 = silu(2.0);
    const v01 = silu(-1.0);
    const rms0 = @sqrt(0.5 * (v00 * v00 + v01 * v01) + 4.0 * RMS_EPS * @as(f32, @floatFromInt(hd)));
    const exp0 = (v00 / rms0) * silu(1.0);
    const exp1 = (v01 / rms0) * silu(1.0);
    try std.testing.expectApproxEqAbs(exp0, out[0], 1e-3);
    try std.testing.expectApproxEqAbs(exp1, out[1], 1e-3);
    // At t=1, q_1=[0,1] reads back the dim-1 memory (unchanged by orthogonal k_1=[1,0]).
    try std.testing.expect(out[2] > 0.0 and out[3] > 0.0); // silu(-0.5) < 0 * v01 < 0 -> positive!
}

test "fullAttnGatedWindow rotates only partial rot_dim" {
    const t_len: usize = 2;
    var qg: [t_len * N_Q * 2 * HEAD_DIM]f32 = @splat(0.0);
    var k: [t_len * N_KV * HEAD_DIM]f32 = @splat(0.0);
    var v: [t_len * N_KV * HEAD_DIM]f32 = @splat(0.0);
    for (0..t_len) |t| {
        for (0..N_Q) |h| {
            qg[(t * N_Q + h) * 2 * HEAD_DIM + 100] = 1.0;
            qg[(t * N_Q + h) * 2 * HEAD_DIM + HEAD_DIM + 100] = 0.0;
        }
        for (0..N_KV) |kh| {
            k[(t * N_KV + kh) * HEAD_DIM + 100] = 1.0;
            v[(t * N_KV + kh) * HEAD_DIM + 100] = 2.0;
        }
    }
    const qn: [HEAD_DIM]f32 = @splat(1.0);
    const kn: [HEAD_DIM]f32 = @splat(1.0);
    var qb: [t_len * Q_DIM]f32 = undefined;
    var kb: [t_len * KV_DIM]f32 = undefined;
    var gb: [t_len * Q_DIM]f32 = undefined;
    var out: [t_len * Q_DIM]f32 = undefined;
    fullAttnGatedWindow(&qg, &k, &v, &qn, &kn, &qb, &kb, &gb, t_len, ROT_DIM, ROPE_THETA, &out);
    // Tail dim 100 (> ROT_DIM=64) must remain unrotated and sigmoid(0)=0.5 -> out=1.0.
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), out[Q_DIM + 100], 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), qb[Q_DIM + 0], 1e-6);
}
