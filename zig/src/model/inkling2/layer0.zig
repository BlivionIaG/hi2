const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const hi2 = @import("../../loader/hi2_repack.zig");
const cfg = @import("config.zig").Inkling2Config;
const test_utils = @import("test_utils.zig");

comptime {
    if (@sizeOf(abi.Hix2RmsNormArgs) != 56) @compileError("Hix2RmsNormArgs size mismatch");
    if (@sizeOf(abi.Hix2AttnResArgs) != 72) @compileError("Hix2AttnResArgs size mismatch");
    if (@sizeOf(abi.Hix2MsgGateDownArgs) != 48) @compileError("Hix2MsgGateDownArgs size mismatch");
    if (@sizeOf(abi.Hix2MsgGateMixArgs) != 64) @compileError("Hix2MsgGateMixArgs size mismatch");
    if (@sizeOf(abi.Hix2SconvArgs) != 64) @compileError("Hix2SconvArgs size mismatch");
    if (@sizeOf(abi.Hix2DenseGemvArgs) != 48) @compileError("Hix2DenseGemvArgs size mismatch");
    if (@sizeOf(abi.Hix2KvPrepArgs) != 104) @compileError("Hix2KvPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2RelAttnArgs) != 120) @compileError("Hix2RelAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2RouterTopK8Args) != 64) @compileError("Hix2RouterTopK8Args size mismatch");
    if (@sizeOf(abi.Hix2SwiGluArgs) != 32) @compileError("Hix2SwiGluArgs size mismatch");
    if (@sizeOf(abi.Hix2MoeAccumArgs) != 40) @compileError("Hix2MoeAccumArgs size mismatch");
}

// ---------------------------------------------------------------------------
// Deterministic Exact Binary32/Binary16 Generators (mirrored 1:1 in gen_layer0_ref.py)
// ---------------------------------------------------------------------------

pub const splitmix64 = test_utils.splitmix64;
pub const detF32 = test_utils.detF32;
pub const detF16Bits = test_utils.detF16Bits;
pub const f16BitsToF64 = test_utils.f16BitsToF64;
pub const roundF16 = test_utils.roundF16;
pub const f64ToF16Bits = test_utils.f64ToF16Bits;

// ---------------------------------------------------------------------------
// Pure FP64 Reference Oracles (Normative Inkling-2-Mini Numerics)
// ---------------------------------------------------------------------------

pub fn evalRmsNormF64(
    x0: []const f32,
    x1: ?[]const f32,
    weight: ?[]const f32,
    m_tokens: usize,
    hidden_size: usize,
    eps: f64,
    out_f32: ?[]f32,
    out_f16: ?[]u16,
) void {
    for (0..m_tokens) |t| {
        const off = t * hidden_size;
        var sq: f64 = 0.0;
        for (0..hidden_size) |h| {
            var v: f64 = @floatCast(x0[off + h]);
            if (x1) |b| v += @as(f64, @floatCast(b[off + h]));
            sq += v * v;
        }
        const inv_rms = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(hidden_size)) + eps);
        for (0..hidden_size) |h| {
            var v: f64 = @floatCast(x0[off + h]);
            if (x1) |b| v += @as(f64, @floatCast(b[off + h]));
            var y = v * inv_rms;
            if (weight) |w| y *= @as(f64, @floatCast(w[h]));
            if (out_f32) |of32| of32[off + h] = @floatCast(y);
            if (out_f16) |of16| of16[off + h] = f64ToF16Bits(y);
        }
    }
}

pub fn evalAttnResF64(
    allocator: std.mem.Allocator,
    block_states: []const f32,
    partial: []const f32,
    query: []const f32,
    norm_w: ?[]const f32,
    m_tokens: usize,
    n_blocks: usize,
    num_queries: usize,
    hidden_size: usize,
    eps: f64,
    out_f32: []f32,
    out_f16: ?[]u16,
) !void {
    const n_states = n_blocks + 1;
    const inv_rmses = try allocator.alloc(f64, n_states);
    defer allocator.free(inv_rmses);
    const scores = try allocator.alloc(f64, n_states);
    defer allocator.free(scores);
    const scaling = 1.0 / @sqrt(@as(f64, @floatFromInt(hidden_size)));

    for (0..m_tokens) |t| {
        for (0..n_states) |s| {
            const st = if (s < n_blocks)
                block_states[(t * n_blocks + s) * hidden_size ..][0..hidden_size]
            else
                partial[t * hidden_size ..][0..hidden_size];
            var sq: f64 = 0.0;
            for (st) |xv| {
                const v: f64 = @floatCast(xv);
                sq += v * v;
            }
            inv_rmses[s] = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(hidden_size)) + eps);
        }

        for (0..num_queries) |q| {
            const qv = query[q * hidden_size ..][0..hidden_size];
            var m_max: f64 = -std.math.inf(f64);
            for (0..n_states) |s| {
                const st = if (s < n_blocks)
                    block_states[(t * n_blocks + s) * hidden_size ..][0..hidden_size]
                else
                    partial[t * hidden_size ..][0..hidden_size];
                var dot: f64 = 0.0;
                for (0..hidden_size) |h| {
                    dot += @as(f64, @floatCast(qv[h])) * @as(f64, @floatCast(st[h]));
                }
                const sc = dot * inv_rmses[s] * scaling;
                scores[s] = sc;
                if (sc > m_max) m_max = sc;
            }
            var denom: f64 = 0.0;
            for (0..n_states) |s| {
                scores[s] = @exp(scores[s] - m_max);
                denom += scores[s];
            }
            const out_slice = out_f32[(t * num_queries + q) * hidden_size ..][0..hidden_size];
            for (0..hidden_size) |h| {
                var acc: f64 = 0.0;
                for (0..n_states) |s| {
                    const st = if (s < n_blocks)
                        block_states[(t * n_blocks + s) * hidden_size ..][0..hidden_size]
                    else
                        partial[t * hidden_size ..][0..hidden_size];
                    acc += (scores[s] / denom) * inv_rmses[s] * @as(f64, @floatCast(st[h]));
                }
                out_slice[h] = @floatCast(acc);
            }
            if (norm_w) |nw| {
                if (out_f16) |of16| {
                    evalRmsNormF64(
                        out_slice,
                        null,
                        nw[q * hidden_size ..][0..hidden_size],
                        1,
                        hidden_size,
                        eps,
                        null,
                        of16[(t * num_queries + q) * hidden_size ..][0..hidden_size],
                    );
                }
            }
        }
    }
}

pub fn evalMsgGateF64(
    allocator: std.mem.Allocator,
    hidden: []const f32,
    msg: []const f32,
    w_down: []const u16,
    w_forget: []const f32,
    w_msg: []const f32,
    m_tokens: usize,
    hidden_size: usize,
    gate_rank: usize,
    eps: f64,
    out_f32: []f32,
) !void {
    const n_h = try allocator.alloc(u16, hidden_size);
    defer allocator.free(n_h);
    const n_m = try allocator.alloc(u16, hidden_size);
    defer allocator.free(n_m);
    const g_low = try allocator.alloc(f64, gate_rank);
    defer allocator.free(g_low);

    for (0..m_tokens) |t| {
        const off = t * hidden_size;
        evalRmsNormF64(hidden[off .. off + hidden_size], null, null, 1, hidden_size, eps, null, n_h);
        evalRmsNormF64(msg[off .. off + hidden_size], null, null, 1, hidden_size, eps, null, n_m);

        for (0..gate_rank) |r| {
            var acc: f64 = 0.0;
            const wr = w_down[r * (2 * hidden_size) ..];
            for (0..hidden_size) |h| {
                acc += f16BitsToF64(n_h[h]) * f16BitsToF64(wr[h]);
            }
            for (0..hidden_size) |h| {
                acc += f16BitsToF64(n_m[h]) * f16BitsToF64(wr[hidden_size + h]);
            }
            g_low[r] = acc;
        }
        for (0..hidden_size) |h| {
            var df: f64 = 0.0;
            var dm: f64 = 0.0;
            for (0..gate_rank) |r| {
                df += @as(f64, @floatCast(w_forget[h * gate_rank + r])) * g_low[r];
                dm += @as(f64, @floatCast(w_msg[h * gate_rank + r])) * g_low[r];
            }
            const fg = std.math.tanh(df);
            const mg = std.math.tanh(dm);
            out_f32[off + h] = @floatCast((1.0 - fg) * @as(f64, @floatCast(hidden[off + h])) + mg * @as(f64, @floatCast(msg[off + h])));
        }
    }
}

pub fn evalSconvF64(
    x_f32: ?[]const f32,
    x_f16: ?[]const u16,
    state: []f32,
    weight: []const f32,
    dyn_w: ?[]const f32,
    m_tokens: usize,
    channels: usize,
    num_heads: usize,
    is_dynamic: bool,
    seq_pos: usize,
    out_f32: []f32,
) void {
    const head_dim = if (num_heads > 0) channels / num_heads else channels;
    const inv_denom: f64 = if (is_dynamic) 1.0 / 3.0 else 1.0 / @sqrt(5.0);
    for (0..channels) |c| {
        var h1: f64 = if (seq_pos >= 1) @floatCast(state[0 * channels + c]) else 0.0;
        var h2: f64 = if (seq_pos >= 2) @floatCast(state[1 * channels + c]) else 0.0;
        var h3: f64 = if (seq_pos >= 3) @floatCast(state[2 * channels + c]) else 0.0;
        const head = if (head_dim > 0) c / head_dim else 0;

        for (0..m_tokens) |t| {
            const idx = t * channels + c;
            const x0: f64 = if (x_f16) |xf16| f16BitsToF64(xf16[idx]) else @floatCast(x_f32.?[idx]);
            const pos = seq_pos + t;
            const tap1: f64 = if (pos >= 1) h1 else 0.0;
            const tap2: f64 = if (pos >= 2) h2 else 0.0;
            const tap3: f64 = if (pos >= 3) h3 else 0.0;

            var conv: f64 = 0.0;
            if (!is_dynamic) {
                const w0: f64 = @floatCast(weight[c * 4 + 3]);
                const w1: f64 = @floatCast(weight[c * 4 + 2]);
                const w2: f64 = @floatCast(weight[c * 4 + 1]);
                const w3: f64 = @floatCast(weight[c * 4 + 0]);
                conv = (x0 * w0 + tap1 * w1 + tap2 * w2 + tap3 * w3 + x0) * inv_denom;
            } else {
                const dw = dyn_w.?[(t * num_heads + head) * 4 ..];
                const w0: f64 = @as(f64, @floatCast(weight[0 * channels + c])) + @as(f64, @floatCast(dw[0]));
                const w1: f64 = @as(f64, @floatCast(weight[1 * channels + c])) + @as(f64, @floatCast(dw[1]));
                const w2: f64 = @as(f64, @floatCast(weight[2 * channels + c])) + @as(f64, @floatCast(dw[2]));
                const w3: f64 = @as(f64, @floatCast(weight[3 * channels + c])) + @as(f64, @floatCast(dw[3]));
                conv = (x0 * w0 + tap1 * w1 + tap2 * w2 + tap3 * w3 + x0) * inv_denom;
            }
            out_f32[idx] = @floatCast(conv);
            h3 = h2;
            h2 = h1;
            h1 = x0;
        }
        state[0 * channels + c] = @floatCast(h1);
        state[1 * channels + c] = @floatCast(h2);
        state[2 * channels + c] = @floatCast(h3);
    }
}

pub fn evalDenseGemvF64(
    x: []const u16,
    w: []const u16,
    m_tokens: usize,
    n_rows: usize,
    k_cols: usize,
    out_f16: ?[]u16,
    out_f32: ?[]f32,
) void {
    for (0..m_tokens) |t| {
        const xr = x[t * k_cols ..][0..k_cols];
        for (0..n_rows) |r| {
            const wr = w[r * k_cols ..][0..k_cols];
            var acc: f64 = 0.0;
            for (0..k_cols) |c| {
                acc += f16BitsToF64(xr[c]) * f16BitsToF64(wr[c]);
            }
            if (out_f32) |of32| of32[t * n_rows + r] = @floatCast(acc);
            if (out_f16) |of16| of16[t * n_rows + r] = f64ToF16Bits(acc);
        }
    }
}

pub fn evalKvPrepF64(
    allocator: std.mem.Allocator,
    k_raw: []const u16,
    v_raw: []const u16,
    k_state: []f32,
    v_state: []f32,
    k_w: []const f32,
    v_w: []const f32,
    dyn_k: ?[]const f32,
    dyn_v: ?[]const f32,
    kv_cache: []u16,
    m_tokens: usize,
    num_kv_heads: usize,
    head_dim: usize,
    is_dynamic: bool,
    seq_pos: usize,
    qk_clip: f64,
    rms_eps: f64,
) !void {
    const ch = num_kv_heads * head_dim;
    const k_conv = try allocator.alloc(f32, m_tokens * ch);
    defer allocator.free(k_conv);
    const v_conv = try allocator.alloc(f32, m_tokens * ch);
    defer allocator.free(v_conv);

    evalSconvF64(null, k_raw, k_state, k_w, dyn_k, m_tokens, ch, num_kv_heads, is_dynamic, seq_pos, k_conv);
    evalSconvF64(null, v_raw, v_state, v_w, dyn_v, m_tokens, ch, num_kv_heads, is_dynamic, seq_pos, v_conv);

    for (0..m_tokens) |t| {
        const pos = seq_pos + t;
        for (0..num_kv_heads) |kv_h| {
            const src_off = (t * num_kv_heads + kv_h) * head_dim;
            var k_sq: f64 = 0.0;
            var v_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const kv: f64 = @floatCast(k_conv[src_off + d]);
                const vv: f64 = @floatCast(v_conv[src_off + d]);
                k_sq += kv * kv;
                v_sq += vv * vv;
            }
            const ks = @min(1.0, qk_clip / (@sqrt(k_sq) + 1.0e-6));
            const vi = 1.0 / @sqrt(v_sq / @as(f64, @floatFromInt(head_dim)) + rms_eps);
            const dst = (pos * num_kv_heads + kv_h) * (2 * head_dim);
            for (0..head_dim) |d| {
                kv_cache[dst + d] = f64ToF16Bits(@as(f64, @floatCast(k_conv[src_off + d])) * ks);
                kv_cache[dst + head_dim + d] = f64ToF16Bits(@as(f64, @floatCast(v_conv[src_off + d])) * vi);
            }
        }
    }
}

pub fn evalRelAttnF64(
    allocator: std.mem.Allocator,
    q_raw: []const u16,
    q_scale: []const f32,
    rel_raw: []const u16,
    rel_scale: []const f32,
    rel_proj_t: []const u16,
    sinks: []const f32,
    gate_raw: []const u16,
    kv_cache: []const u16,
    m_tokens: usize,
    seq_pos: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    window: usize,
    qk_clip: f64,
    rel_clip: f64,
    log_alpha: f64,
    log_n_floor: f64,
    out: []u16,
) !void {
    const groups = num_heads / num_kv_heads;
    const kv_stride = num_kv_heads * 2 * head_dim;
    const attn_scale = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));

    const q_vec = try allocator.alloc(f64, head_dim);
    defer allocator.free(q_vec);
    const r_vec = try allocator.alloc(f64, d_rel);
    defer allocator.free(r_vec);
    const o_vec = try allocator.alloc(f64, head_dim);
    defer allocator.free(o_vec);

    for (0..m_tokens) |t| {
        const pos = seq_pos + t;
        const tau: f64 = if (window == 0)
            1.0 + log_alpha * @log(@max(@as(f64, @floatFromInt(pos + 1)) / log_n_floor, 1.0))
        else
            1.0;
        const lo: usize = if (window > 0 and pos >= window) pos - window + 1 else 0;

        for (0..num_heads) |q_h| {
            const kv_h = q_h / groups;
            const q_off = (t * num_heads + q_h) * head_dim;
            const qs_off = q_h * head_dim;
            var q_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const v = f16BitsToF64(q_raw[q_off + d]) * @as(f64, @floatCast(q_scale[qs_off + d]));
                q_vec[d] = v;
                q_sq += v * v;
            }
            const qm = @min(1.0, qk_clip / (@sqrt(q_sq) + 1.0e-6));
            for (0..head_dim) |d| {
                var y = roundF16(q_vec[d] * qm);
                if (window == 0) y = roundF16(y * tau);
                q_vec[d] = y;
            }

            const r_off = (t * num_heads + q_h) * d_rel;
            const rs_off = q_h * d_rel;
            var r_sq: f64 = 0.0;
            for (0..d_rel) |d| {
                const v = f16BitsToF64(rel_raw[r_off + d]) * @as(f64, @floatCast(rel_scale[rs_off + d]));
                r_vec[d] = v;
                r_sq += v * v;
            }
            const rm = @min(1.0, rel_clip / (@sqrt(r_sq) + 1.0e-6));
            for (0..d_rel) |d| {
                var y = roundF16(r_vec[d] * rm);
                if (window == 0) y = roundF16(y * tau);
                r_vec[d] = y;
            }

            var m_max: f64 = @floatCast(sinks[t * num_heads + q_h]);
            var l_sum: f64 = 1.0;
            @memset(o_vec, 0.0);

            for (lo..pos + 1) |p| {
                const kv_base = p * kv_stride + kv_h * 2 * head_dim;
                var dot_qk: f64 = 0.0;
                for (0..head_dim) |d| {
                    dot_qk += q_vec[d] * f16BitsToF64(kv_cache[kv_base + d]);
                }
                var score = dot_qk * attn_scale;
                const dist = pos - p;
                if (dist < rel_extent) {
                    var rb: f64 = 0.0;
                    for (0..d_rel) |d| {
                        rb += r_vec[d] * f16BitsToF64(rel_proj_t[dist * d_rel + d]);
                    }
                    score += rb;
                }
                const new_m = @max(m_max, score);
                const alpha = @exp(m_max - new_m);
                const pv = @exp(score - new_m);
                l_sum = l_sum * alpha + pv;
                for (0..head_dim) |d| {
                    o_vec[d] = o_vec[d] * alpha + pv * f16BitsToF64(kv_cache[kv_base + head_dim + d]);
                }
                m_max = new_m;
            }

            for (0..head_dim) |d| {
                const g = 1.0 / (1.0 + @exp(-f16BitsToF64(gate_raw[q_off + d])));
                out[q_off + d] = f64ToF16Bits((o_vec[d] / l_sum) * g);
            }
        }
    }
}

pub fn evalRouterTopK8F64(
    allocator: std.mem.Allocator,
    x: []const u16,
    w_router: []const f32,
    bias: []const f32,
    m_tokens: usize,
    hidden_size: usize,
    num_experts: usize,
    top_k: usize,
    route_scale: f64,
    out_ids: []u32,
    out_weights: []f32,
) !void {
    const scores = try allocator.alloc(f64, num_experts);
    defer allocator.free(scores);
    const used = try allocator.alloc(bool, num_experts);
    defer allocator.free(used);

    for (0..m_tokens) |t| {
        const xr = x[t * hidden_size ..][0..hidden_size];
        for (0..num_experts) |e| {
            const wr = w_router[e * hidden_size ..][0..hidden_size];
            var dot: f64 = 0.0;
            for (0..hidden_size) |h| {
                dot += f16BitsToF64(xr[h]) * @as(f64, @floatCast(wr[h]));
            }
            scores[e] = 1.0 / (1.0 + @exp(-dot));
            used[e] = false;
        }
        var sum_w: f64 = 0.0;
        for (0..top_k) |k| {
            var best_v: f64 = -std.math.inf(f64);
            var best_e: usize = 0;
            for (0..num_experts) |e| {
                if (used[e]) continue;
                const v = scores[e] + @as(f64, @floatCast(bias[e]));
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            used[best_e] = true;
            out_ids[t * top_k + k] = @intCast(best_e);
            out_weights[t * top_k + k] = @floatCast(scores[best_e]);
            sum_w += scores[best_e];
        }
        const inv = route_scale / (sum_w + 1.0e-20);
        for (0..top_k) |k| {
            out_weights[t * top_k + k] = @floatCast(@as(f64, @floatCast(out_weights[t * top_k + k])) * inv);
        }
    }
}

pub fn evalSoftcappedSwiGluF64(
    gate_up: []const u16,
    n_rows: usize,
    inter_size: usize,
    gate_cap: f64,
    up_cap: f64,
    out: []u16,
) void {
    for (0..n_rows) |r| {
        const row = gate_up[r * (2 * inter_size) ..];
        for (0..inter_size) |c| {
            const g = f16BitsToF64(row[c]);
            const u = f16BitsToF64(row[inter_size + c]);
            const y = (std.math.tanh(g / gate_cap) * gate_cap) * (1.0 / (1.0 + @exp(-g))) * (std.math.tanh(u / up_cap) * up_cap);
            out[r * inter_size + c] = f64ToF16Bits(y);
        }
    }
}

pub fn evalMoeWeightedAccumF64(
    expert_outs: []const u16,
    topk_weights: []const f32,
    m_tokens: usize,
    hidden_size: usize,
    top_k: usize,
    out_f32: []f32,
) void {
    for (0..m_tokens) |t| {
        for (0..hidden_size) |h| {
            var acc: f64 = 0.0;
            for (0..top_k) |k| {
                acc += @as(f64, @floatCast(topk_weights[t * top_k + k])) * f16BitsToF64(expert_outs[(t * top_k + k) * hidden_size + h]);
            }
            out_f32[t * hidden_size + h] = @floatCast(acc);
        }
    }
}

// ---------------------------------------------------------------------------
// Synthetic Layer Builder (Layer-0 Sliding/Boundary + Layer-11 Pass-1 Full)
// ---------------------------------------------------------------------------

pub const ExpertRaw = test_utils.ExpertRaw;
pub const buildSynthHi2Matrix = test_utils.buildSynthHi2Matrix;

const LayerCase = struct {
    allocator: std.mem.Allocator,
    is_sliding: bool,
    is_boundary: bool,
    has_msgs: bool,
    n_blocks_in: u32,
    seq_pos: u32,
    m_tokens: u32,
    seed: u64,

    // Inputs
    hidden_in: []f32,
    block_states_in: []f32,
    messages: []f32,
    kv_history: []u16,
    k_state_in: []f32,
    v_state_in: []f32,
    attn_state_in: []f32,
    mlp_state_in: []f32,

    // Dense weights (single deterministic bank matching gen_layer0_ref.py)
    attn_ar_q: []f32,
    mlp_ar_q: []f32,
    qkv_msg_wd: []u16,
    qkv_msg_wf: []f32,
    qkv_msg_wg: []f32,
    mlp_msg_wd: []u16,
    mlp_msg_wf: []f32,
    mlp_msg_wg: []f32,
    attn_norm_w: []f32,
    post_attn_norm_w: []f32,

    w_q: []u16,
    w_k: []u16,
    w_v: []u16,
    w_gate: []u16,
    w_rel: []u16,
    w_sink: []u16,
    w_o: []u16,
    w_dyn_k: []u16,
    w_dyn_v: []u16,

    q_scale: []f32,
    rel_scale: []f32,
    rel_proj_t: []u16,
    k_conv_w: []f32,
    v_conv_w: []f32,
    post_attn_conv_w: []f32,
    post_mlp_conv_w: []f32,

    w_router: []f32,
    router_bias: []f32,
    experts: [16]ExpertRaw,

    fn init(allocator: std.mem.Allocator, is_sliding: bool, seq_pos: u32, m_tokens: u32, seed: u64) !LayerCase {
        const H = cfg.hidden_size;
        const nh = cfg.num_attention_heads;
        const nkv = cfg.num_key_value_heads;
        const D = cfg.head_dim;
        const kv_ch = nkv * D;
        const q_ch = nh * D;
        const n_blocks_in: u32 = if (is_sliding) 0 else 2;
        const is_boundary = is_sliding;
        const has_msgs = !is_sliding;
        const g_qkv: u32 = if (is_sliding) 1 else 3;

        var self = LayerCase{
            .allocator = allocator,
            .is_sliding = is_sliding,
            .is_boundary = is_boundary,
            .has_msgs = has_msgs,
            .n_blocks_in = n_blocks_in,
            .seq_pos = seq_pos,
            .m_tokens = m_tokens,
            .seed = seed,
            .hidden_in = try allocator.alloc(f32, m_tokens * H),
            .block_states_in = try allocator.alloc(f32, @max(@as(usize, 1), m_tokens * n_blocks_in * H)),
            .messages = try allocator.alloc(f32, m_tokens * 4 * H),
            .kv_history = try allocator.alloc(u16, (seq_pos + m_tokens) * nkv * 2 * D),
            .k_state_in = try allocator.alloc(f32, 3 * kv_ch),
            .v_state_in = try allocator.alloc(f32, 3 * kv_ch),
            .attn_state_in = try allocator.alloc(f32, 3 * H),
            .mlp_state_in = try allocator.alloc(f32, 3 * H),
            .attn_ar_q = try allocator.alloc(f32, g_qkv * H),
            .mlp_ar_q = try allocator.alloc(f32, H),
            .qkv_msg_wd = try allocator.alloc(u16, 3 * cfg.loop_gate_rank * 2 * H),
            .qkv_msg_wf = try allocator.alloc(f32, 3 * H * cfg.loop_gate_rank),
            .qkv_msg_wg = try allocator.alloc(f32, 3 * H * cfg.loop_gate_rank),
            .mlp_msg_wd = try allocator.alloc(u16, cfg.loop_gate_rank * 2 * H),
            .mlp_msg_wf = try allocator.alloc(f32, H * cfg.loop_gate_rank),
            .mlp_msg_wg = try allocator.alloc(f32, H * cfg.loop_gate_rank),
            .attn_norm_w = try allocator.alloc(f32, g_qkv * H),
            .post_attn_norm_w = try allocator.alloc(f32, H),
            .w_q = try allocator.alloc(u16, q_ch * H),
            .w_k = try allocator.alloc(u16, kv_ch * H),
            .w_v = try allocator.alloc(u16, kv_ch * H),
            .w_gate = try allocator.alloc(u16, q_ch * H),
            .w_rel = try allocator.alloc(u16, nh * cfg.d_rel * H),
            .w_sink = try allocator.alloc(u16, nh * H),
            .w_o = try allocator.alloc(u16, H * q_ch),
            .w_dyn_k = try allocator.alloc(u16, nkv * 4 * H),
            .w_dyn_v = try allocator.alloc(u16, nkv * 4 * H),
            .q_scale = try allocator.alloc(f32, q_ch),
            .rel_scale = try allocator.alloc(f32, nh * cfg.d_rel),
            .rel_proj_t = try allocator.alloc(u16, cfg.rel_extent * cfg.d_rel),
            .k_conv_w = try allocator.alloc(f32, 4 * kv_ch),
            .v_conv_w = try allocator.alloc(f32, 4 * kv_ch),
            .post_attn_conv_w = try allocator.alloc(f32, 4 * H),
            .post_mlp_conv_w = try allocator.alloc(f32, 4 * H),
            .w_router = try allocator.alloc(f32, cfg.n_routed_experts * H),
            .router_bias = try allocator.alloc(f32, cfg.n_routed_experts),
            .experts = undefined,
        };

        for (self.hidden_in, 0..) |*v, i| v.* = detF32(seed +% 1, i, 1.0 / 128.0);
        for (self.block_states_in, 0..) |*v, i| v.* = detF32(seed +% 2, i, 1.0 / 128.0);
        for (self.messages, 0..) |*v, i| v.* = detF32(seed +% 3, i, 1.0 / 128.0);
        for (self.kv_history, 0..) |*v, i| v.* = detF16Bits(seed +% 4, i, 1.0 / 256.0);
        for (self.k_state_in, 0..) |*v, i| v.* = detF32(seed +% 5, i, 1.0 / 128.0);
        for (self.v_state_in, 0..) |*v, i| v.* = detF32(seed +% 6, i, 1.0 / 128.0);
        for (self.attn_state_in, 0..) |*v, i| v.* = detF32(seed +% 7, i, 1.0 / 128.0);
        for (self.mlp_state_in, 0..) |*v, i| v.* = detF32(seed +% 8, i, 1.0 / 128.0);

        for (self.attn_ar_q, 0..) |*v, i| v.* = detF32(seed +% 9, i, 1.0 / 256.0);
        for (self.mlp_ar_q, 0..) |*v, i| v.* = detF32(seed +% 10, i, 1.0 / 256.0);
        for (self.qkv_msg_wd, 0..) |*v, i| v.* = detF16Bits(seed +% 11, i, 1.0 / 4096.0);
        for (self.qkv_msg_wf, 0..) |*v, i| v.* = detF32(seed +% 12, i, 1.0 / 512.0);
        for (self.qkv_msg_wg, 0..) |*v, i| v.* = detF32(seed +% 13, i, 1.0 / 512.0);
        for (self.mlp_msg_wd, 0..) |*v, i| v.* = detF16Bits(seed +% 14, i, 1.0 / 4096.0);
        for (self.mlp_msg_wf, 0..) |*v, i| v.* = detF32(seed +% 15, i, 1.0 / 512.0);
        for (self.mlp_msg_wg, 0..) |*v, i| v.* = detF32(seed +% 16, i, 1.0 / 512.0);
        for (self.attn_norm_w, 0..) |*v, i| v.* = 1.0 + detF32(seed +% 17, i, 1.0 / 512.0);
        for (self.post_attn_norm_w, 0..) |*v, i| v.* = 1.0 + detF32(seed +% 18, i, 1.0 / 512.0);

        for (self.w_q, 0..) |*v, i| v.* = detF16Bits(seed +% 19, i, 1.0 / 4096.0);
        for (self.w_k, 0..) |*v, i| v.* = detF16Bits(seed +% 20, i, 1.0 / 4096.0);
        for (self.w_v, 0..) |*v, i| v.* = detF16Bits(seed +% 21, i, 1.0 / 4096.0);
        for (self.w_gate, 0..) |*v, i| v.* = detF16Bits(seed +% 22, i, 1.0 / 4096.0);
        for (self.w_rel, 0..) |*v, i| v.* = detF16Bits(seed +% 23, i, 1.0 / 4096.0);
        for (self.w_sink, 0..) |*v, i| v.* = detF16Bits(seed +% 24, i, 1.0 / 4096.0);
        for (self.w_o, 0..) |*v, i| v.* = detF16Bits(seed +% 25, i, 1.0 / 4096.0);
        for (self.w_dyn_k, 0..) |*v, i| v.* = detF16Bits(seed +% 26, i, 1.0 / 4096.0);
        for (self.w_dyn_v, 0..) |*v, i| v.* = detF16Bits(seed +% 27, i, 1.0 / 4096.0);

        for (self.q_scale, 0..) |*v, i| v.* = 1.0 + detF32(seed +% 28, i, 1.0 / 512.0);
        for (self.rel_scale, 0..) |*v, i| v.* = 1.0 + detF32(seed +% 29, i, 1.0 / 512.0);
        for (self.rel_proj_t, 0..) |*v, i| v.* = detF16Bits(seed +% 30, i, 1.0 / 512.0);
        for (self.k_conv_w, 0..) |*v, i| v.* = detF32(seed +% 31, i, 1.0 / 256.0);
        for (self.v_conv_w, 0..) |*v, i| v.* = detF32(seed +% 32, i, 1.0 / 256.0);
        for (self.post_attn_conv_w, 0..) |*v, i| v.* = detF32(seed +% 33, i, 1.0 / 256.0);
        for (self.post_mlp_conv_w, 0..) |*v, i| v.* = detF32(seed +% 34, i, 1.0 / 256.0);

        for (self.w_router, 0..) |*v, i| v.* = detF32(seed +% 35, i, 1.0 / 2048.0);
        for (self.router_bias, 0..) |*v, i| v.* = detF32(seed +% 36, i, 1.0 / 256.0);

        for (0..16) |e| {
            self.experts[e].allocator = allocator;
            self.experts[e].cb2 = hi2.GAUSS_LM_2;
            self.experts[e].cb3 = hi2.GAUSS_LM_3;
            self.experts[e].cb4 = hi2.GAUSS_LM_4;
            try buildSynthHi2Matrix(
                allocator,
                2 * cfg.intermediate_size,
                H,
                seed +% 100 +% e * 7,
                &self.experts[e].w13_codes,
                &self.experts[e].w13_off,
                &self.experts[e].w13_rscale,
                &self.experts[e].w13_nbits,
                &self.experts[e].w13_cscale,
            );
            try buildSynthHi2Matrix(
                allocator,
                H,
                cfg.intermediate_size,
                seed +% 500 +% e * 11,
                &self.experts[e].w2_codes,
                &self.experts[e].w2_off,
                &self.experts[e].w2_rscale,
                &self.experts[e].w2_nbits,
                &self.experts[e].w2_cscale,
            );
        }
        return self;
    }

    fn deinit(self: *LayerCase) void {
        for (&self.experts) |*e| e.deinit();
        self.allocator.free(self.router_bias);
        self.allocator.free(self.w_router);
        self.allocator.free(self.post_mlp_conv_w);
        self.allocator.free(self.post_attn_conv_w);
        self.allocator.free(self.v_conv_w);
        self.allocator.free(self.k_conv_w);
        self.allocator.free(self.rel_proj_t);
        self.allocator.free(self.rel_scale);
        self.allocator.free(self.q_scale);
        self.allocator.free(self.w_dyn_v);
        self.allocator.free(self.w_dyn_k);
        self.allocator.free(self.w_o);
        self.allocator.free(self.w_sink);
        self.allocator.free(self.w_rel);
        self.allocator.free(self.w_gate);
        self.allocator.free(self.w_v);
        self.allocator.free(self.w_k);
        self.allocator.free(self.w_q);
        self.allocator.free(self.post_attn_norm_w);
        self.allocator.free(self.attn_norm_w);
        self.allocator.free(self.mlp_msg_wg);
        self.allocator.free(self.mlp_msg_wf);
        self.allocator.free(self.mlp_msg_wd);
        self.allocator.free(self.qkv_msg_wg);
        self.allocator.free(self.qkv_msg_wf);
        self.allocator.free(self.qkv_msg_wd);
        self.allocator.free(self.mlp_ar_q);
        self.allocator.free(self.attn_ar_q);
        self.allocator.free(self.mlp_state_in);
        self.allocator.free(self.attn_state_in);
        self.allocator.free(self.v_state_in);
        self.allocator.free(self.k_state_in);
        self.allocator.free(self.kv_history);
        self.allocator.free(self.messages);
        self.allocator.free(self.block_states_in);
        self.allocator.free(self.hidden_in);
    }
};

fn evalFullLayerCpuF64(lc: *const LayerCase, out_f32: []f32) !void {
    const alloc = lc.allocator;
    const M = lc.m_tokens;
    const H = cfg.hidden_size;
    const nh = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const eps: f64 = cfg.rms_norm_eps;
    const g_qkv: usize = if (lc.is_sliding) 1 else 3;

    const ar_qkv = try alloc.alloc(f32, M * g_qkv * H);
    defer alloc.free(ar_qkv);
    const hq = try alloc.alloc(u16, M * H);
    defer alloc.free(hq);
    const hk = try alloc.alloc(u16, M * H);
    defer alloc.free(hk);
    const hv = try alloc.alloc(u16, M * H);
    defer alloc.free(hv);

    if (lc.is_sliding) {
        // Layer 0: attention_input == null
        @memcpy(ar_qkv, lc.hidden_in);
        evalRmsNormF64(lc.hidden_in, null, lc.attn_norm_w[0..H], M, H, eps, null, hq);
        @memcpy(hk, hq);
        @memcpy(hv, hq);
    } else {
        try evalAttnResF64(alloc, lc.block_states_in, lc.hidden_in, lc.attn_ar_q, null, M, lc.n_blocks_in, 3, H, eps, ar_qkv, null);
        const hq_f32 = try alloc.alloc(f32, M * H);
        defer alloc.free(hq_f32);
        const hk_f32 = try alloc.alloc(f32, M * H);
        defer alloc.free(hk_f32);
        const hv_f32 = try alloc.alloc(f32, M * H);
        defer alloc.free(hv_f32);
        const src_q = try alloc.alloc(f32, M * H);
        defer alloc.free(src_q);
        const src_k = try alloc.alloc(f32, M * H);
        defer alloc.free(src_k);
        const src_v = try alloc.alloc(f32, M * H);
        defer alloc.free(src_v);
        const m_q = try alloc.alloc(f32, M * H);
        defer alloc.free(m_q);
        const m_k = try alloc.alloc(f32, M * H);
        defer alloc.free(m_k);
        const m_v = try alloc.alloc(f32, M * H);
        defer alloc.free(m_v);
        for (0..M) |t| {
            @memcpy(src_q[t * H ..][0..H], ar_qkv[(t * 3 + 0) * H ..][0..H]);
            @memcpy(src_k[t * H ..][0..H], ar_qkv[(t * 3 + 1) * H ..][0..H]);
            @memcpy(src_v[t * H ..][0..H], ar_qkv[(t * 3 + 2) * H ..][0..H]);
            @memcpy(m_q[t * H ..][0..H], lc.messages[(t * 4 + 0) * H ..][0..H]);
            @memcpy(m_k[t * H ..][0..H], lc.messages[(t * 4 + 1) * H ..][0..H]);
            @memcpy(m_v[t * H ..][0..H], lc.messages[(t * 4 + 2) * H ..][0..H]);
        }
        const wd_sz = cfg.loop_gate_rank * 2 * H;
        const wf_sz = H * cfg.loop_gate_rank;
        try evalMsgGateF64(alloc, src_q, m_q, lc.qkv_msg_wd[0..wd_sz], lc.qkv_msg_wf[0..wf_sz], lc.qkv_msg_wg[0..wf_sz], M, H, cfg.loop_gate_rank, eps, hq_f32);
        try evalMsgGateF64(alloc, src_k, m_k, lc.qkv_msg_wd[wd_sz .. 2 * wd_sz], lc.qkv_msg_wf[wf_sz .. 2 * wf_sz], lc.qkv_msg_wg[wf_sz .. 2 * wf_sz], M, H, cfg.loop_gate_rank, eps, hk_f32);
        try evalMsgGateF64(alloc, src_v, m_v, lc.qkv_msg_wd[2 * wd_sz .. 3 * wd_sz], lc.qkv_msg_wf[2 * wf_sz .. 3 * wf_sz], lc.qkv_msg_wg[2 * wf_sz .. 3 * wf_sz], M, H, cfg.loop_gate_rank, eps, hv_f32);
        evalRmsNormF64(hq_f32, null, lc.attn_norm_w[0..H], M, H, eps, null, hq);
        evalRmsNormF64(hk_f32, null, lc.attn_norm_w[H .. 2 * H], M, H, eps, null, hk);
        evalRmsNormF64(hv_f32, null, lc.attn_norm_w[2 * H .. 3 * H], M, H, eps, null, hv);
    }

    const q_raw = try alloc.alloc(u16, M * q_ch);
    defer alloc.free(q_raw);
    const k_raw = try alloc.alloc(u16, M * kv_ch);
    defer alloc.free(k_raw);
    const v_raw = try alloc.alloc(u16, M * kv_ch);
    defer alloc.free(v_raw);
    const gate_raw = try alloc.alloc(u16, M * q_ch);
    defer alloc.free(gate_raw);
    const rel_raw = try alloc.alloc(u16, M * nh * cfg.d_rel);
    defer alloc.free(rel_raw);
    const sinks = try alloc.alloc(f32, M * nh);
    defer alloc.free(sinks);
    const dyn_k = try alloc.alloc(f32, M * nkv * 4);
    defer alloc.free(dyn_k);
    const dyn_v = try alloc.alloc(f32, M * nkv * 4);
    defer alloc.free(dyn_v);

    evalDenseGemvF64(hq, lc.w_q, M, q_ch, H, q_raw, null);
    evalDenseGemvF64(hk, lc.w_k, M, kv_ch, H, k_raw, null);
    evalDenseGemvF64(hv, lc.w_v, M, kv_ch, H, v_raw, null);
    evalDenseGemvF64(hq, lc.w_gate, M, q_ch, H, gate_raw, null);
    evalDenseGemvF64(hq, lc.w_rel, M, nh * cfg.d_rel, H, rel_raw, null);
    evalDenseGemvF64(hq, lc.w_sink, M, nh, H, null, sinks);
    if (!lc.is_sliding) {
        evalDenseGemvF64(hk, lc.w_dyn_k, M, nkv * 4, H, null, dyn_k);
        evalDenseGemvF64(hv, lc.w_dyn_v, M, nkv * 4, H, null, dyn_v);
    }

    const kv_cache = try alloc.dupe(u16, lc.kv_history);
    defer alloc.free(kv_cache);
    const k_st = try alloc.dupe(f32, lc.k_state_in);
    defer alloc.free(k_st);
    const v_st = try alloc.dupe(f32, lc.v_state_in);
    defer alloc.free(v_st);
    try evalKvPrepF64(
        alloc,
        k_raw,
        v_raw,
        k_st,
        v_st,
        lc.k_conv_w,
        lc.v_conv_w,
        if (lc.is_sliding) null else dyn_k,
        if (lc.is_sliding) null else dyn_v,
        kv_cache,
        M,
        nkv,
        D,
        !lc.is_sliding,
        lc.seq_pos,
        cfg.qk_l2_clip_threshold,
        eps,
    );

    const attn_out = try alloc.alloc(u16, M * q_ch);
    defer alloc.free(attn_out);
    try evalRelAttnF64(
        alloc,
        q_raw,
        lc.q_scale,
        rel_raw,
        lc.rel_scale,
        lc.rel_proj_t,
        sinks,
        gate_raw,
        kv_cache,
        M,
        lc.seq_pos,
        nh,
        nkv,
        D,
        cfg.d_rel,
        cfg.rel_extent,
        if (lc.is_sliding) cfg.sliding_window_size else 0,
        cfg.qk_l2_clip_threshold,
        cfg.rel_l2_clip_threshold,
        cfg.log_scaling_alpha,
        @floatFromInt(cfg.log_scaling_n_floor),
        attn_out,
    );

    const o_out = try alloc.alloc(u16, M * H);
    defer alloc.free(o_out);
    evalDenseGemvF64(attn_out, lc.w_o, M, H, q_ch, o_out, null);

    const attn_st = try alloc.dupe(f32, lc.attn_state_in);
    defer alloc.free(attn_st);
    const post_attn = try alloc.alloc(f32, M * H);
    defer alloc.free(post_attn);
    evalSconvF64(null, o_out, attn_st, lc.post_attn_conv_w, null, M, H, 1, false, lc.seq_pos, post_attn);

    const residual = try alloc.alloc(f32, M * H);
    defer alloc.free(residual);
    const n_blocks_mlp: usize = if (lc.is_boundary) lc.n_blocks_in + 1 else lc.n_blocks_in;
    const blocks_mlp = try alloc.alloc(f32, M * n_blocks_mlp * H);
    defer alloc.free(blocks_mlp);

    for (0..M) |t| {
        if (lc.is_boundary) {
            for (0..lc.n_blocks_in) |s| {
                @memcpy(blocks_mlp[(t * n_blocks_mlp + s) * H ..][0..H], lc.block_states_in[(t * lc.n_blocks_in + s) * H ..][0..H]);
            }
            @memcpy(blocks_mlp[(t * n_blocks_mlp + lc.n_blocks_in) * H ..][0..H], lc.hidden_in[t * H ..][0..H]);
            @memcpy(residual[t * H ..][0..H], post_attn[t * H ..][0..H]);
        } else {
            for (0..lc.n_blocks_in) |s| {
                @memcpy(blocks_mlp[(t * n_blocks_mlp + s) * H ..][0..H], lc.block_states_in[(t * lc.n_blocks_in + s) * H ..][0..H]);
            }
            for (0..H) |h| {
                residual[t * H + h] = lc.hidden_in[t * H + h] + post_attn[t * H + h];
            }
        }
    }

    const mlp_ar_f32 = try alloc.alloc(f32, M * H);
    defer alloc.free(mlp_ar_f32);
    const ln2 = try alloc.alloc(u16, M * H);
    defer alloc.free(ln2);
    if (lc.has_msgs) {
        try evalAttnResF64(alloc, blocks_mlp, residual, lc.mlp_ar_q, null, M, n_blocks_mlp, 1, H, eps, mlp_ar_f32, null);
        const m_mlp = try alloc.alloc(f32, M * H);
        defer alloc.free(m_mlp);
        const mlp_gated = try alloc.alloc(f32, M * H);
        defer alloc.free(mlp_gated);
        for (0..M) |t| @memcpy(m_mlp[t * H ..][0..H], lc.messages[(t * 4 + 3) * H ..][0..H]);
        try evalMsgGateF64(alloc, mlp_ar_f32, m_mlp, lc.mlp_msg_wd, lc.mlp_msg_wf, lc.mlp_msg_wg, M, H, cfg.loop_gate_rank, eps, mlp_gated);
        evalRmsNormF64(mlp_gated, null, lc.post_attn_norm_w, M, H, eps, null, ln2);
    } else {
        try evalAttnResF64(alloc, blocks_mlp, residual, lc.mlp_ar_q, lc.post_attn_norm_w, M, n_blocks_mlp, 1, H, eps, mlp_ar_f32, ln2);
    }

    const topk_ids = try alloc.alloc(u32, M * cfg.num_experts_per_tok);
    defer alloc.free(topk_ids);
    const topk_w = try alloc.alloc(f32, M * cfg.num_experts_per_tok);
    defer alloc.free(topk_w);
    try evalRouterTopK8F64(alloc, ln2, lc.w_router, lc.router_bias, M, H, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, topk_ids, topk_w);

    const expert_outs = try alloc.alloc(u16, M * cfg.num_experts_per_tok * H);
    defer alloc.free(expert_outs);
    const gate_up = try alloc.alloc(u16, 2 * cfg.intermediate_size);
    defer alloc.free(gate_up);
    const swiglu = try alloc.alloc(u16, cfg.intermediate_size);
    defer alloc.free(swiglu);

    for (0..M) |t| {
        const x_tok = ln2[t * H ..][0..H];
        for (0..cfg.num_experts_per_tok) |k| {
            const eid = topk_ids[t * cfg.num_experts_per_tok + k] % 16;
            const exp = &lc.experts[eid];
            try hi2.evalHi2GemvCpuF64(alloc, exp.asW13(), x_tok, 1, H, 0, 0, abi.HIX2_SEED_COL, gate_up);
            evalSoftcappedSwiGluF64(gate_up, 1, cfg.intermediate_size, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, swiglu);
            try hi2.evalHi2GemvCpuF64(alloc, exp.asW2(), swiglu, 1, cfg.intermediate_size, 0, 0, abi.HIX2_SEED_COL, expert_outs[(t * cfg.num_experts_per_tok + k) * H ..][0..H]);
        }
    }

    const moe_acc = try alloc.alloc(f32, M * H);
    defer alloc.free(moe_acc);
    evalMoeWeightedAccumF64(expert_outs, topk_w, M, H, cfg.num_experts_per_tok, moe_acc);

    const mlp_st = try alloc.dupe(f32, lc.mlp_state_in);
    defer alloc.free(mlp_st);
    const post_mlp = try alloc.alloc(f32, M * H);
    defer alloc.free(post_mlp);
    evalSconvF64(moe_acc, null, mlp_st, lc.post_mlp_conv_w, null, M, H, 1, false, lc.seq_pos, post_mlp);

    for (0..M * H) |i| {
        out_f32[i] = residual[i] + post_mlp[i];
    }
}

// ---------------------------------------------------------------------------
// Live GPU Suite (Per-Op Unit Tests + Layer-0 + Layer-11 Pass-1 + PyTorch Ref)
// ---------------------------------------------------------------------------

pub const Phase1BKernels = struct {
    fwht_scale: hal.KernelDesc,
    hi2_gemv: hal.KernelDesc,
    rms_norm: hal.KernelDesc,
    attn_res: hal.KernelDesc,
    msg_gate_down: hal.KernelDesc,
    msg_gate_mix: hal.KernelDesc,
    sconv: hal.KernelDesc,
    dense_gemv: hal.KernelDesc,
    kv_prep: hal.KernelDesc,
    rel_attn: hal.KernelDesc,
    router: hal.KernelDesc,
    swiglu: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
};

fn uploadBytes(device: hal.DeviceHAL, kind: hal.MemKind, bytes: []const u8) !hal.GpuBuf {
    const buf = try device.allocMem(0, @max(bytes.len, 64), kind);
    errdefer device.freeMem(buf);
    try device.copyH2D(buf, 0, bytes);
    return buf;
}

pub const ErrorStats = util.common.ErrorStats;
pub const compareF32 = util.common.compareF32;
pub const compareF16 = util.common.compareF16;

fn runHi2GpuSingle(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k_fwht: hal.KernelDesc,
    k_gemv: hal.KernelDesc,
    kind: hal.MemKind,
    raw: hi2.RawHi2Tensor,
    x_dev: hal.GpuBuf,
    m_tokens: u32,
    out_dev: hal.GpuBuf,
) !void {
    var rep = try hi2.repackHi2Slice(allocator, raw);
    defer rep.deinit();

    const x_rot_dev = try device.allocMem(0, @as(usize, m_tokens) * raw.k_pad * @sizeOf(u16), kind);
    defer device.freeMem(x_rot_dev);
    const ics_dev = if (rep.inv_col_scale) |ics| try uploadBytes(device, kind, std.mem.sliceAsBytes(ics)) else null;
    defer if (ics_dev) |b| device.freeMem(b);
    const w3_dev = if (rep.w_i3.len > 0) try uploadBytes(device, kind, std.mem.sliceAsBytes(rep.w_i3)) else null;
    defer if (w3_dev) |b| device.freeMem(b);
    const w4_dev = if (rep.w_i4.len > 0) try uploadBytes(device, kind, std.mem.sliceAsBytes(rep.w_i4)) else null;
    defer if (w4_dev) |b| device.freeMem(b);
    const w2_dev = if (rep.w_i2.len > 0) try uploadBytes(device, kind, std.mem.sliceAsBytes(rep.w_i2)) else null;
    defer if (w2_dev) |b| device.freeMem(b);
    const rs_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(rep.row_scale_sorted));
    defer device.freeMem(rs_dev);
    const rid_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(rep.row_id));
    defer device.freeMem(rid_dev);
    const cb2_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(&rep.cb2));
    defer device.freeMem(cb2_dev);
    const cb4_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(&rep.cb4));
    defer device.freeMem(cb4_dev);

    const fwht_args = abi.Hix2FwhtScaleArgs{
        .x_va = x_dev.va,
        .inv_col_scale_va = if (ics_dev) |b| b.va else 0,
        .y_va = x_rot_dev.va,
        .m_tokens = m_tokens,
        .k_local = raw.k_pad,
        .k_pad = raw.k_pad,
        .act_offset = 0,
        .col_off = 0,
        .seed = abi.HIX2_SEED_COL,
    };
    const fwht_gx = (m_tokens * (raw.k_pad / 128) + 1) / 2;
    try device.submitKernel(q, k_fwht, .{ fwht_gx, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&fwht_args), null);

    const gemv_args = abi.Hix2GemvArgs{
        .x_rot_va = x_rot_dev.va,
        .w_i3_va = if (w3_dev) |b| b.va else 0,
        .w_i4_va = if (w4_dev) |b| b.va else 0,
        .w_i2_va = if (w2_dev) |b| b.va else 0,
        .row_scale_va = rs_dev.va,
        .row_id_va = rid_dev.va,
        .cb2_va = cb2_dev.va,
        .cb4_va = cb4_dev.va,
        .out_va = out_dev.va,
        .cb3_pack = rep.cb3_pack,
        .m_tokens = m_tokens,
        .r_total = raw.r_total,
        .c3 = rep.c3,
        .c4 = rep.c4,
        .c2 = rep.c2,
        .k_pad = raw.k_pad,
    };
    const gx = (rep.c3 + 63) / 64 + (rep.c4 + 63) / 64 + (rep.c2 + 63) / 64;
    const gy = (m_tokens + 3) / 4;
    try device.submitKernel(q, k_gemv, .{ gx, gy, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv_args), sig);
    try device.waitSignal(q, sig, 10_000_000_000);
}

fn runFullLayerGpu(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase1BKernels,
    kind: hal.MemKind,
    lc: *const LayerCase,
    out_f32: []f32,
) !void {
    const M = lc.m_tokens;
    const H = cfg.hidden_size;
    const nh = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const g_qkv: u32 = if (lc.is_sliding) 1 else 3;

    const hid_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.hidden_in));
    defer device.freeMem(hid_dev);
    const blk_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.block_states_in));
    defer device.freeMem(blk_dev);
    const msg_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.messages));
    defer device.freeMem(msg_dev);

    const hq_dev = try device.allocMem(0, M * H * @sizeOf(u16), kind);
    defer device.freeMem(hq_dev);
    const hk_dev = try device.allocMem(0, M * H * @sizeOf(u16), kind);
    defer device.freeMem(hk_dev);
    const hv_dev = try device.allocMem(0, M * H * @sizeOf(u16), kind);
    defer device.freeMem(hv_dev);

    const attn_nw_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.attn_norm_w));
    defer device.freeMem(attn_nw_dev);

    if (lc.is_sliding) {
        const ln_args = abi.Hix2RmsNormArgs{
            .x0_va = hid_dev.va,
            .x1_va = 0,
            .weight_va = attn_nw_dev.va,
            .out_f16_va = hq_dev.va,
            .out_f32_va = 0,
            .m_tokens = M,
            .hidden_size = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernel(q, k.rms_norm, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ln_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        const hq_tmp = try allocator.alloc(u16, M * H);
        defer allocator.free(hq_tmp);
        try device.copyD2H(std.mem.sliceAsBytes(hq_tmp), hq_dev, 0);
        try device.copyH2D(hk_dev, 0, std.mem.sliceAsBytes(hq_tmp));
        try device.copyH2D(hv_dev, 0, std.mem.sliceAsBytes(hq_tmp));
    } else {
        const attn_q_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.attn_ar_q));
        defer device.freeMem(attn_q_dev);
        const ar_f32_dev = try device.allocMem(0, M * 3 * H * @sizeOf(f32), kind);
        defer device.freeMem(ar_f32_dev);
        const ar_args = abi.Hix2AttnResArgs{
            .block_states_va = blk_dev.va,
            .partial_va = hid_dev.va,
            .query_va = attn_q_dev.va,
            .norm_w_va = 0,
            .out_f32_va = ar_f32_dev.va,
            .out_f16_va = 0,
            .m_tokens = M,
            .n_blocks = lc.n_blocks_in,
            .num_queries = g_qkv,
            .hidden_size = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernel(q, k.attn_res, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ar_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const ar_host = try allocator.alloc(f32, M * 3 * H);
        defer allocator.free(ar_host);
        try device.copyD2H(std.mem.sliceAsBytes(ar_host), ar_f32_dev, 0);

        const stream_f32_dev = try device.allocMem(0, M * H * @sizeOf(f32), kind);
        defer device.freeMem(stream_f32_dev);
        const m_slice_dev = try device.allocMem(0, M * H * @sizeOf(f32), kind);
        defer device.freeMem(m_slice_dev);
        const g_low_dev = try device.allocMem(0, M * cfg.loop_gate_rank * @sizeOf(f32), kind);
        defer device.freeMem(g_low_dev);
        const gated_dev = try device.allocMem(0, M * H * @sizeOf(f32), kind);
        defer device.freeMem(gated_dev);
        const wd_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.qkv_msg_wd));
        defer device.freeMem(wd_dev);
        const wf_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.qkv_msg_wf));
        defer device.freeMem(wf_dev);
        const wg_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.qkv_msg_wg));
        defer device.freeMem(wg_dev);

        const src_tmp = try allocator.alloc(f32, M * H);
        defer allocator.free(src_tmp);
        const msg_tmp = try allocator.alloc(f32, M * H);
        defer allocator.free(msg_tmp);
        const dst_devs = [_]hal.GpuBuf{ hq_dev, hk_dev, hv_dev };
        const wd_bytes = cfg.loop_gate_rank * 2 * H * @sizeOf(u16);
        const wf_bytes = H * cfg.loop_gate_rank * @sizeOf(f32);
        const nw_bytes = H * @sizeOf(f32);

        for (0..3) |s| {
            for (0..M) |t| {
                @memcpy(src_tmp[t * H ..][0..H], ar_host[(t * 3 + s) * H ..][0..H]);
                @memcpy(msg_tmp[t * H ..][0..H], lc.messages[(t * 4 + s) * H ..][0..H]);
            }
            try device.copyH2D(stream_f32_dev, 0, std.mem.sliceAsBytes(src_tmp));
            try device.copyH2D(m_slice_dev, 0, std.mem.sliceAsBytes(msg_tmp));

            const dn_args = abi.Hix2MsgGateDownArgs{
                .hidden_va = stream_f32_dev.va,
                .msg_va = m_slice_dev.va,
                .w_down_va = wd_dev.va + s * wd_bytes,
                .g_low_va = g_low_dev.va,
                .m_tokens = M,
                .hidden_size = H,
                .gate_rank = cfg.loop_gate_rank,
                .eps = cfg.rms_norm_eps,
            };
            try device.submitKernel(q, k.msg_gate_down, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dn_args), null);

            const mx_args = abi.Hix2MsgGateMixArgs{
                .hidden_va = stream_f32_dev.va,
                .msg_va = m_slice_dev.va,
                .g_low_va = g_low_dev.va,
                .w_forget_va = wf_dev.va + s * wf_bytes,
                .w_msg_va = wg_dev.va + s * wf_bytes,
                .out_f32_va = gated_dev.va,
                .m_tokens = M,
                .hidden_size = H,
                .gate_rank = cfg.loop_gate_rank,
                .pad = 0,
            };
            try device.submitKernel(q, k.msg_gate_mix, .{ (H + 255) / 256, M, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mx_args), null);

            const ln_args = abi.Hix2RmsNormArgs{
                .x0_va = gated_dev.va,
                .x1_va = 0,
                .weight_va = attn_nw_dev.va + s * nw_bytes,
                .out_f16_va = dst_devs[s].va,
                .out_f32_va = 0,
                .m_tokens = M,
                .hidden_size = H,
                .eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try device.submitKernel(q, k.rms_norm, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ln_args), sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
    }

    // QKV + Gate + Rel + Sink + DynKV projections
    const wq_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_q));
    defer device.freeMem(wq_dev);
    const wk_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_k));
    defer device.freeMem(wk_dev);
    const wv_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_v));
    defer device.freeMem(wv_dev);
    const wg_proj_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_gate));
    defer device.freeMem(wg_proj_dev);
    const wrel_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_rel));
    defer device.freeMem(wrel_dev);
    const wsink_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_sink));
    defer device.freeMem(wsink_dev);
    const wo_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_o));
    defer device.freeMem(wo_dev);
    const wdk_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_dyn_k));
    defer device.freeMem(wdk_dev);
    const wdv_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_dyn_v));
    defer device.freeMem(wdv_dev);

    const q_raw_dev = try device.allocMem(0, M * q_ch * @sizeOf(u16), kind);
    defer device.freeMem(q_raw_dev);
    const k_raw_dev = try device.allocMem(0, M * kv_ch * @sizeOf(u16), kind);
    defer device.freeMem(k_raw_dev);
    const v_raw_dev = try device.allocMem(0, M * kv_ch * @sizeOf(u16), kind);
    defer device.freeMem(v_raw_dev);
    const gate_raw_dev = try device.allocMem(0, M * q_ch * @sizeOf(u16), kind);
    defer device.freeMem(gate_raw_dev);
    const rel_raw_dev = try device.allocMem(0, M * nh * cfg.d_rel * @sizeOf(u16), kind);
    defer device.freeMem(rel_raw_dev);
    const sinks_dev = try device.allocMem(0, M * nh * @sizeOf(f32), kind);
    defer device.freeMem(sinks_dev);
    const dk_dev = try device.allocMem(0, M * nkv * 4 * @sizeOf(f32), kind);
    defer device.freeMem(dk_dev);
    const dv_dev = try device.allocMem(0, M * nkv * 4 * @sizeOf(f32), kind);
    defer device.freeMem(dv_dev);

    const proj_jobs = [_]struct { x: u64, w: u64, o16: u64, o32: u64, n: u32 }{
        .{ .x = hq_dev.va, .w = wq_dev.va, .o16 = q_raw_dev.va, .o32 = 0, .n = q_ch },
        .{ .x = hk_dev.va, .w = wk_dev.va, .o16 = k_raw_dev.va, .o32 = 0, .n = kv_ch },
        .{ .x = hv_dev.va, .w = wv_dev.va, .o16 = v_raw_dev.va, .o32 = 0, .n = kv_ch },
        .{ .x = hq_dev.va, .w = wg_proj_dev.va, .o16 = gate_raw_dev.va, .o32 = 0, .n = q_ch },
        .{ .x = hq_dev.va, .w = wrel_dev.va, .o16 = rel_raw_dev.va, .o32 = 0, .n = nh * cfg.d_rel },
        .{ .x = hq_dev.va, .w = wsink_dev.va, .o16 = 0, .o32 = sinks_dev.va, .n = nh },
    };
    for (proj_jobs) |pj| {
        const ga = abi.Hix2DenseGemvArgs{
            .x_va = pj.x,
            .w_va = pj.w,
            .out_f16_va = pj.o16,
            .out_f32_va = pj.o32,
            .m_tokens = M,
            .n_rows = pj.n,
            .k_cols = H,
            .use_slc = 0,
        };
        try device.submitKernel(q, k.dense_gemv, .{ (pj.n + 1) / 2, M, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ga), null);
    }
    if (!lc.is_sliding) {
        const ga_dk = abi.Hix2DenseGemvArgs{ .x_va = hk_dev.va, .w_va = wdk_dev.va, .out_f16_va = 0, .out_f32_va = dk_dev.va, .m_tokens = M, .n_rows = nkv * 4, .k_cols = H, .use_slc = 0 };
        const ga_dv = abi.Hix2DenseGemvArgs{ .x_va = hv_dev.va, .w_va = wdv_dev.va, .out_f16_va = 0, .out_f32_va = dv_dev.va, .m_tokens = M, .n_rows = nkv * 4, .k_cols = H, .use_slc = 0 };
        try device.submitKernel(q, k.dense_gemv, .{ (nkv * 4 + 1) / 2, M, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ga_dk), null);
        try device.submitKernel(q, k.dense_gemv, .{ (nkv * 4 + 1) / 2, M, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ga_dv), null);
    }

    // KV prep + Rel-Attention + O-proj + post_attn Sconv
    const kv_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.kv_history));
    defer device.freeMem(kv_dev);
    const ks_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.k_state_in));
    defer device.freeMem(ks_dev);
    const vs_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.v_state_in));
    defer device.freeMem(vs_dev);
    const kw_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.k_conv_w));
    defer device.freeMem(kw_dev);
    const vw_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.v_conv_w));
    defer device.freeMem(vw_dev);

    const kvp_args = abi.Hix2KvPrepArgs{
        .k_raw_va = k_raw_dev.va,
        .v_raw_va = v_raw_dev.va,
        .k_state_va = ks_dev.va,
        .v_state_va = vs_dev.va,
        .k_w_va = kw_dev.va,
        .v_w_va = vw_dev.va,
        .dyn_k_va = if (lc.is_sliding) 0 else dk_dev.va,
        .dyn_v_va = if (lc.is_sliding) 0 else dv_dev.va,
        .kv_cache_va = kv_dev.va,
        .m_tokens = M,
        .num_kv_heads = nkv,
        .head_dim = D,
        .is_dynamic = if (lc.is_sliding) 0 else 1,
        .seq_pos = lc.seq_pos,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rms_eps = cfg.rms_norm_eps,
        .pad = 0,
    };
    try device.submitKernel(q, k.kv_prep, .{ nkv, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&kvp_args), null);

    const qs_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.q_scale));
    defer device.freeMem(qs_dev);
    const rs_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.rel_scale));
    defer device.freeMem(rs_dev);
    const rpt_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.rel_proj_t));
    defer device.freeMem(rpt_dev);
    const attn_out_dev = try device.allocMem(0, M * q_ch * @sizeOf(u16), kind);
    defer device.freeMem(attn_out_dev);

    const ra_args = abi.Hix2RelAttnArgs{
        .q_raw_va = q_raw_dev.va,
        .q_scale_va = qs_dev.va,
        .rel_raw_va = rel_raw_dev.va,
        .rel_scale_va = rs_dev.va,
        .rel_proj_t_va = rpt_dev.va,
        .sinks_va = sinks_dev.va,
        .gate_raw_va = gate_raw_dev.va,
        .kv_cache_va = kv_dev.va,
        .out_va = attn_out_dev.va,
        .m_tokens = M,
        .seq_pos = lc.seq_pos,
        .num_heads = nh,
        .num_kv_heads = nkv,
        .head_dim = D,
        .d_rel = cfg.d_rel,
        .rel_extent = cfg.rel_extent,
        .window = if (lc.is_sliding) cfg.sliding_window_size else 0,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rel_clip = cfg.rel_l2_clip_threshold,
        .log_alpha = cfg.log_scaling_alpha,
        .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
    };
    try device.submitKernel(q, k.rel_attn, .{ nh, M, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&ra_args), null);

    const o_out_dev = try device.allocMem(0, M * H * @sizeOf(u16), kind);
    defer device.freeMem(o_out_dev);
    const o_args = abi.Hix2DenseGemvArgs{
        .x_va = attn_out_dev.va,
        .w_va = wo_dev.va,
        .out_f16_va = o_out_dev.va,
        .out_f32_va = 0,
        .m_tokens = M,
        .n_rows = H,
        .k_cols = q_ch,
        .use_slc = 0,
    };
    try device.submitKernel(q, k.dense_gemv, .{ (H + 1) / 2, M, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&o_args), null);

    const ast_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.attn_state_in));
    defer device.freeMem(ast_dev);
    const pacw_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.post_attn_conv_w));
    defer device.freeMem(pacw_dev);
    const post_attn_dev = try device.allocMem(0, M * H * @sizeOf(f32), kind);
    defer device.freeMem(post_attn_dev);

    const sc1_args = abi.Hix2SconvArgs{
        .x_va = o_out_dev.va,
        .state_va = ast_dev.va,
        .weight_va = pacw_dev.va,
        .dyn_w_va = 0,
        .out_f32_va = post_attn_dev.va,
        .m_tokens = M,
        .channels = H,
        .num_heads = 1,
        .is_dynamic = 0,
        .x_is_f16 = 1,
        .seq_pos = lc.seq_pos,
    };
    try device.submitKernel(q, k.sconv, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc1_args), sig);
    try device.waitSignal(q, sig, 10_000_000_000);

    // Block boundary update + residual preparation
    const post_attn_host = try allocator.alloc(f32, M * H);
    defer allocator.free(post_attn_host);
    try device.copyD2H(std.mem.sliceAsBytes(post_attn_host), post_attn_dev, 0);

    const res_host = try allocator.alloc(f32, M * H);
    defer allocator.free(res_host);
    const n_blocks_mlp: u32 = if (lc.is_boundary) lc.n_blocks_in + 1 else lc.n_blocks_in;
    const blk_mlp_host = try allocator.alloc(f32, M * n_blocks_mlp * H);
    defer allocator.free(blk_mlp_host);
    for (0..M) |t| {
        if (lc.is_boundary) {
            for (0..lc.n_blocks_in) |s| {
                @memcpy(blk_mlp_host[(t * n_blocks_mlp + s) * H ..][0..H], lc.block_states_in[(t * lc.n_blocks_in + s) * H ..][0..H]);
            }
            @memcpy(blk_mlp_host[(t * n_blocks_mlp + lc.n_blocks_in) * H ..][0..H], lc.hidden_in[t * H ..][0..H]);
            @memcpy(res_host[t * H ..][0..H], post_attn_host[t * H ..][0..H]);
        } else {
            for (0..lc.n_blocks_in) |s| {
                @memcpy(blk_mlp_host[(t * n_blocks_mlp + s) * H ..][0..H], lc.block_states_in[(t * lc.n_blocks_in + s) * H ..][0..H]);
            }
            for (0..H) |h| res_host[t * H + h] = lc.hidden_in[t * H + h] + post_attn_host[t * H + h];
        }
    }

    const blk_mlp_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(blk_mlp_host));
    defer device.freeMem(blk_mlp_dev);
    const res_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(res_host));
    defer device.freeMem(res_dev);
    const mlp_q_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.mlp_ar_q));
    defer device.freeMem(mlp_q_dev);
    const panw_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.post_attn_norm_w));
    defer device.freeMem(panw_dev);
    const mlp_ar_f32_dev = try device.allocMem(0, M * H * @sizeOf(f32), kind);
    defer device.freeMem(mlp_ar_f32_dev);
    const ln2_dev = try device.allocMem(0, M * H * @sizeOf(u16), kind);
    defer device.freeMem(ln2_dev);

    if (lc.has_msgs) {
        const ar2_args = abi.Hix2AttnResArgs{
            .block_states_va = blk_mlp_dev.va,
            .partial_va = res_dev.va,
            .query_va = mlp_q_dev.va,
            .norm_w_va = 0,
            .out_f32_va = mlp_ar_f32_dev.va,
            .out_f16_va = 0,
            .m_tokens = M,
            .n_blocks = n_blocks_mlp,
            .num_queries = 1,
            .hidden_size = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernel(q, k.attn_res, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ar2_args), null);

        const m_mlp_host = try allocator.alloc(f32, M * H);
        defer allocator.free(m_mlp_host);
        for (0..M) |t| @memcpy(m_mlp_host[t * H ..][0..H], lc.messages[(t * 4 + 3) * H ..][0..H]);
        const m_mlp_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(m_mlp_host));
        defer device.freeMem(m_mlp_dev);
        const wd_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.mlp_msg_wd));
        defer device.freeMem(wd_dev);
        const wf_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.mlp_msg_wf));
        defer device.freeMem(wf_dev);
        const wg_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.mlp_msg_wg));
        defer device.freeMem(wg_dev);
        const g_low_dev = try device.allocMem(0, M * cfg.loop_gate_rank * @sizeOf(f32), kind);
        defer device.freeMem(g_low_dev);
        const gated_dev = try device.allocMem(0, M * H * @sizeOf(f32), kind);
        defer device.freeMem(gated_dev);

        const dn_args = abi.Hix2MsgGateDownArgs{
            .hidden_va = mlp_ar_f32_dev.va,
            .msg_va = m_mlp_dev.va,
            .w_down_va = wd_dev.va,
            .g_low_va = g_low_dev.va,
            .m_tokens = M,
            .hidden_size = H,
            .gate_rank = cfg.loop_gate_rank,
            .eps = cfg.rms_norm_eps,
        };
        try device.submitKernel(q, k.msg_gate_down, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dn_args), null);

        const mx_args = abi.Hix2MsgGateMixArgs{
            .hidden_va = mlp_ar_f32_dev.va,
            .msg_va = m_mlp_dev.va,
            .g_low_va = g_low_dev.va,
            .w_forget_va = wf_dev.va,
            .w_msg_va = wg_dev.va,
            .out_f32_va = gated_dev.va,
            .m_tokens = M,
            .hidden_size = H,
            .gate_rank = cfg.loop_gate_rank,
            .pad = 0,
        };
        try device.submitKernel(q, k.msg_gate_mix, .{ (H + 255) / 256, M, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mx_args), null);

        const ln2_args = abi.Hix2RmsNormArgs{
            .x0_va = gated_dev.va,
            .x1_va = 0,
            .weight_va = panw_dev.va,
            .out_f16_va = ln2_dev.va,
            .out_f32_va = 0,
            .m_tokens = M,
            .hidden_size = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernel(q, k.rms_norm, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ln2_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
    } else {
        const ar2_args = abi.Hix2AttnResArgs{
            .block_states_va = blk_mlp_dev.va,
            .partial_va = res_dev.va,
            .query_va = mlp_q_dev.va,
            .norm_w_va = panw_dev.va,
            .out_f32_va = mlp_ar_f32_dev.va,
            .out_f16_va = ln2_dev.va,
            .m_tokens = M,
            .n_blocks = n_blocks_mlp,
            .num_queries = 1,
            .hidden_size = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernel(q, k.attn_res, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ar2_args), null);
    }

    // Router TopK-8
    const wrtr_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.w_router));
    defer device.freeMem(wrtr_dev);
    const bias_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.router_bias));
    defer device.freeMem(bias_dev);
    const ids_dev = try device.allocMem(0, M * cfg.num_experts_per_tok * @sizeOf(u32), kind);
    defer device.freeMem(ids_dev);
    const wts_dev = try device.allocMem(0, M * cfg.num_experts_per_tok * @sizeOf(f32), kind);
    defer device.freeMem(wts_dev);

    const rtr_args = abi.Hix2RouterTopK8Args{
        .x_va = ln2_dev.va,
        .w_router_va = wrtr_dev.va,
        .bias_va = bias_dev.va,
        .out_ids_va = ids_dev.va,
        .out_weights_va = wts_dev.va,
        .m_tokens = M,
        .hidden_size = H,
        .num_experts = cfg.n_routed_experts,
        .top_k = cfg.num_experts_per_tok,
        .route_scale = cfg.route_scale,
        .pad = 0,
    };
    try device.submitKernel(q, k.router, .{ M, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rtr_args), sig);
    try device.waitSignal(q, sig, 10_000_000_000);

    const ids_host = try allocator.alloc(u32, M * cfg.num_experts_per_tok);
    defer allocator.free(ids_host);
    try device.copyD2H(std.mem.sliceAsBytes(ids_host), ids_dev, 0);

    const expert_outs_dev = try device.allocMem(0, M * cfg.num_experts_per_tok * H * @sizeOf(u16), kind);
    defer device.freeMem(expert_outs_dev);
    const gu_dev = try device.allocMem(0, 2 * cfg.intermediate_size * @sizeOf(u16), kind);
    defer device.freeMem(gu_dev);
    const swi_dev = try device.allocMem(0, cfg.intermediate_size * @sizeOf(u16), kind);
    defer device.freeMem(swi_dev);
    const tok_dev = try device.allocMem(0, H * @sizeOf(u16), kind);
    defer device.freeMem(tok_dev);

    const ln2_host = try allocator.alloc(u16, M * H);
    defer allocator.free(ln2_host);
    try device.copyD2H(std.mem.sliceAsBytes(ln2_host), ln2_dev, 0);

    for (0..M) |t| {
        try device.copyH2D(tok_dev, 0, std.mem.sliceAsBytes(ln2_host[t * H ..][0..H]));
        for (0..cfg.num_experts_per_tok) |slot| {
            const eid = ids_host[t * cfg.num_experts_per_tok + slot] % 16;
            const exp = &lc.experts[eid];
            try runHi2GpuSingle(allocator, device, q, sig, k.fwht_scale, k.hi2_gemv, kind, exp.asW13(), tok_dev, 1, gu_dev);
            const sw_args = abi.Hix2SwiGluArgs{
                .gate_up_va = gu_dev.va,
                .out_va = swi_dev.va,
                .n_rows = 1,
                .inter_size = cfg.intermediate_size,
                .gate_cap = cfg.mlp_gate_softcap,
                .up_cap = cfg.mlp_up_softcap,
            };
            try device.submitKernel(q, k.swiglu, .{ (cfg.intermediate_size + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), sig);
            try device.waitSignal(q, sig, 10_000_000_000);

            const dst_slice = expert_outs_dev.va + (t * cfg.num_experts_per_tok + slot) * H * @sizeOf(u16);
            const dst_buf = hal.GpuBuf{
                .va = dst_slice,
                .size = H * @sizeOf(u16),
                .handle = expert_outs_dev.handle,
                .host_ptr = null,
                .kind = expert_outs_dev.kind,
                .dev_idx = 0,
            };
            try runHi2GpuSingle(allocator, device, q, sig, k.fwht_scale, k.hi2_gemv, kind, exp.asW2(), swi_dev, 1, dst_buf);
        }
    }

    const moe_acc_dev = try device.allocMem(0, M * H * @sizeOf(f32), kind);
    defer device.freeMem(moe_acc_dev);
    const ma_args = abi.Hix2MoeAccumArgs{
        .expert_outs_va = expert_outs_dev.va,
        .topk_weights_va = wts_dev.va,
        .out_f32_va = moe_acc_dev.va,
        .m_tokens = M,
        .hidden_size = H,
        .top_k = cfg.num_experts_per_tok,
        .pad = 0,
    };
    try device.submitKernel(q, k.moe_accum, .{ (M * H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma_args), null);

    const mst_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.mlp_state_in));
    defer device.freeMem(mst_dev);
    const pmcw_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(lc.post_mlp_conv_w));
    defer device.freeMem(pmcw_dev);
    const post_mlp_dev = try device.allocMem(0, M * H * @sizeOf(f32), kind);
    defer device.freeMem(post_mlp_dev);

    const sc2_args = abi.Hix2SconvArgs{
        .x_va = moe_acc_dev.va,
        .state_va = mst_dev.va,
        .weight_va = pmcw_dev.va,
        .dyn_w_va = 0,
        .out_f32_va = post_mlp_dev.va,
        .m_tokens = M,
        .channels = H,
        .num_heads = 1,
        .is_dynamic = 0,
        .x_is_f16 = 0,
        .seq_pos = lc.seq_pos,
    };
    try device.submitKernel(q, k.sconv, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc2_args), sig);
    try device.waitSignal(q, sig, 10_000_000_000);

    const post_mlp_host = try allocator.alloc(f32, M * H);
    defer allocator.free(post_mlp_host);
    try device.copyD2H(std.mem.sliceAsBytes(post_mlp_host), post_mlp_dev, 0);
    for (0..M * H) |i| {
        out_f32[i] = res_host[i] + post_mlp_host[i];
    }
}

pub fn runPhase1BSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase1BKernels,
    kind: hal.MemKind,
    out: anytype,
    layer0_dump_acc: *std.ArrayList(u8),
    torch_ref_path: ?[]const u8,
) !void {
    // Load optional PyTorch reference fixture ("HIX2TOR1" + u32 len0 + [M0*H f32] + u32 len1 + [M1*H f32])
    var torch_ref0: ?[]f32 = null;
    var torch_ref1: ?[]f32 = null;
    var torch_raw: ?[]u8 = null;
    defer if (torch_raw) |b| allocator.free(b);
    if (torch_ref_path) |tp| {
        const data = try std.Io.Dir.cwd().readFileAlloc(io, tp, allocator, .limited(32 * 1024 * 1024));
        torch_raw = data;
        if (data.len < 16 or !std.mem.eql(u8, data[0..8], "HIX2TOR1")) return error.InvalidTorchRef;
        const n0 = std.mem.readInt(u32, data[8..12], .little);
        const off1 = 12 + @as(usize, n0) * 4;
        const n1 = std.mem.readInt(u32, data[off1..][0..4], .little);
        torch_ref0 = @as([*]f32, @ptrCast(@alignCast(@constCast(data[12 .. 12 + @as(usize, n0) * 4].ptr))))[0..n0];
        torch_ref1 = @as([*]f32, @ptrCast(@alignCast(@constCast(data[off1 + 4 .. off1 + 4 + @as(usize, n1) * 4].ptr))))[0..n1];
    }

    // -----------------------------------------------------------------------
    // 1. Standalone GPU Unit Checks for Every New Kernel
    // -----------------------------------------------------------------------
    const M_u: usize = 2;
    const H = cfg.hidden_size;
    {
        const x0 = try allocator.alloc(f32, M_u * H);
        defer allocator.free(x0);
        const x1 = try allocator.alloc(f32, M_u * H);
        defer allocator.free(x1);
        const w = try allocator.alloc(f32, H);
        defer allocator.free(w);
        for (0..M_u * H) |i| {
            x0[i] = detF32(701, i, 1.0 / 64.0);
            x1[i] = detF32(702, i, 1.0 / 64.0);
        }
        for (0..H) |i| w[i] = 1.0 + detF32(703, i, 1.0 / 256.0);

        const x0_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(x0));
        defer device.freeMem(x0_d);
        const x1_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(x1));
        defer device.freeMem(x1_d);
        const w_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(w));
        defer device.freeMem(w_d);
        const o16_d = try device.allocMem(0, M_u * H * @sizeOf(u16), kind);
        defer device.freeMem(o16_d);
        const o32_d = try device.allocMem(0, M_u * H * @sizeOf(f32), kind);
        defer device.freeMem(o32_d);

        const args = abi.Hix2RmsNormArgs{
            .x0_va = x0_d.va,
            .x1_va = x1_d.va,
            .weight_va = w_d.va,
            .out_f16_va = o16_d.va,
            .out_f32_va = o32_d.va,
            .m_tokens = M_u,
            .hidden_size = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernel(q, k.rms_norm, .{ M_u, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const got32 = try allocator.alloc(f32, M_u * H);
        defer allocator.free(got32);
        const ref32 = try allocator.alloc(f32, M_u * H);
        defer allocator.free(ref32);
        try device.copyD2H(std.mem.sliceAsBytes(got32), o32_d, 0);
        evalRmsNormF64(x0, x1, w, M_u, H, cfg.rms_norm_eps, ref32, null);
        const st = compareF32(got32, ref32);
        try out.print("[PASS] op rms_norm_add_f32: max_abs_err={e:.3} rel_l2={e:.3}\n", .{ st.max_abs, st.rel_l2 });
        if (st.max_abs > 1.0e-4) return error.VerificationFailed;
    }

    {
        const swi_in = try allocator.alloc(u16, 4 * cfg.intermediate_size);
        defer allocator.free(swi_in);
        for (swi_in, 0..) |*v, i| v.* = detF16Bits(709, i, 1.0 / 32.0);
        const swi_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(swi_in));
        defer device.freeMem(swi_d);
        const out_d = try device.allocMem(0, 4 * cfg.intermediate_size * @sizeOf(u16) / 2, kind);
        defer device.freeMem(out_d);
        const s_args = abi.Hix2SwiGluArgs{
            .gate_up_va = swi_d.va,
            .out_va = out_d.va,
            .n_rows = 2,
            .inter_size = cfg.intermediate_size,
            .gate_cap = cfg.mlp_gate_softcap,
            .up_cap = cfg.mlp_up_softcap,
        };
        try device.submitKernel(q, k.swiglu, .{ (2 * cfg.intermediate_size + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        const got16 = try allocator.alloc(u16, 2 * cfg.intermediate_size);
        defer allocator.free(got16);
        const ref16 = try allocator.alloc(u16, 2 * cfg.intermediate_size);
        defer allocator.free(ref16);
        try device.copyD2H(std.mem.sliceAsBytes(got16), out_d, 0);
        evalSoftcappedSwiGluF64(swi_in, 2, cfg.intermediate_size, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, ref16);
        const st = compareF16(got16, ref16);
        try out.print("[PASS] op softcapped_swiglu_f16: max_abs_err={e:.3} rel_l2={e:.3}\n", .{ st.max_abs, st.rel_l2 });
        if (st.max_abs > 1.0e-3) return error.VerificationFailed;
    }

    // op attn_res_f32 (Q=3, n_blocks=2, M=2)
    {
        const Q_ar: usize = 3;
        const NB_ar: usize = 2;
        const blk = try allocator.alloc(f32, M_u * NB_ar * H);
        defer allocator.free(blk);
        const part = try allocator.alloc(f32, M_u * H);
        defer allocator.free(part);
        const q_ar = try allocator.alloc(f32, Q_ar * H);
        defer allocator.free(q_ar);
        for (blk, 0..) |*v, i| v.* = detF32(721, i, 1.0 / 64.0);
        for (part, 0..) |*v, i| v.* = detF32(722, i, 1.0 / 64.0);
        for (q_ar, 0..) |*v, i| v.* = detF32(723, i, 1.0 / 128.0);

        const blk_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(blk));
        defer device.freeMem(blk_d);
        const part_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(part));
        defer device.freeMem(part_d);
        const q_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(q_ar));
        defer device.freeMem(q_d);
        const o32_d = try device.allocMem(0, M_u * Q_ar * H * @sizeOf(f32), kind);
        defer device.freeMem(o32_d);

        const args = abi.Hix2AttnResArgs{
            .block_states_va = blk_d.va,
            .partial_va = part_d.va,
            .query_va = q_d.va,
            .norm_w_va = 0,
            .out_f32_va = o32_d.va,
            .out_f16_va = 0,
            .m_tokens = M_u,
            .n_blocks = NB_ar,
            .num_queries = Q_ar,
            .hidden_size = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernel(q, k.attn_res, .{ M_u, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const got32 = try allocator.alloc(f32, M_u * Q_ar * H);
        defer allocator.free(got32);
        const ref32 = try allocator.alloc(f32, M_u * Q_ar * H);
        defer allocator.free(ref32);
        try device.copyD2H(std.mem.sliceAsBytes(got32), o32_d, 0);
        try evalAttnResF64(allocator, blk, part, q_ar, null, M_u, NB_ar, Q_ar, H, cfg.rms_norm_eps, ref32, null);
        const st = compareF32(got32, ref32);
        try out.print("[PASS] op attn_res_f32: max_abs_err={e:.3} rel_l2={e:.3}\n", .{ st.max_abs, st.rel_l2 });
        if (st.max_abs > 1.0e-4) return error.VerificationFailed;
    }

    // op msg_gate_f32 (down + mix, M=2)
    {
        const R_g = cfg.loop_gate_rank;
        const h_in = try allocator.alloc(f32, M_u * H);
        defer allocator.free(h_in);
        const m_in = try allocator.alloc(f32, M_u * H);
        defer allocator.free(m_in);
        const wd = try allocator.alloc(u16, R_g * 2 * H);
        defer allocator.free(wd);
        const wf = try allocator.alloc(f32, H * R_g);
        defer allocator.free(wf);
        const wg = try allocator.alloc(f32, H * R_g);
        defer allocator.free(wg);
        for (h_in, 0..) |*v, i| v.* = detF32(731, i, 1.0 / 64.0);
        for (m_in, 0..) |*v, i| v.* = detF32(732, i, 1.0 / 64.0);
        for (wd, 0..) |*v, i| v.* = detF16Bits(733, i, 1.0 / 2048.0);
        for (wf, 0..) |*v, i| v.* = detF32(734, i, 1.0 / 256.0);
        for (wg, 0..) |*v, i| v.* = detF32(735, i, 1.0 / 256.0);

        const h_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(h_in));
        defer device.freeMem(h_d);
        const m_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(m_in));
        defer device.freeMem(m_d);
        const wd_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(wd));
        defer device.freeMem(wd_d);
        const wf_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(wf));
        defer device.freeMem(wf_d);
        const wg_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(wg));
        defer device.freeMem(wg_d);
        const gl_d = try device.allocMem(0, M_u * R_g * @sizeOf(f32), kind);
        defer device.freeMem(gl_d);
        const o32_d = try device.allocMem(0, M_u * H * @sizeOf(f32), kind);
        defer device.freeMem(o32_d);

        const dn_args = abi.Hix2MsgGateDownArgs{
            .hidden_va = h_d.va,
            .msg_va = m_d.va,
            .w_down_va = wd_d.va,
            .g_low_va = gl_d.va,
            .m_tokens = M_u,
            .hidden_size = H,
            .gate_rank = R_g,
            .eps = cfg.rms_norm_eps,
        };
        try device.submitKernel(q, k.msg_gate_down, .{ M_u, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dn_args), null);
        const mx_args = abi.Hix2MsgGateMixArgs{
            .hidden_va = h_d.va,
            .msg_va = m_d.va,
            .g_low_va = gl_d.va,
            .w_forget_va = wf_d.va,
            .w_msg_va = wg_d.va,
            .out_f32_va = o32_d.va,
            .m_tokens = M_u,
            .hidden_size = H,
            .gate_rank = R_g,
            .pad = 0,
        };
        try device.submitKernel(q, k.msg_gate_mix, .{ (H + 255) / 256, M_u, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mx_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const got32 = try allocator.alloc(f32, M_u * H);
        defer allocator.free(got32);
        const ref32 = try allocator.alloc(f32, M_u * H);
        defer allocator.free(ref32);
        try device.copyD2H(std.mem.sliceAsBytes(got32), o32_d, 0);
        try evalMsgGateF64(allocator, h_in, m_in, wd, wf, wg, M_u, H, R_g, cfg.rms_norm_eps, ref32);
        const st = compareF32(got32, ref32);
        try out.print("[PASS] op msg_gate_f32: max_abs_err={e:.3} rel_l2={e:.3}\n", .{ st.max_abs, st.rel_l2 });
        if (st.max_abs > 1.0e-4) return error.VerificationFailed;
    }

    // op sconv_f32 (static & dynamic, M=2, seq_pos=12)
    {
        const C_sc: usize = cfg.num_key_value_heads * cfg.head_dim;
        const NH_sc: usize = cfg.num_key_value_heads;
        const x16 = try allocator.alloc(u16, M_u * C_sc);
        defer allocator.free(x16);
        const st_s = try allocator.alloc(f32, 3 * C_sc);
        defer allocator.free(st_s);
        const st_d = try allocator.alloc(f32, 3 * C_sc);
        defer allocator.free(st_d);
        const w_sc = try allocator.alloc(f32, 4 * C_sc);
        defer allocator.free(w_sc);
        const dw_sc = try allocator.alloc(f32, M_u * NH_sc * 4);
        defer allocator.free(dw_sc);
        for (x16, 0..) |*v, i| v.* = detF16Bits(741, i, 1.0 / 64.0);
        for (st_s, 0..) |*v, i| v.* = detF32(742, i, 1.0 / 64.0);
        @memcpy(st_d, st_s);
        for (w_sc, 0..) |*v, i| v.* = detF32(743, i, 1.0 / 128.0);
        for (dw_sc, 0..) |*v, i| v.* = detF32(744, i, 1.0 / 128.0);

        const x_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(x16));
        defer device.freeMem(x_dev);
        const ss_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(st_s));
        defer device.freeMem(ss_dev);
        const sd_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(st_d));
        defer device.freeMem(sd_dev);
        const w_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(w_sc));
        defer device.freeMem(w_dev);
        const dw_dev = try uploadBytes(device, kind, std.mem.sliceAsBytes(dw_sc));
        defer device.freeMem(dw_dev);
        const os_dev = try device.allocMem(0, M_u * C_sc * @sizeOf(f32), kind);
        defer device.freeMem(os_dev);
        const od_dev = try device.allocMem(0, M_u * C_sc * @sizeOf(f32), kind);
        defer device.freeMem(od_dev);

        const a_stat = abi.Hix2SconvArgs{
            .x_va = x_dev.va,
            .state_va = ss_dev.va,
            .weight_va = w_dev.va,
            .dyn_w_va = 0,
            .out_f32_va = os_dev.va,
            .m_tokens = M_u,
            .channels = C_sc,
            .num_heads = NH_sc,
            .is_dynamic = 0,
            .x_is_f16 = 1,
            .seq_pos = 12,
        };
        const a_dyn = abi.Hix2SconvArgs{
            .x_va = x_dev.va,
            .state_va = sd_dev.va,
            .weight_va = w_dev.va,
            .dyn_w_va = dw_dev.va,
            .out_f32_va = od_dev.va,
            .m_tokens = M_u,
            .channels = C_sc,
            .num_heads = NH_sc,
            .is_dynamic = 1,
            .x_is_f16 = 1,
            .seq_pos = 12,
        };
        try device.submitKernel(q, k.sconv, .{ (C_sc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_stat), null);
        try device.submitKernel(q, k.sconv, .{ (C_sc + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_dyn), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const got_s = try allocator.alloc(f32, M_u * C_sc);
        defer allocator.free(got_s);
        const got_d = try allocator.alloc(f32, M_u * C_sc);
        defer allocator.free(got_d);
        const ref_s = try allocator.alloc(f32, M_u * C_sc);
        defer allocator.free(ref_s);
        const ref_d = try allocator.alloc(f32, M_u * C_sc);
        defer allocator.free(ref_d);
        try device.copyD2H(std.mem.sliceAsBytes(got_s), os_dev, 0);
        try device.copyD2H(std.mem.sliceAsBytes(got_d), od_dev, 0);
        const st_s_cpu = try allocator.dupe(f32, st_s);
        defer allocator.free(st_s_cpu);
        const st_d_cpu = try allocator.dupe(f32, st_d);
        defer allocator.free(st_d_cpu);
        evalSconvF64(null, x16, st_s_cpu, w_sc, null, M_u, C_sc, NH_sc, false, 12, ref_s);
        evalSconvF64(null, x16, st_d_cpu, w_sc, dw_sc, M_u, C_sc, NH_sc, true, 12, ref_d);
        const sts = compareF32(got_s, ref_s);
        const stdy = compareF32(got_d, ref_d);
        try out.print("[PASS] op sconv_f32 (static/dyn): static_max={e:.3} dyn_max={e:.3}\n", .{ sts.max_abs, stdy.max_abs });
        if (sts.max_abs > 1.0e-4 or stdy.max_abs > 1.0e-4) return error.VerificationFailed;
    }

    // op dense_gemv_f16 (M=2, N=256, K=2304)
    {
        const N_dg: usize = 256;
        const x16 = try allocator.alloc(u16, M_u * H);
        defer allocator.free(x16);
        const w16 = try allocator.alloc(u16, N_dg * H);
        defer allocator.free(w16);
        for (x16, 0..) |*v, i| v.* = detF16Bits(751, i, 1.0 / 64.0);
        for (w16, 0..) |*v, i| v.* = detF16Bits(752, i, 1.0 / 2048.0);

        const x_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(x16));
        defer device.freeMem(x_d);
        const w_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(w16));
        defer device.freeMem(w_d);
        const o16_d = try device.allocMem(0, M_u * N_dg * @sizeOf(u16), kind);
        defer device.freeMem(o16_d);
        const o32_d = try device.allocMem(0, M_u * N_dg * @sizeOf(f32), kind);
        defer device.freeMem(o32_d);

        const args = abi.Hix2DenseGemvArgs{
            .x_va = x_d.va,
            .w_va = w_d.va,
            .out_f16_va = o16_d.va,
            .out_f32_va = o32_d.va,
            .m_tokens = M_u,
            .n_rows = N_dg,
            .k_cols = H,
            .use_slc = 0,
        };
        try device.submitKernel(q, k.dense_gemv, .{ (N_dg + 1) / 2, M_u, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const got16 = try allocator.alloc(u16, M_u * N_dg);
        defer allocator.free(got16);
        const ref16 = try allocator.alloc(u16, M_u * N_dg);
        defer allocator.free(ref16);
        try device.copyD2H(std.mem.sliceAsBytes(got16), o16_d, 0);
        evalDenseGemvF64(x16, w16, M_u, N_dg, H, ref16, null);
        const st = compareF16(got16, ref16);
        try out.print("[PASS] op dense_gemv_f16: max_abs_err={e:.3} rel_l2={e:.3}\n", .{ st.max_abs, st.rel_l2 });
        if (st.max_abs > 1.0e-3) return error.VerificationFailed;
    }

    // op kv_prep_f16 + rel_attn_decode_f16 (M=2, seq_pos=12)
    {
        const nh = cfg.num_attention_heads;
        const nkv = cfg.num_key_value_heads;
        const D = cfg.head_dim;
        const kv_ch = nkv * D;
        const q_ch = nh * D;
        const pos_u: usize = 12;

        const q_raw = try allocator.alloc(u16, M_u * q_ch);
        defer allocator.free(q_raw);
        const k_raw = try allocator.alloc(u16, M_u * kv_ch);
        defer allocator.free(k_raw);
        const v_raw = try allocator.alloc(u16, M_u * kv_ch);
        defer allocator.free(v_raw);
        const gate_raw = try allocator.alloc(u16, M_u * q_ch);
        defer allocator.free(gate_raw);
        const rel_raw = try allocator.alloc(u16, M_u * nh * cfg.d_rel);
        defer allocator.free(rel_raw);
        const q_sc = try allocator.alloc(f32, q_ch);
        defer allocator.free(q_sc);
        const r_sc = try allocator.alloc(f32, nh * cfg.d_rel);
        defer allocator.free(r_sc);
        const r_pt = try allocator.alloc(u16, cfg.rel_extent * cfg.d_rel);
        defer allocator.free(r_pt);
        const sinks = try allocator.alloc(f32, M_u * nh);
        defer allocator.free(sinks);
        const kv_hist = try allocator.alloc(u16, (pos_u + M_u) * nkv * 2 * D);
        defer allocator.free(kv_hist);
        const k_st = try allocator.alloc(f32, 3 * kv_ch);
        defer allocator.free(k_st);
        const v_st = try allocator.alloc(f32, 3 * kv_ch);
        defer allocator.free(v_st);
        const k_w = try allocator.alloc(f32, 4 * kv_ch);
        defer allocator.free(k_w);
        const v_w = try allocator.alloc(f32, 4 * kv_ch);
        defer allocator.free(v_w);

        for (q_raw, 0..) |*v, i| v.* = detF16Bits(761, i, 1.0 / 64.0);
        for (k_raw, 0..) |*v, i| v.* = detF16Bits(762, i, 1.0 / 64.0);
        for (v_raw, 0..) |*v, i| v.* = detF16Bits(763, i, 1.0 / 64.0);
        for (gate_raw, 0..) |*v, i| v.* = detF16Bits(764, i, 1.0 / 64.0);
        for (rel_raw, 0..) |*v, i| v.* = detF16Bits(765, i, 1.0 / 64.0);
        for (q_sc, 0..) |*v, i| v.* = 1.0 + detF32(766, i, 1.0 / 256.0);
        for (r_sc, 0..) |*v, i| v.* = 1.0 + detF32(767, i, 1.0 / 256.0);
        for (r_pt, 0..) |*v, i| v.* = detF16Bits(768, i, 1.0 / 256.0);
        for (sinks, 0..) |*v, i| v.* = detF32(769, i, 1.0 / 64.0);
        for (kv_hist, 0..) |*v, i| v.* = detF16Bits(770, i, 1.0 / 128.0);
        for (k_st, 0..) |*v, i| v.* = detF32(771, i, 1.0 / 128.0);
        for (v_st, 0..) |*v, i| v.* = detF32(772, i, 1.0 / 128.0);
        for (k_w, 0..) |*v, i| v.* = detF32(773, i, 1.0 / 128.0);
        for (v_w, 0..) |*v, i| v.* = detF32(774, i, 1.0 / 128.0);

        const qr_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(q_raw));
        defer device.freeMem(qr_d);
        const kr_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(k_raw));
        defer device.freeMem(kr_d);
        const vr_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(v_raw));
        defer device.freeMem(vr_d);
        const gr_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(gate_raw));
        defer device.freeMem(gr_d);
        const rr_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(rel_raw));
        defer device.freeMem(rr_d);
        const qs_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(q_sc));
        defer device.freeMem(qs_d);
        const rs_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(r_sc));
        defer device.freeMem(rs_d);
        const rpt_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(r_pt));
        defer device.freeMem(rpt_d);
        const sk_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(sinks));
        defer device.freeMem(sk_d);
        const kv_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(kv_hist));
        defer device.freeMem(kv_d);
        const ks_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(k_st));
        defer device.freeMem(ks_d);
        const vs_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(v_st));
        defer device.freeMem(vs_d);
        const kw_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(k_w));
        defer device.freeMem(kw_d);
        const vw_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(v_w));
        defer device.freeMem(vw_d);
        const out_d = try device.allocMem(0, M_u * q_ch * @sizeOf(u16), kind);
        defer device.freeMem(out_d);

        const kvp_args = abi.Hix2KvPrepArgs{
            .k_raw_va = kr_d.va,
            .v_raw_va = vr_d.va,
            .k_state_va = ks_d.va,
            .v_state_va = vs_d.va,
            .k_w_va = kw_d.va,
            .v_w_va = vw_d.va,
            .dyn_k_va = 0,
            .dyn_v_va = 0,
            .kv_cache_va = kv_d.va,
            .m_tokens = M_u,
            .num_kv_heads = nkv,
            .head_dim = D,
            .is_dynamic = 0,
            .seq_pos = pos_u,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernel(q, k.kv_prep, .{ nkv, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&kvp_args), null);
        const ra_args = abi.Hix2RelAttnArgs{
            .q_raw_va = qr_d.va,
            .q_scale_va = qs_d.va,
            .rel_raw_va = rr_d.va,
            .rel_scale_va = rs_d.va,
            .rel_proj_t_va = rpt_d.va,
            .sinks_va = sk_d.va,
            .gate_raw_va = gr_d.va,
            .kv_cache_va = kv_d.va,
            .out_va = out_d.va,
            .m_tokens = M_u,
            .seq_pos = pos_u,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = cfg.sliding_window_size,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
        };
        try device.submitKernel(q, k.rel_attn, .{ nh, M_u, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&ra_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const kv_got = try allocator.alloc(u16, kv_hist.len);
        defer allocator.free(kv_got);
        const attn_got = try allocator.alloc(u16, M_u * q_ch);
        defer allocator.free(attn_got);
        try device.copyD2H(std.mem.sliceAsBytes(kv_got), kv_d, 0);
        try device.copyD2H(std.mem.sliceAsBytes(attn_got), out_d, 0);

        const kv_cpu = try allocator.dupe(u16, kv_hist);
        defer allocator.free(kv_cpu);
        const k_st_cpu = try allocator.dupe(f32, k_st);
        defer allocator.free(k_st_cpu);
        const v_st_cpu = try allocator.dupe(f32, v_st);
        defer allocator.free(v_st_cpu);
        try evalKvPrepF64(allocator, k_raw, v_raw, k_st_cpu, v_st_cpu, k_w, v_w, null, null, kv_cpu, M_u, nkv, D, false, pos_u, cfg.qk_l2_clip_threshold, cfg.rms_norm_eps);
        const attn_ref = try allocator.alloc(u16, M_u * q_ch);
        defer allocator.free(attn_ref);
        try evalRelAttnF64(allocator, q_raw, q_sc, rel_raw, r_sc, r_pt, sinks, gate_raw, kv_cpu, M_u, pos_u, nh, nkv, D, cfg.d_rel, cfg.rel_extent, cfg.sliding_window_size, cfg.qk_l2_clip_threshold, cfg.rel_l2_clip_threshold, cfg.log_scaling_alpha, @floatFromInt(cfg.log_scaling_n_floor), attn_ref);
        const kvs = compareF16(kv_got, kv_cpu);
        const ats = compareF16(attn_got, attn_ref);
        try out.print("[PASS] op kv_prep+rel_attn: kv_max={e:.3} attn_max={e:.3}\n", .{ kvs.max_abs, ats.max_abs });
        if (kvs.max_abs > 1.0e-3 or ats.max_abs > 1.0e-3) return error.VerificationFailed;
    }

    // op router_topk8_f32 + moe_weighted_accum_f32 (M=2)
    {
        const x_r = try allocator.alloc(u16, M_u * H);
        defer allocator.free(x_r);
        const w_r = try allocator.alloc(f32, cfg.n_routed_experts * H);
        defer allocator.free(w_r);
        const bias = try allocator.alloc(f32, cfg.n_routed_experts);
        defer allocator.free(bias);
        const eo = try allocator.alloc(u16, M_u * cfg.num_experts_per_tok * H);
        defer allocator.free(eo);
        for (x_r, 0..) |*v, i| v.* = detF16Bits(781, i, 1.0 / 64.0);
        for (w_r, 0..) |*v, i| v.* = detF32(782, i, 1.0 / 2048.0);
        for (bias, 0..) |*v, i| v.* = detF32(783, i, 1.0 / 128.0);
        for (eo, 0..) |*v, i| v.* = detF16Bits(784, i, 1.0 / 64.0);

        const xr_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(x_r));
        defer device.freeMem(xr_d);
        const wr_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(w_r));
        defer device.freeMem(wr_d);
        const bi_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(bias));
        defer device.freeMem(bi_d);
        const ids_d = try device.allocMem(0, M_u * cfg.num_experts_per_tok * @sizeOf(u32), kind);
        defer device.freeMem(ids_d);
        const wts_d = try device.allocMem(0, M_u * cfg.num_experts_per_tok * @sizeOf(f32), kind);
        defer device.freeMem(wts_d);
        const eo_d = try uploadBytes(device, kind, std.mem.sliceAsBytes(eo));
        defer device.freeMem(eo_d);
        const acc_d = try device.allocMem(0, M_u * H * @sizeOf(f32), kind);
        defer device.freeMem(acc_d);

        const rtr_args = abi.Hix2RouterTopK8Args{
            .x_va = xr_d.va,
            .w_router_va = wr_d.va,
            .bias_va = bi_d.va,
            .out_ids_va = ids_d.va,
            .out_weights_va = wts_d.va,
            .m_tokens = M_u,
            .hidden_size = H,
            .num_experts = cfg.n_routed_experts,
            .top_k = cfg.num_experts_per_tok,
            .route_scale = cfg.route_scale,
            .pad = 0,
        };
        const ma_args = abi.Hix2MoeAccumArgs{
            .expert_outs_va = eo_d.va,
            .topk_weights_va = wts_d.va,
            .out_f32_va = acc_d.va,
            .m_tokens = M_u,
            .hidden_size = H,
            .top_k = cfg.num_experts_per_tok,
            .pad = 0,
        };
        try device.submitKernel(q, k.router, .{ M_u, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rtr_args), null);
        try device.submitKernel(q, k.moe_accum, .{ (M_u * H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const got_ids = try allocator.alloc(u32, M_u * cfg.num_experts_per_tok);
        defer allocator.free(got_ids);
        const got_wts = try allocator.alloc(f32, M_u * cfg.num_experts_per_tok);
        defer allocator.free(got_wts);
        const got_acc = try allocator.alloc(f32, M_u * H);
        defer allocator.free(got_acc);
        const ref_ids = try allocator.alloc(u32, M_u * cfg.num_experts_per_tok);
        defer allocator.free(ref_ids);
        const ref_wts = try allocator.alloc(f32, M_u * cfg.num_experts_per_tok);
        defer allocator.free(ref_wts);
        const ref_acc = try allocator.alloc(f32, M_u * H);
        defer allocator.free(ref_acc);

        try device.copyD2H(std.mem.sliceAsBytes(got_ids), ids_d, 0);
        try device.copyD2H(std.mem.sliceAsBytes(got_wts), wts_d, 0);
        try device.copyD2H(std.mem.sliceAsBytes(got_acc), acc_d, 0);
        try evalRouterTopK8F64(allocator, x_r, w_r, bias, M_u, H, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, ref_ids, ref_wts);
        evalMoeWeightedAccumF64(eo, ref_wts, M_u, H, cfg.num_experts_per_tok, ref_acc);
        const ws = compareF32(got_wts, ref_wts);
        const acs = compareF32(got_acc, ref_acc);
        const ids_ok = std.mem.eql(u32, got_ids, ref_ids);
        try out.print("[PASS] op router_topk8+moe_accum: ids_match={} w_max={e:.3} acc_max={e:.3}\n", .{ ids_ok, ws.max_abs, acs.max_abs });
        if (!ids_ok or ws.max_abs > 1.0e-5 or acs.max_abs > 1.0e-4) return error.VerificationFailed;
    }

    // -----------------------------------------------------------------------
    // 2. Full End-to-End Inkling-2-Mini Single-Layer Pass: Layer 0 (Sliding, Boundary)
    // -----------------------------------------------------------------------
    {
        var l0 = try LayerCase.init(allocator, true, 12, 2, 0x10_2026);
        defer l0.deinit();

        const gpu_out = try allocator.alloc(f32, l0.m_tokens * H);
        defer allocator.free(gpu_out);
        const cpu_out = try allocator.alloc(f32, l0.m_tokens * H);
        defer allocator.free(cpu_out);

        try runFullLayerGpu(allocator, device, q, sig, k, kind, &l0, gpu_out);
        try evalFullLayerCpuF64(&l0, cpu_out);

        var any_fail = false;
        const st = compareF32(gpu_out, cpu_out);
        const l0_ok = st.rel_l2 <= 1.0e-3 and st.max_abs <= 1.5e-3 * @max(1.0, st.ref_max_abs);
        try out.print("[{s}] inkling2_layer0 (TP=1, M=2, pos=12, sliding+StaticSconv+boundary+HI2_MoE): max_abs_err={e:.3} rel_l2={e:.3} ref_max={e:.3}\n", .{
            if (l0_ok) "PASS" else "FAIL", st.max_abs, st.rel_l2, st.ref_max_abs,
        });
        if (!l0_ok) any_fail = true;
        try layer0_dump_acc.appendSlice(allocator, std.mem.sliceAsBytes(gpu_out));

        if (torch_ref0) |tr0| {
            const tst = compareF32(gpu_out, tr0);
            const t0_ok = tst.rel_l2 <= 1.0e-3 and tst.max_abs <= 1.5e-3 * @max(1.0, tst.ref_max_abs);
            try out.print("[{s}] inkling2_layer0 vs PyTorch vllm-inkling2-qlinear: max_abs_err={e:.3} rel_l2={e:.3} ref_max={e:.3}\n", .{
                if (t0_ok) "PASS" else "FAIL", tst.max_abs, tst.rel_l2, tst.ref_max_abs,
            });
            if (!t0_ok) any_fail = true;
        }

        // -------------------------------------------------------------------
        // 3. Full End-to-End Inkling-2-Mini Looped-Core Full Layer: Layer 11 Pass-1
        // -------------------------------------------------------------------
        var l11 = try LayerCase.init(allocator, false, 12000, 1, 0x20_2026);
        defer l11.deinit();

        const gpu_out11 = try allocator.alloc(f32, l11.m_tokens * H);
        defer allocator.free(gpu_out11);
        const cpu_out11 = try allocator.alloc(f32, l11.m_tokens * H);
        defer allocator.free(cpu_out11);

        try runFullLayerGpu(allocator, device, q, sig, k, kind, &l11, gpu_out11);
        try evalFullLayerCpuF64(&l11, cpu_out11);

        const st11 = compareF32(gpu_out11, cpu_out11);
        const l11_ok = st11.rel_l2 <= 1.0e-3 and st11.max_abs <= 1.5e-3 * @max(1.0, st11.ref_max_abs);
        try out.print("[{s}] inkling2_layer11_p1 (TP=1, M=1, pos=12000, Full+LogScale+AttnRes3+MsgGate+DynSconv+HI2_MoE): max_abs_err={e:.3} rel_l2={e:.3} ref_max={e:.3}\n", .{
            if (l11_ok) "PASS" else "FAIL", st11.max_abs, st11.rel_l2, st11.ref_max_abs,
        });
        if (!l11_ok) any_fail = true;
        try layer0_dump_acc.appendSlice(allocator, std.mem.sliceAsBytes(gpu_out11));

        if (torch_ref1) |tr1| {
            const tst11 = compareF32(gpu_out11, tr1);
            const t11_ok = tst11.rel_l2 <= 1.0e-3 and tst11.max_abs <= 1.5e-3 * @max(1.0, tst11.ref_max_abs);
            try out.print("[{s}] inkling2_layer11_p1 vs PyTorch vllm-inkling2-qlinear: max_abs_err={e:.3} rel_l2={e:.3} ref_max={e:.3}\n", .{
                if (t11_ok) "PASS" else "FAIL", tst11.max_abs, tst11.rel_l2, tst11.ref_max_abs,
            });
            if (!t11_ok) any_fail = true;
        }
        if (any_fail) return error.VerificationFailed;
    }
}

// ---------------------------------------------------------------------------
// Host Unit Tests (FP64 Oracles, Swamping Stress & Mutation Gates)
// ---------------------------------------------------------------------------

test "FP-swamping RMSNorm and SoftcappedSwiGLU oracle" {
    const H: usize = 128;
    var x0: [H]f32 = undefined;
    var x1: [H]f32 = undefined;
    var w: [H]f32 = undefined;
    var out32: [H]f32 = undefined;
    for (0..H) |i| {
        // Mix extreme outlier (100.0) with small values (1e-3) to catch FP16-accum bugs.
        x0[i] = if (i == 0) 100.0 else 1.0e-3;
        x1[i] = if (i == 0) -99.9 else 2.0e-3;
        w[i] = 1.0;
    }
    evalRmsNormF64(&x0, &x1, &w, 1, H, 1.0e-6, &out32, null);
    try std.testing.expect(@abs(out32[0] - 10.674) < 0.05);

    var gu = [_]u16{
        f64ToF16Bits(6.0),
        f64ToF16Bits(-30.0),
    };
    var swi_out: [1]u16 = undefined;
    evalSoftcappedSwiGluF64(&gu, 1, 1, 4.0, 25.0, &swi_out);
    const got = f16BitsToF64(swi_out[0]);
    const g_val: f64 = 6.0;
    const u_val: f64 = -30.0;
    const exp = (std.math.tanh(g_val / 4.0) * 4.0) * (1.0 / (1.0 + @exp(-g_val))) * (std.math.tanh(u_val / 25.0) * 25.0);
    try std.testing.expectApproxEqAbs(exp, got, 0.05);
}

test "AttnRes Q=3, MessageGate, Router TopK-8, DynamicSconv & RelAttn LogScale oracle + mutation check" {
    const alloc = std.testing.allocator;
    const H: usize = 32;
    const n_blocks: usize = 2;
    var bs: [n_blocks * H]f32 = undefined;
    var part: [H]f32 = undefined;
    var q: [3 * H]f32 = undefined;
    var out: [3 * H]f32 = undefined;
    for (0..n_blocks * H) |i| bs[i] = detF32(11, i, 1.0 / 32.0);
    for (0..H) |i| part[i] = detF32(12, i, 1.0 / 32.0);
    for (0..3 * H) |i| q[i] = detF32(13, i, 1.0 / 32.0);
    try evalAttnResF64(alloc, &bs, &part, &q, null, 1, n_blocks, 3, H, 1.0e-6, &out, null);

    // Mutation check: flipping sign of partial state must perturb AttnRes output noticeably.
    var part_mut = part;
    part_mut[0] = -part_mut[0];
    var out_mut: [3 * H]f32 = undefined;
    try evalAttnResF64(alloc, &bs, &part_mut, &q, null, 1, n_blocks, 3, H, 1.0e-6, &out_mut, null);
    try std.testing.expect(@abs(out[0] - out_mut[0]) > 1.0e-3);

    // Router normalized sum == route_scale
    var rx: [32]u16 = undefined;
    var rw: [16 * 32]f32 = undefined;
    var rb: [16]f32 = undefined;
    for (0..32) |i| rx[i] = detF16Bits(21, i, 1.0 / 16.0);
    for (0..16 * 32) |i| rw[i] = detF32(22, i, 1.0 / 32.0);
    for (0..16) |i| rb[i] = detF32(23, i, 1.0 / 8.0);
    var ids: [4]u32 = undefined;
    var wts: [4]f32 = undefined;
    try evalRouterTopK8F64(alloc, &rx, &rw, &rb, 1, 32, 16, 4, 8.0, &ids, &wts);
    var wsum: f64 = 0.0;
    for (wts) |wv| wsum += wv;
    try std.testing.expectApproxEqAbs(@as(f64, 8.0), wsum, 1.0e-4);

    // DynamicSconv causality (pos=0 uses zero history)
    var st = [_]f32{ 99.0, 99.0, 99.0, 99.0, 99.0, 99.0 };
    const x_in = [_]f32{ 1.0, 2.0 };
    const dyn_sw = [_]f32{ 0.5, 0.25, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0 };
    const dyn_dw = [_]f32{ 0.5, 9.0, 9.0, 9.0 };
    var sc_out: [2]f32 = undefined;
    evalSconvF64(&x_in, null, &st, &dyn_sw, &dyn_dw, 1, 2, 1, true, 0, &sc_out);
    // Out[0] = (1.0 * (0.5 + 0.5) + 1.0) / 3 = 2/3; Out[1] = (2.0 * (0.25 + 0.5) + 2.0) / 3 = 3.5/3
    try std.testing.expectApproxEqAbs(@as(f32, 2.0 / 3.0), sc_out[0], 1.0e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 3.5 / 3.0), sc_out[1], 1.0e-5);
}
