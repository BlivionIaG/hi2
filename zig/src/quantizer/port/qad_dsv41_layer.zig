// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Single DeepSeek-V4.1 decoder-layer QAD forward/backward on synthetic shapes.
//!
//! Scope (one decoder layer, no full model / checkpoint loader / CLI):
//! - RMSNorm (input, q-lora, kv-lora, post-attention) with frozen norm weights.
//! - MLA projections q_a / q_b / kv_a / kv_b and grouped o projection
//!   (o_a per group + o_b), all as `qad_v6.QadLinear` (fake-quant weights and
//!   activations through the existing v6 RFS/rotation/LUT primitives).
//! - Half-split RoPE on the q/k rope slices and causal sliding-window attention.
//! - 8 synthetic routed experts (top-2 by default; 384/6 in the real config)
//!   via `qad_v6.BatchedExpertsV6` plus one dense shared SwiGLU expert.
//! - Residual connections, sqrt-softplus router scoring with optional
//!   e_score correction bias, top-k probability normalization and
//!   routed scaling factor.
//! - A dense full-precision-weight teacher snapshot (`TeacherLayer`) for the
//!   teacher target; student fake-quant forward vs teacher target MSE loss;
//!   reverse-mode gradients for every dense row scale, dense p3sum LUT
//!   (cb3_a / cb3_b), expert row scales, and the input hidden state.
//! - `qad_v6.AdamW` optimizer spec collection and three-step optimization.
//!
//! Why padded input widths: `qad_v6.QadLinear` / `V6TensorView` require the
//! matrix column count to be a multiple of the 128-wide rotation tile and
//! `BatchedExpertsV6` requires all expert matrices to be batchable with the
//! same signatures. The synthetic geometry therefore pads every projection
//! inner dimension up to the next multiple of `rot_in` (128 by default) with
//! zeros and slices logical outputs back to the configured widths. This lets
//! the H=64 / kv_lora=32 / 8-expert synthetic config run exclusively through
//! the existing v6 primitives without changing them.
//!
//! Module gate (qad_v6 imports hi2_v6 / kir_compute / safetensors_write):
//!   zig test --dep hi2_v6 --dep kir_compute --dep safetensors_write \
//!     -Mroot=src/quantizer/port/qad_dsv41_layer.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Msafetensors_write=src/loader/safetensors_write.zig

const std = @import("std");
const Allocator = std.mem.Allocator;
const qad = @import("qad_v6.zig");
const hi2_v6 = @import("hi2_v6");

/// Codec used for dense plain8 projections.
const CID_PLAIN8: u8 = hi2_v6.PLAIN8_CODE_ID; // 23
/// `u24_p3sum_k3`: dense projections selected for trainable CB3 LUT gradients.
const CID_P3SUM: u8 = 16;
/// `u24_tri_f1_k2p75_d4`: batchable non-plain8 expert codec (row-scale grads).
const CID_EXPERT: u8 = 5;

pub const ScoringFunc = enum { sqrtsoftplus, sigmoid };

pub const Config = struct {
    hidden_size: usize = 64,
    num_heads: usize = 4,
    num_kv_heads: usize = 1,
    qk_nope_head_dim: usize = 16,
    qk_rope_head_dim: usize = 16,
    v_head_dim: usize = 32,
    q_lora_rank: usize = 32,
    kv_lora_rank: usize = 32,
    o_lora_rank: usize = 32,
    o_groups: usize = 2,
    moe_intermediate_size: usize = 64,
    num_shared_experts: usize = 1,
    shared_intermediate_size: ?usize = null,
    num_experts: usize = 8,
    top_k: usize = 2,
    sliding_window: usize = 128,
    rope_theta: f32 = 10000.0,
    position_offset: u32 = 0,
    rms_norm_eps: f32 = 1e-6,
    swiglu_limit: f32 = 10.0,
    routed_scaling_factor: f32 = 1.5,
    scoring: ScoringFunc = .sqrtsoftplus,
    norm_topk_prob: bool = true,
    rot_in: u32 = 128,
    col_seed: u32 = hi2_v6.SEED_COL,
    row_seed: u32 = hi2_v6.SEED_ROW_V6,
    /// RMS of the synthetic decoded weight matrices before row scaling.
    target_weight_rms: f32 = 0.08,
    seed: u32 = 0x5EED_1234,

    pub fn sharedInter(self: Config) usize {
        return self.shared_intermediate_size orelse self.moe_intermediate_size;
    }

    pub fn padCols(self: Config, n: usize) usize {
        const tile: usize = @intCast(self.rot_in);
        if (n == 0) return 0;
        return ((n + tile - 1) / tile) * tile;
    }

    pub fn qkDim(self: Config) usize {
        return self.qk_nope_head_dim + self.qk_rope_head_dim;
    }

    pub fn validate(self: Config) !void {
        if (self.rot_in != 128 and self.rot_in != 256 and self.rot_in != 512) return error.InvalidConfig;
        if (self.num_heads == 0 or self.num_kv_heads == 0) return error.InvalidConfig;
        if (self.hidden_size == 0 or self.hidden_size % 16 != 0) return error.InvalidConfig;
        if (self.q_lora_rank == 0 or self.q_lora_rank % 16 != 0) return error.InvalidConfig;
        if (self.kv_lora_rank == 0) return error.InvalidConfig;
        if (self.o_lora_rank == 0 or self.o_groups == 0) return error.InvalidConfig;
        if (self.num_heads % self.o_groups != 0) return error.InvalidConfig;
        if (self.o_lora_rank % self.o_groups != 0) return error.InvalidConfig;
        const group_rank = self.o_lora_rank / self.o_groups;
        if (group_rank == 0 or group_rank % 16 != 0) return error.InvalidConfig;
        if (self.qk_nope_head_dim == 0 or self.qk_rope_head_dim == 0 or self.v_head_dim == 0) return error.InvalidConfig;
        if (self.qk_rope_head_dim % 2 != 0) return error.InvalidConfig;
        const q_rows = self.num_heads * self.qkDim();
        if (q_rows % 16 != 0) return error.InvalidConfig;
        const kv_b_rows = self.num_heads * (self.qk_nope_head_dim + self.v_head_dim);
        if (kv_b_rows % 16 != 0) return error.InvalidConfig;
        const kv_a_rows = self.kv_lora_rank + self.qk_rope_head_dim;
        if (kv_a_rows % 16 != 0) return error.InvalidConfig;
        if (self.moe_intermediate_size == 0) return error.InvalidConfig;
        if (self.num_shared_experts != 1) return error.UnsupportedSharedExperts;
        const shared_inter = self.sharedInter();
        if (shared_inter == 0 or shared_inter % 16 != 0) return error.InvalidConfig;
        if (self.num_experts == 0 or self.top_k == 0 or self.top_k > self.num_experts) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.swiglu_limit) or self.swiglu_limit <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.routed_scaling_factor)) return error.InvalidConfig;
        if (!std.math.isFinite(self.target_weight_rms) or self.target_weight_rms <= 0.0) return error.InvalidConfig;
    }
};

const Shape = struct {
    hidden: usize,
    pad_hidden: usize,
    q_lora: usize,
    pad_q_lora: usize,
    kv_lora: usize,
    pad_kv_lora: usize,
    o_lora: usize,
    pad_o_lora: usize,
    o_groups: usize,
    group_heads: usize,
    group_rank: usize,
    group_in: usize,
    pad_group_in: usize,
    shared_inter: usize,
    pad_shared_inter: usize,
    expert_h: usize,
    expert_inter: usize,
    qk_nope: usize,
    qk_rope: usize,
    qk_dim: usize,
    v_dim: usize,
    q_proj_rows: usize,
    kv_a_rows: usize,
    kv_b_rows: usize,
    num_heads: usize,
    num_kv_heads: usize,
    num_experts: usize,
    top_k: usize,

    fn fromConfig(cfg: Config) Shape {
        const qk_nope = cfg.qk_nope_head_dim;
        const qk_rope = cfg.qk_rope_head_dim;
        const qk_dim = qk_nope + qk_rope;
        const group_heads = cfg.num_heads / cfg.o_groups;
        const group_rank = cfg.o_lora_rank / cfg.o_groups;
        const group_in = group_heads * cfg.v_head_dim;
        const shared_inter = cfg.sharedInter();
        return .{
            .hidden = cfg.hidden_size,
            .pad_hidden = cfg.padCols(cfg.hidden_size),
            .q_lora = cfg.q_lora_rank,
            .pad_q_lora = cfg.padCols(cfg.q_lora_rank),
            .kv_lora = cfg.kv_lora_rank,
            .pad_kv_lora = cfg.padCols(cfg.kv_lora_rank),
            .o_lora = cfg.o_lora_rank,
            .pad_o_lora = cfg.padCols(cfg.o_lora_rank),
            .o_groups = cfg.o_groups,
            .group_heads = group_heads,
            .group_rank = group_rank,
            .group_in = group_in,
            .pad_group_in = cfg.padCols(group_in),
            .shared_inter = shared_inter,
            .pad_shared_inter = cfg.padCols(shared_inter),
            .expert_h = cfg.padCols(cfg.hidden_size),
            .expert_inter = cfg.padCols(cfg.moe_intermediate_size),
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .qk_dim = qk_dim,
            .v_dim = cfg.v_head_dim,
            .q_proj_rows = cfg.num_heads * qk_dim,
            .kv_a_rows = cfg.kv_lora_rank + qk_rope,
            .kv_b_rows = cfg.num_heads * (qk_nope + cfg.v_head_dim),
            .num_heads = cfg.num_heads,
            .num_kv_heads = cfg.num_kv_heads,
            .num_experts = cfg.num_experts,
            .top_k = cfg.top_k,
        };
    }
};

// ---------------------------------------------------------------------------
// Small deterministic synthetic tensor packers for V6TensorView
// ---------------------------------------------------------------------------

const SynthPacked = struct {
    allocator: Allocator,
    codes: []u32,
    tile_off: []u32,
    tile_ids: []u8,
    row_scale: []f32,

    fn deinit(self: *SynthPacked) void {
        self.allocator.free(self.codes);
        self.allocator.free(self.tile_off);
        self.allocator.free(self.tile_ids);
        self.allocator.free(self.row_scale);
        self.* = undefined;
    }
};

fn mix32(x: u32) u32 {
    var h = x;
    h ^= h >> 16;
    h *%= 0x7FEB352D;
    h ^= h >> 15;
    h *%= 0x846CA68B;
    h ^= h >> 16;
    return h;
}

fn packSyntheticTensor(
    allocator: Allocator,
    rows: usize,
    cols: usize,
    cid: u8,
    seed: u32,
) !SynthPacked {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 16 != 0) return error.InvalidMatrixShape;
    const spec = try hi2_v6.codeSpec(cid);
    const n_words: usize = spec.n_words;
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_tiles = n_rt * n_kt;
    const codes = try allocator.alloc(u32, n_tiles * n_words);
    errdefer allocator.free(codes);
    for (codes, 0..) |*w, i| {
        w.* = mix32(seed +% @as(u32, @intCast(i)) *% 0x9E3779B9 +% 0x85EBCA6B);
    }
    if (cid == CID_PLAIN8) {
        // Pack deterministic i8 codes in the plain8 16x16 tile layout.
        for (codes) |*w| w.* = 0;
        for (0..n_tiles) |ti| {
            const rt = ti / n_kt;
            const kt = ti % n_kt;
            const base_tile = ti * n_words;
            for (0..256) |p| {
                const rr = p / 16;
                const cc = p % 16;
                const r = rt * 16 + rr;
                const c = kt * 16 + cc;
                const h = mix32(seed +% @as(u32, @intCast(r * 131 + c * 17 + 7)));
                const qv: i32 = @as(i32, @intCast(h % 251)) - 125;
                const b: u32 = @as(u8, @bitCast(@as(i8, @intCast(qv))));
                codes[base_tile + p / 4] |= b << @intCast(8 * (p % 4));
            }
        }
    }
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);
    for (0..n_tiles + 1) |ti| tile_off[ti] = @intCast(ti * n_words);
    const tile_ids = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(tile_ids);
    @memset(tile_ids, cid);
    const row_scale = try allocator.alloc(f32, rows);
    errdefer allocator.free(row_scale);
    for (row_scale, 0..) |*v, r| {
        const phase: f32 = @as(f32, @floatFromInt((r * 13 + @as(usize, seed % 97)) % 31)) * 0.1;
        v.* = 1.0 + 0.05 * @sin(phase);
    }
    return .{
        .allocator = allocator,
        .codes = codes,
        .tile_off = tile_off,
        .tile_ids = tile_ids,
        .row_scale = row_scale,
    };
}

fn initSynthQadLinear(
    allocator: Allocator,
    cfg: Config,
    rows: usize,
    padded_cols: usize,
    cid: u8,
    seed: u32,
    tune_cb3: bool,
) !qad.QadLinear {
    var pk = try packSyntheticTensor(allocator, rows, padded_cols, cid, seed);
    defer pk.deinit();
    const view = qad.V6TensorView{
        .rows = rows,
        .cols = padded_cols,
        .codes = pk.codes,
        .tile_off = pk.tile_off,
        .tile_code_id = pk.tile_ids,
        .row_scale = pk.row_scale,
        .rot_in = cfg.rot_in,
        .rot_out = 1,
        .outer_svh = true,
        .col_seed = cfg.col_seed,
        .row_seed = cfg.row_seed,
        .col_off = 0,
        .row_off = 0,
    };
    var qm = try qad.QadLinear.init(allocator, view, .{
        .rfs_a = qad.QAD_RFS_A,
        .tune_cb3 = tune_cb3,
        .precache_weight_f32 = true,
    });
    errdefer qm.deinit();

    const n = rows * padded_cols;
    const w = try allocator.alloc(f32, n);
    defer allocator.free(w);
    try qm.buildEffectiveWeight(w);
    var sumsq: f64 = 0.0;
    for (w) |val| {
        const vf: f64 = @floatCast(val);
        sumsq += vf * vf;
    }
    const rms: f64 = @sqrt(sumsq / @as(f64, @floatFromInt(n)));
    if (rms > 0.0 and std.math.isFinite(rms)) {
        const factor: f32 = @floatCast(@as(f64, cfg.target_weight_rms) / rms);
        for (qm.row_scale) |*rs| rs.* *= factor;
    }
    return qm;
}

fn allocNormWeight(allocator: Allocator, n: usize, seed: u32) ![]f32 {
    const w = try allocator.alloc(f32, n);
    for (w, 0..) |*v, i| {
        const h = mix32(seed +% @as(u32, @intCast(i)) *% 0x9E3779B9);
        const u: f32 = @as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0;
        v.* = 1.0 + 0.04 * (u - 0.5);
    }
    return w;
}

fn allocRouterWeight(allocator: Allocator, num_experts: usize, hidden: usize, seed: u32) ![]f32 {
    const w = try allocator.alloc(f32, num_experts * hidden);
    for (w, 0..) |*v, i| {
        const h1 = mix32(seed +% @as(u32, @intCast(i)) *% 0x9E3779B9 +% 1);
        const h2 = mix32(seed +% @as(u32, @intCast(i)) *% 0x85EBCA6B +% 3);
        const v1: f32 = @as(f32, @floatFromInt(h1 & 0xFFFF)) / 32767.5 - 1.0;
        const v2: f32 = @as(f32, @floatFromInt(h2 & 0xFFFF)) / 32767.5 - 1.0;
        v.* = 0.08 * v1 + 0.04 * v2;
    }
    return w;
}

// ---------------------------------------------------------------------------
// Local differentiable ops (RMSNorm, RoPE, causal sliding SDPA)
// ---------------------------------------------------------------------------

const RmsNormCache = struct {
    allocator: Allocator,
    rows: usize,
    cols: usize,
    eps: f32,
    x: []f32,
    inv_rms: []f32,
    w: []const f32,

    fn deinit(self: *RmsNormCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.inv_rms);
        self.* = undefined;
    }
};

fn rmsNormRows(
    out: []f32,
    x: []const f32,
    w: []const f32,
    rows: usize,
    cols: usize,
    eps: f32,
    inv_rms_out: ?[]f32,
) void {
    const cols_f: f64 = @floatFromInt(cols);
    const eps_f: f64 = @floatCast(eps);
    for (0..rows) |r| {
        const xr = x[r * cols ..][0..cols];
        var sumsq: f64 = 0.0;
        for (xr) |v| {
            const vf: f64 = @floatCast(v);
            sumsq += vf * vf;
        }
        const inv: f64 = 1.0 / @sqrt(sumsq / cols_f + eps_f);
        if (inv_rms_out) |ir| ir[r] = @floatCast(inv);
        const orow = out[r * cols ..][0..cols];
        for (0..cols) |i| {
            orow[i] = @floatCast(@as(f64, @floatCast(xr[i])) * inv * @as(f64, @floatCast(w[i])));
        }
    }
}

fn rmsNormForward(
    allocator: Allocator,
    x: []const f32,
    w: []const f32,
    rows: usize,
    cols: usize,
    eps: f32,
    cache: *RmsNormCache,
) ![]f32 {
    if (cols == 0 or x.len != rows * cols or w.len != cols) return error.InvalidShape;
    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    const x_copy = try allocator.dupe(f32, x);
    errdefer allocator.free(x_copy);
    const inv = try allocator.alloc(f32, rows);
    errdefer allocator.free(inv);
    rmsNormRows(out, x_copy, w, rows, cols, eps, inv);
    cache.* = .{
        .allocator = allocator,
        .rows = rows,
        .cols = cols,
        .eps = eps,
        .x = x_copy,
        .inv_rms = inv,
        .w = w,
    };
    return out;
}

fn rmsNormBackward(cache: *const RmsNormCache, grad_y: []const f32, grad_x: []f32) !void {
    if (grad_y.len != cache.rows * cache.cols or grad_x.len != grad_y.len) return error.InvalidShape;
    const cols_f: f64 = @floatFromInt(cache.cols);
    for (0..cache.rows) |r| {
        const xr = cache.x[r * cache.cols ..][0..cache.cols];
        const gr = grad_y[r * cache.cols ..][0..cache.cols];
        const o = grad_x[r * cache.cols ..][0..cache.cols];
        var dot: f64 = 0.0;
        for (0..cache.cols) |i| {
            dot += @as(f64, @floatCast(gr[i])) * @as(f64, @floatCast(cache.w[i])) * @as(f64, @floatCast(xr[i]));
        }
        const inv: f64 = @floatCast(cache.inv_rms[r]);
        const inv2: f64 = inv * inv;
        for (0..cache.cols) |i| {
            const gi: f64 = @floatCast(gr[i]);
            const xi: f64 = @floatCast(xr[i]);
            const wi: f64 = @floatCast(cache.w[i]);
            o[i] = @floatCast(inv * (gi * wi - xi * inv2 * dot / cols_f));
        }
    }
}

const RopeTable = struct {
    allocator: Allocator,
    tokens: usize,
    pairs: usize,
    cos: []f32,
    sin: []f32,

    fn deinit(self: *RopeTable) void {
        self.allocator.free(self.cos);
        self.allocator.free(self.sin);
        self.* = undefined;
    }
};

fn buildRopeTable(
    allocator: Allocator,
    tokens: usize,
    rope_dim: usize,
    theta: f32,
    position_offset: u32,
) !RopeTable {
    if (rope_dim == 0 or rope_dim % 2 != 0) return error.InvalidShape;
    const pairs = rope_dim / 2;
    const cos = try allocator.alloc(f32, tokens * pairs);
    errdefer allocator.free(cos);
    const sin = try allocator.alloc(f32, tokens * pairs);
    errdefer allocator.free(sin);
    const theta_f: f64 = @floatCast(theta);
    const dim_f: f64 = @floatFromInt(rope_dim);
    for (0..tokens) |t| {
        const pos: f64 = @floatFromInt(@as(u64, position_offset) + @as(u64, @intCast(t)));
        for (0..pairs) |i| {
            const exponent = -2.0 * @as(f64, @floatFromInt(i)) / dim_f;
            const freq = std.math.pow(f64, theta_f, exponent);
            const angle = pos * freq;
            cos[t * pairs + i] = @floatCast(@cos(angle));
            sin[t * pairs + i] = @floatCast(@sin(angle));
        }
    }
    return .{ .allocator = allocator, .tokens = tokens, .pairs = pairs, .cos = cos, .sin = sin };
}

/// Half-split RoPE on `x` laid out as [tokens, n_heads, rope_dim].
fn ropeForward(
    table: *const RopeTable,
    x: []const f32,
    n_heads: usize,
    out: []f32,
) void {
    const rope_dim = table.pairs * 2;
    const half = table.pairs;
    for (0..table.tokens) |t| {
        for (0..n_heads) |h| {
            const base = (t * n_heads + h) * rope_dim;
            for (0..half) |i| {
                const x0 = x[base + i];
                const x1 = x[base + i + half];
                const c = table.cos[t * half + i];
                const s = table.sin[t * half + i];
                out[base + i] = @floatCast(@as(f64, @floatCast(x0)) * @as(f64, @floatCast(c)) -
                    @as(f64, @floatCast(x1)) * @as(f64, @floatCast(s)));
                out[base + i + half] = @floatCast(@as(f64, @floatCast(x1)) * @as(f64, @floatCast(c)) +
                    @as(f64, @floatCast(x0)) * @as(f64, @floatCast(s)));
            }
        }
    }
}

fn ropeBackward(
    table: *const RopeTable,
    n_heads: usize,
    grad_out: []const f32,
    grad_x: []f32,
) void {
    const rope_dim = table.pairs * 2;
    const half = table.pairs;
    for (0..table.tokens) |t| {
        for (0..n_heads) |h| {
            const base = (t * n_heads + h) * rope_dim;
            for (0..half) |i| {
                const g0 = grad_out[base + i];
                const g1 = grad_out[base + i + half];
                const c = table.cos[t * half + i];
                const s = table.sin[t * half + i];
                grad_x[base + i] = @floatCast(@as(f64, @floatCast(g0)) * @as(f64, @floatCast(c)) +
                    @as(f64, @floatCast(g1)) * @as(f64, @floatCast(s)));
                grad_x[base + i + half] = @floatCast(-@as(f64, @floatCast(g0)) * @as(f64, @floatCast(s)) +
                    @as(f64, @floatCast(g1)) * @as(f64, @floatCast(c)));
            }
        }
    }
}

const SdpaCache = struct {
    allocator: Allocator,
    tokens: usize,
    n_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    window: usize,
    scale: f32,
    q: []f32,
    k: []f32,
    v: []f32,

    fn deinit(self: *SdpaCache) void {
        self.allocator.free(self.q);
        self.allocator.free(self.k);
        self.allocator.free(self.v);
        self.* = undefined;
    }
};

fn causalVisible(t: usize, kk: usize, window: usize) bool {
    if (kk > t) return false;
    if (window > 0 and t + 1 > window and kk < t + 1 - window) return false;
    return true;
}

fn sdpaForward(
    allocator: Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    tokens: usize,
    n_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    window: usize,
    scale: f32,
    cache: *SdpaCache,
) ![]f32 {
    if (tokens == 0 or n_heads == 0 or qk_dim == 0 or v_dim == 0) return error.InvalidShape;
    if (q.len != tokens * n_heads * qk_dim or k.len != q.len) return error.InvalidShape;
    if (v.len != tokens * n_heads * v_dim) return error.InvalidShape;
    const out = try allocator.alloc(f32, tokens * n_heads * v_dim);
    errdefer allocator.free(out);
    const q_copy = try allocator.dupe(f32, q);
    errdefer allocator.free(q_copy);
    const k_copy = try allocator.dupe(f32, k);
    errdefer allocator.free(k_copy);
    const v_copy = try allocator.dupe(f32, v);
    errdefer allocator.free(v_copy);
    const probs = try allocator.alloc(f64, tokens);
    defer allocator.free(probs);
    const scale_f: f64 = @floatCast(scale);
    for (0..tokens) |t| {
        for (0..n_heads) |h| {
            const q_off = (t * n_heads + h) * qk_dim;
            var max_s: f64 = -std.math.inf(f64);
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, window)) continue;
                const k_off = (kk * n_heads + h) * qk_dim;
                var dot: f64 = 0.0;
                for (0..qk_dim) |d| dot += @as(f64, @floatCast(q[q_off + d])) * @as(f64, @floatCast(k[k_off + d]));
                const s = dot * scale_f;
                if (s > max_s) max_s = s;
            }
            var sum_p: f64 = 0.0;
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, window)) continue;
                const k_off = (kk * n_heads + h) * qk_dim;
                var dot: f64 = 0.0;
                for (0..qk_dim) |d| dot += @as(f64, @floatCast(q[q_off + d])) * @as(f64, @floatCast(k[k_off + d]));
                const p = @exp(dot * scale_f - max_s);
                probs[kk] = p;
                sum_p += p;
            }
            const inv_sum = if (sum_p > 0.0) 1.0 / sum_p else 0.0;
            const o_off = (t * n_heads + h) * v_dim;
            for (0..v_dim) |d| {
                var acc: f64 = 0.0;
                for (0..t + 1) |kk| {
                    if (!causalVisible(t, kk, window)) continue;
                    const p = probs[kk] * inv_sum;
                    const v_off = (kk * n_heads + h) * v_dim;
                    acc += p * @as(f64, @floatCast(v[v_off + d]));
                }
                out[o_off + d] = @floatCast(acc);
            }
        }
    }
    cache.* = .{
        .allocator = allocator,
        .tokens = tokens,
        .n_heads = n_heads,
        .qk_dim = qk_dim,
        .v_dim = v_dim,
        .window = window,
        .scale = scale,
        .q = q_copy,
        .k = k_copy,
        .v = v_copy,
    };
    return out;
}

fn sdpaBackward(
    allocator: Allocator,
    cache: *const SdpaCache,
    grad_out: []const f32,
    grad_q: []f32,
    grad_k: []f32,
    grad_v: []f32,
) !void {
    const tokens = cache.tokens;
    const n_heads = cache.n_heads;
    const qk_dim = cache.qk_dim;
    const v_dim = cache.v_dim;
    if (grad_out.len != tokens * n_heads * v_dim or
        grad_q.len != tokens * n_heads * qk_dim or
        grad_k.len != grad_q.len or
        grad_v.len != grad_out.len) return error.InvalidShape;
    @memset(grad_q, 0.0);
    @memset(grad_k, 0.0);
    @memset(grad_v, 0.0);
    const probs = try allocator.alloc(f64, tokens);
    defer allocator.free(probs);
    const dprob = try allocator.alloc(f64, tokens);
    defer allocator.free(dprob);
    const scale_f: f64 = @floatCast(cache.scale);
    for (0..tokens) |t| {
        for (0..n_heads) |h| {
            const q_off = (t * n_heads + h) * qk_dim;
            const o_off = (t * n_heads + h) * v_dim;
            var max_s: f64 = -std.math.inf(f64);
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, cache.window)) continue;
                const k_off = (kk * n_heads + h) * qk_dim;
                var dot: f64 = 0.0;
                for (0..qk_dim) |d| dot += @as(f64, @floatCast(cache.q[q_off + d])) * @as(f64, @floatCast(cache.k[k_off + d]));
                const s = dot * scale_f;
                if (s > max_s) max_s = s;
            }
            var sum_p: f64 = 0.0;
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, cache.window)) continue;
                const k_off = (kk * n_heads + h) * qk_dim;
                var dot: f64 = 0.0;
                for (0..qk_dim) |d| dot += @as(f64, @floatCast(cache.q[q_off + d])) * @as(f64, @floatCast(cache.k[k_off + d]));
                const p = @exp(dot * scale_f - max_s);
                probs[kk] = p;
                sum_p += p;
            }
            const inv_sum = if (sum_p > 0.0) 1.0 / sum_p else 0.0;
            var weighted_dprob: f64 = 0.0;
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, cache.window)) continue;
                probs[kk] *= inv_sum;
                var dp: f64 = 0.0;
                const v_off = (kk * n_heads + h) * v_dim;
                for (0..v_dim) |d| {
                    dp += @as(f64, @floatCast(grad_out[o_off + d])) * @as(f64, @floatCast(cache.v[v_off + d]));
                }
                dprob[kk] = dp;
                weighted_dprob += probs[kk] * dp;
            }
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, cache.window)) continue;
                const ds = probs[kk] * (dprob[kk] - weighted_dprob) * scale_f;
                const k_off = (kk * n_heads + h) * qk_dim;
                const v_off = (kk * n_heads + h) * v_dim;
                for (0..qk_dim) |d| {
                    grad_q[q_off + d] = @floatCast(@as(f64, @floatCast(grad_q[q_off + d])) +
                        ds * @as(f64, @floatCast(cache.k[k_off + d])));
                    grad_k[k_off + d] = @floatCast(@as(f64, @floatCast(grad_k[k_off + d])) +
                        ds * @as(f64, @floatCast(cache.q[q_off + d])));
                }
                const p = probs[kk];
                for (0..v_dim) |d| {
                    grad_v[v_off + d] = @floatCast(@as(f64, @floatCast(grad_v[v_off + d])) +
                        p * @as(f64, @floatCast(grad_out[o_off + d])));
                }
            }
        }
    }
}

fn sdpaScaleFor(qk_dim: usize) f32 {
    return @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(qk_dim))));
}

// ---------------------------------------------------------------------------
// Student decoder layer
// ---------------------------------------------------------------------------

const ProjGrad = struct {
    scale_mult: []f32,
    cb3_a: [4]f32 = @splat(0.0),
    cb3_b: [4]f32 = @splat(0.0),
    has_cb3: bool = false,
};

fn initProjGrad(allocator: Allocator, qm: *const qad.QadLinear) !ProjGrad {
    const sm = try allocator.alloc(f32, qm.rows);
    errdefer allocator.free(sm);
    @memset(sm, 0.0);
    const has_cb3 = qm.idx6_u8 != null and qm.cb3_a_pos != null and qm.cb3_b_pos != null;
    return .{ .scale_mult = sm, .has_cb3 = has_cb3 };
}

fn passGrads(pg: *ProjGrad, grad_x: ?[]f32) qad.QadLinearGrads {
    return .{
        .scale_mult = pg.scale_mult,
        .cb3_a_pos = if (pg.has_cb3) @as(?*[4]f32, &pg.cb3_a) else null,
        .cb3_b_pos = if (pg.has_cb3) @as(?*[4]f32, &pg.cb3_b) else null,
        .grad_x = grad_x,
    };
}

fn appendLinearSpecs(
    allocator: Allocator,
    list: *std.ArrayList(qad.AdamWParamSpec),
    qm: *qad.QadLinear,
    pg: *ProjGrad,
    lr: f32,
) !void {
    try list.append(allocator, .{ .data = qm.scale_mult, .grad = pg.scale_mult, .lr = lr });
    if (pg.has_cb3) {
        const a_ptr: *[4]f32 = &qm.cb3_a_pos.?;
        const b_ptr: *[4]f32 = &qm.cb3_b_pos.?;
        try list.append(allocator, .{ .data = a_ptr[0..], .grad = pg.cb3_a[0..], .lr = lr });
        try list.append(allocator, .{ .data = b_ptr[0..], .grad = pg.cb3_b[0..], .lr = lr });
    }
}

pub const LayerGrads = struct {
    allocator: Allocator,
    tokens: usize,
    q_a: ProjGrad,
    q_b: ProjGrad,
    kv_a: ProjGrad,
    kv_b: ProjGrad,
    o_b: ProjGrad,
    o_a: []ProjGrad,
    shared_gate: ProjGrad,
    shared_up: ProjGrad,
    shared_down: ProjGrad,
    expert_scale_mult_gu: []f32,
    expert_scale_mult_dn: []f32,
    grad_hidden: []f32,

    pub fn init(allocator: Allocator, layer: *const Layer, tokens: usize) !LayerGrads {
        if (tokens == 0) return error.InvalidShape;
        var self: LayerGrads = undefined;
        self.allocator = allocator;
        self.tokens = tokens;

        self.q_a = try initProjGrad(allocator, &layer.q_a);
        errdefer allocator.free(self.q_a.scale_mult);
        self.q_b = try initProjGrad(allocator, &layer.q_b);
        errdefer allocator.free(self.q_b.scale_mult);
        self.kv_a = try initProjGrad(allocator, &layer.kv_a);
        errdefer allocator.free(self.kv_a.scale_mult);
        self.kv_b = try initProjGrad(allocator, &layer.kv_b);
        errdefer allocator.free(self.kv_b.scale_mult);
        self.o_b = try initProjGrad(allocator, &layer.o_b);
        errdefer allocator.free(self.o_b.scale_mult);

        const oa = try allocator.alloc(ProjGrad, layer.o_a.len);
        errdefer allocator.free(oa);
        var oa_built: usize = 0;
        errdefer for (0..oa_built) |i| allocator.free(oa[i].scale_mult);
        for (layer.o_a, 0..) |*qm, i| {
            oa[i] = try initProjGrad(allocator, qm);
            oa_built = i + 1;
        }
        self.o_a = oa;

        self.shared_gate = try initProjGrad(allocator, &layer.shared_gate);
        errdefer allocator.free(self.shared_gate.scale_mult);
        self.shared_up = try initProjGrad(allocator, &layer.shared_up);
        errdefer allocator.free(self.shared_up.scale_mult);
        self.shared_down = try initProjGrad(allocator, &layer.shared_down);
        errdefer allocator.free(self.shared_down.scale_mult);

        self.expert_scale_mult_gu = try allocator.alloc(f32, layer.batched.scale_mult_gu.len);
        errdefer allocator.free(self.expert_scale_mult_gu);
        @memset(self.expert_scale_mult_gu, 0.0);
        self.expert_scale_mult_dn = try allocator.alloc(f32, layer.batched.scale_mult_dn.len);
        errdefer allocator.free(self.expert_scale_mult_dn);
        @memset(self.expert_scale_mult_dn, 0.0);
        self.grad_hidden = try allocator.alloc(f32, tokens * layer.shape.hidden);
        errdefer allocator.free(self.grad_hidden);
        @memset(self.grad_hidden, 0.0);
        return self;
    }

    pub fn deinit(self: *LayerGrads) void {
        self.allocator.free(self.q_a.scale_mult);
        self.allocator.free(self.q_b.scale_mult);
        self.allocator.free(self.kv_a.scale_mult);
        self.allocator.free(self.kv_b.scale_mult);
        self.allocator.free(self.o_b.scale_mult);
        for (self.o_a) |pg| self.allocator.free(pg.scale_mult);
        self.allocator.free(self.o_a);
        self.allocator.free(self.shared_gate.scale_mult);
        self.allocator.free(self.shared_up.scale_mult);
        self.allocator.free(self.shared_down.scale_mult);
        self.allocator.free(self.expert_scale_mult_gu);
        self.allocator.free(self.expert_scale_mult_dn);
        self.allocator.free(self.grad_hidden);
        self.* = undefined;
    }

    pub fn zero(self: *LayerGrads) void {
        for (self.o_a) |*pg| zeroProjGrad(pg);
        zeroProjGrad(&self.shared_gate);
        zeroProjGrad(&self.shared_up);
        zeroProjGrad(&self.shared_down);
        zeroProjGrad(&self.q_a);
        zeroProjGrad(&self.q_b);
        zeroProjGrad(&self.kv_a);
        zeroProjGrad(&self.kv_b);
        zeroProjGrad(&self.o_b);
        @memset(self.expert_scale_mult_gu, 0.0);
        @memset(self.expert_scale_mult_dn, 0.0);
        @memset(self.grad_hidden, 0.0);
    }

    pub fn adamwSpecs(self: *LayerGrads, layer: *Layer, allocator: Allocator, lr: f32) ![]qad.AdamWParamSpec {
        var list = std.ArrayList(qad.AdamWParamSpec).empty;
        errdefer list.deinit(allocator);
        try appendLinearSpecs(allocator, &list, &layer.q_a, &self.q_a, lr);
        try appendLinearSpecs(allocator, &list, &layer.q_b, &self.q_b, lr);
        try appendLinearSpecs(allocator, &list, &layer.kv_a, &self.kv_a, lr);
        try appendLinearSpecs(allocator, &list, &layer.kv_b, &self.kv_b, lr);
        try appendLinearSpecs(allocator, &list, &layer.o_b, &self.o_b, lr);
        for (layer.o_a, 0..) |*qm, i| {
            try appendLinearSpecs(allocator, &list, qm, &self.o_a[i], lr);
        }
        try appendLinearSpecs(allocator, &list, &layer.shared_gate, &self.shared_gate, lr);
        try appendLinearSpecs(allocator, &list, &layer.shared_up, &self.shared_up, lr);
        try appendLinearSpecs(allocator, &list, &layer.shared_down, &self.shared_down, lr);
        try list.append(allocator, .{
            .data = layer.batched.scale_mult_gu,
            .grad = self.expert_scale_mult_gu,
            .lr = lr,
        });
        try list.append(allocator, .{
            .data = layer.batched.scale_mult_dn,
            .grad = self.expert_scale_mult_dn,
            .lr = lr,
        });
        return try list.toOwnedSlice(allocator);
    }
};

fn zeroProjGrad(pg: *ProjGrad) void {
    @memset(pg.scale_mult, 0.0);
    for (&pg.cb3_a) |*v| v.* = 0.0;
    for (&pg.cb3_b) |*v| v.* = 0.0;
}

fn padRows(
    allocator: Allocator,
    src: []const f32,
    tokens: usize,
    in_dim: usize,
    out_dim: usize,
) ![]f32 {
    if (in_dim == 0 or out_dim < in_dim or src.len != tokens * in_dim) return error.InvalidShape;
    const out = try allocator.alloc(f32, tokens * out_dim);
    @memset(out, 0.0);
    for (0..tokens) |t| {
        @memcpy(out[t * out_dim ..][0..in_dim], src[t * in_dim ..][0..in_dim]);
    }
    return out;
}

fn addFirstCols(
    dst: []f32,
    src: []const f32,
    tokens: usize,
    dst_cols: usize,
    src_cols: usize,
    cols: usize,
) void {
    for (0..tokens) |t| {
        const d = dst[t * dst_cols ..][0..cols];
        const s = src[t * src_cols ..][0..cols];
        for (0..cols) |c| d[c] += s[c];
    }
}

fn sigmoidF64(x: f64) f64 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const e = @exp(x);
    return e / (1.0 + e);
}

fn softplusF64(x: f64) f64 {
    if (x > 20.0) return x;
    if (x < -20.0) return @exp(x);
    return @log(1.0 + @exp(x));
}

fn routerScore(cfg: Config, logit: f32) f32 {
    return switch (cfg.scoring) {
        .sqrtsoftplus => blk: {
            const sp = @max(softplusF64(@floatCast(logit)), 1e-30);
            break :blk @floatCast(@sqrt(sp));
        },
        .sigmoid => @floatCast(sigmoidF64(@floatCast(logit))),
    };
}

fn routerScoreDeriv(cfg: Config, logit: f32) f32 {
    return switch (cfg.scoring) {
        .sqrtsoftplus => blk: {
            const xf: f64 = @floatCast(logit);
            const sp = @max(softplusF64(xf), 1e-30);
            break :blk @floatCast(sigmoidF64(xf) / (2.0 * @sqrt(sp)));
        },
        .sigmoid => blk: {
            const s = sigmoidF64(@floatCast(logit));
            break :blk @floatCast(s * (1.0 - s));
        },
    };
}

const RouterOut = struct {
    index: []u32,
    weights: []f32,
};

fn computeRouter(
    allocator: Allocator,
    cfg: Config,
    sh: Shape,
    router_weight: []const f32,
    router_bias: []const f32,
    moe_norm_out: []const f32,
    tokens: usize,
) !RouterOut {
    const E = sh.num_experts;
    const K = sh.top_k;
    const H = sh.hidden;
    if (router_weight.len != E * H or moe_norm_out.len != tokens * H) return error.InvalidShape;
    const index = try allocator.alloc(u32, tokens * K);
    errdefer allocator.free(index);
    const weights = try allocator.alloc(f32, tokens * K);
    errdefer allocator.free(weights);
    const scores = try allocator.alloc(f32, E);
    defer allocator.free(scores);
    const choice = try allocator.alloc(f32, E);
    defer allocator.free(choice);
    const selected = try allocator.alloc(bool, E);
    defer allocator.free(selected);
    const scale: f64 = @floatCast(cfg.routed_scaling_factor);

    for (0..tokens) |t| {
        const xr = moe_norm_out[t * H ..][0..H];
        for (0..E) |e| {
            var acc: f64 = 0.0;
            const wr = router_weight[e * H ..][0..H];
            for (0..H) |c| acc += @as(f64, @floatCast(xr[c])) * @as(f64, @floatCast(wr[c]));
            const logit: f32 = @floatCast(acc);
            const s = routerScore(cfg, logit);
            scores[e] = s;
            const bias: f32 = if (router_bias.len == E) router_bias[e] else 0.0;
            choice[e] = s + bias;
            selected[e] = false;
        }
        var sum_sel: f64 = 0.0;
        for (0..K) |slot| {
            var best: usize = 0;
            while (best < E and selected[best]) best += 1;
            if (best >= E) return error.InvalidExpertIndex;
            for (best + 1..E) |e| {
                if (selected[e]) continue;
                if (choice[e] > choice[best] or (choice[e] == choice[best] and e < best)) best = e;
            }
            selected[best] = true;
            index[t * K + slot] = @intCast(best);
            weights[t * K + slot] = scores[best];
            if (cfg.norm_topk_prob) sum_sel += @as(f64, @floatCast(scores[best]));
        }
        if (cfg.norm_topk_prob) {
            const denom: f64 = if (sum_sel > 0.0) sum_sel else 1.0;
            for (0..K) |slot| {
                weights[t * K + slot] = @floatCast(scale * @as(f64, @floatCast(weights[t * K + slot])) / denom);
            }
        } else {
            for (0..K) |slot| weights[t * K + slot] = @floatCast(scale * @as(f64, @floatCast(weights[t * K + slot])));
        }
    }
    return .{ .index = index, .weights = weights };
}

fn routerBackward(
    cfg: Config,
    sh: Shape,
    router_weight: []const f32,
    moe_norm_out: []const f32,
    topk_index: []const u32,
    topk_weights: []const f32,
    grad_topk: []const f32,
    grad_moe_in: []f32,
    allocator: Allocator,
) !void {
    const E = sh.num_experts;
    const K = sh.top_k;
    const H = sh.hidden;
    const tokens = moe_norm_out.len / H;
    if (topk_index.len != tokens * K or topk_weights.len != tokens * K or grad_topk.len != tokens * K) {
        return error.InvalidShape;
    }
    const logits = try allocator.alloc(f32, K);
    defer allocator.free(logits);
    const scores = try allocator.alloc(f32, K);
    defer allocator.free(scores);
    const dscores = try allocator.alloc(f32, K);
    defer allocator.free(dscores);
    const scale: f64 = @floatCast(cfg.routed_scaling_factor);

    for (0..tokens) |t| {
        const xr = moe_norm_out[t * H ..][0..H];
        for (0..K) |slot| {
            const e: usize = topk_index[t * K + slot];
            if (e >= E) return error.InvalidExpertIndex;
            const wr = router_weight[e * H ..][0..H];
            var acc: f64 = 0.0;
            for (0..H) |c| acc += @as(f64, @floatCast(xr[c])) * @as(f64, @floatCast(wr[c]));
            logits[slot] = @floatCast(acc);
            scores[slot] = routerScore(cfg, logits[slot]);
        }
        if (cfg.norm_topk_prob) {
            var sum_scores: f64 = 0.0;
            var sum_gw: f64 = 0.0;
            for (0..K) |slot| {
                sum_scores += @as(f64, @floatCast(scores[slot]));
                sum_gw += @as(f64, @floatCast(grad_topk[t * K + slot])) *
                    @as(f64, @floatCast(topk_weights[t * K + slot]));
            }
            const denom: f64 = if (sum_scores > 0.0) sum_scores else 1.0;
            for (0..K) |slot| {
                const g: f64 = @floatCast(grad_topk[t * K + slot]);
                dscores[slot] = @floatCast((scale * g - sum_gw) / denom);
            }
        } else {
            for (0..K) |slot| {
                const g: f64 = @floatCast(grad_topk[t * K + slot]);
                dscores[slot] = @floatCast(scale * g);
            }
        }
        for (0..K) |slot| {
            const e: usize = topk_index[t * K + slot];
            const dlogit: f64 = @as(f64, @floatCast(dscores[slot])) *
                @as(f64, @floatCast(routerScoreDeriv(cfg, logits[slot])));
            if (dlogit == 0.0) continue;
            const wr = router_weight[e * H ..][0..H];
            const g_row = grad_moe_in[t * H ..][0..H];
            for (0..H) |c| {
                g_row[c] = @floatCast(@as(f64, @floatCast(g_row[c])) + dlogit * @as(f64, @floatCast(wr[c])));
            }
        }
    }
}

fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn siluGradF32(x: f32) f32 {
    const s: f32 = 1.0 / (1.0 + @exp(-x));
    return s * (1.0 + x * (1.0 - s));
}

fn clampedSwiGluFwd(gate: f32, up: f32, limit: f32) f32 {
    const g = @min(gate, limit);
    const u = qad.clampF32(up, -limit, limit);
    return siluF32(g) * u;
}

fn clampedSwiGluBwd(gate: f32, up: f32, limit: f32, grad_out: f32, dgate: *f32, dup: *f32) void {
    const g = @min(gate, limit);
    const u = qad.clampF32(up, -limit, limit);
    const mask_g: f32 = if (gate <= limit) 1.0 else 0.0;
    const mask_u: f32 = if (up >= -limit and up <= limit) 1.0 else 0.0;
    dgate.* = grad_out * mask_g * siluGradF32(g) * u;
    dup.* = grad_out * mask_u * siluF32(g);
}

pub const ForwardCache = struct {
    allocator: Allocator,
    tokens: usize,
    input_norm: ?RmsNormCache = null,
    post_norm: ?RmsNormCache = null,
    q_norm: ?RmsNormCache = null,
    kv_norm: ?RmsNormCache = null,
    q_a: ?qad.QadForwardResult = null,
    q_b: ?qad.QadForwardResult = null,
    kv_a: ?qad.QadForwardResult = null,
    kv_b: ?qad.QadForwardResult = null,
    o_a: ?[]?qad.QadForwardResult = null,
    o_b: ?qad.QadForwardResult = null,
    shared_gate: ?qad.QadForwardResult = null,
    shared_up: ?qad.QadForwardResult = null,
    shared_down: ?qad.QadForwardResult = null,
    batched: ?qad.BatchedForwardResult = null,
    rope_table: ?RopeTable = null,
    sdpa: ?SdpaCache = null,
    topk_index: ?[]u32 = null,
    topk_weights: ?[]f32 = null,
    moe_norm_out: ?[]f32 = null,

    pub fn deinit(self: *ForwardCache) void {
        if (self.input_norm) |*c| c.deinit();
        if (self.post_norm) |*c| c.deinit();
        if (self.q_norm) |*c| c.deinit();
        if (self.kv_norm) |*c| c.deinit();
        if (self.q_a) |*r| r.deinit();
        if (self.q_b) |*r| r.deinit();
        if (self.kv_a) |*r| r.deinit();
        if (self.kv_b) |*r| r.deinit();
        if (self.o_a) |arr| {
            for (arr) |*opt| {
                if (opt.*) |*r| r.deinit();
            }
            self.allocator.free(arr);
        }
        if (self.o_b) |*r| r.deinit();
        if (self.shared_gate) |*r| r.deinit();
        if (self.shared_up) |*r| r.deinit();
        if (self.shared_down) |*r| r.deinit();
        if (self.batched) |*r| r.deinit();
        if (self.rope_table) |*t| t.deinit();
        if (self.sdpa) |*s| s.deinit();
        if (self.topk_index) |s| self.allocator.free(s);
        if (self.topk_weights) |s| self.allocator.free(s);
        if (self.moe_norm_out) |s| self.allocator.free(s);
        self.* = undefined;
    }
};

pub const ForwardResult = struct {
    allocator: Allocator,
    out: []f32,
    cache: ForwardCache,

    pub fn deinit(self: *ForwardResult) void {
        self.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const Layer = struct {
    allocator: Allocator,
    cfg: Config,
    shape: Shape,
    input_norm: []f32,
    post_norm: []f32,
    q_norm: []f32,
    kv_norm: []f32,
    router_weight: []f32,
    router_bias: []f32,
    q_a: qad.QadLinear,
    q_b: qad.QadLinear,
    kv_a: qad.QadLinear,
    kv_b: qad.QadLinear,
    o_a: []qad.QadLinear,
    o_b: qad.QadLinear,
    shared_gate: qad.QadLinear,
    shared_up: qad.QadLinear,
    shared_down: qad.QadLinear,
    expert_qads: []qad.QadLinear,
    batched: qad.BatchedExpertsV6,

    pub fn initSynthetic(allocator: Allocator, cfg: Config, seed: u32) !Layer {
        try cfg.validate();
        const sh = Shape.fromConfig(cfg);

        const input_norm = try allocNormWeight(allocator, sh.hidden, seed +% 0x101);
        errdefer allocator.free(input_norm);
        const post_norm = try allocNormWeight(allocator, sh.hidden, seed +% 0x102);
        errdefer allocator.free(post_norm);
        const q_norm = try allocNormWeight(allocator, sh.q_lora, seed +% 0x103);
        errdefer allocator.free(q_norm);
        const kv_norm = try allocNormWeight(allocator, sh.kv_lora, seed +% 0x104);
        errdefer allocator.free(kv_norm);
        const router_weight = try allocRouterWeight(allocator, sh.num_experts, sh.hidden, seed +% 0x200);
        errdefer allocator.free(router_weight);
        const router_bias = try allocator.alloc(f32, sh.num_experts);
        errdefer allocator.free(router_bias);
        @memset(router_bias, 0.0);

        var q_a = try initSynthQadLinear(allocator, cfg, sh.q_lora, sh.pad_hidden, CID_PLAIN8, seed +% 0x11, false);
        errdefer q_a.deinit();
        var q_b = try initSynthQadLinear(allocator, cfg, sh.q_proj_rows, sh.pad_q_lora, CID_P3SUM, seed +% 0x12, true);
        errdefer q_b.deinit();
        var kv_a = try initSynthQadLinear(allocator, cfg, sh.kv_a_rows, sh.pad_hidden, CID_PLAIN8, seed +% 0x13, false);
        errdefer kv_a.deinit();
        var kv_b = try initSynthQadLinear(allocator, cfg, sh.kv_b_rows, sh.pad_kv_lora, CID_PLAIN8, seed +% 0x14, false);
        errdefer kv_b.deinit();

        const o_a = try allocator.alloc(qad.QadLinear, sh.o_groups);
        var oa_built: usize = 0;
        errdefer {
            for (0..oa_built) |i| o_a[i].deinit();
            allocator.free(o_a);
        }
        for (0..sh.o_groups) |g| {
            o_a[g] = try initSynthQadLinear(
                allocator,
                cfg,
                sh.group_rank,
                sh.pad_group_in,
                CID_PLAIN8,
                seed +% 0x20 +% @as(u32, @intCast(g)),
                false,
            );
            oa_built = g + 1;
        }
        var o_b = try initSynthQadLinear(allocator, cfg, sh.hidden, sh.pad_o_lora, CID_P3SUM, seed +% 0x15, true);
        errdefer o_b.deinit();

        var shared_gate = try initSynthQadLinear(allocator, cfg, sh.shared_inter, sh.pad_hidden, CID_PLAIN8, seed +% 0x16, false);
        errdefer shared_gate.deinit();
        var shared_up = try initSynthQadLinear(allocator, cfg, sh.shared_inter, sh.pad_hidden, CID_PLAIN8, seed +% 0x17, false);
        errdefer shared_up.deinit();
        var shared_down = try initSynthQadLinear(allocator, cfg, sh.hidden, sh.pad_shared_inter, CID_PLAIN8, seed +% 0x18, false);
        errdefer shared_down.deinit();

        const expert_qads = try allocator.alloc(qad.QadLinear, sh.num_experts * 3);
        var ex_built: usize = 0;
        errdefer {
            for (0..ex_built) |i| expert_qads[i].deinit();
            allocator.free(expert_qads);
        }
        for (0..sh.num_experts) |e| {
            const base_seed = seed +% 0x300 +% @as(u32, @intCast(e)) *% 0x10;
            expert_qads[e * 3 + 0] = try initSynthQadLinear(
                allocator,
                cfg,
                sh.expert_inter,
                sh.expert_h,
                CID_EXPERT,
                base_seed +% 1,
                false,
            );
            ex_built += 1;
            expert_qads[e * 3 + 1] = try initSynthQadLinear(
                allocator,
                cfg,
                sh.expert_inter,
                sh.expert_h,
                CID_EXPERT,
                base_seed +% 2,
                false,
            );
            ex_built += 1;
            expert_qads[e * 3 + 2] = try initSynthQadLinear(
                allocator,
                cfg,
                sh.expert_h,
                sh.expert_inter,
                CID_EXPERT,
                base_seed +% 3,
                false,
            );
            ex_built += 1;
        }
        const expert_projs = try allocator.alloc(qad.ExpertProjSet, sh.num_experts);
        defer allocator.free(expert_projs);
        for (0..sh.num_experts) |e| {
            expert_projs[e] = .{
                .gate = &expert_qads[e * 3 + 0],
                .up = &expert_qads[e * 3 + 1],
                .down = &expert_qads[e * 3 + 2],
            };
        }
        var batched = try qad.BatchedExpertsV6.init(
            allocator,
            expert_projs,
            .{ .clamped_swiglu = cfg.swiglu_limit },
            true,
            true,
        );
        errdefer batched.deinit();

        return Layer{
            .allocator = allocator,
            .cfg = cfg,
            .shape = sh,
            .input_norm = input_norm,
            .post_norm = post_norm,
            .q_norm = q_norm,
            .kv_norm = kv_norm,
            .router_weight = router_weight,
            .router_bias = router_bias,
            .q_a = q_a,
            .q_b = q_b,
            .kv_a = kv_a,
            .kv_b = kv_b,
            .o_a = o_a,
            .o_b = o_b,
            .shared_gate = shared_gate,
            .shared_up = shared_up,
            .shared_down = shared_down,
            .expert_qads = expert_qads,
            .batched = batched,
        };
    }

    pub fn deinit(self: *Layer) void {
        self.allocator.free(self.input_norm);
        self.allocator.free(self.post_norm);
        self.allocator.free(self.q_norm);
        self.allocator.free(self.kv_norm);
        self.allocator.free(self.router_weight);
        self.allocator.free(self.router_bias);
        self.q_a.deinit();
        self.q_b.deinit();
        self.kv_a.deinit();
        self.kv_b.deinit();
        for (self.o_a) |*qm| qm.deinit();
        self.allocator.free(self.o_a);
        self.o_b.deinit();
        self.shared_gate.deinit();
        self.shared_up.deinit();
        self.shared_down.deinit();
        self.batched.deinit();
        for (self.expert_qads) |*qm| qm.deinit();
        self.allocator.free(self.expert_qads);
        self.* = undefined;
    }

    pub fn clampParams(self: *Layer) void {
        self.q_a.clampParams();
        self.q_b.clampParams();
        self.kv_a.clampParams();
        self.kv_b.clampParams();
        for (self.o_a) |*qm| qm.clampParams();
        self.o_b.clampParams();
        self.shared_gate.clampParams();
        self.shared_up.clampParams();
        self.shared_down.clampParams();
        self.batched.clampParams();
        self.batched.syncToWrapped();
    }

    pub fn makeGrads(self: *const Layer, allocator: Allocator, tokens: usize) !LayerGrads {
        return LayerGrads.init(allocator, self, tokens);
    }

    pub fn forwardGrad(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) !ForwardResult {
        if (tokens == 0) return error.InvalidShape;
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (x.len != tokens * H) return error.InvalidShape;
        var cache = ForwardCache{ .allocator = allocator, .tokens = tokens };
        errdefer cache.deinit();

        // Input RMSNorm.
        var input_norm_cache: RmsNormCache = undefined;
        const norm_x = try rmsNormForward(
            allocator,
            x,
            self.input_norm,
            tokens,
            H,
            cfg.rms_norm_eps,
            &input_norm_cache,
        );
        cache.input_norm = input_norm_cache;
        defer allocator.free(norm_x);
        const norm_padded = try padRows(allocator, norm_x, tokens, H, self.q_a.cols);
        defer allocator.free(norm_padded);

        // MLA query path: q_a -> q_norm -> q_b.
        cache.q_a = try self.q_a.forwardGrad(allocator, norm_padded, tokens);
        const q_a_out = cache.q_a.?.out;
        var q_norm_cache: RmsNormCache = undefined;
        const q_norm_out = try rmsNormForward(
            allocator,
            q_a_out,
            self.q_norm,
            tokens,
            sh.q_lora,
            cfg.rms_norm_eps,
            &q_norm_cache,
        );
        cache.q_norm = q_norm_cache;
        defer allocator.free(q_norm_out);
        const q_b_padded = try padRows(allocator, q_norm_out, tokens, sh.q_lora, self.q_b.cols);
        defer allocator.free(q_b_padded);
        cache.q_b = try self.q_b.forwardGrad(allocator, q_b_padded, tokens);
        const q_b_out = cache.q_b.?.out;

        // MLA key/value path: kv_a -> (kv_lora latent norm -> kv_b) + shared k_rope.
        cache.kv_a = try self.kv_a.forwardGrad(allocator, norm_padded, tokens);
        const kv_a_out = cache.kv_a.?.out;
        const latent = try allocator.alloc(f32, tokens * sh.kv_lora);
        defer allocator.free(latent);
        const k_rope_in = try allocator.alloc(f32, tokens * sh.qk_rope);
        defer allocator.free(k_rope_in);
        for (0..tokens) |t| {
            const row = kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
            @memcpy(latent[t * sh.kv_lora ..][0..sh.kv_lora], row[0..sh.kv_lora]);
            @memcpy(k_rope_in[t * sh.qk_rope ..][0..sh.qk_rope], row[sh.kv_lora..][0..sh.qk_rope]);
        }
        var kv_norm_cache: RmsNormCache = undefined;
        const kv_norm_out = try rmsNormForward(
            allocator,
            latent,
            self.kv_norm,
            tokens,
            sh.kv_lora,
            cfg.rms_norm_eps,
            &kv_norm_cache,
        );
        cache.kv_norm = kv_norm_cache;
        defer allocator.free(kv_norm_out);
        const kv_b_padded = try padRows(allocator, kv_norm_out, tokens, sh.kv_lora, self.kv_b.cols);
        defer allocator.free(kv_b_padded);
        cache.kv_b = try self.kv_b.forwardGrad(allocator, kv_b_padded, tokens);
        const kv_b_out = cache.kv_b.?.out;

        // RoPE tables and partial RoPE on q_rope / shared k_rope.
        const rope_table = try buildRopeTable(
            allocator,
            tokens,
            sh.qk_rope,
            cfg.rope_theta,
            cfg.position_offset,
        );
        cache.rope_table = rope_table;
        const q_rope_in = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_rope);
        defer allocator.free(q_rope_in);
        for (0..tokens) |t| {
            for (0..sh.num_heads) |h| {
                const src = q_b_out[t * sh.q_proj_rows + h * sh.qk_dim + sh.qk_nope ..][0..sh.qk_rope];
                const dst = q_rope_in[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope];
                @memcpy(dst, src);
            }
        }
        const q_rope_rot = try allocator.alloc(f32, q_rope_in.len);
        defer allocator.free(q_rope_rot);
        ropeForward(&cache.rope_table.?, q_rope_in, sh.num_heads, q_rope_rot);
        const k_rope_rot = try allocator.alloc(f32, k_rope_in.len);
        defer allocator.free(k_rope_rot);
        ropeForward(&cache.rope_table.?, k_rope_in, 1, k_rope_rot);

        // Assemble attention q/k/v. MLA expands per-head k_nope/v from the
        // shared latent while k_rope is shared across heads.
        const q_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_dim);
        defer allocator.free(q_attn);
        const k_attn = try allocator.alloc(f32, q_attn.len);
        defer allocator.free(k_attn);
        const v_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.v_dim);
        defer allocator.free(v_attn);
        for (0..tokens) |t| {
            for (0..sh.num_heads) |h| {
                const qb = q_b_out[t * sh.q_proj_rows + h * sh.qk_dim ..][0..sh.qk_dim];
                const qd = q_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                @memcpy(qd[0..sh.qk_nope], qb[0..sh.qk_nope]);
                const qr = q_rope_rot[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope];
                @memcpy(qd[sh.qk_nope..][0..sh.qk_rope], qr);

                const kvb = kv_b_out[t * sh.kv_b_rows + h * (sh.qk_nope + sh.v_dim) ..][0 .. sh.qk_nope + sh.v_dim];
                const kd = k_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                @memcpy(kd[0..sh.qk_nope], kvb[0..sh.qk_nope]);
                @memcpy(kd[sh.qk_nope..][0..sh.qk_rope], k_rope_rot[t * sh.qk_rope ..][0..sh.qk_rope]);
                const vd = v_attn[(t * sh.num_heads + h) * sh.v_dim ..][0..sh.v_dim];
                @memcpy(vd, kvb[sh.qk_nope..][0..sh.v_dim]);
            }
        }
        var sdpa_cache: SdpaCache = undefined;
        const sdpa_out = try sdpaForward(
            allocator,
            q_attn,
            k_attn,
            v_attn,
            tokens,
            sh.num_heads,
            sh.qk_dim,
            sh.v_dim,
            cfg.sliding_window,
            sdpaScaleFor(sh.qk_dim),
            &sdpa_cache,
        );
        cache.sdpa = sdpa_cache;
        defer allocator.free(sdpa_out);

        // Grouped output projection o_a[g] -> concat -> o_b.
        const o_a_arr = try allocator.alloc(?qad.QadForwardResult, sh.o_groups);
        for (o_a_arr) |*slot| slot.* = null;
        cache.o_a = o_a_arr;
        const o_lora_concat = try allocator.alloc(f32, tokens * sh.o_lora);
        defer allocator.free(o_lora_concat);
        @memset(o_lora_concat, 0.0);
        const group_padded = try allocator.alloc(f32, tokens * sh.pad_group_in);
        defer allocator.free(group_padded);
        for (0..sh.o_groups) |g| {
            @memset(group_padded, 0.0);
            for (0..tokens) |t| {
                const src = sdpa_out[t * sh.num_heads * sh.v_dim + g * sh.group_in ..][0..sh.group_in];
                const dst = group_padded[t * sh.pad_group_in ..][0..sh.pad_group_in];
                @memcpy(dst[0..sh.group_in], src);
            }
            cache.o_a.?[g] = try self.o_a[g].forwardGrad(allocator, group_padded, tokens);
            for (0..tokens) |t| {
                const src = cache.o_a.?[g].?.out[t * sh.group_rank ..][0..sh.group_rank];
                const dst = o_lora_concat[t * sh.o_lora + g * sh.group_rank ..][0..sh.group_rank];
                @memcpy(dst, src);
            }
        }
        const o_b_padded = try padRows(allocator, o_lora_concat, tokens, sh.o_lora, self.o_b.cols);
        defer allocator.free(o_b_padded);
        cache.o_b = try self.o_b.forwardGrad(allocator, o_b_padded, tokens);
        const attn_out = cache.o_b.?.out;

        // Post-attention residual and RMSNorm.
        const h = try allocator.alloc(f32, tokens * H);
        defer allocator.free(h);
        for (0..tokens * H) |i| h[i] = x[i] + attn_out[i];
        var post_norm_cache: RmsNormCache = undefined;
        const moe_norm_out = try rmsNormForward(
            allocator,
            h,
            self.post_norm,
            tokens,
            H,
            cfg.rms_norm_eps,
            &post_norm_cache,
        );
        cache.post_norm = post_norm_cache;
        cache.moe_norm_out = moe_norm_out;
        const moe_padded = try padRows(allocator, moe_norm_out, tokens, H, sh.pad_hidden);
        defer allocator.free(moe_padded);

        // Shared dense expert.
        cache.shared_gate = try self.shared_gate.forwardGrad(allocator, moe_padded, tokens);
        cache.shared_up = try self.shared_up.forwardGrad(allocator, moe_padded, tokens);
        const shared_h_act = try allocator.alloc(f32, tokens * sh.shared_inter);
        defer allocator.free(shared_h_act);
        for (0..tokens * sh.shared_inter) |i| {
            shared_h_act[i] = clampedSwiGluFwd(
                cache.shared_gate.?.out[i],
                cache.shared_up.?.out[i],
                cfg.swiglu_limit,
            );
        }
        const shared_down_padded = try padRows(
            allocator,
            shared_h_act,
            tokens,
            sh.shared_inter,
            self.shared_down.cols,
        );
        defer allocator.free(shared_down_padded);
        cache.shared_down = try self.shared_down.forwardGrad(allocator, shared_down_padded, tokens);

        // Router and routed experts (BatchedExpertsV6).
        const router = try computeRouter(
            allocator,
            cfg,
            sh,
            self.router_weight,
            self.router_bias,
            moe_norm_out,
            tokens,
        );
        cache.topk_index = router.index;
        cache.topk_weights = router.weights;
        cache.batched = try self.batched.forwardWithGrad(
            allocator,
            moe_padded,
            tokens,
            router.index,
            router.weights,
            sh.top_k,
        );

        const out = try allocator.alloc(f32, tokens * H);
        errdefer allocator.free(out);
        const shared_out = cache.shared_down.?.out;
        const routed_out = cache.batched.?.out;
        for (0..tokens) |t| {
            for (0..H) |c| {
                out[t * H + c] = x[t * H + c] +
                    attn_out[t * H + c] +
                    shared_out[t * H + c] +
                    routed_out[t * self.batched.h_dim + c];
            }
        }
        return ForwardResult{ .allocator = allocator, .out = out, .cache = cache };
    }

    pub fn forwardNoGrad(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        var fwd = try self.forwardGrad(allocator, x, tokens);
        const out = fwd.out;
        fwd.cache.deinit();
        return out;
    }

    pub fn backward(
        self: *const Layer,
        fwd: *const ForwardResult,
        grad_out: []const f32,
        grads: *LayerGrads,
    ) !void {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        const tokens = fwd.cache.tokens;
        if (tokens == 0 or grad_out.len != tokens * H) return error.InvalidShape;
        if (grads.tokens != tokens) return error.InvalidGradShape;
        if (grads.grad_hidden.len != tokens * H) return error.InvalidGradShape;
        const allocator = grads.allocator;
        const cache = &fwd.cache;
        @memset(grads.grad_hidden, 0.0);

        const grad_moe_in = try allocator.alloc(f32, tokens * H);
        defer allocator.free(grad_moe_in);
        @memset(grad_moe_in, 0.0);

        // ---- Shared expert backward ----
        {
            const grad_h_pad = try allocator.alloc(f32, tokens * self.shared_down.cols);
            defer allocator.free(grad_h_pad);
            var sd_grads = passGrads(&grads.shared_down, grad_h_pad);
            try self.shared_down.backward(&cache.shared_down.?, grad_out, &sd_grads);

            const grad_gate_act = try allocator.alloc(f32, tokens * sh.shared_inter);
            defer allocator.free(grad_gate_act);
            const grad_up_act = try allocator.alloc(f32, tokens * sh.shared_inter);
            defer allocator.free(grad_up_act);
            for (0..tokens) |t| {
                for (0..sh.shared_inter) |c| {
                    const i = t * sh.shared_inter + c;
                    const gh = grad_h_pad[t * self.shared_down.cols + c];
                    var dg: f32 = 0.0;
                    var du: f32 = 0.0;
                    clampedSwiGluBwd(
                        cache.shared_gate.?.out[i],
                        cache.shared_up.?.out[i],
                        cfg.swiglu_limit,
                        gh,
                        &dg,
                        &du,
                    );
                    grad_gate_act[i] = dg;
                    grad_up_act[i] = du;
                }
            }

            const grad_gate_x = try allocator.alloc(f32, tokens * self.shared_gate.cols);
            defer allocator.free(grad_gate_x);
            var sg_grads = passGrads(&grads.shared_gate, grad_gate_x);
            try self.shared_gate.backward(&cache.shared_gate.?, grad_gate_act, &sg_grads);
            addFirstCols(grad_moe_in, grad_gate_x, tokens, H, self.shared_gate.cols, H);

            const grad_up_x = try allocator.alloc(f32, tokens * self.shared_up.cols);
            defer allocator.free(grad_up_x);
            var su_grads = passGrads(&grads.shared_up, grad_up_x);
            try self.shared_up.backward(&cache.shared_up.?, grad_up_act, &su_grads);
            addFirstCols(grad_moe_in, grad_up_x, tokens, H, self.shared_up.cols, H);
        }

        // ---- Routed expert backward (BatchedExpertsV6) ----
        {
            const batched = &self.batched;
            const h_dim = batched.h_dim;
            const grad_routed = try allocator.alloc(f32, tokens * h_dim);
            defer allocator.free(grad_routed);
            @memset(grad_routed, 0.0);
            addFirstCols(grad_routed, grad_out, tokens, h_dim, H, H);

            const grad_hidden_batched = try allocator.alloc(f32, tokens * h_dim);
            defer allocator.free(grad_hidden_batched);
            @memset(grad_hidden_batched, 0.0);
            const grad_topk = try allocator.alloc(f32, tokens * sh.top_k);
            defer allocator.free(grad_topk);
            @memset(grad_topk, 0.0);

            var bg = qad.BatchedExpertsGrads{
                .scale_mult_gu = grads.expert_scale_mult_gu,
                .scale_mult_dn = grads.expert_scale_mult_dn,
                .grad_hidden = grad_hidden_batched,
                .grad_topk_w = grad_topk,
            };
            try batched.backward(&cache.batched.?, grad_routed, &bg);
            addFirstCols(grad_moe_in, grad_hidden_batched, tokens, H, h_dim, H);

            try routerBackward(
                cfg,
                sh,
                self.router_weight,
                cache.moe_norm_out.?,
                cache.topk_index.?,
                cache.topk_weights.?,
                grad_topk,
                grad_moe_in,
                allocator,
            );
        }

        // ---- Post-attention RMSNorm backward ----
        const grad_h = try allocator.alloc(f32, tokens * H);
        defer allocator.free(grad_h);
        try rmsNormBackward(&cache.post_norm.?, grad_moe_in, grad_h);
        for (0..tokens * H) |i| grad_h[i] += grad_out[i];

        // ---- Grouped attention output projection backward ----
        const grad_attn_flat = try allocator.alloc(f32, tokens * sh.num_heads * sh.v_dim);
        defer allocator.free(grad_attn_flat);
        @memset(grad_attn_flat, 0.0);
        {
            const grad_o_b_x = try allocator.alloc(f32, tokens * self.o_b.cols);
            defer allocator.free(grad_o_b_x);
            var ob_grads = passGrads(&grads.o_b, grad_o_b_x);
            try self.o_b.backward(&cache.o_b.?, grad_h, &ob_grads);
            const grad_o_lora = try allocator.alloc(f32, tokens * sh.o_lora);
            defer allocator.free(grad_o_lora);
            for (0..tokens) |t| {
                @memcpy(
                    grad_o_lora[t * sh.o_lora ..][0..sh.o_lora],
                    grad_o_b_x[t * self.o_b.cols ..][0..sh.o_lora],
                );
            }
            const grad_group_out = try allocator.alloc(f32, tokens * sh.group_rank);
            defer allocator.free(grad_group_out);
            const grad_group_x = try allocator.alloc(f32, tokens * sh.pad_group_in);
            defer allocator.free(grad_group_x);
            for (0..sh.o_groups) |g| {
                for (0..tokens) |t| {
                    @memcpy(
                        grad_group_out[t * sh.group_rank ..][0..sh.group_rank],
                        grad_o_lora[t * sh.o_lora + g * sh.group_rank ..][0..sh.group_rank],
                    );
                }
                var oa_grads = passGrads(&grads.o_a[g], grad_group_x);
                try self.o_a[g].backward(&cache.o_a.?[g].?, grad_group_out, &oa_grads);
                for (0..tokens) |t| {
                    const src = grad_group_x[t * sh.pad_group_in ..][0..sh.group_in];
                    const dst = grad_attn_flat[t * sh.num_heads * sh.v_dim + g * sh.group_in ..][0..sh.group_in];
                    @memcpy(dst, src);
                }
            }
        }

        // ---- Causal sliding-window attention backward ----
        const grad_q_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_dim);
        defer allocator.free(grad_q_attn);
        const grad_k_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_dim);
        defer allocator.free(grad_k_attn);
        const grad_v_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.v_dim);
        defer allocator.free(grad_v_attn);
        try sdpaBackward(
            allocator,
            &cache.sdpa.?,
            grad_attn_flat,
            grad_q_attn,
            grad_k_attn,
            grad_v_attn,
        );

        const grad_q_b_out = try allocator.alloc(f32, tokens * sh.q_proj_rows);
        defer allocator.free(grad_q_b_out);
        const grad_kv_b_out = try allocator.alloc(f32, tokens * sh.kv_b_rows);
        defer allocator.free(grad_kv_b_out);
        const grad_q_rope_rot = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_rope);
        defer allocator.free(grad_q_rope_rot);
        const grad_q_rope_pre = try allocator.alloc(f32, grad_q_rope_rot.len);
        defer allocator.free(grad_q_rope_pre);
        const grad_k_rope_rot = try allocator.alloc(f32, tokens * sh.qk_rope);
        defer allocator.free(grad_k_rope_rot);
        @memset(grad_k_rope_rot, 0.0);
        for (0..tokens) |t| {
            for (0..sh.num_heads) |h| {
                const qk_off = (t * sh.num_heads + h) * sh.qk_dim;
                const qb_row = t * sh.q_proj_rows + h * sh.qk_dim;
                @memcpy(
                    grad_q_b_out[qb_row..][0..sh.qk_nope],
                    grad_q_attn[qk_off..][0..sh.qk_nope],
                );
                for (0..sh.qk_rope) |i| {
                    grad_q_rope_rot[(t * sh.num_heads + h) * sh.qk_rope + i] =
                        grad_q_attn[qk_off + sh.qk_nope + i];
                }
                const vk_off = (t * sh.num_heads + h) * sh.qk_dim;
                const kvb_row = t * sh.kv_b_rows + h * (sh.qk_nope + sh.v_dim);
                @memcpy(
                    grad_kv_b_out[kvb_row..][0..sh.qk_nope],
                    grad_k_attn[vk_off..][0..sh.qk_nope],
                );
                const v_off = (t * sh.num_heads + h) * sh.v_dim;
                @memcpy(
                    grad_kv_b_out[kvb_row + sh.qk_nope ..][0..sh.v_dim],
                    grad_v_attn[v_off..][0..sh.v_dim],
                );
                for (0..sh.qk_rope) |i| {
                    grad_k_rope_rot[t * sh.qk_rope + i] += grad_k_attn[vk_off + sh.qk_nope + i];
                }
            }
        }
        const rope_table = &cache.rope_table.?;
        ropeBackward(rope_table, sh.num_heads, grad_q_rope_rot, grad_q_rope_pre);
        const grad_k_rope_pre = try allocator.alloc(f32, grad_k_rope_rot.len);
        defer allocator.free(grad_k_rope_pre);
        ropeBackward(rope_table, 1, grad_k_rope_rot, grad_k_rope_pre);
        for (0..tokens) |t| {
            for (0..sh.num_heads) |h| {
                const qb_row = t * sh.q_proj_rows + h * sh.qk_dim;
                @memcpy(
                    grad_q_b_out[qb_row + sh.qk_nope ..][0..sh.qk_rope],
                    grad_q_rope_pre[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope],
                );
            }
        }

        // ---- Query path backward: q_b -> q_norm -> q_a ----
        const grad_input_norm = try allocator.alloc(f32, tokens * H);
        defer allocator.free(grad_input_norm);
        @memset(grad_input_norm, 0.0);
        {
            const grad_q_b_x = try allocator.alloc(f32, tokens * self.q_b.cols);
            defer allocator.free(grad_q_b_x);
            var qb_grads = passGrads(&grads.q_b, grad_q_b_x);
            try self.q_b.backward(&cache.q_b.?, grad_q_b_out, &qb_grads);
            const grad_q_norm = try allocator.alloc(f32, tokens * sh.q_lora);
            defer allocator.free(grad_q_norm);
            for (0..tokens) |t| {
                @memcpy(
                    grad_q_norm[t * sh.q_lora ..][0..sh.q_lora],
                    grad_q_b_x[t * self.q_b.cols ..][0..sh.q_lora],
                );
            }
            const grad_q_a_out = try allocator.alloc(f32, tokens * sh.q_lora);
            defer allocator.free(grad_q_a_out);
            try rmsNormBackward(&cache.q_norm.?, grad_q_norm, grad_q_a_out);
            const grad_q_a_x = try allocator.alloc(f32, tokens * self.q_a.cols);
            defer allocator.free(grad_q_a_x);
            var qa_grads = passGrads(&grads.q_a, grad_q_a_x);
            try self.q_a.backward(&cache.q_a.?, grad_q_a_out, &qa_grads);
            addFirstCols(grad_input_norm, grad_q_a_x, tokens, H, self.q_a.cols, H);
        }

        // ---- Key/value path backward: kv_b -> kv_norm -> kv_a ----
        {
            const grad_kv_b_x = try allocator.alloc(f32, tokens * self.kv_b.cols);
            defer allocator.free(grad_kv_b_x);
            var kvb_grads = passGrads(&grads.kv_b, grad_kv_b_x);
            try self.kv_b.backward(&cache.kv_b.?, grad_kv_b_out, &kvb_grads);
            const grad_kv_norm = try allocator.alloc(f32, tokens * sh.kv_lora);
            defer allocator.free(grad_kv_norm);
            for (0..tokens) |t| {
                @memcpy(
                    grad_kv_norm[t * sh.kv_lora ..][0..sh.kv_lora],
                    grad_kv_b_x[t * self.kv_b.cols ..][0..sh.kv_lora],
                );
            }
            const grad_kv_latent = try allocator.alloc(f32, tokens * sh.kv_lora);
            defer allocator.free(grad_kv_latent);
            try rmsNormBackward(&cache.kv_norm.?, grad_kv_norm, grad_kv_latent);
            const grad_kv_a_out = try allocator.alloc(f32, tokens * sh.kv_a_rows);
            defer allocator.free(grad_kv_a_out);
            for (0..tokens) |t| {
                const row = grad_kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
                @memcpy(row[0..sh.kv_lora], grad_kv_latent[t * sh.kv_lora ..][0..sh.kv_lora]);
                @memcpy(row[sh.kv_lora..][0..sh.qk_rope], grad_k_rope_pre[t * sh.qk_rope ..][0..sh.qk_rope]);
            }
            const grad_kv_a_x = try allocator.alloc(f32, tokens * self.kv_a.cols);
            defer allocator.free(grad_kv_a_x);
            var kva_grads = passGrads(&grads.kv_a, grad_kv_a_x);
            try self.kv_a.backward(&cache.kv_a.?, grad_kv_a_out, &kva_grads);
            addFirstCols(grad_input_norm, grad_kv_a_x, tokens, H, self.kv_a.cols, H);
        }

        // ---- Input RMSNorm backward + residual x gradient ----
        try rmsNormBackward(&cache.input_norm.?, grad_input_norm, grads.grad_hidden);
        for (0..tokens * H) |i| grads.grad_hidden[i] += grad_h[i];
    }

    pub fn lossAndBackward(
        self: *const Layer,
        allocator: Allocator,
        fwd: *const ForwardResult,
        target: []const f32,
        grads: *LayerGrads,
    ) !f32 {
        if (target.len != fwd.out.len) return error.InvalidShape;
        const loss = try qad.mseLoss(fwd.out, target);
        const grad_out = try allocator.alloc(f32, fwd.out.len);
        defer allocator.free(grad_out);
        try qad.mseLossGrad(fwd.out, target, 1.0, grad_out);
        try self.backward(fwd, grad_out, grads);
        return loss;
    }

    pub fn makeTeacher(self: *const Layer, allocator: Allocator) !TeacherLayer {
        return TeacherLayer.initFromLayer(allocator, self);
    }

    pub fn teacherTarget(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        var teacher = try TeacherLayer.initFromLayer(allocator, self);
        defer teacher.deinit();
        return teacher.forward(allocator, x, tokens);
    }
};

// ---------------------------------------------------------------------------
// Dense full-precision-weight teacher snapshot
// ---------------------------------------------------------------------------

pub const DenseLinear = struct {
    allocator: Allocator,
    rows: usize,
    cols: usize,
    rot_in: u32,
    col_seed: u32,
    col_off: u32,
    rot_out: u32,
    row_seed: u32,
    row_off: u32,
    outer_svh: bool,
    weight: []f32,
    row_scale: []f32,

    pub fn initFromQad(allocator: Allocator, qm: *const qad.QadLinear) !DenseLinear {
        const weight = try allocator.alloc(f32, qm.rows * qm.cols);
        errdefer allocator.free(weight);
        try qm.buildEffectiveWeight(weight);
        const rs = try allocator.alloc(f32, qm.rows);
        errdefer allocator.free(rs);
        for (0..qm.rows) |r| rs[r] = qm.row_scale[r] * qm.scale_mult[r];
        return .{
            .allocator = allocator,
            .rows = qm.rows,
            .cols = qm.cols,
            .rot_in = qm.rot_in,
            .col_seed = qm.col_seed,
            .col_off = qm.col_off,
            .rot_out = qm.rot_out,
            .row_seed = qm.row_seed,
            .row_off = qm.row_off,
            .outer_svh = qm.outer_svh,
            .weight = weight,
            .row_scale = rs,
        };
    }

    pub fn deinit(self: *DenseLinear) void {
        self.allocator.free(self.weight);
        self.allocator.free(self.row_scale);
        self.* = undefined;
    }

    fn forward(
        self: *const DenseLinear,
        allocator: Allocator,
        padded_input: []const f32,
        tokens: usize,
        out: []f32,
    ) !void {
        if (tokens == 0 or padded_input.len != tokens * self.cols or out.len != tokens * self.rows) {
            return error.InvalidShape;
        }
        const x_rot = try allocator.dupe(f32, padded_input);
        defer allocator.free(x_rot);
        try qad.rotActivationInPlace(
            x_rot,
            tokens,
            self.cols,
            self.col_seed,
            self.col_off,
            @intCast(self.rot_in),
        );
        for (0..tokens) |t| {
            const xr = x_rot[t * self.cols ..][0..self.cols];
            for (0..self.rows) |r| {
                const wr = self.weight[r * self.cols ..][0..self.cols];
                var acc: f32 = 0.0;
                for (0..self.cols) |k| acc += xr[k] * wr[k];
                out[t * self.rows + r] = acc;
            }
        }
        if (self.outer_svh) {
            if (self.rot_out > 1) {
                try qad.unrotOutputInPlace(
                    out,
                    tokens,
                    self.rows,
                    self.row_seed,
                    self.row_off,
                    @intCast(self.rot_out),
                );
            }
            for (0..tokens) |t| {
                for (0..self.rows) |r| out[t * self.rows + r] *= self.row_scale[r];
            }
        } else {
            for (0..tokens) |t| {
                for (0..self.rows) |r| out[t * self.rows + r] *= self.row_scale[r];
            }
            if (self.rot_out > 1) {
                try qad.unrotOutputInPlace(
                    out,
                    tokens,
                    self.rows,
                    self.row_seed,
                    self.row_off,
                    @intCast(self.rot_out),
                );
            }
        }
    }
};

pub const TeacherLayer = struct {
    allocator: Allocator,
    cfg: Config,
    shape: Shape,
    input_norm: []f32,
    post_norm: []f32,
    q_norm: []f32,
    kv_norm: []f32,
    router_weight: []f32,
    router_bias: []f32,
    q_a: DenseLinear,
    q_b: DenseLinear,
    kv_a: DenseLinear,
    kv_b: DenseLinear,
    o_a: []DenseLinear,
    o_b: DenseLinear,
    shared_gate: DenseLinear,
    shared_up: DenseLinear,
    shared_down: DenseLinear,
    // Routed expert effective weights copied from BatchedExpertsV6 at snapshot
    // time. w_gu layout: [E, 2*I, H], w_dn layout: [E, H, I].
    expert_w_gu: []f32,
    expert_w_dn: []f32,
    expert_eff_gu: []f32,
    expert_eff_dn: []f32,
    expert_num_experts: usize,
    expert_inter: usize,
    expert_h: usize,
    gu_rot_in: u32,
    gu_col_seed: u32,
    gu_col_off: u32,
    dn_rot_in: u32,
    dn_col_seed: u32,
    dn_col_off: u32,
    dn_outer_svh: bool,
    dn_rot_out: u32,
    dn_row_seed: u32,
    dn_row_off: u32,

    pub fn initFromLayer(allocator: Allocator, layer: *const Layer) !TeacherLayer {
        const cfg = layer.cfg;
        const sh = layer.shape;
        const input_norm = try allocator.dupe(f32, layer.input_norm);
        errdefer allocator.free(input_norm);
        const post_norm = try allocator.dupe(f32, layer.post_norm);
        errdefer allocator.free(post_norm);
        const q_norm = try allocator.dupe(f32, layer.q_norm);
        errdefer allocator.free(q_norm);
        const kv_norm = try allocator.dupe(f32, layer.kv_norm);
        errdefer allocator.free(kv_norm);
        const router_weight = try allocator.dupe(f32, layer.router_weight);
        errdefer allocator.free(router_weight);
        const router_bias = try allocator.dupe(f32, layer.router_bias);
        errdefer allocator.free(router_bias);

        var q_a = try DenseLinear.initFromQad(allocator, &layer.q_a);
        errdefer q_a.deinit();
        var q_b = try DenseLinear.initFromQad(allocator, &layer.q_b);
        errdefer q_b.deinit();
        var kv_a = try DenseLinear.initFromQad(allocator, &layer.kv_a);
        errdefer kv_a.deinit();
        var kv_b = try DenseLinear.initFromQad(allocator, &layer.kv_b);
        errdefer kv_b.deinit();
        var o_b = try DenseLinear.initFromQad(allocator, &layer.o_b);
        errdefer o_b.deinit();
        var shared_gate = try DenseLinear.initFromQad(allocator, &layer.shared_gate);
        errdefer shared_gate.deinit();
        var shared_up = try DenseLinear.initFromQad(allocator, &layer.shared_up);
        errdefer shared_up.deinit();
        var shared_down = try DenseLinear.initFromQad(allocator, &layer.shared_down);
        errdefer shared_down.deinit();

        const o_a = try allocator.alloc(DenseLinear, sh.o_groups);
        var oa_built: usize = 0;
        errdefer {
            for (0..oa_built) |i| o_a[i].deinit();
            allocator.free(o_a);
        }
        for (0..sh.o_groups) |g| {
            o_a[g] = try DenseLinear.initFromQad(allocator, &layer.o_a[g]);
            oa_built = g + 1;
        }

        const b = &layer.batched;
        const expert_w_gu = try allocator.dupe(f32, b.w_gu);
        errdefer allocator.free(expert_w_gu);
        const expert_w_dn = try allocator.dupe(f32, b.w_dn);
        errdefer allocator.free(expert_w_dn);
        const expert_eff_gu = try allocator.alloc(f32, b.rs_gu.len);
        errdefer allocator.free(expert_eff_gu);
        for (b.rs_gu, 0..) |rs, i| {
            const sm: f32 = if (b.plain8_mask_gu[i]) 1.0 else b.scale_mult_gu[i];
            expert_eff_gu[i] = rs * sm;
        }
        const expert_eff_dn = try allocator.alloc(f32, b.rs_dn.len);
        errdefer allocator.free(expert_eff_dn);
        for (b.rs_dn, 0..) |rs, i| {
            const sm: f32 = if (b.plain8_mask_dn[i]) 1.0 else b.scale_mult_dn[i];
            expert_eff_dn[i] = rs * sm;
        }

        return TeacherLayer{
            .allocator = allocator,
            .cfg = cfg,
            .shape = sh,
            .input_norm = input_norm,
            .post_norm = post_norm,
            .q_norm = q_norm,
            .kv_norm = kv_norm,
            .router_weight = router_weight,
            .router_bias = router_bias,
            .q_a = q_a,
            .q_b = q_b,
            .kv_a = kv_a,
            .kv_b = kv_b,
            .o_a = o_a,
            .o_b = o_b,
            .shared_gate = shared_gate,
            .shared_up = shared_up,
            .shared_down = shared_down,
            .expert_w_gu = expert_w_gu,
            .expert_w_dn = expert_w_dn,
            .expert_eff_gu = expert_eff_gu,
            .expert_eff_dn = expert_eff_dn,
            .expert_num_experts = b.num_experts,
            .expert_inter = b.inter_dim,
            .expert_h = b.h_dim,
            .gu_rot_in = b.gu_rot_in,
            .gu_col_seed = b.gu_col_seed,
            .gu_col_off = b.gu_col_off,
            .dn_rot_in = b.dn_rot_in,
            .dn_col_seed = b.dn_col_seed,
            .dn_col_off = b.dn_col_off,
            .dn_outer_svh = b.dn_outer_svh,
            .dn_rot_out = b.dn_rot_out,
            .dn_row_seed = b.dn_row_seed,
            .dn_row_off = b.dn_row_off,
        };
    }

    pub fn deinit(self: *TeacherLayer) void {
        self.allocator.free(self.input_norm);
        self.allocator.free(self.post_norm);
        self.allocator.free(self.q_norm);
        self.allocator.free(self.kv_norm);
        self.allocator.free(self.router_weight);
        self.allocator.free(self.router_bias);
        self.q_a.deinit();
        self.q_b.deinit();
        self.kv_a.deinit();
        self.kv_b.deinit();
        for (self.o_a) |*d| d.deinit();
        self.allocator.free(self.o_a);
        self.o_b.deinit();
        self.shared_gate.deinit();
        self.shared_up.deinit();
        self.shared_down.deinit();
        self.allocator.free(self.expert_w_gu);
        self.allocator.free(self.expert_w_dn);
        self.allocator.free(self.expert_eff_gu);
        self.allocator.free(self.expert_eff_dn);
        self.* = undefined;
    }

    pub fn forward(
        self: *const TeacherLayer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        if (tokens == 0) return error.InvalidShape;
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (x.len != tokens * H) return error.InvalidShape;

        const norm_x = try allocator.alloc(f32, tokens * H);
        defer allocator.free(norm_x);
        rmsNormRows(norm_x, x, self.input_norm, tokens, H, cfg.rms_norm_eps, null);
        const norm_padded = try padRows(allocator, norm_x, tokens, H, self.q_a.cols);
        defer allocator.free(norm_padded);

        const q_a_out = try allocator.alloc(f32, tokens * sh.q_lora);
        defer allocator.free(q_a_out);
        try self.q_a.forward(allocator, norm_padded, tokens, q_a_out);
        const q_norm_out = try allocator.alloc(f32, tokens * sh.q_lora);
        defer allocator.free(q_norm_out);
        rmsNormRows(q_norm_out, q_a_out, self.q_norm, tokens, sh.q_lora, cfg.rms_norm_eps, null);
        const q_b_padded = try padRows(allocator, q_norm_out, tokens, sh.q_lora, self.q_b.cols);
        defer allocator.free(q_b_padded);
        const q_b_out = try allocator.alloc(f32, tokens * sh.q_proj_rows);
        defer allocator.free(q_b_out);
        try self.q_b.forward(allocator, q_b_padded, tokens, q_b_out);

        const kv_a_out = try allocator.alloc(f32, tokens * sh.kv_a_rows);
        defer allocator.free(kv_a_out);
        try self.kv_a.forward(allocator, norm_padded, tokens, kv_a_out);
        const latent = try allocator.alloc(f32, tokens * sh.kv_lora);
        defer allocator.free(latent);
        const k_rope_in = try allocator.alloc(f32, tokens * sh.qk_rope);
        defer allocator.free(k_rope_in);
        for (0..tokens) |t| {
            const row = kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
            @memcpy(latent[t * sh.kv_lora ..][0..sh.kv_lora], row[0..sh.kv_lora]);
            @memcpy(k_rope_in[t * sh.qk_rope ..][0..sh.qk_rope], row[sh.kv_lora..][0..sh.qk_rope]);
        }
        const kv_norm_out = try allocator.alloc(f32, tokens * sh.kv_lora);
        defer allocator.free(kv_norm_out);
        rmsNormRows(kv_norm_out, latent, self.kv_norm, tokens, sh.kv_lora, cfg.rms_norm_eps, null);
        const kv_b_padded = try padRows(allocator, kv_norm_out, tokens, sh.kv_lora, self.kv_b.cols);
        defer allocator.free(kv_b_padded);
        const kv_b_out = try allocator.alloc(f32, tokens * sh.kv_b_rows);
        defer allocator.free(kv_b_out);
        try self.kv_b.forward(allocator, kv_b_padded, tokens, kv_b_out);

        var rope_table = try buildRopeTable(
            allocator,
            tokens,
            sh.qk_rope,
            cfg.rope_theta,
            cfg.position_offset,
        );
        defer rope_table.deinit();
        const q_rope_in = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_rope);
        defer allocator.free(q_rope_in);
        for (0..tokens) |t| {
            for (0..sh.num_heads) |h| {
                @memcpy(
                    q_rope_in[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope],
                    q_b_out[t * sh.q_proj_rows + h * sh.qk_dim + sh.qk_nope ..][0..sh.qk_rope],
                );
            }
        }
        const q_rope_rot = try allocator.alloc(f32, q_rope_in.len);
        defer allocator.free(q_rope_rot);
        ropeForward(&rope_table, q_rope_in, sh.num_heads, q_rope_rot);
        const k_rope_rot = try allocator.alloc(f32, k_rope_in.len);
        defer allocator.free(k_rope_rot);
        ropeForward(&rope_table, k_rope_in, 1, k_rope_rot);

        const q_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_dim);
        defer allocator.free(q_attn);
        const k_attn = try allocator.alloc(f32, q_attn.len);
        defer allocator.free(k_attn);
        const v_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.v_dim);
        defer allocator.free(v_attn);
        for (0..tokens) |t| {
            for (0..sh.num_heads) |h| {
                const qd = q_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                @memcpy(
                    qd[0..sh.qk_nope],
                    q_b_out[t * sh.q_proj_rows + h * sh.qk_dim ..][0..sh.qk_nope],
                );
                @memcpy(
                    qd[sh.qk_nope..][0..sh.qk_rope],
                    q_rope_rot[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope],
                );
                const kvb = kv_b_out[t * sh.kv_b_rows + h * (sh.qk_nope + sh.v_dim) ..][0 .. sh.qk_nope + sh.v_dim];
                const kd = k_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                @memcpy(kd[0..sh.qk_nope], kvb[0..sh.qk_nope]);
                @memcpy(kd[sh.qk_nope..][0..sh.qk_rope], k_rope_rot[t * sh.qk_rope ..][0..sh.qk_rope]);
                @memcpy(
                    v_attn[(t * sh.num_heads + h) * sh.v_dim ..][0..sh.v_dim],
                    kvb[sh.qk_nope..][0..sh.v_dim],
                );
            }
        }
        var sdpa_cache: SdpaCache = undefined;
        const sdpa_out = try sdpaForward(
            allocator,
            q_attn,
            k_attn,
            v_attn,
            tokens,
            sh.num_heads,
            sh.qk_dim,
            sh.v_dim,
            cfg.sliding_window,
            sdpaScaleFor(sh.qk_dim),
            &sdpa_cache,
        );
        defer sdpa_cache.deinit();
        defer allocator.free(sdpa_out);

        const o_lora_concat = try allocator.alloc(f32, tokens * sh.o_lora);
        defer allocator.free(o_lora_concat);
        @memset(o_lora_concat, 0.0);
        const group_padded = try allocator.alloc(f32, tokens * sh.pad_group_in);
        defer allocator.free(group_padded);
        const group_out = try allocator.alloc(f32, tokens * sh.group_rank);
        defer allocator.free(group_out);
        for (0..sh.o_groups) |g| {
            @memset(group_padded, 0.0);
            for (0..tokens) |t| {
                @memcpy(
                    group_padded[t * sh.pad_group_in ..][0..sh.group_in],
                    sdpa_out[t * sh.num_heads * sh.v_dim + g * sh.group_in ..][0..sh.group_in],
                );
            }
            try self.o_a[g].forward(allocator, group_padded, tokens, group_out);
            for (0..tokens) |t| {
                @memcpy(
                    o_lora_concat[t * sh.o_lora + g * sh.group_rank ..][0..sh.group_rank],
                    group_out[t * sh.group_rank ..][0..sh.group_rank],
                );
            }
        }
        const o_b_padded = try padRows(allocator, o_lora_concat, tokens, sh.o_lora, self.o_b.cols);
        defer allocator.free(o_b_padded);
        const attn_out = try allocator.alloc(f32, tokens * H);
        defer allocator.free(attn_out);
        try self.o_b.forward(allocator, o_b_padded, tokens, attn_out);

        const h = try allocator.alloc(f32, tokens * H);
        defer allocator.free(h);
        for (0..tokens * H) |i| h[i] = x[i] + attn_out[i];
        const moe_norm_out = try allocator.alloc(f32, tokens * H);
        defer allocator.free(moe_norm_out);
        rmsNormRows(moe_norm_out, h, self.post_norm, tokens, H, cfg.rms_norm_eps, null);
        const moe_padded = try padRows(allocator, moe_norm_out, tokens, H, self.shared_gate.cols);
        defer allocator.free(moe_padded);

        const shared_gate_out = try allocator.alloc(f32, tokens * sh.shared_inter);
        defer allocator.free(shared_gate_out);
        try self.shared_gate.forward(allocator, moe_padded, tokens, shared_gate_out);
        const shared_up_out = try allocator.alloc(f32, tokens * sh.shared_inter);
        defer allocator.free(shared_up_out);
        try self.shared_up.forward(allocator, moe_padded, tokens, shared_up_out);
        const shared_h = try allocator.alloc(f32, tokens * sh.shared_inter);
        defer allocator.free(shared_h);
        for (0..tokens * sh.shared_inter) |i| {
            shared_h[i] = clampedSwiGluFwd(shared_gate_out[i], shared_up_out[i], cfg.swiglu_limit);
        }
        const shared_down_padded = try padRows(allocator, shared_h, tokens, sh.shared_inter, self.shared_down.cols);
        defer allocator.free(shared_down_padded);
        const shared_out = try allocator.alloc(f32, tokens * H);
        defer allocator.free(shared_out);
        try self.shared_down.forward(allocator, shared_down_padded, tokens, shared_out);

        const router = try computeRouter(
            allocator,
            cfg,
            sh,
            self.router_weight,
            self.router_bias,
            moe_norm_out,
            tokens,
        );
        defer allocator.free(router.index);
        defer allocator.free(router.weights);

        const out = try allocator.alloc(f32, tokens * H);
        @memset(out, 0.0);
        const E = self.expert_num_experts;
        const I = self.expert_inter;
        const EH = self.expert_h;
        if (E == 0 or I == 0 or EH == 0) {
            allocator.free(out);
            return error.InvalidShape;
        }
        for (0..tokens) |t| {
            for (0..H) |c| {
                out[t * H + c] = x[t * H + c] + attn_out[t * H + c] + shared_out[t * H + c];
            }
        }
        const x_rot_gu = try allocator.dupe(f32, moe_padded);
        defer allocator.free(x_rot_gu);
        try qad.rotActivationInPlace(
            x_rot_gu,
            tokens,
            EH,
            self.gu_col_seed,
            self.gu_col_off,
            @intCast(self.gu_rot_in),
        );
        const gate_pre = try allocator.alloc(f32, I);
        defer allocator.free(gate_pre);
        const up_pre = try allocator.alloc(f32, I);
        defer allocator.free(up_pre);
        const h_vec = try allocator.alloc(f32, I);
        defer allocator.free(h_vec);
        const h_rot = try allocator.alloc(f32, I);
        defer allocator.free(h_rot);
        for (0..tokens) |t| {
            const xr = x_rot_gu[t * EH ..][0..EH];
            for (0..sh.top_k) |slot| {
                const e: usize = router.index[t * sh.top_k + slot];
                if (e >= E) {
                    allocator.free(out);
                    return error.InvalidExpertIndex;
                }
                const w = router.weights[t * sh.top_k + slot];
                const gu_base = e * 2 * I * EH;
                for (0..I) |r| {
                    const wg = self.expert_w_gu[gu_base + r * EH ..][0..EH];
                    const wu = self.expert_w_gu[gu_base + (I + r) * EH ..][0..EH];
                    var ag: f32 = 0.0;
                    var au: f32 = 0.0;
                    for (0..EH) |k| {
                        ag += xr[k] * wg[k];
                        au += xr[k] * wu[k];
                    }
                    gate_pre[r] = ag * self.expert_eff_gu[e * 2 * I + r];
                    up_pre[r] = au * self.expert_eff_gu[e * 2 * I + I + r];
                    h_vec[r] = clampedSwiGluFwd(gate_pre[r], up_pre[r], cfg.swiglu_limit);
                }
                @memcpy(h_rot, h_vec);
                try qad.rotActivationInPlace(
                    h_rot,
                    1,
                    I,
                    self.dn_col_seed,
                    self.dn_col_off,
                    @intCast(self.dn_rot_in),
                );
                const dn_base = e * EH * I;
                for (0..H) |r| {
                    const wd = self.expert_w_dn[dn_base + r * I ..][0..I];
                    var acc: f32 = 0.0;
                    for (0..I) |k| acc += h_rot[k] * wd[k];
                    out[t * H + r] += w * (acc * self.expert_eff_dn[e * EH + r]);
                }
            }
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn fillSyntheticInput(allocator: Allocator, tokens: usize, hidden: usize, seed: u32) ![]f32 {
    const x = try allocator.alloc(f32, tokens * hidden);
    for (x, 0..) |*v, i| {
        const h = mix32(seed +% @as(u32, @intCast(i)) *% 0x9E3779B9);
        const v1: f32 = @as(f32, @floatFromInt(h & 0xFFFF)) / 32767.5 - 1.0;
        const h2 = mix32(seed +% @as(u32, @intCast(i)) *% 0x85EBCA6B +% 7);
        const v2: f32 = @as(f32, @floatFromInt(h2 & 0xFFFF)) / 32767.5 - 1.0;
        v.* = 0.9 * v1 + 0.4 * v2;
    }
    return x;
}

fn anyNonZero(xs: []const f32) bool {
    for (xs) |v| {
        if (v != 0.0 and std.math.isFinite(v)) return true;
    }
    return false;
}

fn maxAbs(xs: []const f32) f32 {
    var m: f32 = 0.0;
    for (xs) |v| m = @max(m, @abs(v));
    return m;
}

test "dsv41 qad layer synthetic config teacher equivalent and perturbed loss" {
    const allocator = testing.allocator;
    const cfg = Config{
        .hidden_size = 64,
        .num_heads = 4,
        .kv_lora_rank = 32,
        .num_experts = 8,
        .top_k = 2,
    };
    try testing.expectEqual(@as(usize, 64), cfg.hidden_size);
    try testing.expectEqual(@as(usize, 4), cfg.num_heads);
    try testing.expectEqual(@as(usize, 32), cfg.kv_lora_rank);
    try testing.expectEqual(@as(usize, 8), cfg.num_experts);
    try testing.expectEqual(@as(usize, 2), cfg.top_k);
    try cfg.validate();

    var layer = try Layer.initSynthetic(allocator, cfg, 0xD5A41);
    defer layer.deinit();
    try testing.expectEqual(@as(usize, 8), layer.batched.num_experts);

    var teacher = try layer.makeTeacher(allocator);
    defer teacher.deinit();

    const tokens: usize = 6;
    const x = try fillSyntheticInput(allocator, tokens, cfg.hidden_size, 0x1234);
    defer allocator.free(x);
    const target = try teacher.forward(allocator, x, tokens);
    defer allocator.free(target);
    try testing.expect(qad.isFiniteSlice(target));

    const out_same = try layer.forwardNoGrad(allocator, x, tokens);
    defer allocator.free(out_same);
    try testing.expect(qad.isFiniteSlice(out_same));
    const loss_same = try qad.mseLoss(out_same, target);
    try testing.expect(std.math.isFinite(loss_same));
    try testing.expect(loss_same < 5e-4);

    // Perturb the student's trainable row scales and LUT positions while the
    // teacher snapshot keeps the original effective weights.
    for (layer.q_a.scale_mult) |*v| v.* = 1.25;
    for (layer.q_b.scale_mult) |*v| v.* = 0.8;
    layer.q_b.cb3_a_pos.?[0] += 1.0;
    for (layer.o_b.scale_mult) |*v| v.* = 1.15;
    for (layer.batched.scale_mult_gu) |*v| v.* = 1.2;
    for (layer.batched.scale_mult_dn) |*v| v.* = 0.85;

    const out_pert = try layer.forwardNoGrad(allocator, x, tokens);
    defer allocator.free(out_pert);
    try testing.expect(qad.isFiniteSlice(out_pert));
    const loss_pert = try qad.mseLoss(out_pert, target);
    try testing.expect(std.math.isFinite(loss_pert));
    try testing.expect(loss_pert > loss_same);
    try testing.expect(loss_pert > 1e-3);
}

test "dsv41 qad layer backward finite gradients and loss decreases over 3 AdamW steps" {
    const allocator = testing.allocator;
    const cfg = Config{};
    var layer = try Layer.initSynthetic(allocator, cfg, 0xABCDEF);
    defer layer.deinit();
    var teacher = try layer.makeTeacher(allocator);
    defer teacher.deinit();

    const tokens: usize = 4;
    const x = try fillSyntheticInput(allocator, tokens, cfg.hidden_size, 0x5678);
    defer allocator.free(x);
    const target = try teacher.forward(allocator, x, tokens);
    defer allocator.free(target);

    // Make the student start from perturbed trainable parameters so the
    // teacher target produces a non-trivial but learnable loss.
    for (layer.q_a.scale_mult) |*v| v.* = 1.1;
    for (layer.kv_a.scale_mult) |*v| v.* = 0.9;
    for (layer.shared_gate.scale_mult) |*v| v.* = 1.1;
    for (layer.batched.scale_mult_gu) |*v| v.* = 0.88;
    for (layer.batched.scale_mult_dn) |*v| v.* = 1.12;
    layer.q_b.cb3_a_pos.?[0] += 0.6;
    layer.q_b.cb3_b_pos.?[3] -= 0.4;
    layer.o_b.cb3_a_pos.?[1] += 0.5;

    var grads = try LayerGrads.init(allocator, &layer, tokens);
    defer grads.deinit();
    const lr: f32 = 0.05;
    const specs = try grads.adamwSpecs(&layer, allocator, lr);
    defer allocator.free(specs);
    var adam = try qad.AdamW.init(allocator, specs, .{});
    defer adam.deinit();

    var losses: [4]f32 = undefined;
    var saw_scale_grad = false;
    var saw_lut_grad = false;
    var saw_hidden_grad = false;

    for (0..3) |step| {
        grads.zero();
        var fwd = try layer.forwardGrad(allocator, x, tokens);
        defer fwd.deinit();
        losses[step] = try layer.lossAndBackward(allocator, &fwd, target, &grads);
        try testing.expect(std.math.isFinite(losses[step]));
        try testing.expect(qad.isFiniteSlice(fwd.out));
        try testing.expect(qad.isFiniteSlice(grads.grad_hidden));
        for (grads.o_a) |pg| {
            try testing.expect(qad.isFiniteSlice(pg.scale_mult));
        }
        try testing.expect(qad.isFiniteSlice(grads.q_b.cb3_a[0..]));
        try testing.expect(qad.isFiniteSlice(grads.q_b.cb3_b[0..]));
        try testing.expect(qad.isFiniteSlice(grads.expert_scale_mult_gu));
        try testing.expect(qad.isFiniteSlice(grads.expert_scale_mult_dn));
        if (anyNonZero(grads.q_a.scale_mult) or anyNonZero(grads.expert_scale_mult_gu)) saw_scale_grad = true;
        if (anyNonZero(grads.q_b.cb3_a[0..]) or anyNonZero(grads.q_b.cb3_b[0..]) or
            anyNonZero(grads.o_b.cb3_a[0..]) or anyNonZero(grads.o_b.cb3_b[0..]))
        {
            saw_lut_grad = true;
        }
        if (anyNonZero(grads.grad_hidden)) saw_hidden_grad = true;
        _ = adam.clipGradNorm(1.0);
        adam.step();
        layer.clampParams();
    }

    const out_final = try layer.forwardNoGrad(allocator, x, tokens);
    defer allocator.free(out_final);
    try testing.expect(qad.isFiniteSlice(out_final));
    losses[3] = try qad.mseLoss(out_final, target);

    try testing.expect(saw_scale_grad);
    try testing.expect(saw_lut_grad);
    try testing.expect(saw_hidden_grad);
    try testing.expect(losses[1] < losses[0]);
    try testing.expect(losses[2] < losses[1]);
    try testing.expect(losses[3] < losses[2]);
}
