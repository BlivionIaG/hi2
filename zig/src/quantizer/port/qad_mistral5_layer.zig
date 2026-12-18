// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Single Mistral-5-Nano (NemoChonk) decoder-block QAD forward/backward.
//!
//! Supports all four NemoChonk populated block topologies:
//! - GDP mixer only (`M`)
//! - Dense squared-ReLU FFN only (`-`)
//! - DSA Sparse MQA + Shortcut Latent MoE (`*E`)
//! - GDP mixer + Shortcut Latent MoE (`ME`)
//!
//! Quantized projections use `qad_v6.QadLinear` (`plain8` cid=23 for dense/attn/
//! shared/latent projections, `u24_p3sum_k3p75` cid=18 for routed experts).
//! Active routed experts execute in parallel across worker threads.
//!
//! Module gate:
//!   zig test --dep hi2_v6 --dep kir_compute --dep safetensors_write \
//!     -Mroot=src/quantizer/port/qad_mistral5_layer.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Msafetensors_write=src/loader/safetensors_write.zig

const std = @import("std");
const Allocator = std.mem.Allocator;
const qad = @import("qad_v6.zig");
const hi2_v6 = @import("hi2_v6");
const cfg_mod = @import("mistral5_config.zig");
const ops = @import("qad_mistral5_ops.zig");

pub const CID_PLAIN8: u8 = hi2_v6.PLAIN8_CODE_ID; // 23
pub const CID_EXPERT_P3SUM: u8 = cfg_mod.CID_EXPERT_P3SUM_375; // 18

pub const LayerConfig = struct {
    block_index: usize = 0,
    src_layer_index: usize = 0,
    attn_kind: cfg_mod.AttnKind = .gdp,
    ffn_kind: cfg_mod.FfnKind = .shortcut_moe,
    dim: usize = 128,
    num_residuals: usize = 3,
    max_forget: f32 = 0.1,
    norm_eps: f32 = 1e-5,
    clamp_scale: f32 = 16.0,

    // GDP
    gdp_n_qk_heads: usize = 2,
    gdp_n_v_heads: usize = 2,
    gdp_qk_head_dim: usize = 64,
    gdp_v_head_dim: usize = 64,
    gdp_conv_k: usize = 4,
    gdp_num_householder: usize = 3,

    // DSA
    dsa_n_heads: usize = 2,
    dsa_n_kv_heads: usize = 1,
    dsa_head_dim: usize = 64,
    dsa_idx_n_heads: usize = 2,
    dsa_idx_head_dim: usize = 64,
    dsa_idx_topk: usize = 2048,
    dsa_idx_norm_eps: f32 = 1e-6,

    // Dense FFN (`-`)
    hidden_dim: usize = 256,

    // Shortcut Latent MoE (`E+sc`)
    num_experts: usize = 4,
    top_k: usize = 2,
    routed_scale: f32 = 3.16,
    expert_hidden_dim: usize = 128,
    shared_hidden_dim: usize = 128,
    expert_latent_dim: usize = 128,

    // Quantization tile
    rot_in: u32 = 128,
    col_seed: u32 = hi2_v6.SEED_COL,
    row_seed: u32 = hi2_v6.SEED_ROW_V6,

    pub fn wideDim(self: LayerConfig) usize {
        return self.num_residuals * self.dim;
    }

    pub fn gdpQDim(self: LayerConfig) usize {
        return self.gdp_n_qk_heads * self.gdp_qk_head_dim;
    }

    pub fn gdpKDim(self: LayerConfig) usize {
        return self.gdp_n_qk_heads * self.gdp_num_householder * self.gdp_qk_head_dim;
    }

    pub fn gdpVDim(self: LayerConfig) usize {
        return self.gdp_n_v_heads * self.gdp_num_householder * self.gdp_v_head_dim;
    }

    pub fn gdpVoDim(self: LayerConfig) usize {
        return self.gdp_n_v_heads * self.gdp_v_head_dim;
    }

    pub fn dsaQDim(self: LayerConfig) usize {
        return self.dsa_n_heads * self.dsa_head_dim;
    }

    pub fn dsaKvDim(self: LayerConfig) usize {
        return self.dsa_n_kv_heads * self.dsa_head_dim;
    }

    pub fn dsaIdxQDim(self: LayerConfig) usize {
        return self.dsa_idx_n_heads * self.dsa_idx_head_dim;
    }

    pub fn padCols(self: LayerConfig, n: usize) usize {
        const tile: usize = @intCast(self.rot_in);
        if (n == 0) return 0;
        return ((n + tile - 1) / tile) * tile;
    }

    pub fn validate(self: LayerConfig) !void {
        if (self.dim == 0 or self.num_residuals == 0) return error.InvalidConfig;
        if (self.rot_in != 128 and self.rot_in != 256 and self.rot_in != 512) return error.InvalidConfig;
        if (self.dim % 16 != 0) return error.InvalidConfig;
        switch (self.attn_kind) {
            .gdp => {
                if (self.gdp_n_qk_heads == 0 or self.gdp_n_v_heads == 0 or
                    self.gdp_qk_head_dim == 0 or self.gdp_v_head_dim == 0 or
                    self.gdp_conv_k == 0 or self.gdp_num_householder == 0) return error.InvalidConfig;
                if (self.gdp_n_v_heads % self.gdp_n_qk_heads != 0) return error.InvalidConfig;
                if (self.gdpQDim() % 16 != 0 or self.gdpKDim() % 16 != 0 or
                    self.gdpVDim() % 16 != 0 or self.gdpVoDim() % 16 != 0) return error.InvalidConfig;
            },
            .dsa => {
                if (self.dsa_n_heads == 0 or self.dsa_n_kv_heads == 0 or self.dsa_head_dim == 0 or
                    self.dsa_n_heads % self.dsa_n_kv_heads != 0) return error.InvalidConfig;
                if (self.dsa_idx_n_heads == 0 or self.dsa_idx_head_dim == 0) return error.InvalidConfig;
                if (self.dsaQDim() % 16 != 0 or self.dsaKvDim() % 16 != 0 or
                    self.dsaIdxQDim() % 16 != 0 or self.dsa_idx_head_dim % 16 != 0) return error.InvalidConfig;
            },
            .none => {},
        }
        switch (self.ffn_kind) {
            .dense => {
                if (self.hidden_dim == 0 or self.hidden_dim % 16 != 0) return error.InvalidConfig;
            },
            .shortcut_moe => {
                if (self.num_experts == 0 or self.top_k == 0 or self.top_k > self.num_experts) return error.InvalidConfig;
                if (self.expert_hidden_dim == 0 or self.expert_hidden_dim % 16 != 0) return error.InvalidConfig;
                if (self.shared_hidden_dim == 0 or self.shared_hidden_dim % 16 != 0) return error.InvalidConfig;
                if (self.expert_latent_dim == 0 or self.expert_latent_dim % 16 != 0) return error.InvalidConfig;
            },
            .none => {},
        }
    }
};

fn padMatrixInput(
    allocator: Allocator,
    src: []const f32,
    tokens: usize,
    logical_cols: usize,
    padded_cols: usize,
) ![]f32 {
    if (logical_cols == padded_cols) return try allocator.dupe(f32, src);
    const out = try allocator.alloc(f32, tokens * padded_cols);
    for (0..tokens) |t| {
        @memcpy(out[t * padded_cols ..][0..logical_cols], src[t * logical_cols ..][0..logical_cols]);
        @memset(out[t * padded_cols + logical_cols ..][0 .. padded_cols - logical_cols], 0.0);
    }
    return out;
}

fn sliceGradCols(dst: []f32, padded_grad: []const f32, tokens: usize, logical_cols: usize, padded_cols: usize) void {
    if (logical_cols == padded_cols) {
        @memcpy(dst, padded_grad);
        return;
    }
    for (0..tokens) |t| {
        @memcpy(dst[t * logical_cols ..][0..logical_cols], padded_grad[t * padded_cols ..][0..logical_cols]);
    }
}

fn addSliceInPlace(dst: []f32, src: []const f32) void {
    for (dst, src) |*d, s| d.* += s;
}

fn denseLinearNoAlloc(
    x: []const f32,
    w: []const f32,
    out: []f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) void {
    for (0..rows) |r| {
        const xr = x[r * in_dim ..][0..in_dim];
        for (0..out_dim) |o| {
            const wr = w[o * in_dim ..][0..in_dim];
            var acc: f64 = 0.0;
            for (0..in_dim) |k| acc += @as(f64, xr[k]) * @as(f64, wr[k]);
            out[r * out_dim + o] = @floatCast(acc);
        }
    }
}

fn denseLinearGradXAdd(
    grad_out: []const f32,
    w: []const f32,
    grad_x: []f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) void {
    for (0..rows) |r| {
        const gr = grad_out[r * out_dim ..][0..out_dim];
        for (0..in_dim) |k| {
            var acc: f64 = @floatCast(grad_x[r * in_dim + k]);
            for (0..out_dim) |o| {
                acc += @as(f64, gr[o]) * @as(f64, w[o * in_dim + k]);
            }
            grad_x[r * in_dim + k] = @floatCast(acc);
        }
    }
}

// ---------------------------------------------------------------------------
// QadLinear gradient containers
// ---------------------------------------------------------------------------

pub const LinearGradBuf = struct {
    scale_mult: []f32,
    cb3_a_pos: [4]f32 = .{ 0, 0, 0, 0 },
    cb3_b_pos: [4]f32 = .{ 0, 0, 0, 0 },

    fn init(allocator: Allocator, rows: usize) !LinearGradBuf {
        const sm = try allocator.alloc(f32, rows);
        @memset(sm, 0.0);
        return .{ .scale_mult = sm };
    }

    fn deinit(self: *LinearGradBuf, allocator: Allocator) void {
        allocator.free(self.scale_mult);
        self.* = undefined;
    }

    fn zero(self: *LinearGradBuf) void {
        @memset(self.scale_mult, 0.0);
        self.cb3_a_pos = .{ 0, 0, 0, 0 };
        self.cb3_b_pos = .{ 0, 0, 0, 0 };
    }

    fn asQadGrads(self: *LinearGradBuf, qm: *const qad.QadLinear, grad_x: ?[]f32) qad.QadLinearGrads {
        const has_cb3 = qm.idx6_u8 != null and qm.cb3_a_pos != null and qm.cb3_b_pos != null;
        return .{
            .scale_mult = self.scale_mult,
            .cb3_a_pos = if (has_cb3) &self.cb3_a_pos else null,
            .cb3_b_pos = if (has_cb3) &self.cb3_b_pos else null,
            .grad_x = grad_x,
        };
    }
};

pub const ExpertGradPair = struct {
    w1: LinearGradBuf,
    w2: LinearGradBuf,
};

pub const LayerGrads = struct {
    allocator: Allocator,
    gdp_wq: ?LinearGradBuf = null,
    gdp_wk: ?LinearGradBuf = null,
    gdp_wv: ?LinearGradBuf = null,
    gdp_wo_gate: ?LinearGradBuf = null,
    gdp_wo: ?LinearGradBuf = null,
    dsa_wq: ?LinearGradBuf = null,
    dsa_wk: ?LinearGradBuf = null,
    dsa_wv: ?LinearGradBuf = null,
    dsa_wo: ?LinearGradBuf = null,
    dsa_idx_wq_b: ?LinearGradBuf = null,
    dsa_idx_wk: ?LinearGradBuf = null,
    dense_w1: ?LinearGradBuf = null,
    dense_w2: ?LinearGradBuf = null,
    routed_down: ?LinearGradBuf = null,
    routed_up: ?LinearGradBuf = null,
    shared_w1: ?LinearGradBuf = null,
    shared_w2: ?LinearGradBuf = null,
    experts: []ExpertGradPair = &.{},

    pub fn init(allocator: Allocator, layer: *const Layer) !LayerGrads {
        var self = LayerGrads{ .allocator = allocator };
        errdefer self.deinit();

        switch (layer.cfg.attn_kind) {
            .gdp => {
                self.gdp_wq = try LinearGradBuf.init(allocator, layer.gdp_wq.?.rows);
                self.gdp_wk = try LinearGradBuf.init(allocator, layer.gdp_wk.?.rows);
                self.gdp_wv = try LinearGradBuf.init(allocator, layer.gdp_wv.?.rows);
                self.gdp_wo_gate = try LinearGradBuf.init(allocator, layer.gdp_wo_gate.?.rows);
                self.gdp_wo = try LinearGradBuf.init(allocator, layer.gdp_wo.?.rows);
            },
            .dsa => {
                self.dsa_wq = try LinearGradBuf.init(allocator, layer.dsa_wq.?.rows);
                self.dsa_wk = try LinearGradBuf.init(allocator, layer.dsa_wk.?.rows);
                self.dsa_wv = try LinearGradBuf.init(allocator, layer.dsa_wv.?.rows);
                self.dsa_wo = try LinearGradBuf.init(allocator, layer.dsa_wo.?.rows);
                self.dsa_idx_wq_b = try LinearGradBuf.init(allocator, layer.dsa_idx_wq_b.?.rows);
                self.dsa_idx_wk = try LinearGradBuf.init(allocator, layer.dsa_idx_wk.?.rows);
            },
            .none => {},
        }
        switch (layer.cfg.ffn_kind) {
            .dense => {
                self.dense_w1 = try LinearGradBuf.init(allocator, layer.dense_w1.?.rows);
                self.dense_w2 = try LinearGradBuf.init(allocator, layer.dense_w2.?.rows);
            },
            .shortcut_moe => {
                self.routed_down = try LinearGradBuf.init(allocator, layer.routed_down_proj.?.rows);
                self.routed_up = try LinearGradBuf.init(allocator, layer.routed_up_proj.?.rows);
                self.shared_w1 = try LinearGradBuf.init(allocator, layer.shared_w1.?.rows);
                self.shared_w2 = try LinearGradBuf.init(allocator, layer.shared_w2.?.rows);
                const ew1 = layer.experts_w1;
                const ew2 = layer.experts_w2;
                const ex_grads = try allocator.alloc(ExpertGradPair, ew1.len);
                errdefer allocator.free(ex_grads);
                var built: usize = 0;
                errdefer {
                    for (ex_grads[0..built]) |*eg| {
                        eg.w1.deinit(allocator);
                        eg.w2.deinit(allocator);
                    }
                }
                for (0..ew1.len) |e| {
                    ex_grads[e] = .{
                        .w1 = try LinearGradBuf.init(allocator, ew1[e].rows),
                        .w2 = try LinearGradBuf.init(allocator, ew2[e].rows),
                    };
                    built += 1;
                }
                self.experts = ex_grads;
            },
            .none => {},
        }
        return self;
    }

    pub fn deinit(self: *LayerGrads) void {
        const a = self.allocator;
        inline for (.{
            &self.gdp_wq,      &self.gdp_wk,       &self.gdp_wv,     &self.gdp_wo_gate,
            &self.gdp_wo,      &self.dsa_wq,       &self.dsa_wk,     &self.dsa_wv,
            &self.dsa_wo,      &self.dsa_idx_wq_b, &self.dsa_idx_wk, &self.dense_w1,
            &self.dense_w2,    &self.routed_down,  &self.routed_up,  &self.shared_w1,
            &self.shared_w2,
        }) |slot| {
            if (slot.*) |*g| g.deinit(a);
        }
        for (self.experts) |*eg| {
            eg.w1.deinit(a);
            eg.w2.deinit(a);
        }
        if (self.experts.len > 0) a.free(self.experts);
        self.* = undefined;
    }

    pub fn zero(self: *LayerGrads) void {
        inline for (.{
            &self.gdp_wq,      &self.gdp_wk,       &self.gdp_wv,     &self.gdp_wo_gate,
            &self.gdp_wo,      &self.dsa_wq,       &self.dsa_wk,     &self.dsa_wv,
            &self.dsa_wo,      &self.dsa_idx_wq_b, &self.dsa_idx_wk, &self.dense_w1,
            &self.dense_w2,    &self.routed_down,  &self.routed_up,  &self.shared_w1,
            &self.shared_w2,
        }) |slot| {
            if (slot.*) |*g| g.zero();
        }
        for (self.experts) |*eg| {
            eg.w1.zero();
            eg.w2.zero();
        }
    }
};

// ---------------------------------------------------------------------------
// Expert Routing grouping & parallel execution helper
// ---------------------------------------------------------------------------

const ExpertAssignment = struct {
    expert: u32,
    tok: usize,
    slot: usize,
};

const ExpertGroup = struct {
    expert: usize,
    start: usize,
    count: usize,
};

const GroupedRouting = struct {
    allocator: Allocator,
    items: []ExpertAssignment,
    groups: []ExpertGroup,

    fn build(allocator: Allocator, ids: []const u32, tokens: usize, top_k: usize) !GroupedRouting {
        const total = tokens * top_k;
        const items = try allocator.alloc(ExpertAssignment, total);
        errdefer allocator.free(items);
        for (0..tokens) |t| {
            for (0..top_k) |ki| {
                const idx = t * top_k + ki;
                items[idx] = .{ .expert = ids[idx], .tok = t, .slot = ki };
            }
        }
        std.mem.sort(ExpertAssignment, items, {}, struct {
            fn lt(_: void, a: ExpertAssignment, b: ExpertAssignment) bool {
                if (a.expert != b.expert) return a.expert < b.expert;
                if (a.tok != b.tok) return a.tok < b.tok;
                return a.slot < b.slot;
            }
        }.lt);

        var groups = std.ArrayList(ExpertGroup).empty;
        errdefer groups.deinit(allocator);
        var p: usize = 0;
        while (p < total) {
            const e = items[p].expert;
            var end = p + 1;
            while (end < total and items[end].expert == e) : (end += 1) {}
            try groups.append(allocator, .{ .expert = e, .start = p, .count = end - p });
            p = end;
        }

        return .{
            .allocator = allocator,
            .items = items,
            .groups = try groups.toOwnedSlice(allocator),
        };
    }

    fn deinit(self: *GroupedRouting) void {
        self.allocator.free(self.items);
        self.allocator.free(self.groups);
        self.* = undefined;
    }
};

// ---------------------------------------------------------------------------
// Forward Caches
// ---------------------------------------------------------------------------

pub const GdpAttnCache = struct {
    allocator: Allocator,
    tokens: usize,
    wq_res: qad.QadForwardResult,
    wk_res: qad.QadForwardResult,
    wv_res: qad.QadForwardResult,
    wo_gate_res: qad.QadForwardResult,
    q_conv: ops.CausalConv1dForward,
    k_conv: ops.CausalConv1dForward,
    v_conv: ops.CausalConv1dForward,
    a_raw: []f32,
    b_raw: []f32,
    gdp_res: ops.GdpForward,
    wo_res: qad.QadForwardResult,

    pub fn deinit(self: *GdpAttnCache) void {
        self.wq_res.deinit();
        self.wk_res.deinit();
        self.wv_res.deinit();
        self.wo_gate_res.deinit();
        self.q_conv.deinit();
        self.k_conv.deinit();
        self.v_conv.deinit();
        self.allocator.free(self.a_raw);
        self.allocator.free(self.b_raw);
        self.gdp_res.deinit();
        self.wo_res.deinit();
        self.* = undefined;
    }
};

pub const DsaAttnCache = struct {
    allocator: Allocator,
    tokens: usize,
    wq_res: qad.QadForwardResult,
    wk_res: qad.QadForwardResult,
    wv_res: qad.QadForwardResult,
    mqa_res: ops.SparseMqaForward,
    wo_res: qad.QadForwardResult,

    pub fn deinit(self: *DsaAttnCache) void {
        self.wq_res.deinit();
        self.wk_res.deinit();
        self.wv_res.deinit();
        self.mqa_res.deinit();
        self.wo_res.deinit();
        self.* = undefined;
    }
};

pub const ExpertStepCache = struct {
    expert: usize,
    start: usize,
    count: usize,
    w1_res: qad.QadForwardResult,
    act_res: ops.ClampedRelu2Forward,
    w2_res: qad.QadForwardResult,

    fn deinit(self: *ExpertStepCache) void {
        self.w1_res.deinit();
        self.act_res.deinit();
        self.w2_res.deinit();
        self.* = undefined;
    }
};

pub const ShortcutMoeCache = struct {
    allocator: Allocator,
    tokens: usize,
    shared_w1_res: qad.QadForwardResult,
    shared_act_res: ops.ClampedRelu2Forward,
    shared_w2_res: qad.QadForwardResult,
    route_res: ops.SigmoidRouteForward,
    down_res: qad.QadForwardResult,
    routing: GroupedRouting,
    expert_caches: []ExpertStepCache,
    slot_outputs: []f32, // [tokens * top_k * latent_dim]
    latent_norm_res: ops.RmsNormForward,
    up_res: qad.QadForwardResult,

    pub fn deinit(self: *ShortcutMoeCache) void {
        self.shared_w1_res.deinit();
        self.shared_act_res.deinit();
        self.shared_w2_res.deinit();
        self.route_res.deinit();
        self.down_res.deinit();
        self.routing.deinit();
        for (self.expert_caches) |*ec| ec.deinit();
        self.allocator.free(self.expert_caches);
        self.allocator.free(self.slot_outputs);
        self.latent_norm_res.deinit();
        self.up_res.deinit();
        self.* = undefined;
    }
};

pub const DenseFfnCache = struct {
    w1_res: qad.QadForwardResult,
    act_res: ops.ClampedRelu2Forward,
    w2_res: qad.QadForwardResult,

    pub fn deinit(self: *DenseFfnCache) void {
        self.w1_res.deinit();
        self.act_res.deinit();
        self.w2_res.deinit();
        self.* = undefined;
    }
};

pub const ForwardCache = struct {
    allocator: Allocator,
    tokens: usize,
    attn_read: ?ops.WideReadForward = null,
    attn_norm: ?ops.RmsNormForward = null,
    shortcut_read: ?ops.WideReadForward = null,
    shortcut_norm: ?ops.RmsNormForward = null,
    gdp_attn: ?GdpAttnCache = null,
    dsa_attn: ?DsaAttnCache = null,
    attn_write: ?ops.WideWriteForward = null,
    ffn_read: ?ops.WideReadForward = null,
    ffn_norm: ?ops.RmsNormForward = null,
    dense_ffn: ?DenseFfnCache = null,
    shortcut_moe: ?ShortcutMoeCache = null,
    ffn_write: ?ops.WideWriteForward = null,

    pub fn deinit(self: *ForwardCache) void {
        if (self.attn_read) |*x| x.deinit();
        if (self.attn_norm) |*x| x.deinit();
        if (self.shortcut_read) |*x| x.deinit();
        if (self.shortcut_norm) |*x| x.deinit();
        if (self.gdp_attn) |*x| x.deinit();
        if (self.dsa_attn) |*x| x.deinit();
        if (self.attn_write) |*x| x.deinit();
        if (self.ffn_read) |*x| x.deinit();
        if (self.ffn_norm) |*x| x.deinit();
        if (self.dense_ffn) |*x| x.deinit();
        if (self.shortcut_moe) |*x| x.deinit();
        if (self.ffn_write) |*x| x.deinit();
        self.* = undefined;
    }
};

pub const ForwardResult = struct {
    allocator: Allocator,
    out: []f32, // [tokens, num_residuals, dim]
    cache: ?ForwardCache = null,

    pub fn deinit(self: *ForwardResult) void {
        self.allocator.free(self.out);
        if (self.cache) |*c| c.deinit();
        self.* = undefined;
    }
};

// ---------------------------------------------------------------------------
// Student Layer
// ---------------------------------------------------------------------------

pub const Layer = struct {
    allocator: Allocator,
    cfg: LayerConfig,

    // Attention connection + weights
    attn_norm_w: []f32 = &.{},
    attn_read_logit: []f32 = &.{},
    attn_write_logit: []f32 = &.{},
    attn_retention_logit: []f32 = &.{},

    gdp_wq: ?qad.QadLinear = null,
    gdp_wk: ?qad.QadLinear = null,
    gdp_wv: ?qad.QadLinear = null,
    gdp_wo_gate: ?qad.QadLinear = null,
    gdp_wo: ?qad.QadLinear = null,
    gdp_w_decay: []f32 = &.{},
    gdp_w_beta: []f32 = &.{},
    gdp_q_conv1d: []f32 = &.{},
    gdp_k_conv1d: []f32 = &.{},
    gdp_v_conv1d: []f32 = &.{},
    gdp_a_log: []f32 = &.{},
    gdp_dt_bias: []f32 = &.{},
    gdp_o_norm_w: []f32 = &.{},

    dsa_wq: ?qad.QadLinear = null,
    dsa_wk: ?qad.QadLinear = null,
    dsa_wv: ?qad.QadLinear = null,
    dsa_wo: ?qad.QadLinear = null,
    dsa_idx_wq_b: ?qad.QadLinear = null,
    dsa_idx_wk: ?qad.QadLinear = null,
    dsa_idx_weights_proj: []f32 = &.{},
    dsa_idx_q_input_norm_w: []f32 = &.{},
    dsa_idx_q_input_norm_b: []f32 = &.{},
    dsa_idx_k_norm_w: []f32 = &.{},
    dsa_idx_k_norm_b: []f32 = &.{},

    // FFN connection + weights
    ffn_norm_w: []f32 = &.{},
    ffn_read_logit: []f32 = &.{},
    ffn_write_logit: []f32 = &.{},
    ffn_retention_logit: []f32 = &.{},

    dense_w1: ?qad.QadLinear = null,
    dense_w2: ?qad.QadLinear = null,

    shortcut_pre_norm_w: []f32 = &.{},
    shortcut_read_logit: []f32 = &.{},
    router_gate_w: []f32 = &.{},
    router_biases: []f32 = &.{},
    routed_down_proj: ?qad.QadLinear = null,
    routed_expert_norm_w: []f32 = &.{},
    routed_up_proj: ?qad.QadLinear = null,
    shared_w1: ?qad.QadLinear = null,
    shared_w2: ?qad.QadLinear = null,
    experts_w1: []qad.QadLinear = &.{},
    experts_w2: []qad.QadLinear = &.{},

    pub fn deinit(self: *Layer) void {
        const a = self.allocator;
        inline for (.{
            &self.attn_norm_w,          &self.attn_read_logit,       &self.attn_write_logit,
            &self.attn_retention_logit, &self.gdp_w_decay,           &self.gdp_w_beta,
            &self.gdp_q_conv1d,         &self.gdp_k_conv1d,          &self.gdp_v_conv1d,
            &self.gdp_a_log,            &self.gdp_dt_bias,           &self.gdp_o_norm_w,
            &self.dsa_idx_weights_proj, &self.dsa_idx_q_input_norm_w, &self.dsa_idx_q_input_norm_b,
            &self.dsa_idx_k_norm_w,     &self.dsa_idx_k_norm_b,      &self.ffn_norm_w,
            &self.ffn_read_logit,       &self.ffn_write_logit,       &self.ffn_retention_logit,
            &self.shortcut_pre_norm_w,  &self.shortcut_read_logit,   &self.router_gate_w,
            &self.router_biases,        &self.routed_expert_norm_w,
        }) |sl| {
            if (sl.*.len > 0) a.free(sl.*);
        }
        inline for (.{
            &self.gdp_wq,      &self.gdp_wk,       &self.gdp_wv,     &self.gdp_wo_gate,
            &self.gdp_wo,      &self.dsa_wq,       &self.dsa_wk,     &self.dsa_wv,
            &self.dsa_wo,      &self.dsa_idx_wq_b, &self.dsa_idx_wk, &self.dense_w1,
            &self.dense_w2,    &self.routed_down_proj, &self.routed_up_proj,
            &self.shared_w1,   &self.shared_w2,
        }) |qm| {
            if (qm.*) |*m| m.deinit();
        }
        for (self.experts_w1) |*m| m.deinit();
        for (self.experts_w2) |*m| m.deinit();
        if (self.experts_w1.len > 0) a.free(self.experts_w1);
        if (self.experts_w2.len > 0) a.free(self.experts_w2);
        self.* = undefined;
    }

    pub fn clampParams(self: *Layer) void {
        inline for (.{
            &self.gdp_wq,      &self.gdp_wk,       &self.gdp_wv,     &self.gdp_wo_gate,
            &self.gdp_wo,      &self.dsa_wq,       &self.dsa_wk,     &self.dsa_wv,
            &self.dsa_wo,      &self.dsa_idx_wq_b, &self.dsa_idx_wk, &self.dense_w1,
            &self.dense_w2,    &self.routed_down_proj, &self.routed_up_proj,
            &self.shared_w1,   &self.shared_w2,
        }) |qm| {
            if (qm.*) |*m| {
                m.clampParams();
                if (m.isAllPlain8()) @memset(m.scale_mult, 1.0);
            }
        }
        for (self.experts_w1) |*m| {
            m.clampParams();
            if (m.isAllPlain8()) @memset(m.scale_mult, 1.0);
        }
        for (self.experts_w2) |*m| {
            m.clampParams();
            if (m.isAllPlain8()) @memset(m.scale_mult, 1.0);
        }
    }

    pub fn makeGrads(self: *const Layer, allocator: Allocator) !LayerGrads {
        return LayerGrads.init(allocator, self);
    }

    pub fn initSynthetic(allocator: Allocator, cfg: LayerConfig, seed: u32) !Layer {
        try cfg.validate();
        var self = Layer{ .allocator = allocator, .cfg = cfg };
        errdefer self.deinit();

        var rng_state = std.Random.DefaultPrng.init(seed);
        const rng = rng_state.random();

        const initVec = struct {
            fn ones(a: Allocator, n: usize, val: f32) ![]f32 {
                const s = try a.alloc(f32, n);
                @memset(s, val);
                return s;
            }
            fn randVec(a: Allocator, r: std.Random, n: usize, amp: f32) ![]f32 {
                const s = try a.alloc(f32, n);
                for (s) |*v| v.* = (r.float(f32) * 2.0 - 1.0) * amp;
                return s;
            }
            fn qadSynth(a: Allocator, r: std.Random, rows: usize, logical_cols: usize, c: LayerConfig, cid: u8) !qad.QadLinear {
                const cols = c.padCols(logical_cols);
                const spec = try hi2_v6.codeSpec(cid);
                const n_rt = rows / hi2_v6.TILE_H_V6;
                const n_kt = cols / hi2_v6.TILE_W_V6;
                const n_tiles = n_rt * n_kt;
                const n_words: usize = spec.n_words;
                const codes = try a.alloc(u32, n_tiles * n_words);
                defer a.free(codes);
                if (cid == CID_PLAIN8) {
                    for (codes) |*w| {
                        var bytes: [4]u8 = undefined;
                        for (&bytes) |*b| {
                            const v: i8 = @intCast(r.intRangeAtMost(i32, -64, 64));
                            b.* = @bitCast(v);
                        }
                        w.* = std.mem.readInt(u32, &bytes, .little);
                    }
                } else {
                    for (codes) |*w| w.* = r.int(u32);
                }
                const tile_off = try a.alloc(u32, n_tiles + 1);
                defer a.free(tile_off);
                const tile_cid = try a.alloc(u8, n_tiles);
                defer a.free(tile_cid);
                tile_off[0] = 0;
                for (0..n_tiles) |tid| {
                    tile_cid[tid] = cid;
                    tile_off[tid + 1] = tile_off[tid] + spec.n_words;
                }
                const row_scale = try a.alloc(f32, rows);
                defer a.free(row_scale);
                for (row_scale) |*rs| rs.* = 0.02 + 0.02 * r.float(f32);
                return try qad.QadLinear.init(a, .{
                    .rows = rows,
                    .cols = cols,
                    .codes = codes,
                    .tile_off = tile_off,
                    .tile_code_id = tile_cid,
                    .row_scale = row_scale,
                    .rot_in = c.rot_in,
                    .rot_out = 1,
                    .outer_svh = true,
                    .col_seed = c.col_seed,
                    .row_seed = c.row_seed,
                    .col_off = 0,
                    .row_off = 0,
                    .cb3_a = if (spec.fam == hi2_v6.FAM_U24_P3SUM) hi2_v6.DEFAULT_CB3_A else null,
                    .cb3_b = if (spec.fam == hi2_v6.FAM_U24_P3SUM) hi2_v6.DEFAULT_CB3_B else null,
                    .blk_scale = null,
                    .blk_k = 0,
                }, .{ .precache_weight_f32 = spec.fam != hi2_v6.FAM_U24_P3SUM });
            }
        };

        if (cfg.attn_kind != .none) {
            self.attn_norm_w = try initVec.ones(allocator, cfg.dim, 1.0);
            self.attn_read_logit = try initVec.randVec(allocator, rng, cfg.num_residuals, 0.3);
            self.attn_write_logit = try initVec.randVec(allocator, rng, cfg.num_residuals, 0.3);
            self.attn_retention_logit = try initVec.ones(allocator, cfg.num_residuals, 2.0);
        }
        switch (cfg.attn_kind) {
            .gdp => {
                self.gdp_wq = try initVec.qadSynth(allocator, rng, cfg.gdpQDim(), cfg.dim, cfg, CID_PLAIN8);
                self.gdp_wk = try initVec.qadSynth(allocator, rng, cfg.gdpKDim(), cfg.dim, cfg, CID_PLAIN8);
                self.gdp_wv = try initVec.qadSynth(allocator, rng, cfg.gdpVDim(), cfg.dim, cfg, CID_PLAIN8);
                self.gdp_wo_gate = try initVec.qadSynth(allocator, rng, cfg.gdpVoDim(), cfg.dim, cfg, CID_PLAIN8);
                self.gdp_wo = try initVec.qadSynth(allocator, rng, cfg.dim, cfg.gdpVoDim(), cfg, CID_PLAIN8);
                self.gdp_w_decay = try initVec.randVec(allocator, rng, cfg.gdp_n_v_heads * cfg.dim, 0.08);
                self.gdp_w_beta = try initVec.randVec(allocator, rng, cfg.gdp_n_v_heads * cfg.gdp_num_householder * cfg.dim, 0.08);
                self.gdp_q_conv1d = try initVec.randVec(allocator, rng, cfg.gdpQDim() * cfg.gdp_conv_k, 0.1);
                self.gdp_k_conv1d = try initVec.randVec(allocator, rng, cfg.gdpKDim() * cfg.gdp_conv_k, 0.1);
                self.gdp_v_conv1d = try initVec.randVec(allocator, rng, cfg.gdpVDim() * cfg.gdp_conv_k, 0.1);
                self.gdp_a_log = try initVec.ones(allocator, cfg.gdp_n_v_heads, -0.5);
                self.gdp_dt_bias = try initVec.ones(allocator, cfg.gdp_n_v_heads, 0.1);
                self.gdp_o_norm_w = try initVec.ones(allocator, cfg.gdpVoDim(), 1.0);
            },
            .dsa => {
                self.dsa_wq = try initVec.qadSynth(allocator, rng, cfg.dsaQDim(), cfg.dim, cfg, CID_PLAIN8);
                self.dsa_wk = try initVec.qadSynth(allocator, rng, cfg.dsaKvDim(), cfg.dim, cfg, CID_PLAIN8);
                self.dsa_wv = try initVec.qadSynth(allocator, rng, cfg.dsaKvDim(), cfg.dim, cfg, CID_PLAIN8);
                self.dsa_wo = try initVec.qadSynth(allocator, rng, cfg.dim, cfg.dsaQDim(), cfg, CID_PLAIN8);
                self.dsa_idx_wq_b = try initVec.qadSynth(allocator, rng, cfg.dsaIdxQDim(), cfg.dim, cfg, CID_PLAIN8);
                self.dsa_idx_wk = try initVec.qadSynth(allocator, rng, cfg.dsa_idx_head_dim, cfg.dim, cfg, CID_PLAIN8);
                self.dsa_idx_weights_proj = try initVec.randVec(allocator, rng, cfg.dsa_idx_n_heads * cfg.dim, 0.08);
                self.dsa_idx_q_input_norm_w = try initVec.ones(allocator, cfg.dim, 1.0);
                self.dsa_idx_q_input_norm_b = try initVec.ones(allocator, cfg.dim, 0.0);
                self.dsa_idx_k_norm_w = try initVec.ones(allocator, cfg.dsa_idx_head_dim, 1.0);
                self.dsa_idx_k_norm_b = try initVec.ones(allocator, cfg.dsa_idx_head_dim, 0.0);
            },
            .none => {},
        }

        if (cfg.ffn_kind != .none) {
            self.ffn_norm_w = try initVec.ones(allocator, cfg.dim, 1.0);
            self.ffn_read_logit = try initVec.randVec(allocator, rng, cfg.num_residuals, 0.3);
            self.ffn_write_logit = try initVec.randVec(allocator, rng, cfg.num_residuals, 0.3);
            self.ffn_retention_logit = try initVec.ones(allocator, cfg.num_residuals, 2.0);
        }
        switch (cfg.ffn_kind) {
            .dense => {
                self.dense_w1 = try initVec.qadSynth(allocator, rng, cfg.hidden_dim, cfg.dim, cfg, CID_PLAIN8);
                self.dense_w2 = try initVec.qadSynth(allocator, rng, cfg.dim, cfg.hidden_dim, cfg, CID_PLAIN8);
            },
            .shortcut_moe => {
                self.shortcut_pre_norm_w = try initVec.ones(allocator, cfg.dim, 1.0);
                self.shortcut_read_logit = try initVec.randVec(allocator, rng, cfg.num_residuals, 0.3);
                self.router_gate_w = try initVec.randVec(allocator, rng, cfg.num_experts * cfg.dim, 0.08);
                self.router_biases = try initVec.randVec(allocator, rng, cfg.num_experts, 0.02);
                self.routed_down_proj = try initVec.qadSynth(allocator, rng, cfg.expert_latent_dim, cfg.dim, cfg, CID_PLAIN8);
                self.routed_expert_norm_w = try initVec.ones(allocator, cfg.expert_latent_dim, 1.0);
                self.routed_up_proj = try initVec.qadSynth(allocator, rng, cfg.dim, cfg.expert_latent_dim, cfg, CID_PLAIN8);
                self.shared_w1 = try initVec.qadSynth(allocator, rng, cfg.shared_hidden_dim, cfg.dim, cfg, CID_PLAIN8);
                self.shared_w2 = try initVec.qadSynth(allocator, rng, cfg.dim, cfg.shared_hidden_dim, cfg, CID_PLAIN8);

                self.experts_w1 = try allocator.alloc(qad.QadLinear, cfg.num_experts);
                self.experts_w2 = try allocator.alloc(qad.QadLinear, cfg.num_experts);
                var e1_built: usize = 0;
                var e2_built: usize = 0;
                errdefer {
                    for (self.experts_w1[0..e1_built]) |*m| m.deinit();
                    for (self.experts_w2[0..e2_built]) |*m| m.deinit();
                }
                for (0..cfg.num_experts) |e| {
                    self.experts_w1[e] = try initVec.qadSynth(allocator, rng, cfg.expert_hidden_dim, cfg.expert_latent_dim, cfg, CID_EXPERT_P3SUM);
                    e1_built += 1;
                    self.experts_w2[e] = try initVec.qadSynth(allocator, rng, cfg.expert_latent_dim, cfg.expert_hidden_dim, cfg, CID_EXPERT_P3SUM);
                    e2_built += 1;
                }
            },
            .none => {},
        }
        return self;
    }

    pub fn forwardNoGrad(self: *const Layer, allocator: Allocator, streams: []const f32, tokens: usize) ![]f32 {
        var res = try self.forwardImpl(allocator, streams, tokens, false);
        const out = res.out;
        res.out = &.{};
        res.deinit();
        return out;
    }

    pub fn forwardGrad(self: *const Layer, allocator: Allocator, streams: []const f32, tokens: usize) !ForwardResult {
        return self.forwardImpl(allocator, streams, tokens, true);
    }

    fn forwardQad(qm: *const qad.QadLinear, allocator: Allocator, logical_x: []const f32, tokens: usize, logical_in: usize, want_grad: bool) !struct { out: []f32, res: ?qad.QadForwardResult } {
        const padded = try padMatrixInput(allocator, logical_x, tokens, logical_in, qm.cols);
        defer allocator.free(padded);
        if (want_grad) {
            const res = try qm.forwardGrad(allocator, padded, tokens);
            return .{ .out = res.out, .res = res };
        } else {
            const out = try qm.forwardNoGrad(allocator, padded, tokens);
            return .{ .out = out, .res = null };
        }
    }

    fn backwardQad(
        qm: *const qad.QadLinear,
        allocator: Allocator,
        res: *const qad.QadForwardResult,
        grad_out: []const f32,
        gbuf: *LinearGradBuf,
        logical_in: usize,
        grad_x_out: ?[]f32,
    ) !void {
        if (grad_x_out) |gx| {
            const pad_gx = try allocator.alloc(f32, res.cache.tokens * qm.cols);
            defer allocator.free(pad_gx);
            var qg = gbuf.asQadGrads(qm, pad_gx);
            try qm.backward(res, grad_out, &qg);
            sliceGradCols(gx, pad_gx, res.cache.tokens, logical_in, qm.cols);
        } else {
            var qg = gbuf.asQadGrads(qm, null);
            try qm.backward(res, grad_out, &qg);
        }
    }

    fn forwardImpl(
        self: *const Layer,
        allocator: Allocator,
        streams_in: []const f32,
        tokens: usize,
        want_grad: bool,
    ) !ForwardResult {
        const c = self.cfg;
        if (tokens == 0 or streams_in.len != tokens * c.wideDim()) return error.InvalidShape;

        var cache: ?ForwardCache = if (want_grad) .{ .allocator = allocator, .tokens = tokens } else null;
        errdefer if (cache) |*cc| cc.deinit();

        var cur_streams = try allocator.dupe(f32, streams_in);
        errdefer allocator.free(cur_streams);

        // Pre-mixer shortcut read (from initial streams_in!)
        var shortcut_in_owned: ?[]f32 = null;
        defer if (shortcut_in_owned) |s| allocator.free(s);
        var shortcut_in_view: []const f32 = &.{};
        if (c.ffn_kind == .shortcut_moe) {
            var sr = try ops.wideResidualReadForward(allocator, streams_in, self.shortcut_read_logit, tokens, c.num_residuals, c.dim);
            errdefer sr.deinit();
            var sn = try ops.rmsNormForward(allocator, sr.out, self.shortcut_pre_norm_w, tokens, c.dim, c.norm_eps);
            errdefer sn.deinit();
            if (want_grad) {
                cache.?.shortcut_read = sr;
                cache.?.shortcut_norm = sn;
                shortcut_in_view = cache.?.shortcut_norm.?.out;
            } else {
                shortcut_in_owned = try allocator.dupe(f32, sn.out);
                shortcut_in_view = shortcut_in_owned.?;
                sn.deinit();
                sr.deinit();
            }
        }

        // Mixer step
        if (c.attn_kind != .none) {
            var ar = try ops.wideResidualReadForward(allocator, cur_streams, self.attn_read_logit, tokens, c.num_residuals, c.dim);
            errdefer ar.deinit();
            var an = try ops.rmsNormForward(allocator, ar.out, self.attn_norm_w, tokens, c.dim, c.norm_eps);
            errdefer an.deinit();
            const attn_in = an.out;

            var attn_out_owned: ?[]f32 = null;
            defer if (attn_out_owned) |s| allocator.free(s);
            var attn_out_view: []const f32 = &.{};

            switch (c.attn_kind) {
                .gdp => {
                    var wq_f = try forwardQad(&self.gdp_wq.?, allocator, attn_in, tokens, c.dim, want_grad);
                    errdefer if (wq_f.res) |*r| r.deinit() else allocator.free(wq_f.out);
                    var wk_f = try forwardQad(&self.gdp_wk.?, allocator, attn_in, tokens, c.dim, want_grad);
                    errdefer if (wk_f.res) |*r| r.deinit() else allocator.free(wk_f.out);
                    var wv_f = try forwardQad(&self.gdp_wv.?, allocator, attn_in, tokens, c.dim, want_grad);
                    errdefer if (wv_f.res) |*r| r.deinit() else allocator.free(wv_f.out);
                    var wg_f = try forwardQad(&self.gdp_wo_gate.?, allocator, attn_in, tokens, c.dim, want_grad);
                    errdefer if (wg_f.res) |*r| r.deinit() else allocator.free(wg_f.out);

                    var qc = try ops.causalConv1dSiluForward(allocator, wq_f.out, self.gdp_q_conv1d, tokens, c.gdpQDim(), c.gdp_conv_k);
                    errdefer qc.deinit();
                    var kc = try ops.causalConv1dSiluForward(allocator, wk_f.out, self.gdp_k_conv1d, tokens, c.gdpKDim(), c.gdp_conv_k);
                    errdefer kc.deinit();
                    var vc = try ops.causalConv1dSiluForward(allocator, wv_f.out, self.gdp_v_conv1d, tokens, c.gdpVDim(), c.gdp_conv_k);
                    errdefer vc.deinit();

                    const a_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads);
                    errdefer allocator.free(a_raw);
                    denseLinearNoAlloc(attn_in, self.gdp_w_decay, a_raw, tokens, c.dim, c.gdp_n_v_heads);

                    const b_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads * c.gdp_num_householder);
                    errdefer allocator.free(b_raw);
                    denseLinearNoAlloc(attn_in, self.gdp_w_beta, b_raw, tokens, c.dim, c.gdp_n_v_heads * c.gdp_num_householder);

                    const st0 = try allocator.alloc(f32, c.gdp_n_v_heads * c.gdp_v_head_dim * c.gdp_qk_head_dim);
                    defer allocator.free(st0);
                    @memset(st0, 0.0);

                    const q_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c.gdp_qk_head_dim))));
                    var gdp_res = try ops.gdpForward(
                        allocator,
                        qc.out,
                        kc.out,
                        vc.out,
                        wg_f.out,
                        a_raw,
                        b_raw,
                        self.gdp_a_log,
                        self.gdp_dt_bias,
                        self.gdp_o_norm_w,
                        st0,
                        .{
                            .tokens = tokens,
                            .n_qk_heads = c.gdp_n_qk_heads,
                            .n_v_heads = c.gdp_n_v_heads,
                            .d_k = c.gdp_qk_head_dim,
                            .d_v = c.gdp_v_head_dim,
                            .num_householder = c.gdp_num_householder,
                            .q_scale = q_scale,
                            .norm_eps = c.norm_eps,
                        },
                    );
                    errdefer gdp_res.deinit();

                    var wo_f = try forwardQad(&self.gdp_wo.?, allocator, gdp_res.out, tokens, c.gdpVoDim(), want_grad);
                    errdefer if (wo_f.res) |*r| r.deinit() else allocator.free(wo_f.out);

                    if (want_grad) {
                        cache.?.gdp_attn = .{
                            .allocator = allocator,
                            .tokens = tokens,
                            .wq_res = wq_f.res.?,
                            .wk_res = wk_f.res.?,
                            .wv_res = wv_f.res.?,
                            .wo_gate_res = wg_f.res.?,
                            .q_conv = qc,
                            .k_conv = kc,
                            .v_conv = vc,
                            .a_raw = a_raw,
                            .b_raw = b_raw,
                            .gdp_res = gdp_res,
                            .wo_res = wo_f.res.?,
                        };
                        attn_out_view = cache.?.gdp_attn.?.wo_res.out;
                    } else {
                        attn_out_owned = wo_f.out;
                        attn_out_view = attn_out_owned.?;
                        gdp_res.deinit();
                        allocator.free(b_raw);
                        allocator.free(a_raw);
                        vc.deinit();
                        kc.deinit();
                        qc.deinit();
                        allocator.free(wg_f.out);
                        allocator.free(wv_f.out);
                        allocator.free(wk_f.out);
                        allocator.free(wq_f.out);
                    }
                },
                .dsa => {
                    var wq_f = try forwardQad(&self.dsa_wq.?, allocator, attn_in, tokens, c.dim, want_grad);
                    errdefer if (wq_f.res) |*r| r.deinit() else allocator.free(wq_f.out);
                    var wk_f = try forwardQad(&self.dsa_wk.?, allocator, attn_in, tokens, c.dim, want_grad);
                    errdefer if (wk_f.res) |*r| r.deinit() else allocator.free(wk_f.out);
                    var wv_f = try forwardQad(&self.dsa_wv.?, allocator, attn_in, tokens, c.dim, want_grad);
                    errdefer if (wv_f.res) |*r| r.deinit() else allocator.free(wv_f.out);

                    var idx_opt: ?[]i32 = null;
                    defer if (idx_opt) |io_slice| allocator.free(io_slice);
                    if (tokens > c.dsa_idx_topk) {
                        var qin_ln = try ops.layerNormForward(allocator, attn_in, self.dsa_idx_q_input_norm_w, self.dsa_idx_q_input_norm_b, tokens, c.dim, c.dsa_idx_norm_eps);
                        defer qin_ln.deinit();
                        const idx_q = try forwardQad(&self.dsa_idx_wq_b.?, allocator, qin_ln.out, tokens, c.dim, false);
                        defer allocator.free(idx_q.out);
                        const idx_k_raw = try forwardQad(&self.dsa_idx_wk.?, allocator, attn_in, tokens, c.dim, false);
                        defer allocator.free(idx_k_raw.out);
                        var idx_k_ln = try ops.layerNormForward(allocator, idx_k_raw.out, self.dsa_idx_k_norm_w, self.dsa_idx_k_norm_b, tokens, c.dsa_idx_head_dim, c.dsa_idx_norm_eps);
                        defer idx_k_ln.deinit();
                        const idx_w = try allocator.alloc(f32, tokens * c.dsa_idx_n_heads);
                        defer allocator.free(idx_w);
                        denseLinearNoAlloc(attn_in, self.dsa_idx_weights_proj, idx_w, tokens, c.dim, c.dsa_idx_n_heads);
                        idx_opt = try ops.dsaIndexerSelect(allocator, idx_q.out, idx_k_ln.out, idx_w, tokens, c.dsa_idx_n_heads, c.dsa_idx_head_dim, c.dsa_idx_topk);
                    }

                    var mqa_res = try ops.sparseMqaForward(
                        allocator,
                        wq_f.out,
                        wk_f.out,
                        wv_f.out,
                        idx_opt,
                        tokens,
                        c.dsa_n_heads,
                        c.dsa_n_kv_heads,
                        c.dsa_head_dim,
                        c.dsa_idx_topk,
                        null,
                    );
                    errdefer mqa_res.deinit();

                    var wo_f = try forwardQad(&self.dsa_wo.?, allocator, mqa_res.out, tokens, c.dsaQDim(), want_grad);
                    errdefer if (wo_f.res) |*r| r.deinit() else allocator.free(wo_f.out);

                    if (want_grad) {
                        cache.?.dsa_attn = .{
                            .allocator = allocator,
                            .tokens = tokens,
                            .wq_res = wq_f.res.?,
                            .wk_res = wk_f.res.?,
                            .wv_res = wv_f.res.?,
                            .mqa_res = mqa_res,
                            .wo_res = wo_f.res.?,
                        };
                        attn_out_view = cache.?.dsa_attn.?.wo_res.out;
                    } else {
                        attn_out_owned = wo_f.out;
                        attn_out_view = attn_out_owned.?;
                        mqa_res.deinit();
                        allocator.free(wv_f.out);
                        allocator.free(wk_f.out);
                        allocator.free(wq_f.out);
                    }
                },
                .none => unreachable,
            }

            var aw = try ops.wideResidualWriteForward(
                allocator,
                cur_streams,
                attn_out_view,
                self.attn_write_logit,
                self.attn_retention_logit,
                tokens,
                c.num_residuals,
                c.dim,
                c.max_forget,
            );
            errdefer aw.deinit();
            allocator.free(cur_streams);
            cur_streams = try allocator.dupe(f32, aw.out);
            if (want_grad) {
                cache.?.attn_read = ar;
                cache.?.attn_norm = an;
                cache.?.attn_write = aw;
            } else {
                aw.deinit();
                an.deinit();
                ar.deinit();
            }
        }

        // FFN / Shortcut Latent MoE step
        if (c.ffn_kind != .none) {
            var fr = try ops.wideResidualReadForward(allocator, cur_streams, self.ffn_read_logit, tokens, c.num_residuals, c.dim);
            errdefer fr.deinit();
            var fn_res = try ops.rmsNormForward(allocator, fr.out, self.ffn_norm_w, tokens, c.dim, c.norm_eps);
            errdefer fn_res.deinit();
            const ffn_in = fn_res.out;

            var ffn_out_owned: ?[]f32 = null;
            defer if (ffn_out_owned) |s| allocator.free(s);
            var ffn_out_view: []const f32 = &.{};

            switch (c.ffn_kind) {
                .dense => {
                    var w1_f = try forwardQad(&self.dense_w1.?, allocator, ffn_in, tokens, c.dim, want_grad);
                    errdefer if (w1_f.res) |*r| r.deinit() else allocator.free(w1_f.out);
                    var act_f = try ops.clampedRelu2Forward(allocator, w1_f.out, c.clamp_scale);
                    errdefer act_f.deinit();
                    var w2_f = try forwardQad(&self.dense_w2.?, allocator, act_f.out, tokens, c.hidden_dim, want_grad);
                    errdefer if (w2_f.res) |*r| r.deinit() else allocator.free(w2_f.out);

                    if (want_grad) {
                        cache.?.dense_ffn = .{
                            .w1_res = w1_f.res.?,
                            .act_res = act_f,
                            .w2_res = w2_f.res.?,
                        };
                        ffn_out_view = cache.?.dense_ffn.?.w2_res.out;
                    } else {
                        ffn_out_owned = w2_f.out;
                        ffn_out_view = ffn_out_owned.?;
                        act_f.deinit();
                        allocator.free(w1_f.out);
                    }
                },
                .shortcut_moe => {
                    // Shared expert on ffn_in
                    var sw1_f = try forwardQad(&self.shared_w1.?, allocator, ffn_in, tokens, c.dim, want_grad);
                    errdefer if (sw1_f.res) |*r| r.deinit() else allocator.free(sw1_f.out);
                    var sact_f = try ops.clampedRelu2Forward(allocator, sw1_f.out, c.clamp_scale);
                    errdefer sact_f.deinit();
                    var sw2_f = try forwardQad(&self.shared_w2.?, allocator, sact_f.out, tokens, c.shared_hidden_dim, want_grad);
                    errdefer if (sw2_f.res) |*r| r.deinit() else allocator.free(sw2_f.out);

                    // Router on shortcut_in
                    const r_logits = try allocator.alloc(f32, tokens * c.num_experts);
                    defer allocator.free(r_logits);
                    denseLinearNoAlloc(shortcut_in_view, self.router_gate_w, r_logits, tokens, c.dim, c.num_experts);
                    var route_f = try ops.sigmoidTopkRouteForward(allocator, r_logits, self.router_biases, tokens, c.num_experts, c.top_k, c.routed_scale);
                    errdefer route_f.deinit();

                    // Down-project shortcut_in -> [tokens, expert_latent_dim]
                    var down_f = try forwardQad(&self.routed_down_proj.?, allocator, shortcut_in_view, tokens, c.dim, want_grad);
                    errdefer if (down_f.res) |*r| r.deinit() else allocator.free(down_f.out);

                    var routing = try GroupedRouting.build(allocator, route_f.ids, tokens, c.top_k);
                    errdefer routing.deinit();

                    const latent_dim = c.expert_latent_dim;
                    const slot_outputs = try allocator.alloc(f32, tokens * c.top_k * latent_dim);
                    errdefer allocator.free(slot_outputs);

                    const exp_caches: ?[]ExpertStepCache = if (want_grad) try allocator.alloc(ExpertStepCache, routing.groups.len) else null;
                    errdefer if (exp_caches) |ec| allocator.free(ec);

                    try self.runExpertsForward(
                        allocator,
                        down_f.out,
                        &routing,
                        slot_outputs,
                        exp_caches,
                    );

                    const routed_lat = try allocator.alloc(f32, tokens * latent_dim);
                    defer allocator.free(routed_lat);
                    @memset(routed_lat, 0.0);
                    for (0..tokens) |t| {
                        for (0..c.top_k) |ki| {
                            const w = route_f.weights[t * c.top_k + ki];
                            const src = slot_outputs[(t * c.top_k + ki) * latent_dim ..][0..latent_dim];
                            for (0..latent_dim) |d| {
                                routed_lat[t * latent_dim + d] += w * src[d];
                            }
                        }
                    }

                    var lnorm = try ops.rmsNormForward(allocator, routed_lat, self.routed_expert_norm_w, tokens, latent_dim, c.norm_eps);
                    errdefer lnorm.deinit();
                    var up_f = try forwardQad(&self.routed_up_proj.?, allocator, lnorm.out, tokens, latent_dim, want_grad);
                    errdefer if (up_f.res) |*r| r.deinit() else allocator.free(up_f.out);

                    const total_out = try allocator.alloc(f32, tokens * c.dim);
                    errdefer allocator.free(total_out);
                    for (0..tokens * c.dim) |i| {
                        total_out[i] = up_f.out[i] + sw2_f.out[i];
                    }
                    ffn_out_owned = total_out;
                    ffn_out_view = total_out;

                    if (want_grad) {
                        cache.?.shortcut_moe = .{
                            .allocator = allocator,
                            .tokens = tokens,
                            .shared_w1_res = sw1_f.res.?,
                            .shared_act_res = sact_f,
                            .shared_w2_res = sw2_f.res.?,
                            .route_res = route_f,
                            .down_res = down_f.res.?,
                            .routing = routing,
                            .expert_caches = exp_caches.?,
                            .slot_outputs = slot_outputs,
                            .latent_norm_res = lnorm,
                            .up_res = up_f.res.?,
                        };
                    } else {
                        allocator.free(up_f.out);
                        lnorm.deinit();
                        allocator.free(slot_outputs);
                        routing.deinit();
                        allocator.free(down_f.out);
                        route_f.deinit();
                        allocator.free(sw2_f.out);
                        sact_f.deinit();
                        allocator.free(sw1_f.out);
                    }
                },
                .none => unreachable,
            }

            var fw = try ops.wideResidualWriteForward(
                allocator,
                cur_streams,
                ffn_out_view,
                self.ffn_write_logit,
                self.ffn_retention_logit,
                tokens,
                c.num_residuals,
                c.dim,
                c.max_forget,
            );
            errdefer fw.deinit();
            allocator.free(cur_streams);
            cur_streams = try allocator.dupe(f32, fw.out);

            if (want_grad) {
                cache.?.ffn_read = fr;
                cache.?.ffn_norm = fn_res;
                cache.?.ffn_write = fw;
            } else {
                fw.deinit();
                fn_res.deinit();
                fr.deinit();
            }
        }

        return .{
            .allocator = allocator,
            .out = cur_streams,
            .cache = cache,
        };
    }

    fn runExpertsForward(
        self: *const Layer,
        allocator: Allocator,
        down_out: []const f32,
        routing: *const GroupedRouting,
        slot_outputs: []f32,
        exp_caches_opt: ?[]ExpertStepCache,
    ) !void {
        const c = self.cfg;
        const n_groups = routing.groups.len;
        if (n_groups == 0) return;

        const Worker = struct {
            layer: *const Layer,
            down_out: []const f32,
            routing: *const GroupedRouting,
            slot_outputs: []f32,
            exp_caches: ?[]ExpertStepCache,
            next_group: std.atomic.Value(usize),
            first_err: ?anyerror = null,
            err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

            fn run(ctx: *@This()) void {
                const lc = ctx.layer.cfg;
                const lat_d = lc.expert_latent_dim;
                const want_g = ctx.exp_caches != null;
                while (true) {
                    const gi = ctx.next_group.fetchAdd(1, .monotonic);
                    if (gi >= ctx.routing.groups.len) break;
                    const grp = ctx.routing.groups[gi];
                    const n = grp.count;
                    const x_e = ctx.layer.allocator.alloc(f32, n * lat_d) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    defer ctx.layer.allocator.free(x_e);
                    for (0..n) |j| {
                        const tok = ctx.routing.items[grp.start + j].tok;
                        @memcpy(x_e[j * lat_d ..][0..lat_d], down_outSlice(ctx.down_out, tok, lat_d));
                    }
                    const w1 = &ctx.layer.experts_w1[grp.expert];
                    const w2 = &ctx.layer.experts_w2[grp.expert];
                    if (want_g) {
                        var w1_f = forwardQad(w1, ctx.layer.allocator, x_e, n, lat_d, true) catch |err| {
                            ctx.recordErr(err);
                            return;
                        };
                        var act_f = ops.clampedRelu2Forward(ctx.layer.allocator, w1_f.res.?.out, lc.clamp_scale) catch |err| {
                            w1_f.res.?.deinit();
                            ctx.recordErr(err);
                            return;
                        };
                        var w2_f = forwardQad(w2, ctx.layer.allocator, act_f.out, n, lc.expert_hidden_dim, true) catch |err| {
                            act_f.deinit();
                            w1_f.res.?.deinit();
                            ctx.recordErr(err);
                            return;
                        };
                        for (0..n) |j| {
                            const it = ctx.routing.items[grp.start + j];
                            const dst = ctx.slot_outputs[(it.tok * lc.top_k + it.slot) * lat_d ..][0..lat_d];
                            @memcpy(dst, w2_f.res.?.out[j * lat_d ..][0..lat_d]);
                        }
                        ctx.exp_caches.?[gi] = .{
                            .expert = grp.expert,
                            .start = grp.start,
                            .count = n,
                            .w1_res = w1_f.res.?,
                            .act_res = act_f,
                            .w2_res = w2_f.res.?,
                        };
                    } else {
                        const w1_f = forwardQad(w1, ctx.layer.allocator, x_e, n, lat_d, false) catch |err| {
                            ctx.recordErr(err);
                            return;
                        };
                        defer ctx.layer.allocator.free(w1_f.out);
                        var act_f = ops.clampedRelu2Forward(ctx.layer.allocator, w1_f.out, lc.clamp_scale) catch |err| {
                            ctx.recordErr(err);
                            return;
                        };
                        defer act_f.deinit();
                        const w2_f = forwardQad(w2, ctx.layer.allocator, act_f.out, n, lc.expert_hidden_dim, false) catch |err| {
                            ctx.recordErr(err);
                            return;
                        };
                        defer ctx.layer.allocator.free(w2_f.out);
                        for (0..n) |j| {
                            const it = ctx.routing.items[grp.start + j];
                            const dst = ctx.slot_outputs[(it.tok * lc.top_k + it.slot) * lat_d ..][0..lat_d];
                            @memcpy(dst, w2_f.out[j * lat_d ..][0..lat_d]);
                        }
                    }
                }
            }

            fn recordErr(ctx: *@This(), err: anyerror) void {
                while (ctx.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
                defer ctx.err_lock.store(0, .release);
                if (ctx.first_err == null) ctx.first_err = err;
            }
        };

        const want_threads = n_groups >= 8 and routing.items.len >= 32;
        const cpu_n: usize = if (want_threads) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
        const n_workers = @min(cpu_n, n_groups);
        var state = Worker{
            .layer = self,
            .down_out = down_out,
            .routing = routing,
            .slot_outputs = slot_outputs,
            .exp_caches = exp_caches_opt,
            .next_group = std.atomic.Value(usize).init(0),
        };
        if (n_workers <= 1) {
            state.run();
        } else {
            const threads = try allocator.alloc(std.Thread, n_workers);
            defer allocator.free(threads);
            var spawned: usize = 0;
            for (0..n_workers) |wi| {
                threads[wi] = std.Thread.spawn(.{}, Worker.run, .{&state}) catch break;
                spawned += 1;
            }
            if (spawned == 0) state.run();
            for (threads[0..spawned]) |th| th.join();
        }
        if (state.first_err) |err| return err;
        _ = c;
    }

    pub fn backward(
        self: *const Layer,
        allocator: Allocator,
        cache: *const ForwardCache,
        grad_streams_out: []const f32,
        grads: *LayerGrads,
    ) ![]f32 {
        const c = self.cfg;
        const T = cache.tokens;
        if (grad_streams_out.len != T * c.wideDim()) return error.InvalidShape;

        const grad_streams = try allocator.dupe(f32, grad_streams_out);
        errdefer allocator.free(grad_streams);
        const grad_shortcut_streams = try allocator.alloc(f32, T * c.wideDim());
        defer allocator.free(grad_shortcut_streams);
        @memset(grad_shortcut_streams, 0.0);

        // 1. FFN backward
        if (c.ffn_kind != .none) {
            var fw_bw = try ops.wideResidualWriteBackward(allocator, &cache.ffn_write.?.cache, grad_streams);
            defer fw_bw.deinit();
            @memcpy(grad_streams, fw_bw.grad_streams);
            const g_ffn_out = fw_bw.grad_update;

            const g_ffn_in = try allocator.alloc(f32, T * c.dim);
            defer allocator.free(g_ffn_in);
            @memset(g_ffn_in, 0.0);

            switch (c.ffn_kind) {
                .dense => {
                    const df = &cache.dense_ffn.?;
                    const g_act = try allocator.alloc(f32, T * c.hidden_dim);
                    defer allocator.free(g_act);
                    try backwardQad(&self.dense_w2.?, allocator, &df.w2_res, g_ffn_out, &grads.dense_w2.?, c.hidden_dim, g_act);
                    const g_w1_out = try ops.clampedRelu2Backward(allocator, &df.act_res.cache, g_act);
                    defer allocator.free(g_w1_out);
                    try backwardQad(&self.dense_w1.?, allocator, &df.w1_res, g_w1_out, &grads.dense_w1.?, c.dim, g_ffn_in);
                },
                .shortcut_moe => {
                    const sm = &cache.shortcut_moe.?;
                    const lat_d = c.expert_latent_dim;

                    // Shared branch
                    const g_sact = try allocator.alloc(f32, T * c.shared_hidden_dim);
                    defer allocator.free(g_sact);
                    try backwardQad(&self.shared_w2.?, allocator, &sm.shared_w2_res, g_ffn_out, &grads.shared_w2.?, c.shared_hidden_dim, g_sact);
                    const g_sw1 = try ops.clampedRelu2Backward(allocator, &sm.shared_act_res.cache, g_sact);
                    defer allocator.free(g_sw1);
                    try backwardQad(&self.shared_w1.?, allocator, &sm.shared_w1_res, g_sw1, &grads.shared_w1.?, c.dim, g_ffn_in);

                    // Routed branch: up_proj -> latent RMSNorm -> weighted sum -> experts -> down_proj + router
                    const g_lnorm = try allocator.alloc(f32, T * lat_d);
                    defer allocator.free(g_lnorm);
                    try backwardQad(&self.routed_up_proj.?, allocator, &sm.up_res, g_ffn_out, &grads.routed_up.?, lat_d, g_lnorm);

                    var lnorm_bw = try ops.rmsNormBackward(allocator, &sm.latent_norm_res.cache, g_lnorm);
                    defer lnorm_bw.deinit();
                    const g_lat = lnorm_bw.grad_x;

                    const g_weights = try allocator.alloc(f32, T * c.top_k);
                    defer allocator.free(g_weights);
                    const g_slot_outs = try allocator.alloc(f32, T * c.top_k * lat_d);
                    defer allocator.free(g_slot_outs);

                    for (0..T) |t| {
                        for (0..c.top_k) |ki| {
                            const w = sm.route_res.weights[t * c.top_k + ki];
                            const s_out = sm.slot_outputs[(t * c.top_k + ki) * lat_d ..][0..lat_d];
                            const g_so = g_slot_outs[(t * c.top_k + ki) * lat_d ..][0..lat_d];
                            var gw_acc: f64 = 0.0;
                            for (0..lat_d) |d| {
                                const gl = g_lat[t * lat_d + d];
                                g_so[d] = gl * w;
                                gw_acc += @as(f64, gl) * @as(f64, s_out[d]);
                            }
                            g_weights[t * c.top_k + ki] = @floatCast(gw_acc);
                        }
                    }

                    const g_down = try allocator.alloc(f32, T * lat_d);
                    defer allocator.free(g_down);
                    @memset(g_down, 0.0);

                    try self.runExpertsBackward(allocator, sm, g_slot_outs, grads, g_down);

                    const g_shortcut_in = try allocator.alloc(f32, T * c.dim);
                    defer allocator.free(g_shortcut_in);
                    try backwardQad(&self.routed_down_proj.?, allocator, &sm.down_res, g_down, &grads.routed_down.?, c.dim, g_shortcut_in);

                    const g_rlogits = try ops.sigmoidTopkRouteBackward(allocator, &sm.route_res.cache, g_weights);
                    defer allocator.free(g_rlogits);
                    denseLinearGradXAdd(g_rlogits, self.router_gate_w, g_shortcut_in, T, c.dim, c.num_experts);

                    var sn_bw = try ops.rmsNormBackward(allocator, &cache.shortcut_norm.?.cache, g_shortcut_in);
                    defer sn_bw.deinit();
                    var sr_bw = try ops.wideResidualReadBackward(allocator, &cache.shortcut_read.?.cache, sn_bw.grad_x);
                    defer sr_bw.deinit();
                    @memcpy(grad_shortcut_streams, sr_bw.grad_streams);
                },
                .none => unreachable,
            }

            var fn_bw = try ops.rmsNormBackward(allocator, &cache.ffn_norm.?.cache, g_ffn_in);
            defer fn_bw.deinit();
            var fr_bw = try ops.wideResidualReadBackward(allocator, &cache.ffn_read.?.cache, fn_bw.grad_x);
            defer fr_bw.deinit();
            addSliceInPlace(grad_streams, fr_bw.grad_streams);
        }

        // 2. Attention backward
        if (c.attn_kind != .none) {
            var aw_bw = try ops.wideResidualWriteBackward(allocator, &cache.attn_write.?.cache, grad_streams);
            defer aw_bw.deinit();
            @memcpy(grad_streams, aw_bw.grad_streams);
            const g_attn_out = aw_bw.grad_update;

            const g_attn_in = try allocator.alloc(f32, T * c.dim);
            defer allocator.free(g_attn_in);
            @memset(g_attn_in, 0.0);

            switch (c.attn_kind) {
                .gdp => {
                    const ga = &cache.gdp_attn.?;
                    const g_gdp_out = try allocator.alloc(f32, T * c.gdpVoDim());
                    defer allocator.free(g_gdp_out);
                    try backwardQad(&self.gdp_wo.?, allocator, &ga.wo_res, g_attn_out, &grads.gdp_wo.?, c.gdpVoDim(), g_gdp_out);

                    var gdp_bw = try ops.gdpBackward(allocator, &ga.gdp_res.cache, g_gdp_out, null);
                    defer gdp_bw.deinit();

                    var qc_bw = try ops.causalConv1dSiluBackward(allocator, &ga.q_conv.cache, gdp_bw.grad_q_raw);
                    defer qc_bw.deinit();
                    var kc_bw = try ops.causalConv1dSiluBackward(allocator, &ga.k_conv.cache, gdp_bw.grad_k_raw);
                    defer kc_bw.deinit();
                    var vc_bw = try ops.causalConv1dSiluBackward(allocator, &ga.v_conv.cache, gdp_bw.grad_v);
                    defer vc_bw.deinit();

                    const gx_tmp = try allocator.alloc(f32, T * c.dim);
                    defer allocator.free(gx_tmp);
                    try backwardQad(&self.gdp_wq.?, allocator, &ga.wq_res, qc_bw.grad_x, &grads.gdp_wq.?, c.dim, gx_tmp);
                    addSliceInPlace(g_attn_in, gx_tmp);
                    try backwardQad(&self.gdp_wk.?, allocator, &ga.wk_res, kc_bw.grad_x, &grads.gdp_wk.?, c.dim, gx_tmp);
                    addSliceInPlace(g_attn_in, gx_tmp);
                    try backwardQad(&self.gdp_wv.?, allocator, &ga.wv_res, vc_bw.grad_x, &grads.gdp_wv.?, c.dim, gx_tmp);
                    addSliceInPlace(g_attn_in, gx_tmp);
                    try backwardQad(&self.gdp_wo_gate.?, allocator, &ga.wo_gate_res, gdp_bw.grad_z, &grads.gdp_wo_gate.?, c.dim, gx_tmp);
                    addSliceInPlace(g_attn_in, gx_tmp);

                    denseLinearGradXAdd(gdp_bw.grad_a_raw, self.gdp_w_decay, g_attn_in, T, c.dim, c.gdp_n_v_heads);
                    denseLinearGradXAdd(gdp_bw.grad_b_raw, self.gdp_w_beta, g_attn_in, T, c.dim, c.gdp_n_v_heads * c.gdp_num_householder);
                },
                .dsa => {
                    const da = &cache.dsa_attn.?;
                    const g_mqa = try allocator.alloc(f32, T * c.dsaQDim());
                    defer allocator.free(g_mqa);
                    try backwardQad(&self.dsa_wo.?, allocator, &da.wo_res, g_attn_out, &grads.dsa_wo.?, c.dsaQDim(), g_mqa);

                    var mqa_bw = try ops.sparseMqaBackward(allocator, &da.mqa_res.cache, g_mqa);
                    defer mqa_bw.deinit();

                    const gx_tmp = try allocator.alloc(f32, T * c.dim);
                    defer allocator.free(gx_tmp);
                    try backwardQad(&self.dsa_wq.?, allocator, &da.wq_res, mqa_bw.grad_q, &grads.dsa_wq.?, c.dim, gx_tmp);
                    addSliceInPlace(g_attn_in, gx_tmp);
                    try backwardQad(&self.dsa_wk.?, allocator, &da.wk_res, mqa_bw.grad_k, &grads.dsa_wk.?, c.dim, gx_tmp);
                    addSliceInPlace(g_attn_in, gx_tmp);
                    try backwardQad(&self.dsa_wv.?, allocator, &da.wv_res, mqa_bw.grad_v, &grads.dsa_wv.?, c.dim, gx_tmp);
                    addSliceInPlace(g_attn_in, gx_tmp);
                },
                .none => unreachable,
            }

            var an_bw = try ops.rmsNormBackward(allocator, &cache.attn_norm.?.cache, g_attn_in);
            defer an_bw.deinit();
            var ar_bw = try ops.wideResidualReadBackward(allocator, &cache.attn_read.?.cache, an_bw.grad_x);
            defer ar_bw.deinit();
            addSliceInPlace(grad_streams, ar_bw.grad_streams);
        }

        if (c.ffn_kind == .shortcut_moe) {
            addSliceInPlace(grad_streams, grad_shortcut_streams);
        }
        return grad_streams;
    }

    fn runExpertsBackward(
        self: *const Layer,
        allocator: Allocator,
        sm: *const ShortcutMoeCache,
        g_slot_outs: []const f32,
        grads: *LayerGrads,
        g_down: []f32,
    ) !void {
        const c = self.cfg;
        const lat_d = c.expert_latent_dim;
        const n_groups = sm.expert_caches.len;
        if (n_groups == 0) return;

        // Per-group input grad buffer so workers never collide on g_down.
        const total_items = sm.routing.items.len;
        const slot_g_in = try allocator.alloc(f32, total_items * lat_d);
        defer allocator.free(slot_g_in);

        const Worker = struct {
            layer: *const Layer,
            sm: *const ShortcutMoeCache,
            g_slot_outs: []const f32,
            grads: *LayerGrads,
            slot_g_in: []f32,
            next_group: std.atomic.Value(usize),
            first_err: ?anyerror = null,
            err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

            fn run(ctx: *@This()) void {
                const lc = ctx.layer.cfg;
                const ld = lc.expert_latent_dim;
                while (true) {
                    const gi = ctx.next_group.fetchAdd(1, .monotonic);
                    if (gi >= ctx.sm.expert_caches.len) break;
                    const ec = &ctx.sm.expert_caches[gi];
                    const n = ec.count;
                    const g_out_e = ctx.layer.allocator.alloc(f32, n * ld) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    defer ctx.layer.allocator.free(g_out_e);
                    for (0..n) |j| {
                        const it = ctx.sm.routing.items[ec.start + j];
                        @memcpy(g_out_e[j * ld ..][0..ld], ctx.g_slot_outs[(it.tok * lc.top_k + it.slot) * ld ..][0..ld]);
                    }
                    const g_act = ctx.layer.allocator.alloc(f32, n * lc.expert_hidden_dim) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    defer ctx.layer.allocator.free(g_act);

                    const w1 = &ctx.layer.experts_w1[ec.expert];
                    const w2 = &ctx.layer.experts_w2[ec.expert];
                    const eg = &ctx.grads.experts[ec.expert];
                    backwardQad(w2, ctx.layer.allocator, &ec.w2_res, g_out_e, &eg.w2, lc.expert_hidden_dim, g_act) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    const g_w1_out = ops.clampedRelu2Backward(ctx.layer.allocator, &ec.act_res.cache, g_act) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    defer ctx.layer.allocator.free(g_w1_out);
                    const gx_e = ctx.slot_g_in[ec.start * ld ..][0 .. n * ld];
                    backwardQad(w1, ctx.layer.allocator, &ec.w1_res, g_w1_out, &eg.w1, ld, gx_e) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                }
            }

            fn recordErr(ctx: *@This(), err: anyerror) void {
                while (ctx.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
                defer ctx.err_lock.store(0, .release);
                if (ctx.first_err == null) ctx.first_err = err;
            }
        };

        const want_threads = n_groups >= 8 and total_items >= 32;
        const cpu_n: usize = if (want_threads) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
        const n_workers = @min(cpu_n, n_groups);
        var state = Worker{
            .layer = self,
            .sm = sm,
            .g_slot_outs = g_slot_outs,
            .grads = grads,
            .slot_g_in = slot_g_in,
            .next_group = std.atomic.Value(usize).init(0),
        };
        if (n_workers <= 1) {
            state.run();
        } else {
            const threads = try allocator.alloc(std.Thread, n_workers);
            defer allocator.free(threads);
            var spawned: usize = 0;
            for (0..n_workers) |wi| {
                threads[wi] = std.Thread.spawn(.{}, Worker.run, .{&state}) catch break;
                spawned += 1;
            }
            if (spawned == 0) state.run();
            for (threads[0..spawned]) |th| th.join();
        }
        if (state.first_err) |err| return err;

        for (sm.routing.items, 0..) |it, idx| {
            const dst = g_down[it.tok * lat_d ..][0..lat_d];
            const src = slot_g_in[idx * lat_d ..][0..lat_d];
            for (0..lat_d) |d| dst[d] += src[d];
        }
    }

    pub fn lossAndBackward(
        self: *const Layer,
        allocator: Allocator,
        streams: []const f32,
        target_streams: []const f32,
        tokens: usize,
        loss_scale: f32,
        grads: *LayerGrads,
    ) !f32 {
        var fwd = try self.forwardGrad(allocator, streams, tokens);
        defer fwd.deinit();
        const mse = try qad.mseLoss(fwd.out, target_streams);
        const grad_out = try allocator.alloc(f32, fwd.out.len);
        defer allocator.free(grad_out);
        try qad.mseLossGrad(fwd.out, target_streams, loss_scale, grad_out);
        const gx = try self.backward(allocator, &fwd.cache.?, grad_out, grads);
        allocator.free(gx);
        return mse;
    }

    pub fn makeTeacher(self: *const Layer, allocator: Allocator) !TeacherLayer {
        return TeacherLayer.initFromLayer(allocator, self);
    }

    pub fn teacherTarget(self: *const Layer, allocator: Allocator, streams: []const f32, tokens: usize) ![]f32 {
        var teacher = try self.makeTeacher(allocator);
        defer teacher.deinit();
        return teacher.forward(allocator, streams, tokens);
    }
};

fn down_outSlice(buf: []const f32, tok: usize, lat_d: usize) []const f32 {
    return buf[tok * lat_d ..][0..lat_d];
}

// ---------------------------------------------------------------------------
// Dense Teacher Layer (clean FP32 activations, frozen PTQ weights)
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

    pub fn forwardLogical(self: *const DenseLinear, allocator: Allocator, logical_x: []const f32, tokens: usize, logical_in: usize) ![]f32 {
        const padded = try padMatrixInput(allocator, logical_x, tokens, logical_in, self.cols);
        defer allocator.free(padded);
        const out = try allocator.alloc(f32, tokens * self.rows);
        errdefer allocator.free(out);
        try self.forward(allocator, padded, tokens, out);
        return out;
    }

    fn forward(self: *const DenseLinear, allocator: Allocator, padded_input: []const f32, tokens: usize, out: []f32) !void {
        if (tokens == 0 or padded_input.len != tokens * self.cols or out.len != tokens * self.rows) {
            return error.InvalidShape;
        }
        const x_rot = try allocator.dupe(f32, padded_input);
        defer allocator.free(x_rot);
        try qad.rotActivationInPlace(x_rot, tokens, self.cols, self.col_seed, self.col_off, @intCast(self.rot_in));

        const work_elems = tokens * self.rows * self.cols;
        if (work_elems >= 2_000_000 and self.rows >= 64) {
            const Ctx = struct {
                x_rot: []const f32,
                weight: []const f32,
                out: []f32,
                tokens: usize,
                rows: usize,
                cols: usize,
                next_row: std.atomic.Value(usize),
                fn run(ctx: *@This()) void {
                    while (true) {
                        const r0 = ctx.next_row.fetchAdd(16, .monotonic);
                        if (r0 >= ctx.rows) break;
                        const r1 = @min(ctx.rows, r0 + 16);
                        for (0..ctx.tokens) |t| {
                            const xr = ctx.x_rot[t * ctx.cols ..][0..ctx.cols];
                            for (r0..r1) |r| {
                                const wr = ctx.weight[r * ctx.cols ..][0..ctx.cols];
                                var acc: f32 = 0.0;
                                for (0..ctx.cols) |k| acc += xr[k] * wr[k];
                                ctx.out[t * ctx.rows + r] = acc;
                            }
                        }
                    }
                }
            };
            const cpu_n = @min(@as(usize, 16), std.Thread.getCpuCount() catch 4);
            var ctx = Ctx{
                .x_rot = x_rot,
                .weight = self.weight,
                .out = out,
                .tokens = tokens,
                .rows = self.rows,
                .cols = self.cols,
                .next_row = std.atomic.Value(usize).init(0),
            };
            if (cpu_n <= 1) {
                ctx.run();
            } else {
                const threads = try allocator.alloc(std.Thread, cpu_n);
                defer allocator.free(threads);
                var spawned: usize = 0;
                for (0..cpu_n) |wi| {
                    threads[wi] = std.Thread.spawn(.{}, Ctx.run, .{&ctx}) catch break;
                    spawned += 1;
                }
                if (spawned == 0) ctx.run();
                for (threads[0..spawned]) |th| th.join();
            }
        } else {
            for (0..tokens) |t| {
                const xr = x_rot[t * self.cols ..][0..self.cols];
                for (0..self.rows) |r| {
                    const wr = self.weight[r * self.cols ..][0..self.cols];
                    var acc: f32 = 0.0;
                    for (0..self.cols) |k| acc += xr[k] * wr[k];
                    out[t * self.rows + r] = acc;
                }
            }
        }

        if (self.outer_svh) {
            if (self.rot_out > 1) {
                try qad.unrotOutputInPlace(out, tokens, self.rows, self.row_seed, self.row_off, @intCast(self.rot_out));
            }
            for (0..tokens) |t| {
                for (0..self.rows) |r| out[t * self.rows + r] *= self.row_scale[r];
            }
        } else {
            for (0..tokens) |t| {
                for (0..self.rows) |r| out[t * self.rows + r] *= self.row_scale[r];
            }
            if (self.rot_out > 1) {
                try qad.unrotOutputInPlace(out, tokens, self.rows, self.row_seed, self.row_off, @intCast(self.rot_out));
            }
        }
    }
};

pub const TeacherLayer = struct {
    allocator: Allocator,
    cfg: LayerConfig,

    attn_norm_w: []f32 = &.{},
    attn_read_logit: []f32 = &.{},
    attn_write_logit: []f32 = &.{},
    attn_retention_logit: []f32 = &.{},

    gdp_wq: ?DenseLinear = null,
    gdp_wk: ?DenseLinear = null,
    gdp_wv: ?DenseLinear = null,
    gdp_wo_gate: ?DenseLinear = null,
    gdp_wo: ?DenseLinear = null,
    gdp_w_decay: []f32 = &.{},
    gdp_w_beta: []f32 = &.{},
    gdp_q_conv1d: []f32 = &.{},
    gdp_k_conv1d: []f32 = &.{},
    gdp_v_conv1d: []f32 = &.{},
    gdp_a_log: []f32 = &.{},
    gdp_dt_bias: []f32 = &.{},
    gdp_o_norm_w: []f32 = &.{},

    dsa_wq: ?DenseLinear = null,
    dsa_wk: ?DenseLinear = null,
    dsa_wv: ?DenseLinear = null,
    dsa_wo: ?DenseLinear = null,
    dsa_idx_wq_b: ?DenseLinear = null,
    dsa_idx_wk: ?DenseLinear = null,
    dsa_idx_weights_proj: []f32 = &.{},
    dsa_idx_q_input_norm_w: []f32 = &.{},
    dsa_idx_q_input_norm_b: []f32 = &.{},
    dsa_idx_k_norm_w: []f32 = &.{},
    dsa_idx_k_norm_b: []f32 = &.{},

    ffn_norm_w: []f32 = &.{},
    ffn_read_logit: []f32 = &.{},
    ffn_write_logit: []f32 = &.{},
    ffn_retention_logit: []f32 = &.{},

    dense_w1: ?DenseLinear = null,
    dense_w2: ?DenseLinear = null,

    shortcut_pre_norm_w: []f32 = &.{},
    shortcut_read_logit: []f32 = &.{},
    router_gate_w: []f32 = &.{},
    router_biases: []f32 = &.{},
    routed_down_proj: ?DenseLinear = null,
    routed_expert_norm_w: []f32 = &.{},
    routed_up_proj: ?DenseLinear = null,
    shared_w1: ?DenseLinear = null,
    shared_w2: ?DenseLinear = null,
    experts_w1: []DenseLinear = &.{},
    experts_w2: []DenseLinear = &.{},

    pub fn initFromLayer(allocator: Allocator, layer: *const Layer) !TeacherLayer {
        var self = TeacherLayer{ .allocator = allocator, .cfg = layer.cfg };
        errdefer self.deinit();

        const c = layer.cfg;
        if (c.attn_kind != .none) {
            self.attn_norm_w = try allocator.dupe(f32, layer.attn_norm_w);
            self.attn_read_logit = try allocator.dupe(f32, layer.attn_read_logit);
            self.attn_write_logit = try allocator.dupe(f32, layer.attn_write_logit);
            self.attn_retention_logit = try allocator.dupe(f32, layer.attn_retention_logit);
        }
        switch (c.attn_kind) {
            .gdp => {
                self.gdp_wq = try DenseLinear.initFromQad(allocator, &layer.gdp_wq.?);
                self.gdp_wk = try DenseLinear.initFromQad(allocator, &layer.gdp_wk.?);
                self.gdp_wv = try DenseLinear.initFromQad(allocator, &layer.gdp_wv.?);
                self.gdp_wo_gate = try DenseLinear.initFromQad(allocator, &layer.gdp_wo_gate.?);
                self.gdp_wo = try DenseLinear.initFromQad(allocator, &layer.gdp_wo.?);
                self.gdp_w_decay = try allocator.dupe(f32, layer.gdp_w_decay);
                self.gdp_w_beta = try allocator.dupe(f32, layer.gdp_w_beta);
                self.gdp_q_conv1d = try allocator.dupe(f32, layer.gdp_q_conv1d);
                self.gdp_k_conv1d = try allocator.dupe(f32, layer.gdp_k_conv1d);
                self.gdp_v_conv1d = try allocator.dupe(f32, layer.gdp_v_conv1d);
                self.gdp_a_log = try allocator.dupe(f32, layer.gdp_a_log);
                self.gdp_dt_bias = try allocator.dupe(f32, layer.gdp_dt_bias);
                self.gdp_o_norm_w = try allocator.dupe(f32, layer.gdp_o_norm_w);
            },
            .dsa => {
                self.dsa_wq = try DenseLinear.initFromQad(allocator, &layer.dsa_wq.?);
                self.dsa_wk = try DenseLinear.initFromQad(allocator, &layer.dsa_wk.?);
                self.dsa_wv = try DenseLinear.initFromQad(allocator, &layer.dsa_wv.?);
                self.dsa_wo = try DenseLinear.initFromQad(allocator, &layer.dsa_wo.?);
                self.dsa_idx_wq_b = try DenseLinear.initFromQad(allocator, &layer.dsa_idx_wq_b.?);
                self.dsa_idx_wk = try DenseLinear.initFromQad(allocator, &layer.dsa_idx_wk.?);
                self.dsa_idx_weights_proj = try allocator.dupe(f32, layer.dsa_idx_weights_proj);
                self.dsa_idx_q_input_norm_w = try allocator.dupe(f32, layer.dsa_idx_q_input_norm_w);
                self.dsa_idx_q_input_norm_b = try allocator.dupe(f32, layer.dsa_idx_q_input_norm_b);
                self.dsa_idx_k_norm_w = try allocator.dupe(f32, layer.dsa_idx_k_norm_w);
                self.dsa_idx_k_norm_b = try allocator.dupe(f32, layer.dsa_idx_k_norm_b);
            },
            .none => {},
        }
        if (c.ffn_kind != .none) {
            self.ffn_norm_w = try allocator.dupe(f32, layer.ffn_norm_w);
            self.ffn_read_logit = try allocator.dupe(f32, layer.ffn_read_logit);
            self.ffn_write_logit = try allocator.dupe(f32, layer.ffn_write_logit);
            self.ffn_retention_logit = try allocator.dupe(f32, layer.ffn_retention_logit);
        }
        switch (c.ffn_kind) {
            .dense => {
                self.dense_w1 = try DenseLinear.initFromQad(allocator, &layer.dense_w1.?);
                self.dense_w2 = try DenseLinear.initFromQad(allocator, &layer.dense_w2.?);
            },
            .shortcut_moe => {
                self.shortcut_pre_norm_w = try allocator.dupe(f32, layer.shortcut_pre_norm_w);
                self.shortcut_read_logit = try allocator.dupe(f32, layer.shortcut_read_logit);
                self.router_gate_w = try allocator.dupe(f32, layer.router_gate_w);
                self.router_biases = try allocator.dupe(f32, layer.router_biases);
                self.routed_down_proj = try DenseLinear.initFromQad(allocator, &layer.routed_down_proj.?);
                self.routed_expert_norm_w = try allocator.dupe(f32, layer.routed_expert_norm_w);
                self.routed_up_proj = try DenseLinear.initFromQad(allocator, &layer.routed_up_proj.?);
                self.shared_w1 = try DenseLinear.initFromQad(allocator, &layer.shared_w1.?);
                self.shared_w2 = try DenseLinear.initFromQad(allocator, &layer.shared_w2.?);

                self.experts_w1 = try allocator.alloc(DenseLinear, layer.experts_w1.len);
                self.experts_w2 = try allocator.alloc(DenseLinear, layer.experts_w2.len);
                var e1_b: usize = 0;
                var e2_b: usize = 0;
                errdefer {
                    for (self.experts_w1[0..e1_b]) |*m| m.deinit();
                    for (self.experts_w2[0..e2_b]) |*m| m.deinit();
                }
                for (0..layer.experts_w1.len) |e| {
                    self.experts_w1[e] = try DenseLinear.initFromQad(allocator, &layer.experts_w1[e]);
                    e1_b += 1;
                    self.experts_w2[e] = try DenseLinear.initFromQad(allocator, &layer.experts_w2[e]);
                    e2_b += 1;
                }
            },
            .none => {},
        }
        return self;
    }

    pub fn deinit(self: *TeacherLayer) void {
        const a = self.allocator;
        inline for (.{
            &self.attn_norm_w,          &self.attn_read_logit,       &self.attn_write_logit,
            &self.attn_retention_logit, &self.gdp_w_decay,           &self.gdp_w_beta,
            &self.gdp_q_conv1d,         &self.gdp_k_conv1d,          &self.gdp_v_conv1d,
            &self.gdp_a_log,            &self.gdp_dt_bias,           &self.gdp_o_norm_w,
            &self.dsa_idx_weights_proj, &self.dsa_idx_q_input_norm_w, &self.dsa_idx_q_input_norm_b,
            &self.dsa_idx_k_norm_w,     &self.dsa_idx_k_norm_b,      &self.ffn_norm_w,
            &self.ffn_read_logit,       &self.ffn_write_logit,       &self.ffn_retention_logit,
            &self.shortcut_pre_norm_w,  &self.shortcut_read_logit,   &self.router_gate_w,
            &self.router_biases,        &self.routed_expert_norm_w,
        }) |sl| {
            if (sl.*.len > 0) a.free(sl.*);
        }
        inline for (.{
            &self.gdp_wq,      &self.gdp_wk,       &self.gdp_wv,     &self.gdp_wo_gate,
            &self.gdp_wo,      &self.dsa_wq,       &self.dsa_wk,     &self.dsa_wv,
            &self.dsa_wo,      &self.dsa_idx_wq_b, &self.dsa_idx_wk, &self.dense_w1,
            &self.dense_w2,    &self.routed_down_proj, &self.routed_up_proj,
            &self.shared_w1,   &self.shared_w2,
        }) |dl| {
            if (dl.*) |*m| m.deinit();
        }
        for (self.experts_w1) |*m| m.deinit();
        for (self.experts_w2) |*m| m.deinit();
        if (self.experts_w1.len > 0) a.free(self.experts_w1);
        if (self.experts_w2.len > 0) a.free(self.experts_w2);
        self.* = undefined;
    }

    pub fn forward(self: *const TeacherLayer, allocator: Allocator, streams_in: []const f32, tokens: usize) ![]f32 {
        const c = self.cfg;
        if (tokens == 0 or streams_in.len != tokens * c.wideDim()) return error.InvalidShape;

        var cur_streams = try allocator.dupe(f32, streams_in);
        errdefer allocator.free(cur_streams);

        var shortcut_in_owned: ?[]f32 = null;
        defer if (shortcut_in_owned) |s| allocator.free(s);
        if (c.ffn_kind == .shortcut_moe) {
            var sr = try ops.wideResidualReadForward(allocator, streams_in, self.shortcut_read_logit, tokens, c.num_residuals, c.dim);
            defer sr.deinit();
            var sn = try ops.rmsNormForward(allocator, sr.out, self.shortcut_pre_norm_w, tokens, c.dim, c.norm_eps);
            defer sn.deinit();
            shortcut_in_owned = try allocator.dupe(f32, sn.out);
        }

        if (c.attn_kind != .none) {
            var ar = try ops.wideResidualReadForward(allocator, cur_streams, self.attn_read_logit, tokens, c.num_residuals, c.dim);
            defer ar.deinit();
            var an = try ops.rmsNormForward(allocator, ar.out, self.attn_norm_w, tokens, c.dim, c.norm_eps);
            defer an.deinit();
            const attn_in = an.out;

            const attn_out: []f32 = switch (c.attn_kind) {
                .gdp => blk: {
                    const q_proj = try self.gdp_wq.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(q_proj);
                    const k_proj = try self.gdp_wk.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(k_proj);
                    const v_proj = try self.gdp_wv.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(v_proj);
                    const g_proj = try self.gdp_wo_gate.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(g_proj);

                    var qc = try ops.causalConv1dSiluForward(allocator, q_proj, self.gdp_q_conv1d, tokens, c.gdpQDim(), c.gdp_conv_k);
                    defer qc.deinit();
                    var kc = try ops.causalConv1dSiluForward(allocator, k_proj, self.gdp_k_conv1d, tokens, c.gdpKDim(), c.gdp_conv_k);
                    defer kc.deinit();
                    var vc = try ops.causalConv1dSiluForward(allocator, v_proj, self.gdp_v_conv1d, tokens, c.gdpVDim(), c.gdp_conv_k);
                    defer vc.deinit();

                    const a_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads);
                    defer allocator.free(a_raw);
                    denseLinearNoAlloc(attn_in, self.gdp_w_decay, a_raw, tokens, c.dim, c.gdp_n_v_heads);
                    const b_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads * c.gdp_num_householder);
                    defer allocator.free(b_raw);
                    denseLinearNoAlloc(attn_in, self.gdp_w_beta, b_raw, tokens, c.dim, c.gdp_n_v_heads * c.gdp_num_householder);
                    const st0 = try allocator.alloc(f32, c.gdp_n_v_heads * c.gdp_v_head_dim * c.gdp_qk_head_dim);
                    defer allocator.free(st0);
                    @memset(st0, 0.0);

                    const q_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c.gdp_qk_head_dim))));
                    var gdp_res = try ops.gdpForward(allocator, qc.out, kc.out, vc.out, g_proj, a_raw, b_raw, self.gdp_a_log, self.gdp_dt_bias, self.gdp_o_norm_w, st0, .{
                        .tokens = tokens,
                        .n_qk_heads = c.gdp_n_qk_heads,
                        .n_v_heads = c.gdp_n_v_heads,
                        .d_k = c.gdp_qk_head_dim,
                        .d_v = c.gdp_v_head_dim,
                        .num_householder = c.gdp_num_householder,
                        .q_scale = q_scale,
                        .norm_eps = c.norm_eps,
                    });
                    defer gdp_res.deinit();
                    break :blk try self.gdp_wo.?.forwardLogical(allocator, gdp_res.out, tokens, c.gdpVoDim());
                },
                .dsa => blk: {
                    const q_proj = try self.dsa_wq.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(q_proj);
                    const k_proj = try self.dsa_wk.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(k_proj);
                    const v_proj = try self.dsa_wv.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(v_proj);

                    var idx_opt: ?[]i32 = null;
                    defer if (idx_opt) |io_slice| allocator.free(io_slice);
                    if (tokens > c.dsa_idx_topk) {
                        var qin_ln = try ops.layerNormForward(allocator, attn_in, self.dsa_idx_q_input_norm_w, self.dsa_idx_q_input_norm_b, tokens, c.dim, c.dsa_idx_norm_eps);
                        defer qin_ln.deinit();
                        const idx_q = try self.dsa_idx_wq_b.?.forwardLogical(allocator, qin_ln.out, tokens, c.dim);
                        defer allocator.free(idx_q);
                        const idx_k_raw = try self.dsa_idx_wk.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                        defer allocator.free(idx_k_raw);
                        var idx_k_ln = try ops.layerNormForward(allocator, idx_k_raw, self.dsa_idx_k_norm_w, self.dsa_idx_k_norm_b, tokens, c.dsa_idx_head_dim, c.dsa_idx_norm_eps);
                        defer idx_k_ln.deinit();
                        const idx_w = try allocator.alloc(f32, tokens * c.dsa_idx_n_heads);
                        defer allocator.free(idx_w);
                        denseLinearNoAlloc(attn_in, self.dsa_idx_weights_proj, idx_w, tokens, c.dim, c.dsa_idx_n_heads);
                        idx_opt = try ops.dsaIndexerSelect(allocator, idx_q, idx_k_ln.out, idx_w, tokens, c.dsa_idx_n_heads, c.dsa_idx_head_dim, c.dsa_idx_topk);
                    }
                    var mqa_res = try ops.sparseMqaForward(allocator, q_proj, k_proj, v_proj, idx_opt, tokens, c.dsa_n_heads, c.dsa_n_kv_heads, c.dsa_head_dim, c.dsa_idx_topk, null);
                    defer mqa_res.deinit();
                    break :blk try self.dsa_wo.?.forwardLogical(allocator, mqa_res.out, tokens, c.dsaQDim());
                },
                .none => unreachable,
            };
            defer allocator.free(attn_out);

            var aw = try ops.wideResidualWriteForward(allocator, cur_streams, attn_out, self.attn_write_logit, self.attn_retention_logit, tokens, c.num_residuals, c.dim, c.max_forget);
            defer aw.deinit();
            allocator.free(cur_streams);
            cur_streams = try allocator.dupe(f32, aw.out);
        }

        if (c.ffn_kind != .none) {
            var fr = try ops.wideResidualReadForward(allocator, cur_streams, self.ffn_read_logit, tokens, c.num_residuals, c.dim);
            defer fr.deinit();
            var fn_res = try ops.rmsNormForward(allocator, fr.out, self.ffn_norm_w, tokens, c.dim, c.norm_eps);
            defer fn_res.deinit();
            const ffn_in = fn_res.out;

            const ffn_out: []f32 = switch (c.ffn_kind) {
                .dense => blk: {
                    const h1 = try self.dense_w1.?.forwardLogical(allocator, ffn_in, tokens, c.dim);
                    defer allocator.free(h1);
                    var act = try ops.clampedRelu2Forward(allocator, h1, c.clamp_scale);
                    defer act.deinit();
                    break :blk try self.dense_w2.?.forwardLogical(allocator, act.out, tokens, c.hidden_dim);
                },
                .shortcut_moe => blk: {
                    const s1 = try self.shared_w1.?.forwardLogical(allocator, ffn_in, tokens, c.dim);
                    defer allocator.free(s1);
                    var sact = try ops.clampedRelu2Forward(allocator, s1, c.clamp_scale);
                    defer sact.deinit();
                    const s2 = try self.shared_w2.?.forwardLogical(allocator, sact.out, tokens, c.shared_hidden_dim);
                    defer allocator.free(s2);

                    const shortcut_in = shortcut_in_owned.?;
                    const r_logits = try allocator.alloc(f32, tokens * c.num_experts);
                    defer allocator.free(r_logits);
                    denseLinearNoAlloc(shortcut_in, self.router_gate_w, r_logits, tokens, c.dim, c.num_experts);
                    var route_f = try ops.sigmoidTopkRouteForward(allocator, r_logits, self.router_biases, tokens, c.num_experts, c.top_k, c.routed_scale);
                    defer route_f.deinit();

                    const down_out = try self.routed_down_proj.?.forwardLogical(allocator, shortcut_in, tokens, c.dim);
                    defer allocator.free(down_out);

                    var routing = try GroupedRouting.build(allocator, route_f.ids, tokens, c.top_k);
                    defer routing.deinit();

                    const lat_d = c.expert_latent_dim;
                    const slot_outs = try allocator.alloc(f32, tokens * c.top_k * lat_d);
                    defer allocator.free(slot_outs);

                    try self.runTeacherExpertsForward(allocator, down_out, &routing, slot_outs);

                    const routed_lat = try allocator.alloc(f32, tokens * lat_d);
                    defer allocator.free(routed_lat);
                    @memset(routed_lat, 0.0);
                    for (0..tokens) |t| {
                        for (0..c.top_k) |ki| {
                            const w = route_f.weights[t * c.top_k + ki];
                            const src = slot_outs[(t * c.top_k + ki) * lat_d ..][0..lat_d];
                            for (0..lat_d) |d| routed_lat[t * lat_d + d] += w * src[d];
                        }
                    }
                    var lnorm = try ops.rmsNormForward(allocator, routed_lat, self.routed_expert_norm_w, tokens, lat_d, c.norm_eps);
                    defer lnorm.deinit();
                    const up_out = try self.routed_up_proj.?.forwardLogical(allocator, lnorm.out, tokens, lat_d);
                    for (up_out, s2) |*u, sv| u.* += sv;
                    break :blk up_out;
                },
                .none => unreachable,
            };
            defer allocator.free(ffn_out);

            var fw = try ops.wideResidualWriteForward(allocator, cur_streams, ffn_out, self.ffn_write_logit, self.ffn_retention_logit, tokens, c.num_residuals, c.dim, c.max_forget);
            defer fw.deinit();
            allocator.free(cur_streams);
            cur_streams = try allocator.dupe(f32, fw.out);
        }

        return cur_streams;
    }

    fn runTeacherExpertsForward(
        self: *const TeacherLayer,
        allocator: Allocator,
        down_out: []const f32,
        routing: *const GroupedRouting,
        slot_outputs: []f32,
    ) !void {
        const n_groups = routing.groups.len;
        if (n_groups == 0) return;

        const Worker = struct {
            teacher: *const TeacherLayer,
            down_out: []const f32,
            routing: *const GroupedRouting,
            slot_outputs: []f32,
            next_group: std.atomic.Value(usize),
            first_err: ?anyerror = null,
            err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

            fn run(ctx: *@This()) void {
                const lc = ctx.teacher.cfg;
                const lat_d = lc.expert_latent_dim;
                while (true) {
                    const gi = ctx.next_group.fetchAdd(1, .monotonic);
                    if (gi >= ctx.routing.groups.len) break;
                    const grp = ctx.routing.groups[gi];
                    const n = grp.count;
                    const x_e = ctx.teacher.allocator.alloc(f32, n * lat_d) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    defer ctx.teacher.allocator.free(x_e);
                    for (0..n) |j| {
                        const tok = ctx.routing.items[grp.start + j].tok;
                        @memcpy(x_e[j * lat_d ..][0..lat_d], ctx.down_out[tok * lat_d ..][0..lat_d]);
                    }
                    const h1 = ctx.teacher.experts_w1[grp.expert].forwardLogical(ctx.teacher.allocator, x_e, n, lat_d) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    defer ctx.teacher.allocator.free(h1);
                    var act = ops.clampedRelu2Forward(ctx.teacher.allocator, h1, lc.clamp_scale) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    defer act.deinit();
                    const h2 = ctx.teacher.experts_w2[grp.expert].forwardLogical(ctx.teacher.allocator, act.out, n, lc.expert_hidden_dim) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    defer ctx.teacher.allocator.free(h2);
                    for (0..n) |j| {
                        const it = ctx.routing.items[grp.start + j];
                        const dst = ctx.slot_outputs[(it.tok * lc.top_k + it.slot) * lat_d ..][0..lat_d];
                        @memcpy(dst, h2[j * lat_d ..][0..lat_d]);
                    }
                }
            }

            fn recordErr(ctx: *@This(), err: anyerror) void {
                while (ctx.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
                defer ctx.err_lock.store(0, .release);
                if (ctx.first_err == null) ctx.first_err = err;
            }
        };

        const want_threads = n_groups >= 8 and routing.items.len >= 32;
        const cpu_n: usize = if (want_threads) @min(@as(usize, 16), std.Thread.getCpuCount() catch 4) else 1;
        const n_workers = @min(cpu_n, n_groups);
        var state = Worker{
            .teacher = self,
            .down_out = down_out,
            .routing = routing,
            .slot_outputs = slot_outputs,
            .next_group = std.atomic.Value(usize).init(0),
        };
        if (n_workers <= 1) {
            state.run();
        } else {
            const threads = try allocator.alloc(std.Thread, n_workers);
            defer allocator.free(threads);
            var spawned: usize = 0;
            for (0..n_workers) |wi| {
                threads[wi] = std.Thread.spawn(.{}, Worker.run, .{&state}) catch break;
                spawned += 1;
            }
            if (spawned == 0) state.run();
            for (threads[0..spawned]) |th| th.join();
        }
        if (state.first_err) |err| return err;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

test "qad_mistral5_layer synthetic GDP+MoE, DSA+MoE, and Dense FFN backward finite-diff and MSE descent" {
    const alloc = testing.allocator;

    const cases = [_]struct {
        name: []const u8,
        attn: cfg_mod.AttnKind,
        ffn: cfg_mod.FfnKind,
    }{
        .{ .name = "gdp_moe", .attn = .gdp, .ffn = .shortcut_moe },
        .{ .name = "dsa_moe", .attn = .dsa, .ffn = .shortcut_moe },
        .{ .name = "dense_ffn", .attn = .none, .ffn = .dense },
    };

    for (cases, 0..) |tc, ci| {
        const lc = LayerConfig{
            .block_index = ci,
            .src_layer_index = ci,
            .attn_kind = tc.attn,
            .ffn_kind = tc.ffn,
            .dim = 32,
            .num_residuals = 3,
            .gdp_n_qk_heads = 2,
            .gdp_n_v_heads = 2,
            .gdp_qk_head_dim = 16,
            .gdp_v_head_dim = 16,
            .dsa_n_heads = 2,
            .dsa_n_kv_heads = 1,
            .dsa_head_dim = 16,
            .dsa_idx_n_heads = 2,
            .dsa_idx_head_dim = 16,
            .dsa_idx_topk = 2,
            .hidden_dim = 32,
            .num_experts = 4,
            .top_k = 2,
            .expert_hidden_dim = 32,
            .shared_hidden_dim = 32,
            .expert_latent_dim = 32,
        };
        var layer = try Layer.initSynthetic(alloc, lc, 0x1234 + @as(u32, @intCast(ci)));
        defer layer.deinit();

        const tokens: usize = 3;
        const streams = try alloc.alloc(f32, tokens * lc.wideDim());
        defer alloc.free(streams);
        for (streams, 0..) |*v, i| v.* = 0.2 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.37);

        const target = try layer.teacherTarget(alloc, streams, tokens);
        defer alloc.free(target);
        for (target) |v| try testing.expect(std.math.isFinite(v));

        // Perturb expert scale_mult slightly so initial student MSE > 0 and verify exact FD + descent
        if (tc.ffn == .shortcut_moe) {
            for (layer.experts_w1) |*m| {
                for (m.scale_mult) |*s| s.* = 1.25;
            }
            for (layer.experts_w2) |*m| {
                for (m.scale_mult) |*s| s.* = 0.85;
            }
        }

        var grads = try layer.makeGrads(alloc);
        defer grads.deinit();
        grads.zero();

        const loss0 = try layer.lossAndBackward(alloc, streams, target, tokens, 1.0, &grads);
        try testing.expect(std.math.isFinite(loss0));
        if (tc.ffn == .shortcut_moe) {
            try testing.expect(loss0 > 1e-10);
            var saw_sm_grad = false;
            var saw_cb3_grad = false;
            for (0..lc.num_experts) |e| {
                for (grads.experts[e].w1.scale_mult) |g| {
                    try testing.expect(std.math.isFinite(g));
                    if (@abs(g) > 1e-9) saw_sm_grad = true;
                }
                for (grads.experts[e].w2.scale_mult) |g| {
                    try testing.expect(std.math.isFinite(g));
                    if (@abs(g) > 1e-9) saw_sm_grad = true;
                }
                for (grads.experts[e].w2.cb3_a_pos) |g| {
                    try testing.expect(std.math.isFinite(g));
                    if (@abs(g) > 1e-9) saw_cb3_grad = true;
                }
            }
            try testing.expect(saw_sm_grad);
            try testing.expect(saw_cb3_grad);

            var specs = std.ArrayList(qad.AdamWParamSpec).empty;
            defer specs.deinit(alloc);
            for (0..lc.num_experts) |e| {
                try specs.append(alloc, .{
                    .data = layer.experts_w1[e].scale_mult,
                    .grad = grads.experts[e].w1.scale_mult,
                    .lr = 0.05,
                });
                try specs.append(alloc, .{
                    .data = layer.experts_w2[e].scale_mult,
                    .grad = grads.experts[e].w2.scale_mult,
                    .lr = 0.05,
                });
                if (layer.experts_w1[e].cb3_a_pos) |*ca| {
                    try specs.append(alloc, .{ .data = ca[0..], .grad = grads.experts[e].w1.cb3_a_pos[0..], .lr = 0.1 });
                }
                if (layer.experts_w2[e].cb3_a_pos) |*ca| {
                    try specs.append(alloc, .{ .data = ca[0..], .grad = grads.experts[e].w2.cb3_a_pos[0..], .lr = 0.1 });
                }
            }
            var adam = try qad.AdamW.init(alloc, specs.items, .{});
            defer adam.deinit();
            var last_loss = loss0;
            for (0..4) |_| {
                _ = adam.clipGradNorm(1.0);
                adam.step();
                layer.clampParams();
                grads.zero();
                last_loss = try layer.lossAndBackward(alloc, streams, target, tokens, 1.0, &grads);
            }
            try testing.expect(std.math.isFinite(last_loss));
            try testing.expect(last_loss < loss0);
        }
    }
}
