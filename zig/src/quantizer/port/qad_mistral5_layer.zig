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
const qad_pool = @import("qad_pool.zig");
const accel = @import("hi4_calib_accel.zig");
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

const PaddedInput = struct {
    data: []const f32,
    owned: ?[]f32,

    fn deinit(self: PaddedInput, allocator: Allocator) void {
        if (self.owned) |buf| allocator.free(buf);
    }
};

fn padMatrixInput(
    allocator: Allocator,
    src: []const f32,
    tokens: usize,
    logical_cols: usize,
    padded_cols: usize,
) !PaddedInput {
    if (logical_cols == padded_cols) return .{ .data = src, .owned = null };
    const out = try allocator.alloc(f32, tokens * padded_cols);
    for (0..tokens) |t| {
        @memcpy(out[t * padded_cols ..][0..logical_cols], src[t * logical_cols ..][0..logical_cols]);
        @memset(out[t * padded_cols + logical_cols ..][0 .. padded_cols - logical_cols], 0.0);
    }
    return .{ .data = out, .owned = out };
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

pub fn denseLinearNoAlloc(
    x: []const f32,
    w: []const f32,
    out: []f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) void {
    const used_gpu = accel.gemmF32Auto(
        x,
        w,
        out,
        rows,
        out_dim,
        in_dim,
        .{ .transpose_right = true },
    ) catch false;
    if (used_gpu) return;

    const work_elems = rows * out_dim * in_dim;
    if (work_elems >= 2_000_000 and out_dim >= 64) {
        const Ctx = struct {
            x: []const f32,
            w: []const f32,
            out: []f32,
            rows: usize,
            out_dim: usize,
            in_dim: usize,
            next_row: std.atomic.Value(usize),
            fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                const ctx: *@This() = @ptrCast(@alignCast(raw));
                ctx.run();
            }
            fn run(ctx: *@This()) void {
                while (true) {
                    const r0 = ctx.next_row.fetchAdd(16, .monotonic);
                    if (r0 >= ctx.out_dim) break;
                    const r1 = @min(ctx.out_dim, r0 + 16);
                    qad.simdGemmTransposeRightRange(ctx.x, ctx.w, ctx.out, null, ctx.rows, ctx.out_dim, ctx.in_dim, r0, r1);
                }
            }
        };
        const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
        var ctx = Ctx{
            .x = x,
            .w = w,
            .out = out,
            .rows = rows,
            .out_dim = out_dim,
            .in_dim = in_dim,
            .next_row = std.atomic.Value(usize).init(0),
        };
        if (cpu_n <= 1) {
            ctx.run();
        } else {
            qad_pool.parallelDispatch(cpu_n, &ctx, Ctx.dispatch);
        }
        return;
    }
    qad.simdGemmTransposeRightRange(x, w, out, null, rows, out_dim, in_dim, 0, out_dim);
}

fn weightedSumSlots(
    slot_outputs: []const f32,
    weights: []const f32,
    routed_lat: []f32,
    tokens: usize,
    top_k: usize,
    lat_d: usize,
) void {
    const Worker = struct {
        slot_outputs: []const f32,
        weights: []const f32,
        routed_lat: []f32,
        tokens: usize,
        top_k: usize,
        lat_d: usize,
        next_t: std.atomic.Value(usize),

        fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
            const st: *@This() = @ptrCast(@alignCast(raw));
            st.run();
        }

        fn run(st: *@This()) void {
            const V8f32 = @Vector(8, f32);
            while (true) {
                const t0 = st.next_t.fetchAdd(32, .monotonic);
                if (t0 >= st.tokens) break;
                const t1 = @min(st.tokens, t0 + 32);
                for (t0..t1) |t| {
                    const dst = st.routed_lat[t * st.lat_d ..][0..st.lat_d];
                    @memset(dst, 0.0);
                    for (0..st.top_k) |ki| {
                        const w = st.weights[t * st.top_k + ki];
                        const wv: V8f32 = @splat(w);
                        const src = st.slot_outputs[(t * st.top_k + ki) * st.lat_d ..][0..st.lat_d];
                        var d: usize = 0;
                        while (d + 8 <= st.lat_d) : (d += 8) {
                            const sv: V8f32 = src[d..][0..8].*;
                            const dv: V8f32 = dst[d..][0..8].*;
                            dst[d..][0..8].* = @mulAdd(V8f32, wv, sv, dv);
                        }
                        while (d < st.lat_d) : (d += 1) {
                            dst[d] += w * src[d];
                        }
                    }
                }
            }
        }
    };

    var st = Worker{
        .slot_outputs = slot_outputs,
        .weights = weights,
        .routed_lat = routed_lat,
        .tokens = tokens,
        .top_k = top_k,
        .lat_d = lat_d,
        .next_t = std.atomic.Value(usize).init(0),
    };
    const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
    if (tokens < 256 or cpu_n <= 1) {
        st.run();
        return;
    }
    qad_pool.parallelDispatch(cpu_n, &st, Worker.dispatch);
}

fn scatterSlotGrads(
    g_lat: []const f32,
    route_weights: []const f32,
    slot_outputs: []const f32,
    g_slot_outs: []f32,
    g_weights: ?[]f32,
    tokens: usize,
    top_k: usize,
    lat_d: usize,
) void {
    const Worker = struct {
        g_lat: []const f32,
        route_weights: []const f32,
        slot_outputs: []const f32,
        g_slot_outs: []f32,
        g_weights: ?[]f32,
        tokens: usize,
        top_k: usize,
        lat_d: usize,
        next_t: std.atomic.Value(usize),

        fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
            const st: *@This() = @ptrCast(@alignCast(raw));
            st.run();
        }

        fn run(st: *@This()) void {
            const V8f32 = @Vector(8, f32);
            while (true) {
                const t0 = st.next_t.fetchAdd(32, .monotonic);
                if (t0 >= st.tokens) break;
                const t1 = @min(st.tokens, t0 + 32);
                for (t0..t1) |t| {
                    const gl_row = st.g_lat[t * st.lat_d ..][0..st.lat_d];
                    for (0..st.top_k) |ki| {
                        const w = st.route_weights[t * st.top_k + ki];
                        const wv: V8f32 = @splat(w);
                        const s_out = st.slot_outputs[(t * st.top_k + ki) * st.lat_d ..][0..st.lat_d];
                        const g_so = st.g_slot_outs[(t * st.top_k + ki) * st.lat_d ..][0..st.lat_d];
                        var d: usize = 0;
                        while (d + 8 <= st.lat_d) : (d += 8) {
                            const glv: V8f32 = gl_row[d..][0..8].*;
                            g_so[d..][0..8].* = glv * wv;
                        }
                        while (d < st.lat_d) : (d += 1) {
                            g_so[d] = gl_row[d] * w;
                        }
                        if (st.g_weights) |gw| {
                            var gw_acc: f64 = 0.0;
                            for (0..st.lat_d) |di| {
                                gw_acc += @as(f64, gl_row[di]) * @as(f64, s_out[di]);
                            }
                            gw[t * st.top_k + ki] = @floatCast(gw_acc);
                        }
                    }
                }
            }
        }
    };

    var st = Worker{
        .g_lat = g_lat,
        .route_weights = route_weights,
        .slot_outputs = slot_outputs,
        .g_slot_outs = g_slot_outs,
        .g_weights = g_weights,
        .tokens = tokens,
        .top_k = top_k,
        .lat_d = lat_d,
        .next_t = std.atomic.Value(usize).init(0),
    };
    const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
    if (tokens < 256 or cpu_n <= 1) {
        st.run();
        return;
    }
    qad_pool.parallelDispatch(cpu_n, &st, Worker.dispatch);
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

const MAX_GPU_MOE_BUCKETS: usize = 16;

pub const GpuMoeBucket = struct {
    slot_idx: usize,
    token: accel.MoeBatchToken = .{},
    expert_indices: []usize,
    descs: []accel.MoeExpertGpuDesc,
    item_slots: []usize,
};

pub const GpuMoeForwardState = struct {
    allocator: Allocator,
    buckets: []GpuMoeBucket,

    pub fn deinit(self: *GpuMoeForwardState) void {
        for (self.buckets) |b| {
            self.allocator.free(b.expert_indices);
            self.allocator.free(b.descs);
            self.allocator.free(b.item_slots);
        }
        self.allocator.free(self.buckets);
        self.* = undefined;
    }
};

pub const RoutedStepCache = struct {
    allocator: Allocator,
    routing: GroupedRouting,
    expert_caches: []ExpertStepCache,
    gpu_state: ?GpuMoeForwardState = null,
    slot_outputs: []f32,
    latent_norm_res: ops.RmsNormForward,
    up_res: qad.QadForwardResult,
    shared_w1_res: ?qad.QadForwardResult = null,
    shared_act_res: ?ops.ClampedRelu2Forward = null,
    shared_w2_res: ?qad.QadForwardResult = null,

    pub fn deinit(self: *RoutedStepCache) void {
        if (self.shared_w1_res) |*x| x.deinit();
        if (self.shared_act_res) |*x| x.deinit();
        if (self.shared_w2_res) |*x| x.deinit();
        self.routing.deinit();
        for (self.expert_caches) |*ec| ec.deinit();
        if (self.expert_caches.len > 0) self.allocator.free(self.expert_caches);
        if (self.gpu_state) |*gs| gs.deinit();
        self.allocator.free(self.slot_outputs);
        self.latent_norm_res.deinit();
        self.up_res.deinit();
        self.* = undefined;
    }
};

pub const RoutedForwardResult = struct {
    allocator: Allocator,
    out: []f32,
    owns_out: bool = false,
    cache: ?RoutedStepCache = null,

    pub fn deinit(self: *RoutedForwardResult) void {
        if (self.cache) |*c| {
            if (self.owns_out and self.out.len > 0) {
                self.allocator.free(self.out);
            }
            c.deinit();
        } else if (self.out.len > 0) {
            self.allocator.free(self.out);
        }
        self.* = undefined;
    }
};

pub const ShortcutMoeCache = struct {
    allocator: Allocator,
    tokens: usize,
    shared_w1_res: ?qad.QadForwardResult,
    shared_act_res: ?ops.ClampedRelu2Forward,
    shared_w2_res: ?qad.QadForwardResult,
    route_res: ops.SigmoidRouteForward,
    down_res: ?qad.QadForwardResult,
    routing: GroupedRouting,
    expert_caches: []ExpertStepCache,
    slot_outputs: []f32, // [tokens * top_k * latent_dim]
    latent_norm_res: ops.RmsNormForward,
    up_res: qad.QadForwardResult,

    pub fn deinit(self: *ShortcutMoeCache) void {
        if (self.shared_w1_res) |*x| x.deinit();
        if (self.shared_act_res) |*x| x.deinit();
        if (self.shared_w2_res) |*x| x.deinit();
        self.route_res.deinit();
        if (self.down_res) |*x| x.deinit();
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
        return initSyntheticWithSharedCid(allocator, cfg, seed, CID_PLAIN8);
    }

    pub fn initSyntheticWithSharedCid(allocator: Allocator, cfg: LayerConfig, seed: u32, shared_cid: u8) !Layer {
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
                self.shared_w1 = try initVec.qadSynth(allocator, rng, cfg.shared_hidden_dim, cfg.dim, cfg, shared_cid);
                self.shared_w2 = try initVec.qadSynth(allocator, rng, cfg.dim, cfg.shared_hidden_dim, cfg, shared_cid);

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
        return self.forwardNoGradBatch(allocator, streams, 1, tokens);
    }

    pub fn forwardNoGradBatch(
        self: *const Layer,
        allocator: Allocator,
        streams: []const f32,
        batch_seqs: usize,
        seq_len: usize,
    ) ![]f32 {
        var res = try self.forwardBatchImpl(allocator, streams, batch_seqs, seq_len, false, false);
        const out = res.out;
        res.out = &.{};
        res.deinit();
        return out;
    }

    pub fn forwardGrad(self: *const Layer, allocator: Allocator, streams: []const f32, tokens: usize) !ForwardResult {
        return self.forwardBatchImpl(allocator, streams, 1, tokens, true, true);
    }

    fn forwardQad(qm: *const qad.QadLinear, allocator: Allocator, logical_x: []const f32, tokens: usize, logical_in: usize, want_grad: bool) !struct { out: []f32, res: ?qad.QadForwardResult } {
        const padded = try padMatrixInput(allocator, logical_x, tokens, logical_in, qm.cols);
        defer padded.deinit(allocator);
        if (want_grad) {
            const res = try qm.forwardGrad(allocator, padded.data, tokens);
            return .{ .out = res.out, .res = res };
        } else {
            const out = try qm.forwardNoGrad(allocator, padded.data, tokens);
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

    fn forwardBatchImpl(
        self: *const Layer,
        allocator: Allocator,
        streams_in: []const f32,
        batch_seqs: usize,
        seq_len: usize,
        want_attn_grad: bool,
        want_ffn_grad: bool,
    ) !ForwardResult {
        const c = self.cfg;
        if (batch_seqs == 0 or seq_len == 0) return error.InvalidShape;
        const tokens = batch_seqs * seq_len;
        if (streams_in.len != tokens * c.wideDim()) return error.InvalidShape;
        const want_cache = want_attn_grad or want_ffn_grad;
        // Single-sequence backward requires full cache when want_attn_grad is set.
        if (want_attn_grad and batch_seqs != 1) return error.InvalidShape;

        var cache: ?ForwardCache = if (want_cache) .{ .allocator = allocator, .tokens = tokens } else null;
        errdefer if (cache) |*cc| cc.deinit();

        var cur_streams = try allocator.dupe(f32, streams_in);
        errdefer allocator.free(cur_streams);

        // Pre-mixer shortcut read (from initial streams_in!)
        var shortcut_in_owned: ?[]f32 = null;
        defer if (shortcut_in_owned) |s| allocator.free(s);
        var shortcut_in_view: []const f32 = &.{};
        if (c.ffn_kind == .shortcut_moe) {
            if (want_attn_grad) {
                var sr = try ops.wideResidualReadForward(allocator, streams_in, self.shortcut_read_logit, tokens, c.num_residuals, c.dim);
                errdefer sr.deinit();
                var sn = try ops.rmsNormForward(allocator, sr.out, self.shortcut_pre_norm_w, tokens, c.dim, c.norm_eps);
                errdefer sn.deinit();
                cache.?.shortcut_read = sr;
                cache.?.shortcut_norm = sn;
                shortcut_in_view = cache.?.shortcut_norm.?.out;
            } else {
                const sr_out = try ops.wideResidualReadForwardNoGrad(allocator, streams_in, self.shortcut_read_logit, tokens, c.num_residuals, c.dim);
                defer allocator.free(sr_out);
                var sn = try ops.rmsNormForward(allocator, sr_out, self.shortcut_pre_norm_w, tokens, c.dim, c.norm_eps);
                defer sn.deinit();
                shortcut_in_owned = try allocator.dupe(f32, sn.out);
                shortcut_in_view = shortcut_in_owned.?;
            }
        }

        // Mixer step
        if (c.attn_kind != .none) {
            if (!want_attn_grad) {
                try self.forwardAttnPhaseNoGrad(allocator, &cur_streams, batch_seqs, seq_len);
            } else {
                var ar_cache = try ops.wideResidualReadForward(allocator, cur_streams, self.attn_read_logit, tokens, c.num_residuals, c.dim);
                errdefer ar_cache.deinit();
                var an = try ops.rmsNormForward(allocator, ar_cache.out, self.attn_norm_w, tokens, c.dim, c.norm_eps);
                errdefer an.deinit();
                const attn_in = an.out;
                var attn_out_view: []const f32 = &.{};

                switch (c.attn_kind) {
                    .gdp => {
                        var wq_f = try forwardQad(&self.gdp_wq.?, allocator, attn_in, tokens, c.dim, true);
                        errdefer if (wq_f.res) |*r| r.deinit() else allocator.free(wq_f.out);
                        var wk_f = try forwardQad(&self.gdp_wk.?, allocator, attn_in, tokens, c.dim, true);
                        errdefer if (wk_f.res) |*r| r.deinit() else allocator.free(wk_f.out);
                        var wv_f = try forwardQad(&self.gdp_wv.?, allocator, attn_in, tokens, c.dim, true);
                        errdefer if (wv_f.res) |*r| r.deinit() else allocator.free(wv_f.out);
                        var wg_f = try forwardQad(&self.gdp_wo_gate.?, allocator, attn_in, tokens, c.dim, true);
                        errdefer if (wg_f.res) |*r| r.deinit() else allocator.free(wg_f.out);

                        const a_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads);
                        errdefer allocator.free(a_raw);
                        denseLinearNoAlloc(attn_in, self.gdp_w_decay, a_raw, tokens, c.dim, c.gdp_n_v_heads);

                        const b_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads * c.gdp_num_householder);
                        errdefer allocator.free(b_raw);
                        denseLinearNoAlloc(attn_in, self.gdp_w_beta, b_raw, tokens, c.dim, c.gdp_n_v_heads * c.gdp_num_householder);

                        var qc = try ops.causalConv1dSiluForward(allocator, wq_f.out, self.gdp_q_conv1d, tokens, c.gdpQDim(), c.gdp_conv_k);
                        errdefer qc.deinit();
                        var kc = try ops.causalConv1dSiluForward(allocator, wk_f.out, self.gdp_k_conv1d, tokens, c.gdpKDim(), c.gdp_conv_k);
                        errdefer kc.deinit();
                        var vc = try ops.causalConv1dSiluForward(allocator, wv_f.out, self.gdp_v_conv1d, tokens, c.gdpVDim(), c.gdp_conv_k);
                        errdefer vc.deinit();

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

                        var wo_f = try forwardQad(&self.gdp_wo.?, allocator, gdp_res.out, tokens, c.gdpVoDim(), true);
                        errdefer if (wo_f.res) |*r| r.deinit() else allocator.free(wo_f.out);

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
                    },
                    .dsa => {
                        var wq_f = try forwardQad(&self.dsa_wq.?, allocator, attn_in, tokens, c.dim, true);
                        errdefer if (wq_f.res) |*r| r.deinit() else allocator.free(wq_f.out);
                        var wk_f = try forwardQad(&self.dsa_wk.?, allocator, attn_in, tokens, c.dim, true);
                        errdefer if (wk_f.res) |*r| r.deinit() else allocator.free(wk_f.out);
                        var wv_f = try forwardQad(&self.dsa_wv.?, allocator, attn_in, tokens, c.dim, true);
                        errdefer if (wv_f.res) |*r| r.deinit() else allocator.free(wv_f.out);

                        var idx_q_buf: ?[]f32 = null;
                        defer if (idx_q_buf) |s| allocator.free(s);
                        var idx_k_ln: ?ops.LayerNormForward = null;
                        defer if (idx_k_ln) |*x| x.deinit();
                        var idx_w_buf: ?[]f32 = null;
                        defer if (idx_w_buf) |s| allocator.free(s);

                        if (seq_len > c.dsa_idx_topk) {
                            var qin_ln = try ops.layerNormForward(allocator, attn_in, self.dsa_idx_q_input_norm_w, self.dsa_idx_q_input_norm_b, tokens, c.dim, c.dsa_idx_norm_eps);
                            defer qin_ln.deinit();
                            const iq = try forwardQad(&self.dsa_idx_wq_b.?, allocator, qin_ln.out, tokens, c.dim, false);
                            idx_q_buf = iq.out;
                            const ik_raw = try forwardQad(&self.dsa_idx_wk.?, allocator, attn_in, tokens, c.dim, false);
                            defer allocator.free(ik_raw.out);
                            idx_k_ln = try ops.layerNormForward(allocator, ik_raw.out, self.dsa_idx_k_norm_w, self.dsa_idx_k_norm_b, tokens, c.dsa_idx_head_dim, c.dsa_idx_norm_eps);
                            const iw = try allocator.alloc(f32, tokens * c.dsa_idx_n_heads);
                            denseLinearNoAlloc(attn_in, self.dsa_idx_weights_proj, iw, tokens, c.dim, c.dsa_idx_n_heads);
                            idx_w_buf = iw;
                        }

                        var idx_opt: ?[]i32 = null;
                        defer if (idx_opt) |io_slice| allocator.free(io_slice);
                        if (seq_len > c.dsa_idx_topk) {
                            idx_opt = try ops.dsaIndexerSelect(allocator, idx_q_buf.?, idx_k_ln.?.out, idx_w_buf.?, seq_len, c.dsa_idx_n_heads, c.dsa_idx_head_dim, c.dsa_idx_topk);
                        }
                        var mqa_res = try ops.sparseMqaForward(
                            allocator,
                            wq_f.out,
                            wk_f.out,
                            wv_f.out,
                            idx_opt,
                            seq_len,
                            c.dsa_n_heads,
                            c.dsa_n_kv_heads,
                            c.dsa_head_dim,
                            c.dsa_idx_topk,
                            null,
                        );
                        errdefer mqa_res.deinit();

                        var wo_f = try forwardQad(&self.dsa_wo.?, allocator, mqa_res.out, tokens, c.dsaQDim(), true);
                        errdefer if (wo_f.res) |*r| r.deinit() else allocator.free(wo_f.out);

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
                cache.?.attn_read = ar_cache;
                cache.?.attn_norm = an;
                cache.?.attn_write = aw;
            }
        }

        // FFN / Shortcut Latent MoE step
        if (c.ffn_kind != .none) {
            var fr_cache: ?ops.WideReadForward = if (want_attn_grad)
                try ops.wideResidualReadForward(allocator, cur_streams, self.ffn_read_logit, tokens, c.num_residuals, c.dim)
            else
                null;
            errdefer if (fr_cache) |*x| x.deinit();
            var fr_ng: ?[]f32 = if (want_attn_grad)
                null
            else
                try ops.wideResidualReadForwardNoGrad(allocator, cur_streams, self.ffn_read_logit, tokens, c.num_residuals, c.dim);
            defer if (fr_ng) |s| allocator.free(s);
            const fr_out = if (fr_cache) |fc| fc.out else fr_ng.?;
            var fn_res = try ops.rmsNormForward(allocator, fr_out, self.ffn_norm_w, tokens, c.dim, c.norm_eps);
            errdefer fn_res.deinit();
            const ffn_in = fn_res.out;

            var ffn_out_owned: ?[]f32 = null;
            defer if (ffn_out_owned) |s| allocator.free(s);
            var ffn_out_view: []const f32 = &.{};

            switch (c.ffn_kind) {
                .dense => {
                    if (want_ffn_grad) {
                        var w1_f = try forwardQad(&self.dense_w1.?, allocator, ffn_in, tokens, c.dim, true);
                        errdefer if (w1_f.res) |*r| r.deinit() else allocator.free(w1_f.out);
                        var act_f = try ops.clampedRelu2Forward(allocator, w1_f.out, c.clamp_scale);
                        errdefer act_f.deinit();
                        var w2_f = try forwardQad(&self.dense_w2.?, allocator, act_f.out, tokens, c.hidden_dim, true);
                        errdefer if (w2_f.res) |*r| r.deinit() else allocator.free(w2_f.out);
                        cache.?.dense_ffn = .{
                            .w1_res = w1_f.res.?,
                            .act_res = act_f,
                            .w2_res = w2_f.res.?,
                        };
                        ffn_out_view = cache.?.dense_ffn.?.w2_res.out;
                    } else {
                        const w1_f = try forwardQad(&self.dense_w1.?, allocator, ffn_in, tokens, c.dim, false);
                        errdefer allocator.free(w1_f.out);
                        const act_out = try ops.clampedRelu2ForwardNoGrad(allocator, w1_f.out, c.clamp_scale);
                        errdefer allocator.free(act_out);
                        const w2_f = try forwardQad(&self.dense_w2.?, allocator, act_out, tokens, c.hidden_dim, false);
                        ffn_out_owned = w2_f.out;
                        ffn_out_view = ffn_out_owned.?;
                        allocator.free(act_out);
                        allocator.free(w1_f.out);
                    }
                },
                .shortcut_moe => {
                    const shared_plain8 = self.shared_w1.?.isAllPlain8() and self.shared_w2.?.isAllPlain8();
                    const attn_plain8 = self.attnAllPlain8();
                    const want_shared_grad = want_ffn_grad and (want_attn_grad or !attn_plain8 or !shared_plain8);
                    const want_down_grad = want_ffn_grad and (want_attn_grad or !attn_plain8 or !self.routed_down_proj.?.isAllPlain8());

                    // Shared expert on ffn_in
                    var sw1_f = try forwardQad(&self.shared_w1.?, allocator, ffn_in, tokens, c.dim, want_shared_grad);
                    errdefer if (sw1_f.res) |*r| r.deinit() else allocator.free(sw1_f.out);
                    var sact_cache: ?ops.ClampedRelu2Forward = if (want_shared_grad)
                        try ops.clampedRelu2Forward(allocator, sw1_f.out, c.clamp_scale)
                    else
                        null;
                    errdefer if (sact_cache) |*sc| sc.deinit();
                    const sact_ng: ?[]f32 = if (want_shared_grad)
                        null
                    else
                        try ops.clampedRelu2ForwardNoGrad(allocator, sw1_f.out, c.clamp_scale);
                    errdefer if (sact_ng) |sn| allocator.free(sn);
                    const sact_out = if (sact_cache) |sc| sc.out else sact_ng.?;
                    var sw2_f = try forwardQad(&self.shared_w2.?, allocator, sact_out, tokens, c.shared_hidden_dim, want_shared_grad);
                    errdefer if (sw2_f.res) |*r| r.deinit() else allocator.free(sw2_f.out);

                    // Router on shortcut_in
                    const r_logits = try allocator.alloc(f32, tokens * c.num_experts);
                    defer allocator.free(r_logits);
                    denseLinearNoAlloc(shortcut_in_view, self.router_gate_w, r_logits, tokens, c.dim, c.num_experts);
                    var route_f = try ops.sigmoidTopkRouteForward(allocator, r_logits, self.router_biases, tokens, c.num_experts, c.top_k, c.routed_scale);
                    errdefer route_f.deinit();

                    // Down-project shortcut_in -> [tokens, expert_latent_dim]
                    var down_f = try forwardQad(&self.routed_down_proj.?, allocator, shortcut_in_view, tokens, c.dim, want_down_grad);
                    errdefer if (down_f.res) |*r| r.deinit() else allocator.free(down_f.out);

                    var routing = try GroupedRouting.build(allocator, route_f.ids, tokens, c.top_k);
                    errdefer routing.deinit();

                    const latent_dim = c.expert_latent_dim;
                    const slot_outputs = try allocator.alloc(f32, tokens * c.top_k * latent_dim);
                    errdefer allocator.free(slot_outputs);

                    const exp_caches: ?[]ExpertStepCache = if (want_ffn_grad) try allocator.alloc(ExpertStepCache, routing.groups.len) else null;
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
                    weightedSumSlots(slot_outputs, route_f.weights, routed_lat, tokens, c.top_k, latent_dim);

                    var lnorm = try ops.rmsNormForward(allocator, routed_lat, self.routed_expert_norm_w, tokens, latent_dim, c.norm_eps);
                    errdefer lnorm.deinit();
                    var up_f = try forwardQad(&self.routed_up_proj.?, allocator, lnorm.out, tokens, latent_dim, want_ffn_grad);
                    errdefer if (up_f.res) |*r| r.deinit() else allocator.free(up_f.out);

                    const total_out = try allocator.alloc(f32, tokens * c.dim);
                    errdefer allocator.free(total_out);
                    for (0..tokens * c.dim) |i| {
                        total_out[i] = up_f.out[i] + sw2_f.out[i];
                    }
                    ffn_out_owned = total_out;
                    ffn_out_view = total_out;

                    if (want_ffn_grad) {
                        if (!want_down_grad) {
                            allocator.free(down_f.out);
                        }
                        if (!want_shared_grad) {
                            allocator.free(sw2_f.out);
                            allocator.free(sact_ng.?);
                            allocator.free(sw1_f.out);
                        }
                        cache.?.shortcut_moe = .{
                            .allocator = allocator,
                            .tokens = tokens,
                            .shared_w1_res = sw1_f.res,
                            .shared_act_res = sact_cache,
                            .shared_w2_res = sw2_f.res,
                            .route_res = route_f,
                            .down_res = down_f.res,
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
                        allocator.free(sact_ng.?);
                        allocator.free(sw1_f.out);
                    }
                },
                .none => unreachable,
            }

            if (want_ffn_grad) {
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

                if (want_attn_grad) {
                    cache.?.ffn_read = fr_cache.?;
                    cache.?.ffn_norm = fn_res;
                } else {
                    fn_res.deinit();
                    if (fr_ng) |s| {
                        allocator.free(s);
                        fr_ng = null;
                    }
                }
                cache.?.ffn_write = fw;
            } else {
                const next_streams = try ops.wideResidualWriteForwardNoGrad(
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
                allocator.free(cur_streams);
                cur_streams = next_streams;
                fn_res.deinit();
                if (fr_ng) |s| {
                    allocator.free(s);
                    fr_ng = null;
                }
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
            allocator: Allocator,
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
                var scratch = std.heap.ArenaAllocator.init(ctx.allocator);
                defer scratch.deinit();
                const scratch_alloc = scratch.allocator();

                while (true) {
                    const gi = ctx.next_group.fetchAdd(1, .monotonic);
                    if (gi >= ctx.routing.groups.len) break;
                    _ = scratch.reset(.retain_capacity);
                    const grp = ctx.routing.groups[gi];
                    const n = grp.count;
                    const x_e = scratch_alloc.alloc(f32, n * lat_d) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    for (0..n) |j| {
                        const tok = ctx.routing.items[grp.start + j].tok;
                        @memcpy(x_e[j * lat_d ..][0..lat_d], down_outSlice(ctx.down_out, tok, lat_d));
                    }
                    const w1 = &ctx.layer.experts_w1[grp.expert];
                    const w2 = &ctx.layer.experts_w2[grp.expert];
                    if (want_g) {
                        var w1_f = forwardQad(w1, ctx.allocator, x_e, n, lat_d, true) catch |err| {
                            ctx.recordErr(err);
                            return;
                        };
                        var act_f = ops.clampedRelu2Forward(ctx.allocator, w1_f.res.?.out, lc.clamp_scale) catch |err| {
                            w1_f.res.?.deinit();
                            ctx.recordErr(err);
                            return;
                        };
                        var w2_f = forwardQad(w2, ctx.allocator, act_f.out, n, lc.expert_hidden_dim, true) catch |err| {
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
                        const w1_f = forwardQad(w1, scratch_alloc, x_e, n, lat_d, false) catch |err| {
                            ctx.recordErr(err);
                            return;
                        };
                        const act_out = ops.clampedRelu2ForwardNoGrad(scratch_alloc, w1_f.out, lc.clamp_scale) catch |err| {
                            ctx.recordErr(err);
                            return;
                        };
                        const w2_f = forwardQad(w2, scratch_alloc, act_out, n, lc.expert_hidden_dim, false) catch |err| {
                            ctx.recordErr(err);
                            return;
                        };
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
        const cpu_n: usize = if (want_threads) @min(@as(usize, 48), std.Thread.getCpuCount() catch 4) else 1;
        const n_workers = @min(cpu_n, n_groups);
        var state = Worker{
            .allocator = allocator,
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
            const Wrap = struct {
                fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                    const w: *Worker = @ptrCast(@alignCast(raw));
                    w.run();
                }
            };
            qad_pool.parallelDispatch(n_workers, &state, Wrap.dispatch);
        }
        if (state.first_err) |err| return err;
        _ = c;
    }

    fn attnAllPlain8(self: *const Layer) bool {
        return switch (self.cfg.attn_kind) {
            .gdp => self.gdp_wq.?.isAllPlain8() and
                self.gdp_wk.?.isAllPlain8() and
                self.gdp_wv.?.isAllPlain8() and
                self.gdp_wo_gate.?.isAllPlain8() and
                self.gdp_wo.?.isAllPlain8(),
            .dsa => self.dsa_wq.?.isAllPlain8() and
                self.dsa_wk.?.isAllPlain8() and
                self.dsa_wv.?.isAllPlain8() and
                self.dsa_wo.?.isAllPlain8() and
                self.dsa_idx_wq_b.?.isAllPlain8() and
                self.dsa_idx_wk.?.isAllPlain8(),
            .none => true,
        };
    }

    pub fn backward(
        self: *const Layer,
        allocator: Allocator,
        cache: *const ForwardCache,
        grad_streams_out: []const f32,
        grads: *LayerGrads,
    ) ![]f32 {
        return (try self.backwardImpl(allocator, cache, grad_streams_out, grads, true)).?;
    }

    fn backwardImpl(
        self: *const Layer,
        allocator: Allocator,
        cache: *const ForwardCache,
        grad_streams_out: []const f32,
        grads: *LayerGrads,
        want_grad_x: bool,
    ) !?[]f32 {
        const c = self.cfg;
        const T = cache.tokens;
        if (grad_streams_out.len != T * c.wideDim()) return error.InvalidShape;

        const need_grad_streams = want_grad_x or !self.attnAllPlain8();
        const grad_streams: ?[]f32 = if (need_grad_streams) try allocator.dupe(f32, grad_streams_out) else null;
        errdefer if (grad_streams) |gs| allocator.free(gs);
        const grad_shortcut_streams: ?[]f32 = if (need_grad_streams and c.ffn_kind == .shortcut_moe)
            try allocator.alloc(f32, T * c.wideDim())
        else
            null;
        defer if (grad_shortcut_streams) |gss| allocator.free(gss);
        if (grad_shortcut_streams) |gss| @memset(gss, 0.0);

        // 1. FFN backward
        if (c.ffn_kind != .none) {
            const gs_slice = grad_streams orelse grad_streams_out;
            var fw_bw = try ops.wideResidualWriteBackward(allocator, &cache.ffn_write.?.cache, gs_slice);
            defer fw_bw.deinit();
            if (grad_streams) |gs| @memcpy(gs, fw_bw.grad_streams);
            const g_ffn_out = fw_bw.grad_update;

            const g_ffn_in: ?[]f32 = if (need_grad_streams) try allocator.alloc(f32, T * c.dim) else null;
            defer if (g_ffn_in) |gfi| allocator.free(gfi);
            if (g_ffn_in) |gfi| @memset(gfi, 0.0);

            switch (c.ffn_kind) {
                .dense => {
                    const dense_plain8 = self.dense_w1.?.isAllPlain8() and self.dense_w2.?.isAllPlain8();
                    if (need_grad_streams or !dense_plain8) {
                        const df = &cache.dense_ffn.?;
                        const g_act = try allocator.alloc(f32, T * c.hidden_dim);
                        defer allocator.free(g_act);
                        try backwardQad(&self.dense_w2.?, allocator, &df.w2_res, g_ffn_out, &grads.dense_w2.?, c.hidden_dim, g_act);
                        const g_w1_out = try ops.clampedRelu2Backward(allocator, &df.act_res.cache, g_act);
                        defer allocator.free(g_w1_out);
                        try backwardQad(&self.dense_w1.?, allocator, &df.w1_res, g_w1_out, &grads.dense_w1.?, c.dim, g_ffn_in);
                    }
                },
                .shortcut_moe => {
                    const sm = &cache.shortcut_moe.?;
                    const lat_d = c.expert_latent_dim;

                    // Shared branch: skip when both projections are frozen plain8 and upstream grad isn't needed.
                    const shared_plain8 = self.shared_w1.?.isAllPlain8() and self.shared_w2.?.isAllPlain8();
                    if (need_grad_streams or !shared_plain8) {
                        const g_sact = try allocator.alloc(f32, T * c.shared_hidden_dim);
                        defer allocator.free(g_sact);
                        try backwardQad(&self.shared_w2.?, allocator, &sm.shared_w2_res.?, g_ffn_out, &grads.shared_w2.?, c.shared_hidden_dim, g_sact);
                        const g_sw1 = try ops.clampedRelu2Backward(allocator, &sm.shared_act_res.?.cache, g_sact);
                        defer allocator.free(g_sw1);
                        try backwardQad(&self.shared_w1.?, allocator, &sm.shared_w1_res.?, g_sw1, &grads.shared_w1.?, c.dim, g_ffn_in);
                    }

                    // Routed branch: up_proj -> latent RMSNorm -> weighted sum -> experts -> down_proj + router
                    const g_lnorm = try allocator.alloc(f32, T * lat_d);
                    defer allocator.free(g_lnorm);
                    try backwardQad(&self.routed_up_proj.?, allocator, &sm.up_res, g_ffn_out, &grads.routed_up.?, lat_d, g_lnorm);

                    var lnorm_bw = try ops.rmsNormBackward(allocator, &sm.latent_norm_res.cache, g_lnorm);
                    defer lnorm_bw.deinit();
                    const g_lat = lnorm_bw.grad_x;

                    const need_g_down = need_grad_streams or !self.routed_down_proj.?.isAllPlain8();
                    const g_weights: ?[]f32 = if (need_g_down) try allocator.alloc(f32, T * c.top_k) else null;
                    defer if (g_weights) |gw| allocator.free(gw);
                    const g_slot_outs = try allocator.alloc(f32, T * c.top_k * lat_d);
                    defer allocator.free(g_slot_outs);

                    scatterSlotGrads(g_lat, sm.route_res.weights, sm.slot_outputs, g_slot_outs, g_weights, T, c.top_k, lat_d);

                    const g_down: ?[]f32 = if (need_g_down) try allocator.alloc(f32, T * lat_d) else null;
                    defer if (g_down) |gd| allocator.free(gd);
                    if (g_down) |gd| @memset(gd, 0.0);

                    try self.runExpertsBackward(allocator, sm, g_slot_outs, grads, g_down);

                    if (need_g_down) {
                        const g_shortcut_in: ?[]f32 = if (need_grad_streams) try allocator.alloc(f32, T * c.dim) else null;
                        defer if (g_shortcut_in) |gsi| allocator.free(gsi);
                        try backwardQad(&self.routed_down_proj.?, allocator, &sm.down_res.?, g_down.?, &grads.routed_down.?, c.dim, g_shortcut_in);

                        if (g_shortcut_in) |gsi| {
                            const g_rlogits = try ops.sigmoidTopkRouteBackward(allocator, &sm.route_res.cache, g_weights.?);
                            defer allocator.free(g_rlogits);
                            denseLinearGradXAdd(g_rlogits, self.router_gate_w, gsi, T, c.dim, c.num_experts);

                            var sn_bw = try ops.rmsNormBackward(allocator, &cache.shortcut_norm.?.cache, gsi);
                            defer sn_bw.deinit();
                            var sr_bw = try ops.wideResidualReadBackward(allocator, &cache.shortcut_read.?.cache, sn_bw.grad_x);
                            defer sr_bw.deinit();
                            @memcpy(grad_shortcut_streams.?, sr_bw.grad_streams);
                        }
                    }
                },
                .none => unreachable,
            }

            if (need_grad_streams) {
                var fn_bw = try ops.rmsNormBackward(allocator, &cache.ffn_norm.?.cache, g_ffn_in.?);
                defer fn_bw.deinit();
                var fr_bw = try ops.wideResidualReadBackward(allocator, &cache.ffn_read.?.cache, fn_bw.grad_x);
                defer fr_bw.deinit();
                addSliceInPlace(grad_streams.?, fr_bw.grad_streams);
            }
        }

        // 2. Attention backward (skipped entirely when !want_grad_x and all attn projections are frozen plain8).
        if (c.attn_kind != .none and need_grad_streams) {
            const gs = grad_streams.?;
            var aw_bw = try ops.wideResidualWriteBackward(allocator, &cache.attn_write.?.cache, gs);
            defer aw_bw.deinit();
            @memcpy(gs, aw_bw.grad_streams);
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
            addSliceInPlace(gs, ar_bw.grad_streams);
        }

        if (grad_shortcut_streams) |gss| {
            addSliceInPlace(grad_streams.?, gss);
        }
        return grad_streams;
    }

    fn runExpertsBackward(
        self: *const Layer,
        allocator: Allocator,
        sm: *const ShortcutMoeCache,
        g_slot_outs: []const f32,
        grads: *LayerGrads,
        g_down: ?[]f32,
    ) !void {
        return self.runExpertsBackwardSlices(allocator, sm.routing.items, sm.expert_caches, g_slot_outs, grads, g_down);
    }

    fn runExpertsBackwardSlices(
        self: *const Layer,
        allocator: Allocator,
        routing_items: []const ExpertAssignment,
        expert_caches: []const ExpertStepCache,
        g_slot_outs: []const f32,
        grads: *LayerGrads,
        g_down: ?[]f32,
    ) !void {
        const c = self.cfg;
        const lat_d = c.expert_latent_dim;
        const n_groups = expert_caches.len;
        if (n_groups == 0) return;

        // Per-group input grad buffer so workers never collide on g_down.
        const total_items = routing_items.len;
        const slot_g_in: ?[]f32 = if (g_down != null) try allocator.alloc(f32, total_items * lat_d) else null;
        defer if (slot_g_in) |sgi| allocator.free(sgi);

        const Worker = struct {
            allocator: Allocator,
            layer: *const Layer,
            routing_items: []const ExpertAssignment,
            expert_caches: []const ExpertStepCache,
            g_slot_outs: []const f32,
            grads: *LayerGrads,
            slot_g_in: ?[]f32,
            next_group: std.atomic.Value(usize),
            first_err: ?anyerror = null,
            err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

            fn run(ctx: *@This()) void {
                const lc = ctx.layer.cfg;
                const ld = lc.expert_latent_dim;
                var scratch = std.heap.ArenaAllocator.init(ctx.allocator);
                defer scratch.deinit();
                const scratch_alloc = scratch.allocator();

                while (true) {
                    const gi = ctx.next_group.fetchAdd(1, .monotonic);
                    if (gi >= ctx.expert_caches.len) break;
                    _ = scratch.reset(.retain_capacity);
                    const ec = &ctx.expert_caches[gi];
                    const n = ec.count;
                    const g_out_e = scratch_alloc.alloc(f32, n * ld) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    for (0..n) |j| {
                        const it = ctx.routing_items[ec.start + j];
                        @memcpy(g_out_e[j * ld ..][0..ld], ctx.g_slot_outs[(it.tok * lc.top_k + it.slot) * ld ..][0..ld]);
                    }
                    const g_act = scratch_alloc.alloc(f32, n * lc.expert_hidden_dim) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };

                    const w1 = &ctx.layer.experts_w1[ec.expert];
                    const w2 = &ctx.layer.experts_w2[ec.expert];
                    const eg = &ctx.grads.experts[ec.expert];
                    backwardQad(w2, scratch_alloc, &ec.w2_res, g_out_e, &eg.w2, lc.expert_hidden_dim, g_act) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    const g_w1_out = ops.clampedRelu2Backward(scratch_alloc, &ec.act_res.cache, g_act) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    const gx_e: ?[]f32 = if (ctx.slot_g_in) |sgi| sgi[ec.start * ld ..][0 .. n * ld] else null;
                    backwardQad(w1, scratch_alloc, &ec.w1_res, g_w1_out, &eg.w1, ld, gx_e) catch |err| {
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
        const cpu_n: usize = if (want_threads) @min(@as(usize, 48), std.Thread.getCpuCount() catch 4) else 1;
        const n_workers = @min(cpu_n, n_groups);
        var state = Worker{
            .allocator = allocator,
            .layer = self,
            .routing_items = routing_items,
            .expert_caches = expert_caches,
            .g_slot_outs = g_slot_outs,
            .grads = grads,
            .slot_g_in = slot_g_in,
            .next_group = std.atomic.Value(usize).init(0),
        };
        if (n_workers <= 1) {
            state.run();
        } else {
            const Wrap = struct {
                fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                    const w: *Worker = @ptrCast(@alignCast(raw));
                    w.run();
                }
            };
            qad_pool.parallelDispatch(n_workers, &state, Wrap.dispatch);
        }
        if (state.first_err) |err| return err;

        if (g_down) |gd| {
            const sgi = slot_g_in.?;
            for (routing_items, 0..) |it, idx| {
                const dst = gd[it.tok * lat_d ..][0..lat_d];
                const src = sgi[idx * lat_d ..][0..lat_d];
                for (0..lat_d) |d| dst[d] += src[d];
            }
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
        return self.lossAndBackwardBatch(allocator, streams, target_streams, 1, tokens, loss_scale, grads);
    }

    pub fn lossAndBackwardBatch(
        self: *const Layer,
        allocator: Allocator,
        streams: []const f32,
        target_streams: []const f32,
        batch_seqs: usize,
        seq_len: usize,
        loss_scale: f32,
        grads: *LayerGrads,
    ) !f32 {
        if (batch_seqs == 0 or seq_len == 0) return error.InvalidShape;
        const wdim = self.cfg.wideDim();
        if (batch_seqs > 1 and !self.attnAllPlain8()) {
            const seq_elems = seq_len * wdim;
            const per_seq_scale = loss_scale / @as(f32, @floatFromInt(batch_seqs));
            var mse_sum: f64 = 0.0;
            for (0..batch_seqs) |b| {
                const s_slice = streams[b * seq_elems ..][0..seq_elems];
                const t_slice = target_streams[b * seq_elems ..][0..seq_elems];
                const m = try self.lossAndBackwardBatch(allocator, s_slice, t_slice, 1, seq_len, per_seq_scale, grads);
                mse_sum += @as(f64, m);
            }
            return @floatCast(mse_sum / @as(f64, @floatFromInt(batch_seqs)));
        }

        var fwd = try self.forwardBatchImpl(allocator, streams, batch_seqs, seq_len, false, true);
        defer fwd.deinit();
        const mse = try qad.mseLoss(fwd.out, target_streams);
        const grad_out = try allocator.alloc(f32, fwd.out.len);
        defer allocator.free(grad_out);
        try qad.mseLossGrad(fwd.out, target_streams, loss_scale, grad_out);
        if (try self.backwardImpl(allocator, &fwd.cache.?, grad_out, grads, false)) |gs| {
            allocator.free(gs);
        }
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

    pub fn sharedAllPlain8(self: *const Layer) bool {
        if (self.cfg.ffn_kind != .shortcut_moe) return false;
        return self.shared_w1.?.isAllPlain8() and self.shared_w2.?.isAllPlain8();
    }

    pub fn canUseFrozenPrefixMoe(self: *const Layer) bool {
        if (self.cfg.ffn_kind != .shortcut_moe) return false;
        if (!self.attnAllPlain8()) return false;
        if (!self.routed_down_proj.?.isAllPlain8() or !self.routed_up_proj.?.isAllPlain8()) return false;
        return true;
    }

    pub fn ffnWriteWeights(self: *const Layer, out_w: []f32) f64 {
        const S = self.cfg.num_residuals;
        std.debug.assert(out_w.len == S);
        var w2: f64 = 0.0;
        for (0..S) |s| {
            const z: f64 = @floatCast(self.ffn_write_logit[s]);
            const sig = 1.0 / (1.0 + @exp(-z));
            const wf = 2.0 * sig;
            out_w[s] = @floatCast(wf);
            w2 += wf * wf;
        }
        return w2;
    }

    pub fn applyRoutedAddToBaseStreams(
        base_streams: []f32,
        routed_out: []const f32,
        w_fac: []const f32,
        tokens: usize,
        num_residuals: usize,
        dim: usize,
    ) void {
        const total = tokens * num_residuals * dim;
        const Worker = struct {
            base: []f32,
            routed: []const f32,
            w: []const f32,
            tokens: usize,
            num_residuals: usize,
            dim: usize,

            fn dispatch(raw: *anyopaque, wi: usize, n_w: usize) void {
                const st: *@This() = @ptrCast(@alignCast(raw));
                const chunk = (st.tokens + n_w - 1) / n_w;
                const t0 = wi * chunk;
                if (t0 >= st.tokens) return;
                const t1 = @min(st.tokens, t0 + chunk);
                const V8 = @Vector(8, f32);
                for (t0..t1) |t| {
                    const r_row = st.routed[t * st.dim ..][0..st.dim];
                    for (0..st.num_residuals) |s| {
                        const wf: f32 = st.w[s];
                        const wv: V8 = @splat(wf);
                        const dst = st.base[(t * st.num_residuals + s) * st.dim ..][0..st.dim];
                        var d: usize = 0;
                        while (d + 8 <= st.dim) : (d += 8) {
                            const bv: V8 = dst[d..][0..8].*;
                            const rv: V8 = r_row[d..][0..8].*;
                            dst[d..][0..8].* = bv + wv * rv;
                        }
                        while (d < st.dim) : (d += 1) dst[d] += wf * r_row[d];
                    }
                }
            }
        };
        var st = Worker{
            .base = base_streams,
            .routed = routed_out,
            .w = w_fac,
            .tokens = tokens,
            .num_residuals = num_residuals,
            .dim = dim,
        };
        if (total < 1_048_576 or tokens < 16) {
            Worker.dispatch(&st, 0, 1);
            return;
        }
        const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
        const nw = @min(cpu_n, tokens / 4);
        if (nw <= 1) {
            Worker.dispatch(&st, 0, 1);
        } else {
            qad_pool.parallelDispatch(nw, &st, Worker.dispatch);
        }
    }

    pub fn computeCollapsedTargets(
        base_streams: []const f32,
        target_streams: []const f32,
        w_fac: []const f32,
        w2_sum: f64,
        y_star_dst: []f32,
        seq_len: usize,
        num_residuals: usize,
        dim: usize,
    ) f64 {
        const wdim = num_residuals * dim;
        const inv_w2: f64 = if (w2_sum > 0.0) 1.0 / w2_sum else 0.0;
        var c_sum: f64 = 0.0;
        for (0..seq_len) |t| {
            const b_tok = base_streams[t * wdim ..][0..wdim];
            const tgt_tok = target_streams[t * wdim ..][0..wdim];
            const ys_tok = y_star_dst[t * dim ..][0..dim];
            for (0..dim) |d| {
                var sum_d2: f64 = 0.0;
                var sum_wd: f64 = 0.0;
                for (0..num_residuals) |s| {
                    const delta: f64 = @as(f64, b_tok[s * dim + d]) - @as(f64, tgt_tok[s * dim + d]);
                    sum_d2 += delta * delta;
                    sum_wd += @as(f64, w_fac[s]) * delta;
                }
                const ys: f64 = -sum_wd * inv_w2;
                ys_tok[d] = @floatCast(ys);
                c_sum += sum_d2 - w2_sum * ys * ys;
            }
        }
        return c_sum / @as(f64, @floatFromInt(seq_len * wdim));
    }

    fn forwardAttnPhaseNoGrad(
        self: *const Layer,
        allocator: Allocator,
        cur_streams_ptr: *[]f32,
        batch_seqs: usize,
        seq_len: usize,
    ) !void {
        const c = self.cfg;
        if (c.attn_kind == .none) return;
        const tokens = batch_seqs * seq_len;
        const ar_ng = try ops.wideResidualReadForwardNoGrad(allocator, cur_streams_ptr.*, self.attn_read_logit, tokens, c.num_residuals, c.dim);
        defer allocator.free(ar_ng);
        var an = try ops.rmsNormForward(allocator, ar_ng, self.attn_norm_w, tokens, c.dim, c.norm_eps);
        defer an.deinit();
        const attn_in = an.out;

        var attn_out_owned: ?[]f32 = null;
        defer if (attn_out_owned) |s| allocator.free(s);

        switch (c.attn_kind) {
            .gdp => {
                const wq_f = try forwardQad(&self.gdp_wq.?, allocator, attn_in, tokens, c.dim, false);
                defer allocator.free(wq_f.out);
                const wk_f = try forwardQad(&self.gdp_wk.?, allocator, attn_in, tokens, c.dim, false);
                defer allocator.free(wk_f.out);
                const wv_f = try forwardQad(&self.gdp_wv.?, allocator, attn_in, tokens, c.dim, false);
                defer allocator.free(wv_f.out);
                const wg_f = try forwardQad(&self.gdp_wo_gate.?, allocator, attn_in, tokens, c.dim, false);
                defer allocator.free(wg_f.out);
                const a_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads);
                defer allocator.free(a_raw);
                denseLinearNoAlloc(attn_in, self.gdp_w_decay, a_raw, tokens, c.dim, c.gdp_n_v_heads);
                const b_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads * c.gdp_num_householder);
                defer allocator.free(b_raw);
                denseLinearNoAlloc(attn_in, self.gdp_w_beta, b_raw, tokens, c.dim, c.gdp_n_v_heads * c.gdp_num_householder);

                const gdp_out = try runGdpBatch(
                    c,
                    allocator,
                    wq_f.out,
                    wk_f.out,
                    wv_f.out,
                    wg_f.out,
                    a_raw,
                    b_raw,
                    self.gdp_q_conv1d,
                    self.gdp_k_conv1d,
                    self.gdp_v_conv1d,
                    self.gdp_a_log,
                    self.gdp_dt_bias,
                    self.gdp_o_norm_w,
                    batch_seqs,
                    seq_len,
                );
                defer allocator.free(gdp_out);
                const wo_f = try forwardQad(&self.gdp_wo.?, allocator, gdp_out, tokens, c.gdpVoDim(), false);
                attn_out_owned = wo_f.out;
            },
            .dsa => {
                const wq_f = try forwardQad(&self.dsa_wq.?, allocator, attn_in, tokens, c.dim, false);
                defer allocator.free(wq_f.out);
                const wk_f = try forwardQad(&self.dsa_wk.?, allocator, attn_in, tokens, c.dim, false);
                defer allocator.free(wk_f.out);
                const wv_f = try forwardQad(&self.dsa_wv.?, allocator, attn_in, tokens, c.dim, false);
                defer allocator.free(wv_f.out);

                var idx_q_buf: ?[]f32 = null;
                defer if (idx_q_buf) |s| allocator.free(s);
                var idx_k_ln: ?ops.LayerNormForward = null;
                defer if (idx_k_ln) |*x| x.deinit();
                var idx_w_buf: ?[]f32 = null;
                defer if (idx_w_buf) |s| allocator.free(s);

                if (seq_len > c.dsa_idx_topk) {
                    var qin_ln = try ops.layerNormForward(allocator, attn_in, self.dsa_idx_q_input_norm_w, self.dsa_idx_q_input_norm_b, tokens, c.dim, c.dsa_idx_norm_eps);
                    defer qin_ln.deinit();
                    const iq = try forwardQad(&self.dsa_idx_wq_b.?, allocator, qin_ln.out, tokens, c.dim, false);
                    idx_q_buf = iq.out;
                    const ik_raw = try forwardQad(&self.dsa_idx_wk.?, allocator, attn_in, tokens, c.dim, false);
                    defer allocator.free(ik_raw.out);
                    idx_k_ln = try ops.layerNormForward(allocator, ik_raw.out, self.dsa_idx_k_norm_w, self.dsa_idx_k_norm_b, tokens, c.dsa_idx_head_dim, c.dsa_idx_norm_eps);
                    const iw = try allocator.alloc(f32, tokens * c.dsa_idx_n_heads);
                    denseLinearNoAlloc(attn_in, self.dsa_idx_weights_proj, iw, tokens, c.dim, c.dsa_idx_n_heads);
                    idx_w_buf = iw;
                }

                const mqa_out = try runDsaBatch(
                    c,
                    allocator,
                    wq_f.out,
                    wk_f.out,
                    wv_f.out,
                    idx_q_buf,
                    if (idx_k_ln) |*kl| kl.out else null,
                    idx_w_buf,
                    batch_seqs,
                    seq_len,
                );
                defer allocator.free(mqa_out);
                const wo_f = try forwardQad(&self.dsa_wo.?, allocator, mqa_out, tokens, c.dsaQDim(), false);
                attn_out_owned = wo_f.out;
            },
            .none => unreachable,
        }

        const next_streams = try ops.wideResidualWriteForwardNoGrad(
            allocator,
            cur_streams_ptr.*,
            attn_out_owned.?,
            self.attn_write_logit,
            self.attn_retention_logit,
            tokens,
            c.num_residuals,
            c.dim,
            c.max_forget,
        );
        allocator.free(cur_streams_ptr.*);
        cur_streams_ptr.* = next_streams;
    }

    pub fn forwardFrozenPrefixBatch(
        self: *const Layer,
        allocator: Allocator,
        streams_in: []const f32,
        batch_seqs: usize,
        seq_len: usize,
        down_out_dst: []f32,
        route_ids_dst: []u32,
        route_weights_dst: []f32,
        base_streams_dst: ?[]f32,
    ) !void {
        return self.forwardFrozenPrefixBatchEx(
            allocator,
            streams_in,
            batch_seqs,
            seq_len,
            down_out_dst,
            route_ids_dst,
            route_weights_dst,
            base_streams_dst,
            null,
        );
    }

    /// Computes the frozen pre-FFN prefix once per calibration window. When `ffn_in_dst` is
    /// provided (trainable `shared_experts`), `ffn_in_dst` stores `rmsNorm(wideResidualRead(post_attn))`
    /// and `base_streams_dst` stores `wideResidualWrite(post_attn, 0)` so `shared_out + routed_out`
    /// can both be trained and collapsed via the exact same affine `w_fac` target identity.
    pub fn forwardFrozenPrefixBatchEx(
        self: *const Layer,
        allocator: Allocator,
        streams_in: []const f32,
        batch_seqs: usize,
        seq_len: usize,
        down_out_dst: []f32,
        route_ids_dst: []u32,
        route_weights_dst: []f32,
        base_streams_dst: ?[]f32,
        ffn_in_dst: ?[]f32,
    ) !void {
        const c = self.cfg;
        if (c.ffn_kind != .shortcut_moe) return error.InvalidConfig;
        const tokens = batch_seqs * seq_len;
        if (streams_in.len != tokens * c.wideDim() or
            down_out_dst.len != tokens * c.expert_latent_dim or
            route_ids_dst.len != tokens * c.top_k or
            route_weights_dst.len != tokens * c.top_k)
        {
            return error.InvalidShape;
        }
        if (base_streams_dst) |bsd| {
            if (bsd.len != tokens * c.wideDim()) return error.InvalidShape;
        }
        if (ffn_in_dst) |fid| {
            if (fid.len != tokens * c.dim) return error.InvalidShape;
        }

        // 1. Pre-mixer shortcut read (from initial streams_in!)
        const shortcut_in = blk: {
            const sr_out = try ops.wideResidualReadForwardNoGrad(allocator, streams_in, self.shortcut_read_logit, tokens, c.num_residuals, c.dim);
            defer allocator.free(sr_out);
            var sn = try ops.rmsNormForward(allocator, sr_out, self.shortcut_pre_norm_w, tokens, c.dim, c.norm_eps);
            defer sn.deinit();
            break :blk try allocator.dupe(f32, sn.out);
        };
        defer allocator.free(shortcut_in);

        // 2. Frozen attention -> post_attn streams
        var post_attn = try allocator.dupe(f32, streams_in);
        defer allocator.free(post_attn);
        try self.forwardAttnPhaseNoGrad(allocator, &post_attn, batch_seqs, seq_len);

        // 3. Frozen FFN norm + optional frozen shared branch -> ffn_in / base_streams
        if (base_streams_dst != null or ffn_in_dst != null) {
            const fr_out = try ops.wideResidualReadForwardNoGrad(allocator, post_attn, self.ffn_read_logit, tokens, c.num_residuals, c.dim);
            defer allocator.free(fr_out);
            var fn_res = try ops.rmsNormForward(allocator, fr_out, self.ffn_norm_w, tokens, c.dim, c.norm_eps);
            defer fn_res.deinit();

            if (ffn_in_dst) |fid| {
                @memcpy(fid, fn_res.out);
                if (base_streams_dst) |bsd| {
                    const ffn_zeros = try allocator.alloc(f32, tokens * c.dim);
                    defer allocator.free(ffn_zeros);
                    @memset(ffn_zeros, 0.0);
                    const next_streams = try ops.wideResidualWriteForwardNoGrad(
                        allocator,
                        post_attn,
                        ffn_zeros,
                        self.ffn_write_logit,
                        self.ffn_retention_logit,
                        tokens,
                        c.num_residuals,
                        c.dim,
                        c.max_forget,
                    );
                    defer allocator.free(next_streams);
                    @memcpy(bsd, next_streams);
                }
            } else if (base_streams_dst) |bsd| {
                const sw1_f = try forwardQad(&self.shared_w1.?, allocator, fn_res.out, tokens, c.dim, false);
                defer allocator.free(sw1_f.out);
                const sact_out = try ops.clampedRelu2ForwardNoGrad(allocator, sw1_f.out, c.clamp_scale);
                defer allocator.free(sact_out);
                const sw2_f = try forwardQad(&self.shared_w2.?, allocator, sact_out, tokens, c.shared_hidden_dim, false);
                defer allocator.free(sw2_f.out);

                const next_streams = try ops.wideResidualWriteForwardNoGrad(
                    allocator,
                    post_attn,
                    sw2_f.out,
                    self.ffn_write_logit,
                    self.ffn_retention_logit,
                    tokens,
                    c.num_residuals,
                    c.dim,
                    c.max_forget,
                );
                defer allocator.free(next_streams);
                @memcpy(bsd, next_streams);
            }
        }

        // 4. Frozen router -> route_ids, route_weights
        const r_logits = try allocator.alloc(f32, tokens * c.num_experts);
        defer allocator.free(r_logits);
        denseLinearNoAlloc(shortcut_in, self.router_gate_w, r_logits, tokens, c.dim, c.num_experts);
        var route_f = try ops.sigmoidTopkRouteForward(allocator, r_logits, self.router_biases, tokens, c.num_experts, c.top_k, c.routed_scale);
        defer route_f.deinit();
        @memcpy(route_ids_dst, route_f.ids);
        @memcpy(route_weights_dst, route_f.weights);

        // 5. Frozen routed_down_proj -> down_out
        const down_f = try forwardQad(&self.routed_down_proj.?, allocator, shortcut_in, tokens, c.dim, false);
        defer allocator.free(down_f.out);
        @memcpy(down_out_dst, down_f.out);
    }

    pub fn canUseGpuMoeBatch(self: *const Layer) bool {
        if (!accel.moeGpuAvailable()) return false;
        const c = self.cfg;
        if (c.ffn_kind != .shortcut_moe) return false;
        if (c.expert_latent_dim == 0 or c.expert_hidden_dim == 0) return false;
        if (c.expert_latent_dim % 128 != 0 or c.expert_hidden_dim % 128 != 0) return false;
        for (self.experts_w1, self.experts_w2) |*w1, *w2| {
            if (w1.rot_in != 128 or w1.rot_out != 1 or !w1.outer_svh or w1.idx6_u8 != null) return false;
            if (w2.rot_in != 128 or w2.rot_out != 1 or !w2.outer_svh or w2.idx6_u8 != null) return false;
            if (w1.cols != c.expert_latent_dim or w1.rows != c.expert_hidden_dim) return false;
            if (w2.cols != c.expert_hidden_dim or w2.rows != c.expert_latent_dim) return false;
            const gw1 = w1.gpu_weight orelse return false;
            const gw2 = w2.gpu_weight orelse return false;
            const s1 = accel.gpuWeightSlotIdx(gw1) orelse return false;
            const s2 = accel.gpuWeightSlotIdx(gw2) orelse return false;
            if (s1 != s2 or s1 >= MAX_GPU_MOE_BUCKETS) return false;
            if (accel.gpuWeightVa(gw1) == null or accel.gpuWeightVa(gw2) == null) return false;
        }
        return true;
    }

    fn runExpertsForwardGpuBuckets(
        self: *const Layer,
        allocator: Allocator,
        down_out: []const f32,
        routing: *const GroupedRouting,
        slot_outputs: []f32,
        want_grad: bool,
    ) !GpuMoeForwardState {
        const c = self.cfg;
        const lat_d = c.expert_latent_dim;
        const hid_d = c.expert_hidden_dim;

        var slot_exp_counts: [MAX_GPU_MOE_BUCKETS]usize = @splat(0);
        var slot_row_counts: [MAX_GPU_MOE_BUCKETS]usize = @splat(0);
        for (routing.groups) |grp| {
            const s = accel.gpuWeightSlotIdx(self.experts_w1[grp.expert].gpu_weight.?).?;
            slot_exp_counts[s] += 1;
            slot_row_counts[s] += grp.count;
        }

        var n_active: usize = 0;
        var slot_to_bucket: [MAX_GPU_MOE_BUCKETS]usize = @splat(MAX_GPU_MOE_BUCKETS);
        for (0..MAX_GPU_MOE_BUCKETS) |s| {
            if (slot_exp_counts[s] > 0) {
                slot_to_bucket[s] = n_active;
                n_active += 1;
            }
        }

        const buckets = try allocator.alloc(GpuMoeBucket, n_active);
        var built_buckets: usize = 0;
        errdefer {
            for (buckets[0..built_buckets]) |b| {
                allocator.free(b.expert_indices);
                allocator.free(b.descs);
                allocator.free(b.item_slots);
            }
            allocator.free(buckets);
        }

        for (0..MAX_GPU_MOE_BUCKETS) |s| {
            if (slot_exp_counts[s] == 0) continue;
            const bi = built_buckets;
            const ne = slot_exp_counts[s];
            const nr = slot_row_counts[s];
            const expert_indices = try allocator.alloc(usize, ne);
            errdefer allocator.free(expert_indices);
            const descs = try allocator.alloc(accel.MoeExpertGpuDesc, ne);
            errdefer allocator.free(descs);
            const item_slots = try allocator.alloc(usize, nr);
            buckets[bi] = .{
                .slot_idx = s,
                .expert_indices = expert_indices,
                .descs = descs,
                .item_slots = item_slots,
            };
            built_buckets += 1;
        }

        const PackBufs = struct {
            x1_in: []f32,
            eff1: []f32,
            eff2: []f32,
            row_expert: []u32,
            row_offsets: []u32,
            y2_out: []f32,
            exp_cursor: usize = 0,
            row_cursor: usize = 0,
        };
        const packs = try allocator.alloc(PackBufs, n_active);
        var built_packs: usize = 0;
        defer {
            for (packs[0..built_packs]) |p| {
                allocator.free(p.x1_in);
                allocator.free(p.eff1);
                allocator.free(p.eff2);
                allocator.free(p.row_expert);
                allocator.free(p.row_offsets);
                allocator.free(p.y2_out);
            }
            allocator.free(packs);
        }
        for (0..n_active) |bi| {
            const ne = buckets[bi].descs.len;
            const nr = buckets[bi].item_slots.len;
            const x1_in = try allocator.alloc(f32, nr * lat_d);
            errdefer allocator.free(x1_in);
            const eff1 = try allocator.alloc(f32, ne * hid_d);
            errdefer allocator.free(eff1);
            const eff2 = try allocator.alloc(f32, ne * lat_d);
            errdefer allocator.free(eff2);
            const row_expert = try allocator.alloc(u32, nr);
            errdefer allocator.free(row_expert);
            const row_offsets = try allocator.alloc(u32, ne + 1);
            errdefer allocator.free(row_offsets);
            const y2_out = try allocator.alloc(f32, nr * lat_d);
            packs[bi] = .{
                .x1_in = x1_in,
                .eff1 = eff1,
                .eff2 = eff2,
                .row_expert = row_expert,
                .row_offsets = row_offsets,
                .y2_out = y2_out,
            };
            built_packs += 1;
        }

        for (routing.groups) |grp| {
            const e = grp.expert;
            const w1 = &self.experts_w1[e];
            const w2 = &self.experts_w2[e];
            const bi = slot_to_bucket[accel.gpuWeightSlotIdx(w1.gpu_weight.?).?];
            const b = &buckets[bi];
            const p = &packs[bi];
            const le = p.exp_cursor;
            const r0 = p.row_cursor;
            p.row_offsets[le] = @intCast(r0);
            b.expert_indices[le] = e;
            b.descs[le] = .{
                .w1_va = accel.gpuWeightVa(w1.gpu_weight.?).?,
                .w2_va = accel.gpuWeightVa(w2.gpu_weight.?).?,
                .row_start = @intCast(r0),
                .row_count = @intCast(grp.count),
                .w1_col_seed = w1.col_seed,
                .w1_col_off = w1.col_off,
                .w2_col_seed = w2.col_seed,
                .w2_col_off = w2.col_off,
                .w1_rfs_a = @floatCast(w1.rfs_a),
                .w2_rfs_a = @floatCast(w2.rfs_a),
            };
            for (0..hid_d) |col| {
                p.eff1[le * hid_d + col] = w1.row_scale[col] * w1.scale_mult[col];
            }
            for (0..lat_d) |col| {
                p.eff2[le * lat_d + col] = w2.row_scale[col] * w2.scale_mult[col];
            }
            for (0..grp.count) |j| {
                const it = routing.items[grp.start + j];
                const rr = r0 + j;
                p.row_expert[rr] = @intCast(le);
                b.item_slots[rr] = it.tok * c.top_k + it.slot;
                @memcpy(p.x1_in[rr * lat_d ..][0..lat_d], down_outSlice(down_out, it.tok, lat_d));
            }
            p.exp_cursor += 1;
            p.row_cursor += grp.count;
        }
        for (0..n_active) |bi| {
            packs[bi].row_offsets[packs[bi].exp_cursor] = @intCast(packs[bi].row_cursor);
        }

        const Worker = struct {
            buckets: []GpuMoeBucket,
            packs: []PackBufs,
            slot_outputs: []f32,
            lat_d: usize,
            hid_d: usize,
            clamp_scale: f32,
            want_grad: bool,
            first_err: ?anyerror = null,
            err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

            fn run(ctx: *@This(), wi: usize, _: usize) void {
                const b = &ctx.buckets[wi];
                const p = &ctx.packs[wi];
                const nr = b.item_slots.len;
                b.token = accel.moeGpuForwardBatch(
                    b.slot_idx,
                    p.x1_in,
                    p.eff1,
                    p.eff2,
                    p.row_expert,
                    p.row_offsets,
                    b.descs,
                    nr,
                    ctx.lat_d,
                    ctx.hid_d,
                    ctx.clamp_scale,
                    ctx.want_grad,
                    p.y2_out,
                ) catch |err| {
                    while (ctx.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
                    defer ctx.err_lock.store(0, .release);
                    if (ctx.first_err == null) ctx.first_err = err;
                    return;
                };
                for (0..nr) |rr| {
                    const dst = ctx.slot_outputs[b.item_slots[rr] * ctx.lat_d ..][0..ctx.lat_d];
                    @memcpy(dst, p.y2_out[rr * ctx.lat_d ..][0..ctx.lat_d]);
                }
            }
        };

        var st = Worker{
            .buckets = buckets,
            .packs = packs,
            .slot_outputs = slot_outputs,
            .lat_d = lat_d,
            .hid_d = hid_d,
            .clamp_scale = c.clamp_scale,
            .want_grad = want_grad,
        };
        if (n_active == 1) {
            Worker.run(&st, 0, 1);
        } else if (n_active > 1) {
            const Wrap = struct {
                fn dispatch(raw: *anyopaque, wi: usize, nw: usize) void {
                    const s: *Worker = @ptrCast(@alignCast(raw));
                    s.run(wi, nw);
                }
            };
            qad_pool.parallelDispatch(n_active, &st, Wrap.dispatch);
        }
        if (st.first_err) |err| return err;
        return .{ .allocator = allocator, .buckets = buckets };
    }

    fn runExpertsBackwardGpuBuckets(
        self: *const Layer,
        allocator: Allocator,
        gpu_state: *const GpuMoeForwardState,
        g_slot_outs: []const f32,
        grads: *LayerGrads,
    ) !void {
        const c = self.cfg;
        const lat_d = c.expert_latent_dim;
        const hid_d = c.expert_hidden_dim;
        const n_active = gpu_state.buckets.len;
        if (n_active == 0) return;

        const Worker = struct {
            layer: *const Layer,
            allocator: Allocator,
            buckets: []const GpuMoeBucket,
            g_slot_outs: []const f32,
            grads: *LayerGrads,
            lat_d: usize,
            hid_d: usize,
            first_err: ?anyerror = null,
            err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),

            fn recordErr(ctx: *@This(), err: anyerror) void {
                while (ctx.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
                defer ctx.err_lock.store(0, .release);
                if (ctx.first_err == null) ctx.first_err = err;
            }

            fn run(ctx: *@This(), wi: usize, _: usize) void {
                const b = &ctx.buckets[wi];
                const ne = b.descs.len;
                const nr = b.item_slots.len;
                const grad_y2 = ctx.allocator.alloc(f32, nr * ctx.lat_d) catch |err| {
                    ctx.recordErr(err);
                    return;
                };
                defer ctx.allocator.free(grad_y2);
                const grad_eff1 = ctx.allocator.alloc(f32, ne * ctx.hid_d) catch |err| {
                    ctx.recordErr(err);
                    return;
                };
                defer ctx.allocator.free(grad_eff1);
                const grad_eff2 = ctx.allocator.alloc(f32, ne * ctx.lat_d) catch |err| {
                    ctx.recordErr(err);
                    return;
                };
                defer ctx.allocator.free(grad_eff2);

                for (0..nr) |rr| {
                    const src = ctx.g_slot_outs[b.item_slots[rr] * ctx.lat_d ..][0..ctx.lat_d];
                    @memcpy(grad_y2[rr * ctx.lat_d ..][0..ctx.lat_d], src);
                }
                accel.moeGpuBackwardBatch(b.token, b.descs, grad_y2, grad_eff1, grad_eff2) catch |err| {
                    ctx.recordErr(err);
                    return;
                };
                for (b.expert_indices, 0..) |e, le| {
                    const w1 = &ctx.layer.experts_w1[e];
                    const w2 = &ctx.layer.experts_w2[e];
                    const eg = &ctx.grads.experts[e];
                    for (0..ctx.hid_d) |col| {
                        eg.w1.scale_mult[col] += grad_eff1[le * ctx.hid_d + col] * w1.row_scale[col];
                    }
                    for (0..ctx.lat_d) |col| {
                        eg.w2.scale_mult[col] += grad_eff2[le * ctx.lat_d + col] * w2.row_scale[col];
                    }
                }
            }
        };

        var st = Worker{
            .layer = self,
            .allocator = allocator,
            .buckets = gpu_state.buckets,
            .g_slot_outs = g_slot_outs,
            .grads = grads,
            .lat_d = lat_d,
            .hid_d = hid_d,
        };
        if (n_active == 1) {
            Worker.run(&st, 0, 1);
        } else {
            const Wrap = struct {
                fn dispatch(raw: *anyopaque, wi: usize, nw: usize) void {
                    const s: *Worker = @ptrCast(@alignCast(raw));
                    s.run(wi, nw);
                }
            };
            qad_pool.parallelDispatch(n_active, &st, Wrap.dispatch);
        }
        if (st.first_err) |err| return err;
    }

    pub fn forwardRoutedOnlyBatch(
        self: *const Layer,
        allocator: Allocator,
        down_out: []const f32,
        route_ids: []const u32,
        route_weights: []const f32,
        tokens: usize,
        want_grad: bool,
    ) !RoutedForwardResult {
        return self.forwardFfnFrozenBatch(allocator, null, down_out, route_ids, route_weights, tokens, want_grad);
    }

    pub fn forwardFfnFrozenBatch(
        self: *const Layer,
        allocator: Allocator,
        ffn_in: ?[]const f32,
        down_out: []const f32,
        route_ids: []const u32,
        route_weights: []const f32,
        tokens: usize,
        want_grad: bool,
    ) !RoutedForwardResult {
        const c = self.cfg;
        if (c.ffn_kind != .shortcut_moe or tokens == 0) return error.InvalidShape;
        const latent_dim = c.expert_latent_dim;
        if (down_out.len != tokens * latent_dim or
            route_ids.len != tokens * c.top_k or
            route_weights.len != tokens * c.top_k)
        {
            return error.InvalidShape;
        }
        if (ffn_in) |fi| {
            if (fi.len != tokens * c.dim) return error.InvalidShape;
        }

        var routing = try GroupedRouting.build(allocator, route_ids, tokens, c.top_k);
        errdefer routing.deinit();

        const slot_outputs = try allocator.alloc(f32, tokens * c.top_k * latent_dim);
        errdefer allocator.free(slot_outputs);

        const use_gpu = self.canUseGpuMoeBatch();
        var gpu_state: ?GpuMoeForwardState = null;
        errdefer if (gpu_state) |*gs| gs.deinit();
        const exp_caches: ?[]ExpertStepCache = if (!use_gpu and want_grad)
            try allocator.alloc(ExpertStepCache, routing.groups.len)
        else
            null;
        errdefer if (exp_caches) |ec| allocator.free(ec);

        if (use_gpu) {
            var gs = try self.runExpertsForwardGpuBuckets(allocator, down_out, &routing, slot_outputs, want_grad);
            if (want_grad) {
                gpu_state = gs;
            } else {
                gs.deinit();
            }
        } else {
            try self.runExpertsForward(allocator, down_out, &routing, slot_outputs, exp_caches);
        }

        const routed_lat = try allocator.alloc(f32, tokens * latent_dim);
        defer allocator.free(routed_lat);
        weightedSumSlots(slot_outputs, route_weights, routed_lat, tokens, c.top_k, latent_dim);

        var lnorm = try ops.rmsNormForward(allocator, routed_lat, self.routed_expert_norm_w, tokens, latent_dim, c.norm_eps);
        errdefer lnorm.deinit();
        var up_f = try forwardQad(&self.routed_up_proj.?, allocator, lnorm.out, tokens, latent_dim, want_grad);
        errdefer if (up_f.res) |*r| r.deinit() else allocator.free(up_f.out);

        if (ffn_in) |fi| {
            var sw1_f = try forwardQad(&self.shared_w1.?, allocator, fi, tokens, c.dim, want_grad);
            errdefer if (sw1_f.res) |*r| r.deinit() else allocator.free(sw1_f.out);
            if (want_grad) {
                var sact_res = try ops.clampedRelu2Forward(allocator, sw1_f.out, c.clamp_scale);
                errdefer sact_res.deinit();
                var sw2_f = try forwardQad(&self.shared_w2.?, allocator, sact_res.out, tokens, c.shared_hidden_dim, true);
                errdefer if (sw2_f.res) |*r| r.deinit() else allocator.free(sw2_f.out);
                const total_out = try allocator.alloc(f32, tokens * c.dim);
                for (up_f.res.?.out, sw2_f.res.?.out, 0..) |u, s, i| total_out[i] = u + s;
                return .{
                    .allocator = allocator,
                    .out = total_out,
                    .owns_out = true,
                    .cache = .{
                        .allocator = allocator,
                        .routing = routing,
                        .expert_caches = exp_caches orelse &.{},
                        .gpu_state = gpu_state,
                        .slot_outputs = slot_outputs,
                        .latent_norm_res = lnorm,
                        .up_res = up_f.res.?,
                        .shared_w1_res = sw1_f.res,
                        .shared_act_res = sact_res,
                        .shared_w2_res = sw2_f.res,
                    },
                };
            } else {
                defer allocator.free(sw1_f.out);
                const sact_ng = try ops.clampedRelu2ForwardNoGrad(allocator, sw1_f.out, c.clamp_scale);
                defer allocator.free(sact_ng);
                const sw2_f = try forwardQad(&self.shared_w2.?, allocator, sact_ng, tokens, c.shared_hidden_dim, false);
                defer allocator.free(sw2_f.out);
                for (up_f.out, sw2_f.out) |*u, s| u.* += s;
                lnorm.deinit();
                allocator.free(slot_outputs);
                routing.deinit();
                return .{
                    .allocator = allocator,
                    .out = up_f.out,
                    .cache = null,
                };
            }
        }

        if (want_grad) {
            return .{
                .allocator = allocator,
                .out = up_f.res.?.out,
                .cache = .{
                    .allocator = allocator,
                    .routing = routing,
                    .expert_caches = exp_caches orelse &.{},
                    .gpu_state = gpu_state,
                    .slot_outputs = slot_outputs,
                    .latent_norm_res = lnorm,
                    .up_res = up_f.res.?,
                },
            };
        } else {
            lnorm.deinit();
            allocator.free(slot_outputs);
            routing.deinit();
            return .{
                .allocator = allocator,
                .out = up_f.out,
                .cache = null,
            };
        }
    }

    pub fn evalMseRoutedSeq(
        self: *const Layer,
        allocator: Allocator,
        down_out: []const f32,
        route_ids: []const u32,
        route_weights: []const f32,
        y_star: []const f32,
        c_const: f64,
        w2_sum: f64,
        seq_len: usize,
    ) !f32 {
        return self.evalMseFfnFrozenSeq(allocator, null, down_out, route_ids, route_weights, y_star, c_const, w2_sum, seq_len);
    }

    pub fn evalMseFfnFrozenSeq(
        self: *const Layer,
        allocator: Allocator,
        ffn_in: ?[]const f32,
        down_out: []const f32,
        route_ids: []const u32,
        route_weights: []const f32,
        y_star: []const f32,
        c_const: f64,
        w2_sum: f64,
        seq_len: usize,
    ) !f32 {
        const c = self.cfg;
        var rf = try self.forwardFfnFrozenBatch(allocator, ffn_in, down_out, route_ids, route_weights, seq_len, false);
        defer rf.deinit();
        if (y_star.len != seq_len * c.dim or rf.out.len != y_star.len) return error.InvalidShape;
        var diff_sq: f64 = 0.0;
        for (rf.out, y_star) |p, y| {
            const d: f64 = @as(f64, p) - @as(f64, y);
            diff_sq += d * d;
        }
        const denom: f64 = @floatFromInt(seq_len * c.wideDim());
        return @floatCast(c_const + (w2_sum / denom) * diff_sq);
    }

    pub fn lossAndBackwardRoutedBatch(
        self: *const Layer,
        allocator: Allocator,
        down_out: []const f32,
        route_ids: []const u32,
        route_weights: []const f32,
        y_star: []const f32,
        c_const_mean: f64,
        w2_sum: f64,
        batch_seqs: usize,
        seq_len: usize,
        loss_scale: f32,
        grads: *LayerGrads,
    ) !f32 {
        return self.lossAndBackwardFfnFrozenBatch(
            allocator,
            null,
            down_out,
            route_ids,
            route_weights,
            y_star,
            c_const_mean,
            w2_sum,
            batch_seqs,
            seq_len,
            loss_scale,
            grads,
        );
    }

    pub fn lossAndBackwardFfnFrozenBatch(
        self: *const Layer,
        allocator: Allocator,
        ffn_in: ?[]const f32,
        down_out: []const f32,
        route_ids: []const u32,
        route_weights: []const f32,
        y_star: []const f32,
        c_const_mean: f64,
        w2_sum: f64,
        batch_seqs: usize,
        seq_len: usize,
        loss_scale: f32,
        grads: *LayerGrads,
    ) !f32 {
        const c = self.cfg;
        const tokens = batch_seqs * seq_len;
        const lat_d = c.expert_latent_dim;
        if (y_star.len != tokens * c.dim) return error.InvalidShape;

        var rf = try self.forwardFfnFrozenBatch(allocator, ffn_in, down_out, route_ids, route_weights, tokens, true);
        defer rf.deinit();
        const rc = &rf.cache.?;

        const stream_elems = tokens * c.wideDim();
        const denom: f64 = @floatFromInt(stream_elems);
        var diff_sq: f64 = 0.0;
        const g_ffn_out = try allocator.alloc(f32, tokens * c.dim);
        defer allocator.free(g_ffn_out);

        const g_fac: f64 = (2.0 * @as(f64, loss_scale) * w2_sum) / denom;
        for (rf.out, y_star, 0..) |p, y, i| {
            const d: f64 = @as(f64, p) - @as(f64, y);
            diff_sq += d * d;
            g_ffn_out[i] = @floatCast(g_fac * d);
        }
        const mse: f32 = @floatCast(c_const_mean + (w2_sum / denom) * diff_sq);

        if (rc.shared_w1_res != null) {
            const g_sact = try allocator.alloc(f32, tokens * c.shared_hidden_dim);
            defer allocator.free(g_sact);
            try backwardQad(&self.shared_w2.?, allocator, &rc.shared_w2_res.?, g_ffn_out, &grads.shared_w2.?, c.shared_hidden_dim, g_sact);
            const g_sw1 = try ops.clampedRelu2Backward(allocator, &rc.shared_act_res.?.cache, g_sact);
            defer allocator.free(g_sw1);
            try backwardQad(&self.shared_w1.?, allocator, &rc.shared_w1_res.?, g_sw1, &grads.shared_w1.?, c.dim, null);
        }

        // Up-proj backward (plain8 -> grad wrt lnorm.out only; skip scale_mult grad accumulation since frozen)
        const g_lnorm = try allocator.alloc(f32, tokens * lat_d);
        defer allocator.free(g_lnorm);
        var up_g = grads.routed_up.?.asQadGrads(&self.routed_up_proj.?, g_lnorm);
        try self.routed_up_proj.?.backward(&rc.up_res, g_ffn_out, &up_g);

        var lnorm_bw = try ops.rmsNormBackward(allocator, &rc.latent_norm_res.cache, g_lnorm);
        defer lnorm_bw.deinit();

        const g_slot_outs = try allocator.alloc(f32, tokens * c.top_k * lat_d);
        defer allocator.free(g_slot_outs);
        scatterSlotGrads(lnorm_bw.grad_x, route_weights, rc.slot_outputs, g_slot_outs, null, tokens, c.top_k, lat_d);

        if (rc.gpu_state) |*gs| {
            try self.runExpertsBackwardGpuBuckets(allocator, gs, g_slot_outs, grads);
        } else {
            try self.runExpertsBackwardSlices(allocator, rc.routing.items, rc.expert_caches, g_slot_outs, grads, null);
        }
        return mse;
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
    /// Non-owning handle borrowed from `QadLinear` (outlives `TeacherLayer`).
    borrowed_gpu_weight: ?accel.GpuWeightHandle = null,
    /// Owned VRAM handle for raw unquantized source weights uploaded by `TeacherSource`.
    owned_gpu_weight: ?accel.GpuWeightHandle = null,
    is_raw: bool = false,

    pub fn initRaw(allocator: Allocator, rows: usize, cols: usize, weight: []f32) DenseLinear {
        return .{
            .allocator = allocator,
            .rows = rows,
            .cols = cols,
            .rot_in = 1,
            .col_seed = 0,
            .col_off = 0,
            .rot_out = 1,
            .row_seed = 0,
            .row_off = 0,
            .outer_svh = false,
            .weight = weight,
            .row_scale = &.{},
            .borrowed_gpu_weight = null,
            .owned_gpu_weight = null,
            .is_raw = true,
        };
    }

    pub fn cacheWeightOnGpu(self: *DenseLinear, gpu_hint: usize) void {
        if (self.borrowed_gpu_weight != null or self.owned_gpu_weight != null) return;
        self.owned_gpu_weight = accel.uploadWeight(self.weight, self.rows, self.cols, gpu_hint);
    }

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
            .borrowed_gpu_weight = if (qm.idx6_u8 == null) qm.gpu_weight else null,
            .owned_gpu_weight = null,
            .is_raw = false,
        };
    }

    pub fn deinit(self: *DenseLinear) void {
        if (self.owned_gpu_weight) |gw| {
            accel.freeWeight(gw);
            self.owned_gpu_weight = null;
        }
        self.allocator.free(self.weight);
        if (self.row_scale.len > 0) self.allocator.free(self.row_scale);
        self.* = undefined;
    }

    pub fn forwardLogical(self: *const DenseLinear, allocator: Allocator, logical_x: []const f32, tokens: usize, logical_in: usize) ![]f32 {
        return self.forwardLogicalWithThreads(allocator, logical_x, tokens, logical_in, true);
    }

    pub fn forwardLogicalWithThreads(
        self: *const DenseLinear,
        allocator: Allocator,
        logical_x: []const f32,
        tokens: usize,
        logical_in: usize,
        allow_inner_threads: bool,
    ) ![]f32 {
        const padded = try padMatrixInput(allocator, logical_x, tokens, logical_in, self.cols);
        defer padded.deinit(allocator);
        const out = try allocator.alloc(f32, tokens * self.rows);
        errdefer allocator.free(out);
        try self.forwardWithThreads(allocator, padded.data, tokens, out, allow_inner_threads);
        return out;
    }

    fn forward(self: *const DenseLinear, allocator: Allocator, padded_input: []const f32, tokens: usize, out: []f32) !void {
        return self.forwardWithThreads(allocator, padded_input, tokens, out, true);
    }

    fn forwardWithThreads(
        self: *const DenseLinear,
        allocator: Allocator,
        padded_input: []const f32,
        tokens: usize,
        out: []f32,
        allow_inner_threads: bool,
    ) !void {
        if (tokens == 0 or padded_input.len != tokens * self.cols or out.len != tokens * self.rows) {
            return error.InvalidShape;
        }
        var x_rot_owned: ?[]f32 = null;
        defer if (x_rot_owned) |xr| allocator.free(xr);
        const x_in: []const f32 = if (self.is_raw) padded_input else blk: {
            const xr = try allocator.dupe(f32, padded_input);
            x_rot_owned = xr;
            try qad.rotActivationInPlace(xr, tokens, self.cols, self.col_seed, self.col_off, @intCast(self.rot_in));
            break :blk xr;
        };

        var used_gpu = false;
        if (self.owned_gpu_weight orelse self.borrowed_gpu_weight) |gw| {
            used_gpu = accel.gemmF32ResidentB(
                x_in,
                gw,
                out,
                tokens,
                self.rows,
                self.cols,
                .{ .transpose_right = true },
            ) catch false;
        }
        if (!used_gpu) {
            used_gpu = accel.gemmF32Auto(
                x_in,
                self.weight,
                out,
                tokens,
                self.rows,
                self.cols,
                .{ .transpose_right = true },
            ) catch false;
        }
        const work_elems = tokens * self.rows * self.cols;
        if (allow_inner_threads and !used_gpu and work_elems >= 2_000_000 and self.rows >= 64) {
            const Ctx = struct {
                x_in: []const f32,
                weight: []const f32,
                out: []f32,
                tokens: usize,
                rows: usize,
                cols: usize,
                next_row: std.atomic.Value(usize),
                fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                    const ctx: *@This() = @ptrCast(@alignCast(raw));
                    ctx.run();
                }
                fn run(ctx: *@This()) void {
                    while (true) {
                        const r0 = ctx.next_row.fetchAdd(16, .monotonic);
                        if (r0 >= ctx.rows) break;
                        const r1 = @min(ctx.rows, r0 + 16);
                        qad.simdGemmTransposeRightRange(ctx.x_in, ctx.weight, ctx.out, null, ctx.tokens, ctx.rows, ctx.cols, r0, r1);
                    }
                }
            };
            const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
            var ctx = Ctx{
                .x_in = x_in,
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
                qad_pool.parallelDispatch(cpu_n, &ctx, Ctx.dispatch);
            }
        } else if (!used_gpu) {
            qad.simdGemmTransposeRightRange(x_in, self.weight, out, null, tokens, self.rows, self.cols, 0, self.rows);
        }

        if (self.is_raw) return;

        if (self.outer_svh) {
            if (self.rot_out > 1) {
                try qad.unrotOutputInPlace(out, tokens, self.rows, self.row_seed, self.row_off, @intCast(self.rot_out));
            }
            scaleRowsInPlace(out, self.row_scale, tokens, self.rows, allow_inner_threads);
        } else {
            scaleRowsInPlace(out, self.row_scale, tokens, self.rows, allow_inner_threads);
            if (self.rot_out > 1) {
                try qad.unrotOutputInPlace(out, tokens, self.rows, self.row_seed, self.row_off, @intCast(self.rot_out));
            }
        }
    }
};

fn scaleRowsInPlace(
    out: []f32,
    row_scale: []const f32,
    tokens: usize,
    rows: usize,
    allow_inner_threads: bool,
) void {
    const Worker = struct {
        out: []f32,
        row_scale: []const f32,
        tokens: usize,
        rows: usize,
        next_t: std.atomic.Value(usize),

        fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
            const st: *@This() = @ptrCast(@alignCast(raw));
            st.run();
        }

        fn run(st: *@This()) void {
            const V8f32 = @Vector(8, f32);
            while (true) {
                const t0 = st.next_t.fetchAdd(16, .monotonic);
                if (t0 >= st.tokens) break;
                const t1 = @min(st.tokens, t0 + 16);
                for (t0..t1) |t| {
                    const row = st.out[t * st.rows ..][0..st.rows];
                    var r: usize = 0;
                    while (r + 8 <= st.rows) : (r += 8) {
                        const ov: V8f32 = row[r..][0..8].*;
                        const sv: V8f32 = st.row_scale[r..][0..8].*;
                        row[r..][0..8].* = ov * sv;
                    }
                    while (r < st.rows) : (r += 1) {
                        row[r] *= st.row_scale[r];
                    }
                }
            }
        }
    };

    var st = Worker{
        .out = out,
        .row_scale = row_scale,
        .tokens = tokens,
        .rows = rows,
        .next_t = std.atomic.Value(usize).init(0),
    };
    const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
    if (!allow_inner_threads or tokens * rows < 1_048_576 or tokens < 32 or cpu_n <= 1) {
        st.run();
        return;
    }
    qad_pool.parallelDispatch(cpu_n, &st, Worker.dispatch);
}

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

    pub fn cacheWeightsOnGpu(self: *TeacherLayer) void {
        var gpu_cursor: usize = 0;
        inline for (.{
            &self.gdp_wq,      &self.gdp_wk,       &self.gdp_wv,     &self.gdp_wo_gate,
            &self.gdp_wo,      &self.dsa_wq,       &self.dsa_wk,     &self.dsa_wv,
            &self.dsa_wo,      &self.dsa_idx_wq_b, &self.dsa_idx_wk, &self.dense_w1,
            &self.dense_w2,    &self.routed_down_proj, &self.routed_up_proj,
            &self.shared_w1,   &self.shared_w2,
        }) |dl| {
            if (dl.*) |*m| {
                m.cacheWeightOnGpu(gpu_cursor);
                gpu_cursor += 1;
            }
        }
        for (self.experts_w1, 0..) |*m, e| m.cacheWeightOnGpu(e);
        for (self.experts_w2, 0..) |*m, e| m.cacheWeightOnGpu(e);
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
        return self.forwardBatch(allocator, streams_in, 1, tokens);
    }

    pub fn forwardBatch(
        self: *const TeacherLayer,
        allocator: Allocator,
        streams_in: []const f32,
        batch_seqs: usize,
        seq_len: usize,
    ) ![]f32 {
        const c = self.cfg;
        if (batch_seqs == 0 or seq_len == 0) return error.InvalidShape;
        const tokens = batch_seqs * seq_len;
        if (streams_in.len != tokens * c.wideDim()) return error.InvalidShape;

        var cur_streams = try allocator.dupe(f32, streams_in);
        errdefer allocator.free(cur_streams);

        var shortcut_in_owned: ?[]f32 = null;
        defer if (shortcut_in_owned) |s| allocator.free(s);
        if (c.ffn_kind == .shortcut_moe) {
            const sr_out = try ops.wideResidualReadForwardNoGrad(allocator, streams_in, self.shortcut_read_logit, tokens, c.num_residuals, c.dim);
            defer allocator.free(sr_out);
            var sn = try ops.rmsNormForward(allocator, sr_out, self.shortcut_pre_norm_w, tokens, c.dim, c.norm_eps);
            defer sn.deinit();
            shortcut_in_owned = try allocator.dupe(f32, sn.out);
        }

        if (c.attn_kind != .none) {
            const ar_out = try ops.wideResidualReadForwardNoGrad(allocator, cur_streams, self.attn_read_logit, tokens, c.num_residuals, c.dim);
            defer allocator.free(ar_out);
            var an = try ops.rmsNormForward(allocator, ar_out, self.attn_norm_w, tokens, c.dim, c.norm_eps);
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

                    const a_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads);
                    defer allocator.free(a_raw);
                    denseLinearNoAlloc(attn_in, self.gdp_w_decay, a_raw, tokens, c.dim, c.gdp_n_v_heads);
                    const b_raw = try allocator.alloc(f32, tokens * c.gdp_n_v_heads * c.gdp_num_householder);
                    defer allocator.free(b_raw);
                    denseLinearNoAlloc(attn_in, self.gdp_w_beta, b_raw, tokens, c.dim, c.gdp_n_v_heads * c.gdp_num_householder);

                    const gdp_out = try runGdpBatch(
                        c,
                        allocator,
                        q_proj,
                        k_proj,
                        v_proj,
                        g_proj,
                        a_raw,
                        b_raw,
                        self.gdp_q_conv1d,
                        self.gdp_k_conv1d,
                        self.gdp_v_conv1d,
                        self.gdp_a_log,
                        self.gdp_dt_bias,
                        self.gdp_o_norm_w,
                        batch_seqs,
                        seq_len,
                    );
                    defer allocator.free(gdp_out);
                    break :blk try self.gdp_wo.?.forwardLogical(allocator, gdp_out, tokens, c.gdpVoDim());
                },
                .dsa => blk: {
                    const q_proj = try self.dsa_wq.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(q_proj);
                    const k_proj = try self.dsa_wk.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(k_proj);
                    const v_proj = try self.dsa_wv.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                    defer allocator.free(v_proj);

                    var idx_q_buf: ?[]f32 = null;
                    defer if (idx_q_buf) |s| allocator.free(s);
                    var idx_k_ln: ?ops.LayerNormForward = null;
                    defer if (idx_k_ln) |*x| x.deinit();
                    var idx_w_buf: ?[]f32 = null;
                    defer if (idx_w_buf) |s| allocator.free(s);

                    if (seq_len > c.dsa_idx_topk) {
                        var qin_ln = try ops.layerNormForward(allocator, attn_in, self.dsa_idx_q_input_norm_w, self.dsa_idx_q_input_norm_b, tokens, c.dim, c.dsa_idx_norm_eps);
                        defer qin_ln.deinit();
                        idx_q_buf = try self.dsa_idx_wq_b.?.forwardLogical(allocator, qin_ln.out, tokens, c.dim);
                        const idx_k_raw = try self.dsa_idx_wk.?.forwardLogical(allocator, attn_in, tokens, c.dim);
                        defer allocator.free(idx_k_raw);
                        idx_k_ln = try ops.layerNormForward(allocator, idx_k_raw, self.dsa_idx_k_norm_w, self.dsa_idx_k_norm_b, tokens, c.dsa_idx_head_dim, c.dsa_idx_norm_eps);
                        const iw = try allocator.alloc(f32, tokens * c.dsa_idx_n_heads);
                        denseLinearNoAlloc(attn_in, self.dsa_idx_weights_proj, iw, tokens, c.dim, c.dsa_idx_n_heads);
                        idx_w_buf = iw;
                    }
                    const mqa_out = try runDsaBatch(
                        c,
                        allocator,
                        q_proj,
                        k_proj,
                        v_proj,
                        idx_q_buf,
                        if (idx_k_ln) |*kl| kl.out else null,
                        idx_w_buf,
                        batch_seqs,
                        seq_len,
                    );
                    defer allocator.free(mqa_out);
                    break :blk try self.dsa_wo.?.forwardLogical(allocator, mqa_out, tokens, c.dsaQDim());
                },
                .none => unreachable,
            };
            defer allocator.free(attn_out);

            const next_streams = try ops.wideResidualWriteForwardNoGrad(allocator, cur_streams, attn_out, self.attn_write_logit, self.attn_retention_logit, tokens, c.num_residuals, c.dim, c.max_forget);
            allocator.free(cur_streams);
            cur_streams = next_streams;
        }

        if (c.ffn_kind != .none) {
            const fr_out = try ops.wideResidualReadForwardNoGrad(allocator, cur_streams, self.ffn_read_logit, tokens, c.num_residuals, c.dim);
            defer allocator.free(fr_out);
            var fn_res = try ops.rmsNormForward(allocator, fr_out, self.ffn_norm_w, tokens, c.dim, c.norm_eps);
            defer fn_res.deinit();
            const ffn_in = fn_res.out;

            const ffn_out: []f32 = switch (c.ffn_kind) {
                .dense => blk: {
                    const h1 = try self.dense_w1.?.forwardLogical(allocator, ffn_in, tokens, c.dim);
                    defer allocator.free(h1);
                    const act = try ops.clampedRelu2ForwardNoGrad(allocator, h1, c.clamp_scale);
                    defer allocator.free(act);
                    break :blk try self.dense_w2.?.forwardLogical(allocator, act, tokens, c.hidden_dim);
                },
                .shortcut_moe => blk: {
                    const s1 = try self.shared_w1.?.forwardLogical(allocator, ffn_in, tokens, c.dim);
                    defer allocator.free(s1);
                    const sact = try ops.clampedRelu2ForwardNoGrad(allocator, s1, c.clamp_scale);
                    defer allocator.free(sact);
                    const s2 = try self.shared_w2.?.forwardLogical(allocator, sact, tokens, c.shared_hidden_dim);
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
                    weightedSumSlots(slot_outs, route_f.weights, routed_lat, tokens, c.top_k, lat_d);
                    var lnorm = try ops.rmsNormForward(allocator, routed_lat, self.routed_expert_norm_w, tokens, lat_d, c.norm_eps);
                    defer lnorm.deinit();
                    const up_out = try self.routed_up_proj.?.forwardLogical(allocator, lnorm.out, tokens, lat_d);
                    for (up_out, s2) |*u, sv| u.* += sv;
                    break :blk up_out;
                },
                .none => unreachable,
            };
            defer allocator.free(ffn_out);

            const next_streams = try ops.wideResidualWriteForwardNoGrad(allocator, cur_streams, ffn_out, self.ffn_write_logit, self.ffn_retention_logit, tokens, c.num_residuals, c.dim, c.max_forget);
            allocator.free(cur_streams);
            cur_streams = next_streams;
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
            allocator: Allocator,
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
                var scratch = std.heap.ArenaAllocator.init(ctx.allocator);
                defer scratch.deinit();
                const scratch_alloc = scratch.allocator();

                while (true) {
                    const gi = ctx.next_group.fetchAdd(1, .monotonic);
                    if (gi >= ctx.routing.groups.len) break;
                    _ = scratch.reset(.retain_capacity);
                    const grp = ctx.routing.groups[gi];
                    const n = grp.count;
                    const x_e = scratch_alloc.alloc(f32, n * lat_d) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    for (0..n) |j| {
                        const tok = ctx.routing.items[grp.start + j].tok;
                        @memcpy(x_e[j * lat_d ..][0..lat_d], ctx.down_out[tok * lat_d ..][0..lat_d]);
                    }
                    const h1 = ctx.teacher.experts_w1[grp.expert].forwardLogicalWithThreads(scratch_alloc, x_e, n, lat_d, false) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    const act_out = ops.clampedRelu2ForwardNoGrad(scratch_alloc, h1, lc.clamp_scale) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
                    const h2 = ctx.teacher.experts_w2[grp.expert].forwardLogicalWithThreads(scratch_alloc, act_out, n, lc.expert_hidden_dim, false) catch |err| {
                        ctx.recordErr(err);
                        return;
                    };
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
        const cpu_n: usize = if (want_threads) @min(@as(usize, 48), std.Thread.getCpuCount() catch 4) else 1;
        const n_workers = @min(cpu_n, n_groups);
        var state = Worker{
            .allocator = allocator,
            .teacher = self,
            .down_out = down_out,
            .routing = routing,
            .slot_outputs = slot_outputs,
            .next_group = std.atomic.Value(usize).init(0),
        };
        if (n_workers <= 1) {
            state.run();
        } else {
            const Wrap = struct {
                fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                    const w: *Worker = @ptrCast(@alignCast(raw));
                    w.run();
                }
            };
            qad_pool.parallelDispatch(n_workers, &state, Wrap.dispatch);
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

test "qad_mistral5_layer lossAndBackward matches full backward parameter gradients on plain8+MoE block" {
    const alloc = testing.allocator;
    const lc = LayerConfig{
        .block_index = 5,
        .src_layer_index = 5,
        .attn_kind = .dsa,
        .ffn_kind = .shortcut_moe,
        .dim = 128,
        .hidden_dim = 128,
        .dsa_n_heads = 2,
        .dsa_n_kv_heads = 1,
        .dsa_head_dim = 64,
        .dsa_idx_n_heads = 2,
        .dsa_idx_head_dim = 64,
        .dsa_idx_topk = 4,
        .num_experts = 2,
        .top_k = 1,
        .routed_scale = 3.16,
        .expert_hidden_dim = 128,
        .shared_hidden_dim = 128,
        .expert_latent_dim = 128,
    };
    var layer = try Layer.initSynthetic(alloc, lc, 0xCAFE);
    defer layer.deinit();
    for (layer.experts_w1) |*m| {
        for (m.scale_mult) |*s| s.* = 1.15;
    }
    for (layer.experts_w2) |*m| {
        for (m.scale_mult) |*s| s.* = 0.90;
    }

    const tokens: usize = 4;
    const streams = try alloc.alloc(f32, tokens * lc.wideDim());
    defer alloc.free(streams);
    for (streams, 0..) |*v, i| v.* = 0.2 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.31);

    const target = try layer.teacherTarget(alloc, streams, tokens);
    defer alloc.free(target);

    var grads_full = try layer.makeGrads(alloc);
    defer grads_full.deinit();
    grads_full.zero();
    var fwd = try layer.forwardGrad(alloc, streams, tokens);
    defer fwd.deinit();
    const grad_out = try alloc.alloc(f32, fwd.out.len);
    defer alloc.free(grad_out);
    try qad.mseLossGrad(fwd.out, target, 0.25, grad_out);
    const gx = try layer.backward(alloc, &fwd.cache.?, grad_out, &grads_full);
    alloc.free(gx);

    var grads_fast = try layer.makeGrads(alloc);
    defer grads_fast.deinit();
    grads_fast.zero();
    _ = try layer.lossAndBackward(alloc, streams, target, tokens, 0.25, &grads_fast);

    var sum_diff_sq: f64 = 0.0;
    var sum_ref_sq: f64 = 0.0;
    for (0..lc.num_experts) |e| {
        for (grads_full.experts[e].w1.scale_mult, grads_fast.experts[e].w1.scale_mult) |a, b| {
            const d: f64 = @as(f64, a) - @as(f64, b);
            sum_diff_sq += d * d;
            sum_ref_sq += @as(f64, a) * @as(f64, a);
        }
        for (grads_full.experts[e].w2.scale_mult, grads_fast.experts[e].w2.scale_mult) |a, b| {
            const d: f64 = @as(f64, a) - @as(f64, b);
            sum_diff_sq += d * d;
            sum_ref_sq += @as(f64, a) * @as(f64, a);
        }
    }
    const rel_l2 = @sqrt(sum_diff_sq / @max(sum_ref_sq, 1e-18));
    // forwardNoGrad factors dx out of the FP32 GEMM whereas forwardGrad pre-multiplies dx (~4e-6 ULP drift).
    try testing.expect(rel_l2 <= 1e-5);
}

pub fn runGdpBatch(
    c: LayerConfig,
    allocator: Allocator,
    q_proj: []const f32,
    k_proj: []const f32,
    v_proj: []const f32,
    g_proj: []const f32,
    a_raw: []const f32,
    b_raw: []const f32,
    q_conv1d: []const f32,
    k_conv1d: []const f32,
    v_conv1d: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    o_norm_w: []const f32,
    batch_seqs: usize,
    seq_len: usize,
) ![]f32 {
    const qd = c.gdpQDim();
    const kd = c.gdpKDim();
    const vd = c.gdpVDim();
    const vod = c.gdpVoDim();
    const nvh = c.gdp_n_v_heads;
    const nhh = c.gdp_num_householder;
    const q_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(c.gdp_qk_head_dim))));
    const gdp_out = try allocator.alloc(f32, batch_seqs * seq_len * vod);
    errdefer allocator.free(gdp_out);

    const q_conv_all = try allocator.alloc(f32, batch_seqs * seq_len * qd);
    defer allocator.free(q_conv_all);
    const k_conv_all = try allocator.alloc(f32, batch_seqs * seq_len * kd);
    defer allocator.free(k_conv_all);
    const v_conv_all = try allocator.alloc(f32, batch_seqs * seq_len * vd);
    defer allocator.free(v_conv_all);

    const cpu_n = std.Thread.getCpuCount() catch 4;

    // Phase 1: causal depthwise conv1d + SiLU across sequences
    const ConvState = struct {
        c: LayerConfig,
        allocator: Allocator,
        q_proj: []const f32,
        k_proj: []const f32,
        v_proj: []const f32,
        q_conv1d: []const f32,
        k_conv1d: []const f32,
        v_conv1d: []const f32,
        q_conv_all: []f32,
        k_conv_all: []f32,
        v_conv_all: []f32,
        batch_seqs: usize,
        seq_len: usize,
        qd: usize,
        kd: usize,
        vd: usize,
        next_b: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        first_err: ?anyerror = null,

        fn run(st: *@This()) void {
            var scratch = std.heap.ArenaAllocator.init(st.allocator);
            defer scratch.deinit();
            const scratch_alloc = scratch.allocator();
            while (true) {
                const b = st.next_b.fetchAdd(1, .monotonic);
                if (b >= st.batch_seqs) break;
                _ = scratch.reset(.retain_capacity);
                const T = st.seq_len;
                const qc = ops.causalConv1dSiluForward(scratch_alloc, st.q_proj[b * T * st.qd ..][0 .. T * st.qd], st.q_conv1d, T, st.qd, st.c.gdp_conv_k) catch |err| {
                    st.recordErr(err);
                    return;
                };
                @memcpy(st.q_conv_all[b * T * st.qd ..][0 .. T * st.qd], qc.out);
                const kc = ops.causalConv1dSiluForward(scratch_alloc, st.k_proj[b * T * st.kd ..][0 .. T * st.kd], st.k_conv1d, T, st.kd, st.c.gdp_conv_k) catch |err| {
                    st.recordErr(err);
                    return;
                };
                @memcpy(st.k_conv_all[b * T * st.kd ..][0 .. T * st.kd], kc.out);
                const vc = ops.causalConv1dSiluForward(scratch_alloc, st.v_proj[b * T * st.vd ..][0 .. T * st.vd], st.v_conv1d, T, st.vd, st.c.gdp_conv_k) catch |err| {
                    st.recordErr(err);
                    return;
                };
                @memcpy(st.v_conv_all[b * T * st.vd ..][0 .. T * st.vd], vc.out);
            }
        }

        fn recordErr(st: *@This(), err: anyerror) void {
            while (st.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
            defer st.err_lock.store(0, .release);
            if (st.first_err == null) st.first_err = err;
        }
    };

    var conv_st = ConvState{
        .c = c,
        .allocator = allocator,
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .q_conv1d = q_conv1d,
        .k_conv1d = k_conv1d,
        .v_conv1d = v_conv1d,
        .q_conv_all = q_conv_all,
        .k_conv_all = k_conv_all,
        .v_conv_all = v_conv_all,
        .batch_seqs = batch_seqs,
        .seq_len = seq_len,
        .qd = qd,
        .kd = kd,
        .vd = vd,
    };
    const conv_workers = if (batch_seqs <= 1) 1 else @min(@min(batch_seqs, @as(usize, 6)), cpu_n);
    if (conv_workers <= 1) {
        conv_st.run();
    } else {
        const Wrap = struct {
            fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                const c_st: *ConvState = @ptrCast(@alignCast(raw));
                c_st.run();
            }
        };
        qad_pool.parallelDispatch(conv_workers, &conv_st, Wrap.dispatch);
    }
    if (conv_st.first_err) |err| return err;

    // Phase 2: head-parallel L1-resident GDP recurrence across independent `(b, hv)` pairs
    const total_heads = batch_seqs * nvh;
    const State = struct {
        c: LayerConfig,
        allocator: Allocator,
        q_conv_all: []const f32,
        k_conv_all: []const f32,
        v_conv_all: []const f32,
        g_proj: []const f32,
        a_raw: []const f32,
        b_raw: []const f32,
        a_log: []const f32,
        dt_bias: []const f32,
        o_norm_w: []const f32,
        gdp_out: []f32,
        seq_len: usize,
        qd: usize,
        kd: usize,
        vd: usize,
        vod: usize,
        nvh: usize,
        nhh: usize,
        total_heads: usize,
        q_scale: f32,
        next_head: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        first_err: ?anyerror = null,

        fn run(st: *@This()) void {
            const d_k = st.c.gdp_qk_head_dim;
            const d_v = st.c.gdp_v_head_dim;
            const state_head = st.allocator.alloc(f32, d_v * d_k) catch |err| {
                st.recordErr(err);
                return;
            };
            defer st.allocator.free(state_head);

            var qn_stack: [256]f64 = undefined;
            var kn_stack: [256]f64 = undefined;
            var y_stack: [256]f32 = undefined;
            var qn_heap: ?[]f64 = null;
            defer if (qn_heap) |buf| st.allocator.free(buf);
            var kn_heap: ?[]f64 = null;
            defer if (kn_heap) |buf| st.allocator.free(buf);
            var y_heap: ?[]f32 = null;
            defer if (y_heap) |buf| st.allocator.free(buf);

            const qn: []f64 = if (d_k <= qn_stack.len) qn_stack[0..d_k] else blk: {
                qn_heap = st.allocator.alloc(f64, d_k) catch |err| {
                    st.recordErr(err);
                    return;
                };
                break :blk qn_heap.?;
            };
            const kn: []f64 = if (d_k <= kn_stack.len) kn_stack[0..d_k] else blk: {
                kn_heap = st.allocator.alloc(f64, d_k) catch |err| {
                    st.recordErr(err);
                    return;
                };
                break :blk kn_heap.?;
            };
            const y_head: []f32 = if (d_v <= y_stack.len) y_stack[0..d_v] else blk: {
                y_heap = st.allocator.alloc(f32, d_v) catch |err| {
                    st.recordErr(err);
                    return;
                };
                break :blk y_heap.?;
            };

            const T = st.seq_len;
            const opts = ops.GdpOptions{
                .tokens = T,
                .n_qk_heads = st.c.gdp_n_qk_heads,
                .n_v_heads = st.c.gdp_n_v_heads,
                .d_k = d_k,
                .d_v = d_v,
                .num_householder = st.c.gdp_num_householder,
                .q_scale = st.q_scale,
                .norm_eps = st.c.norm_eps,
            };

            while (true) {
                const idx = st.next_head.fetchAdd(1, .monotonic);
                if (idx >= st.total_heads) break;
                const b = idx / st.nvh;
                const hv = idx % st.nvh;
                @memset(state_head, 0.0);
                ops.gdpForwardNoGradHead(
                    hv,
                    st.gdp_out[b * T * st.vod ..][0 .. T * st.vod],
                    state_head,
                    st.q_conv_all[b * T * st.qd ..][0 .. T * st.qd],
                    st.k_conv_all[b * T * st.kd ..][0 .. T * st.kd],
                    st.v_conv_all[b * T * st.vd ..][0 .. T * st.vd],
                    st.g_proj[b * T * st.vod ..][0 .. T * st.vod],
                    st.a_raw[b * T * st.nvh ..][0 .. T * st.nvh],
                    st.b_raw[b * T * st.nvh * st.nhh ..][0 .. T * st.nvh * st.nhh],
                    st.a_log,
                    st.dt_bias,
                    st.o_norm_w,
                    opts,
                    qn,
                    kn,
                    y_head,
                );
            }
        }

        fn recordErr(st: *@This(), err: anyerror) void {
            while (st.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
            defer st.err_lock.store(0, .release);
            if (st.first_err == null) st.first_err = err;
        }
    };

    var st = State{
        .c = c,
        .allocator = allocator,
        .q_conv_all = q_conv_all,
        .k_conv_all = k_conv_all,
        .v_conv_all = v_conv_all,
        .g_proj = g_proj,
        .a_raw = a_raw,
        .b_raw = b_raw,
        .a_log = a_log,
        .dt_bias = dt_bias,
        .o_norm_w = o_norm_w,
        .gdp_out = gdp_out,
        .seq_len = seq_len,
        .qd = qd,
        .kd = kd,
        .vd = vd,
        .vod = vod,
        .nvh = nvh,
        .nhh = nhh,
        .total_heads = total_heads,
        .q_scale = q_scale,
    };
    const cap: usize = if (batch_seqs >= 8) 6 else @min(@as(usize, 48), cpu_n);
    const n_workers = if (total_heads <= 1) 1 else @min(total_heads, cap);
    if (n_workers <= 1) {
        st.run();
    } else {
        const Wrap = struct {
            fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                const g_st: *State = @ptrCast(@alignCast(raw));
                g_st.run();
            }
        };
        qad_pool.parallelDispatch(n_workers, &st, Wrap.dispatch);
    }
    if (st.first_err) |err| return err;
    return gdp_out;
}

pub fn runDsaBatch(
    c: LayerConfig,
    allocator: Allocator,
    q_proj: []const f32,
    k_proj: []const f32,
    v_proj: []const f32,
    idx_q: ?[]const f32,
    idx_k: ?[]const f32,
    idx_w: ?[]const f32,
    batch_seqs: usize,
    seq_len: usize,
) ![]f32 {
    const qd = c.dsaQDim();
    const kd = c.dsa_n_kv_heads * c.dsa_head_dim;
    const vd = kd;
    const mqa_out = try allocator.alloc(f32, batch_seqs * seq_len * qd);
    errdefer allocator.free(mqa_out);

    const cpu_n = std.Thread.getCpuCount() catch 4;

    // Phase 1: indexer selection per sequence only when seq_len > topk.
    const idx_all = try allocator.alloc(?[]i32, batch_seqs);
    defer {
        for (idx_all) |opt| {
            if (opt) |s| allocator.free(s);
        }
        allocator.free(idx_all);
    }
    @memset(idx_all, null);

    if (seq_len > c.dsa_idx_topk and batch_seqs > 0) {
        const IdxState = struct {
            c: LayerConfig,
            allocator: Allocator,
            idx_q: []const f32,
            idx_k: []const f32,
            idx_w: []const f32,
            idx_all: []?[]i32,
            batch_seqs: usize,
            seq_len: usize,
            next_b: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
            err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
            first_err: ?anyerror = null,

            fn run(st: *@This()) void {
                const T = st.seq_len;
                const iq_dim = st.c.dsa_idx_n_heads * st.c.dsa_idx_head_dim;
                while (true) {
                    const b = st.next_b.fetchAdd(1, .monotonic);
                    if (b >= st.batch_seqs) break;
                    st.idx_all[b] = ops.dsaIndexerSelect(
                        st.allocator,
                        st.idx_q[b * T * iq_dim ..][0 .. T * iq_dim],
                        st.idx_k[b * T * st.c.dsa_idx_head_dim ..][0 .. T * st.c.dsa_idx_head_dim],
                        st.idx_w[b * T * st.c.dsa_idx_n_heads ..][0 .. T * st.c.dsa_idx_n_heads],
                        T,
                        st.c.dsa_idx_n_heads,
                        st.c.dsa_idx_head_dim,
                        st.c.dsa_idx_topk,
                    ) catch |err| {
                        st.recordErr(err);
                        return;
                    };
                }
            }

            fn recordErr(st: *@This(), err: anyerror) void {
                while (st.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
                defer st.err_lock.store(0, .release);
                if (st.first_err == null) st.first_err = err;
            }
        };

        var idx_st = IdxState{
            .c = c,
            .allocator = allocator,
            .idx_q = idx_q.?,
            .idx_k = idx_k.?,
            .idx_w = idx_w.?,
            .idx_all = idx_all,
            .batch_seqs = batch_seqs,
            .seq_len = seq_len,
        };
        const idx_workers = if (batch_seqs <= 1) 1 else @min(@min(batch_seqs, @as(usize, 6)), cpu_n);
        if (idx_workers <= 1) {
            idx_st.run();
        } else {
            const Wrap = struct {
                fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                    const i_st: *IdxState = @ptrCast(@alignCast(raw));
                    i_st.run();
                }
            };
            qad_pool.parallelDispatch(idx_workers, &idx_st, Wrap.dispatch);
        }
        if (idx_st.first_err) |err| return err;
    }

    // Phase 2: parallelize across independent `(b, h)` pairs using tiled SIMD head kernel.
    const nh = c.dsa_n_heads;
    const total_heads = batch_seqs * nh;
    const State = struct {
        c: LayerConfig,
        allocator: Allocator,
        q_proj: []const f32,
        k_proj: []const f32,
        v_proj: []const f32,
        idx_all: []const ?[]i32,
        mqa_out: []f32,
        seq_len: usize,
        nh: usize,
        total_heads: usize,
        qd: usize,
        kd: usize,
        vd: usize,
        next_head: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        first_err: ?anyerror = null,

        fn run(st: *@This()) void {
            var scratch = std.heap.ArenaAllocator.init(st.allocator);
            defer scratch.deinit();
            const scratch_alloc = scratch.allocator();
            const T = st.seq_len;

            while (true) {
                const idx = st.next_head.fetchAdd(1, .monotonic);
                if (idx >= st.total_heads) break;
                _ = scratch.reset(.retain_capacity);
                const b = idx / st.nh;
                const h = idx % st.nh;
                ops.sparseMqaForwardNoGradHead(
                    scratch_alloc,
                    st.q_proj[b * T * st.qd ..][0 .. T * st.qd],
                    st.k_proj[b * T * st.kd ..][0 .. T * st.kd],
                    st.v_proj[b * T * st.vd ..][0 .. T * st.vd],
                    st.idx_all[b],
                    st.mqa_out[b * T * st.qd ..][0 .. T * st.qd],
                    T,
                    st.nh,
                    st.c.dsa_n_kv_heads,
                    st.c.dsa_head_dim,
                    st.c.dsa_idx_topk,
                    h,
                    null,
                ) catch |err| {
                    st.recordErr(err);
                    return;
                };
            }
        }

        fn recordErr(st: *@This(), err: anyerror) void {
            while (st.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
            defer st.err_lock.store(0, .release);
            if (st.first_err == null) st.first_err = err;
        }
    };

    var st = State{
        .c = c,
        .allocator = allocator,
        .q_proj = q_proj,
        .k_proj = k_proj,
        .v_proj = v_proj,
        .idx_all = idx_all,
        .mqa_out = mqa_out,
        .seq_len = seq_len,
        .nh = nh,
        .total_heads = total_heads,
        .qd = qd,
        .kd = kd,
        .vd = vd,
    };
    const cap: usize = if (batch_seqs >= 8) 6 else @min(@as(usize, 48), cpu_n);
    const n_workers = if (total_heads <= 1) 1 else @min(total_heads, cap);
    if (n_workers <= 1) {
        st.run();
    } else {
        const Wrap = struct {
            fn dispatch(raw: *anyopaque, _: usize, _: usize) void {
                const d_st: *State = @ptrCast(@alignCast(raw));
                d_st.run();
            }
        };
        qad_pool.parallelDispatch(n_workers, &st, Wrap.dispatch);
    }
    if (st.first_err) |err| return err;
    return mqa_out;
}

test "qad_mistral5_layer batched forwardNoGradBatch and lossAndBackwardBatch match single-sequence loop" {
    const alloc = testing.allocator;
    const lc = LayerConfig{
        .block_index = 6,
        .src_layer_index = 6,
        .attn_kind = .gdp,
        .ffn_kind = .shortcut_moe,
        .dim = 128,
        .hidden_dim = 128,
        .gdp_n_qk_heads = 2,
        .gdp_n_v_heads = 2,
        .gdp_qk_head_dim = 64,
        .gdp_v_head_dim = 64,
        .gdp_conv_k = 4,
        .gdp_num_householder = 3,
        .num_experts = 2,
        .top_k = 1,
        .routed_scale = 3.16,
        .expert_hidden_dim = 128,
        .shared_hidden_dim = 128,
        .expert_latent_dim = 128,
    };
    var layer = try Layer.initSynthetic(alloc, lc, 0xBEEF);
    defer layer.deinit();
    for (layer.experts_w1) |*m| {
        for (m.scale_mult) |*s| s.* = 1.12;
    }
    for (layer.experts_w2) |*m| {
        for (m.scale_mult) |*s| s.* = 0.88;
    }
    var teacher = try layer.makeTeacher(alloc);
    defer teacher.deinit();

    const batch_seqs: usize = 2;
    const seq_len: usize = 4;
    const seq_elems = seq_len * lc.wideDim();
    const streams = try alloc.alloc(f32, batch_seqs * seq_elems);
    defer alloc.free(streams);
    for (streams, 0..) |*v, i| v.* = 0.18 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.29);

    // 1. Compare TeacherLayer.forwardBatch vs loop
    const t_batch = try teacher.forwardBatch(alloc, streams, batch_seqs, seq_len);
    defer alloc.free(t_batch);
    for (0..batch_seqs) |b| {
        const t_single = try teacher.forward(alloc, streams[b * seq_elems ..][0..seq_elems], seq_len);
        defer alloc.free(t_single);
        for (t_single, t_batch[b * seq_elems ..][0..seq_elems]) |a, bb| {
            try testing.expectApproxEqAbs(a, bb, 1e-5);
        }
    }

    // 2. Compare Layer.forwardNoGradBatch vs loop
    const s_batch = try layer.forwardNoGradBatch(alloc, streams, batch_seqs, seq_len);
    defer alloc.free(s_batch);
    for (0..batch_seqs) |b| {
        const s_single = try layer.forwardNoGrad(alloc, streams[b * seq_elems ..][0..seq_elems], seq_len);
        defer alloc.free(s_single);
        for (s_single, s_batch[b * seq_elems ..][0..seq_elems]) |a, bb| {
            try testing.expectApproxEqAbs(a, bb, 1e-5);
        }
    }

    // 3. Compare lossAndBackwardBatch vs looping single-sequence lossAndBackward
    var grads_loop = try layer.makeGrads(alloc);
    defer grads_loop.deinit();
    grads_loop.zero();
    var mse_loop: f64 = 0.0;
    for (0..batch_seqs) |b| {
        const m = try layer.lossAndBackward(
            alloc,
            streams[b * seq_elems ..][0..seq_elems],
            t_batch[b * seq_elems ..][0..seq_elems],
            seq_len,
            0.5,
            &grads_loop,
        );
        mse_loop += @as(f64, m) * 0.5;
    }

    var grads_batched = try layer.makeGrads(alloc);
    defer grads_batched.deinit();
    grads_batched.zero();
    const mse_batched = try layer.lossAndBackwardBatch(alloc, streams, t_batch, batch_seqs, seq_len, 1.0, &grads_batched);
    try testing.expectApproxEqAbs(@as(f32, @floatCast(mse_loop)), mse_batched, 1e-5);

    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..lc.num_experts) |e| {
        for (grads_loop.experts[e].w1.scale_mult, grads_batched.experts[e].w1.scale_mult) |a, bb| {
            const d: f64 = @as(f64, a) - @as(f64, bb);
            diff_sq += d * d;
            ref_sq += @as(f64, a) * @as(f64, a);
        }
        for (grads_loop.experts[e].w2.scale_mult, grads_batched.experts[e].w2.scale_mult) |a, bb| {
            const d: f64 = @as(f64, a) - @as(f64, bb);
            diff_sq += d * d;
            ref_sq += @as(f64, a) * @as(f64, a);
        }
    }
    try testing.expect(@sqrt(diff_sq / @max(ref_sq, 1e-18)) <= 1e-5);
}

test "qad_mistral5_layer frozen-prefix algebraic collapse matches full forward/backward MSE, grads, and prop" {
    const alloc = testing.allocator;
    const lc = LayerConfig{
        .block_index = 0,
        .src_layer_index = 5,
        .attn_kind = .dsa,
        .ffn_kind = .shortcut_moe,
        .dim = 128,
        .num_residuals = 3,
        .dsa_n_heads = 2,
        .dsa_n_kv_heads = 1,
        .dsa_head_dim = 64,
        .dsa_idx_n_heads = 2,
        .dsa_idx_head_dim = 64,
        .dsa_idx_topk = 16,
        .num_experts = 4,
        .top_k = 2,
        .expert_hidden_dim = 128,
        .shared_hidden_dim = 128,
        .expert_latent_dim = 128,
    };

    var layer = try Layer.initSynthetic(alloc, lc, 0xCAFE);
    defer layer.deinit();
    try testing.expect(layer.canUseFrozenPrefixMoe());
    for (layer.experts_w1) |*m| {
        for (m.scale_mult) |*s| s.* = 1.14;
    }
    for (layer.experts_w2) |*m| {
        for (m.scale_mult) |*s| s.* = 0.86;
    }

    var teacher = try layer.makeTeacher(alloc);
    defer teacher.deinit();

    const batch_seqs: usize = 2;
    const seq_len: usize = 4;
    const tokens = batch_seqs * seq_len;
    const seq_elems = seq_len * lc.wideDim();
    const streams = try alloc.alloc(f32, batch_seqs * seq_elems);
    defer alloc.free(streams);
    for (streams, 0..) |*v, i| v.* = 0.16 * @cos(@as(f32, @floatFromInt(i + 3)) * 0.21);

    const tgt = try teacher.forwardBatch(alloc, streams, batch_seqs, seq_len);
    defer alloc.free(tgt);

    const down_out = try alloc.alloc(f32, tokens * lc.expert_latent_dim);
    defer alloc.free(down_out);
    const route_ids = try alloc.alloc(u32, tokens * lc.top_k);
    defer alloc.free(route_ids);
    const route_weights = try alloc.alloc(f32, tokens * lc.top_k);
    defer alloc.free(route_weights);
    const base_streams = try alloc.alloc(f32, tokens * lc.wideDim());
    defer alloc.free(base_streams);

    try layer.forwardFrozenPrefixBatch(alloc, streams, batch_seqs, seq_len, down_out, route_ids, route_weights, base_streams);

    var w_fac_buf: [16]f32 = undefined;
    const w_fac = w_fac_buf[0..lc.num_residuals];
    const w2_sum = layer.ffnWriteWeights(w_fac);

    const y_star = try alloc.alloc(f32, tokens * lc.dim);
    defer alloc.free(y_star);
    var c_consts: [batch_seqs]f64 = undefined;
    var c_mean: f64 = 0.0;
    for (0..batch_seqs) |b| {
        c_consts[b] = Layer.computeCollapsedTargets(
            base_streams[b * seq_elems ..][0..seq_elems],
            tgt[b * seq_elems ..][0..seq_elems],
            w_fac,
            w2_sum,
            y_star[b * seq_len * lc.dim ..][0 .. seq_len * lc.dim],
            seq_len,
            lc.num_residuals,
            lc.dim,
        );
        c_mean += c_consts[b];
    }
    c_mean /= @floatFromInt(batch_seqs);

    // 1. Verify per-seq evalMseRoutedSeq matches full forwardNoGrad MSE
    for (0..batch_seqs) |b| {
        const s_out = try layer.forwardNoGrad(alloc, streams[b * seq_elems ..][0..seq_elems], seq_len);
        defer alloc.free(s_out);
        const ref_mse = try qad.mseLoss(s_out, tgt[b * seq_elems ..][0..seq_elems]);
        const got_mse = try layer.evalMseRoutedSeq(
            alloc,
            down_out[b * seq_len * lc.expert_latent_dim ..][0 .. seq_len * lc.expert_latent_dim],
            route_ids[b * seq_len * lc.top_k ..][0 .. seq_len * lc.top_k],
            route_weights[b * seq_len * lc.top_k ..][0 .. seq_len * lc.top_k],
            y_star[b * seq_len * lc.dim ..][0 .. seq_len * lc.dim],
            c_consts[b],
            w2_sum,
            seq_len,
        );
        try testing.expectApproxEqAbs(ref_mse, got_mse, @max(@as(f32, 1e-5), @abs(ref_mse) * 1e-5));
    }

    // 2. Verify applyRoutedAddToBaseStreams reproduces forwardNoGradBatch output
    const full_out = try layer.forwardNoGradBatch(alloc, streams, batch_seqs, seq_len);
    defer alloc.free(full_out);
    var rf = try layer.forwardRoutedOnlyBatch(alloc, down_out, route_ids, route_weights, tokens, false);
    defer rf.deinit();
    const recon = try alloc.dupe(f32, base_streams);
    defer alloc.free(recon);
    Layer.applyRoutedAddToBaseStreams(recon, rf.out, w_fac, tokens, lc.num_residuals, lc.dim);
    for (full_out, recon) |a, bb| {
        try testing.expectApproxEqAbs(a, bb, @max(@as(f32, 1e-5), @abs(a) * 1e-5));
    }

    // 3. Verify lossAndBackwardRoutedBatch matches full lossAndBackwardBatch MSE and expert gradients
    var grads_full = try layer.makeGrads(alloc);
    defer grads_full.deinit();
    grads_full.zero();
    const mse_full = try layer.lossAndBackwardBatch(alloc, streams, tgt, batch_seqs, seq_len, 1.0, &grads_full);

    var grads_col = try layer.makeGrads(alloc);
    defer grads_col.deinit();
    grads_col.zero();
    const mse_col = try layer.lossAndBackwardRoutedBatch(alloc, down_out, route_ids, route_weights, y_star, c_mean, w2_sum, batch_seqs, seq_len, 1.0, &grads_col);
    try testing.expectApproxEqAbs(mse_full, mse_col, @max(@as(f32, 1e-5), @abs(mse_full) * 1e-5));

    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..lc.num_experts) |e| {
        for (grads_full.experts[e].w1.scale_mult, grads_col.experts[e].w1.scale_mult) |a, bb| {
            const d: f64 = @as(f64, a) - @as(f64, bb);
            diff_sq += d * d;
            ref_sq += @as(f64, a) * @as(f64, a);
        }
        for (grads_full.experts[e].w2.scale_mult, grads_col.experts[e].w2.scale_mult) |a, bb| {
            const d: f64 = @as(f64, a) - @as(f64, bb);
            diff_sq += d * d;
            ref_sq += @as(f64, a) * @as(f64, a);
        }
    }
    try testing.expect(@sqrt(diff_sq / @max(ref_sq, 1e-18)) <= 1e-5);
}

test "qad_mistral5_layer GPU MoE batch forward and backward matches CPU reference" {
    if (@import("builtin").os.tag != .linux) return;
    const alloc = testing.allocator;
    const lc = LayerConfig{
        .block_index = 0,
        .src_layer_index = 5,
        .attn_kind = .dsa,
        .ffn_kind = .shortcut_moe,
        .dim = 256,
        .num_residuals = 2,
        .dsa_n_heads = 2,
        .dsa_n_kv_heads = 1,
        .dsa_head_dim = 128,
        .dsa_idx_n_heads = 2,
        .dsa_idx_head_dim = 64,
        .dsa_idx_topk = 16,
        .num_experts = 4,
        .top_k = 2,
        .expert_hidden_dim = 256,
        .shared_hidden_dim = 256,
        .expert_latent_dim = 256,
    };

    var layer = try Layer.initSynthetic(alloc, lc, 0xBEEF);
    defer layer.deinit();
    for (layer.experts_w1, 0..) |*m, e| {
        for (m.scale_mult) |*s| s.* = 1.12;
        m.cacheWeightOnGpu(e);
    }
    for (layer.experts_w2, 0..) |*m, e| {
        for (m.scale_mult) |*s| s.* = 0.89;
        m.cacheWeightOnGpu(e);
    }
    if (!layer.canUseGpuMoeBatch()) return;

    const batch_seqs: usize = 2;
    const seq_len: usize = 4;
    const tokens = batch_seqs * seq_len;
    const down_out = try alloc.alloc(f32, tokens * lc.expert_latent_dim);
    defer alloc.free(down_out);
    for (down_out, 0..) |*v, i| v.* = 0.25 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.17);
    const route_ids = try alloc.alloc(u32, tokens * lc.top_k);
    defer alloc.free(route_ids);
    const route_weights = try alloc.alloc(f32, tokens * lc.top_k);
    defer alloc.free(route_weights);
    for (0..tokens) |t| {
        route_ids[t * 2 + 0] = @intCast((t * 3 + 0) % lc.num_experts);
        route_ids[t * 2 + 1] = @intCast((t * 3 + 1) % lc.num_experts);
        route_weights[t * 2 + 0] = 0.65;
        route_weights[t * 2 + 1] = 0.35;
    }
    const y_star = try alloc.alloc(f32, tokens * lc.dim);
    defer alloc.free(y_star);
    for (y_star, 0..) |*v, i| v.* = 0.18 * @cos(@as(f32, @floatFromInt(i + 5)) * 0.13);

    const prev_bm = accel.backendMode();
    defer accel.setBackendModeOverride(if (prev_bm == .auto) null else prev_bm);

    for ([_]f64{ 0.0, 0.1 }) |rfs_a| {
        for (layer.experts_w1) |*m| m.rfs_a = rfs_a;
        for (layer.experts_w2) |*m| m.rfs_a = rfs_a;

        // GPU pass
        accel.setBackendModeOverride(null);
        var rf_gpu = try layer.forwardRoutedOnlyBatch(alloc, down_out, route_ids, route_weights, tokens, false);
        defer rf_gpu.deinit();
        var grads_gpu = try layer.makeGrads(alloc);
        defer grads_gpu.deinit();
        grads_gpu.zero();
        const mse_gpu = try layer.lossAndBackwardRoutedBatch(alloc, down_out, route_ids, route_weights, y_star, 0.25, 1.8, batch_seqs, seq_len, 1.0, &grads_gpu);

        // CPU reference pass
        accel.setBackendModeOverride(.cpu);
        var rf_cpu = try layer.forwardRoutedOnlyBatch(alloc, down_out, route_ids, route_weights, tokens, false);
        defer rf_cpu.deinit();
        var grads_cpu = try layer.makeGrads(alloc);
        defer grads_cpu.deinit();
        grads_cpu.zero();
        const mse_cpu = try layer.lossAndBackwardRoutedBatch(alloc, down_out, route_ids, route_weights, y_star, 0.25, 1.8, batch_seqs, seq_len, 1.0, &grads_cpu);

        try testing.expectApproxEqAbs(mse_cpu, mse_gpu, @max(@as(f32, 1e-4), @abs(mse_cpu) * 1e-4));
        var out_diff: f64 = 0.0;
        var out_ref: f64 = 0.0;
        for (rf_cpu.out, rf_gpu.out) |c_val, g_val| {
            const d: f64 = @as(f64, c_val) - @as(f64, g_val);
            out_diff += d * d;
            out_ref += @as(f64, c_val) * @as(f64, c_val);
        }
        try testing.expect(@sqrt(out_diff / @max(out_ref, 1e-18)) <= 1e-4);

        var grad_diff: f64 = 0.0;
        var grad_ref: f64 = 0.0;
        for (0..lc.num_experts) |e| {
            for (grads_cpu.experts[e].w1.scale_mult, grads_gpu.experts[e].w1.scale_mult) |c_val, g_val| {
                const d: f64 = @as(f64, c_val) - @as(f64, g_val);
                grad_diff += d * d;
                grad_ref += @as(f64, c_val) * @as(f64, c_val);
            }
            for (grads_cpu.experts[e].w2.scale_mult, grads_gpu.experts[e].w2.scale_mult) |c_val, g_val| {
                const d: f64 = @as(f64, c_val) - @as(f64, g_val);
                grad_diff += d * d;
                grad_ref += @as(f64, c_val) * @as(f64, c_val);
            }
        }
        try testing.expect(@sqrt(grad_diff / @max(grad_ref, 1e-18)) <= 1e-4);
    }
}

test "qad_mistral5_layer Option C4 frozen-attention prefix cache matches full forward/backward MSE, shared+expert grads, and prop" {
    const alloc = testing.allocator;
    const lc = LayerConfig{
        .block_index = 0,
        .src_layer_index = 5,
        .attn_kind = .dsa,
        .ffn_kind = .shortcut_moe,
        .dim = 128,
        .num_residuals = 3,
        .dsa_n_heads = 2,
        .dsa_n_kv_heads = 1,
        .dsa_head_dim = 64,
        .dsa_idx_n_heads = 2,
        .dsa_idx_head_dim = 64,
        .dsa_idx_topk = 16,
        .num_experts = 4,
        .top_k = 2,
        .expert_hidden_dim = 128,
        .shared_hidden_dim = 128,
        .expert_latent_dim = 128,
    };

    // cid=9 = u24_tri_f2_k4_d2 (Option C4 shared_experts)
    var layer = try Layer.initSyntheticWithSharedCid(alloc, lc, 0xCA99, 9);
    defer layer.deinit();
    try testing.expect(!layer.sharedAllPlain8());
    try testing.expect(layer.canUseFrozenPrefixMoe());
    for (layer.shared_w1.?.scale_mult) |*s| s.* = 1.09;
    for (layer.shared_w2.?.scale_mult) |*s| s.* = 0.91;
    for (layer.experts_w1) |*m| {
        for (m.scale_mult) |*s| s.* = 1.14;
    }
    for (layer.experts_w2) |*m| {
        for (m.scale_mult) |*s| s.* = 0.86;
    }

    var teacher = try layer.makeTeacher(alloc);
    defer teacher.deinit();

    const batch_seqs: usize = 2;
    const seq_len: usize = 4;
    const tokens = batch_seqs * seq_len;
    const seq_elems = seq_len * lc.wideDim();
    const streams = try alloc.alloc(f32, batch_seqs * seq_elems);
    defer alloc.free(streams);
    for (streams, 0..) |*v, i| v.* = 0.16 * @cos(@as(f32, @floatFromInt(i + 3)) * 0.21);

    const tgt = try teacher.forwardBatch(alloc, streams, batch_seqs, seq_len);
    defer alloc.free(tgt);

    const ffn_in = try alloc.alloc(f32, tokens * lc.dim);
    defer alloc.free(ffn_in);
    const down_out = try alloc.alloc(f32, tokens * lc.expert_latent_dim);
    defer alloc.free(down_out);
    const route_ids = try alloc.alloc(u32, tokens * lc.top_k);
    defer alloc.free(route_ids);
    const route_weights = try alloc.alloc(f32, tokens * lc.top_k);
    defer alloc.free(route_weights);
    const base_streams = try alloc.alloc(f32, tokens * lc.wideDim());
    defer alloc.free(base_streams);

    try layer.forwardFrozenPrefixBatchEx(alloc, streams, batch_seqs, seq_len, down_out, route_ids, route_weights, base_streams, ffn_in);

    var w_fac_buf: [16]f32 = undefined;
    const w_fac = w_fac_buf[0..lc.num_residuals];
    const w2_sum = layer.ffnWriteWeights(w_fac);

    const y_star = try alloc.alloc(f32, tokens * lc.dim);
    defer alloc.free(y_star);
    var c_consts: [batch_seqs]f64 = undefined;
    var c_mean: f64 = 0.0;
    for (0..batch_seqs) |b| {
        c_consts[b] = Layer.computeCollapsedTargets(
            base_streams[b * seq_elems ..][0..seq_elems],
            tgt[b * seq_elems ..][0..seq_elems],
            w_fac,
            w2_sum,
            y_star[b * seq_len * lc.dim ..][0 .. seq_len * lc.dim],
            seq_len,
            lc.num_residuals,
            lc.dim,
        );
        c_mean += c_consts[b];
    }
    c_mean /= @floatFromInt(batch_seqs);

    // 1. Verify evalMseFfnFrozenSeq matches full forwardNoGrad MSE
    for (0..batch_seqs) |b| {
        const s_out = try layer.forwardNoGrad(alloc, streams[b * seq_elems ..][0..seq_elems], seq_len);
        defer alloc.free(s_out);
        const ref_mse = try qad.mseLoss(s_out, tgt[b * seq_elems ..][0..seq_elems]);
        const got_mse = try layer.evalMseFfnFrozenSeq(
            alloc,
            ffn_in[b * seq_len * lc.dim ..][0 .. seq_len * lc.dim],
            down_out[b * seq_len * lc.expert_latent_dim ..][0 .. seq_len * lc.expert_latent_dim],
            route_ids[b * seq_len * lc.top_k ..][0 .. seq_len * lc.top_k],
            route_weights[b * seq_len * lc.top_k ..][0 .. seq_len * lc.top_k],
            y_star[b * seq_len * lc.dim ..][0 .. seq_len * lc.dim],
            c_consts[b],
            w2_sum,
            seq_len,
        );
        try testing.expectApproxEqAbs(ref_mse, got_mse, @max(@as(f32, 1e-5), @abs(ref_mse) * 1e-5));
    }

    // 2. Verify forwardFfnFrozenBatch + applyRoutedAddToBaseStreams reproduces forwardNoGradBatch output
    const full_out = try layer.forwardNoGradBatch(alloc, streams, batch_seqs, seq_len);
    defer alloc.free(full_out);
    var rf = try layer.forwardFfnFrozenBatch(alloc, ffn_in, down_out, route_ids, route_weights, tokens, false);
    defer rf.deinit();
    const recon = try alloc.dupe(f32, base_streams);
    defer alloc.free(recon);
    Layer.applyRoutedAddToBaseStreams(recon, rf.out, w_fac, tokens, lc.num_residuals, lc.dim);
    for (full_out, recon) |a, bb| {
        try testing.expectApproxEqAbs(a, bb, @max(@as(f32, 1e-5), @abs(a) * 1e-5));
    }

    // 3. Verify lossAndBackwardFfnFrozenBatch matches full lossAndBackwardBatch MSE and shared + expert gradients
    var grads_full = try layer.makeGrads(alloc);
    defer grads_full.deinit();
    grads_full.zero();
    const mse_full = try layer.lossAndBackwardBatch(alloc, streams, tgt, batch_seqs, seq_len, 1.0, &grads_full);

    var grads_col = try layer.makeGrads(alloc);
    defer grads_col.deinit();
    grads_col.zero();
    const mse_col = try layer.lossAndBackwardFfnFrozenBatch(alloc, ffn_in, down_out, route_ids, route_weights, y_star, c_mean, w2_sum, batch_seqs, seq_len, 1.0, &grads_col);
    try testing.expectApproxEqAbs(mse_full, mse_col, @max(@as(f32, 1e-5), @abs(mse_full) * 1e-5));

    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (grads_full.shared_w1.?.scale_mult, grads_col.shared_w1.?.scale_mult) |a, bb| {
        const d: f64 = @as(f64, a) - @as(f64, bb);
        diff_sq += d * d;
        ref_sq += @as(f64, a) * @as(f64, a);
    }
    for (grads_full.shared_w2.?.scale_mult, grads_col.shared_w2.?.scale_mult) |a, bb| {
        const d: f64 = @as(f64, a) - @as(f64, bb);
        diff_sq += d * d;
        ref_sq += @as(f64, a) * @as(f64, a);
    }
    for (0..lc.num_experts) |e| {
        for (grads_full.experts[e].w1.scale_mult, grads_col.experts[e].w1.scale_mult) |a, bb| {
            const d: f64 = @as(f64, a) - @as(f64, bb);
            diff_sq += d * d;
            ref_sq += @as(f64, a) * @as(f64, a);
        }
        for (grads_full.experts[e].w2.scale_mult, grads_col.experts[e].w2.scale_mult) |a, bb| {
            const d: f64 = @as(f64, a) - @as(f64, bb);
            diff_sq += d * d;
            ref_sq += @as(f64, a) * @as(f64, a);
        }
    }
    try testing.expect(ref_sq > 0.0);
    try testing.expect(@sqrt(diff_sq / @max(ref_sq, 1e-18)) <= 1e-5);
}
