// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini`) configuration, `config.json`
//! parser, 48-visit looped execution schedule, and HI2 v7 recipe reuse.
//!
//! Reuses `qwen4_config.Recipe`, rate ladders, and per-codec QAD LR map directly
//! (zero duplicated ladder tables).

const std = @import("std");
const Allocator = std.mem.Allocator;
const q4_cfg = @import("qwen4_config.zig");

pub const Recipe = q4_cfg.Recipe;
pub const CID_PLAIN8 = q4_cfg.CID_PLAIN8;
pub const lrForCodec = q4_cfg.lrForCodec;
pub const outlierPromoteCount = q4_cfg.outlierPromoteCount;

/// Single scheduled execution visit of a physical decoder layer.
pub const VisitEntry = struct {
    layer_idx: usize,
    pass_idx: usize,
    has_msgs: bool,
    is_boundary: bool,
    is_sliding: bool,
};

/// Returns true for projections kept strictly dense/BF16 in Inkling-2-Mini HI2 v7.
/// Only routed MoE experts (`mlp.experts.*`) are quantized to HI2 v7 lattice codes;
/// core safe dense attention + `lm_head` linears are exported as `hi2v7` `plain8`
/// (`isPlain8DenseProjection`), while norms, routers, AttnRes/cross-pass queries,
/// loop controllers, short convs, embeddings, vision, and MTP/DSpark stay BF16.
pub fn isFrozenBodyProjection(tensor_name: []const u8) bool {
    if (std.mem.indexOf(u8, tensor_name, ".mlp.experts.") != null) return false;
    return true;
}

/// Returns true for the 121 core safe dense + `lm_head` projections exported as
/// `hi2v7` `plain8` (`cid=23`, `rot_in=128`, `rot_out=1`, `k_out=0`, `blk_k=0`):
///   - `model.llm.unembed.weight` (1)
///   - `model.llm.layers.{l}.attn.wq_du.weight` (24)
///   - `model.llm.layers.{l}.attn.wk_dv.weight` (24)
///   - `model.llm.layers.{l}.attn.wv_dv.weight` (24)
///   - `model.llm.layers.{l}.attn.wo_ud.weight` (24)
///   - `model.llm.layers.{l}.attn.gate_attn.weight` (24)
/// All other non-expert tensors (embeddings, norms, routers, `attn_res`,
/// `middle_cycle_cross_pass*`, `controllers.*`, `*_sconv.*`, `wr_du`,
/// `attn_sink_proj`, `rel_logits_proj`, `*_l2_clip.scale`, vision, MTP) stay BF16.
pub fn isPlain8DenseProjection(tensor_name: []const u8) bool {
    if (std.mem.eql(u8, tensor_name, "model.llm.unembed.weight")) return true;
    const suffixes = [_][]const u8{
        ".attn.wq_du.weight",
        ".attn.wk_dv.weight",
        ".attn.wv_dv.weight",
        ".attn.wo_ud.weight",
        ".attn.gate_attn.weight",
    };
    for (suffixes) |suf| {
        if (std.mem.endsWith(u8, tensor_name, suf)) return true;
    }
    return false;
}

/// Inkling-2-Mini architectural configuration matching `thinkingmachines/Inkling-2-Mini/config.json`.
pub const Config = struct {
    /// Unpadded vocabulary size (`text_config.unpadded_vocab_size`).
    vocab_size: usize = 200_058,
    /// Padded embedding vocabulary size (`text_config.vocab_size`).
    padded_vocab_size: usize = 201_024,
    hidden_size: usize = 2304,
    num_hidden_layers: usize = 24,

    num_attention_heads: usize = 24,
    num_key_value_heads: usize = 8,
    head_dim: usize = 128,
    d_rel: usize = 16,
    rel_extent: usize = 1024,
    sliding_window_size: usize = 1024,
    log_scaling_n_floor: usize = 8192,
    log_scaling_alpha: f32 = 0.1,
    qk_l2_clip_threshold: f32 = 22.627416997969522,
    rel_l2_clip_threshold: f32 = 8.0,
    sconv_kernel_size: usize = 4,
    rms_norm_eps: f32 = 1.0e-6,

    n_layers_per_attn_res_block: usize = 6,
    /// Bit `l` set iff layer `l` is a sliding/local layer (layers 5, 11, 17, 23 are full).
    local_layer_mask: u64 = 0,
    local_layer_mask_set: bool = false,

    n_routed_experts: usize = 128,
    num_experts_per_tok: usize = 8,
    intermediate_size: usize = 1152,
    mlp_gate_softcap: f32 = 4.0,
    mlp_up_softcap: f32 = 25.0,
    final_logit_softcapping: f32 = 30.0,
    route_scale: f32 = 8.0,

    loop_start: usize = 6,
    loop_end: usize = 18,
    loop_num_passes: usize = 3,
    loop_gate_rank: usize = 64,

    eos_token_id: u32 = 200_006,
    hi2_rot_in: u16 = 128,

    pub fn isSlidingLayer(self: Config, layer_idx: usize) bool {
        if (self.local_layer_mask_set and layer_idx < 64) {
            return (self.local_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
        }
        return ((layer_idx + 1) % @max(@as(usize, 1), self.n_layers_per_attn_res_block)) != 0;
    }

    pub fn isFullAttnLayer(self: Config, layer_idx: usize) bool {
        return !self.isSlidingLayer(layer_idx);
    }

    pub fn isBlockBoundary(self: Config, layer_idx: usize) bool {
        return (layer_idx % @max(@as(usize, 1), self.n_layers_per_attn_res_block)) == 0;
    }

    pub fn isLoopLayer(self: Config, layer_idx: usize) bool {
        return self.loop_num_passes > 1 and layer_idx >= self.loop_start and layer_idx < self.loop_end;
    }

    pub fn loopSpan(self: Config) usize {
        if (self.loop_end <= self.loop_start) return 0;
        return self.loop_end - self.loop_start;
    }

    pub fn totalVisits(self: Config) usize {
        const span = self.loopSpan();
        if (self.loop_num_passes <= 1 or span == 0) return self.num_hidden_layers;
        return self.num_hidden_layers + (self.loop_num_passes - 1) * span;
    }

    pub fn qDim(self: Config) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub fn kvDim(self: Config) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub fn populateDefaultLocalMask(self: *Config) void {
        var mask: u64 = 0;
        const blk = @max(@as(usize, 1), self.n_layers_per_attn_res_block);
        for (0..@min(self.num_hidden_layers, 64)) |l| {
            if (((l + 1) % blk) != 0) mask |= (@as(u64, 1) << @intCast(l));
        }
        self.local_layer_mask = mask;
        self.local_layer_mask_set = true;
    }

    /// Builds the exact looped execution visit schedule (`48` visits for stock Inkling-2-Mini:
    /// layers `0..5`, then `6..17` × `3` passes with cross-pass messages on passes `1, 2`, then `18..23`).
    pub fn buildVisitSchedule(self: Config, allocator: Allocator) ![]VisitEntry {
        const total = self.totalVisits();
        const out = try allocator.alloc(VisitEntry, total);
        var idx: usize = 0;
        const pre_end = @min(self.loop_start, self.num_hidden_layers);
        for (0..pre_end) |l| {
            out[idx] = .{
                .layer_idx = l,
                .pass_idx = 0,
                .has_msgs = false,
                .is_boundary = self.isBlockBoundary(l),
                .is_sliding = self.isSlidingLayer(l),
            };
            idx += 1;
        }
        const span_end = @min(self.loop_end, self.num_hidden_layers);
        if (self.loop_num_passes > 0 and span_end > pre_end) {
            for (0..self.loop_num_passes) |p| {
                for (pre_end..span_end) |l| {
                    out[idx] = .{
                        .layer_idx = l,
                        .pass_idx = p,
                        .has_msgs = (p > 0),
                        .is_boundary = self.isBlockBoundary(l),
                        .is_sliding = self.isSlidingLayer(l),
                    };
                    idx += 1;
                }
            }
        }
        for (span_end..self.num_hidden_layers) |l| {
            out[idx] = .{
                .layer_idx = l,
                .pass_idx = 0,
                .has_msgs = false,
                .is_boundary = self.isBlockBoundary(l),
                .is_sliding = self.isSlidingLayer(l),
            };
            idx += 1;
        }
        std.debug.assert(idx == total);
        return out;
    }

    pub fn validate(self: Config) !void {
        if (self.hidden_size == 0 or self.num_hidden_layers == 0 or self.vocab_size == 0) {
            return error.InvalidInkling2Config;
        }
        if ((self.hidden_size % 16) != 0 or (self.intermediate_size % 16) != 0) {
            return error.InvalidInkling2Config;
        }
        if (self.n_routed_experts == 0 or self.num_experts_per_tok == 0 or self.num_experts_per_tok > self.n_routed_experts) {
            return error.InvalidInkling2Config;
        }
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or
            (self.num_attention_heads % self.num_key_value_heads) != 0)
        {
            return error.InvalidInkling2Config;
        }
        if (self.loop_end > self.num_hidden_layers or self.loop_start > self.loop_end) {
            return error.InvalidInkling2Config;
        }
        if (self.loop_num_passes == 0) return error.InvalidInkling2Config;
    }
};

fn jsonUsize(obj: std.json.ObjectMap, key: []const u8) ?usize {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| if (i >= 0) @intCast(i) else null,
        .float => |f| if (f >= 0.0 and std.math.isFinite(f)) @intFromFloat(f) else null,
        else => null,
    };
}

fn jsonF32(obj: std.json.ObjectMap, key: []const u8) ?f32 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

/// Parses a HuggingFace `thinkingmachines/Inkling-2-Mini` `config.json` (nested `text_config` or flat).
pub fn parseConfigJson(allocator: Allocator, json_bytes: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidInkling2Config;
    const root = parsed.value.object;
    const tc: std.json.ObjectMap = if (root.get("text_config")) |tv|
        if (tv == .object) tv.object else root
    else
        root;

    var cfg = Config{};
    if (jsonUsize(tc, "vocab_size")) |v| {
        cfg.padded_vocab_size = v;
        if (tc.get("unpadded_vocab_size") == null) cfg.vocab_size = v;
    }
    if (jsonUsize(tc, "unpadded_vocab_size")) |v| cfg.vocab_size = v;
    if (jsonUsize(tc, "hidden_size")) |v| cfg.hidden_size = v;
    if (jsonUsize(tc, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
    if (jsonUsize(tc, "num_attention_heads")) |v| cfg.num_attention_heads = v;
    if (jsonUsize(tc, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
    if (jsonUsize(tc, "head_dim")) |v| cfg.head_dim = v;
    if (jsonUsize(tc, "d_rel")) |v| cfg.d_rel = v;
    if (jsonUsize(tc, "rel_extent")) |v| cfg.rel_extent = v;
    if (jsonUsize(tc, "sliding_window_size")) |v| cfg.sliding_window_size = v;
    if (jsonUsize(tc, "log_scaling_n_floor")) |v| cfg.log_scaling_n_floor = v;
    if (jsonF32(tc, "log_scaling_alpha")) |v| cfg.log_scaling_alpha = v;
    if (jsonF32(tc, "qk_l2_clip_threshold")) |v| cfg.qk_l2_clip_threshold = v;
    if (jsonF32(tc, "rel_l2_clip_threshold")) |v| cfg.rel_l2_clip_threshold = v;
    if (jsonUsize(tc, "sconv_kernel_size")) |v| cfg.sconv_kernel_size = v;
    if (jsonF32(tc, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
    if (jsonUsize(tc, "n_layers_per_attn_res_block")) |v| cfg.n_layers_per_attn_res_block = v;
    if (jsonUsize(tc, "n_routed_experts")) |v| cfg.n_routed_experts = v;
    if (jsonUsize(tc, "num_experts_per_tok")) |v| cfg.num_experts_per_tok = v;
    if (jsonUsize(tc, "intermediate_size")) |v| cfg.intermediate_size = v;
    if (jsonF32(tc, "mlp_gate_softcap")) |v| cfg.mlp_gate_softcap = v;
    if (jsonF32(tc, "mlp_up_softcap")) |v| cfg.mlp_up_softcap = v;
    if (jsonF32(tc, "final_logit_softcapping")) |v| cfg.final_logit_softcapping = v;
    if (jsonF32(tc, "route_scale")) |v| cfg.route_scale = v;
    if (jsonUsize(tc, "eos_token_id")) |v| cfg.eos_token_id = @intCast(v);
    if (jsonUsize(root, "eos_token_id")) |v| cfg.eos_token_id = @intCast(v);

    if (tc.get("loop_config")) |lc_val| {
        if (lc_val == .object) {
            const lc = lc_val.object;
            if (jsonUsize(lc, "core_start")) |v| cfg.loop_start = v;
            if (jsonUsize(lc, "core_end")) |v| cfg.loop_end = v;
            if (jsonUsize(lc, "num_passes")) |v| cfg.loop_num_passes = v;
            if (jsonUsize(lc, "gate_rank")) |v| cfg.loop_gate_rank = v;
        }
    }

    if (tc.get("local_layer_ids")) |ll_val| {
        if (ll_val == .array) {
            var mask: u64 = 0;
            for (ll_val.array.items) |it| {
                if (it == .integer and it.integer >= 0 and it.integer < 64) {
                    mask |= (@as(u64, 1) << @intCast(it.integer));
                }
            }
            cfg.local_layer_mask = mask;
            cfg.local_layer_mask_set = true;
        }
    }
    if (!cfg.local_layer_mask_set) cfg.populateDefaultLocalMask();
    try cfg.validate();
    return cfg;
}

test "inkling2_config parses official thinkingmachines/Inkling-2-Mini config and builds 48-visit schedule" {
    const sample =
        \\{
        \\  "architectures": ["Inkling2LoopForConditionalGeneration"],
        \\  "model_type": "inkling2_loop",
        \\  "eos_token_id": 200006,
        \\  "text_config": {
        \\    "hidden_size": 2304,
        \\    "num_hidden_layers": 24,
        \\    "vocab_size": 201024,
        \\    "unpadded_vocab_size": 200058,
        \\    "num_attention_heads": 24,
        \\    "num_key_value_heads": 8,
        \\    "head_dim": 128,
        \\    "local_layer_ids": [0,1,2,3,4,6,7,8,9,10,12,13,14,15,16,18,19,20,21,22],
        \\    "n_layers_per_attn_res_block": 6,
        \\    "n_routed_experts": 128,
        \\    "num_experts_per_tok": 8,
        \\    "intermediate_size": 1152,
        \\    "mlp_gate_softcap": 4.0,
        \\    "mlp_up_softcap": 25.0,
        \\    "final_logit_softcapping": 30.0,
        \\    "route_scale": 8.0,
        \\    "loop_config": { "core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64 }
        \\  }
        \\}
    ;
    const cfg = try parseConfigJson(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(usize, 24), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(usize, 2304), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 200_058), cfg.vocab_size);
    try std.testing.expectEqual(@as(usize, 201_024), cfg.padded_vocab_size);
    try std.testing.expectEqual(@as(usize, 48), cfg.totalVisits());
    try std.testing.expect(cfg.isSlidingLayer(0));
    try std.testing.expect(cfg.isFullAttnLayer(5));
    try std.testing.expect(cfg.isFullAttnLayer(11));
    try std.testing.expect(cfg.isFullAttnLayer(17));
    try std.testing.expect(cfg.isFullAttnLayer(23));
    try std.testing.expect(cfg.isLoopLayer(6));
    try std.testing.expect(cfg.isLoopLayer(17));
    try std.testing.expect(!cfg.isLoopLayer(5));
    try std.testing.expect(!cfg.isLoopLayer(18));

    const sched = try cfg.buildVisitSchedule(std.testing.allocator);
    defer std.testing.allocator.free(sched);
    try std.testing.expectEqual(@as(usize, 48), sched.len);
    // Pass 0: 0..17 (no messages)
    try std.testing.expectEqual(@as(usize, 6), sched[6].layer_idx);
    try std.testing.expectEqual(@as(usize, 0), sched[6].pass_idx);
    try std.testing.expect(!sched[6].has_msgs);
    // Pass 1: 6..17 (has_msgs = true)
    try std.testing.expectEqual(@as(usize, 6), sched[18].layer_idx);
    try std.testing.expectEqual(@as(usize, 1), sched[18].pass_idx);
    try std.testing.expect(sched[18].has_msgs);
    // Pass 2: 6..17 (has_msgs = true)
    try std.testing.expectEqual(@as(usize, 17), sched[41].layer_idx);
    try std.testing.expectEqual(@as(usize, 2), sched[41].pass_idx);
    try std.testing.expect(sched[41].has_msgs);
    // Tail: 18..23
    try std.testing.expectEqual(@as(usize, 18), sched[42].layer_idx);
    try std.testing.expect(!sched[42].has_msgs);
    try std.testing.expectEqual(@as(usize, 23), sched[47].layer_idx);

    try std.testing.expect(isFrozenBodyProjection("model.llm.layers.0.attn.wq_du.weight"));
    try std.testing.expect(isFrozenBodyProjection("model.visual.proj_out.weight"));
    try std.testing.expect(!isFrozenBodyProjection("model.llm.layers.0.mlp.experts.w13_weight"));

    try std.testing.expect(isPlain8DenseProjection("model.llm.unembed.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.llm.layers.0.attn.wq_du.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.llm.layers.5.attn.wk_dv.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.llm.layers.11.attn.wv_dv.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.llm.layers.17.attn.wo_ud.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.llm.layers.23.attn.gate_attn.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.embed.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.embed_norm.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.layers.0.attn_norm.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.layers.0.attn.wr_du.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.layers.0.attn.attn_sink_proj.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.layers.0.mlp.gate.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.layers.6.controllers.attn.down_weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.attn_res.attn_queries.0"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.middle_cycle_cross_pass_queries"));
    try std.testing.expect(!isPlain8DenseProjection("model.llm.layers.5.attn.k_sconv.weight_proj"));
    try std.testing.expect(!isPlain8DenseProjection("model.visual.proj_out.weight"));
    try std.testing.expect(!isPlain8DenseProjection("mtp.fuse_weight"));
}
