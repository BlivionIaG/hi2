// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Qwen4-35B-A3B configuration, `config.json` parser, HI2 v7 rate ladders
//! (`3.9`, `3.75`, `3.5`, and `2.75 bpw`), projection protection, and per-codec QAD LR map.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const CID_U24_TRI_K2: u8 = 1;
pub const CID_U24_TRI_K2P25: u8 = 33;
pub const CID_U24_TRI_K2P5: u8 = 2;
pub const CID_U24_TRI_K2P75: u8 = 5;
pub const CID_U24_TRI_K3: u8 = 6;
pub const CID_U24_TRI_K4: u8 = 9;
pub const CID_U24_TRI_K4P25: u8 = 10;
pub const CID_U24_P3SUM_K3P25: u8 = 17;
pub const CID_U24_P3SUM_K3P5: u8 = 38;
pub const CID_U24_P3SUM_K3P75: u8 = 18;
pub const CID_PLAIN8: u8 = 23;

/// Routed-expert uniform codec ladder for the `3.9 bpw` HI2 v7 recipe
/// (target knapsack mean `3.69` code bpw; top 1-2% outlier experts -> `plain8`).
pub const LADDER_390 = [_]u8{
    CID_U24_TRI_K3,
    CID_U24_P3SUM_K3P25,
    CID_U24_P3SUM_K3P5,
    CID_U24_P3SUM_K3P75,
    CID_U24_TRI_K4,
    CID_U24_TRI_K4P25,
    CID_PLAIN8,
};

/// Routed-expert uniform codec ladder for the `3.75 bpw` HI2 v7 recipe
/// (target knapsack mean `3.75` code bpw; top 2.0% outlier experts -> `plain8`;
/// removes `3.00 bpw` floor and unlocks `4.25 bpw` `cid=10`).
pub const LADDER_375 = [_]u8{
    CID_U24_P3SUM_K3P25,
    CID_U24_P3SUM_K3P5,
    CID_U24_P3SUM_K3P75,
    CID_U24_TRI_K4,
    CID_U24_TRI_K4P25,
    CID_PLAIN8,
};

/// Routed-expert uniform codec ladder for the `3.5 bpw` HI2 v7 recipe
/// (target knapsack mean `3.27` code bpw; top 1% outlier experts -> `plain8`).
pub const LADDER_350 = [_]u8{
    CID_U24_TRI_K2P75,
    CID_U24_TRI_K3,
    CID_U24_P3SUM_K3P25,
    CID_U24_P3SUM_K3P5,
    CID_U24_P3SUM_K3P75,
    CID_PLAIN8,
};

/// Routed-expert uniform codec ladder for the `2.75 bpw` HI2 v7 recipe
/// (target knapsack mean `2.55` code bpw; top 1% outlier experts -> `plain8`).
pub const LADDER_275 = [_]u8{
    CID_U24_TRI_K2,
    CID_U24_TRI_K2P25,
    CID_U24_TRI_K2P5,
    CID_U24_TRI_K2P75,
    CID_U24_TRI_K3,
    CID_U24_P3SUM_K3P25,
    CID_PLAIN8,
};

pub const Recipe = enum {
    bpw_390,
    bpw_375,
    bpw_350,
    bpw_275,

    pub fn parse(s: []const u8) !Recipe {
        if (std.mem.eql(u8, s, "3.9") or std.mem.eql(u8, s, "3.90") or std.mem.eql(u8, s, "390")) return .bpw_390;
        if (std.mem.eql(u8, s, "3.75") or std.mem.eql(u8, s, "375")) return .bpw_375;
        if (std.mem.eql(u8, s, "3.5") or std.mem.eql(u8, s, "3.50") or std.mem.eql(u8, s, "350")) return .bpw_350;
        if (std.mem.eql(u8, s, "2.75") or std.mem.eql(u8, s, "275")) return .bpw_275;
        return error.UnsupportedQwen4Recipe;
    }

    pub fn name(self: Recipe) []const u8 {
        return switch (self) {
            .bpw_390 => "3.9bpw",
            .bpw_375 => "3.75bpw",
            .bpw_350 => "3.5bpw",
            .bpw_275 => "2.75bpw",
        };
    }

    pub fn ladder(self: Recipe) []const u8 {
        return switch (self) {
            .bpw_390 => &LADDER_390,
            .bpw_375 => &LADDER_375,
            .bpw_350 => &LADDER_350,
            .bpw_275 => &LADDER_275,
        };
    }

    pub fn routedMeanTargetBpw(self: Recipe) f64 {
        return switch (self) {
            .bpw_390 => 3.69,
            .bpw_375 => 3.75,
            .bpw_350 => 3.27,
            .bpw_275 => 2.55,
        };
    }

    pub fn outlierPromoteFrac(self: Recipe) f64 {
        return switch (self) {
            .bpw_390 => 0.015, // top 1-2% outlier experts -> plain8
            .bpw_375 => 0.020, // top 2.0% worst-Fisher outlier experts -> plain8
            .bpw_350 => 0.010, // top 1% outlier experts -> plain8
            .bpw_275 => 0.010, // top 1% outlier experts -> plain8
        };
    }

    pub fn defaultLrNorm(self: Recipe) f32 {
        return switch (self) {
            .bpw_390 => 5e-5,
            .bpw_375 => 7.5e-5,
            .bpw_350 => 1e-4,
            .bpw_275 => 1.5e-4,
        };
    }

    pub fn defaultLrCb(self: Recipe) f32 {
        return switch (self) {
            .bpw_390 => 5e-3,
            .bpw_375 => 7.5e-3,
            .bpw_350 => 1e-2,
            .bpw_275 => 1.5e-2,
        };
    }
};

/// Returns the per-projection scale learning rate for a given HI2 v7 codec ID
/// under `recipe` (`plain8` stays strictly frozen at `0.0`).
pub fn lrForCodec(cid: u8, bpw_x100: u16, recipe: Recipe) f32 {
    if (cid == CID_PLAIN8) return 0.0;
    return switch (recipe) {
        .bpw_390 => if (bpw_x100 >= 400) 5e-5 else 1e-4,
        .bpw_375 => if (bpw_x100 >= 400) 5e-5 else 1e-4,
        .bpw_350 => if (bpw_x100 >= 300) 1e-4 else 3e-4,
        .bpw_275 => if (bpw_x100 >= 275) 1.5e-4 else 4e-4,
    };
}

/// Returns true for the exact 251 safe dense + `lm_head` projections exported as
/// `hi2v7` `plain8` (`cid=23`, `rot_in=128`, `rot_out=1`, `k_out=0`, `blk_k=0`):
///   - `lm_head.weight` (1)
///   - `linear_attn.{in_proj_qkv,in_proj_z,out_proj}.weight` (30 x 3 = 90)
///   - `self_attn.{q_proj,k_proj,v_proj,o_proj}.weight` (10 x 4 = 40)
///   - `mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight` (40 x 3 = 120)
/// All other tensors (a/b/conv/norm/A_log/dt_bias, indexer/q_norm/k_norm, router,
/// shared_expert_gate, hyper_connection, PLE conv/proj/norms, vision, MTP) stay BF16.
pub fn isPlain8DenseProjection(tensor_name: []const u8) bool {
    if (std.mem.eql(u8, tensor_name, "lm_head.weight")) return true;
    const suffixes = [_][]const u8{
        ".linear_attn.in_proj_qkv.weight",
        ".linear_attn.in_proj_z.weight",
        ".linear_attn.out_proj.weight",
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.shared_expert.gate_proj.weight",
        ".mlp.shared_expert.up_proj.weight",
        ".mlp.shared_expert.down_proj.weight",
    };
    for (suffixes) |suf| {
        if (std.mem.endsWith(u8, tensor_name, suf)) return true;
    }
    return false;
}

/// Returns true for projections kept strictly `plain8` / FP16-frozen in Qwen4:
/// GDN (30L), QSA (10L), router, shared expert, hyper-connection mixers, and PLE.
pub fn isFrozenBodyProjection(tensor_name: []const u8) bool {
    const markers = [_][]const u8{
        "linear_attn.",
        "self_attn.",
        "shared_expert.",
        "mlp.gate.",
        "shared_expert_gate",
        "hyper_connection",
        ".ple.",
        "embed_tokens",
        "lm_head",
        "mtp.",
        "visual.",
    };
    for (markers) |m| {
        if (std.mem.indexOf(u8, tensor_name, m) != null) return true;
    }
    return false;
}

/// Qwen4-35B-A3B architectural configuration matching `Qwen/Qwen4-35B-A3B`.
pub const Config = struct {
    vocab_size: usize = 248_320,
    hidden_size: usize = 2048,
    num_hidden_layers: usize = 40,
    num_experts: usize = 256,
    num_experts_per_tok: usize = 8,
    moe_intermediate_size: usize = 512,
    shared_expert_intermediate_size: usize = 512,
    hc_count: usize = 4,
    hc_lowrank: usize = 256,

    num_attention_heads: usize = 16,
    num_key_value_heads: usize = 2,
    head_dim: usize = 256,
    rotary_dim: usize = 64,
    partial_rotary_factor: f32 = 0.25,
    rope_theta: f32 = 10_000_000.0,
    full_attention_interval: usize = 4,
    full_attn_layer_mask: u64 = 0,

    indexer_budget: usize = 2048,
    indexer_compress_ratio: usize = 4,
    indexer_head_dim: usize = 128,
    indexer_kv_heads: usize = 1,
    indexer_n_heads: usize = 4,

    linear_conv_kernel_dim: usize = 4,
    linear_key_head_dim: usize = 128,
    linear_num_key_heads: usize = 16,
    linear_num_value_heads: usize = 32,
    linear_value_head_dim: usize = 128,

    /// 1-indexed PLE layer ID (`2` -> 0-indexed `layer_idx == 1`).
    ple_layer_id_1idx: usize = 2,
    ple_embed_dim: usize = 2048,
    ple_conv_kernel_size: usize = 4,
    ngram_size: usize = 3,
    ngram_vocab_size_base: u64 = 10_000_000,
    heads_per_ngram: usize = 8,
    split_ngram_parts: usize = 128,
    make_ngram_vocab_size_divisible_by: usize = 512,

    rms_norm_eps: f32 = 1.0e-6,
    norm_topk_prob: bool = true,
    eos_token_id: u32 = 248_044,
    bos_token_id: u32 = 248_044,
    output_gate_is_silu: bool = false,
    tie_word_embeddings: bool = false,
    hi2_rot_in: u16 = 128,

    pub fn hcHidden(self: Config) usize {
        return self.hc_count * self.hidden_size;
    }

    pub fn gdnKDim(self: Config) usize {
        return self.linear_num_key_heads * self.linear_key_head_dim;
    }

    pub fn gdnVDim(self: Config) usize {
        return self.linear_num_value_heads * self.linear_value_head_dim;
    }

    pub fn gdnConvDim(self: Config) usize {
        return 2 * self.gdnKDim() + self.gdnVDim();
    }

    pub fn isFullAttnLayer(self: Config, layer_idx: usize) bool {
        if (layer_idx < 64 and self.full_attn_layer_mask != 0) {
            return (self.full_attn_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
        }
        return ((layer_idx + 1) % @max(@as(usize, 1), self.full_attention_interval)) == 0;
    }

    pub fn isPleLayer(self: Config, layer_idx: usize) bool {
        return self.ple_layer_id_1idx != 0 and (layer_idx + 1) == self.ple_layer_id_1idx;
    }

    /// Fails closed when `seq_len` exceeds `indexer_budget` because the CPU
    /// reference QSA helper attends densely without sparse indexer selection.
    pub fn enforceQsaIndexerBudget(self: Config, seq_len: usize) !void {
        if (seq_len > self.indexer_budget) return error.SeqLenExceedsIndexerBudget;
    }

    pub fn populateDefaultFullMask(self: *Config) void {
        var mask: u64 = 0;
        for (0..@min(self.num_hidden_layers, 64)) |l| {
            if (((l + 1) % @max(@as(usize, 1), self.full_attention_interval)) == 0) {
                mask |= (@as(u64, 1) << @intCast(l));
            }
        }
        self.full_attn_layer_mask = mask;
    }

    pub fn validate(self: Config) !void {
        if (self.hidden_size == 0 or self.num_hidden_layers == 0 or self.vocab_size == 0) {
            return error.InvalidQwen4Config;
        }
        if (self.hc_count == 0 or self.hc_lowrank == 0) return error.InvalidQwen4Config;
        if (self.num_experts == 0 or self.num_experts_per_tok == 0 or self.num_experts_per_tok > self.num_experts) {
            return error.InvalidQwen4Config;
        }
        if (self.moe_intermediate_size == 0 or (self.moe_intermediate_size % 16) != 0) {
            return error.InvalidQwen4Config;
        }
        if ((self.hidden_size % 16) != 0) return error.InvalidQwen4Config;
        if (self.linear_num_key_heads == 0 or self.linear_num_value_heads == 0 or
            (self.linear_num_value_heads % self.linear_num_key_heads) != 0)
        {
            return error.InvalidQwen4Config;
        }
        if (self.num_attention_heads == 0 or self.num_key_value_heads == 0 or
            (self.num_attention_heads % self.num_key_value_heads) != 0)
        {
            return error.InvalidQwen4Config;
        }
        if (self.rotary_dim > self.head_dim or (self.rotary_dim % 2) != 0) {
            return error.InvalidQwen4Config;
        }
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

fn jsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => null,
    };
}

/// Parses a HuggingFace `config.json` (handling both flat and nested `text_config`).
pub fn parseConfigJson(allocator: Allocator, json_bytes: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidQwen4Config;
    const root = parsed.value.object;
    const tc: std.json.ObjectMap = if (root.get("text_config")) |tv|
        if (tv == .object) tv.object else root
    else
        root;

    var cfg = Config{};
    if (jsonUsize(tc, "vocab_size")) |v| cfg.vocab_size = v;
    if (jsonUsize(tc, "hidden_size")) |v| cfg.hidden_size = v;
    if (jsonUsize(tc, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
    if (jsonUsize(tc, "num_experts")) |v| cfg.num_experts = v;
    if (jsonUsize(tc, "num_experts_per_tok")) |v| cfg.num_experts_per_tok = v;
    if (jsonUsize(tc, "moe_intermediate_size")) |v| cfg.moe_intermediate_size = v;
    if (jsonUsize(tc, "shared_expert_intermediate_size")) |v| cfg.shared_expert_intermediate_size = v;
    if (jsonUsize(tc, "hc_count")) |v| cfg.hc_count = v;
    if (jsonUsize(tc, "hc_lowrank")) |v| cfg.hc_lowrank = v;
    if (jsonUsize(tc, "num_attention_heads")) |v| cfg.num_attention_heads = v;
    if (jsonUsize(tc, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
    if (jsonUsize(tc, "head_dim")) |v| cfg.head_dim = v;
    if (jsonF32(tc, "partial_rotary_factor")) |v| {
        cfg.partial_rotary_factor = v;
        cfg.rotary_dim = @intFromFloat(@round(@as(f32, @floatFromInt(cfg.head_dim)) * v));
    }
    if (jsonUsize(tc, "rotary_dim")) |v| cfg.rotary_dim = v;
    if (jsonF32(tc, "rope_theta")) |v| cfg.rope_theta = v;
    if (tc.get("rope_parameters")) |rp| {
        if (rp == .object) {
            if (jsonF32(rp.object, "rope_theta")) |v| cfg.rope_theta = v;
            if (jsonF32(rp.object, "partial_rotary_factor")) |v| {
                cfg.partial_rotary_factor = v;
                cfg.rotary_dim = @intFromFloat(@round(@as(f32, @floatFromInt(cfg.head_dim)) * v));
            }
        }
    }
    if (jsonUsize(tc, "full_attention_interval")) |v| cfg.full_attention_interval = v;
    if (jsonUsize(tc, "linear_conv_kernel_dim")) |v| cfg.linear_conv_kernel_dim = v;
    if (jsonUsize(tc, "linear_key_head_dim")) |v| cfg.linear_key_head_dim = v;
    if (jsonUsize(tc, "linear_num_key_heads")) |v| cfg.linear_num_key_heads = v;
    if (jsonUsize(tc, "linear_num_value_heads")) |v| cfg.linear_num_value_heads = v;
    if (jsonUsize(tc, "linear_value_head_dim")) |v| cfg.linear_value_head_dim = v;
    if (jsonUsize(tc, "indexer_budget")) |v| cfg.indexer_budget = v;
    if (jsonUsize(tc, "indexer_compress_ratio")) |v| cfg.indexer_compress_ratio = v;
    if (jsonUsize(tc, "indexer_head_dim")) |v| cfg.indexer_head_dim = v;
    if (jsonUsize(tc, "indexer_kv_heads")) |v| cfg.indexer_kv_heads = v;
    if (jsonUsize(tc, "indexer_n_heads")) |v| cfg.indexer_n_heads = v;
    if (jsonUsize(tc, "ple_embed_dim")) |v| cfg.ple_embed_dim = v;
    if (jsonUsize(tc, "ple_conv_kernel_size")) |v| cfg.ple_conv_kernel_size = v;
    if (jsonUsize(tc, "ngram_size")) |v| cfg.ngram_size = v;
    if (jsonUsize(tc, "ngram_vocab_size_base")) |v| cfg.ngram_vocab_size_base = @intCast(v);
    if (jsonUsize(tc, "heads_per_ngram")) |v| cfg.heads_per_ngram = v;
    if (jsonUsize(tc, "split_ngram_parts")) |v| cfg.split_ngram_parts = v;
    if (jsonUsize(tc, "make_ngram_vocab_size_divisible_by")) |v| cfg.make_ngram_vocab_size_divisible_by = v;
    if (jsonF32(tc, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
    if (jsonBool(tc, "norm_topk_prob")) |v| cfg.norm_topk_prob = v;
    if (jsonBool(tc, "tie_word_embeddings")) |v| cfg.tie_word_embeddings = v;
    if (jsonUsize(tc, "eos_token_id")) |v| cfg.eos_token_id = @intCast(v);
    if (jsonUsize(root, "eos_token_id")) |v| cfg.eos_token_id = @intCast(v);
    if (jsonUsize(tc, "bos_token_id")) |v| cfg.bos_token_id = @intCast(v);
    if (tc.get("output_gate_type")) |og| {
        if (og == .string) cfg.output_gate_is_silu = std.mem.eql(u8, og.string, "silu");
    }
    if (tc.get("ple_layer_ids")) |pids| {
        if (pids == .array and pids.array.items.len > 0) {
            if (pids.array.items[0] == .integer and pids.array.items[0].integer > 0) {
                cfg.ple_layer_id_1idx = @intCast(pids.array.items[0].integer);
            }
        }
    } else if (jsonUsize(tc, "ple_layer_id")) |pid| {
        cfg.ple_layer_id_1idx = pid;
    }

    if (tc.get("layer_types")) |lt| {
        if (lt == .array and lt.array.items.len > 0) {
            var mask: u64 = 0;
            for (lt.array.items, 0..) |item, l| {
                if (l >= 64) break;
                if (item == .string and std.mem.eql(u8, item.string, "full_attention")) {
                    mask |= (@as(u64, 1) << @intCast(l));
                }
            }
            cfg.full_attn_layer_mask = mask;
        }
    }
    if (cfg.full_attn_layer_mask == 0) cfg.populateDefaultFullMask();
    try cfg.validate();
    return cfg;
}

/// Counts exact routed expert promotions and returns the `plain8` cutoff count.
pub fn outlierPromoteCount(total_experts: usize, recipe: Recipe) usize {
    if (total_experts == 0) return 0;
    const raw: usize = @intFromFloat(@ceil(@as(f64, @floatFromInt(total_experts)) * recipe.outlierPromoteFrac()));
    return @max(@as(usize, 1), @min(total_experts, raw));
}

test "qwen4_config parses nested text_config, validates recipes, and maps LRs" {
    const sample =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "text_config": {
        \\    "vocab_size": 248320,
        \\    "hidden_size": 2048,
        \\    "num_hidden_layers": 40,
        \\    "num_experts": 256,
        \\    "num_experts_per_tok": 8,
        \\    "moe_intermediate_size": 512,
        \\    "shared_expert_intermediate_size": 512,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 256,
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "partial_rotary_factor": 0.25,
        \\    "rope_parameters": { "rope_theta": 10000000.0 },
        \\    "full_attention_interval": 4,
        \\    "ple_layer_ids": [2],
        \\    "output_gate_type": "sigmoid"
        \\  }
        \\}
    ;
    const cfg = try parseConfigJson(std.testing.allocator, sample);
    try std.testing.expectEqual(@as(usize, 40), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(usize, 64), cfg.rotary_dim);
    try std.testing.expectEqual(@as(usize, 8192), cfg.hcHidden());
    try std.testing.expect(cfg.isPleLayer(1));
    try std.testing.expect(!cfg.isPleLayer(0));
    try std.testing.expect(cfg.isFullAttnLayer(3));
    try std.testing.expect(!cfg.isFullAttnLayer(0));
    try std.testing.expect(!cfg.output_gate_is_silu);

    try std.testing.expectEqual(Recipe.bpw_375, try Recipe.parse("3.75"));
    try std.testing.expectEqual(Recipe.bpw_375, try Recipe.parse("375"));
    try std.testing.expectEqualStrings("3.75bpw", Recipe.bpw_375.name());
    try std.testing.expectEqualSlices(u8, &.{
        CID_U24_P3SUM_K3P25,
        CID_U24_P3SUM_K3P5,
        CID_U24_P3SUM_K3P75,
        CID_U24_TRI_K4,
        CID_U24_TRI_K4P25,
        CID_PLAIN8,
    }, Recipe.bpw_375.ladder());
    try std.testing.expectApproxEqAbs(@as(f64, 3.75), Recipe.bpw_375.routedMeanTargetBpw(), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 0.020), Recipe.bpw_375.outlierPromoteFrac(), 1e-9);
    try std.testing.expectEqual(@as(usize, 6), outlierPromoteCount(256, .bpw_375));
    try std.testing.expectEqual(@as(f32, 0.0), lrForCodec(CID_PLAIN8, 800, .bpw_375));
    try std.testing.expectEqual(@as(f32, 5e-5), lrForCodec(CID_U24_TRI_K4, 400, .bpw_375));
    try std.testing.expectEqual(@as(f32, 1e-4), lrForCodec(CID_U24_P3SUM_K3P5, 350, .bpw_375));
    try std.testing.expectEqual(@as(f32, 0.0), lrForCodec(CID_PLAIN8, 800, .bpw_390));
    try std.testing.expectEqual(@as(f32, 5e-5), lrForCodec(CID_U24_TRI_K4, 400, .bpw_390));
    try std.testing.expectEqual(@as(f32, 1e-4), lrForCodec(CID_U24_P3SUM_K3P5, 350, .bpw_390));
    try std.testing.expectEqual(@as(f32, 1e-4), lrForCodec(CID_U24_TRI_K3, 300, .bpw_350));
    try std.testing.expectEqual(@as(f32, 3e-4), lrForCodec(CID_U24_TRI_K2P75, 275, .bpw_350));
    try std.testing.expect(isFrozenBodyProjection("model.language_model.layers.0.linear_attn.out_proj.weight"));
    try std.testing.expect(!isFrozenBodyProjection("model.language_model.layers.0.mlp.experts.down.weight"));

    try std.testing.expect(isPlain8DenseProjection("lm_head.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.0.linear_attn.in_proj_qkv.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.0.linear_attn.in_proj_z.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.0.linear_attn.out_proj.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.3.self_attn.q_proj.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.3.self_attn.k_proj.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.3.self_attn.v_proj.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.3.self_attn.o_proj.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.0.mlp.shared_expert.up_proj.weight"));
    try std.testing.expect(isPlain8DenseProjection("model.language_model.layers.0.mlp.shared_expert.down_proj.weight"));

    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.0.linear_attn.in_proj_a.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.0.linear_attn.in_proj_b.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.0.linear_attn.conv1d.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.0.linear_attn.norm.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.0.linear_attn.A_log"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.0.linear_attn.dt_bias"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.3.self_attn.q_norm.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.3.self_attn.k_norm.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.3.self_attn.indexer.q_layernorm.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.3.self_attn.indexer.k_layernorm.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.0.mlp.gate.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.0.mlp.shared_expert_gate.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.language_model.layers.1.ple.key_proj.weight"));
    try std.testing.expect(!isPlain8DenseProjection("model.visual.patch_embed.proj.weight"));
    try std.testing.expect(!isPlain8DenseProjection("mtp.fc_embedding.weight"));
}
