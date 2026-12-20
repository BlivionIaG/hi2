// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! DeepSeek-V4.1 configuration and tensor-role mapping for the Zig QAD port.
//!
//! The source checkpoint has a top-level `config.json` with the language model
//! fields under `text_config` and the engram/PLE fields under `engram_config`.
//! This module deliberately parses only the fields the QAD layer/model runner
//! needs; it does not validate the inference runtime's full schema.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    InvalidConfig,
    UnsupportedModel,
    UnsupportedSharedExperts,
    UnsupportedCandidateBlockFiltering,
    MissingField,
    WrongFieldType,
};

pub const LayerKind = enum {
    dense,
    moe,
};

pub const Scoring = enum { sqrtsoftplus, sigmoid };
pub const TopkMethod = enum { noaux_tc, greedy };

/// One decoder layer's static description.
pub const LayerInfo = struct {
    index: usize,
    kind: LayerKind,
    compress_ratio: u32,
};

/// The subset of the layer config consumed by `qad_dsv41_layer`.
pub const LayerParams = struct {
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    o_lora_rank: usize,
    o_groups: usize,
    moe_intermediate_size: usize,
    num_shared_experts: usize,
    shared_intermediate_size: ?usize,
    num_experts: usize,
    top_k: usize,
    sliding_window: usize,
    rope_theta: f32,
    rms_norm_eps: f32,
    swiglu_limit: f32,
    routed_scaling_factor: f32,
    scoring: Scoring,
    norm_topk_prob: bool,
};

pub const Config = struct {
    vocab_size: usize = 0,
    hidden_size: usize = 0,
    intermediate_size: usize = 0,
    moe_intermediate_size: usize = 0,
    num_hidden_layers: usize = 0,
    num_attention_heads: usize = 0,
    num_key_value_heads: usize = 0,
    head_dim: usize = 0,
    qk_nope_head_dim: usize = 0,
    qk_rope_head_dim: usize = 0,
    v_head_dim: usize = 0,
    q_lora_rank: usize = 0,
    kv_lora_rank: usize = 0,
    /// Total grouped output rank across `o_groups`; HF config.json stores the
    /// per-group rank and `parse` multiplies it by `o_groups`.
    o_lora_rank: usize = 0,
    o_groups: usize = 0,
    n_routed_experts: usize = 0,
    n_shared_experts: usize = 1,
    num_experts_per_tok: usize = 0,
    shared_intermediate_size: usize = 0,
    first_k_dense_replace: usize = 0,
    sliding_window: usize = 0,
    max_position_embeddings: usize = 0,
    rope_theta: f32 = 10000.0,
    /// DeepSeek-V4.1 uses a different base for compressed-KV layers
    /// (`compress_ratio > 0`) than for pure sliding-window layers.
    compress_rope_theta: f32 = 160000.0,
    /// Legacy flat `rope_scaling` view (older checkpoints ship a single dict
    /// shared by all layer types).
    rope_scaling_factor: f32 = 1.0,
    rope_scaling_beta_fast: f32 = 32.0,
    rope_scaling_beta_slow: f32 = 1.0,
    rope_original_max_position_embeddings: usize = 0,
    /// Per-layer-type YaRN parameters. Newer checkpoints nest
    /// `{"main": {...}, "compress": {...}}`; SWA-only layers use plain RoPE.
    rope_main_factor: f32 = 1.0,
    rope_main_beta_fast: f32 = 32.0,
    rope_main_beta_slow: f32 = 1.0,
    rope_main_original_max_position_embeddings: usize = 0,
    rope_compress_factor: f32 = 1.0,
    rope_compress_beta_fast: f32 = 32.0,
    rope_compress_beta_slow: f32 = 1.0,
    rope_compress_original_max_position_embeddings: usize = 0,
    rope_magnitude: f32 = 1.0,
    /// Hyper-connection (mHC) geometry and gate constants.
    hc_mult: usize = 4,
    hc_sinkhorn_iters: usize = 20,
    hc_eps: f32 = 1e-6,
    hc_post_alpha: f32 = 2.0,
    rms_norm_eps: f32 = 1e-6,
    swiglu_limit: f32 = 0.0,
    routed_scaling_factor: f32 = 0.0,
    norm_topk_prob: bool = true,
    scoring: Scoring = .sqrtsoftplus,
    topk_method: TopkMethod = .noaux_tc,
    tie_word_embeddings: bool = false,
    /// Sparse-MLA lightning indexer config. `0` means not specified by the
    /// checkpoint; the model runner may infer the dimensions from dense/QAD
    /// indexer tensors before enabling sparse MLA.
    index_topk: usize = 0,
    index_n_heads: usize = 0,
    index_head_dim: usize = 0,
    eps_owner: Allocator,
    compress_ratios: []u32 = &.{},
    layer_kinds: []LayerKind = &.{},
    kv_source_layer_ids: []usize = &.{},
    index_source_layer_ids: []usize = &.{},
    candidate_source_layer_id: isize = -1,
    candidate_topk_blocks: usize = 0,
    candidate_block_size: usize = 0,

    pub fn deinit(self: *Config) void {
        self.eps_owner.free(self.compress_ratios);
        self.eps_owner.free(self.layer_kinds);
        self.eps_owner.free(self.kv_source_layer_ids);
        self.eps_owner.free(self.index_source_layer_ids);
        self.* = undefined;
    }

    pub fn hasKvSourceList(self: *const Config) bool {
        return self.kv_source_layer_ids.len > 0;
    }

    pub fn isKvSourceLayer(self: *const Config, index: usize) bool {
        for (self.kv_source_layer_ids) |id| {
            if (id == index) return true;
        }
        return false;
    }

    pub fn kvSourceForLayer(self: *const Config, index: usize) ?usize {
        var best: ?usize = null;
        for (self.kv_source_layer_ids) |id| {
            if (id <= index and (best == null or id > best.?)) best = id;
        }
        return best;
    }

    pub fn hasIndexSourceList(self: *const Config) bool {
        return self.index_source_layer_ids.len > 0;
    }

    pub fn isIndexSourceLayer(self: *const Config, index: usize) bool {
        for (self.index_source_layer_ids) |id| {
            if (id == index) return true;
        }
        return false;
    }

    pub fn indexSourceForLayer(self: *const Config, index: usize) ?usize {
        var best: ?usize = null;
        for (self.index_source_layer_ids) |id| {
            if (id <= index and (best == null or id > best.?)) best = id;
        }
        return best;
    }

    /// Guard against V4.1 two-level candidate block filtering (`candidate_source_layer_id`).
    /// When `num_blocks <= candidate_topk_blocks` (e.g. `seq_len <= 16384` for V4.1's
    /// 2048 blocks x 8), every reachable block fits and no masking occurs; if `seq_len`
    /// exceeds that cap, fail fast rather than silently diverging from reference.
    pub fn validateCandidateSeqLen(self: *const Config, seq_len: usize) !void {
        if (self.candidate_source_layer_id < 0 or self.candidate_topk_blocks == 0 or self.candidate_block_size == 0) {
            return;
        }
        const cand_src: usize = @intCast(self.candidate_source_layer_id);
        for (0..self.num_hidden_layers) |li| {
            if (li <= cand_src) continue;
            const ratio: usize = @intCast(self.layer(li).compress_ratio);
            if (ratio == 0) continue;
            const g = seq_len / ratio;
            const num_blocks = (g + self.candidate_block_size - 1) / self.candidate_block_size;
            if (num_blocks > self.candidate_topk_blocks) {
                return Error.UnsupportedCandidateBlockFiltering;
            }
        }
    }

    pub fn layer(self: *const Config, index: usize) LayerInfo {
        return .{
            .index = index,
            .kind = if (index < self.layer_kinds.len) self.layer_kinds[index] else .moe,
            .compress_ratio = if (index < self.compress_ratios.len) self.compress_ratios[index] else 0,
        };
    }

    pub fn isMoeLayer(self: *const Config, index: usize) bool {
        return self.layer(index).kind == .moe;
    }

    pub fn hcDim(self: *const Config) usize {
        return self.hc_mult * self.hidden_size;
    }

    pub fn mixHc(self: *const Config) usize {
        return (2 + self.hc_mult) * self.hc_mult;
    }

    pub const RopeParams = struct {
        theta: f32,
        factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        original_max_position_embeddings: usize,
        magnitude: f32,
    };

    /// Rotary parameters for a decoder layer, mirroring the vLLM DSV4.1
    /// routing: compressed-KV layers (`compress_ratio > 0`) use
    /// `compress_rope_theta` and YaRN; pure sliding-window layers use plain
    /// RoPE with factor 1.
    pub fn ropeParams(self: *const Config, index: usize) RopeParams {
        const info = self.layer(index);
        if (info.compress_ratio > 0) {
            return .{
                .theta = self.compress_rope_theta,
                .factor = self.rope_compress_factor,
                .beta_fast = self.rope_compress_beta_fast,
                .beta_slow = self.rope_compress_beta_slow,
                .original_max_position_embeddings = if (self.rope_compress_original_max_position_embeddings > 0)
                    self.rope_compress_original_max_position_embeddings
                else if (self.max_position_embeddings > 0)
                    self.max_position_embeddings
                else
                    65_536,
                .magnitude = self.rope_magnitude,
            };
        }
        return .{
            .theta = self.rope_theta,
            .factor = self.rope_main_factor,
            .beta_fast = self.rope_main_beta_fast,
            .beta_slow = self.rope_main_beta_slow,
            .original_max_position_embeddings = if (self.rope_main_original_max_position_embeddings > 0)
                self.rope_main_original_max_position_embeddings
            else if (self.max_position_embeddings > 0)
                self.max_position_embeddings
            else
                1_048_576,
            .magnitude = self.rope_magnitude,
        };
    }

    pub fn layerParams(self: *const Config) LayerParams {
        return .{
            .hidden_size = self.hidden_size,
            .num_heads = self.num_attention_heads,
            .num_kv_heads = self.num_key_value_heads,
            .qk_nope_head_dim = self.qk_nope_head_dim,
            .qk_rope_head_dim = self.qk_rope_head_dim,
            .v_head_dim = self.v_head_dim,
            .q_lora_rank = self.q_lora_rank,
            .kv_lora_rank = self.kv_lora_rank,
            .o_lora_rank = self.o_lora_rank,
            .o_groups = self.o_groups,
            .moe_intermediate_size = self.moe_intermediate_size,
            .num_shared_experts = self.n_shared_experts,
            .shared_intermediate_size = if (self.shared_intermediate_size == 0)
                null
            else
                self.shared_intermediate_size,
            .num_experts = self.n_routed_experts,
            .top_k = self.num_experts_per_tok,
            .sliding_window = self.sliding_window,
            .rope_theta = self.rope_theta,
            .rms_norm_eps = self.rms_norm_eps,
            .swiglu_limit = self.swiglu_limit,
            .routed_scaling_factor = self.routed_scaling_factor,
            .scoring = self.scoring,
            .norm_topk_prob = self.norm_topk_prob,
        };
    }
};

fn objectField(obj: std.json.ObjectMap, name: []const u8) ?std.json.Value {
    return obj.get(name);
}

fn asInt(v: std.json.Value) ?usize {
    return switch (v) {
        .integer => |x| if (x >= 0) @intCast(x) else null,
        .float => |x| if (x >= 0.0 and x <= @as(f64, @floatFromInt(std.math.maxInt(usize)))) @intFromFloat(x) else null,
        else => null,
    };
}

fn asFloat(v: std.json.Value) ?f32 {
    return switch (v) {
        .integer => |x| @floatFromInt(x),
        .float => |x| @floatCast(x),
        else => null,
    };
}

fn asBool(v: std.json.Value) ?bool {
    return switch (v) {
        .bool => |x| x,
        else => null,
    };
}

fn asString(v: std.json.Value) ?[]const u8 {
    return switch (v) {
        .string => |x| x,
        else => null,
    };
}

fn nestedObject(root: std.json.ObjectMap, name: []const u8) ?std.json.ObjectMap {
    const v = root.get(name) orelse return null;
    return switch (v) {
        .object => |o| o,
        else => null,
    };
}

fn getInt(o: std.json.ObjectMap, name: []const u8) !usize {
    return asInt(o.get(name) orelse return Error.MissingField) orelse Error.WrongFieldType;
}

fn asIsize(v: std.json.Value) ?isize {
    return switch (v) {
        .integer => |x| std.math.cast(isize, x),
        else => null,
    };
}

fn optIsize(o: std.json.ObjectMap, name: []const u8, default: isize) !isize {
    const v = o.get(name) orelse return default;
    return asIsize(v) orelse Error.WrongFieldType;
}

fn parseUsizeArray(allocator: Allocator, o: std.json.ObjectMap, name: []const u8) ![]usize {
    const v = o.get(name) orelse return &.{};
    const arr = switch (v) {
        .array => |a| a,
        .null => return &.{},
        else => return Error.WrongFieldType,
    };
    const out = try allocator.alloc(usize, arr.items.len);
    errdefer allocator.free(out);
    for (arr.items, 0..) |item, i| {
        out[i] = asInt(item) orelse return Error.WrongFieldType;
    }
    return out;
}

fn optInt(o: std.json.ObjectMap, name: []const u8, default: usize) !usize {
    const v = o.get(name) orelse return default;
    return asInt(v) orelse Error.WrongFieldType;
}

fn optFloat(o: std.json.ObjectMap, name: []const u8, default: f32) !f32 {
    const v = o.get(name) orelse return default;
    return asFloat(v) orelse Error.WrongFieldType;
}

fn optBool(o: std.json.ObjectMap, name: []const u8, default: bool) !bool {
    const v = o.get(name) orelse return default;
    return asBool(v) orelse Error.WrongFieldType;
}

fn optString(o: std.json.ObjectMap, name: []const u8, default: []const u8) ![]const u8 {
    const v = o.get(name) orelse return default;
    return asString(v) orelse Error.WrongFieldType;
}

/// Parse the DeepSeek-V4.1 config. The returned strings point into `bytes`
/// (when keys came from JSON), so the caller must keep `bytes` alive while
/// using `Config`; numeric fields are copied.
pub fn parse(allocator: Allocator, bytes: []const u8) !Config {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{
        .ignore_unknown_fields = true,
    });
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return Error.InvalidConfig,
    };

    const tc = nestedObject(root, "text_config") orelse root;
    const model_type = asString(tc.get("model_type") orelse root.get("model_type") orelse std.json.Value{ .string = "" }) orelse "";
    if (model_type.len != 0 and
        !std.mem.eql(u8, model_type, "deepseek_v41_text") and
        !std.mem.eql(u8, model_type, "deepseek_v41") and
        !std.mem.eql(u8, model_type, "deepseek_v4"))
    {
        return Error.UnsupportedModel;
    }

    var cfg: Config = .{
        .eps_owner = allocator,
        .vocab_size = try getInt(tc, "vocab_size"),
        .hidden_size = try getInt(tc, "hidden_size"),
        .moe_intermediate_size = try optInt(tc, "moe_intermediate_size", 0),
        .intermediate_size = try optInt(tc, "intermediate_size", 0),
        .num_hidden_layers = try getInt(tc, "num_hidden_layers"),
        .num_attention_heads = try getInt(tc, "num_attention_heads"),
        .num_key_value_heads = try optInt(tc, "num_key_value_heads", 1),
        .head_dim = try optInt(tc, "head_dim", 0),
        .qk_nope_head_dim = try optInt(tc, "qk_nope_head_dim", 0),
        .qk_rope_head_dim = try optInt(tc, "qk_rope_head_dim", 0),
        .v_head_dim = try optInt(tc, "v_head_dim", 0),
        .q_lora_rank = try optInt(tc, "q_lora_rank", 0),
        // V4.1 checkpoints omit this field; V3/V4 MLA uses 512.
        .kv_lora_rank = try optInt(tc, "kv_lora_rank", 512),
        .o_lora_rank = try optInt(tc, "o_lora_rank", 0),
        .o_groups = try optInt(tc, "o_groups", 1),
        .n_routed_experts = try optInt(tc, "n_routed_experts", 0),
        .n_shared_experts = try optInt(tc, "n_shared_experts", 1),
        .num_experts_per_tok = try optInt(tc, "num_experts_per_tok", 0),
        .shared_intermediate_size = try optInt(tc, "shared_intermediate_size", 0),
        .first_k_dense_replace = try optInt(tc, "first_k_dense_replace", 0),
        .sliding_window = try optInt(tc, "sliding_window", 0),
        .max_position_embeddings = try optInt(tc, "max_position_embeddings", 0),
        .rope_theta = try optFloat(tc, "rope_theta", 10000.0),
        .compress_rope_theta = try optFloat(tc, "compress_rope_theta", 160000.0),
        .hc_mult = try optInt(tc, "hc_mult", 4),
        .hc_sinkhorn_iters = try optInt(tc, "hc_sinkhorn_iters", 20),
        .hc_eps = try optFloat(tc, "hc_eps", 1e-6),
        .hc_post_alpha = try optFloat(tc, "hc_post_alpha", 2.0),
        .rms_norm_eps = try optFloat(tc, "rms_norm_eps", 1e-6),
        .swiglu_limit = try optFloat(tc, "swiglu_limit", 0.0),
        .routed_scaling_factor = try optFloat(tc, "routed_scaling_factor", 1.0),
        .norm_topk_prob = try optBool(tc, "norm_topk_prob", true),
        .scoring = blk: {
            const s = try optString(tc, "scoring_func", "sqrtsoftplus");
            if (std.mem.eql(u8, s, "sigmoid")) break :blk .sigmoid;
            if (std.mem.eql(u8, s, "sqrtsoftplus")) break :blk .sqrtsoftplus;
            return Error.UnsupportedModel;
        },
        .topk_method = blk: {
            const m = try optString(tc, "topk_method", "noaux_tc");
            if (std.mem.eql(u8, m, "noaux_tc")) break :blk .noaux_tc;
            if (std.mem.eql(u8, m, "greedy")) break :blk .greedy;
            return Error.UnsupportedModel;
        },
        .tie_word_embeddings = try optBool(tc, "tie_word_embeddings", false),
        .index_topk = try optInt(tc, "index_topk", try optInt(tc, "indexer_topk", 0)),
        .index_n_heads = try optInt(tc, "index_n_heads", try optInt(tc, "indexer_num_heads", 0)),
        .index_head_dim = try optInt(tc, "index_head_dim", try optInt(tc, "indexer_head_dim", 0)),
        .candidate_source_layer_id = try optIsize(tc, "candidate_source_layer_id", try optIsize(tc, "candidate_source_layer", -1)),
        .candidate_topk_blocks = try optInt(tc, "candidate_topk_blocks", 0),
        .candidate_block_size = try optInt(tc, "candidate_block_size", 0),
        .compress_ratios = &.{},
        .layer_kinds = &.{},
    };
    errdefer cfg.deinit();

    // HF DeepSeek-V4.1 stores `o_lora_rank` as the per-group rank d_g
    // (1024 for production); qad_dsv41_layer's Config uses the total rank
    // across all groups (8192) for wo_a rows and wo_b columns.
    cfg.o_lora_rank = std.math.mul(usize, cfg.o_lora_rank, cfg.o_groups) catch
        return Error.InvalidConfig;

    if (cfg.head_dim == 0) {
        cfg.head_dim = cfg.qk_rope_head_dim + cfg.qk_nope_head_dim;
    }
    if (cfg.qk_nope_head_dim == 0) {
        if (cfg.head_dim < cfg.qk_rope_head_dim) return Error.InvalidConfig;
        cfg.qk_nope_head_dim = cfg.head_dim - cfg.qk_rope_head_dim;
    }
    if (cfg.v_head_dim == 0) cfg.v_head_dim = cfg.head_dim;
    if (cfg.shared_intermediate_size == 0) {
        cfg.shared_intermediate_size = cfg.moe_intermediate_size * cfg.n_shared_experts;
    }

    // RoPE scaling: newer DSV4.1 checkpoints nest per-layer-type dicts under
    // "main"/"compress"; older ones ship one flat dict shared by all layers.
    const rope_value = tc.get("rope_scaling") orelse tc.get("rope_parameters");
    if (rope_value) |rv| {
        const rs = switch (rv) {
            .object => |o| o,
            else => return Error.WrongFieldType,
        };
        var main_obj: ?std.json.ObjectMap = null;
        var compress_obj: ?std.json.ObjectMap = null;
        if (rs.get("main")) |mv| {
            main_obj = switch (mv) {
                .object => |o| o,
                else => return Error.WrongFieldType,
            };
        }
        if (rs.get("compress")) |cv| {
            compress_obj = switch (cv) {
                .object => |o| o,
                else => return Error.WrongFieldType,
            };
        }
        if (main_obj != null or compress_obj != null) {
            if (main_obj) |mo| {
                cfg.rope_main_factor = try optFloat(mo, "factor", 1.0);
                cfg.rope_main_beta_fast = try optFloat(mo, "beta_fast", 32.0);
                cfg.rope_main_beta_slow = try optFloat(mo, "beta_slow", 1.0);
                cfg.rope_main_original_max_position_embeddings = try optInt(mo, "original_max_position_embeddings", 0);
            }
            if (compress_obj) |co| {
                cfg.rope_compress_factor = try optFloat(co, "factor", 1.0);
                cfg.rope_compress_beta_fast = try optFloat(co, "beta_fast", 32.0);
                cfg.rope_compress_beta_slow = try optFloat(co, "beta_slow", 1.0);
                cfg.rope_compress_original_max_position_embeddings = try optInt(co, "original_max_position_embeddings", 0);
            }
            // Keep the legacy flat view populated from the compress dict (the
            // DSV4.1 YaRN case) when only nested parameters are present.
            if (compress_obj) |co| {
                cfg.rope_scaling_factor = try optFloat(co, "factor", 1.0);
                cfg.rope_scaling_beta_fast = try optFloat(co, "beta_fast", 32.0);
                cfg.rope_scaling_beta_slow = try optFloat(co, "beta_slow", 1.0);
                cfg.rope_original_max_position_embeddings = try optInt(co, "original_max_position_embeddings", 0);
            }
        } else {
            const factor = try optFloat(rs, "factor", 1.0);
            const beta_fast = try optFloat(rs, "beta_fast", 32.0);
            const beta_slow = try optFloat(rs, "beta_slow", 1.0);
            const orig = try optInt(rs, "original_max_position_embeddings", 0);
            cfg.rope_scaling_factor = factor;
            cfg.rope_scaling_beta_fast = beta_fast;
            cfg.rope_scaling_beta_slow = beta_slow;
            cfg.rope_original_max_position_embeddings = orig;
            // Flat dicts are shared by all layer types: compressed layers
            // apply it directly, while SWA-only layers force factor 1 and use
            // max_position_embeddings (matching the reference rope builder).
            cfg.rope_compress_factor = factor;
            cfg.rope_compress_beta_fast = beta_fast;
            cfg.rope_compress_beta_slow = beta_slow;
            cfg.rope_compress_original_max_position_embeddings = orig;
            cfg.rope_main_factor = 1.0;
            cfg.rope_main_beta_fast = beta_fast;
            cfg.rope_main_beta_slow = beta_slow;
            cfg.rope_main_original_max_position_embeddings = cfg.max_position_embeddings;
        }
        if (rs.get("mscale")) |v| {
            const m = asFloat(v) orelse return Error.WrongFieldType;
            if (!std.math.isFinite(m)) return Error.InvalidConfig;
        }
        if (rs.get("mscale_all_dim")) |v| {
            const m = asFloat(v) orelse return Error.WrongFieldType;
            if (!std.math.isFinite(m)) return Error.InvalidConfig;
        }
    }

    const n_layers = cfg.num_hidden_layers;
    cfg.layer_kinds = try allocator.alloc(LayerKind, n_layers);
    for (0..n_layers) |i| {
        cfg.layer_kinds[i] = if (i < cfg.first_k_dense_replace) .dense else .moe;
    }

    if (tc.get("compress_ratios")) |v| {
        switch (v) {
            .array => |a| {
                cfg.compress_ratios = try allocator.alloc(u32, a.items.len);
                for (a.items, 0..) |item, i| {
                    cfg.compress_ratios[i] = @intCast(asInt(item) orelse 0);
                }
            },
            else => {},
        }
    }

    cfg.kv_source_layer_ids = try parseUsizeArray(allocator, tc, "kv_source_layer_ids");
    if (cfg.kv_source_layer_ids.len == 0) {
        cfg.kv_source_layer_ids = try parseUsizeArray(allocator, tc, "kv_source_layers");
    }
    cfg.index_source_layer_ids = try parseUsizeArray(allocator, tc, "index_source_layer_ids");
    if (cfg.index_source_layer_ids.len == 0) {
        cfg.index_source_layer_ids = try parseUsizeArray(allocator, tc, "index_source_layers");
    }

    if (cfg.n_shared_experts != 1) return Error.UnsupportedSharedExperts;
    try validate(&cfg);
    return cfg;
}

pub fn parseFile(allocator: Allocator, io: std.Io, path: []const u8) !struct { cfg: Config, bytes: []u8 } {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(4 << 20));
    errdefer allocator.free(bytes);
    const cfg = parse(allocator, bytes) catch |err| {
        allocator.free(bytes);
        return err;
    };
    return .{ .cfg = cfg, .bytes = bytes };
}

pub fn validate(self: *const Config) !void {
    if (self.hidden_size == 0 or self.hidden_size % 16 != 0) return Error.InvalidConfig;
    if (self.num_hidden_layers == 0) return Error.InvalidConfig;
    if (self.num_attention_heads == 0) return Error.InvalidConfig;
    if (self.q_lora_rank == 0 or self.q_lora_rank % 16 != 0) return Error.InvalidConfig;
    if (self.kv_lora_rank == 0) return Error.InvalidConfig;
    if (self.o_lora_rank == 0 or self.o_groups == 0) return Error.InvalidConfig;
    if (self.num_attention_heads % self.o_groups != 0) return Error.InvalidConfig;
    if (self.o_lora_rank % self.o_groups != 0) return Error.InvalidConfig;
    if ((self.o_lora_rank / self.o_groups) % 16 != 0) return Error.InvalidConfig;
    if (self.qk_nope_head_dim == 0 or self.qk_rope_head_dim == 0 or self.v_head_dim == 0) return Error.InvalidConfig;
    if (self.qk_rope_head_dim % 2 != 0) return Error.InvalidConfig;
    if ((self.num_attention_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim)) % 16 != 0) return Error.InvalidConfig;
    if ((self.num_attention_heads * (self.qk_nope_head_dim + self.v_head_dim)) % 16 != 0) return Error.InvalidConfig;
    if (self.moe_intermediate_size == 0 or self.moe_intermediate_size % 16 != 0) return Error.InvalidConfig;
    if (self.n_routed_experts == 0 or self.num_experts_per_tok == 0) return Error.InvalidConfig;
    if (self.num_experts_per_tok > self.n_routed_experts) return Error.InvalidConfig;
    if (self.n_shared_experts != 1) return Error.UnsupportedSharedExperts;
    if (self.rope_theta <= 0.0 or !std.math.isFinite(self.rope_theta)) return Error.InvalidConfig;
    if (self.compress_rope_theta <= 0.0 or !std.math.isFinite(self.compress_rope_theta)) return Error.InvalidConfig;
    if (self.rope_scaling_factor <= 0.0 or !std.math.isFinite(self.rope_scaling_factor)) return Error.InvalidConfig;
    if (self.rope_scaling_beta_fast <= 0.0 or !std.math.isFinite(self.rope_scaling_beta_fast)) return Error.InvalidConfig;
    if (self.rope_scaling_beta_slow <= 0.0 or !std.math.isFinite(self.rope_scaling_beta_slow)) return Error.InvalidConfig;
    if (self.rope_main_factor <= 0.0 or !std.math.isFinite(self.rope_main_factor)) return Error.InvalidConfig;
    if (self.rope_main_beta_fast <= 0.0 or !std.math.isFinite(self.rope_main_beta_fast)) return Error.InvalidConfig;
    if (self.rope_main_beta_slow <= 0.0 or !std.math.isFinite(self.rope_main_beta_slow)) return Error.InvalidConfig;
    if (self.rope_compress_factor <= 0.0 or !std.math.isFinite(self.rope_compress_factor)) return Error.InvalidConfig;
    if (self.rope_compress_beta_fast <= 0.0 or !std.math.isFinite(self.rope_compress_beta_fast)) return Error.InvalidConfig;
    if (self.rope_compress_beta_slow <= 0.0 or !std.math.isFinite(self.rope_compress_beta_slow)) return Error.InvalidConfig;
    if (!std.math.isFinite(self.rope_magnitude)) return Error.InvalidConfig;
    if (self.hc_mult == 0) return Error.InvalidConfig;
    if (self.hc_sinkhorn_iters == 0) return Error.InvalidConfig;
    if (self.hc_eps < 0.0 or !std.math.isFinite(self.hc_eps)) return Error.InvalidConfig;
    if (!std.math.isFinite(self.hc_post_alpha)) return Error.InvalidConfig;
    if (self.rms_norm_eps <= 0.0 or !std.math.isFinite(self.rms_norm_eps)) return Error.InvalidConfig;
    if (self.index_topk > 0 and self.index_n_heads > 0 and self.index_head_dim > 0) {
        if (self.qk_rope_head_dim > self.index_head_dim) return Error.InvalidConfig;
    }
}

test "parse DeepSeek-V4.1 text config and layer roles" {
    const json =
        \\{
        \\  "architectures": ["DeepseekV41ForCausalLM"],
        \\  "model_type": "deepseek_v41",
        \\  "text_config": {
        \\    "model_type": "deepseek_v41_text",
        \\    "vocab_size": 129280,
        \\    "hidden_size": 5120,
        \\    "moe_intermediate_size": 2304,
        \\    "num_hidden_layers": 4,
        \\    "num_attention_heads": 64,
        \\    "num_key_value_heads": 1,
        \\    "head_dim": 512,
        \\    "qk_rope_head_dim": 64,
        \\    "q_lora_rank": 1280,
        \\    "o_lora_rank": 1024,
        \\    "o_groups": 8,
        \\    "swiglu_limit": 10.0,
        \\    "rms_norm_eps": 1e-20,
        \\    "n_routed_experts": 384,
        \\    "n_shared_experts": 1,
        \\    "num_experts_per_tok": 6,
        \\    "scoring_func": "sqrtsoftplus",
        \\    "norm_topk_prob": true,
        \\    "routed_scaling_factor": 1.5,
        \\    "sliding_window": 128,
        \\    "first_k_dense_replace": 1,
        \\    "compress_ratios": [0, 2, 2, 1],
        \\    "rope_scaling": {"factor": 16, "beta_fast": 32, "beta_slow": 1,
        \\      "original_max_position_embeddings": 65536}
        \\  }
        \\}
    ;
    var cfg = try parse(std.testing.allocator, json);
    defer cfg.deinit();
    try std.testing.expectEqual(@as(usize, 5120), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 448), cfg.qk_nope_head_dim);
    try std.testing.expectEqual(@as(usize, 2304), cfg.shared_intermediate_size);
    try std.testing.expectEqual(@as(usize, 4), cfg.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 2), cfg.layer(1).compress_ratio);
    try std.testing.expect(cfg.layer(0).kind == .dense);
    try std.testing.expect(cfg.layer(1).kind == .moe);
    const lc = cfg.layerParams();
    try std.testing.expectEqual(@as(usize, 1280), lc.q_lora_rank);
    try std.testing.expectEqual(@as(usize, 8192), lc.o_lora_rank);
}

test "parse mHC and nested DSV4.1 YaRN scaling" {
    const json =
        \\{"model_type":"deepseek_v41","text_config":{
        \\"model_type":"deepseek_v41_text","vocab_size":64,"hidden_size":128,
        \\"num_hidden_layers":2,"num_attention_heads":4,"q_lora_rank":128,
        \\"kv_lora_rank":128,"o_lora_rank":128,"o_groups":2,"moe_intermediate_size":128,
        \\"n_routed_experts":2,"num_experts_per_tok":1,"qk_nope_head_dim":32,"qk_rope_head_dim":16,"v_head_dim":64,
        \\"max_position_embeddings":1048576,
        \\"hc_mult":4,"hc_sinkhorn_iters":20,"hc_eps":0.000001,
        \\"rope_theta":10000,"compress_rope_theta":160000,
        \\"compress_ratios":[0,2],
        \\"rope_scaling":{"main":{"factor":1,"beta_fast":32,"beta_slow":1,
        \\  "original_max_position_embeddings":1048576},
        \\  "compress":{"factor":16,"beta_fast":32,"beta_slow":1,
        \\  "original_max_position_embeddings":65536}}}}
    ;
    var cfg = try parse(std.testing.allocator, json);
    defer cfg.deinit();
    try std.testing.expectEqual(@as(usize, 4), cfg.hc_mult);
    try std.testing.expectEqual(@as(usize, 20), cfg.hc_sinkhorn_iters);
    try std.testing.expectEqual(@as(usize, 4 * 128), cfg.hcDim());
    try std.testing.expectEqual(@as(usize, 24), cfg.mixHc());
    const plain = cfg.ropeParams(0);
    try std.testing.expectEqual(@as(f32, 10000.0), plain.theta);
    try std.testing.expectEqual(@as(f32, 1.0), plain.factor);
    try std.testing.expectEqual(@as(usize, 1048576), plain.original_max_position_embeddings);
    const compressed = cfg.ropeParams(1);
    try std.testing.expectEqual(@as(f32, 160000.0), compressed.theta);
    try std.testing.expectEqual(@as(f32, 16.0), compressed.factor);
    try std.testing.expectEqual(@as(usize, 65536), compressed.original_max_position_embeddings);
    try std.testing.expectEqual(@as(f32, 1.0), compressed.magnitude);
}

test "reject non-DeepSeek model" {
    const json =
        \\{"text_config":{"model_type":"llama","vocab_size":8,"hidden_size":64,
        \\"num_hidden_layers":1,"num_attention_heads":2,"q_lora_rank":16,
        \\"kv_lora_rank":16,"o_lora_rank":16,"o_groups":1,"moe_intermediate_size":16,
        \\"n_routed_experts":2,"num_experts_per_tok":1,"qk_rope_head_dim":2,"v_head_dim":16}}
    ;
    try std.testing.expectError(Error.UnsupportedModel, parse(std.testing.allocator, json));
}

test "parse DeepSeek-V4.1 source layer ids and candidate block guard" {
    const json =
        \\{"model_type":"deepseek_v41","text_config":{
        \\"model_type":"deepseek_v41_text","vocab_size":64,"hidden_size":128,
        \\"num_hidden_layers":6,"num_attention_heads":4,"q_lora_rank":128,
        \\"kv_lora_rank":128,"o_lora_rank":128,"o_groups":2,"moe_intermediate_size":128,
        \\"n_routed_experts":2,"num_experts_per_tok":1,"qk_nope_head_dim":32,"qk_rope_head_dim":16,"v_head_dim":64,
        \\"compress_ratios":[0,2,2,1,1,1],
        \\"kv_source_layer_ids":[1,3],
        \\"index_source_layer_ids":[1,3,4],
        \\"candidate_source_layer_id":3,
        \\"candidate_topk_blocks":4,
        \\"candidate_block_size":8}}
    ;
    var cfg = try parse(std.testing.allocator, json);
    defer cfg.deinit();
    try std.testing.expect(cfg.isKvSourceLayer(1));
    try std.testing.expect(!cfg.isKvSourceLayer(4));
    try std.testing.expectEqual(@as(?usize, 3), cfg.kvSourceForLayer(5));
    try std.testing.expect(cfg.isIndexSourceLayer(4));
    try std.testing.expectEqual(@as(?usize, 4), cfg.indexSourceForLayer(5));
    // 32 tokens / ratio 1 = 32 compressed rows = 4 blocks <= 4 topk_blocks -> OK.
    try cfg.validateCandidateSeqLen(32);
    // 33 tokens / ratio 1 = 33 compressed rows = 5 blocks > 4 topk_blocks -> Error.
    try std.testing.expectError(Error.UnsupportedCandidateBlockFiltering, cfg.validateCandidateSeqLen(33));
}
