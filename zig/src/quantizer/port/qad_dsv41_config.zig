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
    rope_scaling_factor: f32 = 1.0,
    rope_scaling_beta_fast: f32 = 32.0,
    rope_scaling_beta_slow: f32 = 1.0,
    rope_original_max_position_embeddings: usize = 0,
    rms_norm_eps: f32 = 1e-6,
    swiglu_limit: f32 = 0.0,
    routed_scaling_factor: f32 = 0.0,
    norm_topk_prob: bool = true,
    scoring: Scoring = .sqrtsoftplus,
    topk_method: TopkMethod = .noaux_tc,
    tie_word_embeddings: bool = false,
    eps_owner: Allocator,
    compress_ratios: []u32 = &.{},
    layer_kinds: []LayerKind = &.{},

    pub fn deinit(self: *Config) void {
        self.eps_owner.free(self.compress_ratios);
        self.eps_owner.free(self.layer_kinds);
        self.* = undefined;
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
        .compress_ratios = &.{},
        .layer_kinds = &.{},
    };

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

    if (nestedObject(tc, "rope_scaling")) |rs| {
        cfg.rope_scaling_factor = try optFloat(rs, "factor", 1.0);
        cfg.rope_scaling_beta_fast = try optFloat(rs, "beta_fast", 32.0);
        cfg.rope_scaling_beta_slow = try optFloat(rs, "beta_slow", 1.0);
        cfg.rope_original_max_position_embeddings = try optInt(rs, "original_max_position_embeddings", 0);
    }

    const n_layers = cfg.num_hidden_layers;
    cfg.layer_kinds = try allocator.alloc(LayerKind, n_layers);
    errdefer allocator.free(cfg.layer_kinds);
    for (0..n_layers) |i| {
        cfg.layer_kinds[i] = if (i < cfg.first_k_dense_replace) .dense else .moe;
    }

    if (tc.get("compress_ratios")) |v| {
        switch (v) {
            .array => |a| {
                cfg.compress_ratios = try allocator.alloc(u32, a.items.len);
                errdefer allocator.free(cfg.compress_ratios);
                for (a.items, 0..) |item, i| {
                    cfg.compress_ratios[i] = @intCast(asInt(item) orelse 0);
                }
            },
            else => {},
        }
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
    if (self.rms_norm_eps <= 0.0 or !std.math.isFinite(self.rms_norm_eps)) return Error.InvalidConfig;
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
