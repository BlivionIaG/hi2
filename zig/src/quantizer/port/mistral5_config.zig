// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Mistral-5-Nano (NemoChonk-Nano-95B-A7B) configuration, tensor map,
//! 3.90 bpw normative HI2 v6.2 planner, and HF `config.json` synthesizer.
//!
//! Standalone std-only module:
//!   zig test src/quantizer/port/mistral5_config.zig

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    InvalidConfig,
    InvalidLayerPattern,
    MissingField,
    WrongFieldType,
    NonNormativeV62Plan,
};

pub const CID_PLAIN8: u8 = 23;
pub const CID_EXPERT_P3SUM_375: u8 = 18;
pub const CID_MOE_TRUNK_250: u8 = 2; // u24_tri_k2p5 (2.50 bpw)
pub const CID_MOE_HIGH_275: u8 = 5; // u24_tri_f1_k2p75_d4 (2.75 bpw)
pub const CID_SHARED_DENSE_400: u8 = 9; // u24_tri_f2_k4_d2 (4.00 bpw)
pub const CID_VOCAB_300: u8 = 6; // u24_tri_f1_k3_d3 (3.00 bpw)
pub const CID_PLAIN6: u8 = 22; // plain6 (6.00 bpw)
pub const CID_U24_P3SUM_K3P25: u8 = 17; // 3.25 bpw (HI2 v7)
pub const CID_U24_P3SUM_K3P5: u8 = 38; // 3.50 bpw (HI2 v7)
pub const CID_TRI_K4P25: u8 = 10; // 4.25 bpw (HI2 v7)
pub const MAX_VALU_4W: u8 = 12;

/// HI2 v7.0 `3.75 bpw` routed-expert codec ladder for Mistral-5-Nano.
/// Strictly excludes `cid=2` (2.50 bpw) per #201/#202 for full `hix2` native kernel parity.
pub const LADDER_375_V7 = [_]u8{
    CID_U24_P3SUM_K3P25,
    CID_U24_P3SUM_K3P5,
    CID_EXPERT_P3SUM_375,
    CID_SHARED_DENSE_400,
    CID_TRI_K4P25,
    CID_PLAIN8,
};

pub const V7_375_TARGET_ROUTED_BPW: f64 = 3.75;
pub const V7_375_OUTLIER_PROMOTE_FRAC: f64 = 0.020;

pub fn ladderContainsCid2(ladder: []const u8) bool {
    for (ladder) |cid| {
        if (cid == CID_MOE_TRUNK_250) return true;
    }
    return false;
}

pub const PlanProfile = enum {
    v390_baseline,
    option_c4,
    v7_375,
};

/// 14 high-sensitivity MoE block indices (`0..43`) upgraded from 2.50 bpw (`cid=2`)
/// to 2.75 bpw (`cid=5`) under Option C4 for exact 2.625 bpw routed-MoE mean.
pub const OPTION_C4_HIGH_SENS_MOE_BLOCKS = [_]usize{
    5, 7, 9, 11, 22, 27, 29, 31, 32, 34, 35, 36, 38, 39,
};

pub fn isHighSensMoeBlock(block_index: usize) bool {
    for (OPTION_C4_HIGH_SENS_MOE_BLOCKS) |hi| {
        if (hi == block_index) return true;
    }
    return false;
}

pub const AttnKind = enum { none, gdp, dsa };
pub const FfnKind = enum { none, dense, shortcut_moe };

pub const LayerBlock = struct {
    block_index: usize,
    src_layer_index: usize,
    pattern_end_index: usize,
    attn_kind: AttnKind,
    ffn_kind: FfnKind,
};

pub const GdpConfig = struct {
    n_qk_heads: usize = 24,
    n_v_heads: usize = 24,
    qk_head_dim: usize = 128,
    v_head_dim: usize = 64,
    conv_kernel_size: usize = 4,
    num_householder: usize = 3,
    output_gate_mamba2: bool = true,
    decay_softplus: bool = true,
};

pub const DsaConfig = struct {
    topk: usize = 2048,
    n_heads: usize = 4,
    head_dim: usize = 128,
    rope_head_dim: usize = 0,
    match_nope: bool = true,
    norm_eps: f32 = 1e-6,
};

pub const MoeConfig = struct {
    num_experts: usize = 512,
    num_experts_per_tok: usize = 10,
    routed_scale: f32 = 3.16,
    expert_hidden_dim: usize = 4096,
    num_shared_experts: usize = 1,
    expert_latent_dim: usize = 768,
    expert_latent_rms_norm: bool = true,
    shortcut_moe_pos1: bool = true,
    router_bias_in_score_space: bool = true,
};

pub const WideResidualConfig = struct {
    num_residuals: usize = 3,
    wide_embedding: bool = false,
    max_forget: f32 = 0.1,
};

pub const MtpConfig = struct {
    n_layers: usize = 1,
    depth: usize = 3,
    is_moe: bool = true,
    shortcut_moe: bool = true,
};

pub const Config = struct {
    allocator: Allocator,
    dim: usize = 3072,
    n_layers: usize = 72,
    head_dim: usize = 256,
    hidden_dim: usize = 12288,
    n_heads: usize = 16,
    n_kv_heads: usize = 1,
    rope_theta: f32 = 10000.0,
    norm_eps: f32 = 1e-5,
    vocab_size: usize = 262144,
    tied_embeddings: bool = false,
    max_position_embeddings: usize = 1048576,
    is_nope: bool = true,
    squared_relu_tanh_clamp_scale: f32 = 16.0,
    hybrid_layer_pattern: []u8 = &.{},
    blocks: []LayerBlock = &.{},
    gdp: GdpConfig = .{},
    dsa: DsaConfig = .{},
    moe: MoeConfig = .{},
    residual: WideResidualConfig = .{},
    mtp: MtpConfig = .{},

    pub fn deinit(self: *Config) void {
        if (self.hybrid_layer_pattern.len > 0) self.allocator.free(self.hybrid_layer_pattern);
        if (self.blocks.len > 0) self.allocator.free(self.blocks);
        self.* = undefined;
    }

    pub fn blockCount(self: *const Config) usize {
        return self.blocks.len;
    }

    pub fn wideDim(self: *const Config) usize {
        return self.residual.num_residuals * self.dim;
    }

    pub fn blockForSrcLayer(self: *const Config, src_layer: usize) ?*const LayerBlock {
        for (self.blocks) |*b| {
            if (b.src_layer_index == src_layer) return b;
        }
        return null;
    }
};

pub fn parsePattern(allocator: Allocator, pattern: []const u8) ![]LayerBlock {
    if (pattern.len == 0) return Error.InvalidLayerPattern;
    var list = std.ArrayList(LayerBlock).empty;
    errdefer list.deinit(allocator);

    var i: usize = 0;
    while (i < pattern.len) {
        const ch = pattern[i];
        const bidx = list.items.len;
        switch (ch) {
            'M', '*' => {
                const attn: AttnKind = if (ch == 'M') .gdp else .dsa;
                if (i + 1 < pattern.len and pattern[i + 1] == 'E') {
                    try list.append(allocator, .{
                        .block_index = bidx,
                        .src_layer_index = i,
                        .pattern_end_index = i + 1,
                        .attn_kind = attn,
                        .ffn_kind = .shortcut_moe,
                    });
                    i += 2;
                } else {
                    try list.append(allocator, .{
                        .block_index = bidx,
                        .src_layer_index = i,
                        .pattern_end_index = i,
                        .attn_kind = attn,
                        .ffn_kind = .none,
                    });
                    i += 1;
                }
            },
            '-' => {
                try list.append(allocator, .{
                    .block_index = bidx,
                    .src_layer_index = i,
                    .pattern_end_index = i,
                    .attn_kind = .none,
                    .ffn_kind = .dense,
                });
                i += 1;
            },
            else => return Error.InvalidLayerPattern,
        }
    }
    return try list.toOwnedSlice(allocator);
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
    if (v == .null) return default;
    return asInt(v) orelse Error.WrongFieldType;
}

fn optFloat(o: std.json.ObjectMap, name: []const u8, default: f32) !f32 {
    const v = o.get(name) orelse return default;
    if (v == .null) return default;
    return asFloat(v) orelse Error.WrongFieldType;
}

fn optBool(o: std.json.ObjectMap, name: []const u8, default: bool) !bool {
    const v = o.get(name) orelse return default;
    if (v == .null) return default;
    return asBool(v) orelse Error.WrongFieldType;
}

/// Parse either native Mistral `params.json` or HF-synthesized `config.json`.
pub fn parse(allocator: Allocator, bytes: []const u8) !Config {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, bytes, .{
        .ignore_unknown_fields = true,
    }) catch return Error.InvalidConfig;
    defer parsed.deinit();

    const raw_root = switch (parsed.value) {
        .object => |o| o,
        else => return Error.InvalidConfig,
    };
    const tc = nestedObject(raw_root, "mistral5_params") orelse
        nestedObject(raw_root, "text_config") orelse
        raw_root;

    const dim = if (tc.get("dim") != null)
        try getInt(tc, "dim")
    else
        try getInt(tc, "hidden_size");
    const n_layers = if (tc.get("n_layers") != null)
        try getInt(tc, "n_layers")
    else
        try getInt(tc, "num_hidden_layers");
    const hidden_dim = if (tc.get("hidden_dim") != null)
        try getInt(tc, "hidden_dim")
    else
        try optInt(tc, "intermediate_size", dim * 4);
    const n_heads = if (tc.get("n_heads") != null)
        try getInt(tc, "n_heads")
    else
        try getInt(tc, "num_attention_heads");
    const n_kv_heads = if (tc.get("n_kv_heads") != null)
        try optInt(tc, "n_kv_heads", 1)
    else
        try optInt(tc, "num_key_value_heads", 1);
    const head_dim = try optInt(tc, "head_dim", dim / @max(n_heads, 1));
    const norm_eps = if (tc.get("norm_eps") != null)
        try optFloat(tc, "norm_eps", 1e-5)
    else
        try optFloat(tc, "rms_norm_eps", 1e-5);
    const tied_embeddings = if (tc.get("tied_embeddings") != null)
        try optBool(tc, "tied_embeddings", false)
    else
        try optBool(tc, "tie_word_embeddings", false);

    const pat_val = tc.get("hybrid_layer_pattern") orelse return Error.MissingField;
    const pat_str = asString(pat_val) orelse return Error.WrongFieldType;
    if (pat_str.len != n_layers) return Error.InvalidLayerPattern;

    const pat_dup = try allocator.dupe(u8, pat_str);
    errdefer allocator.free(pat_dup);
    const blocks = try parsePattern(allocator, pat_dup);
    errdefer allocator.free(blocks);

    var cfg = Config{
        .allocator = allocator,
        .dim = dim,
        .n_layers = n_layers,
        .head_dim = head_dim,
        .hidden_dim = hidden_dim,
        .n_heads = n_heads,
        .n_kv_heads = n_kv_heads,
        .rope_theta = try optFloat(tc, "rope_theta", 10000.0),
        .norm_eps = norm_eps,
        .vocab_size = try getInt(tc, "vocab_size"),
        .tied_embeddings = tied_embeddings,
        .max_position_embeddings = try optInt(tc, "max_position_embeddings", 1048576),
        .is_nope = if (tc.get("nope")) |nv| switch (nv) {
            .string => |s| std.mem.eql(u8, s, "nope"),
            .bool => |b| b,
            else => true,
        } else true,
        .squared_relu_tanh_clamp_scale = try optFloat(tc, "squared_relu_tanh_clamp_scale", 16.0),
        .hybrid_layer_pattern = pat_dup,
        .blocks = blocks,
    };

    if (nestedObject(tc, "gdp")) |g| {
        cfg.gdp.n_qk_heads = try optInt(g, "n_qk_heads", 24);
        cfg.gdp.n_v_heads = try optInt(g, "n_v_heads", 24);
        cfg.gdp.qk_head_dim = try optInt(g, "qk_head_dim", 128);
        cfg.gdp.v_head_dim = try optInt(g, "v_head_dim", 64);
        cfg.gdp.conv_kernel_size = try optInt(g, "conv_kernel_size", 4);
        cfg.gdp.num_householder = try optInt(g, "num_householder", 3);
    }
    if (nestedObject(tc, "dsa")) |d| {
        cfg.dsa.topk = try optInt(d, "topk", 2048);
        cfg.dsa.n_heads = try optInt(d, "n_heads", 4);
        cfg.dsa.head_dim = try optInt(d, "head_dim", 128);
        cfg.dsa.rope_head_dim = try optInt(d, "rope_head_dim", 0);
        cfg.dsa.match_nope = try optBool(d, "match_nope", true);
        cfg.dsa.norm_eps = try optFloat(d, "norm_eps", 1e-6);
    }
    if (nestedObject(tc, "moe")) |m| {
        cfg.moe.num_experts = try optInt(m, "num_experts", 512);
        cfg.moe.num_experts_per_tok = try optInt(m, "num_experts_per_tok", 10);
        cfg.moe.routed_scale = try optFloat(m, "routed_scale", 3.16);
        cfg.moe.expert_hidden_dim = try optInt(m, "expert_hidden_dim", 4096);
        cfg.moe.num_shared_experts = try optInt(m, "num_shared_experts", 1);
        cfg.moe.expert_latent_dim = try optInt(m, "expert_latent_dim", 768);
        cfg.moe.expert_latent_rms_norm = try optBool(m, "expert_latent_rms_norm", true);
        cfg.moe.shortcut_moe_pos1 = try optBool(m, "shortcut_moe_pos1", true);
    }
    if (nestedObject(tc, "residual")) |r| {
        if (nestedObject(r, "wide_residual")) |w| {
            cfg.residual.num_residuals = try optInt(w, "num_residuals", 3);
            cfg.residual.wide_embedding = try optBool(w, "wide_embedding", false);
            if (nestedObject(w, "retention")) |ret| {
                cfg.residual.max_forget = try optFloat(ret, "max_forget", 0.1);
            }
        }
    }
    if (nestedObject(tc, "mtp")) |mtp| {
        cfg.mtp.n_layers = try optInt(mtp, "n_layers", 1);
        cfg.mtp.depth = try optInt(mtp, "depth", 3);
        cfg.mtp.is_moe = try optBool(mtp, "is_moe", true);
        cfg.mtp.shortcut_moe = try optBool(mtp, "shortcut_moe", true);
    }

    if (cfg.dim == 0 or cfg.residual.num_residuals == 0 or cfg.blocks.len == 0) {
        cfg.deinit();
        return Error.InvalidConfig;
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// Tensor classification, drop/MTP rules, and 3.90 bpw normative HI2 v6.2 plan
// ---------------------------------------------------------------------------

pub const TensorRole = enum {
    unknown,
    drop_qscale,
    mtp,
    vision,
    static_bf16,
    quant_plain8,
    quant_expert_mxfp4,
    quant_expert_scale,
};

pub const TensorInfo = struct {
    role: TensorRole = .unknown,
    layer: ?usize = null,
    expert: ?usize = null,
    base: []const u8 = "",
};

/// Source `.qscale_weight` tensors record `max(abs(row_block_32)) / 448.0`,
/// while `.weight` is ALREADY full-range BF16. Drop `.qscale_weight` on load/export.
pub fn shouldDropTensor(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".qscale_weight");
}

pub fn isMtpTensor(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "mtp_layers.") or
        std.mem.startsWith(u8, name, "mtp_linear.") or
        std.mem.startsWith(u8, name, "mtp_norm");
}

pub fn isVisionTensor(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "vision_encoder.") or
        std.mem.startsWith(u8, name, "vision_language_adapter.") or
        std.mem.startsWith(u8, name, "patch_merger.") or
        std.mem.startsWith(u8, name, "pre_mm_projector_norm.");
}

fn stripSuffix(name: []const u8, suffix: []const u8) ?[]const u8 {
    if (std.mem.endsWith(u8, name, suffix)) {
        return name[0 .. name.len - suffix.len];
    }
    return null;
}

fn parseLayerPrefix(name: []const u8) ?struct { layer: usize, rest: []const u8 } {
    if (!std.mem.startsWith(u8, name, "layers.")) return null;
    const after = name["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, after, '.') orelse return null;
    const layer = std.fmt.parseInt(usize, after[0..dot], 10) catch return null;
    return .{ .layer = layer, .rest = after[dot + 1 ..] };
}

pub fn classifyTensor(name: []const u8) TensorInfo {
    if (shouldDropTensor(name)) return .{ .role = .drop_qscale };
    if (isMtpTensor(name)) return .{ .role = .mtp };
    if (isVisionTensor(name)) return .{ .role = .vision };

    if (std.mem.eql(u8, name, "tok_embeddings.weight") or
        std.mem.eql(u8, name, "output.weight") or
        std.mem.eql(u8, name, "norm.weight") or
        std.mem.eql(u8, name, "wide_residual_readout.read_logit"))
    {
        return .{ .role = .static_bf16 };
    }

    const lp = parseLayerPrefix(name) orelse return .{ .role = .unknown };
    const rest = lp.rest;

    // Routed experts: layers.L.experts.E.{w1,w2}.{weight,weight_scale}
    if (std.mem.startsWith(u8, rest, "experts.")) {
        const after_exp = rest["experts.".len..];
        const dot = std.mem.indexOfScalar(u8, after_exp, '.') orelse return .{ .role = .unknown, .layer = lp.layer };
        const expert = std.fmt.parseInt(usize, after_exp[0..dot], 10) catch return .{ .role = .unknown, .layer = lp.layer };
        const proj = after_exp[dot + 1 ..];
        if (std.mem.eql(u8, proj, "w1.weight") or std.mem.eql(u8, proj, "w2.weight")) {
            return .{
                .role = .quant_expert_mxfp4,
                .layer = lp.layer,
                .expert = expert,
                .base = stripSuffix(name, ".weight").?,
            };
        }
        if (std.mem.eql(u8, proj, "w1.weight_scale") or std.mem.eql(u8, proj, "w2.weight_scale")) {
            return .{
                .role = .quant_expert_scale,
                .layer = lp.layer,
                .expert = expert,
                .base = stripSuffix(name, ".weight_scale").?,
            };
        }
        return .{ .role = .unknown, .layer = lp.layer, .expert = expert };
    }

    // Quantized non-expert linear projections -> plain8 (cid=23)
    const plain8_suffixes = [_][]const u8{
        "attention.wq.weight",
        "attention.wk.weight",
        "attention.wv.weight",
        "attention.wo.weight",
        "attention.wo_gate.weight",
        "attention.indexer.wq_b.weight",
        "attention.indexer.wk.weight",
        "ffn.ffn.w1.weight",
        "ffn.ffn.w2.weight",
        "shared_experts.w1.weight",
        "shared_experts.w2.weight",
        "routed_expert_down_proj.weight",
        "routed_expert_up_proj.weight",
    };
    for (plain8_suffixes) |s| {
        if (std.mem.eql(u8, rest, s)) {
            return .{
                .role = .quant_plain8,
                .layer = lp.layer,
                .base = stripSuffix(name, ".weight").?,
            };
        }
    }

    // Static unquantized layer tensors (norms, connections, gates, conv1d, decay, tiny indexer weights_proj, biases)
    const static_suffixes = [_][]const u8{
        "attention_norm.weight",
        "ffn_norm.weight",
        "shortcut_moe_pre_norm.weight",
        "routed_expert_norm.weight",
        "attention.o_norm.weight",
        "attention.indexer.q_input_norm.weight",
        "attention.indexer.q_input_norm.bias",
        "attention.indexer.k_norm.weight",
        "attention.indexer.k_norm.bias",
        "attention.indexer.weights_proj.weight",
        "attention.q_conv1d.weight",
        "attention.k_conv1d.weight",
        "attention.v_conv1d.weight",
        "attention.w_beta.weight",
        "attention.w_decay.weight",
        "attention.decay.A_log",
        "attention.decay.dt_bias",
        "attention_connection.reader.read_logit",
        "attention_connection.writer.write_logit",
        "attention_connection.writer.discount.retention_logit",
        "ffn_connection.reader.read_logit",
        "ffn_connection.writer.write_logit",
        "ffn_connection.writer.discount.retention_logit",
        "shortcut_moe_reader.read_logit",
        "gate.weight",
        "router_biases",
    };
    for (static_suffixes) |s| {
        if (std.mem.eql(u8, rest, s)) {
            return .{ .role = .static_bf16, .layer = lp.layer };
        }
    }
    if (std.mem.indexOf(u8, rest, "norm") != null or std.mem.endsWith(u8, rest, ".bias")) {
        return .{ .role = .static_bf16, .layer = lp.layer };
    }
    return .{ .role = .unknown, .layer = lp.layer };
}

pub fn isSharedOrDenseTensor(name: []const u8) bool {
    const lp = parseLayerPrefix(name) orelse return false;
    const rest = lp.rest;
    return std.mem.eql(u8, rest, "ffn.ffn.w1.weight") or
        std.mem.eql(u8, rest, "ffn.ffn.w2.weight") or
        std.mem.eql(u8, rest, "shared_experts.w1.weight") or
        std.mem.eql(u8, rest, "shared_experts.w2.weight");
}

pub fn codecForTensor(name: []const u8) ?u8 {
    return switch (classifyTensor(name).role) {
        .quant_plain8 => CID_PLAIN8,
        .quant_expert_mxfp4 => CID_EXPERT_P3SUM_375,
        else => null,
    };
}

/// Architecture- and profile-aware codec selector for Mistral-5 tensors.
/// `.v390_baseline` matches `codecForTensor` verbatim; `.option_c4` keeps every
/// tensor layer-uniform (`is_soa = true`) with 14 high-sensitivity MoE blocks at
/// `cid=5` (`2.75 bpw`), 14 trunk MoE blocks at `cid=2` (`2.50 bpw`), shared/dense
/// FFNs at `cid=9` (`4.00 bpw`), and attention + routed_proj at `plain8` (`cid=23`).
pub fn codecForTensorWithConfig(cfg: *const Config, name: []const u8, profile: PlanProfile) ?u8 {
    if (profile == .v390_baseline) return codecForTensor(name);
    const info = classifyTensor(name);
    if (profile == .v7_375) {
        return switch (info.role) {
            .quant_plain8 => CID_PLAIN8, // dense, attn, shared_experts, routed_proj -> plain8
            .quant_expert_mxfp4 => CID_EXPERT_P3SUM_375, // default seed before knapsack over LADDER_375_V7
            else => if (std.mem.eql(u8, name, "output.weight")) CID_PLAIN8 else null,
        };
    }
    switch (info.role) {
        .quant_plain8 => {
            if (isSharedOrDenseTensor(name)) return CID_SHARED_DENSE_400;
            return CID_PLAIN8;
        },
        .quant_expert_mxfp4 => {
            const src_layer = info.layer orelse return CID_MOE_TRUNK_250;
            if (cfg.blockForSrcLayer(src_layer)) |blk| {
                return if (isHighSensMoeBlock(blk.block_index)) CID_MOE_HIGH_275 else CID_MOE_TRUNK_250;
            }
            return CID_MOE_TRUNK_250;
        },
        else => return null,
    }
}

/// Returns `cid=2` (`2.50 bpw`) for `mtp_layers.0.experts.*.w{1,2}.weight` when
/// `--quant-mtp` / Option C4 is active, and `null` otherwise.
pub fn codecForMtpTensor(name: []const u8, quant_mtp: bool) ?u8 {
    if (!quant_mtp) return null;
    if (!std.mem.startsWith(u8, name, "mtp_layers.")) return null;
    const after_prefix = name["mtp_layers.".len..];
    const dot = std.mem.indexOfScalar(u8, after_prefix, '.') orelse return null;
    const rest = after_prefix[dot + 1 ..];
    if (!std.mem.startsWith(u8, rest, "experts.")) return null;
    const after_exp = rest["experts.".len..];
    const exp_dot = std.mem.indexOfScalar(u8, after_exp, '.') orelse return null;
    const proj = after_exp[exp_dot + 1 ..];
    if (std.mem.eql(u8, proj, "w1.weight") or std.mem.eql(u8, proj, "w2.weight")) {
        return CID_MOE_TRUNK_250;
    }
    return null;
}

pub const ModelPlanSummary = struct {
    plain8_tensors: usize,
    expert_tensors: usize,
    plain8_weights: u64,
    expert_weights: u64,
    total_quant_weights: u64,
    weighted_bpw: f64,
    max_valu_4w: u8,
    emit_tile_off: bool,
    emit_blk_scale: bool,
    normative_v62_compliant: bool,
    shared_dense_tensors: usize = 0,
    shared_dense_weights: u64 = 0,
    expert_high_tensors: usize = 0,
    expert_high_weights: u64 = 0,
    expert_trunk_tensors: usize = 0,
    expert_trunk_weights: u64 = 0,
    expert_bpw: f64 = 3.75,
};

pub fn planFromConfig(cfg: *const Config) Error!ModelPlanSummary {
    return planFromConfigWithProfile(cfg, .v390_baseline);
}

pub fn planFromConfigWithProfile(cfg: *const Config, profile: PlanProfile) Error!ModelPlanSummary {
    var plain8_tensors: usize = 0;
    var expert_tensors: usize = 0;
    var shared_dense_tensors: usize = 0;
    var expert_high_tensors: usize = 0;
    var expert_trunk_tensors: usize = 0;
    var plain8_weights: u64 = 0;
    var expert_weights: u64 = 0;
    var shared_dense_weights: u64 = 0;
    var expert_high_weights: u64 = 0;
    var expert_trunk_weights: u64 = 0;

    const dim: u64 = cfg.dim;
    const gdp_q_dim: u64 = cfg.gdp.n_qk_heads * cfg.gdp.qk_head_dim;
    const gdp_k_dim: u64 = cfg.gdp.n_qk_heads * cfg.gdp.num_householder * cfg.gdp.qk_head_dim;
    const gdp_v_dim: u64 = cfg.gdp.n_v_heads * cfg.gdp.num_householder * cfg.gdp.v_head_dim;
    const gdp_vo_dim: u64 = cfg.gdp.n_v_heads * cfg.gdp.v_head_dim;
    const dsa_q_dim: u64 = cfg.n_heads * cfg.head_dim;
    const dsa_kv_dim: u64 = cfg.n_kv_heads * cfg.head_dim;
    const idx_q_dim: u64 = cfg.dsa.n_heads * cfg.dsa.head_dim;
    const idx_k_dim: u64 = cfg.dsa.head_dim;
    const dense_inter: u64 = cfg.hidden_dim;
    const shared_inter: u64 = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts;
    const exp_lat: u64 = cfg.moe.expert_latent_dim;
    const exp_inter: u64 = cfg.moe.expert_hidden_dim;
    const n_exp: u64 = cfg.moe.num_experts;

    for (cfg.blocks) |b| {
        switch (b.attn_kind) {
            .gdp => {
                plain8_tensors += 5; // wq, wk, wv, wo_gate, wo
                plain8_weights += gdp_q_dim * dim + gdp_k_dim * dim + gdp_v_dim * dim + gdp_vo_dim * dim + dim * gdp_vo_dim;
            },
            .dsa => {
                plain8_tensors += 6; // wq, wk, wv, wo, indexer.wq_b, indexer.wk
                plain8_weights += dsa_q_dim * dim + dsa_kv_dim * dim + dsa_kv_dim * dim + dim * dsa_q_dim + idx_q_dim * dim + idx_k_dim * dim;
            },
            .none => {},
        }
        switch (b.ffn_kind) {
            .dense => {
                const w = dense_inter * dim + dim * dense_inter;
                if (profile == .option_c4) {
                    shared_dense_tensors += 2;
                    shared_dense_weights += w;
                } else {
                    plain8_tensors += 2; // w1, w2
                    plain8_weights += w;
                }
            },
            .shortcut_moe => {
                const shared_w = shared_inter * dim + dim * shared_inter;
                const routed_proj_w = exp_lat * dim + dim * exp_lat;
                if (profile == .option_c4) {
                    shared_dense_tensors += 2; // shared w1/w2 -> cid=9
                    shared_dense_weights += shared_w;
                    plain8_tensors += 2; // routed_expert_down_proj/up_proj -> plain8
                    plain8_weights += routed_proj_w;
                } else {
                    plain8_tensors += 4; // shared w1/w2 + routed_expert_down_proj/up_proj
                    plain8_weights += shared_w + routed_proj_w;
                }
                const exp_cnt: usize = @intCast(n_exp * 2);
                const exp_w: u64 = n_exp * (exp_inter * exp_lat + exp_lat * exp_inter);
                expert_tensors += exp_cnt;
                expert_weights += exp_w;
                if (profile == .option_c4) {
                    if (isHighSensMoeBlock(b.block_index)) {
                        expert_high_tensors += exp_cnt;
                        expert_high_weights += exp_w;
                    } else {
                        expert_trunk_tensors += exp_cnt;
                        expert_trunk_weights += exp_w;
                    }
                }
            },
            .none => {},
        }
    }

    const lm_head_w: u64 = if (profile == .v7_375) @as(u64, cfg.vocab_size) * @as(u64, cfg.dim) else 0;
    const total = plain8_weights + shared_dense_weights + expert_weights + lm_head_w;
    if (total == 0) return Error.InvalidConfig;
    const weighted_bpw: f64 = switch (profile) {
        .v390_baseline => (@as(f64, @floatFromInt(plain8_weights)) * 8.0 +
            @as(f64, @floatFromInt(expert_weights)) * 3.75) / @as(f64, @floatFromInt(total)),
        .v7_375 => (@as(f64, @floatFromInt(plain8_weights + lm_head_w)) * 8.0 +
            @as(f64, @floatFromInt(expert_weights)) * V7_375_TARGET_ROUTED_BPW) / @as(f64, @floatFromInt(total)),
        .option_c4 => (@as(f64, @floatFromInt(plain8_weights)) * 8.0 +
            @as(f64, @floatFromInt(shared_dense_weights)) * 4.0 +
            @as(f64, @floatFromInt(expert_high_weights)) * 2.75 +
            @as(f64, @floatFromInt(expert_trunk_weights)) * 2.50) / @as(f64, @floatFromInt(total)),
    };
    const expert_bpw: f64 = if (expert_weights == 0)
        0.0
    else switch (profile) {
        .v390_baseline => 3.75,
        .v7_375 => V7_375_TARGET_ROUTED_BPW,
        .option_c4 => (@as(f64, @floatFromInt(expert_high_weights)) * 2.75 +
            @as(f64, @floatFromInt(expert_trunk_weights)) * 2.50) / @as(f64, @floatFromInt(expert_weights)),
    };
    const max_valu: u8 = switch (profile) {
        .v390_baseline, .v7_375 => if (expert_tensors > 0) 10 else 0,
        .option_c4 => if (expert_high_tensors > 0 or shared_dense_tensors > 0) 7 else if (expert_trunk_tensors > 0) 5 else 0,
    };
    const compliant = (max_valu <= MAX_VALU_4W);
    if (!compliant) return Error.NonNormativeV62Plan;

    return .{
        .plain8_tensors = plain8_tensors + @as(usize, if (profile == .v7_375) 1 else 0),
        .expert_tensors = expert_tensors,
        .plain8_weights = plain8_weights + lm_head_w,
        .expert_weights = expert_weights,
        .total_quant_weights = total,
        .weighted_bpw = weighted_bpw,
        .max_valu_4w = max_valu,
        .emit_tile_off = false,
        .emit_blk_scale = false,
        .normative_v62_compliant = compliant,
        .shared_dense_tensors = shared_dense_tensors,
        .shared_dense_weights = shared_dense_weights,
        .expert_high_tensors = expert_high_tensors,
        .expert_high_weights = expert_high_weights,
        .expert_trunk_tensors = expert_trunk_tensors,
        .expert_trunk_weights = expert_trunk_weights,
        .expert_bpw = expert_bpw,
    };
}

pub const ProjectedPackBreakdown = struct {
    embed_bytes: u64,
    lm_head_bytes: u64,
    attn_routed_bytes: u64,
    shared_dense_bytes: u64,
    expert_high_bytes: u64,
    expert_trunk_bytes: u64,
    static_bytes: u64,
    mtp_bytes: u64,
    total_bytes: u64,
};

/// Estimates the packed `.hix2pack` footprint (bytes) for Mistral-5 under
/// `profile` and optional embedding / vocab-head / MTP formats, matching the
/// Table 4.1 sizing model in `docs/mistral5-tp1-hi2-bpw-study.md`.
pub fn projectedPackBytes(
    cfg: *const Config,
    profile: PlanProfile,
    embed_row_i8: bool,
    vocab_head: bool,
    quant_mtp: bool,
) Error!ProjectedPackBreakdown {
    const plan = try planFromConfigWithProfile(cfg, profile);
    const vocab_u64: u64 = cfg.vocab_size;
    const dim_u64: u64 = cfg.dim;
    const embed_elems = vocab_u64 * dim_u64;

    const embed_bytes: u64 = if (embed_row_i8)
        embed_elems + vocab_u64 * 2 // I8 [V, H] + F16 row_scale [V]
    else
        embed_elems * 2; // F16 [V, H]

    // HIX2VHB1: 4%@p8 (8.0) + 10%@p6 (6.0) + 32%@cid9 (4.0) + 54%@cid6 (3.0) = 3.82 bpw + scales/row_ids
    const lm_head_bytes: u64 = if (vocab_head)
        @as(u64, @intFromFloat(@round(@as(f64, @floatFromInt(embed_elems)) * 3.82 / 8.0))) + vocab_u64 * 8
    else if (profile == .v7_375)
        embed_elems // plain8 (1 B/weight)
    else
        embed_elems * 2;

    const attn_routed_bytes: u64 = if (profile == .v7_375) plan.plain8_weights - embed_elems else plan.plain8_weights; // 8 bpw (1 byte/weight)
    const shared_dense_bytes: u64 = (plan.shared_dense_weights * 4) / 8; // cid=9 (4.00 bpw)
    const expert_high_bytes: u64 = switch (profile) {
        .v390_baseline, .v7_375 => (plan.expert_weights * 15) / 32, // 3.75 bpw
        .option_c4 => (plan.expert_high_weights * 11) / 32, // cid=5 (2.75 bpw)
    };
    const expert_trunk_bytes: u64 = switch (profile) {
        .v390_baseline, .v7_375 => 0,
        .option_c4 => (plan.expert_trunk_weights * 5) / 16, // cid=2 (2.50 bpw)
    };

    // Unquantized gates, norms, GDP conv/decay/retentions, and row_scale overhead (~106.5 MiB on Nano).
    const static_bytes: u64 = 106_500 * 1024;

    const mtp_exp_w: u64 = @as(u64, cfg.moe.num_experts) * 2 *
        @as(u64, cfg.moe.expert_hidden_dim) * @as(u64, cfg.moe.expert_latent_dim);
    // MTP non-expert weights (DSA attn + shared + linear + norms + routed_proj) stay F16 (~160.3 MiB on Nano).
    const mtp_non_exp_bytes: u64 = (@as(u64, cfg.n_heads * cfg.head_dim * cfg.dim * 2 +
        cfg.n_kv_heads * cfg.head_dim * cfg.dim * 2 +
        cfg.moe.expert_hidden_dim * cfg.dim * 2 +
        dim_u64 * dim_u64) * 2);
    const mtp_bytes: u64 = if (quant_mtp)
        ((mtp_exp_w * 5) / 16) + mtp_non_exp_bytes
    else
        ((mtp_exp_w / 2) + (mtp_exp_w / 32)) + mtp_non_exp_bytes;

    const total = embed_bytes + lm_head_bytes + attn_routed_bytes + shared_dense_bytes +
        expert_high_bytes + expert_trunk_bytes + static_bytes + mtp_bytes;

    return .{
        .embed_bytes = embed_bytes,
        .lm_head_bytes = lm_head_bytes,
        .attn_routed_bytes = attn_routed_bytes,
        .shared_dense_bytes = shared_dense_bytes,
        .expert_high_bytes = expert_high_bytes,
        .expert_trunk_bytes = expert_trunk_bytes,
        .static_bytes = static_bytes,
        .mtp_bytes = mtp_bytes,
        .total_bytes = total,
    };
}

pub const HfSynthOptions = struct {
    qad: bool = false,
    actual_bpw: ?f64 = null,
    quantized_tensors: ?usize = null,
    total_weights: ?u64 = null,
    text_only: bool = false,
    profile: PlanProfile = .v390_baseline,
    target_bpw: ?f64 = null,
    low_code: ?[]const u8 = null,
    high_code: ?[]const u8 = null,
    requires: []const []const u8 = &.{},
    embed_format: ?[]const u8 = null,
    lm_head_format: ?[]const u8 = null,
    mtp_quant: ?[]const u8 = null,
};

/// Synthesize a HF-compatible `config.json` with normative HI2 v6.2
/// `quantization_config` and embedded `mistral5_params` for `verify-model`,
/// `hix2`, and `qad-mistral5`.
pub fn synthesizeHfConfigJson(
    allocator: Allocator,
    cfg: *const Config,
    opts: HfSynthOptions,
) ![]u8 {
    const plan = try planFromConfigWithProfile(cfg, opts.profile);
    const actual_bpw = opts.actual_bpw orelse plan.weighted_bpw;
    const quant_tensors = opts.quantized_tensors orelse (plan.plain8_tensors + plan.shared_dense_tensors + plan.expert_tensors);
    const total_weights = opts.total_weights orelse plan.total_quant_weights;
    const default_reqs_v390 = [_][]const u8{ "u24_p3sum_k3p75", "plain8" };
    const default_reqs_c4 = [_][]const u8{
        "u24_tri_k2p5",
        "u24_tri_f1_k2p75_d4",
        "u24_tri_f1_k3_d3",
        "u24_tri_f2_k4_d2",
        "plain6",
        "plain8",
    };
    const default_reqs_v7_375 = [_][]const u8{
        "u24_p3sum_k3p25",
        "u24_p3sum_k3p5",
        "u24_p3sum_k3p75",
        "u24_tri_f2_k4_d2",
        "u24_tri_k4p25",
        "plain8",
    };
    const reqs: []const []const u8 = if (opts.requires.len > 0)
        opts.requires
    else if (opts.profile == .option_c4)
        &default_reqs_c4
    else if (opts.profile == .v7_375)
        &default_reqs_v7_375
    else
        &default_reqs_v390;
    const low_code = opts.low_code orelse switch (opts.profile) {
        .option_c4 => "u24_tri_k2p5",
        .v7_375 => "u24_p3sum_k3p25",
        .v390_baseline => "u24_p3sum_k3p75",
    };
    const high_code = opts.high_code orelse "plain8";
    const target_bpw = opts.target_bpw orelse switch (opts.profile) {
        .option_c4 => @as(f64, 2.625),
        .v7_375 => V7_375_TARGET_ROUTED_BPW,
        .v390_baseline => @as(f64, 3.90),
    };

    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    const w = &out.writer;

    try w.writeAll("{\n");
    try w.writeAll("  \"architectures\": [\"Mistral5ForCausalLM\"],\n");
    try w.writeAll("  \"model_type\": \"mistral5_nano\",\n");
    try w.writeAll("  \"torch_dtype\": \"bfloat16\",\n");
    try w.print("  \"vocab_size\": {d},\n", .{cfg.vocab_size});
    try w.print("  \"hidden_size\": {d},\n", .{cfg.dim});
    try w.print("  \"intermediate_size\": {d},\n", .{cfg.hidden_dim});
    try w.print("  \"num_hidden_layers\": {d},\n", .{cfg.n_layers});
    try w.print("  \"num_populated_layers\": {d},\n", .{cfg.blocks.len});
    try w.print("  \"num_attention_heads\": {d},\n", .{cfg.n_heads});
    try w.print("  \"num_key_value_heads\": {d},\n", .{cfg.n_kv_heads});
    try w.print("  \"head_dim\": {d},\n", .{cfg.head_dim});
    try w.print("  \"max_position_embeddings\": {d},\n", .{cfg.max_position_embeddings});
    try w.print("  \"rms_norm_eps\": {e},\n", .{cfg.norm_eps});
    try w.print("  \"rope_theta\": {d:.1},\n", .{cfg.rope_theta});
    try w.print("  \"tie_word_embeddings\": {},\n", .{cfg.tied_embeddings});
    try w.writeAll("  \"mistral5_params\": {\n");
    try w.print("    \"dim\": {d},\n", .{cfg.dim});
    try w.print("    \"n_layers\": {d},\n", .{cfg.n_layers});
    try w.print("    \"head_dim\": {d},\n", .{cfg.head_dim});
    try w.print("    \"hidden_dim\": {d},\n", .{cfg.hidden_dim});
    try w.print("    \"n_heads\": {d},\n", .{cfg.n_heads});
    try w.print("    \"n_kv_heads\": {d},\n", .{cfg.n_kv_heads});
    try w.print("    \"rope_theta\": {d:.1},\n", .{cfg.rope_theta});
    try w.print("    \"norm_eps\": {e},\n", .{cfg.norm_eps});
    try w.print("    \"vocab_size\": {d},\n", .{cfg.vocab_size});
    try w.print("    \"tied_embeddings\": {},\n", .{cfg.tied_embeddings});
    try w.print("    \"max_position_embeddings\": {d},\n", .{cfg.max_position_embeddings});
    try w.print("    \"nope\": {s},\n", .{if (cfg.is_nope) "\"nope\"" else "null"});
    try w.print("    \"hybrid_layer_pattern\": \"{s}\",\n", .{cfg.hybrid_layer_pattern});
    try w.writeAll("    \"ffn_type\": \"squared_relu\",\n");
    try w.print("    \"squared_relu_tanh_clamp_scale\": {d:.1},\n", .{cfg.squared_relu_tanh_clamp_scale});
    try w.print("    \"gdp\": {{\"n_qk_heads\": {d}, \"n_v_heads\": {d}, \"qk_head_dim\": {d}, \"v_head_dim\": {d}, \"conv_kernel_size\": {d}, \"num_householder\": {d}}},\n", .{
        cfg.gdp.n_qk_heads,
        cfg.gdp.n_v_heads,
        cfg.gdp.qk_head_dim,
        cfg.gdp.v_head_dim,
        cfg.gdp.conv_kernel_size,
        cfg.gdp.num_householder,
    });
    try w.print("    \"dsa\": {{\"topk\": {d}, \"n_heads\": {d}, \"head_dim\": {d}, \"rope_head_dim\": {d}, \"match_nope\": {}, \"norm_eps\": {e}}},\n", .{
        cfg.dsa.topk,
        cfg.dsa.n_heads,
        cfg.dsa.head_dim,
        cfg.dsa.rope_head_dim,
        cfg.dsa.match_nope,
        cfg.dsa.norm_eps,
    });
    try w.print("    \"moe\": {{\"num_experts\": {d}, \"num_experts_per_tok\": {d}, \"routed_scale\": {d:.4}, \"expert_hidden_dim\": {d}, \"num_shared_experts\": {d}, \"expert_latent_dim\": {d}, \"expert_latent_rms_norm\": {}, \"shortcut_moe_pos1\": {}}},\n", .{
        cfg.moe.num_experts,
        cfg.moe.num_experts_per_tok,
        cfg.moe.routed_scale,
        cfg.moe.expert_hidden_dim,
        cfg.moe.num_shared_experts,
        cfg.moe.expert_latent_dim,
        cfg.moe.expert_latent_rms_norm,
        cfg.moe.shortcut_moe_pos1,
    });
    try w.print("    \"residual\": {{\"wide_residual\": {{\"num_residuals\": {d}, \"wide_embedding\": {}, \"retention\": {{\"max_forget\": {d:.4}}}}}}}\n", .{
        cfg.residual.num_residuals,
        cfg.residual.wide_embedding,
        cfg.residual.max_forget,
    });
    try w.writeAll("  },\n");
    try w.writeAll("  \"quantization_config\": {\n");
    try w.writeAll("    \"quant_method\": \"hi2\",\n");
    if (opts.profile == .v7_375) {
        try w.writeAll("    \"format_version\": \"7.0\",\n");
        try w.writeAll("    \"blob_magic\": \"HI2BLOB7\",\n");
        try w.writeAll("    \"recipe\": \"3.75bpw\",\n");
        try w.writeAll("    \"zero_cid2\": true,\n");
        try w.writeAll("    \"plain8_dense_and_lm_head\": true,\n");
        try w.writeAll("    \"final_kl_enabled\": false,\n");
        try w.print("    \"outlier_promote_frac\": {d:.3},\n", .{V7_375_OUTLIER_PROMOTE_FRAC});
    } else {
        try w.writeAll("    \"format_version\": \"6.2\",\n");
    }
    try w.writeAll("    \"codebook\": \"u24_trellis\",\n");
    try w.writeAll("    \"transform\": \"fwht_1d\",\n");
    try w.writeAll("    \"activation_quant\": \"pertok_sym_int8\",\n");
    try w.writeAll("    \"outer_svh\": true,\n");
    try w.writeAll("    \"rot_in\": 128,\n");
    try w.writeAll("    \"rot_out\": 1,\n");
    try w.writeAll("    \"col_seed\": 305419896,\n");
    try w.writeAll("    \"row_seed\": 2654435769,\n");
    try w.writeAll("    \"tile\": [16, 16],\n");
    try w.writeAll("    \"requires\": [");
    for (reqs, 0..) |req, ri| {
        if (ri > 0) try w.writeAll(", ");
        try w.print("\"{s}\"", .{req});
    }
    try w.writeAll("],\n");
    try w.print("    \"low_code\": \"{s}\",\n", .{low_code});
    try w.print("    \"high_code\": \"{s}\",\n", .{high_code});
    if (@abs(target_bpw * 100.0 - @round(target_bpw * 100.0)) < 1e-6) {
        try w.print("    \"target_bpw\": {d:.2},\n", .{target_bpw});
    } else {
        try w.print("    \"target_bpw\": {d:.3},\n", .{target_bpw});
    }
    if (opts.embed_format) |ef| try w.print("    \"embed_format\": \"{s}\",\n", .{ef});
    if (opts.lm_head_format) |lf| try w.print("    \"lm_head_format\": \"{s}\",\n", .{lf});
    if (opts.mtp_quant) |mq| try w.print("    \"mtp_quant\": \"{s}\",\n", .{mq});
    try w.print("    \"actual_encoded_bpw\": {d:.6},\n", .{actual_bpw});
    try w.print("    \"actual_bpw\": {d:.6},\n", .{actual_bpw});
    try w.print("    \"quantized_tensors\": {d},\n", .{quant_tensors});
    try w.print("    \"tensor_count\": {d},\n", .{quant_tensors});
    try w.print("    \"weights\": {d},\n", .{total_weights});
    try w.writeAll("    \"rounding\": \"nearest\",\n");
    try w.print("    \"qad\": {},\n", .{opts.qad});
    try w.print("    \"text_only\": {}\n", .{opts.text_only});
    try w.writeAll("  }\n");
    try w.writeAll("}\n");

    return try allocator.dupe(u8, out.written());
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "mistral5_config parses NemoChonk params.json, 44 blocks, and 3.90 bpw normative HI2 v6.2 plan" {
    const allocator = std.testing.allocator;
    const params_json =
        \\{
        \\  "dim": 3072,
        \\  "n_layers": 72,
        \\  "head_dim": 256,
        \\  "hidden_dim": 12288,
        \\  "n_heads": 16,
        \\  "n_kv_heads": 1,
        \\  "rope_theta": 10000.0,
        \\  "norm_eps": 1e-05,
        \\  "vocab_size": 262144,
        \\  "tied_embeddings": false,
        \\  "max_position_embeddings": 1048576,
        \\  "nope": "nope",
        \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true, "norm_eps": 1e-06},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true},
        \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\  "ffn_type": "squared_relu",
        \\  "squared_relu_tanh_clamp_scale": 16.0,
        \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"max_forget": 0.1}}}
        \\}
    ;

    var cfg = try parse(allocator, params_json);
    defer cfg.deinit();

    try std.testing.expectEqual(@as(usize, 72), cfg.n_layers);
    try std.testing.expectEqual(@as(usize, 44), cfg.blockCount());
    try std.testing.expectEqual(@as(usize, 3072), cfg.dim);
    try std.testing.expectEqual(@as(usize, 9216), cfg.wideDim());
    try std.testing.expect(cfg.is_nope);

    // Block 0 = layers.0 (M), Block 1 = layers.1 (-), Block 5 = layers.5 (*E), Block 6 = layers.7 (ME)
    try std.testing.expectEqual(@as(usize, 0), cfg.blocks[0].src_layer_index);
    try std.testing.expectEqual(AttnKind.gdp, cfg.blocks[0].attn_kind);
    try std.testing.expectEqual(FfnKind.none, cfg.blocks[0].ffn_kind);

    try std.testing.expectEqual(@as(usize, 1), cfg.blocks[1].src_layer_index);
    try std.testing.expectEqual(AttnKind.none, cfg.blocks[1].attn_kind);
    try std.testing.expectEqual(FfnKind.dense, cfg.blocks[1].ffn_kind);

    try std.testing.expectEqual(@as(usize, 5), cfg.blocks[5].src_layer_index);
    try std.testing.expectEqual(@as(usize, 6), cfg.blocks[5].pattern_end_index);
    try std.testing.expectEqual(AttnKind.dsa, cfg.blocks[5].attn_kind);
    try std.testing.expectEqual(FfnKind.shortcut_moe, cfg.blocks[5].ffn_kind);

    try std.testing.expectEqual(@as(usize, 7), cfg.blocks[6].src_layer_index);
    try std.testing.expectEqual(AttnKind.gdp, cfg.blocks[6].attn_kind);
    try std.testing.expectEqual(FfnKind.shortcut_moe, cfg.blocks[6].ffn_kind);

    const plan = try planFromConfig(&cfg);
    try std.testing.expect(plan.normative_v62_compliant);
    try std.testing.expect(!plan.emit_tile_off);
    try std.testing.expect(!plan.emit_blk_scale);
    try std.testing.expect(plan.max_valu_4w <= 12);
    // 28 MoE layers * 512 experts * 2 projs = 28672 expert tensors = 90.19B params
    try std.testing.expectEqual(@as(usize, 28672), plan.expert_tensors);
    try std.testing.expectEqual(@as(u64, 90_194_313_216), plan.expert_weights);
    try std.testing.expect(plan.weighted_bpw > 3.89 and plan.weighted_bpw < 3.93);

    // Tensor role & drop/split checks
    try std.testing.expect(shouldDropTensor("layers.1.ffn.ffn.w1.qscale_weight"));
    try std.testing.expect(!shouldDropTensor("layers.1.ffn.ffn.w1.weight"));
    try std.testing.expect(isMtpTensor("mtp_layers.0.gate.weight"));
    try std.testing.expect(isMtpTensor("mtp_linear.weight"));
    try std.testing.expect(isMtpTensor("mtp_norm_h.weight"));
    try std.testing.expect(!isMtpTensor("layers.5.attention.wq.weight"));
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensor("layers.0.attention.wq.weight"));
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensor("layers.5.attention.indexer.wk.weight"));
    try std.testing.expectEqual(@as(?u8, null), codecForTensor("layers.5.attention.indexer.weights_proj.weight"));
    try std.testing.expectEqual(@as(?u8, null), codecForTensor("layers.0.attention.w_beta.weight"));
    try std.testing.expectEqual(@as(?u8, null), codecForTensor("layers.0.attention.w_decay.weight"));
    try std.testing.expectEqual(@as(?u8, CID_EXPERT_P3SUM_375), codecForTensor("layers.12.experts.7.w1.weight"));
    try std.testing.expectEqual(@as(?u8, null), codecForTensor("layers.12.experts.7.w1.weight_scale"));

    // Synthesize HF config.json and verify round-trip parsing + normative fields.
    const hf_json = try synthesizeHfConfigJson(allocator, &cfg, .{ .qad = true });
    defer allocator.free(hf_json);
    try std.testing.expect(std.mem.indexOf(u8, hf_json, "\"format_version\": \"6.2\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_json, "\"qad\": true") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_json, "blk_k") == null);
    try std.testing.expect(std.mem.indexOf(u8, hf_json, "v6_profile") == null);

    var cfg_rt = try parse(allocator, hf_json);
    defer cfg_rt.deinit();
    try std.testing.expectEqual(cfg.dim, cfg_rt.dim);
    try std.testing.expectEqual(cfg.blockCount(), cfg_rt.blockCount());
    try std.testing.expectEqualStrings(cfg.hybrid_layer_pattern, cfg_rt.hybrid_layer_pattern);
}

test "mistral5_config Option C4 mixed-rate 2.625 bpw plan, dynamic requires, and ~32.77 GiB footprint" {
    const allocator = std.testing.allocator;
    const params_json =
        \\{
        \\  "dim": 3072,
        \\  "n_layers": 72,
        \\  "head_dim": 256,
        \\  "hidden_dim": 12288,
        \\  "n_heads": 16,
        \\  "n_kv_heads": 1,
        \\  "rope_theta": 10000.0,
        \\  "norm_eps": 1e-05,
        \\  "vocab_size": 262144,
        \\  "tied_embeddings": false,
        \\  "max_position_embeddings": 1048576,
        \\  "nope": "nope",
        \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true, "norm_eps": 1e-06},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true},
        \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\  "ffn_type": "squared_relu",
        \\  "squared_relu_tanh_clamp_scale": 16.0,
        \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"max_forget": 0.1}}}
        \\}
    ;

    var cfg = try parse(allocator, params_json);
    defer cfg.deinit();

    // Baseline 3.90 behavior unchanged.
    const base_plan = try planFromConfig(&cfg);
    try std.testing.expectApproxEqAbs(@as(f64, 3.75), base_plan.expert_bpw, 1e-9);
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensorWithConfig(&cfg, "layers.7.shared_experts.w1.weight", .v390_baseline));
    try std.testing.expectEqual(@as(?u8, CID_EXPERT_P3SUM_375), codecForTensorWithConfig(&cfg, "layers.5.experts.0.w1.weight", .v390_baseline));

    // Option C4 plan: 14 high-sens MoE @ cid=5 (2.75) + 14 trunk MoE @ cid=2 (2.50) = exact 2.625 bpw.
    const c4 = try planFromConfigWithProfile(&cfg, .option_c4);
    try std.testing.expect(c4.normative_v62_compliant);
    try std.testing.expectEqual(@as(usize, 14 * 512 * 2), c4.expert_high_tensors);
    try std.testing.expectEqual(@as(usize, 14 * 512 * 2), c4.expert_trunk_tensors);
    try std.testing.expectEqual(@as(usize, 28 * 512 * 2), c4.expert_tensors);
    // 28 MoE * 2 shared + 4 dense * 2 = 64 tensors @ cid=9 (4.00 bpw)
    try std.testing.expectEqual(@as(usize, 64), c4.shared_dense_tensors);
    try std.testing.expectApproxEqAbs(@as(f64, 2.625), c4.expert_bpw, 1e-9);

    // Block -> src_layer_index mapping checks:
    // blk 5 -> src 5 (*E, high sens), blk 6 -> src 7 (ME, trunk), blk 7 -> src 9 (ME, high sens),
    // blk 30 -> src 50 (ME, trunk), blk 39 -> src 66 (ME, high sens).
    try std.testing.expectEqual(@as(?u8, CID_MOE_HIGH_275), codecForTensorWithConfig(&cfg, "layers.5.experts.0.w1.weight", .option_c4));
    try std.testing.expectEqual(@as(?u8, CID_MOE_TRUNK_250), codecForTensorWithConfig(&cfg, "layers.7.experts.0.w2.weight", .option_c4));
    try std.testing.expectEqual(@as(?u8, CID_MOE_HIGH_275), codecForTensorWithConfig(&cfg, "layers.9.experts.12.w1.weight", .option_c4));
    try std.testing.expectEqual(@as(?u8, CID_MOE_TRUNK_250), codecForTensorWithConfig(&cfg, "layers.50.experts.3.w1.weight", .option_c4));
    try std.testing.expectEqual(@as(?u8, CID_MOE_HIGH_275), codecForTensorWithConfig(&cfg, "layers.66.experts.99.w2.weight", .option_c4));

    try std.testing.expectEqual(@as(?u8, CID_SHARED_DENSE_400), codecForTensorWithConfig(&cfg, "layers.1.ffn.ffn.w1.weight", .option_c4));
    try std.testing.expectEqual(@as(?u8, CID_SHARED_DENSE_400), codecForTensorWithConfig(&cfg, "layers.7.shared_experts.w2.weight", .option_c4));
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensorWithConfig(&cfg, "layers.7.routed_expert_down_proj.weight", .option_c4));
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensorWithConfig(&cfg, "layers.7.routed_expert_up_proj.weight", .option_c4));
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensorWithConfig(&cfg, "layers.0.attention.wq.weight", .option_c4));
    try std.testing.expectEqual(@as(?u8, CID_MOE_TRUNK_250), codecForMtpTensor("mtp_layers.0.experts.7.w1.weight", true));
    try std.testing.expectEqual(@as(?u8, null), codecForMtpTensor("mtp_layers.0.shared_experts.w1.weight", true));

    // Projected Option C4 .hix2pack size ~32.77 GiB (fits comfortably inside 1x V620 32 GiB? wait: 32.77 GiB is 32.77e9 / 1024^3 -> 35.19 GB -> wait check GiB!).
    const pack = try projectedPackBytes(&cfg, .option_c4, true, true, true);
    const gib = @as(f64, @floatFromInt(pack.total_bytes)) / (1024.0 * 1024.0 * 1024.0);
    try std.testing.expect(gib > 32.4 and gib < 33.1);

    // Dynamic requires & metadata synthesis.
    const custom_reqs = [_][]const u8{ "u24_tri_k2p5", "u24_tri_f1_k2p75_d4", "u24_tri_f2_k4_d2", "plain8" };
    const hf_c4 = try synthesizeHfConfigJson(allocator, &cfg, .{
        .profile = .option_c4,
        .qad = true,
        .text_only = true,
        .requires = &custom_reqs,
        .embed_format = "hi2v5_row_i8",
        .lm_head_format = "hix2vhb1",
        .mtp_quant = "u24_tri_k2p5",
    });
    defer allocator.free(hf_c4);
    try std.testing.expect(std.mem.indexOf(u8, hf_c4, "\"u24_p3sum_k3p75\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, hf_c4, "\"u24_tri_f1_k2p75_d4\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_c4, "\"low_code\": \"u24_tri_k2p5\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_c4, "\"target_bpw\": 2.625") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_c4, "\"embed_format\": \"hi2v5_row_i8\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_c4, "\"lm_head_format\": \"hix2vhb1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_c4, "\"mtp_quant\": \"u24_tri_k2p5\"") != null);
}

test "mistral5_config HI2 v7.0 3.75 bpw recipe excludes cid=2 and preserves plain8 dense+lm_head" {
    const allocator = std.testing.allocator;
    const params_json =
        \\{
        \\  "dim": 3072,
        \\  "n_layers": 72,
        \\  "head_dim": 256,
        \\  "hidden_dim": 12288,
        \\  "n_heads": 16,
        \\  "n_kv_heads": 1,
        \\  "rope_theta": 10000.0,
        \\  "norm_eps": 1e-05,
        \\  "vocab_size": 262144,
        \\  "tied_embeddings": false,
        \\  "max_position_embeddings": 1048576,
        \\  "nope": "nope",
        \\  "dsa": {"topk": 2048, "n_heads": 4, "head_dim": 128, "rope_head_dim": 0, "match_nope": true, "norm_eps": 1e-06},
        \\  "moe": {"num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096, "num_shared_experts": 1, "expert_latent_dim": 768, "expert_latent_rms_norm": true, "shortcut_moe_pos1": true},
        \\  "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
        \\  "ffn_type": "squared_relu",
        \\  "squared_relu_tanh_clamp_scale": 16.0,
        \\  "gdp": {"n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3},
        \\  "residual": {"wide_residual": {"num_residuals": 3, "wide_embedding": false, "retention": {"max_forget": 0.1}}}
        \\}
    ;
    var cfg = try parse(allocator, params_json);
    defer cfg.deinit();

    // Zero cid=2 in v7.0 3.75 bpw ladder.
    try std.testing.expect(!ladderContainsCid2(&LADDER_375_V7));
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensorWithConfig(&cfg, "output.weight", .v7_375));
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensorWithConfig(&cfg, "layers.0.attention.wq.weight", .v7_375));
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensorWithConfig(&cfg, "layers.1.ffn.ffn.w1.weight", .v7_375));
    try std.testing.expectEqual(@as(?u8, CID_PLAIN8), codecForTensorWithConfig(&cfg, "layers.7.shared_experts.w2.weight", .v7_375));
    try std.testing.expectEqual(@as(?u8, CID_EXPERT_P3SUM_375), codecForTensorWithConfig(&cfg, "layers.12.experts.0.w1.weight", .v7_375));
    // Vision & MTP stay preserved (null = unquantized).
    try std.testing.expectEqual(@as(?u8, null), codecForTensorWithConfig(&cfg, "vision_encoder.ln_pre.weight", .v7_375));
    try std.testing.expectEqual(@as(?u8, null), codecForTensorWithConfig(&cfg, "mtp_layers.0.experts.0.w1.weight", .v7_375));

    const v7 = try planFromConfigWithProfile(&cfg, .v7_375);
    try std.testing.expectEqual(@as(usize, 28672), v7.expert_tensors);
    try std.testing.expectApproxEqAbs(@as(f64, 3.75), v7.expert_bpw, 1e-9);
    try std.testing.expect(v7.weighted_bpw > 3.90 and v7.weighted_bpw < 4.00);

    const hf_v7 = try synthesizeHfConfigJson(allocator, &cfg, .{
        .profile = .v7_375,
        .qad = true,
    });
    defer allocator.free(hf_v7);
    try std.testing.expect(std.mem.indexOf(u8, hf_v7, "\"format_version\": \"7.0\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_v7, "\"blob_magic\": \"HI2BLOB7\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_v7, "\"zero_cid2\": true") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_v7, "\"final_kl_enabled\": false") != null);
    try std.testing.expect(std.mem.indexOf(u8, hf_v7, "\"u24_tri_k2p5\"") == null);
    var cfg_rt = try parse(allocator, hf_v7);
    defer cfg_rt.deinit();
    try std.testing.expectEqual(cfg.blockCount(), cfg_rt.blockCount());
}
