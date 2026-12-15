const std = @import("std");
const linux = std.os.linux;
const hi2_v6 = @import("hi2_v6.zig");

pub const Inkling2Defaults = struct {
    pub const vocab_size: u32 = 200_058;
    pub const padded_vocab_size: u32 = 201_024;
    pub const max_position_embeddings: usize = 1_048_576;
    pub const hidden_size: u32 = 2304;
    pub const num_hidden_layers: u32 = 24;
    pub const loop_start: u32 = 6;
    pub const loop_end: u32 = 18;
    pub const loop_num_passes: u32 = 3;
    pub const loop_gate_rank: u32 = 64;
    pub const num_attention_heads: u32 = 24;
    pub const num_key_value_heads: u32 = 8;
    pub const head_dim: u32 = 128;
    pub const sliding_window_size: u32 = 1024;
    pub const d_rel: u32 = 16;
    pub const rel_extent: u32 = 1024;
    pub const log_scaling_n_floor: u32 = 8192;
    pub const log_scaling_alpha: f32 = 0.1;
    pub const rms_norm_eps: f32 = 1.0e-6;
    pub const sconv_kernel_size: u32 = 4;
    pub const intermediate_size: u32 = 1152;
    pub const n_routed_experts: u32 = 128;
    pub const num_experts_per_tok: u32 = 8;
    pub const route_scale: f32 = 8.0;
    pub const qk_l2_clip_threshold: f32 = 22.627416997969522;
    pub const rel_l2_clip_threshold: f32 = 8.0;
    pub const n_layers_per_attn_res_block: u32 = 6;
    pub const mlp_gate_softcap: f32 = 4.0;
    pub const mlp_up_softcap: f32 = 25.0;
    pub const final_logit_softcapping: f32 = 30.0;
    pub const image_token_id: u32 = 200_054;
};

const cfg = Inkling2Defaults;

pub const ModelArch = enum {
    inkling2_loop,
    qwen4_moe,
    lfm3_omni,
    lfm3,
};

pub const QuantFormat = enum {
    none,
    hi2_v4_1,
    hi2_v5_0,
    hi2_v6_0,
    hi2_v6_1,
    hi4_v0,

    pub fn isHi2V6(self: QuantFormat) bool {
        return self == .hi2_v6_0 or self == .hi2_v6_1;
    }

    pub fn isHi4(self: QuantFormat) bool {
        return self == .hi4_v0;
    }
};

pub const ChatTemplateKind = enum {
    inkling2,
    chatml,
    lfm3,
};

pub const OutputGateKind = enum(u32) {
    sigmoid = 0,
    silu = 1,
};

pub const ModelConfig = struct {
    // Architecture & quantization dispatch
    arch: ModelArch = .inkling2_loop,
    quant_format: QuantFormat = .hi2_v4_1,
    quant_version: u32 = 4,
    hi2_rot_in: u16 = 128,
    hi2_rot_out: u16 = 1,
    hi2_blk_k: u32 = 0,
    hi2_outer_svh: bool = false,
    hi4_group_size: u32 = 32,
    hi4_rotation: bool = true,
    hi4_activation_qad: bool = false,
    hi2_col_seed: u32 = hi2_v6.SEED_COL,
    hi2_row_seed: u32 = hi2_v6.SEED_ROW_V6,
    hi2_profile_buf: [32]u8 = @splat(0),
    hi2_profile_len: u8 = 0,
    hi2_codebook_buf: [32]u8 = @splat(0),
    hi2_codebook_len: u8 = 0,
    hi2_requires_mask: u64 = 0,
    hi2_has_requires: bool = false,
    chat_template: ChatTemplateKind = .inkling2,

    // Text backbone
    vocab_size: u32 = cfg.vocab_size,
    padded_vocab_size: u32 = cfg.padded_vocab_size,
    max_position_embeddings: usize = cfg.max_position_embeddings,
    hidden_size: u32 = cfg.hidden_size,
    num_hidden_layers: u32 = cfg.num_hidden_layers,
    intermediate_size: u32 = cfg.intermediate_size,
    n_routed_experts: u32 = cfg.n_routed_experts,
    num_experts_per_tok: u32 = cfg.num_experts_per_tok,
    num_attention_heads: u32 = cfg.num_attention_heads,
    num_key_value_heads: u32 = cfg.num_key_value_heads,
    head_dim: u32 = cfg.head_dim,
    d_rel: u32 = cfg.d_rel,
    rel_extent: u32 = cfg.rel_extent,
    sliding_window_size: u32 = cfg.sliding_window_size,
    sconv_kernel_size: u32 = cfg.sconv_kernel_size,
    n_layers_per_attn_res_block: u32 = cfg.n_layers_per_attn_res_block,
    local_layer_mask: u64 = defaultLocalLayerMask(),

    // Loop / AttnRes
    loop_start: u32 = cfg.loop_start,
    loop_end: u32 = cfg.loop_end,
    loop_num_passes: u32 = cfg.loop_num_passes,
    loop_gate_rank: u32 = cfg.loop_gate_rank,

    // Qwen4 hybrid GDN / sparse attention / HC / PLE / MRoPE fields
    full_attention_interval: u32 = 4,
    full_attn_layer_mask: u64 = 0,
    shared_expert_intermediate_size: u32 = 0,
    hc_count: u32 = 1,
    hc_lowrank: u32 = 0,
    linear_conv_kernel_dim: u32 = 0,
    linear_key_head_dim: u32 = 0,
    linear_num_key_heads: u32 = 0,
    linear_num_value_heads: u32 = 0,
    linear_value_head_dim: u32 = 0,
    indexer_budget: u32 = 0,
    indexer_compress_ratio: u32 = 0,
    indexer_head_dim: u32 = 0,
    indexer_kv_heads: u32 = 0,
    indexer_n_heads: u32 = 0,
    ple_layer_id: ?u32 = null,
    ple_embed_dim: u32 = 0,
    ple_conv_kernel_size: u32 = 0,
    ngram_size: u32 = 0,
    ngram_vocab_size_base: u32 = 0,
    heads_per_ngram: u32 = 0,
    split_ngram_parts: u32 = 0,
    make_ngram_vocab_size_divisible_by: u32 = 512,
    output_gate_type: OutputGateKind = .sigmoid,
    norm_topk_prob: bool = true,
    rope_theta: f32 = 10_000_000.0,
    partial_rotary_factor: f32 = 1.0,
    mrope_interleaved: bool = false,
    mrope_section: [3]u32 = .{ 0, 0, 0 },

    // Scaling & softcaps
    final_logit_softcapping: f32 = cfg.final_logit_softcapping,
    mlp_gate_softcap: f32 = cfg.mlp_gate_softcap,
    mlp_up_softcap: f32 = cfg.mlp_up_softcap,
    rms_norm_eps: f32 = cfg.rms_norm_eps,
    route_scale: f32 = cfg.route_scale,
    qk_l2_clip_threshold: f32 = cfg.qk_l2_clip_threshold,
    rel_l2_clip_threshold: f32 = cfg.rel_l2_clip_threshold,
    log_scaling_alpha: f32 = cfg.log_scaling_alpha,
    log_scaling_n_floor: u32 = cfg.log_scaling_n_floor,

    // MTP / DSpark
    mtp_hidden_size: u32 = cfg.hidden_size,
    mtp_intermediate_size: u32 = 9216,
    mtp_markov_rank: u32 = 256,
    mtp_num_hidden_layers: u32 = 3,
    mtp_block_size: u32 = 8,
    mtp_num_attention_heads: u32 = cfg.num_attention_heads,
    mtp_num_key_value_heads: u32 = cfg.num_key_value_heads,
    mtp_head_dim: u32 = cfg.head_dim,
    mtp_sliding_window_size: u32 = cfg.sliding_window_size,
    mtp_rope_theta: f32 = 1_000_000.0,
    mtp_rms_norm_eps: f32 = cfg.rms_norm_eps,

    // Vision encoder
    vis_hidden_size: u32 = 1024,
    vis_num_hidden_layers: u32 = 23,
    vis_num_attention_heads: u32 = 16,
    vis_projection_hidden_dim: u32 = 4096,
    vis_native_patch_size: u32 = 20,
    vis_adapter_merge_size: u32 = 2,
    vis_posemb_grid_size: u32 = 32,
    vis_layer_norm_eps: f32 = 1.0e-5,
    vis_depth: u32 = 27,
    vis_intermediate_size: u32 = 4304,
    vis_out_hidden_size: u32 = 2048,
    vis_num_heads: u32 = 16,
    vis_patch_size: u32 = 16,
    vis_temporal_patch_size: u32 = 2,
    vis_spatial_merge_size: u32 = 2,
    vis_num_position_embeddings: u32 = 2304,

    // Special tokens & sampling defaults
    eos_token_id: ?u32 = null,
    eos_token_ids: [4]u32 = .{ 0, 0, 0, 0 },
    eos_token_count: u8 = 0,
    pad_token_id: ?u32 = null,
    bos_token_id: ?u32 = null,
    image_token_id: ?u32 = cfg.image_token_id,
    video_token_id: ?u32 = null,
    vision_start_token_id: ?u32 = null,
    vision_end_token_id: ?u32 = null,
    default_temperature: ?f32 = null,

    pub fn hi2Profile(self: *const ModelConfig) []const u8 {
        return self.hi2_profile_buf[0..self.hi2_profile_len];
    }

    pub fn hi2Codebook(self: *const ModelConfig) []const u8 {
        return self.hi2_codebook_buf[0..self.hi2_codebook_len];
    }

    pub fn addEosTokenId(self: *ModelConfig, id: u32) void {
        if (self.eos_token_id == null) self.eos_token_id = id;
        for (self.eos_token_ids[0..self.eos_token_count]) |existing| {
            if (existing == id) return;
        }
        if (self.eos_token_count < self.eos_token_ids.len) {
            self.eos_token_ids[self.eos_token_count] = id;
            self.eos_token_count += 1;
        }
    }

    pub fn eosTokenSlice(self: *const ModelConfig) []const u32 {
        return self.eos_token_ids[0..self.eos_token_count];
    }

    pub fn isEosToken(self: *const ModelConfig, tok: u32) bool {
        for (self.eos_token_ids[0..self.eos_token_count]) |eid| {
            if (eid == tok) return true;
        }
        if (self.eos_token_id) |eid| return tok == eid;
        return false;
    }

    fn addEosTokenIdsFromJson(self: *ModelConfig, val: std.json.Value) void {
        switch (val) {
            .integer => |i| {
                if (i >= 0 and i <= std.math.maxInt(u32)) self.addEosTokenId(@intCast(i));
            },
            .array => |arr| {
                for (arr.items) |it| {
                    if (it == .integer and it.integer >= 0 and it.integer <= std.math.maxInt(u32)) {
                        self.addEosTokenId(@intCast(it.integer));
                    }
                }
            },
            else => {},
        }
    }

    pub fn defaultLocalLayerMask() u64 {
        var mask: u64 = 0;
        var l: u32 = 0;
        while (l < cfg.num_hidden_layers) : (l += 1) {
            if (((l + 1) % cfg.n_layers_per_attn_res_block) != 0) {
                mask |= (@as(u64, 1) << @intCast(l));
            }
        }
        return mask;
    }

    pub fn isSlidingLayer(self: *const ModelConfig, layer_idx: u32) bool {
        if (layer_idx < 64) {
            return (self.local_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
        }
        return ((layer_idx + 1) % self.n_layers_per_attn_res_block) != 0;
    }

    pub fn isLoopLayer(self: *const ModelConfig, layer_idx: u32) bool {
        return layer_idx >= self.loop_start and layer_idx < self.loop_end;
    }

    pub fn totalVisits(self: *const ModelConfig) u32 {
        const span = self.loop_end -| self.loop_start;
        const extra_passes = self.loop_num_passes -| 1;
        return self.num_hidden_layers + extra_passes * span;
    }

    pub fn swaVisits(self: *const ModelConfig) u32 {
        var swa: u32 = 0;
        var l: u32 = 0;
        while (l < self.num_hidden_layers) : (l += 1) {
            if (self.isSlidingLayer(l)) {
                swa += if (self.isLoopLayer(l)) self.loop_num_passes else 1;
            }
        }
        return swa;
    }

    pub fn fullAttnVisits(self: *const ModelConfig) u32 {
        return self.totalVisits() -| self.swaVisits();
    }

    pub fn isPleLayer(self: *const ModelConfig, layer_idx: u32) bool {
        if (self.ple_layer_id) |pid| {
            return (layer_idx + 1) == pid;
        }
        return false;
    }

    pub fn isFullAttnLayer(self: *const ModelConfig, layer_idx: u32) bool {
        if (self.arch == .qwen4_moe) {
            if (layer_idx < 64) {
                return (self.full_attn_layer_mask & (@as(u64, 1) << @intCast(layer_idx))) != 0;
            }
            return ((layer_idx + 1) % @max(@as(u32, 1), self.full_attention_interval)) == 0;
        }
        return !self.isSlidingLayer(layer_idx);
    }

    pub fn validateKernelSupport(self: *const ModelConfig) !void {
        switch (self.arch) {
            .inkling2_loop => {
                if (self.hidden_size != cfg.hidden_size or
                    self.num_hidden_layers != cfg.num_hidden_layers or
                    self.n_routed_experts != cfg.n_routed_experts or
                    self.intermediate_size != cfg.intermediate_size or
                    self.num_attention_heads != cfg.num_attention_heads or
                    self.num_key_value_heads != cfg.num_key_value_heads or
                    self.head_dim != cfg.head_dim)
                {
                    return error.UnsupportedModelDimensions;
                }
            },
            .lfm3_omni, .lfm3 => {
                if (self.hidden_size != 2048 or
                    self.num_hidden_layers != 24 or
                    self.num_attention_heads != 16 or
                    self.num_key_value_heads != 4 or
                    self.head_dim != 128)
                {
                    return error.UnsupportedModelDimensions;
                }
            },
            .qwen4_moe => {
                if (self.hidden_size < 128 or
                    self.hidden_size > 4096 or
                    (self.hidden_size % 128) != 0 or
                    self.num_hidden_layers < 1 or
                    self.num_hidden_layers > 128 or
                    self.n_routed_experts < 1 or
                    self.n_routed_experts > 512 or
                    self.num_experts_per_tok < 1 or
                    self.num_experts_per_tok > 16 or
                    self.intermediate_size < 128 or
                    (self.intermediate_size % 128) != 0 or
                    self.shared_expert_intermediate_size < 128 or
                    (self.shared_expert_intermediate_size % 128) != 0 or
                    self.hc_count != 4 or
                    self.hc_lowrank < 64 or
                    (self.hc_lowrank % 64) != 0 or
                    self.head_dim != 256 or
                    self.num_attention_heads < 1 or
                    self.num_key_value_heads < 1 or
                    (self.num_attention_heads % self.num_key_value_heads) != 0 or
                    self.linear_conv_kernel_dim != 4 or
                    self.linear_key_head_dim != 128 or
                    self.linear_value_head_dim != 128 or
                    self.indexer_head_dim != 128 or
                    self.indexer_compress_ratio != 4)
                {
                    return error.UnsupportedModelDimensions;
                }
            },
        }
    }

    pub fn applyGenerationConfigJson(self: *ModelConfig, allocator: std.mem.Allocator, gen_json_bytes: []const u8) void {
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, gen_json_bytes, .{}) catch return;
        defer parsed.deinit();
        if (parsed.value != .object) return;
        const obj = parsed.value.object;
        if (obj.get("eos_token_id")) |ev| self.addEosTokenIdsFromJson(ev);
        if (self.pad_token_id == null) {
            if (obj.get("pad_token_id")) |pv| self.pad_token_id = extractFirstTokenId(pv);
        }
        if (self.bos_token_id == null) {
            if (obj.get("bos_token_id")) |bv| self.bos_token_id = extractFirstTokenId(bv);
        }
        if (self.default_temperature == null) {
            if (obj.get("temperature")) |tv| self.default_temperature = jsonFloatF32(tv);
        }
    }
};

fn jsonIntU32(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        else => null,
    };
}

fn jsonIntUsize(val: std.json.Value) ?usize {
    return switch (val) {
        .integer => |i| if (i > 0) @intCast(i) else null,
        else => null,
    };
}

fn jsonFloatF32(val: std.json.Value) ?f32 {
    return switch (val) {
        .float => |f| @floatCast(f),
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn extractFirstTokenId(val: std.json.Value) ?u32 {
    return switch (val) {
        .integer => |i| if (i >= 0 and i <= std.math.maxInt(u32)) @intCast(i) else null,
        .array => |arr| blk: {
            for (arr.items) |it| {
                if (it == .integer and it.integer >= 0 and it.integer <= std.math.maxInt(u32)) {
                    break :blk @intCast(it.integer);
                }
            }
            break :blk null;
        },
        else => null,
    };
}

fn parseHi2QuantVersion(qobj: std.json.ObjectMap) !struct { fmt: QuantFormat, ver: u32 } {
    const v_val = qobj.get("format_version") orelse qobj.get("version");
    if (v_val) |vv| {
        switch (vv) {
            .integer => |i| switch (i) {
                4 => return .{ .fmt = .hi2_v4_1, .ver = 4 },
                5 => return .{ .fmt = .hi2_v5_0, .ver = 5 },
                6 => return .{ .fmt = .hi2_v6_0, .ver = 6 },
                else => return error.UnsupportedHi2Version,
            },
            .float => |f| {
                if (f == 4.0 or f == 4.1) return .{ .fmt = .hi2_v4_1, .ver = 4 };
                if (f == 5.0) return .{ .fmt = .hi2_v5_0, .ver = 5 };
                if (f == 6.0) return .{ .fmt = .hi2_v6_0, .ver = 6 };
                if (f == 6.1) return .{ .fmt = .hi2_v6_1, .ver = 6 };
                if (f == 6.2) return .{ .fmt = .hi2_v6_1, .ver = 6 };
                if (f == 6.3) return .{ .fmt = .hi2_v6_1, .ver = 6 };
                return error.UnsupportedHi2Version;
            },
            .string => |s| {
                if (std.mem.eql(u8, s, "4") or std.mem.eql(u8, s, "4.0") or std.mem.eql(u8, s, "4.1") or
                    std.mem.eql(u8, s, "v4") or std.mem.eql(u8, s, "v4.0") or std.mem.eql(u8, s, "v4.1") or
                    std.mem.eql(u8, s, "hi2v4") or std.mem.eql(u8, s, "hi2v4.0") or std.mem.eql(u8, s, "hi2v4.1"))
                {
                    return .{ .fmt = .hi2_v4_1, .ver = 4 };
                }
                if (std.mem.eql(u8, s, "5") or std.mem.eql(u8, s, "5.0") or
                    std.mem.eql(u8, s, "v5") or std.mem.eql(u8, s, "v5.0") or
                    std.mem.eql(u8, s, "hi2v5") or std.mem.eql(u8, s, "hi2v5.0"))
                {
                    return .{ .fmt = .hi2_v5_0, .ver = 5 };
                }
                if (std.mem.eql(u8, s, "6") or std.mem.eql(u8, s, "6.0") or
                    std.mem.eql(u8, s, "v6") or std.mem.eql(u8, s, "v6.0") or
                    std.mem.eql(u8, s, "hi2v6") or std.mem.eql(u8, s, "hi2v6.0"))
                {
                    return .{ .fmt = .hi2_v6_0, .ver = 6 };
                }
                if (std.mem.eql(u8, s, "6.1") or
                    std.mem.eql(u8, s, "v6.1") or
                    std.mem.eql(u8, s, "hi2v6.1") or
                    std.mem.eql(u8, s, "6.2") or
                    std.mem.eql(u8, s, "v6.2") or
                    std.mem.eql(u8, s, "hi2v6.2") or
                    std.mem.eql(u8, s, "6.3") or
                    std.mem.eql(u8, s, "v6.3") or
                    std.mem.eql(u8, s, "hi2v6.3"))
                {
                    return .{ .fmt = .hi2_v6_1, .ver = 6 };
                }
                return error.UnsupportedHi2Version;
            },
            else => return error.UnsupportedHi2Version,
        }
    }
    return .{ .fmt = .hi2_v4_1, .ver = 4 };
}

fn copyShortHi2Str(dst: *[32]u8, len_out: *u8, val: std.json.Value) ![]const u8 {
    if (val != .string) return error.UnsupportedHi2Config;
    const s = val.string;
    if (s.len > dst.len) return error.UnsupportedHi2Config;
    @memcpy(dst[0..s.len], s);
    len_out.* = @intCast(s.len);
    return dst[0..s.len];
}

pub fn defaultsForArch(arch: ModelArch) ModelConfig {
    return switch (arch) {
        .inkling2_loop => .{},
        .lfm3_omni, .lfm3 => .{
            .arch = arch,
            .chat_template = .lfm3,
            .final_logit_softcapping = 0.0,
            .mlp_gate_softcap = 0.0,
            .mlp_up_softcap = 0.0,
            .route_scale = 1.0,
            .loop_start = 0,
            .loop_end = 0,
            .loop_num_passes = 1,
            .local_layer_mask = 0,
            .mtp_num_hidden_layers = 1,
        },
        .qwen4_moe => .{
            .arch = .qwen4_moe,
            .chat_template = .chatml,
            .final_logit_softcapping = 0.0,
            .mlp_gate_softcap = 0.0,
            .mlp_up_softcap = 0.0,
            .route_scale = 1.0,
            .loop_start = 0,
            .loop_end = 0,
            .loop_num_passes = 1,
            .local_layer_mask = 0,
            .mtp_num_hidden_layers = 1,
        },
    };
}

pub fn parseConfigJson(allocator: std.mem.Allocator, json_bytes: []const u8) !ModelConfig {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidConfigJson;
    const obj = parsed.value.object;

    var detected_arch: ?ModelArch = null;
    if (obj.get("model_type")) |mt| {
        if (mt == .string) {
            if (std.mem.eql(u8, mt.string, "inkling2_loop")) {
                detected_arch = .inkling2_loop;
            } else if (std.mem.eql(u8, mt.string, "qwen4_moe") or std.mem.eql(u8, mt.string, "qwen4_moe_text") or std.mem.eql(u8, mt.string, "qwen4_exp")) {
                detected_arch = .qwen4_moe;
            } else if (std.mem.eql(u8, mt.string, "lfm3_omni")) {
                detected_arch = .lfm3_omni;
            } else if (std.mem.eql(u8, mt.string, "lfm3")) {
                detected_arch = .lfm3;
            }
        }
    }
    if (detected_arch == null) {
        if (obj.get("architectures")) |ar| {
            if (ar == .array) {
                for (ar.array.items) |a| {
                    if (a != .string) continue;
                    if (std.mem.eql(u8, a.string, "Inkling2LoopForConditionalGeneration")) {
                        detected_arch = .inkling2_loop;
                        break;
                    } else if (std.mem.eql(u8, a.string, "Qwen4MoeForConditionalGeneration") or std.mem.eql(u8, a.string, "Qwen4ExpForConditionalGeneration")) {
                        detected_arch = .qwen4_moe;
                        break;
                    } else if (std.mem.eql(u8, a.string, "Lfm3OmniForConditionalGeneration")) {
                        detected_arch = .lfm3_omni;
                        break;
                    } else if (std.mem.eql(u8, a.string, "Lfm3ForCausalLM") or std.mem.eql(u8, a.string, "Lfm3TextForCausalLM")) {
                        detected_arch = .lfm3;
                        break;
                    }
                }
            }
        }
    }
    const arch = detected_arch orelse return error.UnsupportedModelArchitecture;

    var quant_format: QuantFormat = .none;
    var quant_version: u32 = 0;
    var hi2_rot_in: u16 = 128;
    var hi2_rot_out: u16 = 1;
    var hi2_blk_k: u32 = 0;
    var hi2_outer_svh: ?bool = null;
    var hi2_col_seed: u32 = hi2_v6.SEED_COL;
    var hi2_row_seed: u32 = hi2_v6.SEED_ROW_V6;
    var hi2_profile_buf: [32]u8 = @splat(0);
    var hi2_profile_len: u8 = 0;
    var hi2_codebook_buf: [32]u8 = @splat(0);
    var hi2_codebook_len: u8 = 0;
    var hi2_requires_mask: u64 = 0;
    var hi2_has_requires: bool = false;
    var hi4_group_size: u32 = 32;
    var hi4_rotation: bool = true;
    var hi4_activation_qad: bool = false;
    if (obj.get("quantization_config")) |qc| {
        if (qc == .object) {
            if (qc.object.get("quant_method")) |qm| {
                if (qm != .string) return error.UnsupportedQuantMethod;
                if (std.mem.eql(u8, qm.string, "hi2")) {
                    const hv = try parseHi2QuantVersion(qc.object);
                    quant_format = hv.fmt;
                    quant_version = hv.ver;
                } else if (std.mem.eql(u8, qm.string, "hi4")) {
                    quant_format = .hi4_v0;
                    quant_version = 0;
                    if (qc.object.get("version")) |vv| {
                        if (vv != .string) return error.UnsupportedHi4Version;
                        if (!std.mem.eql(u8, vv.string, "hi4-v0") and
                            !std.mem.eql(u8, vv.string, "v0") and
                            !std.mem.eql(u8, vv.string, "0")) return error.UnsupportedHi4Version;
                    }
                    if (qc.object.get("group_size")) |gv| {
                        const g = jsonIntU32(gv) orelse return error.UnsupportedHi4Config;
                        if (g != 16 and g != 32) return error.UnsupportedHi4Config;
                        hi4_group_size = g;
                    }
                    if (qc.object.get("rotation")) |rv| {
                        if (rv != .string) return error.UnsupportedHi4Config;
                        if (std.mem.eql(u8, rv.string, "had")) {
                            hi4_rotation = true;
                        } else if (std.mem.eql(u8, rv.string, "none")) {
                            hi4_rotation = false;
                        } else return error.UnsupportedHi4Config;
                    }
                    if (qc.object.get("activation_qad")) |qv| {
                        if (qv != .bool) return error.UnsupportedHi4Config;
                        hi4_activation_qad = qv.bool;
                    }
                } else {
                    return error.UnsupportedQuantMethod;
                }
            } else if (qc.object.get("format_version") != null or qc.object.get("version") != null) {
                return error.UnsupportedQuantMethod;
            }
            if (qc.object.get("rot_in")) |rv| {
                const r_u = jsonIntU32(rv) orelse return error.UnsupportedHi2Rotation;
                if (r_u != 128 and r_u != 256 and r_u != 512) return error.UnsupportedHi2Rotation;
                hi2_rot_in = @intCast(r_u);
            }
            if (qc.object.get("rot_out")) |rv| {
                const r_u = jsonIntU32(rv) orelse return error.UnsupportedHi2Rotation;
                if (r_u != 1 and r_u != 128) return error.UnsupportedHi2Rotation;
                hi2_rot_out = @intCast(r_u);
            }
            if (qc.object.get("blk_k")) |bkv| {
                if (bkv != .null) {
                    const bk = jsonIntU32(bkv) orelse return error.UnsupportedHi2Config;
                    // v6.2 configs emit blk_k=0 when block scales are disabled.
                    if (bk != 0 and (bk % hi2_rot_in) != 0) return error.UnsupportedHi2Config;
                    if (!quant_format.isHi2V6()) return error.UnsupportedHi2Config;
                    hi2_blk_k = bk;
                }
            }
            if (qc.object.get("outer_svh")) |osv| {
                if (osv != .bool) return error.UnsupportedHi2Config;
                hi2_outer_svh = osv.bool;
            }
            if (qc.object.get("col_seed")) |csv| {
                hi2_col_seed = jsonIntU32(csv) orelse return error.UnsupportedHi2Config;
            }
            if (qc.object.get("row_seed")) |rsv| {
                hi2_row_seed = jsonIntU32(rsv) orelse return error.UnsupportedHi2Config;
            }
            if (qc.object.get("profile")) |pv| {
                _ = try copyShortHi2Str(&hi2_profile_buf, &hi2_profile_len, pv);
            }
            if (qc.object.get("codebook")) |cbv| {
                const cb_name = try copyShortHi2Str(&hi2_codebook_buf, &hi2_codebook_len, cbv);
                if (quant_format.isHi2V6() and !std.mem.eql(u8, cb_name, "u24_trellis")) {
                    return error.UnsupportedHi2Codebook;
                }
            }
            if (qc.object.get("requires")) |reqv| {
                if (reqv != .array) return error.UnsupportedHi2Config;
                hi2_has_requires = true;
                for (reqv.array.items) |it| {
                    if (it != .string) return error.UnsupportedHi2Config;
                    if (quant_format.isHi2V6()) {
                        const cid = hi2_v6.codeIdByName(it.string) orelse return error.UnsupportedHi2Codec;
                        hi2_requires_mask |= (@as(u64, 1) << @intCast(cid));
                    }
                }
            }
        }
    }

    var mc = defaultsForArch(arch);
    mc.quant_format = quant_format;
    mc.quant_version = quant_version;
    mc.hi2_rot_in = hi2_rot_in;
    mc.hi2_rot_out = hi2_rot_out;
    mc.hi2_blk_k = hi2_blk_k;
    mc.hi2_outer_svh = hi2_outer_svh orelse quant_format.isHi2V6();
    mc.hi4_group_size = hi4_group_size;
    mc.hi4_rotation = hi4_rotation;
    mc.hi4_activation_qad = hi4_activation_qad;
    mc.hi2_col_seed = hi2_col_seed;
    mc.hi2_row_seed = hi2_row_seed;
    mc.hi2_profile_buf = hi2_profile_buf;
    mc.hi2_profile_len = hi2_profile_len;
    mc.hi2_codebook_buf = hi2_codebook_buf;
    mc.hi2_codebook_len = hi2_codebook_len;
    mc.hi2_requires_mask = hi2_requires_mask;
    mc.hi2_has_requires = hi2_has_requires;

    if (obj.get("eos_token_id")) |ev| mc.addEosTokenIdsFromJson(ev);
    if (obj.get("pad_token_id")) |pv| mc.pad_token_id = extractFirstTokenId(pv);
    if (obj.get("bos_token_id")) |bv| mc.bos_token_id = extractFirstTokenId(bv);
    if (obj.get("image_token_id")) |iv| mc.image_token_id = extractFirstTokenId(iv);
    if (obj.get("video_token_id")) |vv| mc.video_token_id = extractFirstTokenId(vv);
    if (obj.get("vision_start_token_id")) |vs| mc.vision_start_token_id = extractFirstTokenId(vs);
    if (obj.get("vision_end_token_id")) |ve| mc.vision_end_token_id = extractFirstTokenId(ve);

    const text_obj: std.json.ObjectMap = if (obj.get("text_config")) |tc| blk: {
        if (tc == .object) break :blk tc.object;
        break :blk obj;
    } else obj;

    // LFM3 keeps its special-token ids inside text_config, not at the top level.
    if (arch == .lfm3_omni) {
        if (text_obj.get("eos_token_id")) |ev| mc.addEosTokenIdsFromJson(ev);
        if (text_obj.get("pad_token_id")) |pv| mc.pad_token_id = extractFirstTokenId(pv);
        if (text_obj.get("bos_token_id")) |bv| mc.bos_token_id = extractFirstTokenId(bv);
    }

    if (text_obj.get("hidden_size")) |v| if (jsonIntU32(v)) |x| {
        mc.hidden_size = x;
    };
    if (text_obj.get("num_hidden_layers")) |v| if (jsonIntU32(v)) |x| {
        mc.num_hidden_layers = x;
    };
    if (text_obj.get("intermediate_size")) |v| if (jsonIntU32(v)) |x| {
        mc.intermediate_size = x;
    };
    if (text_obj.get("moe_intermediate_size")) |v| if (jsonIntU32(v)) |x| {
        mc.intermediate_size = x;
    };
    if (text_obj.get("n_routed_experts")) |v| if (jsonIntU32(v)) |x| {
        mc.n_routed_experts = x;
    };
    if (text_obj.get("num_experts")) |v| if (jsonIntU32(v)) |x| {
        mc.n_routed_experts = x;
    };
    if (text_obj.get("num_experts_per_tok")) |v| if (jsonIntU32(v)) |x| {
        mc.num_experts_per_tok = x;
    };
    if (text_obj.get("shared_expert_intermediate_size")) |v| if (jsonIntU32(v)) |x| {
        mc.shared_expert_intermediate_size = x;
    };
    if (text_obj.get("num_attention_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.num_attention_heads = x;
    };
    if (text_obj.get("num_key_value_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.num_key_value_heads = x;
    };
    if (text_obj.get("head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.head_dim = x;
    };
    if (text_obj.get("d_rel")) |v| if (jsonIntU32(v)) |x| {
        mc.d_rel = x;
    };
    if (text_obj.get("rel_extent")) |v| if (jsonIntU32(v)) |x| {
        mc.rel_extent = x;
    };
    if (text_obj.get("sliding_window_size")) |v| if (jsonIntU32(v)) |x| {
        mc.sliding_window_size = x;
    };
    if (text_obj.get("sconv_kernel_size")) |v| if (jsonIntU32(v)) |x| {
        mc.sconv_kernel_size = x;
    };
    if (text_obj.get("n_layers_per_attn_res_block")) |v| if (jsonIntU32(v)) |x| {
        mc.n_layers_per_attn_res_block = @max(@as(u32, 1), x);
    };
    if (text_obj.get("full_attention_interval")) |v| if (jsonIntU32(v)) |x| {
        mc.full_attention_interval = @max(@as(u32, 1), x);
    };
    if (text_obj.get("hc_count")) |v| if (jsonIntU32(v)) |x| {
        mc.hc_count = x;
    };
    if (text_obj.get("hc_lowrank")) |v| if (jsonIntU32(v)) |x| {
        mc.hc_lowrank = x;
    };
    if (text_obj.get("linear_conv_kernel_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_conv_kernel_dim = x;
    };
    if (text_obj.get("linear_key_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_key_head_dim = x;
    };
    if (text_obj.get("linear_num_key_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_num_key_heads = x;
    };
    if (text_obj.get("linear_num_value_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_num_value_heads = x;
    };
    if (text_obj.get("linear_value_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.linear_value_head_dim = x;
    };
    if (text_obj.get("indexer_budget")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_budget = x;
    };
    if (text_obj.get("indexer_compress_ratio")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_compress_ratio = x;
    };
    if (text_obj.get("indexer_head_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_head_dim = x;
    };
    if (text_obj.get("indexer_kv_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_kv_heads = x;
    };
    if (text_obj.get("indexer_n_heads")) |v| if (jsonIntU32(v)) |x| {
        mc.indexer_n_heads = x;
    };
    if (text_obj.get("ple_embed_dim")) |v| if (jsonIntU32(v)) |x| {
        mc.ple_embed_dim = x;
    };
    if (text_obj.get("ple_conv_kernel_size")) |v| if (jsonIntU32(v)) |x| {
        mc.ple_conv_kernel_size = x;
    };
    if (text_obj.get("ngram_size")) |v| if (jsonIntU32(v)) |x| {
        mc.ngram_size = x;
    };
    if (text_obj.get("ngram_vocab_size_base")) |v| if (jsonIntU32(v)) |x| {
        mc.ngram_vocab_size_base = x;
    };
    if (text_obj.get("heads_per_ngram")) |v| if (jsonIntU32(v)) |x| {
        mc.heads_per_ngram = x;
    };
    if (text_obj.get("split_ngram_parts")) |v| if (jsonIntU32(v)) |x| {
        mc.split_ngram_parts = x;
    };
    if (text_obj.get("make_ngram_vocab_size_divisible_by")) |v| if (jsonIntU32(v)) |x| {
        mc.make_ngram_vocab_size_divisible_by = @max(@as(u32, 1), x);
    };
    if (text_obj.get("norm_topk_prob")) |v| if (v == .bool) {
        mc.norm_topk_prob = v.bool;
    };
    if (text_obj.get("output_gate_type")) |v| if (v == .string) {
        if (std.mem.eql(u8, v.string, "silu") or std.mem.eql(u8, v.string, "swish")) {
            mc.output_gate_type = .silu;
        } else {
            mc.output_gate_type = .sigmoid;
        }
    };

    if (text_obj.get("ple_layer_ids")) |plv| {
        if (plv == .array and plv.array.items.len > 0) {
            if (jsonIntU32(plv.array.items[0])) |x| mc.ple_layer_id = x;
        }
    }

    if (text_obj.get("vocab_size")) |v| if (jsonIntU32(v)) |x| {
        mc.padded_vocab_size = x;
        mc.vocab_size = x;
    };
    if (text_obj.get("unpadded_vocab_size")) |v| if (jsonIntU32(v)) |x| {
        mc.vocab_size = x;
    };

    if (text_obj.get("max_position_embeddings")) |v| if (jsonIntUsize(v)) |x| {
        mc.max_position_embeddings = x;
    };
    if (text_obj.get("model_max_length")) |v| if (jsonIntUsize(v)) |x| {
        mc.max_position_embeddings = x;
    };

    if (text_obj.get("layer_types")) |ltv| {
        if (ltv == .array) {
            var full_mask: u64 = 0;
            for (ltv.array.items, 0..) |it, idx| {
                if (idx < 64 and it == .string and std.mem.eql(u8, it.string, "full_attention")) {
                    full_mask |= (@as(u64, 1) << @intCast(idx));
                }
            }
            mc.full_attn_layer_mask = full_mask;
        }
    } else if (arch == .qwen4_moe) {
        var full_mask: u64 = 0;
        var l: u32 = 0;
        const limit = @min(@as(u32, 64), mc.num_hidden_layers);
        while (l < limit) : (l += 1) {
            if (((l + 1) % mc.full_attention_interval) == 0) {
                full_mask |= (@as(u64, 1) << @intCast(l));
            }
        }
        mc.full_attn_layer_mask = full_mask;
    }

    if (text_obj.get("rope_parameters")) |rpv| {
        if (rpv == .object) {
            const rpo = rpv.object;
            if (rpo.get("rope_theta")) |v| if (jsonFloatF32(v)) |x| {
                mc.rope_theta = x;
            };
            if (rpo.get("partial_rotary_factor")) |v| if (jsonFloatF32(v)) |x| {
                mc.partial_rotary_factor = x;
            };
            if (rpo.get("mrope_interleaved")) |v| if (v == .bool) {
                mc.mrope_interleaved = v.bool;
            };
            if (rpo.get("mrope_section")) |msv| {
                if (msv == .array) {
                    for (0..@min(msv.array.items.len, 3)) |si| {
                        if (jsonIntU32(msv.array.items[si])) |x| mc.mrope_section[si] = x;
                    }
                }
            }
        }
    } else if (text_obj.get("rope_theta")) |v| {
        if (jsonFloatF32(v)) |x| mc.rope_theta = x;
    }
    if (text_obj.get("partial_rotary_factor")) |v| if (jsonFloatF32(v)) |x| {
        mc.partial_rotary_factor = x;
    };

    if (text_obj.get("local_layer_ids")) |llv| {
        if (llv == .array) {
            var mask: u64 = 0;
            for (llv.array.items) |it| {
                if (it == .integer and it.integer >= 0 and it.integer < 64) {
                    mask |= (@as(u64, 1) << @intCast(it.integer));
                }
            }
            mc.local_layer_mask = mask;
        }
    } else if (arch == .inkling2_loop) {
        var mask: u64 = 0;
        var l: u32 = 0;
        const limit = @min(@as(u32, 64), mc.num_hidden_layers);
        while (l < limit) : (l += 1) {
            if (((l + 1) % mc.n_layers_per_attn_res_block) != 0) {
                mask |= (@as(u64, 1) << @intCast(l));
            }
        }
        mc.local_layer_mask = mask;
    }

    if (text_obj.get("loop_config")) |lc| {
        if (lc == .object) {
            if (lc.object.get("core_start")) |v| if (jsonIntU32(v)) |x| {
                mc.loop_start = x;
            };
            if (lc.object.get("core_end")) |v| if (jsonIntU32(v)) |x| {
                mc.loop_end = x;
            };
            if (lc.object.get("num_passes")) |v| if (jsonIntU32(v)) |x| {
                mc.loop_num_passes = x;
            };
            if (lc.object.get("gate_rank")) |v| if (jsonIntU32(v)) |x| {
                mc.loop_gate_rank = x;
            };
        }
    }

    if (text_obj.get("final_logit_softcapping")) |v| if (jsonFloatF32(v)) |x| {
        mc.final_logit_softcapping = x;
    };
    if (text_obj.get("mlp_gate_softcap")) |v| if (jsonFloatF32(v)) |x| {
        mc.mlp_gate_softcap = x;
    };
    if (text_obj.get("mlp_up_softcap")) |v| if (jsonFloatF32(v)) |x| {
        mc.mlp_up_softcap = x;
    };
    if (text_obj.get("rms_norm_eps")) |v| if (jsonFloatF32(v)) |x| {
        mc.rms_norm_eps = x;
    };
    if (text_obj.get("route_scale")) |v| if (jsonFloatF32(v)) |x| {
        mc.route_scale = x;
    };
    if (text_obj.get("qk_l2_clip_threshold")) |v| if (jsonFloatF32(v)) |x| {
        mc.qk_l2_clip_threshold = x;
    };
    if (text_obj.get("rel_l2_clip_threshold")) |v| if (jsonFloatF32(v)) |x| {
        mc.rel_l2_clip_threshold = x;
    };
    if (text_obj.get("log_scaling_alpha")) |v| if (jsonFloatF32(v)) |x| {
        mc.log_scaling_alpha = x;
    };
    if (text_obj.get("log_scaling_n_floor")) |v| if (jsonIntU32(v)) |x| {
        mc.log_scaling_n_floor = x;
    };
    if (text_obj.get("eos_token_id")) |ev| mc.addEosTokenIdsFromJson(ev);
    if (mc.pad_token_id == null) {
        if (text_obj.get("pad_token_id")) |pv| mc.pad_token_id = extractFirstTokenId(pv);
    }
    if (mc.bos_token_id == null) {
        if (text_obj.get("bos_token_id")) |bv| mc.bos_token_id = extractFirstTokenId(bv);
    }

    if (obj.get("mtp_config")) |mv| {
        if (mv == .object) {
            const mo = mv.object;
            if (mo.get("hidden_size")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_hidden_size = x;
            };
            if (mo.get("intermediate_size")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_intermediate_size = x;
            };
            if (mo.get("markov_rank")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_markov_rank = x;
            };
            if (mo.get("num_hidden_layers")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_num_hidden_layers = x;
            };
            if (mo.get("block_size")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_block_size = x;
            };
            if (mo.get("num_attention_heads")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_num_attention_heads = x;
            };
            if (mo.get("num_key_value_heads")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_num_key_value_heads = x;
            };
            if (mo.get("head_dim")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_head_dim = x;
            };
            if (mo.get("sliding_window_size")) |v| if (jsonIntU32(v)) |x| {
                mc.mtp_sliding_window_size = x;
            };
            if (mo.get("rope_theta")) |v| if (jsonFloatF32(v)) |x| {
                mc.mtp_rope_theta = x;
            };
            if (mo.get("rms_norm_eps")) |v| if (jsonFloatF32(v)) |x| {
                mc.mtp_rms_norm_eps = x;
            };
        }
    }
    if (text_obj.get("mtp_num_hidden_layers")) |v| if (jsonIntU32(v)) |x| {
        mc.mtp_num_hidden_layers = x;
    };
    if (text_obj.get("num_nextn_predict_layers")) |v| if (jsonIntU32(v)) |x| {
        mc.mtp_num_hidden_layers = x;
    };

    if (obj.get("vision_config")) |vv| {
        if (vv == .object) {
            const vo = vv.object;
            if (vo.get("hidden_size")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_hidden_size = x;
            };
            if (vo.get("num_hidden_layers")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_num_hidden_layers = x;
            };
            if (vo.get("num_attention_heads")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_num_attention_heads = x;
            };
            if (vo.get("projection_hidden_dim")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_projection_hidden_dim = x;
            };
            if (vo.get("native_patch_size")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_native_patch_size = x;
            };
            if (vo.get("adapter_merge_size")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_adapter_merge_size = x;
            };
            if (vo.get("posemb_grid_size")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_posemb_grid_size = x;
            };
            if (vo.get("layer_norm_eps")) |v| if (jsonFloatF32(v)) |x| {
                mc.vis_layer_norm_eps = x;
            };
            if (vo.get("depth")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_depth = x;
            };
            if (vo.get("intermediate_size")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_intermediate_size = x;
            };
            if (vo.get("out_hidden_size")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_out_hidden_size = x;
            };
            if (vo.get("num_heads")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_num_heads = x;
            };
            if (vo.get("patch_size")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_patch_size = x;
            };
            if (vo.get("temporal_patch_size")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_temporal_patch_size = x;
            };
            if (vo.get("spatial_merge_size")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_spatial_merge_size = x;
            };
            if (vo.get("num_position_embeddings")) |v| if (jsonIntU32(v)) |x| {
                mc.vis_num_position_embeddings = x;
            };
        }
    }

    return mc;
}

pub fn readSmallFilePosix(allocator: std.mem.Allocator, path: []const u8, max_bytes: usize) !?[]u8 {
    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);

    const rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    if (linux.errno(rc) != .SUCCESS) return null;
    const fd: linux.fd_t = @intCast(rc);
    defer _ = linux.close(fd);

    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(allocator);
    var buf: [16384]u8 = undefined;
    while (true) {
        const r = linux.read(fd, &buf, buf.len);
        if (linux.errno(r) != .SUCCESS) return error.ReadFailed;
        if (r == 0) break;
        if (out.items.len + r > max_bytes) return error.FileTooLarge;
        try out.appendSlice(allocator, buf[0..r]);
    }
    return try out.toOwnedSlice(allocator);
}

pub fn loadFromDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8) !?ModelConfig {
    const cfg_path = try std.fmt.allocPrint(allocator, "{s}/config.json", .{dir_path});
    defer allocator.free(cfg_path);
    const cfg_bytes = std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 * 1024 * 1024)) catch return null;
    defer allocator.free(cfg_bytes);

    var mc = try parseConfigJson(allocator, cfg_bytes);

    const gen_path = try std.fmt.allocPrint(allocator, "{s}/generation_config.json", .{dir_path});
    defer allocator.free(gen_path);
    if (std.Io.Dir.cwd().readFileAlloc(io, gen_path, allocator, .limited(1024 * 1024))) |gen_bytes| {
        defer allocator.free(gen_bytes);
        mc.applyGenerationConfigJson(allocator, gen_bytes);
    } else |_| {}
    return mc;
}

test "parseConfigJson extracts Inkling-2-Mini text, mtp, vision, and generation fields" {
    const sample =
        \\{
        \\  "architectures": ["Inkling2LoopForConditionalGeneration"],
        \\  "eos_token_id": 200006,
        \\  "model_type": "inkling2_loop",
        \\  "quantization_config": {"quant_method": "hi2", "version": "4.1"},
        \\  "mtp_config": {"hidden_size": 2304, "intermediate_size": 9216, "markov_rank": 256, "num_hidden_layers": 3, "block_size": 8, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128},
        \\  "text_config": {
        \\    "hidden_size": 2304,
        \\    "intermediate_size": 1152,
        \\    "local_layer_ids": [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22],
        \\    "loop_config": {"core_end": 18, "core_start": 6, "gate_rank": 64, "num_passes": 3},
        \\    "model_max_length": 1048576,
        \\    "n_layers_per_attn_res_block": 6,
        \\    "n_routed_experts": 128,
        \\    "num_attention_heads": 24,
        \\    "num_hidden_layers": 24,
        \\    "num_key_value_heads": 8,
        \\    "head_dim": 128,
        \\    "d_rel": 16,
        \\    "rel_extent": 1024,
        \\    "sliding_window_size": 1024,
        \\    "unpadded_vocab_size": 200058,
        \\    "vocab_size": 201024
        \\  },
        \\  "vision_config": {"hidden_size": 1024, "num_hidden_layers": 23, "num_attention_heads": 16, "projection_hidden_dim": 4096, "native_patch_size": 20, "posemb_grid_size": 32}
        \\}
    ;
    var mc = try parseConfigJson(std.testing.allocator, sample);
    mc.applyGenerationConfigJson(std.testing.allocator, "{\"eos_token_id\":200006,\"pad_token_id\":199999,\"temperature\":1.0}");

    try mc.validateKernelSupport();
    try std.testing.expectEqual(@as(u32, 200_058), mc.vocab_size);
    try std.testing.expectEqual(@as(u32, 201_024), mc.padded_vocab_size);
    try std.testing.expectEqual(@as(usize, 1_048_576), mc.max_position_embeddings);
    try std.testing.expectEqual(@as(u32, 48), mc.totalVisits());
    try std.testing.expectEqual(@as(u32, 40), mc.swaVisits());
    try std.testing.expectEqual(@as(u32, 8), mc.fullAttnVisits());
    try std.testing.expect(mc.isSlidingLayer(0));
    try std.testing.expect(!mc.isSlidingLayer(5));
    try std.testing.expect(!mc.isLoopLayer(5));
    try std.testing.expect(mc.isLoopLayer(6));
    try std.testing.expectEqual(@as(?u32, 200006), mc.eos_token_id);
    try std.testing.expectEqual(@as(?u32, 199999), mc.pad_token_id);
    try std.testing.expectEqual(@as(u32, 256), mc.mtp_markov_rank);
    try std.testing.expectEqual(@as(u32, 23), mc.vis_num_hidden_layers);

    const bad_arch = "{\"architectures\":[\"LlamaForCausalLM\"],\"model_type\":\"llama\"}";
    try std.testing.expectError(error.UnsupportedModelArchitecture, parseConfigJson(std.testing.allocator, bad_arch));

    const bad_quant = "{\"model_type\":\"inkling2_loop\",\"quantization_config\":{\"quant_method\":\"gptq\"}}";
    try std.testing.expectError(error.UnsupportedQuantMethod, parseConfigJson(std.testing.allocator, bad_quant));
}

test "parseConfigJson extracts Qwen4-35B-A3B geometry, multi-EOS, and HI2 v5.0 config" {
    const qwen4_sample =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "image_token_id": 248056,
        \\  "video_token_id": 248057,
        \\  "vision_start_token_id": 248053,
        \\  "vision_end_token_id": 248054,
        \\  "quantization_config": {"quant_method": "hi2", "format_version": 5, "rot_in": 256, "rot_out": 128},
        \\  "text_config": {
        \\    "hidden_size": 2048,
        \\    "num_hidden_layers": 40,
        \\    "num_attention_heads": 16,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "num_experts": 256,
        \\    "num_experts_per_tok": 8,
        \\    "moe_intermediate_size": 512,
        \\    "shared_expert_intermediate_size": 512,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 256,
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_key_head_dim": 128,
        \\    "linear_num_key_heads": 16,
        \\    "linear_num_value_heads": 32,
        \\    "linear_value_head_dim": 128,
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": 128,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": 4,
        \\    "ple_embed_dim": 2048,
        \\    "ple_conv_kernel_size": 4,
        \\    "ple_layer_ids": [2],
        \\    "ngram_size": 3,
        \\    "ngram_vocab_size_base": 10000000,
        \\    "heads_per_ngram": 8,
        \\    "split_ngram_parts": 128,
        \\    "make_ngram_vocab_size_divisible_by": 512,
        \\    "output_gate_type": "sigmoid",
        \\    "vocab_size": 248320,
        \\    "max_position_embeddings": 1048576,
        \\    "bos_token_id": 248044,
        \\    "eos_token_id": 248044,
        \\    "full_attention_interval": 4,
        \\    "layer_types": [
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention",
        \\      "linear_attention", "linear_attention", "linear_attention", "full_attention"
        \\    ],
        \\    "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 0.25, "mrope_interleaved": true, "mrope_section": [11, 11, 10]}
        \\  }
        \\}
    ;
    var mc = try parseConfigJson(std.testing.allocator, qwen4_sample);
    mc.applyGenerationConfigJson(std.testing.allocator, "{\"eos_token_id\":[248046,248044],\"pad_token_id\":248044,\"temperature\":1.0}");

    try mc.validateKernelSupport();
    try std.testing.expectEqual(ModelArch.qwen4_moe, mc.arch);
    try std.testing.expectEqual(QuantFormat.hi2_v5_0, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 5), mc.quant_version);
    try std.testing.expectEqual(@as(u16, 256), mc.hi2_rot_in);
    try std.testing.expectEqual(@as(u16, 128), mc.hi2_rot_out);
    try std.testing.expectEqual(ChatTemplateKind.chatml, mc.chat_template);
    try std.testing.expectEqual(@as(u32, 10), @popCount(mc.full_attn_layer_mask));
    try std.testing.expectEqual(@as(u32, 256), mc.n_routed_experts);
    try std.testing.expectEqual(@as(u32, 512), mc.intermediate_size);
    try std.testing.expectEqual(@as(u32, 256), mc.head_dim);
    try std.testing.expectEqual(@as(?u32, 2), mc.ple_layer_id);
    try std.testing.expect(mc.isPleLayer(1));
    try std.testing.expect(!mc.isPleLayer(2));
    try std.testing.expect(!mc.isFullAttnLayer(0));
    try std.testing.expect(mc.isFullAttnLayer(3));
    try std.testing.expectEqual(OutputGateKind.sigmoid, mc.output_gate_type);
    try std.testing.expectEqual(@as(u32, 512), mc.make_ngram_vocab_size_divisible_by);
    try std.testing.expect(mc.norm_topk_prob);
    try std.testing.expectEqual(@as(f32, 1.0), mc.route_scale);
    try std.testing.expectEqual(@as(u32, 128), mc.split_ngram_parts);
    try std.testing.expectEqual(@as(f32, 0.25), mc.partial_rotary_factor);
    try std.testing.expect(mc.mrope_interleaved);
    try std.testing.expectEqualSlices(u32, &.{ 11, 11, 10 }, &mc.mrope_section);
    try std.testing.expectEqual(@as(usize, 2), mc.eosTokenSlice().len);
    try std.testing.expect(mc.isEosToken(248046));
    try std.testing.expect(mc.isEosToken(248044));
    try std.testing.expect(!mc.isEosToken(1));

    const unquant = "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"model_type\":\"qwen4_moe\",\"text_config\":{\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":256,\"moe_intermediate_size\":512}}";
    const mc_unq = try parseConfigJson(std.testing.allocator, unquant);
    try std.testing.expectEqual(QuantFormat.none, mc_unq.quant_format);
    try std.testing.expectEqual(@as(u32, 0), mc_unq.quant_version);

    const bad_rot = "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"version\":\"5.0\",\"rot_in\":64},\"text_config\":{\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":256,\"moe_intermediate_size\":512}}";
    try std.testing.expectError(error.UnsupportedHi2Rotation, parseConfigJson(std.testing.allocator, bad_rot));
}

test "parseConfigJson detects LFM3-Omni and reads the backbone from text_config" {
    const json =
        \\{
        \\  "architectures": ["Lfm3OmniForConditionalGeneration"],
        \\  "model_type": "lfm3_omni",
        \\  "image_token_id": 125030,
        \\  "video_token_id": 125029,
        \\  "text_config": {
        \\    "hidden_size": 2048, "intermediate_size": 7680, "head_dim": 128,
        \\    "num_attention_heads": 16, "num_key_value_heads": 4, "num_hidden_layers": 24,
        \\    "vocab_size": 128000, "max_position_embeddings": 128000,
        \\    "bos_token_id": 124894, "eos_token_id": 124900, "pad_token_id": 124893,
        \\    "layer_types": ["conv","conv","full_attention","conv","sliding_attention"]
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, json);
    try std.testing.expectEqual(ModelArch.lfm3_omni, mc.arch);
    try std.testing.expectEqual(ChatTemplateKind.lfm3, mc.chat_template);
    try std.testing.expectEqual(QuantFormat.none, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 2048), mc.hidden_size);
    try std.testing.expectEqual(@as(u32, 7680), mc.intermediate_size);
    try std.testing.expectEqual(@as(u32, 128000), mc.vocab_size);
    try std.testing.expectEqual(@as(?u32, 124894), mc.bos_token_id);
    try std.testing.expect(mc.isEosToken(124900));
    try std.testing.expectEqual(@as(?u32, 125030), mc.image_token_id);
    // only layer 2 is "full_attention"; sliding_attention and conv are not
    try std.testing.expectEqual(@as(u64, 1 << 2), mc.full_attn_layer_mask);
}

test "parseConfigJson detects Qwen4Exp and parses vision_config" {
    const json =
        \\{
        \\  "architectures": ["Qwen4ExpForConditionalGeneration"],
        \\  "model_type": "qwen4_exp",
        \\  "image_token_id": 248056,
        \\  "vision_config": {
        \\    "depth": 27, "hidden_size": 1152, "intermediate_size": 4304,
        \\    "out_hidden_size": 2560, "num_heads": 16, "patch_size": 16,
        \\    "temporal_patch_size": 2, "spatial_merge_size": 2,
        \\    "num_position_embeddings": 2304
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
        \\    "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256, "moe_intermediate_size": 512
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, json);
    try std.testing.expectEqual(ModelArch.qwen4_moe, mc.arch);
    try std.testing.expectEqual(@as(u32, 27), mc.vis_depth);
    try std.testing.expectEqual(@as(u32, 1152), mc.vis_hidden_size);
    try std.testing.expectEqual(@as(u32, 4304), mc.vis_intermediate_size);
    try std.testing.expectEqual(@as(u32, 2560), mc.vis_out_hidden_size);
    try std.testing.expectEqual(@as(u32, 16), mc.vis_num_heads);
    try std.testing.expectEqual(@as(u32, 16), mc.vis_patch_size);
    try std.testing.expectEqual(@as(u32, 2), mc.vis_temporal_patch_size);
    try std.testing.expectEqual(@as(u32, 2), mc.vis_spatial_merge_size);
    try std.testing.expectEqual(@as(u32, 2304), mc.vis_num_position_embeddings);
}

test "parseConfigJson parses HI2 v6.0 metadata and rejects unknown HI2 versions" {
    const v6_sample =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "6.0",
        \\    "codebook": "u24_trellis",
        \\    "requires": ["plain8", "u24_tri_f2_k4_d2"],
        \\    "outer_svh": true,
        \\    "profile": "quality",
        \\    "rot_in": 128,
        \\    "rot_out": 1,
        \\    "col_seed": 305419896,
        \\    "row_seed": 2654435769
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
        \\    "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256, "moe_intermediate_size": 512
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, v6_sample);
    try std.testing.expectEqual(QuantFormat.hi2_v6_0, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 6), mc.quant_version);
    try std.testing.expect(mc.hi2_outer_svh);
    try std.testing.expectEqual(@as(u16, 128), mc.hi2_rot_in);
    try std.testing.expectEqual(@as(u16, 1), mc.hi2_rot_out);
    try std.testing.expectEqual(@as(u32, 0x12345678), mc.hi2_col_seed);
    try std.testing.expectEqual(@as(u32, 0x9E3779B9), mc.hi2_row_seed);
    try std.testing.expectEqualStrings("quality", mc.hi2Profile());
    try std.testing.expectEqualStrings("u24_trellis", mc.hi2Codebook());
    try std.testing.expect(mc.hi2_has_requires);
    try std.testing.expectEqual((@as(u64, 1) << 23) | (@as(u64, 1) << 9), mc.hi2_requires_mask);

    // Integer format_version: 6 also parses as v6.0
    const v6_int = "{\"architectures\":[\"Qwen4MoeForConditionalGeneration\"],\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":6,\"outer_svh\":false},\"text_config\":{\"hidden_size\":2048,\"num_hidden_layers\":40,\"num_attention_heads\":16,\"num_key_value_heads\":2,\"head_dim\":256,\"num_experts\":256,\"moe_intermediate_size\":512}}";
    const mc_int = try parseConfigJson(std.testing.allocator, v6_int);
    try std.testing.expectEqual(QuantFormat.hi2_v6_0, mc_int.quant_format);
    try std.testing.expectEqual(@as(u32, 6), mc_int.quant_version);
    try std.testing.expect(!mc_int.hi2_outer_svh);

    // Unknown HI2 versions MUST fail loudly (never silently downgrade to v4 or v5)
    const bad_ver_str = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"7.0\"}}";
    try std.testing.expectError(error.UnsupportedHi2Version, parseConfigJson(std.testing.allocator, bad_ver_str));
    const bad_ver_minor = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.4\"}}";
    try std.testing.expectError(error.UnsupportedHi2Version, parseConfigJson(std.testing.allocator, bad_ver_minor));
    const v62 = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.2\",\"blk_k\":0,\"requires\":[\"u24_p3sum_k2\",\"u24_tri_k2p5\"]}}";
    const mc_v62 = try parseConfigJson(std.testing.allocator, v62);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc_v62.quant_format);
    try std.testing.expectEqual(@as(u32, 6), mc_v62.quant_version);
    try std.testing.expectEqual(@as(u32, 0), mc_v62.hi2_blk_k);
    const v63 = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.3\"}}";
    const mc_v63 = try parseConfigJson(std.testing.allocator, v63);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc_v63.quant_format);
    const bad_ver_int = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":99}}";
    try std.testing.expectError(error.UnsupportedHi2Version, parseConfigJson(std.testing.allocator, bad_ver_int));
    const bad_ver_txt = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"version\":\"abc\"}}";
    try std.testing.expectError(error.UnsupportedHi2Version, parseConfigJson(std.testing.allocator, bad_ver_txt));

    // Unknown v6 codebook or unknown required codec MUST fail
    const bad_cb = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.0\",\"codebook\":\"bogus\"}}";
    try std.testing.expectError(error.UnsupportedHi2Codebook, parseConfigJson(std.testing.allocator, bad_cb));
    const bad_codec = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.0\",\"requires\":[\"plain8\",\"nope_codec\"]}}";
    try std.testing.expectError(error.UnsupportedHi2Codec, parseConfigJson(std.testing.allocator, bad_codec));
}

test "parseConfigJson parses HI2 v6.1 metadata and validates optional blk_k" {
    const v61_sample =
        \\{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "6.1",
        \\    "codebook": "u24_trellis",
        \\    "requires": ["plain8", "u24_tri_f2_k4_d2"],
        \\    "outer_svh": true,
        \\    "rot_in": 128,
        \\    "rot_out": 128,
        \\    "blk_k": 128
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 2048, "num_hidden_layers": 40, "num_attention_heads": 16,
        \\    "num_key_value_heads": 2, "head_dim": 256, "num_experts": 256, "moe_intermediate_size": 512
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, v61_sample);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc.quant_format);
    try std.testing.expect(mc.quant_format.isHi2V6());
    try std.testing.expectEqual(@as(u32, 6), mc.quant_version);
    try std.testing.expect(mc.hi2_outer_svh);
    try std.testing.expectEqual(@as(u16, 128), mc.hi2_rot_in);
    try std.testing.expectEqual(@as(u16, 128), mc.hi2_rot_out);
    try std.testing.expectEqual(@as(u32, 128), mc.hi2_blk_k);

    // Optional blk_k omitted or null parses with hi2_blk_k == 0; float 6.1 and "v6.1"/"hi2v6.1" accepted
    const v61_no_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":6.1,\"blk_k\":null,\"rot_in\":256}}";
    const mc_no_bk = try parseConfigJson(std.testing.allocator, v61_no_bk);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc_no_bk.quant_format);
    try std.testing.expectEqual(@as(u32, 0), mc_no_bk.hi2_blk_k);
    try std.testing.expectEqual(@as(u16, 256), mc_no_bk.hi2_rot_in);

    const v61_prefix = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"hi2v6.1\",\"blk_k\":256,\"rot_in\":128}}";
    const mc_pfx = try parseConfigJson(std.testing.allocator, v61_prefix);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc_pfx.quant_format);
    try std.testing.expectEqual(@as(u32, 256), mc_pfx.hi2_blk_k);

    // Negative blk_k validation
    const zero_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"blk_k\":0}}";
    const mc_zero_bk = try parseConfigJson(std.testing.allocator, zero_bk);
    try std.testing.expectEqual(@as(u32, 0), mc_zero_bk.hi2_blk_k);
    const neg_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"blk_k\":-128}}";
    try std.testing.expectError(error.UnsupportedHi2Config, parseConfigJson(std.testing.allocator, neg_bk));
    const unaligned_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"rot_in\":256,\"blk_k\":128}}";
    try std.testing.expectError(error.UnsupportedHi2Config, parseConfigJson(std.testing.allocator, unaligned_bk));
    const v5_bk = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":5,\"blk_k\":128}}";
    try std.testing.expectError(error.UnsupportedHi2Config, parseConfigJson(std.testing.allocator, v5_bk));
    const bad_cb_v61 = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi2\",\"format_version\":\"6.1\",\"codebook\":\"bogus\"}}";
    try std.testing.expectError(error.UnsupportedHi2Codebook, parseConfigJson(std.testing.allocator, bad_cb_v61));
}

test "parseConfigJson and validateKernelSupport accept Qwen3.8-Flash-Next (qwen4_exp HI2 v6.1)" {
    const flash_next_cfg =
        \\{
        \\  "architectures": ["Qwen4ExpForConditionalGeneration"],
        \\  "model_type": "qwen4_exp",
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "6.1",
        \\    "codebook": "u24_trellis",
        \\    "requires": ["plain8", "u24_p3sum_k3p75", "u24_p4sum_f3", "u24_p4sum_k3p25", "u24_tri_f2_k4p25_d2"],
        \\    "outer_svh": true,
        \\    "rot_in": 128,
        \\    "rot_out": 1,
        \\    "blk_k": 128
        \\  },
        \\  "text_config": {
        \\    "hidden_size": 2560,
        \\    "hc_count": 4,
        \\    "hc_lowrank": 320,
        \\    "num_hidden_layers": 48,
        \\    "num_experts": 512,
        \\    "num_experts_per_tok": 10,
        \\    "moe_intermediate_size": 640,
        \\    "shared_expert_intermediate_size": 640,
        \\    "num_attention_heads": 24,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 256,
        \\    "linear_num_key_heads": 16,
        \\    "linear_key_head_dim": 128,
        \\    "linear_num_value_heads": 48,
        \\    "linear_value_head_dim": 128,
        \\    "linear_conv_kernel_dim": 4,
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": 128,
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": 4,
        \\    "ple_layer_ids": [2],
        \\    "ple_embed_dim": 2560,
        \\    "mtp_num_hidden_layers": 1,
        \\    "vocab_size": 248320
        \\  }
        \\}
    ;
    const mc = try parseConfigJson(std.testing.allocator, flash_next_cfg);
    try mc.validateKernelSupport();
    try std.testing.expectEqual(ModelArch.qwen4_moe, mc.arch);
    try std.testing.expectEqual(QuantFormat.hi2_v6_1, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 2560), mc.hidden_size);
    try std.testing.expectEqual(@as(u32, 320), mc.hc_lowrank);
    try std.testing.expectEqual(@as(u32, 48), mc.num_hidden_layers);
    try std.testing.expectEqual(@as(u32, 512), mc.n_routed_experts);
    try std.testing.expectEqual(@as(u32, 10), mc.num_experts_per_tok);
    try std.testing.expectEqual(@as(u32, 640), mc.intermediate_size);
    try std.testing.expectEqual(@as(u32, 640), mc.shared_expert_intermediate_size);
    try std.testing.expectEqual(@as(u32, 24), mc.num_attention_heads);
    try std.testing.expectEqual(@as(u32, 48), mc.linear_num_value_heads);
    try std.testing.expect(!mc.isPleLayer(0));
    try std.testing.expect(mc.isPleLayer(1));
    try std.testing.expect(!mc.isPleLayer(2));
}

test "parseConfigJson accepts HI4 v0 and rejects unknown HI4 versions" {
    const hi4_sample =
        \\{"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe",
        \\ "quantization_config":{"quant_method":"hi4","version":"hi4-v0",
        \\ "group_size":16,"rotation":"had","activation_qad":true,
        \\ "activation_quant":"per_token_asym_int4"},
        \\ "text_config":{"hidden_size":2048,"num_hidden_layers":16}}
    ;
    const mc = try parseConfigJson(std.testing.allocator, hi4_sample);
    try std.testing.expectEqual(QuantFormat.hi4_v0, mc.quant_format);
    try std.testing.expectEqual(@as(u32, 0), mc.quant_version);
    try std.testing.expectEqual(@as(u32, 16), mc.hi4_group_size);
    try std.testing.expect(mc.hi4_rotation);
    try std.testing.expect(mc.hi4_activation_qad);

    const bad_ver = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi4\",\"version\":\"hi4-v9\"}}";
    try std.testing.expectError(error.UnsupportedHi4Version, parseConfigJson(std.testing.allocator, bad_ver));
    const bad_group = "{\"model_type\":\"qwen4_moe\",\"quantization_config\":{\"quant_method\":\"hi4\",\"group_size\":24}}";
    try std.testing.expectError(error.UnsupportedHi4Config, parseConfigJson(std.testing.allocator, bad_group));
}
