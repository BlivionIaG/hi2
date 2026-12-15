//! LFM3 text backbone constants (`model.language_model.*` for LFM3-Omni-2B, flat for text-only LFM3).
//! `ModelConfig.validateKernelSupport` pins hidden/layers/heads/head_dim for `.lfm3_omni` and `.lfm3`;
//! the layer pattern below is the checkpoint's `layer_types` and is cross-checked against
//! `full_attn_layer_mask`.
const std = @import("std");
const model_config = @import("../../loader/model_config.zig");

pub const LayerKind = enum { conv, full_attn, sliding_attn };

pub const Lfm3Config = struct {
    pub const vocab_size: u32 = 128_000;
    pub const hidden: u32 = 2048;
    pub const layers: u32 = 24;
    pub const inter: u32 = 7680;
    pub const n_q: u32 = 16;
    pub const n_kv: u32 = 4;
    pub const head_dim: u32 = 128;
    pub const conv_k: u32 = 7;
    pub const sliding_window: u32 = 256;
    pub const eps: f32 = 1e-5;
    pub const full_theta: f32 = 1.0e6;
    pub const full_rope_angles: u32 = 32; // partial_rotary_factor 0.5 * head_dim / 2
    pub const sliding_theta: f32 = 1.0e4;
    pub const sliding_rope_angles: u32 = 64;

    pub const kinds: [layers]LayerKind = blk: {
        var k: [layers]LayerKind = undefined;
        for (&k, 0..) |*v, i| {
            v.* = if (i % 2 == 1 or i == 0) .conv else if (i % 4 == 2) .full_attn else .sliding_attn;
        }
        break :blk k;
    };

    pub fn fullAttnMask() u64 {
        var m: u64 = 0;
        for (kinds, 0..) |k, i| if (k == .full_attn) {
            m |= @as(u64, 1) << @intCast(i);
        };
        return m;
    }
};

pub fn checkAgainst(mc: *const model_config.ModelConfig) !void {
    if (mc.arch != .lfm3_omni and mc.arch != .lfm3) return error.WrongArch;
    if (mc.full_attn_layer_mask != Lfm3Config.fullAttnMask()) return error.LayerPatternMismatch;
}

test "layer pattern matches the checkpoint layer_types" {
    // conv conv full conv sliding conv full conv sliding conv full conv sliding conv full conv sliding conv full conv sliding conv full conv
    const expect = std.testing.expectEqual;
    try expect(LayerKind.conv, Lfm3Config.kinds[0]);
    try expect(LayerKind.conv, Lfm3Config.kinds[1]);
    try expect(LayerKind.full_attn, Lfm3Config.kinds[2]);
    try expect(LayerKind.sliding_attn, Lfm3Config.kinds[4]);
    try expect(LayerKind.full_attn, Lfm3Config.kinds[22]);
    try expect(LayerKind.conv, Lfm3Config.kinds[23]);
    var conv: u32 = 0;
    for (Lfm3Config.kinds) |k| {
        if (k == .conv) conv += 1;
    }
    try expect(@as(u32, 13), conv);
}

test "full attention mask matches the layer pattern" {
    const expect = std.testing.expectEqual;
    const expected: u64 = (@as(u64, 1) << 2) | (@as(u64, 1) << 6) | (@as(u64, 1) << 10) |
        (@as(u64, 1) << 14) | (@as(u64, 1) << 18) | (@as(u64, 1) << 22);
    try expect(expected, Lfm3Config.fullAttnMask());
    var full: u32 = 0;
    for (Lfm3Config.kinds) |k| {
        if (k == .full_attn) full += 1;
    }
    try expect(@as(u32, 6), full);
}

test "checkAgainst accepts lfm3 and lfm3_omni with matching layer pattern" {
    const expectError = std.testing.expectError;
    var mc: model_config.ModelConfig = model_config.defaultsForArch(.lfm3);
    mc.full_attn_layer_mask = Lfm3Config.fullAttnMask();
    try checkAgainst(&mc);

    mc.arch = .lfm3_omni;
    try checkAgainst(&mc);

    // Layer-pattern mismatch is rejected for both architectures.
    mc.full_attn_layer_mask ^= (@as(u64, 1) << 4);
    try expectError(error.LayerPatternMismatch, checkAgainst(&mc));
    mc.arch = .lfm3;
    try expectError(error.LayerPatternMismatch, checkAgainst(&mc));

    // Other architectures are rejected before the layer check.
    mc.full_attn_layer_mask = Lfm3Config.fullAttnMask();
    mc.arch = .qwen4_moe;
    try expectError(error.WrongArch, checkAgainst(&mc));
}

test "checkAgainst accepts a text-only LFM3 config parsed from JSON" {
    const json =
        \\{
        \\  "architectures": ["Lfm3ForCausalLM"],
        \\  "model_type": "lfm3",
        \\  "hidden_size": 2048, "intermediate_size": 7680, "head_dim": 128,
        \\  "num_attention_heads": 16, "num_key_value_heads": 4, "num_hidden_layers": 24,
        \\  "vocab_size": 128000,
        \\  "layer_types": [
        \\    "conv","conv","full_attention","conv","sliding_attention","conv",
        \\    "full_attention","conv","sliding_attention","conv","full_attention","conv",
        \\    "sliding_attention","conv","full_attention","conv","sliding_attention","conv",
        \\    "full_attention","conv","sliding_attention","conv","full_attention","conv"
        \\  ]
        \\}
    ;
    const mc = try model_config.parseConfigJson(std.testing.allocator, json);
    try checkAgainst(&mc);
    try mc.validateKernelSupport();
}

test "checkAgainst accepts a nested LFM3-Omni config parsed from JSON" {
    const json =
        \\{
        \\  "architectures": ["Lfm3OmniForConditionalGeneration"],
        \\  "model_type": "lfm3_omni",
        \\  "text_config": {
        \\    "hidden_size": 2048, "intermediate_size": 7680, "head_dim": 128,
        \\    "num_attention_heads": 16, "num_key_value_heads": 4, "num_hidden_layers": 24,
        \\    "vocab_size": 128000,
        \\    "layer_types": [
        \\      "conv","conv","full_attention","conv","sliding_attention","conv",
        \\      "full_attention","conv","sliding_attention","conv","full_attention","conv",
        \\      "sliding_attention","conv","full_attention","conv","sliding_attention","conv",
        \\      "full_attention","conv","sliding_attention","conv","full_attention","conv"
        \\    ]
        \\  }
        \\}
    ;
    const mc = try model_config.parseConfigJson(std.testing.allocator, json);
    try checkAgainst(&mc);
    try mc.validateKernelSupport();
}
