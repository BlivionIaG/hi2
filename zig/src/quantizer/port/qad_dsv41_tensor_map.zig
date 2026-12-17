// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! DeepSeek-V4.1 checkpoint tensor-name to QAD decoder-layer role map.
//!
//! Pure, allocation-free classification of checkpoint tensor names. The map
//! recognises the common Hugging Face DeepSeek spellings
//! (`model.layers.<N>.self_attn.*`, `mlp.*`, `input_layernorm`,
//! `post_attention_layernorm`, `embed_tokens`, `lm_head`, `visual.*`,
//! `engram.*`) as well as the shorter DeepSeek-V4.1 source spellings
//! (`layers.<N>.attn.*`, `ffn.*`, `attn_norm`, `ffn_norm`, `embed`, `head`,
//! `vision.*`, `aligner.*`), including `w1`/`w2`/`w3` expert projections.
//! Unknown or malformed names classify as `.unknown` and never panic.
//!
//! `Role.engram` and `Role.vision` are non-QAD buckets; `isQadRole` returns
//! false for them and for `.unknown`. `enorm`/`hnorm` are mapped to
//! `.engram` as non-QAD tensors (in the V4.1 runtime those are draft/MTP
//! input norms; the checkpoint groups them with the engram/PLE material).
//!
//! `o_proj` has no exact counterpart in the grouped V4.1 output projection
//! (`o_a` + `o_b`), so it gets its own `.o_proj` role rather than being
//! silently aliased to one grouped stage. Fused gate+up weights use the
//! `*_gate_up` roles; `fused_experts` is true only when an `experts.<proj>`
//! tensor has no expert index (a multi-expert stacked block).

const std = @import("std");

pub const Role = enum {
    unknown,
    q_a,
    q_b,
    kv_a,
    kv_b,
    o_a,
    o_b,
    o_proj,
    q_a_norm,
    kv_a_norm,
    input_norm,
    post_attention_norm,
    shared_expert_gate,
    shared_expert_up,
    shared_expert_down,
    shared_expert_gate_up,
    routed_expert_gate,
    routed_expert_up,
    routed_expert_down,
    routed_expert_gate_up,
    router_gate,
    router_bias,
    embedding,
    lm_head,
    final_norm,
    hc_attn_fn,
    hc_attn_base,
    hc_attn_scale,
    hc_ffn_fn,
    hc_ffn_base,
    hc_ffn_scale,
    hc_head,
    attn_sink,
    compressor,
    indexer,
    engram,
    vision,
};

pub const SparseKind = enum {
    none,
    compressor_wkv,
    compressor_wgate,
    compressor_norm,
    compressor_unknown,
    indexer_wq_b,
    indexer_wk,
    indexer_weights_proj,
    indexer_k_norm,
    indexer_unknown,
};

pub const TensorInfo = struct {
    layer: ?usize = null,
    role: Role = .unknown,
    expert: ?usize = null,
    fused_experts: bool = false,
    sparse: SparseKind = .none,

    pub fn isQad(self: TensorInfo) bool {
        return isQadRole(self.role);
    }
};

pub fn isQadRole(role: Role) bool {
    return switch (role) {
        .unknown,
        .engram,
        .vision,
        .final_norm,
        .hc_attn_fn,
        .hc_attn_base,
        .hc_attn_scale,
        .hc_ffn_fn,
        .hc_ffn_base,
        .hc_ffn_scale,
        .hc_head,
        .attn_sink,
        => false,
        else => true,
    };
}

const MAX_SEGMENTS = 32;

fn splitSegments(name: []const u8, out: *[MAX_SEGMENTS][]const u8) ?usize {
    if (name.len == 0) return 0;
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, name, '.');
    while (it.next()) |seg| {
        if (n >= out.len) return null;
        out[n] = seg;
        n += 1;
    }
    return n;
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn isDecimal(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (c < '0' or c > '9') return false;
    }
    return true;
}

fn parseDecimal(s: []const u8) ?usize {
    if (!isDecimal(s)) return null;
    var v: usize = 0;
    for (s) |c| {
        const d: usize = @intCast(c - '0');
        if (v > (std.math.maxInt(usize) - d) / 10) return null;
        v = v * 10 + d;
    }
    return v;
}

fn containsSegment(segs: []const []const u8, lit: []const u8) bool {
    for (segs) |seg| {
        if (eql(seg, lit)) return true;
    }
    return false;
}

fn findSegmentIndex(segs: []const []const u8, lit: []const u8) ?usize {
    for (segs, 0..) |seg, idx| {
        if (eql(seg, lit)) return idx;
    }
    return null;
}

fn isVisionSegment(seg: []const u8) bool {
    return eql(seg, "visual") or
        eql(seg, "vision") or
        eql(seg, "vision_tower") or
        eql(seg, "aligner");
}

fn containsVision(segs: []const []const u8) bool {
    for (segs) |seg| {
        if (isVisionSegment(seg)) return true;
    }
    return false;
}

fn isEngramSegment(seg: []const u8) bool {
    return eql(seg, "engram") or
        std.mem.startsWith(u8, seg, "engram_") or
        eql(seg, "ple") or
        eql(seg, "ple_embedding") or
        eql(seg, "ngram_embedding") or
        eql(seg, "enorm") or
        eql(seg, "hnorm");
}

fn containsEngram(segs: []const []const u8) bool {
    for (segs) |seg| {
        if (isEngramSegment(seg)) return true;
    }
    return false;
}

fn isParamSuffix(seg: []const u8) bool {
    return eql(seg, "weight") or
        eql(seg, "bias") or
        eql(seg, "scale") or
        eql(seg, "scale_inv") or
        eql(seg, "weight_scale") or
        eql(seg, "weight_scale_inv") or
        eql(seg, "weight_scale_2") or
        eql(seg, "scale_2") or
        eql(seg, "amax") or
        eql(seg, "weight_amax") or
        eql(seg, "outer_scale_denominator") or
        eql(seg, "denominator") or
        eql(seg, "global_scale") or
        eql(seg, "base_layer");
}

fn moduleLen(segs: []const []const u8) usize {
    var n = segs.len;
    while (n > 0 and isParamSuffix(segs[n - 1])) : (n -= 1) {}
    return n;
}

fn attentionSubrole(body: []const []const u8) ?Role {
    for (body) |seg| {
        if (eql(seg, "indexer")) return .indexer;
        if (eql(seg, "compressor")) return .compressor;
    }
    return null;
}

fn sparseKind(body: []const []const u8) SparseKind {
    var role = attentionSubrole(body) orelse return .none;
    for (body) |seg| {
        if (eql(seg, "compressor")) {
            role = .compressor;
            break;
        }
        if (eql(seg, "indexer")) {
            role = .indexer;
            break;
        }
    }
    switch (role) {
        .compressor => {
            for (body) |seg| {
                if (eql(seg, "wkv") or eql(seg, "wkv_proj")) return .compressor_wkv;
                if (eql(seg, "wgate") or eql(seg, "gate_proj")) return .compressor_wgate;
                if (eql(seg, "norm") or eql(seg, "compressor_norm")) return .compressor_norm;
            }
            return .compressor_unknown;
        },
        .indexer => {
            for (body) |seg| {
                if (eql(seg, "wq_b") or eql(seg, "wq")) return .indexer_wq_b;
                if (eql(seg, "wk") or eql(seg, "wk_proj")) return .indexer_wk;
                if (eql(seg, "weights_proj") or eql(seg, "head_weights")) return .indexer_weights_proj;
                if (eql(seg, "k_norm") or eql(seg, "key_norm")) return .indexer_k_norm;
            }
            return .indexer_unknown;
        },
        else => return .none,
    }
}

fn isAttnSink(body: []const []const u8) bool {
    for (body) |seg| {
        if (eql(seg, "attn_sink") or eql(seg, "attention_sink") or eql(seg, "attention_sinks")) return true;
    }
    return false;
}

const MhcKind = enum { fn_, base, scale };

fn mhcKind(seg: []const u8) ?MhcKind {
    if (eql(seg, "fn") or eql(seg, "hc_fn") or std.mem.endsWith(u8, seg, "_fn")) return .fn_;
    if (eql(seg, "base") or eql(seg, "hc_base") or std.mem.endsWith(u8, seg, "_base")) return .base;
    if (eql(seg, "scale") or eql(seg, "hc_scale") or std.mem.endsWith(u8, seg, "_scale")) return .scale;
    return null;
}

fn mhcRole(body: []const []const u8) ?Role {
    if (body.len == 0) return null;
    const raw_last = body[body.len - 1];
    for (body) |seg| {
        if (eql(seg, "hc_head") or std.mem.startsWith(u8, seg, "hc_head_")) return .hc_head;
    }
    const mlen = moduleLen(body);
    const last = if (mlen == 0) body[body.len - 1] else body[mlen - 1];

    if (std.mem.startsWith(u8, last, "hc_attn_")) {
        const kind = mhcKind(last["hc_attn_".len..]) orelse return null;
        return switch (kind) {
            .fn_ => .hc_attn_fn,
            .base => .hc_attn_base,
            .scale => .hc_attn_scale,
        };
    }
    if (std.mem.startsWith(u8, last, "hc_ffn_")) {
        const kind = mhcKind(last["hc_ffn_".len..]) orelse return null;
        return switch (kind) {
            .fn_ => .hc_ffn_fn,
            .base => .hc_ffn_base,
            .scale => .hc_ffn_scale,
        };
    }
    if (std.mem.startsWith(u8, last, "hc_mlp_")) {
        const kind = mhcKind(last["hc_mlp_".len..]) orelse return null;
        return switch (kind) {
            .fn_ => .hc_ffn_fn,
            .base => .hc_ffn_base,
            .scale => .hc_ffn_scale,
        };
    }
    if (std.mem.startsWith(u8, last, "hc_head_")) return .hc_head;

    var seam: ?enum { attn, ffn } = null;
    for (body) |seg| {
        if (eql(seg, "hc_attn_layer") or eql(seg, "hc_attn_pre") or eql(seg, "attn_hc") or eql(seg, "hc_attn")) {
            seam = .attn;
        } else if (eql(seg, "hc_mlp_layer") or eql(seg, "hc_ffn_layer") or eql(seg, "hc_ffn_pre") or eql(seg, "ffn_hc") or eql(seg, "hc_ffn")) {
            seam = .ffn;
        }
    }
    const s = seam orelse return null;
    const kind = mhcKind(raw_last) orelse mhcKind(last) orelse return null;
    return switch (s) {
        .attn => switch (kind) {
            .fn_ => .hc_attn_fn,
            .base => .hc_attn_base,
            .scale => .hc_attn_scale,
        },
        .ffn => switch (kind) {
            .fn_ => .hc_ffn_fn,
            .base => .hc_ffn_base,
            .scale => .hc_ffn_scale,
        },
    };
}

fn normRole(body: []const []const u8) ?Role {
    for (body) |seg| {
        if (eql(seg, "input_layernorm") or eql(seg, "attn_norm")) return .input_norm;
        if (eql(seg, "post_attention_layernorm") or
            eql(seg, "post_attention_norm") or
            eql(seg, "ffn_norm")) return .post_attention_norm;
        if (eql(seg, "q_a_layernorm") or eql(seg, "q_a_norm") or eql(seg, "q_norm")) return .q_a_norm;
        if (eql(seg, "kv_a_layernorm") or eql(seg, "kv_a_norm") or eql(seg, "kv_norm")) return .kv_a_norm;
    }
    return null;
}

const ExpertProj = enum { gate, up, down, gate_up };

fn expertProj(seg: []const u8) ?ExpertProj {
    if (eql(seg, "w1") or eql(seg, "gate_proj") or eql(seg, "gate")) return .gate;
    if (eql(seg, "w3") or eql(seg, "up_proj") or eql(seg, "up")) return .up;
    if (eql(seg, "w2") or eql(seg, "down_proj") or eql(seg, "down")) return .down;
    if (eql(seg, "w13") or eql(seg, "gate_up_proj") or eql(seg, "gate_up")) return .gate_up;
    return null;
}

fn sharedRole(proj: ExpertProj) Role {
    return switch (proj) {
        .gate => .shared_expert_gate,
        .up => .shared_expert_up,
        .down => .shared_expert_down,
        .gate_up => .shared_expert_gate_up,
    };
}

fn routedRole(proj: ExpertProj) Role {
    return switch (proj) {
        .gate => .routed_expert_gate,
        .up => .routed_expert_up,
        .down => .routed_expert_down,
        .gate_up => .routed_expert_gate_up,
    };
}

fn classifyShared(body: []const []const u8, idx: usize, layer: ?usize) TensorInfo {
    var j = idx + 1;
    if (j >= body.len) return .{ .layer = layer };
    var expert: ?usize = null;
    if (isDecimal(body[j])) {
        expert = parseDecimal(body[j]) orelse return .{ .layer = layer };
        j += 1;
    }
    if (j >= body.len) return .{ .layer = layer };
    const proj = expertProj(body[j]) orelse return .{ .layer = layer };
    return .{
        .layer = layer,
        .role = sharedRole(proj),
        .expert = expert,
        .fused_experts = false,
    };
}

fn classifyRouted(body: []const []const u8, idx: usize, layer: ?usize) TensorInfo {
    var j = idx + 1;
    if (j >= body.len) return .{ .layer = layer };
    var expert: ?usize = null;
    var fused = false;
    if (isDecimal(body[j])) {
        expert = parseDecimal(body[j]) orelse return .{ .layer = layer };
        j += 1;
    } else if (expertProj(body[j]) != null) {
        fused = true;
    } else {
        return .{ .layer = layer };
    }
    if (j >= body.len) return .{ .layer = layer };
    const proj = expertProj(body[j]) orelse return .{ .layer = layer };
    return .{
        .layer = layer,
        .role = routedRole(proj),
        .expert = expert,
        .fused_experts = fused,
    };
}

// Actual DeepSeek-V4.1 checkpoint/PTQ keys keep `attn.wq_a`, `attn.wkv`,
// `compressor.wkv`, and `compressor.wgate` separate. `fused_wqa_wkv` and
// `fused_wkv_wgate` are vLLM runtime module names, not wire keys.
fn attentionRole(seg: []const u8) ?Role {
    if (eql(seg, "q_a_proj") or eql(seg, "q_a") or eql(seg, "wq_a")) return .q_a;
    if (eql(seg, "q_b_proj") or eql(seg, "q_b") or eql(seg, "wq_b")) return .q_b;
    if (eql(seg, "kv_a_proj_with_mqa") or
        eql(seg, "kv_a_proj") or
        eql(seg, "kv_a") or
        eql(seg, "wkv") or
        eql(seg, "wkv_a")) return .kv_a;
    if (eql(seg, "kv_b_proj") or eql(seg, "kv_b") or eql(seg, "wkv_b")) return .kv_b;
    if (eql(seg, "o_a_proj") or eql(seg, "o_a") or eql(seg, "wo_a")) return .o_a;
    if (eql(seg, "o_b_proj") or eql(seg, "o_b") or eql(seg, "wo_b")) return .o_b;
    if (eql(seg, "o_proj")) return .o_proj;
    return null;
}

fn topLevelRole(segs: []const []const u8) ?Role {
    const n = moduleLen(segs);
    if (n == 0) return null;
    const last = segs[n - 1];
    if (eql(last, "lm_head") or eql(last, "head")) return .lm_head;
    if (eql(last, "embed_tokens") or
        eql(last, "embed") or
        eql(last, "embedding") or
        eql(last, "word_embeddings")) return .embedding;
    if (eql(last, "norm") or eql(last, "final_norm")) return .final_norm;
    return null;
}

pub fn classify(name: []const u8) TensorInfo {
    var seg_buf: [MAX_SEGMENTS][]const u8 = undefined;
    const n = splitSegments(name, &seg_buf) orelse return .{};
    if (n == 0) return .{};
    const segs = seg_buf[0..n];

    var layer: ?usize = null;
    var body: []const []const u8 = segs;
    var i: usize = 0;
    while (i < segs.len) : (i += 1) {
        if (eql(segs[i], "layers")) {
            if (i + 1 >= segs.len) return .{};
            const idx = parseDecimal(segs[i + 1]) orelse return .{};
            layer = idx;
            body = if (i + 2 <= segs.len) segs[i + 2 ..] else segs[segs.len..];
            break;
        }
    }

    if (containsVision(segs)) return .{ .layer = layer, .role = .vision };
    if (containsEngram(segs)) return .{ .layer = layer, .role = .engram };
    if (containsSegment(segs, "e_score_correction_bias")) {
        return .{ .layer = layer, .role = .router_bias };
    }

    if (layer == null) {
        if (topLevelRole(segs)) |role| return .{ .role = role };
        return .{};
    }

    if (body.len == 0) return .{ .layer = layer };
    if (mhcRole(body)) |role| return .{ .layer = layer, .role = role };
    if (isAttnSink(body)) return .{ .layer = layer, .role = .attn_sink };
    if (attentionSubrole(body)) |role| {
        return .{ .layer = layer, .role = role, .sparse = sparseKind(body) };
    }
    if (normRole(body)) |role| return .{ .layer = layer, .role = role };

    if (findSegmentIndex(body, "shared_experts")) |idx| {
        return classifyShared(body, idx, layer);
    }
    if (findSegmentIndex(body, "shared_expert")) |idx| {
        return classifyShared(body, idx, layer);
    }
    if (findSegmentIndex(body, "experts")) |idx| {
        return classifyRouted(body, idx, layer);
    }

    const mlen = moduleLen(body);
    if (mlen == 0) return .{ .layer = layer };
    const last = body[mlen - 1];
    const raw_last = body[body.len - 1];

    if (eql(last, "gate") or eql(last, "router")) {
        if (eql(raw_last, "bias")) return .{ .layer = layer, .role = .router_bias };
        return .{ .layer = layer, .role = .router_gate };
    }

    if (attentionRole(last)) |role| return .{ .layer = layer, .role = role };
    return .{ .layer = layer };
}

fn expectMap(name: []const u8, role: Role, layer: ?usize, expert: ?usize, fused: bool) !void {
    const info = classify(name);
    try std.testing.expectEqual(role, info.role);
    try std.testing.expectEqual(layer, info.layer);
    try std.testing.expectEqual(expert, info.expert);
    try std.testing.expectEqual(fused, info.fused_experts);
}

test "dsv41 tensor map: layers 0, 3, 39 and MLA projections" {
    try expectMap("model.layers.0.self_attn.q_a_proj.weight", .q_a, 0, null, false);
    try expectMap("model.layers.3.self_attn.q_b_proj.weight", .q_b, 3, null, false);
    try expectMap("model.layers.39.self_attn.kv_a_proj_with_mqa.weight", .kv_a, 39, null, false);
    try expectMap("model.layers.39.self_attn.kv_b_proj.weight", .kv_b, 39, null, false);
    try expectMap("model.layers.3.self_attn.q_a_proj", .q_a, 3, null, false);
    try expectMap("model.layers.3.self_attn.q_a_proj.scale", .q_a, 3, null, false);
    try expectMap("model.layers.3.self_attn.q_a_proj.weight_scale_inv", .q_a, 3, null, false);
}

test "dsv41 tensor map: q_a/kv_a and input/post-attention norms" {
    try expectMap("model.layers.0.input_layernorm.weight", .input_norm, 0, null, false);
    try expectMap("model.layers.3.post_attention_layernorm.weight", .post_attention_norm, 3, null, false);
    try expectMap("model.layers.39.self_attn.q_a_layernorm.weight", .q_a_norm, 39, null, false);
    try expectMap("model.layers.39.self_attn.kv_a_layernorm.weight", .kv_a_norm, 39, null, false);

    try expectMap("layers.3.attn_norm.weight", .input_norm, 3, null, false);
    try expectMap("layers.3.ffn_norm.weight", .post_attention_norm, 3, null, false);
    try expectMap("layers.3.attn.q_norm.weight", .q_a_norm, 3, null, false);
    try expectMap("layers.3.attn.kv_norm.weight", .kv_a_norm, 3, null, false);
}

test "dsv41 tensor map: grouped o_a/o_b and legacy o_proj" {
    try expectMap("model.layers.3.self_attn.o_a_proj.weight", .o_a, 3, null, false);
    try expectMap("model.layers.3.self_attn.o_b_proj.weight", .o_b, 3, null, false);
    try expectMap("model.layers.39.self_attn.o_proj.weight", .o_proj, 39, null, false);
    try expectMap("layers.3.attn.wo_a.weight", .o_a, 3, null, false);
    try expectMap("layers.3.attn.wo_b.weight", .o_b, 3, null, false);
    try expectMap("layers.3.attn.wq_a.weight", .q_a, 3, null, false);
    try expectMap("layers.3.attn.wkv.weight", .kv_a, 3, null, false);
    try expectMap("layers.3.attn.wq_b.weight", .q_b, 3, null, false);
    try expectMap("layers.3.attn.wkv_b.weight", .kv_b, 3, null, false);
}

test "dsv41 tensor map: shared and routed experts, fused blocks" {
    try expectMap("model.layers.3.mlp.shared_experts.gate_proj.weight", .shared_expert_gate, 3, null, false);
    try expectMap("model.layers.3.mlp.shared_experts.up_proj.weight", .shared_expert_up, 3, null, false);
    try expectMap("model.layers.3.mlp.shared_experts.down_proj.weight", .shared_expert_down, 3, null, false);
    try expectMap("model.layers.3.mlp.shared_experts.gate_up_proj.weight", .shared_expert_gate_up, 3, null, false);
    try expectMap("layers.3.ffn.shared_experts.w1.weight", .shared_expert_gate, 3, null, false);
    try expectMap("layers.3.ffn.shared_experts.w2.weight", .shared_expert_down, 3, null, false);
    try expectMap("layers.3.ffn.shared_experts.w3.weight", .shared_expert_up, 3, null, false);

    try expectMap("model.layers.3.mlp.experts.7.gate_proj.weight", .routed_expert_gate, 3, 7, false);
    try expectMap("model.layers.0.mlp.experts.0.up_proj.weight", .routed_expert_up, 0, 0, false);
    try expectMap("model.layers.39.mlp.experts.383.down_proj.weight", .routed_expert_down, 39, 383, false);
    try expectMap("model.layers.3.mlp.experts.7.gate_proj.scale", .routed_expert_gate, 3, 7, false);
    try expectMap("layers.3.ffn.experts.7.w1.weight", .routed_expert_gate, 3, 7, false);
    try expectMap("layers.3.ffn.experts.7.w2.weight", .routed_expert_down, 3, 7, false);
    try expectMap("layers.3.ffn.experts.7.w3.weight", .routed_expert_up, 3, 7, false);

    // Multi-expert fused blocks: no expert index, fused_experts=true.
    try expectMap("model.layers.3.mlp.experts.gate_up_proj.weight", .routed_expert_gate_up, 3, null, true);
    try expectMap("model.layers.3.mlp.experts.down_proj.weight", .routed_expert_down, 3, null, true);
    try expectMap("model.layers.3.mlp.experts.w13.weight", .routed_expert_gate_up, 3, null, true);

    // Per-expert fused gate+up is still fused inside the expert, not multi-expert.
    try expectMap("model.layers.3.mlp.experts.5.gate_up_proj.weight", .routed_expert_gate_up, 3, 5, false);
    try expectMap("model.layers.3.mlp.experts.5.w13.weight", .routed_expert_gate_up, 3, 5, false);
}

test "dsv41 tensor map: router gate and correction bias" {
    try expectMap("model.layers.3.mlp.gate.weight", .router_gate, 3, null, false);
    try expectMap("model.layers.3.mlp.gate.e_score_correction_bias", .router_bias, 3, null, false);
    try expectMap("layers.3.ffn.gate.weight", .router_gate, 3, null, false);
    try expectMap("layers.3.ffn.gate.bias", .router_bias, 3, null, false);
}

test "dsv41 tensor map: embedding and lm_head" {
    try expectMap("model.embed_tokens.weight", .embedding, null, null, false);
    try expectMap("lm_head.weight", .lm_head, null, null, false);
    try expectMap("model.lm_head.weight", .lm_head, null, null, false);
    try expectMap("embed.weight", .embedding, null, null, false);
    try expectMap("head.weight", .lm_head, null, null, false);
}

test "dsv41 tensor map: final norm and mHC seam weights" {
    try expectMap("model.norm.weight", .final_norm, null, null, false);
    try expectMap("norm.weight", .final_norm, null, null, false);
    try expectMap("model.layers.3.hc_attn_fn", .hc_attn_fn, 3, null, false);
    try expectMap("model.layers.3.hc_attn_base", .hc_attn_base, 3, null, false);
    try expectMap("model.layers.3.hc_attn_scale", .hc_attn_scale, 3, null, false);
    try expectMap("layers.3.hc_ffn_fn", .hc_ffn_fn, 3, null, false);
    try expectMap("layers.3.hc_ffn_base", .hc_ffn_base, 3, null, false);
    try expectMap("layers.3.hc_ffn_scale", .hc_ffn_scale, 3, null, false);
    try expectMap("layers.3.hc_attn_layer.hc_pre.hc_fn", .hc_attn_fn, 3, null, false);
    try expectMap("layers.3.hc_attn_layer.hc_pre.hc_base", .hc_attn_base, 3, null, false);
    try expectMap("layers.3.hc_attn_layer.hc_pre.hc_scale", .hc_attn_scale, 3, null, false);
    try expectMap("layers.3.hc_mlp_layer.hc_pre.hc_fn", .hc_ffn_fn, 3, null, false);
    try expectMap("layers.3.attn_hc.fn", .hc_attn_fn, 3, null, false);
    try expectMap("layers.3.ffn_hc.scale", .hc_ffn_scale, 3, null, false);
    try expectMap("layers.3.hc_head.hc_head_fn", .hc_head, 3, null, false);
    try expectMap("model.layers.3.hc_head_base", .hc_head, 3, null, false);

    try std.testing.expect(!isQadRole(.final_norm));
    try std.testing.expect(!isQadRole(.hc_attn_fn));
    try std.testing.expect(!isQadRole(.hc_ffn_scale));
    try std.testing.expect(!isQadRole(.hc_head));
}

test "dsv41 tensor map: engram/PLE and vision are non-QAD" {
    try expectMap("model.layers.3.engram.embed.weight", .engram, 3, null, false);
    try expectMap("layers.3.engram.embed.weight", .engram, 3, null, false);
    try expectMap("engram.embed.weight", .engram, null, null, false);
    try expectMap("model.layers.3.enorm.weight", .engram, 3, null, false);
    try expectMap("model.layers.3.hnorm.weight", .engram, 3, null, false);
    try expectMap("ple.ple_embedding.ngram_embedding.weight", .engram, null, null, false);

    try expectMap("visual.blocks.0.attn.qkv.weight", .vision, null, null, false);
    try expectMap("model.visual.merger.mlp.weight", .vision, null, null, false);
    try expectMap("vision.patch_embed.proj.weight", .vision, null, null, false);
    try expectMap("aligner.w1.weight", .vision, null, null, false);

    const engram = classify("model.layers.3.engram.embed.weight");
    const vision = classify("visual.blocks.0.attn.qkv.weight");
    try std.testing.expect(!engram.isQad());
    try std.testing.expect(!vision.isQad());
    try std.testing.expect(!isQadRole(.engram));
    try std.testing.expect(!isQadRole(.vision));
    try std.testing.expect(!isQadRole(.unknown));
    try std.testing.expect(isQadRole(.q_a));
    try std.testing.expect(isQadRole(.routed_expert_gate));
    try std.testing.expect(classify("model.layers.3.self_attn.q_a_proj.weight").isQad());
}

test "dsv41 tensor map: malformed layer/expert index and unknown names" {
    try expectMap("model.layers.x.self_attn.q_a_proj.weight", .unknown, null, null, false);
    try expectMap("model.layers..self_attn.q_a_proj.weight", .unknown, null, null, false);
    try expectMap("model.layers.3abc.self_attn.q_a_proj.weight", .unknown, null, null, false);
    try expectMap("model.layers.-1.self_attn.q_a_proj.weight", .unknown, null, null, false);
    try expectMap("model.layers.999999999999999999999999999999999999.self_attn.q_a_proj.weight", .unknown, null, null, false);
    try expectMap("model.layers", .unknown, null, null, false);
    try expectMap("model.layers.3", .unknown, 3, null, false);

    try expectMap("model.layers.3.mlp.experts.foo.gate_proj.weight", .unknown, 3, null, false);
    try expectMap("model.layers.3.mlp.experts.999999999999999999999999999999.gate_proj.weight", .unknown, 3, null, false);

    try expectMap("model.layers.3.self_attn.q_proj.weight", .unknown, 3, null, false);
    try expectMap("model.layers.3.self_attn.indexer.wq_b.weight", .indexer, 3, null, false);
    try expectMap("model.layers.3.self_attn.compressor.wkv.weight", .compressor, 3, null, false);
    try expectMap("model.layers.3.attn.attn_sink", .attn_sink, 3, null, false);
    try expectMap("model.layers.3.self_attn.attn_sink", .attn_sink, 3, null, false);
    try expectMap("layers.3.attn.compressor.wgate.weight", .compressor, 3, null, false);
    try expectMap("layers.3.attn.compressor.norm.weight", .compressor, 3, null, false);
    try expectMap("layers.3.attn.indexer.weights_proj.weight", .indexer, 3, null, false);
    try expectMap("layers.3.attn.indexer.wk.weight", .indexer, 3, null, false);
    try expectMap("layers.3.attn.indexer.k_norm.weight", .indexer, 3, null, false);
    try expectMap("model.layers.3.mlp.dense_proj.weight", .unknown, 3, null, false);
    try expectMap("totally.unknown.tensor", .unknown, null, null, false);
    try expectMap("", .unknown, null, null, false);
}

test "dsv41 tensor map: sparse subroles" {
    try std.testing.expectEqual(SparseKind.compressor_wkv, classify("layers.1.attn.compressor.wkv").sparse);
    try std.testing.expectEqual(SparseKind.compressor_wgate, classify("layers.1.attn.compressor.wgate").sparse);
    try std.testing.expectEqual(SparseKind.compressor_norm, classify("layers.1.attn.compressor.norm.weight").sparse);
    try std.testing.expectEqual(SparseKind.indexer_wq_b, classify("layers.1.attn.indexer.wq_b").sparse);
    try std.testing.expectEqual(SparseKind.indexer_wk, classify("layers.1.attn.indexer.wk").sparse);
    try std.testing.expectEqual(SparseKind.indexer_weights_proj, classify("layers.1.attn.indexer.weights_proj").sparse);
    try std.testing.expectEqual(SparseKind.indexer_k_norm, classify("layers.1.attn.indexer.k_norm.weight").sparse);
    try std.testing.expectEqual(SparseKind.compressor_unknown, classify("layers.1.attn.compressor.fused_wkv_wgate").sparse);
    const sink = classify("layers.1.attn.attn_sink");
    try std.testing.expectEqual(Role.attn_sink, sink.role);
    try std.testing.expect(!sink.isQad());
}
