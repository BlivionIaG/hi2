// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Architecture constants, HuggingFace `config.json` parser, built-in
//! `6700xt-200k` HI2 v7 recipe (and `3.5`/`4.0` presets), and exact byte/bpw
//! VRAM footprint estimator for `meta-models/Muse-Glimmer-1.5-30B`.
//!
//! Geometry verified against `Muse-Glimmer-1.5-30B/config.json`,
//! `zig/tools/quantizer/glimmer_eval.zig`, and `hix2/src/model/glimmer/{config,weights}.zig`:
//!   - 52 layers, hidden=6656, inter=19968, n_q=32, n_kv=2, head_dim=128
//!   - vocab=202048 (untied lm_head, BF16 embed_tokens auto-placed in host RAM by hix2)
//!   - 3:1 sliding (window=2048, NeoX RoPE theta=500000) / global-NoPE (L3,L7,...,L51)
//!   - Weightless post-embed RMSNorm (1e-5), 4 centered (w-1 -> 1+w) RMSNorms/layer
//!     (pre: 1e-5, post: 1e-8), weightless Q/K RMSNorm + qk_scale=3.87,
//!     sigmoid(self_attn.gate_proj) gating, SwiGLU MLP, uncentered final RMSNorm,
//!     output_multiplier=0.19611613513818404, final_logit_softcapping=20.0.

const std = @import("std");
const Allocator = std.mem.Allocator;
const hi2_v7 = @import("hi2_v7");

pub const NUM_LAYERS: usize = 52;
pub const HIDDEN: usize = 6656;
pub const INTER: usize = 19968;
pub const N_Q: usize = 32;
pub const N_KV: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = N_Q * HEAD_DIM; // 4096
pub const KV_DIM: usize = N_KV * HEAD_DIM; // 256
pub const VOCAB: usize = 202048;
pub const SLIDING_WINDOW: usize = 2048;
pub const FULL_INTERVAL: usize = 4;
pub const ROPE_THETA: f32 = 500_000.0;
pub const RMS_EPS: f32 = 1.0e-5;
pub const POST_EPS: f32 = 1.0e-8;
pub const QK_SCALE: f32 = 3.87;
pub const OUTPUT_MULT: f32 = 0.19611613513818404;
pub const SOFTCAP: f32 = 20.0;
pub const EOS_TOKEN_ID: u32 = 200_001;

// Verified HI2 v7 codec IDs (`hix2/src/quant/hi2_v7_loader.zig` `isGpuDirectCodec`).
pub const CID_U24_TRI_K2P5: u8 = 2; // 2.50 bpw (requires companion hix2 cid=2 kernel support)
pub const CID_U24_TRI_F1_K2P75_D4: u8 = 5; // 2.75 bpw (native on hix2 main)
pub const CID_U24_TRI_F1_K3_D3: u8 = 6; // 3.00 bpw (native on hix2 main)
pub const CID_U24_TRI_F2_K4_D2: u8 = 9; // 4.00 bpw (native on hix2 main)
pub const CID_U24_P3SUM_K3P25: u8 = 17; // 3.25 bpw (native on hix2 main)
pub const CID_U24_P3SUM_K3P75: u8 = 18; // 3.75 bpw (native on hix2 main)
pub const CID_PLAIN8: u8 = 23; // 8.00 bpw (native on hix2 main)
pub const CID_U24_P3SUM_K3P5: u8 = 38; // 3.50 bpw (native on hix2 main)
pub const CID_V7_W4NL_PERM: u8 = 40; // 4.00 bpw (native on hix2 main)
pub const CID_V7_MXFP_E2M1_K2: u8 = 41; // 2.00 bpw (native on hix2 main)

pub const Config = struct {
    num_hidden_layers: usize = NUM_LAYERS,
    hidden_size: usize = HIDDEN,
    intermediate_size: usize = INTER,
    num_attention_heads: usize = N_Q,
    num_key_value_heads: usize = N_KV,
    head_dim: usize = HEAD_DIM,
    vocab_size: usize = VOCAB,
    sliding_window_size: usize = SLIDING_WINDOW,
    full_attention_interval: usize = FULL_INTERVAL,
    rope_theta: f32 = ROPE_THETA,
    rms_norm_eps: f32 = RMS_EPS,
    post_norm_eps: f32 = POST_EPS,
    qk_scale_factor: f32 = QK_SCALE,
    output_multiplier: f32 = OUTPUT_MULT,
    final_logit_softcapping: f32 = SOFTCAP,
    tie_word_embeddings: bool = false,

    pub inline fn qDim(self: Config) usize {
        return self.num_attention_heads * self.head_dim;
    }

    pub inline fn kvDim(self: Config) usize {
        return self.num_key_value_heads * self.head_dim;
    }

    pub inline fn isFullAttentionLayer(self: Config, li: usize) bool {
        return self.full_attention_interval > 0 and ((li % self.full_attention_interval) == self.full_attention_interval - 1);
    }

    pub inline fn layerRopeTheta(self: Config, li: usize) f32 {
        return if (self.isFullAttentionLayer(li)) 0.0 else self.rope_theta;
    }

    pub inline fn layerWindow(self: Config, li: usize) usize {
        return if (self.isFullAttentionLayer(li)) 0 else self.sliding_window_size;
    }

    pub fn layerRole(self: Config, li: usize) LayerRole {
        if (li < 2 or li + 2 >= self.num_hidden_layers) return .edge;
        return if (self.isFullAttentionLayer(li)) .interior_global else .interior_swa;
    }

    pub fn validate(self: Config) !void {
        if (self.num_hidden_layers == 0 or self.hidden_size == 0 or self.intermediate_size == 0) {
            return error.InvalidGlimmerConfig;
        }
        if (self.num_key_value_heads == 0 or self.num_attention_heads < self.num_key_value_heads or
            (self.num_attention_heads % self.num_key_value_heads) != 0)
        {
            return error.InvalidGlimmerConfig;
        }
        if (self.head_dim == 0 or self.vocab_size == 0) return error.InvalidGlimmerConfig;
        if ((self.hidden_size % 128) != 0 or (self.intermediate_size % 128) != 0 or
            (self.qDim() % 128) != 0 or (self.kvDim() % 128) != 0 or (self.vocab_size % 16) != 0)
        {
            return error.InvalidGlimmerShapeAlignment;
        }
    }
};

pub const LayerRole = enum {
    edge, // L0, L1, L50, L51 (4L on 52L)
    interior_global, // L3, L7, ..., L47 (12L on 52L; L51 is edge)
    interior_swa, // remaining 36L on 52L
};

pub const ProjRole = enum {
    q_proj,
    k_proj,
    v_proj,
    gate_proj, // self_attn.gate_proj
    o_proj,
    mlp_gate,
    mlp_up,
    mlp_down,
    lm_head,

    pub fn isAttnQgo(self: ProjRole) bool {
        return self == .q_proj or self == .gate_proj or self == .o_proj;
    }

    pub fn isKv(self: ProjRole) bool {
        return self == .k_proj or self == .v_proj;
    }

    pub fn isMlpGateUp(self: ProjRole) bool {
        return self == .mlp_gate or self == .mlp_up;
    }
};

pub const ProjSpec = struct {
    cid: u8,
    rot_in: u16 = 128,
    rot_out: u16 = 1,
    k_out: u16 = 0,
    blk_k: u32 = 0,

    pub fn validate(self: ProjSpec, rows: u32, cols: u32) !void {
        _ = try hi2_v7.codeSpecV7(self.cid);
        if ((rows % hi2_v7.TILE_H_V7) != 0 or (cols % hi2_v7.TILE_W_V7) != 0) {
            return error.InvalidHi2V7Shape;
        }
        try hi2_v7.validateRotIn(self.rot_in);
        if ((cols % self.rot_in) != 0) return error.InvalidHi2V7Shape;
        try hi2_v7.validateKOut(self.k_out, cols);
        try hi2_v7.validateBlkK(self.blk_k, cols, self.rot_in);
    }
};

/// Default `6700xt-200k` recipe fits `RX 6700 XT (12 GiB)` + `1x 200K` (`204,800` tok)
/// using unmodified `hix2` `main` (`cid=5` on 36L SWA `mlp.gate/up` instead of unsupported `cid=2`).
pub const Recipe = enum {
    r6700xt_200k,
    r6700xt_200k_int8,
    r6700xt_200k_fp16,
    r6700xt_200k_k2p5, // optional future alias using cid=2 (requires hix2 cid=2 kernel PR)
    bpw_35,
    bpw_375,
    bpw_40,

    pub fn parse(raw: []const u8) !Recipe {
        if (std.mem.eql(u8, raw, "6700xt-200k") or std.mem.eql(u8, raw, "6700xt_200k") or std.mem.eql(u8, raw, "default")) {
            return .r6700xt_200k;
        }
        if (std.mem.eql(u8, raw, "6700xt-200k-int8") or std.mem.eql(u8, raw, "6700xt_200k_int8") or std.mem.eql(u8, raw, "i8-4")) {
            return .r6700xt_200k_int8;
        }
        if (std.mem.eql(u8, raw, "6700xt-200k-fp16") or std.mem.eql(u8, raw, "6700xt_200k_fp16") or std.mem.eql(u8, raw, "f16-3")) {
            return .r6700xt_200k_fp16;
        }
        if (std.mem.eql(u8, raw, "6700xt-200k-k2p5") or std.mem.eql(u8, raw, "6700xt_200k_k2p5")) {
            return .r6700xt_200k_k2p5;
        }
        if (std.mem.eql(u8, raw, "3.5") or std.mem.eql(u8, raw, "3.5bpw")) return .bpw_35;
        if (std.mem.eql(u8, raw, "3.75") or std.mem.eql(u8, raw, "3.75bpw")) return .bpw_375;
        if (std.mem.eql(u8, raw, "4.0") or std.mem.eql(u8, raw, "4.0bpw")) return .bpw_40;
        return error.UnknownGlimmerRecipe;
    }

    pub fn name(self: Recipe) []const u8 {
        return switch (self) {
            .r6700xt_200k => "6700xt-200k",
            .r6700xt_200k_int8 => "6700xt-200k-int8",
            .r6700xt_200k_fp16 => "6700xt-200k-fp16",
            .r6700xt_200k_k2p5 => "6700xt-200k-k2p5",
            .bpw_35 => "3.5",
            .bpw_375 => "3.75",
            .bpw_40 => "4.0",
        };
    }

    pub fn isHix2MainSafe(self: Recipe) bool {
        _ = self;
        return true;
    }
};

/// Optional per-role codec/outlier/micro-exp overrides on top of a `Recipe`.
pub const RecipeOverrides = struct {
    lm_head_cid: ?u8 = null,
    kv_cid: ?u8 = null,
    edge_qgo_cid: ?u8 = null,
    edge_down_cid: ?u8 = null,
    edge_gu_cid: ?u8 = null,
    global_qgo_cid: ?u8 = null,
    global_down_cid: ?u8 = null,
    global_gu_cid: ?u8 = null,
    swa_qgo_cid: ?u8 = null,
    swa_down_cid: ?u8 = null,
    swa_gu_cid: ?u8 = null,
    down_k_out: ?u16 = null,
    down_blk_k: ?u32 = null,
};

pub fn resolveProjSpec(recipe: Recipe, ov: RecipeOverrides, layer_role: LayerRole, proj: ProjRole) ProjSpec {
    if (proj == .lm_head) {
        const default_head: u8 = switch (recipe) {
            .r6700xt_200k_fp16 => CID_V7_W4NL_PERM,
            else => CID_PLAIN8,
        };
        return .{ .cid = ov.lm_head_cid orelse default_head };
    }
    if (proj.isKv()) return .{ .cid = ov.kv_cid orelse CID_PLAIN8 };

    const down_k_out: u16 = ov.down_k_out orelse 8;
    const down_blk_k: u32 = ov.down_blk_k orelse 64;

    return switch (recipe) {
        // Upgraded I8-4: ~9.88 GiB GPU weights (3.202 bpw GPU avg), plain8 lm_head + k/v,
        // cid=5 on 36L SWA mlp.gate/up and cid=6 on 36L SWA mlp.down (no cid=2).
        .r6700xt_200k_int8 => switch (layer_role) {
            .edge => if (proj.isAttnQgo())
                .{ .cid = ov.edge_qgo_cid orelse CID_U24_P3SUM_K3P75 }
            else if (proj == .mlp_down)
                .{ .cid = ov.edge_down_cid orelse CID_U24_P3SUM_K3P25, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.edge_gu_cid orelse CID_U24_TRI_F1_K2P75_D4 },
            .interior_global => if (proj.isAttnQgo())
                .{ .cid = ov.global_qgo_cid orelse CID_U24_P3SUM_K3P25 }
            else if (proj == .mlp_down)
                .{ .cid = ov.global_down_cid orelse CID_U24_TRI_F1_K3_D3, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.global_gu_cid orelse CID_U24_TRI_F1_K2P75_D4 },
            .interior_swa => if (proj.isAttnQgo())
                .{ .cid = ov.swa_qgo_cid orelse CID_U24_TRI_F1_K3_D3 }
            else if (proj == .mlp_down)
                .{ .cid = ov.swa_down_cid orelse CID_U24_TRI_F1_K3_D3, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.swa_gu_cid orelse CID_U24_TRI_F1_K2P75_D4 },
        },
        .r6700xt_200k, .r6700xt_200k_k2p5 => switch (layer_role) {
            .edge => if (proj.isAttnQgo())
                .{ .cid = ov.edge_qgo_cid orelse CID_U24_TRI_F2_K4_D2 }
            else if (proj == .mlp_down)
                .{ .cid = ov.edge_down_cid orelse CID_U24_P3SUM_K3P5, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.edge_gu_cid orelse CID_U24_TRI_F1_K3_D3 },
            .interior_global => if (proj.isAttnQgo())
                .{ .cid = ov.global_qgo_cid orelse CID_U24_P3SUM_K3P5 }
            else if (proj == .mlp_down)
                .{ .cid = ov.global_down_cid orelse CID_U24_P3SUM_K3P25, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.global_gu_cid orelse CID_U24_TRI_F1_K2P75_D4 },
            .interior_swa => if (proj.isAttnQgo())
                .{ .cid = ov.swa_qgo_cid orelse CID_U24_P3SUM_K3P25 }
            else if (proj == .mlp_down)
                .{ .cid = ov.swa_down_cid orelse CID_U24_TRI_F1_K3_D3, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.swa_gu_cid orelse if (recipe == .r6700xt_200k_k2p5) CID_U24_TRI_K2P5 else CID_U24_TRI_F1_K2P75_D4 },
        },
        .r6700xt_200k_fp16 => switch (layer_role) {
            .edge => if (proj.isAttnQgo())
                .{ .cid = ov.edge_qgo_cid orelse CID_U24_P3SUM_K3P5 }
            else if (proj == .mlp_down)
                .{ .cid = ov.edge_down_cid orelse CID_U24_P3SUM_K3P25, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.edge_gu_cid orelse CID_U24_TRI_F1_K2P75_D4 },
            .interior_global => if (proj.isAttnQgo())
                .{ .cid = ov.global_qgo_cid orelse CID_U24_P3SUM_K3P25 }
            else if (proj == .mlp_down)
                .{ .cid = ov.global_down_cid orelse CID_U24_TRI_F1_K3_D3, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.global_gu_cid orelse CID_U24_TRI_F1_K2P75_D4 },
            .interior_swa => if (proj.isAttnQgo())
                .{ .cid = ov.swa_qgo_cid orelse CID_U24_TRI_F1_K3_D3 }
            else if (proj == .mlp_down)
                .{ .cid = ov.swa_down_cid orelse CID_U24_TRI_F1_K2P75_D4, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.swa_gu_cid orelse CID_V7_MXFP_E2M1_K2 },
        },
        .bpw_35 => switch (layer_role) {
            .edge => if (proj.isAttnQgo())
                .{ .cid = ov.edge_qgo_cid orelse CID_U24_TRI_F2_K4_D2 }
            else if (proj == .mlp_down)
                .{ .cid = ov.edge_down_cid orelse CID_U24_P3SUM_K3P75, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.edge_gu_cid orelse CID_U24_P3SUM_K3P25 },
            .interior_global => if (proj.isAttnQgo())
                .{ .cid = ov.global_qgo_cid orelse CID_U24_P3SUM_K3P75 }
            else if (proj == .mlp_down)
                .{ .cid = ov.global_down_cid orelse CID_U24_P3SUM_K3P5, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.global_gu_cid orelse CID_U24_TRI_F1_K3_D3 },
            .interior_swa => if (proj.isAttnQgo())
                .{ .cid = ov.swa_qgo_cid orelse CID_U24_P3SUM_K3P5 }
            else if (proj == .mlp_down)
                .{ .cid = ov.swa_down_cid orelse CID_U24_P3SUM_K3P25, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.swa_gu_cid orelse CID_U24_TRI_F1_K3_D3 },
        },
        // 3.75 bpw preset: ~11.58 GiB GPU weights (3.752 bpw GPU avg), plain8 lm_head + k/v,
        // no cid=2 (100% hix2-main-native codecs).
        .bpw_375 => switch (layer_role) {
            .edge => if (proj.isAttnQgo())
                .{ .cid = ov.edge_qgo_cid orelse CID_U24_TRI_F2_K4_D2 }
            else if (proj == .mlp_down)
                .{ .cid = ov.edge_down_cid orelse CID_U24_TRI_F2_K4_D2, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.edge_gu_cid orelse CID_U24_P3SUM_K3P5 },
            .interior_global => if (proj.isAttnQgo())
                .{ .cid = ov.global_qgo_cid orelse CID_U24_TRI_F2_K4_D2 }
            else if (proj == .mlp_down)
                .{ .cid = ov.global_down_cid orelse CID_U24_TRI_F2_K4_D2, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.global_gu_cid orelse CID_U24_P3SUM_K3P25 },
            .interior_swa => if (proj.isAttnQgo())
                .{ .cid = ov.swa_qgo_cid orelse CID_U24_P3SUM_K3P75 }
            else if (proj == .mlp_down)
                .{ .cid = ov.swa_down_cid orelse CID_U24_P3SUM_K3P5, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.swa_gu_cid orelse CID_U24_P3SUM_K3P25 },
        },
        .bpw_40 => switch (layer_role) {
            .edge => if (proj.isAttnQgo())
                .{ .cid = ov.edge_qgo_cid orelse CID_U24_TRI_F2_K4_D2 }
            else if (proj == .mlp_down)
                .{ .cid = ov.edge_down_cid orelse CID_U24_TRI_F2_K4_D2, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.edge_gu_cid orelse CID_U24_P3SUM_K3P75 },
            else => if (proj.isAttnQgo())
                .{ .cid = ov.global_qgo_cid orelse CID_U24_TRI_F2_K4_D2 }
            else if (proj == .mlp_down)
                .{ .cid = ov.global_down_cid orelse CID_U24_P3SUM_K3P75, .k_out = down_k_out, .blk_k = down_blk_k }
            else
                .{ .cid = ov.global_gu_cid orelse CID_U24_P3SUM_K3P5 },
        },
    };
}

/// Exact serialized `HI2BLOB7` byte size for one matrix (matching `buildBlobBytes`).
pub fn estimateBlobBytes(rows: usize, cols: usize, spec: ProjSpec) !u64 {
    const cs = try hi2_v7.codeSpecV7(spec.cid);
    const n_rt = rows / hi2_v7.TILE_H_V7;
    const n_kt = cols / hi2_v7.TILE_W_V7;
    const total_words = n_rt * n_kt * @as(usize, cs.n_words);
    var cursor: u64 = @sizeOf(hi2_v7.Hi2V7BlobHeader);
    cursor = std.mem.alignForward(u64, cursor + total_words * 4, 64);
    cursor = std.mem.alignForward(u64, cursor + rows * 4, 64);
    if (spec.blk_k > 0) {
        const exp_len = rows * (cols / spec.blk_k) / 2;
        cursor = std.mem.alignForward(u64, cursor + exp_len, 64);
    }
    if (spec.k_out > 0) {
        cursor = std.mem.alignForward(u64, cursor + @as(u64, spec.k_out) * 2, 64);
        cursor = std.mem.alignForward(u64, cursor + @as(u64, rows) * spec.k_out, 64);
        cursor = std.mem.alignForward(u64, cursor + @as(u64, rows) * 2, 64);
    }
    return cursor;
}

pub const FootprintSummary = struct {
    gpu_bytes: u64,
    host_embed_bytes: u64,
    gpu_params: u64,
    avg_gpu_bpw: f64,
    edge_layers: usize,
    global_layers: usize,
    swa_layers: usize,
};

pub fn estimateFootprint(cfg: Config, recipe: Recipe, ov: RecipeOverrides) !FootprintSummary {
    const H = cfg.hidden_size;
    const I = cfg.intermediate_size;
    const Q = cfg.qDim();
    const KV = cfg.kvDim();
    const V = cfg.vocab_size;

    const head_spec = resolveProjSpec(recipe, ov, .edge, .lm_head);
    var gpu_bytes: u64 = try estimateBlobBytes(V, H, head_spec);
    var gpu_params: u64 = @as(u64, V) * H;
    // Uncentered final RMSNorm (f32 in VRAM).
    gpu_bytes += @as(u64, H) * 4;

    var edge_layers: usize = 0;
    var global_layers: usize = 0;
    var swa_layers: usize = 0;

    for (0..cfg.num_hidden_layers) |li| {
        const role = cfg.layerRole(li);
        switch (role) {
            .edge => edge_layers += 1,
            .interior_global => global_layers += 1,
            .interior_swa => swa_layers += 1,
        }
        const projs = [_]struct { role: ProjRole, r: usize, c: usize }{
            .{ .role = .q_proj, .r = Q, .c = H },
            .{ .role = .k_proj, .r = KV, .c = H },
            .{ .role = .v_proj, .r = KV, .c = H },
            .{ .role = .gate_proj, .r = Q, .c = H },
            .{ .role = .o_proj, .r = H, .c = Q },
            .{ .role = .mlp_gate, .r = I, .c = H },
            .{ .role = .mlp_up, .r = I, .c = H },
            .{ .role = .mlp_down, .r = H, .c = I },
        };
        for (projs) |p| {
            const sp = resolveProjSpec(recipe, ov, role, p.role);
            gpu_bytes += try estimateBlobBytes(p.r, p.c, sp);
            gpu_params += @as(u64, p.r) * p.c;
        }
        // 4 centered RMSNorms uploaded as f32 in hix2.
        gpu_bytes += @as(u64, H) * 4 * 4;
    }

    const host_embed_bytes: u64 = @as(u64, V) * H * 2; // BF16
    const avg_gpu_bpw: f64 = @as(f64, @floatFromInt(gpu_bytes)) * 8.0 / @as(f64, @floatFromInt(gpu_params));
    return .{
        .gpu_bytes = gpu_bytes,
        .host_embed_bytes = host_embed_bytes,
        .gpu_params = gpu_params,
        .avg_gpu_bpw = avg_gpu_bpw,
        .edge_layers = edge_layers,
        .global_layers = global_layers,
        .swa_layers = swa_layers,
    };
}

/// Checks whether a codec ID is natively supported on unmodified `hix2` `main`
/// (`isGpuDirectCodec` in `hix2/src/quant/hi2_v7_loader.zig`).
pub fn isCodecSupportedOnHix2Main(cid: u8) bool {
    return switch (cid) {
        2, 5, 6, 9, 10, 17, 18, 23, 38, 40, 41, 42, 43 => true,
        else => false,
    };
}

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
        .integer => |i| @floatFromInt(i),
        .float => |f| @floatCast(f),
        else => null,
    };
}

/// Parses Muse-Glimmer-1.5 HuggingFace `config.json` (supporting either flat root
/// fields or nested `text_config`).
pub fn parseConfigJson(allocator: Allocator, bytes: []const u8) !Config {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const parsed = try std.json.parseFromSlice(std.json.Value, arena_state.allocator(), bytes, .{});
    if (parsed.value != .object) return error.InvalidGlimmerConfig;
    const root = parsed.value.object;
    const tc: std.json.ObjectMap = if (root.get("text_config")) |tcv|
        if (tcv == .object) tcv.object else root
    else
        root;

    var cfg = Config{};
    if (jsonUsize(tc, "num_hidden_layers")) |v| cfg.num_hidden_layers = v;
    if (jsonUsize(tc, "hidden_size")) |v| cfg.hidden_size = v;
    if (jsonUsize(tc, "intermediate_size")) |v| cfg.intermediate_size = v;
    if (jsonUsize(tc, "num_attention_heads")) |v| cfg.num_attention_heads = v;
    if (jsonUsize(tc, "num_key_value_heads")) |v| cfg.num_key_value_heads = v;
    if (jsonUsize(tc, "head_dim")) |v| cfg.head_dim = v;
    if (jsonUsize(tc, "vocab_size")) |v| cfg.vocab_size = v;
    if (jsonUsize(tc, "sliding_window")) |v| cfg.sliding_window_size = v;
    if (jsonUsize(tc, "sliding_window_size")) |v| cfg.sliding_window_size = v;
    if (jsonUsize(tc, "full_attention_interval")) |v| cfg.full_attention_interval = v;
    if (jsonF32(tc, "rope_theta")) |v| cfg.rope_theta = v;
    if (jsonF32(tc, "rms_norm_eps")) |v| cfg.rms_norm_eps = v;
    if (jsonF32(tc, "post_norm_eps")) |v| cfg.post_norm_eps = v;
    if (jsonF32(tc, "qk_scale_factor")) |v| cfg.qk_scale_factor = v;
    if (jsonF32(tc, "output_multiplier")) |v| cfg.output_multiplier = v;
    if (jsonF32(tc, "final_logit_softcapping")) |v| cfg.final_logit_softcapping = v;
    if (tc.get("tie_word_embeddings")) |tv| {
        if (tv == .bool) cfg.tie_word_embeddings = tv.bool;
    } else if (root.get("tie_word_embeddings")) |tv| {
        if (tv == .bool) cfg.tie_word_embeddings = tv.bool;
    }

    try cfg.validate();
    return cfg;
}

test "glimmer_config default 6700xt-200k recipe uses hix2-main-safe codecs and fits 12 GiB RX 6700 XT" {
    const cfg = Config{};
    try cfg.validate();

    const fp_safe = try estimateFootprint(cfg, .r6700xt_200k, .{});
    try std.testing.expectEqual(@as(usize, 4), fp_safe.edge_layers);
    try std.testing.expectEqual(@as(usize, 12), fp_safe.global_layers);
    try std.testing.expectEqual(@as(usize, 36), fp_safe.swa_layers);
    // ~9.96 GiB GPU weights (3.23 bpw avg) with cid=5 on 36L SWA mlp.gate/up + 2.50 GiB BF16 host embed.
    const gib: f64 = 1024.0 * 1024.0 * 1024.0;
    const gpu_gib = @as(f64, @floatFromInt(fp_safe.gpu_bytes)) / gib;
    const emb_gib = @as(f64, @floatFromInt(fp_safe.host_embed_bytes)) / gib;
    try std.testing.expect(gpu_gib > 9.8 and gpu_gib < 10.3);
    try std.testing.expect(emb_gib > 2.45 and emb_gib < 2.55);
    try std.testing.expect(fp_safe.avg_gpu_bpw > 3.15 and fp_safe.avg_gpu_bpw < 3.35);

    // Every resolved codec in the default recipe must be supported on unmodified hix2 main.
    for (0..cfg.num_hidden_layers) |li| {
        const role = cfg.layerRole(li);
        inline for (.{ ProjRole.q_proj, ProjRole.k_proj, ProjRole.v_proj, ProjRole.gate_proj, ProjRole.o_proj, ProjRole.mlp_gate, ProjRole.mlp_up, ProjRole.mlp_down }) |pr| {
            const sp = resolveProjSpec(.r6700xt_200k, .{}, role, pr);
            try std.testing.expect(isCodecSupportedOnHix2Main(sp.cid));
        }
    }
    try std.testing.expectEqual(CID_PLAIN8, resolveProjSpec(.r6700xt_200k, .{}, .edge, .lm_head).cid);
    try std.testing.expectEqual(CID_PLAIN8, resolveProjSpec(.r6700xt_200k, .{}, .interior_swa, .k_proj).cid);
    try std.testing.expectEqual(CID_PLAIN8, resolveProjSpec(.r6700xt_200k, .{}, .interior_global, .v_proj).cid);
    try std.testing.expectEqual(@as(u16, 8), resolveProjSpec(.r6700xt_200k, .{}, .interior_swa, .mlp_down).k_out);
    try std.testing.expectEqual(@as(u32, 64), resolveProjSpec(.r6700xt_200k, .{}, .interior_swa, .mlp_down).blk_k);

    // Legacy cid=2 alias is ~9.68 GiB and now natively supported on hix2 main (#694).
    const fp_k25 = try estimateFootprint(cfg, .r6700xt_200k_k2p5, .{});
    const k25_gib = @as(f64, @floatFromInt(fp_k25.gpu_bytes)) / gib;
    try std.testing.expect(k25_gib > 9.5 and k25_gib < 9.9);
    try std.testing.expect(isCodecSupportedOnHix2Main(CID_U24_TRI_K2P5));
    try std.testing.expect(Recipe.r6700xt_200k_k2p5.isHix2MainSafe());
    try std.testing.expect(Recipe.r6700xt_200k.isHix2MainSafe());

    // Upgraded I8-4 (6700xt-200k-int8): ~9.88 GiB GPU weights (3.202 bpw avg), no cid=2 (SWA gate/up=5, down=6).
    const fp_i8 = try estimateFootprint(cfg, .r6700xt_200k_int8, .{});
    const i8_gib = @as(f64, @floatFromInt(fp_i8.gpu_bytes)) / gib;
    try std.testing.expect(i8_gib > 9.80 and i8_gib < 9.95);
    try std.testing.expect(fp_i8.avg_gpu_bpw > 3.16 and fp_i8.avg_gpu_bpw < 3.25);
    try std.testing.expectEqual(CID_PLAIN8, resolveProjSpec(.r6700xt_200k_int8, .{}, .edge, .lm_head).cid);
    try std.testing.expectEqual(CID_PLAIN8, resolveProjSpec(.r6700xt_200k_int8, .{}, .interior_swa, .k_proj).cid);
    try std.testing.expectEqual(CID_U24_P3SUM_K3P75, resolveProjSpec(.r6700xt_200k_int8, .{}, .edge, .q_proj).cid);
    try std.testing.expectEqual(CID_U24_P3SUM_K3P25, resolveProjSpec(.r6700xt_200k_int8, .{}, .edge, .mlp_down).cid);
    try std.testing.expectEqual(CID_U24_P3SUM_K3P25, resolveProjSpec(.r6700xt_200k_int8, .{}, .interior_global, .q_proj).cid);
    try std.testing.expectEqual(CID_U24_TRI_F1_K3_D3, resolveProjSpec(.r6700xt_200k_int8, .{}, .interior_global, .mlp_down).cid);
    try std.testing.expectEqual(CID_U24_TRI_F1_K3_D3, resolveProjSpec(.r6700xt_200k_int8, .{}, .interior_swa, .q_proj).cid);
    try std.testing.expectEqual(CID_U24_TRI_F1_K3_D3, resolveProjSpec(.r6700xt_200k_int8, .{}, .interior_swa, .mlp_down).cid);
    try std.testing.expectEqual(CID_U24_TRI_F1_K2P75_D4, resolveProjSpec(.r6700xt_200k_int8, .{}, .interior_swa, .mlp_gate).cid);
    try std.testing.expectEqual(CID_U24_TRI_F1_K2P75_D4, resolveProjSpec(.r6700xt_200k_int8, .{}, .interior_swa, .mlp_up).cid);
    try std.testing.expectEqual(Recipe.r6700xt_200k_int8, try Recipe.parse("i8-4"));
    try std.testing.expectEqual(Recipe.r6700xt_200k_int8, try Recipe.parse("6700xt-200k-int8"));
    try std.testing.expectEqual(Recipe.r6700xt_200k_k2p5, try Recipe.parse("6700xt-200k-k2p5"));
    try std.testing.expectError(error.UnknownGlimmerRecipe, Recipe.parse("i8-2"));
    try std.testing.expect(Recipe.r6700xt_200k_int8.isHix2MainSafe());
    for (0..cfg.num_hidden_layers) |li| {
        const role = cfg.layerRole(li);
        inline for (.{ ProjRole.q_proj, ProjRole.k_proj, ProjRole.v_proj, ProjRole.gate_proj, ProjRole.o_proj, ProjRole.mlp_gate, ProjRole.mlp_up, ProjRole.mlp_down }) |pr| {
            const sp = resolveProjSpec(.r6700xt_200k_int8, .{}, role, pr);
            try std.testing.expect(sp.cid != CID_U24_TRI_K2P5);
            try std.testing.expect(isCodecSupportedOnHix2Main(sp.cid));
        }
    }

    // fp16 200K KV preset fits 12 GiB RX 6700 XT (~8.2 GiB + 2.616 GiB fp16 KV = 10.8 GiB).
    const fp_f16 = try estimateFootprint(cfg, .r6700xt_200k_fp16, .{});
    const f16_gib = @as(f64, @floatFromInt(fp_f16.gpu_bytes)) / gib;
    try std.testing.expect(f16_gib > 7.9 and f16_gib < 8.6);
    try std.testing.expect(Recipe.r6700xt_200k_fp16.isHix2MainSafe());

    // 3.75 bpw preset: ~11.58 GiB GPU weights (3.752 bpw avg), no cid=2, all hix2-main-native.
    try std.testing.expectEqual(Recipe.bpw_375, try Recipe.parse("3.75"));
    try std.testing.expectEqual(Recipe.bpw_375, try Recipe.parse("3.75bpw"));
    try std.testing.expectEqualStrings("3.75", Recipe.bpw_375.name());
    try std.testing.expect(Recipe.bpw_375.isHix2MainSafe());
    const fp_375 = try estimateFootprint(cfg, .bpw_375, .{});
    const b375_gib = @as(f64, @floatFromInt(fp_375.gpu_bytes)) / gib;
    try std.testing.expect(b375_gib > 11.4 and b375_gib < 11.8);
    try std.testing.expect(fp_375.avg_gpu_bpw > 3.73 and fp_375.avg_gpu_bpw < 3.77);
    try std.testing.expectEqual(CID_PLAIN8, resolveProjSpec(.bpw_375, .{}, .edge, .lm_head).cid);
    try std.testing.expectEqual(CID_PLAIN8, resolveProjSpec(.bpw_375, .{}, .interior_swa, .k_proj).cid);
    for (0..cfg.num_hidden_layers) |li| {
        const role = cfg.layerRole(li);
        inline for (.{ ProjRole.q_proj, ProjRole.k_proj, ProjRole.v_proj, ProjRole.gate_proj, ProjRole.o_proj, ProjRole.mlp_gate, ProjRole.mlp_up, ProjRole.mlp_down }) |pr| {
            const sp = resolveProjSpec(.bpw_375, .{}, role, pr);
            try std.testing.expect(sp.cid != CID_U24_TRI_K2P5);
            try std.testing.expect(isCodecSupportedOnHix2Main(sp.cid));
        }
    }
}

test "glimmer_config parseConfigJson handles nested text_config and flat config" {
    const nested =
        \\{
        \\  "model_type": "muse_glimmer",
        \\  "text_config": {
        \\    "num_hidden_layers": 52,
        \\    "hidden_size": 6656,
        \\    "intermediate_size": 19968,
        \\    "num_attention_heads": 32,
        \\    "num_key_value_heads": 2,
        \\    "head_dim": 128,
        \\    "vocab_size": 202048,
        \\    "sliding_window": 2048,
        \\    "full_attention_interval": 4,
        \\    "final_logit_softcapping": 20.0
        \\  }
        \\}
    ;
    const cfg = try parseConfigJson(std.testing.allocator, nested);
    try std.testing.expectEqual(@as(usize, 52), cfg.num_hidden_layers);
    try std.testing.expect(!cfg.isFullAttentionLayer(0));
    try std.testing.expect(cfg.isFullAttentionLayer(3));
    try std.testing.expectEqual(@as(f32, 0.0), cfg.layerRopeTheta(3));
    try std.testing.expectEqual(@as(f32, 500_000.0), cfg.layerRopeTheta(0));
    try std.testing.expectEqual(LayerRole.edge, cfg.layerRole(0));
    try std.testing.expectEqual(LayerRole.edge, cfg.layerRole(1));
    try std.testing.expectEqual(LayerRole.interior_swa, cfg.layerRole(2));
    try std.testing.expectEqual(LayerRole.interior_global, cfg.layerRole(3));
    try std.testing.expectEqual(LayerRole.edge, cfg.layerRole(50));
    try std.testing.expectEqual(LayerRole.edge, cfg.layerRole(51));
}
