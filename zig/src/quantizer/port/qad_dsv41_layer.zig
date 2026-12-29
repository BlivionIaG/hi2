// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Single DeepSeek-V4.1 decoder-layer QAD forward/backward on synthetic shapes.
//!
//! Scope (one decoder layer, no full model / checkpoint loader / CLI):
//! - RMSNorm (input, q-lora, kv-lora, post-attention) with frozen norm weights.
//! - MLA projections q_a / q_b / kv_a / kv_b and grouped o projection
//!   (o_a per group + o_b), all as `qad_v6.QadLinear` (fake-quant weights and
//!   activations through the existing v6 RFS/rotation/LUT primitives).
//! - Production sparse MLA path (`sparse_mla`): shared latent KV, compressor
//!   pooling, lightning indexer top-k selection, attention sink, partial
//!   interleaved RoPE with layer-boundary YaRN scaling (`qad_dsv41_ops`), plus
//!   the legacy dense MLA/SWA path.
//! - Attention and FFN substeps (`forwardAttentionNoGrad/Grad`,
//!   `forwardFfnNoGrad/Grad`, `backwardAttention/backwardFfn`) returning pure
//!   sublayer deltas over `[tokens, hidden]`; the model runner applies mHC at
//!   the correct seams, while the monolithic `forwardGrad` also wires mHC
//!   pre/post/collapse for standalone synthetic tests.
//! - 8 synthetic routed experts (top-2 by default; 384/6 in the real config)
//!   via `qad_v6.BatchedExpertsV6` plus one dense shared SwiGLU expert.
//! - Residual connections, sqrt-softplus router scoring with optional
//!   e_score correction bias, top-k probability normalization and
//!   routed scaling factor.
//! - A dense full-precision-weight teacher snapshot (`TeacherLayer`) for the
//!   teacher target; student fake-quant forward vs teacher target MSE loss;
//!   reverse-mode gradients for every dense row scale, dense p3sum LUT
//!   (cb3_a / cb3_b), expert row scales, and the input hidden state.
//! - `qad_v6.AdamW` optimizer spec collection and three-step optimization.
//!
//! Why padded input widths: `qad_v6.QadLinear` / `V6TensorView` require the
//! matrix column count to be a multiple of the 128-wide rotation tile and
//! `BatchedExpertsV6` requires all expert matrices to be batchable with the
//! same signatures. The synthetic geometry therefore pads every projection
//! inner dimension up to the next multiple of `rot_in` (128 by default) with
//! zeros and slices logical outputs back to the configured widths. This lets
//! the H=64 / kv_lora=32 / 8-expert synthetic config run exclusively through
//! the existing v6 primitives without changing them.
//!
//! Module gate (qad_v6 imports hi2_v6 / kir_compute / safetensors_write):
//!   zig test --dep hi2_v6 --dep kir_compute --dep safetensors_write \
//!     -Mroot=src/quantizer/port/qad_dsv41_layer.zig \
//!     -Mhi2_v6=src/loader/hi2_v6.zig \
//!     -Mkir_compute=src/quantizer/kir_compute.zig \
//!     -Msafetensors_write=src/loader/safetensors_write.zig

const std = @import("std");
const Allocator = std.mem.Allocator;
const qad = @import("qad_v6.zig");
const hi2_v6 = @import("hi2_v6");
const ops = @import("qad_dsv41_ops.zig");
const sparse_mla = @import("qad_dsv41_sparse_mla.zig");
const hi4_calib_accel = @import("hi4_calib_accel.zig");
const qad_pool = @import("qad_pool.zig");

/// Codec used for dense plain8 projections.
const CID_PLAIN8: u8 = hi2_v6.PLAIN8_CODE_ID; // 23
/// `u24_p3sum_k3`: dense projections selected for trainable CB3 LUT gradients.
const CID_P3SUM: u8 = 16;
/// `u24_tri_f1_k2p75_d4`: batchable non-plain8 expert codec (row-scale grads).
const CID_EXPERT: u8 = 5;

pub const ScoringFunc = enum { sqrtsoftplus, sigmoid };
pub const LayerKind = enum { dense, moe };

pub const Config = struct {
    hidden_size: usize = 64,
    num_heads: usize = 4,
    num_kv_heads: usize = 1,
    qk_nope_head_dim: usize = 16,
    qk_rope_head_dim: usize = 16,
    v_head_dim: usize = 32,
    q_lora_rank: usize = 32,
    kv_lora_rank: usize = 32,
    o_lora_rank: usize = 32,
    o_groups: usize = 2,
    moe_intermediate_size: usize = 64,
    num_shared_experts: usize = 1,
    shared_intermediate_size: ?usize = null,
    num_experts: usize = 8,
    top_k: usize = 2,
    sliding_window: usize = 128,
    rope_theta: f32 = 10000.0,
    position_offset: u32 = 0,
    rms_norm_eps: f32 = 1e-6,
    swiglu_limit: f32 = 10.0,
    routed_scaling_factor: f32 = 1.5,
    scoring: ScoringFunc = .sqrtsoftplus,
    norm_topk_prob: bool = true,
    rot_in: u32 = 128,
    col_seed: u32 = hi2_v6.SEED_COL,
    row_seed: u32 = hi2_v6.SEED_ROW_V6,
    /// RMS of the synthetic decoded weight matrices before row scaling.
    target_weight_rms: f32 = 0.08,
    seed: u32 = 0x5EED_1234,
    /// V4.1 layer role. Only MoE layers are implemented by this synthetic QAD
    /// layer; dense layers return an explicit error.
    kind: LayerKind = .moe,
    /// Dense attention is the legacy synthetic path. Sparse MLA (shared latent
    /// KV, compressor, indexer and attention sink) is enabled explicitly so
    /// non-sparse checkpoints/fixtures keep running the dense path.
    sparse_mla: bool = false,
    /// Compressed KV ratio: 0 = SWA only, 1 or 2 = compressor group size.
    compress_ratio: u32 = 0,
    /// mHC residual streams for the monolithic synthetic layer path. Model
    /// runners applying mHC externally keep this at 1 and call the substeps.
    hc_mult: usize = 1,
    hc_sinkhorn_iters: usize = 20,
    hc_eps: f32 = 1e-6,
    hc_post_alpha: f32 = 2.0,
    hc_rms_eps: f32 = 1e-20,
    /// YaRN / partial-RoPE parameters at the layer boundary. Defaults match
    /// qad_dsv41_config's production values while preserving legacy behavior
    /// for the default dense configuration.
    compress_rope_theta: f32 = 160_000.0,
    rope_main_factor: f32 = 1.0,
    rope_main_beta_fast: f32 = 32.0,
    rope_main_beta_slow: f32 = 1.0,
    rope_main_original_max_position_embeddings: usize = 0,
    rope_compress_factor: f32 = 16.0,
    rope_compress_beta_fast: f32 = 32.0,
    rope_compress_beta_slow: f32 = 1.0,
    rope_compress_original_max_position_embeddings: usize = 0,
    rope_magnitude: f32 = 1.0,
    indexer_num_heads: usize = 4,
    indexer_head_dim: usize = 128,
    indexer_rope_dim: usize = 64,
    indexer_topk: usize = 0,
    /// DeepSeek-V4.1 cross-layer KV compression + indexer key ownership.
    /// When false, compressed KV and indexer keys are supplied via
    /// `SharedAttnWindowIn` from the upstream `kv_source` layer.
    is_kv_source: bool = true,
    /// DeepSeek-V4.1 cross-layer indexer query/selection ownership.
    /// When false (and `compress_ratio > 0`), `topk_idxs` is supplied via
    /// `SharedAttnWindowIn` from the upstream `index_source` layer.
    is_index_source: bool = true,

    pub fn sharedInter(self: Config) usize {
        return self.shared_intermediate_size orelse self.moe_intermediate_size;
    }

    pub fn padCols(self: Config, n: usize) usize {
        const tile: usize = @intCast(self.rot_in);
        if (n == 0) return 0;
        return ((n + tile - 1) / tile) * tile;
    }

    pub fn qkDim(self: Config) usize {
        return self.qk_nope_head_dim + self.qk_rope_head_dim;
    }

    pub fn usesSparseMla(self: Config) bool {
        return self.sparse_mla;
    }

    pub fn usesMhc(self: Config) bool {
        return self.hc_mult > 1;
    }

    /// Layer-boundary RoPE/YaRN scaling. Compressed layers use the YaRN
    /// compress parameters; SWA-only/main layers use the main parameters.
    pub fn ropeScaling(self: Config) !ops.RopeScaling {
        if (self.compress_ratio > 0) {
            const orig = if (self.rope_compress_original_max_position_embeddings > 0)
                self.rope_compress_original_max_position_embeddings
            else
                65_536;
            return .{
                .theta = self.compress_rope_theta,
                .factor = self.rope_compress_factor,
                .beta_fast = self.rope_compress_beta_fast,
                .beta_slow = self.rope_compress_beta_slow,
                .original_max_position_embeddings = orig,
                .magnitude = self.rope_magnitude,
            };
        }
        const orig = if (self.rope_main_original_max_position_embeddings > 0)
            self.rope_main_original_max_position_embeddings
        else
            1_048_576;
        return .{
            .theta = self.rope_theta,
            .factor = self.rope_main_factor,
            .beta_fast = self.rope_main_beta_fast,
            .beta_slow = self.rope_main_beta_slow,
            .original_max_position_embeddings = orig,
            .magnitude = self.rope_magnitude,
        };
    }

    pub fn validate(self: Config) !void {
        if (self.kind != .moe) return error.UnsupportedLayerKind;
        if (self.compress_ratio > 2) return error.UnsupportedCompressRatio;
        if (self.hc_mult == 0 or self.hc_sinkhorn_iters == 0) return error.InvalidConfig;
        if (!std.math.isFinite(self.hc_eps) or self.hc_eps < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.hc_post_alpha)) return error.InvalidConfig;
        if (!std.math.isFinite(self.hc_rms_eps) or self.hc_rms_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.compress_rope_theta) or self.compress_rope_theta <= 1.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_main_factor) or self.rope_main_factor <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_compress_factor) or self.rope_compress_factor <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_main_beta_fast) or self.rope_main_beta_fast <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_main_beta_slow) or self.rope_main_beta_slow <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_compress_beta_fast) or self.rope_compress_beta_fast <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_compress_beta_slow) or self.rope_compress_beta_slow <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_magnitude)) return error.InvalidConfig;
        if (self.indexer_num_heads == 0 or self.indexer_head_dim == 0 or self.indexer_rope_dim == 0 or
            self.indexer_rope_dim % 2 != 0 or self.indexer_rope_dim > self.indexer_head_dim)
        {
            return error.UnsupportedIndexerShape;
        }
        if (self.sparse_mla) {
            if (self.num_kv_heads != 1) return error.UnsupportedSparseMlaShape;
            if (self.kv_lora_rank != self.qkDim()) return error.UnsupportedSparseMlaShape;
            if (self.v_head_dim != self.qkDim()) return error.UnsupportedSparseMlaShape;
            if (self.indexer_topk > 0 and self.compress_ratio == 0) return error.UnsupportedIndexerTopk;
        }
        if (self.rot_in != 128 and self.rot_in != 256 and self.rot_in != 512) return error.InvalidConfig;
        if (self.num_heads == 0 or self.num_kv_heads == 0) return error.InvalidConfig;
        if (self.hidden_size == 0 or self.hidden_size % 16 != 0) return error.InvalidConfig;
        if (self.q_lora_rank == 0 or self.q_lora_rank % 16 != 0) return error.InvalidConfig;
        if (self.kv_lora_rank == 0) return error.InvalidConfig;
        if (self.o_lora_rank == 0 or self.o_groups == 0) return error.InvalidConfig;
        if (self.num_heads % self.o_groups != 0) return error.InvalidConfig;
        if (self.o_lora_rank % self.o_groups != 0) return error.InvalidConfig;
        const group_rank = self.o_lora_rank / self.o_groups;
        if (group_rank == 0 or group_rank % 16 != 0) return error.InvalidConfig;
        if (self.qk_nope_head_dim == 0 or self.qk_rope_head_dim == 0 or self.v_head_dim == 0) return error.InvalidConfig;
        if (self.qk_rope_head_dim % 2 != 0) return error.InvalidConfig;
        const q_rows = self.num_heads * self.qkDim();
        if (q_rows % 16 != 0) return error.InvalidConfig;
        const kv_b_rows = self.num_heads * (self.qk_nope_head_dim + self.v_head_dim);
        if (kv_b_rows % 16 != 0) return error.InvalidConfig;
        // DeepSeek-V4.1 sparse MLA projects the full normalized latent
        // (`kv_a_proj` width == head_dim); the legacy dense V3-style path
        // keeps the separate non-normalized `k_rope` rows.
        const kv_a_rows = if (self.usesSparseMla()) self.qkDim() else self.kv_lora_rank + self.qk_rope_head_dim;
        if (kv_a_rows % 16 != 0) return error.InvalidConfig;
        if (self.moe_intermediate_size == 0) return error.InvalidConfig;
        if (self.num_shared_experts != 1) return error.UnsupportedSharedExperts;
        const shared_inter = self.sharedInter();
        if (shared_inter == 0 or shared_inter % 16 != 0) return error.InvalidConfig;
        if (self.num_experts == 0 or self.top_k == 0 or self.top_k > self.num_experts) return error.InvalidConfig;
        if (!std.math.isFinite(self.rope_theta) or self.rope_theta <= 1.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.rms_norm_eps) or self.rms_norm_eps <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.swiglu_limit) or self.swiglu_limit <= 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.routed_scaling_factor)) return error.InvalidConfig;
        if (!std.math.isFinite(self.target_weight_rms) or self.target_weight_rms <= 0.0) return error.InvalidConfig;
    }
};

pub const MhcParams = struct {
    /// [mix_hc, hc_mult * hidden_size]
    attn_fn: []f32 = &.{},
    /// [mix_hc]
    attn_base: []f32 = &.{},
    attn_scale: [3]f32 = .{ 1.0, 1.0, 1.0 },
    ffn_fn: []f32 = &.{},
    ffn_base: []f32 = &.{},
    ffn_scale: [3]f32 = .{ 1.0, 1.0, 1.0 },

    pub fn deinit(self: *MhcParams, allocator: Allocator) void {
        if (self.attn_fn.len > 0) allocator.free(self.attn_fn);
        if (self.attn_base.len > 0) allocator.free(self.attn_base);
        if (self.ffn_fn.len > 0) allocator.free(self.ffn_fn);
        if (self.ffn_base.len > 0) allocator.free(self.ffn_base);
        self.* = undefined;
    }
};

pub const CompressorParams = struct {
    /// [qkDim, hidden_size] frozen dense projection for compressor KV rows.
    wkv: []f32 = &.{},
    /// [qkDim, hidden_size] frozen dense projection for compressor gate logits.
    wgate: []f32 = &.{},
    /// [qkDim] compressor RMSNorm weight.
    norm: []f32 = &.{},

    pub fn deinit(self: *CompressorParams, allocator: Allocator) void {
        if (self.wkv.len > 0) allocator.free(self.wkv);
        if (self.wgate.len > 0) allocator.free(self.wgate);
        if (self.norm.len > 0) allocator.free(self.norm);
        self.* = undefined;
    }
};

pub const IndexerParams = struct {
    /// `indexer.wq_b`: [indexer_num_heads * indexer_head_dim, q_lora_rank]
    wq: []f32 = &.{},
    /// `indexer.wk`: [indexer_head_dim, qkDim]
    wk: []f32 = &.{},
    /// `indexer.weights_proj`: [indexer_num_heads, hidden_size]
    weights_proj: []f32 = &.{},
    /// `indexer.k_norm`: [indexer_head_dim]
    k_norm: []f32 = &.{},

    pub fn deinit(self: *IndexerParams, allocator: Allocator) void {
        if (self.wq.len > 0) allocator.free(self.wq);
        if (self.wk.len > 0) allocator.free(self.wk);
        if (self.weights_proj.len > 0) allocator.free(self.weights_proj);
        if (self.k_norm.len > 0) allocator.free(self.k_norm);
        self.* = undefined;
    }
};

pub const SparseParams = struct {
    /// [num_heads] per-head attention sink logits.
    sink: []f32 = &.{},
    compressor: ?CompressorParams = null,
    indexer: ?IndexerParams = null,

    pub fn deinit(self: *SparseParams, allocator: Allocator) void {
        if (self.sink.len > 0) allocator.free(self.sink);
        if (self.compressor) |*c| c.deinit(allocator);
        if (self.indexer) |*ix| ix.deinit(allocator);
        self.* = undefined;
    }
};

pub const ProductionParams = struct {
    mhc: ?MhcParams = null,
    sparse: ?SparseParams = null,

    pub fn deinit(self: *ProductionParams, allocator: Allocator) void {
        if (self.mhc) |*m| m.deinit(allocator);
        if (self.sparse) |*s| s.deinit(allocator);
        self.* = undefined;
    }
};

/// Cross-layer sparse-MLA activation inputs reused from upstream
/// `kv_source` (`compress_kv`, `index_k`) and `index_source` (`topk_idxs`)
/// layers for a single window (`seq_len` tokens).
pub const SharedAttnWindowIn = struct {
    /// Post-RoPE compressed KV rows `[compress_groups, qkDim]`.
    compress_kv: ?[]const f32 = null,
    compress_groups: usize = 0,
    /// Post-RoPE indexer keys `[compress_groups, indexer_head_dim]`.
    index_k: ?[]const f32 = null,
    /// Selected compressed-block indices `[tokens, indexer_topk]`.
    topk_idxs: ?[]const i32 = null,
};

/// Cross-layer sparse-MLA activation outputs published by a `kv_source`
/// and/or `index_source` layer for downstream layers in the same window.
pub const SharedAttnWindowOut = struct {
    allocator: Allocator,
    compress_kv: ?[]f32 = null,
    compress_groups: usize = 0,
    index_k: ?[]f32 = null,
    topk_idxs: ?[]i32 = null,

    pub fn deinit(self: *SharedAttnWindowOut) void {
        if (self.compress_kv) |s| self.allocator.free(s);
        if (self.index_k) |s| self.allocator.free(s);
        if (self.topk_idxs) |s| self.allocator.free(s);
        self.* = undefined;
    }
};

fn cloneF32Slice(allocator: Allocator, src: []const f32) ![]f32 {
    if (src.len == 0) return &.{};
    return allocator.dupe(f32, src);
}

/// Deep-copy production weights so a teacher snapshot owns its own memory.
pub fn cloneProductionParams(allocator: Allocator, src: ProductionParams) !ProductionParams {
    var out = ProductionParams{};
    errdefer out.deinit(allocator);
    if (src.mhc) |m| {
        var mm = MhcParams{
            .attn_scale = m.attn_scale,
            .ffn_scale = m.ffn_scale,
        };
        errdefer mm.deinit(allocator);
        mm.attn_fn = try cloneF32Slice(allocator, m.attn_fn);
        mm.attn_base = try cloneF32Slice(allocator, m.attn_base);
        mm.ffn_fn = try cloneF32Slice(allocator, m.ffn_fn);
        mm.ffn_base = try cloneF32Slice(allocator, m.ffn_base);
        out.mhc = mm;
    }
    if (src.sparse) |s| {
        var sp = SparseParams{};
        errdefer sp.deinit(allocator);
        sp.sink = try cloneF32Slice(allocator, s.sink);
        if (s.compressor) |c| {
            var cc = CompressorParams{};
            errdefer cc.deinit(allocator);
            cc.wkv = try cloneF32Slice(allocator, c.wkv);
            cc.wgate = try cloneF32Slice(allocator, c.wgate);
            cc.norm = try cloneF32Slice(allocator, c.norm);
            sp.compressor = cc;
        }
        if (s.indexer) |ix| {
            var ii = IndexerParams{};
            errdefer ii.deinit(allocator);
            ii.wq = try cloneF32Slice(allocator, ix.wq);
            ii.wk = try cloneF32Slice(allocator, ix.wk);
            ii.weights_proj = try cloneF32Slice(allocator, ix.weights_proj);
            ii.k_norm = try cloneF32Slice(allocator, ix.k_norm);
            sp.indexer = ii;
        }
        out.sparse = sp;
    }
    return out;
}

fn allocSyntheticMatrix(allocator: Allocator, n: usize, seed: u32, amp: f32) ![]f32 {
    if (n == 0) return &.{};
    const out = try allocator.alloc(f32, n);
    for (out, 0..) |*v, i| {
        const h1 = mix32(seed +% @as(u32, @intCast(i)) *% 0x9E37_79B9);
        const h2 = mix32(seed ^ (@as(u32, @intCast(i)) *% 0x85EB_CA6B) ^ 0xA5A5_5A5A);
        const mhc_u1 = @as(f64, @floatFromInt(h1 & 0xFFFF)) / 32767.5 - 1.0;
        const mhc_u2 = @as(f64, @floatFromInt(h2 & 0xFFFF)) / 32767.5 - 1.0;
        v.* = @floatCast(amp * (0.7 * mhc_u1 + 0.3 * mhc_u2));
    }
    return out;
}

/// Deterministic synthetic production weights for standalone layer tests.
/// All slices are allocated with `allocator` and freed by
/// `ProductionParams.deinit(allocator)`.
pub fn initProductionParams(allocator: Allocator, cfg: Config, seed: u32) !ProductionParams {
    const sh = Shape.fromConfig(cfg);
    var out = ProductionParams{};
    errdefer out.deinit(allocator);
    if (cfg.hc_mult > 1) {
        const hc = cfg.hc_mult;
        const mix = (2 + hc) * hc;
        const n = hc * sh.hidden;
        var mp = MhcParams{
            .attn_scale = .{ 0.7, 0.5, 0.8 },
            .ffn_scale = .{ 0.65, 0.5, 0.75 },
        };
        errdefer mp.deinit(allocator);
        mp.attn_fn = try allocSyntheticMatrix(allocator, mix * n, seed +% 0x501, 0.05);
        mp.attn_base = try allocSyntheticMatrix(allocator, mix, seed +% 0x502, 0.1);
        mp.ffn_fn = try allocSyntheticMatrix(allocator, mix * n, seed +% 0x503, 0.05);
        mp.ffn_base = try allocSyntheticMatrix(allocator, mix, seed +% 0x504, 0.1);
        out.mhc = mp;
    }
    if (cfg.usesSparseMla()) {
        const sh_qk = sh.qk_dim;
        var sp = SparseParams{};
        errdefer sp.deinit(allocator);
        sp.sink = try allocSyntheticMatrix(allocator, sh.num_heads, seed +% 0x601, 0.2);
        if (cfg.compress_ratio > 0 and cfg.is_kv_source) {
            var cp = CompressorParams{};
            errdefer cp.deinit(allocator);
            cp.wkv = try allocSyntheticMatrix(allocator, sh_qk * sh.hidden, seed +% 0x602, 0.08);
            // Ratio-1 compressors pool single tokens and carry no gate in the
            // DeepSeek-V4.1 checkpoint (`has_gate = compress_ratio > 1`).
            if (cfg.compress_ratio > 1) {
                cp.wgate = try allocSyntheticMatrix(allocator, sh_qk * sh.hidden, seed +% 0x603, 0.08);
            }
            const norm = try allocator.alloc(f32, sh_qk);
            for (norm) |*v| v.* = 1.0;
            cp.norm = norm;
            sp.compressor = cp;
        }
        if (cfg.compress_ratio > 0 and cfg.indexer_topk > 0 and (cfg.is_kv_source or cfg.is_index_source)) {
            const ih = cfg.indexer_num_heads;
            const id = cfg.indexer_head_dim;
            var ip = IndexerParams{};
            errdefer ip.deinit(allocator);
            if (cfg.is_index_source) {
                ip.wq = try allocSyntheticMatrix(allocator, ih * id * cfg.q_lora_rank, seed +% 0x604, 0.08);
                ip.weights_proj = try allocSyntheticMatrix(allocator, ih * sh.hidden, seed +% 0x606, 0.08);
            }
            if (cfg.is_kv_source) {
                ip.wk = try allocSyntheticMatrix(allocator, id * sh_qk, seed +% 0x605, 0.08);
                const k_norm = try allocator.alloc(f32, id);
                for (k_norm) |*v| v.* = 1.0;
                ip.k_norm = k_norm;
            }
            sp.indexer = ip;
        }
        out.sparse = sp;
    }
    return out;
}

const Shape = struct {
    hidden: usize,
    pad_hidden: usize,
    q_lora: usize,
    pad_q_lora: usize,
    kv_lora: usize,
    pad_kv_lora: usize,
    o_lora: usize,
    pad_o_lora: usize,
    o_groups: usize,
    group_heads: usize,
    group_rank: usize,
    group_in: usize,
    pad_group_in: usize,
    shared_inter: usize,
    pad_shared_inter: usize,
    expert_h: usize,
    expert_inter: usize,
    qk_nope: usize,
    qk_rope: usize,
    qk_dim: usize,
    v_dim: usize,
    q_proj_rows: usize,
    kv_a_rows: usize,
    kv_b_rows: usize,
    num_heads: usize,
    num_kv_heads: usize,
    num_experts: usize,
    top_k: usize,

    fn fromConfig(cfg: Config) Shape {
        const qk_nope = cfg.qk_nope_head_dim;
        const qk_rope = cfg.qk_rope_head_dim;
        const qk_dim = qk_nope + qk_rope;
        const group_heads = cfg.num_heads / cfg.o_groups;
        const group_rank = cfg.o_lora_rank / cfg.o_groups;
        const group_in = group_heads * cfg.v_head_dim;
        const shared_inter = cfg.sharedInter();
        return .{
            .hidden = cfg.hidden_size,
            .pad_hidden = cfg.padCols(cfg.hidden_size),
            .q_lora = cfg.q_lora_rank,
            .pad_q_lora = cfg.padCols(cfg.q_lora_rank),
            .kv_lora = cfg.kv_lora_rank,
            .pad_kv_lora = cfg.padCols(cfg.kv_lora_rank),
            .o_lora = cfg.o_lora_rank,
            .pad_o_lora = cfg.padCols(cfg.o_lora_rank),
            .o_groups = cfg.o_groups,
            .group_heads = group_heads,
            .group_rank = group_rank,
            .group_in = group_in,
            .pad_group_in = cfg.padCols(group_in),
            .shared_inter = shared_inter,
            .pad_shared_inter = cfg.padCols(shared_inter),
            .expert_h = cfg.padCols(cfg.hidden_size),
            .expert_inter = cfg.padCols(cfg.moe_intermediate_size),
            .qk_nope = qk_nope,
            .qk_rope = qk_rope,
            .qk_dim = qk_dim,
            .v_dim = cfg.v_head_dim,
            .q_proj_rows = cfg.num_heads * qk_dim,
            .kv_a_rows = if (cfg.usesSparseMla()) qk_dim else cfg.kv_lora_rank + qk_rope,
            .kv_b_rows = cfg.num_heads * (qk_nope + cfg.v_head_dim),
            .num_heads = cfg.num_heads,
            .num_kv_heads = cfg.num_kv_heads,
            .num_experts = cfg.num_experts,
            .top_k = cfg.top_k,
        };
    }
};

// ---------------------------------------------------------------------------
// Small deterministic synthetic tensor packers for V6TensorView
// ---------------------------------------------------------------------------

const SynthPacked = struct {
    allocator: Allocator,
    codes: []u32,
    tile_off: []u32,
    tile_ids: []u8,
    row_scale: []f32,

    fn deinit(self: *SynthPacked) void {
        self.allocator.free(self.codes);
        self.allocator.free(self.tile_off);
        self.allocator.free(self.tile_ids);
        self.allocator.free(self.row_scale);
        self.* = undefined;
    }
};

fn mix32(x: u32) u32 {
    var h = x;
    h ^= h >> 16;
    h *%= 0x7FEB352D;
    h ^= h >> 15;
    h *%= 0x846CA68B;
    h ^= h >> 16;
    return h;
}

fn packSyntheticTensor(
    allocator: Allocator,
    rows: usize,
    cols: usize,
    cid: u8,
    seed: u32,
) !SynthPacked {
    if (rows == 0 or cols == 0 or rows % 16 != 0 or cols % 16 != 0) return error.InvalidMatrixShape;
    const spec = try hi2_v6.codeSpec(cid);
    const n_words: usize = spec.n_words;
    const n_rt = rows / 16;
    const n_kt = cols / 16;
    const n_tiles = n_rt * n_kt;
    const codes = try allocator.alloc(u32, n_tiles * n_words);
    errdefer allocator.free(codes);
    for (codes, 0..) |*w, i| {
        w.* = mix32(seed +% @as(u32, @intCast(i)) *% 0x9E3779B9 +% 0x85EBCA6B);
    }
    if (cid == CID_PLAIN8) {
        // Pack deterministic i8 codes in the plain8 16x16 tile layout.
        for (codes) |*w| w.* = 0;
        for (0..n_tiles) |ti| {
            const rt = ti / n_kt;
            const kt = ti % n_kt;
            const base_tile = ti * n_words;
            for (0..256) |p| {
                const rr = p / 16;
                const cc = p % 16;
                const r = rt * 16 + rr;
                const c = kt * 16 + cc;
                const h = mix32(seed +% @as(u32, @intCast(r * 131 + c * 17 + 7)));
                const qv: i32 = @as(i32, @intCast(h % 251)) - 125;
                const b: u32 = @as(u8, @bitCast(@as(i8, @intCast(qv))));
                codes[base_tile + p / 4] |= b << @intCast(8 * (p % 4));
            }
        }
    }
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    errdefer allocator.free(tile_off);
    for (0..n_tiles + 1) |ti| tile_off[ti] = @intCast(ti * n_words);
    const tile_ids = try allocator.alloc(u8, n_tiles);
    errdefer allocator.free(tile_ids);
    @memset(tile_ids, cid);
    const row_scale = try allocator.alloc(f32, rows);
    errdefer allocator.free(row_scale);
    for (row_scale, 0..) |*v, r| {
        const phase: f32 = @as(f32, @floatFromInt((r * 13 + @as(usize, seed % 97)) % 31)) * 0.1;
        v.* = 1.0 + 0.05 * @sin(phase);
    }
    return .{
        .allocator = allocator,
        .codes = codes,
        .tile_off = tile_off,
        .tile_ids = tile_ids,
        .row_scale = row_scale,
    };
}

fn initSynthQadLinear(
    allocator: Allocator,
    cfg: Config,
    rows: usize,
    padded_cols: usize,
    cid: u8,
    seed: u32,
    tune_cb3: bool,
) !qad.QadLinear {
    var pk = try packSyntheticTensor(allocator, rows, padded_cols, cid, seed);
    defer pk.deinit();
    const view = qad.V6TensorView{
        .rows = rows,
        .cols = padded_cols,
        .codes = pk.codes,
        .tile_off = pk.tile_off,
        .tile_code_id = pk.tile_ids,
        .row_scale = pk.row_scale,
        .rot_in = cfg.rot_in,
        .rot_out = 1,
        .outer_svh = true,
        .col_seed = cfg.col_seed,
        .row_seed = cfg.row_seed,
        .col_off = 0,
        .row_off = 0,
    };
    var qm = try qad.QadLinear.init(allocator, view, .{
        .rfs_a = qad.QAD_RFS_A,
        .tune_cb3 = tune_cb3,
        .precache_weight_f32 = true,
    });
    errdefer qm.deinit();

    const n = rows * padded_cols;
    const w = try allocator.alloc(f32, n);
    defer allocator.free(w);
    try qm.buildEffectiveWeight(w);
    var sumsq: f64 = 0.0;
    for (w) |val| {
        const vf: f64 = @floatCast(val);
        sumsq += vf * vf;
    }
    const rms: f64 = @sqrt(sumsq / @as(f64, @floatFromInt(n)));
    if (rms > 0.0 and std.math.isFinite(rms)) {
        const factor: f32 = @floatCast(@as(f64, cfg.target_weight_rms) / rms);
        for (qm.row_scale) |*rs| rs.* *= factor;
    }
    return qm;
}

fn allocNormWeight(allocator: Allocator, n: usize, seed: u32) ![]f32 {
    const w = try allocator.alloc(f32, n);
    for (w, 0..) |*v, i| {
        const h = mix32(seed +% @as(u32, @intCast(i)) *% 0x9E3779B9);
        const u: f32 = @as(f32, @floatFromInt(h & 0xFFFF)) / 65535.0;
        v.* = 1.0 + 0.04 * (u - 0.5);
    }
    return w;
}

fn allocRouterWeight(allocator: Allocator, num_experts: usize, hidden: usize, seed: u32) ![]f32 {
    const w = try allocator.alloc(f32, num_experts * hidden);
    for (w, 0..) |*v, i| {
        const h1 = mix32(seed +% @as(u32, @intCast(i)) *% 0x9E3779B9 +% 1);
        const h2 = mix32(seed +% @as(u32, @intCast(i)) *% 0x85EBCA6B +% 3);
        const v1: f32 = @as(f32, @floatFromInt(h1 & 0xFFFF)) / 32767.5 - 1.0;
        const v2: f32 = @as(f32, @floatFromInt(h2 & 0xFFFF)) / 32767.5 - 1.0;
        v.* = 0.08 * v1 + 0.04 * v2;
    }
    return w;
}

// ---------------------------------------------------------------------------
// Local differentiable ops (RMSNorm, RoPE, causal sliding SDPA)
// ---------------------------------------------------------------------------

const RmsNormCache = struct {
    allocator: Allocator,
    rows: usize,
    cols: usize,
    eps: f32,
    x: []f32,
    inv_rms: []f32,
    w: []const f32,

    fn deinit(self: *RmsNormCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.inv_rms);
        self.* = undefined;
    }
};

fn rmsNormRows(
    out: []f32,
    x: []const f32,
    w: []const f32,
    rows: usize,
    cols: usize,
    eps: f32,
    inv_rms_out: ?[]f32,
) void {
    const cols_f: f64 = @floatFromInt(cols);
    const eps_f: f64 = @floatCast(eps);
    for (0..rows) |r| {
        const xr = x[r * cols ..][0..cols];
        var sumsq: f64 = 0.0;
        for (xr) |v| {
            const vf: f64 = @floatCast(v);
            sumsq += vf * vf;
        }
        const inv: f64 = 1.0 / @sqrt(sumsq / cols_f + eps_f);
        if (inv_rms_out) |ir| ir[r] = @floatCast(inv);
        const orow = out[r * cols ..][0..cols];
        for (0..cols) |i| {
            orow[i] = @floatCast(@as(f64, @floatCast(xr[i])) * inv * @as(f64, @floatCast(w[i])));
        }
    }
}

fn rmsNormForward(
    allocator: Allocator,
    x: []const f32,
    w: []const f32,
    rows: usize,
    cols: usize,
    eps: f32,
    cache: *RmsNormCache,
) ![]f32 {
    if (cols == 0 or x.len != rows * cols or w.len != cols) return error.InvalidShape;
    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    const x_copy = try allocator.dupe(f32, x);
    errdefer allocator.free(x_copy);
    const inv = try allocator.alloc(f32, rows);
    errdefer allocator.free(inv);
    rmsNormRows(out, x_copy, w, rows, cols, eps, inv);
    cache.* = .{
        .allocator = allocator,
        .rows = rows,
        .cols = cols,
        .eps = eps,
        .x = x_copy,
        .inv_rms = inv,
        .w = w,
    };
    return out;
}

fn rmsNormBackward(cache: *const RmsNormCache, grad_y: []const f32, grad_x: []f32) !void {
    if (grad_y.len != cache.rows * cache.cols or grad_x.len != grad_y.len) return error.InvalidShape;
    const cols_f: f64 = @floatFromInt(cache.cols);
    for (0..cache.rows) |r| {
        const xr = cache.x[r * cache.cols ..][0..cache.cols];
        const gr = grad_y[r * cache.cols ..][0..cache.cols];
        const o = grad_x[r * cache.cols ..][0..cache.cols];
        var dot: f64 = 0.0;
        for (0..cache.cols) |i| {
            dot += @as(f64, @floatCast(gr[i])) * @as(f64, @floatCast(cache.w[i])) * @as(f64, @floatCast(xr[i]));
        }
        const inv: f64 = @floatCast(cache.inv_rms[r]);
        const inv2: f64 = inv * inv;
        for (0..cache.cols) |i| {
            const gi: f64 = @floatCast(gr[i]);
            const xi: f64 = @floatCast(xr[i]);
            const wi: f64 = @floatCast(cache.w[i]);
            o[i] = @floatCast(inv * (gi * wi - xi * inv2 * dot / cols_f));
        }
    }
}

const RopeTable = struct {
    allocator: Allocator,
    tokens: usize,
    pairs: usize,
    cos: []f32,
    sin: []f32,

    fn deinit(self: *RopeTable) void {
        self.allocator.free(self.cos);
        self.allocator.free(self.sin);
        self.* = undefined;
    }
};

fn yarnCorrectionDim(
    num_rotations: f64,
    dim: f64,
    base: f64,
    max_position_embeddings: f64,
) f64 {
    return (dim * @log(max_position_embeddings / (num_rotations * 2.0 * std.math.pi))) /
        (2.0 * @log(base));
}

fn buildRopeTable(
    allocator: Allocator,
    tokens: usize,
    rope_dim: usize,
    scaling: ops.RopeScaling,
    position_offset: u32,
) !RopeTable {
    if (rope_dim == 0 or rope_dim % 2 != 0) return error.InvalidShape;
    if (!std.math.isFinite(scaling.theta) or scaling.theta <= 1.0) return error.InvalidConfig;
    if (!std.math.isFinite(scaling.factor) or scaling.factor <= 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(scaling.beta_fast) or scaling.beta_fast <= 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(scaling.beta_slow) or scaling.beta_slow <= 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(scaling.magnitude)) return error.InvalidConfig;
    if (scaling.original_max_position_embeddings == 0) return error.InvalidConfig;
    const pairs = rope_dim / 2;
    const cos = try allocator.alloc(f32, tokens * pairs);
    errdefer allocator.free(cos);
    const sin = try allocator.alloc(f32, tokens * pairs);
    errdefer allocator.free(sin);
    const theta_f: f64 = @floatCast(scaling.theta);
    const dim_f: f64 = @floatFromInt(pairs * 2);
    const factor: f64 = @floatCast(scaling.factor);
    const max_pos: f64 = @floatFromInt(scaling.original_max_position_embeddings);
    const magnitude: f64 = @floatCast(scaling.magnitude);
    var low = @floor(yarnCorrectionDim(
        @floatCast(scaling.beta_fast),
        dim_f,
        theta_f,
        max_pos,
    ));
    var high = @ceil(yarnCorrectionDim(
        @floatCast(scaling.beta_slow),
        dim_f,
        theta_f,
        max_pos,
    ));
    low = @max(low, 0.0);
    high = @min(high, dim_f - 1.0);
    if (low == high) high += 0.001;
    for (0..tokens) |t| {
        const pos: f64 = @floatFromInt(@as(u64, position_offset) + @as(u64, @intCast(t)));
        for (0..pairs) |i| {
            const i_f: f64 = @floatFromInt(i);
            const exp = 2.0 * i_f / dim_f;
            const pos_freq = std.math.pow(f64, theta_f, exp);
            const extrap = 1.0 / pos_freq;
            const interp = 1.0 / (factor * pos_freq);
            const linear = (i_f - low) / (high - low);
            const ramp = @min(@max(linear, 0.0), 1.0);
            const inv_freq_mask = 1.0 - ramp;
            const inv_freq = interp * (1.0 - inv_freq_mask) + extrap * inv_freq_mask;
            const angle = pos * inv_freq;
            cos[t * pairs + i] = @floatCast(@cos(angle) * magnitude);
            sin[t * pairs + i] = @floatCast(@sin(angle) * magnitude);
        }
    }
    return .{ .allocator = allocator, .tokens = tokens, .pairs = pairs, .cos = cos, .sin = sin };
}

/// Half-split RoPE on `x` laid out as [tokens, n_heads, rope_dim].
fn ropeForward(
    table: *const RopeTable,
    x: []const f32,
    n_heads: usize,
    out: []f32,
) void {
    const rope_dim = table.pairs * 2;
    const half = table.pairs;
    for (0..table.tokens) |t| {
        for (0..n_heads) |h| {
            const base = (t * n_heads + h) * rope_dim;
            for (0..half) |i| {
                const x0 = x[base + i];
                const x1 = x[base + i + half];
                const c = table.cos[t * half + i];
                const s = table.sin[t * half + i];
                out[base + i] = @floatCast(@as(f64, @floatCast(x0)) * @as(f64, @floatCast(c)) -
                    @as(f64, @floatCast(x1)) * @as(f64, @floatCast(s)));
                out[base + i + half] = @floatCast(@as(f64, @floatCast(x1)) * @as(f64, @floatCast(c)) +
                    @as(f64, @floatCast(x0)) * @as(f64, @floatCast(s)));
            }
        }
    }
}

fn ropeBackward(
    table: *const RopeTable,
    n_heads: usize,
    grad_out: []const f32,
    grad_x: []f32,
) void {
    const rope_dim = table.pairs * 2;
    const half = table.pairs;
    for (0..table.tokens) |t| {
        for (0..n_heads) |h| {
            const base = (t * n_heads + h) * rope_dim;
            for (0..half) |i| {
                const g0 = grad_out[base + i];
                const g1 = grad_out[base + i + half];
                const c = table.cos[t * half + i];
                const s = table.sin[t * half + i];
                grad_x[base + i] = @floatCast(@as(f64, @floatCast(g0)) * @as(f64, @floatCast(c)) +
                    @as(f64, @floatCast(g1)) * @as(f64, @floatCast(s)));
                grad_x[base + i + half] = @floatCast(-@as(f64, @floatCast(g0)) * @as(f64, @floatCast(s)) +
                    @as(f64, @floatCast(g1)) * @as(f64, @floatCast(c)));
            }
        }
    }
}

const SdpaCache = struct {
    allocator: Allocator,
    tokens: usize,
    n_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    window: usize,
    scale: f32,
    q: []f32,
    k: []f32,
    v: []f32,

    fn deinit(self: *SdpaCache) void {
        self.allocator.free(self.q);
        self.allocator.free(self.k);
        self.allocator.free(self.v);
        self.* = undefined;
    }
};

fn causalVisible(t: usize, kk: usize, window: usize) bool {
    if (kk > t) return false;
    if (window > 0 and t + 1 > window and kk < t + 1 - window) return false;
    return true;
}

fn sdpaForward(
    allocator: Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    tokens: usize,
    n_heads: usize,
    qk_dim: usize,
    v_dim: usize,
    window: usize,
    scale: f32,
    cache: *SdpaCache,
) ![]f32 {
    if (tokens == 0 or n_heads == 0 or qk_dim == 0 or v_dim == 0) return error.InvalidShape;
    if (q.len != tokens * n_heads * qk_dim or k.len != q.len) return error.InvalidShape;
    if (v.len != tokens * n_heads * v_dim) return error.InvalidShape;
    const out = try allocator.alloc(f32, tokens * n_heads * v_dim);
    errdefer allocator.free(out);
    const q_copy = try allocator.dupe(f32, q);
    errdefer allocator.free(q_copy);
    const k_copy = try allocator.dupe(f32, k);
    errdefer allocator.free(k_copy);
    const v_copy = try allocator.dupe(f32, v);
    errdefer allocator.free(v_copy);
    const probs = try allocator.alloc(f64, tokens);
    defer allocator.free(probs);
    const scale_f: f64 = @floatCast(scale);
    for (0..tokens) |t| {
        for (0..n_heads) |h| {
            const q_off = (t * n_heads + h) * qk_dim;
            var max_s: f64 = -std.math.inf(f64);
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, window)) continue;
                const k_off = (kk * n_heads + h) * qk_dim;
                var dot: f64 = 0.0;
                for (0..qk_dim) |d| dot += @as(f64, @floatCast(q[q_off + d])) * @as(f64, @floatCast(k[k_off + d]));
                const s = dot * scale_f;
                if (s > max_s) max_s = s;
            }
            var sum_p: f64 = 0.0;
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, window)) continue;
                const k_off = (kk * n_heads + h) * qk_dim;
                var dot: f64 = 0.0;
                for (0..qk_dim) |d| dot += @as(f64, @floatCast(q[q_off + d])) * @as(f64, @floatCast(k[k_off + d]));
                const p = @exp(dot * scale_f - max_s);
                probs[kk] = p;
                sum_p += p;
            }
            const inv_sum = if (sum_p > 0.0) 1.0 / sum_p else 0.0;
            const o_off = (t * n_heads + h) * v_dim;
            for (0..v_dim) |d| {
                var acc: f64 = 0.0;
                for (0..t + 1) |kk| {
                    if (!causalVisible(t, kk, window)) continue;
                    const p = probs[kk] * inv_sum;
                    const v_off = (kk * n_heads + h) * v_dim;
                    acc += p * @as(f64, @floatCast(v[v_off + d]));
                }
                out[o_off + d] = @floatCast(acc);
            }
        }
    }
    cache.* = .{
        .allocator = allocator,
        .tokens = tokens,
        .n_heads = n_heads,
        .qk_dim = qk_dim,
        .v_dim = v_dim,
        .window = window,
        .scale = scale,
        .q = q_copy,
        .k = k_copy,
        .v = v_copy,
    };
    return out;
}

fn sdpaBackward(
    allocator: Allocator,
    cache: *const SdpaCache,
    grad_out: []const f32,
    grad_q: []f32,
    grad_k: []f32,
    grad_v: []f32,
) !void {
    const tokens = cache.tokens;
    const n_heads = cache.n_heads;
    const qk_dim = cache.qk_dim;
    const v_dim = cache.v_dim;
    if (grad_out.len != tokens * n_heads * v_dim or
        grad_q.len != tokens * n_heads * qk_dim or
        grad_k.len != grad_q.len or
        grad_v.len != grad_out.len) return error.InvalidShape;
    @memset(grad_q, 0.0);
    @memset(grad_k, 0.0);
    @memset(grad_v, 0.0);
    const probs = try allocator.alloc(f64, tokens);
    defer allocator.free(probs);
    const dprob = try allocator.alloc(f64, tokens);
    defer allocator.free(dprob);
    const scale_f: f64 = @floatCast(cache.scale);
    for (0..tokens) |t| {
        for (0..n_heads) |h| {
            const q_off = (t * n_heads + h) * qk_dim;
            const o_off = (t * n_heads + h) * v_dim;
            var max_s: f64 = -std.math.inf(f64);
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, cache.window)) continue;
                const k_off = (kk * n_heads + h) * qk_dim;
                var dot: f64 = 0.0;
                for (0..qk_dim) |d| dot += @as(f64, @floatCast(cache.q[q_off + d])) * @as(f64, @floatCast(cache.k[k_off + d]));
                const s = dot * scale_f;
                if (s > max_s) max_s = s;
            }
            var sum_p: f64 = 0.0;
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, cache.window)) continue;
                const k_off = (kk * n_heads + h) * qk_dim;
                var dot: f64 = 0.0;
                for (0..qk_dim) |d| dot += @as(f64, @floatCast(cache.q[q_off + d])) * @as(f64, @floatCast(cache.k[k_off + d]));
                const p = @exp(dot * scale_f - max_s);
                probs[kk] = p;
                sum_p += p;
            }
            const inv_sum = if (sum_p > 0.0) 1.0 / sum_p else 0.0;
            var weighted_dprob: f64 = 0.0;
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, cache.window)) continue;
                probs[kk] *= inv_sum;
                var dp: f64 = 0.0;
                const v_off = (kk * n_heads + h) * v_dim;
                for (0..v_dim) |d| {
                    dp += @as(f64, @floatCast(grad_out[o_off + d])) * @as(f64, @floatCast(cache.v[v_off + d]));
                }
                dprob[kk] = dp;
                weighted_dprob += probs[kk] * dp;
            }
            for (0..t + 1) |kk| {
                if (!causalVisible(t, kk, cache.window)) continue;
                const ds = probs[kk] * (dprob[kk] - weighted_dprob) * scale_f;
                const k_off = (kk * n_heads + h) * qk_dim;
                const v_off = (kk * n_heads + h) * v_dim;
                for (0..qk_dim) |d| {
                    grad_q[q_off + d] = @floatCast(@as(f64, @floatCast(grad_q[q_off + d])) +
                        ds * @as(f64, @floatCast(cache.k[k_off + d])));
                    grad_k[k_off + d] = @floatCast(@as(f64, @floatCast(grad_k[k_off + d])) +
                        ds * @as(f64, @floatCast(cache.q[q_off + d])));
                }
                const p = probs[kk];
                for (0..v_dim) |d| {
                    grad_v[v_off + d] = @floatCast(@as(f64, @floatCast(grad_v[v_off + d])) +
                        p * @as(f64, @floatCast(grad_out[o_off + d])));
                }
            }
        }
    }
}

fn sdpaScaleFor(qk_dim: usize) f32 {
    return @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(qk_dim))));
}

// ---------------------------------------------------------------------------
// Student decoder layer
// ---------------------------------------------------------------------------

const ProjGrad = struct {
    scale_mult: []f32,
    cb3_a: [4]f32 = @splat(0.0),
    cb3_b: [4]f32 = @splat(0.0),
    has_cb3: bool = false,
};

fn initProjGrad(allocator: Allocator, qm: *const qad.QadLinear) !ProjGrad {
    const sm = try allocator.alloc(f32, qm.rows);
    errdefer allocator.free(sm);
    @memset(sm, 0.0);
    const has_cb3 = qm.idx6_u8 != null and qm.cb3_a_pos != null and qm.cb3_b_pos != null;
    return .{ .scale_mult = sm, .has_cb3 = has_cb3 };
}

fn passGrads(pg: *ProjGrad, grad_x: ?[]f32) qad.QadLinearGrads {
    return .{
        .scale_mult = pg.scale_mult,
        .cb3_a_pos = if (pg.has_cb3) @as(?*[4]f32, &pg.cb3_a) else null,
        .cb3_b_pos = if (pg.has_cb3) @as(?*[4]f32, &pg.cb3_b) else null,
        .grad_x = grad_x,
    };
}

fn appendLinearSpecs(
    allocator: Allocator,
    list: *std.ArrayList(qad.AdamWParamSpec),
    qm: *qad.QadLinear,
    pg: *ProjGrad,
    lr: f32,
) !void {
    try list.append(allocator, .{ .data = qm.scale_mult, .grad = pg.scale_mult, .lr = lr });
    if (pg.has_cb3) {
        const a_ptr: *[4]f32 = &qm.cb3_a_pos.?;
        const b_ptr: *[4]f32 = &qm.cb3_b_pos.?;
        try list.append(allocator, .{ .data = a_ptr[0..], .grad = pg.cb3_a[0..], .lr = lr });
        try list.append(allocator, .{ .data = b_ptr[0..], .grad = pg.cb3_b[0..], .lr = lr });
    }
}

pub const LayerGrads = struct {
    allocator: Allocator,
    tokens: usize,
    q_a: ProjGrad,
    q_b: ProjGrad,
    kv_a: ProjGrad,
    kv_b: ProjGrad,
    o_b: ProjGrad,
    o_a: []ProjGrad,
    shared_gate: ProjGrad,
    shared_up: ProjGrad,
    shared_down: ProjGrad,
    expert_scale_mult_gu: []f32,
    expert_scale_mult_dn: []f32,
    grad_hidden: []f32,

    pub fn init(allocator: Allocator, layer: *const Layer, tokens: usize) !LayerGrads {
        if (tokens == 0) return error.InvalidShape;
        var self: LayerGrads = undefined;
        self.allocator = allocator;
        self.tokens = tokens;

        self.q_a = try initProjGrad(allocator, &layer.q_a);
        errdefer allocator.free(self.q_a.scale_mult);
        self.q_b = try initProjGrad(allocator, &layer.q_b);
        errdefer allocator.free(self.q_b.scale_mult);
        self.kv_a = try initProjGrad(allocator, &layer.kv_a);
        errdefer allocator.free(self.kv_a.scale_mult);
        self.kv_b = try initProjGrad(allocator, &layer.kv_b);
        errdefer allocator.free(self.kv_b.scale_mult);
        self.o_b = try initProjGrad(allocator, &layer.o_b);
        errdefer allocator.free(self.o_b.scale_mult);

        const oa = try allocator.alloc(ProjGrad, layer.o_a.len);
        errdefer allocator.free(oa);
        var oa_built: usize = 0;
        errdefer for (0..oa_built) |i| allocator.free(oa[i].scale_mult);
        for (layer.o_a, 0..) |*qm, i| {
            oa[i] = try initProjGrad(allocator, qm);
            oa_built = i + 1;
        }
        self.o_a = oa;

        self.shared_gate = try initProjGrad(allocator, &layer.shared_gate);
        errdefer allocator.free(self.shared_gate.scale_mult);
        self.shared_up = try initProjGrad(allocator, &layer.shared_up);
        errdefer allocator.free(self.shared_up.scale_mult);
        self.shared_down = try initProjGrad(allocator, &layer.shared_down);
        errdefer allocator.free(self.shared_down.scale_mult);

        self.expert_scale_mult_gu = try allocator.alloc(f32, layer.batched.scale_mult_gu.len);
        errdefer allocator.free(self.expert_scale_mult_gu);
        @memset(self.expert_scale_mult_gu, 0.0);
        self.expert_scale_mult_dn = try allocator.alloc(f32, layer.batched.scale_mult_dn.len);
        errdefer allocator.free(self.expert_scale_mult_dn);
        @memset(self.expert_scale_mult_dn, 0.0);
        self.grad_hidden = try allocator.alloc(f32, tokens * layer.shape.hidden);
        errdefer allocator.free(self.grad_hidden);
        @memset(self.grad_hidden, 0.0);
        return self;
    }

    pub fn deinit(self: *LayerGrads) void {
        self.allocator.free(self.q_a.scale_mult);
        self.allocator.free(self.q_b.scale_mult);
        self.allocator.free(self.kv_a.scale_mult);
        self.allocator.free(self.kv_b.scale_mult);
        self.allocator.free(self.o_b.scale_mult);
        for (self.o_a) |pg| self.allocator.free(pg.scale_mult);
        self.allocator.free(self.o_a);
        self.allocator.free(self.shared_gate.scale_mult);
        self.allocator.free(self.shared_up.scale_mult);
        self.allocator.free(self.shared_down.scale_mult);
        self.allocator.free(self.expert_scale_mult_gu);
        self.allocator.free(self.expert_scale_mult_dn);
        self.allocator.free(self.grad_hidden);
        self.* = undefined;
    }

    pub fn zero(self: *LayerGrads) void {
        for (self.o_a) |*pg| zeroProjGrad(pg);
        zeroProjGrad(&self.shared_gate);
        zeroProjGrad(&self.shared_up);
        zeroProjGrad(&self.shared_down);
        zeroProjGrad(&self.q_a);
        zeroProjGrad(&self.q_b);
        zeroProjGrad(&self.kv_a);
        zeroProjGrad(&self.kv_b);
        zeroProjGrad(&self.o_b);
        @memset(self.expert_scale_mult_gu, 0.0);
        @memset(self.expert_scale_mult_dn, 0.0);
        @memset(self.grad_hidden, 0.0);
    }

    pub fn adamwSpecs(self: *LayerGrads, layer: *Layer, allocator: Allocator, lr: f32) ![]qad.AdamWParamSpec {
        var list = std.ArrayList(qad.AdamWParamSpec).empty;
        errdefer list.deinit(allocator);
        try appendLinearSpecs(allocator, &list, &layer.q_a, &self.q_a, lr);
        try appendLinearSpecs(allocator, &list, &layer.q_b, &self.q_b, lr);
        try appendLinearSpecs(allocator, &list, &layer.kv_a, &self.kv_a, lr);
        try appendLinearSpecs(allocator, &list, &layer.kv_b, &self.kv_b, lr);
        try appendLinearSpecs(allocator, &list, &layer.o_b, &self.o_b, lr);
        for (layer.o_a, 0..) |*qm, i| {
            try appendLinearSpecs(allocator, &list, qm, &self.o_a[i], lr);
        }
        try appendLinearSpecs(allocator, &list, &layer.shared_gate, &self.shared_gate, lr);
        try appendLinearSpecs(allocator, &list, &layer.shared_up, &self.shared_up, lr);
        try appendLinearSpecs(allocator, &list, &layer.shared_down, &self.shared_down, lr);
        try list.append(allocator, .{
            .data = layer.batched.scale_mult_gu,
            .grad = self.expert_scale_mult_gu,
            .lr = lr,
        });
        try list.append(allocator, .{
            .data = layer.batched.scale_mult_dn,
            .grad = self.expert_scale_mult_dn,
            .lr = lr,
        });
        return try list.toOwnedSlice(allocator);
    }
};

fn zeroProjGrad(pg: *ProjGrad) void {
    @memset(pg.scale_mult, 0.0);
    for (&pg.cb3_a) |*v| v.* = 0.0;
    for (&pg.cb3_b) |*v| v.* = 0.0;
}

fn padRows(
    allocator: Allocator,
    src: []const f32,
    tokens: usize,
    in_dim: usize,
    out_dim: usize,
) ![]f32 {
    if (in_dim == 0 or out_dim < in_dim or src.len != tokens * in_dim) return error.InvalidShape;
    const out = try allocator.alloc(f32, tokens * out_dim);
    @memset(out, 0.0);
    for (0..tokens) |t| {
        @memcpy(out[t * out_dim ..][0..in_dim], src[t * in_dim ..][0..in_dim]);
    }
    return out;
}

fn addFirstCols(
    dst: []f32,
    src: []const f32,
    tokens: usize,
    dst_cols: usize,
    src_cols: usize,
    cols: usize,
) void {
    for (0..tokens) |t| {
        const d = dst[t * dst_cols ..][0..cols];
        const s = src[t * src_cols ..][0..cols];
        for (0..cols) |c| d[c] += s[c];
    }
}

fn sigmoidF64(x: f64) f64 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const e = @exp(x);
    return e / (1.0 + e);
}

fn softplusF64(x: f64) f64 {
    if (x > 20.0) return x;
    if (x < -20.0) return @exp(x);
    return @log(1.0 + @exp(x));
}

fn routerScore(cfg: Config, logit: f32) f32 {
    return switch (cfg.scoring) {
        .sqrtsoftplus => blk: {
            const sp = @max(softplusF64(@floatCast(logit)), 1e-30);
            break :blk @floatCast(@sqrt(sp));
        },
        .sigmoid => @floatCast(sigmoidF64(@floatCast(logit))),
    };
}

fn routerScoreDeriv(cfg: Config, logit: f32) f32 {
    return switch (cfg.scoring) {
        .sqrtsoftplus => blk: {
            const xf: f64 = @floatCast(logit);
            const sp = @max(softplusF64(xf), 1e-30);
            break :blk @floatCast(sigmoidF64(xf) / (2.0 * @sqrt(sp)));
        },
        .sigmoid => blk: {
            const s = sigmoidF64(@floatCast(logit));
            break :blk @floatCast(s * (1.0 - s));
        },
    };
}

const RouterOut = struct {
    index: []u32,
    weights: []f32,
};

fn computeRouter(
    allocator: Allocator,
    cfg: Config,
    sh: Shape,
    router_weight: []const f32,
    router_bias: []const f32,
    moe_norm_out: []const f32,
    tokens: usize,
) !RouterOut {
    const E = sh.num_experts;
    const K = sh.top_k;
    const H = sh.hidden;
    if (router_weight.len != E * H or moe_norm_out.len != tokens * H) return error.InvalidShape;
    const index = try allocator.alloc(u32, tokens * K);
    errdefer allocator.free(index);
    const weights = try allocator.alloc(f32, tokens * K);
    errdefer allocator.free(weights);
    const scores = try allocator.alloc(f32, E);
    defer allocator.free(scores);
    const choice = try allocator.alloc(f32, E);
    defer allocator.free(choice);
    const selected = try allocator.alloc(bool, E);
    defer allocator.free(selected);
    const scale: f64 = @floatCast(cfg.routed_scaling_factor);

    var logits_buf: []f32 = &.{};
    defer if (logits_buf.len > 0) allocator.free(logits_buf);
    const use_accel = (tokens *| E *| H) >= 65536;
    if (use_accel) {
        logits_buf = try allocator.alloc(f32, tokens * E);
        try sparse_mla.matmulTransposeBAuto(moe_norm_out, router_weight, logits_buf, tokens, E, H);
    }

    for (0..tokens) |t| {
        const xr = moe_norm_out[t * H ..][0..H];
        for (0..E) |e| {
            const logit: f32 = if (use_accel) logits_buf[t * E + e] else blk: {
                var acc: f64 = 0.0;
                const wr = router_weight[e * H ..][0..H];
                for (0..H) |c| acc += @as(f64, @floatCast(xr[c])) * @as(f64, @floatCast(wr[c]));
                break :blk @floatCast(acc);
            };
            const s = routerScore(cfg, logit);
            scores[e] = s;
            const bias: f32 = if (router_bias.len == E) router_bias[e] else 0.0;
            choice[e] = s + bias;
            selected[e] = false;
        }
        var sum_sel: f64 = 0.0;
        for (0..K) |slot| {
            var best: usize = 0;
            while (best < E and selected[best]) best += 1;
            if (best >= E) return error.InvalidExpertIndex;
            for (best + 1..E) |e| {
                if (selected[e]) continue;
                if (choice[e] > choice[best] or (choice[e] == choice[best] and e < best)) best = e;
            }
            selected[best] = true;
            index[t * K + slot] = @intCast(best);
            weights[t * K + slot] = scores[best];
            if (cfg.norm_topk_prob) sum_sel += @as(f64, @floatCast(scores[best]));
        }
        if (cfg.norm_topk_prob) {
            const denom: f64 = if (sum_sel > 0.0) sum_sel else 1.0;
            for (0..K) |slot| {
                weights[t * K + slot] = @floatCast(scale * @as(f64, @floatCast(weights[t * K + slot])) / denom);
            }
        } else {
            for (0..K) |slot| weights[t * K + slot] = @floatCast(scale * @as(f64, @floatCast(weights[t * K + slot])));
        }
    }
    return .{ .index = index, .weights = weights };
}

fn routerBackward(
    cfg: Config,
    sh: Shape,
    router_weight: []const f32,
    moe_norm_out: []const f32,
    topk_index: []const u32,
    topk_weights: []const f32,
    grad_topk: []const f32,
    grad_moe_in: []f32,
    allocator: Allocator,
) !void {
    const E = sh.num_experts;
    const K = sh.top_k;
    const H = sh.hidden;
    const tokens = moe_norm_out.len / H;
    if (topk_index.len != tokens * K or topk_weights.len != tokens * K or grad_topk.len != tokens * K) {
        return error.InvalidShape;
    }
    const logits = try allocator.alloc(f32, K);
    defer allocator.free(logits);
    const scores = try allocator.alloc(f32, K);
    defer allocator.free(scores);
    const dscores = try allocator.alloc(f32, K);
    defer allocator.free(dscores);
    const scale: f64 = @floatCast(cfg.routed_scaling_factor);

    for (0..tokens) |t| {
        const xr = moe_norm_out[t * H ..][0..H];
        for (0..K) |slot| {
            const e: usize = topk_index[t * K + slot];
            if (e >= E) return error.InvalidExpertIndex;
            const wr = router_weight[e * H ..][0..H];
            var acc: f64 = 0.0;
            for (0..H) |c| acc += @as(f64, @floatCast(xr[c])) * @as(f64, @floatCast(wr[c]));
            logits[slot] = @floatCast(acc);
            scores[slot] = routerScore(cfg, logits[slot]);
        }
        if (cfg.norm_topk_prob) {
            var sum_scores: f64 = 0.0;
            var sum_gw: f64 = 0.0;
            for (0..K) |slot| {
                sum_scores += @as(f64, @floatCast(scores[slot]));
                sum_gw += @as(f64, @floatCast(grad_topk[t * K + slot])) *
                    @as(f64, @floatCast(topk_weights[t * K + slot]));
            }
            const denom: f64 = if (sum_scores > 0.0) sum_scores else 1.0;
            for (0..K) |slot| {
                const g: f64 = @floatCast(grad_topk[t * K + slot]);
                dscores[slot] = @floatCast((scale * g - sum_gw) / denom);
            }
        } else {
            for (0..K) |slot| {
                const g: f64 = @floatCast(grad_topk[t * K + slot]);
                dscores[slot] = @floatCast(scale * g);
            }
        }
        for (0..K) |slot| {
            const e: usize = topk_index[t * K + slot];
            const dlogit: f64 = @as(f64, @floatCast(dscores[slot])) *
                @as(f64, @floatCast(routerScoreDeriv(cfg, logits[slot])));
            if (dlogit == 0.0) continue;
            const wr = router_weight[e * H ..][0..H];
            const g_row = grad_moe_in[t * H ..][0..H];
            for (0..H) |c| {
                g_row[c] = @floatCast(@as(f64, @floatCast(g_row[c])) + dlogit * @as(f64, @floatCast(wr[c])));
            }
        }
    }
}

fn siluF32(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

fn siluGradF32(x: f32) f32 {
    const s: f32 = 1.0 / (1.0 + @exp(-x));
    return s * (1.0 + x * (1.0 - s));
}

fn clampedSwiGluFwd(gate: f32, up: f32, limit: f32) f32 {
    const g = @min(gate, limit);
    const u = qad.clampF32(up, -limit, limit);
    return siluF32(g) * u;
}

fn clampedSwiGluBwd(gate: f32, up: f32, limit: f32, grad_out: f32, dgate: *f32, dup: *f32) void {
    const g = @min(gate, limit);
    const u = qad.clampF32(up, -limit, limit);
    const mask_g: f32 = if (gate <= limit) 1.0 else 0.0;
    const mask_u: f32 = if (up >= -limit and up <= limit) 1.0 else 0.0;
    dgate.* = grad_out * mask_g * siluGradF32(g) * u;
    dup.* = grad_out * mask_u * siluF32(g);
}

pub const SparseAttentionCache = struct {
    allocator: Allocator,
    q_rope: ?ops.RopeCache = null,
    kv_rope: ?ops.RopeCache = null,
    compressor: ?ops.CompressorForward = null,
    compressor_rope: ?ops.RopeCache = null,
    sparse: ?ops.SparseMlaForward = null,
    /// Inverse output RoPE applied after the sparse backends that return
    /// still-rotated heads (`_o_proj` contract in vLLM DSV4.1).
    attn_out_rope: ?ops.RopeCache = null,
    compress_groups: usize = 0,
    compress_ratio: usize = 0,
    topk: usize = 0,

    pub fn deinit(self: *SparseAttentionCache) void {
        if (self.q_rope) |*c| c.deinit();
        if (self.kv_rope) |*c| c.deinit();
        if (self.compressor) |*c| c.deinit();
        if (self.compressor_rope) |*c| c.deinit();
        if (self.sparse) |*s| s.deinit();
        if (self.attn_out_rope) |*c| c.deinit();
        self.* = undefined;
    }
};

pub const AttentionCache = struct {
    allocator: Allocator,
    tokens: usize,
    input_norm: ?RmsNormCache = null,
    q_norm: ?RmsNormCache = null,
    kv_norm: ?RmsNormCache = null,
    q_a: ?qad.QadForwardResult = null,
    q_b: ?qad.QadForwardResult = null,
    kv_a: ?qad.QadForwardResult = null,
    kv_b: ?qad.QadForwardResult = null,
    o_a: ?[]?qad.QadForwardResult = null,
    o_b: ?qad.QadForwardResult = null,
    rope_table: ?RopeTable = null,
    sdpa: ?SdpaCache = null,
    sparse: ?SparseAttentionCache = null,

    pub fn deinit(self: *AttentionCache) void {
        if (self.input_norm) |*c| c.deinit();
        if (self.q_norm) |*c| c.deinit();
        if (self.kv_norm) |*c| c.deinit();
        if (self.q_a) |*r| r.deinit();
        if (self.q_b) |*r| r.deinit();
        if (self.kv_a) |*r| r.deinit();
        if (self.kv_b) |*r| r.deinit();
        if (self.o_a) |arr| {
            for (arr) |*opt| {
                if (opt.*) |*r| r.deinit();
            }
            self.allocator.free(arr);
        }
        if (self.o_b) |*r| r.deinit();
        if (self.rope_table) |*t| t.deinit();
        if (self.sdpa) |*s| s.deinit();
        if (self.sparse) |*s| s.deinit();
        self.* = undefined;
    }
};

pub const AttentionSubstepGrad = struct {
    allocator: Allocator,
    out: []f32,
    cache: AttentionCache,

    pub fn deinit(self: *AttentionSubstepGrad) void {
        self.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const FfnCache = struct {
    allocator: Allocator,
    tokens: usize,
    post_norm: ?RmsNormCache = null,
    shared_gate: ?qad.QadForwardResult = null,
    shared_up: ?qad.QadForwardResult = null,
    shared_down: ?qad.QadForwardResult = null,
    batched: ?qad.BatchedForwardResult = null,
    topk_index: ?[]u32 = null,
    topk_weights: ?[]f32 = null,
    moe_norm_out: ?[]f32 = null,

    pub fn deinit(self: *FfnCache) void {
        if (self.post_norm) |*c| c.deinit();
        if (self.shared_gate) |*r| r.deinit();
        if (self.shared_up) |*r| r.deinit();
        if (self.shared_down) |*r| r.deinit();
        if (self.batched) |*r| r.deinit();
        if (self.topk_index) |s| self.allocator.free(s);
        if (self.topk_weights) |s| self.allocator.free(s);
        if (self.moe_norm_out) |s| self.allocator.free(s);
        self.* = undefined;
    }
};

pub const FfnSubstepGrad = struct {
    allocator: Allocator,
    out: []f32,
    cache: FfnCache,

    pub fn deinit(self: *FfnSubstepGrad) void {
        self.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const MhcLayerCache = struct {
    allocator: Allocator,
    attn_pre: ?ops.MhcPreForward = null,
    attn_post: ?ops.MhcPostForward = null,
    ffn_pre: ?ops.MhcPreForward = null,
    ffn_post: ?ops.MhcPostForward = null,
    /// Collapse of `attn_post` streams with `attn_pre.pre_mix` (the FFN
    /// input in the DSV4.1 delayed mHC seam).
    ffn_input_collapse: ?ops.MhcCollapseForward = null,
    /// Final stream collapse of `ffn_post` with `ffn_pre.pre_mix`.
    collapse: ?ops.MhcCollapseForward = null,

    pub fn deinit(self: *MhcLayerCache) void {
        if (self.attn_pre) |*v| v.deinit();
        if (self.attn_post) |*v| v.deinit();
        if (self.ffn_pre) |*v| v.deinit();
        if (self.ffn_post) |*v| v.deinit();
        if (self.ffn_input_collapse) |*v| v.deinit();
        if (self.collapse) |*v| v.deinit();
        self.* = undefined;
    }
};

pub const ForwardCache = struct {
    allocator: Allocator,
    tokens: usize,
    attn: ?AttentionSubstepGrad = null,
    ffn: ?FfnSubstepGrad = null,
    mhc: ?MhcLayerCache = null,

    pub fn deinit(self: *ForwardCache) void {
        if (self.attn) |*a| a.deinit();
        if (self.ffn) |*f| f.deinit();
        if (self.mhc) |*m| m.deinit();
        self.* = undefined;
    }
};

pub const ForwardResult = struct {
    allocator: Allocator,
    out: []f32,
    cache: ForwardCache,

    pub fn deinit(self: *ForwardResult) void {
        self.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

/// Scale `indexer.weights_proj` by `head_dim^-0.5 * num_heads^-0.5`, the
/// factor vLLM folds into the lightning-indexer per-head weights.
fn scaledIndexerWeightsProj(
    allocator: Allocator,
    weights_proj: []const f32,
    num_heads: usize,
    head_dim: usize,
) ![]f32 {
    if (weights_proj.len == 0 or num_heads == 0 or head_dim == 0) return error.InvalidShape;
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(num_heads * head_dim))));
    const out = try allocator.alloc(f32, weights_proj.len);
    errdefer allocator.free(out);
    for (weights_proj, out) |w, *dst| dst.* = w * scale;
    return out;
}

fn validateSparseParams(cfg: Config, prod_opt: ?ProductionParams) !SparseParams {
    if (!cfg.usesSparseMla()) return error.InvalidConfig;
    const prod = prod_opt orelse return error.MissingProductionParams;
    const sp = prod.sparse orelse return error.MissingProductionParams;
    const D = cfg.qkDim();
    if (sp.sink.len != cfg.num_heads) return error.InvalidProductionParams;
    if (cfg.compress_ratio > 0) {
        if (cfg.is_kv_source) {
            const comp = sp.compressor orelse return error.MissingProductionParams;
            const gate_ok = if (cfg.compress_ratio == 1)
                (comp.wgate.len == 0 or comp.wgate.len == D * cfg.hidden_size)
            else
                comp.wgate.len == D * cfg.hidden_size;
            if (comp.wkv.len != D * cfg.hidden_size or !gate_ok or
                comp.norm.len != D) return error.InvalidProductionParams;
        }
        if (cfg.indexer_topk > 0 and (cfg.is_kv_source or cfg.is_index_source)) {
            const ix = sp.indexer orelse return error.MissingProductionParams;
            const ih = cfg.indexer_num_heads;
            const id = cfg.indexer_head_dim;
            if (cfg.is_index_source) {
                if (ix.wq.len != ih * id * cfg.q_lora_rank or
                    ix.weights_proj.len != ih * cfg.hidden_size) return error.InvalidProductionParams;
            }
            if (cfg.is_kv_source) {
                if (ix.wk.len != id * D or ix.k_norm.len != id) return error.InvalidProductionParams;
            }
        }
    }
    return sp;
}

/// Accumulate the residual gradient contribution of `mhcPreForward`'s
/// `pre_mix` output (used by the delayed DSV4.1 seam: `attn_pre` collapses
/// the FFN input, `ffn_pre` collapses the final layer output). The ops
/// `mhcPreBackward` only differentiates `layer_input = pre_mix * residual`,
/// so the extra collapse consumer is folded here with the same pre-gate math.
fn addMhcPreMixGrad(
    allocator: Allocator,
    cache: *const ops.MhcPreCache,
    grad_pre_mix: []const f32,
    grad_residual: []f32,
) !void {
    const opts = cache.opts;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    const n = hc * D;
    if (grad_pre_mix.len != T * hc or grad_residual.len != T * n) return error.InvalidShape;
    const dx = try allocator.alloc(f64, n);
    defer allocator.free(dx);
    const n_f: f64 = @floatFromInt(n);
    const rms_eps: f64 = @floatCast(opts.rms_eps);
    const s0: f64 = @floatCast(cache.hc_scale[0]);
    for (0..T) |t| {
        const x = cache.residual[t * n ..][0..n];
        var sq: f64 = 0.0;
        for (x) |v| {
            const vf: f64 = @floatCast(v);
            sq += vf * vf;
        }
        const inv_rms = 1.0 / @sqrt(sq / n_f + rms_eps);
        @memset(dx, 0.0);
        var d_inv_rms: f64 = 0.0;
        for (0..hc) |h| {
            const gp: f64 = @floatCast(grad_pre_mix[t * hc + h]);
            if (gp == 0.0) continue;
            const frow = cache.fn_mat[h * n ..][0..n];
            var raw_dot: f64 = 0.0;
            for (x, frow) |xv, fv| {
                raw_dot += @as(f64, @floatCast(xv)) * @as(f64, @floatCast(fv));
            }
            const mix = raw_dot * inv_rms * s0 + @as(f64, @floatCast(cache.hc_base[h]));
            const sig = 1.0 / (1.0 + @exp(-mix));
            const dm = gp * sig * (1.0 - sig);
            const draw = dm * s0 * inv_rms;
            for (0..n) |k| {
                dx[k] += draw * @as(f64, @floatCast(frow[k]));
            }
            d_inv_rms += dm * s0 * raw_dot;
        }
        const inv_coeff = -d_inv_rms * inv_rms * inv_rms * inv_rms / n_f;
        for (0..n) |k| {
            const xf: f64 = @floatCast(x[k]);
            grad_residual[t * n + k] = @floatCast(
                @as(f64, @floatCast(grad_residual[t * n + k])) + dx[k] + inv_coeff * xf,
            );
        }
    }
}

fn validateMhcParams(cfg: Config, prod_opt: ?ProductionParams) !MhcParams {
    if (!cfg.usesMhc()) return error.InvalidConfig;
    const prod = prod_opt orelse return error.MissingProductionParams;
    const mhc = prod.mhc orelse return error.MissingProductionParams;
    const mix = (2 + cfg.hc_mult) * cfg.hc_mult;
    const n = cfg.hc_mult * cfg.hidden_size;
    if (mhc.attn_fn.len != mix * n or mhc.attn_base.len != mix or
        mhc.ffn_fn.len != mix * n or mhc.ffn_base.len != mix) return error.InvalidProductionParams;
    return mhc;
}

pub const Layer = struct {
    allocator: Allocator,
    cfg: Config,
    shape: Shape,
    input_norm: []f32,
    post_norm: []f32,
    q_norm: []f32,
    kv_norm: []f32,
    router_weight: []f32,
    router_bias: []f32,
    q_a: qad.QadLinear,
    q_b: qad.QadLinear,
    kv_a: qad.QadLinear,
    kv_b: qad.QadLinear,
    o_a: []qad.QadLinear,
    o_b: qad.QadLinear,
    shared_gate: qad.QadLinear,
    shared_up: qad.QadLinear,
    shared_down: qad.QadLinear,
    expert_qads: []qad.QadLinear,
    batched: qad.BatchedExpertsV6,
    /// Optional dense production weights (mHC/compressor/indexer/sink). The
    /// model runner applies mHC externally around the attention/FFN substeps;
    /// synthetic QAD layers populate this from `initProductionParams`.
    production: ?ProductionParams = null,

    pub fn initSynthetic(allocator: Allocator, cfg: Config, seed: u32) !Layer {
        try cfg.validate();
        const sh = Shape.fromConfig(cfg);

        const input_norm = try allocNormWeight(allocator, sh.hidden, seed +% 0x101);
        errdefer allocator.free(input_norm);
        const post_norm = try allocNormWeight(allocator, sh.hidden, seed +% 0x102);
        errdefer allocator.free(post_norm);
        const q_norm = try allocNormWeight(allocator, sh.q_lora, seed +% 0x103);
        errdefer allocator.free(q_norm);
        const kv_norm = try allocNormWeight(allocator, sh.kv_lora, seed +% 0x104);
        errdefer allocator.free(kv_norm);
        const router_weight = try allocRouterWeight(allocator, sh.num_experts, sh.hidden, seed +% 0x200);
        errdefer allocator.free(router_weight);
        const router_bias = try allocator.alloc(f32, sh.num_experts);
        errdefer allocator.free(router_bias);
        @memset(router_bias, 0.0);

        var q_a = try initSynthQadLinear(allocator, cfg, sh.q_lora, sh.pad_hidden, CID_PLAIN8, seed +% 0x11, false);
        errdefer q_a.deinit();
        var q_b = try initSynthQadLinear(allocator, cfg, sh.q_proj_rows, sh.pad_q_lora, CID_P3SUM, seed +% 0x12, true);
        errdefer q_b.deinit();
        var kv_a = try initSynthQadLinear(allocator, cfg, sh.kv_a_rows, sh.pad_hidden, CID_PLAIN8, seed +% 0x13, false);
        errdefer kv_a.deinit();
        var kv_b = try initSynthQadLinear(allocator, cfg, sh.kv_b_rows, sh.pad_kv_lora, CID_PLAIN8, seed +% 0x14, false);
        errdefer kv_b.deinit();

        const o_a = try allocator.alloc(qad.QadLinear, sh.o_groups);
        var oa_built: usize = 0;
        errdefer {
            for (0..oa_built) |i| o_a[i].deinit();
            allocator.free(o_a);
        }
        for (0..sh.o_groups) |g| {
            o_a[g] = try initSynthQadLinear(
                allocator,
                cfg,
                sh.group_rank,
                sh.pad_group_in,
                CID_PLAIN8,
                seed +% 0x20 +% @as(u32, @intCast(g)),
                false,
            );
            oa_built = g + 1;
        }
        var o_b = try initSynthQadLinear(allocator, cfg, sh.hidden, sh.pad_o_lora, CID_P3SUM, seed +% 0x15, true);
        errdefer o_b.deinit();

        var shared_gate = try initSynthQadLinear(allocator, cfg, sh.shared_inter, sh.pad_hidden, CID_PLAIN8, seed +% 0x16, false);
        errdefer shared_gate.deinit();
        var shared_up = try initSynthQadLinear(allocator, cfg, sh.shared_inter, sh.pad_hidden, CID_PLAIN8, seed +% 0x17, false);
        errdefer shared_up.deinit();
        var shared_down = try initSynthQadLinear(allocator, cfg, sh.hidden, sh.pad_shared_inter, CID_PLAIN8, seed +% 0x18, false);
        errdefer shared_down.deinit();

        const expert_qads = try allocator.alloc(qad.QadLinear, sh.num_experts * 3);
        var ex_built: usize = 0;
        errdefer {
            for (0..ex_built) |i| expert_qads[i].deinit();
            allocator.free(expert_qads);
        }
        for (0..sh.num_experts) |e| {
            const base_seed = seed +% 0x300 +% @as(u32, @intCast(e)) *% 0x10;
            expert_qads[e * 3 + 0] = try initSynthQadLinear(
                allocator,
                cfg,
                sh.expert_inter,
                sh.expert_h,
                CID_EXPERT,
                base_seed +% 1,
                false,
            );
            ex_built += 1;
            expert_qads[e * 3 + 1] = try initSynthQadLinear(
                allocator,
                cfg,
                sh.expert_inter,
                sh.expert_h,
                CID_EXPERT,
                base_seed +% 2,
                false,
            );
            ex_built += 1;
            expert_qads[e * 3 + 2] = try initSynthQadLinear(
                allocator,
                cfg,
                sh.expert_h,
                sh.expert_inter,
                CID_EXPERT,
                base_seed +% 3,
                false,
            );
            ex_built += 1;
        }
        const expert_projs = try allocator.alloc(qad.ExpertProjSet, sh.num_experts);
        defer allocator.free(expert_projs);
        for (0..sh.num_experts) |e| {
            expert_projs[e] = .{
                .gate = &expert_qads[e * 3 + 0],
                .up = &expert_qads[e * 3 + 1],
                .down = &expert_qads[e * 3 + 2],
            };
        }
        var batched = try qad.BatchedExpertsV6.init(
            allocator,
            expert_projs,
            .{ .clamped_swiglu = cfg.swiglu_limit },
            true,
            true,
        );
        errdefer batched.deinit();
        var production: ?ProductionParams = null;
        errdefer if (production) |*p| p.deinit(allocator);
        if (cfg.usesMhc() or cfg.usesSparseMla()) {
            production = try initProductionParams(allocator, cfg, seed +% 0x777);
        }

        return Layer{
            .allocator = allocator,
            .cfg = cfg,
            .shape = sh,
            .input_norm = input_norm,
            .post_norm = post_norm,
            .q_norm = q_norm,
            .kv_norm = kv_norm,
            .router_weight = router_weight,
            .router_bias = router_bias,
            .q_a = q_a,
            .q_b = q_b,
            .kv_a = kv_a,
            .kv_b = kv_b,
            .o_a = o_a,
            .o_b = o_b,
            .shared_gate = shared_gate,
            .shared_up = shared_up,
            .shared_down = shared_down,
            .expert_qads = expert_qads,
            .batched = batched,
            .production = production,
        };
    }

    pub fn deinit(self: *Layer) void {
        self.allocator.free(self.input_norm);
        self.allocator.free(self.post_norm);
        self.allocator.free(self.q_norm);
        self.allocator.free(self.kv_norm);
        self.allocator.free(self.router_weight);
        self.allocator.free(self.router_bias);
        self.q_a.deinit();
        self.q_b.deinit();
        self.kv_a.deinit();
        self.kv_b.deinit();
        for (self.o_a) |*qm| qm.deinit();
        self.allocator.free(self.o_a);
        self.o_b.deinit();
        self.shared_gate.deinit();
        self.shared_up.deinit();
        self.shared_down.deinit();
        self.batched.deinit();
        for (self.expert_qads) |*qm| qm.deinit();
        self.allocator.free(self.expert_qads);
        if (self.production) |*p| p.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn clampParams(self: *Layer) void {
        self.q_a.clampParams();
        self.q_b.clampParams();
        self.kv_a.clampParams();
        self.kv_b.clampParams();
        for (self.o_a) |*qm| qm.clampParams();
        self.o_b.clampParams();
        self.shared_gate.clampParams();
        self.shared_up.clampParams();
        self.shared_down.clampParams();
        self.batched.clampParams();
        self.batched.syncToWrapped();
    }

    pub fn makeGrads(self: *const Layer, allocator: Allocator, tokens: usize) !LayerGrads {
        return LayerGrads.init(allocator, self, tokens);
    }

    pub fn forwardAttentionNoGrad(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        return self.forwardAttentionNoGradShared(allocator, x, tokens, null, null);
    }

    pub fn forwardAttentionNoGradShared(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
        shared_in: ?SharedAttnWindowIn,
        shared_out: ?*SharedAttnWindowOut,
    ) ![]f32 {
        if (tokens == 0) return error.InvalidShape;
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (x.len != tokens * H) return error.InvalidShape;

        const norm_x = try allocator.alloc(f32, tokens * H);
        defer allocator.free(norm_x);
        rmsNormRows(norm_x, x, self.input_norm, tokens, H, cfg.rms_norm_eps, null);
        const norm_padded = try padRows(allocator, norm_x, tokens, H, self.q_a.cols);
        defer allocator.free(norm_padded);

        const q_a_out = try self.q_a.forwardNoGrad(allocator, norm_padded, tokens);
        defer allocator.free(q_a_out);
        const q_norm_out = try allocator.alloc(f32, tokens * sh.q_lora);
        defer allocator.free(q_norm_out);
        rmsNormRows(q_norm_out, q_a_out, self.q_norm, tokens, sh.q_lora, cfg.rms_norm_eps, null);
        const q_b_padded = try padRows(allocator, q_norm_out, tokens, sh.q_lora, self.q_b.cols);
        defer allocator.free(q_b_padded);
        const q_b_out = try self.q_b.forwardNoGrad(allocator, q_b_padded, tokens);
        defer allocator.free(q_b_out);

        const kv_a_out = try self.kv_a.forwardNoGrad(allocator, norm_padded, tokens);
        defer allocator.free(kv_a_out);

        const attn_values: []f32 = if (cfg.usesSparseMla())
            try forwardSparseMlaAttentionNoGradShared(
                allocator,
                cfg,
                sh,
                self.production,
                self.kv_norm,
                norm_x,
                q_norm_out,
                q_b_out,
                kv_a_out,
                tokens,
                shared_in,
                shared_out,
            )
        else blk: {
            const latent = try allocator.alloc(f32, tokens * sh.kv_lora);
            defer allocator.free(latent);
            const k_rope_in = try allocator.alloc(f32, tokens * sh.qk_rope);
            defer allocator.free(k_rope_in);
            for (0..tokens) |t| {
                const row = kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
                @memcpy(latent[t * sh.kv_lora ..][0..sh.kv_lora], row[0..sh.kv_lora]);
                @memcpy(k_rope_in[t * sh.qk_rope ..][0..sh.qk_rope], row[sh.kv_lora..][0..sh.qk_rope]);
            }
            const kv_norm_out = try allocator.alloc(f32, tokens * sh.kv_lora);
            defer allocator.free(kv_norm_out);
            rmsNormRows(kv_norm_out, latent, self.kv_norm, tokens, sh.kv_lora, cfg.rms_norm_eps, null);

            const kv_b_padded = try padRows(allocator, kv_norm_out, tokens, sh.kv_lora, self.kv_b.cols);
            defer allocator.free(kv_b_padded);
            const kv_b_out = try self.kv_b.forwardNoGrad(allocator, kv_b_padded, tokens);
            defer allocator.free(kv_b_out);

            const scaling = try cfg.ropeScaling();
            var rope_table = try buildRopeTable(
                allocator,
                tokens,
                sh.qk_rope,
                scaling,
                cfg.position_offset,
            );
            defer rope_table.deinit();
            const q_rope_in = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_rope);
            defer allocator.free(q_rope_in);
            for (0..tokens) |t| {
                for (0..sh.num_heads) |h| {
                    const src = q_b_out[t * sh.q_proj_rows + h * sh.qk_dim + sh.qk_nope ..][0..sh.qk_rope];
                    const dst = q_rope_in[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope];
                    @memcpy(dst, src);
                }
            }
            const q_rope_rot = try allocator.alloc(f32, q_rope_in.len);
            defer allocator.free(q_rope_rot);
            ropeForward(&rope_table, q_rope_in, sh.num_heads, q_rope_rot);
            const k_rope_rot = try allocator.alloc(f32, k_rope_in.len);
            defer allocator.free(k_rope_rot);
            ropeForward(&rope_table, k_rope_in, 1, k_rope_rot);

            const q_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_dim);
            defer allocator.free(q_attn);
            const k_attn = try allocator.alloc(f32, q_attn.len);
            defer allocator.free(k_attn);
            const v_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.v_dim);
            defer allocator.free(v_attn);
            for (0..tokens) |t| {
                for (0..sh.num_heads) |h| {
                    const qb = q_b_out[t * sh.q_proj_rows + h * sh.qk_dim ..][0..sh.qk_dim];
                    const qd = q_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                    @memcpy(qd[0..sh.qk_nope], qb[0..sh.qk_nope]);
                    const qr = q_rope_rot[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope];
                    @memcpy(qd[sh.qk_nope..][0..sh.qk_rope], qr);

                    const kvb = kv_b_out[t * sh.kv_b_rows + h * (sh.qk_nope + sh.v_dim) ..][0 .. sh.qk_nope + sh.v_dim];
                    const kd = k_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                    @memcpy(kd[0..sh.qk_nope], kvb[0..sh.qk_nope]);
                    @memcpy(kd[sh.qk_nope..][0..sh.qk_rope], k_rope_rot[t * sh.qk_rope ..][0..sh.qk_rope]);
                    const vd = v_attn[(t * sh.num_heads + h) * sh.v_dim ..][0..sh.v_dim];
                    @memcpy(vd, kvb[sh.qk_nope..][0..sh.v_dim]);
                }
            }
            var sdpa_cache: SdpaCache = undefined;
            const sdpa_out = try sdpaForward(
                allocator,
                q_attn,
                k_attn,
                v_attn,
                tokens,
                sh.num_heads,
                sh.qk_dim,
                sh.v_dim,
                cfg.sliding_window,
                sdpaScaleFor(sh.qk_dim),
                &sdpa_cache,
            );
            sdpa_cache.deinit();
            break :blk sdpa_out;
        };
        defer allocator.free(attn_values);
        return try self.forwardOutputProjectionNoGrad(allocator, attn_values, tokens);
    }

    fn forwardOutputProjectionNoGrad(
        self: *const Layer,
        allocator: Allocator,
        attn_values: []const f32,
        tokens: usize,
    ) ![]f32 {
        const sh = self.shape;
        if (attn_values.len != tokens * sh.num_heads * sh.v_dim) return error.InvalidShape;
        if (self.o_b.rows != sh.hidden) return error.InvalidShape;

        const o_lora_concat = try allocator.alloc(f32, tokens * sh.o_lora);
        defer allocator.free(o_lora_concat);
        @memset(o_lora_concat, 0.0);
        const group_padded = try allocator.alloc(f32, tokens * sh.pad_group_in);
        defer allocator.free(group_padded);
        for (0..sh.o_groups) |g| {
            @memset(group_padded, 0.0);
            for (0..tokens) |t| {
                const src = attn_values[t * sh.num_heads * sh.v_dim + g * sh.group_in ..][0..sh.group_in];
                const dst = group_padded[t * sh.pad_group_in ..][0..sh.pad_group_in];
                @memcpy(dst[0..sh.group_in], src);
            }
            const group_out = try self.o_a[g].forwardNoGrad(allocator, group_padded, tokens);
            defer allocator.free(group_out);
            for (0..tokens) |t| {
                const src = group_out[t * sh.group_rank ..][0..sh.group_rank];
                const dst = o_lora_concat[t * sh.o_lora + g * sh.group_rank ..][0..sh.group_rank];
                @memcpy(dst, src);
            }
        }
        const o_b_padded = try padRows(allocator, o_lora_concat, tokens, sh.o_lora, self.o_b.cols);
        defer allocator.free(o_b_padded);
        return try self.o_b.forwardNoGrad(allocator, o_b_padded, tokens);
    }

    pub fn forwardFfnNoGrad(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        if (tokens == 0) return error.InvalidShape;
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (x.len != tokens * H) return error.InvalidShape;

        const moe_norm_out = try allocator.alloc(f32, tokens * H);
        defer allocator.free(moe_norm_out);
        rmsNormRows(moe_norm_out, x, self.post_norm, tokens, H, cfg.rms_norm_eps, null);
        const moe_padded = try padRows(allocator, moe_norm_out, tokens, H, sh.pad_hidden);
        defer allocator.free(moe_padded);

        const shared_gate_out = try self.shared_gate.forwardNoGrad(allocator, moe_padded, tokens);
        defer allocator.free(shared_gate_out);
        const shared_up_out = try self.shared_up.forwardNoGrad(allocator, moe_padded, tokens);
        defer allocator.free(shared_up_out);
        const shared_h_act = try allocator.alloc(f32, tokens * sh.shared_inter);
        defer allocator.free(shared_h_act);
        for (0..tokens * sh.shared_inter) |i| {
            shared_h_act[i] = clampedSwiGluFwd(
                shared_gate_out[i],
                shared_up_out[i],
                cfg.swiglu_limit,
            );
        }
        const shared_down_padded = try padRows(
            allocator,
            shared_h_act,
            tokens,
            sh.shared_inter,
            self.shared_down.cols,
        );
        defer allocator.free(shared_down_padded);
        const shared_out = try self.shared_down.forwardNoGrad(allocator, shared_down_padded, tokens);
        defer allocator.free(shared_out);

        const router = try computeRouter(
            allocator,
            cfg,
            sh,
            self.router_weight,
            self.router_bias,
            moe_norm_out,
            tokens,
        );
        defer {
            allocator.free(router.index);
            allocator.free(router.weights);
        }
        const routed_out = try self.batched.forwardNoGrad(
            allocator,
            moe_padded,
            tokens,
            router.index,
            router.weights,
            sh.top_k,
        );
        defer allocator.free(routed_out);

        const out = try allocator.alloc(f32, tokens * H);
        if (shared_out.len != tokens * H) {
            allocator.free(out);
            return error.InvalidShape;
        }
        for (0..tokens) |t| {
            for (0..H) |c| {
                out[t * H + c] = shared_out[t * H + c] +
                    routed_out[t * self.batched.h_dim + c];
            }
        }
        return out;
    }

    pub fn forwardAttentionGrad(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) !AttentionSubstepGrad {
        return self.forwardAttentionGradShared(allocator, x, tokens, null, null);
    }

    pub fn forwardAttentionGradShared(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
        shared_in: ?SharedAttnWindowIn,
        shared_out: ?*SharedAttnWindowOut,
    ) !AttentionSubstepGrad {
        if (tokens == 0) return error.InvalidShape;
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (x.len != tokens * H) return error.InvalidShape;
        var cache = AttentionCache{ .allocator = allocator, .tokens = tokens };
        errdefer cache.deinit();

        // Input RMSNorm.
        var input_norm_cache: RmsNormCache = undefined;
        const norm_x = try rmsNormForward(
            allocator,
            x,
            self.input_norm,
            tokens,
            H,
            cfg.rms_norm_eps,
            &input_norm_cache,
        );
        cache.input_norm = input_norm_cache;
        defer allocator.free(norm_x);
        const norm_padded = try padRows(allocator, norm_x, tokens, H, self.q_a.cols);
        defer allocator.free(norm_padded);

        // MLA query path: q_a -> q_norm -> q_b.
        cache.q_a = try self.q_a.forwardGrad(allocator, norm_padded, tokens);
        const q_a_out = cache.q_a.?.out;
        var q_norm_cache: RmsNormCache = undefined;
        const q_norm_out = try rmsNormForward(
            allocator,
            q_a_out,
            self.q_norm,
            tokens,
            sh.q_lora,
            cfg.rms_norm_eps,
            &q_norm_cache,
        );
        cache.q_norm = q_norm_cache;
        defer allocator.free(q_norm_out);
        const q_b_padded = try padRows(allocator, q_norm_out, tokens, sh.q_lora, self.q_b.cols);
        defer allocator.free(q_b_padded);
        cache.q_b = try self.q_b.forwardGrad(allocator, q_b_padded, tokens);
        const q_b_out = cache.q_b.?.out;

        // Shared latent KV path.
        // Sparse V4.1 MLA: kv_a projects the full head_dim latent, kv_norm
        // normalizes all of it, and partial RoPE rotates its tail. Dense
        // legacy MLA keeps the pre-norm latent + separate shared k_rope.
        cache.kv_a = try self.kv_a.forwardGrad(allocator, norm_padded, tokens);
        const kv_a_out = cache.kv_a.?.out;
        const latent: []f32 = if (cfg.usesSparseMla()) &.{} else try allocator.alloc(f32, tokens * sh.kv_lora);
        defer if (latent.len > 0) allocator.free(latent);
        const k_rope_in: []f32 = if (cfg.usesSparseMla()) &.{} else try allocator.alloc(f32, tokens * sh.qk_rope);
        defer if (k_rope_in.len > 0) allocator.free(k_rope_in);
        var kv_norm_out_opt: ?[]f32 = null;
        defer if (kv_norm_out_opt) |s| allocator.free(s);
        if (cfg.usesSparseMla()) {
            const D = sh.qk_dim;
            if (sh.kv_lora != D or sh.kv_a_rows < D) return error.UnsupportedSparseMlaShape;
            const kv_in = try allocator.alloc(f32, tokens * D);
            defer allocator.free(kv_in);
            for (0..tokens) |t| {
                const row = kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
                @memcpy(kv_in[t * D ..][0..D], row[0..D]);
            }
            var kv_norm_cache: RmsNormCache = undefined;
            kv_norm_out_opt = try rmsNormForward(
                allocator,
                kv_in,
                self.kv_norm,
                tokens,
                D,
                cfg.rms_norm_eps,
                &kv_norm_cache,
            );
            cache.kv_norm = kv_norm_cache;
        } else {
            for (0..tokens) |t| {
                const row = kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
                @memcpy(latent[t * sh.kv_lora ..][0..sh.kv_lora], row[0..sh.kv_lora]);
                @memcpy(k_rope_in[t * sh.qk_rope ..][0..sh.qk_rope], row[sh.kv_lora..][0..sh.qk_rope]);
            }
            var kv_norm_cache: RmsNormCache = undefined;
            kv_norm_out_opt = try rmsNormForward(
                allocator,
                latent,
                self.kv_norm,
                tokens,
                sh.kv_lora,
                cfg.rms_norm_eps,
                &kv_norm_cache,
            );
            cache.kv_norm = kv_norm_cache;
        }
        const kv_norm_out = kv_norm_out_opt.?;

        var attn_values: []const f32 = undefined;
        var owned_attn_values: ?[]f32 = null;
        defer if (owned_attn_values) |s| allocator.free(s);
        if (cfg.usesSparseMla()) {
            attn_values = try self.forwardSparseAttention(
                allocator,
                &cache,
                norm_x,
                q_norm_out,
                q_b_out,
                kv_norm_out,
                tokens,
                shared_in,
                shared_out,
            );
        } else {
            const kv_b_padded = try padRows(allocator, kv_norm_out, tokens, sh.kv_lora, self.kv_b.cols);
            defer allocator.free(kv_b_padded);
            cache.kv_b = try self.kv_b.forwardGrad(allocator, kv_b_padded, tokens);
            const kv_b_out = cache.kv_b.?.out;

            // Legacy dense MLA path: half-split partial RoPE + causal SWA.
            const scaling = try cfg.ropeScaling();
            const rope_table = try buildRopeTable(
                allocator,
                tokens,
                sh.qk_rope,
                scaling,
                cfg.position_offset,
            );
            cache.rope_table = rope_table;
            const q_rope_in = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_rope);
            defer allocator.free(q_rope_in);
            for (0..tokens) |t| {
                for (0..sh.num_heads) |h| {
                    const src = q_b_out[t * sh.q_proj_rows + h * sh.qk_dim + sh.qk_nope ..][0..sh.qk_rope];
                    const dst = q_rope_in[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope];
                    @memcpy(dst, src);
                }
            }
            const q_rope_rot = try allocator.alloc(f32, q_rope_in.len);
            defer allocator.free(q_rope_rot);
            ropeForward(&cache.rope_table.?, q_rope_in, sh.num_heads, q_rope_rot);
            const k_rope_rot = try allocator.alloc(f32, k_rope_in.len);
            defer allocator.free(k_rope_rot);
            ropeForward(&cache.rope_table.?, k_rope_in, 1, k_rope_rot);

            const q_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_dim);
            defer allocator.free(q_attn);
            const k_attn = try allocator.alloc(f32, q_attn.len);
            defer allocator.free(k_attn);
            const v_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.v_dim);
            defer allocator.free(v_attn);
            for (0..tokens) |t| {
                for (0..sh.num_heads) |h| {
                    const qb = q_b_out[t * sh.q_proj_rows + h * sh.qk_dim ..][0..sh.qk_dim];
                    const qd = q_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                    @memcpy(qd[0..sh.qk_nope], qb[0..sh.qk_nope]);
                    const qr = q_rope_rot[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope];
                    @memcpy(qd[sh.qk_nope..][0..sh.qk_rope], qr);

                    const kvb = kv_b_out[t * sh.kv_b_rows + h * (sh.qk_nope + sh.v_dim) ..][0 .. sh.qk_nope + sh.v_dim];
                    const kd = k_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                    @memcpy(kd[0..sh.qk_nope], kvb[0..sh.qk_nope]);
                    @memcpy(kd[sh.qk_nope..][0..sh.qk_rope], k_rope_rot[t * sh.qk_rope ..][0..sh.qk_rope]);
                    const vd = v_attn[(t * sh.num_heads + h) * sh.v_dim ..][0..sh.v_dim];
                    @memcpy(vd, kvb[sh.qk_nope..][0..sh.v_dim]);
                }
            }
            var sdpa_cache: SdpaCache = undefined;
            const sdpa_out = try sdpaForward(
                allocator,
                q_attn,
                k_attn,
                v_attn,
                tokens,
                sh.num_heads,
                sh.qk_dim,
                sh.v_dim,
                cfg.sliding_window,
                sdpaScaleFor(sh.qk_dim),
                &sdpa_cache,
            );
            cache.sdpa = sdpa_cache;
            owned_attn_values = sdpa_out;
            attn_values = sdpa_out;
        }

        const out = try allocator.alloc(f32, tokens * H);
        errdefer allocator.free(out);
        try self.forwardOutputProjection(allocator, &cache, attn_values, tokens, out);
        return AttentionSubstepGrad{ .allocator = allocator, .out = out, .cache = cache };
    }

    fn forwardOutputProjection(
        self: *const Layer,
        allocator: Allocator,
        cache: *AttentionCache,
        attn_values: []const f32,
        tokens: usize,
        out: []f32,
    ) !void {
        const sh = self.shape;
        if (out.len != tokens * sh.hidden) return error.InvalidShape;
        if (attn_values.len != tokens * sh.num_heads * sh.v_dim) return error.InvalidShape;
        if (self.o_b.rows != sh.hidden) return error.InvalidShape;

        const o_a_arr = try allocator.alloc(?qad.QadForwardResult, sh.o_groups);
        for (o_a_arr) |*slot| slot.* = null;
        cache.o_a = o_a_arr;
        const o_lora_concat = try allocator.alloc(f32, tokens * sh.o_lora);
        defer allocator.free(o_lora_concat);
        @memset(o_lora_concat, 0.0);
        const group_padded = try allocator.alloc(f32, tokens * sh.pad_group_in);
        defer allocator.free(group_padded);
        for (0..sh.o_groups) |g| {
            @memset(group_padded, 0.0);
            for (0..tokens) |t| {
                const src = attn_values[t * sh.num_heads * sh.v_dim + g * sh.group_in ..][0..sh.group_in];
                const dst = group_padded[t * sh.pad_group_in ..][0..sh.pad_group_in];
                @memcpy(dst[0..sh.group_in], src);
            }
            cache.o_a.?[g] = try self.o_a[g].forwardGrad(allocator, group_padded, tokens);
            for (0..tokens) |t| {
                const src = cache.o_a.?[g].?.out[t * sh.group_rank ..][0..sh.group_rank];
                const dst = o_lora_concat[t * sh.o_lora + g * sh.group_rank ..][0..sh.group_rank];
                @memcpy(dst, src);
            }
        }
        const o_b_padded = try padRows(allocator, o_lora_concat, tokens, sh.o_lora, self.o_b.cols);
        defer allocator.free(o_b_padded);
        cache.o_b = try self.o_b.forwardGrad(allocator, o_b_padded, tokens);
        const ob_out = cache.o_b.?.out;
        if (ob_out.len != out.len) return error.InvalidShape;
        @memcpy(out, ob_out);
    }

    const SparseExtResult = struct {
        allocator: Allocator,
        comp_fwd: ?ops.CompressorForward = null,
        comp_rope_cache: ?ops.RopeCache = null,
        comp_rope_out: ?[]f32 = null,
        topk_owned: ?[]i32 = null,
        kv_ext_slice: []const f32 = &.{},
        topk_slice: []const i32 = &.{},
        ext_rows: usize = 0,
        ratio: usize = 0,
        topk: usize = 0,

        fn deinitAll(self: *SparseExtResult) void {
            if (self.comp_fwd) |*v| v.deinit();
            if (self.comp_rope_cache) |*c| c.deinit();
            if (self.comp_rope_out) |s| self.allocator.free(s);
            if (self.topk_owned) |s| self.allocator.free(s);
            self.* = undefined;
        }

        fn deinitTransientKeepCaches(self: *SparseExtResult) void {
            if (self.comp_rope_out) |s| {
                self.allocator.free(s);
                self.comp_rope_out = null;
            }
            if (self.topk_owned) |s| {
                self.allocator.free(s);
                self.topk_owned = null;
            }
        }
    };

    fn resolveSparseExtAndTopk(
        allocator: Allocator,
        cfg: Config,
        sh: Shape,
        sp: SparseParams,
        scaling: ops.RopeScaling,
        norm_x: []const f32,
        q_norm_out: []const f32,
        tokens: usize,
        shared_in: ?SharedAttnWindowIn,
        shared_out: ?*SharedAttnWindowOut,
    ) !SparseExtResult {
        const H = sh.hidden;
        const D = sh.qk_dim;
        if (shared_out) |sout| sout.* = .{ .allocator = allocator };
        errdefer if (shared_out) |sout| {
            if (sout.compress_kv) |s| allocator.free(s);
            if (sout.index_k) |s| allocator.free(s);
            if (sout.topk_idxs) |s| allocator.free(s);
            sout.* = .{ .allocator = allocator };
        };

        var res = SparseExtResult{ .allocator = allocator };
        errdefer res.deinitAll();
        if (cfg.compress_ratio == 0) return res;

        const ratio: usize = @intCast(cfg.compress_ratio);
        const G = tokens / ratio;
        res.ratio = ratio;
        res.ext_rows = G;

        var k_rope_owned: ?[]f32 = null;
        defer if (k_rope_owned) |s| allocator.free(s);
        var index_k_slice: []const f32 = &.{};

        if (G > 0) {
            if (cfg.is_kv_source) {
                const comp = sp.compressor orelse return error.MissingProductionParams;
                const visible = G * ratio;
                const kv_proj = try sparse_mla.denseLinearForward(
                    allocator,
                    norm_x[0 .. visible * H],
                    comp.wkv,
                    visible,
                    D,
                    H,
                );
                defer allocator.free(kv_proj);
                // Ratio 1 pools single tokens and carries no gate projection
                // in the DeepSeek-V4.1 checkpoint (`has_gate = compress_ratio > 1`).
                var gate_proj_opt: ?[]f32 = null;
                defer if (gate_proj_opt) |s| allocator.free(s);
                if (ratio > 1) {
                    gate_proj_opt = try sparse_mla.denseLinearForward(
                        allocator,
                        norm_x[0 .. visible * H],
                        comp.wgate,
                        visible,
                        D,
                        H,
                    );
                }
                const gate_arg: ?[]const f32 = if (gate_proj_opt) |s| s else null;
                res.comp_fwd = try ops.compressorForward(allocator, kv_proj, gate_arg, comp.norm, .{
                    .groups = G,
                    .ratio = ratio,
                    .head_dim = D,
                    .rms_eps = cfg.rms_norm_eps,
                });
                const comp_positions = try sparse_mla.buildPositions(allocator, G, cfg.position_offset, ratio);
                defer allocator.free(comp_positions);
                const crf = try ops.ropeForward(allocator, res.comp_fwd.?.out, .{
                    .n_heads = 1,
                    .head_dim = D,
                    .rope_dim = sh.qk_rope,
                    .positions = comp_positions,
                    .scaling = scaling,
                });
                res.comp_rope_cache = crf.cache;
                res.comp_rope_out = crf.out;
                res.kv_ext_slice = crf.out;

                if (shared_out) |sout| {
                    sout.compress_kv = try allocator.dupe(f32, res.kv_ext_slice);
                    sout.compress_groups = G;
                }

                if (cfg.indexer_topk > 0) {
                    const ix = sp.indexer orelse return error.MissingProductionParams;
                    k_rope_owned = try sparse_mla.computeIndexerKeys(
                        allocator,
                        res.comp_fwd.?.out,
                        ix.wk,
                        ix.k_norm,
                        .{
                            .tokens = tokens,
                            .num_heads = cfg.indexer_num_heads,
                            .head_dim = cfg.indexer_head_dim,
                            .rope_dim = cfg.indexer_rope_dim,
                            .topk = cfg.indexer_topk,
                            .compressed_rows = G,
                            .compress_ratio = ratio,
                            .hidden_size = H,
                            .compressed_dim = D,
                            .query_dim = sh.q_lora,
                            .rms_eps = cfg.rms_norm_eps,
                            .position_offset = cfg.position_offset,
                            .scaling = scaling,
                        },
                    );
                    index_k_slice = k_rope_owned.?;
                    if (shared_out) |sout| {
                        sout.index_k = try allocator.dupe(f32, index_k_slice);
                    }
                }
            } else {
                const sin = shared_in orelse return error.MissingSharedAttnCache;
                const cached_kv = sin.compress_kv orelse return error.MissingSharedAttnCache;
                if (sin.compress_groups != G or cached_kv.len != G * D) return error.InvalidShape;
                res.kv_ext_slice = cached_kv;
                if (cfg.indexer_topk > 0 and cfg.is_index_source) {
                    const cached_ik = sin.index_k orelse return error.MissingSharedAttnCache;
                    if (cached_ik.len != G * cfg.indexer_head_dim) return error.InvalidShape;
                    index_k_slice = cached_ik;
                }
            }
        }

        if (cfg.indexer_topk > 0) {
            res.topk = cfg.indexer_topk;
            if (cfg.is_index_source) {
                if (G > 0) {
                    const ix = sp.indexer orelse return error.MissingProductionParams;
                    const scaled_wp = try scaledIndexerWeightsProj(
                        allocator,
                        ix.weights_proj,
                        cfg.indexer_num_heads,
                        cfg.indexer_head_dim,
                    );
                    defer allocator.free(scaled_wp);
                    res.topk_owned = try sparse_mla.indexerSelectFromKeys(
                        allocator,
                        q_norm_out,
                        norm_x,
                        index_k_slice,
                        ix.wq,
                        scaled_wp,
                        .{
                            .tokens = tokens,
                            .num_heads = cfg.indexer_num_heads,
                            .head_dim = cfg.indexer_head_dim,
                            .rope_dim = cfg.indexer_rope_dim,
                            .topk = res.topk,
                            .compressed_rows = G,
                            .compress_ratio = ratio,
                            .hidden_size = H,
                            .compressed_dim = D,
                            .query_dim = sh.q_lora,
                            .rms_eps = cfg.rms_norm_eps,
                            .position_offset = cfg.position_offset,
                            .scaling = scaling,
                        },
                    );
                } else {
                    const idx_buf = try allocator.alloc(i32, tokens * res.topk);
                    @memset(idx_buf, -1);
                    res.topk_owned = idx_buf;
                }
                res.topk_slice = res.topk_owned.?;
                if (shared_out) |sout| {
                    sout.topk_idxs = try allocator.dupe(i32, res.topk_slice);
                }
            } else {
                const sin = shared_in orelse return error.MissingSharedAttnCache;
                const cached_topk = sin.topk_idxs orelse return error.MissingSharedAttnCache;
                if (cached_topk.len != tokens * res.topk) return error.InvalidShape;
                res.topk_slice = cached_topk;
            }
        }
        return res;
    }

    fn forwardSparseAttention(
        self: *const Layer,
        allocator: Allocator,
        cache: *AttentionCache,
        norm_x: []const f32,
        q_norm_out: []const f32,
        q_b_out: []const f32,
        kv_norm_out: []const f32,
        tokens: usize,
        shared_in: ?SharedAttnWindowIn,
        shared_out: ?*SharedAttnWindowOut,
    ) ![]const f32 {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        const D = sh.qk_dim;
        if (sh.num_kv_heads != 1 or sh.kv_lora != D or sh.v_dim != D or
            sh.qk_nope + sh.qk_rope != D or sh.q_proj_rows != sh.num_heads * D)
        {
            return error.UnsupportedSparseMlaShape;
        }
        if (norm_x.len != tokens * H) return error.InvalidShape;
        if (q_norm_out.len != tokens * sh.q_lora) return error.InvalidShape;
        if (q_b_out.len != tokens * sh.q_proj_rows) return error.InvalidShape;
        if (kv_norm_out.len != tokens * D) return error.InvalidShape;
        const sp = try validateSparseParams(cfg, self.production);

        const q_raw = try allocator.dupe(f32, q_b_out);
        defer allocator.free(q_raw);
        if (q_raw.len != tokens * sh.num_heads * D) return error.InvalidShape;

        const positions = try sparse_mla.buildPositions(allocator, tokens, cfg.position_offset, 1);
        defer allocator.free(positions);
        const scaling = try cfg.ropeScaling();

        const q_rf = try ops.ropeForward(allocator, q_raw, .{
            .n_heads = sh.num_heads,
            .head_dim = D,
            .rope_dim = sh.qk_rope,
            .positions = positions,
            .scaling = scaling,
        });
        var q_rope_cache: ?ops.RopeCache = q_rf.cache;
        errdefer if (q_rope_cache) |*c| c.deinit();
        defer allocator.free(q_rf.out);

        const kv_rf = try ops.ropeForward(allocator, kv_norm_out, .{
            .n_heads = 1,
            .head_dim = D,
            .rope_dim = sh.qk_rope,
            .positions = positions,
            .scaling = scaling,
        });
        var kv_rope_cache: ?ops.RopeCache = kv_rf.cache;
        errdefer if (kv_rope_cache) |*c| c.deinit();
        defer allocator.free(kv_rf.out);

        var ext = try resolveSparseExtAndTopk(
            allocator,
            cfg,
            sh,
            sp,
            scaling,
            norm_x,
            q_norm_out,
            tokens,
            shared_in,
            shared_out,
        );
        errdefer ext.deinitAll();

        var smf = try ops.sparseMlaForward(
            allocator,
            q_rf.out,
            kv_rf.out,
            ext.kv_ext_slice,
            ext.topk_slice,
            sp.sink,
            .{
                .tokens = tokens,
                .n_heads = sh.num_heads,
                .head_dim = D,
                .window = cfg.sliding_window,
                .topk = ext.topk,
                .ext_rows = ext.ext_rows,
                .compress_ratio = ext.ratio,
                .scale = sdpaScaleFor(D),
            },
        );
        errdefer smf.deinit();
        ext.deinitTransientKeepCaches();
        // bf16 sparse backends return still-rotated heads; the DSV4.1 layer
        // applies the inverse output RoPE before wo_a/wo_b.
        const inv_out = try ops.inverseRopeForward(allocator, smf.out, .{
            .n_heads = sh.num_heads,
            .head_dim = D,
            .rope_dim = sh.qk_rope,
            .positions = positions,
            .scaling = scaling,
        });
        var attn_out_rope_cache: ?ops.RopeCache = inv_out.cache;
        errdefer if (attn_out_rope_cache) |*c| c.deinit();
        allocator.free(smf.out);
        smf.out = inv_out.out;
        var sc = SparseAttentionCache{ .allocator = allocator };
        sc.q_rope = q_rope_cache;
        q_rope_cache = null;
        sc.kv_rope = kv_rope_cache;
        kv_rope_cache = null;
        if (ext.comp_fwd) |cfv| {
            sc.compressor = cfv;
            ext.comp_fwd = null;
        }
        sc.compressor_rope = ext.comp_rope_cache;
        ext.comp_rope_cache = null;
        sc.attn_out_rope = attn_out_rope_cache;
        attn_out_rope_cache = null;
        sc.sparse = smf;
        sc.compress_groups = ext.ext_rows;
        sc.compress_ratio = ext.ratio;
        sc.topk = ext.topk;
        cache.sparse = sc;
        return cache.sparse.?.sparse.?.out;
    }

fn accumulateLinearNoTransposeInPlace(
    lhs: []const f32,
    rhs: []const f32,
    dst: []f32,
    rows: usize,
    cols: usize,
    inner: usize,
) void {
    if (rows == 0 or cols == 0 or inner == 0) return;
    if ((rows *| cols *| inner) >= 65536) {
        const ok = hi4_calib_accel.gemmF32Auto(
            lhs,
            rhs,
            dst,
            rows,
            cols,
            inner,
            .{ .accumulate = true },
        ) catch false;
        if (ok) return;
    }
    const Ctx = struct {
        lhs: []const f32,
        rhs: []const f32,
        dst: []f32,
        cols: usize,
        inner: usize,
        fn run(c: @This(), t0: usize, t1: usize) void {
            const dim_n = c.cols;
            const dim_k = c.inner;
            for (t0..t1) |t| {
                const drow = c.dst[t * dim_n ..][0..dim_n];
                for (0..dim_k) |k| {
                    const lv = c.lhs[t * dim_k + k];
                    if (lv == 0.0) continue;
                    const rrow = c.rhs[k * dim_n ..][0..dim_n];
                    const lvv: @Vector(8, f32) = @splat(lv);
                    var n: usize = 0;
                    while (n + 8 <= dim_n) : (n += 8) {
                        const dv: @Vector(8, f32) = drow[n..][0..8].*;
                        const rv: @Vector(8, f32) = rrow[n..][0..8].*;
                        drow[n..][0..8].* = @mulAdd(@Vector(8, f32), lvv, rv, dv);
                    }
                    while (n < dim_n) : (n += 1) drow[n] += lv * rrow[n];
                }
            }
        }
    };
    qad.runParallelRows(
        rows,
        rows *| cols *| inner,
        Ctx{ .lhs = lhs, .rhs = rhs, .dst = dst, .cols = cols, .inner = inner },
        Ctx.run,
    );
}

    pub fn forwardFfnGrad(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) !FfnSubstepGrad {
        if (tokens == 0) return error.InvalidShape;
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (x.len != tokens * H) return error.InvalidShape;
        var cache = FfnCache{ .allocator = allocator, .tokens = tokens };
        errdefer cache.deinit();

        var post_norm_cache: RmsNormCache = undefined;
        const moe_norm_out = try rmsNormForward(
            allocator,
            x,
            self.post_norm,
            tokens,
            H,
            cfg.rms_norm_eps,
            &post_norm_cache,
        );
        cache.post_norm = post_norm_cache;
        cache.moe_norm_out = moe_norm_out;
        const moe_padded = try padRows(allocator, moe_norm_out, tokens, H, sh.pad_hidden);
        defer allocator.free(moe_padded);

        // Shared dense SwiGLU expert.
        cache.shared_gate = try self.shared_gate.forwardGrad(allocator, moe_padded, tokens);
        cache.shared_up = try self.shared_up.forwardGrad(allocator, moe_padded, tokens);
        const shared_h_act = try allocator.alloc(f32, tokens * sh.shared_inter);
        defer allocator.free(shared_h_act);
        for (0..tokens * sh.shared_inter) |i| {
            shared_h_act[i] = clampedSwiGluFwd(
                cache.shared_gate.?.out[i],
                cache.shared_up.?.out[i],
                cfg.swiglu_limit,
            );
        }
        const shared_down_padded = try padRows(
            allocator,
            shared_h_act,
            tokens,
            sh.shared_inter,
            self.shared_down.cols,
        );
        defer allocator.free(shared_down_padded);
        cache.shared_down = try self.shared_down.forwardGrad(allocator, shared_down_padded, tokens);

        // Router and routed experts.
        const router = try computeRouter(
            allocator,
            cfg,
            sh,
            self.router_weight,
            self.router_bias,
            moe_norm_out,
            tokens,
        );
        cache.topk_index = router.index;
        cache.topk_weights = router.weights;
        cache.batched = try self.batched.forwardWithGrad(
            allocator,
            moe_padded,
            tokens,
            router.index,
            router.weights,
            sh.top_k,
        );

        const out = try allocator.alloc(f32, tokens * H);
        errdefer allocator.free(out);
        const shared_out = cache.shared_down.?.out;
        const routed_out = cache.batched.?.out;
        if (shared_out.len != tokens * H) return error.InvalidShape;
        for (0..tokens) |t| {
            for (0..H) |c| {
                out[t * H + c] = shared_out[t * H + c] +
                    routed_out[t * self.batched.h_dim + c];
            }
        }
        return FfnSubstepGrad{ .allocator = allocator, .out = out, .cache = cache };
    }

    pub fn backwardAttention(
        self: *const Layer,
        fwd: *const AttentionSubstepGrad,
        grads: *LayerGrads,
        grad_out: []const f32,
        grad_x: []f32,
    ) !void {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        const tokens = fwd.cache.tokens;
        if (tokens == 0 or grad_out.len != tokens * H or grad_x.len != tokens * H) return error.InvalidShape;
        if (grads.tokens != tokens) return error.InvalidGradShape;
        const allocator = grads.allocator;
        const cache = &fwd.cache;
        if (cache.o_a == null or cache.o_b == null or cache.q_a == null or cache.q_b == null or
            cache.kv_a == null or cache.q_norm == null or cache.kv_norm == null or
            cache.input_norm == null) return error.MissingForwardCache;

        // Grouped output projection backward o_b -> o_a.
        const grad_attn_flat = try allocator.alloc(f32, tokens * sh.num_heads * sh.v_dim);
        defer allocator.free(grad_attn_flat);
        @memset(grad_attn_flat, 0.0);
        {
            const grad_o_b_x = try allocator.alloc(f32, tokens * self.o_b.cols);
            defer allocator.free(grad_o_b_x);
            var ob_grads = passGrads(&grads.o_b, grad_o_b_x);
            try self.o_b.backward(&cache.o_b.?, grad_out, &ob_grads);
            const grad_o_lora = try allocator.alloc(f32, tokens * sh.o_lora);
            defer allocator.free(grad_o_lora);
            for (0..tokens) |t| {
                @memcpy(
                    grad_o_lora[t * sh.o_lora ..][0..sh.o_lora],
                    grad_o_b_x[t * self.o_b.cols ..][0..sh.o_lora],
                );
            }
            const grad_group_out = try allocator.alloc(f32, tokens * sh.group_rank);
            defer allocator.free(grad_group_out);
            const grad_group_x = try allocator.alloc(f32, tokens * sh.pad_group_in);
            defer allocator.free(grad_group_x);
            for (0..sh.o_groups) |g| {
                for (0..tokens) |t| {
                    @memcpy(
                        grad_group_out[t * sh.group_rank ..][0..sh.group_rank],
                        grad_o_lora[t * sh.o_lora + g * sh.group_rank ..][0..sh.group_rank],
                    );
                }
                var oa_grads = passGrads(&grads.o_a[g], grad_group_x);
                try self.o_a[g].backward(&cache.o_a.?[g].?, grad_group_out, &oa_grads);
                for (0..tokens) |t| {
                    const src = grad_group_x[t * sh.pad_group_in ..][0..sh.group_in];
                    const dst = grad_attn_flat[t * sh.num_heads * sh.v_dim + g * sh.group_in ..][0..sh.group_in];
                    @memcpy(dst, src);
                }
            }
        }

        const grad_input_norm = try allocator.alloc(f32, tokens * H);
        defer allocator.free(grad_input_norm);
        @memset(grad_input_norm, 0.0);

        if (cfg.usesSparseMla()) {
            const sc = if (cache.sparse) |*s| s else return error.MissingForwardCache;
            if (sc.sparse == null or sc.q_rope == null or sc.kv_rope == null or sc.attn_out_rope == null) {
                return error.MissingForwardCache;
            }
            const D = sh.qk_dim;
            if (sh.kv_lora != D or sh.kv_a_rows < D) return error.UnsupportedSparseMlaShape;
            var out_rope_bw = try ops.ropeBackward(allocator, &sc.attn_out_rope.?, grad_attn_flat);
            defer out_rope_bw.deinit();
            var sm_bw = try ops.sparseMlaBackward(allocator, &sc.sparse.?.cache, out_rope_bw.grad_x);
            defer sm_bw.deinit();

            // Query path: inverse RoPE -> q_b -> q_norm -> q_a.
            {
                var q_bw = try ops.ropeBackward(allocator, &sc.q_rope.?, sm_bw.grad_q);
                defer q_bw.deinit();
                if (q_bw.grad_x.len != tokens * sh.q_proj_rows) return error.InvalidShape;
                const grad_q_b_x = try allocator.alloc(f32, tokens * self.q_b.cols);
                defer allocator.free(grad_q_b_x);
                var qb_grads = passGrads(&grads.q_b, grad_q_b_x);
                try self.q_b.backward(&cache.q_b.?, q_bw.grad_x, &qb_grads);
                const grad_q_norm = try allocator.alloc(f32, tokens * sh.q_lora);
                defer allocator.free(grad_q_norm);
                for (0..tokens) |t| {
                    @memcpy(
                        grad_q_norm[t * sh.q_lora ..][0..sh.q_lora],
                        grad_q_b_x[t * self.q_b.cols ..][0..sh.q_lora],
                    );
                }
                const grad_q_a_out = try allocator.alloc(f32, tokens * sh.q_lora);
                defer allocator.free(grad_q_a_out);
                try rmsNormBackward(&cache.q_norm.?, grad_q_norm, grad_q_a_out);
                const grad_q_a_x = try allocator.alloc(f32, tokens * self.q_a.cols);
                defer allocator.free(grad_q_a_x);
                var qa_grads = passGrads(&grads.q_a, grad_q_a_x);
                try self.q_a.backward(&cache.q_a.?, grad_q_a_out, &qa_grads);
                addFirstCols(grad_input_norm, grad_q_a_x, tokens, H, self.q_a.cols, H);
            }

            // Shared latent KV path: inverse RoPE -> kv_norm -> kv_a.
            {
                var kv_bw = try ops.ropeBackward(allocator, &sc.kv_rope.?, sm_bw.grad_kv_swa);
                defer kv_bw.deinit();
                if (kv_bw.grad_x.len != tokens * D) return error.InvalidShape;
                const grad_kv_latent = try allocator.alloc(f32, tokens * sh.kv_lora);
                defer allocator.free(grad_kv_latent);
                try rmsNormBackward(&cache.kv_norm.?, kv_bw.grad_x, grad_kv_latent);
                const grad_kv_a_out = try allocator.alloc(f32, tokens * sh.kv_a_rows);
                defer allocator.free(grad_kv_a_out);
                @memset(grad_kv_a_out, 0.0);
                for (0..tokens) |t| {
                    const row = grad_kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
                    @memcpy(row[0..sh.kv_lora], grad_kv_latent[t * sh.kv_lora ..][0..sh.kv_lora]);
                }
                const grad_kv_a_x = try allocator.alloc(f32, tokens * self.kv_a.cols);
                defer allocator.free(grad_kv_a_x);
                var kva_grads = passGrads(&grads.kv_a, grad_kv_a_x);
                try self.kv_a.backward(&cache.kv_a.?, grad_kv_a_out, &kva_grads);
                addFirstCols(grad_input_norm, grad_kv_a_x, tokens, H, self.kv_a.cols, H);
            }

            // Compressor path: inverse RoPE -> compressor -> dense wkv/wgate.
            // Only `kv_source` layers own compressor weights; consumer and
            // `index_source`-only layers reuse cached compressed KV from the
            // upstream `kv_source`.
            if (cfg.is_kv_source and cfg.compress_ratio > 0 and sc.compress_groups > 0) {
                if (sc.compressor == null or sc.compressor_rope == null) return error.MissingForwardCache;
                const prod = self.production orelse return error.MissingProductionParams;
                const sp = prod.sparse orelse return error.MissingProductionParams;
                const comp = sp.compressor orelse return error.MissingProductionParams;
                var crb = try ops.ropeBackward(allocator, &sc.compressor_rope.?, sm_bw.grad_kv_ext);
                defer crb.deinit();
                var cb = try ops.compressorBackward(allocator, &sc.compressor.?.cache, crb.grad_x);
                defer cb.deinit();
                const ratio = sc.compress_ratio;
                const visible = sc.compress_groups * ratio;
                if (cb.grad_kv.len != visible * D) return error.InvalidShape;
                if (visible > 0) {
                    accumulateLinearNoTransposeInPlace(
                        cb.grad_kv,
                        comp.wkv,
                        grad_input_norm[0 .. visible * H],
                        visible,
                        H,
                        D,
                    );
                    if (cb.grad_gate) |gate_grad| {
                        accumulateLinearNoTransposeInPlace(
                            gate_grad,
                            comp.wgate,
                            grad_input_norm[0 .. visible * H],
                            visible,
                            H,
                            D,
                        );
                    }
                }
            }
        } else {
            // Legacy dense MLA attention backward.
            if (cache.sdpa == null or cache.rope_table == null or cache.kv_b == null) return error.MissingForwardCache;
            const grad_q_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_dim);
            defer allocator.free(grad_q_attn);
            const grad_k_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_dim);
            defer allocator.free(grad_k_attn);
            const grad_v_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.v_dim);
            defer allocator.free(grad_v_attn);
            try sdpaBackward(
                allocator,
                &cache.sdpa.?,
                grad_attn_flat,
                grad_q_attn,
                grad_k_attn,
                grad_v_attn,
            );

            const grad_q_b_out = try allocator.alloc(f32, tokens * sh.q_proj_rows);
            defer allocator.free(grad_q_b_out);
            const grad_kv_b_out = try allocator.alloc(f32, tokens * sh.kv_b_rows);
            defer allocator.free(grad_kv_b_out);
            const grad_q_rope_rot = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_rope);
            defer allocator.free(grad_q_rope_rot);
            const grad_q_rope_pre = try allocator.alloc(f32, grad_q_rope_rot.len);
            defer allocator.free(grad_q_rope_pre);
            const grad_k_rope_rot = try allocator.alloc(f32, tokens * sh.qk_rope);
            defer allocator.free(grad_k_rope_rot);
            @memset(grad_k_rope_rot, 0.0);
            for (0..tokens) |t| {
                for (0..sh.num_heads) |h| {
                    const qk_off = (t * sh.num_heads + h) * sh.qk_dim;
                    const qb_row = t * sh.q_proj_rows + h * sh.qk_dim;
                    @memcpy(
                        grad_q_b_out[qb_row..][0..sh.qk_nope],
                        grad_q_attn[qk_off..][0..sh.qk_nope],
                    );
                    for (0..sh.qk_rope) |i| {
                        grad_q_rope_rot[(t * sh.num_heads + h) * sh.qk_rope + i] =
                            grad_q_attn[qk_off + sh.qk_nope + i];
                    }
                    const vk_off = (t * sh.num_heads + h) * sh.qk_dim;
                    const kvb_row = t * sh.kv_b_rows + h * (sh.qk_nope + sh.v_dim);
                    @memcpy(
                        grad_kv_b_out[kvb_row..][0..sh.qk_nope],
                        grad_k_attn[vk_off..][0..sh.qk_nope],
                    );
                    const v_off = (t * sh.num_heads + h) * sh.v_dim;
                    @memcpy(
                        grad_kv_b_out[kvb_row + sh.qk_nope ..][0..sh.v_dim],
                        grad_v_attn[v_off..][0..sh.v_dim],
                    );
                    for (0..sh.qk_rope) |i| {
                        grad_k_rope_rot[t * sh.qk_rope + i] += grad_k_attn[vk_off + sh.qk_nope + i];
                    }
                }
            }
            const rope_table = &cache.rope_table.?;
            ropeBackward(rope_table, sh.num_heads, grad_q_rope_rot, grad_q_rope_pre);
            const grad_k_rope_pre = try allocator.alloc(f32, grad_k_rope_rot.len);
            defer allocator.free(grad_k_rope_pre);
            ropeBackward(rope_table, 1, grad_k_rope_rot, grad_k_rope_pre);
            for (0..tokens) |t| {
                for (0..sh.num_heads) |h| {
                    const qb_row = t * sh.q_proj_rows + h * sh.qk_dim;
                    @memcpy(
                        grad_q_b_out[qb_row + sh.qk_nope ..][0..sh.qk_rope],
                        grad_q_rope_pre[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope],
                    );
                }
            }

            {
                const grad_q_b_x = try allocator.alloc(f32, tokens * self.q_b.cols);
                defer allocator.free(grad_q_b_x);
                var qb_grads = passGrads(&grads.q_b, grad_q_b_x);
                try self.q_b.backward(&cache.q_b.?, grad_q_b_out, &qb_grads);
                const grad_q_norm = try allocator.alloc(f32, tokens * sh.q_lora);
                defer allocator.free(grad_q_norm);
                for (0..tokens) |t| {
                    @memcpy(
                        grad_q_norm[t * sh.q_lora ..][0..sh.q_lora],
                        grad_q_b_x[t * self.q_b.cols ..][0..sh.q_lora],
                    );
                }
                const grad_q_a_out = try allocator.alloc(f32, tokens * sh.q_lora);
                defer allocator.free(grad_q_a_out);
                try rmsNormBackward(&cache.q_norm.?, grad_q_norm, grad_q_a_out);
                const grad_q_a_x = try allocator.alloc(f32, tokens * self.q_a.cols);
                defer allocator.free(grad_q_a_x);
                var qa_grads = passGrads(&grads.q_a, grad_q_a_x);
                try self.q_a.backward(&cache.q_a.?, grad_q_a_out, &qa_grads);
                addFirstCols(grad_input_norm, grad_q_a_x, tokens, H, self.q_a.cols, H);
            }
            {
                const grad_kv_b_x = try allocator.alloc(f32, tokens * self.kv_b.cols);
                defer allocator.free(grad_kv_b_x);
                var kvb_grads = passGrads(&grads.kv_b, grad_kv_b_x);
                try self.kv_b.backward(&cache.kv_b.?, grad_kv_b_out, &kvb_grads);
                const grad_kv_norm = try allocator.alloc(f32, tokens * sh.kv_lora);
                defer allocator.free(grad_kv_norm);
                for (0..tokens) |t| {
                    @memcpy(
                        grad_kv_norm[t * sh.kv_lora ..][0..sh.kv_lora],
                        grad_kv_b_x[t * self.kv_b.cols ..][0..sh.kv_lora],
                    );
                }
                const grad_kv_latent = try allocator.alloc(f32, tokens * sh.kv_lora);
                defer allocator.free(grad_kv_latent);
                try rmsNormBackward(&cache.kv_norm.?, grad_kv_norm, grad_kv_latent);
                const grad_kv_a_out = try allocator.alloc(f32, tokens * sh.kv_a_rows);
                defer allocator.free(grad_kv_a_out);
                for (0..tokens) |t| {
                    const row = grad_kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
                    @memcpy(row[0..sh.kv_lora], grad_kv_latent[t * sh.kv_lora ..][0..sh.kv_lora]);
                    @memcpy(row[sh.kv_lora..][0..sh.qk_rope], grad_k_rope_pre[t * sh.qk_rope ..][0..sh.qk_rope]);
                }
                const grad_kv_a_x = try allocator.alloc(f32, tokens * self.kv_a.cols);
                defer allocator.free(grad_kv_a_x);
                var kva_grads = passGrads(&grads.kv_a, grad_kv_a_x);
                try self.kv_a.backward(&cache.kv_a.?, grad_kv_a_out, &kva_grads);
                addFirstCols(grad_input_norm, grad_kv_a_x, tokens, H, self.kv_a.cols, H);
            }
        }

        try rmsNormBackward(&cache.input_norm.?, grad_input_norm, grad_x);
    }

    pub fn backwardFfn(
        self: *const Layer,
        fwd: *const FfnSubstepGrad,
        grads: *LayerGrads,
        grad_out: []const f32,
        grad_x: []f32,
    ) !void {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        const tokens = fwd.cache.tokens;
        if (tokens == 0 or grad_out.len != tokens * H or grad_x.len != tokens * H) return error.InvalidShape;
        if (grads.tokens != tokens) return error.InvalidGradShape;
        const allocator = grads.allocator;
        const cache = &fwd.cache;
        if (cache.post_norm == null or cache.shared_gate == null or cache.shared_up == null or
            cache.shared_down == null or cache.batched == null or cache.topk_index == null or
            cache.topk_weights == null or cache.moe_norm_out == null) return error.MissingForwardCache;

        const grad_moe_in = try allocator.alloc(f32, tokens * H);
        defer allocator.free(grad_moe_in);
        @memset(grad_moe_in, 0.0);

        // Shared expert backward.
        {
            const grad_h_pad = try allocator.alloc(f32, tokens * self.shared_down.cols);
            defer allocator.free(grad_h_pad);
            var sd_grads = passGrads(&grads.shared_down, grad_h_pad);
            try self.shared_down.backward(&cache.shared_down.?, grad_out, &sd_grads);

            const grad_gate_act = try allocator.alloc(f32, tokens * sh.shared_inter);
            defer allocator.free(grad_gate_act);
            const grad_up_act = try allocator.alloc(f32, tokens * sh.shared_inter);
            defer allocator.free(grad_up_act);
            for (0..tokens) |t| {
                for (0..sh.shared_inter) |c| {
                    const i = t * sh.shared_inter + c;
                    const gh = grad_h_pad[t * self.shared_down.cols + c];
                    var dg: f32 = 0.0;
                    var du: f32 = 0.0;
                    clampedSwiGluBwd(
                        cache.shared_gate.?.out[i],
                        cache.shared_up.?.out[i],
                        cfg.swiglu_limit,
                        gh,
                        &dg,
                        &du,
                    );
                    grad_gate_act[i] = dg;
                    grad_up_act[i] = du;
                }
            }

            const grad_gate_x = try allocator.alloc(f32, tokens * self.shared_gate.cols);
            defer allocator.free(grad_gate_x);
            var sg_grads = passGrads(&grads.shared_gate, grad_gate_x);
            try self.shared_gate.backward(&cache.shared_gate.?, grad_gate_act, &sg_grads);
            addFirstCols(grad_moe_in, grad_gate_x, tokens, H, self.shared_gate.cols, H);

            const grad_up_x = try allocator.alloc(f32, tokens * self.shared_up.cols);
            defer allocator.free(grad_up_x);
            var su_grads = passGrads(&grads.shared_up, grad_up_x);
            try self.shared_up.backward(&cache.shared_up.?, grad_up_act, &su_grads);
            addFirstCols(grad_moe_in, grad_up_x, tokens, H, self.shared_up.cols, H);
        }

        // Routed expert backward (BatchedExpertsV6).
        {
            const batched = &self.batched;
            const h_dim = batched.h_dim;
            const grad_routed = try allocator.alloc(f32, tokens * h_dim);
            defer allocator.free(grad_routed);
            @memset(grad_routed, 0.0);
            addFirstCols(grad_routed, grad_out, tokens, h_dim, H, H);

            const grad_hidden_batched = try allocator.alloc(f32, tokens * h_dim);
            defer allocator.free(grad_hidden_batched);
            @memset(grad_hidden_batched, 0.0);
            const grad_topk = try allocator.alloc(f32, tokens * sh.top_k);
            defer allocator.free(grad_topk);
            @memset(grad_topk, 0.0);

            var bg = qad.BatchedExpertsGrads{
                .scale_mult_gu = grads.expert_scale_mult_gu,
                .scale_mult_dn = grads.expert_scale_mult_dn,
                .grad_hidden = grad_hidden_batched,
                .grad_topk_w = grad_topk,
            };
            try batched.backward(&cache.batched.?, grad_routed, &bg);
            addFirstCols(grad_moe_in, grad_hidden_batched, tokens, H, h_dim, H);

            try routerBackward(
                cfg,
                sh,
                self.router_weight,
                cache.moe_norm_out.?,
                cache.topk_index.?,
                cache.topk_weights.?,
                grad_topk,
                grad_moe_in,
                allocator,
            );
        }

        // FFN input RMSNorm backward.
        try rmsNormBackward(&cache.post_norm.?, grad_moe_in, grad_x);
    }

    pub fn forwardGrad(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) !ForwardResult {
        return self.forwardGradShared(allocator, x, tokens, null, null);
    }

    pub fn forwardGradShared(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
        shared_in: ?SharedAttnWindowIn,
        shared_out: ?*SharedAttnWindowOut,
    ) !ForwardResult {
        if (tokens == 0) return error.InvalidShape;
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (x.len != tokens * H) return error.InvalidShape;
        var cache = ForwardCache{ .allocator = allocator, .tokens = tokens };
        errdefer cache.deinit();

        if (cfg.usesMhc()) {
            const mhc_params = try validateMhcParams(cfg, self.production);
            const hc = cfg.hc_mult;
            const n = hc * H;
            var mhc = MhcLayerCache{ .allocator = allocator };
            errdefer mhc.deinit();
            const initial = try allocator.alloc(f32, tokens * n);
            defer allocator.free(initial);
            for (0..tokens) |t| {
                for (0..hc) |h| {
                    @memcpy(initial[(t * hc + h) * H ..][0..H], x[t * H ..][0..H]);
                }
            }
            const pre_opts = ops.MhcPreOptions{
                .tokens = tokens,
                .hc_mult = hc,
                .hidden_size = H,
                .rms_eps = cfg.hc_rms_eps,
                .pre_eps = cfg.hc_eps,
                .sinkhorn_eps = cfg.hc_eps,
                .post_mult = cfg.hc_post_alpha,
                .sinkhorn_iters = cfg.hc_sinkhorn_iters,
            };
            const post_opts = ops.MhcPostOptions{
                .tokens = tokens,
                .hc_mult = hc,
                .hidden_size = H,
            };
            // First layer in the DSV4.1 delayed mHC contract: attention
            // reads copy 0 of the broadcast embedding directly, while this
            // pre block supplies attn post/comb and the pre_mix that collapses
            // the residual after attention into the FFN input.
            const attn_pre = try ops.mhcPreForward(
                allocator,
                initial,
                mhc_params.attn_fn,
                mhc_params.attn_scale[0..],
                mhc_params.attn_base,
                pre_opts,
            );
            mhc.attn_pre = attn_pre;
            cache.attn = try self.forwardAttentionGradShared(allocator, x, tokens, shared_in, shared_out);
            const attn_post = try ops.mhcPostForward(
                allocator,
                cache.attn.?.out,
                initial,
                mhc.attn_pre.?.post_mix,
                mhc.attn_pre.?.comb_mix,
                post_opts,
            );
            mhc.attn_post = attn_post;
            const ffn_pre = try ops.mhcPreForward(
                allocator,
                mhc.attn_post.?.out,
                mhc_params.ffn_fn,
                mhc_params.ffn_scale[0..],
                mhc_params.ffn_base,
                pre_opts,
            );
            mhc.ffn_pre = ffn_pre;
            const ffn_input_coll = try ops.mhcCollapseForward(
                allocator,
                mhc.attn_post.?.out,
                mhc.attn_pre.?.cache.pre_mix,
                .{
                    .tokens = tokens,
                    .hc_mult = hc,
                    .hidden_size = H,
                },
            );
            mhc.ffn_input_collapse = ffn_input_coll;
            cache.ffn = try self.forwardFfnGrad(allocator, mhc.ffn_input_collapse.?.out, tokens);
            const ffn_post = try ops.mhcPostForward(
                allocator,
                cache.ffn.?.out,
                mhc.attn_post.?.out,
                mhc.ffn_pre.?.post_mix,
                mhc.ffn_pre.?.comb_mix,
                post_opts,
            );
            mhc.ffn_post = ffn_post;
            const coll = try ops.mhcCollapseForward(
                allocator,
                mhc.ffn_post.?.out,
                mhc.ffn_pre.?.cache.pre_mix,
                .{
                    .tokens = tokens,
                    .hc_mult = hc,
                    .hidden_size = H,
                },
            );
            mhc.collapse = coll;
            const out = try allocator.dupe(f32, mhc.collapse.?.out);
            cache.mhc = mhc;
            return ForwardResult{ .allocator = allocator, .out = out, .cache = cache };
        }

        cache.attn = try self.forwardAttentionGradShared(allocator, x, tokens, shared_in, shared_out);
        const h = try allocator.alloc(f32, tokens * H);
        defer allocator.free(h);
        for (0..tokens * H) |i| h[i] = x[i] + cache.attn.?.out[i];
        cache.ffn = try self.forwardFfnGrad(allocator, h, tokens);
        const out = try allocator.alloc(f32, tokens * H);
        errdefer allocator.free(out);
        for (0..tokens * H) |i| out[i] = h[i] + cache.ffn.?.out[i];
        return ForwardResult{ .allocator = allocator, .out = out, .cache = cache };
    }

    pub fn forwardNoGrad(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        return self.forwardNoGradShared(allocator, x, tokens, null, null);
    }

    pub fn forwardNoGradShared(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
        shared_in: ?SharedAttnWindowIn,
        shared_out: ?*SharedAttnWindowOut,
    ) ![]f32 {
        var fwd = try self.forwardGradShared(allocator, x, tokens, shared_in, shared_out);
        const out = fwd.out;
        fwd.cache.deinit();
        return out;
    }

    pub fn backward(
        self: *const Layer,
        fwd: *const ForwardResult,
        grad_out: []const f32,
        grads: *LayerGrads,
    ) !void {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        const tokens = fwd.cache.tokens;
        if (tokens == 0 or grad_out.len != tokens * H) return error.InvalidShape;
        if (grads.tokens != tokens) return error.InvalidGradShape;
        if (grads.grad_hidden.len != tokens * H) return error.InvalidGradShape;
        const allocator = grads.allocator;
        const cache = &fwd.cache;
        @memset(grads.grad_hidden, 0.0);
        if (cache.attn == null or cache.ffn == null) return error.MissingForwardCache;

        if (cfg.usesMhc()) {
            const mhc = if (cache.mhc) |*m| m else return error.MissingForwardCache;
            if (mhc.attn_pre == null or mhc.attn_post == null or mhc.ffn_pre == null or
                mhc.ffn_post == null or mhc.ffn_input_collapse == null or mhc.collapse == null)
            {
                return error.MissingForwardCache;
            }
            const hc = cfg.hc_mult;
            const n = hc * H;
            const zeros = try allocator.alloc(f32, tokens * H);
            defer allocator.free(zeros);
            @memset(zeros, 0.0);

            var cg = try ops.mhcCollapseBackward(allocator, &mhc.collapse.?.cache, grad_out);
            defer cg.deinit();
            var fpost_bw = try ops.mhcPostBackward(allocator, &mhc.ffn_post.?.cache, cg.grad_residual);
            defer fpost_bw.deinit();
            const grad_ffn_in = try allocator.alloc(f32, tokens * H);
            defer allocator.free(grad_ffn_in);
            try self.backwardFfn(&cache.ffn.?, grads, fpost_bw.grad_x, grad_ffn_in);
            var ffn_in_bw = try ops.mhcCollapseBackward(allocator, &mhc.ffn_input_collapse.?.cache, grad_ffn_in);
            defer ffn_in_bw.deinit();
            var fpre_bw = try ops.mhcPreBackward(allocator, &mhc.ffn_pre.?.cache, .{
                .grad_post = fpost_bw.grad_post,
                .grad_comb = fpost_bw.grad_comb,
                .grad_layer_input = zeros,
            });
            defer fpre_bw.deinit();
            try addMhcPreMixGrad(allocator, &mhc.ffn_pre.?.cache, cg.grad_pre_mix, fpre_bw.grad_residual);

            const grad_res1 = try allocator.alloc(f32, tokens * n);
            defer allocator.free(grad_res1);
            for (0..tokens * n) |i| {
                grad_res1[i] = fpost_bw.grad_residual[i] +
                    ffn_in_bw.grad_residual[i] +
                    fpre_bw.grad_residual[i];
            }

            var apost_bw = try ops.mhcPostBackward(allocator, &mhc.attn_post.?.cache, grad_res1);
            defer apost_bw.deinit();
            const grad_attn_in = try allocator.alloc(f32, tokens * H);
            defer allocator.free(grad_attn_in);
            try self.backwardAttention(&cache.attn.?, grads, apost_bw.grad_x, grad_attn_in);
            var apre_bw = try ops.mhcPreBackward(allocator, &mhc.attn_pre.?.cache, .{
                .grad_post = apost_bw.grad_post,
                .grad_comb = apost_bw.grad_comb,
                .grad_layer_input = zeros,
            });
            defer apre_bw.deinit();
            try addMhcPreMixGrad(allocator, &mhc.attn_pre.?.cache, ffn_in_bw.grad_pre_mix, apre_bw.grad_residual);

            for (0..tokens) |t| {
                for (0..H) |d| {
                    var acc: f64 = @floatCast(grad_attn_in[t * H + d]);
                    for (0..hc) |h| {
                        const idx = (t * hc + h) * H + d;
                        acc += @as(f64, @floatCast(apost_bw.grad_residual[idx])) +
                            @as(f64, @floatCast(apre_bw.grad_residual[idx]));
                    }
                    grads.grad_hidden[t * H + d] = @floatCast(acc);
                }
            }
            return;
        }

        const grad_ffn_in = try allocator.alloc(f32, tokens * H);
        defer allocator.free(grad_ffn_in);
        try self.backwardFfn(&cache.ffn.?, grads, grad_out, grad_ffn_in);
        const grad_h = try allocator.alloc(f32, tokens * H);
        defer allocator.free(grad_h);
        for (0..tokens * H) |i| grad_h[i] = grad_out[i] + grad_ffn_in[i];
        try self.backwardAttention(&cache.attn.?, grads, grad_h, grads.grad_hidden);
        for (0..tokens * H) |i| grads.grad_hidden[i] += grad_h[i];
    }

    pub fn lossAndBackward(
        self: *const Layer,
        allocator: Allocator,
        fwd: *const ForwardResult,
        target: []const f32,
        grads: *LayerGrads,
    ) !f32 {
        if (target.len != fwd.out.len) return error.InvalidShape;
        const loss = try qad.mseLoss(fwd.out, target);
        const grad_out = try allocator.alloc(f32, fwd.out.len);
        defer allocator.free(grad_out);
        try qad.mseLossGrad(fwd.out, target, 1.0, grad_out);
        try self.backward(fwd, grad_out, grads);
        return loss;
    }

    pub fn makeTeacher(self: *const Layer, allocator: Allocator) !TeacherLayer {
        return TeacherLayer.initFromLayer(allocator, self);
    }

    pub fn teacherTarget(
        self: *const Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        var teacher = try TeacherLayer.initFromLayer(allocator, self);
        defer teacher.deinit();
        return teacher.forward(allocator, x, tokens);
    }

    pub const FrozenPrefixSeq = struct {
        moe_norm_out: []f32,
        base_minus_tgt: []f32,
        w_ffn: []f32,
        route_ids: []u32,
        route_weights: []f32,
        shared_frozen: bool,

        pub fn deinit(self: *FrozenPrefixSeq, allocator: Allocator) void {
            allocator.free(self.moe_norm_out);
            allocator.free(self.base_minus_tgt);
            allocator.free(self.w_ffn);
            allocator.free(self.route_ids);
            allocator.free(self.route_weights);
            self.* = undefined;
        }
    };

    pub fn evalFrozenPrefixSeq(
        self: *const Layer,
        allocator: Allocator,
        scratch_alloc: Allocator,
        x: []const f32,
        tokens: usize,
        shared_in: ?SharedAttnWindowIn,
        target: []const f32,
        shared_frozen: bool,
    ) !FrozenPrefixSeq {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (tokens == 0 or x.len != tokens * H or target.len != tokens * H) return error.InvalidShape;

        const attn_out = try self.forwardAttentionNoGradShared(scratch_alloc, x, tokens, shared_in, null);
        const ffn_in = try scratch_alloc.alloc(f32, tokens * H);
        const w_ffn = try allocator.alloc(f32, tokens);
        errdefer allocator.free(w_ffn);
        const base_minus_tgt = try allocator.alloc(f32, tokens * H);
        errdefer allocator.free(base_minus_tgt);

        if (cfg.usesMhc()) {
            const mhc_params = try validateMhcParams(cfg, self.production);
            const hc = cfg.hc_mult;
            const n = hc * H;
            const initial = try scratch_alloc.alloc(f32, tokens * n);
            for (0..tokens) |t| {
                for (0..hc) |h| {
                    @memcpy(initial[(t * hc + h) * H ..][0..H], x[t * H ..][0..H]);
                }
            }
            const pre_opts = ops.MhcPreOptions{
                .tokens = tokens,
                .hc_mult = hc,
                .hidden_size = H,
                .rms_eps = cfg.hc_rms_eps,
                .pre_eps = cfg.hc_eps,
                .sinkhorn_eps = cfg.hc_eps,
                .post_mult = cfg.hc_post_alpha,
                .sinkhorn_iters = cfg.hc_sinkhorn_iters,
            };
            const post_opts = ops.MhcPostOptions{
                .tokens = tokens,
                .hc_mult = hc,
                .hidden_size = H,
            };
            var attn_pre = try ops.mhcPreForward(scratch_alloc, initial, mhc_params.attn_fn, mhc_params.attn_scale[0..], mhc_params.attn_base, pre_opts);
            defer attn_pre.deinit();
            var attn_post = try ops.mhcPostForward(scratch_alloc, attn_out, initial, attn_pre.post_mix, attn_pre.comb_mix, post_opts);
            defer attn_post.deinit();
            var ffn_pre = try ops.mhcPreForward(scratch_alloc, attn_post.out, mhc_params.ffn_fn, mhc_params.ffn_scale[0..], mhc_params.ffn_base, pre_opts);
            defer ffn_pre.deinit();
            var ffn_input_coll = try ops.mhcCollapseForward(scratch_alloc, attn_post.out, attn_pre.cache.pre_mix, .{
                .tokens = tokens,
                .hc_mult = hc,
                .hidden_size = H,
            });
            defer ffn_input_coll.deinit();
            @memcpy(ffn_in, ffn_input_coll.out);

            for (0..tokens) |t| {
                var w_sum: f64 = 0.0;
                for (0..hc) |s| {
                    w_sum += @as(f64, @floatCast(ffn_pre.cache.pre_mix[t * hc + s])) *
                        @as(f64, @floatCast(ffn_pre.post_mix[t * hc + s]));
                }
                w_ffn[t] = @floatCast(w_sum);

                for (0..H) |d| {
                    var b_acc: f64 = 0.0;
                    for (0..hc) |s| {
                        var stream_sum: f64 = 0.0;
                        for (0..hc) |i| {
                            stream_sum += @as(f64, @floatCast(ffn_pre.comb_mix[t * hc * hc + i * hc + s])) *
                                @as(f64, @floatCast(attn_post.out[(t * hc + i) * H + d]));
                        }
                        b_acc += @as(f64, @floatCast(ffn_pre.cache.pre_mix[t * hc + s])) * stream_sum;
                    }
                    base_minus_tgt[t * H + d] = @as(f32, @floatCast(b_acc)) - target[t * H + d];
                }
            }
        } else {
            @memset(w_ffn, 1.0);
            for (0..tokens * H) |i| {
                const v = x[i] + attn_out[i];
                ffn_in[i] = v;
                base_minus_tgt[i] = v - target[i];
            }
        }

        const moe_norm_out = try allocator.alloc(f32, tokens * H);
        errdefer allocator.free(moe_norm_out);
        rmsNormRows(moe_norm_out, ffn_in, self.post_norm, tokens, H, cfg.rms_norm_eps, null);

        const router = try computeRouter(
            scratch_alloc,
            cfg,
            sh,
            self.router_weight,
            self.router_bias,
            moe_norm_out,
            tokens,
        );
        const route_ids = try allocator.dupe(u32, router.index);
        errdefer allocator.free(route_ids);
        const route_weights = try allocator.dupe(f32, router.weights);
        errdefer allocator.free(route_weights);

        if (shared_frozen) {
            const moe_padded = try padRows(scratch_alloc, moe_norm_out, tokens, H, sh.pad_hidden);
            const shared_gate_out = try self.shared_gate.forwardNoGrad(scratch_alloc, moe_padded, tokens);
            const shared_up_out = try self.shared_up.forwardNoGrad(scratch_alloc, moe_padded, tokens);
            const shared_h_act = try scratch_alloc.alloc(f32, tokens * sh.shared_inter);
            for (0..tokens * sh.shared_inter) |i| {
                shared_h_act[i] = clampedSwiGluFwd(shared_gate_out[i], shared_up_out[i], cfg.swiglu_limit);
            }
            const shared_down_padded = try padRows(scratch_alloc, shared_h_act, tokens, sh.shared_inter, self.shared_down.cols);
            const shared_out = try self.shared_down.forwardNoGrad(scratch_alloc, shared_down_padded, tokens);
            for (0..tokens) |t| {
                const wf = w_ffn[t];
                for (0..H) |c| {
                    base_minus_tgt[t * H + c] += wf * shared_out[t * H + c];
                }
            }
        }

        return .{
            .moe_norm_out = moe_norm_out,
            .base_minus_tgt = base_minus_tgt,
            .w_ffn = w_ffn,
            .route_ids = route_ids,
            .route_weights = route_weights,
            .shared_frozen = shared_frozen,
        };
    }

    fn evalFfnOutputsNoGradFrozen(
        self: *const Layer,
        allocator: Allocator,
        moe_padded: []const f32,
        route_ids: []const u32,
        route_weights: []const f32,
        shared_frozen: bool,
        tokens: usize,
    ) ![]f32 {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        const routed_out = try self.batched.forwardNoGrad(allocator, moe_padded, tokens, route_ids, route_weights, sh.top_k);
        const out = try allocator.alloc(f32, tokens * H);
        if (shared_frozen) {
            for (0..tokens) |t| {
                @memcpy(out[t * H ..][0..H], routed_out[t * self.batched.h_dim ..][0..H]);
            }
            return out;
        }
        const shared_gate_out = try self.shared_gate.forwardNoGrad(allocator, moe_padded, tokens);
        const shared_up_out = try self.shared_up.forwardNoGrad(allocator, moe_padded, tokens);
        const shared_h_act = try allocator.alloc(f32, tokens * sh.shared_inter);
        for (0..tokens * sh.shared_inter) |i| {
            shared_h_act[i] = clampedSwiGluFwd(shared_gate_out[i], shared_up_out[i], cfg.swiglu_limit);
        }
        const shared_down_padded = try padRows(allocator, shared_h_act, tokens, sh.shared_inter, self.shared_down.cols);
        const shared_out = try self.shared_down.forwardNoGrad(allocator, shared_down_padded, tokens);
        for (0..tokens) |t| {
            for (0..H) |c| {
                out[t * H + c] = shared_out[t * H + c] + routed_out[t * self.batched.h_dim + c];
            }
        }
        return out;
    }

    pub fn evalMseFfnFrozen(
        self: *const Layer,
        allocator: Allocator,
        moe_norm_out: []const f32,
        route_ids: []const u32,
        route_weights: []const f32,
        w_ffn: []const f32,
        base_minus_tgt: []const f32,
        shared_frozen: bool,
        tokens: usize,
    ) !f32 {
        const sh = self.shape;
        const H = sh.hidden;
        if (tokens == 0 or moe_norm_out.len != tokens * H or base_minus_tgt.len != tokens * H or w_ffn.len != tokens) {
            return error.InvalidShape;
        }
        const moe_padded = try padRows(allocator, moe_norm_out, tokens, H, sh.pad_hidden);
        const ffn_out = try self.evalFfnOutputsNoGradFrozen(allocator, moe_padded, route_ids, route_weights, shared_frozen, tokens);
        var sq_sum: f64 = 0.0;
        for (0..tokens) |t| {
            const wf = w_ffn[t];
            for (0..H) |c| {
                const diff = wf * ffn_out[t * H + c] + base_minus_tgt[t * H + c];
                sq_sum += @as(f64, diff) * @as(f64, diff);
            }
        }
        return @floatCast(sq_sum / @as(f64, @floatFromInt(tokens * H)));
    }

    pub fn lossAndBackwardFfnFrozen(
        self: *const Layer,
        allocator: Allocator,
        moe_norm_out: []const f32,
        route_ids: []const u32,
        route_weights: []const f32,
        w_ffn: []const f32,
        base_minus_tgt: []const f32,
        shared_frozen: bool,
        tokens: usize,
        loss_scale: f32,
        grads: *LayerGrads,
    ) !f32 {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (tokens == 0 or moe_norm_out.len != tokens * H or base_minus_tgt.len != tokens * H or w_ffn.len != tokens) {
            return error.InvalidShape;
        }
        if (grads.tokens != tokens) return error.InvalidGradShape;

        const moe_padded = try padRows(allocator, moe_norm_out, tokens, H, sh.pad_hidden);

        var sh_gate_fwd: ?qad.QadForwardResult = null;
        var sh_up_fwd: ?qad.QadForwardResult = null;
        var sh_down_fwd: ?qad.QadForwardResult = null;
        if (!shared_frozen) {
            sh_gate_fwd = try self.shared_gate.forwardGrad(allocator, moe_padded, tokens);
            sh_up_fwd = try self.shared_up.forwardGrad(allocator, moe_padded, tokens);
            const shared_h_act = try allocator.alloc(f32, tokens * sh.shared_inter);
            for (0..tokens * sh.shared_inter) |i| {
                shared_h_act[i] = clampedSwiGluFwd(sh_gate_fwd.?.out[i], sh_up_fwd.?.out[i], cfg.swiglu_limit);
            }
            const shared_down_padded = try padRows(allocator, shared_h_act, tokens, sh.shared_inter, self.shared_down.cols);
            sh_down_fwd = try self.shared_down.forwardGrad(allocator, shared_down_padded, tokens);
        }

        const batched_fwd = try self.batched.forwardWithGrad(allocator, moe_padded, tokens, route_ids, route_weights, sh.top_k);
        const routed_out = batched_fwd.out;
        const h_dim = self.batched.h_dim;

        const grad_ffn_out = try allocator.alloc(f32, tokens * H);
        const n_total: f32 = @floatFromInt(tokens * H);
        const grad_scale: f32 = (2.0 * loss_scale) / n_total;
        var sq_sum: f64 = 0.0;
        for (0..tokens) |t| {
            const wf = w_ffn[t];
            for (0..H) |c| {
                const ffn_v = if (shared_frozen)
                    routed_out[t * h_dim + c]
                else
                    sh_down_fwd.?.out[t * H + c] + routed_out[t * h_dim + c];
                const diff = wf * ffn_v + base_minus_tgt[t * H + c];
                sq_sum += @as(f64, diff) * @as(f64, diff);
                grad_ffn_out[t * H + c] = wf * grad_scale * diff;
            }
        }

        if (!shared_frozen) {
            const grad_h_pad = try allocator.alloc(f32, tokens * self.shared_down.cols);
            var sd_grads = passGrads(&grads.shared_down, grad_h_pad);
            try self.shared_down.backward(&sh_down_fwd.?, grad_ffn_out, &sd_grads);

            const grad_gate_act = try allocator.alloc(f32, tokens * sh.shared_inter);
            const grad_up_act = try allocator.alloc(f32, tokens * sh.shared_inter);
            for (0..tokens) |t| {
                for (0..sh.shared_inter) |c| {
                    const i = t * sh.shared_inter + c;
                    const gh = grad_h_pad[t * self.shared_down.cols + c];
                    var dg: f32 = 0.0;
                    var du: f32 = 0.0;
                    clampedSwiGluBwd(sh_gate_fwd.?.out[i], sh_up_fwd.?.out[i], cfg.swiglu_limit, gh, &dg, &du);
                    grad_gate_act[i] = dg;
                    grad_up_act[i] = du;
                }
            }
            const grad_gate_x = try allocator.alloc(f32, tokens * self.shared_gate.cols);
            var sg_grads = passGrads(&grads.shared_gate, grad_gate_x);
            try self.shared_gate.backward(&sh_gate_fwd.?, grad_gate_act, &sg_grads);
            const grad_up_x = try allocator.alloc(f32, tokens * self.shared_up.cols);
            var su_grads = passGrads(&grads.shared_up, grad_up_x);
            try self.shared_up.backward(&sh_up_fwd.?, grad_up_act, &su_grads);
        }

        const grad_routed = try allocator.alloc(f32, tokens * h_dim);
        @memset(grad_routed, 0.0);
        addFirstCols(grad_routed, grad_ffn_out, tokens, h_dim, H, H);
        const grad_hidden_batched = try allocator.alloc(f32, tokens * h_dim);
        @memset(grad_hidden_batched, 0.0);
        const grad_topk = try allocator.alloc(f32, tokens * sh.top_k);
        @memset(grad_topk, 0.0);

        var bg = qad.BatchedExpertsGrads{
            .scale_mult_gu = grads.expert_scale_mult_gu,
            .scale_mult_dn = grads.expert_scale_mult_dn,
            .grad_hidden = grad_hidden_batched,
            .grad_topk_w = grad_topk,
        };
        try self.batched.backward(&batched_fwd, grad_routed, &bg);
        return @floatCast(sq_sum / @as(f64, @floatFromInt(tokens * H)));
    }
};

// ---------------------------------------------------------------------------
// Dense full-precision-weight teacher snapshot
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
    is_raw: bool = false,
    weight: []f32,
    row_scale: []f32,

    pub fn initRawOwned(allocator: Allocator, rows: usize, cols: usize, weight: []f32) DenseLinear {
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
            .is_raw = true,
            .weight = weight,
            .row_scale = &.{},
        };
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
        };
    }

    pub fn deinit(self: *DenseLinear) void {
        self.allocator.free(self.weight);
        if (self.row_scale.len > 0) self.allocator.free(self.row_scale);
        self.* = undefined;
    }

    fn forward(
        self: *const DenseLinear,
        allocator: Allocator,
        padded_input: []const f32,
        tokens: usize,
        out: []f32,
    ) !void {
        if (tokens == 0 or padded_input.len != tokens * self.cols or out.len != tokens * self.rows) {
            return error.InvalidShape;
        }
        if (self.is_raw) {
            try sparse_mla.matmulTransposeBAuto(padded_input, self.weight, out, tokens, self.rows, self.cols);
            return;
        }
        const x_rot = try allocator.dupe(f32, padded_input);
        defer allocator.free(x_rot);
        try qad.rotActivationInPlace(
            x_rot,
            tokens,
            self.cols,
            self.col_seed,
            self.col_off,
            @intCast(self.rot_in),
        );
        try sparse_mla.matmulTransposeBAuto(x_rot, self.weight, out, tokens, self.rows, self.cols);
        if (self.outer_svh) {
            if (self.rot_out > 1) {
                try qad.unrotOutputInPlace(
                    out,
                    tokens,
                    self.rows,
                    self.row_seed,
                    self.row_off,
                    @intCast(self.rot_out),
                );
            }
            for (0..tokens) |t| {
                for (0..self.rows) |r| out[t * self.rows + r] *= self.row_scale[r];
            }
        } else {
            for (0..tokens) |t| {
                for (0..self.rows) |r| out[t * self.rows + r] *= self.row_scale[r];
            }
            if (self.rot_out > 1) {
                try qad.unrotOutputInPlace(
                    out,
                    tokens,
                    self.rows,
                    self.row_seed,
                    self.row_off,
                    @intCast(self.rot_out),
                );
            }
        }
    }
};

fn forwardSparseMlaAttentionNoGrad(
    allocator: Allocator,
    cfg: Config,
    sh: Shape,
    production: ?ProductionParams,
    kv_norm: []const f32,
    norm_x: []const f32,
    q_norm_out: []const f32,
    q_b_out: []const f32,
    kv_a_out: []const f32,
    tokens: usize,
) ![]f32 {
    return forwardSparseMlaAttentionNoGradShared(
        allocator,
        cfg,
        sh,
        production,
        kv_norm,
        norm_x,
        q_norm_out,
        q_b_out,
        kv_a_out,
        tokens,
        null,
        null,
    );
}

fn forwardSparseMlaAttentionNoGradShared(
    allocator: Allocator,
    cfg: Config,
    sh: Shape,
    production: ?ProductionParams,
    kv_norm: []const f32,
    norm_x: []const f32,
    q_norm_out: []const f32,
    q_b_out: []const f32,
    kv_a_out: []const f32,
    tokens: usize,
    shared_in: ?SharedAttnWindowIn,
    shared_out: ?*SharedAttnWindowOut,
) ![]f32 {
    const D = sh.qk_dim;
    if (sh.num_kv_heads != 1 or sh.kv_lora != D or sh.kv_a_rows < D or sh.v_dim != D or
        sh.qk_nope + sh.qk_rope != D or sh.q_proj_rows != sh.num_heads * D)
    {
        return error.UnsupportedSparseMlaShape;
    }
    const sp = try validateSparseParams(cfg, production);
    const kv_in = try allocator.alloc(f32, tokens * D);
    defer allocator.free(kv_in);
    for (0..tokens) |t| {
        const row = kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
        @memcpy(kv_in[t * D ..][0..D], row[0..D]);
    }
    const kv_norm_out = try allocator.alloc(f32, tokens * D);
    defer allocator.free(kv_norm_out);
    rmsNormRows(kv_norm_out, kv_in, kv_norm, tokens, D, cfg.rms_norm_eps, null);
    const q_raw = try allocator.dupe(f32, q_b_out);
    defer allocator.free(q_raw);
    const positions = try sparse_mla.buildPositions(allocator, tokens, cfg.position_offset, 1);
    defer allocator.free(positions);
    const scaling = try cfg.ropeScaling();
    var q_rf = try ops.ropeForward(allocator, q_raw, .{
        .n_heads = sh.num_heads,
        .head_dim = D,
        .rope_dim = sh.qk_rope,
        .positions = positions,
        .scaling = scaling,
    });
    defer q_rf.deinit();
    var kv_rf = try ops.ropeForward(allocator, kv_norm_out, .{
        .n_heads = 1,
        .head_dim = D,
        .rope_dim = sh.qk_rope,
        .positions = positions,
        .scaling = scaling,
    });
    defer kv_rf.deinit();

    var ext = try Layer.resolveSparseExtAndTopk(
        allocator,
        cfg,
        sh,
        sp,
        scaling,
        norm_x,
        q_norm_out,
        tokens,
        shared_in,
        shared_out,
    );
    defer ext.deinitAll();

    var smf = try ops.sparseMlaForward(
        allocator,
        q_rf.out,
        kv_rf.out,
        ext.kv_ext_slice,
        ext.topk_slice,
        sp.sink,
        .{
            .tokens = tokens,
            .n_heads = sh.num_heads,
            .head_dim = D,
            .window = cfg.sliding_window,
            .topk = ext.topk,
            .ext_rows = ext.ext_rows,
            .compress_ratio = ext.ratio,
            .scale = sdpaScaleFor(D),
        },
    );
    defer smf.deinit();
    var inv_out = try ops.inverseRopeForward(allocator, smf.out, .{
        .n_heads = sh.num_heads,
        .head_dim = D,
        .rope_dim = sh.qk_rope,
        .positions = positions,
        .scaling = scaling,
    });
    const out = inv_out.out;
    inv_out.cache.deinit();
    return out;
}

pub const TeacherLayer = struct {
    allocator: Allocator,
    cfg: Config,
    shape: Shape,
    input_norm: []f32,
    post_norm: []f32,
    q_norm: []f32,
    kv_norm: []f32,
    router_weight: []f32,
    router_bias: []f32,
    q_a: DenseLinear,
    q_b: DenseLinear,
    kv_a: DenseLinear,
    kv_b: DenseLinear,
    o_a: []DenseLinear,
    o_b: DenseLinear,
    shared_gate: DenseLinear,
    shared_up: DenseLinear,
    shared_down: DenseLinear,
    // Routed expert effective weights copied from BatchedExpertsV6 at snapshot
    // time. w_gu layout: [E, 2*I, H], w_dn layout: [E, H, I].
    expert_w_gu: []f32,
    expert_w_dn: []f32,
    expert_w_gu_alloc: []align(16384) f32 = &.{},
    expert_w_dn_alloc: []align(16384) f32 = &.{},
    metal_w_gu: hi4_calib_accel.MetalWeightBuf = .{},
    metal_w_dn: hi4_calib_accel.MetalWeightBuf = .{},
    expert_eff_gu: []f32,
    expert_eff_dn: []f32,
    expert_num_experts: usize,
    expert_inter: usize,
    expert_h: usize,
    gu_rot_in: u32,
    gu_col_seed: u32,
    gu_col_off: u32,
    dn_rot_in: u32,
    dn_col_seed: u32,
    dn_col_off: u32,
    dn_outer_svh: bool,
    dn_rot_out: u32,
    dn_row_seed: u32,
    dn_row_off: u32,
    is_raw: bool = false,
    production: ?ProductionParams = null,

    pub fn initFromLayer(allocator: Allocator, layer: *const Layer) !TeacherLayer {
        const cfg = layer.cfg;
        const sh = layer.shape;
        const input_norm = try allocator.dupe(f32, layer.input_norm);
        errdefer allocator.free(input_norm);
        const post_norm = try allocator.dupe(f32, layer.post_norm);
        errdefer allocator.free(post_norm);
        const q_norm = try allocator.dupe(f32, layer.q_norm);
        errdefer allocator.free(q_norm);
        const kv_norm = try allocator.dupe(f32, layer.kv_norm);
        errdefer allocator.free(kv_norm);
        const router_weight = try allocator.dupe(f32, layer.router_weight);
        errdefer allocator.free(router_weight);
        const router_bias = try allocator.dupe(f32, layer.router_bias);
        errdefer allocator.free(router_bias);

        var q_a = try DenseLinear.initFromQad(allocator, &layer.q_a);
        errdefer q_a.deinit();
        var q_b = try DenseLinear.initFromQad(allocator, &layer.q_b);
        errdefer q_b.deinit();
        var kv_a = try DenseLinear.initFromQad(allocator, &layer.kv_a);
        errdefer kv_a.deinit();
        var kv_b = try DenseLinear.initFromQad(allocator, &layer.kv_b);
        errdefer kv_b.deinit();
        var o_b = try DenseLinear.initFromQad(allocator, &layer.o_b);
        errdefer o_b.deinit();
        var shared_gate = try DenseLinear.initFromQad(allocator, &layer.shared_gate);
        errdefer shared_gate.deinit();
        var shared_up = try DenseLinear.initFromQad(allocator, &layer.shared_up);
        errdefer shared_up.deinit();
        var shared_down = try DenseLinear.initFromQad(allocator, &layer.shared_down);
        errdefer shared_down.deinit();

        const o_a = try allocator.alloc(DenseLinear, sh.o_groups);
        var oa_built: usize = 0;
        errdefer {
            for (0..oa_built) |i| o_a[i].deinit();
            allocator.free(o_a);
        }
        for (0..sh.o_groups) |g| {
            o_a[g] = try DenseLinear.initFromQad(allocator, &layer.o_a[g]);
            oa_built = g + 1;
        }

        const b = &layer.batched;
        const gu_aligned = std.mem.alignForward(usize, b.w_gu.len, 4096);
        const dn_aligned = std.mem.alignForward(usize, b.w_dn.len, 4096);
        const expert_w_gu_alloc = try allocator.alignedAlloc(f32, .fromByteUnits(16384), gu_aligned);
        errdefer allocator.free(expert_w_gu_alloc);
        const expert_w_gu = expert_w_gu_alloc[0..b.w_gu.len];
        @memcpy(expert_w_gu, b.w_gu);
        const expert_w_dn_alloc = try allocator.alignedAlloc(f32, .fromByteUnits(16384), dn_aligned);
        errdefer allocator.free(expert_w_dn_alloc);
        const expert_w_dn = expert_w_dn_alloc[0..b.w_dn.len];
        @memcpy(expert_w_dn, b.w_dn);
        var metal_w_gu = hi4_calib_accel.MetalWeightBuf.wrapAligned(expert_w_gu_alloc);
        errdefer metal_w_gu.deinit();
        var metal_w_dn = hi4_calib_accel.MetalWeightBuf.wrapAligned(expert_w_dn_alloc);
        errdefer metal_w_dn.deinit();
        const expert_eff_gu = try allocator.alloc(f32, b.rs_gu.len);
        errdefer allocator.free(expert_eff_gu);
        for (b.rs_gu, 0..) |rs, i| {
            const sm: f32 = if (b.plain8_mask_gu[i]) 1.0 else b.scale_mult_gu[i];
            expert_eff_gu[i] = rs * sm;
        }
        const expert_eff_dn = try allocator.alloc(f32, b.rs_dn.len);
        errdefer allocator.free(expert_eff_dn);
        for (b.rs_dn, 0..) |rs, i| {
            const sm: f32 = if (b.plain8_mask_dn[i]) 1.0 else b.scale_mult_dn[i];
            expert_eff_dn[i] = rs * sm;
        }
        var production: ?ProductionParams = null;
        errdefer if (production) |*p| p.deinit(allocator);
        if (layer.production) |prod| {
            production = try cloneProductionParams(allocator, prod);
        }

        return TeacherLayer{
            .allocator = allocator,
            .cfg = cfg,
            .shape = sh,
            .input_norm = input_norm,
            .post_norm = post_norm,
            .q_norm = q_norm,
            .kv_norm = kv_norm,
            .router_weight = router_weight,
            .router_bias = router_bias,
            .q_a = q_a,
            .q_b = q_b,
            .kv_a = kv_a,
            .kv_b = kv_b,
            .o_a = o_a,
            .o_b = o_b,
            .shared_gate = shared_gate,
            .shared_up = shared_up,
            .shared_down = shared_down,
            .expert_w_gu = expert_w_gu,
            .expert_w_dn = expert_w_dn,
            .expert_w_gu_alloc = expert_w_gu_alloc,
            .expert_w_dn_alloc = expert_w_dn_alloc,
            .metal_w_gu = metal_w_gu,
            .metal_w_dn = metal_w_dn,
            .expert_eff_gu = expert_eff_gu,
            .expert_eff_dn = expert_eff_dn,
            .expert_num_experts = b.num_experts,
            .expert_inter = b.inter_dim,
            .expert_h = b.h_dim,
            .gu_rot_in = b.gu_rot_in,
            .gu_col_seed = b.gu_col_seed,
            .gu_col_off = b.gu_col_off,
            .dn_rot_in = b.dn_rot_in,
            .dn_col_seed = b.dn_col_seed,
            .dn_col_off = b.dn_col_off,
            .dn_outer_svh = b.dn_outer_svh,
            .dn_rot_out = b.dn_rot_out,
            .dn_row_seed = b.dn_row_seed,
            .dn_row_off = b.dn_row_off,
            .production = production,
        };
    }

    pub fn deinit(self: *TeacherLayer) void {
        self.allocator.free(self.input_norm);
        self.allocator.free(self.post_norm);
        self.allocator.free(self.q_norm);
        self.allocator.free(self.kv_norm);
        self.allocator.free(self.router_weight);
        self.allocator.free(self.router_bias);
        self.q_a.deinit();
        self.q_b.deinit();
        self.kv_a.deinit();
        self.kv_b.deinit();
        for (self.o_a) |*d| d.deinit();
        self.allocator.free(self.o_a);
        self.o_b.deinit();
        self.shared_gate.deinit();
        self.shared_up.deinit();
        self.shared_down.deinit();
        self.metal_w_gu.deinit();
        self.metal_w_dn.deinit();
        if (self.expert_w_gu_alloc.len != 0) {
            self.allocator.free(self.expert_w_gu_alloc);
        } else {
            self.allocator.free(self.expert_w_gu);
        }
        if (self.expert_w_dn_alloc.len != 0) {
            self.allocator.free(self.expert_w_dn_alloc);
        } else {
            self.allocator.free(self.expert_w_dn);
        }
        if (self.expert_eff_gu.len > 0) self.allocator.free(self.expert_eff_gu);
        if (self.expert_eff_dn.len > 0) self.allocator.free(self.expert_eff_dn);
        if (self.production) |*p| p.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn forward(
        self: *const TeacherLayer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        return self.forwardShared(allocator, x, tokens, null, null);
    }

    pub fn forwardShared(
        self: *const TeacherLayer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
        shared_in: ?SharedAttnWindowIn,
        shared_out: ?*SharedAttnWindowOut,
    ) ![]f32 {
        if (tokens == 0) return error.InvalidShape;
        const cfg = self.cfg;
        const H = self.shape.hidden;
        if (x.len != tokens * H) return error.InvalidShape;
        if (cfg.usesMhc()) {
            const mhc_params = try validateMhcParams(cfg, self.production);
            const hc = cfg.hc_mult;
            const n = hc * H;
            const initial = try allocator.alloc(f32, tokens * n);
            defer allocator.free(initial);
            for (0..tokens) |t| {
                for (0..hc) |h| {
                    @memcpy(initial[(t * hc + h) * H ..][0..H], x[t * H ..][0..H]);
                }
            }
            const pre_opts = ops.MhcPreOptions{
                .tokens = tokens,
                .hc_mult = hc,
                .hidden_size = H,
                .rms_eps = cfg.hc_rms_eps,
                .pre_eps = cfg.hc_eps,
                .sinkhorn_eps = cfg.hc_eps,
                .post_mult = cfg.hc_post_alpha,
                .sinkhorn_iters = cfg.hc_sinkhorn_iters,
            };
            const post_opts = ops.MhcPostOptions{
                .tokens = tokens,
                .hc_mult = hc,
                .hidden_size = H,
            };
            var attn_pre = try ops.mhcPreForward(
                allocator,
                initial,
                mhc_params.attn_fn,
                mhc_params.attn_scale[0..],
                mhc_params.attn_base,
                pre_opts,
            );
            defer attn_pre.deinit();
            // First layer of the delayed mHC contract: attention reads the
            // broadcast embedding's copy 0 directly (`pre_mix=None`).
            const attn_out = try self.forwardAttentionShared(allocator, x, tokens, shared_in, shared_out);
            defer allocator.free(attn_out);
            var attn_post = try ops.mhcPostForward(
                allocator,
                attn_out,
                initial,
                attn_pre.post_mix,
                attn_pre.comb_mix,
                post_opts,
            );
            defer attn_post.deinit();
            var ffn_pre = try ops.mhcPreForward(
                allocator,
                attn_post.out,
                mhc_params.ffn_fn,
                mhc_params.ffn_scale[0..],
                mhc_params.ffn_base,
                pre_opts,
            );
            defer ffn_pre.deinit();
            var ffn_input_coll = try ops.mhcCollapseForward(
                allocator,
                attn_post.out,
                attn_pre.cache.pre_mix,
                .{ .tokens = tokens, .hc_mult = hc, .hidden_size = H },
            );
            defer ffn_input_coll.deinit();
            const ffn_out = try self.forwardFfn(allocator, ffn_input_coll.out, tokens);
            defer allocator.free(ffn_out);
            var ffn_post = try ops.mhcPostForward(
                allocator,
                ffn_out,
                attn_post.out,
                ffn_pre.post_mix,
                ffn_pre.comb_mix,
                post_opts,
            );
            defer ffn_post.deinit();
            var coll = try ops.mhcCollapseForward(
                allocator,
                ffn_post.out,
                ffn_pre.cache.pre_mix,
                .{ .tokens = tokens, .hc_mult = hc, .hidden_size = H },
            );
            defer coll.deinit();
            return allocator.dupe(f32, coll.out);
        }

        const attn_out = try self.forwardAttentionShared(allocator, x, tokens, shared_in, shared_out);
        defer allocator.free(attn_out);
        const h = try allocator.alloc(f32, tokens * H);
        defer allocator.free(h);
        for (0..tokens * H) |i| h[i] = x[i] + attn_out[i];
        const ffn_out = try self.forwardFfn(allocator, h, tokens);
        defer allocator.free(ffn_out);
        const out = try allocator.alloc(f32, tokens * H);
        for (0..tokens * H) |i| out[i] = h[i] + ffn_out[i];
        return out;
    }

    fn forwardOutputProjection(
        self: *const TeacherLayer,
        allocator: Allocator,
        attn_values: []const f32,
        tokens: usize,
    ) ![]f32 {
        const sh = self.shape;
        if (attn_values.len != tokens * sh.num_heads * sh.v_dim) return error.InvalidShape;
        if (self.o_b.rows != sh.hidden) return error.InvalidShape;
        const o_lora_concat = try allocator.alloc(f32, tokens * sh.o_lora);
        defer allocator.free(o_lora_concat);
        @memset(o_lora_concat, 0.0);
        const group_padded = try allocator.alloc(f32, tokens * sh.pad_group_in);
        defer allocator.free(group_padded);
        const group_out = try allocator.alloc(f32, tokens * sh.group_rank);
        defer allocator.free(group_out);
        for (0..sh.o_groups) |g| {
            @memset(group_padded, 0.0);
            for (0..tokens) |t| {
                @memcpy(
                    group_padded[t * sh.pad_group_in ..][0..sh.group_in],
                    attn_values[t * sh.num_heads * sh.v_dim + g * sh.group_in ..][0..sh.group_in],
                );
            }
            try self.o_a[g].forward(allocator, group_padded, tokens, group_out);
            for (0..tokens) |t| {
                @memcpy(
                    o_lora_concat[t * sh.o_lora + g * sh.group_rank ..][0..sh.group_rank],
                    group_out[t * sh.group_rank ..][0..sh.group_rank],
                );
            }
        }
        const o_b_padded = try padRows(allocator, o_lora_concat, tokens, sh.o_lora, self.o_b.cols);
        defer allocator.free(o_b_padded);
        const out = try allocator.alloc(f32, tokens * sh.hidden);
        errdefer allocator.free(out);
        try self.o_b.forward(allocator, o_b_padded, tokens, out);
        return out;
    }

    fn forwardAttention(
        self: *const TeacherLayer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        return self.forwardAttentionShared(allocator, x, tokens, null, null);
    }

    fn forwardAttentionShared(
        self: *const TeacherLayer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
        shared_in: ?SharedAttnWindowIn,
        shared_out: ?*SharedAttnWindowOut,
    ) ![]f32 {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (tokens == 0 or x.len != tokens * H) return error.InvalidShape;

        const norm_x = try allocator.alloc(f32, tokens * H);
        defer allocator.free(norm_x);
        rmsNormRows(norm_x, x, self.input_norm, tokens, H, cfg.rms_norm_eps, null);
        const norm_padded = try padRows(allocator, norm_x, tokens, H, self.q_a.cols);
        defer allocator.free(norm_padded);

        const q_a_out = try allocator.alloc(f32, tokens * sh.q_lora);
        defer allocator.free(q_a_out);
        try self.q_a.forward(allocator, norm_padded, tokens, q_a_out);
        const q_norm_out = try allocator.alloc(f32, tokens * sh.q_lora);
        defer allocator.free(q_norm_out);
        rmsNormRows(q_norm_out, q_a_out, self.q_norm, tokens, sh.q_lora, cfg.rms_norm_eps, null);
        const q_b_padded = try padRows(allocator, q_norm_out, tokens, sh.q_lora, self.q_b.cols);
        defer allocator.free(q_b_padded);
        const q_b_out = try allocator.alloc(f32, tokens * sh.q_proj_rows);
        defer allocator.free(q_b_out);
        try self.q_b.forward(allocator, q_b_padded, tokens, q_b_out);

        const kv_a_out = try allocator.alloc(f32, tokens * sh.kv_a_rows);
        defer allocator.free(kv_a_out);
        try self.kv_a.forward(allocator, norm_padded, tokens, kv_a_out);

        if (cfg.usesSparseMla()) {
            const attn_values = try forwardSparseMlaAttentionNoGradShared(
                allocator,
                cfg,
                sh,
                self.production,
                self.kv_norm,
                norm_x,
                q_norm_out,
                q_b_out,
                kv_a_out,
                tokens,
                shared_in,
                shared_out,
            );
            defer allocator.free(attn_values);
            return try self.forwardOutputProjection(allocator, attn_values, tokens);
        }

        const latent = try allocator.alloc(f32, tokens * sh.kv_lora);
        defer allocator.free(latent);
        const k_rope_in = try allocator.alloc(f32, tokens * sh.qk_rope);
        defer allocator.free(k_rope_in);
        for (0..tokens) |t| {
            const row = kv_a_out[t * sh.kv_a_rows ..][0..sh.kv_a_rows];
            @memcpy(latent[t * sh.kv_lora ..][0..sh.kv_lora], row[0..sh.kv_lora]);
            @memcpy(k_rope_in[t * sh.qk_rope ..][0..sh.qk_rope], row[sh.kv_lora..][0..sh.qk_rope]);
        }
        const kv_norm_out = try allocator.alloc(f32, tokens * sh.kv_lora);
        defer allocator.free(kv_norm_out);
        rmsNormRows(kv_norm_out, latent, self.kv_norm, tokens, sh.kv_lora, cfg.rms_norm_eps, null);

        const kv_b_padded = try padRows(allocator, kv_norm_out, tokens, sh.kv_lora, self.kv_b.cols);
        defer allocator.free(kv_b_padded);
        const kv_b_out = try allocator.alloc(f32, tokens * sh.kv_b_rows);
        defer allocator.free(kv_b_out);
        try self.kv_b.forward(allocator, kv_b_padded, tokens, kv_b_out);

        const scaling = try cfg.ropeScaling();
        var rope_table = try buildRopeTable(
            allocator,
            tokens,
            sh.qk_rope,
            scaling,
            cfg.position_offset,
        );
        defer rope_table.deinit();
        const q_rope_in = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_rope);
        defer allocator.free(q_rope_in);
        for (0..tokens) |t| {
            for (0..sh.num_heads) |h| {
                @memcpy(
                    q_rope_in[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope],
                    q_b_out[t * sh.q_proj_rows + h * sh.qk_dim + sh.qk_nope ..][0..sh.qk_rope],
                );
            }
        }
        const q_rope_rot = try allocator.alloc(f32, q_rope_in.len);
        defer allocator.free(q_rope_rot);
        ropeForward(&rope_table, q_rope_in, sh.num_heads, q_rope_rot);
        const k_rope_rot = try allocator.alloc(f32, k_rope_in.len);
        defer allocator.free(k_rope_rot);
        ropeForward(&rope_table, k_rope_in, 1, k_rope_rot);

        const q_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.qk_dim);
        defer allocator.free(q_attn);
        const k_attn = try allocator.alloc(f32, q_attn.len);
        defer allocator.free(k_attn);
        const v_attn = try allocator.alloc(f32, tokens * sh.num_heads * sh.v_dim);
        defer allocator.free(v_attn);
        for (0..tokens) |t| {
            for (0..sh.num_heads) |h| {
                const qd = q_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                @memcpy(
                    qd[0..sh.qk_nope],
                    q_b_out[t * sh.q_proj_rows + h * sh.qk_dim ..][0..sh.qk_nope],
                );
                @memcpy(
                    qd[sh.qk_nope..][0..sh.qk_rope],
                    q_rope_rot[(t * sh.num_heads + h) * sh.qk_rope ..][0..sh.qk_rope],
                );
                const kvb = kv_b_out[t * sh.kv_b_rows + h * (sh.qk_nope + sh.v_dim) ..][0 .. sh.qk_nope + sh.v_dim];
                const kd = k_attn[(t * sh.num_heads + h) * sh.qk_dim ..][0..sh.qk_dim];
                @memcpy(kd[0..sh.qk_nope], kvb[0..sh.qk_nope]);
                @memcpy(kd[sh.qk_nope..][0..sh.qk_rope], k_rope_rot[t * sh.qk_rope ..][0..sh.qk_rope]);
                @memcpy(
                    v_attn[(t * sh.num_heads + h) * sh.v_dim ..][0..sh.v_dim],
                    kvb[sh.qk_nope..][0..sh.v_dim],
                );
            }
        }
        var sdpa_cache: SdpaCache = undefined;
        const sdpa_out = try sdpaForward(
            allocator,
            q_attn,
            k_attn,
            v_attn,
            tokens,
            sh.num_heads,
            sh.qk_dim,
            sh.v_dim,
            cfg.sliding_window,
            sdpaScaleFor(sh.qk_dim),
            &sdpa_cache,
        );
        defer sdpa_cache.deinit();
        defer allocator.free(sdpa_out);
        return try self.forwardOutputProjection(allocator, sdpa_out, tokens);
    }

    const AssignedSlot = struct {
        tok: u32,
        slot: u16,
        weight: f32,
    };

    const ExpertWorkerCtx = struct {
        teacher: *const TeacherLayer,
        x_src: []const f32,
        counts: []const u32,
        offsets: []const usize,
        assigned: []const AssignedSlot,
        slot_out: []f32,
        max_count: usize,
        next_e: *std.atomic.Value(usize),
        err: ?anyerror = null,

        fn run(ctx: *@This()) void {
            const self = ctx.teacher;
            const sh = self.shape;
            const H = sh.hidden;
            const I = self.expert_inter;
            const EH = self.expert_h;
            const E = self.expert_num_experts;
            const K = sh.top_k;
            const alloc = std.heap.c_allocator;

            const x_e = alloc.alloc(f32, ctx.max_count * EH) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(x_e);
            const gu_e = alloc.alloc(f32, ctx.max_count * 2 * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(gu_e);
            const h_e = alloc.alloc(f32, ctx.max_count * I) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(h_e);
            const dn_e = alloc.alloc(f32, ctx.max_count * H) catch |e| {
                ctx.err = e;
                return;
            };
            defer alloc.free(dn_e);

            while (true) {
                const e = ctx.next_e.fetchAdd(1, .monotonic);
                if (e >= E) break;
                const c: usize = ctx.counts[e];
                if (c == 0) continue;
                const start = ctx.offsets[e];
                const items = ctx.assigned[start..][0..c];

                for (items, 0..) |it, idx| {
                    @memcpy(x_e[idx * EH ..][0..EH], ctx.x_src[@as(usize, it.tok) * EH ..][0..EH]);
                }

                const gu_base = e * 2 * I * EH;
                const w_gu_e = self.expert_w_gu[gu_base..][0 .. 2 * I * EH];
                sparse_mla.matmulTransposeBSimdCpu(x_e[0 .. c * EH], w_gu_e, gu_e[0 .. c * 2 * I], c, 2 * I, EH, false);

                if (self.is_raw) {
                    for (0..c) |idx| {
                        const gp = gu_e[idx * 2 * I ..][0..I];
                        const up = gu_e[idx * 2 * I + I ..][0..I];
                        const hr = h_e[idx * I ..][0..I];
                        for (0..I) |r| hr[r] = clampedSwiGluFwd(gp[r], up[r], self.cfg.swiglu_limit);
                    }
                } else {
                    const eff_g = self.expert_eff_gu[e * 2 * I ..][0..I];
                    const eff_u = self.expert_eff_gu[e * 2 * I + I ..][0..I];
                    for (0..c) |idx| {
                        const gp = gu_e[idx * 2 * I ..][0..I];
                        const up = gu_e[idx * 2 * I + I ..][0..I];
                        const hr = h_e[idx * I ..][0..I];
                        for (0..I) |r| {
                            hr[r] = clampedSwiGluFwd(gp[r] * eff_g[r], up[r] * eff_u[r], self.cfg.swiglu_limit);
                        }
                    }
                    qad.rotActivationInPlace(
                        h_e[0 .. c * I],
                        c,
                        I,
                        self.dn_col_seed,
                        self.dn_col_off,
                        @intCast(self.dn_rot_in),
                    ) catch |err| {
                        ctx.err = err;
                        return;
                    };
                }

                const dn_base = e * EH * I;
                const w_dn_e = self.expert_w_dn[dn_base..][0 .. H * I];
                sparse_mla.matmulTransposeBSimdCpu(h_e[0 .. c * I], w_dn_e, dn_e[0 .. c * H], c, H, I, false);

                if (self.is_raw) {
                    for (items, 0..) |it, idx| {
                        const dst = ctx.slot_out[(@as(usize, it.tok) * K + it.slot) * H ..][0..H];
                        const src = dn_e[idx * H ..][0..H];
                        const wv: @Vector(8, f32) = @splat(it.weight);
                        var r: usize = 0;
                        while (r + 8 <= H) : (r += 8) {
                            const sv: @Vector(8, f32) = src[r..][0..8].*;
                            dst[r..][0..8].* = sv * wv;
                        }
                        while (r < H) : (r += 1) dst[r] = src[r] * it.weight;
                    }
                } else {
                    const eff_d = self.expert_eff_dn[e * EH ..][0..H];
                    for (items, 0..) |it, idx| {
                        const dst = ctx.slot_out[(@as(usize, it.tok) * K + it.slot) * H ..][0..H];
                        const src = dn_e[idx * H ..][0..H];
                        const wv: @Vector(8, f32) = @splat(it.weight);
                        var r: usize = 0;
                        while (r + 8 <= H) : (r += 8) {
                            const sv: @Vector(8, f32) = src[r..][0..8].*;
                            const ev: @Vector(8, f32) = eff_d[r..][0..8].*;
                            dst[r..][0..8].* = sv * ev * wv;
                        }
                        while (r < H) : (r += 1) dst[r] = src[r] * eff_d[r] * it.weight;
                    }
                }
            }
        }
    };

    pub fn forwardWindowBatch(
        self: *const TeacherLayer,
        allocator: Allocator,
        xs: []const f32,
        batch: usize,
        seq_len: usize,
        outs: []f32,
    ) !void {
        return self.forwardWindowBatchShared(allocator, xs, batch, seq_len, outs, null, null);
    }

    pub fn forwardWindowBatchShared(
        self: *const TeacherLayer,
        allocator: Allocator,
        xs: []const f32,
        batch: usize,
        seq_len: usize,
        outs: []f32,
        shared_ins: ?[]const SharedAttnWindowIn,
        shared_outs: ?[]SharedAttnWindowOut,
    ) !void {
        const H = self.shape.hidden;
        if (batch == 0 or seq_len == 0 or xs.len != batch * seq_len * H or outs.len != batch * seq_len * H) {
            return error.InvalidShape;
        }
        if (shared_ins) |s| if (s.len != batch) return error.InvalidShape;
        if (shared_outs) |s| if (s.len != batch) return error.InvalidShape;
        if (batch == 1) {
            const sin: ?SharedAttnWindowIn = if (shared_ins) |s| s[0] else null;
            const sout: ?*SharedAttnWindowOut = if (shared_outs) |s| &s[0] else null;
            const single = try self.forwardShared(allocator, xs, seq_len, sin, sout);
            defer allocator.free(single);
            @memcpy(outs, single);
            return;
        }
        const cfg = self.cfg;
        if (!cfg.usesMhc()) {
            const hs = try allocator.alloc(f32, batch * seq_len * H);
            defer allocator.free(hs);
            for (0..batch) |wi| {
                const xw = xs[wi * seq_len * H ..][0 .. seq_len * H];
                const hw = hs[wi * seq_len * H ..][0 .. seq_len * H];
                const sin: ?SharedAttnWindowIn = if (shared_ins) |s| s[wi] else null;
                const sout: ?*SharedAttnWindowOut = if (shared_outs) |s| &s[wi] else null;
                const attn_out = try self.forwardAttentionShared(allocator, xw, seq_len, sin, sout);
                defer allocator.free(attn_out);
                for (0..seq_len * H) |i| hw[i] = xw[i] + attn_out[i];
            }
            const ffn_all = try self.forwardFfn(allocator, hs, batch * seq_len);
            defer allocator.free(ffn_all);
            for (0..batch * seq_len * H) |i| outs[i] = hs[i] + ffn_all[i];
            return;
        }

        const mhc_params = try validateMhcParams(cfg, self.production);
        const hc = cfg.hc_mult;
        const n = hc * H;
        const pre_opts = ops.MhcPreOptions{
            .tokens = seq_len,
            .hc_mult = hc,
            .hidden_size = H,
            .rms_eps = cfg.hc_rms_eps,
            .pre_eps = cfg.hc_eps,
            .sinkhorn_eps = cfg.hc_eps,
            .post_mult = cfg.hc_post_alpha,
            .sinkhorn_iters = cfg.hc_sinkhorn_iters,
        };
        const post_opts = ops.MhcPostOptions{
            .tokens = seq_len,
            .hc_mult = hc,
            .hidden_size = H,
        };

        const ffn_inputs = try allocator.alloc(f32, batch * seq_len * H);
        defer allocator.free(ffn_inputs);
        const attn_posts = try allocator.alloc(f32, batch * seq_len * n);
        defer allocator.free(attn_posts);
        const ffn_post_mix = try allocator.alloc(f32, batch * seq_len * hc);
        defer allocator.free(ffn_post_mix);
        const ffn_comb_mix = try allocator.alloc(f32, batch * seq_len * hc * hc);
        defer allocator.free(ffn_comb_mix);
        const ffn_pre_mix = try allocator.alloc(f32, batch * seq_len * hc);
        defer allocator.free(ffn_pre_mix);

        const initial = try allocator.alloc(f32, seq_len * n);
        defer allocator.free(initial);

        for (0..batch) |wi| {
            const xw = xs[wi * seq_len * H ..][0 .. seq_len * H];
            for (0..seq_len) |t| {
                for (0..hc) |h| {
                    @memcpy(initial[(t * hc + h) * H ..][0..H], xw[t * H ..][0..H]);
                }
            }
            var attn_pre = try ops.mhcPreForward(
                allocator,
                initial,
                mhc_params.attn_fn,
                mhc_params.attn_scale[0..],
                mhc_params.attn_base,
                pre_opts,
            );
            defer attn_pre.deinit();
            const sin: ?SharedAttnWindowIn = if (shared_ins) |s| s[wi] else null;
            const sout: ?*SharedAttnWindowOut = if (shared_outs) |s| &s[wi] else null;
            const attn_out = try self.forwardAttentionShared(allocator, xw, seq_len, sin, sout);
            defer allocator.free(attn_out);
            var attn_post = try ops.mhcPostForward(
                allocator,
                attn_out,
                initial,
                attn_pre.post_mix,
                attn_pre.comb_mix,
                post_opts,
            );
            defer attn_post.deinit();
            var ffn_pre = try ops.mhcPreForward(
                allocator,
                attn_post.out,
                mhc_params.ffn_fn,
                mhc_params.ffn_scale[0..],
                mhc_params.ffn_base,
                pre_opts,
            );
            defer ffn_pre.deinit();
            var ffn_input_coll = try ops.mhcCollapseForward(
                allocator,
                attn_post.out,
                attn_pre.cache.pre_mix,
                .{ .tokens = seq_len, .hc_mult = hc, .hidden_size = H },
            );
            defer ffn_input_coll.deinit();

            @memcpy(ffn_inputs[wi * seq_len * H ..][0 .. seq_len * H], ffn_input_coll.out);
            @memcpy(attn_posts[wi * seq_len * n ..][0 .. seq_len * n], attn_post.out);
            @memcpy(ffn_post_mix[wi * seq_len * hc ..][0 .. seq_len * hc], ffn_pre.post_mix);
            @memcpy(ffn_comb_mix[wi * seq_len * hc * hc ..][0 .. seq_len * hc * hc], ffn_pre.comb_mix);
            @memcpy(ffn_pre_mix[wi * seq_len * hc ..][0 .. seq_len * hc], ffn_pre.cache.pre_mix);
        }

        const ffn_all = try self.forwardFfn(allocator, ffn_inputs, batch * seq_len);
        defer allocator.free(ffn_all);

        for (0..batch) |wi| {
            var ffn_post = try ops.mhcPostForward(
                allocator,
                ffn_all[wi * seq_len * H ..][0 .. seq_len * H],
                attn_posts[wi * seq_len * n ..][0 .. seq_len * n],
                ffn_post_mix[wi * seq_len * hc ..][0 .. seq_len * hc],
                ffn_comb_mix[wi * seq_len * hc * hc ..][0 .. seq_len * hc * hc],
                post_opts,
            );
            defer ffn_post.deinit();
            var coll = try ops.mhcCollapseForward(
                allocator,
                ffn_post.out,
                ffn_pre_mix[wi * seq_len * hc ..][0 .. seq_len * hc],
                .{ .tokens = seq_len, .hc_mult = hc, .hidden_size = H },
            );
            defer coll.deinit();
            @memcpy(outs[wi * seq_len * H ..][0 .. seq_len * H], coll.out);
        }
    }

    pub fn forwardFfn(
        self: *const TeacherLayer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        const cfg = self.cfg;
        const sh = self.shape;
        const H = sh.hidden;
        if (tokens == 0 or x.len != tokens * H) return error.InvalidShape;
        const E = self.expert_num_experts;
        const I = self.expert_inter;
        const EH = self.expert_h;
        if (E == 0 or I == 0 or EH == 0) return error.InvalidShape;

        const moe_norm_out = try allocator.alloc(f32, tokens * H);
        defer allocator.free(moe_norm_out);
        rmsNormRows(moe_norm_out, x, self.post_norm, tokens, H, cfg.rms_norm_eps, null);
        const moe_padded = try padRows(allocator, moe_norm_out, tokens, H, self.shared_gate.cols);
        defer allocator.free(moe_padded);

        const shared_gate_out = try allocator.alloc(f32, tokens * sh.shared_inter);
        defer allocator.free(shared_gate_out);
        try self.shared_gate.forward(allocator, moe_padded, tokens, shared_gate_out);
        const shared_up_out = try allocator.alloc(f32, tokens * sh.shared_inter);
        defer allocator.free(shared_up_out);
        try self.shared_up.forward(allocator, moe_padded, tokens, shared_up_out);
        const shared_h = try allocator.alloc(f32, tokens * sh.shared_inter);
        defer allocator.free(shared_h);
        for (0..tokens * sh.shared_inter) |i| {
            shared_h[i] = clampedSwiGluFwd(shared_gate_out[i], shared_up_out[i], cfg.swiglu_limit);
        }
        const shared_down_padded = try padRows(allocator, shared_h, tokens, sh.shared_inter, self.shared_down.cols);
        defer allocator.free(shared_down_padded);
        const shared_out = try allocator.alloc(f32, tokens * H);
        defer allocator.free(shared_out);
        try self.shared_down.forward(allocator, shared_down_padded, tokens, shared_out);

        const router = try computeRouter(
            allocator,
            cfg,
            sh,
            self.router_weight,
            self.router_bias,
            moe_norm_out,
            tokens,
        );
        defer allocator.free(router.index);
        defer allocator.free(router.weights);

        const out = try allocator.alloc(f32, tokens * H);
        errdefer allocator.free(out);
        @memcpy(out, shared_out);

        var rot_gu_owned: []f32 = &.{};
        defer if (rot_gu_owned.len > 0) allocator.free(rot_gu_owned);
        const x_src: []const f32 = if (self.is_raw) moe_padded else blk: {
            rot_gu_owned = try allocator.dupe(f32, moe_padded);
            try qad.rotActivationInPlace(
                rot_gu_owned,
                tokens,
                EH,
                self.gu_col_seed,
                self.gu_col_off,
                @intCast(self.gu_rot_in),
            );
            break :blk rot_gu_owned;
        };

        const counts = try allocator.alloc(u32, E);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (router.index) |raw_e| {
            if (raw_e >= E) return error.InvalidExpertIndex;
            counts[raw_e] += 1;
        }
        const offsets = try allocator.alloc(usize, E + 1);
        defer allocator.free(offsets);
        var cur: usize = 0;
        var max_count: usize = 0;
        var active_experts: usize = 0;
        for (0..E) |e| {
            offsets[e] = cur;
            const c = counts[e];
            if (c > 0) {
                active_experts += 1;
                if (c > max_count) max_count = c;
            }
            cur += c;
        }
        offsets[E] = cur;
        if (max_count == 0) return out;

        const cursor = try allocator.alloc(usize, E);
        defer allocator.free(cursor);
        @memcpy(cursor, offsets[0..E]);

        const total_slots = tokens * sh.top_k;
        const assigned = try allocator.alloc(AssignedSlot, total_slots);
        defer allocator.free(assigned);
        for (0..tokens) |t| {
            for (0..sh.top_k) |slot| {
                const e = router.index[t * sh.top_k + slot];
                const pos = cursor[e];
                cursor[e] = pos + 1;
                assigned[pos] = .{
                    .tok = @intCast(t),
                    .slot = @intCast(slot),
                    .weight = router.weights[t * sh.top_k + slot],
                };
            }
        }

        const slot_out = try allocator.alloc(f32, total_slots * H);
        defer allocator.free(slot_out);

        var used_metal = false;
        if ((total_slots *| EH *| I) >= 1_048_576 and
            hi4_calib_accel.metalBatchedAvailable(@max(2 * I, H), @max(EH, I)))
        {
            var segs_gu_list = std.ArrayList(hi4_calib_accel.BatchedGemmSeg).empty;
            defer segs_gu_list.deinit(allocator);
            var segs_dn_list = std.ArrayList(hi4_calib_accel.BatchedGemmSeg).empty;
            defer segs_dn_list.deinit(allocator);
            var active_e_list = std.ArrayList(usize).empty;
            defer active_e_list.deinit(allocator);
            for (0..E) |e| {
                const c = counts[e];
                if (c == 0) continue;
                const off = offsets[e];
                try active_e_list.append(allocator, e);
                try segs_gu_list.append(allocator, .{
                    .a_elem_off = @intCast(off * EH),
                    .w_elem_off = @as(u64, e) * @as(u64, 2 * I * EH),
                    .c_elem_off = @intCast(off * 2 * I),
                    .m = c,
                });
                try segs_dn_list.append(allocator, .{
                    .a_elem_off = @intCast(off * I),
                    .w_elem_off = @as(u64, e) * @as(u64, EH * I),
                    .c_elem_off = @intCast(off * H),
                    .m = c,
                });
            }

            const x_all = try allocator.alloc(f32, total_slots * EH);
            defer allocator.free(x_all);
            for (assigned, 0..) |it, pos| {
                @memcpy(x_all[pos * EH ..][0..EH], x_src[@as(usize, it.tok) * EH ..][0..EH]);
            }
            const gu_all = try allocator.alloc(f32, total_slots * 2 * I);
            defer allocator.free(gu_all);

            used_metal = try hi4_calib_accel.batchedGemmF32Auto(
                x_all,
                self.expert_w_gu,
                &self.metal_w_gu,
                gu_all,
                2 * I,
                EH,
                .{ .transpose_right = true },
                segs_gu_list.items,
            );
            if (used_metal) {
                const h_all = try allocator.alloc(f32, total_slots * I);
                defer allocator.free(h_all);
                const SwiGluCtx = struct {
                    teacher: *const TeacherLayer,
                    active_e: []const usize,
                    offsets: []const usize,
                    gu_all: []const f32,
                    h_all: []f32,
                    fn run(ctx: @This(), s0: usize, s1: usize) void {
                        const tl = ctx.teacher;
                        const dim_i = tl.expert_inter;
                        const limit = tl.cfg.swiglu_limit;
                        for (ctx.active_e[s0..s1]) |e| {
                            const start = ctx.offsets[e];
                            const end = ctx.offsets[e + 1];
                            if (tl.is_raw) {
                                for (start..end) |pos| {
                                    const gp = ctx.gu_all[pos * 2 * dim_i ..][0..dim_i];
                                    const up = ctx.gu_all[pos * 2 * dim_i + dim_i ..][0..dim_i];
                                    const hr = ctx.h_all[pos * dim_i ..][0..dim_i];
                                    for (0..dim_i) |r| hr[r] = clampedSwiGluFwd(gp[r], up[r], limit);
                                }
                            } else {
                                const eff_g = tl.expert_eff_gu[e * 2 * dim_i ..][0..dim_i];
                                const eff_u = tl.expert_eff_gu[e * 2 * dim_i + dim_i ..][0..dim_i];
                                for (start..end) |pos| {
                                    const gp = ctx.gu_all[pos * 2 * dim_i ..][0..dim_i];
                                    const up = ctx.gu_all[pos * 2 * dim_i + dim_i ..][0..dim_i];
                                    const hr = ctx.h_all[pos * dim_i ..][0..dim_i];
                                    for (0..dim_i) |r| {
                                        hr[r] = clampedSwiGluFwd(gp[r] * eff_g[r], up[r] * eff_u[r], limit);
                                    }
                                }
                            }
                        }
                    }
                };
                qad.runParallelRows(
                    active_e_list.items.len,
                    total_slots * 2 * I,
                    SwiGluCtx{
                        .teacher = self,
                        .active_e = active_e_list.items,
                        .offsets = offsets,
                        .gu_all = gu_all,
                        .h_all = h_all,
                    },
                    SwiGluCtx.run,
                );
                if (!self.is_raw) {
                    try qad.rotActivationInPlace(h_all, total_slots, I, self.dn_col_seed, self.dn_col_off, @intCast(self.dn_rot_in));
                }

                const dn_all = try allocator.alloc(f32, total_slots * H);
                defer allocator.free(dn_all);
                const ok_dn = try hi4_calib_accel.batchedGemmF32Auto(
                    h_all,
                    self.expert_w_dn,
                    &self.metal_w_dn,
                    dn_all,
                    H,
                    I,
                    .{ .transpose_right = true },
                    segs_dn_list.items,
                );
                if (!ok_dn) return error.GpuGemmFailed;

                const ScatterCtx = struct {
                    teacher: *const TeacherLayer,
                    active_e: []const usize,
                    offsets: []const usize,
                    assigned: []const AssignedSlot,
                    dn_all: []const f32,
                    slot_out: []f32,
                    fn run(ctx: @This(), s0: usize, s1: usize) void {
                        const tl = ctx.teacher;
                        const dim_h = tl.shape.hidden;
                        const dim_eh = tl.expert_h;
                        const k_val = tl.shape.top_k;
                        for (ctx.active_e[s0..s1]) |e| {
                            const start = ctx.offsets[e];
                            const end = ctx.offsets[e + 1];
                            if (tl.is_raw) {
                                for (start..end) |pos| {
                                    const it = ctx.assigned[pos];
                                    const dst = ctx.slot_out[(@as(usize, it.tok) * k_val + it.slot) * dim_h ..][0..dim_h];
                                    const src = ctx.dn_all[pos * dim_h ..][0..dim_h];
                                    const wv: @Vector(8, f32) = @splat(it.weight);
                                    var r: usize = 0;
                                    while (r + 8 <= dim_h) : (r += 8) {
                                        dst[r..][0..8].* = @as(@Vector(8, f32), src[r..][0..8].*) * wv;
                                    }
                                    while (r < dim_h) : (r += 1) dst[r] = src[r] * it.weight;
                                }
                            } else {
                                const eff_d = tl.expert_eff_dn[e * dim_eh ..][0..dim_h];
                                for (start..end) |pos| {
                                    const it = ctx.assigned[pos];
                                    const dst = ctx.slot_out[(@as(usize, it.tok) * k_val + it.slot) * dim_h ..][0..dim_h];
                                    const src = ctx.dn_all[pos * dim_h ..][0..dim_h];
                                    const wv: @Vector(8, f32) = @splat(it.weight);
                                    var r: usize = 0;
                                    while (r + 8 <= dim_h) : (r += 8) {
                                        const sv: @Vector(8, f32) = src[r..][0..8].*;
                                        const ev: @Vector(8, f32) = eff_d[r..][0..8].*;
                                        dst[r..][0..8].* = sv * ev * wv;
                                    }
                                    while (r < dim_h) : (r += 1) dst[r] = src[r] * eff_d[r] * it.weight;
                                }
                            }
                        }
                    }
                };
                qad.runParallelRows(
                    active_e_list.items.len,
                    total_slots * H,
                    ScatterCtx{
                        .teacher = self,
                        .active_e = active_e_list.items,
                        .offsets = offsets,
                        .assigned = assigned,
                        .dn_all = dn_all,
                        .slot_out = slot_out,
                    },
                    ScatterCtx.run,
                );
            }
        }

        if (!used_metal) {
            var next_e = std.atomic.Value(usize).init(0);
            const cpus = @min(std.Thread.getCpuCount() catch 1, 32);
            const want_workers = if (total_slots > 64 and active_experts > 1 and cpus > 1)
                @min(cpus, active_experts)
            else
                1;
            var worker_ctxs: [32]ExpertWorkerCtx = undefined;
            for (0..want_workers) |wi| {
                worker_ctxs[wi] = .{
                    .teacher = self,
                    .x_src = x_src,
                    .counts = counts,
                    .offsets = offsets,
                    .assigned = assigned,
                    .slot_out = slot_out,
                    .max_count = max_count,
                    .next_e = &next_e,
                };
            }
            const Wrap = struct {
                ctxs: *[32]ExpertWorkerCtx,
                fn dispatch(raw: *anyopaque, wi: usize, _: usize) void {
                    const self_w: *@This() = @ptrCast(@alignCast(raw));
                    ExpertWorkerCtx.run(&self_w.ctxs[wi]);
                }
            };
            var wrap = Wrap{ .ctxs = &worker_ctxs };
            qad_pool.parallelDispatch(want_workers, &wrap, Wrap.dispatch);
            for (0..want_workers) |wi| {
                if (worker_ctxs[wi].err) |e| return e;
            }
        }

        for (0..tokens) |t| {
            const out_t = out[t * H ..][0..H];
            for (0..sh.top_k) |slot| {
                const s_t = slot_out[(t * sh.top_k + slot) * H ..][0..H];
                var r: usize = 0;
                while (r + 8 <= H) : (r += 8) {
                    const ov: @Vector(8, f32) = out_t[r..][0..8].*;
                    const sv: @Vector(8, f32) = s_t[r..][0..8].*;
                    out_t[r..][0..8].* = ov + sv;
                }
                while (r < H) : (r += 1) out_t[r] += s_t[r];
            }
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn fillSyntheticInput(allocator: Allocator, tokens: usize, hidden: usize, seed: u32) ![]f32 {
    const x = try allocator.alloc(f32, tokens * hidden);
    for (x, 0..) |*v, i| {
        const h = mix32(seed +% @as(u32, @intCast(i)) *% 0x9E3779B9);
        const v1: f32 = @as(f32, @floatFromInt(h & 0xFFFF)) / 32767.5 - 1.0;
        const h2 = mix32(seed +% @as(u32, @intCast(i)) *% 0x85EBCA6B +% 7);
        const v2: f32 = @as(f32, @floatFromInt(h2 & 0xFFFF)) / 32767.5 - 1.0;
        v.* = 0.9 * v1 + 0.4 * v2;
    }
    return x;
}

fn anyNonZero(xs: []const f32) bool {
    for (xs) |v| {
        if (v != 0.0 and std.math.isFinite(v)) return true;
    }
    return false;
}

fn maxAbs(xs: []const f32) f32 {
    var m: f32 = 0.0;
    for (xs) |v| m = @max(m, @abs(v));
    return m;
}

test "dsv41 qad layer synthetic config teacher equivalent and perturbed loss" {
    const allocator = testing.allocator;
    const cfg = Config{
        .hidden_size = 64,
        .num_heads = 4,
        .kv_lora_rank = 32,
        .num_experts = 8,
        .top_k = 2,
    };
    try testing.expectEqual(@as(usize, 64), cfg.hidden_size);
    try testing.expectEqual(@as(usize, 4), cfg.num_heads);
    try testing.expectEqual(@as(usize, 32), cfg.kv_lora_rank);
    try testing.expectEqual(@as(usize, 8), cfg.num_experts);
    try testing.expectEqual(@as(usize, 2), cfg.top_k);
    try cfg.validate();

    var layer = try Layer.initSynthetic(allocator, cfg, 0xD5A41);
    defer layer.deinit();
    try testing.expectEqual(@as(usize, 8), layer.batched.num_experts);

    var teacher = try layer.makeTeacher(allocator);
    defer teacher.deinit();

    const tokens: usize = 6;
    const x = try fillSyntheticInput(allocator, tokens, cfg.hidden_size, 0x1234);
    defer allocator.free(x);
    const target = try teacher.forward(allocator, x, tokens);
    defer allocator.free(target);
    try testing.expect(qad.isFiniteSlice(target));

    const out_same = try layer.forwardNoGrad(allocator, x, tokens);
    defer allocator.free(out_same);
    try testing.expect(qad.isFiniteSlice(out_same));
    {
        var attn_grad = try layer.forwardAttentionGrad(allocator, x, tokens);
        defer attn_grad.deinit();
        const attn_nograd = try layer.forwardAttentionNoGrad(allocator, x, tokens);
        defer allocator.free(attn_nograd);
        var max_diff: f32 = 0.0;
        for (attn_nograd, attn_grad.out) |a, b| max_diff = @max(max_diff, @abs(a - b));
        try testing.expect(max_diff < 1e-5);

        var ffn_grad = try layer.forwardFfnGrad(allocator, x, tokens);
        defer ffn_grad.deinit();
        const ffn_nograd = try layer.forwardFfnNoGrad(allocator, x, tokens);
        defer allocator.free(ffn_nograd);
        var ffn_diff: f32 = 0.0;
        for (ffn_nograd, ffn_grad.out) |a, b| ffn_diff = @max(ffn_diff, @abs(a - b));
        try testing.expect(ffn_diff < 1e-5);
    }
    const loss_same = try qad.mseLoss(out_same, target);
    try testing.expect(std.math.isFinite(loss_same));
    try testing.expect(loss_same < 5e-4);

    // Perturb the student's trainable row scales and LUT positions while the
    // teacher snapshot keeps the original effective weights.
    for (layer.q_a.scale_mult) |*v| v.* = 1.25;
    for (layer.q_b.scale_mult) |*v| v.* = 0.8;
    layer.q_b.cb3_a_pos.?[0] += 1.0;
    for (layer.o_b.scale_mult) |*v| v.* = 1.15;
    for (layer.batched.scale_mult_gu) |*v| v.* = 1.2;
    for (layer.batched.scale_mult_dn) |*v| v.* = 0.85;

    const out_pert = try layer.forwardNoGrad(allocator, x, tokens);
    defer allocator.free(out_pert);
    try testing.expect(qad.isFiniteSlice(out_pert));
    const loss_pert = try qad.mseLoss(out_pert, target);
    try testing.expect(std.math.isFinite(loss_pert));
    try testing.expect(loss_pert > loss_same);
    try testing.expect(loss_pert > 1e-3);
}

test "dsv41 qad layer backward finite gradients and loss decreases over 3 AdamW steps" {
    const allocator = testing.allocator;
    const cfg = Config{};
    var layer = try Layer.initSynthetic(allocator, cfg, 0xABCDEF);
    defer layer.deinit();
    var teacher = try layer.makeTeacher(allocator);
    defer teacher.deinit();

    const tokens: usize = 4;
    const x = try fillSyntheticInput(allocator, tokens, cfg.hidden_size, 0x5678);
    defer allocator.free(x);
    const target = try teacher.forward(allocator, x, tokens);
    defer allocator.free(target);

    // Make the student start from perturbed trainable parameters so the
    // teacher target produces a non-trivial but learnable loss.
    for (layer.q_a.scale_mult) |*v| v.* = 1.1;
    for (layer.kv_a.scale_mult) |*v| v.* = 0.9;
    for (layer.shared_gate.scale_mult) |*v| v.* = 1.1;
    for (layer.batched.scale_mult_gu) |*v| v.* = 0.88;
    for (layer.batched.scale_mult_dn) |*v| v.* = 1.12;
    layer.q_b.cb3_a_pos.?[0] += 0.6;
    layer.q_b.cb3_b_pos.?[3] -= 0.4;
    layer.o_b.cb3_a_pos.?[1] += 0.5;

    var grads = try LayerGrads.init(allocator, &layer, tokens);
    defer grads.deinit();
    const lr: f32 = 0.05;
    const specs = try grads.adamwSpecs(&layer, allocator, lr);
    defer allocator.free(specs);
    var adam = try qad.AdamW.init(allocator, specs, .{});
    defer adam.deinit();

    var losses: [4]f32 = undefined;
    var saw_scale_grad = false;
    var saw_lut_grad = false;
    var saw_hidden_grad = false;

    for (0..3) |step| {
        grads.zero();
        var fwd = try layer.forwardGrad(allocator, x, tokens);
        defer fwd.deinit();
        losses[step] = try layer.lossAndBackward(allocator, &fwd, target, &grads);
        try testing.expect(std.math.isFinite(losses[step]));
        try testing.expect(qad.isFiniteSlice(fwd.out));
        try testing.expect(qad.isFiniteSlice(grads.grad_hidden));
        for (grads.o_a) |pg| {
            try testing.expect(qad.isFiniteSlice(pg.scale_mult));
        }
        try testing.expect(qad.isFiniteSlice(grads.q_b.cb3_a[0..]));
        try testing.expect(qad.isFiniteSlice(grads.q_b.cb3_b[0..]));
        try testing.expect(qad.isFiniteSlice(grads.expert_scale_mult_gu));
        try testing.expect(qad.isFiniteSlice(grads.expert_scale_mult_dn));
        if (anyNonZero(grads.q_a.scale_mult) or anyNonZero(grads.expert_scale_mult_gu)) saw_scale_grad = true;
        if (anyNonZero(grads.q_b.cb3_a[0..]) or anyNonZero(grads.q_b.cb3_b[0..]) or
            anyNonZero(grads.o_b.cb3_a[0..]) or anyNonZero(grads.o_b.cb3_b[0..]))
        {
            saw_lut_grad = true;
        }
        if (anyNonZero(grads.grad_hidden)) saw_hidden_grad = true;
        _ = adam.clipGradNorm(1.0);
        adam.step();
        layer.clampParams();
    }

    const out_final = try layer.forwardNoGrad(allocator, x, tokens);
    defer allocator.free(out_final);
    try testing.expect(qad.isFiniteSlice(out_final));
    losses[3] = try qad.mseLoss(out_final, target);

    try testing.expect(saw_scale_grad);
    try testing.expect(saw_lut_grad);
    try testing.expect(saw_hidden_grad);
    try testing.expect(losses[1] < losses[0]);
    try testing.expect(losses[2] < losses[1]);
    try testing.expect(losses[3] < losses[2]);
}

test "dsv41 qad layer production sparse mHC attention routed shared backward qad step" {
    const allocator = testing.allocator;
    const cfg = Config{
        .hidden_size = 64,
        .num_heads = 4,
        .num_kv_heads = 1,
        .qk_nope_head_dim = 16,
        .qk_rope_head_dim = 16,
        .v_head_dim = 32,
        .q_lora_rank = 32,
        .kv_lora_rank = 32,
        .o_lora_rank = 32,
        .o_groups = 2,
        .moe_intermediate_size = 64,
        .shared_intermediate_size = 64,
        .num_experts = 8,
        .top_k = 2,
        .sliding_window = 4,
        .sparse_mla = true,
        .compress_ratio = 2,
        .hc_mult = 4,
        .indexer_num_heads = 2,
        .indexer_head_dim = 32,
        .indexer_rope_dim = 16,
        .indexer_topk = 2,
        .rope_compress_original_max_position_embeddings = 65_536,
        .position_offset = 1024,
    };
    try cfg.validate();
    var layer = try Layer.initSynthetic(allocator, cfg, 0xD5A41C);
    defer layer.deinit();
    try testing.expect(layer.production != null);
    try testing.expect(layer.production.?.mhc != null);
    try testing.expect(layer.production.?.sparse != null);
    try testing.expect(layer.production.?.sparse.?.compressor != null);
    try testing.expect(layer.production.?.sparse.?.indexer != null);

    var teacher = try layer.makeTeacher(allocator);
    defer teacher.deinit();

    const tokens: usize = 6;
    const x = try fillSyntheticInput(allocator, tokens, cfg.hidden_size, 0xC0FFEE);
    defer allocator.free(x);

    const attn_delta = try layer.forwardAttentionNoGrad(allocator, x, tokens);
    defer allocator.free(attn_delta);
    try testing.expectEqual(tokens * cfg.hidden_size, attn_delta.len);
    try testing.expect(qad.isFiniteSlice(attn_delta));
    {
        var attn_grad = try layer.forwardAttentionGrad(allocator, x, tokens);
        defer attn_grad.deinit();
        var max_diff: f32 = 0.0;
        for (attn_delta, attn_grad.out) |a, b| max_diff = @max(max_diff, @abs(a - b));
        try testing.expect(max_diff < 1e-5);
    }
    const ffn_delta = try layer.forwardFfnNoGrad(allocator, x, tokens);
    defer allocator.free(ffn_delta);
    try testing.expectEqual(tokens * cfg.hidden_size, ffn_delta.len);
    try testing.expect(qad.isFiniteSlice(ffn_delta));
    {
        var ffn_grad = try layer.forwardFfnGrad(allocator, x, tokens);
        defer ffn_grad.deinit();
        var max_diff: f32 = 0.0;
        for (ffn_delta, ffn_grad.out) |a, b| max_diff = @max(max_diff, @abs(a - b));
        try testing.expect(max_diff < 1e-5);
    }

    const target = try teacher.forward(allocator, x, tokens);
    defer allocator.free(target);
    try testing.expect(qad.isFiniteSlice(target));
    {
        const out_unpert = try layer.forwardNoGrad(allocator, x, tokens);
        defer allocator.free(out_unpert);
        const loss_unpert = try qad.mseLoss(out_unpert, target);
        try testing.expect(std.math.isFinite(loss_unpert));
        try testing.expect(loss_unpert < 5e-4);
    }

    // Perturb trainable projections so QAD has a non-trivial gradient.
    for (layer.q_a.scale_mult) |*v| v.* = 1.1;
    for (layer.kv_a.scale_mult) |*v| v.* = 0.92;
    for (layer.shared_gate.scale_mult) |*v| v.* = 1.08;
    for (layer.batched.scale_mult_gu) |*v| v.* = 0.9;
    for (layer.batched.scale_mult_dn) |*v| v.* = 1.1;

    const out_before = try layer.forwardNoGrad(allocator, x, tokens);
    defer allocator.free(out_before);
    try testing.expectEqual(tokens * cfg.hidden_size, out_before.len);
    try testing.expect(qad.isFiniteSlice(out_before));
    const loss_before = try qad.mseLoss(out_before, target);
    try testing.expect(std.math.isFinite(loss_before));

    var grads = try LayerGrads.init(allocator, &layer, tokens);
    defer grads.deinit();
    const lr: f32 = 0.03;
    const specs = try grads.adamwSpecs(&layer, allocator, lr);
    defer allocator.free(specs);
    var adam = try qad.AdamW.init(allocator, specs, .{});
    defer adam.deinit();

    var prev_loss: f32 = undefined;
    var saw_attn_grad = false;
    var saw_expert_grad = false;
    var saw_shared_grad = false;
    var saw_hidden_grad = false;
    for (0..2) |step| {
        grads.zero();
        var fwd = try layer.forwardGrad(allocator, x, tokens);
        defer fwd.deinit();
        const loss = try layer.lossAndBackward(allocator, &fwd, target, &grads);
        try testing.expect(std.math.isFinite(loss));
        try testing.expect(qad.isFiniteSlice(fwd.out));
        try testing.expect(qad.isFiniteSlice(grads.grad_hidden));
        for (grads.o_a) |pg| try testing.expect(qad.isFiniteSlice(pg.scale_mult));
        try testing.expect(qad.isFiniteSlice(grads.o_b.cb3_a[0..]));
        try testing.expect(qad.isFiniteSlice(grads.shared_down.scale_mult));
        try testing.expect(qad.isFiniteSlice(grads.expert_scale_mult_gu));
        try testing.expect(qad.isFiniteSlice(grads.expert_scale_mult_dn));
        if (anyNonZero(grads.q_a.scale_mult) or anyNonZero(grads.o_b.scale_mult) or
            anyNonZero(grads.o_b.cb3_a[0..])) saw_attn_grad = true;
        if (anyNonZero(grads.expert_scale_mult_gu) or anyNonZero(grads.expert_scale_mult_dn)) saw_expert_grad = true;
        if (anyNonZero(grads.shared_down.scale_mult) or anyNonZero(grads.shared_gate.scale_mult)) saw_shared_grad = true;
        if (anyNonZero(grads.grad_hidden)) saw_hidden_grad = true;
        _ = adam.clipGradNorm(1.0);
        adam.step();
        layer.clampParams();
        if (step == 1) try testing.expect(loss < prev_loss);
        prev_loss = loss;
    }
    const out_after = try layer.forwardNoGrad(allocator, x, tokens);
    defer allocator.free(out_after);
    try testing.expect(qad.isFiniteSlice(out_after));
    const loss_after = try qad.mseLoss(out_after, target);
    try testing.expect(std.math.isFinite(loss_after));
    try testing.expect(loss_after < loss_before);
    try testing.expect(saw_attn_grad);
    try testing.expect(saw_expert_grad);
    try testing.expect(saw_shared_grad);
    try testing.expect(saw_hidden_grad);
}

test "dsv41 sparse ratio1 compressor has no gate and backward stays finite" {
    const allocator = testing.allocator;
    const cfg = Config{
        .hidden_size = 64,
        .num_heads = 4,
        .num_kv_heads = 1,
        .qk_nope_head_dim = 16,
        .qk_rope_head_dim = 16,
        .v_head_dim = 32,
        .q_lora_rank = 32,
        .kv_lora_rank = 32,
        .o_lora_rank = 32,
        .o_groups = 2,
        .moe_intermediate_size = 64,
        .shared_intermediate_size = 64,
        .num_experts = 8,
        .top_k = 2,
        .sliding_window = 4,
        .sparse_mla = true,
        .compress_ratio = 1,
        .indexer_num_heads = 2,
        .indexer_head_dim = 32,
        .indexer_rope_dim = 16,
        .indexer_topk = 2,
    };
    try cfg.validate();
    var layer = try Layer.initSynthetic(allocator, cfg, 0x5151);
    defer layer.deinit();
    const comp = layer.production.?.sparse.?.compressor orelse return error.TestUnexpectedResult;
    try testing.expectEqual(@as(usize, 0), comp.wgate.len);
    try testing.expect(comp.wkv.len == cfg.qkDim() * cfg.hidden_size);

    const tokens: usize = 4;
    const x = try fillSyntheticInput(allocator, tokens, cfg.hidden_size, 0x9911);
    defer allocator.free(x);
    const attn = try layer.forwardAttentionNoGrad(allocator, x, tokens);
    defer allocator.free(attn);
    try testing.expect(qad.isFiniteSlice(attn));
    var teacher = try layer.makeTeacher(allocator);
    defer teacher.deinit();
    const target = try teacher.forward(allocator, x, tokens);
    defer allocator.free(target);
    for (layer.kv_a.scale_mult) |*v| v.* = 0.92;
    for (layer.shared_gate.scale_mult) |*v| v.* = 1.07;

    var grads = try LayerGrads.init(allocator, &layer, tokens);
    defer grads.deinit();
    grads.zero();
    var fwd = try layer.forwardGrad(allocator, x, tokens);
    defer fwd.deinit();
    const loss = try layer.lossAndBackward(allocator, &fwd, target, &grads);
    try testing.expect(std.math.isFinite(loss));
    try testing.expect(qad.isFiniteSlice(grads.grad_hidden));
    try testing.expect(qad.isFiniteSlice(grads.kv_a.scale_mult));
    try testing.expect(qad.isFiniteSlice(grads.shared_down.scale_mult));
    try testing.expect(anyNonZero(grads.grad_hidden));
    try testing.expect(anyNonZero(grads.kv_a.scale_mult));
}

test "dsv41 mhc delayed pre_mix collapse gradient matches finite difference" {
    const allocator = testing.allocator;
    const T = 2;
    const hc = 2;
    const D = 4;
    const n = hc * D;
    const mix = (2 + hc) * hc;
    var residual: [T * n]f32 = undefined;
    var other: [T * n]f32 = undefined;
    for (0..T * n) |i| {
        const fi: f32 = @floatFromInt(i);
        residual[i] = @sin(fi * 0.37 + 0.2) * 0.8;
        other[i] = @cos(fi * 0.23 + 0.1) * 0.6;
    }
    var fn_mat: [mix * n]f32 = undefined;
    for (&fn_mat, 0..) |*v, i| {
        const m: i32 = @intCast((i * 7 + 3) % 11);
        v.* = @as(f32, @floatFromInt(m - 5)) * 0.03;
    }
    var base: [mix]f32 = undefined;
    for (&base, 0..) |*v, i| {
        const m: i32 = @intCast((i * 5 + 2) % 7);
        v.* = @as(f32, @floatFromInt(m - 3)) * 0.05;
    }
    const scale = [3]f32{ 0.6, 0.45, 0.35 };
    var weights: [T * D]f32 = undefined;
    for (&weights, 0..) |*v, i| {
        const m: i32 = @intCast((i * 3 + 1) % 5);
        v.* = @as(f32, @floatFromInt(m - 2)) * 0.1 + 0.3;
    }
    const pre_opts = ops.MhcPreOptions{
        .tokens = T,
        .hc_mult = hc,
        .hidden_size = D,
        .rms_eps = 1e-6,
        .pre_eps = 1e-6,
        .sinkhorn_eps = 1e-6,
        .post_mult = 2.0,
        .sinkhorn_iters = 3,
    };
    var pre = try ops.mhcPreForward(allocator, &residual, &fn_mat, &scale, &base, pre_opts);
    defer pre.deinit();
    var coll = try ops.mhcCollapseForward(allocator, &other, pre.cache.pre_mix, .{
        .tokens = T,
        .hc_mult = hc,
        .hidden_size = D,
    });
    defer coll.deinit();
    var cg = try ops.mhcCollapseBackward(allocator, &coll.cache, &weights);
    defer cg.deinit();
    var zero_post: [T * hc]f32 = @splat(0.0);
    var zero_comb: [T * hc * hc]f32 = @splat(0.0);
    var zero_li: [T * D]f32 = @splat(0.0);
    var pb = try ops.mhcPreBackward(allocator, &pre.cache, .{
        .grad_post = &zero_post,
        .grad_comb = &zero_comb,
        .grad_layer_input = &zero_li,
    });
    defer pb.deinit();
    try addMhcPreMixGrad(allocator, &pre.cache, cg.grad_pre_mix, pb.grad_residual);

    const eps: f32 = 1e-2;
    for (0..T * n) |idx| {
        const orig = residual[idx];
        residual[idx] = orig + eps;
        var pp = try ops.mhcPreForward(allocator, &residual, &fn_mat, &scale, &base, pre_opts);
        defer pp.deinit();
        var cp = try ops.mhcCollapseForward(allocator, &other, pp.cache.pre_mix, .{
            .tokens = T,
            .hc_mult = hc,
            .hidden_size = D,
        });
        defer cp.deinit();
        var lp: f64 = 0.0;
        for (weights, cp.out) |w, v| lp += @as(f64, w) * @as(f64, v);

        residual[idx] = orig - eps;
        var pm = try ops.mhcPreForward(allocator, &residual, &fn_mat, &scale, &base, pre_opts);
        defer pm.deinit();
        var cm = try ops.mhcCollapseForward(allocator, &other, pm.cache.pre_mix, .{
            .tokens = T,
            .hc_mult = hc,
            .hidden_size = D,
        });
        defer cm.deinit();
        var lm: f64 = 0.0;
        for (weights, cm.out) |w, v| lm += @as(f64, w) * @as(f64, v);
        residual[idx] = orig;
        const fd: f32 = @floatCast((lp - lm) / @as(f64, 2.0 * eps));
        try testing.expectApproxEqAbs(fd, pb.grad_residual[idx], 3e-3);
    }
}

test "dsv41 qad layer rejects unsupported roles shapes and missing production" {
    const allocator = testing.allocator;
    try testing.expectError(error.UnsupportedLayerKind, (Config{ .kind = .dense }).validate());
    try testing.expectError(error.UnsupportedCompressRatio, (Config{ .compress_ratio = 3 }).validate());
    try testing.expectError(error.UnsupportedIndexerShape, (Config{ .indexer_rope_dim = 15 }).validate());
    try testing.expectError(error.UnsupportedSparseMlaShape, (Config{
        .sparse_mla = true,
        .num_kv_heads = 2,
    }).validate());
    try testing.expectError(error.UnsupportedSparseMlaShape, (Config{
        .sparse_mla = true,
        .kv_lora_rank = 64,
    }).validate());
    try testing.expectError(error.UnsupportedIndexerTopk, (Config{
        .sparse_mla = true,
        .compress_ratio = 0,
        .indexer_topk = 2,
    }).validate());

    const cfg = Config{
        .sparse_mla = true,
        .compress_ratio = 2,
        .indexer_num_heads = 2,
        .indexer_head_dim = 32,
        .indexer_rope_dim = 16,
        .indexer_topk = 2,
    };
    var layer = try Layer.initSynthetic(allocator, cfg, 0xE7702);
    defer layer.deinit();
    if (layer.production) |*p| p.deinit(allocator);
    layer.production = null;
    const x = try fillSyntheticInput(allocator, 4, cfg.hidden_size, 0x77);
    defer allocator.free(x);
    try testing.expectError(error.MissingProductionParams, layer.forwardAttentionNoGrad(allocator, x, 4));
    const ffn_ok = try layer.forwardFfnNoGrad(allocator, x, 4);
    defer allocator.free(ffn_ok);
    try testing.expect(qad.isFiniteSlice(ffn_ok));
}

test "dsv41 qad teacher forwardWindowBatch matches sequential forward" {
    const allocator = testing.allocator;
    const cfg = Config{
        .hidden_size = 64,
        .num_heads = 4,
        .num_kv_heads = 1,
        .qk_nope_head_dim = 16,
        .qk_rope_head_dim = 16,
        .v_head_dim = 32,
        .q_lora_rank = 32,
        .kv_lora_rank = 32,
        .o_lora_rank = 32,
        .o_groups = 2,
        .moe_intermediate_size = 64,
        .shared_intermediate_size = 64,
        .num_experts = 8,
        .top_k = 2,
        .sliding_window = 4,
        .sparse_mla = true,
        .compress_ratio = 2,
        .hc_mult = 4,
        .indexer_num_heads = 2,
        .indexer_head_dim = 32,
        .indexer_rope_dim = 16,
        .indexer_topk = 2,
    };
    var layer = try Layer.initSynthetic(allocator, cfg, 0xB47C4);
    defer layer.deinit();
    var teacher = try layer.makeTeacher(allocator);
    defer teacher.deinit();

    const batch: usize = 3;
    const seq_len: usize = 4;
    const xs = try fillSyntheticInput(allocator, batch * seq_len, cfg.hidden_size, 0x5511);
    defer allocator.free(xs);

    const batched = try allocator.alloc(f32, xs.len);
    defer allocator.free(batched);
    try teacher.forwardWindowBatch(allocator, xs, batch, seq_len, batched);

    const win_elems = seq_len * cfg.hidden_size;
    for (0..batch) |wi| {
        const seq_out = try teacher.forward(allocator, xs[wi * win_elems ..][0..win_elems], seq_len);
        defer allocator.free(seq_out);
        for (0..win_elems) |i| {
            try testing.expectApproxEqAbs(seq_out[i], batched[wi * win_elems + i], 1e-4);
        }
    }
}

test "dsv41 qad cross-layer shared attn kv_source -> index_source -> consumer parity" {
    const allocator = testing.allocator;
    const base_cfg = Config{
        .hidden_size = 64,
        .num_heads = 4,
        .num_kv_heads = 1,
        .qk_nope_head_dim = 16,
        .qk_rope_head_dim = 16,
        .v_head_dim = 32,
        .q_lora_rank = 32,
        .kv_lora_rank = 32,
        .o_lora_rank = 32,
        .o_groups = 2,
        .moe_intermediate_size = 64,
        .shared_intermediate_size = 64,
        .num_experts = 8,
        .top_k = 2,
        .sliding_window = 4,
        .sparse_mla = true,
        .compress_ratio = 2,
        .hc_mult = 4,
        .indexer_num_heads = 2,
        .indexer_head_dim = 32,
        .indexer_rope_dim = 16,
        .indexer_topk = 2,
    };

    var kv_cfg = base_cfg;
    kv_cfg.is_kv_source = true;
    kv_cfg.is_index_source = true;
    var kv_layer = try Layer.initSynthetic(allocator, kv_cfg, 0xA110);
    defer kv_layer.deinit();

    var idx_cfg = base_cfg;
    idx_cfg.is_kv_source = false;
    idx_cfg.is_index_source = true;
    var idx_layer = try Layer.initSynthetic(allocator, idx_cfg, 0xA220);
    defer idx_layer.deinit();
    try testing.expect(idx_layer.production.?.sparse.?.compressor == null);
    try testing.expect(idx_layer.production.?.sparse.?.indexer.?.wk.len == 0);
    try testing.expect(idx_layer.production.?.sparse.?.indexer.?.wq.len > 0);

    var cons_cfg = base_cfg;
    cons_cfg.is_kv_source = false;
    cons_cfg.is_index_source = false;
    var cons_layer = try Layer.initSynthetic(allocator, cons_cfg, 0xA330);
    defer cons_layer.deinit();
    try testing.expect(cons_layer.production.?.sparse.?.compressor == null);
    try testing.expect(cons_layer.production.?.sparse.?.indexer == null);

    const seq_len: usize = 6;
    const x = try fillSyntheticInput(allocator, seq_len, base_cfg.hidden_size, 0xBEEF);
    defer allocator.free(x);

    // Missing shared cache must fail fast on non-kv_source and consumer layers.
    try testing.expectError(error.MissingSharedAttnCache, idx_layer.forwardNoGrad(allocator, x, seq_len));
    try testing.expectError(error.MissingSharedAttnCache, cons_layer.forwardNoGrad(allocator, x, seq_len));

    // kv_source publishes compress_kv, index_k, and topk_idxs.
    var kv_out_cache = SharedAttnWindowOut{ .allocator = allocator };
    defer kv_out_cache.deinit();
    const h_kv = try kv_layer.forwardNoGradShared(allocator, x, seq_len, null, &kv_out_cache);
    defer allocator.free(h_kv);
    try testing.expect(kv_out_cache.compress_kv != null);
    try testing.expectEqual(@as(usize, 3), kv_out_cache.compress_groups);
    try testing.expect(kv_out_cache.index_k != null);
    try testing.expect(kv_out_cache.topk_idxs != null);

    // Index-source-only consumes compress_kv + index_k and publishes fresh topk_idxs.
    var idx_out_cache = SharedAttnWindowOut{ .allocator = allocator };
    defer idx_out_cache.deinit();
    const idx_in = SharedAttnWindowIn{
        .compress_kv = kv_out_cache.compress_kv,
        .compress_groups = kv_out_cache.compress_groups,
        .index_k = kv_out_cache.index_k,
    };
    var idx_fwd = try idx_layer.forwardGradShared(allocator, h_kv, seq_len, idx_in, &idx_out_cache);
    defer idx_fwd.deinit();
    try testing.expect(idx_out_cache.compress_kv == null);
    try testing.expect(idx_out_cache.index_k == null);
    try testing.expect(idx_out_cache.topk_idxs != null);

    var idx_grads = try idx_layer.makeGrads(allocator, seq_len);
    defer idx_grads.deinit();
    const grad_y = try fillSyntheticInput(allocator, seq_len, base_cfg.hidden_size, 0xCAFE);
    defer allocator.free(grad_y);
    try idx_layer.backward(&idx_fwd, grad_y, &idx_grads);
    try testing.expect(qad.isFiniteSlice(idx_grads.grad_hidden));

    // Consumer layer consumes compress_kv + idx_out_cache.topk_idxs (both Grad and NoGrad + backward).
    const cons_in = SharedAttnWindowIn{
        .compress_kv = kv_out_cache.compress_kv,
        .compress_groups = kv_out_cache.compress_groups,
        .topk_idxs = idx_out_cache.topk_idxs,
    };
    var cons_fwd = try cons_layer.forwardGradShared(allocator, idx_fwd.out, seq_len, cons_in, null);
    defer cons_fwd.deinit();
    const cons_nograd = try cons_layer.forwardNoGradShared(allocator, idx_fwd.out, seq_len, cons_in, null);
    defer allocator.free(cons_nograd);
    for (cons_fwd.out, cons_nograd) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);

    var cons_grads = try cons_layer.makeGrads(allocator, seq_len);
    defer cons_grads.deinit();
    try cons_layer.backward(&cons_fwd, grad_y, &cons_grads);
    try testing.expect(qad.isFiniteSlice(cons_grads.grad_hidden));

    // TeacherLayer forwardWindowBatchShared matches sequential Shared calls across 2 windows.
    var t_kv = try kv_layer.makeTeacher(allocator);
    defer t_kv.deinit();
    var t_idx = try idx_layer.makeTeacher(allocator);
    defer t_idx.deinit();
    var t_cons = try cons_layer.makeTeacher(allocator);
    defer t_cons.deinit();

    const batch: usize = 2;
    const xs = try fillSyntheticInput(allocator, batch * seq_len, base_cfg.hidden_size, 0x7788);
    defer allocator.free(xs);
    const kv_outs = try allocator.alloc(f32, xs.len);
    defer allocator.free(kv_outs);
    var tkv_caches = [_]SharedAttnWindowOut{ .{ .allocator = allocator }, .{ .allocator = allocator } };
    defer for (&tkv_caches) |*c| c.deinit();
    try t_kv.forwardWindowBatchShared(allocator, xs, batch, seq_len, kv_outs, null, &tkv_caches);

    const idx_ins = [_]SharedAttnWindowIn{
        .{ .compress_kv = tkv_caches[0].compress_kv, .compress_groups = tkv_caches[0].compress_groups, .index_k = tkv_caches[0].index_k },
        .{ .compress_kv = tkv_caches[1].compress_kv, .compress_groups = tkv_caches[1].compress_groups, .index_k = tkv_caches[1].index_k },
    };
    var tidx_caches = [_]SharedAttnWindowOut{ .{ .allocator = allocator }, .{ .allocator = allocator } };
    defer for (&tidx_caches) |*c| c.deinit();
    const idx_outs = try allocator.alloc(f32, xs.len);
    defer allocator.free(idx_outs);
    try t_idx.forwardWindowBatchShared(allocator, kv_outs, batch, seq_len, idx_outs, &idx_ins, &tidx_caches);

    const cons_ins = [_]SharedAttnWindowIn{
        .{ .compress_kv = tkv_caches[0].compress_kv, .compress_groups = tkv_caches[0].compress_groups, .topk_idxs = tidx_caches[0].topk_idxs },
        .{ .compress_kv = tkv_caches[1].compress_kv, .compress_groups = tkv_caches[1].compress_groups, .topk_idxs = tidx_caches[1].topk_idxs },
    };
    const cons_outs = try allocator.alloc(f32, xs.len);
    defer allocator.free(cons_outs);
    try t_cons.forwardWindowBatchShared(allocator, idx_outs, batch, seq_len, cons_outs, &cons_ins, null);

    const we = seq_len * base_cfg.hidden_size;
    for (0..batch) |wi| {
        const seq_c = try t_cons.forwardShared(allocator, idx_outs[wi * we ..][0..we], seq_len, cons_ins[wi], null);
        defer allocator.free(seq_c);
        for (0..we) |i| try testing.expectApproxEqAbs(seq_c[i], cons_outs[wi * we + i], 1e-4);
    }
}
