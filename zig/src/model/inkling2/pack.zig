const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const st = @import("../../loader/safetensors.zig");
const hi2 = @import("../../loader/hi2_repack.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const model_pack = @import("../pack.zig");

pub const DEFAULT_DRAFT_VOCAB_SIZE: usize = 32_768;

pub const InklingKeyPair = struct {
    ckpt_suffix: []const u8,
    param_suffix: []const u8,
};

/// Exact per-layer key mapping matching `vllm/models/inkling2_loop/amd/model.py`.
pub const INKLING2_LAYER_KEY_MAP = [_]InklingKeyPair{
    .{ .ckpt_suffix = "attn_norm.weight", .param_suffix = "input_layernorm.weight" },
    .{ .ckpt_suffix = "q_input_norm.weight", .param_suffix = "q_input_layernorm.weight" },
    .{ .ckpt_suffix = "k_input_norm.weight", .param_suffix = "k_input_layernorm.weight" },
    .{ .ckpt_suffix = "v_input_norm.weight", .param_suffix = "v_input_layernorm.weight" },
    .{ .ckpt_suffix = "mlp_norm.weight", .param_suffix = "post_attention_layernorm.weight" },
    .{ .ckpt_suffix = "attn_sconv.weight", .param_suffix = "post_attention_convolution.conv1d.weight" },
    .{ .ckpt_suffix = "mlp_sconv.weight", .param_suffix = "post_mlp_convolution.conv1d.weight" },
    .{ .ckpt_suffix = "attn.wq_du.weight", .param_suffix = "self_attn.q_proj.linear.weight" },
    .{ .ckpt_suffix = "attn.q_l2_clip.scale", .param_suffix = "self_attn.q_proj.norm.scale" },
    .{ .ckpt_suffix = "attn.wk_dv.weight", .param_suffix = "self_attn.k_proj.linear.weight" },
    .{ .ckpt_suffix = "attn.wv_dv.weight", .param_suffix = "self_attn.v_proj.linear.weight" },
    .{ .ckpt_suffix = "attn.wo_ud.weight", .param_suffix = "self_attn.o_proj.linear.weight" },
    .{ .ckpt_suffix = "attn.gate_attn.weight", .param_suffix = "self_attn.o_proj.gate_proj.weight" },
    .{ .ckpt_suffix = "attn.attn_sink_proj.weight", .param_suffix = "self_attn.sink_proj.weight" },
    .{ .ckpt_suffix = "attn.wr_du.weight", .param_suffix = "self_attn.relative_position_bias.linear.weight" },
    .{ .ckpt_suffix = "attn.rel_l2_clip.scale", .param_suffix = "self_attn.relative_position_bias.norm.scale" },
    .{ .ckpt_suffix = "attn.rel_logits_proj.proj", .param_suffix = "self_attn.relative_position_bias.proj" },
    .{ .ckpt_suffix = "attn.k_sconv.weight", .param_suffix = "self_attn.k_proj.sconv.conv1d.weight" },
    .{ .ckpt_suffix = "attn.v_sconv.weight", .param_suffix = "self_attn.v_proj.sconv.conv1d.weight" },
    .{ .ckpt_suffix = "attn.k_sconv.static_w", .param_suffix = "self_attn.k_proj.sconv.static_weight" },
    .{ .ckpt_suffix = "attn.v_sconv.static_w", .param_suffix = "self_attn.v_proj.sconv.static_weight" },
    .{ .ckpt_suffix = "attn.k_sconv.weight_proj", .param_suffix = "self_attn.k_proj.sconv.weight_proj.weight" },
    .{ .ckpt_suffix = "attn.v_sconv.weight_proj", .param_suffix = "self_attn.v_proj.sconv.weight_proj.weight" },
    .{ .ckpt_suffix = "mlp.gate.weight", .param_suffix = "mlp.gate.weight" },
    .{ .ckpt_suffix = "mlp.gate.bias", .param_suffix = "mlp.gate.e_score_correction_bias" },
    .{ .ckpt_suffix = "attn_res.attn_query", .param_suffix = "attn_res.attn_query" },
    .{ .ckpt_suffix = "attn_res.mlp_query", .param_suffix = "attn_res.mlp_query" },
};

pub fn canonicalizeInklingKey(ckpt_name: []const u8, out_buf: []u8) ![]const u8 {
    if (std.mem.eql(u8, ckpt_name, "model.llm.embed.weight")) return "embed_tokens.weight";
    if (std.mem.eql(u8, ckpt_name, "model.llm.embed_norm.weight")) return "embed_norm.weight";
    if (std.mem.eql(u8, ckpt_name, "model.llm.norm.weight")) return "norm.weight";
    if (std.mem.eql(u8, ckpt_name, "model.llm.unembed.weight")) return "lm_head.weight";
    if (std.mem.eql(u8, ckpt_name, "model.llm.attn_res.output_query")) return "attn_res.output_query";
    if (std.mem.eql(u8, ckpt_name, "model.llm.middle_cycle_cross_pass_queries")) return "middle_cycle_cross_pass_queries";
    if (std.mem.eql(u8, ckpt_name, "model.llm.middle_cycle_cross_pass_kv_queries")) return "middle_cycle_cross_pass_kv_queries";

    const layer_prefix = "model.llm.layers.";
    if (std.mem.startsWith(u8, ckpt_name, layer_prefix)) {
        const rest = ckpt_name[layer_prefix.len..];
        if (std.mem.indexOfScalar(u8, rest, '.')) |dot| {
            const layer_str = rest[0..dot];
            const tail = rest[dot + 1 ..];
            for (INKLING2_LAYER_KEY_MAP) |pair| {
                if (std.mem.eql(u8, tail, pair.ckpt_suffix)) {
                    return try std.fmt.bufPrint(out_buf, "model.layers.{s}.{s}", .{ layer_str, pair.param_suffix });
                }
            }
            return try std.fmt.bufPrint(out_buf, "model.layers.{s}.{s}", .{ layer_str, tail });
        }
    }
    return ckpt_name;
}

/// Ranks `0..min(vocab_size, rows)` tokens by row L2 norm of `mtp.w1` (`markov_w1`)
/// and returns up to `max_hot` unique token IDs sorted ascending.
pub fn computeHotVocabIdsFromMarkovW1(
    allocator: std.mem.Allocator,
    w1_f16: []const u16,
    cols: usize,
    vocab_size: u32,
    max_hot: usize,
) ![]u32 {
    if (cols == 0 or max_hot == 0) return error.InvalidArgument;
    const total_rows = w1_f16.len / cols;
    const n_rows = @min(total_rows, @as(usize, vocab_size));
    if (n_rows == 0) return error.InvalidArgument;
    const keep_n = @min(n_rows, max_hot);

    const ScoreIdx = struct {
        score: f64,
        tok: u32,
    };
    const scores = try allocator.alloc(ScoreIdx, n_rows);
    defer allocator.free(scores);

    for (0..n_rows) |r| {
        const row = w1_f16[r * cols ..][0..cols];
        var sum_sq: f64 = 0.0;
        for (row) |bits| {
            const fv: f32 = @floatCast(@as(f16, @bitCast(bits)));
            const fd: f64 = @floatCast(fv);
            sum_sq += fd * fd;
        }
        scores[r] = .{ .score = sum_sq, .tok = @intCast(r) };
    }

    std.mem.sort(ScoreIdx, scores, {}, struct {
        fn lessThan(_: void, a: ScoreIdx, b: ScoreIdx) bool {
            if (a.score != b.score) return a.score > b.score;
            return a.tok < b.tok;
        }
    }.lessThan);

    const out = try allocator.alloc(u32, keep_n);
    errdefer allocator.free(out);
    for (0..keep_n) |i| {
        out[i] = scores[i].tok;
    }
    std.mem.sort(u32, out, {}, std.sort.asc(u32));
    return out;
}

/// Locks `{out_pack_path}.lock`, packs into `{out_pack_path}.tmp.{pid}`, and
/// atomically renames onto `out_pack_path` so concurrent launches never see half-written packs.
pub fn packInkling2CheckpointAtomic(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    const lock = try model_pack.PackLock.acquire(allocator, out_pack_path);
    defer lock.release();

    if (model_pack.checkExistingPack(allocator, out_pack_path, 0, null)) |hdr| {
        return hdr;
    }

    const tmp_path_z = try model_pack.allocTmpPathZ(allocator, out_pack_path);
    defer allocator.free(tmp_path_z);
    errdefer _ = linux.unlink(tmp_path_z.ptr);

    const hdr = try packInkling2Checkpoint(allocator, model_dir, tmp_path_z, out);
    try model_pack.renameTmpOver(allocator, tmp_path_z, out_pack_path);
    return hdr;
}

/// Streams a complete Inkling-2-Mini HI2 v4.1 checkpoint (LLM + 24x128 split gate/up+down HI2 blobs + 23L ViT + 3L DSpark)
/// into an aligned SHA256-verified `.hix2pack` file using `< 400 MiB` peak host RAM.
pub fn packInkling2Checkpoint(
    allocator: std.mem.Allocator,
    model_dir: []const u8,
    out_pack_path: []const u8,
    out: anytype,
) !hix2pack.Hix2PackHeader {
    var cfgs = try model_pack.loadModelConfigs(allocator, model_dir, false);
    defer cfgs.deinit(allocator);
    const cfg_json_bytes = cfgs.cfg_json;
    const gen_json_bytes = cfgs.gen_json;
    const mc = cfgs.mc;
    try mc.validateKernelSupport();

    var dir = try st_dir.SafetensorsDir.open(allocator, model_dir);
    defer dir.deinit();

    const H: usize = @intCast(mc.hidden_size);
    const nh: usize = @intCast(mc.num_attention_heads);
    const nkv: usize = @intCast(mc.num_key_value_heads);
    const D: usize = @intCast(mc.head_dim);
    const d_rel: usize = @intCast(mc.d_rel);
    const rel_extent: usize = @intCast(mc.rel_extent);
    const q_ch: usize = nh * D;
    const kv_ch: usize = nkv * D;
    const inter: usize = @intCast(mc.intermediate_size);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const gate_rank: usize = @intCast(mc.loop_gate_rank);
    const num_layers: usize = @intCast(mc.num_hidden_layers);
    const msg_span: usize = @intCast(mc.loop_end - mc.loop_start);
    const sconv_k: usize = @intCast(mc.sconv_kernel_size);
    const padded_vocab: usize = @intCast(mc.padded_vocab_size);
    const vocab_size: usize = @intCast(mc.vocab_size);

    var specs = std.ArrayList(model_pack.PlanSpec).empty;
    defer model_pack.deinitPlanSpecs(allocator, &specs);
    const addPlan = model_pack.pushPlanSpec;

    // 1. LLM globals
    try addPlan(allocator, &specs, "embed_tokens.weight", .f16, &.{ padded_vocab, H });
    try addPlan(allocator, &specs, "embed_norm.weight", .f32, &.{H});
    try addPlan(allocator, &specs, "norm.weight", .f32, &.{H});
    try addPlan(allocator, &specs, "final_ar_q", .f32, &.{H});
    try addPlan(allocator, &specs, "msg_queries", .f32, &.{ msg_span, 4, H });
    try addPlan(allocator, &specs, "lm_head.weight", .f16, &.{ vocab_size, H });

    var nbuf: [256]u8 = undefined;
    var kbuf: [256]u8 = undefined;
    for (0..num_layers) |l| {
        const is_sliding = mc.isSlidingLayer(@intCast(l));
        const g_ar: usize = if (is_sliding) 1 else 3;
        const is_loop = mc.isLoopLayer(@intCast(l));

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_ar_q", .{l}), .f32, &.{ g_ar, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_ar_q", .{l}), .f32, &.{H});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.attn_norm_w", .{l}), .f32, &.{ g_ar, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.post_attn_norm_w", .{l}), .f32, &.{H});
        if (is_loop) {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qkv_msg_wd", .{l}), .f16, &.{ 3, gate_rank, 2 * H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qkv_msg_wf", .{l}), .f32, &.{ 3, H, gate_rank });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.qkv_msg_wg", .{l}), .f32, &.{ 3, H, gate_rank });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wd", .{l}), .f16, &.{ gate_rank, 2 * H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wf", .{l}), .f32, &.{ H, gate_rank });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wg", .{l}), .f32, &.{ H, gate_rank });
        }
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_q", .{l}), .f16, &.{ q_ch, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_k", .{l}), .f16, &.{ kv_ch, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_v", .{l}), .f16, &.{ kv_ch, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_gate", .{l}), .f16, &.{ q_ch, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_rel", .{l}), .f16, &.{ nh * d_rel, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_sink", .{l}), .f16, &.{ nh, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_o", .{l}), .f16, &.{ H, q_ch });
        if (!is_sliding) {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_dyn_k", .{l}), .f16, &.{ nkv * 4, H });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_dyn_v", .{l}), .f16, &.{ nkv * 4, H });
        }
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.q_scale", .{l}), .f32, &.{q_ch});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.rel_scale", .{l}), .f32, &.{nh * d_rel});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.rel_proj_t", .{l}), .f16, &.{ rel_extent, d_rel });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.k_conv_w", .{l}), .f32, &.{sconv_k * kv_ch});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.v_conv_w", .{l}), .f32, &.{sconv_k * kv_ch});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.post_attn_conv_w", .{l}), .f32, &.{sconv_k * H});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.post_mlp_conv_w", .{l}), .f32, &.{sconv_k * H});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w_router", .{l}), .f32, &.{ n_exp, H });
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.router_bias", .{l}), .f32, &.{n_exp});

        const gu_pref = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.gate_up", .{l});
        const w1_b = try hi2_blob.measureStackedHi2BlobBytes(&dir, gu_pref, mc.n_routed_experts, 2, 0, mc.hidden_size);
        const w3_b = try hi2_blob.measureStackedHi2BlobBytes(&dir, gu_pref, mc.n_routed_experts, 2, 1, mc.hidden_size);
        const dn_pref = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.down", .{l});
        const w2_b = try hi2_blob.measureStackedHi2BlobBytes(&dir, dn_pref, mc.n_routed_experts, 1, 0, mc.intermediate_size);

        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w1.hi2blob", .{l}), .u8, &.{@intCast(w1_b)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w3.hi2blob", .{l}), .u8, &.{@intCast(w3_b)});
        try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "L{d}.w2.hi2blob", .{l}), .u8, &.{@intCast(w2_b)});
    }

    // 2. ViT encoder plan
    const vd: usize = @intCast(mc.vis_hidden_size);
    const vm: usize = @intCast(mc.vis_projection_hidden_dim);
    const vis_layers: usize = @intCast(mc.vis_num_hidden_layers);
    const vis_pos_len: usize = @as(usize, mc.vis_posemb_grid_size) * @as(usize, mc.vis_posemb_grid_size);
    const vis_merge_sq: usize = @as(usize, mc.vis_adapter_merge_size) * @as(usize, mc.vis_adapter_merge_size);
    const vis_patch_raw: usize = 3 * @as(usize, mc.vis_native_patch_size) * @as(usize, mc.vis_native_patch_size);
    const vis_patch_cols: usize = ((vis_patch_raw + 63) / 64) * 64;
    const has_vis = (try dir.getTensor("model.visual.backbone.embeddings.patch_embedding.weight")) != null;
    if (has_vis) {
        try addPlan(allocator, &specs, "vis.patch_w", .f16, &.{ vd, vis_patch_cols });
        try addPlan(allocator, &specs, "vis.pos_emb", .f32, &.{ vis_pos_len, vd });
        try addPlan(allocator, &specs, "vis.cls", .f32, &.{vd});
        try addPlan(allocator, &specs, "vis.ln_pre_w", .f32, &.{vd});
        try addPlan(allocator, &specs, "vis.ln_pre_b", .f32, &.{vd});
        try addPlan(allocator, &specs, "vis.proj_in_w", .f16, &.{ vm, vis_merge_sq * vd });
        try addPlan(allocator, &specs, "vis.proj_out_w", .f16, &.{ H, vm });
        for (0..vis_layers) |vl| {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_w", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_b", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_w", .{vl}), .f16, &.{ 3 * vd, vd });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_b", .{vl}), .f32, &.{3 * vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_w", .{vl}), .f16, &.{ vd, vd });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_b", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls1_gamma", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_w", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_b", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_w", .{vl}), .f16, &.{ vm, vd });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_b", .{vl}), .f32, &.{vm});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_w", .{vl}), .f16, &.{ vd, vm });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_b", .{vl}), .f32, &.{vd});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls2_gamma", .{vl}), .f32, &.{vd});
        }
    }

    // 3. DSpark plan
    const mr: usize = @intCast(mc.mtp_markov_rank);
    const mi: usize = @intCast(mc.mtp_intermediate_size);
    const mtp_layers: usize = @intCast(mc.mtp_num_hidden_layers);
    const mtp_d: usize = @intCast(mc.mtp_head_dim);
    const mtp_q_ch: usize = @as(usize, mc.mtp_num_attention_heads) * mtp_d;
    const mtp_kv_ch: usize = @as(usize, mc.mtp_num_key_value_heads) * mtp_d;
    const mtp_h: usize = @intCast(mc.mtp_hidden_size);
    const has_mtp = (dir.mtp_file != null);
    if (has_mtp) {
        try addPlan(allocator, &specs, "mtp.fuse_weight", .f32, &.{ 4, 4 });
        try addPlan(allocator, &specs, "mtp.dflare_backbone_w", .f16, &.{ mtp_layers, mtp_h });
        try addPlan(allocator, &specs, "mtp.dflare_markov_w", .f16, &.{mtp_h});
        try addPlan(allocator, &specs, "mtp.mask_embed", .f16, &.{mtp_h});
        try addPlan(allocator, &specs, "mtp.norm_w", .f16, &.{mtp_h});
        try addPlan(allocator, &specs, "mtp.w1", .f16, &.{ padded_vocab, mr });
        const draft_k: usize = @min(vocab_size, DEFAULT_DRAFT_VOCAB_SIZE);
        try addPlan(allocator, &specs, "mtp.draft_vocab_ids", .u32, &.{draft_k});
        try addPlan(allocator, &specs, "mtp.rnn_wt", .f16, &.{ 2 * mr, 3 * mr });
        try addPlan(allocator, &specs, "mtp.rnn_wh", .f16, &.{ 3 * mr, mtp_h });
        try addPlan(allocator, &specs, "mtp.rnn_wf", .f16, &.{ 3 * mr, mtp_h });
        try addPlan(allocator, &specs, "mtp.rnn_bias", .f32, &.{3 * mr});
        try addPlan(allocator, &specs, "mtp.hidden_out_w", .f16, &.{ mtp_h, mr });
        try addPlan(allocator, &specs, "mtp.hidden_out_b", .f32, &.{mtp_h});
        for (0..mtp_layers) |dl| {
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.input_ln_w", .{dl}), .f16, &.{mtp_h});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.post_ln_w", .{dl}), .f16, &.{mtp_h});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.qkv_w", .{dl}), .f16, &.{ mtp_q_ch + 2 * mtp_kv_ch, mtp_h });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kvctx_w", .{dl}), .f16, &.{ 2 * mtp_kv_ch, mtp_h });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.o_w", .{dl}), .f16, &.{ mtp_h, mtp_q_ch });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.q_norm_w", .{dl}), .f16, &.{mtp_d});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.k_norm_w", .{dl}), .f16, &.{mtp_d});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kctx_norm_w", .{dl}), .f16, &.{mtp_d});
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.gate_up_w", .{dl}), .f16, &.{ 2 * mi, mtp_h });
            try addPlan(allocator, &specs, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.down_w", .{dl}), .f16, &.{ mtp_h, mi });
        }
    }

    if (cfg_json_bytes) |b| try addPlan(allocator, &specs, "meta.config_json", .u8, &.{b.len});
    if (gen_json_bytes) |gb| try addPlan(allocator, &specs, "meta.generation_config_json", .u8, &.{gb.len});

    // Build PackPlanItem slice with exact byte lengths for PackStreamWriter.begin.
    const plan_items = try model_pack.allocPlanItems(allocator, specs.items);
    defer allocator.free(plan_items);

    const meta = hix2pack.ModelMeta{
        .tp_world = 1,
        .tp_rank = 0,
        .hidden_size = @intCast(H),
        .num_layers = @intCast(num_layers),
        .vocab_size = @intCast(vocab_size),
        .n_experts = @intCast(n_exp),
        .intermediate_size = @intCast(inter),
        .flags = (@as(u32, if (has_vis) 1 else 0)) | (@as(u32, if (has_mtp) 2 else 0)) | 4 | hix2pack.PACK_FLAG_SINGLE_COPY_MOE, // bit2=split_w13, bit3=single_copy_moe
    };

    var sw = try hix2pack.PackStreamWriter.begin(allocator, out_pack_path, meta, plan_items);
    defer sw.deinit();

    const writeConv = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, sd: *st_dir.SafetensorsDir, src_k: []const u8, dst_k: []const u8, dt: st.DType) !void {
            const b = try st_dir.tensorBytesConverted(al, try st_dir.getTensorReq(sd, src_k), dt);
            defer al.free(b);
            try writer.writeNextEntry(dst_k, b);
        }
    }.go;

    const writeStacked = struct {
        fn go(al: std.mem.Allocator, writer: *hix2pack.PackStreamWriter, sd: *st_dir.SafetensorsDir, src_keys: []const []const u8, dst_k: []const u8, dt: st.DType) !void {
            var chunks = try al.alloc([]align(64) u8, src_keys.len);
            var inited: usize = 0;
            defer {
                for (0..inited) |i| al.free(chunks[i]);
                al.free(chunks);
            }
            var tot: usize = 0;
            for (src_keys, 0..) |sk, i| {
                chunks[i] = try st_dir.tensorBytesConverted(al, try st_dir.getTensorReq(sd, sk), dt);
                inited = i + 1;
                tot += chunks[i].len;
            }
            const joined = try al.alloc(u8, tot);
            defer al.free(joined);
            var off: usize = 0;
            for (chunks) |c| {
                @memcpy(joined[off..][0..c.len], c);
                off += c.len;
            }
            try writer.writeNextEntry(dst_k, joined);
        }
    }.go;

    try out.print("[pack] writing {d} entries to {s}...\n", .{ specs.items.len, out_pack_path });
    try out.flush();

    try writeConv(allocator, &sw, &dir, "model.language_model.embed_tokens.weight", "embed_tokens.weight", .f16);
    try writeConv(allocator, &sw, &dir, "model.language_model.embed_tokens.embed_norm.weight", "embed_norm.weight", .f32);
    try writeConv(allocator, &sw, &dir, "model.language_model.norm.weight", "norm.weight", .f32);
    try writeConv(allocator, &sw, &dir, "model.language_model.final_input.query", "final_ar_q", .f32);
    try writeConv(allocator, &sw, &dir, "model.language_model.message_input.query", "msg_queries", .f32);
    try writeConv(allocator, &sw, &dir, "lm_head.weight", "lm_head.weight", .f16);

    var sbuf0: [256]u8 = undefined;
    var sbuf1: [256]u8 = undefined;
    var sbuf2: [256]u8 = undefined;
    for (0..num_layers) |l| {
        const is_sliding = mc.isSlidingLayer(@intCast(l));
        const is_loop = mc.isLoopLayer(@intCast(l));

        if (l == 0) {
            const z = try allocator.alloc(u8, H * 4);
            defer allocator.free(z);
            @memset(z, 0);
            try sw.writeNextEntry("L0.attn_ar_q", z);
        } else {
            try writeConv(
                allocator,
                &sw,
                &dir,
                try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.attention_input.query", .{l}),
                try std.fmt.bufPrint(&nbuf, "L{d}.attn_ar_q", .{l}),
                .f32,
            );
        }
        try writeConv(
            allocator,
            &sw,
            &dir,
            try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp_input.query", .{l}),
            try std.fmt.bufPrint(&nbuf, "L{d}.mlp_ar_q", .{l}),
            .f32,
        );
        if (is_sliding) {
            try writeConv(
                allocator,
                &sw,
                &dir,
                try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.input_layernorm.weight", .{l}),
                try std.fmt.bufPrint(&nbuf, "L{d}.attn_norm_w", .{l}),
                .f32,
            );
        } else {
            const ks = [_][]const u8{
                try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.q_input_layernorm.weight", .{l}),
                try std.fmt.bufPrint(&sbuf1, "model.language_model.layers.{d}.k_input_layernorm.weight", .{l}),
                try std.fmt.bufPrint(&sbuf2, "model.language_model.layers.{d}.v_input_layernorm.weight", .{l}),
            };
            try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "L{d}.attn_norm_w", .{l}), .f32);
        }
        try writeConv(
            allocator,
            &sw,
            &dir,
            try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{l}),
            try std.fmt.bufPrint(&nbuf, "L{d}.post_attn_norm_w", .{l}),
            .f32,
        );
        if (is_loop) {
            inline for (.{
                .{ "down_proj.weight", "qkv_msg_wd", st.DType.f16 },
                .{ "forget_gate_proj.weight", "qkv_msg_wf", st.DType.f32 },
                .{ "message_gate_proj.weight", "qkv_msg_wg", st.DType.f32 },
            }) |pair| {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.q_message_gate.{s}", .{ l, pair[0] }),
                    try std.fmt.bufPrint(&sbuf1, "model.language_model.layers.{d}.k_message_gate.{s}", .{ l, pair[0] }),
                    try std.fmt.bufPrint(&sbuf2, "model.language_model.layers.{d}.v_message_gate.{s}", .{ l, pair[0] }),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "L{d}.{s}", .{ l, pair[1] }), pair[2]);
            }
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp_message_gate.down_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wd", .{l}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp_message_gate.forget_gate_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wf", .{l}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp_message_gate.message_gate_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.mlp_msg_wg", .{l}), .f32);
        }

        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.q_proj.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_q", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.k_proj.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_k", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.v_proj.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_v", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.o_proj.gate_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_gate", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.relative_position_bias.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_rel", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.sink_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_sink", .{l}), .f16);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.o_proj.linear.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_o", .{l}), .f16);
        if (!is_sliding) {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.k_proj.sconv.weight_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_dyn_k", .{l}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.v_proj.sconv.weight_proj.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_dyn_v", .{l}), .f16);
        }
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.q_proj.norm.scale", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.q_scale", .{l}), .f32);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.relative_position_bias.norm.scale", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.rel_scale", .{l}), .f32);

        // Transpose relative_position_bias.proj [d_rel=16, rel_extent=1024] -> [1024, 16] F16
        {
            const rp_raw = try st_dir.tensorBytesConverted(allocator, try st_dir.getTensorReq(&dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.relative_position_bias.proj", .{l})), .f16);
            defer allocator.free(rp_raw);
            const rp_t = try allocator.alloc(u16, rel_extent * d_rel);
            defer allocator.free(rp_t);
            const rp_src = std.mem.bytesAsSlice(u16, rp_raw);
            for (0..d_rel) |r_i| {
                for (0..rel_extent) |c_i| {
                    rp_t[c_i * d_rel + r_i] = rp_src[r_i * rel_extent + c_i];
                }
            }
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.rel_proj_t", .{l}), std.mem.sliceAsBytes(rp_t));
        }

        if (is_sliding) {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.k_proj.sconv.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.k_conv_w", .{l}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.v_proj.sconv.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.v_conv_w", .{l}), .f32);
        } else {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.k_proj.sconv.static_weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.k_conv_w", .{l}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.self_attn.v_proj.sconv.static_weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.v_conv_w", .{l}), .f32);
        }
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.post_attention_convolution.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.post_attn_conv_w", .{l}), .f32);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.post_mlp_convolution.conv1d.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.post_mlp_conv_w", .{l}), .f32);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp.gate.weight", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.w_router", .{l}), .f32);
        try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.language_model.layers.{d}.mlp.gate.e_score_correction_bias", .{l}), try std.fmt.bufPrint(&nbuf, "L{d}.router_bias", .{l}), .f32);

        const gu_pref = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.gate_up", .{l});
        {
            const b1 = try hi2_blob.buildStackedHi2Blob(allocator, &dir, gu_pref, mc.n_routed_experts, 2, 0, mc.hidden_size, 0);
            defer allocator.free(b1);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.w1.hi2blob", .{l}), b1);
        }
        {
            const b3 = try hi2_blob.buildStackedHi2Blob(allocator, &dir, gu_pref, mc.n_routed_experts, 2, 1, mc.hidden_size, @intCast(mc.intermediate_size));
            defer allocator.free(b3);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.w3.hi2blob", .{l}), b3);
        }
        const dn_pref = try std.fmt.bufPrint(&kbuf, "model.language_model.layers.{d}.mlp.experts.down", .{l});
        {
            const b2 = try hi2_blob.buildStackedHi2Blob(allocator, &dir, dn_pref, mc.n_routed_experts, 1, 0, mc.intermediate_size, 0);
            defer allocator.free(b2);
            try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "L{d}.w2.hi2blob", .{l}), b2);
        }
        try out.print("[pack] layer {d}/{d} done\n", .{ l + 1, num_layers });
        try out.flush();
    }

    if (has_vis) {
        {
            const pw_raw = try st_dir.tensorBytesConverted(allocator, try st_dir.getTensorReq(&dir, "model.visual.backbone.embeddings.patch_embedding.weight"), .f16);
            defer allocator.free(pw_raw);
            const pw_src = std.mem.bytesAsSlice(u16, pw_raw);
            const pw_pad = try allocator.alloc(u16, vd * vis_patch_cols);
            defer allocator.free(pw_pad);
            @memset(pw_pad, 0);
            for (0..vd) |r_i| {
                @memcpy(pw_pad[r_i * vis_patch_cols ..][0..vis_patch_raw], pw_src[r_i * vis_patch_raw ..][0..vis_patch_raw]);
            }
            try sw.writeNextEntry("vis.patch_w", std.mem.sliceAsBytes(pw_pad));
        }
        try writeConv(allocator, &sw, &dir, "model.visual.backbone.embeddings.position_embedding", "vis.pos_emb", .f32);
        {
            const ce_raw = try st_dir.tensorBytesConverted(allocator, try st_dir.getTensorReq(&dir, "model.visual.backbone.embeddings.class_embedding"), .f32);
            defer allocator.free(ce_raw);
            const cp_raw = try st_dir.tensorBytesConverted(allocator, try st_dir.getTensorReq(&dir, "model.visual.backbone.embeddings.cls_position_embedding"), .f32);
            defer allocator.free(cp_raw);
            const ce = std.mem.bytesAsSlice(f32, ce_raw);
            const cp = std.mem.bytesAsSlice(f32, cp_raw);
            const cls_out = try allocator.alloc(f32, vd);
            defer allocator.free(cls_out);
            for (0..vd) |i| cls_out[i] = ce[i] + cp[i];
            try sw.writeNextEntry("vis.cls", std.mem.sliceAsBytes(cls_out));
        }
        try writeConv(allocator, &sw, &dir, "model.visual.backbone.ln_pre.weight", "vis.ln_pre_w", .f32);
        try writeConv(allocator, &sw, &dir, "model.visual.backbone.ln_pre.bias", "vis.ln_pre_b", .f32);
        try writeConv(allocator, &sw, &dir, "model.visual.proj_in.weight", "vis.proj_in_w", .f16);
        try writeConv(allocator, &sw, &dir, "model.visual.proj_out.weight", "vis.proj_out_w", .f16);
        for (0..vis_layers) |vl| {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_1.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_w", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_1.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln1_b", .{vl}), .f32);
            {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.q_proj.weight", .{vl}),
                    try std.fmt.bufPrint(&sbuf1, "model.visual.backbone.layers.{d}.self_attn.k_proj.weight", .{vl}),
                    try std.fmt.bufPrint(&sbuf2, "model.visual.backbone.layers.{d}.self_attn.v_proj.weight", .{vl}),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_w", .{vl}), .f16);
            }
            {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.q_proj.bias", .{vl}),
                    try std.fmt.bufPrint(&sbuf1, "model.visual.backbone.layers.{d}.self_attn.k_proj.bias", .{vl}),
                    try std.fmt.bufPrint(&sbuf2, "model.visual.backbone.layers.{d}.self_attn.v_proj.bias", .{vl}),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "vis.L{d}.qkv_b", .{vl}), .f32);
            }
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.out_proj.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_w", .{vl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.self_attn.out_proj.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.o_b", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ls_1.gamma", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls1_gamma", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_2.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_w", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ln_2.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ln2_b", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_fc.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_w", .{vl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_fc.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.fc_b", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_proj.weight", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_w", .{vl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.mlp.c_proj.bias", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.proj_b", .{vl}), .f32);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "model.visual.backbone.layers.{d}.ls_2.gamma", .{vl}), try std.fmt.bufPrint(&nbuf, "vis.L{d}.ls2_gamma", .{vl}), .f32);
        }
        try out.print("[pack] ViT {d}L done\n", .{vis_layers});
        try out.flush();
    }

    if (has_mtp) {
        try writeConv(allocator, &sw, &dir, "fuse_weight", "mtp.fuse_weight", .f32);
        {
            var dks = try allocator.alloc([]const u8, mtp_layers);
            defer allocator.free(dks);
            var dks_buf = try allocator.alloc([]u8, mtp_layers);
            defer {
                for (dks_buf) |b| allocator.free(b);
                allocator.free(dks_buf);
            }
            for (0..mtp_layers) |dl| {
                dks_buf[dl] = try std.fmt.allocPrint(allocator, "layers.{d}.dflare_norm.weight", .{dl});
                dks[dl] = dks_buf[dl];
            }
            try writeStacked(allocator, &sw, &dir, dks, "mtp.dflare_backbone_w", .f16);
        }
        try writeConv(allocator, &sw, &dir, "markov_head.dflare_norm.weight", "mtp.dflare_markov_w", .f16);
        try writeConv(allocator, &sw, &dir, "mask_embed", "mtp.mask_embed", .f16);
        try writeConv(allocator, &sw, &dir, "norm.weight", "mtp.norm_w", .f16);
        {
            const w1_u16 = try st_dir.loadTensorAsF16U16(allocator, &dir, "markov_head.markov_w1.weight");
            defer allocator.free(w1_u16);
            try sw.writeNextEntry("mtp.w1", std.mem.sliceAsBytes(w1_u16));
            const w1_res = (try dir.getTensor("markov_head.markov_w1.weight")).?;
            const w1_cols: usize = if (w1_res.meta.ndim >= 2) @intCast(w1_res.meta.shape[1]) else 256;
            const draft_ids = try computeHotVocabIdsFromMarkovW1(
                allocator,
                w1_u16,
                w1_cols,
                @intCast(vocab_size),
                DEFAULT_DRAFT_VOCAB_SIZE,
            );
            defer allocator.free(draft_ids);
            try sw.writeNextEntry("mtp.draft_vocab_ids", std.mem.sliceAsBytes(draft_ids));
        }

        // Split markov_head.rnn_proj.weight [3R, 2R+2H] -> rnn_wt [2R, 3R], rnn_wh [3R, H], rnn_wf [3R, H]
        {
            const rp_raw = try st_dir.tensorBytesConverted(allocator, try st_dir.getTensorReq(&dir, "markov_head.rnn_proj.weight"), .f16);
            defer allocator.free(rp_raw);
            const rp = std.mem.bytesAsSlice(u16, rp_raw);
            const cols_tot = 2 * mr + 2 * mtp_h;

            const wt = try allocator.alloc(u16, (2 * mr) * (3 * mr));
            defer allocator.free(wt);
            for (0..(3 * mr)) |r_i| {
                for (0..(2 * mr)) |c_i| {
                    wt[c_i * (3 * mr) + r_i] = rp[r_i * cols_tot + c_i];
                }
            }
            try sw.writeNextEntry("mtp.rnn_wt", std.mem.sliceAsBytes(wt));

            const wh = try allocator.alloc(u16, (3 * mr) * mtp_h);
            defer allocator.free(wh);
            const wf = try allocator.alloc(u16, (3 * mr) * mtp_h);
            defer allocator.free(wf);
            for (0..(3 * mr)) |r_i| {
                @memcpy(wh[r_i * mtp_h ..][0..mtp_h], rp[r_i * cols_tot + 2 * mr ..][0..mtp_h]);
                @memcpy(wf[r_i * mtp_h ..][0..mtp_h], rp[r_i * cols_tot + 2 * mr + mtp_h ..][0..mtp_h]);
            }
            try sw.writeNextEntry("mtp.rnn_wh", std.mem.sliceAsBytes(wh));
            try sw.writeNextEntry("mtp.rnn_wf", std.mem.sliceAsBytes(wf));
        }

        try writeConv(allocator, &sw, &dir, "markov_head.rnn_proj.bias", "mtp.rnn_bias", .f32);
        try writeConv(allocator, &sw, &dir, "markov_head.hidden_out.weight", "mtp.hidden_out_w", .f16);
        try writeConv(allocator, &sw, &dir, "markov_head.hidden_out.bias", "mtp.hidden_out_b", .f32);

        for (0..mtp_layers) |dl| {
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.input_layernorm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.input_ln_w", .{dl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.post_attention_layernorm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.post_ln_w", .{dl}), .f16);
            {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.q_proj.weight", .{dl}),
                    try std.fmt.bufPrint(&sbuf1, "layers.{d}.self_attn.k_proj.weight", .{dl}),
                    try std.fmt.bufPrint(&sbuf2, "layers.{d}.self_attn.v_proj.weight", .{dl}),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.qkv_w", .{dl}), .f16);
            }
            {
                const ks = [_][]const u8{
                    try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.k_proj_ctx.weight", .{dl}),
                    try std.fmt.bufPrint(&sbuf1, "layers.{d}.self_attn.v_proj_ctx.weight", .{dl}),
                };
                try writeStacked(allocator, &sw, &dir, &ks, try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kvctx_w", .{dl}), .f16);
            }
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.o_proj.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.o_w", .{dl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.q_norm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.q_norm_w", .{dl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.k_norm.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.k_norm_w", .{dl}), .f16);
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.self_attn.k_norm_ctx.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.kctx_norm_w", .{dl}), .f16);

            // Interleaved gate_up [2*mi, H]: row 2*r = gate[r], row 2*r+1 = up[r]
            {
                const g_raw = try st_dir.tensorBytesConverted(allocator, try st_dir.getTensorReq(&dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.mlp.gate_proj.weight", .{dl})), .f16);
                defer allocator.free(g_raw);
                const u_raw = try st_dir.tensorBytesConverted(allocator, try st_dir.getTensorReq(&dir, try std.fmt.bufPrint(&sbuf1, "layers.{d}.mlp.up_proj.weight", .{dl})), .f16);
                defer allocator.free(u_raw);
                const g16 = std.mem.bytesAsSlice(u16, g_raw);
                const u16s = std.mem.bytesAsSlice(u16, u_raw);
                const gu = try allocator.alloc(u16, 2 * mi * mtp_h);
                defer allocator.free(gu);
                for (0..mi) |r_i| {
                    @memcpy(gu[(2 * r_i) * mtp_h ..][0..mtp_h], g16[r_i * mtp_h ..][0..mtp_h]);
                    @memcpy(gu[(2 * r_i + 1) * mtp_h ..][0..mtp_h], u16s[r_i * mtp_h ..][0..mtp_h]);
                }
                try sw.writeNextEntry(try std.fmt.bufPrint(&nbuf, "mtp.L{d}.gate_up_w", .{dl}), std.mem.sliceAsBytes(gu));
            }
            try writeConv(allocator, &sw, &dir, try std.fmt.bufPrint(&sbuf0, "layers.{d}.mlp.down_proj.weight", .{dl}), try std.fmt.bufPrint(&nbuf, "mtp.L{d}.down_w", .{dl}), .f16);
        }
        try out.print("[pack] DSpark {d}L done\n", .{mtp_layers});
        try out.flush();
    }

    if (cfg_json_bytes) |b| try sw.writeNextEntry("meta.config_json", b);
    if (gen_json_bytes) |gb| try sw.writeNextEntry("meta.generation_config_json", gb);

    const hdr = try sw.finish();
    try out.print("[PASS] pack_inkling2_checkpoint ({s}): entries={d} payload={d:.2} GiB sha256_ok=true\n", .{
        out_pack_path,
        hdr.num_entries,
        @as(f64, @floatFromInt(hdr.payload_bytes)) / (1024.0 * 1024.0 * 1024.0),
    });
    try out.flush();
    return hdr;
}

/// Packs tensors discovered in a multi-shard `SafetensorsDir` into `.hix2pack` using canonical key names.
pub fn packFromSafetensorsDir(
    allocator: std.mem.Allocator,
    dir: *st_dir.SafetensorsDir,
    out_pack_path: []const u8,
    meta: hix2pack.ModelMeta,
) !hix2pack.Hix2PackHeader {
    var key_list = std.ArrayList([]const u8).empty;
    defer key_list.deinit(allocator);
    var it = dir.key_to_shard.keyIterator();
    while (it.next()) |kp| try key_list.append(allocator, kp.*);
    if (dir.mtp_file) |mf| {
        for (mf.tensors) |tm| try key_list.append(allocator, tm.name);
    }

    std.mem.sort([]const u8, key_list.items, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lessThan);

    var items = try allocator.alloc(hix2pack.PackWriteItem, key_list.items.len);
    var names_alloc = try allocator.alloc([]u8, key_list.items.len);
    var conv_allocs = try allocator.alloc(?[]u8, key_list.items.len);
    @memset(conv_allocs, null);
    defer {
        for (names_alloc) |n| allocator.free(n);
        allocator.free(names_alloc);
        for (conv_allocs) |opt_c| {
            if (opt_c) |c| allocator.free(c);
        }
        allocator.free(conv_allocs);
        allocator.free(items);
    }

    var canon_buf: [256]u8 = undefined;
    for (key_list.items, 0..) |orig_key, i| {
        const res = (try dir.getTensor(orig_key)).?;
        const canon = try canonicalizeInklingKey(orig_key, &canon_buf);
        names_alloc[i] = try allocator.dupe(u8, canon);
        if (res.meta.dtype == .bf16) {
            const f16_sl = try util.common.bf16BytesToF16(allocator, res.bytes);
            const raw_b: []u8 = @ptrCast(f16_sl);
            conv_allocs[i] = raw_b;
            items[i] = .{
                .name = names_alloc[i],
                .dtype = .f16,
                .shape = res.meta.shapeSlice(),
                .data = raw_b,
            };
        } else {
            items[i] = .{
                .name = names_alloc[i],
                .dtype = res.meta.dtype,
                .shape = res.meta.shapeSlice(),
                .data = res.bytes,
            };
        }
    }

    return try hix2pack.writePackFile(allocator, out_pack_path, meta, items);
}

test "inkling2 canonical key map and bf16 conversion" {
    const allocator = std.testing.allocator;
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("embed_tokens.weight", try canonicalizeInklingKey("model.llm.embed.weight", &buf));
    try std.testing.expectEqualStrings(
        "model.layers.11.self_attn.q_proj.linear.weight",
        try canonicalizeInklingKey("model.llm.layers.11.attn.wq_du.weight", &buf),
    );
    try std.testing.expectEqualStrings(
        "model.layers.5.post_attention_convolution.conv1d.weight",
        try canonicalizeInklingKey("model.llm.layers.5.attn_sconv.weight", &buf),
    );

    const one_bf16: u16 = 0x3F80;
    var raw: [2]u8 = undefined;
    std.mem.writeInt(u16, &raw, one_bf16, .little);
    const f16s = try util.common.bf16BytesToF16(allocator, &raw);
    defer allocator.free(f16s);
    try std.testing.expectEqual(@as(u16, 0x3C00), f16s[0]);
}

test "computeHotVocabIdsFromMarkovW1 ranks rows within vocab_size and excludes padding" {
    const allocator = std.testing.allocator;
    const vals = [_]f16{
        0.1, 0.1, // row 0: 0.02
        2.0, 1.0, // row 1: 5.0
        0.2, 0.2, // row 2: 0.08
        1.5, 1.5, // row 3: 4.5
        3.0, 0.0, // row 4: 9.0
        99.0, 99.0, // row 5: padding >= vocab_size
    };
    var bits: [vals.len]u16 = undefined;
    for (vals, 0..) |v, i| bits[i] = @bitCast(v);

    const hot = try computeHotVocabIdsFromMarkovW1(allocator, &bits, 2, 5, 3);
    defer allocator.free(hot);
    try std.testing.expectEqualSlices(u32, &.{ 1, 3, 4 }, hot);
}
