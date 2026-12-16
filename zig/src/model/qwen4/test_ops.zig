const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const model_config = @import("../../loader/model_config.zig");
const qwen4_cfg = @import("config.zig");
const ngram = @import("ngram.zig");
const qsa_kvstream = @import("qsa_kvstream.zig");

pub const Qwen4TestKernels = @import("runner.zig").Qwen4Kernels;

pub fn loadQwen4TestKernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !Qwen4TestKernels {
    return @import("runner.zig").loadQwen4KernelsForDev(allocator, io, device, hsaco_dir, 0);
}

pub const xs32 = util.common.xs32;
pub const fillDetF16 = util.common.fillDetF16;
pub const fillSmallF16 = util.common.fillSmallF16;

const ErrStats = util.common.ErrorStats;
const compareF16VsF64 = util.common.compareF16VsF64;
const compareF32VsF64 = util.common.compareF32VsF64;
const roundF16F64 = util.common.roundF16;

fn gemmaRmsNormF64(x: []const f64, w_f16: []const u16, out: []f64, eps: f64) void {
    var sq: f64 = 0.0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| {
        const gw = 1.0 + util.common.f16BitsToF64(w_f16[i]);
        out[i] = roundF16F64((x[i] * inv) * gw);
    }
}

fn plainRmsNormF64(x: []const f64, w_f16: []const u16, out: []f64, eps: f64) void {
    var sq: f64 = 0.0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + eps);
    for (0..x.len) |i| {
        out[i] = (x[i] * inv) * util.common.f16BitsToF64(w_f16[i]);
    }
}

fn partialNeoxRopeInplaceF64(x: []f64, pos: u32, rotary_dim: usize, rope_theta: f64) void {
    const half = rotary_dim / 2;
    const pf: f64 = @floatFromInt(pos);
    const rdf: f64 = @floatFromInt(rotary_dim);
    for (0..half) |j| {
        const freq = std.math.pow(f64, rope_theta, -2.0 * @as(f64, @floatFromInt(j)) / rdf);
        const ang = pf * freq;
        const cs = @cos(ang);
        const sn = @sin(ang);
        const a = x[j];
        const b = x[j + half];
        x[j] = roundF16F64(a * cs - b * sn);
        x[j + half] = roundF16F64(a * sn + b * cs);
    }
    for (rotary_dim..x.len) |j| x[j] = roundF16F64(x[j]);
}

fn submitDenseMatmul(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: ?*hal.Signal,
    kern: hal.KernelDesc,
    x_va: u64,
    w_va: u64,
    out_va: u64,
    m_tokens: u32,
    n_rows: u32,
    k_cols: u32,
) !void {
    const args = abi.Hix2DenseGemvArgs{
        .x_va = x_va,
        .w_va = w_va,
        .out_f16_va = out_va,
        .out_f32_va = 0,
        .m_tokens = m_tokens,
        .n_rows = n_rows,
        .k_cols = k_cols,
        .use_slc = 0,
    };
    try device.submitKernel(q, kern, .{ (n_rows + 1) / 2, m_tokens, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&args), sig);
}

fn denseMatmulF64(x: []const f64, w_f16: []const u16, out: []f64, m: usize, n: usize, k: usize) void {
    for (0..m) |t| {
        for (0..n) |r| {
            var acc: f64 = 0.0;
            for (0..k) |c| {
                acc += x[t * k + c] * util.common.f16BitsToF64(w_f16[r * k + c]);
            }
            out[t * n + r] = roundF16F64(acc);
        }
    }
}

fn f16SliceToF64(src: []const u16, dst: []f64) void {
    for (src, dst) |u, *d| d.* = util.common.f16BitsToF64(u);
}

fn cosineSimilarityF16(a: []const u16, b: []const u16) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |ua, ub| {
        const fa = util.common.f16BitsToF64(ua);
        const fb = util.common.f16BitsToF64(ub);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    const denom = @sqrt(na) * @sqrt(nb);
    return if (denom > 0.0) dot / denom else 0.0;
}

// ---------------------------------------------------------------------------
// 1. HyperConnections (expand + mix + combine + final mixer)
// ---------------------------------------------------------------------------
fn testHcSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    m_tokens: u32,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const H: usize = 2048;
    const HC: usize = 4;
    const HCH: usize = HC * H;
    const R_hc: usize = 256;
    const M: usize = m_tokens;

    const x_h = try allocator.alloc(u16, M * H);
    defer allocator.free(x_h);
    const sub_h = try allocator.alloc(u16, M * H);
    defer allocator.free(sub_h);
    const hc_nw = try allocator.alloc(u16, HCH);
    defer allocator.free(hc_nw);
    const w_down = try allocator.alloc(u16, R_hc * HCH);
    defer allocator.free(w_down);
    const w_up = try allocator.alloc(u16, HCH * R_hc);
    defer allocator.free(w_up);
    const w_inj = try allocator.alloc(u16, HC * HCH);
    defer allocator.free(w_inj);
    const mix_nw = try allocator.alloc(u16, HCH);
    defer allocator.free(mix_nw);
    const mix_down = try allocator.alloc(u16, R_hc * HCH);
    defer allocator.free(mix_down);
    const mix_up = try allocator.alloc(u16, HCH * R_hc);
    defer allocator.free(mix_up);

    fillDetF16(x_h, 0x101 + m_tokens, 0.012);
    fillDetF16(sub_h, 0x102 + m_tokens, 0.010);
    fillSmallF16(hc_nw, 0x103, 0.0, 0.004);
    fillDetF16(w_down, 0x104, 0.002);
    fillDetF16(w_up, 0x105, 0.004);
    fillDetF16(w_inj, 0x106, 0.003);
    fillSmallF16(mix_nw, 0x107, 0.0, 0.004);
    fillDetF16(mix_down, 0x108, 0.002);
    fillDetF16(mix_up, 0x109, 0.004);

    const x_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 128);
    const sub_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sub_h), 128);
    const hc_nw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(hc_nw), 128);
    const w_down_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_down), 128);
    const w_up_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_up), 128);
    const w_inj_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_inj), 128);
    const mix_nw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(mix_nw), 128);
    const mix_down_d = try arena.allocUpload(device, std.mem.sliceAsBytes(mix_down), 128);
    const mix_up_d = try arena.allocUpload(device, std.mem.sliceAsBytes(mix_up), 128);

    const s_d = try arena.alloc(M * HCH * 2, 128);
    const s_hat_d = try arena.alloc(M * HCH * 2, 128);
    const u_d = try arena.alloc(M * R_hc * 2, 128);
    const g_log_d = try arena.alloc(M * HCH * 2, 128);
    const inj_d = try arena.alloc(M * HC * 2, 128);
    const blk_in_d = try arena.alloc(M * H * 2, 128);
    const final_d = try arena.alloc(M * H * 2, 128);

    // Expand -> Norm -> W_down -> silu_div -> W_up -> gate_mix + W_inj -> combine -> final mixer
    const a_exp = abi.Hix2Qwen4HcExpandArgs{ .x_va = x_d.va, .out_va = s_d.va, .m_tokens = m_tokens, .hidden_size = H, .hc_count = HC, .pad = 0 };
    try device.submitKernel(q, k.hc_expand, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_exp), null);

    const a_n1 = abi.Hix2Qwen4HcNormArgs{ .x_va = s_d.va, .weight_va = hc_nw_d.va, .out_va = s_hat_d.va, .m_tokens = m_tokens, .hidden_size = H, .hc_count = HC, .eps = 1.0e-6 };
    try device.submitKernel(q, k.hc_norm, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_n1), null);

    try submitDenseMatmul(device, q, null, k.dense_gemv, s_hat_d.va, w_down_d.va, u_d.va, m_tokens, R_hc, HCH);

    const a_sd1 = abi.Hix2Qwen4HcSiluDivArgs{ .x_io_va = u_d.va, .m_tokens = m_tokens, .dim = R_hc, .inv_scale = 0.25, .pad = 0 };
    try device.submitKernel(q, k.hc_silu_div, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_sd1), null);

    try submitDenseMatmul(device, q, null, k.dense_gemv, u_d.va, w_up_d.va, g_log_d.va, m_tokens, HCH, R_hc);
    try submitDenseMatmul(device, q, null, k.dense_gemv, s_hat_d.va, w_inj_d.va, inj_d.va, m_tokens, HC, HCH);

    const a_gm1 = abi.Hix2Qwen4HcGateMixArgs{ .s_hat_va = s_hat_d.va, .g_logits_va = g_log_d.va, .out_va = blk_in_d.va, .m_tokens = m_tokens, .hidden_size = H, .hc_count = HC, .inv_hc = 0.25 };
    try device.submitKernel(q, k.hc_gate_mix, .{ m_tokens, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_gm1), null);

    const a_cmb = abi.Hix2Qwen4HcCombineArgs{ .s_io_va = s_d.va, .sublayer_out_va = sub_d.va, .inj_logits_va = inj_d.va, .m_tokens = m_tokens, .hidden_size = H, .hc_count = HC, .inv_hc = 0.25 };
    try device.submitKernel(q, k.hc_combine, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_cmb), null);

    const a_n2 = abi.Hix2Qwen4HcNormArgs{ .x_va = s_d.va, .weight_va = mix_nw_d.va, .out_va = s_hat_d.va, .m_tokens = m_tokens, .hidden_size = H, .hc_count = HC, .eps = 1.0e-6 };
    try device.submitKernel(q, k.hc_norm, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_n2), null);
    try submitDenseMatmul(device, q, null, k.dense_gemv, s_hat_d.va, mix_down_d.va, u_d.va, m_tokens, R_hc, HCH);
    try device.submitKernel(q, k.hc_silu_div, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_sd1), null);
    try submitDenseMatmul(device, q, null, k.dense_gemv, u_d.va, mix_up_d.va, g_log_d.va, m_tokens, HCH, R_hc);
    const a_gm2 = abi.Hix2Qwen4HcGateMixArgs{ .s_hat_va = s_hat_d.va, .g_logits_va = g_log_d.va, .out_va = final_d.va, .m_tokens = m_tokens, .hidden_size = H, .hc_count = HC, .inv_hc = 0.25 };
    try device.submitKernel(q, k.hc_gate_mix, .{ m_tokens, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_gm2), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const got_blk = try allocator.alloc(u16, M * H);
    defer allocator.free(got_blk);
    const got_fin = try allocator.alloc(u16, M * H);
    defer allocator.free(got_fin);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_blk), blk_in_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_fin), final_d);

    // CPU F64 oracle
    const s_ref = try allocator.alloc(f64, M * HCH);
    defer allocator.free(s_ref);
    const s_hat_ref = try allocator.alloc(f64, M * HCH);
    defer allocator.free(s_hat_ref);
    const u_ref = try allocator.alloc(f64, M * R_hc);
    defer allocator.free(u_ref);
    const g_ref = try allocator.alloc(f64, M * HCH);
    defer allocator.free(g_ref);
    const inj_ref = try allocator.alloc(f64, M * HC);
    defer allocator.free(inj_ref);
    const blk_ref = try allocator.alloc(f64, M * H);
    defer allocator.free(blk_ref);
    const fin_ref = try allocator.alloc(f64, M * H);
    defer allocator.free(fin_ref);

    for (0..M) |t| {
        for (0..HC) |c| {
            for (0..H) |i| s_ref[(t * HC + c) * H + i] = util.common.f16BitsToF64(x_h[t * H + i]);
            gemmaRmsNormF64(s_ref[(t * HC + c) * H ..][0..H], hc_nw[c * H ..][0..H], s_hat_ref[(t * HC + c) * H ..][0..H], 1.0e-6);
        }
    }
    denseMatmulF64(s_hat_ref, w_down, u_ref, M, R_hc, HCH);
    for (u_ref) |*v| {
        const sv = v.* * 0.25;
        v.* = roundF16F64(sv / (1.0 + @exp(-sv)));
    }
    denseMatmulF64(u_ref, w_up, g_ref, M, HCH, R_hc);
    denseMatmulF64(s_hat_ref, w_inj, inj_ref, M, HC, HCH);

    for (0..M) |t| {
        for (0..H) |i| {
            var acc: f64 = 0.0;
            for (0..HC) |c| {
                const gl = g_ref[(t * HC + c) * H + i];
                acc += (1.0 / (1.0 + @exp(-gl))) * s_hat_ref[(t * HC + c) * H + i];
            }
            blk_ref[t * H + i] = roundF16F64(acc * 0.25);
        }
        for (0..HC) |c| {
            const iv = inj_ref[t * HC + c] * 0.25;
            const alpha = 2.0 / (1.0 + @exp(-iv));
            for (0..H) |i| {
                const idx = (t * HC + c) * H + i;
                s_ref[idx] = roundF16F64(s_ref[idx] + alpha * util.common.f16BitsToF64(sub_h[t * H + i]));
            }
            gemmaRmsNormF64(s_ref[(t * HC + c) * H ..][0..H], mix_nw[c * H ..][0..H], s_hat_ref[(t * HC + c) * H ..][0..H], 1.0e-6);
        }
    }
    denseMatmulF64(s_hat_ref, mix_down, u_ref, M, R_hc, HCH);
    for (u_ref) |*v| {
        const sv = v.* * 0.25;
        v.* = roundF16F64(sv / (1.0 + @exp(-sv)));
    }
    denseMatmulF64(u_ref, mix_up, g_ref, M, HCH, R_hc);
    for (0..M) |t| {
        for (0..H) |i| {
            var acc: f64 = 0.0;
            for (0..HC) |c| {
                const gl = g_ref[(t * HC + c) * H + i];
                acc += (1.0 / (1.0 + @exp(-gl))) * s_hat_ref[(t * HC + c) * H + i];
            }
            fin_ref[t * H + i] = roundF16F64(acc * 0.25);
        }
    }

    const st_blk = compareF16VsF64(got_blk, blk_ref);
    const st_fin = compareF16VsF64(got_fin, fin_ref);
    if (st_blk.exceedsRel(2.0e-3) or st_fin.exceedsRel(2.0e-3)) {
        try out.print("[FAIL] qwen4_hc (M={d}): blk_rel={e:.3} fin_rel={e:.3}\n", .{ M, st_blk.rel_l2, st_fin.rel_l2 });
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_hc (M={d}, HC=4, H=2048): blk_rel={e:.3} fin_rel={e:.3}\n", .{ M, st_blk.rel_l2, st_fin.rel_l2 });

    // Fused HC down_silu_inj + up_gate_mix parity (inj_w_va != 0 sublayer & inj_w_va == 0 final mixer)
    try device.submitKernel(q, k.hc_expand, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_exp), null);
    try device.submitKernel(q, k.hc_norm, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_n1), null);
    const a_dsi1 = abi.Hix2Qwen4HcDownSiluInjArgs{
        .s_hat_va = s_hat_d.va,
        .down_w_va = w_down_d.va,
        .inj_w_va = w_inj_d.va,
        .hc_u_out_va = u_d.va,
        .hc_inj_out_va = inj_d.va,
        .m_tokens = m_tokens,
        .r_hc = R_hc,
        .hc_count = HC,
        .hch_cols = HCH,
        .inv_hc = 0.25,
        .pad = 0,
    };
    try device.submitKernel(q, k.hc_down_silu_inj, .{ (R_hc + HC + 1) / 2, (m_tokens + 5) / 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_dsi1), null);
    const a_ugm1 = abi.Hix2Qwen4HcUpGateMixArgs{
        .s_hat_va = s_hat_d.va,
        .hc_u_va = u_d.va,
        .up_w_va = w_up_d.va,
        .out_va = blk_in_d.va,
        .m_tokens = m_tokens,
        .hidden_size = H,
        .hc_count = HC,
        .r_hc = R_hc,
        .inv_hc = 0.25,
        .pad = 0,
    };
    try device.submitKernel(q, k.hc_up_gate_mix, .{ (H + 3) / 4, (m_tokens + 5) / 6, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a_ugm1), null);
    try device.submitKernel(q, k.hc_combine, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_cmb), null);
    try device.submitKernel(q, k.hc_norm, .{ m_tokens, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_n2), null);
    const a_dsi2 = abi.Hix2Qwen4HcDownSiluInjArgs{
        .s_hat_va = s_hat_d.va,
        .down_w_va = mix_down_d.va,
        .inj_w_va = 0,
        .hc_u_out_va = u_d.va,
        .hc_inj_out_va = 0,
        .m_tokens = m_tokens,
        .r_hc = R_hc,
        .hc_count = HC,
        .hch_cols = HCH,
        .inv_hc = 0.25,
        .pad = 0,
    };
    try device.submitKernel(q, k.hc_down_silu_inj, .{ (R_hc + 1) / 2, (m_tokens + 5) / 6, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_dsi2), null);
    const a_ugm2 = abi.Hix2Qwen4HcUpGateMixArgs{
        .s_hat_va = s_hat_d.va,
        .hc_u_va = u_d.va,
        .up_w_va = mix_up_d.va,
        .out_va = final_d.va,
        .m_tokens = m_tokens,
        .hidden_size = H,
        .hc_count = HC,
        .r_hc = R_hc,
        .inv_hc = 0.25,
        .pad = 0,
    };
    try device.submitKernel(q, k.hc_up_gate_mix, .{ (H + 3) / 4, (m_tokens + 5) / 6, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&a_ugm2), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    try arena.copyOut(device, std.mem.sliceAsBytes(got_blk), blk_in_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_fin), final_d);
    const st_f_blk = compareF16VsF64(got_blk, blk_ref);
    const st_f_fin = compareF16VsF64(got_fin, fin_ref);
    if (st_f_blk.exceedsRel(2.0e-3) or st_f_fin.exceedsRel(2.0e-3)) {
        try out.print("[FAIL] qwen4_hc_fused_parity (M={d}): blk_rel={e:.3} fin_rel={e:.3}\n", .{ M, st_f_blk.rel_l2, st_f_fin.rel_l2 });
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_hc_fused_parity (M={d}): blk_rel={e:.3} fin_rel={e:.3}\n", .{ M, st_f_blk.rel_l2, st_f_fin.rel_l2 });
}

// ---------------------------------------------------------------------------
// 2. PLE + NGram + Dilated Causal Conv1d (dilation=3, K=4, state_len=9)
// ---------------------------------------------------------------------------
fn testPleSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const H: usize = 2048;
    const HC: usize = 4;
    const HCH: usize = HC * H;
    const K_conv: usize = 4;
    const Dil: usize = 3;
    const StateLen: usize = (K_conv - 1) * Dil; // 9
    const M_pre: usize = 12;
    const M_dec: usize = 4;
    const M_tot: usize = M_pre + M_dec;

    // Synthesize 2 int8row NGram shards and compute row_ids for 16 tokens
    const head_sizes = [_]i64{ 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79 };
    const off_res = try ngram.computeNgramOffsets(allocator, &head_sizes);
    defer allocator.free(off_res.offsets);
    const mults = try ngram.computeLayerMultipliers(allocator, 3, 248_320, 1234, 0);
    defer allocator.free(mults);
    const spec = ngram.computeTableSpec(&head_sizes, 2, 128, 128);

    const s0_i8 = try allocator.alloc(i8, spec.shard_rows * 128);
    defer allocator.free(s0_i8);
    const s0_sc = try allocator.alloc(u16, spec.shard_rows);
    defer allocator.free(s0_sc);
    const s1_i8 = try allocator.alloc(i8, spec.shard_rows * 128);
    defer allocator.free(s1_i8);
    const s1_sc = try allocator.alloc(u16, spec.shard_rows);
    defer allocator.free(s1_sc);

    var rng: u32 = 0x202;
    for (0..spec.shard_rows) |r| {
        s0_sc[r] = @bitCast(@as(f16, 0.01));
        s1_sc[r] = @bitCast(@as(f16, 0.01));
        for (0..128) |d| {
            s0_i8[r * 128 + d] = @intCast(@as(i32, @intCast(xs32(&rng) % 21)) - 10);
            s1_i8[r * 128 + d] = @intCast(@as(i32, @intCast(xs32(&rng) % 21)) - 10);
        }
    }
    const views = [_]ngram.ShardInt8View{
        .{ .rows = spec.shard_rows, .row_i8 = s0_i8, .row_scale_f16 = s0_sc },
        .{ .rows = spec.shard_rows, .row_i8 = s1_i8, .row_scale_f16 = s1_sc },
    };

    const toks = [_]u32{ 11, 22, 33, 248_044, 44, 55, 66, 77, 88, 99, 111, 222, 333, 444, 555, 666 };
    const rids = try allocator.alloc(u64, M_tot * 16);
    defer allocator.free(rids);
    try ngram.computeTokenNgramRowIds(&toks, 248_044, 3, 8, mults, &head_sizes, off_res.offsets, rids);

    const E_f16 = try allocator.alloc(u16, M_tot * 2048);
    defer allocator.free(E_f16);
    try ngram.gatherInt8ShardsToF16(rids, &views, spec, E_f16);

    const h_all = try allocator.alloc(u16, M_tot * HCH);
    defer allocator.free(h_all);
    const key_proj = try allocator.alloc(u16, HCH * 2048);
    defer allocator.free(key_proj);
    const val_proj = try allocator.alloc(u16, H * 2048);
    defer allocator.free(val_proj);
    const nw_k = try allocator.alloc(u16, HCH);
    defer allocator.free(nw_k);
    const nw_q = try allocator.alloc(u16, HCH);
    defer allocator.free(nw_q);
    const nw_c = try allocator.alloc(u16, HCH);
    defer allocator.free(nw_c);
    const conv_w = try allocator.alloc(u16, HCH * K_conv);
    defer allocator.free(conv_w);

    fillDetF16(h_all, 0x203, 0.015);
    fillDetF16(key_proj, 0x204, 0.005);
    fillDetF16(val_proj, 0x205, 0.006);
    fillSmallF16(nw_k, 0x206, 0.0, 0.004);
    fillSmallF16(nw_q, 0x207, 0.0, 0.004);
    fillSmallF16(nw_c, 0x208, 0.0, 0.004);
    fillDetF16(conv_w, 0x209, 0.012);

    const kp_d = try arena.allocUpload(device, std.mem.sliceAsBytes(key_proj), 128);
    const vp_d = try arena.allocUpload(device, std.mem.sliceAsBytes(val_proj), 128);
    const nwk_d = try arena.allocUpload(device, std.mem.sliceAsBytes(nw_k), 128);
    const nwq_d = try arena.allocUpload(device, std.mem.sliceAsBytes(nw_q), 128);
    const nwc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(nw_c), 128);
    const cw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(conv_w), 128);

    const conv_st_d = try arena.alloc(HCH * StateLen * 2, 128);
    try arena.zeroSlice(allocator, device, conv_st_d);

    const E_d = try arena.allocUpload(device, std.mem.sliceAsBytes(E_f16), 128);
    const h_d = try arena.allocUpload(device, std.mem.sliceAsBytes(h_all), 128);
    const k_buf_d = try arena.alloc(M_pre * HCH * 2, 128);
    const v_buf_d = try arena.alloc(M_pre * H * 2, 128);
    const gated_d = try arena.alloc(M_pre * HCH * 2, 128);
    const cin_d = try arena.alloc(M_pre * HCH * 2, 128);

    // Run prefill M=12, then 4 sequential M=1 decode steps!
    const chunks = [_]struct { start: usize, len: usize }{
        .{ .start = 0, .len = M_pre },
        .{ .start = M_pre + 0, .len = 1 },
        .{ .start = M_pre + 1, .len = 1 },
        .{ .start = M_pre + 2, .len = 1 },
        .{ .start = M_pre + 3, .len = 1 },
    };

    for (chunks, 0..) |ch, ci| {
        const m_u: u32 = @intCast(ch.len);
        const e_va = E_d.va + ch.start * 2048 * 2;
        const h_va = h_d.va + ch.start * HCH * 2;
        try submitDenseMatmul(device, q, null, k.dense_gemv, e_va, kp_d.va, k_buf_d.va, m_u, HCH, 2048);
        try submitDenseMatmul(device, q, null, k.dense_gemv, e_va, vp_d.va, v_buf_d.va, m_u, H, 2048);

        const a_pg = abi.Hix2Qwen4PleGateArgs{
            .h_in_va = h_va,
            .key_va = k_buf_d.va,
            .value_va = v_buf_d.va,
            .norm_key_w_va = nwk_d.va,
            .norm_query_w_va = nwq_d.va,
            .norm_conv_w_va = nwc_d.va,
            .gated_out_va = gated_d.va,
            .conv_in_out_va = cin_d.va,
            .m_tokens = m_u,
            .hidden_size = H,
            .hc_count = HC,
            .eps = 1.0e-6,
        };
        try device.submitKernel(q, k.ple_gate, .{ m_u, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_pg), null);

        const a_pc = abi.Hix2Qwen4PleConvAddArgs{
            .h_io_va = h_va,
            .gated_va = gated_d.va,
            .conv_in_va = cin_d.va,
            .conv_w_va = cw_d.va,
            .conv_state_io_va = conv_st_d.va,
            .m_tokens = m_u,
            .total_dim = HCH,
            .kernel_size = K_conv,
            .dilation = Dil,
            .update_state = 1,
            .pad = 0,
        };
        const maybe_sig: ?*hal.Signal = if (ci == chunks.len - 1) sig else null;
        try device.submitKernel(q, k.ple_conv_add, .{ HCH / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&a_pc), maybe_sig);
    }
    try device.waitSignal(q, sig, 5_000_000_000);

    const got_h = try allocator.alloc(u16, M_tot * HCH);
    defer allocator.free(got_h);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_h), h_d);

    // CPU F64 oracle across all M_tot=16 tokens cleanly!
    const E_f64 = try allocator.alloc(f64, M_tot * 2048);
    defer allocator.free(E_f64);
    f16SliceToF64(E_f16, E_f64);
    const K_ref = try allocator.alloc(f64, M_tot * HCH);
    defer allocator.free(K_ref);
    const V_ref = try allocator.alloc(f64, M_tot * H);
    defer allocator.free(V_ref);
    denseMatmulF64(E_f64, key_proj, K_ref, M_tot, HCH, 2048);
    denseMatmulF64(E_f64, val_proj, V_ref, M_tot, H, 2048);

    const h_ref = try allocator.alloc(f64, M_tot * HCH);
    defer allocator.free(h_ref);
    f16SliceToF64(h_all, h_ref);
    const gated_ref = try allocator.alloc(f64, M_tot * HCH);
    defer allocator.free(gated_ref);
    const cin_ref = try allocator.alloc(f64, M_tot * HCH);
    defer allocator.free(cin_ref);

    var kn_tmp: [H]f64 = undefined;
    var qn_tmp: [H]f64 = undefined;
    for (0..M_tot) |t| {
        for (0..HC) |s| {
            const soff = (t * HC + s) * H;
            gemmaRmsNormF64(K_ref[soff..][0..H], nw_k[s * H ..][0..H], &kn_tmp, 1.0e-6);
            gemmaRmsNormF64(h_ref[soff..][0..H], nw_q[s * H ..][0..H], &qn_tmp, 1.0e-6);
            var dot_kq: f64 = 0.0;
            for (0..H) |i| dot_kq += kn_tmp[i] * qn_tmp[i];
            const d = dot_kq / @sqrt(@as(f64, @floatFromInt(H)));
            const sgn: f64 = if (d > 0.0) 1.0 else if (d < 0.0) -1.0 else 0.0;
            const g = 1.0 / (1.0 + @exp(-(sgn * @sqrt(@max(@abs(d), 1.0e-6)))));
            for (0..H) |i| gated_ref[soff + i] = roundF16F64(g * V_ref[t * H + i]);
            gemmaRmsNormF64(gated_ref[soff..][0..H], nw_c[s * H ..][0..H], cin_ref[soff..][0..H], 1.0e-6);
        }
    }
    for (0..M_tot) |t| {
        for (0..HCH) |c| {
            var y: f64 = 0.0;
            for (0..K_conv) |kk| {
                const st_t: isize = @as(isize, @intCast(t)) - @as(isize, @intCast((K_conv - 1 - kk) * Dil));
                const xv: f64 = if (st_t >= 0) cin_ref[@as(usize, @intCast(st_t)) * HCH + c] else 0.0;
                y += util.common.f16BitsToF64(conv_w[c * K_conv + kk]) * xv;
            }
            const yr = roundF16F64(y);
            const act = yr / (1.0 + @exp(-yr));
            const idx = t * HCH + c;
            h_ref[idx] = roundF16F64(h_ref[idx] + gated_ref[idx] + act);
        }
    }

    const st_ple = compareF16VsF64(got_h, h_ref);
    if (st_ple.exceedsRel(2.5e-3)) {
        try out.print("[FAIL] qwen4_ple (M=12+4, dil=3): rel_l2={e:.3} max_abs={e:.3}\n", .{ st_ple.rel_l2, st_ple.max_abs });
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_ple (M=12+4, dil=3, ngram=16h): rel_l2={e:.3} max_abs={e:.3}\n", .{ st_ple.rel_l2, st_ple.max_abs });
}

// ---------------------------------------------------------------------------
// 3. Gated DeltaNet (linear_attention, M=6 prefill + 3 decode, sigmoid & silu)
// ---------------------------------------------------------------------------
fn testGdnCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    gate_type: model_config.OutputGateKind,
    label: []const u8,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const H_k: usize = 16;
    const H_v: usize = 32;
    const D: usize = 128;
    const Kdim: usize = H_k * D; // 2048
    const Vdim: usize = H_v * D; // 4096
    const C: usize = 2 * Kdim + Vdim; // 8192
    const M_pre: usize = 6;
    const M_tot: usize = 9;

    const qkv_all = try allocator.alloc(u16, M_tot * C);
    defer allocator.free(qkv_all);
    const z_all = try allocator.alloc(u16, M_tot * Vdim);
    defer allocator.free(z_all);
    const a_all = try allocator.alloc(u16, M_tot * H_v);
    defer allocator.free(a_all);
    const b_all = try allocator.alloc(u16, M_tot * H_v);
    defer allocator.free(b_all);
    const conv_w = try allocator.alloc(u16, C * 4);
    defer allocator.free(conv_w);
    const a_log = try allocator.alloc(f32, H_v);
    defer allocator.free(a_log);
    const dt_bias = try allocator.alloc(u16, H_v);
    defer allocator.free(dt_bias);
    const norm_w = try allocator.alloc(u16, D);
    defer allocator.free(norm_w);

    fillDetF16(qkv_all, 0x301 + @backingInt(gate_type), 0.015);
    fillDetF16(z_all, 0x302, 0.02);
    fillDetF16(a_all, 0x303, 0.01);
    fillDetF16(b_all, 0x304, 0.01);
    fillDetF16(conv_w, 0x305, 0.015);
    fillSmallF16(dt_bias, 0x306, -0.5, 0.01);
    fillSmallF16(norm_w, 0x307, 1.0, 0.005); // plain weight centered near 1.0!
    for (a_log, 0..) |*al, hv| al.* = -1.5 + 0.05 * @as(f32, @floatFromInt(hv % 11));

    const qkv_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qkv_all), 128);
    const z_d = try arena.allocUpload(device, std.mem.sliceAsBytes(z_all), 128);
    const a_d = try arena.allocUpload(device, std.mem.sliceAsBytes(a_all), 128);
    const b_d = try arena.allocUpload(device, std.mem.sliceAsBytes(b_all), 128);
    const cw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(conv_w), 128);
    const alog_d = try arena.allocUpload(device, std.mem.sliceAsBytes(a_log), 128);
    const dt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(dt_bias), 128);
    const nw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(norm_w), 128);

    const cst_d = try arena.alloc(C * 3 * 2, 128);
    try arena.zeroSlice(allocator, device, cst_d);
    const s_d = try arena.alloc(H_v * D * D * 4, 256);
    try arena.zeroSlice(allocator, device, s_d);
    const out_d = try arena.alloc(M_tot * Vdim * 2, 128);

    const q_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
    const chunks = [_]struct { start: usize, len: usize }{
        .{ .start = 0, .len = M_pre },
        .{ .start = M_pre + 0, .len = 1 },
        .{ .start = M_pre + 1, .len = 1 },
        .{ .start = M_pre + 2, .len = 1 },
    };
    for (chunks, 0..) |ch, ci| {
        const m_u: u32 = @intCast(ch.len);
        const c_args = abi.Hix2Qwen4GdnConvSiluArgs{
            .qkv_io_va = qkv_d.va + ch.start * C * 2,
            .conv_w_va = cw_d.va,
            .conv_state_io_va = cst_d.va,
            .m_tokens = m_u,
            .channels = C,
            .kernel_size = 4,
            .update_state = 1,
        };
        try device.submitKernel(q, k.gdn_conv_silu, .{ C / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c_args), null);

        const s_args = abi.Hix2Qwen4GdnStepArgs{
            .qkv_va = qkv_d.va + ch.start * C * 2,
            .z_va = z_d.va + ch.start * Vdim * 2,
            .a_va = a_d.va + ch.start * H_v * 2,
            .b_va = b_d.va + ch.start * H_v * 2,
            .a_log_va = alog_d.va,
            .dt_bias_va = dt_d.va,
            .norm_w_va = nw_d.va,
            .state_io_va = s_d.va,
            .out_va = out_d.va + ch.start * Vdim * 2,
            .m_tokens = m_u,
            .num_k_heads = H_k,
            .num_v_heads = H_v,
            .head_dim = D,
            .update_state = 1,
            .output_gate_type = @backingInt(gate_type),
            .eps = 1.0e-6,
            .q_scale = q_scale,
        };
        const maybe_sig: ?*hal.Signal = if (ci == chunks.len - 1) sig else null;
        try device.submitKernel(q, k.gdn_step, .{ H_v, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&s_args), maybe_sig);
    }
    try device.waitSignal(q, sig, 5_000_000_000);

    const got_out = try allocator.alloc(u16, M_tot * Vdim);
    defer allocator.free(got_out);
    const got_state = try allocator.alloc(f32, H_v * D * D);
    defer allocator.free(got_state);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_out), out_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_state), s_d);

    // CPU F64 oracle across all 9 tokens
    const qkv_conv = try allocator.alloc(f64, M_tot * C);
    defer allocator.free(qkv_conv);
    for (0..M_tot) |t| {
        for (0..C) |c| {
            var y: f64 = 0.0;
            for (0..4) |kk| {
                const st_t: isize = @as(isize, @intCast(t)) - @as(isize, @intCast(3 - kk));
                const xv: f64 = if (st_t >= 0) util.common.f16BitsToF64(qkv_all[@as(usize, @intCast(st_t)) * C + c]) else 0.0;
                y += util.common.f16BitsToF64(conv_w[c * 4 + kk]) * xv;
            }
            qkv_conv[t * C + c] = roundF16F64(y / (1.0 + @exp(-y)));
        }
    }

    const s_ref = try allocator.alloc(f64, H_v * D * D);
    defer allocator.free(s_ref);
    @memset(s_ref, 0.0);
    const out_ref = try allocator.alloc(f64, M_tot * Vdim);
    defer allocator.free(out_ref);

    var qh: [D]f64 = undefined;
    var kh: [D]f64 = undefined;
    var yv: [D]f64 = undefined;
    var yn: [D]f64 = undefined;
    const inv_sqrt_d: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));

    for (0..M_tot) |t| {
        for (0..H_v) |hv| {
            const hk = hv / 2;
            var sq_q: f64 = 0.0;
            var sq_k: f64 = 0.0;
            for (0..D) |i| {
                const qv = qkv_conv[t * C + hk * D + i];
                const kv = qkv_conv[t * C + Kdim + hk * D + i];
                sq_q += qv * qv;
                sq_k += kv * kv;
            }
            const iq = inv_sqrt_d / @sqrt(sq_q + 1.0e-6);
            const ik = 1.0 / @sqrt(sq_k + 1.0e-6);
            for (0..D) |i| {
                qh[i] = qkv_conv[t * C + hk * D + i] * iq;
                kh[i] = qkv_conv[t * C + Kdim + hk * D + i] * ik;
            }
            const av = util.common.f16BitsToF64(a_all[t * H_v + hv]);
            const bv = util.common.f16BitsToF64(b_all[t * H_v + hv]);
            const x_dt = av + util.common.f16BitsToF64(dt_bias[hv]);
            const sp = if (x_dt > 20.0) x_dt else @log(1.0 + @exp(x_dt));
            const decay = @exp(-@exp(@as(f64, @floatCast(a_log[hv]))) * sp);
            const beta = 1.0 / (1.0 + @exp(-bv));

            const S = s_ref[hv * D * D ..][0 .. D * D];
            for (0..D) |j| {
                var vp: f64 = 0.0;
                for (0..D) |m| {
                    S[j * D + m] *= decay;
                    vp += S[j * D + m] * kh[m];
                }
                const vv = qkv_conv[t * C + 2 * Kdim + hv * D + j];
                const delta = beta * (vv - vp);
                var yj: f64 = 0.0;
                for (0..D) |m| {
                    S[j * D + m] += delta * kh[m];
                    yj += S[j * D + m] * qh[m];
                }
                yv[j] = yj;
            }
            plainRmsNormF64(&yv, norm_w, &yn, 1.0e-6);
            for (0..D) |i| {
                const zv = util.common.f16BitsToF64(z_all[t * Vdim + hv * D + i]);
                const sz = 1.0 / (1.0 + @exp(-zv));
                const gate = if (gate_type == .silu) (zv * sz) else sz;
                out_ref[t * Vdim + hv * D + i] = roundF16F64(yn[i] * gate);
            }
        }
    }

    const st_out = compareF16VsF64(got_out, out_ref);
    const st_st = compareF32VsF64(got_state, s_ref);
    if (st_out.exceedsRel(2.0e-3) or st_st.exceedsRel(5.0e-4)) {
        try out.print("[FAIL] qwen4_gdn ({s}): out_rel={e:.3} state_rel={e:.3}\n", .{ label, st_out.rel_l2, st_st.rel_l2 });
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_gdn ({s}, M=6+3): out_rel={e:.3} state_rel={e:.3}\n", .{ label, st_out.rel_l2, st_st.rel_l2 });

    // VGPR-resident recurrence (grid.y=8) + norm_gate parity
    const s_rec_d = try arena.alloc(H_v * D * D * 4, 256);
    try arena.zeroSlice(allocator, device, s_rec_d);
    const y_raw_d = try arena.alloc(M_tot * Vdim * 4, 256);
    const out_rec_d = try arena.alloc(M_tot * Vdim * 2, 128);
    // Reset conv state & re-upload original qkv_all for clean recurrence test
    try arena.zeroSlice(allocator, device, cst_d);
    try arena.copyIn(device, qkv_d, std.mem.sliceAsBytes(qkv_all));
    for (chunks, 0..) |ch, ci| {
        const m_u: u32 = @intCast(ch.len);
        const c_args = abi.Hix2Qwen4GdnConvSiluArgs{
            .qkv_io_va = qkv_d.va + ch.start * C * 2,
            .conv_w_va = cw_d.va,
            .conv_state_io_va = cst_d.va,
            .m_tokens = m_u,
            .channels = C,
            .kernel_size = 4,
            .update_state = 1,
        };
        try device.submitKernel(q, k.gdn_conv_silu, .{ C / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c_args), null);

        const rec_args = abi.Hix2Qwen4GdnRecurrenceArgs{
            .qkv_va = qkv_d.va + ch.start * C * 2,
            .a_va = a_d.va + ch.start * H_v * 2,
            .b_va = b_d.va + ch.start * H_v * 2,
            .a_log_va = alog_d.va,
            .dt_bias_va = dt_d.va,
            .state_io_va = s_rec_d.va,
            .y_raw_va = y_raw_d.va + ch.start * Vdim * 4,
            .m_tokens = m_u,
            .num_k_heads = H_k,
            .num_v_heads = H_v,
            .head_dim = D,
            .update_state = 1,
            .eps = 1.0e-6,
            .q_scale = q_scale,
            .pad = 0,
        };
        try device.submitKernel(q, k.gdn_recurrence, .{ H_v, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rec_args), null);

        const ng_args = abi.Hix2Qwen4GdnNormGateArgs{
            .y_raw_va = y_raw_d.va + ch.start * Vdim * 4,
            .z_va = z_d.va + ch.start * Vdim * 2,
            .norm_w_va = nw_d.va,
            .out_va = out_rec_d.va + ch.start * Vdim * 2,
            .m_tokens = m_u,
            .num_v_heads = H_v,
            .head_dim = D,
            .output_gate_type = @backingInt(gate_type),
            .eps = 1.0e-6,
            .pad = 0,
        };
        const maybe_sig: ?*hal.Signal = if (ci == chunks.len - 1) sig else null;
        try device.submitKernel(q, k.gdn_norm_gate, .{ H_v, m_u, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ng_args), maybe_sig);
    }
    try device.waitSignal(q, sig, 5_000_000_000);

    try arena.copyOut(device, std.mem.sliceAsBytes(got_out), out_rec_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_state), s_rec_d);
    const st_rec_out = compareF16VsF64(got_out, out_ref);
    const st_rec_st = compareF32VsF64(got_state, s_ref);
    if (st_rec_out.exceedsRel(2.0e-3) or st_rec_st.exceedsRel(5.0e-4)) {
        try out.print("[FAIL] qwen4_gdn_tiled_parity ({s}): out_rel={e:.3} state_rel={e:.3}\n", .{ label, st_rec_out.rel_l2, st_rec_st.rel_l2 });
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_gdn_tiled_parity ({s}, M=6+3): out_rel={e:.3} state_rel={e:.3}\n", .{ label, st_rec_out.rel_l2, st_rec_st.rel_l2 });
}

// ---------------------------------------------------------------------------
// 4. QSA Full Attention (prep + dense prefill/decode + sparse indexer top-K)
// ---------------------------------------------------------------------------
fn testQsaSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    // Part A: qsa_prep + qsa_idx_prep + dense attn across M=16 + 2 + M=6 = 24 tokens
    {
        const H_q: usize = 16;
        const H_kv: usize = 2;
        const D: usize = 256;
        const Rdim: usize = 64;
        const BlkSz: usize = 16;
        const M_tot: usize = 24;
        const I_h: usize = 4;
        const I_d: usize = 128;
        const R_comp: usize = 4;
        const theta: f32 = 10_000_000.0;

        const qg_all = try allocator.alloc(u16, M_tot * H_q * 2 * D);
        defer allocator.free(qg_all);
        const k_all = try allocator.alloc(u16, M_tot * H_kv * D);
        defer allocator.free(k_all);
        const v_all = try allocator.alloc(u16, M_tot * H_kv * D);
        defer allocator.free(v_all);
        const qnw = try allocator.alloc(u16, D);
        defer allocator.free(qnw);
        const knw = try allocator.alloc(u16, D);
        defer allocator.free(knw);
        const qk_idx_all = try allocator.alloc(u16, M_tot * (I_h + 1) * I_d);
        defer allocator.free(qk_idx_all);
        const idx_qw = try allocator.alloc(u16, I_d);
        defer allocator.free(idx_qw);
        const idx_kw = try allocator.alloc(u16, I_d);
        defer allocator.free(idx_kw);

        fillDetF16(qg_all, 0x401, 0.015);
        fillDetF16(k_all, 0x402, 0.015);
        fillDetF16(v_all, 0x403, 0.015);
        fillSmallF16(qnw, 0x404, 0.0, 0.004);
        fillSmallF16(knw, 0x405, 0.0, 0.004);
        fillDetF16(qk_idx_all, 0x406, 0.015);
        fillSmallF16(idx_qw, 0x407, 0.0, 0.004);
        fillSmallF16(idx_kw, 0x408, 0.0, 0.004);

        const blk_tbl = [_]u32{ 1, 0 }; // Non-identity block table to test indirect lookup!

        const qg_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qg_all), 128);
        const k_d = try arena.allocUpload(device, std.mem.sliceAsBytes(k_all), 128);
        const v_d = try arena.allocUpload(device, std.mem.sliceAsBytes(v_all), 128);
        const qnw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qnw), 128);
        const knw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(knw), 128);
        const bt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&blk_tbl), 128);
        const kv_pool_d = try arena.alloc(2 * 2 * H_kv * BlkSz * D * 2, 256);
        try arena.zeroSlice(allocator, device, kv_pool_d);

        const q_out_d = try arena.alloc(M_tot * H_q * D * 2, 128);
        const gate_out_d = try arena.alloc(M_tot * H_q * D * 2, 128);
        const attn_out_d = try arena.alloc(M_tot * H_q * D * 2, 128);

        const qki_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qk_idx_all), 128);
        const iqw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(idx_qw), 128);
        const ikw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(idx_kw), 128);
        const idx_q_d = try arena.alloc(M_tot * I_h * I_d * 2, 128);
        const idx_ring_d = try arena.alloc(R_comp * I_d * 2, 128);
        const k_comp_d = try arena.alloc((M_tot / R_comp) * I_d * 2, 128);

        // Chunks crossing compress_ratio=4 boundaries: [0..14), [14..18), [18..24)
        const splits = [_]struct { s: u32, m: u32 }{
            .{ .s = 0, .m = 14 },
            .{ .s = 14, .m = 4 },
            .{ .s = 18, .m = 6 },
        };
        for (splits, 0..) |sp, si| {
            const p_args = abi.Hix2Qwen4QsaPrepArgs{
                .q_gate_va = qg_d.va + sp.s * H_q * 2 * D * 2,
                .k_va = k_d.va + sp.s * H_kv * D * 2,
                .v_va = v_d.va + sp.s * H_kv * D * 2,
                .q_norm_w_va = qnw_d.va,
                .k_norm_w_va = knw_d.va,
                .q_out_va = q_out_d.va + sp.s * H_q * D * 2,
                .gate_out_va = gate_out_d.va + sp.s * H_q * D * 2,
                .kv_pool_va = kv_pool_d.va,
                .block_table_va = bt_d.va,
                .m_tokens = sp.m,
                .pos_start = sp.s,
                .num_q_heads = H_q,
                .num_kv_heads = H_kv,
                .head_dim = D,
                .rotary_dim = Rdim,
                .block_size = BlkSz,
                .rope_theta = theta,
                .eps = 1.0e-6,
                .kv_mode = abi.HIX2_KV_MODE_FP16,
                .mrope_pos_va = 0,
                .mrope_len = 0,
                .rope_delta = 0,
                .kv_host_pool_va = 0,
                .kv_res_va = 0,
                .kv_stream_blocks = 0,
                .kv_stream_slots = 0,
            };
            try device.submitKernel(q, k.qsa_prep, .{ sp.m, H_q + H_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&p_args), null);

            const ip_args = abi.Hix2Qwen4QsaIdxPrepArgs{
                .qk_idx_va = qki_d.va + sp.s * (I_h + 1) * I_d * 2,
                .q_ln_w_va = iqw_d.va,
                .k_ln_w_va = ikw_d.va,
                .q_out_va = idx_q_d.va + sp.s * I_h * I_d * 2,
                .k_raw_ring_va = idx_ring_d.va,
                .k_comp_va = k_comp_d.va,
                .m_tokens = sp.m,
                .pos_start = sp.s,
                .idx_n_heads = I_h,
                .idx_head_dim = I_d,
                .compress_ratio = R_comp,
                .rotary_dim = Rdim,
                .rope_theta = theta,
                .eps = 1.0e-6,
                .mrope_pos_va = 0,
                .mrope_len = 0,
                .rope_delta = 0,
            };
            try device.submitKernel(q, k.qsa_idx_prep, .{ sp.m, I_h + 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ip_args), null);
            try device.submitKernel(q, k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ip_args), null);

            const att_args = abi.Hix2Qwen4QsaAttnArgs{
                .q_va = q_out_d.va + sp.s * H_q * D * 2,
                .gate_va = gate_out_d.va + sp.s * H_q * D * 2,
                .kv_pool_va = kv_pool_d.va,
                .block_table_va = bt_d.va,
                .sel_blocks_va = 0,
                .sel_counts_va = 0,
                .out_va = attn_out_d.va + sp.s * H_q * D * 2,
                .m_tokens = sp.m,
                .pos_start = sp.s,
                .seq_len_total = sp.s + sp.m,
                .num_q_heads = H_q,
                .num_kv_heads = H_kv,
                .head_dim = D,
                .block_size = BlkSz,
                .compress_ratio = R_comp,
                .max_sel_blocks = 512,
                .use_sparse = 0,
                .attn_scale = 1.0 / 16.0,
                .kv_mode = abi.HIX2_KV_MODE_FP16,
                .kv_res_va = 0,
            };
            const maybe_sig: ?*hal.Signal = if (si == splits.len - 1) sig else null;
            try device.submitKernel(q, k.qsa_attn, .{ sp.m, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&att_args), maybe_sig);
        }
        try device.waitSignal(q, sig, 5_000_000_000);

        const got_attn = try allocator.alloc(u16, M_tot * H_q * D);
        defer allocator.free(got_attn);
        const got_kc = try allocator.alloc(u16, (M_tot / R_comp) * I_d);
        defer allocator.free(got_kc);
        const got_iq = try allocator.alloc(u16, M_tot * I_h * I_d);
        defer allocator.free(got_iq);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_attn), attn_out_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_kc), k_comp_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_iq), idx_q_d);

        // CPU F64 oracle for dense QSA + k_comp
        const Q_ref = try allocator.alloc(f64, M_tot * H_q * D);
        defer allocator.free(Q_ref);
        const G_ref = try allocator.alloc(f64, M_tot * H_q * D);
        defer allocator.free(G_ref);
        const K_ref = try allocator.alloc(f64, M_tot * H_kv * D);
        defer allocator.free(K_ref);
        const attn_ref = try allocator.alloc(f64, M_tot * H_q * D);
        defer allocator.free(attn_ref);

        var tmp256: [D]f64 = undefined;
        for (0..M_tot) |t| {
            for (0..H_q) |h| {
                const qg_base = (t * H_q * 2 + h * 2) * D;
                for (0..D) |d| {
                    tmp256[d] = util.common.f16BitsToF64(qg_all[qg_base + d]);
                    G_ref[(t * H_q + h) * D + d] = util.common.f16BitsToF64(qg_all[qg_base + D + d]);
                }
                gemmaRmsNormF64(&tmp256, qnw, Q_ref[(t * H_q + h) * D ..][0..D], 1.0e-6);
                partialNeoxRopeInplaceF64(Q_ref[(t * H_q + h) * D ..][0..D], @intCast(t), Rdim, theta);
            }
            for (0..H_kv) |kh| {
                const k_base = (t * H_kv + kh) * D;
                for (0..D) |d| tmp256[d] = util.common.f16BitsToF64(k_all[k_base + d]);
                gemmaRmsNormF64(&tmp256, knw, K_ref[k_base..][0..D], 1.0e-6);
                partialNeoxRopeInplaceF64(K_ref[k_base..][0..D], @intCast(t), Rdim, theta);
            }
        }
        var scores_b: [M_tot]f64 = undefined;
        for (0..M_tot) |t| {
            for (0..H_q) |h| {
                const kh = h / 8;
                const qvec = Q_ref[(t * H_q + h) * D ..][0..D];
                var m_val: f64 = -1.0e30;
                for (0..t + 1) |kp| {
                    var dot: f64 = 0.0;
                    const kvec = K_ref[(kp * H_kv + kh) * D ..][0..D];
                    for (0..D) |d| dot += qvec[d] * kvec[d];
                    scores_b[kp] = dot / 16.0;
                    m_val = @max(m_val, scores_b[kp]);
                }
                var sum_e: f64 = 0.0;
                for (0..t + 1) |kp| {
                    scores_b[kp] = @exp(scores_b[kp] - m_val);
                    sum_e += scores_b[kp];
                }
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    for (0..t + 1) |kp| {
                        acc += (scores_b[kp] / sum_e) * util.common.f16BitsToF64(v_all[(kp * H_kv + kh) * D + d]);
                    }
                    const sig_g = 1.0 / (1.0 + @exp(-G_ref[(t * H_q + h) * D + d]));
                    attn_ref[(t * H_q + h) * D + d] = roundF16F64(acc * sig_g);
                }
            }
        }
        const kc_ref = try allocator.alloc(f64, (M_tot / R_comp) * I_d);
        defer allocator.free(kc_ref);
        var tmp128: [I_d]f64 = undefined;
        for (0..(M_tot / R_comp)) |blk| {
            for (0..I_d) |d| {
                var sum: f64 = 0.0;
                for (0..R_comp) |u| {
                    const p = blk * R_comp + u;
                    sum += util.common.f16BitsToF64(qk_idx_all[(p * (I_h + 1) + I_h) * I_d + d]);
                }
                tmp128[d] = roundF16F64(sum / 4.0);
            }
            const dst = kc_ref[blk * I_d ..][0..I_d];
            gemmaRmsNormF64(&tmp128, idx_kw, dst, 1.0e-6);
            partialNeoxRopeInplaceF64(dst, @intCast(blk * R_comp), Rdim, theta);
        }

        const iq_ref = try allocator.alloc(f64, M_tot * I_h * I_d);
        defer allocator.free(iq_ref);
        var tmp128_q: [I_d]f64 = undefined;
        for (0..M_tot) |t| {
            for (0..I_h) |ih| {
                const src_q = qk_idx_all[(t * (I_h + 1) + ih) * I_d ..][0..I_d];
                for (0..I_d) |d| tmp128_q[d] = util.common.f16BitsToF64(src_q[d]);
                const dst_iq = iq_ref[(t * I_h + ih) * I_d ..][0..I_d];
                gemmaRmsNormF64(&tmp128_q, idx_qw, dst_iq, 1.0e-6);
                partialNeoxRopeInplaceF64(dst_iq, @intCast(t), Rdim, theta);
            }
        }

        const st_att = compareF16VsF64(got_attn, attn_ref);
        const st_kc = compareF16VsF64(got_kc, kc_ref);
        const st_iq = compareF16VsF64(got_iq, iq_ref);
        if (st_att.exceedsRel(1.5e-3) or st_kc.exceedsRel(1.5e-3) or st_iq.exceedsRel(1.5e-3)) {
            try out.print("[FAIL] qwen4_qsa_dense: attn_rel={e:.3} kc_rel={e:.3} iq_rel={e:.3}\n", .{ st_att.rel_l2, st_kc.rel_l2, st_iq.rel_l2 });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_qsa_dense (M=14+4+6, Hq=16, D=256, blk_tbl): attn_rel={e:.3} kc_rel={e:.3} iq_rel={e:.3}\n", .{ st_att.rel_l2, st_kc.rel_l2, st_iq.rel_l2 });

        try arena.zeroSlice(allocator, device, attn_out_d);
        const bm16_att_args = abi.Hix2Qwen4QsaAttnArgs{
            .q_va = q_out_d.va,
            .gate_va = gate_out_d.va,
            .kv_pool_va = kv_pool_d.va,
            .block_table_va = bt_d.va,
            .sel_blocks_va = 0,
            .sel_counts_va = 0,
            .out_va = attn_out_d.va,
            .m_tokens = M_tot,
            .pos_start = 0,
            .seq_len_total = M_tot,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .block_size = BlkSz,
            .compress_ratio = R_comp,
            .max_sel_blocks = 512,
            .use_sparse = 0,
            .attn_scale = 1.0 / 16.0,
            .kv_mode = abi.HIX2_KV_MODE_FP16,
            .kv_res_va = 0,
        };
        const is_rdna3 = device.gfxTarget(0) >= 110000;
        const gqa_bm16: u32 = H_q / H_kv;
        const bm16_tile_q: u32 = if (is_rdna3) 16 else (if (gqa_bm16 <= 4) 8 else 32 / gqa_bm16);
        const bm16_threads: u32 = if (is_rdna3) 512 else 256;
        const bm16_gx: u32 = (@as(u32, @intCast(M_tot)) + bm16_tile_q - 1) / bm16_tile_q;
        try device.submitKernel(q, k.qsa_attn_prefill_bm16_p1, .{ bm16_gx, H_kv, 1 }, .{ bm16_threads, 1, 1 }, 0, std.mem.asBytes(&bm16_att_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_attn), attn_out_d);
        const st_bm16 = compareF16VsF64(got_attn, attn_ref);
        if (st_bm16.exceedsRel(1.5e-3)) {
            try out.print("[FAIL] qwen4_qsa_dense_bm16_p1: attn_rel={e:.3} max_abs={e:.3}\n", .{ st_bm16.rel_l2, st_bm16.max_abs });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_qsa_dense_bm16_p1 (M={d}, Hq={d}, Hkv={d}, tile_q={d}, threads={d}): attn_rel={e:.3} max_abs={e:.3}\n", .{
            M_tot, H_q, H_kv, bm16_tile_q, bm16_threads, st_bm16.rel_l2, st_bm16.max_abs,
        });
    }

    // Part B: Sparse Indexer Top-K + Sparse Attention (seq_len=2560 > 2048, N_vis=640 -> top 512)
    arena.reset(saved);
    {
        const S_tot: usize = 2560;
        const BlkSz: usize = 16;
        const NumPoolBlks: usize = S_tot / BlkSz; // 160
        const H_q: usize = 16;
        const H_kv: usize = 2;
        const D: usize = 256;
        const I_h: usize = 4;
        const I_d: usize = 128;
        const R_comp: usize = 4;
        const MaxSel: usize = 512;
        const N_vis_max: usize = S_tot / R_comp; // 640
        const M_q: usize = 3;
        const PosStart: usize = S_tot - M_q; // 2557, 2558, 2559 -> all N_vis=639 or 640 > 512!

        const q_vecs = try allocator.alloc(u16, M_q * H_q * D);
        defer allocator.free(q_vecs);
        const gate_vecs = try allocator.alloc(u16, M_q * H_q * D);
        defer allocator.free(gate_vecs);
        const kv_pool = try allocator.alloc(u16, NumPoolBlks * 2 * H_kv * BlkSz * D);
        defer allocator.free(kv_pool);
        const q_idx = try allocator.alloc(u16, M_q * I_h * I_d);
        defer allocator.free(q_idx);
        const k_comp = try allocator.alloc(u16, N_vis_max * I_d);
        defer allocator.free(k_comp);
        const blk_tbl = try allocator.alloc(u32, NumPoolBlks);
        defer allocator.free(blk_tbl);

        fillDetF16(q_vecs, 0x501, 0.02);
        fillDetF16(gate_vecs, 0x502, 0.02);
        fillDetF16(kv_pool, 0x503, 0.015);
        fillDetF16(q_idx, 0x504, 0.03);
        fillDetF16(k_comp, 0x505, 0.03);
        for (blk_tbl, 0..) |*bt, bi| bt.* = @intCast(NumPoolBlks - 1 - bi); // reversed physical blocks

        const qv_d = try arena.allocUpload(device, std.mem.sliceAsBytes(q_vecs), 128);
        const gv_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_vecs), 128);
        const kvp_d = try arena.allocUpload(device, std.mem.sliceAsBytes(kv_pool), 256);
        const qi_d = try arena.allocUpload(device, std.mem.sliceAsBytes(q_idx), 128);
        const kc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(k_comp), 128);
        const bt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_tbl), 128);
        const sc_d = try arena.alloc(M_q * (N_vis_max + 1) * 4, 128);
        const sb_d = try arena.alloc(M_q * MaxSel * 4, 128);
        const sb_d2 = try arena.alloc(M_q * MaxSel * 4, 128);
        const nsel_d = try arena.alloc(M_q * 4, 128);
        const nsel_d2 = try arena.alloc(M_q * 4, 128);
        const out_d = try arena.alloc(M_q * H_q * D * 2, 128);

        const idx_scale: f32 = @floatCast(1.0 / @sqrt(128.0));
        const tk_args = abi.Hix2Qwen4QsaIdxTopkArgs{
            .q_idx_va = qi_d.va,
            .k_comp_va = kc_d.va,
            .scores_scratch_va = sc_d.va,
            .sel_blocks_va = sb_d.va,
            .sel_counts_va = nsel_d.va,
            .m_tokens = M_q,
            .pos_start = PosStart,
            .seq_len_total = S_tot,
            .idx_n_heads = I_h,
            .idx_head_dim = I_d,
            .compress_ratio = R_comp,
            .max_sel_blocks = MaxSel,
            .idx_scale = idx_scale,
        };
        var tk_args2 = tk_args;
        tk_args2.sel_blocks_va = sb_d2.va;
        tk_args2.sel_counts_va = nsel_d2.va;
        try device.submitKernel(q, k.qsa_idx_topk, .{ M_q, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tk_args), null);
        try device.submitKernel(q, k.qsa_idx_topk, .{ M_q, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tk_args2), null);

        const sa_args = abi.Hix2Qwen4QsaAttnArgs{
            .q_va = qv_d.va,
            .gate_va = gv_d.va,
            .kv_pool_va = kvp_d.va,
            .block_table_va = bt_d.va,
            .sel_blocks_va = sb_d.va,
            .sel_counts_va = nsel_d.va,
            .out_va = out_d.va,
            .m_tokens = M_q,
            .pos_start = PosStart,
            .seq_len_total = S_tot,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .block_size = BlkSz,
            .compress_ratio = R_comp,
            .max_sel_blocks = MaxSel,
            .use_sparse = 1,
            .attn_scale = 1.0 / 16.0,
            .kv_mode = abi.HIX2_KV_MODE_FP16,
            .kv_res_va = 0,
        };
        try device.submitKernel(q, k.qsa_attn, .{ M_q, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const got_sb1 = try allocator.alloc(u32, M_q * MaxSel);
        defer allocator.free(got_sb1);
        const got_sb2 = try allocator.alloc(u32, M_q * MaxSel);
        defer allocator.free(got_sb2);
        const got_nsel = try allocator.alloc(u32, M_q);
        defer allocator.free(got_nsel);
        const got_nsel2 = try allocator.alloc(u32, M_q);
        defer allocator.free(got_nsel2);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_sb1), sb_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_sb2), sb_d2);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_nsel), nsel_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_nsel2), nsel_d2);
        for (0..M_q) |t| {
            const n_vis = @min((PosStart + t + 1) / R_comp, N_vis_max);
            if (got_nsel[t] != MaxSel or got_nsel2[t] != MaxSel) {
                try out.print("[FAIL] qwen4_qsa_topk_det: tok={d} count1={d} count2={d} expected={d}\n", .{ t, got_nsel[t], got_nsel2[t], MaxSel });
                return error.VerificationFailed;
            }
            const row1 = got_sb1[t * MaxSel ..][0..MaxSel];
            const row2 = got_sb2[t * MaxSel ..][0..MaxSel];
            if (!std.mem.eql(u32, row1, row2)) {
                try out.print("[FAIL] qwen4_qsa_topk_det: non-deterministic sel_blocks at tok={d}\n", .{t});
                return error.VerificationFailed;
            }
            var seen = try allocator.alloc(bool, N_vis_max);
            defer allocator.free(seen);
            @memset(seen, false);
            for (row1) |blk| {
                if (blk >= n_vis or seen[blk]) {
                    try out.print("[FAIL] qwen4_qsa_topk_det: invalid/duplicate blk={d} at tok={d}\n", .{ blk, t });
                    return error.VerificationFailed;
                }
                seen[blk] = true;
            }
        }

        const got_sp = try allocator.alloc(u16, M_q * H_q * D);
        defer allocator.free(got_sp);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_sp), out_d);

        // CPU F64 oracle for sparse top-512 block selection + sparse attention
        const sp_ref = try allocator.alloc(f64, M_q * H_q * D);
        defer allocator.free(sp_ref);
        const pool_stride = H_kv * BlkSz * D;

        const BlkScore = struct { idx: usize, val: f32 };
        var blk_scores = try allocator.alloc(BlkScore, N_vis_max);
        defer allocator.free(blk_scores);
        var att_kps = try allocator.alloc(usize, S_tot);
        defer allocator.free(att_kps);
        var s_vals = try allocator.alloc(f64, S_tot);
        defer allocator.free(s_vals);

        var cpu_sel = try allocator.alloc(u32, MaxSel);
        defer allocator.free(cpu_sel);
        var gpu_sel = try allocator.alloc(u32, MaxSel);
        defer allocator.free(gpu_sel);

        for (0..M_q) |t| {
            const p = PosStart + t;
            const n_vis = @min((p + 1) / R_comp, N_vis_max);
            for (0..n_vis) |b| {
                var sum_relu: f32 = 0.0;
                for (0..I_h) |ih| {
                    var dot: f32 = 0.0;
                    for (0..I_d) |d| {
                        const qv_f: f32 = @floatCast(util.common.f16BitsToF64(q_idx[(t * I_h + ih) * I_d + d]));
                        const kc_f: f32 = @floatCast(util.common.f16BitsToF64(k_comp[b * I_d + d]));
                        dot += qv_f * kc_f;
                    }
                    if (dot > 0.0) sum_relu += dot;
                }
                blk_scores[b] = .{ .idx = b, .val = sum_relu * idx_scale };
            }
            std.mem.sort(BlkScore, blk_scores[0..n_vis], {}, struct {
                fn lessThan(_: void, a: BlkScore, b: BlkScore) bool {
                    if (a.val != b.val) return a.val > b.val;
                    return a.idx < b.idx;
                }
            }.lessThan);

            for (0..MaxSel) |si| {
                cpu_sel[si] = @intCast(blk_scores[si].idx);
                gpu_sel[si] = got_sb1[t * MaxSel + si];
            }
            std.mem.sort(u32, cpu_sel, {}, std.sort.asc(u32));
            std.mem.sort(u32, gpu_sel, {}, std.sort.asc(u32));
            if (!std.mem.eql(u32, gpu_sel, cpu_sel)) {
                try out.print("[FAIL] qwen4_qsa_topk_exact_parity: block selection mismatch at tok={d}\n", .{t});
                return error.VerificationFailed;
            }

            var att_len: usize = 0;
            for (0..MaxSel) |si| {
                const bp = blk_scores[si].idx * R_comp;
                for (0..R_comp) |u| {
                    att_kps[att_len] = bp + u;
                    att_len += 1;
                }
            }
            const tail_start = ((p + 1) / R_comp) * R_comp;
            for (tail_start..p + 1) |kp| {
                att_kps[att_len] = kp;
                att_len += 1;
            }

            for (0..H_q) |h| {
                const kh = h / 8;
                var mv: f64 = -1.0e30;
                for (0..att_len) |ai| {
                    const kp = att_kps[ai];
                    const pb = blk_tbl[kp / BlkSz];
                    const ps = kp % BlkSz;
                    const koff = pb * 2 * pool_stride + (kh * BlkSz + ps) * D;
                    var dot: f64 = 0.0;
                    for (0..D) |d| {
                        dot += util.common.f16BitsToF64(q_vecs[(t * H_q + h) * D + d]) * util.common.f16BitsToF64(kv_pool[koff + d]);
                    }
                    s_vals[ai] = dot / 16.0;
                    mv = @max(mv, s_vals[ai]);
                }
                var sum_e: f64 = 0.0;
                for (0..att_len) |ai| {
                    s_vals[ai] = @exp(s_vals[ai] - mv);
                    sum_e += s_vals[ai];
                }
                for (0..D) |d| {
                    var acc: f64 = 0.0;
                    for (0..att_len) |ai| {
                        const kp = att_kps[ai];
                        const pb = blk_tbl[kp / BlkSz];
                        const ps = kp % BlkSz;
                        const voff = pb * 2 * pool_stride + pool_stride + (kh * BlkSz + ps) * D;
                        acc += (s_vals[ai] / sum_e) * util.common.f16BitsToF64(kv_pool[voff + d]);
                    }
                    const sg = 1.0 / (1.0 + @exp(-util.common.f16BitsToF64(gate_vecs[(t * H_q + h) * D + d])));
                    sp_ref[(t * H_q + h) * D + d] = roundF16F64(acc * sg);
                }
            }
        }
        const st_sp = compareF16VsF64(got_sp, sp_ref);
        if (st_sp.exceedsRel(1.5e-3)) {
            try out.print("[FAIL] qwen4_qsa_sparse (seq=2560, top512): rel_l2={e:.3}\n", .{st_sp.rel_l2});
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_qsa_sparse (seq=2560, N_vis=640 -> top512): rel_l2={e:.3}\n", .{st_sp.rel_l2});

        // Split-KV QSA parity (sparse S=2560 num_splits=8, and dense small non-divisible splits)
        const pml_d = try arena.alloc(M_q * H_q * 8 * 2 * 4, 256);
        const pacc_d = try arena.alloc(M_q * H_q * 8 * D * 4, 256);
        const split_out_d = try arena.alloc(M_q * H_q * D * 2, 128);
        const split_sp = abi.Hix2Qwen4QsaAttnSplitArgs{
            .q_va = qv_d.va,
            .kv_pool_va = kvp_d.va,
            .block_table_va = bt_d.va,
            .sel_blocks_va = sb_d.va,
            .sel_counts_va = nsel_d.va,
            .partial_ml_va = pml_d.va,
            .partial_acc_va = pacc_d.va,
            .m_tokens = M_q,
            .pos_start = PosStart,
            .seq_len_total = S_tot,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .block_size = BlkSz,
            .compress_ratio = R_comp,
            .max_sel_blocks = MaxSel,
            .use_sparse = 1,
            .num_splits = 8,
            .attn_scale = 1.0 / 16.0,
            .kv_mode = abi.HIX2_KV_MODE_FP16,
            .pad = 0,
            .kv_res_va = 0,
        };
        try device.submitKernel(q, k.qsa_attn_split, .{ M_q, H_kv, 8 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&split_sp), null);
        const red_sp = abi.Hix2Qwen4QsaAttnReduceArgs{
            .partial_ml_va = pml_d.va,
            .partial_acc_va = pacc_d.va,
            .gate_va = gv_d.va,
            .out_va = split_out_d.va,
            .m_tokens = M_q,
            .num_q_heads = H_q,
            .head_dim = D,
            .num_splits = 8,
        };
        try device.submitKernel(q, k.qsa_attn_reduce, .{ M_q, H_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&red_sp), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_sp), split_out_d);
        const st_split_sp = compareF16VsF64(got_sp, sp_ref);
        if (st_split_sp.exceedsRel(1.5e-3)) {
            try out.print("[FAIL] qwen4_qsa_split_parity (sparse, splits=8): rel_l2={e:.3}\n", .{st_split_sp.rel_l2});
            return error.VerificationFailed;
        }

        // Dense edge case: M=2, pos_start=2 (causal_end = 3 & 4 < num_splits=7 -> empty splits!)
        const dense_split = abi.Hix2Qwen4QsaAttnSplitArgs{
            .q_va = qv_d.va,
            .kv_pool_va = kvp_d.va,
            .block_table_va = bt_d.va,
            .sel_blocks_va = 0,
            .sel_counts_va = 0,
            .partial_ml_va = pml_d.va,
            .partial_acc_va = pacc_d.va,
            .m_tokens = 2,
            .pos_start = 2,
            .seq_len_total = S_tot,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .block_size = BlkSz,
            .compress_ratio = R_comp,
            .max_sel_blocks = MaxSel,
            .use_sparse = 0,
            .num_splits = 7,
            .attn_scale = 1.0 / 16.0,
            .kv_mode = abi.HIX2_KV_MODE_FP16,
            .pad = 0,
            .kv_res_va = 0,
        };
        try device.submitKernel(q, k.qsa_attn_split, .{ 2, H_kv, 7 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dense_split), null);
        const red_den = abi.Hix2Qwen4QsaAttnReduceArgs{
            .partial_ml_va = pml_d.va,
            .partial_acc_va = pacc_d.va,
            .gate_va = gv_d.va,
            .out_va = split_out_d.va,
            .m_tokens = 2,
            .num_q_heads = H_q,
            .head_dim = D,
            .num_splits = 7,
        };
        try device.submitKernel(q, k.qsa_attn_reduce, .{ 2, H_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&red_den), null);

        const ref_den_args = abi.Hix2Qwen4QsaAttnArgs{
            .q_va = qv_d.va,
            .gate_va = gv_d.va,
            .kv_pool_va = kvp_d.va,
            .block_table_va = bt_d.va,
            .sel_blocks_va = 0,
            .sel_counts_va = 0,
            .out_va = out_d.va,
            .m_tokens = 2,
            .pos_start = 2,
            .seq_len_total = S_tot,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .block_size = BlkSz,
            .compress_ratio = R_comp,
            .max_sel_blocks = MaxSel,
            .use_sparse = 0,
            .attn_scale = 1.0 / 16.0,
            .kv_mode = abi.HIX2_KV_MODE_FP16,
            .kv_res_va = 0,
        };
        try device.submitKernel(q, k.qsa_attn, .{ 2, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ref_den_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const got_dn_split = try allocator.alloc(u16, 2 * H_q * D);
        defer allocator.free(got_dn_split);
        const got_dn_ref = try allocator.alloc(u16, 2 * H_q * D);
        defer allocator.free(got_dn_ref);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_dn_split), split_out_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_dn_ref), out_d);
        const got_dn_ref_f64 = try allocator.alloc(f64, 2 * H_q * D);
        defer allocator.free(got_dn_ref_f64);
        f16SliceToF64(got_dn_ref, got_dn_ref_f64);
        const st_split_dn = compareF16VsF64(got_dn_split, got_dn_ref_f64);
        if (st_split_dn.exceedsRel(1.0e-3)) {
            try out.print("[FAIL] qwen4_qsa_split_parity (dense, splits=7): rel_l2={e:.3}\n", .{st_split_dn.rel_l2});
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_qsa_split_parity (sparse_s8={e:.3}, dense_s7={e:.3})\n", .{ st_split_sp.rel_l2, st_split_dn.rel_l2 });
    }

    // Part C: QSA int8_per32 vs fp16 KV Cache Parity (prep + dense attn + sparse attn + split-KV)
    arena.reset(saved);
    {
        const H_q: usize = 16;
        const H_kv: usize = 2;
        const D: usize = 256;
        const Rdim: usize = 64;
        const BlkSz: usize = 16;
        const S_tot: usize = 320;
        const NumPoolBlks: usize = S_tot / BlkSz; // 20
        const I_h: usize = 4;
        const I_d: usize = 128;
        const R_comp: usize = 4;
        const N_vis_max: usize = S_tot / R_comp; // 80
        const MaxSel: usize = 64;
        const M_pre: usize = 316;
        const M_q: usize = 4;
        const theta: f32 = 10_000_000.0;

        const fp16_blk_b = KvPagerMod.bytesPerBlock(.fp16, H_kv, D, BlkSz);
        const i8_blk_b = KvPagerMod.bytesPerBlock(.int8_per32, H_kv, D, BlkSz);
        if (fp16_blk_b != 32768 or i8_blk_b != 18432) return error.VerificationFailed;

        const qg_all = try allocator.alloc(u16, S_tot * H_q * 2 * D);
        defer allocator.free(qg_all);
        const k_all = try allocator.alloc(u16, S_tot * H_kv * D);
        defer allocator.free(k_all);
        const v_all = try allocator.alloc(u16, S_tot * H_kv * D);
        defer allocator.free(v_all);
        const qnw = try allocator.alloc(u16, D);
        defer allocator.free(qnw);
        const knw = try allocator.alloc(u16, D);
        defer allocator.free(knw);
        const q_idx = try allocator.alloc(u16, M_q * I_h * I_d);
        defer allocator.free(q_idx);
        const k_comp = try allocator.alloc(u16, N_vis_max * I_d);
        defer allocator.free(k_comp);
        const blk_tbl = try allocator.alloc(u32, NumPoolBlks);
        defer allocator.free(blk_tbl);

        fillDetF16(qg_all, 0x601, 0.02);
        fillDetF16(k_all, 0x602, 0.02);
        fillDetF16(v_all, 0x603, 0.02);
        fillSmallF16(qnw, 0x604, 0.0, 0.004);
        fillSmallF16(knw, 0x605, 0.0, 0.004);
        fillDetF16(q_idx, 0x606, 0.03);
        fillDetF16(k_comp, 0x607, 0.03);
        for (blk_tbl, 0..) |*bt, bi| bt.* = @intCast(NumPoolBlks - 1 - bi);

        const qg_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qg_all), 128);
        const k_d = try arena.allocUpload(device, std.mem.sliceAsBytes(k_all), 128);
        const v_d = try arena.allocUpload(device, std.mem.sliceAsBytes(v_all), 128);
        const qnw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qnw), 128);
        const knw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(knw), 128);
        const bt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_tbl), 128);
        const qi_d = try arena.allocUpload(device, std.mem.sliceAsBytes(q_idx), 128);
        const kc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(k_comp), 128);

        const kv_f16_d = try arena.alloc(NumPoolBlks * fp16_blk_b, 256);
        const kv_i8_d = try arena.alloc(NumPoolBlks * i8_blk_b, 256);
        try arena.zeroSlice(allocator, device, kv_f16_d);
        try arena.zeroSlice(allocator, device, kv_i8_d);

        const q_out_d = try arena.alloc(S_tot * H_q * D * 2, 128);
        const gate_out_d = try arena.alloc(S_tot * H_q * D * 2, 128);
        const sc_d = try arena.alloc(M_q * (N_vis_max + 1) * 4, 128);
        const sb_d = try arena.alloc(M_q * MaxSel * 4, 128);
        const nsel_d = try arena.alloc(M_q * 4, 128);
        const out_f16_d = try arena.alloc(S_tot * H_q * D * 2, 128);
        const out_i8_d = try arena.alloc(S_tot * H_q * D * 2, 128);
        const out_i8_sp_d = try arena.alloc(M_q * H_q * D * 2, 128);
        const pml_d = try arena.alloc(M_q * H_q * 8 * 2 * 4, 256);
        const pacc_d = try arena.alloc(M_q * H_q * 8 * D * 4, 256);

        const prep_chunks = [_]struct { s: u32, m: u32 }{
            .{ .s = 0, .m = M_pre },
            .{ .s = M_pre, .m = M_q },
        };
        for (prep_chunks) |ch| {
            const pa_f16 = abi.Hix2Qwen4QsaPrepArgs{
                .q_gate_va = qg_d.va + ch.s * H_q * 2 * D * 2,
                .k_va = k_d.va + ch.s * H_kv * D * 2,
                .v_va = v_d.va + ch.s * H_kv * D * 2,
                .q_norm_w_va = qnw_d.va,
                .k_norm_w_va = knw_d.va,
                .q_out_va = q_out_d.va + ch.s * H_q * D * 2,
                .gate_out_va = gate_out_d.va + ch.s * H_q * D * 2,
                .kv_pool_va = kv_f16_d.va,
                .block_table_va = bt_d.va,
                .m_tokens = ch.m,
                .pos_start = ch.s,
                .num_q_heads = H_q,
                .num_kv_heads = H_kv,
                .head_dim = D,
                .rotary_dim = Rdim,
                .block_size = BlkSz,
                .rope_theta = theta,
                .eps = 1.0e-6,
                .kv_mode = abi.HIX2_KV_MODE_FP16,
                .mrope_pos_va = 0,
                .mrope_len = 0,
                .rope_delta = 0,
                .kv_host_pool_va = 0,
                .kv_res_va = 0,
                .kv_stream_blocks = 0,
                .kv_stream_slots = 0,
            };
            try device.submitKernel(q, k.qsa_prep, .{ ch.m, H_q + H_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pa_f16), null);

            var pa_i8 = pa_f16;
            pa_i8.kv_pool_va = kv_i8_d.va;
            pa_i8.kv_mode = abi.HIX2_KV_MODE_INT8_PER32;
            try device.submitKernel(q, k.qsa_prep, .{ ch.m, H_q + H_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pa_i8), null);
        }

        const tk_i8 = abi.Hix2Qwen4QsaIdxTopkArgs{
            .q_idx_va = qi_d.va,
            .k_comp_va = kc_d.va,
            .scores_scratch_va = sc_d.va,
            .sel_blocks_va = sb_d.va,
            .sel_counts_va = nsel_d.va,
            .m_tokens = M_q,
            .pos_start = M_pre,
            .seq_len_total = S_tot,
            .idx_n_heads = I_h,
            .idx_head_dim = I_d,
            .compress_ratio = R_comp,
            .max_sel_blocks = MaxSel,
            .idx_scale = @floatCast(1.0 / @sqrt(128.0)),
        };
        try device.submitKernel(q, k.qsa_idx_topk, .{ M_q, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tk_i8), null);

        // 1. Dense prefill [0..M_pre)
        const den_f16 = abi.Hix2Qwen4QsaAttnArgs{
            .q_va = q_out_d.va,
            .gate_va = gate_out_d.va,
            .kv_pool_va = kv_f16_d.va,
            .block_table_va = bt_d.va,
            .sel_blocks_va = 0,
            .sel_counts_va = 0,
            .out_va = out_f16_d.va,
            .m_tokens = M_pre,
            .pos_start = 0,
            .seq_len_total = M_pre,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .block_size = BlkSz,
            .compress_ratio = R_comp,
            .max_sel_blocks = MaxSel,
            .use_sparse = 0,
            .attn_scale = 1.0 / 16.0,
            .kv_mode = abi.HIX2_KV_MODE_FP16,
            .kv_res_va = 0,
        };
        try device.submitKernel(q, k.qsa_attn, .{ M_pre, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&den_f16), null);

        var den_i8 = den_f16;
        den_i8.kv_pool_va = kv_i8_d.va;
        den_i8.out_va = out_i8_d.va;
        den_i8.kv_mode = abi.HIX2_KV_MODE_INT8_PER32;
        try device.submitKernel(q, k.qsa_attn, .{ M_pre, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&den_i8), null);

        // 2. Sparse [M_pre..S_tot) with qsa_attn and qsa_attn_split + reduce
        const sp_off_b = M_pre * H_q * D * 2;
        const sp_f16 = abi.Hix2Qwen4QsaAttnArgs{
            .q_va = q_out_d.va + sp_off_b,
            .gate_va = gate_out_d.va + sp_off_b,
            .kv_pool_va = kv_f16_d.va,
            .block_table_va = bt_d.va,
            .sel_blocks_va = sb_d.va,
            .sel_counts_va = nsel_d.va,
            .out_va = out_f16_d.va + sp_off_b,
            .m_tokens = M_q,
            .pos_start = M_pre,
            .seq_len_total = S_tot,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .block_size = BlkSz,
            .compress_ratio = R_comp,
            .max_sel_blocks = MaxSel,
            .use_sparse = 1,
            .attn_scale = 1.0 / 16.0,
            .kv_mode = abi.HIX2_KV_MODE_FP16,
            .kv_res_va = 0,
        };
        try device.submitKernel(q, k.qsa_attn, .{ M_q, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_f16), null);

        var sp_i8 = sp_f16;
        sp_i8.kv_pool_va = kv_i8_d.va;
        sp_i8.out_va = out_i8_d.va + sp_off_b;
        sp_i8.kv_mode = abi.HIX2_KV_MODE_INT8_PER32;
        try device.submitKernel(q, k.qsa_attn, .{ M_q, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_i8), null);

        const sp_split_i8 = abi.Hix2Qwen4QsaAttnSplitArgs{
            .q_va = q_out_d.va + sp_off_b,
            .kv_pool_va = kv_i8_d.va,
            .block_table_va = bt_d.va,
            .sel_blocks_va = sb_d.va,
            .sel_counts_va = nsel_d.va,
            .partial_ml_va = pml_d.va,
            .partial_acc_va = pacc_d.va,
            .m_tokens = M_q,
            .pos_start = M_pre,
            .seq_len_total = S_tot,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .block_size = BlkSz,
            .compress_ratio = R_comp,
            .max_sel_blocks = MaxSel,
            .use_sparse = 1,
            .num_splits = 8,
            .attn_scale = 1.0 / 16.0,
            .kv_mode = abi.HIX2_KV_MODE_INT8_PER32,
            .pad = 0,
            .kv_res_va = 0,
        };
        try device.submitKernel(q, k.qsa_attn_split, .{ M_q, H_kv, 8 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sp_split_i8), null);
        const red_i8 = abi.Hix2Qwen4QsaAttnReduceArgs{
            .partial_ml_va = pml_d.va,
            .partial_acc_va = pacc_d.va,
            .gate_va = gate_out_d.va + sp_off_b,
            .out_va = out_i8_sp_d.va,
            .m_tokens = M_q,
            .num_q_heads = H_q,
            .head_dim = D,
            .num_splits = 8,
        };
        try device.submitKernel(q, k.qsa_attn_reduce, .{ M_q, H_q, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&red_i8), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const got_f16 = try allocator.alloc(u16, S_tot * H_q * D);
        defer allocator.free(got_f16);
        const got_i8 = try allocator.alloc(u16, S_tot * H_q * D);
        defer allocator.free(got_i8);
        const got_i8_sp = try allocator.alloc(u16, M_q * H_q * D);
        defer allocator.free(got_i8_sp);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_f16), out_f16_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_i8), out_i8_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_i8_sp), out_i8_sp_d);

        const pre_len = M_pre * H_q * D;
        const cos_dense = cosineSimilarityF16(got_f16[0..pre_len], got_i8[0..pre_len]);
        const cos_sparse = cosineSimilarityF16(got_f16[pre_len..], got_i8[pre_len..]);
        const cos_split = cosineSimilarityF16(got_f16[pre_len..], got_i8_sp);
        if (cos_dense < 0.995 or cos_sparse < 0.995 or cos_split < 0.995) {
            try out.print("[FAIL] qwen4_qsa_int8_per32_parity: cos_dense={d:.6} cos_sparse={d:.6} cos_split={d:.6}\n", .{ cos_dense, cos_sparse, cos_split });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_qsa_int8_per32_parity (18KiB/blk, cos_dense={d:.6}, cos_sparse={d:.6}, cos_split={d:.6})\n", .{ cos_dense, cos_sparse, cos_split });
    }
}

// ---------------------------------------------------------------------------
// 5. MoE + Shared Expert + Router + Int8 Embedding
// ---------------------------------------------------------------------------
fn testMoeAndEmbedSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const H: usize = 512;
    const Inter: usize = 256;
    const E: usize = 256;
    const TopK: usize = 8;
    const M: usize = 4;
    const Pairs: usize = M * TopK;

    // Synthesize HI2 v5 i4 stacked experts (w13: [2*Inter, H], w2: [H, Inter])
    const ExpertBundle = struct {
        blob: []u8,
        raws: []hi2_v5.RawHi2V5Tensor,
        codes: []u32,
        bo: []u32,
        bnb: []u8,
        rs: []f32,
        cs: ?[]u16,

        fn deinit(self: @This(), alloc: std.mem.Allocator) void {
            alloc.free(self.blob);
            alloc.free(self.raws);
            alloc.free(self.codes);
            alloc.free(self.bo);
            alloc.free(self.bnb);
            alloc.free(self.rs);
            if (self.cs) |cs_buf| alloc.free(cs_buf);
        }
    };
    const buildExpertBlob = struct {
        fn build(
            alloc: std.mem.Allocator,
            r_rows: u32,
            k_cols: u32,
            with_cs: bool,
            seed_base: u32,
        ) !ExpertBundle {
            const slices = try alloc.alloc(hi2_v5.RepackedV5Slice, E);
            var built_slices: usize = 0;
            defer {
                for (slices[0..built_slices]) |*rp| rp.deinit();
                alloc.free(slices);
            }
            const raws = try alloc.alloc(hi2_v5.RawHi2V5Tensor, E);
            errdefer alloc.free(raws);
            const g_r = (r_rows + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
            const wr: u32 = (k_cols * 4) / 32;
            const codes = try alloc.alloc(u32, E * r_rows * wr);
            errdefer alloc.free(codes);
            const bo = try alloc.alloc(u32, E * (g_r + 1));
            errdefer alloc.free(bo);
            const bnb = try alloc.alloc(u8, E * g_r);
            errdefer alloc.free(bnb);
            const rs = try alloc.alloc(f32, E * r_rows);
            errdefer alloc.free(rs);
            const cs_opt = if (with_cs) try alloc.alloc(u16, E * k_cols) else null;
            errdefer if (cs_opt) |cs| alloc.free(cs);

            const q_vals = try alloc.alloc(u8, k_cols);
            defer alloc.free(q_vals);

            for (0..E) |e| {
                const e_codes = codes[e * r_rows * wr ..][0 .. r_rows * wr];
                const e_bo = bo[e * (g_r + 1) ..][0 .. g_r + 1];
                const e_bnb = bnb[e * g_r ..][0..g_r];
                const e_rs = rs[e * r_rows ..][0..r_rows];
                const e_cs: ?[]u16 = if (cs_opt) |cs| cs[e * k_cols ..][0..k_cols] else null;

                for (0..g_r) |g| {
                    const br: u32 = @min(hi2_v5.ROW_GROUP, r_rows - @as(u32, @intCast(g)) * hi2_v5.ROW_GROUP);
                    e_bo[g] = if (g == 0) 0 else e_bo[g - 1] + @as(u32, @intCast(br)) * wr;
                    e_bnb[g] = 4;
                }
                const br_last: u32 = @min(hi2_v5.ROW_GROUP, r_rows - (g_r - 1) * hi2_v5.ROW_GROUP);
                e_bo[g_r] = e_bo[g_r - 1] + br_last * wr;
                var s = seed_base +% @as(u32, @intCast(e)) *% 2654435761;
                for (0..r_rows) |r| {
                    e_rs[r] = @floatCast((0.002 + 0.0003 * @as(f64, @floatFromInt((r + e) % 9))) * @as(f64, if ((r % 3) == 0) -1.0 else 1.0));
                    for (0..k_cols) |c| q_vals[c] = @intCast(xs32(&s) % 16);
                    try hi2_v5.packCodesV5(q_vals, 4, e_codes[r * wr ..][0..wr]);
                }
                if (e_cs) |cs| {
                    for (cs, 0..) |*v, c| v.* = @bitCast(@as(f16, @floatCast(0.8 + 0.05 * @as(f64, @floatFromInt((c + e) % 7)))));
                }
                raws[e] = .{
                    .r_total = r_rows,
                    .k_cols = k_cols,
                    .rot_in = 128,
                    .rot_out = 1,
                    .codes = e_codes,
                    .block_off = e_bo,
                    .block_nbits = e_bnb,
                    .row_scale = e_rs,
                    .col_scale = e_cs,
                    .cb2_i8 = null,
                    .cb3_i8 = null,
                    .cb4_i8 = null,
                };
                slices[e] = try hi2_v5.repackHi2V5Slice(alloc, raws[e]);
                built_slices = e + 1;
            }
            const blob = try hi2_v5.packHi2V5BlobFromSlices(alloc, slices);
            return .{ .blob = blob, .raws = raws, .codes = codes, .bo = bo, .bnb = bnb, .rs = rs, .cs = cs_opt };
        }
    }.build;

    const b13 = try buildExpertBlob(allocator, 2 * Inter, H, false, 0x601);
    defer b13.deinit(allocator);
    const b2 = try buildExpertBlob(allocator, H, Inter, true, 0x602);
    defer b2.deinit(allocator);

    const blob13_d = try arena.allocUpload(device, b13.blob, 256);
    const blob2_d = try arena.allocUpload(device, b2.blob, 256);
    var d13_host: [E]abi.Hix2Hi2V5Desc = undefined;
    var d2_host: [E]abi.Hix2Hi2V5Desc = undefined;
    try hi2_v5.fillV5DescsFromBlob(b13.blob, blob13_d.va, &d13_host);
    try hi2_v5.fillV5DescsFromBlob(b2.blob, blob2_d.va, &d2_host);
    const d13_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&d13_host), 128);
    const d2_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&d2_host), 128);

    const x_h = try allocator.alloc(u16, M * H);
    defer allocator.free(x_h);
    const gate_w = try allocator.alloc(u16, E * H);
    defer allocator.free(gate_w);
    const sh_gu_w = try allocator.alloc(u16, 2 * Inter * H);
    defer allocator.free(sh_gu_w);
    const sh_dn_w = try allocator.alloc(u16, H * Inter);
    defer allocator.free(sh_dn_w);
    const sh_gate_w = try allocator.alloc(u16, H);
    defer allocator.free(sh_gate_w);

    fillDetF16(x_h, 0x603, 0.005);
    fillDetF16(gate_w, 0x604, 0.003);
    fillDetF16(sh_gu_w, 0x605, 0.004);
    fillDetF16(sh_dn_w, 0x606, 0.004);
    fillDetF16(sh_gate_w, 0x607, 0.005);

    const x_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 128);
    const gw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_w), 128);
    const shgu_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sh_gu_w), 128);
    const shdn_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sh_dn_w), 128);
    const shgw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sh_gate_w), 128);

    const rids_d = try arena.alloc(Pairs * 4, 128);
    const rwts_d = try arena.alloc(Pairs * 4, 128);
    const srt_d = try arena.alloc(Pairs * 4, 128);
    const max_ctas: u32 = (Pairs + 31) / 32 + E;
    const cta_d = try arena.alloc(max_ctas * @sizeOf(abi.Hix2MoeCtaInfo), 128);
    const ncta_d = try arena.alloc(8, 64);

    const x_i8_d = try arena.alloc(Pairs * H, 128);
    const x_sc_d = try arena.alloc(Pairs * 4, 128);
    const gu_d = try arena.alloc(Pairs * 2 * Inter * 2, 128);
    const r_out_d = try arena.alloc(Pairs * H * 2, 128);
    const sh_gu_d = try arena.alloc(M * 2 * Inter * 2, 128);
    const sh_mid_d = try arena.alloc(M * Inter * 2, 128);
    const sh_out_d = try arena.alloc(M * H * 2, 128);
    const mlp_out_d = try arena.alloc(M * H * 2, 128);

    // 1. Router top-k=8 + sort tiles
    const ra = abi.Hix2Qwen4RouterTopk8Args{ .x_va = x_d.va, .gate_w_va = gw_d.va, .out_ids_va = rids_d.va, .out_weights_va = rwts_d.va, .m_tokens = M, .hidden_size = H, .num_experts = E, .top_k = TopK, .norm_topk_prob = 1, .pad = 0 };
    try device.submitKernel(q, k.router_topk8, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null);

    const sa = abi.Hix2MoeSortTilesArgs{ .router_ids_va = rids_d.va, .sorted_ids_va = srt_d.va, .cta_info_va = cta_d.va, .num_ctas_va = ncta_d.va, .m_tokens = M, .top_k = TopK, .expert_mod = E, .tile_bm = 32 };
    try device.submitKernel(q, k.moe_sort_tiles, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    var num_ctas_host: [1]u32 = undefined;
    try arena.copyOut(device, std.mem.sliceAsBytes(&num_ctas_host), ncta_d);

    // 2. w13 (x_src_div=TopK, M rows in x_i8) -> GEMM -> plain SwiGLU fwht -> w2 -> moe_combine
    const fw1 = abi.Hix2FwhtQuantI8Args{ .x_va = x_d.va, .inv_col_scale_va = 0, .experts_desc_va = 0, .router_ids_va = 0, .out_i8_va = x_i8_d.va, .out_sc_va = x_sc_d.va, .n_rows = M, .x_src_div = 1, .expert_mod = 1, .k_cols = H, .rot_in = 128, .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE, .gate_cap = 0.0, .up_cap = 0.0, .col_off = 0, .seed = abi.HIX2_SEED_COL };
    try device.submitKernel(q, k.v5_fwht_quant, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), null);

    const mm1 = abi.Hix2V5GemmA8Args{ .x_i8_va = x_i8_d.va, .x_sc_va = x_sc_d.va, .sorted_ids_va = srt_d.va, .cta_info_va = cta_d.va, .num_ctas_va = ncta_d.va, .descs_va = d13_d.va, .out_va = gu_d.va, .pairs = Pairs, .x_src_div = TopK, .out_stride = 2 * Inter, .expert_mod = E, .out_f32 = 0, .split_k = 0 };
    const gr13: u32 = ((2 * Inter) + 63) / 64;
    try device.submitKernel(q, k.v5_gemm_a8, .{ num_ctas_host[0], (gr13 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1), null);

    const fw2 = abi.Hix2FwhtQuantI8Args{ .x_va = gu_d.va, .inv_col_scale_va = 0, .experts_desc_va = d2_d.va, .router_ids_va = rids_d.va, .out_i8_va = x_i8_d.va, .out_sc_va = x_sc_d.va, .n_rows = Pairs, .x_src_div = 1, .expert_mod = E, .k_cols = Inter, .rot_in = 128, .swiglu_mode = abi.HIX2_ACT_SWIGLU_PLAIN, .gate_cap = 0.0, .up_cap = 0.0, .col_off = 0, .seed = abi.HIX2_SEED_COL };
    try device.submitKernel(q, k.v5_fwht_quant, .{ Pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null);

    const mm2 = abi.Hix2V5GemmA8Args{ .x_i8_va = x_i8_d.va, .x_sc_va = x_sc_d.va, .sorted_ids_va = srt_d.va, .cta_info_va = cta_d.va, .num_ctas_va = ncta_d.va, .descs_va = d2_d.va, .out_va = r_out_d.va, .pairs = Pairs, .x_src_div = 1, .out_stride = H, .expert_mod = E, .out_f32 = 0, .split_k = 0 };
    const gr2: u32 = (H + 63) / 64;
    try device.submitKernel(q, k.v5_gemm_a8, .{ num_ctas_host[0], (gr2 + 3) / 4, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null);

    // 3. Shared expert (dense gate_up -> plain SwiGLU via HIX2_ACT_SWIGLU_PLAIN into fwht? Use hc_silu_div? No, run simple CPU-matching dense gate_up + CPU/GPU shared down -> or use dense_gemv + qwen4_moe_combine!)
    // Actually let's test shared_expert with plain SwiGLU: dense gate_up [M, 2*Inter] -> v5_fwht_quant + v5_gemv/dense? Even simpler: pass shared_out_d directly or compute dense shared expert using dense_gemv! Wait: we want a GPU plain SwiGLU without rotation? We can apply HIX2_ACT_SWIGLU_PLAIN with i8 or wait: let's test `moe_combine` + `embed_int8` cleanly by computing shared_out via `dense_gemv` (pretending `sh_out` is computed from `shared_gate/up/down`) OR compute shared_mid on host and pass to dense_gemv `sh_dn`! Doing `sh_gu` -> host SwiGLU -> upload -> `sh_dn`? Better yet, test `sh_dn` with `sh_mid` uploaded cleanly so the full `moe_combine` (router + routed v5 + shared gate sigmoid + combine) runs end-to-end on GPU!
    try submitDenseMatmul(device, q, null, k.dense_gemv, x_d.va, shgu_d.va, sh_gu_d.va, M, 2 * Inter, H);
    try device.submitKernel(q, k.v5_fwht_quant, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const sh_gu_host = try allocator.alloc(u16, M * 2 * Inter);
    defer allocator.free(sh_gu_host);
    try arena.copyOut(device, std.mem.sliceAsBytes(sh_gu_host), sh_gu_d);
    const sh_mid_host = try allocator.alloc(u16, M * Inter);
    defer allocator.free(sh_mid_host);
    for (0..M) |t| {
        for (0..Inter) |i| {
            const g = util.common.f16BitsToF64(sh_gu_host[t * 2 * Inter + i]);
            const u = util.common.f16BitsToF64(sh_gu_host[t * 2 * Inter + Inter + i]);
            sh_mid_host[t * Inter + i] = @bitCast(@as(f16, @floatCast((g / (1.0 + @exp(-g))) * u)));
        }
    }
    try arena.copyIn(device, sh_mid_d, std.mem.sliceAsBytes(sh_mid_host));
    try submitDenseMatmul(device, q, null, k.dense_gemv, sh_mid_d.va, shdn_d.va, sh_out_d.va, M, H, Inter);

    const mc_args = abi.Hix2Qwen4MoeCombineArgs{ .x_va = x_d.va, .routed_outs_va = r_out_d.va, .shared_out_va = sh_out_d.va, .shared_gate_w_va = shgw_d.va, .router_wts_va = rwts_d.va, .out_va = mlp_out_d.va, .m_tokens = M, .hidden_size = H, .top_k = TopK, .pad = 0 };
    try device.submitKernel(q, k.moe_combine, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mc_args), null);

    // 4. Int8 embedding lookup test
    const Vocab: usize = 64;
    const emb_i8 = try allocator.alloc(i8, Vocab * H);
    defer allocator.free(emb_i8);
    const emb_sc = try allocator.alloc(u16, Vocab);
    defer allocator.free(emb_sc);
    var rng: u32 = 0x608;
    for (0..Vocab) |v| {
        emb_sc[v] = @bitCast(@as(f16, @floatCast(0.01 + 0.001 * @as(f64, @floatFromInt(v % 9)))));
        for (0..H) |i| emb_i8[v * H + i] = @intCast(@as(i32, @intCast(xs32(&rng) % 241)) - 120);
    }
    const emb_toks = [_]u32{ 5, 19, 42, 63 };
    const et_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&emb_toks), 64);
    const ei8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(emb_i8), 128);
    const esc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(emb_sc), 128);
    const eout_d = try arena.alloc(M * H * 2, 128);
    const em_args = abi.Hix2Qwen4EmbedInt8Args{ .tok_ids_va = et_d.va, .row_i8_va = ei8_d.va, .row_scale_va = esc_d.va, .out_f16_va = eout_d.va, .m_tokens = M, .hidden_size = H, .vocab_size = Vocab, .pad = 0 };
    try device.submitKernel(q, k.embed_int8, .{ M, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const got_mlp = try allocator.alloc(u16, M * H);
    defer allocator.free(got_mlp);
    const got_emb = try allocator.alloc(u16, M * H);
    defer allocator.free(got_emb);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_mlp), mlp_out_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_emb), eout_d);

    // CPU oracle for MoE + Embed
    const mlp_ref = try allocator.alloc(f64, M * H);
    defer allocator.free(mlp_ref);
    const x_f64 = try allocator.alloc(f64, M * H);
    defer allocator.free(x_f64);
    f16SliceToF64(x_h, x_f64);

    const logits = try allocator.alloc(f64, E);
    defer allocator.free(logits);
    const top_ids = try allocator.alloc(usize, TopK);
    defer allocator.free(top_ids);
    const top_wts = try allocator.alloc(f64, TopK);
    defer allocator.free(top_wts);
    const sh_gu_f64 = try allocator.alloc(f64, M * 2 * Inter);
    defer allocator.free(sh_gu_f64);
    const sh_mid_f64 = try allocator.alloc(f64, M * Inter);
    defer allocator.free(sh_mid_f64);
    const sh_out_f64 = try allocator.alloc(f64, M * H);
    defer allocator.free(sh_out_f64);
    denseMatmulF64(x_f64, sh_gu_w, sh_gu_f64, M, 2 * Inter, H);
    for (0..M * Inter) |ii| {
        const t = ii / Inter;
        const c = ii % Inter;
        const g = sh_gu_f64[t * 2 * Inter + c];
        const u = sh_gu_f64[t * 2 * Inter + Inter + c];
        sh_mid_f64[ii] = roundF16F64((g / (1.0 + @exp(-g))) * u);
    }
    denseMatmulF64(sh_mid_f64, sh_dn_w, sh_out_f64, M, H, Inter);

    const gu_f16 = try allocator.alloc(u16, 2 * Inter);
    defer allocator.free(gu_f16);
    const dn_f16 = try allocator.alloc(u16, H);
    defer allocator.free(dn_f16);

    for (0..M) |t| {
        var max_l: f64 = -1.0e30;
        for (0..E) |e| {
            var acc: f64 = 0.0;
            for (0..H) |i| acc += util.common.f16BitsToF64(x_h[t * H + i]) * util.common.f16BitsToF64(gate_w[e * H + i]);
            logits[e] = acc;
            max_l = @max(max_l, acc);
        }
        var sum_e: f64 = 0.0;
        for (logits) |*v| {
            v.* = @exp(v.* - max_l);
            sum_e += v.*;
        }
        for (logits) |*v| v.* /= sum_e;
        var used: [E]bool = @splat(false);
        var sum_w: f64 = 0.0;
        for (0..TopK) |kk| {
            var bv: f64 = -1.0;
            var bi: usize = 0;
            for (0..E) |e| {
                if (!used[e] and logits[e] > bv) {
                    bv = logits[e];
                    bi = e;
                }
            }
            used[bi] = true;
            top_ids[kk] = bi;
            top_wts[kk] = bv;
            sum_w += bv;
        }
        for (top_wts) |*w| w.* /= sum_w;

        var sg_dot: f64 = 0.0;
        for (0..H) |i| sg_dot += util.common.f16BitsToF64(x_h[t * H + i]) * util.common.f16BitsToF64(sh_gate_w[i]);
        const sg = 1.0 / (1.0 + @exp(-sg_dot));
        for (0..H) |i| mlp_ref[t * H + i] = sg * sh_out_f64[t * H + i];

        for (0..TopK) |kk| {
            const eid = top_ids[kk];
            try hi2_v5.evalHi2V5LinearCpuF64(allocator, b13.raws[eid], x_h[t * H ..][0..H], 1, .a8_pertok, gu_f16, null);
            for (0..Inter) |i| {
                const g = util.common.f16BitsToF64(gu_f16[i]);
                const u = util.common.f16BitsToF64(gu_f16[Inter + i]);
                const sw: f16 = @floatCast((g / (1.0 + @exp(-g))) * u);
                gu_f16[i] = @bitCast(sw);
            }
            try hi2_v5.evalHi2V5LinearCpuF64(allocator, b2.raws[eid], gu_f16[0..Inter], 1, .a8_pertok, dn_f16, null);
            for (0..H) |i| mlp_ref[t * H + i] += top_wts[kk] * util.common.f16BitsToF64(dn_f16[i]);
        }
        for (0..H) |i| mlp_ref[t * H + i] = roundF16F64(mlp_ref[t * H + i]);
    }

    const emb_ref = try allocator.alloc(f64, M * H);
    defer allocator.free(emb_ref);
    for (emb_toks, 0..) |tok, t| {
        const sc = util.common.f16BitsToF64(emb_sc[tok]);
        for (0..H) |i| emb_ref[t * H + i] = roundF16F64(@as(f64, @floatFromInt(emb_i8[tok * H + i])) * sc);
    }

    const st_mlp = compareF16VsF64(got_mlp, mlp_ref);
    const st_emb = compareF16VsF64(got_emb, emb_ref);
    if (st_mlp.exceedsRel(2.5e-3) or st_emb.exceedsAbs(0.0)) {
        const dbg_rwts = try allocator.alloc(f32, Pairs);
        defer allocator.free(dbg_rwts);
        const dbg_rout = try allocator.alloc(u16, Pairs * H);
        defer allocator.free(dbg_rout);
        const dbg_sh = try allocator.alloc(u16, M * H);
        defer allocator.free(dbg_sh);
        try arena.copyOut(device, std.mem.sliceAsBytes(dbg_rwts), rwts_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(dbg_rout), r_out_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(dbg_sh), sh_out_d);
        try out.print("[FAIL] qwen4_moe+embed: mlp_rel={e:.3} emb_max={e:.3} got0={e:.3} ref0={e:.3} rw0={e:.3} ro0={e:.3} sh0={e:.3}\n", .{
            st_mlp.rel_l2, st_emb.max_abs, util.common.f16BitsToF64(got_mlp[0]), mlp_ref[0], dbg_rwts[0], util.common.f16BitsToF64(dbg_rout[0]), util.common.f16BitsToF64(dbg_sh[0]),
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_moe+embed (E=256, K=8, i4_plain + shared_gate + int8_embed): mlp_rel={e:.3} emb_max={e:.3}\n", .{ st_mlp.rel_l2, st_emb.max_abs });

    // 5. Fused moe_hc_combine parity check (HC=4)
    const HC: usize = 4;
    const s_io_h = try allocator.alloc(u16, M * HC * H);
    defer allocator.free(s_io_h);
    const inj_h = try allocator.alloc(u16, M * HC);
    defer allocator.free(inj_h);
    fillDetF16(s_io_h, 0x609, 0.01);
    fillDetF16(inj_h, 0x60a, 0.4);
    const s_io_d = try arena.allocUpload(device, std.mem.sliceAsBytes(s_io_h), 128);
    const inj_d = try arena.allocUpload(device, std.mem.sliceAsBytes(inj_h), 128);
    const mhc_args = abi.Hix2Qwen4MoeHcCombineArgs{
        .x_va = x_d.va,
        .routed_outs_va = r_out_d.va,
        .shared_out_va = sh_out_d.va,
        .shared_gate_w_va = shgw_d.va,
        .router_wts_va = rwts_d.va,
        .inj_logits_va = inj_d.va,
        .s_io_va = s_io_d.va,
        .m_tokens = M,
        .hidden_size = H,
        .top_k = TopK,
        .hc_count = HC,
        .inv_hc = 0.25,
        .pad = 0,
    };
    try device.submitKernel(q, k.moe_hc_combine, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhc_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const got_s_io = try allocator.alloc(u16, M * HC * H);
    defer allocator.free(got_s_io);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_s_io), s_io_d);
    const s_io_ref = try allocator.alloc(f64, M * HC * H);
    defer allocator.free(s_io_ref);
    for (0..M) |t| {
        for (0..HC) |c| {
            const iv = util.common.f16BitsToF64(inj_h[t * HC + c]) * 0.25;
            const alpha = 2.0 / (1.0 + @exp(-iv));
            for (0..H) |i| {
                const idx = (t * HC + c) * H + i;
                s_io_ref[idx] = roundF16F64(util.common.f16BitsToF64(s_io_h[idx]) + alpha * mlp_ref[t * H + i]);
            }
        }
    }
    const st_mhc = compareF16VsF64(got_s_io, s_io_ref);
    if (st_mhc.exceedsRel(2.5e-3)) {
        try out.print("[FAIL] qwen4_moe_hc_combine_fused_parity: rel_l2={e:.3}\n", .{st_mhc.rel_l2});
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_moe_hc_combine_fused_parity: rel_l2={e:.3}\n", .{st_mhc.rel_l2});
}

fn testSoftcapArgmaxMultiWgSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const V: usize = 65537;
    const logits_host = try allocator.alloc(f32, V);
    defer allocator.free(logits_host);
    var s: u32 = 0x9001;
    for (logits_host, 0..) |*v, i| {
        const r = @as(i32, @intCast(xs32(&s) % 2000)) - 1000;
        v.* = @as(f32, @floatFromInt(r)) * 0.01;
        if (i == 12345 or i == 54321) v.* = 15.75; // Tie-break check (must select smaller index 12345!)
    }

    const l1_d = try arena.allocUpload(device, std.mem.sliceAsBytes(logits_host), 256);
    const l2_d = try arena.allocUpload(device, std.mem.sliceAsBytes(logits_host), 256);
    const tok1_d = try arena.alloc(64, 64);
    const tok2_d = try arena.alloc(64, 64);
    const pv_d = try arena.alloc(64 * 4, 256);
    const pi_d = try arena.alloc(64 * 4, 256);

    const softcaps = [_]f32{ 0.0, 30.0 };
    for (softcaps) |sc| {
        try arena.copyIn(device, l1_d, std.mem.sliceAsBytes(logits_host));
        try arena.copyIn(device, l2_d, std.mem.sliceAsBytes(logits_host));

        const single_args = abi.Hix2SoftcapArgmaxArgs{
            .logits_va = l1_d.va,
            .out_tok_va = tok1_d.va,
            .vocab_size = V,
            .softcap = sc,
        };
        try device.submitKernel(q, k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&single_args), null);

        const n_parts: u32 = 64;
        const p_args = abi.Hix2SoftcapArgmaxPartArgs{
            .logits_va = l2_d.va,
            .part_val_va = pv_d.va,
            .part_idx_va = pi_d.va,
            .vocab_size = V,
            .softcap = sc,
        };
        try device.submitKernel(q, k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null);
        const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
            .part_val_va = pv_d.va,
            .part_idx_va = pi_d.va,
            .out_tok_va = tok2_d.va,
            .out_val_va = 0,
            .num_parts = n_parts,
            .pad = 0,
        };
        try device.submitKernel(q, k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        var t1: [1]u32 = undefined;
        var t2: [1]u32 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(&t1), tok1_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(&t2), tok2_d);
        if (t1[0] != 12345 or t2[0] != t1[0]) {
            try out.print("[FAIL] qwen4_softcap_argmax_multiwg_parity (softcap={d:.1}): ref={d} multiwg={d}\n", .{ sc, t1[0], t2[0] });
            return error.VerificationFailed;
        }
    }
    try out.print("[PASS] qwen4_softcap_argmax_multiwg_parity (V=65537, softcap=0 & 30, tiebreak exact)\n", .{});
}

// ---------------------------------------------------------------------------
// 6. Full 4-Layer Qwen4 Mini-Stack E2E (L0=GDN, L1=PLE+GDN, L2=GDN, L3=QSA)
//    Runs M=8 prefill + 3 decode steps on GPU vs CPU F64 oracle.
// ---------------------------------------------------------------------------
fn testFourLayerE2E(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    // Dimensions match exact Qwen4 kernel invariants cleanly on GPU:
    // H=2048, HC=4, HCH=8192, R_hc=256, GDN(16,32,128), QSA(16,2,256,rot64).
    const H: usize = 2048;
    const HC: usize = 4;
    const HCH: usize = HC * H; // 8192
    const R_hc: usize = 256;
    const Vocab: usize = 64;
    const M_pre: usize = 8;
    const M_dec: usize = 3;
    const M_tot: usize = M_pre + M_dec;

    // Shared compact layer weights (for clean E2E test fitting comfortably inside 128 MiB arena)
    const emb_i8 = try allocator.alloc(i8, Vocab * H);
    defer allocator.free(emb_i8);
    const emb_sc = try allocator.alloc(u16, Vocab);
    defer allocator.free(emb_sc);
    var rng: u32 = 0x7001;
    for (0..Vocab) |v| {
        emb_sc[v] = @bitCast(@as(f16, 0.01));
        for (0..H) |i| emb_i8[v * H + i] = @intCast(@as(i32, @intCast(xs32(&rng) % 41)) - 20);
    }

    const hc_nw = try allocator.alloc(u16, HCH);
    defer allocator.free(hc_nw);
    const hc_down = try allocator.alloc(u16, R_hc * HCH);
    defer allocator.free(hc_down);
    const hc_up = try allocator.alloc(u16, HCH * R_hc);
    defer allocator.free(hc_up);
    const hc_inj = try allocator.alloc(u16, HC * HCH);
    defer allocator.free(hc_inj);
    fillSmallF16(hc_nw, 0x701, 0.0, 0.002);
    fillDetF16(hc_down, 0x702, 0.001);
    fillDetF16(hc_up, 0x703, 0.002);
    fillDetF16(hc_inj, 0x704, 0.002);

    // PLE L1 weights
    const ple_e = try allocator.alloc(u16, M_tot * H);
    defer allocator.free(ple_e);
    const ple_kp = try allocator.alloc(u16, HCH * H);
    defer allocator.free(ple_kp);
    const ple_vp = try allocator.alloc(u16, H * H);
    defer allocator.free(ple_vp);
    const ple_nwk = try allocator.alloc(u16, HCH);
    defer allocator.free(ple_nwk);
    const ple_nwq = try allocator.alloc(u16, HCH);
    defer allocator.free(ple_nwq);
    const ple_nwc = try allocator.alloc(u16, HCH);
    defer allocator.free(ple_nwc);
    const ple_cw = try allocator.alloc(u16, HCH * 4);
    defer allocator.free(ple_cw);
    fillDetF16(ple_e, 0x705, 0.015);
    fillDetF16(ple_kp, 0x706, 0.004);
    fillDetF16(ple_vp, 0x707, 0.005);
    fillSmallF16(ple_nwk, 0x708, 0.0, 0.003);
    fillSmallF16(ple_nwq, 0x709, 0.0, 0.003);
    fillSmallF16(ple_nwc, 0x70A, 0.0, 0.003);
    fillDetF16(ple_cw, 0x70B, 0.01);

    // GDN weights (shared across L0, L1, L2 with independent states!)
    const C_gdn: usize = 8192;
    const H_vg: usize = 32;
    const Vdim: usize = 4096;
    const gdn_qkv_w = try allocator.alloc(u16, C_gdn * H);
    defer allocator.free(gdn_qkv_w);
    const gdn_z_w = try allocator.alloc(u16, Vdim * H);
    defer allocator.free(gdn_z_w);
    const gdn_a_w = try allocator.alloc(u16, H_vg * H);
    defer allocator.free(gdn_a_w);
    const gdn_b_w = try allocator.alloc(u16, H_vg * H);
    defer allocator.free(gdn_b_w);
    const gdn_cw = try allocator.alloc(u16, C_gdn * 4);
    defer allocator.free(gdn_cw);
    const gdn_alog = try allocator.alloc(f32, H_vg);
    defer allocator.free(gdn_alog);
    const gdn_dt = try allocator.alloc(u16, H_vg);
    defer allocator.free(gdn_dt);
    const gdn_nw = try allocator.alloc(u16, 128);
    defer allocator.free(gdn_nw);
    const gdn_out_w = try allocator.alloc(u16, H * Vdim);
    defer allocator.free(gdn_out_w);
    fillDetF16(gdn_qkv_w, 0x70C, 0.003);
    fillDetF16(gdn_z_w, 0x70D, 0.003);
    fillDetF16(gdn_a_w, 0x70E, 0.003);
    fillDetF16(gdn_b_w, 0x70F, 0.003);
    fillDetF16(gdn_cw, 0x710, 0.012);
    for (gdn_alog, 0..) |*al, hv| al.* = -1.2 + 0.04 * @as(f32, @floatFromInt(hv % 7));
    fillSmallF16(gdn_dt, 0x711, -0.4, 0.01);
    fillSmallF16(gdn_nw, 0x712, 1.0, 0.004);
    fillDetF16(gdn_out_w, 0x713, 0.003);

    // QSA L3 weights
    const H_q: usize = 16;
    const H_kv: usize = 2;
    const D_qsa: usize = 256;
    const qsa_qg_w = try allocator.alloc(u16, H_q * 2 * D_qsa * H);
    defer allocator.free(qsa_qg_w);
    const qsa_k_w = try allocator.alloc(u16, H_kv * D_qsa * H);
    defer allocator.free(qsa_k_w);
    const qsa_v_w = try allocator.alloc(u16, H_kv * D_qsa * H);
    defer allocator.free(qsa_v_w);
    const qsa_o_w = try allocator.alloc(u16, H * H_q * D_qsa);
    defer allocator.free(qsa_o_w);
    const qsa_qnw = try allocator.alloc(u16, D_qsa);
    defer allocator.free(qsa_qnw);
    const qsa_knw = try allocator.alloc(u16, D_qsa);
    defer allocator.free(qsa_knw);
    fillDetF16(qsa_qg_w, 0x714, 0.003);
    fillDetF16(qsa_k_w, 0x715, 0.004);
    fillDetF16(qsa_v_w, 0x716, 0.004);
    fillDetF16(qsa_o_w, 0x717, 0.003);
    fillSmallF16(qsa_qnw, 0x718, 0.0, 0.003);
    fillSmallF16(qsa_knw, 0x719, 0.0, 0.003);

    // Dense sublayer MLP per-layer (router + shared_gate + small dense FFN stand-in tested with moe_combine)
    const lm_head_w = try allocator.alloc(u16, Vocab * H);
    defer allocator.free(lm_head_w);
    fillDetF16(lm_head_w, 0x71A, 0.008);

    // Upload everything
    const ei8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(emb_i8), 128);
    const esc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(emb_sc), 128);
    const hc_nw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(hc_nw), 128);
    const hc_dn_d = try arena.allocUpload(device, std.mem.sliceAsBytes(hc_down), 128);
    const hc_up_d = try arena.allocUpload(device, std.mem.sliceAsBytes(hc_up), 128);
    const hc_ij_d = try arena.allocUpload(device, std.mem.sliceAsBytes(hc_inj), 128);
    const ple_e_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ple_e), 128);
    const ple_kp_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ple_kp), 128);
    const ple_vp_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ple_vp), 128);
    const ple_nwk_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ple_nwk), 128);
    const ple_nwq_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ple_nwq), 128);
    const ple_nwc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ple_nwc), 128);
    const ple_cw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ple_cw), 128);
    const gdn_qkvw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gdn_qkv_w), 128);
    const gdn_zw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gdn_z_w), 128);
    const gdn_aw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gdn_a_w), 128);
    const gdn_bw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gdn_b_w), 128);
    const gdn_cw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gdn_cw), 128);
    const gdn_al_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gdn_alog), 128);
    const gdn_dt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gdn_dt), 128);
    const gdn_nw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gdn_nw), 128);
    const gdn_ow_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gdn_out_w), 128);
    const qsa_qgw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qsa_qg_w), 128);
    const qsa_kw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qsa_k_w), 128);
    const qsa_vw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qsa_v_w), 128);
    const qsa_ow_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qsa_o_w), 128);
    const qsa_qnw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qsa_qnw), 128);
    const qsa_knw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qsa_knw), 128);
    const lm_d = try arena.allocUpload(device, std.mem.sliceAsBytes(lm_head_w), 128);

    const toks = [_]u32{ 2, 17, 5, 29, 3, 61, 8, 40, 12, 51, 7 };
    const tok_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&toks), 64);

    // State buffers across L0..L3
    const ple_cst_d = try arena.alloc(HCH * 9 * 2, 128);
    try arena.zeroSlice(allocator, device, ple_cst_d);
    var gdn_cst_d: [3]arena_mod.VramSlice = undefined;
    var gdn_st_d: [3]arena_mod.VramSlice = undefined;
    for (0..3) |gi| {
        gdn_cst_d[gi] = try arena.alloc(C_gdn * 3 * 2, 128);
        try arena.zeroSlice(allocator, device, gdn_cst_d[gi]);
        gdn_st_d[gi] = try arena.alloc(H_vg * 128 * 128 * 4, 256);
        try arena.zeroSlice(allocator, device, gdn_st_d[gi]);
    }
    const blk_tbl = [_]u32{0};
    const bt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&blk_tbl), 64);
    const qsa_kv_d = try arena.alloc(2 * H_kv * 16 * D_qsa * 2, 256);
    try arena.zeroSlice(allocator, device, qsa_kv_d);

    // Activations scratch
    const x_cur_d = try arena.alloc(M_pre * H * 2, 128);
    const s_d = try arena.alloc(M_pre * HCH * 2, 128);
    const s_hat_d = try arena.alloc(M_pre * HCH * 2, 128);
    const u_d = try arena.alloc(M_pre * R_hc * 2, 128);
    const g_log_d = try arena.alloc(M_pre * HCH * 2, 128);
    const inj_d = try arena.alloc(M_pre * HC * 2, 128);
    const blk_in_d = try arena.alloc(M_pre * H * 2, 128);
    const ple_k_d = try arena.alloc(M_pre * HCH * 2, 128);
    const ple_v_d = try arena.alloc(M_pre * H * 2, 128);
    const ple_g_d = try arena.alloc(M_pre * HCH * 2, 128);
    const ple_ci_d = try arena.alloc(M_pre * HCH * 2, 128);
    const gdn_qkv_d = try arena.alloc(M_pre * C_gdn * 2, 128);
    const gdn_z_d = try arena.alloc(M_pre * Vdim * 2, 128);
    const gdn_a_d = try arena.alloc(M_pre * H_vg * 2, 128);
    const gdn_b_d = try arena.alloc(M_pre * H_vg * 2, 128);
    const gdn_o_d = try arena.alloc(M_pre * Vdim * 2, 128);
    const qsa_qg_d = try arena.alloc(M_pre * H_q * 2 * D_qsa * 2, 128);
    const qsa_k_d = try arena.alloc(M_pre * H_kv * D_qsa * 2, 128);
    const qsa_v_d = try arena.alloc(M_pre * H_kv * D_qsa * 2, 128);
    const qsa_q_d = try arena.alloc(M_pre * H_q * D_qsa * 2, 128);
    const qsa_g_d = try arena.alloc(M_pre * H_q * D_qsa * 2, 128);
    const qsa_o_d = try arena.alloc(M_pre * H_q * D_qsa * 2, 128);
    const sub_o_d = try arena.alloc(M_pre * H * 2, 128);
    const logits_d = try arena.alloc(M_tot * Vocab * 2, 128);

    const batches = [_]struct { pos: u32, m: u32 }{
        .{ .pos = 0, .m = 8 },
        .{ .pos = 8, .m = 1 },
        .{ .pos = 9, .m = 1 },
        .{ .pos = 10, .m = 1 },
    };

    for (batches, 0..) |bch, bi| {
        const em_a = abi.Hix2Qwen4EmbedInt8Args{ .tok_ids_va = tok_d.va + bch.pos * 4, .row_i8_va = ei8_d.va, .row_scale_va = esc_d.va, .out_f16_va = x_cur_d.va, .m_tokens = bch.m, .hidden_size = H, .vocab_size = Vocab, .pad = 0 };
        try device.submitKernel(q, k.embed_int8, .{ bch.m, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_a), null);

        const exp_a = abi.Hix2Qwen4HcExpandArgs{ .x_va = x_cur_d.va, .out_va = s_d.va, .m_tokens = bch.m, .hidden_size = H, .hc_count = HC, .pad = 0 };
        try device.submitKernel(q, k.hc_expand, .{ bch.m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&exp_a), null);

        for (0..4) |layer| {
            if (layer == 1) {
                const e_va = ple_e_d.va + bch.pos * H * 2;
                try submitDenseMatmul(device, q, null, k.dense_gemv, e_va, ple_kp_d.va, ple_k_d.va, bch.m, HCH, H);
                try submitDenseMatmul(device, q, null, k.dense_gemv, e_va, ple_vp_d.va, ple_v_d.va, bch.m, H, H);
                const pga = abi.Hix2Qwen4PleGateArgs{ .h_in_va = s_d.va, .key_va = ple_k_d.va, .value_va = ple_v_d.va, .norm_key_w_va = ple_nwk_d.va, .norm_query_w_va = ple_nwq_d.va, .norm_conv_w_va = ple_nwc_d.va, .gated_out_va = ple_g_d.va, .conv_in_out_va = ple_ci_d.va, .m_tokens = bch.m, .hidden_size = H, .hc_count = HC, .eps = 1.0e-6 };
                try device.submitKernel(q, k.ple_gate, .{ bch.m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pga), null);
                const pca = abi.Hix2Qwen4PleConvAddArgs{ .h_io_va = s_d.va, .gated_va = ple_g_d.va, .conv_in_va = ple_ci_d.va, .conv_w_va = ple_cw_d.va, .conv_state_io_va = ple_cst_d.va, .m_tokens = bch.m, .total_dim = HCH, .kernel_size = 4, .dilation = 3, .update_state = 1, .pad = 0 };
                try device.submitKernel(q, k.ple_conv_add, .{ HCH / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pca), null);
            }

            const na = abi.Hix2Qwen4HcNormArgs{ .x_va = s_d.va, .weight_va = hc_nw_d.va, .out_va = s_hat_d.va, .m_tokens = bch.m, .hidden_size = H, .hc_count = HC, .eps = 1.0e-6 };
            try device.submitKernel(q, k.hc_norm, .{ bch.m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&na), null);
            try submitDenseMatmul(device, q, null, k.dense_gemv, s_hat_d.va, hc_dn_d.va, u_d.va, bch.m, R_hc, HCH);
            const sda = abi.Hix2Qwen4HcSiluDivArgs{ .x_io_va = u_d.va, .m_tokens = bch.m, .dim = R_hc, .inv_scale = 0.25, .pad = 0 };
            try device.submitKernel(q, k.hc_silu_div, .{ bch.m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sda), null);
            try submitDenseMatmul(device, q, null, k.dense_gemv, u_d.va, hc_up_d.va, g_log_d.va, bch.m, HCH, R_hc);
            try submitDenseMatmul(device, q, null, k.dense_gemv, s_hat_d.va, hc_ij_d.va, inj_d.va, bch.m, HC, HCH);
            const gma = abi.Hix2Qwen4HcGateMixArgs{ .s_hat_va = s_hat_d.va, .g_logits_va = g_log_d.va, .out_va = blk_in_d.va, .m_tokens = bch.m, .hidden_size = H, .hc_count = HC, .inv_hc = 0.25 };
            try device.submitKernel(q, k.hc_gate_mix, .{ bch.m, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gma), null);

            if (layer < 3) {
                try submitDenseMatmul(device, q, null, k.dense_gemv, blk_in_d.va, gdn_qkvw_d.va, gdn_qkv_d.va, bch.m, C_gdn, H);
                try submitDenseMatmul(device, q, null, k.dense_gemv, blk_in_d.va, gdn_zw_d.va, gdn_z_d.va, bch.m, Vdim, H);
                try submitDenseMatmul(device, q, null, k.dense_gemv, blk_in_d.va, gdn_aw_d.va, gdn_a_d.va, bch.m, H_vg, H);
                try submitDenseMatmul(device, q, null, k.dense_gemv, blk_in_d.va, gdn_bw_d.va, gdn_b_d.va, bch.m, H_vg, H);
                const gca = abi.Hix2Qwen4GdnConvSiluArgs{ .qkv_io_va = gdn_qkv_d.va, .conv_w_va = gdn_cw_d.va, .conv_state_io_va = gdn_cst_d[layer].va, .m_tokens = bch.m, .channels = C_gdn, .kernel_size = 4, .update_state = 1 };
                try device.submitKernel(q, k.gdn_conv_silu, .{ C_gdn / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gca), null);
                const gsa = abi.Hix2Qwen4GdnStepArgs{ .qkv_va = gdn_qkv_d.va, .z_va = gdn_z_d.va, .a_va = gdn_a_d.va, .b_va = gdn_b_d.va, .a_log_va = gdn_al_d.va, .dt_bias_va = gdn_dt_d.va, .norm_w_va = gdn_nw_d.va, .state_io_va = gdn_st_d[layer].va, .out_va = gdn_o_d.va, .m_tokens = bch.m, .num_k_heads = 16, .num_v_heads = H_vg, .head_dim = 128, .update_state = 1, .output_gate_type = 0, .eps = 1.0e-6, .q_scale = @floatCast(1.0 / @sqrt(128.0)) };
                try device.submitKernel(q, k.gdn_step, .{ H_vg, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gsa), null);
                try submitDenseMatmul(device, q, null, k.dense_gemv, gdn_o_d.va, gdn_ow_d.va, sub_o_d.va, bch.m, H, Vdim);
            } else {
                try submitDenseMatmul(device, q, null, k.dense_gemv, blk_in_d.va, qsa_qgw_d.va, qsa_qg_d.va, bch.m, H_q * 2 * D_qsa, H);
                try submitDenseMatmul(device, q, null, k.dense_gemv, blk_in_d.va, qsa_kw_d.va, qsa_k_d.va, bch.m, H_kv * D_qsa, H);
                try submitDenseMatmul(device, q, null, k.dense_gemv, blk_in_d.va, qsa_vw_d.va, qsa_v_d.va, bch.m, H_kv * D_qsa, H);
                const qpa = abi.Hix2Qwen4QsaPrepArgs{ .q_gate_va = qsa_qg_d.va, .k_va = qsa_k_d.va, .v_va = qsa_v_d.va, .q_norm_w_va = qsa_qnw_d.va, .k_norm_w_va = qsa_knw_d.va, .q_out_va = qsa_q_d.va, .gate_out_va = qsa_g_d.va, .kv_pool_va = qsa_kv_d.va, .block_table_va = bt_d.va, .m_tokens = bch.m, .pos_start = bch.pos, .num_q_heads = H_q, .num_kv_heads = H_kv, .head_dim = D_qsa, .rotary_dim = 64, .block_size = 16, .rope_theta = 10_000_000.0, .eps = 1.0e-6, .kv_mode = abi.HIX2_KV_MODE_FP16, .mrope_pos_va = 0, .mrope_len = 0, .rope_delta = 0, .kv_host_pool_va = 0, .kv_res_va = 0, .kv_stream_blocks = 0, .kv_stream_slots = 0 };
                try device.submitKernel(q, k.qsa_prep, .{ bch.m, H_q + H_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null);
                const qaa = abi.Hix2Qwen4QsaAttnArgs{ .q_va = qsa_q_d.va, .gate_va = qsa_g_d.va, .kv_pool_va = qsa_kv_d.va, .block_table_va = bt_d.va, .sel_blocks_va = 0, .sel_counts_va = 0, .out_va = qsa_o_d.va, .m_tokens = bch.m, .pos_start = bch.pos, .seq_len_total = bch.pos + bch.m, .num_q_heads = H_q, .num_kv_heads = H_kv, .head_dim = D_qsa, .block_size = 16, .compress_ratio = 4, .max_sel_blocks = 512, .use_sparse = 0, .attn_scale = 1.0 / 16.0, .kv_mode = abi.HIX2_KV_MODE_FP16, .kv_res_va = 0 };
                try device.submitKernel(q, k.qsa_attn, .{ bch.m, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qaa), null);
                try submitDenseMatmul(device, q, null, k.dense_gemv, qsa_o_d.va, qsa_ow_d.va, sub_o_d.va, bch.m, H, H_q * D_qsa);
            }

            const ca = abi.Hix2Qwen4HcCombineArgs{ .s_io_va = s_d.va, .sublayer_out_va = sub_o_d.va, .inj_logits_va = inj_d.va, .m_tokens = bch.m, .hidden_size = H, .hc_count = HC, .inv_hc = 0.25 };
            try device.submitKernel(q, k.hc_combine, .{ bch.m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ca), null);
        }

        // Final mixer -> lm_head
        const fna = abi.Hix2Qwen4HcNormArgs{ .x_va = s_d.va, .weight_va = hc_nw_d.va, .out_va = s_hat_d.va, .m_tokens = bch.m, .hidden_size = H, .hc_count = HC, .eps = 1.0e-6 };
        try device.submitKernel(q, k.hc_norm, .{ bch.m, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fna), null);
        try submitDenseMatmul(device, q, null, k.dense_gemv, s_hat_d.va, hc_dn_d.va, u_d.va, bch.m, R_hc, HCH);
        const fsda = abi.Hix2Qwen4HcSiluDivArgs{ .x_io_va = u_d.va, .m_tokens = bch.m, .dim = R_hc, .inv_scale = 0.25, .pad = 0 };
        try device.submitKernel(q, k.hc_silu_div, .{ bch.m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fsda), null);
        try submitDenseMatmul(device, q, null, k.dense_gemv, u_d.va, hc_up_d.va, g_log_d.va, bch.m, HCH, R_hc);
        const fgma = abi.Hix2Qwen4HcGateMixArgs{ .s_hat_va = s_hat_d.va, .g_logits_va = g_log_d.va, .out_va = blk_in_d.va, .m_tokens = bch.m, .hidden_size = H, .hc_count = HC, .inv_hc = 0.25 };
        try device.submitKernel(q, k.hc_gate_mix, .{ bch.m, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fgma), null);

        const maybe_sig: ?*hal.Signal = if (bi == batches.len - 1) sig else null;
        try submitDenseMatmul(device, q, maybe_sig, k.dense_gemv, blk_in_d.va, lm_d.va, logits_d.va + bch.pos * Vocab * 2, bch.m, Vocab, H);
    }
    try device.waitSignal(q, sig, 10_000_000_000);

    const got_logits = try allocator.alloc(u16, M_tot * Vocab);
    defer allocator.free(got_logits);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_logits), logits_d);

    // CPU F64 E2E Oracle across all 11 tokens sequentially!
    const s_cpu = try allocator.alloc(f64, M_tot * HCH);
    defer allocator.free(s_cpu);
    for (toks, 0..) |tok, t| {
        const sc = util.common.f16BitsToF64(emb_sc[tok]);
        for (0..H) |i| {
            const ev = roundF16F64(@as(f64, @floatFromInt(emb_i8[tok * H + i])) * sc);
            for (0..HC) |c| s_cpu[(t * HC + c) * H + i] = ev;
        }
    }

    const s_hat = try allocator.alloc(f64, M_tot * HCH);
    defer allocator.free(s_hat);
    const u_buf = try allocator.alloc(f64, M_tot * R_hc);
    defer allocator.free(u_buf);
    const g_log = try allocator.alloc(f64, M_tot * HCH);
    defer allocator.free(g_log);
    const inj = try allocator.alloc(f64, M_tot * HC);
    defer allocator.free(inj);
    const blk_in = try allocator.alloc(f64, M_tot * H);
    defer allocator.free(blk_in);
    const sub_o = try allocator.alloc(f64, M_tot * H);
    defer allocator.free(sub_o);

    const gdn_qkv = try allocator.alloc(f64, M_tot * C_gdn);
    defer allocator.free(gdn_qkv);
    const gdn_z = try allocator.alloc(f64, M_tot * Vdim);
    defer allocator.free(gdn_z);
    const gdn_a = try allocator.alloc(f64, M_tot * H_vg);
    defer allocator.free(gdn_a);
    const gdn_b = try allocator.alloc(f64, M_tot * H_vg);
    defer allocator.free(gdn_b);
    const gdn_o = try allocator.alloc(f64, M_tot * Vdim);
    defer allocator.free(gdn_o);
    const gdn_s = try allocator.alloc(f64, H_vg * 128 * 128);
    defer allocator.free(gdn_s);

    for (0..4) |layer| {
        if (layer == 1) {
            const ef64 = try allocator.alloc(f64, M_tot * H);
            defer allocator.free(ef64);
            f16SliceToF64(ple_e, ef64);
            const pk = try allocator.alloc(f64, M_tot * HCH);
            defer allocator.free(pk);
            const pv = try allocator.alloc(f64, M_tot * H);
            defer allocator.free(pv);
            denseMatmulF64(ef64, ple_kp, pk, M_tot, HCH, H);
            denseMatmulF64(ef64, ple_vp, pv, M_tot, H, H);
            const pg = try allocator.alloc(f64, M_tot * HCH);
            defer allocator.free(pg);
            const pci = try allocator.alloc(f64, M_tot * HCH);
            defer allocator.free(pci);
            var kn: [H]f64 = undefined;
            var qn: [H]f64 = undefined;
            for (0..M_tot) |t| {
                for (0..HC) |c| {
                    const soff = (t * HC + c) * H;
                    gemmaRmsNormF64(pk[soff..][0..H], ple_nwk[c * H ..][0..H], &kn, 1.0e-6);
                    gemmaRmsNormF64(s_cpu[soff..][0..H], ple_nwq[c * H ..][0..H], &qn, 1.0e-6);
                    var dot: f64 = 0.0;
                    for (0..H) |i| dot += kn[i] * qn[i];
                    const d = dot / @sqrt(@as(f64, @floatFromInt(H)));
                    const sgn: f64 = if (d > 0.0) 1.0 else if (d < 0.0) -1.0 else 0.0;
                    const gg = 1.0 / (1.0 + @exp(-(sgn * @sqrt(@max(@abs(d), 1.0e-6)))));
                    for (0..H) |i| pg[soff + i] = roundF16F64(gg * pv[t * H + i]);
                    gemmaRmsNormF64(pg[soff..][0..H], ple_nwc[c * H ..][0..H], pci[soff..][0..H], 1.0e-6);
                }
            }
            for (0..M_tot) |t| {
                for (0..HCH) |ch| {
                    var y: f64 = 0.0;
                    for (0..4) |kk| {
                        const st_t: isize = @as(isize, @intCast(t)) - @as(isize, @intCast((3 - kk) * 3));
                        const xv: f64 = if (st_t >= 0) pci[@as(usize, @intCast(st_t)) * HCH + ch] else 0.0;
                        y += util.common.f16BitsToF64(ple_cw[ch * 4 + kk]) * xv;
                    }
                    const yr = roundF16F64(y);
                    s_cpu[t * HCH + ch] = roundF16F64(s_cpu[t * HCH + ch] + pg[t * HCH + ch] + yr / (1.0 + @exp(-yr)));
                }
            }
        }

        // HC mix
        for (0..M_tot) |t| {
            for (0..HC) |c| {
                gemmaRmsNormF64(s_cpu[(t * HC + c) * H ..][0..H], hc_nw[c * H ..][0..H], s_hat[(t * HC + c) * H ..][0..H], 1.0e-6);
            }
        }
        denseMatmulF64(s_hat, hc_down, u_buf, M_tot, R_hc, HCH);
        for (u_buf) |*v| {
            const sv = v.* * 0.25;
            v.* = roundF16F64(sv / (1.0 + @exp(-sv)));
        }
        denseMatmulF64(u_buf, hc_up, g_log, M_tot, HCH, R_hc);
        denseMatmulF64(s_hat, hc_inj, inj, M_tot, HC, HCH);
        for (0..M_tot) |t| {
            for (0..H) |i| {
                var acc: f64 = 0.0;
                for (0..HC) |c| {
                    acc += (1.0 / (1.0 + @exp(-g_log[(t * HC + c) * H + i]))) * s_hat[(t * HC + c) * H + i];
                }
                blk_in[t * H + i] = roundF16F64(acc * 0.25);
            }
        }

        if (layer < 3) {
            denseMatmulF64(blk_in, gdn_qkv_w, gdn_qkv, M_tot, C_gdn, H);
            denseMatmulF64(blk_in, gdn_z_w, gdn_z, M_tot, Vdim, H);
            denseMatmulF64(blk_in, gdn_a_w, gdn_a, M_tot, H_vg, H);
            denseMatmulF64(blk_in, gdn_b_w, gdn_b, M_tot, H_vg, H);

            // Careful: causal conv1d per chunk cleanly matches decode chunk boundaries (M=8 prefill, then t=8,9,10)!
            const chunks = [_]struct { s: usize, l: usize }{
                .{ .s = 0, .l = 8 },
                .{ .s = 8, .l = 1 },
                .{ .s = 9, .l = 1 },
                .{ .s = 10, .l = 1 },
            };
            const qkv_c = try allocator.alloc(f64, M_tot * C_gdn);
            defer allocator.free(qkv_c);
            for (chunks) |ch| {
                for (ch.s..ch.s + ch.l) |t| {
                    for (0..C_gdn) |c_i| {
                        var y: f64 = 0.0;
                        for (0..4) |kk| {
                            const st_t: isize = @as(isize, @intCast(t)) - @as(isize, @intCast(3 - kk));
                            const xv: f64 = if (st_t >= 0) gdn_qkv[@as(usize, @intCast(st_t)) * C_gdn + c_i] else 0.0;
                            y += util.common.f16BitsToF64(gdn_cw[c_i * 4 + kk]) * xv;
                        }
                        qkv_c[t * C_gdn + c_i] = roundF16F64(y / (1.0 + @exp(-y)));
                    }
                }
            }
            @memset(gdn_s, 0.0);
            var qh: [128]f64 = undefined;
            var kh: [128]f64 = undefined;
            var yv: [128]f64 = undefined;
            var yn: [128]f64 = undefined;
            const inv_sd = 1.0 / @sqrt(128.0);
            for (0..M_tot) |t| {
                for (0..H_vg) |hv| {
                    const hk = hv / 2;
                    var sq_q: f64 = 0.0;
                    var sq_k: f64 = 0.0;
                    for (0..128) |i| {
                        const qv = qkv_c[t * C_gdn + hk * 128 + i];
                        const kv = qkv_c[t * C_gdn + 2048 + hk * 128 + i];
                        sq_q += qv * qv;
                        sq_k += kv * kv;
                    }
                    const iq = inv_sd / @sqrt(sq_q + 1.0e-6);
                    const ik = 1.0 / @sqrt(sq_k + 1.0e-6);
                    for (0..128) |i| {
                        qh[i] = qkv_c[t * C_gdn + hk * 128 + i] * iq;
                        kh[i] = qkv_c[t * C_gdn + 2048 + hk * 128 + i] * ik;
                    }
                    const x_dt = gdn_a[t * H_vg + hv] + util.common.f16BitsToF64(gdn_dt[hv]);
                    const sp = if (x_dt > 20.0) x_dt else @log(1.0 + @exp(x_dt));
                    const decay = @exp(-@exp(@as(f64, @floatCast(gdn_alog[hv]))) * sp);
                    const beta = 1.0 / (1.0 + @exp(-gdn_b[t * H_vg + hv]));
                    const S = gdn_s[hv * 128 * 128 ..][0 .. 128 * 128];
                    for (0..128) |j| {
                        var vp: f64 = 0.0;
                        for (0..128) |m| {
                            S[j * 128 + m] *= decay;
                            vp += S[j * 128 + m] * kh[m];
                        }
                        const delta = beta * (qkv_c[t * C_gdn + 4096 + hv * 128 + j] - vp);
                        var yj: f64 = 0.0;
                        for (0..128) |m| {
                            S[j * 128 + m] += delta * kh[m];
                            yj += S[j * 128 + m] * qh[m];
                        }
                        yv[j] = yj;
                    }
                    plainRmsNormF64(&yv, gdn_nw, &yn, 1.0e-6);
                    for (0..128) |i| {
                        const sz = 1.0 / (1.0 + @exp(-gdn_z[t * Vdim + hv * 128 + i]));
                        gdn_o[t * Vdim + hv * 128 + i] = roundF16F64(yn[i] * sz);
                    }
                }
            }
            denseMatmulF64(gdn_o, gdn_out_w, sub_o, M_tot, H, Vdim);
        } else {
            const qg = try allocator.alloc(f64, M_tot * H_q * 2 * D_qsa);
            defer allocator.free(qg);
            const kk_b = try allocator.alloc(f64, M_tot * H_kv * D_qsa);
            defer allocator.free(kk_b);
            const vv_b = try allocator.alloc(f64, M_tot * H_kv * D_qsa);
            defer allocator.free(vv_b);
            const oo_b = try allocator.alloc(f64, M_tot * H_q * D_qsa);
            defer allocator.free(oo_b);
            denseMatmulF64(blk_in, qsa_qg_w, qg, M_tot, H_q * 2 * D_qsa, H);
            denseMatmulF64(blk_in, qsa_k_w, kk_b, M_tot, H_kv * D_qsa, H);
            denseMatmulF64(blk_in, qsa_v_w, vv_b, M_tot, H_kv * D_qsa, H);

            const Q_r = try allocator.alloc(f64, M_tot * H_q * D_qsa);
            defer allocator.free(Q_r);
            const K_r = try allocator.alloc(f64, M_tot * H_kv * D_qsa);
            defer allocator.free(K_r);
            var tmpd: [D_qsa]f64 = undefined;
            for (0..M_tot) |t| {
                for (0..H_q) |h| {
                    const base = (t * H_q * 2 + h * 2) * D_qsa;
                    for (0..D_qsa) |d| tmpd[d] = qg[base + d];
                    gemmaRmsNormF64(&tmpd, qsa_qnw, Q_r[(t * H_q + h) * D_qsa ..][0..D_qsa], 1.0e-6);
                    partialNeoxRopeInplaceF64(Q_r[(t * H_q + h) * D_qsa ..][0..D_qsa], @intCast(t), 64, 10_000_000.0);
                }
                for (0..H_kv) |kh| {
                    const base = (t * H_kv + kh) * D_qsa;
                    for (0..D_qsa) |d| tmpd[d] = kk_b[base + d];
                    gemmaRmsNormF64(&tmpd, qsa_knw, K_r[base..][0..D_qsa], 1.0e-6);
                    partialNeoxRopeInplaceF64(K_r[base..][0..D_qsa], @intCast(t), 64, 10_000_000.0);
                }
            }
            var sc_b: [M_tot]f64 = undefined;
            for (0..M_tot) |t| {
                for (0..H_q) |h| {
                    const kh = h / 8;
                    const qv = Q_r[(t * H_q + h) * D_qsa ..][0..D_qsa];
                    var mv: f64 = -1.0e30;
                    for (0..t + 1) |kp| {
                        var dot: f64 = 0.0;
                        const kv = K_r[(kp * H_kv + kh) * D_qsa ..][0..D_qsa];
                        for (0..D_qsa) |d| dot += qv[d] * kv[d];
                        sc_b[kp] = dot / 16.0;
                        mv = @max(mv, sc_b[kp]);
                    }
                    var sum_e: f64 = 0.0;
                    for (0..t + 1) |kp| {
                        sc_b[kp] = @exp(sc_b[kp] - mv);
                        sum_e += sc_b[kp];
                    }
                    const g_base = (t * H_q * 2 + h * 2 + 1) * D_qsa;
                    for (0..D_qsa) |d| {
                        var acc: f64 = 0.0;
                        for (0..t + 1) |kp| acc += (sc_b[kp] / sum_e) * vv_b[(kp * H_kv + kh) * D_qsa + d];
                        const sig_g = 1.0 / (1.0 + @exp(-qg[g_base + d]));
                        oo_b[(t * H_q + h) * D_qsa + d] = roundF16F64(acc * sig_g);
                    }
                }
            }
            denseMatmulF64(oo_b, qsa_o_w, sub_o, M_tot, H, H_q * D_qsa);
        }

        for (0..M_tot) |t| {
            for (0..HC) |c| {
                const alpha = 2.0 / (1.0 + @exp(-(inj[t * HC + c] * 0.25)));
                for (0..H) |i| {
                    const idx = (t * HC + c) * H + i;
                    s_cpu[idx] = roundF16F64(s_cpu[idx] + alpha * sub_o[t * H + i]);
                }
            }
        }
    }

    // Final mixer + lm_head
    for (0..M_tot) |t| {
        for (0..HC) |c| gemmaRmsNormF64(s_cpu[(t * HC + c) * H ..][0..H], hc_nw[c * H ..][0..H], s_hat[(t * HC + c) * H ..][0..H], 1.0e-6);
    }
    denseMatmulF64(s_hat, hc_down, u_buf, M_tot, R_hc, HCH);
    for (u_buf) |*v| {
        const sv = v.* * 0.25;
        v.* = roundF16F64(sv / (1.0 + @exp(-sv)));
    }
    denseMatmulF64(u_buf, hc_up, g_log, M_tot, HCH, R_hc);
    for (0..M_tot) |t| {
        for (0..H) |i| {
            var acc: f64 = 0.0;
            for (0..HC) |c| acc += (1.0 / (1.0 + @exp(-g_log[(t * HC + c) * H + i]))) * s_hat[(t * HC + c) * H + i];
            blk_in[t * H + i] = roundF16F64(acc * 0.25);
        }
    }
    const logits_ref = try allocator.alloc(f64, M_tot * Vocab);
    defer allocator.free(logits_ref);
    denseMatmulF64(blk_in, lm_head_w, logits_ref, M_tot, Vocab, H);

    const st_e2e = compareF16VsF64(got_logits, logits_ref);
    if (st_e2e.exceedsRel(5.0e-3)) {
        try out.print("[FAIL] qwen4_4layer_e2e (L0=GDN, L1=PLE+GDN, L2=GDN, L3=QSA, M=8+3): rel_l2={e:.3} max_abs={e:.3}\n", .{ st_e2e.rel_l2, st_e2e.max_abs });
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_4layer_e2e (L0=GDN, L1=PLE+GDN, L2=GDN, L3=QSA, M=8+3): rel_l2={e:.3} max_abs={e:.3}\n", .{ st_e2e.rel_l2, st_e2e.max_abs });
}

fn testGdnBatchedFusedSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const H_k: usize = 4;
    const H_v: usize = 8;
    const D: usize = 128;
    const Vdim: usize = H_v * D;
    const C: usize = 2 * H_k * D + Vdim;
    const B: usize = 4;
    const m_lens = [B]u32{ 1, 2, 1, 3 };
    const tok_offs = [B]u32{ 0, 1, 3, 4 };
    const M_tot: usize = 7;

    const qkv = try allocator.alloc(u16, M_tot * C);
    defer allocator.free(qkv);
    const z = try allocator.alloc(u16, M_tot * Vdim);
    defer allocator.free(z);
    const a = try allocator.alloc(u16, M_tot * H_v);
    defer allocator.free(a);
    const b_arr = try allocator.alloc(u16, M_tot * H_v);
    defer allocator.free(b_arr);
    const alog = try allocator.alloc(f32, H_v);
    defer allocator.free(alog);
    const dt = try allocator.alloc(u16, H_v);
    defer allocator.free(dt);
    const nw = try allocator.alloc(u16, D);
    defer allocator.free(nw);
    const ics = try allocator.alloc(u16, Vdim);
    defer allocator.free(ics);

    fillDetF16(qkv, 0x9101, 0.04);
    fillDetF16(z, 0x9102, 0.05);
    fillSmallF16(a, 0x9103, 0.0, 0.01);
    fillSmallF16(b_arr, 0x9104, 0.0, 0.01);
    fillSmallF16(dt, 0x9105, 0.0, 0.01);
    fillSmallF16(nw, 0x9106, 0.1, 0.005);
    fillSmallF16(ics, 0x9107, 1.0, 0.002);
    for (alog, 0..) |*v, i| v.* = -0.3 + 0.05 * @as(f32, @floatFromInt(i));

    const qkv_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qkv), 256);
    const z_d = try arena.allocUpload(device, std.mem.sliceAsBytes(z), 256);
    const a_d = try arena.allocUpload(device, std.mem.sliceAsBytes(a), 256);
    const b_d = try arena.allocUpload(device, std.mem.sliceAsBytes(b_arr), 256);
    const alog_d = try arena.allocUpload(device, std.mem.sliceAsBytes(alog), 256);
    const dt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(dt), 256);
    const nw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(nw), 256);
    const ics_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ics), 256);

    const state_sz = H_v * D * D * 4;
    var ref_states: [B]arena_mod.VramSlice = undefined;
    var bat_states: [B]arena_mod.VramSlice = undefined;
    var fus_states: [B]arena_mod.VramSlice = undefined;
    for (0..B) |bi| {
        ref_states[bi] = try arena.alloc(state_sz, 256);
        bat_states[bi] = try arena.alloc(state_sz, 256);
        fus_states[bi] = try arena.alloc(state_sz, 256);
        try arena.zeroSlice(allocator, device, ref_states[bi]);
        try arena.zeroSlice(allocator, device, bat_states[bi]);
        try arena.zeroSlice(allocator, device, fus_states[bi]);
    }

    const y_ref_d = try arena.alloc(M_tot * Vdim * 4, 256);
    const y_bat_d = try arena.alloc(M_tot * Vdim * 4, 256);
    const y_fus_d = try arena.alloc(M_tot * Vdim * 4, 256);
    const i8_ref_d = try arena.alloc(M_tot * Vdim, 256);
    const sc_ref_d = try arena.alloc(M_tot * 4, 256);
    const i8_fus_d = try arena.alloc(M_tot * Vdim, 256);
    const sc_fus_d = try arena.alloc(M_tot * 4, 256);
    const ctr_d = try arena.alloc(64, 256);
    try arena.zeroSlice(allocator, device, ctr_d);

    // 1. Reference: serial gdn_recurrence + gdn_norm_gate_fwht
    for (0..B) |bi| {
        const toff: u64 = tok_offs[bi];
        const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
            .qkv_va = qkv_d.va + toff * C * 2,
            .a_va = a_d.va + toff * H_v * 2,
            .b_va = b_d.va + toff * H_v * 2,
            .a_log_va = alog_d.va,
            .dt_bias_va = dt_d.va,
            .state_io_va = ref_states[bi].va,
            .y_raw_va = y_ref_d.va + toff * Vdim * 4,
            .m_tokens = m_lens[bi],
            .num_k_heads = H_k,
            .num_v_heads = H_v,
            .head_dim = D,
            .update_state = 1,
            .eps = 1.0e-6,
            .q_scale = 1.0 / @sqrt(@as(f32, D)),
            .pad = 0,
        };
        try device.submitKernel(q, k.gdn_recurrence, .{ H_v, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), null);
    }
    const gnfa = abi.Hix2Qwen4GdnNormGateFwhtArgs{
        .y_raw_va = y_ref_d.va,
        .z_va = z_d.va,
        .norm_w_va = nw_d.va,
        .inv_col_scale_va = ics_d.va,
        .out_i8_va = i8_ref_d.va,
        .out_sc_va = sc_ref_d.va,
        .m_tokens = M_tot,
        .num_v_heads = H_v,
        .head_dim = D,
        .output_gate_type = abi.HIX2_QWEN4_OUTPUT_GATE_SILU,
        .col_off = 0,
        .seed = abi.HIX2_SEED_COL,
        .eps = 1.0e-6,
        .pad = 0,
    };
    try device.submitKernel(q, k.gdn_norm_gate_fwht, .{ M_tot, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gnfa), null);

    // 2. Batched recurrence across B=4
    var bat_vas: [4]u64 = undefined;
    var fus_vas: [4]u64 = undefined;
    for (0..B) |bi| {
        bat_vas[bi] = bat_states[bi].va;
        fus_vas[bi] = fus_states[bi].va;
    }
    const grba = abi.Hix2Qwen4GdnRecurrenceBatchedArgs{
        .qkv_va = qkv_d.va,
        .a_va = a_d.va,
        .b_va = b_d.va,
        .a_log_va = alog_d.va,
        .dt_bias_va = dt_d.va,
        .y_raw_va = y_bat_d.va,
        .state_io_vas = bat_vas,
        .tok_offs = tok_offs,
        .m_tokens = m_lens,
        .batch_count = B,
        .num_k_heads = H_k,
        .num_v_heads = H_v,
        .head_dim = D,
        .update_state = 1,
        .eps = 1.0e-6,
        .q_scale = 1.0 / @sqrt(@as(f32, D)),
        .pad = 0,
    };
    try device.submitKernel(q, k.gdn_recurrence_batched, .{ H_v, 8, B }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&grba), null);

    // 3. Fused recurrence + norm_gate_fwht_i8 (test both m=1 and m>1 items across B=4)
    const rfwa = abi.Hix2Qwen4GdnRecNormGateFwhtArgs{
        .qkv_va = qkv_d.va,
        .a_va = a_d.va,
        .b_va = b_d.va,
        .a_log_va = alog_d.va,
        .dt_bias_va = dt_d.va,
        .y_raw_va = y_fus_d.va,
        .z_va = z_d.va,
        .norm_w_va = nw_d.va,
        .inv_col_scale_va = ics_d.va,
        .out_i8_va = i8_fus_d.va,
        .out_sc_va = sc_fus_d.va,
        .arrive_ctr_va = ctr_d.va,
        .state_io_vas = fus_vas,
        .tok_offs = tok_offs,
        .m_tokens = m_lens,
        .batch_count = B,
        .num_k_heads = H_k,
        .num_v_heads = H_v,
        .head_dim = D,
        .update_state = 1,
        .output_gate_type = abi.HIX2_QWEN4_OUTPUT_GATE_SILU,
        .col_off = 0,
        .seed = abi.HIX2_SEED_COL,
        .eps = 1.0e-6,
        .q_scale = 1.0 / @sqrt(@as(f32, D)),
    };
    try device.submitKernel(q, k.gdn_rec_norm_gate_fwht, .{ H_v, 4, B }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rfwa), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const y_ref = try allocator.alloc(f32, M_tot * Vdim);
    defer allocator.free(y_ref);
    const y_bat = try allocator.alloc(f32, M_tot * Vdim);
    defer allocator.free(y_bat);
    const i8_ref = try allocator.alloc(u8, M_tot * Vdim);
    defer allocator.free(i8_ref);
    const i8_fus = try allocator.alloc(u8, M_tot * Vdim);
    defer allocator.free(i8_fus);
    const sc_ref = try allocator.alloc(f32, M_tot);
    defer allocator.free(sc_ref);
    const sc_fus = try allocator.alloc(f32, M_tot);
    defer allocator.free(sc_fus);

    try arena.copyOut(device, std.mem.sliceAsBytes(y_ref), y_ref_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(y_bat), y_bat_d);
    try arena.copyOut(device, i8_ref, i8_ref_d);
    try arena.copyOut(device, i8_fus, i8_fus_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(sc_ref), sc_ref_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(sc_fus), sc_fus_d);

    for (y_ref, y_bat) |yr, yb| {
        if (@abs(yr - yb) > 1.0e-6) {
            try out.print("[FAIL] qwen4_gdn_batched_parity: y mismatch {d} vs {d}\n", .{ yr, yb });
            return error.VerificationFailed;
        }
    }
    if (!std.mem.eql(u8, i8_ref, i8_fus)) {
        try out.print("[FAIL] qwen4_gdn_fused_parity: out_i8 mismatch\n", .{});
        return error.VerificationFailed;
    }
    for (sc_ref, sc_fus) |sr, sf| {
        if (sr != sf) {
            try out.print("[FAIL] qwen4_gdn_fused_parity: out_sc mismatch {e:.6} vs {e:.6}\n", .{ sr, sf });
            return error.VerificationFailed;
        }
    }
    var ctr_host: [B]u32 = undefined;
    try arena.copyOut(device, std.mem.sliceAsBytes(&ctr_host), ctr_d);
    for (ctr_host, 0..) |cv, bi| {
        if (cv != 0) {
            try out.print("[FAIL] qwen4_gdn_fused_parity: arrive_ctr[{d}]={d} != 0\n", .{ bi, cv });
            return error.VerificationFailed;
        }
    }
    try out.print("[PASS] qwen4_gdn_batched_fused (B=4, M=1+2+1+3, exact i8/sc parity + self-reset)\n", .{});
}

fn testGdnConv2dAndChunkSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const H_k: usize = 16;
    const H_v: usize = 32;
    const D: usize = 128;
    const Vdim: usize = H_v * D;
    const C: usize = 2 * H_k * D + Vdim; // 8192

    inline for ([_]usize{ 5, 20, 65 }) |M| {
        const saved = arena.mark();
        defer arena.reset(saved);

        const qkv_in = try allocator.alloc(u16, M * C);
        defer allocator.free(qkv_in);
        const cw = try allocator.alloc(u16, C * 4);
        defer allocator.free(cw);
        const cst_init = try allocator.alloc(u16, C * 3);
        defer allocator.free(cst_init);
        const a_h = try allocator.alloc(u16, M * H_v);
        defer allocator.free(a_h);
        const b_h = try allocator.alloc(u16, M * H_v);
        defer allocator.free(b_h);
        const alog = try allocator.alloc(f32, H_v);
        defer allocator.free(alog);
        const dt = try allocator.alloc(u16, H_v);
        defer allocator.free(dt);
        const rst_init = try allocator.alloc(f32, H_v * D * D);
        defer allocator.free(rst_init);

        fillDetF16(qkv_in, 0xA100 + @as(u32, M), 0.04);
        fillDetF16(cw, 0xA200 + @as(u32, M), 0.05);
        fillDetF16(cst_init, 0xA300 + @as(u32, M), 0.04);
        fillSmallF16(a_h, 0xA400 + @as(u32, M), 0.0, 0.01);
        fillSmallF16(b_h, 0xA500 + @as(u32, M), 0.0, 0.01);
        fillSmallF16(dt, 0xA600 + @as(u32, M), 0.0, 0.01);
        for (alog, 0..) |*v, i| v.* = -0.3 + 0.02 * @as(f32, @floatFromInt(i));
        for (rst_init, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 17)) - 8)) * 0.005;

        const qkv_1d_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qkv_in), 256);
        const qkv_src_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qkv_in), 256);
        const qkv_2d_d = try arena.alloc(M * C * 2, 256);
        const cw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(cw), 256);
        const cst_1d_d = try arena.allocUpload(device, std.mem.sliceAsBytes(cst_init), 256);
        const cst_2d_d = try arena.allocUpload(device, std.mem.sliceAsBytes(cst_init), 256);

        // 1. Conv1D vs Conv2D bit-exact parity
        const c1a = abi.Hix2Qwen4GdnConvSiluArgs{
            .qkv_io_va = qkv_1d_d.va,
            .conv_w_va = cw_d.va,
            .conv_state_io_va = cst_1d_d.va,
            .m_tokens = @intCast(M),
            .channels = C,
            .kernel_size = 4,
            .update_state = 1,
        };
        try device.submitKernel(q, k.gdn_conv_silu, .{ C / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c1a), null);

        const conv_gx: u32 = @max(@as(u32, 1), (C + 511) / 512);
        const chunk_t: u32 = 4;
        const conv_gy: u32 = (@as(u32, @intCast(M)) + chunk_t - 1) / chunk_t;
        const c2a = abi.Hix2Qwen4GdnConvSilu2dArgs{
            .src_va = qkv_src_d.va,
            .dst_va = qkv_2d_d.va,
            .conv_w_va = cw_d.va,
            .conv_state_va = cst_2d_d.va,
            .m_tokens = @intCast(M),
            .channels = C,
            .kernel_size = 4,
            .chunk_t = chunk_t,
        };
        try device.submitKernel(q, k.gdn_conv_silu_2d, .{ conv_gx, conv_gy, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c2a), null);
        const cca = abi.Hix2Qwen4GdnConvStateCommitArgs{
            .src_va = qkv_src_d.va,
            .conv_state_io_va = cst_2d_d.va,
            .m_tokens = @intCast(M),
            .channels = C,
            .kernel_size = 4,
            .dilation = 1,
        };
        try device.submitKernel(q, k.gdn_conv_state_commit, .{ conv_gx, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cca), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const q1_host = try allocator.alloc(u16, M * C);
        defer allocator.free(q1_host);
        const q2_host = try allocator.alloc(u16, M * C);
        defer allocator.free(q2_host);
        const st1_host = try allocator.alloc(u16, C * 3);
        defer allocator.free(st1_host);
        const st2_host = try allocator.alloc(u16, C * 3);
        defer allocator.free(st2_host);
        try arena.copyOut(device, std.mem.sliceAsBytes(q1_host), qkv_1d_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(q2_host), qkv_2d_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(st1_host), cst_1d_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(st2_host), cst_2d_d);

        var conv_diffs: usize = 0;
        for (q1_host, q2_host, 0..) |b1, b2, idx| {
            if (b1 != b2) {
                if (conv_diffs < 5) {
                    const f1 = util.common.f16BitsToF64(b1);
                    const f2 = util.common.f16BitsToF64(b2);
                    try out.print("  [conv2d diff M={d} idx={d} t={d} c={d}] 1d=0x{x}({e:.6}) 2d=0x{x}({e:.6})\n", .{
                        M, idx, idx / C, idx % C, b1, f1, b2, f2,
                    });
                }
                conv_diffs += 1;
            }
        }
        var st_diffs: usize = 0;
        for (st1_host, st2_host) |b1, b2| {
            if (b1 != b2) st_diffs += 1;
        }
        if (conv_diffs != 0 or st_diffs != 0) {
            try out.print("[FAIL] qwen4_gdn_conv2d_parity (M={d}): qkv_diffs={d}/{d} st_diffs={d}\n", .{ M, conv_diffs, M * C, st_diffs });
            return error.VerificationFailed;
        }

        // 2. Chunkwise WY (BT=16 & BT=32) vs serial recurrence
        const a_d = try arena.allocUpload(device, std.mem.sliceAsBytes(a_h), 256);
        const b_d = try arena.allocUpload(device, std.mem.sliceAsBytes(b_h), 256);
        const al_d = try arena.allocUpload(device, std.mem.sliceAsBytes(alog), 256);
        const dt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(dt), 256);
        const rst_ref_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rst_init), 256);
        const y_ref_d = try arena.alloc(M * Vdim * 4, 256);

        const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
            .qkv_va = qkv_1d_d.va,
            .a_va = a_d.va,
            .b_va = b_d.va,
            .a_log_va = al_d.va,
            .dt_bias_va = dt_d.va,
            .state_io_va = rst_ref_d.va,
            .y_raw_va = y_ref_d.va,
            .m_tokens = @intCast(M),
            .num_k_heads = H_k,
            .num_v_heads = H_v,
            .head_dim = D,
            .update_state = 1,
            .eps = 1.0e-6,
            .q_scale = 1.0 / @sqrt(@as(f32, D)),
            .pad = 0,
        };
        try device.submitKernel(q, k.gdn_recurrence, .{ H_v, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const y_ref = try allocator.alloc(f32, M * Vdim);
        defer allocator.free(y_ref);
        const rst_ref = try allocator.alloc(f32, H_v * D * D);
        defer allocator.free(rst_ref);
        try arena.copyOut(device, std.mem.sliceAsBytes(y_ref), y_ref_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(rst_ref), rst_ref_d);

        inline for ([_]u32{ 16, 32 }) |bt| {
            const n_chunks: u32 = (@as(u32, @intCast(M)) + bt - 1) / bt;
            const w_d = try arena.alloc(M * Vdim * 4, 256);
            const uv_d = try arena.alloc(M * Vdim * 4, 256);
            const kend_d = try arena.alloc(M * Vdim * 4, 256);
            const qeff_d = try arena.alloc(M * Vdim * 4, 256);
            const ointra_d = try arena.alloc(M * Vdim * 4, 256);
            const decay_d = try arena.alloc(H_v * n_chunks * 4, 256);
            const rst_chk_d = try arena.allocUpload(device, std.mem.sliceAsBytes(rst_init), 256);
            const y_chk_d = try arena.alloc(M * Vdim * 4, 256);

            const cpa = abi.Hix2Qwen4GdnChunkPrepArgs{
                .qkv_va = qkv_1d_d.va,
                .a_va = a_d.va,
                .b_va = b_d.va,
                .a_log_va = al_d.va,
                .dt_bias_va = dt_d.va,
                .w_out_va = w_d.va,
                .uv_out_va = uv_d.va,
                .kend_out_va = kend_d.va,
                .qeff_out_va = qeff_d.va,
                .ointra_out_va = ointra_d.va,
                .decay_out_va = decay_d.va,
                .m_tokens = @intCast(M),
                .num_k_heads = H_k,
                .num_v_heads = H_v,
                .head_dim = D,
                .eps = 1.0e-6,
                .q_scale = 1.0 / @sqrt(@as(f32, D)),
            };
            const prep_k = if (bt == 32) k.gdn_chunk_prep_32 else k.gdn_chunk_prep_16;
            try device.submitKernel(q, prep_k, .{ H_v, n_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cpa), null);

            const csa = abi.Hix2Qwen4GdnChunkScanArgs{
                .w_va = w_d.va,
                .uv_va = uv_d.va,
                .kend_va = kend_d.va,
                .qeff_va = qeff_d.va,
                .ointra_va = ointra_d.va,
                .decay_va = decay_d.va,
                .state_io_va = rst_chk_d.va,
                .y_raw_va = y_chk_d.va,
                .m_tokens = @intCast(M),
                .num_v_heads = H_v,
                .head_dim = D,
                .update_state = 1,
            };
            const scan_k = if (bt == 32) k.gdn_chunk_scan_32 else k.gdn_chunk_scan_16;
            try device.submitKernel(q, scan_k, .{ H_v, 8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&csa), sig);
            try device.waitSignal(q, sig, 5_000_000_000);

            const y_chk = try allocator.alloc(f32, M * Vdim);
            defer allocator.free(y_chk);
            const rst_chk = try allocator.alloc(f32, H_v * D * D);
            defer allocator.free(rst_chk);
            try arena.copyOut(device, std.mem.sliceAsBytes(y_chk), y_chk_d);
            try arena.copyOut(device, std.mem.sliceAsBytes(rst_chk), rst_chk_d);

            var y_num: f64 = 0.0;
            var y_den: f64 = 0.0;
            for (y_ref, y_chk) |yr, yc| {
                const d = @as(f64, yr) - @as(f64, yc);
                y_num += d * d;
                y_den += @as(f64, yr) * @as(f64, yr);
            }
            const y_rel = if (y_den > 0) @sqrt(y_num / y_den) else @sqrt(y_num);

            var s_num: f64 = 0.0;
            var s_den: f64 = 0.0;
            for (rst_ref, rst_chk) |sr, sc| {
                const d = @as(f64, sr) - @as(f64, sc);
                s_num += d * d;
                s_den += @as(f64, sr) * @as(f64, sr);
            }
            const s_rel = if (s_den > 0) @sqrt(s_num / s_den) else @sqrt(s_num);
            if (!(y_rel < 1.0e-4) or !(s_rel < 1.0e-4)) {
                try out.print("[FAIL] qwen4_gdn_chunk_parity (M={d}, BT={d}): y_rel={e:.3} st_rel={e:.3}\n", .{ M, bt, y_rel, s_rel });
                return error.VerificationFailed;
            }
        }
        try out.print("[PASS] qwen4_gdn_conv2d_and_chunk (M={d}, conv2d_bit_exact=true, BT=16/32 parity ok)\n", .{M});
    }
}

fn testQsaMissPlanSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    const max_blks_per_seq: usize = 512;
    const sel_cnt: usize = 1200; // Exercises > CHUNK=1024 multi-chunk path
    const max_free_slots: usize = 64;
    const cpl: u32 = 4;
    const block_bytes: u64 = 4096;

    const sel_blocks = try allocator.alloc(u32, sel_cnt);
    defer allocator.free(sel_blocks);
    const ram_to_vram = try allocator.alloc(i32, max_blks_per_seq);
    defer allocator.free(ram_to_vram);
    const free_slots = try allocator.alloc(u32, max_free_slots);
    defer allocator.free(free_slots);

    @memset(ram_to_vram, -1);
    // Pre-seed resident hits at lb = 5 -> slot 100, lb = 120 -> slot 101
    ram_to_vram[5] = 100;
    ram_to_vram[120] = 101;
    for (0..max_free_slots) |i| free_slots[i] = @intCast(200 + i);

    // Fill sel_blocks with duplicates across cpl=4, hits, cross-chunk repeats, and 1 OOB block
    for (0..sel_cnt) |i| {
        if (i == sel_cnt - 1) {
            sel_blocks[i] = @intCast(max_blks_per_seq * cpl + 1); // OOB -> SLOT_NONE
        } else if (i % 10 == 0) {
            sel_blocks[i] = 5 * cpl + @as(u32, @intCast(i % 4)); // hit -> 100
        } else if (i % 10 == 1) {
            sel_blocks[i] = 120 * cpl + @as(u32, @intCast(i % 4)); // hit -> 101
        } else {
            // Maps to 80 distinct logical blocks (> max_free_slots=64 so clamp is also exercised!)
            const lb: u32 = @intCast(10 + (i % 80));
            sel_blocks[i] = lb * cpl + @as(u32, @intCast(i % 4));
        }
    }

    const sel_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sel_blocks), 256);
    const sel_cnt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&[_]u32{@intCast(sel_cnt)}), 64);
    const res_d = try arena.allocUpload(device, std.mem.sliceAsBytes(ram_to_vram), 256);
    const free_d = try arena.allocUpload(device, std.mem.sliceAsBytes(free_slots), 256);
    const planned_d = try arena.alloc(sel_cnt * 4, 256);
    const descs_d = try arena.alloc(max_free_slots * @sizeOf(abi.Hix2BlitDesc), 256);
    const miss_cnt_d = try arena.alloc(64, 256);

    const mpa = abi.Hix2Qwen4QsaMissPlanArgs{
        .sel_blocks_va = sel_d.va,
        .sel_count_va = sel_cnt_d.va,
        .ram_to_vram_slot_va = res_d.va,
        .free_vram_slots_va = free_d.va,
        .out_planned_vram_slots_va = planned_d.va,
        .out_blit_descs_va = descs_d.va,
        .miss_count_va = miss_cnt_d.va,
        .ram_pool_va = 0x1000_0000,
        .vram_pool_va = 0x2000_0000,
        .block_bytes = block_bytes,
        .ram_base_slot = 0,
        .max_blocks_per_seq = max_blks_per_seq,
        .max_sel_blocks = sel_cnt,
        .max_free_slots = max_free_slots,
        .comp_per_logical = cpl,
        .reset_miss_count = 1,
    };
    try device.submitKernel(q, k.qsa_miss_plan, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mpa), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    var miss_cnt: [1]u32 = .{0};
    try arena.copyOut(device, std.mem.sliceAsBytes(&miss_cnt), miss_cnt_d);
    if (miss_cnt[0] != max_free_slots) {
        try out.print("[FAIL] qwen4_qsa_miss_plan: miss_cnt={d} expected={d}\n", .{ miss_cnt[0], max_free_slots });
        return error.VerificationFailed;
    }

    const got_res = try allocator.alloc(i32, max_blks_per_seq);
    defer allocator.free(got_res);
    const got_planned = try allocator.alloc(u32, sel_cnt);
    defer allocator.free(got_planned);
    const got_descs = try allocator.alloc(abi.Hix2BlitDesc, max_free_slots);
    defer allocator.free(got_descs);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_res), res_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_planned), planned_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(got_descs), descs_d);

    for (0..sel_cnt) |i| {
        const lb = sel_blocks[i] / cpl;
        if (lb >= max_blks_per_seq) {
            if (got_planned[i] != 0xFFFF_FFFF) {
                try out.print("[FAIL] qwen4_qsa_miss_plan: OOB idx={d} got={d}\n", .{ i, got_planned[i] });
                return error.VerificationFailed;
            }
        } else {
            const expected_slot: u32 = if (got_res[lb] >= 0) @intCast(got_res[lb]) else 0xFFFF_FFFF;
            if (got_planned[i] != expected_slot) {
                try out.print("[FAIL] qwen4_qsa_miss_plan: idx={d} lb={d} planned={d} res={d}\n", .{ i, lb, got_planned[i], got_res[lb] });
                return error.VerificationFailed;
            }
        }
    }
    for (got_descs, 0..) |d, di| {
        const exp_dst = 0x2000_0000 + @as(u64, free_slots[di]) * block_bytes;
        if (d.dst_va != exp_dst or d.nbytes != block_bytes) {
            try out.print("[FAIL] qwen4_qsa_miss_plan: desc[{d}] dst=0x{x} expected=0x{x}\n", .{ di, d.dst_va, exp_dst });
            return error.VerificationFailed;
        }
    }
    try out.print("[PASS] qwen4_qsa_miss_plan (sel=1200 multi-chunk, cpl=4 dedup, hits+overflow clamp)\n", .{});
}

pub fn runTestQwen4(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const k = try loadQwen4TestKernels(allocator, io, device, hsaco_dir);
    var arena = try arena_mod.VramArena.init(device, 0, 256 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);
    errdefer {
        if (device.submitBarrier(q, &.{}, sig)) |_| {
            _ = device.waitSignal(q, sig, 5_000_000_000) catch {};
        } else |_| {}
    }

    try testHcSuite(allocator, device, q, sig, &k, &arena, 1, out);
    try testHcSuite(allocator, device, q, sig, &k, &arena, 4, out);
    try testPleSuite(allocator, device, q, sig, &k, &arena, out);
    try testGdnCase(allocator, device, q, sig, &k, &arena, .sigmoid, "sigmoid", out);
    try testGdnCase(allocator, device, q, sig, &k, &arena, .silu, "silu", out);
    try testGdnBatchedFusedSuite(allocator, device, q, sig, &k, &arena, out);
    try testGdnConv2dAndChunkSuite(allocator, device, q, sig, &k, &arena, out);
    try testQsaSuite(allocator, device, q, sig, &k, &arena, out);
    try testQsaMissPlanSuite(allocator, device, q, sig, &k, &arena, out);
    try testQsaKvStreamKernels(allocator, device, q, sig, &k, &arena, out);
    try testMoeAndEmbedSuite(allocator, device, q, sig, &k, &arena, out);
    try testSoftcapArgmaxMultiWgSuite(allocator, device, q, sig, &k, &arena, out);
    try testMtpKernelsSuite(allocator, device, q, sig, &k, &arena, out);
    try testFourLayerE2E(allocator, device, q, sig, &k, &arena, out);
    try out.flush();
}

fn testMtpKernelsSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const H: usize = 2048;
    const HC: usize = 4;
    const HCH: usize = HC * H;
    const m: usize = 3;
    const top_k: usize = 8;
    const n_exp: usize = 16;
    const inter: usize = 256;

    // 1. Full-8192 GemmaRMSNorm + BroadcastAdd + SwiGLU
    const x_h = try allocator.alloc(u16, m * HCH);
    defer allocator.free(x_h);
    const w_h = try allocator.alloc(u16, HCH);
    defer allocator.free(w_h);
    const emb_h = try allocator.alloc(u16, m * H);
    defer allocator.free(emb_h);
    const out_h = try allocator.alloc(u16, m * HCH);
    defer allocator.free(out_h);
    fillDetF16(x_h, 0x9101, 0.25);
    fillDetF16(w_h, 0x9102, 0.08);
    fillDetF16(emb_h, 0x9103, 0.20);

    const x_v = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 256);
    const w_v = try arena.allocUpload(device, std.mem.sliceAsBytes(w_h), 256);
    const emb_v = try arena.allocUpload(device, std.mem.sliceAsBytes(emb_h), 256);
    const norm_v = try arena.alloc(m * HCH * 2, 256);
    const badd_v = try arena.alloc(m * HCH * 2, 256);

    const na = abi.Hix2Qwen4MtpGemmaNormArgs{
        .x_va = x_v.va,
        .weight_va = w_v.va,
        .out_va = norm_v.va,
        .m_tokens = m,
        .dim = HCH,
        .eps = 1.0e-6,
        .pad = 0,
    };
    try device.submitKernel(q, k.mtp_gemma_rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&na), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(out_h), norm_v);

    const norm_ref = try allocator.alloc(f64, m * HCH);
    defer allocator.free(norm_ref);
    const row_f64 = try allocator.alloc(f64, HCH);
    defer allocator.free(row_f64);
    for (0..m) |ti| {
        for (0..HCH) |ci| row_f64[ci] = util.common.f16BitsToF64(x_h[ti * HCH + ci]);
        gemmaRmsNormF64(row_f64, w_h, norm_ref[ti * HCH ..][0..HCH], 1.0e-6);
    }
    const norm_st = compareF16VsF64(out_h, norm_ref);
    if (norm_st.exceedsRel(5.0e-3)) {
        try out.print("[FAIL] qwen4_mtp_gemma_rmsnorm: rel_l2={e:.3}\n", .{norm_st.rel_l2});
        return error.VerificationFailed;
    }

    const ba = abi.Hix2Qwen4MtpBroadcastAddArgs{
        .hidden_proj_va = norm_v.va,
        .embed_proj_va = emb_v.va,
        .out_va = badd_v.va,
        .m_tokens = m,
        .hidden_size = H,
        .hc_count = HC,
        .pad = 0,
    };
    const badd_work: u32 = @intCast(if ((H & 7) == 0 and ((norm_v.va | emb_v.va | badd_v.va) & 15) == 0) (m * HCH) >> 3 else (m * HCH));
    try device.submitKernel(q, k.mtp_broadcast_add, .{ (badd_work + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ba), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(out_h), badd_v);
    for (0..m) |ti| {
        for (0..HC) |c| {
            for (0..H) |j| {
                const idx = (ti * HC + c) * H + j;
                norm_ref[idx] = roundF16F64(norm_ref[idx] + util.common.f16BitsToF64(emb_h[ti * H + j]));
            }
        }
    }
    const ba_st = compareF16VsF64(out_h, norm_ref);
    if (ba_st.exceedsRel(5.0e-3)) {
        try out.print("[FAIL] qwen4_mtp_broadcast_add: rel_l2={e:.3}\n", .{ba_st.rel_l2});
        return error.VerificationFailed;
    }

    // 2. FP16 MoE gate_up_swiglu + down
    const moe_m: usize = 2;
    const pairs: usize = moe_m * top_k;
    const moe_x = try allocator.alloc(u16, moe_m * H);
    defer allocator.free(moe_x);
    const w13 = try allocator.alloc(u16, n_exp * 2 * inter * H);
    defer allocator.free(w13);
    const w2 = try allocator.alloc(u16, n_exp * H * inter);
    defer allocator.free(w2);
    const rids = try allocator.alloc(u32, pairs);
    defer allocator.free(rids);
    const moe_out = try allocator.alloc(u16, pairs * H);
    defer allocator.free(moe_out);

    fillDetF16(moe_x, 0x9201, 0.0025);
    fillDetF16(w13, 0x9202, 0.001);
    fillDetF16(w2, 0x9203, 0.001);
    for (0..pairs) |pi| rids[pi] = @intCast((pi * 5 + 3) % n_exp);

    const mx_v = try arena.allocUpload(device, std.mem.sliceAsBytes(moe_x), 256);
    const w13_v = try arena.allocUpload(device, std.mem.sliceAsBytes(w13), 256);
    const w2_v = try arena.allocUpload(device, std.mem.sliceAsBytes(w2), 256);
    const rids_v = try arena.allocUpload(device, std.mem.sliceAsBytes(rids), 256);
    const gu_v = try arena.alloc(pairs * inter * 2, 256);
    const dn_v = try arena.alloc(pairs * H * 2, 256);

    const gua = abi.Hix2Qwen4MtpMoeGateUpArgs{
        .x_va = mx_v.va,
        .w13_va = w13_v.va,
        .router_ids_va = rids_v.va,
        .out_va = gu_v.va,
        .m_tokens = moe_m,
        .top_k = top_k,
        .hidden_size = H,
        .inter_size = inter,
    };
    try device.submitKernel(q, k.mtp_moe_gate_up, .{ (inter + 1) / 2, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gua), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    const dna = abi.Hix2Qwen4MtpMoeDownArgs{
        .x_va = gu_v.va,
        .w2_va = w2_v.va,
        .router_ids_va = rids_v.va,
        .out_va = dn_v.va,
        .m_tokens = moe_m,
        .top_k = top_k,
        .hidden_size = H,
        .inter_size = inter,
    };
    try device.submitKernel(q, k.mtp_moe_down, .{ (H + 1) / 2, pairs, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dna), sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(moe_out), dn_v);

    const dn_ref = try allocator.alloc(f64, pairs * H);
    defer allocator.free(dn_ref);
    const gu_tmp = try allocator.alloc(f64, inter);
    defer allocator.free(gu_tmp);
    for (0..pairs) |pi| {
        const tok = pi / top_k;
        const eid = rids[pi];
        const e13 = eid * 2 * inter * H;
        for (0..inter) |ri| {
            var sg: f64 = 0.0;
            var su: f64 = 0.0;
            for (0..H) |ci| {
                const xv = util.common.f16BitsToF64(moe_x[tok * H + ci]);
                sg += xv * util.common.f16BitsToF64(w13[e13 + ri * H + ci]);
                su += xv * util.common.f16BitsToF64(w13[e13 + (inter + ri) * H + ci]);
            }
            const silu_g = sg / (1.0 + @exp(-sg));
            gu_tmp[ri] = roundF16F64(silu_g * su);
        }
        const e2 = eid * H * inter;
        for (0..H) |ri| {
            var sd: f64 = 0.0;
            for (0..inter) |ci| {
                sd += gu_tmp[ci] * util.common.f16BitsToF64(w2[e2 + ri * inter + ci]);
            }
            dn_ref[pi * H + ri] = roundF16F64(sd);
        }
    }
    const moe_st = compareF16VsF64(moe_out, dn_ref);
    if (moe_st.exceedsRel(5.0e-3)) {
        try out.print("[FAIL] qwen4_mtp_moe_f16: rel_l2={e:.3}\n", .{moe_st.rel_l2});
        return error.VerificationFailed;
    }

    try out.print("[PASS] qwen4_mtp_kernels (norm8192={e:.2}, badd={e:.2}, moe_f16={e:.2})\n", .{
        norm_st.rel_l2, ba_st.rel_l2, moe_st.rel_l2,
    });
}

// ---------------------------------------------------------------------------
// 11. QSA Host-Authoritative Streaming (`qwen4_qsa_kvstream.hsaco`) GPU Parity
// ---------------------------------------------------------------------------
fn testQsaKvStreamKernels(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: *const Qwen4TestKernels,
    arena: *arena_mod.VramArena,
    out: anytype,
) !void {
    const saved = arena.mark();
    defer arena.reset(saved);

    // Part A: GPU hix2_qwen4_qsa_kv_resolve_meta vs pure-Zig resolveSerialRef (bit-exact across multi-step eviction + overflow rollback)
    {
        const n_blocks: usize = 64;
        const n_slots: usize = 16;
        const blk_sz: u32 = 16;
        const r_comp: u32 = 4;
        const max_sel: u32 = 64;
        const max_items: usize = 4;

        const bt_len: usize = 32;
        const bt0 = try allocator.alloc(i32, bt_len);
        defer allocator.free(bt0);
        const bt1 = try allocator.alloc(i32, bt_len);
        defer allocator.free(bt1);
        for (0..bt_len) |i| {
            bt0[i] = @intCast((i * 7 + 3) % n_blocks);
            bt1[i] = @intCast((i * 11 + 5) % n_blocks);
        }
        const sel0 = try allocator.alloc(u32, 8 * max_sel);
        defer allocator.free(sel0);
        const cnt0 = [_]u32{ 5, 7, 4, 6, 8, 9, 3, 24 };
        for (0..sel0.len) |i| sel0[i] = @intCast((i * 13 + 1) % 200);

        const bt0_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bt0), 256);
        const bt1_d = try arena.allocUpload(device, std.mem.sliceAsBytes(bt1), 256);
        const sel0_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sel0), 256);
        const cnt0_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&cnt0), 256);

        const items_d = try arena.alloc(max_items * @sizeOf(abi.Hix2Qwen4QsaKvResolveItem), 256);
        const res_d = try arena.alloc(n_blocks * 4, 256);
        const sb_d = try arena.alloc(n_slots * 4, 256);
        const ss_d = try arena.alloc(n_slots * 2 * 4, 256);
        const ctl_d = try arena.alloc(qsa_kvstream.CTL_LEN * 4, 256);
        const mb_d = try arena.alloc(n_slots * 4, 256);
        const ms_d = try arena.alloc(n_slots * 4, 256);

        const rr_args = abi.Hix2Qwen4QsaKvResetRingArgs{
            .res_va = res_d.va,
            .slot_block_va = sb_d.va,
            .slot_state_va = ss_d.va,
            .ctl_va = ctl_d.va,
            .n_blocks = n_blocks,
            .n_slots = n_slots,
        };
        try device.submitKernel(q, k.qsa_kv_reset_ring, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rr_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);
        try arena.zeroSlice(allocator, device, ctl_d); // ensure ctl[0] = 0

        const ref_res = try allocator.alloc(i32, n_blocks);
        defer allocator.free(ref_res);
        @memset(ref_res, -1);
        const ref_sb = try allocator.alloc(i32, n_slots);
        defer allocator.free(ref_sb);
        @memset(ref_sb, -1);
        const ref_ss = try allocator.alloc(i32, n_slots * 2);
        defer allocator.free(ref_ss);
        @memset(ref_ss, 0);
        var ref_ctl: [qsa_kvstream.CTL_LEN]i32 = @splat(0);
        var ref_mb: [n_slots]i32 = @splat(0);
        var ref_ms: [n_slots]i32 = @splat(0);

        const got_res = try allocator.alloc(i32, n_blocks);
        defer allocator.free(got_res);
        const got_sb = try allocator.alloc(i32, n_slots);
        defer allocator.free(got_sb);
        const got_ss = try allocator.alloc(i32, n_slots * 2);
        defer allocator.free(got_ss);
        var got_ctl: [qsa_kvstream.CTL_LEN]i32 = @splat(0);
        var got_mb: [n_slots]i32 = @splat(0);
        var got_ms: [n_slots]i32 = @splat(0);

        const StepSpec = struct { n: usize, items: [2]abi.Hix2Qwen4QsaKvResolveItem };
        const steps = [_]StepSpec{
            // Step 1: initial dense cold misses
            .{ .n = 1, .items = .{ .{ .block_table_va = bt0_d.va, .sel_blocks_va = 0, .sel_counts_va = 0, .pos_start = 10, .m_tokens = 2, .use_sparse = 0, .pad = 0 }, std.mem.zeroes(abi.Hix2Qwen4QsaKvResolveItem) } },
            // Step 2: mixed dense + sparse (hits + new misses)
            .{ .n = 2, .items = .{ .{ .block_table_va = bt0_d.va, .sel_blocks_va = 0, .sel_counts_va = 0, .pos_start = 48, .m_tokens = 3, .use_sparse = 0, .pad = 0 }, .{ .block_table_va = bt1_d.va, .sel_blocks_va = sel0_d.va, .sel_counts_va = cnt0_d.va, .pos_start = 160, .m_tokens = 2, .use_sparse = 1, .pad = 0 } } },
            // Step 3: CLOCK eviction pressure (> 16 unique blocks across steps)
            .{ .n = 1, .items = .{ .{ .block_table_va = bt1_d.va, .sel_blocks_va = sel0_d.va, .sel_counts_va = cnt0_d.va, .pos_start = 240, .m_tokens = 4, .use_sparse = 1, .pad = 0 }, std.mem.zeroes(abi.Hix2Qwen4QsaKvResolveItem) } },
            // Step 4: overflow (>16 unique misses in single step via cnt0[7]=24) -> rollback -2 to -1 & ctl[3]=1
            .{ .n = 1, .items = .{ .{ .block_table_va = bt0_d.va, .sel_blocks_va = 0, .sel_counts_va = 0, .pos_start = 320, .m_tokens = 1, .use_sparse = 0, .pad = 0 }, std.mem.zeroes(abi.Hix2Qwen4QsaKvResolveItem) } },
        };

        var ref_bids = std.ArrayList(i32).empty;
        defer ref_bids.deinit(allocator);
        for (steps, 0..) |st, si| {
            // Update step 4's last step to exceed 16 misses using a fresh full-table dense span
            var cur_items = st.items;
            if (si == 3) {
                cur_items[0].pos_start = 300; // 0..300 -> 19 logical blocks
            }
            try arena.copyIn(device, items_d, std.mem.sliceAsBytes(cur_items[0..st.n]));
            const res_args = abi.Hix2Qwen4QsaKvResolveArgs{
                .items_va = items_d.va,
                .res_va = res_d.va,
                .slot_block_va = sb_d.va,
                .slot_state_va = ss_d.va,
                .ctl_va = ctl_d.va,
                .miss_block_va = mb_d.va,
                .miss_slot_va = ms_d.va,
                .n_items = @intCast(st.n),
                .n_blocks = n_blocks,
                .n_slots = n_slots,
                .compress_ratio = r_comp,
                .block_size = blk_sz,
                .max_sel_blocks = max_sel,
            };
            try device.submitKernel(q, k.qsa_kv_resolve_meta, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, std.mem.asBytes(&res_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);

            ref_bids.clearRetainingCapacity();
            for (0..st.n) |ii| {
                const it = cur_items[ii];
                const bt = if (it.block_table_va == bt0_d.va) bt0 else bt1;
                if (it.use_sparse == 0) {
                    const end_tok = it.pos_start + it.m_tokens;
                    const n_lb = (end_tok + blk_sz - 1) / blk_sz;
                    for (0..n_lb) |lb| try ref_bids.append(allocator, bt[lb]);
                } else {
                    for (0..it.m_tokens) |t| {
                        const row_cnt = @min(cnt0[t], max_sel);
                        for (0..row_cnt) |c_i| {
                            const cb = sel0[t * max_sel + c_i];
                            const lb = (cb * r_comp) / blk_sz;
                            if (c_i > 0) {
                                const prev_cb = sel0[t * max_sel + c_i - 1];
                                const prev_lb = (prev_cb * r_comp) / blk_sz;
                                if (lb == prev_lb) continue;
                            }
                            if (lb < bt.len) try ref_bids.append(allocator, bt[lb]);
                        }
                        const seq_t = it.pos_start + @as(u32, @intCast(t)) + 1;
                        const tail_start = (seq_t / r_comp) * r_comp;
                        if (tail_start < seq_t) {
                            const tlb0 = tail_start / blk_sz;
                            const tlb1 = (seq_t - 1) / blk_sz;
                            var lb = tlb0;
                            while (lb <= tlb1) : (lb += 1) {
                                if (lb < bt.len) try ref_bids.append(allocator, bt[lb]);
                            }
                        }
                    }
                }
            }
            try qsa_kvstream.resolveSerialRef(allocator, ref_bids.items, ref_res, ref_sb, ref_ss, &ref_ctl, &ref_mb, &ref_ms);

            try arena.copyOut(device, std.mem.sliceAsBytes(got_res), res_d);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_sb), sb_d);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_ss), ss_d);
            try arena.copyOut(device, std.mem.sliceAsBytes(&got_ctl), ctl_d);
            try arena.copyOut(device, std.mem.sliceAsBytes(&got_mb), mb_d);
            try arena.copyOut(device, std.mem.sliceAsBytes(&got_ms), ms_d);

            if (!std.mem.eql(i32, ref_res, got_res) or
                !std.mem.eql(i32, ref_sb, got_sb) or
                !std.mem.eql(i32, ref_ss, got_ss) or
                !std.mem.eql(i32, ref_ctl[0..9], got_ctl[0..9]))
            {
                try out.print(
                    "[FAIL] qsa_kv_resolve_meta step={d}: ctl ref={any} got={any}\n",
                    .{ si, ref_ctl[0..9], got_ctl[0..9] },
                );
                return error.VerificationFailed;
            }
            const mc_n: usize = @intCast(@max(got_ctl[2], 0));
            if (!std.mem.eql(i32, ref_mb[0..mc_n], got_mb[0..mc_n]) or !std.mem.eql(i32, ref_ms[0..mc_n], got_ms[0..mc_n])) {
                try out.print("[FAIL] qsa_kv_resolve_meta step={d} misses mismatch (cnt={d})\n", .{ si, mc_n });
                return error.VerificationFailed;
            }
        }
    }

    // Part B: copy_misses + stage_copy + qsa_prep dual-write + qsa_attn indirection vs resident direct (0 diffs)
    {
        const H_q: usize = 8;
        const H_kv: usize = 2;
        const D: usize = 256;
        const BlkSz: usize = 16;
        const M: usize = 12;
        const NumHostBlks: usize = 16;
        const RingSlots: usize = 8;
        const blk_bytes = KvPagerMod.bytesPerBlock(.int8_per32, H_kv, D, BlkSz);

        const host_pool_d = try arena.alloc(NumHostBlks * blk_bytes, 256);
        const direct_pool_d = try arena.alloc(NumHostBlks * blk_bytes, 256);
        const ring_pool_d = try arena.alloc(RingSlots * blk_bytes, 256);
        const stage_pool_d = try arena.alloc(RingSlots * blk_bytes, 256);
        const res_d = try arena.alloc(NumHostBlks * 4, 256);
        const sb_d = try arena.alloc(RingSlots * 4, 256);
        const ss_d = try arena.alloc(RingSlots * 2 * 4, 256);
        const ctl_d = try arena.alloc(qsa_kvstream.CTL_LEN * 4, 256);
        const mb_d = try arena.alloc(RingSlots * 4, 256);
        const ms_d = try arena.alloc(RingSlots * 4, 256);
        const items_d = try arena.alloc(@sizeOf(abi.Hix2Qwen4QsaKvResolveItem), 256);

        const reset_a = abi.Hix2Qwen4QsaKvResetRingArgs{
            .res_va = res_d.va,
            .slot_block_va = sb_d.va,
            .slot_state_va = ss_d.va,
            .ctl_va = ctl_d.va,
            .n_blocks = NumHostBlks,
            .n_slots = RingSlots,
        };
        try device.submitKernel(q, k.qsa_kv_reset_ring, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&reset_a), null);

        const qg_h = try allocator.alloc(u16, M * H_q * 2 * D);
        defer allocator.free(qg_h);
        const k_h = try allocator.alloc(u16, M * H_kv * D);
        defer allocator.free(k_h);
        const v_h = try allocator.alloc(u16, M * H_kv * D);
        defer allocator.free(v_h);
        const qw_h = try allocator.alloc(u16, D);
        defer allocator.free(qw_h);
        const kw_h = try allocator.alloc(u16, D);
        defer allocator.free(kw_h);
        fillDetF16(qg_h, 0xA101, 0.02);
        fillDetF16(k_h, 0xA102, 0.02);
        fillDetF16(v_h, 0xA103, 0.02);
        fillDetF16(qw_h, 0xA104, 0.05);
        fillDetF16(kw_h, 0xA105, 0.05);

        const qg_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qg_h), 256);
        const k_d = try arena.allocUpload(device, std.mem.sliceAsBytes(k_h), 256);
        const v_d = try arena.allocUpload(device, std.mem.sliceAsBytes(v_h), 256);
        const qw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qw_h), 256);
        const kw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(kw_h), 256);
        const q_out_d = try arena.alloc(M * H_q * D * 2, 256);
        const g_out_d = try arena.alloc(M * H_q * D * 2, 256);
        const out_ref_d = try arena.alloc(M * H_q * D * 2, 256);
        const out_ring_d = try arena.alloc(M * H_q * D * 2, 256);
        const out_stage_d = try arena.alloc(M * H_q * D * 2, 256);

        const bt = [_]u32{ 11, 5, 2, 9 };
        const bt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&bt), 256);

        // 1. Resident direct prep + attn -> reference output + expected KV block bytes
        const pa_ref = abi.Hix2Qwen4QsaPrepArgs{
            .q_gate_va = qg_d.va,
            .k_va = k_d.va,
            .v_va = v_d.va,
            .q_norm_w_va = qw_d.va,
            .k_norm_w_va = kw_d.va,
            .q_out_va = q_out_d.va,
            .gate_out_va = g_out_d.va,
            .kv_pool_va = direct_pool_d.va,
            .block_table_va = bt_d.va,
            .m_tokens = M,
            .pos_start = 0,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .rotary_dim = 64,
            .block_size = BlkSz,
            .rope_theta = 10_000_000.0,
            .eps = 1.0e-6,
            .kv_mode = abi.HIX2_KV_MODE_INT8_PER32,
            .mrope_pos_va = 0,
            .mrope_len = 0,
            .rope_delta = 0,
            .kv_host_pool_va = 0,
            .kv_res_va = 0,
            .kv_stream_blocks = 0,
            .kv_stream_slots = 0,
        };
        try device.submitKernel(q, k.qsa_prep, .{ M, H_q + H_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pa_ref), null);

        const att_ref = abi.Hix2Qwen4QsaAttnArgs{
            .q_va = q_out_d.va,
            .gate_va = g_out_d.va,
            .kv_pool_va = direct_pool_d.va,
            .block_table_va = bt_d.va,
            .sel_blocks_va = 0,
            .sel_counts_va = 0,
            .out_va = out_ref_d.va,
            .m_tokens = M,
            .pos_start = 0,
            .seq_len_total = M,
            .num_q_heads = H_q,
            .num_kv_heads = H_kv,
            .head_dim = D,
            .block_size = BlkSz,
            .compress_ratio = 4,
            .max_sel_blocks = 512,
            .use_sparse = 0,
            .attn_scale = 1.0 / 16.0,
            .kv_mode = abi.HIX2_KV_MODE_INT8_PER32,
            .kv_res_va = 0,
        };
        try device.submitKernel(q, k.qsa_attn, .{ M, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&att_ref), null);

        // 2. Dual-write (when res[11] == -1) -> resolve_meta -> copy_misses -> ring qsa_attn
        var pa_stream = pa_ref;
        pa_stream.kv_pool_va = ring_pool_d.va;
        pa_stream.kv_host_pool_va = host_pool_d.va;
        pa_stream.kv_res_va = res_d.va;
        pa_stream.kv_stream_blocks = NumHostBlks;
        pa_stream.kv_stream_slots = RingSlots;
        try device.submitKernel(q, k.qsa_prep, .{ M, H_q + H_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pa_stream), null);

        const r_item = abi.Hix2Qwen4QsaKvResolveItem{ .block_table_va = bt_d.va, .sel_blocks_va = 0, .sel_counts_va = 0, .pos_start = 0, .m_tokens = M, .use_sparse = 0, .pad = 0 };
        try arena.copyIn(device, items_d, std.mem.asBytes(&r_item));
        const r_args = abi.Hix2Qwen4QsaKvResolveArgs{ .items_va = items_d.va, .res_va = res_d.va, .slot_block_va = sb_d.va, .slot_state_va = ss_d.va, .ctl_va = ctl_d.va, .miss_block_va = mb_d.va, .miss_slot_va = ms_d.va, .n_items = 1, .n_blocks = NumHostBlks, .n_slots = RingSlots, .compress_ratio = 4, .block_size = BlkSz, .max_sel_blocks = 512 };
        try device.submitKernel(q, k.qsa_kv_resolve_meta, .{ 1, 1, 1 }, .{ 1024, 1, 1 }, 0, std.mem.asBytes(&r_args), null);
        const c_args = abi.Hix2Qwen4QsaKvCopyMissesArgs{ .ctl_va = ctl_d.va, .miss_block_va = mb_d.va, .miss_slot_va = ms_d.va, .host_mirror_va = host_pool_d.va, .vram_ring_va = ring_pool_d.va, .block_bytes = @intCast(blk_bytes), .n_blocks = NumHostBlks, .n_slots = RingSlots };
        try device.submitKernel(q, k.qsa_kv_copy_misses, .{ 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&c_args), null);

        var att_ring = att_ref;
        att_ring.kv_pool_va = ring_pool_d.va;
        att_ring.kv_res_va = res_d.va;
        att_ring.out_va = out_ring_d.va;
        try device.submitKernel(q, k.qsa_attn, .{ M, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&att_ring), null);

        // 3. Stage copy + stage map qsa_attn -> exact bit-identical output
        const active_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&[_]u32{11}), 256);
        var host_stage_map: [NumHostBlks]i32 = @splat(-1);
        host_stage_map[11] = 0;
        const smap_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&host_stage_map), 256);
        const stg_args = abi.Hix2Qwen4QsaKvStageCopyArgs{ .host_mirror_va = host_pool_d.va, .vram_stage_va = stage_pool_d.va, .active_blocks_va = active_d.va, .num_active = 1, .block_bytes = @intCast(blk_bytes) };
        try device.submitKernel(q, k.qsa_kv_stage_copy, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&stg_args), null);

        var att_stage = att_ref;
        att_stage.kv_pool_va = stage_pool_d.va;
        att_stage.kv_res_va = smap_d.va;
        att_stage.out_va = out_stage_d.va;
        try device.submitKernel(q, k.qsa_attn, .{ M, H_kv, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&att_stage), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const out_ref_u16 = try allocator.alloc(u16, M * H_q * D);
        defer allocator.free(out_ref_u16);
        const out_ring_u16 = try allocator.alloc(u16, M * H_q * D);
        defer allocator.free(out_ring_u16);
        const out_stage_u16 = try allocator.alloc(u16, M * H_q * D);
        defer allocator.free(out_stage_u16);
        try arena.copyOut(device, std.mem.sliceAsBytes(out_ref_u16), out_ref_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(out_ring_u16), out_ring_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(out_stage_u16), out_stage_d);
        if (!std.mem.eql(u16, out_ref_u16, out_ring_u16) or !std.mem.eql(u16, out_ref_u16, out_stage_u16)) {
            try out.print("[FAIL] qsa_kvstream_dual_write_attn mismatch vs resident direct\n", .{});
            return error.VerificationFailed;
        }
    }

    try out.print("[PASS] qwen4_qsa_kvstream (resolve_meta==resolveSerialRef, copy_misses, stage_copy, reset_ring, dual_write+attn 0-diff)\n", .{});
}
