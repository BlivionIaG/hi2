const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const hi2 = @import("../../loader/hi2_repack.zig");
const ArenaMod = @import("../../mem/arena.zig");
const PagerMod = @import("kv_conv_pager.zig");
const cfg = @import("config.zig").Inkling2Config;
const test_utils = @import("test_utils.zig");
const decode = @import("decode.zig");
const decode_test = @import("decode_test.zig");
const prefill = @import("prefill.zig");

const VOCAB_SIZE = prefill.VOCAB_SIZE;
const SOFTCAP = prefill.SOFTCAP;
const NUM_TAPS = prefill.NUM_TAPS;
const Phase3Kernels = prefill.Phase3Kernels;
const PrefillWorkspace = prefill.PrefillWorkspace;
const submitDenseGemm = prefill.submitDenseGemm;
const runPrefill48Visit = prefill.runPrefill48Visit;

// ---------------------------------------------------------------------------
// Standalone FP64 Oracle Unit Tests (Step 7)
// ---------------------------------------------------------------------------

fn testDenseGemm(allocator: std.mem.Allocator, device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal, k: Phase3Kernels, kind: hal.MemKind, out: anytype) !void {
    var arena = try ArenaMod.VramArena.init(device, 0, 16 * 1024 * 1024, kind);
    defer arena.deinit(device);

    const M: usize = 128;
    const K: usize = 256;
    const N0: usize = 192;
    const N1: usize = 64;

    const x = try allocator.alloc(u16, M * K);
    defer allocator.free(x);
    const w0 = try allocator.alloc(u16, N0 * K);
    defer allocator.free(w0);
    const w1 = try allocator.alloc(u16, N1 * K);
    defer allocator.free(w1);
    for (x, 0..) |*v, i| v.* = test_utils.detF16Bits(0x31001, i, 1.0 / 64.0);
    for (w0, 0..) |*v, i| v.* = test_utils.detF16Bits(0x31002, i, 1.0 / 64.0);
    for (w1, 0..) |*v, i| v.* = test_utils.detF16Bits(0x31003, i, 1.0 / 64.0);

    const x_s = try arena.allocUpload(device, std.mem.sliceAsBytes(x), 64);
    const w0_s = try arena.allocUpload(device, std.mem.sliceAsBytes(w0), 64);
    const w1_s = try arena.allocUpload(device, std.mem.sliceAsBytes(w1), 64);
    const c0_s = try arena.alloc(M * N0 * @sizeOf(u16), 64);
    const c1_s = try arena.alloc(M * N1 * @sizeOf(f32), 64);

    const segs = [_]abi.Hix2DenseGemmSeg{
        .{ .x_va = x_s.va, .w_va = w0_s.va, .out_va = c0_s.va, .g_begin = 0, .g_end = 0, .n_rows = N0, .ldx = K, .ldo = N0, .out_f32 = 0 },
        .{ .x_va = x_s.va, .w_va = w1_s.va, .out_va = c1_s.va, .g_begin = 0, .g_end = 0, .n_rows = N1, .ldx = K, .ldo = N1, .out_f32 = 1 },
    };
    try submitDenseGemm(device, q, k, M, K, &segs, false);
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const got0 = try allocator.alloc(u16, M * N0);
    defer allocator.free(got0);
    const got1 = try allocator.alloc(f32, M * N1);
    defer allocator.free(got1);
    try arena.copyOut(device, std.mem.sliceAsBytes(got0), c0_s);
    try arena.copyOut(device, std.mem.sliceAsBytes(got1), c1_s);

    const ref0 = try allocator.alloc(f32, M * N0);
    defer allocator.free(ref0);
    const got0_f = try allocator.alloc(f32, M * N0);
    defer allocator.free(got0_f);
    for (0..M) |m_i| {
        for (0..N0) |n_i| {
            var acc: f64 = 0.0;
            for (0..K) |ki| {
                acc += test_utils.f16BitsToF64(x[m_i * K + ki]) * test_utils.f16BitsToF64(w0[n_i * K + ki]);
            }
            ref0[m_i * N0 + n_i] = @floatCast(test_utils.roundF16(acc));
            got0_f[m_i * N0 + n_i] = @floatCast(test_utils.f16BitsToF64(got0[m_i * N0 + n_i]));
        }
    }
    const st0 = test_utils.compareF32(got0_f, ref0);
    if (st0.rel_l2 > 2.0e-3 or st0.max_abs > 5.0e-2) {
        try out.print("FAIL dense_gemm_128x128 seg0: rel_l2={e:.3} max_abs={e:.3} got0=({e:.3},{e:.3},{e:.3},{e:.3}) ref0=({e:.3},{e:.3},{e:.3},{e:.3})\n", .{
            st0.rel_l2, st0.max_abs, got0_f[0], got0_f[1], got0_f[2], got0_f[3], ref0[0], ref0[1], ref0[2], ref0[3],
        });
        try out.flush();
        return error.VerificationFailed;
    }

    const ref1 = try allocator.alloc(f32, M * N1);
    defer allocator.free(ref1);
    for (0..M) |m_i| {
        for (0..N1) |n_i| {
            var acc: f64 = 0.0;
            for (0..K) |ki| {
                acc += test_utils.f16BitsToF64(x[m_i * K + ki]) * test_utils.f16BitsToF64(w1[n_i * K + ki]);
            }
            ref1[m_i * N1 + n_i] = @floatCast(acc);
        }
    }
    const st1 = test_utils.compareF32(got1, ref1);
    if (st1.rel_l2 > 5.0e-4 or st1.max_abs > 1.0e-2) {
        try out.print("FAIL dense_gemm_128x128 seg1: rel_l2={e:.3} max_abs={e:.3} got1=({e:.3},{e:.3}) ref1=({e:.3},{e:.3})\n", .{
            st1.rel_l2, st1.max_abs, got1[0], got1[1], ref1[0], ref1[1],
        });
        try out.flush();
        return error.VerificationFailed;
    }
    try out.print("[PASS] dense_gemm_128x128 (M={d}, K={d}, f16+f32 multi-seg): rel_l2=({e:.3}, {e:.3})\n", .{ M, K, st0.rel_l2, st1.rel_l2 });

    // Also verify 64x128 path (M=64)
    try submitDenseGemm(device, q, k, 64, K, &segs, true);
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 5_000_000_000);
    try arena.copyOut(device, std.mem.sliceAsBytes(got1[0 .. 64 * N1]), .{ .va = c1_s.va, .offset = c1_s.offset, .size = 64 * N1 * @sizeOf(f32) });
    const st64 = test_utils.compareF32(got1[0 .. 64 * N1], ref1[0 .. 64 * N1]);
    if (st64.rel_l2 > 5.0e-4 or st64.max_abs > 1.0e-2) {
        try out.print("FAIL dense_gemm_64x128: rel_l2={e:.3} max_abs={e:.3}\n", .{ st64.rel_l2, st64.max_abs });
        try out.flush();
        return error.VerificationFailed;
    }
    try out.print("[PASS] dense_gemm_64x128 (M=64, K={d}): rel_l2={e:.3}\n", .{ K, st64.rel_l2 });
    try out.flush();
}

fn testHi2PrefillA8(allocator: std.mem.Allocator, device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal, k: Phase3Kernels, kind: hal.MemKind, out: anytype) !void {
    var arena = try ArenaMod.VramArena.init(device, 0, 32 * 1024 * 1024, kind);
    defer arena.deinit(device);

    const M: usize = 64;
    const K: usize = 512;
    const R: usize = 512;
    const top_k: usize = 1;
    var exp_raw: test_utils.ExpertRaw = undefined;
    exp_raw.allocator = allocator;
    exp_raw.cb2 = hi2.GAUSS_LM_2;
    exp_raw.cb3 = hi2.GAUSS_LM_3;
    exp_raw.cb4 = hi2.GAUSS_LM_4;
    try test_utils.buildSynthHi2Matrix(allocator, R, K, 0x9911, &exp_raw.w13_codes, &exp_raw.w13_off, &exp_raw.w13_rscale, &exp_raw.w13_nbits, &exp_raw.w13_cscale);
    defer allocator.free(exp_raw.w13_codes);
    defer allocator.free(exp_raw.w13_off);
    defer allocator.free(exp_raw.w13_rscale);
    defer allocator.free(exp_raw.w13_nbits);
    defer allocator.free(exp_raw.w13_cscale);

    const slice_in = hi2.RawHi2Tensor{
        .r_total = R,
        .k_pad = K,
        .codes = exp_raw.w13_codes,
        .code_off = exp_raw.w13_off,
        .row_scale = exp_raw.w13_rscale,
        .row_nbits = exp_raw.w13_nbits,
        .col_scale = exp_raw.w13_cscale,
        .cb2 = hi2.GAUSS_LM_2,
        .cb3 = hi2.GAUSS_LM_3,
        .cb4 = hi2.GAUSS_LM_4,
    };
    var rep = try hi2.repackHi2Slice(allocator, slice_in);
    defer rep.deinit();

    const desc = abi.Hix2Hi2ExpertDesc{
        .w_i3_va = if (rep.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.w_i3), 64)).va else 0,
        .w_i4_va = if (rep.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.w_i4), 64)).va else 0,
        .w_i2_va = if (rep.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.w_i2), 64)).va else 0,
        .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.row_scale_sorted), 64)).va,
        .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.row_id), 64)).va,
        .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.inv_col_scale.?), 64)).va,
        .cb2_va = 0,
        .cb4_va = 0,
        .w_i3_i8_va = 0,
        .w_i4_i8_va = 0,
        .w_i2_i8_va = 0,
        .row_scale_i8_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.row_scale_i8), 64)).va,
        .cb3_pack = rep.cb3_pack,
        .cb2_i8 = rep.cb2_i8,
        .cb3_i8 = rep.cb3_i8,
        .cb4_i8 = rep.cb4_i8,
        .r_total = rep.r_total,
        .c3 = rep.c3,
        .c4 = rep.c4,
        .c2 = rep.c2,
        .k_pad = rep.k_pad,
    };
    const desc_s = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);

    const x = try allocator.alloc(u16, M * K);
    defer allocator.free(x);
    for (x, 0..) |*v, i| v.* = test_utils.detF16Bits(0x32001, i, 1.0 / 32.0);
    const x_s = try arena.allocUpload(device, std.mem.sliceAsBytes(x), 64);

    const rids = try allocator.alloc(u32, M * top_k);
    defer allocator.free(rids);
    @memset(rids, 0);
    const rids_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rids), 64);

    const sorted_s = try arena.alloc(M * @sizeOf(i32), 64);
    const cta_s = try arena.alloc(((M + 31) / 32 + 1) * @sizeOf(abi.Hix2MoeCtaInfo), 64);
    const ncta_s = try arena.alloc(@sizeOf(u32), 64);
    const xi8_s = try arena.alloc(M * K, 64);
    const xsc_s = try arena.alloc(M * @sizeOf(f32), 64);
    const out_s = try arena.alloc(M * R * @sizeOf(u16), 64);

    const sort_args = abi.Hix2MoeSortTilesArgs{
        .router_ids_va = rids_s.va,
        .sorted_ids_va = sorted_s.va,
        .cta_info_va = cta_s.va,
        .num_ctas_va = ncta_s.va,
        .m_tokens = M,
        .top_k = top_k,
        .expert_mod = 1,
        .tile_bm = 32,
    };
    try device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sort_args), null);

    const fw_args = abi.Hix2MoeFwhtI8Args{
        .x_va = x_s.va,
        .experts_desc_va = desc_s.va,
        .router_ids_va = rids_s.va,
        .out_i8_va = xi8_s.va,
        .out_sc_va = xsc_s.va,
        .pairs = M,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_len = K,
        .k_pad = K,
        .use_swiglu = 0,
        .gate_cap = 0.0,
        .up_cap = 0.0,
    };
    try device.submitKernel(q, k.moe_fwht_i8_prefill, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_args), null);

    const nt = (desc.c3 + 511) / 512 + (desc.c4 + 511) / 512 + (desc.c2 + 511) / 512;
    const mm_args = abi.Hix2MoePrefillA8Args{
        .x_i8_va = xi8_s.va,
        .x_sc_va = xsc_s.va,
        .sorted_ids_va = sorted_s.va,
        .cta_info_va = cta_s.va,
        .num_ctas_va = ncta_s.va,
        .experts_desc_va = desc_s.va,
        .out_f16_va = out_s.va,
        .pairs = M,
        .x_src_div = 1,
        .out_stride = R,
        .expert_mod = 1,
    };
    try device.submitKernel(q, k.moe_prefill_a8_v8, .{ (M + 31) / 32 + 1, nt, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), sig);
    try device.waitSignal(q, sig, 5_000_000_000);

    const got = try allocator.alloc(u16, M * R);
    defer allocator.free(got);
    try arena.copyOut(device, std.mem.sliceAsBytes(got), out_s);

    const ref_u16 = try allocator.alloc(u16, M * R);
    defer allocator.free(ref_u16);
    try hi2.evalHi2GemvCpuF64(allocator, slice_in, x, M, K, 0, 0, abi.HIX2_SEED_COL, ref_u16);

    const got_f = try allocator.alloc(f32, M * R);
    defer allocator.free(got_f);
    const ref_f = try allocator.alloc(f32, M * R);
    defer allocator.free(ref_f);
    for (0..M * R) |i| {
        got_f[i] = @floatCast(test_utils.f16BitsToF64(got[i]));
        ref_f[i] = @floatCast(test_utils.f16BitsToF64(ref_u16[i]));
    }
    const st = test_utils.compareF32(got_f, ref_f);
    if (st.rel_l2 > 3.5e-2) {
        try out.print("FAIL hi2_prefill_a8_v8: rel_l2={e:.3} max_abs={e:.3}\n", .{ st.rel_l2, st.max_abs });
        try out.flush();
        return error.VerificationFailed;
    }
    try out.print("[PASS] hi2_prefill_a8_v8 (M={d}, R={d}, K={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ M, R, K, st.rel_l2, st.max_abs });

    // Also test W2 path with use_swiglu=1, K=1152 (tiles=9 > 8), R=2304
    {
        const mark2 = arena.mark();
        defer arena.reset(mark2);
        const Mw: usize = 16;
        const Kw: usize = 1152;
        const Rw: usize = 2304;
        var e2: test_utils.ExpertRaw = undefined;
        e2.allocator = allocator;
        e2.cb2 = hi2.GAUSS_LM_2;
        e2.cb3 = hi2.GAUSS_LM_3;
        e2.cb4 = hi2.GAUSS_LM_4;
        try test_utils.buildSynthHi2Matrix(allocator, Rw, Kw, 0x9922, &e2.w2_codes, &e2.w2_off, &e2.w2_rscale, &e2.w2_nbits, &e2.w2_cscale);
        defer allocator.free(e2.w2_codes);
        defer allocator.free(e2.w2_off);
        defer allocator.free(e2.w2_rscale);
        defer allocator.free(e2.w2_nbits);
        defer allocator.free(e2.w2_cscale);

        const s2_in = hi2.RawHi2Tensor{
            .r_total = Rw,
            .k_pad = Kw,
            .codes = e2.w2_codes,
            .code_off = e2.w2_off,
            .row_scale = e2.w2_rscale,
            .row_nbits = e2.w2_nbits,
            .col_scale = e2.w2_cscale,
            .cb2 = hi2.GAUSS_LM_2,
            .cb3 = hi2.GAUSS_LM_3,
            .cb4 = hi2.GAUSS_LM_4,
        };
        var r2 = try hi2.repackHi2Slice(allocator, s2_in);
        defer r2.deinit();

        const d2 = abi.Hix2Hi2ExpertDesc{
            .w_i3_va = if (r2.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.w_i3), 64)).va else 0,
            .w_i4_va = if (r2.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.w_i4), 64)).va else 0,
            .w_i2_va = if (r2.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.w_i2), 64)).va else 0,
            .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.row_scale_sorted), 64)).va,
            .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.row_id), 64)).va,
            .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.inv_col_scale.?), 64)).va,
            .cb2_va = 0,
            .cb4_va = 0,
            .w_i3_i8_va = 0,
            .w_i4_i8_va = 0,
            .w_i2_i8_va = 0,
            .row_scale_i8_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.row_scale_i8), 64)).va,
            .cb3_pack = r2.cb3_pack,
            .cb2_i8 = r2.cb2_i8,
            .cb3_i8 = r2.cb3_i8,
            .cb4_i8 = r2.cb4_i8,
            .r_total = r2.r_total,
            .c3 = r2.c3,
            .c4 = r2.c4,
            .c2 = r2.c2,
            .k_pad = r2.k_pad,
        };
        const d2_s = try arena.allocUpload(device, std.mem.asBytes(&d2), 64);

        const gu = try allocator.alloc(u16, Mw * 2 * Kw);
        defer allocator.free(gu);
        for (gu, 0..) |*v, i| v.* = test_utils.detF16Bits(0x32099, i, 1.0 / 16.0);
        const gu_s = try arena.allocUpload(device, std.mem.sliceAsBytes(gu), 64);

        const swi_h = try allocator.alloc(u16, Mw * Kw);
        defer allocator.free(swi_h);
        for (0..Mw) |m_i| {
            for (0..Kw) |c_i| {
                const g = test_utils.f16BitsToF64(gu[m_i * (2 * Kw) + c_i]);
                const u = test_utils.f16BitsToF64(gu[m_i * (2 * Kw) + Kw + c_i]);
                const y = (std.math.tanh(g / cfg.mlp_gate_softcap) * cfg.mlp_gate_softcap) *
                    (1.0 / (1.0 + @exp(-g))) *
                    (std.math.tanh(u / cfg.mlp_up_softcap) * cfg.mlp_up_softcap);
                swi_h[m_i * Kw + c_i] = test_utils.f64ToF16Bits(y);
            }
        }

        const rids2 = try allocator.alloc(u32, Mw);
        defer allocator.free(rids2);
        @memset(rids2, 0);
        const rids2_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rids2), 64);
        const srt2_s = try arena.alloc(Mw * @sizeOf(i32), 64);
        const cta2_s = try arena.alloc(2 * @sizeOf(abi.Hix2MoeCtaInfo), 64);
        const ncta2_s = try arena.alloc(@sizeOf(u32), 64);
        const xi8_2_s = try arena.alloc(Mw * Kw, 64);
        const xsc_2_s = try arena.alloc(Mw * @sizeOf(f32), 64);
        const out2_s = try arena.alloc(Mw * Rw * @sizeOf(u16), 64);

        const sa2 = abi.Hix2MoeSortTilesArgs{ .router_ids_va = rids2_s.va, .sorted_ids_va = srt2_s.va, .cta_info_va = cta2_s.va, .num_ctas_va = ncta2_s.va, .m_tokens = Mw, .top_k = 1, .expert_mod = 1, .tile_bm = 32 };
        try device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa2), null);
        const fw2_a = abi.Hix2MoeFwhtI8Args{ .x_va = gu_s.va, .experts_desc_va = d2_s.va, .router_ids_va = rids2_s.va, .out_i8_va = xi8_2_s.va, .out_sc_va = xsc_2_s.va, .pairs = Mw, .x_src_div = 1, .expert_mod = 1, .k_len = Kw, .k_pad = Kw, .use_swiglu = 1, .gate_cap = cfg.mlp_gate_softcap, .up_cap = cfg.mlp_up_softcap };
        try device.submitKernel(q, k.moe_fwht_i8_prefill, .{ Mw, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2_a), null);
        const nt2 = (d2.c3 + 511) / 512 + (d2.c4 + 511) / 512 + (d2.c2 + 511) / 512;
        const mm2_a = abi.Hix2MoePrefillA8Args{ .x_i8_va = xi8_2_s.va, .x_sc_va = xsc_2_s.va, .sorted_ids_va = srt2_s.va, .cta_info_va = cta2_s.va, .num_ctas_va = ncta2_s.va, .experts_desc_va = d2_s.va, .out_f16_va = out2_s.va, .pairs = Mw, .x_src_div = 1, .out_stride = Rw, .expert_mod = 1 };
        try device.submitKernel(q, k.moe_prefill_a8_v8, .{ 2, nt2, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2_a), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const got2 = try allocator.alloc(u16, Mw * Rw);
        defer allocator.free(got2);
        try arena.copyOut(device, std.mem.sliceAsBytes(got2), out2_s);
        const ref2 = try allocator.alloc(u16, Mw * Rw);
        defer allocator.free(ref2);
        try hi2.evalHi2GemvCpuF64(allocator, s2_in, swi_h, Mw, Kw, 0, 0, abi.HIX2_SEED_COL, ref2);
        const g2_f = try allocator.alloc(f32, Mw * Rw);
        defer allocator.free(g2_f);
        const r2_f = try allocator.alloc(f32, Mw * Rw);
        defer allocator.free(r2_f);
        for (0..Mw * Rw) |i| {
            g2_f[i] = @floatCast(test_utils.f16BitsToF64(got2[i]));
            r2_f[i] = @floatCast(test_utils.f16BitsToF64(ref2[i]));
        }
        const st2 = test_utils.compareF32(g2_f, r2_f);
        if (st2.rel_l2 > 3.5e-2) {
            try out.print("FAIL hi2_prefill_a8_v8 w2+swiglu: rel_l2={e:.3} max_abs={e:.3}\n", .{ st2.rel_l2, st2.max_abs });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] hi2_prefill_a8_v8 w2+swiglu (M={d}, R={d}, K={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ Mw, Rw, Kw, st2.rel_l2, st2.max_abs });
    }

    // Routed multi-expert exact CPU-A8 oracle test (top_k=8, expert_mod=16, x_src_div=8)
    {
        const mark3 = arena.mark();
        defer arena.reset(mark3);
        const Mr: usize = 4;
        const Tk: usize = 8;
        const Em: usize = 16;
        const Pr: usize = Mr * Tk;
        const Kr: usize = 512;
        const Rr: usize = 512;

        var exp_codes: [Em][]u32 = undefined;
        var exp_offs: [Em][]u32 = undefined;
        var exp_rs: [Em][]u16 = undefined;
        var exp_nb: [Em][]u8 = undefined;
        var exp_cs: [Em][]u16 = undefined;
        var exp_reps: [Em]hi2.RepackedSlice = undefined;
        var exp_descs: [Em]abi.Hix2Hi2ExpertDesc = undefined;

        for (0..Em) |ei| {
            try test_utils.buildSynthHi2Matrix(allocator, Rr, Kr, 0x9933 + ei * 37, &exp_codes[ei], &exp_offs[ei], &exp_rs[ei], &exp_nb[ei], &exp_cs[ei]);
            const raw_e = hi2.RawHi2Tensor{
                .r_total = Rr,
                .k_pad = Kr,
                .codes = exp_codes[ei],
                .code_off = exp_offs[ei],
                .row_scale = exp_rs[ei],
                .row_nbits = exp_nb[ei],
                .col_scale = exp_cs[ei],
                .cb2 = hi2.GAUSS_LM_2,
                .cb3 = hi2.GAUSS_LM_3,
                .cb4 = hi2.GAUSS_LM_4,
            };
            exp_reps[ei] = try hi2.repackHi2Slice(allocator, raw_e);
            const rep_e = &exp_reps[ei];
            exp_descs[ei] = abi.Hix2Hi2ExpertDesc{
                .w_i3_va = if (rep_e.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.w_i3), 64)).va else 0,
                .w_i4_va = if (rep_e.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.w_i4), 64)).va else 0,
                .w_i2_va = if (rep_e.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.w_i2), 64)).va else 0,
                .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.row_scale_sorted), 64)).va,
                .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.row_id), 64)).va,
                .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.inv_col_scale.?), 64)).va,
                .cb2_va = 0,
                .cb4_va = 0,
                .w_i3_i8_va = 0,
                .w_i4_i8_va = 0,
                .w_i2_i8_va = 0,
                .row_scale_i8_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.row_scale_i8), 64)).va,
                .cb3_pack = rep_e.cb3_pack,
                .cb2_i8 = rep_e.cb2_i8,
                .cb3_i8 = rep_e.cb3_i8,
                .cb4_i8 = rep_e.cb4_i8,
                .r_total = rep_e.r_total,
                .c3 = rep_e.c3,
                .c4 = rep_e.c4,
                .c2 = rep_e.c2,
                .k_pad = rep_e.k_pad,
            };
        }
        defer for (0..Em) |ei| {
            exp_reps[ei].deinit();
            allocator.free(exp_codes[ei]);
            allocator.free(exp_offs[ei]);
            allocator.free(exp_rs[ei]);
            allocator.free(exp_nb[ei]);
            allocator.free(exp_cs[ei]);
        };

        const descs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(&exp_descs), 64);
        const xr = try allocator.alloc(u16, Mr * Kr);
        defer allocator.free(xr);
        for (xr, 0..) |*v, i| v.* = test_utils.detF16Bits(0x32101, i, 1.0 / 32.0);
        const xr_s = try arena.allocUpload(device, std.mem.sliceAsBytes(xr), 64);

        const ridsr = try allocator.alloc(u32, Pr);
        defer allocator.free(ridsr);
        for (ridsr, 0..) |*rid, p| rid.* = @intCast((p * 5 + 3) % 128);
        const ridsr_s = try arena.allocUpload(device, std.mem.sliceAsBytes(ridsr), 64);

        const srtr_s = try arena.alloc(Pr * @sizeOf(i32), 64);
        const max_ctas_r: u32 = (Pr + 31) / 32 + Em;
        const ctar_s = try arena.alloc(max_ctas_r * @sizeOf(abi.Hix2MoeCtaInfo), 64);
        const nctar_s = try arena.alloc(@sizeOf(u32), 64);
        const xi8r_s = try arena.alloc(Pr * Kr, 64);
        const xscr_s = try arena.alloc(Pr * @sizeOf(f32), 64);
        const outr_s = try arena.alloc(Pr * Rr * @sizeOf(u16), 64);

        const sar = abi.Hix2MoeSortTilesArgs{ .router_ids_va = ridsr_s.va, .sorted_ids_va = srtr_s.va, .cta_info_va = ctar_s.va, .num_ctas_va = nctar_s.va, .m_tokens = Mr, .top_k = Tk, .expert_mod = Em, .tile_bm = 32 };
        try device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sar), null);
        const fwr = abi.Hix2MoeFwhtI8Args{ .x_va = xr_s.va, .experts_desc_va = descs_s.va, .router_ids_va = ridsr_s.va, .out_i8_va = xi8r_s.va, .out_sc_va = xscr_s.va, .pairs = Pr, .x_src_div = Tk, .expert_mod = Em, .k_len = Kr, .k_pad = Kr, .use_swiglu = 0, .gate_cap = 0.0, .up_cap = 0.0 };
        try device.submitKernel(q, k.moe_fwht_i8_prefill, .{ Pr, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fwr), null);
        var max_nt: u32 = 0;
        for (exp_descs) |ed| {
            const nt_e = (ed.c3 + 511) / 512 + (ed.c4 + 511) / 512 + (ed.c2 + 511) / 512;
            if (nt_e > max_nt) max_nt = nt_e;
        }
        const mmr = abi.Hix2MoePrefillA8Args{ .x_i8_va = xi8r_s.va, .x_sc_va = xscr_s.va, .sorted_ids_va = srtr_s.va, .cta_info_va = ctar_s.va, .num_ctas_va = nctar_s.va, .experts_desc_va = descs_s.va, .out_f16_va = outr_s.va, .pairs = Pr, .x_src_div = Tk, .out_stride = Rr, .expert_mod = Em };
        try device.submitKernel(q, k.moe_prefill_a8_v8, .{ max_ctas_r, max_nt, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mmr), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const gotr = try allocator.alloc(u16, Pr * Rr);
        defer allocator.free(gotr);
        try arena.copyOut(device, std.mem.sliceAsBytes(gotr), outr_s);

        // Exact CPU A8 oracle matching inv_col_scale(f16) + FWHT128 + INT8 codebook/activation
        const row_codes = try allocator.alloc(u8, Kr);
        defer allocator.free(row_codes);
        const rot_buf = try allocator.alloc(f64, Kr);
        defer allocator.free(rot_buf);
        const xq_buf = try allocator.alloc(i32, Kr);
        defer allocator.free(xq_buf);
        const gotr_f = try allocator.alloc(f32, Pr * Rr);
        defer allocator.free(gotr_f);
        const refr_f = try allocator.alloc(f32, Pr * Rr);
        defer allocator.free(refr_f);

        var cb_i8_vals: [3][16]i32 = undefined;
        for ([_]usize{ 2, 3, 4 }, 0..) |nb_cnt, bi| {
            const len: usize = @as(usize, 1) << @intCast(nb_cnt);
            const cb_sl: []const u16 = switch (nb_cnt) {
                2 => &hi2.GAUSS_LM_2,
                3 => &hi2.GAUSS_LM_3,
                4 => &hi2.GAUSS_LM_4,
                else => unreachable,
            };
            var ma: f64 = 1.0e-8;
            for (0..len) |ci| ma = @max(ma, @abs(test_utils.f16BitsToF64(cb_sl[ci])));
            for (0..len) |ci| {
                const qv = std.math.clamp(@round((test_utils.f16BitsToF64(cb_sl[ci]) / ma) * 127.0), -127.0, 127.0);
                cb_i8_vals[bi][ci] = @intFromFloat(qv);
            }
        }

        const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
        for (0..Pr) |p| {
            const xrow = p / Tk;
            const eid = ridsr[p] % Em;
            const ics = exp_reps[eid].inv_col_scale.?;
            for (0..(Kr / 128)) |t| {
                var tile: [128]f64 = undefined;
                for (0..128) |j| {
                    const c: u32 = @intCast(t * 128 + j);
                    const h = (abi.HIX2_SEED_COL ^ c) *% abi.HIX2_HASH_MUL;
                    const sgn: f64 = if ((h & 0x8000_0000) != 0) -1.0 else 1.0;
                    tile[j] = test_utils.f16BitsToF64(xr[xrow * Kr + c]) * test_utils.f16BitsToF64(ics[c]) * sgn;
                }
                var step: usize = 1;
                while (step < 128) : (step <<= 1) {
                    var i_b: usize = 0;
                    while (i_b < 128) : (i_b += step * 2) {
                        for (0..step) |kj| {
                            const va = tile[i_b + kj];
                            const vb = tile[i_b + kj + step];
                            tile[i_b + kj] = va + vb;
                            tile[i_b + kj + step] = va - vb;
                        }
                    }
                }
                for (0..128) |j| rot_buf[t * 128 + j] = tile[j] * inv_sqrt128;
            }
            var am: f64 = 0.0;
            for (rot_buf) |rv| am = @max(am, @abs(rv));
            const inv_x: f64 = if (am > 0.0) 127.0 / am else 0.0;
            const xsc: f64 = am / 127.0;
            for (rot_buf, 0..) |rv, c| {
                xq_buf[c] = @intFromFloat(std.math.clamp(@round(rv * inv_x), -127.0, 127.0));
            }

            const rep_e = &exp_reps[eid];
            for (0..Rr) |sr| {
                const orig_r = rep_e.row_id[sr];
                const nb = exp_nb[eid][orig_r];
                const bi: usize = @intCast(nb - 2);
                const ws_o = exp_offs[eid][orig_r];
                const we_o = exp_offs[eid][orig_r + 1];
                try hi2.unpackCodesV4(exp_codes[eid][ws_o..we_o], nb, row_codes);
                var acc: i32 = 0;
                for (0..Kr) |c| acc += xq_buf[c] * cb_i8_vals[bi][row_codes[c]];
                const out_v: f16 = @floatCast(@as(f64, @floatFromInt(acc)) * (@as(f64, rep_e.row_scale_i8[sr]) * xsc));
                const idx = p * Rr + orig_r;
                refr_f[idx] = @floatCast(out_v);
                gotr_f[idx] = @floatCast(test_utils.f16BitsToF64(gotr[idx]));
            }
        }
        const st_r = test_utils.compareF32(gotr_f, refr_f);
        if (st_r.rel_l2 > 2.5e-3) {
            try out.print("FAIL hi2_prefill_a8_v8 routed CPU-A8 (M={d}, top_k={d}, emod={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ Mr, Tk, Em, st_r.rel_l2, st_r.max_abs });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] hi2_prefill_a8_v8 routed CPU-A8 (M={d}, top_k={d}, emod={d}, R={d}, K={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ Mr, Tk, Em, Rr, Kr, st_r.rel_l2, st_r.max_abs });
    }
    try out.flush();
}

fn testHi2PrefillA16(allocator: std.mem.Allocator, device: hal.DeviceHAL, q: hal.QueueHandle, sig: *hal.Signal, k: Phase3Kernels, kind: hal.MemKind, out: anytype) !void {
    const a16_k = k.moe_prefill_a16 orelse return error.KernelNotLoaded;
    const fwht_a16 = k.moe_fwht_scale orelse return error.KernelNotLoaded;
    const moe_grp = k.moe_group orelse return error.KernelNotLoaded;
    const hi2_moe = k.hi2_moe orelse return error.KernelNotLoaded;

    var arena = try ArenaMod.VramArena.init(device, 0, 128 * 1024 * 1024, kind);
    defer arena.deinit(device);

    // 1. Single-expert W13-like tile parity (M=64 -> 2x BM=32 CTAs, R=512, K=512)
    {
        const mark1 = arena.mark();
        defer arena.reset(mark1);
        const M: usize = 64;
        const K: usize = 512;
        const R: usize = 512;
        const top_k: usize = 1;
        var exp_raw: test_utils.ExpertRaw = undefined;
        exp_raw.allocator = allocator;
        exp_raw.cb2 = hi2.GAUSS_LM_2;
        exp_raw.cb3 = hi2.GAUSS_LM_3;
        exp_raw.cb4 = hi2.GAUSS_LM_4;
        try test_utils.buildSynthHi2Matrix(allocator, R, K, 0x9941, &exp_raw.w13_codes, &exp_raw.w13_off, &exp_raw.w13_rscale, &exp_raw.w13_nbits, &exp_raw.w13_cscale);
        defer allocator.free(exp_raw.w13_codes);
        defer allocator.free(exp_raw.w13_off);
        defer allocator.free(exp_raw.w13_rscale);
        defer allocator.free(exp_raw.w13_nbits);
        defer allocator.free(exp_raw.w13_cscale);

        const slice_in = hi2.RawHi2Tensor{
            .r_total = R,
            .k_pad = K,
            .codes = exp_raw.w13_codes,
            .code_off = exp_raw.w13_off,
            .row_scale = exp_raw.w13_rscale,
            .row_nbits = exp_raw.w13_nbits,
            .col_scale = exp_raw.w13_cscale,
            .cb2 = hi2.GAUSS_LM_2,
            .cb3 = hi2.GAUSS_LM_3,
            .cb4 = hi2.GAUSS_LM_4,
        };
        var rep = try hi2.repackHi2Slice(allocator, slice_in);
        defer rep.deinit();

        const desc = abi.Hix2Hi2ExpertDesc{
            .w_i3_va = if (rep.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.w_i3), 64)).va else 0,
            .w_i4_va = if (rep.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.w_i4), 64)).va else 0,
            .w_i2_va = if (rep.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.w_i2), 64)).va else 0,
            .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.row_scale_sorted), 64)).va,
            .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.row_id), 64)).va,
            .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep.inv_col_scale.?), 64)).va,
            .cb2_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&rep.cb2), 64)).va,
            .cb4_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&rep.cb4), 64)).va,
            .w_i3_i8_va = 0,
            .w_i4_i8_va = 0,
            .w_i2_i8_va = 0,
            .row_scale_i8_va = 0,
            .cb3_pack = rep.cb3_pack,
            .cb2_i8 = rep.cb2_i8,
            .cb3_i8 = rep.cb3_i8,
            .cb4_i8 = rep.cb4_i8,
            .r_total = rep.r_total,
            .c3 = rep.c3,
            .c4 = rep.c4,
            .c2 = rep.c2,
            .k_pad = rep.k_pad,
        };
        const desc_s = try arena.allocUpload(device, std.mem.asBytes(&desc), 64);

        const x = try allocator.alloc(u16, M * K);
        defer allocator.free(x);
        for (x, 0..) |*v, i| v.* = test_utils.detF16Bits(0x33001, i, 1.0 / 32.0);
        const x_s = try arena.allocUpload(device, std.mem.sliceAsBytes(x), 64);

        const rids = try allocator.alloc(u32, M * top_k);
        defer allocator.free(rids);
        @memset(rids, 0);
        const rids_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rids), 64);

        const sorted_s = try arena.alloc(M * @sizeOf(i32), 64);
        const cta_s = try arena.alloc(((M + 31) / 32 + 1) * @sizeOf(abi.Hix2MoeCtaInfo), 64);
        const ncta_s = try arena.alloc(@sizeOf(u32), 64);
        const xrot_s = try arena.alloc(M * K * @sizeOf(u16), 64);
        const out_s = try arena.alloc(M * R * @sizeOf(u16), 64);

        const sort_args = abi.Hix2MoeSortTilesArgs{
            .router_ids_va = rids_s.va,
            .sorted_ids_va = sorted_s.va,
            .cta_info_va = cta_s.va,
            .num_ctas_va = ncta_s.va,
            .m_tokens = M,
            .top_k = top_k,
            .expert_mod = 1,
            .tile_bm = 32,
        };
        try device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sort_args), null);

        const fw_args = abi.Hix2BatchedMoeFwhtArgs{
            .x_va = x_s.va,
            .experts_desc_va = desc_s.va,
            .router_ids_va = rids_s.va,
            .y_rot_va = xrot_s.va,
            .pairs = M,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_len = K,
            .k_pad = K,
            .use_swiglu = 0,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = 0,
            .act_off = 0,
        };
        try device.submitKernel(q, fwht_a16, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw_args), null);

        const nt_max = ((desc.c3 + 255) / 256) + ((desc.c4 + 255) / 256) + ((desc.c2 + 255) / 256);
        const mm_args = abi.Hix2MoePrefillA8Args{
            .x_i8_va = xrot_s.va,
            .x_sc_va = 0,
            .sorted_ids_va = sorted_s.va,
            .cta_info_va = cta_s.va,
            .num_ctas_va = ncta_s.va,
            .experts_desc_va = desc_s.va,
            .out_f16_va = out_s.va,
            .pairs = M,
            .x_src_div = 1,
            .out_stride = R,
            .expert_mod = 1,
        };
        try device.submitKernel(q, a16_k, .{ (M + 31) / 32 + 1, nt_max, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm_args), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const got = try allocator.alloc(u16, M * R);
        defer allocator.free(got);
        try arena.copyOut(device, std.mem.sliceAsBytes(got), out_s);

        const ref_u16 = try allocator.alloc(u16, M * R);
        defer allocator.free(ref_u16);
        try hi2.evalHi2GemvCpuF64(allocator, slice_in, x, M, K, 0, 0, abi.HIX2_SEED_COL, ref_u16);

        const got_f = try allocator.alloc(f32, M * R);
        defer allocator.free(got_f);
        const ref_f = try allocator.alloc(f32, M * R);
        defer allocator.free(ref_f);
        for (0..M * R) |i| {
            got_f[i] = @floatCast(test_utils.f16BitsToF64(got[i]));
            ref_f[i] = @floatCast(test_utils.f16BitsToF64(ref_u16[i]));
        }
        const st = test_utils.compareF32(got_f, ref_f);
        if (st.rel_l2 > 5.0e-4) {
            try out.print("FAIL hi2_prefill_a16 (M={d}, R={d}, K={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ M, R, K, st.rel_l2, st.max_abs });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] hi2_prefill_a16 (M={d}, R={d}, K={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ M, R, K, st.rel_l2, st.max_abs });
    }

    // 2. W2 path with use_swiglu=1, K=1152 (tiles=9 > 8), R=2304
    {
        const mark2 = arena.mark();
        defer arena.reset(mark2);
        const Mw: usize = 35;
        const Kw: usize = 1152;
        const Rw: usize = 2304;
        var e2: test_utils.ExpertRaw = undefined;
        e2.allocator = allocator;
        e2.cb2 = hi2.GAUSS_LM_2;
        e2.cb3 = hi2.GAUSS_LM_3;
        e2.cb4 = hi2.GAUSS_LM_4;
        try test_utils.buildSynthHi2Matrix(allocator, Rw, Kw, 0x9952, &e2.w2_codes, &e2.w2_off, &e2.w2_rscale, &e2.w2_nbits, &e2.w2_cscale);
        defer allocator.free(e2.w2_codes);
        defer allocator.free(e2.w2_off);
        defer allocator.free(e2.w2_rscale);
        defer allocator.free(e2.w2_nbits);
        defer allocator.free(e2.w2_cscale);

        const s2_in = hi2.RawHi2Tensor{
            .r_total = Rw,
            .k_pad = Kw,
            .codes = e2.w2_codes,
            .code_off = e2.w2_off,
            .row_scale = e2.w2_rscale,
            .row_nbits = e2.w2_nbits,
            .col_scale = e2.w2_cscale,
            .cb2 = hi2.GAUSS_LM_2,
            .cb3 = hi2.GAUSS_LM_3,
            .cb4 = hi2.GAUSS_LM_4,
        };
        var r2 = try hi2.repackHi2Slice(allocator, s2_in);
        defer r2.deinit();

        const d2 = abi.Hix2Hi2ExpertDesc{
            .w_i3_va = if (r2.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.w_i3), 64)).va else 0,
            .w_i4_va = if (r2.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.w_i4), 64)).va else 0,
            .w_i2_va = if (r2.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.w_i2), 64)).va else 0,
            .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.row_scale_sorted), 64)).va,
            .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.row_id), 64)).va,
            .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(r2.inv_col_scale.?), 64)).va,
            .cb2_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&r2.cb2), 64)).va,
            .cb4_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&r2.cb4), 64)).va,
            .w_i3_i8_va = 0,
            .w_i4_i8_va = 0,
            .w_i2_i8_va = 0,
            .row_scale_i8_va = 0,
            .cb3_pack = r2.cb3_pack,
            .cb2_i8 = r2.cb2_i8,
            .cb3_i8 = r2.cb3_i8,
            .cb4_i8 = r2.cb4_i8,
            .r_total = r2.r_total,
            .c3 = r2.c3,
            .c4 = r2.c4,
            .c2 = r2.c2,
            .k_pad = r2.k_pad,
        };
        const d2_s = try arena.allocUpload(device, std.mem.asBytes(&d2), 64);

        const gu = try allocator.alloc(u16, Mw * 2 * Kw);
        defer allocator.free(gu);
        for (gu, 0..) |*v, i| v.* = test_utils.detF16Bits(0x33099, i, 1.0 / 16.0);
        const gu_s = try arena.allocUpload(device, std.mem.sliceAsBytes(gu), 64);

        const swi_h = try allocator.alloc(u16, Mw * Kw);
        defer allocator.free(swi_h);
        for (0..Mw) |m_i| {
            for (0..Kw) |c_i| {
                const g = test_utils.f16BitsToF64(gu[m_i * (2 * Kw) + c_i]);
                const u = test_utils.f16BitsToF64(gu[m_i * (2 * Kw) + Kw + c_i]);
                const y = (std.math.tanh(g / cfg.mlp_gate_softcap) * cfg.mlp_gate_softcap) *
                    (1.0 / (1.0 + @exp(-g))) *
                    (std.math.tanh(u / cfg.mlp_up_softcap) * cfg.mlp_up_softcap);
                swi_h[m_i * Kw + c_i] = test_utils.f64ToF16Bits(y);
            }
        }

        const rids2 = try allocator.alloc(u32, Mw);
        defer allocator.free(rids2);
        @memset(rids2, 0);
        const rids2_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rids2), 64);
        const srt2_s = try arena.alloc(Mw * @sizeOf(i32), 64);
        const cta2_s = try arena.alloc(((Mw + 31) / 32 + 1) * @sizeOf(abi.Hix2MoeCtaInfo), 64);
        const ncta2_s = try arena.alloc(@sizeOf(u32), 64);
        const xrot2_s = try arena.alloc(Mw * Kw * @sizeOf(u16), 64);
        const out2_s = try arena.alloc(Mw * Rw * @sizeOf(u16), 64);

        const sa2 = abi.Hix2MoeSortTilesArgs{ .router_ids_va = rids2_s.va, .sorted_ids_va = srt2_s.va, .cta_info_va = cta2_s.va, .num_ctas_va = ncta2_s.va, .m_tokens = Mw, .top_k = 1, .expert_mod = 1, .tile_bm = 32 };
        try device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sa2), null);
        const fw2_a = abi.Hix2BatchedMoeFwhtArgs{ .x_va = gu_s.va, .experts_desc_va = d2_s.va, .router_ids_va = rids2_s.va, .y_rot_va = xrot2_s.va, .pairs = Mw, .x_src_div = 1, .expert_mod = 1, .k_len = Kw, .k_pad = Kw, .use_swiglu = 1, .gate_cap = cfg.mlp_gate_softcap, .up_cap = cfg.mlp_up_softcap, .col_off = 0, .act_off = 0 };
        try device.submitKernel(q, fwht_a16, .{ Mw, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2_a), null);
        const nt2 = ((d2.c3 + 255) / 256) + ((d2.c4 + 255) / 256) + ((d2.c2 + 255) / 256);
        const mm2_a = abi.Hix2MoePrefillA8Args{ .x_i8_va = xrot2_s.va, .x_sc_va = 0, .sorted_ids_va = srt2_s.va, .cta_info_va = cta2_s.va, .num_ctas_va = ncta2_s.va, .experts_desc_va = d2_s.va, .out_f16_va = out2_s.va, .pairs = Mw, .x_src_div = 1, .out_stride = Rw, .expert_mod = 1 };
        try device.submitKernel(q, a16_k, .{ (Mw + 31) / 32 + 1, nt2, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2_a), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const got2 = try allocator.alloc(u16, Mw * Rw);
        defer allocator.free(got2);
        try arena.copyOut(device, std.mem.sliceAsBytes(got2), out2_s);
        const ref2 = try allocator.alloc(u16, Mw * Rw);
        defer allocator.free(ref2);
        try hi2.evalHi2GemvCpuF64(allocator, s2_in, swi_h, Mw, Kw, 0, 0, abi.HIX2_SEED_COL, ref2);
        const g2_f = try allocator.alloc(f32, Mw * Rw);
        defer allocator.free(g2_f);
        const r2_f = try allocator.alloc(f32, Mw * Rw);
        defer allocator.free(r2_f);
        for (0..Mw * Rw) |i| {
            g2_f[i] = @floatCast(test_utils.f16BitsToF64(got2[i]));
            r2_f[i] = @floatCast(test_utils.f16BitsToF64(ref2[i]));
        }
        const st2 = test_utils.compareF32(g2_f, r2_f);
        if (st2.rel_l2 > 5.0e-4) {
            try out.print("FAIL hi2_prefill_a16 w2+swiglu (M={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ Mw, st2.rel_l2, st2.max_abs });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] hi2_prefill_a16 w2+swiglu (M={d}, R={d}, K={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{ Mw, Rw, Kw, st2.rel_l2, st2.max_abs });
    }

    // 3. Routed multi-expert FP16 oracle + batched_hi2_moe parity (M=64, top_k=8, emod=16 -> 512 pairs, avg 32/expert)
    {
        const mark3 = arena.mark();
        defer arena.reset(mark3);
        const Mr: usize = 64;
        const Tk: usize = 8;
        const Em: usize = 16;
        const Pr: usize = Mr * Tk;
        const Kr: usize = 512;
        const Rr: usize = 512;

        var exp_codes: [Em][]u32 = undefined;
        var exp_offs: [Em][]u32 = undefined;
        var exp_rs: [Em][]u16 = undefined;
        var exp_nb: [Em][]u8 = undefined;
        var exp_cs: [Em][]u16 = undefined;
        var exp_raws: [Em]hi2.RawHi2Tensor = undefined;
        var exp_reps: [Em]hi2.RepackedSlice = undefined;
        var exp_descs: [Em]abi.Hix2Hi2ExpertDesc = undefined;

        for (0..Em) |ei| {
            try test_utils.buildSynthHi2Matrix(allocator, Rr, Kr, 0x9963 + ei * 37, &exp_codes[ei], &exp_offs[ei], &exp_rs[ei], &exp_nb[ei], &exp_cs[ei]);
            exp_raws[ei] = hi2.RawHi2Tensor{
                .r_total = Rr,
                .k_pad = Kr,
                .codes = exp_codes[ei],
                .code_off = exp_offs[ei],
                .row_scale = exp_rs[ei],
                .row_nbits = exp_nb[ei],
                .col_scale = exp_cs[ei],
                .cb2 = hi2.GAUSS_LM_2,
                .cb3 = hi2.GAUSS_LM_3,
                .cb4 = hi2.GAUSS_LM_4,
            };
            exp_reps[ei] = try hi2.repackHi2Slice(allocator, exp_raws[ei]);
            const rep_e = &exp_reps[ei];
            exp_descs[ei] = abi.Hix2Hi2ExpertDesc{
                .w_i3_va = if (rep_e.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.w_i3), 64)).va else 0,
                .w_i4_va = if (rep_e.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.w_i4), 64)).va else 0,
                .w_i2_va = if (rep_e.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.w_i2), 64)).va else 0,
                .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.row_scale_sorted), 64)).va,
                .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.row_id), 64)).va,
                .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(rep_e.inv_col_scale.?), 64)).va,
                .cb2_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&rep_e.cb2), 64)).va,
                .cb4_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&rep_e.cb4), 64)).va,
                .w_i3_i8_va = 0,
                .w_i4_i8_va = 0,
                .w_i2_i8_va = 0,
                .row_scale_i8_va = 0,
                .cb3_pack = rep_e.cb3_pack,
                .cb2_i8 = rep_e.cb2_i8,
                .cb3_i8 = rep_e.cb3_i8,
                .cb4_i8 = rep_e.cb4_i8,
                .r_total = rep_e.r_total,
                .c3 = rep_e.c3,
                .c4 = rep_e.c4,
                .c2 = rep_e.c2,
                .k_pad = rep_e.k_pad,
            };
        }
        defer for (0..Em) |ei| {
            exp_reps[ei].deinit();
            allocator.free(exp_codes[ei]);
            allocator.free(exp_offs[ei]);
            allocator.free(exp_rs[ei]);
            allocator.free(exp_nb[ei]);
            allocator.free(exp_cs[ei]);
        };

        const descs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(&exp_descs), 64);
        const xr = try allocator.alloc(u16, Mr * Kr);
        defer allocator.free(xr);
        for (xr, 0..) |*v, i| v.* = test_utils.detF16Bits(0x33101, i, 1.0 / 32.0);
        const xr_s = try arena.allocUpload(device, std.mem.sliceAsBytes(xr), 64);

        const ridsr = try allocator.alloc(u32, Pr);
        defer allocator.free(ridsr);
        for (ridsr, 0..) |*rid, p| rid.* = @intCast((p * 5 + 3) % Em);
        const ridsr_s = try arena.allocUpload(device, std.mem.sliceAsBytes(ridsr), 64);

        const srtr_s = try arena.alloc(Pr * @sizeOf(i32), 64);
        const max_ctas_r: u32 = (Pr + 31) / 32 + Em;
        const ctar_s = try arena.alloc(max_ctas_r * @sizeOf(abi.Hix2MoeCtaInfo), 64);
        const nctar_s = try arena.alloc(@sizeOf(u32), 64);
        const xrotr_s = try arena.alloc(Pr * Kr * @sizeOf(u16), 64);
        const outr_s = try arena.alloc(Pr * Rr * @sizeOf(u16), 64);
        const out_ref_s = try arena.alloc(Pr * Rr * @sizeOf(u16), 64);
        const act_exp_s = try arena.alloc(Em * @sizeOf(u32), 64);
        const exp_off_s = try arena.alloc((Em + 1) * @sizeOf(u32), 64);
        const exp_pairs_s = try arena.alloc(Pr * @sizeOf(u32), 64);
        const num_act_s = try arena.alloc(@sizeOf(u32), 64);

        const sar = abi.Hix2MoeSortTilesArgs{ .router_ids_va = ridsr_s.va, .sorted_ids_va = srtr_s.va, .cta_info_va = ctar_s.va, .num_ctas_va = nctar_s.va, .m_tokens = Mr, .top_k = Tk, .expert_mod = Em, .tile_bm = 32 };
        try device.submitKernel(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sar), null);
        const fwr = abi.Hix2BatchedMoeFwhtArgs{ .x_va = xr_s.va, .experts_desc_va = descs_s.va, .router_ids_va = ridsr_s.va, .y_rot_va = xrotr_s.va, .pairs = Pr, .x_src_div = Tk, .expert_mod = Em, .k_len = Kr, .k_pad = Kr, .use_swiglu = 0, .gate_cap = 0.0, .up_cap = 0.0, .col_off = 0, .act_off = 0 };
        try device.submitKernel(q, fwht_a16, .{ Pr, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fwr), null);

        var max_nt: u32 = 0;
        var max_nt_dec: u32 = 0;
        for (exp_descs) |ed| {
            const nt_e = ((ed.c3 + 255) / 256) + ((ed.c4 + 255) / 256) + ((ed.c2 + 255) / 256);
            if (nt_e > max_nt) max_nt = nt_e;
            const nt_d = ((ed.c3 + 63) / 64) + ((ed.c4 + 63) / 64) + ((ed.c2 + 63) / 64);
            if (nt_d > max_nt_dec) max_nt_dec = nt_d;
        }
        const mmr = abi.Hix2MoePrefillA8Args{ .x_i8_va = xrotr_s.va, .x_sc_va = 0, .sorted_ids_va = srtr_s.va, .cta_info_va = ctar_s.va, .num_ctas_va = nctar_s.va, .experts_desc_va = descs_s.va, .out_f16_va = outr_s.va, .pairs = Pr, .x_src_div = Tk, .out_stride = Rr, .expert_mod = Em };
        try device.submitKernel(q, a16_k, .{ max_ctas_r, max_nt, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mmr), null);

        const grpa = abi.Hix2BatchedMoeGroupArgs{ .router_ids_va = ridsr_s.va, .active_experts_va = act_exp_s.va, .expert_offsets_va = exp_off_s.va, .expert_pairs_va = exp_pairs_s.va, .num_active_va = num_act_s.va, .m_batch = Mr, .top_k = Tk, .expert_mod = Em, .pad = 0 };
        try device.submitKernel(q, moe_grp, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&grpa), null);
        const hma = abi.Hix2BatchedHi2MoeArgs{ .x_rot_va = xrotr_s.va, .experts_desc_va = descs_s.va, .active_experts_va = act_exp_s.va, .expert_offsets_va = exp_off_s.va, .expert_pairs_va = exp_pairs_s.va, .num_active_va = num_act_s.va, .out_f16_va = out_ref_s.va, .out_stride = Rr, .max_row_tiles = max_nt_dec, .pad0 = 0, .pad1 = 0 };
        try device.submitKernel(q, hi2_moe, .{ max_nt_dec, Em, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hma), sig);
        try device.waitSignal(q, sig, 5_000_000_000);

        const gotr = try allocator.alloc(u16, Pr * Rr);
        defer allocator.free(gotr);
        try arena.copyOut(device, std.mem.sliceAsBytes(gotr), outr_s);
        const got_bat = try allocator.alloc(u16, Pr * Rr);
        defer allocator.free(got_bat);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_bat), out_ref_s);

        const gotr_f = try allocator.alloc(f32, Pr * Rr);
        defer allocator.free(gotr_f);
        const bat_f = try allocator.alloc(f32, Pr * Rr);
        defer allocator.free(bat_f);
        const refr_f = try allocator.alloc(f32, Pr * Rr);
        defer allocator.free(refr_f);
        const one_ref = try allocator.alloc(u16, Rr);
        defer allocator.free(one_ref);
        for (0..Pr) |p| {
            const eid = ridsr[p] % Em;
            const xrow = p / Tk;
            try hi2.evalHi2GemvCpuF64(allocator, exp_raws[eid], xr[xrow * Kr ..][0..Kr], 1, Kr, 0, 0, abi.HIX2_SEED_COL, one_ref);
            for (0..Rr) |r_i| {
                const idx = p * Rr + r_i;
                gotr_f[idx] = @floatCast(test_utils.f16BitsToF64(gotr[idx]));
                bat_f[idx] = @floatCast(test_utils.f16BitsToF64(got_bat[idx]));
                refr_f[idx] = @floatCast(test_utils.f16BitsToF64(one_ref[r_i]));
            }
        }
        const st_cpu = test_utils.compareF32(gotr_f, refr_f);
        const st_bat = test_utils.compareF32(gotr_f, bat_f);
        if (st_cpu.rel_l2 > 5.0e-4 or st_bat.rel_l2 > 5.0e-4) {
            try out.print("FAIL hi2_prefill_a16 routed (M={d}, top_k={d}, emod={d}): vs_cpu={e:.3} vs_batched={e:.3}\n", .{ Mr, Tk, Em, st_cpu.rel_l2, st_bat.rel_l2 });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] hi2_prefill_a16 routed (M={d}, top_k={d}, emod={d}, R={d}, K={d}): vs_cpu={e:.3} vs_batched={e:.3}\n", .{ Mr, Tk, Em, Rr, Kr, st_cpu.rel_l2, st_bat.rel_l2 });
    }

    // 4. Microbenchmark: Inkling2 W13 shape (R=2304, K=2304, top_k=8, emod=128) crossover & a16 vs a8
    {
        const mark4 = arena.mark();
        defer arena.reset(mark4);
        const K_b: usize = 2304;
        const R_b: usize = 2304;
        const Tk_b: usize = 8;
        const Em_b: usize = 128;
        const M_max: usize = 512;
        const P_max: usize = M_max * Tk_b;

        var b_codes: []u32 = undefined;
        var b_off: []u32 = undefined;
        var b_rs: []u16 = undefined;
        var b_nb: []u8 = undefined;
        var b_cs: []u16 = undefined;
        try test_utils.buildSynthHi2Matrix(allocator, R_b, K_b, 0x9977, &b_codes, &b_off, &b_rs, &b_nb, &b_cs);
        defer allocator.free(b_codes);
        defer allocator.free(b_off);
        defer allocator.free(b_rs);
        defer allocator.free(b_nb);
        defer allocator.free(b_cs);

        const b_raw = hi2.RawHi2Tensor{
            .r_total = R_b,
            .k_pad = K_b,
            .codes = b_codes,
            .code_off = b_off,
            .row_scale = b_rs,
            .row_nbits = b_nb,
            .col_scale = b_cs,
            .cb2 = hi2.GAUSS_LM_2,
            .cb3 = hi2.GAUSS_LM_3,
            .cb4 = hi2.GAUSS_LM_4,
        };
        var b_rep = try hi2.repackHi2Slice(allocator, b_raw);
        defer b_rep.deinit();

        const b_desc = abi.Hix2Hi2ExpertDesc{
            .w_i3_va = if (b_rep.w_i3.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(b_rep.w_i3), 64)).va else 0,
            .w_i4_va = if (b_rep.w_i4.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(b_rep.w_i4), 64)).va else 0,
            .w_i2_va = if (b_rep.w_i2.len > 0) (try arena.allocUpload(device, std.mem.sliceAsBytes(b_rep.w_i2), 64)).va else 0,
            .row_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(b_rep.row_scale_sorted), 64)).va,
            .row_id_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(b_rep.row_id), 64)).va,
            .inv_col_scale_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(b_rep.inv_col_scale.?), 64)).va,
            .cb2_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&b_rep.cb2), 64)).va,
            .cb4_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(&b_rep.cb4), 64)).va,
            .w_i3_i8_va = 0,
            .w_i4_i8_va = 0,
            .w_i2_i8_va = 0,
            .row_scale_i8_va = (try arena.allocUpload(device, std.mem.sliceAsBytes(b_rep.row_scale_i8), 64)).va,
            .cb3_pack = b_rep.cb3_pack,
            .cb2_i8 = b_rep.cb2_i8,
            .cb3_i8 = b_rep.cb3_i8,
            .cb4_i8 = b_rep.cb4_i8,
            .r_total = b_rep.r_total,
            .c3 = b_rep.c3,
            .c4 = b_rep.c4,
            .c2 = b_rep.c2,
            .k_pad = b_rep.k_pad,
        };
        var b_descs: [Em_b]abi.Hix2Hi2ExpertDesc = @splat(b_desc);
        const b_descs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(&b_descs), 64);

        const xb = try allocator.alloc(u16, M_max * K_b);
        defer allocator.free(xb);
        for (xb, 0..) |*v, i| v.* = test_utils.detF16Bits(0x33201, i % 4096, 1.0 / 32.0);
        const xb_s = try arena.allocUpload(device, std.mem.sliceAsBytes(xb), 64);

        const ridsb = try allocator.alloc(u32, P_max);
        defer allocator.free(ridsb);
        for (ridsb, 0..) |*rid, p| rid.* = @intCast((p * 17 + 5) % Em_b);
        const ridsb_s = try arena.allocUpload(device, std.mem.sliceAsBytes(ridsb), 64);

        const max_ctas_b: u32 = (P_max + 31) / 32 + Em_b;
        const srtb_s = try arena.alloc(P_max * @sizeOf(i32), 64);
        const ctab_s = try arena.alloc(max_ctas_b * @sizeOf(abi.Hix2MoeCtaInfo), 64);
        const nctab_s = try arena.alloc(@sizeOf(u32), 64);
        const xrotb_s = try arena.alloc(P_max * K_b * @sizeOf(u16), 64);
        const xi8b_s = try arena.alloc(P_max * K_b, 64);
        const xscb_s = try arena.alloc(P_max * @sizeOf(f32), 64);
        const outb_s = try arena.alloc(P_max * R_b * @sizeOf(u16), 64);
        const act_b_s = try arena.alloc(Em_b * @sizeOf(u32), 64);
        const off_b_s = try arena.alloc((Em_b + 1) * @sizeOf(u32), 64);
        const pairs_b_s = try arena.alloc(P_max * @sizeOf(u32), 64);
        const nact_b_s = try arena.alloc(@sizeOf(u32), 64);

        const nt_a8 = (b_desc.c3 + 511) / 512 + (b_desc.c4 + 511) / 512 + (b_desc.c2 + 511) / 512;
        const nt_a16 = nt_a8 * 2;
        const nt_dec = (b_desc.c3 + 63) / 64 + (b_desc.c4 + 63) / 64 + (b_desc.c2 + 63) / 64;

        for ([_]u32{ 4, 8, 16, 32, 64, 128, 256, 512 }) |Mb| {
            const Pb: u32 = Mb * @as(u32, @intCast(Tk_b));
            const ctas_b: u32 = (Pb + 31) / 32 + @as(u32, @intCast(Em_b));

            const measure = struct {
                fn run(
                    dev: hal.DeviceHAL,
                    qh: hal.QueueHandle,
                    sg: *hal.Signal,
                    kind_id: u32,
                    kern_tuple: anytype,
                ) !f64 {
                    const n_warm: usize = 1;
                    const n_it: usize = 5;
                    var best_ns: i128 = std.math.maxInt(i128);
                    for (0..(n_warm + n_it)) |ri| {
                        const t0 = decode.nowNs();
                        if (kind_id == 0) {
                            // a16_batched
                            try dev.submitKernelEx(qh, kern_tuple.moe_grp, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kern_tuple.grpa), null, .{ .barrier = true, .flush_doorbell = false });
                            try dev.submitKernelEx(qh, kern_tuple.fwht_a16, .{ kern_tuple.Pb, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kern_tuple.fwa16), null, .{ .barrier = false, .flush_doorbell = false });
                            try dev.submitKernelEx(qh, kern_tuple.hi2_moe, .{ kern_tuple.nt_dec, Em_b, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&kern_tuple.hma), sg, .{ .barrier = true, .flush_doorbell = true });
                        } else if (kind_id == 1) {
                            // a16_tiled
                            try dev.submitKernelEx(qh, kern_tuple.sort_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kern_tuple.sorta), null, .{ .barrier = true, .flush_doorbell = false });
                            try dev.submitKernelEx(qh, kern_tuple.fwht_a16, .{ kern_tuple.Pb, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kern_tuple.fwa16), null, .{ .barrier = false, .flush_doorbell = false });
                            try dev.submitKernelEx(qh, kern_tuple.a16_k, .{ kern_tuple.ctas_b, kern_tuple.nt_a16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&kern_tuple.mma16), sg, .{ .barrier = true, .flush_doorbell = true });
                        } else {
                            // a8_tiled
                            try dev.submitKernelEx(qh, kern_tuple.sort_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kern_tuple.sorta), null, .{ .barrier = true, .flush_doorbell = false });
                            try dev.submitKernelEx(qh, kern_tuple.fwht_a8, .{ kern_tuple.Pb, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&kern_tuple.fwa8), null, .{ .barrier = false, .flush_doorbell = false });
                            try dev.submitKernelEx(qh, kern_tuple.a8_k, .{ kern_tuple.ctas_b, kern_tuple.nt_a8, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&kern_tuple.mma8), sg, .{ .barrier = true, .flush_doorbell = true });
                        }
                        try dev.waitSignal(qh, sg, 5_000_000_000);
                        const dt = decode.nowNs() - t0;
                        if (ri >= n_warm and dt < best_ns) best_ns = dt;
                    }
                    return @as(f64, @floatFromInt(best_ns)) / 1.0e6;
                }
            }.run;

            const kt = .{
                .moe_grp = moe_grp,
                .fwht_a16 = fwht_a16,
                .hi2_moe = hi2_moe,
                .sort_k = k.moe_sort_tiles_prefill,
                .a16_k = a16_k,
                .fwht_a8 = k.moe_fwht_i8_prefill,
                .a8_k = k.moe_prefill_a8_v8,
                .Pb = Pb,
                .ctas_b = ctas_b,
                .nt_dec = nt_dec,
                .nt_a16 = nt_a16,
                .nt_a8 = nt_a8,
                .grpa = abi.Hix2BatchedMoeGroupArgs{ .router_ids_va = ridsb_s.va, .active_experts_va = act_b_s.va, .expert_offsets_va = off_b_s.va, .expert_pairs_va = pairs_b_s.va, .num_active_va = nact_b_s.va, .m_batch = Mb, .top_k = Tk_b, .expert_mod = Em_b, .pad = 0 },
                .sorta = abi.Hix2MoeSortTilesArgs{ .router_ids_va = ridsb_s.va, .sorted_ids_va = srtb_s.va, .cta_info_va = ctab_s.va, .num_ctas_va = nctab_s.va, .m_tokens = Mb, .top_k = Tk_b, .expert_mod = Em_b, .tile_bm = 32 },
                .fwa16 = abi.Hix2BatchedMoeFwhtArgs{ .x_va = xb_s.va, .experts_desc_va = b_descs_s.va, .router_ids_va = ridsb_s.va, .y_rot_va = xrotb_s.va, .pairs = Pb, .x_src_div = Tk_b, .expert_mod = Em_b, .k_len = K_b, .k_pad = K_b, .use_swiglu = 0, .gate_cap = 0.0, .up_cap = 0.0, .col_off = 0, .act_off = 0 },
                .fwa8 = abi.Hix2MoeFwhtI8Args{ .x_va = xb_s.va, .experts_desc_va = b_descs_s.va, .router_ids_va = ridsb_s.va, .out_i8_va = xi8b_s.va, .out_sc_va = xscb_s.va, .pairs = Pb, .x_src_div = Tk_b, .expert_mod = Em_b, .k_len = K_b, .k_pad = K_b, .use_swiglu = 0, .gate_cap = 0.0, .up_cap = 0.0 },
                .hma = abi.Hix2BatchedHi2MoeArgs{ .x_rot_va = xrotb_s.va, .experts_desc_va = b_descs_s.va, .active_experts_va = act_b_s.va, .expert_offsets_va = off_b_s.va, .expert_pairs_va = pairs_b_s.va, .num_active_va = nact_b_s.va, .out_f16_va = outb_s.va, .out_stride = R_b, .max_row_tiles = nt_dec, .pad0 = 0, .pad1 = 0 },
                .mma16 = abi.Hix2MoePrefillA8Args{ .x_i8_va = xrotb_s.va, .x_sc_va = 0, .sorted_ids_va = srtb_s.va, .cta_info_va = ctab_s.va, .num_ctas_va = nctab_s.va, .experts_desc_va = b_descs_s.va, .out_f16_va = outb_s.va, .pairs = Pb, .x_src_div = Tk_b, .out_stride = R_b, .expert_mod = Em_b },
                .mma8 = abi.Hix2MoePrefillA8Args{ .x_i8_va = xi8b_s.va, .x_sc_va = xscb_s.va, .sorted_ids_va = srtb_s.va, .cta_info_va = ctab_s.va, .num_ctas_va = nctab_s.va, .experts_desc_va = b_descs_s.va, .out_f16_va = outb_s.va, .pairs = Pb, .x_src_div = Tk_b, .out_stride = R_b, .expert_mod = Em_b },
            };
            const ms_bat = try measure(device, q, sig, 0, kt);
            const ms_a16 = try measure(device, q, sig, 1, kt);
            const ms_a8 = try measure(device, q, sig, 2, kt);
            try out.print("[BENCH] hi2_moe_w13 (M={d}, P={d}): a16_batched={d:.3} ms  a16_tiled={d:.3} ms ({d:.2}x)  a8={d:.3} ms (a16/a8_speed={d:.1}%)\n", .{
                Mb, Pb, ms_bat, ms_a16, ms_bat / ms_a16, ms_a8, (ms_a8 / ms_a16) * 100.0,
            });
        }
    }
    try out.flush();
}

// ---------------------------------------------------------------------------
// Phase 3 Parity (L=64 Prefill + seq_pos=64 Decode Handoff vs HIX2P3R2)
// ---------------------------------------------------------------------------

const Phase3TorchRef = struct {
    in_tok: [3]u32,
    out_tok: [3]u32,
    logits: [3][]f32,
    taps: [3][]u16,

    fn deinit(self: *Phase3TorchRef, allocator: std.mem.Allocator) void {
        for (0..3) |i| {
            allocator.free(self.logits[i]);
            allocator.free(self.taps[i]);
        }
    }
};

fn loadPhase3TorchRef(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Phase3TorchRef {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(32 * 1024 * 1024));
    defer allocator.free(raw);
    if (raw.len < 28 or !std.mem.eql(u8, raw[0..8], "HIX2P3R2")) return error.InvalidFixture;
    const plen = std.mem.readInt(u32, raw[8..12], .little);
    const vocab = std.mem.readInt(u32, raw[12..16], .little);
    const hidden = std.mem.readInt(u32, raw[16..20], .little);
    const ntaps = std.mem.readInt(u32, raw[20..24], .little);
    const nrec = std.mem.readInt(u32, raw[24..28], .little);
    if (plen != 64 or vocab != VOCAB_SIZE or hidden != cfg.hidden_size or ntaps != NUM_TAPS or nrec != 3) return error.InvalidFixture;

    var res: Phase3TorchRef = undefined;
    var off: usize = 28;
    const lg_bytes = VOCAB_SIZE * @sizeOf(f32);
    const tap_bytes = NUM_TAPS * cfg.hidden_size * @sizeOf(u16);
    var inited: usize = 0;
    errdefer {
        for (0..inited) |i| {
            allocator.free(res.logits[i]);
            allocator.free(res.taps[i]);
        }
    }
    for (0..3) |i| {
        res.in_tok[i] = std.mem.readInt(u32, raw[off..][0..4], .little);
        res.out_tok[i] = std.mem.readInt(u32, raw[off + 4 ..][0..4], .little);
        off += 8;
        res.logits[i] = try allocator.alloc(f32, VOCAB_SIZE);
        res.taps[i] = try allocator.alloc(u16, NUM_TAPS * cfg.hidden_size);
        inited = i + 1;
        @memcpy(std.mem.sliceAsBytes(res.logits[i]), raw[off .. off + lg_bytes]);
        off += lg_bytes;
        @memcpy(std.mem.sliceAsBytes(res.taps[i]), raw[off .. off + tap_bytes]);
        off += tap_bytes;
    }
    return res;
}

const cosineSimilarityF32 = util.common.cosineSimilarityF32;
const cosineSimilarityBf16 = util.common.cosineSimilarityBf16;
const rankInLogits = util.common.rankInLogits;

fn testPrefillParityAndHandoff(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    io: std.Io,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    out: anytype,
    dump_acc: *std.ArrayList(u8),
    torch_ref_path: ?[]const u8,
) !void {
    const a = m.allocator;
    const H = cfg.hidden_size;
    const L: usize = 64;
    var prompt: [L]u32 = undefined;
    for (0..L) |i| prompt[i] = @intCast(42 + (i * 7) % 1000);

    var tref_opt: ?Phase3TorchRef = if (torch_ref_path) |rp| try loadPhase3TorchRef(a, io, rp) else null;
    defer if (tref_opt) |*tr| tr.deinit(a);

    const p_logits = try a.alloc(f32, VOCAB_SIZE);
    defer a.free(p_logits);
    const p_taps = try a.alloc(u16, NUM_TAPS * H);
    defer a.free(p_taps);
    var tok_64: u32 = 0;

    try runPrefill48Visit(m, ws, q, sig, k, .fp16, &prompt, L, p_logits, p_taps, &tok_64);
    try dump_acc.appendSlice(a, std.mem.asBytes(&tok_64));
    try dump_acc.appendSlice(a, std.mem.sliceAsBytes(p_logits));
    try dump_acc.appendSlice(a, std.mem.sliceAsBytes(p_taps));

    // Seamless Decode Handoff at seq_pos = 64 using persistent KV + SConv state from L=64 prefill
    const handoff_in_tok: u32 = if (tref_opt) |tr| tr.in_tok[1] else tok_64;
    const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(m.pkt_buf.host_ptr.?));
    @memset(m.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
    var active = true;
    try m.submitMegakernel(q, sig, k.decode_megakernel);
    defer if (active) decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, 1);

    pkt.seq_pos = 64;
    pkt.token_id = handoff_in_tok;
    pkt.kv_mode = @backingInt(PagerMod.KvCacheMode.fp16);
    pkt.num_visits = abi.HIX2_NUM_VISITS;
    pkt.vocab_size = VOCAB_SIZE;
    pkt.capture_taps = 1;
    pkt.softcap = SOFTCAP;
    pkt.out_logits_va = m.out_logits_slice.va;
    pkt.taps_bf16_va = m.taps_bf16_slice.va;
    @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);
    decode.writeRingDoorbell(pkt, 1);
    try decode.pollRingComplete(pkt, 1, 10_000_000_000);
    const tok_65 = pkt.out_token_id;
    decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, 2);
    active = false;

    const d_logits = try a.alloc(f32, VOCAB_SIZE);
    defer a.free(d_logits);
    const d_taps = try a.alloc(u16, NUM_TAPS * H);
    defer a.free(d_taps);
    try m.device.copyD2H(std.mem.sliceAsBytes(d_logits), m.arena.buf, m.out_logits_slice.offset);
    try m.device.copyD2H(std.mem.sliceAsBytes(d_taps), m.arena.buf, m.taps_bf16_slice.offset);
    try dump_acc.appendSlice(a, std.mem.asBytes(&tok_65));
    try dump_acc.appendSlice(a, std.mem.sliceAsBytes(d_logits));
    try dump_acc.appendSlice(a, std.mem.sliceAsBytes(d_taps));

    if (tref_opt) |tref| {
        // 1. FP16 Ground-Truth Quality Gate (L=64 vs tref[2])
        const st_fp16 = test_utils.compareF32(p_logits, tref.logits[2]);
        const cos_fp16 = cosineSimilarityF32(p_logits, tref.logits[2]);
        const tp_cos_fp16 = cosineSimilarityBf16(p_taps, tref.taps[2]);
        const fp16_best = tref.logits[2][tref.out_tok[2]];
        const fp16_at_tok64 = tref.logits[2][tok_64];
        const rank_fp16 = rankInLogits(tref.logits[2], tok_64);
        if (cos_fp16 < 0.990 or st_fp16.rel_l2 > 0.15 or rank_fp16 > 5 or tp_cos_fp16 < 0.96) {
            try out.print("FAIL prefill_48v FP16 quality gate: tok_64={d} (fp16_top1={d}, rank={d}, gap={d:.4}) cos_sim={d:.6} logits_rel_l2={e:.3} tap_cos={d:.6}\n", .{
                tok_64, tref.out_tok[2], rank_fp16, fp16_best - fp16_at_tok64, cos_fp16, st_fp16.rel_l2, tp_cos_fp16,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] prefill_48v FP16 quality gate: tok_64={d} (fp16_top1={d}, rank={d}/5, gap={d:.4}) cos_sim={d:.6} logits_rel_l2={e:.3} tap_cos={d:.6}\n", .{
            tok_64, tref.out_tok[2], rank_fp16, fp16_best - fp16_at_tok64, cos_fp16, st_fp16.rel_l2, tp_cos_fp16,
        });

        // 2. PyTorch A8 Distribution Parity (L=64 vs tref[0])
        const st_p = test_utils.compareF32(p_logits, tref.logits[0]);
        const cos_p = cosineSimilarityF32(p_logits, tref.logits[0]);
        const rank_p = rankInLogits(tref.logits[0], tok_64);
        if (cos_p < 0.985 or st_p.rel_l2 > 0.16 or rank_p > 5) {
            try out.print("FAIL prefill_48v L=64 A8 parity: tok_64={d} (torch_a8={d}, rank={d}) cos_sim={d:.6} logits_rel_l2={e:.3}\n", .{
                tok_64, tref.out_tok[0], rank_p, cos_p, st_p.rel_l2,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] prefill_48v (L=64, A8 parity): tok_64={d} (torch_a8={d}, rank={d}/5) cos_sim={d:.6} logits_rel_l2={e:.3}\n", .{
            tok_64, tref.out_tok[0], rank_p, cos_p, st_p.rel_l2,
        });

        // 3. Decode Handoff Parity (pos=64 over 64-token paged KV + SConv state vs tref[1])
        const st_d = test_utils.compareF32(d_logits, tref.logits[1]);
        const cos_d = cosineSimilarityF32(d_logits, tref.logits[1]);
        const tp_d_cos = cosineSimilarityBf16(d_taps, tref.taps[1]);
        const rank_d = rankInLogits(tref.logits[1], tok_65);
        if (cos_d < 0.990 or st_d.rel_l2 > 0.16 or tp_d_cos < 0.96 or rank_d > 5) {
            try out.print("FAIL decode_handoff pos=64 parity (in={d}): got={d} (torch={d}, rank={d}) cos_sim={d:.6} logits_rel_l2={e:.3} tap_cos={d:.6}\n", .{
                handoff_in_tok, tok_65, tref.out_tok[1], rank_d, cos_d, st_d.rel_l2, tp_d_cos,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] decode_handoff (pos=64 from prefill KV/conv, in={d}): tok_65={d} (torch={d}, rank={d}/5) cos_sim={d:.6} logits_rel_l2={e:.3} tap_cos={d:.6}\n", .{
            handoff_in_tok, tok_65, tref.out_tok[1], rank_d, cos_d, st_d.rel_l2, tp_d_cos,
        });
    } else {
        try out.print("[PASS] prefill_48v (L=64): tok_64={d}, decode_handoff tok_65={d}\n", .{ tok_64, tok_65 });
    }
    try out.flush();
}

fn benchPrefillThroughput(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    prompt_len: usize,
    chunk_size: usize,
    out: anytype,
) !void {
    const a = m.allocator;
    const prompt = try a.alloc(u32, prompt_len);
    defer a.free(prompt);
    for (prompt, 0..) |*t, i| t.* = @intCast(42 + (i * 7) % 1000);

    var out_tok: u32 = 0;
    // 1 warmup run
    try runPrefill48Visit(m, ws, q, sig, k, .fp16, prompt, chunk_size, null, null, &out_tok);

    const n_iters: usize = if (prompt_len >= 65536) 1 else 3;
    var best_ns: i128 = std.math.maxInt(i128);
    var times_ns: [3]i128 = undefined;
    for (0..n_iters) |it| {
        const t0 = decode.nowNs();
        try runPrefill48Visit(m, ws, q, sig, k, .fp16, prompt, chunk_size, null, null, &out_tok);
        const dt = decode.nowNs() - t0;
        times_ns[it] = dt;
        if (dt < best_ns) best_ns = dt;
    }
    std.mem.sort(i128, times_ns[0..n_iters], {}, std.sort.asc(i128));
    const p50_ms = @as(f64, @floatFromInt(times_ns[n_iters / 2])) / 1.0e6;
    const min_ms = @as(f64, @floatFromInt(best_ns)) / 1.0e6;
    const tok_s = @as(f64, @floatFromInt(prompt_len)) * 1000.0 / p50_ms;
    const max_tok_s = @as(f64, @floatFromInt(prompt_len)) * 1000.0 / min_ms;
    try out.print("[BENCH] prefill_48v (c=1, L={d}, chunk={d}, fp16): min={d:.2} ms ({d:.1} tok/s)  p50={d:.2} ms ({d:.1} tok/s)  tok={d}\n", .{
        prompt_len, chunk_size, min_ms, max_tok_s, p50_ms, tok_s, out_tok,
    });
    try out.flush();
    const min_floor: f64 = if (m.moe_prefill_fp16)
        (if (prompt_len <= 16384) 800.0 else 400.0)
    else
        (if (prompt_len <= 16384) 1500.0 else 600.0);
    if (tok_s < min_floor) {
        try out.print("FAIL prefill throughput {d:.1} tok/s < {d:.1} tok/s floor for L={d}\n", .{ tok_s, min_floor, prompt_len });
        return error.ThroughputBelowFloor;
    }
}

fn testPrefillAttnTiled(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const M: usize = 32;
    const seq_pos_start: usize = 1100;
    const nh = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const max_seq: usize = 1280;
    const max_blocks: usize = (max_seq + PagerMod.BLOCK_SIZE - 1) / PagerMod.BLOCK_SIZE;

    const seed: u64 = 0xB319_0001;
    const q_raw = try allocator.alloc(u16, M * q_ch);
    defer allocator.free(q_raw);
    const k_raw = try allocator.alloc(u16, M * kv_ch);
    defer allocator.free(k_raw);
    const v_raw = try allocator.alloc(u16, M * kv_ch);
    defer allocator.free(v_raw);
    const gate_raw = try allocator.alloc(u16, M * q_ch);
    defer allocator.free(gate_raw);
    const rel_raw = try allocator.alloc(u16, M * nh * cfg.d_rel);
    defer allocator.free(rel_raw);
    const sinks = try allocator.alloc(f32, M * nh);
    defer allocator.free(sinks);
    const dyn_k = try allocator.alloc(f32, M * nkv * 4);
    defer allocator.free(dyn_k);
    const dyn_v = try allocator.alloc(f32, M * nkv * 4);
    defer allocator.free(dyn_v);
    const q_scale = try allocator.alloc(f32, q_ch);
    defer allocator.free(q_scale);
    const rel_scale = try allocator.alloc(f32, nh * cfg.d_rel);
    defer allocator.free(rel_scale);
    const rel_proj_t = try allocator.alloc(u16, cfg.rel_extent * cfg.d_rel);
    defer allocator.free(rel_proj_t);
    const k_conv_w = try allocator.alloc(f32, 4 * kv_ch);
    defer allocator.free(k_conv_w);
    const v_conv_w = try allocator.alloc(f32, 4 * kv_ch);
    defer allocator.free(v_conv_w);
    const k_state_init = try allocator.alloc(f32, 3 * kv_ch);
    defer allocator.free(k_state_init);
    const v_state_init = try allocator.alloc(f32, 3 * kv_ch);
    defer allocator.free(v_state_init);
    const hist_f16 = try allocator.alloc(u16, seq_pos_start * nkv * 2 * D);
    defer allocator.free(hist_f16);

    for (q_raw, 0..) |*d, i| d.* = test_utils.detF16Bits(seed +% 1, i, 1.0 / 64.0);
    for (k_raw, 0..) |*d, i| d.* = test_utils.detF16Bits(seed +% 2, i, 1.0 / 64.0);
    for (v_raw, 0..) |*d, i| d.* = test_utils.detF16Bits(seed +% 3, i, 1.0 / 64.0);
    for (gate_raw, 0..) |*d, i| d.* = test_utils.detF16Bits(seed +% 4, i, 1.0 / 64.0);
    for (rel_raw, 0..) |*d, i| d.* = test_utils.detF16Bits(seed +% 5, i, 1.0 / 64.0);
    for (sinks, 0..) |*d, i| d.* = test_utils.detF32(seed +% 6, i, 1.0 / 64.0);
    for (dyn_k, 0..) |*d, i| d.* = test_utils.detF32(seed +% 7, i, 1.0 / 128.0);
    for (dyn_v, 0..) |*d, i| d.* = test_utils.detF32(seed +% 8, i, 1.0 / 128.0);
    for (q_scale, 0..) |*d, i| d.* = 1.0 + test_utils.detF32(seed +% 9, i, 1.0 / 512.0);
    for (rel_scale, 0..) |*d, i| d.* = 1.0 + test_utils.detF32(seed +% 10, i, 1.0 / 512.0);
    for (rel_proj_t, 0..) |*d, i| d.* = test_utils.detF16Bits(seed +% 11, i, 1.0 / 512.0);
    for (k_conv_w, 0..) |*d, i| d.* = test_utils.detF32(seed +% 12, i, 1.0 / 256.0);
    for (v_conv_w, 0..) |*d, i| d.* = test_utils.detF32(seed +% 13, i, 1.0 / 256.0);
    for (k_state_init, 0..) |*d, i| d.* = test_utils.detF32(seed +% 14, i, 1.0 / 128.0);
    for (v_state_init, 0..) |*d, i| d.* = test_utils.detF32(seed +% 15, i, 1.0 / 128.0);
    for (hist_f16, 0..) |*d, i| d.* = test_utils.detF16Bits(seed +% 16, i, 1.0 / 64.0);

    const blk_tbl = try allocator.alloc(u32, max_blocks);
    defer allocator.free(blk_tbl);
    for (0..max_blocks) |b| blk_tbl[b] = @intCast((b * 29 + 7) % max_blocks);

    var arena = try ArenaMod.VramArena.init(device, 0, 16 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const qs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_scale), 64);
    const rs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_scale), 64);
    const rp_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_proj_t), 64);
    const kcw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(k_conv_w), 64);
    const vcw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(v_conv_w), 64);
    const bt_s = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_tbl), 64);
    const q_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_raw), 64);
    const k_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(k_raw), 64);
    const v_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(v_raw), 64);
    const gate_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_raw), 64);
    const rel_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_raw), 64);
    const sinks_s = try arena.allocUpload(device, std.mem.sliceAsBytes(sinks), 64);
    const dyn_k_s = try arena.allocUpload(device, std.mem.sliceAsBytes(dyn_k), 64);
    const dyn_v_s = try arena.allocUpload(device, std.mem.sliceAsBytes(dyn_v), 64);
    const k_st_s = try arena.alloc(3 * kv_ch * @sizeOf(f32), 64);
    const v_st_s = try arena.alloc(3 * kv_ch * @sizeOf(f32), 64);
    const out_s = try arena.alloc(M * q_ch * @sizeOf(u16), 64);

    const gpu_out = try allocator.alloc(u16, M * q_ch);
    defer allocator.free(gpu_out);
    const ref_out = try allocator.alloc(u16, M * q_ch);
    defer allocator.free(ref_out);

    const windows = [_]u32{ cfg.sliding_window_size, 0 };
    const modes = [_]PagerMod.KvCacheMode{ .fp16, .int8_per32 };

    for (windows) |win| {
        const is_dyn: u32 = if (win == 0) 1 else 0;
        for (modes) |mode| {
            const mark_mode = arena.mark();
            defer arena.reset(mark_mode);

            const rec_bytes = PagerMod.headRecordBytes(mode, D);
            const pool_bytes = max_blocks * PagerMod.BLOCK_SIZE * nkv * 2 * rec_bytes;
            const pool_s = try arena.alloc(pool_bytes, 128);
            const host_pool = try allocator.alloc(u8, pool_bytes);
            defer allocator.free(host_pool);
            @memset(host_pool, 0);

            var tmp_k: [128]f64 = undefined;
            var tmp_v: [128]f64 = undefined;
            for (0..seq_pos_start) |p| {
                const eff_p = if (win > 0) (p & (win - 1)) else p;
                const pb = blk_tbl[eff_p / PagerMod.BLOCK_SIZE];
                const sl = eff_p % PagerMod.BLOCK_SIZE;
                for (0..nkv) |kv_h| {
                    const k_slot = ((@as(usize, pb) * PagerMod.BLOCK_SIZE + sl) * nkv + kv_h) * 2;
                    const src_k = hist_f16[((p * nkv + kv_h) * 2 + 0) * D ..][0..D];
                    const src_v = hist_f16[((p * nkv + kv_h) * 2 + 1) * D ..][0..D];
                    if (mode == .fp16) {
                        @memcpy(std.mem.bytesAsSlice(u16, host_pool[k_slot * rec_bytes ..][0..rec_bytes]), src_k);
                        @memcpy(std.mem.bytesAsSlice(u16, host_pool[(k_slot + 1) * rec_bytes ..][0..rec_bytes]), src_v);
                    } else {
                        for (0..D) |d| {
                            tmp_k[d] = test_utils.f16BitsToF64(src_k[d]);
                            tmp_v[d] = test_utils.f16BitsToF64(src_v[d]);
                        }
                        decode_test.quantizeHeadInt8Per32(&tmp_k, D, host_pool[k_slot * rec_bytes ..][0..rec_bytes]);
                        decode_test.quantizeHeadInt8Per32(&tmp_v, D, host_pool[(k_slot + 1) * rec_bytes ..][0..rec_bytes]);
                    }
                }
            }

            try arena.copyIn(device, pool_s, host_pool);
            try arena.copyIn(device, k_st_s, std.mem.sliceAsBytes(k_state_init));
            try arena.copyIn(device, v_st_s, std.mem.sliceAsBytes(v_state_init));

            const kp = abi.Hix2PrefillKvPrepArgs{
                .k_raw_va = k_raw_s.va,
                .v_raw_va = v_raw_s.va,
                .k_state_va = k_st_s.va,
                .v_state_va = v_st_s.va,
                .k_w_va = kcw_s.va,
                .v_w_va = vcw_s.va,
                .dyn_k_va = dyn_k_s.va,
                .dyn_v_va = dyn_v_s.va,
                .kv_pool_va = pool_s.va,
                .block_table_va = bt_s.va,
                .m_tokens = M,
                .num_kv_heads = nkv,
                .head_dim = D,
                .is_dynamic = is_dyn,
                .seq_pos_start = seq_pos_start,
                .window = win,
                .kv_mode = @backingInt(mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rms_eps = cfg.rms_norm_eps,
            };
            try device.submitKernel(q, k.kv_prep_paged, .{ nkv, M, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kp), null);

            const at = abi.Hix2PrefillAttnArgs{
                .q_raw_va = q_raw_s.va,
                .q_scale_va = qs_s.va,
                .rel_raw_va = rel_raw_s.va,
                .rel_scale_va = rs_s.va,
                .rel_proj_t_va = rp_s.va,
                .sinks_va = sinks_s.va,
                .gate_raw_va = gate_raw_s.va,
                .kv_pool_va = pool_s.va,
                .block_table_va = bt_s.va,
                .out_va = out_s.va,
                .m_tokens = M,
                .seq_pos_start = seq_pos_start,
                .num_heads = nh,
                .num_kv_heads = nkv,
                .head_dim = D,
                .d_rel = cfg.d_rel,
                .rel_extent = cfg.rel_extent,
                .window = win,
                .kv_mode = @backingInt(mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rel_clip = cfg.rel_l2_clip_threshold,
                .log_alpha = cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                .out_stride = q_ch,
                .pad = 0,
            };
            const ak = if (mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
            try device.submitKernel(q, ak, .{ (M + 15) / 16, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at), sig);
            try device.waitSignal(q, sig, 10_000_000_000);

            try arena.copyOut(device, host_pool, pool_s);
            try arena.copyOut(device, std.mem.sliceAsBytes(gpu_out), out_s);

            try decode_test.evalRelAttnPagedF64(
                allocator,
                mode,
                q_raw,
                q_scale,
                rel_raw,
                rel_scale,
                rel_proj_t,
                sinks,
                gate_raw,
                blk_tbl,
                host_pool,
                PagerMod.BLOCK_SIZE,
                M,
                seq_pos_start,
                nh,
                nkv,
                D,
                cfg.d_rel,
                cfg.rel_extent,
                win,
                cfg.qk_l2_clip_threshold,
                cfg.rel_l2_clip_threshold,
                cfg.log_scaling_alpha,
                @floatFromInt(cfg.log_scaling_n_floor),
                ref_out,
            );

            const got_f = try allocator.alloc(f32, M * q_ch);
            defer allocator.free(got_f);
            const ref_f = try allocator.alloc(f32, M * q_ch);
            defer allocator.free(ref_f);
            for (0..M * q_ch) |i| {
                got_f[i] = @floatCast(test_utils.f16BitsToF64(gpu_out[i]));
                ref_f[i] = @floatCast(test_utils.f16BitsToF64(ref_out[i]));
            }
            const st = test_utils.compareF32(got_f, ref_f);
            const tol: f64 = if (mode == .fp16) 5.0e-3 else 1.5e-2;
            if (st.rel_l2 > tol or st.max_abs > 5.0e-2) {
                try out.print("FAIL prefill_attn_tiled (win={d}, {s}): rel_l2={e:.3} max_abs={e:.3}\n", .{
                    win, @tagName(mode), st.rel_l2, st.max_abs,
                });
                return error.VerificationFailed;
            }
            try out.print("[PASS] prefill_attn_tiled (M={d}, win={d}, {s}): rel_l2={e:.3} max_abs={e:.3}\n", .{
                M, win, @tagName(mode), st.rel_l2, st.max_abs,
            });
            try out.flush();

            // Verify Infinity Cache L3 split-KV + combine parity vs BOTH CPU FP64 and single-pass GPU output
            const split_out_s = try arena.alloc(M * q_ch * @sizeOf(u16), 64);
            const split_o_s = try arena.alloc(8 * M * nh * D * @sizeOf(f32), 64);
            const split_m_s = try arena.alloc(8 * M * nh * @sizeOf(f32), 64);
            const split_l_s = try arena.alloc(8 * M * nh * @sizeOf(f32), 64);
            const gpu_split_out = try allocator.alloc(u16, M * q_ch);
            defer allocator.free(gpu_split_out);
            const got_sp_f = try allocator.alloc(f32, M * q_ch);
            defer allocator.free(got_sp_f);

            const split_tests = [_]struct { ns: u32, tps: u32 }{
                .{ .ns = 4, .tps = 5 },
                .{ .ns = 8, .tps = 3 },
            };
            const sk = if (mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
            for (split_tests) |st_cfg| {
                const sp_a = abi.Hix2PrefillAttnSplitArgs{
                    .q_raw_va = q_raw_s.va,
                    .q_scale_va = qs_s.va,
                    .rel_raw_va = rel_raw_s.va,
                    .rel_scale_va = rs_s.va,
                    .rel_proj_t_va = rp_s.va,
                    .sinks_va = sinks_s.va,
                    .gate_raw_va = gate_raw_s.va,
                    .kv_pool_va = pool_s.va,
                    .block_table_va = bt_s.va,
                    .out_va = split_out_s.va,
                    .split_o_va = split_o_s.va,
                    .split_m_va = split_m_s.va,
                    .split_l_va = split_l_s.va,
                    .m_tokens = M,
                    .seq_pos_start = seq_pos_start,
                    .num_heads = nh,
                    .num_kv_heads = nkv,
                    .head_dim = D,
                    .d_rel = cfg.d_rel,
                    .rel_extent = cfg.rel_extent,
                    .window = win,
                    .kv_mode = @backingInt(mode),
                    .block_size = PagerMod.BLOCK_SIZE,
                    .qk_clip = cfg.qk_l2_clip_threshold,
                    .rel_clip = cfg.rel_l2_clip_threshold,
                    .log_alpha = cfg.log_scaling_alpha,
                    .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                    .out_stride = q_ch,
                    .num_splits = st_cfg.ns,
                    .tiles_per_split = st_cfg.tps,
                    .pad = 0,
                };
                try device.submitKernel(q, sk, .{ (M + 15) / 16, nkv, st_cfg.ns }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);

                const cb_a = abi.Hix2PrefillAttnCombineArgs{
                    .split_o_va = split_o_s.va,
                    .split_m_va = split_m_s.va,
                    .split_l_va = split_l_s.va,
                    .sinks_va = sinks_s.va,
                    .gate_raw_va = gate_raw_s.va,
                    .out_va = split_out_s.va,
                    .m_tokens = M,
                    .num_heads = nh,
                    .head_dim = D,
                    .num_splits = st_cfg.ns,
                    .out_stride = q_ch,
                    .pad = 0,
                };
                try device.submitKernel(q, k.attn_l3_combine, .{ M, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_a), sig);
                try device.waitSignal(q, sig, 10_000_000_000);
                try arena.copyOut(device, std.mem.sliceAsBytes(gpu_split_out), split_out_s);
                for (0..M * q_ch) |i| got_sp_f[i] = @floatCast(test_utils.f16BitsToF64(gpu_split_out[i]));

                const st_cpu = test_utils.compareF32(got_sp_f, ref_f);
                const st_gpu = test_utils.compareF32(got_sp_f, got_f);
                if (st_cpu.rel_l2 > tol or st_cpu.max_abs > 5.0e-2 or st_gpu.rel_l2 > 5.0e-4) {
                    try out.print("FAIL prefill_attn_l3_split (win={d}, {s}, splits={d}): vs_cpu rel_l2={e:.3} vs_1pass rel_l2={e:.3}\n", .{
                        win, @tagName(mode), st_cfg.ns, st_cpu.rel_l2, st_gpu.rel_l2,
                    });
                    return error.VerificationFailed;
                }
                try out.print("[PASS] prefill_attn_l3_split (M={d}, win={d}, {s}, splits={d}x{d}): vs_cpu_rel_l2={e:.3} vs_1pass_rel_l2={e:.3}\n", .{
                    M, win, @tagName(mode), st_cfg.ns, st_cfg.tps, st_cpu.rel_l2, st_gpu.rel_l2,
                });
                try out.flush();
            }
        }
    }
}

pub fn runPhase3Suite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    mem_kind: hal.MemKind,
    out: anytype,
    phase3_dump_acc: *std.ArrayList(u8),
    torch_ref_path: ?[]const u8,
    prefill_len: usize,
    chunk_size: usize,
) !void {
    try testDenseGemm(allocator, device, q, sig, k, mem_kind, out);
    try testHi2PrefillA8(allocator, device, q, sig, k, mem_kind, out);
    try testHi2PrefillA16(allocator, device, q, sig, k, mem_kind, out);
    try testPrefillAttnTiled(allocator, device, q, sig, k, mem_kind, out);

    const max_len: usize = @max(16512, prefill_len + 128);
    const max_blks: usize = (max_len + 15) / 16 + 4;
    var model = try decode.MegaModel.init(allocator, device, mem_kind, .fp16, max_blks, max_len);
    defer model.deinit();

    var ws = try PrefillWorkspace.init(device, mem_kind, @max(chunk_size, 64), &model);
    defer ws.deinit(device);

    try testPrefillParityAndHandoff(&model, &ws, io, q, sig, k, out, phase3_dump_acc, torch_ref_path);
    try benchPrefillThroughput(&model, &ws, q, sig, k, 1024, chunk_size, out);
    try benchPrefillThroughput(&model, &ws, q, sig, k, 16384, chunk_size, out);
    if (prefill_len != 1024 and prefill_len != 16384) {
        try benchPrefillThroughput(&model, &ws, q, sig, k, prefill_len, chunk_size, out);
    }

    // Verify 48-visit prefill_48v in --moe-act a16 mode (parity vs a8 + throughput)
    {
        model.moe_prefill_fp16 = true;
        defer model.moe_prefill_fp16 = false;
        const L64: usize = 64;
        var p64: [L64]u32 = undefined;
        for (0..L64) |i| p64[i] = @intCast(42 + (i * 7) % 1000);
        const a8_logits = try allocator.alloc(f32, VOCAB_SIZE);
        defer allocator.free(a8_logits);
        const a16_logits = try allocator.alloc(f32, VOCAB_SIZE);
        defer allocator.free(a16_logits);
        const a16_taps = try allocator.alloc(u16, NUM_TAPS * cfg.hidden_size);
        defer allocator.free(a16_taps);

        model.moe_prefill_fp16 = false;
        var tok_a8: u32 = 0;
        try runPrefill48Visit(&model, &ws, q, sig, k, .fp16, &p64, L64, a8_logits, null, &tok_a8);

        model.moe_prefill_fp16 = true;
        var tok_a16: u32 = 0;
        try runPrefill48Visit(&model, &ws, q, sig, k, .fp16, &p64, L64, a16_logits, a16_taps, &tok_a16);

        const cos_a16_a8 = cosineSimilarityF32(a16_logits, a8_logits);
        const rank_a16 = rankInLogits(a8_logits, tok_a16);
        if (cos_a16_a8 < 0.990 or rank_a16 > 5) {
            try out.print("FAIL prefill_48v a16 vs a8 (L=64): tok_a16={d} tok_a8={d} rank={d} cos_sim={d:.6}\n", .{ tok_a16, tok_a8, rank_a16, cos_a16_a8 });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] prefill_48v (L=64, moe_act=a16): tok_a16={d} (a8={d}, rank={d}/5) cos_sim={d:.6}\n", .{ tok_a16, tok_a8, rank_a16, cos_a16_a8 });
        try benchPrefillThroughput(&model, &ws, q, sig, k, 1024, chunk_size, out);
    }
}

pub const AttnBenchKernels = struct {
    attn_tiled_fp16: hal.KernelDesc,
    attn_tiled_i8: hal.KernelDesc,
    attn_l3_split_fp16: hal.KernelDesc,
    attn_l3_split_i8: hal.KernelDesc,
    attn_l3_combine: hal.KernelDesc,
};

pub fn benchFlashAttnL3Suite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: AttnBenchKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const nh = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const M_max: usize = 1024;
    const L_max: usize = 131072;
    const S_max: usize = abi.HIX2_PREFILL_MAX_SPLITS;
    const max_blocks: usize = L_max / PagerMod.BLOCK_SIZE;

    var arena = try ArenaMod.VramArena.init(device, 0, 1024 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const blk_tbl = try allocator.alloc(u32, max_blocks);
    defer allocator.free(blk_tbl);
    for (0..max_blocks) |b| blk_tbl[b] = @intCast((b * 257 + 19) % max_blocks);
    const bt_s = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_tbl), 64);

    const q_scale = try allocator.alloc(f32, q_ch);
    defer allocator.free(q_scale);
    for (q_scale, 0..) |*d, i| d.* = 1.0 + test_utils.detF32(0xA110, i, 1.0 / 512.0);
    const qs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_scale), 64);

    const rel_scale = try allocator.alloc(f32, nh * cfg.d_rel);
    defer allocator.free(rel_scale);
    for (rel_scale, 0..) |*d, i| d.* = 1.0 + test_utils.detF32(0xA111, i, 1.0 / 512.0);
    const rs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_scale), 64);

    const rel_proj_t = try allocator.alloc(u16, cfg.rel_extent * cfg.d_rel);
    defer allocator.free(rel_proj_t);
    for (rel_proj_t, 0..) |*d, i| d.* = test_utils.detF16Bits(0xA112, i, 1.0 / 512.0);
    const rp_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_proj_t), 64);

    const q_raw = try allocator.alloc(u16, M_max * q_ch);
    defer allocator.free(q_raw);
    for (q_raw, 0..) |*d, i| d.* = test_utils.detF16Bits(0xA113, i, 1.0 / 64.0);
    const q_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_raw), 64);

    const rel_raw = try allocator.alloc(u16, M_max * nh * cfg.d_rel);
    defer allocator.free(rel_raw);
    for (rel_raw, 0..) |*d, i| d.* = test_utils.detF16Bits(0xA114, i, 1.0 / 64.0);
    const rel_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_raw), 64);

    const gate_raw = try allocator.alloc(u16, M_max * q_ch);
    defer allocator.free(gate_raw);
    for (gate_raw, 0..) |*d, i| d.* = test_utils.detF16Bits(0xA115, i, 1.0 / 64.0);
    const gate_raw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_raw), 64);

    const sinks = try allocator.alloc(f32, M_max * nh);
    defer allocator.free(sinks);
    for (sinks, 0..) |*d, i| d.* = test_utils.detF32(0xA116, i, 1.0 / 64.0);
    const sinks_s = try arena.allocUpload(device, std.mem.sliceAsBytes(sinks), 64);

    const out_1p_s = try arena.alloc(M_max * q_ch * @sizeOf(u16), 64);
    const out_sp_s = try arena.alloc(M_max * q_ch * @sizeOf(u16), 64);
    const split_o_s = try arena.alloc(S_max * M_max * nh * D * @sizeOf(f32), 64);
    const split_m_s = try arena.alloc(S_max * M_max * nh * @sizeOf(f32), 64);
    const split_l_s = try arena.alloc(S_max * M_max * nh * @sizeOf(f32), 64);

    const modes = [_]PagerMod.KvCacheMode{ .fp16, .int8_per32 };
    const m_list = [_]usize{ 512, 1024 };
    const l_list = [_]usize{ 16384, 32768, 131072 };
    const s_list = [_]u32{ 1, 4, 8, 16, 32 };

    const stage_bytes: usize = 16 * 1024 * 1024;
    const stage_raw = try allocator.alloc(u8, stage_bytes);
    defer allocator.free(stage_raw);
    for (std.mem.bytesAsSlice(u16, stage_raw), 0..) |*d, i| d.* = test_utils.detF16Bits(0xA117, i % 4096, 1.0 / 64.0);

    const stage_i8 = try allocator.alloc(u8, 9 * 1024 * 1024);
    defer allocator.free(stage_i8);
    {
        const rec_b = PagerMod.headRecordBytes(.int8_per32, D);
        const hpc: usize = 32;
        var cycle: [hpc * 144]u8 = undefined;
        var tmp_v: [128]f64 = undefined;
        for (0..hpc) |h| {
            for (0..D) |d| tmp_v[d] = test_utils.f16BitsToF64(test_utils.detF16Bits(0xA117, h * D + d, 1.0 / 64.0));
            decode_test.quantizeHeadInt8Per32(&tmp_v, D, cycle[h * rec_b ..][0..rec_b]);
        }
        var off: usize = 0;
        while (off < stage_i8.len) {
            const cur = @min(cycle.len, stage_i8.len - off);
            @memcpy(stage_i8[off .. off + cur], cycle[0..cur]);
            off += cur;
        }
    }

    const got_1p = try allocator.alloc(u16, 512 * q_ch);
    defer allocator.free(got_1p);
    const got_sp = try allocator.alloc(u16, 512 * q_ch);
    defer allocator.free(got_sp);
    const f_1p = try allocator.alloc(f32, 512 * q_ch);
    defer allocator.free(f_1p);
    const f_sp = try allocator.alloc(f32, 512 * q_ch);
    defer allocator.free(f_sp);

    for (modes) |mode| {
        const mark_m = arena.mark();
        defer arena.reset(mark_m);

        const rec_bytes = PagerMod.headRecordBytes(mode, D);
        const pool_bytes = max_blocks * PagerMod.BLOCK_SIZE * nkv * 2 * rec_bytes;
        const pool_s = try arena.alloc(pool_bytes, 128);
        const src_chunk = if (mode == .fp16) stage_raw else stage_i8;
        var off: usize = 0;
        while (off < pool_bytes) {
            const cur = @min(src_chunk.len, pool_bytes - off);
            try device.copyH2D(arena.buf, pool_s.offset + off, src_chunk[0..cur]);
            off += cur;
        }

        // Verify S=4,8,16,32 vs S=1 at M=512, L=16384 before timing
        {
            const Mp: u32 = 512;
            const Lp: u32 = 16384;
            const pos_p: u32 = Lp - Mp;
            const at1 = abi.Hix2PrefillAttnArgs{
                .q_raw_va = q_raw_s.va,
                .q_scale_va = qs_s.va,
                .rel_raw_va = rel_raw_s.va,
                .rel_scale_va = rs_s.va,
                .rel_proj_t_va = rp_s.va,
                .sinks_va = sinks_s.va,
                .gate_raw_va = gate_raw_s.va,
                .kv_pool_va = pool_s.va,
                .block_table_va = bt_s.va,
                .out_va = out_1p_s.va,
                .m_tokens = Mp,
                .seq_pos_start = pos_p,
                .num_heads = nh,
                .num_kv_heads = nkv,
                .head_dim = D,
                .d_rel = cfg.d_rel,
                .rel_extent = cfg.rel_extent,
                .window = 0,
                .kv_mode = @backingInt(mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rel_clip = cfg.rel_l2_clip_threshold,
                .log_alpha = cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                .out_stride = q_ch,
                .pad = 0,
            };
            const ak1 = if (mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
            try device.submitKernel(q, ak1, .{ (Mp + 15) / 16, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at1), sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(got_1p), .{ .va = out_1p_s.va, .offset = out_1p_s.offset, .size = Mp * q_ch * @sizeOf(u16) });
            for (0..Mp * q_ch) |i| f_1p[i] = @floatCast(test_utils.f16BitsToF64(got_1p[i]));

            const t1p: u32 = Lp / 64;
            const skp = if (mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
            for ([_]u32{ 4, 8, 16, 32 }) |ns| {
                const tps: u32 = (t1p + ns - 1) / ns;
                const sp_a = abi.Hix2PrefillAttnSplitArgs{
                    .q_raw_va = q_raw_s.va,
                    .q_scale_va = qs_s.va,
                    .rel_raw_va = rel_raw_s.va,
                    .rel_scale_va = rs_s.va,
                    .rel_proj_t_va = rp_s.va,
                    .sinks_va = sinks_s.va,
                    .gate_raw_va = gate_raw_s.va,
                    .kv_pool_va = pool_s.va,
                    .block_table_va = bt_s.va,
                    .out_va = out_sp_s.va,
                    .split_o_va = split_o_s.va,
                    .split_m_va = split_m_s.va,
                    .split_l_va = split_l_s.va,
                    .m_tokens = Mp,
                    .seq_pos_start = pos_p,
                    .num_heads = nh,
                    .num_kv_heads = nkv,
                    .head_dim = D,
                    .d_rel = cfg.d_rel,
                    .rel_extent = cfg.rel_extent,
                    .window = 0,
                    .kv_mode = @backingInt(mode),
                    .block_size = PagerMod.BLOCK_SIZE,
                    .qk_clip = cfg.qk_l2_clip_threshold,
                    .rel_clip = cfg.rel_l2_clip_threshold,
                    .log_alpha = cfg.log_scaling_alpha,
                    .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                    .out_stride = q_ch,
                    .num_splits = ns,
                    .tiles_per_split = tps,
                    .pad = 0,
                };
                try device.submitKernel(q, skp, .{ (Mp + 15) / 16, nkv, ns }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
                const cb_a = abi.Hix2PrefillAttnCombineArgs{
                    .split_o_va = split_o_s.va,
                    .split_m_va = split_m_s.va,
                    .split_l_va = split_l_s.va,
                    .sinks_va = sinks_s.va,
                    .gate_raw_va = gate_raw_s.va,
                    .out_va = out_sp_s.va,
                    .m_tokens = Mp,
                    .num_heads = nh,
                    .head_dim = D,
                    .num_splits = ns,
                    .out_stride = q_ch,
                    .pad = 0,
                };
                try device.submitKernel(q, k.attn_l3_combine, .{ Mp, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_a), sig);
                try device.waitSignal(q, sig, 10_000_000_000);
                try arena.copyOut(device, std.mem.sliceAsBytes(got_sp), .{ .va = out_sp_s.va, .offset = out_sp_s.offset, .size = Mp * q_ch * @sizeOf(u16) });
                for (0..Mp * q_ch) |i| f_sp[i] = @floatCast(test_utils.f16BitsToF64(got_sp[i]));
                const cmp = test_utils.compareF32(f_sp, f_1p);
                if (cmp.rel_l2 > 5.0e-4) {
                    try out.print("FAIL attn_l3_bench parity ({s}, M=512, L=16384, S={d}): vs_1pass rel_l2={e:.3}\n", .{ @tagName(mode), ns, cmp.rel_l2 });
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] attn_l3_bench parity ({s}, M=512, L=16384, S=4/8/16/32 vs S=1): all <= 5.0e-4\n", .{@tagName(mode)});
            try out.flush();
        }

        for (m_list) |M_val| {
            const Mu: u32 = @intCast(M_val);
            const q_tiles: u32 = (Mu + 15) / 16;
            for (l_list) |L_val| {
                const Lu: u32 = @intCast(L_val);
                const pos_start: u32 = Lu - Mu;
                const t1: u32 = Lu / 64;
                const flops: f64 = 4.0 * @as(f64, @floatFromInt(M_val)) * @as(f64, @floatFromInt(nh)) *
                    (@as(f64, @floatFromInt(L_val)) - @as(f64, @floatFromInt(M_val)) * 0.5) * @as(f64, @floatFromInt(D));
                var base_p50_ms: f64 = 0.0;

                for (s_list) |S_val| {
                    const n_warm: usize = 1;
                    const n_it: usize = 5;
                    var times: [n_it]i128 = undefined;
                    var best_ns: i128 = std.math.maxInt(i128);
                    const total_runs = n_warm + n_it;

                    for (0..total_runs) |ri| {
                        const t_start = decode.nowNs();
                        if (S_val == 1) {
                            const at1 = abi.Hix2PrefillAttnArgs{
                                .q_raw_va = q_raw_s.va,
                                .q_scale_va = qs_s.va,
                                .rel_raw_va = rel_raw_s.va,
                                .rel_scale_va = rs_s.va,
                                .rel_proj_t_va = rp_s.va,
                                .sinks_va = sinks_s.va,
                                .gate_raw_va = gate_raw_s.va,
                                .kv_pool_va = pool_s.va,
                                .block_table_va = bt_s.va,
                                .out_va = out_1p_s.va,
                                .m_tokens = Mu,
                                .seq_pos_start = pos_start,
                                .num_heads = nh,
                                .num_kv_heads = nkv,
                                .head_dim = D,
                                .d_rel = cfg.d_rel,
                                .rel_extent = cfg.rel_extent,
                                .window = 0,
                                .kv_mode = @backingInt(mode),
                                .block_size = PagerMod.BLOCK_SIZE,
                                .qk_clip = cfg.qk_l2_clip_threshold,
                                .rel_clip = cfg.rel_l2_clip_threshold,
                                .log_alpha = cfg.log_scaling_alpha,
                                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                                .out_stride = q_ch,
                                .pad = 0,
                            };
                            const ak = if (mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
                            try device.submitKernel(q, ak, .{ q_tiles, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at1), sig);
                        } else {
                            const tps: u32 = (t1 + S_val - 1) / S_val;
                            const sp_a = abi.Hix2PrefillAttnSplitArgs{
                                .q_raw_va = q_raw_s.va,
                                .q_scale_va = qs_s.va,
                                .rel_raw_va = rel_raw_s.va,
                                .rel_scale_va = rs_s.va,
                                .rel_proj_t_va = rp_s.va,
                                .sinks_va = sinks_s.va,
                                .gate_raw_va = gate_raw_s.va,
                                .kv_pool_va = pool_s.va,
                                .block_table_va = bt_s.va,
                                .out_va = out_sp_s.va,
                                .split_o_va = split_o_s.va,
                                .split_m_va = split_m_s.va,
                                .split_l_va = split_l_s.va,
                                .m_tokens = Mu,
                                .seq_pos_start = pos_start,
                                .num_heads = nh,
                                .num_kv_heads = nkv,
                                .head_dim = D,
                                .d_rel = cfg.d_rel,
                                .rel_extent = cfg.rel_extent,
                                .window = 0,
                                .kv_mode = @backingInt(mode),
                                .block_size = PagerMod.BLOCK_SIZE,
                                .qk_clip = cfg.qk_l2_clip_threshold,
                                .rel_clip = cfg.rel_l2_clip_threshold,
                                .log_alpha = cfg.log_scaling_alpha,
                                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                                .out_stride = q_ch,
                                .num_splits = S_val,
                                .tiles_per_split = tps,
                                .pad = 0,
                            };
                            const sk = if (mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
                            try device.submitKernel(q, sk, .{ q_tiles, nkv, S_val }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_a), null);
                            const cb_a = abi.Hix2PrefillAttnCombineArgs{
                                .split_o_va = split_o_s.va,
                                .split_m_va = split_m_s.va,
                                .split_l_va = split_l_s.va,
                                .sinks_va = sinks_s.va,
                                .gate_raw_va = gate_raw_s.va,
                                .out_va = out_sp_s.va,
                                .m_tokens = Mu,
                                .num_heads = nh,
                                .head_dim = D,
                                .num_splits = S_val,
                                .out_stride = q_ch,
                                .pad = 0,
                            };
                            try device.submitKernel(q, k.attn_l3_combine, .{ Mu, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_a), sig);
                        }
                        try device.waitSignal(q, sig, 10_000_000_000);
                        const dt = decode.nowNs() - t_start;
                        if (ri >= n_warm) {
                            const idx_it = ri - n_warm;
                            times[idx_it] = dt;
                            if (dt < best_ns) best_ns = dt;
                        }
                    }

                    std.mem.sort(i128, &times, {}, std.sort.asc(i128));
                    const min_ms = @as(f64, @floatFromInt(best_ns)) / 1.0e6;
                    const p50_ms = @as(f64, @floatFromInt(times[n_it / 2])) / 1.0e6;
                    if (S_val == 1) base_p50_ms = p50_ms;
                    const tflops = flops / (p50_ms * 1.0e9);
                    const speedup = base_p50_ms / p50_ms;
                    try out.print("[ATTN_L3_BENCH] mode={s} M={d} L={d} splits={d} min_ms={d:.3} p50_ms={d:.3} tflops={d:.2} speedup={d:.2}x\n", .{
                        @tagName(mode), M_val, L_val, S_val, min_ms, p50_ms, tflops, speedup,
                    });
                    try out.flush();
                }
            }
        }
    }
}
