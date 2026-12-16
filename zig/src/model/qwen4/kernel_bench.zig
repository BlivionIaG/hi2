//! Standalone single-kernel microbench suite for Qwen3.8-Flash-Next (TP=4 per-GPU shapes).
//! Usage: `hix2 bench qwen4-kernels --arch gfx1030 --gpus <0[,1,2,3]> [--iters 30]`
const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const qwen4_test = @import("test_ops.zig");
const prefill_heuristics = @import("../prefill_heuristics.zig");
const p2p_tp = @import("../../sched/p2p_tp.zig");
const dense_gemm = @import("../dense_gemm.zig");
const pack_qwen4 = @import("pack.zig");
const pack_qwen4_test = @import("pack_test.zig");
const types = @import("types.zig");
const ngram = @import("ngram.zig");
const megakernel = @import("megakernel.zig");
const forward = @import("forward.zig");
const Qwen4Engine = @import("engine.zig").Qwen4Engine;

const nowNs = util.common.nowNs;
const xs32 = util.common.xs32;

const FlashNextTp4 = struct {
    const h: u32 = 2560;
    const hc: u32 = 4;
    const r_hc: u32 = 320;
    const hch: u32 = hc * h; // 10240
    const m_prefill: u32 = 4096;
    const m_c4: u32 = 20;
    const m_decode: u32 = 6;
    const hi2_non_soa_n: u32 = 1280;
    const hi2_blk_k: u32 = 128;

    // GDN
    const gdn_hk: u32 = 4;
    const gdn_hv: u32 = 12;
    const gdn_d: u32 = 128;
    const gdn_k_dim: u32 = gdn_hk * gdn_d; // 512
    const gdn_v_dim: u32 = gdn_hv * gdn_d; // 1536
    const gdn_qkv_c: u32 = 2 * gdn_k_dim + gdn_v_dim; // 2560
    const gdn_chunk_bt: u32 = 32;
    const gdn_scan_y: u32 = 12;

    // QSA Sparse Prefill
    const qsa_hq: u32 = 6;
    const qsa_hkv: u32 = 1;
    const qsa_d: u32 = 256;
    const qsa_seq_total: u32 = 32768;
    const qsa_max_sel: u32 = 2048;
    const qsa_blk_sz: u32 = KvPagerMod.BLOCK_SIZE; // 16
    const qsa_compress_ratio: u32 = 4;

    // P2P
    const p2p_ar_prefill_elems: usize = @as(usize, m_prefill) * h; // 10,485,760 (20.97 MB)
    const p2p_ar_decode_elems: usize = @as(usize, m_decode) * h; // 15,360 (30.72 KB)
    const p2p_ag_rows: usize = m_prefill;
    const p2p_ag_cols_small: usize = 80; // 640 KB/rank
    const p2p_ag_cols_large: usize = 640; // 5.24 MB/rank
};

const BenchKernels = struct {
    fwht_quant_i8: hal.KernelDesc,
    v6_gemm_bm64_bn128_plain8: hal.KernelDesc,
    v6_gemm_bm64_bn128: hal.KernelDesc,
    v6_gemm_bm32_bn128: hal.KernelDesc,
    v6_gemm_bm16: hal.KernelDesc,
    v6_gemv_m6: hal.KernelDesc,
    v6_unrot_out_128_moe: hal.KernelDesc,
    moe_sort_hist: hal.KernelDesc,
    moe_sort_scatter: hal.KernelDesc,
    moe_unrot_swiglu_fwht_v6_i8: hal.KernelDesc,
    moe_combine_ep: hal.KernelDesc,
    moe_unrot_combine_ep: hal.KernelDesc,
    hc_up_gate_mix_64x64: hal.KernelDesc,
    hc_quant_rows_i8: hal.KernelDesc,
    hc_up_gate_mix_64x64_i8: hal.KernelDesc,
    hc_up_gate_mix_64x128_i8: hal.KernelDesc,
    hc_up_gate_mix_64x128_i8_shat8: hal.KernelDesc,
    hc_down_silu_inj: hal.KernelDesc,
    hc_up_gate_mix: hal.KernelDesc,
    hc_combine_norm: hal.KernelDesc,
    hc_combine_norm_quant_inj: hal.KernelDesc,
    hc_silu_div: hal.KernelDesc,
    hc_inj: hal.KernelDesc,
    hc_down_silu_inj_64x64_i8: hal.KernelDesc,
    hc_down_silu_inj_64x32_i8: hal.KernelDesc,
    hc_down_silu_inj_64x64_4w_i8: hal.KernelDesc,
    hc_down_silu_inj_32x64_i8: hal.KernelDesc,
    hc_down_silu_inj_64x128_i8: hal.KernelDesc,
    hc_down_splitk_64x64_i8: hal.KernelDesc,
    hc_down_splitk_64x80_i8: hal.KernelDesc,
    hc_down_splitk_64x128_i8: hal.KernelDesc,
    hc_down_splitk_reduce_f16: hal.KernelDesc,
    hc_inj_i8: hal.KernelDesc,
    copy_bytes_u32: hal.KernelDesc,
    dense_gemm: dense_gemm.Kernels,
    gdn_recurrence: hal.KernelDesc,
    gdn_chunk_prep_32: hal.KernelDesc,
    gdn_chunk_scan_32: hal.KernelDesc,
    qsa_attn_prefill_bm16: hal.KernelDesc,
    qsa_attn_prefill_bm16_p1: hal.KernelDesc,
    qsa_attn_prefill_bm16_p1_split: hal.KernelDesc,
    qsa_attn_reduce: hal.KernelDesc,
    qsa_idx_score_gemm: hal.KernelDesc,
    qsa_idx_topk_select: hal.KernelDesc,
    mtp_dense_w8a16: hal.KernelDesc,
    mtp_dense_gate_up_swiglu_w8a16: hal.KernelDesc,
    mtp_embed_gemma_norm: hal.KernelDesc,
    mtp_gemma_rmsnorm: hal.KernelDesc,
    embed_int8: hal.KernelDesc,
    mtp_moe_gate_up_w8a16: hal.KernelDesc,
    mtp_moe_down_w8a16: hal.KernelDesc,
    moe_combine: hal.KernelDesc,
    mtp_q4_lm_argmax_part: hal.KernelDesc,
    mtp_swiglu: hal.KernelDesc,
    qsa_idx_topk: hal.KernelDesc,

    fn load(allocator: std.mem.Allocator, io: std.Io, device: hal.DeviceHAL, hsaco_dir: []const u8) !BenchKernels {
        const v5_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v5.hsaco");
        const v6_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "hi2_v6.hsaco");
        const hc_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_hc.hsaco");
        const gdn_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_gdn.hsaco");
        const qsa_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_qsa.hsaco");
        const dgemm_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "dense_gemm.hsaco");
        const moe_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_moe.hsaco");
        const mtp_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "qwen4_mtp.hsaco");
        const common_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "common_ops.hsaco");
        return .{
            .fwht_quant_i8 = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8"),
            .v6_gemm_bm64_bn128_plain8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_plain8"),
            .v6_gemm_bm64_bn128 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128"),
            .v6_gemm_bm32_bn128 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm32_bn128"),
            .v6_gemm_bm16 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm16"),
            .v6_gemv_m6 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m6"),
            .v6_unrot_out_128_moe = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128_moe"),
            .moe_sort_hist = try device.getKernel(moe_mod, "hix2_qwen4_moe_sort_hist"),
            .moe_sort_scatter = try device.getKernel(moe_mod, "hix2_qwen4_moe_sort_scatter"),
            .moe_unrot_swiglu_fwht_v6_i8 = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_swiglu_fwht_v6_i8"),
            .moe_combine_ep = try device.getKernel(moe_mod, "hix2_qwen4_moe_combine_ep_f16"),
            .moe_unrot_combine_ep = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_combine_ep_f16"),
            .hc_up_gate_mix_64x64 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x64_f16"),
            .hc_quant_rows_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_quant_rows_i8"),
            .hc_up_gate_mix_64x64_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x64_i8"),
            .hc_up_gate_mix_64x128_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x128_i8"),
            .hc_up_gate_mix_64x128_i8_shat8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x128_i8_shat8"),
            .hc_down_silu_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_f16"),
            .hc_up_gate_mix = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_f16"),
            .hc_combine_norm = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_norm_f16"),
            .hc_combine_norm_quant_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_norm_quant_inj_f16"),
            .hc_silu_div = try device.getKernel(hc_mod, "hix2_qwen4_hc_silu_div_f16"),
            .hc_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_inj_f16"),
            .hc_down_silu_inj_64x64_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_64x64_i8"),
            .hc_down_silu_inj_64x32_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_64x32_i8"),
            .hc_down_silu_inj_64x64_4w_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_64x64_4w_i8"),
            .hc_down_silu_inj_32x64_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_32x64_i8"),
            .hc_down_silu_inj_64x128_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_64x128_i8"),
            .hc_down_splitk_64x64_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_64x64_i8"),
            .hc_down_splitk_64x80_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_64x80_i8"),
            .hc_down_splitk_64x128_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_64x128_i8"),
            .hc_down_splitk_reduce_f16 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_reduce_f16"),
            .hc_inj_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_inj_i8"),
            .copy_bytes_u32 = try device.getKernel(common_mod, "hix2_copy_bytes_u32"),
            .dense_gemm = try dense_gemm.Kernels.load(device, dgemm_mod),
            .gdn_recurrence = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_f32"),
            .gdn_chunk_prep_32 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_prep_32_f32"),
            .gdn_chunk_scan_32 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_scan_32_f32"),
            .qsa_attn_prefill_bm16 = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_f16"),
            .qsa_attn_prefill_bm16_p1 = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_p1_f16"),
            .qsa_attn_prefill_bm16_p1_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_p1_split_f16"),
            .qsa_attn_reduce = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_reduce_f16"),
            .qsa_idx_score_gemm = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_score_gemm"),
            .qsa_idx_topk_select = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_topk_select"),
            .mtp_dense_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_dense_w8a16"),
            .mtp_dense_gate_up_swiglu_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_dense_gate_up_swiglu_w8a16"),
            .mtp_embed_gemma_norm = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_embed_gemma_norm_f16"),
            .mtp_gemma_rmsnorm = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_gemma_rmsnorm_f16"),
            .embed_int8 = try device.getKernel(moe_mod, "hix2_qwen4_embed_int8_f16"),
            .mtp_moe_gate_up_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16"),
            .mtp_moe_down_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_down_w8a16"),
            .moe_combine = try device.getKernel(moe_mod, "hix2_qwen4_moe_combine_f16"),
            .mtp_q4_lm_argmax_part = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_q4_lm_argmax_part"),
            .mtp_swiglu = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_swiglu_f16"),
            .qsa_idx_topk = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_topk"),
        };
    }
};

const BenchStats = struct {
    avg_us: f64,
    best_us: f64,
    wall_avg_us: f64,
    has_gpu_ts: bool,
    sub0_avg_us: f64 = 0.0,
    sub1_avg_us: f64 = 0.0,
};

const SignalPool = struct {
    device: hal.DeviceHAL,
    sigs: []hal.Signal,

    fn init(allocator: std.mem.Allocator, device: hal.DeviceHAL, count: usize) !SignalPool {
        const sigs = try allocator.alloc(hal.Signal, count);
        errdefer allocator.free(sigs);
        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |i| device.freeSignal(0, sigs[i]);
        }
        for (0..count) |i| {
            sigs[i] = try device.allocSignal(0);
            allocated += 1;
        }
        return .{ .device = device, .sigs = sigs };
    }

    fn deinit(self: *SignalPool, allocator: std.mem.Allocator) void {
        for (self.sigs) |s| self.device.freeSignal(0, s);
        allocator.free(self.sigs);
    }
};

const KernelDispatch = struct {
    kern: hal.KernelDesc,
    grid: [3]u32,
    block: [3]u32,
    args_bytes: []const u8,
};

fn batchDispatchOpts(is_last: bool) hal.DispatchOpts {
    return .{
        .barrier = true,
        .release = if (is_last) .system else .agent,
        .suppress_doorbell = !is_last,
        .flush_doorbell = is_last,
    };
}

fn ticksToUs(ticks: u64, sys_freq: u64) f64 {
    return @as(f64, @floatFromInt(ticks)) * 1.0e6 / @as(f64, @floatFromInt(sys_freq));
}

fn benchKernelList(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    warmup_sig: *hal.Signal,
    pool: *SignalPool,
    sys_freq: u64,
    iters: u32,
    dispatches: []const KernelDispatch,
) !BenchStats {
    std.debug.assert(dispatches.len >= 1 and dispatches.len <= 3);
    const warmup_iters: u32 = 3;
    for (0..warmup_iters) |wi| {
        const is_last_w = (wi + 1 == warmup_iters);
        for (dispatches, 0..) |d, di| {
            const s: ?*hal.Signal = if (is_last_w and di + 1 == dispatches.len) warmup_sig else null;
            try device.submitKernelEx(q, d.kern, d.grid, d.block, 0, d.args_bytes, s, .{ .barrier = true, .flush_doorbell = s != null });
        }
    }
    try device.waitSignal(q, warmup_sig, 30_000_000_000);

    const k_cnt = dispatches.len;
    const per_iter_ts = (@as(usize, iters) * k_cnt <= pool.sigs.len);

    const wall_t0 = nowNs();
    var wait_sig: *hal.Signal = undefined;
    for (0..iters) |it| {
        const is_last_iter = (it + 1 == iters);
        for (dispatches, 0..) |d, di| {
            const is_last_pkt = is_last_iter and (di + 1 == k_cnt);
            const s: ?*hal.Signal = if (per_iter_ts)
                &pool.sigs[it * k_cnt + di]
            else if (it == 0 and di == 0)
                &pool.sigs[0]
            else if (is_last_pkt)
                &pool.sigs[1]
            else
                null;
            if (is_last_pkt) wait_sig = s.?;
            try device.submitKernelEx(q, d.kern, d.grid, d.block, 0, d.args_bytes, s, batchDispatchOpts(is_last_pkt));
        }
    }
    try device.waitSignal(q, wait_sig, 60_000_000_000);
    const wall_t1 = nowNs();
    const wall_avg_us = @as(f64, @floatFromInt(wall_t1 - wall_t0)) / (1000.0 * @as(f64, @floatFromInt(iters)));

    if (per_iter_ts) {
        var gpu_sum_us: f64 = 0.0;
        var gpu_best_us: f64 = std.math.inf(f64);
        var sub0_sum_us: f64 = 0.0;
        var sub1_sum_us: f64 = 0.0;
        var valid_cnt: usize = 0;
        for (0..iters) |it| {
            const ts0 = device.readSignalTs(&pool.sigs[it * k_cnt]);
            const ts1 = if (k_cnt == 2) device.readSignalTs(&pool.sigs[it * k_cnt + 1]) else ts0;
            if (ts0.start_ts != 0 and ts1.end_ts > ts0.start_ts) {
                const us = ticksToUs(ts1.end_ts - ts0.start_ts, sys_freq);
                gpu_sum_us += us;
                gpu_best_us = @min(gpu_best_us, us);
                if (k_cnt == 2) {
                    if (ts0.end_ts > ts0.start_ts) sub0_sum_us += ticksToUs(ts0.end_ts - ts0.start_ts, sys_freq);
                    if (ts1.end_ts > ts1.start_ts) sub1_sum_us += ticksToUs(ts1.end_ts - ts1.start_ts, sys_freq);
                }
                valid_cnt += 1;
            }
        }
        if (valid_cnt == iters) {
            const fn_iters: f64 = @floatFromInt(iters);
            return .{
                .avg_us = gpu_sum_us / fn_iters,
                .best_us = gpu_best_us,
                .wall_avg_us = wall_avg_us,
                .has_gpu_ts = true,
                .sub0_avg_us = sub0_sum_us / fn_iters,
                .sub1_avg_us = sub1_sum_us / fn_iters,
            };
        }
    } else if (pool.sigs.len >= 2) {
        const ts0 = device.readSignalTs(&pool.sigs[0]);
        const ts1 = device.readSignalTs(&pool.sigs[1]);
        if (ts0.start_ts != 0 and ts1.end_ts > ts0.start_ts) {
            const gpu_avg_us = ticksToUs(ts1.end_ts - ts0.start_ts, sys_freq) / @as(f64, @floatFromInt(iters));
            return .{
                .avg_us = gpu_avg_us,
                .best_us = gpu_avg_us,
                .wall_avg_us = wall_avg_us,
                .has_gpu_ts = true,
            };
        }
    }
    return .{
        .avg_us = wall_avg_us,
        .best_us = wall_avg_us,
        .wall_avg_us = wall_avg_us,
        .has_gpu_ts = false,
    };
}

const SynthHi2V6Matrix = struct {
    blob: []align(64) u8,
    weight_scale_bytes: usize,
    is_soa: bool,

    fn deinit(self: *SynthHi2V6Matrix, allocator: std.mem.Allocator) void {
        allocator.free(self.blob);
    }
};

fn buildSynthHi2V6BlobEx(
    allocator: std.mem.Allocator,
    num_slices: u32,
    r_slice: u32,
    k_cols: u32,
    cid_pattern: []const u8,
    blk_k: u32,
    rot_out: u16,
    seed: u32,
) !SynthHi2V6Matrix {
    var rng = seed;
    const n_rt: usize = r_slice / hi2_v6.TILE_H_V6;
    const n_kt: usize = k_cols / hi2_v6.TILE_W_V6;
    const n_tiles: usize = @as(usize, num_slices) * n_rt * n_kt;

    const tile_cid = try allocator.alloc(u8, n_tiles);
    defer allocator.free(tile_cid);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    defer allocator.free(tile_off);

    var cur_w: u32 = 0;
    for (0..n_tiles) |ti| {
        const cid = cid_pattern[ti % cid_pattern.len];
        const spec = try hi2_v6.codeSpec(cid);
        tile_cid[ti] = cid;
        tile_off[ti] = cur_w;
        cur_w += spec.n_words;
    }
    tile_off[n_tiles] = cur_w;

    const codes = try allocator.alloc(u32, cur_w);
    defer allocator.free(codes);
    for (codes) |*w| {
        // Mask each byte to [-127, 127] style range for plain8 while still valid for all u24 codecs.
        w.* = xs32(&rng) & 0x7F7F_7F7F;
    }

    const total_rows: usize = @as(usize, num_slices) * r_slice;
    const row_scale = try allocator.alloc(f32, total_rows);
    defer allocator.free(row_scale);
    for (row_scale, 0..) |*rs, ri| {
        const mag = @as(f32, @floatFromInt((xs32(&rng) % 70) + 15)) * 0.0005;
        rs.* = if ((ri & 1) == 1) -mag else mag;
    }

    const n_blk = k_cols / blk_k;
    const blk_scale = try allocator.alloc(u16, total_rows * n_blk);
    defer allocator.free(blk_scale);
    for (blk_scale) |*v| {
        const fv: f16 = @floatCast(0.35 + 0.15 * @as(f64, @floatFromInt(xs32(&rng) % 9)));
        v.* = @bitCast(fv);
    }

    const blob = try hi2_v6.buildHi2V6Blob(allocator, .{
        .num_slices = num_slices,
        .r_slice = r_slice,
        .k_pad = k_cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .cb3_a = null,
        .cb3_b = null,
        .rot_in = 128,
        .rot_out = rot_out,
        .outer_svh = true,
        .col_seed = hi2_v6.SEED_COL,
        .row_seed = hi2_v6.SEED_ROW_V6,
        .col_off = 0,
        .row_off = 0,
        .blk_scale = blk_scale,
        .blk_k = blk_k,
    });
    const hdr = try hi2_v6.parseBlobHeader(blob);
    const is_soa = (hdr.flags & hi2_v6.BLOB_FLAG_SOA) != 0;
    const meta_bytes: usize = if (is_soa) 0 else (n_tiles + 1) * @sizeOf(u32) + n_tiles * @sizeOf(u8);
    const weight_scale_bytes = codes.len * @sizeOf(u32) + row_scale.len * @sizeOf(f32) + blk_scale.len * @sizeOf(u16) + meta_bytes;
    return .{
        .blob = blob,
        .weight_scale_bytes = weight_scale_bytes,
        .is_soa = is_soa,
    };
}

const Moe39BlobKey = struct {
    layer: u32,
    is_w13: bool,
};

const Moe39BlobCfg = struct {
    num_slices: u32,
    r_slice: u32,
    k_cols: u32,
    blk_k: u32,
    rot_out: u16,
    seed: u32,
    majority_cid: u8,
    minority_cid: u8,
};

fn moe39BlobKey(name: []const u8) ?Moe39BlobKey {
    if (name.len < 4 or name[0] != 'L' or name[1] < '0' or name[1] > '9' or name[2] != '.') return null;
    const layer: u32 = @intCast(name[1] - '0');
    if (layer >= 4) return null;
    if (std.mem.eql(u8, name[3..], "moe.w13.hi2v6blob")) return .{ .layer = layer, .is_w13 = true };
    if (std.mem.eql(u8, name[3..], "moe.w2.hi2v6blob")) return .{ .layer = layer, .is_w13 = false };
    return null;
}

fn moe39BlobCfg(key: Moe39BlobKey, n_exp: u32, inter: u32, H: u32) Moe39BlobCfg {
    const seed: u32 = 0x3900_0000 + (key.layer << 8) + (if (key.is_w13) @as(u32, 0) else @as(u32, 0x80));
    if (key.is_w13) {
        return .{
            .num_slices = n_exp,
            .r_slice = 2 * inter,
            .k_cols = H,
            .blk_k = 128,
            .rot_out = 1,
            .seed = seed,
            .majority_cid = 20,
            .minority_cid = 18,
        };
    }
    return .{
        .num_slices = n_exp,
        .r_slice = H,
        .k_cols = inter,
        .blk_k = 128,
        .rot_out = 128,
        .seed = seed,
        .majority_cid = 18,
        .minority_cid = 20,
    };
}

// Real Flash-Next 3.9bpw chunks are uniform within each 32-tile wave: mostly cid 20 for
// gate_up and cid 18 for down. Use a deterministic ~6/7-majority per-wave pattern so the
// non-SoA blobs exercise both uniform waves and mixed {18,20} waves while staying decodable
// by the non-SoA-only verify_moe kernel.
fn synthChunkCid(rt: u32, kt: u32, seed: u32, majority_cid: u8, minority_cid: u8) u8 {
    const chunk: u32 = kt >> 5;
    const h = (rt *% 2654435761) ^ (chunk *% 40503) ^ seed;
    return if ((h % 7) == 6) minority_cid else majority_cid;
}

fn synthChunkBlobLayoutBytes(
    allocator: std.mem.Allocator,
    num_slices: u32,
    r_slice: u32,
    k_cols: u32,
    blk_k: u32,
    seed: u32,
    majority_cid: u8,
    minority_cid: u8,
) !u64 {
    const n_rt: usize = r_slice / hi2_v6.TILE_H_V6;
    const n_kt: usize = k_cols / hi2_v6.TILE_W_V6;
    const n_tiles: usize = @as(usize, num_slices) * n_rt * n_kt;
    const tile_cid = try allocator.alloc(u8, n_tiles);
    defer allocator.free(tile_cid);
    var total_words: usize = 0;
    for (0..n_tiles) |ti| {
        const rt: u32 = @intCast(ti / n_kt);
        const kt: u32 = @intCast(ti % n_kt);
        const cid = synthChunkCid(rt, kt, seed, majority_cid, minority_cid);
        const spec = try hi2_v6.codeSpec(cid);
        tile_cid[ti] = cid;
        total_words += @as(usize, spec.n_words);
    }
    const layout = try hi2_v6.computeV6BlobLayout(num_slices, r_slice, k_cols, tile_cid, total_words, false, blk_k);
    return @intCast(layout.total_bytes);
}

fn buildSynthHi2V6ChunkBlob(
    allocator: std.mem.Allocator,
    num_slices: u32,
    r_slice: u32,
    k_cols: u32,
    blk_k: u32,
    rot_out: u16,
    seed: u32,
    majority_cid: u8,
    minority_cid: u8,
) !SynthHi2V6Matrix {
    var rng = seed;
    const n_rt: usize = r_slice / hi2_v6.TILE_H_V6;
    const n_kt: usize = k_cols / hi2_v6.TILE_W_V6;
    const n_tiles: usize = @as(usize, num_slices) * n_rt * n_kt;
    const tile_cid = try allocator.alloc(u8, n_tiles);
    defer allocator.free(tile_cid);
    const tile_off = try allocator.alloc(u32, n_tiles + 1);
    defer allocator.free(tile_off);
    var cur_w: u32 = 0;
    for (0..n_tiles) |ti| {
        const rt: u32 = @intCast(ti / n_kt);
        const kt: u32 = @intCast(ti % n_kt);
        const cid = synthChunkCid(rt, kt, seed, majority_cid, minority_cid);
        const spec = try hi2_v6.codeSpec(cid);
        tile_cid[ti] = cid;
        tile_off[ti] = cur_w;
        cur_w += spec.n_words;
    }
    tile_off[n_tiles] = cur_w;

    const codes = try allocator.alloc(u32, cur_w);
    defer allocator.free(codes);
    for (codes) |*w| {
        w.* = xs32(&rng) & 0x7F7F_7F7F;
    }

    const total_rows: usize = @as(usize, num_slices) * r_slice;
    const row_scale = try allocator.alloc(f32, total_rows);
    defer allocator.free(row_scale);
    for (row_scale, 0..) |*rs, ri| {
        const mag: f32 = @floatCast(0.0004 + 0.0001 * @as(f64, @floatFromInt(ri % 9)));
        rs.* = if ((ri & 1) == 0) mag else -mag;
    }

    const n_blk = k_cols / blk_k;
    const blk_scale = try allocator.alloc(u16, total_rows * n_blk);
    defer allocator.free(blk_scale);
    for (blk_scale) |*v| {
        const fv: f16 = @floatCast(0.35 + 0.15 * @as(f64, @floatFromInt(xs32(&rng) % 9)));
        v.* = @bitCast(fv);
    }

    const blob = try hi2_v6.buildHi2V6Blob(allocator, .{
        .num_slices = num_slices,
        .r_slice = r_slice,
        .k_pad = k_cols,
        .codes = codes,
        .tile_off = tile_off,
        .tile_code_id = tile_cid,
        .row_scale = row_scale,
        .cb3_a = null,
        .cb3_b = null,
        .rot_in = 128,
        .rot_out = rot_out,
        .outer_svh = true,
        .col_seed = hi2_v6.SEED_COL,
        .row_seed = hi2_v6.SEED_ROW_V6,
        .col_off = 0,
        .row_off = 0,
        .blk_scale = blk_scale,
        .blk_k = blk_k,
    });
    const hdr = try hi2_v6.parseBlobHeader(blob);
    const is_soa = (hdr.flags & hi2_v6.BLOB_FLAG_SOA) != 0;
    const meta_bytes: usize = if (is_soa) 0 else (n_tiles + 1) * @sizeOf(u32) + n_tiles * @sizeOf(u8);
    const weight_scale_bytes = codes.len * @sizeOf(u32) + row_scale.len * @sizeOf(f32) + blk_scale.len * @sizeOf(u16) + meta_bytes;
    return .{
        .blob = blob,
        .weight_scale_bytes = weight_scale_bytes,
        .is_soa = is_soa,
    };
}

fn writeMoe39bpwPack(
    allocator: std.mem.Allocator,
    src_pack_path: []const u8,
    dst_pack_path: []const u8,
    n_exp: u32,
    inter: u32,
    H: u32,
) !void {
    var src = try hix2pack.Hix2PackStream.open(allocator, src_pack_path, false, false);
    defer src.deinit();

    var blob_sizes: [8]u64 = @splat(0);
    for (0..4) |li| {
        const l: u32 = @intCast(li);
        const c13 = moe39BlobCfg(.{ .layer = l, .is_w13 = true }, n_exp, inter, H);
        blob_sizes[li * 2] = try synthChunkBlobLayoutBytes(allocator, c13.num_slices, c13.r_slice, c13.k_cols, c13.blk_k, c13.seed, c13.majority_cid, c13.minority_cid);
        const c2 = moe39BlobCfg(.{ .layer = l, .is_w13 = false }, n_exp, inter, H);
        blob_sizes[li * 2 + 1] = try synthChunkBlobLayoutBytes(allocator, c2.num_slices, c2.r_slice, c2.k_cols, c2.blk_k, c2.seed, c2.majority_cid, c2.minority_cid);
    }

    const plan = try allocator.alloc(hix2pack.PackPlanItem, src.entries.len);
    defer allocator.free(plan);
    var rep_shapes: [8][1]usize = undefined;
    for (src.entries, 0..) |*e, ei| {
        if (moe39BlobKey(e.name)) |key| {
            const bi: usize = @as(usize, key.layer) * 2 + (if (key.is_w13) @as(usize, 0) else @as(usize, 1));
            const nb: usize = @intCast(blob_sizes[bi]);
            rep_shapes[bi][0] = nb;
            plan[ei] = .{ .name = e.name, .dtype = e.dtype, .shape = rep_shapes[bi][0..1], .byte_len = @intCast(nb) };
        } else {
            plan[ei] = .{ .name = e.name, .dtype = e.dtype, .shape = e.shapeSlice(), .byte_len = e.byte_len };
        }
    }

    const dst_z = try allocator.allocSentinel(u8, dst_pack_path.len, 0);
    defer allocator.free(dst_z);
    @memcpy(dst_z, dst_pack_path);
    var sw = try hix2pack.PackStreamWriter.beginExclusive(allocator, dst_pack_path, src.header.meta, plan);
    var finished = false;
    errdefer if (!finished) {
        _ = linux.unlink(dst_z.ptr);
    };
    defer sw.deinit();

    for (src.entries) |*e| {
        if (moe39BlobKey(e.name)) |key| {
            const cfg = moe39BlobCfg(key, n_exp, inter, H);
            var mat = try buildSynthHi2V6ChunkBlob(allocator, cfg.num_slices, cfg.r_slice, cfg.k_cols, cfg.blk_k, cfg.rot_out, cfg.seed, cfg.majority_cid, cfg.minority_cid);
            defer mat.deinit(allocator);
            try sw.writeNextEntry(e.name, mat.blob);
        } else {
            const raw = try src.readEntryAlloc(allocator, e.name);
            defer allocator.free(raw);
            try sw.writeNextEntry(e.name, raw);
        }
    }
    _ = try sw.finish();
    finished = true;
}

fn buildSynthHi2V6Matrix(
    allocator: std.mem.Allocator,
    r_total: u32,
    k_cols: u32,
    cid_pattern: []const u8,
    blk_k: u32,
    seed: u32,
) !SynthHi2V6Matrix {
    return buildSynthHi2V6BlobEx(allocator, 1, r_total, k_cols, cid_pattern, blk_k, 1, seed);
}

fn benchHi2Group(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    pool: *SignalPool,
    sys_freq: u64,
    bk: *const BenchKernels,
    arena: *arena_mod.VramArena,
    iters_heavy: u32,
    iters_light: u32,
    out: *std.Io.Writer,
) !void {
    try out.print("\n--- [1/5] HI2 v6.1 Kernels (blk_k=128) ---\n", .{});
    const is_rdna3 = device.gfxTarget(0) >= 110000;
    const mixed_cids = [_]u8{ 20, 18, 20, 18 };
    const plain8_cids = [_]u8{hi2_v6.PLAIN8_CODE_ID};

    const Case = struct {
        label: []const u8,
        m: u32,
        n: u32,
        k: u32,
        cids: []const u8,
        chunk_maj: u8 = 0,
        chunk_min: u8 = 0,
        kind: enum { bm64_bn128_plain8, bm64_bn128, bm16, gemv_m6 },
        iters: u32,
    };
    const cases = [_]Case{
        .{ .label = "hi2v6_bm64_bn128_plain8", .m = FlashNextTp4.m_prefill, .n = FlashNextTp4.h, .k = FlashNextTp4.h, .cids = &plain8_cids, .kind = .bm64_bn128_plain8, .iters = iters_heavy },
        .{ .label = "hi2v6_bm64_bn128_non_soa", .m = FlashNextTp4.m_prefill, .n = FlashNextTp4.hi2_non_soa_n, .k = FlashNextTp4.h, .cids = &mixed_cids, .kind = .bm64_bn128, .iters = iters_heavy },
        .{ .label = "hi2v6_bm64_bn128_cid20", .m = FlashNextTp4.m_prefill, .n = FlashNextTp4.hi2_non_soa_n, .k = FlashNextTp4.h, .cids = &mixed_cids, .chunk_maj = 20, .chunk_min = 18, .kind = .bm64_bn128, .iters = iters_heavy },
        .{ .label = "hi2v6_bm64_bn128_cid18", .m = FlashNextTp4.m_prefill, .n = FlashNextTp4.hi2_non_soa_n, .k = FlashNextTp4.h, .cids = &mixed_cids, .chunk_maj = 18, .chunk_min = 20, .kind = .bm64_bn128, .iters = iters_heavy },
        .{ .label = "hi2v6_bm16_plain8", .m = FlashNextTp4.m_c4, .n = FlashNextTp4.h, .k = FlashNextTp4.h, .cids = &plain8_cids, .kind = .bm16, .iters = iters_light },
        .{ .label = "hi2v6_gemv_a8_m6_plain8", .m = FlashNextTp4.m_decode, .n = FlashNextTp4.h, .k = FlashNextTp4.h, .cids = &plain8_cids, .kind = .gemv_m6, .iters = iters_light },
        .{ .label = "hi2v6_gemv_a8_m6_non_soa", .m = FlashNextTp4.m_decode, .n = FlashNextTp4.hi2_non_soa_n, .k = FlashNextTp4.h, .cids = &mixed_cids, .kind = .gemv_m6, .iters = iters_light },
    };

    const saved = arena.mark();
    defer arena.reset(saved);

    for (cases, 0..) |c, ci| {
        arena.reset(saved);
        var synth = if (c.chunk_maj != 0)
            try buildSynthHi2V6ChunkBlob(allocator, 1, c.n, c.k, FlashNextTp4.hi2_blk_k, 1, 0xA100_0001 + @as(u32, @intCast(ci)), c.chunk_maj, c.chunk_min)
        else
            try buildSynthHi2V6Matrix(allocator, c.n, c.k, c.cids, FlashNextTp4.hi2_blk_k, 0xA100_0001 + @as(u32, @intCast(ci)));
        defer synth.deinit(allocator);

        const blob_dev = try arena.allocUpload(device, synth.blob, 256);
        var desc_host: [1]abi.Hix2Hi2V6Desc = undefined;
        try hi2_blob.fillV6DescsFromBlob(synth.blob, blob_dev.va, &desc_host);
        const desc_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(&desc_host), 128);

        const x_f16 = try allocator.alloc(u16, @as(usize, c.m) * c.k);
        defer allocator.free(x_f16);
        qwen4_test.fillDetF16(x_f16, 0xB200 + c.m + c.n, 0.02);

        const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
        const x_i8_dev = try arena.alloc(@as(usize, c.m) * c.k, 256);
        const x_sc_dev = try arena.alloc(@as(usize, c.m) * @sizeOf(f32), 128);
        const out_dev = try arena.alloc(@as(usize, c.m) * c.n * @sizeOf(u16), 256);

        const fq_args = abi.Hix2FwhtQuantI8Args{
            .x_va = x_dev.va,
            .inv_col_scale_va = 0,
            .experts_desc_va = 0,
            .router_ids_va = 0,
            .out_i8_va = x_i8_dev.va,
            .out_sc_va = x_sc_dev.va,
            .n_rows = c.m,
            .x_src_div = 1,
            .expert_mod = 1,
            .k_cols = c.k,
            .rot_in = 128,
            .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
            .gate_cap = 0.0,
            .up_cap = 0.0,
            .col_off = 0,
            .seed = hi2_v6.SEED_COL,
        };
        try device.submitKernel(q, bk.fwht_quant_i8, .{ c.m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const gemm_args = abi.Hix2V5GemmA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .sorted_ids_va = 0,
            .cta_info_va = 0,
            .num_ctas_va = 0,
            .descs_va = desc_dev.va,
            .out_va = out_dev.va,
            .pairs = c.m,
            .x_src_div = 1,
            .out_stride = c.n,
            .expert_mod = 1,
            .out_f32 = 0,
            .split_k = 1,
        };
        const gemv_args = abi.Hix2V5GemvA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .desc_va = desc_dev.va,
            .router_ids_va = 0,
            .out_va = out_dev.va,
            .m_tokens = c.m,
            .out_stride = c.n,
            .expert_mod = 1,
            .x_src_div = 1,
            .out_f32 = 0,
            .use_slc = 0,
        };

        const disp: KernelDispatch = switch (c.kind) {
            .bm64_bn128_plain8 => .{
                .kern = bk.v6_gemm_bm64_bn128_plain8,
                .grid = .{ (c.n + 127) / 128, (c.m + 63) / 64, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&gemm_args),
            },
            .bm64_bn128 => .{
                .kern = bk.v6_gemm_bm64_bn128,
                .grid = .{ (c.n + 127) / 128, (c.m + 63) / 64, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&gemm_args),
            },
            .bm16 => .{
                .kern = bk.v6_gemm_bm16,
                .grid = .{ (c.m + 15) / 16, (c.n + 63) / 64, 1 },
                .block = .{ if (is_rdna3) 128 else 64, 1, 1 },
                .args_bytes = std.mem.asBytes(&gemm_args),
            },
            .gemv_m6 => .{
                .kern = bk.v6_gemv_m6,
                .grid = .{ (c.n + 15) / 16, (c.m + 5) / 6, 1 },
                .block = .{ if (std.mem.eql(u8, c.label, "hi2v6_gemv_a8_m6_non_soa")) 256 else 128, 1, 1 },
                .args_bytes = std.mem.asBytes(&gemv_args),
            },
        };

        const st = try benchKernelList(device, q, sig, pool, sys_freq, c.iters, &.{disp});
        if (c.kind == .gemv_m6) {
            const gbps = @as(f64, @floatFromInt(synth.weight_scale_bytes)) / (st.avg_us * 1.0e3);
            const best_gbps = @as(f64, @floatFromInt(synth.weight_scale_bytes)) / (st.best_us * 1.0e3);
            try out.print("  {s:<28} M={d:4} N={d:4} K={d:4} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s (best {d:6.2} GB/s, w+sc={d:.2} MB)\n", .{
                c.label, c.m, c.n, c.k, c.iters, st.avg_us, st.best_us, st.wall_avg_us, gbps, best_gbps, @as(f64, @floatFromInt(synth.weight_scale_bytes)) / 1.0e6,
            });
        } else {
            const ops = 2.0 * @as(f64, @floatFromInt(c.m)) * @as(f64, @floatFromInt(c.n)) * @as(f64, @floatFromInt(c.k));
            const tops = ops / (st.avg_us * 1.0e6);
            const best_tops = ops / (st.best_us * 1.0e6);
            try out.print("  {s:<28} M={d:4} N={d:4} K={d:4} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} TOP/s (best {d:6.2} TOP/s)\n", .{
                c.label, c.m, c.n, c.k, c.iters, st.avg_us, st.best_us, st.wall_avg_us, tops, best_tops,
            });
        }
    }
}

fn checkF16SliceParity(ref_h: []const u16, got_h: []const u16) !f64 {
    var dsq: f64 = 0.0;
    var rsq: f64 = 0.0;
    for (ref_h, got_h) |rv, gv| {
        const rf: f64 = @floatCast(@as(f16, @bitCast(rv)));
        const gf: f64 = @floatCast(@as(f16, @bitCast(gv)));
        if (!std.math.isFinite(gf)) return error.VerificationFailed;
        const d = rf - gf;
        dsq += d * d;
        rsq += rf * rf;
    }
    return if (rsq > 0.0) @sqrt(dsq / rsq) else @sqrt(dsq);
}

fn checkF16MoeLocalParity(
    ref_h: []const u16,
    got_h: []const u16,
    rids: []const u32,
    ep_world: u32,
    ep_rank: u32,
    stride: usize,
    out: *std.Io.Writer,
    label: []const u8,
) !f64 {
    var dsq: f64 = 0.0;
    var rsq: f64 = 0.0;
    var max_abs: f64 = 0.0;
    var bad_remote: usize = 0;
    var bad_ref_nf: usize = 0;
    var bad_got_nf: usize = 0;
    var first_p: usize = 0;
    var first_c: usize = 0;
    var first_eid: u32 = 0;
    var first_rv: u16 = 0;
    var first_gv: u16 = 0;
    var have_first = false;
    for (rids, 0..) |eid, p| {
        const row_off = p * stride;
        const rrow = ref_h[row_off .. row_off + stride];
        const grow = got_h[row_off .. row_off + stride];
        if (ep_world > 1 and (eid % ep_world) != ep_rank) {
            for (grow, 0..) |gv, c| {
                if (gv != 0) {
                    if (!have_first) {
                        have_first = true;
                        first_p = p;
                        first_c = c;
                        first_eid = eid;
                        first_rv = rrow[c];
                        first_gv = gv;
                    }
                    bad_remote += 1;
                }
            }
            continue;
        }
        for (rrow, grow, 0..) |rv, gv, c| {
            const rf: f64 = @floatCast(@as(f16, @bitCast(rv)));
            const gf: f64 = @floatCast(@as(f16, @bitCast(gv)));
            if (!std.math.isFinite(rf) or !std.math.isFinite(gf)) {
                if (!have_first) {
                    have_first = true;
                    first_p = p;
                    first_c = c;
                    first_eid = eid;
                    first_rv = rv;
                    first_gv = gv;
                }
                if (!std.math.isFinite(rf)) bad_ref_nf += 1;
                if (!std.math.isFinite(gf)) bad_got_nf += 1;
                continue;
            }
            const d = rf - gf;
            if (@abs(d) > max_abs) {
                max_abs = @abs(d);
                if (!have_first) {
                    first_p = p;
                    first_c = c;
                    first_eid = eid;
                    first_rv = rv;
                    first_gv = gv;
                }
            }
            dsq += d * d;
            rsq += rf * rf;
        }
    }
    const rel = if (rsq > 0.0) @sqrt(dsq / rsq) else @sqrt(dsq);
    if (bad_remote > 0 or bad_ref_nf > 0 or bad_got_nf > 0 or rel >= 1.0e-4) {
        try out.print(
            "  [DIAG {s}] rel={e:.3} max_abs={e:.3} rsq={e:.3} bad_remote={d} bad_ref_nf={d} bad_got_nf={d} first=(p={d} c={d} eid={d} rv=0x{x:0>4} gv=0x{x:0>4})\n",
            .{ label, rel, max_abs, rsq, bad_remote, bad_ref_nf, bad_got_nf, first_p, first_c, first_eid, first_rv, first_gv },
        );
        try out.flush();
        if (bad_remote > 0 or bad_ref_nf > 0 or bad_got_nf > 0) return error.VerificationFailed;
    }
    return rel;
}

fn benchMoePrefillGroup(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    pool: *SignalPool,
    sys_freq: u64,
    bk: *const BenchKernels,
    mem_kind: hal.MemKind,
    cu_count: u32,
    iters_heavy: u32,
    out: *std.Io.Writer,
) !void {
    try out.print("\n--- [1b] MoE Prefill EP4 Decomposition (M=4096, E=512, EP4->128 loc, k=8, H=2560, I=640) ---\n", .{});
    const m_tokens: u32 = FlashNextTp4.m_prefill;
    const n_exp: u32 = 512;
    const ep_world: u32 = 4;
    const n_exp_loc: u32 = n_exp / ep_world; // 128
    const top_k: u32 = 8;
    const pairs: u32 = m_tokens * top_k; // 32768
    const H: u32 = FlashNextTp4.h; // 2560
    const inter: u32 = 640;
    const ep_bits: u32 = (@as(u32, ep_world) << 8); // ep_rank=0

    var arena = try arena_mod.VramArena.init(device, 0, 1024 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const mixed_cids = [_]u8{ 20, 18, 20, 18 };
    var w13_synth = try buildSynthHi2V6BlobEx(allocator, n_exp_loc, 2 * inter, H, &mixed_cids, FlashNextTp4.hi2_blk_k, 1, 0xE130_0001);
    defer w13_synth.deinit(allocator);
    var w2_synth = try buildSynthHi2V6BlobEx(allocator, n_exp_loc, H, inter, &mixed_cids, FlashNextTp4.hi2_blk_k, 128, 0xE200_0001);
    defer w2_synth.deinit(allocator);

    const w13_blob_dev = try arena.allocUpload(device, w13_synth.blob, 256);
    const w2_blob_dev = try arena.allocUpload(device, w2_synth.blob, 256);
    const w13_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, n_exp_loc);
    defer allocator.free(w13_descs);
    const w2_descs = try allocator.alloc(abi.Hix2Hi2V6Desc, n_exp_loc);
    defer allocator.free(w2_descs);
    try hi2_blob.fillV6DescsFromBlob(w13_synth.blob, w13_blob_dev.va, w13_descs);
    try hi2_blob.fillV6DescsFromBlob(w2_synth.blob, w2_blob_dev.va, w2_descs);
    const w13_desc_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(w13_descs), 128);
    const w2_desc_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(w2_descs), 128);

    const x_f16 = try allocator.alloc(u16, @as(usize, m_tokens) * H);
    defer allocator.free(x_f16);
    qwen4_test.fillDetF16(x_f16, 0xA401, 0.0005);
    const x_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const sh_out_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16), 256);
    const sh_gw_dev = try arena.allocUpload(device, std.mem.sliceAsBytes(x_f16[0..H]), 256);
    const sub_out_dev = try arena.alloc(@as(usize, m_tokens) * H * 2, 256);

    const x_i8_dev = try arena.alloc(@as(usize, pairs) * inter, 256);
    const x_sc_dev = try arena.alloc(@as(usize, pairs) * 4, 256);
    const gu_dev = try arena.alloc(@as(usize, pairs) * 2 * inter * 2, 256);
    const rout_dev = try arena.alloc(@as(usize, pairs) * H * 2, 256);
    const zero_f16 = try allocator.alloc(u16, @as(usize, pairs) * @max(2 * inter, H));
    defer allocator.free(zero_f16);
    @memset(zero_f16, 0);
    const max_ctas_bm32 = types.moeMaxCtas(pairs, n_exp_loc, 32);
    const srt_dev = try arena.alloc(@as(usize, pairs) * 4, 256);
    const cta_dev = try arena.alloc(@as(usize, max_ctas_bm32) * @sizeOf(abi.Hix2MoeUniqueGroup), 256);
    const ncta_dev = try arena.alloc(64, 64);
    const g_sort: u32 = @min((pairs + 255) / 256, @min(cu_count, 32));
    const hist_dev = try arena.alloc(@as(usize, @max(g_sort, 1)) * n_exp * 4, 256);

    const fq_args = abi.Hix2FwhtQuantI8Args{
        .x_va = x_dev.va,
        .inv_col_scale_va = 0,
        .experts_desc_va = 0,
        .router_ids_va = 0,
        .out_i8_va = x_i8_dev.va,
        .out_sc_va = x_sc_dev.va,
        .n_rows = m_tokens,
        .x_src_div = 1,
        .expert_mod = 1,
        .k_cols = H,
        .rot_in = 128,
        .swiglu_mode = abi.HIX2_ACT_SWIGLU_NONE,
        .gate_cap = 0.0,
        .up_cap = 0.0,
        .col_off = 0,
        .seed = hi2_v6.SEED_COL,
    };
    const rids_host = try allocator.alloc(u32, pairs);
    defer allocator.free(rids_host);
    const rwts_host = try allocator.alloc(f32, pairs);
    defer allocator.free(rwts_host);
    const rwts_dev = try arena.alloc(@as(usize, pairs) * 4, 256);
    const rids_dev = try arena.alloc(@as(usize, pairs) * 4, 256);

    const dist_names = [_][]const u8{ "uniform", "zipfian" };
    for (dist_names, 0..) |dname, di| {
        try device.submitKernel(q, bk.fwht_quant_i8, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fq_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        var rng: u32 = 0x5150_0001 + @as(u32, @intCast(di));
        for (0..m_tokens) |t| {
            for (0..top_k) |k| {
                const slot = t * top_k + k;
                if (di == 0) {
                    rids_host[slot] = @intCast((t * 17 + k * 63 + @as(usize, xs32(&rng) % 7)) % n_exp);
                } else {
                    const u = xs32(&rng) % 1024;
                    const hot = (@as(u32, u) * @as(u32, u)) / 2048;
                    rids_host[slot] = @intCast((hot + @as(u32, @intCast(k * 4))) % n_exp);
                }
                rwts_host[slot] = 1.0 / @as(f32, @floatFromInt(top_k));
            }
        }
        try arena.copyIn(device, rids_dev, std.mem.sliceAsBytes(rids_host));
        try arena.copyIn(device, rwts_dev, std.mem.sliceAsBytes(rwts_host));

        const spa64 = abi.Hix2Qwen4MoeSortParArgs{
            .router_ids_va = rids_dev.va,
            .sorted_ids_va = srt_dev.va,
            .cta_info_va = cta_dev.va,
            .num_ctas_va = ncta_dev.va,
            .cta_hist_va = hist_dev.va,
            .m_tokens = m_tokens,
            .top_k = top_k,
            .expert_mod = n_exp,
            .tile_bm = 64,
            .num_ctas_sort = g_sort,
            .pad = ep_bits,
        };
        var spa32 = spa64;
        spa32.tile_bm = 32;

        const st_sort64 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.moe_sort_hist, .grid = .{ g_sort, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&spa64) },
            .{ .kern = bk.moe_sort_scatter, .grid = .{ g_sort, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&spa64) },
        });
        const mm1_args = abi.Hix2V5GemmA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .sorted_ids_va = srt_dev.va,
            .cta_info_va = cta_dev.va,
            .num_ctas_va = ncta_dev.va,
            .descs_va = w13_desc_dev.va,
            .out_va = gu_dev.va,
            .pairs = pairs,
            .x_src_div = top_k,
            .out_stride = 2 * inter,
            .expert_mod = n_exp_loc,
            .out_f32 = 0,
            .split_k = 0,
        };
        const gx1: u32 = (2 * inter + 127) / 128;
        const grid_m64 = types.moeMaxCtas(pairs, n_exp_loc, 64);
        const grid_m32 = types.moeMaxCtas(pairs, n_exp_loc, 32);
        try arena.copyIn(device, gu_dev, std.mem.sliceAsBytes(zero_f16[0 .. @as(usize, pairs) * 2 * inter]));
        const st_w13_64 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.v6_gemm_bm64_bn128, .grid = .{ gx1, grid_m64, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&mm1_args) },
        });
        const ref_gu_h = try allocator.alloc(u16, @as(usize, pairs) * 2 * inter);
        defer allocator.free(ref_gu_h);
        try arena.copyOut(device, std.mem.sliceAsBytes(ref_gu_h), gu_dev);

        const st_sort32 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.moe_sort_hist, .grid = .{ g_sort, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&spa32) },
            .{ .kern = bk.moe_sort_scatter, .grid = .{ g_sort, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&spa32) },
        });
        try arena.copyIn(device, gu_dev, std.mem.sliceAsBytes(zero_f16[0 .. @as(usize, pairs) * 2 * inter]));
        const st_w13_32 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.v6_gemm_bm32_bn128, .grid = .{ gx1, grid_m32, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&mm1_args) },
        });
        const got_gu_h = try allocator.alloc(u16, @as(usize, pairs) * 2 * inter);
        defer allocator.free(got_gu_h);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_gu_h), gu_dev);
        const w13_rel = checkF16MoeLocalParity(ref_gu_h, got_gu_h, rids_host, ep_world, 0, 2 * inter, out, "w13") catch |err| {
            try out.print("  [FAIL] moe_prefill w13 bm32 vs bm64 ({s}): {s}\n", .{ dname, @errorName(err) });
            try out.flush();
            return err;
        };
        if (w13_rel >= 1.0e-4) {
            try out.print("  [FAIL] moe_prefill w13 bm32 vs bm64 ({s}): rel_l2={e:.3} (bm64={d:.1}us bm32={d:.1}us)\n", .{ dname, w13_rel, st_w13_64.avg_us, st_w13_32.avg_us });
            try out.flush();
            return error.VerificationFailed;
        }

        const sf_args_legacy = forward.Hix2Qwen4MoeSwigluFwhtV6Args{
            .gu_va = gu_dev.va,
            .w13_descs_va = w13_desc_dev.va,
            .w2_descs_va = w2_desc_dev.va,
            .router_ids_va = rids_dev.va,
            .out_i8_va = x_i8_dev.va,
            .out_sc_va = x_sc_dev.va,
            .pairs = pairs,
            .expert_mod = n_exp,
            .k_cols = inter,
            .row_off_gate = 0,
            .row_off_up = inter,
            .col_off = 0,
            .rot_in = 128,
            .rot_out = 1,
            .col_seed = hi2_v6.SEED_COL,
            .row_seed = hi2_v6.SEED_ROW_V6,
            .flags = ep_bits,
            .pad = 0,
            .sorted_ids_va = 0,
            .num_ctas_va = 0,
        };
        const st_swiglu_old = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.moe_unrot_swiglu_fwht_v6_i8, .grid = .{ pairs, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&sf_args_legacy) },
        });

        var st_swiglu_new: BenchStats = undefined;
        var sw_i8_mismatch: usize = 0;
        var sw_sc_rel: f64 = 0.0;
        {
            const old_i8_h = try allocator.alloc(i8, @as(usize, pairs) * inter);
            defer allocator.free(old_i8_h);
            const old_sc_h = try allocator.alloc(f32, pairs);
            defer allocator.free(old_sc_h);
            try arena.copyOut(device, std.mem.sliceAsBytes(old_i8_h), x_i8_dev);
            try arena.copyOut(device, std.mem.sliceAsBytes(old_sc_h), x_sc_dev);

            var sf_args_compact = sf_args_legacy;
            sf_args_compact.sorted_ids_va = srt_dev.va;
            sf_args_compact.num_ctas_va = ncta_dev.va;
            const compact_gx: u32 = @max(@as(u32, 1), @min(@max(@as(u32, 1), cu_count) * 8, (pairs + 7) / 8));
            st_swiglu_new = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
                .{ .kern = bk.moe_unrot_swiglu_fwht_v6_i8, .grid = .{ compact_gx, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&sf_args_compact) },
            });

            const new_i8_h = try allocator.alloc(i8, @as(usize, pairs) * inter);
            defer allocator.free(new_i8_h);
            const new_sc_h = try allocator.alloc(f32, pairs);
            defer allocator.free(new_sc_h);
            try arena.copyOut(device, std.mem.sliceAsBytes(new_i8_h), x_i8_dev);
            try arena.copyOut(device, std.mem.sliceAsBytes(new_sc_h), x_sc_dev);

            var sc_dsq: f64 = 0.0;
            var sc_rsq: f64 = 0.0;
            for (rids_host, 0..) |eid, p| {
                if (ep_world > 1 and (eid % ep_world) != 0) continue;
                const row_off = p * inter;
                for (0..inter) |c| {
                    if (old_i8_h[row_off + c] != new_i8_h[row_off + c]) sw_i8_mismatch += 1;
                }
                const ro: f64 = @floatCast(old_sc_h[p]);
                const rn: f64 = @floatCast(new_sc_h[p]);
                const d = ro - rn;
                sc_dsq += d * d;
                sc_rsq += ro * ro;
            }
            sw_sc_rel = if (sc_rsq > 0.0) @sqrt(sc_dsq / sc_rsq) else @sqrt(sc_dsq);
        }
        if (sw_i8_mismatch != 0 or sw_sc_rel >= 1.0e-5) {
            try out.print("  [FAIL] moe_prefill swiglu compact vs legacy ({s}): i8_mismatch={d} sc_rel={e:.3}\n", .{ dname, sw_i8_mismatch, sw_sc_rel });
            try out.flush();
            return error.VerificationFailed;
        }

        _ = try benchKernelList(device, q, sig, pool, sys_freq, 1, &.{
            .{ .kern = bk.moe_sort_hist, .grid = .{ g_sort, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&spa64) },
            .{ .kern = bk.moe_sort_scatter, .grid = .{ g_sort, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&spa64) },
        });
        const mm2_args = abi.Hix2V5GemmA8Args{
            .x_i8_va = x_i8_dev.va,
            .x_sc_va = x_sc_dev.va,
            .sorted_ids_va = srt_dev.va,
            .cta_info_va = cta_dev.va,
            .num_ctas_va = ncta_dev.va,
            .descs_va = w2_desc_dev.va,
            .out_va = rout_dev.va,
            .pairs = pairs,
            .x_src_div = 1,
            .out_stride = H,
            .expert_mod = n_exp_loc,
            .out_f32 = 0,
            .split_k = 0,
        };
        const gx2: u32 = (H + 127) / 128;
        try arena.copyIn(device, rout_dev, std.mem.sliceAsBytes(zero_f16[0 .. @as(usize, pairs) * H]));
        const st_w2_64 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.v6_gemm_bm64_bn128, .grid = .{ gx2, grid_m64, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&mm2_args) },
        });
        const ref_w2_h = try allocator.alloc(u16, @as(usize, pairs) * H);
        defer allocator.free(ref_w2_h);
        try arena.copyOut(device, std.mem.sliceAsBytes(ref_w2_h), rout_dev);

        _ = try benchKernelList(device, q, sig, pool, sys_freq, 1, &.{
            .{ .kern = bk.moe_sort_hist, .grid = .{ g_sort, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&spa32) },
            .{ .kern = bk.moe_sort_scatter, .grid = .{ g_sort, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&spa32) },
        });
        try arena.copyIn(device, rout_dev, std.mem.sliceAsBytes(zero_f16[0 .. @as(usize, pairs) * H]));
        const st_w2_32 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.v6_gemm_bm32_bn128, .grid = .{ gx2, grid_m32, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&mm2_args) },
        });
        const got_w2_h = try allocator.alloc(u16, @as(usize, pairs) * H);
        defer allocator.free(got_w2_h);
        try arena.copyOut(device, std.mem.sliceAsBytes(got_w2_h), rout_dev);
        const w2_rel = checkF16MoeLocalParity(ref_w2_h, got_w2_h, rids_host, ep_world, 0, H, out, "w2") catch |err| {
            try out.print("  [FAIL] moe_prefill w2 bm32 vs bm64 ({s}): {s}\n", .{ dname, @errorName(err) });
            try out.flush();
            return err;
        };
        if (w2_rel >= 1.0e-4) {
            try out.print("  [FAIL] moe_prefill w2 bm32 vs bm64 ({s}): rel_l2={e:.3}\n", .{ dname, w2_rel });
            try out.flush();
            return error.VerificationFailed;
        }

        const ur_args = abi.Hix2V6MulRowScaleMoeArgs{
            .inout_va = rout_dev.va,
            .descs_va = w2_desc_dev.va,
            .router_ids_va = rids_dev.va,
            .pairs = pairs,
            .n_cols = H,
            .expert_mod = n_exp,
            ._pad = ep_bits,
        };
        const ur_gx = (pairs * (H >> 7) + 1) / 2;
        const cmb_args = abi.Hix2Qwen4MoeCombineEpArgs{
            .x_va = x_dev.va,
            .routed_outs_va = rout_dev.va,
            .shared_out_va = sh_out_dev.va,
            .shared_gate_w_va = sh_gw_dev.va,
            .router_wts_va = rwts_dev.va,
            .router_ids_va = rids_dev.va,
            .out_va = sub_out_dev.va,
            .m_tokens = m_tokens,
            .hidden_size = H,
            .top_k = top_k,
            .expert_mod = n_exp,
            .ep_world = ep_world,
            .ep_rank = 0,
        };
        const fused_args = abi.Hix2Qwen4MoeUnrotCombineEpArgs{
            .x_va = x_dev.va,
            .routed_outs_va = rout_dev.va,
            .shared_out_va = sh_out_dev.va,
            .shared_gate_w_va = sh_gw_dev.va,
            .router_wts_va = rwts_dev.va,
            .router_ids_va = rids_dev.va,
            .w2_descs_va = w2_desc_dev.va,
            .out_va = sub_out_dev.va,
            .m_tokens = m_tokens,
            .hidden_size = H,
            .top_k = top_k,
            .expert_mod = n_exp,
            .ep_world = ep_world,
            .ep_rank = 0,
        };

        const sub_size: usize = @as(usize, m_tokens) * H;
        const sub_ref_h = try allocator.alloc(u16, sub_size);
        defer allocator.free(sub_ref_h);
        const sub_new_h = try allocator.alloc(u16, sub_size);
        defer allocator.free(sub_new_h);

        try arena.copyIn(device, rout_dev, std.mem.sliceAsBytes(got_w2_h));
        try device.submitKernel(q, bk.v6_unrot_out_128_moe, .{ ur_gx, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ur_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        try device.submitKernel(q, bk.moe_combine_ep, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cmb_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sub_ref_h), sub_out_dev);

        try arena.copyIn(device, rout_dev, std.mem.sliceAsBytes(got_w2_h));
        try device.submitKernel(q, bk.moe_unrot_combine_ep, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fused_args), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(sub_new_h), sub_out_dev);
        const fused_rel = try checkF16SliceParity(sub_ref_h, sub_new_h);
        if (fused_rel >= 2.0e-3) {
            try out.print("  [FAIL] moe_prefill fused unrot+combine ({s}): rel_l2={e:.3}\n", .{ dname, fused_rel });
            try out.flush();
            return error.VerificationFailed;
        }

        const st_unrot = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.v6_unrot_out_128_moe, .grid = .{ ur_gx, 1, 1 }, .block = .{ 64, 1, 1 }, .args_bytes = std.mem.asBytes(&ur_args) },
        });
        const st_cmb = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.moe_combine_ep, .grid = .{ m_tokens, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&cmb_args) },
        });
        try arena.copyIn(device, rout_dev, std.mem.sliceAsBytes(got_w2_h));
        const st_fused = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.moe_unrot_combine_ep, .grid = .{ m_tokens, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&fused_args) },
        });

        const legacy_comb_us = st_unrot.avg_us + st_cmb.avg_us;
        const tot_old64 = st_sort64.avg_us + st_w13_64.avg_us + st_swiglu_old.avg_us + st_w2_64.avg_us + legacy_comb_us;
        const tot_old32 = st_sort32.avg_us + st_w13_32.avg_us + st_swiglu_old.avg_us + st_w2_32.avg_us + legacy_comb_us;
        const tot_new64 = st_sort64.avg_us + st_w13_64.avg_us + st_swiglu_new.avg_us + st_w2_64.avg_us + st_fused.avg_us;
        const tot_new32 = st_sort32.avg_us + st_w13_32.avg_us + st_swiglu_new.avg_us + st_w2_32.avg_us + st_fused.avg_us;
        try out.print(
            "  [{s:7}] sort(64/32)={d:5.1}/{d:5.1} | w13(64/32)={d:6.1}/{d:6.1} (rel={e:.1}) | swiglu old/new={d:5.1}/{d:5.1} (i8mis={d} sc_rel={e:.1}) | w2(64/32)={d:6.1}/{d:6.1} (rel={e:.1})\n",
            .{ dname, st_sort64.avg_us, st_sort32.avg_us, st_w13_64.avg_us, st_w13_32.avg_us, w13_rel, st_swiglu_old.avg_us, st_swiglu_new.avg_us, sw_i8_mismatch, sw_sc_rel, st_w2_64.avg_us, st_w2_32.avg_us, w2_rel },
        );
        try out.print(
            "  [{s:7}] unrot+comb_ep old={d:5.1}+{d:5.1}={d:5.1} | fused={d:5.1} (rel={e:.2}) | total old->new (64)={d:6.1}->{d:6.1} ({d:.2}x) (32)={d:6.1}->{d:6.1} ({d:.2}x) us\n",
            .{ dname, st_unrot.avg_us, st_cmb.avg_us, legacy_comb_us, st_fused.avg_us, fused_rel, tot_old64, tot_new64, tot_old64 / tot_new64, tot_old32, tot_new32, tot_old32 / tot_new32 },
        );
    }
}

fn benchHcGroup(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    pool: *SignalPool,
    sys_freq: u64,
    bk: *const BenchKernels,
    arena: *arena_mod.VramArena,
    iters_heavy: u32,
    iters_light: u32,
    out: *std.Io.Writer,
) !void {
    try out.print("\n--- [2/5] HyperConnections (H={d}, HC={d}, R_hc={d}) ---\n", .{ FlashNextTp4.h, FlashNextTp4.hc, FlashNextTp4.r_hc });
    const saved = arena.mark();
    defer arena.reset(saved);

    const H = FlashNextTp4.h;
    const HC = FlashNextTp4.hc;
    const R_hc = FlashNextTp4.r_hc;
    const HCH = FlashNextTp4.hch;
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));

    const s_hat_h = try allocator.alloc(u16, @as(usize, FlashNextTp4.m_prefill) * HCH);
    defer allocator.free(s_hat_h);
    const hc_u_h = try allocator.alloc(u16, @as(usize, FlashNextTp4.m_prefill) * R_hc);
    defer allocator.free(hc_u_h);
    const down_w_h = try allocator.alloc(u16, @as(usize, R_hc) * HCH);
    defer allocator.free(down_w_h);
    const up_w_h = try allocator.alloc(u16, @as(usize, HCH) * R_hc);
    defer allocator.free(up_w_h);
    const inj_w_h = try allocator.alloc(u16, @as(usize, HC) * HCH);
    defer allocator.free(inj_w_h);

    qwen4_test.fillDetF16(s_hat_h, 0xC101, 0.012);
    qwen4_test.fillDetF16(hc_u_h, 0xC102, 0.010);
    qwen4_test.fillDetF16(down_w_h, 0xC103, 0.002);
    qwen4_test.fillDetF16(up_w_h, 0xC104, 0.004);
    qwen4_test.fillDetF16(inj_w_h, 0xC105, 0.003);

    const s_hat_d = try arena.allocUpload(device, std.mem.sliceAsBytes(s_hat_h), 256);
    const hc_u_d = try arena.allocUpload(device, std.mem.sliceAsBytes(hc_u_h), 256);
    const down_w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(down_w_h), 256);
    const up_w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(up_w_h), 256);
    const inj_w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(inj_w_h), 256);
    const inj_out_d = try arena.alloc(@as(usize, FlashNextTp4.m_decode) * HC * @sizeOf(u16), 128);
    const out_d = try arena.alloc(@as(usize, FlashNextTp4.m_prefill) * H * @sizeOf(u16), 256);

    // 1. Prefill hc_up_gate_mix_64x64_f16 (M=4096)
    {
        const M = FlashNextTp4.m_prefill;
        const ugm_pre = abi.Hix2Qwen4HcUpGateMixArgs{
            .s_hat_va = s_hat_d.va,
            .hc_u_va = hc_u_d.va,
            .up_w_va = up_w_d.va,
            .out_va = out_d.va,
            .m_tokens = M,
            .hidden_size = H,
            .hc_count = HC,
            .r_hc = R_hc,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        const st = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
            .kern = bk.hc_up_gate_mix_64x64,
            .grid = .{ (M + 63) / 64, (H + 63) / 64, 1 },
            .block = .{ 128, 1, 1 },
            .args_bytes = std.mem.asBytes(&ugm_pre),
        }});
        const flops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(HCH)) * @as(f64, @floatFromInt(R_hc));
        const tflops = flops / (st.avg_us * 1.0e6);
        const best_tflops = flops / (st.best_us * 1.0e6);
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} TFLOP/s (best {d:6.2} TFLOP/s)\n", .{
            "hc_up_gate_mix_64x64_f16", M, H, R_hc, iters_heavy, st.avg_us, st.best_us, st.wall_avg_us, tflops, best_tflops,
        });

        // 1b. Prefill INT8 HC quant + up_gate_mix_64x64_i8 / 64x128_i8 + parity check
        const hc_u_i8_d = try arena.alloc(@as(usize, M) * R_hc, 256);
        const hc_u_sc_d = try arena.alloc(@as(usize, M) * @sizeOf(f32), 256);
        const up_w_i8_d = try arena.alloc(@as(usize, HCH) * R_hc, 256);
        const up_w_sc_d = try arena.alloc(@as(usize, HCH) * @sizeOf(f32), 256);
        const out_i8_d = try arena.alloc(@as(usize, M) * H * @sizeOf(u16), 256);

        const q_w_args = abi.Hix2Qwen4HcQuantRowsI8Args{
            .x_va = up_w_d.va,
            .out_i8_va = up_w_i8_d.va,
            .out_sc_va = up_w_sc_d.va,
            .n_rows = HCH,
            .k_cols = R_hc,
        };
        try device.submitKernel(q, bk.hc_quant_rows_i8, .{ (HCH + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_w_args), sig);
        try device.waitSignal(q, sig, 60_000_000_000);

        const q_u_args = abi.Hix2Qwen4HcQuantRowsI8Args{
            .x_va = hc_u_d.va,
            .out_i8_va = hc_u_i8_d.va,
            .out_sc_va = hc_u_sc_d.va,
            .n_rows = M,
            .k_cols = R_hc,
        };
        const ugm_i8 = abi.Hix2Qwen4HcUpGateMixI8Args{
            .s_hat_va = s_hat_d.va,
            .hc_u_i8_va = hc_u_i8_d.va,
            .hc_u_sc_va = hc_u_sc_d.va,
            .up_w_i8_va = up_w_i8_d.va,
            .up_w_sc_va = up_w_sc_d.va,
            .out_va = out_i8_d.va,
            .s_hat_sc_va = 0,
            .m_tokens = M,
            .hidden_size = H,
            .hc_count = HC,
            .r_hc = R_hc,
            .inv_hc = inv_hc,
            .pad = 0,
        };

        // Parity check vs f16 reference
        const ref_out_h = try allocator.alloc(u16, @as(usize, M) * H);
        defer allocator.free(ref_out_h);
        const got_out_h = try allocator.alloc(u16, @as(usize, M) * H);
        defer allocator.free(got_out_h);
        try device.copyD2H(std.mem.sliceAsBytes(ref_out_h), arena.buf, out_d.offset);

        // 64x64_i8 parity
        try device.submitKernel(q, bk.hc_quant_rows_i8, .{ (M + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_u_args), null);
        try device.submitKernel(q, bk.hc_up_gate_mix_64x64_i8, .{ (M + 63) / 64, (H + 63) / 64, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ugm_i8), sig);
        try device.waitSignal(q, sig, 60_000_000_000);
        try device.copyD2H(std.mem.sliceAsBytes(got_out_h), arena.buf, out_i8_d.offset);
        const st_p64 = util.common.compareF16(got_out_h, ref_out_h);

        // 64x128_i8 parity
        try device.submitKernel(q, bk.hc_up_gate_mix_64x128_i8, .{ (M + 63) / 64, (H + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ugm_i8), sig);
        try device.waitSignal(q, sig, 60_000_000_000);
        try device.copyD2H(std.mem.sliceAsBytes(got_out_h), arena.buf, out_i8_d.offset);
        const st_p128 = util.common.compareF16(got_out_h, ref_out_h);
        try out.print("  [PARITY] hc_i8 vs f16 (M={d},H={d},R={d}): 64x64 rel_l2={e:.3} max_abs={e:.3} | 64x128 rel_l2={e:.3} max_abs={e:.3}\n", .{
            M, H, R_hc, st_p64.rel_l2, st_p64.max_abs, st_p128.rel_l2, st_p128.max_abs,
        });

        const st_q = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
            .kern = bk.hc_quant_rows_i8,
            .grid = .{ (M + 7) / 8, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&q_u_args),
        }});
        const q_bytes: f64 = @as(f64, @floatFromInt(@as(usize, M) * R_hc * 3 + @as(usize, M) * 4));
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s\n", .{
            "hc_quant_rows_i8", M, R_hc, R_hc, iters_heavy, st_q.avg_us, st_q.best_us, st_q.wall_avg_us, q_bytes / (st_q.avg_us * 1.0e3),
        });

        // Sharded/unaligned parity check: M=70, H_shard=196, H_full=392, h_off=196, up_w_is_full=1
        {
            const m_sh: u32 = 70;
            const h_sh: u32 = 196;
            const h_full_sh: u32 = 392;
            const h_off_sh: u32 = 196;
            const pad_sh: u32 = 0x8000_0000 | (h_off_sh << 16) | h_full_sh;
            const up_sh_d = try arena.alloc(@as(usize, HC) * h_full_sh * R_hc, 256);
            const up_sc_sh_d = try arena.alloc(@as(usize, HC) * h_full_sh * @sizeOf(f32), 256);
            const q_w_full = abi.Hix2Qwen4HcQuantRowsI8Args{
                .x_va = up_w_d.va,
                .out_i8_va = up_sh_d.va,
                .out_sc_va = up_sc_sh_d.va,
                .n_rows = HC * h_full_sh,
                .k_cols = R_hc,
            };
            try device.submitKernel(q, bk.hc_quant_rows_i8, .{ (HC * h_full_sh + 7) / 8, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_w_full), null);
            const ugm_f16_sh = abi.Hix2Qwen4HcUpGateMixArgs{
                .s_hat_va = s_hat_d.va, .hc_u_va = hc_u_d.va, .up_w_va = up_w_d.va, .out_va = out_d.va,
                .m_tokens = m_sh, .hidden_size = h_sh, .hc_count = HC, .r_hc = R_hc, .inv_hc = inv_hc, .pad = pad_sh,
            };
            const ugm_i8_sh = abi.Hix2Qwen4HcUpGateMixI8Args{
                .s_hat_va = s_hat_d.va, .hc_u_i8_va = hc_u_i8_d.va, .hc_u_sc_va = hc_u_sc_d.va,
                .up_w_i8_va = up_sh_d.va, .up_w_sc_va = up_sc_sh_d.va, .out_va = out_i8_d.va, .s_hat_sc_va = 0,
                .m_tokens = m_sh, .hidden_size = h_sh, .hc_count = HC, .r_hc = R_hc, .inv_hc = inv_hc, .pad = pad_sh,
            };
            try device.submitKernel(q, bk.hc_up_gate_mix_64x64, .{ (m_sh + 63) / 64, (h_sh + 63) / 64, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ugm_f16_sh), null);
            try device.submitKernel(q, bk.hc_up_gate_mix_64x128_i8, .{ (m_sh + 63) / 64, (h_sh + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ugm_i8_sh), sig);
            try device.waitSignal(q, sig, 60_000_000_000);
            const n_sh = @as(usize, m_sh) * h_sh;
            const sh_ref_h = try allocator.alloc(u16, n_sh);
            defer allocator.free(sh_ref_h);
            const sh_got_h = try allocator.alloc(u16, n_sh);
            defer allocator.free(sh_got_h);
            try device.copyD2H(std.mem.sliceAsBytes(sh_ref_h), arena.buf, out_d.offset);
            try device.copyD2H(std.mem.sliceAsBytes(sh_got_h), arena.buf, out_i8_d.offset);
            const st_sh = util.common.compareF16(sh_got_h, sh_ref_h);
            try out.print("  [PARITY] hc_i8_sharded (M={d},H={d},off={d}): 64x128 rel_l2={e:.3} max_abs={e:.3}\n", .{
                m_sh, h_sh, h_off_sh, st_sh.rel_l2, st_sh.max_abs,
            });
        }

        const st_p128_pair = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.hc_quant_rows_i8, .grid = .{ (M + 7) / 8, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&q_u_args) },
            .{ .kern = bk.hc_up_gate_mix_64x128_i8, .grid = .{ (M + 63) / 64, (H + 127) / 128, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&ugm_i8) },
        });
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} TOP/s ({d:5.2}x vs f16)\n", .{
            "hc_quant+64x128_i8", M, H, R_hc, iters_heavy, st_p128_pair.avg_us, st_p128_pair.best_us, st_p128_pair.wall_avg_us, flops / (st_p128_pair.avg_us * 1.0e6), st.avg_us / st_p128_pair.avg_us,
        });
        try out.print("    sub0(quant)={d:.2} us  sub1(gemm)={d:.2} us  gap={d:.2} us\n", .{ st_p128_pair.sub0_avg_us, st_p128_pair.sub1_avg_us, st_p128_pair.avg_us - st_p128_pair.sub0_avg_us - st_p128_pair.sub1_avg_us });

        // Wave 10B: i8 s_hat epilogue mode parity + timing
        {
            const sh_saved = arena.mark();
            defer arena.reset(sh_saved);
            const sh_i8_d = try arena.alloc(@as(usize, M) * HCH, 256);
            const sh_sc_d = try arena.alloc(@as(usize, M) * @sizeOf(f32), 256);
            const q_sh = abi.Hix2Qwen4HcQuantRowsI8Args{
                .x_va = s_hat_d.va,
                .out_i8_va = sh_i8_d.va,
                .out_sc_va = sh_sc_d.va,
                .n_rows = M,
                .k_cols = HCH,
            };
            try device.submitKernel(q, bk.hc_quant_rows_i8, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_sh), sig);
            try device.waitSignal(q, sig, 60_000_000_000);
            var ugm_i8_shat = ugm_i8;
            ugm_i8_shat.s_hat_va = sh_i8_d.va;
            ugm_i8_shat.s_hat_sc_va = sh_sc_d.va;
            try device.submitKernel(q, bk.hc_up_gate_mix_64x128_i8_shat8, .{ (M + 63) / 64, (H + 127) / 128, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ugm_i8_shat), sig);
            try device.waitSignal(q, sig, 60_000_000_000);
            try device.copyD2H(std.mem.sliceAsBytes(got_out_h), arena.buf, out_i8_d.offset);
            const st_p128_i8sh = util.common.compareF16(got_out_h, ref_out_h);
            const st_i8sh = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
                .{ .kern = bk.hc_quant_rows_i8, .grid = .{ (M + 7) / 8, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&q_u_args) },
                .{ .kern = bk.hc_up_gate_mix_64x128_i8_shat8, .grid = .{ (M + 63) / 64, (H + 127) / 128, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&ugm_i8_shat) },
            });
            try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us | {d:6.2} TOP/s (rel={e:.3} max={e:.3})\n", .{
                "hc_quant+64x128_i8(i8sh)", M, H, R_hc, iters_heavy, st_i8sh.avg_us, st_i8sh.best_us, flops / (st_i8sh.avg_us * 1.0e6), st_p128_i8sh.rel_l2, st_p128_i8sh.max_abs,
            });
        }
    }

    // 1c. Prefill hc_quant_rows_i8 (K=10240) + hc_down_silu_inj_*_i8 vs FP16 dense_gemm
    {
        const saved_1c = arena.mark();
        defer arena.reset(saved_1c);
        const M = FlashNextTp4.m_prefill;
        const s_hat_i8_d = try arena.alloc(@as(usize, M) * HCH, 256);
        const s_hat_sc_d = try arena.alloc(@as(usize, M) * @sizeOf(f32), 256);
        const down_w_i8_d = try arena.alloc(@as(usize, R_hc) * HCH, 256);
        const down_w_sc_d = try arena.alloc(@as(usize, R_hc) * @sizeOf(f32), 256);
        const hc_u_i8_out_d = try arena.alloc(@as(usize, M) * R_hc * @sizeOf(u16), 256);
        const hc_u_f16_ref_d = try arena.alloc(@as(usize, M) * R_hc * @sizeOf(u16), 256);
        const inj_pre_out_d = try arena.alloc(@as(usize, M) * HC * @sizeOf(u16), 256);
        const inj_ref_out_d = try arena.alloc(@as(usize, M) * HC * @sizeOf(u16), 256);
        const sk_partial_d = try arena.alloc(32 * 1024 * 1024, 256);

        const q_shat = abi.Hix2Qwen4HcQuantRowsI8Args{
            .x_va = s_hat_d.va,
            .out_i8_va = s_hat_i8_d.va,
            .out_sc_va = s_hat_sc_d.va,
            .n_rows = M,
            .k_cols = HCH,
        };
        const q_dw = abi.Hix2Qwen4HcQuantRowsI8Args{
            .x_va = down_w_d.va,
            .out_i8_va = down_w_i8_d.va,
            .out_sc_va = down_w_sc_d.va,
            .n_rows = R_hc,
            .k_cols = HCH,
        };
        try device.submitKernel(q, bk.hc_quant_rows_i8, .{ R_hc, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_dw), null);
        try device.submitKernel(q, bk.hc_quant_rows_i8, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_shat), sig);
        try device.waitSignal(q, sig, 60_000_000_000);

        const q_big_bytes: f64 = @as(f64, @floatFromInt(@as(usize, M) * HCH * 3 + @as(usize, M) * 4));
        const st_q_mw = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
            .kern = bk.hc_quant_rows_i8,
            .grid = .{ M, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&q_shat),
        }});
        try out.print("  {s:<28} M={d:4} H={d:5} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s (8w/row)\n", .{
            "hc_quant_rows_i8", M, HCH, iters_heavy, st_q_mw.avg_us, st_q_mw.best_us, st_q_mw.wall_avg_us, q_big_bytes / (st_q_mw.avg_us * 1.0e3),
        });

        const n_cases = [_]u32{ R_hc, 80 };
        for (n_cases) |N_cur| {
            const dsi_f16 = abi.Hix2Qwen4HcDownSiluInjArgs{
                .s_hat_va = s_hat_d.va,
                .down_w_va = down_w_d.va,
                .inj_w_va = inj_w_d.va,
                .hc_u_out_va = hc_u_f16_ref_d.va,
                .hc_inj_out_va = inj_ref_out_d.va,
                .m_tokens = M,
                .r_hc = N_cur,
                .hc_count = HC,
                .hch_cols = HCH,
                .inv_hc = inv_hc,
                .pad = 0,
            };
            try device.submitKernel(q, bk.hc_down_silu_inj, .{ N_cur + HC, (M + 5) / 6, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&dsi_f16), sig);
            try device.waitSignal(q, sig, 60_000_000_000);

            const ref_u_h = try allocator.alloc(u16, @as(usize, M) * N_cur);
            defer allocator.free(ref_u_h);
            const got_u_h = try allocator.alloc(u16, @as(usize, M) * N_cur);
            defer allocator.free(got_u_h);
            const ref_inj_h = try allocator.alloc(u16, @as(usize, M) * HC);
            defer allocator.free(ref_inj_h);
            const got_inj_h = try allocator.alloc(u16, @as(usize, M) * HC);
            defer allocator.free(got_inj_h);
            try device.copyD2H(std.mem.sliceAsBytes(ref_u_h), arena.buf, hc_u_f16_ref_d.offset);
            try device.copyD2H(std.mem.sliceAsBytes(ref_inj_h), arena.buf, inj_ref_out_d.offset);

            const dsi_i8_noinj = abi.Hix2Qwen4HcDownSiluInjI8Args{
                .s_hat_i8_va = s_hat_i8_d.va,
                .s_hat_sc_va = s_hat_sc_d.va,
                .down_w_i8_va = down_w_i8_d.va,
                .down_w_sc_va = down_w_sc_d.va,
                .inj_w_va = 0,
                .hc_u_out_va = hc_u_i8_out_d.va,
                .hc_inj_out_va = 0,
                .m_tokens = M,
                .r_hc = N_cur,
                .hc_count = HC,
                .hch_cols = HCH,
                .inv_hc = inv_hc,
                .pad = 0,
            };
            var dsi_i8_inj = dsi_i8_noinj;
            dsi_i8_inj.inj_w_va = inj_w_d.va;
            dsi_i8_inj.hc_inj_out_va = inj_pre_out_d.va;

            const flops_d = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N_cur)) * @as(f64, @floatFromInt(HCH));
            const st_4w_ni = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
                .kern = bk.hc_down_silu_inj_64x64_4w_i8,
                .grid = .{ (M + 63) / 64, (N_cur + 63) / 64, 1 },
                .block = .{ 128, 1, 1 },
                .args_bytes = std.mem.asBytes(&dsi_i8_noinj),
            }});
            try out.print("  {s:<28} M={d:4} K={d:5} N={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} TOP/s (no_inj)\n", .{
                "hc_down_silu_inj_64x64_4w_i8", M, HCH, N_cur, iters_heavy, st_4w_ni.avg_us, st_4w_ni.best_us, st_4w_ni.wall_avg_us, flops_d / (st_4w_ni.avg_us * 1.0e6),
            });

            const sk: u32 = if (N_cur == R_hc) 4 else 9;
            var sk_args = dsi_i8_noinj;
            sk_args.hc_u_out_va = sk_partial_d.va;
            sk_args.pad = sk;
            var red_args = dsi_i8_noinj;
            red_args.s_hat_i8_va = sk_partial_d.va;
            red_args.hc_u_out_va = hc_u_i8_out_d.va;
            red_args.pad = sk;

            try device.submitKernel(q, bk.hc_down_splitk_64x128_i8, .{ (M + 63) / 64, (N_cur + 127) / 128, sk }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sk_args), null);
            try device.submitKernel(q, bk.hc_down_splitk_reduce_f16, .{ (N_cur + 127) / 128, (M + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&red_args), sig);
            try device.waitSignal(q, sig, 60_000_000_000);
            try device.copyD2H(std.mem.sliceAsBytes(got_u_h), arena.buf, hc_u_i8_out_d.offset);
            const p_sk128 = util.common.compareF16(got_u_h, ref_u_h);

            const st_sk128 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
                .{ .kern = bk.hc_down_splitk_64x128_i8, .grid = .{ (M + 63) / 64, (N_cur + 127) / 128, sk }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&sk_args) },
                .{ .kern = bk.hc_down_splitk_reduce_f16, .grid = .{ (N_cur + 127) / 128, (M + 7) / 8, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&red_args) },
            });
            try out.print("  hc_down_sk{d}_64x128_i8+red   M={d:4} K={d:5} N={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us | {d:6.2} TOP/s (sub0={d:.1} sub1={d:.1} rel={e:.3})\n", .{
                sk, M, HCH, N_cur, iters_heavy, st_sk128.avg_us, st_sk128.best_us, flops_d / (st_sk128.avg_us * 1.0e6), st_sk128.sub0_avg_us, st_sk128.sub1_avg_us, p_sk128.rel_l2,
            });

            if (N_cur % 80 == 0) {
                const sk80_list: []const u32 = if (N_cur == 80) &.{ 3, 5, 9 } else &.{4};
                for (sk80_list) |sk80| {
                    var sk80_args = dsi_i8_noinj;
                    sk80_args.hc_u_out_va = sk_partial_d.va;
                    sk80_args.pad = sk80;
                    var red80_args = dsi_i8_noinj;
                    red80_args.s_hat_i8_va = sk_partial_d.va;
                    red80_args.hc_u_out_va = hc_u_i8_out_d.va;
                    red80_args.pad = sk80;
                    try device.submitKernel(q, bk.hc_down_splitk_64x80_i8, .{ (M + 63) / 64, N_cur / 80, sk80 }, .{ 160, 1, 1 }, 0, std.mem.asBytes(&sk80_args), null);
                    try device.submitKernel(q, bk.hc_down_splitk_reduce_f16, .{ (N_cur + 127) / 128, (M + 7) / 8, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&red80_args), sig);
                    try device.waitSignal(q, sig, 60_000_000_000);
                    try device.copyD2H(std.mem.sliceAsBytes(got_u_h), arena.buf, hc_u_i8_out_d.offset);
                    const p_sk80 = util.common.compareF16(got_u_h, ref_u_h);
                    const st_sk80 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
                        .{ .kern = bk.hc_down_splitk_64x80_i8, .grid = .{ (M + 63) / 64, N_cur / 80, sk80 }, .block = .{ 160, 1, 1 }, .args_bytes = std.mem.asBytes(&sk80_args) },
                        .{ .kern = bk.hc_down_splitk_reduce_f16, .grid = .{ (N_cur + 127) / 128, (M + 7) / 8, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&red80_args) },
                    });
                    try out.print("  hc_down_sk{d}_64x80_i8+red    M={d:4} K={d:5} N={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us | {d:6.2} TOP/s (sub0={d:.1} sub1={d:.1} rel={e:.3})\n", .{
                        sk80, M, HCH, N_cur, iters_heavy, st_sk80.avg_us, st_sk80.best_us, flops_d / (st_sk80.avg_us * 1.0e6), st_sk80.sub0_avg_us, st_sk80.sub1_avg_us, p_sk80.rel_l2,
                    });
                }
            }

            if (N_cur == R_hc) {
                try device.submitKernel(q, bk.hc_inj_i8, .{ (M + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dsi_i8_inj), sig);
                try device.waitSignal(q, sig, 60_000_000_000);
                try device.copyD2H(std.mem.sliceAsBytes(got_inj_h), arena.buf, inj_pre_out_d.offset);
                const p_inji8 = util.common.compareF16(got_inj_h, ref_inj_h);

                const st_inj_i8_2r = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
                    .kern = bk.hc_inj_i8,
                    .grid = .{ (M + 15) / 16, 1, 1 },
                    .block = .{ 256, 1, 1 },
                    .args_bytes = std.mem.asBytes(&dsi_i8_inj),
                }});
                try out.print("  {s:<28} M={d:4} K={d:5} N={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | rel={e:.3} (2r/w)\n", .{
                    "hc_inj_i8", M, HCH, HC, iters_heavy, st_inj_i8_2r.avg_us, st_inj_i8_2r.best_us, st_inj_i8_2r.wall_avg_us, p_inji8.rel_l2,
                });
            }
        }
    }

    // 2. Decode hc_down_silu_inj_f16 + hc_up_gate_mix_f16 (M=6)
    {
        const M = FlashNextTp4.m_decode;
        const dsi_args = abi.Hix2Qwen4HcDownSiluInjArgs{
            .s_hat_va = s_hat_d.va,
            .down_w_va = down_w_d.va,
            .inj_w_va = inj_w_d.va,
            .hc_u_out_va = hc_u_d.va,
            .hc_inj_out_va = inj_out_d.va,
            .m_tokens = M,
            .r_hc = R_hc,
            .hc_count = HC,
            .hch_cols = HCH,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        const ugm_dec = abi.Hix2Qwen4HcUpGateMixArgs{
            .s_hat_va = s_hat_d.va,
            .hc_u_va = hc_u_d.va,
            .up_w_va = up_w_d.va,
            .out_va = out_d.va,
            .m_tokens = M,
            .hidden_size = H,
            .hc_count = HC,
            .r_hc = R_hc,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        const ugm_gx = @min((H + 3) / 4, @as(u32, 320));
        const dsi_bytes: usize = (@as(usize, R_hc) + HC) * HCH * 2 + @as(usize, M) * HCH * 2 + @as(usize, M) * (R_hc + HC) * 2;
        const ugm_bytes: usize = @as(usize, HCH) * R_hc * 2 + @as(usize, M) * HCH * 2 + @as(usize, M) * R_hc * 2 + @as(usize, M) * H * 2;

        const st_dsi = try benchKernelList(device, q, sig, pool, sys_freq, iters_light, &.{.{
            .kern = bk.hc_down_silu_inj,
            .grid = .{ R_hc + HC, (M + 5) / 6, 1 },
            .block = .{ 128, 1, 1 },
            .args_bytes = std.mem.asBytes(&dsi_args),
        }});
        const dsi_gbps = @as(f64, @floatFromInt(dsi_bytes)) / (st_dsi.avg_us * 1.0e3);
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s\n", .{
            "hc_down_silu_inj_f16", M, H, R_hc, iters_light, st_dsi.avg_us, st_dsi.best_us, st_dsi.wall_avg_us, dsi_gbps,
        });

        const st_ugm = try benchKernelList(device, q, sig, pool, sys_freq, iters_light, &.{.{
            .kern = bk.hc_up_gate_mix,
            .grid = .{ ugm_gx, (M + 5) / 6, 1 },
            .block = .{ 128, 1, 1 },
            .args_bytes = std.mem.asBytes(&ugm_dec),
        }});
        const ugm_gbps = @as(f64, @floatFromInt(ugm_bytes)) / (st_ugm.avg_us * 1.0e3);
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s\n", .{
            "hc_up_gate_mix_f16", M, H, R_hc, iters_light, st_ugm.avg_us, st_ugm.best_us, st_ugm.wall_avg_us, ugm_gbps,
        });

        const st_pair = try benchKernelList(device, q, sig, pool, sys_freq, iters_light, &.{
            .{ .kern = bk.hc_down_silu_inj, .grid = .{ R_hc + HC, (M + 5) / 6, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&dsi_args) },
            .{ .kern = bk.hc_up_gate_mix, .grid = .{ ugm_gx, (M + 5) / 6, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&ugm_dec) },
        });
        const pair_gbps = @as(f64, @floatFromInt(dsi_bytes + ugm_bytes)) / (st_pair.avg_us * 1.0e3);
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s (fused pair)\n", .{
            "hc_down+up_gate_mix_f16", M, H, R_hc, iters_light, st_pair.avg_us, st_pair.best_us, st_pair.wall_avg_us, pair_gbps,
        });
    }

    // 3. hc_combine_norm_f16 (prefill M=4096 and decode M=6)
    {
        const saved_3 = arena.mark();
        defer arena.reset(saved_3);
        const M_pre = FlashNextTp4.m_prefill;
        const s_io_h = try allocator.alloc(u16, @as(usize, M_pre) * HCH);
        defer allocator.free(s_io_h);
        const sub_out_h = try allocator.alloc(u16, @as(usize, M_pre) * H);
        defer allocator.free(sub_out_h);
        const inj_log_h = try allocator.alloc(u16, @as(usize, M_pre) * HC);
        defer allocator.free(inj_log_h);
        const norm_w_h = try allocator.alloc(u16, @as(usize, HC) * H);
        defer allocator.free(norm_w_h);
        qwen4_test.fillDetF16(s_io_h, 0xC201, 0.01);
        qwen4_test.fillDetF16(sub_out_h, 0xC202, 0.01);
        qwen4_test.fillDetF16(inj_log_h, 0xC203, 0.02);
        qwen4_test.fillDetF16(norm_w_h, 0xC204, 0.005);

        const s_io_d = try arena.allocUpload(device, std.mem.sliceAsBytes(s_io_h), 256);
        const sub_out_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sub_out_h), 256);
        const inj_log_d = try arena.allocUpload(device, std.mem.sliceAsBytes(inj_log_h), 128);
        const norm_w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(norm_w_h), 128);

        const cna_pre = abi.Hix2Qwen4HcCombineNormArgs{
            .s_io_va = s_io_d.va,
            .sublayer_out_va = sub_out_d.va,
            .inj_logits_va = inj_log_d.va,
            .norm_w_va = norm_w_d.va,
            .s_hat_out_va = s_hat_d.va,
            .m_tokens = M_pre,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = inv_hc,
            .eps = 1.0e-6,
            .pad = 0,
        };
        const st_cn_pre = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
            .kern = bk.hc_combine_norm,
            .grid = .{ M_pre, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&cna_pre),
        }});
        const cn_pre_bytes: usize = (@as(usize, 3) * M_pre * HCH + @as(usize, M_pre) * H + @as(usize, M_pre) * HC + @as(usize, HC) * H) * 2;
        const cn_pre_gbps = @as(f64, @floatFromInt(cn_pre_bytes)) / (st_cn_pre.avg_us * 1.0e3);
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s\n", .{
            "hc_combine_norm_f16", M_pre, H, HC, iters_heavy, st_cn_pre.avg_us, st_cn_pre.best_us, st_cn_pre.wall_avg_us, cn_pre_gbps,
        });

        const M_dec = FlashNextTp4.m_decode;
        var cna_dec = cna_pre;
        cna_dec.m_tokens = M_dec;
        const st_cn_dec = try benchKernelList(device, q, sig, pool, sys_freq, iters_light, &.{.{
            .kern = bk.hc_combine_norm,
            .grid = .{ M_dec, HC, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&cna_dec),
        }});
        const cn_dec_bytes: usize = (@as(usize, 3) * M_dec * HCH + @as(usize, M_dec) * H + @as(usize, M_dec) * HC + @as(usize, HC) * H) * 2;
        const cn_dec_gbps = @as(f64, @floatFromInt(cn_dec_bytes)) / (st_cn_dec.avg_us * 1.0e3);
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s\n", .{
            "hc_combine_norm_f16", M_dec, H, HC, iters_light, st_cn_dec.avg_us, st_cn_dec.best_us, st_cn_dec.wall_avg_us, cn_dec_gbps,
        });
    }

    // 3b. Fused hc_combine_norm_quant_inj_f16 (prefill M=4096) parity & perf vs unfused triple
    {
        const saved_3b = arena.mark();
        defer arena.reset(saved_3b);
        const M_pre = FlashNextTp4.m_prefill;
        const s_io_h = try allocator.alloc(u16, @as(usize, M_pre) * HCH);
        defer allocator.free(s_io_h);
        const sub_out_h = try allocator.alloc(u16, @as(usize, M_pre) * H);
        defer allocator.free(sub_out_h);
        const inj_log_h = try allocator.alloc(u16, @as(usize, M_pre) * HC);
        defer allocator.free(inj_log_h);
        const norm_w_h = try allocator.alloc(u16, @as(usize, HC) * H);
        defer allocator.free(norm_w_h);
        qwen4_test.fillDetF16(s_io_h, 0xC301, 0.01);
        qwen4_test.fillDetF16(sub_out_h, 0xC302, 0.01);
        qwen4_test.fillDetF16(inj_log_h, 0xC303, 0.02);
        qwen4_test.fillDetF16(norm_w_h, 0xC304, 0.005);

        const s_io_d = try arena.allocUpload(device, std.mem.sliceAsBytes(s_io_h), 256);
        const sub_out_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sub_out_h), 256);
        const inj_log_d = try arena.allocUpload(device, std.mem.sliceAsBytes(inj_log_h), 128);
        const norm_w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(norm_w_h), 128);
        const s_hat_i8_d = try arena.alloc(@as(usize, M_pre) * HCH, 256);
        const s_hat_sc_d = try arena.alloc(@as(usize, M_pre) * @sizeOf(f32), 256);
        const next_inj_d = try arena.alloc(@as(usize, M_pre) * HC * @sizeOf(u16), 128);

        const cna_ref = abi.Hix2Qwen4HcCombineNormArgs{
            .s_io_va = s_io_d.va,
            .sublayer_out_va = sub_out_d.va,
            .inj_logits_va = inj_log_d.va,
            .norm_w_va = norm_w_d.va,
            .s_hat_out_va = s_hat_d.va,
            .m_tokens = M_pre,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = inv_hc,
            .eps = 1.0e-6,
            .pad = 0,
        };
        const q_ref = abi.Hix2Qwen4HcQuantRowsI8Args{
            .x_va = s_hat_d.va,
            .out_i8_va = s_hat_i8_d.va,
            .out_sc_va = s_hat_sc_d.va,
            .n_rows = M_pre,
            .k_cols = HCH,
        };
        const inj_ref = abi.Hix2Qwen4HcDownSiluInjI8Args{
            .s_hat_i8_va = s_hat_i8_d.va,
            .s_hat_sc_va = s_hat_sc_d.va,
            .down_w_i8_va = 0,
            .down_w_sc_va = 0,
            .inj_w_va = inj_w_d.va,
            .hc_u_out_va = 0,
            .hc_inj_out_va = next_inj_d.va,
            .m_tokens = M_pre,
            .r_hc = R_hc,
            .hc_count = HC,
            .hch_cols = HCH,
            .inv_hc = inv_hc,
            .pad = 0,
        };
        const inj_f16_ref = abi.Hix2Qwen4HcDownSiluInjArgs{
            .s_hat_va = s_hat_d.va,
            .down_w_va = 0,
            .inj_w_va = inj_w_d.va,
            .hc_u_out_va = 0,
            .hc_inj_out_va = next_inj_d.va,
            .m_tokens = M_pre,
            .r_hc = R_hc,
            .hc_count = HC,
            .hch_cols = HCH,
            .inv_hc = inv_hc,
            .pad = 0,
        };

        try device.submitKernel(q, bk.hc_combine_norm, .{ M_pre, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cna_ref), null);
        try device.submitKernel(q, bk.hc_quant_rows_i8, .{ M_pre, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_ref), null);
        try device.submitKernel(q, bk.hc_inj_i8, .{ (M_pre + 15) / 16, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_ref), sig);
        try device.waitSignal(q, sig, 60_000_000_000);

        const ref_sio = try allocator.alloc(u16, @as(usize, M_pre) * HCH);
        defer allocator.free(ref_sio);
        const ref_shat = try allocator.alloc(u16, @as(usize, M_pre) * HCH);
        defer allocator.free(ref_shat);
        const ref_i8 = try allocator.alloc(i8, @as(usize, M_pre) * HCH);
        defer allocator.free(ref_i8);
        const ref_sc = try allocator.alloc(f32, M_pre);
        defer allocator.free(ref_sc);
        const ref_inj_i8 = try allocator.alloc(u16, @as(usize, M_pre) * HC);
        defer allocator.free(ref_inj_i8);
        const ref_inj_f16 = try allocator.alloc(u16, @as(usize, M_pre) * HC);
        defer allocator.free(ref_inj_f16);

        try device.copyD2H(std.mem.sliceAsBytes(ref_sio), arena.buf, s_io_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(ref_shat), arena.buf, s_hat_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(ref_i8), arena.buf, s_hat_i8_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(ref_sc), arena.buf, s_hat_sc_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(ref_inj_i8), arena.buf, next_inj_d.offset);

        try device.submitKernel(q, bk.hc_inj, .{ M_pre, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_f16_ref), sig);
        try device.waitSignal(q, sig, 60_000_000_000);
        try device.copyD2H(std.mem.sliceAsBytes(ref_inj_f16), arena.buf, next_inj_d.offset);

        try device.copyH2D(arena.buf, s_io_d.offset, std.mem.sliceAsBytes(s_io_h));
        const cnqi_args = abi.Hix2Qwen4HcCombineNormQuantInjArgs{
            .s_io_va = s_io_d.va,
            .sublayer_out_va = sub_out_d.va,
            .inj_logits_va = inj_log_d.va,
            .norm_w_va = norm_w_d.va,
            .next_inj_w_va = inj_w_d.va,
            .s_hat_out_va = s_hat_d.va,
            .s_hat_i8_out_va = s_hat_i8_d.va,
            .s_hat_sc_out_va = s_hat_sc_d.va,
            .next_hc_inj_out_va = next_inj_d.va,
            .m_tokens = M_pre,
            .hidden_size = H,
            .hc_count = HC,
            .inv_hc = inv_hc,
            .eps = 1.0e-6,
            .pad = 0,
        };
        try device.submitKernel(q, bk.hc_combine_norm_quant_inj, .{ M_pre, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cnqi_args), sig);
        try device.waitSignal(q, sig, 60_000_000_000);

        const got_sio = try allocator.alloc(u16, @as(usize, M_pre) * HCH);
        defer allocator.free(got_sio);
        const got_shat = try allocator.alloc(u16, @as(usize, M_pre) * HCH);
        defer allocator.free(got_shat);
        const got_i8 = try allocator.alloc(i8, @as(usize, M_pre) * HCH);
        defer allocator.free(got_i8);
        const got_sc = try allocator.alloc(f32, M_pre);
        defer allocator.free(got_sc);
        const got_inj = try allocator.alloc(u16, @as(usize, M_pre) * HC);
        defer allocator.free(got_inj);

        try device.copyD2H(std.mem.sliceAsBytes(got_sio), arena.buf, s_io_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(got_shat), arena.buf, s_hat_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(got_i8), arena.buf, s_hat_i8_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(got_sc), arena.buf, s_hat_sc_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(got_inj), arena.buf, next_inj_d.offset);

        var sio_diff: usize = 0;
        for (got_sio, ref_sio) |g, r| { if (g != r) sio_diff += 1; }
        var shat_diff: usize = 0;
        for (got_shat, ref_shat) |g, r| { if (g != r) shat_diff += 1; }
        var i8_diff: usize = 0;
        for (got_i8, ref_i8) |g, r| { if (g != r) i8_diff += 1; }
        var sc_max_err: f32 = 0.0;
        for (got_sc, ref_sc) |g, r| { sc_max_err = @max(sc_max_err, @abs(g - r)); }
        const st_inj_vs_f16 = util.common.compareF16(got_inj, ref_inj_f16);
        const st_inj_vs_i8 = util.common.compareF16(got_inj, ref_inj_i8);

        try out.print("  [PARITY] hc_combine_norm_quant_inj (M={d},H={d}): sio_diff={d} shat_diff={d} i8_diff={d} sc_err={e:.2} inj_vs_f16={e:.3} inj_vs_i8={e:.3}\n", .{
            M_pre, H, sio_diff, shat_diff, i8_diff, sc_max_err, st_inj_vs_f16.rel_l2, st_inj_vs_i8.rel_l2,
        });

        try device.copyH2D(arena.buf, s_io_d.offset, std.mem.sliceAsBytes(s_io_h));
        var cnqi_noinj = cnqi_args;
        cnqi_noinj.next_inj_w_va = 0;
        cnqi_noinj.next_hc_inj_out_va = 0;
        try device.submitKernel(q, bk.hc_combine_norm_quant_inj, .{ M_pre, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cnqi_noinj), sig);
        try device.waitSignal(q, sig, 60_000_000_000);
        try device.copyD2H(std.mem.sliceAsBytes(got_i8), arena.buf, s_hat_i8_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(got_sc), arena.buf, s_hat_sc_d.offset);
        var noinj_i8_diff: usize = 0;
        for (got_i8, ref_i8) |g, r| { if (g != r) noinj_i8_diff += 1; }
        var noinj_sc_err: f32 = 0.0;
        for (got_sc, ref_sc) |g, r| { noinj_sc_err = @max(noinj_sc_err, @abs(g - r)); }
        try out.print("  [PARITY] hc_combine_norm_quant_inj skip_inj: i8_diff={d} sc_err={e:.2}\n", .{ noinj_i8_diff, noinj_sc_err });

        const st_unfused_12 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.hc_combine_norm, .grid = .{ M_pre, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&cna_ref) },
            .{ .kern = bk.hc_quant_rows_i8, .grid = .{ M_pre, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&q_ref) },
        });
        const st_unfused_3 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.hc_inj_i8, .grid = .{ (M_pre + 15) / 16, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&inj_ref) },
        });
        const st_fused = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.hc_combine_norm_quant_inj, .grid = .{ M_pre, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&cnqi_args) },
        });
        const unfused_sum = st_unfused_12.avg_us + st_unfused_3.avg_us;
        const fused_bytes: usize = (@as(usize, 3) * M_pre * HCH + @as(usize, M_pre) * H + @as(usize, M_pre) * HC * 2 + @as(usize, HC) * H + @as(usize, HC) * HCH) * 2 + @as(usize, M_pre) * HCH + @as(usize, M_pre) * 4;
        const fused_gbps = @as(f64, @floatFromInt(fused_bytes)) / (st_fused.avg_us * 1.0e3);
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us | {d:6.2} GB/s ({d:5.2}x vs unfused {d:.2} us)\n", .{
            "hc_combine_norm_quant_inj", M_pre, H, HC, iters_heavy, st_fused.avg_us, st_fused.best_us, fused_gbps, unfused_sum / st_fused.avg_us, unfused_sum,
        });
        try out.print("    unfused: cn={d:.2} quant={d:.2} cn+q={d:.2} inj={d:.2} sum={d:.2} us\n", .{
            st_unfused_12.sub0_avg_us, st_unfused_12.sub1_avg_us, st_unfused_12.avg_us, st_unfused_3.avg_us, unfused_sum,
        });

        try device.copyH2D(arena.buf, s_io_d.offset, std.mem.sliceAsBytes(s_io_h));
        var cnqi_nosh = cnqi_args;
        cnqi_nosh.s_hat_out_va = 0;
        try device.submitKernel(q, bk.hc_combine_norm_quant_inj, .{ M_pre, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cnqi_nosh), sig);
        try device.waitSignal(q, sig, 60_000_000_000);
        try device.copyD2H(std.mem.sliceAsBytes(got_i8), arena.buf, s_hat_i8_d.offset);
        try device.copyD2H(std.mem.sliceAsBytes(got_sc), arena.buf, s_hat_sc_d.offset);
        var nosh_i8_diff: usize = 0;
        for (got_i8, ref_i8) |g, r| { if (g != r) nosh_i8_diff += 1; }
        var nosh_sc_err: f32 = 0.0;
        for (got_sc, ref_sc) |g, r| { nosh_sc_err = @max(nosh_sc_err, @abs(g - r)); }
        const st_nosh = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
            .{ .kern = bk.hc_combine_norm_quant_inj, .grid = .{ M_pre, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&cnqi_nosh) },
        });
        const nosh_bytes = fused_bytes - @as(usize, M_pre) * HCH * 2;
        try out.print("  {s:<28} M={d:4} H={d:4} R={d:3} it={d:3} | avg={d:8.2} us  best={d:8.2} us | {d:6.2} GB/s (i8_diff={d} sc_err={e:.2})\n", .{
            "hc_combine_norm_qi(no_shat)", M_pre, H, HC, iters_heavy, st_nosh.avg_us, st_nosh.best_us, @as(f64, @floatFromInt(nosh_bytes)) / (st_nosh.avg_us * 1.0e3), nosh_i8_diff, nosh_sc_err,
        });
    }
}

fn benchGdnGroup(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    pool: *SignalPool,
    sys_freq: u64,
    bk: *const BenchKernels,
    arena: *arena_mod.VramArena,
    cu_count: u32,
    iters_heavy: u32,
    out: *std.Io.Writer,
) !bool {
    const M = FlashNextTp4.m_prefill;
    const H_k = FlashNextTp4.gdn_hk;
    const H_v = FlashNextTp4.gdn_hv;
    const D = FlashNextTp4.gdn_d;
    const C_qkv = FlashNextTp4.gdn_qkv_c;
    const Vdim = FlashNextTp4.gdn_v_dim;
    const bt = FlashNextTp4.gdn_chunk_bt;
    const n_chunks: u32 = (M + bt - 1) / bt;
    const rec_y: u32 = if (cu_count > 0 and (H_v * 12) % cu_count == 0 and (H_v * 8) % cu_count != 0) 12 else 8;
    const scan_y: u32 = FlashNextTp4.gdn_scan_y;

    try out.print("\n--- [3/5] Gated DeltaNet (M={d}, h_k={d}, h_v={d}, D={d}, rec_y={d}, scan_y={d}) ---\n", .{
        M, H_k, H_v, D, rec_y, scan_y,
    });
    const saved = arena.mark();
    defer arena.reset(saved);

    const qkv_h = try allocator.alloc(u16, @as(usize, M) * C_qkv);
    defer allocator.free(qkv_h);
    const a_h = try allocator.alloc(u16, @as(usize, M) * H_v);
    defer allocator.free(a_h);
    const b_h = try allocator.alloc(u16, @as(usize, M) * H_v);
    defer allocator.free(b_h);
    const a_log_h = try allocator.alloc(f32, H_v);
    defer allocator.free(a_log_h);
    const dt_h = try allocator.alloc(u16, H_v);
    defer allocator.free(dt_h);

    qwen4_test.fillDetF16(qkv_h, 0xD101, 0.015);
    qwen4_test.fillDetF16(a_h, 0xD102, 0.010);
    qwen4_test.fillDetF16(b_h, 0xD103, 0.010);
    qwen4_test.fillSmallF16(dt_h, 0xD104, -0.5, 0.010);
    for (a_log_h, 0..) |*al, hv| al.* = -1.5 + 0.05 * @as(f32, @floatFromInt(hv % 11));

    const qkv_d = try arena.allocUpload(device, std.mem.sliceAsBytes(qkv_h), 256);
    const a_d = try arena.allocUpload(device, std.mem.sliceAsBytes(a_h), 256);
    const b_d = try arena.allocUpload(device, std.mem.sliceAsBytes(b_h), 256);
    const al_d = try arena.allocUpload(device, std.mem.sliceAsBytes(a_log_h), 256);
    const dt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(dt_h), 256);

    const state_elems: usize = @as(usize, H_v) * D * D;
    const y_elems: usize = @as(usize, M) * Vdim;
    const state_rec_d = try arena.alloc(state_elems * @sizeOf(f32), 256);
    const state_chk_d = try arena.alloc(state_elems * @sizeOf(f32), 256);
    const y_rec_d = try arena.alloc(y_elems * @sizeOf(f32), 256);
    const y_chk_d = try arena.alloc(y_elems * @sizeOf(f32), 256);

    const w_d = try arena.alloc(y_elems * @sizeOf(f32), 256);
    const uv_d = try arena.alloc(y_elems * @sizeOf(f32), 256);
    const kend_d = try arena.alloc(y_elems * @sizeOf(f32), 256);
    const qeff_d = try arena.alloc(y_elems * @sizeOf(f32), 256);
    const ointra_d = try arena.alloc(y_elems * @sizeOf(f32), 256);
    const decay_d = try arena.alloc(@as(usize, H_v) * n_chunks * @sizeOf(f32), 256);

    try arena.zeroSlice(allocator, device, state_rec_d);
    try arena.zeroSlice(allocator, device, state_chk_d);

    const q_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D))));
    const eps: f32 = 1.0e-6;

    const gra = abi.Hix2Qwen4GdnRecurrenceArgs{
        .qkv_va = qkv_d.va,
        .a_va = a_d.va,
        .b_va = b_d.va,
        .a_log_va = al_d.va,
        .dt_bias_va = dt_d.va,
        .state_io_va = state_rec_d.va,
        .y_raw_va = y_rec_d.va,
        .m_tokens = M,
        .num_k_heads = H_k,
        .num_v_heads = H_v,
        .head_dim = D,
        .update_state = 1,
        .eps = eps,
        .q_scale = q_scale,
        .pad = 0,
    };
    const cpa = abi.Hix2Qwen4GdnChunkPrepArgs{
        .qkv_va = qkv_d.va,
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
        .m_tokens = M,
        .num_k_heads = H_k,
        .num_v_heads = H_v,
        .head_dim = D,
        .eps = eps,
        .q_scale = q_scale,
    };
    const csa = abi.Hix2Qwen4GdnChunkScanArgs{
        .w_va = w_d.va,
        .uv_va = uv_d.va,
        .kend_va = kend_d.va,
        .qeff_va = qeff_d.va,
        .ointra_va = ointra_d.va,
        .decay_va = decay_d.va,
        .state_io_va = state_chk_d.va,
        .y_raw_va = y_chk_d.va,
        .m_tokens = M,
        .num_v_heads = H_v,
        .head_dim = D,
        .update_state = 1,
    };

    // 1-shot parity check starting from identical zeroed states
    try device.submitKernel(q, bk.gdn_recurrence, .{ H_v, rec_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gra), null);
    try device.submitKernel(q, bk.gdn_chunk_prep_32, .{ H_v, n_chunks, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cpa), null);
    try device.submitKernel(q, bk.gdn_chunk_scan_32, .{ H_v, scan_y, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&csa), sig);
    try device.waitSignal(q, sig, 30_000_000_000);

    const y_rec = try allocator.alloc(f32, y_elems);
    defer allocator.free(y_rec);
    const y_chk = try allocator.alloc(f32, y_elems);
    defer allocator.free(y_chk);
    const s_rec = try allocator.alloc(f32, state_elems);
    defer allocator.free(s_rec);
    const s_chk = try allocator.alloc(f32, state_elems);
    defer allocator.free(s_chk);
    try arena.copyOut(device, std.mem.sliceAsBytes(y_rec), y_rec_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(y_chk), y_chk_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(s_rec), state_rec_d);
    try arena.copyOut(device, std.mem.sliceAsBytes(s_chk), state_chk_d);

    const y_stats = util.common.compareF32(y_chk, y_rec);
    const s_stats = util.common.compareF32(s_chk, s_rec);
    const parity_ok = std.math.isFinite(y_stats.max_abs) and std.math.isFinite(s_stats.max_abs) and
        y_stats.max_abs <= 2.0e-2 and s_stats.max_abs <= 2.0e-2;
    try out.print("  [{s}] gdn_parity_1shot (M={d}): max_abs_y={e:.3} (rel={e:.3})  max_abs_s={e:.3} (rel={e:.3})\n", .{
        if (parity_ok) "PASS" else "PARITY FAIL", M, y_stats.max_abs, y_stats.rel_l2, s_stats.max_abs, s_stats.rel_l2,
    });

    // Timed benchmarks
    const st_rec = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
        .kern = bk.gdn_recurrence,
        .grid = .{ H_v, rec_y, 1 },
        .block = .{ 128, 1, 1 },
        .args_bytes = std.mem.asBytes(&gra),
    }});
    try out.print("  {s:<28} M={d:4} tiles={d:2} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us\n", .{
        "gdn_recurrence_f32", M, rec_y, iters_heavy, st_rec.avg_us, st_rec.best_us, st_rec.wall_avg_us,
    });

    const st_wy = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{
        .{ .kern = bk.gdn_chunk_prep_32, .grid = .{ H_v, n_chunks, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&cpa) },
        .{ .kern = bk.gdn_chunk_scan_32, .grid = .{ H_v, scan_y, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&csa) },
    });
    const speedup = st_rec.avg_us / @max(st_wy.avg_us, 1.0e-9);
    try out.print("  {s:<28} M={d:4} tiles={d:2} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | prep={d:7.2}us scan={d:7.2}us rec/wy={d:.2}x\n", .{
        "gdn_chunk_prep+scan_32_f32", M, scan_y, iters_heavy, st_wy.avg_us, st_wy.best_us, st_wy.wall_avg_us, st_wy.sub0_avg_us, st_wy.sub1_avg_us, speedup,
    });
    return parity_ok;
}

fn benchQsaGroup(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    pool: *SignalPool,
    sys_freq: u64,
    bk: *const BenchKernels,
    arena: *arena_mod.VramArena,
    iters_heavy: u32,
    out: *std.Io.Writer,
) !void {
    const M = FlashNextTp4.m_prefill;
    const seq_total = FlashNextTp4.qsa_seq_total;
    const pos_start = seq_total - M;
    const h_q = FlashNextTp4.qsa_hq;
    const h_kv = FlashNextTp4.qsa_hkv;
    const D = FlashNextTp4.qsa_d;
    const max_sel = FlashNextTp4.qsa_max_sel;
    const blk_sz = FlashNextTp4.qsa_blk_sz;
    const comp_ratio = FlashNextTp4.qsa_compress_ratio;
    const gqa = h_q / h_kv;
    const is_rdna3 = device.gfxTarget(0) >= 110000;
    const tile_q: u32 = if (is_rdna3) 16 else (if (gqa <= 4) 8 else 32 / gqa);
    const qsa_threads: u32 = if (is_rdna3) 512 else 256;
    const gx: u32 = (M + tile_q - 1) / tile_q;

    try out.print("\n--- [4/5] QSA Sparse Prefill (M={d}, seq={d}, h_q={d}, h_kv={d}, D={d}, max_sel={d}, int8_per32) ---\n", .{
        M, seq_total, h_q, h_kv, D, max_sel,
    });
    const saved = arena.mark();
    defer arena.reset(saved);

    const q_elems: usize = @as(usize, M) * h_q * D;
    const q_h = try allocator.alloc(u16, q_elems);
    defer allocator.free(q_h);
    const gate_h = try allocator.alloc(u16, q_elems);
    defer allocator.free(gate_h);
    qwen4_test.fillDetF16(q_h, 0xE101, 0.02);
    qwen4_test.fillDetF16(gate_h, 0xE102, 0.02);

    const num_kv_blocks: usize = seq_total / blk_sz; // 2048
    const blk_tbl = try allocator.alloc(u32, num_kv_blocks);
    defer allocator.free(blk_tbl);
    for (blk_tbl, 0..) |*b, bi| b.* = @intCast(bi);

    const sel_counts = try allocator.alloc(u32, M);
    defer allocator.free(sel_counts);
    @memset(sel_counts, max_sel);

    const sel_blocks = try allocator.alloc(u32, @as(usize, M) * max_sel);
    defer allocator.free(sel_blocks);
    // Stride 3 keeps all 2048 compressed block indices strictly < 6144 < (pos_start+1)/4 = 7168.
    for (0..M) |t| {
        const row = sel_blocks[t * max_sel ..][0..max_sel];
        for (row, 0..) |*dst, bi| dst.* = @intCast(bi * 3);
    }

    const i8_blk_bytes = KvPagerMod.bytesPerBlock(.int8_per32, h_kv, D, blk_sz);
    const kv_pool_bytes = num_kv_blocks * i8_blk_bytes;
    const kv_pool_h = try allocator.alloc(u8, kv_pool_bytes);
    defer allocator.free(kv_pool_h);
    const rec_bytes = KvPagerMod.headRecordBytes(.int8_per32, D); // 288
    const total_recs = kv_pool_bytes / rec_bytes;
    for (0..total_recs) |ri| {
        const rec = kv_pool_h[ri * rec_bytes ..][0..rec_bytes];
        for (0..D) |di| rec[di] = @bitCast(@as(i8, @intCast(@as(i32, @intCast((ri + di) % 17)) - 8)));
        for (0..(D / 32)) |gi| {
            // scale = 0.125 (0x3000), zero = 0.0 (0x0000)
            std.mem.writeInt(u32, rec[D + gi * 4 ..][0..4], 0x0000_3000, .little);
        }
    }

    const q_d = try arena.allocUpload(device, std.mem.sliceAsBytes(q_h), 256);
    const gate_d = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_h), 256);
    const kv_pool_d = try arena.allocUpload(device, kv_pool_h, 256);
    const bt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_tbl), 128);
    const sb_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sel_blocks), 256);
    const sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sel_counts), 128);
    const out_d = try arena.alloc(q_elems * @sizeOf(u16), 256);

    const qaa = abi.Hix2Qwen4QsaAttnArgs{
        .q_va = q_d.va,
        .gate_va = gate_d.va,
        .kv_pool_va = kv_pool_d.va,
        .block_table_va = bt_d.va,
        .sel_blocks_va = sb_d.va,
        .sel_counts_va = sc_d.va,
        .out_va = out_d.va,
        .m_tokens = M,
        .pos_start = pos_start,
        .seq_len_total = seq_total,
        .num_q_heads = h_q,
        .num_kv_heads = h_kv,
        .head_dim = D,
        .block_size = blk_sz,
        .compress_ratio = comp_ratio,
        .max_sel_blocks = max_sel,
        .use_sparse = 1,
        .attn_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D)))),
        .kv_mode = @backingInt(KvPagerMod.KvCacheMode.int8_per32),
        .kv_res_va = 0,
    };

    const qsa_cases = [_]struct { label: []const u8, kern: hal.KernelDesc }{
        .{ .label = "qsa_attn_prefill_bm16_p1_f16", .kern = bk.qsa_attn_prefill_bm16_p1 },
        .{ .label = "qsa_attn_prefill_bm16_f16", .kern = bk.qsa_attn_prefill_bm16 },
    };
    const sel_kv_tokens = @as(f64, @floatFromInt(max_sel)) * @as(f64, @floatFromInt(comp_ratio));
    const flops = 4.0 * @as(f64, @floatFromInt(M)) * sel_kv_tokens * @as(f64, @floatFromInt(h_q)) * @as(f64, @floatFromInt(D));
    for (qsa_cases) |qc| {
        const st = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
            .kern = qc.kern,
            .grid = .{ gx, h_kv, 1 },
            .block = .{ qsa_threads, 1, 1 },
            .args_bytes = std.mem.asBytes(&qaa),
        }});
        const tflops = flops / (st.avg_us * 1.0e6);
        const best_tflops = flops / (st.best_us * 1.0e6);
        try out.print("  {s:<28} M={d:4} grid=({d},{d},1) it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} TFLOP/s (best {d:6.2} TFLOP/s)\n", .{
            qc.label, M, gx, h_kv, iters_heavy, st.avg_us, st.best_us, st.wall_avg_us, tflops, best_tflops,
        });
    }

    // Wave 9A (1): FP16 sparse QSA prefill (equal work to INT8: M=4096, seq=32768, 2048 blocks)
    {
        const fp16_seq: u32 = seq_total;
        const fp16_blocks: usize = fp16_seq / blk_sz; // 2048 blocks = 32 MiB
        const fp16_blk_bytes = KvPagerMod.bytesPerBlock(.fp16, h_kv, D, blk_sz);
        const fp16_pool_bytes = fp16_blocks * fp16_blk_bytes;
        const fp16_saved = arena.mark();
        defer arena.reset(fp16_saved);

        const fp16_pool_u16 = try allocator.alloc(u16, fp16_pool_bytes / 2);
        defer allocator.free(fp16_pool_u16);
        @memset(fp16_pool_u16, @as(u16, 0x3400)); // 0.25 in f16
        const fp16_pool_d = try arena.allocUpload(device, std.mem.sliceAsBytes(fp16_pool_u16), 256);

        var qaa_fp16 = qaa;
        qaa_fp16.kv_pool_va = fp16_pool_d.va;
        qaa_fp16.pos_start = fp16_seq - M;
        qaa_fp16.seq_len_total = fp16_seq;
        qaa_fp16.kv_mode = @backingInt(KvPagerMod.KvCacheMode.fp16);
        const st_fp16 = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
            .kern = bk.qsa_attn_prefill_bm16_p1,
            .grid = .{ gx, h_kv, 1 },
            .block = .{ qsa_threads, 1, 1 },
            .args_bytes = std.mem.asBytes(&qaa_fp16),
        }});
        try out.print("  {s:<28} M={d:4} grid=({d},{d},1) it={d:3} | avg={d:8.2} us  best={d:8.2} us | {d:6.2} TFLOP/s\n", .{
            "qsa_prefill_bm16_p1_fp16", M, gx, h_kv, iters_heavy, st_fp16.avg_us, st_fp16.best_us, flops / (st_fp16.avg_us * 1.0e6),
        });
    }

    // Wave 9A (2): Long-context L3 Split-KV dense QSA prefill (M=512, seq=65536 [64 MiB] & seq=262144 [256 MiB])
    for ([_]u32{ 65536, 262144 }) |l3_seq| {
        const l3_m: u32 = 512;
        const l3_blocks: usize = l3_seq / blk_sz; // 16 KiB/block (h_kv=1 fp16)
        const l3_blk_bytes = KvPagerMod.bytesPerBlock(.fp16, h_kv, D, blk_sz);
        const l3_pool_bytes = l3_blocks * l3_blk_bytes;
        const l3_splits: u32 = 4;
        const l3_gx: u32 = (l3_m + tile_q - 1) / tile_q;
        const iters_l3: u32 = @max(@as(u32, 1), @min(iters_heavy, if (l3_seq >= 262144) @as(u32, 3) else @as(u32, 6)));

        const l3_saved = arena.mark();
        defer arena.reset(l3_saved);

        const l3_bt = try allocator.alloc(u32, l3_blocks);
        defer allocator.free(l3_bt);
        for (l3_bt, 0..) |*b, bi| b.* = @intCast(bi);
        const l3_pool_d = try arena.alloc(l3_pool_bytes, 256);
        try arena.zeroSlice(allocator, device, l3_pool_d);
        const l3_bt_d = try arena.allocUpload(device, std.mem.sliceAsBytes(l3_bt), 128);
        const ml_d = try arena.alloc(@as(usize, l3_m) * h_q * l3_splits * 2 * 4, 256);
        const acc_d = try arena.alloc(@as(usize, l3_m) * h_q * l3_splits * D * 4, 256);

        const qaa_dense1 = abi.Hix2Qwen4QsaAttnArgs{
            .q_va = q_d.va,
            .gate_va = gate_d.va,
            .kv_pool_va = l3_pool_d.va,
            .block_table_va = l3_bt_d.va,
            .sel_blocks_va = sb_d.va,
            .sel_counts_va = sc_d.va,
            .out_va = out_d.va,
            .m_tokens = l3_m,
            .pos_start = l3_seq - l3_m,
            .seq_len_total = l3_seq,
            .num_q_heads = h_q,
            .num_kv_heads = h_kv,
            .head_dim = D,
            .block_size = blk_sz,
            .compress_ratio = comp_ratio,
            .max_sel_blocks = max_sel,
            .use_sparse = 0,
            .attn_scale = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(D)))),
            .kv_mode = @backingInt(KvPagerMod.KvCacheMode.fp16),
            .kv_res_va = 0,
        };
        const st_d1 = try benchKernelList(device, q, sig, pool, sys_freq, iters_l3, &.{.{
            .kern = bk.qsa_attn_prefill_bm16_p1,
            .grid = .{ l3_gx, h_kv, 1 },
            .block = .{ qsa_threads, 1, 1 },
            .args_bytes = std.mem.asBytes(&qaa_dense1),
        }});

        const qaa_split4 = abi.Hix2Qwen4QsaAttnSplitArgs{
            .q_va = q_d.va,
            .kv_pool_va = l3_pool_d.va,
            .block_table_va = l3_bt_d.va,
            .sel_blocks_va = sb_d.va,
            .sel_counts_va = sc_d.va,
            .partial_ml_va = ml_d.va,
            .partial_acc_va = acc_d.va,
            .m_tokens = l3_m,
            .pos_start = l3_seq - l3_m,
            .seq_len_total = l3_seq,
            .num_q_heads = h_q,
            .num_kv_heads = h_kv,
            .head_dim = D,
            .block_size = blk_sz,
            .compress_ratio = comp_ratio,
            .max_sel_blocks = max_sel,
            .use_sparse = 0,
            .num_splits = l3_splits,
            .attn_scale = qaa_dense1.attn_scale,
            .kv_mode = @backingInt(KvPagerMod.KvCacheMode.fp16),
            .pad = 0,
            .kv_res_va = 0,
        };
        const qaa_red = abi.Hix2Qwen4QsaAttnReduceArgs{
            .partial_ml_va = ml_d.va,
            .partial_acc_va = acc_d.va,
            .gate_va = gate_d.va,
            .out_va = out_d.va,
            .m_tokens = l3_m,
            .num_q_heads = h_q,
            .head_dim = D,
            .num_splits = l3_splits,
        };
        const st_d4 = try benchKernelList(device, q, sig, pool, sys_freq, iters_l3, &.{
            .{
                .kern = bk.qsa_attn_prefill_bm16_p1_split,
                .grid = .{ l3_gx, h_kv, l3_splits },
                .block = .{ qsa_threads, 1, 1 },
                .args_bytes = std.mem.asBytes(&qaa_split4),
            },
            .{
                .kern = bk.qsa_attn_reduce,
                .grid = .{ l3_m, h_q, 1 },
                .block = .{ 128, 1, 1 },
                .args_bytes = std.mem.asBytes(&qaa_red),
            },
        });
        const l3_flops = 4.0 * @as(f64, @floatFromInt(l3_m)) * @as(f64, @floatFromInt(l3_seq)) * @as(f64, @floatFromInt(h_q)) * @as(f64, @floatFromInt(D));
        try out.print("  {s:<28} M={d:4} seq={d:<6} sp=1 it={d} | avg={d:8.2} us  best={d:8.2} us | {d:6.2} TFLOP/s\n", .{
            "qsa_dense_l3_nsplit1_fp16", l3_m, l3_seq, iters_l3, st_d1.avg_us, st_d1.best_us, l3_flops / (st_d1.avg_us * 1.0e6),
        });
        try out.print("  {s:<28} M={d:4} seq={d:<6} sp={d} it={d} | avg={d:8.2} us (attn={d:.1} red={d:.1}) | {d:6.2} TFLOP/s\n", .{
            "qsa_dense_l3_nsplit4_fp16", l3_m, l3_seq, l3_splits, iters_l3, st_d4.avg_us, st_d4.sub0_avg_us, st_d4.sub1_avg_us, l3_flops / (st_d4.avg_us * 1.0e6),
        });
    }

    // Indexer score GEMM & top-k select benchmarks (seq=65536 and seq=131072)
    {
        const idx_h: u32 = 4;
        const idx_d: u32 = 128;
        const idx_bm: u32 = if (is_rdna3) 32 else 64;
        const idx_threads: u32 = if (is_rdna3) 128 else 256;
        const idx_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(idx_d))));
        const seq_cases = [_]u32{ 65536, 131072 };
        for (seq_cases, 0..) |s_tot, sci| {
            const s_saved = arena.mark();
            defer arena.reset(s_saved);

            const pos_s = s_tot - M;
            const n_vis_max: u32 = s_tot / comp_ratio;
            const score_stride: u32 = n_vis_max + 1;

            const idx_qi_h = try allocator.alloc(u16, @as(usize, M) * idx_h * idx_d);
            defer allocator.free(idx_qi_h);
            const idx_kc_h = try allocator.alloc(u16, @as(usize, n_vis_max) * idx_d);
            defer allocator.free(idx_kc_h);
            qwen4_test.fillDetF16(idx_qi_h, 0xF101 + @as(u32, @intCast(sci)), 0.08);
            qwen4_test.fillDetF16(idx_kc_h, 0xF201 + @as(u32, @intCast(sci)), 0.08);

            const idx_qi_d = try arena.allocUpload(device, std.mem.sliceAsBytes(idx_qi_h), 256);
            const idx_kc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(idx_kc_h), 256);
            const idx_sc_d = try arena.alloc(@as(usize, M) * score_stride * 4, 256);
            const idx_sb_d = try arena.alloc(@as(usize, M) * max_sel * 4, 256);
            const idx_nc_d = try arena.alloc(@as(usize, M) * 4, 256);

            const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                .q_idx_va = idx_qi_d.va,
                .k_comp_va = idx_kc_d.va,
                .scores_scratch_va = idx_sc_d.va,
                .sel_blocks_va = idx_sb_d.va,
                .sel_counts_va = idx_nc_d.va,
                .m_tokens = M,
                .pos_start = pos_s,
                .seq_len_total = s_tot,
                .idx_n_heads = idx_h,
                .idx_head_dim = idx_d,
                .compress_ratio = comp_ratio,
                .max_sel_blocks = max_sel,
                .idx_scale = idx_scale,
            };

            const idx_bn: u32 = if (is_rdna3) 64 else 128;
            const gemm_gx: u32 = (n_vis_max + idx_bn - 1) / idx_bn;
            const gemm_gy: u32 = (M + idx_bm - 1) / idx_bm;
            const st_gemm = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
                .kern = bk.qsa_idx_score_gemm,
                .grid = .{ gemm_gx, gemm_gy, 1 },
                .block = .{ idx_threads, 1, 1 },
                .args_bytes = std.mem.asBytes(&tka),
            }});
            const idx_ops = 2.0 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(n_vis_max)) * @as(f64, @floatFromInt(idx_h)) * @as(f64, @floatFromInt(idx_d));
            try out.print("  {s:<28} M={d:4} seq={d:6} grid=({d},{d},1) | avg={d:8.2} us  best={d:8.2} us | {d:6.2} TOP/s\n", .{
                "qsa_idx_score_gemm", M, s_tot, gemm_gx, gemm_gy, st_gemm.avg_us, st_gemm.best_us, idx_ops / (st_gemm.avg_us * 1.0e6),
            });

            const st_sel = try benchKernelList(device, q, sig, pool, sys_freq, iters_heavy, &.{.{
                .kern = bk.qsa_idx_topk_select,
                .grid = .{ M, 1, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&tka),
            }});
            const sel_bytes = @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(n_vis_max)) * 2.0;
            try out.print("  {s:<28} M={d:4} seq={d:6} grid=({d},1,1) | avg={d:8.2} us  best={d:8.2} us | {d:6.2} GB/s\n", .{
                "qsa_idx_topk_select", M, s_tot, M, st_sel.avg_us, st_sel.best_us, sel_bytes / (st_sel.avg_us * 1.0e3),
            });

            if (s_tot == 65536) {
                const M_chk: u32 = 32;
                const sc_ref_d = try arena.alloc(@as(usize, M_chk) * score_stride * 4, 256);
                const sb_ref_d = try arena.alloc(@as(usize, M_chk) * max_sel * 4, 256);
                const nc_ref_d = try arena.alloc(@as(usize, M_chk) * 4, 256);
                var tka_ref = tka;
                tka_ref.m_tokens = M_chk;
                tka_ref.scores_scratch_va = sc_ref_d.va;
                tka_ref.sel_blocks_va = sb_ref_d.va;
                tka_ref.sel_counts_va = nc_ref_d.va;
                try device.submitKernel(q, bk.qsa_idx_topk, .{ M_chk, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka_ref), null);
                try device.submitKernel(q, bk.qsa_idx_score_gemm, .{ gemm_gx, gemm_gy, 1 }, .{ idx_threads, 1, 1 }, 0, std.mem.asBytes(&tka), null);
                try device.submitKernel(q, bk.qsa_idx_topk_select, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), sig);
                try device.waitSignal(q, sig, 10_000_000_000);

                const got_sb = try allocator.alloc(u32, @as(usize, M_chk) * max_sel);
                defer allocator.free(got_sb);
                const ref_sb = try allocator.alloc(u32, @as(usize, M_chk) * max_sel);
                defer allocator.free(ref_sb);
                try arena.copyOut(device, std.mem.sliceAsBytes(got_sb), idx_sb_d);
                try arena.copyOut(device, std.mem.sliceAsBytes(ref_sb), sb_ref_d);

                var total_hit: usize = 0;
                const total_exp: usize = @as(usize, M_chk) * max_sel;
                var seen = try allocator.alloc(bool, n_vis_max);
                defer allocator.free(seen);
                for (0..M_chk) |ti| {
                    @memset(seen, false);
                    for (0..max_sel) |si| seen[ref_sb[ti * max_sel + si]] = true;
                    for (0..max_sel) |si| {
                        const b = got_sb[ti * max_sel + si];
                        if (b < n_vis_max and seen[b]) total_hit += 1;
                    }
                }
                const recall = @as(f64, @floatFromInt(total_hit)) / @as(f64, @floatFromInt(total_exp));
                try out.print("  [RECALL] qsa_idx top-{d} vs FP16 oracle (M_chk={d}, n_vis={d}): {d:.5} ({d}/{d})\n", .{
                    max_sel, M_chk, n_vis_max, recall, total_hit, total_exp,
                });
            }
        }
    }
}

fn benchP2pCase(
    grp: *p2p_tp.TpGroup,
    in_vas: []const u64,
    out_vas: []const u64,
    iters: u32,
    kind: enum { allreduce_f16, allgather_f16 },
    n_elems_or_rows: usize,
    ag_cols: usize,
) !BenchStats {
    const w = grp.world;
    const warmup: u32 = 3;
    for (0..warmup) |_| {
        switch (kind) {
            .allreduce_f16 => try grp.allReduceF16Async(in_vas, out_vas, n_elems_or_rows, null),
            .allgather_f16 => try grp.allGatherRowsF16Async(in_vas, out_vas, n_elems_or_rows, ag_cols, null),
        }
    }
    for (0..w) |r| try grp.device.submitBarrier(grp.queues[r], &.{}, &grp.sigs[r]);
    for (0..w) |r| try grp.device.waitSignal(grp.queues[r], &grp.sigs[r], 60_000_000_000);
    try grp.checkAbort();

    const n_batches: u32 = @min(iters, 10);
    const base_sub = iters / n_batches;
    const rem_sub = iters % n_batches;
    var total_ns: i128 = 0;
    var best_us: f64 = std.math.inf(f64);

    for (0..n_batches) |bi| {
        const sub_iters: u32 = base_sub + @as(u32, if (bi < rem_sub) 1 else 0);
        const t0 = nowNs();
        for (0..sub_iters) |_| {
            switch (kind) {
                .allreduce_f16 => try grp.allReduceF16Async(in_vas, out_vas, n_elems_or_rows, null),
                .allgather_f16 => try grp.allGatherRowsF16Async(in_vas, out_vas, n_elems_or_rows, ag_cols, null),
            }
        }
        for (0..w) |r| try grp.device.submitBarrier(grp.queues[r], &.{}, &grp.sigs[r]);
        for (0..w) |r| try grp.device.waitSignal(grp.queues[r], &grp.sigs[r], 60_000_000_000);
        const dt_ns = nowNs() - t0;
        try grp.checkAbort();
        total_ns += dt_ns;
        const sub_avg_us = @as(f64, @floatFromInt(dt_ns)) / (1000.0 * @as(f64, @floatFromInt(sub_iters)));
        best_us = @min(best_us, sub_avg_us);
    }

    const avg_us = @as(f64, @floatFromInt(total_ns)) / (1000.0 * @as(f64, @floatFromInt(iters)));
    return .{
        .avg_us = avg_us,
        .best_us = best_us,
        .wall_avg_us = avg_us,
        .has_gpu_ts = false,
    };
}

fn benchP2pGroup(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_list: []const u32,
    iters_heavy: u32,
    iters_light: u32,
    out: *std.Io.Writer,
) !void {
    const w: usize = topo.num_gpus;
    try out.print("\n--- [5/5] P2P Collectives (world={d}) ---\n", .{w});
    const ar_max_bytes: usize = FlashNextTp4.p2p_ar_prefill_elems * @sizeOf(u16);
    var grp = try p2p_tp.TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, ar_max_bytes);
    defer grp.deinit();

    const ag_large_out_bytes: usize = w * FlashNextTp4.p2p_ag_rows * FlashNextTp4.p2p_ag_cols_large * @sizeOf(u16);
    const buf_bytes = @max(ar_max_bytes, ag_large_out_bytes);

    var in_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
    var out_bufs: [abi.HIX2_TP_MAX_WORLD]hal.GpuBuf = undefined;
    var in_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var in_alloc: usize = 0;
    var out_alloc: usize = 0;
    defer {
        for (0..in_alloc) |r| device.freeMem(in_bufs[r]);
        for (0..out_alloc) |r| device.freeMem(out_bufs[r]);
    }
    for (0..w) |r| {
        in_bufs[r] = try device.allocMem(@intCast(r), buf_bytes, mem_kind);
        in_alloc += 1;
        in_vas[r] = in_bufs[r].va;
        out_bufs[r] = try device.allocMem(@intCast(r), buf_bytes, mem_kind);
        out_alloc += 1;
        out_vas[r] = out_bufs[r].va;
    }

    const host_init = try allocator.alloc(u16, buf_bytes / 2);
    defer allocator.free(host_init);
    for (0..w) |r| {
        qwen4_test.fillDetF16(host_init, 0xF100 + @as(u32, @intCast(r)), 0.01);
        try device.copyH2D(in_bufs[r], 0, std.mem.sliceAsBytes(host_init));
    }

    // 1. p2p_allreduce_ti8_f16: 4096 * 2560 FP16 (20.97 MB)
    {
        const n_elems = FlashNextTp4.p2p_ar_prefill_elems;
        const payload_b = @as(f64, @floatFromInt(n_elems * 2));
        const st = try benchP2pCase(&grp, in_vas[0..w], out_vas[0..w], iters_heavy, .allreduce_f16, n_elems, 0);
        const algo_gbps = payload_b / (st.avg_us * 1.0e3);
        const bus_gbps = algo_gbps * (2.0 * @as(f64, @floatFromInt(w - 1)) / @as(f64, @floatFromInt(w)));
        const label = if (w > 2 and grp.use_ti8) "p2p_allreduce_ti8_f16" else "p2p_allreduce_f16_20M";
        try out.print("  {s:<28} elems={d:8} ({d:.2} MB) it={d:3} | avg={d:8.2} us  best={d:8.2} us | algo={d:6.2} GB/s  bus={d:6.2} GB/s\n", .{
            label, n_elems, payload_b / 1.0e6, iters_heavy, st.avg_us, st.best_us, algo_gbps, bus_gbps,
        });
    }

    // 2. p2p_allreduce_f16: 6 * 2560 FP16 (30.72 KB)
    {
        const n_elems = FlashNextTp4.p2p_ar_decode_elems;
        const payload_b = @as(f64, @floatFromInt(n_elems * 2));
        const st = try benchP2pCase(&grp, in_vas[0..w], out_vas[0..w], iters_light, .allreduce_f16, n_elems, 0);
        const algo_gbps = payload_b / (st.avg_us * 1.0e3);
        try out.print("  {s:<28} elems={d:8} ({d:.2} KB) it={d:3} | avg={d:8.2} us  best={d:8.2} us | algo={d:6.2} GB/s\n", .{
            "p2p_allreduce_f16", n_elems, payload_b / 1.0e3, iters_light, st.avg_us, st.best_us, algo_gbps,
        });
    }

    // 3. p2p_allgather_f16: [4096, 80] and [4096, 640]
    for ([_]struct { cols: usize, it: u32 }{
        .{ .cols = FlashNextTp4.p2p_ag_cols_small, .it = iters_heavy },
        .{ .cols = FlashNextTp4.p2p_ag_cols_large, .it = iters_heavy },
    }) |ag| {
        const per_rank_b = @as(f64, @floatFromInt(FlashNextTp4.p2p_ag_rows * ag.cols * 2));
        const st = try benchP2pCase(&grp, in_vas[0..w], out_vas[0..w], ag.it, .allgather_f16, FlashNextTp4.p2p_ag_rows, ag.cols);
        const out_gbps = (per_rank_b * @as(f64, @floatFromInt(w))) / (st.avg_us * 1.0e3);
        const push_gbps = (per_rank_b * @as(f64, @floatFromInt(w - 1))) / (st.avg_us * 1.0e3);
        try out.print("  {s:<28} [{d},{d}] ({d:.2} MB/rk) it={d:3} | avg={d:8.2} us  best={d:8.2} us | out={d:6.2} GB/s  push={d:6.2} GB/s\n", .{
            "p2p_allgather_f16", FlashNextTp4.p2p_ag_rows, ag.cols, per_rank_b / 1.0e6, ag.it, st.avg_us, st.best_us, out_gbps, push_gbps,
        });
    }
}

fn benchMtpGroup(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    pool: *SignalPool,
    sys_freq: u64,
    bk: *const BenchKernels,
    arena: *arena_mod.VramArena,
    iters: u32,
    out: *std.Io.Writer,
) !void {
    const H: u32 = FlashNextTp4.h; // 2560
    const inter: u32 = 640;
    const top_k: u32 = 8;
    const n_exp: u32 = 16;
    const vocab_loc: u32 = 62080;
    const n_groups: u32 = H >> 7; // 20
    try out.print("\n--- [6/6] MTP Decode (m=1, H={d}, inter={d}, top_k={d}, V={d}) ---\n", .{ H, inter, top_k, vocab_loc });

    const saved = arena.mark();
    defer arena.reset(saved);

    // 1 & 2. mtp_dense_w8a16 (m=4 fc_hidden, m=1 q/o_proj)
    {
        const n_rows: u32 = H;
        const k_cols: u32 = H;
        const x_h = try allocator.alloc(u16, 4 * k_cols);
        defer allocator.free(x_h);
        qwen4_test.fillDetF16(x_h, 0xC101, 0.02);
        const w_u8_h = try allocator.alloc(u8, @as(usize, n_rows) * k_cols);
        defer allocator.free(w_u8_h);
        var rng: u32 = 0xC201;
        for (w_u8_h) |*b| b.* = @intCast((xs32(&rng) % 127) + 64);
        const w_sc_h = try allocator.alloc(f32, n_rows);
        defer allocator.free(w_sc_h);
        for (w_sc_h) |*s| s.* = 0.01;

        const x_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 256);
        const w_d = try arena.allocUpload(device, w_u8_h, 256);
        const sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_sc_h), 256);
        const out_d = try arena.alloc(4 * @as(usize, n_rows) * 2, 256);
        const dense_bytes = @as(f64, @floatFromInt(@as(usize, n_rows) * k_cols + @as(usize, n_rows) * 4));

        for ([_]struct { label: []const u8, m: u32 }{
            .{ .label = "mtp_dense_w8_m4", .m = 4 },
            .{ .label = "mtp_dense_w8_m1", .m = 1 },
        }) |dc| {
            const da = abi.Hix2Qwen4MtpDenseW8Args{
                .x_va = x_d.va,
                .w_u8_va = w_d.va,
                .w_scale_va = sc_d.va,
                .out_va = out_d.va,
                .m_tokens = dc.m,
                .n_rows = n_rows,
                .k_cols = k_cols,
                .pad = 0,
            };
            const st = try benchKernelList(device, q, sig, pool, sys_freq, iters, &.{.{
                .kern = bk.mtp_dense_w8a16,
                .grid = .{ (n_rows + 3) / 4, (dc.m + 3) / 4, 1 },
                .block = .{ 128, 1, 1 },
                .args_bytes = std.mem.asBytes(&da),
            }});
            try out.print("  {s:<28} M={d:4} N={d:4} K={d:4} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s ({d:.2} MB)\n", .{
                dc.label, dc.m, n_rows, k_cols, iters, st.avg_us, st.best_us, st.wall_avg_us, dense_bytes / (st.avg_us * 1.0e3), dense_bytes / 1.0e6,
            });
        }
    }

    // 3 & 4. mtp_moe_gate_up_swiglu_w8a16 and mtp_moe_down_w8a16 + moe_combine
    arena.reset(saved);
    {
        const m: u32 = 1;
        const x_h = try allocator.alloc(u16, H);
        defer allocator.free(x_h);
        qwen4_test.fillDetF16(x_h, 0xC301, 0.02);
        const w13_u8_h = try allocator.alloc(u8, @as(usize, n_exp) * (2 * inter) * H);
        defer allocator.free(w13_u8_h);
        var rng: u32 = 0xC302;
        for (w13_u8_h) |*b| b.* = @intCast((xs32(&rng) % 127) + 64);
        const w13_sc_h = try allocator.alloc(f32, @as(usize, n_exp) * (2 * inter));
        defer allocator.free(w13_sc_h);
        for (w13_sc_h) |*s| s.* = 0.0005;
        const w2_u8_h = try allocator.alloc(u8, @as(usize, n_exp) * H * inter);
        defer allocator.free(w2_u8_h);
        for (w2_u8_h) |*b| b.* = @intCast((xs32(&rng) % 127) + 64);
        const w2_sc_h = try allocator.alloc(f32, @as(usize, n_exp) * H);
        defer allocator.free(w2_sc_h);
        for (w2_sc_h) |*s| s.* = 0.0005;
        var rids_h: [top_k]u32 = undefined;
        var rwts_h: [top_k]f32 = undefined;
        for (0..top_k) |k| {
            rids_h[k] = @intCast((k * 2) % n_exp);
            rwts_h[k] = 1.0 / @as(f32, @floatFromInt(top_k));
        }

        const x_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 256);
        const w13_d = try arena.allocUpload(device, w13_u8_h, 256);
        const w13_sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w13_sc_h), 256);
        const w2_d = try arena.allocUpload(device, w2_u8_h, 256);
        const w2_sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w2_sc_h), 256);
        const rids_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&rids_h), 256);
        const rwts_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&rwts_h), 256);
        const gu_d = try arena.alloc(@as(usize, top_k) * inter * 2, 256);
        const r_out_d = try arena.alloc(@as(usize, top_k) * H * 2, 256);
        const sh_out_h = try allocator.alloc(u16, H);
        defer allocator.free(sh_out_h);
        qwen4_test.fillDetF16(sh_out_h, 0xC309, 0.02);
        const sh_out_d = try arena.allocUpload(device, std.mem.sliceAsBytes(sh_out_h), 256);
        const sh_gw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 256);
        const sub_out_d = try arena.alloc(H * 2, 256);

        const gu_args = abi.Hix2Qwen4MtpMoeGateUpW8Args{
            .x_va = x_d.va,
            .w13_u8_va = w13_d.va,
            .w13_scale_va = w13_sc_d.va,
            .router_ids_va = rids_d.va,
            .out_va = gu_d.va,
            .m_tokens = m,
            .top_k = top_k,
            .hidden_size = H,
            .inter_size = inter,
        };
        const st_gu = try benchKernelList(device, q, sig, pool, sys_freq, iters, &.{.{
            .kern = bk.mtp_moe_gate_up_w8a16,
            .grid = .{ (inter + 1) / 2, m * top_k, 1 },
            .block = .{ 64, 1, 1 },
            .args_bytes = std.mem.asBytes(&gu_args),
        }});
        const gu_bytes = @as(f64, @floatFromInt(@as(usize, top_k) * (2 * inter * H + 2 * inter * 4)));
        try out.print("  {s:<28} K={d:4} N={d:4} H={d:4} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s ({d:.2} MB)\n", .{
            "mtp_moe_gu_w8_m1", top_k, inter, H, iters, st_gu.avg_us, st_gu.best_us, st_gu.wall_avg_us, gu_bytes / (st_gu.avg_us * 1.0e3), gu_bytes / 1.0e6,
        });

        const dn_args = abi.Hix2Qwen4MtpMoeDownW8Args{
            .x_va = gu_d.va,
            .w2_u8_va = w2_d.va,
            .w2_scale_va = w2_sc_d.va,
            .router_ids_va = rids_d.va,
            .out_va = r_out_d.va,
            .m_tokens = m,
            .top_k = top_k,
            .hidden_size = H,
            .inter_size = inter,
        };
        const cb_args = abi.Hix2Qwen4MoeCombineArgs{
            .x_va = x_d.va,
            .routed_outs_va = r_out_d.va,
            .shared_out_va = sh_out_d.va,
            .shared_gate_w_va = sh_gw_d.va,
            .router_wts_va = rwts_d.va,
            .out_va = sub_out_d.va,
            .m_tokens = m,
            .hidden_size = H,
            .top_k = top_k,
            .pad = 0,
        };
        const st_dn = try benchKernelList(device, q, sig, pool, sys_freq, iters, &.{
            .{
                .kern = bk.mtp_moe_down_w8a16,
                .grid = .{ (H + 1) / 2, m * top_k, 1 },
                .block = .{ 64, 1, 1 },
                .args_bytes = std.mem.asBytes(&dn_args),
            },
            .{
                .kern = bk.moe_combine,
                .grid = .{ m, 1, 1 },
                .block = .{ 256, 1, 1 },
                .args_bytes = std.mem.asBytes(&cb_args),
            },
        });
        const dn_bytes = @as(f64, @floatFromInt(@as(usize, top_k) * (H * inter + H * 4)));
        try out.print("  {s:<28} K={d:4} H={d:4} I={d:4} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s ({d:.2} MB)\n", .{
            "mtp_moe_dn+comb_w8_m1", top_k, H, inter, iters, st_dn.avg_us, st_dn.best_us, st_dn.wall_avg_us, dn_bytes / (st_dn.avg_us * 1.0e3), dn_bytes / 1.0e6,
        });

        // Fused vs unfused shared-expert gate+up+swiglu (m=1, N=320, K=2560)
        const sh_inter: u32 = 320;
        const sh_up_tmp_d = try arena.alloc(sh_inter * 2, 256);
        const sh_gu_ref_d = try arena.alloc(sh_inter * 2, 256);
        const sh_gu_fused_d = try arena.alloc(sh_inter * 2, 256);
        const w_g_va = w13_d.va;
        const w_g_sc = w13_sc_d.va;
        const w_u_va = w13_d.va + @as(u64, inter) * H;
        const w_u_sc = w13_sc_d.va + @as(u64, inter) * 4;
        const sg_da = abi.Hix2Qwen4MtpDenseW8Args{
            .x_va = x_d.va,
            .w_u8_va = w_g_va,
            .w_scale_va = w_g_sc,
            .out_va = sh_gu_ref_d.va,
            .m_tokens = m,
            .n_rows = sh_inter,
            .k_cols = H,
            .pad = 0,
        };
        const su_da = abi.Hix2Qwen4MtpDenseW8Args{
            .x_va = x_d.va,
            .w_u8_va = w_u_va,
            .w_scale_va = w_u_sc,
            .out_va = sh_up_tmp_d.va,
            .m_tokens = m,
            .n_rows = sh_inter,
            .k_cols = H,
            .pad = 0,
        };
        const sw_da = abi.Hix2Qwen4MtpSwigluArgs{
            .gate_va = sh_gu_ref_d.va,
            .up_va = sh_up_tmp_d.va,
            .out_va = sh_gu_ref_d.va,
            .n_elems = sh_inter,
            .pad = 0,
        };
        const gusw_da = abi.Hix2Qwen4MtpDenseGateUpSwigluW8Args{
            .x_va = x_d.va,
            .w_gate_u8_va = w_g_va,
            .w_gate_scale_va = w_g_sc,
            .w_up_u8_va = w_u_va,
            .w_up_scale_va = w_u_sc,
            .out_va = sh_gu_fused_d.va,
            .m_tokens = m,
            .n_rows = sh_inter,
            .k_cols = H,
            .pad = 0,
        };
        const st_sh_unfused = try benchKernelList(device, q, sig, pool, sys_freq, iters, &.{
            .{ .kern = bk.mtp_dense_w8a16, .grid = .{ (sh_inter + 3) / 4, 1, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&sg_da) },
            .{ .kern = bk.mtp_dense_w8a16, .grid = .{ (sh_inter + 3) / 4, 1, 1 }, .block = .{ 128, 1, 1 }, .args_bytes = std.mem.asBytes(&su_da) },
            .{ .kern = bk.mtp_swiglu, .grid = .{ ((sh_inter >> 2) + 255) / 256, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&sw_da) },
        });
        const st_sh_fused = try benchKernelList(device, q, sig, pool, sys_freq, iters, &.{.{
            .kern = bk.mtp_dense_gate_up_swiglu_w8a16,
            .grid = .{ (sh_inter + 3) / 4, 1, 1 },
            .block = .{ 128, 1, 1 },
            .args_bytes = std.mem.asBytes(&gusw_da),
        }});
        try device.submitKernelEx(q, bk.mtp_dense_w8a16, .{ (sh_inter + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sg_da), null, batchDispatchOpts(false));
        try device.submitKernelEx(q, bk.mtp_dense_w8a16, .{ (sh_inter + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&su_da), null, batchDispatchOpts(false));
        try device.submitKernelEx(q, bk.mtp_swiglu, .{ ((sh_inter >> 2) + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_da), null, batchDispatchOpts(false));
        try device.submitKernelEx(q, bk.mtp_dense_gate_up_swiglu_w8a16, .{ (sh_inter + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&gusw_da), sig, batchDispatchOpts(true));
        try device.waitSignal(q, sig, 10_000_000_000);
        var sh_ref_h: [sh_inter]u16 = undefined;
        var sh_fus_h: [sh_inter]u16 = undefined;
        try arena.copyOut(device, std.mem.sliceAsBytes(&sh_ref_h), sh_gu_ref_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(&sh_fus_h), sh_gu_fused_d);
        var sh_max_abs: f64 = 0.0;
        var sh_diff_sq: f64 = 0.0;
        var sh_ref_sq: f64 = 0.0;
        for (0..sh_inter) |i| {
            const rv = util.common.f16BitsToF64(sh_ref_h[i]);
            const fv = util.common.f16BitsToF64(sh_fus_h[i]);
            const d = @abs(rv - fv);
            if (d > sh_max_abs) sh_max_abs = d;
            sh_diff_sq += d * d;
            sh_ref_sq += rv * rv;
        }
        const sh_rel_l2 = @sqrt(sh_diff_sq / @max(sh_ref_sq, 1.0e-12));
        try out.print("  {s:<28} M=   1 N= 320 K=2560 it={d:3} | avg={d:8.2} us  wall={d:8.2} us (vs unfused avg={d:6.2} wall={d:6.2}, max_abs={e:.2}, rel_l2={e:.2})\n", .{
            "mtp_sh_gu_swiglu_fused", iters, st_sh_fused.avg_us, st_sh_fused.wall_avg_us, st_sh_unfused.avg_us, st_sh_unfused.wall_avg_us, sh_max_abs, sh_rel_l2,
        });
        if (sh_max_abs >= 1.0e-2 or sh_rel_l2 >= 2.0e-3 or std.math.isNan(sh_max_abs) or std.math.isNan(sh_rel_l2)) return error.VerificationFailed;

        // Fused vs unfused embed_int8 + gemma_rmsnorm (m=1, H=2560)
        const emb_vocab: u32 = 256;
        const tok_id_h = [_]u32{42};
        const emb_i8_h = try allocator.alloc(i8, @as(usize, emb_vocab) * H);
        defer allocator.free(emb_i8_h);
        var e_rng: u32 = 0xE501;
        for (emb_i8_h) |*v| v.* = @intCast(@as(i32, @intCast(xs32(&e_rng) % 200)) - 100);
        const emb_sc_h = try allocator.alloc(u16, emb_vocab);
        defer allocator.free(emb_sc_h);
        qwen4_test.fillDetF16(emb_sc_h, 0xE502, 0.02);
        const norm_w_h = try allocator.alloc(u16, H);
        defer allocator.free(norm_w_h);
        qwen4_test.fillDetF16(norm_w_h, 0xE503, 0.1);

        const tid_d = try arena.allocUpload(device, std.mem.sliceAsBytes(&tok_id_h), 256);
        const ei8_d = try arena.allocUpload(device, std.mem.sliceAsBytes(emb_i8_h), 256);
        const esc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(emb_sc_h), 256);
        const nw_d = try arena.allocUpload(device, std.mem.sliceAsBytes(norm_w_h), 256);
        const emb_tmp_d = try arena.alloc(H * 2, 256);
        const emb_ref_d = try arena.alloc(H * 2, 256);
        const emb_fus_d = try arena.alloc(H * 2, 256);

        const em_da = abi.Hix2Qwen4EmbedInt8Args{
            .tok_ids_va = tid_d.va,
            .row_i8_va = ei8_d.va,
            .row_scale_va = esc_d.va,
            .out_f16_va = emb_tmp_d.va,
            .m_tokens = m,
            .hidden_size = H,
            .vocab_size = emb_vocab,
            .pad = 0,
        };
        const gn_da = abi.Hix2Qwen4MtpGemmaNormArgs{
            .x_va = emb_tmp_d.va,
            .weight_va = nw_d.va,
            .out_va = emb_ref_d.va,
            .m_tokens = m,
            .dim = H,
            .eps = 1.0e-6,
            .pad = 0,
        };
        const eg_da = abi.Hix2Qwen4MtpEmbedGemmaNormArgs{
            .tok_ids_va = tid_d.va,
            .row_i8_va = ei8_d.va,
            .row_scale_va = esc_d.va,
            .norm_w_va = nw_d.va,
            .out_va = emb_fus_d.va,
            .m_tokens = m,
            .hidden_size = H,
            .vocab_size = emb_vocab,
            .eps = 1.0e-6,
        };
        const st_em_unfused = try benchKernelList(device, q, sig, pool, sys_freq, iters, &.{
            .{ .kern = bk.embed_int8, .grid = .{ 1, H / 256, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&em_da) },
            .{ .kern = bk.mtp_gemma_rmsnorm, .grid = .{ 1, 1, 1 }, .block = .{ 256, 1, 1 }, .args_bytes = std.mem.asBytes(&gn_da) },
        });
        const st_em_fused = try benchKernelList(device, q, sig, pool, sys_freq, iters, &.{.{
            .kern = bk.mtp_embed_gemma_norm,
            .grid = .{ 1, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&eg_da),
        }});
        try device.submitKernelEx(q, bk.embed_int8, .{ 1, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_da), null, batchDispatchOpts(false));
        try device.submitKernelEx(q, bk.mtp_gemma_rmsnorm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gn_da), null, batchDispatchOpts(false));
        try device.submitKernelEx(q, bk.mtp_embed_gemma_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&eg_da), sig, batchDispatchOpts(true));
        try device.waitSignal(q, sig, 10_000_000_000);
        const e_ref_h = try allocator.alloc(u16, H);
        defer allocator.free(e_ref_h);
        const e_fus_h = try allocator.alloc(u16, H);
        defer allocator.free(e_fus_h);
        try arena.copyOut(device, std.mem.sliceAsBytes(e_ref_h), emb_ref_d);
        try arena.copyOut(device, std.mem.sliceAsBytes(e_fus_h), emb_fus_d);
        var e_max_abs: f64 = 0.0;
        for (0..H) |i| {
            const d = @abs(util.common.f16BitsToF64(e_ref_h[i]) - util.common.f16BitsToF64(e_fus_h[i]));
            if (d > e_max_abs) e_max_abs = d;
        }
        try out.print("  {s:<28} M=   1 H=2560        it={d:3} | avg={d:8.2} us  wall={d:8.2} us (vs unfused avg={d:6.2} wall={d:6.2}, max_abs={e:.2})\n", .{
            "mtp_embed_gemma_norm", iters, st_em_fused.avg_us, st_em_fused.wall_avg_us, st_em_unfused.avg_us, st_em_unfused.wall_avg_us, e_max_abs,
        });
        if (e_max_abs >= 1.0e-3 or std.math.isNan(e_max_abs)) return error.VerificationFailed;
    }

    // 5. mtp_q4_lm_argmax_part (V=62080, H=2560)
    arena.reset(saved);
    {
        const x_h = try allocator.alloc(u16, H);
        defer allocator.free(x_h);
        qwen4_test.fillDetF16(x_h, 0xC401, 0.02);
        const w_q4_words: usize = @as(usize, vocab_loc) * (H >> 3); // 8 weights per u32
        const w_q4_h = try allocator.alloc(u32, w_q4_words);
        defer allocator.free(w_q4_h);
        var rng: u32 = 0xC402;
        for (w_q4_h) |*w| w.* = xs32(&rng);
        const w_sc_h = try allocator.alloc(u16, @as(usize, vocab_loc) * n_groups);
        defer allocator.free(w_sc_h);
        qwen4_test.fillDetF16(w_sc_h, 0xC403, 0.02);

        const x_d = try arena.allocUpload(device, std.mem.sliceAsBytes(x_h), 256);
        const w_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_q4_h), 256);
        const sc_d = try arena.allocUpload(device, std.mem.sliceAsBytes(w_sc_h), 256);
        const pval_d = try arena.alloc(256 * 4, 256);
        const pidx_d = try arena.alloc(256 * 4, 256);

        const n_parts: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (vocab_loc + 255) / 256));
        const q_args = abi.Hix2Qwen4MtpQ4LmArgmaxArgs{
            .x_va = x_d.va,
            .w_q4_va = w_d.va,
            .w_scale_va = sc_d.va,
            .part_val_va = pval_d.va,
            .part_idx_va = pidx_d.va,
            .vocab_local = vocab_loc,
            .hidden_size = H,
            .col_off = 0,
            .seed = abi.HIX2_SEED_COL,
            .rot_in = 128,
            .pad = 0,
        };
        const st_q4 = try benchKernelList(device, q, sig, pool, sys_freq, iters, &.{.{
            .kern = bk.mtp_q4_lm_argmax_part,
            .grid = .{ n_parts, 1, 1 },
            .block = .{ 256, 1, 1 },
            .args_bytes = std.mem.asBytes(&q_args),
        }});
        const q4_bytes = @as(f64, @floatFromInt(w_q4_words * 4 + @as(usize, vocab_loc) * n_groups * 2));
        try out.print("  {s:<28} M=   1 V={d:5} H={d:4} it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | {d:6.2} GB/s ({d:.2} MB)\n", .{
            "mtp_q4_lm_argmax", vocab_loc, H, iters, st_q4.avg_us, st_q4.best_us, st_q4.wall_avg_us, q4_bytes / (st_q4.avg_us * 1.0e3), q4_bytes / 1.0e6,
        });
    }
}

fn benchMtpDraftChainOnEngine(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    eng: *Qwen4Engine,
    pos_start: u32,
    n_iters: u32,
    label: []const u8,
    out: *std.Io.Writer,
) !void {
    const mtp = if (eng.mtp) |*m| m else return error.VerificationFailed;
    const w: usize = @intCast(eng.tp_world);
    const mc = &eng.w.mc;
    const HCH: usize = @as(usize, mc.hc_count) * @as(usize, mc.hidden_size);
    const s_bytes: usize = HCH * 2;
    const ring_bytes: usize = mtp.ranks[0].idx_k_ring[0].size;
    const n_steps: usize = 4;
    const sl0 = &eng.slots[0];
    try eng.zeroSlotState(sl0);

    var dummy_toks: [4]u32 = .{ 11, 22, 33, 44 };
    const kv_item = [_]@import("mtp.zig").MtpBatchItem{.{
        .sl_idx = 0,
        .tokens = &dummy_toks,
        .pos_start = pos_start,
        .do_sample = false,
        .sampling = .{},
    }};
    try mtp.prepareDraftKvRange(eng, &kv_item);

    // Seed non-zero initial last_s_mtp[0] and idx_k_ring[0] reproducibly on all ranks.
    const init_s_h = try allocator.alloc(u16, HCH);
    defer allocator.free(init_s_h);
    qwen4_test.fillDetF16(init_s_h, 0xD417, 0.05);
    const init_ring_h = try allocator.alloc(u16, ring_bytes / 2);
    defer allocator.free(init_ring_h);
    qwen4_test.fillDetF16(init_ring_h, 0xD418, 0.05);
    const ref_s_h = try allocator.alloc(u16, HCH);
    defer allocator.free(ref_s_h);
    const mega_s_h = try allocator.alloc(u16, HCH);
    defer allocator.free(mega_s_h);

    const restoreInitState = struct {
        fn call(
            dev: hal.DeviceHAL,
            e: *Qwen4Engine,
            m: *@import("mtp.zig").MtpRuntime,
            s_bytes_u: []const u8,
            ring_bytes_u: []const u8,
        ) !void {
            const world: usize = @intCast(e.tp_world);
            for (0..world) |r| {
                const rr = &m.ranks[r];
                try rr.arena.copyIn(dev, .{
                    .va = rr.last_s_mtp.va,
                    .offset = rr.last_s_mtp.offset,
                    .size = s_bytes_u.len,
                }, s_bytes_u);
                try rr.arena.copyIn(dev, .{
                    .va = rr.idx_k_ring[0].va,
                    .offset = rr.idx_k_ring[0].offset,
                    .size = ring_bytes_u.len,
                }, ring_bytes_u);
            }
        }
    }.call;

    const prev_no_mega = mtp.no_mega;
    defer mtp.no_mega = prev_no_mega;

    var ref_toks: [4]u32 = @splat(0);
    var mega_toks: [4]u32 = @splat(0);
    try restoreInitState(device, eng, mtp, std.mem.sliceAsBytes(init_s_h), std.mem.sliceAsBytes(init_ring_h));
    mtp.no_mega = true;
    try mtp.mtpDraftChainGreedy(eng, 0, 17, pos_start, n_steps, &ref_toks);
    try mtp.ranks[0].arena.copyOut(device, std.mem.sliceAsBytes(ref_s_h), .{
        .va = mtp.ranks[0].last_s_mtp.va,
        .offset = mtp.ranks[0].last_s_mtp.offset,
        .size = s_bytes,
    });

    try restoreInitState(device, eng, mtp, std.mem.sliceAsBytes(init_s_h), std.mem.sliceAsBytes(init_ring_h));
    mtp.no_mega = false;
    try mtp.mtpDraftChainGreedy(eng, 0, 17, pos_start, n_steps, &mega_toks);
    if (!mtp.mega_eligible) {
        try out.print("  [FAIL] {s}: mtp_draft_mega not eligible (fell back to AQL)\n", .{label});
        return error.VerificationFailed;
    }
    try mtp.ranks[0].arena.copyOut(device, std.mem.sliceAsBytes(mega_s_h), .{
        .va = mtp.ranks[0].last_s_mtp.va,
        .offset = mtp.ranks[0].last_s_mtp.offset,
        .size = s_bytes,
    });

    var exact_toks: usize = 0;
    for (0..n_steps) |si| {
        if (ref_toks[si] == mega_toks[si]) exact_toks += 1;
    }
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var non_finite: usize = 0;
    for (ref_s_h, mega_s_h) |rv, mv| {
        const rf = util.common.f16BitsToF64(rv);
        const mf = util.common.f16BitsToF64(mv);
        if (!std.math.isFinite(mf)) non_finite += 1;
        const d = rf - mf;
        diff_sq += d * d;
        ref_sq += rf * rf;
    }
    const rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else @sqrt(diff_sq);
    if (exact_toks != n_steps or non_finite != 0 or rel_l2 >= 1.0e-3 or std.math.isNan(rel_l2)) {
        try out.print(
            "  [FAIL] {s} parity: tok={d}/{d} non_finite={d} rel_l2={e:.3}\n    ref ={any}\n    mega={any}\n",
            .{ label, exact_toks, n_steps, non_finite, rel_l2, ref_toks, mega_toks },
        );
        return error.VerificationFailed;
    }

    // Check cross-rank parity on TP > 1
    if (w > 1) {
        const r1_s_h = try allocator.alloc(u16, HCH);
        defer allocator.free(r1_s_h);
        try mtp.ranks[1].arena.copyOut(device, std.mem.sliceAsBytes(r1_s_h), .{
            .va = mtp.ranks[1].last_s_mtp.va,
            .offset = mtp.ranks[1].last_s_mtp.offset,
            .size = s_bytes,
        });
        var tp_diff: usize = 0;
        for (mega_s_h, r1_s_h) |a, b| {
            if (a != b) tp_diff += 1;
        }
        if (tp_diff != 0) {
            try out.print("  [FAIL] {s} cross-rank last_s diff={d}\n", .{ label, tp_diff });
            return error.VerificationFailed;
        }
    }

    const n_warm: u32 = 3;
    const iters_bench: u32 = @max(@as(u32, 6), @min(n_iters, 20));
    var wall_ref_ns: i128 = 0;
    var wall_mega_ns: i128 = 0;
    for ([_]bool{ true, false }) |use_no_mega| {
        mtp.no_mega = use_no_mega;
        var sum_ns: i128 = 0;
        for (0..(n_warm + iters_bench)) |it| {
            const t0 = nowNs();
            try mtp.mtpDraftChainGreedy(eng, 0, 17, pos_start, n_steps, &mega_toks);
            const t1 = nowNs();
            if (it >= n_warm) sum_ns += (t1 - t0);
        }
        if (use_no_mega) wall_ref_ns = sum_ns else wall_mega_ns = sum_ns;
    }
    const ref_us = @as(f64, @floatFromInt(wall_ref_ns)) / (@as(f64, @floatFromInt(iters_bench)) * 1.0e3);
    const mega_us = @as(f64, @floatFromInt(wall_mega_ns)) / (@as(f64, @floatFromInt(iters_bench)) * 1.0e3);
    const speedup = if (mega_us > 0.0) ref_us / mega_us else 0.0;
    try out.print(
        "  {s:<28} S=   4 H={d:4} it={d:3} | ref_aql={d:8.2} us ({d:6.1}/tok) -> mega={d:8.2} us ({d:6.1}/tok) | {d:.2}x (tok={d}/{d} s_rel_l2={e:.2})\n",
        .{ label, mc.hidden_size, iters_bench, ref_us, ref_us / 4.0, mega_us, mega_us / 4.0, speedup, exact_toks, n_steps, rel_l2 },
    );
}

fn benchMtpDraftChainSingleGpu(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_list: []const u32,
    n_iters: u32,
    out: *std.Io.Writer,
) !void {
    const dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_q4kb_mtp1");
    defer {
        inline for (.{ "config.json", "model.safetensors", "mtp.safetensors", "model.hix2pack" }) |fname| {
            if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir, fname }, 0)) |p| {
                defer allocator.free(p);
                _ = linux.unlink(p.ptr);
            } else |_| {}
        }
        if (allocator.allocSentinel(u8, dir.len, 0)) |dz| {
            defer allocator.free(dz);
            @memcpy(dz, dir);
            _ = linux.rmdir(dz.ptr);
        } else |_| {}
        allocator.free(dir);
    }
    const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{dir});
    defer allocator.free(pack_path);
    const mtp_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{dir});
    defer allocator.free(mtp_path);

    try pack_qwen4_test.writeSyntheticQwen4V61FlashNextProdSafetensors(allocator, dir, 256, 640, 16, 4);
    {
        var discard_buf: [256]u8 = undefined;
        var disc = std.Io.Writer.Discarding.init(&discard_buf);
        _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, dir, pack_path, false, &disc.writer);
    }
    try pack_qwen4_test.writeSyntheticQwen4MtpSafetensorsEx(allocator, dir, "mtp.safetensors", 640, 16, 0xF1A5, 2560, 320, 24);

    var eng = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
        .max_seq_len = 64,
        .max_chunk = 32,
        .max_active_seqs = 1,
        .served_model_name = "qwen4-mtp1-bench",
        .ple_storage = .ram,
        .enable_megakernel = false,
        .speculator_mode = .mtp,
        .mtp_model_path = mtp_path,
    }, 1, topo, gpu_list[0..1], null);
    defer eng.deinit();

    try benchMtpDraftChainOnEngine(allocator, device, eng, 8, n_iters, "mtp_draft_mega_1gpu_4step", out);
}

fn collectVerifyBenchTokens(
    allocator: std.mem.Allocator,
    eng: *Qwen4Engine,
    prompt: []const u32,
    max_tokens: u32,
) ![]u32 {
    var toks = std.ArrayList(u32).empty;
    errdefer toks.deinit(allocator);
    const id = try eng.enqueue(prompt, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    var done = false;
    var guard: usize = 0;
    while (!done) {
        if (guard > 4096) return error.Timeout;
        guard += 1;
        _ = try eng.step();
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id != id) continue;
            if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > toks.items.len) {
                try toks.append(allocator, d.token_id);
            }
            if (d.finished) done = true;
        }
    }
    return try toks.toOwnedSlice(allocator);
}

fn prepareVerifyMegaBenchState(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    eng_vm: *Qwen4Engine,
    vm_prompt: []const u32,
    bench_toks: []const u32,
    m_ver: u32,
    ple_buf_idx: u32,
    w: usize,
) !void {
    const sl0 = &eng_vm.slots[0];
    sl0.history.clearRetainingCapacity();
    try eng_vm.zeroSlotState(sl0);
    try sl0.history.appendSlice(allocator, vm_prompt);
    _ = try eng_vm.forwardChunk(sl0, vm_prompt, 0, true, .{ .max_tokens = 16, .temperature = 0.0 });
    try sl0.history.appendSlice(allocator, bench_toks);

    const mc = &eng_vm.w.mc;
    if (eng_vm.w.num_ple_layers > 0) {
        const ple_dim: usize = mc.ple_embed_dim;
        const ple_e_stride: usize = types.pleEStrideBytes(m_ver, ple_dim);
        const ng_eos: u32 = mc.eos_token_id orelse mc.eosTokenSlice()[0];
        if (eng_vm.ple_worker.use_async) {
            eng_vm.batch_ple_slices[0] = .{
                .history_ptr = sl0.history.items.ptr,
                .history_len = sl0.history.items.len,
                .pos_start = @intCast(vm_prompt.len),
                .tok_off = 0,
                .len = m_ver,
            };
            try eng_vm.ple_worker.startJob(@intCast(ple_buf_idx), m_ver, ple_e_stride, ng_eos, eng_vm.batch_ple_slices[0..1]);
            try eng_vm.ple_worker.waitDone();
        } else {
            const rid_stride: usize = @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
            for (eng_vm.w.layers) |*lw| {
                const pw = if (lw.ple) |*p| p else continue;
                const n_ng_heads: usize = pw.ngram_offsets.len;
                const rids_slice = eng_vm.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. m_ver * n_ng_heads];
                const e_slice = eng_vm.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0 .. m_ver * ple_dim];
                try ngram.computeNgramRowIdsFromHistory(
                    sl0.history.items,
                    @intCast(vm_prompt.len),
                    m_ver,
                    ng_eos,
                    mc.ngram_size,
                    mc.heads_per_ngram,
                    pw.layer_multipliers,
                    pw.ngram_vocab_sizes,
                    pw.ngram_offsets,
                    rids_slice,
                );
                switch (pw.ngram_backing) {
                    .ram => |rb| try ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice),
                    .disk => {},
                }
            }
            const up_bytes = (eng_vm.w.num_ple_layers - 1) * ple_e_stride + m_ver * ple_dim * 2;
            for (0..w) |r| {
                const rk = eng_vm.rankAt(r);
                try rk.scratch_arena.copyIn(device, rk.scratch.ple_e, std.mem.sliceAsBytes(eng_vm.host_ngram_f16)[0..up_bytes]);
            }
        }
    }
}

fn benchVerifyMoe4L(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    eng_vm: *Qwen4Engine,
    m_ver: u32,
    w: usize,
    sys_freq: u64,
    n_warm: u32,
    n_iters: u32,
    label: []const u8,
    out: *std.Io.Writer,
) !void {
    const mc = &eng_vm.w.mc;
    const n_layers_vm: u32 = mc.num_hidden_layers;
    const vm0 = eng_vm.verifyMegaWorkerAt(0);
    const verify_state_vas = blk_st: {
        var arr: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            const vmw = eng_vm.verifyMegaWorkerAt(r);
            arr[r] = vmw.state_slice.va;
            const rk = eng_vm.rankAt(r);
            const sh_x_bytes: usize = @as(usize, m_ver) * mc.hidden_size;
            const copy_words: u32 = @intCast(sh_x_bytes / 4);
            for (0..@as(usize, mc.num_experts_per_tok)) |kp| {
                const copy_a = abi.Hix2CopyBytesU32Args{
                    .src_va = rk.scratch.sh_x_i8.va,
                    .dst_va = rk.scratch.x_i8.va + @as(u64, kp) * @as(u64, sh_x_bytes),
                    .count_u32 = copy_words,
                    .pad = 0,
                };
                try device.submitKernelEx(rk.q, rk.k.copy_bytes_u32, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&copy_a), null, batchDispatchOpts(false));
                const copy_sc = abi.Hix2CopyBytesU32Args{
                    .src_va = rk.scratch.sh_x_sc.va,
                    .dst_va = rk.scratch.x_sc.va + @as(u64, kp * m_ver) * 4,
                    .count_u32 = m_ver,
                    .pad = 0,
                };
                try device.submitKernelEx(rk.q, rk.k.copy_bytes_u32, .{ 1, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&copy_sc), null, batchDispatchOpts(kp + 1 == @as(usize, mc.num_experts_per_tok)));
            }
            try device.submitBarrier(rk.q, &.{}, rk.sig);
        }
        for (0..w) |r| {
            const rk = eng_vm.rankAt(r);
            try device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
        break :blk_st arr;
    };

    var start_sig = try device.allocSignal(0);
    defer device.freeSignal(0, start_sig);

    var moe_sum_us: f64 = 0.0;
    var moe_best_us: f64 = std.math.inf(f64);
    var moe_sum_wall_ns: i128 = 0;

    for (0..(n_warm + n_iters)) |it| {
        const tw0 = nowNs();
        for (0..w) |r| {
            const rk = eng_vm.rankAt(r);
            const grid_ctas = megakernel.maxResidentCtasWithSgpr(device.gpuInfo(rk.dev_idx), 256, 0, rk.k.verify_moe_layer_v6_tp);
            for (0..n_layers_vm) |li| {
                const is_first = (li == 0);
                const is_last = (li + 1 == n_layers_vm);
                const m_args = abi.Hix2Qwen4VerifyMoeLayerArgs{
                    .state_va = verify_state_vas[r],
                    .next_norm_va = if (is_last) rk.w.final_hc_norm.va else if (rk.w.layers[li + 1].ple != null) 0 else rk.w.layers[li + 1].attn_hc.norm.va,
                    .layer_idx = @intCast(li),
                    .m_tokens = m_ver,
                    .flags = 0,
                    .pad = 0,
                };
                const s_ptr: ?*hal.Signal = if (r == 0 and is_first)
                    &start_sig
                else if (is_last)
                    &eng_vm.verifyMegaWorkerAt(r).worker_sig
                else
                    null;
                try device.submitKernelEx(
                    rk.q,
                    rk.k.verify_moe_layer_v6_tp,
                    .{ grid_ctas, 1, 1 },
                    .{ 256, 1, 1 },
                    0,
                    std.mem.asBytes(&m_args),
                    s_ptr,
                    batchDispatchOpts(true),
                );
            }
        }
        for (0..w) |r| {
            const vmw = eng_vm.verifyMegaWorkerAt(r);
            try device.waitSignal(eng_vm.rankAt(r).q, &vmw.worker_sig, 10_000_000_000);
        }
        const tw1 = nowNs();
        if (it >= n_warm) {
            const ts0 = device.readSignalTs(&start_sig);
            const ts1 = device.readSignalTs(&vm0.worker_sig);
            if (ts0.start_ts != 0 and ts1.end_ts > ts0.start_ts) {
                const gpu_us = ticksToUs(ts1.end_ts - ts0.start_ts, sys_freq);
                moe_sum_us += gpu_us;
                moe_best_us = @min(moe_best_us, gpu_us);
            }
            moe_sum_wall_ns += (tw1 - tw0);
        }
    }

    // Cross-rank P2P parity & finite sanity check on `sub_out_va` (`m_ver * H` FP16)
    const sub_bytes: usize = @as(usize, m_ver) * mc.hidden_size * 2;
    const r0_host = try allocator.alloc(u16, @as(usize, m_ver) * mc.hidden_size);
    defer allocator.free(r0_host);
    const r1_host = try allocator.alloc(u16, @as(usize, m_ver) * mc.hidden_size);
    defer allocator.free(r1_host);
    const rk0_sub = eng_vm.rankAt(0).scratch.sub_out;
    const rk1_sub = eng_vm.rankAt(1).scratch.sub_out;
    try eng_vm.rankAt(0).scratch_arena.copyOut(device, std.mem.sliceAsBytes(r0_host), .{ .va = rk0_sub.va, .offset = rk0_sub.offset, .size = sub_bytes });
    try eng_vm.rankAt(1).scratch_arena.copyOut(device, std.mem.sliceAsBytes(r1_host), .{ .va = rk1_sub.va, .offset = rk1_sub.offset, .size = sub_bytes });
    var p2p_diff: u32 = 0;
    var non_finite: u32 = 0;
    var nz_cnt: usize = 0;
    for (r0_host, r1_host) |v0, v1| {
        const f0: f32 = @floatCast(@as(f16, @bitCast(v0)));
        if (!std.math.isFinite(f0)) non_finite += 1;
        if (f0 != 0.0) nz_cnt += 1;
        if (v0 != v1) p2p_diff += 1;
    }
    if (non_finite != 0 or nz_cnt == 0 or p2p_diff != 0) {
        try out.print("  [FAIL] {s} check: non_finite={d} nz={d} p2p_diff={d}\n", .{ label, non_finite, nz_cnt, p2p_diff });
        return error.VerificationFailed;
    }

    const moe_avg_us = moe_sum_us / @as(f64, @floatFromInt(n_iters));
    const moe_wall_us = @as(f64, @floatFromInt(moe_sum_wall_ns)) / (@as(f64, @floatFromInt(n_iters)) * 1.0e3);
    const moe_48l_ms = moe_avg_us * 12.0 / 1000.0;
    try out.print(
        "  {s:<28} M=   6 H=2560 tok_k=10 it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | proj_48L={d:6.2} ms (perL={d:5.1} us p2p_diff=0)\n",
        .{ label, n_iters, moe_avg_us, moe_best_us, moe_wall_us, moe_48l_ms, moe_avg_us / @as(f64, @floatFromInt(n_layers_vm)) },
    );
}

fn benchVerifyMegaGroup(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_list: []const u32,
    sys_freq: u64,
    iters_heavy: u32,
    out: *std.Io.Writer,
) !void {
    const w: usize = gpu_list.len;
    if (w != 4) {
        try out.print("\n--- [7/7] Verify Megakernel (skipped: requires TP=4, got {d}) ---\n", .{w});
        return;
    }
    try out.print("\n--- [7/7] Verify Megakernel (m=6, Flash-Next prod codebooks, TP=4) ---\n", .{});

    const vm_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_q4kb_vm");
    defer {
        inline for (.{ "config.json", "model.safetensors", "mtp.safetensors", "model.hix2pack", "model39.hix2pack" }) |fname| {
            if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ vm_dir, fname }, 0)) |p| {
                defer allocator.free(p);
                _ = linux.unlink(p.ptr);
            } else |_| {}
        }
        if (allocator.allocSentinel(u8, vm_dir.len, 0)) |dz| {
            defer allocator.free(dz);
            @memcpy(dz, vm_dir);
            _ = linux.rmdir(dz.ptr);
        } else |_| {}
        allocator.free(vm_dir);
    }
    const vm_pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{vm_dir});
    defer allocator.free(vm_pack_path);
    const vm_mtp_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{vm_dir});
    defer allocator.free(vm_mtp_path);

    const fn_vocab: usize = 256;
    const fn_inter: usize = 640;
    const fn_n_exp: usize = 64;
    try pack_qwen4_test.writeSyntheticQwen4V61FlashNextProdSafetensors(allocator, vm_dir, fn_vocab, fn_inter, fn_n_exp, 4);
    {
        var discard_buf: [256]u8 = undefined;
        var disc = std.Io.Writer.Discarding.init(&discard_buf);
        _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, vm_dir, vm_pack_path, false, &disc.writer);
    }
    try pack_qwen4_test.writeSyntheticQwen4MtpSafetensorsEx(allocator, vm_dir, "mtp.safetensors", fn_inter, fn_n_exp, 0xF1A5, 2560, 320, 24);

    const vm_prompt = [_]u32{ 5, 19, 42, 7, 99, 13, 27, 61 };
    const parity_gen: u32 = 6;

    const eager_toks = blk_e: {
        var eng_e = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, vm_pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 32,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-vm-bench-eager",
            .ple_storage = .ram,
            .enable_megakernel = false,
            .speculator_mode = .none,
        }, 4, topo, gpu_list, null);
        defer eng_e.deinit();
        break :blk_e try collectVerifyBenchTokens(allocator, eng_e, &vm_prompt, parity_gen);
    };
    defer allocator.free(eager_toks);

    var eng_vm = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, vm_pack_path, .{
        .max_seq_len = 64,
        .max_chunk = 32,
        .max_active_seqs = 2,
        .served_model_name = "qwen4-vm-bench",
        .ple_storage = .ram,
        .enable_megakernel = true,
        .speculator_mode = .mtp,
        .mtp_model_path = vm_mtp_path,
    }, 4, topo, gpu_list, null);
    defer eng_vm.deinit();

    if (eng_vm.verify_mega_worker == null or eng_vm.mtp == null) return error.VerificationFailed;
    for (eng_vm.mtp.?.slots) |*ms| {
        ms.sched.max_draft = 5;
        ms.sched.probe_k = 5;
        ms.sched.ema_accept = 1.0;
    }

    const vm_toks = try collectVerifyBenchTokens(allocator, eng_vm, &vm_prompt, parity_gen);
    defer allocator.free(vm_toks);
    const vm_steps_par = eng_vm.verify_mega_worker.?.steps_executed;
    const spec_steps_par = eng_vm.total_spec_steps;
    if (!std.mem.eql(u32, eager_toks, vm_toks) or vm_steps_par == 0 or spec_steps_par == 0) {
        try out.print(
            "  [FAIL] verify_mega_m6 parity: vm_steps={d} spec_steps={d}\n    eager={any}\n    vm   ={any}\n",
            .{ vm_steps_par, spec_steps_par, eager_toks, vm_toks },
        );
        return error.VerificationFailed;
    }

    // Prepare clean KV/GDN state at pos=8 and steady-state PLE buffer for 6 tokens.
    const bench_toks = [_]u32{ 11, 22, 33, 44, 55, 66 };
    const mc = &eng_vm.w.mc;
    const m_ver: u32 = 6;
    const ple_buf_idx: u32 = 0;
    try prepareVerifyMegaBenchState(allocator, device, eng_vm, &vm_prompt, &bench_toks, m_ver, ple_buf_idx, w);

    const n_warm: u32 = 3;
    const n_iters: u32 = @max(@as(u32, 8), @min(iters_heavy, 20));
    var sum_ticks: u64 = 0;
    var best_ticks: u64 = std.math.maxInt(u64);
    var sum_wall_ns: i128 = 0;

    for (0..(n_warm + n_iters)) |it| {
        const tw0 = nowNs();
        var vseqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            vseqs[r] = try eng_vm.verifyMegaWorkerAt(r).launchRunOnceStep(
                m_ver,
                0,
                @intCast(vm_prompt.len),
                0,
                false,
                false,
                @backingInt(eng_vm.cfg.kv_mode),
                ple_buf_idx,
                mc.final_logit_softcapping,
                bench_toks,
            );
        }
        var cyc: u64 = 0;
        for (0..w) |r| {
            const vout = try eng_vm.verifyMegaWorkerAt(r).finishRunOnceStep(vseqs[r]);
            if (r == 0) cyc = vout.cycles;
        }
        const tw1 = nowNs();
        if (it >= n_warm) {
            sum_ticks += cyc;
            if (cyc < best_ticks) best_ticks = cyc;
            sum_wall_ns += (tw1 - tw0);
        }
    }

    const gpu_avg_us = ticksToUs(sum_ticks, sys_freq) / @as(f64, @floatFromInt(n_iters));
    const gpu_best_us = ticksToUs(best_ticks, sys_freq);
    const wall_avg_us = @as(f64, @floatFromInt(sum_wall_ns)) / (@as(f64, @floatFromInt(n_iters)) * 1.0e3);
    const proj_48l_ms = gpu_avg_us * 12.0 / 1000.0;
    try out.print(
        "  {s:<28} M=   6 H=2560 tok_k=10 it={d:3} | avg={d:8.2} us  best={d:8.2} us  wall={d:8.2} us | proj_48L={d:6.2} ms (parity {d}/{d})\n",
        .{ "verify_mega_m6_4L_prod", n_iters, gpu_avg_us, gpu_best_us, wall_avg_us, proj_48l_ms, parity_gen, parity_gen },
    );

    // [7b] Standalone dedicated high-VGPR MoE verify monokernel microbench (4L, M=6, TP4)
    try benchVerifyMoe4L(allocator, device, eng_vm, m_ver, w, sys_freq, n_warm, n_iters, "verify_moe_m6_4L_prod", out);

    // [7b-39bpw] Real-3.9bpw chunk-uniform {20,18} MoE verify microbench (4L, M=6, TP4)
    {
        try out.print("\n--- [7b-39bpw] MoE Verify 3.9bpw chunk-uniform {{20,18}} (4L, M=6, TP4) ---\n", .{});
        const pack39_path = try std.fmt.allocPrint(allocator, "{s}/model39.hix2pack", .{vm_dir});
        defer allocator.free(pack39_path);
        try writeMoe39bpwPack(allocator, vm_pack_path, pack39_path, @intCast(fn_n_exp), @intCast(fn_inter), 2560);

        const eager_toks39 = blk_e39: {
            var eng_e39 = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack39_path, .{
                .max_seq_len = 64,
                .max_chunk = 32,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-vm39-bench-eager",
                .ple_storage = .ram,
                .enable_megakernel = false,
                .speculator_mode = .none,
            }, 4, topo, gpu_list, null);
            defer eng_e39.deinit();
            break :blk_e39 try collectVerifyBenchTokens(allocator, eng_e39, &vm_prompt, parity_gen);
        };
        defer allocator.free(eager_toks39);

        var eng_vm39 = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack39_path, .{
            .max_seq_len = 64,
            .max_chunk = 32,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-vm39-bench",
            .ple_storage = .ram,
            .enable_megakernel = true,
            .speculator_mode = .mtp,
            .mtp_model_path = vm_mtp_path,
        }, 4, topo, gpu_list, null);
        defer eng_vm39.deinit();

        if (eng_vm39.verify_mega_worker == null or eng_vm39.mtp == null) return error.VerificationFailed;
        for (eng_vm39.mtp.?.slots) |*ms| {
            ms.sched.max_draft = 5;
            ms.sched.probe_k = 5;
            ms.sched.ema_accept = 1.0;
        }

        const vm_toks39 = try collectVerifyBenchTokens(allocator, eng_vm39, &vm_prompt, parity_gen);
        defer allocator.free(vm_toks39);
        const vm_steps_par39 = eng_vm39.verify_mega_worker.?.steps_executed;
        const spec_steps_par39 = eng_vm39.total_spec_steps;
        if (!std.mem.eql(u32, eager_toks39, vm_toks39) or vm_steps_par39 == 0 or spec_steps_par39 == 0) {
            try out.print(
                "  [FAIL] verify_moe_m6_4L_39bpw parity: vm_steps={d} spec_steps={d}\n    eager={any}\n    vm   ={any}\n",
                .{ vm_steps_par39, spec_steps_par39, eager_toks39, vm_toks39 },
            );
            return error.VerificationFailed;
        }
        try out.print("  {s:<28} M=   6 H=2560 tok_k=10 parity {d}/{d} (chunk-uniform cid 20/18)\n", .{ "verify_moe_39bpw_parity", parity_gen, parity_gen });

        try prepareVerifyMegaBenchState(allocator, device, eng_vm39, &vm_prompt, &bench_toks, m_ver, ple_buf_idx, w);
        const mc39 = &eng_vm39.w.mc;
        for (0..n_warm) |_| {
            var vseqs39: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            for (0..w) |r| {
                vseqs39[r] = try eng_vm39.verifyMegaWorkerAt(r).launchRunOnceStep(
                    m_ver,
                    0,
                    @intCast(vm_prompt.len),
                    0,
                    false,
                    false,
                    @backingInt(eng_vm39.cfg.kv_mode),
                    ple_buf_idx,
                    mc39.final_logit_softcapping,
                    bench_toks,
                );
            }
            for (0..w) |r| {
                _ = try eng_vm39.verifyMegaWorkerAt(r).finishRunOnceStep(vseqs39[r]);
            }
        }
        try benchVerifyMoe4L(allocator, device, eng_vm39, m_ver, w, sys_freq, n_warm, n_iters, "verify_moe_m6_4L_39bpw", out);
    }

    // [7c] Persistent MTP Draft Chain Monokernel A/B (4-step chain, TP4)
    try benchMtpDraftChainOnEngine(allocator, device, eng_vm, 8, iters_heavy, "mtp_draft_mega_tp4_4step", out);
}

pub fn runBenchQwen4Kernels(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_list: []const u32,
    cli_iters: u32,
    out: *std.Io.Writer,
) !void {
    const t_suite0 = nowNs();
    const iters_light: u32 = @max(@as(u32, 1), cli_iters);
    const iters_heavy: u32 = @max(@as(u32, 1), @min(cli_iters, 30));
    const cu_count = prefill_heuristics.cuCount(device, 0);
    const gpu_tick_hz: u64 = 100_000_000;

    var arch_buf: [16]u8 = undefined;
    const arch_str = hal.formatGfxArch(topo.gpus[0].gfx_target, &arch_buf);
    try out.print(
        "[qwen4-kernels] arch={s} tp={d} cu={d} gpu_tick_hz={d}Hz iters_heavy={d} iters_light={d} (cli_iters={d})\n",
        .{ arch_str, topo.num_gpus, cu_count, gpu_tick_hz, iters_heavy, iters_light, cli_iters },
    );

    const bk = try BenchKernels.load(allocator, io, device, hsaco_dir);
    device.setQueueProfiling(q, true);
    defer device.setQueueProfiling(q, false);

    const sig_cap: usize = @min(@as(usize, iters_light) * 2, 512);
    var pool = try SignalPool.init(allocator, device, @max(sig_cap, 2));
    defer pool.deinit(allocator);

    const only_env: ?[]const u8 = if (std.c.getenv("HIX2_BENCH_ONLY")) |raw| std.mem.span(raw) else null;
    const run_sec = struct {
        fn want(only: ?[]const u8, name: []const u8) bool {
            const f = only orelse return true;
            if (f.len == 0) return true;
            return std.mem.indexOf(u8, f, name) != null;
        }
    }.want;

    var gdn_parity_ok = true;
    const need_main_arena = run_sec(only_env, "hi2") or run_sec(only_env, "hc") or run_sec(only_env, "gdn") or
        run_sec(only_env, "qsa") or run_sec(only_env, "p2p") or run_sec(only_env, "mtp");
    if (need_main_arena) {
        const arena_bytes: usize = 768 * 1024 * 1024;
        var arena = try arena_mod.VramArena.init(device, 0, arena_bytes, mem_kind);
        defer arena.deinit(device);

        if (run_sec(only_env, "hi2")) try benchHi2Group(allocator, device, q, sig, &pool, gpu_tick_hz, &bk, &arena, iters_heavy, iters_light, out);
        if (run_sec(only_env, "hc")) try benchHcGroup(allocator, device, q, sig, &pool, gpu_tick_hz, &bk, &arena, iters_heavy, iters_light, out);
        if (run_sec(only_env, "gdn")) gdn_parity_ok = try benchGdnGroup(allocator, device, q, sig, &pool, gpu_tick_hz, &bk, &arena, cu_count, iters_heavy, out);
        if (run_sec(only_env, "qsa")) try benchQsaGroup(allocator, device, q, sig, &pool, gpu_tick_hz, &bk, &arena, iters_heavy, out);
        if (run_sec(only_env, "p2p")) {
            if (topo.num_gpus > 1) {
                try benchP2pGroup(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_list, iters_heavy, iters_light, out);
            } else {
                try out.print("\n--- [5/5] P2P Collectives (skipped: single GPU) ---\n", .{});
            }
        }
        if (run_sec(only_env, "mtp")) try benchMtpGroup(allocator, device, q, sig, &pool, gpu_tick_hz, &bk, &arena, iters_light, out);
    }
    if (run_sec(only_env, "mtp_chain")) try benchMtpDraftChainSingleGpu(allocator, io, device, q, sig, hsaco_dir, topo, mem_kind, gpu_list, iters_heavy, out);
    if (run_sec(only_env, "moe_ep4")) try benchMoePrefillGroup(allocator, device, q, sig, &pool, gpu_tick_hz, &bk, mem_kind, cu_count, iters_heavy, out);
    if (run_sec(only_env, "verify_mega")) try benchVerifyMegaGroup(allocator, io, device, q, sig, hsaco_dir, topo, mem_kind, gpu_list, gpu_tick_hz, iters_heavy, out);

    const total_s = @as(f64, @floatFromInt(nowNs() - t_suite0)) / 1.0e9;
    try out.print("\n[{s}] qwen4-kernels complete in {d:.2} s\n", .{ if (gdn_parity_ok) "PASS" else "FAIL", total_s });
    try out.flush();
    if (!gdn_parity_ok) return error.VerificationFailed;
}
