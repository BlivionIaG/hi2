// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! M5U real-model, real-corpus HI2 v7 ablation & end-to-end QAD evaluator.
//!
//! ZERO synthetic data: every activation `X`, Hessian `H = X^T X`, `amax_act`,
//! outlier statistic, SQNR/KL/PPL score, and QAD update comes from real
//! tokenized text (`corpus-curated-real.txt`, disjoint train vs held-out splits)
//! passed through real model weights (`LFM3-1.7B` BF16 and intact `DSV4.1-Flash-1214`
//! `HI2-2.8-M5U-qad` `plain8` shards).

const std = @import("std");
const builtin = @import("builtin");
const v6 = @import("hi2_v6");
const v62 = @import("hi2_v62");
const v7 = @import("hi2_v7");
const v7q = @import("hi2_v7_quant");
const hess = @import("hi2_hessian");
const sfp = @import("safetensors_portable");
const tok_mod = @import("tokenizer");
const ops = @import("port_mod").qad_lfm3_ops;

extern fn kir_metal_encode_batch_codec(
    msl_path: [*:0]const u8,
    src: [*]const f32,
    n_tiles: u32,
    cid: u32,
    q: [*]i8,
    words: [*]u32,
    err: [*]u8,
    err_cap: usize,
) c_int;

extern fn kir_metal_encode_batch_codec_weighted(
    msl_path: [*:0]const u8,
    src: [*]const f32,
    weights: [*]const f32,
    n_tiles: u32,
    cid: u32,
    q: [*]i8,
    words: [*]u32,
    err: [*]u8,
    err_cap: usize,
) c_int;

pub const MetalV7Ctx = struct {
    msl_path: [:0]const u8,
};

/// Shared executable-dir-first Metal shader resolver so launches from any CWD
/// (e.g., `$HOME` or `/tmp`) find `zig/kernels/metal/quant/<msl_file>` cleanly
/// without falling back to CPU or being shadowed by unrelated CWD paths.
pub fn resolveMetalShaderPath(alloc: std.mem.Allocator, io: std.Io, msl_file: []const u8) ?[:0]u8 {
    if (builtin.os.tag != .macos) return null;
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    if (std.process.executableDirPath(io, &dir_buf)) |dir_len| {
        var cur: []const u8 = dir_buf[0..dir_len];
        var depth: usize = 0;
        while (depth < 8) : (depth += 1) {
            const sub_paths = [_][]const u8{
                "kernels/metal/quant",
                "zig/kernels/metal/quant",
            };
            for (sub_paths) |sub| {
                const joined = std.fmt.bufPrint(&path_buf, "{s}/{s}/{s}", .{ cur, sub, msl_file }) catch continue;
                if (std.Io.Dir.accessAbsolute(io, joined, .{})) |_| {
                    return alloc.dupeSentinel(u8, joined, 0) catch null;
                } else |_| {}
            }
            cur = std.fs.path.dirname(cur) orelse break;
        }
    } else |_| {}
    const cwd_prefixes = [_][]const u8{
        "../../kernels/metal/quant",
        "zig/kernels/metal/quant",
        "kernels/metal/quant",
    };
    for (cwd_prefixes) |prefix| {
        const joined = std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ prefix, msl_file }) catch continue;
        if (std.Io.Dir.cwd().access(io, joined, .{})) |_| {
            return alloc.dupeSentinel(u8, joined, 0) catch null;
        } else |_| {}
    }
    return null;
}

pub fn resolveGenericMetalMslPath(alloc: std.mem.Allocator, io: std.Io) ?[:0]u8 {
    return resolveMetalShaderPath(alloc, io, "viterbi_u24_generic.metal");
}

test "resolveGenericMetalMslPath resolves absolute path from exe dir even when CWD is /tmp" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const old_cwd = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(old_cwd);
    const old_cwd_z = try alloc.dupeSentinel(u8, old_cwd, 0);
    defer alloc.free(old_cwd_z);
    if (std.c.chdir("/tmp") != 0) return error.ChdirFailed;
    defer _ = std.c.chdir(old_cwd_z.ptr);
    const p = resolveGenericMetalMslPath(alloc, io) orelse return error.MetalMslNotFound;
    defer alloc.free(p);
    try std.testing.expect(std.fs.path.isAbsolute(p));
    try std.testing.expect(std.mem.endsWith(u8, p, "viterbi_u24_generic.metal"));
}

pub fn metalUnweightedBatchEncode(
    ctx: ?*anyopaque,
    cid: u8,
    targets: []const f32,
    q_tiles: []i8,
    words: []u32,
) anyerror!void {
    if (comptime builtin.os.tag != .macos) return error.MetalUnavailable;
    const mc: *const MetalV7Ctx = @ptrCast(@alignCast(ctx orelse return error.MissingMetalContext));
    const n_tiles: u32 = @intCast(targets.len / 256);
    var err_buf: [1024]u8 = undefined;
    err_buf[0] = 0;
    const rc = kir_metal_encode_batch_codec(mc.msl_path.ptr, targets.ptr, n_tiles, cid, q_tiles.ptr, words.ptr, err_buf[0..].ptr, err_buf.len);
    if (rc != 0) {
        std.debug.print("metal unweighted encode error {d}: {s}\n", .{ rc, std.mem.sliceTo(&err_buf, 0) });
        return error.MetalBatchEncodeFailed;
    }
}

pub fn metalWeightedBatchEncode(
    ctx: ?*anyopaque,
    cid: u8,
    targets: []const f32,
    weights: []const f32,
    n_tiles: u32,
    q_tiles: []i8,
    words: []u32,
) anyerror!void {
    if (comptime builtin.os.tag != .macos) return error.MetalUnavailable;
    const mc: *const MetalV7Ctx = @ptrCast(@alignCast(ctx orelse return error.MissingMetalContext));
    var err_buf: [1024]u8 = undefined;
    err_buf[0] = 0;
    const rc = kir_metal_encode_batch_codec_weighted(mc.msl_path.ptr, targets.ptr, weights.ptr, n_tiles, cid, q_tiles.ptr, words.ptr, err_buf[0..].ptr, err_buf.len);
    if (rc != 0) {
        std.debug.print("metal weighted encode error {d}: {s}\n", .{ rc, std.mem.sliceTo(&err_buf, 0) });
        return error.MetalBatchEncodeFailed;
    }
}

pub fn metalSupportsV7Codec(cid: u8) bool {
    const spec = v7.codeSpecV7(cid) catch return false;
    if (spec.fam == v7.FAM_V7_MXFP_E2M1) return true;
    return (spec.fam == v6.FAM_U24_TRI or spec.fam == v6.FAM_U24_P3SUM) and v62.batchSupportsCodec(cid);
}

/// Real-hardware parity check for `KIR_WEIGHTED=1` `BEAM=128` `simd32` Metal Viterbi
/// across all 6 target cids (`33, 2, 5, 6, 38, 9`) vs CPU `B=128` reference.
pub fn runMetalParityCheck(alloc: std.mem.Allocator, io: std.Io) !void {
    if (comptime builtin.os.tag != .macos) return error.MetalUnavailable;
    const msl = resolveGenericMetalMslPath(alloc, io) orelse return error.MetalMslNotFound;
    defer alloc.free(msl);
    var mc = MetalV7Ctx{ .msl_path = msl };
    const cids = [_]u8{ 33, 2, 5, 6, 38, 9, 41, 42 };
    const rows: u32 = 32;
    const cols: u32 = 128;
    const w = try alloc.alloc(f32, @as(usize, rows) * cols);
    defer alloc.free(w);
    const h = try alloc.alloc(f64, @as(usize, cols) * cols);
    defer alloc.free(h);
    var prng = std.Random.DefaultPrng.init(0x4E7A_1280);
    const rng = prng.random();
    for (w) |*v| v.* = rng.floatNorm(f32) * 0.5;
    @memset(h, 0.0);
    for (0..cols) |i| {
        h[i * cols + i] = if (i < 32) 12.0 else 1.0;
        if (i + 1 < cols) {
            h[i * cols + i + 1] = 0.25;
            h[(i + 1) * cols + i] = 0.25;
        }
    }
    std.debug.print("=== METAL WEIGHTED VITERBI B=128 PARITY CHECK ({s}) ===\n", .{msl});
    var any_fail = false;
    for (cids) |cid| {
        const spec = try v7.codeSpecV7(cid);
        var enc_cpu = try v7q.quantizeMatrixV7(alloc, .{
            .cid = cid,
            .hessian = h,
            .beam_width = 128,
            .use_ldlq = true,
            .hessian_weighted = true,
            .scale_iters = 1,
        }, rows, cols, w);
        defer enc_cpu.deinit(alloc);
        const dq_cpu = try v7q.dequantizeMatrixV7(alloc, enc_cpu);
        defer alloc.free(dq_cpu);
        const hm_cpu = try v7q.computeHessianProxyMetrics(w, dq_cpu, h, rows, cols);

        var enc_gpu = try v7q.quantizeMatrixV7(alloc, .{
            .cid = cid,
            .hessian = h,
            .beam_width = 128,
            .use_ldlq = true,
            .hessian_weighted = true,
            .scale_iters = 1,
            .trellis_batch_fn = metalWeightedBatchEncode,
            .trellis_batch_ctx = @ptrCast(&mc),
        }, rows, cols, w);
        defer enc_gpu.deinit(alloc);
        const dq_gpu = try v7q.dequantizeMatrixV7(alloc, enc_gpu);
        defer alloc.free(dq_gpu);
        const hm_gpu = try v7q.computeHessianProxyMetrics(w, dq_gpu, h, rows, cols);

        const delta = @abs(hm_gpu.proxy_sqnr_db - hm_cpu.proxy_sqnr_db);
        const exact_words = std.mem.eql(u32, enc_cpu.codes, enc_gpu.codes);
        std.debug.print(
            "  cid={d:>2} ({s:<20}) cpu={d:.4} dB gpu={d:.4} dB |delta|={d:.4} dB exact_words={}\n",
            .{ cid, spec.name, hm_cpu.proxy_sqnr_db, hm_gpu.proxy_sqnr_db, delta, exact_words },
        );
        if (delta > 0.25) any_fail = true;
    }
    if (any_fail) return error.MetalParityMismatch;

    // Also verify the 8-dispatch `local_kt` block-diagonal path (`n_in_blk=2`, `cols=256`).
    const cols2: u32 = 256;
    const w2 = try alloc.alloc(f32, @as(usize, rows) * cols2);
    defer alloc.free(w2);
    const hb2 = try alloc.alloc(f64, 2 * 128 * 128);
    defer alloc.free(hb2);
    for (w2) |*v| v.* = rng.floatNorm(f32) * 0.5;
    @memset(hb2, 0.0);
    for (0..2) |bi| {
        const off = bi * 128 * 128;
        for (0..128) |i| {
            hb2[off + i * 128 + i] = if (i < 32) 12.0 else 1.0;
            if (i + 1 < 128) {
                hb2[off + i * 128 + i + 1] = 0.25;
                hb2[off + (i + 1) * 128 + i] = 0.25;
            }
        }
    }
    for ([_]u8{ 33, 5, 38, 9 }) |cid| {
        const spec = try v7.codeSpecV7(cid);
        var enc_cpu = try v7q.quantizeMatrixV7(alloc, .{
            .cid = cid,
            .h_in_blocks = hb2,
            .beam_width = 128,
            .damp = v7q.DEFAULT_DAMP,
            .use_ldlq = true,
            .hessian_weighted = true,
            .scale_grid_init = false,
            .scale_iters = 1,
        }, rows, cols2, w2);
        defer enc_cpu.deinit(alloc);
        const dq_cpu = try v7q.dequantizeMatrixV7(alloc, enc_cpu);
        defer alloc.free(dq_cpu);
        const m_cpu = try v7q.computeErrorMetrics(w2, dq_cpu);

        var enc_gpu = try v7q.quantizeMatrixV7(alloc, .{
            .cid = cid,
            .h_in_blocks = hb2,
            .beam_width = 128,
            .damp = v7q.DEFAULT_DAMP,
            .use_ldlq = true,
            .hessian_weighted = true,
            .scale_grid_init = false,
            .scale_iters = 1,
            .trellis_batch_fn = metalWeightedBatchEncode,
            .trellis_batch_ctx = @ptrCast(&mc),
        }, rows, cols2, w2);
        defer enc_gpu.deinit(alloc);
        const dq_gpu = try v7q.dequantizeMatrixV7(alloc, enc_gpu);
        defer alloc.free(dq_gpu);
        const m_gpu = try v7q.computeErrorMetrics(w2, dq_gpu);

        const delta = @abs(m_gpu.sqnr_db - m_cpu.sqnr_db);
        std.debug.print(
            "  blk2 cid={d:>2} ({s:<20}) cpu={d:.4} dB gpu={d:.4} dB |delta|={d:.4} dB\n",
            .{ cid, spec.name, m_cpu.sqnr_db, m_gpu.sqnr_db, delta },
        );
        if (delta > 0.25) return error.MetalParityMismatch;
    }
    std.debug.print("METAL_V7_PARITY_OK (8/8 codecs + 4/4 blk2)\n", .{});
}

const Mode = enum { sweep, e2e, all, dsv, hi4 };

const Config = struct {
    model_dir: []const u8 = "/Users/kletorch/models/LFM3-1.7B",
    tok_path: []const u8 = "/Users/kletorch/models/LFM3-1.7B-HI2-2.75/tokenizer.json",
    corpus_path: []const u8 = "/Users/kletorch/models/dsv41-calib/corpus-curated-real.txt",
    dsv_qad_dir: []const u8 = "/Users/kletorch/models/DeepSeek-V4.1-Flash-1214-HI2-2.8-M5U-qad",
    mode: Mode = .sweep,
    sweep_rows: u32 = 128,
    train_windows: usize = 16,
    eval_windows: usize = 8,
    seq_len: usize = 128,
    lm_head_tokens: usize = 64,
    // Tunable v7 knobs for Stage 3 e2e validation (defaulting to M5U Stage 2 winners):
    // v6.2 arms always run an actual matched-bpw v6.2 codec via `hi2_v62.encodeMatrix`.
    e2e_cid: u8 = 9, // default 4.0 bpw body/expert codec: u24_tri_f2_k4_d2 (cid=40 opt-in)
    v7_damp: f64 = v7q.DEFAULT_DAMP,
    v7_beam: u16 = 256,
    v7_scale_iters: u8 = 1,
    v7_smooth_alpha: f64 = 0.0,
    v7_k_out: u16 = 0,
    v7_blk_k: u32 = 0,
    v7_probe_blk: bool = false,
    v7_auto_smooth: bool = false,
    // 6-pillar verification + HI2 v7-KFC knobs:
    post_window_pos: usize = 0, // 0 => auto: min(256, seq_len / 2)
    gen_prompts: usize = 4, // 0 disables Pillar 5 free generation
    gen_steps: usize = 32,
    eos_token_id: u32 = 124900, // LFM3-1.7B config.json
    kfc_kl_steps: u32 = 20,
    kfc_kl_tokens: usize = 256,
    kfc_kl_l2_reg: f64 = 1e-2,
    kfc_fisher_tokens: usize = 128,
    kfc_dead_thresh: f64 = 1e-4,
};

fn parseArgs(args: []const []const u8) !Config {
    var cfg = Config{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print(
                \\usage: hi2-zig eval-v7 [--mode sweep|e2e|dsv|all] [--model DIR] [--tok PATH] [--corpus PATH]
                \\                       [--dsv-qad-dir DIR] [--rows N] [--train-windows N] [--eval-windows N]
                \\                       [--seq-len N] [--lm-head-tokens N] [--e2e-cid N]
                \\                       [--v7-damp F] [--v7-beam N] [--v7-scale-iters N]
                \\                       [--v7-smooth-alpha F] [--v7-k-out N] [--v7-blk-k N] [--no-probe]
                \\                       [--post-window-pos N] [--gen-prompts N] [--gen-steps N]
                \\                       [--eos-id N] [--kfc-kl-steps N] [--kfc-kl-tokens N]
                \\                       [--kfc-fisher-tokens N] [--kfc-dead-thresh F]
                \\
            , .{});
            return error.HelpShown;
        }
        const need = struct {
            fn next(list: []const []const u8, idx: *usize) ![]const u8 {
                if (idx.* + 1 >= list.len) return error.MissingOptionValue;
                idx.* += 1;
                return list[idx.*];
            }
        }.next;
        if (std.mem.eql(u8, a, "--model")) {
            cfg.model_dir = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--tok")) {
            cfg.tok_path = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--corpus")) {
            cfg.corpus_path = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--dsv-qad-dir")) {
            cfg.dsv_qad_dir = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--mode")) {
            const m = try need(args, &i);
            cfg.mode = if (std.mem.eql(u8, m, "sweep"))
                .sweep
            else if (std.mem.eql(u8, m, "e2e"))
                .e2e
            else if (std.mem.eql(u8, m, "dsv"))
                .dsv
            else if (std.mem.eql(u8, m, "hi4"))
                .hi4
            else if (std.mem.eql(u8, m, "all"))
                .all
            else
                return error.InvalidEvalMode;
        } else if (std.mem.eql(u8, a, "--rows")) {
            cfg.sweep_rows = try std.fmt.parseInt(u32, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--train-windows")) {
            cfg.train_windows = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--eval-windows")) {
            cfg.eval_windows = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--seq-len")) {
            cfg.seq_len = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--lm-head-tokens")) {
            cfg.lm_head_tokens = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--e2e-cid")) {
            cfg.e2e_cid = try std.fmt.parseInt(u8, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--v7-damp")) {
            cfg.v7_damp = try std.fmt.parseFloat(f64, try need(args, &i));
        } else if (std.mem.eql(u8, a, "--v7-beam")) {
            cfg.v7_beam = try std.fmt.parseInt(u16, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--v7-scale-iters")) {
            cfg.v7_scale_iters = try std.fmt.parseInt(u8, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--v7-smooth-alpha")) {
            cfg.v7_smooth_alpha = try std.fmt.parseFloat(f64, try need(args, &i));
        } else if (std.mem.eql(u8, a, "--v7-k-out")) {
            cfg.v7_k_out = try std.fmt.parseInt(u16, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--v7-blk-k")) {
            cfg.v7_blk_k = try std.fmt.parseInt(u32, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--no-probe")) {
            cfg.v7_probe_blk = false;
        } else if (std.mem.eql(u8, a, "--auto-smooth")) {
            cfg.v7_auto_smooth = true;
        } else if (std.mem.eql(u8, a, "--post-window-pos")) {
            cfg.post_window_pos = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--gen-prompts")) {
            cfg.gen_prompts = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--gen-steps")) {
            cfg.gen_steps = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--eos-id")) {
            cfg.eos_token_id = try std.fmt.parseInt(u32, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--kfc-kl-steps")) {
            cfg.kfc_kl_steps = try std.fmt.parseInt(u32, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--kfc-kl-tokens")) {
            cfg.kfc_kl_tokens = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--kfc-kl-l2-reg")) {
            cfg.kfc_kl_l2_reg = try std.fmt.parseFloat(f64, try need(args, &i));
        } else if (std.mem.eql(u8, a, "--kfc-fisher-tokens")) {
            cfg.kfc_fisher_tokens = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--kfc-dead-thresh")) {
            cfg.kfc_dead_thresh = try std.fmt.parseFloat(f64, try need(args, &i));
        } else {
            return error.UnknownEvalOption;
        }
    }
    return cfg;
}

inline fn bf16ToF32(raw: []const u8, idx: usize) f32 {
    const bits: u16 = std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little);
    return @bitCast(@as(u32, bits) << 16);
}

fn loadBf16TensorF32(alloc: std.mem.Allocator, sf: *const sfp.SafetensorsFile, name: []const u8) ![]f32 {
    const meta = sf.get(name) orelse return error.MissingTensor;
    const raw = sf.data(meta);
    const n = raw.len / 2;
    const out = try alloc.alloc(f32, n);
    for (0..n) |i| out[i] = bf16ToF32(raw, i);
    return out;
}

fn loadBf16SliceF32(
    alloc: std.mem.Allocator,
    sf: *const sfp.SafetensorsFile,
    name: []const u8,
    rows: u32,
    cols: u32,
    row_off: usize,
    col_off: usize,
) ![]f32 {
    const meta = sf.get(name) orelse return error.MissingTensor;
    const total_cols: usize = @intCast(meta.shape[1]);
    const raw = sf.data(meta);
    const out = try alloc.alloc(f32, @as(usize, rows) * cols);
    for (0..rows) |r| {
        const src_row = (row_off + r) * total_cols + col_off;
        for (0..cols) |c| {
            out[r * cols + c] = bf16ToF32(raw, src_row + c);
        }
    }
    return out;
}

fn runParallelRows(
    rows: usize,
    comptime Ctx: type,
    ctx: Ctx,
    comptime workFn: fn (Ctx, usize, usize) void,
) void {
    const cpus = std.Thread.getCpuCount() catch 1;
    const n_workers = @max(@as(usize, 1), @min(@as(usize, 16), @min(cpus, rows / 16)));
    if (n_workers <= 1) {
        workFn(ctx, 0, rows);
        return;
    }
    const chunk = (rows + n_workers - 1) / n_workers;
    const Entry = struct {
        fn run(c: Ctx, r0: usize, r1: usize) void {
            workFn(c, r0, r1);
        }
    };
    var threads: [15]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned < n_workers - 1) : (spawned += 1) {
        const r0 = spawned * chunk;
        const r1 = @min(rows, r0 + chunk);
        if (r0 >= r1) break;
        threads[spawned] = std.Thread.spawn(.{}, Entry.run, .{ ctx, r0, r1 }) catch break;
    }
    const main_r0 = spawned * chunk;
    if (main_r0 < rows) workFn(ctx, main_r0, rows);
    for (0..spawned) |i| threads[i].join();
}

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;

extern "c" fn cblas_sgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

/// `out[M, N] = x[M, K] @ w[N, K]^T` via Accelerate AMX on macOS.
fn f32GemmMtAccel(w: []const f32, x: []const f32, tokens: usize, rows: usize, cols: usize, out: []f32) void {
    cblas_sgemm(
        CBLAS_ROW_MAJOR,
        CBLAS_NO_TRANS,
        CBLAS_TRANS,
        @intCast(tokens),
        @intCast(rows),
        @intCast(cols),
        1.0,
        x.ptr,
        @intCast(cols),
        w.ptr,
        @intCast(cols),
        0.0,
        out.ptr,
        @intCast(rows),
    );
}

/// `out[M, K] = beta * out[M, K] + d_y[M, N] @ w[N, K]` via Accelerate AMX on macOS.
fn f32GemmBackwardXAccel(w: []const f32, d_y: []const f32, tokens: usize, rows: usize, cols: usize, out: []f32, add: bool) void {
    cblas_sgemm(
        CBLAS_ROW_MAJOR,
        CBLAS_NO_TRANS,
        CBLAS_NO_TRANS,
        @intCast(tokens),
        @intCast(cols),
        @intCast(rows),
        1.0,
        d_y.ptr,
        @intCast(rows),
        w.ptr,
        @intCast(cols),
        if (add) 1.0 else 0.0,
        out.ptr,
        @intCast(cols),
    );
}

inline fn decodeBf16RawToF32(raw_w: []const u8, dst: []f32) void {
    for (0..dst.len) |i| dst[i] = bf16ToF32(raw_w, i);
}

/// Multi-threaded BF16 `[rows, cols]` x F32 `[tokens, cols]^T` -> F32 `[tokens, rows]`.
fn bf16MatmulMt(raw_w: []const u8, x: []const f32, tokens: usize, rows: usize, cols: usize, out: []f32) void {
    if (builtin.os.tag == .macos and tokens >= 1 and rows * cols >= 65536) {
        if (std.heap.c_allocator.alloc(f32, rows * cols)) |wf| {
            defer std.heap.c_allocator.free(wf);
            decodeBf16RawToF32(raw_w, wf);
            f32GemmMtAccel(wf, x, tokens, rows, cols, out);
            return;
        } else |_| {}
    }
    const Ctx = struct { raw: []const u8, x: []const f32, tokens: usize, rows: usize, cols: usize, out: []f32 };
    const work = struct {
        fn f(c: Ctx, r0: usize, r1: usize) void {
            const V = @Vector(8, f32);
            for (r0..r1) |r| {
                const wr_off = r * c.cols * 2;
                for (0..c.tokens) |t| {
                    const xt = c.x[t * c.cols ..][0..c.cols];
                    var accv: V = @splat(0.0);
                    var k: usize = 0;
                    while (k + 8 <= c.cols) : (k += 8) {
                        var warr: [8]f32 = undefined;
                        inline for (0..8) |j| {
                            const b = std.mem.readInt(u16, c.raw[wr_off + (k + j) * 2 ..][0..2], .little);
                            warr[j] = @bitCast(@as(u32, b) << 16);
                        }
                        const xv: V = xt[k..][0..8].*;
                        accv = @mulAdd(V, warr, xv, accv);
                    }
                    var acc: f32 = @reduce(.Add, accv);
                    while (k < c.cols) : (k += 1) {
                        const b = std.mem.readInt(u16, c.raw[wr_off + k * 2 ..][0..2], .little);
                        const wv: f32 = @bitCast(@as(u32, b) << 16);
                        acc += wv * xt[k];
                    }
                    c.out[t * c.rows + r] = acc;
                }
            }
        }
    }.f;
    runParallelRows(rows, Ctx, .{ .raw = raw_w, .x = x, .tokens = tokens, .rows = rows, .cols = cols, .out = out }, work);
}

/// Multi-threaded F32 `[rows, cols]` x F32 `[tokens, cols]^T` -> F32 `[tokens, rows]`.
fn f32MatmulMt(w: []const f32, x: []const f32, tokens: usize, rows: usize, cols: usize, out: []f32) void {
    if (builtin.os.tag == .macos and tokens >= 1) {
        f32GemmMtAccel(w, x, tokens, rows, cols, out);
        return;
    }
    const Ctx = struct { w: []const f32, x: []const f32, tokens: usize, rows: usize, cols: usize, out: []f32 };
    const work = struct {
        fn f(c: Ctx, r0: usize, r1: usize) void {
            const V = @Vector(8, f32);
            for (r0..r1) |r| {
                const wr = c.w[r * c.cols ..][0..c.cols];
                for (0..c.tokens) |t| {
                    const xt = c.x[t * c.cols ..][0..c.cols];
                    var accv: V = @splat(0.0);
                    var k: usize = 0;
                    while (k + 8 <= c.cols) : (k += 8) {
                        const wv: V = wr[k..][0..8].*;
                        const xv: V = xt[k..][0..8].*;
                        accv = @mulAdd(V, wv, xv, accv);
                    }
                    var acc: f32 = @reduce(.Add, accv);
                    while (k < c.cols) : (k += 1) acc += wr[k] * xt[k];
                    c.out[t * c.rows + r] = acc;
                }
            }
        }
    }.f;
    runParallelRows(rows, Ctx, .{ .w = w, .x = x, .tokens = tokens, .rows = rows, .cols = cols, .out = out }, work);
}

/// Multi-threaded Hessian accumulator `H += X^T X` (`[m, k] -> [k, k]` f64).
fn accumHessianMt(alloc: std.mem.Allocator, x: []const f32, m: usize, k: usize) ![]f64 {
    const h = try alloc.alloc(f64, k * k);
    @memset(h, 0.0);
    const Ctx = struct { x: []const f32, h: []f64, m: usize, k: usize };
    const work = struct {
        fn f(c: Ctx, r0: usize, r1: usize) void {
            for (r0..r1) |i| {
                const hi = c.h[i * c.k ..][0..c.k];
                for (0..c.m) |s| {
                    const xs = c.x[s * c.k ..][0..c.k];
                    const xi: f64 = xs[i];
                    if (xi == 0.0) continue;
                    for (i..c.k) |j| hi[j] += xi * @as(f64, xs[j]);
                }
            }
        }
    }.f;
    runParallelRows(k, Ctx, .{ .x = x, .h = h, .m = m, .k = k }, work);
    for (0..k) |i| {
        for (i + 1..k) |j| h[j * k + i] = h[i * k + j];
    }
    return h;
}

/// Multi-threaded block-diagonal Hessian accumulator `H_b = X_b^T X_b`
/// returning `[k / blk_k, blk_k, blk_k]` f64 (`rot_in x rot_in` blocks).
pub fn accumHessianBlocksMt(alloc: std.mem.Allocator, x: []const f32, m: usize, k: usize, blk_k: usize) ![]f64 {
    if (blk_k == 0 or (k % blk_k) != 0 or x.len != m * k) return error.InvalidHessianShape;
    const n_blk = k / blk_k;
    const out = try alloc.alloc(f64, n_blk * blk_k * blk_k);
    @memset(out, 0.0);
    const Ctx = struct { x: []const f32, out: []f64, m: usize, k: usize, blk_k: usize };
    const work = struct {
        fn f(c: Ctx, b0: usize, b1: usize) void {
            const bk = c.blk_k;
            for (b0..b1) |bi| {
                const col0 = bi * bk;
                const hb = c.out[bi * bk * bk ..][0 .. bk * bk];
                for (0..c.m) |s| {
                    const xb = c.x[s * c.k + col0 ..][0..bk];
                    for (0..bk) |i| {
                        const xi: f64 = xb[i];
                        if (xi == 0.0) continue;
                        const row = hb[i * bk ..][0..bk];
                        for (i..bk) |j| row[j] += xi * @as(f64, xb[j]);
                    }
                }
                for (0..bk) |i| {
                    for (i + 1..bk) |j| hb[j * bk + i] = hb[i * bk + j];
                }
            }
        }
    }.f;
    const cpus = std.Thread.getCpuCount() catch 1;
    const n_workers = @max(@as(usize, 1), @min(@as(usize, 16), @min(cpus, n_blk)));
    if (n_workers <= 1) {
        work(.{ .x = x, .out = out, .m = m, .k = k, .blk_k = blk_k }, 0, n_blk);
    } else {
        const chunk = (n_blk + n_workers - 1) / n_workers;
        var threads: [15]std.Thread = undefined;
        var spawned: usize = 0;
        while (spawned < n_workers - 1) : (spawned += 1) {
            const s0 = spawned * chunk;
            const s1 = @min(n_blk, s0 + chunk);
            if (s0 >= s1) break;
            threads[spawned] = std.Thread.spawn(.{}, work, .{ Ctx{ .x = x, .out = out, .m = m, .k = k, .blk_k = blk_k }, s0, s1 }) catch break;
        }
        const m0 = spawned * chunk;
        if (m0 < n_blk) work(.{ .x = x, .out = out, .m = m, .k = k, .blk_k = blk_k }, m0, n_blk);
        for (0..spawned) |i| threads[i].join();
    }
    return out;
}

/// Multi-threaded BF16 backward projection `out[t, c] = (add ? out[t,c] : 0) + sum_r d_y[t, r] * W_bf16[r, c]`.
pub fn bf16MatmulNoTransAccum(
    raw_w: []const u8,
    d_y: []const f32,
    tokens: usize,
    rows: usize,
    cols: usize,
    out: []f32,
    add: bool,
) void {
    if (builtin.os.tag == .macos and rows * cols >= 65536) {
        if (std.heap.c_allocator.alloc(f32, rows * cols)) |wf| {
            defer std.heap.c_allocator.free(wf);
            decodeBf16RawToF32(raw_w, wf);
            f32GemmBackwardXAccel(wf, d_y, tokens, rows, cols, out, add);
            return;
        } else |_| {}
    }
    const Ctx = struct { raw: []const u8, dy: []const f32, tokens: usize, rows: usize, cols: usize, out: []f32, add: bool };
    const work = struct {
        fn f(c: Ctx, c0: usize, c1: usize) void {
            for (0..c.tokens) |t| {
                const dy_row = c.dy[t * c.rows ..][0..c.rows];
                const out_row = c.out[t * c.cols ..][0..c.cols];
                for (c0..c1) |col| {
                    var acc: f64 = if (c.add) out_row[col] else 0.0;
                    for (0..c.rows) |r| {
                        const gr = dy_row[r];
                        if (gr == 0.0) continue;
                        acc += @as(f64, gr) * @as(f64, bf16ToF32(c.raw, r * c.cols + col));
                    }
                    out_row[col] = @floatCast(acc);
                }
            }
        }
    }.f;
    runParallelRows(cols, Ctx, .{ .raw = raw_w, .dy = d_y, .tokens = tokens, .rows = rows, .cols = cols, .out = out, .add = add }, work);
}

fn computeActAmax(alloc: std.mem.Allocator, x: []const f32, m: usize, k: usize) ![]f32 {
    const aa = try alloc.alloc(f32, k);
    @memset(aa, 0.0);
    for (0..m) |s| {
        const xs = x[s * k ..][0..k];
        for (0..k) |c| aa[c] = @max(aa[c], @abs(xs[c]));
    }
    return aa;
}

const RealSplits = struct {
    train_windows: [][]u32,
    eval_windows: [][]u32,

    fn deinit(self: *RealSplits, alloc: std.mem.Allocator) void {
        for (self.train_windows) |w| alloc.free(w);
        for (self.eval_windows) |w| alloc.free(w);
        alloc.free(self.train_windows);
        alloc.free(self.eval_windows);
    }
};

fn stripCorpusHeaders(alloc: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(alloc);
    var it = std.mem.splitScalar(u8, raw, '\n');
    var first = true;
    while (it.next()) |line| {
        if (first) {
            first = false;
            continue; // skip potentially truncated first line
        }
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;
        if (std.mem.startsWith(u8, trimmed, "####") or std.mem.startsWith(u8, trimmed, "====")) continue;
        try out.appendSlice(alloc, line);
        try out.append(alloc, '\n');
    }
    return out.toOwnedSlice(alloc);
}

fn loadStratifiedRealSplits(
    alloc: std.mem.Allocator,
    io: std.Io,
    corpus_path: []const u8,
    tok: *const tok_mod.BpeTokenizer,
    n_train: usize,
    n_eval: usize,
    seq_len: usize,
) !RealSplits {
    const file = try std.Io.Dir.openFileAbsolute(io, corpus_path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    const file_size: u64 = st.size;
    const total = n_train + n_eval;
    if (file_size < total * 8192) return error.CorpusTooSmall;
    const stride = file_size / total;
    const chunk_len: usize = 8192;

    var train_list = std.ArrayList([]u32).empty;
    errdefer {
        for (train_list.items) |w| alloc.free(w);
        train_list.deinit(alloc);
    }
    var eval_list = std.ArrayList([]u32).empty;
    errdefer {
        for (eval_list.items) |w| alloc.free(w);
        eval_list.deinit(alloc);
    }

    const buf = try alloc.alloc(u8, chunk_len);
    defer alloc.free(buf);

    for (0..total) |i| {
        const is_eval = (eval_list.items.len < n_eval) and
            ((i * n_eval) / total >= eval_list.items.len and (i % 3 == 2 or train_list.items.len >= n_train));
        const off: u64 = @as(u64, i) * stride;
        const n_read = try file.readPositionalAll(io, buf, off);
        const clean = try stripCorpusHeaders(alloc, buf[0..n_read]);
        defer alloc.free(clean);
        const ids = try tok.encode(alloc, clean, true);
        defer alloc.free(ids);
        if (ids.len < seq_len) return error.RealChunkTooShort;
        const win = try alloc.alloc(u32, seq_len);
        @memcpy(win, ids[0..seq_len]);
        if (is_eval) {
            try eval_list.append(alloc, win);
        } else if (train_list.items.len < n_train) {
            try train_list.append(alloc, win);
        } else {
            try eval_list.append(alloc, win);
        }
    }

    std.debug.print(
        "[CORPUS] source={s} bytes={d} stratified_chunks={d} train={d}x{d} ({d} real tok) heldout={d}x{d} ({d} real tok) disjoint=true\n",
        .{
            corpus_path,
            file_size,
            total,
            train_list.items.len,
            seq_len,
            train_list.items.len * seq_len,
            eval_list.items.len,
            seq_len,
            eval_list.items.len * seq_len,
        },
    );
    return .{
        .train_windows = try train_list.toOwnedSlice(alloc),
        .eval_windows = try eval_list.toOwnedSlice(alloc),
    };
}

const LayerKind = enum { conv, full_attention, sliding_attention };

const Lfm3Weights = struct {
    hidden: usize = 2048,
    inter: usize = 7680,
    n_q: usize = 16,
    n_kv: usize = 4,
    hd: usize = 128,
    conv_k: usize = 7,
    sliding_window: usize = 256,
    eps: f32 = 1e-5,
    num_layers: usize = 24,
    vocab: usize = 128000,
    layer_kinds: [24]LayerKind,
};

fn lfm3LayerKinds() [24]LayerKind {
    // Matches /Users/kletorch/models/LFM3-1.7B/config.json verbatim.
    return .{
        .conv,              .conv, .full_attention,    .conv, .sliding_attention, .conv,
        .full_attention,    .conv, .sliding_attention, .conv, .full_attention,    .conv,
        .sliding_attention, .conv, .full_attention,    .conv, .sliding_attention, .conv,
        .full_attention,    .conv, .sliding_attention, .conv, .full_attention,    .conv,
    };
}

const CapturedLayer = struct {
    name: []const u8,
    tensor_name: []const u8,
    rows: usize,
    cols: usize,
    x: []f32, // [tokens, cols]
};

const Lfm3ForwardState = struct {
    alloc: std.mem.Allocator,
    sf: *const sfp.SafetensorsFile,
    embed: []const u8, // raw BF16 [vocab, hidden]
    embed_norm: []f32,
    kinds: [24]LayerKind,
};

fn runLfm3ForwardCapture(
    alloc: std.mem.Allocator,
    st: *const Lfm3ForwardState,
    windows: []const []const u32,
    capture_target: bool,
    captures_out: *std.ArrayList(CapturedLayer),
    final_norm_out: ?*[]f32,
    eval_logits_cb: ?*const fn (ctx: *anyopaque, win_idx: usize, tokens: usize, hidden_final: []const f32) anyerror!void,
    cb_ctx: ?*anyopaque,
) !void {
    const hidden: usize = 2048;
    const inter: usize = 7680;
    const n_q: usize = 16;
    const n_kv: usize = 4;
    const hd: usize = 128;
    const eps: f32 = 1e-5;
    const seq_len = windows[0].len;
    const total_tok = windows.len * seq_len;

    const want = [_]struct { li: usize, suffix: []const u8, label: []const u8, cols: usize }{
        .{ .li = 0, .suffix = "feed_forward.w2.weight", .label = "L0.w2", .cols = inter },
        .{ .li = 12, .suffix = "self_attn.o_proj.weight", .label = "L12.o_proj", .cols = hidden },
        .{ .li = 12, .suffix = "feed_forward.w2.weight", .label = "L12.w2", .cols = inter },
        .{ .li = 22, .suffix = "self_attn.q_proj.weight", .label = "L22.q_proj", .cols = hidden },
        .{ .li = 22, .suffix = "self_attn.o_proj.weight", .label = "L22.o_proj", .cols = hidden },
        .{ .li = 22, .suffix = "feed_forward.w2.weight", .label = "L22.w2", .cols = inter },
    };

    var cap_bufs: [want.len][]f32 = undefined;
    if (capture_target) {
        for (want, 0..) |spec, wi| {
            cap_bufs[wi] = try alloc.alloc(f32, total_tok * spec.cols);
        }
    }
    if (final_norm_out) |fno| fno.* = try alloc.alloc(f32, total_tok * hidden);

    var nbuf: [160]u8 = undefined;
    for (windows, 0..) |toks, wi| {
        const T = toks.len;
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a = arena.allocator();

        var h = try a.alloc(f32, T * hidden);
        for (toks, 0..) |id, t| {
            const row_off = @as(usize, id) * hidden;
            for (0..hidden) |c| h[t * hidden + c] = bf16ToF32(st.embed, row_off + c);
        }
        var h_next = try a.alloc(f32, T * hidden);
        const positions = try a.alloc(u32, T);
        for (0..T) |t| positions[t] = @intCast(t);

        for (0..24) |li| {
            const kind = st.kinds[li];
            const op_nw = try loadBf16TensorF32(a, st.sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.operator_norm.weight", .{li}));
            const op_n = try ops.rmsNormForward(a, h, op_nw, T, hidden, eps);
            const op_out = try a.alloc(f32, T * hidden);
            switch (kind) {
                .conv => {
                    const cw = try loadBf16TensorF32(a, st.sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.conv.weight", .{li}));
                    const in_w = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.in_proj.weight", .{li})).?);
                    const out_w = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.out_proj.weight", .{li})).?);
                    const in_out = try a.alloc(f32, T * 3 * hidden);
                    bf16MatmulMt(in_w, op_n.out, T, 3 * hidden, hidden, in_out);
                    const conv = try ops.shortConvForward(a, in_out, cw, .{ .tokens = T, .hidden = hidden, .ksize = 7 });
                    bf16MatmulMt(out_w, conv.out, T, hidden, hidden, op_out);
                },
                .full_attention, .sliding_attention => {
                    if (capture_target) {
                        for (want, 0..) |sp, idx| {
                            if (sp.li == li and std.mem.eql(u8, sp.suffix, "self_attn.q_proj.weight")) {
                                @memcpy(cap_bufs[idx][wi * T * hidden ..][0 .. T * hidden], op_n.out);
                            }
                        }
                    }
                    const qw = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.q_proj.weight", .{li})).?);
                    const kw = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_proj.weight", .{li})).?);
                    const vw = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.v_proj.weight", .{li})).?);
                    const gw = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.gate_proj.weight", .{li})).?);
                    const ow = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.o_proj.weight", .{li})).?);
                    const qn = try loadBf16TensorF32(a, st.sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.q_norm.weight", .{li}));
                    const kn = try loadBf16TensorF32(a, st.sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_norm.weight", .{li}));
                    const q_o = try a.alloc(f32, T * hidden);
                    const k_o = try a.alloc(f32, T * n_kv * hd);
                    const v_o = try a.alloc(f32, T * n_kv * hd);
                    const g_o = try a.alloc(f32, T * n_q);
                    bf16MatmulMt(qw, op_n.out, T, hidden, hidden, q_o);
                    bf16MatmulMt(kw, op_n.out, T, n_kv * hd, hidden, k_o);
                    bf16MatmulMt(vw, op_n.out, T, n_kv * hd, hidden, v_o);
                    bf16MatmulMt(gw, op_n.out, T, n_q, hidden, g_o);
                    const core = try ops.lfm3AttnCoreForward(a, q_o, k_o, v_o, g_o, qn, kn, .{
                        .tokens = T,
                        .n_q = n_q,
                        .n_kv = n_kv,
                        .head_dim = hd,
                        .causal = true,
                        .window = if (kind == .sliding_attention) 256 else 0,
                        .rope_angles = if (kind == .sliding_attention) 64 else 32,
                        .rope_theta = if (kind == .sliding_attention) 10000.0 else 1e6,
                        .eps = eps,
                        .positions = positions,
                    });
                    if (capture_target) {
                        for (want, 0..) |sp, idx| {
                            if (sp.li == li and std.mem.eql(u8, sp.suffix, "self_attn.o_proj.weight")) {
                                @memcpy(cap_bufs[idx][wi * T * hidden ..][0 .. T * hidden], core.out);
                            }
                        }
                    }
                    bf16MatmulMt(ow, core.out, T, hidden, hidden, op_out);
                },
            }
            const post_op_nw = try loadBf16TensorF32(a, st.sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.post_operator_norm.weight", .{li}));
            const post_op = try ops.rmsNormForward(a, op_out, post_op_nw, T, hidden, eps);
            for (0..T * hidden) |k| h_next[k] = h[k] + post_op.out[k];

            const ffn_nw = try loadBf16TensorF32(a, st.sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.ffn_norm.weight", .{li}));
            const ffn_n = try ops.rmsNormForward(a, h_next, ffn_nw, T, hidden, eps);
            const w1_raw = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w1.weight", .{li})).?);
            const w3_raw = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w3.weight", .{li})).?);
            const w2_raw = st.sf.data(st.sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w2.weight", .{li})).?);
            const w1_o = try a.alloc(f32, T * inter);
            const w3_o = try a.alloc(f32, T * inter);
            bf16MatmulMt(w1_raw, ffn_n.out, T, inter, hidden, w1_o);
            bf16MatmulMt(w3_raw, ffn_n.out, T, inter, hidden, w3_o);
            const sw = try ops.swigluForward(a, w1_o, w3_o);
            if (capture_target) {
                for (want, 0..) |sp, idx| {
                    if (sp.li == li and std.mem.eql(u8, sp.suffix, "feed_forward.w2.weight")) {
                        @memcpy(cap_bufs[idx][wi * T * inter ..][0 .. T * inter], sw.out);
                    }
                }
            }
            const w2_o = try a.alloc(f32, T * hidden);
            bf16MatmulMt(w2_raw, sw.out, T, hidden, inter, w2_o);
            const post_ffn_nw = try loadBf16TensorF32(a, st.sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.post_ffn_norm.weight", .{li}));
            const post_ffn = try ops.rmsNormForward(a, w2_o, post_ffn_nw, T, hidden, eps);
            for (0..T * hidden) |k| h_next[k] += post_ffn.out[k];
            const tmp = h;
            h = h_next;
            h_next = tmp;
        }
        const fn_res = try ops.rmsNormForward(a, h, st.embed_norm, T, hidden, eps);
        if (final_norm_out) |fno| @memcpy(fno.*[wi * T * hidden ..][0 .. T * hidden], fn_res.out);
        if (eval_logits_cb) |cb| try cb(cb_ctx.?, wi, T, fn_res.out);
    }

    if (capture_target) {
        for (want, 0..) |sp, idx| {
            const tname = try std.fmt.allocPrint(alloc, "model.layers.{d}.{s}", .{ sp.li, sp.suffix });
            try captures_out.append(alloc, .{
                .name = sp.label,
                .tensor_name = tname,
                .rows = 0,
                .cols = sp.cols,
                .x = cap_bufs[idx],
            });
        }
    }
}

fn channelKurtosisStats(w: []const f32, rows: usize, cols: usize) struct { max_kurt: f64, top16_energy_pct: f64 } {
    var col_e = std.heap.c_allocator.alloc(f64, cols) catch return .{ .max_kurt = 0, .top16_energy_pct = 0 };
    defer std.heap.c_allocator.free(col_e);
    var total_e: f64 = 0.0;
    var max_kurt: f64 = 0.0;
    for (0..cols) |c| {
        var m2: f64 = 0.0;
        var m4: f64 = 0.0;
        for (0..rows) |r| {
            const v: f64 = w[r * cols + c];
            const v2 = v * v;
            m2 += v2;
            m4 += v2 * v2;
        }
        col_e[c] = m2;
        total_e += m2;
        const rf: f64 = @floatFromInt(rows);
        const kurt = if (m2 > 0.0) (m4 / rf) / ((m2 / rf) * (m2 / rf)) else 0.0;
        max_kurt = @max(max_kurt, kurt);
    }
    std.mem.sort(f64, col_e, {}, std.sort.desc(f64));
    var top16: f64 = 0.0;
    for (0..@min(@as(usize, 16), cols)) |i| top16 += col_e[i];
    return .{
        .max_kurt = max_kurt,
        .top16_energy_pct = if (total_e > 0.0) 100.0 * top16 / total_e else 0.0,
    };
}

/// 16-iter symmetric sign-magnitude Lloyd-Max on REAL normalized post-FWHT weights.
fn tuneW4nlLutReal(alloc: std.mem.Allocator, samples: []const f32) [16]i8 {
    var centers: [8]f64 = .{ 0.128, 0.388, 0.657, 0.942, 1.256, 1.618, 2.069, 2.733 };
    for (0..16) |_| {
        var sums: [8]f64 = @splat(0.0);
        var cnts: [8]f64 = @splat(0.0);
        for (samples) |s| {
            const a: f64 = @abs(s);
            var best: usize = 0;
            var bd = @abs(a - centers[0]);
            for (1..8) |k| {
                const d = @abs(a - centers[k]);
                if (d < bd) {
                    bd = d;
                    best = k;
                }
            }
            sums[best] += a;
            cnts[best] += 1.0;
        }
        for (0..8) |k| {
            if (cnts[k] > 0.0) centers[k] = sums[k] / cnts[k];
        }
    }
    var out: [16]i8 = undefined;
    const scale: f64 = 40.0; // keeps max centroid safely <= 127
    for (0..8) |k| {
        const q = std.math.clamp(@round(centers[k] * scale), 1.0, 127.0);
        const qi: i8 = @intFromFloat(q);
        out[k] = qi;
        out[k + 8] = -qi;
    }
    _ = alloc;
    return out;
}

fn evalLayerConfig(
    alloc: std.mem.Allocator,
    opts: v7q.QuantizeOptionsV7,
    rows: u32,
    cols: u32,
    w: []const f32,
    h: []const f64,
) !struct { proxy_sqnr: f64, w_sqnr: f64, max_abs: f64, bpw: f64 } {
    var enc = try v7q.quantizeMatrixV7(alloc, opts, rows, cols, w);
    defer enc.deinit(alloc);
    const dq = try v7q.dequantizeMatrixV7(alloc, enc);
    defer alloc.free(dq);
    const hm = try v7q.computeHessianProxyMetrics(w, dq, h, rows, cols);
    const wm = try v7q.computeErrorMetrics(w, dq);
    return .{
        .proxy_sqnr = hm.proxy_sqnr_db,
        .w_sqnr = wm.sqnr_db,
        .max_abs = wm.max_abs,
        .bpw = try enc.effectiveBpw(),
    };
}

fn logitMetricsFromHidden(
    alloc: std.mem.Allocator,
    embed_raw: []const u8,
    hidden_vec: []const f32,
    tokens: usize,
    hidden: usize,
    vocab: usize,
    target_ids: []const u32,
    ref_logits_opt: ?[][]f32,
) !struct { nll: f64, ppl: f64, kl: f64, top1: f64, top5: f64 } {
    const logits = try alloc.alloc(f32, vocab);
    defer alloc.free(logits);
    var nll_sum: f64 = 0.0;
    var kl_sum: f64 = 0.0;
    var top1_ok: usize = 0;
    var top5_ok: usize = 0;
    var cnt: usize = 0;

    for (0..tokens) |t| {
        const xt = hidden_vec[t * hidden ..][0..hidden];
        bf16MatmulMt(embed_raw, xt, 1, vocab, hidden, logits);
        var max_l: f64 = -std.math.inf(f64);
        var max_idx: usize = 0;
        for (logits, 0..) |lv, vi| {
            if (lv > max_l) {
                max_l = lv;
                max_idx = vi;
            }
        }
        var sum_exp: f64 = 0.0;
        for (logits) |lv| sum_exp += @exp(@as(f64, lv) - max_l);
        const lse = max_l + @log(sum_exp);
        if (t + 1 < tokens) {
            const nxt = target_ids[t + 1];
            nll_sum += lse - @as(f64, logits[nxt]);
            cnt += 1;
        }
        if (ref_logits_opt) |refs| {
            const rl = refs[t];
            var rmax: f64 = -std.math.inf(f64);
            var ridx: usize = 0;
            for (rl, 0..) |rv, vi| {
                if (rv > rmax) {
                    rmax = rv;
                    ridx = vi;
                }
            }
            var rse: f64 = 0.0;
            for (rl) |rv| rse += @exp(@as(f64, rv) - rmax);
            const rlse = rmax + @log(rse);
            var kl: f64 = 0.0;
            for (rl, logits) |rv, qv| {
                const lp = @as(f64, rv) - rlse;
                const lq = @as(f64, qv) - lse;
                kl += @exp(lp) * (lp - lq);
            }
            kl_sum += kl;
            if (max_idx == ridx) top1_ok += 1;
            const r_qscore = logits[ridx];
            var higher: usize = 0;
            for (logits) |qv| {
                if (qv > r_qscore) higher += 1;
            }
            if (higher < 5) top5_ok += 1;
        }
    }
    const mean_nll = if (cnt > 0) nll_sum / @as(f64, @floatFromInt(cnt)) else 0.0;
    const tf: f64 = @floatFromInt(tokens);
    return .{
        .nll = mean_nll,
        .ppl = @exp(mean_nll),
        .kl = if (ref_logits_opt != null) kl_sum / tf else 0.0,
        .top1 = if (ref_logits_opt != null) 100.0 * @as(f64, @floatFromInt(top1_ok)) / tf else 100.0,
        .top5 = if (ref_logits_opt != null) 100.0 * @as(f64, @floatFromInt(top5_ok)) / tf else 100.0,
    };
}

fn evalDraftU2LmHead(
    alloc: std.mem.Allocator,
    embed_raw: []const u8,
    final_hidden: []const f32,
    n_tok: usize,
    hidden: usize,
    vocab: usize,
) !void {
    std.debug.print("\n=== STAGE 2C: v7_draft_u2 ON REAL LFM3-1.7B lm_head ([{d}, {d}], {d} real held-out tokens) ===\n", .{ vocab, hidden, n_tok });
    const n_grp = hidden / v7.DRAFT_U2_GROUP_SIZE;
    const ref_logits = try alloc.alloc(f32, n_tok * vocab);
    defer alloc.free(ref_logits);
    const q_logits = try alloc.alloc(f32, n_tok * vocab);
    defer alloc.free(q_logits);

    const Ctx = struct {
        embed: []const u8,
        h: []const f32,
        n_tok: usize,
        hidden: usize,
        vocab: usize,
        n_grp: usize,
        ref_out: []f32,
        q_out: []f32,
    };
    const work = struct {
        fn f(c: Ctx, r0: usize, r1: usize) void {
            var grp_src: [128]f32 = undefined;
            var grp_q: [128]u2 = undefined;
            var grp_dq: [128]f64 = undefined;
            var wq_row: [2048]f32 = undefined;
            for (r0..r1) |r| {
                const off = r * c.hidden;
                for (0..c.n_grp) |g| {
                    for (0..128) |j| grp_src[j] = bf16ToF32(c.embed, off + g * 128 + j);
                    const params = v7.encodeDraftU2Group128(&grp_src, &grp_q);
                    v7.decodeDraftU2Group128(&grp_q, params, &grp_dq) catch unreachable;
                    for (0..128) |j| wq_row[g * 128 + j] = @floatCast(grp_dq[j]);
                }
                for (0..c.n_tok) |t| {
                    const xt = c.h[t * c.hidden ..][0..c.hidden];
                    var rs: f32 = 0.0;
                    var qs: f32 = 0.0;
                    for (0..c.hidden) |k| {
                        rs += bf16ToF32(c.embed, off + k) * xt[k];
                        qs += wq_row[k] * xt[k];
                    }
                    c.ref_out[t * c.vocab + r] = rs;
                    c.q_out[t * c.vocab + r] = qs;
                }
            }
        }
    }.f;
    runParallelRows(vocab, Ctx, .{ .embed = embed_raw, .h = final_hidden, .n_tok = n_tok, .hidden = hidden, .vocab = vocab, .n_grp = n_grp, .ref_out = ref_logits, .q_out = q_logits }, work);

    var top1_ok: usize = 0;
    var top5_ok: usize = 0;
    var kl_sum: f64 = 0.0;
    for (0..n_tok) |t| {
        const rl = ref_logits[t * vocab ..][0..vocab];
        const ql = q_logits[t * vocab ..][0..vocab];
        var rmax: f64 = -std.math.inf(f64);
        var qmax: f64 = -std.math.inf(f64);
        var ridx: usize = 0;
        var qidx: usize = 0;
        for (rl, ql, 0..) |rv, qv, vi| {
            if (rv > rmax) {
                rmax = rv;
                ridx = vi;
            }
            if (qv > qmax) {
                qmax = qv;
                qidx = vi;
            }
        }
        if (ridx == qidx) top1_ok += 1;
        var higher: usize = 0;
        const qr = ql[ridx];
        for (ql) |qv| {
            if (qv > qr) higher += 1;
        }
        if (higher < 5) top5_ok += 1;
        var rse: f64 = 0.0;
        var qse: f64 = 0.0;
        for (rl, ql) |rv, qv| {
            rse += @exp(@as(f64, rv) - rmax);
            qse += @exp(@as(f64, qv) - qmax);
        }
        const rlse = rmax + @log(rse);
        const qlse = qmax + @log(qse);
        var kl: f64 = 0.0;
        for (rl, ql) |rv, qv| {
            const lp = @as(f64, rv) - rlse;
            const lq = @as(f64, qv) - qlse;
            kl += @exp(lp) * (lp - lq);
        }
        kl_sum += kl;
    }
    const tf: f64 = @floatFromInt(n_tok);
    const bf16_bytes = vocab * hidden * 2;
    const d2_bytes = vocab * hidden / 4 + vocab * n_grp * 4;
    std.debug.print(
        "[DRAFT_U2 lm_head] top1={d:.2}% top5={d:.2}% mean_kl={d:.4} size={d:.1} MiB vs BF16 {d:.1} MiB ({d:.2}x smaller, {d:.2} bpw)\n",
        .{
            100.0 * @as(f64, @floatFromInt(top1_ok)) / tf,
            100.0 * @as(f64, @floatFromInt(top5_ok)) / tf,
            kl_sum / tf,
            @as(f64, @floatFromInt(d2_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(bf16_bytes)) / (1024.0 * 1024.0),
            @as(f64, @floatFromInt(bf16_bytes)) / @as(f64, @floatFromInt(d2_bytes)),
            @as(f64, @floatFromInt(d2_bytes * 8)) / @as(f64, @floatFromInt(vocab * hidden)),
        },
    );
}

fn runDsvRealWeightAudit(alloc: std.mem.Allocator, io: std.Io, dsv_qad_dir: []const u8) !void {
    std.debug.print("\n=== REAL DSV4.1-Flash-1214 (HI2-2.8-M5U-qad shard 2 plain8) WEIGHT AUDIT ===\n", .{});
    const path = try std.fs.path.join(alloc, &.{ dsv_qad_dir, "model-00002-of-00040.safetensors" });
    defer alloc.free(path);
    var sf = sfp.SafetensorsFile.open(alloc, io, path) catch |err| {
        std.debug.print("[DSV4.1] skipped ({s}: {s})\n", .{ path, @errorName(err) });
        return;
    };
    defer sf.deinit();

    const targets = [_]struct { prefix: []const u8, rows: u32, cols: u32 }{
        .{ .prefix = "layers.8.attn.wo_b", .rows = 5120, .cols = 8192 },
        .{ .prefix = "layers.8.ffn.shared_experts.w2", .rows = 5120, .cols = 2304 },
    };
    var nbuf: [160]u8 = undefined;
    for (targets) |t| {
        const cm = sf.get(try std.fmt.bufPrint(&nbuf, "{s}.hi2v6_codes", .{t.prefix})) orelse continue;
        const sm = sf.get(try std.fmt.bufPrint(&nbuf, "{s}.hi2v6_row_scale", .{t.prefix})) orelse continue;
        const im = sf.get(try std.fmt.bufPrint(&nbuf, "{s}.hi2v6_tile_code_id", .{t.prefix})) orelse continue;
        const cids = sf.data(im);
        if (cids.len == 0 or cids[0] != v6.PLAIN8_CODE_ID) {
            std.debug.print("[DSV4.1] {s} cid={d} (skipping non-plain8)\n", .{ t.prefix, if (cids.len > 0) cids[0] else 255 });
            continue;
        }
        const codes_raw = sf.data(cm);
        const scales_raw = sf.data(sm);
        // Decode first 256 rows x cols (exact plain8 int8 * row_scale, then inverse FWHT-128).
        const r_sub: usize = 256;
        const cols: usize = t.cols;
        const n_kt = cols / 16;
        const w = try alloc.alloc(f32, r_sub * cols);
        defer alloc.free(w);
        const row_f64 = try alloc.alloc(f64, cols);
        defer alloc.free(row_f64);
        const codes_u32: []const u32 = @alignCast(std.mem.bytesAsSlice(u32, codes_raw));
        const scales_f32: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, scales_raw));
        for (0..r_sub / 16) |rt| {
            for (0..16) |tr| {
                const r = rt * 16 + tr;
                const rs: f64 = scales_f32[r];
                for (0..n_kt) |kt| {
                    const tid = rt * n_kt + kt;
                    var tile_i8: [256]i8 = undefined;
                    try v6.decodeTileV6(v6.PLAIN8_CODE_ID, codes_u32[tid * 64 ..][0..64], null, null, false, &tile_i8);
                    for (0..16) |tc| row_f64[kt * 16 + tc] = @as(f64, @floatFromInt(tile_i8[tr * 16 + tc])) * rs;
                }
                v6.fwhtTileInplaceF64(row_f64, 128);
                for (0..cols) |c| w[r * cols + c] = @floatCast(row_f64[c] * v6.pwSgnF64(@intCast(c), v7.SEED_COL));
            }
        }
        const st = channelKurtosisStats(w, r_sub, cols);
        std.debug.print("[DSV4.1 plain8] {s} (256x{d}): max_col_kurt={d:.2} top16_energy={d:.2}%\n", .{ t.prefix, cols, st.max_kurt, st.top16_energy_pct });
    }
}

fn runSweep(alloc: std.mem.Allocator, io: std.Io, cfg: Config) !void {
    const cfg_tok = try tok_mod.BpeTokenizer.loadFromFile(alloc, cfg.tok_path);
    var tok = cfg_tok;
    defer tok.deinit();

    var splits = try loadStratifiedRealSplits(alloc, io, cfg.corpus_path, &tok, cfg.train_windows, cfg.eval_windows, cfg.seq_len);
    defer splits.deinit(alloc);

    const model_path = try std.fs.path.join(alloc, &.{ cfg.model_dir, "model.safetensors" });
    defer alloc.free(model_path);
    var sf = try sfp.SafetensorsFile.open(alloc, io, model_path);
    defer sf.deinit();

    const embed_raw = sf.data(sf.get("model.embed_tokens.weight").?);
    const embed_norm = try loadBf16TensorF32(alloc, &sf, "model.embedding_norm.weight");
    defer alloc.free(embed_norm);

    const fwd_state = Lfm3ForwardState{
        .alloc = alloc,
        .sf = &sf,
        .embed = embed_raw,
        .embed_norm = embed_norm,
        .kinds = lfm3LayerKinds(),
    };

    var captures = std.ArrayList(CapturedLayer).empty;
    defer {
        for (captures.items) |cp| {
            alloc.free(cp.x);
            alloc.free(cp.tensor_name);
        }
        captures.deinit(alloc);
    }

    const train_slices = try alloc.alloc([]const u32, splits.train_windows.len);
    defer alloc.free(train_slices);
    for (splits.train_windows, 0..) |w, i| train_slices[i] = w;
    const eval_slices = try alloc.alloc([]const u32, splits.eval_windows.len);
    defer alloc.free(eval_slices);
    for (splits.eval_windows, 0..) |w, i| eval_slices[i] = w;

    std.debug.print("[FWD] Capturing real LFM3-1.7B train activations ({d} windows x {d} tok)...\n", .{ splits.train_windows.len, cfg.seq_len });
    try runLfm3ForwardCapture(alloc, &fwd_state, train_slices, true, &captures, null, null, null);

    var heldout_final: []f32 = undefined;
    var empty_caps = std.ArrayList(CapturedLayer).empty;
    defer empty_caps.deinit(alloc);
    std.debug.print("[FWD] Running real LFM3-1.7B held-out BF16 baseline ({d} windows x {d} tok)...\n", .{ splits.eval_windows.len, cfg.seq_len });
    try runLfm3ForwardCapture(alloc, &fwd_state, eval_slices, false, &empty_caps, &heldout_final, null, null);
    defer alloc.free(heldout_final);

    // Compute exact real BF16 held-out PPL on the first 2 eval windows (fast) or all.
    var nll_sum: f64 = 0.0;
    var nll_cnt: usize = 0;
    for (0..@min(@as(usize, 2), splits.eval_windows.len)) |wi| {
        const hv = heldout_final[wi * cfg.seq_len * 2048 ..][0 .. cfg.seq_len * 2048];
        const m = try logitMetricsFromHidden(alloc, embed_raw, hv, cfg.seq_len, 2048, 128000, splits.eval_windows[wi], null);
        nll_sum += m.nll;
        nll_cnt += 1;
    }
    const bf16_nll = nll_sum / @as(f64, @floatFromInt(nll_cnt));
    std.debug.print("[BF16 BASELINE] held-out real text (windows=0..{d}): NLL={d:.4} PPL={d:.2}\n", .{ nll_cnt - 1, bf16_nll, @exp(bf16_nll) });

    // Real DSV4.1-Flash-1214 intact plain8 shard audit.
    try runDsvRealWeightAudit(alloc, io, cfg.dsv_qad_dir);

    // Collect real normalized rotated weights for w4nl_perm Lloyd-Max tuning.
    var lut_samples = std.ArrayList(f32).empty;
    defer lut_samples.deinit(alloc);

    const k_eval: u32 = 2048;
    const rows: u32 = cfg.sweep_rows;
    const n_tok: usize = splits.train_windows.len * cfg.seq_len;

    for (captures.items) |cp| {
        const w_full = try loadBf16SliceF32(alloc, &sf, cp.tensor_name, rows, k_eval, 0, 0);
        defer alloc.free(w_full);

        // Slice activations to match k_eval (exact full K=2048 for q/o, aligned 2048-col slice for w2).
        const x_sub = try alloc.alloc(f32, n_tok * k_eval);
        defer alloc.free(x_sub);
        if (cp.cols == k_eval) {
            @memcpy(x_sub, cp.x);
        } else {
            for (0..n_tok) |t| @memcpy(x_sub[t * k_eval ..][0..k_eval], cp.x[t * cp.cols ..][0..k_eval]);
        }

        const wst = channelKurtosisStats(w_full, rows, k_eval);
        const ast = channelKurtosisStats(x_sub, n_tok, k_eval);
        std.debug.print(
            "\n=== REAL LAYER {s} ({s}) [{d}x{d}] w_max_kurt={d:.2} w_top16={d:.2}% x_max_kurt={d:.2} x_top16={d:.2}% ===\n",
            .{ cp.name, cp.tensor_name, rows, k_eval, wst.max_kurt, wst.top16_energy_pct, ast.max_kurt, ast.top16_energy_pct },
        );

        const h_mat = try accumHessianMt(alloc, x_sub, n_tok, k_eval);
        defer alloc.free(h_mat);
        const act_amax = try computeActAmax(alloc, x_sub, n_tok, k_eval);
        defer alloc.free(act_amax);

        // Collect normalized post-FWHT samples for w4nl_perm Lloyd-Max tuning.
        const row_tmp = try alloc.alloc(f64, k_eval);
        defer alloc.free(row_tmp);
        for (0..@min(@as(usize, 64), rows)) |r| {
            for (0..k_eval) |c| row_tmp[c] = @as(f64, w_full[r * k_eval + c]) * v6.pwSgnF64(@intCast(c), v7.SEED_COL);
            v6.fwhtTileInplaceF64(row_tmp, 128);
            var ss: f64 = 0.0;
            for (row_tmp) |val| ss += val * val;
            const rms = @sqrt(ss / @as(f64, @floatFromInt(k_eval)));
            if (rms > 0.0) {
                for (0..k_eval) |c| try lut_samples.append(alloc, @floatCast(row_tmp[c] / rms));
            }
        }

        // --- STAGE 2A: Algorithm Ladder at matched bpw (2.00, 2.25, 2.50, 2.75) ---
        if (std.mem.eql(u8, cp.name, "L12.w2") or std.mem.eql(u8, cp.name, "L12.o_proj") or std.mem.eql(u8, cp.name, "L22.w2")) {
            const ladder_cids = [_]struct { cid: u8, name: []const u8 }{
                .{ .cid = 1, .name = "u24_tri_k2 (2.00)" },
                .{ .cid = 33, .name = "u24_tri_k2p25 (2.25)" },
                .{ .cid = 2, .name = "u24_tri_k2p5 (2.50)" },
                .{ .cid = 5, .name = "u24_tri_f1_k2p75_d4 (2.75)" },
            };
            for (ladder_cids) |lc| {
                const m_base = try evalLayerConfig(alloc, .{
                    .cid = lc.cid,
                    .use_ldlq = false,
                    .hessian_weighted = false,
                    .beam_width = 128,
                    .scale_grid_init = false,
                    .scale_iters = 0,
                }, rows, k_eval, w_full, h_mat);
                std.debug.print("  [2A {s}] v6.2_base         : proxy={d:.2} dB w_sqnr={d:.2} dB bpw={d:.4}\n", .{ lc.name, m_base.proxy_sqnr, m_base.w_sqnr, m_base.bpw });
                if (lc.cid == 2 or lc.cid == 1) {
                    for ([_]f64{ 1e-3, 1e-2, 5e-2 }) |dp| {
                        const md = try evalLayerConfig(alloc, .{
                            .cid = lc.cid,
                            .hessian = h_mat,
                            .damp = dp,
                            .use_ldlq = true,
                            .hessian_weighted = false,
                            .beam_width = 128,
                            .scale_grid_init = false,
                            .scale_iters = 0,
                        }, rows, k_eval, w_full, h_mat);
                        std.debug.print("  [2A {s}] +ldlq damp={d:.3} : proxy={d:.2} dB ({d:.2})\n", .{ lc.name, dp, md.proxy_sqnr, md.proxy_sqnr - m_base.proxy_sqnr });
                    }
                    for ([_]u16{ 128, 256, 512 }) |bw| {
                        const mb = try evalLayerConfig(alloc, .{
                            .cid = lc.cid,
                            .hessian = h_mat,
                            .damp = 0.01,
                            .use_ldlq = true,
                            .hessian_weighted = true,
                            .beam_width = bw,
                            .scale_grid_init = false,
                            .scale_iters = 0,
                        }, rows, k_eval, w_full, h_mat);
                        std.debug.print("  [2A {s}] +D[k] B={d:<3}      : proxy={d:.2} dB ({d:.2})\n", .{ lc.name, bw, mb.proxy_sqnr, mb.proxy_sqnr - m_base.proxy_sqnr });
                    }
                    for ([_]u8{ 1, 2, 3 }) |it| {
                        const mi = try evalLayerConfig(alloc, .{
                            .cid = lc.cid,
                            .hessian = h_mat,
                            .damp = 0.01,
                            .use_ldlq = true,
                            .hessian_weighted = true,
                            .beam_width = 256,
                            .scale_grid_init = true,
                            .scale_iters = it,
                        }, rows, k_eval, w_full, h_mat);
                        std.debug.print("  [2A {s}] +scale_iters={d}  : proxy={d:.2} dB ({d:.2})\n", .{ lc.name, it, mi.proxy_sqnr, mi.proxy_sqnr - m_base.proxy_sqnr });
                    }
                } else {
                    const mv7 = try evalLayerConfig(alloc, .{
                        .cid = lc.cid,
                        .hessian = h_mat,
                        .damp = 0.01,
                        .use_ldlq = true,
                        .hessian_weighted = true,
                        .beam_width = 256,
                        .scale_grid_init = true,
                        .scale_iters = 2,
                    }, rows, k_eval, w_full, h_mat);
                    std.debug.print("  [2A {s}] v7_ldlq_B256_it2  : proxy={d:.2} dB ({d:.2}) w_sqnr={d:.2} dB bpw={d:.4}\n", .{ lc.name, mv7.proxy_sqnr, mv7.proxy_sqnr - m_base.proxy_sqnr, mv7.w_sqnr, mv7.bpw });
                }
            }
        }

        // --- STAGE 2B: Outlier Defense Sweep (SmoothQuant, OutlierStrip, MicroExpU4) ---
        if (std.mem.eql(u8, cp.name, "L0.w2") or std.mem.eql(u8, cp.name, "L12.w2") or std.mem.eql(u8, cp.name, "L22.w2") or std.mem.eql(u8, cp.name, "L22.o_proj")) {
            for ([_]u16{ 0, 8 }) |ko| {
                for ([_]f64{ 0.0, 0.25, 0.50, 0.75 }) |al| {
                    const ms = try evalLayerConfig(alloc, .{
                        .cid = 2,
                        .k_out = ko,
                        .hessian = h_mat,
                        .act_amax = if (al > 0.0) act_amax else null,
                        .smooth_alpha = al,
                        .damp = 0.01,
                        .use_ldlq = true,
                        .hessian_weighted = true,
                        .beam_width = 128,
                        .scale_grid_init = true,
                        .scale_iters = 1,
                    }, rows, k_eval, w_full, h_mat);
                    std.debug.print("  [2B smooth] k_out={d:<2} alpha={d:.2} : proxy={d:.2} dB w_sqnr={d:.2} dB bpw={d:.4}\n", .{ ko, al, ms.proxy_sqnr, ms.w_sqnr, ms.bpw });
                }
            }
            for ([_]u16{ 0, 4, 8, 16 }) |ko| {
                const mk = try evalLayerConfig(alloc, .{
                    .cid = 2,
                    .k_out = ko,
                    .hessian = h_mat,
                    .damp = 0.01,
                    .use_ldlq = true,
                    .hessian_weighted = true,
                    .beam_width = 128,
                    .scale_grid_init = true,
                    .scale_iters = 1,
                }, rows, k_eval, w_full, h_mat);
                std.debug.print("  [2B strip ] k_out={d:<2}           : proxy={d:.2} dB w_sqnr={d:.2} dB bpw={d:.4}\n", .{ ko, mk.proxy_sqnr, mk.w_sqnr, mk.bpw });
            }
            for ([_]u32{ 0, 64, 32 }) |bk| {
                const mbk = try evalLayerConfig(alloc, .{
                    .cid = 2,
                    .blk_k = bk,
                    .hessian = h_mat,
                    .damp = 0.01,
                    .use_ldlq = true,
                    .hessian_weighted = true,
                    .beam_width = 128,
                    .scale_grid_init = true,
                    .scale_iters = 1,
                }, rows, k_eval, w_full, h_mat);
                std.debug.print("  [2B u4exp ] blk_k={d:<2}           : proxy={d:.2} dB w_sqnr={d:.2} dB bpw={d:.4}\n", .{ bk, mbk.proxy_sqnr, mbk.w_sqnr, mbk.bpw });
            }
        }

        // --- STAGE 2C: New v7 Codecs on real layers ---
        if (std.mem.eql(u8, cp.name, "L12.w2") or std.mem.eql(u8, cp.name, "L22.o_proj")) {
            const mt2 = try evalLayerConfig(alloc, .{ .cid = 1, .hessian = h_mat, .beam_width = 128, .scale_iters = 1 }, rows, k_eval, w_full, h_mat);
            const me2 = try evalLayerConfig(alloc, .{ .cid = v7.V7_MXFP_E2M1_K2_CODE_ID, .hessian = h_mat, .beam_width = 128, .scale_iters = 1 }, rows, k_eval, w_full, h_mat);
            const mt3 = try evalLayerConfig(alloc, .{ .cid = 6, .hessian = h_mat, .beam_width = 128, .scale_iters = 1 }, rows, k_eval, w_full, h_mat);
            const me3 = try evalLayerConfig(alloc, .{ .cid = v7.V7_MXFP_E2M1_K3_CODE_ID, .hessian = h_mat, .beam_width = 16, .scale_iters = 1 }, rows, k_eval, w_full, h_mat);
            std.debug.print("  [2C e2m1  ] 2.00: tri_k2={d:.2} dB vs e2m1_k2={d:.2} dB | 3.00: tri_k3={d:.2} dB vs e2m1_k3(B16)={d:.2} dB\n", .{ mt2.proxy_sqnr, me2.proxy_sqnr, mt3.proxy_sqnr, me3.proxy_sqnr });
        }
    }

    // Tune v7_w4nl_perm 16-entry symmetric LUT on REAL rotated LFM3-1.7B weights!
    const tuned_lut = tuneW4nlLutReal(alloc, lut_samples.items);
    std.debug.print("\n=== STAGE 2C: v7_w4nl_perm REAL-DATA LLOYD-MAX LUT TUNING ({d} real rotated weights) ===\n", .{lut_samples.items.len});
    std.debug.print("  DEFAULT_W4NL_POS: {any}\n  TUNED_W4NL_POS  : {any}\n", .{ v7.DEFAULT_W4NL_POS, tuned_lut[0..8].* });
    for (captures.items) |cp| {
        if (!std.mem.eql(u8, cp.name, "L12.w2") and !std.mem.eql(u8, cp.name, "L22.w2") and !std.mem.eql(u8, cp.name, "L12.o_proj")) continue;
        const w_full = try loadBf16SliceF32(alloc, &sf, cp.tensor_name, rows, k_eval, 0, 0);
        defer alloc.free(w_full);
        const x_sub = try alloc.alloc(f32, n_tok * k_eval);
        defer alloc.free(x_sub);
        if (cp.cols == k_eval) @memcpy(x_sub, cp.x) else for (0..n_tok) |t| @memcpy(x_sub[t * k_eval ..][0..k_eval], cp.x[t * cp.cols ..][0..k_eval]);
        const h_mat = try accumHessianMt(alloc, x_sub, n_tok, k_eval);
        defer alloc.free(h_mat);
        const m_def = try evalLayerConfig(alloc, .{ .cid = v7.V7_W4NL_PERM_CODE_ID, .hessian = h_mat, .w4nl_lut = v7.DEFAULT_W4NL_LUT, .scale_iters = 2 }, rows, k_eval, w_full, h_mat);
        const m_tun = try evalLayerConfig(alloc, .{ .cid = v7.V7_W4NL_PERM_CODE_ID, .hessian = h_mat, .w4nl_lut = tuned_lut, .scale_iters = 2 }, rows, k_eval, w_full, h_mat);
        const m_tri4 = try evalLayerConfig(alloc, .{ .cid = 9, .hessian = h_mat, .beam_width = 128, .scale_iters = 1 }, rows, k_eval, w_full, h_mat);
        std.debug.print("  [2C w4nl {s}] default={d:.2} dB tuned={d:.2} dB ({d:.2}) | u24_tri_f2_k4_d2={d:.2} dB\n", .{ cp.name, m_def.proxy_sqnr, m_tun.proxy_sqnr, m_tun.proxy_sqnr - m_def.proxy_sqnr, m_tri4.proxy_sqnr });
    }

    // Real lm_head evaluation for v7_draft_u2.
    try evalDraftU2LmHead(alloc, embed_raw, heldout_final, @min(cfg.lm_head_tokens, splits.eval_windows.len * cfg.seq_len), 2048, 128000);
}

/// Real-text per-row AdamW QAD scale_mult polish (minimizes ||Y_teacher - sm * Y_student||^2
/// on strictly REAL train tokens; held-out tokens are never seen by QAD).
fn fitRowScaleMultQad(
    alloc: std.mem.Allocator,
    y_teacher: []const f32,
    y_student: []const f32,
    tokens: usize,
    rows: usize,
    mult_out: []f32,
) !void {
    @memset(mult_out, 1.0);
    const m = try alloc.alloc(f64, rows);
    defer alloc.free(m);
    const v = try alloc.alloc(f64, rows);
    defer alloc.free(v);
    @memset(m, 0.0);
    @memset(v, 0.0);
    const lr: f64 = 5e-3;
    const b1: f64 = 0.9;
    const b2: f64 = 0.999;
    const eps: f64 = 1e-8;
    const inv_t: f64 = 1.0 / @as(f64, @floatFromInt(tokens));
    for (1..41) |step| {
        const bc1 = 1.0 - std.math.pow(f64, b1, @floatFromInt(step));
        const bc2 = 1.0 - std.math.pow(f64, b2, @floatFromInt(step));
        for (0..rows) |r| {
            var grad: f64 = 0.0;
            const sm: f64 = mult_out[r];
            for (0..tokens) |t| {
                const yt: f64 = y_teacher[t * rows + r];
                const ys: f64 = y_student[t * rows + r];
                grad += 2.0 * (sm * ys - yt) * ys;
            }
            grad *= inv_t;
            m[r] = b1 * m[r] + (1.0 - b1) * grad;
            v[r] = b2 * v[r] + (1.0 - b2) * grad * grad;
            const upd = lr * (m[r] / bc1) / (@sqrt(v[r] / bc2) + eps);
            mult_out[r] = @floatCast(std.math.clamp(sm - upd, 0.5, 2.0));
        }
    }
}

/// Effective encoded bpw (×100) including mandatory per-group metadata (e.g.,
/// `v7_draft_u2` carries 32 bits of `scale_f16 + zp_f16` per 128 weights = +0.25 bpw).
pub fn effectiveCodecBpwX100(spec: v7.V7CodeSpec) u16 {
    return switch (spec.code_id) {
        v7.V7_DRAFT_U2_CODE_ID => spec.bpw_x100 + 25,
        else => spec.bpw_x100,
    };
}

/// Resolves the actual HI2 v6.2 codec used by the `v6.2_ptq`/`v6.2_qad` arms
/// so v7-only codec IDs (`40..43`) are never reported as a v6.2 baseline.
pub fn v62BaselineCidFor(cid: u8) !u8 {
    const spec = try v7.codeSpecV7(cid);
    const v62_cid: u8 = switch (spec.code_id) {
        v7.V7_W4NL_PERM_CODE_ID => 9, // u24_tri_f2_k4_d2 (4.00 bpw)
        v7.V7_MXFP_E2M1_K2_CODE_ID => 1, // u24_tri_k2 (2.00 bpw)
        v7.V7_MXFP_E2M1_K3_CODE_ID => 6, // u24_tri_f1_k3_d3 (3.00 bpw)
        v7.V7_DRAFT_U2_CODE_ID => 33, // u24_tri_k2p25 (2.25 bpw, matches 2.00 + 0.25 group meta)
        else => spec.code_id,
    };
    const v62_spec = try v6.codeSpec(v62_cid);
    if (!v62.codecSupported(v62_cid)) return error.UnsupportedCodec;
    if (v62_spec.bpw_x100 != effectiveCodecBpwX100(spec)) return error.MismatchedBaselineBpw;
    return v62_cid;
}

fn decodeV62MatrixF32(
    alloc: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    enc: v62.MatrixEncoded,
) ![]f32 {
    const spec = try v6.codeSpec(cid);
    const n_rt = rows / v6.TILE_H_V6;
    const n_kt = cols / v6.TILE_W_V6;
    const n_words: usize = spec.n_words;
    const out = try alloc.alloc(f32, rows * cols);
    errdefer alloc.free(out);
    var tile_i8: [v6.TILE_ELEMS_V6]i8 = undefined;
    const row_f64 = try alloc.alloc(f64, cols);
    defer alloc.free(row_f64);
    for (0..n_rt) |rt| {
        for (0..n_kt) |kt| {
            const tid = rt * n_kt + kt;
            try v6.decodeTileV6(cid, enc.codes[tid * n_words ..][0..n_words], null, null, false, &tile_i8);
            for (0..v6.TILE_H_V6) |tr| {
                const r = rt * v6.TILE_H_V6 + tr;
                const sc = enc.row_scale[r];
                const dst = out[r * cols + kt * v6.TILE_W_V6 ..][0..v6.TILE_W_V6];
                for (0..v6.TILE_W_V6) |tc| {
                    dst[tc] = @as(f32, @floatFromInt(tile_i8[tr * v6.TILE_W_V6 + tc])) * sc;
                }
            }
        }
        for (0..v6.TILE_H_V6) |tr| {
            const r = rt * v6.TILE_H_V6 + tr;
            const dst = out[r * cols ..][0..cols];
            for (0..cols) |c| row_f64[c] = dst[c];
            v6.fwhtTileInplaceF64(row_f64, 128);
            for (0..cols) |c| dst[c] = @floatCast(row_f64[c] * v6.pwSgnF64(@intCast(c), v6.SEED_COL));
        }
    }
    return out;
}

/// Pillar 1 & 2 per-token logit/tail comparison against BF16 teacher logits.
pub const TokenLogitStats = struct {
    kl: f64,
    nll: f64,
    has_nll: bool,
    top1_ok: bool,
    top5_ok: bool,
    conf_eligible: bool, // teacher margin > 0.25
    conf_flip: bool,
    hm_eligible: bool, // teacher margin > 2.0
    hm_flip: bool,
    hp_eligible: bool, // teacher top-1 prob >= 0.90
    hp_flip: bool,
};

pub const LogitTailMetrics = struct {
    nll: f64,
    ppl: f64,
    mean_kl: f64,
    median_kl: f64,
    post_window_kl: f64,
    post_window_cnt: usize,
    top1_pct: f64,
    top5_pct: f64,
    conf_flips: usize,
    conf_eligible: usize,
    conf_flip_pct: f64,
    hm_flips: usize,
    hm_eligible: usize,
    hm_flip_pct: f64,
    hp_flips: usize,
    hp_eligible: usize,
    hp_flip_pct: f64,
};

pub fn computeTokenLogitTailStats(
    ref_logits: []const f32,
    cand_logits: []const f32,
    next_target_id: ?u32,
) TokenLogitStats {
    std.debug.assert(ref_logits.len == cand_logits.len and ref_logits.len > 0);
    var r_max1: f64 = -std.math.inf(f64);
    var r_max2: f64 = -std.math.inf(f64);
    var r_idx: usize = 0;
    for (ref_logits, 0..) |rv, vi| {
        const v: f64 = rv;
        if (v > r_max1) {
            r_max2 = r_max1;
            r_max1 = v;
            r_idx = vi;
        } else if (v > r_max2) {
            r_max2 = v;
        }
    }
    var q_max: f64 = -std.math.inf(f64);
    var q_idx: usize = 0;
    for (cand_logits, 0..) |qv, vi| {
        if (qv > q_max) {
            q_max = qv;
            q_idx = vi;
        }
    }
    var r_sum: f64 = 0.0;
    var q_sum: f64 = 0.0;
    for (ref_logits) |rv| r_sum += @exp(@as(f64, rv) - r_max1);
    for (cand_logits) |qv| q_sum += @exp(@as(f64, qv) - q_max);
    const r_lse = r_max1 + @log(r_sum);
    const q_lse = q_max + @log(q_sum);

    var kl: f64 = 0.0;
    for (ref_logits, cand_logits) |rv, qv| {
        const lp = @as(f64, rv) - r_lse;
        const lq = @as(f64, qv) - q_lse;
        kl += @exp(lp) * (lp - lq);
    }
    const r_margin = r_max1 - r_max2;
    const r_p1 = @exp(r_max1 - r_lse);
    const flipped = (q_idx != r_idx);
    const r_qscore = cand_logits[r_idx];
    var higher: usize = 0;
    for (cand_logits) |qv| {
        if (qv > r_qscore) higher += 1;
    }
    const nll_val: f64 = if (next_target_id) |tid| q_lse - @as(f64, cand_logits[tid]) else 0.0;
    return .{
        .kl = @max(0.0, kl),
        .nll = nll_val,
        .has_nll = (next_target_id != null),
        .top1_ok = !flipped,
        .top5_ok = (higher < 5),
        .conf_eligible = (r_margin > 0.25),
        .conf_flip = (r_margin > 0.25 and flipped),
        .hm_eligible = (r_margin > 2.0),
        .hm_flip = (r_margin > 2.0 and flipped),
        .hp_eligible = (r_p1 >= 0.90),
        .hp_flip = (r_p1 >= 0.90 and flipped),
    };
}

pub fn summarizeLogitTailMetrics(
    alloc: std.mem.Allocator,
    stats: []const TokenLogitStats,
    positions: []const usize,
    post_window_pos: usize,
) !LogitTailMetrics {
    std.debug.assert(stats.len == positions.len and stats.len > 0);
    const kls = try alloc.alloc(f64, stats.len);
    defer alloc.free(kls);
    var kl_sum: f64 = 0.0;
    var nll_sum: f64 = 0.0;
    var nll_cnt: usize = 0;
    var pw_kl_sum: f64 = 0.0;
    var pw_cnt: usize = 0;
    var top1_ok: usize = 0;
    var top5_ok: usize = 0;
    var conf_e: usize = 0;
    var conf_f: usize = 0;
    var hm_e: usize = 0;
    var hm_f: usize = 0;
    var hp_e: usize = 0;
    var hp_f: usize = 0;
    for (stats, positions, 0..) |st, pos, i| {
        kls[i] = st.kl;
        kl_sum += st.kl;
        if (st.has_nll) {
            nll_sum += st.nll;
            nll_cnt += 1;
        }
        if (pos >= post_window_pos) {
            pw_kl_sum += st.kl;
            pw_cnt += 1;
        }
        if (st.top1_ok) top1_ok += 1;
        if (st.top5_ok) top5_ok += 1;
        if (st.conf_eligible) conf_e += 1;
        if (st.conf_flip) conf_f += 1;
        if (st.hm_eligible) hm_e += 1;
        if (st.hm_flip) hm_f += 1;
        if (st.hp_eligible) hp_e += 1;
        if (st.hp_flip) hp_f += 1;
    }
    std.mem.sort(f64, kls, {}, std.sort.asc(f64));
    const mid = kls.len / 2;
    const median_kl = if ((kls.len % 2) == 1) kls[mid] else 0.5 * (kls[mid - 1] + kls[mid]);
    const tf: f64 = @floatFromInt(stats.len);
    const mean_nll = if (nll_cnt > 0) nll_sum / @as(f64, @floatFromInt(nll_cnt)) else 0.0;
    return .{
        .nll = mean_nll,
        .ppl = @exp(mean_nll),
        .mean_kl = kl_sum / tf,
        .median_kl = median_kl,
        .post_window_kl = if (pw_cnt > 0) pw_kl_sum / @as(f64, @floatFromInt(pw_cnt)) else 0.0,
        .post_window_cnt = pw_cnt,
        .top1_pct = 100.0 * @as(f64, @floatFromInt(top1_ok)) / tf,
        .top5_pct = 100.0 * @as(f64, @floatFromInt(top5_ok)) / tf,
        .conf_flips = conf_f,
        .conf_eligible = conf_e,
        .conf_flip_pct = if (conf_e > 0) 100.0 * @as(f64, @floatFromInt(conf_f)) / @as(f64, @floatFromInt(conf_e)) else 0.0,
        .hm_flips = hm_f,
        .hm_eligible = hm_e,
        .hm_flip_pct = if (hm_e > 0) 100.0 * @as(f64, @floatFromInt(hm_f)) / @as(f64, @floatFromInt(hm_e)) else 0.0,
        .hp_flips = hp_f,
        .hp_eligible = hp_e,
        .hp_flip_pct = if (hp_e > 0) 100.0 * @as(f64, @floatFromInt(hp_f)) / @as(f64, @floatFromInt(hp_e)) else 0.0,
    };
}

/// Pillar 3 MoE router fidelity: top-k expert agreement % and router-gate KL vs BF16.
pub const RouterFidelityMetrics = struct {
    topk_agreement_pct: f64,
    gate_kl: f64,
};

pub fn computeRouterFidelity(
    alloc: std.mem.Allocator,
    ref_gate: []const f32,
    cand_gate: []const f32,
    tokens: usize,
    n_experts: usize,
    top_k: usize,
) !RouterFidelityMetrics {
    if (tokens == 0 or n_experts == 0 or top_k == 0 or top_k > n_experts) return error.InvalidRouterShape;
    if (ref_gate.len != tokens * n_experts or cand_gate.len != tokens * n_experts) return error.LengthMismatch;
    const ref_idx = try alloc.alloc(usize, n_experts);
    defer alloc.free(ref_idx);
    const cand_idx = try alloc.alloc(usize, n_experts);
    defer alloc.free(cand_idx);

    var match_sum: usize = 0;
    var kl_sum: f64 = 0.0;
    for (0..tokens) |t| {
        const rg = ref_gate[t * n_experts ..][0..n_experts];
        const cg = cand_gate[t * n_experts ..][0..n_experts];
        for (0..n_experts) |i| {
            ref_idx[i] = i;
            cand_idx[i] = i;
        }
        const Desc = struct {
            vals: []const f32,
            fn lt(c: @This(), a: usize, b: usize) bool {
                if (c.vals[a] != c.vals[b]) return c.vals[a] > c.vals[b];
                return a < b;
            }
        };
        std.mem.sort(usize, ref_idx, Desc{ .vals = rg }, Desc.lt);
        std.mem.sort(usize, cand_idx, Desc{ .vals = cg }, Desc.lt);
        for (ref_idx[0..top_k]) |ri| {
            for (cand_idx[0..top_k]) |ci| {
                if (ri == ci) {
                    match_sum += 1;
                    break;
                }
            }
        }
        var r_max: f64 = -std.math.inf(f64);
        var c_max: f64 = -std.math.inf(f64);
        for (rg) |v| r_max = @max(r_max, @as(f64, v));
        for (cg) |v| c_max = @max(c_max, @as(f64, v));
        var r_s: f64 = 0.0;
        var c_s: f64 = 0.0;
        for (rg) |v| r_s += @exp(@as(f64, v) - r_max);
        for (cg) |v| c_s += @exp(@as(f64, v) - c_max);
        const r_lse = r_max + @log(r_s);
        const c_lse = c_max + @log(c_s);
        var kl: f64 = 0.0;
        for (rg, cg) |rv, cv| {
            const lp = @as(f64, rv) - r_lse;
            const lq = @as(f64, cv) - c_lse;
            kl += @exp(lp) * (lp - lq);
        }
        kl_sum += @max(0.0, kl);
    }
    return .{
        .topk_agreement_pct = 100.0 * @as(f64, @floatFromInt(match_sum)) / @as(f64, @floatFromInt(tokens * top_k)),
        .gate_kl = kl_sum / @as(f64, @floatFromInt(tokens)),
    };
}

/// Pillar 5 free-generation degeneration & EOS stop-accuracy metrics.
pub const DegenerationMetrics = struct {
    ngram3_repeat_pct: f64,
    ngram4_repeat_pct: f64,
    max_consecutive_loop: usize,
    eos_stopped: bool,
    eos_match: bool,
};

fn ngramRepeatPct(alloc: std.mem.Allocator, ids: []const u32, n: usize) !f64 {
    if (ids.len <= n) return 0.0;
    const total = ids.len - n + 1;
    var map = std.AutoHashMap(u64, void).init(alloc);
    defer map.deinit();
    var repeats: usize = 0;
    for (0..total) |i| {
        var h: u64 = 0xcbf29ce484222325;
        for (ids[i..][0..n]) |tok| {
            h ^= @as(u64, tok);
            h *%= 0x100000001b3;
        }
        const gop = try map.getOrPut(h);
        if (gop.found_existing) repeats += 1;
    }
    return 100.0 * @as(f64, @floatFromInt(repeats)) / @as(f64, @floatFromInt(total));
}

pub fn evaluateNgramDegeneration(
    alloc: std.mem.Allocator,
    generated_ids: []const u32,
    eos_token_id: u32,
    expected_eos: bool,
) !DegenerationMetrics {
    var eos_stopped = false;
    var eff_len = generated_ids.len;
    for (generated_ids, 0..) |id, i| {
        if (id == eos_token_id) {
            eos_stopped = true;
            eff_len = i + 1;
            break;
        }
    }
    const seq = generated_ids[0..eff_len];
    var max_loop: usize = 0;
    for (1..@min(@as(usize, 5), seq.len + 1)) |period| {
        var i: usize = 0;
        while (i + period <= seq.len) : (i += 1) {
            var reps: usize = 1;
            while (i + (reps + 1) * period <= seq.len and
                std.mem.eql(u32, seq[i..][0..period], seq[i + reps * period ..][0..period]))
            {
                reps += 1;
            }
            if (reps > 1 and reps > max_loop) max_loop = reps;
        }
    }
    return .{
        .ngram3_repeat_pct = try ngramRepeatPct(alloc, seq, 3),
        .ngram4_repeat_pct = try ngramRepeatPct(alloc, seq, 4),
        .max_consecutive_loop = max_loop,
        .eos_stopped = eos_stopped,
        .eos_match = (eos_stopped == expected_eos),
    };
}

/// Real BF16 transposed projection `out[hidden] += W_bf16[vocab, hidden]^T @ g[vocab]`.
fn bf16MatmulTransposeAccum(raw_w: []const u8, g: []const f32, vocab: usize, hidden: usize, out: []f32) void {
    if (builtin.os.tag == .macos and vocab * hidden >= 65536) {
        if (std.heap.c_allocator.alloc(f32, vocab * hidden)) |wf| {
            defer std.heap.c_allocator.free(wf);
            decodeBf16RawToF32(raw_w, wf);
            f32GemmBackwardXAccel(wf, g, 1, vocab, hidden, out, false);
            return;
        } else |_| {}
    }
    @memset(out, 0.0);
    for (0..vocab) |vi| {
        const gv = g[vi];
        if (gv == 0.0) continue;
        const base = vi * hidden;
        for (0..hidden) |c| {
            out[c] += gv * bf16ToF32(raw_w, base + c);
        }
    }
}

/// Centers one Rademacher MC draw for the exact softmax KL Fisher `diag(p) - p p^T`:
/// `v_j = sqrt(p_j) * z_j - p_j * sum_k sqrt(p_k) * z_k`.
/// Proof: `sum_j v_j == 0` (nulls constant logit shifts) and `E[v v^T] == diag(p) - p p^T`.
pub fn centerSoftmaxFisherDraw(probs: []const f64, draw_signs: []const f64, out: []f32) void {
    std.debug.assert(probs.len == draw_signs.len and probs.len == out.len);
    var s: f64 = 0.0;
    for (probs, draw_signs) |p, z| s += @sqrt(p) * z;
    for (probs, draw_signs, out) |p, z, *dst| {
        dst.* = @floatCast(@sqrt(p) * z - p * s);
    }
}

/// Exact RMSNorm input Jacobian backward: `d_x = J_RMSNorm(x, nw)^T @ d_out`.
pub fn rmsNormBackwardVec(x: []const f32, nw: []const f32, d_out: []const f32, eps: f32, d_x: []f32) void {
    std.debug.assert(x.len == nw.len and x.len == d_out.len and x.len == d_x.len);
    const hd_f: f64 = @floatFromInt(x.len);
    var ss: f64 = 0.0;
    for (x) |v| ss += @as(f64, v) * @as(f64, v);
    const inv_rms = 1.0 / @sqrt(ss / hd_f + @as(f64, eps));
    var dot: f64 = 0.0;
    for (x, nw, d_out) |xv, wv, dv| {
        const xn = @as(f64, xv) * inv_rms;
        dot += (@as(f64, dv) * @as(f64, wv)) * xn;
    }
    const coeff = dot / hd_f;
    for (x, nw, d_out, d_x) |xv, wv, dv, *dx| {
        const xn = @as(f64, xv) * inv_rms;
        const dg = @as(f64, dv) * @as(f64, wv);
        dx.* = @floatCast((dg - xn * coeff) * inv_rms);
    }
}

const Lfm3LayerFisher = struct {
    in_proj: ?[]f64 = null,
    out_proj: ?[]f64 = null,
    q_proj: ?[]f64 = null,
    k_proj: ?[]f64 = null,
    v_proj: ?[]f64 = null,
    o_proj: ?[]f64 = null,
    w1: []f64,
    w3: []f64,
    w2: []f64,

    fn deinit(self: *Lfm3LayerFisher, alloc: std.mem.Allocator) void {
        if (self.in_proj) |p| alloc.free(p);
        if (self.out_proj) |p| alloc.free(p);
        if (self.q_proj) |p| alloc.free(p);
        if (self.k_proj) |p| alloc.free(p);
        if (self.v_proj) |p| alloc.free(p);
        if (self.o_proj) |p| alloc.free(p);
        alloc.free(self.w1);
        alloc.free(self.w3);
        alloc.free(self.w2);
    }
};

const Lfm3AllLayerFisher = struct {
    layers: [24]Lfm3LayerFisher,

    fn deinit(self: *Lfm3AllLayerFisher, alloc: std.mem.Allocator) void {
        for (&self.layers) |*lf| lf.deinit(alloc);
    }
};

fn accumDiagSq(dst: []f64, g: []const f32, tokens: usize, dim: usize) void {
    for (0..tokens) |t| {
        const gr = g[t * dim ..][0..dim];
        for (0..dim) |d| {
            const v: f64 = gr[d];
            dst[d] += v * v;
        }
    }
}

/// Exact all-layer reverse-mode centered softmax KL Fisher across all 24 LFM3-1.7B layers.
/// Draws independent zero-mean centered Rademacher vectors `v_t = sqrt(p_t) z_t - p_t (sqrt(p_t).z_t)`
/// at all tokens simultaneously per pass (`E[v_t v_s^T] = delta_{ts}(diag(p_t) - p_t p_t^T)`),
/// giving exact unbiased layer-local `diag(H_out^(l))` for every projection in layers `23 -> 0`.
fn computeLfm3AllLayerFisher(
    alloc: std.mem.Allocator,
    sf: *const sfp.SafetensorsFile,
    embed_raw: []const u8,
    embed_norm: []const f32,
    kinds: [24]LayerKind,
    train_windows: []const []const u32,
    seq_len: usize,
    n_fisher_tok: usize,
    n_draws: usize,
    hidden: usize,
    inter: usize,
    n_q: usize,
    n_kv: usize,
    hd: usize,
    vocab: usize,
    eps: f32,
) !Lfm3AllLayerFisher {
    var out: Lfm3AllLayerFisher = undefined;
    for (0..24) |li| {
        const w1 = try alloc.alloc(f64, inter);
        @memset(w1, 0.0);
        const w3 = try alloc.alloc(f64, inter);
        @memset(w3, 0.0);
        const w2 = try alloc.alloc(f64, hidden);
        @memset(w2, 0.0);
        out.layers[li] = switch (kinds[li]) {
            .conv => blk: {
                const ip = try alloc.alloc(f64, 3 * hidden);
                @memset(ip, 0.0);
                const op = try alloc.alloc(f64, hidden);
                @memset(op, 0.0);
                break :blk .{ .in_proj = ip, .out_proj = op, .w1 = w1, .w3 = w3, .w2 = w2 };
            },
            .full_attention, .sliding_attention => blk: {
                const qp = try alloc.alloc(f64, hidden);
                @memset(qp, 0.0);
                const kp = try alloc.alloc(f64, n_kv * hd);
                @memset(kp, 0.0);
                const vp = try alloc.alloc(f64, n_kv * hd);
                @memset(vp, 0.0);
                const op = try alloc.alloc(f64, hidden);
                @memset(op, 0.0);
                break :blk .{ .q_proj = qp, .k_proj = kp, .v_proj = vp, .o_proj = op, .w1 = w1, .w3 = w3, .w2 = w2 };
            },
        };
    }
    errdefer out.deinit(alloc);

    const n_win = @min(train_windows.len, @max(@as(usize, 1), (n_fisher_tok + seq_len - 1) / seq_len));
    var total_tok_draws: usize = 0;
    var nbuf: [160]u8 = undefined;

    for (0..n_win) |wi| {
        const t_use = @min(seq_len, if (wi + 1 == n_win and n_fisher_tok % seq_len != 0) n_fisher_tok % seq_len else seq_len);
        const win_ids = train_windows[wi][0..t_use];
        var fwd_arena = std.heap.ArenaAllocator.init(alloc);
        defer fwd_arena.deinit();
        const fa = fwd_arena.allocator();

        const SavedLayer = struct {
            op_n_cache: ops.RmsNormCache,
            post_op_cache: ops.RmsNormCache,
            ffn_n_cache: ops.RmsNormCache,
            post_ffn_cache: ops.RmsNormCache,
            swiglu_cache: ops.SwiGluCache,
            conv_cache: ?ops.ShortConvCache = null,
            attn_cache: ?ops.Lfm3AttnCoreCache = null,
        };
        var saved: [24]SavedLayer = undefined;
        var h = try fa.alloc(f32, t_use * hidden);
        for (win_ids, 0..) |id, t| {
            for (0..hidden) |c| h[t * hidden + c] = bf16ToF32(embed_raw, @as(usize, id) * hidden + c);
        }
        const pos = try fa.alloc(u32, t_use);
        for (0..t_use) |t| pos[t] = @intCast(t);

        for (0..24) |li| {
            const op_nw = try loadBf16TensorF32(fa, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.operator_norm.weight", .{li}));
            const op_n = try ops.rmsNormForward(fa, h, op_nw, t_use, hidden, eps);
            const op_o = try fa.alloc(f32, t_use * hidden);
            var conv_c: ?ops.ShortConvCache = null;
            var attn_c: ?ops.Lfm3AttnCoreCache = null;
            switch (kinds[li]) {
                .conv => {
                    const cw = try loadBf16TensorF32(fa, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.conv.weight", .{li}));
                    const iw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.in_proj.weight", .{li})).?);
                    const in_o = try fa.alloc(f32, t_use * 3 * hidden);
                    bf16MatmulMt(iw, op_n.out, t_use, 3 * hidden, hidden, in_o);
                    const cv = try ops.shortConvForward(fa, in_o, cw, .{ .tokens = t_use, .hidden = hidden, .ksize = 7 });
                    conv_c = cv.cache;
                    const ow = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.out_proj.weight", .{li})).?);
                    bf16MatmulMt(ow, cv.out, t_use, hidden, hidden, op_o);
                },
                .full_attention, .sliding_attention => {
                    const qn = try loadBf16TensorF32(fa, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.q_norm.weight", .{li}));
                    const kn = try loadBf16TensorF32(fa, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_norm.weight", .{li}));
                    const q_o = try fa.alloc(f32, t_use * hidden);
                    const k_o = try fa.alloc(f32, t_use * n_kv * hd);
                    const v_o = try fa.alloc(f32, t_use * n_kv * hd);
                    const g_o = try fa.alloc(f32, t_use * n_q);
                    bf16MatmulMt(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.q_proj.weight", .{li})).?), op_n.out, t_use, hidden, hidden, q_o);
                    bf16MatmulMt(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_proj.weight", .{li})).?), op_n.out, t_use, n_kv * hd, hidden, k_o);
                    bf16MatmulMt(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.v_proj.weight", .{li})).?), op_n.out, t_use, n_kv * hd, hidden, v_o);
                    bf16MatmulMt(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.gate_proj.weight", .{li})).?), op_n.out, t_use, n_q, hidden, g_o);
                    const core = try ops.lfm3AttnCoreForward(fa, q_o, k_o, v_o, g_o, qn, kn, .{
                        .tokens = t_use,
                        .n_q = n_q,
                        .n_kv = n_kv,
                        .head_dim = hd,
                        .causal = true,
                        .window = if (kinds[li] == .sliding_attention) 256 else 0,
                        .rope_angles = if (kinds[li] == .sliding_attention) 64 else 32,
                        .rope_theta = if (kinds[li] == .sliding_attention) 10000.0 else 1e6,
                        .eps = eps,
                        .positions = pos,
                    });
                    attn_c = core.cache;
                    bf16MatmulMt(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.o_proj.weight", .{li})).?), core.out, t_use, hidden, hidden, op_o);
                },
            }
            const post_op_nw = try loadBf16TensorF32(fa, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.post_operator_norm.weight", .{li}));
            const post_op = try ops.rmsNormForward(fa, op_o, post_op_nw, t_use, hidden, eps);
            const h_mid = try fa.alloc(f32, t_use * hidden);
            for (0..t_use * hidden) |k| h_mid[k] = h[k] + post_op.out[k];

            const ffn_nw = try loadBf16TensorF32(fa, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.ffn_norm.weight", .{li}));
            const ffn_n = try ops.rmsNormForward(fa, h_mid, ffn_nw, t_use, hidden, eps);
            const w1_o = try fa.alloc(f32, t_use * inter);
            const w3_o = try fa.alloc(f32, t_use * inter);
            const w2_o = try fa.alloc(f32, t_use * hidden);
            bf16MatmulMt(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w1.weight", .{li})).?), ffn_n.out, t_use, inter, hidden, w1_o);
            bf16MatmulMt(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w3.weight", .{li})).?), ffn_n.out, t_use, inter, hidden, w3_o);
            const sw = try ops.swigluForward(fa, w1_o, w3_o);
            bf16MatmulMt(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w2.weight", .{li})).?), sw.out, t_use, hidden, inter, w2_o);
            const post_ffn_nw = try loadBf16TensorF32(fa, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.post_ffn_norm.weight", .{li}));
            const post_ffn = try ops.rmsNormForward(fa, w2_o, post_ffn_nw, t_use, hidden, eps);
            const h_next = try fa.alloc(f32, t_use * hidden);
            for (0..t_use * hidden) |k| h_next[k] = h_mid[k] + post_ffn.out[k];
            saved[li] = .{
                .op_n_cache = op_n.cache,
                .post_op_cache = post_op.cache,
                .ffn_n_cache = ffn_n.cache,
                .post_ffn_cache = post_ffn.cache,
                .swiglu_cache = sw.cache,
                .conv_cache = conv_c,
                .attn_cache = attn_c,
            };
            h = h_next;
        }

        const fn_res = try ops.rmsNormForward(fa, h, embed_norm, t_use, hidden, eps);
        const logits_all = try fa.alloc(f32, t_use * vocab);
        bf16MatmulMt(embed_raw, fn_res.out, t_use, vocab, hidden, logits_all);

        const probs = try fa.alloc(f64, vocab);
        const signs = try fa.alloc(f64, vocab);
        const v_all = try fa.alloc(f32, t_use * vocab);
        const d_en = try fa.alloc(f32, t_use * hidden);
        const d_sw = try fa.alloc(f32, t_use * inter);
        const d_ffn_n = try fa.alloc(f32, t_use * hidden);
        const d_op_n = try fa.alloc(f32, t_use * hidden);
        const embed_f32_opt: ?[]f32 = if (builtin.os.tag == .macos) try fa.alloc(f32, vocab * hidden) else null;
        if (embed_f32_opt) |ef| decodeBf16RawToF32(embed_raw, ef);

        for (0..n_draws) |di| {
            for (0..t_use) |t| {
                const lr = logits_all[t * vocab ..][0..vocab];
                var mx: f64 = -std.math.inf(f64);
                for (lr) |lv| mx = @max(mx, @as(f64, lv));
                var se: f64 = 0.0;
                for (lr, 0..) |lv, vi| {
                    const e = @exp(@as(f64, lv) - mx);
                    probs[vi] = e;
                    se += e;
                }
                const inv_s = 1.0 / se;
                for (0..vocab) |vi| {
                    probs[vi] *= inv_s;
                    signs[vi] = hess.sampleRademacherSign(0x4B464371 ^ (@as(u64, wi) << 16) ^ @as(u64, t), @intCast(di), vi);
                }
                centerSoftmaxFisherDraw(probs, signs, v_all[t * vocab ..][0..vocab]);
            }
            if (embed_f32_opt) |ef| {
                f32GemmBackwardXAccel(ef, v_all, t_use, vocab, hidden, d_en, false);
            } else {
                for (0..t_use) |t| {
                    bf16MatmulTransposeAccum(embed_raw, v_all[t * vocab ..][0..vocab], vocab, hidden, d_en[t * hidden ..][0..hidden]);
                }
            }
            var en_bw = try ops.rmsNormBackward(fa, &fn_res.cache, d_en);
            var d_h = en_bw.grad_x;
            _ = &en_bw;

            var li: usize = 24;
            while (li > 0) {
                li -= 1;
                const sl = &saved[li];
                const pf_bw = try ops.rmsNormBackward(fa, &sl.post_ffn_cache, d_h);
                accumDiagSq(out.layers[li].w2, pf_bw.grad_x, t_use, hidden);
                const w2_raw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w2.weight", .{li})).?);
                bf16MatmulNoTransAccum(w2_raw, pf_bw.grad_x, t_use, hidden, inter, d_sw, false);
                const sw_bw = try ops.swigluBackward(fa, &sl.swiglu_cache, d_sw);
                accumDiagSq(out.layers[li].w1, sw_bw.grad_gate, t_use, inter);
                accumDiagSq(out.layers[li].w3, sw_bw.grad_up, t_use, inter);
                const w1_raw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w1.weight", .{li})).?);
                const w3_raw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w3.weight", .{li})).?);
                bf16MatmulNoTransAccum(w1_raw, sw_bw.grad_gate, t_use, inter, hidden, d_ffn_n, false);
                bf16MatmulNoTransAccum(w3_raw, sw_bw.grad_up, t_use, inter, hidden, d_ffn_n, true);
                const fn_bw = try ops.rmsNormBackward(fa, &sl.ffn_n_cache, d_ffn_n);
                for (0..t_use * hidden) |k| d_h[k] += fn_bw.grad_x[k];

                const po_bw = try ops.rmsNormBackward(fa, &sl.post_op_cache, d_h);
                switch (kinds[li]) {
                    .conv => {
                        accumDiagSq(out.layers[li].out_proj.?, po_bw.grad_x, t_use, hidden);
                        const ow = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.out_proj.weight", .{li})).?);
                        const d_cv = try fa.alloc(f32, t_use * hidden);
                        bf16MatmulNoTransAccum(ow, po_bw.grad_x, t_use, hidden, hidden, d_cv, false);
                        const cv_bw = try ops.shortConvBackward(fa, &sl.conv_cache.?, d_cv, null);
                        accumDiagSq(out.layers[li].in_proj.?, cv_bw.grad_bcx, t_use, 3 * hidden);
                        const iw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.in_proj.weight", .{li})).?);
                        bf16MatmulNoTransAccum(iw, cv_bw.grad_bcx, t_use, 3 * hidden, hidden, d_op_n, false);
                    },
                    .full_attention, .sliding_attention => {
                        accumDiagSq(out.layers[li].o_proj.?, po_bw.grad_x, t_use, hidden);
                        const ow = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.o_proj.weight", .{li})).?);
                        const d_core = try fa.alloc(f32, t_use * hidden);
                        bf16MatmulNoTransAccum(ow, po_bw.grad_x, t_use, hidden, hidden, d_core, false);
                        const at_bw = try ops.lfm3AttnCoreBackward(fa, &sl.attn_cache.?, d_core);
                        accumDiagSq(out.layers[li].q_proj.?, at_bw.grad_q_raw, t_use, hidden);
                        accumDiagSq(out.layers[li].k_proj.?, at_bw.grad_k_raw, t_use, n_kv * hd);
                        accumDiagSq(out.layers[li].v_proj.?, at_bw.grad_v, t_use, n_kv * hd);
                        bf16MatmulNoTransAccum(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.q_proj.weight", .{li})).?), at_bw.grad_q_raw, t_use, hidden, hidden, d_op_n, false);
                        bf16MatmulNoTransAccum(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_proj.weight", .{li})).?), at_bw.grad_k_raw, t_use, n_kv * hd, hidden, d_op_n, true);
                        bf16MatmulNoTransAccum(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.v_proj.weight", .{li})).?), at_bw.grad_v, t_use, n_kv * hd, hidden, d_op_n, true);
                        if (at_bw.grad_gate) |gg| {
                            bf16MatmulNoTransAccum(sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.gate_proj.weight", .{li})).?), gg, t_use, n_q, hidden, d_op_n, true);
                        }
                    },
                }
                const on_bw = try ops.rmsNormBackward(fa, &sl.op_n_cache, d_op_n);
                for (0..t_use * hidden) |k| d_h[k] += on_bw.grad_x[k];
            }
            total_tok_draws += t_use;
        }
    }

    const inv_norm: f64 = 1.0 / @as(f64, @floatFromInt(total_tok_draws));
    for (&out.layers) |*lf| {
        if (lf.in_proj) |p| for (p) |*v| {
            v.* *= inv_norm;
        };
        if (lf.out_proj) |p| for (p) |*v| {
            v.* *= inv_norm;
        };
        if (lf.q_proj) |p| for (p) |*v| {
            v.* *= inv_norm;
        };
        if (lf.k_proj) |p| for (p) |*v| {
            v.* *= inv_norm;
        };
        if (lf.v_proj) |p| for (p) |*v| {
            v.* *= inv_norm;
        };
        if (lf.o_proj) |p| for (p) |*v| {
            v.* *= inv_norm;
        };
        for (lf.w1) |*v| v.* *= inv_norm;
        for (lf.w3) |*v| v.* *= inv_norm;
        for (lf.w2) |*v| v.* *= inv_norm;
    }
    return out;
}

/// Computes exact layer-local 2-draw Rademacher MC output Fisher curvature
/// `H_out_diag[hidden]` at `L23.w2` by pulling centered softmax KL draws
/// (`E[v v^T] = diag(p) - p p^T`) back through `lm_head`, `embed_norm`, residual
/// identity, and `L23.post_ffn_norm`.
fn computeLfm3L23W2LocalFisher2Draw(
    alloc: std.mem.Allocator,
    embed_raw: []const u8,
    embed_norm: []const f32,
    post_ffn_nw: []const f32,
    h_pre_norm_bf16: []const f32,
    w2_out_bf16: []const f32,
    n_tokens: usize,
    hidden: usize,
    vocab: usize,
    eps: f32,
) !hess.OutputFisher {
    var fisher = try hess.OutputFisher.init(alloc, hidden, 0);
    errdefer fisher.deinit(alloc);
    var fn_res = try ops.rmsNormForward(alloc, h_pre_norm_bf16, embed_norm, n_tokens, hidden, eps);
    defer fn_res.deinit();

    const g0_mat = try alloc.alloc(f32, n_tokens * hidden);
    defer alloc.free(g0_mat);
    const g1_mat = try alloc.alloc(f32, n_tokens * hidden);
    defer alloc.free(g1_mat);
    const g_lm = try alloc.alloc(f32, hidden);
    defer alloc.free(g_lm);
    const g_h24 = try alloc.alloc(f32, hidden);
    defer alloc.free(g_h24);
    const logits = try alloc.alloc(f32, vocab);
    defer alloc.free(logits);
    const probs = try alloc.alloc(f64, vocab);
    defer alloc.free(probs);
    const signs0 = try alloc.alloc(f64, vocab);
    defer alloc.free(signs0);
    const signs1 = try alloc.alloc(f64, vocab);
    defer alloc.free(signs1);
    const gp0 = try alloc.alloc(f32, vocab);
    defer alloc.free(gp0);
    const gp1 = try alloc.alloc(f32, vocab);
    defer alloc.free(gp1);

    for (0..n_tokens) |t| {
        bf16MatmulMt(embed_raw, fn_res.out[t * hidden ..][0..hidden], 1, vocab, hidden, logits);
        var mx: f64 = -std.math.inf(f64);
        for (logits) |lv| mx = @max(mx, @as(f64, lv));
        var s: f64 = 0.0;
        for (logits, 0..) |lv, vi| {
            const e = @exp(@as(f64, lv) - mx);
            probs[vi] = e;
            s += e;
        }
        const inv_s: f64 = 1.0 / s;
        for (0..vocab) |vi| {
            probs[vi] *= inv_s;
            signs0[vi] = hess.sampleRademacherSign(0x4B464337 ^ @as(u64, t), 0, vi);
            signs1[vi] = hess.sampleRademacherSign(0x4B464337 ^ @as(u64, t), 1, vi);
        }
        centerSoftmaxFisherDraw(probs, signs0, gp0);
        centerSoftmaxFisherDraw(probs, signs1, gp1);

        const h_row = h_pre_norm_bf16[t * hidden ..][0..hidden];
        const w2_row = w2_out_bf16[t * hidden ..][0..hidden];
        bf16MatmulTransposeAccum(embed_raw, gp0, vocab, hidden, g_lm);
        rmsNormBackwardVec(h_row, embed_norm, g_lm, eps, g_h24);
        rmsNormBackwardVec(w2_row, post_ffn_nw, g_h24, eps, g0_mat[t * hidden ..][0..hidden]);

        bf16MatmulTransposeAccum(embed_raw, gp1, vocab, hidden, g_lm);
        rmsNormBackwardVec(h_row, embed_norm, g_lm, eps, g_h24);
        rmsNormBackwardVec(w2_row, post_ffn_nw, g_h24, eps, g1_mat[t * hidden ..][0..hidden]);
    }
    try fisher.accumulate2Draw(g0_mat, g1_mat, n_tokens);
    return fisher;
}

/// Zero-byte frozen-code full-vocab KL calibration for `embed_norm` and last-layer
/// `w2` `row_scale` multiplier (exact `post_ffn_norm` + `embed_norm` + BF16 `lm_head` backward;
/// `0` bytes added to `HI2BLOB7`, packed trellis codes 100% untouched).
fn calibrateLfm3OutputNormAndLastScaleKl(
    alloc: std.mem.Allocator,
    embed_raw: []const u8,
    base_embed_norm: []const f32,
    post_ffn_nw: []const f32,
    h_bf16_tr: []const f32,
    pre_ffn_res_tr: []const f32,
    w2_out_tr: []const f32,
    n_kl: usize,
    hidden: usize,
    vocab: usize,
    eps: f32,
    steps: u32,
    l2_reg: f64,
    embed_norm_out: []f32,
    w2_mult_out: []f32,
) !struct { init_kl: f64, final_kl: f64, init_val_kl: f64, best_val_kl: f64, best_step: u32 } {
    @memcpy(embed_norm_out, base_embed_norm);
    @memset(w2_mult_out, 1.0);
    if (steps == 0 or n_kl == 0) return .{ .init_kl = 0.0, .final_kl = 0.0, .init_val_kl = 0.0, .best_val_kl = 0.0, .best_step = 0 };

    const n_val: usize = if (n_kl >= 5) @max(@as(usize, 1), n_kl / 5) else 0;
    const n_tr: usize = n_kl - n_val;
    const inv_tr: f64 = 1.0 / @as(f64, @floatFromInt(n_tr));
    const inv_val: f64 = if (n_val > 0) 1.0 / @as(f64, @floatFromInt(n_val)) else inv_tr;

    const best_en = try alloc.dupe(f32, base_embed_norm);
    defer alloc.free(best_en);
    const best_wm = try alloc.alloc(f32, hidden);
    defer alloc.free(best_wm);
    @memset(best_wm, 1.0);

    // Precompute BF16 teacher probabilities on train slice only.
    var fn_t = try ops.rmsNormForward(alloc, h_bf16_tr, base_embed_norm, n_kl, hidden, eps);
    defer fn_t.deinit();
    const p_t = try alloc.alloc([]f32, n_kl);
    defer {
        for (p_t) |row| alloc.free(row);
        alloc.free(p_t);
    }
    const t_lse = try alloc.alloc(f64, n_kl);
    defer alloc.free(t_lse);
    const t_logits = try alloc.alloc(f32, vocab);
    defer alloc.free(t_logits);
    for (0..n_kl) |t| {
        p_t[t] = try alloc.alloc(f32, vocab);
        bf16MatmulMt(embed_raw, fn_t.out[t * hidden ..][0..hidden], 1, vocab, hidden, t_logits);
        var mx: f64 = -std.math.inf(f64);
        for (t_logits) |lv| mx = @max(mx, @as(f64, lv));
        var s: f64 = 0.0;
        for (t_logits, 0..) |lv, vi| {
            const e = @exp(@as(f64, lv) - mx);
            p_t[t][vi] = @floatCast(e);
            s += e;
        }
        const inv_s: f64 = 1.0 / s;
        for (p_t[t]) |*pv| pv.* = @floatCast(@as(f64, pv.*) * inv_s);
        t_lse[t] = mx + @log(s);
    }

    const g_en = try alloc.alloc(f64, hidden);
    defer alloc.free(g_en);
    const m_en = try alloc.alloc(f64, hidden);
    defer alloc.free(m_en);
    const v_en = try alloc.alloc(f64, hidden);
    defer alloc.free(v_en);
    @memset(m_en, 0.0);
    @memset(v_en, 0.0);

    const g_wm = try alloc.alloc(f64, hidden);
    defer alloc.free(g_wm);
    const m_wm = try alloc.alloc(f64, hidden);
    defer alloc.free(m_wm);
    const v_wm = try alloc.alloc(f64, hidden);
    defer alloc.free(v_wm);
    @memset(m_wm, 0.0);
    @memset(v_wm, 0.0);

    const w2_s = try alloc.alloc(f32, n_kl * hidden);
    defer alloc.free(w2_s);
    const h_s = try alloc.alloc(f32, n_kl * hidden);
    defer alloc.free(h_s);
    const logits = try alloc.alloc(f32, vocab);
    defer alloc.free(logits);
    const dlogits = try alloc.alloc(f32, vocab);
    defer alloc.free(dlogits);
    const d_en_out = try alloc.alloc(f32, hidden);
    defer alloc.free(d_en_out);
    const d_h = try alloc.alloc(f64, hidden);
    defer alloc.free(d_h);
    const d_pf = try alloc.alloc(f64, hidden);
    defer alloc.free(d_pf);

    const hd_f: f64 = @floatFromInt(hidden);
    const lr: f64 = 5e-3;
    const b1: f64 = 0.9;
    const b2: f64 = 0.999;
    const aeps: f64 = 1e-8;
    var init_kl: f64 = 0.0;
    var final_kl: f64 = 0.0;
    var init_val_kl: f64 = 0.0;
    var best_val_kl: f64 = std.math.inf(f64);
    var best_step: u32 = 0;
    var stale: u32 = 0;

    for (0..@as(usize, steps) + 1) |step| {
        @memset(g_en, 0.0);
        @memset(g_wm, 0.0);
        for (0..n_kl) |t| {
            for (0..hidden) |r| w2_s[t * hidden + r] = w2_out_tr[t * hidden + r] * w2_mult_out[r];
        }
        var pf_res = try ops.rmsNormForward(alloc, w2_s, post_ffn_nw, n_kl, hidden, eps);
        defer pf_res.deinit();
        for (0..n_kl * hidden) |k| h_s[k] = pre_ffn_res_tr[k] + pf_res.out[k];
        var en_res = try ops.rmsNormForward(alloc, h_s, embed_norm_out, n_kl, hidden, eps);
        defer en_res.deinit();

        var tr_kl_sum: f64 = 0.0;
        var val_kl_sum: f64 = 0.0;
        for (0..n_kl) |t| {
            const is_val = (t >= n_tr);
            bf16MatmulMt(embed_raw, en_res.out[t * hidden ..][0..hidden], 1, vocab, hidden, logits);
            var mx: f64 = -std.math.inf(f64);
            for (logits) |lv| mx = @max(mx, @as(f64, lv));
            var s: f64 = 0.0;
            for (logits) |lv| s += @exp(@as(f64, lv) - mx);
            const s_lse = mx + @log(s);
            const pt_row = p_t[t];
            var kl_t: f64 = 0.0;
            for (0..vocab) |vi| {
                const pt_v: f64 = pt_row[vi];
                const lq = @as(f64, logits[vi]) - s_lse;
                const ps_v = @exp(lq);
                if (pt_v > 1e-12) kl_t += pt_v * (@log(pt_v) - lq);
                dlogits[vi] = @floatCast((ps_v - pt_v) * inv_tr);
            }
            if (is_val) {
                val_kl_sum += kl_t;
                continue;
            }
            tr_kl_sum += kl_t;
            if (step == steps) continue;

            bf16MatmulTransposeAccum(embed_raw, dlogits, vocab, hidden, d_en_out);
            // Backward through embed_norm (RMSNorm).
            const h_row = h_s[t * hidden ..][0..hidden];
            var ss_h: f64 = 0.0;
            for (h_row) |v| ss_h += @as(f64, v) * @as(f64, v);
            const inv_rms_h = 1.0 / @sqrt(ss_h / hd_f + @as(f64, eps));
            var dot_h: f64 = 0.0;
            for (0..hidden) |c| {
                const xnh = @as(f64, h_row[c]) * inv_rms_h;
                g_en[c] += @as(f64, d_en_out[c]) * xnh;
                const dg = @as(f64, d_en_out[c]) * @as(f64, embed_norm_out[c]);
                dot_h += dg * xnh;
            }
            const coeff_h = dot_h / hd_f;
            for (0..hidden) |c| {
                const xnh = @as(f64, h_row[c]) * inv_rms_h;
                const dg = @as(f64, d_en_out[c]) * @as(f64, embed_norm_out[c]);
                d_h[c] = (dg - xnh * coeff_h) * inv_rms_h;
            }
            // Backward through post_ffn_norm into w2_mult_out (existing w2 row_scale).
            const w_row = w2_s[t * hidden ..][0..hidden];
            var ss_w: f64 = 0.0;
            for (w_row) |v| ss_w += @as(f64, v) * @as(f64, v);
            const inv_rms_w = 1.0 / @sqrt(ss_w / hd_f + @as(f64, eps));
            var dot_w: f64 = 0.0;
            for (0..hidden) |c| {
                const xnw = @as(f64, w_row[c]) * inv_rms_w;
                const dg = d_h[c] * @as(f64, post_ffn_nw[c]);
                dot_w += dg * xnw;
            }
            const coeff_w = dot_w / hd_f;
            for (0..hidden) |c| {
                const xnw = @as(f64, w_row[c]) * inv_rms_w;
                const dg = d_h[c] * @as(f64, post_ffn_nw[c]);
                d_pf[c] = (dg - xnw * coeff_w) * inv_rms_w;
                g_wm[c] += d_pf[c] * @as(f64, w2_out_tr[t * hidden + c]);
            }
        }
        const mean_tr_kl = tr_kl_sum * inv_tr;
        const mean_val_kl = if (n_val > 0) val_kl_sum * inv_val else mean_tr_kl;
        if (step == 0) {
            init_kl = mean_tr_kl;
            init_val_kl = mean_val_kl;
            best_val_kl = mean_val_kl;
            best_step = 0;
        } else if (mean_val_kl < best_val_kl - 1e-6) {
            best_val_kl = mean_val_kl;
            best_step = @intCast(step);
            stale = 0;
            @memcpy(best_en, embed_norm_out);
            @memcpy(best_wm, w2_mult_out);
        } else {
            stale += 1;
        }
        final_kl = mean_tr_kl;
        if (step == steps or stale >= 6) break;

        // L2 trust-region regularization around PTQ init (`embed_norm`, `w2_mult=1.0`).
        if (l2_reg > 0.0) {
            for (0..hidden) |c| {
                const bn = base_embed_norm[c];
                const denom = @max(@as(f64, bn) * @as(f64, bn), 1e-12);
                g_en[c] += l2_reg * (@as(f64, embed_norm_out[c]) - @as(f64, bn)) / denom;
                g_wm[c] += l2_reg * (@as(f64, w2_mult_out[c]) - 1.0);
            }
        }

        const sf1: f64 = @floatFromInt(step + 1);
        const bc1 = 1.0 - std.math.pow(f64, b1, sf1);
        const bc2 = 1.0 - std.math.pow(f64, b2, sf1);
        for (0..hidden) |c| {
            m_en[c] = b1 * m_en[c] + (1.0 - b1) * g_en[c];
            v_en[c] = b2 * v_en[c] + (1.0 - b2) * g_en[c] * g_en[c];
            const ue = lr * (m_en[c] / bc1) / (@sqrt(v_en[c] / bc2) + aeps);
            const lo = @min(base_embed_norm[c] * 0.5, base_embed_norm[c] * 2.0);
            const hi = @max(base_embed_norm[c] * 0.5, base_embed_norm[c] * 2.0);
            embed_norm_out[c] = @floatCast(std.math.clamp(@as(f64, embed_norm_out[c]) - ue, @as(f64, lo), @as(f64, hi)));

            m_wm[c] = b1 * m_wm[c] + (1.0 - b1) * g_wm[c];
            v_wm[c] = b2 * v_wm[c] + (1.0 - b2) * g_wm[c] * g_wm[c];
            const uw = lr * (m_wm[c] / bc1) / (@sqrt(v_wm[c] / bc2) + aeps);
            w2_mult_out[c] = @floatCast(std.math.clamp(@as(f64, w2_mult_out[c]) - uw, 0.5, 2.0));
        }
    }
    @memcpy(embed_norm_out, best_en);
    @memcpy(w2_mult_out, best_wm);
    return .{ .init_kl = init_kl, .final_kl = final_kl, .init_val_kl = init_val_kl, .best_val_kl = best_val_kl, .best_step = best_step };
}

const ArmLayerWeights = struct {
    // Conv layers populate in_proj/out_proj; attn layers populate q/k/v/o.
    in_proj: ?[]f32 = null,
    out_proj: ?[]f32 = null,
    q_proj: ?[]f32 = null,
    k_proj: ?[]f32 = null,
    v_proj: ?[]f32 = null,
    o_proj: ?[]f32 = null,
    w1: ?[]f32 = null,
    w3: ?[]f32 = null,
    w2: ?[]f32 = null,

    fn deinit(self: *ArmLayerWeights, alloc: std.mem.Allocator) void {
        if (self.in_proj) |p| alloc.free(p);
        if (self.out_proj) |p| alloc.free(p);
        if (self.q_proj) |p| alloc.free(p);
        if (self.k_proj) |p| alloc.free(p);
        if (self.v_proj) |p| alloc.free(p);
        if (self.o_proj) |p| alloc.free(p);
        if (self.w1) |p| alloc.free(p);
        if (self.w3) |p| alloc.free(p);
        if (self.w2) |p| alloc.free(p);
    }
};

fn runLfm3SingleSeqLogits(
    alloc: std.mem.Allocator,
    sf: *const sfp.SafetensorsFile,
    embed_raw: []const u8,
    embed_norm: []const f32,
    kinds: [24]LayerKind,
    arm_lw: ?[]const ArmLayerWeights,
    w2_last_mult: ?[]const f32,
    token_ids: []const u32,
    logits_out: []f32,
) !void {
    const hidden: usize = 2048;
    const inter: usize = 7680;
    const n_q: usize = 16;
    const n_kv: usize = 4;
    const hd: usize = 128;
    const eps: f32 = 1e-5;
    const T = token_ids.len;
    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    var h = try a.alloc(f32, T * hidden);
    var h_next = try a.alloc(f32, T * hidden);
    for (token_ids, 0..) |id, t| {
        for (0..hidden) |c| h[t * hidden + c] = bf16ToF32(embed_raw, @as(usize, id) * hidden + c);
    }
    const pos = try a.alloc(u32, T);
    for (0..T) |t| pos[t] = @intCast(t);
    var nbuf: [160]u8 = undefined;
    for (0..24) |li| {
        const op_nw = try loadBf16TensorF32(a, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.operator_norm.weight", .{li}));
        const op_n = try ops.rmsNormForward(a, h, op_nw, T, hidden, eps);
        const op_out = try a.alloc(f32, T * hidden);
        switch (kinds[li]) {
            .conv => {
                const cw = try loadBf16TensorF32(a, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.conv.weight", .{li}));
                const in_o = try a.alloc(f32, T * 3 * hidden);
                if (arm_lw) |lw| {
                    f32MatmulMt(lw[li].in_proj.?, op_n.out, T, 3 * hidden, hidden, in_o);
                } else {
                    const iw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.in_proj.weight", .{li})).?);
                    bf16MatmulMt(iw, op_n.out, T, 3 * hidden, hidden, in_o);
                }
                const conv = try ops.shortConvForward(a, in_o, cw, .{ .tokens = T, .hidden = hidden, .ksize = 7 });
                if (arm_lw) |lw| {
                    f32MatmulMt(lw[li].out_proj.?, conv.out, T, hidden, hidden, op_out);
                } else {
                    const ow = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.out_proj.weight", .{li})).?);
                    bf16MatmulMt(ow, conv.out, T, hidden, hidden, op_out);
                }
            },
            .full_attention, .sliding_attention => {
                const qn = try loadBf16TensorF32(a, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.q_norm.weight", .{li}));
                const kn = try loadBf16TensorF32(a, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_norm.weight", .{li}));
                const q_o = try a.alloc(f32, T * hidden);
                const k_o = try a.alloc(f32, T * n_kv * hd);
                const v_o = try a.alloc(f32, T * n_kv * hd);
                const g_o = try a.alloc(f32, T * n_q);
                if (arm_lw) |lw| {
                    f32MatmulMt(lw[li].q_proj.?, op_n.out, T, hidden, hidden, q_o);
                    f32MatmulMt(lw[li].k_proj.?, op_n.out, T, n_kv * hd, hidden, k_o);
                    f32MatmulMt(lw[li].v_proj.?, op_n.out, T, n_kv * hd, hidden, v_o);
                } else {
                    const qw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.q_proj.weight", .{li})).?);
                    const kw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_proj.weight", .{li})).?);
                    const vw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.v_proj.weight", .{li})).?);
                    bf16MatmulMt(qw, op_n.out, T, hidden, hidden, q_o);
                    bf16MatmulMt(kw, op_n.out, T, n_kv * hd, hidden, k_o);
                    bf16MatmulMt(vw, op_n.out, T, n_kv * hd, hidden, v_o);
                }
                const gw = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.gate_proj.weight", .{li})).?);
                bf16MatmulMt(gw, op_n.out, T, n_q, hidden, g_o);
                const core = try ops.lfm3AttnCoreForward(a, q_o, k_o, v_o, g_o, qn, kn, .{
                    .tokens = T,
                    .n_q = n_q,
                    .n_kv = n_kv,
                    .head_dim = hd,
                    .causal = true,
                    .window = if (kinds[li] == .sliding_attention) 256 else 0,
                    .rope_angles = if (kinds[li] == .sliding_attention) 64 else 32,
                    .rope_theta = if (kinds[li] == .sliding_attention) 10000.0 else 1e6,
                    .eps = eps,
                    .positions = pos,
                });
                if (arm_lw) |lw| {
                    f32MatmulMt(lw[li].o_proj.?, core.out, T, hidden, hidden, op_out);
                } else {
                    const ow = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.o_proj.weight", .{li})).?);
                    bf16MatmulMt(ow, core.out, T, hidden, hidden, op_out);
                }
            },
        }
        const post_op_nw = try loadBf16TensorF32(a, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.post_operator_norm.weight", .{li}));
        const post_op = try ops.rmsNormForward(a, op_out, post_op_nw, T, hidden, eps);
        for (0..T * hidden) |k| h_next[k] = h[k] + post_op.out[k];
        const ffn_nw = try loadBf16TensorF32(a, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.ffn_norm.weight", .{li}));
        const ffn_n = try ops.rmsNormForward(a, h_next, ffn_nw, T, hidden, eps);
        const w1_o = try a.alloc(f32, T * inter);
        const w3_o = try a.alloc(f32, T * inter);
        const w2_o = try a.alloc(f32, T * hidden);
        if (arm_lw) |lw| {
            f32MatmulMt(lw[li].w1.?, ffn_n.out, T, inter, hidden, w1_o);
            f32MatmulMt(lw[li].w3.?, ffn_n.out, T, inter, hidden, w3_o);
        } else {
            const w1w = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w1.weight", .{li})).?);
            const w3w = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w3.weight", .{li})).?);
            bf16MatmulMt(w1w, ffn_n.out, T, inter, hidden, w1_o);
            bf16MatmulMt(w3w, ffn_n.out, T, inter, hidden, w3_o);
        }
        const sw = try ops.swigluForward(a, w1_o, w3_o);
        if (arm_lw) |lw| {
            f32MatmulMt(lw[li].w2.?, sw.out, T, hidden, inter, w2_o);
            if (li == 23) {
                if (w2_last_mult) |wm| {
                    for (0..T) |t| for (0..hidden) |r| {
                        w2_o[t * hidden + r] *= wm[r];
                    };
                }
            }
        } else {
            const w2w = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w2.weight", .{li})).?);
            bf16MatmulMt(w2w, sw.out, T, hidden, inter, w2_o);
        }
        const post_ffn_nw = try loadBf16TensorF32(a, sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.post_ffn_norm.weight", .{li}));
        const post_ffn = try ops.rmsNormForward(a, w2_o, post_ffn_nw, T, hidden, eps);
        for (0..T * hidden) |k| h_next[k] += post_ffn.out[k];
        const tmp = h;
        h = h_next;
        h_next = tmp;
    }
    const last_h = h[(T - 1) * hidden ..][0..hidden];
    const fn_res = try ops.rmsNormForward(a, last_h, embed_norm, 1, hidden, eps);
    bf16MatmulMt(embed_raw, fn_res.out, 1, 128000, hidden, logits_out);
}

fn runE2eCompare(alloc: std.mem.Allocator, io: std.Io, cfg: Config) !void {
    const tok = try tok_mod.BpeTokenizer.loadFromFile(alloc, cfg.tok_path);
    var tok_mut = tok;
    defer tok_mut.deinit();
    var splits = try loadStratifiedRealSplits(alloc, io, cfg.corpus_path, &tok_mut, cfg.train_windows, cfg.eval_windows, cfg.seq_len);
    defer splits.deinit(alloc);

    const model_path = try std.fs.path.join(alloc, &.{ cfg.model_dir, "model.safetensors" });
    defer alloc.free(model_path);
    var sf = try sfp.SafetensorsFile.open(alloc, io, model_path);
    defer sf.deinit();
    const embed_raw = sf.data(sf.get("model.embed_tokens.weight").?);
    const embed_norm = try loadBf16TensorF32(alloc, &sf, "model.embedding_norm.weight");
    defer alloc.free(embed_norm);
    const kinds = lfm3LayerKinds();

    const hidden: usize = 2048;
    const inter: usize = 7680;
    const n_q: usize = 16;
    const n_kv: usize = 4;
    const hd: usize = 128;
    const eps: f32 = 1e-5;
    const n_tr = splits.train_windows.len;
    const n_ev = splits.eval_windows.len;
    const T = cfg.seq_len;
    const n_tr_tok = n_tr * T;
    const n_ev_tok = n_ev * T;

    const Arm = enum { bf16, v62_ptq, v7_base_ptq, v7_kfc_fisher };
    const arms = [_]Arm{ .bf16, .v62_ptq, .v7_base_ptq, .v7_kfc_fisher };
    var h_tr: [arms.len][]f32 = undefined;
    var h_ev: [arms.len][]f32 = undefined;
    for (0..arms.len) |ai| {
        h_tr[ai] = try alloc.alloc(f32, n_tr_tok * hidden);
        h_ev[ai] = try alloc.alloc(f32, n_ev_tok * hidden);
        for (splits.train_windows, 0..) |win, wi| {
            for (win, 0..) |id, t| {
                for (0..hidden) |c| h_tr[ai][(wi * T + t) * hidden + c] = bf16ToF32(embed_raw, @as(usize, id) * hidden + c);
            }
        }
        for (splits.eval_windows, 0..) |win, wi| {
            for (win, 0..) |id, t| {
                for (0..hidden) |c| h_ev[ai][(wi * T + t) * hidden + c] = bf16ToF32(embed_raw, @as(usize, id) * hidden + c);
            }
        }
    }
    defer for (0..arms.len) |ai| {
        alloc.free(h_tr[ai]);
        alloc.free(h_ev[ai]);
    };

    const n_fisher = @min(n_tr_tok, cfg.kfc_fisher_tokens);

    const store_weights = (cfg.gen_prompts > 0);
    var saved_lw: [3][24]ArmLayerWeights = undefined;
    for (0..3) |si| for (0..24) |li| {
        saved_lw[si][li] = .{};
    };
    defer if (store_weights) {
        for (0..3) |si| for (0..24) |li| saved_lw[si][li].deinit(alloc);
    };

    var v62_bits: f64 = 0.0;
    var v7_base_bits: f64 = 0.0;
    var v7_kfc_bits: f64 = 0.0;
    var total_elems: f64 = 0.0;
    var dead_col_total: usize = 0;
    var dead_row_total: usize = 0;
    var nbuf: [160]u8 = undefined;

    const v62_cid = try v62BaselineCidFor(cfg.e2e_cid);
    const v62_spec = try v6.codeSpec(v62_cid);
    const v7_spec = try v7.codeSpecV7(cfg.e2e_cid);
    const metal_msl: ?[:0]u8 = if (builtin.os.tag == .macos) resolveGenericMetalMslPath(alloc, io) else null;
    defer if (metal_msl) |p| alloc.free(p);
    var metal_ctx_val: MetalV7Ctx = .{ .msl_path = if (metal_msl) |p| p else "" };
    const metal_ctx_ptr: ?*MetalV7Ctx = if (metal_msl != null) &metal_ctx_val else null;
    if (metal_msl) |p| {
        std.debug.print("[METAL] enabled generic MSL={s} (v6.2 B=128 GPU; v7 B=128 weighted GPU when --v7-beam 128)\n", .{p});
    }
    if (cfg.e2e_cid == v7.V7_DRAFT_U2_CODE_ID) {
        std.debug.print(
            "[WARNING] cid=43 (v7_draft_u2) is strictly a draft/head lm_head codec, NOT a transformer body codec; use cid=33 (u24_tri_k2p25) for 2.25 bpw body weights.\n",
            .{},
        );
    }
    std.debug.print(
        "\n=== STAGE 3: FULL 24-LAYER LFM3-1.7B 6-PILLAR E2E (v6.2 cid={d} {s} vs v7 cid={d} {s}, damp={d}, B={d}, it={d}, auto_smooth={}, H_in=blk128, H_out=all_layer_revmode, dead_thr={e:.1}, kl_steps={d}) ===\n",
        .{ v62_cid, v62_spec.name, cfg.e2e_cid, v7_spec.name, cfg.v7_damp, cfg.v7_beam, cfg.v7_scale_iters, cfg.v7_auto_smooth, cfg.kfc_dead_thresh, cfg.kfc_kl_steps },
    );

    std.debug.print("[KFC] Computing all-layer reverse-mode centered softmax KL Fisher across 24 layers ({d} real train tok x 2 draws)...\n", .{n_fisher});
    var all_fisher = try computeLfm3AllLayerFisher(alloc, &sf, embed_raw, embed_norm, kinds, splits.train_windows, T, n_fisher, 2, hidden, inter, n_q, n_kv, hd, 128000, eps);
    defer all_fisher.deinit(alloc);

    const runProjAllArms = struct {
        fn go(
            al: std.mem.Allocator,
            sf_p: *const sfp.SafetensorsFile,
            tname: []const u8,
            rows_p: usize,
            cols_p: usize,
            x_tr_in: [arms.len][]const f32,
            x_ev_in: [arms.len][]const f32,
            y_tr_out: [arms.len][]f32,
            y_ev_out: [arms.len][]f32,
            n_tr_t: usize,
            n_ev_t: usize,
            c_cfg: Config,
            v62_cid_p: u8,
            metal_ctx_p: ?*MetalV7Ctx,
            h_out_diag_p: ?[]const f64,
            v62_b: *f64,
            v7b_b: *f64,
            v7k_b: *f64,
            tot_e: *f64,
            dead_c_tot: *usize,
            dead_r_tot: *usize,
            save_slots: ?[3]*?[]f32,
        ) !void {
            const raw_w = sf_p.data(sf_p.get(tname).?);
            bf16MatmulMt(raw_w, x_tr_in[0], n_tr_t, rows_p, cols_p, y_tr_out[0]);
            bf16MatmulMt(raw_w, x_ev_in[0], n_ev_t, rows_p, cols_p, y_ev_out[0]);

            const w_f32 = try loadBf16TensorF32(al, sf_p, tname);
            defer al.free(w_f32);

            // Use exact block-128 H_in = X_b^T X_b (`h_in_blocks`) across all projections
            // (matches `glimmer_eval.zig` H_out x H_in_blk128 and enables 8-launch parallel Metal LDLQ).
            const h_opt: ?[]f64 = null;
            const act_rms = try al.alloc(f64, cols_p);
            defer al.free(act_rms);
            const h_in_blocks_opt: ?[]f64 = if ((cols_p % 128) == 0)
                try accumHessianBlocksMt(al, x_tr_in[0], n_tr_t, cols_p, 128)
            else
                null;
            defer if (h_in_blocks_opt) |hb| al.free(hb);
            @memset(act_rms, 0.0);
            for (0..n_tr_t) |t| {
                const xr = x_tr_in[0][t * cols_p ..][0..cols_p];
                for (xr, 0..) |v, c| {
                    act_rms[c] += @as(f64, v) * @as(f64, v);
                }
            }
            for (act_rms) |*v| v.* = @sqrt(v.* / @as(f64, @floatFromInt(n_tr_t)));
            const dead_mask_c = try al.alloc(bool, cols_p);
            defer al.free(dead_mask_c);
            const n_dead_c = hess.detectDeadNeurons(act_rms, c_cfg.kfc_dead_thresh, dead_mask_c);
            dead_c_tot.* += n_dead_c;
            var n_dead_r: usize = 0;
            for (0..rows_p) |r| {
                var ss: f64 = 0.0;
                const wr = w_f32[r * cols_p ..][0..cols_p];
                for (wr) |v| ss += @as(f64, v) * @as(f64, v);
                if (@sqrt(ss / @as(f64, @floatFromInt(cols_p))) < c_cfg.kfc_dead_thresh) n_dead_r += 1;
            }
            dead_r_tot.* += n_dead_r;

            const x_max_kurt: f64 = if (c_cfg.v7_auto_smooth) channelKurtosisStats(x_tr_in[0], n_tr_t, cols_p).max_kurt else 0.0;
            const eff_alpha: f64 = if (c_cfg.v7_smooth_alpha > 0.0)
                c_cfg.v7_smooth_alpha
            else if (c_cfg.v7_auto_smooth and x_max_kurt >= v7q.EXTREME_ACT_KURT_THRESHOLD)
                v7q.AUTO_SMOOTH_ALPHA
            else
                0.0;
            const eff_k_out: u16 = if (c_cfg.v7_k_out > 0)
                c_cfg.v7_k_out
            else if (c_cfg.v7_auto_smooth and eff_alpha > 0.0)
                v7q.AUTO_STRIP_K_OUT
            else
                0;
            const aa_opt: ?[]f32 = if (eff_alpha > 0.0) try computeActAmax(al, x_tr_in[0], n_tr_t, cols_p) else null;
            defer if (aa_opt) |aa| al.free(aa);

            // Arm 1: actual v6.2 PTQ path on matched-bpw v6.2 codec (`hi2_v62.encodeMatrixBlkWith`).
            const v62_batch: ?v62.BatchEncoder = if (metal_ctx_p != null and v62.batchSupportsCodec(v62_cid_p))
                .{ .ctx = @ptrCast(metal_ctx_p.?), .encode_fn = metalUnweightedBatchEncode }
            else
                null;
            var enc62 = try v62.encodeMatrixBlkWith(al, v62_cid_p, rows_p, cols_p, w_f32, 0, v62_batch);
            defer enc62.deinit(al);
            v62_b.* += @floatFromInt(enc62.codes.len * 32 + enc62.row_scale.len * 32 + enc62.tile_code_id.len * 8);
            const dq62 = try decodeV62MatrixF32(al, v62_cid_p, rows_p, cols_p, enc62);
            f32MatmulMt(dq62, x_tr_in[1], n_tr_t, rows_p, cols_p, y_tr_out[1]);
            f32MatmulMt(dq62, x_ev_in[1], n_ev_t, rows_p, cols_p, y_ev_out[1]);
            if (save_slots) |ss| {
                ss[0].* = dq62;
            } else al.free(dq62);

            // Arm 2: v7_base_ptq (single-sided H_in Block-LDLQ + D[k] Viterbi + w_eff scale refine).
            const base_opts = v7q.QuantizeOptionsV7{
                .cid = c_cfg.e2e_cid,
                .rot_in = 128,
                .k_out = eff_k_out,
                .blk_k = c_cfg.v7_blk_k,
                .hessian = h_opt,
                .h_in_blocks = h_in_blocks_opt,
                .act_amax = aa_opt,
                .smooth_alpha = eff_alpha,
                .damp = c_cfg.v7_damp,
                .use_ldlq = (h_opt != null or h_in_blocks_opt != null),
                .hessian_weighted = (h_opt != null or h_in_blocks_opt != null),
                .beam_width = c_cfg.v7_beam,
                .scale_grid_init = (c_cfg.e2e_cid == v7.V7_W4NL_PERM_CODE_ID or c_cfg.e2e_cid == v6.PLAIN8_CODE_ID),
                .scale_iters = c_cfg.v7_scale_iters,
                .trellis_batch_fn = if (metal_ctx_p != null and c_cfg.v7_beam == 128 and metalSupportsV7Codec(c_cfg.e2e_cid))
                    metalWeightedBatchEncode
                else
                    null,
                .trellis_batch_ctx = if (metal_ctx_p != null and c_cfg.v7_beam == 128 and metalSupportsV7Codec(c_cfg.e2e_cid))
                    @ptrCast(metal_ctx_p.?)
                else
                    null,
            };
            var enc7b = try v7q.quantizeMatrixV7(al, base_opts, @intCast(rows_p), @intCast(cols_p), w_f32);
            defer enc7b.deinit(al);
            v7b_b.* += (try enc7b.effectiveBpw()) * @as(f64, @floatFromInt(rows_p * cols_p));
            tot_e.* += @floatFromInt(rows_p * cols_p);
            const dq7b_f64 = try v7q.dequantizeMatrixV7(al, enc7b);
            defer al.free(dq7b_f64);
            const dq7b = try al.alloc(f32, rows_p * cols_p);
            for (dq7b_f64, 0..) |v, idx| dq7b[idx] = @floatCast(v);
            f32MatmulMt(dq7b, x_tr_in[2], n_tr_t, rows_p, cols_p, y_tr_out[2]);
            f32MatmulMt(dq7b, x_ev_in[2], n_ev_t, rows_p, cols_p, y_ev_out[2]);

            // Arm 3: v7_kfc_fisher (2-sided H_out_diag + dead-neuron nullspace harvesting; 0 B added).
            const kfc_differs = (h_out_diag_p != null or n_dead_c > 0 or n_dead_r > 0);
            var dq7k: []f32 = undefined;
            if (kfc_differs) {
                var kfc_opts = base_opts;
                kfc_opts.h_out_diag = h_out_diag_p;
                kfc_opts.act_rms = act_rms;
                kfc_opts.dead_neuron_rms_thresh = c_cfg.kfc_dead_thresh;
                var enc7k = try v7q.quantizeMatrixV7(al, kfc_opts, @intCast(rows_p), @intCast(cols_p), w_f32);
                defer enc7k.deinit(al);
                v7k_b.* += (try enc7k.effectiveBpw()) * @as(f64, @floatFromInt(rows_p * cols_p));
                const dq7k_f64 = try v7q.dequantizeMatrixV7(al, enc7k);
                defer al.free(dq7k_f64);
                dq7k = try al.alloc(f32, rows_p * cols_p);
                for (dq7k_f64, 0..) |v, idx| dq7k[idx] = @floatCast(v);
            } else {
                v7k_b.* += (try enc7b.effectiveBpw()) * @as(f64, @floatFromInt(rows_p * cols_p));
                dq7k = try al.alloc(f32, rows_p * cols_p);
                @memcpy(dq7k, dq7b);
            }
            f32MatmulMt(dq7k, x_tr_in[3], n_tr_t, rows_p, cols_p, y_tr_out[3]);
            f32MatmulMt(dq7k, x_ev_in[3], n_ev_t, rows_p, cols_p, y_ev_out[3]);
            if (save_slots) |ss| {
                ss[1].* = dq7b;
                ss[2].* = dq7k;
            } else {
                al.free(dq7b);
                al.free(dq7k);
            }
        }
    }.go;

    var last_pre_ffn_tr: ?[]f32 = null;
    defer if (last_pre_ffn_tr) |p| alloc.free(p);
    var last_w2_tr: ?[]f32 = null;
    defer if (last_w2_tr) |p| alloc.free(p);
    var last_pre_ffn_ev: ?[]f32 = null;
    defer if (last_pre_ffn_ev) |p| alloc.free(p);
    var last_w2_ev: ?[]f32 = null;
    defer if (last_w2_ev) |p| alloc.free(p);
    var last_post_ffn_nw: ?[]f32 = null;
    defer if (last_post_ffn_nw) |p| alloc.free(p);

    for (0..24) |li| {
        const kind = kinds[li];
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a = arena.allocator();

        const op_nw = try loadBf16TensorF32(a, &sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.operator_norm.weight", .{li}));
        const post_op_nw = try loadBf16TensorF32(a, &sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.post_operator_norm.weight", .{li}));
        const ffn_nw = try loadBf16TensorF32(a, &sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.ffn_norm.weight", .{li}));
        const post_ffn_nw = try loadBf16TensorF32(a, &sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.post_ffn_norm.weight", .{li}));

        var op_n_tr: [arms.len][]const f32 = undefined;
        var op_n_ev: [arms.len][]const f32 = undefined;
        var op_o_tr: [arms.len][]f32 = undefined;
        var op_o_ev: [arms.len][]f32 = undefined;
        for (0..arms.len) |ai| {
            op_n_tr[ai] = (try ops.rmsNormForward(a, h_tr[ai], op_nw, n_tr_tok, hidden, eps)).out;
            op_n_ev[ai] = (try ops.rmsNormForward(a, h_ev[ai], op_nw, n_ev_tok, hidden, eps)).out;
            op_o_tr[ai] = try a.alloc(f32, n_tr_tok * hidden);
            op_o_ev[ai] = try a.alloc(f32, n_ev_tok * hidden);
        }

        switch (kind) {
            .conv => {
                const cw = try loadBf16TensorF32(a, &sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.conv.weight", .{li}));
                var in_tr: [arms.len][]f32 = undefined;
                var in_ev: [arms.len][]f32 = undefined;
                for (0..arms.len) |ai| {
                    in_tr[ai] = try a.alloc(f32, n_tr_tok * 3 * hidden);
                    in_ev[ai] = try a.alloc(f32, n_ev_tok * 3 * hidden);
                }
                const in_name = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.in_proj.weight", .{li});
                const in_sv: ?[3]*?[]f32 = if (store_weights) .{ &saved_lw[0][li].in_proj, &saved_lw[1][li].in_proj, &saved_lw[2][li].in_proj } else null;
                try runProjAllArms(alloc, &sf, in_name, 3 * hidden, hidden, op_n_tr, op_n_ev, in_tr, in_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, metal_ctx_ptr, all_fisher.layers[li].in_proj, &v62_bits, &v7_base_bits, &v7_kfc_bits, &total_elems, &dead_col_total, &dead_row_total, in_sv);
                var co_tr: [arms.len][]const f32 = undefined;
                var co_ev: [arms.len][]const f32 = undefined;
                for (0..arms.len) |ai| {
                    const ctr = try a.alloc(f32, n_tr_tok * hidden);
                    for (0..n_tr) |wi| {
                        const res = try ops.shortConvForward(a, in_tr[ai][wi * T * 3 * hidden ..][0 .. T * 3 * hidden], cw, .{ .tokens = T, .hidden = hidden, .ksize = 7 });
                        @memcpy(ctr[wi * T * hidden ..][0 .. T * hidden], res.out);
                    }
                    const cev = try a.alloc(f32, n_ev_tok * hidden);
                    for (0..n_ev) |wi| {
                        const res = try ops.shortConvForward(a, in_ev[ai][wi * T * 3 * hidden ..][0 .. T * 3 * hidden], cw, .{ .tokens = T, .hidden = hidden, .ksize = 7 });
                        @memcpy(cev[wi * T * hidden ..][0 .. T * hidden], res.out);
                    }
                    co_tr[ai] = ctr;
                    co_ev[ai] = cev;
                }
                const out_name = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.conv.out_proj.weight", .{li});
                const out_sv: ?[3]*?[]f32 = if (store_weights) .{ &saved_lw[0][li].out_proj, &saved_lw[1][li].out_proj, &saved_lw[2][li].out_proj } else null;
                try runProjAllArms(alloc, &sf, out_name, hidden, hidden, co_tr, co_ev, op_o_tr, op_o_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, metal_ctx_ptr, all_fisher.layers[li].out_proj, &v62_bits, &v7_base_bits, &v7_kfc_bits, &total_elems, &dead_col_total, &dead_row_total, out_sv);
            },
            .full_attention, .sliding_attention => {
                const qn = try loadBf16TensorF32(a, &sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.q_norm.weight", .{li}));
                const kn = try loadBf16TensorF32(a, &sf, try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_norm.weight", .{li}));
                var q_tr: [arms.len][]f32 = undefined;
                var q_ev: [arms.len][]f32 = undefined;
                var k_tr: [arms.len][]f32 = undefined;
                var k_ev: [arms.len][]f32 = undefined;
                var v_tr: [arms.len][]f32 = undefined;
                var v_ev: [arms.len][]f32 = undefined;
                var g_tr: [arms.len][]f32 = undefined;
                var g_ev: [arms.len][]f32 = undefined;
                for (0..arms.len) |ai| {
                    q_tr[ai] = try a.alloc(f32, n_tr_tok * hidden);
                    q_ev[ai] = try a.alloc(f32, n_ev_tok * hidden);
                    k_tr[ai] = try a.alloc(f32, n_tr_tok * n_kv * hd);
                    k_ev[ai] = try a.alloc(f32, n_ev_tok * n_kv * hd);
                    v_tr[ai] = try a.alloc(f32, n_tr_tok * n_kv * hd);
                    v_ev[ai] = try a.alloc(f32, n_ev_tok * n_kv * hd);
                    g_tr[ai] = try a.alloc(f32, n_tr_tok * n_q);
                    g_ev[ai] = try a.alloc(f32, n_ev_tok * n_q);
                }
                const q_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.q_proj.weight", .{li});
                const q_sv: ?[3]*?[]f32 = if (store_weights) .{ &saved_lw[0][li].q_proj, &saved_lw[1][li].q_proj, &saved_lw[2][li].q_proj } else null;
                try runProjAllArms(alloc, &sf, q_nm, hidden, hidden, op_n_tr, op_n_ev, q_tr, q_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, metal_ctx_ptr, all_fisher.layers[li].q_proj, &v62_bits, &v7_base_bits, &v7_kfc_bits, &total_elems, &dead_col_total, &dead_row_total, q_sv);
                const k_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_proj.weight", .{li});
                const k_sv: ?[3]*?[]f32 = if (store_weights) .{ &saved_lw[0][li].k_proj, &saved_lw[1][li].k_proj, &saved_lw[2][li].k_proj } else null;
                try runProjAllArms(alloc, &sf, k_nm, n_kv * hd, hidden, op_n_tr, op_n_ev, k_tr, k_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, metal_ctx_ptr, all_fisher.layers[li].k_proj, &v62_bits, &v7_base_bits, &v7_kfc_bits, &total_elems, &dead_col_total, &dead_row_total, k_sv);
                const v_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.v_proj.weight", .{li});
                const v_sv: ?[3]*?[]f32 = if (store_weights) .{ &saved_lw[0][li].v_proj, &saved_lw[1][li].v_proj, &saved_lw[2][li].v_proj } else null;
                try runProjAllArms(alloc, &sf, v_nm, n_kv * hd, hidden, op_n_tr, op_n_ev, v_tr, v_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, metal_ctx_ptr, all_fisher.layers[li].v_proj, &v62_bits, &v7_base_bits, &v7_kfc_bits, &total_elems, &dead_col_total, &dead_row_total, v_sv);
                const g_w = sf.data(sf.get(try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.gate_proj.weight", .{li})).?);
                for (0..arms.len) |ai| {
                    bf16MatmulMt(g_w, op_n_tr[ai], n_tr_tok, n_q, hidden, g_tr[ai]);
                    bf16MatmulMt(g_w, op_n_ev[ai], n_ev_tok, n_q, hidden, g_ev[ai]);
                }
                const pos = try a.alloc(u32, T);
                for (0..T) |t| pos[t] = @intCast(t);
                var ac_tr: [arms.len][]const f32 = undefined;
                var ac_ev: [arms.len][]const f32 = undefined;
                for (0..arms.len) |ai| {
                    const atr = try a.alloc(f32, n_tr_tok * hidden);
                    for (0..n_tr) |wi| {
                        const core = try ops.lfm3AttnCoreForward(
                            a,
                            q_tr[ai][wi * T * hidden ..][0 .. T * hidden],
                            k_tr[ai][wi * T * n_kv * hd ..][0 .. T * n_kv * hd],
                            v_tr[ai][wi * T * n_kv * hd ..][0 .. T * n_kv * hd],
                            g_tr[ai][wi * T * n_q ..][0 .. T * n_q],
                            qn,
                            kn,
                            .{
                                .tokens = T,
                                .n_q = n_q,
                                .n_kv = n_kv,
                                .head_dim = hd,
                                .causal = true,
                                .window = if (kind == .sliding_attention) 256 else 0,
                                .rope_angles = if (kind == .sliding_attention) 64 else 32,
                                .rope_theta = if (kind == .sliding_attention) 10000.0 else 1e6,
                                .eps = eps,
                                .positions = pos,
                            },
                        );
                        @memcpy(atr[wi * T * hidden ..][0 .. T * hidden], core.out);
                    }
                    const aev = try a.alloc(f32, n_ev_tok * hidden);
                    for (0..n_ev) |wi| {
                        const core = try ops.lfm3AttnCoreForward(
                            a,
                            q_ev[ai][wi * T * hidden ..][0 .. T * hidden],
                            k_ev[ai][wi * T * n_kv * hd ..][0 .. T * n_kv * hd],
                            v_ev[ai][wi * T * n_kv * hd ..][0 .. T * n_kv * hd],
                            g_ev[ai][wi * T * n_q ..][0 .. T * n_q],
                            qn,
                            kn,
                            .{
                                .tokens = T,
                                .n_q = n_q,
                                .n_kv = n_kv,
                                .head_dim = hd,
                                .causal = true,
                                .window = if (kind == .sliding_attention) 256 else 0,
                                .rope_angles = if (kind == .sliding_attention) 64 else 32,
                                .rope_theta = if (kind == .sliding_attention) 10000.0 else 1e6,
                                .eps = eps,
                                .positions = pos,
                            },
                        );
                        @memcpy(aev[wi * T * hidden ..][0 .. T * hidden], core.out);
                    }
                    ac_tr[ai] = atr;
                    ac_ev[ai] = aev;
                }
                const o_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.o_proj.weight", .{li});
                const o_sv: ?[3]*?[]f32 = if (store_weights) .{ &saved_lw[0][li].o_proj, &saved_lw[1][li].o_proj, &saved_lw[2][li].o_proj } else null;
                try runProjAllArms(alloc, &sf, o_nm, hidden, hidden, ac_tr, ac_ev, op_o_tr, op_o_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, metal_ctx_ptr, all_fisher.layers[li].o_proj, &v62_bits, &v7_base_bits, &v7_kfc_bits, &total_elems, &dead_col_total, &dead_row_total, o_sv);
            },
        }
        for (0..arms.len) |ai| {
            const p_tr = (try ops.rmsNormForward(a, op_o_tr[ai], post_op_nw, n_tr_tok, hidden, eps)).out;
            const p_ev = (try ops.rmsNormForward(a, op_o_ev[ai], post_op_nw, n_ev_tok, hidden, eps)).out;
            for (0..n_tr_tok * hidden) |k| h_tr[ai][k] += p_tr[k];
            for (0..n_ev_tok * hidden) |k| h_ev[ai][k] += p_ev[k];
        }

        // FFN (w1, w3, SwiGLU, w2)
        var fn_tr: [arms.len][]const f32 = undefined;
        var fn_ev: [arms.len][]const f32 = undefined;
        var w1_tr: [arms.len][]f32 = undefined;
        var w1_ev: [arms.len][]f32 = undefined;
        var w3_tr: [arms.len][]f32 = undefined;
        var w3_ev: [arms.len][]f32 = undefined;
        var sw_tr: [arms.len][]const f32 = undefined;
        var sw_ev: [arms.len][]const f32 = undefined;
        var w2_tr: [arms.len][]f32 = undefined;
        var w2_ev: [arms.len][]f32 = undefined;
        for (0..arms.len) |ai| {
            fn_tr[ai] = (try ops.rmsNormForward(a, h_tr[ai], ffn_nw, n_tr_tok, hidden, eps)).out;
            fn_ev[ai] = (try ops.rmsNormForward(a, h_ev[ai], ffn_nw, n_ev_tok, hidden, eps)).out;
            w1_tr[ai] = try a.alloc(f32, n_tr_tok * inter);
            w1_ev[ai] = try a.alloc(f32, n_ev_tok * inter);
            w3_tr[ai] = try a.alloc(f32, n_tr_tok * inter);
            w3_ev[ai] = try a.alloc(f32, n_ev_tok * inter);
            w2_tr[ai] = try a.alloc(f32, n_tr_tok * hidden);
            w2_ev[ai] = try a.alloc(f32, n_ev_tok * hidden);
        }
        const w1_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w1.weight", .{li});
        const w1_sv: ?[3]*?[]f32 = if (store_weights) .{ &saved_lw[0][li].w1, &saved_lw[1][li].w1, &saved_lw[2][li].w1 } else null;
        try runProjAllArms(alloc, &sf, w1_nm, inter, hidden, fn_tr, fn_ev, w1_tr, w1_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, metal_ctx_ptr, all_fisher.layers[li].w1, &v62_bits, &v7_base_bits, &v7_kfc_bits, &total_elems, &dead_col_total, &dead_row_total, w1_sv);
        const w3_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w3.weight", .{li});
        const w3_sv: ?[3]*?[]f32 = if (store_weights) .{ &saved_lw[0][li].w3, &saved_lw[1][li].w3, &saved_lw[2][li].w3 } else null;
        try runProjAllArms(alloc, &sf, w3_nm, inter, hidden, fn_tr, fn_ev, w3_tr, w3_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, metal_ctx_ptr, all_fisher.layers[li].w3, &v62_bits, &v7_base_bits, &v7_kfc_bits, &total_elems, &dead_col_total, &dead_row_total, w3_sv);
        for (0..arms.len) |ai| {
            sw_tr[ai] = (try ops.swigluForward(a, w1_tr[ai], w3_tr[ai])).out;
            sw_ev[ai] = (try ops.swigluForward(a, w1_ev[ai], w3_ev[ai])).out;
        }
        const w2_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w2.weight", .{li});
        const w2_sv: ?[3]*?[]f32 = if (store_weights) .{ &saved_lw[0][li].w2, &saved_lw[1][li].w2, &saved_lw[2][li].w2 } else null;
        try runProjAllArms(alloc, &sf, w2_nm, hidden, inter, sw_tr, sw_ev, w2_tr, w2_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, metal_ctx_ptr, all_fisher.layers[li].w2, &v62_bits, &v7_base_bits, &v7_kfc_bits, &total_elems, &dead_col_total, &dead_row_total, w2_sv);
        if (li == 23) {
            const n_kl = @min(n_tr_tok, cfg.kfc_kl_tokens);
            last_pre_ffn_tr = try alloc.dupe(f32, h_tr[3][0 .. n_kl * hidden]);
            last_w2_tr = try alloc.dupe(f32, w2_tr[3][0 .. n_kl * hidden]);
            last_pre_ffn_ev = try alloc.dupe(f32, h_ev[3]);
            last_w2_ev = try alloc.dupe(f32, w2_ev[3]);
            last_post_ffn_nw = try alloc.dupe(f32, post_ffn_nw);
        }
        for (0..arms.len) |ai| {
            const p_tr = (try ops.rmsNormForward(a, w2_tr[ai], post_ffn_nw, n_tr_tok, hidden, eps)).out;
            const p_ev = (try ops.rmsNormForward(a, w2_ev[ai], post_ffn_nw, n_ev_tok, hidden, eps)).out;
            for (0..n_tr_tok * hidden) |k| h_tr[ai][k] += p_tr[k];
            for (0..n_ev_tok * hidden) |k| h_ev[ai][k] += p_ev[k];
        }
        std.debug.print("  [E2E] layer {d:>2}/24 done\n", .{li + 1});
    }

    // Zero-byte frozen-code `embed_norm` + last-layer `w2` `row_scale` full-vocab KL calibration on train split.
    const n_kl = @min(n_tr_tok, cfg.kfc_kl_tokens);
    const kfc_embed_norm = try alloc.alloc(f32, hidden);
    defer alloc.free(kfc_embed_norm);
    const kfc_w2_mult = try alloc.alloc(f32, hidden);
    defer alloc.free(kfc_w2_mult);
    std.debug.print("[KFC] Zero-byte frozen-code KL calib (embed_norm + L23.w2 row_scale, {d} train tok, {d} steps)...\n", .{ n_kl, cfg.kfc_kl_steps });
    const kl_cal = try calibrateLfm3OutputNormAndLastScaleKl(
        alloc,
        embed_raw,
        embed_norm,
        last_post_ffn_nw.?,
        h_tr[0][0 .. n_kl * hidden],
        last_pre_ffn_tr.?,
        last_w2_tr.?,
        n_kl,
        hidden,
        128000,
        eps,
        cfg.kfc_kl_steps,
        cfg.kfc_kl_l2_reg,
        kfc_embed_norm,
        kfc_w2_mult,
    );
    std.debug.print("[KFC] Train full-vocab KL: tr {d:.5} -> {d:.5} | val {d:.5} -> {d:.5} (best_step={d}, l2_reg={e:.1}, 0 extra HI2BLOB7 bytes)\n", .{ kl_cal.init_kl, kl_cal.final_kl, kl_cal.init_val_kl, kl_cal.best_val_kl, kl_cal.best_step, cfg.kfc_kl_l2_reg });

    const h_ev_kfc = try alloc.alloc(f32, n_ev_tok * hidden);
    defer alloc.free(h_ev_kfc);
    {
        const w2_s_ev = try alloc.alloc(f32, n_ev_tok * hidden);
        defer alloc.free(w2_s_ev);
        for (0..n_ev_tok) |t| for (0..hidden) |r| {
            w2_s_ev[t * hidden + r] = last_w2_ev.?[t * hidden + r] * kfc_w2_mult[r];
        };
        var pf_ev = try ops.rmsNormForward(alloc, w2_s_ev, last_post_ffn_nw.?, n_ev_tok, hidden, eps);
        defer pf_ev.deinit();
        for (0..n_ev_tok * hidden) |k| h_ev_kfc[k] = last_pre_ffn_ev.?[k] + pf_ev.out[k];
    }

    // Precompute BF16 reference logits on held-out windows.
    const ref_logits = try alloc.alloc([]f32, n_ev_tok);
    defer {
        for (ref_logits) |rl| alloc.free(rl);
        alloc.free(ref_logits);
    }
    var bf16_fn = try ops.rmsNormForward(alloc, h_ev[0], embed_norm, n_ev_tok, hidden, eps);
    defer bf16_fn.deinit();
    for (0..n_ev_tok) |t| {
        ref_logits[t] = try alloc.alloc(f32, 128000);
        bf16MatmulMt(embed_raw, bf16_fn.out[t * hidden ..][0..hidden], 1, 128000, hidden, ref_logits[t]);
    }

    const post_pos: usize = if (cfg.post_window_pos > 0) cfg.post_window_pos else @min(@as(usize, 256), T / 2);
    const out_labels = [_][]const u8{ "bf16_ref    ", "v6.2_ptq    ", "v7_base_ptq ", "v7_kfc_fish ", "v7_kfc      " };
    const out_h = [_][]const f32{ h_ev[0], h_ev[1], h_ev[2], h_ev[3], h_ev_kfc };
    const out_nw = [_][]const f32{ embed_norm, embed_norm, embed_norm, embed_norm, kfc_embed_norm };
    const out_bpw = [_]f64{ 16.0, v62_bits / total_elems, v7_base_bits / total_elems, v7_kfc_bits / total_elems, v7_kfc_bits / total_elems };

    std.debug.print(
        "\n=== PILLAR 1 & 2 RESULTS (24L LFM3-1.7B, {d} disjoint real held-out tok, post_window pos>={d}, dead_c={d}, dead_r={d}) ===\n",
        .{ n_ev_tok, post_pos, dead_col_total, dead_row_total },
    );
    const cand_logits = try alloc.alloc(f32, 128000);
    defer alloc.free(cand_logits);
    const tok_stats = try alloc.alloc(TokenLogitStats, n_ev_tok);
    defer alloc.free(tok_stats);
    const tok_pos = try alloc.alloc(usize, n_ev_tok);
    defer alloc.free(tok_pos);

    for (0..5) |oi| {
        var fn_arm = try ops.rmsNormForward(alloc, out_h[oi], out_nw[oi], n_ev_tok, hidden, eps);
        defer fn_arm.deinit();
        for (0..n_ev) |wi| {
            for (0..T) |t| {
                const gi = wi * T + t;
                bf16MatmulMt(embed_raw, fn_arm.out[gi * hidden ..][0..hidden], 1, 128000, hidden, cand_logits);
                const nxt: ?u32 = if (t + 1 < T) splits.eval_windows[wi][t + 1] else null;
                tok_stats[gi] = computeTokenLogitTailStats(ref_logits[gi], cand_logits, nxt);
                tok_pos[gi] = t;
            }
        }
        const m = try summarizeLogitTailMetrics(alloc, tok_stats, tok_pos, post_pos);
        std.debug.print(
            "  [{s}] bpw={d:.4} PPL={d:6.2} NLL={d:.4} MeanKLD={d:.5} MedKLD={d:.5} PostKLD(p>={d})={d:.5} Top1={d:5.2}% Top5={d:5.2}% ConfFlip={d:5.2}%({d}/{d}) HMFlip={d:5.2}%({d}/{d}) HPFlip={d:5.2}%({d}/{d})\n",
            .{
                out_labels[oi], out_bpw[oi], m.ppl,           m.nll,        m.mean_kl,       m.median_kl,   post_pos,   m.post_window_kl,
                m.top1_pct,     m.top5_pct,  m.conf_flip_pct, m.conf_flips, m.conf_eligible, m.hm_flip_pct, m.hm_flips, m.hm_eligible,
                m.hp_flip_pct,  m.hp_flips,  m.hp_eligible,
            },
        );
    }
    std.debug.print("  [Pillar 3 MoE Router] N/A (dense LFM3-1.7B); computeRouterFidelity verified by unit test.\n", .{});
    std.debug.print("  [Pillar 4 Reasoning/Tooling] Normative gate documented in docs/specs/hi2-v7.md §9.\n", .{});
    std.debug.print("  [Pillar 6 Runtime Pareto]    Normative gate documented in docs/specs/hi2-v7.md §9 (175 W BENCHMARKING.md).\n", .{});

    // Pillar 5: real-prompt greedy free generation degeneration & EOS check.
    if (store_weights and cfg.gen_prompts > 0 and cfg.gen_steps > 0) {
        const n_p = @min(cfg.gen_prompts, n_ev);
        const prompt_len = @min(@as(usize, 32), T);
        std.debug.print("\n=== PILLAR 5: FREE-GENERATION DEGENERATION GATE ({d} real prompts x {d} greedy steps, prompt_len={d}, eos={d}) ===\n", .{ n_p, cfg.gen_steps, prompt_len, cfg.eos_token_id });
        const arm_lws = [_]?[]const ArmLayerWeights{ null, &saved_lw[0], &saved_lw[1], &saved_lw[2], &saved_lw[2] };
        const arm_wm = [_]?[]const f32{ null, null, null, null, kfc_w2_mult };
        const bf16_gens = try alloc.alloc([]u32, n_p);
        defer {
            for (bf16_gens) |g| alloc.free(g);
            alloc.free(bf16_gens);
        }
        const seq_buf = try alloc.alloc(u32, prompt_len + cfg.gen_steps);
        defer alloc.free(seq_buf);
        for (0..5) |oi| {
            var r3_sum: f64 = 0.0;
            var r4_sum: f64 = 0.0;
            var max_lp_all: usize = 0;
            var eos_match_cnt: usize = 0;
            var eos_stop_cnt: usize = 0;
            var tok_match: usize = 0;
            var tok_tot: usize = 0;
            for (0..n_p) |pi| {
                @memcpy(seq_buf[0..prompt_len], splits.eval_windows[pi][0..prompt_len]);
                for (0..cfg.gen_steps) |step| {
                    try runLfm3SingleSeqLogits(alloc, &sf, embed_raw, out_nw[oi], kinds, arm_lws[oi], arm_wm[oi], seq_buf[0 .. prompt_len + step], cand_logits);
                    var best_id: u32 = 0;
                    var best_v: f32 = -std.math.inf(f32);
                    for (cand_logits, 0..) |lv, vi| {
                        if (lv > best_v) {
                            best_v = lv;
                            best_id = @intCast(vi);
                        }
                    }
                    seq_buf[prompt_len + step] = best_id;
                    if (best_id == cfg.eos_token_id) {
                        @memset(seq_buf[prompt_len + step + 1 ..], cfg.eos_token_id);
                        break;
                    }
                }
                const gen_slice = seq_buf[prompt_len..];
                if (oi == 0) {
                    bf16_gens[pi] = try alloc.dupe(u32, gen_slice);
                } else {
                    for (gen_slice, bf16_gens[pi]) |a_id, b_id| {
                        if (a_id == b_id) tok_match += 1;
                        tok_tot += 1;
                    }
                }
                var exp_eos = false;
                for (bf16_gens[pi]) |id| {
                    if (id == cfg.eos_token_id) {
                        exp_eos = true;
                        break;
                    }
                }
                const dm = try evaluateNgramDegeneration(alloc, gen_slice, cfg.eos_token_id, exp_eos);
                r3_sum += dm.ngram3_repeat_pct;
                r4_sum += dm.ngram4_repeat_pct;
                max_lp_all = @max(max_lp_all, dm.max_consecutive_loop);
                if (dm.eos_stopped) eos_stop_cnt += 1;
                if (dm.eos_match) eos_match_cnt += 1;
            }
            const npf: f64 = @floatFromInt(n_p);
            const match_pct: f64 = if (oi == 0) 100.0 else 100.0 * @as(f64, @floatFromInt(tok_match)) / @as(f64, @floatFromInt(tok_tot));
            std.debug.print(
                "  [{s}] 3gram_rep={d:5.2}% 4gram_rep={d:5.2}% max_loop={d} EOS_stop={d}/{d} EOS_acc={d:5.1}% BF16_tok_match={d:5.1}%\n",
                .{ out_labels[oi], r3_sum / npf, r4_sum / npf, max_lp_all, eos_stop_cnt, n_p, 100.0 * @as(f64, @floatFromInt(eos_match_cnt)) / npf, match_pct },
            );
        }
    }
}

fn runHi4V1Ablation(alloc: std.mem.Allocator, io: std.Io, cfg: Config) !void {
    const hi4 = @import("port_mod").hi4;
    const hi4_act = @import("port_mod").hi4_act_qad;

    var tok = try tok_mod.BpeTokenizer.loadFromFile(alloc, cfg.tok_path);
    defer tok.deinit();

    var splits = try loadStratifiedRealSplits(alloc, io, cfg.corpus_path, &tok, cfg.train_windows, cfg.eval_windows, cfg.seq_len);
    defer splits.deinit(alloc);

    const model_path = try std.fs.path.join(alloc, &.{ cfg.model_dir, "model.safetensors" });
    defer alloc.free(model_path);
    var sf = try sfp.SafetensorsFile.open(alloc, io, model_path);
    defer sf.deinit();

    const embed_raw = sf.data(sf.get("model.embed_tokens.weight").?);
    const embed_norm = try loadBf16TensorF32(alloc, &sf, "model.embedding_norm.weight");
    defer alloc.free(embed_norm);

    const fwd_state = Lfm3ForwardState{
        .alloc = alloc,
        .sf = &sf,
        .embed = embed_raw,
        .embed_norm = embed_norm,
        .kinds = lfm3LayerKinds(),
    };

    var train_caps = std.ArrayList(CapturedLayer).empty;
    defer {
        for (train_caps.items) |cp| {
            alloc.free(cp.x);
            alloc.free(cp.tensor_name);
        }
        train_caps.deinit(alloc);
    }
    var eval_caps = std.ArrayList(CapturedLayer).empty;
    defer {
        for (eval_caps.items) |cp| {
            alloc.free(cp.x);
            alloc.free(cp.tensor_name);
        }
        eval_caps.deinit(alloc);
    }

    const train_slices = try alloc.alloc([]const u32, splits.train_windows.len);
    defer alloc.free(train_slices);
    for (splits.train_windows, 0..) |w, i| train_slices[i] = w;
    const eval_slices = try alloc.alloc([]const u32, splits.eval_windows.len);
    defer alloc.free(eval_slices);
    for (splits.eval_windows, 0..) |w, i| eval_slices[i] = w;

    std.debug.print(
        "[HI4 ABLATION] Capturing real LFM3-1.7B train ({d}x{d}) + held-out ({d}x{d}) activations...\n",
        .{ train_slices.len, cfg.seq_len, eval_slices.len, cfg.seq_len },
    );
    try runLfm3ForwardCapture(alloc, &fwd_state, train_slices, true, &train_caps, null, null, null);
    try runLfm3ForwardCapture(alloc, &fwd_state, eval_slices, true, &eval_caps, null, null, null);

    const rows: usize = cfg.sweep_rows;
    const n_train: usize = train_slices.len * cfg.seq_len;
    const n_eval: usize = eval_slices.len * cfg.seq_len;

    const evalSqnr = struct {
        fn run(
            a: std.mem.Allocator,
            x_eval: []const f32,
            w_ref: []const f32,
            n_tok: usize,
            r_dim: usize,
            k_dim: usize,
            dq_main_rot: []const f32,
            x_main_dq_rot: []const f32,
            res_x: ?[]const f32,
            esc_col_w8: []const i8,
            esc_col_scale: []const f16,
            k_out: usize,
        ) !f64 {
            const y_ref = try a.alloc(f64, r_dim);
            defer a.free(y_ref);
            const y_q = try a.alloc(f64, r_dim);
            defer a.free(y_q);
            var sig: f64 = 0.0;
            var err: f64 = 0.0;
            for (0..n_tok) |t| {
                const xr = x_eval[t * k_dim ..][0..k_dim];
                const xq = x_main_dq_rot[t * k_dim ..][0..k_dim];
                for (0..r_dim) |ri| {
                    var sr: f64 = 0.0;
                    var sq: f64 = 0.0;
                    const wr = w_ref[ri * k_dim ..][0..k_dim];
                    const wq = dq_main_rot[ri * k_dim ..][0..k_dim];
                    for (0..k_dim) |c| {
                        sr += @as(f64, xr[c]) * @as(f64, wr[c]);
                        sq += @as(f64, xq[c]) * @as(f64, wq[c]);
                    }
                    if (res_x) |rx| {
                        for (0..k_out) |e| {
                            const cs: f64 = @floatCast(esc_col_scale[e]);
                            const w8: f64 = @floatFromInt(esc_col_w8[ri * k_out + e]);
                            sq += @as(f64, rx[t * k_out + e]) * w8 * cs;
                        }
                    }
                    sig += sr * sr;
                    const d = sr - sq;
                    err += d * d;
                }
            }
            return 10.0 * @log10(sig / @max(err, 1e-30));
        }
    }.run;

    var sum_v0: f64 = 0.0;
    var sum_v0_e8: f64 = 0.0;
    var sum_v1_k0: f64 = 0.0;
    var sum_v1_k8: f64 = 0.0;
    var sum_v1_k8_s0: f64 = 0.0;
    var sum_v1_k16: f64 = 0.0;
    var sum_bpw_v0: f64 = 0.0;
    var sum_bpw_v1_k8: f64 = 0.0;
    var sum_bpw_v1_k16: f64 = 0.0;
    var n_layers: f64 = 0.0;

    for (train_caps.items, eval_caps.items) |tcp, ecp| {
        const k_dim: usize = @min(tcp.cols, 2048);
        const w_full = try loadBf16SliceF32(alloc, &sf, tcp.tensor_name, @intCast(rows), @intCast(k_dim), 0, 0);
        defer alloc.free(w_full);

        const x_tr = try alloc.alloc(f32, n_train * k_dim);
        defer alloc.free(x_tr);
        const x_ev = try alloc.alloc(f32, n_eval * k_dim);
        defer alloc.free(x_ev);
        for (0..n_train) |t| @memcpy(x_tr[t * k_dim ..][0..k_dim], tcp.x[t * tcp.cols ..][0..k_dim]);
        for (0..n_eval) |t| @memcpy(x_ev[t * k_dim ..][0..k_dim], ecp.x[t * ecp.cols ..][0..k_dim]);

        const ast = channelKurtosisStats(x_tr, n_train, k_dim);
        std.debug.print(
            "\n=== {s} ({s}) [{d}x{d}] train_x_max_kurt={d:.2} gate={s} ===\n",
            .{ tcp.name, tcp.tensor_name, rows, k_dim, ast.max_kurt, if (ast.max_kurt < hi4.HI4_V1_KURT_GATE) "dense(0.01)" else "blk128(1.00)" },
        );

        // Input Hessians (rotated for hi4-v0, block-diagonal unrotated for hi4-v1).
        const rot_signs = try alloc.alloc(i8, k_dim);
        defer alloc.free(rot_signs);
        for (0..k_dim) |c| {
            rot_signs[c] = if (v6.pwSgnF64(@intCast(c), hi4.HI4_SEED_COL) < 0.0) -1 else 1;
        }
        const x_tr_rot = try alloc.dupe(f32, x_tr);
        defer alloc.free(x_tr_rot);
        try hi4_act.rotateActivationHad128InPlace(x_tr_rot, n_train, k_dim, rot_signs);
        const h_rot = try accumHessianMt(alloc, x_tr_rot, n_train, k_dim);
        defer alloc.free(h_rot);
        const h_blk = try accumHessianBlocksMt(alloc, x_tr, n_train, k_dim, 128);
        defer alloc.free(h_blk);

        // Activation RMS on train split for dead-neuron harvesting.
        const act_rms = try alloc.alloc(f64, k_dim);
        defer alloc.free(act_rms);
        @memset(act_rms, 0.0);
        for (0..n_train) |t| {
            for (0..k_dim) |c| {
                const v: f64 = x_tr[t * k_dim + c];
                act_rms[c] += v * v;
            }
        }
        for (act_rms) |*v| v.* = @sqrt(v.* / @as(f64, @floatFromInt(n_train)));

        // Precompute rotated held-out int4 activations for hi4-v0 arms.
        const x_ev_rot = try alloc.dupe(f32, x_ev);
        defer alloc.free(x_ev_rot);
        try hi4_act.rotateActivationHad128InPlace(x_ev_rot, n_eval, k_dim, rot_signs);
        var x0_q = try hi4_act.quantizeActivationsHi4(alloc, x_ev_rot, n_eval, k_dim, 32, true);
        defer x0_q.deinit();
        const x0_dq = try hi4_act.dequantizeActivationsHi4(alloc, x0_q.q, x0_q.sa, x0_q.zp, n_eval, k_dim, 32);
        defer alloc.free(x0_dq);

        const wv = try hi4.F32View.init(w_full, rows, k_dim);
        const hv_rot: hi4.DenseMatrix = .{ .f64 = try hi4.F64View.init(h_rot, k_dim, k_dim) };

        // Arm 1: HI4 v0 (damp=0.01, escape_cols=0)
        var t_v0 = try hi4.quantizeMatrixHi4(alloc, wv, hv_rot, .{ .group = 32, .gptq = true, .lwc = true, .qad = true, .damp = 0.01, .escape_cols = 0 });
        defer t_v0.deinit(alloc);
        const dq_v0 = try hi4.dequantizeHi4(alloc, &t_v0, true);
        defer alloc.free(dq_v0);
        const sqnr_v0 = try evalSqnr(alloc, x_ev, w_full, n_eval, rows, k_dim, dq_v0, x0_dq, null, &.{}, &.{}, 0);
        const bpw_v0 = hi4.actualBpw(try hi4.tensorSetPayloadBytes(&t_v0), rows * k_dim);

        // Arm 2: HI4 v0 + post-FWHT esc_cols=8
        var t_v0_e8 = try hi4.quantizeMatrixHi4(alloc, wv, hv_rot, .{ .group = 32, .gptq = true, .lwc = true, .qad = true, .damp = 0.01, .escape_cols = 8 });
        defer t_v0_e8.deinit(alloc);
        const dq_v0_e8 = try hi4.dequantizeHi4(alloc, &t_v0_e8, true);
        defer alloc.free(dq_v0_e8);
        const sqnr_v0_e8 = try evalSqnr(alloc, x_ev, w_full, n_eval, rows, k_dim, dq_v0_e8, x0_dq, null, &.{}, &.{}, 0);
        const bpw_v0_e8 = hi4.actualBpw(try hi4.tensorSetPayloadBytes(&t_v0_e8), rows * k_dim);

        // Precompute upper Cholesky factor of H_rot^-1 once for low-kurtosis layers
        // (avoids 4 redundant O(K^3) inversions across the HI4 v1 arms).
        const pre_u_hinv: ?[]f64 = if (ast.max_kurt < hi4.HI4_V1_KURT_GATE)
            try hi4.prepareHessianInvV6(alloc, hv_rot.f64, hi4.HI4_V1_DEFAULT_DENSE_DAMP)
        else
            null;
        defer if (pre_u_hinv) |pu| alloc.free(pu);

        // Helper for HI4 v1 kurtosis-gated arms
        const runV1 = struct {
            fn go(
                a: std.mem.Allocator,
                wview: hi4.F32View,
                w_ref: []const f32,
                xe: []const f32,
                hr: hi4.DenseMatrix,
                pu_hinv: ?[]const f64,
                hb: []const f64,
                x_kurt: f64,
                arms: []const f64,
                nt: usize,
                rd: usize,
                kd: usize,
                k_out: u16,
                s_iters: u8,
            ) !struct { sqnr: f64, bpw: f64, dead: usize, dense: bool } {
                var res = try hi4.quantizeMatrixHi4V1(a, wview, .{
                    .group = 32,
                    .k_out = k_out,
                    .damp = v7q.DEFAULT_DAMP,
                    .dense_damp = hi4.HI4_V1_DEFAULT_DENSE_DAMP,
                    .x_max_kurt = x_kurt,
                    .scale_iters = s_iters,
                    .h_rot = hr,
                    .pre_u_hinv = pu_hinv,
                    .h_in_blocks = hb,
                    .act_rms = arms,
                    .tile_order = .input_major,
                    .align_16b = false,
                });
                defer res.deinit(a);
                const dq_rot = try hi4.dequantizeHi4(a, &res.tensor, false);
                defer a.free(dq_rot);
                var x_split = try hi4_act.quantizeActivationsHi4V1Split(a, xe, nt, kd, 32, res.tensor.rot_signs, res.tensor.esc_cols, true);
                defer x_split.deinit();
                const x_dq = try hi4_act.dequantizeActivationsHi4(a, x_split.main_q.q, x_split.main_q.sa, x_split.main_q.zp, nt, kd, 32);
                defer a.free(x_dq);
                const s = try evalSqnr(a, xe, w_ref, nt, rd, kd, dq_rot, x_dq, x_split.res_x, res.tensor.esc_col_weight8, res.tensor.esc_col_scale, res.tensor.esc_cols.len);
                const b = hi4.actualBpw(try hi4.tensorSetPayloadBytes(&res.tensor), rd * kd);
                return .{ .sqnr = s, .bpw = b, .dead = res.n_dead_cols, .dense = res.used_dense_h };
            }
        }.go;

        const r_k0 = try runV1(alloc, wv, w_full, x_ev, hv_rot, pre_u_hinv, h_blk, ast.max_kurt, act_rms, n_eval, rows, k_dim, 0, 1);
        const r_k8 = try runV1(alloc, wv, w_full, x_ev, hv_rot, pre_u_hinv, h_blk, ast.max_kurt, act_rms, n_eval, rows, k_dim, 8, 1);
        const r_k8_s0 = try runV1(alloc, wv, w_full, x_ev, hv_rot, pre_u_hinv, h_blk, ast.max_kurt, act_rms, n_eval, rows, k_dim, 8, 0);
        const r_k16 = try runV1(alloc, wv, w_full, x_ev, hv_rot, pre_u_hinv, h_blk, ast.max_kurt, act_rms, n_eval, rows, k_dim, 16, 1);

        std.debug.print("  hi4-v0 (damp=0.01, esc=0)      : heldout_W4A4={d:6.2} dB | bpw={d:.4}\n", .{ sqnr_v0, bpw_v0 });
        std.debug.print("  hi4-v0 (damp=0.01, esc=8 post) : heldout_W4A4={d:6.2} dB ({d:.2}) | bpw={d:.4}\n", .{ sqnr_v0_e8, sqnr_v0_e8 - sqnr_v0, bpw_v0_e8 });
        std.debug.print("  hi4-v1 (k_out=0,  s_iter=1)    : heldout_W4A4={d:6.2} dB ({d:.2}) | bpw={d:.4} dead={d} dense={}\n", .{ r_k0.sqnr, r_k0.sqnr - sqnr_v0, r_k0.bpw, r_k0.dead, r_k0.dense });
        std.debug.print("  hi4-v1 (k_out=8,  s_iter=0)    : heldout_W4A4={d:6.2} dB ({d:.2}) | bpw={d:.4} dead={d} dense={}\n", .{ r_k8_s0.sqnr, r_k8_s0.sqnr - sqnr_v0, r_k8_s0.bpw, r_k8_s0.dead, r_k8_s0.dense });
        std.debug.print("  hi4-v1 (k_out=8,  s_iter=1)    : heldout_W4A4={d:6.2} dB ({d:.2}) | bpw={d:.4} dead={d} dense={}\n", .{ r_k8.sqnr, r_k8.sqnr - sqnr_v0, r_k8.bpw, r_k8.dead, r_k8.dense });
        std.debug.print("  hi4-v1 (k_out=16, s_iter=1)    : heldout_W4A4={d:6.2} dB ({d:.2}) | bpw={d:.4} dead={d} dense={}\n", .{ r_k16.sqnr, r_k16.sqnr - sqnr_v0, r_k16.bpw, r_k16.dead, r_k16.dense });

        sum_v0 += sqnr_v0;
        sum_v0_e8 += sqnr_v0_e8;
        sum_v1_k0 += r_k0.sqnr;
        sum_v1_k8 += r_k8.sqnr;
        sum_v1_k8_s0 += r_k8_s0.sqnr;
        sum_v1_k16 += r_k16.sqnr;
        sum_bpw_v0 += bpw_v0;
        sum_bpw_v1_k8 += r_k8.bpw;
        sum_bpw_v1_k16 += r_k16.bpw;
        n_layers += 1.0;
    }

    std.debug.print(
        "\n=== HI4 v1 vs v0 MEAN HELD-OUT W4A4 OUTPUT SQNR ({d:.0} real LFM3-1.7B layers) ===\n" ++
            "  hi4-v0 (esc=0)      : {d:6.2} dB | bpw={d:.4}\n" ++
            "  hi4-v0 (esc=8 post) : {d:6.2} dB ({d:.2} dB)\n" ++
            "  hi4-v1 (k_out=0)    : {d:6.2} dB ({d:.2} dB)\n" ++
            "  hi4-v1 (k_out=8 s0) : {d:6.2} dB ({d:.2} dB)\n" ++
            "  hi4-v1 (k_out=8 s1) : {d:6.2} dB ({d:.2} dB) | bpw={d:.4}\n" ++
            "  hi4-v1 (k_out=16)   : {d:6.2} dB ({d:.2} dB) | bpw={d:.4}\n",
        .{
            n_layers,
            sum_v0 / n_layers,
            sum_bpw_v0 / n_layers,
            sum_v0_e8 / n_layers,
            (sum_v0_e8 - sum_v0) / n_layers,
            sum_v1_k0 / n_layers,
            (sum_v1_k0 - sum_v0) / n_layers,
            sum_v1_k8_s0 / n_layers,
            (sum_v1_k8_s0 - sum_v0) / n_layers,
            sum_v1_k8 / n_layers,
            (sum_v1_k8 - sum_v0) / n_layers,
            sum_bpw_v1_k8 / n_layers,
            sum_v1_k16 / n_layers,
            (sum_v1_k16 - sum_v0) / n_layers,
            sum_bpw_v1_k16 / n_layers,
        },
    );
}

pub fn runCli(alloc_in: std.mem.Allocator, io: std.Io, raw_args: []const []const u8) !void {
    const alloc = std.heap.c_allocator;
    _ = alloc_in;
    const cfg = parseArgs(raw_args) catch |err| {
        if (err == error.HelpShown) return;
        return err;
    };
    switch (cfg.mode) {
        .dsv => try runDsvRealWeightAudit(alloc, io, cfg.dsv_qad_dir),
        .sweep => try runSweep(alloc, io, cfg),
        .e2e => try runE2eCompare(alloc, io, cfg),
        .hi4 => try runHi4V1Ablation(alloc, io, cfg),
        .all => {
            try runSweep(alloc, io, cfg);
            try runE2eCompare(alloc, io, cfg);
        },
    }
}

test "v62BaselineCidFor maps v7-only codecs to matched-bpw v6.2 codecs" {
    try std.testing.expectEqual(@as(u8, 9), try v62BaselineCidFor(v7.V7_W4NL_PERM_CODE_ID));
    try std.testing.expectEqual(@as(u8, 1), try v62BaselineCidFor(v7.V7_MXFP_E2M1_K2_CODE_ID));
    try std.testing.expectEqual(@as(u8, 6), try v62BaselineCidFor(v7.V7_MXFP_E2M1_K3_CODE_ID));
    try std.testing.expectEqual(@as(u8, 33), try v62BaselineCidFor(v7.V7_DRAFT_U2_CODE_ID));
    try std.testing.expectEqual(@as(u16, 225), (try v6.codeSpec(try v62BaselineCidFor(v7.V7_DRAFT_U2_CODE_ID))).bpw_x100);
    try std.testing.expectEqual(@as(u16, 225), effectiveCodecBpwX100(try v7.codeSpecV7(v7.V7_DRAFT_U2_CODE_ID)));
    try std.testing.expectEqual(@as(u8, 1), try v62BaselineCidFor(1));
    try std.testing.expectEqual(@as(u8, 9), try v62BaselineCidFor(9));
    try std.testing.expectError(error.RemovedPlainCodec, v62BaselineCidFor(v7.REMOVED_PLAIN6_CODE_ID));

    // Verify the actual hi2_v62 encode + decodeV62MatrixF32 path round-trips cleanly
    // and that v6.2 cid=33 matches v7_draft_u2 effective bpw (including group metadata).
    const alloc = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    const w = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w);
    var prng = std.Random.DefaultPrng.init(0xC0DEC062);
    const rng = prng.random();
    for (w) |*x| x.* = rng.floatNorm(f32);
    const cid_d2_base = try v62BaselineCidFor(v7.V7_DRAFT_U2_CODE_ID);
    var enc_d2_base = try v62.encodeMatrix(alloc, cid_d2_base, rows, cols, w);
    defer enc_d2_base.deinit(alloc);
    const bpw_d2_base = @as(f64, @floatFromInt(enc_d2_base.codes.len * 32 + enc_d2_base.row_scale.len * 32)) / @as(f64, @floatFromInt(rows * cols));
    var enc_d2 = try v7q.quantizeMatrixV7(alloc, .{ .cid = v7.V7_DRAFT_U2_CODE_ID }, @intCast(rows), @intCast(cols), w);
    defer enc_d2.deinit(alloc);
    try std.testing.expectApproxEqAbs(bpw_d2_base, try enc_d2.effectiveBpw(), 1e-12);
    const cid = try v62BaselineCidFor(v7.V7_W4NL_PERM_CODE_ID);
    var enc = try v62.encodeMatrix(alloc, cid, rows, cols, w);
    defer enc.deinit(alloc);
    const dq = try decodeV62MatrixF32(alloc, cid, rows, cols, enc);
    defer alloc.free(dq);
    var sig: f64 = 0.0;
    var err: f64 = 0.0;
    for (w, dq) |a, b| {
        const d: f64 = @as(f64, a) - @as(f64, b);
        sig += @as(f64, a) * @as(f64, a);
        err += d * d;
    }
    const sqnr_db = 10.0 * @log10(sig / err);
    try std.testing.expect(std.math.isFinite(sqnr_db) and sqnr_db > 15.0);
}

test "6-pillar verification helpers: logit tail flips, post-window KLD, router fidelity, n-gram degeneration" {
    const alloc = std.testing.allocator;

    // Pillar 1 & 2: exact tail-flip buckets + median/post-window KLD.
    const ref0 = [_]f32{ 5.0, 4.0, 0.0, 0.0 }; // margin=1.0 (>0.25, <=2.0), p1<0.90
    const cand0 = [_]f32{ 4.0, 5.0, 0.0, 0.0 }; // flipped
    const ref1 = [_]f32{ 8.0, 1.0, 0.0, 0.0 }; // margin=7.0 (>2.0), p1>=0.90
    const cand1 = [_]f32{ 1.0, 8.0, 0.0, 0.0 }; // flipped
    const ref2 = [_]f32{ 8.0, 1.0, 0.0, 0.0 }; // matches
    const stats = [_]TokenLogitStats{
        computeTokenLogitTailStats(&ref0, &cand0, 0),
        computeTokenLogitTailStats(&ref1, &cand1, 0),
        computeTokenLogitTailStats(&ref2, &ref2, 0),
    };
    const m = try summarizeLogitTailMetrics(alloc, &stats, &.{ 0, 10, 100 }, 64);
    try std.testing.expectEqual(@as(usize, 3), m.conf_eligible);
    try std.testing.expectEqual(@as(usize, 2), m.conf_flips);
    try std.testing.expectEqual(@as(usize, 2), m.hm_eligible);
    try std.testing.expectEqual(@as(usize, 1), m.hm_flips);
    try std.testing.expectEqual(@as(usize, 2), m.hp_eligible);
    try std.testing.expectEqual(@as(usize, 1), m.hp_flips);
    try std.testing.expectEqual(@as(usize, 1), m.post_window_cnt);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), m.post_window_kl, 1e-12);
    try std.testing.expect(m.median_kl > 0.0 and m.mean_kl > m.median_kl);

    // Pillar 3: MoE router top-k agreement & gate KL.
    const rg = [_]f32{ 4.0, 3.0, 0.0, 0.0, 0.0, 1.0, 5.0, 2.0 };
    const cg = [_]f32{ 4.0, 0.0, 3.0, 0.0, 0.0, 1.0, 5.0, 2.0 };
    const rm = try computeRouterFidelity(alloc, &rg, &cg, 2, 4, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 75.0), rm.topk_agreement_pct, 1e-9);
    try std.testing.expect(rm.gate_kl > 0.0);

    // Pillar 5: n-gram repetition, consecutive loop detection, EOS accuracy.
    const loop_seq = [_]u32{ 1, 2, 3, 1, 2, 3, 1, 2, 3, 9 };
    const dm_loop = try evaluateNgramDegeneration(alloc, &loop_seq, 99, false);
    try std.testing.expect(dm_loop.ngram3_repeat_pct >= 50.0);
    try std.testing.expect(dm_loop.max_consecutive_loop >= 3);
    try std.testing.expect(!dm_loop.eos_stopped and dm_loop.eos_match);

    const clean_seq = [_]u32{ 10, 11, 12, 13, 14, 99, 10, 10 };
    const dm_clean = try evaluateNgramDegeneration(alloc, &clean_seq, 99, true);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), dm_clean.ngram3_repeat_pct, 1e-12);
    try std.testing.expect(dm_clean.eos_stopped and dm_clean.eos_match);
}

test "centerSoftmaxFisherDraw matches exact diag(p)-pp^T covariance and rmsNormBackwardVec matches finite diff" {
    const logits = [_]f64{ 2.0, 0.5, -1.0, 0.2 };
    const shift = 13.7;
    var probs: [4]f64 = undefined;
    var probs_s: [4]f64 = undefined;
    var mx: f64 = -std.math.inf(f64);
    var mx_s: f64 = -std.math.inf(f64);
    for (logits) |lv| {
        mx = @max(mx, lv);
        mx_s = @max(mx_s, lv + shift);
    }
    var sum: f64 = 0.0;
    var sum_s: f64 = 0.0;
    for (logits, 0..) |lv, i| {
        probs[i] = @exp(lv - mx);
        probs_s[i] = @exp((lv + shift) - mx_s);
        sum += probs[i];
        sum_s += probs_s[i];
    }
    for (0..4) |i| {
        probs[i] /= sum;
        probs_s[i] /= sum_s;
    }

    // Enumerate all 2^4 = 16 Rademacher vectors: exact E[v v^T] == diag(p) - p p^T.
    var cov: [4][4]f64 = @splat(@splat(0.0));
    var signs: [4]f64 = undefined;
    var v: [4]f32 = undefined;
    var vs: [4]f32 = undefined;
    for (0..16) |mask| {
        for (0..4) |i| signs[i] = if (((mask >> @intCast(i)) & 1) == 0) 1.0 else -1.0;
        centerSoftmaxFisherDraw(&probs, &signs, &v);
        centerSoftmaxFisherDraw(&probs_s, &signs, &vs);
        var s_v: f64 = 0.0;
        for (0..4) |i| {
            s_v += v[i];
            try std.testing.expectApproxEqAbs(@as(f64, v[i]), @as(f64, vs[i]), 1e-6);
            for (0..4) |j| cov[i][j] += @as(f64, v[i]) * @as(f64, v[j]) / 16.0;
        }
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), s_v, 1e-6);
    }
    for (0..4) |i| {
        for (0..4) |j| {
            const want = (if (i == j) probs[i] else @as(f64, 0.0)) - probs[i] * probs[j];
            try std.testing.expectApproxEqAbs(want, cov[i][j], 1e-6);
        }
    }

    // Finite-difference check for rmsNormBackwardVec.
    const x = [_]f32{ 0.5, -1.2, 0.8, 0.3, -0.4, 1.1, -0.7, 0.9 };
    const nw = [_]f32{ 1.0, 0.8, 1.2, 0.9, 1.1, 0.7, 1.3, 0.6 };
    const d_out = [_]f32{ 0.2, -0.5, 0.4, 0.1, -0.3, 0.6, -0.2, 0.3 };
    const eps: f32 = 1e-5;
    var dx: [8]f32 = undefined;
    rmsNormBackwardVec(&x, &nw, &d_out, eps, &dx);
    const lossFn = struct {
        fn eval(xv: [8]f32, nwv: [8]f32, dov: [8]f32, e: f32) f64 {
            var ss: f64 = 0.0;
            for (xv) |a| ss += @as(f64, a) * @as(f64, a);
            const ir = 1.0 / @sqrt(ss / 8.0 + @as(f64, e));
            var out: f64 = 0.0;
            for (xv, nwv, dov) |a, wv, dv| out += (@as(f64, a) * ir * @as(f64, wv)) * @as(f64, dv);
            return out;
        }
    }.eval;
    const h: f64 = 1e-4;
    for (0..8) |i| {
        var xp = x;
        var xm = x;
        xp[i] = @floatCast(@as(f64, x[i]) + h);
        xm[i] = @floatCast(@as(f64, x[i]) - h);
        const fd = (lossFn(xp, nw, d_out, eps) - lossFn(xm, nw, d_out, eps)) / (2.0 * h);
        try std.testing.expectApproxEqAbs(fd, @as(f64, dx[i]), 5e-4);
    }
}

test "bf16MatmulNoTransAccum matches finite diff and accumHessianBlocksMt matches dense diagonal blocks" {
    const alloc = std.testing.allocator;
    const rows: usize = 3;
    const cols: usize = 4;
    const tok: usize = 2;
    const w_f32 = [_]f32{
        1.0,  -0.5, 0.25, 0.75,
        -0.5, 1.5,  -1.0, 0.5,
        0.25, 0.5,  1.25, -0.75,
    };
    var w_raw: [rows * cols * 2]u8 = undefined;
    for (w_f32, 0..) |v, i| {
        const bits: u16 = @intCast(@as(u32, @bitCast(v)) >> 16);
        std.mem.writeInt(u16, w_raw[i * 2 ..][0..2], bits, .little);
    }
    const x = [_]f32{ 0.3, -0.7, 0.5, 1.1, -0.4, 0.8, 0.2, -0.6 };
    const dy = [_]f32{ 0.2, -0.3, 0.4, -0.5, 0.1, 0.6 };
    var dx: [tok * cols]f32 = undefined;
    bf16MatmulNoTransAccum(&w_raw, &dy, tok, rows, cols, &dx, false);
    var y_p: [tok * rows]f32 = undefined;
    var y_m: [tok * rows]f32 = undefined;
    const h: f64 = 1e-4;
    for (0..tok * cols) |idx| {
        var xp = x;
        var xm = x;
        xp[idx] = @floatCast(@as(f64, x[idx]) + h);
        xm[idx] = @floatCast(@as(f64, x[idx]) - h);
        bf16MatmulMt(&w_raw, &xp, tok, rows, cols, &y_p);
        bf16MatmulMt(&w_raw, &xm, tok, rows, cols, &y_m);
        var lp: f64 = 0.0;
        var lm: f64 = 0.0;
        for (0..tok * rows) |j| {
            lp += @as(f64, y_p[j]) * @as(f64, dy[j]);
            lm += @as(f64, y_m[j]) * @as(f64, dy[j]);
        }
        try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * h), @as(f64, dx[idx]), 2e-3);
    }

    // accumHessianBlocksMt matches diagonal blocks of dense accumHessianMt bit-for-bit.
    const hm = try accumHessianMt(alloc, &x, tok, cols);
    defer alloc.free(hm);
    const hb = try accumHessianBlocksMt(alloc, &x, tok, cols, 2);
    defer alloc.free(hb);
    for (0..2) |bi| {
        for (0..2) |i| {
            for (0..2) |j| {
                try std.testing.expectEqual(hm[(bi * 2 + i) * cols + (bi * 2 + j)], hb[bi * 4 + i * 2 + j]);
            }
        }
    }
}
