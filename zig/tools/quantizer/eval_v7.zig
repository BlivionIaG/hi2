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
const v6 = @import("hi2_v6");
const v62 = @import("hi2_v62");
const v7 = @import("hi2_v7");
const v7q = @import("hi2_v7_quant");
const hess = @import("hi2_hessian");
const sfp = @import("safetensors_portable");
const tok_mod = @import("tokenizer");
const ops = @import("port_mod").qad_lfm3_ops;

const Mode = enum { sweep, e2e, all, dsv };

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
    e2e_cid: u8 = 40, // v7_w4nl_perm (4.00 bpw) -> v6.2 cid 9 (u24_tri_f2_k4_d2)
    v7_damp: f64 = 0.05,
    v7_beam: u16 = 256,
    v7_scale_iters: u8 = 1,
    v7_smooth_alpha: f64 = 0.0,
    v7_k_out: u16 = 0,
    v7_blk_k: u32 = 0,
    v7_probe_blk: bool = false,
    v7_auto_smooth: bool = true,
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

/// Multi-threaded BF16 `[rows, cols]` x F32 `[tokens, cols]^T` -> F32 `[tokens, rows]`.
fn bf16MatmulMt(raw_w: []const u8, x: []const f32, tokens: usize, rows: usize, cols: usize, out: []f32) void {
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
        .conv, .conv, .full_attention,    .conv, .sliding_attention, .conv,
        .full_attention, .conv, .sliding_attention, .conv, .full_attention, .conv,
        .sliding_attention, .conv, .full_attention, .conv, .sliding_attention, .conv,
        .full_attention, .conv, .sliding_attention, .conv, .full_attention, .conv,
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
            if (rv > rmax) { rmax = rv; ridx = vi; }
            if (qv > qmax) { qmax = qv; qidx = vi; }
        }
        if (ridx == qidx) top1_ok += 1;
        var higher: usize = 0;
        const qr = ql[ridx];
        for (ql) |qv| { if (qv > qr) higher += 1; }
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
                    .cid = lc.cid, .use_ldlq = false, .hessian_weighted = false, .beam_width = 128, .scale_grid_init = false, .scale_iters = 0,
                }, rows, k_eval, w_full, h_mat);
                std.debug.print("  [2A {s}] v6.2_base         : proxy={d:.2} dB w_sqnr={d:.2} dB bpw={d:.4}\n", .{ lc.name, m_base.proxy_sqnr, m_base.w_sqnr, m_base.bpw });
                if (lc.cid == 2 or lc.cid == 1) {
                    for ([_]f64{ 1e-3, 1e-2, 5e-2 }) |dp| {
                        const md = try evalLayerConfig(alloc, .{
                            .cid = lc.cid, .hessian = h_mat, .damp = dp, .use_ldlq = true, .hessian_weighted = false, .beam_width = 128, .scale_grid_init = false, .scale_iters = 0,
                        }, rows, k_eval, w_full, h_mat);
                        std.debug.print("  [2A {s}] +ldlq damp={d:.3} : proxy={d:.2} dB ({d:.2})\n", .{ lc.name, dp, md.proxy_sqnr, md.proxy_sqnr - m_base.proxy_sqnr });
                    }
                    for ([_]u16{ 128, 256, 512 }) |bw| {
                        const mb = try evalLayerConfig(alloc, .{
                            .cid = lc.cid, .hessian = h_mat, .damp = 0.01, .use_ldlq = true, .hessian_weighted = true, .beam_width = bw, .scale_grid_init = false, .scale_iters = 0,
                        }, rows, k_eval, w_full, h_mat);
                        std.debug.print("  [2A {s}] +D[k] B={d:<3}      : proxy={d:.2} dB ({d:.2})\n", .{ lc.name, bw, mb.proxy_sqnr, mb.proxy_sqnr - m_base.proxy_sqnr });
                    }
                    for ([_]u8{ 1, 2, 3 }) |it| {
                        const mi = try evalLayerConfig(alloc, .{
                            .cid = lc.cid, .hessian = h_mat, .damp = 0.01, .use_ldlq = true, .hessian_weighted = true, .beam_width = 256, .scale_grid_init = true, .scale_iters = it,
                        }, rows, k_eval, w_full, h_mat);
                        std.debug.print("  [2A {s}] +scale_iters={d}  : proxy={d:.2} dB ({d:.2})\n", .{ lc.name, it, mi.proxy_sqnr, mi.proxy_sqnr - m_base.proxy_sqnr });
                    }
                } else {
                    const mv7 = try evalLayerConfig(alloc, .{
                        .cid = lc.cid, .hessian = h_mat, .damp = 0.01, .use_ldlq = true, .hessian_weighted = true, .beam_width = 256, .scale_grid_init = true, .scale_iters = 2,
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
                    .cid = 2, .k_out = ko, .hessian = h_mat, .damp = 0.01, .use_ldlq = true, .hessian_weighted = true, .beam_width = 128, .scale_grid_init = true, .scale_iters = 1,
                }, rows, k_eval, w_full, h_mat);
                std.debug.print("  [2B strip ] k_out={d:<2}           : proxy={d:.2} dB w_sqnr={d:.2} dB bpw={d:.4}\n", .{ ko, mk.proxy_sqnr, mk.w_sqnr, mk.bpw });
            }
            for ([_]u32{ 0, 64, 32 }) |bk| {
                const mbk = try evalLayerConfig(alloc, .{
                    .cid = 2, .blk_k = bk, .hessian = h_mat, .damp = 0.01, .use_ldlq = true, .hessian_weighted = true, .beam_width = 128, .scale_grid_init = true, .scale_iters = 1,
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

/// Resolves the actual HI2 v6.2 codec used by the `v6.2_ptq`/`v6.2_qad` arms
/// so v7-only codec IDs (`40..43`) are never reported as a v6.2 baseline.
pub fn v62BaselineCidFor(cid: u8) !u8 {
    const spec = try v7.codeSpecV7(cid);
    const v62_cid: u8 = switch (spec.code_id) {
        v7.V7_W4NL_PERM_CODE_ID => 9, // u24_tri_f2_k4_d2 (4.00 bpw)
        v7.V7_MXFP_E2M1_K2_CODE_ID => 1, // u24_tri_k2 (2.00 bpw)
        v7.V7_MXFP_E2M1_K3_CODE_ID => 6, // u24_tri_f1_k3_d3 (3.00 bpw)
        v7.V7_DRAFT_U2_CODE_ID => 1, // u24_tri_k2 (2.00 bpw)
        else => spec.code_id,
    };
    const v62_spec = try v6.codeSpec(v62_cid);
    if (!v62.codecSupported(v62_cid)) return error.UnsupportedCodec;
    if (v62_spec.bpw_x100 != spec.bpw_x100) return error.MismatchedBaselineBpw;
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

    const Arm = enum { bf16, v62_ptq, v62_qad, v7_ptq, v7_qad };
    const arms = [_]Arm{ .bf16, .v62_ptq, .v62_qad, .v7_ptq, .v7_qad };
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

    var v62_bits: f64 = 0.0;
    var v7_bits: f64 = 0.0;
    var total_elems: f64 = 0.0;
    var nbuf: [160]u8 = undefined;

    const v62_cid = try v62BaselineCidFor(cfg.e2e_cid);
    const v62_spec = try v6.codeSpec(v62_cid);
    const v7_spec = try v7.codeSpecV7(cfg.e2e_cid);
    std.debug.print(
        "\n=== STAGE 3: FULL 24-LAYER LFM3-1.7B REAL-TEXT E2E (v6.2 cid={d} {s} vs v7 cid={d} {s}, v7: damp={d}, B={d}, it={d}, alpha={d}, k_out={d}, blk_k={d}, probe={}) ===\n",
        .{ v62_cid, v62_spec.name, cfg.e2e_cid, v7_spec.name, cfg.v7_damp, cfg.v7_beam, cfg.v7_scale_iters, cfg.v7_smooth_alpha, cfg.v7_k_out, cfg.v7_blk_k, cfg.v7_probe_blk },
    );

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
            v62_b: *f64,
            v7_b: *f64,
            tot_e: *f64,
        ) !void {
            const raw_w = sf_p.data(sf_p.get(tname).?);
            bf16MatmulMt(raw_w, x_tr_in[0], n_tr_t, rows_p, cols_p, y_tr_out[0]);
            bf16MatmulMt(raw_w, x_ev_in[0], n_ev_t, rows_p, cols_p, y_ev_out[0]);

            const w_f32 = try loadBf16TensorF32(al, sf_p, tname);
            defer al.free(w_f32);

            // Real train-only Hessian (full H for K<=2048).
            const use_full_h = (cols_p <= 2048);
            const h_opt: ?[]f64 = if (use_full_h) try accumHessianMt(al, x_tr_in[0], n_tr_t, cols_p) else null;
            defer if (h_opt) |hm| al.free(hm);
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

            // Actual v6.2 PTQ path on a matched-bpw v6.2 codec (`hi2_v62.encodeMatrix`).
            var enc62 = try v62.encodeMatrix(al, v62_cid_p, rows_p, cols_p, w_f32);
            defer enc62.deinit(al);
            v62_b.* += @floatFromInt(enc62.codes.len * 32 + enc62.row_scale.len * 32 + enc62.tile_code_id.len * 8);
            const dq62 = try decodeV62MatrixF32(al, v62_cid_p, rows_p, cols_p, enc62);
            defer al.free(dq62);

            f32MatmulMt(dq62, x_tr_in[1], n_tr_t, rows_p, cols_p, y_tr_out[1]);
            f32MatmulMt(dq62, x_ev_in[1], n_ev_t, rows_p, cols_p, y_ev_out[1]);
            f32MatmulMt(dq62, x_tr_in[2], n_tr_t, rows_p, cols_p, y_tr_out[2]);
            f32MatmulMt(dq62, x_ev_in[2], n_ev_t, rows_p, cols_p, y_ev_out[2]);
            const sm62 = try al.alloc(f32, rows_p);
            defer al.free(sm62);
            try fitRowScaleMultQad(al, y_tr_out[0], y_tr_out[2], n_tr_t, rows_p, sm62);
            for (0..n_tr_t) |t| for (0..rows_p) |r| { y_tr_out[2][t * rows_p + r] *= sm62[r]; };
            for (0..n_ev_t) |t| for (0..rows_p) |r| { y_ev_out[2][t * rows_p + r] *= sm62[r]; };

            // v7 PTQ (empirically tuned defaults; uses real H_2048 where cols<=2048).
            var v7_opts = v7q.QuantizeOptionsV7{
                .cid = c_cfg.e2e_cid,
                .rot_in = 128,
                .k_out = eff_k_out,
                .blk_k = c_cfg.v7_blk_k,
                .hessian = h_opt,
                .act_amax = aa_opt,
                .smooth_alpha = eff_alpha,
                .damp = c_cfg.v7_damp,
                .use_ldlq = (h_opt != null),
                .hessian_weighted = (h_opt != null),
                .beam_width = c_cfg.v7_beam,
                .scale_grid_init = true,
                .scale_iters = c_cfg.v7_scale_iters,
            };
            if (c_cfg.v7_probe_blk and c_cfg.v7_blk_k == 0 and cols_p >= 256) {
                const p_rows: u32 = @intCast(@min(@as(usize, 64), rows_p));
                const p_cols: u32 = @intCast(@min(@as(usize, 2048), cols_p));
                var pw = try al.alloc(f32, @as(usize, p_rows) * p_cols);
                defer al.free(pw);
                for (0..p_rows) |r| @memcpy(pw[r * p_cols ..][0..p_cols], w_f32[r * cols_p ..][0..p_cols]);
                var po = v7_opts;
                po.hessian = null;
                po.act_amax = null;
                po.use_ldlq = false;
                po.hessian_weighted = false;
                po.beam_width = 128;
                po.scale_iters = 0;
                const pr = try v7q.probeMicroExpGain(al, po, p_rows, p_cols, pw);
                v7_opts.blk_k = pr.selected_blk_k;
            }
            var enc7 = try v7q.quantizeMatrixV7(al, v7_opts, @intCast(rows_p), @intCast(cols_p), w_f32);
            defer enc7.deinit(al);
            v7_b.* += (try enc7.effectiveBpw()) * @as(f64, @floatFromInt(rows_p * cols_p));
            tot_e.* += @floatFromInt(rows_p * cols_p);
            const dq7_f64 = try v7q.dequantizeMatrixV7(al, enc7);
            defer al.free(dq7_f64);
            const dq7 = try al.alloc(f32, rows_p * cols_p);
            defer al.free(dq7);
            for (dq7_f64, 0..) |v, idx| dq7[idx] = @floatCast(v);

            f32MatmulMt(dq7, x_tr_in[3], n_tr_t, rows_p, cols_p, y_tr_out[3]);
            f32MatmulMt(dq7, x_ev_in[3], n_ev_t, rows_p, cols_p, y_ev_out[3]);
            f32MatmulMt(dq7, x_tr_in[4], n_tr_t, rows_p, cols_p, y_tr_out[4]);
            f32MatmulMt(dq7, x_ev_in[4], n_ev_t, rows_p, cols_p, y_ev_out[4]);
            const sm7 = try al.alloc(f32, rows_p);
            defer al.free(sm7);
            try fitRowScaleMultQad(al, y_tr_out[0], y_tr_out[4], n_tr_t, rows_p, sm7);
            for (0..n_tr_t) |t| for (0..rows_p) |r| { y_tr_out[4][t * rows_p + r] *= sm7[r]; };
            for (0..n_ev_t) |t| for (0..rows_p) |r| { y_ev_out[4][t * rows_p + r] *= sm7[r]; };
        }
    }.go;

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
                try runProjAllArms(alloc, &sf, in_name, 3 * hidden, hidden, op_n_tr, op_n_ev, in_tr, in_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, &v62_bits, &v7_bits, &total_elems);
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
                try runProjAllArms(alloc, &sf, out_name, hidden, hidden, co_tr, co_ev, op_o_tr, op_o_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, &v62_bits, &v7_bits, &total_elems);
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
                try runProjAllArms(alloc, &sf, q_nm, hidden, hidden, op_n_tr, op_n_ev, q_tr, q_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, &v62_bits, &v7_bits, &total_elems);
                const k_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.k_proj.weight", .{li});
                try runProjAllArms(alloc, &sf, k_nm, n_kv * hd, hidden, op_n_tr, op_n_ev, k_tr, k_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, &v62_bits, &v7_bits, &total_elems);
                const v_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.v_proj.weight", .{li});
                try runProjAllArms(alloc, &sf, v_nm, n_kv * hd, hidden, op_n_tr, op_n_ev, v_tr, v_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, &v62_bits, &v7_bits, &total_elems);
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
                                .tokens = T, .n_q = n_q, .n_kv = n_kv, .head_dim = hd, .causal = true,
                                .window = if (kind == .sliding_attention) 256 else 0,
                                .rope_angles = if (kind == .sliding_attention) 64 else 32,
                                .rope_theta = if (kind == .sliding_attention) 10000.0 else 1e6,
                                .eps = eps, .positions = pos,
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
                                .tokens = T, .n_q = n_q, .n_kv = n_kv, .head_dim = hd, .causal = true,
                                .window = if (kind == .sliding_attention) 256 else 0,
                                .rope_angles = if (kind == .sliding_attention) 64 else 32,
                                .rope_theta = if (kind == .sliding_attention) 10000.0 else 1e6,
                                .eps = eps, .positions = pos,
                            },
                        );
                        @memcpy(aev[wi * T * hidden ..][0 .. T * hidden], core.out);
                    }
                    ac_tr[ai] = atr;
                    ac_ev[ai] = aev;
                }
                const o_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.self_attn.o_proj.weight", .{li});
                try runProjAllArms(alloc, &sf, o_nm, hidden, hidden, ac_tr, ac_ev, op_o_tr, op_o_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, &v62_bits, &v7_bits, &total_elems);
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
        try runProjAllArms(alloc, &sf, w1_nm, inter, hidden, fn_tr, fn_ev, w1_tr, w1_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, &v62_bits, &v7_bits, &total_elems);
        const w3_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w3.weight", .{li});
        try runProjAllArms(alloc, &sf, w3_nm, inter, hidden, fn_tr, fn_ev, w3_tr, w3_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, &v62_bits, &v7_bits, &total_elems);
        for (0..arms.len) |ai| {
            sw_tr[ai] = (try ops.swigluForward(a, w1_tr[ai], w3_tr[ai])).out;
            sw_ev[ai] = (try ops.swigluForward(a, w1_ev[ai], w3_ev[ai])).out;
        }
        const w2_nm = try std.fmt.bufPrint(&nbuf, "model.layers.{d}.feed_forward.w2.weight", .{li});
        try runProjAllArms(alloc, &sf, w2_nm, hidden, inter, sw_tr, sw_ev, w2_tr, w2_ev, n_tr_tok, n_ev_tok, cfg, v62_cid, &v62_bits, &v7_bits, &total_elems);
        for (0..arms.len) |ai| {
            const p_tr = (try ops.rmsNormForward(a, w2_tr[ai], post_ffn_nw, n_tr_tok, hidden, eps)).out;
            const p_ev = (try ops.rmsNormForward(a, w2_ev[ai], post_ffn_nw, n_ev_tok, hidden, eps)).out;
            for (0..n_tr_tok * hidden) |k| h_tr[ai][k] += p_tr[k];
            for (0..n_ev_tok * hidden) |k| h_ev[ai][k] += p_ev[k];
        }
        std.debug.print("  [E2E] layer {d:>2}/24 done\n", .{li + 1});
    }

    // Precompute BF16 reference logits on held-out windows.
    const ref_logits = try alloc.alloc([]f32, n_ev_tok);
    defer {
        for (ref_logits) |rl| alloc.free(rl);
        alloc.free(ref_logits);
    }
    const bf16_fn = try ops.rmsNormForward(alloc, h_ev[0], embed_norm, n_ev_tok, hidden, eps);
    var bf16_fn_mut = bf16_fn;
    defer bf16_fn_mut.deinit();
    for (0..n_ev_tok) |t| {
        ref_logits[t] = try alloc.alloc(f32, 128000);
        bf16MatmulMt(embed_raw, bf16_fn.out[t * hidden ..][0..hidden], 1, 128000, hidden, ref_logits[t]);
    }
    const labels = [_][]const u8{ "bf16_ref", "v6.2_ptq", "v6.2_qad", "v7_ptq  ", "v7_qad  " };
    std.debug.print("\n=== STAGE 3 RESULTS (24 layers, {d} disjoint real held-out tok, v6.2[{s}]_bpw={d:.4}, v7[{s}]_bpw={d:.4}) ===\n", .{ n_ev_tok, v62_spec.name, v62_bits / total_elems, v7_spec.name, v7_bits / total_elems });
    for (0..arms.len) |ai| {
        var fn_arm = try ops.rmsNormForward(alloc, h_ev[ai], embed_norm, n_ev_tok, hidden, eps);
        defer fn_arm.deinit();
        var nll_s: f64 = 0.0;
        var kl_s: f64 = 0.0;
        var t1_s: f64 = 0.0;
        var t5_s: f64 = 0.0;
        for (0..n_ev) |wi| {
            const m = try logitMetricsFromHidden(alloc, embed_raw, fn_arm.out[wi * T * hidden ..][0 .. T * hidden], T, hidden, 128000, splits.eval_windows[wi], ref_logits[wi * T ..][0..T]);
            nll_s += m.nll;
            kl_s += m.kl;
            t1_s += m.top1;
            t5_s += m.top5;
        }
        const nf: f64 = @floatFromInt(n_ev);
        std.debug.print("  [{s}] PPL={d:7.2} NLL={d:.4} KL={d:.5} Top1={d:5.2}% Top5={d:5.2}%\n", .{ labels[ai], @exp(nll_s / nf), nll_s / nf, kl_s / nf, t1_s / nf, t5_s / nf });
    }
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
    try std.testing.expectEqual(@as(u8, 1), try v62BaselineCidFor(v7.V7_DRAFT_U2_CODE_ID));
    try std.testing.expectEqual(@as(u8, 1), try v62BaselineCidFor(1));
    try std.testing.expectEqual(@as(u8, 9), try v62BaselineCidFor(9));
    try std.testing.expectError(error.RemovedPlainCodec, v62BaselineCidFor(v7.REMOVED_PLAIN6_CODE_ID));

    // Verify the actual hi2_v62 encode + decodeV62MatrixF32 path round-trips cleanly.
    const alloc = std.testing.allocator;
    const rows: usize = 16;
    const cols: usize = 128;
    const w = try alloc.alloc(f32, rows * cols);
    defer alloc.free(w);
    var prng = std.Random.DefaultPrng.init(0xC0DEC062);
    const rng = prng.random();
    for (w) |*x| x.* = rng.floatNorm(f32);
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
