// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Shared host/Accelerate helpers for the HI2 v6.2 / v7 real-corpus evaluators
//! (`eval_v7.zig`, `glimmer_eval.zig`, `qwen35_eval.zig`, `qwen4_eval.zig`).

const std = @import("std");
const builtin = @import("builtin");
const v6 = @import("hi2_v6");
const v62 = @import("hi2_v62");
const v7 = @import("hi2_v7");
const v7q = @import("hi2_v7_quant");
const hess = @import("hi2_hessian");
const tok_mod = @import("tokenizer");

pub const CBLAS_ROW_MAJOR: c_int = 101;
pub const CBLAS_NO_TRANS: c_int = 111;
pub const CBLAS_TRANS: c_int = 112;

pub extern "c" fn cblas_sgemm(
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

pub extern "c" fn cblas_dgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    b: [*]const f64,
    ldb: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

pub fn runParallelRows(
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

fn runParallelRanges(
    n: usize,
    min_parallel: usize,
    comptime Ctx: type,
    ctx: Ctx,
    comptime workFn: fn (Ctx, usize, usize) void,
) void {
    const workers: usize = if (n < min_parallel) 1 else @min(@as(usize, 16), std.Thread.getCpuCount() catch 1);
    if (workers <= 1) {
        workFn(ctx, 0, n);
        return;
    }
    const chunk = (n + workers - 1) / workers;
    var threads: [15]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned < workers - 1) : (spawned += 1) {
        const s = (spawned + 1) * chunk;
        if (s >= n) break;
        const e = @min(n, s + chunk);
        threads[spawned] = std.Thread.spawn(.{}, workFn, .{ ctx, s, e }) catch break;
    }
    workFn(ctx, 0, @min(n, chunk));
    for (0..spawned) |i| threads[i].join();
}

pub inline fn bf16ToF32(raw: []const u8, idx: usize) f32 {
    const bits: u16 = std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little);
    return @bitCast(@as(u32, bits) << 16);
}

pub fn decodeBf16ToF32Slice(raw: []const u8, dst: []f32) void {
    std.debug.assert(raw.len == dst.len * 2);
    const Ctx = struct { raw: []const u8, dst: []f32 };
    const work = struct {
        fn run(c: Ctx, idx0: usize, idx1: usize) void {
            for (idx0..idx1) |i| c.dst[i] = bf16ToF32(c.raw, i);
        }
    }.run;
    runParallelRanges(dst.len, 131072, Ctx, .{ .raw = raw, .dst = dst }, work);
}

pub fn decodeF16ToF32Slice(src: []const f16, dst: []f32) void {
    std.debug.assert(src.len == dst.len);
    const Ctx = struct { src: []const f16, dst: []f32 };
    const work = struct {
        fn run(c: Ctx, idx0: usize, idx1: usize) void {
            for (idx0..idx1) |i| c.dst[i] = @floatCast(c.src[i]);
        }
    }.run;
    runParallelRanges(dst.len, 131072, Ctx, .{ .src = src, .dst = dst }, work);
}

pub fn encodeF32ToF16Slice(src: []const f32, dst: []f16) void {
    for (src, dst) |v, *o| {
        o.* = @floatCast(std.math.clamp(v, -65504.0, 65504.0));
    }
}

pub fn loadF32Raw(alloc: std.mem.Allocator, raw: []const u8, is_bf16: bool) ![]f32 {
    const n = if (is_bf16) raw.len / 2 else raw.len / 4;
    const out = try alloc.alloc(f32, n);
    if (is_bf16) {
        decodeBf16ToF32Slice(raw, out);
    } else {
        for (0..n) |i| out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
    }
    return out;
}

/// `out[M, N] = x[M, K] @ w[N, K]^T` (Accelerate AMX on macOS, pure Zig fallback elsewhere).
pub fn gemmMtF32(x: []const f32, w: []const f32, m: usize, n: usize, k: usize, out: []f32) void {
    std.debug.assert(x.len >= m * k and w.len >= n * k and out.len >= m * n);
    if (builtin.os.tag == .macos) {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            @intCast(m),
            @intCast(n),
            @intCast(k),
            1.0,
            x.ptr,
            @intCast(k),
            w.ptr,
            @intCast(k),
            0.0,
            out.ptr,
            @intCast(n),
        );
        return;
    }
    for (0..m) |mi| {
        const xm = x[mi * k ..][0..k];
        for (0..n) |ni| {
            const wn = w[ni * k ..][0..k];
            var acc: f32 = 0.0;
            for (0..k) |ci| acc += xm[ci] * wn[ci];
            out[mi * n + ni] = acc;
        }
    }
}

/// `d_x[M, K] = beta * d_x[M, K] + d_y[M, N] @ w[N, K]` (Accelerate AMX on macOS).
pub fn gemmBackwardX(d_y: []const f32, w: []const f32, m: usize, n: usize, k: usize, d_x: []f32, beta: f32) void {
    std.debug.assert(d_y.len >= m * n and w.len >= n * k and d_x.len >= m * k);
    if (builtin.os.tag == .macos) {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            @intCast(m),
            @intCast(k),
            @intCast(n),
            1.0,
            d_y.ptr,
            @intCast(n),
            w.ptr,
            @intCast(k),
            beta,
            d_x.ptr,
            @intCast(k),
        );
        return;
    }
    for (0..m) |mi| {
        const dxr = d_x[mi * k ..][0..k];
        if (beta == 0.0) {
            @memset(dxr, 0.0);
        } else if (beta != 1.0) {
            for (dxr) |*v| v.* *= beta;
        }
        const dyr = d_y[mi * n ..][0..n];
        for (0..n) |ni| {
            const gv = dyr[ni];
            if (gv == 0.0) continue;
            const wr = w[ni * k ..][0..k];
            for (0..k) |ci| dxr[ci] += gv * wr[ci];
        }
    }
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

/// Exact block-diagonal FP64 Hessian `H_b = X_b^T X_b` (`[cols/blk_k, blk_k, blk_k]`).
pub fn accumHessianBlocks(alloc: std.mem.Allocator, x: []const f32, tokens: usize, cols: usize, blk_k: usize) ![]f64 {
    if (blk_k == 0 or (cols % blk_k) != 0 or x.len != tokens * cols) return error.InvalidHessianShape;
    if (builtin.os.tag == .macos) {
        const n_blk = cols / blk_k;
        const out = try alloc.alloc(f64, n_blk * blk_k * blk_k);
        errdefer alloc.free(out);
        const xb = try alloc.alloc(f64, tokens * blk_k);
        defer alloc.free(xb);
        for (0..n_blk) |bi| {
            const c0 = bi * blk_k;
            for (0..tokens) |t| {
                const src = x[t * cols + c0 ..][0..blk_k];
                const dst = xb[t * blk_k ..][0..blk_k];
                for (0..blk_k) |j| dst[j] = src[j];
            }
            const hb = out[bi * blk_k * blk_k ..][0 .. blk_k * blk_k];
            cblas_dgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                @intCast(blk_k),
                @intCast(blk_k),
                @intCast(tokens),
                1.0,
                xb.ptr,
                @intCast(blk_k),
                xb.ptr,
                @intCast(blk_k),
                0.0,
                hb.ptr,
                @intCast(blk_k),
            );
            for (0..blk_k) |i| {
                for (i + 1..blk_k) |j| hb[j * blk_k + i] = hb[i * blk_k + j];
            }
        }
        return out;
    }
    return accumHessianBlocksMt(alloc, x, tokens, cols, blk_k);
}

pub fn rmsNormRows(x: []const f32, w: ?[]const f32, tokens: usize, hidden: usize, eps: f32, out: []f32) void {
    for (0..tokens) |t| {
        const xr = x[t * hidden ..][0..hidden];
        const orow = out[t * hidden ..][0..hidden];
        var ss: f64 = 0.0;
        for (xr) |v| ss += @as(f64, v) * @as(f64, v);
        const inv: f32 = @floatCast(1.0 / @sqrt(ss / @as(f64, @floatFromInt(hidden)) + @as(f64, eps)));
        if (w) |wv| {
            for (0..hidden) |i| orow[i] = xr[i] * inv * wv[i];
        } else {
            for (0..hidden) |i| orow[i] = xr[i] * inv;
        }
    }
}

pub fn swigluInplace(gate: []const f32, up: []const f32, out: []f32) void {
    for (gate, up, out) |g, u, *o| {
        o.* = (g / (1.0 + @exp(-g))) * u;
    }
}

pub fn accumDiagSq(dst: []f64, g: []const f32, tokens: usize, dim: usize) void {
    for (0..tokens) |t| {
        const gr = g[t * dim ..][0..dim];
        for (0..dim) |d| {
            const v: f64 = gr[d];
            dst[d] += v * v;
        }
    }
}

pub fn decodeV62MatrixF32Into(
    alloc: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    enc: v62.MatrixEncoded,
    out: []f32,
) !void {
    const spec = try v6.codeSpec(cid);
    const n_rt = rows / v6.TILE_H_V6;
    const n_kt = cols / v6.TILE_W_V6;
    const n_words: usize = spec.n_words;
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
                for (0..v6.TILE_W_V6) |tc| dst[tc] = @as(f32, @floatFromInt(tile_i8[tr * v6.TILE_W_V6 + tc])) * sc;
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
}

pub fn decodeV62MatrixF32Alloc(
    alloc: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    enc: v62.MatrixEncoded,
) ![]f32 {
    const out = try alloc.alloc(f32, rows * cols);
    errdefer alloc.free(out);
    try decodeV62MatrixF32Into(alloc, cid, rows, cols, enc, out);
    return out;
}

pub const RealSplits = struct {
    train_windows: [][]u32,
    eval_windows: [][]u32,

    pub fn deinit(self: *RealSplits, alloc: std.mem.Allocator) void {
        for (self.train_windows) |w| alloc.free(w);
        for (self.eval_windows) |w| alloc.free(w);
        alloc.free(self.train_windows);
        alloc.free(self.eval_windows);
    }
};

pub const RealSplitsOpts = struct {
    check_min_size: bool = false,
    verbose_log: bool = false,
};

pub fn stripCorpusHeaders(alloc: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(alloc);
    var it = std.mem.splitScalar(u8, raw, '\n');
    var first = true;
    while (it.next()) |line| {
        if (first) {
            first = false;
            continue;
        }
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or std.mem.startsWith(u8, trimmed, "####") or std.mem.startsWith(u8, trimmed, "====")) continue;
        try out.appendSlice(alloc, line);
        try out.append(alloc, '\n');
    }
    return out.toOwnedSlice(alloc);
}

pub fn loadStratifiedRealSplits(
    alloc: std.mem.Allocator,
    io: std.Io,
    corpus_path: []const u8,
    tok: *const tok_mod.BpeTokenizer,
    n_train: usize,
    n_eval: usize,
    seq_len: usize,
    opts: RealSplitsOpts,
) !RealSplits {
    const file = try std.Io.Dir.openFileAbsolute(io, corpus_path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    const file_size: u64 = st.size;
    const total = n_train + n_eval;
    const chunk_len: usize = 8192;
    if (opts.check_min_size and file_size < total * chunk_len) return error.CorpusTooSmall;
    const stride = file_size / total;
    const buf = try alloc.alloc(u8, chunk_len);
    defer alloc.free(buf);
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
    for (0..total) |i| {
        const is_eval = (eval_list.items.len < n_eval) and
            ((i * n_eval) / total >= eval_list.items.len and (i % 3 == 2 or train_list.items.len >= n_train));
        const n_read = try file.readPositionalAll(io, buf, @as(u64, i) * stride);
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
    if (opts.verbose_log) {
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
    } else {
        std.debug.print(
            "[CORPUS] source={s} bytes={d} train={d}x{d} ({d} tok) heldout={d}x{d} ({d} tok) disjoint=true\n",
            .{
                corpus_path,
                file_size,
                train_list.items.len,
                seq_len,
                train_list.items.len * seq_len,
                eval_list.items.len,
                seq_len,
                eval_list.items.len * seq_len,
            },
        );
    }
    return .{
        .train_windows = try train_list.toOwnedSlice(alloc),
        .eval_windows = try eval_list.toOwnedSlice(alloc),
    };
}

pub fn openFileFlex(io: std.Io, path: []const u8) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, .{});
    return std.Io.Dir.cwd().openFile(io, path, .{});
}

pub fn loadTokensBinFlat(alloc: std.mem.Allocator, io: std.Io, path: []const u8, count: usize) ![]u32 {
    const f = try openFileFlex(io, path);
    defer f.close(io);
    const raw = try alloc.alloc(u8, count * 4);
    defer alloc.free(raw);
    const n = try f.readPositionalAll(io, raw, 0);
    if (n != raw.len) return error.TruncatedTokenBin;
    const out = try alloc.alloc(u32, count);
    for (0..count) |i| out[i] = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    return out;
}

pub fn loadTokenWindowsBin(alloc: std.mem.Allocator, io: std.Io, path: []const u8, n_windows: usize, seq_len: usize) ![][]u32 {
    const flat = try loadTokensBinFlat(alloc, io, path, n_windows * seq_len);
    defer alloc.free(flat);
    const wins = try alloc.alloc([]u32, n_windows);
    var built: usize = 0;
    errdefer {
        for (wins[0..built]) |w| alloc.free(w);
        alloc.free(wins);
    }
    for (0..n_windows) |wi| {
        const w = try alloc.alloc(u32, seq_len);
        @memcpy(w, flat[wi * seq_len ..][0..seq_len]);
        wins[wi] = w;
        built = wi + 1;
    }
    return wins;
}

pub const QuantProjArm = enum { bf16, v62_ptq, v7_base_ptq, v7_kfc_fish };

pub const MetalBatchHooks = struct {
    ctx: *anyopaque,
    unweighted_fn: @FieldType(v62.BatchEncoder, "encode_fn"),
    weighted_fn: v7q.TrellisBatchEncoderFn,
    supports_v7_fn: *const fn (cid: u8) bool,
};

pub const QuantProjParams = struct {
    arm: QuantProjArm,
    v62_cid: u8,
    v7_cid: u8,
    damp: f64,
    beam_width: u16,
    scale_iters: u8,
    dead_thresh: f64 = 0.0,
    compute_act_rms: bool = false,
    guard_draft_u2: bool = false,
    require_col_mult_128: bool = false,
    h_out_diag: ?[]const f64 = null,
    dead_c_tot: ?*usize = null,
    dead_r_tot: ?*usize = null,
    metal: ?MetalBatchHooks = null,
};

pub fn quantizeOneProj(
    alloc: std.mem.Allocator,
    io: std.Io,
    p: QuantProjParams,
    w_f32: []const f32,
    w_out_f32: []f32,
    rows: usize,
    cols: usize,
    x_tr: []const f32,
    n_tr_tok: usize,
    bits_tot: *f64,
    elems_tot: *f64,
    q_sec_tot: *f64,
) !void {
    const elems_f: f64 = @floatFromInt(rows * cols);
    if (p.arm == .bf16) {
        @memcpy(w_out_f32, w_f32);
        bits_tot.* += 16.0 * elems_f;
        elems_tot.* += elems_f;
        return;
    }

    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    if (p.arm == .v62_ptq) {
        const v62_batch: ?v62.BatchEncoder = if (p.metal != null and v62.batchSupportsCodec(p.v62_cid))
            .{ .ctx = p.metal.?.ctx, .encode_fn = p.metal.?.unweighted_fn }
        else
            null;
        var enc = try v62.encodeMatrixBlkWith(alloc, p.v62_cid, rows, cols, w_f32, 0, v62_batch);
        defer enc.deinit(alloc);
        const t1 = std.Io.Clock.Timestamp.now(io, .awake);
        q_sec_tot.* += @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) * 1e-9;
        bits_tot.* += @floatFromInt(enc.codes.len * 32 + enc.row_scale.len * 32 + enc.tile_code_id.len * 8);
        elems_tot.* += elems_f;
        try decodeV62MatrixF32Into(alloc, p.v62_cid, rows, cols, enc, w_out_f32);
        return;
    }

    const is_draft_u2 = p.guard_draft_u2 and (p.v7_cid == v7.V7_DRAFT_U2_CODE_ID);
    const want_h = !is_draft_u2 and (!p.require_col_mult_128 or (cols % 128) == 0);
    const h_in_blocks: ?[]f64 = if (want_h)
        try accumHessianBlocks(alloc, x_tr, n_tr_tok, cols, 128)
    else
        null;
    defer if (h_in_blocks) |hb| alloc.free(hb);

    const act_rms: ?[]f64 = if (p.compute_act_rms) blk: {
        const buf = try alloc.alloc(f64, cols);
        @memset(buf, 0.0);
        for (0..n_tr_tok) |t| {
            const xr = x_tr[t * cols ..][0..cols];
            for (xr, 0..) |xv, c| buf[c] += @as(f64, xv) * @as(f64, xv);
        }
        for (buf) |*v| v.* = @sqrt(v.* / @as(f64, @floatFromInt(n_tr_tok)));
        break :blk buf;
    } else null;
    defer if (act_rms) |ar| alloc.free(ar);

    if (p.arm == .v7_kfc_fish) {
        if (act_rms) |ar| {
            if (p.dead_c_tot) |dct| {
                const dm = try alloc.alloc(bool, cols);
                defer alloc.free(dm);
                dct.* += hess.detectDeadNeurons(ar, p.dead_thresh, dm);
            }
        }
        if (p.dead_r_tot) |drt| {
            for (0..rows) |r| {
                var ss: f64 = 0.0;
                const wr = w_f32[r * cols ..][0..cols];
                for (wr) |xv| ss += @as(f64, xv) * @as(f64, xv);
                if (@sqrt(ss / @as(f64, @floatFromInt(cols))) < p.dead_thresh) drt.* += 1;
            }
        }
    }

    const use_metal = (p.metal != null and p.beam_width == 128 and p.metal.?.supports_v7_fn(p.v7_cid));
    const opts = v7q.QuantizeOptionsV7{
        .cid = p.v7_cid,
        .rot_in = 128,
        .h_in_blocks = h_in_blocks,
        .h_out_diag = if (p.arm == .v7_kfc_fish) p.h_out_diag else null,
        .act_rms = if (p.arm == .v7_kfc_fish) act_rms else null,
        .dead_neuron_rms_thresh = if (p.arm == .v7_kfc_fish) p.dead_thresh else 0.0,
        .damp = p.damp,
        .beam_width = p.beam_width,
        .use_ldlq = !is_draft_u2,
        .hessian_weighted = !is_draft_u2,
        .scale_grid_init = (p.v7_cid == v7.V7_W4NL_PERM_CODE_ID or p.v7_cid == v6.PLAIN8_CODE_ID),
        .scale_iters = if (is_draft_u2) 0 else p.scale_iters,
        .trellis_batch_fn = if (use_metal) p.metal.?.weighted_fn else null,
        .trellis_batch_ctx = if (use_metal) p.metal.?.ctx else null,
    };
    var enc = try v7q.quantizeMatrixV7(alloc, opts, @intCast(rows), @intCast(cols), w_f32);
    const t1 = std.Io.Clock.Timestamp.now(io, .awake);
    defer enc.deinit(alloc);
    q_sec_tot.* += @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) * 1e-9;
    bits_tot.* += (try enc.effectiveBpw()) * elems_f;
    elems_tot.* += elems_f;
    const dq = try v7q.dequantizeMatrixV7(alloc, enc);
    defer alloc.free(dq);
    for (dq, 0..) |v, i| w_out_f32[i] = @floatCast(v);
}
