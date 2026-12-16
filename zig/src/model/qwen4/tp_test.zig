const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const qwen4_cfg = @import("config.zig");
const pack_qwen4 = @import("pack.zig");
const pack_qwen4_test = @import("pack_test.zig");
const runner = @import("runner.zig");

const Qwen4Engine = runner.Qwen4Engine;
const Qwen4ShardingPlan = runner.Qwen4ShardingPlan;

fn cosineSimF32(a: []const f32, b: []const f32) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |x, y| {
        const fx: f64 = x;
        const fy: f64 = y;
        dot += fx * fy;
        na += fx * fx;
        nb += fy * fy;
    }
    if (na <= 0.0 or nb <= 0.0) return 0.0;
    return dot / (@sqrt(na) * @sqrt(nb));
}

fn evalBlobExpertCpu(
    allocator: std.mem.Allocator,
    blob: []const u8,
    expert_idx: usize,
    x_f16: []const u16,
    m_tokens: usize,
    mode: hi2_v5.EvalModeV5,
    out_f16: []u16,
) !void {
    const hdr: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(blob.ptr));
    if (expert_idx >= hdr.num_experts) return error.OutOfBounds;
    const recs: [*]const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(blob.ptr + @sizeOf(hi2_v5.Hi2V5BlobHeader)));
    const rec = recs[expert_idx];

    const g_r: usize = (rec.r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
    const kfirst_bo: [*]const u32 = @ptrCast(@alignCast(blob.ptr + @as(usize, @intCast(rec.block_off_off))));
    const bnb = blob.ptr + @as(usize, @intCast(rec.block_nbits_off));
    const kfirst_codes: [*]const u32 = @ptrCast(@alignCast(blob.ptr + @as(usize, @intCast(rec.codes_off))));
    const row_scale: [*]const f32 = @ptrCast(@alignCast(blob.ptr + @as(usize, @intCast(rec.row_scale_off))));

    // Convert K-first codes (`w * 64 + lr`) back to row-first (`lr * wr + w`) for `evalHi2V5LinearCpuF64`.
    const total_words: usize = kfirst_bo[g_r];
    const rowfirst_codes = try allocator.alloc(u32, total_words);
    defer allocator.free(rowfirst_codes);
    for (0..g_r) |g| {
        const wr = try hi2_v5.rowWordsV5(rec.k_cols, bnb[g]);
        const src_blk = kfirst_codes[kfirst_bo[g]..kfirst_bo[g + 1]];
        const dst_blk = rowfirst_codes[kfirst_bo[g]..kfirst_bo[g + 1]];
        for (0..hi2_v5.ROW_GROUP) |lr| {
            for (0..wr) |wi| {
                dst_blk[lr * wr + wi] = src_blk[wi * hi2_v5.ROW_GROUP + lr];
            }
        }
    }

    var col_scale_opt: ?[]u16 = null;
    defer if (col_scale_opt) |cs| allocator.free(cs);
    if (rec.inv_col_scale_off != 0) {
        const inv_ics: [*]const u16 = @ptrCast(@alignCast(blob.ptr + @as(usize, @intCast(rec.inv_col_scale_off))));
        const cs = try allocator.alloc(u16, rec.k_cols);
        for (0..rec.k_cols) |ci| {
            const inv_v = util.common.f16BitsToF32(inv_ics[ci]);
            const v: f16 = @floatCast(1.0 / inv_v);
            cs[ci] = @bitCast(v);
        }
        col_scale_opt = cs;
    }

    const cb2: [4]i8 = .{
        @bitCast(@as(u8, @truncate(rec.cb2_i8 & 0xFF))),
        @bitCast(@as(u8, @truncate((rec.cb2_i8 >> 8) & 0xFF))),
        @bitCast(@as(u8, @truncate((rec.cb2_i8 >> 16) & 0xFF))),
        @bitCast(@as(u8, @truncate((rec.cb2_i8 >> 24) & 0xFF))),
    };
    var cb3: [8]i8 = undefined;
    for (0..4) |i| {
        cb3[i] = @bitCast(@as(u8, @truncate((rec.cb3_i8_neg >> @intCast(i * 8)) & 0xFF)));
        cb3[4 + i] = @bitCast(@as(u8, @truncate((rec.cb3_i8_pos >> @intCast(i * 8)) & 0xFF)));
    }
    var cb4: [16]i8 = undefined;
    for (0..4) |w| {
        for (0..4) |b| {
            cb4[w * 4 + b] = @bitCast(@as(u8, @truncate((rec.cb4_i8[w] >> @intCast(b * 8)) & 0xFF)));
        }
    }

    const raw = hi2_v5.RawHi2V5Tensor{
        .r_total = rec.r_total,
        .k_cols = rec.k_cols,
        .rot_in = rec.rot_in,
        .rot_out = rec.rot_out,
        .codes = rowfirst_codes,
        .block_off = kfirst_bo[0 .. g_r + 1],
        .block_nbits = bnb[0..g_r],
        .row_scale = row_scale[0..rec.r_total],
        .col_scale = col_scale_opt,
        .cb2_i8 = cb2,
        .cb3_i8 = cb3,
        .cb4_i8 = cb4,
        .col_off = rec.col_off,
        .row_off = rec.row_off,
    };
    try hi2_v5.evalHi2V5LinearCpuF64(allocator, raw, x_f16, @intCast(m_tokens), mode, out_f16, null);
}

fn makeSyntheticMultiExpertBlob(
    allocator: std.mem.Allocator,
    r_total: u32,
    k_cols: u32,
    n_experts: usize,
    rot_in: u16,
    rot_out: u16,
    blk_nb_pattern: []const u8,
    seed_init: u32,
) ![]u8 {
    const g_r: usize = (r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
    var rng: u32 = seed_init;

    var slices = try allocator.alloc(hi2_v5.RepackedV5Slice, n_experts);
    var inited: usize = 0;
    errdefer {
        for (slices[0..inited]) |*sl| sl.deinit();
        allocator.free(slices);
    }

    const bnb = try allocator.alloc(u8, g_r);
    defer allocator.free(bnb);
    for (0..g_r) |g| bnb[g] = blk_nb_pattern[g % blk_nb_pattern.len];

    const bo = try allocator.alloc(u32, g_r + 1);
    defer allocator.free(bo);
    const rs = try allocator.alloc(f32, r_total);
    defer allocator.free(rs);
    const cs = try allocator.alloc(u16, k_cols);
    defer allocator.free(cs);
    const tmp_row = try allocator.alloc(u8, k_cols);
    defer allocator.free(tmp_row);

    for (0..n_experts) |e| {
        for (rs, 0..) |*v, r| {
            const m = @as(f32, @floatFromInt((pack_qwen4_test.xs32(&rng) % 80) + 10)) * 0.0005;
            v.* = if (((r + e) % 3) == 0) -m else m;
        }
        for (cs) |*c| {
            const h: f16 = @floatCast(0.8 + 0.01 * @as(f64, @floatFromInt(pack_qwen4_test.xs32(&rng) % 35)));
            c.* = @bitCast(h);
        }

        var codes = std.ArrayList(u32).empty;
        defer codes.deinit(allocator);
        var cur_w: u32 = 0;
        for (0..g_r) |g| {
            bo[g] = cur_w;
            const nb = bnb[g];
            const wr = try hi2_v5.rowWordsV5(k_cols, nb);
            const ws = try allocator.alloc(u32, wr);
            defer allocator.free(ws);
            for (0..hi2_v5.ROW_GROUP) |_| {
                if (nb == 8) {
                    for (tmp_row) |*dst| {
                        const q: i8 = @intCast(@as(i32, @intCast(pack_qwen4_test.xs32(&rng) % 255)) - 127);
                        dst.* = @bitCast(q);
                    }
                } else {
                    const mod: u32 = @as(u32, 1) << @intCast(nb);
                    for (tmp_row) |*dst| dst.* = @intCast(pack_qwen4_test.xs32(&rng) % mod);
                }
                try hi2_v5.packCodesV5(tmp_row, nb, ws);
                try codes.appendSlice(allocator, ws);
                cur_w += wr;
            }
        }
        bo[g_r] = cur_w;

        const raw = hi2_v5.RawHi2V5Tensor{
            .r_total = r_total,
            .k_cols = k_cols,
            .rot_in = rot_in,
            .rot_out = rot_out,
            .codes = codes.items,
            .block_off = bo,
            .block_nbits = bnb,
            .row_scale = rs,
            .col_scale = cs,
        };
        slices[e] = try hi2_v5.repackHi2V5Slice(allocator, raw);
        inited = e + 1;
    }

    const blob = try hi2_v5.packHi2V5BlobFromSlices(allocator, slices);
    for (slices[0..inited]) |*sl| sl.deinit();
    allocator.free(slices);
    return blob;
}

fn collectTpPromptTokens(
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

pub fn runTestQwen4Tp(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_ids: []const u32,
    out: anytype,
) !void {
    const w_u32: u32 = @intCast(gpu_ids.len);
    if (w_u32 != 2 and w_u32 != 4) {
        try out.print("[SKIP] qwen4_tp requires --tp 2 or 4 (got {d} GPUs)\n", .{w_u32});
        return;
    }
    if (topo.num_gpus < w_u32) return error.InvalidGpu;

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_qwen4_tp");
    defer {
        inline for (.{ "config.json", "model.safetensors", "model.hix2pack" }) |fname| {
            if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ tmp_dir, fname }, 0)) |p| {
                defer allocator.free(p);
                _ = linux.unlink(p.ptr);
            } else |_| {}
        }
        if (allocator.allocSentinel(u8, tmp_dir.len, 0)) |dz| {
            defer allocator.free(dz);
            @memcpy(dz, tmp_dir);
            _ = linux.rmdir(dz.ptr);
        } else |_| {}
        allocator.free(tmp_dir);
    }
    const pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{tmp_dir});
    defer allocator.free(pack_path);

    const synth_vocab: usize = if (w_u32 == 4) 256 else 128;
    const synth_inter: usize = if (w_u32 == 4) 512 else 256;
    try pack_qwen4_test.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, synth_vocab, synth_inter, 16, 4);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

    const prompt = [_]u32{ 5, 19, 42, 7, 99 };
    const n_dec: usize = 3;
    var ref_toks: [1 + n_dec]u32 = undefined;
    const ref_pf_logits = try allocator.alloc(f32, synth_vocab);
    defer allocator.free(ref_pf_logits);
    const ref_dc_logits = try allocator.alloc(f32, synth_vocab);
    defer allocator.free(ref_dc_logits);

    // 1. TP=1 reference on GPU 0
    {
        var eng1 = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-tp-ref",
            .ple_storage = .ram,
            .enable_megakernel = false,
        });
        defer eng1.deinit();

        const sl0 = &eng1.slots[0];
        try eng1.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);
        ref_toks[0] = try eng1.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 4, .temperature = 0.0 });
        try eng1.copyOutFullLogits(ref_pf_logits, 0);
        try sl0.history.append(allocator, ref_toks[0]);

        for (0..n_dec) |di| {
            const cur = sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len];
            ref_toks[1 + di] = try eng1.forwardChunk(sl0, cur, @intCast(prompt.len + di), true, .{ .max_tokens = 4, .temperature = 0.0 });
            if (di == 0) try eng1.copyOutFullLogits(ref_dc_logits, 0);
            try sl0.history.append(allocator, ref_toks[1 + di]);
        }
    }

    // 2. TP=w non-mega under test (populates rk.scratch.logits for full-vocab cosine validation)
    var tp_toks: [1 + n_dec]u32 = undefined;
    const tp_pf_logits = try allocator.alloc(f32, synth_vocab);
    defer allocator.free(tp_pf_logits);
    const tp_dc_logits = try allocator.alloc(f32, synth_vocab);
    defer allocator.free(tp_dc_logits);

    {
        var eng_tp = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-tp-dut",
            .ple_storage = .ram,
            .enable_megakernel = false,
        }, w_u32, topo, gpu_ids, null);
        defer eng_tp.deinit();

        if (eng_tp.snapshotMetrics().tp_world != w_u32) return error.VerificationFailed;

        const sl0 = &eng_tp.slots[0];
        try eng_tp.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);
        tp_toks[0] = try eng_tp.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 4, .temperature = 0.0 });
        try eng_tp.copyOutFullLogits(tp_pf_logits, 0);
        try sl0.history.append(allocator, tp_toks[0]);

        for (0..n_dec) |di| {
            const cur = sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len];
            tp_toks[1 + di] = try eng_tp.forwardChunk(sl0, cur, @intCast(prompt.len + di), true, .{ .max_tokens = 4, .temperature = 0.0 });
            if (di == 0) try eng_tp.copyOutFullLogits(tp_dc_logits, 0);
            try sl0.history.append(allocator, tp_toks[1 + di]);
        }
    }

    const pf_cos = cosineSimF32(ref_pf_logits, tp_pf_logits);
    const dc_cos = cosineSimF32(ref_dc_logits, tp_dc_logits);
    var ref_dc_sq: f64 = 0.0;
    for (ref_dc_logits) |v| {
        const fv: f64 = v;
        ref_dc_sq += fv * fv;
    }
    const ref_dc_rms: f64 = if (ref_dc_logits.len > 0) @sqrt(ref_dc_sq / @as(f64, @floatFromInt(ref_dc_logits.len))) else 0.0;
    const expected_quant_sigma: f64 = @sqrt(2.0 * @max(0.0, 1.0 - dc_cos)) * ref_dc_rms;
    const near_tie_limit: f64 = @max(0.15, 3.5 * expected_quant_sigma);

    const exact_tok_match = std.mem.eql(u32, &ref_toks, &tp_toks);
    const near_tie_margin: f32 = if (!exact_tok_match and tp_toks[0] == ref_toks[0])
        (ref_dc_logits[ref_toks[1]] - ref_dc_logits[tp_toks[1]])
    else
        0.0;
    const ref_rank_in_tp: usize = blk: {
        const ref_score = tp_dc_logits[ref_toks[1]];
        var better: usize = 0;
        for (tp_dc_logits) |v| {
            if (v > ref_score) better += 1;
        }
        break :blk better + 1;
    };
    const tok_ok = exact_tok_match or
        (tp_toks[0] == ref_toks[0] and pf_cos >= 0.995 and dc_cos >= 0.995 and
        @as(f64, near_tie_margin) <= near_tie_limit and ref_rank_in_tp <= 3);

    if (!(pf_cos >= 0.995) or !(dc_cos >= 0.995) or !tok_ok) {
        try out.print(
            "[FAIL] qwen4_tp (tp={d}): pf_cos={d:.6} dc_cos={d:.6} margin={d:.6} sigma={d:.4} ref_rank_in_tp={d} ref_toks={any} tp_toks={any}\n",
            .{ w_u32, pf_cos, dc_cos, near_tie_margin, expected_quant_sigma, ref_rank_in_tp, ref_toks, tp_toks },
        );
        return error.VerificationFailed;
    }

    // 3. TP=w megakernel parity check (bit-exact greedy tokens against Pass 2 non-mega)
    var tp_mega_toks: [1 + n_dec]u32 = undefined;
    var mega_steps_exec: u64 = 0;
    {
        var eng_tp_mega = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-tp-mega",
            .ple_storage = .ram,
            .enable_megakernel = true,
        }, w_u32, topo, gpu_ids, null);
        defer eng_tp_mega.deinit();

        const sl0 = &eng_tp_mega.slots[0];
        try eng_tp_mega.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);
        tp_mega_toks[0] = try eng_tp_mega.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 4, .temperature = 0.0 });
        try sl0.history.append(allocator, tp_mega_toks[0]);

        for (0..n_dec) |di| {
            const cur = sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len];
            tp_mega_toks[1 + di] = try eng_tp_mega.forwardChunk(sl0, cur, @intCast(prompt.len + di), true, .{ .max_tokens = 4, .temperature = 0.0 });
            try sl0.history.append(allocator, tp_mega_toks[1 + di]);
        }
        mega_steps_exec = eng_tp_mega.snapshotMetrics().total_megakernel_steps;
    }

    const no_mega_env = if (std.c.getenv("HIX2_QWEN4_NO_MEGA")) |raw|
        std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")
    else
        false;
    const mega_tok_match = std.mem.eql(u32, &tp_toks, &tp_mega_toks);
    const mega_step_ok = no_mega_env or (mega_steps_exec >= n_dec);
    if (!mega_tok_match or !mega_step_ok) {
        try out.print(
            "[FAIL] qwen4_tp mega parity (tp={d}): mega_steps={d} tp_toks={any} tp_mega_toks={any}\n",
            .{ w_u32, mega_steps_exec, tp_toks, tp_mega_toks },
        );
        return error.VerificationFailed;
    }

    if (exact_tok_match) {
        try out.print(
            "[PASS] qwen4_tp (tp={d}, pf_cos={d:.6}, dc_cos={d:.6}, 4/4 greedy + mega parity={d},{d},{d},{d}, mega_steps={d})\n",
            .{ w_u32, pf_cos, dc_cos, tp_toks[0], tp_toks[1], tp_toks[2], tp_toks[3], mega_steps_exec },
        );
    } else {
        try out.print(
            "[PASS] qwen4_tp (tp={d}, pf_cos={d:.6}, dc_cos={d:.6}, near_tie_margin={d:.6}, sigma={d:.4}, ref_rank_in_tp={d}, tp==mega={any}, mega_steps={d})\n",
            .{ w_u32, pf_cos, dc_cos, near_tie_margin, expected_quant_sigma, ref_rank_in_tp, tp_mega_toks, mega_steps_exec },
        );
    }

    // 4. Flash-Next dimensions (H=2560, R_hc=320, h_q=24, h_v=48, inter=640, HI2 v6.1 + MTP K=5 verify_megakernel) TP=4 parity
    if (w_u32 == 4) {
        const fn_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_qwen4_tp_fn");
        defer {
            inline for (.{ "config.json", "model.safetensors", "mtp.safetensors", "model.hix2pack" }) |fname| {
                if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ fn_dir, fname }, 0)) |p| {
                    defer allocator.free(p);
                    _ = linux.unlink(p.ptr);
                } else |_| {}
            }
            if (allocator.allocSentinel(u8, fn_dir.len, 0)) |dz| {
                defer allocator.free(dz);
                @memcpy(dz, fn_dir);
                _ = linux.rmdir(dz.ptr);
            } else |_| {}
            allocator.free(fn_dir);
        }
        const fn_pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{fn_dir});
        defer allocator.free(fn_pack_path);
        const fn_mtp_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{fn_dir});
        defer allocator.free(fn_mtp_path);

        const fn_vocab: usize = 256;
        const fn_inter: usize = 640;
        try pack_qwen4_test.writeSyntheticQwen4V61FlashNextSafetensors(allocator, fn_dir, fn_vocab, fn_inter, 16, 4);
        _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, fn_dir, fn_pack_path, false, out);
        try pack_qwen4_test.writeSyntheticQwen4MtpSafetensorsEx(allocator, fn_dir, "mtp.safetensors", fn_inter, 16, 0xF1A5, 2560, 320, 24);

        const fn_gen: u32 = 10;
        const fn_prompt = [_]u32{ 5, 19, 42, 7, 99, 13, 27, 61 };

        // 4a. TP=1 reference logits for Flash-Next dims
        const fn_ref_pf = try allocator.alloc(f32, fn_vocab);
        defer allocator.free(fn_ref_pf);
        const fn_ref_dc = try allocator.alloc(f32, fn_vocab);
        defer allocator.free(fn_ref_dc);
        {
            var eng_fn1 = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, fn_pack_path, .{
                .max_seq_len = 64,
                .max_chunk = 32,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-fn-ref",
                .ple_storage = .ram,
                .enable_megakernel = false,
                .speculator_mode = .none,
            });
            defer eng_fn1.deinit();
            const sl0 = &eng_fn1.slots[0];
            try eng_fn1.zeroSlotState(sl0);
            try sl0.history.appendSlice(allocator, &fn_prompt);
            const t0 = try eng_fn1.forwardChunk(sl0, &fn_prompt, 0, true, .{ .max_tokens = 4, .temperature = 0.0 });
            try eng_fn1.copyOutFullLogits(fn_ref_pf, 0);
            try sl0.history.append(allocator, t0);
            _ = try eng_fn1.forwardChunk(sl0, sl0.history.items[sl0.history.items.len - 1 ..], @intCast(fn_prompt.len), true, .{ .max_tokens = 4, .temperature = 0.0 });
            try eng_fn1.copyOutFullLogits(fn_ref_dc, 0);
        }

        // 4b. TP=4 eager baseline (logits vs TP=1 + 10-token sequence)
        const fn_tp_pf = try allocator.alloc(f32, fn_vocab);
        defer allocator.free(fn_tp_pf);
        const fn_tp_dc = try allocator.alloc(f32, fn_vocab);
        defer allocator.free(fn_tp_dc);
        var fn_eager_toks: []u32 = &.{};
        {
            var eng_fn_eager = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, fn_pack_path, .{
                .max_seq_len = 64,
                .max_chunk = 32,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-fn-tp-eager",
                .ple_storage = .ram,
                .enable_megakernel = false,
                .speculator_mode = .none,
            }, w_u32, topo, gpu_ids, null);
            defer eng_fn_eager.deinit();
            {
                const sl0 = &eng_fn_eager.slots[0];
                try eng_fn_eager.zeroSlotState(sl0);
                try sl0.history.appendSlice(allocator, &fn_prompt);
                const t0 = try eng_fn_eager.forwardChunk(sl0, &fn_prompt, 0, true, .{ .max_tokens = 4, .temperature = 0.0 });
                try eng_fn_eager.copyOutFullLogits(fn_tp_pf, 0);
                try sl0.history.append(allocator, t0);
                _ = try eng_fn_eager.forwardChunk(sl0, sl0.history.items[sl0.history.items.len - 1 ..], @intCast(fn_prompt.len), true, .{ .max_tokens = 4, .temperature = 0.0 });
                try eng_fn_eager.copyOutFullLogits(fn_tp_dc, 0);
            }
            const fn_pf_cos = cosineSimF32(fn_ref_pf, fn_tp_pf);
            const fn_dc_cos = cosineSimF32(fn_ref_dc, fn_tp_dc);
            if (!(fn_pf_cos >= 0.995) or !(fn_dc_cos >= 0.995)) {
                try out.print("[FAIL] qwen4_tp flash_next eager logits: pf_cos={d:.6} dc_cos={d:.6}\n", .{ fn_pf_cos, fn_dc_cos });
                return error.VerificationFailed;
            }
            fn_eager_toks = try collectTpPromptTokens(allocator, eng_fn_eager, &fn_prompt, fn_gen);
        }
        defer allocator.free(fn_eager_toks);

        // 4c. TP=4 decode megakernel parity
        var fn_mega_steps: u64 = 0;
        const fn_mega_toks = blk_m: {
            var eng_fn_mega = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, fn_pack_path, .{
                .max_seq_len = 64,
                .max_chunk = 32,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-fn-tp-mega",
                .ple_storage = .ram,
                .enable_megakernel = true,
                .speculator_mode = .none,
            }, w_u32, topo, gpu_ids, null);
            defer eng_fn_mega.deinit();
            const res = try collectTpPromptTokens(allocator, eng_fn_mega, &fn_prompt, fn_gen);
            fn_mega_steps = eng_fn_mega.snapshotMetrics().total_megakernel_steps;
            break :blk_m res;
        };
        defer allocator.free(fn_mega_toks);
        if (!std.mem.eql(u32, fn_eager_toks, fn_mega_toks) or (!no_mega_env and fn_mega_steps == 0)) {
            try out.print(
                "[FAIL] qwen4_tp flash_next decode_mega parity (tp=4): mega_steps={d}\n  eager={any}\n  mega ={any}\n",
                .{ fn_mega_steps, fn_eager_toks, fn_mega_toks },
            );
            return error.VerificationFailed;
        }

        // 4d. TP=4 MTP K=5 (m=6) + verify_megakernel parity
        var fn_vm_steps: u64 = 0;
        var fn_spec_steps: u64 = 0;
        const fn_vm_toks = blk_v: {
            var eng_fn_vm = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, fn_pack_path, .{
                .max_seq_len = 64,
                .max_chunk = 32,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-fn-tp-vm",
                .ple_storage = .ram,
                .enable_megakernel = true,
                .speculator_mode = .mtp,
                .mtp_model_path = fn_mtp_path,
            }, w_u32, topo, gpu_ids, null);
            defer eng_fn_vm.deinit();
            if ((!no_mega_env and eng_fn_vm.verify_mega_worker == null) or eng_fn_vm.mtp == null) return error.VerificationFailed;
            for (eng_fn_vm.mtp.?.slots) |*ms| {
                ms.sched.max_draft = 5;
                ms.sched.probe_k = 5;
                ms.sched.ema_accept = 1.0;
            }
            const res = try collectTpPromptTokens(allocator, eng_fn_vm, &fn_prompt, fn_gen);
            fn_vm_steps = if (eng_fn_vm.verify_mega_worker) |vmw| vmw.steps_executed else 0;
            fn_spec_steps = eng_fn_vm.total_spec_steps;
            break :blk_v res;
        };
        defer allocator.free(fn_vm_toks);
        if (!std.mem.eql(u32, fn_eager_toks, fn_vm_toks) or (!no_mega_env and fn_vm_steps == 0) or fn_spec_steps == 0) {
            try out.print(
                "[FAIL] qwen4_tp flash_next verify_mega parity (tp=4): vm_steps={d} spec_steps={d}\n  eager={any}\n  vm   ={any}\n",
                .{ fn_vm_steps, fn_spec_steps, fn_eager_toks, fn_vm_toks },
            );
            return error.VerificationFailed;
        }

        try out.print(
            "[PASS] qwen4_tp flash_next (H=2560 R_hc=320 v6.1 tp=4 eager==decode_mega==verify_mega_m6 {d}/{d}, mega_steps={d}, vm_steps={d}, spec_steps={d})\n",
            .{ fn_gen, fn_gen, fn_mega_steps, fn_vm_steps, fn_spec_steps },
        );

        // 4e. TP=4 Flash-Next + QSA RAM Offloading (kv_resident_tokens=32, MTP K=5 verify_megakernel)
        var eng_fn_stream = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, fn_pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 16,
            .max_active_seqs = 2,
            .ple_storage = .ram,
            .kv_resident_tokens = 32,
            .kv_host_tokens = 128,
            .enable_graphs = true,
            .enable_megakernel = !no_mega_env,
            .speculator_mode = .mtp,
            .mtp_model_path = fn_mtp_path,
        }, w_u32, topo, gpu_ids, null);
        defer eng_fn_stream.deinit();
        if (eng_fn_stream.qsa_kvstream == null or eng_fn_stream.mtp == null) return error.VerificationFailed;
        for (eng_fn_stream.mtp.?.slots) |*ms| {
            ms.sched.max_draft = 5;
            ms.sched.probe_k = 5;
            ms.sched.ema_accept = 1.0;
        }
        const fn_stream_toks = try collectTpPromptTokens(allocator, eng_fn_stream, &fn_prompt, fn_gen);
        defer allocator.free(fn_stream_toks);
        eng_fn_stream.syncQsaStreamStatsAndCheckOverflow();
        if (!std.mem.eql(u32, fn_eager_toks, fn_stream_toks) or eng_fn_stream.qsa_kvstream.?.stats.overflow_events != 0) {
            try out.print("[FAIL] qwen4_tp flash_next_kvstream parity (tp=4): ov={d}\n  eager={any}\n  stream={any}\n", .{
                eng_fn_stream.qsa_kvstream.?.stats.overflow_events, fn_eager_toks, fn_stream_toks,
            });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_tp flash_next_kvstream (tp=4 exact={d}/{d}, ov=0)\n", .{ fn_gen, fn_gen });
    }
}

// ---------------------------------------------------------------------------
// Host Unit Tests
// ---------------------------------------------------------------------------

test "Qwen4ShardingPlan GDN/QSA/MoE/LM_head math across tp=1,2,4" {
    const mc = qwen4_cfg.defaultModelConfig();

    const sh1 = try Qwen4ShardingPlan.init(&mc, 1, 0);
    try std.testing.expectEqual(@as(u32, 16), sh1.h_k_local);
    try std.testing.expectEqual(@as(u32, 32), sh1.h_v_local);
    try std.testing.expectEqual(@as(u32, 8192), sh1.c_gdn_local);
    try std.testing.expectEqual(@as(u32, 16), sh1.h_q_local);
    try std.testing.expectEqual(@as(u32, 2), sh1.h_kv_local);
    try std.testing.expect(!sh1.shard_qsa_kv);
    try std.testing.expectEqual(@as(u32, 512), sh1.inter_local);
    try std.testing.expectEqual(@as(u32, 512), sh1.sh_inter_local);
    try std.testing.expectEqual(@as(u32, 0), sh1.vocab_start);
    try std.testing.expectEqual(mc.vocab_size, sh1.vocab_local);

    // TP=2: h_kv=2 is divisible by 2 so QSA KV is sharded
    var sum_vocab_2: u32 = 0;
    for (0..2) |r| {
        const rk: u32 = @intCast(r);
        const sh = try Qwen4ShardingPlan.init(&mc, 2, rk);
        try std.testing.expectEqual(@as(u32, 8), sh.h_k_local);
        try std.testing.expectEqual(@as(u32, 16), sh.h_v_local);
        try std.testing.expectEqual(@as(u32, 4096), sh.c_gdn_local);
        try std.testing.expectEqual(rk * 1024, sh.gdn_q_row_off);
        try std.testing.expectEqual(2048 + rk * 1024, sh.gdn_k_row_off);
        try std.testing.expectEqual(4096 + rk * 2048, sh.gdn_v_row_off);
        try std.testing.expectEqual(rk * 2048, sh.gdn_out_k_lo);
        try std.testing.expectEqual(rk * 16, sh.gdn_hv_lo);

        try std.testing.expectEqual(@as(u32, 8), sh.h_q_local);
        try std.testing.expect(sh.shard_qsa_kv);
        try std.testing.expectEqual(@as(u32, 1), sh.h_kv_local);
        try std.testing.expectEqual(rk * 4096, sh.qsa_q_row_off);
        try std.testing.expectEqual(rk * 256, sh.qsa_kv_row_off);
        try std.testing.expectEqual(rk * 2048, sh.qsa_o_k_lo);

        try std.testing.expectEqual(@as(u32, 256), sh.inter_local);
        try std.testing.expectEqual(rk * 256, sh.moe_w13_part_off);
        try std.testing.expectEqual(rk * 256, sh.moe_w2_k_lo);
        try std.testing.expectEqual(@as(u32, 256), sh.sh_inter_local);
        try std.testing.expectEqual(rk * 256, sh.moe_sh_off);

        try std.testing.expectEqual(sum_vocab_2, sh.vocab_start);
        try std.testing.expectEqual(@as(u32, 0), sh.vocab_start % 64);
        sum_vocab_2 += sh.vocab_local;
    }
    try std.testing.expectEqual(mc.vocab_size, sum_vocab_2);

    // TP=4: h_kv=2 divides 4 -> QSA KV head paired (ranks 0,1 -> head 0; ranks 2,3 -> head 1)
    var sum_vocab_4: u32 = 0;
    for (0..4) |r| {
        const rk: u32 = @intCast(r);
        const sh = try Qwen4ShardingPlan.init(&mc, 4, rk);
        try std.testing.expectEqual(@as(u32, 4), sh.h_k_local);
        try std.testing.expectEqual(@as(u32, 8), sh.h_v_local);
        try std.testing.expectEqual(@as(u32, 2048), sh.c_gdn_local);
        try std.testing.expectEqual(rk * 512, sh.gdn_q_row_off);
        try std.testing.expectEqual(2048 + rk * 512, sh.gdn_k_row_off);
        try std.testing.expectEqual(4096 + rk * 1024, sh.gdn_v_row_off);

        try std.testing.expectEqual(@as(u32, 4), sh.h_q_local);
        try std.testing.expect(sh.shard_qsa_kv);
        try std.testing.expectEqual(@as(u32, 1), sh.h_kv_local);
        try std.testing.expectEqual((rk / 2) * 256, sh.qsa_kv_row_off);
        try std.testing.expectEqual(rk * 1024, sh.qsa_o_k_lo);

        try std.testing.expectEqual(@as(u32, 128), sh.inter_local);
        try std.testing.expectEqual(@as(u32, 128), sh.max_inter_local);
        try std.testing.expectEqual(rk * 128, sh.moe_w13_part_off);
        try std.testing.expectEqual(@as(u32, 128), sh.sh_inter_local);
        try std.testing.expectEqual(@as(u32, 128), sh.max_sh_inter_local);

        try std.testing.expectEqual(sum_vocab_4, sh.vocab_start);
        try std.testing.expectEqual(@as(u32, 0), sh.vocab_start % 64);
        sum_vocab_4 += sh.vocab_local;
    }
    try std.testing.expectEqual(mc.vocab_size, sum_vocab_4);

    // Invalid TP arguments
    try std.testing.expectError(error.InvalidTpWorld, Qwen4ShardingPlan.init(&mc, 3, 0));
    try std.testing.expectError(error.InvalidTpRank, Qwen4ShardingPlan.init(&mc, 2, 2));

    // Uneven vocab alignment check (`vocab=1000`, `tp=2`, `rot_out=1`) -> 512 + 488
    const l0 = try Qwen4ShardingPlan.computeVocabShard(1000, 2, 0, 1);
    const l1 = try Qwen4ShardingPlan.computeVocabShard(1000, 2, 1, 1);
    try std.testing.expectEqual(@as(u32, 0), l0.vocab_start);
    try std.testing.expectEqual(@as(u32, 512), l0.vocab_local);
    try std.testing.expectEqual(@as(u32, 512), l1.vocab_start);
    try std.testing.expectEqual(@as(u32, 488), l1.vocab_local);
    try std.testing.expectEqual(@as(u32, 8), l1.block_hi - l1.block_lo);
}

test "Qwen4ShardingPlan rotated 128-aligned shards and QSA KV pairing for Qwen3.8-Flash-Next" {
    var mc = qwen4_cfg.defaultModelConfig();
    mc.hidden_size = 2560;
    mc.hc_count = 4;
    mc.hc_lowrank = 320;
    mc.num_hidden_layers = 48;
    mc.n_routed_experts = 512;
    mc.num_experts_per_tok = 10;
    mc.intermediate_size = 640;
    mc.shared_expert_intermediate_size = 640;
    mc.num_attention_heads = 24;
    mc.num_key_value_heads = 2;
    mc.head_dim = 256;
    mc.linear_num_key_heads = 16;
    mc.linear_num_value_heads = 48;
    mc.linear_key_head_dim = 128;
    mc.linear_value_head_dim = 128;
    mc.quant_format = .hi2_v6_1;
    mc.hi2_rot_in = 128;
    mc.hi2_blk_k = 128;

    const sh1 = try Qwen4ShardingPlan.init(&mc, 1, 0);
    try std.testing.expectEqual(@as(u32, 640), sh1.inter_local);
    try std.testing.expectEqual(@as(u32, 640), sh1.max_inter_local);

    const sh2_0 = try Qwen4ShardingPlan.init(&mc, 2, 0);
    const sh2_1 = try Qwen4ShardingPlan.init(&mc, 2, 1);
    try std.testing.expectEqual(@as(u32, 384), sh2_0.inter_local);
    try std.testing.expectEqual(@as(u32, 256), sh2_1.inter_local);
    try std.testing.expectEqual(@as(u32, 384), sh2_0.max_inter_local);
    try std.testing.expectEqual(@as(u32, 384), sh2_1.max_inter_local);
    try std.testing.expectEqual(@as(u32, 640), sh2_0.moeShardForLayer(&mc, 0).len + sh2_1.moeShardForLayer(&mc, 0).len);

    var plans: [4]Qwen4ShardingPlan = undefined;
    var sum_inter = [_]u32{ 0, 0, 0, 0 };
    var sum_sh = [_]u32{ 0, 0, 0, 0 };
    for (0..4) |r| {
        const rk: u32 = @intCast(r);
        plans[r] = try Qwen4ShardingPlan.init(&mc, 4, rk);
        try std.testing.expectEqual(@as(u32, 6), plans[r].h_q_local);
        try std.testing.expect(plans[r].shard_qsa_kv);
        try std.testing.expectEqual(@as(u32, 1), plans[r].h_kv_local);
        try std.testing.expectEqual((rk / 2) * 256, plans[r].qsa_kv_row_off);
        try std.testing.expectEqual(@as(u32, 256), plans[r].max_inter_local);
        try std.testing.expectEqual(@as(u32, 256), plans[r].max_sh_inter_local);
    }

    for (0..48) |l| {
        var cursor: u32 = 0;
        for (0..4) |r| {
            const ms = plans[r].moeShardForLayer(&mc, l);
            const ss = plans[r].shShardForLayer(&mc, l);
            try std.testing.expectEqual(ms.off, ss.off);
            try std.testing.expectEqual(ms.len, ss.len);
            try std.testing.expectEqual(@as(u32, 0), ms.off % 128);
            try std.testing.expectEqual(@as(u32, 0), ms.len % 128);
            try std.testing.expectEqual(cursor, ms.off);
            cursor += ms.len;
            sum_inter[r] += ms.len;
            sum_sh[r] += ss.len;
        }
        try std.testing.expectEqual(@as(u32, 640), cursor);
    }
    for (0..4) |r| {
        // 48 layers * 5 blocks / 4 ranks = 60 blocks = 7680 dims per rank
        try std.testing.expectEqual(@as(u32, 7680), sum_inter[r]);
        try std.testing.expectEqual(@as(u32, 7680), sum_sh[r]);
    }
}

test "Qwen4ShardingPlan EP=4 routed MoE sharding preserves MTP TP sharding" {
    var mc = qwen4_cfg.defaultModelConfig();
    mc.n_routed_experts = 512;
    mc.intermediate_size = 640;
    mc.shared_expert_intermediate_size = 640;
    mc.quant_format = .hi2_v6_1;
    mc.hi2_rot_in = 128;
    mc.hi2_blk_k = 128;

    for (0..4) |r| {
        const rk: u32 = @intCast(r);
        const sh = try Qwen4ShardingPlan.initWithOptions(&mc, 4, rk, .{ .allow_hc_shard = false, .allow_moe_ep = true });
        try std.testing.expect(sh.moe_ep);
        try std.testing.expectEqual(@as(u32, 4), sh.moe_ep_world);
        try std.testing.expectEqual(rk, sh.moe_ep_rank);
        try std.testing.expectEqual(@as(u32, 128), sh.n_routed_experts_local);
        try std.testing.expectEqual(@as(u32, 640), sh.inter_local);
        try std.testing.expectEqual(@as(u32, 640), sh.max_inter_local);
        try std.testing.expectEqual(@as(u32, 0), sh.moe_w13_part_off);
        try std.testing.expectEqual(@as(u32, 0), sh.moe_w2_k_lo);
        try std.testing.expectEqual(@as(u32, 256), sh.max_sh_inter_local);
        for (0..48) |l| {
            const ms = sh.moeShardForLayer(&mc, l);
            try std.testing.expectEqual(@as(u32, 0), ms.off);
            try std.testing.expectEqual(@as(u32, 640), ms.len);
        }
        try std.testing.expect(sh.tp_inter_local == 128 or sh.tp_inter_local == 256);
    }
}

test "HI2 v5 sub-tensor slicing parity: row, K, GDN QKV multi-range, and MoE w13 split-half" {
    const allocator = std.testing.allocator;
    const m_toks: usize = 2;

    // 1. Row sharding & K sharding on [R=256, K=512], rot_in=128, rot_out=1
    {
        const R: u32 = 256;
        const K: u32 = 512;
        const blob = try makeSyntheticMultiExpertBlob(allocator, R, K, 1, 128, 1, &.{ 4, 8, 3, 2 }, 0x13572468);
        defer allocator.free(blob);

        const x_f16 = try allocator.alloc(u16, m_toks * K);
        defer allocator.free(x_f16);
        var xr: u32 = 0x99887766;
        for (x_f16) |*dst| {
            const v: f16 = @floatCast((@as(f64, @floatFromInt(pack_qwen4_test.xs32(&xr) % 2001)) - 1000.0) * 0.001);
            dst.* = @bitCast(v);
        }

        const y_full = try allocator.alloc(u16, m_toks * R);
        defer allocator.free(y_full);
        try evalBlobExpertCpu(allocator, blob, 0, x_f16, m_toks, .a16, y_full);

        // 1a. Row-sharded tp=4 (64 rows per rank)
        for (0..4) |rk| {
            const r_slice: u32 = 64;
            const b_lo: u32 = @intCast(rk);
            const sh_blob = try hi2_v5.sliceRowShardedV5Blob(allocator, blob, b_lo, b_lo + 1, r_slice);
            defer allocator.free(sh_blob);
            const y_part = try allocator.alloc(u16, m_toks * r_slice);
            defer allocator.free(y_part);
            try evalBlobExpertCpu(allocator, sh_blob, 0, x_f16, m_toks, .a16, y_part);

            for (0..m_toks) |mi| {
                const expected_row = y_full[mi * R + rk * r_slice ..][0..r_slice];
                const got_row = y_part[mi * r_slice ..][0..r_slice];
                for (expected_row, got_row) |e, g| {
                    try std.testing.expectApproxEqAbs(util.common.f16BitsToF64(e), util.common.f16BitsToF64(g), 1e-2);
                }
            }
        }

        // 1b. K-sharded tp=4 (128 cols per rank -> sum across ranks equals full output)
        const y_sum = try allocator.alloc(f64, m_toks * R);
        defer allocator.free(y_sum);
        @memset(y_sum, 0.0);
        for (0..4) |rk| {
            const k_slice: u32 = 128;
            const sh_blob = try hi2_v5.sliceKShardedV5Blob(allocator, blob, @as(u32, @intCast(rk)) * k_slice, k_slice);
            defer allocator.free(sh_blob);

            const x_part = try allocator.alloc(u16, m_toks * k_slice);
            defer allocator.free(x_part);
            for (0..m_toks) |mi| {
                @memcpy(x_part[mi * k_slice ..][0..k_slice], x_f16[mi * K + rk * k_slice ..][0..k_slice]);
            }
            const y_part = try allocator.alloc(u16, m_toks * R);
            defer allocator.free(y_part);
            try evalBlobExpertCpu(allocator, sh_blob, 0, x_part, m_toks, .a16, y_part);
            for (y_sum, y_part) |*acc, gp| acc.* += util.common.f16BitsToF64(gp);
        }
        var diff_sq: f64 = 0.0;
        var ref_sq: f64 = 0.0;
        for (y_full, y_sum) |e, acc| {
            const exp_v = util.common.f16BitsToF64(e);
            diff_sq += (exp_v - acc) * (exp_v - acc);
            ref_sq += exp_v * exp_v;
            try std.testing.expectApproxEqAbs(exp_v, acc, @max(0.1, @abs(exp_v) * 5e-3));
        }
        try std.testing.expect(@sqrt(diff_sq / @max(ref_sq, 1e-12)) < 2e-3);
    }

    // 2. GDN QKV multi-range row sharding `[Q(256) | K(256) | V(512)]`, K=256, tp=2
    {
        const R: u32 = 1024;
        const K: u32 = 256;
        const blob = try makeSyntheticMultiExpertBlob(allocator, R, K, 1, 128, 1, &.{ 8, 4 }, 0xABCDEF01);
        defer allocator.free(blob);

        const x_f16 = try allocator.alloc(u16, m_toks * K);
        defer allocator.free(x_f16);
        var xr: u32 = 0x11223344;
        for (x_f16) |*dst| {
            const v: f16 = @floatCast((@as(f64, @floatFromInt(pack_qwen4_test.xs32(&xr) % 2001)) - 1000.0) * 0.001);
            dst.* = @bitCast(v);
        }
        const y_full = try allocator.alloc(u16, m_toks * R);
        defer allocator.free(y_full);
        try evalBlobExpertCpu(allocator, blob, 0, x_f16, m_toks, .a16, y_full);

        for (0..2) |rk| {
            const q_off: u32 = @intCast(rk * 128);
            const k_off: u32 = 256 + q_off;
            const v_off: u32 = 512 + @as(u32, @intCast(rk * 256));
            const ranges = [_]hi2_v5.RowBlockRange{
                .{ .block_lo = q_off / 64, .block_hi = (q_off + 128) / 64, .r_slice = 128 },
                .{ .block_lo = k_off / 64, .block_hi = (k_off + 128) / 64, .r_slice = 128 },
                .{ .block_lo = v_off / 64, .block_hi = (v_off + 256) / 64, .r_slice = 256 },
            };
            const qkv_sh = try hi2_v5.sliceRowRangesV5Blob(allocator, blob, &ranges);
            defer allocator.free(qkv_sh);

            const y_part = try allocator.alloc(u16, m_toks * 512);
            defer allocator.free(y_part);
            try evalBlobExpertCpu(allocator, qkv_sh, 0, x_f16, m_toks, .a16, y_part);

            for (0..m_toks) |mi| {
                const exp_q = y_full[mi * R + q_off ..][0..128];
                const exp_k = y_full[mi * R + k_off ..][0..128];
                const exp_v = y_full[mi * R + v_off ..][0..256];
                const got_q = y_part[mi * 512 ..][0..128];
                const got_k = y_part[mi * 512 + 128 ..][0..128];
                const got_v = y_part[mi * 512 + 256 ..][0..256];
                for (exp_q, got_q) |e, g| try std.testing.expectApproxEqAbs(util.common.f16BitsToF64(e), util.common.f16BitsToF64(g), 1e-2);
                for (exp_k, got_k) |e, g| try std.testing.expectApproxEqAbs(util.common.f16BitsToF64(e), util.common.f16BitsToF64(g), 1e-2);
                for (exp_v, got_v) |e, g| try std.testing.expectApproxEqAbs(util.common.f16BitsToF64(e), util.common.f16BitsToF64(g), 1e-2);
            }
        }
    }

    // 3. MoE w13 stacked split-half row sharding `[gate(256) | up(256)]`, 2 experts, tp=4 (`inter_local=64`)
    {
        const half: u32 = 256;
        const R: u32 = 2 * half;
        const K: u32 = 256;
        const n_exp: usize = 2;
        const blob = try makeSyntheticMultiExpertBlob(allocator, R, K, n_exp, 128, 1, &.{ 4, 8 }, 0xDEAD5555);
        defer allocator.free(blob);

        const x_f16 = try allocator.alloc(u16, m_toks * K);
        defer allocator.free(x_f16);
        var xr: u32 = 0x55AA55AA;
        for (x_f16) |*dst| {
            const v: f16 = @floatCast((@as(f64, @floatFromInt(pack_qwen4_test.xs32(&xr) % 2001)) - 1000.0) * 0.001);
            dst.* = @bitCast(v);
        }

        const inter_loc: u32 = 64;
        for (0..n_exp) |e| {
            const y_full = try allocator.alloc(u16, m_toks * R);
            defer allocator.free(y_full);
            try evalBlobExpertCpu(allocator, blob, e, x_f16, m_toks, .a16, y_full);

            for (0..4) |rk| {
                const b_lo: u32 = @intCast(rk);
                const w13_sh = try hi2_v5.sliceSplitHalfRowShardedV5Blob(allocator, blob, half, b_lo, b_lo + 1, inter_loc);
                defer allocator.free(w13_sh);
                const y_part = try allocator.alloc(u16, m_toks * 2 * inter_loc);
                defer allocator.free(y_part);
                try evalBlobExpertCpu(allocator, w13_sh, e, x_f16, m_toks, .a16, y_part);

                for (0..m_toks) |mi| {
                    const exp_g = y_full[mi * R + rk * inter_loc ..][0..inter_loc];
                    const exp_u = y_full[mi * R + half + rk * inter_loc ..][0..inter_loc];
                    const got_g = y_part[mi * 2 * inter_loc ..][0..inter_loc];
                    const got_u = y_part[mi * 2 * inter_loc + inter_loc ..][0..inter_loc];
                    for (exp_g, got_g) |ev, gv| try std.testing.expectApproxEqAbs(util.common.f16BitsToF64(ev), util.common.f16BitsToF64(gv), 1e-2);
                    for (exp_u, got_u) |ev, gv| try std.testing.expectApproxEqAbs(util.common.f16BitsToF64(ev), util.common.f16BitsToF64(gv), 1e-2);
                }
            }
        }
    }
}
