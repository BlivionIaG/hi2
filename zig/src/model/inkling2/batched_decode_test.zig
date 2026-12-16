const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const ArenaMod = @import("../../mem/arena.zig");
const PagerMod = @import("kv_conv_pager.zig");
const cfg = @import("config.zig").Inkling2Config;
const test_utils = @import("test_utils.zig");
const decode = @import("decode.zig");
const decode_test = @import("decode_test.zig");
const batched_decode = @import("batched_decode.zig");

const VOCAB_SIZE: usize = decode.VOCAB_SIZE;
const SOFTCAP: f32 = decode.SOFTCAP;
const BatchedDecodeKernels = batched_decode.BatchedDecodeKernels;
const BatchedDecodeWorkspace = batched_decode.BatchedDecodeWorkspace;
const runBatchedDecodeStep = batched_decode.runBatchedDecodeStep;
const runBatchedDecodeStepWithPrefix = batched_decode.runBatchedDecodeStepWithPrefix;

fn seedAndPrepareMultiSeq(m: *decode.MegaModel, kv_mode: PagerMod.KvCacheMode, pos0: []const u32) !void {
    try m.resetAllSeqsForKvMode(kv_mode);
    for (pos0, 0..) |p0, sid| {
        try m.pager.ensureRangeAllVisits(sid, 0, p0 + 32);
    }
    try m.pager.syncTablesToDevice(m.device, &m.arena);
    try decode_test.seedKvPoolsBounded(m, kv_mode);
    try m.resetConvAndBarriers();
}

fn testBatchedSoloVsConcurrentParity(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    out: anytype,
) !void {
    const N: usize = 8;
    const STEPS: usize = 4;
    const pos0 = [N]u32{ 1024, 2048, 3072, 4096, 6144, 8192, 10240, 12288 };
    var tok0: [N]u32 = undefined;
    for (0..N) |i| tok0[i] = @intCast(42 + i * 17);

    const ModeCfg = struct { label: []const u8, kv_mode: PagerMod.KvCacheMode, dense_mode: u32 };
    const cfgs = [_]ModeCfg{
        .{ .label = "fp16", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
        .{ .label = "w8a16_fp16kv", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
        .{ .label = "w8a16_i8kv", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
    };

    const solo_logits = try m.allocator.alloc(f32, N * STEPS * VOCAB_SIZE);
    defer m.allocator.free(solo_logits);
    const conc_logits = try m.allocator.alloc(f32, N * VOCAB_SIZE);
    defer m.allocator.free(conc_logits);
    const mega_logits = try m.allocator.alloc(f32, VOCAB_SIZE);
    defer m.allocator.free(mega_logits);

    for (cfgs) |mc| {
        var solo_toks: [N][STEPS]u32 = undefined;
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &pos0);

        // 1. Solo reference (`c=1` per sequence)
        for (0..N) |sid| {
            var cur_tok = [_]u32{tok0[sid]};
            var out_t = [_]u32{0};
            const sid_arr = [_]u32{@intCast(sid)};
            for (0..STEPS) |st| {
                const sp = [_]u32{pos0[sid] + @as(u32, @intCast(st))};
                const lg_slice = solo_logits[(sid * STEPS + st) * VOCAB_SIZE ..][0..VOCAB_SIZE];
                try runBatchedDecodeStep(m, ws, q, sig, k, mc.kv_mode, mc.dense_mode, &cur_tok, &sp, &sid_arr, &out_t, lg_slice);
                solo_toks[sid][st] = out_t[0];
                cur_tok[0] = out_t[0];
            }
        }

        // 2. Concurrent `c=4` (two batches: {0..3} and {4..7})
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &pos0);
        for (0..2) |grp_i| {
            const base = grp_i * 4;
            var cur_toks: [4]u32 = undefined;
            var cur_sids: [4]u32 = undefined;
            var out_t: [4]u32 = undefined;
            for (0..4) |j| {
                cur_toks[j] = tok0[base + j];
                cur_sids[j] = @intCast(base + j);
            }
            for (0..STEPS) |st| {
                var sp: [4]u32 = undefined;
                for (0..4) |j| sp[j] = pos0[base + j] + @as(u32, @intCast(st));
                try runBatchedDecodeStep(m, ws, q, sig, k, mc.kv_mode, mc.dense_mode, &cur_toks, &sp, &cur_sids, &out_t, conc_logits[0 .. 4 * VOCAB_SIZE]);
                for (0..4) |j| {
                    const sid = base + j;
                    const ref_lg = solo_logits[(sid * STEPS + st) * VOCAB_SIZE ..][0..VOCAB_SIZE];
                    const got_lg = conc_logits[j * VOCAB_SIZE ..][0..VOCAB_SIZE];
                    if (out_t[j] != solo_toks[sid][st] or !std.mem.eql(u8, std.mem.sliceAsBytes(got_lg), std.mem.sliceAsBytes(ref_lg))) {
                        const st_cmp = test_utils.compareF32(got_lg, ref_lg);
                        try out.print("FAIL solo_vs_c4 ({s}, sid={d}, step={d}): got_tok={d} solo_tok={d} rel_l2={e:.3} max_abs={e:.3}\n", .{
                            mc.label, sid, st, out_t[j], solo_toks[sid][st], st_cmp.rel_l2, st_cmp.max_abs,
                        });
                        try out.flush();
                        return error.VerificationFailed;
                    }
                    cur_toks[j] = out_t[j];
                }
            }
        }
        try out.print("[PASS] batched_solo_vs_c4 ({s}, 8 seqs x 4 steps): 0 differing tokens, 0 differing logit bytes\n", .{mc.label});
        try out.flush();

        // 3. Concurrent `c=8` (single batch {0..7})
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &pos0);
        var cur8: [8]u32 = tok0;
        var sids8 = [8]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
        var out8: [8]u32 = undefined;
        for (0..STEPS) |st| {
            var sp8: [8]u32 = undefined;
            for (0..8) |j| sp8[j] = pos0[j] + @as(u32, @intCast(st));
            try runBatchedDecodeStep(m, ws, q, sig, k, mc.kv_mode, mc.dense_mode, &cur8, &sp8, &sids8, &out8, conc_logits[0 .. 8 * VOCAB_SIZE]);
            for (0..8) |sid| {
                const ref_lg = solo_logits[(sid * STEPS + st) * VOCAB_SIZE ..][0..VOCAB_SIZE];
                const got_lg = conc_logits[sid * VOCAB_SIZE ..][0..VOCAB_SIZE];
                if (out8[sid] != solo_toks[sid][st] or !std.mem.eql(u8, std.mem.sliceAsBytes(got_lg), std.mem.sliceAsBytes(ref_lg))) {
                    const st_cmp = test_utils.compareF32(got_lg, ref_lg);
                    try out.print("FAIL solo_vs_c8 ({s}, sid={d}, step={d}): got_tok={d} solo_tok={d} rel_l2={e:.3} max_abs={e:.3}\n", .{
                        mc.label, sid, st, out8[sid], solo_toks[sid][st], st_cmp.rel_l2, st_cmp.max_abs,
                    });
                    try out.flush();
                    return error.VerificationFailed;
                }
                cur8[sid] = out8[sid];
            }
        }
        try out.print("[PASS] batched_solo_vs_c8 ({s}, 8 seqs x 4 steps): 0 differing tokens, 0 differing logit bytes\n", .{mc.label});
        try out.flush();

        // 4. Cross-check seq 0 (pos=1024, 4 steps) against persistent `c=1` `hix2_decode_megakernel`
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &pos0);
        const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(m.pkt_buf.host_ptr.?));
        @memset(m.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
        var next_seq: u64 = 1;
        var active = true;
        try m.submitMegakernel(q, sig, k.decode_megakernel);
        defer if (active) decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);

        var m_tok: u32 = tok0[0];
        var min_cos: f64 = 1.0;
        for (0..STEPS) |st| {
            pkt.seq_pos = pos0[0] + @as(u32, @intCast(st));
            pkt.token_id = m_tok;
            pkt.kv_mode = @backingInt(mc.kv_mode);
            pkt.dense_mode = mc.dense_mode;
            pkt.num_visits = abi.HIX2_NUM_VISITS;
            pkt.vocab_size = VOCAB_SIZE;
            pkt.capture_taps = 0;
            pkt.softcap = SOFTCAP;
            pkt.out_logits_va = m.out_logits_host_buf.va;
            pkt.taps_bf16_va = 0;
            @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);
            const db = next_seq;
            next_seq += 1;
            decode.writeRingDoorbell(pkt, db);
            try decode.pollRingComplete(pkt, db, 10_000_000_000);
            m_tok = pkt.out_token_id;
            asm volatile ("lfence" ::: .{ .memory = true });
            @memcpy(std.mem.sliceAsBytes(mega_logits), m.out_logits_host_buf.host_ptr.?[0 .. VOCAB_SIZE * @sizeOf(f32)]);
            const cs = decode.cosineSimilarityF32(solo_logits[(0 * STEPS + st) * VOCAB_SIZE ..][0..VOCAB_SIZE], mega_logits);
            if (cs < min_cos) min_cos = cs;
            if (m_tok != solo_toks[0][st]) {
                try out.print("FAIL batched_vs_megakernel ({s}, step={d}): batched={d} mega={d} cos={d:.6}\n", .{
                    mc.label, st, solo_toks[0][st], m_tok, cs,
                });
                try out.flush();
                return error.VerificationFailed;
            }
        }
        decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);
        active = false;
        const cos_floor: f64 = if (mc.dense_mode == abi.HIX2_DENSE_MODE_FP16) 0.9999 else 0.9985;
        if (min_cos < cos_floor) {
            try out.print("FAIL batched_vs_megakernel ({s}): min_cos={d:.6} < {d:.4}\n", .{ mc.label, min_cos, cos_floor });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] batched_vs_megakernel ({s}, pos=1024, 4 steps): 4/4 exact tok match, min_cos={d:.6}\n", .{ mc.label, min_cos });
        try out.flush();
    }
}

fn benchConcurrencyScaling(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    out: anytype,
) !void {
    const ModeCfg = struct { label: []const u8, kv_mode: PagerMod.KvCacheMode, dense_mode: u32 };
    const cfgs = [_]ModeCfg{
        .{ .label = "w8a16_i8kv", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
        .{ .label = "w8a16_fp16kv", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
        .{ .label = "fp16", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
    };
    const ctx_levels = [_]u32{ 2048, 16384 };
    const batches = [_]usize{ 1, 2, 4, 8 };
    const n_warmup: usize = 2;
    const n_iters: usize = 10;

    for (cfgs) |mc| {
        var ctx_init: [8]u32 = undefined;
        for (&ctx_init) |*p| p.* = 16384;
        try seedAndPrepareMultiSeq(m, mc.kv_mode, &ctx_init);

        for (ctx_levels) |clen| {
            // 1. Persistent `c=1` megakernel baseline
            try m.resetConvAndBarriers();
            const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(m.pkt_buf.host_ptr.?));
            @memset(m.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
            var next_seq: u64 = 1;
            var active = true;
            try m.submitMegakernel(q, sig, k.decode_megakernel);
            defer if (active) decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);

            var mega_ns: [n_iters]i64 = undefined;
            var mtok: u32 = 42;
            for (0..(n_warmup + n_iters)) |it| {
                pkt.seq_pos = clen + @as(u32, @intCast(it));
                pkt.token_id = mtok;
                pkt.kv_mode = @backingInt(mc.kv_mode);
                pkt.dense_mode = mc.dense_mode;
                pkt.num_visits = abi.HIX2_NUM_VISITS;
                pkt.vocab_size = VOCAB_SIZE;
                pkt.capture_taps = 0;
                pkt.softcap = SOFTCAP;
                pkt.out_logits_va = m.out_logits_slice.va;
                pkt.taps_bf16_va = 0;
                @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);
                const db = next_seq;
                next_seq += 1;
                const t0 = decode.nowNs();
                decode.writeRingDoorbell(pkt, db);
                try decode.pollRingComplete(pkt, db, 10_000_000_000);
                const dt: i64 = @intCast(decode.nowNs() - t0);
                mtok = pkt.out_token_id;
                if (it >= n_warmup) mega_ns[it - n_warmup] = dt;
            }
            decode.shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);
            active = false;
            std.mem.sort(i64, &mega_ns, {}, std.sort.asc(i64));
            const mega_min_ms = @as(f64, @floatFromInt(mega_ns[0])) / 1.0e6;
            const mega_p50_ms = @as(f64, @floatFromInt(mega_ns[n_iters / 2])) / 1.0e6;
            const mega_p99_ms = @as(f64, @floatFromInt(mega_ns[n_iters - 1])) / 1.0e6;
            const mega_tok_s = 1000.0 / mega_p50_ms;
            try out.print("[CONTRACT_CONC] mode={s} ctx={d} c=1 path=mega min_ms={d:.2} p50_ms={d:.2} p99_ms={d:.2} agg_tok_s={d:.2} per_seq_tok_s={d:.2}\n", .{
                mc.label, clen, mega_min_ms, mega_p50_ms, mega_p99_ms, mega_tok_s, mega_tok_s,
            });
            try out.flush();

            // 2. Batched `c = 1, 2, 4, 8`
            var agg_by_c: [4]f64 = undefined;
            for (batches, 0..) |c_val, bi| {
                try m.resetConvAndBarriers();
                var cur_toks: [8]u32 = undefined;
                var sids: [8]u32 = undefined;
                var sp: [8]u32 = undefined;
                var out_t: [8]u32 = undefined;
                for (0..c_val) |j| {
                    cur_toks[j] = @intCast(42 + j * 17);
                    sids[j] = @intCast(j);
                }
                var b_ns: [n_iters]i64 = undefined;
                for (0..(n_warmup + n_iters)) |it| {
                    for (0..c_val) |j| sp[j] = clen + @as(u32, @intCast(it));
                    const t0 = decode.nowNs();
                    try runBatchedDecodeStep(
                        m,
                        ws,
                        q,
                        sig,
                        k,
                        mc.kv_mode,
                        mc.dense_mode,
                        cur_toks[0..c_val],
                        sp[0..c_val],
                        sids[0..c_val],
                        out_t[0..c_val],
                        null,
                    );
                    const dt: i64 = @intCast(decode.nowNs() - t0);
                    for (0..c_val) |j| cur_toks[j] = out_t[j];
                    if (it >= n_warmup) b_ns[it - n_warmup] = dt;
                }
                std.mem.sort(i64, &b_ns, {}, std.sort.asc(i64));
                const min_ms = @as(f64, @floatFromInt(b_ns[0])) / 1.0e6;
                const p50_ms = @as(f64, @floatFromInt(b_ns[n_iters / 2])) / 1.0e6;
                const p99_ms = @as(f64, @floatFromInt(b_ns[n_iters - 1])) / 1.0e6;
                const per_seq = 1000.0 / p50_ms;
                const agg = @as(f64, @floatFromInt(c_val)) * per_seq;
                agg_by_c[bi] = agg;
                try out.print("[CONTRACT_CONC] mode={s} ctx={d} c={d} path=batched min_ms={d:.2} p50_ms={d:.2} p99_ms={d:.2} agg_tok_s={d:.2} per_seq_tok_s={d:.2}\n", .{
                    mc.label, clen, c_val, min_ms, p50_ms, p99_ms, agg, per_seq,
                });
                try out.flush();
            }

            if (!(agg_by_c[3] > agg_by_c[2] and agg_by_c[2] > agg_by_c[1] and agg_by_c[1] > agg_by_c[0] and agg_by_c[3] > mega_tok_s)) {
                try out.print("FAIL concurrency scaling ({s}, ctx={d}): c1_mega={d:.2} c1_bat={d:.2} c2={d:.2} c4={d:.2} c8={d:.2}\n", .{
                    mc.label, clen, mega_tok_s, agg_by_c[0], agg_by_c[1], agg_by_c[2], agg_by_c[3],
                });
                try out.flush();
                return error.NoSpeedup;
            }
            if (!(agg_by_c[1] > mega_tok_s)) {
                try out.print("[WARN] batched c=2 ({d:.2} tok/s) <= c=1 persistent megakernel ({d:.2} tok/s) at {s} ctx={d}; c=4 ({d:.2}) & c=8 ({d:.2}) scale positively\n", .{
                    agg_by_c[1], mega_tok_s, mc.label, clen, agg_by_c[2], agg_by_c[3],
                });
                try out.flush();
            }
        }
    }
}

pub fn runConcurrencySuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    _ = io;
    {
        var model = try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, .fp16, 8, 8 * 1032, 16512);
        defer model.deinit();

        var ws = try BatchedDecodeWorkspace.init(device, mem_kind, &model);
        defer ws.deinit(device);

        try testBatchedSoloVsConcurrentParity(&model, &ws, q, sig, k, out);
        try benchConcurrencyScaling(&model, &ws, q, sig, k, out);
    }

    // Verify 2D-tiled wide-batch (`c=12` in a single pass, exceeding native 8-seq tile width)
    {
        const N: usize = 12;
        var model12 = try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, .fp16, N, N * 16, 256);
        defer model12.deinit();
        var ws12 = try BatchedDecodeWorkspace.initWithMaxBatch(device, mem_kind, &model12, N);
        defer ws12.deinit(device);

        var pos0: [N]u32 = undefined;
        var toks: [N]u32 = undefined;
        var sids: [N]u32 = undefined;
        for (0..N) |i| {
            pos0[i] = @intCast(64 + i * 8);
            toks[i] = @intCast(100 + i * 13);
            sids[i] = @intCast(i);
        }
        try seedAndPrepareMultiSeq(&model12, .fp16, &pos0);
        const solo_lg = try allocator.alloc(f32, N * VOCAB_SIZE);
        defer allocator.free(solo_lg);
        var solo_t: [N]u32 = undefined;
        for (0..N) |i| {
            var out1 = [_]u32{0};
            try runBatchedDecodeStep(&model12, &ws12, q, sig, k, .fp16, abi.HIX2_DENSE_MODE_W8A16, toks[i .. i + 1], pos0[i .. i + 1], sids[i .. i + 1], &out1, solo_lg[i * VOCAB_SIZE ..][0..VOCAB_SIZE]);
            solo_t[i] = out1[0];
        }

        try seedAndPrepareMultiSeq(&model12, .fp16, &pos0);
        const bat_lg = try allocator.alloc(f32, N * VOCAB_SIZE);
        defer allocator.free(bat_lg);
        var bat_t: [N]u32 = undefined;
        try runBatchedDecodeStep(&model12, &ws12, q, sig, k, .fp16, abi.HIX2_DENSE_MODE_W8A16, &toks, &pos0, &sids, &bat_t, bat_lg);
        for (0..N) |i| {
            const ref = solo_lg[i * VOCAB_SIZE ..][0..VOCAB_SIZE];
            const got = bat_lg[i * VOCAB_SIZE ..][0..VOCAB_SIZE];
            if (bat_t[i] != solo_t[i] or !std.mem.eql(u8, std.mem.sliceAsBytes(got), std.mem.sliceAsBytes(ref))) {
                const cmp = test_utils.compareF32(got, ref);
                try out.print("FAIL batched_wide_c12 (sid={d}): got={d} solo={d} rel_l2={e:.3}\n", .{ i, bat_t[i], solo_t[i], cmp.rel_l2 });
                return error.VerificationFailed;
            }
        }
        try out.print("[PASS] batched_wide_c12 (w8a16_fp16kv, c=12 single pass): 0 differing tokens, 0 differing logit bytes\n", .{});
        try out.flush();
    }
}

fn setupSharedPrefix128kPager(
    m: *decode.MegaModel,
    kv_mode: PagerMod.KvCacheMode,
    prefix_len: usize,
    extra_tail: usize,
    num_seqs: usize,
) !void {
    try m.resetAllSeqsForKvMode(kv_mode);
    try decode_test.seedKvPoolsBounded(m, kv_mode);
    // Allocate sequence 0's full-attention + SWA slots over [0 .. prefix_len + extra_tail)
    try m.pager.ensureRangeAllVisits(0, 0, prefix_len + extra_tail);
    for (1..num_seqs) |sid| {
        try m.pager.sharePrefixBlocks(0, sid, prefix_len);
        // Allocate SWA + any tail full-attention blocks for each concurrent sequence
        const swa_start = if (prefix_len > 1024) prefix_len - 1024 else 0;
        for (0..PagerMod.NUM_VISITS) |v| {
            if (PagerMod.VISIT_TABLE[v].is_sliding) {
                for (swa_start..prefix_len + extra_tail) |p| {
                    _ = try m.pager.ensureSlot(sid, v, p);
                }
            } else {
                for (prefix_len..prefix_len + extra_tail) |p| {
                    _ = try m.pager.ensureSlot(sid, v, p);
                }
            }
        }
    }
    try m.pager.syncTablesToDevice(m.device, &m.arena);
}

fn verifyAndBenchAttnPair(
    allocator: std.mem.Allocator,
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    m_queries: u32,
    ctx_len: u32,
    shared_prefix: u32,
    is_dspark: bool,
    verify_parity: bool,
    out: anytype,
    tag: []const u8,
) !void {
    const visit_idx: usize = 5; // full-attention visit
    const ve = PagerMod.VISIT_TABLE[visit_idx];
    const lay = &m.layer_descs[ve.layer_idx];
    const vis = &m.visit_descs[visit_idx];
    const max_l_blocks: u32 = @intCast(m.pager.maxLogicalBlocksForVisit(visit_idx));
    const nh: u32 = cfg.num_attention_heads;
    const nkv: u32 = cfg.num_key_value_heads;
    const D: u32 = cfg.head_dim;
    const q_ch: usize = nh * D;

    var sp_buf: [8]u32 = undefined;
    var sid_buf: [8]u32 = undefined;
    for (0..m_queries) |bi| {
        if (is_dspark) {
            sp_buf[bi] = ctx_len + @as(u32, @intCast(bi));
            sid_buf[bi] = 0;
        } else {
            sp_buf[bi] = ctx_len - 1;
            sid_buf[bi] = @intCast(bi);
        }
    }
    try m.device.copyH2D(ws.arena.buf, ws.seq_pos_s.offset, std.mem.sliceAsBytes(sp_buf[0..m_queries]));
    try m.device.copyH2D(ws.arena.buf, ws.seq_ids_s.offset, std.mem.sliceAsBytes(sid_buf[0..m_queries]));

    // Seed deterministic q_raw, rel_raw, sinks, gate_raw in workspace
    const n_q = @as(usize, m_queries) * q_ch;
    const n_r = @as(usize, m_queries) * nh * cfg.d_rel;
    const n_s = @as(usize, m_queries) * nh;
    const q_host = try allocator.alloc(u16, n_q);
    defer allocator.free(q_host);
    const g_host = try allocator.alloc(u16, n_q);
    defer allocator.free(g_host);
    const r_host = try allocator.alloc(u16, n_r);
    defer allocator.free(r_host);
    const s_host = try allocator.alloc(f32, n_s);
    defer allocator.free(s_host);

    for (0..n_q) |i| {
        const f0: f16 = @floatCast(@as(f64, @floatFromInt(@as(i32, @intCast((i * 17 + 3) % 41)) - 20)) * 0.03);
        const f1: f16 = @floatCast(@as(f64, @floatFromInt(@as(i32, @intCast((i * 13 + 7) % 37)) - 18)) * 0.04);
        q_host[i] = @bitCast(f0);
        g_host[i] = @bitCast(f1);
    }
    for (0..n_r) |i| {
        const fr: f16 = @floatCast(@as(f64, @floatFromInt(@as(i32, @intCast((i * 11 + 5) % 31)) - 15)) * 0.05);
        r_host[i] = @bitCast(fr);
    }
    for (0..n_s) |i| s_host[i] = -1.5 + @as(f32, @floatFromInt(i % 7)) * 0.25;

    try m.device.copyH2D(ws.arena.buf, ws.q_raw_s.offset, std.mem.sliceAsBytes(q_host));
    try m.device.copyH2D(ws.arena.buf, ws.gate_raw_s.offset, std.mem.sliceAsBytes(g_host));
    try m.device.copyH2D(ws.arena.buf, ws.rel_raw_s.offset, std.mem.sliceAsBytes(r_host));
    try m.device.copyH2D(ws.arena.buf, ws.sinks_s.offset, std.mem.sliceAsBytes(s_host));

    var max_pos_b: u32 = 0;
    for (sp_buf[0..m_queries]) |sp| {
        if (sp > max_pos_b) max_pos_b = sp;
    }
    const base_split_kv = decode.computeSplitKv(max_pos_b, 0);
    const num_splits_base = max_pos_b / base_split_kv + 1;
    const target = batched_decode.L3MqTarget.fromGpuInfo(m.device.gpuInfo(m.dev_idx));
    const split_kv = batched_decode.computeL3MqSplitKv(max_pos_b, target);
    const num_splits_mq = max_pos_b / split_kv + 1;
    if (num_splits_base > ws.max_splits or num_splits_mq > ws.max_splits) return error.OutOfMemory;

    const base_sp_args = abi.Hix2BatchedAttnSplitArgs{
        .q_raw_va = ws.q_raw_s.va,
        .q_scale_va = lay.q_scale_va,
        .rel_raw_va = ws.rel_raw_s.va,
        .rel_scale_va = lay.rel_scale_va,
        .rel_proj_t_va = lay.rel_proj_t_va,
        .kv_pool_va = vis.kv_pool_va,
        .block_table_va = vis.block_table_va,
        .seq_pos_va = ws.seq_pos_s.va,
        .seq_ids_va = ws.seq_ids_s.va,
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .m_batch = m_queries,
        .num_heads = nh,
        .num_kv_heads = nkv,
        .head_dim = D,
        .d_rel = cfg.d_rel,
        .rel_extent = cfg.rel_extent,
        .window = 0,
        .kv_mode = @backingInt(kv_mode),
        .block_size = PagerMod.BLOCK_SIZE,
        .max_l_blocks = max_l_blocks,
        .max_splits = ws.max_splits,
        .pad = 0,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rel_clip = cfg.rel_l2_clip_threshold,
        .log_alpha = cfg.log_scaling_alpha,
        .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
    };
    const base_rd_args = abi.Hix2BatchedAttnReduceArgs{
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .sinks_va = ws.sinks_s.va,
        .gate_raw_va = ws.gate_raw_s.va,
        .seq_pos_va = ws.seq_pos_s.va,
        .out_va = ws.attn_out_s.va,
        .m_batch = m_queries,
        .num_heads = nh,
        .head_dim = D,
        .window = 0,
        .max_splits = ws.max_splits,
        .override_num_splits = 0,
    };

    const mq_args = abi.Hix2DecodeL3MqSplitArgs{
        .q_raw_va = ws.q_raw_s.va,
        .q_scale_va = lay.q_scale_va,
        .rel_raw_va = ws.rel_raw_s.va,
        .rel_scale_va = lay.rel_scale_va,
        .rel_proj_t_va = lay.rel_proj_t_va,
        .kv_pool_va = vis.kv_pool_va,
        .block_table_va = vis.block_table_va,
        .seq_pos_va = ws.seq_pos_s.va,
        .seq_ids_va = ws.seq_ids_s.va,
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .m_queries = m_queries,
        .num_heads = nh,
        .num_kv_heads = nkv,
        .head_dim = D,
        .d_rel = cfg.d_rel,
        .rel_extent = cfg.rel_extent,
        .window = 0,
        .kv_mode = @backingInt(kv_mode),
        .block_size = PagerMod.BLOCK_SIZE,
        .max_l_blocks = max_l_blocks,
        .max_splits = ws.max_splits,
        .num_splits = num_splits_mq,
        .split_kv = split_kv,
        .base_lo = 0,
        .shared_prefix_tokens = shared_prefix,
        .pad = 0,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rel_clip = cfg.rel_l2_clip_threshold,
        .log_alpha = cfg.log_scaling_alpha,
        .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
    };
    const mq_rd_args = abi.Hix2BatchedAttnReduceArgs{
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .sinks_va = ws.sinks_s.va,
        .gate_raw_va = ws.gate_raw_s.va,
        .seq_pos_va = ws.seq_pos_s.va,
        .out_va = ws.attn_out_s.va,
        .m_batch = m_queries,
        .num_heads = nh,
        .head_dim = D,
        .window = 0,
        .max_splits = ws.max_splits,
        .override_num_splits = num_splits_mq,
    };
    const mq_k = if (m_queries <= 4)
        (if (kv_mode == .fp16) k.decode_l3_mq4_fp16 else k.decode_l3_mq4_i8)
    else
        (if (kv_mode == .fp16) k.decode_l3_mq8_fp16 else k.decode_l3_mq8_i8);

    if (verify_parity) {
        const ref_u16 = try allocator.alloc(u16, n_q);
        defer allocator.free(ref_u16);
        const got_u16 = try allocator.alloc(u16, n_q);
        defer allocator.free(got_u16);
        const ref_f = try allocator.alloc(f32, n_q);
        defer allocator.free(ref_f);
        const got_f = try allocator.alloc(f32, n_q);
        defer allocator.free(got_f);

        try m.device.submitKernel(q, k.rel_attn_split, .{ nh, num_splits_base, m_queries }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&base_sp_args), null);
        try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, m_queries, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&base_rd_args), sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);
        try ws.arena.copyOut(m.device, std.mem.sliceAsBytes(ref_u16), .{ .va = ws.attn_out_s.va, .offset = ws.attn_out_s.offset, .size = n_q * @sizeOf(u16) });

        try m.device.submitKernel(q, mq_k, .{ nkv, num_splits_mq, 1 }, .{ 96, 1, 1 }, 0, std.mem.asBytes(&mq_args), null);
        try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, m_queries, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&mq_rd_args), sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);
        try ws.arena.copyOut(m.device, std.mem.sliceAsBytes(got_u16), .{ .va = ws.attn_out_s.va, .offset = ws.attn_out_s.offset, .size = n_q * @sizeOf(u16) });

        for (0..n_q) |i| {
            ref_f[i] = @floatCast(test_utils.f16BitsToF64(ref_u16[i]));
            got_f[i] = @floatCast(test_utils.f16BitsToF64(got_u16[i]));
        }
        const st = test_utils.compareF32(got_f, ref_f);
        if (st.rel_l2 > 5.0e-4) {
            try out.print("FAIL decode_l3_mq parity ({s}, {s}, q={d}, L={d}, shared={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{
                tag, @tagName(kv_mode), m_queries, ctx_len, shared_prefix, st.rel_l2, st.max_abs,
            });
            try out.flush();
            return error.VerificationFailed;
        }
        try out.print("[PASS] decode_l3_mq parity ({s}, {s}, q={d}, L={d}, shared={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{
            tag, @tagName(kv_mode), m_queries, ctx_len, shared_prefix, st.rel_l2, st.max_abs,
        });
        try out.flush();
    }

    const warmup: usize = 3;
    const iters: usize = 15;
    var base_ns: [15]i64 = undefined;
    var mq_ns: [15]i64 = undefined;

    for (0..(warmup + iters)) |it| {
        const t0 = decode.nowNs();
        try m.device.submitKernel(q, k.rel_attn_split, .{ nh, num_splits_base, m_queries }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&base_sp_args), null);
        try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, m_queries, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&base_rd_args), sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);
        const dt: i64 = @intCast(decode.nowNs() - t0);
        if (it >= warmup) base_ns[it - warmup] = dt;
    }
    for (0..(warmup + iters)) |it| {
        const t0 = decode.nowNs();
        try m.device.submitKernel(q, mq_k, .{ nkv, num_splits_mq, 1 }, .{ 96, 1, 1 }, 0, std.mem.asBytes(&mq_args), null);
        try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, m_queries, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&mq_rd_args), sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);
        const dt: i64 = @intCast(decode.nowNs() - t0);
        if (it >= warmup) mq_ns[it - warmup] = dt;
    }
    std.mem.sort(i64, &base_ns, {}, std.sort.asc(i64));
    std.mem.sort(i64, &mq_ns, {}, std.sort.asc(i64));
    const base_ms = @as(f64, @floatFromInt(base_ns[iters / 2])) / 1.0e6;
    const l3_ms = @as(f64, @floatFromInt(mq_ns[iters / 2])) / 1.0e6;
    const rec_b: usize = PagerMod.headRecordBytes(kv_mode, D);
    const kv_bytes: f64 = @as(f64, @floatFromInt(@as(usize, ctx_len) * @as(usize, nkv) * 2 * rec_b));
    const eff_bw_gb_s: f64 = (kv_bytes / (l3_ms * 1.0e-3)) / 1.0e9;
    try out.print("[DECODE_L3_BENCH] kind={s} mode={s} q={d} L={d} splits={d} base_p50_ms={d:.3} l3_p50_ms={d:.3} speedup={d:.2}x kv_eff_bw={d:.1} GB/s\n", .{
        tag, @tagName(kv_mode), m_queries, ctx_len, num_splits_mq, base_ms, l3_ms, base_ms / l3_ms, eff_bw_gb_s,
    });
    try out.flush();
}

pub fn benchDecodeL3MultiQuerySuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const max_prefix: usize = 131_072;
    const extra_tail: usize = 64;
    const blocks_per_visit: usize = max_prefix / PagerMod.BLOCK_SIZE + 128; // 8320 blocks (~4.5 GiB full KV at fp16)
    var model = try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, .fp16, 8, blocks_per_visit, max_prefix + extra_tail);
    defer model.deinit();

    var ws = try BatchedDecodeWorkspace.init(device, mem_kind, &model);
    defer ws.deinit(device);

    const modes = [_]PagerMod.KvCacheMode{ .fp16, .int8_per32 };
    for (modes) |km| {
        try setupSharedPrefix128kPager(&model, km, max_prefix, extra_tail, 8);
        // 1. Parity Gate A: Shared-Prefix c=4 & c=8 (pure shared 16384 AND mixed 16352 shared + 32 private)
        try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 4, 16384, 16384, false, true, out, "shared_pure");
        try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 8, 16384, 16384, false, true, out, "shared_pure");
        try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 8, 16384, 16352, false, true, out, "shared_mix32");

        // 2. Parity Gate B: DSpark causal verification K=2, 3, 4 at L=16384
        for ([_]u32{ 2, 3, 4 }) |kd| {
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, kd, 16384, 16384, true, true, out, "dspark");
        }

        // 3. Isolated Sweep across 16K / 32K / 128K
        for ([_]u32{ 32768, 131072 }) |clen| {
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 4, clen, clen, false, clen == 131072, out, "shared_pure");
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 8, clen, clen, false, false, out, "shared_pure");
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 2, clen, clen, true, false, out, "dspark");
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 3, clen, clen, true, clen == 131072, out, "dspark");
            try verifyAndBenchAttnPair(allocator, &model, &ws, q, sig, k, km, 4, clen, clen, true, clen == 131072, out, "dspark");
        }
    }

    // 4. End-to-End 48-Visit Shared-Prefix Batch Concurrency (w8a16_fp16kv & w8a16_i8kv, c=4 & c=8 at 16K & 128K)
    const e2e_modes = [_]struct { label: []const u8, km: PagerMod.KvCacheMode }{
        .{ .label = "w8a16_fp16kv", .km = .fp16 },
        .{ .label = "w8a16_i8kv", .km = .int8_per32 },
    };
    const e2e_ctxs = [_]u32{ 16384, 131072 };
    const e2e_batches = [_]usize{ 4, 8 };
    const sids = [8]u32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const warmup_e2e: usize = 3;
    const iters_e2e: usize = 10;

    for (e2e_modes) |em| {
        for (e2e_ctxs) |clen| {
            try setupSharedPrefix128kPager(&model, em.km, clen, extra_tail, 8);
            for (e2e_batches) |c_val| {
                var sp: [8]u32 = undefined;
                var toks: [8]u32 = undefined;
                var ref_out: [8]u32 = undefined;
                var l3_out: [8]u32 = undefined;
                for (0..c_val) |bi| {
                    sp[bi] = clen;
                    toks[bi] = @intCast(42 + bi * 13);
                }

                // Exact greedy token parity between shared_prefix=0 (baseline) and shared_prefix=clen (L3 MQ)
                try model.resetConvAndBarriers();
                try runBatchedDecodeStepWithPrefix(&model, &ws, q, sig, k, em.km, abi.HIX2_DENSE_MODE_W8A16, toks[0..c_val], sp[0..c_val], sids[0..c_val], 0, ref_out[0..c_val], null);
                try model.resetConvAndBarriers();
                try runBatchedDecodeStepWithPrefix(&model, &ws, q, sig, k, em.km, abi.HIX2_DENSE_MODE_W8A16, toks[0..c_val], sp[0..c_val], sids[0..c_val], clen, l3_out[0..c_val], null);
                for (0..c_val) |bi| {
                    if (ref_out[bi] != l3_out[bi]) {
                        try out.print("FAIL shared_prefix_e2e parity ({s}, ctx={d}, c={d}, bi={d}): ref={d} l3={d}\n", .{
                            em.label, clen, c_val, bi, ref_out[bi], l3_out[bi],
                        });
                        try out.flush();
                        return error.VerificationFailed;
                    }
                }

                var base_ns: [10]i64 = undefined;
                var l3_ns: [10]i64 = undefined;
                for (0..(warmup_e2e + iters_e2e)) |it| {
                    const t0 = decode.nowNs();
                    try runBatchedDecodeStepWithPrefix(&model, &ws, q, sig, k, em.km, abi.HIX2_DENSE_MODE_W8A16, toks[0..c_val], sp[0..c_val], sids[0..c_val], 0, ref_out[0..c_val], null);
                    const dt: i64 = @intCast(decode.nowNs() - t0);
                    if (it >= warmup_e2e) base_ns[it - warmup_e2e] = dt;
                }
                for (0..(warmup_e2e + iters_e2e)) |it| {
                    const t0 = decode.nowNs();
                    try runBatchedDecodeStepWithPrefix(&model, &ws, q, sig, k, em.km, abi.HIX2_DENSE_MODE_W8A16, toks[0..c_val], sp[0..c_val], sids[0..c_val], clen, l3_out[0..c_val], null);
                    const dt: i64 = @intCast(decode.nowNs() - t0);
                    if (it >= warmup_e2e) l3_ns[it - warmup_e2e] = dt;
                }
                std.mem.sort(i64, &base_ns, {}, std.sort.asc(i64));
                std.mem.sort(i64, &l3_ns, {}, std.sort.asc(i64));
                const base_ms = @as(f64, @floatFromInt(base_ns[iters_e2e / 2])) / 1.0e6;
                const l3_ms = @as(f64, @floatFromInt(l3_ns[iters_e2e / 2])) / 1.0e6;
                const base_agg = @as(f64, @floatFromInt(c_val)) * 1000.0 / base_ms;
                const l3_agg = @as(f64, @floatFromInt(c_val)) * 1000.0 / l3_ms;
                try out.print("[DECODE_L3_E2E] mode={s} ctx={d} c={d} parity=exact base_ms={d:.2} ({d:.2} tok/s) l3_ms={d:.2} ({d:.2} tok/s) speedup={d:.2}x\n", .{
                    em.label, clen, c_val, base_ms, base_agg, l3_ms, l3_agg, base_ms / l3_ms,
                });
                try out.flush();
            }
        }
    }
}

test "L3 MQ target parameterization and split_kv alignment" {
    const gfx1030 = batched_decode.L3MqTarget.fromGpuInfo(.{
        .dev_idx = 0,
        .gpu_id = 0,
        .drm_render_minor = 128,
        .simd_count = 144,
        .gfx_target = hal.parseGfxTarget("gfx1030"),
        .simd_per_cu = 2,
    });
    const gfx1100 = batched_decode.L3MqTarget.fromGpuInfo(.{
        .dev_idx = 0,
        .gpu_id = 0,
        .drm_render_minor = 128,
        .simd_count = 192,
        .gfx_target = hal.parseGfxTarget("gfx1100"),
        .simd_per_cu = 2,
    });

    try std.testing.expectEqual(@as(u32, 72), gfx1030.cu_count);
    try std.testing.expect(!gfx1030.isRdna3());
    try std.testing.expectEqual(@as(u32, 96), gfx1100.cu_count);
    try std.testing.expect(gfx1100.isRdna3());

    // Verify 16K/32K/128K split_kv alignment (multiple of 16) and >= 96 splits across 2^k cliffs
    for ([_]u32{ 16383, 16384, 16387, 32767, 32768, 32771, 131071, 131072, 131075 }) |pos| {
        const sk_30 = batched_decode.computeL3MqSplitKv(pos, gfx1030);
        const ns_30 = pos / sk_30 + 1;
        try std.testing.expectEqual(@as(u32, 0), sk_30 % PagerMod.BLOCK_SIZE);
        try std.testing.expect(ns_30 >= 96 and ns_30 <= 193);

        const sk_11 = batched_decode.computeL3MqSplitKv(pos, gfx1100);
        const ns_11 = pos / sk_11 + 1;
        try std.testing.expectEqual(@as(u32, 0), sk_11 % PagerMod.BLOCK_SIZE);
        try std.testing.expect(ns_11 >= 96 and ns_11 <= 193);
    }

    // Verify arch/batch crossover gate matches E2E and DSpark expectations
    try std.testing.expect(batched_decode.shouldUseL3Mq(0, 16384, 2, 16385, gfx1030));
    try std.testing.expect(batched_decode.shouldUseL3Mq(0, 16384, 3, 16386, gfx1030));
    try std.testing.expect(batched_decode.shouldUseL3Mq(0, 16384, 4, 16387, gfx1030));
    try std.testing.expect(batched_decode.shouldUseL3Mq(0, 16384, 8, 16384, gfx1030));

    try std.testing.expect(!batched_decode.shouldUseL3Mq(0, 16384, 2, 16385, gfx1100));
    try std.testing.expect(batched_decode.shouldUseL3Mq(0, 32768, 2, 32769, gfx1100));
    try std.testing.expect(batched_decode.shouldUseL3Mq(0, 16384, 3, 16386, gfx1100));
    try std.testing.expect(batched_decode.shouldUseL3Mq(0, 16384, 4, 16387, gfx1100));
    try std.testing.expect(batched_decode.shouldUseL3Mq(0, 131072, 4, 131075, gfx1100));
}
