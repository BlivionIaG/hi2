const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const pack_qwen4 = @import("pack.zig");
const pack_qwen4_test = @import("pack_test.zig");
const tokenizer_mod = @import("../../loader/tokenizer.zig");
const io_uring_http = @import("../../server/io_uring_http.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const spec = @import("../../spec/spec.zig");
const runner = @import("runner.zig");

const Qwen4Engine = runner.Qwen4Engine;
const PleStorageMode = runner.PleStorageMode;

// ---------------------------------------------------------------------------
// End-to-End GPU + Pack + HTTP Server Self-Test (`--test-qwen4-e2e`)
// ---------------------------------------------------------------------------

pub fn loopbackTcpExchange(allocator: std.mem.Allocator, port: u16, req_bytes: []const u8, expect_substr: []const u8) !void {
    const fd_rc = linux.socket(linux.AF.INET, linux.SOCK.STREAM | linux.SOCK.CLOEXEC, 0);
    if (linux.errno(fd_rc) != .SUCCESS) return error.SocketFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    const sa = linux.sockaddr.in{
        .family = linux.AF.INET,
        .port = std.mem.nativeToBig(u16, port),
        .addr = @bitCast([4]u8{ 127, 0, 0, 1 }),
    };
    if (linux.errno(linux.connect(fd, @ptrCast(&sa), @sizeOf(linux.sockaddr.in))) != .SUCCESS) return error.ConnectFailed;
    try util.common.writeAllFd(fd, req_bytes);

    var resp = std.ArrayList(u8).empty;
    defer resp.deinit(allocator);
    var tmp: [4096]u8 = undefined;
    var tries: usize = 0;
    while (tries < 4000) : (tries += 1) {
        const rrc = linux.read(fd, &tmp, tmp.len);
        if (linux.errno(rrc) != .SUCCESS) return error.ReadFailed;
        if (rrc == 0) break;
        try resp.appendSlice(allocator, tmp[0..rrc]);
    }
    if (std.mem.indexOf(u8, resp.items, expect_substr) == null) return error.AssertionFailed;
}

const Qwen4LoopbackCtx = struct {
    port: u16,
    served_model_name: []const u8,
    stop_flag: *std.atomic.Value(bool),
    err_flag: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
    checks: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

fn qwen4LoopbackClientFn(ctx: *Qwen4LoopbackCtx) void {
    defer ctx.stop_flag.store(true, .release);
    const alloc = std.heap.page_allocator;

    loopbackTcpExchange(alloc, ctx.port, "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "\"zero_rocm\":true") catch {
        ctx.err_flag.store(1, .release);
        return;
    };
    _ = ctx.checks.fetchAdd(1, .acq_rel);

    loopbackTcpExchange(alloc, ctx.port, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", ctx.served_model_name) catch {
        ctx.err_flag.store(2, .release);
        return;
    };
    _ = ctx.checks.fetchAdd(1, .acq_rel);

    const chat_body = std.fmt.allocPrint(
        alloc,
        "{{\"model\":\"{s}\",\"stream\":true,\"max_tokens\":4,\"temperature\":0,\"messages\":[{{\"role\":\"user\",\"content\":\"Hello Qwen4\"}}]}}",
        .{ctx.served_model_name},
    ) catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    defer alloc.free(chat_body);
    const chat_req = std.fmt.allocPrint(
        alloc,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ chat_body.len, chat_body },
    ) catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    defer alloc.free(chat_req);

    loopbackTcpExchange(alloc, ctx.port, chat_req, "data: [DONE]") catch {
        ctx.err_flag.store(4, .release);
        return;
    };
    _ = ctx.checks.fetchAdd(1, .acq_rel);

    // 4. Qwen4 multimodal image_url must cleanly reject with HTTP 422 (never 500)
    const mm_body = std.fmt.allocPrint(
        alloc,
        "{{\"model\":\"{s}\",\"max_tokens\":4,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/x-portable-pixmap;base64,UDYKMSAxCjI1NQoBAgM=\"}}}},{{\"type\":\"text\",\"text\":\"Describe\"}}]}}]}}",
        .{ctx.served_model_name},
    ) catch {
        ctx.err_flag.store(5, .release);
        return;
    };
    defer alloc.free(mm_body);
    const mm_req = std.fmt.allocPrint(
        alloc,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ mm_body.len, mm_body },
    ) catch {
        ctx.err_flag.store(5, .release);
        return;
    };
    defer alloc.free(mm_req);
    loopbackTcpExchange(alloc, ctx.port, mm_req, "HTTP/1.1 422 Unprocessable Entity") catch {
        ctx.err_flag.store(6, .release);
        return;
    };
    _ = ctx.checks.fetchAdd(1, .acq_rel);

    // 5. Prometheus metrics confirm 422=1 and 500=0
    loopbackTcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_http_errors_total{code=\"500\"} 0") catch {
        ctx.err_flag.store(7, .release);
        return;
    };
    loopbackTcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_http_errors_total{code=\"422\"} 1") catch {
        ctx.err_flag.store(8, .release);
        return;
    };
    _ = ctx.checks.fetchAdd(1, .acq_rel);
}

pub fn runQwen4ServerLoopbackCheck(
    allocator: std.mem.Allocator,
    eng: *Qwen4Engine,
    tok: ?*const @import("../../loader/tokenizer.zig").BpeTokenizer,
    srv_cfg: io_uring_http.ServerConfig,
    out: anytype,
) !void {
    var srv = try io_uring_http.IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, eng.backend(), tok, srv_cfg);
    var srv_freed = false;
    errdefer if (!srv_freed) srv.deinit();

    const bound_port = srv.bound_port;
    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = Qwen4LoopbackCtx{
        .port = bound_port,
        .served_model_name = srv_cfg.served_model_name,
        .stop_flag = &stop_flag,
    };
    const thr = try std.Thread.spawn(.{}, qwen4LoopbackClientFn, .{&ctx});
    const run_res = srv.run(&stop_flag);
    stop_flag.store(true, .release);
    srv.deinit();
    srv_freed = true;
    thr.join();
    try run_res;

    if (ctx.err_flag.load(.acquire) != 0 or ctx.checks.load(.acquire) != 5) {
        try out.print("[FAIL] qwen4_server_loopback: err={d} checks={d}/5\n", .{ ctx.err_flag.load(.acquire), ctx.checks.load(.acquire) });
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_server_loopback (port={d} checks=5/5 health+models+chat_sse_done+img_422+metrics_500_0)\n", .{bound_port});
}

fn drainQwen4DeltasForPair(
    allocator: std.mem.Allocator,
    eng: *Qwen4Engine,
    id0: u64,
    out0: *std.ArrayList(u32),
    done0: *bool,
    id1: ?u64,
    out1: ?*std.ArrayList(u32),
    done1: ?*bool,
) !void {
    const ds = try eng.takeDeltas(allocator);
    defer allocator.free(ds);
    for (ds) |d| {
        if (d.req_id == id0) {
            if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > out0.items.len) {
                try out0.append(allocator, d.token_id);
            }
            if (d.finished) done0.* = true;
        } else if (id1 != null and d.req_id == id1.?) {
            if (out1) |o1| {
                if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > o1.items.len) {
                    try o1.append(allocator, d.token_id);
                }
            }
            if (done1) |dn1| {
                if (d.finished) dn1.* = true;
            }
        }
    }
}

fn runQwen4PromptAndCollect(
    allocator: std.mem.Allocator,
    eng: *Qwen4Engine,
    prompt: []const u32,
    max_tokens: u32,
) ![]u32 {
    var out = std.ArrayList(u32).empty;
    errdefer out.deinit(allocator);
    const id = try eng.enqueue(prompt, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    var done = false;
    var guard: usize = 0;
    while (!done) {
        if (guard > 4096) return error.Timeout;
        guard += 1;
        _ = try eng.step();
        try drainQwen4DeltasForPair(allocator, eng, id, &out, &done, null, null, null);
    }
    return try out.toOwnedSlice(allocator);
}

fn runQwen4TwoStaggeredAndCollect(
    allocator: std.mem.Allocator,
    eng: *Qwen4Engine,
    p0: []const u32,
    p1: []const u32,
    max_tokens: u32,
    stagger_decode_steps: usize,
) !struct { tok0: []u32, tok1: []u32 } {
    var o0 = std.ArrayList(u32).empty;
    errdefer o0.deinit(allocator);
    var o1 = std.ArrayList(u32).empty;
    errdefer o1.deinit(allocator);

    const id0 = try eng.enqueue(p0, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    var d0 = false;
    while (o0.items.len < stagger_decode_steps and !d0) {
        _ = try eng.step();
        try drainQwen4DeltasForPair(allocator, eng, id0, &o0, &d0, null, null, null);
    }
    const id1 = try eng.enqueue(p1, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    var d1 = false;
    var guard: usize = 0;
    while (!d0 or !d1) {
        if (guard > 8192) return error.Timeout;
        guard += 1;
        _ = try eng.step();
        try drainQwen4DeltasForPair(allocator, eng, id0, &o0, &d0, id1, &o1, &d1);
    }
    return .{
        .tok0 = try o0.toOwnedSlice(allocator),
        .tok1 = try o1.toOwnedSlice(allocator),
    };
}

pub fn runTestQwen4E2E(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_qwen4_e2e");
    defer {
        inline for (.{ "config.json", "model.safetensors", "model.hix2pack", "qwen4_kv_spill.bin" }) |fname| {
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

    try pack_qwen4_test.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

    const prompt = [_]u32{ 5, 19, 42, 7, 99 };
    var single_gen: [3]u32 = undefined;
    const logits_ram = blk: {
        var eng = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-e2e-synth",
            .ple_storage = .ram,
        });
        defer eng.deinit();
        if (eng.w.ple_storage != .ram) return error.VerificationFailed;

        const vocab: usize = eng.w.mc.vocab_size;

        // 1. Single-shot prefill on slot 0 -> read FP32 logits + 3 greedy decode steps
        const sl0 = &eng.slots[0];
        try eng.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);
        const single_tok0 = try eng.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_single = try allocator.alloc(f32, vocab);
        errdefer allocator.free(logits_single);
        try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_single), eng.scratch.logits);

        single_gen[0] = single_tok0;
        try sl0.history.append(allocator, single_tok0);
        for (1..3) |step_i| {
            const t = try eng.forwardChunk(sl0, sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len], @intCast(5 + step_i - 1), true, .{});
            single_gen[step_i] = t;
            try sl0.history.append(allocator, t);
        }

        // 2. Chunked prefill (chunks [0..3] then [3..5]) on slot 1 -> compare logits + 3 decode steps
        const sl1 = &eng.slots[1];
        try eng.zeroSlotState(sl1);
        sl1.history.clearRetainingCapacity();
        try sl1.history.appendSlice(allocator, &prompt);
        _ = try eng.forwardChunk(sl1, prompt[0..3], 0, false, .{});
        const chunk_tok0 = try eng.forwardChunk(sl1, prompt[3..5], 3, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_chunked = try allocator.alloc(f32, vocab);
        defer allocator.free(logits_chunked);
        try eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_chunked), eng.scratch.logits);

        var num: f64 = 0.0;
        var den: f64 = 0.0;
        for (logits_single, logits_chunked) |a, b| {
            if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                try out.print("[FAIL] qwen4_e2e_logits: non-finite logit observed\n", .{});
                return error.VerificationFailed;
            }
            const da = @as(f64, a) - @as(f64, b);
            num += da * da;
            den += @as(f64, a) * @as(f64, a);
        }
        const rel_l2: f64 = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
        if (!(rel_l2 <= 5e-3) or !std.math.isFinite(rel_l2) or !(den > 0.0)) {
            try out.print("[FAIL] qwen4_e2e_chunked_vs_single: rel_l2={e:.3} den={e:.3}\n", .{ rel_l2, den });
            return error.VerificationFailed;
        }

        var chunk_gen: [3]u32 = undefined;
        chunk_gen[0] = chunk_tok0;
        try sl1.history.append(allocator, chunk_tok0);
        for (1..3) |step_i| {
            const t = try eng.forwardChunk(sl1, sl1.history.items[sl1.history.items.len - 1 .. sl1.history.items.len], @intCast(5 + step_i - 1), true, .{});
            chunk_gen[step_i] = t;
            try sl1.history.append(allocator, t);
        }
        sl0.history.clearRetainingCapacity();
        sl1.history.clearRetainingCapacity();

        // 3. EngineBackend enqueue/step/takeDeltas check
        const req_id = try eng.backend().enqueue(&prompt, &.{}, .{ .max_tokens = 3, .temperature = 0.0 }, null);
        var sched_gen = std.ArrayList(u32).empty;
        defer sched_gen.deinit(allocator);
        var loops: usize = 0;
        while (eng.backend().hasActiveWork() and loops < 32) : (loops += 1) {
            _ = try eng.backend().step();
            const ds = try eng.backend().takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                if (d.req_id == req_id) try sched_gen.append(allocator, d.token_id);
            }
        }
        if (sched_gen.items.len == 0 or sched_gen.items[0] != single_gen[0]) {
            try out.print("[FAIL] qwen4_e2e_backend: unexpected generated tokens\n", .{});
            return error.VerificationFailed;
        }

        try out.print(
            "[PASS] qwen4_e2e_forward (4L synth, chunk3+2 vs single5 rel_l2={e:.3}, single={d},{d},{d}, chunk={d},{d},{d})\n",
            .{ rel_l2, single_gen[0], single_gen[1], single_gen[2], chunk_gen[0], chunk_gen[1], chunk_gen[2] },
        );

        // 4. HTTP loopback SSE check through EngineBackend
        const srv_cfg = io_uring_http.ServerConfig{
            .served_model_name = "qwen4-e2e-synth",
            .chat_template = .chatml,
            .default_eos_id = eng.w.mc.eos_token_id,
        };
        try runQwen4ServerLoopbackCheck(allocator, eng, null, srv_cfg, out);
        break :blk logits_single;
    };
    defer allocator.free(logits_ram);

    // 5. Verify disk PLE mode matches RAM PLE mode identically on synthetic 4L pack
    {
        var eng_disk = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 64,
            .max_chunk = 8,
            .max_active_seqs = 1,
            .served_model_name = "qwen4-e2e-synth",
            .ple_storage = .disk,
        });
        defer eng_disk.deinit();
        if (eng_disk.w.ple_storage != .disk) return error.VerificationFailed;

        const sl0 = &eng_disk.slots[0];
        try eng_disk.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);

        var disk_gen: [3]u32 = undefined;
        disk_gen[0] = try eng_disk.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_disk = try allocator.alloc(f32, eng_disk.w.mc.vocab_size);
        defer allocator.free(logits_disk);
        try eng_disk.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_disk), eng_disk.scratch.logits);

        try sl0.history.append(allocator, disk_gen[0]);
        for (1..3) |step_i| {
            const t = try eng_disk.forwardChunk(sl0, sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len], @intCast(5 + step_i - 1), true, .{});
            disk_gen[step_i] = t;
            try sl0.history.append(allocator, t);
        }
        sl0.history.clearRetainingCapacity();

        var num_d: f64 = 0.0;
        var den_d: f64 = 0.0;
        for (logits_ram, logits_disk) |a, b| {
            const da = @as(f64, a) - @as(f64, b);
            num_d += da * da;
            den_d += @as(f64, a) * @as(f64, a);
        }
        const disk_rel_l2: f64 = if (den_d > 0.0) @sqrt(num_d / den_d) else @sqrt(num_d);
        if (!(disk_rel_l2 <= 1e-6) or !std.mem.eql(u32, &single_gen, &disk_gen)) {
            try out.print("[FAIL] qwen4_e2e_ple_ram_vs_disk: rel_l2={e:.3} ram={any} disk={any}\n", .{ disk_rel_l2, single_gen, disk_gen });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_e2e_ple_ram_vs_disk (rel_l2={e:.3}, 3/3 tok exact)\n", .{disk_rel_l2});
    }

    // 6. Qwen4 3-tier Radix KV offload (VRAM -> Host RAM -> Disk -> RAM -> VRAM) parity
    {
        const spill_path = try std.fmt.allocPrint(allocator, "{s}/qwen4_kv_spill.bin", .{tmp_dir});
        defer allocator.free(spill_path);

        var p_a: [80]u32 = undefined;
        var p_b: [80]u32 = undefined;
        var p_c: [80]u32 = undefined;
        for (0..80) |i| {
            p_a[i] = @intCast(1 + (i * 17 + 13) % 120);
            p_b[i] = @intCast(1 + (i * 29 + 47) % 120);
            p_c[i] = @intCast(1 + (i * 43 + 89) % 120);
        }

        var eng_kv = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 32,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-e2e-kv3tier",
            .ple_storage = .ram,
            .kv_blocks_per_layer = 10,
            .kv_offload_ram_slots = 4,
            .kv_offload_disk_path = spill_path,
        });
        defer eng_kv.deinit();

        const tok_a_cold = try runQwen4PromptAndCollect(allocator, eng_kv, &p_a, 4);
        defer allocator.free(tok_a_cold);

        const tok_b = try runQwen4PromptAndCollect(allocator, eng_kv, &p_b, 4);
        defer allocator.free(tok_b);
        const tok_c = try runQwen4PromptAndCollect(allocator, eng_kv, &p_c, 4);
        defer allocator.free(tok_c);

        if (eng_kv.total_kv_offload_demotions == 0 or eng_kv.kv_offload.?.stats.spills_to_disk == 0) {
            try out.print("[FAIL] qwen4_kv_radix_offload_3tier: demotions={d} spills={d}\n", .{
                eng_kv.total_kv_offload_demotions,
                eng_kv.kv_offload.?.stats.spills_to_disk,
            });
            return error.VerificationFailed;
        }

        const hits_before = eng_kv.total_radix_hits;
        const prom_before = eng_kv.total_kv_offload_promotions;
        const saved_before = eng_kv.total_prefill_tokens_saved;
        const tok_a_hot = try runQwen4PromptAndCollect(allocator, eng_kv, &p_a, 4);
        defer allocator.free(tok_a_hot);

        if (eng_kv.total_radix_hits <= hits_before or eng_kv.total_kv_offload_promotions <= prom_before or eng_kv.total_prefill_tokens_saved <= saved_before) {
            try out.print("[FAIL] qwen4_kv_radix_offload_3tier: no hot reload hit (hits={d}->{d}, prom={d}->{d}, saved={d}->{d})\n", .{
                hits_before,
                eng_kv.total_radix_hits,
                prom_before,
                eng_kv.total_kv_offload_promotions,
                saved_before,
                eng_kv.total_prefill_tokens_saved,
            });
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, tok_a_cold, tok_a_hot)) {
            try out.print("[FAIL] qwen4_kv_radix_offload_3tier: parity mismatch cold={any} hot={any}\n", .{ tok_a_cold, tok_a_hot });
            return error.VerificationFailed;
        }
        eng_kv.clearRadixCache();
        const kvo = &eng_kv.kv_offload.?;
        if (eng_kv.kv_pager.?.freeBlocksRemaining(0) != 10 or kvo.freeRamSlots() != 4 or kvo.freeDiskSlots() != kvo.max_disk_slots) {
            try out.print("[FAIL] qwen4_kv_radix_offload_3tier: leak vram={d}/10 ram={d}/4 disk={d}/{d}\n", .{
                eng_kv.kv_pager.?.freeBlocksRemaining(0),
                kvo.freeRamSlots(),
                kvo.freeDiskSlots(),
                kvo.max_disk_slots,
            });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_kv_radix_offload_3tier (demotions={d} spills={d} promotions={d} hits={d} saved_tok={d}): exact=true\n", .{
            eng_kv.total_kv_offload_demotions,
            kvo.stats.spills_to_disk,
            eng_kv.total_kv_offload_promotions,
            eng_kv.total_radix_hits,
            eng_kv.total_prefill_tokens_saved,
        });
    }

    // 7. Qwen4 Live Preemption Swap-Out / Swap-In E2E Parity
    {
        var p0: [80]u32 = undefined;
        var p1: [80]u32 = undefined;
        for (0..80) |i| {
            p0[i] = @intCast(1 + (i * 19 + 23) % 120);
            p1[i] = @intCast(1 + (i * 37 + 61) % 120);
        }

        const base = blk: {
            var eng_base = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
                .max_seq_len = 128,
                .max_chunk = 32,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-e2e-base",
                .ple_storage = .ram,
                .kv_blocks_per_layer = 48,
            });
            defer eng_base.deinit();

            const res = try runQwen4TwoStaggeredAndCollect(allocator, eng_base, &p0, &p1, 20, 5);
            if (eng_base.total_preemptions != 0) {
                allocator.free(res.tok0);
                allocator.free(res.tok1);
                return error.VerificationFailed;
            }
            break :blk res;
        };
        defer allocator.free(base.tok0);
        defer allocator.free(base.tok1);

        var eng_swap = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 32,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-e2e-swap",
            .ple_storage = .ram,
            .kv_blocks_per_layer = 12,
            .kv_offload_ram_slots = 32,
        });
        defer eng_swap.deinit();

        const swapped = try runQwen4TwoStaggeredAndCollect(allocator, eng_swap, &p0, &p1, 20, 5);
        defer allocator.free(swapped.tok0);
        defer allocator.free(swapped.tok1);

        if (eng_swap.total_preemptions == 0 or eng_swap.total_seq_swaps_out == 0 or eng_swap.total_seq_swaps_in == 0) {
            try out.print("[FAIL] qwen4_kv_live_preempt_swap: preempts={d} swap_out={d} swap_in={d}\n", .{
                eng_swap.total_preemptions,
                eng_swap.total_seq_swaps_out,
                eng_swap.total_seq_swaps_in,
            });
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, base.tok0, swapped.tok0) or !std.mem.eql(u32, base.tok1, swapped.tok1)) {
            try out.print("[FAIL] qwen4_kv_live_preempt_swap: token mismatch vs unpreempted baseline\n", .{});
            return error.VerificationFailed;
        }
        eng_swap.clearRadixCache();
        const kvo_sw = &eng_swap.kv_offload.?;
        if (eng_swap.kv_pager.?.freeBlocksRemaining(0) != 12 or kvo_sw.freeRamSlots() != 32) {
            try out.print("[FAIL] qwen4_kv_live_preempt_swap: leak vram={d}/12 ram={d}/32\n", .{
                eng_swap.kv_pager.?.freeBlocksRemaining(0),
                kvo_sw.freeRamSlots(),
            });
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_kv_live_preempt_swap (preempts={d} swaps_out={d} swaps_in={d} ram_free={d}/32): exact=true\n", .{
            eng_swap.total_preemptions,
            eng_swap.total_seq_swaps_out,
            eng_swap.total_seq_swaps_in,
            kvo_sw.freeRamSlots(),
        });
    }

    // 8. Combined MoE Expert Offload + KV Offload sharing async q_copy queue
    {
        var p_a: [80]u32 = undefined;
        var p_b: [80]u32 = undefined;
        for (0..80) |i| {
            p_a[i] = @intCast(1 + (i * 11 + 5) % 120);
            p_b[i] = @intCast(1 + (i * 31 + 71) % 120);
        }

        const cold_a = blk: {
            var eng_ref = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
                .max_seq_len = 128,
                .max_chunk = 32,
                .max_active_seqs = 1,
                .served_model_name = "qwen4-e2e-comb-ref",
                .ple_storage = .ram,
                .kv_blocks_per_layer = 24,
            });
            defer eng_ref.deinit();
            break :blk try runQwen4PromptAndCollect(allocator, eng_ref, &p_a, 4);
        };
        defer allocator.free(cold_a);

        var eng_comb = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 32,
            .max_active_seqs = 1,
            .served_model_name = "qwen4-e2e-comb",
            .ple_storage = .ram,
            .moe_offload_vram_slots_per_layer = 6,
            .moe_offload_ram_slots_per_layer = 16,
            .moe_lookahead = true,
            .kv_blocks_per_layer = 8,
            .kv_offload_ram_slots = 16,
        });
        defer eng_comb.deinit();

        const tok_a1 = try runQwen4PromptAndCollect(allocator, eng_comb, &p_a, 4);
        defer allocator.free(tok_a1);
        const tok_b = try runQwen4PromptAndCollect(allocator, eng_comb, &p_b, 4);
        defer allocator.free(tok_b);
        var p_c: [80]u32 = undefined;
        for (0..80) |i| p_c[i] = @intCast(1 + (i * 53 + 97) % 120);
        const tok_c = try runQwen4PromptAndCollect(allocator, eng_comb, &p_c, 4);
        defer allocator.free(tok_c);
        const tok_a2 = try runQwen4PromptAndCollect(allocator, eng_comb, &p_a, 4);
        defer allocator.free(tok_a2);

        const ep_stats = eng_comb.w.expert_pager.?.snapshotStats();
        if (ep_stats.misses_h2d == 0 or ep_stats.evictions_clean == 0 or
            eng_comb.total_kv_offload_demotions == 0 or eng_comb.total_kv_offload_promotions == 0)
        {
            try out.print("[FAIL] qwen4_combined_moe_and_kv_offload: moe_miss={d} moe_evict={d} kv_demote={d} kv_prom={d}\n", .{
                ep_stats.misses_h2d,
                ep_stats.evictions_clean,
                eng_comb.total_kv_offload_demotions,
                eng_comb.total_kv_offload_promotions,
            });
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, cold_a, tok_a1) or !std.mem.eql(u32, cold_a, tok_a2)) {
            try out.print("[FAIL] qwen4_combined_moe_and_kv_offload: parity mismatch ref={any} a1={any} a2={any}\n", .{ cold_a, tok_a1, tok_a2 });
            return error.VerificationFailed;
        }
        eng_comb.clearRadixCache();
        if (eng_comb.kv_pager.?.freeBlocksRemaining(0) != 8 or eng_comb.kv_offload.?.freeRamSlots() != 16) {
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_combined_moe_and_kv_offload (moe_miss={d} moe_evict={d} kv_demote={d} kv_prom={d}): exact=true\n", .{
            ep_stats.misses_h2d,
            ep_stats.evictions_clean,
            eng_comb.total_kv_offload_demotions,
            eng_comb.total_kv_offload_promotions,
        });
    }

    // 9. Qwen4 B=4 Continuous Decode + Mixed Ragged Prefill/Decode Parity & Speedup
    {
        const n_prompts = 4;
        var prompts: [n_prompts][]u32 = undefined;
        var solo_toks: [n_prompts][]u32 = undefined;
        const prompt_lens = [_]usize{ 12, 16, 20, 14 };
        for (0..n_prompts) |pi| {
            prompts[pi] = try allocator.alloc(u32, prompt_lens[pi]);
            for (0..prompt_lens[pi]) |j| {
                prompts[pi][j] = @intCast(1 + (j * (13 + pi * 7) + pi * 29 + 5) % 120);
            }
        }
        defer for (0..n_prompts) |pi| allocator.free(prompts[pi]);

        const gen_len: u32 = 8;

        // 9a. Solo execution baseline (4 sequential requests)
        var eng_batch = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 32,
            .max_active_seqs = 4,
            .served_model_name = "qwen4-e2e-batch4",
            .ple_storage = .ram,
            .kv_blocks_per_layer = 64,
        });
        defer eng_batch.deinit();

        const t_solo0 = util.common.nowNs();
        for (0..n_prompts) |pi| {
            solo_toks[pi] = try runQwen4PromptAndCollect(allocator, eng_batch, prompts[pi], gen_len);
        }
        const t_solo1 = util.common.nowNs();
        defer for (0..n_prompts) |pi| allocator.free(solo_toks[pi]);
        const solo_ms: f64 = @as(f64, @floatFromInt(t_solo1 - t_solo0)) / 1.0e6;

        eng_batch.clearRadixCache();

        // 9b. B=4 concurrent continuous batch execution
        var batch_outs: [n_prompts]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
        defer for (&batch_outs) |*bo| bo.deinit(allocator);
        var batch_ids: [n_prompts]u64 = undefined;
        var batch_done: [n_prompts]bool = .{ false, false, false, false };

        const t_bat0 = util.common.nowNs();
        for (0..n_prompts) |pi| {
            batch_ids[pi] = try eng_batch.enqueue(prompts[pi], &.{}, .{ .max_tokens = gen_len, .temperature = 0.0 }, null);
        }
        var guard_b: usize = 0;
        while (!(batch_done[0] and batch_done[1] and batch_done[2] and batch_done[3])) {
            if (guard_b > 8192) return error.Timeout;
            guard_b += 1;
            _ = try eng_batch.step();
            const ds = try eng_batch.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                for (0..n_prompts) |pi| {
                    if (d.req_id == batch_ids[pi]) {
                        if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > batch_outs[pi].items.len) {
                            try batch_outs[pi].append(allocator, d.token_id);
                        }
                        if (d.finished) batch_done[pi] = true;
                    }
                }
            }
        }
        const t_bat1 = util.common.nowNs();
        const bat_ms: f64 = @as(f64, @floatFromInt(t_bat1 - t_bat0)) / 1.0e6;

        for (0..n_prompts) |pi| {
            if (!std.mem.eql(u32, solo_toks[pi], batch_outs[pi].items)) {
                try out.print("[FAIL] qwen4_batched_decode_parity: seq={d} solo={any} batch={any}\n", .{ pi, solo_toks[pi], batch_outs[pi].items });
                return error.VerificationFailed;
            }
        }

        // 9c. Mixed ragged prefill + decode (p0+p1 decoding while p2 prefills concurrently)
        eng_batch.clearRadixCache();
        var rag_outs: [3]std.ArrayList(u32) = .{ .empty, .empty, .empty };
        defer for (&rag_outs) |*ro| ro.deinit(allocator);
        var rag_done: [3]bool = .{ false, false, false };
        const rag_id0 = try eng_batch.enqueue(prompts[0], &.{}, .{ .max_tokens = gen_len, .temperature = 0.0 }, null);
        const rag_id1 = try eng_batch.enqueue(prompts[1], &.{}, .{ .max_tokens = gen_len, .temperature = 0.0 }, null);
        while (rag_outs[0].items.len < 2 or rag_outs[1].items.len < 2) {
            _ = try eng_batch.step();
            try drainQwen4DeltasForPair(allocator, eng_batch, rag_id0, &rag_outs[0], &rag_done[0], rag_id1, &rag_outs[1], &rag_done[1]);
        }
        const rag_id2 = try eng_batch.enqueue(prompts[2], &.{}, .{ .max_tokens = gen_len, .temperature = 0.0 }, null);
        var guard_r: usize = 0;
        while (!(rag_done[0] and rag_done[1] and rag_done[2])) {
            if (guard_r > 8192) return error.Timeout;
            guard_r += 1;
            _ = try eng_batch.step();
            const ds = try eng_batch.takeDeltas(allocator);
            defer allocator.free(ds);
            const rids3 = [_]u64{ rag_id0, rag_id1, rag_id2 };
            for (ds) |d| {
                for (rids3, 0..) |rid, ri| {
                    if (d.req_id == rid) {
                        if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > rag_outs[ri].items.len) {
                            try rag_outs[ri].append(allocator, d.token_id);
                        }
                        if (d.finished) rag_done[ri] = true;
                    }
                }
            }
        }
        for (0..3) |ri| {
            if (!std.mem.eql(u32, solo_toks[ri], rag_outs[ri].items)) {
                try out.print("[FAIL] qwen4_ragged_prefill_decode_parity: seq={d} solo={any} ragged={any}\n", .{ ri, solo_toks[ri], rag_outs[ri].items });
                return error.VerificationFailed;
            }
        }
        const speedup: f64 = if (bat_ms > 0.0) solo_ms / bat_ms else 1.0;
        try out.print(
            "[PASS] qwen4_batched_decode_and_ragged_parity (B=4 exact=4/4, ragged_mix=3/3, solo={d:.2}ms batch={d:.2}ms speedup={d:.2}x)\n",
            .{ solo_ms, bat_ms, speedup },
        );

        // 10. B=4 Concurrent Async KFD-Signaled Disk PLE Parity
        var eng_disk_b = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 32,
            .max_active_seqs = 4,
            .served_model_name = "qwen4-e2e-batch4-disk",
            .ple_storage = .disk,
            .kv_blocks_per_layer = 64,
        });
        defer eng_disk_b.deinit();

        var disk_outs: [n_prompts]std.ArrayList(u32) = .{ .empty, .empty, .empty, .empty };
        defer for (&disk_outs) |*do| do.deinit(allocator);
        var disk_ids: [n_prompts]u64 = undefined;
        var disk_done: [n_prompts]bool = .{ false, false, false, false };
        for (0..n_prompts) |pi| {
            disk_ids[pi] = try eng_disk_b.enqueue(prompts[pi], &.{}, .{ .max_tokens = gen_len, .temperature = 0.0 }, null);
        }
        var guard_d: usize = 0;
        while (!(disk_done[0] and disk_done[1] and disk_done[2] and disk_done[3])) {
            if (guard_d > 8192) return error.Timeout;
            guard_d += 1;
            _ = try eng_disk_b.step();
            const ds = try eng_disk_b.takeDeltas(allocator);
            defer allocator.free(ds);
            for (ds) |d| {
                for (0..n_prompts) |pi| {
                    if (d.req_id == disk_ids[pi]) {
                        if (!d.finished or d.finish_reason.len == 0 or d.completion_tokens > disk_outs[pi].items.len) {
                            try disk_outs[pi].append(allocator, d.token_id);
                        }
                        if (d.finished) disk_done[pi] = true;
                    }
                }
            }
        }
        for (0..n_prompts) |pi| {
            if (!std.mem.eql(u32, solo_toks[pi], disk_outs[pi].items)) {
                try out.print("[FAIL] qwen4_batched_disk_ple_async_parity: seq={d} solo={any} disk_batch={any}\n", .{ pi, solo_toks[pi], disk_outs[pi].items });
                return error.VerificationFailed;
            }
        }
        try out.print("[PASS] qwen4_batched_disk_ple_async_parity (B=4 disk_async_ple exact=4/4)\n", .{});
    }

    // 11. Qwen4 int8_per32 E2E Engine + Radix Prefix Parity Check
    {
        var eng_i8 = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 32,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-e2e-int8kv",
            .ple_storage = .ram,
            .kv_mode = .int8_per32,
            .kv_blocks_per_layer = 16,
        });
        defer eng_i8.deinit();

        if (eng_i8.kv_pager.?.mode != .int8_per32 or eng_i8.kv_pager.?.block_bytes != 18432) {
            return error.VerificationFailed;
        }

        const sl0 = &eng_i8.slots[0];
        try eng_i8.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, &prompt);
        _ = try eng_i8.forwardChunk(sl0, &prompt, 0, true, .{ .max_tokens = 3, .temperature = 0.0 });
        const logits_i8 = try allocator.alloc(f32, eng_i8.w.mc.vocab_size);
        defer allocator.free(logits_i8);
        try eng_i8.scratch_arena.copyOut(device, std.mem.sliceAsBytes(logits_i8), eng_i8.scratch.logits);
        sl0.history.clearRetainingCapacity();
        eng_i8.kv_pager.?.freeSequence(0);

        var dot: f64 = 0.0;
        var na: f64 = 0.0;
        var nb: f64 = 0.0;
        for (logits_ram, logits_i8) |a, b| {
            const fa: f64 = a;
            const fb: f64 = b;
            dot += fa * fb;
            na += fa * fa;
            nb += fb * fb;
        }
        const cos_sim = if (na > 0.0 and nb > 0.0) dot / (@sqrt(na) * @sqrt(nb)) else 0.0;
        if (cos_sim < 0.995) {
            try out.print("[FAIL] qwen4_e2e_int8_per32_logits: cos_sim={d:.6}\n", .{cos_sim});
            return error.VerificationFailed;
        }

        var p_rad: [48]u32 = undefined;
        for (0..48) |i| p_rad[i] = @intCast(1 + (i * 23 + 11) % 120);
        const tok_cold = try runQwen4PromptAndCollect(allocator, eng_i8, &p_rad, 4);
        defer allocator.free(tok_cold);
        const hits_before = eng_i8.total_radix_hits;
        const saved_before = eng_i8.total_prefill_tokens_saved;
        const tok_hot = try runQwen4PromptAndCollect(allocator, eng_i8, &p_rad, 4);
        defer allocator.free(tok_hot);

        if (eng_i8.total_radix_hits <= hits_before or eng_i8.total_prefill_tokens_saved <= saved_before) {
            try out.print("[FAIL] qwen4_e2e_int8_per32_radix: expected radix hit\n", .{});
            return error.VerificationFailed;
        }
        if (!std.mem.eql(u32, tok_cold, tok_hot)) {
            try out.print("[FAIL] qwen4_e2e_int8_per32_radix: cold={any} hot={any}\n", .{ tok_cold, tok_hot });
            return error.VerificationFailed;
        }
        eng_i8.clearRadixCache();
        if (eng_i8.kv_pager.?.freeBlocksRemaining(0) != 16) {
            return error.VerificationFailed;
        }
        try out.print("[PASS] qwen4_e2e_int8_per32_and_radix (blk=18432B, cos={d:.6}, hits={d}, saved={d}): exact=true\n", .{
            cos_sim, eng_i8.total_radix_hits, eng_i8.total_prefill_tokens_saved,
        });
    }

    // 12. Qwen4 QSA Sparse Working-Set Pool E2E Parity (FP16 + INT8_per32)
    {
        const modes = [_]KvPagerMod.KvCacheMode{ .fp16, .int8_per32 };
        var total_hits: u64 = 0;
        var total_misses: u64 = 0;
        var total_evictions: u64 = 0;
        var total_warmups: u64 = 0;
        var total_blits: u64 = 0;

        for (modes) |mode| {
            var eng_ref = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
                .max_seq_len = 160,
                .max_chunk = 128,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-e2e-ws-ref",
                .ple_storage = .ram,
                .kv_mode = mode,
                .kv_blocks_per_layer = 32,
                .qsa_ws_vram_slots = 0,
                .qsa_ws_indexer_budget_override = 24,
            });
            defer eng_ref.deinit();

            var eng_ws = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
                .max_seq_len = 160,
                .max_chunk = 128,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-e2e-ws",
                .ple_storage = .ram,
                .kv_mode = mode,
                .qsa_ws_vram_slots = 10,
                .qsa_ws_indexer_budget_override = 24,
            });
            defer eng_ws.deinit();

            if (eng_ws.kv_pager != null or eng_ws.qsa_ws == null) return error.VerificationFailed;

            var p0: [112]u32 = undefined;
            var p1: [112]u32 = undefined;
            for (0..112) |i| {
                p0[i] = @intCast(1 + (i * 19 + 5) % 120);
                p1[i] = @intCast(1 + (i * 29 + 13) % 120);
            }

            const vocab: usize = eng_ref.w.mc.vocab_size;
            const ref_logits = try allocator.alloc(f32, vocab);
            defer allocator.free(ref_logits);
            const ws_logits = try allocator.alloc(f32, vocab);
            defer allocator.free(ws_logits);

            const rs0 = &eng_ref.slots[0];
            const rs1 = &eng_ref.slots[1];
            const ws0 = &eng_ws.slots[0];
            const ws1 = &eng_ws.slots[1];
            defer {
                rs0.history.clearRetainingCapacity();
                rs1.history.clearRetainingCapacity();
                ws0.history.clearRetainingCapacity();
                ws1.history.clearRetainingCapacity();
            }

            try eng_ref.zeroSlotState(rs0);
            try eng_ref.zeroSlotState(rs1);
            try eng_ws.zeroSlotState(ws0);
            try eng_ws.zeroSlotState(ws1);

            try rs0.history.appendSlice(allocator, &p0);
            try ws0.history.appendSlice(allocator, &p0);
            try rs1.history.appendSlice(allocator, &p1);
            try ws1.history.appendSlice(allocator, &p1);

            // Prefill seq 0 and seq 1, verifying logits rel_l2 and step-0 token parity.
            const ref_pairs = [_]struct { eng: *Qwen4Engine, sl: *runner.Qwen4SeqSlot, sl_w: *runner.Qwen4SeqSlot, toks: []const u32 }{
                .{ .eng = eng_ref, .sl = rs0, .sl_w = ws0, .toks = &p0 },
                .{ .eng = eng_ref, .sl = rs1, .sl_w = ws1, .toks = &p1 },
            };
            for (ref_pairs) |rp| {
                const rt0 = try rp.eng.forwardChunk(rp.sl, rp.toks, 0, true, .{ .max_tokens = 8, .temperature = 0.0 });
                try rp.eng.scratch_arena.copyOut(device, std.mem.sliceAsBytes(ref_logits), rp.eng.scratch.logits);
                const wt0 = try eng_ws.forwardChunk(rp.sl_w, rp.toks, 0, true, .{ .max_tokens = 8, .temperature = 0.0 });
                try eng_ws.scratch_arena.copyOut(device, std.mem.sliceAsBytes(ws_logits), eng_ws.scratch.logits);

                var num: f64 = 0.0;
                var den: f64 = 0.0;
                for (ref_logits, ws_logits) |a, b| {
                    if (!std.math.isFinite(a) or !std.math.isFinite(b)) return error.VerificationFailed;
                    const da = @as(f64, a) - @as(f64, b);
                    num += da * da;
                    den += @as(f64, a) * @as(f64, a);
                }
                const rel_l2: f64 = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
                const max_rel_l2: f64 = if (mode == .int8_per32) 2.5e-2 else 1e-6;
                if (rel_l2 > max_rel_l2 or rt0 != wt0) {
                    try out.print("[FAIL] qwen4_qsa_sparse_working_set ({s} prefill): rel_l2={e:.3} ref={d} ws={d}\n", .{ @tagName(mode), rel_l2, rt0, wt0 });
                    return error.VerificationFailed;
                }
                try rp.sl.history.append(allocator, rt0);
                try rp.sl_w.history.append(allocator, wt0);
            }

            // Interleaved 6 decode steps across seq 0 and seq 1.
            for (0..6) |di| {
                const pos: u32 = @intCast(112 + di);
                const rt0 = try eng_ref.forwardChunk(rs0, rs0.history.items[pos .. pos + 1], pos, true, .{ .max_tokens = 8, .temperature = 0.0 });
                const wt0 = try eng_ws.forwardChunk(ws0, ws0.history.items[pos .. pos + 1], pos, true, .{ .max_tokens = 8, .temperature = 0.0 });
                const rt1 = try eng_ref.forwardChunk(rs1, rs1.history.items[pos .. pos + 1], pos, true, .{ .max_tokens = 8, .temperature = 0.0 });
                const wt1 = try eng_ws.forwardChunk(ws1, ws1.history.items[pos .. pos + 1], pos, true, .{ .max_tokens = 8, .temperature = 0.0 });
                if (rt0 != wt0 or rt1 != wt1) {
                    try out.print("[FAIL] qwen4_qsa_sparse_working_set ({s} decode step={d}): seq0 {d}vs{d} seq1 {d}vs{d}\n", .{
                        @tagName(mode), di, rt0, wt0, rt1, wt1,
                    });
                    return error.VerificationFailed;
                }
                try rs0.history.append(allocator, rt0);
                try ws0.history.append(allocator, wt0);
                try rs1.history.append(allocator, rt1);
                try ws1.history.append(allocator, wt1);
            }

            const ws = &(eng_ws.qsa_ws.?);
            try ws.pool.checkInvariants();
            if (ws.pool.stats.misses == 0 or
                ws.pool.stats.evictions == 0 or
                ws.pool.stats.warmups_applied == 0 or
                ws.pool.stats.blits_built == 0 or
                ws.pool.stats.hits == 0)
            {
                try out.print("[FAIL] qwen4_qsa_sparse_working_set ({s} stats): {any}\n", .{ @tagName(mode), ws.pool.stats });
                return error.VerificationFailed;
            }
            total_hits += ws.pool.stats.hits;
            total_misses += ws.pool.stats.misses;
            total_evictions += ws.pool.stats.evictions;
            total_warmups += ws.pool.stats.warmups_applied;
            total_blits += ws.pool.stats.blits_built;

            try eng_ws.zeroSlotState(ws0);
            try eng_ws.zeroSlotState(ws1);
            try ws.pool.checkInvariants();
            if (ws.pool.freeSlotCount() != 10 or ws.pool.pinnedSlotCount() != 0) {
                try out.print("[FAIL] qwen4_qsa_sparse_working_set ({s} release): free={d} pinned={d}\n", .{
                    @tagName(mode), ws.pool.freeSlotCount(), ws.pool.pinnedSlotCount(),
                });
                return error.VerificationFailed;
            }
        }
        try out.print(
            "[PASS] qwen4_qsa_sparse_working_set (fp16+int8_per32, vram_slots=10, exact=14/14, hits={d}, misses={d}, evictions={d}, warmups={d}, blits={d})\n",
            .{ total_hits, total_misses, total_evictions, total_warmups, total_blits },
        );
    }

    // 12. Qwen4 MTP Speculative Decoding Parity & State Rollback (HI2 v5 packed + HI2 v6 --mtp-model override)
    {
        const mtp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_q4_mtp_e2e");
        defer {
            inline for (.{ "config.json", "model.safetensors", "mtp.safetensors", "model.hix2pack" }) |fname| {
                if (std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ mtp_dir, fname }, 0)) |p| {
                    defer allocator.free(p);
                    _ = linux.unlink(p.ptr);
                } else |_| {}
            }
            if (allocator.allocSentinel(u8, mtp_dir.len, 0)) |dz| {
                defer allocator.free(dz);
                @memcpy(dz, mtp_dir);
                _ = linux.rmdir(dz.ptr);
            } else |_| {}
            allocator.free(mtp_dir);
        }
        const v6_pack_path = try std.fmt.allocPrint(allocator, "{s}/model.hix2pack", .{mtp_dir});
        defer allocator.free(v6_pack_path);
        const mtp_st_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{mtp_dir});
        defer allocator.free(mtp_st_path);

        try pack_qwen4_test.writeSyntheticQwen4V6Safetensors(allocator, mtp_dir, 128, 256, 16, 4);
        _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, mtp_dir, v6_pack_path, false, out);
        try pack_qwen4_test.writeSyntheticQwen4MtpSafetensors(allocator, mtp_dir, "mtp.safetensors", 256, 16, 0x6421);

        var eng_v6_ref = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, v6_pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 16,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-v6-none",
            .ple_storage = .ram,
            .speculator_mode = .none,
        });
        defer eng_v6_ref.deinit();
        if (eng_v6_ref.mtp != null) return error.VerificationFailed;

        var eng_v6_mtp = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, v6_pack_path, .{
            .max_seq_len = 128,
            .max_chunk = 16,
            .max_active_seqs = 2,
            .served_model_name = "qwen4-v6-mtp",
            .ple_storage = .ram,
            .speculator_mode = .mtp,
            .mtp_model_path = mtp_st_path,
        });
        defer eng_v6_mtp.deinit();
        if (eng_v6_mtp.mtp == null) return error.VerificationFailed;

        var long_prompt: [24]u32 = undefined;
        for (0..long_prompt.len) |pi| long_prompt[pi] = @intCast((pi * 17 + 5) % 128);
        const ref_out = try runQwen4PromptAndCollect(allocator, eng_v6_ref, &long_prompt, 24);
        defer allocator.free(ref_out);
        const mtp_out = try runQwen4PromptAndCollect(allocator, eng_v6_mtp, &long_prompt, 24);
        defer allocator.free(mtp_out);

        if (ref_out.len != 24 or mtp_out.len != 24 or !std.mem.eql(u32, ref_out, mtp_out) or eng_v6_mtp.total_spec_steps == 0) {
            try out.print("[FAIL] qwen4_mtp_e2e_parity: spec_steps={d} ref={any} mtp={any}\n", .{
                eng_v6_mtp.total_spec_steps, ref_out, mtp_out,
            });
            return error.VerificationFailed;
        }
        try out.print(
            "[PASS] qwen4_mtp_e2e_parity (v6+mtp.safetensors chunk16+decode24 exact=24/24, spec_steps={d}, acc={d}/{d})\n",
            .{ eng_v6_mtp.total_spec_steps, eng_v6_mtp.total_spec_accepted, eng_v6_mtp.total_spec_proposed },
        );

        // 13. Qwen4 Host-Authoritative QSA RAM Offloading (qsa_kvstream) E2E Parity (AQL graphs + Megakernel + MTP)
        {
            var eng_i8_ref = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, v6_pack_path, .{
                .max_seq_len = 128,
                .max_chunk = 16,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-v6-i8-ref",
                .ple_storage = .ram,
                .kv_mode = .int8_per32,
                .speculator_mode = .none,
            });
            defer eng_i8_ref.deinit();
            const i8_ref_out = try runQwen4PromptAndCollect(allocator, eng_i8_ref, &long_prompt, 24);
            defer allocator.free(i8_ref_out);

            var eng_i8_stream = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, v6_pack_path, .{
                .max_seq_len = 128,
                .max_chunk = 16,
                .max_active_seqs = 2,
                .served_model_name = "qwen4-v6-i8-stream",
                .ple_storage = .ram,
                .kv_mode = .int8_per32,
                .kv_resident_tokens = 32,
                .kv_host_tokens = 128,
                .enable_graphs = true,
                .enable_megakernel = true,
                .speculator_mode = .mtp,
                .mtp_model_path = mtp_st_path,
            });
            defer eng_i8_stream.deinit();
            if (eng_i8_stream.qsa_kvstream == null or eng_i8_stream.mtp == null) return error.VerificationFailed;
            const stream_out = try runQwen4PromptAndCollect(allocator, eng_i8_stream, &long_prompt, 24);
            defer allocator.free(stream_out);
            eng_i8_stream.syncQsaStreamStatsAndCheckOverflow();
            const qs = &(eng_i8_stream.qsa_kvstream.?);
            if (!std.mem.eql(u32, i8_ref_out, stream_out) or qs.stats.overflow_events != 0 or eng_i8_stream.total_spec_steps == 0) {
                try out.print(
                    "[FAIL] qwen4_kvstream_e2e_parity: ov={d} spec_steps={d} ref={any} stream={any}\n",
                    .{ qs.stats.overflow_events, eng_i8_stream.total_spec_steps, i8_ref_out, stream_out },
                );
                return error.VerificationFailed;
            }
            try out.print(
                "[PASS] qwen4_kvstream_e2e_parity (int8+graphs+mega+mtp exact=24/24, lookups={d}, misses={d}, ov=0)\n",
                .{ qs.stats.total_lookups, qs.stats.total_misses },
            );
        }
    }
    try out.flush();
}

pub fn runTestQwen4Megakernel(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_qwen4_mega");
    defer {
        inline for (.{ "config.json", "model.safetensors", "mtp.safetensors", "model.hix2pack" }) |fname| {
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

    try pack_qwen4_test.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

    const prompt1 = [_]u32{ 5, 19, 42, 7, 99, 12, 33, 81 };
    const prompt2 = [_]u32{ 11, 24, 63, 8 };
    const max_tokens: u32 = 17; // 1 prefill token + 16 single-token decode steps

    var eng_ref = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 2,
        .served_model_name = "qwen4-mega-ref",
        .ple_storage = .ram,
        .enable_megakernel = false,
    });
    defer eng_ref.deinit();
    if (eng_ref.mega_worker != null) return error.VerificationFailed;

    const ref_toks1 = try runQwen4PromptAndCollect(allocator, eng_ref, &prompt1, max_tokens);
    defer allocator.free(ref_toks1);
    const ref_toks2 = try runQwen4PromptAndCollect(allocator, eng_ref, &prompt2, max_tokens);
    defer allocator.free(ref_toks2);

    var eng_mega = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 2,
        .served_model_name = "qwen4-mega-persistent",
        .ple_storage = .ram,
        .enable_megakernel = true,
    });
    defer eng_mega.deinit();
    if (eng_mega.mega_worker == null) return error.VerificationFailed;

    const mega_toks1 = try runQwen4PromptAndCollect(allocator, eng_mega, &prompt1, max_tokens);
    defer allocator.free(mega_toks1);
    const steps_after_1 = eng_mega.mega_worker.?.steps_executed;
    if (steps_after_1 < 16) {
        try out.print("[FAIL] qwen4_megakernel: expected >=16 megakernel steps after prompt1, got {d}\n", .{steps_after_1});
        return error.VerificationFailed;
    }

    const mega_toks2 = try runQwen4PromptAndCollect(allocator, eng_mega, &prompt2, max_tokens);
    defer allocator.free(mega_toks2);
    const steps_after_2 = eng_mega.mega_worker.?.steps_executed;
    if (steps_after_2 < 32) {
        try out.print("[FAIL] qwen4_megakernel: expected >=32 megakernel steps after prompt2, got {d}\n", .{steps_after_2});
        return error.VerificationFailed;
    }

    var diff1: usize = 0;
    for (ref_toks1, mega_toks1) |a, b| {
        if (a != b) diff1 += 1;
    }
    var diff2: usize = 0;
    for (ref_toks2, mega_toks2) |a, b| {
        if (a != b) diff2 += 1;
    }
    if (ref_toks1.len != max_tokens or mega_toks1.len != max_tokens or diff1 != 0 or
        ref_toks2.len != max_tokens or mega_toks2.len != max_tokens or diff2 != 0)
    {
        try out.print("[FAIL] qwen4_megakernel_parity: diff1={d} ref1={any} mega1={any} diff2={d} ref2={any} mega2={any}\n", .{
            diff1, ref_toks1, mega_toks1, diff2, ref_toks2, mega_toks2,
        });
        return error.VerificationFailed;
    }

    try out.print("[PASS] qwen4_megakernel (prefill+16_decode x2, steps={d}, diffs=0/{d})\n", .{
        steps_after_2, max_tokens * 2,
    });

    // Verify persistent verify_mega_worker + 3-bank rollback parity across K=1, 2, 3 + cooldown solo handoff.
    const mtp_st_path = try std.fmt.allocPrint(allocator, "{s}/mtp.safetensors", .{tmp_dir});
    defer allocator.free(mtp_st_path);
    try pack_qwen4_test.writeSyntheticQwen4MtpSafetensors(allocator, tmp_dir, "mtp.safetensors", 256, 16, 0x7109);
    var eng_vm = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 2,
        .served_model_name = "qwen4-verify-mega-mtp",
        .ple_storage = .ram,
        .enable_megakernel = true,
        .speculator_mode = .mtp,
        .mtp_model_path = mtp_st_path,
    });
    defer eng_vm.deinit();
    if (eng_vm.verify_mega_worker == null or eng_vm.mtp == null) return error.VerificationFailed;
    const mtp_rt = &(eng_vm.mtp.?);
    for ([_]u32{ 1, 2, 3 }) |k_cap| {
        for (mtp_rt.slots) |*ms| {
            ms.sched.max_draft = k_cap;
            ms.sched.probe_k = @intCast(k_cap);
            ms.sched.ema_accept = 1.0;
        }
        const vm_toks1 = try runQwen4PromptAndCollect(allocator, eng_vm, &prompt1, max_tokens);
        defer allocator.free(vm_toks1);
        const vm_toks2 = try runQwen4PromptAndCollect(allocator, eng_vm, &prompt2, max_tokens);
        defer allocator.free(vm_toks2);
        if (!std.mem.eql(u32, ref_toks1, vm_toks1) or !std.mem.eql(u32, ref_toks2, vm_toks2)) {
            try out.print("[FAIL] qwen4_verify_megakernel_parity k={d}:\n  ref1={any}\n  vm1 ={any}\n  ref2={any}\n  vm2 ={any}\n", .{
                k_cap, ref_toks1, vm_toks1, ref_toks2, vm_toks2,
            });
            return error.VerificationFailed;
        }
    }
    if (eng_vm.verify_mega_worker.?.steps_executed == 0) {
        try out.print("[FAIL] qwen4_verify_megakernel: verify_mega_worker executed 0 steps\n", .{});
        return error.VerificationFailed;
    }
    // Force solo mega_worker handoff after dirty verify bank on slot 0.
    try eng_vm.captureRadixPrefix(&eng_vm.slots[0]);
    try out.print("[PASS] qwen4_verify_megakernel (HI2v5+MTP K=1..3 3-bank parity exact={d}/{d}, verify_steps={d})\n", .{
        max_tokens * 6, max_tokens * 6, eng_vm.verify_mega_worker.?.steps_executed,
    });

    // Verify Decode + Verify Megakernel parity with QSA RAM offloading enabled.
    var eng_vm_stream = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
        .max_seq_len = 64,
        .max_chunk = 8,
        .max_active_seqs = 2,
        .served_model_name = "qwen4-verify-mega-kvstream",
        .ple_storage = .ram,
        .kv_resident_tokens = 32,
        .kv_host_tokens = 128,
        .enable_megakernel = true,
        .speculator_mode = .mtp,
        .mtp_model_path = mtp_st_path,
    });
    defer eng_vm_stream.deinit();
    if (eng_vm_stream.verify_mega_worker == null or eng_vm_stream.qsa_kvstream == null) return error.VerificationFailed;
    for (eng_vm_stream.mtp.?.slots) |*ms| {
        ms.sched.max_draft = 3;
        ms.sched.probe_k = 3;
        ms.sched.ema_accept = 1.0;
    }
    const vms_toks1 = try runQwen4PromptAndCollect(allocator, eng_vm_stream, &prompt1, max_tokens);
    defer allocator.free(vms_toks1);
    const vms_toks2 = try runQwen4PromptAndCollect(allocator, eng_vm_stream, &prompt2, max_tokens);
    defer allocator.free(vms_toks2);
    eng_vm_stream.syncQsaStreamStatsAndCheckOverflow();
    if (!std.mem.eql(u32, ref_toks1, vms_toks1) or !std.mem.eql(u32, ref_toks2, vms_toks2) or eng_vm_stream.qsa_kvstream.?.stats.overflow_events != 0) {
        try out.print("[FAIL] qwen4_verify_megakernel_kvstream_parity: ov={d}\n", .{eng_vm_stream.qsa_kvstream.?.stats.overflow_events});
        return error.VerificationFailed;
    }
    try out.print("[PASS] qwen4_verify_megakernel_kvstream (decode+verify_mega exact={d}/{d}, ov=0)\n", .{
        max_tokens * 2, max_tokens * 2,
    });
    try out.flush();
}

pub fn runRealQwen4Suite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    tokenizer_path: ?[]const u8,
    max_seq_len: u32,
    max_chunk: u32,
    ple_storage: PleStorageMode,
    out: anytype,
) !void {
    return runRealQwen4SuiteTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, tokenizer_path, max_seq_len, max_chunk, ple_storage, .fp16, 1, null, &.{0}, out);
}

pub fn runRealQwen4SuiteEx(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    tokenizer_path: ?[]const u8,
    max_seq_len: u32,
    max_chunk: u32,
    ple_storage: PleStorageMode,
    kv_mode: KvPagerMod.KvCacheMode,
    out: anytype,
) !void {
    return runRealQwen4SuiteTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, tokenizer_path, max_seq_len, max_chunk, ple_storage, kv_mode, 1, null, &.{0}, out);
}

pub fn runRealQwen4SuiteTp(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    tokenizer_path: ?[]const u8,
    max_seq_len: u32,
    max_chunk: u32,
    ple_storage: PleStorageMode,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    topo: ?hal.TopologyInfo,
    gpu_ids: []const u32,
    out: anytype,
) !void {
    return runRealQwen4SuiteTpWithSpec(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, tokenizer_path, max_seq_len, max_chunk, ple_storage, kv_mode, tp_world, topo, gpu_ids, .auto, null, null, out);
}

pub fn runRealQwen4SuiteTpWithSpec(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    tokenizer_path: ?[]const u8,
    max_seq_len: u32,
    max_chunk: u32,
    ple_storage: PleStorageMode,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    topo: ?hal.TopologyInfo,
    gpu_ids: []const u32,
    speculator_mode: spec.SpeculatorMode,
    mtp_model_path: ?[]const u8,
    dflash2_model_path: ?[]const u8,
    out: anytype,
) !void {
    var eng = try Qwen4Engine.initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
        .max_seq_len = max_seq_len,
        .max_chunk = max_chunk,
        .max_active_seqs = 2,
        .ple_storage = ple_storage,
        .kv_mode = kv_mode,
        .speculator_mode = speculator_mode,
        .mtp_model_path = mtp_model_path,
        .dflash2_model_path = dflash2_model_path,
    }, tp_world, topo, gpu_ids, null);
    defer eng.deinit();

    const total_vram_mb = (eng.w.weights_arena.offset + eng.state_arena.offset + eng.scratch_arena.offset) / (1024 * 1024);
    const ple_shards: usize = if (eng.w.num_ple_layers > 0) @intCast(eng.w.mc.split_ngram_parts) else 0;
    const ple_mib: u64 = eng.w.ple_total_bytes / (1024 * 1024);
    try out.print("[REAL] Qwen4-35B-A3B loaded: tp={d} layers={d} vocab={d} experts={d} ple_shards={d} ple_storage={s} ple_mib={d} total_vram={d} MiB\n", .{
        eng.tp_world,
        eng.w.layers.len,
        eng.w.mc.vocab_size,
        eng.w.mc.n_routed_experts,
        ple_shards,
        @tagName(eng.w.ple_storage),
        ple_mib,
        total_vram_mb,
    });
    try out.flush();

    var opt_tok: ?tokenizer_mod.BpeTokenizer = if (tokenizer_path) |tp| try tokenizer_mod.BpeTokenizer.loadFromFile(allocator, tp) else null;
    defer if (opt_tok) |*t| t.deinit();

    const fallback_p1 = [_]u32{ 760, 6511, 314, 9338, 369 }; // "The capital of France is"
    var owned_p1: ?[]u32 = null;
    defer if (owned_p1) |p| allocator.free(p);
    var p1_ids: []const u32 = &fallback_p1;

    const p1_text = "The capital of France is";
    const chat_text = "<|im_start|>user\nWhat is 15 * 17? Answer with just the number.<|im_end|>\n<|im_start|>assistant\n";
    if (opt_tok) |*tok| {
        const enc1 = try tok.encode(allocator, p1_text, false);
        owned_p1 = enc1;
        p1_ids = enc1;
        const dec1 = try tok.decode(allocator, enc1, false);
        defer allocator.free(dec1);
        if (!std.mem.eql(u8, dec1, p1_text)) {
            try out.print("[FAIL] real_qwen4_tokenizer_roundtrip (p1): got '{s}'\n", .{dec1});
            return error.VerificationFailed;
        }
        const enc_c = try tok.encode(allocator, chat_text, false);
        defer allocator.free(enc_c);
        const dec_c = try tok.decode(allocator, enc_c, false);
        defer allocator.free(dec_c);
        if (!std.mem.eql(u8, dec_c, chat_text)) {
            try out.print("[FAIL] real_qwen4_tokenizer_roundtrip (chat): got '{s}'\n", .{dec_c});
            return error.VerificationFailed;
        }
        try out.print("[REAL_TOK] prompt=\"{s}\" ids=[", .{p1_text});
        for (enc1, 0..) |tid, i| {
            if (i > 0) try out.print(",", .{});
            try out.print("{d}", .{tid});
        }
        try out.print("]\n", .{});
        try out.flush();
    }

    const vocab: usize = eng.w.mc.vocab_size;
    var gen_n: usize = 16;
    if (std.c.getenv("HIX2_QWEN4_GEN_TOKENS")) |raw| {
        if (std.fmt.parseInt(usize, std.mem.sliceTo(raw, 0), 10)) |v| {
            if (v >= 4 and v <= 1024) gen_n = v;
        } else |_| {}
    }
    const gen1 = try allocator.alloc(u32, gen_n);
    defer allocator.free(gen1);

    // 1. Single-pass prefill + 16 greedy decode steps on slot 0
    const sl0 = &eng.slots[0];
    try eng.zeroSlotState(sl0);
    sl0.history.clearRetainingCapacity();
    try sl0.history.appendSlice(allocator, p1_ids);

    const t_pf0 = util.common.nowNs();
    gen1[0] = try eng.forwardChunk(sl0, p1_ids, 0, true, .{});
    const t_pf1 = util.common.nowNs();
    const pf_ms: f64 = @as(f64, @floatFromInt(t_pf1 - t_pf0)) / 1.0e6;

    const logits_single = try allocator.alloc(f32, vocab);
    defer allocator.free(logits_single);
    try eng.copyOutFullLogits(logits_single, 0);

    try sl0.history.append(allocator, gen1[0]);
    const t_dc0 = util.common.nowNs();
    for (1..gen_n) |step_i| {
        const cur = sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len];
        const t = try eng.forwardChunk(sl0, cur, @intCast(p1_ids.len + step_i - 1), true, .{});
        gen1[step_i] = t;
        try sl0.history.append(allocator, t);
    }
    const t_dc1 = util.common.nowNs();
    const dc_ms: f64 = @as(f64, @floatFromInt(t_dc1 - t_dc0)) / 1.0e6;
    const ms_per_tok: f64 = dc_ms / @as(f64, @floatFromInt(gen_n - 1));
    const tok_s: f64 = 1000.0 / ms_per_tok;

    const dec_gen1: ?[]u8 = if (opt_tok) |*tok| try tok.decode(allocator, gen1, false) else null;
    defer if (dec_gen1) |d| allocator.free(d);
    try out.print("[PASS] real_qwen4_gen ({d} tok, prefill={d:.2} ms, decode={d:.2} ms/tok {d:.2} tok/s): ids=[", .{
        gen_n, pf_ms, ms_per_tok, tok_s,
    });
    for (gen1, 0..) |tid, i| {
        if (i > 0) try out.print(",", .{});
        try out.print("{d}", .{tid});
    }
    try out.print("]", .{});
    if (eng.graph_captures > 0 or eng.graph_hits > 0) {
        try out.print(" graph_captures={d} graph_hits={d}", .{ eng.graph_captures, eng.graph_hits });
    }
    try out.print(" text=\"{s}\"\n", .{dec_gen1 orelse "<no-tokenizer>"});
    try out.flush();

    // 2. Chunked prefill parity ([0..split], [split..]) on slot 1
    const split: usize = @min(@as(usize, 3), p1_ids.len - 1);
    const sl1 = &eng.slots[1];
    try eng.zeroSlotState(sl1);
    sl1.history.clearRetainingCapacity();
    try sl1.history.appendSlice(allocator, p1_ids);
    _ = try eng.forwardChunk(sl1, p1_ids[0..split], 0, false, .{});
    var chunk_gen: [4]u32 = undefined;
    chunk_gen[0] = try eng.forwardChunk(sl1, p1_ids[split..], @intCast(split), true, .{});
    const logits_chunked = try allocator.alloc(f32, vocab);
    defer allocator.free(logits_chunked);
    try eng.copyOutFullLogits(logits_chunked, 0);

    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (logits_single, logits_chunked) |a, b| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            try out.print("[FAIL] real_qwen4_logits: non-finite logit observed\n", .{});
            return error.VerificationFailed;
        }
        const da = @as(f64, a) - @as(f64, b);
        num += da * da;
        den += @as(f64, a) * @as(f64, a);
    }
    const rel_l2: f64 = if (den > 0.0) @sqrt(num / den) else @sqrt(num);
    try sl1.history.append(allocator, chunk_gen[0]);
    for (1..chunk_gen.len) |step_i| {
        const cur = sl1.history.items[sl1.history.items.len - 1 .. sl1.history.items.len];
        const t = try eng.forwardChunk(sl1, cur, @intCast(p1_ids.len + step_i - 1), true, .{});
        chunk_gen[step_i] = t;
        try sl1.history.append(allocator, t);
    }
    if (!(rel_l2 <= 5e-3) or !std.math.isFinite(rel_l2) or !(den > 0.0) or !std.mem.eql(u32, gen1[0..4], &chunk_gen)) {
        try out.print(
            "[FAIL] real_qwen4_chunk_parity: rel_l2={e:.3} den={e:.3} single={d},{d},{d},{d} chunk={d},{d},{d},{d}\n",
            .{ rel_l2, den, gen1[0], gen1[1], gen1[2], gen1[3], chunk_gen[0], chunk_gen[1], chunk_gen[2], chunk_gen[3] },
        );
        return error.VerificationFailed;
    }
    try out.print("[PASS] real_qwen4_chunk_parity (chunk{d}+{d} vs single{d} rel_l2={e:.3}, 4/4 tok exact)\n", .{
        split, p1_ids.len - split, p1_ids.len, rel_l2,
    });
    try out.flush();

    // 3. Optional ChatML arithmetic sanity check (if tokenizer is present)
    if (opt_tok) |*tok| {
        const c_ids = try tok.encode(allocator, chat_text, false);
        defer allocator.free(c_ids);
        try eng.zeroSlotState(sl0);
        sl0.history.clearRetainingCapacity();
        try sl0.history.appendSlice(allocator, c_ids);

        var chat_gen = std.ArrayList(u32).empty;
        defer chat_gen.deinit(allocator);
        const first_c = try eng.forwardChunk(sl0, c_ids, 0, true, .{});
        if (!tok.isEos(first_c) and !eng.w.mc.isEosToken(first_c)) {
            try chat_gen.append(allocator, first_c);
            try sl0.history.append(allocator, first_c);
            for (1..24) |step_i| {
                const cur = sl0.history.items[sl0.history.items.len - 1 .. sl0.history.items.len];
                const t = try eng.forwardChunk(sl0, cur, @intCast(c_ids.len + step_i - 1), true, .{});
                if (tok.isEos(t) or eng.w.mc.isEosToken(t)) break;
                try chat_gen.append(allocator, t);
                try sl0.history.append(allocator, t);
            }
        }
        const chat_out = try tok.decode(allocator, chat_gen.items, true);
        defer allocator.free(chat_out);
        if (std.mem.indexOf(u8, chat_out, "255") == null) {
            try out.print("[FAIL] real_qwen4_chat (in_tok={d}, out_tok={d}): expected '255' in \"{s}\"\n", .{
                c_ids.len, chat_gen.items.len, chat_out,
            });
            return error.VerificationFailed;
        }
        try out.print("[PASS] real_qwen4_chat (in_tok={d}, out_tok={d}): \"{s}\"\n", .{
            c_ids.len, chat_gen.items.len, chat_out,
        });
        try out.flush();
    }

    if (eng.mtp != null) {
        eng.clearRadixCache();
        const use_k0_verify_ref = (eng.verify_mega_worker != null);
        var ref_buf: ?[]u32 = null;
        defer if (ref_buf) |b| allocator.free(b);
        const ref_tokens: []const u32 = if (use_k0_verify_ref) blk: {
            eng.mtp.?.force_k0_verify = true;
            defer eng.mtp.?.force_k0_verify = false;
            const b = try runQwen4PromptAndCollect(allocator, eng, p1_ids, @intCast(gen_n));
            ref_buf = b;
            eng.clearRadixCache();
            break :blk b;
        } else gen1;

        eng.total_spec_steps = 0;
        eng.total_spec_proposed = 0;
        eng.total_spec_accepted = 0;
        const t_mtp0 = util.common.nowNs();
        const mtp_gen1 = try runQwen4PromptAndCollect(allocator, eng, p1_ids, @intCast(gen_n));
        const t_mtp1 = util.common.nowNs();
        defer allocator.free(mtp_gen1);

        if (mtp_gen1.len != gen_n or !std.mem.eql(u32, ref_tokens, mtp_gen1)) {
            try out.print("[FAIL] real_qwen4_mtp_parity: base={any} mtp={any}\n", .{ ref_tokens, mtp_gen1 });
            return error.VerificationFailed;
        }
        var mega_prefix: usize = 0;
        while (mega_prefix < mtp_gen1.len and mega_prefix < gen1.len and mtp_gen1[mega_prefix] == gen1[mega_prefix]) : (mega_prefix += 1) {}
        if (use_k0_verify_ref and mega_prefix < 5) {
            try out.print("[FAIL] real_qwen4_mtp_parity: mega_prefix={d}/{d} too short\n", .{ mega_prefix, gen_n });
            return error.VerificationFailed;
        }
        const mtp_ms: f64 = @as(f64, @floatFromInt(t_mtp1 - t_mtp0)) / 1.0e6;
        const mtp_ms_tok: f64 = mtp_ms / @as(f64, @floatFromInt(gen_n));
        const mtp_tok_s: f64 = 1000.0 / mtp_ms_tok;
        const alpha: f64 = if (eng.total_spec_proposed > 0)
            @as(f64, @floatFromInt(eng.total_spec_accepted)) / @as(f64, @floatFromInt(eng.total_spec_proposed))
        else
            0.0;
        const avg_tok_step: f64 = if (eng.total_spec_steps > 0)
            @as(f64, @floatFromInt(eng.total_spec_accepted + eng.total_spec_steps)) / @as(f64, @floatFromInt(eng.total_spec_steps))
        else
            1.0;
        try out.print(
            "[PASS] real_qwen4_mtp_parity (exact={d}/{d}, mega_prefix={d}/{d}, steps={d}, acc={d}/{d}, alpha={d:.3}, tok/step={d:.2}, e2e={d:.2} ms/tok {d:.2} tok/s)\n",
            .{ mtp_gen1.len, gen_n, mega_prefix, gen_n, eng.total_spec_steps, eng.total_spec_accepted, eng.total_spec_proposed, alpha, avg_tok_step, mtp_ms_tok, mtp_tok_s },
        );
        try out.flush();
    }

    if (eng.dflash2 != null) {
        eng.clearRadixCache();
        const use_k0_ref = (eng.mega_worker != null);
        var ref_buf: ?[]u32 = null;
        defer if (ref_buf) |b| allocator.free(b);
        const ref_tokens: []const u32 = if (use_k0_ref) blk: {
            eng.dflash2.?.force_k0_ref = true;
            defer eng.dflash2.?.force_k0_ref = false;
            const b = try runQwen4PromptAndCollect(allocator, eng, p1_ids, @intCast(gen_n));
            ref_buf = b;
            eng.clearRadixCache();
            break :blk b;
        } else gen1;

        eng.total_spec_steps = 0;
        eng.total_spec_proposed = 0;
        eng.total_spec_accepted = 0;
        const t_df0 = util.common.nowNs();
        const df_gen1 = try runQwen4PromptAndCollect(allocator, eng, p1_ids, @intCast(gen_n));
        const t_df1 = util.common.nowNs();
        defer allocator.free(df_gen1);

        if (df_gen1.len != gen_n or !std.mem.eql(u32, ref_tokens, df_gen1)) {
            try out.print("[FAIL] real_qwen4_dflash2_parity: base={any} dflash2={any}\n", .{ ref_tokens, df_gen1 });
            return error.VerificationFailed;
        }
        var mega_prefix: usize = 0;
        while (mega_prefix < df_gen1.len and mega_prefix < gen1.len and df_gen1[mega_prefix] == gen1[mega_prefix]) : (mega_prefix += 1) {}
        if (use_k0_ref and mega_prefix < 5) {
            try out.print("[FAIL] real_qwen4_dflash2_parity: mega_prefix={d}/{d} too short\n", .{ mega_prefix, gen_n });
            return error.VerificationFailed;
        }
        const df_ms: f64 = @as(f64, @floatFromInt(t_df1 - t_df0)) / 1.0e6;
        const df_ms_tok: f64 = df_ms / @as(f64, @floatFromInt(gen_n));
        const df_tok_s: f64 = 1000.0 / df_ms_tok;
        const alpha: f64 = if (eng.total_spec_proposed > 0)
            @as(f64, @floatFromInt(eng.total_spec_accepted)) / @as(f64, @floatFromInt(eng.total_spec_proposed))
        else
            0.0;
        const avg_tok_step: f64 = if (eng.total_spec_steps > 0)
            @as(f64, @floatFromInt(eng.total_spec_accepted + eng.total_spec_steps)) / @as(f64, @floatFromInt(eng.total_spec_steps))
        else
            1.0;
        try out.print(
            "[PASS] real_qwen4_dflash2_parity (exact={d}/{d}, mega_prefix={d}/{d}, steps={d}, acc={d}/{d}, alpha={d:.3}, tok/step={d:.2}, e2e={d:.2} ms/tok {d:.2} tok/s)\n",
            .{ df_gen1.len, gen_n, mega_prefix, gen_n, eng.total_spec_steps, eng.total_spec_accepted, eng.total_spec_proposed, alpha, avg_tok_step, df_ms_tok, df_tok_s },
        );
        try out.flush();
    }

    sl0.history.clearRetainingCapacity();
    sl1.history.clearRetainingCapacity();
}
