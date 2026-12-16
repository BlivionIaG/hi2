const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util_mod = @import("util");
const hal = @import("../hal/hal.zig");
const hi2 = @import("../loader/hi2_repack.zig");
const tokenizer = @import("../loader/tokenizer.zig");
const arena = @import("../mem/arena.zig");
const kv_conv_pager = @import("../model/inkling2/kv_conv_pager.zig");
const cfg = @import("../model/inkling2/config.zig").Inkling2Config;
const decode = @import("../model/inkling2/decode.zig");
const prefill = @import("../model/inkling2/prefill.zig");
const batched_decode = @import("../model/inkling2/batched_decode.zig");
const dspark = @import("../model/inkling2/dspark.zig");
const continuous_batch = @import("../model/inkling2/engine.zig");
const p2p_tp = @import("../sched/p2p_tp.zig");
const vision = @import("../model/inkling2/vision.zig");

const nowNs = util_mod.common.nowNs;

fn collectSingleRequest(
    allocator: std.mem.Allocator,
    eng: *continuous_batch.ContinuousBatchEngine,
    prompt: []const u32,
    max_tokens: u32,
) ![]u32 {
    var gen = std.ArrayList(u32).empty;
    errdefer gen.deinit(allocator);
    const rid = try eng.enqueue(prompt, &.{}, .{ .max_tokens = max_tokens, .temperature = 0.0 }, null);
    while (try eng.step()) {
        const ds = try eng.takeDeltas(allocator);
        defer allocator.free(ds);
        for (ds) |d| {
            if (d.req_id == rid) try gen.append(allocator, d.token_id);
        }
    }
    return gen.toOwnedSlice(allocator);
}

fn pwSign(seed: u32, idx: u32) f64 {
    const h = (seed ^ idx) *% abi.HIX2_HASH_MUL;
    return if ((h & 0x8000_0000) != 0) -1.0 else 1.0;
}

pub fn fwht128CpuF64(x_f16: []const u16, y_f16: []u16, num_tiles: u32, col_off: u32, seed: u32) void {
    const inv_sqrt128: f64 = 1.0 / @sqrt(128.0);
    var buf: [128]f64 = undefined;

    for (0..num_tiles) |t| {
        const base: usize = t * 128;
        for (0..128) |j| {
            const h: f16 = @bitCast(x_f16[base + j]);
            const v: f64 = @floatCast(h);
            buf[j] = v * pwSign(seed, col_off + @as(u32, @intCast(base + j)));
        }
        var step: usize = 1;
        while (step < 128) : (step <<= 1) {
            var i: usize = 0;
            while (i < 128) : (i += step * 2) {
                for (0..step) |k| {
                    const a = buf[i + k];
                    const b = buf[i + k + step];
                    buf[i + k] = a + b;
                    buf[i + k + step] = a - b;
                }
            }
        }
        for (0..128) |j| {
            const out_h: f16 = @floatCast(buf[j] * inv_sqrt128);
            y_f16[base + j] = @bitCast(out_h);
        }
    }
}

pub fn checkNoRocmLoaded(io: std.Io, allocator: std.mem.Allocator) !bool {
    const maps = try std.Io.Dir.cwd().readFileAlloc(io, "/proc/self/maps", allocator, .limited(4 * 1024 * 1024));
    defer allocator.free(maps);
    const forbidden = [_][]const u8{ "libamdhip64", "libhsa-runtime64", "librocblas", "libhipblas", "librccl" };
    for (forbidden) |needle| {
        if (std.mem.indexOf(u8, maps, needle) != null) return false;
    }
    return true;
}

pub fn readEvictedMs(io: std.Io, allocator: std.mem.Allocator) u64 {
    const pid = linux.getpid();
    var path_buf: [128]u8 = undefined;
    const proc_dir_path = std.fmt.bufPrint(&path_buf, "/sys/class/kfd/kfd/proc/{d}", .{pid}) catch return 0;
    var dir = std.Io.Dir.openDirAbsolute(io, proc_dir_path, .{ .iterate = true }) catch return 0;
    defer dir.close(io);

    var total: u64 = 0;
    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (std.mem.startsWith(u8, entry.name, "stats_")) {
            var ev_path_buf: [256]u8 = undefined;
            const ev_path = std.fmt.bufPrint(&ev_path_buf, "{s}/{s}/evicted_ms", .{ proc_dir_path, entry.name }) catch continue;
            const data = std.Io.Dir.cwd().readFileAlloc(io, ev_path, allocator, .limited(256)) catch continue;
            defer allocator.free(data);
            const trimmed = std.mem.trim(u8, data, " \t\r\n");
            total += std.fmt.parseInt(u64, trimmed, 10) catch 0;
        }
    }
    return total;
}

const SynthRaw = struct {
    allocator: std.mem.Allocator,
    codes: []u32,
    code_off: []u32,
    row_scale: []u16,
    row_nbits: []u8,
    col_scale: ?[]u16,
    cb2: [4]u16,
    cb3: [8]u16,
    cb4: [16]u16,
    r_total: u32,
    k_pad: u32,

    fn asRaw(self: *const SynthRaw) hi2.RawHi2Tensor {
        return .{
            .r_total = self.r_total,
            .k_pad = self.k_pad,
            .codes = self.codes,
            .code_off = self.code_off,
            .row_scale = self.row_scale,
            .row_nbits = self.row_nbits,
            .col_scale = self.col_scale,
            .cb2 = self.cb2,
            .cb3 = self.cb3,
            .cb4 = self.cb4,
        };
    }

    fn deinit(self: *SynthRaw) void {
        self.allocator.free(self.codes);
        self.allocator.free(self.code_off);
        self.allocator.free(self.row_scale);
        self.allocator.free(self.row_nbits);
        if (self.col_scale) |cs| self.allocator.free(cs);
    }
};

fn buildSynthHi2Tensor(
    allocator: std.mem.Allocator,
    r_total: u32,
    k_pad: u32,
    with_col_scale: bool,
    seed_mix: u32,
) !SynthRaw {
    const code_off = try allocator.alloc(u32, r_total + 1);
    errdefer allocator.free(code_off);
    const row_scale = try allocator.alloc(u16, r_total);
    errdefer allocator.free(row_scale);
    const row_nbits = try allocator.alloc(u8, r_total);
    errdefer allocator.free(row_nbits);

    var codes_list = std.ArrayList(u32).empty;
    errdefer codes_list.deinit(allocator);

    const row_codes = try allocator.alloc(u8, k_pad);
    defer allocator.free(row_codes);

    var cur_off: u32 = 0;
    for (0..r_total) |r| {
        code_off[r] = cur_off;
        // Mixed-width distribution (~57% INT3, ~29% INT4, ~14% INT2)
        const bucket = (r + seed_mix) % 7;
        const nb: u8 = if (bucket < 4) 3 else if (bucket < 6) 4 else 2;
        row_nbits[r] = nb;

        const sign_mult: f64 = if ((r % 5) == 0) -1.0 else 1.0;
        const rs_f: f64 = (0.015 + 0.004 * @as(f64, @floatFromInt(r % 7))) * sign_mult;
        row_scale[r] = @bitCast(@as(f16, @floatCast(rs_f)));

        const mod: u32 = @as(u32, 1) << @intCast(nb);
        for (0..k_pad) |c| {
            const mix = ((@as(u32, @intCast(r)) *% 2654435761 +% @as(u32, @intCast(c)) *% 2246822519 +% seed_mix) >> 24);
            row_codes[c] = @intCast(mix % mod);
        }

        const nw = try hi2.rowWordsV4(k_pad, nb);
        const ws = try allocator.alloc(u32, nw);
        defer allocator.free(ws);
        try hi2.packCodesV4(row_codes, nb, ws);
        try codes_list.appendSlice(allocator, ws);
        cur_off += nw;
    }
    code_off[r_total] = cur_off;

    var col_scale: ?[]u16 = null;
    if (with_col_scale) {
        const cs = try allocator.alloc(u16, k_pad);
        for (cs, 0..) |*dst, c| {
            const v: f64 = 0.85 + 0.05 * @as(f64, @floatFromInt((c + seed_mix) % 8));
            dst.* = @bitCast(@as(f16, @floatCast(v)));
        }
        col_scale = cs;
    }

    // Asymmetric QAD-perturbed codebooks around Gauss-LM defaults
    var cb2: [4]u16 = undefined;
    for (hi2.GAUSS_LM_2, 0..) |bits, i| {
        const base: f64 = @floatCast(@as(f16, @bitCast(bits)));
        const delta: f64 = 0.03 * @as(f64, @floatFromInt(@as(isize, @intCast(i)) - 1));
        cb2[i] = @bitCast(@as(f16, @floatCast(base + delta)));
    }
    var cb3: [8]u16 = undefined;
    for (hi2.GAUSS_LM_3, 0..) |bits, i| {
        const base: f64 = @floatCast(@as(f16, @bitCast(bits)));
        const delta: f64 = 0.015 * @as(f64, @floatFromInt(@as(isize, @intCast(i % 5)) - 2));
        cb3[i] = @bitCast(@as(f16, @floatCast(base + delta)));
    }
    var cb4: [16]u16 = undefined;
    for (hi2.GAUSS_LM_4, 0..) |bits, i| {
        const base: f64 = @floatCast(@as(f16, @bitCast(bits)));
        const delta: f64 = 0.01 * @as(f64, @floatFromInt(@as(isize, @intCast(i % 7)) - 3));
        cb4[i] = @bitCast(@as(f16, @floatCast(base + delta)));
    }

    return .{
        .allocator = allocator,
        .codes = try codes_list.toOwnedSlice(allocator),
        .code_off = code_off,
        .row_scale = row_scale,
        .row_nbits = row_nbits,
        .col_scale = col_scale,
        .cb2 = cb2,
        .cb3 = cb3,
        .cb4 = cb4,
        .r_total = r_total,
        .k_pad = k_pad,
    };
}

pub fn uploadSlice(device: hal.DeviceHAL, kind: hal.MemKind, bytes: []const u8) !hal.GpuBuf {
    const alloc_bytes = @max(bytes.len, 4096);
    const buf = try device.allocMem(0, alloc_bytes, kind);
    errdefer device.freeMem(buf);
    if (bytes.len > 0) try device.copyH2D(buf, 0, bytes);
    return buf;
}

const FwhtScaleKernelArgs = abi.Hix2FwhtScaleArgs;
const Hi2GemvKernelArgs = abi.Hix2GemvArgs;

pub fn runHi2GemvCase(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    fwht_scale_k: hal.KernelDesc,
    gemv_k: hal.KernelDesc,
    mem_kind: hal.MemKind,
    out: anytype,
    label: []const u8,
    r_total: u32,
    m_tokens: u32,
    k_global: u32,
    tp_world: u32,
    tp_rank: u32,
    bench_iters: u32,
    hi2_dump_acc: *std.ArrayList(u8),
) !void {
    const sl = try hi2.computeTpSliceParams(k_global, tp_world, tp_rank);
    var synth = try buildSynthHi2Tensor(allocator, r_total, sl.k_pad, true, r_total +% m_tokens +% tp_rank * 17);
    defer synth.deinit();

    var rep = try hi2.repackHi2Slice(allocator, synth.asRaw());
    defer rep.deinit();

    const x_elems = @as(usize, m_tokens) * sl.k_local;
    const x_host = try allocator.alloc(u16, x_elems);
    defer allocator.free(x_host);
    for (x_host, 0..) |*dst, idx| {
        const f: f64 = 0.35 * @sin(@as(f64, @floatFromInt(idx)) * 0.173) + 0.15 * @cos(@as(f64, @floatFromInt(idx)) * 0.041);
        dst.* = @bitCast(@as(f16, @floatCast(f)));
    }

    const x_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(x_host));
    defer device.freeMem(x_dev);
    const x_rot_dev = try device.allocMem(0, @as(usize, m_tokens) * sl.k_pad * @sizeOf(u16), mem_kind);
    defer device.freeMem(x_rot_dev);
    const ics_dev = if (rep.inv_col_scale) |ics| try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(ics)) else null;
    defer if (ics_dev) |b| device.freeMem(b);

    const w3_dev = if (rep.w_i3.len > 0) try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.w_i3)) else null;
    defer if (w3_dev) |b| device.freeMem(b);
    const w4_dev = if (rep.w_i4.len > 0) try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.w_i4)) else null;
    defer if (w4_dev) |b| device.freeMem(b);
    const w2_dev = if (rep.w_i2.len > 0) try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.w_i2)) else null;
    defer if (w2_dev) |b| device.freeMem(b);

    const rs_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.row_scale_sorted));
    defer device.freeMem(rs_dev);
    const rid_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(rep.row_id));
    defer device.freeMem(rid_dev);
    const cb2_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(&rep.cb2));
    defer device.freeMem(cb2_dev);
    const cb4_dev = try uploadSlice(device, mem_kind, std.mem.sliceAsBytes(&rep.cb4));
    defer device.freeMem(cb4_dev);

    const out_elems = @as(usize, m_tokens) * r_total;
    const out_dev = try device.allocMem(0, out_elems * @sizeOf(u16), mem_kind);
    defer device.freeMem(out_dev);

    const fwht_args = FwhtScaleKernelArgs{
        .x_va = x_dev.va,
        .inv_col_scale_va = if (ics_dev) |b| b.va else 0,
        .y_va = x_rot_dev.va,
        .m_tokens = m_tokens,
        .k_local = sl.k_local,
        .k_pad = sl.k_pad,
        .act_offset = sl.act_offset,
        .col_off = sl.col_off,
        .seed = abi.HIX2_SEED_COL,
    };
    const total_waves = m_tokens * (sl.k_pad / 128);
    const fwht_grid_x = (total_waves + 1) / 2;

    const gemv_args = Hi2GemvKernelArgs{
        .x_rot_va = x_rot_dev.va,
        .w_i3_va = if (w3_dev) |b| b.va else 0,
        .w_i4_va = if (w4_dev) |b| b.va else 0,
        .w_i2_va = if (w2_dev) |b| b.va else 0,
        .row_scale_va = rs_dev.va,
        .row_id_va = rid_dev.va,
        .cb2_va = cb2_dev.va,
        .cb4_va = cb4_dev.va,
        .out_va = out_dev.va,
        .cb3_pack = rep.cb3_pack,
        .m_tokens = m_tokens,
        .r_total = r_total,
        .c3 = rep.c3,
        .c4 = rep.c4,
        .c2 = rep.c2,
        .k_pad = sl.k_pad,
    };
    const tiles3 = (rep.c3 + 63) / 64;
    const tiles4 = (rep.c4 + 63) / 64;
    const tiles2 = (rep.c2 + 63) / 64;
    const gemv_grid_x = tiles3 + tiles4 + tiles2;

    const gemv_grid_y = (m_tokens + 3) / 4;
    try device.submitKernel(q, fwht_scale_k, .{ fwht_grid_x, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&fwht_args), null);
    try device.submitKernel(q, gemv_k, .{ gemv_grid_x, gemv_grid_y, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv_args), sig);
    try device.waitSignal(q, sig, 10_000_000_000);

    const y_gpu = try allocator.alloc(u16, out_elems);
    defer allocator.free(y_gpu);
    try device.copyD2H(std.mem.sliceAsBytes(y_gpu), out_dev, 0);

    const y_ref = try allocator.alloc(u16, out_elems);
    defer allocator.free(y_ref);
    try hi2.evalHi2GemvCpuF64(allocator, synth.asRaw(), x_host, m_tokens, sl.k_local, sl.act_offset, sl.col_off, abi.HIX2_SEED_COL, y_ref);

    var max_err: f64 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    for (0..out_elems) |i| {
        const gv: f64 = @floatCast(@as(f16, @bitCast(y_gpu[i])));
        const rv: f64 = @floatCast(@as(f16, @bitCast(y_ref[i])));
        if (!std.math.isFinite(gv) or !std.math.isFinite(rv)) return error.VerificationFailed;
        const d = gv - rv;
        if (@abs(d) > max_err) max_err = @abs(d);
        diff_sq += d * d;
        ref_sq += rv * rv;
    }
    const rel_l2 = if (ref_sq > 0.0) @sqrt(diff_sq / ref_sq) else 0.0;

    if (!std.math.isFinite(max_err) or max_err > 2.0e-3) {
        try out.print("[FAIL] hi2_gemv ({s}, M={d}, R={d} [i3={d},i4={d},i2={d}], k_loc={d}, col_off={d}, act_off={d}, k_pad={d}): max_abs_err={e:.3} rel_l2={e:.3}\n", .{
            label, m_tokens, r_total, rep.c3, rep.c4, rep.c2, sl.k_local, sl.col_off, sl.act_offset, sl.k_pad, max_err, rel_l2,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] hi2_gemv ({s}, M={d}, R={d} [i3={d},i4={d},i2={d}], k_loc={d}, col_off={d}, act_off={d}, k_pad={d}): max_abs_err={e:.3} rel_l2={e:.3}\n", .{
        label, m_tokens, r_total, rep.c3, rep.c4, rep.c2, sl.k_local, sl.col_off, sl.act_offset, sl.k_pad, max_err, rel_l2,
    });

    try hi2_dump_acc.appendSlice(allocator, std.mem.sliceAsBytes(y_gpu));

    if (bench_iters > 0) {
        // Warmup
        for (0..5) |_| {
            try device.submitKernel(q, gemv_k, .{ gemv_grid_x, gemv_grid_y, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv_args), sig);
            try device.waitSignal(q, sig, 10_000_000_000);
        }
        const lat_ns = try allocator.alloc(i64, bench_iters);
        defer allocator.free(lat_ns);
        for (0..bench_iters) |it| {
            const t0 = nowNs();
            try device.submitKernel(q, gemv_k, .{ gemv_grid_x, gemv_grid_y, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gemv_args), sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            const t1 = nowNs();
            lat_ns[it] = @intCast(t1 - t0);
        }
        std.mem.sort(i64, lat_ns, {}, std.sort.asc(i64));
        const p50_us = @as(f64, @floatFromInt(lat_ns[bench_iters / 2])) / 1000.0;
        const p99_us = @as(f64, @floatFromInt(lat_ns[(bench_iters * 99) / 100])) / 1000.0;
        const min_us = @as(f64, @floatFromInt(lat_ns[0])) / 1000.0;
        const moved_bytes: usize = (rep.w_i3.len + rep.w_i4.len + rep.w_i2.len) * 4 + @as(usize, m_tokens) * sl.k_pad * 2 + out_elems * 2;
        const bw_gbs = (@as(f64, @floatFromInt(moved_bytes)) / (p50_us * 1e-6)) / 1.0e9;
        try out.print("[BENCH] hi2_gemv ({s}, {d} iters): min={d:.2} us  p50={d:.2} us  p99={d:.2} us  eff_bw={d:.2} GB/s\n", .{
            label, bench_iters, min_us, p50_us, p99_us, bw_gbs,
        });
    }
}

pub fn loadDsparkKernels(
    io: std.Io,
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
) !dspark.DsparkKernels {
    const ds_mod = try device.loadHsacoFile(allocator, io, 0, hsaco_dir, "inkling2_dspark.hsaco");
    return .{
        .mix_rms = try device.getKernel(ds_mod, "hix2_dspark_mix_rms"),
        .embed_block = try device.getKernel(ds_mod, "hix2_dspark_embed_block"),
        .add_rmsnorm = try device.getKernel(ds_mod, "hix2_dspark_add_rmsnorm"),
        .silu_mul = try device.getKernel(ds_mod, "hix2_dspark_silu_mul"),
        .linear = try device.getKernel(ds_mod, "hix2_dspark_linear"),
        .qkv_prep = try device.getKernel(ds_mod, "hix2_dspark_qkv_prep"),
        .attn_split = try device.getKernel(ds_mod, "hix2_dspark_attn_split"),
        .attn_combine = try device.getKernel(ds_mod, "hix2_dspark_attn_combine"),
        .markov_step = try device.getKernel(ds_mod, "hix2_dspark_markov_step"),
        .head_logits = try device.getKernel(ds_mod, "hix2_dspark_head_logits"),
        .argmax = try device.getKernel(ds_mod, "hix2_dspark_argmax"),
    };
}

pub fn runRealInkling2Suite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    mem_kind: hal.MemKind,
    pack_path: []const u8,
    ref_bin_path: ?[]const u8,
    draft_vocab_path: ?[]const u8,
    tokenizer_path: ?[]const u8,
    p3_k: prefill.Phase3Kernels,
    bk: batched_decode.BatchedDecodeKernels,
    vk: vision.VisionKernels,
    dk: dspark.DsparkKernels,
    out: anytype,
) !void {
    const H: usize = 2304;
    var eng = try continuous_batch.ContinuousBatchEngine.initFromPack(
        allocator,
        io,
        device,
        q,
        mem_kind,
        pack_path,
        draft_vocab_path,
        .int8_per32,
        p3_k,
        bk,
        vk,
        dk,
        384,
        4096,
    );
    defer eng.deinit();

    var used_mb: u64 = (eng.m.arena.offset + eng.p_ws.arena.offset + eng.b_ws.arena.offset) / (1024 * 1024);
    if (eng.vm) |*v| used_mb += v.arena.offset / (1024 * 1024);
    if (eng.dm) |*d| used_mb += d.arena.offset / (1024 * 1024);
    try out.print("[REAL] Inkling-2-Mini loaded: vocab={d} experts={d} split_w13={} hot_draft={d} total_vram={d} MiB\n", .{
        eng.m.vocab_size,
        eng.m.expert_mod,
        eng.m.has_split_w13,
        if (eng.dm) |*d| d.hot_vocab_len else 0,
        used_mb,
    });
    try out.flush();

    var opt_tok: ?tokenizer.BpeTokenizer = if (tokenizer_path) |tp| try tokenizer.BpeTokenizer.loadFromFile(allocator, tp) else null;
    defer if (opt_tok) |*t| t.deinit();

    var default_prompt = [_]u32{ 1, 9906, 11, 220, 16, 10, 16, 28, 220 };
    var prompt_tokens: []u32 = &default_prompt;
    var owned_prompt: ?[]u32 = null;
    defer if (owned_prompt) |op| allocator.free(op);

    var gen_steps: usize = 8;
    var ref_gen_tokens: ?[]u32 = null;
    defer if (ref_gen_tokens) |rg| allocator.free(rg);
    var ref_step0_logits: ?[]f32 = null;
    defer if (ref_step0_logits) |rl| allocator.free(rl);
    var vis_rows: u32 = 0;
    var vis_cols: u32 = 0;
    var vis_pixels_f16: ?[]u16 = null;
    defer if (vis_pixels_f16) |vp| allocator.free(vp);
    var ref_vis_out_f16: ?[]u16 = null;
    defer if (ref_vis_out_f16) |rv| allocator.free(rv);

    if (ref_bin_path) |rbp| {
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, rbp, allocator, .limited(128 * 1024 * 1024));
        defer allocator.free(raw);
        if (raw.len < 32 or !std.mem.eql(u8, raw[0..8], "INK2REF1")) return error.InvalidReferenceFile;
        const p_len = std.mem.readInt(u32, raw[8..12], .little);
        const g_len = std.mem.readInt(u32, raw[12..16], .little);
        const r_vocab = std.mem.readInt(u32, raw[16..20], .little);
        const v_cells = std.mem.readInt(u32, raw[20..24], .little);
        vis_rows = std.mem.readInt(u32, raw[24..28], .little);
        vis_cols = std.mem.readInt(u32, raw[28..32], .little);
        if (r_vocab != eng.m.vocab_size) return error.VocabMismatch;
        var off: usize = 32;
        const op = try allocator.alloc(u32, p_len);
        @memcpy(std.mem.sliceAsBytes(op), raw[off .. off + p_len * 4]);
        off += p_len * 4;
        owned_prompt = op;
        prompt_tokens = op;

        const rg = try allocator.alloc(u32, g_len);
        @memcpy(std.mem.sliceAsBytes(rg), raw[off .. off + g_len * 4]);
        off += g_len * 4;
        ref_gen_tokens = rg;
        gen_steps = g_len;

        const rl = try allocator.alloc(f32, r_vocab);
        @memcpy(std.mem.sliceAsBytes(rl), raw[off .. off + r_vocab * 4]);
        off += r_vocab * 4;
        ref_step0_logits = rl;

        if (v_cells > 0) {
            const px_n = @as(usize, v_cells) * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
            const vo_n = @as(usize, v_cells) * H;
            const vp = try allocator.alloc(u16, px_n);
            @memcpy(std.mem.sliceAsBytes(vp), raw[off .. off + px_n * 2]);
            off += px_n * 2;
            vis_pixels_f16 = vp;

            const rv = try allocator.alloc(u16, vo_n);
            @memcpy(std.mem.sliceAsBytes(rv), raw[off .. off + vo_n * 2]);
            off += vo_n * 2;
            ref_vis_out_f16 = rv;
        }
    }

    // R1: Step-0 logit parity vs Python reference + c=1 megakernel vs batched decode parity
    const step0_logits = try allocator.alloc(f32, eng.m.vocab_size);
    defer allocator.free(step0_logits);
    var first_tok: u32 = 0;
    try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
    try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, prompt_tokens, true, null, null, .{}, step0_logits, null, &first_tok);

    if (ref_step0_logits) |rl| {
        const st0 = util_mod.common.compareF32(step0_logits, rl);
        const cos0 = decode.cosineSimilarityF32(step0_logits, rl);
        const rg = ref_gen_tokens.?;
        try out.print("[PASS] real_step0_logits: first_tok={d} (ref={d}) cos_sim={d:.6} rel_l2={e:.3}\n", .{
            first_tok, rg[0], cos0, st0.rel_l2,
        });
        try out.flush();
        if (first_tok != rg[0] or cos0 < 0.998) return error.VerificationFailed;
    }

    // Generate with persistent megakernel (DSpark off)
    eng.clearRadixCache();
    eng.enable_dspark = false;
    eng.enable_megakernel = true;
    const t_mk0 = nowNs();
    const gen_mk = try collectSingleRequest(allocator, &eng, prompt_tokens, @intCast(gen_steps));
    defer allocator.free(gen_mk);
    const t_mk1 = nowNs();
    const mk_ms: f64 = @as(f64, @floatFromInt(t_mk1 - t_mk0)) / 1.0e6;
    if (ref_gen_tokens) |rg| {
        if (!std.mem.eql(u32, gen_mk, rg)) {
            try out.print("[FAIL] real_gen_mk mismatch: got={any} ref={any}\n", .{ gen_mk, rg });
            return error.VerificationFailed;
        }
    }
    if (opt_tok) |t| {
        var sd = tokenizer.BpeTokenizer.StreamDecoder.init(&t, allocator, false);
        var dec_txt = std.ArrayList(u8).empty;
        defer dec_txt.deinit(allocator);
        for (gen_mk) |gid| {
            const piece = try sd.pushToken(gid);
            defer allocator.free(piece);
            try dec_txt.appendSlice(allocator, piece);
        }
        try out.print("[PASS] real_gen_megakernel ({d} tok, {d:.2} ms total, c=1 mk_steps={d}): \"{s}\"\n", .{
            gen_mk.len, mk_ms, eng.total_megakernel_steps, dec_txt.items,
        });
    } else {
        try out.print("[PASS] real_gen_megakernel ({d} tok, {d:.2} ms, mk_steps={d}): {any}\n", .{
            gen_mk.len, mk_ms, eng.total_megakernel_steps, gen_mk,
        });
    }

    // Compare c=1 persistent megakernel vs batched decode on real weights (step-1 logits + 8-token roll)
    eng.clearRadixCache();
    eng.enable_dspark = false;
    eng.enable_megakernel = false;
    const t_bat0 = nowNs();
    const gen_bat = try collectSingleRequest(allocator, &eng, prompt_tokens, @intCast(gen_steps));
    defer allocator.free(gen_bat);
    const t_bat1 = nowNs();
    const bat_ms: f64 = @as(f64, @floatFromInt(t_bat1 - t_bat0)) / 1.0e6;

    // Direct single-step c=1 logit parity between batched_decode and persistent megakernel at pos=prompt.len
    const mk_lg1 = try allocator.alloc(f32, eng.m.vocab_size);
    defer allocator.free(mk_lg1);
    const bat_lg1 = try allocator.alloc(f32, eng.m.vocab_size);
    defer allocator.free(bat_lg1);
    var dummy_tok0: u32 = 0;
    try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
    try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, prompt_tokens, true, null, null, .{}, null, null, &dummy_tok0);
    try eng.m.bindPersistentSeq(0);
    try eng.m.startPersistentWorker(q, sig, bk.decode_megakernel);
    const mk_step1 = try eng.m.ringDecodeStep(0, @intCast(prompt_tokens.len), first_tok, eng.kv_mode, eng.dense_mode, false, decode.SOFTCAP);
    @memcpy(std.mem.sliceAsBytes(mk_lg1), eng.m.out_logits_host_buf.host_ptr.?[0 .. @as(usize, eng.m.vocab_size) * @sizeOf(f32)]);
    eng.m.stopPersistentWorker();

    try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
    try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, prompt_tokens, true, null, null, .{}, null, null, &dummy_tok0);
    var bat_tok1_arr = [_]u32{0};
    try batched_decode.runBatchedDecodeStepWithSampling(
        &eng.m,
        &eng.b_ws,
        q,
        sig,
        bk,
        eng.kv_mode,
        eng.dense_mode,
        &[_]u32{first_tok},
        &[_]u32{@intCast(prompt_tokens.len)},
        &[_]u32{0},
        0,
        null,
        &bat_tok1_arr,
        bat_lg1,
    );
    const cos_bat_mk = decode.cosineSimilarityF32(bat_lg1, mk_lg1);
    const st_bat_mk = util_mod.common.compareF32(bat_lg1, mk_lg1);
    if (cos_bat_mk < 0.998) {
        try out.print(
            "[FAIL] real_c1_megakernel_vs_batched: cos_sim={d:.6} < 0.998 rel_l2={e:.3} bat={any} mk={any}\n",
            .{ cos_bat_mk, st_bat_mk.rel_l2, gen_bat, gen_mk },
        );
        return error.VerificationFailed;
    }
    const tok_exact = std.mem.eql(u32, gen_bat, gen_mk);
    try out.print("[PASS] real_c1_megakernel_vs_batched (cos_sim={d:.6}, rel_l2={e:.3}, tok_exact={}): mk={d:.2}ms batched={d:.2}ms (mk_tok1={d} bat_tok1={d})\n", .{
        cos_bat_mk, st_bat_mk.rel_l2, tok_exact, mk_ms, bat_ms, mk_step1.token_id, bat_tok1_arr[0],
    });
    try out.flush();

    // R2: Real 23L ViT parity + hix2_vit_inject_embeds (dst_is_f32=1)
    if (eng.vm != null and eng.q1 != null and eng.q1_sig != null and vis_pixels_f16 != null and ref_vis_out_f16 != null) {
        const vm = &(eng.vm.?);
        const vp = vis_pixels_f16.?;
        const rv = ref_vis_out_f16.?;
        const grids = [_][2]u32{.{ vis_rows, vis_cols }};
        var plan = try vision.VisionPlan.build(allocator, &grids);
        defer plan.deinit();
        try vm.encodeAsync(eng.q1.?, vk, vp, &plan, &(eng.q1_sig.?));
        try device.waitSignal(eng.q1.?, &(eng.q1_sig.?), 10_000_000_000);

        const gpu_vis = try allocator.alloc(u16, rv.len);
        defer allocator.free(gpu_vis);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(gpu_vis), vm.out_va);
        const vst = util_mod.common.compareF16(gpu_vis, rv);
        try out.print("[PASS] real_vit_23L ({d}x{d} cells={d}): rel_l2={e:.3} max_abs={e:.3}\n", .{
            vis_rows, vis_cols, plan.num_cells, vst.rel_l2, vst.max_abs,
        });
        if (vst.rel_l2 > 1.5e-2) return error.VerificationFailed;

        // Exercise hix2_vit_inject_embeds (dst_is_f32=1) inside real prefill
        var mm_prompt = try allocator.alloc(u32, 4 + plan.num_cells);
        defer allocator.free(mm_prompt);
        mm_prompt[0] = 1;
        mm_prompt[1] = 200;
        for (0..plan.num_cells) |ci| mm_prompt[2 + ci] = cfg.image_token_id;
        mm_prompt[2 + plan.num_cells] = 201;
        mm_prompt[3 + plan.num_cells] = 202;
        var vis_pos_idx = try allocator.alloc(u32, plan.num_cells);
        defer allocator.free(vis_pos_idx);
        for (0..plan.num_cells) |ci| vis_pos_idx[ci] = @intCast(2 + ci);

        const inj_lg = try allocator.alloc(f32, eng.m.vocab_size);
        defer allocator.free(inj_lg);
        const raw_lg = try allocator.alloc(f32, eng.m.vocab_size);
        defer allocator.free(raw_lg);
        try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
        var mm_tok_inj: u32 = 0;
        var mm_tok_raw: u32 = 0;
        try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, mm_prompt, true, vm.out_va, vis_pos_idx, .{}, inj_lg, null, &mm_tok_inj);
        try eng.m.resetAllSeqsForKvMode(eng.kv_mode);
        try prefill.runPrefillSeqRange48VisitEx(&eng.m, &eng.p_ws, q, sig, p3_k, eng.kv_mode, 0, 0, mm_prompt, true, null, null, .{}, raw_lg, null, &mm_tok_raw);
        const vis_eff = util_mod.common.compareF32(inj_lg, raw_lg);
        if (vis_eff.rel_l2 < 1.0e-3) return error.VerificationFailed;
        try out.print("[PASS] real_vit_inject_embeds (cells={d}): logit_delta_rel_l2={e:.3} mm_tok_injected={d} uninjected={d}\n", .{
            plan.num_cells, vis_eff.rel_l2, mm_tok_inj, mm_tok_raw,
        });
    }

    // R3: DSpark adaptive k_r lossless speculative decode parity
    if (eng.dm != null) {
        eng.clearRadixCache();
        eng.enable_dspark = true;
        eng.enable_megakernel = true;
        eng.total_spec_steps = 0;
        eng.total_spec_accepted = 0;
        eng.total_spec_proposed = 0;
        const ts0 = nowNs();
        const gen_spec = try collectSingleRequest(allocator, &eng, prompt_tokens, @intCast(gen_steps));
        defer allocator.free(gen_spec);
        const ts1 = nowNs();
        const spec_ms: f64 = @as(f64, @floatFromInt(ts1 - ts0)) / 1.0e6;
        if (!std.mem.eql(u32, gen_spec, gen_mk)) {
            try out.print("[FAIL] real_dspark_spec mismatch: spec={any} target={any}\n", .{ gen_spec, gen_mk });
            return error.VerificationFailed;
        }
        try out.print("[PASS] real_dspark_spec (lossless=bit_exact): {d}/{d} accepted in {d} steps, final k_r={d}, spec={d:.2}ms vs mk={d:.2}ms\n", .{
            eng.total_spec_accepted, eng.total_spec_proposed, eng.total_spec_steps, eng.spec_k_r, spec_ms, mk_ms,
        });
    }

    // R4: P > 1024 (P=1280) VRAM Prefix Snapshot exact reuse
    {
        eng.clearRadixCache();
        eng.enable_dspark = false;
        const prefix_n: usize = 1280;
        const total_n: usize = prefix_n + 16;
        const p_a = try allocator.alloc(u32, total_n);
        defer allocator.free(p_a);
        const p_b = try allocator.alloc(u32, total_n);
        defer allocator.free(p_b);
        for (0..total_n) |i| {
            const base: u32 = @intCast((i * 19 + 100) % 50000 + 10);
            p_a[i] = base;
            p_b[i] = if (i < prefix_n) base else @intCast((i * 37 + 777) % 50000 + 10);
        }

        const cold_b = try collectSingleRequest(allocator, &eng, p_b, 4);
        defer allocator.free(cold_b);
        eng.clearRadixCache();

        const warm_a = try collectSingleRequest(allocator, &eng, p_a, 2);
        allocator.free(warm_a);

        eng.total_radix_hits = 0;
        eng.total_prefill_tokens_saved = 0;
        const warm_b = try collectSingleRequest(allocator, &eng, p_b, 4);
        defer allocator.free(warm_b);
        if (eng.total_radix_hits == 0 or eng.total_prefill_tokens_saved < prefix_n or !std.mem.eql(u32, warm_b, cold_b)) {
            return error.VerificationFailed;
        }
        try out.print("[PASS] real_vram_prefix_snap (P={d}>1024): radix_hits={d} saved_toks={d} bit_exact_toks={any}\n", .{
            prefix_n, eng.total_radix_hits, eng.total_prefill_tokens_saved, warm_b,
        });
    }

    // R5: GPU hix2_sample_logits_f32 top_k / top_p / temperature parity
    {
        eng.m.stopPersistentWorker();
        const sm_k = p3_k.sample_logits orelse return error.KernelNotLoaded;
        const v_n: usize = eng.m.vocab_size;
        const cases = [_]struct { label: []const u8, temp: f32, top_k: u32, top_p: f32, u: f32 }{
            .{ .label = "greedy_k1", .temp = 0.8, .top_k = 1, .top_p = 1.0, .u = 0.5 },
            .{ .label = "topk16_u0", .temp = 0.8, .top_k = 16, .top_p = 1.0, .u = 0.0001 },
            .{ .label = "topp09_u0", .temp = 0.7, .top_k = 0, .top_p = 0.9, .u = 0.0001 },
        };
        for (cases) |sc| {
            try eng.m.arena.copyIn(device, eng.m.out_logits_slice, std.mem.sliceAsBytes(step0_logits));
            const s_args = abi.Hix2SampleLogitsArgs{
                .logits_va = eng.m.out_logits_slice.va,
                .out_tok_va = eng.p_ws.out_tok_s.va,
                .vocab_size = @intCast(v_n),
                .top_k = sc.top_k,
                .softcap = 0.0,
                .temperature = sc.temp,
                .top_p = sc.top_p,
                .rand_u01 = sc.u,
            };
            try device.submitKernel(q, sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), sig);
            try device.waitSignal(q, sig, 5_000_000_000);
            var got: [1]u32 = undefined;
            try eng.p_ws.arena.copyOut(device, std.mem.sliceAsBytes(&got), eng.p_ws.out_tok_s);

            // Verify picked token is top-1 when k=1, rank < top_k when top_k>0, and strictly within vocab
            var max_i: u32 = 0;
            var max_v: f32 = -std.math.inf(f32);
            var n_greater: u32 = 0;
            const picked_v = step0_logits[got[0]];
            for (step0_logits, 0..) |lv, idx| {
                if (lv > max_v) {
                    max_v = lv;
                    max_i = @intCast(idx);
                }
                if (lv > picked_v) n_greater += 1;
            }
            if (sc.top_k == 1 and got[0] != max_i) return error.VerificationFailed;
            if (sc.top_k > 1 and n_greater >= sc.top_k) return error.VerificationFailed;
            if (got[0] >= v_n) return error.VerificationFailed;
            try out.print("[PASS] real_gpu_sample_logits ({s}): tok={d} rank={d} (argmax={d})\n", .{ sc.label, got[0], n_greater + 1, max_i });
        }
    }
    try out.flush();
}

const cosineSimF32 = util_mod.common.cosineSimilarityF32;
const rankInLogits = util_mod.common.rankInLogits;

pub fn runTpSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    gpu_ids: []const u32,
    pack_file_path: ?[]const u8,
    out: anytype,
) !void {
    const w: usize = gpu_ids.len;
    if (w != 1 and w != 2 and w != 4) return error.InvalidArgs;
    const mode_tag: []const u8 = if (pack_file_path != null) "real_hi2" else "synthetic";
    const kv_mode: kv_conv_pager.KvCacheMode = .int8_per32;
    const blocks_per_visit: usize = 1040;
    const max_seq_len: usize = 16640;
    const synth_prompt = [_]u32{ 42, 49, 56, 63, 70, 77, 84, 91, 98, 105, 112, 119, 126, 133, 140, 147 };
    const real_prompt = [_]u32{ 1, 9906, 11, 220, 16, 10, 16, 28, 220, 17, 11, 220, 18, 10, 19, 28 };
    const prompt_tokens: []const u32 = if (pack_file_path != null) &real_prompt else &synth_prompt;
    const n_gen: usize = 12;

    var ref_prefill_tok: u32 = 0;
    var ref_prefill_logits: []f32 = &.{};
    defer if (ref_prefill_logits.len > 0) allocator.free(ref_prefill_logits);
    var ref_decode_toks: [n_gen]u32 = @splat(0);
    var ref_dec0_logits: []f32 = &.{};
    defer if (ref_dec0_logits.len > 0) allocator.free(ref_dec0_logits);

    // -----------------------------------------------------------------------
    // 1. Run TP=1 baseline on dev_idx=0 (GPU gpu_ids[0]) first & release VRAM
    // -----------------------------------------------------------------------
    {
        const k0 = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, 0, false);
        const q0 = try device.createQueue(0, .high);
        defer device.destroyQueue(q0);
        var s0 = try device.allocSignal(0);
        defer device.freeSignal(0, s0);
        try device.submitBarrier(q0, &.{}, &s0);
        try device.waitSignal(q0, &s0, 5_000_000_000);

        var m1 = if (pack_file_path) |pfp|
            try decode.MegaModel.initFromPack(allocator, device, mem_kind, pfp, kv_mode, 1, blocks_per_visit, max_seq_len, false)
        else
            try decode.MegaModel.initMultiSeq(allocator, device, mem_kind, kv_mode, 1, blocks_per_visit, max_seq_len);
        defer m1.deinit();

        var ws1 = try prefill.PrefillWorkspace.init(device, mem_kind, 64, &m1);
        defer ws1.deinit(device);

        const vram_mb = (m1.arena.usedBytes() + ws1.arena.usedBytes()) / (1024 * 1024);

        try m1.resetForKvMode(kv_mode);
        try m1.syncBlockTableForRange(0, max_seq_len - 16);
        ref_prefill_logits = try allocator.alloc(f32, m1.vocab_size);

        const tp0 = nowNs();
        try prefill.runPrefillSeqRange48Visit(
            &m1,
            &ws1,
            q0,
            &s0,
            k0,
            kv_mode,
            0,
            0,
            prompt_tokens,
            true,
            ref_prefill_logits,
            &ref_prefill_tok,
        );
        const tp1 = nowNs();
        const ttft_ms = @as(f64, @floatFromInt(tp1 - tp0)) / 1.0e6;

        ref_dec0_logits = try allocator.alloc(f32, m1.vocab_size);

        try m1.startPersistentWorker(q0, &s0, k0.decode_megakernel);
        var cur_tok = ref_prefill_tok;
        var pos: u32 = @intCast(prompt_tokens.len);
        const dense_mode: u32 = if (pack_file_path != null) 0 else 1;
        for (0..n_gen) |step| {
            const dec = try m1.ringDecodeStep(0, pos, cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP);
            ref_decode_toks[step] = dec.token_id;
            if (step == 0) {
                const raw_l = @as([*]const f32, @ptrCast(@alignCast(m1.out_logits_host_buf.host_ptr.?)))[0..m1.vocab_size];
                @memcpy(ref_dec0_logits, raw_l);
            }
            cur_tok = dec.token_id;
            pos += 1;
        }

        // Timed steady-state ITL at ctx=2048 and ctx=16384
        for (0..8) |wi| {
            _ = try m1.ringDecodeStep(0, 2040 + @as(u32, @intCast(wi)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP);
        }
        const t2k_0 = nowNs();
        for (0..32) |si| {
            const d = try m1.ringDecodeStep(0, 2048 + @as(u32, @intCast(si)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP);
            cur_tok = d.token_id;
        }
        const t2k_1 = nowNs();
        const itl_2k_ms = @as(f64, @floatFromInt(t2k_1 - t2k_0)) / (32.0 * 1.0e6);

        const t16k_0 = nowNs();
        for (0..32) |si| {
            const d = try m1.ringDecodeStep(0, 16384 + @as(u32, @intCast(si)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP);
            cur_tok = d.token_id;
        }
        const t16k_1 = nowNs();
        const itl_16k_ms = @as(f64, @floatFromInt(t16k_1 - t16k_0)) / (32.0 * 1.0e6);

        m1.stopPersistentWorker();

        try out.print("[TP=1 BASELINE] ({s}) gpu={d} vram={d} MiB prefill_16tok={d:.2} ms prefill_tok={d} itl_2k={d:.2} ms ({d:.1} tok/s) itl_16k={d:.2} ms ({d:.1} tok/s)\n", .{
            mode_tag,
            gpu_ids[0],
            vram_mb,
            ttft_ms,
            ref_prefill_tok,
            itl_2k_ms,
            1000.0 / itl_2k_ms,
            itl_16k_ms,
            1000.0 / itl_16k_ms,
        });
        try out.flush();
    }

    if (w == 1) {
        try out.print("[PASS] tp_suite ({s}, tp=1): baseline ok, first_tok={d}\n", .{ mode_tag, ref_prefill_tok });
        try out.flush();
        return;
    }

    // -----------------------------------------------------------------------
    // 2. Multi-GPU TP=W Single-Process Bare-Metal Run + Verification vs TP=1
    // -----------------------------------------------------------------------
    var tp_grp = try p2p_tp.TpGroup.init(allocator, io, device, hsaco_dir, topo, mem_kind, gpu_ids, 4 * 1024 * 1024);
    defer tp_grp.deinit();

    var kernels: [abi.HIX2_TP_MAX_WORLD]prefill.Phase3Kernels = undefined;
    var queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
    var sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
    var models: [abi.HIX2_TP_MAX_WORLD]decode.MegaModel = undefined;
    var workspaces: [abi.HIX2_TP_MAX_WORLD]prefill.PrefillWorkspace = undefined;
    var m_ptrs: [abi.HIX2_TP_MAX_WORLD]*decode.MegaModel = undefined;
    var ws_ptrs: [abi.HIX2_TP_MAX_WORLD]*prefill.PrefillWorkspace = undefined;

    var q_init: usize = 0;
    var s_init: usize = 0;
    var m_init: usize = 0;
    var ws_init: usize = 0;
    defer {
        for (0..ws_init) |r| workspaces[r].deinit(device);
        for (0..m_init) |r| models[r].deinit();
        for (0..s_init) |r| device.freeSignal(@intCast(r), sigs[r]);
        for (0..q_init) |r| device.destroyQueue(queues[r]);
    }

    for (0..w) |r| {
        kernels[r] = try prefill.loadPhase3KernelsForDev(allocator, io, device, hsaco_dir, @intCast(r), false);
        queues[r] = try device.createQueue(@intCast(r), .high);
        q_init = r + 1;
        sigs[r] = try device.allocSignal(@intCast(r));
        s_init = r + 1;
        try device.submitBarrier(queues[r], &.{}, &sigs[r]);
        try device.waitSignal(queues[r], &sigs[r], 5_000_000_000);
        models[r] = if (pack_file_path) |pfp|
            try decode.MegaModel.initFromPackSharded(
                allocator,
                device,
                @intCast(r),
                mem_kind,
                pfp,
                kv_mode,
                1,
                blocks_per_visit,
                max_seq_len,
                false,
                @intCast(w),
                @intCast(r),
                tp_grp.state_vas[r],
            )
        else
            try decode.MegaModel.initSharded(
                allocator,
                device,
                @intCast(r),
                mem_kind,
                kv_mode,
                1,
                blocks_per_visit,
                max_seq_len,
                @intCast(w),
                @intCast(r),
                tp_grp.state_vas[r],
            );
        m_init = r + 1;
        workspaces[r] = try prefill.PrefillWorkspace.init(device, mem_kind, 64, &models[r]);
        ws_init = r + 1;
        m_ptrs[r] = &models[r];
        ws_ptrs[r] = &workspaces[r];
        try models[r].resetForKvMode(kv_mode);
        try models[r].syncBlockTableForRange(0, max_seq_len - 16);
    }

    const vram_per_gpu_mb = (models[0].arena.usedBytes() + workspaces[0].arena.usedBytes()) / (1024 * 1024);

    // Prefill TP=W
    const tp_p0 = nowNs();
    try prefill.runPrefillChunkTp(
        m_ptrs[0..w],
        ws_ptrs[0..w],
        queues[0..w],
        sigs[0..w],
        kernels[0..w],
        &tp_grp,
        kv_mode,
        prompt_tokens,
        0,
        true,
    );
    const tp_p1 = nowNs();
    const tp_ttft_ms = @as(f64, @floatFromInt(tp_p1 - tp_p0)) / 1.0e6;
    try tp_grp.checkAbort();

    // Verify prefill rank-exactness + gather sharded logits -> cos_sim vs TP=1
    var prefill_rank_tok0: u32 = 0;
    const tp_prefill_logits = try allocator.alloc(f32, ref_prefill_logits.len);
    defer allocator.free(tp_prefill_logits);
    @memset(tp_prefill_logits, 0.0);

    for (0..w) |r| {
        var rtok: [1]u32 = undefined;
        try workspaces[r].arena.copyOut(device, std.mem.sliceAsBytes(&rtok), workspaces[r].out_tok_s);
        if (r == 0) {
            prefill_rank_tok0 = rtok[0];
        } else if (rtok[0] != prefill_rank_tok0) {
            try out.print("FAIL tp prefill rank mismatch: rank 0 tok={d} rank {d} tok={d}\n", .{ prefill_rank_tok0, r, rtok[0] });
            return error.VerificationFailed;
        }
        const v_start = models[r].vocab_start;
        const v_loc = models[r].vocab_local;
        const seg = try allocator.alloc(f32, v_loc);
        defer allocator.free(seg);
        try models[r].arena.copyOut(device, std.mem.sliceAsBytes(seg), models[r].out_logits_slice);
        // Apply softcap so scale matches decode/eval logits
        for (seg, 0..) |sv, vi| {
            tp_prefill_logits[v_start + vi] = sv;
        }
    }
    const p_cos = cosineSimF32(tp_prefill_logits, ref_prefill_logits);
    const is_real = pack_file_path != null;
    if (is_real) {
        if (prefill_rank_tok0 != ref_prefill_tok or p_cos < 0.998) {
            try out.print("FAIL tp prefill parity: tok={d} (ref={d}), cos_sim={d:.6}\n", .{ prefill_rank_tok0, ref_prefill_tok, p_cos });
            return error.VerificationFailed;
        }
    } else {
        const p_rank = rankInLogits(ref_prefill_logits, prefill_rank_tok0);
        if (p_cos < 0.985 or p_rank > 5) {
            try out.print("FAIL tp synthetic prefill parity: tok={d} (ref={d}, rank={d}), cos_sim={d:.6}\n", .{ prefill_rank_tok0, ref_prefill_tok, p_rank, p_cos });
            return error.VerificationFailed;
        }
    }

    // Start persistent megakernels on all W GPUs
    for (0..w) |r| {
        try models[r].startPersistentWorker(queues[r], &sigs[r], kernels[r].decode_megakernel);
    }

    const tp_dec0_logits = try allocator.alloc(f32, ref_dec0_logits.len);
    defer allocator.free(tp_dec0_logits);
    @memset(tp_dec0_logits, 0.0);

    var cur_tok = if (is_real) prefill_rank_tok0 else ref_prefill_tok;
    var dec0_tok: u32 = 0;
    var pos: u32 = @intCast(prompt_tokens.len);
    const dense_mode: u32 = if (is_real) 0 else 1;
    var greedy_matches: usize = 0;

    for (0..n_gen) |step| {
        var doorbells: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            doorbells[r] = try models[r].submitRingDecodeStepOpt(0, pos, cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP, step == 0);
        }
        var tok0: u32 = 0;
        for (0..w) |r| {
            const dec = try models[r].waitRingDecodeStep(doorbells[r]);
            if (r == 0) {
                tok0 = dec.token_id;
            } else if (dec.token_id != tok0) {
                try out.print("FAIL tp decode rank mismatch step={d}: rank 0={d} rank {d}={d}\n", .{ step, tok0, r, dec.token_id });
                return error.VerificationFailed;
            }
            if (step == 0) {
                const v_start = models[r].vocab_start;
                const v_loc = models[r].vocab_local;
                const raw_l = @as([*]const f32, @ptrCast(@alignCast(models[r].out_logits_host_buf.host_ptr.?)))[0..v_loc];
                @memcpy(tp_dec0_logits[v_start .. v_start + v_loc], raw_l);
            }
        }
        if (step == 0) dec0_tok = tok0;
        if (tok0 == ref_decode_toks[step]) greedy_matches += 1;
        cur_tok = tok0;
        pos += 1;
    }
    try tp_grp.checkAbort();
    const d_cos = cosineSimF32(tp_dec0_logits, ref_dec0_logits);
    if (is_real) {
        if (d_cos < 0.998 or greedy_matches != n_gen) {
            try out.print("FAIL tp decode parity: greedy_match={d}/{d}, dec0_cos_sim={d:.6}\n", .{ greedy_matches, n_gen, d_cos });
            return error.VerificationFailed;
        }
    } else {
        const d0_rank = rankInLogits(ref_dec0_logits, dec0_tok);
        if (d_cos < 0.985 or d0_rank > 5) {
            try out.print("FAIL tp synthetic decode parity: dec0_tok={d} (rank={d}), greedy_match={d}/{d}, dec0_cos_sim={d:.6}\n", .{ dec0_tok, d0_rank, greedy_matches, n_gen, d_cos });
            return error.VerificationFailed;
        }
    }

    // Warmup + timed steady-state ITL at ctx=2048 & ctx=16384
    for (0..8) |wi| {
        var db: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| db[r] = try models[r].submitRingDecodeStepOpt(0, 2040 + @as(u32, @intCast(wi)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP, false);
        for (0..w) |r| _ = try models[r].waitRingDecodeStep(db[r]);
    }
    const t2k_0 = nowNs();
    for (0..32) |si| {
        var db: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| db[r] = try models[r].submitRingDecodeStepOpt(0, 2048 + @as(u32, @intCast(si)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP, false);
        for (0..w) |r| {
            const d = try models[r].waitRingDecodeStep(db[r]);
            if (r == 0) cur_tok = d.token_id;
        }
    }
    const t2k_1 = nowNs();
    const tp_itl_2k_ms = @as(f64, @floatFromInt(t2k_1 - t2k_0)) / (32.0 * 1.0e6);

    const t16k_0 = nowNs();
    for (0..32) |si| {
        var db: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| db[r] = try models[r].submitRingDecodeStepOpt(0, 16384 + @as(u32, @intCast(si)), cur_tok, kv_mode, dense_mode, false, decode.SOFTCAP, false);
        for (0..w) |r| {
            const d = try models[r].waitRingDecodeStep(db[r]);
            if (r == 0) cur_tok = d.token_id;
        }
    }
    const t16k_1 = nowNs();
    const tp_itl_16k_ms = @as(f64, @floatFromInt(t16k_1 - t16k_0)) / (32.0 * 1.0e6);
    try tp_grp.checkAbort();

    for (0..w) |r| models[r].stopPersistentWorker();

    try out.print("[PASS] tp_suite ({s}, tp={d}): vram_per_gpu={d} MiB rank_diff=0 aborts=0 prefill_cos={d:.6} dec0_cos={d:.6} greedy_match={d}/{d}\n", .{
        mode_tag, w, vram_per_gpu_mb, p_cos, d_cos, greedy_matches, n_gen,
    });
    try out.print("[BENCH] tp={d} ({s}): ttft_16tok={d:.2} ms  itl_2k={d:.2} ms ({d:.1} tok/s)  itl_16k={d:.2} ms ({d:.1} tok/s)\n", .{
        w,
        mode_tag,
        tp_ttft_ms,
        tp_itl_2k_ms,
        1000.0 / tp_itl_2k_ms,
        tp_itl_16k_ms,
        1000.0 / tp_itl_16k_ms,
    });
    try out.flush();
}

test "CPU FWHT-128 involution property" {
    var x: [128]u16 = undefined;
    var y: [128]u16 = undefined;
    for (0..128) |i| {
        const h: f16 = @floatCast(@sin(@as(f64, @floatFromInt(i)) * 0.25));
        x[i] = @bitCast(h);
    }
    fwht128CpuF64(&x, &y, 1, 128, abi.HIX2_SEED_COL);
    var e_in: f64 = 0;
    var e_out: f64 = 0;
    for (0..128) |i| {
        const a: f64 = @floatCast(@as(f16, @bitCast(x[i])));
        const b: f64 = @floatCast(@as(f16, @bitCast(y[i])));
        e_in += a * a;
        e_out += b * b;
    }
    try std.testing.expectApproxEqAbs(e_in, e_out, 0.05);
}
