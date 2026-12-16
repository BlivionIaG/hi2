//! Verification suite for Qwen4 Vision + M-RoPE + VCN JPEG DMA-BUF (`--test-qwen4-vision`).
//!
//! Covers:
//!   1. Synthetic ViT (K=4304 non-128-multiple MLP, head_dim=72, bilinear pos_embed, 2x2 merger) vs CPU FP64 oracle.
//!   2. Hardware VCN JPEG DMA-BUF -> `VcnVisionPool` -> `Qwen4Vision.encodeImage` vs CPU RGB path (skips if no VCN).
//!   3. Multimodal `Qwen4Engine` + HTTP `/v1/chat/completions` base64 JPEG SSE loopback (`200 OK`, M-RoPE, decode).
//!   4. Optional HF real-weight visual golden parity (`after_patch_embed`, `after_block0`, `after_blocks`,
//!      `after_merger`, M-RoPE positions/delta, and JPEG/RGB parity).
const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const vcn = @import("../../hal/vcn.zig");
const model_config = @import("../../loader/model_config.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const mm = @import("../../server/multimodal_decode.zig");
const io_uring_http = @import("../../server/io_uring_http.zig");
const image_prep = @import("../lfm3/image_prep.zig");
const golden = @import("../lfm3/golden_test.zig");
const vcn_pool_mod = @import("../vcn_vision_pool.zig");
const pack_qwen4 = @import("pack.zig");
const pack_qwen4_test = @import("pack_test.zig");
const runner = @import("runner.zig");
const e2e = @import("e2e_test.zig");
const vision_mod = @import("vision.zig");

const Qwen4Engine = runner.Qwen4Engine;
const Qwen4Vision = vision_mod.Qwen4Vision;
const Qwen4VisionConfig = vision_mod.Qwen4VisionConfig;

fn cosineF16VsF64(got: []const u16, ref: []const f64) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (got, ref) |gb, r| {
        const g = util.common.f16BitsToF64(gb);
        dot += g * r;
        na += g * g;
        nb += r * r;
    }
    const den = @sqrt(na) * @sqrt(nb);
    return if (den > 0.0) dot / den else 0.0;
}

fn cosineF16VsF16(a: []const u16, b: []const u16) f64 {
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |ab, bb| {
        const fa = util.common.f16BitsToF64(ab);
        const fb = util.common.f16BitsToF64(bb);
        dot += fa * fb;
        na += fa * fa;
        nb += fb * fb;
    }
    const den = @sqrt(na) * @sqrt(nb);
    return if (den > 0.0) dot / den else 0.0;
}

fn readDevF64(alloc: std.mem.Allocator, device: hal.DeviceHAL, buf: hal.GpuBuf, va: u64, count: usize) ![]f64 {
    const tmp = try alloc.alloc(u16, count);
    defer alloc.free(tmp);
    const out = try alloc.alloc(f64, count);
    errdefer alloc.free(out);
    try device.copyD2H(std.mem.sliceAsBytes(tmp), buf, @intCast(va - buf.va));
    for (tmp, out) |b, *o| o.* = util.common.f16BitsToF64(b);
    return out;
}

fn readDevF16(alloc: std.mem.Allocator, device: hal.DeviceHAL, buf: hal.GpuBuf, va: u64, count: usize) ![]u16 {
    const out = try alloc.alloc(u16, count);
    errdefer alloc.free(out);
    try device.copyD2H(std.mem.sliceAsBytes(out), buf, @intCast(va - buf.va));
    return out;
}

fn oracleYX(t: usize, grid_w: usize, merge: usize) struct { y: usize, x: usize } {
    const unit = merge * merge;
    const blk = t / unit;
    const r = t - blk * unit;
    const bw = grid_w / merge;
    return .{ .y = (blk / bw) * merge + (r / merge), .x = (blk % bw) * merge + (r % merge) };
}

fn oracleLayerNorm(x: []const f64, w: []const f64, b: []const f64, out: []f64, rows: usize, dim: usize, eps: f64) void {
    for (0..rows) |r| {
        const row = x[r * dim ..][0..dim];
        const dst = out[r * dim ..][0..dim];
        var mean: f64 = 0.0;
        for (row) |v| mean += v;
        mean /= @as(f64, @floatFromInt(dim));
        var var_sum: f64 = 0.0;
        for (row) |v| {
            const d = v - mean;
            var_sum += d * d;
        }
        const inv = 1.0 / @sqrt(var_sum / @as(f64, @floatFromInt(dim)) + eps);
        for (0..dim) |c| {
            dst[c] = (row[c] - mean) * inv * w[c] + b[c];
        }
    }
}

fn oracleErfF64(x: f64) f64 {
    const ax = @abs(x);
    if (ax >= 6.0) return if (x >= 0.0) 1.0 else -1.0;
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const res = 1.0 - poly * @exp(-ax * ax);
    return if (x >= 0.0) res else -res;
}

fn oracleLinear(x: []const f64, w: []const f64, b: ?[]const f64, out: []f64, m: usize, n: usize, k: usize, act: enum { none, gelu_tanh, gelu_exact, add_resid }, resid: ?[]const f64) void {
    for (0..m) |r| {
        for (0..n) |c| {
            var acc: f64 = if (b) |bv| bv[c] else 0.0;
            for (0..k) |kk| {
                acc += x[r * k + kk] * w[c * k + kk];
            }
            const y = switch (act) {
                .none => acc,
                .gelu_tanh => blk: {
                    const t = 0.7978845608028654 * (acc + 0.044715 * acc * acc * acc);
                    break :blk 0.5 * acc * (1.0 + std.math.tanh(t));
                },
                .gelu_exact => 0.5 * acc * (1.0 + oracleErfF64(acc * 0.7071067811865475)),
                .add_resid => resid.?[r * n + c] + acc,
            };
            out[r * n + c] = y;
        }
    }
}

fn runOracleViT(alloc: std.mem.Allocator, vis: *const Qwen4Vision, px_f16: []const u16, grid_h: usize, grid_w: usize) ![]f64 {
    const cfg = vis.cfg;
    const n_p = grid_h * grid_w;
    const H: usize = cfg.hidden_size;
    const pk: usize = cfg.patchK();
    const S: usize = cfg.gridSide();
    const merge: usize = cfg.spatial_merge_size;
    const n_h: usize = cfg.num_heads;
    const hd: usize = cfg.head_dim;
    const mlp_d: usize = cfg.intermediate_size;
    const m_in: usize = cfg.mergerInDim();
    const n_merged: usize = n_p / (merge * merge);
    const od: usize = cfg.out_hidden_size;

    const px = try alloc.alloc(f64, n_p * pk);
    defer alloc.free(px);
    for (px_f16, px) |b, *o| o.* = util.common.f16BitsToF64(b);

    const patch_w = try readDevF64(alloc, vis.device, vis.arena.buf, vis.patch_w, H * pk);
    defer alloc.free(patch_w);
    const patch_b = try readDevF64(alloc, vis.device, vis.arena.buf, vis.patch_b, H);
    defer alloc.free(patch_b);
    const pos_e = try readDevF64(alloc, vis.device, vis.arena.buf, vis.pos_embed, S * S * H);
    defer alloc.free(pos_e);

    const h_state = try alloc.alloc(f64, n_p * H);
    defer alloc.free(h_state);
    oracleLinear(px, patch_w, patch_b, h_state, n_p, H, pk, .none, null);

    // Bilinear align_corners=true pos_embed in merge-block order
    for (0..n_p) |t| {
        const yx = oracleYX(t, grid_w, merge);
        const fy: f64 = if (grid_h > 1) @as(f64, @floatFromInt(yx.y)) * @as(f64, @floatFromInt(S - 1)) / @as(f64, @floatFromInt(grid_h - 1)) else 0.0;
        const fx: f64 = if (grid_w > 1) @as(f64, @floatFromInt(yx.x)) * @as(f64, @floatFromInt(S - 1)) / @as(f64, @floatFromInt(grid_w - 1)) else 0.0;
        const y0: usize = @intFromFloat(fy);
        const x0: usize = @intFromFloat(fx);
        const y1: usize = if (y0 + 1 < S) y0 + 1 else S - 1;
        const x1: usize = if (x0 + 1 < S) x0 + 1 else S - 1;
        const dy = fy - @as(f64, @floatFromInt(y0));
        const dx = fx - @as(f64, @floatFromInt(x0));
        const w00 = (1.0 - dy) * (1.0 - dx);
        const w01 = (1.0 - dy) * dx;
        const w10 = dy * (1.0 - dx);
        const w11 = dy * dx;
        for (0..H) |c| {
            h_state[t * H + c] += w00 * pos_e[(y0 * S + x0) * H + c] +
                w01 * pos_e[(y0 * S + x1) * H + c] +
                w10 * pos_e[(y1 * S + x0) * H + c] +
                w11 * pos_e[(y1 * S + x1) * H + c];
        }
    }

    const norm_b = try alloc.alloc(f64, n_p * H);
    defer alloc.free(norm_b);
    const qkv_b = try alloc.alloc(f64, n_p * 3 * H);
    defer alloc.free(qkv_b);
    const attn_b = try alloc.alloc(f64, n_p * H);
    defer alloc.free(attn_b);
    const mlp_b = try alloc.alloc(f64, n_p * mlp_d);
    defer alloc.free(mlp_b);
    const scores = try alloc.alloc(f64, n_p);
    defer alloc.free(scores);

    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
    const half = hd / 2;
    const qtr = half / 2;

    for (vis.blocks) |blk| {
        const ln1_w = try readDevF64(alloc, vis.device, vis.arena.buf, blk.ln1_w, H);
        defer alloc.free(ln1_w);
        const ln1_bias = try readDevF64(alloc, vis.device, vis.arena.buf, blk.ln1_b, H);
        defer alloc.free(ln1_bias);
        const qkv_w = try readDevF64(alloc, vis.device, vis.arena.buf, blk.qkv_w, 3 * H * H);
        defer alloc.free(qkv_w);
        const qkv_bias = try readDevF64(alloc, vis.device, vis.arena.buf, blk.qkv_b, 3 * H);
        defer alloc.free(qkv_bias);
        const proj_w = try readDevF64(alloc, vis.device, vis.arena.buf, blk.proj_w, H * H);
        defer alloc.free(proj_w);
        const proj_bias = try readDevF64(alloc, vis.device, vis.arena.buf, blk.proj_b, H);
        defer alloc.free(proj_bias);
        const ln2_w = try readDevF64(alloc, vis.device, vis.arena.buf, blk.ln2_w, H);
        defer alloc.free(ln2_w);
        const ln2_bias = try readDevF64(alloc, vis.device, vis.arena.buf, blk.ln2_b, H);
        defer alloc.free(ln2_bias);
        const fc1_w = try readDevF64(alloc, vis.device, vis.arena.buf, blk.fc1_w, mlp_d * H);
        defer alloc.free(fc1_w);
        const fc1_bias = try readDevF64(alloc, vis.device, vis.arena.buf, blk.fc1_b, mlp_d);
        defer alloc.free(fc1_bias);
        const fc2_w = try readDevF64(alloc, vis.device, vis.arena.buf, blk.fc2_w, H * mlp_d);
        defer alloc.free(fc2_w);
        const fc2_bias = try readDevF64(alloc, vis.device, vis.arena.buf, blk.fc2_b, H);
        defer alloc.free(fc2_bias);

        oracleLayerNorm(h_state, ln1_w, ln1_bias, norm_b, n_p, H, cfg.layer_norm_eps);
        oracleLinear(norm_b, qkv_w, qkv_bias, qkv_b, n_p, 3 * H, H, .none, null);

        for (0..n_p) |t| {
            const yx = oracleYX(t, grid_w, merge);
            for (0..2) |qk| {
                for (0..n_h) |hh| {
                    const p = qkv_b[((t * 3 + qk) * n_h + hh) * hd ..][0..hd];
                    for (0..half) |d| {
                        const pos_f: f64 = @floatFromInt(if (d < qtr) yx.y else yx.x);
                        const k_idx: f64 = @floatFromInt(if (d < qtr) d else d - qtr);
                        const inv_freq = 1.0 / std.math.pow(f64, cfg.rope_theta, (2.0 * k_idx) / @as(f64, @floatFromInt(half)));
                        const ang = pos_f * inv_freq;
                        const cs = @cos(ang);
                        const sn = @sin(ang);
                        const v0 = p[d];
                        const v1 = p[d + half];
                        p[d] = v0 * cs - v1 * sn;
                        p[d + half] = v1 * cs + v0 * sn;
                    }
                }
            }
        }

        for (0..n_p) |qi| {
            for (0..n_h) |hh| {
                const q_ptr = qkv_b[((qi * 3 + 0) * n_h + hh) * hd ..][0..hd];
                var mx: f64 = -std.math.inf(f64);
                for (0..n_p) |ki| {
                    const k_ptr = qkv_b[((ki * 3 + 1) * n_h + hh) * hd ..][0..hd];
                    var dot: f64 = 0.0;
                    for (0..hd) |d| dot += q_ptr[d] * k_ptr[d];
                    scores[ki] = dot * scale;
                    if (scores[ki] > mx) mx = scores[ki];
                }
                var sum_e: f64 = 0.0;
                for (0..n_p) |ki| {
                    scores[ki] = @exp(scores[ki] - mx);
                    sum_e += scores[ki];
                }
                const out_ptr = attn_b[(qi * n_h + hh) * hd ..][0..hd];
                @memset(out_ptr, 0.0);
                for (0..n_p) |ki| {
                    const wt = scores[ki] / sum_e;
                    const v_ptr = qkv_b[((ki * 3 + 2) * n_h + hh) * hd ..][0..hd];
                    for (0..hd) |d| out_ptr[d] += wt * v_ptr[d];
                }
            }
        }
        oracleLinear(attn_b, proj_w, proj_bias, h_state, n_p, H, H, .add_resid, h_state);

        oracleLayerNorm(h_state, ln2_w, ln2_bias, norm_b, n_p, H, cfg.layer_norm_eps);
        oracleLinear(norm_b, fc1_w, fc1_bias, mlp_b, n_p, mlp_d, H, .gelu_tanh, null);
        oracleLinear(mlp_b, fc2_w, fc2_bias, h_state, n_p, H, mlp_d, .add_resid, h_state);
    }

    const mln_w = try readDevF64(alloc, vis.device, vis.arena.buf, vis.merger_ln_w, H);
    defer alloc.free(mln_w);
    const mln_b = try readDevF64(alloc, vis.device, vis.arena.buf, vis.merger_ln_b, H);
    defer alloc.free(mln_b);
    const mfc1_w = try readDevF64(alloc, vis.device, vis.arena.buf, vis.merger_fc1_w, m_in * m_in);
    defer alloc.free(mfc1_w);
    const mfc1_b = try readDevF64(alloc, vis.device, vis.arena.buf, vis.merger_fc1_b, m_in);
    defer alloc.free(mfc1_b);
    const mfc2_w = try readDevF64(alloc, vis.device, vis.arena.buf, vis.merger_fc2_w, od * m_in);
    defer alloc.free(mfc2_w);
    const mfc2_b = try readDevF64(alloc, vis.device, vis.arena.buf, vis.merger_fc2_b, od);
    defer alloc.free(mfc2_b);

    oracleLayerNorm(h_state, mln_w, mln_b, norm_b, n_p, H, cfg.layer_norm_eps);
    const m_mid = try alloc.alloc(f64, n_merged * m_in);
    defer alloc.free(m_mid);
    oracleLinear(norm_b, mfc1_w, mfc1_b, m_mid, n_merged, m_in, m_in, .gelu_exact, null);
    const m_out = try alloc.alloc(f64, n_merged * od);
    oracleLinear(m_mid, mfc2_w, mfc2_b, m_out, n_merged, od, m_in, .none, null);
    return m_out;
}

fn testSyntheticOracle(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const cfg = Qwen4VisionConfig{
        .hidden_size = 144,
        .depth = 2,
        .num_heads = 2,
        .head_dim = 72,
        .intermediate_size = 4304,
        .out_hidden_size = 256,
        .patch_size = 16,
        .temporal_patch_size = 2,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16,
        .layer_norm_eps = 1.0e-6,
        .rope_theta = 10000.0,
    };
    const grid_h: u32 = 4;
    const grid_w: u32 = 4;
    const n_p: u32 = grid_h * grid_w;
    var vis = try Qwen4Vision.initSynthetic(allocator, io, device, 0, mem_kind, q, sig, hsaco_dir, cfg, n_p);
    defer vis.deinit();

    const px_host = try allocator.alloc(u16, n_p * cfg.patchK());
    defer allocator.free(px_host);
    for (px_host, 0..) |*dst, i| {
        dst.* = util.common.f64ToF16Bits(@sin(@as(f64, @floatFromInt(i % 1021)) * 0.023) * 0.5);
    }
    try device.copyH2D(vis.arena.buf, @intCast(vis.px - vis.arena.buf.va), std.mem.sliceAsBytes(px_host));
    _ = try vis.encodePatchesAsync(null, grid_h, grid_w, .{});
    try device.submitBarrier(q, &.{}, sig);
    try device.waitSignal(q, sig, 30_000_000_000);

    const n_merged: usize = n_p / 4;
    const got = try readDevF16(allocator, device, vis.arena.buf, vis.out_emb, n_merged * cfg.out_hidden_size);
    defer allocator.free(got);
    const ref64 = try runOracleViT(allocator, &vis, px_host, grid_h, grid_w);
    defer allocator.free(ref64);

    const stats = util.common.compareF16VsF64(got, ref64);
    const cos = cosineF16VsF64(got, ref64);
    try out.print("[qwen4-vision-synth] K=4304 hd=72 grid=4x4: cos={d:.6} rel_l2={e:.3} max_abs={e:.3}\n", .{ cos, stats.rel_l2, stats.max_abs });
    if (!(cos > 0.999) or !(stats.rel_l2 < 1.5e-2)) return error.VerificationFailed;
    try out.print("[PASS] qwen4_vision_synthetic_oracle\n", .{});
}

fn testVcnVsRgb(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    if (topo.num_gpus == 0 or topo.gpus[0].drm_render_minor == 0) {
        try out.print("[SKIP] qwen4_vision_vcn (no GPU DRM render node on this backend)\n", .{});
        return;
    }
    var vctx = vcn.VcnContext.openForRenderMinor(allocator, topo.gpus[0].drm_render_minor) catch |err| {
        try out.print("[SKIP] qwen4_vision_vcn (VCN open unavailable: {s})\n", .{@errorName(err)});
        return;
    };
    defer vctx.deinit();
    if (!vctx.probe.hasHardwareJpeg()) {
        try out.print("[SKIP] qwen4_vision_vcn (device lacks hardware JPEG decode)\n", .{});
        return;
    }

    var pool = try vcn_pool_mod.VcnVisionPool.init(device, 0);
    defer pool.deinit(&vctx, q);

    const cfg = Qwen4VisionConfig{
        .hidden_size = 144,
        .depth = 1,
        .num_heads = 2,
        .head_dim = 72,
        .intermediate_size = 256,
        .out_hidden_size = 128,
        .patch_size = 16,
        .temporal_patch_size = 2,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16,
    };
    var vis = try Qwen4Vision.initSynthetic(allocator, io, device, 0, mem_kind, q, sig, hsaco_dir, cfg, 1024);
    defer vis.deinit();

    const jpg = try vcn.generateTestJpeg420(allocator, 128, 96, 1);
    defer allocator.free(jpg);
    const grid = try cfg.smartResize(128, 96);
    const n_merged: usize = cfg.imageTokenCount(128, 96);

    const job = try pool.submitJpeg(&vctx, q, 0, jpg);
    const frame = try pool.finishJpeg(&vctx, job);
    const va_vcn = try vis.encodeImage(.{ .nv12_va = .{
        .y = frame.y_va,
        .uv = frame.uv_va,
        .y_pitch = frame.y_pitch,
        .uv_pitch = frame.uv_pitch,
        .is_gray = frame.is_gray,
    } }, frame.width, frame.height, grid);
    try pool.markSlotGpuBusy(q, 0);
    const emb_vcn = try readDevF16(allocator, device, vis.arena.buf, va_vcn, n_merged * cfg.out_hidden_size);
    defer allocator.free(emb_vcn);

    var dec = try mm.decodeBaselineJpegRgb(allocator, jpg);
    defer dec.deinit();
    const va_rgb = try vis.encodeImage(.{ .rgb_u8 = dec.rgb }, dec.width, dec.height, grid);
    const emb_rgb = try readDevF16(allocator, device, vis.arena.buf, va_rgb, n_merged * cfg.out_hidden_size);
    defer allocator.free(emb_rgb);

    const cos = cosineF16VsF16(emb_vcn, emb_rgb);
    try out.print("[qwen4-vision-vcn] 128x96 JPEG DMA-BUF vs RGB: tokens={d} cos={d:.5}\n", .{ n_merged, cos });
    if (!(cos > 0.99)) return error.VerificationFailed;
    try out.print("[PASS] qwen4_vision_vcn\n", .{});
}

const MmLoopbackCtx = struct {
    port: u16,
    served_model_name: []const u8,
    jpg_b64: []const u8,
    stop_flag: *std.atomic.Value(bool),
    err_flag: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
};

fn mmLoopbackClientFn(ctx: *MmLoopbackCtx) void {
    defer ctx.stop_flag.store(true, .release);
    const alloc = std.heap.page_allocator;
    const body = std.fmt.allocPrint(
        alloc,
        "{{\"model\":\"{s}\",\"stream\":true,\"max_tokens\":4,\"temperature\":0,\"messages\":[{{\"role\":\"user\",\"content\":[{{\"type\":\"image_url\",\"image_url\":{{\"url\":\"data:image/jpeg;base64,{s}\"}}}},{{\"type\":\"text\",\"text\":\"Describe\"}}]}}]}}",
        .{ ctx.served_model_name, ctx.jpg_b64 },
    ) catch {
        ctx.err_flag.store(1, .release);
        return;
    };
    defer alloc.free(body);
    const req = std.fmt.allocPrint(
        alloc,
        "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {d}\r\nConnection: close\r\n\r\n{s}",
        .{ body.len, body },
    ) catch {
        ctx.err_flag.store(2, .release);
        return;
    };
    defer alloc.free(req);
    e2e.loopbackTcpExchange(alloc, ctx.port, req, "data: [DONE]") catch {
        ctx.err_flag.store(3, .release);
        return;
    };
    e2e.loopbackTcpExchange(alloc, ctx.port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", "hix2_http_errors_total{code=\"500\"} 0") catch {
        ctx.err_flag.store(4, .release);
        return;
    };
}

fn testMultimodalServeLoopback(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_qwen4_vis");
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

    try pack_qwen4_test.writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, out);

    var eng = try Qwen4Engine.initFromPack(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, .{
        .max_seq_len = 256,
        .max_chunk = 128,
        .max_active_seqs = 2,
        .served_model_name = "qwen4-vision-synth",
        .ple_storage = .ram,
    });
    defer eng.deinit();

    try eng.attachSyntheticVision(io, hsaco_dir, mem_kind, .{
        .hidden_size = 144,
        .depth = 1,
        .num_heads = 2,
        .head_dim = 72,
        .intermediate_size = 256,
        .out_hidden_size = eng.w.mc.hidden_size,
        .patch_size = 16,
        .temporal_patch_size = 2,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16,
    }, 1024);
    if (topo.num_gpus > 0 and topo.gpus[0].drm_render_minor != 0) {
        eng.attachVcn(topo.gpus[0].drm_render_minor) catch {};
    }
    if (!eng.modelInfo().supports_vision) return error.VerificationFailed;

    const jpg = try vcn.generateTestJpeg420(allocator, 128, 96, 1);
    defer allocator.free(jpg);
    const enc = std.base64.standard.Encoder;
    const jpg_b64 = try allocator.alloc(u8, enc.calcSize(jpg.len));
    defer allocator.free(jpg_b64);
    _ = enc.encode(jpg_b64, jpg);

    const minfo = eng.modelInfo();
    var srv = try io_uring_http.IoUringHttpServer.initWithConfig(allocator, .{ 127, 0, 0, 1 }, 0, eng.backend(), null, .{
        .served_model_name = "qwen4-vision-synth",
        .chat_template = .chatml,
        .image_token_id = minfo.image_token_id,
    });
    var srv_freed = false;
    errdefer if (!srv_freed) srv.deinit();

    var stop_flag = std.atomic.Value(bool).init(false);
    var ctx = MmLoopbackCtx{
        .port = srv.bound_port,
        .served_model_name = "qwen4-vision-synth",
        .jpg_b64 = jpg_b64,
        .stop_flag = &stop_flag,
    };
    const thr = try std.Thread.spawn(.{}, mmLoopbackClientFn, .{&ctx});
    const run_res = srv.run(&stop_flag);
    stop_flag.store(true, .release);
    srv.deinit();
    srv_freed = true;
    thr.join();
    try run_res;
    if (ctx.err_flag.load(.acquire) != 0) return error.VerificationFailed;
    try out.print("[PASS] qwen4_vision_multimodal_http_sse (has_vcn={})\n", .{minfo.has_vcn});
}

const GoldenObserverCtx = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    base: hal.GpuBuf,
    golden_dir: []const u8,
    io: std.Io,
    cfg: Qwen4VisionConfig,
    out: *std.Io.Writer,
    failed: bool = false,
};

fn compareStage(c: *GoldenObserverCtx, name: []const u8, va: u64, n_rows: u32, width: u32) !void {
    var pb: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&pb, "{s}/{s}.npy", .{ c.golden_dir, name });
    const ref = try golden.readNpy(f32, c.allocator, c.io, path);
    defer c.allocator.free(ref);
    const want_len: usize = @as(usize, n_rows) * width;
    if (ref.len != want_len) return error.BadGoldenShape;

    const got = try readDevF16(c.allocator, c.device, c.base, va, want_len);
    defer c.allocator.free(got);
    const ref64 = try c.allocator.alloc(f64, want_len);
    defer c.allocator.free(ref64);
    for (ref, ref64) |v, *o| o.* = v;

    const stats = util.common.compareF16VsF64(got, ref64);
    const cos = cosineF16VsF64(got, ref64);
    try c.out.print("  [golden] {s}: cos={d:.6} rel_l2={e:.3} max_abs={e:.3}\n", .{ name, cos, stats.rel_l2, stats.max_abs });
    if (!(cos > 0.999) or !(stats.rel_l2 < 1.5e-2)) {
        c.failed = true;
    }
}

fn onAfterPatchEmbed(ctx: ?*anyopaque, h_va: u64, n_patches: u32) anyerror!void {
    const c: *GoldenObserverCtx = @ptrCast(@alignCast(ctx.?));
    try compareStage(c, "after_patch_embed", h_va, n_patches, c.cfg.hidden_size);
}

fn onAfterBlock0(ctx: ?*anyopaque, h_va: u64, n_patches: u32) anyerror!void {
    const c: *GoldenObserverCtx = @ptrCast(@alignCast(ctx.?));
    try compareStage(c, "after_block0", h_va, n_patches, c.cfg.hidden_size);
}

fn onAfterBlocks(ctx: ?*anyopaque, h_va: u64, n_patches: u32) anyerror!void {
    const c: *GoldenObserverCtx = @ptrCast(@alignCast(ctx.?));
    try compareStage(c, "after_blocks", h_va, n_patches, c.cfg.hidden_size);
}

fn onAfterMerger(ctx: ?*anyopaque, out_va: u64, n_merged: u32) anyerror!void {
    const c: *GoldenObserverCtx = @ptrCast(@alignCast(ctx.?));
    try compareStage(c, "after_merger", out_va, n_merged, c.cfg.out_hidden_size);
}

fn testHfGolden(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    golden_dir: []const u8,
    model_dir: []const u8,
    out: anytype,
) !void {
    var pb: [512]u8 = undefined;
    const cfg_bytes = try util.common.readFileMalloc(allocator, try std.fmt.bufPrint(&pb, "{s}/config.json", .{model_dir}), 16 * 1024 * 1024);
    defer allocator.free(cfg_bytes);
    const mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    const vcfg = Qwen4VisionConfig.fromModelConfig(mc);

    var sdir = try st_dir.SafetensorsDir.open(allocator, model_dir);
    defer sdir.deinit();

    const pix = try golden.readNpy(f32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/pixel_values.npy", .{golden_dir}));
    defer allocator.free(pix);
    const grid_thw = try golden.readNpy(i64, allocator, io, try std.fmt.bufPrint(&pb, "{s}/grid_thw.npy", .{golden_dir}));
    defer allocator.free(grid_thw);
    const gh: u32 = @intCast(grid_thw[1]);
    const gw: u32 = @intCast(grid_thw[2]);
    const n_p = gh * gw;
    if (pix.len != @as(usize, n_p) * vcfg.patchK()) return error.BadGoldenShape;

    var vis = try Qwen4Vision.initFromSafetensors(allocator, io, device, 0, mem_kind, q, sig, hsaco_dir, &sdir, vcfg, @max(n_p, 1024));
    defer vis.deinit();

    const px16 = try allocator.alloc(u16, pix.len);
    defer allocator.free(px16);
    for (pix, px16) |v, *o| o.* = util.common.f32ToF16Bits(v);
    try device.copyH2D(vis.arena.buf, @intCast(vis.px - vis.arena.buf.va), std.mem.sliceAsBytes(px16));

    var obs_ctx = GoldenObserverCtx{
        .allocator = allocator,
        .device = device,
        .base = vis.arena.buf,
        .golden_dir = golden_dir,
        .io = io,
        .cfg = vcfg,
        .out = out,
    };
    _ = try vis.encodePatchesAsync(null, gh, gw, .{
        .ctx = &obs_ctx,
        .after_patch_embed = onAfterPatchEmbed,
        .after_block0 = onAfterBlock0,
        .after_blocks = onAfterBlocks,
        .after_merger = onAfterMerger,
    });
    if (obs_ctx.failed) return error.VerificationFailed;

    // Verify M-RoPE positions & rope_delta bit-for-bit against HF
    const tok_i32 = try golden.readNpy(i32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/mrope_token_ids.npy", .{golden_dir}));
    defer allocator.free(tok_i32);
    const toks = try allocator.alloc(u32, tok_i32.len);
    defer allocator.free(toks);
    for (tok_i32, toks) |v, *o| o.* = @intCast(v);
    const want_mrope = try golden.readNpy(i32, allocator, io, try std.fmt.bufPrint(&pb, "{s}/mrope_pos.npy", .{golden_dir}));
    defer allocator.free(want_mrope);
    const delta_txt = try util.common.readFileMalloc(allocator, try std.fmt.bufPrint(&pb, "{s}/rope_delta.txt", .{golden_dir}), 64);
    defer allocator.free(delta_txt);
    const want_delta = try std.fmt.parseInt(i32, std.mem.trim(u8, delta_txt, " \t\r\n"), 10);

    var mplan = try vision_mod.buildMropePositions(allocator, toks, mc.image_token_id orelse 248_056, &.{.{
        .grid_h_merged = gh / vcfg.spatial_merge_size,
        .grid_w_merged = gw / vcfg.spatial_merge_size,
    }});
    defer mplan.deinit();
    if (mplan.rope_delta != want_delta or mplan.pos_triples.len != want_mrope.len) return error.VerificationFailed;
    for (mplan.pos_triples, want_mrope) |a, b| {
        if (a != @as(u32, @intCast(b))) return error.VerificationFailed;
    }

    // Compare end-to-end image.ppm (RGB) and image.jpg (VCN when available) against after_merger golden
    const ppm = try util.common.readFileMalloc(allocator, try std.fmt.bufPrint(&pb, "{s}/image.ppm", .{golden_dir}), 64 * 1024 * 1024);
    defer allocator.free(ppm);
    var ppm_img = try mm.decodeImageBytes(allocator, ppm);
    defer ppm_img.deinit();
    const rsz = try vcfg.smartResize(ppm_img.width, ppm_img.height);
    const va_ppm = try vis.encodeImage(.{ .rgb_u8 = ppm_img.rgb }, ppm_img.width, ppm_img.height, rsz);
    try compareStage(&obs_ctx, "after_merger", va_ppm, (gh / 2) * (gw / 2), vcfg.out_hidden_size);
    if (obs_ctx.failed) return error.VerificationFailed;

    if (topo.num_gpus > 0 and topo.gpus[0].drm_render_minor != 0) {
        if (vcn.VcnContext.openForRenderMinor(allocator, topo.gpus[0].drm_render_minor)) |vctx_val| {
            var vctx = vctx_val;
            defer vctx.deinit();
            if (vctx.probe.hasHardwareJpeg()) {
                var pool = try vcn_pool_mod.VcnVisionPool.init(device, 0);
                defer pool.deinit(&vctx, q);
                const jpg = try util.common.readFileMalloc(allocator, try std.fmt.bufPrint(&pb, "{s}/image.jpg", .{golden_dir}), 64 * 1024 * 1024);
                defer allocator.free(jpg);
                const job = try pool.submitJpeg(&vctx, q, 0, jpg);
                const frame = try pool.finishJpeg(&vctx, job);
                const va_jpg = try vis.encodeImage(.{ .nv12_va = .{
                    .y = frame.y_va,
                    .uv = frame.uv_va,
                    .y_pitch = frame.y_pitch,
                    .uv_pitch = frame.uv_pitch,
                    .is_gray = frame.is_gray,
                } }, frame.width, frame.height, rsz);
                try pool.markSlotGpuBusy(q, 0);
                const n_m: usize = (gh / vcfg.spatial_merge_size) * (gw / vcfg.spatial_merge_size);
                const emb_vcn = try readDevF16(allocator, device, vis.arena.buf, va_jpg, n_m * vcfg.out_hidden_size);
                defer allocator.free(emb_vcn);
                var jpg_cpu = try mm.decodeBaselineJpegRgb(allocator, jpg);
                defer jpg_cpu.deinit();
                const va_jpg_cpu = try vis.encodeImage(.{ .rgb_u8 = jpg_cpu.rgb }, jpg_cpu.width, jpg_cpu.height, rsz);
                const emb_jpg_cpu = try readDevF16(allocator, device, vis.arena.buf, va_jpg_cpu, n_m * vcfg.out_hidden_size);
                defer allocator.free(emb_jpg_cpu);
                const cos_jpg = cosineF16VsF16(emb_vcn, emb_jpg_cpu);
                try out.print("  [golden] image.jpg VCN vs CPU JPEG RGB: cos={d:.6}\n", .{cos_jpg});
                if (!(cos_jpg > 0.99)) return error.VerificationFailed;
            }
        } else |_| {}
    }

    try out.print("[PASS] qwen4_vision_hf_golden (grid={d}x{d} depth={d} out={d} delta={d})\n", .{ gh, gw, vcfg.depth, vcfg.out_hidden_size, mplan.rope_delta });
}

pub fn runTestQwen4Vision(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    hsaco_dir: []const u8,
    topo: hal.TopologyInfo,
    mem_kind: hal.MemKind,
    golden_dir_opt: ?[]const u8,
    model_dir_opt: ?[]const u8,
    out: anytype,
) !void {
    try testSyntheticOracle(allocator, io, device, q, sig, hsaco_dir, mem_kind, out);
    try testVcnVsRgb(allocator, io, device, q, sig, hsaco_dir, topo, mem_kind, out);
    if (topo.backend == .cpu or topo.num_gpus == 0) {
        try out.print("[SKIP] qwen4_vision_multimodal_http_sse (Qwen4 text engine requires GPU HAL)\n", .{});
    } else {
        try testMultimodalServeLoopback(allocator, io, device, q, sig, hsaco_dir, topo, mem_kind, out);
    }
    if (golden_dir_opt != null and model_dir_opt != null) {
        try testHfGolden(allocator, io, device, q, sig, hsaco_dir, topo, mem_kind, golden_dir_opt.?, model_dir_opt.?, out);
    }
    try out.flush();
}
