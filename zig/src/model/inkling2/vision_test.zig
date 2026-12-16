const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const vcn = @import("../../hal/vcn.zig");
const ArenaMod = @import("../../mem/arena.zig");
const mm = @import("../../server/multimodal_decode.zig");
const vision = @import("vision.zig");

const VisionKernels = vision.VisionKernels;
const VisionConfig = vision.VisionConfig;
const VisionPlan = vision.VisionPlan;
const VisionModel = vision.VisionModel;
const VcnVisionPool = vision.VcnVisionPool;

fn roundBf16F64(x_in: f32) f64 {
    var u: u32 = @bitCast(x_in);
    u +%= 0x7fff +% ((u >> 16) & 1);
    const f: f32 = @bitCast(u & 0xffff_0000);
    return @floatCast(f);
}

fn evalLayerNormF64(row: []const f64, w: []const f32, b: []const f32, eps: f64, out: []f64) void {
    var sum: f64 = 0.0;
    for (row) |v| sum += v;
    const mean = sum / @as(f64, @floatFromInt(row.len));
    var var_sum: f64 = 0.0;
    for (row) |v| {
        const d = v - mean;
        var_sum += d * d;
    }
    const rstd = 1.0 / @sqrt(var_sum / @as(f64, @floatFromInt(row.len)) + eps);
    for (0..row.len) |i| {
        out[i] = (row[i] - mean) * rstd * @as(f64, w[i]) + @as(f64, b[i]);
    }
}

fn evalGemmF64(a: []const f64, w_f16: []const u16, bias: ?[]const f32, m_rows: usize, n_cols: usize, k_cols: usize, out: []f64) void {
    for (0..m_rows) |r| {
        for (0..n_cols) |c| {
            var acc: f64 = if (bias) |b| b[c] else 0.0;
            for (0..k_cols) |k| {
                const wv: f64 = @floatCast(@as(f16, @bitCast(w_f16[c * k_cols + k])));
                acc += a[r * k_cols + k] * wv;
            }
            out[r * n_cols + c] = acc;
        }
    }
}

fn geluF64(x: f64) f64 {
    return 0.5 * x * (1.0 + std.math.tanh(@sqrt(2.0 / std.math.pi) * (x + 0.044715 * x * x * x)));
}

fn erfApproxF64(x_in: f64) f64 {
    // Abramowitz & Stegun 7.1.26 (< 1.5e-7 max error)
    const sign: f64 = if (x_in < 0) -1.0 else 1.0;
    const x = @abs(x_in);
    const t = 1.0 / (1.0 + 0.3275911 * x);
    const poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    return sign * (1.0 - poly * @exp(-x * x));
}

fn geluErfF64(x: f64) f64 {
    _ = geluF64(0.0);
    return 0.5 * x * (1.0 + erfApproxF64(x * 0.70710678118654752440));
}

pub fn evalVisionCpuF64(
    allocator: std.mem.Allocator,
    vm: *const VisionModel,
    pixels_f16: []const u16,
    plan: *const VisionPlan,
    out_f16: []u16,
) !void {
    const d: usize = vm.cfg.dim;
    const m: usize = vm.cfg.mlp_dim;
    const pr: usize = vm.cfg.proj_dim;
    const od: usize = vm.cfg.out_dim;
    const g: usize = vm.cfg.pos_grid;
    const p_patches: usize = plan.num_patches;
    const t_tok: usize = plan.num_tokens;
    const c_cells: usize = plan.num_cells;
    const heads = d / abi.HIX2_VIT_HEAD_DIM;

    const mean_tbl = [3]f32{ 0.48145466, 0.4578275, 0.40821073 };
    const std_tbl = [3]f32{ 0.26862954, 0.26130258, 0.27577711 };

    const patches = try allocator.alloc(f64, p_patches * abi.HIX2_VIT_PATCH_K_PAD);
    defer allocator.free(patches);
    @memset(patches, 0.0);

    for (0..p_patches) |row| {
        const cell = row >> 2;
        const sub = row & 3;
        for (0..abi.HIX2_VIT_PATCH_K) |k| {
            const r = k / 60;
            const kk = k - r * 60;
            const py = (sub >> 1) * 20 + r;
            const px_base = (sub & 1) * 20;
            const px = px_base + kk / 3;
            const ch = kk % 3;
            const raw: f32 = @floatCast(@as(f16, @bitCast(pixels_f16[(cell * 40 + py) * 120 + px * 3 + ch])));
            const val: f64 = if (vm.cfg.pixel_norm == abi.HIX2_VIT_PIXEL_EXACT)
                @as(f64, @as(f16, @floatCast((2.0 * raw - 255.0) / 255.0)))
            else blk: {
                const clip = roundBf16F64((raw / 255.0 - mean_tbl[ch]) / std_tbl[ch]);
                const pe = @as(f32, @floatCast(2.0 * (clip * @as(f64, std_tbl[ch]) + @as(f64, mean_tbl[ch])) - 1.0));
                break :blk roundBf16F64(pe);
            };
            patches[row * abi.HIX2_VIT_PATCH_K_PAD + k] = val;
        }
    }

    const emb = try allocator.alloc(f64, p_patches * d);
    defer allocator.free(emb);
    evalGemmF64(patches, vm.patch_w_host, null, p_patches, d, abi.HIX2_VIT_PATCH_K_PAD, emb);

    const h = try allocator.alloc(f64, t_tok * d);
    defer allocator.free(h);
    const tmp_row = try allocator.alloc(f64, d);
    defer allocator.free(tmp_row);

    for (plan.meta) |meta_img| {
        const rows: usize = @intCast(meta_img[0]);
        const cols: usize = @intCast(meta_img[1]);
        const tok0: usize = @intCast(meta_img[2]);
        const patch0: usize = @intCast(meta_img[3]);
        const l_img = 4 * rows * cols + 1;
        for (0..l_img) |j| {
            if (j == 0) {
                for (0..d) |c| tmp_row[c] = vm.cls_host[c];
            } else {
                const jp = j - 1;
                const cell = jp >> 2;
                const sub = jp & 3;
                const py = 2 * (cell / cols) + (sub >> 1);
                const px = 2 * (cell % cols) + (sub & 1);
                const sy = @max((@as(f64, @floatFromInt(py)) + 0.5) * (@as(f64, @floatFromInt(g)) / @as(f64, @floatFromInt(2 * rows))) - 0.5, 0.0);
                const sx = @max((@as(f64, @floatFromInt(px)) + 0.5) * (@as(f64, @floatFromInt(g)) / @as(f64, @floatFromInt(2 * cols))) - 0.5, 0.0);
                const y0 = @min(@as(usize, @intFromFloat(@floor(sy))), g - 1);
                const x0 = @min(@as(usize, @intFromFloat(@floor(sx))), g - 1);
                const y1 = @min(y0 + 1, g - 1);
                const x1 = @min(x0 + 1, g - 1);
                const ly = sy - @as(f64, @floatFromInt(y0));
                const lx = sx - @as(f64, @floatFromInt(x0));
                const hy = 1.0 - ly;
                const hx = 1.0 - lx;
                for (0..d) |c| {
                    const p00 = vm.pos_emb_host[(y0 * g + x0) * d + c];
                    const p01 = vm.pos_emb_host[(y0 * g + x1) * d + c];
                    const p10 = vm.pos_emb_host[(y1 * g + x0) * d + c];
                    const p11 = vm.pos_emb_host[(y1 * g + x1) * d + c];
                    tmp_row[c] = emb[(patch0 + jp) * d + c] + (hy * (hx * p00 + lx * p01) + ly * (hx * p10 + lx * p11));
                }
            }
            evalLayerNormF64(tmp_row, vm.ln_pre_w_host, vm.ln_pre_b_host, vm.cfg.eps, h[(tok0 + j) * d ..][0..d]);
        }
    }

    const a = try allocator.alloc(f64, t_tok * d);
    defer allocator.free(a);
    const qkv = try allocator.alloc(f64, t_tok * @max(m, 3 * d));
    defer allocator.free(qkv);
    const attn_tmp = try allocator.alloc(f64, t_tok * d);
    defer allocator.free(attn_tmp);
    const cos_tbl = try allocator.alloc(f64, t_tok * 32);
    defer allocator.free(cos_tbl);
    const sin_tbl = try allocator.alloc(f64, t_tok * 32);
    defer allocator.free(sin_tbl);

    for (plan.meta) |meta_img| {
        const rows: usize = @intCast(meta_img[0]);
        const cols: usize = @intCast(meta_img[1]);
        const tok0: usize = @intCast(meta_img[2]);
        const l_img = 4 * rows * cols + 1;
        for (0..l_img) |j| {
            var yv: f64 = 0.0;
            var xv: f64 = 0.0;
            if (j > 0) {
                const jp = j - 1;
                const cell = jp >> 2;
                const sub = jp & 3;
                yv = @floatFromInt(2 * (cell / cols) + (sub >> 1) + 1);
                xv = @floatFromInt(2 * (cell % cols) + (sub & 1) + 1);
            }
            for (0..32) |p| {
                const ang = (if (p < 16) xv else yv) * @as(f64, vm.inv_freq_host[p & 15]);
                cos_tbl[(tok0 + j) * 32 + p] = @cos(ang);
                sin_tbl[(tok0 + j) * 32 + p] = @sin(ang);
            }
        }
    }

    for (vm.layers_host) |lh| {
        for (0..t_tok) |t| {
            evalLayerNormF64(h[t * d ..][0..d], lh.ln1_w, lh.ln1_b, vm.cfg.eps, a[t * d ..][0..d]);
        }
        evalGemmF64(a, lh.qkv_w, lh.qkv_b, t_tok, 3 * d, d, qkv);
        // Apply axial RoPE
        for (0..t_tok) |t| {
            for (0..heads) |hd| {
                for (0..32) |p| {
                    const c = cos_tbl[t * 32 + p];
                    const s = sin_tbl[t * 32 + p];
                    const q_off = t * 3 * d + hd * 64 + 2 * p;
                    const k_off = t * 3 * d + d + hd * 64 + 2 * p;
                    const qe = qkv[q_off];
                    const qo = qkv[q_off + 1];
                    const ke = qkv[k_off];
                    const ko = qkv[k_off + 1];
                    qkv[q_off] = qe * c - qo * s;
                    qkv[q_off + 1] = qo * c + qe * s;
                    qkv[k_off] = ke * c - ko * s;
                    qkv[k_off + 1] = ko * c + ke * s;
                }
            }
        }
        // Bidirectional image-wise attention
        for (plan.meta) |meta_img| {
            const rows: usize = @intCast(meta_img[0]);
            const cols: usize = @intCast(meta_img[1]);
            const tok0: usize = @intCast(meta_img[2]);
            const l_img = 4 * rows * cols + 1;
            const scores = try allocator.alloc(f64, l_img);
            defer allocator.free(scores);

            for (0..heads) |hd| {
                for (0..l_img) |qi| {
                    var mx: f64 = -std.math.inf(f64);
                    for (0..l_img) |ki| {
                        var dot: f64 = 0.0;
                        for (0..64) |e| {
                            dot += qkv[(tok0 + qi) * 3 * d + hd * 64 + e] * qkv[(tok0 + ki) * 3 * d + d + hd * 64 + e];
                        }
                        scores[ki] = dot * 0.125;
                        if (scores[ki] > mx) mx = scores[ki];
                    }
                    var denom: f64 = 0.0;
                    for (0..l_img) |ki| {
                        scores[ki] = @exp(scores[ki] - mx);
                        denom += scores[ki];
                    }
                    for (0..64) |e| {
                        var acc: f64 = 0.0;
                        for (0..l_img) |ki| {
                            acc += scores[ki] * qkv[(tok0 + ki) * 3 * d + 2 * d + hd * 64 + e];
                        }
                        a[(tok0 + qi) * d + hd * 64 + e] = acc / denom;
                    }
                }
            }
        }
        evalGemmF64(a, lh.o_w, lh.o_b, t_tok, d, d, attn_tmp);
        for (0..t_tok) |t| {
            for (0..d) |c| h[t * d + c] += @as(f64, lh.ls1_gamma[c]) * attn_tmp[t * d + c];
        }

        for (0..t_tok) |t| {
            evalLayerNormF64(h[t * d ..][0..d], lh.ln2_w, lh.ln2_b, vm.cfg.eps, a[t * d ..][0..d]);
        }
        evalGemmF64(a, lh.fc_w, lh.fc_b, t_tok, m, d, qkv);
        for (0..(t_tok * m)) |i| qkv[i] = geluErfF64(qkv[i]);
        evalGemmF64(qkv[0 .. t_tok * m], lh.proj_w, lh.proj_b, t_tok, d, m, attn_tmp);
        for (0..t_tok) |t| {
            for (0..d) |c| h[t * d + c] += @as(f64, lh.ls2_gamma[c]) * attn_tmp[t * d + c];
        }
    }

    const pooled = try allocator.alloc(f64, p_patches * d);
    defer allocator.free(pooled);
    var p_idx: usize = 0;
    for (plan.meta) |meta_img| {
        const rows: usize = @intCast(meta_img[0]);
        const cols: usize = @intCast(meta_img[1]);
        const tok0: usize = @intCast(meta_img[2]);
        const l_img = 4 * rows * cols + 1;
        for (1..l_img) |j| {
            @memcpy(pooled[p_idx * d ..][0..d], h[(tok0 + j) * d ..][0..d]);
            p_idx += 1;
        }
    }

    const z = try allocator.alloc(f64, c_cells * pr);
    defer allocator.free(z);
    evalGemmF64(pooled, vm.proj_in_w_host, null, c_cells, pr, 4 * d, z);
    for (z) |*v| v.* = geluErfF64(v.*);

    const final_f64 = try allocator.alloc(f64, c_cells * od);
    defer allocator.free(final_f64);
    evalGemmF64(z, vm.proj_out_w_host, null, c_cells, od, pr, final_f64);
    for (0..(c_cells * od)) |i| {
        out_f16[i] = util.common.f64ToF16Bits(final_f64[i]);
    }
}

fn fillSyntheticCells(cells_f16: []u16, num_cells: usize) void {
    const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
    for (0..num_cells) |c| {
        for (0..cell_elems) |e| {
            const raw: i32 = if (e > cell_elems - 60 and (c & 1) == 1) -1 else @intCast((c * 37 + e * 13) % 256);
            cells_f16[c * cell_elems + e] = @bitCast(@as(f16, @floatFromInt(raw)));
        }
    }
}

pub fn runVisionSuite(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q0: hal.QueueHandle,
    topo: hal.TopologyInfo,
    vk: VisionKernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    // Gate V0: Zero-ROCm DRM /dev/dri/renderD* VCN 3.0 / 4.0 Probe
    var vctx = try vcn.VcnContext.openForRenderMinor(allocator, topo.gpus[0].drm_render_minor);
    defer vctx.deinit();
    if (topo.gpus[0].drm_render_minor != 0 and !vctx.hasHardwareJpeg()) {
        try out.print("FAIL vcn_drm_probe (/dev/dri/renderD{d}): expected hardware VCN JPEG, got vcn_dec={d}.{d} vcn_jpeg={d}.{d} ctx_id={d}\n", .{
            topo.gpus[0].drm_render_minor,
            vctx.probe.vcn_dec_major,
            vctx.probe.vcn_dec_minor,
            vctx.probe.vcn_jpeg_major,
            vctx.probe.vcn_jpeg_minor,
            vctx.ctx_id,
        });
        return error.VerificationFailed;
    }
    try out.print("[PASS] vcn_drm_probe (/dev/dri/renderD{d}): vcn_dec={d}.{d} rings=0x{x} vcn_enc={d}.{d} rings=0x{x} unified={} vcn_jpeg={d}.{d} rings=0x{x} ip_count={d}\n", .{
        vctx.probe.drm_render_minor,
        vctx.probe.vcn_dec_major,
        vctx.probe.vcn_dec_minor,
        vctx.probe.vcn_dec_rings,
        vctx.probe.vcn_enc_major,
        vctx.probe.vcn_enc_minor,
        vctx.probe.vcn_enc_rings,
        vctx.probe.isUnifiedQueue(),
        vctx.probe.vcn_jpeg_major,
        vctx.probe.vcn_jpeg_minor,
        vctx.probe.vcn_jpeg_rings,
        vctx.probe.vcn_jpeg_ip_count,
    });

    // Dedicated Async MEC Queue 1 for concurrent ViT execution
    const q1 = try device.createQueue(0, .normal);
    defer device.destroyQueue(q1);
    var vit_sig = try device.allocSignal(0);
    defer device.freeSignal(0, vit_sig);
    var q0_sig = try device.allocSignal(0);
    defer device.freeSignal(0, q0_sig);

    // Gate V1: CPU FP64 Parity for both clip_bf16 and exact pixel norms (2 images, 2 layers)
    {
        const grids = [_][2]u32{ .{ 2, 2 }, .{ 1, 3 } };
        var plan = try VisionPlan.build(allocator, &grids);
        defer plan.deinit();

        const cells_f16 = try allocator.alloc(u16, plan.num_cells * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3);
        defer allocator.free(cells_f16);
        fillSyntheticCells(cells_f16, plan.num_cells);

        for ([_]struct { name: []const u8, norm: u32 }{
            .{ .name = "clip_bf16", .norm = abi.HIX2_VIT_PIXEL_CLIP_BF16 },
            .{ .name = "exact", .norm = abi.HIX2_VIT_PIXEL_EXACT },
        }) |mode_case| {
            const vcfg = VisionConfig{
                .dim = 128,
                .mlp_dim = 256,
                .proj_dim = 256,
                .out_dim = 256,
                .num_layers = 2,
                .pixel_norm = mode_case.norm,
            };
            var vm = try VisionModel.initSynthetic(allocator, device, mem_kind, vcfg, plan.num_cells, 2);
            defer vm.deinit();

            try vm.encodeAsync(q1, vk, cells_f16, &plan, &vit_sig);
            try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
            try device.waitSignal(q0, &q0_sig, 10_000_000_000);

            const got = try allocator.alloc(u16, plan.num_cells * vcfg.out_dim);
            defer allocator.free(got);
            try vm.downloadSliceAt(std.mem.sliceAsBytes(got), vm.out_va);

            const ref = try allocator.alloc(u16, plan.num_cells * vcfg.out_dim);
            defer allocator.free(ref);
            try evalVisionCpuF64(allocator, &vm, cells_f16, &plan, ref);

            const st = util.common.compareF16(got, ref);
            const ok = st.rel_l2 <= 5.0e-3;
            try out.print("[{s}] vision_cpu_parity ({s}, 2-img 2-layer q1->q0): rel_l2={e:.3} max_abs={e:.3}\n", .{
                if (ok) "PASS" else "FAIL", mode_case.name, st.rel_l2, st.max_abs,
            });
            if (!ok) return error.VerificationFailed;
        }
    }

    // Gate V2: Full 23-block Inkling-2-Mini ViT (1024w, 4096 mlp/proj, 2304 out) + inject_embeds
    {
        const grids = [_][2]u32{.{ 16, 16 }}; // 256 cells -> 1025 ViT tokens (640x640 image)
        var plan = try VisionPlan.build(allocator, &grids);
        defer plan.deinit();

        const cells_f16 = try allocator.alloc(u16, plan.num_cells * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3);
        defer allocator.free(cells_f16);
        fillSyntheticCells(cells_f16, plan.num_cells);

        const full_cfg = VisionConfig{};
        var vm = try VisionModel.initSynthetic(allocator, device, mem_kind, full_cfg, plan.num_cells, 1);
        defer vm.deinit();

        // Warmup + Queue 1 device-only & E2E benchmark + Queue 0 barrier + O(1) inject_embeds
        try vm.encodeAsync(q1, vk, cells_f16, &plan, &vit_sig);
        try device.waitSignal(q1, &vit_sig, 10_000_000_000);

        var e2e_ns: [5]i64 = undefined;
        var dev_ns: [5]i64 = undefined;
        for (0..5) |it| {
            var ts0: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ts0);
            try vm.encodeAsync(q1, vk, cells_f16, &plan, &vit_sig);
            try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
            try device.waitSignal(q0, &q0_sig, 10_000_000_000);
            var ts1: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ts1);
            e2e_ns[it] = @intCast((@as(i128, ts1.sec) * 1_000_000_000 + ts1.nsec) - (@as(i128, ts0.sec) * 1_000_000_000 + ts0.nsec));

            var ds0: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ds0);
            try vm.encodeDeviceAsync(q1, vk, &plan, &vit_sig);
            try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
            try device.waitSignal(q0, &q0_sig, 10_000_000_000);
            var ds1: linux.timespec = undefined;
            _ = linux.clock_gettime(.MONOTONIC, &ds1);
            dev_ns[it] = @intCast((@as(i128, ds1.sec) * 1_000_000_000 + ds1.nsec) - (@as(i128, ds0.sec) * 1_000_000_000 + ds0.nsec));
        }
        std.mem.sort(i64, &e2e_ns, {}, std.sort.asc(i64));
        std.mem.sort(i64, &dev_ns, {}, std.sort.asc(i64));
        const e2e_p50_ms = @as(f64, @floatFromInt(e2e_ns[2])) / 1.0e6;
        const dev_p50_ms = @as(f64, @floatFromInt(dev_ns[2])) / 1.0e6;

        // Verify O(1) vectorized hix2_vit_inject_embeds replaces image token slots cleanly
        const seq_len: u32 = plan.num_cells + 8;
        const vis_pos = try allocator.alloc(u32, plan.num_cells);
        defer allocator.free(vis_pos);
        for (0..plan.num_cells) |i| vis_pos[i] = @intCast(4 + i);
        const text_emb = try allocator.alloc(u16, seq_len * full_cfg.out_dim);
        defer allocator.free(text_emb);
        @memset(text_emb, @bitCast(@as(f16, 1.0)));

        const pos_sl = try vm.arena.allocUpload(device, std.mem.sliceAsBytes(vis_pos), 128);
        const text_sl = try vm.arena.allocUpload(device, std.mem.sliceAsBytes(text_emb), 128);

        const inj_args = abi.Hix2VitInjectArgs{
            .vis_pos_va = pos_sl.va,
            .text_emb_va = text_sl.va,
            .vis_emb_va = vm.out_va,
            .num_vis_tokens = plan.num_cells,
            .hidden_dim = full_cfg.out_dim,
            .seq_len = seq_len,
            .dst_is_f32 = 0,
        };
        try device.submitKernel(q0, vk.inject_embeds, .{ plan.num_cells, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), &q0_sig);
        try device.waitSignal(q0, &q0_sig, 10_000_000_000);

        const vis_out = try allocator.alloc(u16, plan.num_cells * full_cfg.out_dim);
        defer allocator.free(vis_out);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(vis_out), vm.out_va);

        const inj_out = try allocator.alloc(u16, seq_len * full_cfg.out_dim);
        defer allocator.free(inj_out);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(inj_out), text_sl.va);

        const slice_vis = inj_out[4 * full_cfg.out_dim ..][0 .. plan.num_cells * full_cfg.out_dim];
        if (!std.mem.eql(u16, slice_vis, vis_out)) return error.VerificationFailed;
        if (inj_out[0] != @as(u16, @bitCast(@as(f16, 1.0)))) return error.VerificationFailed;

        try out.print("[PASS] vision_vit_23L (cells=16x16 tok=1025 q1->q0_barrier + inject_embeds): dev_p50={d:.2} ms e2e_p50={d:.2} ms parity=exact\n", .{ dev_p50_ms, e2e_p50_ms });
    }

    // Gate V3: Wave32 RGB->Cells bit-exact parity + Zero-Copy VCN JPEG -> PRIME dma-buf -> KFD VA -> nv12_to_cells -> ViT
    if (vk.rgb_to_cells != null) {
        const w: u32 = 53;
        const h: u32 = 47;
        const rows: u32 = (h + 39) / 40;
        const cols: u32 = (w + 39) / 40;
        const rgb = try allocator.alloc(u8, @as(usize, w) * h * 3);
        defer allocator.free(rgb);
        for (rgb, 0..) |*dst, i| dst.* = @intCast((i * 73 + 19) % 256);

        var vm = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
            .dim = 128,
            .mlp_dim = 256,
            .proj_dim = 256,
            .out_dim = 256,
            .num_layers = 2,
        }, rows * cols, 1);
        defer vm.deinit();

        const stage = try device.allocMem(0, rgb.len, .host_pinned);
        defer device.freeMem(stage);
        try device.copyH2D(stage, 0, rgb);

        try vm.packRgbToCellsAsync(q1, vk, stage.va, w, h, w, 0, rows, cols, &vit_sig);
        try device.waitSignal(q1, &vit_sig, 5_000_000_000);

        const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
        const gpu_cells = try allocator.alloc(u16, @as(usize, rows * cols) * cell_elems);
        defer allocator.free(gpu_cells);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(gpu_cells), vm.cells_va);

        const cpu_cells = try allocator.alloc(u16, @as(usize, rows * cols) * cell_elems);
        defer allocator.free(cpu_cells);
        const neg_one_f16: u16 = @bitCast(@as(f16, -1.0));
        @memset(cpu_cells, neg_one_f16);
        for (0..h) |py| {
            const cr = py / abi.HIX2_VIT_CELL;
            const ly = py % abi.HIX2_VIT_CELL;
            for (0..w) |px| {
                const cc = px / abi.HIX2_VIT_CELL;
                const lx = px % abi.HIX2_VIT_CELL;
                const dst = (((cr * cols + cc) * abi.HIX2_VIT_CELL + ly) * abi.HIX2_VIT_CELL + lx) * 3;
                const src = (py * w + px) * 3;
                cpu_cells[dst + 0] = @bitCast(@as(f16, @floatFromInt(rgb[src + 0])));
                cpu_cells[dst + 1] = @bitCast(@as(f16, @floatFromInt(rgb[src + 1])));
                cpu_cells[dst + 2] = @bitCast(@as(f16, @floatFromInt(rgb[src + 2])));
            }
        }
        if (!std.mem.eql(u16, gpu_cells, cpu_cells)) return error.VerificationFailed;
        try out.print("[PASS] vision_rgb_to_cells_gpu ({d}x{d} -> {d} cells, -1.0f16 OOB pad): parity=bit_exact\n", .{ w, h, rows * cols });
    }

    if (vctx.hasHardwareJpeg() and vk.nv12_to_cells != null) {
        var dbuf = try vctx.decodeJpegToDmabuf(&vcn.TEST_JPEG_64X64);
        defer dbuf.deinit(&vctx);

        const kfd_buf = try device.importDmabuf(0, dbuf.dmabuf_fd, dbuf.bo_size);
        defer device.freeMem(kfd_buf);

        const rows: u32 = (dbuf.height + 39) / 40;
        const cols: u32 = (dbuf.width + 39) / 40;
        var plan = try VisionPlan.build(allocator, &.{.{ rows, cols }});
        defer plan.deinit();

        var vm = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
            .dim = 128,
            .mlp_dim = 256,
            .proj_dim = 256,
            .out_dim = 256,
            .num_layers = 2,
        }, plan.num_cells, 1);
        defer vm.deinit();

        try vm.uploadPlanTables(&plan);
        try vm.packNv12ToCellsAsync(
            q1,
            vk,
            kfd_buf.va,
            kfd_buf.va + dbuf.uv_offset,
            dbuf.width,
            dbuf.height,
            dbuf.y_pitch,
            dbuf.uv_pitch,
            dbuf.is_gray,
            0,
            rows,
            cols,
            null,
        );
        try vm.encodeDeviceAsync(q1, vk, &plan, &vit_sig);
        try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
        try device.waitSignal(q0, &q0_sig, 5_000_000_000);

        const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
        const cells = try allocator.alloc(u16, @as(usize, plan.num_cells) * cell_elems);
        defer allocator.free(cells);
        try vm.downloadSliceAt(std.mem.sliceAsBytes(cells), vm.cells_va);

        const readPx = struct {
            fn f(cs: []const u16, px: usize, py: usize, col_count: usize) [3]f32 {
                const cr = py / abi.HIX2_VIT_CELL;
                const cc = px / abi.HIX2_VIT_CELL;
                const ly = py % abi.HIX2_VIT_CELL;
                const lx = px % abi.HIX2_VIT_CELL;
                const base = (((cr * col_count + cc) * abi.HIX2_VIT_CELL + ly) * abi.HIX2_VIT_CELL + lx) * 3;
                return .{
                    @floatCast(@as(f16, @bitCast(cs[base + 0]))),
                    @floatCast(@as(f16, @bitCast(cs[base + 1]))),
                    @floatCast(@as(f16, @bitCast(cs[base + 2]))),
                };
            }
        }.f;

        const q_tl = readPx(cells, 8, 8, cols); // Red (255, 0, 0)
        const q_tr = readPx(cells, 48, 8, cols); // Green (0, 255, 0)
        const q_bl = readPx(cells, 8, 48, cols); // Blue (0, 0, 255)
        const q_br = readPx(cells, 48, 48, cols); // White (255, 255, 255)
        const q_oob = readPx(cells, 64, 0, cols); // OOB pad (-1, -1, -1)

        const ok = (q_tl[0] > 235 and q_tl[1] < 20 and q_tl[2] < 20) and
            (q_tr[0] < 20 and q_tr[1] > 235 and q_tr[2] < 20) and
            (q_bl[0] < 20 and q_bl[1] < 20 and q_bl[2] > 235) and
            (q_br[0] > 235 and q_br[1] > 235 and q_br[2] > 235) and
            (q_oob[0] == -1.0 and q_oob[1] == -1.0 and q_oob[2] == -1.0);
        if (!ok) {
            try out.print("FAIL vcn_jpeg_dmabuf_vit: tl={any} tr={any} bl={any} br={any} oob={any}\n", .{ q_tl, q_tr, q_bl, q_br, q_oob });
            return error.VerificationFailed;
        }
        try out.print("[PASS] vcn_jpeg_dmabuf_vit (64x64 4:2:0 VCN{d}.{d} -> PRIME dmabuf fd={d} -> KFD VA=0x{x} -> nv12_to_cells -> ViT q1->q0): quadrants=exact oob_pad=-1.0\n", .{
            vctx.probe.vcn_jpeg_major, vctx.probe.vcn_jpeg_minor, dbuf.dmabuf_fd, kfd_buf.va,
        });
    }

    // Gate V4: VCN Pooled Double-Buffered Parity & Head-to-Head VCN vs CPU Vision Ingest Benchmarks
    if (vctx.hasHardwareJpeg() and vk.nv12_to_cells != null and vk.rgb_to_cells != null) {
        const Timer = struct {
            const nowNs = util.common.nowNs;
            fn sortP50Ms(ns: *[5]i64) f64 {
                std.mem.sort(i64, ns, {}, std.sort.asc(i64));
                return @as(f64, @floatFromInt(ns[2])) / 1.0e6;
            }
        };
        const readPxF = struct {
            fn f(cs: []const u16, px: usize, py: usize, col_count: usize) [3]f32 {
                const cr = py / abi.HIX2_VIT_CELL;
                const cc = px / abi.HIX2_VIT_CELL;
                const ly = py % abi.HIX2_VIT_CELL;
                const lx = px % abi.HIX2_VIT_CELL;
                const base = (((cr * col_count + cc) * abi.HIX2_VIT_CELL + ly) * abi.HIX2_VIT_CELL + lx) * 3;
                return .{
                    @floatCast(@as(f16, @bitCast(cs[base + 0]))),
                    @floatCast(@as(f16, @bitCast(cs[base + 1]))),
                    @floatCast(@as(f16, @bitCast(cs[base + 2]))),
                };
            }
            fn matches(px: [3]f32, exp: [3]u8) bool {
                for (0..3) |c| {
                    if (exp[c] > 128) {
                        if (!(px[c] > 235.0)) return false;
                    } else {
                        if (!(px[c] < 20.0)) return false;
                    }
                }
                return true;
            }
        };

        // Gate V4a: 4-frame slot-reuse cache coherency across 2 double-buffered VCN+KFD slots (624x624 -> 16x16 cells + OOB pad)
        {
            const w: u32 = 624;
            const h: u32 = 624;
            const rows: u32 = (h + 39) / 40;
            const cols: u32 = (w + 39) / 40;
            const cells_per_f: usize = rows * cols;
            var jpegs: [4][]u8 = undefined;
            var imgs: [4]mm.DecodedImage = undefined;
            var grids: [4][2]u32 = undefined;
            for (0..4) |f| {
                jpegs[f] = try vcn.generateTestJpeg420(allocator, w, h, @intCast(f));
                imgs[f] = .{ .allocator = allocator, .width = w, .height = h, .rgb = &.{}, .jpeg_bytes = jpegs[f] };
                grids[f] = .{ rows, cols };
            }
            defer for (0..4) |f| allocator.free(jpegs[f]);

            var vm_a = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 64,
                .mlp_dim = 128,
                .proj_dim = 128,
                .out_dim = 128,
                .num_layers = 1,
            }, @intCast(cells_per_f * 4), 4);
            defer vm_a.deinit();

            var pool_a = try VcnVisionPool.init(device, 0);
            defer pool_a.deinit(&vctx, q1);

            const n_dec = try pool_a.ingestImagesAsync(&vctx, &vm_a, q1, vk, &imgs, &grids);
            try pool_a.waitPending(q1);
            if (n_dec != 4) return error.VerificationFailed;

            const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
            const all_cells = try allocator.alloc(u16, cells_per_f * 4 * cell_elems);
            defer allocator.free(all_cells);
            try vm_a.downloadSliceAt(std.mem.sliceAsBytes(all_cells), vm_a.cells_va);

            for (0..4) |f| {
                const fc = all_cells[f * cells_per_f * cell_elems ..][0 .. cells_per_f * cell_elems];
                const v_idx: u8 = @intCast(f);
                const tl = readPxF.f(fc, 8, 8, cols);
                const tr = readPxF.f(fc, w - 8, 8, cols);
                const bl = readPxF.f(fc, 8, h - 8, cols);
                const br = readPxF.f(fc, w - 8, h - 8, cols);
                const oob = readPxF.f(fc, w, 0, cols);
                const e_tl = vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, false, false)].rgb;
                const e_tr = vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, true, false)].rgb;
                const e_bl = vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, false, true)].rgb;
                const e_br = vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, true, true)].rgb;
                if (!readPxF.matches(tl, e_tl) or !readPxF.matches(tr, e_tr) or !readPxF.matches(bl, e_bl) or !readPxF.matches(br, e_br) or
                    oob[0] != -1.0 or oob[1] != -1.0 or oob[2] != -1.0)
                {
                    try out.print("FAIL vcn_pool_slot_reuse_4f frame={d}: tl={any} tr={any} bl={any} br={any} oob={any}\n", .{ f, tl, tr, bl, br, oob });
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] vcn_pool_slot_reuse_4f (4x624x624 variants=0..3 across 2 VCN+KFD slots): quadrants=exact oob_pad=-1.0\n", .{});
        }

        // Gate V4b: Head-to-head VCN vs CPU ingest benchmarks (640x640, 1080p, 16x640x640 MJPEG, 8x1080p MJPEG) + 23L E2E
        {
            const jpg_640 = try vcn.generateTestJpeg420(allocator, 640, 640, 0);
            defer allocator.free(jpg_640);
            const rgb_640 = try vcn.generateTestRgbQuadrants(allocator, 640, 640, 0);
            defer allocator.free(rgb_640);
            const png_640 = try mm.encodeStoredRgbPng(allocator, rgb_640, 640, 640);
            defer allocator.free(png_640);

            const jpg_1080 = try vcn.generateTestJpeg420(allocator, 1920, 1080, 1);
            defer allocator.free(jpg_1080);
            const rgb_1080 = try vcn.generateTestRgbQuadrants(allocator, 1920, 1080, 1);
            defer allocator.free(rgb_1080);
            const png_1080 = try mm.encodeStoredRgbPng(allocator, rgb_1080, 1920, 1080);
            defer allocator.free(png_1080);

            // Concatenated MJPEG streams (16 frames @ 640x640, 8 frames @ 1920x1080)
            var mjpeg_640_list = std.ArrayList(u8).empty;
            defer mjpeg_640_list.deinit(allocator);
            for (0..16) |k| {
                const jf = try vcn.generateTestJpeg420(allocator, 640, 640, @intCast(k & 3));
                defer allocator.free(jf);
                try mjpeg_640_list.appendSlice(allocator, jf);
            }
            const mjpeg_640_16f = mjpeg_640_list.items;

            var mjpeg_1080_list = std.ArrayList(u8).empty;
            defer mjpeg_1080_list.deinit(allocator);
            for (0..8) |k| {
                const jf = try vcn.generateTestJpeg420(allocator, 1920, 1080, @intCast(k & 3));
                defer allocator.free(jf);
                try mjpeg_1080_list.appendSlice(allocator, jf);
            }
            const mjpeg_1080_8f = mjpeg_1080_list.items;

            var vm_b = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 64,
                .mlp_dim = 128,
                .proj_dim = 128,
                .out_dim = 128,
                .num_layers = 1,
            }, 10368, 16);
            defer vm_b.deinit();

            var pool_b = try VcnVisionPool.init(device, 0);
            defer pool_b.deinit(&vctx, q1);

            const RunCase = struct {
                fn cpuPngMulti(
                    alloc: std.mem.Allocator,
                    dev: hal.DeviceHAL,
                    queue: hal.QueueHandle,
                    sig: *hal.Signal,
                    vm: *const VisionModel,
                    kernels: VisionKernels,
                    png_bytes: []const u8,
                    frames: usize,
                    rows: u32,
                    cols: u32,
                ) !f64 {
                    var times: [5]i64 = undefined;
                    for (0..6) |it| {
                        const t0 = Timer.nowNs();
                        var cb: u32 = 0;
                        for (0..frames) |_| {
                            var img = try mm.decodeImageBytes(alloc, png_bytes);
                            defer img.deinit();
                            const st = try dev.allocMem(0, img.rgb.len, .host_pinned);
                            defer dev.freeMem(st);
                            try dev.copyH2D(st, 0, img.rgb);
                            try vm.packRgbToCellsAsync(queue, kernels, st.va, img.width, img.height, img.width, cb, rows, cols, sig);
                            try dev.waitSignal(queue, sig, 5_000_000_000);
                            cb += rows * cols;
                        }
                        const t1 = Timer.nowNs();
                        if (it > 0) times[it - 1] = @intCast(t1 - t0);
                    }
                    return Timer.sortP50Ms(&times);
                }

                fn cpuRgbPoolMulti(
                    pool: *VcnVisionPool,
                    queue: hal.QueueHandle,
                    vm: *const VisionModel,
                    kernels: VisionKernels,
                    rgb_bytes: []u8,
                    w: u32,
                    h: u32,
                    frames: usize,
                    rows: u32,
                    cols: u32,
                    alloc: std.mem.Allocator,
                ) !f64 {
                    var imgs: [16]mm.DecodedImage = undefined;
                    var grids: [16][2]u32 = undefined;
                    for (0..frames) |f| {
                        imgs[f] = .{ .allocator = alloc, .width = w, .height = h, .rgb = rgb_bytes };
                        grids[f] = .{ rows, cols };
                    }
                    var times: [5]i64 = undefined;
                    for (0..6) |it| {
                        const t0 = Timer.nowNs();
                        _ = try pool.ingestImagesAsync(null, vm, queue, kernels, imgs[0..frames], grids[0..frames]);
                        try pool.waitPending(queue);
                        const t1 = Timer.nowNs();
                        if (it > 0) times[it - 1] = @intCast(t1 - t0);
                    }
                    return Timer.sortP50Ms(&times);
                }

                fn vcnUnpoolMulti(
                    alloc: std.mem.Allocator,
                    vc: *vcn.VcnContext,
                    dev: hal.DeviceHAL,
                    queue: hal.QueueHandle,
                    sig: *hal.Signal,
                    vm: *const VisionModel,
                    kernels: VisionKernels,
                    stream_or_jpg: []const u8,
                    is_mjpeg: bool,
                    frames_expected: usize,
                    rows: u32,
                    cols: u32,
                ) !f64 {
                    var times: [5]i64 = undefined;
                    for (0..6) |it| {
                        const t0 = Timer.nowNs();
                        if (is_mjpeg) {
                            const frms = try vcn.splitMjpegFrames(alloc, stream_or_jpg, frames_expected);
                            defer alloc.free(frms);
                            var cb: u32 = 0;
                            for (frms) |jb| {
                                var db = try vc.decodeJpegToDmabuf(jb);
                                defer db.deinit(vc);
                                const kb = try dev.importDmabuf(0, db.dmabuf_fd, db.bo_size);
                                defer dev.freeMem(kb);
                                try vm.packNv12ToCellsAsync(queue, kernels, kb.va, kb.va + db.uv_offset, db.width, db.height, db.y_pitch, db.uv_pitch, db.is_gray, cb, rows, cols, sig);
                                try dev.waitSignal(queue, sig, 5_000_000_000);
                                cb += rows * cols;
                            }
                        } else {
                            var db = try vc.decodeJpegToDmabuf(stream_or_jpg);
                            defer db.deinit(vc);
                            const kb = try dev.importDmabuf(0, db.dmabuf_fd, db.bo_size);
                            defer dev.freeMem(kb);
                            try vm.packNv12ToCellsAsync(queue, kernels, kb.va, kb.va + db.uv_offset, db.width, db.height, db.y_pitch, db.uv_pitch, db.is_gray, 0, rows, cols, sig);
                            try dev.waitSignal(queue, sig, 5_000_000_000);
                        }
                        const t1 = Timer.nowNs();
                        if (it > 0) times[it - 1] = @intCast(t1 - t0);
                    }
                    return Timer.sortP50Ms(&times);
                }

                fn vcnPoolMulti(
                    alloc: std.mem.Allocator,
                    vc: *vcn.VcnContext,
                    pool: *VcnVisionPool,
                    queue: hal.QueueHandle,
                    vm: *const VisionModel,
                    kernels: VisionKernels,
                    stream_or_jpg: []const u8,
                    is_mjpeg: bool,
                    frames_expected: usize,
                ) !f64 {
                    var times: [5]i64 = undefined;
                    for (0..6) |it| {
                        const t0 = Timer.nowNs();
                        if (is_mjpeg) {
                            const frms = try vcn.splitMjpegFrames(alloc, stream_or_jpg, frames_expected);
                            defer alloc.free(frms);
                            var imgs: [16]mm.DecodedImage = undefined;
                            var grids: [16][2]u32 = undefined;
                            for (frms, 0..) |jb, idx| {
                                const ji = try vcn.parseJpegHeader(jb);
                                imgs[idx] = .{ .allocator = alloc, .width = ji.width, .height = ji.height, .rgb = &.{}, .jpeg_bytes = @constCast(jb) };
                                grids[idx] = .{ (ji.height + 39) / 40, (ji.width + 39) / 40 };
                            }
                            _ = try pool.ingestImagesAsync(vc, vm, queue, kernels, imgs[0..frms.len], grids[0..frms.len]);
                            try pool.waitPending(queue);
                        } else {
                            const ji = try vcn.parseJpegHeader(stream_or_jpg);
                            const img = mm.DecodedImage{ .allocator = alloc, .width = ji.width, .height = ji.height, .rgb = &.{}, .jpeg_bytes = @constCast(stream_or_jpg) };
                            _ = try pool.ingestImagesAsync(vc, vm, queue, kernels, &.{img}, &.{.{ (ji.height + 39) / 40, (ji.width + 39) / 40 }});
                            try pool.waitPending(queue);
                        }
                        const t1 = Timer.nowNs();
                        if (it > 0) times[it - 1] = @intCast(t1 - t0);
                    }
                    return Timer.sortP50Ms(&times);
                }
            };

            const s640_png = try RunCase.cpuPngMulti(allocator, device, q1, &vit_sig, &vm_b, vk, png_640, 1, 16, 16);
            const s640_rgb_p = try RunCase.cpuRgbPoolMulti(&pool_b, q1, &vm_b, vk, rgb_640, 640, 640, 1, 16, 16, allocator);
            const s640_vcn_u = try RunCase.vcnUnpoolMulti(allocator, &vctx, device, q1, &vit_sig, &vm_b, vk, jpg_640, false, 1, 16, 16);
            const s640_vcn_p = try RunCase.vcnPoolMulti(allocator, &vctx, &pool_b, q1, &vm_b, vk, jpg_640, false, 1);
            try out.print("[BENCH] vision_ingest_640x640 (256 cells): cpu_png={d:.2} ms cpu_rgb_pool={d:.2} ms vcn_unpool={d:.2} ms vcn_pool={d:.2} ms (vs_png={d:.2}x vs_unpool={d:.2}x)\n", .{
                s640_png, s640_rgb_p, s640_vcn_u, s640_vcn_p, s640_png / s640_vcn_p, s640_vcn_u / s640_vcn_p,
            });

            const s1080_png = try RunCase.cpuPngMulti(allocator, device, q1, &vit_sig, &vm_b, vk, png_1080, 1, 27, 48);
            const s1080_rgb_p = try RunCase.cpuRgbPoolMulti(&pool_b, q1, &vm_b, vk, rgb_1080, 1920, 1080, 1, 27, 48, allocator);
            const s1080_vcn_u = try RunCase.vcnUnpoolMulti(allocator, &vctx, device, q1, &vit_sig, &vm_b, vk, jpg_1080, false, 1, 27, 48);
            const s1080_vcn_p = try RunCase.vcnPoolMulti(allocator, &vctx, &pool_b, q1, &vm_b, vk, jpg_1080, false, 1);
            try out.print("[BENCH] vision_ingest_1080p (1296 cells): cpu_png={d:.2} ms cpu_rgb_pool={d:.2} ms vcn_unpool={d:.2} ms vcn_pool={d:.2} ms (vs_png={d:.2}x vs_unpool={d:.2}x)\n", .{
                s1080_png, s1080_rgb_p, s1080_vcn_u, s1080_vcn_p, s1080_png / s1080_vcn_p, s1080_vcn_u / s1080_vcn_p,
            });

            const m640_png = try RunCase.cpuPngMulti(allocator, device, q1, &vit_sig, &vm_b, vk, png_640, 16, 16, 16);
            const m640_rgb_p = try RunCase.cpuRgbPoolMulti(&pool_b, q1, &vm_b, vk, rgb_640, 640, 640, 16, 16, 16, allocator);
            const m640_vcn_u = try RunCase.vcnUnpoolMulti(allocator, &vctx, device, q1, &vit_sig, &vm_b, vk, mjpeg_640_16f, true, 16, 16, 16);
            const m640_vcn_p = try RunCase.vcnPoolMulti(allocator, &vctx, &pool_b, q1, &vm_b, vk, mjpeg_640_16f, true, 16);
            try out.print("[BENCH] vision_mjpeg_640x640_16f (4096 cells): cpu_png={d:.2} ms cpu_rgb_pool={d:.2} ms vcn_unpool={d:.2} ms vcn_pipe={d:.2} ms (vs_png={d:.2}x vs_unpool={d:.2}x)\n", .{
                m640_png, m640_rgb_p, m640_vcn_u, m640_vcn_p, m640_png / m640_vcn_p, m640_vcn_u / m640_vcn_p,
            });

            const m1080_png = try RunCase.cpuPngMulti(allocator, device, q1, &vit_sig, &vm_b, vk, png_1080, 8, 27, 48);
            const m1080_rgb_p = try RunCase.cpuRgbPoolMulti(&pool_b, q1, &vm_b, vk, rgb_1080, 1920, 1080, 8, 27, 48, allocator);
            const m1080_vcn_u = try RunCase.vcnUnpoolMulti(allocator, &vctx, device, q1, &vit_sig, &vm_b, vk, mjpeg_1080_8f, true, 8, 27, 48);
            const m1080_vcn_p = try RunCase.vcnPoolMulti(allocator, &vctx, &pool_b, q1, &vm_b, vk, mjpeg_1080_8f, true, 8);
            try out.print("[BENCH] vision_mjpeg_1080p_8f (10368 cells): cpu_png={d:.2} ms cpu_rgb_pool={d:.2} ms vcn_unpool={d:.2} ms vcn_pipe={d:.2} ms (vs_png={d:.2}x vs_unpool={d:.2}x)\n", .{
                m1080_png, m1080_rgb_p, m1080_vcn_u, m1080_vcn_p, m1080_png / m1080_vcn_p, m1080_vcn_u / m1080_vcn_p,
            });
        }

        // Full 23-block ViT 640x640 E2E: CPU PNG unpooled vs VCN pooled
        {
            const jpg_640 = try vcn.generateTestJpeg420(allocator, 640, 640, 0);
            defer allocator.free(jpg_640);
            const rgb_640 = try vcn.generateTestRgbQuadrants(allocator, 640, 640, 0);
            defer allocator.free(rgb_640);
            const png_640 = try mm.encodeStoredRgbPng(allocator, rgb_640, 640, 640);
            defer allocator.free(png_640);

            var plan = try VisionPlan.build(allocator, &.{.{ 16, 16 }});
            defer plan.deinit();
            var vm_e2e = try VisionModel.initSynthetic(allocator, device, mem_kind, .{}, plan.num_cells, 1);
            defer vm_e2e.deinit();
            try vm_e2e.uploadPlanTables(&plan);

            var pool_e2e = try VcnVisionPool.init(device, 0);
            defer pool_e2e.deinit(&vctx, q1);

            var png_ns: [5]i64 = undefined;
            for (0..6) |it| {
                const t0 = Timer.nowNs();
                var img = try mm.decodeImageBytes(allocator, png_640);
                defer img.deinit();
                const st = try device.allocMem(0, img.rgb.len, .host_pinned);
                defer device.freeMem(st);
                try device.copyH2D(st, 0, img.rgb);
                try vm_e2e.packRgbToCellsAsync(q1, vk, st.va, img.width, img.height, img.width, 0, 16, 16, null);
                try vm_e2e.encodeDeviceAsync(q1, vk, &plan, &vit_sig);
                try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
                try device.waitSignal(q0, &q0_sig, 10_000_000_000);
                const t1 = Timer.nowNs();
                if (it > 0) png_ns[it - 1] = @intCast(t1 - t0);
            }
            const e2e_png = Timer.sortP50Ms(&png_ns);

            var vcn_ns: [5]i64 = undefined;
            for (0..6) |it| {
                const t0 = Timer.nowNs();
                const ji = try vcn.parseJpegHeader(jpg_640);
                const img = mm.DecodedImage{ .allocator = allocator, .width = ji.width, .height = ji.height, .rgb = &.{}, .jpeg_bytes = jpg_640 };
                _ = try pool_e2e.ingestImagesAsync(&vctx, &vm_e2e, q1, vk, &.{img}, &.{.{ 16, 16 }});
                try vm_e2e.encodeDeviceAsync(q1, vk, &plan, &vit_sig);
                try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
                try device.waitSignal(q0, &q0_sig, 10_000_000_000);
                const t1 = Timer.nowNs();
                if (it > 0) vcn_ns[it - 1] = @intCast(t1 - t0);
            }
            const e2e_vcn = Timer.sortP50Ms(&vcn_ns);
            try out.print("[BENCH] vision_e2e_640x640 (ingest+23L_vit, 1025 tok): cpu_png={d:.2} ms vcn_pool={d:.2} ms (speedup={d:.2}x)\n", .{
                e2e_png, e2e_vcn, e2e_png / e2e_vcn,
            });
        }

        // Gate V5a: 64x64 1-channel baseline grayscale JPEG via VCN hardware decode + is_gray packing
        {
            var dbuf = try vctx.decodeJpegToDmabuf(&vcn.TEST_JPEG_GRAY_64X64);
            defer dbuf.deinit(&vctx);
            if (!dbuf.is_gray or dbuf.uv_offset != 0) {
                try out.print("FAIL vcn_grayscale_64x64: expected is_gray=true uv_offset=0, got is_gray={} uv_offset={d}\n", .{ dbuf.is_gray, dbuf.uv_offset });
                return error.VerificationFailed;
            }
            const kfd_buf = try device.importDmabuf(0, dbuf.dmabuf_fd, dbuf.bo_size);
            defer device.freeMem(kfd_buf);

            var vm_g = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 128,
                .mlp_dim = 256,
                .proj_dim = 256,
                .out_dim = 256,
                .num_layers = 1,
            }, 4, 1);
            defer vm_g.deinit();

            try vm_g.packNv12ToCellsAsync(
                q1,
                vk,
                kfd_buf.va,
                kfd_buf.va + dbuf.uv_offset,
                dbuf.width,
                dbuf.height,
                dbuf.y_pitch,
                dbuf.uv_pitch,
                dbuf.is_gray,
                0,
                2,
                2,
                &vit_sig,
            );
            try device.waitSignal(q1, &vit_sig, 5_000_000_000);

            const cells_g = try allocator.alloc(u16, 4 * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3);
            defer allocator.free(cells_g);
            try vm_g.downloadSliceAt(std.mem.sliceAsBytes(cells_g), vm_g.cells_va);

            const pts = [_][2]usize{ .{ 4, 4 }, .{ 32, 32 }, .{ 60, 60 } };
            for (pts) |pt| {
                const px = readPxF.f(cells_g, pt[0], pt[1], 2);
                if (@abs(px[0] - px[1]) > 0.5 or @abs(px[0] - px[2]) > 0.5 or px[0] < 185.0 or px[0] > 215.0) {
                    try out.print("FAIL vcn_grayscale_64x64 at ({d},{d}): rgb={any}\n", .{ pt[0], pt[1], px });
                    return error.VerificationFailed;
                }
            }
            const oob = readPxF.f(cells_g, 64, 0, 2);
            if (oob[0] != -1.0 or oob[1] != -1.0 or oob[2] != -1.0) {
                try out.print("FAIL vcn_grayscale_64x64 OOB (64,0): {any}\n", .{oob});
                return error.VerificationFailed;
            }
            try out.print("[PASS] vcn_grayscale_64x64 (1-ch SOF0 -> VCN{d}.{d} -> is_gray packNv12ToCells): Y=200±15 oob_pad=-1.0\n", .{
                vctx.probe.vcn_jpeg_major, vctx.probe.vcn_jpeg_minor,
            });
        }

        // Gate V5b: Odd-dimension 4:2:0 JPEG (333x217) via VCN hardware decode + -1.0 OOB padding
        {
            const w: u32 = 333;
            const h: u32 = 217;
            const rows: u32 = (h + 39) / 40;
            const cols: u32 = (w + 39) / 40;
            const jpg_odd = try vcn.generateTestJpeg420(allocator, w, h, 1);
            defer allocator.free(jpg_odd);

            var dbuf = try vctx.decodeJpegToDmabuf(jpg_odd);
            defer dbuf.deinit(&vctx);
            const kfd_buf = try device.importDmabuf(0, dbuf.dmabuf_fd, dbuf.bo_size);
            defer device.freeMem(kfd_buf);

            var vm_odd = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 128,
                .mlp_dim = 256,
                .proj_dim = 256,
                .out_dim = 256,
                .num_layers = 1,
            }, rows * cols, 1);
            defer vm_odd.deinit();

            try vm_odd.packNv12ToCellsAsync(
                q1,
                vk,
                kfd_buf.va,
                kfd_buf.va + dbuf.uv_offset,
                dbuf.width,
                dbuf.height,
                dbuf.y_pitch,
                dbuf.uv_pitch,
                dbuf.is_gray,
                0,
                rows,
                cols,
                &vit_sig,
            );
            try device.waitSignal(q1, &vit_sig, 5_000_000_000);

            const cells_odd = try allocator.alloc(u16, @as(usize, rows) * cols * abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3);
            defer allocator.free(cells_odd);
            try vm_odd.downloadSliceAt(std.mem.sliceAsBytes(cells_odd), vm_odd.cells_va);

            const tl = readPxF.f(cells_odd, 8, 8, cols);
            const tr = readPxF.f(cells_odd, w - 8, 8, cols);
            const bl = readPxF.f(cells_odd, 8, h - 8, cols);
            const br = readPxF.f(cells_odd, w - 8, h - 8, cols);
            const oob_x = readPxF.f(cells_odd, w, 0, cols);
            const oob_y = readPxF.f(cells_odd, 0, h, cols);
            if (!readPxF.matches(tl, vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(1, false, false)].rgb) or
                !readPxF.matches(tr, vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(1, true, false)].rgb) or
                !readPxF.matches(bl, vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(1, false, true)].rgb) or
                !readPxF.matches(br, vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(1, true, true)].rgb) or
                oob_x[0] != -1.0 or oob_x[1] != -1.0 or oob_x[2] != -1.0 or
                oob_y[0] != -1.0 or oob_y[1] != -1.0 or oob_y[2] != -1.0)
            {
                try out.print("FAIL vcn_odd_333x217: tl={any} tr={any} bl={any} br={any} oob_x={any} oob_y={any}\n", .{ tl, tr, bl, br, oob_x, oob_y });
                return error.VerificationFailed;
            }
            try out.print("[PASS] vcn_odd_333x217 (9x6={d} cells via VCN{d}.{d}): quadrants=exact oob_x/y=-1.0\n", .{
                rows * cols, vctx.probe.vcn_jpeg_major, vctx.probe.vcn_jpeg_minor,
            });
        }

        // Gate V5c: EXIF APP1 (embedded FF D8 FF D9) inside 2-frame MJPEG + VcnVisionPool decode
        {
            const f0_raw = try vcn.generateTestJpeg420(allocator, 64, 64, 0);
            defer allocator.free(f0_raw);
            const f1_raw = try vcn.generateTestJpeg420(allocator, 64, 64, 1);
            defer allocator.free(f1_raw);
            const exif_app1 = [_]u8{ 0xFF, 0xE1, 0x00, 0x06, 0xFF, 0xD8, 0xFF, 0xD9 };
            const mjpeg_exif = try std.mem.concat(allocator, u8, &.{
                f0_raw[0..2], &exif_app1, f0_raw[2..], f1_raw,
            });
            defer allocator.free(mjpeg_exif);

            const frames = try vcn.splitMjpegFrames(allocator, mjpeg_exif, 8);
            defer allocator.free(frames);
            if (frames.len != 2) {
                try out.print("FAIL vcn_exif_mjpeg_2f: expected 2 frames, got {d}\n", .{frames.len});
                return error.VerificationFailed;
            }

            var vm_ex = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 128,
                .mlp_dim = 256,
                .proj_dim = 256,
                .out_dim = 256,
                .num_layers = 1,
            }, 8, 2);
            defer vm_ex.deinit();

            var pool_ex = try VcnVisionPool.init(device, 0);
            defer pool_ex.deinit(&vctx, q1);

            const f0_dup = try allocator.dupe(u8, frames[0]);
            defer allocator.free(f0_dup);
            const f1_dup = try allocator.dupe(u8, frames[1]);
            defer allocator.free(f1_dup);
            const imgs_ex = [_]mm.DecodedImage{
                .{ .allocator = allocator, .width = 64, .height = 64, .rgb = &.{}, .jpeg_bytes = f0_dup },
                .{ .allocator = allocator, .width = 64, .height = 64, .rgb = &.{}, .jpeg_bytes = f1_dup },
            };
            const grids_ex = [_][2]u32{ .{ 2, 2 }, .{ 2, 2 } };
            const n_dec = try pool_ex.ingestImagesAsync(&vctx, &vm_ex, q1, vk, &imgs_ex, &grids_ex);
            try pool_ex.waitPending(q1);
            if (n_dec != 2) return error.VerificationFailed;

            const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
            const cells_ex = try allocator.alloc(u16, 8 * cell_elems);
            defer allocator.free(cells_ex);
            try vm_ex.downloadSliceAt(std.mem.sliceAsBytes(cells_ex), vm_ex.cells_va);
            for (0..2) |f| {
                const fc = cells_ex[f * 4 * cell_elems ..][0 .. 4 * cell_elems];
                const v_idx: u8 = @intCast(f);
                const tl = readPxF.f(fc, 8, 8, 2);
                const br = readPxF.f(fc, 56, 56, 2);
                if (!readPxF.matches(tl, vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, false, false)].rgb) or
                    !readPxF.matches(br, vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, true, true)].rgb))
                {
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] vcn_exif_mjpeg_2f (APP1 embedded FF D8/D9 -> 2 frames -> VcnVisionPool): frames=2/2\n", .{});
        }

        // Gate V5e: Multi-ring 8-frame sweep (64x64 JPEG x 8, variants 0..7) across VcnVisionPool
        {
            const n_frames: usize = 8;
            const cells_per_f: usize = 4;
            var jpegs: [n_frames][]u8 = undefined;
            var imgs: [n_frames]mm.DecodedImage = undefined;
            var grids: [n_frames][2]u32 = undefined;
            for (0..n_frames) |f| {
                jpegs[f] = try vcn.generateTestJpeg420(allocator, 64, 64, @intCast(f));
                imgs[f] = .{ .allocator = allocator, .width = 64, .height = 64, .rgb = &.{}, .jpeg_bytes = jpegs[f] };
                grids[f] = .{ 2, 2 };
            }
            defer for (0..n_frames) |f| allocator.free(jpegs[f]);

            var vm_m = try VisionModel.initSynthetic(allocator, device, mem_kind, .{
                .dim = 128,
                .mlp_dim = 256,
                .proj_dim = 256,
                .out_dim = 256,
                .num_layers = 1,
            }, n_frames * cells_per_f, n_frames);
            defer vm_m.deinit();

            var pool_m = try VcnVisionPool.init(device, 0);
            defer pool_m.deinit(&vctx, q1);

            const n_dec = try pool_m.ingestImagesAsync(&vctx, &vm_m, q1, vk, &imgs, &grids);
            try pool_m.waitPending(q1);
            if (n_dec != n_frames) return error.VerificationFailed;

            const cell_elems = abi.HIX2_VIT_CELL * abi.HIX2_VIT_CELL * 3;
            const cells_m = try allocator.alloc(u16, n_frames * cells_per_f * cell_elems);
            defer allocator.free(cells_m);
            try vm_m.downloadSliceAt(std.mem.sliceAsBytes(cells_m), vm_m.cells_va);

            for (0..n_frames) |f| {
                const fc = cells_m[f * cells_per_f * cell_elems ..][0 .. cells_per_f * cell_elems];
                const v_idx: u8 = @intCast(f);
                const tl = readPxF.f(fc, 8, 8, 2);
                const br = readPxF.f(fc, 56, 56, 2);
                const oob = readPxF.f(fc, 64, 0, 2);
                if (!readPxF.matches(tl, vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, false, false)].rgb) or
                    !readPxF.matches(br, vcn.QUADRANT_PALETTE[vcn.quadrantColorIndex(v_idx, true, true)].rgb) or
                    oob[0] != -1.0)
                {
                    return error.VerificationFailed;
                }
            }
            try out.print("[PASS] vcn_multi_ring_8f (8x64x64 variants=0..7 across VCN ring/pool): frames=8/8 oob_pad=-1.0\n", .{});
        }
    }

    // Gate V5d: CPU baseline JPEG fallback (allow_vcn_defer=false) -> packRgbToCellsAsync -> ViT encodeDeviceAsync
    if (vk.rgb_to_cells != null) {
        const jpg_cpu = try vcn.generateTestJpeg420(allocator, 64, 64, 2);
        defer allocator.free(jpg_cpu);

        var img_cpu = try mm.decodeImageBytesOpts(allocator, jpg_cpu, false);
        defer img_cpu.deinit();
        if (img_cpu.jpeg_bytes != null or img_cpu.rgb.len != 64 * 64 * 3) {
            return error.VerificationFailed;
        }

        var plan_cpu = try VisionPlan.build(allocator, &.{.{ 2, 2 }});
        defer plan_cpu.deinit();

        const vcfg_cpu = VisionConfig{
            .dim = 128,
            .mlp_dim = 256,
            .proj_dim = 256,
            .out_dim = 256,
            .num_layers = 1,
        };
        var vm_d = try VisionModel.initSynthetic(allocator, device, mem_kind, vcfg_cpu, plan_cpu.num_cells, 1);
        defer vm_d.deinit();
        try vm_d.uploadPlanTables(&plan_cpu);

        var pool_d = try VcnVisionPool.init(device, 0);
        defer pool_d.deinit(null, q1);

        const n_dec = try pool_d.ingestImagesAsync(null, &vm_d, q1, vk, &.{img_cpu}, &.{.{ 2, 2 }});
        if (n_dec != 0) return error.VerificationFailed;

        try vm_d.encodeDeviceAsync(q1, vk, &plan_cpu, &vit_sig);
        try device.submitBarrier(q0, &.{vit_sig}, &q0_sig);
        try device.waitSignal(q0, &q0_sig, 10_000_000_000);

        const got_cpu = try allocator.alloc(u16, plan_cpu.num_cells * vcfg_cpu.out_dim);
        defer allocator.free(got_cpu);
        try vm_d.downloadSliceAt(std.mem.sliceAsBytes(got_cpu), vm_d.out_va);

        var any_nonzero = false;
        for (got_cpu) |hbits| {
            const v: f32 = @floatCast(@as(f16, @bitCast(hbits)));
            if (!std.math.isFinite(v)) return error.VerificationFailed;
            if (@abs(v) > 1.0e-5) any_nonzero = true;
        }
        if (!any_nonzero) return error.VerificationFailed;

        try out.print("[PASS] vision_cpu_jpeg_fallback_vit (64x64 JPEG allow_vcn_defer=false -> rgb_to_cells -> ViT q1->q0): finite=true\n", .{});
    }
}
