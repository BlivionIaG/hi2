const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const hi2 = @import("../../loader/hi2_repack.zig");
const ArenaMod = @import("../../mem/arena.zig");
const PagerMod = @import("kv_conv_pager.zig");
const cfg = @import("config.zig").Inkling2Config;
const layer0 = @import("layer0.zig");
const decode = @import("decode.zig");

const SEED_BASE = decode.SEED_BASE;
const VOCAB_SIZE = decode.VOCAB_SIZE;
const EXPERT_MOD = decode.EXPERT_MOD;
const NUM_STEPS = decode.NUM_STEPS;
const INIT_TOKEN_ID = decode.INIT_TOKEN_ID;
const SOFTCAP = decode.SOFTCAP;
const NUM_TAPS = decode.NUM_TAPS;
const Phase2Kernels = decode.Phase2Kernels;
const MegaModel = decode.MegaModel;
const nowNs = decode.nowNs;
const computeSplitKv = decode.computeSplitKv;
const compareBf16 = decode.compareBf16;
const cosineSimilarityF32 = decode.cosineSimilarityF32;
const writeRingDoorbell = decode.writeRingDoorbell;
const pollRingComplete = decode.pollRingComplete;
const shutdownAndWaitMegakernel = decode.shutdownAndWaitMegakernel;

fn roundNearestEvenF64(x: f64) f64 {
    const r = @round(x);
    const diff = @abs(x - r);
    if (diff == 0.5) {
        const fl = @floor(x);
        const ce = @ceil(x);
        const fl_i: i64 = @intFromFloat(fl);
        return if (@rem(fl_i, 2) == 0) fl else ce;
    }
    return r;
}

pub fn f32ToBf16RtneBits(v: f32) u16 {
    var bits: u32 = @bitCast(v);
    if ((bits & 0x7FFF_FFFF) > 0x7F80_0000) {
        return @truncate((bits >> 16) | 0x0040);
    }
    const lsb = (bits >> 16) & 1;
    bits +%= 0x7FFF +% lsb;
    return @truncate(bits >> 16);
}

const bf16BitsToF64 = util.common.bf16BitsToF64;

fn evalSconvSingleStepF64(
    x_f32: ?[]const f32,
    x_f16: ?[]const u16,
    state: []f32,
    weight: []const f32,
    dyn_w: ?[]const f32,
    channels: usize,
    num_heads: usize,
    is_dynamic: bool,
    seq_pos: usize,
    out_f32: []f32,
) void {
    layer0.evalSconvF64(x_f32, x_f16, state, weight, dyn_w, 1, channels, num_heads, is_dynamic, seq_pos, out_f32);
}

// ---------------------------------------------------------------------------
// Packed Per-32-Channel INT8 (144 B/head) Paged KV + sdot4 Oracle
// ---------------------------------------------------------------------------

pub fn quantizeHeadInt8Per32(
    norm_vals: []const f64, // [head_dim = 128]
    head_dim: usize,
    rec_out: []u8, // [144]
) void {
    const n_grp = head_dim / 32;
    for (0..n_grp) |g| {
        const grp = norm_vals[g * 32 ..][0..32];
        var lo: f64 = grp[0];
        var hi: f64 = grp[0];
        for (grp[1..]) |v| {
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        const zero: f64 = 0.5 * (lo + hi);
        const scale: f64 = @max((hi - lo) / 254.0, 1.0e-6);
        const sc_h: u16 = layer0.f64ToF16Bits(scale);
        const zp_h: u16 = layer0.f64ToF16Bits(zero);
        const s_q = layer0.f16BitsToF64(sc_h);
        const z_q = layer0.f16BitsToF64(zp_h);

        for (0..32) |i| {
            var qi: i32 = @intFromFloat(roundNearestEvenF64((grp[i] - z_q) / s_q));
            if (qi < -127) qi = -127;
            if (qi > 127) qi = 127;
            rec_out[g * 32 + i] = @bitCast(@as(i8, @intCast(qi)));
        }
        const meta_word: u32 = @as(u32, sc_h) | (@as(u32, zp_h) << 16);
        std.mem.writeInt(u32, rec_out[head_dim + g * 4 ..][0..4], meta_word, .little);
    }
}

fn readInt8RecGroupMeta(rec: []const u8, head_dim: usize, grp: usize) struct { sc: f64, zp: f64 } {
    const meta_word = std.mem.readInt(u32, rec[head_dim + grp * 4 ..][0..4], .little);
    return .{
        .sc = layer0.f16BitsToF64(@truncate(meta_word & 0xFFFF)),
        .zp = layer0.f16BitsToF64(@truncate(meta_word >> 16)),
    };
}

fn evalKvPrepPagedF64(
    allocator: std.mem.Allocator,
    pager: *PagerMod.KvConvPager,
    visit_idx: usize,
    seq_idx: usize,
    k_raw: []const u16,
    v_raw: []const u16,
    k_state: []f32,
    v_state: []f32,
    k_w: []const f32,
    v_w: []const f32,
    dyn_k: ?[]const f32,
    dyn_v: ?[]const f32,
    m_tokens: usize,
    num_kv_heads: usize,
    head_dim: usize,
    is_dynamic: bool,
    seq_pos: usize,
    qk_clip: f64,
    rms_eps: f64,
    host_kv_pool: []u8,
) !void {
    const ch = num_kv_heads * head_dim;
    const k_conv = try allocator.alloc(f32, m_tokens * ch);
    defer allocator.free(k_conv);
    const v_conv = try allocator.alloc(f32, m_tokens * ch);
    defer allocator.free(v_conv);

    layer0.evalSconvF64(null, k_raw, k_state, k_w, dyn_k, m_tokens, ch, num_kv_heads, is_dynamic, seq_pos, k_conv);
    layer0.evalSconvF64(null, v_raw, v_state, v_w, dyn_v, m_tokens, ch, num_kv_heads, is_dynamic, seq_pos, v_conv);

    const k_norm = try allocator.alloc(f64, head_dim);
    defer allocator.free(k_norm);
    const v_norm = try allocator.alloc(f64, head_dim);
    defer allocator.free(v_norm);

    const rec_bytes = PagerMod.headRecordBytes(pager.mode, head_dim);
    const win = PagerMod.VISIT_TABLE[visit_idx].window;
    const max_l = pager.maxLogicalBlocksForVisit(visit_idx);

    for (0..m_tokens) |t| {
        const pos = seq_pos + t;
        const eff_pos = if (win > 0) (pos & (@as(usize, win) - 1)) else pos;
        const lb = eff_pos / pager.block_size;
        const slot = eff_pos % pager.block_size;
        const phys_blk = pager.kv.host_tables[visit_idx][seq_idx * max_l + lb];
        std.debug.assert(phys_blk != PagerMod.TAP_NONE);

        for (0..num_kv_heads) |kv_h| {
            const src_off = (t * num_kv_heads + kv_h) * head_dim;
            var k_sq: f64 = 0.0;
            var v_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const kv: f64 = @floatCast(k_conv[src_off + d]);
                const vv: f64 = @floatCast(v_conv[src_off + d]);
                k_sq += kv * kv;
                v_sq += vv * vv;
            }
            const ks = @min(1.0, qk_clip / (@sqrt(k_sq) + 1.0e-6));
            const vi = 1.0 / @sqrt(v_sq / @as(f64, @floatFromInt(head_dim)) + rms_eps);
            for (0..head_dim) |d| {
                k_norm[d] = @as(f64, @floatCast(k_conv[src_off + d])) * ks;
                v_norm[d] = @as(f64, @floatCast(v_conv[src_off + d])) * vi;
            }

            const k_head_slot = ((@as(usize, phys_blk) * pager.block_size + slot) * num_kv_heads + kv_h) * 2;
            const v_head_slot = k_head_slot + 1;

            switch (pager.mode) {
                .fp16 => {
                    const k_dst = std.mem.bytesAsSlice(u16, host_kv_pool[k_head_slot * rec_bytes ..][0..rec_bytes]);
                    const v_dst = std.mem.bytesAsSlice(u16, host_kv_pool[v_head_slot * rec_bytes ..][0..rec_bytes]);
                    for (0..head_dim) |d| {
                        k_dst[d] = layer0.f64ToF16Bits(k_norm[d]);
                        v_dst[d] = layer0.f64ToF16Bits(v_norm[d]);
                    }
                },
                .int8_per32 => {
                    quantizeHeadInt8Per32(k_norm, head_dim, host_kv_pool[k_head_slot * rec_bytes ..][0..rec_bytes]);
                    quantizeHeadInt8Per32(v_norm, head_dim, host_kv_pool[v_head_slot * rec_bytes ..][0..rec_bytes]);
                },
            }
        }
    }
}

pub fn evalRelAttnPagedF64(
    allocator: std.mem.Allocator,
    mode: PagerMod.KvCacheMode,
    q_raw: []const u16,
    q_scale: []const f32,
    rel_raw: []const u16,
    rel_scale: []const f32,
    rel_proj_t: []const u16,
    sinks: []const f32,
    gate_raw: []const u16,
    block_table: []const u32,
    host_kv_pool: []const u8,
    block_size: usize,
    m_tokens: usize,
    seq_pos: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    window: usize,
    qk_clip: f64,
    rel_clip: f64,
    log_alpha: f64,
    log_n_floor: f64,
    out: []u16,
) !void {
    const groups = num_heads / num_kv_heads;
    const attn_scale = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const rec_bytes = PagerMod.headRecordBytes(mode, head_dim);
    const n_grp = head_dim / 32;

    const q_vec = try allocator.alloc(f64, head_dim);
    defer allocator.free(q_vec);
    const q_i8 = try allocator.alloc(i8, head_dim);
    defer allocator.free(q_i8);
    var q_sc_g: [8]f64 = undefined;
    var q_fsum_g: [8]f64 = undefined;

    const r_vec = try allocator.alloc(f64, d_rel);
    defer allocator.free(r_vec);
    const o_vec = try allocator.alloc(f64, head_dim);
    defer allocator.free(o_vec);

    for (0..m_tokens) |t| {
        const pos = seq_pos + t;
        const tau: f64 = if (window == 0)
            1.0 + log_alpha * @log(@max(@as(f64, @floatFromInt(pos + 1)) / log_n_floor, 1.0))
        else
            1.0;
        const lo: usize = if (window > 0 and pos >= window) pos - window + 1 else 0;

        for (0..num_heads) |q_h| {
            const kv_h = q_h / groups;
            const q_off = (t * num_heads + q_h) * head_dim;
            const qs_off = q_h * head_dim;
            var q_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const v = layer0.f16BitsToF64(q_raw[q_off + d]) * @as(f64, @floatCast(q_scale[qs_off + d]));
                q_vec[d] = v;
                q_sq += v * v;
            }
            const qm = @min(1.0, qk_clip / (@sqrt(q_sq) + 1.0e-6));
            for (0..head_dim) |d| {
                var y = layer0.roundF16(q_vec[d] * qm);
                if (window == 0) y = layer0.roundF16(y * tau);
                q_vec[d] = y;
            }

            if (mode == .int8_per32) {
                for (0..n_grp) |g| {
                    var amax: f64 = 0.0;
                    var fsum: f64 = 0.0;
                    for (0..32) |i| {
                        const qv = q_vec[g * 32 + i];
                        if (@abs(qv) > amax) amax = @abs(qv);
                        fsum += qv;
                    }
                    q_sc_g[g] = amax / 127.0;
                    q_fsum_g[g] = fsum;
                    const q_inv = if (amax > 0.0) 127.0 / amax else 0.0;
                    for (0..32) |i| {
                        var qi: i32 = @intFromFloat(roundNearestEvenF64(q_vec[g * 32 + i] * q_inv));
                        if (qi < -127) qi = -127;
                        if (qi > 127) qi = 127;
                        q_i8[g * 32 + i] = @intCast(qi);
                    }
                }
            }

            const r_off = (t * num_heads + q_h) * d_rel;
            const rs_off = q_h * d_rel;
            var r_sq: f64 = 0.0;
            for (0..d_rel) |d| {
                const v = layer0.f16BitsToF64(rel_raw[r_off + d]) * @as(f64, @floatCast(rel_scale[rs_off + d]));
                r_vec[d] = v;
                r_sq += v * v;
            }
            const rm = @min(1.0, rel_clip / (@sqrt(r_sq) + 1.0e-6));
            for (0..d_rel) |d| {
                var y = layer0.roundF16(r_vec[d] * rm);
                if (window == 0) y = layer0.roundF16(y * tau);
                r_vec[d] = y;
            }

            var m_max: f64 = @floatCast(sinks[t * num_heads + q_h]);
            var l_sum: f64 = 1.0;
            @memset(o_vec, 0.0);

            for (lo..pos + 1) |p| {
                const eff_p = if (window > 0) (p & (window - 1)) else p;
                const phys_blk = block_table[eff_p / block_size];
                const slot = eff_p % block_size;
                const k_head_slot = ((@as(usize, phys_blk) * block_size + slot) * num_kv_heads + kv_h) * 2;
                const k_rec = host_kv_pool[k_head_slot * rec_bytes ..][0..rec_bytes];
                const v_rec = host_kv_pool[(k_head_slot + 1) * rec_bytes ..][0..rec_bytes];

                var dot_qk: f64 = 0.0;
                switch (mode) {
                    .fp16 => {
                        const k_u16 = std.mem.bytesAsSlice(u16, k_rec);
                        for (0..head_dim) |d| {
                            dot_qk += q_vec[d] * layer0.f16BitsToF64(k_u16[d]);
                        }
                    },
                    .int8_per32 => {
                        for (0..n_grp) |g| {
                            const meta = readInt8RecGroupMeta(k_rec, head_dim, g);
                            var g_dot: i64 = 0;
                            for (0..32) |i| {
                                const kv: i8 = @bitCast(k_rec[g * 32 + i]);
                                g_dot += @as(i64, q_i8[g * 32 + i]) * @as(i64, kv);
                            }
                            dot_qk += (q_sc_g[g] * meta.sc) * @as(f64, @floatFromInt(g_dot)) + meta.zp * q_fsum_g[g];
                        }
                    },
                }

                var score = dot_qk * attn_scale;
                const dist = pos - p;
                if (dist < rel_extent) {
                    var rb: f64 = 0.0;
                    for (0..d_rel) |d| {
                        rb += r_vec[d] * layer0.f16BitsToF64(rel_proj_t[dist * d_rel + d]);
                    }
                    score += rb;
                }

                const new_m = @max(m_max, score);
                const alpha = @exp(m_max - new_m);
                const pv = @exp(score - new_m);
                l_sum = l_sum * alpha + pv;

                switch (mode) {
                    .fp16 => {
                        const v_u16 = std.mem.bytesAsSlice(u16, v_rec);
                        for (0..head_dim) |d| {
                            o_vec[d] = o_vec[d] * alpha + pv * layer0.f16BitsToF64(v_u16[d]);
                        }
                    },
                    .int8_per32 => {
                        for (0..n_grp) |g| {
                            const meta = readInt8RecGroupMeta(v_rec, head_dim, g);
                            for (0..32) |i| {
                                const vv: i8 = @bitCast(v_rec[g * 32 + i]);
                                const val = @as(f64, @floatFromInt(vv)) * meta.sc + meta.zp;
                                o_vec[g * 32 + i] = o_vec[g * 32 + i] * alpha + pv * val;
                            }
                        }
                    },
                }
                m_max = new_m;
            }

            for (0..head_dim) |d| {
                const g = 1.0 / (1.0 + @exp(-layer0.f16BitsToF64(gate_raw[q_off + d])));
                out[q_off + d] = layer0.f64ToF16Bits((o_vec[d] / l_sum) * g);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test A: Standalone Paged KV + Split-KV (FP16 + INT8 144 B/head + Batch Inv)
// ---------------------------------------------------------------------------

fn testPagedKvAndSplitKv(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase2Kernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const pos_single: usize = 1200;
    const nh = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const max_seq: usize = 1280;
    const max_blocks: usize = (max_seq + PagerMod.BLOCK_SIZE - 1) / PagerMod.BLOCK_SIZE; // 80
    const num_splits: u32 = @intCast(pos_single / PagerMod.SPLIT_KV + 1); // 5

    // Shared inputs for M=2 (`t=0` -> pos 1199, `t=1` -> pos 1200) and M=1 (`t=0` -> pos 1200)
    const M_batch: usize = 2;
    const seed: u64 = 0xA1B2_0001;
    const q_raw_2 = try allocator.alloc(u16, M_batch * q_ch);
    defer allocator.free(q_raw_2);
    const k_raw_2 = try allocator.alloc(u16, M_batch * kv_ch);
    defer allocator.free(k_raw_2);
    const v_raw_2 = try allocator.alloc(u16, M_batch * kv_ch);
    defer allocator.free(v_raw_2);
    const gate_raw_2 = try allocator.alloc(u16, M_batch * q_ch);
    defer allocator.free(gate_raw_2);
    const rel_raw_2 = try allocator.alloc(u16, M_batch * nh * cfg.d_rel);
    defer allocator.free(rel_raw_2);
    const sinks_2 = try allocator.alloc(f32, M_batch * nh);
    defer allocator.free(sinks_2);
    const dyn_k_2 = try allocator.alloc(f32, M_batch * nkv * 4);
    defer allocator.free(dyn_k_2);
    const dyn_v_2 = try allocator.alloc(f32, M_batch * nkv * 4);
    defer allocator.free(dyn_v_2);
    const q_scale = try allocator.alloc(f32, q_ch);
    defer allocator.free(q_scale);
    const rel_scale = try allocator.alloc(f32, nh * cfg.d_rel);
    defer allocator.free(rel_scale);
    const rel_proj_t = try allocator.alloc(u16, cfg.rel_extent * cfg.d_rel);
    defer allocator.free(rel_proj_t);
    const k_conv_w = try allocator.alloc(f32, 4 * kv_ch);
    defer allocator.free(k_conv_w);
    const v_conv_w = try allocator.alloc(f32, 4 * kv_ch);
    defer allocator.free(v_conv_w);
    const k_state_init = try allocator.alloc(f32, 3 * kv_ch);
    defer allocator.free(k_state_init);
    const v_state_init = try allocator.alloc(f32, 3 * kv_ch);
    defer allocator.free(v_state_init);

    for (q_raw_2, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 1, i, 1.0 / 128.0);
    for (k_raw_2, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 2, i, 1.0 / 128.0);
    for (v_raw_2, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 3, i, 1.0 / 128.0);
    for (gate_raw_2, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 4, i, 1.0 / 128.0);
    for (rel_raw_2, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 5, i, 1.0 / 128.0);
    for (sinks_2, 0..) |*d, i| d.* = layer0.detF32(seed +% 6, i, 1.0 / 64.0);
    for (dyn_k_2, 0..) |*d, i| d.* = layer0.detF32(seed +% 7, i, 1.0 / 128.0);
    for (dyn_v_2, 0..) |*d, i| d.* = layer0.detF32(seed +% 8, i, 1.0 / 128.0);
    for (q_scale, 0..) |*d, i| d.* = 1.0 + layer0.detF32(seed +% 9, i, 1.0 / 512.0);
    for (rel_scale, 0..) |*d, i| d.* = 1.0 + layer0.detF32(seed +% 10, i, 1.0 / 512.0);
    for (rel_proj_t, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 11, i, 1.0 / 512.0);
    for (k_conv_w, 0..) |*d, i| d.* = layer0.detF32(seed +% 12, i, 1.0 / 256.0);
    for (v_conv_w, 0..) |*d, i| d.* = layer0.detF32(seed +% 13, i, 1.0 / 256.0);
    for (k_state_init, 0..) |*d, i| d.* = layer0.detF32(seed +% 14, i, 1.0 / 128.0);
    for (v_state_init, 0..) |*d, i| d.* = layer0.detF32(seed +% 15, i, 1.0 / 128.0);

    // Pre-populate paged history for pos = 0..1198 in a deterministic FP16 tensor `[1199, NKV, 2, D]`
    const hist_f16 = try allocator.alloc(u16, 1199 * nkv * 2 * D);
    defer allocator.free(hist_f16);
    for (hist_f16, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 16, i, 1.0 / 64.0);

    // Allocate device arena for Test A (16 MiB)
    var arena = try ArenaMod.VramArena.init(device, 0, 16 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const blk_tbl = try allocator.alloc(u32, max_blocks);
    defer allocator.free(blk_tbl);
    // Strided permutation of physical blocks so non-linear paging is truly exercised
    for (0..max_blocks) |b| {
        blk_tbl[b] = @intCast((b * 29 + 7) % max_blocks);
    }

    const qs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_scale), 64);
    const rs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_scale), 64);
    const rp_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_proj_t), 64);
    const kcw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(k_conv_w), 64);
    const vcw_s = try arena.allocUpload(device, std.mem.sliceAsBytes(v_conv_w), 64);
    const bt_s = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_tbl), 64);

    // Scratch for M=2
    const q_raw_s = try arena.alloc(M_batch * q_ch * @sizeOf(u16), 64);
    const k_raw_s = try arena.alloc(M_batch * kv_ch * @sizeOf(u16), 64);
    const v_raw_s = try arena.alloc(M_batch * kv_ch * @sizeOf(u16), 64);
    const gate_raw_s = try arena.alloc(M_batch * q_ch * @sizeOf(u16), 64);
    const rel_raw_s = try arena.alloc(M_batch * nh * cfg.d_rel * @sizeOf(u16), 64);
    const sinks_s = try arena.alloc(M_batch * nh * @sizeOf(f32), 64);
    const dyn_k_s = try arena.alloc(M_batch * nkv * 4 * @sizeOf(f32), 64);
    const dyn_v_s = try arena.alloc(M_batch * nkv * 4 * @sizeOf(f32), 64);
    const k_st_s = try arena.alloc(3 * kv_ch * @sizeOf(f32), 64);
    const v_st_s = try arena.alloc(3 * kv_ch * @sizeOf(f32), 64);
    const sm_s = try arena.alloc(M_batch * nh * num_splits * @sizeOf(f32), 64);
    const sl_s = try arena.alloc(M_batch * nh * num_splits * @sizeOf(f32), 64);
    const so_s = try arena.alloc(M_batch * nh * num_splits * D * @sizeOf(f32), 64);
    const out_s = try arena.alloc(M_batch * q_ch * @sizeOf(u16), 64);

    const out_fp16_m1 = try allocator.alloc(u16, q_ch);
    defer allocator.free(out_fp16_m1);
    const out_fp16_m2 = try allocator.alloc(u16, M_batch * q_ch);
    defer allocator.free(out_fp16_m2);
    const ref_fp16_m2 = try allocator.alloc(u16, M_batch * q_ch);
    defer allocator.free(ref_fp16_m2);

    // Run both KV modes: .fp16 and .int8_per32
    const modes = [_]PagerMod.KvCacheMode{ .fp16, .int8_per32 };
    for (modes) |mode| {
        const mark_mode = arena.mark();
        defer arena.reset(mark_mode);

        const rec_bytes = PagerMod.headRecordBytes(mode, D);
        const pool_bytes = max_blocks * PagerMod.BLOCK_SIZE * nkv * 2 * rec_bytes;
        const pool_s = try arena.alloc(pool_bytes, 128);
        const host_pool = try allocator.alloc(u8, pool_bytes);
        defer allocator.free(host_pool);
        @memset(host_pool, 0);

        // Fill pos = 0..1198 into host_pool using the target mode
        var tmp_k: [128]f64 = undefined;
        var tmp_v: [128]f64 = undefined;
        for (0..1199) |p| {
            const lb = p / PagerMod.BLOCK_SIZE;
            const sl = p % PagerMod.BLOCK_SIZE;
            const pb = blk_tbl[lb];
            for (0..nkv) |kv_h| {
                const k_head_slot = ((@as(usize, pb) * PagerMod.BLOCK_SIZE + sl) * nkv + kv_h) * 2;
                const src_k = hist_f16[((p * nkv + kv_h) * 2 + 0) * D ..][0..D];
                const src_v = hist_f16[((p * nkv + kv_h) * 2 + 1) * D ..][0..D];
                if (mode == .fp16) {
                    @memcpy(std.mem.bytesAsSlice(u16, host_pool[k_head_slot * rec_bytes ..][0..rec_bytes]), src_k);
                    @memcpy(std.mem.bytesAsSlice(u16, host_pool[(k_head_slot + 1) * rec_bytes ..][0..rec_bytes]), src_v);
                } else {
                    for (0..D) |d| {
                        tmp_k[d] = layer0.f16BitsToF64(src_k[d]);
                        tmp_v[d] = layer0.f16BitsToF64(src_v[d]);
                    }
                    quantizeHeadInt8Per32(&tmp_k, D, host_pool[k_head_slot * rec_bytes ..][0..rec_bytes]);
                    quantizeHeadInt8Per32(&tmp_v, D, host_pool[(k_head_slot + 1) * rec_bytes ..][0..rec_bytes]);
                }
            }
        }

        // First run M=2 (`seq_pos = 1199`, covers 1199 and 1200) -> fills 1199 and 1200 cleanly on GPU!
        try arena.copyIn(device, pool_s, host_pool);
        try arena.copyIn(device, q_raw_s, std.mem.sliceAsBytes(q_raw_2));
        try arena.copyIn(device, k_raw_s, std.mem.sliceAsBytes(k_raw_2));
        try arena.copyIn(device, v_raw_s, std.mem.sliceAsBytes(v_raw_2));
        try arena.copyIn(device, gate_raw_s, std.mem.sliceAsBytes(gate_raw_2));
        try arena.copyIn(device, rel_raw_s, std.mem.sliceAsBytes(rel_raw_2));
        try arena.copyIn(device, sinks_s, std.mem.sliceAsBytes(sinks_2));
        try arena.copyIn(device, dyn_k_s, std.mem.sliceAsBytes(dyn_k_2));
        try arena.copyIn(device, dyn_v_s, std.mem.sliceAsBytes(dyn_v_2));
        try arena.copyIn(device, k_st_s, std.mem.sliceAsBytes(k_state_init));
        try arena.copyIn(device, v_st_s, std.mem.sliceAsBytes(v_state_init));

        const kp2 = abi.Hix2KvPrepPagedArgs{
            .k_raw_va = k_raw_s.va,
            .v_raw_va = v_raw_s.va,
            .k_state_va = k_st_s.va,
            .v_state_va = v_st_s.va,
            .k_w_va = kcw_s.va,
            .v_w_va = vcw_s.va,
            .dyn_k_va = dyn_k_s.va,
            .dyn_v_va = dyn_v_s.va,
            .kv_pool_va = pool_s.va,
            .block_table_va = bt_s.va,
            .m_tokens = 2,
            .num_kv_heads = nkv,
            .head_dim = D,
            .is_dynamic = 1,
            .seq_pos = 1199,
            .window = 0,
            .kv_mode = @backingInt(mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rms_eps = cfg.rms_norm_eps,
        };
        try device.submitKernel(q, k.kv_prep_paged, .{ nkv, 1, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kp2), null);

        const sp2 = abi.Hix2RelAttnSplitArgs{
            .q_raw_va = q_raw_s.va,
            .q_scale_va = qs_s.va,
            .rel_raw_va = rel_raw_s.va,
            .rel_scale_va = rs_s.va,
            .rel_proj_t_va = rp_s.va,
            .kv_pool_va = pool_s.va,
            .block_table_va = bt_s.va,
            .split_m_va = sm_s.va,
            .split_l_va = sl_s.va,
            .split_o_va = so_s.va,
            .m_tokens = 2,
            .seq_pos = 1199,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = 0,
            .kv_mode = @backingInt(mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .split_kv = PagerMod.SPLIT_KV,
            .num_splits = num_splits,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
        };
        try device.submitKernel(q, k.rel_attn_split, .{ nh, num_splits, 2 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sp2), null);

        const rd2 = abi.Hix2RelAttnReduceArgs{
            .split_m_va = sm_s.va,
            .split_l_va = sl_s.va,
            .split_o_va = so_s.va,
            .sinks_va = sinks_s.va,
            .gate_raw_va = gate_raw_s.va,
            .out_va = out_s.va,
            .m_tokens = 2,
            .num_heads = nh,
            .head_dim = D,
            .num_splits = num_splits,
        };
        try device.submitKernel(q, k.rel_attn_reduce, .{ nh, 2, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&rd2), sig);
        try device.waitSignal(q, sig, 10_000_000_000);

        const gpu_m2 = try allocator.alloc(u16, 2 * q_ch);
        defer allocator.free(gpu_m2);
        try arena.copyOut(device, std.mem.sliceAsBytes(gpu_m2), .{ .va = out_s.va, .offset = out_s.offset, .size = 2 * q_ch * @sizeOf(u16) });
        if (mode == .fp16) @memcpy(out_fp16_m2, gpu_m2);

        // Compute exact CPU oracle (using a scratch pager backed by blk_tbl) for M=2 (`seq_pos = 1199..1200`)
        var dummy_pager = try PagerMod.KvConvPager.init(allocator, null, null, mode, 1, max_blocks, max_seq);
        defer dummy_pager.deinit();
        @memcpy(dummy_pager.kv.host_tables[5][0..max_blocks], blk_tbl); // visit 5 is full attention (`window = 0`)
        const k_st_cpu = try allocator.dupe(f32, k_state_init);
        defer allocator.free(k_st_cpu);
        const v_st_cpu = try allocator.dupe(f32, v_state_init);
        defer allocator.free(v_st_cpu);
        const k_conv2 = try allocator.alloc(f32, 2 * kv_ch);
        defer allocator.free(k_conv2);
        const v_conv2 = try allocator.alloc(f32, 2 * kv_ch);
        defer allocator.free(v_conv2);
        layer0.evalSconvF64(null, k_raw_2, k_st_cpu, k_conv_w, dyn_k_2, 2, kv_ch, nkv, true, 1199, k_conv2);
        layer0.evalSconvF64(null, v_raw_2, v_st_cpu, v_conv_w, dyn_v_2, 2, kv_ch, nkv, true, 1199, v_conv2);
        for (0..2) |t| {
            const pos = 1199 + t;
            const lb = pos / PagerMod.BLOCK_SIZE;
            const sl = pos % PagerMod.BLOCK_SIZE;
            const pb = blk_tbl[lb];
            for (0..nkv) |kv_h| {
                const src_off = (t * nkv + kv_h) * D;
                var k_sq: f64 = 0.0;
                var v_sq: f64 = 0.0;
                for (0..D) |d| {
                    const kv: f64 = @floatCast(k_conv2[src_off + d]);
                    const vv: f64 = @floatCast(v_conv2[src_off + d]);
                    k_sq += kv * kv;
                    v_sq += vv * vv;
                }
                const ks = @min(1.0, cfg.qk_l2_clip_threshold / (@sqrt(k_sq) + 1.0e-6));
                const vi = 1.0 / @sqrt(v_sq / @as(f64, @floatFromInt(D)) + cfg.rms_norm_eps);
                for (0..D) |d| {
                    tmp_k[d] = @as(f64, @floatCast(k_conv2[src_off + d])) * ks;
                    tmp_v[d] = @as(f64, @floatCast(v_conv2[src_off + d])) * vi;
                }
                const k_head_slot = ((@as(usize, pb) * PagerMod.BLOCK_SIZE + sl) * nkv + kv_h) * 2;
                if (mode == .fp16) {
                    const kd = std.mem.bytesAsSlice(u16, host_pool[k_head_slot * rec_bytes ..][0..rec_bytes]);
                    const vd = std.mem.bytesAsSlice(u16, host_pool[(k_head_slot + 1) * rec_bytes ..][0..rec_bytes]);
                    for (0..D) |d| {
                        kd[d] = layer0.f64ToF16Bits(tmp_k[d]);
                        vd[d] = layer0.f64ToF16Bits(tmp_v[d]);
                    }
                } else {
                    quantizeHeadInt8Per32(&tmp_k, D, host_pool[k_head_slot * rec_bytes ..][0..rec_bytes]);
                    quantizeHeadInt8Per32(&tmp_v, D, host_pool[(k_head_slot + 1) * rec_bytes ..][0..rec_bytes]);
                }
            }
        }
        const cpu_m2 = try allocator.alloc(u16, 2 * q_ch);
        defer allocator.free(cpu_m2);
        try evalRelAttnPagedF64(
            allocator,
            mode,
            q_raw_2,
            q_scale,
            rel_raw_2,
            rel_scale,
            rel_proj_t,
            sinks_2,
            gate_raw_2,
            blk_tbl,
            host_pool,
            PagerMod.BLOCK_SIZE,
            2,
            1199,
            nh,
            nkv,
            D,
            cfg.d_rel,
            cfg.rel_extent,
            0,
            cfg.qk_l2_clip_threshold,
            cfg.rel_l2_clip_threshold,
            cfg.log_scaling_alpha,
            @floatFromInt(cfg.log_scaling_n_floor),
            cpu_m2,
        );
        if (mode == .fp16) @memcpy(ref_fp16_m2, cpu_m2);

        const st = layer0.compareF16(gpu_m2, cpu_m2);
        try out.print("[PASS] paged_split_kv ({s}, pos=1199..1200, splits={d}): max_abs={e:.3} rel_l2={e:.3}\n", .{
            @tagName(mode), num_splits, st.max_abs, st.rel_l2,
        });
        try out.flush();
        if (st.max_abs > 1.0e-3 or st.rel_l2 > 5.0e-4) return error.VerificationFailed;

        if (mode == .int8_per32) {
            const st_unq = layer0.compareF16(gpu_m2, ref_fp16_m2);
            try out.print("[PASS] paged_split_kv (int8_144B vs fp16_unquantized): rel_l2={e:.3} max_abs={e:.3}\n", .{
                st_unq.rel_l2, st_unq.max_abs,
            });
            try out.flush();
            if (st_unq.rel_l2 > 1.5e-2) return error.VerificationFailed;
        }

        // Now test M=1 (`pos=1200` alone, reading the EXACT same K/V pool written up to 1200) for bit-exact batch invariance in FP16
        if (mode == .fp16) {
            const sp1 = abi.Hix2RelAttnSplitArgs{
                .q_raw_va = q_raw_s.va + q_ch * @sizeOf(u16),
                .q_scale_va = qs_s.va,
                .rel_raw_va = rel_raw_s.va + nh * cfg.d_rel * @sizeOf(u16),
                .rel_scale_va = rs_s.va,
                .rel_proj_t_va = rp_s.va,
                .kv_pool_va = pool_s.va,
                .block_table_va = bt_s.va,
                .split_m_va = sm_s.va,
                .split_l_va = sl_s.va,
                .split_o_va = so_s.va,
                .m_tokens = 1,
                .seq_pos = 1200,
                .num_heads = nh,
                .num_kv_heads = nkv,
                .head_dim = D,
                .d_rel = cfg.d_rel,
                .rel_extent = cfg.rel_extent,
                .window = 0,
                .kv_mode = @backingInt(mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .split_kv = PagerMod.SPLIT_KV,
                .num_splits = num_splits,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rel_clip = cfg.rel_l2_clip_threshold,
                .log_alpha = cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
            };
            try device.submitKernel(q, k.rel_attn_split, .{ nh, num_splits, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sp1), null);

            const rd1 = abi.Hix2RelAttnReduceArgs{
                .split_m_va = sm_s.va,
                .split_l_va = sl_s.va,
                .split_o_va = so_s.va,
                .sinks_va = sinks_s.va + nh * @sizeOf(f32),
                .gate_raw_va = gate_raw_s.va + q_ch * @sizeOf(u16),
                .out_va = out_s.va,
                .m_tokens = 1,
                .num_heads = nh,
                .head_dim = D,
                .num_splits = num_splits,
            };
            try device.submitKernel(q, k.rel_attn_reduce, .{ nh, 1, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&rd1), sig);
            try device.waitSignal(q, sig, 10_000_000_000);
            try arena.copyOut(device, std.mem.sliceAsBytes(out_fp16_m1), .{ .va = out_s.va, .offset = out_s.offset, .size = q_ch * @sizeOf(u16) });

            const m1_bytes = std.mem.sliceAsBytes(out_fp16_m1);
            const m2_tok1_bytes = std.mem.sliceAsBytes(out_fp16_m2[q_ch..][0..q_ch]);
            if (!std.mem.eql(u8, m1_bytes, m2_tok1_bytes)) {
                try out.print("FAIL batch_invariance M=1 vs M=2@pos=1200\n", .{});
                try out.flush();
                return error.VerificationFailed;
            }
            try out.print("[PASS] paged_split_kv batch_invariance (M=1 vs M=2 token pos=1200): 0 differing bytes\n", .{});
            try out.flush();
        }
    }
}

// ---------------------------------------------------------------------------
// Full 48-Visit Model + Arena + Pager + CPU FP64 Oracle + GPU Persistent Driver
// ---------------------------------------------------------------------------

const CpuState = struct {
    allocator: std.mem.Allocator,
    mode: PagerMod.KvCacheMode,
    pager: PagerMod.KvConvPager,
    kv_pools: [PagerMod.NUM_VISITS][]u8,
    k_states: [PagerMod.NUM_VISITS][]f32,
    v_states: [PagerMod.NUM_VISITS][]f32,
    attn_states: [PagerMod.NUM_VISITS][]f32,
    mlp_states: [PagerMod.NUM_VISITS][]f32,

    fn init(allocator: std.mem.Allocator, mode: PagerMod.KvCacheMode, max_blocks: usize, max_seq: usize) !CpuState {
        const H = cfg.hidden_size;
        const kv_ch = cfg.num_key_value_heads * cfg.head_dim;
        const rec_bytes = PagerMod.headRecordBytes(mode, cfg.head_dim);
        const pool_bytes = max_blocks * PagerMod.BLOCK_SIZE * cfg.num_key_value_heads * 2 * rec_bytes;

        var pager = try PagerMod.KvConvPager.init(allocator, null, null, mode, 1, max_blocks, max_seq);
        errdefer pager.deinit();

        var st = CpuState{
            .allocator = allocator,
            .mode = mode,
            .pager = pager,
            .kv_pools = undefined,
            .k_states = undefined,
            .v_states = undefined,
            .attn_states = undefined,
            .mlp_states = undefined,
        };
        for (0..PagerMod.NUM_VISITS) |v| {
            st.kv_pools[v] = try allocator.alloc(u8, pool_bytes);
            @memset(st.kv_pools[v], 0);
            st.k_states[v] = try allocator.alloc(f32, 3 * kv_ch);
            @memset(st.k_states[v], 0.0);
            st.v_states[v] = try allocator.alloc(f32, 3 * kv_ch);
            @memset(st.v_states[v], 0.0);
            st.attn_states[v] = try allocator.alloc(f32, 3 * H);
            @memset(st.attn_states[v], 0.0);
            st.mlp_states[v] = try allocator.alloc(f32, 3 * H);
            @memset(st.mlp_states[v], 0.0);
        }
        return st;
    }

    fn deinit(self: *CpuState) void {
        for (0..PagerMod.NUM_VISITS) |v| {
            self.allocator.free(self.mlp_states[v]);
            self.allocator.free(self.attn_states[v]);
            self.allocator.free(self.v_states[v]);
            self.allocator.free(self.k_states[v]);
            self.allocator.free(self.kv_pools[v]);
        }
        self.pager.deinit();
    }
};

fn runCpu48VisitStepF64(
    m: *const MegaModel,
    st: *CpuState,
    token_id: u32,
    seq_pos: usize,
    out_logits: []f32,
    out_taps_bf16: []u16,
) !u32 {
    const a = m.allocator;
    const H = cfg.hidden_size;
    const nh = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const eps: f64 = cfg.rms_norm_eps;

    try st.pager.ensureRangeAllVisits(0, seq_pos, 1);

    const hidden = try a.alloc(f32, H);
    defer a.free(hidden);
    const emb_f32 = try a.alloc(f32, H);
    defer a.free(emb_f32);
    const emb_row = m.embed_table[@as(usize, token_id) * H ..][0..H];
    for (0..H) |h| emb_f32[h] = @floatCast(layer0.f16BitsToF64(emb_row[h]));
    layer0.evalRmsNormF64(emb_f32, null, m.embed_norm_w, 1, H, eps, hidden, null);

    const block_states = try a.alloc(f32, 16 * H);
    defer a.free(block_states);
    const prev_blocks = try a.alloc(f32, 16 * H);
    defer a.free(prev_blocks);
    const pre_hidden = try a.alloc(f32, H);
    defer a.free(pre_hidden);
    const prev_hidden = try a.alloc(f32, H);
    defer a.free(prev_hidden);
    const messages = try a.alloc(f32, 4 * H);
    defer a.free(messages);
    const ar_qkv = try a.alloc(f32, 3 * H);
    defer a.free(ar_qkv);
    const residual = try a.alloc(f32, H);
    defer a.free(residual);

    const hq = try a.alloc(u16, H);
    defer a.free(hq);
    const hk = try a.alloc(u16, H);
    defer a.free(hk);
    const hv = try a.alloc(u16, H);
    defer a.free(hv);
    const gated = try a.alloc(f32, H);
    defer a.free(gated);
    const q_raw = try a.alloc(u16, q_ch);
    defer a.free(q_raw);
    const k_raw = try a.alloc(u16, kv_ch);
    defer a.free(k_raw);
    const v_raw = try a.alloc(u16, kv_ch);
    defer a.free(v_raw);
    const gate_raw = try a.alloc(u16, q_ch);
    defer a.free(gate_raw);
    const rel_raw = try a.alloc(u16, nh * cfg.d_rel);
    defer a.free(rel_raw);
    const sinks = try a.alloc(f32, nh);
    defer a.free(sinks);
    const dyn_k = try a.alloc(f32, nkv * 4);
    defer a.free(dyn_k);
    const dyn_v = try a.alloc(f32, nkv * 4);
    defer a.free(dyn_v);
    const attn_out = try a.alloc(u16, q_ch);
    defer a.free(attn_out);
    const o_out = try a.alloc(u16, H);
    defer a.free(o_out);
    const post_attn = try a.alloc(f32, H);
    defer a.free(post_attn);
    const mlp_ar = try a.alloc(f32, H);
    defer a.free(mlp_ar);
    const ln2 = try a.alloc(u16, H);
    defer a.free(ln2);
    const topk_ids = try a.alloc(u32, cfg.num_experts_per_tok);
    defer a.free(topk_ids);
    const topk_wts = try a.alloc(f32, cfg.num_experts_per_tok);
    defer a.free(topk_wts);
    const gu = try a.alloc(u16, 2 * cfg.intermediate_size);
    defer a.free(gu);
    const swi = try a.alloc(u16, cfg.intermediate_size);
    defer a.free(swi);
    const exp_outs = try a.alloc(u16, cfg.num_experts_per_tok * H);
    defer a.free(exp_outs);
    const moe_acc = try a.alloc(f32, H);
    defer a.free(moe_acc);
    const post_mlp = try a.alloc(f32, H);
    defer a.free(post_mlp);

    var n_blocks: usize = 0;
    var n_pre: usize = 0;
    var n_prev: usize = 0;

    for (PagerMod.VISIT_TABLE, 0..) |ve, v| {
        const l = ve.layer_idx;
        const lay = &m.layers[l];
        if (v == cfg.loop_start) {
            n_pre = n_blocks;
            @memcpy(pre_hidden, hidden);
        }
        if (ve.has_msgs and l == cfg.loop_start) {
            n_prev = if (n_blocks > n_pre + 1) (n_blocks - n_pre - 1) else 0;
            @memcpy(prev_hidden, hidden);
            for (0..n_prev) |b| {
                @memcpy(prev_blocks[b * H ..][0..H], block_states[(n_pre + 1 + b) * H ..][0..H]);
            }
            @memcpy(hidden, pre_hidden);
            n_blocks = n_pre;
        }
        if (ve.tap_slot != PagerMod.TAP_NONE) {
            for (0..H) |h| out_taps_bf16[@as(usize, ve.tap_slot) * H + h] = f32ToBf16RtneBits(hidden[h]);
        }
        if (ve.has_msgs) {
            try layer0.evalAttnResF64(a, prev_blocks[0 .. n_prev * H], prev_hidden, m.msg_queries[l - cfg.loop_start], null, 1, n_prev, 4, H, eps, messages, null);
        }

        // Stage A
        if (l == 0) {
            layer0.evalRmsNormF64(hidden, null, lay.attn_norm_w[0..H], 1, H, eps, null, hq);
            @memcpy(hk, hq);
            @memcpy(hv, hq);
        } else {
            const g_ar: usize = if (lay.is_sliding) 1 else 3;
            try layer0.evalAttnResF64(a, block_states[0 .. n_blocks * H], hidden, lay.attn_ar_q, null, 1, n_blocks, g_ar, H, eps, ar_qkv[0 .. g_ar * H], null);
            if (!ve.has_msgs) {
                layer0.evalRmsNormF64(ar_qkv[0..H], null, lay.attn_norm_w[0..H], 1, H, eps, null, hq);
                if (g_ar == 3) {
                    layer0.evalRmsNormF64(ar_qkv[H .. 2 * H], null, lay.attn_norm_w[H .. 2 * H], 1, H, eps, null, hk);
                    layer0.evalRmsNormF64(ar_qkv[2 * H .. 3 * H], null, lay.attn_norm_w[2 * H .. 3 * H], 1, H, eps, null, hv);
                } else {
                    @memcpy(hk, hq);
                    @memcpy(hv, hq);
                }
            } else {
                const wd = lay.qkv_msg_wd.?;
                const wf = lay.qkv_msg_wf.?;
                const wg = lay.qkv_msg_wg.?;
                const wd_s = cfg.loop_gate_rank * 2 * H;
                const wf_s = H * cfg.loop_gate_rank;
                const dsts = [3][]u16{ hq, hk, hv };
                for (0..3) |s| {
                    const x_slot: usize = if (lay.is_sliding) 0 else s;
                    try layer0.evalMsgGateF64(
                        a,
                        ar_qkv[x_slot * H ..][0..H],
                        messages[s * H ..][0..H],
                        wd[s * wd_s ..][0..wd_s],
                        wf[s * wf_s ..][0..wf_s],
                        wg[s * wf_s ..][0..wf_s],
                        1,
                        H,
                        cfg.loop_gate_rank,
                        eps,
                        gated,
                    );
                    layer0.evalRmsNormF64(gated, null, lay.attn_norm_w[x_slot * H ..][0..H], 1, H, eps, null, dsts[s]);
                }
            }
        }

        // Stage B
        layer0.evalDenseGemvF64(hq, lay.w_q, 1, q_ch, H, q_raw, null);
        layer0.evalDenseGemvF64(hk, lay.w_k, 1, kv_ch, H, k_raw, null);
        layer0.evalDenseGemvF64(hv, lay.w_v, 1, kv_ch, H, v_raw, null);
        layer0.evalDenseGemvF64(hq, lay.w_gate, 1, q_ch, H, gate_raw, null);
        layer0.evalDenseGemvF64(hq, lay.w_rel, 1, nh * cfg.d_rel, H, rel_raw, null);
        layer0.evalDenseGemvF64(hq, lay.w_sink, 1, nh, H, null, sinks);
        if (!lay.is_sliding) {
            layer0.evalDenseGemvF64(hk, lay.w_dyn_k.?, 1, nkv * 4, H, null, dyn_k);
            layer0.evalDenseGemvF64(hv, lay.w_dyn_v.?, 1, nkv * 4, H, null, dyn_v);
        }

        // Stage C1 + C2 + C3
        try evalKvPrepPagedF64(
            a,
            &st.pager,
            v,
            0,
            k_raw,
            v_raw,
            st.k_states[v],
            st.v_states[v],
            lay.k_conv_w,
            lay.v_conv_w,
            if (lay.is_sliding) null else dyn_k,
            if (lay.is_sliding) null else dyn_v,
            1,
            nkv,
            D,
            !lay.is_sliding,
            seq_pos,
            cfg.qk_l2_clip_threshold,
            eps,
            st.kv_pools[v],
        );
        const max_l = st.pager.maxLogicalBlocksForVisit(v);
        try evalRelAttnPagedF64(
            a,
            st.mode,
            q_raw,
            lay.q_scale,
            rel_raw,
            lay.rel_scale,
            lay.rel_proj_t,
            sinks,
            gate_raw,
            st.pager.kv.host_tables[v][0..max_l],
            st.kv_pools[v],
            PagerMod.BLOCK_SIZE,
            1,
            seq_pos,
            nh,
            nkv,
            D,
            cfg.d_rel,
            cfg.rel_extent,
            ve.window,
            cfg.qk_l2_clip_threshold,
            cfg.rel_l2_clip_threshold,
            cfg.log_scaling_alpha,
            @floatFromInt(cfg.log_scaling_n_floor),
            attn_out,
        );

        // Stage D1 + D2
        layer0.evalDenseGemvF64(attn_out, lay.w_o, 1, H, q_ch, o_out, null);
        evalSconvSingleStepF64(null, o_out, st.attn_states[v], lay.post_attn_conv_w, null, H, 1, false, seq_pos, post_attn);
        if (lay.is_boundary) {
            @memcpy(block_states[n_blocks * H ..][0..H], hidden);
            @memcpy(residual, post_attn);
            n_blocks += 1;
        } else {
            for (0..H) |h| residual[h] = hidden[h] + post_attn[h];
        }

        // Stage D3
        try layer0.evalAttnResF64(a, block_states[0 .. n_blocks * H], residual, lay.mlp_ar_q, if (!ve.has_msgs) lay.post_attn_norm_w else null, 1, n_blocks, 1, H, eps, mlp_ar, if (!ve.has_msgs) ln2 else null);
        if (ve.has_msgs) {
            try layer0.evalMsgGateF64(a, mlp_ar, messages[3 * H ..][0..H], lay.mlp_msg_wd.?, lay.mlp_msg_wf.?, lay.mlp_msg_wg.?, 1, H, cfg.loop_gate_rank, eps, gated);
            layer0.evalRmsNormF64(gated, null, lay.post_attn_norm_w, 1, H, eps, null, ln2);
        }

        // Stage D4 + E + E5
        try layer0.evalRouterTopK8F64(a, ln2, lay.w_router, lay.router_bias, 1, H, cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.route_scale, topk_ids, topk_wts);
        for (0..cfg.num_experts_per_tok) |ek| {
            const eid = topk_ids[ek] % EXPERT_MOD;
            const exp = &m.experts[eid];
            try hi2.evalHi2GemvCpuF64(a, exp.asW13(), ln2, 1, H, 0, 0, abi.HIX2_SEED_COL, gu);
            layer0.evalSoftcappedSwiGluF64(gu, 1, cfg.intermediate_size, cfg.mlp_gate_softcap, cfg.mlp_up_softcap, swi);
            try hi2.evalHi2GemvCpuF64(a, exp.asW2(), swi, 1, cfg.intermediate_size, 0, 0, abi.HIX2_SEED_COL, exp_outs[ek * H ..][0..H]);
        }
        layer0.evalMoeWeightedAccumF64(exp_outs, topk_wts, 1, H, cfg.num_experts_per_tok, moe_acc);
        evalSconvSingleStepF64(moe_acc, null, st.mlp_states[v], lay.post_mlp_conv_w, null, H, 1, false, seq_pos, post_mlp);
        for (0..H) |h| hidden[h] = residual[h] + post_mlp[h];
    }

    // Final AttnRes + RMSNorm -> tap3 + LM head + softcap + argmax
    try layer0.evalAttnResF64(a, block_states[0 .. n_blocks * H], hidden, m.final_ar_q, null, 1, n_blocks, 1, H, eps, mlp_ar, null);
    layer0.evalRmsNormF64(mlp_ar, null, m.final_norm_w, 1, H, eps, gated, hq);
    for (0..H) |h| out_taps_bf16[3 * H + h] = f32ToBf16RtneBits(gated[h]);

    layer0.evalDenseGemvF64(hq, m.lm_head_w, 1, VOCAB_SIZE, H, null, out_logits);
    var best_val: f64 = -std.math.inf(f64);
    var best_idx: u32 = std.math.maxInt(u32);
    for (0..VOCAB_SIZE) |r| {
        const lg = std.math.tanh(@as(f64, @floatCast(out_logits[r])) / SOFTCAP) * SOFTCAP;
        out_logits[r] = @floatCast(lg);
        if (lg > best_val or (lg == best_val and r < best_idx)) {
            best_val = lg;
            best_idx = @intCast(r);
        }
    }
    return best_idx;
}

const Phase2TorchRef = struct {
    in_tok: [NUM_STEPS]u32,
    out_tok: [NUM_STEPS]u32,
    logits: [NUM_STEPS][]f32,
    taps: [NUM_STEPS][]u16,
};

fn loadPhase2TorchRef(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
) !Phase2TorchRef {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(64 * 1024 * 1024));
    defer allocator.free(raw);
    if (raw.len < 24 or !std.mem.eql(u8, raw[0..8], "HIX2P2R1")) return error.InvalidFixture;
    const n_steps = std.mem.readInt(u32, raw[8..12], .little);
    const vocab = std.mem.readInt(u32, raw[12..16], .little);
    const hidden = std.mem.readInt(u32, raw[16..20], .little);
    const n_taps = std.mem.readInt(u32, raw[20..24], .little);
    if (n_steps != NUM_STEPS or vocab != VOCAB_SIZE or hidden != cfg.hidden_size or n_taps != NUM_TAPS) {
        return error.InvalidFixture;
    }

    var res: Phase2TorchRef = undefined;
    var off: usize = 24;
    const lg_bytes = VOCAB_SIZE * @sizeOf(f32);
    const tap_bytes = NUM_TAPS * cfg.hidden_size * @sizeOf(u16);
    var inited: usize = 0;
    errdefer {
        for (0..inited) |i| {
            allocator.free(res.logits[i]);
            allocator.free(res.taps[i]);
        }
    }
    for (0..NUM_STEPS) |s| {
        res.in_tok[s] = std.mem.readInt(u32, raw[off..][0..4], .little);
        res.out_tok[s] = std.mem.readInt(u32, raw[off + 4 ..][0..4], .little);
        off += 8;
        res.logits[s] = try allocator.alloc(f32, VOCAB_SIZE);
        res.taps[s] = try allocator.alloc(u16, NUM_TAPS * cfg.hidden_size);
        inited = s + 1;
        @memcpy(std.mem.sliceAsBytes(res.logits[s]), raw[off .. off + lg_bytes]);
        off += lg_bytes;
        @memcpy(std.mem.sliceAsBytes(res.taps[s]), raw[off .. off + tap_bytes]);
        off += tap_bytes;
    }
    return res;
}

fn testMegakernel48VisitGreedy(
    m: *MegaModel,
    io: std.Io,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    mega_k: hal.KernelDesc,
    out: anytype,
    phase2_dump_acc: *std.ArrayList(u8),
    torch_ref_path: ?[]const u8,
) !void {
    const a = m.allocator;
    const H = cfg.hidden_size;

    const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(m.pkt_buf.host_ptr.?));

    const gpu_logits = try a.alloc(f32, VOCAB_SIZE);
    defer a.free(gpu_logits);
    const gpu_taps = try a.alloc(u16, NUM_TAPS * H);
    defer a.free(gpu_taps);

    // Precompute FP16 and INT8 CPU FP64 oracle steps once before launching the persistent GPU megakernel.
    var fp16_ref_logits: [NUM_STEPS][]f32 = undefined;
    var fp16_ref_taps: [NUM_STEPS][]u16 = undefined;
    var fp16_ref_tokens: [NUM_STEPS]u32 = undefined;
    var int8_ref_logits: [NUM_STEPS][]f32 = undefined;
    var int8_ref_taps: [NUM_STEPS][]u16 = undefined;
    var int8_ref_tokens: [NUM_STEPS]u32 = undefined;
    var alloc_cnt: usize = 0;
    errdefer {
        for (0..alloc_cnt) |i| {
            a.free(fp16_ref_logits[i]);
            a.free(fp16_ref_taps[i]);
            a.free(int8_ref_logits[i]);
            a.free(int8_ref_taps[i]);
        }
    }
    for (0..NUM_STEPS) |s| {
        fp16_ref_logits[s] = try a.alloc(f32, VOCAB_SIZE);
        fp16_ref_taps[s] = try a.alloc(u16, NUM_TAPS * H);
        int8_ref_logits[s] = try a.alloc(f32, VOCAB_SIZE);
        int8_ref_taps[s] = try a.alloc(u16, NUM_TAPS * H);
        alloc_cnt = s + 1;
    }
    alloc_cnt = 0;
    defer for (0..NUM_STEPS) |s| {
        a.free(fp16_ref_logits[s]);
        a.free(fp16_ref_taps[s]);
        a.free(int8_ref_logits[s]);
        a.free(int8_ref_taps[s]);
    };

    {
        var cpu_fp16_st = try CpuState.init(a, .fp16, 160, 2560);
        defer cpu_fp16_st.deinit();
        var cpu_tok: u32 = INIT_TOKEN_ID;
        for (0..NUM_STEPS) |s| {
            const next_t = try runCpu48VisitStepF64(m, &cpu_fp16_st, cpu_tok, s, fp16_ref_logits[s], fp16_ref_taps[s]);
            fp16_ref_tokens[s] = next_t;
            cpu_tok = next_t;
        }
    }
    {
        var cpu_int8_st = try CpuState.init(a, .int8_per32, 160, 2560);
        defer cpu_int8_st.deinit();
        var cpu_tok: u32 = INIT_TOKEN_ID;
        for (0..NUM_STEPS) |s| {
            const next_t = try runCpu48VisitStepF64(m, &cpu_int8_st, cpu_tok, s, int8_ref_logits[s], int8_ref_taps[s]);
            int8_ref_tokens[s] = next_t;
            cpu_tok = next_t;
        }
    }

    const DenseTestCfg = struct { label: []const u8, kv_mode: PagerMod.KvCacheMode, dense_mode: u32 };
    const test_cfgs = [_]DenseTestCfg{
        .{ .label = "fp16", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
        .{ .label = "int8_per32", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
        .{ .label = "w8a16_fp16kv", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
        .{ .label = "w8a16_i8kv", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
    };
    for (test_cfgs) |tcfg| {
        const kv_mode = tcfg.kv_mode;
        try m.resetForKvMode(kv_mode);
        try m.syncBlockTableForRange(0, NUM_STEPS);

        // Reset StepPacket before persistent megakernel launch
        @memset(m.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
        var next_seq: u64 = 1;
        var active = true;
        try m.submitMegakernel(q, sig, mega_k);
        defer if (active) shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);

        var gpu_tok: u32 = INIT_TOKEN_ID;
        for (0..NUM_STEPS) |s| {
            const use_fp16_ref = (tcfg.dense_mode != abi.HIX2_DENSE_MODE_FP16) or (kv_mode == .fp16);
            const c_out_tok = if (use_fp16_ref) fp16_ref_tokens[s] else int8_ref_tokens[s];
            const ref_logits = if (use_fp16_ref) fp16_ref_logits[s] else int8_ref_logits[s];
            const ref_taps = if (use_fp16_ref) fp16_ref_taps[s] else int8_ref_taps[s];

            pkt.seq_pos = @intCast(s);
            pkt.token_id = gpu_tok;
            pkt.kv_mode = @backingInt(kv_mode);
            pkt.dense_mode = tcfg.dense_mode;
            pkt.num_visits = abi.HIX2_NUM_VISITS;
            pkt.vocab_size = VOCAB_SIZE;
            pkt.capture_taps = 1;
            pkt.softcap = SOFTCAP;
            pkt.out_logits_va = m.out_logits_host_buf.va;
            pkt.taps_bf16_va = m.taps_bf16_host_buf.va;
            @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);

            const doorbell_id = next_seq;
            next_seq += 1;
            writeRingDoorbell(pkt, doorbell_id);
            try pollRingComplete(pkt, doorbell_id, 10_000_000_000);

            const g_out_tok = pkt.out_token_id;
            const cyc = pkt.step_cycles;
            asm volatile ("lfence" ::: .{ .memory = true });
            @memcpy(std.mem.sliceAsBytes(gpu_logits), m.out_logits_host_buf.host_ptr.?[0 .. VOCAB_SIZE * @sizeOf(f32)]);
            @memcpy(std.mem.sliceAsBytes(gpu_taps), m.taps_bf16_host_buf.host_ptr.?[0 .. NUM_TAPS * H * @sizeOf(u16)]);

            const lg_st = layer0.compareF32(gpu_logits, ref_logits);
            const tap_st = compareBf16(gpu_taps, ref_taps);
            const t0 = compareBf16(gpu_taps[0..H], ref_taps[0..H]);
            const t1 = compareBf16(gpu_taps[H .. 2 * H], ref_taps[H .. 2 * H]);
            const t2 = compareBf16(gpu_taps[2 * H .. 3 * H], ref_taps[2 * H .. 3 * H]);
            const t3 = compareBf16(gpu_taps[3 * H .. 4 * H], ref_taps[3 * H .. 4 * H]);
            if (tcfg.dense_mode == abi.HIX2_DENSE_MODE_W8A16) {
                const cos_sim = cosineSimilarityF32(gpu_logits, ref_logits);
                try out.print("[PASS] megakernel_48v ({s}, step={d}): in_tok={d} out_tok={d} (cpu={d}) cos_sim={d:.6} logits_rel_l2={e:.3} taps_rel_l2={e:.3} (tap0={e:.3} tap1={e:.3} tap2={e:.3} tap3={e:.3}) cycles={d}\n", .{
                    tcfg.label, s, gpu_tok, g_out_tok, c_out_tok, cos_sim, lg_st.rel_l2, tap_st.rel_l2, t0.rel_l2, t1.rel_l2, t2.rel_l2, t3.rel_l2, cyc,
                });
                try out.flush();
                const max_l2: f64 = if (kv_mode == .fp16) 6.0e-2 else 6.5e-2;
                if (g_out_tok != c_out_tok or cos_sim < 0.998 or lg_st.rel_l2 > max_l2) {
                    try out.print("       [FAIL {s}] cos_sim={d:.6} (<0.998) logits_rel_l2={e:.3} (>{e:.1})\n", .{
                        tcfg.label, cos_sim, lg_st.rel_l2, max_l2,
                    });
                    try out.flush();
                    return error.VerificationFailed;
                }
            } else {
                try out.print("[PASS] megakernel_48v ({s}, step={d}): in_tok={d} out_tok={d} (cpu={d}) logits_rel_l2={e:.3} taps_rel_l2={e:.3} (tap0={e:.3} tap1={e:.3}) cycles={d}\n", .{
                    tcfg.label, s, gpu_tok, g_out_tok, c_out_tok, lg_st.rel_l2, tap_st.rel_l2, t0.rel_l2, t1.rel_l2, cyc,
                });
                try out.flush();
                const tap0_lim: f64 = if (kv_mode == .fp16) 2.5e-3 else 3.0e-3;
                const tap1_lim: f64 = if (kv_mode == .fp16) 5.0e-3 else 1.2e-2;
                const full_lim: f64 = if (kv_mode == .fp16) 1.0e-2 else 2.0e-2;
                if (g_out_tok != c_out_tok or t0.rel_l2 > tap0_lim or t1.rel_l2 > tap1_lim or lg_st.rel_l2 > full_lim or tap_st.rel_l2 > full_lim) {
                    try out.print("       [FAIL tap breakdown] tap0={e:.3} tap1={e:.3} tap2={e:.3} tap3={e:.3}\n", .{
                        t0.rel_l2, t1.rel_l2, t2.rel_l2, t3.rel_l2,
                    });
                    try out.flush();
                    return error.VerificationFailed;
                }
                if (kv_mode == .int8_per32) {
                    const unq_st = layer0.compareF32(gpu_logits, fp16_ref_logits[s]);
                    try out.print("       int8_vs_fp16_unq: out_tok={d} (fp16={d}) logits_rel_l2={e:.3}\n", .{
                        g_out_tok, fp16_ref_tokens[s], unq_st.rel_l2,
                    });
                    try out.flush();
                    if (g_out_tok != fp16_ref_tokens[s] or unq_st.rel_l2 > 3.0e-2) return error.VerificationFailed;
                }

                try phase2_dump_acc.appendSlice(a, std.mem.asBytes(&g_out_tok));
                try phase2_dump_acc.appendSlice(a, std.mem.sliceAsBytes(gpu_logits));
                try phase2_dump_acc.appendSlice(a, std.mem.sliceAsBytes(gpu_taps));
            }
            gpu_tok = g_out_tok;
        }

        shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);
        active = false;
    }

    // PyTorch fixture comparison for FP16 mode if supplied
    if (torch_ref_path) |trp| {
        const tref = try loadPhase2TorchRef(a, io, trp);
        defer for (0..NUM_STEPS) |s| {
            a.free(tref.logits[s]);
            a.free(tref.taps[s]);
        };
        const lg_stride = @sizeOf(u32) + VOCAB_SIZE * @sizeOf(f32) + NUM_TAPS * H * @sizeOf(u16);
        for (0..NUM_STEPS) |s| {
            const base = s * lg_stride;
            const g_tok = std.mem.readInt(u32, phase2_dump_acc.items[base..][0..4], .little);
            @memcpy(std.mem.sliceAsBytes(gpu_logits), phase2_dump_acc.items[base + 4 .. base + 4 + VOCAB_SIZE * @sizeOf(f32)]);
            @memcpy(std.mem.sliceAsBytes(gpu_taps), phase2_dump_acc.items[base + 4 + VOCAB_SIZE * @sizeOf(f32) .. base + lg_stride]);
            const lg_st = layer0.compareF32(gpu_logits, tref.logits[s]);
            const tp_st = compareBf16(gpu_taps, tref.taps[s]);
            const t0 = compareBf16(gpu_taps[0..H], tref.taps[s][0..H]);
            const t1 = compareBf16(gpu_taps[H .. 2 * H], tref.taps[s][H .. 2 * H]);
            try out.print("[PASS] torch_phase2_ref (step={d}): out_tok={d} (torch={d}) logits_rel_l2={e:.3} taps_rel_l2={e:.3} (tap0={e:.3} tap1={e:.3})\n", .{
                s, g_tok, tref.out_tok[s], lg_st.rel_l2, tp_st.rel_l2, t0.rel_l2, t1.rel_l2,
            });
            try out.flush();
            if (g_tok != tref.out_tok[s] or t0.rel_l2 > 3.5e-3 or t1.rel_l2 > 7.0e-3 or lg_st.rel_l2 > 1.2e-2 or tp_st.rel_l2 > 1.2e-2) {
                const t2 = compareBf16(gpu_taps[2 * H .. 3 * H], tref.taps[s][2 * H .. 3 * H]);
                const t3 = compareBf16(gpu_taps[3 * H .. 4 * H], tref.taps[s][3 * H .. 4 * H]);
                try out.print("       [FAIL torch tap breakdown] tap0={e:.3} tap1={e:.3} tap2={e:.3} tap3={e:.3}\n", .{
                    t0.rel_l2, t1.rel_l2, t2.rel_l2, t3.rel_l2,
                });
                try out.flush();
                return error.VerificationFailed;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Test C: ctx=2048 48-Visit ITL Benchmark (Persistent Megakernel vs Per-Op AQL)
// ---------------------------------------------------------------------------

fn runSeqAqlDecodeStep(
    m: *MegaModel,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase2Kernels,
    seq_pos: u32,
    kv_mode: PagerMod.KvCacheMode,
    ids_host: []u32,
) !void {
    const st = &m.state_struct;
    const H = st.hidden_size;
    const nh = st.num_heads;
    const nkv = st.num_kv_heads;
    const D = st.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const rel_ch = nh * st.d_rel;
    const qkv_msg_wd_stride = st.gate_rank * (2 * H) * @sizeOf(u16);
    const qkv_msg_wf_stride = H * st.gate_rank * @sizeOf(f32);

    var n_blocks: u32 = 0;
    var n_pre: u32 = 0;
    var n_prev: u32 = 0;

    for (PagerMod.VISIT_TABLE, 0..) |ve, v| {
        const lay = &m.layer_descs[ve.layer_idx];
        const vis = &m.visit_descs[v];

        if (v == cfg.loop_start) n_pre = n_blocks;
        if (ve.has_msgs and ve.layer_idx == cfg.loop_start) {
            n_prev = if (n_blocks > n_pre + 1) (n_blocks - n_pre - 1) else 0;
            n_blocks = n_pre;
        }
        if (ve.has_msgs) {
            const msg_ar = abi.Hix2AttnResArgs{
                .block_states_va = st.prev_blocks_va,
                .partial_va = st.prev_hidden_va,
                .query_va = vis.msg_query_va,
                .norm_w_va = 0,
                .out_f32_va = st.messages_va,
                .out_f16_va = 0,
                .m_tokens = 1,
                .n_blocks = n_prev,
                .num_queries = 4,
                .hidden_size = H,
                .eps = st.rms_eps,
                .pad = 0,
            };
            try m.device.submitKernel(q, k.attn_res, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&msg_ar), null);
        }

        // Stage A
        if (ve.layer_idx == 0) {
            const rn = abi.Hix2RmsNormArgs{
                .x0_va = st.hidden_va,
                .x1_va = 0,
                .weight_va = lay.attn_norm_w_va,
                .out_f16_va = st.hq_va,
                .out_f32_va = 0,
                .m_tokens = 1,
                .hidden_size = H,
                .eps = st.rms_eps,
                .pad = 0,
            };
            try m.device.submitKernel(q, k.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rn), null);
        } else {
            const g_ar: u32 = if (lay.is_sliding != 0) 1 else 3;
            const ar_a = abi.Hix2AttnResArgs{
                .block_states_va = st.block_states_va,
                .partial_va = st.hidden_va,
                .query_va = lay.attn_ar_q_va,
                .norm_w_va = if (ve.has_msgs) 0 else lay.attn_norm_w_va,
                .out_f32_va = st.ar_qkv_va,
                .out_f16_va = if (ve.has_msgs) 0 else st.hq_va,
                .m_tokens = 1,
                .n_blocks = n_blocks,
                .num_queries = g_ar,
                .hidden_size = H,
                .eps = st.rms_eps,
                .pad = 0,
            };
            try m.device.submitKernel(q, k.attn_res, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ar_a), null);
            if (ve.has_msgs) {
                const dsts = [3]u64{ st.hq_va, st.hk_va, st.hv_va };
                for (0..3) |s| {
                    const x_slot: u64 = if (lay.is_sliding != 0) 0 else @intCast(s);
                    const dn = abi.Hix2MsgGateDownArgs{
                        .hidden_va = st.ar_qkv_va + x_slot * H * @sizeOf(f32),
                        .msg_va = st.messages_va + @as(u64, s) * H * @sizeOf(f32),
                        .w_down_va = lay.qkv_msg_wd_va + @as(u64, s) * qkv_msg_wd_stride,
                        .g_low_va = st.msg_glow_va,
                        .m_tokens = 1,
                        .hidden_size = H,
                        .gate_rank = st.gate_rank,
                        .eps = st.rms_eps,
                    };
                    try m.device.submitKernel(q, k.msg_gate_down, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dn), null);
                    const mx = abi.Hix2MsgGateMixArgs{
                        .hidden_va = st.ar_qkv_va + x_slot * H * @sizeOf(f32),
                        .msg_va = st.messages_va + @as(u64, s) * H * @sizeOf(f32),
                        .g_low_va = st.msg_glow_va,
                        .w_forget_va = lay.qkv_msg_wf_va + @as(u64, s) * qkv_msg_wf_stride,
                        .w_msg_va = lay.qkv_msg_wg_va + @as(u64, s) * qkv_msg_wf_stride,
                        .out_f32_va = st.gated_va,
                        .m_tokens = 1,
                        .hidden_size = H,
                        .gate_rank = st.gate_rank,
                        .pad = 0,
                    };
                    try m.device.submitKernel(q, k.msg_gate_mix, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mx), null);
                    const rn = abi.Hix2RmsNormArgs{
                        .x0_va = st.gated_va,
                        .x1_va = 0,
                        .weight_va = lay.attn_norm_w_va + x_slot * H * @sizeOf(f32),
                        .out_f16_va = dsts[s],
                        .out_f32_va = 0,
                        .m_tokens = 1,
                        .hidden_size = H,
                        .eps = st.rms_eps,
                        .pad = 0,
                    };
                    try m.device.submitKernel(q, k.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rn), null);
                }
            }
        }

        const one_stream = (!ve.has_msgs) and (lay.is_sliding != 0);
        const hq_va = st.hq_va;
        const hk_va = if (one_stream) st.hq_va else if (!ve.has_msgs) (st.hq_va + H * @sizeOf(u16)) else st.hk_va;
        const hv_va = if (one_stream) st.hq_va else if (!ve.has_msgs) (st.hq_va + 2 * H * @sizeOf(u16)) else st.hv_va;

        // Stage B
        const gemvs = [_]struct { x: u64, w: u64, out_f16: u64, out_f32: u64, rows: u32, slc: u32 }{
            .{ .x = hq_va, .w = lay.w_q_va, .out_f16 = st.q_raw_va, .out_f32 = 0, .rows = q_ch, .slc = 1 },
            .{ .x = hk_va, .w = lay.w_k_va, .out_f16 = st.k_raw_va, .out_f32 = 0, .rows = kv_ch, .slc = 1 },
            .{ .x = hv_va, .w = lay.w_v_va, .out_f16 = st.v_raw_va, .out_f32 = 0, .rows = kv_ch, .slc = 1 },
            .{ .x = hq_va, .w = lay.w_gate_va, .out_f16 = st.gate_raw_va, .out_f32 = 0, .rows = q_ch, .slc = 1 },
            .{ .x = hq_va, .w = lay.w_rel_va, .out_f16 = st.rel_raw_va, .out_f32 = 0, .rows = rel_ch, .slc = 1 },
            .{ .x = hq_va, .w = lay.w_sink_va, .out_f16 = 0, .out_f32 = st.sinks_va, .rows = nh, .slc = 0 },
        };
        for (gemvs) |g| {
            const ga = abi.Hix2DenseGemvArgs{
                .x_va = g.x,
                .w_va = g.w,
                .out_f16_va = g.out_f16,
                .out_f32_va = g.out_f32,
                .m_tokens = 1,
                .n_rows = g.rows,
                .k_cols = H,
                .use_slc = g.slc,
            };
            try m.device.submitKernel(q, k.dense_gemv, .{ (g.rows + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&ga), null);
        }
        if (lay.is_sliding == 0) {
            const dka = abi.Hix2DenseGemvArgs{ .x_va = hk_va, .w_va = lay.w_dyn_k_va, .out_f16_va = 0, .out_f32_va = st.dyn_k_va, .m_tokens = 1, .n_rows = nkv * 4, .k_cols = H, .use_slc = 0 };
            const dva = abi.Hix2DenseGemvArgs{ .x_va = hv_va, .w_va = lay.w_dyn_v_va, .out_f16_va = 0, .out_f32_va = st.dyn_v_va, .m_tokens = 1, .n_rows = nkv * 4, .k_cols = H, .use_slc = 0 };
            try m.device.submitKernel(q, k.dense_gemv, .{ (nkv * 4 + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dka), null);
            try m.device.submitKernel(q, k.dense_gemv, .{ (nkv * 4 + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dva), null);
        }

        // Stage C1 + C2 + C3
        const kp = abi.Hix2KvPrepPagedArgs{
            .k_raw_va = st.k_raw_va,
            .v_raw_va = st.v_raw_va,
            .k_state_va = vis.k_state_va,
            .v_state_va = vis.v_state_va,
            .k_w_va = lay.k_conv_w_va,
            .v_w_va = lay.v_conv_w_va,
            .dyn_k_va = st.dyn_k_va,
            .dyn_v_va = st.dyn_v_va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = vis.block_table_va,
            .m_tokens = 1,
            .num_kv_heads = nkv,
            .head_dim = D,
            .is_dynamic = if (lay.is_sliding == 0) 1 else 0,
            .seq_pos = seq_pos,
            .window = ve.window,
            .kv_mode = @backingInt(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .qk_clip = st.qk_clip,
            .rms_eps = st.rms_eps,
        };
        try m.device.submitKernel(q, k.kv_prep_paged, .{ nkv, 1, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kp), null);

        const lo_tok: u32 = if (ve.window > 0 and seq_pos >= ve.window) (seq_pos - ve.window + 1) else 0;
        const split_kv_u32: u32 = computeSplitKv(seq_pos, ve.window);
        const base_lo: u32 = (lo_tok / split_kv_u32) * split_kv_u32;
        const num_splits: u32 = if (seq_pos >= base_lo) ((seq_pos - base_lo) / split_kv_u32 + 1) else 1;
        if (num_splits > st.max_splits) return error.OutOfMemory;
        const sp = abi.Hix2RelAttnSplitArgs{
            .q_raw_va = st.q_raw_va,
            .q_scale_va = lay.q_scale_va,
            .rel_raw_va = st.rel_raw_va,
            .rel_scale_va = lay.rel_scale_va,
            .rel_proj_t_va = lay.rel_proj_t_va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = vis.block_table_va,
            .split_m_va = st.split_m_va,
            .split_l_va = st.split_l_va,
            .split_o_va = st.split_o_va,
            .m_tokens = 1,
            .seq_pos = seq_pos,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = st.d_rel,
            .rel_extent = st.rel_extent,
            .window = ve.window,
            .kv_mode = @backingInt(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .split_kv = split_kv_u32,
            .num_splits = num_splits,
            .qk_clip = st.qk_clip,
            .rel_clip = st.rel_clip,
            .log_alpha = st.log_alpha,
            .log_n_floor = st.log_n_floor,
        };
        try m.device.submitKernel(q, k.rel_attn_split, .{ nh, num_splits, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sp), null);

        const rd = abi.Hix2RelAttnReduceArgs{
            .split_m_va = st.split_m_va,
            .split_l_va = st.split_l_va,
            .split_o_va = st.split_o_va,
            .sinks_va = st.sinks_va,
            .gate_raw_va = st.gate_raw_va,
            .out_va = st.attn_out_va,
            .m_tokens = 1,
            .num_heads = nh,
            .head_dim = D,
            .num_splits = num_splits,
        };
        try m.device.submitKernel(q, k.rel_attn_reduce, .{ nh, 1, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&rd), null);

        // Stage D1 + D2
        const oa = abi.Hix2DenseGemvArgs{ .x_va = st.attn_out_va, .w_va = lay.w_o_va, .out_f16_va = st.o_out_va, .out_f32_va = 0, .m_tokens = 1, .n_rows = H, .k_cols = q_ch, .use_slc = 1 };
        try m.device.submitKernel(q, k.dense_gemv, .{ (H + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&oa), null);

        const sc1 = abi.Hix2SconvArgs{ .x_va = st.o_out_va, .state_va = vis.attn_state_va, .weight_va = lay.post_attn_conv_w_va, .dyn_w_va = 0, .out_f32_va = st.post_attn_va, .m_tokens = 1, .channels = H, .num_heads = 1, .is_dynamic = 0, .x_is_f16 = 1, .seq_pos = seq_pos };
        try m.device.submitKernel(q, k.sconv, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc1), null);

        if (lay.is_boundary != 0) n_blocks += 1;
        const partial_va = if (lay.is_boundary != 0) st.post_attn_va else st.hidden_va;

        // Stage D3
        const mlp_ar = abi.Hix2AttnResArgs{
            .block_states_va = st.block_states_va,
            .partial_va = partial_va,
            .query_va = lay.mlp_ar_q_va,
            .norm_w_va = if (ve.has_msgs) 0 else lay.post_attn_norm_w_va,
            .out_f32_va = st.ar_qkv_va,
            .out_f16_va = if (ve.has_msgs) 0 else st.ln2_va,
            .m_tokens = 1,
            .n_blocks = n_blocks,
            .num_queries = 1,
            .hidden_size = H,
            .eps = st.rms_eps,
            .pad = 0,
        };
        try m.device.submitKernel(q, k.attn_res, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mlp_ar), null);
        if (ve.has_msgs) {
            const dn = abi.Hix2MsgGateDownArgs{ .hidden_va = st.ar_qkv_va, .msg_va = st.messages_va + 3 * H * @sizeOf(f32), .w_down_va = lay.mlp_msg_wd_va, .g_low_va = st.msg_glow_va, .m_tokens = 1, .hidden_size = H, .gate_rank = st.gate_rank, .eps = st.rms_eps };
            const mx = abi.Hix2MsgGateMixArgs{ .hidden_va = st.ar_qkv_va, .msg_va = st.messages_va + 3 * H * @sizeOf(f32), .g_low_va = st.msg_glow_va, .w_forget_va = lay.mlp_msg_wf_va, .w_msg_va = lay.mlp_msg_wg_va, .out_f32_va = st.gated_va, .m_tokens = 1, .hidden_size = H, .gate_rank = st.gate_rank, .pad = 0 };
            const rn = abi.Hix2RmsNormArgs{ .x0_va = st.gated_va, .x1_va = 0, .weight_va = lay.post_attn_norm_w_va, .out_f16_va = st.ln2_va, .out_f32_va = 0, .m_tokens = 1, .hidden_size = H, .eps = st.rms_eps, .pad = 0 };
            try m.device.submitKernel(q, k.msg_gate_down, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dn), null);
            try m.device.submitKernel(q, k.msg_gate_mix, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mx), null);
            try m.device.submitKernel(q, k.rms_norm, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rn), null);
        }

        // Stage D4 + E
        const rtr = abi.Hix2RouterTopK8Args{ .x_va = st.ln2_va, .w_router_va = lay.w_router_va, .bias_va = lay.router_bias_va, .out_ids_va = st.router_ids_va, .out_weights_va = st.router_wts_va, .m_tokens = 1, .hidden_size = H, .num_experts = st.num_experts, .top_k = st.top_k, .route_scale = st.route_scale, .pad = 0 };
        try m.device.submitKernel(q, k.router, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rtr), sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);
        try m.device.copyD2H(std.mem.sliceAsBytes(ids_host), m.arena.buf, @intCast(st.router_ids_va - m.arena.buf.va));

        for (0..st.top_k) |ek| {
            const eid = ids_host[ek] % EXPERT_MOD;
            const pe = &m.packed_experts[eid];
            const fw1 = abi.Hix2FwhtScaleArgs{ .x_va = st.ln2_va, .inv_col_scale_va = pe.desc_w13.inv_col_scale_va, .y_va = st.x_rot_va, .m_tokens = 1, .k_local = pe.desc_w13.k_pad, .k_pad = pe.desc_w13.k_pad, .act_offset = 0, .col_off = 0, .seed = abi.HIX2_SEED_COL };
            try m.device.submitKernel(q, k.fwht_scale, .{ (pe.desc_w13.k_pad / 128 + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&fw1), null);
            const gm1 = abi.Hix2GemvArgs{ .x_rot_va = st.x_rot_va, .w_i3_va = pe.desc_w13.w_i3_va, .w_i4_va = pe.desc_w13.w_i4_va, .w_i2_va = pe.desc_w13.w_i2_va, .row_scale_va = pe.desc_w13.row_scale_va, .row_id_va = pe.desc_w13.row_id_va, .cb2_va = pe.desc_w13.cb2_va, .cb4_va = pe.desc_w13.cb4_va, .out_va = st.gu_va, .cb3_pack = pe.desc_w13.cb3_pack, .m_tokens = 1, .r_total = pe.desc_w13.r_total, .c3 = pe.desc_w13.c3, .c4 = pe.desc_w13.c4, .c2 = pe.desc_w13.c2, .k_pad = pe.desc_w13.k_pad };
            const gm1_gx = ((pe.desc_w13.c3 + 63) / 64) + ((pe.desc_w13.c4 + 63) / 64) + ((pe.desc_w13.c2 + 63) / 64);
            try m.device.submitKernel(q, k.hi2_gemv, .{ gm1_gx, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gm1), null);
            const sw = abi.Hix2SwiGluArgs{ .gate_up_va = st.gu_va, .out_va = st.swi_va, .n_rows = 1, .inter_size = st.intermediate_size, .gate_cap = st.gate_cap, .up_cap = st.up_cap };
            try m.device.submitKernel(q, k.swiglu, .{ (st.intermediate_size + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw), null);
            const fw2 = abi.Hix2FwhtScaleArgs{ .x_va = st.swi_va, .inv_col_scale_va = pe.desc_w2.inv_col_scale_va, .y_va = st.x_rot_va, .m_tokens = 1, .k_local = pe.desc_w2.k_pad, .k_pad = pe.desc_w2.k_pad, .act_offset = 0, .col_off = 0, .seed = abi.HIX2_SEED_COL };
            try m.device.submitKernel(q, k.fwht_scale, .{ (pe.desc_w2.k_pad / 128 + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&fw2), null);
            const gm2 = abi.Hix2GemvArgs{ .x_rot_va = st.x_rot_va, .w_i3_va = pe.desc_w2.w_i3_va, .w_i4_va = pe.desc_w2.w_i4_va, .w_i2_va = pe.desc_w2.w_i2_va, .row_scale_va = pe.desc_w2.row_scale_va, .row_id_va = pe.desc_w2.row_id_va, .cb2_va = pe.desc_w2.cb2_va, .cb4_va = pe.desc_w2.cb4_va, .out_va = st.expert_outs_va + @as(u64, ek) * H * @sizeOf(u16), .cb3_pack = pe.desc_w2.cb3_pack, .m_tokens = 1, .r_total = pe.desc_w2.r_total, .c3 = pe.desc_w2.c3, .c4 = pe.desc_w2.c4, .c2 = pe.desc_w2.c2, .k_pad = pe.desc_w2.k_pad };
            const gm2_gx = ((pe.desc_w2.c3 + 63) / 64) + ((pe.desc_w2.c4 + 63) / 64) + ((pe.desc_w2.c2 + 63) / 64);
            try m.device.submitKernel(q, k.hi2_gemv, .{ gm2_gx, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gm2), null);
        }

        const ma = abi.Hix2MoeAccumArgs{ .expert_outs_va = st.expert_outs_va, .topk_weights_va = st.router_wts_va, .out_f32_va = st.moe_acc_va, .m_tokens = 1, .hidden_size = H, .top_k = st.top_k, .pad = 0 };
        try m.device.submitKernel(q, k.moe_accum, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ma), null);

        const sc2 = abi.Hix2SconvArgs{ .x_va = st.moe_acc_va, .state_va = vis.mlp_state_va, .weight_va = lay.post_mlp_conv_w_va, .dyn_w_va = 0, .out_f32_va = st.hidden_va, .m_tokens = 1, .channels = H, .num_heads = 1, .is_dynamic = 0, .x_is_f16 = 0, .seq_pos = seq_pos };
        try m.device.submitKernel(q, k.sconv, .{ (H + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc2), null);
    }

    const fin_ar = abi.Hix2AttnResArgs{ .block_states_va = st.block_states_va, .partial_va = st.hidden_va, .query_va = st.final_ar_q_va, .norm_w_va = st.final_norm_w_va, .out_f32_va = st.ar_qkv_va, .out_f16_va = st.hq_va, .m_tokens = 1, .n_blocks = n_blocks, .num_queries = 1, .hidden_size = H, .eps = st.rms_eps, .pad = 0 };
    try m.device.submitKernel(q, k.attn_res, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fin_ar), null);
    const lmh = abi.Hix2DenseGemvArgs{ .x_va = st.hq_va, .w_va = st.lm_head_w_va, .out_f16_va = 0, .out_f32_va = m.out_logits_slice.va, .m_tokens = 1, .n_rows = VOCAB_SIZE, .k_cols = H, .use_slc = 1 };
    try m.device.submitKernel(q, k.dense_gemv, .{ (VOCAB_SIZE + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&lmh), sig);
    try m.device.waitSignal(q, sig, 10_000_000_000);
}

fn benchItlSpeedupCtx2048(
    m: *MegaModel,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase2Kernels,
    out: anytype,
) !void {
    const ctx_len: usize = 2048;
    const n_mega_warmup: usize = 2;
    const n_mega_iters: usize = 10;
    const n_seq_iters: usize = 5;

    try m.resetForKvMode(.fp16);
    try m.syncBlockTableForRange(0, ctx_len + n_mega_warmup + n_mega_iters + 4);

    // Populate initial KV pool slices with valid bounded FP16 data for ctx=2048 attention softmax
    const zero_blk_bytes = 160 * m.pager.block_bytes;
    const init_blk = try m.allocator.alloc(u8, zero_blk_bytes);
    defer m.allocator.free(init_blk);
    const init_u16 = std.mem.bytesAsSlice(u16, init_blk);
    for (init_u16, 0..) |*d, i| d.* = layer0.detF16Bits(0xC7E0, i % 4096, 1.0 / 64.0);
    for (0..PagerMod.NUM_VISITS) |v| {
        const s = m.pager.kv.kv_pool_slices[v];
        const len = @min(zero_blk_bytes, s.size);
        try m.device.copyH2D(m.arena.buf, s.offset, init_blk[0..len]);
    }
    const hid_init = try m.allocator.alloc(f32, cfg.hidden_size);
    defer m.allocator.free(hid_init);
    for (0..cfg.hidden_size) |h| hid_init[h] = @floatCast(layer0.f16BitsToF64(m.embed_table[@as(usize, INIT_TOKEN_ID) * cfg.hidden_size + h]));
    try m.device.copyH2D(m.arena.buf, @intCast(m.state_struct.hidden_va - m.arena.buf.va), std.mem.sliceAsBytes(hid_init));

    // 1. Sequential per-op AQL baseline (1 warmup + 5 measured steps at ctx=2048)
    const ids_host = try m.allocator.alloc(u32, cfg.num_experts_per_tok);
    defer m.allocator.free(ids_host);
    try runSeqAqlDecodeStep(m, q, sig, k, ctx_len, .fp16, ids_host);
    var seq_ns: [n_seq_iters]i64 = undefined;
    for (0..n_seq_iters) |it| {
        const t0 = nowNs();
        try runSeqAqlDecodeStep(m, q, sig, k, @intCast(ctx_len + it), .fp16, ids_host);
        seq_ns[it] = @intCast(nowNs() - t0);
    }
    std.mem.sort(i64, &seq_ns, {}, std.sort.asc(i64));
    const seq_min_ms = @as(f64, @floatFromInt(seq_ns[0])) / 1.0e6;
    const seq_p50_ms = @as(f64, @floatFromInt(seq_ns[n_seq_iters / 2])) / 1.0e6;
    try out.print("[BENCH] seq_perop_aql_48v (fp16, ctx={d}): min={d:.2} ms/tok  p50={d:.2} ms/tok ({d:.2} tok/s)\n", .{
        ctx_len, seq_min_ms, seq_p50_ms, 1000.0 / seq_p50_ms,
    });
    try out.flush();

    // 2. Persistent 72-CU Decode Megakernel (`StepPacket` ring, 0 AQL dispatches/step) in both FP16 & INT8 KV
    const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(m.pkt_buf.host_ptr.?));

    const BenchCfg = struct { label: []const u8, kv_mode: PagerMod.KvCacheMode, dense_mode: u32 };
    const bench_cfgs = [_]BenchCfg{
        .{ .label = "fp16", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
        .{ .label = "int8_per32", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
        .{ .label = "w8a16_fp16kv", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
        .{ .label = "w8a16_i8kv", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
    };

    for (bench_cfgs) |bcfg| {
        const kv_mode = bcfg.kv_mode;
        try m.resetForKvMode(kv_mode);
        try m.syncBlockTableForRange(0, ctx_len + n_mega_warmup + n_mega_iters + 4);
        if (kv_mode == .int8_per32) {
            // Re-seed kv pools with valid INT8 records so no NaNs from uninitialized meta
            var tmp_rec: [144]u8 = undefined;
            var tmp_vals: [128]f64 = undefined;
            for (0..128) |d| tmp_vals[d] = 0.05 * @as(f64, @floatFromInt(@as(isize, @intCast(d % 7)) - 3));
            quantizeHeadInt8Per32(&tmp_vals, 128, &tmp_rec);
            for (0..PagerMod.NUM_VISITS) |v| {
                const s = m.pager.kv.kv_pool_slices[v];
                const n_rec = @min(zero_blk_bytes, s.size) / 144;
                for (0..n_rec) |r| @memcpy(init_blk[r * 144 ..][0..144], &tmp_rec);
                try m.device.copyH2D(m.arena.buf, s.offset, init_blk[0 .. n_rec * 144]);
            }
        }

        @memset(m.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
        var next_seq: u64 = 1;
        var active = true;
        try m.submitMegakernel(q, sig, k.decode_megakernel);
        defer if (active) shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);

        var mega_ns: [n_mega_iters]i64 = undefined;
        var cyc_sum: u64 = 0;
        var tok: u32 = INIT_TOKEN_ID;
        for (0..(n_mega_warmup + n_mega_iters)) |it| {
            pkt.seq_pos = @intCast(ctx_len + it);
            pkt.token_id = tok;
            pkt.kv_mode = @backingInt(kv_mode);
            pkt.dense_mode = bcfg.dense_mode;
            pkt.num_visits = abi.HIX2_NUM_VISITS;
            pkt.vocab_size = VOCAB_SIZE;
            pkt.capture_taps = 0;
            pkt.softcap = SOFTCAP;
            pkt.out_logits_va = m.out_logits_slice.va;
            pkt.taps_bf16_va = 0;
            @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);

            const db = next_seq;
            next_seq += 1;
            const t0 = nowNs();
            writeRingDoorbell(pkt, db);
            try pollRingComplete(pkt, db, 10_000_000_000);
            const dt: i64 = @intCast(nowNs() - t0);
            tok = pkt.out_token_id;
            if (tok >= VOCAB_SIZE) return error.VerificationFailed;
            if (it >= n_mega_warmup) {
                mega_ns[it - n_mega_warmup] = dt;
                cyc_sum += pkt.step_cycles;
            }
        }
        shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);
        active = false;

        std.mem.sort(i64, &mega_ns, {}, std.sort.asc(i64));
        const min_ms = @as(f64, @floatFromInt(mega_ns[0])) / 1.0e6;
        const p50_ms = @as(f64, @floatFromInt(mega_ns[n_mega_iters / 2])) / 1.0e6;
        const avg_cyc = @as(f64, @floatFromInt(cyc_sum)) / @as(f64, @floatFromInt(n_mega_iters));
        const speedup = seq_p50_ms / p50_ms;
        try out.print("[BENCH] megakernel_48v ({s}, ctx={d}, 0 AQL/tok): min={d:.2} ms/tok  p50={d:.2} ms/tok ({d:.2} tok/s)  avg_cycles={d:.0}  speedup={d:.2}x\n", .{
            bcfg.label, ctx_len, min_ms, p50_ms, 1000.0 / p50_ms, avg_cyc, speedup,
        });
        try out.flush();
        if (speedup <= 1.0) return error.NoSpeedup;
    }
}

pub fn runPhase2Suite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase2Kernels,
    mem_kind: hal.MemKind,
    out: anytype,
    phase2_dump_acc: *std.ArrayList(u8),
    torch_ref_path: ?[]const u8,
) !void {
    try testPagedKvAndSplitKv(allocator, device, q, sig, k, mem_kind, out);

    var model = try MegaModel.init(allocator, device, mem_kind, .fp16, 160, 2560);
    defer model.deinit();

    try testMegakernel48VisitGreedy(&model, io, q, sig, k.decode_megakernel, out, phase2_dump_acc, torch_ref_path);
    try benchItlSpeedupCtx2048(&model, q, sig, k, out);
}

// ---------------------------------------------------------------------------
// Long-Context (>= 100K, 131072 target) Parity + PR Contract Baseline Suite
// ---------------------------------------------------------------------------

fn fillKvSeedPattern(stage: []u8, kv_mode: PagerMod.KvCacheMode) void {
    const D = cfg.head_dim;
    if (kv_mode == .fp16) {
        const u16_sl = std.mem.bytesAsSlice(u16, stage);
        for (u16_sl, 0..) |*d, i| d.* = layer0.detF16Bits(0xC7E0, i % 4096, 1.0 / 64.0);
    } else {
        // Quantize the exact same 4096-element (32-head) FP16 seed pattern so
        // int8_per32 vs fp16 compares identical semantic KV values.
        const rec_bytes = PagerMod.headRecordBytes(.int8_per32, D); // 144
        const heads_per_cycle: usize = 4096 / D; // 32 (4,608 B divides 36,864 B block cleanly)
        const cycle_bytes = heads_per_cycle * rec_bytes;
        var cycle: [heads_per_cycle * 144]u8 = undefined;
        var tmp_vals: [128]f64 = undefined;
        for (0..heads_per_cycle) |h| {
            for (0..D) |d| {
                const bits = layer0.detF16Bits(0xC7E0, h * D + d, 1.0 / 64.0);
                tmp_vals[d] = layer0.f16BitsToF64(bits);
            }
            quantizeHeadInt8Per32(&tmp_vals, D, cycle[h * rec_bytes ..][0..rec_bytes]);
        }
        var off: usize = 0;
        while (off < stage.len) {
            const cur = @min(cycle_bytes, stage.len - off);
            @memcpy(stage[off .. off + cur], cycle[0..cur]);
            off += cur;
        }
    }
}

pub fn seedKvPoolsBounded(m: *MegaModel, kv_mode: PagerMod.KvCacheMode) !void {
    const D = cfg.head_dim;
    const nkv = cfg.num_key_value_heads;
    const blk_bytes = PagerMod.bytesPerBlock(kv_mode, nkv, D, PagerMod.BLOCK_SIZE);
    const chunk_blks: usize = 256; // 16 MiB FP16 / 9 MiB INT8 per upload chunk
    const chunk_bytes: usize = chunk_blks * blk_bytes;
    const stage = try m.allocator.alloc(u8, chunk_bytes);
    defer m.allocator.free(stage);
    fillKvSeedPattern(stage, kv_mode);

    for (0..PagerMod.NUM_VISITS) |v| {
        const s = m.pager.kv.kv_pool_slices[v];
        const max_blks_v = if (PagerMod.VISIT_TABLE[v].is_sliding)
            @min(m.pager.blocks_per_visit, m.pager.num_seqs * 64)
        else
            m.pager.blocks_per_visit;
        const target_bytes = @min(max_blks_v * blk_bytes, s.size);
        var off: usize = 0;
        while (off < target_bytes) {
            const cur = @min(chunk_bytes, target_bytes - off);
            try m.device.copyH2D(m.arena.buf, s.offset + off, stage[0..cur]);
            off += cur;
        }
    }
}

fn writePagedKvEntry(
    host_pool: []u8,
    blk_tbl: []const u32,
    pos: usize,
    mode: PagerMod.KvCacheMode,
    nkv: usize,
    head_dim: usize,
    k_vals: []const f64,
    v_vals: []const f64,
) void {
    const pb = blk_tbl[pos / PagerMod.BLOCK_SIZE];
    const sl = pos % PagerMod.BLOCK_SIZE;
    const rec_bytes = PagerMod.headRecordBytes(mode, head_dim);
    for (0..nkv) |kv_h| {
        const k_slot = ((@as(usize, pb) * PagerMod.BLOCK_SIZE + sl) * nkv + kv_h) * 2;
        if (mode == .fp16) {
            const kd = std.mem.bytesAsSlice(u16, host_pool[k_slot * rec_bytes ..][0..rec_bytes]);
            const vd = std.mem.bytesAsSlice(u16, host_pool[(k_slot + 1) * rec_bytes ..][0..rec_bytes]);
            for (0..head_dim) |d| {
                kd[d] = layer0.f64ToF16Bits(k_vals[d]);
                vd[d] = layer0.f64ToF16Bits(v_vals[d]);
            }
        } else {
            quantizeHeadInt8Per32(k_vals, head_dim, host_pool[k_slot * rec_bytes ..][0..rec_bytes]);
            quantizeHeadInt8Per32(v_vals, head_dim, host_pool[(k_slot + 1) * rec_bytes ..][0..rec_bytes]);
        }
    }
}

fn testLongCtx128kNeedleParity(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase2Kernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    const ctx_len: usize = 131_072; // 128K
    const seq_pos: u32 = @intCast(ctx_len - 1); // 131,071
    const nh = cfg.num_attention_heads;
    const nkv = cfg.num_key_value_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const max_blocks: usize = ctx_len / PagerMod.BLOCK_SIZE; // 8,192
    const split_kv: u32 = computeSplitKv(seq_pos, 0); // 2048
    const num_splits: u32 = seq_pos / split_kv + 1; // 64
    std.debug.assert(split_kv == 2048 and num_splits == 64);

    const seed: u64 = 0x128A_0001;
    const q_raw = try allocator.alloc(u16, q_ch);
    defer allocator.free(q_raw);
    const q_scale = try allocator.alloc(f32, q_ch);
    defer allocator.free(q_scale);
    const rel_raw = try allocator.alloc(u16, nh * cfg.d_rel);
    defer allocator.free(rel_raw);
    const rel_scale = try allocator.alloc(f32, nh * cfg.d_rel);
    defer allocator.free(rel_scale);
    const rel_proj_t = try allocator.alloc(u16, cfg.rel_extent * cfg.d_rel);
    defer allocator.free(rel_proj_t);
    const sinks = try allocator.alloc(f32, nh);
    defer allocator.free(sinks);
    const gate_raw = try allocator.alloc(u16, q_ch);
    defer allocator.free(gate_raw);

    // Align Q (+1.5 across dims) with the depth-0.5 needle K vector (no QK clip triggered since ||Q||=16.97 < 22.63)
    for (q_raw) |*d| d.* = layer0.f64ToF16Bits(1.5);
    for (q_scale) |*d| d.* = 1.0;
    for (rel_raw, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 2, i, 1.0 / 64.0);
    for (rel_scale) |*d| d.* = 1.0;
    for (rel_proj_t, 0..) |*d, i| d.* = layer0.detF16Bits(seed +% 3, i, 1.0 / 256.0);
    for (sinks, 0..) |*d, i| d.* = layer0.detF32(seed +% 4, i, 1.0 / 64.0);
    for (gate_raw) |*d| d.* = layer0.f64ToF16Bits(6.0); // sigmoid(6) ~= 0.9975

    // Co-prime stride permutation over all 8,192 blocks: gcd(131, 8192) = 1
    const blk_tbl = try allocator.alloc(u32, max_blocks);
    defer allocator.free(blk_tbl);
    for (0..max_blocks) |b| blk_tbl[b] = @intCast((b * 131 + 7) % max_blocks);

    // Three distinct signals: needle at depth 0.5 (pos=65536), orthogonal decoys at start (17) & near end (131070)
    const needle_pos: usize = ctx_len / 2; // 65,536
    var k_needle: [128]f64 = undefined;
    var v_needle: [128]f64 = undefined;
    var v_needle_f32: [128]f32 = undefined;
    var k_decoy1: [128]f64 = undefined;
    var v_decoy1: [128]f64 = undefined;
    var k_decoy2: [128]f64 = undefined;
    var v_decoy2: [128]f64 = undefined;
    for (0..D) |d| {
        k_needle[d] = 1.5;
        v_needle[d] = 0.75 * @sin(@as(f64, @floatFromInt(d + 1)) * 0.17);
        v_needle_f32[d] = @floatCast(v_needle[d]);
        k_decoy1[d] = if ((d & 1) == 0) 1.0 else -1.0;
        v_decoy1[d] = 0.75 * @cos(@as(f64, @floatFromInt(d + 1)) * 0.23);
        k_decoy2[d] = if (d < 64) 1.0 else -1.0;
        v_decoy2[d] = -0.75 * @sin(@as(f64, @floatFromInt(d + 1)) * 0.31);
    }

    var arena = try ArenaMod.VramArena.init(device, 0, 600 * 1024 * 1024, mem_kind);
    defer arena.deinit(device);

    const bt_s = try arena.allocUpload(device, std.mem.sliceAsBytes(blk_tbl), 64);
    const qr_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_raw), 64);
    const qs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(q_scale), 64);
    const rr_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_raw), 64);
    const rs_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_scale), 64);
    const rp_s = try arena.allocUpload(device, std.mem.sliceAsBytes(rel_proj_t), 64);
    const sk_s = try arena.allocUpload(device, std.mem.sliceAsBytes(sinks), 64);
    const gr_s = try arena.allocUpload(device, std.mem.sliceAsBytes(gate_raw), 64);
    const sm_s = try arena.alloc(nh * num_splits * @sizeOf(f32), 64);
    const sl_s = try arena.alloc(nh * num_splits * @sizeOf(f32), 64);
    const so_s = try arena.alloc(nh * num_splits * D * @sizeOf(f32), 64);
    const out_s = try arena.alloc(q_ch * @sizeOf(u16), 64);

    const gpu_out = try allocator.alloc(u16, q_ch);
    defer allocator.free(gpu_out);
    const cpu_out = try allocator.alloc(u16, q_ch);
    defer allocator.free(cpu_out);

    const modes = [_]PagerMod.KvCacheMode{ .fp16, .int8_per32 };
    for (modes) |mode| {
        const mark_m = arena.mark();
        defer arena.reset(mark_m);

        const rec_bytes = PagerMod.headRecordBytes(mode, D);
        const block_bytes = PagerMod.bytesPerBlock(mode, nkv, D, PagerMod.BLOCK_SIZE);
        const pool_bytes = max_blocks * block_bytes;
        const pool_s = try arena.alloc(pool_bytes, 128);

        const host_pool = try allocator.alloc(u8, pool_bytes);
        defer allocator.free(host_pool);

        // Build 16-block (256-token) zero-mean bounded background cycle and replicate across 512 MB/288 MB
        const cycle_blks: usize = 16;
        const cycle_bytes = cycle_blks * block_bytes;
        const cycle_buf = try allocator.alloc(u8, cycle_bytes);
        defer allocator.free(cycle_buf);
        var bg_k: [128]f64 = undefined;
        var bg_v: [128]f64 = undefined;
        for (0..(cycle_blks * PagerMod.BLOCK_SIZE)) |p| {
            for (0..nkv) |kv_h| {
                for (0..D) |d| {
                    const phase = @as(f64, @floatFromInt(((p + kv_h * 7 + d * 13) & 31))) - 15.5;
                    bg_k[d] = 0.002 * phase;
                    bg_v[d] = 0.003 * @sin(@as(f64, @floatFromInt(p + d + kv_h)) * 0.29);
                }
                const slot = ((p) * nkv + kv_h) * 2;
                if (mode == .fp16) {
                    const kd = std.mem.bytesAsSlice(u16, cycle_buf[slot * rec_bytes ..][0..rec_bytes]);
                    const vd = std.mem.bytesAsSlice(u16, cycle_buf[(slot + 1) * rec_bytes ..][0..rec_bytes]);
                    for (0..D) |d| {
                        kd[d] = layer0.f64ToF16Bits(bg_k[d]);
                        vd[d] = layer0.f64ToF16Bits(bg_v[d]);
                    }
                } else {
                    quantizeHeadInt8Per32(&bg_k, D, cycle_buf[slot * rec_bytes ..][0..rec_bytes]);
                    quantizeHeadInt8Per32(&bg_v, D, cycle_buf[(slot + 1) * rec_bytes ..][0..rec_bytes]);
                }
            }
        }
        var b: usize = 0;
        while (b < max_blocks) : (b += cycle_blks) {
            @memcpy(host_pool[b * block_bytes ..][0..cycle_bytes], cycle_buf);
        }
        // Plant start decoy (pos=17), midpoint depth-0.5 needle (pos=65536), and tail decoy (pos=131070)
        writePagedKvEntry(host_pool, blk_tbl, 17, mode, nkv, D, &k_decoy1, &v_decoy1);
        writePagedKvEntry(host_pool, blk_tbl, needle_pos, mode, nkv, D, &k_needle, &v_needle);
        writePagedKvEntry(host_pool, blk_tbl, ctx_len - 2, mode, nkv, D, &k_decoy2, &v_decoy2);

        // Stream host_pool -> GPU in 16 MiB chunks to avoid any large driver staging spikes
        const h2d_chunk: usize = 16 * 1024 * 1024;
        var off: usize = 0;
        while (off < pool_bytes) {
            const cur = @min(h2d_chunk, pool_bytes - off);
            try device.copyH2D(arena.buf, pool_s.offset + off, host_pool[off .. off + cur]);
            off += cur;
        }

        const sp = abi.Hix2RelAttnSplitArgs{
            .q_raw_va = qr_s.va,
            .q_scale_va = qs_s.va,
            .rel_raw_va = rr_s.va,
            .rel_scale_va = rs_s.va,
            .rel_proj_t_va = rp_s.va,
            .kv_pool_va = pool_s.va,
            .block_table_va = bt_s.va,
            .split_m_va = sm_s.va,
            .split_l_va = sl_s.va,
            .split_o_va = so_s.va,
            .m_tokens = 1,
            .seq_pos = seq_pos,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = 0,
            .kv_mode = @backingInt(mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .split_kv = split_kv,
            .num_splits = num_splits,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
        };
        try device.submitKernel(q, k.rel_attn_split, .{ nh, num_splits, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sp), null);

        const rd = abi.Hix2RelAttnReduceArgs{
            .split_m_va = sm_s.va,
            .split_l_va = sl_s.va,
            .split_o_va = so_s.va,
            .sinks_va = sk_s.va,
            .gate_raw_va = gr_s.va,
            .out_va = out_s.va,
            .m_tokens = 1,
            .num_heads = nh,
            .head_dim = D,
            .num_splits = num_splits,
        };
        try device.submitKernel(q, k.rel_attn_reduce, .{ nh, 1, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&rd), sig);
        try device.waitSignal(q, sig, 10_000_000_000);
        try arena.copyOut(device, std.mem.sliceAsBytes(gpu_out), out_s);

        try evalRelAttnPagedF64(
            allocator,
            mode,
            q_raw,
            q_scale,
            rel_raw,
            rel_scale,
            rel_proj_t,
            sinks,
            gate_raw,
            blk_tbl,
            host_pool,
            PagerMod.BLOCK_SIZE,
            1,
            seq_pos,
            nh,
            nkv,
            D,
            cfg.d_rel,
            cfg.rel_extent,
            0,
            cfg.qk_l2_clip_threshold,
            cfg.rel_l2_clip_threshold,
            cfg.log_scaling_alpha,
            @floatFromInt(cfg.log_scaling_n_floor),
            cpu_out,
        );

        const st = layer0.compareF16(gpu_out, cpu_out);
        var head0_f32: [128]f32 = undefined;
        for (0..D) |d| head0_f32[d] = @floatCast(layer0.f16BitsToF64(gpu_out[d]));
        const needle_cos = cosineSimilarityF32(&head0_f32, &v_needle_f32);

        const rel_lim: f64 = if (mode == .fp16) 5.0e-3 else 1.5e-2;
        try out.print("[PASS] long_ctx_128k_needle ({s}, pos={d}, splits={d}x{d}, needle@{d}): needle_cos={d:.6} rel_l2={e:.3} max_abs={e:.3}\n", .{
            @tagName(mode), ctx_len, num_splits, split_kv, needle_pos, needle_cos, st.rel_l2, st.max_abs,
        });
        try out.flush();
        if (st.rel_l2 > rel_lim or st.max_abs > 5.0e-2 or needle_cos < 0.99) {
            return error.VerificationFailed;
        }
    }
}

fn runMegakernelStepsCapture(
    m: *MegaModel,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    mega_k: hal.KernelDesc,
    start_pos: u32,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    n_steps: usize,
    out_tokens: []u32,
    last_logits_out: []f32,
) !void {
    const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(m.pkt_buf.host_ptr.?));

    @memset(m.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
    var next_seq: u64 = 1;
    var active = true;
    try m.submitMegakernel(q, sig, mega_k);
    defer if (active) shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);

    var tok: u32 = INIT_TOKEN_ID;
    for (0..n_steps) |s| {
        pkt.seq_pos = start_pos + @as(u32, @intCast(s));
        pkt.token_id = tok;
        pkt.kv_mode = @backingInt(kv_mode);
        pkt.dense_mode = dense_mode;
        pkt.num_visits = abi.HIX2_NUM_VISITS;
        pkt.vocab_size = VOCAB_SIZE;
        pkt.capture_taps = 0;
        pkt.softcap = SOFTCAP;
        pkt.out_logits_va = m.out_logits_host_buf.va;
        pkt.taps_bf16_va = 0;
        @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);

        const db = next_seq;
        next_seq += 1;
        writeRingDoorbell(pkt, db);
        try pollRingComplete(pkt, db, 10_000_000_000);
        tok = pkt.out_token_id;
        if (tok >= VOCAB_SIZE) return error.VerificationFailed;
        out_tokens[s] = tok;
        if (s + 1 == n_steps) {
            asm volatile ("lfence" ::: .{ .memory = true });
            @memcpy(std.mem.sliceAsBytes(last_logits_out), m.out_logits_host_buf.host_ptr.?[0 .. VOCAB_SIZE * @sizeOf(f32)]);
        }
    }
    shutdownAndWaitMegakernel(m.device, q, sig, pkt, next_seq);
    active = false;
}

pub fn runContractSuite(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase2Kernels,
    mem_kind: hal.MemKind,
    out: anytype,
) !void {
    _ = io;
    // 1. Standalone 128K (131,072) FP64 needle-in-a-haystack parity across 64x2048 splits (FP16 & INT8-144B KV)
    try testLongCtx128kNeedleParity(allocator, device, q, sig, k, mem_kind, out);

    // 2. Full 48-visit Inkling-2-Mini model provisioned for >= 128K context (8,200 blocks = 131,200 tokens)
    const max_ctx_blks: usize = 8200;
    const max_ctx_len: usize = max_ctx_blks * PagerMod.BLOCK_SIZE; // 131,200
    var model = try MegaModel.init(allocator, device, mem_kind, .fp16, max_ctx_blks, max_ctx_len);
    defer model.deinit();

    const ctx_128k: u32 = 131_072;
    const aql_logits = try allocator.alloc(f32, VOCAB_SIZE);
    defer allocator.free(aql_logits);
    const got_logits = try allocator.alloc(f32, VOCAB_SIZE);
    defer allocator.free(got_logits);
    const rep_logits_a = try allocator.alloc(f32, VOCAB_SIZE);
    defer allocator.free(rep_logits_a);
    const rep_logits_b = try allocator.alloc(f32, VOCAB_SIZE);
    defer allocator.free(rep_logits_b);
    const ids_host = try allocator.alloc(u32, cfg.num_experts_per_tok);
    defer allocator.free(ids_host);

    const hid_init = try allocator.alloc(f32, cfg.hidden_size);
    defer allocator.free(hid_init);
    for (0..cfg.hidden_size) |h| hid_init[h] = @floatCast(layer0.f16BitsToF64(model.embed_table[@as(usize, INIT_TOKEN_ID) * cfg.hidden_size + h]));

    // Seed FP16 once, capture seq_perop_aql_48v reference at ctx=131,072, then verify megakernel parity & sweep contexts
    const BenchCfg = struct { label: []const u8, kv_mode: PagerMod.KvCacheMode, dense_mode: u32 };
    const kv_groups = [_]struct { kv_mode: PagerMod.KvCacheMode, cfgs: [2]BenchCfg }{
        .{
            .kv_mode = .fp16,
            .cfgs = .{
                .{ .label = "fp16", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
                .{ .label = "w8a16_fp16kv", .kv_mode = .fp16, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
            },
        },
        .{
            .kv_mode = .int8_per32,
            .cfgs = .{
                .{ .label = "int8_per32", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_FP16 },
                .{ .label = "w8a16_i8kv", .kv_mode = .int8_per32, .dense_mode = abi.HIX2_DENSE_MODE_W8A16 },
            },
        },
    };

    var aql_ref_tok: u32 = 0;
    const pkt: *volatile abi.Hix2StepPacket = @ptrCast(@alignCast(model.pkt_buf.host_ptr.?));

    for (kv_groups) |grp| {
        try model.resetForKvMode(grp.kv_mode);
        try model.syncBlockTableForRange(0, ctx_128k + 32);
        try seedKvPoolsBounded(&model, grp.kv_mode);

        if (grp.kv_mode == .fp16) {
            // Measure independent per-op AQL timing baseline at ctx=131,072 (launch-overhead reference)
            try model.resetConvAndBarriers();
            try model.device.copyH2D(model.arena.buf, @intCast(model.state_struct.hidden_va - model.arena.buf.va), std.mem.sliceAsBytes(hid_init));
            const t_seq0 = nowNs();
            try runSeqAqlDecodeStep(&model, q, sig, k, ctx_128k, .fp16, ids_host);
            const seq_128k_ms = @as(f64, @floatFromInt(nowNs() - t_seq0)) / 1.0e6;
            try out.print("[CONTRACT] seq_perop_aql_48v (fp16, ctx={d}): {d:.2} ms/tok ({d:.2} tok/s)\n", .{
                ctx_128k, seq_128k_ms, 1000.0 / seq_128k_ms,
            });
            try out.flush();
        }

        for (grp.cfgs) |bcfg| {
            // (a) 1-step 48-visit megakernel parity at ctx=131,072 (`fp16` establishes reference; INT8/W8A16 compared against `fp16`)
            try seedKvPoolsBounded(&model, bcfg.kv_mode);
            try model.resetConvAndBarriers();
            var tok1: [1]u32 = undefined;
            if (grp.kv_mode == .fp16 and bcfg.dense_mode == abi.HIX2_DENSE_MODE_FP16) {
                try runMegakernelStepsCapture(&model, q, sig, k.decode_megakernel, ctx_128k, bcfg.kv_mode, bcfg.dense_mode, 1, &tok1, aql_logits);
                aql_ref_tok = tok1[0];
                try out.print("[PASS] contract_48v_baseline (fp16, ctx={d}): out_tok={d} (48-visit megakernel FP16 ref)\n", .{
                    ctx_128k, aql_ref_tok,
                });
                try out.flush();
            } else {
                try runMegakernelStepsCapture(&model, q, sig, k.decode_megakernel, ctx_128k, bcfg.kv_mode, bcfg.dense_mode, 1, &tok1, got_logits);
                const lg_st = layer0.compareF32(got_logits, aql_logits);
                const cos = cosineSimilarityF32(got_logits, aql_logits);
                try out.print("[PASS] contract_48v_parity ({s}, ctx={d}): out_tok={d} (fp16_ref={d}) cos_sim={d:.6} logits_rel_l2={e:.3}\n", .{
                    bcfg.label, ctx_128k, tok1[0], aql_ref_tok, cos, lg_st.rel_l2,
                });
                try out.flush();
                if (tok1[0] != aql_ref_tok or cos < 0.9985) return error.VerificationFailed;
            }

            // (b) Deterministic bit-exact 4-step repeat gate at ctx=131,072
            var rep_toks_a: [4]u32 = undefined;
            var rep_toks_b: [4]u32 = undefined;
            try seedKvPoolsBounded(&model, bcfg.kv_mode);
            try model.resetConvAndBarriers();
            try runMegakernelStepsCapture(&model, q, sig, k.decode_megakernel, ctx_128k, bcfg.kv_mode, bcfg.dense_mode, 4, &rep_toks_a, rep_logits_a);
            try seedKvPoolsBounded(&model, bcfg.kv_mode);
            try model.resetConvAndBarriers();
            try runMegakernelStepsCapture(&model, q, sig, k.decode_megakernel, ctx_128k, bcfg.kv_mode, bcfg.dense_mode, 4, &rep_toks_b, rep_logits_b);
            if (!std.mem.eql(u32, &rep_toks_a, &rep_toks_b) or !std.mem.eql(u8, std.mem.sliceAsBytes(rep_logits_a), std.mem.sliceAsBytes(rep_logits_b))) {
                const stn = layer0.compareF32(rep_logits_a, rep_logits_b);
                try out.print("FAIL contract_det_repeat ({s}, ctx={d}, 4_steps): max_abs={e:.3} rel_l2={e:.3}\n", .{
                    bcfg.label, ctx_128k, stn.max_abs, stn.rel_l2,
                });
                try out.flush();
                return error.VerificationFailed;
            }
            try out.print("[PASS] contract_det_repeat ({s}, ctx={d}, 4_steps): 0 differing bytes toks={d},{d},{d},{d}\n", .{
                bcfg.label, ctx_128k, rep_toks_a[0], rep_toks_a[1], rep_toks_a[2], rep_toks_a[3],
            });
            try out.flush();
        }

        for (grp.cfgs) |bcfg| {
            // (c) Multi-context decode baseline matrix: 1024, 2048, 16384, 32768, 131072
            const ctx_levels = [_]u32{ 1024, 2048, 16384, 32768, 131_072 };
            const n_warmup: usize = 2;
            const n_iters: usize = 10;
            for (ctx_levels) |clen| {
                try model.resetConvAndBarriers();
                @memset(model.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2StepPacket)], 0);
                var next_seq: u64 = 1;
                var active = true;
                try model.submitMegakernel(q, sig, k.decode_megakernel);
                defer if (active) shutdownAndWaitMegakernel(model.device, q, sig, pkt, next_seq);

                var mega_ns: [n_iters]i64 = undefined;
                var tok: u32 = INIT_TOKEN_ID;
                for (0..(n_warmup + n_iters)) |it| {
                    pkt.seq_pos = clen + @as(u32, @intCast(it));
                    pkt.token_id = tok;
                    pkt.kv_mode = @backingInt(bcfg.kv_mode);
                    pkt.dense_mode = bcfg.dense_mode;
                    pkt.num_visits = abi.HIX2_NUM_VISITS;
                    pkt.vocab_size = VOCAB_SIZE;
                    pkt.capture_taps = 0;
                    pkt.softcap = SOFTCAP;
                    pkt.out_logits_va = model.out_logits_slice.va;
                    pkt.taps_bf16_va = 0;
                    @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_STEP_CMD_DECODE, .release);

                    const db = next_seq;
                    next_seq += 1;
                    const t0 = nowNs();
                    writeRingDoorbell(pkt, db);
                    try pollRingComplete(pkt, db, 10_000_000_000);
                    const dt: i64 = @intCast(nowNs() - t0);
                    tok = pkt.out_token_id;
                    if (tok >= VOCAB_SIZE) return error.VerificationFailed;
                    if (it >= n_warmup) mega_ns[it - n_warmup] = dt;
                }
                shutdownAndWaitMegakernel(model.device, q, sig, pkt, next_seq);
                active = false;

                std.mem.sort(i64, &mega_ns, {}, std.sort.asc(i64));
                const min_ms = @as(f64, @floatFromInt(mega_ns[0])) / 1.0e6;
                const p50_ms = @as(f64, @floatFromInt(mega_ns[n_iters / 2])) / 1.0e6;
                const p99_ms = @as(f64, @floatFromInt(mega_ns[n_iters - 1])) / 1.0e6;
                try out.print("[CONTRACT_DECODE] mode={s} ctx={d} min_ms={d:.2} p50_ms={d:.2} p99_ms={d:.2} tok_s={d:.2}\n", .{
                    bcfg.label, clen, min_ms, p50_ms, p99_ms, 1000.0 / p50_ms,
                });
                try out.flush();
            }
        }
    }
}
