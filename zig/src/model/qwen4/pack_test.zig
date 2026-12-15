const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hix2pack = @import("../../loader/hix2pack.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const st = @import("../../loader/safetensors.zig");
const qwen4_ngram = @import("ngram.zig");
const model_config = @import("../../loader/model_config.zig");
const types = @import("types.zig");
const pack_qwen4 = @import("pack.zig");

// ---------------------------------------------------------------------------
// Synthetic 4-layer HI2 v5.0 / v6.0 Qwen4 checkpoint builder
// ---------------------------------------------------------------------------
pub const SynthTensorSpec = struct {
    name: []u8,
    dtype_str: []const u8,
    shape: [4]usize,
    ndim: u8,
    data: []u8,
};

pub const xs32 = util.common.xs32;

pub fn writeSyntheticQwen4V5Safetensors(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    vocab: usize,
    inter: usize,
    n_exp: usize,
    ngram_parts: usize,
) !void {
    return writeSyntheticQwen4Safetensors(allocator, dir_path, vocab, inter, n_exp, ngram_parts, .v5);
}

pub fn writeSyntheticQwen4V6Safetensors(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    vocab: usize,
    inter: usize,
    n_exp: usize,
    ngram_parts: usize,
) !void {
    return writeSyntheticQwen4Safetensors(allocator, dir_path, vocab, inter, n_exp, ngram_parts, .v6);
}

pub fn writeSyntheticQwen4V61Safetensors(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    vocab: usize,
    inter: usize,
    n_exp: usize,
    ngram_parts: usize,
) !void {
    return writeSyntheticQwen4Safetensors(allocator, dir_path, vocab, inter, n_exp, ngram_parts, .v6_1);
}

pub fn writeSyntheticQwen4V61FlashNextSafetensors(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    vocab: usize,
    inter: usize,
    n_exp: usize,
    ngram_parts: usize,
) !void {
    return writeSyntheticQwen4SafetensorsEx(allocator, dir_path, vocab, inter, n_exp, ngram_parts, .v6_1, 2560, 320, 24, 48);
}

pub fn writeSyntheticQwen4V61FlashNextProdSafetensors(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    vocab: usize,
    inter: usize,
    n_exp: usize,
    ngram_parts: usize,
) !void {
    return writeSyntheticQwen4SafetensorsWithOpts(allocator, dir_path, vocab, inter, n_exp, ngram_parts, .v6_1, 2560, 320, 24, 48, .{
        .top_k = 10,
        .prod_codebooks = true,
    });
}

pub const SynthQuantVer = enum { v5, v6, v6_1 };

pub const SynthSafetensorsOpts = struct {
    top_k: usize = 8,
    prod_codebooks: bool = false,
};

fn writeSyntheticQwen4Safetensors(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    vocab: usize,
    inter: usize,
    n_exp: usize,
    ngram_parts: usize,
    ver: SynthQuantVer,
) !void {
    return writeSyntheticQwen4SafetensorsEx(allocator, dir_path, vocab, inter, n_exp, ngram_parts, ver, 2048, 256, 16, 32);
}

pub fn writeSyntheticQwen4SafetensorsEx(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    vocab: usize,
    inter: usize,
    n_exp: usize,
    ngram_parts: usize,
    ver: SynthQuantVer,
    H: usize,
    R_hc: usize,
    h_q: usize,
    h_v: usize,
) !void {
    return writeSyntheticQwen4SafetensorsWithOpts(allocator, dir_path, vocab, inter, n_exp, ngram_parts, ver, H, R_hc, h_q, h_v, .{});
}

pub fn writeSyntheticQwen4SafetensorsWithOpts(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    vocab: usize,
    inter: usize,
    n_exp: usize,
    ngram_parts: usize,
    ver: SynthQuantVer,
    H: usize,
    R_hc: usize,
    h_q: usize,
    h_v: usize,
    opts: SynthSafetensorsOpts,
) !void {
    const is_v6 = (ver != .v5);
    const is_v61 = (ver == .v6_1);
    const HC: usize = 4;
    const HCH: usize = HC * H;
    const n_layers: usize = 4;
    const h_k: usize = 16;
    const d_k: usize = 128;
    const d_v: usize = 128;
    const c_gdn: usize = 2 * h_k * d_k + h_v * d_v;
    const vdim: usize = h_v * d_v;
    const h_kv: usize = 2;
    const D: usize = 256;
    const i_h: usize = 4;
    const i_d: usize = 128;

    var prod_qcfg: ?[]u8 = null;
    defer if (prod_qcfg) |pq| allocator.free(pq);
    const quant_cfg_json: []const u8 = if (opts.prod_codebooks) blk: {
        var lo = std.ArrayList(u8).empty;
        defer lo.deinit(allocator);
        try lo.appendSlice(allocator, "{\"quant_method\": \"hi2\", \"format_version\": \"6.1\", \"codebook\": \"u24_trellis\", \"requires\": [\"plain8\", \"u24_p3sum_k3p75\", \"u24_p4sum_f3\", \"u24_p4sum_k3p25\", \"u24_tri_f2_k4p25_d2\"], \"outer_svh\": true, \"profile\": \"quality\", \"rot_in\": 128, \"rot_out\": 1, \"blk_k\": 128, \"layer_overrides\": {");
        for (0..n_layers) |li| {
            var ob: [256]u8 = undefined;
            if (li > 0) try lo.appendSlice(allocator, ", ");
            if (li != 3) {
                try lo.appendSlice(allocator, try std.fmt.bufPrint(&ob, "\"model.language_model.layers.{d}.linear_attn.out_proj\": {{\"rot_in\": 128, \"rot_out\": 128}}, ", .{li}));
            } else {
                try lo.appendSlice(allocator, "\"model.language_model.layers.3.self_attn.o_proj\": {\"rot_in\": 128, \"rot_out\": 128}, ");
            }
            try lo.appendSlice(allocator, try std.fmt.bufPrint(&ob, "\"model.language_model.layers.{d}.mlp.experts.down\": {{\"rot_in\": 128, \"rot_out\": 128}}, ", .{li}));
            try lo.appendSlice(allocator, try std.fmt.bufPrint(&ob, "\"model.language_model.layers.{d}.mlp.shared_expert.down_proj\": {{\"rot_in\": 128, \"rot_out\": 128}}", .{li}));
        }
        try lo.appendSlice(allocator, "}}");
        prod_qcfg = try lo.toOwnedSlice(allocator);
        break :blk prod_qcfg.?;
    } else switch (ver) {
        .v6_1 => "{\"quant_method\": \"hi2\", \"format_version\": \"6.1\", \"codebook\": \"u24_trellis\", \"requires\": [\"plain8\", \"u24_tri_f2_k4_d2\"], \"outer_svh\": true, \"profile\": \"quality\", \"rot_in\": 128, \"rot_out\": 1, \"blk_k\": 128}",
        .v6 => "{\"quant_method\": \"hi2\", \"format_version\": \"6.0\", \"codebook\": \"u24_trellis\", \"requires\": [\"plain8\", \"u24_tri_f2_k4_d2\"], \"outer_svh\": true, \"profile\": \"quality\", \"rot_in\": 128, \"rot_out\": 1}",
        .v5 => "{\"quant_method\": \"hi2\", \"format_version\": 5, \"rot_in\": 128, \"rot_out\": 1}",
    };

    const cfg_json = try std.fmt.allocPrint(allocator,
        \\{{
        \\  "architectures": ["Qwen4MoeForConditionalGeneration"],
        \\  "model_type": "qwen4_moe",
        \\  "quantization_config": {s},
        \\  "text_config": {{
        \\    "hidden_size": {d},
        \\    "num_hidden_layers": {d},
        \\    "num_attention_heads": {d},
        \\    "num_key_value_heads": {d},
        \\    "head_dim": {d},
        \\    "num_experts": {d},
        \\    "num_experts_per_tok": {d},
        \\    "moe_intermediate_size": {d},
        \\    "shared_expert_intermediate_size": {d},
        \\    "hc_count": {d},
        \\    "hc_lowrank": {d},
        \\    "linear_conv_kernel_dim": 4,
        \\    "linear_key_head_dim": {d},
        \\    "linear_num_key_heads": {d},
        \\    "linear_num_value_heads": {d},
        \\    "linear_value_head_dim": {d},
        \\    "indexer_budget": 2048,
        \\    "indexer_compress_ratio": 4,
        \\    "indexer_head_dim": {d},
        \\    "indexer_kv_heads": 1,
        \\    "indexer_n_heads": {d},
        \\    "ple_embed_dim": {d},
        \\    "ple_conv_kernel_size": 4,
        \\    "ple_layer_ids": [2],
        \\    "ngram_size": 3,
        \\    "ngram_vocab_size_base": 64,
        \\    "heads_per_ngram": 8,
        \\    "split_ngram_parts": {d},
        \\    "make_ngram_vocab_size_divisible_by": 16,
        \\    "output_gate_type": "sigmoid",
        \\    "vocab_size": {d},
        \\    "max_position_embeddings": 4096,
        \\    "bos_token_id": 1,
        \\    "eos_token_id": 2,
        \\    "full_attention_interval": 4,
        \\    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        \\    "rope_parameters": {{"rope_theta": 10000000, "partial_rotary_factor": 0.25}}
        \\  }}
        \\}}
    , .{ quant_cfg_json, H, n_layers, h_q, h_kv, D, n_exp, opts.top_k, inter, inter, HC, R_hc, d_k, h_k, h_v, d_v, i_d, i_h, H, ngram_parts, vocab });
    defer allocator.free(cfg_json);

    {
        const cp = try std.fmt.allocPrintSentinel(allocator, "{s}/config.json", .{dir_path}, 0);
        defer allocator.free(cp);
        const fd_rc = linux.open(cp.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true }, 0o600);
        if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(fd_rc);
        defer _ = linux.close(fd);
        try util.common.writeAllFd(fd, cfg_json);
    }

    var specs = std.ArrayList(SynthTensorSpec).empty;
    defer {
        for (specs.items) |sp| {
            allocator.free(sp.name);
            allocator.free(sp.data);
        }
        specs.deinit(allocator);
    }

    const pushF16 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensorSpec), name: []const u8, shp: []const usize, seed: u32, bias: f64, scale: f64) !void {
            var nel: usize = 1;
            var sa: [4]usize = .{ 0, 0, 0, 0 };
            for (shp, 0..) |d, i| {
                nel *= d;
                sa[i] = d;
            }
            const raw = try al.alloc(u8, nel * 2);
            errdefer al.free(raw);
            const u16s: []u16 = @ptrCast(@alignCast(raw));
            var s = seed;
            for (u16s) |*v| {
                const r = @as(i32, @intCast(xs32(&s) % 101)) - 50;
                v.* = @bitCast(@as(f16, @floatCast(bias + @as(f64, @floatFromInt(r)) * scale)));
            }
            try list.append(al, .{ .name = try al.dupe(u8, name), .dtype_str = "F16", .shape = sa, .ndim = @intCast(shp.len), .data = raw });
        }
    }.go;

    const pushF32 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensorSpec), name: []const u8, shp: []const usize, val_base: f32) !void {
            var nel: usize = 1;
            var sa: [4]usize = .{ 0, 0, 0, 0 };
            for (shp, 0..) |d, i| {
                nel *= d;
                sa[i] = d;
            }
            const raw = try al.alloc(u8, nel * 4);
            errdefer al.free(raw);
            for (0..nel) |i| {
                const v: f32 = val_base + 0.01 * @as(f32, @floatFromInt(i % 7));
                std.mem.writeInt(u32, raw[i * 4 ..][0..4], @bitCast(v), .little);
            }
            try list.append(al, .{ .name = try al.dupe(u8, name), .dtype_str = "F32", .shape = sa, .ndim = @intCast(shp.len), .data = raw });
        }
    }.go;

    const writeV6QuantTensors = struct {
        fn go(
            al: std.mem.Allocator,
            list: *std.ArrayList(SynthTensorSpec),
            pref: []const u8,
            tot_r: usize,
            k: usize,
            tile_cids: []const u8,
            part_off_opt: ?[]const i32,
            seed: u32,
        ) !void {
            const n_rt = tot_r / hi2_v6.TILE_H_V6;
            const n_kt = k / hi2_v6.TILE_W_V6;
            const n_tiles = n_rt * n_kt;
            var total_words: usize = 0;
            for (0..n_tiles) |ti| {
                const cid = tile_cids[ti % tile_cids.len];
                total_words += (try hi2_v6.codeSpec(cid)).n_words;
            }

            const codes_b = try al.alloc(u8, total_words * 4);
            const to_b = try al.alloc(u8, (n_tiles + 1) * 4);
            const tc_b = try al.alloc(u8, n_tiles);
            const rs_b = try al.alloc(u8, tot_r * 4);

            var s = seed;
            for (0..tot_r) |ri| {
                const rsf: f32 = @floatCast((0.0004 + 0.0001 * @as(f64, @floatFromInt(ri % 9))) * @as(f64, if ((ri & 1) == 0) 1.0 else -1.0));
                std.mem.writeInt(u32, rs_b[ri * 4 ..][0..4], @bitCast(rsf), .little);
            }
            var cur_w: usize = 0;
            for (0..n_tiles) |ti| {
                const cid = tile_cids[ti % tile_cids.len];
                const nw: usize = (try hi2_v6.codeSpec(cid)).n_words;
                std.mem.writeInt(i32, to_b[ti * 4 ..][0..4], @intCast(cur_w), .little);
                tc_b[ti] = cid;
                for (0..nw) |wi| {
                    const w: u32 = if (cid == hi2_v6.PLAIN8_CODE_ID) blk: {
                        var packed_w: u32 = 0;
                        for (0..4) |bi| {
                            const sv: i8 = @intCast(@as(i32, @intCast(xs32(&s) % 121)) - 60);
                            packed_w |= @as(u32, @as(u8, @bitCast(sv))) << @intCast(bi * 8);
                        }
                        break :blk packed_w;
                    } else if (tile_cids.len == 1) (xs32(&s) & 0xFFFFFF) else xs32(&s);
                    std.mem.writeInt(u32, codes_b[(cur_w + wi) * 4 ..][0..4], w, .little);
                }
                cur_w += nw;
            }
            std.mem.writeInt(i32, to_b[n_tiles * 4 ..][0..4], @intCast(cur_w), .little);

            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v6_codes", .{pref}), .dtype_str = "I32", .shape = .{ total_words, 0, 0, 0 }, .ndim = 1, .data = codes_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v6_tile_off", .{pref}), .dtype_str = "I32", .shape = .{ n_tiles + 1, 0, 0, 0 }, .ndim = 1, .data = to_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v6_tile_code_id", .{pref}), .dtype_str = "U8", .shape = .{ n_tiles, 0, 0, 0 }, .ndim = 1, .data = tc_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v6_row_scale", .{pref}), .dtype_str = "F32", .shape = .{ tot_r, 0, 0, 0 }, .ndim = 1, .data = rs_b });
            if (part_off_opt) |po| {
                const po_b = try al.alloc(u8, po.len * 4);
                for (po, 0..) |pv, pi| std.mem.writeInt(i32, po_b[pi * 4 ..][0..4], pv, .little);
                try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v6_part_off", .{pref}), .dtype_str = "I32", .shape = .{ po.len, 0, 0, 0 }, .ndim = 1, .data = po_b });
            }
        }
    }.go;

    const appendBlkScale = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensorSpec), pref: []const u8, tot_r: usize, k: usize, blk_k: usize, seed: u32) !void {
            const n_blk = k / blk_k;
            const bs_b = try al.alloc(u8, tot_r * n_blk * 2);
            var s = seed;
            for (0..tot_r * n_blk) |i| {
                const v: f16 = @floatCast(0.5 + 0.125 * @as(f64, @floatFromInt(xs32(&s) % 9)));
                std.mem.writeInt(u16, bs_b[i * 2 ..][0..2], @bitCast(v), .little);
            }
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v6_blk_scale", .{pref}), .dtype_str = "F16", .shape = .{ tot_r, n_blk, 0, 0 }, .ndim = 2, .data = bs_b });
        }
    }.go;

    const pushSingleV5 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensorSpec), pref: []const u8, r: usize, k: usize, nbits: u8, with_cs: bool, seed: u32, v6_mode: bool, v61_blk: bool) !void {
            if (v6_mode) {
                try writeV6QuantTensors(al, list, pref, r, k, &.{hi2_v6.PLAIN8_CODE_ID}, null, seed);
                if (v61_blk and !std.mem.eql(u8, pref, "lm_head")) {
                    try appendBlkScale(al, list, pref, r, k, 128, seed ^ 0x4242);
                }
                return;
            }
            const g_r = (r + 63) / 64;
            const wr: usize = (k * nbits) / 32;
            const codes_b = try al.alloc(u8, r * wr * 4);
            const bo_b = try al.alloc(u8, (g_r + 1) * 4);
            const bnb_b = try al.alloc(u8, g_r);
            const rs_b = try al.alloc(u8, r * 4);
            errdefer {
                al.free(codes_b);
                al.free(bo_b);
                al.free(bnb_b);
                al.free(rs_b);
            }

            for (0..g_r) |g| {
                const br = @min(64, r - g * 64);
                const woff: i32 = if (g == 0) 0 else std.mem.readInt(i32, bo_b[(g - 1) * 4 ..][0..4], .little) + @as(i32, @intCast(@min(64, r - (g - 1) * 64) * wr));
                std.mem.writeInt(i32, bo_b[g * 4 ..][0..4], woff, .little);
                bnb_b[g] = nbits;
                _ = br;
            }
            const br_l = @min(64, r - (g_r - 1) * 64);
            std.mem.writeInt(i32, bo_b[g_r * 4 ..][0..4], std.mem.readInt(i32, bo_b[(g_r - 1) * 4 ..][0..4], .little) + @as(i32, @intCast(br_l * wr)), .little);

            const qv = try al.alloc(u8, k);
            defer al.free(qv);
            const row_w = try al.alloc(u32, wr);
            defer al.free(row_w);
            var s = seed;
            const mod_q: u32 = if (nbits == 8) 127 else (@as(u32, 1) << @intCast(nbits));
            for (0..r) |ri| {
                const rsf: f32 = @floatCast((0.0004 + 0.0001 * @as(f64, @floatFromInt(ri % 7))) * @as(f64, if ((ri & 1) == 0) 1.0 else -1.0));
                std.mem.writeInt(u32, rs_b[ri * 4 ..][0..4], @bitCast(rsf), .little);
                for (0..k) |ci| {
                    if (nbits == 8) {
                        const sv: i8 = @intCast(@as(i32, @intCast(xs32(&s) % (2 * mod_q - 1))) - @as(i32, @intCast(mod_q - 1)));
                        qv[ci] = @bitCast(sv);
                    } else {
                        qv[ci] = @intCast(xs32(&s) % mod_q);
                    }
                }
                try hi2_v5.packCodesV5(qv, nbits, row_w);
                @memcpy(codes_b[ri * wr * 4 ..][0 .. wr * 4], std.mem.sliceAsBytes(row_w));
            }

            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_codes", .{pref}), .dtype_str = "I32", .shape = .{ r * wr, 0, 0, 0 }, .ndim = 1, .data = codes_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_block_off", .{pref}), .dtype_str = "I32", .shape = .{ g_r + 1, 0, 0, 0 }, .ndim = 1, .data = bo_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_block_nbits", .{pref}), .dtype_str = "U8", .shape = .{ g_r, 0, 0, 0 }, .ndim = 1, .data = bnb_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_row_scale", .{pref}), .dtype_str = "F32", .shape = .{ r, 0, 0, 0 }, .ndim = 1, .data = rs_b });

            if (with_cs) {
                const cs_b = try al.alloc(u8, k * 2);
                const cs16: []u16 = @ptrCast(@alignCast(cs_b));
                for (cs16, 0..) |*v, ci| v.* = @bitCast(@as(f16, @floatCast(0.9 + 0.02 * @as(f64, @floatFromInt(ci % 5)))));
                try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_col_scale", .{pref}), .dtype_str = "F16", .shape = .{ k, 0, 0, 0 }, .ndim = 1, .data = cs_b });
            }
        }
    }.go;

    const pushStackedV5 = struct {
        fn go(al: std.mem.Allocator, list: *std.ArrayList(SynthTensorSpec), pref: []const u8, ne: usize, np: usize, r_exp: usize, k: usize, with_cs: bool, seed: u32, v6_mode: bool, v61_blk: bool, tile_cids: []const u8) !void {
            if (v6_mode) {
                const part_r = r_exp / np;
                const po = try al.alloc(i32, ne * np + 1);
                defer al.free(po);
                for (0..ne * np + 1) |pi| po[pi] = @intCast(pi * part_r);
                try writeV6QuantTensors(al, list, pref, ne * r_exp, k, tile_cids, po, seed);
                if (v61_blk) {
                    try appendBlkScale(al, list, pref, ne * r_exp, k, 128, seed ^ 0x5353);
                }
                return;
            }
            const tot_r = ne * r_exp;
            const g_tot = tot_r / 64;
            const wr: usize = (k * 4) / 32;
            const codes_b = try al.alloc(u8, tot_r * wr * 4);
            const bo_b = try al.alloc(u8, (g_tot + 1) * 4);
            const bnb_b = try al.alloc(u8, g_tot);
            const rs_b = try al.alloc(u8, tot_r * 4);
            const po_b = try al.alloc(u8, (ne * np + 1) * 4);

            for (0..g_tot + 1) |g| std.mem.writeInt(i32, bo_b[g * 4 ..][0..4], @intCast(g * 64 * wr), .little);
            @memset(bnb_b, 4);
            const part_r = r_exp / np;
            for (0..ne * np + 1) |pi| std.mem.writeInt(i32, po_b[pi * 4 ..][0..4], @intCast(pi * part_r), .little);

            const qv = try al.alloc(u8, k);
            defer al.free(qv);
            const row_w = try al.alloc(u32, wr);
            defer al.free(row_w);
            var s = seed;
            for (0..tot_r) |ri| {
                const rsf: f32 = @floatCast((0.0005 + 0.0001 * @as(f64, @floatFromInt(ri % 9))) * @as(f64, if ((ri % 3) == 0) -1.0 else 1.0));
                std.mem.writeInt(u32, rs_b[ri * 4 ..][0..4], @bitCast(rsf), .little);
                for (0..k) |ci| qv[ci] = @intCast(xs32(&s) % 16);
                try hi2_v5.packCodesV5(qv, 4, row_w);
                @memcpy(codes_b[ri * wr * 4 ..][0 .. wr * 4], std.mem.sliceAsBytes(row_w));
            }

            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_codes", .{pref}), .dtype_str = "I32", .shape = .{ tot_r * wr, 0, 0, 0 }, .ndim = 1, .data = codes_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_block_off", .{pref}), .dtype_str = "I32", .shape = .{ g_tot + 1, 0, 0, 0 }, .ndim = 1, .data = bo_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_block_nbits", .{pref}), .dtype_str = "U8", .shape = .{ g_tot, 0, 0, 0 }, .ndim = 1, .data = bnb_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_row_scale", .{pref}), .dtype_str = "F32", .shape = .{ tot_r, 0, 0, 0 }, .ndim = 1, .data = rs_b });
            try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_part_off", .{pref}), .dtype_str = "I32", .shape = .{ ne * np + 1, 0, 0, 0 }, .ndim = 1, .data = po_b });
            if (with_cs) {
                const cs_b = try al.alloc(u8, ne * k * 2);
                const cs16: []u16 = @ptrCast(@alignCast(cs_b));
                for (cs16, 0..) |*v, ci| v.* = @bitCast(@as(f16, @floatCast(0.85 + 0.03 * @as(f64, @floatFromInt(ci % 5)))));
                try list.append(al, .{ .name = try std.fmt.allocPrint(al, "{s}.hi2v5_col_scale", .{pref}), .dtype_str = "F16", .shape = .{ ne, k, 0, 0 }, .ndim = 2, .data = cs_b });
            }
        }
    }.go;

    // Global embed_tokens int8row + final HC + lm_head plain8
    {
        const ei8 = try allocator.alloc(u8, vocab * H);
        const esc = try allocator.alloc(u8, vocab * 2);
        var s: u32 = 0x9001;
        for (0..vocab) |v| {
            const sc: f16 = @floatCast(0.008 + 0.0005 * @as(f64, @floatFromInt(v % 5)));
            std.mem.writeInt(u16, esc[v * 2 ..][0..2], @bitCast(sc), .little);
            for (0..H) |ci| {
                const qv: i8 = @intCast(@as(i32, @intCast(xs32(&s) % 41)) - 20);
                ei8[v * H + ci] = @bitCast(qv);
            }
        }
        try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.embed_tokens.hi2v5_row_i8"), .dtype_str = "I8", .shape = .{ vocab, H, 0, 0 }, .ndim = 2, .data = ei8 });
        try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.embed_tokens.hi2v5_row_scale"), .dtype_str = "F16", .shape = .{ vocab, 0, 0, 0 }, .ndim = 1, .data = esc });
    }
    try pushF16(allocator, &specs, "model.language_model.hyper_connection_mixer.hc_norm.weight", &.{HCH}, 0x9002, 0.0, 0.002);
    try pushF16(allocator, &specs, "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", &.{ R_hc, HCH }, 0x9003, 0.0, 0.001);
    try pushF16(allocator, &specs, "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", &.{ HCH, R_hc }, 0x9004, 0.0, 0.002);
    try pushSingleV5(allocator, &specs, "lm_head", vocab, H, 8, false, 0x9005, is_v6, is_v61);

    var nbuf: [256]u8 = undefined;
    for (0..n_layers) |l| {
        if (l == 1) {
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.key_proj.weight", &.{ HCH, H }, 0x9101, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.value_proj.weight", &.{ H, H }, 0x9102, 0.0, 0.004);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.norm_key.weight", &.{HCH}, 0x9103, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.norm_query.weight", &.{HCH}, 0x9104, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.norm_conv.weight", &.{HCH}, 0x9105, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.1.ple.conv1d.weight", &.{ HCH, 1, 4 }, 0x9106, 0.0, 0.01);

            const mults = try qwen4_ngram.computeLayerMultipliers(allocator, 3, @intCast(vocab), 4242, 0);
            defer allocator.free(mults);
            const sizes = try qwen4_ngram.computeNgramVocabSizes(allocator, 16, 64, 0);
            defer allocator.free(sizes);
            const offs = try qwen4_ngram.computeNgramOffsets(allocator, sizes);
            defer allocator.free(offs.offsets);

            const m_b = try allocator.alloc(u8, mults.len * 8);
            @memcpy(m_b, std.mem.sliceAsBytes(mults));
            try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"), .dtype_str = "I64", .shape = .{ mults.len, 0, 0, 0 }, .ndim = 1, .data = m_b });
            const o_b = try allocator.alloc(u8, offs.offsets.len * 8);
            @memcpy(o_b, std.mem.sliceAsBytes(offs.offsets));
            try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"), .dtype_str = "I64", .shape = .{ offs.offsets.len, 0, 0, 0 }, .ndim = 1, .data = o_b });
            const v_b = try allocator.alloc(u8, sizes.len * 8);
            @memcpy(v_b, std.mem.sliceAsBytes(sizes));
            try specs.append(allocator, .{ .name = try allocator.dupe(u8, "model.language_model.layers.1.ple.ple_embedding.ngram_heads_vocab_sizes"), .dtype_str = "I64", .shape = .{ sizes.len, 0, 0, 0 }, .ndim = 1, .data = v_b });

            const ple_ng_hd: usize = H / 16;
            const tspec = qwen4_ngram.computeTableSpec(sizes, @intCast(ngram_parts), 16, @intCast(ple_ng_hd));
            const sh_rows: usize = @intCast(tspec.shard_rows);
            for (0..ngram_parts) |sh| {
                const row_i8 = try allocator.alloc(u8, sh_rows * ple_ng_hd);
                const row_sc = try allocator.alloc(u8, sh_rows * 2);
                var s_ng: u32 = @intCast(0x9200 + sh);
                for (0..sh_rows) |rr| {
                    std.mem.writeInt(u16, row_sc[rr * 2 ..][0..2], @bitCast(@as(f16, 0.01)), .little);
                    for (0..ple_ng_hd) |d_i| row_i8[rr * ple_ng_hd + d_i] = @bitCast(@as(i8, @intCast(@as(i32, @intCast(xs32(&s_ng) % 41)) - 20)));
                }
                try specs.append(allocator, .{ .name = try std.fmt.allocPrint(allocator, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.hi2v5_row_i8", .{sh}), .dtype_str = "I8", .shape = .{ sh_rows, ple_ng_hd, 0, 0 }, .ndim = 2, .data = row_i8 });
                try specs.append(allocator, .{ .name = try std.fmt.allocPrint(allocator, "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{d}.hi2v5_row_scale", .{sh}), .dtype_str = "F16", .shape = .{ sh_rows, 0, 0, 0 }, .ndim = 1, .data = row_sc });
            }
        }

        const lb: u32 = @intCast(0xA000 + l * 64);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.attn_hyper_connection.hc_norm.weight", .{l}), &.{HCH}, lb + 1, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_down.weight", .{l}), &.{ R_hc, HCH }, lb + 2, 0.0, 0.001);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.attn_hyper_connection.input_mix_weight_up.weight", .{l}), &.{ HCH, R_hc }, lb + 3, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.attn_hyper_connection.block_inject_weight.weight", .{l}), &.{ HC, HCH }, lb + 4, 0.0, 0.002);

        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp_hyper_connection.hc_norm.weight", .{l}), &.{HCH}, lb + 5, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_down.weight", .{l}), &.{ R_hc, HCH }, lb + 6, 0.0, 0.001);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp_hyper_connection.input_mix_weight_up.weight", .{l}), &.{ HCH, R_hc }, lb + 7, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp_hyper_connection.block_inject_weight.weight", .{l}), &.{ HC, HCH }, lb + 8, 0.0, 0.002);

        if (l != 3) {
            try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_qkv", .{l}), c_gdn, H, 8, false, lb + 9, is_v6, is_v61);
            try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_z", .{l}), vdim, H, 8, false, lb + 10, is_v6, is_v61);
            try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.out_proj", .{l}), H, vdim, 8, true, lb + 11, is_v6, is_v61);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_a.weight", .{l}), &.{ h_v, H }, lb + 12, 0.0, 0.003);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.in_proj_b.weight", .{l}), &.{ h_v, H }, lb + 13, 0.0, 0.003);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.conv1d.weight", .{l}), &.{ c_gdn, 1, 4 }, lb + 14, 0.0, 0.01);
            try pushF32(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.A_log", .{l}), &.{h_v}, -1.2);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.dt_bias", .{l}), &.{h_v}, lb + 15, -0.4, 0.01);
            try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.linear_attn.norm.weight", .{l}), &.{d_v}, lb + 16, 1.0, 0.004);
        } else {
            try pushSingleV5(allocator, &specs, "model.language_model.layers.3.self_attn.q_proj", h_q * 2 * D, H, 8, false, lb + 9, is_v6, is_v61);
            try pushSingleV5(allocator, &specs, "model.language_model.layers.3.self_attn.k_proj", h_kv * D, H, 8, true, lb + 10, is_v6, is_v61);
            try pushSingleV5(allocator, &specs, "model.language_model.layers.3.self_attn.v_proj", h_kv * D, H, 8, true, lb + 11, is_v6, is_v61);
            try pushSingleV5(allocator, &specs, "model.language_model.layers.3.self_attn.o_proj", H, h_q * D, 8, true, lb + 12, is_v6, is_v61);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.q_norm.weight", &.{D}, lb + 13, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.k_norm.weight", &.{D}, lb + 14, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight", &.{ (i_h + 1) * i_d, H }, lb + 15, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight", &.{i_d}, lb + 16, 0.0, 0.003);
            try pushF16(allocator, &specs, "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight", &.{i_d}, lb + 17, 0.0, 0.003);
        }

        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.gate.weight", .{l}), &.{ n_exp, H }, lb + 20, 0.0, 0.002);
        try pushF16(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert_gate.weight", .{l}), &.{ 1, H }, lb + 21, 0.0, 0.003);
        const w13_cids: []const u8 = if (opts.prod_codebooks) &.{ 20, 20, 20, 20, 20, 20, 20, 18 } else &.{9};
        const w2_cids: []const u8 = if (opts.prod_codebooks) &.{ 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 25, 10 } else &.{9};
        try pushStackedV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.gate_up", .{l}), n_exp, 2, 2 * inter, H, false, lb + 22, is_v6, is_v61, w13_cids);
        try pushStackedV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.experts.down", .{l}), n_exp, 1, H, inter, true, lb + 23, is_v6, is_v61, w2_cids);
        try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.gate_proj", .{l}), inter, H, 8, true, lb + 24, is_v6, is_v61);
        try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.up_proj", .{l}), inter, H, 8, true, lb + 25, is_v6, is_v61);
        try pushSingleV5(allocator, &specs, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.shared_expert.down_proj", .{l}), H, inter, 8, true, lb + 26, is_v6, is_v61);
    }

    // Write monolithic model.safetensors
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(allocator);
    try hdr.appendSlice(allocator, "{\"__metadata__\":{\"quant_method\":\"hi2\"}");
    var off: usize = 0;
    for (specs.items) |sp| {
        try hdr.appendSlice(allocator, ",\"");
        try hdr.appendSlice(allocator, sp.name);
        try hdr.appendSlice(allocator, "\":{\"dtype\":\"");
        try hdr.appendSlice(allocator, sp.dtype_str);
        try hdr.appendSlice(allocator, "\",\"shape\":[");
        for (0..sp.ndim) |si| {
            if (si > 0) try hdr.append(allocator, ',');
            var tb: [32]u8 = undefined;
            try hdr.appendSlice(allocator, try std.fmt.bufPrint(&tb, "{d}", .{sp.shape[si]}));
        }
        try hdr.appendSlice(allocator, "],\"data_offsets\":[");
        var b0: [32]u8 = undefined;
        var b1: [32]u8 = undefined;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&b0, "{d}", .{off}));
        try hdr.append(allocator, ',');
        off += sp.data.len;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&b1, "{d}", .{off}));
        try hdr.appendSlice(allocator, "]}");
    }
    try hdr.append(allocator, '}');

    const st_p = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{dir_path}, 0);
    defer allocator.free(st_p);
    const fd_rc = linux.open(st_p.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .EXCL = true, .CLOEXEC = true }, 0o600);
    if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);
    var lbuf: [8]u8 = undefined;
    std.mem.writeInt(u64, &lbuf, @intCast(hdr.items.len), .little);
    try util.common.writeAllFd(fd, &lbuf);
    try util.common.writeAllFd(fd, hdr.items);
    for (specs.items) |sp| try util.common.writeAllFd(fd, sp.data);
}

test "pack_qwen4 builds valid SHA256 HI2 v5 pack and mmap" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_q4pack_test");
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

    try writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);

    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);
    const hdr = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, &disc.writer);

    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_ARCH_QWEN4) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V5) != 0);
    try std.testing.expectEqual(@as(u32, 4), hdr.meta.num_layers);

    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer stream.deinit();
    try std.testing.expect(stream.getEntry("L1.ple.ngram.s0.row_i8") != null);
    try std.testing.expect(stream.getEntry("L0.moe.w13.hi2v5blob") != null);
    try std.testing.expect(stream.getEntry("L3.qsa.q.hi2v5blob") != null);

    const blob13 = try stream.readEntryAlloc(allocator, "L0.moe.w13.hi2v5blob");
    defer allocator.free(blob13);
    var descs: [16]abi.Hix2Hi2V5Desc = undefined;
    try hi2_v5.fillV5DescsFromBlob(blob13, 0x1000_0000, &descs);
    try std.testing.expectEqual(@as(u32, 512), descs[0].r_total);
    try std.testing.expectEqual(@as(u32, 2048), descs[0].k_cols);

    const mapped = try stream.mmapReadOnly();
    defer hix2pack.Hix2PackStream.munmapReadOnly(mapped);
    const ng_ent = stream.getEntry("L1.ple.ngram.s0.row_i8").?;
    const slice_off: usize = @intCast(stream.header.payload_offset + ng_ent.data_offset);
    try std.testing.expectEqual(@as(usize, 0), slice_off % hix2pack.ENTRY_PAYLOAD_ALIGN);
    try std.testing.expectEqual(@as(usize, ng_ent.byte_len), mapped[slice_off..][0..@intCast(ng_ent.byte_len)].len);

    // Modifying the safetensors shard in place must invalidate source_id and force a repack.
    const old_id = try stream.readEntryAlloc(allocator, "meta.source_id");
    defer allocator.free(old_id);
    {
        const st_p = try std.fmt.allocPrintSentinel(allocator, "{s}/model.safetensors", .{tmp_dir}, 0);
        defer allocator.free(st_p);
        const rc = linux.open(st_p.ptr, .{ .ACCMODE = .RDWR, .CLOEXEC = true }, 0);
        try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(rc));
        const fd: linux.fd_t = @intCast(rc);
        defer _ = linux.close(fd);
        const sz_rc = linux.lseek(fd, 0, linux.SEEK.END);
        try std.testing.expect(sz_rc > 16);
        _ = linux.lseek(fd, @intCast(sz_rc - 1), linux.SEEK.SET);
        var b: [1]u8 = undefined;
        _ = linux.read(fd, &b, 1);
        b[0] ^= 0x5A;
        _ = linux.lseek(fd, @intCast(sz_rc - 1), linux.SEEK.SET);
        try util.common.writeAllFd(fd, &b);
    }
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, &disc.writer);
    var stream2 = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer stream2.deinit();
    const new_id = try stream2.readEntryAlloc(allocator, "meta.source_id");
    defer allocator.free(new_id);
    try std.testing.expect(!std.mem.eql(u8, old_id, new_id));
}

test "pack_qwen4 builds valid SHA256 HI2 v6 pack and mmap" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_q4v6pack_test");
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

    try writeSyntheticQwen4V6Safetensors(allocator, tmp_dir, 128, 256, 16, 4);

    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);
    const hdr = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, &disc.writer);

    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_ARCH_QWEN4) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V6) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V5) == 0);
    try std.testing.expectEqual(@as(u32, 4), hdr.meta.num_layers);

    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer stream.deinit();
    try std.testing.expect(stream.getEntry("L1.ple.ngram.s0.row_i8") != null);
    try std.testing.expect(stream.getEntry("L0.moe.w13.hi2v6blob") != null);
    try std.testing.expect(stream.getEntry("L3.qsa.q.hi2v6blob") != null);

    const blob13 = try stream.readEntryAlloc(allocator, "L0.moe.w13.hi2v6blob");
    defer allocator.free(blob13);
    var descs: [16]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(blob13, 0x1000_0000, &descs);
    try std.testing.expectEqual(@as(u32, 512), descs[0].r_total);
    try std.testing.expectEqual(@as(u32, 2048), descs[0].k_cols);
    try std.testing.expectEqual(@as(i32, 9), descs[0].uniform_cid);
    try std.testing.expectEqual(@as(u64, 0), descs[0].blk_scale_va);
    try std.testing.expectEqual(@as(u32, 0), descs[0].blk_k);
}

test "pack_qwen4 builds valid SHA256 HI2 v6.1 pack with optional blk_scale and TP slicing" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_q4v61pack_test");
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

    try writeSyntheticQwen4V61Safetensors(allocator, tmp_dir, 128, 256, 16, 4);

    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);
    const hdr = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, &disc.writer);

    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_ARCH_QWEN4) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V6) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V6_1) != 0);
    try std.testing.expect((hdr.meta.flags & hix2pack.PACK_FLAG_HI2_V5) == 0);

    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer stream.deinit();

    // lm_head intentionally omitted blk_scale -> optional tensor absent -> blk_scale_va == 0
    const lm_blob = try stream.readEntryAlloc(allocator, "lm_head.hi2v6blob");
    defer allocator.free(lm_blob);
    var lm_descs: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(lm_blob, 0x1000_0000, &lm_descs);
    try std.testing.expectEqual(@as(u64, 0), lm_descs[0].blk_scale_va);
    try std.testing.expectEqual(@as(u32, 0), lm_descs[0].blk_k);

    // Dense linear with blk_scale
    const q_blob = try stream.readEntryAlloc(allocator, "L3.qsa.q.hi2v6blob");
    defer allocator.free(q_blob);
    var q_descs: [1]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(q_blob, 0x2000_0000, &q_descs);
    try std.testing.expect((q_descs[0].flags & abi.HIX2_HI2V6_FLAG_HAS_BLK_SCALE) != 0);
    try std.testing.expect(q_descs[0].blk_scale_va != 0);
    try std.testing.expectEqual(@as(u32, 128), q_descs[0].blk_k);

    // Stacked MoE with blk_scale + TP split-half row shard + K-shard
    const blob13 = try stream.readEntryAlloc(allocator, "L0.moe.w13.hi2v6blob");
    defer allocator.free(blob13);
    var descs13: [16]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(blob13, 0x3000_0000, &descs13);
    try std.testing.expect((descs13[0].flags & abi.HIX2_HI2V6_FLAG_HAS_BLK_SCALE) != 0);
    try std.testing.expectEqual(@as(u32, 128), descs13[0].blk_k);
    try std.testing.expect(descs13[1].blk_scale_va > descs13[0].blk_scale_va);

    const w13_tp = try hi2_v6.sliceHi2V6BlobSplitHalfRowSharded(allocator, blob13, 256, 0, 128);
    defer allocator.free(w13_tp);
    var descs13_tp: [16]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(w13_tp, 0x4000_0000, &descs13_tp);
    try std.testing.expectEqual(@as(u32, 256), descs13_tp[0].r_total);
    try std.testing.expectEqual(@as(u32, 128), descs13_tp[0].blk_k);
    try std.testing.expect(descs13_tp[0].blk_scale_va != 0);

    const blob2 = try stream.readEntryAlloc(allocator, "L0.moe.w2.hi2v6blob");
    defer allocator.free(blob2);
    const w2_tp = try hi2_v6.sliceHi2V6BlobKShard(allocator, blob2, 128, 128);
    defer allocator.free(w2_tp);
    var descs2_tp: [16]abi.Hix2Hi2V6Desc = undefined;
    try hi2_blob.fillV6DescsFromBlob(w2_tp, 0x5000_0000, &descs2_tp);
    try std.testing.expectEqual(@as(u32, 128), descs2_tp[0].k_cols);
    try std.testing.expectEqual(@as(u32, 128), descs2_tp[0].blk_k);
    try std.testing.expect(descs2_tp[0].blk_scale_va != 0);
}

pub fn writeSyntheticQwen4MtpSafetensors(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    file_name: []const u8,
    inter: usize,
    n_exp: usize,
    seed_base: u32,
) !void {
    return writeSyntheticQwen4MtpSafetensorsEx(allocator, dir_path, file_name, inter, n_exp, seed_base, 2048, 256, 16);
}

pub fn writeSyntheticQwen4MtpSafetensorsEx(
    allocator: std.mem.Allocator,
    dir_path: []const u8,
    file_name: []const u8,
    inter: usize,
    n_exp: usize,
    seed_base: u32,
    H: usize,
    R_hc: usize,
    h_q: usize,
) !void {
    var mc: model_config.ModelConfig = .{ .arch = .qwen4_moe };
    mc.hidden_size = @intCast(H);
    mc.hc_count = 4;
    mc.hc_lowrank = @intCast(R_hc);
    mc.num_attention_heads = @intCast(h_q);
    mc.num_key_value_heads = 2;
    mc.head_dim = 256;
    mc.indexer_n_heads = 4;
    mc.indexer_head_dim = 128;
    mc.n_routed_experts = @intCast(n_exp);
    mc.intermediate_size = @intCast(inter);
    mc.shared_expert_intermediate_size = @intCast(inter);

    var specs = std.ArrayList(SynthTensorSpec).empty;
    defer {
        for (specs.items) |sp| {
            allocator.free(sp.name);
            allocator.free(sp.data);
        }
        specs.deinit(allocator);
    }

    var s: u32 = seed_base;
    var tmp_dims: [4]usize = undefined;
    for (types.QWEN4_MTP_TENSOR_MAP, 0..) |entry, ei| {
        const dims = types.mtpExpectedDims(&mc, entry.shape_kind, &tmp_dims);
        var nel: usize = 1;
        var sa: [4]usize = .{ 0, 0, 0, 0 };
        for (dims, 0..) |d, di| {
            nel *= d;
            sa[di] = d;
        }
        const raw = try allocator.alloc(u8, nel * 2);
        errdefer allocator.free(raw);
        const scale: f64 = if (std.mem.endsWith(u8, entry.hf_name, "norm.weight") or
            std.mem.endsWith(u8, entry.hf_name, "layernorm.weight") or
            std.mem.endsWith(u8, entry.hf_name, "norm_embedding.weight") or
            std.mem.endsWith(u8, entry.hf_name, "norm_hidden.weight")) 0.01 else 0.025;
        for (0..nel) |i| {
            const x = (@as(f64, @floatFromInt(xs32(&s) % 2001)) / 1000.0 - 1.0) * scale;
            const f: f32 = @floatCast(x + 0.001 * @as(f64, @floatFromInt(ei % 5)));
            const u: u32 = @bitCast(f);
            const bf: u16 = @truncate(u >> 16);
            std.mem.writeInt(u16, raw[i * 2 ..][0..2], bf, .little);
        }
        try specs.append(allocator, .{
            .name = try allocator.dupe(u8, entry.hf_name),
            .dtype_str = "BF16",
            .shape = sa,
            .ndim = @intCast(dims.len),
            .data = raw,
        });
    }

    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(allocator);
    try hdr.appendSlice(allocator, "{\"__metadata__\":{\"mtp\":\"1\"}");
    var off: usize = 0;
    for (specs.items) |sp| {
        try hdr.appendSlice(allocator, ",\"");
        try hdr.appendSlice(allocator, sp.name);
        try hdr.appendSlice(allocator, "\":{\"dtype\":\"");
        try hdr.appendSlice(allocator, sp.dtype_str);
        try hdr.appendSlice(allocator, "\",\"shape\":[");
        for (0..sp.ndim) |si| {
            if (si > 0) try hdr.append(allocator, ',');
            var tb: [32]u8 = undefined;
            try hdr.appendSlice(allocator, try std.fmt.bufPrint(&tb, "{d}", .{sp.shape[si]}));
        }
        try hdr.appendSlice(allocator, "],\"data_offsets\":[");
        var b0: [32]u8 = undefined;
        var b1: [32]u8 = undefined;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&b0, "{d}", .{off}));
        try hdr.append(allocator, ',');
        off += sp.data.len;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&b1, "{d}", .{off}));
        try hdr.appendSlice(allocator, "]}");
    }
    try hdr.append(allocator, '}');

    const st_p = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir_path, file_name }, 0);
    defer allocator.free(st_p);
    const fd_rc = linux.open(st_p.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o600);
    if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);
    var lbuf: [8]u8 = undefined;
    std.mem.writeInt(u64, &lbuf, @intCast(hdr.items.len), .little);
    try util.common.writeAllFd(fd, &lbuf);
    try util.common.writeAllFd(fd, hdr.items);
    for (specs.items) |sp| try util.common.writeAllFd(fd, sp.data);
}

test "pack_qwen4 packs and updates companion mtp.safetensors (BF16->F16)" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_q4mtp_pack_test");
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

    try writeSyntheticQwen4V5Safetensors(allocator, tmp_dir, 128, 256, 16, 4);
    try writeSyntheticQwen4MtpSafetensors(allocator, tmp_dir, "mtp.safetensors", 256, 16, 0x7711);

    var discard_buf: [256]u8 = undefined;
    var disc = std.Io.Writer.Discarding.init(&discard_buf);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, &disc.writer);

    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer stream.deinit();
    for (types.QWEN4_MTP_TENSOR_MAP) |entry| {
        const ent = stream.getEntry(entry.pack_name) orelse return error.MissingPackEntry;
        try std.testing.expectEqual(st.DType.f16, ent.dtype);
    }
    const old_id = try stream.readEntryAlloc(allocator, "meta.source_id");
    defer allocator.free(old_id);

    // Updating mtp.safetensors must invalidate source_id and trigger repack.
    try writeSyntheticQwen4MtpSafetensors(allocator, tmp_dir, "mtp.safetensors", 256, 16, 0x9922);
    _ = try pack_qwen4.packQwen4CheckpointAtomicOpts(allocator, tmp_dir, pack_path, false, &disc.writer);
    var stream2 = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, true);
    defer stream2.deinit();
    const new_id = try stream2.readEntryAlloc(allocator, "meta.source_id");
    defer allocator.free(new_id);
    try std.testing.expect(!std.mem.eql(u8, old_id, new_id));
}
