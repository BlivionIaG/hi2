const std = @import("std");
const linux = std.os.linux;
const util = @import("util");
const hi2 = @import("../../loader/hi2_repack.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const pack_inkling2 = @import("pack.zig");

const writeAllFd = util.common.writeAllFd;

const SynthTensorSpec = struct {
    name: []const u8,
    dtype_str: []const u8,
    shape: []const usize,
    data: []const u8,
};

fn writeSafetensorsFile(allocator: std.mem.Allocator, path: []const u8, specs: []const SynthTensorSpec) !void {
    var hdr = std.ArrayList(u8).empty;
    defer hdr.deinit(allocator);
    try hdr.appendSlice(allocator, "{\"__metadata__\":{\"quant_method\":\"hi2\"}");

    var off: usize = 0;
    for (specs) |sp| {
        try hdr.appendSlice(allocator, ",\"");
        try hdr.appendSlice(allocator, sp.name);
        try hdr.appendSlice(allocator, "\":{\"dtype\":\"");
        try hdr.appendSlice(allocator, sp.dtype_str);
        try hdr.appendSlice(allocator, "\",\"shape\":[");
        for (sp.shape, 0..) |d, si| {
            if (si > 0) try hdr.append(allocator, ',');
            var num_buf: [32]u8 = undefined;
            const ns = try std.fmt.bufPrint(&num_buf, "{d}", .{d});
            try hdr.appendSlice(allocator, ns);
        }
        try hdr.appendSlice(allocator, "],\"data_offsets\":[");
        var o0_buf: [32]u8 = undefined;
        var o1_buf: [32]u8 = undefined;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&o0_buf, "{d}", .{off}));
        try hdr.append(allocator, ',');
        off += sp.data.len;
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&o1_buf, "{d}", .{off}));
        try hdr.appendSlice(allocator, "]}");
    }
    try hdr.append(allocator, '}');

    const path_z = try allocator.allocSentinel(u8, path.len, 0);
    defer allocator.free(path_z);
    @memcpy(path_z, path);
    const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
    if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(open_rc);
    defer _ = linux.close(fd);

    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(hdr.items.len), .little);
    try writeAllFd(fd, &len_buf);
    try writeAllFd(fd, hdr.items);
    for (specs) |sp| try writeAllFd(fd, sp.data);
}

pub fn runLoaderSelfTest(
    allocator: std.mem.Allocator,
    model_dir_opt: ?[]const u8,
    out: anytype,
) !void {
    const pid: u32 = @intCast(linux.getpid());
    const tmp_dir = try std.fmt.allocPrint(allocator, "/tmp/hix2_p3c_{d}", .{pid});
    defer allocator.free(tmp_dir);
    const tmp_dir_z = try allocator.allocSentinel(u8, tmp_dir.len, 0);
    defer allocator.free(tmp_dir_z);
    @memcpy(tmp_dir_z, tmp_dir);
    _ = linux.mkdir(tmp_dir_z.ptr, 0o755);
    defer _ = linux.rmdir(tmp_dir_z.ptr);

    const shard1_path = try std.fmt.allocPrint(allocator, "{s}/model-00001-of-00002.safetensors", .{tmp_dir});
    defer allocator.free(shard1_path);
    const shard2_path = try std.fmt.allocPrint(allocator, "{s}/model-00002-of-00002.safetensors", .{tmp_dir});
    defer allocator.free(shard2_path);
    const idx_path = try std.fmt.allocPrint(allocator, "{s}/model.safetensors.index.json", .{tmp_dir});
    defer allocator.free(idx_path);
    const pack_path = try std.fmt.allocPrint(allocator, "{s}/inkling2_test.hix2pack", .{tmp_dir});
    defer allocator.free(pack_path);

    defer {
        hix2pack.unlinkPath(allocator, pack_path);
        hix2pack.unlinkPath(allocator, idx_path);
        hix2pack.unlinkPath(allocator, shard1_path);
        hix2pack.unlinkPath(allocator, shard2_path);
    }

    var embed_bf16: [256]u8 = undefined;
    for (0..128) |i| {
        const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 64)) * 0.03125;
        const u: u32 = @bitCast(f);
        const bf: u16 = @truncate(u >> 16);
        std.mem.writeInt(u16, embed_bf16[i * 2 ..][0..2], bf, .little);
    }
    var attn_norm_bf16: [64]u8 = undefined;
    for (0..32) |i| {
        const f: f32 = 1.0 + @as(f32, @floatFromInt(i)) * 0.01;
        const u: u32 = @bitCast(f);
        std.mem.writeInt(u16, attn_norm_bf16[i * 2 ..][0..2], @truncate(u >> 16), .little);
    }

    const r_tot: usize = 8;
    const k_pad: u32 = 128;
    var row_nbits = [_]u8{ 3, 4, 2, 3, 3, 4, 2, 3 };
    var row_scale_bytes: [r_tot * 2]u8 = undefined;
    var code_off_bytes: [(r_tot + 1) * 4]u8 = undefined;
    var codes_bytes: [4096]u8 = undefined;
    var code_words: usize = 0;
    var row_codes: [128]u8 = undefined;
    var tmp_words: [16]u32 = undefined;
    for (0..r_tot) |r| {
        std.mem.writeInt(u32, code_off_bytes[r * 4 ..][0..4], @intCast(code_words), .little);
        const h_s: f16 = @floatCast(0.25 + @as(f64, @floatFromInt(r)) * 0.05);
        std.mem.writeInt(u16, row_scale_bytes[r * 2 ..][0..2], @bitCast(h_s), .little);
        const nb = row_nbits[r];
        const mod_v: u8 = @as(u8, 1) << @intCast(nb);
        for (0..128) |k| row_codes[k] = @intCast((r * 7 + k * 3) % mod_v);
        const nw = try hi2.rowWordsV4(k_pad, nb);
        try hi2.packCodesV4(&row_codes, nb, tmp_words[0..nw]);
        for (0..nw) |wi| {
            std.mem.writeInt(u32, codes_bytes[(code_words + wi) * 4 ..][0..4], tmp_words[wi], .little);
        }
        code_words += nw;
    }
    std.mem.writeInt(u32, code_off_bytes[r_tot * 4 ..][0..4], @intCast(code_words), .little);

    try writeSafetensorsFile(allocator, shard1_path, &.{
        .{ .name = "model.llm.embed.weight", .dtype_str = "BF16", .shape = &.{ 4, 32 }, .data = &embed_bf16 },
        .{ .name = "model.llm.layers.0.attn_norm.weight", .dtype_str = "BF16", .shape = &.{32}, .data = &attn_norm_bf16 },
    });
    try writeSafetensorsFile(allocator, shard2_path, &.{
        .{ .name = "model.llm.layers.0.mlp.experts.gate_up.hi2v4_codes", .dtype_str = "I32", .shape = &.{code_words}, .data = codes_bytes[0 .. code_words * 4] },
        .{ .name = "model.llm.layers.0.mlp.experts.gate_up.hi2v4_code_off", .dtype_str = "I32", .shape = &.{r_tot + 1}, .data = &code_off_bytes },
        .{ .name = "model.llm.layers.0.mlp.experts.gate_up.hi2v4_row_scale", .dtype_str = "F16", .shape = &.{r_tot}, .data = &row_scale_bytes },
        .{ .name = "model.llm.layers.0.mlp.experts.gate_up.hi2v4_row_nbits", .dtype_str = "U8", .shape = &.{r_tot}, .data = &row_nbits },
    });

    const idx_json =
        \\{"metadata":{"total_size":1},"weight_map":{
        \\"model.llm.embed.weight":"model-00001-of-00002.safetensors",
        \\"model.llm.layers.0.attn_norm.weight":"model-00001-of-00002.safetensors",
        \\"model.llm.layers.0.mlp.experts.gate_up.hi2v4_codes":"model-00002-of-00002.safetensors",
        \\"model.llm.layers.0.mlp.experts.gate_up.hi2v4_code_off":"model-00002-of-00002.safetensors",
        \\"model.llm.layers.0.mlp.experts.gate_up.hi2v4_row_scale":"model-00002-of-00002.safetensors",
        \\"model.llm.layers.0.mlp.experts.gate_up.hi2v4_row_nbits":"model-00002-of-00002.safetensors"
        \\}}
    ;
    {
        const iz = try allocator.allocSentinel(u8, idx_path.len, 0);
        defer allocator.free(iz);
        @memcpy(iz, idx_path);
        const rc = linux.open(iz.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o644);
        if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
        const fd: linux.fd_t = @intCast(rc);
        defer _ = linux.close(fd);
        try writeAllFd(fd, idx_json);
    }

    var sdir = try st_dir.SafetensorsDir.open(allocator, tmp_dir);
    defer sdir.deinit();

    var rep = try hi2_blob.repackHi2ExpertFromSafetensors(allocator, &sdir, "model.llm.layers.0.mlp.experts.gate_up", k_pad);
    defer rep.deinit();
    if (rep.c3 != 4 or rep.c4 != 2 or rep.c2 != 2) return error.VerificationFailed;

    const meta = hix2pack.ModelMeta{ .hidden_size = 32, .num_layers = 1, .vocab_size = 4, .n_experts = 1, .intermediate_size = 8 };
    const hdr = try pack_inkling2.packFromSafetensorsDir(allocator, &sdir, pack_path, meta);

    var pf = try hix2pack.Hix2PackFile.open(allocator, pack_path, true);
    defer pf.deinit();

    const emb_e = pf.getEntry("embed_tokens.weight") orelse return error.MissingEntry;
    const ref_emb = try util.common.bf16BytesToF16(allocator, (try sdir.getTensor("model.llm.embed.weight")).?.bytes);
    defer allocator.free(ref_emb);
    if (!std.mem.eql(u8, pf.entryBytes(emb_e), std.mem.sliceAsBytes(ref_emb))) {
        return error.VerificationFailed;
    }

    const norm_e = pf.getEntry("model.layers.0.input_layernorm.weight") orelse return error.MissingEntry;
    if (norm_e.dtype != .f16 or norm_e.byte_len != 64) return error.VerificationFailed;

    try out.print(
        "[PASS] hix2pack_roundtrip: shards={d} entries={d} payload={d}B io_uring={} repack=(i3={d},i4={d},i2={d}) sha256_ok=true\n",
        .{ sdir.shardCount(), hdr.num_entries, hdr.payload_bytes, pf.used_io_uring, rep.c3, rep.c4, rep.c2 },
    );

    if (model_dir_opt) |mdir| {
        var real_dir = try st_dir.SafetensorsDir.open(allocator, mdir);
        defer real_dir.deinit();
        var hi2_codes_n: usize = 0;
        var sample_hi2: []const u8 = "<none>";
        var kit = real_dir.key_to_shard.keyIterator();
        while (kit.next()) |kp| {
            if (std.mem.indexOf(u8, kp.*, "hi2v4_codes") != null) {
                hi2_codes_n += 1;
                if (std.mem.eql(u8, sample_hi2, "<none>")) sample_hi2 = kp.*;
            }
        }
        var sample_meta_desc: []const u8 = "absent";
        var sample_bytes: usize = 0;
        if (!std.mem.eql(u8, sample_hi2, "<none>")) {
            if (try real_dir.getTensor(sample_hi2)) |lres| {
                sample_meta_desc = @tagName(lres.meta.dtype);
                sample_bytes = lres.bytes.len;
            }
        }
        try out.print(
            "[PASS] model_dir ({s}): shards={d} keys={d} hi2_experts={d} sample={s} ({s}, {d}B)\n",
            .{ mdir, real_dir.shardCount(), real_dir.totalKeys(), hi2_codes_n, sample_hi2, sample_meta_desc, sample_bytes },
        );
    }
}
